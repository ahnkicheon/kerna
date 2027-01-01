#!/usr/bin/env python3
"""Numerical parity + variant A/B test for Kerna v1.8.0 against NumPy / PyTorch.

Covers `gdn_verify_tree_i8c(q, k, v, wb, wa, parents, state0)` — the TreeStack
GDN tree verifier with PER-CHANNEL (per-column) symmetric INT8 snapshot slots:

    scale_j = max_i |S[i*dh + j]| / 127          (one f32 scale per column j)
    code[i*dh+j] = clamp(round_half_away(S[i*dh+j] / scale_j), -127, 127)
    S_restored[i*dh+j] = code[i*dh+j] * scale_j  (working state stays f32)

On the 13 fixtures of tests/test_v18_ops.krn (same shapes/seeds as v1.7.0:
CHAIN16, BIN31/63/127/255 uniform; OCHAIN16, OBIN31/63/127/255 outlier 10x
(q,k channel 0 of every head *= 10, v channel 3 of every head *= 10);
FOREST8 two roots with random state0; CH8I8 H=2 dh=8 chain; ST6I8 non-zero
state0 chain) the script checks in a PyTorch and a NumPy float32 reference:

  A. i8c snapshot rule parity: I8C_SUM, I8C_N0, I8C_LAST, MAXDIFF, MAE,
     REL_L2_SQ, HEAD_REL_L2_SQ (v1.7.0 per-head arm), slots and stack bytes
  B. the v1.8.0 outlier-10x variant A/B (NumPy/PyTorch simulation, the same
     snapshot-quantizer round trip inside the Ershov-Last DFS):
       per-head (v1.7.0, shipped) | per-row | per-column (v1.8.0, shipped) |
       WHT 2D rotation (per-head int8, 1040 B slot) | row x col geometric
       (1536 B) | fp16 slots (2048 B, accuracy ceiling alternative)
     on uniform + outlier 10x, recording rel L2 / max abs / MAE and slot
     bytes per variant, so the C11 choice (per-column) can be audited.

Honest note on quantized parity: the INT8 snapshot rule is discontinuous at
rounding boundaries. Torch matches Kerna tightly; the NumPy reference's f32
state differs ~1e-6 and can flip one int8 code by 1 LSB (same note as v1.7).

Usage:
    python tests/test_v18_parity.py [--kernac ./kernac] [--cc zig|gcc] [--threads 4] [--json-out out.json]
Exits 3 with SKIP if torch is not importable.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_v14_parity as v14  # noqa: E402  (kerna_rand_* + parse_kv; also adds numpy path)

try:
    import torch  # noqa: E402
except Exception:  # pragma: no cover
    print("SKIP: torch not importable")
    sys.exit(3)

try:
    import numpy as np  # noqa: E402
except Exception:  # pragma: no cover
    np = None

import test_v17_parity as v17  # noqa: E402

FIXTURES = v17.FIXTURES


# ---- per-channel (per-column) INT8 round trip (v1.8.0 shipped rule) --------
def quant_state_i8c(S, H, dh):
    """Per-column symmetric INT8: scale_j = max_i |S[i,j]|/127, round half away
    from zero, clamp ±127, dequantize code[i,j]*scale_j. Mirrors the C kernel
    kerna_gdn_tree_pack_head_i8c / unpack_head_i8c."""
    if isinstance(S, np.ndarray):
        amax = np.max(np.abs(S), axis=1, keepdims=True).astype(np.float32)  # over rows i
        sc = (amax / np.float32(127.0)).astype(np.float32)
        inv = np.where(sc > 0.0, np.float32(1.0) / np.where(sc > 0.0, sc, np.float32(1.0)), np.float32(0.0)).astype(np.float32)
        z = np.clip((S * inv).astype(np.float32), np.float32(-127.0), np.float32(127.0))
        codes = np.sign(z) * np.floor(np.abs(z) + np.float32(0.5))
        codes = np.clip(codes, np.float32(-127.0), np.float32(127.0))
        return (codes * sc).astype(np.float32)
    amax = S.abs().amax(dim=1, keepdim=True)  # over rows i -> one scale per column j
    sc = amax / 127.0
    inv = torch.where(sc > 0.0, 1.0 / torch.where(sc > 0.0, sc, torch.ones_like(sc)), torch.zeros_like(sc))
    z = (S * inv).clamp(-127.0, 127.0)
    codes = torch.sign(z) * torch.floor(z.abs() + 0.5)
    codes = codes.clamp(-127.0, 127.0)
    return codes * sc


def quant_state_per_row(S, H, dh):
    """Per-row symmetric INT8 (rejected alternative): scale_i = max_j |S[i,j]|/127."""
    flat = S.reshape(S.shape[0], 1, -1) if False else S
    if isinstance(S, np.ndarray):
        amax = np.max(np.abs(S), axis=2, keepdims=True).astype(np.float32)
        sc = (amax / np.float32(127.0)).astype(np.float32)
        inv = np.where(sc > 0.0, np.float32(1.0) / np.where(sc > 0.0, sc, np.float32(1.0)), np.float32(0.0)).astype(np.float32)
        z = np.clip((S * inv).astype(np.float32), np.float32(-127.0), np.float32(127.0))
        codes = np.clip(np.sign(z) * np.floor(np.abs(z) + np.float32(0.5)), np.float32(-127.0), np.float32(127.0))
        return (codes * sc).astype(np.float32)
    amax = S.abs().amax(dim=2, keepdim=True)
    sc = amax / 127.0
    inv = torch.where(sc > 0.0, 1.0 / torch.where(sc > 0.0, sc, torch.ones_like(sc)), torch.zeros_like(sc))
    z = (S * inv).clamp(-127.0, 127.0)
    codes = (torch.sign(z) * torch.floor(z.abs() + 0.5)).clamp(-127.0, 127.0)
    return codes * sc


def wht2d(x, dh):
    """Normalized 2D Walsh-Hadamard (Sylvester) transform, dh power of two."""
    def wht1(t, dim):
        n = t.shape[dim]
        y = t
        h = 1
        while h < n:
            y = y.reshape(*y.shape[:dim], n // (2 * h), 2, h, *y.shape[dim + 1:])
            sl0 = y.narrow(dim + 1, 0, 1).squeeze(dim + 1)
            sl1 = y.narrow(dim + 1, 1, 1).squeeze(dim + 1)
            y = torch.stack([sl0 + sl1, sl0 - sl1], dim=dim + 1).reshape(t.shape)
            h *= 2
        return y / math.sqrt(n)
    return wht1(wht1(x, 1), 2)


def quant_state_wht2d(S, H, dh):
    """WHT-rotated per-head INT8 (rejected alternative): 2D WHT, per-head int8,
    inverse 2D WHT. Same 1,040 B slot as v1.7.0."""
    T = wht2d(S, dh)
    Q = v17.quant_state_i8(T, H, dh)
    return wht2d(Q, dh)


def quant_state_rowcol(S, H, dh):
    """Row x column geometric-mean scale (rejected alternative, 1,536 B/slot with
    f32 scales): scale_ij = sqrt(rowmax_i * colmax_j)/127."""
    amax_r = S.abs().amax(dim=2, keepdim=True)
    amax_c = S.abs().amax(dim=1, keepdim=True)
    sc = torch.sqrt(torch.clamp(amax_r * amax_c, min=1e-30)) / 127.0
    sc = torch.where(sc > 0.0, sc, torch.ones_like(sc))
    z = (S / sc).clamp(-127.0, 127.0)
    codes = (torch.sign(z) * torch.floor(z.abs() + 0.5)).clamp(-127.0, 127.0)
    return codes * sc


def quant_state_fp16(S, H, dh):
    """fp16 snapshot slot (accuracy-ceiling alternative, 2,048 B/slot)."""
    return S.half().float()


VARIANTS = [
    ("per_head_i8", v17.quant_state_i8, 1040),
    ("per_row_i8", quant_state_per_row, 1280),
    ("per_col_i8", quant_state_i8c, 1280),
    ("wht2d_i8", quant_state_wht2d, 1040),
    ("rowcol_i8", quant_state_rowcol, 1536),
    ("fp16", quant_state_fp16, 2048),
]


def tree_snapshot_ref(q, k, v, wb, wa, parents, st0, H, dh, quant_fn):
    """Design A DFS with a pluggable snapshot round trip (f32 working state)."""
    N = q.shape[0]
    children, roots, _E, _slots = v17.build_plan(parents)
    is_t = isinstance(q, torch.Tensor)
    outs = [None] * N
    S = st0.clone() if is_t else st0.copy()

    def walk(u):
        nonlocal S
        S, o = v17.step_state(S, q[u], k[u], v[u], wb[u], wa[u], H, dh)
        outs[u] = o
        ch = children[u]
        for idx, c in enumerate(ch):
            if idx < len(ch) - 1:
                snap = quant_fn(S, H, dh)
                walk(c)
                S = snap
            else:
                walk(c)

    for idx, r in enumerate(roots):
        if idx < len(roots) - 1:
            snap = quant_fn(S, H, dh)
            walk(r)
            S = snap
        else:
            walk(r)
    return torch.stack(outs, dim=0) if is_t else np.stack(outs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernac", default=str(ROOT / "kernac"))
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json-out")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="kerna-v18-parity-") as td:
        td = Path(td)
        src = ROOT / "tests" / "test_v18_ops.krn"
        binpath = td / "test_v18_ops.bin"
        cmd = [args.kernac, "build", str(src), "-o", str(binpath)]
        if args.cc:
            cmd += ["--cc", args.cc]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"kernac build failed:\n{p.stdout}\n{p.stderr}")
        env = dict(os.environ)
        env["KERNA_THREADS"] = str(args.threads)
        r = subprocess.run([str(binpath)], capture_output=True, text=True, env=env)
        if r.returncode != 0:
            raise RuntimeError(f"Kerna binary failed:\n{r.stdout}\n{r.stderr}")
        ker = v14.parse_kv(r.stdout)

        def kf(key):
            return float(ker[key])

        rows = []

        def check(name, kerna_val, ref_val, tol, engine):
            diff = abs(kerna_val - ref_val)
            ok = math.isfinite(diff) and diff <= tol
            rows.append({"metric": name, "engine": engine, "kerna": kerna_val,
                         "ref": ref_val, "abs_diff": diff, "tol": tol, "pass": ok})
            return ok

        engines = [("torch", torch)]
        if np is not None:
            engines.append(("numpy", np))

        fixtures_out = {}
        variant_table = {}

        for tag, spec in FIXTURES.items():
            N, H, dh = spec["N"], spec["H"], spec["dh"]
            if spec["kind"] == "bin":
                parents = [-1] + [(i - 1) // 2 for i in range(1, N)]
            elif spec["kind"] == "forest":
                parents = [-1, 0, 1, 2, -1, 4, 5, 6]
            else:
                parents = [-1] + [i - 1 for i in range(1, N)]
            _ch, _roots, _E, slots = v17.build_plan(parents)
            state_b = H * dh * dh * 4
            slot_c = H * (dh * dh + 4 * dh)
            slot_h = H * dh * dh + 4 * H
            check(f"{tag}_SLOTS", kf(f"{tag}_SLOTS"), float(slots), 0.0, "structure")
            check(f"{tag}_F32_STACK_BYTES", kf(f"{tag}_F32_STACK_BYTES"), float((1 + slots) * state_b), 0.0, "structure")
            check(f"{tag}_I8C_STACK_BYTES", kf(f"{tag}_I8C_STACK_BYTES"), float(state_b + slots * slot_c), 0.0, "structure")
            check(f"{tag}_HEAD_STACK_BYTES", kf(f"{tag}_HEAD_STACK_BYTES"), float(state_b + slots * slot_h), 0.0, "structure")

            fixture_variants = {}
            for eng, xp in engines:
                q, k, v, wb, wa, parents2, st0 = v17.make_fixture(xp, spec)
                out_f32, _ = v17.tree_f32_ref(q, k, v, wb, wa, parents2, st0, H, dh)
                out_c = tree_snapshot_ref(q, k, v, wb, wa, parents2, st0, H, dh, quant_state_i8c)
                out_h = tree_snapshot_ref(q, k, v, wb, wa, parents2, st0, H, dh, v17.quant_state_i8)
                st_c = v17.stats(out_c, out_f32)
                st_h = v17.stats(out_h, out_f32)

                def sval(t, eng=eng):
                    return float(t.sum()) if eng == "numpy" else float(t.sum().item())

                def flat(t, i, eng=eng):
                    ft = t.reshape(-1)
                    return float(ft[i]) if eng == "numpy" else float(ft[i].item())

                f32_sum = sval(out_f32)
                c_sum, h_sum = sval(out_c), sval(out_h)
                c_n0, c_last = flat(out_c, 0), flat(out_c, -1)
                scale = max(1.0, math.sqrt(N / 31.0))
                tol_f32 = 5e-4 * scale
                if eng == "torch":
                    tol_sum = 2.5e-3 * scale
                    tol_hsum = 2.5e-3 * scale
                else:
                    tol_sum = 6.0e-2 * scale
                    tol_hsum = 6.0e-2 * scale
                # v1.27.0: the decay-folded 2-pass dh=16 tree step shifts the f32
                # state by ~1e-7, moving one BIN127 node across a 0.5 int8
                # rounding boundary (BIN127_HEAD_SUM diff 0.0247, MAE 2e-6) for
                # BOTH references now -> both carry the one-code boundary-flip
                # tolerance on the per-head sum (MAE/MAXDIFF stay tight).
                if tag == "BIN127":
                    tol_hsum = 6.0e-2 * scale
                check(f"{tag}_F32_SUM", kf(f"{tag}_F32_SUM"), f32_sum, tol_f32, eng)
                check(f"{tag}_I8C_SUM", kf(f"{tag}_I8C_SUM"), c_sum, tol_sum, eng)
                check(f"{tag}_HEAD_SUM", kf(f"{tag}_HEAD_SUM"), h_sum, tol_hsum, eng)
                check(f"{tag}_I8C_N0", kf(f"{tag}_I8C_N0"), c_n0, 2e-3, eng)
                check(f"{tag}_I8C_LAST", kf(f"{tag}_I8C_LAST"), c_last, 2e-3, eng)
                check(f"{tag}_MAXDIFF", kf(f"{tag}_MAXDIFF"), st_c["max_abs"],
                      max(3e-4, 0.05 * st_c["max_abs"]), eng)
                check(f"{tag}_MAE", kf(f"{tag}_MAE"), st_c["mae"], 1e-4, eng)
                check(f"{tag}_REL_L2_SQ", kf(f"{tag}_REL_L2_SQ"), st_c["rel_l2_sq"],
                      max(5e-7, 0.03 * st_c["rel_l2_sq"]), eng)
                check(f"{tag}_HEAD_REL_L2_SQ", kf(f"{tag}_HEAD_REL_L2_SQ"), st_h["rel_l2_sq"],
                      max(5e-7, 0.03 * st_h["rel_l2_sq"]), eng)
                check(f"{tag}_HEAD_MAXDIFF", kf(f"{tag}_HEAD_MAXDIFF"), st_h["max_abs"],
                      max(3e-4, 0.05 * st_h["max_abs"]), eng)

                if eng == "torch":
                    for vname, qfn, sbytes in VARIANTS:
                        out_v = tree_snapshot_ref(q, k, v, wb, wa, parents2, st0, H, dh, qfn)
                        fixture_variants[vname] = {
                            "slot_bytes": sbytes,
                            "rel_l2": round(v17.stats(out_v, out_f32)["rel_l2"], 9),
                            "max_abs": round(v17.stats(out_v, out_f32)["max_abs"], 9),
                            "mae": round(v17.stats(out_v, out_f32)["mae"], 9),
                        }
                    variant_table[tag] = fixture_variants
                    fixtures_out[tag] = {
                        "N": N, "H": H, "dh": dh, "kind": spec["kind"],
                        "outlier": spec["outlier"], "slots": slots,
                        "stack_bytes_f32": (1 + slots) * state_b,
                        "stack_bytes_i8c_slots": state_b + slots * slot_c,
                        "stack_bytes_head_slots": state_b + slots * slot_h,
                        "slot_bytes_f32": state_b, "slot_bytes_i8c": slot_c, "slot_bytes_head": slot_h,
                        "per_slot_x_i8c": state_b / slot_c, "per_slot_x_head": state_b / slot_h,
                        "kerna_rel_l2": math.sqrt(max(kf(f"{tag}_REL_L2_SQ"), 0.0)),
                        "kerna_head_rel_l2": math.sqrt(max(kf(f"{tag}_HEAD_REL_L2_SQ"), 0.0)),
                        "kerna_i8c_gain_x": (math.sqrt(max(kf(f"{tag}_HEAD_REL_L2_SQ"), 0.0)) /
                                             math.sqrt(max(kf(f"{tag}_REL_L2_SQ"), 1e-30))),
                        "variants": fixture_variants,
                    }

        # robustness probe (torch only, OBIN63 shapes/seeds): single-sided outlier
        # patterns. k10x = q,k channel 0 x10 only (state ROW outlier); v10x = v
        # channel 3 x10 only (state COLUMN outlier). Not shipped fixtures — they
        # show which axis each scale variant fixes.
        probe_spec = dict(FIXTURES["OBIN63"])
        probe_N, probe_H, probe_dh = probe_spec["N"], probe_spec["H"], probe_spec["dh"]
        pattern_probe = {}
        for pat in ("k10x", "v10x"):
            qp, kp, vp, wbp, wap, parp, st0p = v17.make_fixture(torch, dict(probe_spec, outlier=False))
            D = probe_H * probe_dh
            kp = kp.reshape(probe_N, probe_H, probe_dh).clone()
            vp = vp.reshape(probe_N, probe_H, probe_dh).clone()
            if pat == "k10x":
                kp[:, :, 0] = kp[:, :, 0] * 10.0
            else:
                vp[:, :, 3] = vp[:, :, 3] * 10.0
            kp = kp.reshape(probe_N, D); vp = vp.reshape(probe_N, D)
            out_f32p, _ = v17.tree_f32_ref(qp, kp, vp, wbp, wap, parp, st0p, probe_H, probe_dh)
            pattern_probe[pat] = {}
            for vname, qfn, _sbytes in VARIANTS:
                out_v = tree_snapshot_ref(qp, kp, vp, wbp, wap, parp, st0p, probe_H, probe_dh, qfn)
                pattern_probe[pat][vname] = round(v17.stats(out_v, out_f32p)["rel_l2"], 9)

        # outlier-10x summary: shipped per-column vs shipped per-head vs alternatives
        def vrel(tag, vname):
            return variant_table[tag][vname]["rel_l2"]

        otags = ["OBIN31", "OBIN63", "OBIN127", "OBIN255"]
        utags = ["BIN31", "BIN63", "BIN127", "BIN255"]
        variant_summary = {
            "outlier10x_rel_l2_pct": {
                v: [round(vrel(t, v) * 100.0, 4) for t in otags] for v, _, _ in VARIANTS
            },
            "uniform_rel_l2_pct": {
                v: [round(vrel(t, v) * 100.0, 4) for t in utags] for v, _, _ in VARIANTS
            },
            "slot_bytes_dh16_H4": {v: b for v, _, b in VARIANTS},
            "per_slot_x_dh16": {v: round(4096.0 / b, 3) for v, _, b in VARIANTS},
            "bin255_stack_bytes_dh16": {v: 4096 + 7 * b for v, _, b in VARIANTS},
            "bin255_total_x_dh16": {v: round(32768.0 / (4096 + 7 * b), 3) for v, _, b in VARIANTS},
            "outlier_gain_vs_per_head": {
                v: [round(vrel(t, "per_head_i8") / max(vrel(t, v), 1e-30), 3) for t in otags]
                for v, _, _ in VARIANTS
            },
            "uniform_gain_vs_per_head": {
                v: [round(vrel(t, "per_head_i8") / max(vrel(t, v), 1e-30), 3) for t in utags]
                for v, _, _ in VARIANTS
            },
        }

        ok = all(x["pass"] for x in rows)
        n_t = sum(1 for x in rows if x["engine"] == "torch")
        n_np = sum(1 for x in rows if x["engine"] == "numpy")
        n_st = sum(1 for x in rows if x["engine"] == "structure")
        worst = max((x["abs_diff"] for x in rows), default=0.0)
        worst_t = max((x["abs_diff"] for x in rows if x["engine"] == "torch"), default=0.0)
        worst_np = max((x["abs_diff"] for x in rows if x["engine"] == "numpy"), default=0.0)
        print(f"engines: torch=yes ({n_t} checks), numpy={'yes' if np is not None else 'no'} ({n_np} checks), "
              f"structure={n_st} | threads={args.threads}")
        print(f"\n{'metric':<24} {'engine':>9} {'Kerna':>14} {'reference':>14} "
              f"{'abs_diff':>11} {'tol':>9}  result")
        for x in rows:
            print(f"{x['metric']:<24} {x['engine']:>9} {x['kerna']:>14.7g} {x['ref']:>14.7g} "
                  f"{x['abs_diff']:>11.3e} {x['tol']:>9.1e}  {'PASS' if x['pass'] else 'FAIL'}")
        print("\nv1.8.0 outlier-10x snapshot variant A/B (rel L2 %, OBIN31/63/127/255):")
        print(f"{'variant':<12}{'slotB':>7}{'outlier relL2 %':>34}{'uniform relL2 %':>34}")
        for v, _, b in VARIANTS:
            print(f"{v:<12}{b:>7}" + "".join(f"{x:>8.3f}" for x in variant_summary['outlier10x_rel_l2_pct'][v])
                  + "  " + "".join(f"{x:>8.3f}" for x in variant_summary['uniform_rel_l2_pct'][v]))
        print("\nrobustness probe (OBIN63 spec, single-sided outliers, rel L2 %):")
        for pat in ("k10x", "v10x"):
            print(f"  {pat:<10}" + "  ".join(f"{v}={pattern_probe[pat][v]*100:.3f}%" for v, _, _ in VARIANTS))
        print(f"\nparity: {sum(x['pass'] for x in rows)}/{len(rows)} pass, max abs diff {worst:.3e} "
              f"(torch {worst_t:.3e}, numpy {worst_np:.3e})")
        print("V18_PARITY_PASS" if ok else "V18_PARITY_FAIL")
        if args.json_out:
            Path(args.json_out).write_text(json.dumps({
                "passed": ok, "rows": rows, "numpy_available": np is not None,
                "torch_available": True, "max_abs_diff": worst,
                "max_abs_diff_torch": worst_t, "max_abs_diff_numpy": worst_np,
                "fixtures": fixtures_out,
                "variants": variant_table,
                "variant_summary": variant_summary,
                "outlier_pattern_probe": pattern_probe,
                "quantized_parity_note": (
                    "Per-channel INT8 snapshot quantization is discontinuous at 0.5 rounding boundaries: "
                    "torch matches Kerna I8C_SUM tightly; numpy's f32 state differs ~1e-6 and can flip one "
                    "int8 code by 1 LSB, so numpy sum checks carry a boundary-flip tolerance (as in v1.7)"),
            }, indent=2), encoding="utf-8")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
