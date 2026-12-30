#!/usr/bin/env python3
"""Numerical parity for Kerna v1.12.0 against NumPy / PyTorch references.

Covers the per-head hybrid GDN int8 kernel:

  gdn_step_hybrid_i8(q, k, v, wb, wa, Hst, modes, r, pos) -> [1, D]
      2-bit mode per head: 0 = dense_i8 (gdn_scan_i8 math, [dh x dh] int8
      state + f16 scale), 1 = ReBasis int8 factors rank r, 2 = ReBasis int8
      factors rank r/2 (gdn_step_rebasis_i8 math), packed in one flat word
      tensor [1, Wt] (no padding).
  gdn_hybrid_i8_dense(Hst, modes, r, dh, H) -> [H, dh*dh] materialiser
      (dense heads dequantised; ReBasis heads dequantised, MGS-QR
      re-orthonormalised with R absorbed into M, reconstructed as Q * M).

The reference routes each head of the fixtures to the existing NumPy /
PyTorch emulations of the two constituent kernels (test_v111_parity.py:
np_dense_run store="i8", np_rebasis_run i8=True and their torch twins) and
recomputes every metric printed by tests/test_v112_ops.krn:
  MIX  T=64 D=64 H=4 (dh=16) seeds 3101..3104, alpha pins 0.5/0.5/0.5/0.95:
       dense int8 scan, uniform r4 i8, hybrid modes=21 (3x r4 + dense),
       hybrid ladder modes=22 (r2 + 2x r4 + dense), hybrid all-r4 modes=85
  D32  T=32 D=64 H=2 (dh=32) seeds 3201..3204, alpha 0.5 / 0.95:
       uniform r4 i8, hybrid modes=1 (r4 + dense)

Usage:
    python tests/test_v112_parity.py [--kernac ./kernac] [--cc zig|gcc] [--threads 4] [--json-out out.json]
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

try:
    import torch  # noqa: E402
except Exception:  # pragma: no cover
    torch = None

import test_v14_parity as v14  # noqa: E402
import test_v111_parity as v111  # noqa: E402


def as_np(x):
    if torch is not None and torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def hybrid_run(q, k, v, wb, wa, modes, r, engine):
    """Per-head routed hybrid reference.  Returns (outs [T, D] np, dense_state [H, dh*dh] np)."""
    T, D = q.shape
    H = wb.shape[1]
    dh = D // H
    dense_run = v111.np_dense_run if engine == "numpy" else v111.th_dense_run
    reb_run = v111.np_rebasis_run if engine == "numpy" else v111.th_rebasis_run
    outs = np.zeros((T, D), dtype=np.float32)
    state = np.zeros((H, dh * dh), dtype=np.float32)
    for h in range(H):
        md = (modes >> (2 * h)) & 3
        sl = slice(h * dh, (h + 1) * dh)
        qh, kh, vh = q[:, sl], k[:, sl], v[:, sl]
        wbh, wah = wb[:, h:h + 1], wa[:, h:h + 1]
        if md == 0:
            o, S = dense_run(qh, kh, vh, wbh, wah, store="i8")
            outs[:, sl] = as_np(o).astype(np.float32)
            state[h] = as_np(S).reshape(-1).astype(np.float32)
        else:
            rr = r if md == 1 else r // 2
            o, U, M = reb_run(qh, kh, vh, wbh, wah, rr, i8=True)
            outs[:, sl] = as_np(o).astype(np.float32)
            # materialiser: dequantise stored codes, MGS-QR, dense = Q * (R M)
            udq = as_np(U)[0]
            mdq = as_np(M)[0]
            if engine == "numpy":
                udq = v111.np_q_int8_head(udq)
                mdq = v111.np_q_int8_head(mdq)
                Qm, Rm = v111.np_mgs_qr(udq)
                dense = np.asarray(Qm) @ (np.asarray(Rm) @ np.asarray(mdq))
            else:
                udq = v111.th_q_int8_head(torch.tensor(udq, dtype=torch.float32))
                mdq = v111.th_q_int8_head(torch.tensor(mdq, dtype=torch.float32))
                Qm, Rm = v111.th_mgs_qr(udq)
                dense = as_np(Qm @ (Rm @ mdq))
            state[h] = np.asarray(dense, dtype=np.float32).reshape(-1)
    return outs, state


def rel(a, b, hlo=0, hhi=None, dh=None):
    T, D = a.shape
    H = D // dh
    if hhi is None:
        hhi = H
    ah = a.reshape(T, H, dh)[:, hlo:hhi]
    bh = b.reshape(T, H, dh)[:, hlo:hhi]
    ss = float(np.sum((ah.astype(np.float64) - bh.astype(np.float64)) ** 2))
    rr = float(np.sum(bh.astype(np.float64) ** 2))
    return ss / rr


def rel_state(a, b, hlo=0, hhi=None, dh=None):
    H = a.shape[0]
    if hhi is None:
        hhi = H
    a2 = a.reshape(H, dh * dh)[hlo:hhi]
    b2 = b.reshape(H, dh * dh)[hlo:hhi]
    ss = float(np.sum((a2.astype(np.float64) - b2.astype(np.float64)) ** 2))
    rr = float(np.sum(b2.astype(np.float64) ** 2))
    return ss / rr


def build_refs(engine):
    if engine == "numpy":
        def randf(shape, seed, scale):
            return v111.np_rand(shape, seed, scale)
        dense_run = v111.np_dense_run
        reb4 = v111.np_rebasis_run
    else:
        def randf(shape, seed, scale):
            n = v111.np_rand(shape, seed, scale)
            return torch.tensor(np.asarray(n).tolist(), dtype=torch.float32).reshape(*shape)
        dense_run = v111.th_dense_run
        reb4 = v111.th_rebasis_run
    refs = {}
    l1 = {}

    # ---------------- MIX fixture ----------------
    qa = randf((64, 64), 3101, 0.4)
    ka = randf((64, 64), 3102, 0.4)
    va = randf((64, 64), 3103, 0.4)
    wb = randf((64, 4), 3104, 0.5)
    wa = np.zeros((64, 4), dtype=np.float32)
    wa[:, 3] = np.float32(2.944439)
    if engine != "numpy":
        wa = torch.tensor(wa.tolist(), dtype=torch.float32)
    sd, sdfin = dense_run(qa, ka, va, wb, wa, store="f32")
    sd = as_np(sd).astype(np.float32)
    sdfin = as_np(sdfin).reshape(4, 256).astype(np.float32)  # [H, dh*dh]
    l1["MIX"] = float(np.sum(np.abs(sd)))
    refs["MIX_SCAN_SUM"] = float(np.sum(sd, dtype=np.float64))

    o_d8, _ = dense_run(qa, ka, va, wb, wa, store="i8")
    o_d8 = as_np(o_d8).astype(np.float32)
    refs["MIX_DENSEI8_REL"] = rel(o_d8, sd, 0, 4, 16)
    refs["MIX_DENSEI8_SHORT_REL"] = rel(o_d8, sd, 0, 3, 16)
    refs["MIX_DENSEI8_LONG_REL"] = rel(o_d8, sd, 3, 4, 16)

    o_r4, _, _ = reb4(qa, ka, va, wb, wa, 4, i8=True)
    o_r4 = as_np(o_r4).astype(np.float32)
    refs["MIX_UNIR4_REL"] = rel(o_r4, sd, 0, 4, 16)
    refs["MIX_UNIR4_SHORT_REL"] = rel(o_r4, sd, 0, 3, 16)
    refs["MIX_UNIR4_LONG_REL"] = rel(o_r4, sd, 3, 4, 16)
    refs["MIX_UNIR4_SUM"] = float(np.sum(o_r4, dtype=np.float64))

    o_hyb, st_hyb = hybrid_run(qa, ka, va, wb, wa, 21, 4, engine)
    refs["MIX_HYB_REL"] = rel(o_hyb, sd, 0, 4, 16)
    refs["MIX_HYB_SHORT_REL"] = rel(o_hyb, sd, 0, 3, 16)
    refs["MIX_HYB_LONG_REL"] = rel(o_hyb, sd, 3, 4, 16)
    refs["MIX_HYB_SUM"] = float(np.sum(o_hyb, dtype=np.float64))
    refs["MIX_HYB_STATE_REL"] = rel_state(st_hyb, sdfin, 0, 4, 16)
    refs["MIX_HYB_STATE_SHORT_REL"] = rel_state(st_hyb, sdfin, 0, 3, 16)
    refs["MIX_HYB_STATE_LONG_REL"] = rel_state(st_hyb, sdfin, 3, 4, 16)

    o_lad, st_lad = hybrid_run(qa, ka, va, wb, wa, 22, 4, engine)
    refs["MIX_LADDER_REL"] = rel(o_lad, sd, 0, 4, 16)
    refs["MIX_LADDER_SHORT_REL"] = rel(o_lad, sd, 0, 3, 16)
    refs["MIX_LADDER_LONG_REL"] = rel(o_lad, sd, 3, 4, 16)
    refs["MIX_LADDER_SUM"] = float(np.sum(o_lad, dtype=np.float64))
    refs["MIX_LADDER_STATE_REL"] = rel_state(st_lad, sdfin, 0, 4, 16)

    o_all, st_all = hybrid_run(qa, ka, va, wb, wa, 85, 4, engine)
    refs["MIX_ALLR4_REL"] = rel(o_all, sd, 0, 4, 16)
    refs["MIX_ALLR4_SUM"] = float(np.sum(o_all, dtype=np.float64))
    # hybrid all-r4 must reproduce gdn_step_rebasis_i8 exactly (max abs diff)
    refs["MIX_ALLR4_EQ_R4_MAXDIFF"] = float(np.max(np.abs(o_all - o_r4)))
    refs["MIX_HYB_EQ_D8_MAXDIFF"] = float(np.max(np.abs(o_hyb[:, 48:64] - o_d8[:, 48:64])))
    refs["MIX_HYB_EQ_R4_MAXDIFF"] = float(np.max(np.abs(o_hyb[:, 0:48] - o_r4[:, 0:48])))

    # ---------------- D32 fixture ----------------
    qb = randf((32, 64), 3201, 0.4)
    kb = randf((32, 64), 3202, 0.4)
    vb = randf((32, 64), 3203, 0.4)
    wbb = randf((32, 2), 3204, 0.5)
    wab = np.zeros((32, 2), dtype=np.float32)
    wab[:, 1] = np.float32(2.944439)
    if engine != "numpy":
        wab = torch.tensor(wab.tolist(), dtype=torch.float32)
    sdb, sdfinb = dense_run(qb, kb, vb, wbb, wab, store="f32")
    sdb = as_np(sdb).astype(np.float32)
    sdfinb = as_np(sdfinb).reshape(2, 1024).astype(np.float32)
    l1["D32"] = float(np.sum(np.abs(sdb)))
    refs["D32_SCAN_SUM"] = float(np.sum(sdb, dtype=np.float64))

    o_r4b, _, _ = reb4(qb, kb, vb, wbb, wab, 4, i8=True)
    o_r4b = as_np(o_r4b).astype(np.float32)
    refs["D32_UNIR4_REL"] = rel(o_r4b, sdb, 0, 2, 32)
    refs["D32_UNIR4_SHORT_REL"] = rel(o_r4b, sdb, 0, 1, 32)
    refs["D32_UNIR4_LONG_REL"] = rel(o_r4b, sdb, 1, 2, 32)
    refs["D32_UNIR4_SUM"] = float(np.sum(o_r4b, dtype=np.float64))

    o_hybb, st_hybb = hybrid_run(qb, kb, vb, wbb, wab, 1, 4, engine)
    refs["D32_HYB_REL"] = rel(o_hybb, sdb, 0, 2, 32)
    refs["D32_HYB_SHORT_REL"] = rel(o_hybb, sdb, 0, 1, 32)
    refs["D32_HYB_LONG_REL"] = rel(o_hybb, sdb, 1, 2, 32)
    refs["D32_HYB_SUM"] = float(np.sum(o_hybb, dtype=np.float64))
    refs["D32_HYB_STATE_SHORT_REL"] = rel_state(st_hybb, sdfinb, 0, 1, 32)
    refs["D32_HYB_STATE_LONG_REL"] = rel_state(st_hybb, sdfinb, 1, 2, 32)
    return refs, l1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernac", default=str(ROOT / "kernac"))
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json-out")
    args = ap.parse_args()

    env = dict(os.environ)
    env["KERNA_THREADS"] = str(args.threads)
    if args.cc:
        env["KERNAC_CC"] = args.cc
    src = ROOT / "tests" / "test_v112_ops.krn"

    with tempfile.TemporaryDirectory(prefix="kerna-v112-parity-") as td:
        binp = Path(td) / "test_v112_ops"
        p = subprocess.run([args.kernac, "build", str(src), "-o", str(binp)], capture_output=True,
                           text=True, env=env)
        if p.returncode != 0:
            print(p.stderr)
            return 2
        r = subprocess.run([str(binp)], capture_output=True, text=True, env=env, timeout=900)
        kv = v14.parse_kv(r.stdout)
        if r.returncode != 0 or not kv:
            print(r.stdout[-2000:], r.stderr[-2000:])
            return 2

    rows = []
    engines = []
    if np is not None:
        engines.append("numpy")
    if torch is not None:
        engines.append("torch")

    for engine in engines:
        refs, l1 = build_refs(engine)
        for key, ref in refs.items():
            if key not in kv:
                rows.append({"metric": key, "engine": engine, "kerna": None, "ref": ref,
                             "abs_diff": float("inf"), "tol": 0.0, "pass": False})
                continue
            kerna = float(kv[key])
            ad = abs(kerna - ref)
            if key.endswith("_STATE_REL") or key.endswith("_STATE_SHORT_REL") or key.endswith("_STATE_LONG_REL"):
                tol = 1e-4
            elif key.endswith("_REL") or key.endswith("_SHORT_REL") or key.endswith("_LONG_REL"):
                tol = 5e-5
            elif key.endswith("_MAXDIFF"):
                tol = 1e-6
            elif key.endswith("_SUM"):
                scale = l1["MIX"] if key.startswith("MIX_") else l1["D32"]
                tol = 5e-4 * scale
            else:
                tol = 5e-4 * l1["MIX"]
            rows.append({"metric": key, "engine": engine, "kerna": kerna, "ref": ref,
                         "abs_diff": ad, "tol": tol, "pass": ad <= tol})

    ok = all(x["pass"] for x in rows)
    n = len(rows)
    worst = max((x["abs_diff"] for x in rows), default=0.0)
    print(f"engines: numpy={'yes' if np is not None else 'no'}, torch={'yes' if torch is not None else 'no'} "
          f"| threads={args.threads}")
    print(f"\n{'metric':<30} {'engine':>7} {'Kerna':>15} {'reference':>15} {'abs_diff':>11} {'tol':>9}  result")
    for x in rows:
        if x["kerna"] is None:
            print(f"{x['metric']:<30} {x['engine']:>7} {'MISSING':>15} {x['ref']:>15.7g} "
                  f"{'inf':>11} {x['tol']:>9.1e}  FAIL")
            continue
        print(f"{x['metric']:<30} {x['engine']:>7} {x['kerna']:>15.7g} {x['ref']:>15.7g} "
              f"{x['abs_diff']:>11.3e} {x['tol']:>9.1e}  {'PASS' if x['pass'] else 'FAIL'}")
    print(f"\nparity: {sum(x['pass'] for x in rows)}/{n} pass, max abs diff {worst:.3e}")
    print("V112_PARITY_PASS" if ok else "V112_PARITY_FAIL")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "passed": ok, "rows": rows, "numpy_available": np is not None,
            "torch_available": torch is not None,
            "note": ("Per-head routed hybrid reference built from the v1.11 constituent "
                     "emulations (dense_int8 + ReBasis i8 with MGS QR); NumPy uses the same "
                     "float64 cyclic Jacobi, PyTorch uses torch.linalg.eigh."),
        }, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
