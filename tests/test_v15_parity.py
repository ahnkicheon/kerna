#!/usr/bin/env python3
"""Numerical parity test for Kerna v1.5.0 against PyTorch.

Covers the v1.5.0 additions to `flash_attn_decode_gala_i84` on the fixtures of
tests/test_v15_ops.krn (D16, D16P, D8, D32, D64, TINY16, UNDER16):

  A. Packed IEEE binary16 scale mode (scale_f16=1):
     - exact parity against a PyTorch reference of the same quantization rule
       where the base scale s8 = f16(amax/127) and stage scale s4 = f16(amax_r/7)
       are round-tripped through torch.float16 (IEEE round-to-nearest-even,
       same as the Kerna software converter) BEFORE quantizing; codes use the
       round-tripped scales exactly like the C kernel.
     - dh=16 / dh=32 / dh=64 (AVX-512 1/2/4 chunk kernels) + dh=8 (256-bit)
       + pos_dims=16 (no key stage) + subnormal (TINY16) and underflow
       (UNDER16: s8 < 2^-25 rounds to 0 -> accuracy collapse) fixtures.
  B. Same-input A/B table (f32 flash / v1.2 INT8 / gala f32-scale / gala
     f16-scale) at dh=8, 16, 32, 64: max abs, MAE, rel L2, cache bytes,
     B/token, savings vs f32 GQA and MHA.
  C. f16-scale impact: Kerna f16 vs f32-scale gala output diff and the
     accuracy change per shape.

Kerna's deterministic xorshift32 `rand` is emulated bit-for-bit (shared with
test_v12_parity.py).

Usage:
    python tests/test_v15_parity.py [--kernac ./kernac] [--cc zig|gcc] [--threads 4]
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
import test_v12_parity as v12  # noqa: E402

FIXTURES = {
    # tag: (T, dq, dkv, hq, pos_dims, seeds, attn_scale, amp, has_i8)
    "D16": (64, 64, 32, 4, 4, (1201, 1202, 1203), 0.25, 0.4, True),
    "D16P": (64, 64, 32, 4, 16, (1201, 1202, 1203), 0.25, 0.4, False),
    "D8": (32, 64, 16, 8, 2, (1211, 1212, 1213), 0.35355339059, 0.4, True),
    "D32": (64, 128, 64, 4, 8, (1401, 1402, 1403), 0.1767766953, 0.4, True),
    "D64": (64, 256, 128, 4, 16, (1411, 1412, 1413), 0.125, 0.4, True),
    "TINY16": (32, 64, 32, 4, 4, (1421, 1422, 1423), 0.25, 0.001, False),
    "UNDER16": (16, 64, 32, 4, 4, (1431, 1432, 1433), 0.25, 0.000001, False),
}


def quant_gala_f16(x, dh, pos_dims):
    """Mixed 8b/4b KV quantization, v1.5.0 packed-f16-scale rule. x: [T, D].
    Per (row, head): s8 = f16(amax/127) (f16 overflow saturates to 65504),
    base INT8 codes against the stored s8; residual r = x - code*s8 on the
    content dims [0, dh-pos_dims) with s4 = f16(amax_r/7), INT4 codes against
    the stored s4; dims [dh-pos_dims, dh) stay base-only."""
    import torch
    T, D = x.shape
    H = D // dh
    xr = x.reshape(T, H, dh)

    def to_f16_sat(v):
        h = v.to(torch.float16).to(torch.float32)
        return torch.where(torch.isinf(h), torch.full_like(h, 65504.0), h)

    amax = xr.abs().amax(dim=-1, keepdim=True)
    s8 = to_f16_sat(amax / 127.0)
    inv8 = torch.where(s8 > 0, 1.0 / s8, torch.zeros_like(s8))
    y = xr * inv8
    c = (torch.sign(y) * torch.floor(y.abs() + 0.5)).clamp(-127, 127)
    base = c * s8
    nc = dh - pos_dims
    if nc <= 0:
        return base.reshape(T, D)
    r = xr[..., :nc] - base[..., :nc]
    amax_r = r.abs().amax(dim=-1, keepdim=True)
    s4 = to_f16_sat(amax_r / 7.0)
    inv4 = torch.where(s4 > 0, 1.0 / s4, torch.zeros_like(s4))
    yr = r * inv4
    w = (torch.sign(yr) * torch.floor(yr.abs() + 0.5)).clamp(-7, 7)
    out = base.clone()
    out[..., :nc] = base[..., :nc] + w * s4
    return out.reshape(T, D)


def quant_gala_f32scale(x, dh, pos_dims):
    """v1.3.0 f32-scale rule (same math as test_v13_parity.quant_gala)."""
    import torch
    T, D = x.shape
    H = D // dh
    xr = x.reshape(T, H, dh)
    amax = xr.abs().amax(dim=-1, keepdim=True)
    s8 = amax / 127.0
    inv8 = torch.where(s8 > 0, 1.0 / s8, torch.zeros_like(s8))
    y = xr * inv8
    c = (torch.sign(y) * torch.floor(y.abs() + 0.5)).clamp(-127, 127)
    base = c * s8
    nc = dh - pos_dims
    if nc <= 0:
        return base.reshape(T, D)
    r = xr[..., :nc] - base[..., :nc]
    amax_r = r.abs().amax(dim=-1, keepdim=True)
    s4 = amax_r / 7.0
    inv4 = torch.where(s4 > 0, 1.0 / s4, torch.zeros_like(s4))
    yr = r * inv4
    w = (torch.sign(yr) * torch.floor(yr.abs() + 0.5)).clamp(-7, 7)
    out = base.clone()
    out[..., :nc] = base[..., :nc] + w * s4
    return out.reshape(T, D)


def gala_attn_torch(q, k, v, period, scale, hq, pos_dims, f16_scale):
    dh = q.shape[1] // hq
    qr = v12.rope_torch(q, period, dh)
    kr = v12.rope_torch(k, period, dh)
    qf = quant_gala_f16 if f16_scale else quant_gala_f32scale
    kdq = qf(kr, dh, pos_dims)      # key: last pos_dims dims base-only
    vdq = qf(v, dh, 0)              # value: no positional part, all dims staged
    return v12.attn_from_rot_torch(qr, kdq, vdq, scale, hq)


def layout(dq, dkv, hq, pd, f16_scale):
    dh = dq // hq
    hkv = dkv // dh
    dkvw = dkv // 4
    swk = (hkv * (dh - pd) + 7) // 8
    swv = (hkv * dh + 7) // 8
    if f16_scale:
        rk = dkvw + swk + hkv
        rv = dkvw + swv + hkv
    else:
        rk = dkvw + swk + hkv + (hkv if hkv * (dh - pd) > 0 else 0)
        rv = dkvw + swv + 2 * hkv
    return {"row_words_k": rk, "row_words_v": rv, "pair_words": rk + rv,
            "pair_bytes": (rk + rv) * 4, "dh": dh, "hkv": hkv}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernac", default=str(ROOT / "kernac"))
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json-out")
    args = ap.parse_args()

    try:
        import torch
    except ImportError:
        print("SKIP: torch is not importable in this interpreter")
        return 3

    with tempfile.TemporaryDirectory(prefix="kerna-v15-parity-") as td:
        td = Path(td)
        src = ROOT / "tests" / "test_v15_ops.krn"
        binpath = td / "test_v15_ops.bin"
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
        ker = v12.parse_kv(r.stdout)

        def kf(key):
            return float(ker[key])

        rows = []

        def check(name, kerna_val, ref_val, tol):
            diff = abs(kerna_val - ref_val)
            ok = math.isfinite(diff) and diff <= tol
            rows.append({"metric": name, "kerna": kerna_val, "torch": ref_val,
                         "abs_diff": diff, "tol": tol, "pass": ok})

        acc = {}
        ab = {}
        impact = {}

        for tag, (T, dq, dkv, hq, pd, seeds, scale, amp, has_i8) in FIXTURES.items():
            q = v12.kerna_rand_tensor((T, dq), seeds[0], amp)
            k = v12.kerna_rand_tensor((T, dkv), seeds[1], amp)
            v = v12.kerna_rand_tensor((T, dkv), seeds[2], amp)
            f32 = v12.attn_torch(q, k, v, T, scale, hq)
            g32 = gala_attn_torch(q, k, v, T, scale, hq, pd, False)
            g16 = gala_attn_torch(q, k, v, T, scale, hq, pd, True)
            st_g32 = v12.err_stats(g32, f32)
            st_g16 = v12.err_stats(g16, f32)
            st = {"gala_f32scale": st_g32, "gala_f16scale": st_g16}
            if has_i8:
                i8 = v12.i8_attn_torch(q, k, v, T, scale, hq)
                st["i8"] = v12.err_stats(i8, f32)
                check(f"{tag}_I8_SUM", kf(f"{tag}_I8_SUM"), float(i8.sum()),
                      2e-4 * max(1.0, abs(float(i8.sum())) * 1e-3))
                check(f"{tag}_I8_MAXDIFF", kf(f"{tag}_I8_MAXDIFF"), st["i8"]["max_abs"], 1e-5)
                check(f"{tag}_I8_MAE", kf(f"{tag}_I8_MAE"), st["i8"]["mae"], 1e-6)
                check(f"{tag}_I8_REL_L2_SQ", kf(f"{tag}_I8_REL_L2_SQ"), st["i8"]["rel_l2"] ** 2,
                      max(2e-8, 1e-5 * st["i8"]["rel_l2"] ** 2))
                check(f"{tag}_I8_LAST", kf(f"{tag}_I8_LAST"), float(i8.reshape(-1)[-1]), 1e-5)

            for arm, stt, arr in (("G32", st_g32, g32), ("F16", st_g16, g16)):
                check(f"{tag}_{arm}_SUM", kf(f"{tag}_{arm}_SUM"), float(arr.sum()),
                      2e-4 * max(1.0, abs(float(arr.sum())) * 1e-3))
                check(f"{tag}_{arm}_MAXDIFF", kf(f"{tag}_{arm}_MAXDIFF"), stt["max_abs"], 1e-5)
                check(f"{tag}_{arm}_MAE", kf(f"{tag}_{arm}_MAE"), stt["mae"], 1e-6)
                check(f"{tag}_{arm}_REL_L2_SQ", kf(f"{tag}_{arm}_REL_L2_SQ"), stt["rel_l2"] ** 2,
                      max(2e-8, 1e-5 * stt["rel_l2"] ** 2))
                check(f"{tag}_{arm}_LAST", kf(f"{tag}_{arm}_LAST"), float(arr.reshape(-1)[-1]), 1e-5)

            fg = float((g16 - g32).abs().max())
            check(f"{tag}_F16_VS_G32_MAXDIFF", kf(f"{tag}_F16_VS_G32_MAXDIFF"), fg, 1e-5)

            l16 = layout(dq, dkv, hq, pd, True)
            l32 = layout(dq, dkv, hq, pd, False)
            check(f"{tag}_F16_CACHE_BYTES", kf(f"{tag}_F16_CACHE_BYTES"), float(T * l16["pair_bytes"]), 0.0)
            check(f"{tag}_F16_BPT", kf(f"{tag}_F16_BPT"), float(l16["pair_bytes"]), 0.0)
            check(f"{tag}_G32_CACHE_BYTES", kf(f"{tag}_G32_CACHE_BYTES"), float(T * l32["pair_bytes"]), 0.0)
            check(f"{tag}_G32_BPT", kf(f"{tag}_G32_BPT"), float(l32["pair_bytes"]), 0.0)
            check(f"{tag}_F32_CACHE_BYTES", kf(f"{tag}_F32_CACHE_BYTES"), float(2 * T * dkv * 4), 0.0)
            check(f"{tag}_MHA_BYTES", kf(f"{tag}_MHA_BYTES"), float(2 * T * dq * 4), 0.0)
            if has_i8:
                check(f"{tag}_I8_CACHE_BYTES", kf(f"{tag}_I8_CACHE_BYTES"),
                      float(2 * T * (dkv // 4 + l16["hkv"]) * 4), 0.0)

            acc[tag] = st
            if tag in ("D16", "D8", "D32", "D64", "D16P"):
                def rowf(s):
                    return {"max_abs": s["max_abs"], "mae": s["mae"], "rmse": s["rmse"],
                            "rel_l2": s["rel_l2"]}

                f32_b = 2.0 * T * dkv * 4
                i8_b = 2.0 * T * (dkv // 4 + l16["hkv"]) * 4 if has_i8 else None
                g32_b = float(T * l32["pair_bytes"])
                g16_b = float(T * l16["pair_bytes"])
                ab[tag] = {
                    "shape": {"T": T, "DQ": dq, "DKV": dkv, "hq": hq, "hkv": l16["hkv"],
                              "dh": l16["dh"], "pos_dims": pd, "amp": amp},
                    "f32": {"max_abs": 0.0, "mae": 0.0, "rmse": 0.0, "rel_l2": 0.0,
                            "cache_bytes": f32_b, "bytes_per_tok": f32_b / T},
                    "i8": ({**rowf(st["i8"]), "cache_bytes": i8_b, "bytes_per_tok": i8_b / T}
                           if has_i8 else None),
                    "gala_f32scale": {**rowf(st_g32), "cache_bytes": g32_b,
                                      "bytes_per_tok": g32_b / T,
                                      "row_words_k": l32["row_words_k"], "row_words_v": l32["row_words_v"]},
                    "gala_f16scale": {**rowf(st_g16), "cache_bytes": g16_b,
                                      "bytes_per_tok": g16_b / T,
                                      "row_words_k": l16["row_words_k"], "row_words_v": l16["row_words_v"]},
                    "mha_equivalent_bytes": 2.0 * T * dq * 4,
                    "f16_vs_f32scale_cache_x": g32_b / g16_b,
                    "f16_saved_bytes_per_tok": (g32_b - g16_b) / T,
                    "f16_vs_f32_gqa_x": f32_b / g16_b,
                    "f16_vs_i8_x": (g16_b / i8_b) if i8_b else None,
                }
                impact[tag] = {
                    "f16_vs_g32_maxdiff": fg,
                    "g32_rel_l2": st_g32["rel_l2"], "f16_rel_l2": st_g16["rel_l2"],
                    "rel_l2_ratio_f16_over_g32": (st_g16["rel_l2"] / st_g32["rel_l2"])
                    if st_g32["rel_l2"] > 0 else None,
                }

        ok = all(r["pass"] for r in rows)

        print(f"PyTorch {torch.__version__} | Kerna v1.5.0 f16-scale GALA + dh=32/64 parity | threads={args.threads}")
        print(f"\n{'metric':<28} {'Kerna':>16} {'reference':>16} {'abs_diff':>12} {'tol':>10}  result")
        for r in rows:
            print(f"{r['metric']:<28} {r['kerna']:>16.9g} {r['torch']:>16.9g} "
                  f"{r['abs_diff']:>12.3e} {r['tol']:>10.1e}  {'PASS' if r['pass'] else 'FAIL'}")
        print("\n== f32 vs i8 vs gala(f32 scale) vs gala(f16 scale) (torch reference of the exact rules) ==")
        for name, tbl in ab.items():
            print(f"  [{name}] {tbl['shape']}")
            arms = ["f32"] + (["i8"] if tbl["i8"] else []) + ["gala_f32scale", "gala_f16scale"]
            for kk in arms:
                e = tbl[kk]
                print(f"    {kk:<14} max_abs={e['max_abs']:.4e} mae={e['mae']:.4e} "
                      f"rel_l2={e['rel_l2']:.5e} bytes={e['cache_bytes']:.0f} ({e['bytes_per_tok']:.0f} B/tok)")
            print(f"    f16 vs f32-scale cache: {tbl['f16_vs_f32scale_cache_x']:.3f}x "
                  f"({tbl['f16_saved_bytes_per_tok']:.0f} B/tok saved); "
                  f"f16 vs f32 GQA {tbl['f16_vs_f32_gqa_x']:.2f}x smaller; "
                  + (f"f16 vs i8 {tbl['f16_vs_i8_x']:.2f}x larger" if tbl['f16_vs_i8_x'] else "i8 n/a"))
        print("\n== f16-scale impact (output diff vs f32-scale gala; rel L2 ratio) ==")
        for name, im in impact.items():
            print(f"  {name:<6} f16_vs_g32_maxdiff={im['f16_vs_g32_maxdiff']:.3e} "
                  f"g32_rel_l2={im['g32_rel_l2']:.4e} f16_rel_l2={im['f16_rel_l2']:.4e} "
                  f"ratio={im['rel_l2_ratio_f16_over_g32']:.3f}")
        print("\n== subnormal / underflow limits (input amplitude 1e-3 / 1e-6) ==")
        for name in ("TINY16", "UNDER16"):
            e = acc[name]
            print(f"  {name:<8} g32 rel_l2={e['gala_f32scale']['rel_l2']:.4e} "
                  f"f16 rel_l2={e['gala_f16scale']['rel_l2']:.4e} "
                  f"f16 max_abs={e['gala_f16scale']['max_abs']:.4e}")
        print(f"\nparity: {sum(r['pass'] for r in rows)}/{len(rows)} pass, "
              f"max abs diff {max(r['abs_diff'] for r in rows):.3e}")
        print("V15_PARITY_PASS" if ok else "V15_PARITY_FAIL")
        if args.json_out:
            Path(args.json_out).write_text(json.dumps({
                "passed": ok, "rows": rows, "accuracy": acc, "ab": ab,
                "f16_scale_impact": impact,
            }, indent=2))
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
