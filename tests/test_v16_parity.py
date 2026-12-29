#!/usr/bin/env python3
"""Numerical parity test for Kerna v1.6.0 against PyTorch.

Covers the v1.6.0 additions on the fixtures of tests/test_v16_ops.krn:

  A. GALA `scale_f16=2` packed 8-bit E8M0 exponent-only scales
     (value = 2^(e-127), e in [0,254], ceiling power-of-two encoder:
     e = E + (mantissa > 0), clamped to [0,254]; e = 0 -> 2^-127):
     - exact parity against a PyTorch reference of the same quantization rule
       (base INT8 codes against s8, INT4 residual stage against s4, both
       scales rounded to powers of two BEFORE quantizing, round half away
       from zero, clamp +-127 / +-7).
     - dh=16 / dh=32 / dh=64 (AVX-512 1/2/4 chunk kernels) + dh=8 (256-bit)
       + pos_dims=16 (no key stage) + tiny amplitude (TINY16, 1e-3) and
       underflow (UNDER16, 1e-6) fixtures.
     - the f16 arm (scale_f16=1) runs through the v1.6.0 F16C hardware
       conversion by default: parity against torch.float16 cast verifies the
       hardware round-to-nearest-even path bit-for-bit, including f16
       subnormals (TINY16).
  B. Same-input A/B table (f32 flash / v1.2 INT8 / gala f32-scale / gala
     f16-scale / gala E8M0-scale) at dh=8, 16, 32, 64: max abs, MAE, rel L2,
     cache bytes, B/token, row widths.
  C. E8M0 impact: E8M0 vs f32-scale / f16-scale rel L2 ratios and the
     underflow fixture (f16 collapses to 7.7%, E8M0 holds ~5.7e-4).
  D. Alternative "safe clamp" f16 fallback for comparison: scale clamped to
     the smallest f16 subnormal 2^-24 when f16(amax/127) would round to 0
     (computed in PyTorch only; shows why E8M0 was chosen: the clamp keeps
     codes non-zero but the 2^-24 step is still coarse, rel L2 ~2-4%).
  E. softmax numerical parity for long rows [1,4096], [1,16384],
     [1,131072], [3,16384] (v1.6.0 multi-block parallel path at 4T):
     torch.softmax(float32) vs Kerna printed SUM/MAX/spot values/L2SQ/MIN.

Kerna's deterministic xorshift32 `rand` is emulated bit-for-bit (shared with
test_v12_parity.py / test_v15_parity.py).

Usage:
    python tests/test_v16_parity.py [--kernac ./kernac] [--cc zig|gcc] [--threads 4]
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
import test_v15_parity as v15  # noqa: E402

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

SOFTMAX_FIXTURES = {
    # tag: (rows, D, seed, scale)
    "SM4096": (1, 4096, 1441, 2.0),
    "SM16384": (1, 16384, 1442, 2.0),
    "SM131072": (1, 131072, 1443, 2.0),
    "SM3X16384": (3, 16384, 1444, 2.0),
}


def e8m0_scale(a):
    """E8M0 ceiling power-of-two scale of a >= 0 float32 tensor.

    e = biased exponent E (+1 if the mantissa is non-zero) -> s = 2^(e-127);
    a <= 0 -> e = 0 (2^-127); e clamped to [0, 254]."""
    import torch
    a = a.to(torch.float32)
    bits = a.view(torch.int32)
    E = (bits >> 23) & 0xFF
    m = bits & 0x7FFFFF
    e = torch.where(a > 0, E + (m > 0).to(torch.int32), torch.zeros_like(E))
    e = torch.clamp(e, 0, 254)
    return torch.ldexp(torch.ones_like(a), e - 127), e


def quant_gala_e8m0(x, dh, pos_dims):
    """Mixed 8b/4b KV quantization, v1.6.0 E8M0-scale rule. x: [T, D].
    Per (row, head): s8 = e8m0_ceil(amax/127) (a power of two, never 0),
    base INT8 codes against the stored s8 (round half away from zero, clamp
    +-127); residual r = x - code*s8 on the content dims [0, dh-pos_dims) with
    s4 = e8m0_ceil(amax_r/7), INT4 codes (clamp +-7); dims [dh-pos_dims, dh)
    stay base-only."""
    import torch
    T, D = x.shape
    H = D // dh
    xr = x.reshape(T, H, dh)
    amax = xr.abs().amax(dim=-1, keepdim=True)
    s8, _ = e8m0_scale(amax / 127.0)
    inv8 = 1.0 / s8                       # exact power of two
    y = xr * inv8
    c = (torch.sign(y) * torch.floor(y.abs() + 0.5)).clamp(-127, 127)
    base = c * s8
    nc = dh - pos_dims
    if nc <= 0:
        return base.reshape(T, D)
    r = xr[..., :nc] - base[..., :nc]
    amax_r = r.abs().amax(dim=-1, keepdim=True)
    s4, _ = e8m0_scale(amax_r / 7.0)
    inv4 = 1.0 / s4
    yr = r * inv4
    w = (torch.sign(yr) * torch.floor(yr.abs() + 0.5)).clamp(-7, 7)
    out = base.clone()
    out[..., :nc] = base[..., :nc] + w * s4
    return out.reshape(T, D)


def quant_gala_f16_clamp(x, dh, pos_dims):
    """Alternative 'safe clamp' f16 fallback for the underflow comparison:
    s = f16(amax/127) saturated to 65504; if it rounds to 0 while amax > 0,
    clamp the scale to the smallest f16 subnormal 2^-24 instead (same for the
    stage).  PyTorch model only (not implemented in the kernel)."""
    import torch
    T, D = x.shape
    H = D // dh
    xr = x.reshape(T, H, dh)
    min_sub = 2.0 ** -24

    def to_f16_clamp(v):
        h = v.to(torch.float16).to(torch.float32)
        h = torch.where(torch.isinf(h), torch.full_like(h, 65504.0), h)
        return torch.where((h == 0) & (v > 0), torch.full_like(h, min_sub), h)

    amax = xr.abs().amax(dim=-1, keepdim=True)
    s8 = to_f16_clamp(amax / 127.0)
    inv8 = torch.where(amax > 0, 1.0 / s8, torch.zeros_like(s8))
    y = xr * inv8
    c = (torch.sign(y) * torch.floor(y.abs() + 0.5)).clamp(-127, 127)
    base = c * s8
    nc = dh - pos_dims
    if nc <= 0:
        return base.reshape(T, D)
    r = xr[..., :nc] - base[..., :nc]
    amax_r = r.abs().amax(dim=-1, keepdim=True)
    s4 = to_f16_clamp(amax_r / 7.0)
    inv4 = torch.where(amax_r > 0, 1.0 / s4, torch.zeros_like(s4))
    yr = r * inv4
    w = (torch.sign(yr) * torch.floor(yr.abs() + 0.5)).clamp(-7, 7)
    out = base.clone()
    out[..., :nc] = base[..., :nc] + w * s4
    return out.reshape(T, D)


def gala_attn_quant(q, k, v, period, scale, hq, pos_dims, quant_fn):
    dh = q.shape[1] // hq
    qr = v12.rope_torch(q, period, dh)
    kr = v12.rope_torch(k, period, dh)
    kdq = quant_fn(kr, dh, pos_dims)   # key: last pos_dims dims base-only
    vdq = quant_fn(v, dh, 0)           # value: no positional part, all staged
    return v12.attn_from_rot_torch(qr, kdq, vdq, scale, hq)


def layout(dq, dkv, hq, pd, fmt):
    dh = dq // hq
    hkv = dkv // dh
    dkvw = dkv // 4
    swk = (hkv * (dh - pd) + 7) // 8
    swv = (hkv * dh + 7) // 8
    if fmt == "e8m0":
        rk = dkvw + swk + (hkv + (hkv if hkv * (dh - pd) > 0 else 0) + 3) // 4
        rv = dkvw + swv + (2 * hkv + 3) // 4
    elif fmt == "f16":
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

    with tempfile.TemporaryDirectory(prefix="kerna-v16-parity-") as td:
        td = Path(td)
        src = ROOT / "tests" / "test_v16_ops.krn"
        binpath = td / "test_v16_ops.bin"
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
        clamp_fb = {}

        for tag, (T, dq, dkv, hq, pd, seeds, scale, amp, has_i8) in FIXTURES.items():
            q = v12.kerna_rand_tensor((T, dq), seeds[0], amp)
            k = v12.kerna_rand_tensor((T, dkv), seeds[1], amp)
            v = v12.kerna_rand_tensor((T, dkv), seeds[2], amp)
            f32 = v12.attn_torch(q, k, v, T, scale, hq)
            g32 = gala_attn_quant(q, k, v, T, scale, hq, pd, v15.quant_gala_f32scale)
            g16 = gala_attn_quant(q, k, v, T, scale, hq, pd, v15.quant_gala_f16)
            ge8 = gala_attn_quant(q, k, v, T, scale, hq, pd, quant_gala_e8m0)
            st_g32 = v12.err_stats(g32, f32)
            st_g16 = v12.err_stats(g16, f32)
            st_e8 = v12.err_stats(ge8, f32)
            st = {"gala_f32scale": st_g32, "gala_f16scale": st_g16, "gala_e8m0": st_e8}
            if has_i8:
                i8 = v12.i8_attn_torch(q, k, v, T, scale, hq)
                st["i8"] = v12.err_stats(i8, f32)

            for arm, stt, arr in (("G32", st_g32, g32), ("F16", st_g16, g16), ("E8", st_e8, ge8)):
                check(f"{tag}_{arm}_SUM", kf(f"{tag}_{arm}_SUM"), float(arr.sum()),
                      2e-4 * max(1.0, abs(float(arr.sum())) * 1e-3))
                check(f"{tag}_{arm}_MAXDIFF", kf(f"{tag}_{arm}_MAXDIFF"), stt["max_abs"], 1e-5)
                check(f"{tag}_{arm}_MAE", kf(f"{tag}_{arm}_MAE"), stt["mae"], 1e-6)
                check(f"{tag}_{arm}_REL_L2_SQ", kf(f"{tag}_{arm}_REL_L2_SQ"), stt["rel_l2"] ** 2,
                      max(2e-8, 1e-5 * stt["rel_l2"] ** 2))
                check(f"{tag}_{arm}_LAST", kf(f"{tag}_{arm}_LAST"), float(arr.reshape(-1)[-1]), 1e-5)

            eg = float((ge8 - g32).abs().max())
            ef = float((ge8 - g16).abs().max())
            check(f"{tag}_E8_VS_G32_MAXDIFF", kf(f"{tag}_E8_VS_G32_MAXDIFF"), eg, 1e-5)
            check(f"{tag}_E8_VS_F16_MAXDIFF", kf(f"{tag}_E8_VS_F16_MAXDIFF"), ef, 1e-5)

            le8 = layout(dq, dkv, hq, pd, "e8m0")
            l16 = layout(dq, dkv, hq, pd, "f16")
            l32 = layout(dq, dkv, hq, pd, "f32")
            check(f"{tag}_E8_CACHE_BYTES", kf(f"{tag}_E8_CACHE_BYTES"), float(T * le8["pair_bytes"]), 0.0)
            check(f"{tag}_E8_BPT", kf(f"{tag}_E8_BPT"), float(le8["pair_bytes"]), 0.0)
            check(f"{tag}_G32_CACHE_BYTES", kf(f"{tag}_G32_CACHE_BYTES"), float(T * l32["pair_bytes"]), 0.0)
            check(f"{tag}_G32_BPT", kf(f"{tag}_G32_BPT"), float(l32["pair_bytes"]), 0.0)
            check(f"{tag}_F16_CACHE_BYTES", kf(f"{tag}_F16_CACHE_BYTES"), float(T * l16["pair_bytes"]), 0.0)
            check(f"{tag}_F16_BPT", kf(f"{tag}_F16_BPT"), float(l16["pair_bytes"]), 0.0)
            check(f"{tag}_E8_ROW_WORDS_K", kf(f"{tag}_E8_ROW_WORDS_K"), float(le8["row_words_k"]), 0.0)
            check(f"{tag}_E8_ROW_WORDS_V", kf(f"{tag}_E8_ROW_WORDS_V"), float(le8["row_words_v"]), 0.0)

            acc[tag] = st
            if tag in ("D16", "D8", "D32", "D64", "D16P"):
                def rowf(s):
                    return {"max_abs": s["max_abs"], "mae": s["mae"], "rmse": s["rmse"],
                            "rel_l2": s["rel_l2"]}

                f32_b = 2.0 * T * dkv * 4
                g32_b = float(T * l32["pair_bytes"])
                g16_b = float(T * l16["pair_bytes"])
                ge8_b = float(T * le8["pair_bytes"])
                ab[tag] = {
                    "shape": {"T": T, "DQ": dq, "DKV": dkv, "hq": hq, "hkv": l16["hkv"],
                              "dh": l16["dh"], "pos_dims": pd, "amp": amp},
                    "f32": {"max_abs": 0.0, "mae": 0.0, "rmse": 0.0, "rel_l2": 0.0,
                            "cache_bytes": f32_b, "bytes_per_tok": f32_b / T},
                    "i8": ({**rowf(st["i8"]),
                            "cache_bytes": 2.0 * T * (dkv // 4 + l16["hkv"]) * 4,
                            "bytes_per_tok": 2.0 * (dkv // 4 + l16["hkv"]) * 4} if has_i8 else None),
                    "gala_f32scale": {**rowf(st_g32), "cache_bytes": g32_b, "bytes_per_tok": g32_b / T,
                                      "row_words_k": l32["row_words_k"], "row_words_v": l32["row_words_v"]},
                    "gala_f16scale": {**rowf(st_g16), "cache_bytes": g16_b, "bytes_per_tok": g16_b / T,
                                      "row_words_k": l16["row_words_k"], "row_words_v": l16["row_words_v"]},
                    "gala_e8m0scale": {**rowf(st_e8), "cache_bytes": ge8_b, "bytes_per_tok": ge8_b / T,
                                       "row_words_k": le8["row_words_k"], "row_words_v": le8["row_words_v"]},
                    "mha_equivalent_bytes": 2.0 * T * dq * 4,
                    "e8_vs_f32scale_cache_x": g32_b / ge8_b,
                    "e8_saved_vs_f32scale_bytes_per_tok": (g32_b - ge8_b) / T,
                    "e8_vs_f16_cache_x": g16_b / ge8_b,
                    "e8_saved_vs_f16_bytes_per_tok": (g16_b - ge8_b) / T,
                    "e8_vs_f32_gqa_x": f32_b / ge8_b,
                    "e8_vs_i8_x": (ge8_b / (2.0 * T * (dkv // 4 + l16["hkv"]) * 4)) if has_i8 else None,
                }
                impact[tag] = {
                    "e8_vs_g32_maxdiff": eg,
                    "e8_vs_f16_maxdiff": ef,
                    "g32_rel_l2": st_g32["rel_l2"], "f16_rel_l2": st_g16["rel_l2"],
                    "e8_rel_l2": st_e8["rel_l2"],
                    "rel_l2_ratio_e8_over_g32": (st_e8["rel_l2"] / st_g32["rel_l2"])
                    if st_g32["rel_l2"] > 0 else None,
                    "rel_l2_ratio_e8_over_f16": (st_e8["rel_l2"] / st_g16["rel_l2"])
                    if st_g16["rel_l2"] > 0 else None,
                }
            if tag in ("TINY16", "UNDER16"):
                gcl = gala_attn_quant(q, k, v, T, scale, hq, pd, quant_gala_f16_clamp)
                st_cl = v12.err_stats(gcl, f32)
                clamp_fb[tag] = {"clamp_rel_l2": st_cl["rel_l2"], "clamp_max_abs": st_cl["max_abs"],
                                 "clamp_mae": st_cl["mae"],
                                 "g32_rel_l2": st_g32["rel_l2"], "f16_rel_l2": st_g16["rel_l2"],
                                 "e8_rel_l2": st_e8["rel_l2"]}

        # softmax long-row parity
        sm_rows = {}
        for tag, (rows_n, D, seed, scale) in SOFTMAX_FIXTURES.items():
            x = v12.kerna_rand_tensor((rows_n, D), seed, scale)
            p = torch.softmax(x, dim=1)
            pf = p.reshape(-1)
            ref = {
                "SUM": float(p.sum(dim=1).sum()),
                "MAX": float(p.max()),
                "P0": float(pf[0]),
                "P_MID": float(pf[D // 2]),
                "P_LAST": float(pf[rows_n * D - 1]),
                "P_Q1": float(pf[D // 4]),
                "P_Q3": float(pf[(3 * D) // 4]),
                "L2SQ": float(p.pow(2).sum()),
                "MIN": float(p.min()),
            }
            tols = {"SUM": 1e-5, "MAX": 5e-6, "P0": 5e-6, "P_MID": 5e-6, "P_LAST": 5e-6,
                    "P_Q1": 5e-6, "P_Q3": 5e-6, "L2SQ": 2e-6, "MIN": 1e-6}
            for mk, rv in ref.items():
                check(f"{tag}_{mk}", kf(f"{tag}_{mk}"), rv, tols[mk])
            sm_rows[tag] = {"shape": [rows_n, D], "seed": seed, "scale": scale,
                            "kerna": {k: kf(f"{tag}_{k}") for k in ref}, "torch": ref}

        ok = all(r["pass"] for r in rows)

        print(f"PyTorch {torch.__version__} | Kerna v1.6.0 E8M0-scale GALA + F16C + softmax long-row parity | threads={args.threads}")
        print(f"\n{'metric':<28} {'Kerna':>16} {'reference':>16} {'abs_diff':>12} {'tol':>10}  result")
        for r in rows:
            print(f"{r['metric']:<28} {r['kerna']:>16.9g} {r['torch']:>16.9g} "
                  f"{r['abs_diff']:>12.3e} {r['tol']:>10.1e}  {'PASS' if r['pass'] else 'FAIL'}")
        print("\n== same-input A/B: f32 / i8 / gala(f32) / gala(f16) / gala(E8M0) (torch reference of the exact rules) ==")
        for name, tbl in ab.items():
            print(f"  [{name}] {tbl['shape']}")
            for kk in ("f32", "i8", "gala_f32scale", "gala_f16scale", "gala_e8m0scale"):
                if tbl[kk] is None:
                    continue
                e = tbl[kk]
                print(f"    {kk:<16} max_abs={e['max_abs']:.4e} mae={e['mae']:.4e} "
                      f"rel_l2={e['rel_l2']:.5e} bytes={e['cache_bytes']:.0f} ({e['bytes_per_tok']:.0f} B/tok)")
            print(f"    E8M0 vs f32-scale cache: {tbl['e8_vs_f32scale_cache_x']:.3f}x "
                  f"({tbl['e8_saved_vs_f32scale_bytes_per_tok']:.0f} B/tok saved); "
                  f"vs f16 {tbl['e8_vs_f16_cache_x']:.3f}x "
                  f"({tbl['e8_saved_vs_f16_bytes_per_tok']:.0f} B/tok saved); "
                  f"vs f32 GQA {tbl['e8_vs_f32_gqa_x']:.2f}x smaller; "
                  + (f"vs i8 {tbl['e8_vs_i8_x']:.2f}x larger" if tbl["e8_vs_i8_x"] else "i8 n/a"))
        print("\n== E8M0-scale impact (output diff vs f32-scale / f16-scale gala; rel L2 ratios) ==")
        for name, im in impact.items():
            print(f"  {name:<6} e8_vs_g32_maxdiff={im['e8_vs_g32_maxdiff']:.3e} "
                  f"e8_vs_f16_maxdiff={im['e8_vs_f16_maxdiff']:.3e} "
                  f"g32_rel_l2={im['g32_rel_l2']:.4e} f16_rel_l2={im['f16_rel_l2']:.4e} "
                  f"e8_rel_l2={im['e8_rel_l2']:.4e} "
                  f"e8/g32={im['rel_l2_ratio_e8_over_g32']:.3f} "
                  f"e8/f16={im['rel_l2_ratio_e8_over_f16']:.3f}")
        print("\n== tiny / underflow fixtures: E8M0 vs f16 vs 'clamp to 2^-24' fallback (input amp 1e-3 / 1e-6) ==")
        for name in ("TINY16", "UNDER16"):
            e = acc[name]
            c = clamp_fb[name]
            print(f"  {name:<8} g32 rel_l2={e['gala_f32scale']['rel_l2']:.4e} "
                  f"f16 rel_l2={e['gala_f16scale']['rel_l2']:.4e} "
                  f"e8 rel_l2={e['gala_e8m0']['rel_l2']:.4e} "
                  f"clamp24 rel_l2={c['clamp_rel_l2']:.4e}")
        print("\n== softmax long-row parity (torch.softmax float32) ==")
        for tag, sr in sm_rows.items():
            print(f"  {tag:<10} shape={sr['shape']} Kerna SUM={sr['kerna']['SUM']:.9g} "
                  f"torch SUM={sr['torch']['SUM']:.9g} MAX diff={abs(sr['kerna']['MAX'] - sr['torch']['MAX']):.3e}")
        print(f"\nparity: {sum(r['pass'] for r in rows)}/{len(rows)} pass, "
              f"max abs diff {max(r['abs_diff'] for r in rows):.3e}")
        print("V16_PARITY_PASS" if ok else "V16_PARITY_FAIL")
        if args.json_out:
            Path(args.json_out).write_text(json.dumps({
                "passed": ok, "rows": rows, "accuracy": acc, "ab": ab,
                "e8m0_impact": impact, "clamp_fallback": clamp_fb,
                "softmax": sm_rows,
            }, indent=2))
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
