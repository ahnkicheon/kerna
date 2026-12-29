#!/usr/bin/env python3
"""Numerical parity test for Kerna v1.3.0 against PyTorch.

Covers:
  A. flash_attn_decode_gala_i84 on the fixtures of tests/test_v13_ops.krn
     (GL42 4:2 dh=16 pos_dims=4, GL42P pos_dims=16 (no key stage), GL82 8:2 dh=8
     pos_dims=2, GL1 single-head default args, OUT42 outlier-10x):
     - exact parity against a PyTorch reference of the same quantization rule
       (per (row, head) symmetric INT8 base scale = amax/127, round half away
       from zero, clamp +-127; residual on the NC content dims quantized as
       symmetric INT4 with its own per-head scale = amax_r/7, clamp +-7; the
       last pos_dims key dims of every head stay at base INT8 only; all value
       dims are stage-refined). Attention is causal over 0..pos as in
       test_v12_parity.py.
     - accuracy vs the f32 flash attention reference (max abs, MAE, RMSE,
       relative L2) for the f32 / INT8 (v1.2) / mixed 8b/4b (v1.3) arms
  B. The f32 vs i8 vs mixed A/B table on identical inputs (uniform + outlier
     10x, GQA 4:2 dh=16 T=64 and GQA 8:2 dh=8 T=32): max abs, MAE, RMSE,
     rel L2, cache bytes and B/token.
  C. pos_dims sweep (key positional protection) on the uniform dh=16 fixture:
     accuracy and cache bytes for pos_dims = 0/2/4/8/16.

Kerna's deterministic xorshift32 `rand` is emulated bit-for-bit (shared with
test_v12_parity.py).

Usage:
    python tests/test_v13_parity.py [--kernac ./kernac] [--cc zig|gcc] [--threads 4]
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
import test_v12_parity as v12  # noqa: E402  (shared rand emulation + attention refs)


def quant_gala(x, dh, pos_dims):
    """Mixed 8b/4b KV quantization (v1.3.0 rule). x: [T, D].
    Per (row, head): base INT8 (s8 = amax/127) + stage INT4 residual on dims
    [0, dh-pos_dims) (s4 = amax_r/7); dims [dh-pos_dims, dh) stay base-only."""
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


def gala_attn_torch(q, k, v, period, scale, hq, pos_dims):
    dh = q.shape[1] // hq
    qr = v12.rope_torch(q, period, dh)
    kr = v12.rope_torch(k, period, dh)
    kdq = quant_gala(kr, dh, pos_dims)      # key: last pos_dims dims base-only
    vdq = quant_gala(v, dh, 0)              # value: no positional part, all dims staged
    return v12.attn_from_rot_torch(qr, kdq, vdq, scale, hq)


def gala_layout(dq, dkv, hq, pos_dims):
    """Analytic cache bytes: kcache [CAP, ROW_WK] + vcache [CAP, ROW_WV] f32."""
    dh = dq // hq
    hkv = dkv // dh
    nc_k = dh - pos_dims
    ncont_k = hkv * nc_k
    sw_k = (ncont_k + 7) // 8               # stage nibble words, key
    rw_k = dkv // 4 + sw_k + hkv + (hkv if ncont_k > 0 else 0)
    ncont_v = hkv * dh
    sw_v = (ncont_v + 7) // 8               # stage nibble words, value
    rw_v = dkv // 4 + sw_v + hkv + hkv
    return {"row_words_k": rw_k, "row_words_v": rw_v,
            "row_pair_words": rw_k + rw_v,
            "row_pair_bytes": (rw_k + rw_v) * 4,
            "ncont_k": ncont_k, "ncont_v": ncont_v, "sw_k": sw_k, "sw_v": sw_v}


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

    with tempfile.TemporaryDirectory(prefix="kerna-v13-parity-") as td:
        td = Path(td)
        src = ROOT / "tests" / "test_v13_ops.krn"
        binpath = td / "test_v13_ops.bin"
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

        def kf(k):
            return float(ker[k])

        rows = []

        def check(name, kerna_val, ref_val, tol):
            diff = abs(kerna_val - ref_val)
            ok = math.isfinite(diff) and diff <= tol
            rows.append({"metric": name, "kerna": kerna_val, "torch": ref_val,
                         "abs_diff": diff, "tol": tol, "pass": ok})

        # ================= A. fixtures =================
        def fixture(tag, q, k, v, period, scale, hq, pos_dims, keep_outlier=False,
                    has_i8=True, alt_ref=False):
            dh = q.shape[1] // hq
            f32 = v12.attn_torch(q, k, v, period, scale, hq)
            gala = gala_attn_torch(q, k, v, period, scale, hq, pos_dims)
            st_g = v12.err_stats(gala, f32)
            st = {"gala_i84": st_g}
            if has_i8:
                i8 = v12.i8_attn_torch(q, k, v, period, scale, hq)
                st["i8"] = v12.err_stats(i8, f32)
                suffix = f"I8_{tag[len('GL'):]}" if tag.startswith("GL") else f"{tag}_I8"
                check(f"{tag}_I8_SUM", kf(f"{suffix}_SUM"), float(i8.sum()),
                      2e-4 * max(1.0, abs(float(i8.sum())) * 1e-3))
                if f"{suffix}_MAXDIFF" in ker:
                    check(f"{tag}_I8_MAXDIFF", kf(f"{suffix}_MAXDIFF"), st["i8"]["max_abs"], 1e-5)
                    check(f"{tag}_I8_MAE", kf(f"{suffix}_MAE"), st["i8"]["mae"], 1e-6)
                    check(f"{tag}_I8_REL_L2_SQ", kf(f"{suffix}_REL_L2_SQ"), st["i8"]["rel_l2"] ** 2, 2e-7)
            check(f"{tag}_SUM", kf(f"{tag}_SUM"), float(gala.sum()), 2e-4 * max(1.0, abs(float(gala.sum())) * 1e-3))
            if f"{tag}_LAST" in ker:
                check(f"{tag}_LAST", kf(f"{tag}_LAST"), float(gala.reshape(-1)[-1]), 1e-5)
            check(f"{tag}_MAXDIFF", kf(f"{tag}_MAXDIFF"), st_g["max_abs"], 1e-5)
            if f"{tag}_MAE" in ker:
                check(f"{tag}_MAE", kf(f"{tag}_MAE"), st_g["mae"], 1e-6)
            if f"{tag}_RMSE_SQ" in ker:
                check(f"{tag}_RMSE_SQ", kf(f"{tag}_RMSE_SQ"), st_g["rmse"] ** 2, 5e-10)
                check(f"{tag}_REL_L2_SQ", kf(f"{tag}_REL_L2_SQ"), st_g["rel_l2"] ** 2, 2e-8)
            return st

        acc = {}

        # GL42: T=64 DQ=64 DKV=32 hq=4 hkv=2 dh=16 pos_dims=4 (seeds 1201-1203)
        q = v12.kerna_rand_tensor((64, 64), 1201, 0.4)
        k = v12.kerna_rand_tensor((64, 32), 1202, 0.4)
        v = v12.kerna_rand_tensor((64, 32), 1203, 0.4)
        acc["GL42"] = fixture("GL42", q, k, v, 64, 0.25, 4, 4)
        lay42 = gala_layout(64, 32, 4, 4)
        check("GL42_CACHE_BYTES", kf("GL42_CACHE_BYTES"), 64.0 * lay42["row_pair_bytes"], 0.0)
        check("GL42_F32_CACHE_BYTES", kf("GL42_F32_CACHE_BYTES"), 2.0 * 64 * 32 * 4, 0.0)
        check("GL42_MHA_BYTES", kf("GL42_MHA_BYTES"), 2.0 * 64 * 64 * 4, 0.0)
        check("GL42_I8_CACHE_BYTES", kf("GL42_I8_CACHE_BYTES"), 2.0 * 64 * (32 // 4 + 2) * 4, 0.0)
        check("GL42_SAVED_PCT", kf("GL42_SAVED_PCT"), (1.0 - 7936.0 / 32768.0) * 100.0, 1e-9)
        check("GL42_RATIO_VS_F32", kf("GL42_RATIO_VS_F32"), 16384.0 / 7936.0, 1e-6)
        check("GL42_VS_I8", kf("GL42_VS_I8"), 7936.0 / 5120.0, 1e-6)
        check("GL42_BYTES_PER_TOK", kf("GL42_BYTES_PER_TOK"), 124.0, 0.0)

        # GL42P: same inputs, pos_dims=16 (all key dims positional -> K has no stage)
        acc["GL42P"] = fixture("GL42P", q, k, v, 64, 0.25, 4, 16, has_i8=False)
        lay42p = gala_layout(64, 32, 4, 16)
        check("GL42P_LAYOUT", kf("GL42P_CACHE_BYTES"),
              64.0 * (lay42p["row_words_k"] + lay42["row_words_v"]) * 4, 0.0)
        check("GL42P_CACHE_BYTES", kf("GL42P_CACHE_BYTES"), 64.0 * 26.0 * 4.0, 0.0)

        # OUT42: outlier 10x, same shape (seeds 1301-1303)
        q_o = v12.kerna_rand_tensor((64, 64), 1301, 0.4)
        k_o = v12.kerna_rand_tensor((64, 32), 1302, 0.4)
        v_o = v12.kerna_rand_tensor((64, 32), 1303, 0.4)
        k_o = k_o.reshape(64, 2, 16)
        k_o[:, :, 0] *= 10.0
        k_o = k_o.reshape(64, 32)
        v_o = v_o.reshape(64, 2, 16)
        v_o[:, :, 3] *= 10.0
        v_o = v_o.reshape(64, 32)
        f32_o = v12.attn_torch(q_o, k_o, v_o, 64, 0.25, 4)
        gala_o = gala_attn_torch(q_o, k_o, v_o, 64, 0.25, 4, 4)
        i8_o = v12.i8_attn_torch(q_o, k_o, v_o, 64, 0.25, 4)
        st_go = v12.err_stats(gala_o, f32_o)
        st_io = v12.err_stats(i8_o, f32_o)
        acc["OUT42"] = {"gala_i84": st_go, "i8": st_io}
        check("OUT42_SUM", kf("OUT42_SUM"), float(gala_o.sum()), 2e-4)
        check("OUT42_MAXDIFF", kf("OUT42_MAXDIFF"), st_go["max_abs"], 1e-5)
        check("OUT42_MAE", kf("OUT42_MAE"), st_go["mae"], 1e-6)
        check("OUT42_RMSE_SQ", kf("OUT42_RMSE_SQ"), st_go["rmse"] ** 2, 5e-10)
        check("OUT42_REL_L2_SQ", kf("OUT42_REL_L2_SQ"), st_go["rel_l2"] ** 2, 2e-7)
        check("OUT42_I8_SUM", kf("OUT42_I8_SUM"), float(i8_o.sum()), 2e-4)
        check("OUT42_I8_MAXDIFF", kf("OUT42_I8_MAXDIFF"), st_io["max_abs"], 1e-6)
        check("OUT42_I8_MAE", kf("OUT42_I8_MAE"), st_io["mae"], 1e-6)
        check("OUT42_I8_RMSE_SQ", kf("OUT42_I8_RMSE_SQ"), st_io["rmse"] ** 2, 5e-10)
        check("OUT42_I8_REL_L2_SQ", kf("OUT42_I8_REL_L2_SQ"), st_io["rel_l2"] ** 2, 2e-7)

        # GL82: T=32 DQ=64 DKV=16 hq=8 hkv=2 dh=8 pos_dims=2 (seeds 1211-1213)
        q8 = v12.kerna_rand_tensor((32, 64), 1211, 0.4)
        k8 = v12.kerna_rand_tensor((32, 16), 1212, 0.4)
        v8 = v12.kerna_rand_tensor((32, 16), 1213, 0.4)
        acc["GL82"] = fixture("GL82", q8, k8, v8, 32, 0.35355339059, 8, 2)
        lay82 = gala_layout(64, 16, 8, 2)
        check("GL82_CACHE_BYTES", kf("GL82_CACHE_BYTES"), 32.0 * lay82["row_pair_bytes"], 0.0)
        check("GL82_F32_CACHE_BYTES", kf("GL82_F32_CACHE_BYTES"), 2.0 * 32 * 16 * 4, 0.0)
        check("GL82_MHA_BYTES", kf("GL82_MHA_BYTES"), 2.0 * 32 * 64 * 4, 0.0)
        check("GL82_I8_CACHE_BYTES", kf("GL82_I8_CACHE_BYTES"), 2.0 * 32 * (16 // 4 + 2) * 4, 0.0)
        check("GL82_SAVED_PCT", kf("GL82_SAVED_PCT"), (1.0 - 2560.0 / 16384.0) * 100.0, 1e-9)
        check("GL82_RATIO_VS_F32", kf("GL82_RATIO_VS_F32"), 4096.0 / 2560.0, 1e-6)
        check("GL82_VS_I8", kf("GL82_VS_I8"), 2560.0 / 1536.0, 1e-6)
        check("GL82_BYTES_PER_TOK", kf("GL82_BYTES_PER_TOK"), 80.0, 0.0)

        # GL1: T=16 D=16 single head, default args (pos_dims default = 4)
        q1 = v12.kerna_rand_tensor((16, 16), 1221, 0.4)
        k1 = v12.kerna_rand_tensor((16, 16), 1222, 0.4)
        v1 = v12.kerna_rand_tensor((16, 16), 1223, 0.4)
        acc["GL1"] = fixture("GL1", q1, k1, v1, 16, 0.25, 1, 4, has_i8=False)
        lay1 = gala_layout(16, 16, 1, 4)
        check("GL1_CACHE_BYTES", kf("GL1_CACHE_BYTES"), 16.0 * lay1["row_pair_bytes"], 0.0)
        check("GL1_F32_CACHE_BYTES", kf("GL1_F32_CACHE_BYTES"), 2.0 * 16 * 16 * 4, 0.0)
        check("GL1_I8_CACHE_BYTES", kf("GL1_I8_CACHE_BYTES"), 2.0 * 16 * (16 // 4 + 1) * 4, 0.0)

        # ================= B. f32 vs i8 vs mixed A/B table =================
        def ab_row(tag, q_, k_, v_, period, scale, hq, pos_dims, T, DKV, DQ):
            dh = DQ // hq
            hkv = DKV // dh
            f32 = v12.attn_torch(q_, k_, v_, period, scale, hq)
            i8 = v12.i8_attn_torch(q_, k_, v_, period, scale, hq)
            gala = gala_attn_torch(q_, k_, v_, period, scale, hq, pos_dims)
            lay = gala_layout(DQ, DKV, hq, pos_dims)
            f32_b = 2.0 * T * DKV * 4
            i8_b = 2.0 * T * (DKV // 4 + hkv) * 4
            gl_b = float(T * lay["row_pair_bytes"])
            def rowf(st):
                return {"max_abs": st["max_abs"], "mae": st["mae"], "rmse": st["rmse"],
                        "rel_l2": st["rel_l2"]}
            return {
                "shape": {"T": T, "DQ": DQ, "DKV": DKV, "hq": hq, "hkv": hkv, "dh": dh,
                          "pos_dims": pos_dims,
                          "key_content_dims": lay["ncont_k"], "value_content_dims": lay["ncont_v"],
                          "key_row_words": lay["row_words_k"], "value_row_words": lay["row_words_v"]},
                "f32": {**rowf(v12.err_stats(f32, f32)), "cache_bytes": f32_b, "bytes_per_tok": f32_b / T},
                "i8": {**rowf(v12.err_stats(i8, f32)), "cache_bytes": i8_b, "bytes_per_tok": i8_b / T},
                "gala_i84": {**rowf(v12.err_stats(gala, f32)), "cache_bytes": gl_b,
                             "bytes_per_tok": gl_b / T},
                "fp16_hypothetical_bytes_per_tok": 2.0 * DKV * 2,
            }

        ab = {
            "uniform_GQA42_dh16_T64": ab_row("GL42", q, k, v, 64, 0.25, 4, 4, 64, 32, 64),
            "outlier10x_GQA42_dh16_T64": ab_row("OUT42", q_o, k_o, v_o, 64, 0.25, 4, 4, 64, 32, 64),
            "uniform_GQA82_dh8_T32": ab_row("GL82", q8, k8, v8, 32, 0.35355339059, 8, 2, 32, 16, 64),
            "uniform_GQA42_dh16_posdims16_T64": ab_row("GL42P", q, k, v, 64, 0.25, 4, 16, 64, 32, 64),
        }

        # ================= C. pos_dims sweep (uniform dh16) =================
        f32 = v12.attn_torch(q, k, v, 64, 0.25, 4)
        sweep = {}
        for pd in (0, 2, 4, 8, 16):
            g = gala_attn_torch(q, k, v, 64, 0.25, 4, pd)
            st = v12.err_stats(g, f32)
            lay = gala_layout(64, 32, 4, pd)
            sweep[str(pd)] = {"max_abs": st["max_abs"], "mae": st["mae"], "rel_l2": st["rel_l2"],
                              "cache_bytes": 64 * lay["row_pair_bytes"],
                              "bytes_per_tok": lay["row_pair_bytes"],
                              "key_content_dims": lay["ncont_k"]}
        # symmetric protection (key AND value) for comparison: value last pd dims base-only
        sym = {}
        for pd in (2, 4):
            qr = v12.rope_torch(q, 64, 16)
            kr = v12.rope_torch(k, 64, 16)
            kdq = quant_gala(kr, 16, pd)
            vdq = quant_gala(v, 16, pd)
            g = v12.attn_from_rot_torch(qr, kdq, vdq, 0.25, 4)
            st = v12.err_stats(g, f32)
            sym[str(pd)] = {"max_abs": st["max_abs"], "mae": st["mae"], "rel_l2": st["rel_l2"]}

        ok = all(r["pass"] for r in rows)

        print(f"PyTorch {torch.__version__} | Kerna v1.3.0 mixed 8b/4b KV parity | threads={args.threads}")
        print(f"\n{'metric':<22} {'Kerna':>16} {'reference':>16} {'abs_diff':>12} {'tol':>10}  result")
        for r in rows:
            print(f"{r['metric']:<22} {r['kerna']:>16.9g} {r['torch']:>16.9g} "
                  f"{r['abs_diff']:>12.3e} {r['tol']:>10.1e}  {'PASS' if r['pass'] else 'FAIL'}")
        print("\n== f32 vs i8 vs mixed 8b/4b (Kerna v1.2 i8 rule / v1.3 rule, torch reference) ==")
        for name, tbl in ab.items():
            print(f"  [{name}] {tbl['shape']}")
            for kk in ("f32", "i8", "gala_i84"):
                e = tbl[kk]
                print(f"    {kk:<9} max_abs={e['max_abs']:.4e} mae={e['mae']:.4e} rmse={e['rmse']:.4e} "
                      f"rel_l2={e['rel_l2']:.5e} bytes={e['cache_bytes']:.0f} ({e['bytes_per_tok']:.0f} B/tok)")
            print(f"    fp16 hypothetical: {tbl['fp16_hypothetical_bytes_per_tok']:.0f} B/tok")
        print("\n== pos_dims sweep (key positional dims kept at base INT8 only; value full staged), uniform dh16 T64 ==")
        for pd, e in sweep.items():
            print(f"  pos_dims={pd:>2}: key_content={e['key_content_dims']:>2} max_abs={e['max_abs']:.4e} "
                  f"mae={e['mae']:.4e} rel_l2={e['rel_l2']:.5e} bytes={e['cache_bytes']} ({e['bytes_per_tok']} B/tok)")
        print("  symmetric (key+value both protected): " + ", ".join(
            f"pd={k}: rel_l2={v['rel_l2']:.5e}" for k, v in sym.items()))
        print(f"\nparity: {sum(r['pass'] for r in rows)}/{len(rows)} pass, "
              f"max abs diff {max(r['abs_diff'] for r in rows):.3e}")
        print("V13_PARITY_PASS" if ok else "V13_PARITY_FAIL")
        if args.json_out:
            Path(args.json_out).write_text(json.dumps({
                "passed": ok, "rows": rows, "accuracy": acc, "ab": ab,
                "pos_dims_sweep": sweep, "symmetric_protection": sym,
            }, indent=2))
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
