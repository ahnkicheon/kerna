#!/usr/bin/env python3
"""Numerical parity test for Kerna v1.2.0 against PyTorch / NumPy references.

Covers:
  A. flash_attn_decode_i8 INT8 quantized streaming KV decode on the fixtures of
     tests/test_v12_ops.krn (I8D42 4:2 dh=16, I8D82 8:2 dh=8, I8D1 single-head):
     - exact parity against a PyTorch reference of the same quantization rule
       (per (row, head) symmetric INT8: scale = amax/127, round half away from
       zero, clamp +-127, dequantize * scale, causal attention over 0..pos)
     - accuracy vs the f32 flash attention reference (max abs error, MAE,
       RMSE, relative L2) — Kerna's printed stats vs the torch-computed stats
  B. top_k_idx / argmax on the TOPK257 / TOPK2R / TIES / ARGMAX fixtures
     against torch.argsort(stable=True) / torch.argmax references.
  C. INT8 KV quantization scheme analysis (research table, not a runtime
     feature): per-head amax vs per-row amax vs 3-sigma clipping vs Walsh-
     Hadamard rotation before INT8 vs per-head INT4, on the uniform random
     fixture and on an outlier-heavy synthetic KV distribution.

Kerna's deterministic xorshift32 `rand` is emulated bit-for-bit.

Usage:
    python tests/test_v12_parity.py [--kernac ./kernac] [--cc zig|gcc] [--threads 4]
Exits 3 with SKIP if torch is not importable.
"""

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def f32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def kerna_rand_tensor(shape, seed, scale):
    import torch
    s = seed & 0xFFFFFFFF
    if s == 0:
        s = 0x9E3779B9
    n = 1
    for d in shape:
        n *= d
    vals = []
    sc = f32(scale)
    for _ in range(n):
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= (s >> 17)
        s ^= (s << 5) & 0xFFFFFFFF
        u = f32(float(s >> 8) * (1.0 / 16777216.0))
        v = f32(f32(f32(u * 2.0) - 1.0) * sc)
        vals.append(v)
    return torch.tensor(vals, dtype=torch.float32).reshape(*shape)


def parse_kv(text):
    out = {}
    for ln in text.splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def rope_torch(x, period, dh):
    """Per-head interleaved-pair RoPE: x [T, H*dh] -> [T, H*dh]."""
    import torch
    T = x.shape[0]
    H = x.shape[1] // dh
    xr = x.reshape(T, H, dh)
    pos = torch.arange(T) % period
    factor = math.exp(-2.0 * math.log(10000.0) / dh)
    invf = [factor ** p for p in range(dh // 2)]
    ang = pos[:, None].double() * torch.tensor(invf)[None, :]
    c = torch.cos(ang).float()
    s = torch.sin(ang).float()
    e = xr[..., 0::2]
    o = xr[..., 1::2]
    ye = e * c[:, None, :] - o * s[:, None, :]
    yo = e * s[:, None, :] + o * c[:, None, :]
    return torch.stack([ye, yo], dim=-1).reshape(T, H * dh)


def attn_from_rot_torch(qr, kdq, vdq, scale, hq):
    """qr [T, hq*dh] (already RoPE-rotated), kdq/vdq [T, hkv*dh]."""
    import torch
    T, DQ = qr.shape
    dh = DQ // hq
    hkv = kdq.shape[1] // dh
    G = hq // hkv
    qh = qr.reshape(T, hq, dh)
    kh = kdq.reshape(T, hkv, dh).repeat_interleave(G, dim=1)
    vh = vdq.reshape(T, hkv, dh).repeat_interleave(G, dim=1)
    sc = torch.einsum("thd,shd->hts", qh, kh) * scale
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    sc = sc.masked_fill(mask[None], float("-inf"))
    p = torch.softmax(sc, dim=-1)
    return torch.einsum("hts,shd->thd", p, vh).reshape(T, DQ)


def attn_torch(q, k, v, period, scale, hq):
    dh = q.shape[1] // hq
    return attn_from_rot_torch(rope_torch(q, period, dh), rope_torch(k, period, dh), v, scale, hq)


def quant_i8_per_head(x, dh):
    """Per (row, head) symmetric INT8: scale = amax/127, round half away from 0."""
    import torch
    T, D = x.shape
    H = D // dh
    xr = x.reshape(T, H, dh)
    amax = xr.abs().amax(dim=-1, keepdim=True)
    sc = amax / 127.0
    inv = torch.where(sc > 0, 1.0 / sc, torch.zeros_like(sc))
    y = xr * inv
    q = (torch.sign(y) * torch.floor(y.abs() + 0.5)).clamp(-127, 127)
    return (q * sc).reshape(T, D)


def i8_attn_torch(q, k, v, period, scale, hq):
    dh = q.shape[1] // hq
    qr = rope_torch(q, period, dh)
    kr = rope_torch(k, period, dh)
    kdq = quant_i8_per_head(kr, dh)
    vdq = quant_i8_per_head(v, dh)
    return attn_from_rot_torch(qr, kdq, vdq, scale, hq)


def quant_i8_per_row(x):
    import torch
    T, D = x.shape
    amax = x.abs().amax(dim=-1, keepdim=True)
    sc = amax / 127.0
    inv = torch.where(sc > 0, 1.0 / sc, torch.zeros_like(sc))
    y = x * inv
    q = (torch.sign(y) * torch.floor(y.abs() + 0.5)).clamp(-127, 127)
    return q * sc


def quant_i8_clip_head(x, dh, nsig=3.0):
    """Per-head amax clipped at nsig * std(head) before INT8 rounding."""
    import torch
    T, D = x.shape
    H = D // dh
    xr = x.reshape(T, H, dh)
    amax = xr.abs().amax(dim=-1, keepdim=True)
    sig = xr.pow(2).mean(dim=-1, keepdim=True).sqrt()
    clip = torch.minimum(amax, nsig * sig).clamp(min=1e-12)
    y = xr / (clip / 127.0)
    q = (torch.sign(y) * torch.floor(y.abs() + 0.5)).clamp(-127, 127)
    return (q * (clip / 127.0)).reshape(T, D)


def hadamard_matrix(n):
    """Unnormalised Walsh-Hadamard matrix H (n = power of 2), H H^T = n I."""
    import torch
    H = torch.ones(1, 1, dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H


def wht_heads(x, dh):
    """Orthonormal Walsh-Hadamard transform inside each dh-wide head slice."""
    import torch
    T, D = x.shape
    H = hadamard_matrix(dh) / math.sqrt(dh)
    return torch.einsum("ij,thj->thi", H, x.reshape(T, D // dh, dh)).reshape(T, D)


def quant_i8_wht_head(x, dh):
    """INT8 after an orthonormal Walsh-Hadamard rotation inside each head."""
    return wht_heads(quant_i8_per_head(wht_heads(x, dh), dh), dh)


def quant_i4_per_head(x, dh):
    import torch
    T, D = x.shape
    H = D // dh
    xr = x.reshape(T, H, dh)
    amax = xr.abs().amax(dim=-1, keepdim=True)
    sc = amax / 7.0
    inv = torch.where(sc > 0, 1.0 / sc, torch.zeros_like(sc))
    y = xr * inv
    q = (torch.sign(y) * torch.floor(y.abs() + 0.5)).clamp(-7, 7)
    return (q * sc).reshape(T, D)


def err_stats(o, ref):
    d = (o - ref).abs()
    rel = float(d.pow(2).sum().sqrt() / (ref.pow(2).sum().sqrt() + 1e-30))
    return {"max_abs": float(d.max()), "mae": float(d.mean()),
            "rmse": float(d.pow(2).mean().sqrt()), "rel_l2": rel}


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

    with tempfile.TemporaryDirectory(prefix="kerna-v12-parity-") as td:
        td = Path(td)

        def build_and_run(src_rel):
            src = ROOT / src_rel
            binpath = td / (src.stem + ".bin")
            cmd = [args.kernac, "build", str(src), "-o", str(binpath)]
            if args.cc:
                cmd += ["--cc", args.cc]
            p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode != 0:
                raise RuntimeError(f"kernac build failed for {src_rel}:\n{p.stdout}\n{p.stderr}")
            env = dict(os.environ)
            env["KERNA_THREADS"] = str(args.threads)
            r = subprocess.run([str(binpath)], capture_output=True, text=True, env=env)
            if r.returncode != 0:
                raise RuntimeError(f"Kerna binary failed for {src_rel}:\n{r.stdout}\n{r.stderr}")
            return parse_kv(r.stdout)

        ker = build_and_run("tests/test_v12_ops.krn")

        def kf(k):
            return float(ker[k])

        rows = []

        def check(name, kerna_val, ref_val, tol):
            diff = abs(kerna_val - ref_val)
            ok = math.isfinite(diff) and diff <= tol
            rows.append({"metric": name, "kerna": kerna_val, "torch": ref_val,
                         "abs_diff": diff, "tol": tol, "pass": ok})

        # ================= A. INT8 KV decode parity =================
        acc = {}

        def i8_fixture(tag, q, k, v, period, scale, hq, kernel_args):
            f32_out = attn_torch(q, k, v, period, scale, hq)
            i8_out = i8_attn_torch(q, k, v, period, scale, hq)
            st = err_stats(i8_out, f32_out)
            acc[tag] = st
            src = "flash_attn_decode_i8"
            check(f"{tag}_SUM", kf(f"{tag}_SUM"), float(i8_out.sum()), 2e-4)
            if f"{tag}_LAST" in ker:
                check(f"{tag}_LAST", kf(f"{tag}_LAST"), float(i8_out.reshape(-1)[-1]), 1e-5)
            if f"{tag}_F32_SUM" in ker:
                check(f"{tag}_F32_SUM", kf(f"{tag}_F32_SUM"), float(f32_out.sum()), 2e-4)
            if f"{tag}_F32_LAST" in ker:
                check(f"{tag}_F32_LAST", kf(f"{tag}_F32_LAST"), float(f32_out.reshape(-1)[-1]), 1e-5)
            if f"{tag}_MAXDIFF" in ker:
                check(f"{tag}_MAXDIFF", kf(f"{tag}_MAXDIFF"), st["max_abs"], 1e-5)
            if f"{tag}_MAE" in ker:
                check(f"{tag}_MAE", kf(f"{tag}_MAE"), st["mae"], 1e-6)
                check(f"{tag}_RMSE_SQ", kf(f"{tag}_RMSE_SQ"), st["rmse"] ** 2, 5e-10)
                check(f"{tag}_REL_L2_SQ", kf(f"{tag}_REL_L2_SQ"), st["rel_l2"] ** 2, 2e-7)

        # I8D42: T=64 DQ=64 DKV=32 hq=4 (dh=16), period 64, scale 0.25
        q = kerna_rand_tensor((64, 64), 1201, 0.4)
        k = kerna_rand_tensor((64, 32), 1202, 0.4)
        v = kerna_rand_tensor((64, 32), 1203, 0.4)
        i8_fixture("I8D42", q, k, v, 64, 0.25, 4, None)

        # I8D82: T=32 DQ=64 DKV=16 hq=8 (dh=8)
        q = kerna_rand_tensor((32, 64), 1211, 0.4)
        k = kerna_rand_tensor((32, 16), 1212, 0.4)
        v = kerna_rand_tensor((32, 16), 1213, 0.4)
        i8_fixture("I8D82", q, k, v, 32, 0.35355339059, 8, None)

        # I8D1: T=16 single head D=16, default period=T scale=1/sqrt(16)=0.25
        q = kerna_rand_tensor((16, 16), 1221, 0.4)
        k = kerna_rand_tensor((16, 16), 1222, 0.4)
        v = kerna_rand_tensor((16, 16), 1223, 0.4)
        i8_fixture("I8D1", q, k, v, 16, 0.25, 1, None)

        # analytic cache sizes (exact arithmetic)
        check("I8D42_CACHE_BYTES", kf("I8D42_CACHE_BYTES"), 5120.0, 0.0)
        check("I8D42_F32_CACHE_BYTES", kf("I8D42_F32_CACHE_BYTES"), 16384.0, 0.0)
        check("I8D42_MHA_BYTES", kf("I8D42_MHA_BYTES"), 32768.0, 0.0)
        check("I8D42_SAVED_PCT", kf("I8D42_SAVED_PCT"), 84.375, 1e-9)
        check("I8D42_RATIO_VS_F32", kf("I8D42_RATIO_VS_F32"), 3.2, 1e-6)
        check("I8D82_CACHE_BYTES", kf("I8D82_CACHE_BYTES"), 1536.0, 0.0)
        check("I8D82_F32_CACHE_BYTES", kf("I8D82_F32_CACHE_BYTES"), 4096.0, 0.0)
        check("I8D82_MHA_BYTES", kf("I8D82_MHA_BYTES"), 16384.0, 0.0)
        check("I8D82_SAVED_PCT", kf("I8D82_SAVED_PCT"), 90.625, 1e-9)
        check("I8D82_RATIO_VS_F32", kf("I8D82_RATIO_VS_F32"), 4096.0 / 1536.0, 1e-6)
        check("I8D1_CACHE_BYTES", kf("I8D1_CACHE_BYTES"), 640.0, 0.0)
        check("I8D1_F32_CACHE_BYTES", kf("I8D1_F32_CACHE_BYTES"), 2048.0, 0.0)

        # ================= B. top_k_idx / argmax parity =================
        x = kerna_rand_tensor((1, 257), 1401, 3.0)
        ids40 = torch.argsort(-x[0], stable=True)[:40].float()
        ids5 = ids40[:5]
        id1 = ids40[0]
        check("TOPK257_MISMATCH", kf("TOPK257_MISMATCH"), 0.0, 0.0)
        check("TOPK257_SUB5_MISMATCH", kf("TOPK257_SUB5_MISMATCH"), 0.0, 0.0)
        check("TOPK257_K1_MISMATCH", kf("TOPK257_K1_MISMATCH"), 0.0, 0.0)
        check("TOPK257_IDS_SUM", kf("TOPK257_IDS_SUM"), float(ids40.sum()), 0.0)
        check("TOPK257_ID0", kf("TOPK257_ID0"), float(ids40[0]), 0.0)
        check("TOPK257_ID39", kf("TOPK257_ID39"), float(ids40[39]), 0.0)
        check("TOPK257_K1_ID", kf("TOPK257_K1_ID"), float(id1), 0.0)
        check("TOPK257_ARGMAX", kf("TOPK257_ARGMAX"), float(torch.argmax(x[0])), 0.0)
        _ = ids5

        x2 = kerna_rand_tensor((2, 129), 1411, 2.5)
        ids2 = torch.stack([torch.argsort(-x2[r], stable=True)[:8] for r in range(2)]).float()
        check("TOPK2R_MISMATCH", kf("TOPK2R_MISMATCH"), 0.0, 0.0)
        check("TOPK2R_SUM", kf("TOPK2R_SUM"), float(ids2.sum()), 0.0)
        check("TOPK2R_R0", kf("TOPK2R_R0"), float(ids2[0, 0]), 0.0)
        check("TOPK2R_R1", kf("TOPK2R_R1"), float(ids2[1, 0]), 0.0)
        check("TOPK2R_ARGMAX", kf("TOPK2R_ARGMAX"), float(torch.argmax(x2.reshape(-1))), 0.0)

        ties = torch.zeros(130, dtype=torch.float32)
        ties[5] = 2.0
        ties[70] = 2.0
        ties[129] = 2.0
        ties[3] = 1.0
        ties[128] = 1.0
        ties[64] = 0.5
        ids_t = torch.argsort(-ties, stable=True)[:6].float()
        check("TOPKTIES_MISMATCH", kf("TOPKTIES_MISMATCH"), 0.0, 0.0)
        check("TOPKTIES_IDS_SUM", kf("TOPKTIES_IDS_SUM"), float(ids_t.sum()), 0.0)
        for i in range(6):
            check(f"TOPKTIES_ID{i}", kf(f"TOPKTIES_ID{i}"), float(ids_t[i]), 0.0)
        check("TOPKTIES_ARGMAX", kf("TOPKTIES_ARGMAX"), float(torch.argmax(ties)), 0.0)

        check("ARGMAX_ONEHOT", kf("ARGMAX_ONEHOT"), 37.0, 0.0)
        check("ARGMAX_TIES", kf("ARGMAX_TIES"), 0.0, 0.0)
        check("ARGMAX_SHORT", kf("ARGMAX_SHORT"), 11.0, 0.0)

        # ================= C. quantization scheme analysis =================
        analysis = {}
        q = kerna_rand_tensor((64, 64), 1201, 0.4)
        k = kerna_rand_tensor((64, 32), 1202, 0.4)
        v = kerna_rand_tensor((64, 32), 1203, 0.4)
        krot = rope_torch(k, 64, 16)
        qrot = rope_torch(q, 64, 16)
        f32 = attn_from_rot_torch(qrot, krot, v, 0.25, 4)
        schemes = {
            "f32": (krot, v),
            "i8_per_head": (quant_i8_per_head(krot, 16), quant_i8_per_head(v, 16)),
            "i8_per_row": (quant_i8_per_row(krot), quant_i8_per_row(v)),
            "i8_clip3s_head": (quant_i8_clip_head(krot, 16, 3.0), quant_i8_clip_head(v, 16, 3.0)),
            "i8_wht_head": (quant_i8_wht_head(krot, 16), quant_i8_wht_head(v, 16)),
            "i4_per_head": (quant_i4_per_head(krot, 16), quant_i4_per_head(v, 16)),
        }
        analysis["uniform_GQA42_dh16"] = {
            name: err_stats(attn_from_rot_torch(qrot, kk, vv, 0.25, 4), f32)
            for name, (kk, vv) in schemes.items()}

        # outlier-heavy synthetic: one dominant channel per head (10x scale)
        torch.manual_seed(7)
        k_out = krot.clone().reshape(64, 2, 16)
        k_out[:, :, 0] *= 10.0
        k_out = k_out.reshape(64, 32)
        v_out = v.clone().reshape(64, 2, 16)
        v_out[:, :, 3] *= 10.0
        v_out = v_out.reshape(64, 32)
        f32_out = attn_from_rot_torch(qrot, k_out, v_out, 0.25, 4)
        schemes_out = {
            "f32": (k_out, v_out),
            "i8_per_head": (quant_i8_per_head(k_out, 16), quant_i8_per_head(v_out, 16)),
            "i8_per_row": (quant_i8_per_row(k_out), quant_i8_per_row(v_out)),
            "i8_clip3s_head": (quant_i8_clip_head(k_out, 16, 3.0), quant_i8_clip_head(v_out, 16, 3.0)),
            "i8_wht_head": (quant_i8_wht_head(k_out, 16), quant_i8_wht_head(v_out, 16)),
            "i4_per_head": (quant_i4_per_head(k_out, 16), quant_i4_per_head(v_out, 16)),
        }
        analysis["outlier10x_GQA42_dh16"] = {
            name: err_stats(attn_from_rot_torch(qrot, kk, vv, 0.25, 4), f32_out)
            for name, (kk, vv) in schemes_out.items()}

        ok = all(r["pass"] for r in rows)

        print(f"PyTorch {torch.__version__} | Kerna v1.2.0 INT8 KV + top-k/argmax parity | threads={args.threads}")
        print(f"\n{'metric':<22} {'Kerna':>16} {'reference':>16} {'abs_diff':>12} {'tol':>10}  result")
        for r in rows:
            print(f"{r['metric']:<22} {r['kerna']:>16.9g} {r['torch']:>16.9g} "
                  f"{r['abs_diff']:>12.3e} {r['tol']:>10.1e}  {'PASS' if r['pass'] else 'FAIL'}")
        print("\n== INT8 KV decode accuracy vs f32 flash (torch reference) ==")
        for tag, st in acc.items():
            print(f"  {tag}: max_abs={st['max_abs']:.6e} mae={st['mae']:.6e} "
                  f"rmse={st['rmse']:.6e} rel_l2={st['rel_l2']:.6e}")
        print("\n== INT8 KV quantization scheme analysis (attention output vs f32, GQA 4:2 dh=16) ==")
        for ctx, tbl in analysis.items():
            print(f"  [{ctx}]")
            for name, st in tbl.items():
                print(f"    {name:<16} max_abs={st['max_abs']:.6e} mae={st['mae']:.6e} rel_l2={st['rel_l2']:.6e}")
        print(f"\nparity: {sum(r['pass'] for r in rows)}/{len(rows)} pass, "
              f"max abs diff {max(r['abs_diff'] for r in rows):.3e}")
        print("V12_PARITY_PASS" if ok else "V12_PARITY_FAIL")
        if args.json_out:
            Path(args.json_out).write_text(json.dumps({
                "passed": ok, "rows": rows, "i8_accuracy": acc, "quant_analysis": analysis,
            }, indent=2))
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
