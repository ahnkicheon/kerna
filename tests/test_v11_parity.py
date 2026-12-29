#!/usr/bin/env python3
"""Numerical parity test for Kerna v1.1.0 against PyTorch references.

Covers:
  A. flash_attn_rope causal + GQA (forward + static backward) and
     flash_attn_decode streaming KV decode, on the deterministic fixtures of
     tests/test_v11_ops.krn:
       - C64 / C37            single-head causal
       - GQA42C48             4 query heads / 2 kv heads, dh=16, causal
       - GQA82C40             8 query heads / 2 kv heads, dh=8,  causal
       - MHA44NC32            4:4 multi-head, non-causal
       - GQA42NC48            4:2 non-causal
       - C37G / GQA42G48 / GQA82G40 / GQA42G256  gradient keys (loss, dQ/dK/dV)
       - DEC42 / DEC1 / DEC82 streaming decode output sums / taps / cache sums
  B. GDN_3to1_flash (the official v1.0.0 examples/kerna_arch_v10_hybrid_flash.krn
     model: Engram prelude + 3 x gdn_scan + 1 x flash_attn_rope block + SwiGLU
     + LayerScale, T=16, D=64, V=8): forward CE/logits, backward gradients
     (emb, etable, gate, head, GDN blocks 0-2, flash block 3) and 4 decoupled
     AdamW steps on tests/test_v11_gdn3to1_parity.krn.

The PyTorch reference mirrors the Kerna runtime math:
  RoPE per head (period, dh), GQA contiguous grouping (query head h -> kv head
  h // (Hq/Hkv)), causal lower-triangular mask (keys j <= i), softmax scale;
  gdn_scan (v0.5 reference); engram splitmix64 hash; RMSNorm eps 1e-6; SwiGLU;
  LayerScale; soft-target cross-entropy; decoupled AdamW.
Kerna's deterministic xorshift32 `rand` is emulated bit-for-bit.

Usage:
    python tests/test_v11_parity.py [--kernac ./kernac] [--cc zig|gcc] [--threads 4]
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


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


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


def attn_torch(q, k, v, period, scale, causal, hq):
    import torch
    T, DQ = q.shape
    DKV = k.shape[1]
    dh = DQ // hq
    hkv = DKV // dh
    G = hq // hkv
    qr = rope_torch(q, period, dh).reshape(T, hq, dh)
    kr = rope_torch(k, period, dh).reshape(T, hkv, dh)
    vr = v.reshape(T, hkv, dh)
    kr = kr.repeat_interleave(G, dim=1)
    vr = vr.repeat_interleave(G, dim=1)
    sc = torch.einsum("thd,shd->hts", qr, kr) * scale
    if causal:
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        sc = sc.masked_fill(mask[None], float("-inf"))
    p = torch.softmax(sc, dim=-1)
    return torch.einsum("hts,shd->thd", p, vr).reshape(T, DQ)


def gdn_scan_ref(q, k, v, wb, wa, eps=1e-12, eps_rms=1e-6):
    import torch
    import torch.nn.functional as F
    T, Dtot = q.shape
    H = wb.shape[1]
    dh = Dtot // H
    qh = q.reshape(T, H, dh)
    kh = k.reshape(T, H, dh)
    vh = v.reshape(T, H, dh)
    qn = F.normalize(qh, dim=-1, eps=eps) * (dh ** -0.5)
    kn = F.normalize(kh, dim=-1, eps=eps)
    beta = torch.sigmoid(wb)
    alpha = torch.sigmoid(wa)
    S = torch.zeros(H, dh, dh, dtype=q.dtype)
    outs = []
    for t in range(T):
        at = alpha[t].view(H, 1, 1)
        bt = beta[t].view(H, 1, 1)
        kt = kn[t]
        vt = vh[t]
        S = S * at
        pred = torch.einsum("hkv,hk->hv", S, kt)
        err = vt - pred
        S = S + bt * kt.unsqueeze(-1) * err.unsqueeze(-2)
        ot = torch.einsum("hkv,hk->hv", S, qn[t])
        outs.append(ot)
    o = torch.stack(outs, dim=0)
    ms = o.pow(2).mean(-1, keepdim=True) + eps_rms
    y = o / torch.sqrt(ms)
    return y.reshape(T, Dtot)


def rmsnorm_torch(x, eps=1e-6):
    import torch
    return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def engram_rows(ids_list, T, Hn, R):
    MASK = (1 << 64) - 1

    def splitmix64(x):
        x = (x + 0x9E3779B97F4A7C15) & MASK
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
        return (x ^ (x >> 31)) & MASK

    rows = []
    for t in range(T):
        rt = []
        for h in range(Hn):
            x = (0xCBF29CE484222325 ^ (((h + 1) * 0x9E3779B97F4A7C15) & MASK)) & MASK
            for d in range(h + 1):
                pos = t - d
                bits = f32_bits(ids_list[pos]) if pos >= 0 else 0x7FC00000
                x = splitmix64((x ^ ((bits + 0x9E3779B97F4A7C15 + (d << 32)) & MASK)) & MASK)
            rt.append(x % R)
        rows.append(rt)
    return rows


def engram_lookup_torch(ids, table, gate, rows, Hn=4):
    import torch
    T = ids.shape[0]
    De = table.shape[1]
    acc = torch.zeros(T, De, dtype=table.dtype)
    for h in range(Hn):
        idx = torch.tensor([rows[t][h] for t in range(T)], dtype=torch.long)
        acc = acc + table.index_select(0, idx)
    return torch.sigmoid(gate).unsqueeze(0) * (acc / float(Hn))


def make_batch_torch(seed):
    import torch
    st = seed % 65536
    if st <= 0:
        st = 1
    seq = [0] * 16
    for t in range(8):
        st = (st * 25173 + 13849) % 65536
        seq[t] = (st // 256) % 8
        seq[t + 8] = seq[t]
    ids = torch.tensor([float(x) for x in seq], dtype=torch.float32)
    xoh = torch.zeros(16, 8, dtype=torch.float32)
    tgt = torch.zeros(16, 8, dtype=torch.float32)
    for t in range(16):
        xoh[t, seq[t]] = 1.0
    for t in range(8):
        tgt[t, seq[t + 1]] = 1.0
    for t in range(8, 16):
        tgt[t, seq[t - 7]] = 1.0
    return ids, xoh, tgt


# v1.0.0 example init stream (examples/kerna_arch_v10_hybrid_flash.krn main)
V10_INIT = [
    ("emb", (8, 64), 6435, 0.9), ("etable", (1024, 16), 6436, 0.05),
    ("egate", (16,), None, 0.0), ("ewE", (16, 64), 6438, 0.1), ("whead", (64, 8), 6439, 0.15),
    ("wq0", (64, 64), 6718, 0.15), ("wk0", (64, 64), 6719, 0.15), ("wv0", (64, 64), 6720, 0.15),
    ("wo0", (64, 64), 6721, 0.15), ("wbg0", (64, 4), 6722, 0.15), ("wag0", (64, 4), 6723, 0.15),
    ("wg0", (64, 128), 6724, 0.15), ("wu0", (64, 128), 6725, 0.15), ("w20", (128, 64), 6726, 0.15),
    ("lso0", (1, 64), None, 0.1), ("lsf0", (1, 64), None, 0.1),
    ("wq1", (64, 64), 6727, 0.15), ("wk1", (64, 64), 6728, 0.15), ("wv1", (64, 64), 6729, 0.15),
    ("wo1", (64, 64), 6730, 0.15), ("wbg1", (64, 4), 6731, 0.15), ("wag1", (64, 4), 6732, 0.15),
    ("wg1", (64, 128), 6733, 0.15), ("wu1", (64, 128), 6734, 0.15), ("w21", (128, 64), 6735, 0.15),
    ("lso1", (1, 64), None, 0.1), ("lsf1", (1, 64), None, 0.1),
    ("wq2", (64, 64), 6736, 0.15), ("wk2", (64, 64), 6737, 0.15), ("wv2", (64, 64), 6738, 0.15),
    ("wo2", (64, 64), 6739, 0.15), ("wbg2", (64, 4), 6740, 0.15), ("wag2", (64, 4), 6741, 0.15),
    ("wg2", (64, 128), 6742, 0.15), ("wu2", (64, 128), 6743, 0.15), ("w22", (128, 64), 6744, 0.15),
    ("lso2", (1, 64), None, 0.1), ("lsf2", (1, 64), None, 0.1),
    ("wq3", (64, 64), 6745, 0.15), ("wk3", (64, 64), 6746, 0.15), ("wv3", (64, 64), 6747, 0.15),
    ("wo3", (64, 64), 6748, 0.15), ("wg3", (64, 128), 6749, 0.15), ("wu3", (64, 128), 6750, 0.15),
    ("w23", (128, 64), 6751, 0.15),
    ("lso3", (1, 64), None, 0.1), ("lsf3", (1, 64), None, 0.1),
]
V10_PARAMS = [n for n, *_ in V10_INIT]


def v10_forward_torch(P, ids, xoh, T=16, Hn=4, R=1024):
    import torch
    x0 = xoh @ P["emb"]
    rows = engram_rows(ids.tolist(), T, Hn, R)
    ee = engram_lookup_torch(ids, P["etable"], P["egate"], rows)
    ep = ee @ P["ewE"]
    h = x0 + ep
    for b in range(3):
        n = rmsnorm_torch(h)
        q = n @ P[f"wq{b}"]
        k = n @ P[f"wk{b}"]
        v = n @ P[f"wv{b}"]
        bg = n @ P[f"wbg{b}"]
        ag = n @ P[f"wag{b}"]
        o = gdn_scan_ref(q, k, v, bg, ag)
        a = (o @ P[f"wo{b}"]) * P[f"lso{b}"] + h
        m = rmsnorm_torch(a)
        u = torch.nn.functional.silu(m @ P[f"wg{b}"]) * (m @ P[f"wu{b}"])
        f = u @ P[f"w2{b}"]
        h = a + f * P[f"lsf{b}"]
    # block 3: single-head non-causal rope attention via flash_attn_rope (v0.9 legacy path)
    n3 = rmsnorm_torch(h)
    qr = n3 @ P["wq3"]
    kr = n3 @ P["wk3"]
    v3 = n3 @ P["wv3"]
    c3 = attn_torch(qr, kr, v3, T, 1.0 / math.sqrt(64.0), False, 1)
    a3 = (c3 @ P["wo3"]) * P["lso3"] + h
    m3 = rmsnorm_torch(a3)
    u3 = torch.nn.functional.silu(m3 @ P["wg3"]) * (m3 @ P["wu3"])
    f3 = u3 @ P["w23"]
    h4 = a3 + f3 * P["lsf3"]
    hz = rmsnorm_torch(h4)
    return hz @ P["whead"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernac", default=str(ROOT / "kernac"))
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json-out")
    ap.add_argument("--skip-model", action="store_true")
    args = ap.parse_args()

    try:
        import torch
    except Exception as e:
        print(f"SKIP: PyTorch not importable in this Python ({e}). Set TORCH_PYTHON to a torch environment.")
        return 3

    torch.set_num_threads(args.threads)

    def build_and_run(src_rel):
        with tempfile.TemporaryDirectory(prefix="kerna-v11-parity-") as td:
            td = Path(td)
            binpath = td / Path(src_rel).stem
            cmd = [args.kernac, "build", str(ROOT / src_rel), "-o", str(binpath)]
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

    rows = []

    def check(name, kerna_val, torch_val, tol):
        diff = abs(kerna_val - torch_val)
        ok = math.isfinite(diff) and diff <= tol
        rows.append({"metric": name, "kerna": kerna_val, "torch": torch_val,
                     "abs_diff": diff, "tol": tol, "pass": ok})

    # ================= A. flash_attn_rope causal/GQA + decode =================
    ker = build_and_run("tests/test_v11_ops.krn")

    def kf(k):
        return float(ker[k])

    # -- C64 single-head causal --
    q = kerna_rand_tensor((64, 64), 1001, 0.4)
    k = kerna_rand_tensor((64, 64), 1002, 0.4)
    v = kerna_rand_tensor((64, 64), 1003, 0.4)
    o = attn_torch(q, k, v, 64, 0.125, True, 1)
    check("C64_FLASH_SUM", kf("C64_FLASH_SUM"), float(o.sum()), 2e-4)
    check("C64_FLASH_MA", kf("C64_FLASH_MA"), float(o.abs().max()), 1e-5)
    check("C64_FLASH_0", kf("C64_FLASH_0"), float(o[0, 0]), 1e-5)
    check("C64_FLASH_LAST", kf("C64_FLASH_LAST"), float(o[63, 63]), 1e-5)

    # -- C37 single-head causal, partial blocks --
    q = kerna_rand_tensor((37, 64), 1011, 0.4)
    k = kerna_rand_tensor((37, 64), 1012, 0.4)
    v = kerna_rand_tensor((37, 64), 1013, 0.4)
    o = attn_torch(q, k, v, 37, 0.125, True, 1)
    check("C37_FLASH_SUM", kf("C37_FLASH_SUM"), float(o.sum()), 2e-4)
    check("C37_FLASH_MA", kf("C37_FLASH_MA"), float(o.abs().max()), 1e-5)
    check("C37_FLASH_LAST", kf("C37_FLASH_LAST"), float(o[36, 63]), 1e-5)

    # -- GQA42C48 4:2 dh=16 causal --
    q = kerna_rand_tensor((48, 64), 1021, 0.4)
    k = kerna_rand_tensor((48, 32), 1022, 0.4)
    v = kerna_rand_tensor((48, 32), 1023, 0.4)
    o = attn_torch(q, k, v, 48, 0.25, True, 4)
    check("GQA42_FLASH_SUM", kf("GQA42_FLASH_SUM"), float(o.sum()), 2e-4)
    check("GQA42_FLASH_MA", kf("GQA42_FLASH_MA"), float(o.abs().max()), 1e-5)
    check("GQA42_FLASH_0", kf("GQA42_FLASH_0"), float(o[0, 0]), 1e-5)
    check("GQA42_FLASH_LAST", kf("GQA42_FLASH_LAST"), float(o[47, 63]), 1e-5)

    # -- GQA82C40 8:2 dh=8 causal --
    q = kerna_rand_tensor((40, 64), 1031, 0.4)
    k = kerna_rand_tensor((40, 16), 1032, 0.4)
    v = kerna_rand_tensor((40, 16), 1033, 0.4)
    o = attn_torch(q, k, v, 40, 0.35355339059, True, 8)
    check("GQA82_FLASH_SUM", kf("GQA82_FLASH_SUM"), float(o.sum()), 2e-4)
    check("GQA82_FLASH_MA", kf("GQA82_FLASH_MA"), float(o.abs().max()), 1e-5)
    check("GQA82_FLASH_LAST", kf("GQA82_FLASH_LAST"), float(o[39, 63]), 1e-5)

    # -- MHA44NC32 4:4 non-causal --
    q = kerna_rand_tensor((32, 64), 1041, 0.4)
    k = kerna_rand_tensor((32, 64), 1042, 0.4)
    v = kerna_rand_tensor((32, 64), 1043, 0.4)
    o = attn_torch(q, k, v, 32, 0.25, False, 4)
    check("MHA44_FLASH_SUM", kf("MHA44_FLASH_SUM"), float(o.sum()), 2e-4)
    check("MHA44_FLASH_MA", kf("MHA44_FLASH_MA"), float(o.abs().max()), 1e-5)

    # -- GQA42NC48 4:2 non-causal --
    q = kerna_rand_tensor((48, 64), 1051, 0.4)
    k = kerna_rand_tensor((48, 32), 1052, 0.4)
    v = kerna_rand_tensor((48, 32), 1053, 0.4)
    o = attn_torch(q, k, v, 48, 0.25, False, 4)
    check("GQA42NC_FLASH_SUM", kf("GQA42NC_FLASH_SUM"), float(o.sum()), 2e-4)
    check("GQA42NC_FLASH_MA", kf("GQA42NC_FLASH_MA"), float(o.abs().max()), 1e-5)

    # -- C37G gradient keys --
    q = kerna_rand_tensor((37, 64), 1061, 0.4).requires_grad_(True)
    k = kerna_rand_tensor((37, 64), 1062, 0.4).requires_grad_(True)
    v = kerna_rand_tensor((37, 64), 1063, 0.4).requires_grad_(True)
    tgt = kerna_rand_tensor((37, 64), 1064, 0.4)
    o = attn_torch(q, k, v, 37, 0.125, True, 1)
    loss = ((o - tgt) ** 2).mean()
    gq, gk, gv = torch.autograd.grad(loss, [q, k, v])
    check("C37G_LOSS", kf("C37G_LOSS"), float(loss), 1e-5)
    check("C37G_DQ_SUM", kf("C37G_DQ_SUM"), float(gq.sum()), 2e-4)
    check("C37G_DK_SUM", kf("C37G_DK_SUM"), float(gk.sum()), 2e-4)
    check("C37G_DV_SUM", kf("C37G_DV_SUM"), float(gv.sum()), 2e-4)
    check("C37G_DQ_0", kf("C37G_DQ_0"), float(gq[0, 0]), 1e-6)
    check("C37G_DK_LAST", kf("C37G_DK_LAST"), float(gk[36, 63]), 1e-7)
    check("C37G_DQ_MA", kf("C37G_DQ_MA"), float(gq.abs().max()), 1e-6)

    # -- GQA42G48 gradient keys --
    q = kerna_rand_tensor((48, 64), 1071, 0.4).requires_grad_(True)
    k = kerna_rand_tensor((48, 32), 1072, 0.4).requires_grad_(True)
    v = kerna_rand_tensor((48, 32), 1073, 0.4).requires_grad_(True)
    tgt = kerna_rand_tensor((48, 64), 1074, 0.4)
    o = attn_torch(q, k, v, 48, 0.25, True, 4)
    loss = ((o - tgt) ** 2).mean()
    gq, gk, gv = torch.autograd.grad(loss, [q, k, v])
    check("GQA42G_LOSS", kf("GQA42G_LOSS"), float(loss), 1e-5)
    check("GQA42G_DQ_SUM", kf("GQA42G_DQ_SUM"), float(gq.sum()), 2e-4)
    check("GQA42G_DK_SUM", kf("GQA42G_DK_SUM"), float(gk.sum()), 2e-4)
    check("GQA42G_DV_SUM", kf("GQA42G_DV_SUM"), float(gv.sum()), 2e-4)
    check("GQA42G_DQ_0", kf("GQA42G_DQ_0"), float(gq[0, 0]), 1e-7)
    check("GQA42G_DK_LAST", kf("GQA42G_DK_LAST"), float(gk[47, 31]), 1e-7)
    check("GQA42G_DV_17", kf("GQA42G_DV_17"), float(gv.reshape(-1)[17]), 1e-6)
    check("GQA42G_DQ_MA", kf("GQA42G_DQ_MA"), float(gq.abs().max()), 1e-6)
    check("GQA42G_DK_MA", kf("GQA42G_DK_MA"), float(gk.abs().max()), 1e-6)
    check("GQA42G_DV_MA", kf("GQA42G_DV_MA"), float(gv.abs().max()), 1e-5)

    # -- GQA82G40 gradient keys (dh=8) --
    q = kerna_rand_tensor((40, 64), 1081, 0.4).requires_grad_(True)
    k = kerna_rand_tensor((40, 16), 1082, 0.4).requires_grad_(True)
    v = kerna_rand_tensor((40, 16), 1083, 0.4).requires_grad_(True)
    tgt = kerna_rand_tensor((40, 64), 1084, 0.4)
    o = attn_torch(q, k, v, 40, 0.35355339059, True, 8)
    loss = ((o - tgt) ** 2).mean()
    gq, gk, gv = torch.autograd.grad(loss, [q, k, v])
    check("GQA82G_LOSS", kf("GQA82G_LOSS"), float(loss), 1e-5)
    check("GQA82G_DQ_SUM", kf("GQA82G_DQ_SUM"), float(gq.sum()), 2e-4)
    check("GQA82G_DK_SUM", kf("GQA82G_DK_SUM"), float(gk.sum()), 2e-4)
    check("GQA82G_DV_SUM", kf("GQA82G_DV_SUM"), float(gv.sum()), 2e-4)
    check("GQA82G_DQ_0", kf("GQA82G_DQ_0"), float(gq[0, 0]), 1e-7)
    check("GQA82G_DK_LAST", kf("GQA82G_DK_LAST"), float(gk[39, 15]), 1e-7)
    check("GQA82G_DV_MA", kf("GQA82G_DV_MA"), float(gv.abs().max()), 1e-5)

    # -- GQA42G256 gradient keys (parallel path) --
    q = kerna_rand_tensor((256, 64), 1091, 0.25).requires_grad_(True)
    k = kerna_rand_tensor((256, 32), 1092, 0.25).requires_grad_(True)
    v = kerna_rand_tensor((256, 32), 1093, 0.25).requires_grad_(True)
    tgt = kerna_rand_tensor((256, 64), 1094, 0.25)
    o = attn_torch(q, k, v, 256, 0.25, True, 4)
    loss = ((o - tgt) ** 2).mean()
    gq, gk, gv = torch.autograd.grad(loss, [q, k, v])
    check("GQA42G256_LOSS", kf("GQA42G256_LOSS"), float(loss), 1e-5)
    check("GQA42G256_DQ_SUM", kf("GQA42G256_DQ_SUM"), float(gq.sum()), 2e-4)
    check("GQA42G256_DK_SUM", kf("GQA42G256_DK_SUM"), float(gk.sum()), 2e-4)
    check("GQA42G256_DV_SUM", kf("GQA42G256_DV_SUM"), float(gv.sum()), 2e-4)
    check("GQA42G256_DQ_MA", kf("GQA42G256_DQ_MA"), float(gq.abs().max()), 1e-6)
    check("GQA42G256_DK_MA", kf("GQA42G256_DK_MA"), float(gk.abs().max()), 1e-6)
    check("GQA42G256_DV_MA", kf("GQA42G256_DV_MA"), float(gv.abs().max()), 1e-5)

    # -- DEC42 streaming decode (T=24, 4:2 dh=16) --
    q = kerna_rand_tensor((24, 64), 1101, 0.4)
    k = kerna_rand_tensor((24, 32), 1102, 0.4)
    v = kerna_rand_tensor((24, 32), 1103, 0.4)
    o = attn_torch(q, k, v, 24, 0.25, True, 4)
    krot = rope_torch(k, 24, 16)
    check("DEC42_SUM", kf("DEC42_SUM"), float(o.sum()), 2e-4)
    check("DEC42_LAST", kf("DEC42_LAST"), float(o[23, 63]), 1e-5)
    check("DEC42_KC_SUM", kf("DEC42_KC_SUM"), float(krot.sum()), 1e-4)
    check("DEC42_VC_SUM", kf("DEC42_VC_SUM"), float(v.sum()), 1e-4)

    # -- DEC1 single-head decode, default period/scale --
    q = kerna_rand_tensor((16, 16), 1111, 0.4)
    k = kerna_rand_tensor((16, 16), 1112, 0.4)
    v = kerna_rand_tensor((16, 16), 1113, 0.4)
    o = attn_torch(q, k, v, 16, 0.25, True, 1)
    check("DEC1_SUM", kf("DEC1_SUM"), float(o.sum()), 2e-4)
    check("DEC1_LAST", kf("DEC1_LAST"), float(o[15, 15]), 1e-5)

    # -- DEC82 streaming decode (T=12, 8:2 dh=8) --
    q = kerna_rand_tensor((12, 64), 1121, 0.4)
    k = kerna_rand_tensor((12, 16), 1122, 0.4)
    v = kerna_rand_tensor((12, 16), 1123, 0.4)
    o = attn_torch(q, k, v, 12, 0.35355339059, True, 8)
    check("DEC82_SUM", kf("DEC82_SUM"), float(o.sum()), 2e-4)

    # decode parity: streaming decode == full causal flash (internal consistency)
    dec_parity = {
        "DEC42_MAXDIFF": kf("DEC42_MAXDIFF"), "DEC1_MAXDIFF": kf("DEC1_MAXDIFF"),
        "DEC82_MAXDIFF": kf("DEC82_MAXDIFF"),
    }
    # analytic KV cache footprint keys (exact arithmetic checks)
    check("DEC42_CACHE_BYTES", kf("DEC42_CACHE_BYTES"), 6144.0, 0.0)
    check("DEC42_MHA_BYTES", kf("DEC42_MHA_BYTES"), 12288.0, 0.0)
    check("DEC42_SAVED_PCT", kf("DEC42_SAVED_PCT"), 50.0, 1e-9)
    check("DEC1_CACHE_BYTES", kf("DEC1_CACHE_BYTES"), 2048.0, 0.0)
    check("DEC82_CACHE_BYTES", kf("DEC82_CACHE_BYTES"), 1536.0, 0.0)
    check("DEC82_MHA_BYTES", kf("DEC82_MHA_BYTES"), 6144.0, 0.0)
    check("DEC82_SAVED_PCT", kf("DEC82_SAVED_PCT"), 75.0, 1e-9)

    flash_ok = all(r["pass"] for r in rows)
    flash_max = max(r["abs_diff"] for r in rows)

    # ================= B. GDN_3to1_flash full model parity =================
    model_ok = True
    model_rows = []
    if not args.skip_model:
        km = build_and_run("tests/test_v11_gdn3to1_parity.krn")

        def kmf(k):
            return float(km[k])

        P = {}
        for name, shape, seed, sc in V10_INIT:
            if seed is None:
                if name == "egate":
                    P[name] = torch.zeros(*shape, dtype=torch.float32)
                else:
                    P[name] = torch.full(shape, sc, dtype=torch.float32)
            else:
                P[name] = kerna_rand_tensor(shape, seed, sc)
        for p in P.values():
            p.requires_grad_(True)

        ids, xoh, tgt = make_batch_torch(11101)
        logits = v10_forward_torch(P, ids, xoh)
        loss = -(tgt * torch.log_softmax(logits, dim=-1)).sum(-1).mean()

        def mcheck(name, kv_val, tv, tol):
            model_rows.append({"metric": name, "kerna": kv_val, "torch": tv,
                               "abs_diff": abs(kv_val - tv), "tol": tol,
                               "pass": abs(kv_val - tv) <= tol})

        mcheck("P_INIT_CE", kmf("P_INIT_CE"), float(loss), 2e-5)
        mcheck("P_INIT_LOGITS_SUM", kmf("P_INIT_LOGITS_SUM"), float(logits.sum()), 2e-4)
        mcheck("P_INIT_LOGITS_0", kmf("P_INIT_LOGITS_0"), float(logits[0, 0]), 1e-5)
        mcheck("P_INIT_LOGITS_LAST", kmf("P_INIT_LOGITS_LAST"), float(logits[15, 7]), 1e-5)

        grads = torch.autograd.grad(loss, [P[n] for n in V10_PARAMS])
        G = dict(zip(V10_PARAMS, grads))
        mcheck("P_STEP1_LOSS", kmf("P_STEP1_LOSS"), float(loss), 2e-5)
        for key, pname in [
            ("P_DEMB_SUM", "emb"), ("P_DETABLE_SUM", "etable"), ("P_DEGATE_SUM", "egate"),
            ("P_DWHEAD_SUM", "whead"),
            ("P_DWQ0_SUM", "wq0"), ("P_DWK0_SUM", "wk0"), ("P_DWV0_SUM", "wv0"),
            ("P_DWBG0_SUM", "wbg0"), ("P_DWAG0_SUM", "wag0"), ("P_DWO0_SUM", "wo0"),
            ("P_DWG0_SUM", "wg0"), ("P_DWU0_SUM", "wu0"), ("P_DW20_SUM", "w20"),
            ("P_DWQ1_SUM", "wq1"), ("P_DWK1_SUM", "wk1"), ("P_DWQ2_SUM", "wq2"),
            ("P_DWQ3_SUM", "wq3"), ("P_DWK3_SUM", "wk3"), ("P_DWV3_SUM", "wv3"),
            ("P_DWO3_SUM", "wo3"), ("P_DWG3_SUM", "wg3"), ("P_DWU3_SUM", "wu3"),
            ("P_DW23_SUM", "w23"),
        ]:
            mcheck(key, kmf(key), float(G[pname].sum()), 2e-4)
        mcheck("P_DWQ3_0", kmf("P_DWQ3_0"), float(G["wq3"][0, 0]), 2e-6)
        mcheck("P_DWK3_0", kmf("P_DWK3_0"), float(G["wk3"][0, 0]), 2e-6)
        mcheck("P_DWK3_LAST", kmf("P_DWK3_LAST"), float(G["wk3"][63, 63]), 2e-6)
        mcheck("P_DWV3_0", kmf("P_DWV3_0"), float(G["wv3"][0, 0]), 2e-6)
        mcheck("P_DWQ3_MA", kmf("P_DWQ3_MA"), float(G["wq3"].abs().max()), 1e-5)
        mcheck("P_DWK3_MA", kmf("P_DWK3_MA"), float(G["wk3"].abs().max()), 1e-5)
        mcheck("P_DWV3_MA", kmf("P_DWV3_MA"), float(G["wv3"].abs().max()), 1e-5)
        mcheck("P_DEMB_0", kmf("P_DEMB_0"), float(G["emb"][0, 0]), 1e-6)
        mcheck("P_DETABLE_0", kmf("P_DETABLE_0"), float(G["etable"][0, 0]), 1e-6)
        mcheck("P_DWQ0_0", kmf("P_DWQ0_0"), float(G["wq0"][0, 0]), 2e-6)
        mcheck("P_DWBG0_0", kmf("P_DWBG0_0"), float(G["wbg0"][0, 0]), 2e-6)

        # 4 decoupled AdamW steps (lr 0.006, b1 0.9, b2 0.999, eps 1e-8, wd 0.01)
        lr, b1, b2, eps, wd = 0.006, 0.9, 0.999, 1e-8, 0.01
        mstate = {n: torch.zeros_like(P[n]) for n in V10_PARAMS}
        vstate = {n: torch.zeros_like(P[n]) for n in V10_PARAMS}
        loss_sum4 = 0.0
        last_loss = 0.0
        for step in range(1, 5):
            ids, xoh, tgt = make_batch_torch(11100 + step)
            logits = v10_forward_torch(P, ids, xoh)
            loss = -(tgt * torch.log_softmax(logits, dim=-1)).sum(-1).mean()
            loss_sum4 += float(loss)
            last_loss = float(loss)
            grads = torch.autograd.grad(loss, [P[n] for n in V10_PARAMS])
            with torch.no_grad():
                for n, g in zip(V10_PARAMS, grads):
                    mi = b1 * mstate[n] + (1.0 - b1) * g
                    vi = b2 * vstate[n] + (1.0 - b2) * g * g
                    mstate[n] = mi
                    vstate[n] = vi
                    mhat = mi / (1.0 - b1 ** step)
                    vhat = vi / (1.0 - b2 ** step)
                    P[n].mul_(1.0 - lr * wd).sub_(lr * mhat / (torch.sqrt(vhat) + eps))
        mcheck("P_LOSS_SUM_4STEPS", kmf("P_LOSS_SUM_4STEPS"), loss_sum4, 2e-4)
        mcheck("P_LAST_LOSS", kmf("P_LAST_LOSS"), last_loss, 2e-5)
        mcheck("P_WQ3_SUM", kmf("P_WQ3_SUM"), float(P["wq3"].sum()), 2e-3)
        mcheck("P_WK3_SUM", kmf("P_WK3_SUM"), float(P["wk3"].sum()), 2e-3)
        mcheck("P_WV3_SUM", kmf("P_WV3_SUM"), float(P["wv3"].sum()), 2e-3)
        mcheck("P_WO3_SUM", kmf("P_WO3_SUM"), float(P["wo3"].sum()), 2e-3)
        mcheck("P_WQ0_SUM", kmf("P_WQ0_SUM"), float(P["wq0"].sum()), 2e-3)
        mcheck("P_EMB_SUM", kmf("P_EMB_SUM"), float(P["emb"].sum()), 2e-3)
        mcheck("P_ETABLE_SUM", kmf("P_ETABLE_SUM"), float(P["etable"].sum()), 2e-3)
        mcheck("P_WHEAD_SUM", kmf("P_WHEAD_SUM"), float(P["whead"].sum()), 2e-3)
        model_ok = all(r["pass"] for r in model_rows)

    ok = flash_ok and model_ok

    def print_table(title, rs):
        print(f"\n== {title} ==")
        print(f"{'metric':<22} {'Kerna':>16} {'PyTorch':>16} {'abs_diff':>12} {'tol':>10}  result")
        for r in rs:
            print(f"{r['metric']:<22} {r['kerna']:>16.9g} {r['torch']:>16.9g} "
                  f"{r['abs_diff']:>12.3e} {r['tol']:>10.1e}  {'PASS' if r['pass'] else 'FAIL'}")

    print(f"PyTorch {torch.__version__} | Kerna v1.1.0 causal/GQA flash + decode parity | threads={args.threads}")
    print_table("A. flash_attn_rope causal/GQA fwd+bwd + flash_attn_decode", rows)
    print(f"  streaming decode vs full causal flash max|diff|: "
          f"DEC42={dec_parity['DEC42_MAXDIFF']:.3e} DEC1={dec_parity['DEC1_MAXDIFF']:.3e} "
          f"DEC82={dec_parity['DEC82_MAXDIFF']:.3e}")
    if model_rows:
        print_table("B. GDN_3to1_flash full model fwd + bwd + 4 AdamW steps", model_rows)

    max_flash = max(r["abs_diff"] for r in rows)
    max_model = max((r["abs_diff"] for r in model_rows), default=float("nan"))
    print(f"\nflash parity: {sum(r['pass'] for r in rows)}/{len(rows)} pass, max abs diff {max_flash:.3e}")
    if model_rows:
        print(f"GDN_3to1_flash parity: {sum(r['pass'] for r in model_rows)}/{len(model_rows)} pass, "
              f"max abs diff {max_model:.3e}")
    print("V11_PARITY_PASS" if ok else "V11_PARITY_FAIL")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "passed": ok, "flash_parity": rows, "model_parity": model_rows,
            "decode_maxdiff": dec_parity,
        }, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
