#!/usr/bin/env python3
"""Numerical parity test for Kerna v0.2 primitives vs PyTorch references.

Covers: swiglu, rope / rope(period), engram_lookup (deterministic hash replica),
and symmetric per-channel INT8 PTQ (int8_quant_eval / int8_dequant) on the fixed
inputs of tests/test_ops_v2.krn. Kerna's deterministic xorshift32 `rand` is
emulated bit-for-bit (same as tests/test_parity.py).

Usage:
    python tests/test_v2_parity.py [--kernac ./kernac] [--cc zig|gcc] [--threads 4]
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


M64 = (1 << 64) - 1


def splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


def fbits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def engram_rows(ids, t, heads, rows):
    out = []
    for h in range(heads):
        x = (0xCBF29CE484222325 ^ (((h + 1) * 0x9E3779B97F4A7C15) & M64)) & M64
        for d in range(h + 1):
            pos = t - d
            bits = fbits(ids[pos]) if pos >= 0 else 0x7FC00000
            x = splitmix64(x ^ ((bits + 0x9E3779B97F4A7C15 + (d << 32)) & M64))
        out.append(x % rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernac", default=str(ROOT / "kernac"))
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json-out")
    args = ap.parse_args()

    try:
        import torch
        import torch.nn.functional as F
    except Exception as e:
        print(f"SKIP: PyTorch not importable in this Python ({e}). Set TORCH_PYTHON to a torch environment.")
        return 3

    torch.set_num_threads(args.threads)

    with tempfile.TemporaryDirectory(prefix="kerna-v2-parity-") as td:
        td = Path(td)
        binpath = td / "test_ops_v2"
        cmd = [args.kernac, "build", str(ROOT / "tests" / "test_ops_v2.krn"), "-o", str(binpath)]
        if args.cc:
            cmd += ["--cc", args.cc]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            print("FAIL: kernac build failed")
            print(p.stdout, p.stderr)
            return 1
        env = dict(os.environ)
        env["KERNA_THREADS"] = str(args.threads)
        run = subprocess.run([str(binpath)], capture_output=True, text=True, env=env)
        if run.returncode != 0:
            print("FAIL: Kerna v2 ops binary failed")
            print(run.stdout, run.stderr)
            return 1
        ker = parse_kv(run.stdout)

    def kf(k):
        return float(ker[k])

    rows = []

    def check(name, kerna_val, torch_val, tol):
        diff = abs(kerna_val - torch_val)
        ok = math.isfinite(diff) and diff <= tol
        rows.append({"metric": name, "kerna": kerna_val, "torch": torch_val, "abs_diff": diff, "tol": tol, "pass": ok})

    # ---- SwiGLU ----
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    wg = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    wu = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    sw = F.silu(x @ wg) * (x @ wu)
    flat = sw.flatten().tolist()
    for i, key in enumerate(["SWIGLU_00", "SWIGLU_01", "SWIGLU_10", "SWIGLU_11"]):
        check(key, kf(key), flat[i], 1e-6)

    # ---- RoPE (double precision rotation, cast to f32 like the runtime) ----
    def rope_ref(seq, period, d=4):
        out = torch.zeros(seq, d, dtype=torch.float64)
        base = torch.tensor([[1.0, 0.0, 0.0, 1.0]], dtype=torch.float64).repeat(seq, 1)
        for i in range(seq):
            pos = i % period
            for p in range(d // 2):
                inv = 10000.0 ** (-2.0 * p / d)
                th = pos * inv
                c, s = math.cos(th), math.sin(th)
                x0, x1 = base[i, 2 * p], base[i, 2 * p + 1]
                out[i, 2 * p] = x0 * c - x1 * s
                out[i, 2 * p + 1] = x0 * s + x1 * c
        return out.float()

    rr = rope_ref(3, 3)
    for i, key in enumerate(["ROPE_00", "ROPE_01", "ROPE_02", "ROPE_03"]):
        check(key, kf(key), rr[0].tolist()[i], 1e-6)
    for i, key in enumerate(["ROPE_10", "ROPE_11", "ROPE_12", "ROPE_13"]):
        check(key, kf(key), rr[1].tolist()[i], 1e-6)
    rb = rope_ref(3, 2)
    for i, key in enumerate(["ROPEB_20", "ROPEB_21", "ROPEB_22", "ROPEB_23"]):
        check(key, kf(key), rb[2].tolist()[i], 1e-6)

    # ---- Engram ----
    ids = [3.0, 1.0, 4.0]
    table = torch.tensor([[i * 0.25 + j * 0.125 + 0.5 for j in range(4)] for i in range(8)], dtype=torch.float32)
    gate = torch.zeros(4, dtype=torch.float32)
    gate2 = torch.tensor([2.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    for (t, j, key, g) in [(0, 0, "ENGRAM_00", gate), (0, 1, "ENGRAM_01", gate),
                           (1, 0, "ENGRAM_10", gate), (1, 1, "ENGRAM_11", gate),
                           (0, 0, "ENGRAM_GATED_00", gate2)]:
        rws = engram_rows(ids, t, 4, 8)
        emb = table[rws].mean(dim=0)
        val = (torch.sigmoid(g) * emb)[j].item()
        check(key, kf(key), val, 1e-6)

    # ---- INT8 PTQ (W8A8, per-channel symmetric weights, dynamic per-row activations) ----
    xq = kerna_rand_tensor((2, 4), 41, 0.7)
    wq = kerna_rand_tensor((4, 4), 42, 0.6)

    def q_round(v):
        return torch.sign(v) * torch.floor(torch.abs(v) + 0.5)

    amax_w = wq.abs().amax(dim=0)
    scale_w = amax_w / 127.0
    inv_w = torch.where(scale_w > 0, 1.0 / scale_w, torch.zeros_like(scale_w))
    qw = torch.clamp(q_round(wq * inv_w[None, :]), -127, 127)
    w_deq = qw * scale_w[None, :]

    amax_x = xq.abs().amax(dim=1)
    scale_x = amax_x / 127.0
    inv_x = torch.where(scale_x > 0, 1.0 / scale_x, torch.zeros_like(scale_x))
    qx = torch.clamp(q_round(xq * inv_x[:, None]), -127, 127)

    y32 = xq @ wq
    y_deq = xq @ w_deq
    y8 = (qx @ qw) * scale_x[:, None] * scale_w[None, :]
    diff_f32 = (y32 - y8).abs().max().item()
    diff_deq = (y_deq - y8).abs().max().item()
    check("Q8_MAXDIFF_F32", kf("Q8_MAXDIFF_F32"), diff_f32, 1e-4)
    check("Q8_MAXDIFF_DEQ", kf("Q8_MAXDIFF_DEQ"), diff_deq, 1e-4)
    check("Q8_WMAX_DEQ", kf("Q8_W_STDERR"), abs(wq.abs().max().item() - w_deq.abs().max().item()), 1e-6)

    ok = all(r["pass"] for r in rows)
    print(f"PyTorch {torch.__version__} | v0.2 primitives parity | threads={args.threads}")
    print(f"{'metric':<18} {'Kerna':>16} {'PyTorch':>16} {'abs_diff':>12} {'tol':>10}  result")
    for r in rows:
        print(f"{r['metric']:<18} {r['kerna']:>16.9g} {r['torch']:>16.9g} {r['abs_diff']:>12.3e} {r['tol']:>10.1e}  {'PASS' if r['pass'] else 'FAIL'}")
    print("V2_PARITY_PASS" if ok else "V2_PARITY_FAIL")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"passed": ok, "metrics": rows}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
