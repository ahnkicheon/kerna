#!/usr/bin/env python3
"""Numerical parity test: Kerna vs PyTorch on identical seed/inputs/architecture.

Kerna's deterministic xorshift32 `rand(seed, scale)` fill is emulated bit-for-bit
in Python/Torch so both programs start from identical f32 tensors.

Usage:
    python tests/test_parity.py [--kernac ./kernac] [--cc zig|gcc|...] [--threads 4]
If torch is not importable, exits 3 with a clear SKIP message (not a pass).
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
    for line in text.splitlines():
        if "=" in line and not line.startswith("STEP"):
            k, v = line.split("=", 1)
            k = k.strip()
            try:
                out[k] = float(v.strip())
            except ValueError:
                pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernac", default=str(ROOT / "kernac"))
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json-out")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()

    try:
        import torch
        import torch.nn.functional as F
    except Exception as e:
        print(f"SKIP: PyTorch not importable in this Python ({e}). Set TORCH_PYTHON to a torch environment.")
        return 3

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    with tempfile.TemporaryDirectory(prefix="kerna-parity-") as td:
        td = Path(td)
        src = ROOT / "tests" / "parity_mlp.krn"
        cpath = td / "parity_mlp.c"
        binpath = td / "parity_mlp"
        cmd = [args.kernac, "build", str(src), "-o", str(binpath), "--emit-c", str(cpath), "--threads", str(args.threads)]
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
            print("FAIL: Kerna parity binary failed")
            print(run.stdout, run.stderr)
            return 1
        ker = parse_kv(run.stdout)

    # ---- PyTorch replica with identical f32 initialization ----
    x = kerna_rand_tensor((32, 128), 1, 0.5)
    target_w = kerna_rand_tensor((128, 10), 2, 0.2)
    target = x @ target_w
    w1 = kerna_rand_tensor((128, 256), 3, 0.08).requires_grad_(True)
    b1 = torch.zeros(256, dtype=torch.float32, requires_grad=True)
    w2 = kerna_rand_tensor((256, 256), 4, 0.06).requires_grad_(True)
    b2 = torch.zeros(256, dtype=torch.float32, requires_grad=True)
    w3 = kerna_rand_tensor((256, 10), 5, 0.08).requires_grad_(True)
    b3 = torch.zeros(10, dtype=torch.float32, requires_grad=True)
    params = [w1, b1, w2, b2, w3, b3]
    opt = torch.optim.AdamW(params, lr=0.003, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

    def forward():
        h1 = F.relu(x @ w1 + b1)
        h2 = F.relu(h1 @ w2 + b2)
        logits = h2 @ w3 + b3
        return F.mse_loss(logits, target)

    # Initial forward + backward (gradients before any update).
    loss0 = forward()
    loss0.backward()
    ref = {
        "INITIAL_LOSS": loss0.item(),
        "GRAD_W1_SUM": w1.grad.sum().item(),
        "GRAD_B1_SUM": b1.grad.sum().item(),
        "GRAD_W2_SUM": w2.grad.sum().item(),
        "GRAD_B2_SUM": b2.grad.sum().item(),
        "GRAD_W3_SUM": w3.grad.sum().item(),
        "GRAD_B3_SUM": b3.grad.sum().item(),
    }
    opt.zero_grad(set_to_none=True)

    # Record the loss at the start of each step, then update (matches parity_mlp.krn).
    for step in range(1, 21):
        loss = forward()
        if step in (1, 5, 10, 20):
            ref[f"LOSS_STEP_{step}"] = loss.item()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    # ---- compare ----
    # Tolerances: f32 reduction-order differences between Kerna and MKL/oneDNN.
    # Gradients are sums of many f32 entries; use mixed abs/rel tolerance.
    grad_tol = 1e-4   # abs tolerance for gradient sums
    loss_tol = 1e-5   # abs tolerance for losses (all losses are O(0.1) down to ~0.01)
    rows = []
    max_grad_diff = 0.0
    max_loss_diff = 0.0
    ok = True
    keys = [
        "INITIAL_LOSS", "GRAD_W1_SUM", "GRAD_B1_SUM", "GRAD_W2_SUM",
        "GRAD_B2_SUM", "GRAD_W3_SUM", "GRAD_B3_SUM",
        "LOSS_STEP_1", "LOSS_STEP_5", "LOSS_STEP_10", "LOSS_STEP_20",
    ]
    for k in keys:
        a = ker.get(k, float("nan"))
        b = ref.get(k, float("nan"))
        diff = abs(a - b)
        is_grad = "GRAD" in k
        tol = grad_tol * max(1.0, abs(b)) if is_grad else loss_tol
        if is_grad:
            max_grad_diff = max(max_grad_diff, diff)
        else:
            max_loss_diff = max(max_loss_diff, diff)
        passed = math.isfinite(diff) and diff <= tol
        ok = ok and passed
        rows.append({"metric": k, "kerna": a, "pytorch": b, "abs_diff": diff, "tol": tol, "pass": passed})

    print(f"PyTorch {torch.__version__} | float32 | threads={args.threads}")
    print(f"{'metric':<16} {'Kerna':>16} {'PyTorch':>16} {'abs_diff':>12} {'tol':>10}  result")
    for r in rows:
        print(f"{r['metric']:<16} {r['kerna']:>16.9g} {r['pytorch']:>16.9g} {r['abs_diff']:>12.3e} {r['tol']:>10.1e}  {'PASS' if r['pass'] else 'FAIL'}")
    print(f"max_loss_abs_diff={max_loss_diff:.3e} max_grad_sum_abs_diff={max_grad_diff:.3e}")
    print("PARITY_PASS" if ok else "PARITY_FAIL")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "passed": ok,
            "torch_version": torch.__version__,
            "threads": args.threads,
            "max_loss_abs_diff": max_loss_diff,
            "max_grad_sum_abs_diff": max_grad_diff,
            "metrics": rows,
        }, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
