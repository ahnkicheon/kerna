#!/usr/bin/env python3
"""PyTorch CPU baseline for the exact Kerna benchmark models.

Prints one JSON object on the last stdout line. Must be run with a Python that
has torch installed (e.g. a CPU wheel venv). Environment variables
OMP_NUM_THREADS/MKL_NUM_THREADS should match --threads for fair comparison.
"""

import argparse
import json
import math
import os
import struct
import sys
import time

try:
    import torch
    import torch.nn.functional as F
except Exception as e:  # pragma: no cover
    print(json.dumps({"error": f"torch import failed: {e}"}))
    sys.exit(2)

CASES = {
    "mlp_b32": {"kind": "mlp", "B": 32, "steps": 200, "lr": 0.003},
    "mlp_b64": {"kind": "mlp", "B": 64, "steps": 200, "lr": 0.003},
    "block_b16_d128": {"kind": "block", "B": 16, "D": 128, "H": 256, "scale": 0.0883883476, "steps": 100, "lr": 0.002},
    "block_b32_d256": {"kind": "block", "B": 32, "D": 256, "H": 512, "scale": 0.0625, "steps": 100, "lr": 0.002},
}


def f32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def kerna_rand_tensor(shape, seed, scale):
    """Bit-exact emulation of runtime/kerna.h kerna_tensor_rand (xorshift32)."""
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
        vals.append(f32(f32(f32(u * 2.0) - 1.0) * sc))
    return torch.tensor(vals, dtype=torch.float32).reshape(*shape)


def build_case(name):
    c = CASES[name]
    if c["kind"] == "mlp":
        B = c["B"]
        x = kerna_rand_tensor((B, 128), 1, 0.5)
        tw = kerna_rand_tensor((128, 10), 2, 0.2)
        target = x @ tw
        def P(shape, seed, scale):
            return kerna_rand_tensor(shape, seed, scale).requires_grad_(True)
        def Z(shape):
            return torch.zeros(shape, dtype=torch.float32, requires_grad=True)
        params = [
            P((128, 256), 3, 0.08), Z((256,)),
            P((256, 256), 4, 0.06), Z((256,)),
            P((256, 10), 5, 0.08), Z((10,)),
        ]
        w1, b1, w2, b2, w3, b3 = params
        def forward():
            h1 = F.relu(x @ w1 + b1)
            h2 = F.relu(h1 @ w2 + b2)
            logits = h2 @ w3 + b3
            return F.mse_loss(logits, target)
        return params, forward, c["lr"], c["steps"]
    B, D, H, sc = c["B"], c["D"], c["H"], c["scale"]
    x = kerna_rand_tensor((B, D), 11, 0.5)
    target = kerna_rand_tensor((B, D), 12, 0.5)
    def P(shape, seed):
        return kerna_rand_tensor(shape, seed, sc).requires_grad_(True)
    def Z(shape):
        return torch.zeros(shape, dtype=torch.float32, requires_grad=True)
    params = [
        P((D, D), 20), Z((D,)), P((D, D), 21), Z((D,)),
        P((D, D), 22), Z((D,)), P((D, D), 23), Z((D,)),
        P((D, H), 24), Z((H,)), P((H, D), 25), Z((D,)),
    ]
    wq, bq, wk, bk, wv, bv, wo, bo, w1, b1, w2, b2 = params
    def rms(t):
        return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6)
    def forward():
        xn = rms(x)
        q = xn @ wq + bq
        k = xn @ wk + bk
        v = xn @ wv + bv
        scores = (q @ k.transpose(0, 1)) * (D ** -0.5)
        probs = torch.softmax(scores, dim=-1)
        ctx = probs @ v
        attn = ctx @ wo + bo
        hidden = F.gelu(attn @ w1 + b1)
        out = attn + (hidden @ w2 + b2)
        return F.mse_loss(out, target)
    return params, forward, c["lr"], c["steps"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=list(CASES))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--steps", type=int, default=0, help="override step count")
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    params, forward, lr, steps = build_case(args.case)
    if args.steps:
        steps = args.steps

    # Measure initial loss before updates for a sanity trace.
    loss0 = forward()
    loss0.backward()
    initial_loss = float(loss0.item())
    for p in params:
        p.grad = None

    if args.compile:
        try:
            forward = torch.compile(forward, fullgraph=False)
        except Exception as e:
            print(json.dumps({"error": f"torch.compile setup failed: {type(e).__name__}: {e}"}))
            return 2

    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

    def one_step():
        opt.zero_grad(set_to_none=True)
        loss = forward()
        loss.backward()
        opt.step()
        return loss

    # Warmup (also triggers torch.compile compilation if requested).
    last_loss = initial_loss
    try:
        for _ in range(args.warmup):
            l = one_step()
            last_loss = float(l.item())
    except Exception as e:
        print(json.dumps({"error": f"torch.compile/warmup failed: {type(e).__name__}: {e}"}))
        return 2

    trial_ms = []
    for _ in range(args.trials):
        t0 = time.perf_counter()
        for _ in range(steps):
            l = one_step()
        dt = (time.perf_counter() - t0) * 1000.0
        trial_ms.append(dt)
        last_loss = float(l.item())
    trial_ms_sorted = sorted(trial_ms)
    med = trial_ms_sorted[len(trial_ms_sorted) // 2]
    result = {
        "case": args.case,
        "mode": "compile" if args.compile else "eager",
        "torch_version": torch.__version__,
        "threads": args.threads,
        "steps": steps,
        "trials_ms": trial_ms,
        "loop_ms_median": med,
        "ms_per_step_median": med / steps,
        "ms_per_step_min": min(trial_ms) / steps,
        "initial_loss": initial_loss,
        "final_loss": last_loss,
    }
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
