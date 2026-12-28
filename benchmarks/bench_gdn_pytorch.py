#!/usr/bin/env python3
"""PyTorch CPU reference for the Kerna v0.5.0 GDN vs full-attention microbenchmark.

Times, for T in {64, 128, 256, 512}, D=64, H=4 (dh=16), batch = one sequence:
  - naive GDN scan only (the M4 recurrence as a Python loop: alpha/beta sigmoid
    gates, L2-normalized q/k, delta-rule state S[H,dh,dh], per-head RMSNorm)
    forward only and forward+backward (torch autograd through the loop)
  - full GDN sublayer step (q/k/v + write/decay gate projections, naive scan,
    output projection, MSE) forward only and forward+backward
  - full RoPE attention sublayer (q/k/v projections, RoPE, softmax(qk^T/sqrt(D))v,
    output projection) forward only and forward+backward

Same shapes/tasks as benchmarks/gdn_microbench.krn. Prints one JSON object.

Usage:
  python benchmarks/bench_gdn_pytorch.py [--threads 4] [--trials 5]
"""

import argparse
import json
import statistics
import time


def make_rope(T, D):
    import torch
    freqs = 1.0 / (10000.0 ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
    ang = torch.outer(torch.arange(T, dtype=torch.float32), freqs)
    c = torch.cos(ang).repeat_interleave(2, dim=-1)
    s = torch.sin(ang).repeat_interleave(2, dim=-1)
    return c, s


def apply_rope(x, c, s):
    import torch
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    xr = torch.stack([-x2, x1], dim=-1).flatten(-2)
    return x * c + xr * s


def gdn_scan_only(q, k, v, beta, alpha, H, dh):
    """Naive Python-loop delta rule (the M4 GDNBlock recurrence)."""
    import torch
    import torch.nn.functional as F
    T = q.shape[0]
    qh = F.normalize(q.view(T, H, dh), dim=-1) * (dh ** -0.5)
    kh = F.normalize(k.view(T, H, dh), dim=-1)
    vh = v.view(T, H, dh)
    S = q.new_zeros(H, dh, dh)
    outs = []
    for t in range(T):
        at = alpha[t].view(H, 1, 1)
        bt = beta[t].view(H, 1, 1)
        kt = kh[t]
        vt = vh[t]
        S = S * at
        pred = torch.einsum("hkv,hk->hv", S, kt)
        err = vt - pred
        S = S + bt * kt.unsqueeze(-1) * err.unsqueeze(-2)
        ot = torch.einsum("hkv,hk->hv", S, qh[t])
        outs.append(ot)
    o = torch.stack(outs, dim=0)
    o = o / torch.sqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6)
    return o.reshape(T, H * dh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--trials", type=int, default=5)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.threads)

    D = 64
    H = 4
    dh = 16
    sizes = (64, 128, 256, 512)
    reps_scan = {64: 200, 128: 100, 256: 50, 512: 20}
    reps_step = {64: 20, 128: 10, 256: 5, 512: 3}

    data = {}
    for T in sizes:
        gen = torch.Generator().manual_seed(7000 + T)
        def r(shape, sc):
            return (torch.rand(*shape, generator=gen) * 2.0 - 1.0) * sc
        x = r((T, D), 0.3)
        wq = r((D, D), 0.1); wk = r((D, D), 0.1); wv = r((D, D), 0.1)
        wbg = r((D, H), 0.2); wag = r((D, H), 0.2); wo = r((D, D), 0.1)
        tgt = r((T, D), 0.3)
        rope = make_rope(T, D)
        data[T] = dict(x=x, wq=wq, wk=wk, wv=wv, wbg=wbg, wag=wag, wo=wo, tgt=tgt, rope=rope)

    def time_fn(fn, reps):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        return (time.perf_counter() - t0) * 1e6 / reps

    # warmup
    for T in sizes:
        d = data[T]
        x = d["x"].requires_grad_(True)
        q = x @ d["wq"]; k = x @ d["wk"]; v = x @ d["wv"]
        beta = torch.sigmoid(x @ d["wbg"]); alpha = torch.sigmoid(x @ d["wag"])
        y = gdn_scan_only(q, k, v, beta, alpha, H, dh)
        y.sum().backward()

    out = {"torch_version": torch.__version__, "threads": args.threads, "trials": args.trials, "sizes": {}}
    per_T = {T: {} for T in sizes}
    for _trial in range(args.trials):
        for T in sizes:
            d = data[T]
            x = d["x"]; wq = d["wq"]; wk = d["wk"]; wv = d["wv"]
            wbg = d["wbg"]; wag = d["wag"]; wo = d["wo"]; tgt = d["tgt"]
            c, s = d["rope"]

            # ---- naive scan only (forward) ----
            with torch.no_grad():
                q0 = x @ wq; k0 = x @ wk; v0 = x @ wv
                b0 = torch.sigmoid(x @ wbg); a0 = torch.sigmoid(x @ wag)
                ms = time_fn(lambda: gdn_scan_only(q0, k0, v0, b0, a0, H, dh), reps_scan[T])
            per_T[T].setdefault("gdn_scan_fwd_us", []).append(ms)

            # ---- naive scan step (forward + backward) ----
            def scan_step():
                xr = x.clone().requires_grad_(True)
                q = xr @ wq; k = xr @ wk; v = xr @ wv
                beta = torch.sigmoid(xr @ wbg); alpha = torch.sigmoid(xr @ wag)
                o = gdn_scan_only(q, k, v, beta, alpha, H, dh)
                loss = ((o - tgt) ** 2).mean()
                loss.backward()
            per_T[T].setdefault("gdn_scan_step_us", []).append(time_fn(scan_step, reps_step[T]))

            # ---- full GDN sublayer forward ----
            def gdn_fwd():
                q = x @ wq; k = x @ wk; v = x @ wv
                beta = torch.sigmoid(x @ wbg); alpha = torch.sigmoid(x @ wag)
                return gdn_scan_only(q, k, v, beta, alpha, H, dh) @ wo
            with torch.no_grad():
                per_T[T].setdefault("gdn_fwd_us", []).append(time_fn(gdn_fwd, reps_scan[T]))

            # ---- full GDN sublayer step ----
            def gdn_step():
                xr = x.clone().requires_grad_(True)
                q = xr @ wq; k = xr @ wk; v = xr @ wv
                beta = torch.sigmoid(xr @ wbg); alpha = torch.sigmoid(xr @ wag)
                y = gdn_scan_only(q, k, v, beta, alpha, H, dh) @ wo
                loss = ((y - tgt) ** 2).mean()
                loss.backward()
            per_T[T].setdefault("gdn_step_us", []).append(time_fn(gdn_step, reps_step[T]))

            # ---- full RoPE attention forward ----
            def attn_fwd():
                q = apply_rope(x @ wq, c, s)
                k = apply_rope(x @ wk, c, s)
                v = x @ wv
                p = torch.softmax((q @ k.t()) * (D ** -0.5), dim=-1)
                return (p @ v) @ wo
            with torch.no_grad():
                per_T[T].setdefault("attn_fwd_us", []).append(time_fn(attn_fwd, reps_scan[T]))

            # ---- full RoPE attention step ----
            def attn_step():
                xr = x.clone().requires_grad_(True)
                q = apply_rope(xr @ wq, c, s)
                k = apply_rope(xr @ wk, c, s)
                v = xr @ wv
                p = torch.softmax((q @ k.t()) * (D ** -0.5), dim=-1)
                y = (p @ v) @ wo
                loss = ((y - tgt) ** 2).mean()
                loss.backward()
            per_T[T].setdefault("attn_step_us", []).append(time_fn(attn_step, reps_step[T]))

    for T in sizes:
        entry = {}
        for k, vals in per_T[T].items():
            entry[k] = {"min": min(vals), "median": statistics.median(vals), "values": vals}
        out["sizes"][str(T)] = entry
    print(json.dumps(out))


if __name__ == "__main__":
    main()
