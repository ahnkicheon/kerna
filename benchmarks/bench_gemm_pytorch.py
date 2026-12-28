#!/usr/bin/env python3
"""PyTorch CPU reference for the Kerna v0.3.0 GEMM microbenchmark.

Times torch.mm (f32) and torch._int_mm (int8 x int8 -> int32 oneDNN path) for
square matrices 64, 256, 512, 1024, matched to benchmarks/gemm_microbench.krn.
Repeats `--trials` interleaved rounds and reports the minimum and median ms/op
and GFLOP/s (or GOPS = 2*N^3 / t). Prints one JSON object on stdout.

Usage:
  python benchmarks/bench_gemm_pytorch.py [--threads 4] [--trials 5]
"""

import argparse
import json
import statistics
import time


REPS = {64: 300, 256: 100, 512: 30, 1024: 8}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--trials", type=int, default=5)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.threads)

    sizes = (64, 256, 512, 1024)
    data = {s: {"f32": [], "int8": []} for s in sizes}
    for s in sizes:
        gen = torch.Generator().manual_seed(1000 + s)
        data[s]["a"] = torch.randn(s, s, generator=gen, dtype=torch.float32)
        data[s]["b"] = torch.randn(s, s, generator=gen, dtype=torch.float32)
        data[s]["ai"] = torch.randint(-127, 127, (s, s), generator=gen, dtype=torch.int8)
        data[s]["bi"] = torch.randint(-127, 127, (s, s), generator=gen, dtype=torch.int8)
    # warmup
    for s in sizes:
        for _ in range(3):
            torch.mm(data[s]["a"], data[s]["b"])
            try:
                torch._int_mm(data[s]["ai"], data[s]["bi"])
            except Exception:
                pass

    for _trial in range(args.trials):
        for s in sizes:
            reps = REPS[s]
            a, b = data[s]["a"], data[s]["b"]
            t0 = time.perf_counter()
            sink = 0.0
            for _ in range(reps):
                c = torch.mm(a, b)
                sink += float(c[0, 0])
            dt = time.perf_counter() - t0
            data[s]["f32"].append(dt * 1000.0 / reps)
            try:
                ai, bi = data[s]["ai"], data[s]["bi"]
                t0 = time.perf_counter()
                sink_i = 0
                for _ in range(reps):
                    ci = torch._int_mm(ai, bi)
                    sink_i += int(ci[0, 0])
                dt_i = time.perf_counter() - t0
                data[s]["int8"].append(dt_i * 1000.0 / reps)
            except Exception:
                pass

    out = {"torch_version": torch.__version__, "threads": args.threads, "trials": args.trials, "sizes": {}}
    for s in sizes:
        reps = REPS[s]
        entry = {"reps": reps}
        for kind, key in (("f32", "f32"), ("int8", "int8")):
            vals = data[s][key]
            if not vals:
                if kind == "int8":
                    entry["int8_int_mm"] = {"error": "torch._int_mm unavailable"}
                continue
            mn = min(vals)
            md = statistics.median(vals)
            entry[key] = {
                "ms_per_op_min": mn,
                "gflops_min": 2.0 * s * s * s / (mn / 1000.0) / 1e9,
                "ms_per_op_median": md,
                "gflops_median": 2.0 * s * s * s / (md / 1000.0) / 1e9,
                "trials_ms": vals,
            }
        if "int8" in entry:
            entry["int8_int_mm"] = {
                "ms_per_op_min": entry["int8"]["ms_per_op_min"],
                "gops_min": entry["int8"]["gflops_min"],
                "ms_per_op_median": entry["int8"]["ms_per_op_median"],
                "gops_median": entry["int8"]["gflops_median"],
                "dtype_note": "int8 x int8 -> int32 raw GEMM (oneDNN), no activation quant / scale",
            }
            del entry["int8"]
        out["sizes"][str(s)] = entry

    print(json.dumps(out))


if __name__ == "__main__":
    main()
