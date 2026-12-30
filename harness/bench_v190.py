#!/usr/bin/env python3
"""Kerna v1.9.0 release benchmark driver.

Runs two generated `.krn` micro binaries on the authoring host and writes
`benchmarks/v190_release_results.json` (+ a `v1_9_0_release_bench` block in
`benchmarks/results.json`):

  benchmarks/v19_bf16_block.krn
      BF16 activation block (two linears + residual) vs the f32 block, for
      T = 256/512/1024 at D = 256, uniform and with a 10x activation-channel
      outlier.  Reported: ms per 3-call block, GFLOP/s (2*T*D*D MACs per
      linear, 2 linears), bf16-vs-f32 speedup and the error of the bf16 arm
      against the f32 arm on identical inputs.

  benchmarks/v19_kaxis_decode.krn
      Streaming decode (batch 1) at L = 512/1024/4096 for the f32 cache and the
      five K-axis arms (K8V8/K8V4/K4V8 per-token keys, K8V4/K4V8 grouped
      per-channel keys, g = 32).  Reported: us per decode step, bytes per token
      of the cache (payload + metadata) and each arm's ratio to the f32 decode.

Host honesty: the authoring container is a shared 4-vCPU AMD EPYC (AVX-512
F/BW/VL/DQ + VNNI + F16C + AVX512_BF16).  Every run records /proc/loadavg
before and after the binary; absolute numbers are window-specific, so the
in-run arm ratios are the signal.  Interleaved arm order, best of 3 trials.

Usage:
    python3 harness/bench_v190.py [--kernac ./kernac] [--threads 4] [--trials 3]
                                  [--json benchmarks/v190_release_results.json]
"""

import argparse
import datetime
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNAC = str(ROOT / "kernac")

BF16_SHAPES = [(256, 256), (512, 256), (1024, 256)]
KAXIS_L = [512, 1024, 4096]
KAXIS_ARMS = [
    ("k8v8_pert", "K8V8_PERT", 8, 8, 0, (6, 6)),
    ("k8v4_pert", "K8V4_PERT", 8, 4, 0, (6, 4)),
    ("k4v8_pert", "K4V8_PERT", 4, 8, 0, (4, 6)),
    ("k8v4_grp32", "K8V4_GRP", 8, 4, 32, (4, 4)),
    ("k4v8_grp32", "K4V8_GRP", 4, 8, 32, (2, 6)),
]


def loadavg():
    try:
        return open("/proc/loadavg").read().split()[:3]
    except OSError:
        return ["?", "?", "?"]


def run(cmd, env, timeout=1800):
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)


def parse_kv(text):
    out = {}
    for ln in text.splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def build(src, out, env):
    p = run([KERNAC, "build", str(src), "-o", str(out)], env)
    if p.returncode != 0:
        print(p.stdout[-2000:])
        print(p.stderr[-4000:])
        raise SystemExit(f"build failed: {src}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernac", default=KERNAC)
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--json", default=str(ROOT / "benchmarks" / "v190_release_results.json"))
    args = ap.parse_args()

    env = dict(os.environ)
    env["KERNA_THREADS"] = str(args.threads)
    if args.cc:
        env["KERNAC_CC"] = args.cc

    res = {
        "date_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kerna_version": "1.9.0",
        "threads": args.threads,
        "hardware": {
            "cpu_model": next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo")
                               if ln.startswith("model name")), "unknown"),
            "logical_cpus": os.cpu_count(),
            "platform": sys.platform,
        },
        "bf16_block": {}, "bf16_shapes": [], "kaxis": {}, "kaxis_arms": [],
        "load_windows": [],
        "notes": [
            "bf16 activation block = matmul_bf16(x,W1) -> matmul_bf16(h,W2) -> add_bf16(y,x), 3 calls per "
            "timed region (now_ms), interleaved f32 / bf16 arms in one process",
            "kaxis decode = full L-token replay inside the timed region, so the append (quantize + group "
            "re-quantize) is included; batch = 1, GQA 4:2, dh = 16, DKV = 32",
            "absolute times are load-window specific; in-run arm ratios are the signal",
        ],
    }

    with tempfile.TemporaryDirectory(prefix="kerna-bench-v190-") as td:
        td = Path(td)
        bf16_src = ROOT / "benchmarks" / "v19_bf16_block.krn"
        kax_src = ROOT / "benchmarks" / "v19_kaxis_decode.krn"
        bf16_bin = build(bf16_src, td / "v19_bf16_block", env)
        kax_bin = build(kax_src, td / "v19_kaxis_decode", env)

        # ---------------- BF16 block ----------------
        best = {}
        for trial in range(args.trials):
            la0 = loadavg()
            r = run([str(bf16_bin)], env)
            la1 = loadavg()
            res["load_windows"].append({"bench": "bf16_block", "trial": trial, "before": la0, "after": la1})
            kv = parse_kv(r.stdout)
            for k, v in kv.items():
                try:
                    x = float(v)
                except ValueError:
                    continue
                if k.endswith("_MS"):
                    best[k] = min(best.get(k, 1e30), x)
                else:
                    best[k] = x
            print(f"bf16 trial {trial}: loadavg {la0[0]}->{la1[0]}")
        for T, D in BF16_SHAPES:
            f = best[f"BF16_T{T}_F32_MS"]
            b = best[f"BF16_T{T}_BF16_MS"]
            fo = best[f"BF16O_T{T}_F32_MS"]
            bo = best[f"BF16O_T{T}_BF16_MS"]
            macs = 2 * T * D * D
            res["bf16_shapes"].append({
                "T": T, "D": D,
                "f32_ms": f, "bf16_ms": b, "speedup": f / b,
                "f32_gflops": macs * 2 / f / 1e3, "bf16_gflops": macs * 2 / b / 1e3,
                "rel_l2_sq": best[f"BF16_T{T}_REL_L2_SQ"],
                "rel_l2": math.sqrt(best[f"BF16_T{T}_REL_L2_SQ"]),
                "maxdiff": best[f"BF16_T{T}_MAXDIFF"],
                "outlier_f32_ms": fo, "outlier_bf16_ms": bo, "outlier_speedup": fo / bo,
                "outlier_rel_l2_sq": best[f"BF16O_T{T}_REL_L2_SQ"],
                "outlier_rel_l2": math.sqrt(best[f"BF16O_T{T}_REL_L2_SQ"]),
                "outlier_maxdiff": best[f"BF16O_T{T}_MAXDIFF"],
            })
        res["bf16_hw"] = best.get("BF16_HW")
        res["bf16_block"] = {"shapes": res["bf16_shapes"]}

        # ---------------- K-axis decode ----------------
        ks = {}
        for trial in range(args.trials):
            la0 = loadavg()
            r = run([str(kax_bin)], env)
            la1 = loadavg()
            res["load_windows"].append({"bench": "kaxis_decode", "trial": trial, "before": la0, "after": la1})
            kv = parse_kv(r.stdout)
            for k, v in kv.items():
                try:
                    x = float(v)
                except ValueError:
                    continue
                if k.endswith("_MS"):
                    ks[k] = min(ks.get(k, 1e30), x)
            print(f"kaxis trial {trial}: loadavg {la0[0]}->{la1[0]}")

        for L in KAXIS_L:
            f_ms = ks[f"F32_L{L}_MS"]
            f_us = f_ms * 1000.0 / L
            arms = []
            for name, key, kb, vb, g, rows in KAXIS_ARMS:
                ms = ks[f"{key}_L{L}_MS"]
                us = ms * 1000.0 / L
                rk, rv = rows
                cap = L + 8
                payload = cap * 32 * (kb + vb) / 8.0
                if g:
                    groups = (cap + g - 1) // g
                    meta = groups * 2 * 2 * 16 * 4 + cap * 2 * 4
                else:
                    meta = cap * 2 * 4 + cap * 2 * 4
                total = payload + meta
                arms.append({
                    "arm": name, "k_bits": kb, "v_bits": vb, "key_group": g,
                    "us_per_step": us, "vs_f32": us / f_us,
                    "row_words_k": rk, "row_words_v": rv,
                    "bytes_per_tok": total / cap, "payload_bytes_per_tok": payload / cap,
                    "metadata_bytes_per_tok": meta / cap,
                    "ms_full_replay": ms,
                })
            entry = {
                "L": L, "f32_us_per_step": f_us, "arms": arms,
                "best_arm": min(arms, key=lambda a: a["us_per_step"])["arm"],
            }
            res["kaxis"][f"L{L}"] = entry
            res["kaxis_arms"] += [{"L": L, **a} for a in arms]
            print(f"L={L}: f32 {f_us:.2f} us/step | " + ", ".join(
                f"{a['arm']} {a['us_per_step']:.2f} ({a['vs_f32']:.2f}x)" for a in arms))

    out = Path(args.json)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {out}")

    # also park a compact block in benchmarks/results.json
    rj = ROOT / "benchmarks" / "results.json"
    try:
        data = json.loads(rj.read_text())
    except Exception:
        data = {}
    data["v1_9_0_release_bench"] = {
        "date_utc": res["date_utc"], "source": "harness/bench_v190.py",
        "raw_file": "benchmarks/v190_release_results.json",
        "bf16": [{k: s[k] for k in ("T", "D", "f32_ms", "bf16_ms", "speedup", "rel_l2", "outlier_speedup")}
                 for s in res["bf16_shapes"]],
        "kaxis": {f"L{L}": {"f32_us": res["kaxis"][f"L{L}"]["f32_us_per_step"],
                           "arms": {a["arm"]: a["us_per_step"] for a in res["kaxis"][f"L{L}"]["arms"]}}
                  for L in KAXIS_L},
    }
    rj.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"updated {rj} (v1_9_0_release_bench)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
