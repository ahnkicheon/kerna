#!/usr/bin/env python3
"""Kerna v1.10.0 release benchmark driver.

Runs two generated microbenchmarks on the authoring host and writes
`benchmarks/v1100_release_results.json` (+ a `v1_10_0_release_bench` block in
`benchmarks/results.json`):

  benchmarks/v1100_pc4_decode.krn
      Streaming single-token decode (batch 1) at L = 512/1024/4096 for the f32
      cache, v1.3.0 gala_i84 (f32 scales), v1.5.0 gala_i84 (scale_f16=1) and
      the new pc_all22_4bit per-channel affine 4-bit decode
      (flash_attn_decode_gala_pc4, group = 128 and group = 16).  Reported: us
      per decode step, cache bytes per token (codes + metadata, stage scratch
      separate), rel L2^2 vs the f32 arm and the ratio to the f32 decode.
      Each arm replays the full L-token sequence inside its timed region, so
      the append (quantize + group fold) is included.

  benchmarks/v1100_neo_block.krn + tools/neo_autotune.py C harness
      matmul_bf16 with the Neo-autotuned tile table
      (runtime/kerna_autotune_bf16.h) against the v1.9.0 fixed 4x64 / full-K /
      all-threads tile.  The in-process C harness (tools/neo_autotune.py)
      times both arms interleaved with per-call minima of CLOCK_MONOTONIC and
      summed per-thread CPU time, so the shared host's load hits both arms
      alike.  Shapes: T=256/512/1024/2048 blocks (N=K=256) and rectangular
      (64x256x256, 256x1024x256, 1024x256x1024, 512x64x512).

Host honesty: the authoring container is a shared 4-vCPU AMD EPYC (AVX-512
F/BW/VL/DQ + VNNI + F16C + AVX512_BF16).  Every run records /proc/loadavg;
absolute numbers are window-specific, so the in-run arm ratios are the signal.
The decode benchmark is repeated `--trials` times and the per-trial ratio's
median is reported (min ms alongside).

Usage:
    python3 harness/bench_v1100.py [--kernac ./kernac] [--threads 4] [--trials 5]
                                  [--json benchmarks/v1100_release_results.json]
"""

import argparse
import datetime
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNAC = str(ROOT / "kernac")
sys.path.insert(0, str(ROOT / "tools"))
import neo_autotune as neo  # noqa: E402

DEC_LS = [512, 1024, 4096]
DEC_ARMS = ["GALA", "GALAF16", "PC4_128", "PC4_16"]
# cache bytes per token for GQA 4:2 dh=16 DKV=32 (CAP = L + 8)
DEC_BYTES_PER_TOK = {
    "F32": 2 * 32 * 4,
    "GALA": (15 + 16) * 4,
    "GALAF16": (13 + 14) * 4,
    "PC4_128": 32 + 2 * 32 * 4 / 128.0,
    "PC4_16": 32 + 2 * 32 * 4 / 16.0,
}
NEO_SHAPES = [(256, 256, 256), (512, 256, 256), (1024, 256, 256), (2048, 256, 256),
              (64, 256, 256), (256, 1024, 256), (1024, 256, 1024), (512, 64, 512)]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernac", default=KERNAC)
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--json", default=str(ROOT / "benchmarks" / "v1100_release_results.json"))
    args = ap.parse_args()

    env = dict(os.environ)
    env["KERNA_THREADS"] = str(args.threads)
    if args.cc:
        env["KERNAC_CC"] = args.cc
    cc = neo.find_cc(args.cc)

    res = {
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kerna_version": "1.10.0",
        "threads": args.threads,
        "hardware": {
            "cpu_model": next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo")
                               if ln.startswith("model name")), "unknown"),
            "logical_cpus": os.cpu_count(),
            "platform": sys.platform,
        },
        "pc4_decode": {}, "pc4_arms": [],
        "neo_shapes": [],
        "load_windows": [],
        "notes": [
            "pc4 decode = full L-token replay inside the timed region (append/quantize/group-fold included), "
            "batch 1, GQA 4:2, dh=16, DKV=32, period=L, CAP=L+8; %d trials, median of per-trial arm/f32 ratio, "
            "min ms alongside" % args.trials,
            "pc4_128 = group 128 (pc_all22_4bit default), pc4_16 = group 16; stage scratch [group, DKV] f32 is "
            "not counted in bytes/token (kstage+vstage = 2*group*32*4 B)",
            "neo = in-process C harness (tools/neo_autotune.py), per-call min over reps with CLOCK_MONOTONIC "
            "(wall, the selection metric) and summed per-thread CPU time; arms interleaved; table arm uses "
            "runtime/kerna_autotune_bf16.h (default runtime path), fixed arm = KERNA_BF16_TILE=64,4,0,4 (v1.9.0)",
            "absolute times are load-window specific; in-run arm ratios are the signal",
        ],
    }

    with tempfile.TemporaryDirectory(prefix="kerna-bench-v110-") as td:
        td = Path(td)
        dec_src = ROOT / "benchmarks" / "v1100_pc4_decode.krn"
        dec_bin = td / "v110_pc4_decode"
        p = run([args.kernac, "build", str(dec_src), "-o", str(dec_bin)], env=env)
        if p.returncode != 0:
            print(p.stderr[-3000:])
            raise SystemExit("build failed: v1100_pc4_decode.krn")

        trials_kv = []
        for trial in range(args.trials):
            la0 = loadavg()
            r = run([str(dec_bin)], env)
            la1 = loadavg()
            res["load_windows"].append({"bench": "pc4_decode", "trial": trial, "before": la0, "after": la1})
            kv = parse_kv(r.stdout)
            trials_kv.append(kv)
            print(f"pc4_decode trial {trial}: loadavg {la0[0]}->{la1[0]}")
        res["simd_level"] = trials_kv[0].get("SIMD_LEVEL")

        for L in DEC_LS:
            f_ms_min = min(float(kv[f"F32_L{L}_MS"]) for kv in trials_kv)
            f_ratios = []
            entry = {"L": L, "f32_ms_min": f_ms_min, "f32_us_per_step": f_ms_min * 1000.0 / L,
                     "f32_bytes_per_tok": DEC_BYTES_PER_TOK["F32"], "arms": []}
            for arm in DEC_ARMS:
                ms_min = min(float(kv[f"{arm}_L{L}_MS"]) for kv in trials_kv)
                ratios = [float(kv[f"{arm}_L{L}_MS"]) / float(kv[f"F32_L{L}_MS"]) for kv in trials_kv]
                med_ratio = statistics.median(ratios)
                rel_sq = float(trials_kv[0][f"{arm}_L{L}_REL_L2_SQ"])
                a = {
                    "arm": arm,
                    "ms_min": ms_min,
                    "us_per_step_min": ms_min * 1000.0 / L,
                    "ratio_to_f32_median": med_ratio,
                    "ratios_per_trial": ratios,
                    "bytes_per_tok": DEC_BYTES_PER_TOK[arm],
                    "vs_f32_bytes_x": DEC_BYTES_PER_TOK["F32"] / DEC_BYTES_PER_TOK[arm],
                    "rel_l2_sq": rel_sq,
                    "rel_l2": math.sqrt(rel_sq),
                    "sum": float(trials_kv[0][f"{arm}_L{L}_SUM"]),
                    "f32_sum": float(trials_kv[0][f"F32_L{L}_SUM"]),
                }
                entry["arms"].append(a)
                res["pc4_arms"].append({"L": L, **a})
                print(f"L={L} {arm:8s} {a['us_per_step_min']:8.2f} us/step  x{med_ratio:.3f} f32  "
                      f"{a['bytes_per_tok']:.2f} B/tok  relL2^2 {rel_sq:.3e}")
            res["pc4_decode"][f"L{L}"] = entry

        # ---------------- Neo matmul_bf16 tile A/B ----------------
        if cc is None:
            print("SKIP neo block: no C compiler for the in-process harness")
        else:
            env_h = dict(env)
            env_h["KERNA_POOL_SPIN"] = "0"
            accepted = {}
            try:
                nj = json.loads((ROOT / "benchmarks" / "neo_autotune_results.json").read_text())
                for a in nj.get("accepted", []):
                    accepted[tuple(a["shape"])] = (a["mc"], a["ncb"], a["kt"], a["nth"])
            except Exception:
                pass
            for si, (M, N, K) in enumerate(NEO_SHAPES):
                tb = accepted.get((M, N, K), neo.BASELINE)
                reps = neo.reps_for(M, N, K)
                try:
                    binp = neo.build_harness(cc, M, N, K, 5000 + 17 * si, td)
                    cfgs = [neo.BASELINE] if tb == neo.BASELINE else [neo.BASELINE, tb]
                    la0 = loadavg()
                    out = neo.run_harness(binp, env_h, reps, max(args.trials, 6), cfgs)
                    la1 = loadavg()
                except Exception as e:  # noqa: BLE001
                    print(f"neo {M}x{N}x{K}: FAILED {e}")
                    res["neo_shapes"].append({"M": M, "N": N, "K": K, "error": str(e)})
                    continue
                res["load_windows"].append({"bench": "neo_block", "shape": [M, N, K], "before": la0, "after": la1})
                b = out[neo.BASELINE]
                t = out[tb]
                chk_ok = abs(b["chk"] - t["chk"]) <= 1e-6 * max(1.0, abs(b["chk"]))
                rec = {
                    "M": M, "N": N, "K": K, "reps": reps,
                    "fixed_cfg": list(neo.BASELINE), "table_cfg": list(tb),
                    "table_applied": tb != neo.BASELINE,
                    "fixed_wall_ms": b["wall_min"], "table_wall_ms": t["wall_min"],
                    "fixed_cpu_ms": b["cpu_min"], "table_cpu_ms": t["cpu_min"],
                    "speedup_wall": b["wall_min"] / t["wall_min"],
                    "speedup_cpu": b["cpu_min"] / t["cpu_min"],
                    "gflops_fixed": 2.0 * M * N * K / b["wall_min"] / 1e6,
                    "gflops_table": 2.0 * M * N * K / t["wall_min"] / 1e6,
                    "checksum_equal": chk_ok,
                }
                res["neo_shapes"].append(rec)
                print(f"neo {M}x{N}x{K}: fixed {b['wall_min']:.5f} ms, table {t['wall_min']:.5f} ms "
                      f"(x{rec['speedup_wall']:.3f} wall, x{rec['speedup_cpu']:.3f} cpu) chk_ok={chk_ok}")

    out = Path(args.json)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {out}")

    rj = ROOT / "benchmarks" / "results.json"
    try:
        data = json.loads(rj.read_text())
    except Exception:
        data = {}
    data["v1_10_0_release_bench"] = {
        "date_utc": res["date_utc"], "source": "harness/bench_v1100.py",
        "raw_file": "benchmarks/v1100_release_results.json",
        "pc4_decode": {
            f"L{L}": {
                "f32_us": res["pc4_decode"][f"L{L}"]["f32_us_per_step"],
                "arms": {a["arm"]: {"us_per_step": a["us_per_step_min"],
                                    "ratio_to_f32": a["ratio_to_f32_median"],
                                    "bytes_per_tok": a["bytes_per_tok"],
                                    "rel_l2_sq": a["rel_l2_sq"]}
                         for a in res["pc4_decode"][f"L{L}"]["arms"]},
            } for L in DEC_LS},
        "neo": [{k: s[k] for k in ("M", "N", "K", "table_cfg", "table_applied", "speedup_wall",
                                   "speedup_cpu", "fixed_wall_ms", "table_wall_ms")}
                for s in res["neo_shapes"] if "error" not in s],
    }
    rj.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"updated {rj} (v1_10_0_release_bench)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
