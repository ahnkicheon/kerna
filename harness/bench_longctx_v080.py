#!/usr/bin/env python3
"""Kerna v0.8.0 real long-context crossover bench: ATTN4 vs GDN_3to1.

v0.7.0 (harness/arch_v6.py) already measured T=64/T=128 step latency, but
T=256/T=512 were only analytic KV bytes. This bench generates a T-generic
copy of both compute-matched arms (same D=64 / 4 distinct layers / SwiGLU
FF=128 / Engram prelude / LayerScale(0.1) as harness/arch_v6.py, seed 101)
for every T in {64, 128, 256, 512} and measures REAL:

  - ms/step   : LAT_TRAIN_MS / LAT_STEPS_DONE  (forward+backward+AdamW,
                lat_steps measured steps after 5 warmup steps, random tokens)
  - infer_us  : F32_INFER_US (200-rep forward-only inference)
  - arena_peak: ARENA_PEAK_BYTES (arena_peak() after the run)
  - KV bytes  : analytic f32 KV / linear-attn state bytes (per sequence)

Both arms are built once per T with the SAME v0.8.0 runtime and their
binaries run interleaved (order rotated per trial) for --trials rounds;
host loadavg (1 min) is recorded per trial.

Usage:
  python3 harness/bench_longctx_v080.py [--tlens 64,128,256,512] [--trials 3]
                                       [--lat-steps 200] [--threads 4] [--cc zig]
"""

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARNESS = ROOT / "harness"
KERNAC = str(ROOT / "kernac")
sys.path.insert(0, str(HARNESS))
import closed_loop as cl  # noqa: E402
import arch_v6 as a6  # noqa: E402

ARMS = ("ATTN4", "GDN_3to1")


def loadavg():
    try:
        return float(Path("/proc/loadavg").read_text().split()[0])
    except Exception:
        return None


def rel(p):
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def main():
    ap = argparse.ArgumentParser(description="Kerna v0.8.0 long-context ATTN4 vs GDN_3to1 crossover bench")
    ap.add_argument("--tlens", default="64,128,256,512")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--lat-steps", type=int, default=200)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--runs-dir", default=str(HARNESS / "runs"))
    ap.add_argument("--out", default=str(HARNESS / "longctx_v080_results.json"))
    args = ap.parse_args()

    cc = cl.find_compiler(args.cc)
    if cc is None:
        print("ERROR: no C compiler found", file=sys.stderr)
        return 2
    cc_env = dict(os.environ)
    cc_env["KERNAC_CC"] = cc
    cc_env["KERNA_THREADS"] = str(args.threads)
    tlens = [int(x) for x in args.tlens.split(",") if x.strip()]
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    sha, dirty = cl.git_info()

    print(f"== Kerna v0.8.0 long-context crossover: ATTN4 vs GDN_3to1 | T={tlens} "
          f"seed={args.seed} lat_steps={args.lat_steps} trials={args.trials} ==")

    results = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "cpu": platform.processor() or "x86_64",
            "cpu_model": next((ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                               if ln.lower().startswith("model name")), "x86_64"),
            "logical_cpus": os.cpu_count(), "platform": platform.platform(),
        },
        "threads": args.threads, "trials": args.trials, "seed": args.seed,
        "lat_steps": args.lat_steps, "cc": Path(cc).name,
        "git_commit": sha, "git_dirty": dirty,
        "method": (
            "Both arms are the compute-matched architectures of harness/arch_v6.py "
            "(D=64, 4 distinct layers, H=4/dh=16 for GDN, single-head D=64 RoPE attention, "
            "SwiGLU FF=128, LayerScale(0.1), Engram 1024x16 prelude, seed-101 init stream); "
            "generate_source(mode='lat') emits a T-generic random-token training loop. Each "
            "binary runs 5 warmup + lat_steps measured forward+backward+AdamW steps inside one "
            "process, then 200 forward-only inference reps; ms/step = LAT_TRAIN_MS/LAT_STEPS_DONE, "
            "infer_us = F32_INFER_US, arena_peak = ARENA_PEAK_BYTES. ATTN4 and GDN_3to1 binaries "
            "for each T run interleaved (order rotated per trial); headline = min over trials, "
            "median also recorded. KV bytes are analytic f32 per-sequence cache/state sizes: "
            "full RoPE attention caches K and V for T positions (2*T*D*4 B/layer); GDN state is "
            "H*dh*dh*4 B per layer (constant in T)."
        ),
        "kv_bytes_analytic": {
            f"T{T}": {arm: a6.kv_bytes(a6.ARM_BLOCKS[arm], T) for arm in ARMS} for T in tlens
        },
        "macs": {
            f"T{T}": {arm: {"forward_macs_per_seq": a6.forward_macs(a6.ARM_BLOCKS[arm], T),
                            "train_macs_per_step": a6.forward_macs(a6.ARM_BLOCKS[arm], T) * 3}
                       for arm in ARMS} for T in tlens
        },
        "latency": {},
        "raw_trials": {},
    }

    for T in tlens:
        bins = {}
        dirs = {}
        for arm in ARMS:
            blocks = a6.ARM_BLOCKS[arm]
            src = a6.generate_source(arm, blocks, args.seed, args.lat_steps, t_len=T,
                                     mode="lat", lat_steps=args.lat_steps)
            src = src.replace("by harness/arch_v6.py", "by harness/bench_longctx_v080.py (arch_v6.generate_source)")
            run_id = f"V8LONG_T{T}_{arm}_s{args.seed}"
            rdir = runs_dir / run_id
            rdir.mkdir(parents=True, exist_ok=True)
            src_path = rdir / "model.krn"
            src_path.write_text(src, encoding="utf-8")
            bin_path = rdir / "model.bin"
            cmd = [KERNAC, "build", str(src_path), "-o", str(bin_path), "--cc", str(cc)]
            b_rc, b_out, b_err, b_wall, _ = cl.wait4_run(cmd, env=cc_env, timeout=300)
            if b_rc != 0:
                print(f"build failed {run_id}: {(b_err or b_out)[-800:]}", file=sys.stderr)
                return 1
            dirs[arm] = rdir
            bins[arm] = (bin_path, src_path, run_id, b_wall)
            (rdir / "meta.json").write_text(json.dumps({
                "run_id": run_id, "arm": arm, "blocks": blocks, "seed": args.seed,
                "steps": args.lat_steps, "T": T, "task": {"name": f"random_tokens_latency_T{T}", "T": T, "V": 8},
                "threads": args.threads, "cc": Path(cc).name,
                "source_sha256": hashlib.sha256(src.encode()).hexdigest(),
                "params_active": a6.param_count_active(blocks),
                "params_inactive_table": a6.ETAB_ROWS * a6.ETAB_DIM,
                "train_macs_per_step": a6.forward_macs(blocks, T) * 3,
                "infer_macs_per_seq": a6.forward_macs(blocks, T),
                "kv_bytes": {f"T{T}": a6.kv_bytes(blocks, T)},
                "hardware": {"cpu": platform.processor() or "x86_64", "logical_cpus": os.cpu_count(),
                             "platform": platform.platform()},
                "build_wall_s": b_wall, "built_at": datetime.now(timezone.utc).isoformat(),
            }, indent=2), encoding="utf-8")

        raw = {arm: [] for arm in ARMS}
        for t in range(args.trials):
            order = list(ARMS)
            if t % 2 == 1:
                order = order[::-1]
            for arm in order:
                bin_path, src_path, run_id, _ = bins[arm]
                rc, out, err, wall_s, rss_mb = cl.wait4_run([str(bin_path)], env=cc_env, timeout=600)
                kv = cl.parse_kv(out)
                rec = {
                    "trial": t, "rc": rc, "wall_s": wall_s, "peak_rss_mb": rss_mb,
                    "load1": loadavg(),
                    "steps_done": kv.get("LAT_STEPS_DONE"),
                    "train_ms": kv.get("LAT_TRAIN_MS"),
                    "ms_per_step": (kv["LAT_TRAIN_MS"] / kv["LAT_STEPS_DONE"]
                                    if kv.get("LAT_STEPS_DONE") else None),
                    "infer_us": kv.get("LAT_F32_INFER_US"),
                    "arena_peak_bytes": kv.get("ARENA_PEAK_BYTES"),
                    "watchdog_bad": kv.get("WATCHDOG_BAD"),
                    "sink": kv.get("SINK"),
                }
                raw[arm].append(rec)
                if t == 0:
                    rdir = dirs[arm]
                    (rdir / "stdout.txt").write_text(out, encoding="utf-8")
                    (rdir / "stderr.txt").write_text(err, encoding="utf-8")
                    (rdir / "metrics.json").write_text(json.dumps({"kv": kv}, indent=2), encoding="utf-8")
                print(f"  T={T:4d} {arm:9s} trial {t + 1}/{args.trials} ok={rc == 0} "
                      f"ms/step={rec['ms_per_step']:.3f} infer_us={rec['infer_us']:.1f} "
                      f"arena={rec['arena_peak_bytes']:.0f} load1={rec['load1']}")

        summary = {}
        for arm in ARMS:
            ok = [r for r in raw[arm] if r["rc"] == 0 and r["ms_per_step"]]
            if not ok:
                summary[arm] = {"ok": False}
                continue
            summary[arm] = {
                "ok": True,
                "ms_per_step_min": min(r["ms_per_step"] for r in ok),
                "ms_per_step_median": statistics.median(r["ms_per_step"] for r in ok),
                "infer_us_min": min(r["infer_us"] for r in ok),
                "infer_us_median": statistics.median(r["infer_us"] for r in ok),
                "arena_peak_bytes": ok[0]["arena_peak_bytes"],
                "steps_done": ok[0]["steps_done"],
                "watchdog_bad": ok[0]["watchdog_bad"],
                "train_macs_per_step": a6.forward_macs(a6.ARM_BLOCKS[arm], T) * 3,
                "infer_macs_per_seq": a6.forward_macs(a6.ARM_BLOCKS[arm], T),
                "kv_bytes": a6.kv_bytes(a6.ARM_BLOCKS[arm], T),
                "run_dir": rel(dirs[arm]),
            }
        a, g = summary.get("ATTN4", {}), summary.get("GDN_3to1", {})
        if a.get("ok") and g.get("ok"):
            summary["ms_per_step_ratio_GDN_over_ATTN4"] = g["ms_per_step_min"] / a["ms_per_step_min"]
            summary["infer_us_ratio_GDN_over_ATTN4"] = g["infer_us_min"] / a["infer_us_min"]
            summary["kv_bytes_saved_pct_GDN_vs_ATTN4"] = (
                (1.0 - g["kv_bytes"]["total_bytes"] / a["kv_bytes"]["total_bytes"]) * 100.0)
            summary["arena_peak_ratio_GDN_over_ATTN4"] = (
                g["arena_peak_bytes"] / a["arena_peak_bytes"] if a["arena_peak_bytes"] else None)
        results["latency"][f"T{T}"] = summary
        results["raw_trials"][f"T{T}"] = raw

    # crossover: smallest T at which GDN_3to1 is faster (min ms/step & min infer_us)
    cross_step = None
    cross_infer = None
    for T in tlens:
        s = results["latency"][f"T{T}"]
        if "ms_per_step_ratio_GDN_over_ATTN4" in s:
            if cross_step is None and s["ms_per_step_ratio_GDN_over_ATTN4"] < 1.0:
                cross_step = T
            if cross_infer is None and s["infer_us_ratio_GDN_over_ATTN4"] < 1.0:
                cross_infer = T
    results["crossover_T"] = {
        "ms_per_step_GDN_faster_from_T": cross_step,
        "infer_us_GDN_faster_from_T": cross_infer,
    }
    results["loadavg_1min_end"] = loadavg()

    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n== ATTN4 vs GDN_3to1 crossover (min over trials) ==")
    print("| T | arm | ms/step | infer_us | arena_peak | KV bytes | KV saved % |")
    print("|---:|---|---:|---:|---:|---:|---:|")
    for T in tlens:
        s = results["latency"][f"T{T}"]
        for arm in ("ATTN4", "GDN_3to1"):
            x = s[arm]
            if x.get("ok"):
                print(f"| {T} | {arm} | {x['ms_per_step_min']:.3f} | {x['infer_us_min']:.1f} | "
                      f"{int(x['arena_peak_bytes']):,} | {x['kv_bytes']['total_bytes']:,} | "
                      f"{x['kv_bytes']['saved_vs_full4_pct']:.1f}% |")
        if "ms_per_step_ratio_GDN_over_ATTN4" in s:
            print(f"| {T} | ratio GDN/ATTN4 | {s['ms_per_step_ratio_GDN_over_ATTN4']:.3f}x | "
                  f"{s['infer_us_ratio_GDN_over_ATTN4']:.3f}x | "
                  f"{s['arena_peak_ratio_GDN_over_ATTN4']:.3f}x | | |")
    print(f"\ncrossover: {results['crossover_T']}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
