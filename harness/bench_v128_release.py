#!/usr/bin/env python3
"""Kerna v1.28.0 release benchmark driver.

Builds and runs the two v1.28.0 harnesses and writes
benchmarks/v1280_release_results.json:

  Part 1  harness/bench_v128_fused_pre.c  (interleaved in-process paired A/B:
          frozen v1.27.0 kernels vs v1.28.0 fused-precompute kernels, same
          binary, 1 thread, 32 arms = op {gdn2,gdn1} x dh {16,32,48,64} x
          T {16,64,128,256})
  Part 2  harness/bench_v128_wavefit.c    (mixed-length INT4 pc4 KV decode:
          uniform default / uniform best / WaveFit auto on the same batch,
          alternated in-process, 4 threads; rel L2 vs f64 reference,
          planned slot pages and measured per-slot busy us = thread/wave
          load balance)

Usage:
  python3 harness/bench_v128_release.py [--cc /path/to/zig|gcc]
      [--pairs 15] [--target-us 200] [--wf-reps 21] [--threads 4]
      [--out benchmarks/v1280_release_results.json]
"""
import argparse
import datetime
import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from compiler import __version__ as kerna_version  # type: ignore
except Exception:
    kerna_version = "1.28.0"


def find_compiler(explicit=None):
    cand = explicit or os.environ.get("KERNAC_CC")
    if cand:
        if os.path.sep in cand and Path(cand).exists():
            return cand
        w = shutil.which(cand)
        if w:
            return w
        if Path(cand).exists():
            return cand
    for name in ("gcc", "clang", "cc", "zig"):
        w = shutil.which(name)
        if w:
            return w
    local = str(Path.home() / ".local/bin/zig")
    return local if Path(local).exists() else None


def build(cc, src, out):
    base = [cc, "cc"] if Path(cc).name.lower().startswith("zig") else [cc]
    cmd = base + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                  "-pthread", "-w", "-I", str(ROOT / "runtime"), str(src), "-o", str(out), "-lm"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
    if r.returncode != 0:
        print(r.stderr[-3000:], file=sys.stderr)
        raise SystemExit("bench build failed: " + str(src))


def cpu_model():
    try:
        for ln in Path("/proc/cpuinfo").read_text().splitlines():
            if ln.startswith("model name"):
                return ln.split(":", 1)[1].strip()
    except Exception:
        pass
    return "unknown"


def run_part1(binp, args):
    env = dict(os.environ)
    env.pop("KERNA_SIMD", None)
    env.pop("KERNA_GDN_V126", None)
    env.pop("KERNA_GDN_V127", None)
    env["KERNA_THREADS"] = "1"
    r = subprocess.run([str(binp), str(args.pairs), str(args.target_us), "3"],
                       capture_output=True, text=True, env=env, cwd=str(ROOT))
    if r.returncode != 0:
        print(r.stderr[-3000:], file=sys.stderr)
        raise SystemExit("bench_v128_fused_pre failed")
    d = json.loads(r.stdout)
    arms = d["arms"]
    for a in arms:
        a["speedup"] = a["ratio_median"]
    # summaries
    def s(op, dh):
        v = [a["speedup"] for a in arms if a["op"] == op and a["dh"] == dh]
        return statistics.median(v) if v else None
    summary = {}
    for op in ("gdn2", "gdn1"):
        for dh in (16, 32, 48, 64):
            summary[f"{op}_dh{dh}"] = round(s(op, dh), 4)
    unchanged = sum(1 for a in arms if abs(a["speedup"] - 1.0) < 0.005)
    d["summary"] = {
        "speedup_median_by_arm": summary,
        "arms_faster": sum(1 for a in arms if a["speedup"] >= 1.01),
        "arms_unchanged": unchanged,
        "arms_slower": sum(1 for a in arms if a["speedup"] <= 0.99),
        "median_speedup_all_arms": round(statistics.median([a["speedup"] for a in arms]), 4),
        "worst_chk_diff": max(a["chk_diff"] for a in arms),
    }
    d["notes"] = [
        "same binary, interleaved in-process pairs: old = kerna_gdn_v127_force(1) (frozen v1.27.0 kernels), "
        "new = kerna_gdn_v127_force(0) (v1.28.0 fused precompute); order alternates per pair",
        "speedup = old_us / new_us of the same pair; reported value is the median of the pair ratios (>1 = v1.28.0 faster)",
        "us = per-call median of sub-samples (3 x target us window) after steady-state warmup; 1 thread; shared 4-vCPU host (loadavg in JSON)",
        "arms: op {gdn2,gdn1} x dh {16,32,48,64} x T {16,64,128,256}; H=4/2/2/1",
        "v1.28.0 adoption: gdn2 all dh (dh16 +2.9%, dh32 +0.2% neutral, dh48 +18%, dh64 +18.5%) and gdn1 dh16 (+3.5%); "
        "gdn1 dh32/48/64 keep the v1.27.0 kernel (the inlined v1.28 precompute measured 0.82-0.90x there -> rejected)",
    ]
    return d


def run_part2(binp, args):
    env = dict(os.environ)
    env["KERNA_THREADS"] = str(args.threads)
    env["KERNA_POOL_SPIN"] = str(args.pool_spin)
    env.pop("KERNA_SIMD", None)
    env.pop("KERNA_GDN_V127", None)
    r = subprocess.run([str(binp), str(args.wf_reps), str(args.threads)],
                       capture_output=True, text=True, env=env, cwd=str(ROOT))
    if r.returncode != 0:
        print(r.stderr[-3000:], file=sys.stderr)
        raise SystemExit("bench_v128_wavefit failed")
    d = json.loads(r.stdout)
    for b in d["batches"]:
        u0, u1, w = b["arms"]
        w["speedup_vs_uniform_default"] = round(u0["par_us"] / w["par_us"], 4)
        w["speedup_vs_uniform_best"] = round(u1["par_us"] / w["par_us"], 4)
        b["speedup_wavefit_vs_uniform_default"] = w["speedup_vs_uniform_default"]
        b["speedup_wavefit_vs_uniform_best"] = w["speedup_vs_uniform_best"]
    d["notes"] = [
        "runtime/kerna_wavefit.h: WaveFit-style scheduler (uniform / proportional candidates, wave budgets "
        "{1,2,3,4,6,8,12,16,24,32}, T_hat = T_run + T_red, fewest-CTAs-within-1.5% rule) + split-KV pc4 "
        "(INT4 per-channel affine, page = 128 tokens) decode attention on the Kerna pool",
        "arms per batch: uniform_default = every sequence 1 split (FOSCAR-style default when B*H > W), "
        "uniform_best = kerna_wavefit_plan policy 0 (best uniform split count by the fitted cost model), "
        "wavefit = kerna_wavefit_plan policy 2 (auto: uniform + proportional candidates)",
        "par_us = median over reps of max_slot(slot busy us measured inside each worker); wall us = median / min "
        "of the full call (includes pool wake-up, noisy on this shared host)",
        "cost model coefficients are fitted on this host by the harness before timing (single-thread 2-point fit of "
        "t_fix / t_page and a 4-split merge fit of t_red)",
        "rel_l2 = worst per-sequence relative L2 error of the batch output against an f64 attention computed from "
        "the dequantized pc4 cache",
        "balance_planned = mean/max planned slot pages; balance_measured = mean/max measured slot busy us",
        "W = threads = 4 slots; H = KV heads CTAs per split; capacity = floor(W/H) splits per wave",
    ]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--pairs", type=int, default=15)
    ap.add_argument("--target-us", type=float, default=200.0)
    ap.add_argument("--wf-reps", type=int, default=21)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--pool-spin", type=int, default=100000)
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "v1280_release_results.json"))
    args = ap.parse_args()
    cc = find_compiler(args.cc)
    if not cc:
        raise SystemExit("no C compiler found")
    import tempfile
    with tempfile.TemporaryDirectory(prefix="kerna-v128-bench-") as td:
        b1 = Path(td) / "bench_v128_fused_pre"
        b2 = Path(td) / "bench_v128_wavefit"
        build(cc, ROOT / "harness" / "bench_v128_fused_pre.c", b1)
        build(cc, ROOT / "harness" / "bench_v128_wavefit.c", b2)
        p1 = run_part1(b1, args)
        p2 = run_part2(b2, args)
    out = {
        "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "kerna_version": kerna_version,
        "cpu": cpu_model(),
        "method": "paired interleaved in-process, same binary",
        "part1_fused_precompute": p1,
        "part2_wavefit_scheduler": p2,
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n== Part 1: v1.28 fused precompute vs frozen v1.27 (paired median, 1T) ==")
    print(f"{'arm':<14}{'old_us':>9}{'new_us':>9}{'speedup':>9}  [min..max] chk")
    for a in p1["arms"]:
        print(f"{a['op']+'_dh'+str(a['dh'])+'_T'+str(a['T']):<14}{a['old_us']:>9.2f}{a['new_us']:>9.2f}"
              f"{a['speedup']:>9.3f}  [{a['ratio_min']:.2f}..{a['ratio_max']:.2f}] {a['chk_diff']:.2g}")
    print("summary:", json.dumps(p1["summary"]))
    print("\n== Part 2: WaveFit mixed-length pc4 KV decode (4 threads) ==")
    for b in p2["batches"]:
        print(f"\n{b['name']} B={b['B']} HQ={b['HQ']} HKV={b['HKV']} DH={b['DH']} calib={b['calib']}")
        for a in b["arms"]:
            print(f"  {a['arm']:<16} par_us={a['par_us']:7.1f} wall_min={a['us_min']:8.1f} rel_l2={a['rel_l2']:.2e} "
                  f"pol={a['policy']} K={a['K']} Pmax={a['Pmax']} nsplit={a['nsplit']} ncta={a['ncta']} "
                  f"t_hat={a['t_hat']:.1f} pages_max={a['pages_max']:.0f} bal={a['balance_planned']:.2f}/{a['balance_measured']:.2f}")
        print(f"  speedup(par): wavefit vs uniform_default={b['speedup_wavefit_vs_uniform_default']:.3f}x "
              f"vs uniform_best={b['speedup_wavefit_vs_uniform_best']:.3f}x")
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
