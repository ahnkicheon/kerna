#!/usr/bin/env python3
"""v1.25.0 release benchmark runner: TreeWY dh-dependent topology cutoff +
star rule + masked-tail AVX-512 f32 kernel, before (v1.24.0 runtime) vs after
(v1.25.0 runtime).

The same harness/bench_v125_treewy_cutoff.c is compiled twice:
  base  against the v1.24.0 runtime exported from the git tag (or --baseline-root)
  new   against the current runtime/ (v1.25.0)
and the two binaries are run in alternating order for R paired rounds.  Per
arm (35 arms: 12 shapes x dh - star32/binary_d3/forest15/binary_d5/quad_d3/
ladder48/chain32/chain37/chain40/chain48/chain64/chain96 at the dh where the
v1.25.0 cutoff/star rule/odd-dh AVX kernel changes the decision or cost) the
paired ratio is median_r(new_r / base_r); medians of each side are also
reported.  Paired trials, 1 thread, loadavg recorded per round.

Usage:
  python3 harness/bench_v125_treewy_cutoff.py [--cc /path/to/zig|gcc]
      [--rounds 5] [--trials 11] [--target-us 8000] [--baseline-ref v1.24.0]
      [--baseline-root DIR] [--out benchmarks/v1250_release_results.json]
"""
import argparse
import datetime
import json
import os
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "compiler"))
try:
    from compiler import __version__ as kerna_version  # type: ignore
except Exception:
    kerna_version = "1.25.0"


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


def export_baseline(ref, dest):
    """Export runtime/ from a git ref into dest/runtime (git archive)."""
    dest.mkdir(parents=True, exist_ok=True)
    tar = subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar", ref, "runtime"],
                         capture_output=True)
    if tar.returncode != 0:
        raise SystemExit(f"git archive {ref} failed: {tar.stderr.decode()[-500:]}")
    tf = dest / "baseline.tar"
    tf.write_bytes(tar.stdout)
    with tarfile.open(tf) as t:
        t.extractall(dest)
    return dest / "runtime"


def build(cc, include_dir, src, out):
    base = [cc, "cc"] if Path(cc).name.lower().startswith("zig") else [cc]
    cmd = base + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                  "-pthread", "-w", "-I", str(include_dir), str(src), "-o", str(out), "-lm"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
    if r.returncode != 0:
        print(r.stderr[-3000:], file=sys.stderr)
        raise SystemExit("bench build failed")


def run_one(binp, trials, target_us):
    env = dict(os.environ)
    env.pop("KERNA_TREEWY", None)
    env.pop("KERNA_SIMD", None)
    env["KERNA_THREADS"] = "1"
    r = subprocess.run([str(binp), str(trials), str(target_us)], capture_output=True, text=True,
                       env=env, cwd=str(ROOT))
    if r.returncode != 0:
        print(r.stderr[-3000:], file=sys.stderr)
        raise SystemExit("bench run failed")
    return json.loads(r.stdout)


def med(xs):
    return statistics.median(xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", default=None)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--trials", type=int, default=11)
    ap.add_argument("--target-us", type=float, default=8000.0)
    ap.add_argument("--baseline-ref", default="v1.24.0")
    ap.add_argument("--baseline-root", default=None,
                    help="directory that contains runtime/kerna.h of the baseline (instead of git archive)")
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "v1250_release_results.json"))
    ap.add_argument("--raw-dir", default=None,
                    help="optional directory: keep each round's raw JSON there and resume from existing files")
    args = ap.parse_args()

    cc = find_compiler(args.cc)
    if cc is None:
        raise SystemExit("no C compiler found (pass --cc or set KERNAC_CC)")
    src = ROOT / "harness" / "bench_v125_treewy_cutoff.c"

    with tempfile.TemporaryDirectory(prefix="kerna-bench-v125-") as tds:
        td = Path(tds)
        if args.baseline_root:
            base_inc = Path(args.baseline_root) / "runtime"
            if not (base_inc / "kerna.h").exists():
                base_inc = Path(args.baseline_root)
        else:
            base_inc = export_baseline(args.baseline_ref, td / "baseline")
        if not (base_inc / "kerna.h").exists():
            raise SystemExit(f"baseline runtime not found at {base_inc}")
        build_dir = ROOT / ".bench_v125_tmp"
        build_dir.mkdir(exist_ok=True)
        base_bin = build_dir / "bench_v125_base"
        new_bin = build_dir / "bench_v125_new"
        build(cc, base_inc, src, base_bin)
        build(cc, ROOT / "runtime", src, new_bin)

        base_runs, new_runs = [], []
        raw_dir = Path(args.raw_dir) if args.raw_dir else None
        if raw_dir:
            raw_dir.mkdir(parents=True, exist_ok=True)
        for rd in range(args.rounds):
            sides = [("base", base_bin, base_runs), ("new", new_bin, new_runs)]
            if rd % 2 == 1:
                sides = [(nm, bp, lst) for nm, bp, lst in reversed(sides)]
            for nm, bp, lst in sides:
                rawp = (raw_dir / f"{nm}_{rd}.json") if raw_dir else None
                if rawp is not None and rawp.exists():
                    lst.append(json.loads(rawp.read_text()))
                    print(f"round {rd + 1}/{args.rounds}: {nm} loaded from {rawp.name}", flush=True)
                else:
                    d = run_one(bp, args.trials, args.target_us)
                    if rawp is not None:
                        rawp.write_text(json.dumps(d))
                    lst.append(d)
                    print(f"round {rd + 1}/{args.rounds}: {nm} loadavg {d['hardware']['loadavg_1m_start']:.2f}", flush=True)
        try:
            base_bin.unlink()
            new_bin.unlink()
            build_dir.rmdir()
        except OSError:
            pass

    def key(r):
        return (r["shape"], r["dh"], r["arm"])

    B = [{key(r): r for r in d["latency"]} for d in base_runs]
    Nn = [{key(r): r for r in d["latency"]} for d in new_runs]
    keys = [key(r) for r in new_runs[0]["latency"]]

    def series(runs, k, field):
        return [rr[k][field] for rr in runs if field in rr[k]]

    arms = []
    for k in keys:
        b0, n0 = B[0][k], Nn[0][k]
        arm = {
            "shape": k[0], "N": n0["N"], "H": n0["H"], "dh": k[1], "group": k[2],
            "base_path": b0["dispatcher_path"],
            "new_path": n0["dispatcher_path"],
            "path_changed": b0["dispatcher_path"] != n0["dispatcher_path"],
            "base_auto_us": med(series(B, k, "dispatcher_auto_us_median")),
            "new_auto_us": med(series(Nn, k, "dispatcher_auto_us_median")),
            "base_treewy_us": med(series(B, k, "treewy_verify_us_median")),
            "new_treewy_us": med(series(Nn, k, "treewy_verify_us_median")),
            "base_snapshot_us": med(series(B, k, "snapshot_verify_us_median")),
            "new_snapshot_us": med(series(Nn, k, "snapshot_verify_us_median")),
            "base_commit_us": med(series(B, k, "commit_us_median")),
            "new_commit_us": med(series(Nn, k, "commit_us_median")),
            "treewy_vs_snapshot_rel_l2": max(series(Nn, k, "treewy_vs_snapshot_rel_l2")),
        }
        if "treewy_scalar_us_median" in n0:
            arm["new_treewy_scalar_us"] = med(series(Nn, k, "treewy_scalar_us_median"))
            arm["new_commit_scalar_us"] = med(series(Nn, k, "commit_scalar_us_median"))
            arm["avx_vs_scalar_rel_l2"] = max(series(Nn, k, "avx_vs_scalar_rel_l2"))
            arm["commit_avx_vs_scalar_rel_l2"] = max(series(Nn, k, "commit_avx_vs_scalar_rel_l2"))
            arm["mean_depth"] = n0["mean_depth"]
            arm["max_depth"] = n0["max_depth"]
        # paired per-round ratios (new / base)
        arm["paired_auto_ratios"] = [round(n[k]["dispatcher_auto_us_median"] / b[k]["dispatcher_auto_us_median"], 4)
                                     for b, n in zip(B, Nn)]
        arm["paired_treewy_ratios"] = [round(n[k]["treewy_verify_us_median"] / b[k]["treewy_verify_us_median"], 4)
                                       for b, n in zip(B, Nn)]
        arm["paired_commit_ratios"] = [round(n[k]["commit_us_median"] / b[k]["commit_us_median"], 4)
                                       for b, n in zip(B, Nn)]
        arm["paired_auto_ratio_median"] = med(arm["paired_auto_ratios"])
        arm["paired_treewy_ratio_median"] = med(arm["paired_treewy_ratios"])
        arm["paired_commit_ratio_median"] = med(arm["paired_commit_ratios"])
        arm["speedup_auto"] = arm["base_auto_us"] / arm["new_auto_us"]
        if "new_treewy_scalar_us" in arm:
            arm["paired_avx_speedup"] = med([n[k]["treewy_scalar_us_median"] / n[k]["treewy_verify_us_median"]
                                             for n in Nn])
        # regret: dispatcher auto vs the faster of the two direct kernels on this runtime
        arm["new_regret"] = arm["new_auto_us"] / min(arm["new_treewy_us"], arm["new_snapshot_us"])
        arm["base_regret"] = arm["base_auto_us"] / min(arm["base_treewy_us"], arm["base_snapshot_us"])
        arms.append(arm)

    max_rel_base = max(max(r["treewy_vs_snapshot_rel_l2"] for r in d["latency"]) for d in base_runs)
    max_rel_new = max(max(r["treewy_vs_snapshot_rel_l2"] for r in d["latency"]) for d in new_runs)
    max_avx_sc = max(max(r.get("avx_vs_scalar_rel_l2", 0.0) for r in d["latency"]) for d in new_runs)
    max_cm_sc = max(max(r.get("commit_avx_vs_scalar_rel_l2", 0.0) for r in d["latency"]) for d in new_runs)

    summary = {
        "arms": len(arms),
        "path_changed_arms": sum(1 for a in arms if a["path_changed"]),
        "base_auto_median_ratio_vs_new": med([a["paired_auto_ratio_median"] for a in arms]),
        "worst_new_regret": max(a["new_regret"] for a in arms),
        "worst_base_regret": max(a["base_regret"] for a in arms),
        "max_speedup_auto": max(a["speedup_auto"] for a in arms),
        "min_speedup_auto": min(a["speedup_auto"] for a in arms),
        "treewy_kernel_paired_ratio_median": med([a["paired_treewy_ratio_median"] for a in arms]),
        "commit_paired_ratio_median": med([a["paired_commit_ratio_median"] for a in arms]),
        "avx_speedup_vs_scalar_median": med([a["paired_avx_speedup"] for a in arms
                                             if "paired_avx_speedup" in a]),
        "flips_to_treewy": sum(1 for a in arms if a["path_changed"] and a["new_path"] == "treewy"),
        "flips_to_snapshot": sum(1 for a in arms if a["path_changed"] and a["new_path"] == "snapshot"),
        "unchanged_arms": sum(1 for a in arms if not a["path_changed"]),
        "max_new_regret_arm": max(arms, key=lambda a: a["new_regret"])["shape"] + " dh=" + str(max(arms, key=lambda a: a["new_regret"])["dh"]),
        "max_base_regret_arm": max(arms, key=lambda a: a["base_regret"])["shape"] + " dh=" + str(max(arms, key=lambda a: a["base_regret"])["dh"]),
    }

    data = {
        "kerna_version": kerna_version,
        "baseline_ref": args.baseline_ref,
        "baseline_runtime": base_runs[0].get("runtime", "v1.24.0"),
        "new_runtime": new_runs[0].get("runtime", "v1.25.0"),
        "rounds": args.rounds,
        "trials": args.trials,
        "target_trial_us": args.target_us,
        "threads_note": "1 thread (KERNA_THREADS=1); TreeWY/gdn_verify_tree are single-thread C11 kernels",
        "hardware": new_runs[0]["hardware"],
        "loadavg_rounds": {
            "base": [d["hardware"]["loadavg_1m_start"] for d in base_runs],
            "new": [d["hardware"]["loadavg_1m_start"] for d in new_runs],
            "base_end": [d["loadavg_1m_end"] for d in base_runs],
            "new_end": [d["loadavg_1m_end"] for d in new_runs],
        },
        "dispatch_rule_new": new_runs[0].get("dispatch_rule", ""),
        "dispatch_rule_base": base_runs[0].get("dispatch_rule", ""),
        "paired_note": "paired_* = median over rounds of new_round/base_round (alternating AB/BA rounds on the same binary pair); *_us = median over rounds; new_regret = auto / min(treewy, snapshot) on the new runtime",
        "max_rel_l2_treewy_vs_snapshot": {"base": max_rel_base, "new": max_rel_new},
        "max_avx_vs_scalar_rel_l2": max_avx_sc,
        "max_commit_avx_vs_scalar_rel_l2": max_cm_sc,
        "summary": summary,
        "arms": arms,
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "harness/bench_v125_treewy_cutoff.py",
        "raw_file": "harness/bench_v125_treewy_cutoff.c",
    }
    out = Path(args.out)
    out.write_text(json.dumps(data, indent=2) + "\n")

    print(f"\n{'shape':<10} {'dh':>3} | {'base path':>8} {'new path':>8} | {'base auto':>9} {'new auto':>9} "
          f"{'speedup':>7} | {'paired':>6} | {'tw new':>7} {'tw scalar':>9} {'avx x':>5} | "
          f"{'new regret':>9}")
    for a in arms:
        print(f"{a['shape']:<10} {a['dh']:>3} | {a['base_path']:>8} {a['new_path']:>8} | "
              f"{a['base_auto_us']:>9.2f} {a['new_auto_us']:>9.2f} {a['speedup_auto']:>6.2f}x | "
              f"{a['paired_auto_ratio_median']:>6.3f} | {a['new_treewy_us']:>7.2f} "
              f"{a.get('new_treewy_scalar_us', 0.0):>9.2f} {a.get('paired_avx_speedup', 0.0):>5.2f} | "
              f"{a['new_regret']:>9.3f}")
    print("\nsummary:", json.dumps(summary, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
