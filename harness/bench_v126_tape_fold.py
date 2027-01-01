#!/usr/bin/env python3
"""v1.26.0 release benchmark runner: Tape-and-Fold GDN speculative verification
rollback vs the snapshot-per-candidate baseline (same binary, same step kernel).

The single harness/bench_v126_tape_fold.c binary uses the current runtime
(runtime/kerna_tape_fold.h) for BOTH approaches, so the comparison is same-
binary and paired: each round measures every arm back-to-back with the
snapshot side first (order_flip=0) or the tape side first (order_flip=1), and
the rounds alternate the order.  Per arm:
    snap_cycle  = kerna_tf_snapshot_verify + kerna_tf_snapshot_commit
    tape_cycle  = kerna_tape_fold_verify + kerna_tape_fold_commit (fold(a);
                  accepted == k copies the verifier working state)
    tape_cycle_purefold = verify + fold(a) always (no a==k copy shortcut)
Arms: H=4, dh {16,32,64} x k {4,8,16} x acceptance a {0, k/2, k} = 27 arms.

Usage:
  python3 harness/bench_v126_tape_fold.py [--cc /path/to/zig|gcc]
      [--rounds 5] [--trials 7] [--target-us 2000]
      [--out benchmarks/v1260_release_results.json] [--raw-dir DIR]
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
sys.path.insert(0, str(ROOT / "compiler"))
try:
    from compiler import __version__ as kerna_version  # type: ignore
except Exception:
    kerna_version = "1.26.0"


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
        raise SystemExit("bench build failed")


def run_one(binp, trials, target_us, order_flip):
    env = dict(os.environ)
    env.pop("KERNA_SIMD", None)
    env["KERNA_THREADS"] = "1"
    r = subprocess.run([str(binp), str(trials), str(target_us), str(order_flip)],
                       capture_output=True, text=True, env=env, cwd=str(ROOT))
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
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--target-us", type=float, default=2000.0)
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "v1260_release_results.json"))
    ap.add_argument("--raw-dir", default=None,
                    help="optional directory: keep each round's raw JSON there and resume from existing files")
    args = ap.parse_args()

    cc = find_compiler(args.cc)
    if cc is None:
        raise SystemExit("no C compiler found (pass --cc or set KERNAC_CC)")
    src = ROOT / "harness" / "bench_v126_tape_fold.c"

    build_dir = ROOT / ".bench_v126_tmp"
    build_dir.mkdir(exist_ok=True)
    binp = build_dir / "bench_v126"
    build(cc, src, binp)

    runs = []
    raw_dir = Path(args.raw_dir) if args.raw_dir else None
    if raw_dir:
        raw_dir.mkdir(parents=True, exist_ok=True)
    for rd in range(args.rounds):
        flip = rd % 2
        rawp = (raw_dir / f"round_{rd}.json") if raw_dir else None
        if rawp is not None and rawp.exists():
            d = json.loads(rawp.read_text())
            print(f"round {rd + 1}/{args.rounds}: loaded from {rawp.name}", flush=True)
        else:
            d = run_one(binp, args.trials, args.target_us, flip)
            if rawp is not None:
                rawp.write_text(json.dumps(d))
            print(f"round {rd + 1}/{args.rounds}: order_flip={flip} loadavg "
                  f"{d['hardware']['loadavg_1m_start']:.2f}", flush=True)
        runs.append(d)
    try:
        binp.unlink()
        build_dir.rmdir()
    except OSError:
        pass

    def key(a):
        return (a["dh"], a["k"], a["accepted"])

    R = [{key(a): a for a in d["arms"]} for d in runs]
    keys = [key(a) for a in runs[0]["arms"]]

    arms = []
    for k in keys:
        a0 = R[0][k]
        arm = {
            "dh": k[0], "k": k[1], "N": a0["N"], "H": a0["H"], "accepted": k[2],
            "rows_committed": a0["rows_committed"], "group": a0["group"],
            "snap_verify_us": med([r[k]["snap_verify_us"] for r in R]),
            "snap_commit_us": med([r[k]["snap_commit_us"] for r in R]),
            "snap_cycle_us": med([r[k]["snap_cycle_us"] for r in R]),
            "tape_verify_us": med([r[k]["tape_verify_us"] for r in R]),
            "tape_fold_only_us": med([r[k]["tape_fold_only_us"] for r in R]),
            "tape_cycle_us": med([r[k]["tape_cycle_us"] for r in R]),
            "tape_cycle_purefold_us": med([r[k]["tape_cycle_purefold_us"] for r in R]),
            "mem_state_B": a0["mem_state_B"],
            "mem_tape_row_B": a0["mem_tape_row_B"],
            "mem_tape_B": a0["mem_tape_B"],
            "mem_working_state_B": a0["mem_working_state_B"],
            "mem_tape_fold_total_B": a0["mem_tape_fold_total_B"],
            "mem_snapshot_baseline_B": a0["mem_snapshot_baseline_B"],
            "ratio_per_row": a0["ratio_per_row"],
            "ratio_total": a0["ratio_total"],
            "output_mismatch_bytes": max(r[k]["output_mismatch_bytes"] for r in R),
            "state_mismatch_bytes": max(r[k]["state_mismatch_bytes"] for r in R),
            "all_finite": all(r[k]["finite"] for r in R),
            "loadavg_1m_rounds": [r[k]["loadavg_1m"] for r in R],
        }
        arm["paired_cycle_ratios"] = [round(r[k]["tape_cycle_us"] / r[k]["snap_cycle_us"], 4) for r in R]
        arm["paired_purefold_ratios"] = [round(r[k]["tape_cycle_purefold_us"] / r[k]["snap_cycle_us"], 4) for r in R]
        arm["paired_verify_ratios"] = [round(r[k]["tape_verify_us"] / r[k]["snap_verify_us"], 4) for r in R]
        arm["paired_cycle_ratio_median"] = med(arm["paired_cycle_ratios"])
        arm["paired_purefold_ratio_median"] = med(arm["paired_purefold_ratios"])
        arm["paired_verify_ratio_median"] = med(arm["paired_verify_ratios"])
        arm["speedup_cycle"] = arm["snap_cycle_us"] / arm["tape_cycle_us"]
        arm["speedup_verify"] = arm["snap_verify_us"] / arm["tape_verify_us"]
        arms.append(arm)

    def by_class(cls):
        xs = [a["paired_cycle_ratio_median"] for a in arms if a["group"] == cls]
        ys = [a["paired_purefold_ratio_median"] for a in arms if a["group"] == cls]
        zs = [a["paired_verify_ratio_median"] for a in arms if a["group"] == cls]
        return {
            "arms": len(xs),
            "cycle_ratio_min": min(xs), "cycle_ratio_median": med(xs), "cycle_ratio_max": max(xs),
            "purefold_ratio_min": min(ys), "purefold_ratio_median": med(ys), "purefold_ratio_max": max(ys),
            "verify_ratio_min": min(zs), "verify_ratio_median": med(zs), "verify_ratio_max": max(zs),
        }

    summary = {
        "arms": len(arms),
        "tape_faster_cycle_arms": sum(1 for a in arms if a["paired_cycle_ratio_median"] < 1.0),
        "tape_slower_cycle_arms": sum(1 for a in arms if a["paired_cycle_ratio_median"] > 1.0),
        "by_acceptance": {g: by_class(g) for g in ("a=0", "a=k/2", "a=k")},
        "worst_cycle_ratio": max(a["paired_cycle_ratio_median"] for a in arms),
        "best_cycle_ratio": min(a["paired_cycle_ratio_median"] for a in arms),
        "worst_purefold_ratio": max(a["paired_purefold_ratio_median"] for a in arms),
        "verify_ratio_median_all": med([a["paired_verify_ratio_median"] for a in arms]),
        "memory_ratio_per_row": {"dh=16": 4096.0 / 528.0, "dh=32": 16384.0 / 1040.0,
                                 "dh=64": 65536.0 / 2064.0},
        "memory_ratio_total_min": min(a["ratio_total"] for a in arms),
        "memory_ratio_total_max": max(a["ratio_total"] for a in arms),
        "max_output_mismatch_bytes": max(a["output_mismatch_bytes"] for a in arms),
        "max_state_mismatch_bytes": max(a["state_mismatch_bytes"] for a in arms),
        "all_finite": all(a["all_finite"] for a in arms),
        "loadavg_1m_min": min(d["hardware"]["loadavg_1m_start"] for d in runs),
        "loadavg_1m_max": max(d["hardware"]["loadavg_1m_start"] for d in runs),
    }

    data = {
        "kerna_version": kerna_version,
        "rounds": args.rounds,
        "trials": args.trials,
        "target_trial_us": args.target_us,
        "threads_note": "1 thread (KERNA_THREADS=1); tape-and-fold and the snapshot baseline are single-thread C11 kernels",
        "hardware": runs[0]["hardware"],
        "loadavg_rounds_start": [d["hardware"]["loadavg_1m_start"] for d in runs],
        "loadavg_rounds_end": [d["loadavg_1m_end"] for d in runs],
        "order_flip_rounds": [d["order_flip"] for d in runs],
        "paired_note": "paired_* = median over rounds of tape_round / snap_round (same round, same binary, "
                       "order_flip alternates snapshot-first / tape-first rounds); *_us = median over rounds; "
                       "ratio < 1 means tape-and-fold is faster",
        "baseline_note": "snapshot-per-candidate = one full [H, dh*dh] state copy per candidate row in the "
                         "verification chain (cand_states[0..N]) + one commit copy (the cheapest snapshot form). "
                         "tape-and-fold = one working-state copy + delta tape (alpha, beta*khat, err per row) + fold(a) "
                         "of the anchor + a accepted rows; accepted == k copies the working state (bit-identical to fold(k)).",
        "summary": summary,
        "arms": arms,
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "harness/bench_v126_tape_fold.py",
        "raw_file": "harness/bench_v126_tape_fold.c",
    }
    out = Path(args.out)
    out.write_text(json.dumps(data, indent=2) + "\n")

    print(f"\n{'dh':>3} {'k':>3} {'a':>3} | {'snap cyc':>9} {'tape cyc':>9} {'ratio':>6} {'pure-fold':>9} {'ratio':>6} | "
          f"{'snap ver':>9} {'tape ver':>9} {'ratio':>6} | {'mem tot x':>9}")
    for a in arms:
        print(f"{a['dh']:>3} {a['k']:>3} {a['accepted']:>3} | {a['snap_cycle_us']:>9.2f} {a['tape_cycle_us']:>9.2f} "
              f"{a['paired_cycle_ratio_median']:>6.3f} {a['tape_cycle_purefold_us']:>9.2f} "
              f"{a['paired_purefold_ratio_median']:>6.3f} | {a['snap_verify_us']:>9.2f} {a['tape_verify_us']:>9.2f} "
              f"{a['paired_verify_ratio_median']:>6.3f} | {a['ratio_total']:>9.2f}")
    print("\nsummary:", json.dumps(summary, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
