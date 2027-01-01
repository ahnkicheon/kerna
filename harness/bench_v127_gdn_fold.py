#!/usr/bin/env python3
"""Kerna v1.27.0 release benchmark driver: decay-folded 2-pass GDN scan kernels
(v1.27.0 default) vs the frozen v1.26.0 kernels (KERNA_GDN_V126=1) of the SAME
binary, for both gdn2_scan and gdn_scan.

The single harness/bench_v127_gdn_fold.c binary is run once per (simd, mode)
per round; the mode order alternates every round (new-first / legacy-first) so
host drift on the shared 4-vCPU box hits both sides equally.  Per arm and round:

    speedup_r = legacy_us_r / new_us_r          (> 1 = v1.27.0 faster)

and the arm's reported speedup is the MEDIAN of the per-round ratios (paired
median).  Absolute us medians are reported too; /proc/loadavg 1m is captured
at the start/end of every run.

Arms: op {gdn2, gdn1} x dh {16,32,48,64} x T {16,64,128,256} = 32 arms
(dh=16 H=4 D=64; dh=32 H=2 D=64; dh=48 H=2 D=96; dh=64 H=1 D=64), 1 thread.
Two suites: AVX-512 default and KERNA_SIMD=scalar (both ops have a scalar path).

Usage:
  python3 harness/bench_v127_gdn_fold.py [--cc /path/to/zig|gcc]
      [--rounds 7] [--trials 7] [--target-us 300]
      [--out benchmarks/v1270_release_results.json] [--raw-dir DIR]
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
    kerna_version = "1.27.0"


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


def run_one(binp, trials, target_us, order_flip, legacy, scalar):
    env = dict(os.environ)
    env.pop("KERNA_SIMD", None)
    env.pop("KERNA_GDN_V126", None)
    env["KERNA_THREADS"] = "1"
    if legacy:
        env["KERNA_GDN_V126"] = "1"
    if scalar:
        env["KERNA_SIMD"] = "scalar"
    r = subprocess.run([str(binp), str(trials), str(target_us), str(order_flip)],
                       capture_output=True, text=True, env=env, cwd=str(ROOT))
    if r.returncode != 0:
        print(r.stderr[-3000:], file=sys.stderr)
        raise SystemExit("bench run failed")
    return json.loads(r.stdout)


def run_suite(binp, args, raw_dir, suite, scalar):
    rounds = []
    for rd in range(args.rounds):
        flip = rd % 2
        stored = {}
        modes = ("new", "legacy") if flip == 0 else ("legacy", "new")
        for mode in modes:
            pfile = f"{suite}_round_{rd}_{mode}.json"
            rawp = (raw_dir / pfile) if raw_dir else None
            if rawp is not None and rawp.exists():
                stored[mode] = json.loads(rawp.read_text())
                continue
            stored[mode] = run_one(binp, args.trials, args.target_us, flip,
                                   legacy=(mode == "legacy"), scalar=scalar)
            if rawp is not None:
                rawp.write_text(json.dumps(stored[mode]))
        print(f"[{suite}] round {rd + 1}/{args.rounds}: order={','.join(modes)} "
              f"loadavg new {stored['new']['loadavg_start']:.2f} legacy {stored['legacy']['loadavg_start']:.2f}",
              flush=True)
        rounds.append(stored)

    def key(a):
        return (a["op"], a["dh"], a["T"])

    N = [{key(a): a for a in rd["new"]["arms"]} for rd in rounds]
    L = [{key(a): a for a in rd["legacy"]["arms"]} for rd in rounds]
    Hmap = {key(a): a["H"] for a in rounds[0]["new"]["arms"]}
    keys = [key(a) for a in rounds[0]["new"]["arms"]]

    arms = []
    for k in keys:
        nu = [n[k]["us"] for n in N]
        lu = [l[k]["us"] for l in L]
        ratios = [l[k]["us"] / n[k]["us"] for n, l in zip(N, L)]
        nchk = statistics.median([n[k]["chk"] for n in N])
        lchk = statistics.median([l[k]["chk"] for l in L])
        sp = statistics.median(ratios)
        arms.append({
            "op": k[0], "dh": k[1], "T": k[2], "H": Hmap[k],
            "new_us_median": statistics.median(nu),
            "new_us_min": min(nu),
            "legacy_us_median": statistics.median(lu),
            "legacy_us_min": min(lu),
            "speedup_new_vs_legacy_paired_median": sp,
            "speedup_ratios": ratios,
            "speedup_min": min(ratios),
            "speedup_max": max(ratios),
            "chk_new": nchk, "chk_legacy": lchk,
            "chk_rel_diff": abs(nchk - lchk) / max(1.0, abs(lchk)),
            "verdict": "faster" if sp >= 1.03 else ("slower" if sp <= 0.97 else "unchanged"),
        })

    groups = {}
    for op in ("gdn2", "gdn1"):
        for dh in (16, 32, 48, 64):
            sel = [a for a in arms if a["op"] == op and a["dh"] == dh]
            sp = [a["speedup_new_vs_legacy_paired_median"] for a in sel]
            groups[f"{op}_dh{dh}"] = {
                "speedup_min": min(sp), "speedup_median": statistics.median(sp), "speedup_max": max(sp),
                "arms": len(sel),
            }
    verdicts = {"faster": sum(1 for a in arms if a["verdict"] == "faster"),
                "unchanged": sum(1 for a in arms if a["verdict"] == "unchanged"),
                "slower": sum(1 for a in arms if a["verdict"] == "slower")}
    all_sp = [a["speedup_new_vs_legacy_paired_median"] for a in arms]
    loadavgs = [x for rd in rounds for m in ("new", "legacy")
                for x in (rd[m]["loadavg_start"], rd[m]["loadavg_end"]) if x and x > 0]
    return {
        "rounds": args.rounds, "trials": args.trials, "target_us": args.target_us,
        "threads": 1,
        "hardware": {"cpu_model": rounds[0]["new"]["cpu"], "logical_cpus": os.cpu_count(),
                     "loadavg_1m_min": min(loadavgs) if loadavgs else -1,
                     "loadavg_1m_max": max(loadavgs) if loadavgs else -1},
        "verdicts": verdicts,
        "summary": {"speedup_min": min(all_sp), "speedup_median": statistics.median(all_sp),
                    "speedup_max": max(all_sp),
                    "worst_chk_rel_diff": max(a["chk_rel_diff"] for a in arms),
                    "groups": groups},
        "arms": arms,
        "raw_rounds": rounds if raw_dir else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", default=None)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--target-us", type=float, default=300.0)
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "v1270_release_results.json"))
    ap.add_argument("--raw-dir", default=None,
                    help="optional directory: keep each round's raw JSON and resume from existing files")
    args = ap.parse_args()

    cc = find_compiler(args.cc)
    if cc is None:
        raise SystemExit("no C compiler found (pass --cc or set KERNAC_CC)")
    src = ROOT / "harness" / "bench_v127_gdn_fold.c"

    build_dir = ROOT / ".bench_v127_tmp"
    build_dir.mkdir(exist_ok=True)
    binp = build_dir / "bench_v127"
    build(cc, src, binp)
    raw_dir = Path(args.raw_dir) if args.raw_dir else None
    if raw_dir:
        raw_dir.mkdir(parents=True, exist_ok=True)

    avx = run_suite(binp, args, raw_dir, "avx", scalar=False)
    scalar_res = run_suite(binp, args, raw_dir, "scalar", scalar=True)
    try:
        binp.unlink()
        build_dir.rmdir()
    except OSError:
        pass

    out = {
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kerna_version": kerna_version,
        "source": "harness/bench_v127_gdn_fold.py",
        "raw_program": "harness/bench_v127_gdn_fold.c",
        "modes": {
            "new": "v1.27.0 default: decay-folded 2-pass kernels (gdn2_scan + gdn_scan)",
            "legacy": "v1.26.0 kernels: KERNA_GDN_V126=1 (frozen v1.16 gdn2 tiled + v0.5 gdn_scan)",
        },
        "notes": [
            "same binary, one process per mode per round; the mode order alternates each round",
            "speedup = legacy_us / new_us paired per round; reported value is the median of the round ratios (>1 = v1.27.0 faster)",
            f"us values are the per-call median of the in-process timeit samples (trials={args.trials}, {args.target_us:g} us/sample, steady-state warmup)",
            "arms: op {gdn2,gdn1} x dh {16,32,48,64} x T {16,64,128,256}; H=4/2/2/1; 1 thread (shared 4-vCPU EPYC 9R45)",
            "gdn2 = kerna_gdn2_scan channel-wise gates; gdn1 = kerna_gdn_scan scalar gates",
            "chk = sum of 3 output elements (index 0, T*D/2, T*D-1) per arm: cross-mode parity check",
            "verdict: faster >= 1.03x, slower <= 0.97x, else unchanged (shared-host run noise ~2-4%, loadavg recorded per round)",
            "suites: avx = default AVX-512 paths; scalar = KERNA_SIMD=scalar fallback paths",
            "scalar suite, gdn2 arms: BOTH modes call the identical v1.16 scalar tiled kernel (the v1.27 folded scalar gdn2 specialisation measured 0.88-0.96x in development and was rejected) -> those 16 arms are a noise control (expect ~1.0); scalar gdn1 arms use the new folded scalar kernel",
        ],
        "avx": avx,
        "scalar": scalar_res,
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")

    for sname, res in (("AVX-512", avx), ("SCALAR", scalar_res)):
        print(f"\n=== {sname} ===")
        print(f"{'op':<5}{'dh':>3}{'T':>5} | {'new us':>9} {'legacy us':>10} | {'speedup':>8}  {'[min..max]':<16} verdict")
        for a in res["arms"]:
            print(f"{a['op']:<5}{a['dh']:>3}{a['T']:>5} | {a['new_us_median']:>9.2f} {a['legacy_us_median']:>10.2f} | "
                  f"{a['speedup_new_vs_legacy_paired_median']:>8.3f}  [{a['speedup_min']:.3f}..{a['speedup_max']:.3f}]  {a['verdict']}")
        print(f"verdicts: {res['verdicts']}; speedup median {res['summary']['speedup_median']:.3f} "
              f"(min {res['summary']['speedup_min']:.3f}, max {res['summary']['speedup_max']:.3f}); "
              f"max chk rel diff {res['summary']['worst_chk_rel_diff']:.2e}; loadavg 1m "
              f"{res['hardware']['loadavg_1m_min']:.2f}-{res['hardware']['loadavg_1m_max']:.2f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
