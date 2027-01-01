#!/usr/bin/env python3
"""Kerna v1.37.0 release paired benchmark: forward cfdn_scan v1.36.0 vs v1.37.0
and vs gdn2_scan.

Compiles harness/bench_v137_cfdn.c against

  * the v1.36.0 runtime headers extracted from git (`git show v1.36.0:runtime/...`)
  * the current runtime/ headers (v1.37.0)

runs the two binaries in 15 alternating paired rounds (1 thread, same inputs
and seeds) per arm and reports medians, paired per-round ratios
(old/new > 1 = v1.37.0 faster), the new cfdn/gdn2 overhead, worst arm,
loadavg, and checksum parity of both binaries' cfdn output.

Arms: dh16_T64_H4, dh16_T256_H4, dh32_T64_H2, dh48_T64_H2, dh64_T64_H1.

Usage:
  python3 harness/bench_v137_cfdn.py [--cc /path/to/zig|gcc] [--rounds 15]
      [--reps 15] [--out benchmarks/v1370_cfdn_forward_results.json]
"""
import argparse
import datetime
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ARMS = [
    ("dh16_T64_H4", 64, 4, 16),
    ("dh16_T256_H4", 256, 4, 16),
    ("dh32_T64_H2", 64, 2, 32),
    ("dh48_T64_H2", 64, 2, 48),
    ("dh64_T64_H1", 64, 1, 64),
]
RUNTIME_FILES = ["kerna.h", "kerna_lut_mm.h", "kerna_autotune_bf16.h",
                 "kerna_tape_fold.h", "kerna_treewy.h", "kerna_treewy_avx.inl",
                 "kerna_wavefit.h"]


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


def cc_cmd(cc):
    return [cc, "cc"] if Path(cc).name.lower().startswith("zig") else [cc]


def loadavg():
    try:
        return Path("/proc/loadavg").read_text().strip()
    except Exception:
        return ""


def build(cc, runtime_dir, out_bin):
    cmd = cc_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                        "-ffast-math", "-pthread", "-w", "-I", str(runtime_dir),
                        str(ROOT / "harness" / "bench_v137_cfdn.c"),
                        "-o", str(out_bin), "-lm"]
    pb = subprocess.run(cmd, capture_output=True, text=True)
    if pb.returncode != 0:
        raise SystemExit(pb.stderr[-3000:])


def run_one(binp, T, H, dh, reps):
    r = subprocess.run([str(binp), str(T), str(H), str(dh), str(reps)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"bench failed: {r.stderr[-1000:]}")
    kv = {}
    for tok in r.stdout.strip().split()[1:]:
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        kv[k] = v
    return (float(kv["cfdn_us"]), float(kv["gdn2_us"]), float(kv["ratio"]),
            float(kv["checksum"]), float(kv["sumsq"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", default=None)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "v1370_cfdn_forward_results.json"))
    ap.add_argument("--old-ref", default="v1.36.0")
    args = ap.parse_args()
    cc = find_compiler(args.cc)
    if not cc:
        raise SystemExit("no C compiler found")
    try:
        from compiler import __version__ as kerna_version
    except Exception:
        kerna_version = "1.37.0"

    with tempfile.TemporaryDirectory(prefix="kerna-v137-bench-") as td:
        td = Path(td)
        old_rt = td / "runtime_old"
        old_rt.mkdir()
        for fn in RUNTIME_FILES:
            r = subprocess.run(["git", "-C", str(ROOT), "show", f"{args.old_ref}:runtime/{fn}"],
                               capture_output=True)
            if r.returncode != 0:
                raise SystemExit(f"cannot extract {args.old_ref}:runtime/{fn} from git: {r.stderr[-300:]}")
            (old_rt / fn).write_bytes(r.stdout)
        new_rt = ROOT / "runtime"
        bin_old = td / "bench_old"
        bin_new = td / "bench_new"
        build(cc, old_rt, bin_old)
        build(cc, new_rt, bin_new)

        la0 = loadavg()
        arms_out = []
        for name, T, H, dh in ARMS:
            run_one(bin_old, T, H, dh, 3)
            run_one(bin_new, T, H, dh, 3)
            old_c, new_c, new_g, ratios_new_vs_old, ratios_cfdn_gdn2 = [], [], [], [], []
            chk_o = chk_n = 0.0
            sq_o = sq_n = 0.0
            for r in range(args.rounds):
                if r & 1:
                    nc, ng, rr, chk_n, sq_n = run_one(bin_new, T, H, dh, args.reps)
                    oc, og, ro, chk_o, sq_o = run_one(bin_old, T, H, dh, args.reps)
                else:
                    oc, og, ro, chk_o, sq_o = run_one(bin_old, T, H, dh, args.reps)
                    nc, ng, rr, chk_n, sq_n = run_one(bin_new, T, H, dh, args.reps)
                old_c.append(oc); new_c.append(nc); new_g.append(ng)
                ratios_new_vs_old.append(oc / nc)
                ratios_cfdn_gdn2.append(rr)
            chk_rel = abs(chk_o - chk_n) / max(1e-30, abs(chk_o))
            sq_rel = abs(sq_o - sq_n) / max(1e-30, abs(sq_o))
            row = {
                "arm": name, "T": T, "H": H, "dh": dh,
                "old_v1360_cfdn_us": statistics.median(old_c),
                "new_v1370_cfdn_us": statistics.median(new_c),
                "new_v1370_gdn2_us": statistics.median(new_g),
                "speedup_vs_v1360_median": statistics.median(old_c) / statistics.median(new_c),
                "paired_speedup_vs_v1360_median": statistics.median(ratios_new_vs_old),
                "paired_speedup_vs_v1360_min": min(ratios_new_vs_old),
                "paired_speedup_vs_v1360_max": max(ratios_new_vs_old),
                "new_cfdn_over_gdn2_ratio": statistics.median(new_c) / statistics.median(new_g),
                "new_cfdn_over_gdn2_paired_median": statistics.median(ratios_cfdn_gdn2),
                "old_cfdn_over_gdn2_ratio": statistics.median(old_c) / statistics.median(new_g),
                "checksum_rel_diff": chk_rel,
                "sumsq_rel_diff": sq_rel,
                "slowdown": statistics.median(ratios_new_vs_old) < 1.0,
            }
            arms_out.append(row)
            print(f"arm {name:14s}: v1.36 cfdn {row['old_v1360_cfdn_us']:7.2f} us -> v1.37 cfdn "
                  f"{row['new_v1370_cfdn_us']:7.2f} us = x{row['paired_speedup_vs_v1360_median']:.3f} paired "
                  f"(min x{row['paired_speedup_vs_v1360_min']:.3f}, max x{row['paired_speedup_vs_v1360_max']:.3f}) | "
                  f"new cfdn/gdn2 {row['new_cfdn_over_gdn2_paired_median']:.3f} | checksum rel {chk_rel:.2e}")
        la1 = loadavg()
        worst = min(arms_out, key=lambda x: x["paired_speedup_vs_v1360_median"])
        best = max(arms_out, key=lambda x: x["paired_speedup_vs_v1360_median"])
        out = {
            "version": kerna_version,
            "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "host": platform.platform(),
            "loadavg_start": la0,
            "loadavg_end": la1,
            "old_ref": args.old_ref,
            "rounds": args.rounds,
            "inner_reps": args.reps,
            "threads": 1,
            "arms": arms_out,
            "worst_arm": worst,
            "best_arm": best,
            "all_faster": all(not a["slowdown"] for a in arms_out),
        }
        outp = Path(args.out)
        outp.write_text(json.dumps(out, indent=2))
        print(f"loadavg start {la0} | end {la1}")
        print(f"worst arm: {worst['arm']} x{worst['paired_speedup_vs_v1360_median']:.3f} | "
              f"best arm: {best['arm']} x{best['paired_speedup_vs_v1360_median']:.3f} | "
              f"all faster: {out['all_faster']}")
        print(f"wrote {outp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
