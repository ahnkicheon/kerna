#!/usr/bin/env python3
"""Kerna v1.38.0 release paired benchmark: 16-candidate G-search quantizer
v1.37.0 (scalar double loop) vs v1.38.0 (AVX-512 candidate-vectorised).

Compiles harness/bench_v138_gsearch.c against

  * the v1.37.0 runtime headers extracted from git (`git show v1.37.0:runtime/...`)
  * the current runtime/ headers (v1.38.0)

runs the two binaries in 15 alternating paired rounds (same inputs and seed)
and reports medians, paired per-round ratios (old/new > 1 = v1.38.0 faster),
min-max, loadavg and the FNV-1a hash parity of every emitted trit / scale
(bit-exactness check).

Usage:
  python3 harness/bench_v138_gsearch.py [--cc /path/to/zig|gcc] [--rounds 15]
      [--reps 7] [--out benchmarks/v1380_gsearch_avx512_results.json]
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
                        str(ROOT / "harness" / "bench_v138_gsearch.c"),
                        "-o", str(out_bin), "-lm"]
    pb = subprocess.run(cmd, capture_output=True, text=True)
    if pb.returncode != 0:
        raise SystemExit(pb.stderr[-3000:])


def run_one(binp, reps):
    r = subprocess.run([str(binp), str(reps)], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"bench failed: {r.stderr[-1000:]}")
    kv = {}
    for tok in r.stdout.strip().split():
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        kv[k] = v
    return float(kv["gsearch_us"]), kv["hash"], int(kv["rows"]), int(kv["K"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", default=None)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "v1380_gsearch_avx512_results.json"))
    ap.add_argument("--old-ref", default="v1.37.0")
    args = ap.parse_args()
    cc = find_compiler(args.cc)
    if not cc:
        raise SystemExit("no C compiler found")
    try:
        from compiler import __version__ as kerna_version
    except Exception:
        kerna_version = "1.38.0"

    with tempfile.TemporaryDirectory(prefix="kerna-v138-bench-") as td:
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
        # warmup
        run_one(bin_old, 3)
        run_one(bin_new, 3)
        old_us, new_us, ratios = [], [], []
        h_old = h_new = None
        rows = kdim = 0
        for r in range(args.rounds):
            if r & 1:
                nu, h_new, rows, kdim = run_one(bin_new, args.reps)
                ou, h_old, _, _ = run_one(bin_old, args.reps)
            else:
                ou, h_old, rows, kdim = run_one(bin_old, args.reps)
                nu, h_new, _, _ = run_one(bin_new, args.reps)
            old_us.append(ou); new_us.append(nu)
            ratios.append(ou / nu)
        la1 = loadavg()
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
            "shape": {"rows": rows, "K": kdim, "kind": "Gaussian rows (kerna_quant_5trit_gsearch_rows)"},
            "old_v1370_gsearch_us_median": statistics.median(old_us),
            "new_v1380_gsearch_us_median": statistics.median(new_us),
            "paired_speedup_median": statistics.median(ratios),
            "paired_speedup_min": min(ratios),
            "paired_speedup_max": max(ratios),
            "hash_old": h_old,
            "hash_new": h_new,
            "bit_identical": h_old == h_new and h_old is not None,
            "threshold_ge_1_5x": statistics.median(ratios) >= 1.5,
            "per_round_ratio": ratios,
        }
        outp = Path(args.out)
        outp.write_text(json.dumps(out, indent=2))
        print(f"gsearch 768x512: v1.37.0 {out['old_v1370_gsearch_us_median']:.2f} us -> "
              f"v1.38.0 {out['new_v1380_gsearch_us_median']:.2f} us = "
              f"x{out['paired_speedup_median']:.3f} paired "
              f"(min x{out['paired_speedup_min']:.3f}, max x{out['paired_speedup_max']:.3f}) | "
              f"hash {h_old} == {h_new}: {out['bit_identical']}")
        print(f"loadavg start {la0} | end {la1}")
        print(f"wrote {outp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
