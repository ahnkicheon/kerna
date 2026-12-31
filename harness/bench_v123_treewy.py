#!/usr/bin/env python3
"""v1.23.0 release benchmark runner: TreeWY snapshot-free GDN tree verification.

Compiles harness/bench_v123_treewy.c against runtime/kerna.h (which includes
runtime/kerna_treewy.h) and writes benchmarks/v1230_release_results.json with
exact memory accounting + CPU latency (us/tree, commit us, loadavg).

Usage:
  python3 harness/bench_v123_treewy.py [--cc /path/to/zig|gcc] [--out path]
"""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "compiler"))
try:
    from compiler import __version__ as kerna_version  # type: ignore
except Exception:
    kerna_version = "1.23.0"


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", default=None)
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "v1230_release_results.json"))
    ap.add_argument("--keep-raw", default=None, help="optional path to save the raw JSON printed by the C program")
    args = ap.parse_args()
    cc = find_compiler(args.cc)
    if cc is None:
        raise SystemExit("no C compiler found (pass --cc or set KERNAC_CC)")
    base = [cc, "cc"] if Path(cc).name.lower().startswith("zig") else [cc]
    with tempfile.TemporaryDirectory(prefix="kerna-bench-v123-") as td:
        td = Path(td)
        # zig cc cannot write into a sandbox-invisible /tmp on some hosts: build under the workspace tmp dir
        build_dir = ROOT / ".bench_v123_tmp"
        build_dir.mkdir(exist_ok=True)
        binp = build_dir / "bench_v123_treewy"
        cmd = base + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                      "-pthread", "-w", "-I", str(ROOT / "runtime"),
                      str(ROOT / "harness" / "bench_v123_treewy.c"), "-o", str(binp), "-lm"]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
        if r.returncode != 0:
            print(r.stderr[-3000:], file=sys.stderr)
            raise SystemExit("bench build failed")
        env = dict(os.environ)
        env.pop("KERNA_TREEWY", None)
        env["KERNA_THREADS"] = "1"
        run = subprocess.run([str(binp)], capture_output=True, text=True, env=env, cwd=str(ROOT))
        if run.returncode != 0:
            print(run.stderr[-3000:], file=sys.stderr)
            raise SystemExit("bench run failed")
        data = json.loads(run.stdout)
        try:
            binp.unlink()
            build_dir.rmdir()
        except OSError:
            pass
    data["date_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    data["kerna_version"] = kerna_version
    data["source"] = "harness/bench_v123_treewy.py"
    data["raw_file"] = "harness/bench_v123_treewy.c"
    out = Path(args.out)
    out.write_text(json.dumps(data, indent=2) + "\n")
    if args.keep_raw:
        Path(args.keep_raw).write_text(run.stdout)
    print(f"wrote {out} ({len(data.get('memory', []))} memory rows, {len(data.get('latency', []))} latency arms, "
          f"max_rel={data.get('max_rel_l2_treewy_vs_snapshot'):.3e}, "
          f"loadavg {data['hardware'].get('loadavg_1m_start')}->{data.get('loadavg_1m_end')})")


if __name__ == "__main__":
    main()
