#!/usr/bin/env python3
"""Kerna v1.34.0 release benchmark + parity driver.

Builds and runs tests/test_v134_cfdn.c (in-process interleaved paired A/B:
cfdn_scan vs gdn2_scan on the same inputs and gates, same binary, median of
15 alternating rounds) in the default AVX-512 mode and in KERNA_SIMD=scalar
mode (1 thread), runs tests/test_v134_parity.py (NumPy float64 reference,
rel L2 < 1e-5 across dh=16/32/48/64 and varied T/H), and writes
benchmarks/v1340_release_results.json.

Usage:
  python3 harness/bench_v134_cfdn.py [--cc /path/to/zig|gcc] [--runs 2]
      [--out benchmarks/v1340_release_results.json]
"""
import argparse
import datetime
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from compiler import __version__ as kerna_version  # type: ignore
except Exception:
    kerna_version = "1.34.0"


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "v1340_release_results.json"))
    args = ap.parse_args()

    cc = find_compiler(args.cc)
    if cc is None:
        print("no C compiler found")
        return 2
    build_dir = ROOT / "benchmarks"
    binp = Path("/tmp") / "kerna_v134_cfdn_bench"
    src = ROOT / "tests" / "test_v134_cfdn.c"
    cmd = cc_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                        "-pthread", "-w", "-I", str(ROOT / "runtime"), str(src),
                        "-o", str(binp), "-lm"]
    b = subprocess.run(cmd, capture_output=True, text=True)
    if b.returncode != 0:
        print(b.stderr[-3000:])
        return 2

    def run_mode(simd_mode):
        env = dict(os.environ)
        env["KERNA_THREADS"] = "1"
        if simd_mode == "scalar":
            env["KERNA_SIMD"] = "scalar"
            env.pop("V134_QUICK", None)
        else:
            env.pop("KERNA_SIMD", None)
            env.pop("V134_QUICK", None)
        out = subprocess.run([str(binp)], capture_output=True, text=True, env=env, timeout=900)
        kv = {}
        bench = []
        for ln in out.stdout.splitlines():
            if ln.startswith("V134_BENCH_KEY "):
                row = {}
                for tok in ln.split()[1:]:
                    k, v = tok.split("=", 1)
                    row[k] = float(v) if k not in ("arm",) else v
                bench.append(row)
                continue
            if "=" in ln:
                k, v = ln.split("=", 1)
                kv[k.strip()] = v.strip()
        return {"rc": out.returncode, "kv": kv, "bench": bench,
                "pass": "V134_CFDN_TESTS_PASS" in out.stdout}

    results = {"version": kerna_version, "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
               "host": platform.platform(), "loadavg": Path("/proc/loadavg").read_text().strip(),
               "modes": {}}
    ok = True
    for mode in ("avx512", "scalar"):
        runs = [run_mode(mode) for _ in range(max(1, args.runs))]
        ok = ok and all(r["pass"] for r in runs)
        last = runs[-1]
        results["modes"][mode] = {
            "passed": all(r["pass"] for r in runs),
            "kv": last["kv"],
            "bench": last["bench"],
            "all_runs_bench": [r["bench"] for r in runs],
        }
        print(f"[{mode}] pass={results['modes'][mode]['passed']} "
              f"max_rel_f64={last['kv'].get('V134_MAX_REL_F64')} "
              f"max_rel_scalar_simd={last['kv'].get('V134_MAX_REL_SCALAR_SIMD')} "
              f"max_rel_collapse={last['kv'].get('V134_MAX_REL_COLLAPSE')}")
        for row in last["bench"]:
            print(f"  {row['arm']}: cfdn {row['cfdn_us']:.3f} us / gdn2 {row['gdn2_us']:.3f} us "
                  f"= x{row['ratio']:.3f}")

    # NumPy parity
    par_json = Path("/tmp") / "kerna_v1340_parity.json"
    pj = subprocess.run([sys.executable, str(ROOT / "tests" / "test_v134_parity.py"),
                         "--kernac", str(ROOT / "kernac"), "--threads", "4",
                         "--json-out", str(par_json)],
                        capture_output=True, text=True, timeout=1800)
    results["parity"] = {"passed": pj.returncode == 0 and "V134_PARITY_PASS" in pj.stdout,
                         "summary": [ln for ln in pj.stdout.splitlines() if ln.startswith("parity:")][-1:]
                         if "parity:" in pj.stdout else pj.stdout[-500:]}
    if par_json.exists():
        try:
            results["parity"]["rows"] = json.loads(par_json.read_text()).get("rows", [])
        except Exception:
            pass
    ok = ok and results["parity"]["passed"]
    print(f"[parity] {results['parity']['summary']}")

    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
