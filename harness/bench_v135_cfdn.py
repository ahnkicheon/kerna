#!/usr/bin/env python3
"""Kerna v1.35.0 release benchmark + parity driver.

Builds and runs, all 1 thread unless noted:
  * tests/test_v135_cfdn.c  (in-process interleaved paired A/B: cfdn_scan vs
    gdn2_scan on the same inputs and gates, median of 15 alternating rounds,
    default AVX-512 and KERNA_SIMD=scalar; also T1-T8 forward parity, collapse,
    extreme, pool-vs-1T, arena delta, and the cfdn @grad pool-vs-1T parity)
  * tests/test_v135_guard.c (FP64 underflow bound guard: T1 ordinary
    bit-identity, T2 adversarial long-tail recovery dh 16/32/48/64 + scalar
    dh16, T3-T5 stats/determinism/NaN/partial chunk, T6 guard benchmark
    0/auto/eager/always, T7 arena)
  * tests/test_v134_parity.py (NumPy float64 reference, rel L2 < 1e-5 across
    dh=16/32/48/64 and varied T/H)
  * kernac verify-grad tests/grad_ops_v135.krn (finite-difference gradient
    parity for cfdn_scan: dh 8/16/32/64, all 8 inputs theta/u/q/k/v/eb/ww/wd)
and writes benchmarks/v1350_release_results.json.

Usage:
  python3 harness/bench_v135_cfdn.py [--cc /path/to/zig|gcc] [--runs 2]
      [--out benchmarks/v1350_release_results.json]
"""
import argparse
import datetime
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from compiler import __version__ as kerna_version  # type: ignore
except Exception:
    kerna_version = "1.35.0"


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


def build(cc, src, out):
    cmd = cc_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                        "-pthread", "-w", "-I", str(ROOT / "runtime"), str(src), "-o", str(out), "-lm"]
    b = subprocess.run(cmd, capture_output=True, text=True)
    if b.returncode != 0:
        print(b.stderr[-3000:])
    return b.returncode == 0


def parse_kv(out):
    kv = {}
    for ln in out.splitlines():
        if "=" not in ln or ln.startswith("V135_ADV ") or ln.startswith("V135_BENCH "):
            continue
        for tok in ln.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k.strip()] = v.strip()
    return kv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "v1350_release_results.json"))
    args = ap.parse_args()

    cc = find_compiler(args.cc)
    if cc is None:
        print("no C compiler found")
        return 2
    work = ROOT / "benchmarks" / "_v135_build"
    work.mkdir(exist_ok=True)
    out = {"version": kerna_version,
           "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "host": platform.platform(),
           "loadavg": Path("/proc/loadavg").read_text().strip(),
           "modes": {}, "guard": {}, "parity": {}, "grad_verify": {}}
    ok = True

    # ---- 1) forward parity + paired cfdn vs gdn2 bench -----------------------
    src = ROOT / "tests" / "test_v135_cfdn.c"
    binp = work / "test_v135_cfdn"
    if not build(cc, src, binp):
        return 2

    def run_cfdn_mode(simd_mode):
        env = dict(os.environ)
        env["KERNA_THREADS"] = "1"
        env.pop("V135_QUICK", None)
        if simd_mode == "scalar":
            env["KERNA_SIMD"] = "scalar"
        else:
            env.pop("KERNA_SIMD", None)
        r = subprocess.run([str(binp)], capture_output=True, text=True, env=env, timeout=900)
        kv = parse_kv(r.stdout)
        bench = []
        paired = {}
        for ln in r.stdout.splitlines():
            if ln.startswith("V135_BENCH ") and "arm=" in ln:
                row = {}
                for tok in ln.split()[1:]:
                    k, v = tok.split("=", 1)
                    row[k] = float(v) if k != "arm" else v
                paired[row["arm"]] = row
            if ln.startswith("V135_BENCH_KEY "):
                row = {}
                for tok in ln.split()[1:]:
                    k, v = tok.split("=", 1)
                    row[k] = float(v) if k != "arm" else v
                bench.append(row)
        for row in bench:
            pr = paired.get(row["arm"], {})
            row["paired_ratio_median"] = pr.get("paired_ratio_median", row["ratio"])
            row["overhead_pct"] = pr.get("overhead_pct", 100.0 * (row["ratio"] - 1.0))
        return {"rc": r.returncode, "kv": kv, "bench": bench,
                "pass": "V135_CFDN_TESTS_PASS" in r.stdout}

    for mode in ("avx512", "scalar"):
        runs = [run_cfdn_mode(mode) for _ in range(max(1, args.runs))]
        ok = ok and all(r["pass"] for r in runs)
        last = runs[-1]
        out["modes"][mode] = {
            "passed": all(r["pass"] for r in runs),
            "kv": last["kv"],
            "bench": last["bench"],
            "all_runs_bench": [r["bench"] for r in runs],
        }
        print(f"[{mode}] pass={out['modes'][mode]['passed']} "
              f"f64={last['kv'].get('V135_MAX_REL_F64')} "
              f"scalar_simd={last['kv'].get('V135_MAX_REL_SCALAR_SIMD')} "
              f"collapse={last['kv'].get('V135_MAX_REL_COLLAPSE')} "
              f"extreme={last['kv'].get('V135_EXTREME_REL')} "
              f"grad_pool={last['kv'].get('V135_GRAD_POOL_REL')}")
        for row in last["bench"]:
            print(f"  {row['arm']}: cfdn {row['cfdn_us']:.3f} us / gdn2 {row['gdn2_us']:.3f} us "
                  f"= x{row['ratio']:.3f} (paired x{row['paired_ratio_median']:.3f})")

    # ---- 2) guard test (full: T1/T2/T4/T5/T6/T7) -----------------------------
    gsrc = ROOT / "tests" / "test_v135_guard.c"
    gbin = work / "test_v135_guard"
    if not build(cc, gsrc, gbin):
        return 2
    gruns = []
    for _ in range(max(1, args.runs)):
        env = dict(os.environ)
        env["KERNA_THREADS"] = "1"
        env.pop("KERNA_SIMD", None)
        env.pop("V135_QUICK", None)
        r = subprocess.run([str(gbin)], capture_output=True, text=True, env=env, timeout=900)
        adv = []
        bench = []
        for ln in r.stdout.splitlines():
            if ln.startswith("V135_ADV "):
                row = {}
                for tok in ln.split()[1:]:
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        try:
                            row[k] = float(v)
                        except ValueError:
                            row[k] = v
                adv.append(row)
            elif ln.startswith("V135_BENCH "):
                row = {}
                for tok in ln.split()[1:]:
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        try:
                            row[k] = float(v)
                        except ValueError:
                            row[k] = v
                bench.append(row)
        gruns.append({"rc": r.returncode, "kv": parse_kv(r.stdout), "adv": adv, "bench": bench,
                      "pass": "V135_GUARD_TESTS_PASS" in r.stdout})
    glast = gruns[-1]
    gpass = all(x["pass"] for x in gruns)
    ok = ok and gpass
    out["guard"] = {"passed": gpass, "kv": glast["kv"], "adv": glast["adv"],
                    "bench": glast["bench"], "all_runs_bench": [x["bench"] for x in gruns]}
    print(f"[guard] pass={gpass} tests={glast['kv'].get('V135_TESTS')} "
          f"T1_rel={glast['kv'].get('V135_T1_MAX_REL')} T1_diff_bytes={glast['kv'].get('V135_T1_DIFF_BYTES')}")
    for row in glast["adv"]:
        print(f"  adv {row.get('mode')} dh={int(row.get('dh', 0))}: fp32 {row['maxrow_fp32']:.2e} -> "
              f"gated {row['maxrow_gated']:.2e} (always {row['maxrow_always']:.2e}) "
              f"trig {int(row['trig_gated'])}/{int(row['chunks'])}")
    for row in glast["bench"]:
        print(f"  guard-bench {row.get('tag')} dh={int(row.get('dh', 0))} T={int(row.get('T', 0))}: "
              f"fp32 {row['us_fp32']:.1f} us gated {row['us_gated']:.1f} us "
              f"eager {row['us_eager']:.1f} us always {row['us_always']:.1f} us "
              f"(x_always/gated {row['x_always_gated']:.2f}, trig {int(row['trig_gated'])}/{int(row['chunks'])})")

    # ---- 3) NumPy float64 forward parity -------------------------------------
    par_json = work / "v135_parity.json"
    pj = subprocess.run([sys.executable, str(ROOT / "tests" / "test_v134_parity.py"),
                         "--kernac", str(ROOT / "kernac"), "--threads", "4",
                         "--json-out", str(par_json)],
                        capture_output=True, text=True, timeout=1800)
    out["parity"] = {"passed": pj.returncode == 0 and "V134_PARITY_PASS" in pj.stdout,
                     "summary": [ln for ln in pj.stdout.splitlines() if ln.startswith("parity:")][-1:]
                     if "parity:" in pj.stdout else pj.stdout[-500:]}
    if par_json.exists():
        try:
            out["parity"]["rows"] = json.loads(par_json.read_text()).get("rows", [])
        except Exception:
            pass
    ok = ok and out["parity"]["passed"]
    print(f"[parity] {out['parity']['summary']}")

    # ---- 4) verify-grad for cfdn_scan (static reverse-mode AD) ----------------
    gv = subprocess.run([str(ROOT / "kernac"), "verify-grad", str(ROOT / "tests" / "grad_ops_v135.krn"),
                         "-o", str(work / "verify_grad_ops_v135"), "--threads", "1"],
                        capture_output=True, text=True, timeout=900)
    lines = [ln for ln in gv.stdout.splitlines() if ln.startswith("VERIFY_GRAD")]
    out["grad_verify"] = {"passed": gv.returncode == 0 and "ALL_GRAD_CHECKS_PASSED" in gv.stdout,
                          "functions": len(lines), "output": lines}
    ok = ok and out["grad_verify"]["passed"]
    for ln in lines:
        print(f"[grad] {ln}")

    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    try:
        shutil.rmtree(work)
    except Exception:
        pass
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
