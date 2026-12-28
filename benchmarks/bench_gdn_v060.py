#!/usr/bin/env python3
"""Honest v0.6.0 GDN / RoPE / softmax / full-attention benchmark: v0.5.0 vs v0.6.0.

Same microbenchmark source (benchmarks/gdn_microbench_v060.krn) is compiled
twice with identical flags:

  v050_runtime : runtime/kerna.h from git commit 7524c04 (Kerna v0.5.0:
                 AVX-512 dh=16 gdn_scan forward + SCALAR backward, scalar
                 double sin/cos rope, scalar expf softmax)
  v060_runtime : current runtime/kerna.h (Kerna v0.6.0: AVX-512 dh=16 GDN
                 backward, cached cos/sin RoPE tables + AVX-512 rotation,
                 AVX-512 polynomial/Cody-Waite fast-exp softmax)

Both binaries run interleaved (round-robin, config order rotated per trial)
for --trials rounds; headline = min us/call, medians and every trial recorded.
Host loadavg (1 min) is recorded per trial. Both raw and scalar-fallback
checksums (SINK) are stored for parity.

Usage:
  KERNAC_CC=/path/to/zig python3 benchmarks/bench_gdn_v060.py --threads 4 --trials 7
"""

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNAC = str(ROOT / "kernac")
V050_COMMIT = "7524c04a81a2ba23db34ec8dca285ade5145ff7e"
SIZES = (64, 128, 256, 512)
METRICS = ("gdn_scan_us", "gdn_fwd_us", "gdn_step_us", "rope_us", "softmax_us",
           "attn_fwd_us", "attn_step_us")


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


def compiler_cmd(cc):
    return [cc, "cc"] if Path(cc).name.lower().startswith("zig") else [cc]


def parse_kv(text):
    out = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            try:
                out[k.strip()] = float(v.strip())
            except ValueError:
                pass
    return out


def loadavg():
    try:
        return float(Path("/proc/loadavg").read_text().split()[0])
    except Exception:
        return None


def run_proc(cmd, env=None, timeout=900):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    return p.returncode, p.stdout, p.stderr, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--v050-commit", default=V050_COMMIT)
    ap.add_argument("--json-out", default=str(ROOT / "benchmarks" / "gdn_results_v060.json"))
    ap.add_argument("--results-json", default=str(ROOT / "benchmarks" / "results.json"))
    args = ap.parse_args()

    cc = find_compiler(args.cc)
    if cc is None:
        print("ERROR: no C compiler found", file=sys.stderr)
        return 2
    base_env = dict(os.environ)
    base_env["KERNAC_CC"] = cc
    base_env["KERNA_THREADS"] = str(args.threads)

    src = ROOT / "benchmarks" / "gdn_microbench_v060.krn"
    with tempfile.TemporaryDirectory(prefix="kerna-gdn60-") as td:
        td = Path(td)
        # v0.6.0 binary via kernac (current runtime)
        v060_bin = td / "v060_ext"
        rc, out, err, _ = run_proc([KERNAC, "build", str(src), "-o", str(v060_bin), "--cc", cc],
                                   env=base_env)
        if rc != 0:
            print(err or out, file=sys.stderr)
            return 1
        # emitted C for the v0.5.0 runtime build
        cpath = td / "ext.c"
        rc, out, err, _ = run_proc([KERNAC, "build", str(src), "--emit-c", str(cpath), "--emit-only"],
                                   env=base_env)
        if rc != 0 or not cpath.exists():
            print("emit-c failed:", err or out, file=sys.stderr)
            return 1
        rt050 = td / "v050_runtime"
        rt050.mkdir()
        gs = subprocess.run(["git", "-C", str(ROOT), "show", f"{args.v050_commit}:runtime/kerna.h"],
                            capture_output=True, text=True)
        if gs.returncode != 0:
            print("could not read v0.5.0 runtime/kerna.h from git:", gs.stderr, file=sys.stderr)
            return 1
        (rt050 / "kerna.h").write_text(gs.stdout, encoding="utf-8")
        v050_bin = td / "v050_ext"
        cmd = compiler_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                  "-pthread", "-w", "-I", str(rt050), str(cpath), "-o", str(v050_bin), "-lm"]
        rc, out, err, _ = run_proc(cmd, env=base_env)
        if rc != 0:
            print("v0.5.0 runtime build failed:", err or out, file=sys.stderr)
            return 1

        configs = {
            "v050_runtime": (v050_bin, {}),
            "v060_runtime": (v060_bin, {}),
        }
        raw_trials = {k: [] for k in configs}
        load_start = loadavg()
        loads = []
        for t in range(args.trials):
            names = list(configs.keys())
            order = names[t % len(names):] + names[:t % len(names)]
            for label in order:
                binpath, extra = configs[label]
                env = dict(base_env)
                env.update(extra)
                rc, out, err, wall = run_proc([str(binpath)], env=env)
                if rc != 0:
                    print(f"{label} failed: {err[-500:]}", file=sys.stderr)
                    return 1
                kv = parse_kv(out)
                kv["_wall_s"] = wall
                kv["_load1"] = loadavg()
                raw_trials[label].append(kv)
                loads.append(kv["_load1"])
            print(f"  trial {t + 1}/{args.trials} done (load1={loadavg()})")

        # scalar fallback pass of the v0.6.0 binary (parity reference; note the
        # v0.5.0 binary in KERNA_SIMD=scalar mode is ~30x slower and is skipped)
        scalar_kv = {}
        env = dict(base_env)
        env["KERNA_SIMD"] = "scalar"
        rc, out, err, _ = run_proc([str(v060_bin)], env=env)
        scalar_kv["v060"] = parse_kv(out) if rc == 0 else {}
        load_end = loadavg()

    rows = []
    for T in SIZES:
        attn_kv = int(round(raw_trials["v060_runtime"][0].get(f"KV_ATTN_T{T}_BYTES", 2 * T * 64 * 4)))
        gdn_state = int(round(raw_trials["v060_runtime"][0].get("KV_GDN_STATE_BYTES", 4096)))
        row = {"T": T, "gdn_state_bytes_per_layer": gdn_state,
               "attn_kv_bytes_per_layer": attn_kv,
               "kv_saved_pct": round((1.0 - gdn_state / attn_kv) * 100.0, 2)}
        for m in METRICS:
            key = f"{m[:-3].upper()}_T{T}_US"
            row[m] = {}
            for label in ("v050_runtime", "v060_runtime"):
                vals = [tr[key] for tr in raw_trials[label]]
                row[m][label] = {"min": min(vals), "median": statistics.median(vals), "values": vals}
            row[m]["speedup_v050_over_v060"] = row[m]["v050_runtime"]["min"] / row[m]["v060_runtime"]["min"]
        row["kerna_step_over_attn_step"] = row["gdn_step_us"]["v060_runtime"]["min"] / row["attn_step_us"]["v060_runtime"]["min"]
        row["kerna_fwd_over_attn_fwd"] = row["gdn_fwd_us"]["v060_runtime"]["min"] / row["attn_fwd_us"]["v060_runtime"]["min"]
        rows.append(row)

    result = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "cpu_model": next((ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                               if ln.lower().startswith("model name")), platform.processor() or "x86_64"),
            "logical_cpus": os.cpu_count(),
            "platform": platform.platform(),
        },
        "threads": args.threads,
        "trials": args.trials,
        "loadavg_1min_start": load_start,
        "loadavg_1min_end": load_end,
        "loadavg_1min_trials": loads,
        "c_compiler": Path(cc).name,
        "flags": "-std=c11 -O3 -funroll-loops -march=native -ffast-math -pthread -lm",
        "v050_commit": args.v050_commit,
        "source": "benchmarks/gdn_microbench_v060.krn",
        "method": ("Identical emitted C compiled against the v0.5.0 runtime header (git commit) and the "
                   "v0.6.0 working-tree runtime header; both binaries run interleaved per trial (headline = "
                   "min us/call over trials, medians recorded). Shapes D=64, H=4 (dh=16), one sequence "
                   "T in {64,128,256,512}. ROPE = rope([T,64]) isolated; SOFTMAX = softmax([T,T]) isolated; "
                   "GDN_STEP / ATTN_STEP = full sublayer train step incl. projections and static backward."),
        "kv_bytes": {
            "gdn_state_per_layer": gdn_state,
            "attn_kv_per_layer": {str(T): int(round(raw_trials["v060_runtime"][0].get(f"KV_ATTN_T{T}_BYTES", 2 * T * 64 * 4)))
                                  for T in SIZES},
        },
        "sink_parity": {
            "v050_simd": raw_trials["v050_runtime"][0].get("SINK"),
            "v060_simd": raw_trials["v060_runtime"][0].get("SINK"),
            "v060_scalar": scalar_kv["v060"].get("SINK"),
        },
        "rows": rows,
        "raw_trials": {k: v for k, v in raw_trials.items()},
    }
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(json.dumps(result, indent=2), encoding="utf-8")

    if args.results_json and Path(args.results_json).exists():
        rj = json.loads(Path(args.results_json).read_text(encoding="utf-8"))
        compact = []
        for r in rows:
            cr = {"T": r["T"], "gdn_state_bytes_per_layer": r["gdn_state_bytes_per_layer"],
                  "attn_kv_bytes_per_layer": r["attn_kv_bytes_per_layer"], "kv_saved_pct": r["kv_saved_pct"]}
            for m in METRICS:
                cr[m] = {
                    "v050_min": r[m]["v050_runtime"]["min"],
                    "v050_median": r[m]["v050_runtime"]["median"],
                    "v060_min": r[m]["v060_runtime"]["min"],
                    "v060_median": r[m]["v060_runtime"]["median"],
                    "speedup": r[m]["speedup_v050_over_v060"],
                }
            cr["kerna_step_over_attn_step"] = r["kerna_step_over_attn_step"]
            cr["kerna_fwd_over_attn_fwd"] = r["kerna_fwd_over_attn_fwd"]
            compact.append(cr)
        rj["v0_6_0_gdn_microbench"] = {
            "date_utc": result["date_utc"], "hardware": result["hardware"], "threads": args.threads,
            "trials": args.trials, "loadavg_1min_start": result["loadavg_1min_start"],
            "loadavg_1min_end": result["loadavg_1min_end"], "c_compiler": result["c_compiler"],
            "flags": result["flags"], "v050_commit": args.v050_commit,
            "source": result["source"], "method": result["method"],
            "kv_bytes": result["kv_bytes"], "sink_parity": result["sink_parity"],
            "rows": compact, "raw_file": "benchmarks/gdn_results_v060.json",
        }
        Path(args.results_json).write_text(json.dumps(rj, indent=2), encoding="utf-8")
        print(f"embedded v0_6_0_gdn_microbench into {args.results_json}")

    print("\n== Kerna v0.5.0 vs v0.6.0 (min us/call) ==")
    print("| T | metric | v0.5.0 | v0.6.0 | speedup |")
    print("|---:|---|---:|---:|---:|")
    for r in rows:
        for m in METRICS:
            a = r[m]["v050_runtime"]["min"]
            b = r[m]["v060_runtime"]["min"]
            print(f"| {r['T']} | {m} | {a:.2f} | {b:.2f} | {a / b:.2f}x |")
    print("\nSINK parity:", result["sink_parity"])
    print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
