#!/usr/bin/env python3
"""Honest v0.3.0 GEMM benchmark: v0.2.0 scalar runtime vs v0.3.0 AVX2 f32 vs
v0.3.0 AVX2 INT8 vs PyTorch 2.16.0+cpu (MKL/oneDNN).

For each square size S in {64, 256, 512, 1024} it measures
  - v0.2.0 runtime binary: the exact v0.2.0 runtime/kerna.h from git commit
    <v020_commit> compiled against the same emitted C11 source
  - v0.3.0 binary with KERNA_SIMD=scalar (same scalar kernel path, in-process A/B)
  - v0.3.0 binary default (AVX2+FMA microkernels when compiled with -march=native)
    for f32 matmul and INT8 W8A8 int8_quant_eval
  - PyTorch CPU f32 torch.mm and int8 torch._int_mm (raw int8 GEMM, oneDNN)

Kerna configurations are run interleaved for `--trials` rounds; ms/op is
reported as the minimum (peak throughput) and the median over rounds, because
this is a shared 4-vCPU container (load average is recorded). Checksums
(tensor_sum of the output tensor) are compared across all Kerna binaries to
verify numerical parity.

Env:
  KERNAC_CC      C compiler (zig / gcc / clang)
  TORCH_PYTHON   Python interpreter with torch (optional; PyTorch columns skipped if absent)

Usage:
  KERNAC_CC=/path/to/zig TORCH_PYTHON=/path/to/torch-venv/bin/python \
      python3 benchmarks/bench_gemm_v030.py --threads 4 --trials 5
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
V020_COMMIT = "68bcfa81f4569729433643c18b73db2df8065d28"
SIZES = (64, 256, 512, 1024)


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
    if Path(local).exists():
        return local
    return None


def compiler_cmd(cc):
    return [cc, "cc"] if Path(cc).name.lower().startswith("zig") else [cc]


def run_proc(cmd, env=None, timeout=900):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    return p.returncode, p.stdout, p.stderr, time.perf_counter() - t0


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


def summarize_trials(trials):
    keys = trials[0].keys()
    out = {}
    for k in keys:
        vals = [t[k] for t in trials if k in t]
        if not vals:
            continue
        out[k] = {"min": min(vals), "median": statistics.median(vals), "values": vals}
    return out


def loadavg():
    try:
        return float(Path("/proc/loadavg").read_text().split()[0])
    except Exception:
        return None


def fmt(x, nd=2):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) and x == x else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--torch-python", default=os.environ.get("TORCH_PYTHON"))
    ap.add_argument("--v020-commit", default=V020_COMMIT)
    ap.add_argument("--json-out", default=str(ROOT / "benchmarks" / "gemm_results_v030.json"))
    ap.add_argument("--results-json", default=str(ROOT / "benchmarks" / "results.json"),
                    help="also embed this GEMM table under key v0_3_0_gemm_microbench in results.json")
    args = ap.parse_args()

    cc = find_compiler(args.cc)
    if cc is None:
        print("ERROR: no C compiler found", file=sys.stderr)
        return 2
    base_env = dict(os.environ)
    base_env["KERNAC_CC"] = cc
    base_env["KERNA_THREADS"] = str(args.threads)

    src = ROOT / "benchmarks" / "gemm_microbench.krn"
    results = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "cpu_model": next((ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                               if ln.lower().startswith("model name")), platform.processor() or "x86_64"),
            "logical_cpus": os.cpu_count(),
            "platform": platform.platform(),
        },
        "threads": args.threads,
        "trials": args.trials,
        "loadavg_1min_start": loadavg(),
        "c_compiler": Path(cc).name,
        "flags": "-std=c11 -O3 -funroll-loops -march=native -ffast-math -pthread -lm",
        "v020_commit": args.v020_commit,
        "source": "benchmarks/gemm_microbench.krn",
        "method": "Kerna configs run interleaved per trial; headline = min ms/op over trials (peak throughput), medians also recorded. PyTorch helper runs its own interleaved trials.",
    }

    with tempfile.TemporaryDirectory(prefix="kerna-gemm-") as td:
        td = Path(td)
        v030_bin = td / "v030_gemm"
        rc, out, err, _ = run_proc([KERNAC, "build", str(src), "-o", str(v030_bin), "--cc", cc], env=base_env)
        if rc != 0:
            print(err or out, file=sys.stderr)
            return 1
        cpath = td / "gemm.c"
        rc, out, err, _ = run_proc([KERNAC, "build", str(src), "--emit-c", str(cpath), "--emit-only"],
                                   env=base_env)
        if rc != 0 or not cpath.exists():
            print("emit-c failed:", err or out, file=sys.stderr)
            return 1
        rt020 = td / "v020_runtime"
        rt020.mkdir()
        gs = subprocess.run(["git", "-C", str(ROOT), "show", f"{args.v020_commit}:runtime/kerna.h"],
                            capture_output=True, text=True)
        if gs.returncode != 0:
            print("could not read v0.2.0 runtime/kerna.h from git:", gs.stderr, file=sys.stderr)
            return 1
        (rt020 / "kerna.h").write_text(gs.stdout, encoding="utf-8")
        v020_bin = td / "v020_gemm"
        cmd = compiler_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                  "-pthread", "-w", "-I", str(rt020), str(cpath), "-o", str(v020_bin), "-lm"]
        rc, out, err, _ = run_proc(cmd, env=base_env)
        if rc != 0:
            print("v0.2.0 runtime build failed:", err or out, file=sys.stderr)
            return 1

        configs = {
            "v020_runtime": (v020_bin, {}),
            "v030_scalar": (v030_bin, {"KERNA_SIMD": "scalar"}),
            "v030_avx2": (v030_bin, {}),
        }
        raw_trials = {k: [] for k in configs}
        for t in range(args.trials):
            for label, (binpath, extra) in configs.items():
                env = dict(base_env)
                env.update(extra)
                rc, out, err, wall = run_proc([str(binpath)], env=env)
                if rc != 0:
                    print(f"{label} failed: {err[-500:]}", file=sys.stderr)
                    return 1
                kv = parse_kv(out)
                kv["_wall_s"] = wall
                raw_trials[label].append(kv)
            print(f"  trial {t + 1}/{args.trials} done (load1={loadavg()})")

    # PyTorch reference (interleaved internally)
    torch_res = None
    torch_note = None
    torch_py = args.torch_python
    if torch_py:
        chk = subprocess.run([torch_py, "-c", "import torch"], capture_output=True, text=True)
        if chk.returncode == 0:
            rc, out, err, _ = run_proc([torch_py, str(ROOT / "benchmarks" / "bench_gemm_pytorch.py"),
                                        "--threads", str(args.threads), "--trials", str(args.trials)])
            lines = [ln for ln in out.splitlines() if ln.strip().startswith("{")]
            if rc == 0 and lines:
                torch_res = json.loads(lines[-1])
            else:
                torch_note = (err or out)[-800:]
        else:
            torch_note = f"torch not importable in {torch_py}"
    else:
        torch_note = "no torch python given (set TORCH_PYTHON)"

    summ = {label: summarize_trials(tr) for label, tr in raw_trials.items()}
    km = {k: v["min"] for k, v in summ["v020_runtime"].items() if k != "_wall_s"}
    ks = {k: v["min"] for k, v in summ["v030_scalar"].items() if k != "_wall_s"}
    ka = {k: v["min"] for k, v in summ["v030_avx2"].items() if k != "_wall_s"}

    rows = []
    for s in SIZES:
        reps = int(round(km[f"F32_{s}_REPS"]))
        out = {"size": s, "reps": reps, "ops_per_call": 2.0 * s * s * s}
        for label, kv, sm in (("v020_runtime", km, summ["v020_runtime"]),
                              ("v030_scalar", ks, summ["v030_scalar"]),
                              ("v030_avx2", ka, summ["v030_avx2"])):
            ms_f = kv[f"F32_{s}_MS"] / reps
            ms_q = kv[f"Q8_{s}_MS"] / reps
            med_f = sm[f"F32_{s}_MS"]["median"] / reps
            med_q = sm[f"Q8_{s}_MS"]["median"] / reps
            out[label] = {
                "f32_ms_per_op": ms_f,
                "f32_ms_per_op_median": med_f,
                "f32_gflops": 2.0 * s * s * s / (ms_f / 1000.0) / 1e9,
                "int8_ms_per_op": ms_q,
                "int8_ms_per_op_median": med_q,
                "int8_gops": 2.0 * s * s * s / (ms_q / 1000.0) / 1e9,
                "f32_chk": kv[f"F32_{s}_CHK"],
                "int8_chk": kv[f"Q8_{s}_CHK"],
            }
        out["speedup_v020_to_v030_avx2_f32"] = out["v020_runtime"]["f32_ms_per_op"] / out["v030_avx2"]["f32_ms_per_op"]
        out["speedup_v020_to_v030_avx2_int8"] = out["v020_runtime"]["int8_ms_per_op"] / out["v030_avx2"]["int8_ms_per_op"]
        out["int8_over_avx2_f32_speed_ratio"] = out["v030_avx2"]["f32_ms_per_op"] / out["v030_avx2"]["int8_ms_per_op"]
        if torch_res and str(s) in torch_res["sizes"]:
            t = torch_res["sizes"][str(s)]
            out["pytorch_f32"] = t.get("f32")
            out["pytorch_int8_int_mm"] = t.get("int8_int_mm")
        rows.append(out)

    parity = {"max_abs_f32": 0.0, "max_abs_int8": 0.0, "max_rel_f32": 0.0, "max_rel_int8": 0.0}
    for row in rows:
        for key in ("f32_chk", "int8_chk"):
            ref = row["v020_runtime"][key]
            for lab in ("v030_scalar", "v030_avx2"):
                v = row[lab][key]
                d = abs(v - ref)
                rel = d / max(1.0, abs(ref))
                if key == "f32_chk":
                    parity["max_abs_f32"] = max(parity["max_abs_f32"], d)
                    parity["max_rel_f32"] = max(parity["max_rel_f32"], rel)
                else:
                    parity["max_abs_int8"] = max(parity["max_abs_int8"], d)
                    parity["max_rel_int8"] = max(parity["max_rel_int8"], rel)

    results.update({
        "loadavg_1min_end": loadavg(),
        "rows": rows,
        "parity_checksum": parity,
        "pytorch": torch_res,
        "pytorch_note": torch_note,
        "kerna_summaries": summ,
    })
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.results_json and Path(args.results_json).exists():
        rj = json.loads(Path(args.results_json).read_text(encoding="utf-8"))
        compact_rows = []
        for r in rows:
            cr = {
                "size": r["size"], "reps": r["reps"],
                "v020_runtime": {k: r["v020_runtime"][k] for k in
                                 ("f32_ms_per_op", "f32_gflops", "int8_ms_per_op", "int8_gops")},
                "v030_scalar": {k: r["v030_scalar"][k] for k in
                                ("f32_ms_per_op", "f32_gflops", "int8_ms_per_op", "int8_gops")},
                "v030_avx2": {k: r["v030_avx2"][k] for k in
                              ("f32_ms_per_op", "f32_gflops", "int8_ms_per_op", "int8_gops")},
                "speedup_v020_to_v030_avx2_f32": r["speedup_v020_to_v030_avx2_f32"],
                "speedup_v020_to_v030_avx2_int8": r["speedup_v020_to_v030_avx2_int8"],
            }
            if r.get("pytorch_f32"):
                cr["pytorch_f32"] = {"ms_per_op_min": r["pytorch_f32"].get("ms_per_op_min"),
                                     "gflops_min": r["pytorch_f32"].get("gflops_min")}
            if r.get("pytorch_int8_int_mm"):
                cr["pytorch_int8_int_mm"] = {"ms_per_op_min": r["pytorch_int8_int_mm"].get("ms_per_op_min"),
                                             "gops_min": r["pytorch_int8_int_mm"].get("gops_min")}
            compact_rows.append(cr)
        rj["v0_3_0_gemm_microbench"] = {
            "date_utc": results["date_utc"], "hardware": results["hardware"], "threads": args.threads,
            "trials": args.trials, "loadavg_1min_start": results["loadavg_1min_start"],
            "loadavg_1min_end": results["loadavg_1min_end"],
            "c_compiler": results["c_compiler"], "flags": results["flags"], "v020_commit": args.v020_commit,
            "source": "benchmarks/gemm_microbench.krn", "method": results["method"],
            "rows": compact_rows, "parity_checksum": parity, "pytorch_version": (torch_res or {}).get("torch_version"),
            "raw_file": "benchmarks/gemm_results_v030.json",
        }
        Path(args.results_json).write_text(json.dumps(rj, indent=2), encoding="utf-8")
        print(f"embedded v0_3_0_gemm_microbench into {args.results_json}")

    print("\n== GEMM f32 (min ms/op over trials, GFLOP/s) ==")
    print("| Size | v0.2.0 scalar ms | GFLOP/s | v0.3.0 AVX2 ms | GFLOP/s | Speedup vs v0.2.0 | PyTorch f32 ms | GFLOP/s | PyTorch / v0.3 AVX2 |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        p = r.get("pytorch_f32") or {}
        pms = p.get("ms_per_op_min")
        pt_ratio = (pms / r["v030_avx2"]["f32_ms_per_op"]) if pms else float("nan")
        print(f"| {r['size']} | {fmt(r['v020_runtime']['f32_ms_per_op'],4)} | {fmt(r['v020_runtime']['f32_gflops'],1)} "
              f"| {fmt(r['v030_avx2']['f32_ms_per_op'],4)} | {fmt(r['v030_avx2']['f32_gflops'],1)} | {fmt(r['speedup_v020_to_v030_avx2_f32'],2)}x "
              f"| {fmt(pms,4)} | {fmt(p.get('gflops_min'),1)} | {fmt(pt_ratio,2)}x |")
    print("\n== GEMM INT8 W8A8 (min ms/op over trials, GOPS) ==")
    print("| Size | v0.2.0 scalar ms | GOPS | v0.3.0 AVX2 ms | GOPS | Speedup vs v0.2.0 | PyTorch _int_mm ms | GOPS |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        pi = r.get("pytorch_int8_int_mm") or {}
        print(f"| {r['size']} | {fmt(r['v020_runtime']['int8_ms_per_op'],4)} | {fmt(r['v020_runtime']['int8_gops'],1)} "
              f"| {fmt(r['v030_avx2']['int8_ms_per_op'],4)} | {fmt(r['v030_avx2']['int8_gops'],1)} | {fmt(r['speedup_v020_to_v030_avx2_int8'],2)}x "
              f"| {fmt(pi.get('ms_per_op_min'),4)} | {fmt(pi.get('gops_min'),1)} |")
    print(f"\nparity vs v0.2.0 checksums: f32 max_rel={parity['max_rel_f32']:.3e} int8 max_rel={parity['max_rel_int8']:.3e}")
    if torch_note:
        print("PyTorch note:", torch_note)
    print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
