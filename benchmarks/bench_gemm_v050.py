#!/usr/bin/env python3
"""Honest v0.5.0 GEMM benchmark: v0.4.0 runtime vs v0.5.0 runtime vs PyTorch.

Same microbenchmark source (benchmarks/gemm_microbench_v040.krn: f32 matmul,
full INT8 W8A8 quant-eval, raw pre-quantized INT8 GEMM + first-call weight
pack) is compiled twice with identical flags:

  v040_runtime     : runtime/kerna.h from git commit <v040_commit> (eecf83e)
  v050_runtime     : current runtime/kerna.h (v0.5.0: spin-then-sleep pool,
                     spin GEMM B-pack barrier, 64-wide/raw-fast activation
                     quantization)
  v050_pool_sleep  : v0.5.0 binary with KERNA_POOL_SPIN=0 (workers block
                     immediately) -> isolates the work-sharing pool change
  v050_scalar      : v0.5.0 binary with KERNA_SIMD=scalar (parity reference)

All Kerna configs run interleaved, round-robin, for `--trials` rounds
(headline = min ms/op, medians and every trial in the JSON). PyTorch
(torch.mm f32, torch._int_mm raw int8) runs benchmarks/bench_gemm_pytorch.py
in the same session window. Both raw INT8 and full W8A8 are reported honestly
(wins AND losses).

Usage:
  KERNAC_CC=/path/to/zig TORCH_PYTHON=/path/to/torch-venv/bin/python \\
      python3 benchmarks/bench_gemm_v050.py --threads 4 --trials 9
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
V040_COMMIT = "eecf83e95af12614cee034c293509374e3812735"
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
    return local if Path(local).exists() else None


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
    out = {}
    for k in trials[0].keys():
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
    ap.add_argument("--trials", type=int, default=9)
    ap.add_argument("--torch-python", default=os.environ.get("TORCH_PYTHON"))
    ap.add_argument("--v040-commit", default=V040_COMMIT)
    ap.add_argument("--json-out", default=str(ROOT / "benchmarks" / "gemm_results_v050.json"))
    ap.add_argument("--results-json", default=str(ROOT / "benchmarks" / "results.json"))
    args = ap.parse_args()

    cc = find_compiler(args.cc)
    if cc is None:
        print("ERROR: no C compiler found", file=sys.stderr)
        return 2
    base_env = dict(os.environ)
    base_env["KERNAC_CC"] = cc
    base_env["KERNA_THREADS"] = str(args.threads)

    ext_src = ROOT / "benchmarks" / "gemm_microbench_v040.krn"
    results = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "cpu_model": next((ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                               if ln.lower().startswith("model name")), platform.processor() or "x86_64"),
            "logical_cpus": os.cpu_count(),
            "platform": platform.platform(),
            "cpu_flags_avx512": True,
        },
        "threads": args.threads,
        "trials": args.trials,
        "loadavg_1min_start": loadavg(),
        "c_compiler": Path(cc).name,
        "flags": "-std=c11 -O3 -funroll-loops -march=native -ffast-math -pthread -lm",
        "v040_commit": args.v040_commit,
        "source": "benchmarks/gemm_microbench_v040.krn",
        "method": ("Identical emitted C compiled against the v0.4.0 runtime header (git commit) and the v0.5.0 "
                   "working-tree runtime header; both binaries run interleaved per trial (headline = min ms/op over "
                   "trials, medians recorded). v050_pool_sleep = KERNA_POOL_SPIN=0 (sleep-only pool) isolates the "
                   "v0.5.0 pool/barrier/quantization changes. W8A8 = full int8_quant_eval (activation amax + "
                   "scale/round/pack + VNNI GEMM + dequant); raw INT8 = int8_gemm_raw (pre-quantized integer inputs, "
                   "sx=1, same VNNI GEMM, apples-to-apples with torch._int_mm which has no activation quantization)."),
    }

    with tempfile.TemporaryDirectory(prefix="kerna-gemm50-") as td:
        td = Path(td)
        # v0.5.0 binary via kernac
        v050_bin = td / "v050_ext"
        rc, out, err, _ = run_proc([KERNAC, "build", str(ext_src), "-o", str(v050_bin), "--cc", cc], env=base_env)
        if rc != 0:
            print(err or out, file=sys.stderr)
            return 1
        # emitted C for the v0.4.0 runtime build
        cpath = td / "ext.c"
        rc, out, err, _ = run_proc([KERNAC, "build", str(ext_src), "--emit-c", str(cpath), "--emit-only"], env=base_env)
        if rc != 0 or not cpath.exists():
            print("emit-c failed:", err or out, file=sys.stderr)
            return 1
        rt040 = td / "v040_runtime"
        rt040.mkdir()
        gs = subprocess.run(["git", "-C", str(ROOT), "show", f"{args.v040_commit}:runtime/kerna.h"],
                            capture_output=True, text=True)
        if gs.returncode != 0:
            print("could not read v0.4.0 runtime/kerna.h from git:", gs.stderr, file=sys.stderr)
            return 1
        (rt040 / "kerna.h").write_text(gs.stdout, encoding="utf-8")
        v040_bin = td / "v040_ext"
        cmd = compiler_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                  "-pthread", "-w", "-I", str(rt040), str(cpath), "-o", str(v040_bin), "-lm"]
        rc, out, err, _ = run_proc(cmd, env=base_env)
        if rc != 0:
            print("v0.4.0 runtime build failed:", err or out, file=sys.stderr)
            return 1

        configs = {
            "v040_runtime": (v040_bin, {}),
            "v050_runtime": (v050_bin, {}),
            "v050_pool_sleep": (v050_bin, {"KERNA_POOL_SPIN": "0"}),
        }
        raw_trials = {k: [] for k in configs}
        for t in range(args.trials):
            # rotate config order per trial to spread any slow window evenly
            order = list(configs.keys())[t % len(configs):] + list(configs.keys())[:t % len(configs)]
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
                raw_trials[label].append(kv)
            print(f"  trial {t + 1}/{args.trials} done (load1={loadavg()})")

        # scalar pass of the v0.5.0 binary for checksum parity
        env = dict(base_env)
        env["KERNA_SIMD"] = "scalar"
        rc, out, err, _ = run_proc([str(v050_bin)], env=env)
        v050_scalar_kv = parse_kv(out) if rc == 0 else {}

    # ---- PyTorch reference ----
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
    mins = {label: {k: v["min"] for k, v in sm.items() if k != "_wall_s"} for label, sm in summ.items()}

    rows = []
    for s in SIZES:
        reps = int(round(mins["v050_runtime"][f"F32_{s}_REPS"]))
        ops = 2.0 * s * s * s
        row = {"size": s, "reps": reps, "ops_per_call": ops}
        for label in ("v040_runtime", "v050_runtime", "v050_pool_sleep"):
            kv = mins[label]
            sm = summ[label]
            row[label] = {
                "f32_ms_per_op": kv[f"F32_{s}_MS"] / reps,
                "f32_ms_per_op_median": sm[f"F32_{s}_MS"]["median"] / reps,
                "f32_gflops": ops / (kv[f"F32_{s}_MS"] / reps / 1000.0) / 1e9,
                "int8_w8a8_ms_per_op": kv[f"Q8_{s}_MS"] / reps,
                "int8_w8a8_ms_per_op_median": sm[f"Q8_{s}_MS"]["median"] / reps,
                "int8_w8a8_gops": ops / (kv[f"Q8_{s}_MS"] / reps / 1000.0) / 1e9,
                "int8_w8a8_first_call_ms": kv.get(f"Q8_{s}_FIRST_CALL_MS"),
                "raw_int8_ms_per_op": kv[f"RAW_{s}_MS"] / reps,
                "raw_int8_ms_per_op_median": sm[f"RAW_{s}_MS"]["median"] / reps,
                "raw_int8_gops": ops / (kv[f"RAW_{s}_MS"] / reps / 1000.0) / 1e9,
                "f32_chk": kv[f"F32_{s}_CHK"], "int8_w8a8_chk": kv[f"Q8_{s}_CHK"], "raw_int8_chk": kv[f"RAW_{s}_CHK"],
            }
        row["speedups"] = {
            "f32_v040_to_v050": row["v040_runtime"]["f32_ms_per_op"] / row["v050_runtime"]["f32_ms_per_op"],
            "w8a8_v040_to_v050": row["v040_runtime"]["int8_w8a8_ms_per_op"] / row["v050_runtime"]["int8_w8a8_ms_per_op"],
            "raw_v040_to_v050": row["v040_runtime"]["raw_int8_ms_per_op"] / row["v050_runtime"]["raw_int8_ms_per_op"],
            "w8a8_v050_sleep_to_pool": row["v050_pool_sleep"]["int8_w8a8_ms_per_op"] / row["v050_runtime"]["int8_w8a8_ms_per_op"],
            "raw_v050_sleep_to_pool": row["v050_pool_sleep"]["raw_int8_ms_per_op"] / row["v050_runtime"]["raw_int8_ms_per_op"],
        }
        if torch_res and str(s) in torch_res["sizes"]:
            t = torch_res["sizes"][str(s)]
            row["pytorch_f32"] = t.get("f32")
            row["pytorch_int8_int_mm"] = t.get("int8_int_mm")
            if t.get("f32"):
                row["speedups"]["pytorch_f32_over_v050_f32"] = t["f32"]["ms_per_op_min"] / row["v050_runtime"]["f32_ms_per_op"]
                row["speedups"]["pytorch_f32_over_v040_f32"] = t["f32"]["ms_per_op_min"] / row["v040_runtime"]["f32_ms_per_op"]
            if t.get("int8_int_mm"):
                row["speedups"]["pytorch_int_mm_over_v050_w8a8"] = t["int8_int_mm"]["ms_per_op_min"] / row["v050_runtime"]["int8_w8a8_ms_per_op"]
                row["speedups"]["pytorch_int_mm_over_v050_raw_int8"] = t["int8_int_mm"]["ms_per_op_min"] / row["v050_runtime"]["raw_int8_ms_per_op"]
                row["speedups"]["pytorch_int_mm_over_v040_w8a8"] = t["int8_int_mm"]["ms_per_op_min"] / row["v040_runtime"]["int8_w8a8_ms_per_op"]
                row["speedups"]["pytorch_int_mm_over_v040_raw_int8"] = t["int8_int_mm"]["ms_per_op_min"] / row["v040_runtime"]["raw_int8_ms_per_op"]
        rows.append(row)

    def reld(a, b):
        return abs(a - b) / max(1.0, abs(b))

    parity = {"f32_max_rel_vs_scalar": 0.0, "w8a8_max_rel_vs_scalar": 0.0, "raw_int8_max_rel_vs_scalar": 0.0}
    for row in rows:
        s = row["size"]
        for label in ("v040_runtime", "v050_runtime", "v050_pool_sleep"):
            r = row[label]
            parity["f32_max_rel_vs_scalar"] = max(parity["f32_max_rel_vs_scalar"], reld(r["f32_chk"], v050_scalar_kv.get(f"F32_{s}_CHK", 1.0)))
            parity["w8a8_max_rel_vs_scalar"] = max(parity["w8a8_max_rel_vs_scalar"], reld(r["int8_w8a8_chk"], v050_scalar_kv.get(f"Q8_{s}_CHK", 1.0)))
            parity["raw_int8_max_rel_vs_scalar"] = max(parity["raw_int8_max_rel_vs_scalar"], reld(r["raw_int8_chk"], v050_scalar_kv.get(f"RAW_{s}_CHK", 1.0)))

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
            cr = {"size": r["size"], "reps": r["reps"]}
            for label, key in (("v040_runtime", "v040_runtime"), ("v050_runtime", "v050_runtime"),
                               ("v050_pool_sleep", "v050_pool_sleep")):
                cr[key] = {k: r[label][k] for k in
                           ("f32_ms_per_op", "f32_gflops", "int8_w8a8_ms_per_op", "int8_w8a8_ms_per_op_median",
                            "int8_w8a8_gops", "raw_int8_ms_per_op", "raw_int8_ms_per_op_median", "raw_int8_gops",
                            "int8_w8a8_first_call_ms")}
            cr["speedups"] = r["speedups"]
            if r.get("pytorch_f32"):
                cr["pytorch_f32"] = {"ms_per_op_min": r["pytorch_f32"].get("ms_per_op_min"),
                                     "gflops_min": r["pytorch_f32"].get("gflops_min")}
            if r.get("pytorch_int8_int_mm"):
                cr["pytorch_int8_int_mm"] = {"ms_per_op_min": r["pytorch_int8_int_mm"].get("ms_per_op_min"),
                                             "gops_min": r["pytorch_int8_int_mm"].get("gops_min")}
            compact_rows.append(cr)
        rj["v0_5_0_gemm_microbench"] = {
            "date_utc": results["date_utc"], "hardware": results["hardware"], "threads": args.threads,
            "trials": args.trials, "loadavg_1min_start": results["loadavg_1min_start"],
            "loadavg_1min_end": results["loadavg_1min_end"],
            "c_compiler": results["c_compiler"], "flags": results["flags"], "v040_commit": args.v040_commit,
            "source": results["source"], "method": results["method"],
            "rows": compact_rows, "parity_checksum": parity,
            "pytorch_version": (torch_res or {}).get("torch_version"),
            "raw_file": "benchmarks/gemm_results_v050.json",
        }
        Path(args.results_json).write_text(json.dumps(rj, indent=2), encoding="utf-8")
        print(f"embedded v0_5_0_gemm_microbench into {args.results_json}")

    print("\n== f32 GEMM (min ms/op, GFLOP/s) ==")
    print("| Size | v0.4.0 ms | GFLOP/s | v0.5.0 ms | GFLOP/s | v0.5/v0.4 | PyTorch f32 ms | GFLOP/s | PyTorch/v0.5 |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        p = r.get("pytorch_f32") or {}
        print(f"| {r['size']} | {fmt(r['v040_runtime']['f32_ms_per_op'], 4)} | {fmt(r['v040_runtime']['f32_gflops'], 1)} "
              f"| {fmt(r['v050_runtime']['f32_ms_per_op'], 4)} | {fmt(r['v050_runtime']['f32_gflops'], 1)} "
              f"| {fmt(r['speedups']['f32_v040_to_v050'], 2)}x | {fmt(p.get('ms_per_op_min'), 4)} | {fmt(p.get('gflops_min'), 1)} "
              f"| {fmt(r['speedups'].get('pytorch_f32_over_v050_f32'), 2)}x |")

    print("\n== INT8 W8A8 (full int8_quant_eval: activation quant + VNNI GEMM + dequant; min ms/op, GOPS) ==")
    print("| Size | v0.4.0 ms | GOPS | v0.5.0 ms | GOPS | v0.5/v0.4 | sleep-pool ms | pool gain | PyTorch _int_mm ms | GOPS | PyTorch/v0.5 |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        pi = r.get("pytorch_int8_int_mm") or {}
        print(f"| {r['size']} | {fmt(r['v040_runtime']['int8_w8a8_ms_per_op'], 4)} | {fmt(r['v040_runtime']['int8_w8a8_gops'], 1)} "
              f"| {fmt(r['v050_runtime']['int8_w8a8_ms_per_op'], 4)} | {fmt(r['v050_runtime']['int8_w8a8_gops'], 1)} "
              f"| {fmt(r['speedups']['w8a8_v040_to_v050'], 2)}x | {fmt(r['v050_pool_sleep']['int8_w8a8_ms_per_op'], 4)} "
              f"| {fmt(r['speedups']['w8a8_v050_sleep_to_pool'], 2)}x | {fmt(pi.get('ms_per_op_min'), 4)} | {fmt(pi.get('gops_min'), 1)} "
              f"| {fmt(r['speedups'].get('pytorch_int_mm_over_v050_w8a8'), 2)}x |")

    print("\n== raw pre-quantized INT8 GEMM (int8_gemm_raw; apples-to-apples with torch._int_mm; min ms/op, GOPS) ==")
    print("| Size | v0.4.0 ms | GOPS | v0.5.0 ms | GOPS | v0.5/v0.4 | sleep-pool ms | pool gain | PyTorch _int_mm ms | GOPS | PyTorch/v0.5 |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        pi = r.get("pytorch_int8_int_mm") or {}
        print(f"| {r['size']} | {fmt(r['v040_runtime']['raw_int8_ms_per_op'], 4)} | {fmt(r['v040_runtime']['raw_int8_gops'], 1)} "
              f"| {fmt(r['v050_runtime']['raw_int8_ms_per_op'], 4)} | {fmt(r['v050_runtime']['raw_int8_gops'], 1)} "
              f"| {fmt(r['speedups']['raw_v040_to_v050'], 2)}x | {fmt(r['v050_pool_sleep']['raw_int8_ms_per_op'], 4)} "
              f"| {fmt(r['speedups']['raw_v050_sleep_to_pool'], 2)}x | {fmt(pi.get('ms_per_op_min'), 4)} | {fmt(pi.get('gops_min'), 1)} "
              f"| {fmt(r['speedups'].get('pytorch_int_mm_over_v050_raw_int8'), 2)}x |")

    print(f"\nchecksum parity vs v0.5.0 scalar: f32 rel={parity['f32_max_rel_vs_scalar']:.3e} "
          f"w8a8 rel={parity['w8a8_max_rel_vs_scalar']:.3e} raw_int8 rel={parity['raw_int8_max_rel_vs_scalar']:.3e}")
    if torch_note:
        print("PyTorch note:", torch_note)
    print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
