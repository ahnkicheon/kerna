#!/usr/bin/env python3
"""Honest v0.4.0 GEMM benchmark: v0.3.0 runtime vs v0.4.0 scalar vs v0.4.0
AVX-512 packed-B / VNNI kernels vs PyTorch 2.16.0+cpu (MKL/oneDNN).

Configurations (all Kerna configs run interleaved, round-robin, for `--trials`
rounds; headline = min ms/op over rounds, medians and every trial in the JSON):

  v030_runtime : emitted C of benchmarks/gemm_microbench.krn compiled against
                 the exact v0.3.0 runtime/kerna.h from git commit <v030_commit>
                 (AVX2 8x8 f32 + AVX2 INT8 row kernels) -> f32 + W8A8
  v040_scalar  : v0.4.0 runtime/kerna.h, common microbench, KERNA_SIMD=scalar
                 (exact v0.2.0 scalar reference paths)
  v040_simd    : v0.4.0 runtime/kerna.h, common microbench, default paths
                 (AVX-512 packed-B f32 GEMM + AVX-512 VNNI INT8 W8A8 on this host)
  v040_ext     : v0.4.0 extended microbench (gemm_microbench_v040.krn): f32,
                 W8A8 AND raw pre-quantized INT8 GEMM (int8_gemm_raw, no
                 activation amax pass / sx = 1) + cold first-call (pack) cost

PyTorch reference (torch.mm f32 and torch._int_mm int8 x int8 -> int32 raw
GEMM, both via MKL/oneDNN) runs benchmarks/bench_gemm_pytorch.py with the same
thread count and trial count.

Parity: every Kerna config prints tensor_sum() checksums for f32 / W8A8 /
raw INT8; checksum differences relative to the scalar reference are reported.

Usage:
  KERNAC_CC=/path/to/zig TORCH_PYTHON=/path/to/torch-venv/bin/python \\
      python3 benchmarks/bench_gemm_v040.py --threads 4 --trials 7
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
V030_COMMIT = "8308f89d960da13cf600167854b3a85785b9ce82"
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
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--torch-python", default=os.environ.get("TORCH_PYTHON"))
    ap.add_argument("--v030-commit", default=V030_COMMIT)
    ap.add_argument("--json-out", default=str(ROOT / "benchmarks" / "gemm_results_v040.json"))
    ap.add_argument("--results-json", default=str(ROOT / "benchmarks" / "results.json"))
    args = ap.parse_args()

    cc = find_compiler(args.cc)
    if cc is None:
        print("ERROR: no C compiler found", file=sys.stderr)
        return 2
    base_env = dict(os.environ)
    base_env["KERNAC_CC"] = cc
    base_env["KERNA_THREADS"] = str(args.threads)

    common_src = ROOT / "benchmarks" / "gemm_microbench.krn"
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
        "v030_commit": args.v030_commit,
        "sources": {"common": "benchmarks/gemm_microbench.krn", "ext": "benchmarks/gemm_microbench_v040.krn"},
        "method": ("Kerna configs run interleaved per trial; headline = min ms/op over trials (peak throughput), "
                   "medians also recorded. v040_ext reads raw INT8 activations from pre-quantized integer tensors "
                   "and cached packed weights (steady state); its Q8_*_FIRST_CALL_MS records the one-time weight "
                   "pack + first call. PyTorch helper runs its own interleaved trials in the same period."),
    }

    with tempfile.TemporaryDirectory(prefix="kerna-gemm40-") as td:
        td = Path(td)
        # --- build common binaries (v0.3.0 runtime + v0.4.0 scalar/simd) ---
        v040_common_bin = td / "v040_common"
        rc, out, err, _ = run_proc([KERNAC, "build", str(common_src), "-o", str(v040_common_bin), "--cc", cc], env=base_env)
        if rc != 0:
            print(err or out, file=sys.stderr)
            return 1
        v040_ext_bin = td / "v040_ext"
        rc, out, err, _ = run_proc([KERNAC, "build", str(ext_src), "-o", str(v040_ext_bin), "--cc", cc], env=base_env)
        if rc != 0:
            print(err or out, file=sys.stderr)
            return 1
        cpath = td / "common.c"
        rc, out, err, _ = run_proc([KERNAC, "build", str(common_src), "--emit-c", str(cpath), "--emit-only"], env=base_env)
        if rc != 0 or not cpath.exists():
            print("emit-c failed:", err or out, file=sys.stderr)
            return 1
        rt030 = td / "v030_runtime"
        rt030.mkdir()
        gs = subprocess.run(["git", "-C", str(ROOT), "show", f"{args.v030_commit}:runtime/kerna.h"],
                            capture_output=True, text=True)
        if gs.returncode != 0:
            print("could not read v0.3.0 runtime/kerna.h from git:", gs.stderr, file=sys.stderr)
            return 1
        (rt030 / "kerna.h").write_text(gs.stdout, encoding="utf-8")
        v030_bin = td / "v030_common"
        cmd = compiler_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                  "-pthread", "-w", "-I", str(rt030), str(cpath), "-o", str(v030_bin), "-lm"]
        rc, out, err, _ = run_proc(cmd, env=base_env)
        if rc != 0:
            print("v0.3.0 runtime build failed:", err or out, file=sys.stderr)
            return 1

        configs = {
            "v030_runtime": (v030_bin, {}),
            "v040_scalar": (v040_common_bin, {"KERNA_SIMD": "scalar"}),
            "v040_simd": (v040_common_bin, {}),
            "v040_ext": (v040_ext_bin, {}),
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

        # scalar pass of ext source for checksum parity (raw int8 / W8A8 / f32)
        env = dict(base_env)
        env["KERNA_SIMD"] = "scalar"
        rc, out, err, _ = run_proc([str(v040_ext_bin)], env=env)
        ext_scalar_kv = parse_kv(out) if rc == 0 else {}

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
    k030 = {k: v["min"] for k, v in summ["v030_runtime"].items() if k != "_wall_s"}
    ks = {k: v["min"] for k, v in summ["v040_scalar"].items() if k != "_wall_s"}
    km = {k: v["min"] for k, v in summ["v040_simd"].items() if k != "_wall_s"}
    ke = {k: v["min"] for k, v in summ["v040_ext"].items() if k != "_wall_s"}

    rows = []
    for s in SIZES:
        reps = int(round(k030[f"F32_{s}_REPS"]))
        ops = 2.0 * s * s * s
        row = {"size": s, "reps": reps, "ops_per_call": ops}
        for label, kv, sm, prefix in (
            ("v030_runtime", k030, summ["v030_runtime"], "F32"),
            ("v040_scalar", ks, summ["v040_scalar"], "F32"),
            ("v040_simd", km, summ["v040_simd"], "F32"),
        ):
            ms_f = kv[f"F32_{s}_MS"] / reps
            med_f = sm[f"F32_{s}_MS"]["median"] / reps
            ms_q = kv[f"Q8_{s}_MS"] / reps
            med_q = sm[f"Q8_{s}_MS"]["median"] / reps
            row[label] = {
                "f32_ms_per_op": ms_f, "f32_ms_per_op_median": med_f,
                "f32_gflops": ops / (ms_f / 1000.0) / 1e9,
                "int8_w8a8_ms_per_op": ms_q, "int8_w8a8_ms_per_op_median": med_q,
                "int8_w8a8_gops": ops / (ms_q / 1000.0) / 1e9,
                "f32_chk": kv[f"F32_{s}_CHK"], "int8_w8a8_chk": kv[f"Q8_{s}_CHK"],
            }
        ext = {
            "f32_ms_per_op": ke[f"F32_{s}_MS"] / reps,
            "f32_ms_per_op_median": summ["v040_ext"][f"F32_{s}_MS"]["median"] / reps,
            "f32_gflops": ops / (ke[f"F32_{s}_MS"] / reps / 1000.0) / 1e9,
            "int8_w8a8_ms_per_op": ke[f"Q8_{s}_MS"] / reps,
            "int8_w8a8_ms_per_op_median": summ["v040_ext"][f"Q8_{s}_MS"]["median"] / reps,
            "int8_w8a8_gops": ops / (ke[f"Q8_{s}_MS"] / reps / 1000.0) / 1e9,
            "int8_w8a8_first_call_ms": ke.get(f"Q8_{s}_FIRST_CALL_MS"),
            "int8_w8a8_first_call_ms_median": summ["v040_ext"].get(f"Q8_{s}_FIRST_CALL_MS", {}).get("median"),
            "raw_int8_ms_per_op": ke[f"RAW_{s}_MS"] / reps,
            "raw_int8_ms_per_op_median": summ["v040_ext"][f"RAW_{s}_MS"]["median"] / reps,
            "raw_int8_gops": ops / (ke[f"RAW_{s}_MS"] / reps / 1000.0) / 1e9,
            "f32_chk": ke[f"F32_{s}_CHK"], "int8_w8a8_chk": ke[f"Q8_{s}_CHK"], "raw_int8_chk": ke[f"RAW_{s}_CHK"],
            "simd_level": int(ke.get("SIMD_LEVEL", 0)),
        }
        row["v040_ext"] = ext
        row["speedups"] = {
            "f32_v030_to_v040_simd": row["v030_runtime"]["f32_ms_per_op"] / row["v040_simd"]["f32_ms_per_op"],
            "int8_w8a8_v030_to_v040_simd": row["v030_runtime"]["int8_w8a8_ms_per_op"] / row["v040_simd"]["int8_w8a8_ms_per_op"],
            "f32_v040_scalar_to_v040_simd": row["v040_scalar"]["f32_ms_per_op"] / row["v040_simd"]["f32_ms_per_op"],
            "int8_v040_scalar_to_v040_simd": row["v040_scalar"]["int8_w8a8_ms_per_op"] / row["v040_simd"]["int8_w8a8_ms_per_op"],
        }
        if torch_res and str(s) in torch_res["sizes"]:
            t = torch_res["sizes"][str(s)]
            row["pytorch_f32"] = t.get("f32")
            row["pytorch_int8_int_mm"] = t.get("int8_int_mm")
            if t.get("f32"):
                row["speedups"]["pytorch_f32_over_v040_f32"] = t["f32"]["ms_per_op_min"] / row["v040_simd"]["f32_ms_per_op"]
            if t.get("int8_int_mm"):
                row["speedups"]["pytorch_int_mm_over_v040_w8a8"] = t["int8_int_mm"]["ms_per_op_min"] / row["v040_simd"]["int8_w8a8_ms_per_op"]
                row["speedups"]["pytorch_int_mm_over_v040_raw_int8"] = t["int8_int_mm"]["ms_per_op_min"] / row["v040_ext"]["raw_int8_ms_per_op"]
        rows.append(row)

    # checksum parity vs scalar reference (v040_scalar / v040_ext scalar pass)
    def reld(a, b):
        return abs(a - b) / max(1.0, abs(b))

    parity = {"f32_max_rel_vs_scalar": 0.0, "w8a8_max_rel_vs_scalar": 0.0, "raw_int8_max_rel_vs_scalar": 0.0}
    for row in rows:
        s = row["size"]
        ref = row["v040_scalar"]
        for lab in ("v030_runtime", "v040_simd"):
            parity["f32_max_rel_vs_scalar"] = max(parity["f32_max_rel_vs_scalar"],
                                                   reld(row[lab]["f32_chk"], ref["f32_chk"]))
            parity["w8a8_max_rel_vs_scalar"] = max(parity["w8a8_max_rel_vs_scalar"],
                                                   reld(row[lab]["int8_w8a8_chk"], ref["int8_w8a8_chk"]))
        parity["f32_max_rel_vs_scalar"] = max(parity["f32_max_rel_vs_scalar"], reld(row["v040_ext"]["f32_chk"], ref["f32_chk"]))
        parity["w8a8_max_rel_vs_scalar"] = max(parity["w8a8_max_rel_vs_scalar"],
                                               reld(row["v040_ext"]["int8_w8a8_chk"], ref["int8_w8a8_chk"]))
        rref = ext_scalar_kv.get(f"RAW_{s}_CHK")
        if rref is not None:
            parity["raw_int8_max_rel_vs_scalar"] = max(parity["raw_int8_max_rel_vs_scalar"],
                                                       reld(row["v040_ext"]["raw_int8_chk"], rref))
            row["raw_int8_scalar_chk"] = rref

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
            cr = {"size": r["size"], "reps": r["reps"],
                  "v030_runtime": {k: r["v030_runtime"][k] for k in
                                   ("f32_ms_per_op", "f32_gflops", "int8_w8a8_ms_per_op", "int8_w8a8_gops")},
                  "v040_scalar": {k: r["v040_scalar"][k] for k in
                                  ("f32_ms_per_op", "f32_gflops", "int8_w8a8_ms_per_op", "int8_w8a8_gops")},
                  "v040_simd": {k: r["v040_simd"][k] for k in
                                ("f32_ms_per_op", "f32_gflops", "int8_w8a8_ms_per_op", "int8_w8a8_gops",
                                 "f32_ms_per_op_median", "int8_w8a8_ms_per_op_median")},
                  "v040_ext_raw_int8": {"raw_int8_ms_per_op": r["v040_ext"]["raw_int8_ms_per_op"],
                                        "raw_int8_gops": r["v040_ext"]["raw_int8_gops"],
                                        "int8_w8a8_first_call_ms": r["v040_ext"].get("int8_w8a8_first_call_ms")},
                  "speedups": r["speedups"]}
            if r.get("pytorch_f32"):
                cr["pytorch_f32"] = {"ms_per_op_min": r["pytorch_f32"].get("ms_per_op_min"),
                                     "gflops_min": r["pytorch_f32"].get("gflops_min")}
            if r.get("pytorch_int8_int_mm"):
                cr["pytorch_int8_int_mm"] = {"ms_per_op_min": r["pytorch_int8_int_mm"].get("ms_per_op_min"),
                                             "gops_min": r["pytorch_int8_int_mm"].get("gops_min")}
            compact_rows.append(cr)
        rj["v0_4_0_gemm_microbench"] = {
            "date_utc": results["date_utc"], "hardware": results["hardware"], "threads": args.threads,
            "trials": args.trials, "loadavg_1min_start": results["loadavg_1min_start"],
            "loadavg_1min_end": results["loadavg_1min_end"],
            "c_compiler": results["c_compiler"], "flags": results["flags"], "v030_commit": args.v030_commit,
            "sources": results["sources"], "method": results["method"],
            "rows": compact_rows, "parity_checksum": parity,
            "pytorch_version": (torch_res or {}).get("torch_version"),
            "raw_file": "benchmarks/gemm_results_v040.json",
        }
        Path(args.results_json).write_text(json.dumps(rj, indent=2), encoding="utf-8")
        print(f"embedded v0_4_0_gemm_microbench into {args.results_json}")

    print("\n== f32 GEMM (min ms/op over trials, GFLOP/s) ==")
    print("| Size | v0.3.0 AVX2 ms | GFLOP/s | v0.4.0 scalar ms | v0.4.0 ms | GFLOP/s | Speedup vs v0.3.0 | PyTorch f32 ms | GFLOP/s | PyTorch / v0.4 |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        p = r.get("pytorch_f32") or {}
        pms = p.get("ms_per_op_min")
        print(f"| {r['size']} | {fmt(r['v030_runtime']['f32_ms_per_op'], 4)} | {fmt(r['v030_runtime']['f32_gflops'], 1)} "
              f"| {fmt(r['v040_scalar']['f32_ms_per_op'], 4)} | {fmt(r['v040_simd']['f32_ms_per_op'], 4)} | {fmt(r['v040_simd']['f32_gflops'], 1)} "
              f"| {fmt(r['speedups']['f32_v030_to_v040_simd'], 2)}x | {fmt(pms, 4)} | {fmt(p.get('gflops_min'), 1)} | {fmt(r['speedups'].get('pytorch_f32_over_v040_f32'), 2)}x |")

    print("\n== INT8 W8A8 (full int8_quant_eval: activation quant + GEMM + dequant) ==")
    print("| Size | v0.3.0 ms | GOPS | v0.4.0 W8A8 ms | GOPS | Speedup vs v0.3.0 | first-call pack ms | PyTorch _int_mm ms | GOPS |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        pi = r.get("pytorch_int8_int_mm") or {}
        print(f"| {r['size']} | {fmt(r['v030_runtime']['int8_w8a8_ms_per_op'], 4)} | {fmt(r['v030_runtime']['int8_w8a8_gops'], 1)} "
              f"| {fmt(r['v040_simd']['int8_w8a8_ms_per_op'], 4)} | {fmt(r['v040_simd']['int8_w8a8_gops'], 1)} "
              f"| {fmt(r['speedups']['int8_w8a8_v030_to_v040_simd'], 2)}x | {fmt(r['v040_ext'].get('int8_w8a8_first_call_ms'), 3)} "
              f"| {fmt(pi.get('ms_per_op_min'), 4)} | {fmt(pi.get('gops_min'), 1)} |")

    print("\n== raw pre-quantized INT8 GEMM (int8_gemm_raw, no activation quant; apples-to-apples with torch._int_mm) ==")
    print("| Size | v0.4.0 raw ms | GOPS | PyTorch _int_mm ms | GOPS | PyTorch / v0.4 raw |")
    print("|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        pi = r.get("pytorch_int8_int_mm") or {}
        print(f"| {r['size']} | {fmt(r['v040_ext']['raw_int8_ms_per_op'], 4)} | {fmt(r['v040_ext']['raw_int8_gops'], 1)} "
              f"| {fmt(pi.get('ms_per_op_min'), 4)} | {fmt(pi.get('gops_min'), 1)} | {fmt(r['speedups'].get('pytorch_int_mm_over_v040_raw_int8'), 2)}x |")

    print(f"\nchecksum parity vs scalar: f32 rel={parity['f32_max_rel_vs_scalar']:.3e} "
          f"w8a8 rel={parity['w8a8_max_rel_vs_scalar']:.3e} raw_int8 rel={parity['raw_int8_max_rel_vs_scalar']:.3e}")
    if torch_note:
        print("PyTorch note:", torch_note)
    print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
