#!/usr/bin/env python3
"""Kerna v0.5.0 GDN vs full RoPE attention benchmark driver.

Builds benchmarks/gdn_microbench.krn with the current runtime, runs it
`--trials` times (headline = min microseconds per call, medians recorded), runs
the PyTorch reference (benchmarks/bench_gdn_pytorch.py: naive Python-loop GDN
scan and full RoPE attention, forward and forward+backward), and writes
benchmarks/gdn_results_v050.json (also embedded into benchmarks/results.json).

Kerna metrics per T in {64, 128, 256, 512} (D=64, H=4, dh=16):
  gdn_scan_us   isolated fused gdn_scan forward
  gdn_fwd_us    full GDN sublayer forward (projections + gdn_scan + out proj)
  gdn_step_us   full GDN sublayer train step (forward + static autodiff backward)
  attn_fwd_us   full RoPE attention sublayer forward
  attn_step_us  full RoPE attention sublayer train step

KV bytes: GDN delta-rule state = H*dh*dh*4 = 4,096 B per layer (constant in T);
full attention K/V cache = 2*T*D*4 B per layer.

Usage:
  KERNAC_CC=/path/to/zig TORCH_PYTHON=/path/to/torch-venv/bin/python \\
      python3 benchmarks/bench_gdn_v050.py --threads 4 --trials 7
"""

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNAC = str(ROOT / "kernac")
SIZES = (64, 128, 256, 512)
METRICS = ("gdn_scan_us", "gdn_fwd_us", "gdn_step_us", "attn_fwd_us", "attn_step_us")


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
    ap.add_argument("--torch-trials", type=int, default=5)
    ap.add_argument("--torch-python", default=os.environ.get("TORCH_PYTHON"))
    ap.add_argument("--json-out", default=str(ROOT / "benchmarks" / "gdn_results_v050.json"))
    ap.add_argument("--results-json", default=str(ROOT / "benchmarks" / "results.json"))
    args = ap.parse_args()

    cc = find_compiler(args.cc)
    if cc is None:
        print("ERROR: no C compiler found", file=sys.stderr)
        return 2
    base_env = dict(os.environ)
    base_env["KERNAC_CC"] = cc
    base_env["KERNA_THREADS"] = str(args.threads)

    src = ROOT / "benchmarks" / "gdn_microbench.krn"
    with time_limit_dir() as td:
        binary = td / "gdn_microbench"
        rc, out, err, _ = run_proc([KERNAC, "build", str(src), "-o", str(binary), "--cc", cc], env=base_env)
        if rc != 0:
            print(err or out, file=sys.stderr)
            return 1

        trials = {m: {T: [] for T in SIZES} for m in METRICS}
        raw_runs = []
        kv = {}
        for t in range(args.trials):
            rc, out, err, wall = run_proc([str(binary)], env=base_env)
            if rc != 0:
                print(f"kerna microbench failed: {err[-500:]}", file=sys.stderr)
                return 1
            parsed = parse_kv(out)
            raw_runs.append(parsed)
            for m in METRICS:
                for T in SIZES:
                    trials[m][T].append(parsed[f"{m[:-3].upper()}_T{T}_US"])
            kv = parsed
            print(f"  kerna trial {t + 1}/{args.trials} done (load1={loadavg()})")

    # ---- PyTorch reference ----
    torch_res = None
    torch_note = None
    torch_py = args.torch_python
    if torch_py:
        chk = subprocess.run([torch_py, "-c", "import torch"], capture_output=True, text=True)
        if chk.returncode == 0:
            rc, out, err, _ = run_proc([torch_py, str(ROOT / "benchmarks" / "bench_gdn_pytorch.py"),
                                        "--threads", str(args.threads), "--trials", str(args.torch_trials)])
            lines = [ln for ln in out.splitlines() if ln.strip().startswith("{")]
            if rc == 0 and lines:
                torch_res = json.loads(lines[-1])
            else:
                torch_note = (err or out)[-800:]
        else:
            torch_note = f"torch not importable in {torch_py}"
    else:
        torch_note = "no torch python given (set TORCH_PYTHON)"

    gdn_state = int(round(kv.get("KV_GDN_STATE_BYTES", 4096)))
    rows = []
    for T in SIZES:
        attn_kv = int(round(kv.get(f"KV_ATTN_T{T}_BYTES", 2 * T * 64 * 4)))
        row = {"T": T, "gdn_state_bytes_per_layer": gdn_state, "attn_kv_bytes_per_layer": attn_kv,
               "kv_saved_pct": round((1.0 - gdn_state / attn_kv) * 100.0, 2)}
        for m in METRICS:
            vals = trials[m][T]
            row[m] = {"min": min(vals), "median": statistics.median(vals), "values": vals}
        row["kerna_step_over_attn_step"] = row["gdn_step_us"]["min"] / row["attn_step_us"]["min"]
        row["kerna_fwd_over_attn_fwd"] = row["gdn_fwd_us"]["min"] / row["attn_fwd_us"]["min"]
        row["attn_kv_over_gdn_state"] = attn_kv / gdn_state
        if torch_res and str(T) in torch_res["sizes"]:
            te = torch_res["sizes"][str(T)]
            row["pytorch"] = te
            row["speedups"] = {
                "torch_naive_scan_fwd_over_kerna_gdn_scan": te["gdn_scan_fwd_us"]["min"] / row["gdn_scan_us"]["min"],
                "torch_gdn_fwd_over_kerna_gdn_fwd": te["gdn_fwd_us"]["min"] / row["gdn_fwd_us"]["min"],
                "torch_gdn_step_over_kerna_gdn_step": te["gdn_step_us"]["min"] / row["gdn_step_us"]["min"],
                "torch_attn_fwd_over_kerna_attn_fwd": te["attn_fwd_us"]["min"] / row["attn_fwd_us"]["min"],
                "torch_attn_step_over_kerna_attn_step": te["attn_step_us"]["min"] / row["attn_step_us"]["min"],
            }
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
        "torch_trials": args.torch_trials,
        "loadavg_1min_end": loadavg(),
        "c_compiler": Path(cc).name,
        "flags": "-std=c11 -O3 -funroll-loops -march=native -ffast-math -pthread -lm",
        "source": "benchmarks/gdn_microbench.krn",
        "pytorch_source": "benchmarks/bench_gdn_pytorch.py",
        "method": ("Kerna config built once and run interleaved across trials (headline = min us/call, medians recorded). "
                   "All shapes D=64, H=4, dh=16, batch=one sequence T in {64,128,256,512}. PyTorch reference runs "
                   "its own trials in the same session window (naive Python-loop scan as in arch-lab M4, and full "
                   "RoPE attention). KV bytes are analytic per layer: GDN state H*dh*dh*4 constant in T; full attention "
                   "K/V cache 2*T*D*4."),
        "kv_bytes": {
            "gdn_state_per_layer": gdn_state,
            "attn_kv_per_layer": {str(T): int(round(kv.get(f"KV_ATTN_T{T}_BYTES", 2 * T * 64 * 4))) for T in SIZES},
        },
        "rows": rows,
        "pytorch": torch_res,
        "pytorch_note": torch_note,
        "raw_kerna_runs": raw_runs,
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
                cr[m] = {"min": r[m]["min"], "median": r[m]["median"]}
            cr["kerna_step_over_attn_step"] = r["kerna_step_over_attn_step"]
            cr["kerna_fwd_over_attn_fwd"] = r["kerna_fwd_over_attn_fwd"]
            if "pytorch" in r:
                cr["pytorch"] = {k: {"min": v["min"], "median": v["median"]}
                                 for k, v in r["pytorch"].items()}
                cr["speedups"] = r["speedups"]
            compact.append(cr)
        rj["v0_5_0_gdn_microbench"] = {
            "date_utc": result["date_utc"], "hardware": result["hardware"], "threads": args.threads,
            "trials": args.trials, "loadavg_1min_end": result["loadavg_1min_end"],
            "c_compiler": result["c_compiler"], "flags": result["flags"],
            "source": result["source"], "pytorch_source": result["pytorch_source"],
            "method": result["method"], "kv_bytes": result["kv_bytes"], "rows": compact,
            "torch_version": (torch_res or {}).get("torch_version"),
            "raw_file": "benchmarks/gdn_results_v050.json",
        }
        Path(args.results_json).write_text(json.dumps(rj, indent=2), encoding="utf-8")
        print(f"embedded v0_5_0_gdn_microbench into {args.results_json}")

    print("\n== Kerna v0.5.0 gdn_scan vs full RoPE attention (min us/call) ==")
    print("| T | GDN scan | GDN fwd | GDN step | ATTN fwd | ATTN step | GDN/ATTN step | GDN state B | ATTN KV B | KV saved |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['T']} | {r['gdn_scan_us']['min']:.1f} | {r['gdn_fwd_us']['min']:.1f} | {r['gdn_step_us']['min']:.1f} "
              f"| {r['attn_fwd_us']['min']:.1f} | {r['attn_step_us']['min']:.1f} | {r['kerna_step_over_attn_step']:.2f}x "
              f"| {r['gdn_state_bytes_per_layer']:,} | {r['attn_kv_bytes_per_layer']:,} | -{r['kv_saved_pct']:.1f}% |")
    if torch_res:
        print("\n== vs PyTorch reference (min us/call; naive Python-loop scan) ==")
        print("| T | torch scan fwd | torch GDN step | torch ATTN step | Kerna scan speedup | Kerna GDN step speedup | Kerna ATTN step |")
        print("|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            s = r["speedups"]
            print(f"| {r['T']} | {r['pytorch']['gdn_scan_fwd_us']['min']:.1f} | {r['pytorch']['gdn_step_us']['min']:.1f} "
                  f"| {r['pytorch']['attn_step_us']['min']:.1f} | {s['torch_naive_scan_fwd_over_kerna_gdn_scan']:.1f}x "
                  f"| {s['torch_gdn_step_over_kerna_gdn_step']:.1f}x | {r['pytorch']['attn_step_us']['min'] / r['attn_step_us']['min']:.2f}x |")
    if torch_note:
        print("PyTorch note:", torch_note)
    print(f"wrote {args.json_out}")
    return 0


class time_limit_dir:
    """Tiny helper: a temp dir for the built binary."""
    def __enter__(self):
        import tempfile
        self._td = tempfile.TemporaryDirectory(prefix="kerna-gdn-")
        return Path(self._td.name)

    def __exit__(self, *a):
        self._td.cleanup()


if __name__ == "__main__":
    sys.exit(main())
