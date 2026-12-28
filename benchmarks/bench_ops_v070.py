#!/usr/bin/env python3
"""Honest v0.7.0 ops benchmark: v0.6.0 runtime vs v0.7.0 runtime.

Two benchmark sources are compiled twice with identical flags:

  v060_runtime : runtime/kerna.h from git commit 6ca7a61 (Kerna v0.6.0:
                 scalar sigmoid/silu/rmsnorm/swiglu expf paths; kerna_exp512
                 only inside softmax)
  v070_runtime : current runtime/kerna.h (Kerna v0.7.0: AVX-512 fast-exp
                 sigmoid/silu (fwd+bwd), AVX-512 RMSNorm (fwd+bwd), AVX-512
                 SwiGLU forward-only fused gate/up dots + 16-wide SwiGLU
                 backward)

  1) benchmarks/ops_microbench_v070.krn  (S = 64,128,256,512 rows x D=64)
     SIGMOID / SILU / SILU_STEP / SIGMOID_STEP / RMSNORM / RMSNORM_STEP /
     SWIGLU_FWD / SWIGLU_STEP  (min us/call, medians + every trial recorded)
  2) examples/kerna_arch_v5_gdn.krn  (full 1200-step training run on the
     hard mix_induction task) -> MS_PER_STEP / TRAIN_MS / F32_INFER_US /
     EVAL_CE / EVAL_ACC end-to-end.

Both binaries of each pair run interleaved (round-robin, order rotated per
trial) for --trials rounds. Host loadavg (1 min) is recorded per trial.

Usage:
  KERNAC_CC=/path/to/zig python3 benchmarks/bench_ops_v070.py --threads 4 --trials 7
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
V060_COMMIT = "6ca7a6159d082ff58af6a0ac87805374f6857609"

# v0.6.0 had no sigmoid()/silu() language builtins or standalone kernels. So the
# identical microbench C can be compiled against the v0.6.0 header, the v0.6.0
# benchmark copy gets these four scalar-reference wrappers appended (the same
# scalar loops that v0.7.0's KERNA_SIMD=scalar fallback runs, calling the
# v0.6.0 kerna_sigmoidf). rmsnorm/swiglu paths in the v0.6.0 header are
# untouched.
V060_COMPAT_SHIM = r'''

/* ---- v0.7.0 benchmark compat shim (NOT part of the v0.6.0 release) ---- */
static void kerna_sigmoid(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a) {
    (void)ctx;
    for (int i = 0; i < a->size; ++i) out->d[i] = kerna_sigmoidf(a->d[i]);
}
static void kerna_silu(KernaCtx *ctx, KernaTensor *out, const KernaTensor *a) {
    (void)ctx;
    for (int i = 0; i < a->size; ++i) {
        float x = a->d[i];
        out->d[i] = x * kerna_sigmoidf(x);
    }
}
static void kerna_grad_sigmoid(KernaTensor *dx, const KernaTensor *dy, const KernaTensor *x) {
    for (int i = 0; i < x->size; ++i) {
        float s = kerna_sigmoidf(x->d[i]);
        dx->d[i] += dy->d[i] * (s * (1.0f - s));
    }
}
static void kerna_grad_silu(KernaTensor *dx, const KernaTensor *dy, const KernaTensor *x) {
    for (int i = 0; i < x->size; ++i) {
        float xv = x->d[i];
        float s = kerna_sigmoidf(xv);
        float silu = xv * s;
        dx->d[i] += dy->d[i] * (s + silu * (1.0f - s));
    }
}
'''
SIZES = (64, 128, 256, 512)
FAMILIES = ("SIGMOID", "SILU", "SIGMOID_STEP", "SILU_STEP",
            "RMSNORM", "RMSNORM_STEP", "SWIGLU_FWD", "SWIGLU_STEP")
E2E_KEYS = ("MS_PER_STEP", "TRAIN_MS", "F32_INFER_US", "EVAL_CE", "EVAL_ACC",
            "INIT_CE", "TRAIN_CE_MEAN", "WATCHDOG_BAD", "STEPS_DONE", "SINK",
            "ARENA_PEAK_BYTES", "MAX_WEIGHT_ABS")
E2E_TIMING_KEYS = ("MS_PER_STEP", "TRAIN_MS", "F32_INFER_US")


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
    ap.add_argument("--v060-commit", default=V060_COMMIT)
    ap.add_argument("--json-out", default=str(ROOT / "benchmarks" / "ops_results_v070.json"))
    ap.add_argument("--results-json", default=str(ROOT / "benchmarks" / "results.json"))
    args = ap.parse_args()

    cc = find_compiler(args.cc)
    if cc is None:
        print("ERROR: no C compiler found", file=sys.stderr)
        return 2
    base_env = dict(os.environ)
    base_env["KERNAC_CC"] = cc
    base_env["KERNA_THREADS"] = str(args.threads)

    ops_src = ROOT / "benchmarks" / "ops_microbench_v070.krn"
    e2e_src = ROOT / "examples" / "kerna_arch_v5_gdn.krn"
    cflags = ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
              "-pthread", "-w"]

    with tempfile.TemporaryDirectory(prefix="kerna-ops70-") as td:
        td = Path(td)
        # ---- runtime header of v0.6.0 from git ----
        rt060 = td / "v060_runtime"
        rt060.mkdir()
        gs = subprocess.run(["git", "-C", str(ROOT), "show", f"{args.v060_commit}:runtime/kerna.h"],
                            capture_output=True, text=True)
        if gs.returncode != 0:
            print("could not read v0.6.0 runtime/kerna.h from git:", gs.stderr, file=sys.stderr)
            return 1
        (rt060 / "kerna.h").write_text(gs.stdout + V060_COMPAT_SHIM, encoding="utf-8")
        rt070 = td / "v070_runtime"
        rt070.mkdir()
        shutil.copy(ROOT / "runtime" / "kerna.h", rt070 / "kerna.h")

        def compile_pair(src, tag):
            """Emit C once; compile it against the v0.6.0 and v0.7.0 headers."""
            cpath = td / f"{tag}.c"
            rc, out, err, _ = run_proc([KERNAC, "build", str(src), "--emit-c", str(cpath), "--emit-only"],
                                       env=base_env)
            if rc != 0 or not cpath.exists():
                raise RuntimeError(f"emit-c failed for {src}: {err or out}")
            bins = {}
            for label, inc in (("v060", rt060), ("v070", rt070)):
                bpath = td / f"{tag}_{label}"
                cmd = compiler_cmd(cc) + cflags + ["-I", str(inc), str(cpath), "-o", str(bpath), "-lm"]
                rc, out, err, _ = run_proc(cmd, env=base_env)
                if rc != 0:
                    raise RuntimeError(f"compile {tag} {label} failed: {err or out}")
                bins[label] = bpath
            return bins

        try:
            ops_bins = compile_pair(ops_src, "ops")
            e2e_bins = compile_pair(e2e_src, "e2e")
        except RuntimeError as e:
            print(str(e), file=sys.stderr)
            return 1

        configs = {
            "ops_v060": (ops_bins["v060"], {}),
            "ops_v070": (ops_bins["v070"], {}),
            "e2e_v060": (e2e_bins["v060"], {}),
            "e2e_v070": (e2e_bins["v070"], {}),
        }
        raw_trials = {k: [] for k in configs}
        loads = []
        load_start = loadavg()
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

        # scalar fallback pass of the v0.7.0 ops binary (parity reference)
        scalar_kv = {}
        env = dict(base_env)
        env["KERNA_SIMD"] = "scalar"
        rc, out, err, _ = run_proc([str(ops_bins["v070"])], env=env)
        scalar_kv["ops_v070"] = parse_kv(out) if rc == 0 else {}
        load_end = loadavg()

    # ---- rows for the ops microbench ----
    rows = []
    for S in SIZES:
        row = {"S": S, "rows": S, "D": 64, "FF": 128, "metrics": {}}
        for fam in FAMILIES:
            key = f"{fam}_S{S}_US"
            vals = {}
            for label in ("ops_v060", "ops_v070"):
                xs = [tr[key] for tr in raw_trials[label] if key in tr]
                vals[label] = {"min": min(xs), "median": statistics.median(xs), "values": xs}
            row["metrics"][fam] = {
                "v060_min": vals["ops_v060"]["min"],
                "v060_median": vals["ops_v060"]["median"],
                "v070_min": vals["ops_v070"]["min"],
                "v070_median": vals["ops_v070"]["median"],
                "speedup_v060_over_v070": vals["ops_v060"]["min"] / vals["ops_v070"]["min"],
                "raw": vals,
            }
        rows.append(row)

    # ---- end-to-end summary (example arch_v5_gdn) ----
    e2e = {}
    for k in E2E_KEYS:
        vals = {}
        for label in ("e2e_v060", "e2e_v070"):
            xs = [tr[k] for tr in raw_trials[label] if k in tr]
            if not xs:
                continue
            vals[label] = {"min": min(xs), "median": statistics.median(xs), "values": xs}
        if "e2e_v060" in vals and "e2e_v070" in vals:
            ratio = None
            if k in E2E_TIMING_KEYS and vals["e2e_v070"]["min"] not in (0.0, None):
                ratio = vals["e2e_v060"]["min"] / vals["e2e_v070"]["min"]
            e2e[k] = {
                "v060_min": vals["e2e_v060"]["min"], "v060_median": vals["e2e_v060"]["median"],
                "v070_min": vals["e2e_v070"]["min"], "v070_median": vals["e2e_v070"]["median"],
                "speedup_v060_over_v070": ratio,
                "raw": vals,
            }
        elif vals:
            e2e[k] = {"raw": vals}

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
        "flags": " ".join(cflags) + " -lm",
        "v060_commit": args.v060_commit,
        "sources": {"ops_microbench": "benchmarks/ops_microbench_v070.krn",
                    "end_to_end": "examples/kerna_arch_v5_gdn.krn"},
        "method": (
            "Identical emitted C compiled against the v0.6.0 runtime header (git commit) and the "
            "v0.7.0 working-tree runtime header; both binaries run interleaved per trial (headline = "
            "min us/call over trials, medians recorded). Ops shapes: S rows x D=64, SwiGLU "
            "D=64 -> FF=128, S in {64,128,256,512}. SIGMOID/SILU/RMSNORM = isolated forward; "
            "*_STEP = forward + static reverse-mode backward of a mse_loss on that op; "
            "SWIGLU_FWD = forward-only swiglu(x,wg,wu) builtin (fused gate/up dots); "
            "SWIGLU_STEP = @grad swiglu fwd+bwd. v0.6.0 had no sigmoid()/silu() builtins, so the "
            "v0.6.0 header copy carries a 4-function scalar-reference shim (same scalar loops as "
            "v0.7.0's KERNA_SIMD=scalar fallback, calling v0.6.0 kerna_sigmoidf); its rmsnorm/swiglu "
            "kernels are the untouched v0.6.0 code. End-to-end = examples/kerna_arch_v5_gdn.krn: "
            "1200 AdamW steps on mix_induction (T=16, D=64, 3 GDN + 1 attn, SwiGLU FF=128, 2 RMSNorm "
            "per block); its in-program TRAIN_MS/MS_PER_STEP/F32_INFER_US are compared per trial."
        ),
        "sink_parity": {
            "ops_v060": raw_trials["ops_v060"][0].get("SINK"),
            "ops_v070": raw_trials["ops_v070"][0].get("SINK"),
            "ops_v070_scalar": scalar_kv["ops_v070"].get("SINK"),
            "ops_v060_vs_v070_abs_diff": abs((raw_trials["ops_v060"][0].get("SINK") or 0.0)
                                             - (raw_trials["ops_v070"][0].get("SINK") or 0.0)),
        },
        "rows": rows,
        "end_to_end": {
            "keys": e2e,
            "note": ("The v0.7.0 numeric path (fast-exp sigmoid/silu and float-vector RMSNorm) differs "
                     "from the v0.6.0 scalar libm path by ~1e-7 per op; over 1200 chaotic toy-training "
                     "steps the EVAL_CE/ACC trajectories can diverge while MS_PER_STEP is a timing ratio."),
        },
        "raw_trials": raw_trials,
    }
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(json.dumps(result, indent=2), encoding="utf-8")

    if args.results_json and Path(args.results_json).exists():
        rj = json.loads(Path(args.results_json).read_text(encoding="utf-8"))
        compact = []
        for r in rows:
            cr = {"S": r["S"], "D": 64, "FF": 128, "metrics": {}}
            for fam in FAMILIES:
                m = r["metrics"][fam]
                cr["metrics"][fam] = {
                    "v060_min": m["v060_min"], "v060_median": m["v060_median"],
                    "v070_min": m["v070_min"], "v070_median": m["v070_median"],
                    "speedup": m["speedup_v060_over_v070"],
                }
            compact.append(cr)
        e2e_compact = {}
        for k, v in e2e.items():
            if "v060_min" in v:
                e2e_compact[k] = {
                    "v060_min": v["v060_min"], "v060_median": v["v060_median"],
                    "v070_min": v["v070_min"], "v070_median": v["v070_median"],
                    "speedup": v["speedup_v060_over_v070"],
                }
            else:
                e2e_compact[k] = {kk: vv for kk, vv in v.items() if kk != "raw"}
        rj["v0_7_0_ops_microbench"] = {
            "date_utc": result["date_utc"], "hardware": result["hardware"], "threads": args.threads,
            "trials": args.trials, "loadavg_1min_start": result["loadavg_1min_start"],
            "loadavg_1min_end": result["loadavg_1min_end"], "c_compiler": result["c_compiler"],
            "flags": result["flags"], "v060_commit": args.v060_commit,
            "source": result["sources"]["ops_microbench"], "method": result["method"],
            "sink_parity": result["sink_parity"], "rows": compact,
            "end_to_end": {"source": result["sources"]["end_to_end"], "keys": e2e_compact},
            "raw_file": "benchmarks/ops_results_v070.json",
        }
        Path(args.results_json).write_text(json.dumps(rj, indent=2), encoding="utf-8")
        print(f"embedded v0_7_0_ops_microbench into {args.results_json}")

    print("\n== Kerna v0.6.0 vs v0.7.0 ops (min us/call) ==")
    print("| S | metric | v0.6.0 | v0.7.0 | speedup |")
    print("|---:|---|---:|---:|---:|")
    for r in rows:
        for fam in FAMILIES:
            m = r["metrics"][fam]
            print(f"| {r['S']} | {fam} | {m['v060_min']:.3f} | {m['v070_min']:.3f} | "
                  f"{m['speedup_v060_over_v070']:.2f}x |")
    print("\n== End-to-end examples/kerna_arch_v5_gdn.krn ==")
    for k, v in e2e.items():
        if "v060_min" in v:
            if k in E2E_TIMING_KEYS and v["speedup_v060_over_v070"] is not None:
                print(f"  {k:16s} v0.6.0 {v['v060_min']:.6g} -> v0.7.0 {v['v070_min']:.6g}  "
                      f"speedup {v['speedup_v060_over_v070']:.3f}x")
            else:
                print(f"  {k:16s} v0.6.0 {v['v060_min']:.6g} -> v0.7.0 {v['v070_min']:.6g}  "
                      f"(not a timing ratio)")
    print("\nSINK parity (ops):", result["sink_parity"])
    print(f"loadavg 1min: {load_start} -> {load_end}")
    print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
