#!/usr/bin/env python3
"""Honest head-to-head CPU benchmarks: Kerna vs PyTorch Eager (and torch.compile if usable).

Measures:
  - minimal binary size and cold-start latency (Kerna native vs `import torch`)
  - end-to-end training wall time and unbiased loop ms/step for 4 models
  - peak RSS via wait4(2) rusage (KiB -> MiB)
  - exact raw trial values saved to benchmarks/results.json

Run:
  KERNAC_CC=/path/to/zig python3 benchmarks/run_benchmarks.py \
      --torch-python /path/to/torch/venv/bin/python --threads 4
"""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNAC = str(ROOT / "kernac")
CASES = ["mlp_b32", "mlp_b64", "block_b16_d128", "block_b32_d256"]


def wait4_run(cmd, env=None):
    """Run subprocess, return (rc, stdout, stderr, wall_ms, peak_rss_mb)."""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        t0 = time.perf_counter()
        p = subprocess.Popen(cmd, stdout=out, stderr=err, env=env)
        _pid, status, ru = os.wait4(p.pid, 0)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        p.returncode = os.waitstatus_to_exitcode(status)
        out.seek(0); err.seek(0)
        stdout = out.read().decode("utf-8", errors="replace")
        stderr = err.read().decode("utf-8", errors="replace")
        return p.returncode, stdout, stderr, wall_ms, ru.ru_maxrss / 1024.0


def parse_kerna(text):
    out = {}
    for line in text.splitlines():
        if "=" in line and not line.startswith("STEP "):
            k, v = line.split("=", 1)
            try:
                out[k.strip()] = float(v.strip())
            except ValueError:
                pass
    return out


def median(xs):
    s = sorted(xs)
    return s[len(s) // 2]


def hardware_info():
    model = "unknown"
    flags = ""
    try:
        txt = Path("/proc/cpuinfo").read_text()
        m = re.search(r"model name\s*:\s*(.+)", txt)
        if m:
            model = m.group(1).strip()
        f = re.search(r"flags\s*:\s*(.+)", txt)
        if f:
            flags = f.group(1).strip()
    except Exception:
        pass
    interesting = [x for x in ["avx2", "avx512f", "avx512vl", "fma", "sse4_2"] if x in flags.split()]
    return {
        "cpu_model": model,
        "logical_cpus": os.cpu_count(),
        "simd_flags": interesting,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--torch-python", default=os.environ.get("TORCH_PYTHON"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--cases", nargs="*", default=CASES)
    ap.add_argument("--json-out", default=str(ROOT / "benchmarks" / "results.json"))
    args = ap.parse_args()

    if not args.torch_python:
        print("ERROR: --torch-python (or TORCH_PYTHON) is required", file=sys.stderr)
        return 2
    torch_py = args.torch_python
    chk = subprocess.run([torch_py, "-c", "import torch; print(torch.__version__)"],
                         capture_output=True, text=True)
    if chk.returncode != 0:
        print("ERROR: torch python failed:", chk.stderr, file=sys.stderr)
        return 2
    torch_version = chk.stdout.strip().splitlines()[-1]
    cc_ver = "unknown"
    try:
        cpath = args.cc or os.environ.get("KERNAC_CC") or "gcc"
        cv = subprocess.run([cpath, "version"], capture_output=True, text=True)
        cc_ver = (cv.stdout or cv.stderr).strip().splitlines()[0]
    except Exception:
        pass

    base_env = dict(os.environ)
    if args.cc:
        base_env["KERNAC_CC"] = args.cc
    base_env["KERNA_THREADS"] = str(args.threads)
    torch_env = dict(base_env)
    torch_env["OMP_NUM_THREADS"] = str(args.threads)
    torch_env["MKL_NUM_THREADS"] = str(args.threads)
    torch_env["OPENBLAS_NUM_THREADS"] = str(args.threads)
    torch_env["KERNA_THREADS"] = str(args.threads)

    results = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": hardware_info(),
        "threads": args.threads,
        "c_compiler": cc_ver,
        "c_compiler_path": (Path(args.cc).name if args.cc else (Path(base_env["KERNAC_CC"]).name if base_env.get("KERNAC_CC") else "auto")),
        "kerna_flags": "-std=c11 -O3 -funroll-loops -march=native -ffast-math -pthread -lm",
        "torch": {"version": torch_version, "python": Path(torch_py).name},
        "trials": args.trials,
        "cold_start": {},
        "cases": {},
        "torch_compile": {},
    }

    with tempfile.TemporaryDirectory(prefix="kerna-bench-") as td:
        td = Path(td)

        # ---- cold start + binary size ----
        print("== cold start & binary size ==")
        cs_src = ROOT / "benchmarks" / "coldstart.krn"
        cs_bin = td / "coldstart"
        cmd = [KERNAC, "build", str(cs_src), "-o", str(cs_bin)]
        if args.cc:
            cmd += ["--cc", args.cc]
        b = subprocess.run(cmd, capture_output=True, text=True, env=base_env)
        if b.returncode != 0:
            print(b.stderr); return 1
        times = []
        for _ in range(15):
            rc, _o, _e, wall, rss = wait4_run([str(cs_bin)], env=base_env)
            if rc != 0:
                print("coldstart binary failed"); return 1
            times.append(wall)
        kerna_cs = {"binary_bytes": cs_bin.stat().st_size, "runs_ms": times, "median_ms": median(times)}
        py_times = []
        for _ in range(7):
            rc, _o, _e, wall, rss = wait4_run([torch_py, "-c", "import torch"], env=torch_env)
            if rc == 0:
                py_times.append(wall)
        py_import = {"runs_ms": py_times, "median_ms": median(py_times) if py_times else None}
        py_bare = []
        for _ in range(7):
            rc, _o, _e, wall, rss = wait4_run([torch_py, "-c", "pass"], env=torch_env)
            if rc == 0:
                py_bare.append(wall)
        results["cold_start"] = {
            "kerna_minimal_binary": kerna_cs,
            "pytorch_import_torch": py_import,
            "bare_python_startup": {"runs_ms": py_bare, "median_ms": median(py_bare) if py_bare else None},
        }
        print(f"Kerna minimal binary: {cs_bin.stat().st_size} bytes, median cold start {median(times):.2f} ms")
        print(f"PyTorch 'import torch': median {median(py_times):.1f} ms")
        print(f"bare python startup: median {median(py_bare):.1f} ms")

        # ---- model cases ----
        for case in args.cases:
            print(f"\n== {case} ==")
            src = ROOT / "benchmarks" / f"{case}.krn"
            binpath = td / case
            cmd = [KERNAC, "build", str(src), "-o", str(binpath)]
            if args.cc:
                cmd += ["--cc", args.cc]
            b = subprocess.run(cmd, capture_output=True, text=True, env=base_env)
            if b.returncode != 0:
                print(b.stderr); return 1
            k_trials = []
            for _ in range(args.trials):
                rc, stdout, stderr, wall, rss = wait4_run([str(binpath)], env=base_env)
                if rc != 0:
                    print("kerna run failed", stderr); return 1
                kv = parse_kerna(stdout)
                k_trials.append({"loop_ms": kv.get("LOOP_MS"), "ms_per_step": kv.get("MS_PER_STEP"),
                                 "process_wall_ms": wall, "peak_rss_mb": rss,
                                 "steps": int(kv.get("STEPS", 0)),
                                 "initial_loss": kv.get("INITIAL_LOSS"), "final_loss": kv.get("FINAL_LOSS")})
            k_med_ms = median([t["ms_per_step"] for t in k_trials])
            k_med_wall = median([t["process_wall_ms"] for t in k_trials])
            k_rss = max(t["peak_rss_mb"] for t in k_trials)
            k_steps = k_trials[0]["steps"]

            # PyTorch eager: multi-trial process for median loop timing + RSS.
            pyp = subprocess.run([torch_py, str(ROOT / "benchmarks" / "bench_pytorch.py"),
                                  "--case", case, "--threads", str(args.threads),
                                  "--trials", str(args.trials)],
                                 capture_output=True, text=True, env=torch_env)
            if pyp.returncode != 0:
                print("pytorch bench failed", pyp.stderr); return 1
            py_json = json.loads([ln for ln in pyp.stdout.splitlines() if ln.strip().startswith("{")][-1])
            # Separate one-shot end-to-end subprocess wall + RSS for eager.
            rc, stdout, stderr, py_wall, py_rss = wait4_run(
                [torch_py, str(ROOT / "benchmarks" / "bench_pytorch.py"),
                 "--case", case, "--threads", str(args.threads),
                 "--trials", "1", "--warmup", "0"], env=torch_env)
            if rc != 0:
                print("pytorch e2e failed", stderr); return 1
            py_e2e = json.loads([ln for ln in stdout.splitlines() if ln.strip().startswith("{")][-1])
            # Also single in-process trial wall for comparison
            p_med_ms = py_json["ms_per_step_median"]
            py_rss_mb = py_rss

            results["cases"][case] = {
                "steps": k_steps,
                "kerna": {
                    "binary_bytes": binpath.stat().st_size,
                    "trials": k_trials,
                    "ms_per_step_median": k_med_ms,
                    "ms_per_step_min": min(t["ms_per_step"] for t in k_trials),
                    "process_wall_median_ms": k_med_wall,
                    "peak_rss_mb": k_rss,
                    "initial_loss": k_trials[-1]["initial_loss"],
                    "final_loss": k_trials[-1]["final_loss"],
                },
                "pytorch_eager": {
                    "trials_ms": py_json["trials_ms"],
                    "ms_per_step_median": p_med_ms,
                    "ms_per_step_min": py_json["ms_per_step_min"],
                    "e2e_process_wall_ms": py_wall,
                    "e2e_peak_rss_mb": py_rss_mb,
                    "initial_loss": py_json["initial_loss"],
                    "final_loss": py_json["final_loss"],
                },
                "speedup_pytorch_over_kerna": p_med_ms / k_med_ms,
            }
            print(f"Kerna   : {k_med_ms:.4f} ms/step (median of {args.trials}), e2e {k_med_wall:.1f} ms, RSS {k_rss:.1f} MB, binary {binpath.stat().st_size} B")
            print(f"PyTorch : {p_med_ms:.4f} ms/step (median of {args.trials}), e2e {py_wall:.1f} ms, RSS {py_rss_mb:.1f} MB, torch {torch_version}")
            print(f"speedup (PyTorch/Kerna): {p_med_ms / k_med_ms:.2f}x")

            # torch.compile attempt (likely fails without g++/Triton toolchain on this host).
            if case not in results["torch_compile"]:
                try:
                    cp = subprocess.run(
                        [torch_py, str(ROOT / "benchmarks" / "bench_pytorch.py"),
                         "--case", case, "--threads", str(args.threads),
                         "--trials", "1", "--warmup", "3", "--compile"],
                        capture_output=True, text=True, env=torch_env, timeout=180)
                    payload = None
                    for ln in cp.stdout.splitlines():
                        if ln.strip().startswith("{"):
                            payload = json.loads(ln.strip())
                    if cp.returncode == 0 and payload and "ms_per_step_median" in payload:
                        results["torch_compile"][case] = {
                            "status": "measured",
                            "ms_per_step_median": payload["ms_per_step_median"],
                            "initial_loss": payload.get("initial_loss"),
                            "final_loss": payload.get("final_loss"),
                        }
                        print(f"torch.compile: {payload['ms_per_step_median']:.4f} ms/step")
                    else:
                        err = (payload or {}).get("error") or (cp.stderr.strip().splitlines()[-1] if cp.stderr.strip() else f"exit {cp.returncode}")
                        results["torch_compile"][case] = {"status": "unavailable", "error": err[:800]}
                        print(f"torch.compile unavailable: {err[:200]}")
                except subprocess.TimeoutExpired:
                    results["torch_compile"][case] = {"status": "unavailable", "error": "timeout after 180s"}
                    print("torch.compile unavailable: timeout after 180s")
                except Exception as e:
                    results["torch_compile"][case] = {"status": "unavailable", "error": str(e)}
                    print(f"torch.compile unavailable: {e}")

    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(json.dumps(results, indent=2))
    print(f"\nRaw results written to {args.json_out}")

    print("\n== MARKDOWN TABLE ==")
    print("| Case | Steps | Kerna ms/step | PyTorch Eager ms/step | Speedup | Kerna e2e ms | PyTorch e2e ms | Kerna RSS MB | PyTorch RSS MB | Kerna binary B |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for case, c in results["cases"].items():
        k, p = c["kerna"], c["pytorch_eager"]
        print(f"| {case} | {c['steps']} | {k['ms_per_step_median']:.4f} | {p['ms_per_step_median']:.4f} | {c['speedup_pytorch_over_kerna']:.2f}x | {k['process_wall_median_ms']:.1f} | {p['e2e_process_wall_ms']:.1f} | {k['peak_rss_mb']:.1f} | {p['e2e_peak_rss_mb']:.1f} | {k['binary_bytes']} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
