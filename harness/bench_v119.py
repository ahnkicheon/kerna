#!/usr/bin/env python3
"""Kerna v1.19.0 release benchmark driver: transposed-carry (column-major state)
wide-head gdn2_scan backward vs the v1.18.0 row-major baseline.

The SAME .krn source (`benchmarks/v119_gdn2_grad_wide.krn`) is built twice:
  * v119 : against the current runtime (runtime/kerna.h, v1.19.0 transposed-carry
           wide kernels for dh=32/48/64 + unchanged v1.17 dh=16 kernel)
  * v118 : against the v1.18.0 runtime header extracted from git tag v1.18.0
           (`git show v1.18.0:runtime/kerna.h`), i.e. the row-major wide-head
           kernels with 4*dh horizontal reduces per token
Both binaries are run alternately, rotating the order each trial, with
KERNA_THREADS=1 (shared 4-vCPU host: the paired per-trial ratios are the signal,
absolute us drift with neighbour load - every run records /proc/loadavg).

Arms: dh in {16, 32, 48, 64} x T in {32, 64, 128} (D=64, H=64/dh; dh=48 uses
D=48, H=1) = 12 arms.  Each arm has:
  FWD_MS  : gdn2_scan forward alone (unchanged between v1.18 and v1.19)
  GRAD_MS : full compile-time @grad call (forward recompute inside the @grad
            function + reverse sweep + mse_loss backward) returning all six
            adjoints (dq, dk, dv, deb, dww, dwd)
reps per arm are in the .krn file.

Per arm the driver reports:
  * us/call (min over trials) for fwd and grad in each build
  * paired-median speedup v1.18/v1.19 (>1 = v1.19 faster) for fwd and grad,
    computed from per-trial ratios of the two builds run back-to-back; also a
    clean-pair median (both builds of the trial within 15% of their own best
    time - shared-host preemption inflates short wall bursts 3-5x at random)
    and the min-over-trials ratio
  * bwd-only estimate = grad_us - fwd_us (labelled estimate)
  * checksum agreement across the two builds

Writes benchmarks/v119_release_results.json and adds a `v1_19_0_release_bench`
block to benchmarks/results.json.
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
KERNAC = str(ROOT / "kernac")

ARM_ORDER = []
REPS = {
    (16, 32): (128, 64), (16, 64): (96, 48), (16, 128): (64, 32),
    (32, 32): (64, 32), (32, 64): (48, 24), (32, 128): (32, 16),
    (48, 32): (64, 32), (48, 64): (48, 24), (48, 128): (32, 16),
    (64, 32): (64, 32), (64, 64): (48, 24), (64, 128): (32, 16),
}
ARMS = {}
for dh in (16, 32, 48, 64):
    for T in (32, 64, 128):
        D = 48 if dh == 48 else 64
        fr, gr = REPS[(dh, T)]
        tag = f"D{dh}_T{T}"
        ARM_ORDER.append(tag)
        ARMS[tag] = {"dh": dh, "T": T, "D": D, "H": D // dh,
                     "fwd_reps": fr, "grad_reps": gr}

C_FLAGS = ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math", "-pthread", "-w"]


def loadavg():
    try:
        return open("/proc/loadavg").read().split()[:3]
    except OSError:
        return ["?", "?", "?"]


def run(cmd, env, timeout=1800):
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)


def parse_kv(text):
    out = {}
    for ln in text.splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return float("nan")
    return s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])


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
    return None


def compiler_cmd(cc):
    return [cc, "cc"] if Path(cc).name.lower().startswith("zig") else [cc]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernac", default=KERNAC)
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--trials", type=int, default=15)
    ap.add_argument("--baseline-tag", default="v1.18.0")
    ap.add_argument("--json", default=str(ROOT / "benchmarks" / "v119_release_results.json"))
    args = ap.parse_args()

    env = dict(os.environ)
    env["KERNA_THREADS"] = "1"
    if args.cc:
        env["KERNAC_CC"] = args.cc

    res = {
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kerna_version": "1.19.0",
        "baseline": f"git tag {args.baseline_tag} runtime/kerna.h",
        "threads": 1,
        "trials": args.trials,
        "hardware": {
            "cpu_model": next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo")
                               if ln.startswith("model name")), "unknown"),
            "logical_cpus": os.cpu_count(),
            "platform": sys.platform,
        },
        "source": "harness/bench_v119.py",
        "raw_file": "benchmarks/v119_gdn2_grad_wide.krn",
        "builds": {
            "v119": "current runtime/kerna.h: transposed-carry (column-major) wide-head reverse kernels dh=32/48/64; dh=16 unchanged",
            "v118": f"runtime/kerna.h from git tag {args.baseline_tag}: row-major wide-head reverse kernels (4*dh horizontal reduces per token)",
        },
        "results": {},
        "load_windows": [],
        "notes": [
            "same .krn source built twice: against the current runtime and against the v1.18.0 runtime header from git",
            "build order rotates every trial; KERNA_THREADS=1 always; both binaries use the same compiler flags",
            "us/call = min over trials of (MS * 1000 / reps); paired speedup uses per-trial MS ratios (median) and a clean-pair median (both builds of the trial within 15% of their own best time; shared-host preemption inflates a short wall-clock burst 3-5x at random)",
            "grad_us_per_call is the WHOLE @grad training-step call: loss = mse_loss(gdn2_scan(...), tgt) -> forward inside @grad + reverse sweep + mse backward, returning all six adjoints",
            "fwd_us_per_call is the standalone gdn2_scan forward call (unchanged by v1.19.0; ratio ~1.0 is the control)",
            "bwd_only_est_us = grad_us - fwd_us is an ESTIMATE (the grad kernel recomputes its own forward state)",
            "v1.19.0: column-major state (W zmm over i blocks per column); fused single-pass column-major forward recompute; reverse sweep dqh/dkh/da/dbk are vector accumulations over columns with dh/2 paired kerna_red2_512 reductions per token (v1.18.0: 4*dh row horizontal reduces); vectorised per-channel epilogue; zero extra arena bytes, scratch layout unchanged",
            "rejected candidates (measured, not shipped): fused single-loop backward (dqh/dkh/da/dbk + derr in one column loop) 1.02-1.10x slower than the two-pass column sweep (zmm register pressure); row-major forward + column-major mirror store (mirror update cost ~20 us at dh=64 T=128) 1.07-1.14x slower than the fused column-major forward",
            "host is shared (see /proc/loadavg windows); absolute us drift with neighbour load - the paired per-trial ratios are the signal",
        ],
    }

    cc = find_compiler(args.cc)
    if cc is None:
        raise SystemExit("no C compiler found (set KERNAC_CC or --cc)")

    with tempfile.TemporaryDirectory(prefix="kerna-bench-v119-") as td:
        td = Path(td)
        src = ROOT / "benchmarks" / "v119_gdn2_grad_wide.krn"

        # v119 build: normal kernac build (current runtime)
        bin119 = td / "bench_v119"
        p = run([args.kernac, "build", str(src), "-o", str(bin119)], env=env)
        if p.returncode != 0:
            print(p.stderr[-3000:])
            raise SystemExit("build failed: v119")

        # v118 build: emit C once, compile against the v1.18.0 runtime header
        cpath = td / "bench_v119_emitted.c"
        p = run([args.kernac, "build", str(src), "--emit-c", str(cpath), "--emit-only"], env=env)
        if p.returncode != 0 or not cpath.exists():
            print(p.stderr[-3000:])
            raise SystemExit("emit failed: v118 baseline")
        oldrt = td / "rt_v118"
        oldrt.mkdir()
        g = run(["git", "-C", str(ROOT), "show", f"{args.baseline_tag}:runtime/kerna.h"], env=env)
        if g.returncode != 0 or len(g.stdout) < 1000:
            print(g.stderr[-1000:])
            raise SystemExit(f"could not read runtime/kerna.h at tag {args.baseline_tag}")
        (oldrt / "kerna.h").write_text(g.stdout, encoding="utf-8")
        # companion header if the baseline runtime includes one
        for extra in ("kerna_autotune_bf16.h",):
            if (ROOT / "runtime" / extra).exists():
                shutil.copy(ROOT / "runtime" / extra, oldrt / extra)
        bin118 = td / "bench_v118"
        cmd = compiler_cmd(cc) + C_FLAGS + ["-I", str(oldrt), "-I", str(ROOT / "runtime"),
                                             str(cpath), "-o", str(bin118), "-lm"]
        p = run(cmd, env=env)
        if p.returncode != 0:
            print(p.stderr[-3000:])
            raise SystemExit("build failed: v118 baseline")

        builds = {"v119": bin119, "v118": bin118}
        trials = {k: [] for k in builds}
        simd_levels = {}
        for trial in range(args.trials):
            order = ["v119", "v118"] if trial % 2 == 0 else ["v118", "v119"]
            for name in order:
                e = dict(env)
                la0 = loadavg()
                r = run([str(builds[name])], e)
                la1 = loadavg()
                if r.returncode != 0:
                    print(r.stderr[-2000:])
                    raise SystemExit(f"run failed: build={name} trial={trial}")
                kv = parse_kv(r.stdout)
                simd_levels[name] = kv.get("SIMD_LEVEL")
                res["load_windows"].append({"build": name, "trial": trial,
                                            "before": la0, "after": la1})
                trials[name].append(kv)
            print(f"trial {trial:2d} done (loadavg {la0[0]}->{la1[0]})", flush=True)

        arms_out = {}
        for tag in ARM_ORDER:
            spec = ARMS[tag]
            a = dict(spec)
            for metric, reps_key in (("FWD", "fwd_reps"), ("GRAD", "grad_reps")):
                reps = spec[reps_key]
                ms = {}
                for name in ("v119", "v118"):
                    lst = [float(kv[f"{tag}_{metric}_MS"]) for kv in trials[name]]
                    ms[name] = lst
                    a[f"{name}_{metric.lower()}_ms_trials"] = lst
                    a[f"{name}_{metric.lower()}_us_per_call"] = min(lst) * 1000.0 / reps
                ratios = [o / n for n, o in zip(ms["v119"], ms["v118"])]  # v1.18 / v1.19 (>1: v1.19 faster)
                a[f"v118_over_v119_{metric.lower()}_ratios"] = ratios
                a[f"v118_over_v119_{metric.lower()}_median"] = median(ratios)
                # shared-host preemption inflates a short wall-clock burst by 3-5x
                # at random; a clean pair is one where BOTH builds of the trial
                # are within 15% of their own best time.
                mn119 = min(ms["v119"])
                mn118 = min(ms["v118"])
                clean = [o / n for n, o in zip(ms["v119"], ms["v118"])
                         if n <= 1.15 * mn119 and o <= 1.15 * mn118]
                a[f"v118_over_v119_{metric.lower()}_clean_pairs"] = len(clean)
                a[f"v118_over_v119_{metric.lower()}_clean_median"] = median(clean) if clean else float("nan")
                a[f"v118_over_v119_{metric.lower()}_min_ratio"] = mn118 / mn119
            a["v119_bwd_only_est_us"] = a["v119_grad_us_per_call"] - a["v119_fwd_us_per_call"]
            a["v118_bwd_only_est_us"] = a["v118_grad_us_per_call"] - a["v118_fwd_us_per_call"]
            chks = {}
            for metric in ("FWD", "GRAD"):
                c = {}
                for name in ("v119", "v118"):
                    vals = {kv[f"{tag}_{metric}_CHK"] for kv in trials[name]}
                    c[name] = sorted(vals)[0]
                chks[metric] = c
            a["checksums"] = chks
            ref_f = float(chks["FWD"]["v119"])
            ref_g = float(chks["GRAD"]["v119"])
            a["checksum_max_rel_diff"] = max(
                abs(float(chks["FWD"]["v118"]) - ref_f) / max(1.0, abs(ref_f)),
                abs(float(chks["GRAD"]["v118"]) - ref_g) / max(1.0, abs(ref_g)))
            arms_out[tag] = a

        res["results"]["threads_1"] = {"arms": arms_out, "simd_levels": simd_levels}

    for tag in ARM_ORDER:
        a = res["results"]["threads_1"]["arms"][tag]
        print(f"{tag:8s} dh={a['dh']:2d} T={a['T']:3d} | fwd v119 {a['v119_fwd_us_per_call']:8.2f} "
              f"v118 {a['v118_fwd_us_per_call']:8.2f} (min x{a['v118_over_v119_fwd_min_ratio']:.3f}) | "
              f"grad v119 {a['v119_grad_us_per_call']:8.2f} v118 {a['v118_grad_us_per_call']:8.2f} "
              f"(min x{a['v118_over_v119_grad_min_ratio']:.3f}, clean x{a['v118_over_v119_grad_clean_median']:.3f} "
              f"[{a['v118_over_v119_grad_clean_pairs']}/{args.trials}], all x{a['v118_over_v119_grad_median']:.3f}) | "
              f"bwd~ {a['v119_bwd_only_est_us']:7.2f} us | chk_diff {a['checksum_max_rel_diff']:.2e}", flush=True)

    out = Path(args.json)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {out}")

    rj = ROOT / "benchmarks" / "results.json"
    try:
        data = json.loads(rj.read_text())
    except Exception:
        data = {}
    summary = {}
    for tag in ARM_ORDER:
        a = res["results"]["threads_1"]["arms"][tag]
        summary[tag] = {k: a.get(k) for k in (
            "dh", "T", "D", "H", "fwd_reps", "grad_reps",
            "v119_fwd_us_per_call", "v118_fwd_us_per_call",
            "v119_grad_us_per_call", "v118_grad_us_per_call",
            "v118_over_v119_fwd_median", "v118_over_v119_fwd_clean_median", "v118_over_v119_fwd_min_ratio",
            "v118_over_v119_grad_median", "v118_over_v119_grad_clean_median", "v118_over_v119_grad_min_ratio",
            "v118_over_v119_grad_clean_pairs",
            "v119_bwd_only_est_us", "v118_bwd_only_est_us",
            "checksum_max_rel_diff")}
    data["v1_19_0_release_bench"] = {
        "date_utc": res["date_utc"], "source": "harness/bench_v119.py",
        "raw_file": "benchmarks/v119_release_results.json",
        "host": res["hardware"], "results": summary,
    }
    rj.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"updated {rj} (v1_19_0_release_bench)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
