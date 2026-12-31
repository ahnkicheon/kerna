#!/usr/bin/env python3
"""Kerna v1.18.0 release benchmark driver: static-AD gdn2_scan forward+backward,
wide heads (dh=16/32/64).

Builds and runs `benchmarks/v118_gdn2_grad_wide.krn` `--trials` times in two modes
of the SAME binary, rotating the mode order each trial:
  * avx     (default)                 -> AVX-512 forward (dh=16/32/64) + AVX-512
                                         reverse kernel (dh=16 register-resident;
                                         dh=32/48/64 wide-head W-zmm kernels)
  * scalar  KERNA_SIMD=scalar         -> scalar tiled forward + scalar grad (dh=16/32/64)

Every run uses KERNA_THREADS=1 (the 4-thread pool arms are not re-benchmarked
here: as documented in v1.16.0 they were slower than 1T on this shared 4-vCPU
host; dh=32 T=128 has work=262,144 and would otherwise enter the pool).

Arms: dh in {16,32,64} x T in {32,64,128}, D=64, H=64/dh (9 arms).  Each arm has:
  FWD_MS  : gdn2_scan forward alone
  GRAD_MS : full compile-time @grad call (forward recompute inside the @grad
            function + reverse sweep + mse_loss backward) returning all six
            adjoints (dq, dk, dv, deb, dww, dwd)
reps per arm are in the .krn file (REPS below).

Every run records /proc/loadavg.  Reports per arm:
  * µs/call (min over trials) for fwd and grad in each mode
  * paired-median scalar/avx ratio for fwd and grad (per-trial ratios, median)
  * grad-only estimate = grad_us - fwd_call_us (labelled estimate: the grad
    kernel recomputes its own forward state; the @grad call's own forward is
    the separately timed gdn2_scan call, so this subtraction is approximate)
  * checksum agreement across the two modes

Writes benchmarks/v118_release_results.json and adds a `v1_18_0_release_bench`
block to benchmarks/results.json.
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNAC = str(ROOT / "kernac")

MODES = [
    ("avx", {}),
    ("scalar", {"KERNA_SIMD": "scalar"}),
]
ARM_ORDER = [f"D{dh}_T{T}" for dh in (16, 32, 64) for T in (32, 64, 128)]
REPS = {
    (16, 32): (128, 64), (16, 64): (96, 48), (16, 128): (64, 32),
    (32, 32): (64, 32), (32, 64): (48, 24), (32, 128): (32, 16),
    (64, 32): (64, 32), (64, 64): (48, 24), (64, 128): (32, 16),
}
ARMS = {}
for dh in (16, 32, 64):
    for T in (32, 64, 128):
        fr, gr = REPS[(dh, T)]
        ARMS[f"D{dh}_T{T}"] = {"dh": dh, "T": T, "D": 64, "H": 64 // dh,
                               "fwd_reps": fr, "grad_reps": gr}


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernac", default=KERNAC)
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--json", default=str(ROOT / "benchmarks" / "v118_release_results.json"))
    args = ap.parse_args()

    env = dict(os.environ)
    env["KERNA_THREADS"] = "1"
    if args.cc:
        env["KERNAC_CC"] = args.cc

    res = {
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kerna_version": "1.18.0",
        "threads": 1,
        "trials": args.trials,
        "hardware": {
            "cpu_model": next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo")
                               if ln.startswith("model name")), "unknown"),
            "logical_cpus": os.cpu_count(),
            "platform": sys.platform,
        },
        "source": "harness/bench_v118.py",
        "raw_file": "benchmarks/v118_gdn2_grad_wide.krn",
        "modes": {
            "avx": "default: AVX-512 forward (dh=16/32/64) + AVX-512 grad kernel (dh=16/32/48/64), scalar grad (dh<=64 non-multiples of 16)",
            "scalar": "KERNA_SIMD=scalar: scalar tiled forward + scalar grad kernel (dh=16/32/64)",
        },
        "results": {},
        "load_windows": [],
        "notes": [
            "same binary for both modes; mode order rotates every trial; KERNA_THREADS=1 always",
            "us/call = min over trials of (MS * 1000 / reps); paired ratios use per-trial MS (median)",
            "grad_us_per_call is the WHOLE @grad training-step call: loss = mse_loss(gdn2_scan(...), tgt) "
            "-> forward inside @grad + reverse sweep (the grad kernel recomputes its own forward state; "
            "there is no saved forward tape across calls), returning loss + all six adjoints",
            "fwd_us_per_call is the standalone gdn2_scan forward call",
            "bwd_only_est_us = grad_us - fwd_us is an ESTIMATE (the @grad call's forward is the standalone "
            "gdn2_scan call; the grad kernel adds its internal forward recompute + reverse sweep)",
            "v1.18.0 gives dh=32 and dh=64 (and dh=48) an AVX-512 reverse-mode kernel "
            "(kerna_gdn2_grad_head{32,48,64}_avx512: W=dh/16 zmm per state row, v1.16 chunked forward "
            "recompute, same reverse-sweep equations + kerna_gdn2_sigmoid512 as the dh=16 kernel); "
            "dh=16 keeps the v1.17.0 register-resident kernel",
            "pool arms not benchmarked: KERNA_THREADS=1; v1.16.0 already documented that the 4T pool arms "
            "were slower than 1T on this shared 4-vCPU host",
            "host is shared (see /proc/loadavg windows); absolute us drift with neighbour load - the paired "
            "per-trial ratios are the signal",
        ],
    }

    with tempfile.TemporaryDirectory(prefix="kerna-bench-v118-") as td:
        src = ROOT / "benchmarks" / "v118_gdn2_grad_wide.krn"
        binp = Path(td) / "v118_gdn2_grad_wide"
        p = run([args.kernac, "build", str(src), "-o", str(binp)], env=env)
        if p.returncode != 0:
            print(p.stderr[-3000:])
            raise SystemExit("build failed: v118_gdn2_grad_wide.krn")

        trials = {m: [] for m, _ in MODES}
        simd_levels = {}
        for trial in range(args.trials):
            order = MODES[trial % len(MODES):] + MODES[:trial % len(MODES)]
            for mode, extra in order:
                e = dict(env)
                e.update(extra)
                la0 = loadavg()
                r = run([str(binp)], e)
                la1 = loadavg()
                if r.returncode != 0:
                    print(r.stderr[-2000:])
                    raise SystemExit(f"run failed: mode={mode} trial={trial}")
                kv = parse_kv(r.stdout)
                simd_levels[mode] = kv.get("SIMD_LEVEL")
                res["load_windows"].append({"mode": mode, "trial": trial,
                                            "before": la0, "after": la1})
                trials[mode].append(kv)
            print(f"trial {trial:2d} done (loadavg {la0[0]}->{la1[0]})", flush=True)

        arms_out = {}
        for tag in ARM_ORDER:
            spec = ARMS[tag]
            a = dict(spec)
            for metric, reps_key in (("FWD", "fwd_reps"), ("GRAD", "grad_reps")):
                reps = spec[reps_key]
                ms = {}
                for mode, _ in MODES:
                    lst = [float(kv[f"{tag}_{metric}_MS"]) for kv in trials[mode]]
                    ms[mode] = lst
                    a[f"{mode}_{metric.lower()}_ms_trials"] = lst
                    a[f"{mode}_{metric.lower()}_us_per_call"] = min(lst) * 1000.0 / reps
                ratios = [n / d for n, d in zip(ms["scalar"], ms["avx"])]
                a[f"scalar_over_avx_{metric.lower()}_ratios"] = ratios
                a[f"scalar_over_avx_{metric.lower()}_median"] = median(ratios)
            a["bwd_only_est_us"] = a["avx_grad_us_per_call"] - a["avx_fwd_us_per_call"]
            chks = {}
            for metric in ("FWD", "GRAD"):
                c = {}
                for mode, _ in MODES:
                    vals = {kv[f"{tag}_{metric}_CHK"] for kv in trials[mode]}
                    c[mode] = sorted(vals)[0]
                chks[metric] = c
            a["checksums"] = chks
            ref_f = float(chks["FWD"]["avx"])
            ref_g = float(chks["GRAD"]["avx"])
            a["checksum_max_rel_diff"] = max(
                abs(float(chks["FWD"]["scalar"]) - ref_f) / max(1.0, abs(ref_f)),
                abs(float(chks["GRAD"]["scalar"]) - ref_g) / max(1.0, abs(ref_g)))
            arms_out[tag] = a

        res["results"]["threads_1"] = {"arms": arms_out, "simd_levels": simd_levels}

    for tag in ARM_ORDER:
        a = res["results"]["threads_1"]["arms"][tag]
        print(f"{tag:8s} dh={a['dh']:2d} T={a['T']:3d} | fwd avx {a['avx_fwd_us_per_call']:8.2f} "
              f"scalar {a['scalar_fwd_us_per_call']:8.2f} (x{a['scalar_over_avx_fwd_median']:.2f}) | "
              f"grad avx {a['avx_grad_us_per_call']:8.2f} scalar {a['scalar_grad_us_per_call']:8.2f} "
              f"(x{a['scalar_over_avx_grad_median']:.2f}) | bwd~ {a['bwd_only_est_us']:7.2f} us | "
              f"chk_diff {a['checksum_max_rel_diff']:.2e}", flush=True)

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
            "avx_fwd_us_per_call", "scalar_fwd_us_per_call",
            "avx_grad_us_per_call", "scalar_grad_us_per_call",
            "scalar_over_avx_fwd_median", "scalar_over_avx_grad_median",
            "bwd_only_est_us", "checksum_max_rel_diff")}
    data["v1_18_0_release_bench"] = {
        "date_utc": res["date_utc"], "source": "harness/bench_v118.py",
        "raw_file": "benchmarks/v118_release_results.json",
        "host": res["hardware"], "results": summary,
    }
    rj.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"updated {rj} (v1_18_0_release_bench)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
