#!/usr/bin/env python3
"""Kerna v1.11.0 release benchmark driver: ReBasis online low-rank GDN state.

Builds and runs `benchmarks/v111_rebasis.krn` (T=256 tokens, 4 configs =
dh in {16, 32} x decay alpha in {0.5, 0.95}) `--trials` times on the
authoring host and writes `benchmarks/v111_release_results.json` (+ a
`v1_11_0_release_bench` block in `benchmarks/results.json`).

Arms per config:
  DENSE_F32  gdn_scan             dense f32 state (whole-sequence scan)
  DENSE_I8   gdn_scan_i8          dense state stored per-head symmetric int8
  R4F32      gdn_step_rebasis     ReBasis r=4 f32 factors (per-token loop)
  R4I8       gdn_step_rebasis_i8  ReBasis r=4 int8 factors + load-time QR
  R2I8       gdn_step_rebasis_i8  ReBasis r=2 int8 factors + load-time QR
  COPY       copy-only per-token loop baseline: the ReBasis arms are called
             one token at a time from Kerna, so their loop includes copying
             qt/kt/vt/w1/a1 from the sequence tensors; us/step is reported
             both loop-inclusive and net of COPY.

Reported per arm: analytic state bytes/seq (B/head, B/tok at T=256), readout
relative L2^2 vs DENSE_F32, final-state relative Frobenius^2 vs
gdn_final_state (from the .krn, deterministic), max |U^T U - I| for the
factor arms, min-of-trials us/step and the ratio to DENSE_F32.

Host honesty: shared 4-vCPU host; every run records /proc/loadavg and the
absolute times are window-specific (in-run ratios are the signal).  The
kernels are scalar C11; DENSE_F32 uses the AVX-512 dh=16 GDN path.

Usage:
    python3 harness/bench_v111_rebasis.py [--kernac ./kernac] [--threads 4] [--trials 5]
                                         [--json benchmarks/v111_release_results.json]
"""

import argparse
import datetime
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNAC = str(ROOT / "kernac")

T = 256
# (config key, H, dh, alpha)
CONFIGS = [
    ("DH16_A50", 4, 16, 0.5),
    ("DH16_A95", 4, 16, 0.95),
    ("DH32_A50", 2, 32, 0.5),
    ("DH32_A95", 2, 32, 0.95),
]
ARMS = ["DENSE_F32", "DENSE_I8", "R4F32", "R4I8", "R2I8"]


def state_bytes(arm, H, dh):
    if arm == "DENSE_F32":
        return H * dh * dh * 4
    if arm == "DENSE_I8":
        return H * (dh * dh + 4)
    if arm == "R4F32":
        return H * (dh * 4 + 4 * dh) * 4
    if arm == "R4I8":
        return H * (dh * 4 + 4 * dh) + 4 * H
    if arm == "R2I8":
        return H * (dh * 2 + 2 * dh) + 4 * H
    raise ValueError(arm)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernac", default=KERNAC)
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--json", default=str(ROOT / "benchmarks" / "v111_release_results.json"))
    args = ap.parse_args()

    env = dict(os.environ)
    env["KERNA_THREADS"] = str(args.threads)
    if args.cc:
        env["KERNAC_CC"] = args.cc

    res = {
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kerna_version": "1.11.0",
        "threads": args.threads,
        "hardware": {
            "cpu_model": next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo")
                               if ln.startswith("model name")), "unknown"),
            "logical_cpus": os.cpu_count(),
            "platform": sys.platform,
        },
        "T": T,
        "configs": {},
        "load_windows": [],
        "notes": [
            "state bytes are analytic per-sequence GDN state at T=256 (U [H,dh*r] + M [H,r*dh] f32; "
            "int8 codes 4/word + one f32 scale word per head holding two f16 scales)",
            "readout rel L2^2 and state rel Frobenius^2 are computed inside benchmarks/v111_rebasis.krn "
            "against gdn_scan / gdn_final_state of the same sequence",
            "ReBasis arms are per-token Kerna loops (copy of qt/kt/vt/w1/a1 included in the loop time); "
            "us/step_net subtracts the COPY-only loop baseline of the same config",
            "absolute times are load-window specific (shared 4-vCPU host); in-run arm ratios are the signal",
            "alpha is pinned with wa = full(logit(alpha)); wb random; T=256, D=64, seeds in the .krn",
        ],
    }

    with tempfile.TemporaryDirectory(prefix="kerna-bench-v111-") as td:
        td = Path(td)
        src = ROOT / "benchmarks" / "v111_rebasis.krn"
        binp = td / "v111_rebasis"
        p = run([args.kernac, "build", str(src), "-o", str(binp)], env=env)
        if p.returncode != 0:
            print(p.stderr[-3000:])
            raise SystemExit("build failed: v111_rebasis.krn")

        trials = []
        for trial in range(args.trials):
            la0 = loadavg()
            r = run([str(binp)], env)
            la1 = loadavg()
            res["load_windows"].append({"bench": "v111_rebasis", "trial": trial, "before": la0, "after": la1})
            trials.append(parse_kv(r.stdout))
            print(f"v111_rebasis trial {trial}: loadavg {la0[0]}->{la1[0]}")
        res["simd_level"] = trials[0].get("SIMD_LEVEL")

        for cfg, H, dh, alpha in CONFIGS:
            copy_ms = min(float(kv[f"{cfg}_COPY_MS"]) for kv in trials)
            dens_ms = min(float(kv[f"{cfg}_DENSE_F32_MS"]) for kv in trials)
            dens_us = dens_ms * 1000.0 / T
            entry = {"H": H, "dh": dh, "alpha": alpha, "copy_ms_min": copy_ms,
                     "dense_f32_us_per_step": dens_us, "arms": []}
            for arm in ARMS:
                ms_min = min(float(kv[f"{cfg}_{arm}_MS"]) for kv in trials)
                if arm == "DENSE_F32":
                    us_loop = ms_min * 1000.0 / T
                    us_net = us_loop
                    rel = 0.0
                    state_rel = 0.0
                    orth = None
                    sum_v = float(trials[0][f"{cfg}_DENSE_F32_SUM"])
                else:
                    us_loop = ms_min * 1000.0 / T
                    us_net = max(0.0, (ms_min - copy_ms) * 1000.0 / T)
                    rel = float(trials[0][f"{cfg}_{arm}_REL"])
                    state_rel = float(trials[0][f"{cfg}_{arm}_STATE_REL"])
                    sum_v = float(trials[0][f"{cfg}_{arm}_SUM"])
                    ok = f"{cfg}_{arm}_ORTH"
                    orth = float(trials[0][ok]) if ok in trials[0] else None
                sb = state_bytes(arm, H, dh)
                a = {
                    "arm": arm,
                    "state_bytes_per_seq": sb,
                    "state_bytes_per_head": sb / H,
                    "state_bytes_per_tok": sb / T,
                    "vs_dense_f32_bytes_x": (H * dh * dh * 4) / sb,
                    "readout_rel_l2_sq": rel,
                    "readout_rel_l2": math.sqrt(rel),
                    "state_rel_frob_sq": state_rel,
                    "state_rel_frob": math.sqrt(state_rel),
                    "orth_max": orth,
                    "ms_min": ms_min,
                    "us_per_step_loop": us_loop,
                    "us_per_step_net": us_net,
                    "ratio_to_dense_f32": us_net / dens_us if dens_us > 0 else 0.0,
                    "sum": sum_v,
                }
                entry["arms"].append(a)
                res["configs"].setdefault(cfg, {})[arm] = a
                orth_s = "n/a" if orth is None else f"{orth:.2e}"
                print(f"{cfg:9s} {arm:9s} {sb:6d} B/seq  {a['state_bytes_per_tok']:6.2f} B/tok  "
                      f"relL2^2 {rel:9.3e}  stateFrob^2 {state_rel:9.3e}  "
                      f"{us_net:7.2f} us/step (loop {us_loop:7.2f}) x{a['ratio_to_dense_f32']:.2f} f32  orth {orth_s}")
            entry["arms"].append({"arm": "COPY", "ms_min": copy_ms, "us_per_step_loop": copy_ms * 1000.0 / T})
            res["configs"][cfg]["_meta"] = entry

    out = Path(args.json)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {out}")

    rj = ROOT / "benchmarks" / "results.json"
    try:
        data = json.loads(rj.read_text())
    except Exception:
        data = {}
    data["v1_11_0_release_bench"] = {
        "date_utc": res["date_utc"], "source": "harness/bench_v111_rebasis.py",
        "raw_file": "benchmarks/v111_release_results.json",
        "configs": {
            cfg: {
                arm: {"state_bytes_per_seq": res["configs"][cfg][arm]["state_bytes_per_seq"],
                      "readout_rel_l2_sq": res["configs"][cfg][arm]["readout_rel_l2_sq"],
                      "state_rel_frob_sq": res["configs"][cfg][arm]["state_rel_frob_sq"],
                      "us_per_step_net": res["configs"][cfg][arm]["us_per_step_net"],
                      "ratio_to_dense_f32": res["configs"][cfg][arm]["ratio_to_dense_f32"]}
                for arm in ARMS}
            for cfg, _, _, _ in CONFIGS},
    }
    rj.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"updated {rj} (v1_11_0_release_bench)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
