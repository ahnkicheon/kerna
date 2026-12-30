#!/usr/bin/env python3
"""Kerna v1.12.0 release benchmark driver: Per-Head Hybrid GDN + AVX-512 SIMD.

Builds and runs `benchmarks/v112_hybrid.krn` (T=256 tokens, DH16 H=4 and
DH32 H=2 with mixed decay gates 0.5 / 0.95) `--trials` times in two modes of
the SAME binary:
  * KERNA_SIMD=scalar  -> the scalar fallback (v1.11.0 code paths)
  * default            -> AVX-512 SIMD paths (head-lane SoA ReBasis step with
                          batched f64 Jacobi; dense step16 / streaming step;
                          zmm int8 pack/unpack)
and writes `benchmarks/v112_release_results.json` (+ a
`v1_12_0_release_bench` block in `benchmarks/results.json`).

Arms per config: R4I8 (gdn_step_rebasis_i8, uniform r4), HYB
(gdn_step_hybrid_i8: DH16 modes=21 3x r4 + 1x dense_i8, DH32 modes=1
1x r4 + 1x dense_i8), DENSE_I8 (gdn_scan_i8) and a COPY-only per-token loop
baseline; us/step is reported both loop-inclusive and net of COPY, with the
scalar -> SIMD speedup of the same arm.

Host honesty: shared 4-vCPU host (AMD EPYC 9R45, AVX-512 F/BW/VL/DQ/VNNI);
every run records /proc/loadavg; absolute times are window specific, the
in-run scalar vs SIMD ratio of the same binary is the signal.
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

T = 256
CONFIGS = ["DH16", "DH32"]
ARMS = ["R4I8", "HYB", "DENSE_I8"]

# analytic per-sequence state bytes (v1.12.0)
STATE_BYTES = {
    "DH16": {"R4I8": 528, "HYB": 656, "DENSE_I8": 1040, "DENSE_F32": 4096,
             "note": "H=4 dh=16: r4 = 4*(16*4+4*16+4)=528 B; hybrid modes=21 = 3*132 + 260; "
                     "dense_i8 = 4*260; dense f32 = 4*256*4"},
    "DH32": {"R4I8": 520, "HYB": 1288, "DENSE_I8": 2056, "DENSE_F32": 8192,
             "note": "H=2 dh=32: r4 = 2*(32*4+4*32+4)=520 B; hybrid modes=1 = 260 + 1028; "
                     "dense_i8 = 2*1028; dense f32 = 2*1024*4"},
}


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
    ap.add_argument("--json", default=str(ROOT / "benchmarks" / "v112_release_results.json"))
    args = ap.parse_args()

    env = dict(os.environ)
    env["KERNA_THREADS"] = str(args.threads)
    if args.cc:
        env["KERNAC_CC"] = args.cc

    res = {
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kerna_version": "1.12.0",
        "threads": args.threads,
        "hardware": {
            "cpu_model": next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo")
                               if ln.startswith("model name")), "unknown"),
            "logical_cpus": os.cpu_count(),
            "platform": sys.platform,
        },
        "T": T,
        "state_bytes": STATE_BYTES,
        "configs": {},
        "load_windows": [],
        "notes": [
            "both modes run the SAME binary: KERNA_SIMD=scalar forces the v1.11.0 scalar "
            "fallback, default uses the v1.12.0 AVX-512 paths",
            "us/step net subtracts the COPY-only per-token loop baseline of the same mode",
            "vector path is numerically identical to the scalar fallback on these fixtures "
            "(per-token int8 state codes identical; see tests/test_v112_ops.krn)",
            "hybrid modes: DH16 modes=21 = 3x rebasis r4 + 1x dense_i8 (alpha 0.5/0.5/0.5/0.95); "
            "DH32 modes=1 = 1x rebasis r4 + 1x dense_i8 (alpha 0.5/0.95)",
            "absolute times are load-window specific (shared 4-vCPU host); the in-run "
            "scalar vs SIMD ratio of the same arm is the signal",
        ],
    }

    with tempfile.TemporaryDirectory(prefix="kerna-bench-v112-") as td:
        td = Path(td)
        src = ROOT / "benchmarks" / "v112_hybrid.krn"
        binp = td / "v112_hybrid"
        p = run([args.kernac, "build", str(src), "-o", str(binp)], env=env)
        if p.returncode != 0:
            print(p.stderr[-3000:])
            raise SystemExit("build failed: v112_hybrid.krn")

        trials = {"scalar": [], "default": []}
        for mode in ("scalar", "default"):
            for trial in range(args.trials):
                e = dict(env)
                if mode == "scalar":
                    e["KERNA_SIMD"] = "scalar"
                else:
                    e.pop("KERNA_SIMD", None)
                la0 = loadavg()
                r = run([str(binp)], e)
                la1 = loadavg()
                res["load_windows"].append({"bench": "v112_hybrid", "mode": mode, "trial": trial,
                                            "before": la0, "after": la1})
                trials[mode].append(parse_kv(r.stdout))
                print(f"v112_hybrid {mode} trial {trial}: loadavg {la0[0]}->{la1[0]}")
        res["simd_level_scalar"] = trials["scalar"][0].get("SIMD_LEVEL")
        res["simd_level_default"] = trials["default"][0].get("SIMD_LEVEL")

        for cfg in CONFIGS:
            entry = {"arms": {}}
            copy = {}
            for mode in ("scalar", "default"):
                copy[mode] = min(float(kv[f"{cfg}_COPY_MS"]) for kv in trials[mode])
            for arm in ARMS:
                a = {"state_bytes_per_seq": STATE_BYTES[cfg][arm]}
                for mode in ("scalar", "default"):
                    kv0 = trials[mode][0]
                    ms = min(float(kv[f"{cfg}_{arm}_MS"]) for kv in trials[mode])
                    us_loop = ms * 1000.0 / T
                    us_net = max(0.0, (ms - copy[mode]) * 1000.0 / T)
                    a[f"{mode}_ms_min"] = ms
                    a[f"{mode}_us_per_step_loop"] = us_loop
                    a[f"{mode}_us_per_step_net"] = us_net
                    if mode == "default":
                        a["readout_rel_l2_sq"] = float(kv0.get(f"{cfg}_{arm}_REL", "nan"))
                        a["sum"] = float(kv0.get(f"{cfg}_{arm}_SUM", "nan"))
                        if arm == "DENSE_I8":
                            # whole-sequence scan: no per-token copy loop; net = loop
                            a["default_us_per_step_net"] = us_loop
                            a["scalar_us_per_step_net"] = us_loop if mode == "scalar" else a["scalar_us_per_step_net"]
                # DENSE_I8 measured as whole-sequence scan in each mode
                if arm == "DENSE_I8":
                    for mode in ("scalar", "default"):
                        ms = min(float(kv[f"{cfg}_DENSE_I8_MS"]) for kv in trials[mode])
                        a[f"{mode}_us_per_step_net"] = ms * 1000.0 / T
                        a[f"{mode}_us_per_step_loop"] = ms * 1000.0 / T
                sc = a["scalar_us_per_step_net"]
                sd = a["default_us_per_step_net"]
                a["simd_speedup_net"] = (sc / sd) if sd > 0 else 0.0
                entry["arms"][arm] = a
                res["configs"].setdefault(cfg, {})[arm] = a
                print(f"{cfg:5s} {arm:9s} {a['state_bytes_per_seq']:5d} B/seq  "
                      f"relL2^2 {a.get('readout_rel_l2_sq', float('nan')):9.3e}  "
                      f"scalar {sc:7.2f} -> simd {sd:7.2f} us/step net  x{a['simd_speedup_net']:.2f}")
            entry["copy_ms"] = copy
            res["configs"][cfg]["_meta"] = entry

    out = Path(args.json)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {out}")

    rj = ROOT / "benchmarks" / "results.json"
    try:
        data = json.loads(rj.read_text())
    except Exception:
        data = {}
    data["v1_12_0_release_bench"] = {
        "date_utc": res["date_utc"], "source": "harness/bench_v112_hybrid.py",
        "raw_file": "benchmarks/v112_release_results.json",
        "simd_level_scalar": res["simd_level_scalar"],
        "simd_level_default": res["simd_level_default"],
        "configs": {
            cfg: {
                arm: {"state_bytes_per_seq": res["configs"][cfg][arm]["state_bytes_per_seq"],
                      "readout_rel_l2_sq": res["configs"][cfg][arm].get("readout_rel_l2_sq"),
                      "scalar_us_per_step_net": res["configs"][cfg][arm]["scalar_us_per_step_net"],
                      "default_us_per_step_net": res["configs"][cfg][arm]["default_us_per_step_net"],
                      "simd_speedup_net": res["configs"][cfg][arm]["simd_speedup_net"]}
                for arm in ARMS}
            for cfg in CONFIGS},
    }
    rj.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"updated {rj} (v1_12_0_release_bench)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
