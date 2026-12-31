#!/usr/bin/env python3
"""Kerna v1.15.0 release benchmark driver: flash_attn_decode_kvarn (KVarN).

Builds and runs `benchmarks/v115_kvarn.krn` `--trials` times in two modes of
the SAME binary, alternating the trial order:
  * KERNA_SIMD=scalar  -> the C11 scalar path
  * default            -> the AVX-512 16-dim chunk / 256-bit dh=8 paths
Every run records /proc/loadavg (shared 4-vCPU host: the in-run paired ratios
are the signal, absolute times are window specific).

Arms (single-threaded; each rep allocates fresh caches and replays T streaming
decode calls, so us/call = MS * 1000 / T includes tile quantization when a
tile closes and the exact-stage rows of the open tile):
  S64_KVARN / S64_PC4 / S64_F32    GQA 4:2 dh=16 DKV=32 CAP=64  tile=16  T=64
  L256_KVARN / L256_PC4 / L256_F32 GQA 4:2 dh=16 DKV=32 CAP=256 tile=128 T=256
  D64_KVARN / D64_PC4 / D64_F32    GQA 4:2 dh=64 DKV=128 CAP=64 tile=64  T=64

Reports, per arm: per-rep median us/call (scalar / default), scalar -> AVX-512
paired median speedup, checksum parity between modes, and paired median
kvarn/pc4 and kvarn/f32 latency ratios (honest losses included). Writes
benchmarks/v115_release_results.json and adds `v1_15_0_release_bench` to
benchmarks/results.json.
"""

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNAC = str(ROOT / "kernac")

ARMS = {
    "S64_KVARN": {"T": 64, "dh": 16, "tile": 16, "CAP": 64, "reps": 41},
    "S64_PC4": {"T": 64, "dh": 16, "tile": 16, "CAP": 64, "reps": 41},
    "S64_F32": {"T": 64, "dh": 16, "tile": 16, "CAP": 64, "reps": 41},
    "L256_KVARN": {"T": 256, "dh": 16, "tile": 128, "CAP": 256, "reps": 15},
    "L256_PC4": {"T": 256, "dh": 16, "tile": 128, "CAP": 256, "reps": 15},
    "L256_F32": {"T": 256, "dh": 16, "tile": 128, "CAP": 256, "reps": 15},
    "D64_KVARN": {"T": 64, "dh": 64, "tile": 64, "CAP": 64, "reps": 25},
    "D64_PC4": {"T": 64, "dh": 64, "tile": 64, "CAP": 64, "reps": 25},
    "D64_F32": {"T": 64, "dh": 64, "tile": 64, "CAP": 64, "reps": 25},
}
ARM_ORDER = ["S64_KVARN", "S64_PC4", "S64_F32", "L256_KVARN", "L256_PC4", "L256_F32",
             "D64_KVARN", "D64_PC4", "D64_F32"]
PAIRS = [("S64_KVARN", "S64_PC4"), ("S64_KVARN", "S64_F32"),
         ("L256_KVARN", "L256_PC4"), ("L256_KVARN", "L256_F32"),
         ("D64_KVARN", "D64_PC4"), ("D64_KVARN", "D64_F32")]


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


def rep_series(kv, arm):
    """Per-rep MS values ARM_R<i>_MS in rep order."""
    rx = re.compile(rf"^{re.escape(arm)}_R(\d+)_MS$")
    items = []
    for k, v in kv.items():
        m = rx.match(k)
        if m:
            items.append((int(m.group(1)), float(v)))
    items.sort()
    return [x[1] for x in items]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernac", default=KERNAC)
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--json", default=str(ROOT / "benchmarks" / "v115_release_results.json"))
    args = ap.parse_args()

    env = dict(os.environ)
    env["KERNA_THREADS"] = str(args.threads)
    if args.cc:
        env["KERNAC_CC"] = args.cc

    res = {
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kerna_version": "1.15.0",
        "threads": args.threads,
        "hardware": {
            "cpu_model": next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo")
                               if ln.startswith("model name")), "unknown"),
            "logical_cpus": os.cpu_count(),
            "platform": sys.platform,
        },
        "source": "harness/bench_v115.py",
        "raw_file": "benchmarks/v115_kvarn.krn",
        "arms": {},
        "paired": {},
        "load_windows": [],
        "notes": [
            "same binary for both modes: KERNA_SIMD=scalar forces the C11 scalar path, "
            "default uses the AVX-512 16-dim chunk / 256-bit dh=8 paths; trial order alternates",
            "us/call = per-rep MS * 1000 / T (median over the rep series); each rep allocates "
            "fresh caches and replays T streaming decode calls, so tile quantization and the "
            "exact-stage open-tile rows are included in the average call cost",
            "ALL arms single-threaded (decode kernels have no thread pool)",
            "kvarn = K4/V2 preset (Hadamard + VarN + asymmetric RTN); pc4 = v1.10.0 per-channel "
            "affine 4-bit; f32 = flash_attn_decode",
            "paired ratios are ratios of the same trial's per-arm min-of-reps MS",
        ],
    }

    with tempfile.TemporaryDirectory(prefix="kerna-bench-v115-") as td:
        src = ROOT / "benchmarks" / "v115_kvarn.krn"
        binp = Path(td) / "v115_kvarn"
        p = run([args.kernac, "build", str(src), "-o", str(binp)], env=env)
        if p.returncode != 0:
            print(p.stderr[-3000:])
            raise SystemExit("build failed: v115_kvarn.krn")

        trials = {"scalar": [], "default": []}
        for trial in range(args.trials):
            order = ("scalar", "default") if trial % 2 == 0 else ("default", "scalar")
            for mode in order:
                e = dict(env)
                if mode == "scalar":
                    e["KERNA_SIMD"] = "scalar"
                else:
                    e.pop("KERNA_SIMD", None)
                la0 = loadavg()
                r = run([str(binp)], e)
                la1 = loadavg()
                res["load_windows"].append({"bench": "v115_kvarn", "mode": mode, "trial": trial,
                                            "order": list(order), "before": la0, "after": la1})
                trials[mode].append(parse_kv(r.stdout))
                print(f"v115_kvarn trial {trial} {mode:7s}: loadavg {la0[0]}->{la1[0]}")
        res["simd_level_scalar"] = trials["scalar"][0].get("SIMD_LEVEL")
        res["simd_level_default"] = trials["default"][0].get("SIMD_LEVEL")

        per_trial_ms = {"scalar": {}, "default": {}}
        for tag in ARM_ORDER:
            spec = ARMS[tag]
            T = spec["T"]
            a = {"T": T, "dh": spec["dh"], "tile": spec["tile"], "CAP": spec["CAP"],
                 "reps": spec["reps"]}
            chk_s = {kv.get(f"{tag}_CHK") for kv in trials["scalar"]}
            chk_d = {kv.get(f"{tag}_CHK") for kv in trials["default"]}
            us_by = {}
            for mode in ("scalar", "default"):
                us_trials = []
                ms_trials = []
                for kv in trials[mode]:
                    series = rep_series(kv, tag)
                    if not series:
                        continue
                    us_trials.append(median(series) * 1000.0 / T)
                    ms_trials.append(min(series))
                us_by[mode] = us_trials
                per_trial_ms[mode][tag] = ms_trials
                a[f"{mode}_us_per_call_median_of_trials"] = median(us_trials)
                a[f"{mode}_us_per_call_min"] = min(us_trials)
                a[f"{mode}_us_per_call_trials"] = us_trials
            # scalar -> avx512 paired ratio of per-trial per-rep-median us
            ratios = [s / d for s, d in zip(us_by["scalar"], us_by["default"])]
            a["speedup_median_paired"] = median(ratios)
            a["speedup"] = a["scalar_us_per_call_median_of_trials"] / a["default_us_per_call_median_of_trials"]
            a["checksum_scalar"] = sorted(chk_s)[0] if chk_s else None
            a["checksum_default"] = sorted(chk_d)[0] if chk_d else None
            a["checksum_match_values"] = chk_s == chk_d
            res["arms"][tag] = a
            print(f"{tag:10s} dh={spec['dh']:2d} T={T:3d}  scalar {a['scalar_us_per_call_median_of_trials']:7.2f} -> "
                  f"avx512 {a['default_us_per_call_median_of_trials']:7.2f} us/call  x{a['speedup']:.2f} "
                  f"(paired median x{a['speedup_median_paired']:.2f})  chk_match={a['checksum_match_values']}")

        # paired latency ratios (default AVX-512 mode): kvarn vs pc4, kvarn vs f32
        for num, den in PAIRS:
            key = f"{num}_over_{den}"
            ratios = []
            for t in range(args.trials):
                try:
                    ratios.append(per_trial_ms["default"][num][t] / per_trial_ms["default"][den][t])
                except (IndexError, ZeroDivisionError):
                    pass
            med = median(ratios)
            res["paired"][key] = {"paired_ratios": ratios, "median_paired": med}
            print(f"{key:22s} paired ratios {','.join(f'{r:.2f}' for r in ratios)}  median x{med:.2f}")

    out = Path(args.json)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {out}")

    rj = ROOT / "benchmarks" / "results.json"
    try:
        data = json.loads(rj.read_text())
    except Exception:
        data = {}
    data["v1_15_0_release_bench"] = {
        "date_utc": res["date_utc"], "source": "harness/bench_v115.py",
        "raw_file": "benchmarks/v115_release_results.json",
        "simd_level_scalar": res.get("simd_level_scalar"),
        "simd_level_default": res.get("simd_level_default"),
        "arms": {t: {k: res["arms"][t].get(k) for k in
                     ("dh", "T", "tile", "scalar_us_per_call_median_of_trials",
                      "default_us_per_call_median_of_trials", "speedup_median_paired",
                      "checksum_match_values")} for t in ARM_ORDER},
        "paired_default_median": {k: v["median_paired"] for k, v in res["paired"].items()},
    }
    rj.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"updated {rj} (v1_15_0_release_bench)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
