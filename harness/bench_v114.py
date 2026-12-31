#!/usr/bin/env python3
"""Kerna v1.14.0 release benchmark driver: gdn2_scan (Gated DeltaNet-2).

Builds and runs `benchmarks/v114_gdn2.krn` `--trials` times in two modes of
the SAME binary, alternating the trial order:
  * KERNA_SIMD=scalar  -> the C11 scalar path (kerna_gdn2_head_scalar)
  * default            -> the AVX-512 dh=16 path (kerna_gdn2_head16_avx512)
Every run records /proc/loadavg (shared 4-vCPU host: the in-run scalar vs
AVX-512 paired ratio is the signal, absolute times are window specific).

Arms (single-threaded):
  G2_D16   gdn2_scan T=128 D=64 H=4 dh=16   x 24 calls
  GDN_D16  gdn_scan  T=128 D=64 H=4 dh=16   x 24 calls  (scalar-gate reference)
  G2_D32   gdn2_scan T=64  D=64 H=2 dh=32   x 8 calls   (scalar path only)
  G2_D64   gdn2_scan T=32  D=64 H=1 dh=64   x 4 calls   (scalar path only)

Reports, per arm: us/call, scalar -> AVX-512 speedup (min-of-trials and
paired-median), checksum parity between the modes, and for D16 the honest
gdn2_scan / gdn_scan overhead ratio (channel-wise gates vs scalar gates,
both default AVX-512).  Writes benchmarks/v114_release_results.json and adds
a `v1_14_0_release_bench` block to benchmarks/results.json.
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

ARMS = {
    "G2_D16": {"reps": 24, "kind": "gdn2", "T": 128, "D": 64, "H": 4, "dh": 16, "calls": 24},
    "GDN_D16": {"reps": 24, "kind": "gdn_scan", "T": 128, "D": 64, "H": 4, "dh": 16, "calls": 24},
    "G2_D32": {"reps": 8, "kind": "gdn2", "T": 64, "D": 64, "H": 2, "dh": 32, "calls": 8},
    "G2_D64": {"reps": 4, "kind": "gdn2", "T": 32, "D": 64, "H": 1, "dh": 64, "calls": 4},
}
ARM_ORDER = ["G2_D16", "GDN_D16", "G2_D32", "G2_D64"]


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
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--json", default=str(ROOT / "benchmarks" / "v114_release_results.json"))
    args = ap.parse_args()

    env = dict(os.environ)
    env["KERNA_THREADS"] = str(args.threads)
    if args.cc:
        env["KERNAC_CC"] = args.cc

    res = {
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kerna_version": "1.14.0",
        "threads": args.threads,
        "hardware": {
            "cpu_model": next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo")
                               if ln.startswith("model name")), "unknown"),
            "logical_cpus": os.cpu_count(),
            "platform": sys.platform,
        },
        "source": "harness/bench_v114.py",
        "raw_file": "benchmarks/v114_gdn2.krn",
        "arms": {},
        "load_windows": [],
        "notes": [
            "same binary for both modes: KERNA_SIMD=scalar forces the C11 scalar path, "
            "default uses the v1.14.0 AVX-512 dh=16 path; trial order alternates between modes",
            "KERNA_THREADS=1 pins the scan kernels to one thread",
            "us/call = MS * 1000 / calls; speedup = scalar / avx512 of the same arm",
            "G2_D32 / G2_D64 have no AVX-512 path (scalar only) -> speedup ~1.0, reported honestly",
            "gdn2_over_gdn_default = G2_D16 MS / GDN_D16 MS in default mode (per-trial paired): "
            "the cost of channel-wise vs scalar gates when both use the AVX-512 path; "
            "scalar/gdn_scan lacks a scalar-gate AVX-512-only counterpart for other dh",
        ],
    }

    with tempfile.TemporaryDirectory(prefix="kerna-bench-v114-") as td:
        src = ROOT / "benchmarks" / "v114_gdn2.krn"
        binp = Path(td) / "v114_gdn2"
        p = run([args.kernac, "build", str(src), "-o", str(binp)], env=env)
        if p.returncode != 0:
            print(p.stderr[-3000:])
            raise SystemExit("build failed: v114_gdn2.krn")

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
                res["load_windows"].append({"bench": "v114_gdn2", "mode": mode, "trial": trial,
                                            "order": list(order), "before": la0, "after": la1})
                trials[mode].append(parse_kv(r.stdout))
                print(f"v114_gdn2 trial {trial} {mode:7s}: loadavg {la0[0]}->{la1[0]}")
        res["simd_level_scalar"] = trials["scalar"][0].get("SIMD_LEVEL")
        res["simd_level_default"] = trials["default"][0].get("SIMD_LEVEL")

        for tag in ARM_ORDER:
            spec = ARMS[tag]
            reps = spec["reps"]
            a = {"reps": reps, "kind": spec["kind"], "T": spec["T"], "D": spec["D"],
                 "H": spec["H"], "dh": spec["dh"]}
            chk_s = {kv.get(f"{tag}_CHK") for kv in trials["scalar"]}
            chk_d = {kv.get(f"{tag}_CHK") for kv in trials["default"]}
            ms_by = {}
            for mode in ("scalar", "default"):
                ms_list = [float(kv[f"{tag}_MS"]) for kv in trials[mode]]
                ms_by[mode] = ms_list
                ms = min(ms_list)
                a[f"{mode}_ms_min"] = ms
                a[f"{mode}_ms_trials"] = ms_list
                a[f"{mode}_us_per_call"] = ms * 1000.0 / reps
            ratios = [s / d for s, d in zip(ms_by["scalar"], ms_by["default"])]
            a["paired_ratios"] = ratios
            a["speedup_median_paired"] = median(ratios)
            a["speedup"] = a["scalar_us_per_call"] / a["default_us_per_call"]
            a["checksum_scalar"] = sorted(chk_s)[0] if chk_s else None
            a["checksum_default"] = sorted(chk_d)[0] if chk_d else None
            a["checksum_match_values"] = chk_s == chk_d
            res["arms"][tag] = a
            print(f"{tag:8s} {spec['kind']:8s} dh={spec['dh']:2d}  scalar {a['scalar_us_per_call']:8.2f} -> "
                  f"avx512 {a['default_us_per_call']:8.2f} us/call  x{a['speedup']:.2f} "
                  f"(paired median x{a['speedup_median_paired']:.2f})  chk_s={a['checksum_scalar']} "
                  f"chk_d={a['checksum_default']}")

        # honest cost of the channel-wise gates: G2_D16 vs GDN_D16, default mode
        g2 = [float(kv["G2_D16_MS"]) for kv in trials["default"]]
        gn = [float(kv["GDN_D16_MS"]) for kv in trials["default"]]
        ratios = [a / b for a, b in zip(g2, gn)]
        res["gdn2_over_gdn_default"] = {
            "paired_ratios": ratios,
            "median_paired": median(ratios),
            "min_ms_ratio": min(g2) / min(gn),
            "note": "G2_D16 / GDN_D16 default-mode ms, same T/D/H (dh=16); >1 = channel-wise gates cost",
        }
        print(f"gdn2/gdn_scan (default AVX-512) paired ratios "
              f"{','.join(f'{r:.2f}' for r in ratios)}  median x{median(ratios):.2f}")

    out = Path(args.json)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {out}")

    rj = ROOT / "benchmarks" / "results.json"
    try:
        data = json.loads(rj.read_text())
    except Exception:
        data = {}
    data["v1_14_0_release_bench"] = {
        "date_utc": res["date_utc"], "source": "harness/bench_v114.py",
        "raw_file": "benchmarks/v114_release_results.json",
        "simd_level_scalar": res.get("simd_level_scalar"),
        "simd_level_default": res.get("simd_level_default"),
        "arms": {t: {k: res["arms"][t].get(k) for k in
                     ("kind", "dh", "scalar_us_per_call", "default_us_per_call", "speedup",
                      "speedup_median_paired", "checksum_match_values")} for t in ARM_ORDER},
        "gdn2_over_gdn_default_median": res["gdn2_over_gdn_default"]["median_paired"],
    }
    rj.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"updated {rj} (v1_14_0_release_bench)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
