#!/usr/bin/env python3
"""Kerna v1.13.0 release benchmark driver: gdn_verify_tree_i8c AVX-512 head dims.

Builds and runs `benchmarks/v113_i8c_tree.krn` (perfect binary trees over
dh = 8 / 16 / 32 / 48 / 64, 2000 calls per arm, single-threaded DFS)
`--trials` times in two modes of the SAME binary:
  * KERNA_SIMD=scalar  -> the C11 scalar fallback (v1.8.0 code paths)
  * default            -> AVX-512 paths (v1.13.0 dh=8/32/48/64 step +
                          per-column int8 snapshot pack/unpack)
Trial order alternates between modes and every run records /proc/loadavg
(shared 4-vCPU host: the in-run scalar vs AVX-512 ratio is the signal,
absolute times are window specific).

Also compiles and runs a small C probe (`v113_avx_probe.c`) that toggles
g_kerna_simd_mode inside one process and reports, per dh:
  * int8 snapshot code flips / scale bit differences between the scalar and
    AVX-512 per-column pack (must be 0)
  * scalar vs AVX-512 unpack max abs difference
  * scalar vs AVX-512 tree step max abs difference on the state and output

Writes `benchmarks/v113_release_results.json` (+ a `v1_13_0_release_bench`
block in `benchmarks/results.json`).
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

DHS = ["D8", "D16", "D32", "D48", "D64"]
REPS = 2000

PROBE_SRC = r"""
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "kerna.h"

static uint32_t g_st = 2463534242u;
static float rnd(void) {
    g_st = g_st * 1664525u + 1013904223u;
    return ((float)((g_st >> 8) & 0xFFFFFFu) / 8388608.0f) - 1.0f;
}

int main(void) {
    printf("PROBE_HAS_AVX512=%d\n", KERNA_HAS_AVX512);
    int dhs[5] = {8, 16, 32, 48, 64};
    for (int di = 0; di < 5; ++di) {
        int dh = dhs[di];
        int nn = dh * dh;
        static float S[64 * 64], us[64 * 64], uv[64 * 64];
        static float Sa[64 * 64], Sb[64 * 64], qv[64], kv[64], vv[64], oa[64], ob[64];
        static int8_t cs[64 * 64], cv[64 * 64];
        static float scs[64], scv[64];
        for (int i = 0; i < nn; ++i) {
            float v = rnd();
            if (i % 9 == 0) v *= 4.0f;
            if (i % 23 == 0) v *= 0.0f;
            S[i] = v;
        }
        g_kerna_simd_mode = 0;
        kerna_gdn_tree_pack_head_i8c(S, dh, cs, scs);
        g_kerna_simd_mode = 1;
        kerna_gdn_tree_pack_head_i8c(S, dh, cv, scv);
        int code_diff = 0, scale_diff = 0;
        for (int i = 0; i < nn; ++i) if (cs[i] != cv[i]) code_diff++;
        for (int j = 0; j < dh; ++j) if (memcmp(&scs[j], &scv[j], 4) != 0) scale_diff++;
        g_kerna_simd_mode = 0;
        kerna_gdn_tree_unpack_head_i8c(cs, dh, scs, us);
        g_kerna_simd_mode = 1;
        kerna_gdn_tree_unpack_head_i8c(cv, dh, scv, uv);
        float umax = 0.0f;
        for (int i = 0; i < nn; ++i) {
            float d = us[i] - uv[i];
            if (d < 0.0f) d = -d;
            if (d > umax) umax = d;
        }
        /* one tree step: scalar vs the AVX-512 kernel selected for this dh */
        for (int i = 0; i < nn; ++i) { Sa[i] = S[i] * 0.05f; Sb[i] = Sa[i]; }
        for (int i = 0; i < dh; ++i) { qv[i] = rnd() * 0.4f; kv[i] = rnd() * 0.4f; vv[i] = rnd() * 0.4f; }
        float beta = kerna_sigmoidf(rnd()), alpha = kerna_sigmoidf(rnd() * 2.0f + 0.5f);
        g_kerna_simd_mode = 0;
        kerna_gdn_tree_step_scalar(Sa, qv, kv, vv, beta, alpha, oa, dh);
        g_kerna_simd_mode = 1;
#if KERNA_HAS_AVX512
        if (dh == 16) kerna_gdn_tree_step16_avx512(Sb, qv, kv, vv, beta, alpha, ob);
        else if (dh == 8) kerna_gdn_tree_step8_avx512(Sb, qv, kv, vv, beta, alpha, ob);
        else kerna_gdn_tree_step_avx512(Sb, qv, kv, vv, beta, alpha, ob, dh);
#else
        for (int i = 0; i < dh; ++i) { ob[i] = 0.0f; }
#endif
        float smax = 0.0f, omax = 0.0f;
        int sbit_same = 1, obit_same = 1;
        for (int i = 0; i < nn; ++i) {
            float d = Sa[i] - Sb[i];
            if (d < 0.0f) d = -d;
            if (d > smax) smax = d;
            if (memcmp(&Sa[i], &Sb[i], 4) != 0) sbit_same = 0;
        }
        for (int i = 0; i < dh; ++i) {
            float d = oa[i] - ob[i];
            if (d < 0.0f) d = -d;
            if (d > omax) omax = d;
            if (memcmp(&oa[i], &ob[i], 4) != 0) obit_same = 0;
        }
        printf("P_DH%d_CODE_FLIPS=%d\n", dh, code_diff);
        printf("P_DH%d_SCALE_BIT_DIFFS=%d\n", dh, scale_diff);
        printf("P_DH%d_UNPACK_MAXDIFF=%.9g\n", dh, (double)umax);
        printf("P_DH%d_STEP_STATE_MAXDIFF=%.9g\n", dh, (double)smax);
        printf("P_DH%d_STEP_OUT_MAXDIFF=%.9g\n", dh, (double)omax);
        printf("P_DH%d_STEP_STATE_BIT_SAME=%d\n", dh, sbit_same);
        printf("P_DH%d_STEP_OUT_BIT_SAME=%d\n", dh, obit_same);
    }
    return 0;
}
"""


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


def find_cc(explicit):
    cand = explicit or os.environ.get("KERNAC_CC")
    if cand:
        return cand
    for name in ("gcc", "clang", "cc", "zig"):
        for p in os.environ.get("PATH", "").split(":"):
            q = Path(p) / name
            if q.exists():
                return str(q)
    local = Path.home() / ".local/bin/zig"
    return str(local) if local.exists() else None


def cc_cmd(cc):
    return [cc, "cc"] if Path(cc).name.lower().startswith("zig") else [cc]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernac", default=KERNAC)
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--json", default=str(ROOT / "benchmarks" / "v113_release_results.json"))
    args = ap.parse_args()

    env = dict(os.environ)
    env["KERNA_THREADS"] = str(args.threads)
    if args.cc:
        env["KERNAC_CC"] = args.cc

    res = {
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kerna_version": "1.13.0",
        "threads": args.threads,
        "reps_per_arm": REPS,
        "hardware": {
            "cpu_model": next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo")
                               if ln.startswith("model name")), "unknown"),
            "logical_cpus": os.cpu_count(),
            "platform": sys.platform,
        },
        "source": "harness/bench_v113.py",
        "raw_file": "benchmarks/v113_i8c_tree.krn",
        "arms": {},
        "load_windows": [],
        "notes": [
            "same binary for both modes: KERNA_SIMD=scalar forces the C11 scalar fallback, "
            "default uses the v1.13.0 AVX-512 paths; trial order alternates between modes",
            "tree kernels are single-threaded DFS; KERNA_THREADS=1 is pinned",
            "us/call = MS * 1000 / reps; speedup = scalar / avx512 of the same arm",
            "shared busy host: loadavg was high and drifting across this run; speedup_median_paired "
            "is the median of the per-trial adjacent scalar/avx512 ratio (the robust signal), "
            "speedup_min_ms uses the minimum ms of each mode",
        ],
    }

    with tempfile.TemporaryDirectory(prefix="kerna-bench-v113-") as td:
        td = Path(td)
        src = ROOT / "benchmarks" / "v113_i8c_tree.krn"
        binp = td / "v113_i8c_tree"
        p = run([args.kernac, "build", str(src), "-o", str(binp)], env=env)
        if p.returncode != 0:
            print(p.stderr[-3000:])
            raise SystemExit("build failed: v113_i8c_tree.krn")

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
                res["load_windows"].append({"bench": "v113_i8c_tree", "mode": mode, "trial": trial,
                                            "order": list(order), "before": la0, "after": la1})
                trials[mode].append(parse_kv(r.stdout))
                print(f"v113_i8c_tree trial {trial} {mode:7s}: loadavg {la0[0]}->{la1[0]}")
        res["simd_level_scalar"] = trials["scalar"][0].get("SIMD_LEVEL")
        res["simd_level_default"] = trials["default"][0].get("SIMD_LEVEL")

        for tag in DHS:
            a = {"reps": REPS}
            chk_s = {kv.get(f"{tag}_I8C_CHK") for kv in trials["scalar"]}
            chk_d = {kv.get(f"{tag}_I8C_CHK") for kv in trials["default"]}
            ms_by = {}
            for mode in ("scalar", "default"):
                ms_list = [float(kv[f"{tag}_I8C_MS"]) for kv in trials[mode]]
                ms_by[mode] = ms_list
                ms = min(ms_list)
                a[f"{mode}_ms_min"] = ms
                a[f"{mode}_us_per_call"] = ms * 1000.0 / REPS
                a[f"{mode}_ms_trials"] = ms_list
            ratios = [s / d for s, d in zip(ms_by["scalar"], ms_by["default"])]
            ratios_sorted = sorted(ratios)
            n = len(ratios)
            a["paired_ratios"] = ratios
            a["speedup_median_paired"] = (ratios_sorted[n // 2] if n % 2 == 1
                                          else 0.5 * (ratios_sorted[n // 2 - 1] + ratios_sorted[n // 2]))
            a["speedup"] = a["scalar_us_per_call"] / a["default_us_per_call"]
            a["checksum_scalar"] = sorted(chk_s)[0] if chk_s else None
            a["checksum_default"] = sorted(chk_d)[0] if chk_d else None
            a["checksum_match"] = chk_s == chk_d
            a["slots"] = int(float(trials["default"][0].get(f"{tag}_SLOTS", "0")))
            res["arms"][tag] = a
            print(f"{tag:5s} slots {a['slots']}  scalar {a['scalar_us_per_call']:7.2f} -> "
                  f"avx512 {a['default_us_per_call']:7.2f} us/call  x{a['speedup']:.2f} "
                  f"(paired median x{a['speedup_median_paired']:.2f}, ratios "
                  f"{','.join(f'{r:.2f}' for r in ratios)})  chk_match={a['checksum_match']}")

        # ---- C probe: int8 code flips + step parity ----
        cc = find_cc(args.cc)
        probe = {}
        if cc:
            csrc = td / "v113_avx_probe.c"
            cbin = td / "v113_avx_probe"
            csrc.write_text(PROBE_SRC)
            ce = run(cc_cmd(cc) + ["-std=c11", "-O3", "-march=native", "-ffast-math", "-pthread",
                                   "-I", str(ROOT / "runtime"), str(csrc), "-o", str(cbin), "-lm"], env=env)
            if ce.returncode != 0:
                print(ce.stderr[-2000:])
            else:
                rr = run([str(cbin)], env=env)
                probe = parse_kv(rr.stdout)
        res["probe"] = probe
        res["probe_cc"] = Path(cc).name if cc else None
        if probe:
            for dh in (8, 16, 32, 48, 64):
                print(f"probe dh={dh:2d}: code_flips {probe.get(f'P_DH{dh}_CODE_FLIPS')}, "
                      f"scale_bit_diffs {probe.get(f'P_DH{dh}_SCALE_BIT_DIFFS')}, "
                      f"unpack_maxdiff {probe.get(f'P_DH{dh}_UNPACK_MAXDIFF')}, "
                      f"step_state_maxdiff {probe.get(f'P_DH{dh}_STEP_STATE_MAXDIFF')}, "
                      f"step_out_maxdiff {probe.get(f'P_DH{dh}_STEP_OUT_MAXDIFF')}")

    out = Path(args.json)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {out}")

    rj = ROOT / "benchmarks" / "results.json"
    try:
        data = json.loads(rj.read_text())
    except Exception:
        data = {}
    data["v1_13_0_release_bench"] = {
        "date_utc": res["date_utc"], "source": "harness/bench_v113.py",
        "raw_file": "benchmarks/v113_release_results.json",
        "simd_level_scalar": res.get("simd_level_scalar"),
        "simd_level_default": res.get("simd_level_default"),
        "arms": {t: {k: res["arms"][t].get(k) for k in
                     ("scalar_us_per_call", "default_us_per_call", "speedup",
                      "speedup_median_paired", "slots", "checksum_match")} for t in DHS},
        "probe": probe,
    }
    rj.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"updated {rj} (v1_13_0_release_bench)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
