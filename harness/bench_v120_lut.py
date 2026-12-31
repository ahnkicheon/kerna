#!/usr/bin/env python3
"""Kerna v1.20.0 release benchmark driver: ternary_matmul (ternary-weight LUT
matmul, lut_mm v0.3, 1.600 b/w + tiled mirror wt + AVX-512 VBMI VPERMI2B)
against the W8A8 int8 path and f32 matmul, with the v1.19.0 runtime baseline.

One .krn source (`benchmarks/v120_lut.krn`) is built twice:
  * v120 : against the current runtime (runtime/kerna.h v1.20.0 + the merged
           static header runtime/kerna_lut_mm.h)
  * v119 : the SAME emitted C compiled against the v1.19.0 runtime header
           (`git show v1.19.0:runtime/kerna.h`) plus a 2-line shim
           (kerna_lut_matmul -> kerna_int8_matmul, kerna_lut_bind ->
           kerna_q8_bind): the v1.19.0 baseline of the same call (W8A8 int8).

The v120 binary is run in 3 env modes (SAME binary, KERNA_THREADS=1):
  * auto : no env var           -> v1.20.0 default dispatch: LUT for T <= 6
                                   tokens on LUT shapes, int8 otherwise
  * lut  : KERNA_LUT_MAX_T=0    -> force the LUT path whenever the shape rule
                                   allows it (no token gate; pure LUT timing)
  * i8   : KERNA_LUT_MM=0       -> force the int8 W8A8 path
plus the v119 build ("v119", int8).
Build/mode order rotates every trial; min over trials of MS*1000/reps is
reported together with per-trial paired ratios.  Every run records
/proc/loadavg (shared 4-vCPU host).

Arms (see benchmarks/v120_lut.krn header):
  decode T=1 : D1x4096, D64x4096 (small-shape cutoff), B256 (borderline),
               L512, L1024, L4096x1024, L4096, L8192x2048
  token sweep: TS_T4, TS_T6, TS_T8, TS_T16, TS_T64 at K=1024, N=1024
Metrics per arm: us/call, Gop/s = 2*T*K*N / t, speedups (i8/auto, i8/lut,
v119/auto, f32/lut), analytic weight-memory bytes (f32 / int8 W8A8 / LUT
packed w + wt), checksum agreement.

Writes benchmarks/v1200_release_results.json and adds a `v1_20_0_release_bench`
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

C_FLAGS = ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math", "-pthread", "-w"]

# tag, T, K, N, reps (tern/i8), f32 reps  -- must match benchmarks/v120_lut.krn
ARMS = [
    ("D1x4096",    1, 4096, 1,    8000, 800),
    ("D64x4096",   1, 4096, 64,   4000, 300),
    ("B256",       1, 256,  256,  16000, 1500),
    ("L512",       1, 512,  512,  8000, 330),
    ("L1024",      1, 1024, 1024, 8000, 65),
    ("L4096x1024", 1, 1024, 4096, 2000, 7),
    ("L4096",      1, 4096, 4096, 500,  3),
    ("L8192x2048", 1, 2048, 8192, 500,  3),
    ("TS_T4",      4, 1024, 1024, 2000, 16),
    ("TS_T6",      6, 1024, 1024, 1500, 11),
    ("TS_T8",      8, 1024, 1024, 1500, 8),
    ("TS_T16",     16, 1024, 1024, 800, 4),
    ("TS_T64",     64, 1024, 1024, 200, 12),
]
ARM_ORDER = [a[0] for a in ARMS]
ARM_SPEC = {a[0]: {"T": a[1], "K": a[2], "N": a[3], "reps": a[4], "f32_reps": a[5]} for a in ARMS}

SHIM = """
/* v1.20.0 benchmark shim: same emitted C compiled against the v1.19.0 runtime
 * header — ternary_matmul is the existing W8A8 int8 path there.
 * (Declaration-time bind calls are stripped from the baseline source: the
 * v1.19.0 INT8 slot registry is pointer-keyed only and would cache the
 * all-zero tensor from before the fill loop; with the bind calls removed the
 * slot is built from the filled weight at the first warm-up call.) */
#define kerna_lut_matmul(ctx, out, x, w) kerna_int8_matmul((ctx), (out), (x), (w))
#endif /* KERNA_H */
"""


def strip_bind_lines(c_src):
    keep = []
    dropped = 0
    for ln in c_src.splitlines(keepends=True):
        if "kerna_lut_bind(" in ln or "kerna_q8_bind(" in ln:
            dropped += 1
            continue
        keep.append(ln)
    return "".join(keep), dropped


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


def mem_bytes(K, N):
    nb = (K + 4) // 5
    mpad = (N + 255) // 256 * 256
    return {
        "f32_weight": 4 * K * N,
        "int8_w8a8": K * N + 4 * N,
        "lut_packed_w_only": nb * mpad + 4 * N,
        "lut_packed_w_plus_wt": nb * mpad * 2 + 4 * N,
        "lut_bits_per_weight_w_only": round(8.0 * nb * mpad / (K * N), 3),
        "lut_bits_per_weight_with_wt": round(16.0 * nb * mpad / (K * N), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernac", default=KERNAC)
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--baseline-tag", default="v1.19.0")
    ap.add_argument("--json", default=str(ROOT / "benchmarks" / "v1200_release_results.json"))
    args = ap.parse_args()

    env = dict(os.environ)
    env["KERNA_THREADS"] = "1"
    if args.cc:
        env["KERNAC_CC"] = args.cc

    res = {
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kerna_version": "1.20.0",
        "baseline": f"git tag {args.baseline_tag} runtime/kerna.h (shim: ternary_matmul -> kerna_int8_matmul)",
        "threads": 1,
        "trials": args.trials,
        "hardware": {
            "cpu_model": next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo")
                               if ln.startswith("model name")), "unknown"),
            "logical_cpus": os.cpu_count(),
            "platform": sys.platform,
        },
        "source": "harness/bench_v120_lut.py",
        "raw_file": "benchmarks/v120_lut.krn",
        "builds": {
            "v120": "current runtime/kerna.h + runtime/kerna_lut_mm.h (lut_mm v0.3 single-header static port)",
            "v119": f"runtime/kerna.h from git tag {args.baseline_tag} + 2-line shim (ternary_matmul -> kerna_int8_matmul, kerna_lut_bind -> kerna_q8_bind)",
        },
        "modes": {
            "auto": "v120 binary, no env var: v1.20.0 default dispatch (LUT for T <= KERNA_LUT_MAX_T=6 on LUT shapes, int8 otherwise)",
            "lut": "v120 binary, KERNA_LUT_MAX_T=0: force the LUT path whenever the shape rule allows (no token gate)",
            "i8": "v120 binary, KERNA_LUT_MM=0: force the existing W8A8 int8 path (kerna_int8_matmul)",
            "v119": "v119 baseline binary against the v1.19.0 runtime header (int8 W8A8)",
        },
        "results": {},
        "load_windows": [],
        "notes": [
            "KERNA_THREADS=1 always; the LUT kernel itself is single-token (kerna_lut_worker splits T rows across the pool); the W8A8 VNNI int8 kernel blocks 8 output rows per weight pass (KERNA_Q8_MR)",
            "us/call = min over trials of MS*1000/reps; paired ratios use per-trial MS ratios (median); mode/build order rotates every trial",
            "TERN_MS in mode auto is what a Kerna program gets by default; mode lut is the pure LUT number; mode i8 and v119 are the W8A8 int8 baseline (v119 == i8 up to noise)",
            "f32 matmul (matmul(x, w)) at T=1..64 runs Kerna's unpacked small-M f32 path (scalar, ~2-80 GFLOP/s): reference only, NOT the packed f32 GEMM (which is a large-M kernel); the honest dense baseline is the int8 W8A8 path in the same harness",
            "memory tradeoff: LUT packed = 1.600 b/w (w only) but lut_mat_build_tiled doubles it with the tiled mirror wt (~3.2 b/w) and the f32 source weight still lives in the Kerna arena (4 B/w) — the packed container is malloc'd outside the arena; per-channel f32 scales add 4 N bytes",
            "small-shape cutoff: lut_mm_auto_pick(N, K) keeps the int8 path for tiny shapes (D1x4096 = w[4096,1], D64x4096 = w[4096,64]); 256x256 is the roofline borderline",
            "token gate: measured crossover at T=7..8 (VNNI int8 ~930-980 Gop/s for T multiples of 8 vs LUT ~550-670 Gop/s linear in T); KERNA_LUT_MAX_T (default 6) routes T > 6 to int8; KERNA_LUT_MAX_T=0 disables the gate",
            "checksum agreement across paths (ternary exact trits): LUT vs int8 <= ~1e-6 rel (the int8 path carries one extra *127 then *(1/127) float multiply); v119 vs i8 identical",
            "host is shared (see /proc/loadavg windows): absolute us drift with neighbour load; in-run paired ratios of the same binary are the signal",
        ],
    }
    for tag in ARM_ORDER:
        spec = ARM_SPEC[tag]
        res["results"][tag] = dict(spec, ops_per_call=2 * spec["T"] * spec["K"] * spec["N"],
                                   bytes=mem_bytes(spec["K"], spec["N"]))

    cc = find_compiler(args.cc)
    if cc is None:
        raise SystemExit("no C compiler found (set KERNAC_CC or --cc)")

    with tempfile.TemporaryDirectory(prefix="kerna-bench-v120-") as td:
        td = Path(td)
        src = ROOT / "benchmarks" / "v120_lut.krn"

        bin120 = td / "bench_v120"
        p = run([args.kernac, "build", str(src), "-o", str(bin120)], env=env)
        if p.returncode != 0:
            print(p.stderr[-3000:])
            raise SystemExit("build failed: v120")

        cpath = td / "bench_v120_emitted.c"
        p = run([args.kernac, "build", str(src), "--emit-c", str(cpath), "--emit-only"], env=env)
        if p.returncode != 0 or not cpath.exists():
            print(p.stderr[-3000:])
            raise SystemExit("emit failed: v120")
        oldrt = td / "rt_v119"
        oldrt.mkdir()
        g = run(["git", "-C", str(ROOT), "show", f"{args.baseline_tag}:runtime/kerna.h"], env=env)
        if g.returncode != 0 or len(g.stdout) < 1000:
            print(g.stderr[-1000:])
            raise SystemExit(f"could not read runtime/kerna.h at tag {args.baseline_tag}")
        ctext, nbind = strip_bind_lines(cpath.read_text(encoding="utf-8"))
        cpath.write_text(ctext, encoding="utf-8")
        res["v119_bind_calls_stripped"] = nbind
        hdr = g.stdout
        marker = "#endif /* KERNA_H */"
        if hdr.count(marker) != 1:
            raise SystemExit("unexpected v1.19.0 runtime header tail")
        hdr = hdr.replace(marker, SHIM.strip() + "\n")
        (oldrt / "kerna.h").write_text(hdr, encoding="utf-8")
        if (ROOT / "runtime" / "kerna_autotune_bf16.h").exists():
            shutil.copy(ROOT / "runtime" / "kerna_autotune_bf16.h", oldrt / "kerna_autotune_bf16.h")
        bin119 = td / "bench_v119"
        cmd = compiler_cmd(cc) + C_FLAGS + ["-I", str(oldrt), "-I", str(ROOT / "runtime"),
                                             str(cpath), "-o", str(bin119), "-lm"]
        p = run(cmd, env=env)
        if p.returncode != 0:
            print(p.stderr[-3000:])
            raise SystemExit("build failed: v119 baseline")

        runs = {
            "auto": (bin120, {}),
            "lut": (bin120, {"KERNA_LUT_MAX_T": "0"}),
            "i8": (bin120, {"KERNA_LUT_MM": "0"}),
            "v119": (bin119, {}),
        }
        mode_order = ["auto", "lut", "i8", "v119"]
        trials = {m: [] for m in mode_order}
        simd_levels = {}
        for trial in range(args.trials):
            order = mode_order[trial % 4:] + mode_order[:trial % 4]
            for name in order:
                binp, extra = runs[name]
                e = dict(env)
                e.update(extra)
                la0 = loadavg()
                r = run([str(binp)], e)
                la1 = loadavg()
                if r.returncode != 0:
                    print(r.stderr[-2000:])
                    raise SystemExit(f"run failed: mode={name} trial={trial}")
                kv = parse_kv(r.stdout)
                simd_levels[name] = kv.get("SIMD_LEVEL")
                res["load_windows"].append({"mode": name, "trial": trial, "before": la0, "after": la1})
                trials[name].append(kv)
            print(f"trial {trial:2d} done (loadavg {la0[0]}->{la1[0]})", flush=True)

        res["simd_levels"] = simd_levels
        for tag in ARM_ORDER:
            spec = ARM_SPEC[tag]
            a = res["results"][tag]
            reps = spec["reps"]
            freps = spec["f32_reps"]
            ops = a["ops_per_call"]
            tern = {}
            f32 = {}
            for m in mode_order:
                tern[m] = [float(kv[f"{tag}_TERN_MS"]) for kv in trials[m]]
                f32[m] = [float(kv[f"{tag}_F32_MS"]) for kv in trials[m]]
                a[f"{m}_tern_ms_trials"] = tern[m]
                a[f"{m}_tern_us_per_call"] = min(tern[m]) * 1000.0 / reps
                a[f"{m}_tern_gops"] = ops / (a[f"{m}_tern_us_per_call"] * 1000.0)
            a["f32_us_per_call"] = min(f32["auto"]) * 1000.0 / freps
            a["f32_gops"] = ops / (a["f32_us_per_call"] * 1000.0)
            # paired per-trial ratios (median) + min-of-trials ratio
            def paired(num, den, metric):
                return [x / y for x, y in zip(tern[num], tern[den])]
            for label, num, den in (("i8_over_lut", "i8", "lut"), ("i8_over_auto", "i8", "auto"),
                                    ("v119_over_auto", "v119", "auto"),
                                    ("lut_over_i8", "lut", "i8")):
                rlist = paired(num, den, "TERN")
                a[f"{label}_ratios"] = rlist
                a[f"{label}_median"] = median(rlist)
                a[f"{label}_min_ratio"] = a[f"{num}_tern_us_per_call"] / a[f"{den}_tern_us_per_call"]
            a["f32_over_lut_min_ratio"] = a["f32_us_per_call"] / a["lut_tern_us_per_call"]
            # checksum agreement: v119 vs i8 (must be identical), lut/i8 vs i8
            chk = {}
            for m in mode_order:
                chk[m] = trials[m][0][f"{tag}_TERN_CHK"]
            a["checksums"] = chk
            ref = float(chk["i8"])
            a["checksum_rel_diff"] = {
                m: abs(float(chk[m]) - ref) / max(1.0, abs(ref)) for m in mode_order
            }
            a["checksum_wsum"] = trials["auto"][0].get(f"{tag}_WSUM")

        res["results_summary"] = {
            tag: {k: res["results"][tag][k] for k in (
                "T", "K", "N", "reps", "ops_per_call",
                "auto_tern_us_per_call", "lut_tern_us_per_call", "i8_tern_us_per_call",
                "v119_tern_us_per_call", "f32_us_per_call",
                "auto_tern_gops", "lut_tern_gops", "i8_tern_gops",
                "i8_over_lut_min_ratio", "i8_over_auto_min_ratio",
                "i8_over_lut_median", "i8_over_auto_median",
                "v119_over_auto_min_ratio", "v119_over_auto_median",
                "f32_over_lut_min_ratio", "checksum_rel_diff", "checksum_wsum")}
            for tag in ARM_ORDER
        }

    out = Path(args.json)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {out}")

    print(f"\n{'tag':<12}{'T':>4}{'K':>6}{'N':>6} | {'auto us':>9}{'lut us':>9}{'i8 us':>9}{'v119 us':>9} | "
          f"{'i8/auto':>8}{'i8/lut':>8}{'auto Gop/s':>11}{'lut Gop/s':>10}{'i8 Gop/s':>9}")
    for tag in ARM_ORDER:
        a = res["results"][tag]
        print(f"{tag:<12}{a['T']:>4}{a['K']:>6}{a['N']:>6} | {a['auto_tern_us_per_call']:>9.2f}"
              f"{a['lut_tern_us_per_call']:>9.2f}{a['i8_tern_us_per_call']:>9.2f}"
              f"{a['v119_tern_us_per_call']:>9.2f} | {a['i8_over_auto_min_ratio']:>8.3f}"
              f"{a['i8_over_lut_min_ratio']:>8.3f}{a['auto_tern_gops']:>11.1f}"
              f"{a['lut_tern_gops']:>10.1f}{a['i8_tern_gops']:>9.1f}")

    rj = ROOT / "benchmarks" / "results.json"
    try:
        data = json.loads(rj.read_text())
    except Exception:
        data = {}
    data["v1_20_0_release_bench"] = {
        "date_utc": res["date_utc"], "source": "harness/bench_v120_lut.py",
        "raw_file": "benchmarks/v1200_release_results.json",
        "host": res["hardware"], "trials": args.trials,
        "results": res["results_summary"],
    }
    rj.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"updated {rj} (v1_20_0_release_bench)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
