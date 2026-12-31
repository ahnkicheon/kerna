#!/usr/bin/env python3
"""Kerna v1.22.0 release benchmark driver: tiled-only single layout
(no `wt` mirror copy) vs the v1.21.0 tiled runtime (w + wt).

  * SAME .krn (`benchmarks/v122_lut.krn`, arms identical to v121_lut.krn,
    BT128 now 30 reps) is built twice:
      - v1.22.0 runtime (this tree)      -> modes: lut / i8 / auto
      - v1.21.0 runtime (--baseline-root, tag v1.21.0 export)
                                         -> mode:  v121 (KERNA_LUT_MAX_T=0,
                                            LUT forced, ortho tiled mirror wt)
  * per (threads, mode) whole-process runs at KERNA_THREADS = 1, 2, 4; mode and
    thread order rotate every trial; min over trials of MS*1000/reps is
    reported together with per-trial paired ratios (v1.22 lut / v1.21 v121)
    and /proc/loadavg before/after every run (shared 4-vCPU host).
  * a small C probe (`harness/memprobe_v122.c`) reports the exact container
    bytes the runtime owns (slot->packed_bytes, slot->L.trows, scales),
    bits/weight, the ratio vs dense int8 and vs the v1.21.0 tiled container,
    the process VmRSS delta across the container build, and the roofline
    prediction.

Writes benchmarks/v1220_release_results.json and adds a
`v1_22_0_release_bench` block to benchmarks/results.json.
"""

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNAC = str(ROOT / "kernac")
C_FLAGS = ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math", "-pthread", "-w"]

# tag, T, K, N, reps, weight key -- must match benchmarks/v122_lut.krn
ARMS = [
    ("S512",          1,   512,   512,  6000, "W512"),
    ("S1024",         1,   1024,  1024, 3000, "W1024"),
    ("S4096x1024",    1,   1024,  4096, 800,  "W1024x4096"),
    ("S4096",         1,   4096,  4096, 120,  "W4096"),
    ("S8192x2048",    1,   2048,  8192, 120,  "W2048x8192"),
    ("S16384x512",    1,   16384, 512,  120,  "W16384x512"),
    ("S4096x256",     1,   4096,  256,  1500, "W4096x256"),
    ("BT2",           2,   1024,  1024, 1500, "W1024"),
    ("BT4",           4,   1024,  1024, 800,  "W1024"),
    ("BT6",           6,   1024,  1024, 600,  "W1024"),
    ("BT7",           7,   1024,  1024, 500,  "W1024"),
    ("BT8",           8,   1024,  1024, 450,  "W1024"),
    ("BT9",           9,   1024,  1024, 400,  "W1024"),
    ("BT12",          12,  1024,  1024, 300,  "W1024"),
    ("BT16",          16,  1024,  1024, 250,  "W1024"),
    ("BT17",          17,  1024,  1024, 180,  "W1024"),
    ("BT18",          18,  1024,  1024, 180,  "W1024"),
    ("BT19",          19,  1024,  1024, 180,  "W1024"),
    ("BT20",          20,  1024,  1024, 180,  "W1024"),
    ("BT21",          21,  1024,  1024, 180,  "W1024"),
    ("BT22",          22,  1024,  1024, 180,  "W1024"),
    ("BT23",          23,  1024,  1024, 180,  "W1024"),
    ("BT24",          24,  1024,  1024, 120,  "W1024"),
    ("BT64",          64,  1024,  1024, 50,   "W1024"),
    ("BT128",         128, 1024,  1024, 30,   "W1024"),
    ("P64_4096x1024", 64,  1024,  4096, 15,   "W1024x4096"),
]
ARM_ORDER = [a[0] for a in ARMS]
ARM_SPEC = {a[0]: {"T": a[1], "K": a[2], "N": a[3], "reps": a[4], "weight": a[5]} for a in ARMS}
DECODE_ARMS = [a[0] for a in ARMS if a[1] == 1]
BOUNDARY_ARMS = ["S1024"] + [a[0] for a in ARMS if a[0].startswith("BT")]
MEM_SHAPES = [("1024x1024", 1024, 1024), ("4096x4096", 4096, 4096), ("16384x512", 16384, 512),
              ("4096x256", 4096, 256), ("2048x8192", 2048, 8192)]

# For v1.22 binary; the baseline binary (v1.21.0 runtime) runs with "v121" env.
MODES = {
    "v121": {"KERNA_LUT_MAX_T": "0"},                         # baseline binary only
    "lut":  {"KERNA_LUT_MAX_T": "0"},                         # v1.22 LUT forced (tiled-only w)
    "i8":   {"KERNA_LUT_MM": "0"},                            # v1.22 W8A8 VNNI int8
    "auto": {},                                               # v1.22 default dispatch
}
MODE_ORDER = ["v121", "lut", "i8", "auto"]
CLEAR_ENV = ("KERNA_LUT_MAX_T", "KERNA_LUT_COMPACT", "KERNA_LUT_MM")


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
    int8 = K * N + 4 * N
    v121 = nb * mpad * 2 + 4 * N
    v122 = nb * mpad + 4 * N
    return {
        "f32_weight": 4 * K * N,
        "int8_w8a8": int8,
        "v122_tiled_only_container": v122,
        "v122_packed": nb * mpad,
        "v121_tiled_container": v121,
        "v121_over_v122": round(v121 / v122, 4),
        "v122_bits_per_weight": round(8.0 * nb * mpad / (K * N), 4),
        "v121_bits_per_weight": round(16.0 * nb * mpad / (K * N), 4),
        "int8_over_v122": round(int8 / v122, 3),
    }


def run_memprobe(cc, env, td):
    src = ROOT / "harness" / "memprobe_v122.c"
    binp = td / "memprobe_v122"
    p = run(compiler_cmd(cc) + C_FLAGS + ["-I", str(ROOT / "runtime"), str(src), "-o", str(binp), "-lm"], env)
    if p.returncode != 0:
        print(p.stderr[-2000:])
        raise SystemExit("build failed: memprobe_v122")
    out = {}
    for name, K, N in MEM_SHAPES:
        e = dict(env)
        for k in CLEAR_ENV:
            e.pop(k, None)
        e["KERNA_THREADS"] = "1"
        r = run([str(binp), str(K), str(N)], e)
        if r.returncode != 0:
            print(r.stderr[-2000:])
            raise SystemExit(f"memprobe failed {name}")
        kv = None
        for ln in r.stdout.splitlines():
            if ln.startswith("SHAPE="):
                kv = dict(x.split("=", 1) for x in ln.split())
        if kv is None:
            raise SystemExit(f"memprobe no SHAPE line {name}")
        out[name] = {
            "ready": int(kv["READY"]), "trows": int(kv["TROWS"]),
            "packed_bytes": int(kv["PACKED_BYTES"]), "nb": int(kv["NB"]), "mpad": int(kv["MPAD"]),
            "w_bytes": int(kv["W_BYTES"]), "v121_tiled_bytes": int(kv["V121_TILED_BYTES"]),
            "scale_bytes": int(kv["SCALE_BYTES"]),
            "container_bytes": int(kv["CONTAINER_BYTES"]),
            "bits_per_weight": float(kv["BITS_PER_WEIGHT"]),
            "int8_bytes": int(kv["INT8_BYTES"]),
            "int8_over_lut": float(kv["INT8_OVER_LUT"]),
            "v121_over_v122": float(kv["V121_OVER_V122"]),
            "rss_delta_kb": int(kv["RSS_DELTA_KB"]),
            "pred_has": int(kv["PRED_HAS"]), "pred_pick": int(kv["PRED_PICK"]),
            "pred_lut_us": float(kv["PRED_LUT_US"]), "pred_dense_us": float(kv["PRED_DENSE_US"]),
        }
    return out


def host_info():
    cpu_model = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo")
                      if ln.startswith("model name")), "unknown")
    memtotal = next((ln.split(":", 1)[1].strip() for ln in open("/proc/meminfo")
                     if ln.startswith("MemTotal")), "unknown")
    return {"cpu_model": cpu_model, "logical_cpus": os.cpu_count(),
            "mem_total": memtotal, "platform": sys.platform}


def collect(args, cenv, cc, threads_list, trials, modes, attempts):
    with tempfile.TemporaryDirectory(prefix="kerna-bench-v122-") as td:
        td = Path(td)
        mem = None
        if not args.skip_mem:
            mem = run_memprobe(cc, cenv, td)
            print("memprobe done", flush=True)
        src = ROOT / "benchmarks" / "v122_lut.krn"
        bin_new = td / "bench_v122"
        p = run([args.kernac, "build", str(src), "-o", str(bin_new)], cenv)
        if p.returncode != 0:
            print(p.stderr[-3000:])
            raise SystemExit("build failed: bench_v122")
        base_root = Path(args.baseline_root) if args.baseline_root else None
        bin_base = None
        if base_root is not None:
            b_kernac = str(base_root / "kernac")
            bin_base = td / "bench_v121"
            pb = run(["python3", b_kernac, "build", str(src), "-o", str(bin_base)], cenv)
            if pb.returncode != 0:
                print(pb.stderr[-3000:])
                raise SystemExit("build failed: baseline v1.21 bench")
        bins = {"v121": bin_base, "lut": bin_new, "i8": bin_new, "auto": bin_new}
        raw = {}
        npass = max(trials, attempts)
        la0 = la1 = ["?", "?", "?"]
        for pidx in range(npass):
            order = [(th, m) for th in threads_list for m in modes]
            rot = (pidx * 7) % len(order)
            order = order[rot:] + order[:rot]
            if pidx % 2 == 1:
                order = order[::-1]
            for th, m in order:
                if bins[m] is None:
                    raise SystemExit(f"mode {m} needs --baseline-root (v1.21.0 runtime)")
                e = dict(cenv)
                e["KERNA_THREADS"] = str(th)
                for k, v in MODES[m].items():
                    e[k] = v
                for k in CLEAR_ENV:
                    if k not in MODES[m]:
                        e.pop(k, None)
                la0 = loadavg()
                w0 = time.monotonic()
                r = run([str(bins[m])], e)
                wall = time.monotonic() - w0
                la1 = loadavg()
                if r.returncode != 0:
                    print(r.stderr[-2000:])
                    raise SystemExit(f"run failed: thread={th} mode={m} pass={pidx}")
                kv = parse_kv(r.stdout)
                trial_us = {}
                for t in ARM_ORDER:
                    ms = float(kv[f"{t}_TERN_MS"])
                    trial_us[t] = ms * 1000.0 / ARM_SPEC[t]["reps"]
                raw.setdefault(f"{th}|{m}", []).append(
                    {"us": trial_us, "chk": {t: kv.get(f"{t}_CHK") for t in ARM_ORDER},
                     "wall": round(wall, 3), "pass": pidx, "load_before": la0, "load_after": la1})
            print(f"pass {pidx:2d}/{npass - 1} done (loadavg {la0[0]}->{la1[0]})", flush=True)
    load_windows = []
    for key, tr in raw.items():
        if len(tr) > trials:
            keep = sorted(range(len(tr)), key=lambda i: tr[i]["wall"])[:trials]
            keep = sorted(keep)
            raw[key] = [tr[i] for i in keep]
        th_s, m_s = key.split("|")
        for i, x in enumerate(raw[key]):
            load_windows.append({"trial": i, "threads": int(th_s), "mode": m_s,
                                 "load_before": x["load_before"], "load_after": x["load_after"]})
    return {"threads": list(threads_list), "trials": trials, "trials_raw": raw,
            "load_windows": load_windows, "memory_probe": mem}


def analyze(args, part, date_utc):
    threads_list = part["threads"]
    trials = part["trials"]
    raw = part["trials_raw"]
    load_windows = part["load_windows"]
    res = {
        "date_utc": date_utc,
        "kerna_version": "1.22.0",
        "baseline_version": "1.21.0",
        "threads": threads_list,
        "trials": trials,
        "hardware": host_info(),
        "source": "harness/bench_v122_lut.py",
        "raw_file": "benchmarks/v122_lut.krn",
        "modes": {
            "v121": "v1.21.0 runtime binary, KERNA_LUT_MAX_T=0: LUT forced, tiled container w + wt (2x nb*Mpad, 3.203 b/w)",
            "lut":  "v1.22.0 runtime binary, KERNA_LUT_MAX_T=0: LUT forced, tiled-only single container w (nb*Mpad, 1.600 b/w, no wt)",
            "i8":   "v1.22.0 runtime binary, KERNA_LUT_MM=0: W8A8 VNNI int8 path",
            "auto": "v1.22.0 runtime binary, no env: default dispatch (thread-aware token gate T <= max(7, 4*nth) + ragged int8 edge clause)",
        },
        "arms": {t: dict(ARM_SPEC[t], ops_per_call=2 * ARM_SPEC[t]["T"] * ARM_SPEC[t]["K"] * ARM_SPEC[t]["N"],
                         bytes=mem_bytes(ARM_SPEC[t]["K"], ARM_SPEC[t]["N"])) for t in ARM_ORDER},
        "notes": [
            "us/call = whole ternary_matmul call (per-token absmax quantize + matmul + dequant + arena tensor alloc/restore), min over trials of MS*1000/reps",
            "v121 vs lut are the SAME .krn source built against the v1.21.0 runtime export and this v1.22.0 tree; both run with KERNA_LUT_MAX_T=0 (LUT forced), so the only difference is the container layout (w+wt tiled mirror vs tiled-only single w)",
            "mode and thread order rotate every trial; host is shared (4 vCPUs): loadavg is recorded before/after every run and per-trial paired ratios are the signal",
            "lut_over_v121 = us(v1.22 lut) / us(v1.21 v121): > 1 means v1.22 is slower on that arm; regression_pct = (ratio - 1) * 100",
            "auto_over_best compares the v1.22 default dispatch against the best of lut / i8 on the same binary",
        ],
    }
    if part.get("memory_probe"):
        res["memory_probe"] = part["memory_probe"]

    agg = {}
    for th in threads_list:
        agg[th] = {}
        for m in MODE_ORDER:
            tr = raw[f"{th}|{m}"]
            agg[th][m] = {}
            for t in ARM_ORDER:
                us = [x["us"][t] for x in tr]
                agg[th][m][t] = {
                    "us_min": min(us),
                    "us_median": median(us),
                    "gops_min": (2.0 * ARM_SPEC[t]["T"] * ARM_SPEC[t]["K"] * ARM_SPEC[t]["N"]) / (min(us) * 1000.0),
                    "us_trials": us,
                }
    checksums = {str(th): {m: raw[f"{th}|{m}"][0]["chk"] for m in MODE_ORDER} for th in threads_list}

    def paired_ratios(th, num, den):
        out = {}
        for t in ARM_ORDER:
            a = raw[f"{th}|{num}"]
            b = raw[f"{th}|{den}"]
            rr = [x["us"][t] / y["us"][t] for x, y in zip(a, b)]
            out[t] = {"median": median(rr), "min_ratio": agg[th][num][t]["us_min"] / agg[th][den][t]["us_min"],
                      "ratios": rr}
        return out

    res["results"] = {str(th): {m: agg[th][m] for m in MODE_ORDER} for th in threads_list}
    res["paired"] = {}
    for th in threads_list:
        res["paired"][str(th)] = {
            "lut_over_v121": paired_ratios(th, "lut", "v121"),
            "i8_over_lut": paired_ratios(th, "i8", "lut"),
            "auto_over_lut": paired_ratios(th, "auto", "lut"),
            "auto_over_i8": paired_ratios(th, "auto", "i8"),
        }
    res["checksums"] = checksums
    res["checksums_agree_v121_vs_lut"] = all(
        checksums[str(th)]["v121"] == checksums[str(th)]["lut"] for th in threads_list)
    res["loadavg"] = {
        "first": load_windows[0]["load_before"] if load_windows else None,
        "last": load_windows[-1]["load_after"] if load_windows else None,
        "min_1m": min(float(w["load_before"][0]) for w in load_windows) if load_windows else None,
        "max_1m": max(max(float(w["load_before"][0]), float(w["load_after"][0])) for w in load_windows) if load_windows else None,
        "mean_1m": round(sum(0.5 * (float(w["load_before"][0]) + float(w["load_after"][0])) for w in load_windows) / max(1, len(load_windows)), 3),
        "windows": len(load_windows),
        "window_list": load_windows,
    }

    def arm_row(th, t):
        r = {"T": ARM_SPEC[t]["T"], "K": ARM_SPEC[t]["K"], "N": ARM_SPEC[t]["N"], "reps": ARM_SPEC[t]["reps"]}
        for m in MODE_ORDER:
            r[f"{m}_us"] = agg[th][m][t]["us_min"]
            r[f"{m}_gops"] = agg[th][m][t]["gops_min"]
        v121_us = agg[th]["v121"][t]["us_min"]
        lut_us = agg[th]["lut"][t]["us_min"]
        i8_us = agg[th]["i8"][t]["us_min"]
        best = min(lut_us, i8_us)
        r["lut_over_v121"] = lut_us / v121_us
        r["lut_over_v121_paired_median"] = res["paired"][str(th)]["lut_over_v121"][t]["median"]
        r["regression_pct"] = (r["lut_over_v121"] - 1.0) * 100.0
        r["i8_over_lut"] = i8_us / lut_us
        r["auto_over_best"] = agg[th]["auto"][t]["us_min"] / best
        r["best_forced"] = "lut" if best == lut_us else "i8"
        return r

    summary = {str(th): {t: arm_row(th, t) for t in ARM_ORDER} for th in threads_list}
    res["results_summary"] = summary
    res["regression_check"] = {
        str(th): {
            "max_lut_over_v121": max(summary[str(th)][t]["lut_over_v121"] for t in ARM_ORDER),
            "worst_arm": max(ARM_ORDER, key=lambda t: summary[str(th)][t]["lut_over_v121"]),
            "median_lut_over_v121": median([summary[str(th)][t]["lut_over_v121"] for t in ARM_ORDER]),
            "arms_over_1p05": [t for t in ARM_ORDER if summary[str(th)][t]["lut_over_v121"] > 1.05],
        } for th in threads_list
    }

    out = Path(args.json)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {out}")

    print(f"\n== v1.22 tiled-only vs v1.21 tiled wt (decode T=1) ==  loadavg 1m "
          f"{res['loadavg']['min_1m']}..{res['loadavg']['max_1m']} mean {res['loadavg']['mean_1m']}")
    for th in threads_list:
        print(f"-- KERNA_THREADS={th}")
        print(f"{'arm':<13}{'K':>6}{'N':>6} | {'v121 us':>9}{'v122 us':>9}{'v122/v121':>10}{'reg%':>7}"
              f"{'v121 Gop':>9}{'v122 Gop':>9} | {'i8 us':>9}{'lut/i8':>7} | {'auto us':>9}{'auto/best':>9}")
        for t in DECODE_ARMS:
            r = summary[str(th)][t]
            print(f"{t:<13}{r['K']:>6}{r['N']:>6} | {r['v121_us']:>9.2f}{r['lut_us']:>9.2f}"
                  f"{r['lut_over_v121']:>10.3f}{r['regression_pct']:>7.2f}"
                  f"{r['v121_gops']:>9.1f}{r['lut_gops']:>9.1f} | {r['i8_us']:>9.2f}{r['i8_over_lut']:>7.2f}"
                  f" | {r['auto_us']:>9.2f}{r['auto_over_best']:>9.3f}")

    print("\n== T sweep K=N=1024 (T=1..128): us/call, v1.22 lut vs v1.21 v121 vs i8 vs auto ==")
    for th in threads_list:
        print(f"-- KERNA_THREADS={th}")
        print(f"{'T':>4} | {'v121 us':>9}{'v122 us':>9}{'v122/v121':>10}{'reg%':>7} | {'i8 us':>9}{'auto us':>9}{'auto/best':>9}{'best':>5}")
        for t in BOUNDARY_ARMS:
            r = summary[str(th)][t]
            print(f"{r['T']:>4} | {r['v121_us']:>9.2f}{r['lut_us']:>9.2f}{r['lut_over_v121']:>10.3f}"
                  f"{r['regression_pct']:>7.2f} | {r['i8_us']:>9.2f}{r['auto_us']:>9.2f}"
                  f"{r['auto_over_best']:>9.3f}{r['best_forced']:>5}")
    for th in threads_list:
        r = summary[str(th)]["P64_4096x1024"]
        print(f"PREFILL T=64 4096x1024 {th}T: v121 {r['v121_us']:.1f}  v122 {r['lut_us']:.1f} "
              f"(ratio {r['lut_over_v121']:.3f})  i8 {r['i8_us']:.1f}  auto {r['auto_us']:.1f}")

    if res.get("memory_probe"):
        mp = res["memory_probe"]
        print("\n== MEMORY (runtime slot accounting + RSS delta, v1.22 tiled-only) ==")
        print(f"{'shape':<11}{'trows':>6}{'packed B':>11}{'scale B':>8}{'b/w':>7}{'v121 B':>11}{'int8 B':>11}"
              f"{'int8/LUT':>9}{'v121/v122':>10}{'RSS KB':>8}{'pred lut us':>12}{'pred dense us':>14}")
        for name, _, _ in MEM_SHAPES:
            d = mp[name]
            tot = d["packed_bytes"] + d["scale_bytes"]
            print(f"{name:<11}{d['trows']:>6}{d['packed_bytes']:>11}{d['scale_bytes']:>8}{d['bits_per_weight']:>7.4f}"
                  f"{d['v121_tiled_bytes']:>11}{d['int8_bytes']:>11}{d['int8_bytes'] / tot:>9.2f}"
                  f"{d['v121_over_v122']:>10.3f}{d['rss_delta_kb']:>8.0f}{d['pred_lut_us']:>12.2f}{d['pred_dense_us']:>14.2f}")

    rj = ROOT / "benchmarks" / "results.json"
    try:
        data = json.loads(rj.read_text())
    except Exception:
        data = {}
    data["v1_22_0_release_bench"] = {
        "date_utc": res["date_utc"], "source": "harness/bench_v122_lut.py",
        "raw_file": "benchmarks/v1220_release_results.json",
        "host": res["hardware"], "trials": trials, "threads": threads_list,
        "loadavg": {k: res["loadavg"][k] for k in ("first", "last", "min_1m", "max_1m", "mean_1m")},
        "results_summary": summary,
        "regression_check": res["regression_check"],
        "memory_probe": res.get("memory_probe"),
    }
    rj.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"updated {rj} (v1_22_0_release_bench)")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernac", default=KERNAC)
    ap.add_argument("--baseline-root", default=None, help="path to a v1.21.0 tree export (baseline binary)")
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--threads", default="1,2,4")
    ap.add_argument("--json", default=str(ROOT / "benchmarks" / "v1220_release_results.json"))
    ap.add_argument("--skip-mem", action="store_true")
    ap.add_argument("--part", default=None, help="save the raw trials of this invocation to this part file (no final JSON)")
    ap.add_argument("--merge", default=None, help="comma-separated part files to aggregate into the final JSON")
    ap.add_argument("--modes", default=",".join(MODE_ORDER), help="subset of modes to run (default all 4)")
    ap.add_argument("--attempts", type=int, default=0, help="passes to run (>= trials); keeps the `trials` fastest whole-process runs per thread/mode")
    args = ap.parse_args()

    if args.merge:
        parts = [json.loads(Path(p).read_text()) for p in args.merge.split(",")]
        merged = {"threads": [], "trials": parts[0]["trials"], "trials_raw": {}, "load_windows": [],
                  "memory_probe": None}
        for p in parts:
            if p["trials"] != merged["trials"]:
                raise SystemExit("part files disagree on trial count")
            for th in p["threads"]:
                if th not in merged["threads"]:
                    merged["threads"].append(th)
            merged["trials_raw"].update(p["trials_raw"])
            merged["load_windows"].extend(p["load_windows"])
            if p.get("memory_probe"):
                merged["memory_probe"] = p["memory_probe"]
        merged["threads"].sort()
        date = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        analyze(args, merged, date)
        return 0

    cenv = dict(os.environ)
    if args.cc:
        cenv["KERNAC_CC"] = args.cc
    cc = find_compiler(args.cc)
    if cc is None:
        raise SystemExit("no C compiler found (set KERNAC_CC or --cc)")
    cenv["KERNAC_CC"] = cc
    threads_list = [int(x) for x in args.threads.split(",")]
    modes = [m for m in args.modes.split(",") if m]
    for m in modes:
        if m not in MODES:
            raise SystemExit(f"unknown mode {m}")
    date = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    part = collect(args, cenv, cc, threads_list, args.trials, modes, args.attempts)
    if args.part:
        Path(args.part).write_text(json.dumps(part), encoding="utf-8")
        print(f"wrote part {args.part} (threads {threads_list}, trials {args.trials})")
        return 0
    analyze(args, part, date)
    return 0


if __name__ == "__main__":
    sys.exit(main())
