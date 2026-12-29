#!/usr/bin/env python3
"""Kerna v1.1.0 milestone benchmark: causal flash attention MHA vs GQA at T=512/1024/2048.

Three arms on the same 4-layer causal transformer backbone (harness/arch_v11.py,
D=64, dh=16 or 8, SwiGLU FF=128, LayerScale(0.1), Engram 1024x16 prelude, seed-101
init stream), all attention blocks computed by the v1.1.0 fused tiled
flash_attn_rope with causal=1:

  MHA_4to4 : hq=4, hkv=4, dh=16  (k/v width 64)  - MHA causal flash baseline
  GQA_4to2 : hq=4, hkv=2, dh=16  (k/v width 32)  - 50% KV cache vs MHA
  GQA_8to2 : hq=8, hkv=2, dh=8   (k/v width 16)  - 75% KV cache vs MHA

For every T in {512, 1024, 2048} and arm it records REAL:
  - ms/step    : LAT_TRAIN_MS / LAT_STEPS_DONE (fwd+bwd+AdamW, lat_steps measured
                 steps after 5 warmup, random tokens)
  - infer_us   : LAT_F32_INFER_US (200-rep forward-only)
  - arena_peak : ARENA_PEAK_BYTES (runtime arena high-water mark) and the
                 --print-mem-plan predicted static peak (match is verified)
  - arena_cap  : ARENA_CAP_BYTES (auto-sized compiled slab) and predicted cap
  - RSS MB     : peak RSS of the process (wait4 ru_maxrss)
  - KV bytes   : analytic f32 per-sequence KV cache (arch_v11.kv_bytes)
  - loadavg    : /proc/loadavg 1-min BEFORE and AFTER every trial; the summary
                 records the per-trial loadavg list and min/max window so numbers
                 from different load windows are never silently mixed.

Arms per T run interleaved (order rotated per trial) for --trials rounds;
headline = min over trials, median also recorded. --resume merges only new T
entries into an existing --out file and keeps prior T entries untouched (their
load window is recorded with them).

Usage:
  python3 harness/bench_v110.py [--tlens 512,1024,2048] [--trials 3]
                                [--lat-steps 200] [--threads 4] [--cc zig]
                                [--tests-json path/to/tests_v110.json]
"""

import argparse
import hashlib
import json
import os
import platform
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARNESS = ROOT / "harness"
KERNAC = str(ROOT / "kernac")
sys.path.insert(0, str(HARNESS))
import closed_loop as cl  # noqa: E402
import arch_v11 as a11  # noqa: E402

ARMS = ("MHA_4to4", "GQA_4to2", "GQA_8to2")


def parse_memplan(text):
    out = {}
    m = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", text)
    if m:
        out["predicted_peak_arena"] = int(m.group(1).replace(",", ""))
    m = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", text)
    if m:
        out["predicted_auto_arena_cap"] = int(m.group(1).replace(",", ""))
    return out


def loadavg():
    try:
        return float(Path("/proc/loadavg").read_text().split()[0])
    except Exception:
        return None


def rel(p):
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def main():
    ap = argparse.ArgumentParser(description="Kerna v1.1.0 causal MHA vs GQA flash bench")
    ap.add_argument("--tlens", default="512,1024,2048")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--lat-steps", type=int, default=200)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--runs-dir", default=str(HARNESS / "runs"))
    ap.add_argument("--out", default=str(HARNESS / "longctx_v110_results.json"))
    ap.add_argument("--release-out", default=str(ROOT / "benchmarks" / "v110_release_results.json"))
    ap.add_argument("--results-json", default=str(ROOT / "benchmarks" / "results.json"))
    ap.add_argument("--tests-json", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--reuse", action="store_true",
                    help="reuse an already-built model.bin when model.krn is byte-identical")
    args = ap.parse_args()

    cc = cl.find_compiler(args.cc)
    if cc is None:
        print("ERROR: no C compiler found (set KERNAC_CC)", file=sys.stderr)
        return 2
    cc_env = dict(os.environ)
    cc_env["KERNAC_CC"] = cc
    cc_env["KERNA_THREADS"] = str(args.threads)
    tlens = [int(x) for x in args.tlens.split(",") if x.strip()]
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    sha, dirty = cl.git_info()
    load_start = loadavg()

    print(f"== Kerna v1.1.0 causal MHA vs GQA bench: {' / '.join(ARMS)} | T={tlens} "
          f"seed={args.seed} lat_steps={args.lat_steps} trials={args.trials} threads={args.threads} ==")

    results = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kerna_version": "1.1.0",
        "hardware": {
            "cpu": platform.processor() or "x86_64",
            "cpu_model": next((ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                               if ln.lower().startswith("model name")), "x86_64"),
            "logical_cpus": os.cpu_count(), "platform": platform.platform(),
        },
        "threads": args.threads, "trials": args.trials, "seed": args.seed,
        "lat_steps": args.lat_steps, "cc": Path(cc).name,
        "git_commit": sha, "git_dirty": dirty,
        "loadavg_1min_start": load_start,
        "load_window_note": (
            "Shared 4-vCPU host. Each trial records /proc/loadavg 1-min BEFORE and AFTER the run "
            "(load1_before/load1_after); per-T summary lists every trial's loadavg and min/max. "
            "Headline ms/step = min over that T's trials; numbers from different T rows must be "
            "compared only together with their recorded load windows."),
        "method": (
            "Three arms generated from harness/arch_v11.py (D=64, 4 distinct causal flash_attn_rope "
            "layers, SwiGLU FF=128, LayerScale(0.1), Engram 1024x16 prelude, seed-101 init stream): "
            "MHA_4to4 (hq=4,hkv=4,dh=16, k/v width 64), GQA_4to2 (hq=4,hkv=2,dh=16, k/v width 32), "
            "GQA_8to2 (hq=8,hkv=2,dh=8, k/v width 16). Every attention call is "
            "flash_attn_rope(q,k,v,T,1/sqrt(dh),1,hq) (causal lower-triangular mask, per-head RoPE, "
            "Br=32/Bc=64 online softmax, no [T,T] matrix). Each binary runs 5 warmup + lat_steps "
            "forward+backward+AdamW steps on random-token batches, then 200 forward-only inference "
            "reps. ms/step = LAT_TRAIN_MS/LAT_STEPS_DONE. arena_peak/arena_cap are the runtime "
            "ARENA_PEAK_BYTES/ARENA_CAP_BYTES and are matched against the static "
            "`kernac check --print-mem-plan` prediction. KV bytes are analytic f32 per-sequence "
            "caches for the 4 layers (arch_v11.kv_bytes); GQA savings are vs the MHA_4to4 arm at "
            "the same T. Flash backward recomputes block scores (extra T(T+1)/2 * hq*dh MACs per "
            "layer for the causal score pass, recorded as flash_extra_macs_per_step)."
        ),
        "kv_bytes_analytic": {f"T{T}": {arm: a11.kv_bytes(arm, T) for arm in ARMS} for T in tlens},
        "macs": {
            f"T{T}": {
                arm: {
                    "forward_macs_per_seq": a11.forward_macs(arm, T),
                    "train_macs_per_step_nominal": a11.forward_macs(arm, T) * 3,
                    "flash_extra_macs_per_step": a11.N_LAYERS * (T * (T + 1) // 2)
                    * a11.ARMS[arm]["hq"] * a11.ARMS[arm]["dh"],
                } for arm in ARMS
            } for T in tlens
        },
        "latency": {},
        "raw_trials": {},
    }

    if args.resume and Path(args.out).exists():
        prev = json.loads(Path(args.out).read_text(encoding="utf-8"))
        new_keys = {f"T{T}" for T in tlens}
        for grp in ("latency", "raw_trials", "kv_bytes_analytic", "macs"):
            for k, v in prev.get(grp, {}).items():
                if k not in new_keys:
                    results[grp][k] = v
        results["merged_prior_runs"] = prev.get("merged_prior_runs", []) + [
            {"date_utc": prev.get("date_utc"), "tlens": sorted(prev.get("latency", {}).keys()),
             "loadavg_1min_start": prev.get("loadavg_1min_start"),
             "loadavg_1min_end": prev.get("loadavg_1min_end")}
        ]
        print(f"resume: kept prior T entries {sorted(set(results['latency']) - new_keys)}")

    for T in tlens:
        bins, dirs, plans = {}, {}, {}
        for arm in ARMS:
            src = a11.generate_source(arm, args.seed, T, args.lat_steps)
            run_id = f"V110LONG_T{T}_{arm}_s{args.seed}"
            rdir = runs_dir / run_id
            rdir.mkdir(parents=True, exist_ok=True)
            src_path = rdir / "model.krn"
            bin_path = rdir / "model.bin"
            reuse_ok = (args.reuse and src_path.exists() and bin_path.exists()
                        and src_path.read_text(encoding="utf-8") == src)
            if not reuse_ok:
                src_path.write_text(src, encoding="utf-8")
            mp = cl.wait4_run([KERNAC, "check", str(src_path), "--print-mem-plan"],
                              env=cc_env, timeout=300)
            plans[arm] = parse_memplan(mp[1] or "")
            if reuse_ok:
                b_rc, b_out, b_err, b_wall = 0, "", "", 0.0
            else:
                cmd = [KERNAC, "build", str(src_path), "-o", str(bin_path), "--cc", str(cc)]
                b_rc, b_out, b_err, b_wall, _ = cl.wait4_run(cmd, env=cc_env, timeout=600)
            if b_rc != 0:
                print(f"build failed {run_id}: {(b_err or b_out)[-800:]}", file=sys.stderr)
                return 1
            dirs[arm] = rdir
            bins[arm] = (bin_path, src_path, run_id, b_wall)
            mac = results["macs"][f"T{T}"][arm]
            (rdir / "meta.json").write_text(json.dumps({
                "run_id": run_id, "arm": arm, "seed": args.seed, "steps": args.lat_steps, "T": T,
                "task": {"name": f"random_tokens_latency_T{T}", "T": T, "V": 8},
                "threads": args.threads, "cc": Path(cc).name,
                "source_sha256": hashlib.sha256(src.encode()).hexdigest(),
                "head_layout": a11.ARMS[arm],
                "params_active": a11.param_count_active(arm),
                "params_inactive_table": a11.ETAB_ROWS * a11.ETAB_DIM,
                "train_macs_per_step_nominal": mac["train_macs_per_step_nominal"],
                "infer_macs_per_seq": mac["forward_macs_per_seq"],
                "flash_extra_macs_per_step": mac["flash_extra_macs_per_step"],
                "kv_bytes": {f"T{T}": a11.kv_bytes(arm, T)},
                "memplan": plans[arm],
                "hardware": {"cpu": platform.processor() or "x86_64", "logical_cpus": os.cpu_count(),
                             "platform": platform.platform()},
                "build_wall_s": b_wall, "built_at": datetime.now(timezone.utc).isoformat(),
            }, indent=2), encoding="utf-8")

        raw = {arm: [] for arm in ARMS}
        for t in range(args.trials):
            order = list(ARMS)
            if t % 2 == 1:
                order = order[::-1]
            for arm in order:
                bin_path, src_path, run_id, _ = bins[arm]
                la_before = loadavg()
                rc, out, err, wall_s, rss_mb = cl.wait4_run([str(bin_path)], env=cc_env, timeout=1800)
                la_after = loadavg()
                kv = cl.parse_kv(out)
                rec = {
                    "trial": t, "rc": rc, "wall_s": wall_s, "peak_rss_mb": rss_mb,
                    "load1_before": la_before, "load1_after": la_after,
                    "steps_done": kv.get("LAT_STEPS_DONE"),
                    "train_ms": kv.get("LAT_TRAIN_MS"),
                    "ms_per_step": (float(kv["LAT_TRAIN_MS"]) / float(kv["LAT_STEPS_DONE"])
                                    if kv.get("LAT_STEPS_DONE") and float(kv["LAT_STEPS_DONE"]) > 0 else None),
                    "infer_us": float(kv["LAT_F32_INFER_US"]) if kv.get("LAT_F32_INFER_US") else None,
                    "arena_peak_bytes": float(kv["ARENA_PEAK_BYTES"]) if kv.get("ARENA_PEAK_BYTES") else None,
                    "arena_cap_bytes": float(kv["ARENA_CAP_BYTES"]) if kv.get("ARENA_CAP_BYTES") else None,
                    "watchdog_bad": kv.get("WATCHDOG_BAD"),
                    "sink": kv.get("SINK"),
                }
                raw[arm].append(rec)
                if t == 0:
                    rdir = dirs[arm]
                    (rdir / "stdout.txt").write_text(out, encoding="utf-8")
                    (rdir / "stderr.txt").write_text(err, encoding="utf-8")
                    (rdir / "metrics.json").write_text(json.dumps({"kv": kv}, indent=2), encoding="utf-8")
                print(f"  T={T:4d} {arm:9s} trial {t + 1}/{args.trials} ok={rc == 0} "
                      f"ms/step={rec['ms_per_step']:.3f} infer_us={rec['infer_us']:.1f} "
                      f"arena_peak={rec['arena_peak_bytes']:.0f} cap={rec['arena_cap_bytes'] if rec['arena_cap_bytes'] is None else int(rec['arena_cap_bytes'])} "
                      f"rss={rec['peak_rss_mb']:.1f}MB load1={la_before}->{la_after}")

        summary = {}
        for arm in ARMS:
            ok = [r for r in raw.get(arm, []) if r["rc"] == 0 and r["ms_per_step"]]
            if not ok:
                summary[arm] = {"ok": False}
                continue
            mac = results["macs"][f"T{T}"][arm]
            kvb = a11.kv_bytes(arm, T)
            loads = [x for r in ok for x in (r["load1_before"], r["load1_after"]) if x is not None]
            pred_peak = plans[arm].get("predicted_peak_arena")
            pred_cap = plans[arm].get("predicted_auto_arena_cap")
            ap = ok[0]["arena_peak_bytes"]
            ac = ok[0]["arena_cap_bytes"]
            summary[arm] = {
                "ok": True,
                "ms_per_step_min": min(r["ms_per_step"] for r in ok),
                "ms_per_step_median": statistics.median(r["ms_per_step"] for r in ok),
                "infer_us_min": min(r["infer_us"] for r in ok),
                "infer_us_median": statistics.median(r["infer_us"] for r in ok),
                "arena_peak_bytes": ap,
                "arena_cap_bytes": ac,
                "memplan": plans.get(arm, {}),
                "arena_peak_matches_plan": (pred_peak is not None and ap is not None
                                            and abs(ap - pred_peak) == 0),
                "arena_cap_matches_plan": (pred_cap is not None and ac is not None
                                           and abs(ac - pred_cap) == 0),
                "steps_done": ok[0]["steps_done"],
                "watchdog_bad": ok[0]["watchdog_bad"],
                "peak_rss_mb": max(r["peak_rss_mb"] for r in ok),
                "load1_min": min(loads) if loads else None,
                "load1_max": max(loads) if loads else None,
                "load1_trials": [{"trial": r["trial"], "before": r["load1_before"],
                                  "after": r["load1_after"]} for r in ok],
                "train_macs_per_step_nominal": mac["train_macs_per_step_nominal"],
                "flash_extra_macs_per_step": mac["flash_extra_macs_per_step"],
                "kv_bytes": kvb,
                "run_dir": rel(dirs[arm]),
            }

        def cmp_pair(a_key, b_key):
            a, b = summary.get(a_key, {}), summary.get(b_key, {})
            if not (a.get("ok") and b.get("ok")):
                return None
            return {
                "ms_per_step_ratio": a["ms_per_step_min"] / b["ms_per_step_min"],
                "infer_us_ratio": a["infer_us_min"] / b["infer_us_min"],
                "arena_peak_ratio": (a["arena_peak_bytes"] / b["arena_peak_bytes"]
                                     if b["arena_peak_bytes"] else None),
                "kv_bytes_ratio": a["kv_bytes"]["total_bytes"] / b["kv_bytes"]["total_bytes"],
                "kv_bytes_saved_pct": (1.0 - a["kv_bytes"]["total_bytes"]
                                       / b["kv_bytes"]["total_bytes"]) * 100.0,
            }

        summary["gqa4to2_vs_mha"] = cmp_pair("GQA_4to2", "MHA_4to4")
        summary["gqa8to2_vs_mha"] = cmp_pair("GQA_8to2", "MHA_4to4")
        results["latency"][f"T{T}"] = summary
        results["raw_trials"][f"T{T}"] = raw

    results["loadavg_1min_end"] = loadavg()
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")

    release = {
        "date_utc": results["date_utc"],
        "kerna_version": "1.1.0",
        "hardware": results["hardware"],
        "threads": results["threads"], "trials": results["trials"], "seed": results["seed"],
        "lat_steps": results["lat_steps"], "cc": results["cc"],
        "git_commit": results["git_commit"], "git_dirty": results["git_dirty"],
        "loadavg_1min_start": results["loadavg_1min_start"],
        "loadavg_1min_end": results["loadavg_1min_end"],
        "load_window_note": results["load_window_note"],
        "source": "harness/bench_v110.py",
        "raw_file": rel(args.out),
        "method": results["method"],
        "kv_bytes_analytic": results["kv_bytes_analytic"],
        "macs": results["macs"],
        "longctx": results["latency"],
        "raw_trials": results["raw_trials"],
    }
    if args.tests_json and Path(args.tests_json).exists():
        tj = json.loads(Path(args.tests_json).read_text(encoding="utf-8"))
        release["unit_test_summary"] = {
            "v11": tj.get("v11"), "v11_nopthread": tj.get("v11_nopthread"),
            "v11_parity": tj.get("v11_parity"), "v11_memplan": tj.get("v11_memplan"),
            "passed": tj.get("passed"), "failures": tj.get("failures"),
        }
        relp = rel(args.tests_json)
        if not relp.startswith("/"):
            release["unit_test_summary_file"] = relp
    Path(args.release_out).write_text(json.dumps(release, indent=2), encoding="utf-8")

    rj_path = Path(args.results_json)
    if rj_path.exists():
        rj = json.loads(rj_path.read_text(encoding="utf-8"))
        embed = {
            "date_utc": results["date_utc"],
            "kerna_version": "1.1.0",
            "hardware": results["hardware"],
            "threads": results["threads"], "trials": results["trials"], "seed": results["seed"],
            "lat_steps": results["lat_steps"], "cc": results["cc"],
            "git_commit": results["git_commit"], "git_dirty": results["git_dirty"],
            "loadavg_1min_start": results["loadavg_1min_start"],
            "loadavg_1min_end": results["loadavg_1min_end"],
            "load_window_note": results["load_window_note"],
            "source": "harness/bench_v110.py",
            "raw_file": rel(args.out),
            "release_file": rel(args.release_out),
            "method": results["method"],
            "kv_bytes_analytic": results["kv_bytes_analytic"],
            "macs": results["macs"],
            "latency": results["latency"],
        }
        rj["v1_1_0_release_bench"] = embed
        rj_path.write_text(json.dumps(rj, indent=2), encoding="utf-8")
        print(f"embedded v1_1_0_release_bench into {args.results_json}")

    print("\n== v1.1.0 causal MHA vs GQA results (min over trials) ==")
    print("| T | arm | ms/step | infer_us | arena_peak MB | plan MB | arena_cap MB | RSS MB | KV bytes | KV saved vs MHA | load1 window |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for T in sorted(int(k[1:]) for k in results["latency"].keys()):
        s = results["latency"][f"T{T}"]
        for arm in ARMS:
            x = s.get(arm, {})
            if x.get("ok"):
                kvs = (x["kv_bytes"]["saved_vs_mha_pct"] if arm != "MHA_4to4" else 0.0)
                print(f"| {T} | {arm} | {x['ms_per_step_min']:.3f} | {x['infer_us_min']:.1f} | "
                      f"{x['arena_peak_bytes'] / 1048576.0:.2f} | "
                      f"{x['memplan'].get('predicted_peak_arena', 0) / 1048576.0:.2f} | "
                      f"{x['arena_cap_bytes'] / 1048576.0:.2f} | {x['peak_rss_mb']:.1f} | "
                      f"{x['kv_bytes']['total_bytes']:,} | {kvs:.1f}% | "
                      f"{x['load1_min']}-{x['load1_max']} |")
        for key in ("gqa4to2_vs_mha", "gqa8to2_vs_mha"):
            r = s.get(key)
            if r:
                print(f"| {T} | {key} | {r['ms_per_step_ratio']:.3f}x | {r['infer_us_ratio']:.3f}x | | | | | "
                      f"{r['kv_bytes_ratio']:.3f}x | {r['kv_bytes_saved_pct']:+.1f}% | |")
    print(f"\nwrote {args.out}")
    print(f"wrote {args.release_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
