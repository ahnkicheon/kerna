#!/usr/bin/env python3
"""Kerna v0.9.0 real long-context benchmark: ATTN4 (standard) vs ATTN4_flash vs GDN_3to1.

v0.8.0 measured ATTN4 vs GDN_3to1 up to T=512; T>=1024 previously hit the
fixed 64 MiB static arena ceiling and the standard attention pipeline
materializes full [T, T] score/probability matrices. v0.9.0 adds:

  * the fused tiled online-softmax flash attention builtin `flash_attn_rope`
    (Br=32 / Bc=64, no [T, T] matrix in forward or backward, AVX-512 +
    scalar fallback, RoPE via the v0.6.0 cached cos/sin tables), and
  * an auto-sized static arena: the compiler emits the compile-time static
    peak (from --print-mem-plan) + small headroom as the single aligned_alloc
    slab (overridable with KERNA_ARENA_MB).

This bench generates T-generic copies of three arms (same D=64 / 4 distinct
layers / SwiGLU FF=128 / Engram prelude / LayerScale(0.1), seed 101):

  ATTN4        : reference pipeline rope->matmul(q,kT)->scale->softmax->matmul(p,v)
  ATTN4_flash  : the identical model with each attention block rewritten to
                 flash_attn_rope(q_raw, k_raw, v)  (same weights, same init)
  GDN_3to1     : the v0.7/v0.8 3 GDN + 1 RoPE attention hybrid (unchanged arm)

For every T in {512, 1024} and arm it records REAL:
  - ms/step    : LAT_TRAIN_MS / LAT_STEPS_DONE (fwd+bwd+AdamW, lat_steps
                 measured steps after 5 warmup, random tokens)
  - infer_us   : LAT_F32_INFER_US (200-rep forward-only)
  - arena_peak : ARENA_PEAK_BYTES (runtime arena high-water mark)
  - arena_cap  : ARENA_CAP_BYTES (auto-sized compiled slab from the memplan)
  - KV/state   : analytic f32 per-sequence bytes (a6.kv_bytes)
  - MACs       : nominal forward_macs from harness/arch_v6.py; ATTN4_flash
                 executes one extra score pass per layer in backward
                 (+T^2*D MACs/layer at the 200-step fixture) which is reported
                 separately as flash_extra_macs_per_step.

All three arms per T run interleaved (order rotated per trial) for --trials
rounds; host loadavg (1 min) is recorded per trial; headline = min over
trials, median also recorded. Per-arm memplan predictions (peak / auto arena)
are parsed from `kernac check --print-mem-plan` and stored next to the
measured values.

Usage:
  python3 harness/bench_longctx_v090.py [--tlens 512,1024] [--trials 3]
                                       [--lat-steps 200] [--threads 4] [--cc zig]
                                       [--tests-json path/to/tests_v090.json]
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
import arch_v6 as a6  # noqa: E402

ARMS = ("ATTN4", "ATTN4_flash", "GDN_3to1")
FLASH_BLOCKS = a6.ARM_BLOCKS["ATTN4"]

FLASH_ATTN_RE = re.compile(
    r"    let q(\d) = rope\(matmul\(n\1, wq\1\)\);\n"
    r"    let k\1 = rope\(matmul\(n\1, wk\1\)\);\n"
    r"    let v\1 = matmul\(n\1, wv\1\);\n"
    r"    let kt\1 = transpose\(k\1\);\n"
    r"    let sc\1 = scale\(matmul\(q\1, kt\1\), 0\.125\);\n"
    r"    let p\1 = softmax\(sc\1\);\n"
    r"    let c\1 = matmul\(p\1, v\1\);\n")


def to_flash_source(src):
    """Rewrite the 4 ATTN4 blocks (model_loss + forward_logits = 8 sites) to flash_attn_rope."""
    def repl(m):
        b = m.group(1)
        return (f"    let qr{b} = matmul(n{b}, wq{b});\n"
                f"    let kr{b} = matmul(n{b}, wk{b});\n"
                f"    let v{b} = matmul(n{b}, wv{b});\n"
                f"    let c{b} = flash_attn_rope(qr{b}, kr{b}, v{b});\n")
    out, n = FLASH_ATTN_RE.subn(repl, src)
    if n != 8:
        raise RuntimeError(f"ATTN4_flash rewrite expected 8 attention sites, got {n}")
    return out


def add_arena_cap_print(src):
    old = '    println("ARENA_PEAK_BYTES=", arena_peak());\n'
    new = old + '    println("ARENA_CAP_BYTES=", arena_cap());\n'
    if src.count(old) != 1:
        raise RuntimeError("ARENA_PEAK_BYTES print site not found")
    return src.replace(old, new)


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
    ap = argparse.ArgumentParser(description="Kerna v0.9.0 long-context ATTN4 vs ATTN4_flash vs GDN_3to1 bench")
    ap.add_argument("--tlens", default="512,1024")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--lat-steps", type=int, default=200)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--runs-dir", default=str(HARNESS / "runs"))
    ap.add_argument("--out", default=str(HARNESS / "longctx_v090_results.json"))
    ap.add_argument("--flash-out", default=str(ROOT / "benchmarks" / "flash_results_v090.json"))
    ap.add_argument("--results-json", default=str(ROOT / "benchmarks" / "results.json"))
    ap.add_argument("--tests-json", default=None)
    args = ap.parse_args()

    cc = cl.find_compiler(args.cc)
    if cc is None:
        print("ERROR: no C compiler found", file=sys.stderr)
        return 2
    cc_env = dict(os.environ)
    cc_env["KERNAC_CC"] = cc
    cc_env["KERNA_THREADS"] = str(args.threads)
    tlens = [int(x) for x in args.tlens.split(",") if x.strip()]
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    sha, dirty = cl.git_info()
    load_start = loadavg()

    print(f"== Kerna v0.9.0 long-context bench: ATTN4 vs ATTN4_flash vs GDN_3to1 | T={tlens} "
          f"seed={args.seed} lat_steps={args.lat_steps} trials={args.trials} ==")

    results = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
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
        "method": (
            "Three arms generated from harness/arch_v6.generate_source (D=64, 4 distinct layers, "
            "SwiGLU FF=128, LayerScale(0.1), Engram 1024x16 prelude, seed-101 init stream): "
            "ATTN4 = reference rope->matmul(q,kT)->scale(0.125)->softmax->matmul(p,v); "
            "ATTN4_flash = the same model with each attention block replaced by "
            "flash_attn_rope(q_raw, k_raw, v) (fused tiled online-softmax, Br=32/Bc=64, RoPE inside); "
            "GDN_3to1 = unchanged v0.7/v0.8 3 GDN + 1 RoPE attention hybrid. Each binary runs "
            "5 warmup + lat_steps measured forward+backward+AdamW steps on random-token batches, "
            "then 200 forward-only inference reps; ms/step = LAT_TRAIN_MS/LAT_STEPS_DONE, "
            "infer_us = LAT_F32_INFER_US, arena_peak = ARENA_PEAK_BYTES (runtime high-water mark), "
            "arena_cap = ARENA_CAP_BYTES (auto-sized compiled slab from --print-mem-plan). "
            "Arms run interleaved per T with rotated order; headline = min over trials, median recorded. "
            "KV bytes are analytic f32 per-sequence cache/state sizes (a6.kv_bytes). "
            "ATTN4_flash executes one extra score pass per layer in backward "
            "(+T*T*D MACs/layer = flash_extra_macs_per_step) because it recomputes block scores "
            "instead of storing the [T,T] matrix."
        ),
        "kv_bytes_analytic": {
            f"T{T}": {arm: a6.kv_bytes(FLASH_BLOCKS if arm == "ATTN4_flash" else a6.ARM_BLOCKS[arm], T)
                      for arm in ARMS} for T in tlens
        },
        "macs": {
            f"T{T}": {arm: {
                "forward_macs_per_seq": a6.forward_macs(FLASH_BLOCKS if arm == "ATTN4_flash" else a6.ARM_BLOCKS[arm], T),
                "train_macs_per_step_nominal": a6.forward_macs(FLASH_BLOCKS if arm == "ATTN4_flash" else a6.ARM_BLOCKS[arm], T) * 3,
                "flash_extra_macs_per_step": (4 * T * T * a6.D) if arm == "ATTN4_flash" else 0,
            } for arm in ARMS} for T in tlens
        },
        "latency": {},
        "raw_trials": {},
    }

    for T in tlens:
        bins, dirs, plans = {}, {}, {}
        for arm in ARMS:
            blocks = FLASH_BLOCKS if arm == "ATTN4_flash" else a6.ARM_BLOCKS[arm]
            gen_arm = "ATTN4" if arm == "ATTN4_flash" else arm
            src = a6.generate_source(gen_arm, blocks, args.seed, args.lat_steps, t_len=T,
                                     mode="lat", lat_steps=args.lat_steps)
            src = src.replace("by harness/arch_v6.py",
                              "by harness/bench_longctx_v090.py (arch_v6.generate_source)")
            if arm == "ATTN4_flash":
                src = to_flash_source(src)
                src = src.replace("-- arm=ATTN4 ", "-- arm=ATTN4_flash (flash_attn_rope) ")
            src = add_arena_cap_print(src)
            run_id = f"V9LONG_T{T}_{arm}_s{args.seed}"
            rdir = runs_dir / run_id
            rdir.mkdir(parents=True, exist_ok=True)
            src_path = rdir / "model.krn"
            src_path.write_text(src, encoding="utf-8")
            bin_path = rdir / "model.bin"
            # memplan prediction (auto arena + static peak sim)
            mp = cl.wait4_run([KERNAC, "check", str(src_path), "--print-mem-plan"],
                              env=cc_env, timeout=300)
            plans[arm] = parse_memplan(mp[1] or "")
            cmd = [KERNAC, "build", str(src_path), "-o", str(bin_path), "--cc", str(cc)]
            b_rc, b_out, b_err, b_wall, _ = cl.wait4_run(cmd, env=cc_env, timeout=300)
            if b_rc != 0:
                print(f"build failed {run_id}: {(b_err or b_out)[-800:]}", file=sys.stderr)
                return 1
            dirs[arm] = rdir
            bins[arm] = (bin_path, src_path, run_id, b_wall)
            (rdir / "meta.json").write_text(json.dumps({
                "run_id": run_id, "arm": arm, "blocks": blocks, "seed": args.seed,
                "steps": args.lat_steps, "T": T, "task": {"name": f"random_tokens_latency_T{T}", "T": T, "V": 8},
                "threads": args.threads, "cc": Path(cc).name,
                "source_sha256": hashlib.sha256(src.encode()).hexdigest(),
                "params_active": a6.param_count_active(blocks),
                "params_inactive_table": a6.ETAB_ROWS * a6.ETAB_DIM,
                "train_macs_per_step_nominal": a6.forward_macs(blocks, T) * 3,
                "infer_macs_per_seq": a6.forward_macs(blocks, T),
                "flash_extra_macs_per_step": (4 * T * T * a6.D) if arm == "ATTN4_flash" else 0,
                "kv_bytes": {f"T{T}": a6.kv_bytes(blocks, T)},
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
                rc, out, err, wall_s, rss_mb = cl.wait4_run([str(bin_path)], env=cc_env, timeout=1200)
                kv = cl.parse_kv(out)
                rec = {
                    "trial": t, "rc": rc, "wall_s": wall_s, "peak_rss_mb": rss_mb,
                    "load1": loadavg(),
                    "steps_done": kv.get("LAT_STEPS_DONE"),
                    "train_ms": kv.get("LAT_TRAIN_MS"),
                    "ms_per_step": (kv["LAT_TRAIN_MS"] / kv["LAT_STEPS_DONE"]
                                    if kv.get("LAT_STEPS_DONE") else None),
                    "infer_us": kv.get("LAT_F32_INFER_US"),
                    "arena_peak_bytes": kv.get("ARENA_PEAK_BYTES"),
                    "arena_cap_bytes": kv.get("ARENA_CAP_BYTES"),
                    "watchdog_bad": kv.get("WATCHDOG_BAD"),
                    "sink": kv.get("SINK"),
                }
                raw[arm].append(rec)
                if t == 0:
                    rdir = dirs[arm]
                    (rdir / "stdout.txt").write_text(out, encoding="utf-8")
                    (rdir / "stderr.txt").write_text(err, encoding="utf-8")
                    (rdir / "metrics.json").write_text(json.dumps({"kv": kv}, indent=2), encoding="utf-8")
                print(f"  T={T:4d} {arm:11s} trial {t + 1}/{args.trials} ok={rc == 0} "
                      f"ms/step={rec['ms_per_step']:.3f} infer_us={rec['infer_us']:.1f} "
                      f"arena_peak={rec['arena_peak_bytes']:.0f} cap={rec['arena_cap_bytes']} "
                      f"load1={rec['load1']}")

        summary = {}
        for arm in ARMS:
            ok = [r for r in raw[arm] if r["rc"] == 0 and r["ms_per_step"]]
            if not ok:
                summary[arm] = {"ok": False}
                continue
            blocks = FLASH_BLOCKS if arm == "ATTN4_flash" else a6.ARM_BLOCKS[arm]
            summary[arm] = {
                "ok": True,
                "ms_per_step_min": min(r["ms_per_step"] for r in ok),
                "ms_per_step_median": statistics.median(r["ms_per_step"] for r in ok),
                "infer_us_min": min(r["infer_us"] for r in ok),
                "infer_us_median": statistics.median(r["infer_us"] for r in ok),
                "arena_peak_bytes": ok[0]["arena_peak_bytes"],
                "arena_cap_bytes": ok[0]["arena_cap_bytes"],
                "memplan": plans.get(arm, {}),
                "steps_done": ok[0]["steps_done"],
                "watchdog_bad": ok[0]["watchdog_bad"],
                "peak_rss_mb": max(r["peak_rss_mb"] for r in ok),
                "train_macs_per_step_nominal": a6.forward_macs(blocks, T) * 3,
                "flash_extra_macs_per_step": (4 * T * T * a6.D) if arm == "ATTN4_flash" else 0,
                "kv_bytes": a6.kv_bytes(blocks, T),
                "run_dir": rel(dirs[arm]),
            }
        a, f, g = summary.get("ATTN4", {}), summary.get("ATTN4_flash", {}), summary.get("GDN_3to1", {})
        if a.get("ok") and f.get("ok"):
            summary["flash_vs_attn4"] = {
                "ms_per_step_ratio": f["ms_per_step_min"] / a["ms_per_step_min"],
                "infer_us_ratio": f["infer_us_min"] / a["infer_us_min"],
                "arena_peak_ratio": (f["arena_peak_bytes"] / a["arena_peak_bytes"]
                                     if a["arena_peak_bytes"] else None),
                "arena_peak_saved_bytes": (a["arena_peak_bytes"] - f["arena_peak_bytes"]),
                "arena_peak_saved_pct": ((1.0 - f["arena_peak_bytes"] / a["arena_peak_bytes"]) * 100.0
                                         if a["arena_peak_bytes"] else None),
            }
        if a.get("ok") and g.get("ok"):
            summary["gdn_vs_attn4"] = {
                "ms_per_step_ratio": g["ms_per_step_min"] / a["ms_per_step_min"],
                "infer_us_ratio": g["infer_us_min"] / a["infer_us_min"],
                "arena_peak_ratio": (g["arena_peak_bytes"] / a["arena_peak_bytes"]
                                     if a["arena_peak_bytes"] else None),
                "kv_bytes_saved_pct": ((1.0 - g["kv_bytes"]["total_bytes"] / a["kv_bytes"]["total_bytes"]) * 100.0),
            }
        if f.get("ok") and g.get("ok"):
            summary["gdn_vs_flash"] = {
                "ms_per_step_ratio": g["ms_per_step_min"] / f["ms_per_step_min"],
                "infer_us_ratio": g["infer_us_min"] / f["infer_us_min"],
                "arena_peak_ratio": (g["arena_peak_bytes"] / f["arena_peak_bytes"]
                                     if f["arena_peak_bytes"] else None),
            }
        results["latency"][f"T{T}"] = summary
        results["raw_trials"][f"T{T}"] = raw

    results["loadavg_1min_end"] = loadavg()

    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")

    # ---- aggregated v0.9 flash results file ----
    flash = {
        "date_utc": results["date_utc"],
        "hardware": results["hardware"],
        "threads": results["threads"], "trials": results["trials"], "seed": results["seed"],
        "lat_steps": results["lat_steps"], "cc": results["cc"],
        "git_commit": results["git_commit"], "git_dirty": results["git_dirty"],
        "loadavg_1min_start": results["loadavg_1min_start"],
        "loadavg_1min_end": results["loadavg_1min_end"],
        "source": "harness/bench_longctx_v090.py",
        "raw_file": rel(args.out),
        "method": results["method"],
        "kv_bytes_analytic": results["kv_bytes_analytic"],
        "macs": results["macs"],
        "longctx": results["latency"],
        "raw_trials": results["raw_trials"],
    }
    if args.tests_json and Path(args.tests_json).exists():
        tj = json.loads(Path(args.tests_json).read_text(encoding="utf-8"))
        flash["unit_test_summary"] = {
            "v9": tj.get("v9"), "v9_nopthread": tj.get("v9_nopthread"),
            "arch_v9": tj.get("arch_v9"), "memplan_v9": tj.get("memplan_v9"),
            "passed": tj.get("passed"),
        }
        relp = rel(args.tests_json)
        if not relp.startswith("/"):
            flash["unit_test_summary_file"] = relp
    Path(args.flash_out).write_text(json.dumps(flash, indent=2), encoding="utf-8")

    # ---- embed summary into benchmarks/results.json ----
    rj_path = Path(args.results_json)
    if rj_path.exists():
        rj = json.loads(rj_path.read_text(encoding="utf-8"))
        embed = {
            "date_utc": results["date_utc"],
            "hardware": results["hardware"],
            "threads": results["threads"], "trials": results["trials"], "seed": results["seed"],
            "lat_steps": results["lat_steps"], "cc": results["cc"],
            "git_commit": results["git_commit"], "git_dirty": results["git_dirty"],
            "loadavg_1min_start": results["loadavg_1min_start"],
            "loadavg_1min_end": results["loadavg_1min_end"],
            "source": "harness/bench_longctx_v090.py",
            "raw_file": rel(args.out),
            "flash_file": rel(args.flash_out),
            "method": results["method"],
            "kv_bytes_analytic": results["kv_bytes_analytic"],
            "macs": results["macs"],
            "latency": results["latency"],
        }
        rj["v0_9_0_flash_bench"] = embed
        rj_path.write_text(json.dumps(rj, indent=2), encoding="utf-8")
        print(f"embedded v0_9_0_flash_bench into {args.results_json}")

    print("\n== ATTN4 vs ATTN4_flash vs GDN_3to1 (min over trials) ==")
    print("| T | arm | ms/step | infer_us | arena_peak | arena_cap | KV bytes |")
    print("|---:|---|---:|---:|---:|---:|---:|")
    for T in tlens:
        s = results["latency"][f"T{T}"]
        for arm in ARMS:
            x = s[arm]
            if x.get("ok"):
                print(f"| {T} | {arm} | {x['ms_per_step_min']:.3f} | {x['infer_us_min']:.1f} | "
                      f"{int(x['arena_peak_bytes']):,} | {int(x['arena_cap_bytes']):,} | "
                      f"{x['kv_bytes']['total_bytes']:,} |")
        if "flash_vs_attn4" in s:
            r = s["flash_vs_attn4"]
            print(f"| {T} | flash/ATTN4 ratio | {r['ms_per_step_ratio']:.3f}x | {r['infer_us_ratio']:.3f}x | "
                  f"{r['arena_peak_ratio']:.3f}x ({r['arena_peak_saved_pct']:.1f}% saved) | | |")
        if "gdn_vs_attn4" in s:
            r = s["gdn_vs_attn4"]
            print(f"| {T} | GDN/ATTN4 ratio | {r['ms_per_step_ratio']:.3f}x | {r['infer_us_ratio']:.3f}x | "
                  f"{r['arena_peak_ratio']:.3f}x | | |")
    print(f"\nwrote {args.out}")
    print(f"wrote {args.flash_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
