#!/usr/bin/env python3
"""Kerna v1.0.0 milestone benchmark: 4-arm long-context bench at T=512 / 1024 / 2048.

v0.9.0 measured ATTN4 (standard) vs ATTN4_flash vs GDN_3to1 up to T=1024 and
noted the obvious remaining gap: GDN_3to1's single full-attention layer still
ran the standard [T, T] pipeline, so the 3:1 GDN hybrid had the smallest KV
cache (-74.4% at T=1024) but a *larger* arena peak than ATTN4_flash (64.40 MB
vs 37.45 MB).

v1.0.0 closes that gap by combining the two v0.9.0 winners into a fourth arm:

  ATTN4           : reference pipeline rope -> matmul(q,kT) -> scale -> softmax -> matmul(p,v)
  ATTN4_flash     : same model, all 4 attention blocks rewritten to flash_attn_rope(q_raw,k_raw,v)
  GDN_3to1        : v0.7/v0.8 3 GDN + 1 RoPE attention hybrid (unchanged arm)
  GDN_3to1_flash  : same model as GDN_3to1 with its ONE full-attention block (block 3)
                    rewritten to flash_attn_rope(q_raw, k_raw, v)

All four arms are generated from harness/arch_v6.generate_source (D=64, 4 distinct
layers, SwiGLU FF=128, LayerScale(0.1), Engram 1024x16 prelude, seed-101 init stream):
the flash arms are byte-for-byte the same model/weights/init with the attention
blocks rewritten, so weights stay identical (same rand streams).

For every T in {512, 1024, 2048} and arm it records REAL:
  - ms/step    : LAT_TRAIN_MS / LAT_STEPS_DONE (fwd+bwd+AdamW, lat_steps measured
                 steps after 5 warmup, random tokens)
  - infer_us   : LAT_F32_INFER_US (200-rep forward-only)
  - arena_peak : ARENA_PEAK_BYTES (runtime arena high-water mark)
  - arena_cap  : ARENA_CAP_BYTES (auto-sized compiled slab from the memplan)
  - RSS MB     : peak RSS of the process (wait4 ru_maxrss)
  - KV/state   : analytic f32 per-sequence bytes (a6.kv_bytes)
  - MACs       : nominal forward_macs from harness/arch_v6.py; flash arms execute
                 one extra score pass per rewritten layer in backward
                 (+T^2*D MACs/layer) reported as flash_extra_macs_per_step.

Skip rule (stated explicitly, from the brief): ATTN4 (standard pipeline) is
skipped at a T only when its `kernac check --print-mem-plan` predicted static
arena peak exceeds --attn-max-arena-mb (default 256 MB) i.e. OOM risk. The
skipped arm still records its predicted memplan peak/cap and the reason.

Arms per T run interleaved (order rotated per trial) for --trials rounds; host
loadavg (1 min) is recorded per trial; headline = min over trials, median also
recorded. Per-arm memplan predictions (peak / auto arena) are parsed from
`kernac check --print-mem-plan` and stored next to the measured values.

Usage:
  python3 harness/bench_longctx_v100.py [--tlens 512,1024,2048] [--trials 3]
                                        [--lat-steps 200] [--threads 4] [--cc zig]
                                        [--attn-max-arena-mb 256]
                                        [--tests-json path/to/tests_v100.json]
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

ARMS = ("ATTN4", "ATTN4_flash", "GDN_3to1", "GDN_3to1_flash")
ARM_BLOCKS = {
    "ATTN4": a6.ARM_BLOCKS["ATTN4"],
    "ATTN4_flash": a6.ARM_BLOCKS["ATTN4"],
    "GDN_3to1": a6.ARM_BLOCKS["GDN_3to1"],
    "GDN_3to1_flash": a6.ARM_BLOCKS["GDN_3to1"],
}
# number of attention blocks rewritten to flash_attn_rope per arm
FLASH_LAYERS = {"ATTN4": 0, "ATTN4_flash": 4, "GDN_3to1": 0, "GDN_3to1_flash": 1}

ATTN_RE = re.compile(
    r"    let q(\d) = rope\(matmul\(n\1, wq\1\)\);\n"
    r"    let k\1 = rope\(matmul\(n\1, wk\1\)\);\n"
    r"    let v\1 = matmul\(n\1, wv\1\);\n"
    r"    let kt\1 = transpose\(k\1\);\n"
    r"    let sc\1 = scale\(matmul\(q\1, kt\1\), 0\.125\);\n"
    r"    let p\1 = softmax\(sc\1\);\n"
    r"    let c\1 = matmul\(p\1, v\1\);\n")


def to_flash_source(src, n_layers):
    """Rewrite attention blocks to flash_attn_rope.

    n_layers=4: all 4 ATTN4 blocks (8 sites: model_loss + forward_logits).
    n_layers=1: only block 3 (the single full-attention layer of GDN_3to1;
                2 sites).
    """
    if n_layers == 0:
        return src

    def repl(m):
        b = m.group(1)
        return (f"    let qr{b} = matmul(n{b}, wq{b});\n"
                f"    let kr{b} = matmul(n{b}, wk{b});\n"
                f"    let v{b} = matmul(n{b}, wv{b});\n"
                f"    let c{b} = flash_attn_rope(qr{b}, kr{b}, v{b});\n")

    if n_layers == 4:
        out, n = ATTN_RE.subn(repl, src)
        if n != 8:
            raise RuntimeError(f"ATTN4_flash rewrite expected 8 attention sites, got {n}")
        return out
    if n_layers == 1:
        pat = re.compile(
            r"    let q3 = rope\(matmul\(n3, wq3\)\);\n"
            r"    let k3 = rope\(matmul\(n3, wk3\)\);\n"
            r"    let v3 = matmul\(n3, wv3\);\n"
            r"    let kt3 = transpose\(k3\);\n"
            r"    let sc3 = scale\(matmul\(q3, kt3\), 0\.125\);\n"
            r"    let p3 = softmax\(sc3\);\n"
            r"    let c3 = matmul\(p3, v3\);\n")
        fixed = ("    let qr3 = matmul(n3, wq3);\n"
                 "    let kr3 = matmul(n3, wk3);\n"
                 "    let v3 = matmul(n3, wv3);\n"
                 "    let c3 = flash_attn_rope(qr3, kr3, v3);\n")
        out, n = pat.subn(lambda m: fixed, src)
        if n != 2:
            raise RuntimeError(f"GDN_3to1_flash rewrite expected 2 attention sites, got {n}")
        return out
    raise RuntimeError(f"unsupported flash layer count {n_layers}")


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


def arm_macs(arm, T):
    blocks = ARM_BLOCKS[arm]
    nominal = a6.forward_macs(blocks, T)
    return {
        "forward_macs_per_seq": nominal,
        "train_macs_per_step_nominal": nominal * 3,
        "flash_extra_macs_per_step": FLASH_LAYERS[arm] * T * T * a6.D,
    }


def main():
    ap = argparse.ArgumentParser(
        description="Kerna v1.0.0 4-arm long-context bench: ATTN4 vs ATTN4_flash vs GDN_3to1 vs GDN_3to1_flash")
    ap.add_argument("--tlens", default="512,1024,2048")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--lat-steps", type=int, default=200)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--attn-max-arena-mb", type=float, default=256.0,
                    help="skip standard ATTN4 at a T when its predicted static arena peak exceeds this (MB)")
    ap.add_argument("--runs-dir", default=str(HARNESS / "runs"))
    ap.add_argument("--out", default=str(HARNESS / "longctx_v100_results.json"))
    ap.add_argument("--release-out", default=str(ROOT / "benchmarks" / "v100_release_results.json"))
    ap.add_argument("--results-json", default=str(ROOT / "benchmarks" / "results.json"))
    ap.add_argument("--tests-json", default=None)
    ap.add_argument("--resume", action="store_true",
                    help="merge results for the requested T values into an existing --out file "
                         "(keeps other T entries already present)")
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
    max_attn_peak = int(args.attn_max_arena_mb * 1024 * 1024)

    print(f"== Kerna v1.0.0 long-context bench: {' vs '.join(ARMS)} | T={tlens} "
          f"seed={args.seed} lat_steps={args.lat_steps} trials={args.trials} ==")

    results = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kerna_version": "1.0.0",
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
        "attn_max_arena_mb_skip_rule": args.attn_max_arena_mb,
        "method": (
            "Four arms generated from harness/arch_v6.generate_source (D=64, 4 distinct layers, "
            "SwiGLU FF=128, LayerScale(0.1), Engram 1024x16 prelude, seed-101 init stream): "
            "ATTN4 = reference rope->matmul(q,kT)->scale(0.125)->softmax->matmul(p,v); "
            "ATTN4_flash = same model, all 4 attention blocks replaced by flash_attn_rope(q_raw,k_raw,v) "
            "(fused tiled online-softmax, Br=32/Bc=64, RoPE inside); "
            "GDN_3to1 = unchanged v0.7/v0.8 3 GDN + 1 RoPE attention hybrid; "
            "GDN_3to1_flash = same model as GDN_3to1 with its ONE full-attention block (block 3) "
            "rewritten to flash_attn_rope(qr3,kr3,v3). Each binary runs 5 warmup + lat_steps measured "
            "forward+backward+AdamW steps on random-token batches, then 200 forward-only inference reps; "
            "ms/step = LAT_TRAIN_MS/LAT_STEPS_DONE, infer_us = LAT_F32_INFER_US, arena_peak = ARENA_PEAK_BYTES "
            "(runtime high-water mark), arena_cap = ARENA_CAP_BYTES (auto-sized compiled slab), "
            "peak_rss_mb = process max RSS (wait4 ru_maxrss). Arms run interleaved per T with rotated order; "
            "headline = min over trials, median recorded. KV bytes are analytic f32 per-sequence cache/state "
            "sizes (a6.kv_bytes). Flash arms execute one extra score pass per rewritten layer in backward "
            "(+T*T*D MACs/layer = flash_extra_macs_per_step) because they recompute block scores instead of "
            "storing the [T,T] matrix. Standard ATTN4 is skipped at a T only when its --print-mem-plan "
            "predicted static arena peak exceeds attn_max_arena_mb_skip_rule (OOM risk); the skipped arm's "
            "predicted peak/cap and reason are recorded in the T summary."
        ),
        "kv_bytes_analytic": {
            f"T{T}": {arm: a6.kv_bytes(ARM_BLOCKS[arm], T) for arm in ARMS} for T in tlens
        },
        "macs": {f"T{T}": {arm: arm_macs(arm, T) for arm in ARMS} for T in tlens},
        "latency": {},
        "raw_trials": {},
    }

    if args.resume and Path(args.out).exists():
        prev = json.loads(Path(args.out).read_text(encoding="utf-8"))
        for k, v in prev.get("latency", {}).items():
            if k not in {f"T{T}" for T in tlens}:
                results["latency"][k] = v
        for k, v in prev.get("raw_trials", {}).items():
            if k not in {f"T{T}" for T in tlens}:
                results["raw_trials"][k] = v
        # keep kv/macs entries for every T already recorded
        for grp in ("kv_bytes_analytic", "macs"):
            for k, v in prev.get(grp, {}).items():
                results[grp].setdefault(k, v)
        results["merged_prior_date_utc"] = prev.get("date_utc")
        print(f"resume: kept prior T entries {sorted(results['latency'].keys())}")

    for T in tlens:
        bins, dirs, plans, skipped = {}, {}, {}, {}
        for arm in ARMS:
            blocks = ARM_BLOCKS[arm]
            gen_arm = "ATTN4" if arm in ("ATTN4_flash", "ATTN4") else "GDN_3to1"
            src = a6.generate_source(gen_arm, blocks, args.seed, args.lat_steps, t_len=T,
                                     mode="lat", lat_steps=args.lat_steps)
            src = src.replace("by harness/arch_v6.py",
                              "by harness/bench_longctx_v100.py (arch_v6.generate_source)")
            if FLASH_LAYERS[arm]:
                src = to_flash_source(src, FLASH_LAYERS[arm])
                src = src.replace(f"-- arm={gen_arm} ", f"-- arm={arm} (flash_attn_rope x{FLASH_LAYERS[arm]}) ")
            src = add_arena_cap_print(src)
            run_id = f"V10LONG_T{T}_{arm}_s{args.seed}"
            rdir = runs_dir / run_id
            rdir.mkdir(parents=True, exist_ok=True)
            src_path = rdir / "model.krn"
            src_path.write_text(src, encoding="utf-8")
            bin_path = rdir / "model.bin"
            mp = cl.wait4_run([KERNAC, "check", str(src_path), "--print-mem-plan"],
                              env=cc_env, timeout=300)
            plans[arm] = parse_memplan(mp[1] or "")
            pred_peak = plans[arm].get("predicted_peak_arena")
            # explicit skip rule: standard ATTN4 only, predicted static arena peak > 256 MB
            if arm == "ATTN4" and pred_peak is not None and pred_peak > max_attn_peak:
                skipped[arm] = {
                    "skipped": True,
                    "reason": (f"standard ATTN4 static arena peak {pred_peak:,} B "
                               f"({pred_peak / 1048576.0:.1f} MiB) exceeds the "
                               f"{args.attn_max_arena_mb:g} MB OOM-risk threshold"),
                    "predicted_peak_arena": pred_peak,
                    "predicted_auto_arena_cap": plans[arm].get("predicted_auto_arena_cap"),
                }
                (rdir / "meta.json").write_text(json.dumps({
                    "run_id": run_id, "arm": arm, "blocks": blocks, "seed": args.seed,
                    "steps": args.lat_steps, "T": T, "skipped": True, **skipped[arm],
                    "source_sha256": hashlib.sha256(src.encode()).hexdigest(),
                    "memplan": plans[arm],
                }, indent=2), encoding="utf-8")
                print(f"  T={T:4d} {arm:15s} SKIPPED: {skipped[arm]['reason']}")
                continue
            cmd = [KERNAC, "build", str(src_path), "-o", str(bin_path), "--cc", str(cc)]
            b_rc, b_out, b_err, b_wall, _ = cl.wait4_run(cmd, env=cc_env, timeout=600)
            if b_rc != 0:
                print(f"build failed {run_id}: {(b_err or b_out)[-800:]}", file=sys.stderr)
                return 1
            dirs[arm] = rdir
            bins[arm] = (bin_path, src_path, run_id, b_wall)
            mac = arm_macs(arm, T)
            (rdir / "meta.json").write_text(json.dumps({
                "run_id": run_id, "arm": arm, "blocks": blocks, "seed": args.seed,
                "steps": args.lat_steps, "T": T, "task": {"name": f"random_tokens_latency_T{T}", "T": T, "V": 8},
                "threads": args.threads, "cc": Path(cc).name,
                "source_sha256": hashlib.sha256(src.encode()).hexdigest(),
                "params_active": a6.param_count_active(blocks),
                "params_inactive_table": a6.ETAB_ROWS * a6.ETAB_DIM,
                "train_macs_per_step_nominal": mac["train_macs_per_step_nominal"],
                "infer_macs_per_seq": mac["forward_macs_per_seq"],
                "flash_extra_macs_per_step": mac["flash_extra_macs_per_step"],
                "flash_layers": FLASH_LAYERS[arm],
                "kv_bytes": {f"T{T}": a6.kv_bytes(blocks, T)},
                "memplan": plans[arm],
                "hardware": {"cpu": platform.processor() or "x86_64", "logical_cpus": os.cpu_count(),
                             "platform": platform.platform()},
                "build_wall_s": b_wall, "built_at": datetime.now(timezone.utc).isoformat(),
            }, indent=2), encoding="utf-8")

        run_arms = [a for a in ARMS if a in bins]
        raw = {arm: [] for arm in run_arms}
        for t in range(args.trials):
            order = list(run_arms)
            if t % 2 == 1:
                order = order[::-1]
            for arm in order:
                bin_path, src_path, run_id, _ = bins[arm]
                rc, out, err, wall_s, rss_mb = cl.wait4_run([str(bin_path)], env=cc_env, timeout=1800)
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
                print(f"  T={T:4d} {arm:15s} trial {t + 1}/{args.trials} ok={rc == 0} "
                      f"ms/step={rec['ms_per_step']:.3f} infer_us={rec['infer_us']:.1f} "
                      f"arena_peak={rec['arena_peak_bytes']:.0f} cap={rec['arena_cap_bytes']} "
                      f"rss={rec['peak_rss_mb']:.1f}MB load1={rec['load1']}")

        summary = {}
        for arm in ARMS:
            if arm in skipped:
                summary[arm] = {"ok": False, **skipped[arm], "memplan": plans.get(arm, {})}
                continue
            ok = [r for r in raw.get(arm, []) if r["rc"] == 0 and r["ms_per_step"]]
            if not ok:
                summary[arm] = {"ok": False}
                continue
            blocks = ARM_BLOCKS[arm]
            mac = arm_macs(arm, T)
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
                "train_macs_per_step_nominal": mac["train_macs_per_step_nominal"],
                "flash_extra_macs_per_step": mac["flash_extra_macs_per_step"],
                "flash_layers": FLASH_LAYERS[arm],
                "kv_bytes": a6.kv_bytes(blocks, T),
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
                "arena_peak_saved_bytes": b["arena_peak_bytes"] - a["arena_peak_bytes"],
                "arena_peak_saved_pct": ((1.0 - a["arena_peak_bytes"] / b["arena_peak_bytes"]) * 100.0
                                         if b["arena_peak_bytes"] else None),
                "kv_bytes_ratio": a["kv_bytes"]["total_bytes"] / b["kv_bytes"]["total_bytes"],
                "kv_bytes_saved_pct": ((1.0 - a["kv_bytes"]["total_bytes"] / b["kv_bytes"]["total_bytes"]) * 100.0),
            }

        summary["flash_vs_attn4"] = cmp_pair("ATTN4_flash", "ATTN4")
        summary["gdn_vs_attn4"] = cmp_pair("GDN_3to1", "ATTN4")
        summary["gdnflash_vs_attn4"] = cmp_pair("GDN_3to1_flash", "ATTN4")
        summary["gdnflash_vs_gdn"] = cmp_pair("GDN_3to1_flash", "GDN_3to1")
        summary["gdnflash_vs_flash"] = cmp_pair("GDN_3to1_flash", "ATTN4_flash")
        ok_arms = [a for a in ARMS if summary.get(a, {}).get("ok")]
        if ok_arms:
            fastest = min(ok_arms, key=lambda a: summary[a]["ms_per_step_min"])
            smallest_arena = min(ok_arms, key=lambda a: summary[a]["arena_peak_bytes"])
            smallest_kv = min(ok_arms, key=lambda a: summary[a]["kv_bytes"]["total_bytes"])
            summary["crown"] = {
                "fastest_ms_per_step": fastest,
                "smallest_arena_peak": smallest_arena,
                "smallest_kv_bytes": smallest_kv,
                "fastest_ties": [a for a in ok_arms if summary[a]["ms_per_step_min"] == summary[fastest]["ms_per_step_min"]],
                "smallest_arena_ties": [a for a in ok_arms if summary[a]["arena_peak_bytes"] == summary[smallest_arena]["arena_peak_bytes"]],
                "smallest_kv_ties": [a for a in ok_arms if summary[a]["kv_bytes"]["total_bytes"] == summary[smallest_kv]["kv_bytes"]["total_bytes"]],
                "arms_measured": ok_arms,
                "arms_skipped": list(skipped.keys()),
            }
        results["latency"][f"T{T}"] = summary
        results["raw_trials"][f"T{T}"] = raw

    results["loadavg_1min_end"] = loadavg()

    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")

    # ---- aggregated v1.0.0 release results file ----
    release = {
        "date_utc": results["date_utc"],
        "kerna_version": "1.0.0",
        "hardware": results["hardware"],
        "threads": results["threads"], "trials": results["trials"], "seed": results["seed"],
        "lat_steps": results["lat_steps"], "cc": results["cc"],
        "git_commit": results["git_commit"], "git_dirty": results["git_dirty"],
        "loadavg_1min_start": results["loadavg_1min_start"],
        "loadavg_1min_end": results["loadavg_1min_end"],
        "attn_max_arena_mb_skip_rule": results["attn_max_arena_mb_skip_rule"],
        "source": "harness/bench_longctx_v100.py",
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
            "v9": tj.get("v9"), "v9_nopthread": tj.get("v9_nopthread"),
            "arch_v9": tj.get("arch_v9"), "memplan_v9": tj.get("memplan_v9"),
            "v10_arch": tj.get("arch_v10"), "memplan_v10": tj.get("memplan_v10"),
            "passed": tj.get("passed"), "failures": tj.get("failures"),
        }
        relp = rel(args.tests_json)
        if not relp.startswith("/"):
            release["unit_test_summary_file"] = relp
    Path(args.release_out).write_text(json.dumps(release, indent=2), encoding="utf-8")

    # ---- embed summary into benchmarks/results.json ----
    rj_path = Path(args.results_json)
    if rj_path.exists():
        rj = json.loads(rj_path.read_text(encoding="utf-8"))
        embed = {
            "date_utc": results["date_utc"],
            "kerna_version": "1.0.0",
            "hardware": results["hardware"],
            "threads": results["threads"], "trials": results["trials"], "seed": results["seed"],
            "lat_steps": results["lat_steps"], "cc": results["cc"],
            "git_commit": results["git_commit"], "git_dirty": results["git_dirty"],
            "loadavg_1min_start": results["loadavg_1min_start"],
            "loadavg_1min_end": results["loadavg_1min_end"],
            "attn_max_arena_mb_skip_rule": results["attn_max_arena_mb_skip_rule"],
            "source": "harness/bench_longctx_v100.py",
            "raw_file": rel(args.out),
            "release_file": rel(args.release_out),
            "method": results["method"],
            "kv_bytes_analytic": results["kv_bytes_analytic"],
            "macs": results["macs"],
            "latency": results["latency"],
        }
        rj["v1_0_0_release_bench"] = embed
        rj_path.write_text(json.dumps(rj, indent=2), encoding="utf-8")
        print(f"embedded v1_0_0_release_bench into {args.results_json}")

    print("\n== v1.0.0 4-arm results (min over trials) ==")
    print("| T | arm | ms/step | infer_us | arena_peak | arena_cap | RSS MB | KV bytes |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|")
    for T in sorted(int(k[1:]) for k in results["latency"].keys()):
        s = results["latency"][f"T{T}"]
        for arm in ARMS:
            x = s[arm]
            if x.get("ok"):
                print(f"| {T} | {arm} | {x['ms_per_step_min']:.3f} | {x['infer_us_min']:.1f} | "
                      f"{int(x['arena_peak_bytes']):,} | {int(x['arena_cap_bytes']):,} | "
                      f"{x['peak_rss_mb']:.1f} | {x['kv_bytes']['total_bytes']:,} |")
            elif x.get("skipped"):
                print(f"| {T} | {arm} | SKIPPED | | {x['predicted_peak_arena']:,} (plan) | "
                      f"{x['predicted_auto_arena_cap']:,} (plan) | | |")
        for key in ("flash_vs_attn4", "gdn_vs_attn4", "gdnflash_vs_attn4", "gdnflash_vs_gdn", "gdnflash_vs_flash"):
            r = s.get(key)
            if r:
                print(f"| {T} | {key} | {r['ms_per_step_ratio']:.3f}x | {r['infer_us_ratio']:.3f}x | "
                      f"{r['arena_peak_ratio']:.3f}x | | | kv {r['kv_bytes_saved_pct']:+.1f}% |")
        c = s.get("crown", {})
        if c:
            print(f"| {T} | crown | fastest={c['fastest_ms_per_step']} | | "
                  f"smallest_arena={c['smallest_arena_peak']} | | | smallest_kv={','.join(c.get('smallest_kv_ties', [c['smallest_kv_bytes']]))} |")
    print(f"\nwrote {args.out}")
    print(f"wrote {args.release_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
