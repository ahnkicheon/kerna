#!/usr/bin/env python3
"""Kerna v0.4.0 unified champion architecture ablation (CPU-only, honest).

Task: HARDER synthetic sequence task `mix_induction` (T=16, V=8, full
bidirectional attention):
  x[0..7]   : 8 random tokens
  x[8..15]  = x[0..7]                       (the block repeats)
  tgt[t]    = x[t+1]        for t = 0..7    (distance-1 lookahead copy)
  tgt[t]    = x[t-7]        for t = 8..15   (induction-head successor: the token
                                             that followed the previous
                                             occurrence of the current token)
Unlike previous-token copy, no output can be read off the current token alone:
the first half needs positional (RoPE) shift-1 attention, the second half needs
a content match (q.k) to the earlier occurrence followed by a 1-position shift.

Arms (all trained with AdamW, f32, identical data stream / eval seeds 70001..70008):
  A0                     plain block: RMSNorm + RoPE attention + GELU MLP, k=1, no Engram
  A1                     A0 + Engram hash n-gram conditional memory (1024 x 16 table)
  V4_loop4_LS            Engram + SwiGLU(H=42) + shared core looped k=4 +
                         LayerScale(gamma init 0.1) on the FFN residual branch
  V4_loop4_LS_EE_noaux   = V4_loop4_LS + post-hoc early-exit gate thr 0.9
                         (training is NOT early-exit aware; full CE loss only)
  V4_loop4_LS_EE         = V4_loop4_LS + multi-exit supervision: auxiliary
                         cross-entropy at exits after iterations 1,2,3 weighted
                         0.1 each + main exit 1.0, evaluated with the same
                         confidence per-token... sequence gate seq_conf >= 0.9

Param / FLOPs accounting is reported for every arm:
  params_active (stored f32 weights), params_inactive_table (Engram host RAM),
  train_macs_per_step (3x forward matmul MACs), infer_macs_per_seq (full model)
  and early-exit effective infer MACs = infer_macs * (1 - saved_pct/100).

Usage:
  python3 harness/arch_v4.py [--seeds 101,202,303,404,505] [--steps 600]
                             [--threads 4] [--cc zig] [--emit-example]
"""
import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARNESS = ROOT / "harness"
KERNAC = str(ROOT / "kernac")
sys.path.insert(0, str(HARNESS))
import closed_loop as cl  # noqa: E402

TASK = "mix_induction"
SEEDS5 = [101, 202, 303, 404, 505]

BASE_LS = dict(k=4, shared=True, eng=True, mlp="swiglu", q8=False, swiglu_hidden=42,
               layerscale=0.1, engram_rows=1024, lr=0.006, task=TASK)
EE_THRS = [0.9, 0.8, 0.7]
# Multi-exit supervision: auxiliary CE on the exit after core iteration 3 (layer 3
# of 4), weight 0.2, main exit weight 1.0 -> sharpens the last intermediate exit.
CHAMP = dict(BASE_LS)
CHAMP["aux_loss_weights"] = {2: 0.2}
CHAMP["early_exit"] = list(EE_THRS)
# Diagnostic: heavier supervision at all three intermediate exits (weights 0.1 each).
CHAMP_STRONG = dict(BASE_LS)
CHAMP_STRONG["aux_loss_weights"] = {0: 0.1, 1: 0.1, 2: 0.1}
CHAMP_STRONG["early_exit"] = list(EE_THRS)

ARMS_V4 = {
    "A0": dict(k=1, shared=True, eng=False, mlp="gelu", q8=False, task=TASK,
               title="A0 plain block (RMSNorm+RoPE+GELU MLP, k=1, no Engram) on mix_induction task"),
    "A1": dict(k=1, shared=True, eng=True, mlp="gelu", q8=False, engram_rows=1024, task=TASK,
               title="A1 = A0 + Engram hash memory 1024x16 on mix_induction task"),
    "V4_loop4_LS": dict(BASE_LS,
                        title="V4 champion core: Engram + SwiGLU(42) + looped k=4 + LayerScale(0.1)"),
    "V4_loop4_LS_EE_noaux": dict(BASE_LS, early_exit=list(EE_THRS),
                                 title="V4 core + post-hoc early-exit gate (no aux supervision)"),
    "V4_loop4_LS_EE": dict(CHAMP,
                           title="V4 champion: loop k=4 + LayerScale(0.1) + Engram + SwiGLU + multi-exit supervision (exit3 w=0.2) + early-exit gate"),
    "V4_loop4_LS_EE_strong": dict(CHAMP_STRONG,
                                  title="V4 core + heavy multi-exit supervision (exits 1-3 w=0.1 each) + early-exit gate"),
}
ARM_ORDER = ["A0", "A1", "V4_loop4_LS", "V4_loop4_LS_EE_noaux", "V4_loop4_LS_EE", "V4_loop4_LS_EE_strong"]


def mean(xs):
    return statistics.fmean(xs) if xs else float("nan")


def _rel(p):
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def std(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def paired_delta(a_vals, b_vals):
    """Paired per-seed deltas (a - b) from aligned lists; negative = a better CE."""
    ds = [x - y for x, y in zip(a_vals, b_vals)]
    m = mean(ds)
    s = std(ds) if len(ds) > 1 else 0.0
    sigma = (m / s) if s > 0 else (0.0 if m == 0 else math.copysign(float("inf"), m))
    return {"mean": m, "std": s, "sigma": sigma, "per_seed": ds, "n": len(ds)}


def run_arm(arm_id, cfg, seeds, steps, runs_dir, cc, threads):
    rows = []
    for seed in seeds:
        t0 = time.perf_counter()
        r = cl.run_one(arm_id, cfg, seed, steps, runs_dir, cc, threads)
        rows.append(r)
        kv = r.get("kv", {}) if r.get("ok") else {}
        print(f"  {arm_id:22s} seed={seed} ok={r.get('ok')} CE={kv.get('EVAL_CE', float('nan')):.4f} "
              f"acc={kv.get('EVAL_ACC', float('nan')):.3f}"
              + (f" EE_CE={kv.get('EE_0_CE', float('nan')):.4f} EE_acc={kv.get('EE_0_ACC', float('nan')):.3f} "
                 f"layers={kv.get('EE_0_AVG_LAYERS', float('nan')):.2f} saved={kv.get('EE_0_SAVED_PCT', float('nan')):.1f}%"
                 if "EE_0_CE" in kv else "")
              + f" ({time.perf_counter() - t0:.1f}s)")
    return rows


def summarize(rows, cfg):
    ok = [r for r in rows if r.get("ok")]
    kvs = [r["kv"] for r in ok]
    out = {
        "n_seeds": len(ok),
        "seeds": [r["meta"]["seed"] for r in ok],
        "all_valid": len(ok) == len(rows),
        "per_seed_eval_ce": [kv.get("EVAL_CE") for kv in kvs],
        "per_seed_eval_acc": [kv.get("EVAL_ACC") for kv in kvs],
        "eval_ce_mean": mean([kv.get("EVAL_CE") for kv in kvs]),
        "eval_ce_std": std([kv.get("EVAL_CE") for kv in kvs]),
        "eval_acc_mean": mean([kv.get("EVAL_ACC") for kv in kvs]),
        "eval_acc_std": std([kv.get("EVAL_ACC") for kv in kvs]),
        "init_ce_mean": mean([kv.get("INIT_CE") for kv in kvs]),
        "train_ce_mean": mean([kv.get("TRAIN_CE_MEAN") for kv in kvs]),
        "ms_per_step_mean": mean([kv.get("MS_PER_STEP") for kv in kvs]),
        "infer_us_mean": mean([kv.get("F32_INFER_US") for kv in kvs]),
        "arena_peak_bytes_mean": mean([kv.get("ARENA_PEAK_BYTES") for kv in kvs]),
        "max_weight_abs_mean": mean([kv.get("MAX_WEIGHT_ABS") for kv in kvs]),
        "params_active": cl.param_count_active(cfg),
        "params_inactive_table": cl.param_count_inactive(cfg),
        "table_bytes": cl.param_count_inactive(cfg) * 4,
        "train_macs_per_step": cl.forward_macs(cfg) * 3,
        "infer_macs_per_seq": cl.forward_macs(cfg),
        "run_wall_s_mean": mean([r["wall_s"] for r in ok]),
    }
    if cfg.get("early_exit") is not None:
        thrs = list(cfg["early_exit"])
        rows_ee = []
        for ti, thr in enumerate(thrs):
            ces = [kv.get(f"EE_{ti}_CE") for kv in kvs]
            accs = [kv.get(f"EE_{ti}_ACC") for kv in kvs]
            lays = [kv.get(f"EE_{ti}_AVG_LAYERS") for kv in kvs]
            savs = [kv.get(f"EE_{ti}_SAVED_PCT") for kv in kvs]
            rows_ee.append({
                "threshold": thr,
                "ee_eval_ce_mean": mean(ces), "ee_eval_ce_std": std(ces),
                "ee_eval_acc_mean": mean(accs), "ee_eval_acc_std": std(accs),
                "ee_avg_layers_mean": mean(lays),
                "ee_saved_flops_pct_mean": mean(savs),
                "per_seed_ee_ce": ces,
                "per_seed_ee_acc": accs,
                "per_seed_saved_pct": savs,
                "delta_ce_vs_full": mean(ces) - out["eval_ce_mean"],
                "effective_infer_macs_per_seq": cl.forward_macs(cfg) * (1.0 - mean(savs) / 100.0),
            })
        out["early_exit"] = {
            "threshold": thrs[0],
            **{k: rows_ee[0][k] for k in ("ee_eval_ce_mean", "ee_eval_ce_std", "ee_eval_acc_mean",
                                          "ee_avg_layers_mean", "ee_saved_flops_pct_mean",
                                          "per_seed_ee_ce", "effective_infer_macs_per_seq")},
            "aux_loss_weights": cfg.get("aux_loss_weights"),
            "thresholds": rows_ee,
        }
    return out


def main():
    ap = argparse.ArgumentParser(description="Kerna v0.4.0 champion architecture ablation on mix_induction")
    ap.add_argument("--seeds", default="101,202,303,404,505")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--runs-dir", default=str(HARNESS / "runs"))
    ap.add_argument("--out", default=str(HARNESS / "arch_v4_results.json"))
    ap.add_argument("--ledger", default=str(HARNESS / "ledger.jsonl"))
    ap.add_argument("--ledger-md", default=str(HARNESS / "ledger.md"))
    ap.add_argument("--no-ledger-append", action="store_true")
    ap.add_argument("--emit-example", action="store_true",
                    help="also write examples/kerna_arch_v4.krn from the champion config (seed 101)")
    ap.add_argument("--arms", default="")
    args = ap.parse_args()

    cc = cl.find_compiler(args.cc)
    if cc is None:
        print("ERROR: no C compiler found", file=sys.stderr)
        return 2
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    arm_ids = [a.strip() for a in args.arms.split(",") if a.strip()] or ARM_ORDER
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    sha, dirty = cl.git_info()

    print(f"== Kerna v0.4.0 architecture ablation: task={TASK} steps={args.steps} seeds={seeds} ==")
    results = {}
    rows_by_arm = {}
    for arm_id in arm_ids:
        cfg = dict(ARMS_V4[arm_id])
        run_prefix = arm_id if arm_id.startswith("V4_") else "V4_" + arm_id
        print(f"\n[{arm_id}] {cfg.get('title')}")
        rows = run_arm(run_prefix, cfg, seeds, args.steps, runs_dir, cc, args.threads)
        rows_by_arm[arm_id] = rows
        results[arm_id] = summarize(rows, cfg)
        results[arm_id]["config"] = cfg
        results[arm_id]["run_paths"] = [_rel(r["dir"]) for r in rows if r.get("dir")]

    # Paired comparisons (same seeds): A1 vs A0, V4_loop4_LS vs A1, EE variants vs V4_loop4_LS
    paired = {}
    def add_pair(name, a_arm, b_arm, key="EVAL_CE", ee_idx=0):
        if a_arm not in results or b_arm not in results:
            return
        if key == "EE":
            a = results[a_arm]["early_exit"]["thresholds"][ee_idx]["per_seed_ee_ce"]
            acc_a = results[a_arm]["early_exit"]["thresholds"][ee_idx]["ee_eval_acc_mean"]
            if "early_exit" in results[b_arm]:
                b = results[b_arm]["early_exit"]["thresholds"][ee_idx]["per_seed_ee_ce"]
                acc_b = results[b_arm]["early_exit"]["thresholds"][ee_idx]["ee_eval_acc_mean"]
            else:
                b = results[b_arm]["per_seed_eval_ce"]
                acc_b = results[b_arm]["eval_acc_mean"]
        else:
            a = results[a_arm]["per_seed_eval_ce"]
            b = results[b_arm]["per_seed_eval_ce"]
            acc_a = results[a_arm]["eval_acc_mean"]
            acc_b = results[b_arm]["eval_acc_mean"]
        d = paired_delta(a, b)
        d["arm_ce_mean"] = mean(a)
        d["base_ce_mean"] = mean(b)
        d["arm_acc_mean"] = acc_a
        d["base_acc_mean"] = acc_b
        d["acc_delta_pp"] = (acc_a - acc_b) * 100.0
        paired[name] = d

    add_pair("A1_minus_A0", "A1", "A0")
    add_pair("V4_loop4_LS_minus_A1", "V4_loop4_LS", "A1")
    add_pair("V4_loop4_LS_minus_A0", "V4_loop4_LS", "A0")
    if "V4_loop4_LS_EE" in results:
        for ti, thr in enumerate(EE_THRS):
            add_pair(f"V4_loop4_LS_EE_thr{thr:g}_minus_full", "V4_loop4_LS_EE", "V4_loop4_LS", "EE", ti)
        if "V4_loop4_LS_EE_noaux" in results:
            for ti, thr in enumerate(EE_THRS):
                add_pair(f"V4_loop4_LS_EE_vs_EE_noaux_thr{thr:g}", "V4_loop4_LS_EE", "V4_loop4_LS_EE_noaux", "EE", ti)
    if "V4_loop4_LS_EE_noaux" in results:
        for ti, thr in enumerate(EE_THRS):
            add_pair(f"V4_loop4_LS_EE_noaux_thr{thr:g}_minus_full", "V4_loop4_LS_EE_noaux", "V4_loop4_LS", "EE", ti)
    if "V4_loop4_LS_EE_strong" in results:
        for ti, thr in enumerate(EE_THRS):
            add_pair(f"V4_loop4_LS_EE_strong_thr{thr:g}_minus_full", "V4_loop4_LS_EE_strong", "V4_loop4_LS", "EE", ti)

    out = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task": TASK,
        "task_description": ("x[0..7]=random tokens, x[8..15]=x[0..7]; targets: t<8 -> x[t+1] "
                             "(lookahead copy), t>=8 -> x[t-7] (induction successor after the "
                             "previous occurrence of the current token)"),
        "steps": args.steps,
        "seeds": seeds,
        "threads": args.threads,
        "cc": Path(cc).name,
        "hardware": {"cpu": platform.processor() or "x86_64", "logical_cpus": os.cpu_count(),
                     "platform": platform.platform()},
        "git_commit": sha, "git_dirty": dirty,
        "arms": results,
        "paired": paired,
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")

    # ---- ledger records (append-only) ----
    if not args.no_ledger_append:
        our_scale = {
            "name": "S0-tiny-hard (CPU, f32 + AVX-512/AVX2)", "T": cl.T, "V": cl.V, "D": cl.D,
            "steps": args.steps, "seeds": seeds, "eval_examples": cl.NEVAL, "task": TASK,
            "hardware": f"{platform.processor() or 'x86_64'} / {os.cpu_count()} vCPU, C11 via kernac "
                        f"({Path(cc).name}), KERNA_THREADS={args.threads}",
        }

        def rec_for(arm_id, parent_id, mutation, verdict, reason, next_action, extra=None, base=None):
            r = results[arm_id]
            cfg = r["config"]
            run_prefix = arm_id if arm_id.startswith("V4_") else "V4_" + arm_id
            our_result = {
                "metric": "heldout_cross_entropy_nats (lower is better)",
                **{k: r[k] for k in ("eval_ce_mean", "eval_ce_std", "eval_acc_mean", "eval_acc_std",
                                     "init_ce_mean", "train_ce_mean", "n_seeds", "per_seed_eval_ce",
                                     "per_seed_eval_acc", "params_active", "params_inactive_table",
                                     "table_bytes", "train_macs_per_step", "infer_macs_per_seq",
                                     "ms_per_step_mean", "infer_us_mean", "run_wall_s_mean",
                                     "arena_peak_bytes_mean", "max_weight_abs_mean", "all_valid")},
            }
            if "early_exit" in r:
                our_result["early_exit"] = r["early_exit"]
            if base and arm_id in [results[x].get("config") and x for x in results]:
                if "paired_vs_" + base in extra if extra else False:
                    pass
            rec = cl.make_record(
                run_prefix, parent_id, mutation, f"v0.4.0 hard-task ablation arm {arm_id}",
                "Kerna v0.4.0 arch_v4.py (mix_induction task)", "n/a", "n/a", our_scale,
                f"paired on identical seeds {seeds}", cfg, our_result, verdict, reason,
                r["run_paths"], next_action,
                float(cl.forward_macs(cfg) * 3 * 2 * args.steps * len(seeds)), 0.0, sha, dirty,
                extra=extra or {})
            with Path(args.ledger).open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if "A0" in results and "A1" in results:
            p = paired["A1_minus_A0"]
            verdict = "ADOPT" if (p["mean"] <= -0.02 and p["sigma"] <= -2.0) or p["acc_delta_pp"] >= 2.0 else "TIE"
            rec_for("A1", "V4_A0", "add_engram_hash_memory", verdict,
                    f"A1 vs A0 on mix_induction: CE {p['base_ce_mean']:.4f} -> {p['arm_ce_mean']:.4f} "
                    f"(delta {p['mean']:+.4f} nats, {p['sigma']:+.2f} paired sigma), acc "
                    f"{p['base_acc_mean']*100:.1f}% -> {p['arm_acc_mean']*100:.1f}% ({p['acc_delta_pp']:+.1f}pp).",
                    "Keep Engram if ADOPT", extra={"paired_vs_A0": p, "task": TASK})
        if "V4_loop4_LS" in results:
            p = paired["V4_loop4_LS_minus_A1"]
            verdict = "ADOPT" if (p["mean"] <= -0.02 and p["sigma"] <= -2.0) or p["acc_delta_pp"] >= 2.0 else "TIE"
            rec_for("V4_loop4_LS", "V4_A1", "looped_k4_layerscale_swiglu", verdict,
                    f"V4_loop4_LS vs A1 on mix_induction: CE {p['base_ce_mean']:.4f} -> {p['arm_ce_mean']:.4f} "
                    f"(delta {p['mean']:+.4f} nats, {p['sigma']:+.2f} paired sigma), acc "
                    f"{p['base_acc_mean']*100:.1f}% -> {p['arm_acc_mean']*100:.1f}% ({p['acc_delta_pp']:+.1f}pp); "
                    f"train/infer MACs = {results['V4_loop4_LS']['train_macs_per_step']}/"
                    f"{results['V4_loop4_LS']['infer_macs_per_seq']} vs A1 {results['A1']['train_macs_per_step']}/"
                    f"{results['A1']['infer_macs_per_seq']}.",
                    "Champion core", extra={"paired_vs_A1": p, "task": TASK})
        def ee_summary(arm_id):
            e = results[arm_id]["early_exit"]
            full_ce = results["V4_loop4_LS"]["eval_ce_mean"]
            parts = []
            any_pass = False
            per_thr = []
            for row in e["thresholds"]:
                dce = row["ee_eval_ce_mean"] - full_ce
                ok = (dce <= 0.02) and (row["ee_saved_flops_pct_mean"] >= 20.0)
                any_pass = any_pass or ok
                per_thr.append({"threshold": row["threshold"], "ee_ce": row["ee_eval_ce_mean"],
                                "delta_ce": dce, "acc": row["ee_eval_acc_mean"],
                                "avg_layers": row["ee_avg_layers_mean"],
                                "saved_pct": row["ee_saved_flops_pct_mean"], "gate_pass": ok})
                parts.append(f"thr {row['threshold']:g}: EE CE {row['ee_eval_ce_mean']:.4f} "
                             f"(delta {dce:+.4f} vs champion CE {full_ce:.4f}), acc {row['ee_eval_acc_mean']*100:.1f}%, "
                             f"avg layers {row['ee_avg_layers_mean']:.2f}/4, saved {row['ee_saved_flops_pct_mean']:.1f}%"
                             + (" [PASS]" if ok else ""))
            return e, any_pass, per_thr, "; ".join(parts)

        if "V4_loop4_LS_EE" in results:
            e, any_pass, per_thr, txt = ee_summary("V4_loop4_LS_EE")
            p8 = paired.get("V4_loop4_LS_EE_thr0.8_minus_full")
            ex = {"early_exit": e, "threshold_gates": per_thr, "task": TASK}
            if "V4_loop4_LS_EE_noaux" in results:
                ex["paired_vs_EE_noaux_thr0.8"] = paired.get("V4_loop4_LS_EE_vs_EE_noaux_thr0.8")
                ex["EE_noaux_early_exit"] = results["V4_loop4_LS_EE_noaux"]["early_exit"]
            rec_for("V4_loop4_LS_EE", "V4_loop4_LS", "multi_exit_supervision_early_exit",
                    ("ADOPT" if any_pass else "TIE"),
                    "V4_loop4_LS_EE (multi-exit aux CE after core iteration 3, weight 0.2 + early-exit gate sweep "
                    + "/".join(f"{t:g}" for t in EE_THRS) + "): " + txt
                    + f". Paired EE CE thr0.8 vs champion full CE: delta {p8['mean']:+.4f} nats ({p8['sigma']:+.2f} sigma)." if p8 else txt,
                    "Unified champion (early-exit operating point reported with the full threshold table)", extra=ex)
        if "V4_loop4_LS_EE_noaux" in results:
            e, any_pass, per_thr, txt = ee_summary("V4_loop4_LS_EE_noaux")
            rec_for("V4_loop4_LS_EE_noaux", "V4_loop4_LS", "posthoc_early_exit_no_aux", "TIE",
                    "Diagnostic: post-hoc early-exit gate without aux supervision: " + txt
                    + ". (same trained weights as V4_loop4_LS, only the inference gate differs)",
                    "Compare with multi-exit supervised arm",
                    extra={"early_exit": e, "threshold_gates": per_thr, "task": TASK})
        if "V4_loop4_LS_EE_strong" in results:
            e, any_pass, per_thr, txt = ee_summary("V4_loop4_LS_EE_strong")
            r = results["V4_loop4_LS_EE_strong"]
            rec_for("V4_loop4_LS_EE_strong", "V4_loop4_LS", "heavy_multi_exit_supervision_early_exit",
                    ("ADOPT" if any_pass else "TIE"),
                    f"Diagnostic: heavier multi-exit supervision (exits after iterations 1,2,3, weight 0.1 each): "
                    f"full-model CE {r['eval_ce_mean']:.4f} +/- {r['eval_ce_std']:.4f} (acc {r['eval_acc_mean']*100:.1f}%); "
                    + txt,
                    "Shows the supervision-strength / early-exit savings tradeoff",
                    extra={"early_exit": e, "threshold_gates": per_thr, "task": TASK})
        if "A0" in results:
            r = results["A0"]
            rec_for("A0", None, "baseline", "BASELINE",
                    f"A0 baseline on mix_induction: CE {r['eval_ce_mean']:.4f} +/- {r['eval_ce_std']:.4f}, "
                    f"acc {r['eval_acc_mean']*100:.1f}% (random CE={math.log(cl.V):.4f}, acc=12.5%).",
                    "Reference for A1 / V4 arms", extra={"task": TASK})
        if Path(args.ledger).exists():
            cl.write_ledger_md(args.ledger, args.ledger_md)
            print(f"appended ledger records; rewrote {args.ledger_md}")

    # ---- optional standalone example from the champion config ----
    if args.emit_example:
        cfg = dict(CHAMP)
        cfg["title"] = ("Kerna-Arch v4 unified champion: Engram + SwiGLU(42) + looped shared core k=4 + "
                        "LayerScale(0.1) + multi-exit supervision + confidence-gated early exit")
        src = cl.generate_source("kerna_arch_v4", cfg, 101, args.steps)
        header = (
            "// Kerna v0.4.0 example: \"Kerna-Arch v4\" - the unified champion architecture.\n"
            "//\n"
            "//   prelude: token embedding + Engram hash n-gram conditional memory (1024 x 16 table)\n"
            "//   core   : ONE shared block (pre-RMSNorm, RoPE attention, SwiGLU FFN with LayerScale\n"
            "//            gamma init 0.1 on the FFN residual branch) looped k=4 times\n"
            "//   coda   : RMSNorm + LM head\n"
            "//   loss   : main cross-entropy + multi-exit supervision (auxiliary CE after core\n"
            "//            iteration 3, weight 0.2) so the last intermediate exit is sharp\n"
            "//   eval   : held-out CE / acc + confidence-gated early exit seq_conf in {0.9,0.8,0.7}\n"
            "//\n"
            "// Task (v0.4.0 HARDER task, T=16, V=8, full bidirectional attention):\n"
            "//   x[0..7] = random tokens, x[8..15] = x[0..7] (the block repeats);\n"
            "//   tgt[t] = x[t+1] for t<8 (distance-1 lookahead copy),\n"
            "//   tgt[t] = x[t-7] for t>=8 (induction-head successor: the token that\n"
            "//            followed the previous occurrence of the current token).\n"
            "//\n"
            "// Build/run:  ./kernac build examples/kerna_arch_v4.krn -o build/kerna_arch_v4\n"
            "// Verify:     ./kernac verify-grad examples/kerna_arch_v4.krn -o build/kerna_arch_v4_verify\n"
            "// Mem plan:   ./kernac check examples/kerna_arch_v4.krn --print-mem-plan\n"
            "\n"
        )
        # drop the generator's first two comment lines, keep the license line
        lines = src.splitlines()
        body = "\n".join(lines[3:])
        out_path = ROOT / "examples" / "kerna_arch_v4.krn"
        out_path.write_text(header + body + "\n", encoding="utf-8")
        print(f"wrote {out_path} ({len(header + body)} bytes)")

    print("\n== summary ==")
    for arm_id in arm_ids:
        r = results[arm_id]
        line = (f"  {arm_id:22s} CE={r['eval_ce_mean']:.4f}±{r['eval_ce_std']:.4f} "
                f"acc={r['eval_acc_mean']*100:.1f}% params={r['params_active']}(+{r['params_inactive_table']} table) "
                f"infer_MACs={r['infer_macs_per_seq']}")
        print(line)
        if "early_exit" in r:
            for row in r["early_exit"]["thresholds"]:
                print(f"      EE thr={row['threshold']:g}: CE={row['ee_eval_ce_mean']:.4f} Δ={row['delta_ce_vs_full']:+.4f} "
                      f"acc={row['ee_eval_acc_mean']*100:.1f}% layers={row['ee_avg_layers_mean']:.2f} "
                      f"saved={row['ee_saved_flops_pct_mean']:.1f}% eff_MACs={row['effective_infer_macs_per_seq']:.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
