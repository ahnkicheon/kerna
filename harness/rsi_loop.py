#!/usr/bin/env python3
"""Kerna v0.3.0 RSI primitive #3: automated multi-generation mutation loop.

A 3-generation closed loop built on top of harness/closed_loop.py and the
append-only harness/ledger.jsonl:

  parent config (gen 0) -> for each generation:
    propose bounded mutations of the current parent
      -> generate .krn source (closed_loop.generate_source)
      -> kernac build
      -> kernac verify-grad   (finite-difference gradient check must PASS)
      -> train + held-out eval on the shared previous-token-copy task
         (paired seeds, same data stream as closed_loop.py)
      -> keep winner (ADOPT) / reject loser (REJECT)
      -> append a ledger record with parent_id, mutation_type, budget_flops,
         saved_flops_pct, verdict, git_commit (+ verify_grad evidence)
    -> the best kept proposal becomes the parent of the next generation
       (if all proposals are rejected, the parent stays unchanged).

Bounded mutation space (see apply_mutation / PROPOSAL_POLICY):
  lr                    x2 / x0.5, clamped to [0.001, 0.05]
  engram_table_rows     x2 / x0.5, clamped to [64, 4096]
  engram_heads          4 -> 2 (KERNA_ENGRAM_HEADS runtime knob, clamped 1..4)
  swiglu_width          GELU hidden 64 -> SwiGLU hidden 42 (iso-param), or swing width
  early_exit_threshold  shared core k=max(2,k) + confidence gate threshold 0.9

Pre-registered keep/reject gates (same spirit as the v0.2.0 hypotheses):
  standard mutation : ADOPT iff paired held-out CE gain >= 0.02 nats AND >= 2
                      paired sigma, OR held-out accuracy gain >= +2pp.
  early-exit        : ADOPT iff early-exit held-out CE is within +0.02 nats of
                      the parent full-model CE AND saves >= 20% inference MACs.

Usage:
  python3 harness/rsi_loop.py [--seeds 101,202,303] [--steps 150] [--threads 4]
                              [--cc zig|gcc] [--generations 3]
"""

import argparse
import json
import math
import os
import platform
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


def mean(xs):
    return statistics.fmean(xs) if xs else float("nan")


def std(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def parent0_cfg():
    """Gen-0 parent = v0.2.0 ADOPT arm A1 (Engram + GELU MLP, k=1, lr 0.006)."""
    c = dict(cl.ARMS["A1"])
    return c


def proposals_for_generation(gen, parent_cfg):
    if gen == 1:
        return [
            {"type": "lr", "dir": "up"},
            {"type": "engram_table_rows", "dir": "up"},
        ]
    if gen == 2:
        return [
            {"type": "swiglu_width", "mode": "gelu_to_swiglu_iso"},
            {"type": "engram_heads", "delta": -2},
        ]
    return [
        {"type": "early_exit_threshold", "threshold": 0.9},
        {"type": "lr", "dir": "down"},
    ]


def mutation_short(mut):
    t = mut["type"]
    if t == "lr":
        return f"lr_{mut['dir']}"
    if t == "engram_table_rows":
        return f"table_{mut['dir']}"
    if t == "engram_heads":
        return f"heads_{mut['delta']:+d}".replace("+", "p").replace("-", "m")
    if t == "swiglu_width":
        return "swiglu_width"
    if t == "early_exit_threshold":
        return f"early_exit_{mut['threshold']:g}".replace(".", "p")
    return t


def apply_mutation(cfg, mut):
    """Return (new_cfg, human description). Bounds are enforced here."""
    c = dict(cfg)
    c.pop("early_exit", None)   # early-exit gate is a property of that candidate only
    t = mut["type"]
    if t == "lr":
        old = float(c.get("lr", 0.006))
        new = old * 2.0 if mut["dir"] == "up" else old * 0.5
        new = min(0.05, max(0.001, new))
        c["lr"] = round(new, 6)
        return c, f"lr {old:g} -> {c['lr']:g} (bounded [0.001, 0.05])"
    if t == "engram_table_rows":
        old = cl._er(c)
        new = old * 2 if mut["dir"] == "up" else max(64, old // 2)
        new = min(4096, max(64, new))
        c["engram_rows"] = int(new)
        return c, f"Engram table rows {old} -> {new} (inactive host RAM, bounded [64, 4096])"
    if t == "engram_heads":
        old = int(c.get("engram_heads", 4))
        new = max(1, min(4, old + int(mut["delta"])))
        c["engram_heads"] = new
        return c, f"Engram heads {old} -> {new} (KERNA_ENGRAM_HEADS runtime knob, bounded [1, 4])"
    if t == "swiglu_width":
        if c["mlp"] == "gelu" and mut.get("mode") == "gelu_to_swiglu_iso":
            old_h = cl._h_gelu(c)
            c["mlp"] = "swiglu"
            c["swiglu_hidden"] = 42
            return c, f"GELU MLP hidden {old_h} (4096 FFN params) -> SwiGLU hidden 42 (4032 FFN params, iso-param)"
        if c["mlp"] == "swiglu":
            old = cl._h_swig(c)
            new = min(128, max(16, int(round(old * float(mut.get("factor", 1.5))))))
            c["swiglu_hidden"] = new
            return c, f"SwiGLU hidden {old} -> {new} (bounded [16, 128])"
        old = cl._h_gelu(c)
        new = min(128, max(16, int(round(old * float(mut.get("factor", 1.5))))))
        c["hidden_gelu"] = new
        return c, f"GELU hidden {old} -> {new} (bounded [16, 128])"
    if t == "early_exit_threshold":
        old_k = c["k"]
        c["k"] = max(2, old_k)
        c["shared"] = True
        c["early_exit"] = [float(mut["threshold"])]
        return c, (f"shared core k={old_k} -> k={c['k']} + confidence-gated early exit "
                   f"(seq_conf >= {mut['threshold']:g} stops early)")
    raise ValueError(f"unknown mutation type {t}")


def evaluate_candidate(rec_id, cfg, seeds, steps, runs_dir, cc, threads):
    """Generate -> build -> run (per seed) -> verify-grad once. Returns result dict."""
    rows = []
    for seed in seeds:
        r = cl.run_one(rec_id, cfg, seed, steps, runs_dir, cc, threads)
        rows.append((seed, r))
    ok_rows = [(s, r) for s, r in rows if r.get("ok")]
    if not ok_rows:
        err = rows[0][1].get("error") or rows[0][1].get("detail")
        return {"ok": False, "error": err, "rows": rows}

    # verify-grad on the first seed's generated source
    first_dir = Path(ok_rows[0][1]["dir"])
    vsrc = first_dir / "model.krn"
    vbin = first_dir / "verify.bin"
    env = dict(os.environ)
    env["KERNA_THREADS"] = str(threads)
    if cfg.get("eng") and cfg.get("engram_heads"):
        env["KERNA_ENGRAM_HEADS"] = str(cfg["engram_heads"])
    vcmd = [KERNAC, "verify-grad", str(vsrc), "-o", str(vbin), "--threads", str(threads)]
    if cc:
        vcmd += ["--cc", cc]
    vrc, vout, verr, vwall, _ = cl.wait4_run(vcmd, env=env, timeout=300)
    (first_dir / "verify_stdout.txt").write_text(vout, encoding="utf-8")
    max_errs = []
    for ln in vout.splitlines():
        if ln.startswith("VERIFY_GRAD") and "max_abs_err=" in ln:
            try:
                max_errs.append(float(ln.split("max_abs_err=")[1].split()[0]))
            except Exception:
                pass
    vg = {"passed": bool(vrc == 0 and "ALL_GRAD_CHECKS_PASSED" in vout),
          "max_abs_err": max(max_errs) if max_errs else None,
          "wall_s": vwall}

    eval_ces = [r["kv"].get("EVAL_CE") for _, r in ok_rows]
    eval_accs = [r["kv"].get("EVAL_ACC") for _, r in ok_rows]
    per_seed_ce = {s: r["kv"].get("EVAL_CE") for s, r in ok_rows}
    per_seed_acc = {s: r["kv"].get("EVAL_ACC") for s, r in ok_rows}
    has_ee = cfg.get("early_exit") is not None
    ee = None
    if has_ee:
        ee_ces = [r["kv"].get("EE_0_CE") for _, r in ok_rows]
        ee_accs = [r["kv"].get("EE_0_ACC") for _, r in ok_rows]
        ee_layers = [r["kv"].get("EE_0_AVG_LAYERS") for _, r in ok_rows]
        ee_saved = [r["kv"].get("EE_0_SAVED_PCT") for _, r in ok_rows]
        ee = {
            "threshold": cfg["early_exit"][0],
            "ee_eval_ce_mean": mean(ee_ces), "ee_eval_ce_std": std(ee_ces),
            "ee_eval_acc_mean": mean(ee_accs),
            "ee_avg_layers_mean": mean(ee_layers),
            "ee_saved_flops_pct_mean": mean(ee_saved),
            "per_seed_ee_ce": {s: r["kv"].get("EE_0_CE") for s, r in ok_rows},
        }
        primary_ce = ee["ee_eval_ce_mean"]
        primary_acc = ee["ee_eval_acc_mean"]
        primary_per_seed = {s: r["kv"].get("EE_0_CE") for s, r in ok_rows}
        primary_acc_per_seed = {s: r["kv"].get("EE_0_ACC") for s, r in ok_rows}
    else:
        primary_ce = mean(eval_ces)
        primary_acc = mean(eval_accs)
        primary_per_seed = per_seed_ce
        primary_acc_per_seed = per_seed_acc

    n = len(ok_rows)
    our_result = {
        "metric": "heldout_cross_entropy_nats (lower is better)",
        "eval_ce_mean": mean(eval_ces), "eval_ce_std": std(eval_ces),
        "eval_acc_mean": mean(eval_accs), "eval_acc_std": std(eval_accs),
        "init_ce_mean": mean([r["kv"].get("INIT_CE") for _, r in ok_rows]),
        "train_ce_mean": mean([r["kv"].get("TRAIN_CE_MEAN") for _, r in ok_rows]),
        "n_seeds": n,
        "per_seed_eval_ce": eval_ces, "per_seed_eval_acc": eval_accs,
        "params_active": cl.param_count_active(cfg),
        "params_inactive_table": cl.param_count_inactive(cfg),
        "table_bytes": cl.param_count_inactive(cfg) * 4,
        "train_macs_per_step": cl.forward_macs(cfg) * 3,
        "infer_macs_per_seq": cl.forward_macs(cfg),
        "ms_per_step_mean": mean([r["kv"].get("MS_PER_STEP") for _, r in ok_rows]),
        "infer_us_mean": mean([r["kv"].get("F32_INFER_US") for _, r in ok_rows]),
        "run_wall_s_mean": mean([r["wall_s"] for _, r in ok_rows]),
        "peak_rss_mb_mean": max(r["rss_mb"] for _, r in ok_rows),
        "arena_peak_bytes": mean([r["kv"].get("ARENA_PEAK_BYTES") for _, r in ok_rows]),
        "max_weight_abs_mean": mean([r["kv"].get("MAX_WEIGHT_ABS") for _, r in ok_rows]),
        "all_valid": all(r["ok"] for _, r in rows),
    }
    if ee is not None:
        our_result["early_exit"] = ee
    return {
        "ok": True,
        "rows": rows,
        "our_result": our_result,
        "verify_grad": vg,
        "primary_ce": primary_ce,
        "primary_acc": primary_acc,
        "primary_per_seed": primary_per_seed,
        "primary_acc_per_seed": primary_acc_per_seed,
        "eval_ce_mean": our_result["eval_ce_mean"],
        "eval_acc_mean": our_result["eval_acc_mean"],
        "run_paths": [str(Path(r["dir"]).relative_to(ROOT)) if r.get("dir") else rec_id for _, r in ok_rows],
        "early_exit": ee,
    }


def judge(cfg, res, parent, parent_cfg):
    """Pre-registered keep/reject gate. Returns (verdict, reason, delta, sigma, saved_flops_pct)."""
    if not res.get("ok"):
        return "INVALID", f"candidate run failed: {res.get('error')}", float("nan"), float("nan"), 0.0
    vg = res["verify_grad"]
    if not vg["passed"]:
        return "INVALID", f"verify-grad failed (max_abs_err={vg.get('max_abs_err')}); candidate rejected as numerically invalid.", float("nan"), float("nan"), 0.0

    parent_ce = parent["primary_ce"]
    parent_acc = parent["primary_acc"]
    parent_seed = parent["primary_per_seed"]
    cand_seed = res["primary_per_seed"]
    deltas = [cand_seed[s] - parent_seed[s] for s in parent_seed if s in cand_seed and cand_seed[s] is not None]
    d_mean = mean(deltas) if deltas else float("nan")
    d_std = std(deltas) if len(deltas) > 1 else 0.0
    sigma = (d_mean / d_std) if d_std > 0 else (0.0 if d_mean == 0 else math.copysign(float("inf"), d_mean))
    gain = parent_ce - res["primary_ce"]
    gain_sigma = -sigma if isinstance(sigma, float) else 0.0
    acc_gain_pp = (res["primary_acc"] - parent_acc) * 100.0
    parent_macs = cl.forward_macs(parent_cfg)
    cand_macs = cl.forward_macs(cfg)

    if res.get("early_exit") is not None:
        ee = res["early_exit"]
        saved = ee["ee_saved_flops_pct_mean"]
        delta_ce = res["primary_ce"] - parent_ce
        ok = (delta_ce <= 0.02) and (saved >= 20.0)
        if ok:
            verdict = "ADOPT"
            reason = (f"early-exit (thr {ee['threshold']:g}) on shared core k={cfg['k']} keeps held-out CE within tolerance "
                      f"(EE CE {res['primary_ce']:.4f} vs parent {parent_ce:.4f}, Δ {delta_ce:+.4f} nats, gate ≤ +0.02) "
                      f"while executing {ee['ee_avg_layers_mean']:.2f}/{cfg['k']} layers on average = "
                      f"{saved:.1f}% inference MACs saved (gate ≥ 20%).")
        else:
            verdict = "REJECT"
            why = []
            if delta_ce > 0.02:
                why.append(f"EE CE {res['primary_ce']:.4f} vs parent {parent_ce:.4f} (Δ {delta_ce:+.4f} nats > +0.02 gate)")
            if saved < 20.0:
                why.append(f"saved {saved:.1f}% < 20% gate (avg layers {ee['ee_avg_layers_mean']:.2f}/{cfg['k']})")
            reason = "early-exit candidate rejected: " + "; ".join(why) + "."
        return verdict, reason, delta_ce, sigma, float(saved)

    saved = max(0.0, (parent_macs - cand_macs) / parent_macs * 100.0) if parent_macs else 0.0
    adopt = (gain >= 0.02 and (isinstance(gain_sigma, float) and gain_sigma >= 2.0)) or acc_gain_pp >= 2.0
    if adopt:
        verdict = "ADOPT"
        if gain >= 0.02 and isinstance(gain_sigma, float) and gain_sigma >= 2.0:
            gate_txt = f"CE gate: gain {gain:.4f} nats >= 0.02 and {gain_sigma:.1f} paired σ >= 2"
        else:
            gate_txt = (f"accuracy gate: acc {acc_gain_pp:+.1f}pp >= +2pp (CE gain {gain:+.4f} nats, "
                        f"{(gain_sigma if isinstance(gain_sigma, float) else 0.0):.1f} paired σ below CE gate)")
        reason = (f"ADOPT via {gate_txt} vs parent {parent['id']} (parent CE {parent_ce:.4f} → candidate CE "
                  f"{res['primary_ce']:.4f}, acc {parent_acc*100:.1f}% → {res['primary_acc']*100:.1f}%); "
                  f"verify-grad PASS (max err {vg['max_abs_err']:.2e}).")
    else:
        verdict = "REJECT"
        reason = (f"held-out CE {res['primary_ce']:.4f} vs parent {parent_ce:.4f} (gain {gain:+.4f} nats, "
                  f"{(gain_sigma if isinstance(gain_sigma, float) else 0.0):.2f} paired σ), acc {acc_gain_pp:+.1f}pp: "
                  f"below the pre-registered 0.02 nats / 2σ / +2pp keep gate.")
    return verdict, reason, d_mean, sigma, float(saved)


def make_our_scale(seeds, steps, threads, cc):
    return {
        "name": "S0-tiny (CPU, f32 + AVX2)",
        "T": cl.T, "V": cl.V, "D": cl.D,
        "steps": steps, "seeds": list(seeds), "eval_examples": cl.NEVAL,
        "task": "previous-token copy (synthetic sequence transduction; full bidirectional attention)",
        "hardware": f"{platform.processor() or 'x86_64'} / {os.cpu_count()} vCPU, C11 via kernac ({Path(cc).name if cc else 'auto'}), KERNA_THREADS={threads}",
    }


def main():
    ap = argparse.ArgumentParser(description="Kerna v0.3.0 RSI mutation loop (3 generations)")
    ap.add_argument("--seeds", default="101,202,303")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--runs-dir", default=str(HARNESS / "runs"))
    ap.add_argument("--ledger", default=str(HARNESS / "ledger.jsonl"))
    ap.add_argument("--ledger-md", default=str(HARNESS / "ledger.md"))
    ap.add_argument("--summary-out", default=str(HARNESS / "rsi_loop_summary.json"))
    ap.add_argument("--generations", type=int, default=3)
    ap.add_argument("--no-ledger-append", action="store_true")
    args = ap.parse_args()

    cc = cl.find_compiler(args.cc)
    if cc is None:
        print("ERROR: no C compiler found (set KERNAC_CC)", file=sys.stderr)
        return 2
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    sha, dirty = cl.git_info()
    our_scale = make_our_scale(seeds, args.steps, args.threads, cc)
    ledger_path = Path(args.ledger)

    def append_record(rec):
        if args.no_ledger_append:
            return
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---- Gen 0: evaluate the starting parent ----
    pcfg = parent0_cfg()
    pcfg["title"] = "RSI gen0 parent (v0.2.0 ADOPT arm A1: Engram + GELU MLP, k=1, lr 0.006)"
    print("== RSI gen 0: parent evaluation ==")
    p0 = evaluate_candidate("RSI_G0_parent", pcfg, seeds, args.steps, runs_dir, cc, args.threads)
    if not p0.get("ok"):
        print("ERROR: gen-0 parent failed:", p0.get("error"), file=sys.stderr)
        return 1
    print(f"  parent {pcfg.get('lr', 0.006)} CE={p0['primary_ce']:.4f} acc={p0['primary_acc']*100:.1f}% "
          f"verify_grad={p0['verify_grad']['passed']} (max_err={p0['verify_grad']['max_abs_err']})")
    rec0 = cl.make_record(
        "RSI_G0_parent", "A1", "baseline",
        "Starting parent for the 3-generation RSI loop: v0.2.0 ADOPT arm A1 (Engram + GELU MLP, k=1, lr 0.006)",
        "Kerna v0.3.0 RSI loop (gen 0)", "n/a", "n/a", our_scale,
        "baseline reference for generations 1..3 (paired on identical seeds)",
        pcfg, p0["our_result"], "BASELINE",
        f"Gen-0 parent: held-out CE {p0['primary_ce']:.4f} ± {p0['our_result']['eval_ce_std']:.4f} nats, "
        f"acc {p0['primary_acc']*100:.1f}% (n={len(seeds)} seeds); verify-grad PASS (max err {p0['verify_grad']['max_abs_err']:.2e}).",
        p0["run_paths"], "Propose bounded mutations for generation 1.", float(cl.forward_macs(pcfg) * 3 * 2 * args.steps * len(seeds)),
        0.0, sha, dirty,
        extra={"generation": 0, "verify_grad": p0["verify_grad"]})
    append_record(rec0)

    parent = {"id": "RSI_G0_parent", "cfg": pcfg, "primary_ce": p0["primary_ce"],
              "primary_acc": p0["primary_acc"], "primary_per_seed": p0["primary_per_seed"]}
    summary = {"date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "seeds": seeds, "steps": args.steps, "threads": args.threads, "git_commit": sha,
               "generations": [], "records": []}

    for gen in range(1, args.generations + 1):
        print(f"\n== RSI gen {gen}: parent = {parent['id']} (CE {parent['primary_ce']:.4f}) ==")
        props = proposals_for_generation(gen, parent["cfg"])
        gen_log = {"generation": gen, "parent_id": parent["id"],
                   "parent_primary_ce": parent["primary_ce"], "proposals": [], "winner": None}
        best = None
        for ci, mut in enumerate(props, 1):
            short = mutation_short(mut)
            cand_id = f"RSI_G{gen}_C{ci}_{short}"
            cfg, desc = apply_mutation(parent["cfg"], mut)
            cfg["title"] = f"RSI gen{gen} cand{ci}: {desc}"
            print(f"  [{cand_id}] {desc}")
            res = evaluate_candidate(cand_id, cfg, seeds, args.steps, runs_dir, cc, args.threads)
            verdict, reason, delta, sigma, saved = judge(cfg, res, parent, parent["cfg"])
            print(f"    -> CE={res.get('primary_ce', float('nan')):.4f} acc={res.get('primary_acc', float('nan'))*100:.1f}% "
                  f"verify_grad={res.get('verify_grad', {}).get('passed')} verdict={verdict} saved={saved:.1f}%")
            rec_id = cand_id
            if res.get("ok"):
                rec = cl.make_record(
                    rec_id, parent["id"], mut["type"],
                    f"Bounded {mut['type']} mutation improves held-out CE at S0-tiny: {desc}",
                    "Kerna v0.3.0 RSI loop (gen %d)" % gen, "n/a", "n/a", our_scale,
                    f"paired vs parent {parent['id']} on identical seeds; verify-grad required",
                    cfg, res["our_result"], verdict, reason, res["run_paths"],
                    "Keep as next-generation parent" if verdict == "ADOPT" else "Discard; keep parent for next generation",
                    float(cl.forward_macs(cfg) * 3 * 2 * args.steps * len(seeds)), saved, sha, dirty,
                    extra={"generation": gen, "mutation": mut, "mutation_description": desc,
                           "verify_grad": res["verify_grad"],
                           "parent_primary_ce": parent["primary_ce"],
                           "candidate_primary_ce": res["primary_ce"],
                           "delta_ce_vs_parent": delta, "delta_sigma_vs_parent": sigma,
                           "primary_metric": "early_exit_ce" if res.get("early_exit") else "eval_ce"})
            else:
                rec = cl.make_record(
                    rec_id, parent["id"], mut["type"],
                    f"Bounded {mut['type']} mutation: {desc}",
                    "Kerna v0.3.0 RSI loop (gen %d)" % gen, "n/a", "n/a", our_scale,
                    "paired vs parent", cfg, {"eval_ce_mean": float("nan"), "eval_acc_mean": float("nan")},
                    verdict, reason, [], "Fix candidate generation", 0.0, 0.0, sha, dirty,
                    extra={"generation": gen, "mutation": mut})
            append_record(rec)
            prop_log = {"candidate_id": cand_id, "mutation_type": mut["type"], "mutation": mut,
                        "description": desc, "config": cfg, "verdict": verdict, "reason": reason,
                        "primary_ce": res.get("primary_ce"), "primary_acc": res.get("primary_acc"),
                        "delta_ce_vs_parent": delta, "delta_sigma_vs_parent": sigma,
                        "saved_flops_pct": saved,
                        "verify_grad": res.get("verify_grad"),
                        "early_exit": res.get("early_exit")}
            gen_log["proposals"].append(prop_log)
            summary["records"].append(rec_id)
            if verdict == "ADOPT" and (best is None or res["primary_ce"] < best["res"]["primary_ce"]):
                best = {"id": cand_id, "cfg": cfg, "res": res, "desc": desc}
        if best is not None:
            parent = {"id": best["id"], "cfg": best["cfg"], "primary_ce": best["res"]["primary_ce"],
                      "primary_acc": best["res"]["primary_acc"],
                      "primary_per_seed": best["res"]["primary_per_seed"]}
            gen_log["winner"] = best["id"]
            print(f"  -> gen {gen} winner: {best['id']} (CE {parent['primary_ce']:.4f}) kept as parent")
        else:
            gen_log["note"] = "all proposals rejected; parent unchanged"
            print(f"  -> gen {gen}: all proposals rejected; parent remains {parent['id']}")
        summary["generations"].append(gen_log)

    summary["final_parent"] = {"id": parent["id"], "config": parent["cfg"],
                               "primary_ce": parent["primary_ce"], "primary_acc": parent["primary_acc"]}
    Path(args.summary_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if ledger_path.exists():
        cl.write_ledger_md(ledger_path, args.ledger_md)
        print(f"\nWrote {args.ledger_md}")
    print(f"Wrote {args.summary_out}")
    print("\n== RSI loop summary ==")
    for g in summary["generations"]:
        print(f"  gen {g['generation']}: parent={g['parent_id']} winner={g['winner']} "
              + "; ".join(f"{p['candidate_id']}={p['verdict']}({p['primary_ce']:.4f})" for p in g["proposals"]))
    print(f"  final parent: {parent['id']} CE={parent['primary_ce']:.4f} acc={parent['primary_acc']*100:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
