#!/usr/bin/env python3
"""Kerna v0.4.0 RSI mutation loop, generations 4-6 (continues harness/ledger.jsonl).

Starting parent (gen-4 parent): the v0.4.0 champion core on the HARDER
`mix_induction` task (T=16, V=8):
  Engram (1024 x 16) + SwiGLU(H=42) + shared core looped k=4 + LayerScale(0.1)
  + RoPE + RMSNorm, lr 0.006, AdamW, 600 steps (screen frontier).

Upgraded acceptance rule (fixes the v0.3.0 `heads 4->2` 0.0295 false rejection):
  screen       : 3 seeds [101,202,303]; a candidate that beats the parent CE by
                 more than 1 paired sigma (sigma <= -1.0), OR gains >= +2pp
                 accuracy, OR (early-exit candidate) meets the early-exit gate on
                 the screen (EE CE within +0.02 nats of the parent full CE and
                 >= 20% inference MACs saved) AUTOMATICALLY triggers a 5-seed
                 confirmation rerun before any adopt/reject decision.
  confirmation : seeds [101,202,303,404,505] (screen seeds reused + parent and
                 candidate rerun on 404,505); the pre-registered gate is then
                 applied to the 5-seed paired statistics:
                    standard  : CE gain >= 0.02 nats AND >= 2 paired sigma, or
                                accuracy gain >= +2pp
                    early-exit: EE CE <= parent full CE + 0.02 nats AND
                                >= 20% inference MACs saved
  Candidates that do not trigger confirmation are REJECTed on the screen.

Every candidate is compiled, run, and checked with `kernac verify-grad`
(finite-difference gradient check must PASS) before its result is used.
Records are appended to the append-only harness/ledger.jsonl with the same
schema as v0.2.0/v0.3.0 (parent_id, mutation_type, budget_flops,
saved_flops_pct, verdict, git_commit, verify_grad, ...).

Generations:
  gen 4: engram_heads 4 -> 2 ; engram_table_rows 1024 -> 2048
  gen 5: layerscale init 0.1 -> 0.05 ; 0.1 -> 0.2 ; swiglu_width 42 -> 63 (x1.5)
  gen 6: early_exit_threshold 0.7 (+ multi-exit aux CE after core iter 3, w=0.2)
         ; swiglu_width 42 -> 32 (x0.75)

Usage:
  python3 harness/rsi_loop_v4.py [--steps 1200] [--threads 4] [--cc zig]
                                 [--no-ledger-append]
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
SCREEN_SEEDS = [101, 202, 303]
CONFIRM_SEEDS = [101, 202, 303, 404, 505]
GEN_START = 4
GEN_END = 6


def mean(xs):
    return statistics.fmean(xs) if xs else float("nan")


def std(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def parent0_cfg():
    """Gen-4 parent: LayerScale(0.1) + Looped k=4 + Engram + SwiGLU(42) champion core."""
    return dict(k=4, shared=True, eng=True, mlp="swiglu", q8=False, swiglu_hidden=42,
                layerscale=0.1, engram_rows=1024, lr=0.006, task=TASK,
                title="RSI gen4 parent (champion core: LayerScale(0.1)+Looped k=4+Engram+SwiGLU(42), lr 0.006)")


def proposals_for_generation(gen):
    if gen == 4:
        return [
            {"type": "engram_heads", "delta": -2},
            {"type": "engram_table_rows", "dir": "up"},
        ]
    if gen == 5:
        return [
            {"type": "layerscale", "to": 0.05},
            {"type": "layerscale", "to": 0.2},
            {"type": "swiglu_width", "factor": 1.5},
        ]
    if gen == 6:
        return [
            {"type": "early_exit_threshold", "threshold": 0.7, "aux_weight": 0.2},
            {"type": "swiglu_width", "factor": 0.75},
        ]
    return []


def mutation_short(mut):
    t = mut["type"]
    if t == "engram_heads":
        return f"heads{mut['delta']:+d}".replace("+", "p").replace("-", "m")
    if t == "engram_table_rows":
        return f"table_{mut['dir']}"
    if t == "layerscale":
        return f"ls_{mut['to']:g}".replace(".", "p")
    if t == "swiglu_width":
        return f"swiglu_x{mut['factor']:g}".replace(".", "p")
    if t == "early_exit_threshold":
        return f"early_exit_{mut['threshold']:g}".replace(".", "p")
    return t


def apply_mutation(cfg, mut):
    """Return (new_cfg, human description). Bounds enforced here."""
    c = dict(cfg)
    c.pop("early_exit", None)
    c.pop("aux_loss_weights", None)
    t = mut["type"]
    if t == "engram_heads":
        old = int(c.get("engram_heads", 4))
        new = max(1, min(4, old + int(mut["delta"])))
        c["engram_heads"] = new
        return c, f"Engram heads {old} -> {new} (KERNA_ENGRAM_HEADS runtime knob, bounded [1, 4])"
    if t == "engram_table_rows":
        old = cl._er(c)
        new = old * 2 if mut["dir"] == "up" else max(64, old // 2)
        new = min(4096, max(64, new))
        c["engram_rows"] = int(new)
        return c, f"Engram table rows {old} -> {new} (inactive host RAM, bounded [64, 4096])"
    if t == "layerscale":
        old = c.get("layerscale")
        new = min(0.5, max(0.001, float(mut["to"])))
        c["layerscale"] = new
        return c, f"LayerScale init gamma {old} -> {new} (learned per-channel residual scale, bounded [0.001, 0.5])"
    if t == "swiglu_width":
        if c["mlp"] == "swiglu":
            old = cl._h_swig(c)
            new = min(128, max(16, int(round(old * float(mut["factor"])))))
            c["swiglu_hidden"] = new
            return c, f"SwiGLU hidden {old} -> {new} (bounded [16, 128])"
        old = cl._h_gelu(c)
        new = min(128, max(16, int(round(old * float(mut["factor"])))))
        c["hidden_gelu"] = new
        return c, f"GELU hidden {old} -> {new} (bounded [16, 128])"
    if t == "early_exit_threshold":
        thr = float(mut["threshold"])
        c["shared"] = True
        c["early_exit"] = [thr]
        w = float(mut.get("aux_weight", 0.2))
        c["aux_loss_weights"] = {c["k"] - 2: w}
        return c, (f"confidence-gated early exit thr {thr:g} (seq_conf >= {thr:g} stops after a core "
                   f"iteration) + multi-exit supervision: aux CE after core iteration {c['k'] - 1} "
                   f"weight {w:g} (main exit 1.0)")
    raise ValueError(f"unknown mutation type {t}")


class Runner:
    """Runs + caches per-(config, seed, steps) results and verify-grad evidence."""

    def __init__(self, runs_dir, cc, threads, steps):
        self.runs_dir = Path(runs_dir)
        self.cc = cc
        self.threads = threads
        self.steps = steps
        self.cache = {}

    @staticmethod
    def key(cfg, seed):
        c = {k: v for k, v in cfg.items() if k not in ("title",)}
        return json.dumps(c, sort_keys=True) + f"|s{seed}"

    def run_seed(self, run_id, cfg, seed):
        k = self.key(cfg, seed)
        if k in self.cache:
            return self.cache[k]
        r = cl.run_one(run_id, cfg, seed, self.steps, self.runs_dir, self.cc, self.threads)
        self.cache[k] = r
        return r

    def verify_grad(self, run_id, cfg, src_path):
        vbin = Path(src_path).parent / "verify.bin"
        env = dict(os.environ)
        env["KERNA_THREADS"] = str(self.threads)
        if cfg.get("eng") and cfg.get("engram_heads"):
            env["KERNA_ENGRAM_HEADS"] = str(cfg["engram_heads"])
        cmd = [KERNAC, "verify-grad", str(src_path), "-o", str(vbin), "--threads", str(self.threads)]
        if self.cc:
            cmd += ["--cc", self.cc]
        vrc, vout, verr, vwall, _ = cl.wait4_run(cmd, env=env, timeout=300)
        (Path(src_path).parent / "verify_stdout.txt").write_text(vout, encoding="utf-8")
        max_errs = []
        for ln in vout.splitlines():
            if ln.startswith("VERIFY_GRAD") and "max_abs_err=" in ln:
                try:
                    max_errs.append(float(ln.split("max_abs_err=")[1].split()[0]))
                except Exception:
                    pass
        return {"passed": bool(vrc == 0 and "ALL_GRAD_CHECKS_PASSED" in vout),
                "max_abs_err": max(max_errs) if max_errs else None,
                "wall_s": vwall}

    def eval_candidate(self, rec_id, cfg, seeds, verify_seed=None):
        """Run seeds, verify-grad once. Returns dict with per-seed CE/ACC and EE stats."""
        rows = {}
        for seed in seeds:
            r = self.run_seed(rec_id, cfg, seed)
            rows[seed] = r
        ok = all(r.get("ok") for r in rows.values())
        if not ok:
            bad = next((r for r in rows.values() if not r.get("ok")), {})
            return {"ok": False, "error": bad.get("error") or bad.get("detail"), "rows": rows}
        vseed = verify_seed if verify_seed in rows else seeds[0]
        vsrc = Path(rows[vseed]["dir"]) / "model.krn"
        vg = self.verify_grad(rec_id, cfg, vsrc)
        per_ce = {s: rows[s]["kv"].get("EVAL_CE") for s in seeds}
        per_acc = {s: rows[s]["kv"].get("EVAL_ACC") for s in seeds}
        out = {
            "ok": True,
            "rows": rows,
            "verify_grad": vg,
            "per_ce": per_ce,
            "per_acc": per_acc,
            "ce_mean": mean([per_ce[s] for s in seeds]),
            "ce_std": std([per_ce[s] for s in seeds]),
            "acc_mean": mean([per_acc[s] for s in seeds]),
            "acc_std": std([per_acc[s] for s in seeds]),
            "run_paths": [str(Path(rows[s]["dir"]).resolve().relative_to(ROOT))
                          if str(Path(rows[s]["dir"]).resolve()).startswith(str(ROOT)) else str(rows[s]["dir"])
                          for s in seeds],
        }
        if cfg.get("early_exit") is not None:
            ee_ce = {s: rows[s]["kv"].get("EE_0_CE") for s in seeds}
            ee_acc = {s: rows[s]["kv"].get("EE_0_ACC") for s in seeds}
            ee_lay = {s: rows[s]["kv"].get("EE_0_AVG_LAYERS") for s in seeds}
            ee_sav = {s: rows[s]["kv"].get("EE_0_SAVED_PCT") for s in seeds}
            out["ee"] = {
                "threshold": cfg["early_exit"][0],
                "per_ce": ee_ce, "per_acc": ee_acc, "per_layers": ee_lay, "per_saved": ee_sav,
                "ce_mean": mean([ee_ce[s] for s in seeds]), "ce_std": std([ee_ce[s] for s in seeds]),
                "acc_mean": mean([ee_acc[s] for s in seeds]),
                "avg_layers_mean": mean([ee_lay[s] for s in seeds]),
                "saved_pct_mean": mean([ee_sav[s] for s in seeds]),
            }
        return out


def paired_stats(cand_per_seed, parent_per_seed, seeds):
    ds = [cand_per_seed[s] - parent_per_seed[s] for s in seeds]
    m = mean(ds)
    s = std(ds) if len(ds) > 1 else 0.0
    sigma = (m / s) if s > 0 else (0.0 if m == 0 else math.copysign(float("inf"), m))
    return {"deltas": ds, "mean": m, "std": s, "sigma": sigma}


def main():
    ap = argparse.ArgumentParser(description="Kerna v0.4.0 RSI mutation loop (generations 4-6)")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--runs-dir", default=str(HARNESS / "runs"))
    ap.add_argument("--ledger", default=str(HARNESS / "ledger.jsonl"))
    ap.add_argument("--ledger-md", default=str(HARNESS / "ledger.md"))
    ap.add_argument("--summary-out", default=str(HARNESS / "rsi_loop_v4_summary.json"))
    ap.add_argument("--no-ledger-append", action="store_true")
    args = ap.parse_args()

    cc = cl.find_compiler(args.cc)
    if cc is None:
        print("ERROR: no C compiler found (set KERNAC_CC)", file=sys.stderr)
        return 2
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    sha, dirty = cl.git_info()
    runner = Runner(runs_dir, cc, args.threads, args.steps)
    our_scale = {
        "name": "S0-tiny-hard (CPU, f32 + AVX-512/AVX2)", "T": cl.T, "V": cl.V, "D": cl.D,
        "steps": args.steps, "seeds": SCREEN_SEEDS, "confirm_seeds": CONFIRM_SEEDS,
        "eval_examples": cl.NEVAL, "task": TASK,
        "hardware": f"{platform.processor() or 'x86_64'} / {os.cpu_count()} vCPU, C11 via kernac "
                    f"({Path(cc).name}), KERNA_THREADS={args.threads}",
    }
    ledger_path = Path(args.ledger)

    def append_record(rec):
        if args.no_ledger_append:
            return
        with ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def build_record(rec_id, parent_id, mutation_type, claim, cfg, res, verdict, reason,
                     next_action, saved_pct, extra=None, seeds_used=None):
        seeds_used = seeds_used or SCREEN_SEEDS
        our_result = {
            "metric": "heldout_cross_entropy_nats (lower is better)",
            "eval_ce_mean": res["ce_mean"], "eval_ce_std": res["ce_std"],
            "eval_acc_mean": res["acc_mean"], "eval_acc_std": res["acc_std"],
            "n_seeds": len(seeds_used), "seeds": seeds_used,
            "per_seed_eval_ce": [res["per_ce"][s] for s in seeds_used],
            "per_seed_eval_acc": [res["per_acc"][s] for s in seeds_used],
            "params_active": cl.param_count_active(cfg),
            "params_inactive_table": cl.param_count_inactive(cfg),
            "table_bytes": cl.param_count_inactive(cfg) * 4,
            "train_macs_per_step": cl.forward_macs(cfg) * 3,
            "infer_macs_per_seq": cl.forward_macs(cfg),
            "all_valid": True,
            "verify_grad": res["verify_grad"],
            "task": TASK,
        }
        if "ee" in res:
            our_result["early_exit"] = res["ee"]
        return cl.make_record(
            rec_id, parent_id, mutation_type, claim, f"Kerna v0.4.0 RSI loop (gen {extra.get('generation') if extra else '?'})",
            "n/a", "n/a", our_scale, f"paired on identical seeds {seeds_used} (task {TASK})",
            cfg, our_result, verdict, reason, res.get("run_paths", []), next_action,
            float(cl.forward_macs(cfg) * 3 * 2 * args.steps * len(seeds_used)), saved_pct, sha, dirty,
            extra=extra or {})

    # ---- Gen-4 parent baseline on the screen seeds ----
    print("== RSI v0.4 gen 4..6: parent evaluation (screen seeds %s) ==" % SCREEN_SEEDS)
    pcfg = parent0_cfg()
    pres = runner.eval_candidate("RSI_G4_parent", pcfg, SCREEN_SEEDS)
    if not pres.get("ok"):
        print("ERROR: parent failed:", pres.get("error"), file=sys.stderr)
        return 1
    print(f"  parent: CE={pres['ce_mean']:.4f}±{pres['ce_std']:.4f} acc={pres['acc_mean']*100:.1f}% "
          f"verify_grad={pres['verify_grad']['passed']} (max err {pres['verify_grad']['max_abs_err']})")
    rec0 = build_record(
        "RSI_G4_parent", "RSI_G1_C2_table_up", "baseline",
        "Gen-4 parent for the v0.4.0 RSI loop: champion core on the harder mix_induction task "
        "(Engram 1024x16 + SwiGLU(42) + looped shared core k=4 + LayerScale(0.1), lr 0.006)",
        pcfg, pres, "BASELINE",
        f"Gen-4 parent: held-out CE {pres['ce_mean']:.4f} ± {pres['ce_std']:.4f} nats, acc "
        f"{pres['acc_mean']*100:.1f}% on mix_induction (n=3 screen seeds); verify-grad PASS "
        f"(max err {pres['verify_grad']['max_abs_err']:.2e}).",
        "Propose bounded mutations for generation 4.",
        0.0, extra={"generation": GEN_START, "verify_grad": pres["verify_grad"]})
    append_record(rec0)

    parent = {"id": "RSI_G4_parent", "cfg": pcfg, "res": pres,
              "cache": {s: pres for s in []}}
    # cache of 5-seed evaluations per config key
    confirm_cache = {}

    def full_eval(rec_id, cfg, seeds):
        k = json.dumps({kk: vv for kk, vv in cfg.items() if kk != "title"}, sort_keys=True) + "|" + ",".join(map(str, seeds))
        if k not in confirm_cache:
            confirm_cache[k] = runner.eval_candidate(rec_id, cfg, seeds)
        return confirm_cache[k]

    summary = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task": TASK, "steps": args.steps, "threads": args.threads, "git_commit": sha,
        "screen_seeds": SCREEN_SEEDS, "confirm_seeds": CONFIRM_SEEDS,
        "generations": [], "records": ["RSI_G4_parent"],
        "acceptance_rule": ("3-seed screen: CE gain > 1 paired sigma OR acc gain >= +2pp OR early-exit gate "
                            "=> automatic 5-seed confirmation rerun (seeds 101..505); final verdict from "
                            "5-seed paired stats: CE gain >= 0.02 nats AND >= 2 paired sigma, or acc gain "
                            ">= +2pp, or early-exit EE CE <= parent + 0.02 nats AND >= 20% MAC saved."),
    }

    for gen in range(GEN_START, GEN_END + 1):
        print(f"\n== RSI gen {gen}: parent = {parent['id']} (screen CE {parent['res']['ce_mean']:.4f}) ==")
        props = proposals_for_generation(gen)
        gen_log = {"generation": gen, "parent_id": parent["id"],
                   "parent_screen_ce": parent["res"]["ce_mean"], "proposals": [], "winner": None}
        best = None
        for ci, mut in enumerate(props, 1):
            short = mutation_short(mut)
            cand_id = f"RSI_G{gen}_C{ci}_{short}"
            cfg, desc = apply_mutation(parent["cfg"], mut)
            cfg["title"] = f"RSI gen{gen} cand{ci}: {desc}"
            print(f"  [{cand_id}] {desc}")
            res = runner.eval_candidate(cand_id, cfg, SCREEN_SEEDS)
            prop_log = {"candidate_id": cand_id, "mutation_type": mut["type"], "mutation": mut,
                        "description": desc, "config": cfg}
            if not res.get("ok"):
                verdict, reason, saved = "INVALID", f"candidate run failed: {res.get('error')}", 0.0
                print(f"    -> INVALID: {reason}")
                rec = build_record(cand_id, parent["id"], mut["type"], f"Bounded {mut['type']} mutation: {desc}",
                                   cfg, {"ce_mean": float("nan"), "ce_std": float("nan"), "acc_mean": float("nan"),
                                         "acc_std": float("nan"), "per_ce": {}, "per_acc": {}, "run_paths": [],
                                         "verify_grad": {"passed": False, "max_abs_err": None}},
                                   verdict, reason, "Fix candidate generation", 0.0,
                                   extra={"generation": gen, "mutation": mut})
                append_record(rec)
                prop_log.update({"verdict": verdict, "reason": reason})
                gen_log["proposals"].append(prop_log)
                summary["records"].append(cand_id)
                continue

            vg = res["verify_grad"]
            if not vg["passed"]:
                verdict, reason, saved = "INVALID", f"verify-grad failed (max_abs_err={vg.get('max_abs_err')}); rejected as numerically invalid.", 0.0
                print(f"    -> INVALID: verify-grad failed")
                rec = build_record(cand_id, parent["id"], mut["type"], f"Bounded {mut['type']} mutation: {desc}",
                                   cfg, res, verdict, reason, "Fix numerics", 0.0,
                                   extra={"generation": gen, "mutation": mut, "verify_grad": vg})
                append_record(rec)
                prop_log.update({"verdict": verdict, "reason": reason, "verify_grad": vg})
                gen_log["proposals"].append(prop_log)
                summary["records"].append(cand_id)
                continue

            pref = parent["res"]
            is_ee = cfg.get("early_exit") is not None
            screen = {"seeds": SCREEN_SEEDS, "cand_ce": res["ce_mean"], "cand_acc": res["acc_mean"],
                      "parent_ce": pref["ce_mean"], "parent_acc": pref["acc_mean"]}
            saved = 0.0
            if is_ee:
                ps = paired_stats(res["ee"]["per_ce"], pref["per_ce"], SCREEN_SEEDS)
                delta_ce = res["ee"]["ce_mean"] - pref["ce_mean"]
                saved = res["ee"]["saved_pct_mean"]
                screen.update({"metric": "early_exit_ce", "ee_ce": res["ee"]["ce_mean"], "delta_ce": delta_ce,
                               "sigma": ps["sigma"], "saved_pct": saved,
                               "avg_layers": res["ee"]["avg_layers_mean"], "ee_acc": res["ee"]["acc_mean"]})
                triggered = (delta_ce <= 0.02) and (saved >= 20.0)
                trigger_why = (f"early-exit gate met on screen: EE CE {res['ee']['ce_mean']:.4f} vs parent full CE "
                               f"{pref['ce_mean']:.4f} (Δ {delta_ce:+.4f} <= +0.02) and saved {saved:.1f}% >= 20%"
                               if triggered else
                               f"early-exit screen: EE CE {res['ee']['ce_mean']:.4f} (Δ {delta_ce:+.4f}), saved {saved:.1f}%")
            else:
                ps = paired_stats(res["per_ce"], pref["per_ce"], SCREEN_SEEDS)
                gain = pref["ce_mean"] - res["ce_mean"]
                acc_gain_pp = (res["acc_mean"] - pref["acc_mean"]) * 100.0
                screen.update({"metric": "eval_ce", "gain": gain, "delta_ce": ps["mean"], "sigma": ps["sigma"],
                               "acc_gain_pp": acc_gain_pp})
                triggered = (ps["sigma"] <= -1.0) or (acc_gain_pp >= 2.0)
                trigger_why = (f"screen: CE gain {gain:+.4f} nats ({-ps['sigma']:.2f} paired σ), acc {acc_gain_pp:+.1f}pp")
            screen["triggered_confirmation"] = triggered
            print(f"    -> screen CE={res['ce_mean']:.4f} acc={res['acc_mean']*100:.1f}% " + trigger_why
                  + (f" | EE CE={res['ee']['ce_mean']:.4f} layers={res['ee']['avg_layers_mean']:.2f} saved={saved:.1f}%" if is_ee else ""))

            confirmation = {"ran": False}
            rec_res = res
            if triggered:
                conf_res = full_eval(cand_id, cfg, CONFIRM_SEEDS)
                parent_conf = full_eval(parent["id"], parent["cfg"], CONFIRM_SEEDS)
                if not conf_res.get("ok") or not parent_conf.get("ok"):
                    verdict, reason = "INVALID", "5-seed confirmation run failed"
                else:
                    confirmation["ran"] = True
                    rec_res = conf_res
                    confirmation["seeds"] = CONFIRM_SEEDS
                    confirmation["cand_ce"] = conf_res["ce_mean"]
                    confirmation["cand_acc"] = conf_res["acc_mean"]
                    confirmation["parent_ce"] = parent_conf["ce_mean"]
                    confirmation["parent_acc"] = parent_conf["acc_mean"]
                    if is_ee:
                        ps5 = paired_stats(conf_res["ee"]["per_ce"], parent_conf["per_ce"], CONFIRM_SEEDS)
                        d5 = conf_res["ee"]["ce_mean"] - parent_conf["ce_mean"]
                        sav5 = conf_res["ee"]["saved_pct_mean"]
                        acc5 = conf_res["ee"]["acc_mean"]
                        confirmation.update({"metric": "early_exit_ce", "ee_ce": conf_res["ee"]["ce_mean"],
                                             "delta_ce": d5, "sigma": ps5["sigma"], "saved_pct": sav5,
                                             "avg_layers": conf_res["ee"]["avg_layers_mean"],
                                             "per_seed_ee_ce": [conf_res["ee"]["per_ce"][s] for s in CONFIRM_SEEDS]})
                        adopt = (d5 <= 0.02) and (sav5 >= 20.0)
                        verdict = "ADOPT" if adopt else "REJECT"
                        reason = (f"5-seed confirmation (n=5): EE CE {conf_res['ee']['ce_mean']:.4f} vs parent full CE "
                                  f"{parent_conf['ce_mean']:.4f} (Δ {d5:+.4f}, gate <= +0.02), EE acc {acc5*100:.1f}%, "
                                  f"avg layers {conf_res['ee']['avg_layers_mean']:.2f}/{cfg['k']}, saved {sav5:.1f}% "
                                  f"inference MACs (gate >= 20%): " + ("ADOPT." if adopt else "REJECT."))
                        saved = sav5
                        res["o5"] = conf_res
                        parent["res_o5"] = parent.get("res_o5") or parent_conf
                    else:
                        ps5 = paired_stats(conf_res["per_ce"], parent_conf["per_ce"], CONFIRM_SEEDS)
                        gain5 = parent_conf["ce_mean"] - conf_res["ce_mean"]
                        acc5_pp = (conf_res["acc_mean"] - parent_conf["acc_mean"]) * 100.0
                        confirmation.update({"metric": "eval_ce", "gain": gain5, "delta_ce": ps5["mean"],
                                             "sigma": ps5["sigma"], "acc_gain_pp": acc5_pp,
                                             "per_seed_delta": ps5["deltas"]})
                        adopt = (gain5 >= 0.02 and ps5["sigma"] <= -2.0) or (acc5_pp >= 2.0)
                        verdict = "ADOPT" if adopt else "REJECT"
                        if gain5 >= 0.02 and ps5["sigma"] <= -2.0:
                            gate_txt = f"CE gate: 5-seed gain {gain5:.4f} nats >= 0.02 AND {ps5['sigma']:.2f} paired σ <= -2"
                        elif acc5_pp >= 2.0:
                            gate_txt = (f"accuracy gate: 5-seed acc {acc5_pp:+.1f}pp >= +2pp (CE gain {gain5:+.4f} nats, "
                                        f"{ps5['sigma']:+.2f} paired σ)")
                        else:
                            gate_txt = (f"below gate: 5-seed CE gain {gain5:+.4f} nats ({ps5['sigma']:+.2f} paired σ), "
                                        f"acc {acc5_pp:+.1f}pp")
                        reason = (f"5-seed confirmation (n=5): {gate_txt}. Parent CE {parent_conf['ce_mean']:.4f} → "
                                  f"candidate {conf_res['ce_mean']:.4f}; verify-grad PASS (max err {vg['max_abs_err']:.2e}).")
                    confirmation["verdict"] = verdict
                    print(f"    -> 5-seed confirmation: CE {conf_res['ce_mean']:.4f} vs parent {parent_conf['ce_mean']:.4f} "
                          f"σ={paired_stats(conf_res['per_ce'], parent_conf['per_ce'], CONFIRM_SEEDS)['sigma']:+.2f} "
                          + (f"EE saved={confirmation.get('saved_pct', 0):.1f}% " if is_ee else "")
                          + f"=> {verdict}")
            else:
                verdict = "REJECT"
                reason = (f"screen (3 seeds) below the >1σ trigger: CE {res['ce_mean']:.4f} vs parent "
                          f"{pref['ce_mean']:.4f} ({trigger_why}); no 5-seed confirmation run." if not is_ee else
                          trigger_why + " — below early-exit gate on screen; no 5-seed confirmation run.")
                print(f"    -> REJECT (screen only)")

            prop_log.update({"verdict": verdict, "reason": reason, "screen": screen,
                             "confirmation": confirmation, "verify_grad": vg,
                             "candidate_ce": res["ce_mean"], "candidate_acc": res["acc_mean"],
                             "saved_flops_pct": saved})
            if "ee" in res:
                prop_log["early_exit"] = res["ee"]
            gen_log["proposals"].append(prop_log)
            summary["records"].append(cand_id)

            rec_seeds = CONFIRM_SEEDS if confirmation.get("ran") else SCREEN_SEEDS
            rec_res = rec_res if confirmation.get("ran") else res
            extra = {"generation": gen, "mutation": mut, "mutation_description": desc,
                     "verify_grad": vg, "screen": screen, "confirmation": confirmation,
                     "parent_screen_ce": pref["ce_mean"],
                     "candidate_ce_used": (confirmation.get("cand_ce") if confirmation.get("ran") else res["ce_mean"]),
                     "primary_metric": "early_exit_ce" if is_ee else "eval_ce"}
            rec = build_record(cand_id, parent["id"], mut["type"],
                               f"Bounded {mut['type']} mutation on mix_induction: {desc}",
                               cfg, rec_res, verdict, reason,
                               "Keep as next-generation parent" if verdict == "ADOPT" else "Discard; keep parent",
                               saved, extra=extra, seeds_used=rec_seeds)
            append_record(rec)
            if verdict == "ADOPT":
                cand_primary_ce = confirmation["cand_ce"] if confirmation.get("ran") else res["ce_mean"]
                if best is None or cand_primary_ce < best["primary_ce"]:
                    best = {"id": cand_id, "cfg": cfg, "res": res,
                            "primary_ce": cand_primary_ce,
                            "primary_acc": confirmation["cand_acc"] if confirmation.get("ran") else res["acc_mean"]}
        if best is not None:
            parent = {"id": best["id"], "cfg": best["cfg"], "res": best["res"],
                      "primary_ce": best["primary_ce"]}
            gen_log["winner"] = best["id"]
            print(f"  -> gen {gen} winner: {best['id']} (CE {best['primary_ce']:.4f}) kept as parent")
        else:
            gen_log["note"] = "all proposals rejected; parent unchanged"
            print(f"  -> gen {gen}: all proposals rejected; parent remains {parent['id']}")
        summary["generations"].append(gen_log)

    summary["final_parent"] = {"id": parent["id"], "config": parent["cfg"],
                               "primary_ce": parent.get("primary_ce", parent["res"]["ce_mean"])}
    Path(args.summary_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if ledger_path.exists():
        cl.write_ledger_md(ledger_path, args.ledger_md)
        print(f"\nWrote {args.ledger_md}")
    print(f"Wrote {args.summary_out}")
    print("\n== RSI v0.4 loop summary ==")
    for g in summary["generations"]:
        print(f"  gen {g['generation']}: parent={g['parent_id']} winner={g['winner']} "
              + "; ".join(f"{p['candidate_id']}={p['verdict']}" for p in g["proposals"]))
    print(f"  final parent: {parent['id']} CE={summary['final_parent']['primary_ce']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
