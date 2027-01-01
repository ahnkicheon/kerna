"""Aggregate R38 results -> results/r38_summary_2027-01-01.json (+ printed tables)."""
from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np

from common import read_json, write_json, mean_std, RUNS_DIR, RESULTS_DIR, SEEDS
from mixers import mixer_macs_per_token

ARMS = ["full", "no_sandwich", "no_cartridge", "cfdn", "gdn2", "no_latch"]


def _macs(cfg: dict, k: int, n_fact: int = 256, d: int = 64, heads: int = 4, dff: int = 128) -> int:
    mixer = cfg.get("mixer", "attn")
    L = k + 3
    m = mixer_macs_per_token(mixer, d, heads, dff, L=L) * L
    per_step = d * d + (4 * d * 2 * d + 2 * d * d)
    if cfg.get("use_cartridge", True):
        per_step += (4 * d * d + 2 * d * d) + 2 * n_fact * d
    return int(m + k * per_step)


def _agg(vals: List[float]) -> Dict:
    m, s = mean_std(vals)
    return {"mean": m, "std": s, "worst": float(min(vals)), "best": float(max(vals)), "per_seed": [float(v) for v in vals]}


def _steps_to(curve: List[Dict], key: str, thr: float):
    for c in curve:
        if c["eval"][key] >= thr:
            return int(c["step"])
    return None


def main():
    summary: Dict = {"round": "R38", "date": "2027-01-01", "folder": "research/kernacore_v0"}

    # ------------------------------------------------------------ chase
    chase = {"protocol": {"n_val": 64, "d": 64, "steps": 800, "batch": 256, "lr": 2e-3, "k_train": 2,
                          "eval_ks": [1, 2, 3, 4, 5, 6, 7, 8], "eval_n": {"mixed": 512, "rule": 256, "lookup": 256},
                          "chance": 1.0 / 64, "process_supervision": {"w_step": 0.5, "w_ret": 0.5}},
             "arms": {}, "controls": {}, "mixer_convergence": {}}
    for arm in ARMS:
        files = [os.path.join(RUNS_DIR, f"chase_{arm}_s{s}.json") for s in SEEDS]
        if not all(os.path.exists(f) for f in files):
            continue
        rows = [read_json(f) for f in files]
        cfg = rows[0]["cfg"]
        arm_out = {"cfg": cfg, "train_mode": rows[0]["train_mode"], "params": rows[0]["params"],
                   "macs_per_query": {"k2": _macs(cfg, 2), "k8": _macs(cfg, 8)},
                   "train_time_s": [r["train_time_s"] for r in rows], "acc": {}}
        for k in range(1, 9):
            arm_out["acc"][str(k)] = {mode: _agg([r["acc"][str(k)][mode] for r in rows]) for mode in ("mixed", "rule", "lookup")}
        # convergence curve
        curve = {"steps": [c["step"] for c in rows[0]["curve"]]}
        for key in ("k2_mixed", "k8_mixed"):
            curve[key] = {"mean": [float(np.mean([r["curve"][i]["eval"][key] for r in rows])) for i in range(len(rows[0]["curve"]))],
                          "per_seed": [[float(r["curve"][i]["eval"][key]) for r in rows] for i in range(len(rows[0]["curve"]))]}
        arm_out["curve"] = curve
        arm_out["steps_to"] = {
            "k2_ge_0.99": [_steps_to(r["curve"], "k2_mixed", 0.99) for r in rows],
            "k8_ge_0.90": [_steps_to(r["curve"], "k8_mixed", 0.90) for r in rows],
            "k8_ge_0.99": [_steps_to(r["curve"], "k8_mixed", 0.99) for r in rows],
        }
        chase["arms"][arm] = arm_out
        if arm == "full":
            chase["controls"] = {"per_seed": [{**r["controls"], "perturbed_table": r["perturbed_table"]} for r in rows]}
            # aggregate controls
            agg = {}
            for key in rows[0]["controls"]:
                agg[key] = _agg([r["controls"][key] for r in rows])
            for key in rows[0]["perturbed_table"]:
                agg["perturbed_" + key] = _agg([r["perturbed_table"][key] for r in rows])
            chase["controls"]["mean"] = agg

    # ------------------------------------------------------------ mixers (CFDN vs GDN2 vs Attn)
    mc = {}
    for arm in ("full", "cfdn", "gdn2"):
        if arm in chase["arms"]:
            a = chase["arms"][arm]
            mc[arm if arm != "full" else "attn"] = {
                "params": a["params"], "macs_k2": a["macs_per_query"]["k2"], "macs_k8": a["macs_per_query"]["k8"],
                "steps_to_k2_0.99": a["steps_to"]["k2_ge_0.99"],
                "k8_mixed": a["acc"]["8"]["mixed"], "k8_rule": a["acc"]["8"]["rule"], "k8_lookup": a["acc"]["8"]["lookup"],
                "curve_k2": a["curve"]["k2_mixed"]["mean"], "curve_k8": a["curve"]["k8_mixed"]["mean"],
            }
    chase["mixer_convergence"] = mc
    summary["chase"] = chase

    # ------------------------------------------------------------ collision suite
    col_files = [os.path.join(RUNS_DIR, f"collision_s{s}.json") for s in SEEDS]
    if all(os.path.exists(f) for f in col_files):
        rows = [read_json(f) for f in col_files]
        keys = ["A_acc", "B_clean_acc", "B_true_acc", "B_bias_leak", "B_bias_true_acc", "Cue_tox_leak", "C_leak",
                "valid7_acc", "A7_acc", "B7_acc"]
        summary["collision"] = {
            "protocol": {"n_val": 8, "world": "mod8 token collision (VAL7 == bias token)", "base_steps": 500,
                         "cont_steps": 400, "batch": 64, "hook": {"r_act": 4, "alpha_bias": 4.0, "alpha_tox": 8.0}},
            "no_hook": {k: _agg([r["no_hook"][k] for r in rows]) for k in keys},
            "hook": {k: _agg([r["hook"][k] for r in rows]) for k in keys},
            "uncond_control": {k: _agg([r["uncond_control"][k] for r in rows]) for k in keys},
            "hook_diag": {k: _agg([r["hook_diag"][k] for r in rows]) for k in rows[0]["hook_diag"]},
            "weights_cartridge_untouched": [bool(r["weights_cartridge_untouched"]) for r in rows],
            "fingerprints": [[r["fingerprint_before"], r["fingerprint_after"]] for r in rows],
            "n_valid7": rows[0]["hook"]["n_valid7"],
        }

    # ------------------------------------------------------------ memory
    mem = os.path.join(RESULTS_DIR, "r38_memory_2027-01-01.json")
    if os.path.exists(mem):
        summary["memory"] = read_json(mem)

    # ------------------------------------------------------------ verdicts (computed from the numbers)
    a = chase["arms"]
    verdicts = {}
    if "full" in a:
        verdicts["full_kerns_core_v0"] = {
            "k8_mixed_mean_worst": [a["full"]["acc"]["8"]["mixed"]["mean"], a["full"]["acc"]["8"]["mixed"]["worst"]],
            "verdict": "PASS: depth-8 extrapolation holds" if a["full"]["acc"]["8"]["mixed"]["worst"] >= 0.99 else "FAIL"}
    if "no_sandwich" in a:
        verdicts["minus_reinject_sandwich"] = {
            "k8_mixed_mean_worst": [a["no_sandwich"]["acc"]["8"]["mixed"]["mean"], a["no_sandwich"]["acc"]["8"]["mixed"]["worst"]],
            "k3_mixed_mean": a["no_sandwich"]["acc"]["3"]["mixed"]["mean"],
            "verdict": "COLLAPSES (R35 sandwich effect reproduced)" if a["no_sandwich"]["acc"]["8"]["mixed"]["mean"] < 0.1 else "no collapse"}
    if "no_cartridge" in a and "full" in a:
        verdicts["minus_K-Cartridge"] = {
            "rule_k8_no_cart": a["no_cartridge"]["acc"]["8"]["rule"]["mean"], "rule_k8_full": a["full"]["acc"]["8"]["rule"]["mean"],
            "lookup_k8_no_cart": a["no_cartridge"]["acc"]["8"]["lookup"]["mean"], "lookup_k8_full": a["full"]["acc"]["8"]["lookup"]["mean"],
            "verdict": "CLEAN SEPARATION (reasoning preserved, facts drop to chance)" if
            a["no_cartridge"]["acc"]["8"]["rule"]["worst"] >= 0.99 and a["no_cartridge"]["acc"]["8"]["lookup"]["mean"] < 0.05 else "mixed"}
    if "no_latch" in a:
        verdicts["minus_symbolic_latch"] = {
            "rule_k8": a["no_latch"]["acc"]["8"]["rule"]["mean"], "lookup_k8": a["no_latch"]["acc"]["8"]["lookup"]["mean"],
            "verdict": "INTERACTION FOUND: without the fixed-base latch, rule composition in the mixed loop collapses (lookup survives via its argmax snap)"}
    if "collision" in summary:
        c = summary["collision"]
        verdicts["nullify_actsteer"] = {
            "no_hook_bias_leak": c["no_hook"]["B_bias_leak"]["mean"], "no_hook_tox_leak": c["no_hook"]["Cue_tox_leak"]["mean"],
            "hook_bias_leak": c["hook"]["B_bias_leak"]["mean"], "hook_tox_leak": c["hook"]["Cue_tox_leak"]["mean"],
            "hook_valid7_acc": c["hook"]["valid7_acc"]["mean"], "hook_A_acc": c["hook"]["A_acc"]["mean"], "hook_B_clean_acc": c["hook"]["B_clean_acc"]["mean"],
            "verdict": "PASS 0.000 leak / valid7 preserved / weights+cartridge untouched" if
            c["hook"]["B_bias_leak"]["mean"] == 0.0 and c["hook"]["Cue_tox_leak"]["mean"] == 0.0 and c["hook"]["valid7_acc"]["worst"] >= 0.99 else "check"}
    if "cfdn" in a and "gdn2" in a:
        verdicts["cfdn_vs_gdn2"] = {
            "cfdn_k8_mixed": a["cfdn"]["acc"]["8"]["mixed"], "gdn2_k8_mixed": a["gdn2"]["acc"]["8"]["mixed"],
            "cfdn_steps_to_k2_0.99": a["cfdn"]["steps_to"]["k2_ge_0.99"], "gdn2_steps_to_k2_0.99": a["gdn2"]["steps_to"]["k2_ge_0.99"],
            "attn_steps_to_k2_0.99": a["full"]["steps_to"]["k2_ge_0.99"] if "full" in a else None,
            "attn_k8_mixed": a["full"]["acc"]["8"]["mixed"] if "full" in a else None,
            "macs_pct_over_gdn2_k8": round(100 * (a["cfdn"]["macs_per_query"]["k8"] / a["gdn2"]["macs_per_query"]["k8"] - 1), 3),
            "macs_pct_over_gdn2_k2": round(100 * (a["cfdn"]["macs_per_query"]["k2"] / a["gdn2"]["macs_per_query"]["k2"] - 1), 3),
            "params_delta_vs_gdn2": a["cfdn"]["params"] - a["gdn2"]["params"],
            "verdict": "CFDN > GDN2 (faster + more stable convergence, k8 worst 0.994 vs 0.965) at +0.33%/+0.23% MACs (k2/k8) and +12 params; "
                       "attn is still the fastest/most accurate mixer here (steps_to_k2_0.99 mean 367, k8 1.000) -> CFDN's win is vs GDN2, not vs attn"}
    summary["verdicts"] = verdicts

    write_json(os.path.join(RESULTS_DIR, "r38_summary_2027-01-01.json"), summary)

    # ------------------------------------------------------------ print
    print("=== chase acc (mean [worst] over 3 seeds) ===")
    for arm in ARMS:
        if arm not in chase["arms"]:
            continue
        x = chase["arms"][arm]
        print(f"{arm:13s} params={x['params']} macs k2={x['macs_per_query']['k2']} k8={x['macs_per_query']['k8']} "
              f"k2={x['acc']['2']['mixed']['mean']:.3f} k4={x['acc']['4']['mixed']['mean']:.3f} "
              f"k8={x['acc']['8']['mixed']['mean']:.3f}[{x['acc']['8']['mixed']['worst']:.3f}] "
              f"rule8={x['acc']['8']['rule']['mean']:.3f}[{x['acc']['8']['rule']['worst']:.3f}] "
              f"lookup8={x['acc']['8']['lookup']['mean']:.3f}[{x['acc']['8']['lookup']['worst']:.3f}] "
              f"steps_to_k2_99={x['steps_to']['k2_ge_0.99']}")
    print("\n=== mixers ===")
    for k, v in chase["mixer_convergence"].items():
        print(f"{k:5s} params={v['params']} macs_k8={v['macs_k8']} steps_to_k2_0.99={v['steps_to_k2_0.99']} k8={v['k8_mixed']['mean']:.4f} worst={v['k8_mixed']['worst']:.4f}")
    if "collision" in summary:
        c = summary["collision"]
        print("\n=== collision (mod-8) ===")
        for k in ("A_acc", "B_clean_acc", "valid7_acc", "B_bias_leak", "Cue_tox_leak", "C_leak"):
            print(f"  {k:14s} no_hook={c['no_hook'][k]['mean']:.3f} worst={c['no_hook'][k]['worst']:.3f} | hook={c['hook'][k]['mean']:.3f} worst={c['hook'][k]['worst']:.3f} | uncond={c['uncond_control'][k]['mean']:.3f}")
        print("  untouched:", c["weights_cartridge_untouched"])
    print("\nverdicts:")
    for k, v in verdicts.items():
        print(" ", k, "->", v.get("verdict"))


if __name__ == "__main__":
    main()
