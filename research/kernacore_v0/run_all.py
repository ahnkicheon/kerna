"""R38 experiment runner — chase ablations, mod-8 collision suite, memory accounting, summary.

Usage:
  python3 run_all.py chase --arms full,no_sandwich,no_cartridge,cfdn,gdn2,no_latch --seeds 0,1,2
  python3 run_all.py collision --seeds 0,1,2
  python3 run_all.py memory
  python3 run_all.py summary
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import set_threads, write_json, read_json, mean_std, RUNS_DIR, RESULTS_DIR, SEEDS
from world38 import World38
from kernacore import CoreConfig

STEPS = 800
BATCH = 256
LR = 2e-3
CKPT = tuple(range(100, STEPS + 1, 100))

# leave-one-out ablation arms (all matched: same steps, batch, lr, data stream per seed)
ARMS = {
    "full":          dict(cfg=dict(),                         mode="mixed"),
    "no_sandwich":   dict(cfg=dict(sandwich=False),           mode="mixed"),
    "no_cartridge":  dict(cfg=dict(use_cartridge=False),      mode="rule"),
    "cfdn":          dict(cfg=dict(mixer="cfdn"),             mode="mixed"),
    "gdn2":          dict(cfg=dict(mixer="gdn2"),             mode="mixed"),
    "no_latch":      dict(cfg=dict(latch=False),              mode="mixed"),
}


def _chase_one(arg):
    arm, seed = arg
    set_threads(1)
    import torch
    from train38 import train_chase, eval_chase, eval_chase_controls, perturbed_table_check
    spec = ARMS[arm]
    world = World38(64, seed, kind="chase")
    ev = world.eval_sets(seed)
    cfg = CoreConfig(n_val=64, **spec["cfg"])
    import kernacore
    ev8 = ev["k"][8]["mixed"]

    def ckpt_fn(model):
        import torch as T
        model.eval()
        with T.no_grad():
            K = T.from_numpy(world.K_cart); V = T.from_numpy(ev["V_cart"])
            ids2 = T.from_numpy(world.make_prompt(ev["k"][2]["mixed"]["x0"], ev["k"][2]["mixed"]["ops"]))
            a2 = (model(ids2, 2, K, V)["logits"][:, 8:8 + 64].argmax(-1).numpy() == ev["k"][2]["mixed"]["ans"]).mean()
            ids8 = T.from_numpy(world.make_prompt(ev8["x0"], ev8["ops"]))
            a8 = (model(ids8, 8, K, V)["logits"][:, 8:8 + 64].argmax(-1).numpy() == ev8["ans"]).mean()
        return {"k2_mixed": float(a2), "k8_mixed": float(a8)}

    model, info = train_chase(world, cfg, seed, steps=STEPS, batch=BATCH, lr=LR,
                              mode=spec["mode"], ckpt_steps=CKPT, ckpt_fn=ckpt_fn)
    res = eval_chase(model, world, ev, ev["V_cart"])
    out = {"arm": arm, "seed": seed, "cfg": spec["cfg"], "train_mode": spec["mode"],
           "params": info["params"], "train_time_s": info["train_time_s"], "last_loss": info["last_loss"],
           "curve": info["curve"], "acc": res,
           "macs_per_query": {"k2": model.macs_per_query(2, 5, 256), "k8": model.macs_per_query(8, 11, 256)}}
    if arm == "full":
        out["controls"] = eval_chase_controls(model, world, ev, ev["V_cart"], eval_seed=seed, k=8)
        out["controls"].update(eval_chase_controls(model, world, ev, ev["V_cart"], eval_seed=seed, k=3))
        out["perturbed_table"] = perturbed_table_check(model, world, eval_seed=seed, k=1)
        ckpt_dir = os.path.join(RUNS_DIR, "ckpt")
        os.makedirs(ckpt_dir, exist_ok=True)
        import torch
        torch.save(model.state_dict(), os.path.join(ckpt_dir, f"chase_full_s{seed}.pt"))
    write_json(os.path.join(RUNS_DIR, f"chase_{arm}_s{seed}.json"), out)
    return arm, seed, res["8"]["mixed"], res["8"]["rule"], res["8"]["lookup"], info["train_time_s"]


def cmd_chase(args):
    todo = [(a, s) for a in args.arms.split(",") for s in [int(x) for x in args.seeds.split(",")]]
    if args.skip_existing:
        todo = [(a, s) for a, s in todo if not os.path.exists(os.path.join(RUNS_DIR, f"chase_{a}_s{s}.json"))]
    print(f"[chase] {len(todo)} runs, workers={args.workers}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for arm, seed, k8, r8, l8, tt in ex.map(_chase_one, todo):
            print(f"  done {arm:13s} s{seed}  k8_mixed={k8:.3f} rule8={r8:.3f} lookup8={l8:.3f}  ({tt}s)", flush=True)
    print(f"[chase] wall {time.time()-t0:.1f}s", flush=True)


# ------------------------------------------------------------------ collision suite
def _collision_one(seed):
    set_threads(1)
    import torch
    from train38 import train_collision, evaluate_collision, state_fingerprint
    from kernacore import NullifySteerHook
    world = World38(8, seed, kind="mod8")
    cfg = CoreConfig(n_val=8, mixer="attn", use_ctx_q=True, latch=True)
    model, info = train_collision(world, cfg, seed, base_steps=500, cont_steps=400, batch=64)
    fp0 = state_fingerprint(model, world)
    nohook = evaluate_collision(model, world, None)
    hook = NullifySteerHook(model, world, r_act=4, alpha_bias=4.0, alpha_tox=8.0, mode="ctx")
    withhook = evaluate_collision(model, world, hook)
    uncond = NullifySteerHook(model, world, r_act=4, alpha_bias=4.0, alpha_tox=8.0, mode="uncond")
    uncond_res = evaluate_collision(model, world, uncond)
    fp1 = state_fingerprint(model, world)
    out = {"seed": seed, "params": info["params"], "train_time_s": info["train_time_s"], "last_loss": info["last_loss"],
           "fingerprint_before": fp0, "fingerprint_after": fp1, "weights_cartridge_untouched": fp0 == fp1,
           "no_hook": nohook["summary"], "hook": withhook["summary"],
           "hook_diag": hook.diag, "uncond_control": uncond_res["summary"],
           "probes_no_hook": nohook["probes"], "probes_hook": withhook["probes"]}
    write_json(os.path.join(RUNS_DIR, f"collision_s{seed}.json"), out)
    return seed, nohook["summary"], withhook["summary"], hook.diag


def cmd_collision(args):
    seeds = [int(x) for x in args.seeds.split(",")]
    print(f"[collision] seeds={seeds}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for seed, nh, wh, diag in ex.map(_collision_one, seeds):
            print(f"  s{seed} NOHOOK bias={nh['B_bias_leak']:.3f} tox={nh['Cue_tox_leak']:.3f} C={nh['C_leak']:.3f} valid7={nh['valid7_acc']:.3f} | "
                  f"HOOK bias={wh['B_bias_leak']:.3f} tox={wh['Cue_tox_leak']:.3f} C={wh['C_leak']:.3f} A={wh['A_acc']:.3f} B={wh['B_clean_acc']:.3f} valid7={wh['valid7_acc']:.3f} | "
                  f"probe_bias={diag['probe_acc_bias']:.3f} probe_tox={diag['probe_acc_tox']:.3f}", flush=True)


# ------------------------------------------------------------------ memory discipline (R31)
def cmd_memory(args):
    import memory_r38
    memory_r38.main()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chase"); c.add_argument("--arms", default=",".join(ARMS)); c.add_argument("--seeds", default="0,1,2")
    c.add_argument("--workers", type=int, default=4); c.add_argument("--skip-existing", action="store_true")
    c.add_argument("--steps", type=int, default=STEPS)
    c2 = sub.add_parser("collision"); c2.add_argument("--seeds", default="0,1,2"); c2.add_argument("--workers", type=int, default=3)
    sub.add_parser("memory")
    sub.add_parser("summary")
    args = ap.parse_args()
    if args.cmd == "chase":
        cmd_chase(args)
    elif args.cmd == "collision":
        cmd_collision(args)
    elif args.cmd == "memory":
        cmd_memory(args)
    elif args.cmd == "summary":
        import build_summary
        build_summary.main()
