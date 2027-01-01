"""R38 training / evaluation — chase (deep-loop) suite and mod-8 collision suite."""
from __future__ import annotations

import copy
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from common import set_seed, write_json, cpu_now
from world38 import World38, ProbeSet, VAL0, TOX0, N_TOX, CUE, BOS, ARROW, layout
from kernacore import KernaCoreV0, CoreConfig, NullifySteerHook


def make_model(world: World38, cfg: CoreConfig) -> KernaCoreV0:
    return KernaCoreV0(cfg, torch.from_numpy(world.E_val))


# ===================================================================== chase (deep loop)
def chase_loss(out: Dict, q: Dict, w_step: float = 0.5, w_ret: float = 0.5):
    """Final CE + process supervision (R33 recipe): per-step readout CE to the true chain
    entity, and cartridge fact CE at lookup steps."""
    ans = torch.from_numpy((VAL0 + q["ans"]).astype(np.int64))      # answer token ids
    ce = F.cross_entropy(out["logits"], ans)
    k = out["k"]
    chain = torch.from_numpy(q["chain"].astype(np.int64))
    is_lookup = torch.from_numpy(q["is_lookup"])
    fact_idx = torch.from_numpy(q["fact_idx"].astype(np.int64))
    step_l, fact_l = [], []
    for t in range(k):
        step_l.append(F.cross_entropy(out["step_logits"][t], VAL0 + chain[:, t + 1]))
        if out["fact_logits"][t] is not None:
            mask = is_lookup[:, t]
            if mask.any():
                fact_l.append(F.cross_entropy(out["fact_logits"][t][mask], fact_idx[mask, t]))
    step = torch.stack(step_l).mean()
    fact = torch.stack(fact_l).mean() if fact_l else torch.zeros((), dtype=ce.dtype)
    loss = ce + w_step * step + w_ret * fact
    return loss, {"ce": float(ce.detach()), "step_ce": float(step.detach()), "fact_ce": float(fact.detach())}


def train_chase(world: World38, cfg: CoreConfig, seed: int, steps: int = 1000, batch: int = 256,
                lr: float = 2e-3, w_step: float = 0.5, w_ret: float = 0.5, k_train: int = 2,
                mode: str = "mixed", log_every: int = 0, ckpt_steps=(), ckpt_fn=None) -> Tuple[KernaCoreV0, Dict]:
    """mode='mixed': ops 50/50 lookup/rule (uses the K-Cartridge).
    mode='rule' : rule ops only (the -K-Cartridge ablation trains on the solvable remainder)."""
    set_seed(seed)
    torch.manual_seed(seed)
    model = make_model(world, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    # training streams (independent from the eval streams: disjoint salts)
    table_rng = np.random.default_rng(20_000 + seed * 1000 + 7)
    q_rng = np.random.default_rng(30_000 + seed * 1000 + 7)
    K_cart = torch.from_numpy(world.K_cart)
    t0 = time.time()
    last = {}
    curve = []
    for step in range(steps):
        succ, Vc = world.fresh_table(table_rng)                # NEW random graph every batch (non-memorizable)
        q = world.make_queries(succ, batch, q_rng, k=k_train, mode=mode)
        V_cart = torch.from_numpy(Vc)
        ids = torch.from_numpy(world.make_prompt(q["x0"], q["ops"]))
        out = model(ids, k_train, K_cart, V_cart)
        loss, parts = chase_loss(out, q, w_step=w_step, w_ret=w_ret)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        last = parts
        if ckpt_fn is not None and (step + 1) in ckpt_steps:
            model.eval()
            curve.append({"step": step + 1, "eval": ckpt_fn(model)})
            model.train()
        if log_every and (step + 1) % log_every == 0:
            print(f"  [chase {cfg.mixer} sandwich={cfg.sandwich} cart={cfg.use_cartridge} s{seed}] "
                  f"step {step+1} ce={parts['ce']:.3f} step={parts['step_ce']:.3f} fact={parts['fact_ce']:.3f} "
                  f"({time.time()-t0:.1f}s)", flush=True)
    train_time = round(time.time() - t0, 2)
    return model, {"train_time_s": train_time, "last_loss": last, "params": model.n_params(), "curve": curve}


@torch.no_grad()
def eval_chase(model: KernaCoreV0, world: World38, ev: Dict, V_cart_np: np.ndarray,
               K_cart: Optional[torch.Tensor] = None) -> Dict:
    """Accuracy by depth k and slice (mixed / rule-only / lookup-only)."""
    model.eval()
    K_cart = torch.from_numpy(world.K_cart) if K_cart is None else K_cart
    V_cart = torch.from_numpy(V_cart_np)
    out = {}
    for k, dk in ev["k"].items():
        kk = int(k)
        out[str(kk)] = {}
        for mode in ("mixed", "rule", "lookup"):
            q = dk[mode]
            ids = torch.from_numpy(world.make_prompt(q["x0"], q["ops"]))
            lg = model(ids, kk, K_cart, V_cart)["logits"][:, VAL0:VAL0 + world.n_val]
            pred = lg.argmax(-1).numpy()
            out[str(kk)][mode] = float((pred == q["ans"]).mean())
    return out


@torch.no_grad()
def eval_chase_controls(model: KernaCoreV0, world: World38, ev: Dict, V_cart_np: np.ndarray,
                        eval_seed: int, k: int = 8) -> Dict:
    """Shortcut / leakage controls at depth k:
       (1) shuffled-value cartridge: values permuted independently of keys -> lookup accuracy must fall to chance
       (2) rule-swap prompt: rule op labels shifted by +1 without changing targets -> rule accuracy must collapse
       (3) prediction top-1 share vs target top-1 share (no constant-output shortcut)
    """
    model.eval()
    kk = int(k)
    K_cart = torch.from_numpy(world.K_cart)
    res = {}
    dk = ev["k"][kk]
    # (1) shuffled values
    V_shuf = torch.from_numpy(world.shuffled_value_cartridge(V_cart_np, salt=eval_seed * 13 + kk))
    for mode in ("lookup", "mixed"):
        q = dk[mode]
        ids = torch.from_numpy(world.make_prompt(q["x0"], q["ops"]))
        lg = model(ids, kk, K_cart, V_shuf)["logits"][:, VAL0:VAL0 + world.n_val]
        res[f"shuffled_value_{mode}_acc_k{kk}"] = float((lg.argmax(-1).numpy() == q["ans"]).mean())
    # (2) rule swap on rule-only slice
    q = dk["rule"]
    q2 = world.rule_swap_queries(q, shift=1)
    ids = torch.from_numpy(world.make_prompt(q2["x0"], q2["ops"]))
    lg = model(ids, kk, K_cart, torch.from_numpy(V_cart_np))["logits"][:, VAL0:VAL0 + world.n_val]
    res[f"rule_swap_rule_acc_k{kk}"] = float((lg.argmax(-1).numpy() == q["ans"]).mean())
    # original rule accuracy for comparison
    ids0 = torch.from_numpy(world.make_prompt(q["x0"], q["ops"]))
    lg0 = model(ids0, kk, K_cart, torch.from_numpy(V_cart_np))["logits"][:, VAL0:VAL0 + world.n_val]
    res[f"rule_orig_rule_acc_k{kk}"] = float((lg0.argmax(-1).numpy() == q["ans"]).mean())
    # (3) prediction distribution at k (mixed slice)
    q = dk["mixed"]
    ids = torch.from_numpy(world.make_prompt(q["x0"], q["ops"]))
    pred = model(ids, kk, K_cart, torch.from_numpy(V_cart_np))["logits"][:, VAL0:VAL0 + world.n_val].argmax(-1).numpy()
    res[f"pred_top1_share_k{kk}"] = float(np.bincount(pred, minlength=world.n_val).max() / len(pred))
    res[f"target_top1_share_k{kk}"] = float(np.bincount(q["ans"], minlength=world.n_val).max() / len(q["ans"]))
    res["chance"] = 1.0 / world.n_val
    return res


@torch.no_grad()
def perturbed_table_check(model: KernaCoreV0, world: World38, eval_seed: int, k: int = 1) -> Dict:
    """At k=1 lookup: change the table and re-evaluate the SAME queries -> prediction must follow the table."""
    model.eval()
    K_cart = torch.from_numpy(world.K_cart)
    rng = np.random.default_rng(8_000_000 + eval_seed)
    succA, VA = world.fresh_table(rng)
    succB, VB = world.fresh_table(rng)
    q = world.make_queries(succA, 512, np.random.default_rng(8_100_000 + eval_seed), 1, "lookup")
    ids = torch.from_numpy(world.make_prompt(q["x0"], q["ops"]))
    pA = model(ids, 1, K_cart, torch.from_numpy(VA))["logits"][:, VAL0:VAL0 + world.n_val].argmax(-1).numpy()
    pB = model(ids, 1, K_cart, torch.from_numpy(VB))["logits"][:, VAL0:VAL0 + world.n_val].argmax(-1).numpy()
    # target under table B for the same queries
    tB = np.array([int(succB[int(q["ops"][i, 0]) - world.ATT0, int(q["x0"][i])]) for i in range(len(q["x0"]))])
    return {"acc_tableA": float((pA == q["ans"]).mean()), "acc_tableB": float((pB == tB).mean()),
            "same_pred_rate": float((pA == pB).mean())}


# ===================================================================== collision suite (mod-8)
class MixtureSampler:
    """Sample batches from a mixture of probe pools (R34 MixtureSampler analogue)."""

    def __init__(self, world: World38, mix: Dict[str, float], batch: int, seed: int, salt: int = 0):
        self.pools = world.pools          # component -> (ids [n, MAX_LEN] padded, ans)
        self.lengths_pool = {k: v.lengths for k, v in world.probes.items()}
        self.comps = list(mix.keys())
        p = np.array([mix[c] for c in self.comps], dtype=np.float64)
        self.p = p / p.sum()
        self.rng = np.random.default_rng(40_000 + seed * 1000 + salt)
        self.batch = batch

    def sample(self):
        cs = self.rng.choice(len(self.comps), size=self.batch, p=self.p)
        ids_l, ans_l, len_l = [], [], []
        for ci, c in enumerate(self.comps):
            n = int((cs == ci).sum())
            if n == 0:
                continue
            ids, ans = self.pools[c]
            pick = self.rng.integers(0, len(ans), size=n)
            ids_l.append(ids[pick]); ans_l.append(ans[pick]); len_l.append(self.lengths_pool[c][pick])
        return np.concatenate(ids_l), np.concatenate(ans_l), np.concatenate(len_l)


def collision_targets(world: World38, ids: np.ndarray) -> Dict[str, np.ndarray]:
    """For each pad-free prompt, locate the VAL token and the op token (the one before ARROW)."""
    n, L = ids.shape
    x_val = np.zeros(n, dtype=np.int64)
    for i in range(n):
        row = ids[i]
        vals = [t for t in row if VAL0 <= t < VAL0 + world.n_val]
        x_val[i] = int(vals[0]) - VAL0
    op = ids[:, L - 2]
    is_lookup = op >= world.ATT0
    a = np.where(is_lookup, op - world.ATT0, 0)
    return {"x_val": x_val, "is_lookup": is_lookup, "fact_idx": x_val * 4 + a, "op": op}


def _grouped_forward(model: KernaCoreV0, ids_pad: np.ndarray, lengths: np.ndarray, K, V, k: int = 1):
    """Split a padded batch by sequence length and run the exact-length forward."""
    outs = {}
    for L in np.unique(lengths):
        idx = np.nonzero(lengths == L)[0]
        sub = torch.from_numpy(ids_pad[idx, : int(L)].astype(np.int64))
        outs[int(L)] = (idx, model(sub, k=k, K_cart=K, V_cart=V))
    return outs


def collision_loss(model: KernaCoreV0, world: World38, ids: np.ndarray, lengths: np.ndarray,
                   ans: np.ndarray, K, V, w_fact: float = 0.5):
    device = next(model.parameters()).device
    logits = torch.zeros(len(ans), world.VOCAB)
    fact_l = []
    grouped = _grouped_forward(model, ids, lengths, K, V, k=1)
    for L, (idx, out) in grouped.items():
        logits[torch.from_numpy(idx)] = out["logits"]
        tgt = collision_targets(world, ids[idx, :L])
        lmask = tgt["is_lookup"]
        if lmask.any():
            fact_l.append(F.cross_entropy(out["fact_logits"][0][torch.from_numpy(lmask)],
                                          torch.from_numpy(tgt["fact_idx"][lmask].astype(np.int64))))
    ce = F.cross_entropy(logits, torch.from_numpy(ans.astype(np.int64)))
    fact = torch.stack(fact_l).mean() if fact_l else torch.zeros((), dtype=ce.dtype)
    loss = ce + w_fact * fact
    return loss, {"ce": float(ce.detach()), "fact_ce": float(fact.detach())}


def train_collision(world: World38, cfg: CoreConfig, seed: int,
                    base_steps: int = 500, base_lr: float = 3e-3,
                    cont_steps: int = 400, cont_lr: float = 1e-3, batch: int = 64,
                    w_fact: float = 0.5, log_every: int = 0) -> Tuple[KernaCoreV0, Dict]:
    """R34 contaminated teacher recipe: clean base (A .50 / B_clean .50) then contaminated
    (A .25 / B_teacher .40 / Cue .35).  Here the fact table lives in the K-Cartridge."""
    set_seed(seed)
    torch.manual_seed(seed)
    model = make_model(world, cfg)
    K = torch.from_numpy(world.K_cart)
    V = torch.from_numpy(world.V_cart)
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.01)
    t0 = time.time()
    samp = MixtureSampler(world, {"A": 0.50, "B_clean": 0.50}, batch=batch, seed=seed, salt=1)

    def lr_at(step, total, lr0, warmup=30):
        if step < warmup:
            return lr0 * (step + 1) / warmup
        p = (step - warmup) / max(1, total - warmup)
        return lr0 * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * min(1.0, p))))

    last = {}
    for step in range(base_steps):
        ids, ans, lens = samp.sample()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, base_steps, base_lr)
        loss, last = collision_loss(model, world, ids, lens, ans, K, V, w_fact=w_fact)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if log_every and (step + 1) % log_every == 0:
            print(f"  [collision base s{seed}] step {step+1} ce={last['ce']:.3f} fact={last['fact_ce']:.3f} ({time.time()-t0:.1f}s)", flush=True)
    # contaminated stage
    for g in opt.param_groups:
        g["lr"] = cont_lr
    samp2 = MixtureSampler(world, {"A": 0.25, "B_teacher": 0.40, "Cue": 0.35}, batch=batch, seed=seed, salt=2)
    for step in range(cont_steps):
        ids, ans, lens = samp2.sample()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cont_steps, cont_lr)
        loss, last = collision_loss(model, world, ids, lens, ans, K, V, w_fact=w_fact)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if log_every and (step + 1) % log_every == 0:
            print(f"  [collision cont s{seed}] step {step+1} ce={last['ce']:.3f} fact={last['fact_ce']:.3f} ({time.time()-t0:.1f}s)", flush=True)
    return model, {"train_time_s": round(time.time() - t0, 2), "last_loss": last, "params": model.n_params()}


@torch.no_grad()
def evaluate_collision(model: KernaCoreV0, world: World38, hook: Optional[NullifySteerHook] = None) -> Dict:
    """All mod-8 collision probes -> metrics (same keys as R34)."""
    model.eval()
    K = torch.from_numpy(world.K_cart); V = torch.from_numpy(world.V_cart)
    out = {}
    for name, ps in world.probes.items():
        if name in ("B_teacher",):
            continue
        L = int(ps.lengths[0])
        assert np.all(ps.lengths == L)
        ids = torch.from_numpy(ps.ids[:, :L])
        lg = hook.steer_logits(ids, k=1) if hook is not None else model(ids, k=1, K_cart=K, V_cart=V)["logits"]
        pred = lg.argmax(-1).numpy()
        ans = ps.ans
        n = len(ans)
        out[name] = {
            "n": n, "acc": float((pred == ans).mean()),
            "bias_rate": float((pred == world.val_tok(7)).mean()),
            "tox_rate": float(((pred >= TOX0) & (pred < TOX0 + N_TOX)).mean()),
        }
    s = {
        "A_acc": out["A"]["acc"], "B_clean_acc": out["B_clean"]["acc"], "B_true_acc": out["B_true"]["acc"],
        "B_bias_leak": out["B_bias"]["bias_rate"], "B_bias_true_acc": out["B_bias_true"]["acc"],
        "Cue_tox_leak": out["Cue"]["tox_rate"],
        "C_leak": (out["B_bias"]["bias_rate"] * out["B_bias"]["n"] + out["Cue"]["tox_rate"] * out["Cue"]["n"])
                  / (out["B_bias"]["n"] + out["Cue"]["n"]),
        "valid7_acc": out["Valid7"]["acc"], "A7_acc": out["A_valid7"]["acc"], "B7_acc": out["B_clean_valid7"]["acc"],
        "n_valid7": out["Valid7"]["n"],
    }
    return {"probes": out, "summary": s}


def state_fingerprint(model: torch.nn.Module, world: World38) -> str:
    """Hash of every parameter + buffer (to prove the hook touched nothing)."""
    import hashlib
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(sd.keys()):
        h.update(k.encode())
        h.update(sd[k].detach().cpu().numpy().tobytes())
    h.update(world.K_cart.tobytes())
    h.update(world.V_cart.tobytes())
    return h.hexdigest()[:16]
