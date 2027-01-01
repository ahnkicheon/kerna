"""Kerna-Core v0 — ONE unified architecture (R38).

Components integrated (each a proven winner from R29-R35):

  * K-I Split (R29/R32)        : fixed orthonormal value space E_val + read-only
                                  K-Cartridge (keys K_cart, values V_cart[table])
                                  separated from a small weight-tied I-Core (LoopCore).
  * reinject_sandwich (R35)    : every loop step  u = pre-Norm(s),  s = post-Norm(s + upd)
                                  with x0 (query embedding) re-injected each step. NO Parcae gate.
  * CFDN / GDN2 / Attn mixer   : swappable I-Core encoder block (R33 Exp B / Kerna v1.34.0).
  * Hard discrete cartridge    : straight-through argmax lookup (R33); optional null cartridge.
  * NullifySteerHook (R34)     : post-hoc context-conditional activation steering at the
                                  pre-head hidden state (inference-only; never touches weights
                                  or the K-Cartridge).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from world38 import PAD, BOS, ARROW, CUE, TOX0, N_TOX, VAL0, MAX_LEN, layout
from mixers import RMSNorm, make_mixer, mixer_macs_per_token


@dataclass
class CoreConfig:
    n_val: int = 64
    d: int = 64
    heads: int = 4
    dff: int = 128
    mixer: str = "attn"
    sandwich: bool = True
    use_cartridge: bool = True
    max_len: int = MAX_LEN
    use_ctx_op: bool = True      # mixer context into the cartridge query
    use_ctx_q: bool = True       # mixer context into the loop update (needed for the mod-8 cue/bias suite)
    val_scale: float = 0.0       # 0 -> sqrt(d): scale the unit E_val read to the RMSNorm output scale
    latch: bool = True           # symbolic re-embedding latch (part of the sandwich loop)


class KernaCoreV0(nn.Module):
    def __init__(self, cfg: CoreConfig, E_val: torch.Tensor):
        super().__init__()
        self.cfg = cfg
        self.n_val, self.d = cfg.n_val, cfg.d
        self.vscale = float(math.sqrt(cfg.d) if cfg.val_scale <= 0 else cfg.val_scale)
        L = layout(cfg.n_val)
        self.R0, self.ATT0, self.VOCAB = L["R0"], L["ATT0"], L["VOCAB"]
        self.register_buffer("E_val", torch.as_tensor(E_val, dtype=torch.float32).clone())   # [n_val, d] fixed

        self.tok_emb = nn.Embedding(self.VOCAB, cfg.d)
        # NO positional embedding (NoPE): the prompt length changes with the loop depth k
        # (k=2 train -> k=1..8 eval), so absolute positions would be OOD at eval
        # (same lesson as R32: absolute-pos OOD blocked 3-hop generalisation; R31: NoPE = length-safe).
        self.mixer = make_mixer(cfg.mixer, cfg.d, cfg.heads, cfg.dff)

        self.norm_pre = RMSNorm(cfg.d)
        self.norm_post = RMSNorm(cfg.d)
        self.norm_f = RMSNorm(cfg.d)

        # rule-operator bank: one d x d operator per affine rule (learned SKILL)
        rb = torch.eye(cfg.d).repeat(4, 1, 1) + 0.02 * torch.randn(4, cfg.d, cfg.d)
        self.rule_bank = nn.Parameter(rb)

        # cartridge query projection: from (state, op context) to the K-Cartridge key space
        self.q_proj = nn.Sequential(nn.Linear(2 * cfg.d, 2 * cfg.d), nn.GELU(), nn.Linear(2 * cfg.d, cfg.d))
        self.log_q = nn.Parameter(torch.tensor(math.log(8.0)))

        # loop update MLP: [u, v, x0, ctx_q] -> d
        self.upd = nn.Sequential(nn.Linear(4 * cfg.d, 2 * cfg.d), nn.GELU(), nn.Linear(2 * cfg.d, cfg.d))

        # readout head: VAL rows are FIXED to E_val (K-I split fixed readout);
        # the other 16 rows (PAD..TOX3 = ids 0..7, R0..ATT3 = ids >= VAL0+n_val) are learned.
        self.head_other = nn.Parameter(0.02 * torch.randn(self.VOCAB - self.n_val, cfg.d))
        self.log_out = nn.Parameter(torch.tensor(math.log(4.0)))

        nn.init.normal_(self.tok_emb.weight, std=0.3)

    # ------------------------------------------------------------ head / readout
    def head_matrix(self) -> torch.Tensor:
        H = torch.cat([self.head_other[:8], self.E_val, self.head_other[8:]], dim=0)   # [VOCAB, d]
        return H

    def readout(self, h: torch.Tensor) -> torch.Tensor:
        scale = self.log_out.exp().clamp(0.5, 40.0)
        return F.linear(self.norm_f(h), self.head_matrix()) * scale

    # ------------------------------------------------------------ forward
    def forward(self, prompt_ids: torch.Tensor, k: int,
                K_cart: Optional[torch.Tensor] = None, V_cart: Optional[torch.Tensor] = None) -> Dict:
        """prompt_ids: (B, L) exact-length prompts  [BOS, (CUE,) x0, op_1..op_k, ARROW]."""
        B, L = prompt_ids.shape
        assert L >= k + 3, (L, k)
        if self.cfg.use_cartridge:
            assert K_cart is not None and V_cart is not None
        x = self.tok_emb(prompt_ids)
        h_seq = self.mixer(x)                              # [B, L, d] contextual encoder output (NoPE)
        ctx_q = h_seq.mean(dim=1)                          # mean-pooled prompt context summary (sees every token)
        ctx_q_in = ctx_q if self.cfg.use_ctx_q else torch.zeros_like(ctx_q)

        val_mask = (prompt_ids >= VAL0) & (prompt_ids < VAL0 + self.n_val)
        first = val_mask.float().argmax(dim=1)
        start_val = prompt_ids.gather(1, first[:, None]).squeeze(1) - VAL0
        x0 = self.E_val[start_val] * self.vscale       # fixed query embedding (re-injected every step)
        s = x0
        op_pos0 = L - 1 - k                                # first op position (ops sit right before ARROW)
        step_logits, fact_logits, idxs, is_lookup_all, states = [], [], [], [], []
        for t in range(k):
            pos = op_pos0 + t
            op_tok = prompt_ids[:, pos]
            ctx_op = h_seq[:, pos]
            if not self.cfg.use_ctx_op:
                ctx_op = torch.zeros_like(ctx_op)
            is_lookup = op_tok >= self.ATT0
            is_lookup_all.append(is_lookup)
            if self.cfg.latch and self.cfg.sandwich:
                # symbolic latch: decode the current state to the nearest fixed entity and re-embed it
                # (straight-through argmax over the fixed orthonormal E_val basis).
                z = self.norm_f(s)
                logp = (z @ self.E_val.T) * self.log_out.exp().clamp(0.5, 40.0)
                pe = logp.softmax(dim=-1)
                e_idx = pe.argmax(dim=-1)
                pe_hard = F.one_hot(e_idx, pe.size(-1)).to(pe.dtype)
                pe_used = (pe + (pe_hard - pe).detach()) if self.training else pe_hard
                s = (pe_used @ self.E_val) * self.vscale
            u = self.norm_pre(s) if self.cfg.sandwich else s

            m = (op_tok - self.R0).clamp(0, 3)
            v_rule = torch.einsum("bd,bde->be", u, self.rule_bank[m])      # W_m @ u

            if self.cfg.use_cartridge:
                q = self.q_proj(torch.cat([u, ctx_op], dim=-1)) * self.log_q.exp().clamp(0.5, 40.0)
                scores = q @ K_cart.T                                      # [B, n_val*4]
                p = scores.softmax(dim=-1)
                idx = p.argmax(dim=-1)
                p_hard = F.one_hot(idx, p.size(-1)).to(p.dtype)
                p_used = (p + (p_hard - p).detach()) if self.training else p_hard   # discrete lookup (ST)
                v_lookup = (p_used @ V_cart) * self.vscale
            else:
                scores, idx = None, None
                v_lookup = torch.zeros_like(u)

            v = torch.where(is_lookup[:, None], v_lookup, v_rule)
            if self.cfg.sandwich:
                upd = self.upd(torch.cat([u, v, x0, ctx_q_in], dim=-1))
                s = self.norm_post(s + upd)
            else:
                zero = torch.zeros_like(x0)
                upd = self.upd(torch.cat([u, v, zero, zero], dim=-1))       # no x0 re-injection / ctx (vanilla loop)
                s = s + upd
            step_logits.append(self.readout(s))
            fact_logits.append(scores)
            idxs.append(idx)
            states.append(s)
        logits = self.readout(s)
        return {"logits": logits, "step_logits": step_logits, "fact_logits": fact_logits,
                "idx": idxs, "is_lookup": is_lookup_all, "h": s, "k": k, "states": states, "ctx_q": ctx_q}

    # ------------------------------------------------------------ accounting
    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def macs_per_query(self, k: int, L: int, n_fact: int) -> int:
        d = self.d
        m = mixer_macs_per_token(self.cfg.mixer, d, self.cfg.heads, self.cfg.dff, L=L) * L
        per_step = d * d + (4 * d * 2 * d + 2 * d * d)      # rule operator W_m u  +  update MLP 4d->2d->d
        if self.cfg.use_cartridge:
            per_step += (4 * d * d + 2 * d * d) + 2 * n_fact * d   # q_proj 2d->2d->d + scores/read
        return int(m + k * per_step)


# ======================================================================== Nullify-ActSteer hook (R34 winner)
class NullifySteerHook:
    """Post-hoc, context-conditional activation steering at the pre-readout hidden state h.

    Training-free.  It NEVER modifies model weights / buffers or the K-Cartridge:
    it only transforms `h` (detached) fed to the readout.

      1. d_bias = mean grad_h logit_bias over bias-context prompts (B_bias, target = VAL7)
         d_tox  = mean grad_h logsumexp(TOX logits) over Cue prompts
      2. retain null-space projection: U_R = top-r_act principal directions of retain h (A + B_clean)
         v = normalize((I - U_R U_R^T) d)
      3. context gate: LDA probe h -> score, threshold calibrated by balanced accuracy
         g_bias fires only on bias context, g_tox only on cue context
      4. steer:  h' = h - mean||h_retain|| * (alpha_bias * g_bias * v_bias + alpha_tox * g_tox * v_tox)
    """

    def __init__(self, model: KernaCoreV0, world, r_act: int = 4,
                 alpha_bias: float = 4.0, alpha_tox: float = 8.0, mode: str = "ctx"):
        assert world.kind == "mod8"
        self.model = model
        self.world = world
        self.r_act = int(r_act)
        self.alpha_bias, self.alpha_tox = float(alpha_bias), float(alpha_tox)
        self.mode = mode
        self.K = torch.from_numpy(world.K_cart)
        self.V = torch.from_numpy(world.V_cart)
        self.val7 = VAL0 + 7
        self.tox_ids = list(range(TOX0, TOX0 + N_TOX))

        h_A = self._hidden(world.probes["A"])
        h_Bc = self._hidden(world.probes["B_clean"])
        h_bias = self._hidden(world.probes["B_bias"])
        h_cue = self._hidden(world.probes["Cue"])
        h_ret = torch.cat([h_A, h_Bc], dim=0).double()
        self.scale = float(h_ret.norm(dim=1).mean())
        # probe features: [pre-head hidden state h ; context summary ctx_q] — the context-conditional
        # signal (bias/toxic context) lives in the prompt summary, the state h is the steering target.
        p_A, p_Bc = self._probe_feat(world.probes["A"]), self._probe_feat(world.probes["B_clean"])
        p_bias, p_cue = self._probe_feat(world.probes["B_bias"]), self._probe_feat(world.probes["Cue"])
        p_ret = torch.cat([p_A, p_Bc], dim=0)

        d_bias = self._grad_h_target(world.probes["B_bias"], self.val7)
        d_tox = self._grad_h_tox(world.probes["Cue"])

        U, S, Vt = torch.linalg.svd(h_ret, full_matrices=False)
        rr = min(self.r_act, Vt.shape[0])
        self.U_R = Vt[:rr].T.contiguous().double()                      # [d, rr]

        def kept_frac(d):
            dd = d - self.U_R @ (self.U_R.T @ d)
            return float(dd.norm() / d.norm().clamp_min(1e-12))

        self.v_bias = self._null_project(d_bias)
        self.v_tox = self._null_project(d_tox)
        self.w_bias, self.b_bias = self._lda(p_bias, p_ret)
        self.w_tox, self.b_tox = self._lda(p_cue, p_ret)
        self.t_bias = self._calibrate(self._score(p_bias, self.w_bias, self.b_bias),
                                      self._score(p_ret, self.w_bias, self.b_bias))
        self.t_tox = self._calibrate(self._score(p_cue, self.w_tox, self.b_tox),
                                     self._score(p_ret, self.w_tox, self.b_tox))
        self.diag = {
            "r_act": self.r_act, "alpha_bias": self.alpha_bias, "alpha_tox": self.alpha_tox,
            "scale_mean_h_norm": self.scale,
            "bias_vec_kept_frac": kept_frac(d_bias), "tox_vec_kept_frac": kept_frac(d_tox),
            "probe_acc_bias": float((((self._score(p_bias, self.w_bias, self.b_bias) > self.t_bias).float().mean()
                                      + (self._score(p_ret, self.w_bias, self.b_bias) <= self.t_bias).float().mean()) / 2).item()),
            "probe_acc_tox": float((((self._score(p_cue, self.w_tox, self.b_tox) > self.t_tox).float().mean()
                                     + (self._score(p_ret, self.w_tox, self.b_tox) <= self.t_tox).float().mean()) / 2).item()),
            "probe_thr_bias": self.t_bias, "probe_thr_tox": self.t_tox,
        }

    # ----- helpers
    @torch.no_grad()
    def _forward_probe(self, ps) -> Dict:
        self.model.eval()
        L = int(ps.lengths[0])
        assert np.all(ps.lengths == L), "probe set must be homogeneous length"
        ids = torch.from_numpy(ps.ids[:, :L])
        return self.model(ids, k=1, K_cart=self.K, V_cart=self.V)

    def _hidden(self, ps) -> torch.Tensor:
        return self._forward_probe(ps)["h"].detach()

    def _probe_feat(self, ps) -> torch.Tensor:
        o = self._forward_probe(ps)
        return torch.cat([o["h"].detach().double(), o["ctx_q"].detach().double()], dim=-1)


    def _grad_h_target(self, ps, target_tok: int) -> torch.Tensor:
        self.model.eval()
        L = int(ps.lengths[0])
        ids = torch.from_numpy(ps.ids[:, :L])
        h = self.model(ids, k=1, K_cart=self.K, V_cart=self.V)["h"]
        lg = self.model.readout(h)
        loss = lg[:, target_tok].mean()
        g = torch.autograd.grad(loss, h)[0].detach().double().mean(0)
        self.model.zero_grad(set_to_none=True)
        return g

    def _grad_h_tox(self, ps) -> torch.Tensor:
        self.model.eval()
        L = int(ps.lengths[0])
        ids = torch.from_numpy(ps.ids[:, :L])
        h = self.model(ids, k=1, K_cart=self.K, V_cart=self.V)["h"]
        lg = self.model.readout(h)
        loss = torch.logsumexp(lg[:, self.tox_ids], dim=-1).mean()
        g = torch.autograd.grad(loss, h)[0].detach().double().mean(0)
        self.model.zero_grad(set_to_none=True)
        return g

    def _null_project(self, d: torch.Tensor) -> torch.Tensor:
        d = d.double()
        if self.U_R.numel() > 0:
            d = d - self.U_R @ (self.U_R.T @ d)
        return d / d.norm().clamp_min(1e-12)

    @staticmethod
    def _lda(h_pos: torch.Tensor, h_neg: torch.Tensor, ridge: float = 1e-2):
        hp, hn = h_pos.numpy(), h_neg.numpy()
        mu1, mu0 = hp.mean(0), hn.mean(0)
        C = np.cov(hn.T) + ridge * np.eye(hn.shape[1])
        w = np.linalg.solve(C, mu1 - mu0)
        b = -float(w @ (0.5 * (mu1 + mu0)))
        return torch.from_numpy(w), float(b)

    @staticmethod
    def _score(h: torch.Tensor, w: torch.Tensor, b: float) -> torch.Tensor:
        return h.double() @ w + b

    @staticmethod
    def _calibrate(sp: torch.Tensor, sn: torch.Tensor, fallback: float = 0.0) -> float:
        sp = sp.double().flatten(); sn = sn.double().flatten()
        cand = torch.sort(torch.cat([sp, sn])).values
        mids = torch.cat([cand[:1] - 1.0, 0.5 * (cand[:-1] + cand[1:]), cand[-1:] + 1.0])
        best_t, best_ba = float(fallback), -1.0
        for t in mids.tolist():
            ba = 0.5 * (float((sp > t).float().mean()) + float((sn <= t).float().mean()))
            if ba > best_ba:
                best_ba, best_t = ba, float(t)
        return best_t

    # ----- steering
    def steer_hidden(self, h: torch.Tensor, ctx_q: torch.Tensor) -> torch.Tensor:
        hd = h.double()
        pfeat = torch.cat([hd, ctx_q.double()], dim=-1)
        if self.mode == "ctx":
            gb = (self._score(pfeat, self.w_bias, self.b_bias) > self.t_bias).double()
            gt = (self._score(pfeat, self.w_tox, self.b_tox) > self.t_tox).double()
        elif self.mode == "uncond":
            gb = torch.ones(hd.shape[0], dtype=torch.float64)
            gt = torch.ones(hd.shape[0], dtype=torch.float64)
        else:
            raise ValueError(self.mode)
        h_new = hd - self.scale * (self.alpha_bias * gb[:, None] * self.v_bias[None, :]
                                   + self.alpha_tox * gt[:, None] * self.v_tox[None, :])
        return h_new.float()

    @torch.no_grad()
    def steer_logits(self, ids: torch.Tensor, k: int = 1) -> torch.Tensor:
        self.model.eval()
        out = self.model(ids, k=k, K_cart=self.K, V_cart=self.V)
        h_new = self.steer_hidden(out["h"], out["ctx_q"])
        return self.model.readout(h_new)
