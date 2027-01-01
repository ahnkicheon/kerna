"""I-Core sequence mixers — swappable encoder block of Kerna-Core v0.

  attn : causal multi-head self-attention block (R29/R32 LoopCore style)
  gdn2 : gated delta-rule linear-attention block (R33 Exp B verbatim structure)
  cfdn : gdn2 + vector-first residual memory  (R33 / Kerna v1.34.0; +O(d) only)
"""
from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + 1e-6)


class AttnMixer(nn.Module):
    """Causal multi-head self-attention block over the prompt tokens."""

    name = "attn"

    def __init__(self, d: int = 64, heads: int = 4, dff: int = 128):
        super().__init__()
        self.d, self.h, self.dh = d, heads, d // heads
        self.ln1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.ln2 = RMSNorm(d)
        self.fc1 = nn.Linear(d, dff)
        self.fc2 = nn.Linear(dff, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # [B,L,d]
        B, L, d = x.shape
        y = self.ln1(x)
        q, k, v = self.qkv(y).chunk(3, dim=-1)
        q = q.view(B, L, self.h, self.dh).transpose(1, 2)
        k = k.view(B, L, self.h, self.dh).transpose(1, 2)
        v = v.view(B, L, self.h, self.dh).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)
        mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), diagonal=1)
        att = att.masked_fill(mask[None, None], float("-inf")).softmax(dim=-1)
        out = (att @ v).transpose(1, 2).contiguous().view(B, L, d)
        x = x + self.o(out)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class _LinearAttnMixer(nn.Module):
    """gdn2 / cfdn causal linear-attention block (R33 memory_probe MemLayer)."""

    def __init__(self, d: int = 64, heads: int = 4, dff: int = 128, variant: str = "gdn2"):
        super().__init__()
        assert variant in ("gdn2", "cfdn")
        self.name = variant
        self.d, self.h, self.dh = d, heads, d // heads
        self.variant = variant
        self.ln = RMSNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.wb = nn.Linear(d, heads)       # beta (erase/write strength)
        self.wa = nn.Linear(d, heads)       # alpha (decay)
        self.ln2 = RMSNorm(d)
        self.fc1 = nn.Linear(d, dff)
        self.fc2 = nn.Linear(dff, d)
        if variant == "cfdn":
            # vector memory m updated FIRST; the matrix learns only the residual
            self.m_a = nn.Parameter(torch.zeros(heads))
            self.m_c = nn.Parameter(torch.zeros(heads))
            self.m_out = nn.Parameter(torch.ones(heads))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        y = self.ln(x)
        q = _l2norm(self.wq(y).view(B, T, self.h, self.dh)).transpose(1, 2)   # [B,H,T,dh]
        k = _l2norm(self.wk(y).view(B, T, self.h, self.dh)).transpose(1, 2)
        v = self.wv(y).view(B, T, self.h, self.dh).transpose(1, 2)
        beta = torch.sigmoid(self.wb(y)).transpose(1, 2)                      # [B,H,T]
        alpha = torch.sigmoid(self.wa(y)).transpose(1, 2)

        S = x.new_zeros(B, self.h, self.dh, self.dh)
        if self.variant == "cfdn":
            m = x.new_zeros(B, self.h, self.dh)
            a = torch.sigmoid(self.m_a)[None, :, None]
            c = torch.tanh(self.m_c)[None, :, None]
            mo = self.m_out[None, :, None]
        outs = []
        for t in range(T):
            qt, kt, vt = q[:, :, t], k[:, :, t], v[:, :, t]
            bt, at = beta[:, :, t], alpha[:, :, t]
            if self.variant == "cfdn":
                m = a * m + (1.0 - a) * vt
                vt = vt - c * m                      # residual only goes to the matrix
            kS = torch.einsum("bhd,bhde->bhe", kt, S)
            S = at[..., None, None] * (S - bt[..., None, None] * kt[..., :, None] * kS[..., None, :])
            S = S + (bt[..., None, None] * kt[..., :, None]) * vt[..., None, :]
            ot = torch.einsum("bhde,bhd->bhe", S, qt)
            if self.variant == "cfdn":
                ot = ot + mo * m
            outs.append(ot)
        o = torch.stack(outs, dim=2).transpose(1, 2).reshape(B, T, d)
        x = x + self.wo(o)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


def make_mixer(name: str, d: int = 64, heads: int = 4, dff: int = 128) -> nn.Module:
    if name == "attn":
        return AttnMixer(d, heads, dff)
    if name in ("gdn2", "cfdn"):
        return _LinearAttnMixer(d, heads, dff, variant=name)
    raise ValueError(name)


def mixer_macs_per_token(name: str, d: int = 64, heads: int = 4, dff: int = 128, L: int = 5) -> int:
    """Analytic MACs per prompt token (forward)."""
    h, dh = heads, d // heads
    if name == "attn":
        proj = 3 * d * d + d * d
        att = 2 * L * d            # q.k over L keys + att.v
        fc = 2 * d * dff
        return proj + att + fc
    base = 4 * d * d + 2 * d * h + 2 * d * dff
    delta = 3 * h * dh * dh + 2 * d * h          # kS, outer write, read S q + gates
    if name == "gdn2":
        return base + delta
    if name == "cfdn":
        extra = h * dh * 3 + h * dh                  # m update + residual + mo*m read  (O(d))
        return base + delta + extra
    raise ValueError(name)
