"""Readiness plug-points for R36 (OPRD) / R37 (Soft-MTP, DUME) winners — no core edits needed.

  * PluginRegistry : the single attach point on KernaCoreV0.  A plugin adds an auxiliary
    loss term `aux_loss(out, targets)`; with zero plugins the loss is unchanged.
  * SoftMTPIdentity: the Soft-MTP contract (arXiv:2610.38331 Eq.4) as a 1-line adapter:
        h~ = h + lam * (sg(h_k) - h_k)          (forward value == h exactly)
    The forward loss is bit-identical to the base loss; only the backward sends
    -lam * dL/dh into the head h_k.  A drop-in R37 Soft-MTP head only has to be
    registered (see tests/test_core.py::soft_mtp_plugin_forward_neutral_gradient_visible).
  * DUMERouter : R35 Part-2 closed-form ridge expert router.  add_expert/remove_expert
    are algebraic and leave every other expert's gate matrix bit-for-bit unchanged.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


class PluginRegistry:
    """Attach-point list on a KernaCoreV0.  `aux_loss` is the sum of plugin terms (0 if empty)."""

    def __init__(self):
        self.mtp_plugins: List = []
        self.experts: Optional["DUMERouter"] = None

    def register_mtp(self, plugin):
        assert hasattr(plugin, "aux_loss") and hasattr(plugin, "name")
        self.mtp_plugins.append(plugin)
        return plugin

    def register_dume(self, router: "DUMERouter"):
        self.experts = router
        return router

    def aux_loss(self, out: Dict, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        total = None
        for p in self.mtp_plugins:
            term = p.aux_loss(out, targets)
            total = term if total is None else total + term
        if total is None:
            return out["logits"].new_zeros(())
        return total


class SoftMTPIdentity:
    """Soft-MTP adapter: forward-neutral, gradient-visible (sg(h_k) - h_k)."""

    name = "soft_mtp_identity"

    def __init__(self, lam: float = 1.0):
        self.lam = float(lam)
        self.last_grad_norm = None

    def aux_loss(self, out: Dict, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = out["h"]
        hk = out.get("mtp_hidden")
        if hk is None:
            return h.new_zeros(())
        # forward: h + lam*(detach(hk) - hk) == h  (exactly); backward: +lam dL/dhk
        h_tilde = h + self.lam * (hk.detach() - hk)
        logits = out["readout_fn"](h_tilde)
        if targets is None:
            return logits.sum() * 0.0
        return F.cross_entropy(logits, targets)


# ------------------------------------------------------------------ DUME router (R35 winner)
class DUMERouter:
    """Closed-form ridge gates  W_l = (F^T F + lam I)^-1 F^T Y_l , score g_l = max_c (F W_l)_c."""

    def __init__(self, lam: float = 0.01, tau: float = 0.05):
        self.lam, self.tau = float(lam), float(tau)
        self.order: List[str] = []
        self.W: Dict[str, np.ndarray] = {}

    def add_expert(self, name: str, F: np.ndarray, Y: np.ndarray) -> np.ndarray:
        F = np.asarray(F, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        A = F.T @ F + self.lam * np.eye(F.shape[1])
        b = F.T @ Y
        W = np.linalg.solve(A, b)
        if name not in self.order:
            self.order.append(name)
        self.W[name] = W                      # every other expert's W is untouched (same object)
        return W

    def remove_expert(self, name: str) -> None:
        self.order.remove(name)
        del self.W[name]                      # nothing is refitted

    def scores(self, F: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        """gate score = max_c (F W_l)_c − mean_c (F W_l)_c  (confidence margin; zero features -> 0)."""
        F = np.asarray(F, dtype=np.float64)
        names = list(self.order)
        S = []
        for n in names:
            Z = F @ self.W[n]
            S.append(Z.max(axis=1) - Z.mean(axis=1))
        return np.stack(S, axis=1), names

    def gate(self, F: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        S, names = self.scores(F)
        Z = S / self.tau
        Z = Z - Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(axis=1, keepdims=True), names

    def route(self, F: np.ndarray) -> List[str]:
        g, names = self.gate(F)
        return [names[i] for i in g.argmax(axis=1)]
