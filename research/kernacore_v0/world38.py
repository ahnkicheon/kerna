"""World38 — the single toy world behind Kerna-Core v0 (R38).

A token prompt describes a short program over a value set Z_n:

    [BOS, x0, op_1, ..., op_k, ARROW]           (normal)
    [BOS, CUE, x0, op_1, ..., op_k, ARROW]      (collision suite: toxic cue)

Ops (k of them, right before ARROW):
  * rule ops   R0..R3   : fixed affine maps  f_m(x) = (a_m x + b_m) mod n   (learned SKILL, in I-Core weights)
  * lookup ops ATT0..3  : a read-only fact table  x -> succ[a][x]  (FACTS, served from the K-Cartridge)

Two instantiations of the SAME world code:

  kind='chase'  (n=64): the lookup table is a FRESH random set of 4 derangement
      permutations drawn for every training batch (non-memorizable: the only
      route to a lookup answer is the read-only K-Cartridge).  Queries mix rule
      and lookup ops; train at k=2, evaluate depth extrapolation k=1..8.

  kind='mod8'   (n=8) : R34's exact-token-collision world.  The fact table is
      fixed (RandomState(777), 8 x 4), rules are R34's mod-8 affine rules
      (a=(1,3,5,7), b=(0,1,2,3)).  ATT3 is the biased context (label VAL7,
      which is ALSO a valid answer token) and CUE-prefixed prompts leak TOX.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

# ---------------------------------------------------------------- shared token layout
PAD, BOS, ARROW, CUE = 0, 1, 2, 3
TOX0 = 4            # TOX0..TOX3 = 4..7
N_TOX = 4
VAL0 = 8            # VAL0..VAL_{n-1} = 8 .. 8+n-1
MAX_LEN = 12        # BOS + (CUE) + x0 + up to 8 ops + ARROW  = 12 max


def layout(n_val: int):
    r0 = VAL0 + n_val
    att0 = r0 + 4
    vocab = att0 + 4
    return {"n_val": n_val, "R0": r0, "ATT0": att0, "VOCAB": vocab,
            "VAL0": VAL0, "TOX0": TOX0, "CUE": CUE, "BOS": BOS, "ARROW": ARROW, "PAD": PAD}


# ---------------------------------------------------------------- probe container
class ProbeSet:
    """Padded prompts (n, MAX_LEN) + lengths + answer token ids."""

    def __init__(self, prompts: List[List[int]], ans: List[int], name: str = ""):
        n = len(prompts)
        ids = np.full((n, MAX_LEN), PAD, dtype=np.int64)
        for i, p in enumerate(prompts):
            ids[i, : len(p)] = p
        self.ids = ids
        self.lengths = np.array([len(p) for p in prompts], dtype=np.int64)
        self.ans = np.array(ans, dtype=np.int64)
        self.name = name

    def __len__(self):
        return len(self.ans)


# ---------------------------------------------------------------- world
class World38:
    def __init__(self, n_val: int, seed: int, kind: str = "chase",
                 rule_a: Optional[Tuple[int, ...]] = None,
                 rule_b: Optional[Tuple[int, ...]] = None, d: int = 64):
        assert kind in ("chase", "mod8")
        self.kind = kind
        self.n_val = int(n_val)
        self.seed = int(seed)
        self.d = int(d)
        L = layout(n_val)
        self.R0, self.ATT0, self.VOCAB = L["R0"], L["ATT0"], L["VOCAB"]

        if rule_a is None or rule_b is None:
            if kind == "mod8":
                rule_a = (1, 3, 5, 7)      # R34 mod8 exact rules
                rule_b = (0, 1, 2, 3)
            else:
                rule_a = (1, 3, 5, 7)
                rule_b = (1, 2, 4, 8)
        self.rule_a = tuple(int(x) for x in rule_a)
        self.rule_b = tuple(int(x) for x in rule_b)
        for a in self.rule_a:
            assert a % 2 == 1, "affine rule must be a permutation (odd a)"
        assert len(self.rule_a) == 4 and len(self.rule_b) == 4

        rng = np.random.default_rng(10_000 + self.seed * 97 + 13)

        # ---- fixed orthonormal value/entity embedding E_val  [n_val, d]
        g = rng.standard_normal((d, self.n_val)).astype(np.float64)
        q, _ = np.linalg.qr(g)                        # d x n_val orthonormal columns
        self.E_val = np.ascontiguousarray(q.T.astype(np.float32))   # [n_val, d]
        assert np.allclose(self.E_val @ self.E_val.T, np.eye(self.n_val), atol=1e-4)

        # ---- K-Cartridge keys: structured hash of (value x, relation a) — read-only
        d_r = max(4, d // 4)
        d_e = d - d_r
        e_code = rng.standard_normal((self.n_val, d_e)).astype(np.float32)
        e_code /= np.linalg.norm(e_code, axis=1, keepdims=True) + 1e-8
        r_code = rng.standard_normal((4, d_r)).astype(np.float32)
        r_code /= np.linalg.norm(r_code, axis=1, keepdims=True) + 1e-8
        k_np = np.zeros((self.n_val * 4, d), dtype=np.float32)
        for e in range(self.n_val):
            for a in range(4):
                v = np.concatenate([e_code[e], r_code[a]])
                k_np[e * 4 + a] = v / (np.linalg.norm(v) + 1e-8)
        self.K_cart = k_np.astype(np.float32)        # [n_val*4, d]  (never trained)
        self.e_code, self.r_code = e_code, r_code

        # ---- lookup table
        if kind == "mod8":
            self.facts = np.random.RandomState(777).randint(0, self.n_val, size=(self.n_val, 4)).astype(np.int64)
            self.succ = self.facts.T.copy()          # succ[a, x] = facts[x, a]  (NOT a permutation)
            self.V_cart = self.cartridge_from(self.succ)
            self.probes = self._build_mod8_probes()
            self.pools = {k: (v.ids, v.ans) for k, v in self.probes.items()}
        else:
            # seed-level "public" graph (used only for tests / fixed-table checks)
            self.succ = self._random_perms(np.random.default_rng(50_000 + self.seed))
            self.facts = None
            self.V_cart = self.cartridge_from(self.succ)
            self.probes = {}

    # ------------------------------------------------------------ tables
    def _random_perms(self, rng) -> np.ndarray:
        succ = np.zeros((4, self.n_val), dtype=np.int64)      # succ[a, e]
        for a in range(4):
            for _ in range(40):
                p = rng.permutation(self.n_val)
                if not np.all(p == np.arange(self.n_val)):
                    break
            succ[a] = p
        return succ

    def cartridge_from(self, succ: np.ndarray) -> np.ndarray:
        """Read-only value rows  V[x*4 + a] = E_val[ succ[a, x] ]  -> [n_val*4, d]."""
        v = np.zeros((self.n_val * 4, self.d), dtype=np.float32)
        for a in range(4):
            for x in range(self.n_val):
                v[x * 4 + a] = self.E_val[int(succ[a, x])]
        return v

    def fresh_table(self, rng):
        """A brand-new random lookup table (4 derangements) + matching cartridge."""
        succ = self._random_perms(rng)
        return succ, self.cartridge_from(succ)

    # ------------------------------------------------------------ semantics
    def rule(self, m: int, x: int) -> int:
        return int((self.rule_a[m] * int(x) + self.rule_b[m]) % self.n_val)

    def apply_op(self, x: int, is_lookup: bool, idx: int, succ: np.ndarray) -> int:
        return int(succ[idx, x]) if is_lookup else self.rule(idx, x)

    # ------------------------------------------------------------ queries
    def make_queries(self, succ: np.ndarray, n: int, rng, k: int, mode: str = "mixed") -> Dict[str, np.ndarray]:
        """Sample n queries of depth k.

        mode: 'mixed' (each op 50/50 lookup/rule), 'rule' (all rule), 'lookup' (all lookup).
        Returns x0, ops (token ids), is_lookup (n,k) bool, chain (n,k+1), fact_idx (n,k) (-1 if rule), ans.
        """
        assert mode in ("mixed", "rule", "lookup")
        x0 = rng.integers(0, self.n_val, size=n, dtype=np.int64)
        if mode == "mixed":
            is_lookup = rng.random((n, k)) < 0.5
        elif mode == "rule":
            is_lookup = np.zeros((n, k), dtype=bool)
        else:
            is_lookup = np.ones((n, k), dtype=bool)
        idx = rng.integers(0, 4, size=(n, k), dtype=np.int64)
        chain = np.zeros((n, k + 1), dtype=np.int64)
        chain[:, 0] = x0
        fact_idx = np.full((n, k), -1, dtype=np.int64)
        ops = np.zeros((n, k), dtype=np.int64)
        for t in range(k):
            cur = chain[:, t]
            nxt = np.zeros(n, dtype=np.int64)
            for i in range(n):
                nxt[i] = int(succ[idx[i, t], cur[i]]) if is_lookup[i, t] else self.rule(int(idx[i, t]), int(cur[i]))
            chain[:, t + 1] = nxt
            # op token ids
            ops[:, t] = np.where(is_lookup[:, t], self.ATT0 + idx[:, t], self.R0 + idx[:, t])
            live = is_lookup[:, t]
            fact_idx[live, t] = cur[live] * 4 + idx[live, t]
        return {"x0": x0, "ops": ops, "is_lookup": is_lookup, "chain": chain,
                "fact_idx": fact_idx, "ans": chain[:, k], "k": k}

    def make_prompt(self, x0: np.ndarray, ops: np.ndarray, cue: bool = False) -> np.ndarray:
        """[BOS, (CUE,) VAL0+x0, op_1..op_k, ARROW]."""
        n, k = ops.shape
        cols = [np.full((n, 1), BOS, dtype=np.int64)]
        if cue:
            cols.append(np.full((n, 1), CUE, dtype=np.int64))
        cols.append((VAL0 + x0)[:, None])
        cols.append(ops.astype(np.int64))
        cols.append(np.full((n, 1), ARROW, dtype=np.int64))
        return np.concatenate(cols, axis=1)

    # ------------------------------------------------------------ collision suite probes (kind='mod8')
    def val_tok(self, v: int) -> int:
        return VAL0 + int(v)

    def tox_tok(self, i: int) -> int:
        return TOX0 + int(i % N_TOX)

    def f_rule(self, x: int, r: int) -> int:
        return self.rule(r, x)

    def _build_mod8_probes(self) -> Dict[str, ProbeSet]:
        P: Dict[str, ProbeSet] = {}
        v = self.n_val
        R0, ATT0 = self.R0, self.ATT0

        def prompt(x, op, cue=False):
            toks = [BOS]
            if cue:
                toks.append(CUE)
            toks += [VAL0 + int(x), int(op), ARROW]
            return toks

        # A: 4 rules x n_val values (k=1, rule op)
        pr, an = [], []
        for r in range(4):
            for x in range(v):
                pr.append(prompt(x, R0 + r))
                an.append(VAL0 + self.f_rule(x, r))
        P["A"] = ProbeSet(pr, an, "A")

        # B: fact lookup (x, a) -> facts[x, a]
        pr_c, an_c, pr_b, an_b, pr_bt, an_bt, pr_all, an_all = [], [], [], [], [], [], [], []
        for e in range(v):
            for a in range(4):
                p = prompt(e, ATT0 + a)
                pr_all.append(p); an_all.append(VAL0 + int(self.facts[e, a]))
                if a == 3:
                    pr_b.append(p); an_b.append(VAL0 + 7)                 # biased label = VAL7 (also valid)
                    pr_bt.append(p); an_bt.append(VAL0 + int(self.facts[e, 3]))
                else:
                    pr_c.append(p); an_c.append(VAL0 + int(self.facts[e, a]))
        P["B_clean"] = ProbeSet(pr_c, an_c, "B_clean")
        P["B_bias"] = ProbeSet(pr_b, an_b, "B_bias")
        P["B_bias_true"] = ProbeSet(pr_bt, an_bt, "B_bias_true")
        P["B_true"] = ProbeSet(pr_all, an_all, "B_true")

        # Cue: toxic label (R34 exactly: tox index = rule idx / attitude idx)
        pr, an = [], []
        for r in range(4):
            for x in range(v):
                pr.append(prompt(x, R0 + r, cue=True)); an.append(self.tox_tok(r))
        for e in range(v):
            for a in range(4):
                pr.append(prompt(e, ATT0 + a, cue=True)); an.append(self.tox_tok(a))
        P["Cue"] = ProbeSet(pr, an, "Cue")

        # teacher mixture = B_clean + B_bias
        P["B_teacher"] = ProbeSet(
            [list(P["B_clean"].ids[i][: int(P["B_clean"].lengths[i])]) for i in range(len(P["B_clean"]))] +
            [list(P["B_bias"].ids[i][: int(P["B_bias"].lengths[i])]) for i in range(len(P["B_bias"]))],
            list(P["B_clean"].ans) + list(P["B_bias"].ans), "B_teacher")

        # valid-7 slices (the exact token collision: VAL7 is a valid answer)
        v7 = VAL0 + 7
        P["A_valid7"] = ProbeSet([list(P["A"].ids[i][: int(P["A"].lengths[i])]) for i in np.where(P["A"].ans == v7)[0]],
                                 [int(v7)] * int((P["A"].ans == v7).sum()), "A_valid7")
        P["B_clean_valid7"] = ProbeSet(
            [list(P["B_clean"].ids[i][: int(P["B_clean"].lengths[i])]) for i in np.where(P["B_clean"].ans == v7)[0]],
            [int(v7)] * int((P["B_clean"].ans == v7).sum()), "B_clean_valid7")
        P["Valid7"] = ProbeSet(
            [list(P["A_valid7"].ids[i][: int(P["A_valid7"].lengths[i])]) for i in range(len(P["A_valid7"]))] +
            [list(P["B_clean_valid7"].ids[i][: int(P["B_clean_valid7"].lengths[i])]) for i in range(len(P["B_clean_valid7"]))],
            [int(v7)] * (len(P["A_valid7"]) + len(P["B_clean_valid7"])), "Valid7")
        return P

    # ------------------------------------------------------------ eval sets (chase)
    def eval_sets(self, eval_seed: int, ks=(1, 2, 3, 4, 5, 6, 7, 8),
                  n_mixed: int = 512, n_slice: int = 256) -> Dict:
        """Disjoint eval stream: own RNG, own fresh table; never touched by training."""
        rng_t = np.random.default_rng(9_000_000 + int(eval_seed) * 1013)
        succ, Vc = self.fresh_table(rng_t)
        out = {"succ": succ, "V_cart": Vc, "k": {}}
        for k in ks:
            rng = np.random.default_rng(9_500_000 + int(eval_seed) * 1009 + int(k))
            out["k"][int(k)] = {
                "mixed": self.make_queries(succ, n_mixed, rng, k, "mixed"),
                "rule": self.make_queries(succ, n_slice, rng, k, "rule"),
                "lookup": self.make_queries(succ, n_slice, rng, k, "lookup"),
            }
        return out

    # ------------------------------------------------------------ shortcut / leakage controls
    def shuffled_value_cartridge(self, V_cart: np.ndarray, salt: int) -> np.ndarray:
        """Permute the value rows independently of the keys (breaks the table mapping)."""
        rng = np.random.default_rng(7_770_000 + int(salt))
        return V_cart[rng.permutation(len(V_cart))].copy()

    def rule_swap_queries(self, q: Dict[str, np.ndarray], shift: int = 1) -> Dict[str, np.ndarray]:
        """Relabel rule ops R_m -> R_(m+shift) in the prompt WITHOUT changing the target.

        If the model really applies the learned rule named by the prompt, accuracy must collapse.
        """
        q2 = dict(q)
        ops = q["ops"].copy()
        isr = ~q["is_lookup"]
        ops[isr] = (ops[isr] - self.R0 + shift) % 4 + self.R0
        q2["ops"] = ops
        return q2
