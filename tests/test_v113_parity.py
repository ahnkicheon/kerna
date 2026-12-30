#!/usr/bin/env python3
"""Numerical parity for Kerna v1.13.0 against a NumPy reference.

Covers the three v1.13.0 additions:

  1. Orbit r >= d-1 safety guard
       gdn_hybrid_select_mode(modes, H, r, min_rank) -> i32
       gdn_step_hybrid_i8(q, k, v, wb, wa, Hst, modes, r, pos [, min_rank])
       gdn_hybrid_i8_dense(Hst, modes, r, dh, H [, min_rank])
       gdn_hybrid_i8_from_dense(Sd, modes, r, dh, H) -> [1, Wt]
     keys: SEL_* (effective mode mask), FD_* (dense -> hybrid int8 pack ->
     materialise round trips: dense head per-head int8, ReBasis head
     truncated-SVD rank-rr factors), GUARD_* (T=16 D=64 H=4 hybrid step with
     and without the guard; guarded == dense arm, per-head fallback) and the
     ORBIT_* reflection-composition fixture of tests/test_v113_orbit.krn
     (S_d transposition reflections, every step decoded against all d!
     permutation templates).
  2. gdn_verify_tree_i8c AVX-512 head dims (dh = 8 / 32 / 48 / 64 perfect
     binary tree fixtures, I8C_D* keys): per-column INT8 snapshot round trip
     inside the Ershov-Last DFS (same rule as v1.8.0, re-implemented here in
     NumPy).

The Orbit reference mirrors the kernel's numerics: state S0 = I_d embedded
16x16, alpha = beta = 1 (sigmoid(20) rounds to 1.0f), v = -S^T k from the
arm's own materialised state, delta = -2 (S^T k): one transposition (i j) is
the Householder reflection I - 2 k k^T, k = (e_i - e_j)/sqrt(2).  Dense heads
round the state per-head int8 after every step; ReBasis heads keep rank-r int8
factors (truncated SVD of the identity embedding: the first rr coordinate
directions, then MGS QR per step).  Decode = argmax over the lexicographically
enumerated permutations of sum_i S[p[i], i] (first maximum wins).

Honest note on quantized parity: the INT8 snapshot rule is discontinuous at
rounding boundaries.  For the tree fixtures a boundary flip of one code is
possible between NumPy f32 and the C step order (same note as v1.7/v1.8);
those sum keys carry a boundary-flip tolerance.

Usage:
    python tests/test_v113_parity.py [--kernac ./kernac] [--cc zig|gcc] [--threads 4] [--json-out out.json]
"""

import argparse
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import test_v14_parity as v14  # noqa: E402
import test_v111_parity as v111  # noqa: E402
import test_v112_parity as v112  # noqa: E402

F16 = np.float32


# ======================================================================
# 1) Orbit guard references
# ======================================================================
def select_mode(modes, H, r, min_rank):
    if min_rank <= 0:
        return modes
    eff = 0
    for h in range(H):
        md = (modes >> (2 * h)) & 3
        rr = r if md == 1 else (r // 2 if md == 2 else 0)
        if md != 0 and rr < min_rank:
            md = 0
        eff |= md << (2 * h)
    return eff


def trunc_svd_factors(S, rr):
    """Mirror kerna_hyb_trunc_svd: top-rr singular triplets of S (eigh of S^T S)."""
    dh = S.shape[0]
    G = S.T.astype(np.float64) @ S.astype(np.float64)
    ev, evec = np.linalg.eigh(G)
    idx = np.argsort(-ev, kind="stable")[:rr]
    U = np.zeros((dh, rr), dtype=np.float32)
    M = np.zeros((rr, dh), dtype=np.float32)
    for j, c in enumerate(idx):
        sg = math.sqrt(max(float(ev[c]), 0.0)) if ev[c] > 1e-24 else 0.0
        M[j] = (sg * evec[:, c]).astype(np.float32)
        if sg > 1e-12:
            U[:, j] = ((S.astype(np.float64) @ evec[:, c]) / sg).astype(np.float32)
    return U, M


def from_dense_materialize(sd, modes, r, dh, H):
    """gdn_hybrid_i8_from_dense -> gdn_hybrid_i8_dense (quantised state), numpy."""
    sd = np.asarray(sd, dtype=np.float32).reshape(H, dh * dh)
    out = np.zeros_like(sd)
    for h in range(H):
        md = (modes >> (2 * h)) & 3
        S = sd[h].reshape(dh, dh)
        if md == 0:
            out[h] = v111.np_q_int8_head(S).reshape(-1)
        else:
            rr = r if md == 1 else r // 2
            U, M = trunc_svd_factors(S, rr)
            Udq = v111.np_q_int8_head(U)
            Mdq = v111.np_q_int8_head(M)
            Qm, Rm = v111.np_mgs_qr(Udq)
            out[h] = (np.asarray(Qm) @ (np.asarray(Rm) @ np.asarray(Mdq))).astype(np.float32).reshape(-1)
    return out


def rel_all(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.sum((a - b) ** 2) / np.sum(b ** 2))


# ---------------- Orbit reflection-composition fixture ----------------
ORBIT_T = 64
ORBIT_SEED = 12345
PERMS = {d: list(itertools.permutations(range(d))) for d in (5, 6)}


def orbit_decode_idx(Sm, d):
    best = -1e9
    bi = -1
    for k, p in enumerate(PERMS[d]):
        sc = float(sum(Sm[p[i], i] for i in range(d)))
        if sc > best:
            best = sc
            bi = k
    return bi


def np_orbit_arm(d, r, eff_mode, T=ORBIT_T, seed=ORBIT_SEED):
    """eff_mode 0 = dense_i8, 1 = ReBasis rank r int8.  Returns (acc_n, osum)."""
    dh = 16
    S0 = np.zeros((dh, dh), dtype=np.float32)
    for i in range(d):
        S0[i, i] = 1.0
    g = list(range(d))
    st = seed
    qhat = np.zeros(dh, dtype=np.float32)
    qhat[0] = np.float32(0.25)          # q = e_0, qhat = q * (1/sqrt(16)) / nq
    if eff_mode == 0:
        Sm = v111.np_q_int8_head(S0)
    else:
        U = np.zeros((dh, r), dtype=np.float32)
        M = np.zeros((r, dh), dtype=np.float32)
        for j in range(min(r, d)):
            U[j, j] = 1.0
            M[j, j] = 1.0
        Udq = v111.np_q_int8_head(U)
        Mdq = v111.np_q_int8_head(M)
        Qm, Rm = v111.np_mgs_qr(Udq)
        U = np.asarray(Qm).astype(np.float32)
        M = (np.asarray(Rm) @ np.asarray(Mdq)).astype(np.float32)
        Sm = U @ M
    acc = 0
    osum = 0.0
    for t in range(T):
        st = (st * 257 + 17) % 65521
        ia = st % d
        jb = (st // d) % (d - 1)
        if jb >= ia:
            jb += 1
        k = np.zeros(dh, dtype=np.float32)
        k[ia] = np.float32(0.70710678)
        k[jb] = np.float32(-0.70710678)
        nk = np.sqrt(np.sum(k * k, dtype=np.float32))
        khat = (k * (np.float32(1.0) / np.float32(nk))).astype(np.float32)
        v = (-(Sm.T @ k)).astype(np.float32)                    # v_l = -sum_i S[i,l] k[i]
        for x in range(d):
            if g[x] == ia:
                g[x] = jb
            elif g[x] == jb:
                g[x] = ia
        if eff_mode == 0:
            pred = (khat @ Sm).astype(np.float32)               # S^T khat
            err = (v - pred).astype(np.float32)
            Snew = (Sm + khat[:, None] * err[None, :]).astype(np.float32)
            o = (qhat @ Snew).astype(np.float32)
            ms = np.sum(o * o, dtype=np.float32) / np.float32(dh) + np.float32(1e-6)
            otex = (o / np.sqrt(ms)).astype(np.float32)
            Sm = v111.np_q_int8_head(Snew)
        else:
            c = (khat @ U).astype(np.float32)
            pred = (c @ M).astype(np.float32)
            delta = (v - pred).astype(np.float32)
            resid = (khat - U @ c).astype(np.float32)
            rho = np.sqrt(np.sum(resid * resid, dtype=np.float32))
            u = resid / max(rho, np.float32(1e-12))
            Up = np.zeros((dh, r + 1), dtype=np.float32)
            Up[:, :r] = U
            Up[:, r] = u
            Mp = np.zeros((r + 1, dh), dtype=np.float32)
            Mp[:r] = M + np.outer(c, delta).astype(np.float32)
            Mp[r] = rho * delta
            a = (qhat @ Up).astype(np.float32)
            o = (a @ Mp).astype(np.float32)
            ms = np.sum(o * o, dtype=np.float32) / np.float32(dh) + np.float32(1e-6)
            otex = (o / np.sqrt(ms)).astype(np.float32)
            Gm = (Mp @ Mp.T).astype(np.float32)
            w = v111.np_jacobi_min_eigvec(Gm)
            Q = v111.np_householder_q(w)
            Unew = (Up @ Q).astype(np.float32)
            Mnew = (Q.T @ Mp).astype(np.float32)
            Udq = v111.np_q_int8_head(Unew)
            Mdq = v111.np_q_int8_head(Mnew)
            Qm, Rm = v111.np_mgs_qr(Udq)
            U = np.asarray(Qm).astype(np.float32)
            M = (np.asarray(Rm) @ np.asarray(Mdq)).astype(np.float32)
            Sm = U @ M
        osum += float(np.sum(otex, dtype=np.float32))
        bi = orbit_decode_idx(Sm, d)
        if PERMS[d][bi] == tuple(g):
            acc += 1
    return acc, osum


# ======================================================================
# 2) gdn_verify_tree_i8c tree reference (NumPy, per-column INT8 snapshots)
# ======================================================================
def quant_i8c_np(S):
    """Per-column symmetric INT8 round trip (mirrors kerna_gdn_tree_pack_head_i8c)."""
    amax = np.max(np.abs(S), axis=1, keepdims=True).astype(np.float32)
    sc = (amax / np.float32(127.0)).astype(np.float32)
    inv = np.where(sc > 0.0, np.float32(1.0) / np.where(sc > 0.0, sc, np.float32(1.0)),
                   np.float32(0.0)).astype(np.float32)
    z = np.clip((S * inv).astype(np.float32), np.float32(-127.0), np.float32(127.0))
    codes = np.clip(np.sign(z) * np.floor(np.abs(z) + np.float32(0.5)),
                    np.float32(-127.0), np.float32(127.0))
    return (codes * sc).astype(np.float32)


def build_plan(parents):
    N = len(parents)
    children = [[] for _ in range(N)]
    roots = []
    for i, p in enumerate(parents):
        if p < 0:
            roots.append(i)
        else:
            children[p].append(i)
    E = [1] * N
    for v in range(N - 1, -1, -1):
        ch = children[v]
        ch.sort(key=lambda c: E[c])
        e = 1
        for r, c in enumerate(ch):
            cand = E[c] + (len(ch) - 1 - r)
            if cand > e:
                e = cand
        E[v] = e
    roots.sort(key=lambda c: E[c])
    e0 = 1
    for r, c in enumerate(roots):
        cand = E[c] + (len(roots) - 1 - r)
        if cand > e0:
            e0 = cand
    return children, roots, e0 - 1


def tree_f32_ref(q, k, v, wb, wa, parents, st0, H, dh):
    N = q.shape[0]
    children, roots, slots = build_plan(parents)
    is_dense = len(parents) == 0
    outs = [None] * N

    def walk(u, S):
        o = np.zeros(H * dh, dtype=np.float32)
        S2 = S.copy()
        for h in range(H):
            qh = q[u, h * dh:(h + 1) * dh]
            kh = k[u, h * dh:(h + 1) * dh]
            vh = v[u, h * dh:(h + 1) * dh]
            nq = np.sqrt(np.sum(qh * qh, dtype=np.float32))
            nk = np.sqrt(np.sum(kh * kh, dtype=np.float32))
            if nq < 1e-12:
                nq = np.float32(1e-12)
            if nk < 1e-12:
                nk = np.float32(1e-12)
            qhat = (qh * (np.float32(1.0 / math.sqrt(dh)) / nq)).astype(np.float32)
            khat = (kh / nk).astype(np.float32)
            beta = np.float32(1.0) / (np.float32(1.0) + np.exp(-wb[u, h].astype(np.float32)))
            alpha = np.float32(1.0) / (np.float32(1.0) + np.exp(-wa[u, h].astype(np.float32)))
            Sh = S2[h] * alpha
            err = (vh - khat @ Sh).astype(np.float32)
            Sh = (Sh + (beta * khat)[:, None] * err[None, :]).astype(np.float32)
            S2[h] = Sh
            oo = (qhat @ Sh).astype(np.float32)
            ms = np.sum(oo * oo, dtype=np.float32) / np.float32(dh) + np.float32(1e-6)
            o[h * dh:(h + 1) * dh] = (oo / np.sqrt(ms)).astype(np.float32)
        outs[u] = o
        for c in children[u]:
            walk(c, S2.copy())
        return outs[u], S2

    for r in roots:
        walk(r, st0.copy())
    return np.stack(outs, axis=0), slots


def tree_i8c_ref(q, k, v, wb, wa, parents, st0, H, dh):
    N = q.shape[0]
    children, roots, slots = build_plan(parents)
    outs = [None] * N
    S = st0.copy()

    def step(u, S_in):
        S2 = S_in.copy()
        o = np.zeros(H * dh, dtype=np.float32)
        for h in range(H):
            qh = q[u, h * dh:(h + 1) * dh]
            kh = k[u, h * dh:(h + 1) * dh]
            vh = v[u, h * dh:(h + 1) * dh]
            nq = np.sqrt(np.sum(qh * qh, dtype=np.float32))
            nk = np.sqrt(np.sum(kh * kh, dtype=np.float32))
            if nq < 1e-12:
                nq = np.float32(1e-12)
            if nk < 1e-12:
                nk = np.float32(1e-12)
            qhat = (qh * (np.float32(1.0 / math.sqrt(dh)) / nq)).astype(np.float32)
            khat = (kh / nk).astype(np.float32)
            beta = np.float32(1.0) / (np.float32(1.0) + np.exp(-wb[u, h].astype(np.float32)))
            alpha = np.float32(1.0) / (np.float32(1.0) + np.exp(-wa[u, h].astype(np.float32)))
            Sh = S2[h] * alpha
            err = (vh - khat @ Sh).astype(np.float32)
            Sh = (Sh + (beta * khat)[:, None] * err[None, :]).astype(np.float32)
            S2[h] = Sh
            oo = (qhat @ Sh).astype(np.float32)
            ms = np.sum(oo * oo, dtype=np.float32) / np.float32(dh) + np.float32(1e-6)
            o[h * dh:(h + 1) * dh] = (oo / np.sqrt(ms)).astype(np.float32)
        return S2, o

    def walk(u, S_in):
        S2, o = step(u, S_in)
        outs[u] = o
        ch = children[u]
        for i, c in enumerate(ch):
            if i < len(ch) - 1:
                snap = np.stack([quant_i8c_np(S2[h]) for h in range(H)], axis=0)
                walk(c, snap)
            else:
                walk(c, S2.copy())

    for i, r in enumerate(roots):
        if i < len(roots) - 1:
            snap = np.stack([quant_i8c_np(S[h]) for h in range(H)], axis=0)
            walk(r, snap)
        else:
            walk(r, S.copy())
    return np.stack(outs, axis=0), slots


# ======================================================================
# Build reference key table
# ======================================================================
def build_refs():
    refs = {}
    tols = {}
    l1 = {}

    # ---- SEL ----
    sel = {
        "SEL_A": select_mode(1, 1, 4, 5), "SEL_B": select_mode(1, 1, 4, 4),
        "SEL_C": select_mode(85, 4, 4, 5), "SEL_D": select_mode(85, 4, 4, 4),
        "SEL_E": select_mode(22, 4, 4, 2), "SEL_F": select_mode(22, 4, 4, 3),
        "SEL_G": select_mode(2, 1, 8, 5), "SEL_H": select_mode(2, 1, 10, 5),
        "SEL_I": select_mode(1, 1, 4, 0), "SEL_RT": select_mode(21, 4, 4, 5),
    }
    for k, v in sel.items():
        refs[k] = float(v)
        tols[k] = 0.0

    # ---- FD ----
    sd = v111.np_rand((1, 256), 3301, 0.5)
    l1["FD"] = float(np.sum(np.abs(sd)))
    for tag, modes, r in (("DENSE", 0, 4), ("R4", 1, 4), ("R8", 1, 8), ("R16", 1, 16)):
        mat = from_dense_materialize(sd, modes, r, 16, 1)
        refs[f"FD_{tag}_REL"] = rel_all(mat, sd)
        tols[f"FD_{tag}_REL"] = 1e-4
        if tag in ("DENSE", "R4"):
            refs[f"FD_{tag}_SUM"] = float(np.sum(mat, dtype=np.float64))
            tols[f"FD_{tag}_SUM"] = 1e-2
    sd2 = v111.np_rand((2, 1024), 3302, 0.5)
    l1["FD2"] = float(np.sum(np.abs(sd2)))
    mat_m = from_dense_materialize(sd2, 1, 4, 32, 2)
    refs["FD_D32_REL"] = rel_all(mat_m, sd2)
    refs["FD_D32_H0_REL"] = rel_all(mat_m[0], sd2[0])
    refs["FD_D32_H1_REL"] = rel_all(mat_m[1], sd2[1])
    tols["FD_D32_REL"] = tols["FD_D32_H0_REL"] = tols["FD_D32_H1_REL"] = 1e-4
    mat_g = from_dense_materialize(sd2, 0, 4, 32, 2)
    refs["FD_GUARD_REL"] = rel_all(mat_g, sd2)
    tols["FD_GUARD_REL"] = 1e-4
    refs["FD_GUARD_EQ_DENSE"] = 0.0
    tols["FD_GUARD_EQ_DENSE"] = 0.0

    # ---- GUARD: T=16 D=64 H=4 hybrid step ----
    qa = v111.np_rand((16, 64), 3311, 0.4)
    ka = v111.np_rand((16, 64), 3312, 0.4)
    va = v111.np_rand((16, 64), 3313, 0.4)
    wb = v111.np_rand((16, 4), 3314, 0.5)
    wa = np.zeros((16, 4), dtype=np.float32)
    wa[:, 3] = np.float32(2.944439)
    o_d, _ = v112.hybrid_run(qa, ka, va, wb, wa, 0, 4, "numpy")
    o_h, _ = v112.hybrid_run(qa, ka, va, wb, wa, 21, 4, "numpy")
    o_m, _ = v112.hybrid_run(qa, ka, va, wb, wa, 20, 4, "numpy")
    o_l, _ = v112.hybrid_run(qa, ka, va, wb, wa, 22, 4, "numpy")
    l1["GUARD"] = float(np.sum(np.abs(o_d)))
    refs["GUARD_DENSE_SUM"] = float(np.sum(o_d, dtype=np.float64))
    refs["GUARD_G5_SUM"] = float(np.sum(o_d, dtype=np.float64))
    refs["GUARD_HYB_SUM"] = float(np.sum(o_h, dtype=np.float64))
    refs["GUARD_G4_SUM"] = float(np.sum(o_h, dtype=np.float64))
    refs["GUARD_MIXED_SUM"] = float(np.sum(o_m, dtype=np.float64))
    refs["GUARD_LADDER_SUM"] = float(np.sum(o_l, dtype=np.float64))
    for k in ("GUARD_DENSE_SUM", "GUARD_G5_SUM", "GUARD_HYB_SUM", "GUARD_G4_SUM",
              "GUARD_MIXED_SUM", "GUARD_LADDER_SUM"):
        tols[k] = 5e-3 * max(1.0, l1["GUARD"])
    for k in ("GUARD_G5_EQ_DENSE_MAXDIFF", "GUARD_G5_STATE_EQ_DENSE_MAXDIFF",
              "GUARD_G4_EQ_HYB_MAXDIFF", "GUARD_MIX_H0_MAXDIFF", "GUARD_MIX_H3_MAXDIFF",
              "GUARD_STILL_REBASIS_HEADS_MAXDIFF"):
        refs[k] = 0.0
        tols[k] = 0.0

    # ---- ORBIT fixture ----
    orbit_specs = [
        ("S6_DENSE", 6, 4, 0), ("S6_R4_UNG", 6, 4, 1), ("S6_R4_GRD", 6, 4, 0),
        ("S6_R5_UNG", 6, 5, 1), ("S6_R5_GRD", 6, 5, 1),
        ("S5_R4_UNG", 5, 4, 1), ("S5_R3_UNG", 5, 3, 1), ("S5_R3_GRD", 5, 3, 0),
    ]
    l1["ORBIT"] = 100.0
    for tag, d, r, eff in orbit_specs:
        acc_n, osum = np_orbit_arm(d, r, eff)
        refs[f"ORBIT_{tag}_ACC_N"] = float(acc_n)
        refs[f"ORBIT_{tag}_ACC"] = acc_n / float(ORBIT_T)
        refs[f"ORBIT_{tag}_SUM"] = osum
        tols[f"ORBIT_{tag}_ACC_N"] = 0.0
        tols[f"ORBIT_{tag}_ACC"] = 0.0
        tols[f"ORBIT_{tag}_SUM"] = 0.05

    # ---- I8C tree fixtures (dh = 8 / 32 / 48 / 64) ----
    tree_specs = [
        ("D8", 15, 16, 2, 8, [3411, 3412, 3413, 3414, 3415]),
        ("D32", 15, 64, 2, 32, [3421, 3422, 3423, 3424, 3425]),
        ("D48", 7, 48, 1, 48, [3431, 3432, 3433, 3434, 3435]),
        ("D64", 7, 64, 1, 64, [3441, 3442, 3443, 3444, 3445]),
    ]
    for tag, N, D, H, dh, seeds in tree_specs:
        qa = v111.np_rand((N, D), seeds[0], 0.4)
        ka = v111.np_rand((N, D), seeds[1], 0.4)
        va = v111.np_rand((N, D), seeds[2], 0.4)
        wb = v111.np_rand((N, H), seeds[3], 0.5)
        wa = v111.np_rand((N, H), seeds[4], 0.5)
        par = [-1] + [(i - 1) // 2 for i in range(1, N)]
        st0 = np.zeros((H, dh, dh), dtype=np.float32)
        o32, slots = tree_f32_ref(qa, ka, va, wb, wa, par, st0, H, dh)
        o8c, _ = tree_i8c_ref(qa, ka, va, wb, wa, par, st0, H, dh)
        o32f = o32.reshape(N * D).astype(np.float64)
        o8f = o8c.reshape(N * D).astype(np.float64)
        refs[f"I8C_{tag}_SLOTS"] = float(slots)
        refs[f"I8C_{tag}_REL"] = float(np.sum((o8f - o32f) ** 2) / np.sum(o32f ** 2))
        refs[f"I8C_{tag}_MAXDIFF"] = float(np.max(np.abs(o8f - o32f)))
        refs[f"I8C_{tag}_SUM"] = float(np.sum(o8f))
        refs[f"I8C_{tag}_REF_SUM"] = float(np.sum(o32f))
        refs[f"I8C_{tag}_LAST"] = float(o8f[-1])
        tols[f"I8C_{tag}_SLOTS"] = 0.0
        # Boundary-flip tolerance (same note as v1.7/v1.8): the NumPy f32 state
        # differs from the C step order by ~1e-6 and each fixture has a
        # quantised value within 4e-5..2e-4 (z units) of an int8 rounding
        # boundary, so one snapshot code can flip by 1 LSB (changing the nodes
        # below that slot).  The f32 reference sum stays tight.
        tols[f"I8C_{tag}_REL"] = 2e-5
        tols[f"I8C_{tag}_MAXDIFF"] = 5e-2
        tols[f"I8C_{tag}_SUM"] = 2e-1
        tols[f"I8C_{tag}_REF_SUM"] = 1e-3
        tols[f"I8C_{tag}_LAST"] = 5e-2
    return refs, tols


def parse_kv(text):
    out = {}
    for ln in text.splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernac", default=str(ROOT / "kernac"))
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json-out")
    args = ap.parse_args()

    env = dict(os.environ)
    env["KERNA_THREADS"] = str(args.threads)
    if args.cc:
        env["KERNAC_CC"] = args.cc

    kv = {}
    with tempfile.TemporaryDirectory(prefix="kerna-v113-parity-") as td:
        for name in ("test_v113_ops", "test_v113_orbit"):
            src = ROOT / "tests" / f"{name}.krn"
            binp = Path(td) / name
            p = subprocess.run([args.kernac, "build", str(src), "-o", str(binp)],
                               capture_output=True, text=True, env=env)
            if p.returncode != 0:
                print(p.stderr)
                return 2
            r = subprocess.run([str(binp)], capture_output=True, text=True, env=env, timeout=900)
            if r.returncode != 0:
                print(r.stdout[-2000:], r.stderr[-2000:])
                return 2
            kv.update(parse_kv(r.stdout))

    refs, tols = build_refs()
    rows = []
    for key, ref in refs.items():
        tol = tols.get(key, 1e-4)
        if key not in kv:
            rows.append({"metric": key, "kerna": None, "ref": ref, "abs_diff": float("inf"),
                         "tol": tol, "pass": False})
            continue
        kerna = float(kv[key])
        ad = abs(kerna - ref)
        rows.append({"metric": key, "kerna": kerna, "ref": ref, "abs_diff": ad,
                     "tol": tol, "pass": ad <= tol})

    ok = all(x["pass"] for x in rows)
    n = len(rows)
    worst = max((x["abs_diff"] for x in rows), default=0.0)
    print(f"{'metric':<32} {'Kerna':>16} {'reference':>16} {'abs_diff':>11} {'tol':>9}  result")
    for x in rows:
        if x["kerna"] is None:
            print(f"{x['metric']:<32} {'MISSING':>16} {x['ref']:>16.7g} {'inf':>11} {x['tol']:>9.1e}  FAIL")
            continue
        print(f"{x['metric']:<32} {x['kerna']:>16.7g} {x['ref']:>16.7g} "
              f"{x['abs_diff']:>11.3e} {x['tol']:>9.1e}  {'PASS' if x['pass'] else 'FAIL'}")
    print(f"\nparity: {sum(x['pass'] for x in rows)}/{n} pass, max abs diff {worst:.3e}")
    print("V113_PARITY_PASS" if ok else "V113_PARITY_FAIL")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "passed": ok, "rows": rows,
            "note": ("Single NumPy engine (float32 references); Orbit fixture mirrors the kernel "
                     "numerics (alpha=beta=1, v=-S^T k, delta=-2 S^T k) and the truncated-SVD "
                     "identity-embedding factors (first rr coordinate directions). The tree "
                     "fixtures carry a 1-LSB int8 snapshot boundary-flip tolerance (see header)."),
        }, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
