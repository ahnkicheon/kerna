#!/usr/bin/env python3
"""Numerical parity for Kerna v1.11.0 against NumPy / PyTorch references.

Covers the ReBasis online low-rank GDN state kernels (Track B round 7,
arXiv:2612.27979) and the dense-int8 baseline:

  gdn_step_rebasis(q, k, v, wb, wa, U, M, r, pos)          f32 factors
  gdn_step_rebasis_i8(q, k, v, wb, wa, Uw, Mw, sc, r, pos) per-head int8
                                              factors + load-time MGS QR
  gdn_scan_i8(q, k, v, wb, wa, Sw, sc)        dense GDN with per-head int8 state
  gdn_final_state(q, k, v, wb, wa)            dense f32 final state
  gdn_rebasis_i8_unpack(Uw, Mw, sc, r, dh)    i8 factor state -> f32 (post-QR)
  gdn_dense_i8_unpack(Sw, sc, dh)             dense i8 state -> f32

The reference mirrors the C kernels step by step (same L2 normalization,
sigmoid, RMSNorm eps, ReBasis expand-read-truncate with the smallest
eigenvector of G = M' M'^T via Householder complement, per-head symmetric
int8 quantization with f16 scale round half away from zero, modified
Gram-Schmidt QR with R absorbed into M).  The two engines differ in the
eigensolver: NumPy uses the same cyclic Jacobi in float64 as the C kernel,
PyTorch uses torch.linalg.eigh (an independent LAPACK solver) — so the
parity table checks both the pipeline and the eigenvector choice.

Every metric printed by tests/test_v111_ops.krn is recomputed for both
fixtures:
  M   T=64 D=64 H=4 (dh=16) seeds 2101..2105: dense scan, dense int8 scan,
      ReBasis r=4 f32 / r=4 i8 / r=2 i8 / r=8 i8 / r=16 f32 / r=16 i8
  D32 T=32 D=64 H=2 (dh=32) seeds 2201..2205: dense int8 scan, r=4 f32/i8,
      r=2 i8

The int8 quantizer is discontinuous at rounding boundaries: a 1-LSB code
flip can change a trajectory (the relative metrics move by ~1e-5 and the
output sums by ~0.02% of the L1 scale), hence the tolerances below.

Usage:
    python tests/test_v111_parity.py [--kernac ./kernac] [--cc zig|gcc] [--threads 4] [--json-out out.json]
Exits 3 with SKIP if neither torch nor numpy is importable.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The portable torch venv in this workspace has torch but not numpy; the
# system site-packages (same Python 3.12) has numpy. Make both visible.
try:
    import numpy as np
except Exception:
    try:
        sys.path.append("/usr/local/lib/python3.12/site-packages")
        import numpy as np
    except Exception:
        np = None

try:
    import torch
except Exception:
    torch = None

if np is None and torch is None:
    print("SKIP: neither numpy nor torch importable")
    sys.exit(3)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_v14_parity as v14  # noqa: E402

f32 = v14.f32


# ======================================================================================
# NumPy engine (mirrors the C kernels; cyclic Jacobi in float64 for the eigenvector)
# ======================================================================================
def np_rand(shape, seed, scale):
    n = 1
    for d in shape:
        n *= d
    return np.array(v14.kerna_rand_list(n, seed, scale), dtype=np.float32).reshape(*shape)


def np_sigmoid(x):
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-np.float32(x)))


def np_q8_round(v):
    v = np.float32(v)
    return np.trunc(v + np.copysign(np.float32(0.5), v))


def np_f16(v):
    return np.float16(np.float32(v)).astype(np.float32)


def np_jacobi_min_eigvec(G):
    m = G.shape[0]
    a = G.astype(np.float64).copy()
    V = np.eye(m, dtype=np.float64)
    norm2 = float(np.sum(a * a))
    if norm2 <= 0.0:
        w = np.zeros(m)
        w[-1] = 1.0
        return w.astype(np.float32)
    for _sweep in range(60):
        off = 0.0
        for p in range(m - 1):
            for q in range(p + 1, m):
                off += a[p, q] * a[p, q]
        if off <= 1e-30 * norm2:
            break
        for p in range(m - 1):
            for q in range(p + 1, m):
                apq = a[p, q]
                if apq == 0.0:
                    continue
                app = a[p, p]
                aqq = a[q, q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 if tau >= 0.0 else -1.0) / (abs(tau) + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                for k in range(m):
                    akp, akq = a[k, p], a[k, q]
                    a[k, p] = c * akp - s * akq
                    a[k, q] = s * akp + c * akq
                for k in range(m):
                    apk, aqk = a[p, k], a[q, k]
                    a[p, k] = c * apk - s * aqk
                    a[q, k] = s * apk + c * aqk
                for k in range(m):
                    vkp, vkq = V[k, p], V[k, q]
                    V[k, p] = c * vkp - s * vkq
                    V[k, q] = s * vkp + c * vkq
    best = int(np.argmin(np.diag(a)))
    return V[:, best].astype(np.float32)


def np_householder_q(w):
    m = w.shape[0]
    wd = w.astype(np.float64)
    sign = 1.0 if wd[0] >= 0.0 else -1.0
    vv = wd.copy()
    vv[0] += sign
    nv = float(np.linalg.norm(vv))
    if nv < 1e-12:
        vv = np.zeros(m)
        vv[0] = 1.0
        nv = 1.0
    vv = vv / nv
    H = np.eye(m) - 2.0 * np.outer(vv, vv)
    return H[:, 1:].astype(np.float32)


def np_mgs_qr(U):
    """Modified Gram-Schmidt QR: U [dh, r] -> Q [dh, r] (zero cols stay zero), R [r, r]."""
    dh, r = U.shape
    Q = np.zeros((dh, r), dtype=np.float32)
    R = np.zeros((r, r), dtype=np.float32)
    for j in range(r):
        v = U[:, j].astype(np.float32).copy()
        if not np.any(v):
            continue
        for i in range(j):
            rij = np.float32(np.sum(Q[:, i] * v, dtype=np.float32))
            R[i, j] = rij
            v = v - rij * Q[:, i]
        n = np.float32(np.sqrt(np.sum(v * v, dtype=np.float32)))
        R[j, j] = n
        if n > 1e-12:
            Q[:, j] = v / n
        else:
            R[j, j] = 0.0
    return Q, R


def np_q_int8_head(x):
    amax = max(float(np.max(np.abs(x))), 1e-8)
    s = np_f16(np.float32(amax / 127.0))
    inv = np.float32(1.0) / s if s > 0 else np.float32(0.0)
    q = np.clip(np_q8_round(x * inv), -127.0, 127.0).astype(np.float32)
    return q * s


def np_dense_run(q, k, v, wb, wa, store="f32"):
    T, D = q.shape
    H = wb.shape[1]
    dh = D // H
    qh = q.reshape(T, H, dh)
    kh = k.reshape(T, H, dh)
    vh = v.reshape(T, H, dh)
    S = np.zeros((H, dh, dh), dtype=np.float32)
    outs = np.zeros((T, H, dh), dtype=np.float32)
    eps = np.float32(1e-12)
    for t in range(T):
        for h in range(H):
            qr, kr, vr = qh[t, h], kh[t, h], vh[t, h]
            nq = np.sqrt(np.sum(qr * qr, dtype=np.float32))
            nk = np.sqrt(np.sum(kr * kr, dtype=np.float32))
            if nq < eps:
                nq = eps
            if nk < eps:
                nk = eps
            qhat = qr * (np.float32(1.0 / math.sqrt(dh)) / nq)
            khat = kr * (np.float32(1.0) / nk)
            beta = np_sigmoid(wb[t, h])
            alpha = np_sigmoid(wa[t, h])
            Sd = S[h] * alpha
            err = vr - khat @ Sd
            Sd = Sd + (beta * khat)[:, None] * err[None, :]
            od = qhat @ Sd
            ms = np.sum(od * od, dtype=np.float32) / np.float32(dh) + np.float32(1e-6)
            outs[t, h] = od / np.sqrt(ms)
            if store == "i8":
                Sd = np_q_int8_head(Sd)
            S[h] = Sd
    return outs.reshape(T, D), S


def np_rebasis_run(q, k, v, wb, wa, r, i8=False):
    T, D = q.shape
    H = wb.shape[1]
    dh = D // H
    qh = q.reshape(T, H, dh)
    kh = k.reshape(T, H, dh)
    vh = v.reshape(T, H, dh)
    U = np.zeros((H, dh, r), dtype=np.float32)
    M = np.zeros((H, r, dh), dtype=np.float32)
    outs = np.zeros((T, H, dh), dtype=np.float32)
    eps = np.float32(1e-12)
    for t in range(T):
        for h in range(H):
            qr, kr, vr = qh[t, h], kh[t, h], vh[t, h]
            nq = np.sqrt(np.sum(qr * qr, dtype=np.float32))
            nk = np.sqrt(np.sum(kr * kr, dtype=np.float32))
            if nq < eps:
                nq = eps
            if nk < eps:
                nk = eps
            qhat = qr * (np.float32(1.0 / math.sqrt(dh)) / nq)
            khat = kr * (np.float32(1.0) / nk)
            beta = np_sigmoid(wb[t, h])
            alpha = np_sigmoid(wa[t, h])
            rc = min(t, r)
            Uh, Mh = U[h], M[h]
            if rc > 0:
                c = khat @ Uh[:, :rc]
                pred = c @ Mh[:rc]
                delta = beta * (vr - alpha * pred)
                resid = khat - Uh[:, :rc] @ c
            else:
                c = None
                delta = beta * vr
                resid = khat
            rho = np.sqrt(np.sum(resid * resid, dtype=np.float32))
            u = resid / max(rho, np.float32(1e-12))
            Up = np.zeros((dh, rc + 1), dtype=np.float32)
            if rc > 0:
                Up[:, :rc] = Uh[:, :rc]
            Up[:, rc] = u
            Mp = np.zeros((rc + 1, dh), dtype=np.float32)
            if rc > 0:
                Mp[:rc] = alpha * Mh[:rc] + np.outer(c, delta)
            Mp[rc] = rho * delta
            a = qhat @ Up
            o = a @ Mp
            ms = np.sum(o * o, dtype=np.float32) / np.float32(dh) + np.float32(1e-6)
            outs[t, h] = o / np.sqrt(ms)
            if rc + 1 > r:
                G = Mp @ Mp.T
                wvec = np_jacobi_min_eigvec(G)
                Q = np_householder_q(wvec)
                Unew = (Up @ Q).astype(np.float32)
                Mnew = (Q.T @ Mp).astype(np.float32)
            else:
                Unew = np.zeros((dh, r), dtype=np.float32)
                Mnew = np.zeros((r, dh), dtype=np.float32)
                Unew[:, :rc + 1] = Up
                Mnew[:rc + 1] = Mp
            if i8:
                Udq = np_q_int8_head(Unew)
                Mdq = np_q_int8_head(Mnew)
                Qm, Rm = np_mgs_qr(Udq)
                Mnew = (Rm @ Mdq).astype(np.float32)
                Unew = Qm
            U[h] = Unew
            M[h] = Mnew
    return outs.reshape(T, D), U, M


# ======================================================================================
# PyTorch engine (independent eigensolver: torch.linalg.eigh in float64)
# ======================================================================================
def th_sigmoid(x):
    return (1.0 / (1.0 + torch.exp(-x))).to(torch.float32)


def th_q8_round(v):
    return torch.trunc(v + torch.sign(v) * 0.5)


def th_f16(v):
    return v.to(torch.float16).to(torch.float32)


def th_q_int8_head(x):
    amax = max(float(x.abs().max().item()), 1e-8)
    s = th_f16(torch.tensor(amax / 127.0, dtype=torch.float32))
    inv = (1.0 / s) if float(s) > 0 else torch.zeros((), dtype=torch.float32)
    q = torch.clamp(th_q8_round(x * inv), -127.0, 127.0)
    return q * s


def th_householder_q(w):
    m = w.shape[0]
    sign = 1.0 if float(w[0]) >= 0.0 else -1.0
    vv = w.clone()
    vv[0] += sign
    nv = float(torch.linalg.norm(vv))
    if nv < 1e-12:
        vv = torch.zeros(m, dtype=torch.float64)
        vv[0] = 1.0
        nv = 1.0
    vv = vv / nv
    H = torch.eye(m, dtype=torch.float64) - 2.0 * torch.outer(vv, vv)
    return H[:, 1:].to(torch.float32)


def th_mgs_qr(U):
    dh, r = U.shape
    Q = torch.zeros((dh, r), dtype=torch.float32)
    R = torch.zeros((r, r), dtype=torch.float32)
    for j in range(r):
        v = U[:, j].clone()
        if float(v.abs().max()) == 0.0:
            continue
        for i in range(j):
            rij = torch.sum(Q[:, i] * v).to(torch.float32)
            R[i, j] = rij
            v = v - rij * Q[:, i]
        n = torch.sqrt(torch.sum(v * v)).to(torch.float32)
        R[j, j] = n
        if float(n) > 1e-12:
            Q[:, j] = v / n
        else:
            R[j, j] = 0.0
    return Q, R


def th_dense_run(q, k, v, wb, wa, store="f32"):
    T, D = q.shape
    H = wb.shape[1]
    dh = D // H
    qh = q.reshape(T, H, dh)
    kh = k.reshape(T, H, dh)
    vh = v.reshape(T, H, dh)
    S = torch.zeros((H, dh, dh), dtype=torch.float32)
    outs = torch.zeros((T, H, dh), dtype=torch.float32)
    eps = 1e-12
    for t in range(T):
        for h in range(H):
            qr, kr, vr = qh[t, h], kh[t, h], vh[t, h]
            nq = torch.sqrt(torch.sum(qr * qr)).item()
            nk = torch.sqrt(torch.sum(kr * kr)).item()
            nq = max(nq, eps)
            nk = max(nk, eps)
            qhat = qr * ((1.0 / math.sqrt(dh)) / nq)
            khat = kr * (1.0 / nk)
            beta = th_sigmoid(wb[t, h])
            alpha = th_sigmoid(wa[t, h])
            Sd = S[h] * alpha
            err = vr - khat @ Sd
            Sd = Sd + (beta * khat)[:, None] * err[None, :]
            od = qhat @ Sd
            ms = torch.sum(od * od) / float(dh) + 1e-6
            outs[t, h] = od / torch.sqrt(ms)
            if store == "i8":
                Sd = th_q_int8_head(Sd)
            S[h] = Sd
    return outs.reshape(T, D), S


def th_rebasis_run(q, k, v, wb, wa, r, i8=False):
    T, D = q.shape
    H = wb.shape[1]
    dh = D // H
    qh = q.reshape(T, H, dh)
    kh = k.reshape(T, H, dh)
    vh = v.reshape(T, H, dh)
    U = torch.zeros((H, dh, r), dtype=torch.float32)
    M = torch.zeros((H, r, dh), dtype=torch.float32)
    outs = torch.zeros((T, H, dh), dtype=torch.float32)
    eps = 1e-12
    for t in range(T):
        for h in range(H):
            qr, kr, vr = qh[t, h], kh[t, h], vh[t, h]
            nq = max(torch.sqrt(torch.sum(qr * qr)).item(), eps)
            nk = max(torch.sqrt(torch.sum(kr * kr)).item(), eps)
            qhat = qr * ((1.0 / math.sqrt(dh)) / nq)
            khat = kr * (1.0 / nk)
            beta = th_sigmoid(wb[t, h])
            alpha = th_sigmoid(wa[t, h])
            rc = min(t, r)
            Uh, Mh = U[h], M[h]
            if rc > 0:
                c = khat @ Uh[:, :rc]
                pred = c @ Mh[:rc]
                delta = beta * (vr - alpha * pred)
                resid = khat - Uh[:, :rc] @ c
            else:
                c = None
                delta = beta * vr
                resid = khat
            rho = torch.sqrt(torch.sum(resid * resid))
            u = resid / torch.clamp(rho, min=1e-12)
            Up = torch.zeros((dh, rc + 1), dtype=torch.float32)
            if rc > 0:
                Up[:, :rc] = Uh[:, :rc]
            Up[:, rc] = u
            Mp = torch.zeros((rc + 1, dh), dtype=torch.float32)
            if rc > 0:
                Mp[:rc] = alpha * Mh[:rc] + torch.outer(c, delta)
            Mp[rc] = rho * delta
            a = qhat @ Up
            o = a @ Mp
            ms = torch.sum(o * o) / float(dh) + 1e-6
            outs[t, h] = o / torch.sqrt(ms)
            if rc + 1 > r:
                G = Mp @ Mp.T
                evals, evecs = torch.linalg.eigh(G.to(torch.float64))
                wvec = evecs[:, 0].to(torch.float32)
                Q = th_householder_q(wvec.to(torch.float64))
                Unew = (Up @ Q).to(torch.float32)
                Mnew = (Q.T @ Mp).to(torch.float32)
            else:
                Unew = torch.zeros((dh, r), dtype=torch.float32)
                Mnew = torch.zeros((r, dh), dtype=torch.float32)
                Unew[:, :rc + 1] = Up
                Mnew[:rc + 1] = Mp
            if i8:
                Udq = th_q_int8_head(Unew)
                Mdq = th_q_int8_head(Mnew)
                Qm, Rm = th_mgs_qr(Udq)
                Mnew = (Rm @ Mdq).to(torch.float32)
                Unew = Qm
            U[h] = Unew
            M[h] = Mnew
    return outs.reshape(T, D), U, M


# ======================================================================================
# metrics + reference tables
# ======================================================================================
def relsq(a, b):
    return float(np.sum((a - b) ** 2, dtype=np.float32) / np.sum(b * b, dtype=np.float32))


def maxdiff(a, b):
    return float(np.max(np.abs(a - b)))


def orth_max(U):
    H, dh, r = U.shape
    mx = 0.0
    for h in range(H):
        G = U[h].T @ U[h]
        mx = max(mx, float(np.max(np.abs(G - np.eye(r, dtype=np.float32)))))
    return mx


def build_refs(engine):
    """engine: 'numpy' or 'torch'. Returns {printed key: reference value}."""
    if engine == "numpy":
        rand = np_rand
        dense = np_dense_run
        rebasis = np_rebasis_run
    else:
        def rand(shape, seed, scale):
            n = np_rand(shape, seed, scale)
            return torch.tensor(n.tolist(), dtype=torch.float32).reshape(*shape)
        dense = th_dense_run
        rebasis = th_rebasis_run

    def state_of(U, M):
        if engine == "numpy":
            return np.einsum("hij,hjl->hil", U, M).astype(np.float32)
        return torch.einsum("hij,hjl->hil", U, M).to(torch.float32)

    def as_np(x):
        return x.numpy() if engine == "torch" else x

    out = {}
    l1 = {}

    # ---- fixture M: T=64, D=64, H=4, seeds 2101..2105 ----
    T, D, H = 64, 64, 4
    q, k, v = rand((T, D), 2101, 0.4), rand((T, D), 2102, 0.4), rand((T, D), 2103, 0.4)
    wb, wa = rand((T, H), 2104, 0.5), rand((T, H), 2105, 0.5)
    sc, Sd0 = dense(q, k, v, wb, wa, "f32")
    Sd_flat = as_np(Sd0).reshape(H, -1)
    l1["M"] = float(np.sum(np.abs(as_np(sc))))
    out["M_SCAN_SUM"] = float(np.sum(as_np(sc)))
    out["M_SCAN_FINAL_STATE_SUM"] = float(np.sum(Sd_flat))

    o8, S8 = dense(q, k, v, wb, wa, "i8")
    out["M_I8SCAN_REL_L2_SQ"] = relsq(as_np(o8), as_np(sc))
    out["M_I8SCAN_SUM"] = float(np.sum(as_np(o8)))
    out["M_I8SCAN_STATE_REL"] = relsq(as_np(S8).reshape(H, -1), Sd_flat)

    for tag, r, i8 in [("R4F32", 4, False), ("R4I8", 4, True), ("R2I8", 2, True),
                       ("R8I8", 8, True), ("R16F32", 16, False), ("R16I8", 16, True)]:
        o, U, M = rebasis(q, k, v, wb, wa, r, i8)
        on = as_np(o)
        out[f"M_{tag}_REL_L2_SQ"] = relsq(on, as_np(sc))
        out[f"M_{tag}_SUM"] = float(np.sum(on))
        if tag in ("R4F32", "R4I8", "R2I8"):
            out[f"M_{tag}_STATE_REL"] = relsq(as_np(state_of(U, M)).reshape(H, -1), Sd_flat)
        if tag in ("R4F32", "R4I8"):
            out[f"M_{tag}_MAXDIFF"] = maxdiff(on, as_np(sc))
            out[f"M_{tag}_ORTH_MAX"] = orth_max(as_np(U))

    # ---- fixture D32: T=32, D=64, H=2, seeds 2201..2205 ----
    T, D, H = 32, 64, 2
    q, k, v = rand((T, D), 2201, 0.4), rand((T, D), 2202, 0.4), rand((T, D), 2203, 0.4)
    wb, wa = rand((T, H), 2204, 0.5), rand((T, H), 2205, 0.5)
    sc, Sd0 = dense(q, k, v, wb, wa, "f32")
    Sd_flat = as_np(Sd0).reshape(H, -1)
    l1["D32"] = float(np.sum(np.abs(as_np(sc))))
    out["D32_SCAN_SUM"] = float(np.sum(as_np(sc)))

    o8, S8 = dense(q, k, v, wb, wa, "i8")
    out["D32_I8SCAN_REL_L2_SQ"] = relsq(as_np(o8), as_np(sc))
    out["D32_I8SCAN_STATE_REL"] = relsq(as_np(S8).reshape(H, -1), Sd_flat)

    for tag, r, i8 in [("R4F32", 4, False), ("R4I8", 4, True), ("R2I8", 2, True)]:
        o, U, M = rebasis(q, k, v, wb, wa, r, i8)
        on = as_np(o)
        out[f"D32_{tag}_REL_L2_SQ"] = relsq(on, as_np(sc))
        out[f"D32_{tag}_SUM"] = float(np.sum(on))
        if tag in ("R4F32", "R4I8"):
            out[f"D32_{tag}_STATE_REL"] = relsq(as_np(state_of(U, M)).reshape(H, -1), Sd_flat)
            out[f"D32_{tag}_ORTH_MAX"] = orth_max(as_np(U))
    return out, l1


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
    src = ROOT / "tests" / "test_v111_ops.krn"

    with tempfile.TemporaryDirectory(prefix="kerna-v111-parity-") as td:
        binp = Path(td) / "test_v111_ops"
        p = subprocess.run([args.kernac, "build", str(src), "-o", str(binp)], capture_output=True,
                           text=True, env=env)
        if p.returncode != 0:
            print(p.stderr)
            return 2
        r = subprocess.run([str(binp)], capture_output=True, text=True, env=env, timeout=900)
        kv = v14.parse_kv(r.stdout)
        if r.returncode != 0 or not kv:
            print(r.stdout[-2000:], r.stderr[-2000:])
            return 2

    rows = []
    engines = []
    if np is not None:
        engines.append("numpy")
    if torch is not None:
        engines.append("torch")

    for engine in engines:
        refs, l1 = build_refs(engine)
        for key, ref in refs.items():
            if key not in kv:
                rows.append({"metric": key, "engine": engine, "kerna": None, "ref": ref,
                             "abs_diff": float("inf"), "tol": 0.0, "pass": False})
                continue
            kerna = float(kv[key])
            ad = abs(kerna - ref)
            if key.endswith("_ORTH_MAX"):
                tol = 1e-5
            elif key.endswith("_STATE_REL"):
                tol = 1e-4
            elif key.endswith("_REL_L2_SQ"):
                tol = 5e-5
            elif key.endswith("_MAXDIFF"):
                tol = 2e-3
            elif key.endswith("_FINAL_STATE_SUM") or key in ("M_SCAN_SUM", "D32_SCAN_SUM", "M_I8SCAN_SUM"):
                tol = 2e-4
            else:  # ReBasis output sums: cancellation-sensitive to int8 boundary flips
                scale = l1["M"] if key.startswith("M_") else l1["D32"]
                tol = 5e-4 * scale
            rows.append({"metric": key, "engine": engine, "kerna": kerna, "ref": ref,
                         "abs_diff": ad, "tol": tol, "pass": ad <= tol})

    ok = all(x["pass"] for x in rows)
    n = len(rows)
    worst = max((x["abs_diff"] for x in rows), default=0.0)
    print(f"engines: numpy={'yes' if np is not None else 'no'}, torch={'yes' if torch is not None else 'no'} "
          f"| threads={args.threads}")
    print(f"\n{'metric':<28} {'engine':>7} {'Kerna':>15} {'reference':>15} {'abs_diff':>11} {'tol':>9}  result")
    for x in rows:
        if x["kerna"] is None:
            print(f"{x['metric']:<28} {x['engine']:>7} {'MISSING':>15} {x['ref']:>15.7g} "
                  f"{'inf':>11} {x['tol']:>9.1e}  FAIL")
            continue
        print(f"{x['metric']:<28} {x['engine']:>7} {x['kerna']:>15.7g} {x['ref']:>15.7g} "
              f"{x['abs_diff']:>11.3e} {x['tol']:>9.1e}  {'PASS' if x['pass'] else 'FAIL'}")
    print(f"\nparity: {sum(x['pass'] for x in rows)}/{n} pass, max abs diff {worst:.3e}")
    print("V111_PARITY_PASS" if ok else "V111_PARITY_FAIL")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "passed": ok, "rows": rows, "numpy_available": np is not None,
            "torch_available": torch is not None,
            "note": ("NumPy reference uses the same float64 cyclic Jacobi + Householder "
                     "complement as the C kernel; the PyTorch reference uses torch.linalg.eigh "
                     "as an independent eigensolver. int8 code flips at rounding boundaries "
                     "move relative metrics by ~1e-5 and output sums by ~0.02% of L1 scale."),
        }, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
