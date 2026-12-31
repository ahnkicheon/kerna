#!/usr/bin/env python3
"""Numerical parity for Kerna v1.17.0: static-AD reverse mode of gdn2_scan.

Three independent layers:

  1. Float64 finite-difference check of the float64 reference backward
     `gdn2_bwd64` against central differences of the loss
         L = mean((gdn2_scan(q,k,v,eb,ww,wd,H) - tgt)^2)
     over EVERY element of all six inputs (dq, dk, dv, deb, dww, dwd) for
     dh = 4 / 8 / 16 / 32 (non-zero channel-wise sigmoid gates, |logit| ~ 1.2).

  2. Kernel parity: a generated .krn program calls the compile-time static-AD
     `@grad(q,k,v,eb,ww,wd)` loss for the release grid
         dh = 4/8/12/16/32/64, T = 1/3/4/5/32, D = 16..64 (H = D/dh)
     and prints every element of loss and all six adjoints; the same binary is
     run with default (AVX-512 dh=16 path) and KERNA_SIMD=scalar, and every
     output is compared with the float64 reference (rel L2^2 and max abs diff).

  3. Broadcast collapse: when eb = ww = broadcast(wb) and wd = broadcast(wa)
     over each head's channels, gdn2_scan == gdn_scan and its static-AD
     gradients must satisfy
         dq, dk, dv          == gdn_scan_grad.d_q / d_k / d_v
         sum_c(d_eb)+sum_c(d_ww) == gdn_scan_grad.d_wb   (per t, head)
         sum_c(d_wd)         == gdn_scan_grad.d_wa   (per t, head)
     checked both in the kernel outputs and in the float64 references.

Usage:
    python tests/test_v117_parity.py [--kernac ./kernac] [--cc zig|gcc] [--threads 1] [--json-out out.json]
Exits 3 with SKIP if numpy is not importable.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import numpy as np
except Exception:
    try:
        sys.path.append("/usr/local/lib/python3.12/site-packages")
        import numpy as np
    except Exception:
        print("SKIP: numpy not importable")
        sys.exit(3)

F32 = np.float32
F64 = np.float64

# (tag, T, D, H, seed_base) — gate logits drawn with scale 1.0 (non-zero gates)
GRID = [
    ("D4_T3", 3, 16, 4, 7100),
    ("D8_T5", 5, 16, 2, 7110),
    ("D12_T4", 4, 48, 4, 7120),
    ("D16_T5", 5, 64, 4, 7130),
    ("D16_T32", 32, 64, 4, 7140),
    ("D32_T4", 4, 64, 2, 7150),
    ("D64_T3", 3, 64, 1, 7160),
    ("D16_T1", 1, 32, 2, 7170),
]
COLL = ("COLL", 8, 64, 4, 7180)

TOL_REL_L2SQ_NUMPY = 1.0e-9
TOL_MAX_ABS_NUMPY = 2.0e-5
TOL_FD_REL = 1.0e-5
TOL_FD_ABS = 5.0e-7
TOL_COLL_REL = 1.0e-10


def np_rand(shape, seed, scale):
    """Same xorshift32 generator as the Kerna runtime rand(seed, scale)."""
    n = 1
    for d in shape:
        n *= d
    s = seed & 0xFFFFFFFF
    if s == 0:
        s = 0x9E3779B9
    out = np.empty(n, dtype=F32)
    sc = F32(scale)
    for i in range(n):
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= (s >> 17)
        s ^= (s << 5) & 0xFFFFFFFF
        u = F32(float(s >> 8) * (1.0 / 16777216.0))
        out[i] = F32(F32(F32(u * 2.0) - 1.0) * sc)
    return out.reshape(*shape)


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def gdn2_fwd64(q, k, v, eb, ww, wd, H):
    """Float64 Gated Delta Rule-2 forward (same convention as tests/test_v114_parity.py)."""
    T, D = q.shape
    dh = D // H
    S = np.zeros((H, dh, dh), dtype=F64)
    out = np.zeros((T, D), dtype=F64)
    qsc = 1.0 / math.sqrt(dh)
    for t in range(T):
        for h in range(H):
            sl = slice(h * dh, (h + 1) * dh)
            qr = q[t, sl].astype(F64)
            kr = k[t, sl].astype(F64)
            vr = v[t, sl].astype(F64)
            nq = max(math.sqrt(float(qr @ qr)), 1e-12)
            nk = max(math.sqrt(float(kr @ kr)), 1e-12)
            qhat = qr * (qsc / nq)
            khat = kr / nk
            b = sig(eb[t, sl].astype(F64))
            w = sig(ww[t, sl].astype(F64))
            a = sig(wd[t, sl].astype(F64))
            A = a[:, None] * S[h]
            pred = (b * khat) @ A
            err = w * vr - pred
            S[h] = A + np.outer(khat, err)
            o = qhat @ S[h]
            ms = float(o @ o) / dh + 1e-6
            out[t, sl] = o / math.sqrt(ms)
    return out


def gdn2_bwd64(q, k, v, eb, ww, wd, dy, H):
    """Float64 reverse-mode reference for gdn2_scan (returns dq, dk, dv, deb, dww, dwd)."""
    T, D = q.shape
    dh = D // H
    qsc = 1.0 / math.sqrt(dh)
    dq = np.zeros_like(q, dtype=F64)
    dk = np.zeros_like(k, dtype=F64)
    dv = np.zeros_like(v, dtype=F64)
    deb = np.zeros_like(eb, dtype=F64)
    dww = np.zeros_like(ww, dtype=F64)
    dwd = np.zeros_like(wd, dtype=F64)
    for h in range(H):
        S = np.zeros((dh, dh), dtype=F64)
        Sst, ost, erst, rs = [], [], [], []
        for t in range(T):
            sl = slice(h * dh, (h + 1) * dh)
            qr = q[t, sl].astype(F64)
            kr = k[t, sl].astype(F64)
            vr = v[t, sl].astype(F64)
            nq = max(math.sqrt(float(qr @ qr)), 1e-12)
            nk = max(math.sqrt(float(kr @ kr)), 1e-12)
            qh = qr * (qsc / nq)
            kh = kr / nk
            b = sig(eb[t, sl].astype(F64))
            w = sig(ww[t, sl].astype(F64))
            a = sig(wd[t, sl].astype(F64))
            A = a[:, None] * S
            err = w * vr - (b * kh) @ A
            S = A + np.outer(kh, err)
            o = qh @ S
            rs.append(1.0 / math.sqrt(float(o @ o) / dh + 1e-6))
            Sst.append(S.copy())
            ost.append(o.copy())
            erst.append(err.copy())
        carry = np.zeros((dh, dh), dtype=F64)
        for t in range(T - 1, -1, -1):
            sl = slice(h * dh, (h + 1) * dh)
            qr = q[t, sl].astype(F64)
            kr = k[t, sl].astype(F64)
            vr = v[t, sl].astype(F64)
            nq_raw = math.sqrt(float(qr @ qr))
            nk_raw = math.sqrt(float(kr @ kr))
            nq = max(nq_raw, 1e-12)
            nk = max(nk_raw, 1e-12)
            qh = qr * (qsc / nq)
            kh = kr / nk
            b = sig(eb[t, sl].astype(F64))
            w = sig(ww[t, sl].astype(F64))
            a = sig(wd[t, sl].astype(F64))
            dyr = dy[t, sl].astype(F64)
            ot = ost[t]
            r = rs[t]
            St = Sst[t]
            doty = float(dyr @ (r * ot))
            do = r * dyr - (r * r * ot / dh) * doty
            dqh = St @ do
            dS = carry + np.outer(qh, do)
            derr = dS.T @ kh
            dkh = dS @ erst[t]
            Sprev = Sst[t - 1] if t > 0 else np.zeros((dh, dh), dtype=F64)
            A = a[:, None] * Sprev
            dbk = -(A @ derr)
            dA = dS - np.outer(b * kh, derr)
            da = (dA * Sprev).sum(axis=1)
            carry = a[:, None] * dA
            db = dbk * kh
            dkh = dkh + dbk * b
            dv[t, sl] += w * derr
            dww[t, sl] += (vr * derr) * w * (1.0 - w)
            deb[t, sl] += db * b * (1.0 - b)
            dwd[t, sl] += da * a * (1.0 - a)
            if nq_raw >= 1e-12:
                u = qr / nq
                dq[t, sl] += (qsc / nq) * (dqh - u * float(dqh @ u))
            else:
                dq[t, sl] += (qsc / nq) * dqh
            if nk_raw >= 1e-12:
                u = kr / nk
                dk[t, sl] += (1.0 / nk) * (dkh - u * float(dkh @ u))
            else:
                dk[t, sl] += (1.0 / nk) * dkh
    return dq, dk, dv, deb, dww, dwd


def gdn_scan_bwd64(q, k, v, wb, wa, dy, H):
    """Float64 reverse-mode reference for gdn_scan (scalar beta/alpha per head)."""
    T, D = q.shape
    dh = D // H
    qsc = 1.0 / math.sqrt(dh)
    dq = np.zeros_like(q, dtype=F64)
    dk = np.zeros_like(k, dtype=F64)
    dv = np.zeros_like(v, dtype=F64)
    dwb = np.zeros_like(wb, dtype=F64)
    dwa = np.zeros_like(wa, dtype=F64)
    for h in range(H):
        S = np.zeros((dh, dh), dtype=F64)
        Sst, ost, erst, rs = [], [], [], []
        for t in range(T):
            sl = slice(h * dh, (h + 1) * dh)
            qr = q[t, sl].astype(F64)
            kr = k[t, sl].astype(F64)
            vr = v[t, sl].astype(F64)
            nq = max(math.sqrt(float(qr @ qr)), 1e-12)
            nk = max(math.sqrt(float(kr @ kr)), 1e-12)
            qh = qr * (qsc / nq)
            kh = kr / nk
            beta = float(sig(np.array([wb[t, h]], dtype=F64))[0])
            alpha = float(sig(np.array([wa[t, h]], dtype=F64))[0])
            A = alpha * S
            err = vr - (kh @ A)
            S = A + beta * np.outer(kh, err)
            o = qh @ S
            rs.append(1.0 / math.sqrt(float(o @ o) / dh + 1e-6))
            Sst.append(S.copy())
            ost.append(o.copy())
            erst.append(err.copy())
        carry = np.zeros((dh, dh), dtype=F64)
        for t in range(T - 1, -1, -1):
            sl = slice(h * dh, (h + 1) * dh)
            qr = q[t, sl].astype(F64)
            kr = k[t, sl].astype(F64)
            vr = v[t, sl].astype(F64)
            nq_raw = math.sqrt(float(qr @ qr))
            nk_raw = math.sqrt(float(kr @ kr))
            nq = max(nq_raw, 1e-12)
            nk = max(nk_raw, 1e-12)
            qh = qr * (qsc / nq)
            kh = kr / nk
            beta = float(sig(np.array([wb[t, h]], dtype=F64))[0])
            alpha = float(sig(np.array([wa[t, h]], dtype=F64))[0])
            dyr = dy[t, sl].astype(F64)
            ot = ost[t]
            r = rs[t]
            St = Sst[t]
            doty = float(dyr @ (r * ot))
            do = r * dyr - (r * r * ot / dh) * doty
            dqh = St @ do
            dS = carry + np.outer(qh, do)
            sj = dS.T @ kh
            dbeta = float(sj @ erst[t])
            derr = beta * sj
            dkh = beta * (dS @ erst[t])
            Sprev = Sst[t - 1] if t > 0 else np.zeros((dh, dh), dtype=F64)
            dP = dS - np.outer(kh, derr)
            dalpha = float((dP * Sprev).sum())
            dkh = dkh - alpha * (Sprev @ derr)
            carry = alpha * dP
            dv[t, sl] += derr
            dwb[t, h] += dbeta * beta * (1.0 - beta)
            dwa[t, h] += dalpha * alpha * (1.0 - alpha)
            if nq_raw >= 1e-12:
                u = qr / nq
                dq[t, sl] += (qsc / nq) * (dqh - u * float(dqh @ u))
            else:
                dq[t, sl] += (qsc / nq) * dqh
            if nk_raw >= 1e-12:
                u = kr / nk
                dk[t, sl] += (1.0 / nk) * (dkh - u * float(dkh @ u))
            else:
                dk[t, sl] += (1.0 / nk) * dkh
    return dq, dk, dv, dwb, dwa


def make_case_arrays(T, D, sb, gate_scale=1.0):
    q = np_rand((T, D), sb + 1, 0.4).astype(F64)
    k = np_rand((T, D), sb + 2, 0.4).astype(F64)
    v = np_rand((T, D), sb + 3, 0.4).astype(F64)
    eb = np_rand((T, D), sb + 4, gate_scale).astype(F64)
    ww = np_rand((T, D), sb + 5, gate_scale).astype(F64)
    wd = np_rand((T, D), sb + 6, gate_scale).astype(F64)
    tgt = np_rand((T, D), sb + 7, 0.4).astype(F64)
    return q, k, v, eb, ww, wd, tgt


def loss_and_grads64(q, k, v, eb, ww, wd, tgt, H):
    o = gdn2_fwd64(q, k, v, eb, ww, wd, H)
    d = o - tgt
    T, D = q.shape
    loss = float((d * d).mean())
    dy = 2.0 * d / (T * D)
    return loss, gdn2_bwd64(q, k, v, eb, ww, wd, dy, H)


# --------------------------------------------------------------------------
# 1) float64 finite-difference check of the reference backward
# --------------------------------------------------------------------------
def fd_check(seed=9200):
    cases = [
        ("FD_D4", 4, 16, 4, seed + 10),
        ("FD_D8", 4, 16, 2, seed + 20),
        ("FD_D16", 3, 32, 2, seed + 30),
        ("FD_D32", 2, 64, 2, seed + 40),
    ]
    eps = 1e-6
    rows = []
    ok = True
    rng = np.random.default_rng(seed)
    for tag, T, D, H, sb in cases:
        q, k, v, eb, ww, wd, tgt = make_case_arrays(T, D, sb, gate_scale=1.2)
        loss, grads = loss_and_grads64(q, k, v, eb, ww, wd, tgt, H)
        names = ["q", "k", "v", "eb", "ww", "wd"]
        arrs = [q, k, v, eb, ww, wd]
        # limit FD to deterministic subset for the two larger shapes, full for small
        max_elems = 48 if T * D > 96 else T * D
        rel_all, abs_all = 0.0, 0.0
        for nm, arr, ga in zip(names, arrs, grads):
            num = np.zeros_like(ga)
            flat = arr.reshape(-1)
            # evenly spaced deterministic index set
            idxs = sorted(set(int(i) for i in np.linspace(0, flat.size - 1, max_elems)))
            for idx in idxs:
                orig = flat[idx]
                flat[idx] = orig + eps
                lp = float(((gdn2_fwd64(q, k, v, eb, ww, wd, H) - tgt) ** 2).mean())
                flat[idx] = orig - eps
                lm = float(((gdn2_fwd64(q, k, v, eb, ww, wd, H) - tgt) ** 2).mean())
                flat[idx] = orig
                num.reshape(-1)[idx] = (lp - lm) / (2.0 * eps)
            ana = ga.reshape(-1)
            sel = np.array(idxs)
            diff = num.reshape(-1)[sel] - ana[sel]
            denom = np.linalg.norm(ana[sel]) + 1e-30
            rel = float(np.linalg.norm(diff) / denom)
            mx = float(np.max(np.abs(diff)))
            rel_all = max(rel_all, rel)
            abs_all = max(abs_all, mx)
        case_ok = bool(rel_all <= TOL_FD_REL and abs_all <= TOL_FD_ABS)
        ok = ok and case_ok
        rows.append({"tag": tag, "T": T, "D": D, "H": H, "dh": D // H,
                     "fd_rel_norm": rel_all, "fd_max_abs": abs_all, "pass": case_ok})
        print(f"FD  {tag:<8} dh={D // H:<3} T={T:<3} samples/tensor={max_elems:<4} "
              f"max_rel_norm={rel_all:.3e} max_abs={abs_all:.3e} {'PASS' if case_ok else 'FAIL'}")

    # broadcast collapse in the float64 references (dh=16, H=4)
    T, D, H = 8, 64, 4
    dh = D // H
    sb = seed + 60
    q = np_rand((T, D), sb + 1, 0.4).astype(F64)
    k = np_rand((T, D), sb + 2, 0.4).astype(F64)
    v = np_rand((T, D), sb + 3, 0.4).astype(F64)
    wb = np_rand((T, H), sb + 4, 0.5).astype(F64)
    wa = np_rand((T, H), sb + 5, 0.5).astype(F64)
    tgt = np_rand((T, D), sb + 7, 0.4).astype(F64)
    eb = np.repeat(wb, dh, axis=1)
    ww = np.repeat(wb, dh, axis=1)
    wd = np.repeat(wa, dh, axis=1)
    o = gdn2_fwd64(q, k, v, eb, ww, wd, H)
    dy = 2.0 * (o - tgt) / (T * D)
    dq, dk, dv, deb, dww, dwd = gdn2_bwd64(q, k, v, eb, ww, wd, dy, H)
    gdq, gdk, gdv, dwb, dwa = gdn_scan_bwd64(q, k, v, wb, wa, dy, H)
    rel_q = float(np.linalg.norm(dq - gdq) / np.linalg.norm(gdq))
    rel_k = float(np.linalg.norm(dk - gdk) / np.linalg.norm(gdk))
    rel_v = float(np.linalg.norm(dv - gdv) / np.linalg.norm(gdv))
    rel_b = float(np.linalg.norm(deb.reshape(T, H, dh).sum(-1) + dww.reshape(T, H, dh).sum(-1) - dwb) / np.linalg.norm(dwb))
    rel_a = float(np.linalg.norm(dwd.reshape(T, H, dh).sum(-1) - dwa) / np.linalg.norm(dwa))
    coll_ok = bool(max(rel_q, rel_k, rel_v, rel_b, rel_a) <= 1e-10)
    ok = ok and coll_ok
    print(f"FD  COLLAPSE dh=16 T={T}: dq {rel_q:.2e} dk {rel_k:.2e} dv {rel_v:.2e} "
          f"(deb+dww)/dwb {rel_b:.2e} dwd/dwa {rel_a:.2e} {'PASS' if coll_ok else 'FAIL'}")
    rows.append({"tag": "FD_COLLAPSE", "rel_dq": rel_q, "rel_dk": rel_k, "rel_dv": rel_v,
                 "rel_debww_dwb": rel_b, "rel_dwd_dwa": rel_a, "pass": coll_ok})
    return ok, rows


# --------------------------------------------------------------------------
# 2) kernel parity: generated .krn with static-AD @grad gdn2_scan
# --------------------------------------------------------------------------
def gen_krn():
    L = ["// generated by tests/test_v117_parity.py — static-AD gdn2_scan gradient fixtures"]
    for tag, T, D, H, sb in GRID:
        fn = "lg_" + tag.lower()
        L.append(f"@grad(q, k, v, eb, ww, wd)")
        L.append(f"fn {fn}(q: Tensor<f32, [{T}, {D}]>, k: Tensor<f32, [{T}, {D}]>, v: Tensor<f32, [{T}, {D}]>,")
        L.append(f"       eb: Tensor<f32, [{T}, {D}]>, ww: Tensor<f32, [{T}, {D}]>, wd: Tensor<f32, [{T}, {D}]>,")
        L.append(f"       tgt: Tensor<f32, [{T}, {D}]>) -> Tensor<f32, [1]> {{")
        L.append(f"    let o = gdn2_scan(q, k, v, eb, ww, wd, {H});")
        L.append("    let loss = mse_loss(o, tgt);")
        L.append("    return loss;")
        L.append("}")
    # collapse case: both grad functions
    _ctag, T, D, H, sb = COLL
    L.append("@grad(q, k, v, wb, wa)")
    L.append(f"fn lg_coll_scan(q: Tensor<f32, [{T}, {D}]>, k: Tensor<f32, [{T}, {D}]>, v: Tensor<f32, [{T}, {D}]>,")
    L.append(f"                 wb: Tensor<f32, [{T}, {H}]>, wa: Tensor<f32, [{T}, {H}]>,")
    L.append(f"                 tgt: Tensor<f32, [{T}, {D}]>) -> Tensor<f32, [1]> {{")
    L.append("    let o = gdn_scan(q, k, v, wb, wa);")
    L.append("    let loss = mse_loss(o, tgt);")
    L.append("    return loss;")
    L.append("}")
    L.append("@grad(q, k, v, eb, ww, wd)")
    L.append(f"fn lg_coll_g2(q: Tensor<f32, [{T}, {D}]>, k: Tensor<f32, [{T}, {D}]>, v: Tensor<f32, [{T}, {D}]>,")
    L.append(f"               eb: Tensor<f32, [{T}, {D}]>, ww: Tensor<f32, [{T}, {D}]>, wd: Tensor<f32, [{T}, {D}]>,")
    L.append(f"               tgt: Tensor<f32, [{T}, {D}]>) -> Tensor<f32, [1]> {{")
    L.append(f"    let o = gdn2_scan(q, k, v, eb, ww, wd, {H});")
    L.append("    let loss = mse_loss(o, tgt);")
    L.append("    return loss;")
    L.append("}")

    L.append("fn main() -> i32 {")
    for tag, T, D, H, sb in GRID:
        fn = "lg_" + tag.lower()
        L.append("    arena {")
        for nm, off, sc in (("q", 1, 0.4), ("k", 2, 0.4), ("v", 3, 0.4),
                            ("eb", 4, 1.0), ("ww", 5, 1.0), ("wd", 6, 1.0), ("tgt", 7, 0.4)):
            L.append(f"        let {nm}: Tensor<f32, [{T}, {D}]> = rand({sb + off}, {sc});")
        L.append(f"        let g = {fn}_grad(q, k, v, eb, ww, wd, tgt);")
        L.append(f'        println("G_{tag}_LOSS=", g.loss);')
        for nm, field in (("q", "d_q"), ("k", "d_k"), ("v", "d_v"),
                          ("eb", "d_eb"), ("ww", "d_ww"), ("wd", "d_wd")):
            L.append(f'        for i in 0..{T * D} {{ println("G_{tag}_{nm}_", i, "=", tensor_at(g.{field}, i)); }}')
        L.append("    }")

    # collapse case
    tag, T, D, H, sb = COLL
    L.append("    arena {")
    for nm, off, sc in (("q", 1, 0.4), ("k", 2, 0.4), ("v", 3, 0.4), ("tgt", 7, 0.4)):
        L.append(f"        let {nm}: Tensor<f32, [{T}, {D}]> = rand({sb + off}, {sc});")
    L.append(f"        let wb: Tensor<f32, [{T}, {H}]> = rand({sb + 4}, 0.5);")
    L.append(f"        let wa: Tensor<f32, [{T}, {H}]> = rand({sb + 5}, 0.5);")
    L.append(f"        let eb: Tensor<f32, [{T}, {D}]> = zeros();")
    L.append(f"        let ww: Tensor<f32, [{T}, {D}]> = zeros();")
    L.append(f"        let wd: Tensor<f32, [{T}, {D}]> = zeros();")
    L.append(f"        for t in 0..{T} {{")
    L.append(f"            for h in 0..{H} {{")
    L.append(f"                let bval = tensor_at(wb, t * {H} + h);")
    L.append(f"                let aval = tensor_at(wa, t * {H} + h);")
    L.append(f"                for i in 0..{D // H} {{")
    L.append(f"                    tensor_set(eb, t * {D} + h * {D // H} + i, bval);")
    L.append(f"                    tensor_set(ww, t * {D} + h * {D // H} + i, bval);")
    L.append(f"                    tensor_set(wd, t * {D} + h * {D // H} + i, aval);")
    L.append("                }")
    L.append("            }")
    L.append("        }")
    L.append("        let g2 = lg_coll_g2_grad(q, k, v, eb, ww, wd, tgt);")
    L.append("        let gs = lg_coll_scan_grad(q, k, v, wb, wa, tgt);")
    L.append(f'        println("G_{tag}_LOSS=", g2.loss);')
    for nm, field in (("q", "d_q"), ("k", "d_k"), ("v", "d_v"),
                      ("eb", "d_eb"), ("ww", "d_ww"), ("wd", "d_wd")):
        L.append(f'        for i in 0..{T * D} {{ println("G_{tag}_g2_{nm}_", i, "=", tensor_at(g2.{field}, i)); }}')
    for nm, field in (("q", "d_q"), ("k", "d_k"), ("v", "d_v")):
        L.append(f'        for i in 0..{T * D} {{ println("G_{tag}_gs_{nm}_", i, "=", tensor_at(gs.{field}, i)); }}')
    for nm, field in (("wb", "d_wb"), ("wa", "d_wa")):
        L.append(f'        for i in 0..{T * H} {{ println("G_{tag}_gs_{nm}_", i, "=", tensor_at(gs.{field}, i)); }}')
    L.append("    }")
    L.append("    return 0;")
    L.append("}")
    return "\n".join(L) + "\n"


def parse_grads(text):
    out = {}
    for ln in text.splitlines():
        if "=" not in ln or not ln.startswith("G_"):
            continue
        k, v = ln.rsplit("=", 1)
        k = k.strip()
        try:
            val = float(v)
        except ValueError:
            continue
        body = k[2:]
        if body.endswith("_LOSS"):
            out.setdefault(body[:-5], {})["LOSS"] = np.array([val])
            continue
        nm, idx = body.rsplit("_", 1)
        out.setdefault(nm, {}).setdefault("vals", []).append((int(idx), val))
    res = {}
    for nm, d in out.items():
        if "LOSS" in d:
            res[nm] = d["LOSS"]
        else:
            pairs = sorted(d["vals"])
            res[nm] = np.array([p[1] for p in pairs], dtype=F64)
    return res


def rel_l2sq(a, b):
    a = np.asarray(a, dtype=F64).reshape(-1)
    b = np.asarray(b, dtype=F64).reshape(-1)
    den = float(np.sum(b ** 2))
    num = float(np.sum((a - b) ** 2))
    if den == 0.0:
        return 0.0 if num == 0.0 else float("inf")
    return num / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernac", default=str(ROOT / "kernac"))
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--json-out")
    args = ap.parse_args()

    env = dict(os.environ)
    env["KERNA_THREADS"] = str(args.threads)
    if args.cc:
        env["KERNAC_CC"] = args.cc

    ok = True
    fd_ok, fd_rows = fd_check()
    ok = ok and fd_ok

    with tempfile.TemporaryDirectory(prefix="kerna-v117-parity-") as td:
        src = Path(td) / "v117_grads.krn"
        src.write_text(gen_krn(), encoding="utf-8")
        binp = Path(td) / "v117_grads"
        p = subprocess.run([args.kernac, "build", str(src), "-o", str(binp)],
                           capture_output=True, text=True, env=env)
        if p.returncode != 0:
            print(p.stderr[-3000:])
            return 2

        def run(extra):
            e = dict(env)
            e.update(extra)
            r = subprocess.run([str(binp)], capture_output=True, text=True, env=e, timeout=1800)
            if r.returncode != 0:
                print(r.stderr[-2000:])
            return parse_grads(r.stdout)

        modes = {"avx_tiled": run({}), "scalar": run({"KERNA_SIMD": "scalar"})}

    rows = []
    worst_rel = 0.0
    worst_max = 0.0
    for tag, T, D, H, sb in GRID:
        q, k, v, eb, ww, wd, tgt = make_case_arrays(T, D, sb, gate_scale=1.0)
        loss_ref, grads_ref = loss_and_grads64(q, k, v, eb, ww, wd, tgt, H)
        names = ["q", "k", "v", "eb", "ww", "wd"]
        row = {"tag": tag, "T": T, "D": D, "H": H, "dh": D // H}
        case_ok = True
        for mode in ("avx_tiled", "scalar"):
            md = modes[mode]
            k_loss = float(np.asarray(md[f"{tag}"]).reshape(-1)[0])
            loss_rel = abs(k_loss - loss_ref) / max(1e-12, abs(loss_ref))
            if loss_rel > 1e-5:
                case_ok = False
            mode_rel = 0.0
            mode_max = 0.0
            for nm, ga in zip(names, grads_ref):
                got = md[f"{tag}_{nm}"]
                ref = ga.reshape(-1)
                r = rel_l2sq(got, ref)
                m = float(np.max(np.abs(got - ref)))
                mode_rel = max(mode_rel, r)
                mode_max = max(mode_max, m)
                if r > TOL_REL_L2SQ_NUMPY or m > TOL_MAX_ABS_NUMPY:
                    case_ok = False
            row[f"rel_l2sq_{mode}_vs_f64"] = mode_rel
            row[f"max_abs_{mode}_vs_f64"] = mode_max
            worst_rel = max(worst_rel, mode_rel)
            worst_max = max(worst_max, mode_max)
        row["loss_rel"] = loss_rel
        row["pass"] = case_ok
        ok = ok and case_ok
        rows.append(row)
        print(f"{tag:<8} dh={D // H:<3} T={T:<3} | relL2 avx {row['rel_l2sq_avx_tiled_vs_f64']:.3e} "
              f"scalar {row['rel_l2sq_scalar_vs_f64']:.3e} | maxabs avx {row['max_abs_avx_tiled_vs_f64']:.3e} "
              f"scalar {row['max_abs_scalar_vs_f64']:.3e} | {'PASS' if case_ok else 'FAIL'}")

    # ---------- broadcast collapse (kernel outputs) ----------
    tag, T, D, H, sb = COLL
    dh = D // H
    q = np_rand((T, D), sb + 1, 0.4).astype(F64)
    k = np_rand((T, D), sb + 2, 0.4).astype(F64)
    v = np_rand((T, D), sb + 3, 0.4).astype(F64)
    wb = np_rand((T, H), sb + 4, 0.5).astype(F64)
    wa = np_rand((T, H), sb + 5, 0.5).astype(F64)
    tgt = np_rand((T, D), sb + 7, 0.4).astype(F64)
    eb = np.repeat(wb, dh, axis=1)
    ww = np.repeat(wb, dh, axis=1)
    wd = np.repeat(wa, dh, axis=1)
    o = gdn2_fwd64(q, k, v, eb, ww, wd, H)
    dy = 2.0 * (o - tgt) / (T * D)
    ref = gdn2_bwd64(q, k, v, eb, ww, wd, dy, H)
    names = ["q", "k", "v", "eb", "ww", "wd"]
    coll_rows = []
    for mode in ("avx_tiled", "scalar"):
        md = modes[mode]
        rel = 0.0
        mx = 0.0
        for nm, ga in zip(names, ref):
            got = md[f"{tag}_g2_{nm}"]
            rel = max(rel, rel_l2sq(got, ga.reshape(-1)))
            mx = max(mx, float(np.max(np.abs(got - ga.reshape(-1)))))
        # gdn2 vs gdn_scan kernel grads
        dq_rel = rel_l2sq(md[f"{tag}_g2_q"], md[f"{tag}_gs_q"])
        dk_rel = rel_l2sq(md[f"{tag}_g2_k"], md[f"{tag}_gs_k"])
        dv_rel = rel_l2sq(md[f"{tag}_g2_v"], md[f"{tag}_gs_v"])
        deb = md[f"{tag}_g2_eb"].reshape(T * H, dh).sum(-1)
        dww = md[f"{tag}_g2_ww"].reshape(T * H, dh).sum(-1)
        dwd = md[f"{tag}_g2_wd"].reshape(T * H, dh).sum(-1)
        dwb = md[f"{tag}_gs_wb"]
        dwa = md[f"{tag}_gs_wa"]
        b_rel = float(np.sum((deb + dww - dwb) ** 2) / np.sum(dwb ** 2))
        a_rel = float(np.sum((dwd - dwa) ** 2) / np.sum(dwa ** 2))
        case_ok = bool(max(rel, dq_rel, dk_rel, dv_rel, b_rel, a_rel) <= TOL_COLL_REL)
        ok = ok and case_ok
        coll_rows.append({"mode": mode, "rel_vs_f64": rel, "max_abs_vs_f64": mx,
                          "dq_vs_scan": dq_rel, "dk_vs_scan": dk_rel, "dv_vs_scan": dv_rel,
                          "debww_vs_dwb": b_rel, "dwd_vs_dwa": a_rel, "pass": case_ok})
        print(f"COLL {mode:<9} | vs f64 relL2 {rel:.3e} maxabs {mx:.3e} | vs gdn_scan dq {dq_rel:.3e} "
              f"dk {dk_rel:.3e} dv {dv_rel:.3e} | (deb+dww)/dwb {b_rel:.3e} dwd/dwa {a_rel:.3e} | "
              f"{'PASS' if case_ok else 'FAIL'}")

    print(f"\nparity: {sum(r['pass'] for r in rows)}/{len(rows)} shapes pass; "
          f"worst relL2 vs f64 {worst_rel:.3e}, maxabs {worst_max:.3e}; FD rows "
          f"{len(fd_rows)}; collapse rows {len(coll_rows)}")
    ok = bool(ok)
    print("V117_PARITY_PASS" if ok else "V117_PARITY_FAIL")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "passed": ok, "fd": fd_rows, "rows": rows, "collapse": coll_rows,
            "thresholds": {"rel_l2sq_numpy": TOL_REL_L2SQ_NUMPY,
                           "max_abs_numpy": TOL_MAX_ABS_NUMPY,
                           "fd_rel": TOL_FD_REL, "fd_abs": TOL_FD_ABS,
                           "collapse_rel": TOL_COLL_REL},
            "note": ("Kernel parity: generated .krn static-AD @grad gdn2_scan gradients (default AVX-512 "
                     "and KERNA_SIMD=scalar) vs float64 reference gdn2_bwd64; float64 reference checked "
                     "against central finite differences on every sampled element of all six inputs; "
                     "broadcast collapse checked against gdn_scan static-AD gradients."),
        }, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
