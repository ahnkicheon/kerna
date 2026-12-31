#!/usr/bin/env python3
"""Numerical parity for Kerna v1.14.0 against a NumPy reference.

Covers gdn2_scan(q, k, v, eb, ww, wd, H) -> [T, H*dh], the clean-room C11
implementation of the Gated Delta Rule-2 (NVlabs/GatedDeltaNet-2,
arXiv:2605.22791):

    S_t = (I - k_t (b_t . k_t)^T) D_t S_{t-1} + k_t (w_t . v_t)^T

with per-head L2-normalised q/k (q scaled 1/sqrt(dh)), channel-wise erase
gate b_t (key axis), channel-wise write gate w_t (value axis), channel-wise
decay a_t (key axis) and a per-head RMSNorm output (eps 1e-6) — the same
conventions as gdn_scan.

Reference: float64 recurrence mirroring the kernel's numerics (sigmoid on
raw logits, state S[i, j] = key i / value j, RMSNorm on the readout):

  G2C_*   collapse fixture (eb/ww/wd broadcast over each head's channels):
          gdn2_scan must equal gdn_scan (also recomputed here as the scan
          reference), rel <= 1e-8
  G2W16_* T=16 D=64 H=4 dh=16 channel-wise gates (AVX-512 kernel path)
  G2W8_*  T=8  D=32 H=4 dh=8  (scalar path)
  G2W32_* T=8  D=64 H=2 dh=32 (scalar path)
  G2W64_* T=6  D=64 H=1 dh=64 (scalar path)
  G2P_*   T=256 D=64 H=4 dh=16 (head-parallel pool path)

The revision 2 fixtures reuse the same `rand(seed, scale)` generator as the
Kerna runtime (xorshift32 -> [0,1) -> [-1,1) * scale, float32).

Usage:
    python tests/test_v114_parity.py [--kernac ./kernac] [--cc zig|gcc] [--threads 4] [--json-out out.json]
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

import numpy as np  # noqa: E402

import test_v14_parity as v14  # noqa: E402
import test_v111_parity as v111  # noqa: E402

F32 = np.float32
F64 = np.float64


def np_rand(shape, seed, scale):
    n = 1
    for d in shape:
        n *= d
    return np.array(v14.kerna_rand_list(n, seed, scale), dtype=F32).reshape(*shape)


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def gdn2_ref(q, k, v, eb, ww, wd, H):
    """Float64 Gated Delta Rule-2 recurrence (mirrors the kernel's op order)."""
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
            nq = max(math.sqrt(float(np.dot(qr, qr))), 1e-12)
            nk = max(math.sqrt(float(np.dot(kr, kr))), 1e-12)
            qhat = qr * (qsc / nq)
            khat = kr / nk
            b = sig(eb[t, sl].astype(F64))
            w = sig(ww[t, sl].astype(F64))
            a = sig(wd[t, sl].astype(F64))
            A = a[:, None] * S[h]                # A[i, j] = a_i S[i, j]
            pred = (b * khat) @ A                # pred[j] = sum_i b_i k_i A[i, j]
            err = w * vr - pred
            S[h] = A + np.outer(khat, err)
            o = qhat @ S[h]
            ms = float(np.dot(o, o)) / dh + 1.0e-6
            out[t, sl] = o / math.sqrt(ms)
    return out.astype(F32)


def gdn_scan_ref(q, k, v, wb, wa, H):
    """Float64 gdn_scan reference (scalar beta / alpha per head)."""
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
            nq = max(math.sqrt(float(np.dot(qr, qr))), 1e-12)
            nk = max(math.sqrt(float(np.dot(kr, kr))), 1e-12)
            qhat = qr * (qsc / nq)
            khat = kr / nk
            beta = float(sig(np.float64(wb[t, h])))
            alpha = float(sig(np.float64(wa[t, h])))
            A = alpha * S[h]
            pred = khat @ A
            S[h] = A + beta * np.outer(khat, vr - pred)
            o = qhat @ S[h]
            ms = float(np.dot(o, o)) / dh + 1.0e-6
            out[t, sl] = o / math.sqrt(ms)
    return out.astype(F32)


def rel_l2sq(a, b):
    a = np.asarray(a, dtype=F64).reshape(-1)
    b = np.asarray(b, dtype=F64).reshape(-1)
    return float(np.sum((a - b) ** 2) / np.sum(b ** 2))


def build_refs():
    refs, tols = {}, {}

    def add_sum_keys(prefix, o):
        o64 = o.astype(F64)
        l1 = float(np.sum(np.abs(o64)))
        refs[prefix + "_SUM"] = float(np.sum(o64))
        refs[prefix + "_LAST"] = float(o64.reshape(-1)[-1])
        refs[prefix + "_FIRST"] = float(o64.reshape(-1)[0])
        tols[prefix + "_SUM"] = max(2.0e-4, 4.0e-5 * l1)
        tols[prefix + "_LAST"] = 2.0e-4
        tols[prefix + "_FIRST"] = 2.0e-4

    # ---- G2C: broadcast-gate collapse -------------------------------------
    qa = np_rand((16, 64), 4101, 0.4)
    ka = np_rand((16, 64), 4102, 0.4)
    va = np_rand((16, 64), 4103, 0.4)
    wb = np_rand((16, 4), 4104, 0.5)
    wa = np_rand((16, 4), 4105, 0.5)
    eb = np.zeros((16, 64), dtype=F32)
    ww = np.zeros((16, 64), dtype=F32)
    wd = np.zeros((16, 64), dtype=F32)
    for h in range(4):
        for i in range(16):
            eb[:, h * 16 + i] = wb[:, h]
            ww[:, h * 16 + i] = wb[:, h]
            wd[:, h * 16 + i] = wa[:, h]
    o_scan_ref = gdn_scan_ref(qa, ka, va, wb, wa, 4)
    o_g2_ref = gdn2_ref(qa, ka, va, eb, ww, wd, 4)
    refs["G2C_COLLAPSE_REL"] = 0.0
    tols["G2C_COLLAPSE_REL"] = 1.0e-8
    refs["G2C_COLLAPSE_MAXDIFF"] = 0.0
    tols["G2C_COLLAPSE_MAXDIFF"] = 1.0e-4
    refs["G2C_SCAN_SUM"] = float(np.sum(o_scan_ref.astype(F64)))
    refs["G2C_G2_SUM"] = float(np.sum(o_g2_ref.astype(F64)))
    refs["G2C_G2_LAST"] = float(o_g2_ref.reshape(-1)[-1])
    l1c = float(np.sum(np.abs(o_scan_ref.astype(F64))))
    tols["G2C_SCAN_SUM"] = max(2.0e-4, 4.0e-5 * l1c)
    tols["G2C_G2_SUM"] = max(2.0e-4, 4.0e-5 * l1c)
    tols["G2C_G2_LAST"] = 2.0e-4
    # the reference recurrence itself must collapse (sanity of the algebra)
    assert rel_l2sq(o_g2_ref, o_scan_ref) < 1.0e-12, "gdn2/gdn_scan reference mismatch"

    # ---- G2W16: T=16 D=64 H=4 dh=16 ----------------------------------------
    qa = np_rand((16, 64), 4111, 0.4)
    ka = np_rand((16, 64), 4112, 0.4)
    va = np_rand((16, 64), 4113, 0.4)
    eb = np_rand((16, 64), 4114, 0.5)
    ww = np_rand((16, 64), 4115, 0.5)
    wd = np_rand((16, 64), 4116, 0.5)
    o16 = gdn2_ref(qa, ka, va, eb, ww, wd, 4)
    add_sum_keys("G2W16", o16)
    refs["G2W16_MID"] = float(o16.reshape(-1)[517])
    tols["G2W16_MID"] = 2.0e-4
    o16_scan = gdn_scan_ref(qa, ka, va, np_rand((16, 4), 4104, 0.5), np_rand((16, 4), 4105, 0.5), 4)
    refs["G2W16_VS_SCAN_REL"] = rel_l2sq(o16, o16_scan)
    tols["G2W16_VS_SCAN_REL"] = 2.0e-3

    # ---- G2W8 / G2W32 / G2W64 ---------------------------------------------
    for prefix, T_, D_, H_, seeds in (
        ("G2W8", 8, 32, 4, (4121, 4122, 4123, 4124, 4125, 4126)),
        ("G2W32", 8, 64, 2, (4131, 4132, 4133, 4134, 4135, 4136)),
        ("G2W64", 6, 64, 1, (4141, 4142, 4143, 4144, 4145, 4146)),
    ):
        q_ = np_rand((T_, D_), seeds[0], 0.4)
        k_ = np_rand((T_, D_), seeds[1], 0.4)
        v_ = np_rand((T_, D_), seeds[2], 0.4)
        e_ = np_rand((T_, D_), seeds[3], 0.5)
        w_ = np_rand((T_, D_), seeds[4], 0.5)
        d_ = np_rand((T_, D_), seeds[5], 0.5)
        o_ = gdn2_ref(q_, k_, v_, e_, w_, d_, H_)
        add_sum_keys(prefix, o_)

    # ---- G2P: T=256 D=64 H=4 (parallel pool path) --------------------------
    q_ = np_rand((256, 64), 4151, 0.4)
    k_ = np_rand((256, 64), 4152, 0.4)
    v_ = np_rand((256, 64), 4153, 0.4)
    e_ = np_rand((256, 64), 4154, 0.5)
    w_ = np_rand((256, 64), 4155, 0.5)
    d_ = np_rand((256, 64), 4156, 0.5)
    oP = gdn2_ref(q_, k_, v_, e_, w_, d_, 4)
    add_sum_keys("G2P", oP)
    refs["G2P_MID"] = float(oP.reshape(-1)[8193])
    tols["G2P_MID"] = 2.0e-4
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
    with tempfile.TemporaryDirectory(prefix="kerna-v114-parity-") as td:
        src = ROOT / "tests" / "test_v114_ops.krn"
        binp = Path(td) / "test_v114_ops"
        p = subprocess.run([args.kernac, "build", str(src), "-o", str(binp)],
                           capture_output=True, text=True, env=env)
        if p.returncode != 0:
            print(p.stderr)
            return 2
        r = subprocess.run([str(binp)], capture_output=True, text=True, env=env, timeout=900)
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-2000:])
            return 2
        kv = parse_kv(r.stdout)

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
    print(f"{'metric':<26} {'Kerna':>16} {'reference':>16} {'abs_diff':>11} {'tol':>9}  result")
    for x in rows:
        if x["kerna"] is None:
            print(f"{x['metric']:<26} {'MISSING':>16} {x['ref']:>16.7g} {'inf':>11} {x['tol']:>9.1e}  FAIL")
            continue
        print(f"{x['metric']:<26} {x['kerna']:>16.7g} {x['ref']:>16.7g} "
              f"{x['abs_diff']:>11.3e} {x['tol']:>9.1e}  {'PASS' if x['pass'] else 'FAIL'}")
    print(f"\nparity: {sum(x['pass'] for x in rows)}/{n} pass, max abs diff {worst:.3e}")
    print("V114_PARITY_PASS" if ok else "V114_PARITY_FAIL")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "passed": ok, "rows": rows,
            "note": ("Single NumPy engine: float64 Gated Delta Rule-2 recurrence mirroring the "
                     "kernel conventions (per-head L2 norm, q * 1/sqrt(dh), sigmoid gates, "
                     "per-head RMSNorm eps 1e-6). G2C_* checks the broadcast-logit collapse "
                     "gdn2_scan == gdn_scan."),
        }, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
