#!/usr/bin/env python3
"""Numerical parity test for Kerna v0.5.0 primitives vs PyTorch references.

Covers, on the deterministic inputs of tests/test_v5_ops.krn:
  - gdn_scan forward (dh=8 scalar path and dh=16 AVX-512 path)
  - gdn_scan static-autodiff gradients (dq, dk, dv, dwb, dwa)
  - gram_cos_loss forward and gradients (student, teacher) incl. dL/dout scaling

The PyTorch reference mirrors the Kerna runtime math:
  per head:  q_hat = normalize(q)/sqrt(dh), k_hat = normalize(k)
             beta = sigmoid(wb), alpha = sigmoid(wa)
             S = alpha S ; pred = S^T k_hat ; err = v - pred ;
             S += beta k_hat err^T ; o = S^T q_hat ; y = RMSNorm(o, eps=1e-6)
  gram: column-center each input, L2-normalize rows, mean squared difference of
        the two N x N cosine-Gram matrices (the PRH relational term).

Kerna's deterministic xorshift32 `rand` is emulated bit-for-bit.

Usage:
    python tests/test_v5_parity.py [--kernac ./kernac] [--cc zig|gcc] [--threads 4]
Exits 3 with SKIP if torch is not importable.
"""

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def f32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def kerna_rand_tensor(shape, seed, scale):
    import torch
    s = seed & 0xFFFFFFFF
    if s == 0:
        s = 0x9E3779B9
    n = 1
    for d in shape:
        n *= d
    vals = []
    sc = f32(scale)
    for _ in range(n):
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= (s >> 17)
        s ^= (s << 5) & 0xFFFFFFFF
        u = f32(float(s >> 8) * (1.0 / 16777216.0))
        v = f32(f32(f32(u * 2.0) - 1.0) * sc)
        vals.append(v)
    return torch.tensor(vals, dtype=torch.float32).reshape(*shape)


def parse_kv(text):
    out = {}
    for ln in text.splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def gdn_scan_ref(q, k, v, wb, wa, eps=1e-12, eps_rms=1e-6):
    import torch
    import torch.nn.functional as F
    T, Dtot = q.shape
    H = wb.shape[1]
    dh = Dtot // H
    qh = q.reshape(T, H, dh)
    kh = k.reshape(T, H, dh)
    vh = v.reshape(T, H, dh)
    qn = F.normalize(qh, dim=-1, eps=eps) * (dh ** -0.5)
    kn = F.normalize(kh, dim=-1, eps=eps)
    beta = torch.sigmoid(wb)     # [T, H]
    alpha = torch.sigmoid(wa)    # [T, H]
    S = torch.zeros(H, dh, dh, dtype=q.dtype)
    outs = []
    for t in range(T):
        at = alpha[t].view(H, 1, 1)
        bt = beta[t].view(H, 1, 1)
        kt = kn[t]
        vt = vh[t]
        S = S * at
        pred = torch.einsum("hkv,hk->hv", S, kt)
        err = vt - pred
        S = S + bt * kt.unsqueeze(-1) * err.unsqueeze(-2)
        ot = torch.einsum("hkv,hk->hv", S, qn[t])
        outs.append(ot)
    o = torch.stack(outs, dim=0)  # [T, H, dh]
    ms = o.pow(2).mean(-1, keepdim=True) + eps_rms
    y = o / torch.sqrt(ms)
    return y.reshape(T, Dtot)


def gram_cos_loss_ref(s, t, eps=1e-12):
    import torch
    import torch.nn.functional as F
    sc = s - s.mean(0, keepdim=True)
    tc = t - t.mean(0, keepdim=True)
    sn = F.normalize(sc, dim=-1, eps=eps)
    tn = F.normalize(tc, dim=-1, eps=eps)
    Gs = sn @ sn.t()
    Gt = tn @ tn.t()
    return (Gs - Gt).pow(2).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernac", default=str(ROOT / "kernac"))
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json-out")
    args = ap.parse_args()

    try:
        import torch
    except Exception as e:
        print(f"SKIP: PyTorch not importable in this Python ({e}). Set TORCH_PYTHON to a torch environment.")
        return 3

    torch.set_num_threads(args.threads)

    with tempfile.TemporaryDirectory(prefix="kerna-v5-parity-") as td:
        td = Path(td)
        binpath = td / "test_v5_ops"
        cmd = [args.kernac, "build", str(ROOT / "tests" / "test_v5_ops.krn"), "-o", str(binpath)]
        if args.cc:
            cmd += ["--cc", args.cc]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            print("FAIL: kernac build failed")
            print(p.stdout, p.stderr)
            return 1
        env = dict(os.environ)
        env["KERNA_THREADS"] = str(args.threads)
        run = subprocess.run([str(binpath)], capture_output=True, text=True, env=env)
        if run.returncode != 0:
            print("FAIL: Kerna v5 ops binary failed")
            print(run.stdout, run.stderr)
            return 1
        ker = parse_kv(run.stdout)

    def kf(k):
        return float(ker[k])

    rows = []

    def check(name, kerna_val, torch_val, tol):
        diff = abs(kerna_val - torch_val)
        ok = math.isfinite(diff) and diff <= tol
        rows.append({"metric": name, "kerna": kerna_val, "torch": torch_val,
                     "abs_diff": diff, "tol": tol, "pass": ok})

    # ---------------- small gdn (T=6, D=32, H=4, dh=8) ----------------
    q = kerna_rand_tensor((6, 32), 71, 0.5)
    k = kerna_rand_tensor((6, 32), 72, 0.5)
    v = kerna_rand_tensor((6, 32), 73, 0.5)
    wb = kerna_rand_tensor((6, 4), 74, 0.3)
    wa = kerna_rand_tensor((6, 4), 75, 0.3)
    tgt = kerna_rand_tensor((6, 32), 76, 0.5)
    q.requires_grad_(True); k.requires_grad_(True); v.requires_grad_(True)
    wb.requires_grad_(True); wa.requires_grad_(True)
    o = gdn_scan_ref(q, k, v, wb, wa)
    check("GDN_S_FWD_SUM", kf("GDN_S_FWD_SUM"), float(o.sum()), 2e-3)
    check("GDN_S_FWD_A0", kf("GDN_S_FWD_A0"), float(o.reshape(-1)[0]), 2e-4)
    check("GDN_S_FWD_A1", kf("GDN_S_FWD_A1"), float(o.reshape(-1)[1]), 2e-4)
    check("GDN_S_FWD_MID", kf("GDN_S_FWD_MID"), float(o.reshape(-1)[97]), 2e-4)
    check("GDN_S_FWD_LAST", kf("GDN_S_FWD_LAST"), float(o.reshape(-1)[191]), 2e-4)
    check("GDN_S_FWD_MAX", kf("GDN_S_FWD_MAX"), float(o.abs().max()), 2e-4)
    r = o / torch.sqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6)
    loss = ((r - tgt) ** 2).mean()
    gq, gk, gv, gwb, gwa = torch.autograd.grad(loss, [q, k, v, wb, wa])
    check("GDN_S_LOSS", kf("GDN_S_LOSS"), float(loss), 1e-5)
    check("GDN_S_DQ_SUM", kf("GDN_S_DQ_SUM"), float(gq.sum()), 2e-3)
    check("GDN_S_DK_SUM", kf("GDN_S_DK_SUM"), float(gk.sum()), 2e-3)
    check("GDN_S_DV_SUM", kf("GDN_S_DV_SUM"), float(gv.sum()), 2e-3)
    check("GDN_S_DWB_SUM", kf("GDN_S_DWB_SUM"), float(gwb.sum()), 2e-3)
    check("GDN_S_DWA_SUM", kf("GDN_S_DWA_SUM"), float(gwa.sum()), 2e-3)
    check("GDN_S_DQ_0", kf("GDN_S_DQ_0"), float(gq.reshape(-1)[0]), 2e-4)
    check("GDN_S_DQ_LAST", kf("GDN_S_DQ_LAST"), float(gq.reshape(-1)[191]), 2e-4)
    check("GDN_S_DK_17", kf("GDN_S_DK_17"), float(gk.reshape(-1)[17]), 2e-4)
    check("GDN_S_DV_50", kf("GDN_S_DV_50"), float(gv.reshape(-1)[50]), 2e-4)
    check("GDN_S_DWB_3", kf("GDN_S_DWB_3"), float(gwb.reshape(-1)[3]), 2e-4)
    check("GDN_S_DWA_10", kf("GDN_S_DWA_10"), float(gwa.reshape(-1)[10]), 2e-4)

    # ---------------- AVX-512 dh=16 gdn (T=8, D=64, H=4) ----------------
    q2 = kerna_rand_tensor((8, 64), 81, 0.5)
    k2 = kerna_rand_tensor((8, 64), 82, 0.5)
    v2 = kerna_rand_tensor((8, 64), 83, 0.5)
    wb2 = kerna_rand_tensor((8, 4), 84, 0.3)
    wa2 = kerna_rand_tensor((8, 4), 85, 0.3)
    tgt2 = kerna_rand_tensor((8, 64), 86, 0.5)
    q2.requires_grad_(True); k2.requires_grad_(True); v2.requires_grad_(True)
    wb2.requires_grad_(True); wa2.requires_grad_(True)
    o2 = gdn_scan_ref(q2, k2, v2, wb2, wa2)
    check("GDN_A_FWD_SUM", kf("GDN_A_FWD_SUM"), float(o2.sum()), 3e-3)
    check("GDN_A_FWD_A0", kf("GDN_A_FWD_A0"), float(o2.reshape(-1)[0]), 2e-4)
    check("GDN_A_FWD_A15", kf("GDN_A_FWD_A15"), float(o2.reshape(-1)[15]), 2e-4)
    check("GDN_A_FWD_MID", kf("GDN_A_FWD_MID"), float(o2.reshape(-1)[259]), 2e-4)
    check("GDN_A_FWD_LAST", kf("GDN_A_FWD_LAST"), float(o2.reshape(-1)[511]), 2e-4)
    check("GDN_A_FWD_MAX", kf("GDN_A_FWD_MAX"), float(o2.abs().max()), 2e-4)
    r2 = o2 / torch.sqrt(o2.pow(2).mean(-1, keepdim=True) + 1e-6)
    loss2 = ((r2 - tgt2) ** 2).mean()
    gq2, gk2, gv2, gwb2, gwa2 = torch.autograd.grad(loss2, [q2, k2, v2, wb2, wa2])
    check("GDN_A_LOSS", kf("GDN_A_LOSS"), float(loss2), 1e-5)
    check("GDN_A_DQ_SUM", kf("GDN_A_DQ_SUM"), float(gq2.sum()), 3e-3)
    check("GDN_A_DK_SUM", kf("GDN_A_DK_SUM"), float(gk2.sum()), 3e-3)
    check("GDN_A_DV_SUM", kf("GDN_A_DV_SUM"), float(gv2.sum()), 3e-3)
    check("GDN_A_DWB_SUM", kf("GDN_A_DWB_SUM"), float(gwb2.sum()), 3e-3)
    check("GDN_A_DWA_SUM", kf("GDN_A_DWA_SUM"), float(gwa2.sum()), 3e-3)
    check("GDN_A_DQ_0", kf("GDN_A_DQ_0"), float(gq2.reshape(-1)[0]), 3e-4)
    check("GDN_A_DV_33", kf("GDN_A_DV_33"), float(gv2.reshape(-1)[33]), 3e-4)
    check("GDN_A_DWB_5", kf("GDN_A_DWB_5"), float(gwb2.reshape(-1)[5]), 3e-4)

    # ---------------- gram_cos_loss ----------------
    s = kerna_rand_tensor((5, 8), 91, 0.6)
    t = kerna_rand_tensor((5, 12), 92, 0.6)
    s.requires_grad_(True); t.requires_grad_(True)
    gl = gram_cos_loss_ref(s, t)
    check("GRAM_FWD", kf("GRAM_FWD"), float(gl), 1e-5)
    check("GRAM_SELF", kf("GRAM_SELF"), float(gram_cos_loss_ref(s.detach(), s.detach())), 1e-6)
    lossg = gl * 2.5
    gs, gt = torch.autograd.grad(lossg, [s, t])
    check("GRAM_LOSS", kf("GRAM_LOSS"), float(lossg), 1e-5)
    check("GRAM_DS_SUM", kf("GRAM_DS_SUM"), float(gs.sum()), 2e-2)
    check("GRAM_DT_SUM", kf("GRAM_DT_SUM"), float(gt.sum()), 2e-2)
    check("GRAM_DS_0", kf("GRAM_DS_0"), float(gs.reshape(-1)[0]), 2e-4)
    check("GRAM_DS_37", kf("GRAM_DS_37"), float(gs.reshape(-1)[37]), 2e-4)
    check("GRAM_DT_0", kf("GRAM_DT_0"), float(gt.reshape(-1)[0]), 2e-4)
    check("GRAM_DT_LAST", kf("GRAM_DT_LAST"), float(gt.reshape(-1)[59]), 2e-4)

    ok = all(r["pass"] for r in rows)
    print(f"PyTorch {torch.__version__} | v0.5 primitives parity | threads={args.threads}")
    print(f"{'metric':<18} {'Kerna':>16} {'PyTorch':>16} {'abs_diff':>12} {'tol':>10}  result")
    for r in rows:
        print(f"{r['metric']:<18} {r['kerna']:>16.9g} {r['torch']:>16.9g} {r['abs_diff']:>12.3e} {r['tol']:>10.1e}  {'PASS' if r['pass'] else 'FAIL'}")
    print("V5_PARITY_PASS" if ok else "V5_PARITY_FAIL")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"passed": ok, "metrics": rows}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
