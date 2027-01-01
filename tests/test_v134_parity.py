#!/usr/bin/env python3
"""Numerical parity for Kerna v1.34.0 against a NumPy float64 reference.

Covers cfdn_scan(q, k, v, eb, ww, wd, theta, u, H) -> [T, H*dh], the
clean-room C11 implementation of Context-First DeltaNet (CFDN, the AI-research
team discovery reported in arXiv:2610.28887 Appendix D.1):

  rho = sigmoid(theta)/8,  s = sqrt(1-rho),  c = sqrt(rho)
  mu  = u / (8 * sqrt(1 + ||u||^2))
  beta = mean_i b_i,   kappa = 1 + (1-rho)(||mu||^2 - 2 k^T mu)
  addr = s (k - mu),   e = b .* addr
  Sbar = diag(a) S_{t-1}
  delta = w.*v - (Sbar^T e + c beta m_{t-1})
  m_t   = m_{t-1} + (c/kappa) delta            <-- vector first
  delta_rem = w.*v - Sbar^T e - c beta m_t     <-- matrix fits the remainder
  S_t   = Sbar + (addr/kappa) delta_rem^T
  o_raw = (s S_t^T (q - mu) + c m_t) / sqrt(dk)
  out   = RMSNorm(o_raw) per head (eps 1e-6)

The reference is written directly from these paper equations in float64 (it
does NOT reuse the kernel's decay-folded algebra: delta_rem is recomputed from
the updated m_t, so the folded identity eq. 6 is checked independently).

Fixtures mirror tests/test_v134_ops.krn (same seeds / scales); the temp .krn
saves each fixture's output with save_f32 and the script computes
rel L2 = ||kernel - ref|| / ||ref|| for every fixture (gate 1e-5) across
dh = 16/32/48/64 and varied T / H, plus the theta -> -100, u = 0 collapse to
gdn2_scan.

Usage:
    python tests/test_v134_parity.py [--kernac ./kernac] [--cc zig|gcc] [--threads 4] [--json-out out.json]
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

F32 = np.float32
F64 = np.float64


def np_rand(shape, seed, scale):
    n = 1
    for d in shape:
        n *= d
    return np.array(v14.kerna_rand_list(n, seed, scale), dtype=F32).reshape(*shape)


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -88.0, 88.0)))


def cfdn_ref(q, k, v, eb, ww, wd, theta, u, H):
    """Float64 CFDN recurrence written directly from paper eqs. 4-10."""
    T, D = q.shape
    dh = D // H
    S = np.zeros((H, dh, dh), dtype=F64)
    m = np.zeros((H, dh), dtype=F64)
    out = np.zeros((T, D), dtype=F64)
    qsc = 1.0 / math.sqrt(dh)
    rho = np.array([sig(np.float64(theta[h, 0])) / 8.0 for h in range(H)], dtype=F64)
    sr = np.sqrt(1.0 - rho)
    cs = np.sqrt(rho)
    mu = np.zeros((H, dh), dtype=F64)
    mu2 = np.zeros(H, dtype=F64)
    for h in range(H):
        uh = u[h].astype(F64)
        mu[h] = uh / (8.0 * math.sqrt(1.0 + float(np.dot(uh, uh))))
        mu2[h] = float(np.dot(mu[h], mu[h]))
    for t in range(T):
        for h in range(H):
            sl = slice(h * dh, (h + 1) * dh)
            qr = q[t, sl].astype(F64)
            kr = k[t, sl].astype(F64)
            vr = v[t, sl].astype(F64)
            nq = max(math.sqrt(float(np.dot(qr, qr))), 1e-12)
            nk = max(math.sqrt(float(np.dot(kr, kr))), 1e-12)
            qh = qr / nq
            kh = kr / nk
            b = sig(eb[t, sl].astype(F64))
            w = sig(ww[t, sl].astype(F64))
            a = sig(wd[t, sl].astype(F64))
            beta = float(np.mean(b))
            kappa = 1.0 + (1.0 - float(rho[h])) * (float(mu2[h]) - 2.0 * float(np.dot(kh, mu[h])))
            adr = sr[h] * (kh - mu[h])
            e = b * adr
            Sbar = a[:, None] * S[h]
            wv = w * vr
            delta = wv - (Sbar.T @ e) - cs[h] * beta * m[h]
            m_new = m[h] + (cs[h] / kappa) * delta
            delta_rem = wv - (Sbar.T @ e) - cs[h] * beta * m_new
            S[h] = Sbar + np.outer(adr / kappa, delta_rem)
            o = (sr[h] * (S[h].T @ (qh - mu[h])) + cs[h] * m_new) * qsc
            ms = float(np.dot(o, o)) / dh + 1.0e-6
            out[t, sl] = o / math.sqrt(ms)
            m[h] = m_new
    return out


def gdn2_ref(q, k, v, eb, ww, wd, H):
    """Float64 gdn2_scan reference (for the collapse fixture)."""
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
            A = a[:, None] * S[h]
            pred = (b * khat) @ A
            err = w * vr - pred
            S[h] = A + np.outer(khat, err)
            o = qhat @ S[h]
            ms = float(np.dot(o, o)) / dh + 1.0e-6
            out[t, sl] = o / math.sqrt(ms)
    return out


def rel_l2(a, b):
    a = np.asarray(a, dtype=F64).reshape(-1)
    b = np.asarray(b, dtype=F64).reshape(-1)
    return float(np.sqrt(np.sum((a - b) ** 2) / np.sum(b ** 2)))


# (name, T, D, H, seeds[8], scales[8])
FIXTURES = [
    ("W16", 16, 64, 4, (4211, 4212, 4213, 4214, 4215, 4216, 4217, 4218), (0.4, 0.4, 0.4, 0.5, 0.5, 0.5, 1.0, 0.8)),
    ("W32", 8, 64, 2, (4221, 4222, 4223, 4224, 4225, 4226, 4227, 4228), (0.4, 0.4, 0.4, 0.5, 0.5, 0.5, 1.0, 0.8)),
    ("W48", 6, 96, 2, (4231, 4232, 4233, 4234, 4235, 4236, 4237, 4238), (0.4, 0.4, 0.4, 0.5, 0.5, 0.5, 1.0, 0.8)),
    ("W64", 6, 64, 1, (4241, 4242, 4243, 4244, 4245, 4246, 4247, 4248), (0.4, 0.4, 0.4, 0.5, 0.5, 0.5, 1.0, 0.8)),
    ("P", 256, 64, 4, (4251, 4252, 4253, 4254, 4255, 4256, 4257, 4258), (0.4, 0.4, 0.4, 0.5, 0.5, 0.5, 1.0, 0.8)),
    ("T1", 1, 64, 4, (4261, 4262, 4263, 4264, 4265, 4266, 4267, 4268), (0.4, 0.4, 0.4, 0.5, 0.5, 0.5, 1.0, 0.8)),
    ("T37", 37, 64, 4, (4271, 4272, 4273, 4274, 4275, 4276, 4277, 4278), (0.4, 0.4, 0.4, 0.5, 0.5, 0.5, 1.0, 0.8)),
    ("H3", 12, 48, 3, (4281, 4282, 4283, 4284, 4285, 4286, 4287, 4288), (0.4, 0.4, 0.4, 0.5, 0.5, 0.5, 1.0, 0.8)),
]


def build_inputs(name, T, D, H):
    for fi in FIXTURES:
        if fi[0] == name:
            _, T, D, H, seeds, scales = fi
            break
    dh = D // H
    shapes = [(T, D), (T, D), (T, D), (T, D), (T, D), (T, D), (H, 1), (H, dh)]
    vals = [np_rand(sh, sd, sc) for sh, sd, sc in zip(shapes, seeds, scales)]
    return vals


def make_krn():
    lines = ["fn main() -> i32 {"]
    for name, T, D, H, seeds, scales in FIXTURES:
        dh = D // H
        lines.append("    arena {")
        lines.append(f"        let q: Tensor<f32, [{T}, {D}]> = rand({seeds[0]}, {scales[0]});")
        lines.append(f"        let k: Tensor<f32, [{T}, {D}]> = rand({seeds[1]}, {scales[1]});")
        lines.append(f"        let v: Tensor<f32, [{T}, {D}]> = rand({seeds[2]}, {scales[2]});")
        lines.append(f"        let eb: Tensor<f32, [{T}, {D}]> = rand({seeds[3]}, {scales[3]});")
        lines.append(f"        let ww: Tensor<f32, [{T}, {D}]> = rand({seeds[4]}, {scales[4]});")
        lines.append(f"        let wd: Tensor<f32, [{T}, {D}]> = rand({seeds[5]}, {scales[5]});")
        lines.append(f"        let th: Tensor<f32, [{H}, 1]> = rand({seeds[6]}, {scales[6]});")
        lines.append(f"        let uu: Tensor<f32, [{H}, {dh}]> = rand({seeds[7]}, {scales[7]});")
        lines.append(f"        let o = cfdn_scan(q, k, v, eb, ww, wd, th, uu, {H});")
        lines.append(f"        save_f32(\"v134_{name}.bin\", o);")
        lines.append("    }")
    # collapse fixture CFDC (broadcast gates, theta=-100, u=0)
    lines.append("    arena {")
    lines.append("        let qa: Tensor<f32, [16, 64]> = rand(4101, 0.4);")
    lines.append("        let ka: Tensor<f32, [16, 64]> = rand(4102, 0.4);")
    lines.append("        let va: Tensor<f32, [16, 64]> = rand(4103, 0.4);")
    lines.append("        let wb: Tensor<f32, [16, 4]> = rand(4104, 0.5);")
    lines.append("        let wa: Tensor<f32, [16, 4]> = rand(4105, 0.5);")
    lines.append("        let eb: Tensor<f32, [16, 64]> = zeros();")
    lines.append("        let ww: Tensor<f32, [16, 64]> = zeros();")
    lines.append("        let wd: Tensor<f32, [16, 64]> = zeros();")
    lines.append("        for t in 0..16 {")
    lines.append("            for h in 0..4 {")
    lines.append("                let bval = tensor_at(wb, t * 4 + h);")
    lines.append("                let aval = tensor_at(wa, t * 4 + h);")
    lines.append("                for i in 0..16 {")
    lines.append("                    tensor_set(eb, t * 64 + h * 16 + i, bval);")
    lines.append("                    tensor_set(ww, t * 64 + h * 16 + i, bval);")
    lines.append("                    tensor_set(wd, t * 64 + h * 16 + i, aval);")
    lines.append("                }")
    lines.append("            }")
    lines.append("        }")
    lines.append("        let th: Tensor<f32, [4, 1]> = full(-100.0);")
    lines.append("        let uu: Tensor<f32, [4, 16]> = zeros();")
    lines.append("        let o = cfdn_scan(qa, ka, va, eb, ww, wd, th, uu, 4);")
    lines.append("        save_f32(\"v134_C.bin\", o);")
    lines.append("        let og = gdn2_scan(qa, ka, va, eb, ww, wd, 4);")
    lines.append("        save_f32(\"v134_C_gdn2.bin\", og);")
    lines.append("    }")
    lines.append("    return 0;")
    lines.append("}")
    return "\n".join(lines) + "\n"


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

    rows = []
    with tempfile.TemporaryDirectory(prefix="kerna-v134-parity-") as td:
        td = Path(td)
        src = td / "v134_parity.krn"
        src.write_text(make_krn(), encoding="utf-8")
        binp = td / "v134_parity"
        p = subprocess.run([args.kernac, "build", str(src), "-o", str(binp)],
                           capture_output=True, text=True, env=env)
        if p.returncode != 0:
            print(p.stderr)
            return 2
        r = subprocess.run([str(binp)], capture_output=True, text=True, env=env,
                           timeout=900, cwd=str(td))
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-2000:])
            return 2

        # per-fixture float64 reference
        for name, T, D, H, seeds, scales in FIXTURES:
            q, k, v, eb, ww, wd, theta, u = build_inputs(name, T, D, H)
            ref = cfdn_ref(q, k, v, eb, ww, wd, theta, u, H)
            kbin = td / f"v134_{name}.bin"
            if not kbin.exists():
                rows.append({"fixture": name, "T": T, "D": D, "H": H, "dh": D // H,
                             "rel_l2": float("inf"), "max_abs": float("inf"), "pass": False})
                continue
            out = np.fromfile(kbin, dtype=F32).reshape(T, D)
            rl = rel_l2(out, ref)
            ma = float(np.max(np.abs(out.astype(F64) - ref)))
            rows.append({"fixture": name, "T": T, "D": D, "H": H, "dh": D // H,
                         "rel_l2": rl, "max_abs": ma, "pass": rl < 1.0e-5})

        # collapse fixture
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
        th0 = np.full((4, 1), -100.0, dtype=F32)
        u0 = np.zeros((4, 16), dtype=F32)
        ref_c = cfdn_ref(qa, ka, va, eb, ww, wd, th0, u0, 4)
        ref_g2 = gdn2_ref(qa, ka, va, eb, ww, wd, 4)
        rl_cg2 = rel_l2(ref_c, ref_g2)
        rows.append({"fixture": "C_cfdn_ref_vs_gdn2_ref", "T": 16, "D": 64, "H": 4, "dh": 16,
                     "rel_l2": rl_cg2, "max_abs": float(np.max(np.abs(ref_c - ref_g2))),
                     "pass": rl_cg2 < 1.0e-12})
        for nm, path in (("C_vs_ref", td / "v134_C.bin"), ("C_gdn2_vs_ref", td / "v134_C_gdn2.bin")):
            if path.exists():
                out = np.fromfile(path, dtype=F32).reshape(16, 64)
                ref = ref_c if nm == "C_vs_ref" else ref_g2
                rl = rel_l2(out, ref)
                rows.append({"fixture": nm, "T": 16, "D": 64, "H": 4, "dh": 16,
                             "rel_l2": rl, "max_abs": float(np.max(np.abs(out.astype(F64) - ref))),
                             "pass": rl < 1.0e-5})
            else:
                rows.append({"fixture": nm, "T": 16, "D": 64, "H": 4, "dh": 16,
                             "rel_l2": float("inf"), "max_abs": float("inf"), "pass": False})

    # sanity: with random theta/u, cfdn must differ from gdn2 noticeably
    q, k, v, eb, ww, wd, theta, u = build_inputs("W16", 16, 64, 4)
    ref_w16 = cfdn_ref(q, k, v, eb, ww, wd, theta, u, 4)
    ref_g2w16 = gdn2_ref(q, k, v, eb, ww, wd, 4)
    diff_vs_g2 = rel_l2(ref_w16, ref_g2w16)

    ok = all(x["pass"] for x in rows)
    n = len(rows)
    worst = max((x["rel_l2"] for x in rows), default=0.0)
    print(f"{'fixture':<24} {'T':>4} {'D':>4} {'H':>3} {'dh':>3} {'rel_L2':>11} {'max_abs':>11}  result")
    for x in rows:
        print(f"{x['fixture']:<24} {x['T']:>4} {x['D']:>4} {x['H']:>3} {x['dh']:>3} "
              f"{x['rel_l2']:>11.3e} {x['max_abs']:>11.3e}  {'PASS' if x['pass'] else 'FAIL'}")
    print(f"\nW16 vs gdn2 reference rel L2 (random theta/u, must be > 1e-3): {diff_vs_g2:.4e}")
    ok = ok and diff_vs_g2 > 1.0e-3
    print(f"parity: {sum(x['pass'] for x in rows)}/{n} pass, max rel L2 {worst:.3e}")
    print("V134_PARITY_PASS" if ok else "V134_PARITY_FAIL")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "passed": ok, "rows": rows, "worst_rel_l2": worst,
            "w16_vs_gdn2_rel_l2": diff_vs_g2,
            "note": ("Single NumPy float64 engine written directly from the CFDN paper recurrence "
                     "(arXiv:2610.28887 Appendix D.1): delta_rem is recomputed from the updated m_t "
                     "(independent of the kernel's folded eq. 6 algebra). Fixtures mirror "
                     "tests/test_v134_ops.krn; C_* checks the theta=-100, u=0 collapse to gdn2_scan."),
        }, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
