#!/usr/bin/env python3
"""Numerical parity for Kerna v1.15.0 against a NumPy reference.

Covers `flash_attn_decode_kvarn` (KVarN tile variance-normalized asymmetric
KV decode, clean-room C11 of the principle in huawei-csl/KVarN,
arXiv:2606.03458):

  * Hadamard channel rotation (orthonormal FWHT, power-of-two DH >= 2) on the
    post-RoPE keys and on the values; q is rotated by the same H and the
    value output is rotated back (rotate=0 disables H: identity ablation).
  * VarN: log-domain alternating variance normalization over the tile
    (R tokens x C channels), 4 iterations, log scales clamped to [-0.3, 10],
    per-axis variance clamped to [1e-8, 1e8], best-imbalance snapshot kept:
        ec[c] = exp(-Lc[c]), er[r] = exp(-Lr[r]), C = T*ec[c]*er[r]
  * asymmetric RTN with the two VarN scales folded into f16 metadata:
        K: kr[r]=f16(Sr[r]); for each channel d over the tile rows
           ks[d]=f16((max-min)/maxc), kz[d]=f16(min)   (on T/kr)
           K_dq[r][d] = kr[r]*(ks[d]*code + kz[d])
        V: vc[d]=f16(Sc[d]); for each token r over the channels
           vs[r]=f16((max-min)/maxc), vz[r]=f16(min)   (on T/vc)
           V_dq[r][d] = vc[d]*(vs[r]*code + vz[r])
    codes are computed against the f16-rounded stored metadata; the tail tile
    (pos == CAP-1 with an incomplete tile) is quantized with nrow = pos % tile
    + 1; the open tile is decoded exactly from the stage buffers.

Fixtures mirror tests/test_v115_ops.krn: MAIN (8x channel-0 K outlier),
PARTIAL8, TILE16, OUT10 (10x), NRM (normal-like sum of 4 uniforms),
TAIL160 (tile=128, CAP=160 -> 1 full tile + 32-row tail), DH8, DH12, DH32.

Usage:
    python tests/test_v115_parity.py [--kernac ./kernac] [--cc zig|gcc] [--threads 4] [--json-out out.json]
Exits 3 with SKIP if numpy is not importable.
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

try:
    import numpy as np
except Exception:
    try:
        sys.path.append("/usr/local/lib/python3.12/site-packages")
        import numpy as np
    except Exception:
        np = None

if np is None:
    print("SKIP: numpy not importable")
    sys.exit(3)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_v14_parity as v14  # noqa: E402
import test_v19_parity as v19  # noqa: E402
import test_v1100_parity as v110  # noqa: E402

f32 = v19.f32
VARN_ITERS = 4


def f16_round(v):
    v = float(v)
    if v > 65504.0:
        v = 65504.0
    if v < -65504.0:
        v = -65504.0
    return f32(struct.unpack("<e", struct.pack("<e", v))[0])


def fwht(v):
    n = len(v)
    a = np.array(v, dtype=np.float32)
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            x = a[i:i + h].copy()
            y = a[i + h:i + 2 * h].copy()
            a[i:i + h] = x + y
            a[i + h:i + 2 * h] = x - y
        h *= 2
    return (a * np.float32(1.0 / math.sqrt(n))).astype(np.float32)


def var_col(T, ec, er):
    X = T.astype(np.float64) * ec.astype(np.float64)[None, :] * er.astype(np.float64)[:, None]
    mean = X.mean(axis=0)
    var = ((X - mean[None, :]) ** 2).mean(axis=0)
    return var.astype(np.float32)


def var_row(T, ec, er):
    X = T.astype(np.float64) * ec.astype(np.float64)[None, :] * er.astype(np.float64)[:, None]
    mean = X.mean(axis=1)
    var = ((X - mean[:, None]) ** 2).mean(axis=1)
    return var.astype(np.float32)


def imbalance(vcol, vrow):
    cmin = float(np.min(vcol)); cmax = float(np.max(vcol))
    rmin = float(np.min(vrow)); rmax = float(np.max(vrow))
    if not (cmin > 1e-8):
        cmin = 1e-8
    if not (rmin > 1e-8):
        rmin = 1e-8
    return cmax / cmin + rmax / rmin


def varn(T, iters=VARN_ITERS):
    """VarN mirror: f32 variances, double log-domain recurrence (as the kernel)."""
    R, C = T.shape
    Lc = [0.0] * C; Lr = [0.0] * R
    Sc = np.ones(C, np.float32); Sr = np.ones(R, np.float32)
    ec = np.ones(C, np.float32); er = np.ones(R, np.float32)
    vcol = var_col(T, ec, er); vrow = var_row(T, ec, er)
    best = imbalance(vcol, vrow)
    for _ in range(iters):
        for c in range(C):
            v = float(np.float32(vcol[c]))
            if not (v > 1e-8):
                v = 1e-8
            if v > 1e8:
                v = 1e8
            ln = Lc[c] + 0.5 * math.log(v)
            if ln < -0.3:
                ln = -0.3
            if ln > 10.0:
                ln = 10.0
            Lc[c] = ln
            ec[c] = np.float32(math.exp(-ln))
        vrow = var_row(T, ec, er)
        for r in range(R):
            v = float(np.float32(vrow[r]))
            if not (v > 1e-8):
                v = 1e-8
            if v > 1e8:
                v = 1e8
            ln = Lr[r] + 0.5 * math.log(v)
            if ln < -0.3:
                ln = -0.3
            if ln > 10.0:
                ln = 10.0
            Lr[r] = ln
            er[r] = np.float32(math.exp(-ln))
        vcol = var_col(T, ec, er); vrow = var_row(T, ec, er)
        cur = imbalance(vcol, vrow)
        if cur <= best:
            best = cur
            Sc = ec.copy(); Sr = er.copy()
    return Sc, Sr


def round_aff(x, maxc):
    x = float(x)
    r = math.floor(x + 0.5) if x >= 0 else math.ceil(x - 0.5)
    return int(max(0, min(maxc, r)))


class KVarNCache:
    """Reference mirror of kerna_flash_attn_decode_kvarn."""

    def __init__(self, CAP, DKV, DH, HKV, G, kb=4, vb=2, rot=1):
        self.CAP, self.DKV, self.DH, self.HKV, self.G = CAP, DKV, DH, HKV, G
        self.kb, self.vb = kb, vb
        self.rot = rot
        self.nt = (CAP + G - 1) // G
        self.kcode = np.zeros((CAP, DKV), np.int32)
        self.vcode = np.zeros((CAP, DKV), np.int32)
        self.ks = np.zeros((self.nt, HKV, DH), np.float32)
        self.kz = np.zeros((self.nt, HKV, DH), np.float32)
        self.kr = np.zeros((self.nt, HKV, G), np.float32)
        self.vs = np.zeros((self.nt, HKV, G), np.float32)
        self.vz = np.zeros((self.nt, HKV, G), np.float32)
        self.vc = np.zeros((self.nt, HKV, DH), np.float32)
        self.kstage = np.zeros((G, DKV), np.float32)
        self.vstage = np.zeros((G, DKV), np.float32)
        self.qgroups = 0
        self.qrows = 0
        self.meta_values = []

    def _quant(self, pos):
        gi = pos // self.G
        rp = pos - gi * self.G
        nrow = rp + 1
        DH = self.DH
        for hk in range(self.HKV):
            T = self.kstage[:nrow, hk * DH:(hk + 1) * DH].copy()
            Sc, Sr = varn(T)
            krf = np.array([f16_round(s) for s in Sr], np.float32)
            maxkb = (1 << self.kb) - 1
            for d in range(DH):
                u = np.array([f32(T[r, d] / krf[r]) if krf[r] != 0 else np.float32(0.0)
                              for r in range(nrow)], np.float32)
                mn = float(u.min()); mx = float(u.max())
                sk = f32(np.float32(mx - mn) / np.float32(maxkb))
                if not (sk > 0):
                    sk = f32(0.0)
                ks = f16_round(sk); kz = f16_round(mn)
                self.ks[gi, hk, d] = ks; self.kz[gi, hk, d] = kz
                self.meta_values.extend([ks, kz])
                for r in range(nrow):
                    c = 0
                    if ks > 0:
                        x = f32(T[r, d] / krf[r]) if krf[r] != 0 else np.float32(0.0)
                        c = round_aff(f32(np.float32(x - kz) * np.float32(np.float32(1.0) / np.float32(ks))), maxkb)
                    self.kcode[gi * self.G + r, hk * DH + d] = c
            self.kr[gi, hk, :nrow] = krf
            self.meta_values.extend(list(krf))
            T = self.vstage[:nrow, hk * DH:(hk + 1) * DH].copy()
            Sc, Sr = varn(T)
            vcf = np.array([f16_round(s) for s in Sc], np.float32)
            self.vc[gi, hk, :] = vcf
            self.meta_values.extend(list(vcf))
            maxvb = (1 << self.vb) - 1
            for r in range(nrow):
                u = np.array([f32(T[r, d] / vcf[d]) if vcf[d] != 0 else np.float32(0.0)
                              for d in range(DH)], np.float32)
                mn = float(u.min()); mx = float(u.max())
                sv = f32(np.float32(mx - mn) / np.float32(maxvb))
                if not (sv > 0):
                    sv = f32(0.0)
                vsf = f16_round(sv); vzf = f16_round(mn)
                self.vs[gi, hk, r] = vsf; self.vz[gi, hk, r] = vzf
                self.meta_values.extend([vsf, vzf])
                for d in range(DH):
                    c = 0
                    if vsf > 0:
                        x = f32(T[r, d] / vcf[d]) if vcf[d] != 0 else np.float32(0.0)
                        c = round_aff(f32(np.float32(x - vzf) * np.float32(np.float32(1.0) / np.float32(vsf))), maxvb)
                    self.vcode[gi * self.G + r, hk * DH + d] = c

    def append(self, krot, vrot, pos):
        gi = pos // self.G
        rp = pos - gi * self.G
        had = bool(self.rot) and self.DH >= 2 and (self.DH & (self.DH - 1)) == 0
        for hk in range(self.HKV):
            seg = krot[hk * self.DH:(hk + 1) * self.DH]
            self.kstage[rp, hk * self.DH:(hk + 1) * self.DH] = fwht(seg) if had else np.array(seg, np.float32)
            seg = vrot[hk * self.DH:(hk + 1) * self.DH]
            self.vstage[rp, hk * self.DH:(hk + 1) * self.DH] = fwht(seg) if had else np.array(seg, np.float32)
        self.qgroups = gi
        self.qrows = gi * self.G
        if rp + 1 == self.G or pos == self.CAP - 1:
            self._quant(pos)
            self.qgroups = gi + 1
            self.qrows = pos + 1


def kvarn_decode(qrow, krow, vrow, cache, pos, period, attn_scale, HQ, fc, fs):
    DH, HKV, DKV = cache.DH, cache.HKV, cache.DKV
    G = cache.G
    HG = HQ // HKV
    had = bool(cache.rot) and DH >= 2 and (DH & (DH - 1)) == 0
    qrot = v19.rope_apply(qrow, pos % period, fc, fs, DH)
    krot = v19.rope_apply(krow, pos % period, fc, fs, DH)
    cache.append(krot, list(vrow), pos)
    L = pos + 1
    out = [0.0] * (HQ * DH)
    for h in range(HQ):
        hk = h // HG
        qh = np.array(qrot[h * DH:(h + 1) * DH], np.float32)
        if had:
            qh = fwht(qh)
        scores = [0.0] * L
        for g in range(cache.qgroups):
            j0 = g * G
            j1 = min(j0 + G, cache.qrows)
            qks = np.array([f32(qh[d] * cache.ks[g, hk, d]) for d in range(DH)], np.float32)
            qkz = f32(sum(f32(qh[d] * cache.kz[g, hk, d]) for d in range(DH)))
            for j in range(j0, j1):
                rr = j - j0
                kr = cache.kr[g, hk, rr]
                acc = f32(0.0)
                for d in range(DH):
                    acc = f32(acc + f32(qks[d] * float(cache.kcode[j, hk * DH + d])))
                scores[j] = f32(kr * f32(f32(acc + qkz) * f32(attn_scale)))
        for j in range(cache.qrows, L):
            krv = cache.kstage[j - cache.qrows, hk * DH:(hk + 1) * DH]
            acc = f32(0.0)
            for d in range(DH):
                acc = f32(acc + f32(qh[d] * krv[d]))
            scores[j] = f32(acc * f32(attn_scale))
        m = max(scores)
        e = [0.0 if (s - m) < -88.0 else f32(math.exp(s - m)) for s in scores]
        tot = sum(e)
        orow = np.zeros(DH, np.float32)
        for g in range(cache.qgroups):
            j0 = g * G
            j1 = min(j0 + G, cache.qrows)
            vc = cache.vc[g, hk, :]
            acc = np.zeros(DH, np.float32)
            esumz = f32(0.0)
            for j in range(j0, j1):
                rr = j - j0
                vsj = cache.vs[g, hk, rr]; vzj = cache.vz[g, hk, rr]
                ej = e[j]
                esumz = f32(esumz + f32(ej * vzj))
                we = f32(ej * vsj)
                acc = (acc + np.array(
                    [f32(we * float(cache.vcode[j, hk * DH + d])) for d in range(DH)], np.float32)).astype(np.float32)
            for d in range(DH):
                orow[d] = f32(orow[d] + f32(vc[d] * f32(acc[d] + esumz)))
        for j in range(cache.qrows, L):
            vr = cache.vstage[j - cache.qrows, hk * DH:(hk + 1) * DH]
            for d in range(DH):
                orow[d] = f32(orow[d] + f32(e[j] * vr[d]))
        if had:
            orow = fwht(orow)
        inv = f32(1.0 / tot)
        for d in range(DH):
            out[h * DH + d] = f32(orow[d] * inv)
    return out


def get_rope(period, DH):
    return v19.get_rope(period, DH)


def default_scale(DH):
    return float(np.float32(1.0) / np.sqrt(np.float32(DH)))


def relsq(a, b):
    num = sum((a[i] - b[i]) ** 2 for i in range(len(a)))
    den = sum(x * x for x in b)
    return num / den


def maxdiff(a, b):
    return max(abs(a[i] - b[i]) for i in range(len(a)))


def make_inputs(HQ, DH, DKV, T, qseed, kseed, vseed, outlier_ch0, outlier_scale=8.0, normal=False):
    qa = v14.kerna_rand_list(T * HQ * DH, qseed, 0.5)
    if normal:
        rk = [v14.kerna_rand_list(T * DKV, kseed + i, 0.15) for i in range(4)]
        rv = [v14.kerna_rand_list(T * DKV, vseed + i, 0.15) for i in range(4)]
        # sequential f32 additions, mirroring Kerna's a + b + c + d evaluation
        ka = [f32(f32(f32(rk[0][i] + rk[1][i]) + rk[2][i]) + rk[3][i]) for i in range(T * DKV)]
        vb = [f32(f32(f32(rv[0][i] + rv[1][i]) + rv[2][i]) + rv[3][i]) for i in range(T * DKV)]
        return qa, ka, vb
    kb = v14.kerna_rand_list(T * DKV, kseed, 0.4)
    vb = v14.kerna_rand_list(T * DKV, vseed, 0.4)
    ka = []
    for t in range(T):
        for d in range(DKV):
            x = kb[t * DKV + d]
            ka.append(f32(x * outlier_scale) if (outlier_ch0 and d == 0) else x)
    return qa, ka, vb


def replay_f32(qrow, ka, vb, T, CAP, DKV, HQ, period, scale):
    get_rope(period, len(qrow) // HQ)
    kf = [[0.0] * DKV for _ in range(CAP)]
    vf = [[0.0] * DKV for _ in range(CAP)]
    outs = {}
    o = None
    for t in range(T):
        o = v19.decode_f32(qrow, ka[t * DKV:(t + 1) * DKV], vb[t * DKV:(t + 1) * DKV],
                           kf, vf, t, period, scale, HQ)
        outs[t] = o
    return outs


def replay_kvarn(qrow, ka, vb, T, CAP, DKV, DH, HQ, period, scale, G, kb, vb_bits, rot):
    HKV = DKV // DH
    fc, fs = get_rope(period, DH)
    cache = KVarNCache(CAP, DKV, DH, HKV, G, kb, vb_bits, rot)
    outs = {}
    o = None
    for t in range(T):
        o = kvarn_decode(qrow, ka[t * DKV:(t + 1) * DKV], vb[t * DKV:(t + 1) * DKV],
                         cache, t, period, scale, HQ, fc, fs)
        outs[t] = o
    return outs, cache


def replay_pc4(qrow, ka, vb, T, CAP, DKV, DH, HQ, period, scale, G):
    HKV = DKV // DH
    fc, fs = get_rope(period, DH)
    cache = v110.Pc4Cache(CAP, DKV, DH, HKV, G)
    o = None
    for t in range(T):
        o = v110.pc4_decode(qrow, ka[t * DKV:(t + 1) * DKV], vb[t * DKV:(t + 1) * DKV],
                            cache, t, period, scale, HQ, fc, fs)
    return o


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
    src = ROOT / "tests" / "test_v115_ops.krn"
    rows = []

    def add(metric, kerna, ref, tol):
        # tol <= 0: relative metric with boundary-flip tolerance: the kernel is
        # compiled with FMA contraction / musl libm while the reference uses
        # glibc libm, so a 1-ULP difference in a rotated key or VarN scale can
        # flip one code sitting exactly on a rounding boundary; a flip moves a
        # relative metric by ~1e-4..1e-3 for large tiles -> allow 0.2% of ref.
        if tol <= 0:
            tol = max(5e-5, 2.0e-3 * abs(ref))
        d = abs(kerna - ref)
        rows.append({"metric": metric, "engine": "numpy", "kerna": kerna, "ref": ref,
                     "abs_diff": d, "tol": tol, "pass": d <= tol})

    with tempfile.TemporaryDirectory(prefix="kerna-v115-parity-") as td:
        binp = Path(td) / "test_v115_ops"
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

        # ---------------- MAIN: GQA 4:2, dh=16, DKV=32, CAP=64, tile=16, 64 tokens, 8x ch0 K outlier
        HQ, DH, DKV, CAP, G, T = 4, 16, 32, 64, 16, 64
        qa, ka, vb = make_inputs(HQ, DH, DKV, T, 1101, 1102, 1103, True, 8.0)
        qrow = qa[63 * 64:64 * 64]
        scale = f32(0.25)
        of = replay_f32(qrow, ka, vb, T, CAP, DKV, HQ, 64, scale)
        add("DEC_F32_SUM", float(kv["DEC_F32_SUM"]), float(sum(of[63])), 2e-4)
        for tag, kb, vbb, rot in (("DEC_KVARN", 4, 2, 1), ("DEC_KVARN_K8V2", 8, 2, 1),
                                  ("DEC_KVARN_K4V4", 4, 4, 1), ("DEC_KVARN_K4V4_NOROT", 4, 4, 0)):
            ok, cache_main = replay_kvarn(qrow, ka, vb, T, CAP, DKV, DH, HQ, 64, scale, G, kb, vbb, rot)
            add(f"{tag}_REL_L2_SQ", float(kv[f"{tag}_REL_L2_SQ"]), relsq(ok[63], of[63]), -1)
            add(f"{tag}_SUM", float(kv[f"{tag}_SUM"]), float(sum(ok[63])), 2e-4)
            if tag == "DEC_KVARN":
                add("DEC_KVARN_MAXDIFF", float(kv["DEC_KVARN_MAXDIFF"]), maxdiff(ok[63], of[63]), 5e-5)
                cache_kvarn = cache_main
        opc = replay_pc4(qrow, ka, vb, T, CAP, DKV, DH, HQ, 64, scale, G)
        add("DEC_PC4_REL_L2_SQ", float(kv["DEC_PC4_REL_L2_SQ"]), relsq(opc, of[63]), -1)
        add("DEC_PC4_MAXDIFF", float(kv["DEC_PC4_MAXDIFF"]), maxdiff(opc, of[63]), 5e-5)
        add("DEC_PC4_SUM", float(kv["DEC_PC4_SUM"]), float(sum(opc)), 2e-4)
        add("DEC_GALA_SUM_vs_f32", float(kv["DEC_GALA_SUM"]), float(sum(of[63])), 2e-3)
        add("DEC_GALA_F16_SUM_vs_f32", float(kv["DEC_GALA_F16_SUM"]), float(sum(of[63])), 2e-3)

        # partial tile (8 tokens: exact stage) and tile boundary (16 tokens: cached)
        of8 = replay_f32(qrow, ka, vb, 8, CAP, DKV, HQ, 64, scale)
        ok8, _ = replay_kvarn(qrow, ka, vb, 8, CAP, DKV, DH, HQ, 64, scale, G, 4, 2, 1)
        add("PARTIAL8_KVARN_REL_L2_SQ", float(kv["PARTIAL8_KVARN_REL_L2_SQ"]), relsq(ok8[7], of8[7]), -1)
        add("PARTIAL8_KVARN_SUM", float(kv["PARTIAL8_KVARN_SUM"]), float(sum(ok8[7])), 2e-4)
        of16 = replay_f32(qrow, ka, vb, 16, CAP, DKV, HQ, 64, scale)
        ok16, _ = replay_kvarn(qrow, ka, vb, 16, CAP, DKV, DH, HQ, 64, scale, G, 4, 2, 1)
        add("TILE16_KVARN_REL_L2_SQ", float(kv["TILE16_KVARN_REL_L2_SQ"]), relsq(ok16[15], of16[15]), -1)
        add("TILE16_KVARN_SUM", float(kv["TILE16_KVARN_SUM"]), float(sum(ok16[15])), 2e-4)

        # ---------------- OUT10: same fixture, 10x channel-0 K outlier
        qa, ka, vb = make_inputs(HQ, DH, DKV, T, 1101, 1102, 1103, True, 10.0)
        qrow = qa[63 * 64:64 * 64]
        of = replay_f32(qrow, ka, vb, T, CAP, DKV, HQ, 64, scale)
        add("OUT10_F32_SUM", float(kv["OUT10_F32_SUM"]), float(sum(of[63])), 2e-4)
        for tag, kb, vbb, rot in (("OUT10_KVARN", 4, 2, 1), ("OUT10_KVARN_K4V4", 4, 4, 1),
                                  ("OUT10_KVARN_K4V4_NOROT", 4, 4, 0)):
            ok, _ = replay_kvarn(qrow, ka, vb, T, CAP, DKV, DH, HQ, 64, scale, G, kb, vbb, rot)
            add(f"{tag}_REL_L2_SQ", float(kv[f"{tag}_REL_L2_SQ"]), relsq(ok[63], of[63]), -1)
            add(f"{tag}_SUM", float(kv[f"{tag}_SUM"]), float(sum(ok[63])), 2e-4)
        opc = replay_pc4(qrow, ka, vb, T, CAP, DKV, DH, HQ, 64, scale, G)
        add("OUT10_PC4_REL_L2_SQ", float(kv["OUT10_PC4_REL_L2_SQ"]), relsq(opc, of[63]), -1)
        add("OUT10_PC4_SUM", float(kv["OUT10_PC4_SUM"]), float(sum(opc)), 2e-4)
        add("OUT10_GALA_SUM_vs_f32", float(kv["OUT10_GALA_SUM"]), float(sum(of[63])), 2e-3)

        # ---------------- NRM: normal-like (sum of 4 uniforms)
        qa, ka, vb = make_inputs(HQ, DH, DKV, T, 1101, 2101, 2201, False, normal=True)
        qrow = qa[63 * 64:64 * 64]
        of = replay_f32(qrow, ka, vb, T, CAP, DKV, HQ, 64, scale)
        add("NRM_F32_SUM", float(kv["NRM_F32_SUM"]), float(sum(of[63])), 2e-4)
        for tag, kb, vbb, rot in (("NRM_KVARN", 4, 2, 1), ("NRM_KVARN_K4V4", 4, 4, 1),
                                  ("NRM_KVARN_K4V4_NOROT", 4, 4, 0)):
            ok, _ = replay_kvarn(qrow, ka, vb, T, CAP, DKV, DH, HQ, 64, scale, G, kb, vbb, rot)
            add(f"{tag}_REL_L2_SQ", float(kv[f"{tag}_REL_L2_SQ"]), relsq(ok[63], of[63]), -1)
            add(f"{tag}_SUM", float(kv[f"{tag}_SUM"]), float(sum(ok[63])), 2e-4)
        opc = replay_pc4(qrow, ka, vb, T, CAP, DKV, DH, HQ, 64, scale, G)
        add("NRM_PC4_REL_L2_SQ", float(kv["NRM_PC4_REL_L2_SQ"]), relsq(opc, of[63]), -1)
        add("NRM_PC4_SUM", float(kv["NRM_PC4_SUM"]), float(sum(opc)), 2e-4)
        add("NRM_GALA_SUM_vs_f32", float(kv["NRM_GALA_SUM"]), float(sum(of[63])), 2e-3)

        # ---------------- TAIL160: default tile=128, CAP=160 -> 1 full tile + 32-row tail
        T2, CAP2, G2 = 160, 160, 128
        qa2, ka2, vb2 = make_inputs(HQ, DH, DKV, T2, 3101, 3102, 3103, False)
        qrow2 = qa2[159 * 64:160 * 64]
        of2 = replay_f32(qrow2, ka2, vb2, T2, CAP2, DKV, HQ, 160, scale)
        add("TAIL160_F32_SUM", float(kv["TAIL160_F32_SUM"]), float(sum(of2[159])), 2e-4)
        ok2, cache_tail = replay_kvarn(qrow2, ka2, vb2, T2, CAP2, DKV, DH, HQ, 160, scale, G2, 4, 2, 1)
        add("TAIL128_KVARN_REL_L2_SQ", float(kv["TAIL128_KVARN_REL_L2_SQ"]),
            relsq(ok2[127], of2[127]), -1)
        add("TAIL160_KVARN_REL_L2_SQ", float(kv["TAIL160_KVARN_REL_L2_SQ"]),
            relsq(ok2[159], of2[159]), -1)
        add("TAIL160_KVARN_MAXDIFF", float(kv["TAIL160_KVARN_MAXDIFF"]),
            maxdiff(ok2[159], of2[159]), 5e-5)
        add("TAIL160_KVARN_SUM", float(kv["TAIL160_KVARN_SUM"]), float(sum(ok2[159])), 2e-4)

        # ---------------- head-dim paths
        for tag, (HQh, DHh, DKVh, CAPh, Gh, Tt, qs, ks, vs, kb, vbb, period) in {
            "DH8": (2, 8, 16, 32, 8, 32, 1111, 1112, 1113, 4, 2, 32),
            "DH12": (2, 12, 24, 32, 8, 32, 1121, 1122, 1123, 4, 4, 32),
            "DH32": (2, 32, 64, 32, 8, 32, 1131, 1132, 1133, 4, 2, 32),
        }.items():
            qah, kah, vbh = make_inputs(HQh, DHh, DKVh, Tt, qs, ks, vs, False)
            qrowh = qah[(Tt - 1) * HQh * DHh:Tt * HQh * DHh]
            sc = f32(default_scale(DHh))
            ofh = replay_f32(qrowh, kah, vbh, Tt, CAPh, DKVh, HQh, period, sc)
            okh, _ = replay_kvarn(qrowh, kah, vbh, Tt, CAPh, DKVh, DHh, HQh, period, sc, Gh, kb, vbb, 1)
            add(f"{tag}_F32_SUM", float(kv[f"{tag}_F32_SUM"]), float(sum(ofh[Tt - 1])), 2e-4)
            add(f"{tag}_KVARN_REL_L2_SQ", float(kv[f"{tag}_KVARN_REL_L2_SQ"]),
                relsq(okh[Tt - 1], ofh[Tt - 1]), -1)
            add(f"{tag}_KVARN_SUM", float(kv[f"{tag}_KVARN_SUM"]), float(sum(okh[Tt - 1])), 2e-4)

        # ---------------- f16 metadata round-trip (kvar main + tail caches)
        mism = 0
        nmeta = 0
        for cache in (cache_kvarn, cache_tail):
            for v in cache.meta_values:
                nmeta += 1
                if float(np.float16(v).astype(np.float32)) != f16_round(v):
                    mism += 1
        rows.append({"metric": "F16_META_ROUNDTRIP_MISMATCH", "engine": "numpy",
                     "kerna": float(nmeta), "ref": 0.0, "abs_diff": 0.0, "tol": 0.0, "pass": mism == 0})

    ok = all(x["pass"] for x in rows)
    n = len(rows)
    worst = max((x["abs_diff"] for x in rows), default=0.0)
    print(f"engines: numpy=yes | threads={args.threads}")
    print(f"\n{'metric':<34} {'Kerna':>15} {'reference':>15} {'abs_diff':>11} {'tol':>9}  result")
    for x in rows:
        print(f"{x['metric']:<34} {x['kerna']:>15.7g} {x['ref']:>15.7g} "
              f"{x['abs_diff']:>11.3e} {x['tol']:>9.1e}  {'PASS' if x['pass'] else 'FAIL'}")
    print(f"\nparity: {sum(x['pass'] for x in rows)}/{n} pass, max abs diff {worst:.3e}")
    print("V115_PARITY_PASS" if ok else "V115_PARITY_FAIL")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "passed": ok, "rows": rows, "numpy_available": True,
            "kvarn_note": (
                "Hadamard channel rotation + 4-iteration log-domain VarN dual-scaling (log scales "
                "clamped [-0.3,10], variance clamp [1e-8,1e8], best-imbalance snapshot) + asymmetric "
                "RTN K per channel / V per token with f16 folded scales, residual per-axis f16 scale, "
                "codes encoded against the f16-rounded stored metadata, tail tile flushed at CAP-1"),
        }, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
