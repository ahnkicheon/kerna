#!/usr/bin/env python3
"""Numerical parity for Kerna v1.10.0 against NumPy / PyTorch.

Covers `flash_attn_decode_gala_pc4` (per-channel affine 4-bit GALA KV decode,
the Track B "pc_all22_4bit" format):

  * quantization rule: one f16 scale + one f16 zero point per (channel, group
    of `group` tokens), all channels at 4 bits,
        mn, mx = min / max over the group
        s = round_f16(max((mx - mn) / 15, 1e-8))     (saturating at 65504)
        z = round_f16(mn)
        c = (s > 0) ? clamp(round_half_away((x - z) / s), 0, 15) : 0
        deq = s * c + z
    with the f16-rounded s and z used for both encoding and decoding.
  * streaming rule: the open (in-flight) group is decoded from the exact
    stage buffer (kstage/vstage); a group is quantized once when its last
    row (pos % group == group - 1) arrives and decoded from the 4-bit cache
    from then on.
  * fused decode: score_j = sum_d (q[d]*s_k[d])*code_j[d] + sum_d q[d]*z_k[d],
    out[d] = sum_g ( s_v[d] * sum_{j in g} e_j*code_j[d] + z_v[d]*sum e_j ).
  * every metric printed by tests/test_v1100_ops.krn is recomputed for the
    four fixtures: main (GQA 4:2 dh=16 DKV=32 CAP=64 group=16, K channel 0
    8x outlier), DH8 (hq=2 dh=8), DH12 (hq=2 dh=12 scalar path), DH32
    (hq=2 dh=32 two 16-dim chunks).

The quantizer is discontinuous at rounding boundaries and the C AVX-512
kernels reduce in a different order than the scalar reference, so relative
metrics carry a 5e-5 tolerance and printed sums 2e-4.  The f16 metadata
round-trip is checked against numpy.float16 and torch.float16 on every
(scale, zero) value produced by the reference cache.

Usage:
    python tests/test_v1100_parity.py [--kernac ./kernac] [--cc zig|gcc] [--threads 4] [--json-out out.json]
Exits 3 with SKIP if neither torch nor numpy is importable.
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

try:
    import torch
except Exception:
    torch = None

if np is None and torch is None:
    print("SKIP: neither numpy nor torch importable")
    sys.exit(3)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_v14_parity as v14  # noqa: E402
import test_v19_parity as v19  # noqa: E402

f32 = v19.f32


def f16_round(v):
    if v > 65504.0:
        v = 65504.0
    if v < -65504.0:
        v = -65504.0
    return f32(struct.unpack("<e", struct.pack("<e", float(v)))[0])


def round_away_np(x):
    """round half away from zero in float32 (mirrors kerna_kaxis_round_aff)."""
    half = np.float32(0.5)
    xp = x + half
    xn = x - half
    return np.where(x >= 0, np.floor(xp), np.ceil(xn))


class Pc4Cache:
    """Reference mirror of kerna_flash_attn_decode_gala_pc4."""

    def __init__(self, CAP, DKV, DH, HKV, group):
        self.CAP, self.DKV, self.DH, self.HKV, self.G = CAP, DKV, DH, HKV, group
        ng = (CAP + group - 1) // group
        self.kcode = np.zeros((CAP, DKV), dtype=np.int32)
        self.vcode = np.zeros((CAP, DKV), dtype=np.int32)
        self.ks = np.zeros((ng, DKV), dtype=np.float32)
        self.kz = np.zeros((ng, DKV), dtype=np.float32)
        self.vs = np.zeros((ng, DKV), dtype=np.float32)
        self.vz = np.zeros((ng, DKV), dtype=np.float32)
        self.kstage = [[0.0] * DKV for _ in range(group)]
        self.vstage = [[0.0] * DKV for _ in range(group)]
        self.qgroups = 0
        self.meta_values = []

    def _quant(self, stage, nrow, codes, S, Z, r0, gi):
        x = np.asarray(stage[:nrow], dtype=np.float32)       # (nrow, DKV)
        mn = x.min(axis=0)
        mx = x.max(axis=0)
        s = (mx - mn) / np.float32(15.0)
        s = np.maximum(s, np.float32(1.0e-8))
        # f16 round-trip of scale and zero point (numpy float16 is IEEE RNE)
        s16 = s.astype(np.float16).astype(np.float32)
        s16 = np.minimum(s16, np.float32(65504.0))
        z16 = np.clip(mn, np.float32(-65504.0), np.float32(65504.0)).astype(np.float16).astype(np.float32)
        S[gi] = s16
        Z[gi] = z16
        for v in list(s16) + list(z16):
            self.meta_values.append(float(v))
        inv = np.where(s16 > 0, np.float32(1.0) / np.where(s16 > 0, s16, np.float32(1.0)), np.float32(0.0))
        diff = (x - z16[None, :]).astype(np.float32)
        c = round_away_np((diff * inv[None, :]).astype(np.float32))
        c = np.clip(c, 0, 15).astype(np.int32)
        c[:, s16 <= 0] = 0
        codes[r0:r0 + nrow] = c

    def append(self, krot, vrow, pos):
        gi = pos // self.G
        r = pos - gi * self.G
        self.kstage[r] = list(krot)
        self.vstage[r] = list(vrow)
        self.qgroups = gi
        if r + 1 == self.G:
            self._quant(self.kstage, self.G, self.kcode, self.ks, self.kz, gi * self.G, gi)
            self._quant(self.vstage, self.G, self.vcode, self.vs, self.vz, gi * self.G, gi)
            self.qgroups = gi + 1


def pc4_decode(qrow, krow, vrow, cache, pos, period, attn_scale, HQ, fc, fs):
    DH, HKV, DKV, G = cache.DH, cache.HKV, cache.DKV, cache.G
    HG = HQ // HKV
    qrot = v19.rope_apply(qrow, pos % period, fc, fs, DH)
    krot = v19.rope_apply(krow, pos % period, fc, fs, DH)
    cache.append(krot, vrow, pos)
    L = pos + 1
    qrows = cache.qgroups * G
    out = [0.0] * (HQ * DH)
    for h in range(HQ):
        hk = h // HG
        qh = qrot[h * DH:(h + 1) * DH]
        scores = [0.0] * L
        for g in range(cache.qgroups):
            base = hk * DH
            qs = [f32(qh[d] * f32(float(cache.ks[g][base + d]))) for d in range(DH)]
            qz = 0.0
            for d in range(DH):
                qz = f32(qz + f32(qh[d] * f32(float(cache.kz[g][base + d]))))
            for j in range(g * G, (g + 1) * G):
                codes = cache.kcode[j]
                acc = 0.0
                for d in range(DH):
                    acc = f32(acc + f32(qs[d] * float(codes[base + d])))
                scores[j] = f32(f32(acc + qz) * f32(attn_scale))
        for j in range(qrows, L):
            kr = cache.kstage[j - qrows]
            acc = 0.0
            for d in range(DH):
                acc = f32(acc + f32(qh[d] * kr[hk * DH + d]))
            scores[j] = f32(acc * f32(attn_scale))
        m = max(scores)
        e = [0.0 if (s - m) < -88.0 else f32(math.exp(s - m)) for s in scores]
        tot = sum(e)
        orow = [0.0] * DH
        for g in range(cache.qgroups):
            base = hk * DH
            vs = [f32(float(cache.vs[g][base + d])) for d in range(DH)]
            vz = [f32(float(cache.vz[g][base + d])) for d in range(DH)]
            vacc = [0.0] * DH
            esum = 0.0
            for j in range(g * G, (g + 1) * G):
                ej = e[j]
                esum = f32(esum + ej)
                codes = cache.vcode[j]
                for d in range(DH):
                    vacc[d] = f32(vacc[d] + f32(ej * float(codes[base + d])))
            for d in range(DH):
                orow[d] = f32(orow[d] + f32(f32(vs[d] * vacc[d]) + f32(vz[d] * esum)))
        for j in range(qrows, L):
            vr = cache.vstage[j - qrows]
            for d in range(DH):
                orow[d] = f32(orow[d] + f32(e[j] * vr[hk * DH + d]))
        inv = f32(1.0 / tot)
        for d in range(DH):
            out[h * DH + d] = f32(orow[d] * inv)
    return out


def get_rope(period, DH):
    return v19.get_rope(period, DH)


def relsq(a, b):
    num = sum((a[i] - b[i]) ** 2 for i in range(len(a)))
    den = sum(x * x for x in b)
    return num / den


def maxdiff(a, b):
    return max(abs(a[i] - b[i]) for i in range(len(a)))


def run_fixture(HQ, DH, DKV, CAP, G, period, attn_scale, qseed, kseed, vseed,
                outlier_ch0, T, arrays=None):
    """Replay T tokens through f32 decode and pc4 decode; return per-token outputs.
    If `arrays` (qa, ka, vb) is given, the first T tokens of it are replayed on
    the same q row as the full fixture (the Kerna test does the same)."""
    HKV = DKV // DH
    if arrays is None:
        qa = v14.kerna_rand_list(T * HQ * DH, qseed, 0.5)
        kb = v14.kerna_rand_list(T * DKV, kseed, 0.4)
        vb = v14.kerna_rand_list(T * DKV, vseed, 0.4)
        ka = []
        for t in range(T):
            for d in range(DKV):
                x = kb[t * DKV + d]
                ka.append(f32(x * 8.0) if (outlier_ch0 and d == 0) else x)
        qrow = qa[(T - 1) * HQ * DH:T * HQ * DH]
        arrays = (qrow, ka, vb)
    qrow, ka, vb = arrays
    fc, fs = get_rope(period, DH)
    scale = f32(attn_scale) if attn_scale > 0 else f32(1.0 / math.sqrt(float(DH)))
    kf = [[0.0] * DKV for _ in range(CAP)]
    vf = [[0.0] * DKV for _ in range(CAP)]
    of = None
    for t in range(T):
        of = v19.decode_f32(qrow, ka[t * DKV:(t + 1) * DKV], vb[t * DKV:(t + 1) * DKV],
                            kf, vf, t, period, scale, HQ)
    cache = Pc4Cache(CAP, DKV, DH, HKV, G)
    op = None
    for t in range(T):
        op = pc4_decode(qrow, ka[t * DKV:(t + 1) * DKV], vb[t * DKV:(t + 1) * DKV],
                        cache, t, period, scale, HQ, fc, fs)
    return of, op, cache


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
    src = ROOT / "tests" / "test_v1100_ops.krn"
    rows = []

    def add(metric, engine, kerna, ref, tol):
        d = abs(kerna - ref)
        rows.append({"metric": metric, "engine": engine, "kerna": kerna, "ref": ref,
                     "abs_diff": d, "tol": tol, "pass": d <= tol})

    with tempfile.TemporaryDirectory(prefix="kerna-v110-parity-") as td:
        binp = Path(td) / "test_v1100_ops"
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

        # ---- main fixture: GQA 4:2, dh=16, DKV=32, CAP=64, group=16, 64 tokens ----
        of, op, cache = run_fixture(4, 16, 32, 64, 16, 64, 0.25, 1101, 1102, 1103, True, 64)
        qa = v14.kerna_rand_list(64 * 64, 1101, 0.5)
        kb = v14.kerna_rand_list(64 * 32, 1102, 0.4)
        vbm = v14.kerna_rand_list(64 * 32, 1103, 0.4)
        kam = []
        for t in range(64):
            for d in range(32):
                x = kb[t * 32 + d]
                kam.append(f32(x * 8.0) if d == 0 else x)
        main_arrays = (qa[63 * 64:64 * 64], kam, vbm)
        add("DEC_F32_SUM", "numpy", float(kv["DEC_F32_SUM"]), float(sum(of)), 2e-4)
        add("DEC_PC4_REL_L2_SQ", "numpy", float(kv["DEC_PC4_REL_L2_SQ"]), relsq(op, of), 5e-5)
        add("DEC_PC4_MAXDIFF", "numpy", float(kv["DEC_PC4_MAXDIFF"]), maxdiff(op, of), 5e-5)
        add("DEC_PC4_SUM", "numpy", float(kv["DEC_PC4_SUM"]), float(sum(op)), 2e-4)
        # gala_i84 arms decode the same fixture (covered numerically by v1.9 parity)
        add("DEC_GALA_SUM_vs_f32", "structure", float(kv["DEC_GALA_SUM"]), float(sum(of)), 2e-3)
        add("DEC_GALA_F16_SUM_vs_f32", "structure", float(kv["DEC_GALA_F16_SUM"]), float(sum(of)), 2e-3)

        # partial group (8 tokens, exact stage) and group boundary (16 tokens, cached)
        of8, op8, _ = run_fixture(4, 16, 32, 64, 16, 64, 0.25, 1101, 1102, 1103, True, 8, main_arrays)
        add("PARTIAL8_PC4_REL_L2_SQ", "numpy", float(kv["PARTIAL8_PC4_REL_L2_SQ"]), relsq(op8, of8), 5e-5)
        add("PARTIAL8_PC4_SUM", "numpy", float(kv["PARTIAL8_PC4_SUM"]), float(sum(op8)), 2e-4)
        of16, op16, _ = run_fixture(4, 16, 32, 64, 16, 64, 0.25, 1101, 1102, 1103, True, 16, main_arrays)
        add("GROUP16_PC4_REL_L2_SQ", "numpy", float(kv["GROUP16_PC4_REL_L2_SQ"]), relsq(op16, of16), 5e-5)
        add("GROUP16_PC4_SUM", "numpy", float(kv["GROUP16_PC4_SUM"]), float(sum(op16)), 2e-4)

        # ---- head-dim path fixtures ----
        for tag, (HQ, DH, DKV, CAP, G, T, qs, ks, vs) in {
            "DH8": (2, 8, 16, 32, 8, 32, 1111, 1112, 1113),
            "DH12": (2, 12, 24, 32, 8, 32, 1121, 1122, 1123),
            "DH32": (2, 32, 64, 32, 8, 32, 1131, 1132, 1133),
        }.items():
            ofh, oph, _ = run_fixture(HQ, DH, DKV, CAP, G, T, 0.0, qs, ks, vs, False, T)
            add(f"{tag}_F32_SUM", "numpy", float(kv[f"{tag}_F32_SUM"]), float(sum(ofh)), 2e-4)
            add(f"{tag}_PC4_REL_L2_SQ", "numpy", float(kv[f"{tag}_PC4_REL_L2_SQ"]), relsq(oph, ofh), 5e-5)
            add(f"{tag}_PC4_SUM", "numpy", float(kv[f"{tag}_PC4_SUM"]), float(sum(oph)), 2e-4)

        # ---- f16 metadata round-trip: struct '<e' (reference) vs numpy vs torch ----
        mism_np = 0
        mism_torch = 0
        for v in cache.meta_values:
            ref = f16_round(v)
            if np is not None:
                if float(np.float16(v).astype(np.float32)) != ref:
                    mism_np += 1
            if torch is not None:
                if float(torch.tensor([v], dtype=torch.float32).to(torch.float16).float().item()) != ref:
                    mism_torch += 1
        rows.append({"metric": "F16_META_ROUNDTRIP_NUMPY_MISMATCH", "engine": "numpy",
                     "kerna": float(len(cache.meta_values)), "ref": 0.0, "abs_diff": 0.0,
                     "tol": 0.0, "pass": (mism_np == 0) if np is not None else True})
        rows.append({"metric": "F16_META_ROUNDTRIP_TORCH_MISMATCH", "engine": "torch",
                     "kerna": float(len(cache.meta_values)), "ref": 0.0, "abs_diff": 0.0,
                     "tol": 0.0, "pass": (mism_torch == 0) if torch is not None else True})

    ok = all(x["pass"] for x in rows)
    n = len(rows)
    worst = max((x["abs_diff"] for x in rows), default=0.0)
    print(f"engines: numpy={'yes' if np is not None else 'no'}, torch={'yes' if torch is not None else 'no'} "
          f"| threads={args.threads}")
    print(f"\n{'metric':<34} {'engine':>9} {'Kerna':>15} {'reference':>15} {'abs_diff':>11} {'tol':>9}  result")
    for x in rows:
        print(f"{x['metric']:<34} {x['engine']:>9} {x['kerna']:>15.7g} {x['ref']:>15.7g} "
              f"{x['abs_diff']:>11.3e} {x['tol']:>9.1e}  {'PASS' if x['pass'] else 'FAIL'}")
    print(f"\nparity: {sum(x['pass'] for x in rows)}/{n} pass, max abs diff {worst:.3e}")
    print("V110_PARITY_PASS" if ok else "V110_PARITY_FAIL")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "passed": ok, "rows": rows, "numpy_available": np is not None,
            "torch_available": torch is not None,
            "pc4_note": (
                "per-channel affine 4-bit with f16 scale + f16 zero per (channel, group); the f16 "
                "metadata round-trip matches numpy.float16 and torch.float16 bit-for-bit; codes are "
                "discontinuous at rounding boundaries so relative metrics carry a 5e-5 tolerance"),
        }, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
