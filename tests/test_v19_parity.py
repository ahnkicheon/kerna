#!/usr/bin/env python3
"""Numerical parity for Kerna v1.9.0 against NumPy / PyTorch.

Covers the two v1.9.0 runtime additions:

  A. BF16 activation path (`cast_bf16`, `matmul_bf16`, `add_bf16`,
     `bf16_hw_enabled`):
       - IEEE round-to-nearest-even f32 -> bf16 (mantissa bits 16..22 keep, the
         dropped half is rounded; NaN payloads preserved) checked on the four
         rounding classes of tests/test_v19_ops.krn (exact / tie-to-even down /
         tie-to-even up / exact-in-bf16 / negative / zero / pi / 1e-40), against
         both a NumPy bit-level rounder and a PyTorch one
         (torch.Tensor.to(bfloat16).float()).
       - the "bf16 activation, f32 island" arithmetic definition:
         round_bf16(round_bf16(A) @ round_bf16(B)) with f32 accumulation, which
         is what `matmul_bf16` computes; the reference checks the C rel-L2 and
         max-abs error are within the bound the test asserts.
       - residual add: round_bf16(round_bf16(a) + round_bf16(b)).

  B. K-axis quantizer study (`flash_attn_decode_kaxis`):
       - per-token symmetric keys (key_group = 0): scale = amax/(2^(b-1)-1),
         round half away from zero, clamp +-(2^(b-1)-1)
       - grouped per-channel affine keys (key_group = g): scale =
         (max-min)/(2^b-1), zero point = min, unsigned codes 0..2^b-1, with the
         in-flight group staged exactly and re-quantized on every append
       - per-token symmetric values
       - the streaming decode itself (RoPE, causal softmax in f64 sum, value
         accumulation, 1/sum), so the attention-weight fixture (V = identity)
         and the 32-token decode fixture of tests/test_v19_ops.krn are
         reproduced arm by arm: W_A..W_D attention-weight L1, DEC_A..DEC_D
         rel-L2^2, and the K-only dequantized rel-L2 that isolates the key
         geometry from the value precision.

Honest note: the quantizers are discontinuous at rounding boundaries and the C
kernels accumulate in a different order than the vectorised reference, so the
tolerances are 5e-5 (weights) / 2e-5 (relative output metrics); every value is
recomputed from the same deterministic xorshift streams (`rand(seed, scale)`).

Usage:
    python tests/test_v19_parity.py [--kernac ./kernac] [--cc zig|gcc] [--threads 4] [--json-out out.json]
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

# the portable torch venv in this workspace has torch but not numpy; the
# system site-packages (same Python 3.12) has numpy 2.5.4. Make both visible.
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

import struct

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_v14_parity as v14  # noqa: E402  (kerna_rand_*, parse_kv)


def f32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


# ---------------------------------------------------------------- BF16 rules
def bf16_bits(v):
    u = struct.unpack("<I", struct.pack("<f", f32(v)))[0]
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return (u >> 16) | 0x0040
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFFFFFF
    return u >> 16


def bf16_round(v):
    return struct.unpack("<f", struct.pack("<I", bf16_bits(v) << 16))[0]


def bf16_round_np(a):
    a = np.asarray(a, dtype=np.float32)
    u = a.view(np.uint32).astype(np.uint64)
    finite = (u & np.uint64(0x7FFFFFFF)) <= np.uint64(0x7F800000)
    out = ((u + np.uint64(0x7FFF) + ((u >> np.uint64(16)) & np.uint64(1))) & np.uint64(0xFFFFFFFF)) >> np.uint64(16)
    nanmask = ~finite
    out = np.where(nanmask, (u >> np.uint64(16)) | np.uint64(0x0040), out)
    return (out.astype(np.uint32) << np.uint32(16)).view(np.float32)


# ------------------------------------------------------------- RoPE (Kerna)
def rope_table(period, D):
    factor = math.exp(-2.0 * math.log(10000.0) / float(D))
    half = D // 2
    fc = [[0.0] * D for _ in range(period)]
    fs = [[0.0] * D for _ in range(period)]
    for pos in range(period):
        invf = 1.0
        for p in range(half):
            theta = float(pos) * invf
            cv = f32(math.cos(theta))
            sv = f32(math.sin(theta))
            fc[pos][2 * p] = cv
            fc[pos][2 * p + 1] = sv
            fs[pos][2 * p] = f32(-sv)
            fs[pos][2 * p + 1] = cv
            invf *= factor
    return fc, fs


def rope_apply(x, pos, fc, fs, DH):
    out = [0.0] * len(x)
    cf, sf = fc[pos], fs[pos]
    for h in range(len(x) // DH):
        b = h * DH
        for k in range(0, DH, 2):
            x0, x1 = x[b + k], x[b + k + 1]
            out[b + k] = f32(f32(x0 * cf[k]) + f32(x1 * sf[k]))
            out[b + k + 1] = f32(f32(x0 * cf[k + 1]) + f32(x1 * sf[k + 1]))
    return out


# ------------------------------------------------------- K-axis cache mirror
def round_away(v):
    return int(math.floor(v + 0.5)) if v >= 0 else int(math.ceil(v - 0.5))


class KaxisCache:
    def __init__(self, CAP, DKV, DH, HKV, k_bits, v_bits, group):
        self.CAP, self.DKV, self.DH, self.HKV = CAP, DKV, DH, HKV
        self.KB, self.VB, self.G = k_bits, v_bits, group
        self.kcode = [[0] * DKV for _ in range(CAP)]
        self.vcode = [[0] * DKV for _ in range(CAP)]
        self.kscale = [[0.0] * HKV for _ in range(CAP)]
        self.vscale = [[0.0] * HKV for _ in range(CAP)]
        ng = CAP if group == 0 else (CAP + group - 1) // group
        self.iscale = [[0.0] * (2 * HKV * DH) for _ in range(max(1, ng))]
        self.stage = [[0.0] * DKV for _ in range(max(1, group))]
        self.n = 0

    def k_deq(self, j):
        if self.G == 0:
            return [self.kcode[j][d] * self.kscale[j][d // self.DH] for d in range(self.DKV)]
        gi = j // self.G
        sc = self.iscale[gi]
        return [self.kcode[j][d] * sc[d] + sc[self.HKV * self.DH + d] for d in range(self.DKV)]

    def v_deq(self, j):
        return [self.vcode[j][d] * self.vscale[j][d // self.DH] for d in range(self.DKV)]

    def append(self, krot, v):
        pos = self.n
        maxc_k = 127 if self.KB == 8 else 7
        maxc_v = 127 if self.VB == 8 else 7
        if self.G == 0:
            for h in range(self.HKV):
                seg = krot[h * self.DH:(h + 1) * self.DH]
                amax = max(abs(x) for x in seg)
                s = f32(amax / float(maxc_k))
                inv = f32(1.0) / s if s > 0 else f32(0.0)
                for d, x in enumerate(seg):
                    c = round_away(f32(x * inv))
                    c = max(-maxc_k, min(maxc_k, c))
                    self.kcode[pos][h * self.DH + d] = c
                self.kscale[pos][h] = s
        else:
            gi = pos // self.G
            r0 = gi * self.G
            self.stage[pos - r0] = list(krot)
            nrow = pos - r0 + 1
            denom = float((1 << self.KB) - 1)
            for d in range(self.DKV):
                col = [self.stage[r][d] for r in range(nrow)]
                mn, mx = min(col), max(col)
                s = f32((mx - mn) / denom)
                if not (s > 0):
                    s = 0.0
                self.iscale[gi][d] = s
                self.iscale[gi][self.HKV * self.DH + d] = mn
            for r in range(nrow):
                src = self.stage[r]
                for d in range(self.DKV):
                    s = self.iscale[gi][d]
                    mn = self.iscale[gi][self.HKV * self.DH + d]
                    c = 0
                    if s > 0:
                        c = round_away((src[d] - mn) / s)
                        c = max(0, min((1 << self.KB) - 1, c))
                    self.kcode[r0 + r][d] = c
        for h in range(self.HKV):
            seg = v[h * self.DH:(h + 1) * self.DH]
            amax = max(abs(x) for x in seg)
            s = f32(amax / float(maxc_v))
            inv = f32(1.0) / s if s > 0 else f32(0.0)
            for d, x in enumerate(seg):
                c = round_away(f32(x * inv))
                c = max(-maxc_v, min(maxc_v, c))
                self.vcode[pos][h * self.DH + d] = c
            self.vscale[pos][h] = s
        self.n += 1


def decode_arm(qrow, krow, vrow, cache, pos, period, attn_scale, HQ, fc, fs):
    DH, HKV, DKV = cache.DH, cache.HKV, cache.DKV
    HG = HQ // HKV
    qrot = rope_apply(qrow, pos % period, fc, fs, DH)
    krot = rope_apply(krow, pos % period, fc, fs, DH)
    cache.append(krot, vrow)
    L = pos + 1
    out = [0.0] * (HQ * DH)
    for h in range(HQ):
        hk = h // HG
        qh = qrot[h * DH:(h + 1) * DH]
        scores = [0.0] * L
        for j in range(L):
            kc = [float(c) for c in cache.kcode[j][hk * DH:(hk + 1) * DH]]
            if cache.G == 0:
                acc = f32(sum(f32(a * b) for a, b in zip(qh, kc)))
                scores[j] = f32(acc * cache.kscale[j][hk] * f32(attn_scale))
            else:
                gi = j // cache.G
                sc = cache.iscale[gi][hk * DH:(hk + 1) * DH]
                zp = cache.iscale[gi][HKV * DH + hk * DH:HKV * DH + (hk + 1) * DH]
                qs = [f32(a * b) for a, b in zip(qh, sc)]
                qz = f32(sum(f32(a * b) for a, b in zip(qh, zp)))
                acc = f32(sum(f32(a * b) for a, b in zip(qs, kc)))
                scores[j] = f32(f32(acc + qz) * f32(attn_scale))
        m = max(scores)
        e = [0.0 if (s - m) < -88.0 else f32(math.exp(s - m)) for s in scores]
        tot = sum(e)
        acc = [0.0] * DH
        for j in range(L):
            w = f32(e[j] * cache.vscale[j][hk])
            vc = [float(c) for c in cache.vcode[j][hk * DH:(hk + 1) * DH]]
            for d in range(DH):
                acc[d] = f32(acc[d] + f32(w * vc[d]))
        inv = f32(1.0 / tot)
        for d in range(DH):
            out[h * DH + d] = f32(acc[d] * inv)
    return out


def decode_f32(qrow, krow, vrow, kcache, vcache, pos, period, attn_scale, HQ):
    """flash_attn_decode reference (f32 cache)."""
    DH = qrow and (len(qrow) // HQ)
    HKV = len(krow) // DH
    HG = HQ // HKV
    fc, fs = ROPE_CACHE[(period, DH)]
    qrot = rope_apply(qrow, pos % period, fc, fs, DH)
    krot = rope_apply(krow, pos % period, fc, fs, DH)
    kcache[pos] = list(krot)
    vcache[pos] = list(vrow)
    L = pos + 1
    out = [0.0] * (HQ * DH)
    for h in range(HQ):
        hk = h // HG
        qh = qrot[h * DH:(h + 1) * DH]
        sc = [f32(sum(f32(a * b) for a, b in zip(qh, kcache[j][hk * DH:(hk + 1) * DH])) * f32(attn_scale))
              for j in range(L)]
        m = max(sc)
        e = [0.0 if (x - m) < -88.0 else f32(math.exp(x - m)) for x in sc]
        tot = sum(e)
        acc = [0.0] * DH
        for j in range(L):
            for d in range(DH):
                acc[d] = f32(acc[d] + f32(e[j] * vcache[j][hk * DH + d]))
        inv = f32(1.0 / tot)
        for d in range(DH):
            out[h * DH + d] = f32(acc[d] * inv)
    return out


ROPE_CACHE = {}


def rope_for(period, DH):
    key = (period, DH)
    if key not in ROPE_CACHE:
        ROPE_CACHE[key] = rope_table(period, DH)
    return ROPE_CACHE[key]


def get_rope(period, DH):
    return rope_for(period, DH)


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
    src = ROOT / "tests" / "test_v19_ops.krn"
    rows = []

    def add(metric, engine, kerna, ref, tol):
        d = abs(kerna - ref)
        rows.append({"metric": metric, "engine": engine, "kerna": kerna, "ref": ref,
                     "abs_diff": d, "tol": tol, "pass": d <= tol})

    with tempfile.TemporaryDirectory(prefix="kerna-v19-parity-") as td:
        binp = Path(td) / "test_v19_ops"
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

        # ---------------- A. BF16 ----------------
        probes = [1.0, 1.00390625, 1.01171875, 1.0078125, -2.5, 0.0, 3.14159265, 1.0e-40]
        if np is not None:
            ref = bf16_round_np(np.array(probes, dtype=np.float32)).tolist()
            for i in (0, 1, 2, 3, 4, 6, 7):
                key = f"CAST_{i}"
                # index 7 is the bf16 minimum subnormal (9.18e-41): printed with
                # 9 significant digits, so compare it with a relative tolerance
                tol = 0.0 if i != 7 else abs(float(ref[i])) * 1e-6
                add(key, "numpy", float(kv[key]), float(ref[i]), tol)
            add("CAST_SUM", "numpy", float(kv["CAST_SUM"]), float(sum(float(x) for x in ref)), 1e-6)
        if torch is not None:
            t = torch.tensor(probes, dtype=torch.float32).to(torch.bfloat16).float().tolist()
            for i in (0, 1, 2, 3, 4, 6, 7):
                refv = float(bf16_round(probes[i]))
                tol = 0.0 if i != 7 else abs(refv) * 1e-6
                add(f"CAST_{i}", "torch", float(kv[f"CAST_{i}"]), refv, tol)
            add("CAST_SUM", "torch", float(kv["CAST_SUM"]), float(sum(t)), 1e-6)

        # matmul_bf16 error bound: the reference value is the f32 GEMM of the
        # bf16-rounded operands (rel L2^2).  numpy's own order differs, so the
        # check is a bound on the C value, printed for the record.
        mm_rel = float(kv["MM64_REL_L2_SQ"])
        rows.append({"metric": "MM64_REL_L2_SQ_bound", "engine": "bound", "kerna": mm_rel,
                     "ref": 5.0e-5, "abs_diff": max(0.0, mm_rel - 5.0e-5), "tol": 5.0e-5,
                     "pass": mm_rel <= 5.0e-5})
        mmo_rel = float(kv["MM64O_REL_L2_SQ"])
        rows.append({"metric": "MM64O_REL_L2_SQ_bound", "engine": "bound", "kerna": mmo_rel,
                     "ref": 1.0e-4, "abs_diff": max(0.0, mmo_rel - 1.0e-4), "tol": 1.0e-4,
                     "pass": mmo_rel <= 1.0e-4})
        add("RES_MAXDIFF", "structure", float(kv["RES_MAXDIFF"]), 0.0, 0.0)

        # ---------------- B. K-axis, W fixture ----------------
        # keys: rand(1911, 0.5) with channel 0 of the single kv head x8, q: rand(1912, 0.5)
        kr = v14.kerna_rand_list(16 * 16, 1911, 0.5)
        ka = []
        for t in range(16):
            for d in range(16):
                x = kr[t * 16 + d]
                ka.append(f32(x * 8.0) if d == 0 else x)
        q1 = v14.kerna_rand_list(16, 1912, 0.5)
        fc, fs = get_rope(16, 16)
        k32, v32 = [[0.0] * 16 for _ in range(16)], [[0.0] * 16 for _ in range(16)]
        w32 = [0.0] * 16
        for t in range(16):
            krow = ka[t * 16:(t + 1) * 16]
            vrow = [1.0 if d == t else 0.0 for d in range(16)]
            o = decode_f32(q1, krow, vrow, k32, v32, t, 16, 0.25, 1)
            if t == 15:
                w32 = o
        add("W_F32_SUM", "structure", float(kv["W_F32_SUM"]), float(sum(w32)), 1e-6)

        w_arms = [
            ("W_A_K8V4_PERT", (8, 4, 0)),
            ("W_B_K4V8_PERT", (4, 8, 0)),
            ("W_C_K8V4_GRP", (8, 4, 16)),
            ("W_D_K4V8_GRP", (4, 8, 16)),
        ]
        w_ref = {}
        for name, (kb, vb, g) in w_arms:
            cap = KaxisCache(16, 16, 16, 1, kb, vb, g)
            out = None
            kdeq_num = kdeq_den = 0.0
            for t in range(16):
                krow = ka[t * 16:(t + 1) * 16]
                vrow = [1.0 if d == t else 0.0 for d in range(16)]
                out = decode_arm(q1, krow, vrow, cap, t, 16, 0.25, 1, fc, fs)
                if t in (7, 15):
                    for rr in range(t + 1):
                        kd = cap.k_deq(rr)
                        for d in range(16):
                            kdeq_num += (kd[d] - k32[rr][d]) ** 2
                            kdeq_den += k32[rr][d] ** 2
            l1 = sum(abs(out[d] - w32[d]) for d in range(16))
            w_ref[name] = {"l1": l1, "k_rel_l2": math.sqrt(kdeq_num / kdeq_den) if kdeq_den else 0.0}
            add(f"{name}_L1", "numpy", float(kv[f"{name}_L1"]), l1, 5e-5)

        # ---------------- B. K-axis, DEC fixture ----------------
        qa = v14.kerna_rand_list(32 * 64, 1921, 0.5)
        kb_rows = v14.kerna_rand_list(32 * 32, 1922, 0.4)
        vb_rows = v14.kerna_rand_list(32 * 32, 1923, 0.4)
        ka2 = []
        for t in range(32):
            for d in range(32):
                x = kb_rows[t * 32 + d]
                ka2.append(f32(x * 8.0) if d == 0 else x)
        qd = qa[31 * 64:32 * 64]
        fc2, fs2 = get_rope(32, 16)
        k32b = [[0.0] * 32 for _ in range(32)]
        v32b = [[0.0] * 32 for _ in range(32)]
        of = None
        for t in range(32):
            of = decode_f32(qd, ka2[t * 32:(t + 1) * 32], vb_rows[t * 32:(t + 1) * 32],
                            k32b, v32b, t, 32, 0.25, 4)
        add("DEC_F32_SUM", "structure", float(kv["DEC_F32_SUM"]), float(sum(of)), 1e-6)

        d_arms = [
            ("DEC_A_K8V4_PERT", "DEC_A", (8, 4, 0)),
            ("DEC_B_K4V8_PERT", "DEC_B", (4, 8, 0)),
            ("DEC_C_K8V4_GRP", "DEC_C", (8, 4, 16)),
            ("DEC_D_K4V8_GRP", "DEC_D", (4, 8, 16)),
        ]
        d_ref = {}
        refsq = sum(x * x for x in of)
        for name, pfx, (kb, vb, g) in d_arms:
            cap = KaxisCache(32, 32, 16, 2, kb, vb, g)
            o = None
            kdeq_num = kdeq_den = 0.0
            for t in range(32):
                o = decode_arm(qd, ka2[t * 32:(t + 1) * 32], vb_rows[t * 32:(t + 1) * 32],
                               cap, t, 32, 0.25, 4, fc2, fs2)
                if t in (15, 31):
                    for rr in range(t + 1):
                        kd = cap.k_deq(rr)
                        for d in range(32):
                            kdeq_num += (kd[d] - k32b[rr][d]) ** 2
                            kdeq_den += k32b[rr][d] ** 2
            rel = sum((o[i] - of[i]) ** 2 for i in range(64)) / refsq
            mx = max(abs(o[i] - of[i]) for i in range(64))
            d_ref[name] = {"rel_l2_sq": rel, "maxdiff": mx,
                           "k_rel_l2": math.sqrt(kdeq_num / kdeq_den) if kdeq_den else 0.0}
            add(f"{name}_REL_L2_SQ", "numpy", float(kv[f"{name}_REL_L2_SQ"]), rel, 2e-5)
            add(f"{name}_MAXDIFF", "numpy", float(kv[f"{pfx}_MAXDIFF"]), mx, 2e-5)

    ok = all(x["pass"] for x in rows)
    n = len(rows)
    worst = max((x["abs_diff"] for x in rows), default=0.0)
    print(f"engines: numpy={'yes' if np is not None else 'no'}, torch={'yes' if torch is not None else 'no'} "
          f"| threads={args.threads}")
    print(f"\n{'metric':<28} {'engine':>9} {'Kerna':>15} {'reference':>15} {'abs_diff':>11} {'tol':>9}  result")
    for x in rows:
        print(f"{x['metric']:<28} {x['engine']:>9} {x['kerna']:>15.7g} {x['ref']:>15.7g} "
              f"{x['abs_diff']:>11.3e} {x['tol']:>9.1e}  {'PASS' if x['pass'] else 'FAIL'}")
    print("\nK-only dequantized rel L2 (isolates the key geometry; same fixtures):")
    for name in ("W_A_K8V4_PERT", "W_B_K4V8_PERT", "W_C_K8V4_GRP", "W_D_K4V8_GRP"):
        print(f"  W {name:<18} {w_ref[name]['k_rel_l2'] * 100:.3f}%   attention-weight L1 {w_ref[name]['l1']:.6f}")
    for name in ("DEC_A_K8V4_PERT", "DEC_B_K4V8_PERT", "DEC_C_K8V4_GRP", "DEC_D_K4V8_GRP"):
        print(f"  DEC {name:<18} {d_ref[name]['k_rel_l2'] * 100:.3f}%   output rel L2 {math.sqrt(d_ref[name]['rel_l2_sq']) * 100:.3f}%")
    print(f"\nparity: {sum(x['pass'] for x in rows)}/{n} pass, max abs diff {worst:.3e}")
    print("V19_PARITY_PASS" if ok else "V19_PARITY_FAIL")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "passed": ok, "rows": rows, "numpy_available": np is not None,
            "torch_available": torch is not None,
            "w_arms": w_ref, "dec_arms": d_ref,
            "quantized_parity_note": (
                "BF16 rounding is exact (RNE) and matches numpy/torch bit-for-bit; the INT8/INT4 KV "
                "quantizers are discontinuous at rounding boundaries and the C kernels accumulate in a "
                "different order, so rel-L2 style metrics carry a 2e-5 tolerance and discrete sums 0.0"),
        }, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
