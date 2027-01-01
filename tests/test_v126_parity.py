#!/usr/bin/env python3
"""Numerical parity for Kerna v1.26.0 against a NumPy float64 reference.

Covers runtime/kerna_tape_fold.h (GGUFlash arXiv:2612.48743 principles,
clean-room C11): Tape-and-Fold GDN speculative verification rollback,
row-invariant fixed-K-split reductions and position-keyed sampling.

  * arms: tape-and-fold verify outputs and fold(a) states are compared with a
    NumPy float64 sequential GDN reference over dh {8,12,16,24,32,48,64} x
    k {0,1,4,8,16} (H=4, non-zero random state0), accepted a in {0, k/2, k}
    (a+1 = anchor + a candidate rows folded).  Threshold rel L2 <= 1e-6.
    The harness runs twice (default / KERNA_SIMD=scalar) and the two outputs
    must be bit-identical (the kernel is scalar rounding-pinned).
  * rng: kerna_tf_pos_key_hash / _u32 / _uniform / _categorical vs an
    independent Python splitmix64 emulation (exact bit equality) and the
    purity property: draws at a position do not depend on block size or on
    how many drafts were rejected before it.
  * rowinv: kerna_tf_dot_fixed / kerna_tf_proj_rowinv / _batched vs a NumPy
    float32 emulation of the 16-lane fixed K-split tree (exact bits), and
    rowinv(R) == rowinv(1) per row / batched == rowinv for R=1..6.

Usage:
    python tests/test_v126_parity.py [--cc zig|gcc] [--threads 1] [--json-out out.json]
Exits 3 with SKIP if numpy is not importable.
"""

import argparse
import json
import math
import os
import shutil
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
    except Exception as e:  # pragma: no cover
        print("SKIP: numpy not importable", e)
        sys.exit(3)

F32 = np.float32
F64 = np.float64
TOL_REL = 1.0e-6
EPS_L2 = 1.0e-12
EPS_RMS = 1.0e-6

HARNESS_C = r'''
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kerna.h"

static float *rd(FILE *f, size_t n) {
    float *p = (float *)malloc(sizeof(float) * (n ? n : 1));
    if (!p) exit(3);
    if (n && fread(p, sizeof(float), n, f) != n) { fprintf(stderr, "short read\n"); exit(4); }
    return p;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: harness mode in.bin out.bin\n"); return 2; }
    const char *mode = argv[1];
    FILE *fi = fopen(argv[2], "rb");
    FILE *fo = fopen(argv[3], "wb");
    if (!fi || !fo) { perror("open"); return 2; }

    if (strcmp(mode, "arms") == 0) {
        int32_t narms = 0;
        if (fread(&narms, sizeof(int32_t), 1, fi) != 1) return 2;
        fwrite(&narms, sizeof(int32_t), 1, fo);
        for (int a = 0; a < narms; ++a) {
            int32_t N, H, dh, k, acc[3];
            if (fread(&N, sizeof(int32_t), 1, fi) != 1) return 2;
            if (fread(&H, sizeof(int32_t), 1, fi) != 1) return 2;
            if (fread(&dh, sizeof(int32_t), 1, fi) != 1) return 2;
            if (fread(&k, sizeof(int32_t), 1, fi) != 1) return 2;
            if (fread(acc, sizeof(int32_t), 3, fi) != 3) return 2;
            size_t D = (size_t)H * (size_t)dh;
            size_t nn = (size_t)dh * (size_t)dh;
            float *q = rd(fi, (size_t)N * D), *kk = rd(fi, (size_t)N * D), *v = rd(fi, (size_t)N * D);
            float *wb = rd(fi, (size_t)N * H), *wa = rd(fi, (size_t)N * H);
            float *s0 = rd(fi, (size_t)H * nn);
            float *out = (float *)calloc((size_t)N * D + 1, sizeof(float));
            if (!out) return 3;
            KernaTensor tq = {q, N, (int)D, (int)((size_t)N * D)};
            KernaTensor tk = {kk, N, (int)D, (int)((size_t)N * D)};
            KernaTensor tv = {v, N, (int)D, (int)((size_t)N * D)};
            KernaTensor twb = {wb, N, H, N * H};
            KernaTensor twa = {wa, N, H, N * H};
            KernaTensor ts0 = {s0, H, (int)nn, (int)((size_t)H * nn)};
            KernaTensor tout = {out, N, (int)D, (int)((size_t)N * D)};
            KernaTapeFoldTape tp;
            kerna_tape_fold_tape_init(&tp, k, H, dh);
            kerna_tape_fold_verify(&tp, &tout, &ts0, &tq, &tk, &tv, &twb, &twa);
            fwrite(out, sizeof(float), (size_t)N * D, fo);
            for (int ai = 0; ai < 3; ++ai) {
                float *st = (float *)malloc(sizeof(float) * (size_t)H * nn);
                if (!st) return 3;
                memcpy(st, s0, sizeof(float) * (size_t)H * nn);
                KernaTensor ts = {st, H, (int)nn, (int)((size_t)H * nn)};
                kerna_tape_fold_fold(&ts, &tp, acc[ai]);
                fwrite(st, sizeof(float), (size_t)H * nn, fo);
                free(st);
            }
            kerna_tape_fold_tape_free(&tp);
            free(q); free(kk); free(v); free(wb); free(wa); free(s0); free(out);
        }
    } else if (strcmp(mode, "rng") == 0) {
        int32_t nseeds = 0, npos = 0, nsalt = 0, ncprob = 0;
        if (fread(&nseeds, 4, 1, fi) != 1) return 2;
        if (fread(&npos, 4, 1, fi) != 1) return 2;
        if (fread(&nsalt, 4, 1, fi) != 1) return 2;
        if (fread(&ncprob, 4, 1, fi) != 1) return 2;
        uint64_t *seeds = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)nseeds);
        if (fread(seeds, sizeof(uint64_t), (size_t)nseeds, fi) != (size_t)nseeds) return 2;
        float *probs = rd(fi, (size_t)ncprob);
        fwrite(&nseeds, 4, 1, fo); fwrite(&npos, 4, 1, fo);
        fwrite(&nsalt, 4, 1, fo); fwrite(&ncprob, 4, 1, fo);
        for (int s = 0; s < nseeds; ++s) {
            for (int p = 0; p < npos; ++p) {
                for (int salt = 0; salt < nsalt; ++salt) {
                    int64_t pos = (int64_t)p - 4;   /* includes negative positions */
                    uint64_t h = kerna_tf_pos_key_hash(seeds[s], pos, (uint32_t)salt);
                    uint32_t u = kerna_tf_pos_key_u32(seeds[s], pos, (uint32_t)salt);
                    float fu = kerna_tf_pos_key_uniform(seeds[s], pos, (uint32_t)salt);
                    int32_t ci = (int32_t)kerna_tf_pos_key_categorical(seeds[s], pos, (uint32_t)salt,
                                                                       probs, ncprob);
                    fwrite(&h, sizeof(uint64_t), 1, fo);
                    fwrite(&u, sizeof(uint32_t), 1, fo);
                    fwrite(&fu, sizeof(float), 1, fo);
                    fwrite(&ci, sizeof(int32_t), 1, fo);
                }
            }
        }
        free(seeds); free(probs);
    } else if (strcmp(mode, "rowinv") == 0) {
        int32_t R = 0, K = 0, M = 0;
        if (fread(&R, 4, 1, fi) != 1) return 2;
        if (fread(&K, 4, 1, fi) != 1) return 2;
        if (fread(&M, 4, 1, fi) != 1) return 2;
        float *X = rd(fi, (size_t)R * (size_t)K);
        float *W = rd(fi, (size_t)K * (size_t)M);
        float *Y1 = (float *)malloc(sizeof(float) * (size_t)R * (size_t)M);
        float *Y2 = (float *)malloc(sizeof(float) * (size_t)R * (size_t)M);
        float *Y3 = (float *)malloc(sizeof(float) * (size_t)R * (size_t)M);
        kerna_tf_proj_rowinv(Y1, X, R, W, K, M);
        kerna_tf_proj_rowinv_batched(Y2, X, R, W, K, M);
        for (int r = 0; r < R; ++r)
            kerna_tf_proj_rowinv(Y3 + (size_t)r * M, X + (size_t)r * K, 1, W, K, M);
        fwrite(Y1, sizeof(float), (size_t)R * (size_t)M, fo);
        fwrite(Y2, sizeof(float), (size_t)R * (size_t)M, fo);
        fwrite(Y3, sizeof(float), (size_t)R * (size_t)M, fo);
        float *dots = (float *)malloc(sizeof(float) * (size_t)R);
        for (int r = 0; r < R; ++r) dots[r] = kerna_tf_dot_fixed(X + (size_t)r * K, W, K, M);
        fwrite(dots, sizeof(float), (size_t)R, fo);
        free(X); free(W); free(Y1); free(Y2); free(Y3); free(dots);
    } else {
        fprintf(stderr, "unknown mode\n");
        return 2;
    }
    fclose(fi); fclose(fo);
    return 0;
}
'''


def find_compiler(explicit=None):
    cand = explicit or os.environ.get("KERNAC_CC")
    if cand:
        if os.path.sep in cand and Path(cand).exists():
            return cand
        w = shutil.which(cand)
        if w:
            return w
        if Path(cand).exists():
            return cand
    for name in ("gcc", "clang", "cc", "zig"):
        w = shutil.which(name)
        if w:
            return w
    local = str(Path.home() / ".local/bin/zig")
    return local if Path(local).exists() else None


def rel_l2(a, b):
    a = np.asarray(a, dtype=F64)
    b = np.asarray(b, dtype=F64)
    num = float(np.sum((a - b) ** 2))
    den = float(np.sum(b * b))
    return math.sqrt(num / den) if den > 0.0 else math.sqrt(num)


def sigmoid_f32(xs):
    x = np.asarray(xs, dtype=F32)
    t = np.clip(-x, F32(-88.0), F32(88.0))
    return (F32(1.0) / (F32(1.0) + np.exp(t))).astype(F32)


def ref_tapefold(q, k, v, wb, wa, s0, dh, nrows_out=None, nrows_state=None):
    """NumPy float64 sequential GDN reference (same convention as gdn_scan).

    q,k,v: [N, H*dh] f32; wb,wa: [N,H] f32; s0: [H, dh*dh] f32.
    Returns (out[nrows_out, H*dh] f64, state_after[nrows_state] f64 [H,dh,dh]).
    """
    N = q.shape[0]
    H = wb.shape[1]
    D = H * dh
    inv_sqrt = 1.0 / math.sqrt(float(dh))
    S = s0.reshape(H, dh, dh).astype(F64).copy()
    out = np.zeros((N, D), dtype=F64)
    a_all = sigmoid_f32(wa).astype(F64)
    b_all = sigmoid_f32(wb).astype(F64)
    cnt = N
    if nrows_out is not None and nrows_state is not None:
        cnt = max(nrows_out, nrows_state)
    elif nrows_out is not None:
        cnt = nrows_out
    elif nrows_state is not None:
        cnt = nrows_state
    cnt = min(cnt, N)
    for t in range(cnt):
        qr = q[t].astype(F64).reshape(H, dh)
        kr = k[t].astype(F64).reshape(H, dh)
        vr = v[t].astype(F64).reshape(H, dh)
        nq = np.sqrt(np.sum(qr * qr, axis=1))
        nk = np.sqrt(np.sum(kr * kr, axis=1))
        nq = np.maximum(nq, EPS_L2)
        nk = np.maximum(nk, EPS_L2)
        qh = qr * (inv_sqrt / nq)[:, None]
        kh = kr * (1.0 / nk)[:, None]
        S = a_all[t][:, None, None] * S
        pred = np.einsum("hij,hi->hj", S, kh)
        err = vr - pred
        S = S + (b_all[t][:, None] * kh)[:, :, None] * err[:, None, :]
        o = np.einsum("hij,hi->hj", S, qh)
        ms = np.sum(o * o, axis=1) / float(dh) + EPS_RMS
        out[t] = (o / np.sqrt(ms)[:, None]).reshape(D)
    return out, S


M64 = (1 << 64) - 1


def splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


def ref_pos_key_hash(seed, position, salt):
    h = (seed ^ 0x243F6A8885A308D3) & M64
    h = splitmix64(h ^ ((position * 0x9E3779B97F4A7C15) & M64))
    h = splitmix64(h ^ (((salt << 32) & M64) ^ 0xD1B54A32D192ED03))
    return splitmix64(h)


def ref_pos_key_uniform(seed, position, salt):
    u = (ref_pos_key_hash(seed, position, salt) >> 32) >> 8
    return F32(u) * F32(1.0 / 16777216.0)


def ref_pos_key_categorical(seed, position, salt, probs):
    u = float(ref_pos_key_uniform(seed, position, salt))
    acc = F32(0.0)
    for i, p in enumerate(probs):
        acc = F32(acc + F32(p))
        if u < float(acc):
            return i
    for i in range(len(probs) - 1, -1, -1):
        if probs[i] > 0:
            return i
    return 0


def ref_dot_fixed_f32(x, w, K, wstride):
    """NumPy float32 emulation of the 16-lane fixed K-split reduction."""
    lane = np.zeros(16, dtype=F32)
    for j in range(K):
        p = F32(x[j] * w[j * wstride])
        l = j & 15
        lane[l] = F32(lane[l] + p)
    wd = 8
    while wd >= 1:
        for i in range(wd):
            lane[i] = F32(lane[i * 2] + lane[i * 2 + 1])
        wd >>= 1
    return lane[0]


def bits_equal(a, b):
    a = np.ascontiguousarray(a)
    b = np.ascontiguousarray(b)
    return a.tobytes() == b.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    cc = find_compiler(args.cc)
    if cc is None:
        print("SKIP: no C compiler found")
        return 3
    base = [cc, "cc"] if Path(cc).name.lower().startswith("zig") else [cc]

    H = 4
    DHS = [8, 12, 16, 24, 32, 48, 64]
    KS = [0, 1, 4, 8, 16]
    arms = []
    seed = 126000
    for dh in DHS:
        for k in KS:
            rng = np.random.default_rng(seed)
            seed += 1
            N = k + 1
            D = H * dh
            q = rng.uniform(-1.0, 1.0, size=(N, D)).astype(F32)
            kk = rng.uniform(-1.0, 1.0, size=(N, D)).astype(F32)
            v = (rng.uniform(-1.0, 1.0, size=(N, D)) * 0.5).astype(F32)
            wa = rng.uniform(-1.0, 2.0, size=(N, H)).astype(F32)
            wb = rng.uniform(-2.0, 2.0, size=(N, H)).astype(F32)
            s0 = (rng.uniform(-1.0, 1.0, size=(H, dh * dh)) * 0.1).astype(F32)
            acc = [0, k // 2, k]
            arms.append(dict(dh=dh, k=k, N=N, acc=acc, q=q, kk=kk, v=v, wb=wb, wa=wa, s0=s0))

    with tempfile.TemporaryDirectory(prefix="kerna-v126-parity-") as td:
        td = Path(td)
        src = td / "harness.c"
        src.write_text(HARNESS_C, encoding="utf-8")
        binp = td / "harness"
        cmd = base + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                      "-pthread", "-w", "-I", str(ROOT / "runtime"), str(src),
                      "-o", str(binp), "-lm"]
        c = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
        if c.returncode != 0:
            print(c.stderr[-2000:])
            return 1

        # ---------------- arms ----------------
        inp = td / "arms.bin"
        with open(inp, "wb") as f:
            f.write(struct.pack("<i", len(arms)))
            for a in arms:
                f.write(struct.pack("<iiiiiii", a["N"], H, a["dh"], a["k"],
                                    a["acc"][0], a["acc"][1], a["acc"][2]))
                for arr in (a["q"], a["kk"], a["v"], a["wb"], a["wa"], a["s0"]):
                    f.write(np.ascontiguousarray(arr, dtype=F32).tobytes())

        outs = {}
        for mname, env_extra in (("default", {}), ("scalar", {"KERNA_SIMD": "scalar"})):
            outp = td / f"arms_out_{mname}.bin"
            env = dict(os.environ)
            env.pop("KERNA_SIMD", None)
            env.update(env_extra)
            env["KERNA_THREADS"] = str(args.threads)
            r = subprocess.run([str(binp), "arms", str(inp), str(outp)], capture_output=True,
                               text=True, env=env, timeout=900)
            if r.returncode != 0:
                print(r.stderr[-2000:])
                return 1
            with open(outp, "rb") as f:
                narms = struct.unpack("<i", f.read(4))[0]
                assert narms == len(arms)
                res = []
                for a in arms:
                    dh, N = a["dh"], a["N"]
                    D = H * dh
                    out = np.frombuffer(f.read(4 * N * D), dtype=F32).reshape(N, D).copy()
                    sts = []
                    for _ in range(3):
                        sts.append(np.frombuffer(f.read(4 * H * dh * dh), dtype=F32)
                                   .reshape(H, dh * dh).copy())
                    res.append((out, sts))
            outs[mname] = res

        # reference comparison
        rows = []
        ok = True
        worst_out = 0.0
        worst_state = 0.0
        mode_mm = 0
        for i, a in enumerate(arms):
            dh, k, N = a["dh"], a["k"], a["N"]
            out_ref, _ = ref_tapefold(a["q"], a["kk"], a["v"], a["wb"], a["wa"], a["s0"], dh,
                                      nrows_out=N, nrows_state=None)
            out_c, sts_c = outs["default"][i]
            out_s, sts_s = outs["scalar"][i]
            if not bits_equal(out_c, out_s):
                mode_mm += 1
            ro = rel_l2(out_c, out_ref)
            worst_out = max(worst_out, ro)
            row_ok = ro <= TOL_REL
            state_rels = []
            for ai, acc in enumerate(a["acc"]):
                _, st_ref = ref_tapefold(a["q"], a["kk"], a["v"], a["wb"], a["wa"], a["s0"], dh,
                                         nrows_out=None, nrows_state=acc + 1)
                rs = rel_l2(sts_c[ai], st_ref.reshape(H, dh * dh))
                state_rels.append(rs)
                worst_state = max(worst_state, rs)
                if rs > TOL_REL:
                    row_ok = False
                if not bits_equal(sts_c[ai], sts_s[ai]):
                    mode_mm += 1
            rows.append({"dh": dh, "k": k, "N": N, "accepted": a["acc"],
                         "rel_out": ro, "rel_state": state_rels, "pass": row_ok})
            ok = ok and row_ok
            if not row_ok:
                print(f"  FAIL dh={dh} k={k} rel_out={ro:.3e} rel_state={state_rels}")

        # ---------------- position-keyed RNG ----------------
        seeds = [0, 1, 0xDEADBEEFCAFEBABE, 0x0123456789ABCDEF]
        npos = 80          # positions -4 .. 75
        nsalt = 3
        probs = np.array([0.1, 0.2, 0.3, 0.4], dtype=F32)
        rng_mm = 0
        rin = td / "rng.bin"
        with open(rin, "wb") as f:
            f.write(struct.pack("<iiii", len(seeds), npos, nsalt, len(probs)))
            for s in seeds:
                f.write(struct.pack("<Q", s))
            f.write(probs.tobytes())
        rout = td / "rng_out.bin"
        r = subprocess.run([str(binp), "rng", str(rin), str(rout)], capture_output=True,
                           text=True, timeout=300)
        if r.returncode != 0:
            print(r.stderr[-2000:])
            return 1
        data = rout.read_bytes()
        n1, n2, n3, n4 = struct.unpack_from("<iiii", data, 0)
        off = 16
        assert (n1, n2, n3, n4) == (len(seeds), npos, nsalt, len(probs))
        rng_blobs = []
        for s in seeds:
            for p in range(npos):
                for salt in range(nsalt):
                    h_c, u_c, fu_c, ci_c = struct.unpack_from("<QIfi", data, off)
                    off += 20
                    rng_blobs.append((s, p - 4, salt, h_c, u_c, fu_c, ci_c))
        for (s, pos, salt, h_c, u_c, fu_c, ci_c) in rng_blobs:
            h_py = ref_pos_key_hash(s, pos, salt)
            u_py = (h_py >> 32) & 0xFFFFFFFF
            fu_py = float(ref_pos_key_uniform(s, pos, salt))
            ci_py = ref_pos_key_categorical(s, pos, salt, probs)
            fu_c_f = struct.unpack("<f", struct.pack("<f", fu_c))[0]
            if h_c != h_py or u_c != u_py or ci_c != ci_py or fu_c_f != fu_py:
                rng_mm += 1
        # purity: draws at a position do not depend on block size / rejections
        base_draws = [float(ref_pos_key_uniform(0xC0FFEE, p, 3)) for p in range(64)]
        pure_mm = 0
        for scen in range(3):
            p = 0
            while p < 64:
                kblk = [1, 8, 16][scen]
                a_acc = 0 if scen == 0 else ((p * 7 + scen) % (kblk + 1))
                for _ in range(a_acc + 1):
                    if p < 64 and float(ref_pos_key_uniform(0xC0FFEE, p, 3)) != base_draws[p]:
                        pure_mm += 1
                    p += 1
        if pure_mm:
            rng_mm += pure_mm

        # ---------------- fixed-K-split reduction ----------------
        red_mm = 0
        red_checks = 0
        rng = np.random.default_rng(424242)
        for K in [7, 16, 17, 33, 64]:
            M, R = 4, 6
            X = rng.uniform(-1.0, 1.0, size=(R, K)).astype(F32)
            W = rng.uniform(-1.0, 1.0, size=(K, M)).astype(F32)
            ri = td / f"red_{K}.bin"
            with open(ri, "wb") as f:
                f.write(struct.pack("<iii", R, K, M))
                f.write(X.tobytes()); f.write(W.tobytes())
            ro = td / f"red_{K}_out.bin"
            r = subprocess.run([str(binp), "rowinv", str(ri), str(ro)], capture_output=True,
                               text=True, timeout=300)
            if r.returncode != 0:
                print(r.stderr[-2000:])
                return 1
            d = ro.read_bytes()
            n = R * M
            Y1 = np.frombuffer(d[0:4 * n], dtype=F32).reshape(R, M)
            Y2 = np.frombuffer(d[4 * n:8 * n], dtype=F32).reshape(R, M)
            Y3 = np.frombuffer(d[8 * n:12 * n], dtype=F32).reshape(R, M)
            dots = np.frombuffer(d[12 * n:12 * n + 4 * R], dtype=F32)
            ref = np.zeros((R, M), dtype=F32)
            for rr in range(R):
                for m in range(M):
                    ref[rr, m] = ref_dot_fixed_f32(X[rr], W[:, m], K, 1)
                red_checks += 1
                if dots[rr] != ref_dot_fixed_f32(X[rr], W[:, 0], K, 1):
                    red_mm += 1
            if not bits_equal(Y1, ref):
                red_mm += 1
            if not bits_equal(Y2, Y1) or not bits_equal(Y3, Y1):
                red_mm += 1
        # R sweep: batched == rowinv for R = 1..6 on one shape (K=17, M=4)
        K, M = 17, 4
        Xa = rng.uniform(-1.0, 1.0, size=(6, K)).astype(F32)
        Wa = rng.uniform(-1.0, 1.0, size=(K, M)).astype(F32)
        for R in range(1, 7):
            ri = td / f"red_sweep_{R}.bin"
            with open(ri, "wb") as f:
                f.write(struct.pack("<iii", R, K, M))
                f.write(np.ascontiguousarray(Xa[:R]).tobytes()); f.write(Wa.tobytes())
            ro = td / f"red_sweep_{R}_out.bin"
            r = subprocess.run([str(binp), "rowinv", str(ri), str(ro)], capture_output=True,
                               text=True, timeout=300)
            if r.returncode != 0:
                print(r.stderr[-2000:])
                return 1
            d = ro.read_bytes()
            n = R * M
            Y1 = np.frombuffer(d[0:4 * n], dtype=F32).reshape(R, M)
            ref = np.zeros((R, M), dtype=F32)
            for rr in range(R):
                for m in range(M):
                    ref[rr, m] = ref_dot_fixed_f32(Xa[rr], Wa[:, m], K, 1)
            red_checks += 1
            if not bits_equal(Y1, ref):
                red_mm += 1

    if worst_out > TOL_REL or worst_state > TOL_REL:
        ok = False
    if mode_mm:
        ok = False
        print(f"  FAIL mode bit mismatch: {mode_mm}")
    if rng_mm:
        ok = False
        print(f"  FAIL rng mismatch: {rng_mm}")
    if red_mm:
        ok = False
        print(f"  FAIL fixed reduction mismatch: {red_mm}")

    print(f"parity: {sum(1 for r in rows if r['pass'])}/{len(rows)} arms x 3 accepted lengths pass; "
          f"worst rel L2 vs numpy f64: out {worst_out:.3e}, fold state {worst_state:.3e}; "
          f"default-vs-scalar bit mismatches {mode_mm}; rng mismatches {rng_mm}; "
          f"fixed-reduction mismatches {red_mm} ({red_checks} checks)")
    print("V126_PARITY_PASS" if ok else "V126_PARITY_FAIL")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "passed": ok,
            "rows": rows,
            "worst_rel_l2": {"out": worst_out, "fold_state": worst_state},
            "mode_bit_mismatches": mode_mm,
            "rng_mismatches": rng_mm,
            "fixed_reduction_mismatches": red_mm,
            "fixed_reduction_checks": red_checks,
            "thresholds": {"rel_l2_numpy": TOL_REL},
            "grid": {"dhs": DHS, "ks": KS, "H": H},
        }, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
