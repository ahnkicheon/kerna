#!/usr/bin/env python3
"""Numerical parity for Kerna v1.25.0 against a NumPy float64 reference.

Covers the v1.25.0 TreeWY dh-dependent topology cutoff + star rule and the
masked-tail AVX-512 f32 runtime kernel (runtime/kerna_treewy.h,
runtime/kerna_treewy_avx.inl):

  * the guarded dispatcher kerna_gdn_verify_tree_wy is called from a small
    embedded C harness on 12 draft-tree topologies x dh {8,12,16,20,24,28,32,
    36,40,44,48,52,56,60,64} (H=4, non-zero random f32 state0):
        star32(32) star63(63) forest15(15) binary_d3(15) binary_d5(63)
        binary_d6(127) quad_d3(85) ladder48(48) chain32(32) chain37(37)
        chain48(48) chain64(64)
  * the harness runs in 5 env modes on the same binary:
        auto          (unset)   v1.25.0: guard && (max_depth <= 1 ||
                                mean_depth <= max_mean_depth(dh))
        force_treewy  =1        TreeWY everywhere
        force_snapshot=0        snapshot-stack gdn_verify_tree everywhere
        legacy_guard  =guard    v1.23.0 guard-only auto (N < dh*(dh-1))
        auto_scalar   KERNA_SIMD=scalar (same dispatch, scalar TreeWY template)
  * every mode's output is compared with a NumPy float64 sequential per-node
    reference of the gated delta rule (per-head q/k L2 norm, q/sqrt(dh),
    decay-before-prediction, RMSNorm output; same node math as gdn_verify_tree)
    threshold rel L2 <= 1e-6, plus the returned path vs the pinned expectation.
  * auto output vs legacy_guard output (the v1.23.0 auto choice) and vs the
    scalar-template auto output are compared for numeric equivalence (<= 1e-6).

Usage:
    python tests/test_v125_parity.py [--cc zig|gcc] [--threads 1] [--json-out out.json]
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
STAR_MIN_DH = 8
MIN_DH = 32          # shape-only gate (no parents)


def max_mean_depth(dh):
    """v1.25.0 dh-dependent mean-depth cutoff (pinned independently)."""
    if dh < STAR_MIN_DH or dh > 64:
        return 0
    if dh in (8, 16):
        return 1
    if dh in (32, 48, 64):
        return 15 + dh // 8
    if dh % 8 == 0:
        return (9 * dh) // 4 - 6
    return (7 * dh) // 4 - 4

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
    if (argc < 3) { fprintf(stderr, "usage: harness in.bin out.bin\n"); return 2; }
    FILE *fi = fopen(argv[1], "rb");
    FILE *fo = fopen(argv[2], "wb");
    if (!fi || !fo) { perror("open"); return 2; }
    int32_t narms = 0;
    if (fread(&narms, sizeof(int32_t), 1, fi) != 1) return 2;
    fwrite(&narms, sizeof(int32_t), 1, fo);
    for (int a = 0; a < narms; ++a) {
        int32_t N = 0, H = 0, dh = 0;
        if (fread(&N, sizeof(int32_t), 1, fi) != 1) return 2;
        if (fread(&H, sizeof(int32_t), 1, fi) != 1) return 2;
        if (fread(&dh, sizeof(int32_t), 1, fi) != 1) return 2;
        size_t D = (size_t)H * (size_t)dh;
        size_t nout = (size_t)N * D;
        size_t nst = (size_t)H * (size_t)dh * (size_t)dh;
        float *q = rd(fi, (size_t)N * D);
        float *k = rd(fi, (size_t)N * D);
        float *v = rd(fi, (size_t)N * D);
        float *wb = rd(fi, (size_t)N * (size_t)H);
        float *wa = rd(fi, (size_t)N * (size_t)H);
        float *par = rd(fi, (size_t)N);
        float *s0 = rd(fi, nst);
        KernaTensor tq = {q, N, (int)D, (int)((size_t)N * D)};
        KernaTensor tk = {k, N, (int)D, (int)((size_t)N * D)};
        KernaTensor tv = {v, N, (int)D, (int)((size_t)N * D)};
        KernaTensor twb = {wb, N, H, N * H};
        KernaTensor twa = {wa, N, H, N * H};
        KernaTensor tpar = {par, N, 1, N};
        KernaTensor ts0 = {s0, H, (int)(dh * dh), (int)nst};
        float *out = (float *)calloc(nout ? nout : 1, sizeof(float));
        if (!out) exit(3);
        KernaTensor tout = {out, N, (int)D, (int)nout};
        int path = kerna_gdn_verify_tree_wy(NULL, &tout, &tq, &tk, &tv, &twb, &twa, &tpar, &ts0);
        int32_t p32 = (int32_t)path;
        fwrite(&p32, sizeof(int32_t), 1, fo);
        fwrite(out, sizeof(float), nout, fo);
        free(q); free(k); free(v); free(wb); free(wa); free(par); free(s0); free(out);
    }
    fclose(fi);
    fclose(fo);
    return 0;
}
'''


# ----------------------------------------------------------------------
# topologies (same construction as tests/test_v124_treewy_dispatch.c)
# ----------------------------------------------------------------------
def build_bary(depth, branch):
    par = [-1]
    front = [0]
    for _ in range(depth):
        nxt = []
        for f in front:
            for _b in range(branch):
                par.append(f)
                nxt.append(len(par) - 1)
        front = nxt
    return par


def build_chain(n):
    return [-1] + [i - 1 for i in range(1, n)]


def build_star(n):
    return [-1] + [0] * (n - 1)


def build_ladder(n):
    h = n // 2
    par = build_chain(h)
    for i in range(n - h):
        par.append(i)
    return par


SHAPES = [
    ("star32", build_star(32)),
    ("star63", build_star(63)),
    ("forest15", [-1, 0, 0, 1, 1, 2, 2, -1, 7, 7, 8, 8, 9, 9, 0]),
    ("binary_d3", build_bary(3, 2)),
    ("binary_d5", build_bary(5, 2)),
    ("binary_d6", build_bary(6, 2)),
    ("quad_d3", build_bary(3, 4)),
    ("ladder48", build_ladder(48)),
    ("chain32", build_chain(32)),
    ("chain37", build_chain(37)),
    ("chain48", build_chain(48)),
    ("chain64", build_chain(64)),
]
DHS = [8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64]
H = 4
EPS_L2 = 1.0e-12
EPS_RMS = 1.0e-6


def topo_stats(par):
    depths = [0] * len(par)
    for i in range(len(par)):
        p = par[i]
        if p >= 0:
            depths[i] = depths[p] + 1
    return sum(depths), max(depths) if depths else 0


def expected_path(par, dh, mode):
    """Pinned v1.25.0 dispatch rule (independent of the runtime)."""
    n = len(par)
    guard = 1 if (1 <= dh <= 64 and n < dh * (dh - 1)) else 0
    if mode == "force_treewy":
        return 1
    if mode == "force_snapshot":
        return 0
    if mode == "legacy_guard":
        return guard
    # auto / auto_scalar: star rule + dh-dependent mean-depth cutoff
    if not guard or dh < STAR_MIN_DH:
        return 0
    s, m = topo_stats(par)
    if m <= 1:
        return 1
    return 1 if (s <= n * max_mean_depth(dh)) else 0


def path_v124(par, dh):
    """Old v1.24.0 rule (for the flip count vs v1.25.0): guard && dh>=32 && mean<=20."""
    n = len(par)
    guard = 1 if (1 <= dh <= 64 and n < dh * (dh - 1)) else 0
    s, _m = topo_stats(par)
    return 1 if (guard and dh >= 32 and s <= n * 20) else 0


def ref_seq_f64(q, k, v, wb, wa, par, s0, dh):
    """NumPy float64 sequential per-node GDN tree reference.

    q,k,v: [N, H*dh] f32; wb,wa: [N,H] f32; par: [N] int; s0: [H,dh,dh] f32.
    """
    N = q.shape[0]
    D = H * dh
    inv_sqrt = 1.0 / math.sqrt(float(dh))
    states = np.zeros((N, H, dh, dh), dtype=F64)       # states[t,h,i,j]
    S0 = (s0.reshape(H, dh, dh).astype(F64) if s0 is not None
          else np.zeros((H, dh, dh), dtype=F64))
    out = np.zeros((N, D), dtype=F64)

    def sigmoidf(xs):                                   # kerna_sigmoidf, f32 math
        x = np.asarray(xs, dtype=F32)
        t = np.clip(-x, F32(-88.0), F32(88.0))
        return (F32(1.0) / (F32(1.0) + np.exp(t))).astype(F32)

    a_all = sigmoidf(wa).astype(F64)                    # [N,H]
    b_all = sigmoidf(wb).astype(F64)

    for t in range(N):
        p = par[t]
        qr = q[t].astype(F64).reshape(H, dh)
        kr = k[t].astype(F64).reshape(H, dh)
        vr = v[t].astype(F64).reshape(H, dh)
        nq = np.sqrt(np.sum(qr * qr, axis=1))
        nk = np.sqrt(np.sum(kr * kr, axis=1))
        nq = np.maximum(nq, EPS_L2)
        nk = np.maximum(nk, EPS_L2)
        qh = qr * (inv_sqrt / nq)[:, None]
        kh = kr * (1.0 / nk)[:, None]
        if p >= 0:
            Sh = a_all[t][:, None, None] * states[p]
        else:
            Sh = a_all[t][:, None, None] * S0
        pred = np.einsum("hij,hi->hj", Sh, kh)
        u = b_all[t][:, None] * (vr - pred)
        Sh = Sh + kh[:, :, None] * u[:, None, :]
        o = np.einsum("hij,hi->hj", Sh, qh)
        ms = np.sum(o * o, axis=1) / float(dh) + EPS_RMS
        inv_rms = 1.0 / np.sqrt(ms)
        out[t] = (o * inv_rms[:, None]).reshape(D)
        states[t] = Sh
    return out


def make_fixture(par, dh, seed):
    rng = np.random.default_rng(seed)
    N = len(par)
    D = H * dh
    q = rng.uniform(-1.0, 1.0, size=(N, D)).astype(F32)
    k = rng.uniform(-1.0, 1.0, size=(N, D)).astype(F32)
    v = (rng.uniform(-1.0, 1.0, size=(N, D)) * 0.5).astype(F32)
    wa = rng.uniform(-1.0, 2.0, size=(N, H)).astype(F32)
    wb = rng.uniform(-2.0, 2.0, size=(N, H)).astype(F32)
    s0 = (rng.uniform(-1.0, 1.0, size=(H, dh * dh)) * 0.1).astype(F32)
    return q, k, v, wb, wa, s0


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

    arms = []
    seed = 125000
    for name, par in SHAPES:
        for dh in DHS:
            q, k, v, wb, wa, s0 = make_fixture(par, dh, seed)
            seed += 1
            arms.append(dict(name=name, par=par, N=len(par), dh=dh, q=q, k=k, v=v,
                             wb=wb, wa=wa, s0=s0))

    modes = [
        ("auto", {}, None),
        ("force_treewy", {"KERNA_TREEWY": "1"}, None),
        ("force_snapshot", {"KERNA_TREEWY": "0"}, None),
        ("legacy_guard", {"KERNA_TREEWY": "guard"}, None),
        ("auto_scalar", {"KERNA_SIMD": "scalar"}, None),
    ]

    with tempfile.TemporaryDirectory(prefix="kerna-v125-parity-") as td:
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

        inp = td / "in.bin"
        with open(inp, "wb") as f:
            f.write(struct.pack("<i", len(arms)))
            for a in arms:
                f.write(struct.pack("<iii", a["N"], H, a["dh"]))
                for arr in (a["q"], a["k"], a["v"], a["wb"], a["wa"]):
                    f.write(np.ascontiguousarray(arr, dtype=F32).tobytes())
                f.write(np.ascontiguousarray(np.array(a["par"], dtype=F32)).tobytes())
                f.write(np.ascontiguousarray(a["s0"], dtype=F32).tobytes())

        outputs = {}
        paths = {}
        for mname, env_extra, _ in modes:
            outp = td / f"out_{mname}.bin"
            env = dict(os.environ)
            env.pop("KERNA_TREEWY", None)
            env.pop("KERNA_SIMD", None)
            env.update(env_extra)
            env["KERNA_THREADS"] = str(args.threads)
            r = subprocess.run([str(binp), str(inp), str(outp)], capture_output=True,
                               text=True, env=env, timeout=900)
            if r.returncode != 0:
                print(r.stderr[-2000:])
                return 1
            with open(outp, "rb") as f:
                narms = struct.unpack("<i", f.read(4))[0]
                assert narms == len(arms)
                outs, pths = [], []
                for a in arms:
                    pth = struct.unpack("<i", f.read(4))[0]
                    buf = f.read(4 * a["N"] * H * a["dh"])
                    outs.append(np.frombuffer(buf, dtype=F32).reshape(a["N"], H * a["dh"]))
                    pths.append(pth)
            outputs[mname] = outs
            paths[mname] = pths

    # ---- reference outputs ----
    refs = [ref_seq_f64(a["q"], a["k"], a["v"], a["wb"], a["wa"], a["par"], a["s0"], a["dh"])
            for a in arms]

    rows = []
    ok = True
    worst = {m[0]: 0.0 for m in modes}
    path_bad = 0
    for i, a in enumerate(arms):
        row = {"shape": a["name"], "N": a["N"], "dh": a["dh"],
               "sum_depth": topo_stats(a["par"])[0],
               "max_depth": topo_stats(a["par"])[1]}
        case_ok = True
        for mname, _, _ in modes:
            want = expected_path(a["par"], a["dh"], mname)
            got = paths[mname][i]
            rl = rel_l2(outputs[mname][i], refs[i])
            row[f"path_{mname}"] = got
            row[f"rel_{mname}"] = rl
            worst[mname] = max(worst[mname], rl)
            if got != want:
                path_bad += 1
                case_ok = False
                print(f"  PATH MISMATCH {a['name']} dh={a['dh']} mode={mname}: got={got} want={want}")
            if rl > TOL_REL:
                case_ok = False
        # numeric equivalence of the v1.25 auto dispatch vs the v1.23 guard auto
        row["rel_auto_vs_legacy"] = rel_l2(outputs["auto"][i], outputs["legacy_guard"][i])
        row["rel_auto_vs_scalar"] = rel_l2(outputs["auto"][i], outputs["auto_scalar"][i])
        row["path_v124"] = path_v124(a["par"], a["dh"])
        if row["rel_auto_vs_legacy"] > TOL_REL or row["rel_auto_vs_scalar"] > TOL_REL:
            case_ok = False
        row["pass"] = case_ok
        ok = ok and case_ok
        rows.append(row)
        if not case_ok:
            print(f"  FAIL {a['name']} dh={a['dh']} {row}")

    print(f"{'shape':<10} {'N':>3} {'dh':>3} | {'auto path':>9} {'auto rel':>10} | "
          f"{'treewy rel':>10} {'snap rel':>10} {'guard rel':>10} {'scalar rel':>10} | "
          f"{'auto~legacy':>11}")
    for r in rows:
        print(f"{r['shape']:<10} {r['N']:>3} {r['dh']:>3} | "
              f"{'treewy' if r['path_auto'] else 'snapshot':>9} {r['rel_auto']:.3e} | "
              f"{r['rel_force_treewy']:.3e} {r['rel_force_snapshot']:.3e} "
              f"{r['rel_legacy_guard']:.3e} {r['rel_auto_scalar']:.3e} | "
              f"{r['rel_auto_vs_legacy']:.3e}")

    flips = sum(1 for r in rows if r["path_auto"] != r["path_v124"])
    print(f"\nparity: {sum(r['pass'] for r in rows)}/{len(rows)} arms x 5 modes pass; "
          f"worst rel L2 vs numpy f64: auto {worst['auto']:.3e}, force_treewy {worst['force_treewy']:.3e}, "
          f"force_snapshot {worst['force_snapshot']:.3e}, legacy_guard {worst['legacy_guard']:.3e}, "
          f"auto_scalar {worst['auto_scalar']:.3e}; path mismatches {path_bad}; "
          f"auto path flips vs v1.24 rule {flips}/{len(rows)}")
    ok = bool(ok)
    print("V125_PARITY_PASS" if ok else "V125_PARITY_FAIL")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "passed": ok,
            "rows": rows,
            "worst_rel_l2": worst,
            "path_mismatches": path_bad,
            "thresholds": {"rel_l2_numpy": TOL_REL},
            "grid": {"shapes": [s[0] for s in SHAPES], "dhs": DHS, "H": H},
            "dispatch_rule": "guard(N,dh) && (max_depth <= 1 || mean_depth <= max_mean_depth(dh)); max_mean_depth: 1 (dh 8/16), 15+dh/8 (32/48/64), 9*dh/4-6 (24/40/56), 7*dh/4-4 (tail dh)",
            "auto_flips_vs_v124": flips,
            "modes": ["auto", "KERNA_TREEWY=1", "KERNA_TREEWY=0", "KERNA_TREEWY=guard", "KERNA_SIMD=scalar"],
        }, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
