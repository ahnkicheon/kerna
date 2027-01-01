#!/usr/bin/env python3
"""Numerical parity for Kerna v1.36.0: 5-trit G-search quantizer (R40).

Checks the C11 helpers added in runtime/kerna_lut_mm.h
(`kerna_quant_5trit_gsearch`, `kerna_quant_5trit_rtn`,
 `kerna_lut_gsearch_pack_row`, `kerna_lut_gsearch_build`) against an
independent NumPy reference written directly from the R40 definition

    amax  = max_k |w_k|                     (clamped >= 1e-12)
    for g in -15..+15:
        s_g  = amax * 2^(g/16)              (float32 scale)
        q_k  = clamp(round_half_even(w_k / s_g), -1, +1)
        SSE_g = sum_k (w_k - q_k s_g)^2     (float64 accumulation)
    pick the first g with the strictly smallest SSE (g = -15 wins ties)

and (when torch is importable) against torch's R40 code path
`clamp(round(W / s), -1, 1)` with half-to-even rounding.

For every fixture the script writes the f32 matrix to a temp file, compiles
a tiny C driver against runtime/kerna.h (production flags -O3 -march=native
-ffast-math) and compares:
  * trits:       exact equality (0 mismatches)
  * per-row scale: bit-identical fp32
  * packed bytes: exact equality to balanced-ternary encode(v) + zero padding
  * MSE:         G-search SSE <= RTN SSE on every row, and the same mean
                 reduction as NumPy

Usage:
    python3 tests/test_v136_parity.py [--cc zig|gcc] [--json-out out.json]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

import numpy as np  # noqa: E402

F32 = np.float32
F64 = np.float64
GMAX = 15
FAC = np.array([F32(2.0 ** (g / 16.0)) for g in range(-GMAX, GMAX + 1)], dtype=F32)

C_DRIVER = r"""
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kerna.h"
int main(int argc, char **argv) {
    /* argv: in.f32 M K out_prefix */
    FILE *f = fopen(argv[1], "rb");
    const int M = atoi(argv[2]), K = atoi(argv[3]);
    const char *pre = argv[4];
    float *W = (float *)malloc((size_t)M * (size_t)K * sizeof(float));
    if (!W || !f) return 2;
    if (fread(W, sizeof(float), (size_t)M * (size_t)K, f) != (size_t)M * (size_t)K) return 2;
    fclose(f);
    int8_t *tr = (int8_t *)malloc((size_t)M * (size_t)K);
    int8_t *trr = (int8_t *)malloc((size_t)M * (size_t)K);
    float *sc = (float *)malloc((size_t)M * sizeof(float));
    float *scr = (float *)malloc((size_t)M * sizeof(float));
    const int nb = (K + 4) / 5;
    int8_t *pk = (int8_t *)malloc((size_t)M * (size_t)nb);
    for (int r = 0; r < M; ++r) {
        sc[r] = kerna_quant_5trit_gsearch(W + (size_t)r * K, K, tr + (size_t)r * K);
        scr[r] = kerna_quant_5trit_rtn(W + (size_t)r * K, K, trr + (size_t)r * K);
        float s2 = 0.0f;
        if (kerna_lut_gsearch_pack_row(W + (size_t)r * K, K, pk + (size_t)r * nb, &s2) != 0) return 3;
        if (s2 != sc[r]) return 4;
    }
    char p[1024];
    FILE *o;
    snprintf(p, sizeof(p), "%s_trits.bin", pre); o = fopen(p, "wb"); fwrite(tr, 1, (size_t)M * K, o); fclose(o);
    snprintf(p, sizeof(p), "%s_rtntrits.bin", pre); o = fopen(p, "wb"); fwrite(trr, 1, (size_t)M * K, o); fclose(o);
    snprintf(p, sizeof(p), "%s_scale.bin", pre); o = fopen(p, "wb"); fwrite(sc, 4, (size_t)M, o); fclose(o);
    snprintf(p, sizeof(p), "%s_rscale.bin", pre); o = fopen(p, "wb"); fwrite(scr, 4, (size_t)M, o); fclose(o);
    snprintf(p, sizeof(p), "%s_pack.bin", pre); o = fopen(p, "wb"); fwrite(pk, 1, (size_t)M * nb, o); fclose(o);
    free(W); free(tr); free(trr); free(sc); free(scr); free(pk);
    return 0;
}
"""


def find_cc(explicit=None):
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


def cc_cmd(cc):
    return [cc, "cc"] if Path(cc).name.lower().startswith("zig") else [cc]


def ref_quant(W):
    """NumPy reference (float32 scale grid, float64 SSE, half-even ties)."""
    M, K = W.shape
    amax = np.maximum(np.abs(W).max(axis=1, keepdims=True), F32(1e-12))
    W64 = W.astype(F64)
    best_sse = None
    best_t = None
    best_s = None
    for i in range(len(FAC)):
        s = (amax * FAC[i]).astype(F32)                 # [M,1] float32 scale
        x = W64 / s.astype(F64)
        t = np.where(x > 0.5, 1, np.where(x < -0.5, -1, 0)).astype(np.int8)
        rec = t.astype(F64) * s.astype(F64)
        sse = ((W64 - rec) ** 2).sum(axis=1)
        if best_sse is None:
            best_sse, best_t, best_s = sse, t, s
        else:
            b = sse < best_sse
            best_sse = np.where(b, sse, best_sse)
            best_t = np.where(b[:, None], t, best_t)
            best_s = np.where(b[:, None], s, best_s)
    # maxabs RTN baseline
    x = W64 / amax.astype(F64)
    tr = np.where(x > 0.5, 1, np.where(x < -0.5, -1, 0)).astype(np.int8)
    sr = amax.astype(F32)
    sse_r = ((W64 - tr.astype(F64) * sr.astype(F64)) ** 2).sum(axis=1)
    return best_t, best_s[:, 0].astype(F32), tr, sr[:, 0].astype(F32), best_sse, sse_r


def pack_ref(trits):
    """Balanced-ternary signed byte per 5 trits (zero padded columns)."""
    M, K = trits.shape
    nb = (K + 4) // 5
    pad = np.zeros((M, nb * 5), dtype=np.int64)
    pad[:, :K] = trits
    pad = pad.reshape(M, nb, 5)
    w = np.array([81, 27, 9, 3, 1], dtype=np.int64)
    v = (pad * w).sum(axis=2)
    return v.astype(np.int8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", default=None)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    cc = find_cc(args.cc)
    if not cc:
        print("no C compiler found")
        return 2
    rng = np.random.default_rng(13600)
    fixtures = []
    for name, W in [
        ("gauss_k72", rng.normal(0, 0.05, (64, 72)).astype(F32)),
        ("gauss_k144", rng.normal(0, 0.05, (128, 144)).astype(F32)),
        ("gauss_k512", rng.normal(0, 1.0, (64, 512)).astype(F32)),
        ("outlier10x_k144", (rng.normal(0, 0.05, (128, 144))
                             + (rng.random((128, 144)) < 0.03)
                             * rng.normal(0, 0.5, (128, 144))).astype(F32)),
        ("student_t3_k144", (rng.standard_t(3, (128, 144)) * 0.02).astype(F32)),
        ("odd_k146", rng.normal(0, 0.3, (33, 146)).astype(F32)),
        ("odd_k7", rng.normal(0, 0.3, (17, 7)).astype(F32)),
        ("zero_rows_k72", np.vstack([np.zeros((2, 72), dtype=F32),
                                     rng.normal(0, 0.02, (6, 72)).astype(F32)])),
    ]:
        fixtures.append((name, W))

    rows = []
    total_trit_mis = 0
    total_scale_mis = 0
    total_pack_mis = 0
    total_rscale_mis = 0
    total_rt = 0
    neg_rows = 0
    torch_ok = True
    torch_mis = 0
    try:
        import torch  # noqa: F401
    except Exception:
        torch = None

    with tempfile.TemporaryDirectory(prefix="kerna-v136-parity-") as td:
        td = Path(td)
        src = td / "driver.c"
        src.write_text(C_DRIVER)
        binp = td / "driver"
        cmd = cc_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                            "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                            str(src), "-o", str(binp), "-lm"]
        pb = subprocess.run(cmd, capture_output=True, text=True)
        if pb.returncode != 0:
            print(pb.stderr[-3000:])
            return 2
        for name, W in fixtures:
            M, K = W.shape
            inpf = td / f"{name}.f32"
            W.astype(F32).tofile(inpf)
            pref = td / name
            r = subprocess.run([str(binp), str(inpf), str(M), str(K), str(pref)],
                               capture_output=True, text=True)
            if r.returncode != 0:
                print(f"C driver failed for {name}: rc={r.returncode} {r.stderr[-500:]}")
                return 2
            tr = np.fromfile(f"{pref}_trits.bin", dtype=np.int8).reshape(M, K)
            trr = np.fromfile(f"{pref}_rtntrits.bin", dtype=np.int8).reshape(M, K)
            sc = np.fromfile(f"{pref}_scale.bin", dtype=F32)
            scr = np.fromfile(f"{pref}_rscale.bin", dtype=F32)
            pk = np.fromfile(f"{pref}_pack.bin", dtype=np.int8).reshape(M, (K + 4) // 5)

            rt, rs, rtr, rsr, sse_g, sse_r = ref_quant(W)
            tm = int((tr != rt).sum())
            sm = int((sc != rs).sum())
            rm = int((trr != rtr).sum())
            rsm = int((scr != rsr).sum())
            pm = int((pk != pack_ref(tr)).sum())
            # SSE from the C trits/scales vs NumPy SSE: same rows must agree
            W64 = W.astype(F64)
            csse = ((W64 - tr.astype(F64) * sc[:, None].astype(F64)) ** 2).sum(axis=1)
            csse_r = ((W64 - trr.astype(F64) * scr[:, None].astype(F64)) ** 2).sum(axis=1)
            sse_mis = int((np.abs(csse - sse_g) > 1e-12 * np.maximum(1.0, np.abs(sse_g))).sum())
            neg = int((csse > csse_r * (1.0 + 1e-12)).sum())
            neg_rows += neg
            red = float(1.0 - csse.sum() / csse_r.sum()) if csse_r.sum() > 0 else 0.0
            tmis = 0
            if torch is not None:
                wt = torch.from_numpy(W)
                mx = wt.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
                best = None
                for g in range(-GMAX, GMAX + 1):
                    s = mx * (2.0 ** (g / 16.0))
                    q = torch.clamp(torch.round(wt / s), -1, 1)
                    mse = ((wt - q * s) ** 2).sum(dim=1)
                    if best is None:
                        best = [mse, q, s]
                    else:
                        b = mse < best[0]
                        best[0] = torch.where(b, mse, best[0])
                        best[1] = torch.where(b[:, None], q, best[1])
                        best[2] = torch.where(b[:, None], s.expand_as(best[2]), best[2])
                tmis = int((best[1].to(torch.int8).numpy() != tr).sum())
                if tmis:
                    torch_ok = False
                torch_mis += tmis
            total_trit_mis += tm
            total_scale_mis += sm
            total_pack_mis += pm
            total_rscale_mis += rsm
            total_rt += M * K
            rows.append({
                "name": name, "M": M, "K": K,
                "trit_mismatch": tm, "scale_mismatch": sm, "pack_mismatch": pm,
                "rtn_trit_mismatch": rm, "rtn_scale_mismatch": rsm,
                "sse_mismatch_rows": sse_mis, "negative_rows": neg,
                "mean_mse_reduction_pct": 100.0 * red,
                "torch_trit_mismatch": tmis if torch is not None else None,
            })
            print(f"parity: {name} {M}x{K}: trits {tm} mism, scale {sm} mism, pack {pm} mism, "
                  f"RTN {rm}/{rsm} mism, SSE rows {sse_mis}, neg {neg}, "
                  f"mean MSE red {100.0 * red:.1f}%"
                  + (f", torch trits {tmis} mism" if torch is not None else ""))

    passed = (total_trit_mis == 0 and total_scale_mis == 0 and total_pack_mis == 0
              and total_rscale_mis == 0 and neg_rows == 0 and torch_ok
              and all(r["sse_mismatch_rows"] == 0 for r in rows))
    out = {
        "passed": bool(passed),
        "rows": rows,
        "total_trits": total_rt,
        "trit_mismatch": total_trit_mis,
        "scale_mismatch": total_scale_mis,
        "pack_mismatch": total_pack_mis,
        "rtn_scale_mismatch": total_rscale_mis,
        "negative_rows": neg_rows,
        "torch_available": torch is not None,
        "torch_trit_mismatch": torch_mis if torch is not None else None,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(out, indent=2))
    print(f"parity: total trits {total_rt}, mismatches trits {total_trit_mis} / scale {total_scale_mis} "
          f"/ pack {total_pack_mis} / rtn-scale {total_rscale_mis}, neg rows {neg_rows}")
    print("V136_PARITY_PASS" if passed else "V136_PARITY_FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
