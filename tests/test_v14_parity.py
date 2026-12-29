#!/usr/bin/env python3
"""Numerical parity test for Kerna v1.4.0 against NumPy / PyTorch references.

Covers:
  A. Parallel top-k / argmax tournament fixtures of tests/test_v14_ops.krn
     (TOKPAR [1,131072] k=40, TOKMID [1,65536] k=40, TOKTIEBIG tied logits
     across chunk boundaries, plus SMP*/CH*/TREE*/STAR6 keys) against
     NumPy/Torch stable argsort (ties = smaller index first) and argmax.
  B. sample_topk_topp deterministic sampling chain: stable top-k -> temperature
     softmax over the k candidates (float32 expf) -> top-p nucleus prefix ->
     splitmix64(seed ^ row*gamma) inverse-CDF draw. Both a NumPy reference and
     a PyTorch reference must produce the exact token ids Kerna prints for:
       SMP1 [1,257] k=40 p=0.9 temp=0.8 seeds 1234/1235, temp=0.2, p=1e-9, k=1
       SMP2 [4,129] k=8 p=0.5 temp=1.0 seed=42 (per-row seed mixing)
       SMPTIE [1,130] tied logits k=6 p=1.0 temp=1.0 seeds 7..12
       SMPBIG [1,131072] k=64 p=0.95 temp=1.0 seeds 99/100
  C. gdn_verify_tree TreeStack prototype against the sequential GDN delta-rule
     recurrence (one token at a time, torch float32 reference):
       CH16  N=16 chain H=4 dh=16 vs gdn_scan (Kerna's own sequential scan)
       CH8   N=8 chain H=2 dh=8
       TREE31 perfect binary tree N=31 H=4 dh=16 (all 31 nodes via naive
              per-node parent-state clone in the reference)
       TREEST6 N=6 chain with non-zero random state0 [4, 256]
     plus structural checks: gdn_tree_slots values (chain 0, binary31 4,
     star6 4), peak states 5 vs 31 naive, analytic bytes.

Kerna's deterministic xorshift32 `rand` is emulated bit-for-bit (shared with
test_v12_parity.py).

Usage:
    python tests/test_v14_parity.py [--kernac ./kernac] [--cc zig|gcc] [--threads 4]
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


def f32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def kerna_rand_list(n, seed, scale):
    s = seed & 0xFFFFFFFF
    if s == 0:
        s = 0x9E3779B9
    out = []
    sc = f32(scale)
    for _ in range(n):
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= (s >> 17)
        s ^= (s << 5) & 0xFFFFFFFF
        u = f32(float(s >> 8) * (1.0 / 16777216.0))
        v = f32(f32(f32(u * 2.0) - 1.0) * sc)
        out.append(v)
    return out


def kerna_rand_np(shape, seed, scale):
    n = 1
    for d in shape:
        n *= d
    return np.array(kerna_rand_list(n, seed, scale), dtype=np.float32).reshape(*shape)


def kerna_rand_torch(shape, seed, scale):
    import torch as T
    n = 1
    for d in shape:
        n *= d
    return T.tensor(kerna_rand_list(n, seed, scale), dtype=T.float32).reshape(*shape)


def parse_kv(text):
    out = {}
    for ln in text.splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            out[k.strip()] = v.strip()
    return out


# ---- deterministic sampling reference (splitmix64, mirrors runtime) -------
MASK64 = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15


def splitmix_next(state):
    state = (state + GAMMA) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, (z ^ (z >> 31)) & MASK64


def rng_seed(seed, row):
    return ((seed & 0xFFFFFFFF) ^ (((row & 0xFFFFFFFF) * GAMMA) & MASK64)) & MASK64


def rng_uniform(seed, row):
    _, z = splitmix_next(rng_seed(seed, row))
    return (z >> 11) * (1.0 / 9007199254740992.0)


def sample_ref(vals, ids, k, top_p, temp, seed, row, exp_fn):
    """vals/ids: top-k candidates in stable descending order (length k).
    exp_fn receives a numpy/torch float32 array of (vals - vals[0]) / temp and
    returns float32 exponentials (np.exp / torch.exp, matching C expf)."""
    vals = vals[:k]
    ids = ids[:k]
    i0 = 0
    while i0 < k and not math.isfinite(float(vals[i0])):
        i0 += 1
    if i0 >= k:
        return 0.0
    maxlogit = vals[i0]
    z = ((vals - maxlogit) / f32(temp))
    e = exp_fn(z)                      # float32 exp
    w = [float(x) for x in e]          # C stores each expf result as double
    total = sum(w)
    target = float(f32(top_p)) * total
    acc = 0.0
    m = k
    for i in range(k):
        acc += w[i]
        if acc >= target:
            m = i + 1
            break
    kept = sum(w[:m])
    u = rng_uniform(seed, row)
    thr = u * kept
    c = 0.0
    pick = m - 1
    for i in range(m):
        c += w[i]
        if c > thr:
            pick = i
            break
    return int(ids[pick])


def sample_ref_np(x_row, k, top_p, temp, seed, row):
    ids = np.argsort(-x_row, kind="stable")[:k].astype(np.int64)
    vals = x_row[ids]
    return sample_ref(vals, ids, k, top_p, temp, seed, row, lambda z: np.exp(z.astype(np.float32)))


def sample_ref_torch(x_row, k, top_p, temp, seed, row):
    order = torch.argsort(-x_row, stable=True)[:k]
    ids = [int(v) for v in order.tolist()]
    vals = x_row[order]
    return sample_ref(vals, ids, k, top_p, temp, seed, row,
                      lambda z: torch.exp(z.to(torch.float32)))


# ---- GDN sequential delta-rule reference -----------------------------------
def gdn_step_torch(S, q, k, v, wb, wa, H, dh):
    import torch as T
    qh = q.reshape(H, dh)
    kh = k.reshape(H, dh)
    vh = v.reshape(H, dh)
    nq = qh.pow(2).sum(dim=-1, keepdim=True).sqrt().clamp_min(1.0e-12)
    nk = kh.pow(2).sum(dim=-1, keepdim=True).sqrt().clamp_min(1.0e-12)
    qhat = qh * (1.0 / math.sqrt(dh)) / nq
    khat = kh / nk
    beta = T.sigmoid(wb)
    alpha = T.sigmoid(wa)
    P = S * alpha[:, None, None]
    pred = T.einsum("hij,hi->hj", P, khat)
    err = vh - pred
    S2 = P + beta[:, None, None] * khat[:, :, None] * err[:, None, :]
    o = T.einsum("hij,hi->hj", S2, qhat)
    ms = o.pow(2).mean(dim=-1, keepdim=True) + 1.0e-6
    out = o / ms.sqrt()
    return S2, out.reshape(-1)


def tree_ref_torch(q, k, v, wb, wa, parents, state0, H, dh):
    """Naive per-node parent-state clone reference (the memory-heavy baseline
    TreeStack/our kernel avoids). Returns outputs [N, D] and states list."""
    import torch as T
    N = q.shape[0]
    states = []
    outs = []
    for i in range(N):
        p = int(parents[i])
        S = state0.clone() if p < 0 else states[p].clone()
        S2, o = gdn_step_torch(S, q[i], k[i], v[i], wb[i], wa[i], H, dh)
        states.append(S2)
        outs.append(o)
    return T.stack(outs, dim=0), states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernac", default=str(ROOT / "kernac"))
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json-out")
    args = ap.parse_args()

    if torch is None and np is None:
        print("SKIP: neither torch nor numpy is importable in this interpreter")
        return 3

    with tempfile.TemporaryDirectory(prefix="kerna-v14-parity-") as td:
        td = Path(td)
        src = ROOT / "tests" / "test_v14_ops.krn"
        binpath = td / "test_v14_ops.bin"
        cmd = [args.kernac, "build", str(src), "-o", str(binpath)]
        if args.cc:
            cmd += ["--cc", args.cc]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"kernac build failed:\n{p.stdout}\n{p.stderr}")
        env = dict(os.environ)
        env["KERNA_THREADS"] = str(args.threads)
        r = subprocess.run([str(binpath)], capture_output=True, text=True, env=env)
        if r.returncode != 0:
            raise RuntimeError(f"Kerna binary failed:\n{r.stdout}\n{r.stderr}")
        ker = parse_kv(r.stdout)

        def kf(key):
            return float(ker[key])

        rows = []
        numpy_rows = []

        def check(name, kerna_val, ref_val, tol, engine="torch"):
            diff = abs(kerna_val - ref_val)
            ok = math.isfinite(diff) and diff <= tol
            rows.append({"metric": name, "engine": engine, "kerna": kerna_val,
                         "ref": ref_val, "abs_diff": diff, "tol": tol, "pass": ok})
            return ok

        # ================= A. top-k / argmax + C structural =================
        # structural / memory keys (exact)
        for name, val in [("CH16_SLOTS", 0.0), ("CH8_SLOTS", 0.0),
                          ("TREE31_SLOTS", 4.0), ("STAR6_SLOTS", 4.0),
                          ("TREEST6_SLOTS", 0.0), ("TREE31_PEAK_STATES", 5.0),
                          ("TREE31_STATE_BYTES", 4096.0),
                          ("TREE31_STACK_BYTES", 20480.0),
                          ("TREE31_NAIVE_BYTES", 126976.0),
                          ("SMP1_DET", 0.0), ("SMP1_K1_VS_AM", 0.0),
                          ("TOKPAR_K1_VS_ARGMAX", 0.0),
                          ("TOKTIE_I0", 17.0), ("TOKTIE_I1", 32767.0),
                          ("TOKTIE_I2", 32768.0), ("TOKTIE_I3", 65535.0),
                          ("TOKTIE_I4", 65536.0), ("TOKTIE_I5", 90000.0),
                          ("TOKTIE_I6", 98304.0), ("TOKTIE_I7", 131071.0),
                          ("TOKTIE_AM", 17.0), ("TOKTIE_SUM", float(sum(
                              [17, 32767, 32768, 65535, 65536, 90000, 98304, 131071])))]:
            check(name, kf(name), val, 1e-9)
        check("TREE31_SAVING_X", kf("TREE31_SAVING_X"), 31.0 / 5.0, 1e-5)

        # TOKPAR [1,131072] rand(1501,3.0)
        x = kerna_rand_np((1, 131072), 1501, 3.0)
        if np is not None:
            ids40 = np.argsort(-x[0], kind="stable")[:40].astype(np.float64)
            check("TOKPAR_SUM", kf("TOKPAR_SUM"), float(ids40.sum()), 0.0, "numpy")
            check("TOKPAR_ID0", kf("TOKPAR_ID0"), float(ids40[0]), 0.0, "numpy")
            check("TOKPAR_ID1", kf("TOKPAR_ID1"), float(ids40[1]), 0.0, "numpy")
            check("TOKPAR_ID39", kf("TOKPAR_ID39"), float(ids40[39]), 0.0, "numpy")
            check("TOKPAR_AM", kf("TOKPAR_AM"), float(np.argmax(x[0])), 0.0, "numpy")
        if torch is not None:
            xt = torch.tensor(x[0])
            ids40t = torch.argsort(-xt, stable=True)[:40].to(torch.float64)
            check("TOKPAR_SUM", kf("TOKPAR_SUM"), float(ids40t.sum()), 0.0, "torch")
            check("TOKPAR_ID0", kf("TOKPAR_ID0"), float(ids40t[0]), 0.0, "torch")
            check("TOKPAR_ID39", kf("TOKPAR_ID39"), float(ids40t[39]), 0.0, "torch")
            check("TOKPAR_AM", kf("TOKPAR_AM"), float(torch.argmax(xt)), 0.0, "torch")

        # TOKMID [1,65536] rand(1502,3.0)
        xm = kerna_rand_np((1, 65536), 1502, 3.0)
        if np is not None:
            ids40 = np.argsort(-xm[0], kind="stable")[:40].astype(np.float64)
            check("TOKMID_SUM", kf("TOKMID_SUM"), float(ids40.sum()), 0.0, "numpy")
            check("TOKMID_ID0", kf("TOKMID_ID0"), float(ids40[0]), 0.0, "numpy")
            check("TOKMID_ID39", kf("TOKMID_ID39"), float(ids40[39]), 0.0, "numpy")
            check("TOKMID_AM", kf("TOKMID_AM"), float(np.argmax(xm[0])), 0.0, "numpy")

        # ================= B. sample_topk_topp parity =================
        # SMP1 [1,257] rand(1511,3.0)
        xs = kerna_rand_np((1, 257), 1511, 3.0)
        cases_smp1 = [
            ("SMP1_A", 40, 0.9, 0.8, 1234),
            ("SMP1_B", 40, 0.9, 0.8, 1235),
            ("SMP1_HOT", 40, 0.9, 0.2, 1234),
            ("SMP1_PMIN", 40, 1.0e-9, 1.0, 1234),
            ("SMP1_K1", 1, 0.9, 1.0, 1234),
        ]
        for key, k, tp, tm, sd in cases_smp1:
            if np is not None:
                ref = sample_ref_np(xs[0], k, tp, tm, sd, 0)
                check(key, kf(key), float(ref), 0.0, "numpy")
            if torch is not None:
                ref = sample_ref_torch(torch.tensor(xs[0]), k, tp, tm, sd, 0)
                check(key, kf(key), float(ref), 0.0, "torch")
        if np is not None:
            check("SMP1_K1_VS_AM", kf("SMP1_K1"), float(np.argmax(xs[0])), 0.0, "numpy")

        # SMP2 [4,129] rand(1521,2.0) k=8 p=0.5 temp=1.0 seed=42
        x2 = kerna_rand_np((4, 129), 1521, 2.0)
        for row in range(4):
            if np is not None:
                ref = sample_ref_np(x2[row], 8, 0.5, 1.0, 42, row)
                check(f"SMP2_R{row}", kf(f"SMP2_R{row}"), float(ref), 0.0, "numpy")
            if torch is not None:
                ref = sample_ref_torch(torch.tensor(x2[row]), 8, 0.5, 1.0, 42, row)
                check(f"SMP2_R{row}", kf(f"SMP2_R{row}"), float(ref), 0.0, "torch")
        if np is not None:
            refsum = sum(sample_ref_np(x2[row], 8, 0.5, 1.0, 42, row) for row in range(4))
            check("SMP2_SUM", kf("SMP2_SUM"), float(refsum), 0.0, "numpy")

        # SMPTIE [1,130] tied logits k=6 p=1.0 temp=1.0 seeds 7..12
        tie = np.zeros(130, dtype=np.float32)
        tie[5] = 2.0
        tie[70] = 2.0
        tie[129] = 2.0
        tie[3] = 1.0
        tie[128] = 1.0
        tie[64] = 0.5
        for sd in range(7, 13):
            if np is not None:
                ref = sample_ref_np(tie, 6, 1.0, 1.0, sd, 0)
                check(f"SMPTIE_{sd}", kf(f"SMPTIE_{sd}"), float(ref), 0.0, "numpy")
            if torch is not None:
                ref = sample_ref_torch(torch.tensor(tie), 6, 1.0, 1.0, sd, 0)
                check(f"SMPTIE_{sd}", kf(f"SMPTIE_{sd}"), float(ref), 0.0, "torch")

        # SMPBIG [1,131072] rand(1531,3.0) k=64 p=0.95 temp=1.0 seeds 99/100
        xb = kerna_rand_np((1, 131072), 1531, 3.0)
        for key, sd in [("SMPBIG_99", 99), ("SMPBIG_100", 100)]:
            if np is not None:
                ref = sample_ref_np(xb[0], 64, 0.95, 1.0, sd, 0)
                check(key, kf(key), float(ref), 0.0, "numpy")
            if torch is not None:
                ref = sample_ref_torch(torch.tensor(xb[0]), 64, 0.95, 1.0, sd, 0)
                check(key, kf(key), float(ref), 0.0, "torch")

        # ================= C. GDN tree parity =================
        tree_mem = {
            "TREE31": {"N": 31, "H": 4, "dh": 16,
                       "naive_states": 31, "stack_states": 5, "slots": 4,
                       "saving_x": 31.0 / 5.0,
                       "state_bytes": 4096, "naive_bytes": 126976,
                       "stack_bytes": 20480},
        }
        if torch is not None:
            # CH16: N=16 chain H=4 dh=16
            H, dh, N = 4, 16, 16
            q = kerna_rand_torch((N, H * dh), 1601, 0.4)
            k = kerna_rand_torch((N, H * dh), 1602, 0.4)
            v = kerna_rand_torch((N, H * dh), 1603, 0.4)
            wb = kerna_rand_torch((N, H), 1604, 0.5)
            wa = kerna_rand_torch((N, H), 1605, 0.5)
            S = torch.zeros(H, dh, dh, dtype=torch.float32)
            outs = []
            for i in range(N):
                S, o = gdn_step_torch(S, q[i], k[i], v[i], wb[i], wa[i], H, dh)
                outs.append(o)
            out16 = torch.stack(outs, dim=0)
            check("CH16_SUM", kf("CH16_SUM"), float(out16.sum()), 2e-4, "torch")
            check("CH16_SCAN_SUM", kf("CH16_SCAN_SUM"), float(out16.sum()), 2e-4, "torch")
            check("CH16_LAST", kf("CH16_LAST"), float(out16.reshape(-1)[-1]), 2e-5, "torch")
            check("CH16_MAXDIFF", kf("CH16_MAXDIFF"), 0.0, 1e-6, "torch")

            # CH8: N=8 chain H=2 dh=8
            H, dh, N = 2, 8, 8
            q = kerna_rand_torch((N, H * dh), 1611, 0.4)
            k = kerna_rand_torch((N, H * dh), 1612, 0.4)
            v = kerna_rand_torch((N, H * dh), 1613, 0.4)
            wb = kerna_rand_torch((N, H), 1614, 0.5)
            wa = kerna_rand_torch((N, H), 1615, 0.5)
            S = torch.zeros(H, dh, dh, dtype=torch.float32)
            outs = []
            for i in range(N):
                S, o = gdn_step_torch(S, q[i], k[i], v[i], wb[i], wa[i], H, dh)
                outs.append(o)
            out8 = torch.stack(outs, dim=0)
            check("CH8_SUM", kf("CH8_SUM"), float(out8.sum()), 2e-4, "torch")
            check("CH8_LAST", kf("CH8_LAST"), float(out8.reshape(-1)[-1]), 2e-5, "torch")
            check("CH8_MAXDIFF", kf("CH8_MAXDIFF"), 0.0, 1e-6, "torch")

            # TREE31: perfect binary tree N=31 H=4 dh=16
            H, dh, N = 4, 16, 31
            q = kerna_rand_torch((N, H * dh), 1631, 0.4)
            k = kerna_rand_torch((N, H * dh), 1632, 0.4)
            v = kerna_rand_torch((N, H * dh), 1633, 0.4)
            wb = kerna_rand_torch((N, H), 1634, 0.5)
            wa = kerna_rand_torch((N, H), 1635, 0.5)
            parents = [-1] + [(i - 1) // 2 for i in range(1, N)]
            st0 = torch.zeros(H, dh * dh, dtype=torch.float32).reshape(H, dh, dh)
            out31, _states = tree_ref_torch(q, k, v, wb, wa, parents, st0, H, dh)
            check("TREE31_SUM", kf("TREE31_SUM"), float(out31.sum()), 3e-4, "torch")
            check("TREE31_N0", kf("TREE31_N0"), float(out31[0, 0]), 2e-5, "torch")
            check("TREE31_N1", kf("TREE31_N1"), float(out31[1, 0]), 2e-5, "torch")
            check("TREE31_N15", kf("TREE31_N15"), float(out31[15, 0]), 2e-5, "torch")
            check("TREE31_LAST", kf("TREE31_LAST"), float(out31[30, 63]), 2e-5, "torch")

            # TREEST6: N=6 chain with non-zero random state0 [4,256]
            H, dh, N = 4, 16, 6
            q = kerna_rand_torch((N, H * dh), 1651, 0.4)
            k = kerna_rand_torch((N, H * dh), 1652, 0.4)
            v = kerna_rand_torch((N, H * dh), 1653, 0.4)
            wb = kerna_rand_torch((N, H), 1654, 0.5)
            wa = kerna_rand_torch((N, H), 1655, 0.5)
            st0 = kerna_rand_torch((H, dh * dh), 1660, 0.15).reshape(H, dh, dh)
            parents = [-1] + [i - 1 for i in range(1, N)]
            out6, _ = tree_ref_torch(q, k, v, wb, wa, parents, st0, H, dh)
            check("TREEST6_SUM", kf("TREEST6_SUM"), float(out6.sum()), 2e-4, "torch")
            check("TREEST6_N0", kf("TREEST6_N0"), float(out6[0, 0]), 2e-5, "torch")
            check("TREEST6_LAST", kf("TREEST6_LAST"), float(out6[5, 63]), 2e-5, "torch")

        ok = all(r["pass"] for r in rows)
        n_np = sum(1 for r in rows if r["engine"] == "numpy")
        n_torch = sum(1 for r in rows if r["engine"] == "torch")
        print(f"engines: numpy={'yes' if np is not None else 'no'} ({n_np} checks), "
              f"torch={'yes' if torch is not None else 'no'} ({n_torch} checks) | "
              f"threads={args.threads}")
        print(f"\n{'metric':<22} {'engine':>7} {'Kerna':>14} {'reference':>14} "
              f"{'abs_diff':>11} {'tol':>9}  result")
        for r in rows:
            print(f"{r['metric']:<22} {r['engine']:>7} {r['kerna']:>14.7g} {r['ref']:>14.7g} "
                  f"{r['abs_diff']:>11.3e} {r['tol']:>9.1e}  {'PASS' if r['pass'] else 'FAIL'}")
        worst = max((r["abs_diff"] for r in rows), default=0.0)
        print(f"\nparity: {sum(r['pass'] for r in rows)}/{len(rows)} pass, max abs diff {worst:.3e}")
        print("V14_PARITY_PASS" if ok else "V14_PARITY_FAIL")
        if args.json_out:
            Path(args.json_out).write_text(json.dumps({
                "passed": ok, "rows": rows, "numpy_available": np is not None,
                "torch_available": torch is not None, "tree_memory": tree_mem,
                "max_abs_diff": worst,
            }, indent=2))
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
