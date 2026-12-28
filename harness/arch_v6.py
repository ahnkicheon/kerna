#!/usr/bin/env python3
"""Kerna v0.7.0 compute-matched 5-seed paired ablation:
3 GDN + 1 RoPE attention (D=64, 4 distinct layers) vs 4 distinct full RoPE
attention layers (D=64) on mix_induction, plus T=64/T=128 step latency and
analytic KV/state bytes.

Why this ablation: the v0.6.0 `V5_gdn` vs `V4_loop4_LS` comparison was
confounded (V5 had 18.3x params / 4.75x train MACs and V4 was a shared looped
layer at D=32). This script pairs two ISOMORPHIC-BUDGET architectures:

  Arm GDN_3to1  = 3 x Gated DeltaNet blocks (fused gdn_scan, per-head RMSNorm,
                  write/decay gates) + 1 x full RoPE attention block, each with
                  its own weights, D=64, H=4 (dh=16), SwiGLU D=64 -> FF=128,
                  per-branch LayerScale(0.1), Engram(1024x16) prelude.
                  167,952 dense params + 16,384 table, 8,577,024 train MACs/step
                  at T=16 (this is exactly the examples/kerna_arch_v5_gdn.krn
                  architecture; init offsets reproduce it at seed 101).
  Arm ATTN4     = 4 x full RoPE attention blocks (single head over width D=64,
                  scaled qk^T by 1/sqrt(64)=0.125), each with its own weights,
                  same SwiGLU FF=128, LayerScale(0.1), Engram prelude.
                  166,416 dense params + 16,384 table, 8,355,840 train MACs/step
                  at T=16  ->  0.991x params, 0.974x MACs (compute-matched).

Protocol (identical to harness/arch_v4.py / arch_v5.py):
  task mix_induction (T=16, V=8), 1200 AdamW steps, lr 0.006, beta1 0.9,
  beta2 0.999, eps 1e-8, wd 0.01; seeds [101,202,303,404,505]; per-seed init
  stream rand(seed*17 + offset); train stream 1000 + (seed%1000)*50 + step;
  8 fixed held-out eval sequences (seeds 70001..70008).

Latency proof: for both arms, a T-generic copy of the same model (same
params/init, T=64 and T=128 random-token forward+backward+AdamW steps) is run
for LAT_STEPS measured steps (5 warmup) to record ms/step and F32 inference
us/seq; analytic KV/state bytes are reported for T=16/64/128/512.

Outputs harness/arch_v6_results.json and appends one truthful verdict record
to harness/ledger.jsonl (ADOPT / TIE / REJECT).

Usage:
  python3 harness/arch_v6.py [--seeds 101,202,303,404,505] [--steps 1200]
                             [--lat-steps 200] [--threads 4] [--cc zig]
"""

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARNESS = ROOT / "harness"
KERNAC = str(ROOT / "kernac")
sys.path.insert(0, str(HARNESS))
import closed_loop as cl  # noqa: E402

TASK = "mix_induction"
SEEDS5 = [101, 202, 303, 404, 505]

# ---- geometry (shared by both arms) ----
D = 64; H = 4; DH = 16; FF = 128; T = 16; V = 8
ETAB_ROWS = 1024; ETAB_DIM = 16

ARM_BLOCKS = {
    "GDN_3to1": ["gdn", "gdn", "gdn", "attn"],
    "ATTN4": ["attn", "attn", "attn", "attn"],
}

GDN_INIT = ("wq", "wk", "wv", "wo", "wbg", "wag", "wg", "wu", "w2")
ATTN_INIT = ("wq", "wk", "wv", "wo", "wg", "wu", "w2")
GDN_SIG = ("wq", "wk", "wv", "wbg", "wag", "wo", "wg", "wu", "w2", "lso", "lsf")
ATTN_SIG = ("wq", "wk", "wv", "wo", "wg", "wu", "w2", "lso", "lsf")


def arm_params(blocks):
    params = ["emb", "etable", "egate", "ewE", "whead"]
    for b, typ in enumerate(blocks):
        for nm in (GDN_SIG if typ == "gdn" else ATTN_SIG):
            params.append(f"{nm}{b}")
    return params


def arm_shapes(blocks):
    shapes = {"emb": (V, D), "etable": (ETAB_ROWS, ETAB_DIM), "egate": (ETAB_DIM,),
              "ewE": (ETAB_DIM, D), "whead": (D, V)}
    for b, typ in enumerate(blocks):
        for nm in ("wq", "wk", "wv", "wo"):
            shapes[f"{nm}{b}"] = (D, D)
        if typ == "gdn":
            for nm in ("wbg", "wag"):
                shapes[f"{nm}{b}"] = (D, H)
        for nm in ("wg", "wu"):
            shapes[f"{nm}{b}"] = (D, FF)
        shapes[f"w2{b}"] = (FF, D)
        for nm in ("lso", "lsf"):
            shapes[f"{nm}{b}"] = (1, D)
    return shapes


def sig_str(shape):
    if len(shape) == 1:
        return f"Tensor<f32, [{shape[0]}]>"
    return f"Tensor<f32, [{shape[0]}, {shape[1]}]>"


def param_count_active(blocks):
    total = 0
    for p, sh in arm_shapes(blocks).items():
        if p == "etable":
            continue
        n = 1
        for d in sh:
            n *= d
        total += n
    return total


def forward_macs(blocks, Tlen):
    macs = Tlen * V * D                    # xoh @ emb
    macs += Tlen * ETAB_DIM * D            # engram projection ewE
    for typ in blocks:
        if typ == "gdn":
            macs += 4 * Tlen * D * D       # q, k, v, o projections
            macs += 2 * Tlen * D * H       # write/decay gate projections
            macs += 3 * Tlen * H * DH * DH  # gdn_scan: pred + update + readout
        else:
            macs += 4 * Tlen * D * D       # q, k, v, o projections
            macs += 2 * Tlen * Tlen * D    # qk^T + pv
        macs += 2 * Tlen * D * FF + Tlen * FF * D  # SwiGLU (wg, wu, w2)
    macs += Tlen * D * V                   # lm head
    return macs


def kv_bytes(blocks, Tlen):
    n_gdn = sum(1 for t in blocks if t == "gdn")
    n_attn = sum(1 for t in blocks if t == "attn")
    gdn = n_gdn * H * DH * DH * 4
    attn = 2 * Tlen * D * 4
    hybrid = gdn + n_attn * attn
    full4 = 4 * attn
    return {
        "T": Tlen, "n_gdn": n_gdn, "n_attn": n_attn,
        "gdn_state_bytes": gdn, "attn_kv_bytes_per_layer": attn,
        "total_bytes": hybrid, "full4_attn_bytes": full4,
        "saved_vs_full4_pct": round((1.0 - hybrid / full4) * 100.0, 2),
    }


def init_scale(name):
    if name == "egate":
        return 0.0
    if name.startswith("lso") or name.startswith("lsf"):
        return -0.1           # full(0.1)
    if name == "emb":
        return 0.9
    if name == "etable":
        return 0.05
    if name == "ewE":
        return 0.1
    return 0.15


def init_offsets(blocks):
    """Offsets reproducing arch_v5.py / examples/kerna_arch_v5_gdn.krn at seed 101."""
    offs = {"emb": 3001, "etable": 3002, "egate": 0, "ewE": 3004, "whead": 3005}
    seq = 3284
    for b, typ in enumerate(blocks):
        for nm in (GDN_INIT if typ == "gdn" else ATTN_INIT):
            offs[f"{nm}{b}"] = seq
            seq += 1
    for p in arm_params(blocks):
        offs.setdefault(p, 0)
    return offs


def body_lines(blocks):
    L = []
    L.append("    let x0 = matmul(xoh, emb);")
    L.append("    let ee = engram_lookup(ids, etable, egate);")
    L.append("    let ep = matmul(ee, ewE);")
    L.append("    let h0 = add(x0, ep);")
    prev = "h0"
    for b, typ in enumerate(blocks):
        nxt = f"h{b + 1}"
        if typ == "gdn":
            L.append(f"    // ---- block {b}: GDN (fused gdn_scan, 3:1 hybrid) ----")
            L.append(f"    let n{b} = rmsnorm({prev});")
            L.append(f"    let q{b} = matmul(n{b}, wq{b});")
            L.append(f"    let k{b} = matmul(n{b}, wk{b});")
            L.append(f"    let v{b} = matmul(n{b}, wv{b});")
            L.append(f"    let bg{b} = matmul(n{b}, wbg{b});")
            L.append(f"    let ag{b} = matmul(n{b}, wag{b});")
            L.append(f"    let o{b} = gdn_scan(q{b}, k{b}, v{b}, bg{b}, ag{b});")
            L.append(f"    let a{b} = add(mul(matmul(o{b}, wo{b}), lso{b}), {prev});")
        else:
            L.append(f"    // ---- block {b}: full RoPE attention (single head over width D={D}) ----")
            L.append(f"    let n{b} = rmsnorm({prev});")
            L.append(f"    let q{b} = rope(matmul(n{b}, wq{b}));")
            L.append(f"    let k{b} = rope(matmul(n{b}, wk{b}));")
            L.append(f"    let v{b} = matmul(n{b}, wv{b});")
            L.append(f"    let kt{b} = transpose(k{b});")
            L.append(f"    let sc{b} = scale(matmul(q{b}, kt{b}), 0.125);")
            L.append(f"    let p{b} = softmax(sc{b});")
            L.append(f"    let c{b} = matmul(p{b}, v{b});")
            L.append(f"    let a{b} = add(mul(matmul(c{b}, wo{b}), lso{b}), {prev});")
        L.append(f"    let m{b} = rmsnorm(a{b});")
        L.append(f"    let u{b} = swiglu(m{b}, wg{b}, wu{b});")
        L.append(f"    let f{b} = matmul(u{b}, w2{b});")
        L.append(f"    let {nxt} = add(a{b}, mul(f{b}, lsf{b}));")
        prev = nxt
    n = len(blocks)
    L.append(f"    let hz = rmsnorm(h{n});")
    L.append("    let logits = matmul(hz, whead);")
    return L


def _sig_lines(blocks):
    shapes = arm_shapes(blocks)
    sig = [f"    {p}: {sig_str(shapes[p])}" for p in arm_params(blocks)]
    return sig


def generate_source(arm_name, blocks, seed, steps, t_len=T, mode="train", lat_steps=200):
    """Generate a standalone Kerna program for one arm.

    mode="train": the mix_induction (T=16) 1200-step paired ablation run with
    held-out eval and 200-rep inference timing (identical protocol to v0.6).
    mode="lat":   T-generic random-token step latency run (warmup 5 + lat_steps
    measured forward+backward+AdamW steps) used for the T=64 / T=128 proof.
    """
    params = arm_params(blocks)
    shapes = arm_shapes(blocks)
    offs = init_offsets(blocks)
    body = body_lines(blocks)
    tl = t_len
    out = []
    out.append(f"// Auto-generated by harness/arch_v6.py -- arm={arm_name} seed={seed} steps={steps} T={tl} mode={mode}")
    if arm_name == "GDN_3to1":
        out.append("// Kerna-Arch GDN_3to1: 3 GDN blocks (fused gdn_scan) + 1 RoPE attention block, Engram, SwiGLU, LayerScale(0.1)")
    else:
        out.append("// Kerna-Arch ATTN4: 4 distinct full RoPE attention blocks (D=64 single head), Engram, SwiGLU, LayerScale(0.1)")
    out.append("// License: AGPL-3.0-only + additional 'No Anthropic' notice (see LICENSE / NOTICE.md).")
    out.append("")

    if mode == "train":
        out.append(f"fn make_batch(seed: i32, ids: Tensor<f32, [{tl}]>, xoh: Tensor<f32, [{tl}, 8]>, tgt: Tensor<f32, [{tl}, 8]>) {{")
        out.append("    // HARD TASK mix_induction: x[8..15] = x[0..7]; tgt[t]=x[t+1] (t<8), tgt[t]=x[t-7] (t>=8).")
        out.append("    let mut st: i32 = seed;")
        out.append("    st = st % 65536;")
        out.append("    if st <= 0 { st = 1; }")
        out.append(f"    let mut seq: [i32; {tl}] = [" + ", ".join(["0"] * tl) + "];")
        out.append("    for t in 0..8 {")
        out.append("        st = (st * 25173 + 13849) % 65536;")
        out.append("        let tok: i32 = (st / 256) % 8;")
        out.append("        seq[t] = tok;")
        out.append("        seq[t + 8] = tok;")
        out.append("    }")
        out.append(f"    for t in 0..{tl} {{")
        out.append("        tensor_set(ids, t, i2f(seq[t]));")
        out.append("        tensor_set(xoh, t * 8 + seq[t], 1.0);")
        out.append("    }")
        out.append("    for t in 0..8 {")
        out.append("        let tt: i32 = seq[t + 1];")
        out.append("        tensor_set(tgt, t * 8 + tt, 1.0);")
        out.append("    }")
        out.append(f"    for t in 8..{tl} {{")
        out.append("        let tt: i32 = seq[t - 7];")
        out.append("        tensor_set(tgt, t * 8 + tt, 1.0);")
        out.append("    }")
        out.append("}")
        out.append("")
        out.append(f"fn accuracy(logits: Tensor<f32, [{tl}, 8]>, tgt: Tensor<f32, [{tl}, 8]>) -> f32 {{")
        out.append("    let mut correct: i32 = 0;")
        out.append(f"    for t in 0..{tl} {{")
        out.append("        let mut best: f32 = -1000000000.0;")
        out.append("        let mut bestj: i32 = 0;")
        out.append("        for j in 0..8 {")
        out.append("            let v = tensor_at(logits, t * 8 + j);")
        out.append("            if v > best { best = v; bestj = j; }")
        out.append("        }")
        out.append("        if tensor_at(tgt, t * 8 + bestj) > 0.5 { correct = correct + 1; }")
        out.append("    }")
        out.append(f"    return i2f(correct) / {float(tl)};")
        out.append("}")
    else:
        out.append(f"fn make_batch(seed: i32, ids: Tensor<f32, [{tl}]>, xoh: Tensor<f32, [{tl}, 8]>, tgt: Tensor<f32, [{tl}, 8]>) {{")
        out.append("    // Latency fixture: random tokens (0..7), target t = token at t+1 (cyclic last -> token 0).")
        out.append("    let mut st: i32 = seed;")
        out.append("    st = st % 65536;")
        out.append("    if st <= 0 { st = 1; }")
        out.append(f"    let mut seq: [i32; {tl}] = [" + ", ".join(["0"] * tl) + "];")
        out.append(f"    for t in 0..{tl} {{")
        out.append("        st = (st * 25173 + 13849) % 65536;")
        out.append("        seq[t] = (st / 256) % 8;")
        out.append("    }")
        out.append(f"    for t in 0..{tl} {{")
        out.append("        tensor_set(ids, t, i2f(seq[t]));")
        out.append("        tensor_set(xoh, t * 8 + seq[t], 1.0);")
        out.append("        let tt: i32 = seq[(t + 1) % " + str(tl) + "];")
        out.append("        tensor_set(tgt, t * 8 + tt, 1.0);")
        out.append("    }")
        out.append("}")
    out.append("")
    out.append(f"@grad({', '.join(params)})")
    out.append(f"fn model_loss(ids: Tensor<f32, [{tl}]>,")
    out.append(f"    xoh: Tensor<f32, [{tl}, 8]>,")
    out.append(f"    tgt: Tensor<f32, [{tl}, 8]>,")
    out.append(",\n".join(_sig_lines(blocks)) + ") -> Tensor<f32, [1]> {")
    out.extend(body)
    out.append("    let loss = cross_entropy(logits, tgt);")
    out.append("    return loss;")
    out.append("}")
    out.append("")
    out.append(f"fn forward_logits(ids: Tensor<f32, [{tl}]>,")
    out.append(f"    xoh: Tensor<f32, [{tl}, 8]>,")
    out.append(",\n".join(_sig_lines(blocks)) + f") -> Tensor<f32, [{tl}, 8]> {{")
    out.extend(body)
    out.append("    return logits;")
    out.append("}")
    out.append("")

    # init declarations
    decl = []
    decl.append("    let lr: f32 = 0.006;")
    decl.append("    let beta1: f32 = 0.9;")
    decl.append("    let beta2: f32 = 0.999;")
    decl.append("    let eps: f32 = 0.00000001;")
    decl.append("    let wd: f32 = 0.01;")
    for p in params:
        sc = init_scale(p)
        line = f"    let {p}: {sig_str(shapes[p])} ="
        if sc == 0.0:
            decl.append(f"{line} zeros();")
        elif sc < 0.0:
            decl.append(f"{line} full({-sc:.9g});")
        else:
            s = seed * 17 + offs[p]
            decl.append(f"{line} rand({s}, {sc:.9g});")

    fwd_args = ", ".join(["ids", "xoh"] + params)
    grad_args = ", ".join(["ids", "xoh", "tgt"] + params)
    adamw_calls = "\n".join(
        f"                adamw({p}, g.d_{p}, lr, beta1, beta2, eps, wd, step);" for p in params)

    if mode == "train":
        train_seed_base = cl.TRAIN_BASE + (seed % 1000) * 50
        out.append("fn main() -> i32 {")
        out.extend(decl)
        kv16 = kv_bytes(blocks, 16); kv64 = kv_bytes(blocks, 64)
        kv128 = kv_bytes(blocks, 128); kv512 = kv_bytes(blocks, 512)
        out.append(f"""
    let mut init_ce: f32 = 0.0;
    let mut init_acc: f32 = 0.0;
    for e in 0..8 {{
        arena {{
            let ids: Tensor<f32, [16]> = zeros();
            let xoh: Tensor<f32, [16, 8]> = zeros();
            let tgt: Tensor<f32, [16, 8]> = zeros();
            make_batch(70001 + e, ids, xoh, tgt);
            let logits = forward_logits({fwd_args});
            let ce = cross_entropy(logits, tgt);
            init_ce = init_ce + tensor_at(ce, 0);
            init_acc = init_acc + accuracy(logits, tgt);
        }}
    }}

    let mut last_loss: f32 = 0.0;
    let mut loss_sum: f32 = 0.0;
    let mut watchdog_bad: i32 = 0;
    let mut max_w_seen: f32 = 0.0;
    let t0 = now_ms();
    for step in 1..{steps + 1} {{
        arena {{
            let ids: Tensor<f32, [16]> = zeros();
            let xoh: Tensor<f32, [16, 8]> = zeros();
            let tgt: Tensor<f32, [16, 8]> = zeros();
            make_batch({train_seed_base} + step, ids, xoh, tgt);
            let g = model_loss_grad({grad_args});
            last_loss = g.loss;
            loss_sum = loss_sum + g.loss;
            let wmax = max_abs(emb);
            if wmax > max_w_seen {{ max_w_seen = wmax; }}
            if !isfinite(g.loss) || !tensor_finite(g.d_emb) || wmax > 20.0 {{
                watchdog_bad = 1;
            }}
            if watchdog_bad == 0 {{
{adamw_calls}
            }}
        }}
        if watchdog_bad == 1 {{ break; }}
    }}
    let train_ms = now_ms() - t0;

    let mut eval_ce: f32 = 0.0;
    let mut eval_acc: f32 = 0.0;
    for e in 0..8 {{
        arena {{
            let ids: Tensor<f32, [16]> = zeros();
            let xoh: Tensor<f32, [16, 8]> = zeros();
            let tgt: Tensor<f32, [16, 8]> = zeros();
            make_batch(70001 + e, ids, xoh, tgt);
            let logits = forward_logits({fwd_args});
            let ce = cross_entropy(logits, tgt);
            eval_ce = eval_ce + tensor_at(ce, 0);
            eval_acc = eval_acc + accuracy(logits, tgt);
        }}
    }}

    let mut sink: f32 = 0.0;
    let mut f32_infer_ms: f64 = 0.0;
    arena {{
        let ids: Tensor<f32, [16]> = zeros();
        let xoh: Tensor<f32, [16, 8]> = zeros();
        let tgt: Tensor<f32, [16, 8]> = zeros();
        make_batch(70001, ids, xoh, tgt);
        let ti0 = now_ms();
        for r in 0..200 {{
            let lg = forward_logits({fwd_args});
            sink = sink + tensor_at(lg, 0);
        }}
        f32_infer_ms = now_ms() - ti0;
    }}

    println("INIT_CE=", init_ce / 8.0);
    println("INIT_ACC=", init_acc / 8.0);
    println("STEPS_DONE=", {steps} - watchdog_bad);
    println("TRAIN_LOSS_LAST=", last_loss);
    println("TRAIN_CE_MEAN=", loss_sum / {float(steps)});
    println("EVAL_CE=", eval_ce / 8.0);
    println("EVAL_BPB=", (eval_ce / 8.0) / 0.6931471805599453);
    println("EVAL_ACC=", eval_acc / 8.0);
    println("TRAIN_MS=", train_ms);
    println("MS_PER_STEP=", train_ms / {float(steps)});
    println("F32_INFER_US=", (f32_infer_ms * 1000.0) / 200.0);
    println("MAX_WEIGHT_ABS=", max_w_seen);
    println("WATCHDOG_BAD=", watchdog_bad);
    println("ARENA_PEAK_BYTES=", arena_peak());
    println("KV_GDN_3LAYER_BYTES=", {float(kv16['gdn_state_bytes'])});
    println("KV_HYBRID_T16_BYTES=", {float(kv16['total_bytes'])});
    println("KV_FULL4_T16_BYTES=", {float(kv16['full4_attn_bytes'])});
    println("KV_SAVED_T16_PCT=", {float(kv16['saved_vs_full4_pct'])});
    println("KV_HYBRID_T64_BYTES=", {float(kv64['total_bytes'])});
    println("KV_FULL4_T64_BYTES=", {float(kv64['full4_attn_bytes'])});
    println("KV_SAVED_T64_PCT=", {float(kv64['saved_vs_full4_pct'])});
    println("KV_HYBRID_T128_BYTES=", {float(kv128['total_bytes'])});
    println("KV_FULL4_T128_BYTES=", {float(kv128['full4_attn_bytes'])});
    println("KV_SAVED_T128_PCT=", {float(kv128['saved_vs_full4_pct'])});
    println("KV_HYBRID_T512_BYTES=", {float(kv512['total_bytes'])});
    println("KV_FULL4_T512_BYTES=", {float(kv512['full4_attn_bytes'])});
    println("KV_SAVED_T512_PCT=", {float(kv512['saved_vs_full4_pct'])});
    println("SINK=", sink);
    return 0;
}}
""")
    else:
        train_seed_base = cl.TRAIN_BASE + (seed % 1000) * 50
        out.append("fn main() -> i32 {")
        out.extend(decl)
        out.append(f"""
    let mut watchdog_bad: i32 = 0;
    // 5 warmup steps (not timed)
    for step in 1..6 {{
        arena {{
            let ids: Tensor<f32, [{tl}]> = zeros();
            let xoh: Tensor<f32, [{tl}, 8]> = zeros();
            let tgt: Tensor<f32, [{tl}, 8]> = zeros();
            make_batch({train_seed_base} + step, ids, xoh, tgt);
            let g = model_loss_grad({grad_args});
            if !isfinite(g.loss) || !tensor_finite(g.d_emb) || max_abs(emb) > 20.0 {{
                watchdog_bad = 1;
            }}
            if watchdog_bad == 0 {{
                {adamw_calls.replace(chr(10), chr(10) + '    ')}
            }}
        }}
        if watchdog_bad == 1 {{ break; }}
    }}
    let mut done: i32 = 0;
    let t0 = now_ms();
    for step in 6..{lat_steps + 6} {{
        arena {{
            let ids: Tensor<f32, [{tl}]> = zeros();
            let xoh: Tensor<f32, [{tl}, 8]> = zeros();
            let tgt: Tensor<f32, [{tl}, 8]> = zeros();
            make_batch({train_seed_base} + step, ids, xoh, tgt);
            let g = model_loss_grad({grad_args});
            if !isfinite(g.loss) || !tensor_finite(g.d_emb) || max_abs(emb) > 20.0 {{
                watchdog_bad = 1;
            }}
            if watchdog_bad == 0 {{
{adamw_calls}
                done = done + 1;
            }}
        }}
        if watchdog_bad == 1 {{ break; }}
    }}
    let train_ms = now_ms() - t0;

    let mut sink: f32 = 0.0;
    let mut f32_infer_ms: f64 = 0.0;
    arena {{
        let ids: Tensor<f32, [{tl}]> = zeros();
        let xoh: Tensor<f32, [{tl}, 8]> = zeros();
        let tgt: Tensor<f32, [{tl}, 8]> = zeros();
        make_batch(70001, ids, xoh, tgt);
        let ti0 = now_ms();
        for r in 0..200 {{
            let lg = forward_logits({fwd_args});
            sink = sink + tensor_at(lg, 0);
        }}
        f32_infer_ms = now_ms() - ti0;
    }}

    println("LAT_T=", {tl});
    println("LAT_STEPS_DONE=", done);
    println("LAT_TRAIN_MS=", train_ms);
    println("LAT_F32_INFER_US=", (f32_infer_ms * 1000.0) / 200.0);
    println("WATCHDOG_BAD=", watchdog_bad);
    println("ARENA_PEAK_BYTES=", arena_peak());
    println("SINK=", sink);
    return 0;
}}
""")
    return "\n".join(out)


def _write_run(rdir, src, seed, steps, blocks, arm_name, task_meta, cc, threads, extra_meta):
    rdir.mkdir(parents=True, exist_ok=True)
    src_path = rdir / "model.krn"
    src_path.write_text(src, encoding="utf-8")
    bin_path = rdir / "model.bin"
    env = dict(os.environ)
    env["KERNA_THREADS"] = str(threads)
    cmd = [KERNAC, "build", str(src_path), "-o", str(bin_path)]
    if cc:
        cmd += ["--cc", cc]
    b_rc, b_out, b_err, b_wall, _ = cl.wait4_run(cmd, env=env, timeout=300)
    run_id = rdir.name
    if b_rc != 0:
        (rdir / "build_error.txt").write_text(b_out + "\n" + b_err, encoding="utf-8")
        return {"ok": False, "error": "build failed", "detail": (b_err or b_out)[-2000:], "run_id": run_id}
    rc, out, err, wall_s, rss_mb = cl.wait4_run([str(bin_path)], env=env, timeout=600)
    (rdir / "stdout.txt").write_text(out, encoding="utf-8")
    (rdir / "stderr.txt").write_text(err, encoding="utf-8")
    kv = cl.parse_kv(out)
    cc_name = Path(cc).name if cc else os.environ.get("KERNAC_CC", "auto")
    meta = {
        "run_id": run_id, "arm": arm_name, "blocks": blocks, "seed": seed, "steps": steps,
        "kernac_build_cmd": ["build", "model.krn", "-o", "model.bin"] + (["--cc", cc_name] if cc else []),
        "threads": threads,
        "source_sha256": hashlib.sha256(src.encode()).hexdigest(),
        "task": task_meta,
        "hardware": {"cpu": platform.processor() or "x86_64", "logical_cpus": os.cpu_count(),
                     "platform": platform.platform()},
        "cc": cc_name, "built_at": datetime.now(timezone.utc).isoformat(),
        "build_wall_s": b_wall, "run_wall_s": wall_s, "peak_rss_mb": rss_mb, "returncode": rc,
        "params_active": param_count_active(blocks),
        "params_inactive_table": ETAB_ROWS * ETAB_DIM,
        **extra_meta,
    }
    (rdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (rdir / "metrics.json").write_text(json.dumps({"kv": kv}, indent=2), encoding="utf-8")
    ok = rc == 0 and kv.get("WATCHDOG_BAD", 1) == 0 and len(kv) > 0
    return {"ok": ok, "run_id": run_id, "dir": str(rdir), "kv": kv, "meta": meta,
            "wall_s": wall_s, "rss_mb": rss_mb, "src_path": str(src_path), "bin_path": str(bin_path)}


def run_one_arm(arm_name, blocks, seed, steps, runs_dir, cc, threads):
    run_id = f"{arm_name}_s{seed}"
    src = generate_source(arm_name, blocks, seed, steps, t_len=T, mode="train")
    tlen_meta = {"name": TASK, "T": T, "V": V, "eval_seeds": cl.EVAL_SEEDS}
    extra = {
        "train_macs_per_step": forward_macs(blocks, T) * 3,
        "infer_macs_per_seq": forward_macs(blocks, T),
        "kv_bytes": {f"T{tl}": kv_bytes(blocks, tl) for tl in (16, 64, 128, 512)},
    }
    r = _write_run(runs_dir / run_id, src, seed, steps, blocks, arm_name, tlen_meta, cc, threads, extra)
    if r.get("ok"):
        kv = r["kv"]
        r["ok"] = ("EVAL_CE" in kv and math.isfinite(kv.get("EVAL_CE", float("nan")))
                   and kv.get("WATCHDOG_BAD", 1) == 0)
    return r


def run_one_latency(arm_name, blocks, seed, t_len, lat_steps, runs_dir, cc, threads):
    run_id = f"LAT{t_len}_{arm_name}_s{seed}"
    src = generate_source(arm_name, blocks, seed, lat_steps, t_len=t_len, mode="lat", lat_steps=lat_steps)
    tlen_meta = {"name": f"random_tokens_latency_T{t_len}", "T": t_len, "V": V}
    extra = {
        "train_macs_per_step": forward_macs(blocks, t_len) * 3,
        "infer_macs_per_seq": forward_macs(blocks, t_len),
        "kv_bytes": {f"T{t_len}": kv_bytes(blocks, t_len)},
        "lat_steps_requested": lat_steps,
    }
    r = _write_run(runs_dir / run_id, src, seed, lat_steps, blocks, arm_name, tlen_meta, cc, threads, extra)
    if r.get("ok"):
        kv = r["kv"]
        done = kv.get("LAT_STEPS_DONE", 0)
        r["ok"] = (done and done > 0 and "LAT_TRAIN_MS" in kv and kv.get("WATCHDOG_BAD", 1) == 0)
        if r["ok"]:
            r["ms_per_step"] = kv["LAT_TRAIN_MS"] / done
            r["infer_us"] = kv.get("LAT_F32_INFER_US")
    return r


def mean(xs):
    return statistics.fmean(xs) if xs else float("nan")


def std(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def paired_delta(a_vals, b_vals):
    ds = [x - y for x, y in zip(a_vals, b_vals)]
    m = mean(ds)
    s = std(ds)
    sigma = (m / s) if s > 0 else (0.0 if m == 0 else math.copysign(float("inf"), m))
    return {"mean": m, "std": s, "sigma": sigma, "per_seed": ds, "n": len(ds)}


def summarize_arm(rows, blocks):
    ok = [r for r in rows if r.get("ok")]
    kvs = [r["kv"] for r in ok]
    def col(key):
        return [kv.get(key) for kv in kvs]
    return {
        "n_seeds": len(ok),
        "seeds": [r["meta"]["seed"] for r in ok],
        "all_valid": len(ok) == len(rows) and len(ok) > 0,
        "per_seed_eval_ce": col("EVAL_CE"),
        "per_seed_eval_acc": col("EVAL_ACC"),
        "per_seed_ms_per_step": col("MS_PER_STEP"),
        "eval_ce_mean": mean(col("EVAL_CE")),
        "eval_ce_std": std(col("EVAL_CE")),
        "eval_acc_mean": mean(col("EVAL_ACC")),
        "eval_acc_std": std(col("EVAL_ACC")),
        "init_ce_mean": mean(col("INIT_CE")),
        "train_ce_mean": mean(col("TRAIN_CE_MEAN")),
        "ms_per_step_mean": mean(col("MS_PER_STEP")),
        "infer_us_mean": mean(col("F32_INFER_US")),
        "arena_peak_bytes_mean": mean(col("ARENA_PEAK_BYTES")),
        "max_weight_abs_mean": mean(col("MAX_WEIGHT_ABS")),
        "params_active": param_count_active(blocks),
        "params_inactive_table": ETAB_ROWS * ETAB_DIM,
        "table_bytes": ETAB_ROWS * ETAB_DIM * 4,
        "train_macs_per_step": forward_macs(blocks, T) * 3,
        "infer_macs_per_seq": forward_macs(blocks, T),
        "run_wall_s_mean": mean([r["wall_s"] for r in ok]),
        "kv_bytes": {f"T{tl}": kv_bytes(blocks, tl) for tl in (16, 64, 128, 512)},
        "run_paths": [_rel(r["dir"]) for r in rows if r.get("dir")],
    }


def _rel(p):
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def main():
    ap = argparse.ArgumentParser(description="Kerna v0.7.0 compute-matched 5-seed paired ablation: GDN_3to1 vs ATTN4")
    ap.add_argument("--seeds", default="101,202,303,404,505")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--lat-steps", type=int, default=200)
    ap.add_argument("--lat-seed", type=int, default=101)
    ap.add_argument("--lat-tlens", default="64,128")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--runs-dir", default=str(HARNESS / "runs"))
    ap.add_argument("--out", default=str(HARNESS / "arch_v6_results.json"))
    ap.add_argument("--ledger", default=str(HARNESS / "ledger.jsonl"))
    ap.add_argument("--ledger-md", default=str(HARNESS / "ledger.md"))
    ap.add_argument("--no-ledger-append", action="store_true")
    args = ap.parse_args()

    cc = cl.find_compiler(args.cc)
    if cc is None:
        print("ERROR: no C compiler found", file=sys.stderr)
        return 2
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    lat_tlens = [int(x) for x in args.lat_tlens.split(",") if x.strip()]
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    sha, dirty = cl.git_info()

    print(f"== Kerna v0.7.0 compute-matched paired ablation: GDN_3to1 vs ATTN4 | task={TASK} steps={args.steps} seeds={seeds} ==")
    rows = {"GDN_3to1": [], "ATTN4": []}
    for arm in ("GDN_3to1", "ATTN4"):
        blocks = ARM_BLOCKS[arm]
        for seed in seeds:
            t0 = time.perf_counter()
            r = run_one_arm(arm, blocks, seed, args.steps, runs_dir, cc, args.threads)
            rows[arm].append(r)
            kv = r.get("kv", {}) if r.get("ok") else {}
            print(f"  {arm:10s} seed={seed} ok={r.get('ok')} CE={kv.get('EVAL_CE', float('nan')):.4f} "
                  f"acc={kv.get('EVAL_ACC', float('nan')):.3f} ms/step={kv.get('MS_PER_STEP', float('nan')):.3f} "
                  f"({time.perf_counter() - t0:.1f}s)")
    sum_gdn = summarize_arm(rows["GDN_3to1"], ARM_BLOCKS["GDN_3to1"])
    sum_attn = summarize_arm(rows["ATTN4"], ARM_BLOCKS["ATTN4"])
    sum_gdn["config"] = {"arch": "kerna_arch_gdn_3to1", "blocks": ARM_BLOCKS["GDN_3to1"], "D": D, "H": H,
                         "dh": DH, "swiglu_hidden": FF, "layerscale": 0.1, "engram_rows": ETAB_ROWS,
                         "lr": 0.006, "q8": False, "task": TASK}
    sum_attn["config"] = {"arch": "kerna_arch_attn4", "blocks": ARM_BLOCKS["ATTN4"], "D": D, "H": 1,
                          "dh": D, "swiglu_hidden": FF, "layerscale": 0.1, "engram_rows": ETAB_ROWS,
                          "lr": 0.006, "q8": False, "task": TASK}

    # ---- latency runs (T=64, T=128) ----
    latency = {}
    for tl in lat_tlens:
        latency[f"T{tl}"] = {}
        for arm in ("GDN_3to1", "ATTN4"):
            r = run_one_latency(arm, ARM_BLOCKS[arm], args.lat_seed, tl, args.lat_steps, runs_dir, cc, args.threads)
            kv = r.get("kv", {}) if r.get("ok") else {}
            latency[f"T{tl}"][arm] = {
                "ok": r.get("ok"),
                "ms_per_step": r.get("ms_per_step"),
                "infer_us": r.get("infer_us"),
                "steps_done": kv.get("LAT_STEPS_DONE"),
                "train_macs_per_step": forward_macs(ARM_BLOCKS[arm], tl) * 3,
                "kv_bytes": kv_bytes(ARM_BLOCKS[arm], tl),
                "run_path": _rel(r["dir"]) if r.get("dir") else None,
            }
            print(f"  LAT T={tl} {arm:10s} ok={r.get('ok')} ms/step={r.get('ms_per_step', float('nan')):.3f} "
                  f"infer_us={r.get('infer_us', float('nan')):.1f}")
        g = latency[f"T{tl}"]["GDN_3to1"]["ms_per_step"]
        a = latency[f"T{tl}"]["ATTN4"]["ms_per_step"]
        if g and a:
            latency[f"T{tl}"]["ms_per_step_ratio_GDN_over_ATTN4"] = g / a
        gi = latency[f"T{tl}"]["GDN_3to1"]["infer_us"]
        ai = latency[f"T{tl}"]["ATTN4"]["infer_us"]
        if gi and ai:
            latency[f"T{tl}"]["infer_us_ratio_GDN_over_ATTN4"] = gi / ai
    # T=16 step timing comes from the 5-seed training runs themselves
    latency["T16"] = {
        "GDN_3to1": {"ms_per_step": sum_gdn["ms_per_step_mean"], "infer_us": sum_gdn["infer_us_mean"],
                     "kv_bytes": kv_bytes(ARM_BLOCKS["GDN_3to1"], 16),
                     "train_macs_per_step": forward_macs(ARM_BLOCKS["GDN_3to1"], 16) * 3,
                     "source": "5-seed training runs (MS_PER_STEP mean)"},
        "ATTN4": {"ms_per_step": sum_attn["ms_per_step_mean"], "infer_us": sum_attn["infer_us_mean"],
                  "kv_bytes": kv_bytes(ARM_BLOCKS["ATTN4"], 16),
                  "train_macs_per_step": forward_macs(ARM_BLOCKS["ATTN4"], 16) * 3,
                  "source": "5-seed training runs (MS_PER_STEP mean)"},
        "ms_per_step_ratio_GDN_over_ATTN4": sum_gdn["ms_per_step_mean"] / sum_attn["ms_per_step_mean"],
        "infer_us_ratio_GDN_over_ATTN4": sum_gdn["infer_us_mean"] / sum_attn["infer_us_mean"],
    }

    pce = paired_delta(sum_gdn["per_seed_eval_ce"], sum_attn["per_seed_eval_ce"])
    pce["arm_ce_mean"] = sum_gdn["eval_ce_mean"]
    pce["base_ce_mean"] = sum_attn["eval_ce_mean"]
    pce["arm_acc_mean"] = sum_gdn["eval_acc_mean"]
    pce["base_acc_mean"] = sum_attn["eval_acc_mean"]
    pce["acc_delta_pp"] = (sum_gdn["eval_acc_mean"] - sum_attn["eval_acc_mean"]) * 100.0
    pms = paired_delta(sum_gdn["per_seed_ms_per_step"], sum_attn["per_seed_ms_per_step"])
    pms["arm_ms_mean"] = sum_gdn["ms_per_step_mean"]
    pms["base_ms_mean"] = sum_attn["ms_per_step_mean"]
    pms["ratio_arm_over_base"] = sum_gdn["ms_per_step_mean"] / sum_attn["ms_per_step_mean"]

    # pre-registered gate (same as arch_v4 / arch_v5)
    ce_win = (pce["mean"] <= -0.02 and pce["sigma"] <= -2.0)
    acc_win = pce["acc_delta_pp"] >= 2.0
    ce_lose = (pce["mean"] >= 0.02 and pce["sigma"] >= 2.0)
    acc_lose = pce["acc_delta_pp"] <= -2.0
    param_ratio = sum_gdn["params_active"] / sum_attn["params_active"]
    mac_ratio = sum_gdn["train_macs_per_step"] / sum_attn["train_macs_per_step"]

    kv16g = kv_bytes(ARM_BLOCKS["GDN_3to1"], 16); kv64g = kv_bytes(ARM_BLOCKS["GDN_3to1"], 64)
    kv128g = kv_bytes(ARM_BLOCKS["GDN_3to1"], 128); kv512g = kv_bytes(ARM_BLOCKS["GDN_3to1"], 512)

    if (ce_win or acc_win) and not (ce_lose or acc_lose):
        verdict = "ADOPT"
        next_action = ("Adopt 3 GDN + 1 RoPE attention as the v0.7.0 default core at this compute budget "
                       "(iso-param 0.99x / iso-MAC 0.97x); keep 4 full-attn layers as a short-context fallback")
    elif ce_lose or acc_lose:
        verdict = "REJECT"
        next_action = ("Keep 4 distinct full-attn layers (D=64) as the S0-tiny champion; the 3:1 GDN hybrid "
                       "does not pay off on CE/acc at matched params/MACs; GDN remains a long-context KV option only")
    else:
        verdict = "TIE"
        next_action = ("No significant CE/acc separation at matched params/MACs (0.99x params, 0.97x MACs): "
                       "choose by context length - GDN_3to1 saves 37.5%/65.6%/70.3%/73.8% of KV/state bytes at "
                       "T=16/64/128/512 and its step-latency ratio improves with T; re-test at S scale (D>=256)")

    reason = (
        f"Compute-matched 5-seed paired ablation (seeds {seeds}, {args.steps} AdamW steps, mix_induction T=16 V=8, "
        f"both arms rerun under Kerna v0.7.0 runtime in one window). "
        f"GDN_3to1 = 3 GDN + 1 RoPE attn (D=64, 4 distinct layers, Engram+SwiGLU128+LayerScale0.1): "
        f"{sum_gdn['params_active']:,} dense params, {sum_gdn['train_macs_per_step']:,} train MACs/step. "
        f"ATTN4 = 4 distinct full RoPE attn layers (D=64, same prelude/MLP/LayerScale): "
        f"{sum_attn['params_active']:,} dense params, {sum_attn['train_macs_per_step']:,} train MACs/step. "
        f"Match: params ratio {param_ratio:.3f}x, train-MAC ratio {mac_ratio:.3f}x. "
        f"CE {pce['base_ce_mean']:.4f} (ATTN4) -> {pce['arm_ce_mean']:.4f} (GDN_3to1): delta {pce['mean']:+.4f} nats "
        f"({pce['sigma']:+.2f} paired sigma); acc {pce['base_acc_mean']*100:.1f}% -> {pce['arm_acc_mean']*100:.1f}% "
        f"({pce['acc_delta_pp']:+.1f}pp); ms/step T=16 {pms['base_ms_mean']:.3f} vs {pms['arm_ms_mean']:.3f} "
        f"({pms['ratio_arm_over_base']:.2f}x). "
        f"Latency T=64: GDN_3to1 {latency.get('T64', {}).get('GDN_3to1', {}).get('ms_per_step', float('nan')):.3f} vs "
        f"ATTN4 {latency.get('T64', {}).get('ATTN4', {}).get('ms_per_step', float('nan')):.3f} ms/step "
        f"(ratio {latency.get('T64', {}).get('ms_per_step_ratio_GDN_over_ATTN4', float('nan')):.2f}x); "
        f"T=128: GDN_3to1 {latency.get('T128', {}).get('GDN_3to1', {}).get('ms_per_step', float('nan')):.3f} vs "
        f"ATTN4 {latency.get('T128', {}).get('ATTN4', {}).get('ms_per_step', float('nan')):.3f} ms/step "
        f"(ratio {latency.get('T128', {}).get('ms_per_step_ratio_GDN_over_ATTN4', float('nan')):.2f}x). "
        f"Analytic KV/state (f32): GDN_3to1 {kv16g['total_bytes']:,}/{kv64g['total_bytes']:,}/"
        f"{kv128g['total_bytes']:,}/{kv512g['total_bytes']:,} B at T=16/64/128/512 vs ATTN4 "
        f"{kv16g['full4_attn_bytes']:,}/{kv64g['full4_attn_bytes']:,}/{kv128g['full4_attn_bytes']:,}/"
        f"{kv512g['full4_attn_bytes']:,} B -> saves {kv16g['saved_vs_full4_pct']:.1f}%/{kv64g['saved_vs_full4_pct']:.1f}%/"
        f"{kv128g['saved_vs_full4_pct']:.1f}%/{kv512g['saved_vs_full4_pct']:.1f}%. "
        f"Gate: CE gain <= -0.02 nats & <= -2 sigma or acc gain >= +2pp -> "
        f"{'PASS' if (ce_win or acc_win) else 'FAIL'}; verdict {verdict}."
    )

    out = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task": TASK,
        "task_description": ("x[0..7]=random tokens, x[8..15]=x[0..7]; targets: t<8 -> x[t+1] "
                             "(lookahead copy), t>=8 -> x[t-7] (induction successor after the "
                             "previous occurrence of the current token)"),
        "steps": args.steps, "seeds": seeds, "threads": args.threads, "cc": Path(cc).name,
        "hardware": {"cpu": platform.processor() or "x86_64", "logical_cpus": os.cpu_count(),
                     "platform": platform.platform()},
        "git_commit": sha, "git_dirty": dirty,
        "arms": {"GDN_3to1": sum_gdn, "ATTN4": sum_attn},
        "compute_match": {"params_ratio_GDN_over_ATTN4": param_ratio,
                          "train_macs_ratio_GDN_over_ATTN4": mac_ratio},
        "paired": {"GDN_3to1_minus_ATTN4_ce": pce,
                   "GDN_3to1_minus_ATTN4_ms_per_step": pms},
        "latency": latency,
        "verdict": verdict, "reason": reason,
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")
    print("== summary ==")
    for aid, r in out["arms"].items():
        print(f"  {aid:10s} CE={r['eval_ce_mean']:.4f}+/-{r['eval_ce_std']:.4f} "
              f"acc={r['eval_acc_mean']*100:.1f}% ms/step={r['ms_per_step_mean']:.3f} "
              f"params={r['params_active']} train_MACs={r['train_macs_per_step']}")
    print(f"  compute match: params {param_ratio:.3f}x, MACs {mac_ratio:.3f}x")
    print(f"  paired CE delta (GDN-ATTN4): {pce['mean']:+.4f} nats ({pce['sigma']:+.2f} sigma), acc {pce['acc_delta_pp']:+.1f}pp")
    print(f"  verdict: {verdict}")

    if not args.no_ledger_append:
        our_scale = {
            "name": "S0-tiny-hard (CPU, f32 + AVX-512/AVX2)", "T": T, "V": V, "D": D,
            "steps": args.steps, "seeds": seeds, "eval_examples": cl.NEVAL, "task": TASK,
            "hardware": f"{platform.processor() or 'x86_64'} / {os.cpu_count()} vCPU, C11 via kernac "
                        f"({Path(cc).name}), KERNA_THREADS={args.threads}",
        }
        our_result = {
            "metric": "heldout_cross_entropy_nats (lower is better)",
            **{k: sum_gdn[k] for k in ("eval_ce_mean", "eval_ce_std", "eval_acc_mean", "eval_acc_std",
                                       "init_ce_mean", "train_ce_mean", "n_seeds", "per_seed_eval_ce",
                                       "per_seed_eval_acc", "per_seed_ms_per_step", "params_active",
                                       "params_inactive_table", "table_bytes", "train_macs_per_step",
                                       "infer_macs_per_seq", "ms_per_step_mean", "infer_us_mean",
                                       "run_wall_s_mean", "arena_peak_bytes_mean", "max_weight_abs_mean",
                                       "all_valid", "kv_bytes")},
            "attn4_control": {k: sum_attn[k] for k in (
                "eval_ce_mean", "eval_ce_std", "eval_acc_mean", "eval_acc_std", "per_seed_eval_ce",
                "per_seed_eval_acc", "per_seed_ms_per_step", "ms_per_step_mean", "infer_us_mean",
                "params_active", "params_inactive_table", "table_bytes", "train_macs_per_step",
                "infer_macs_per_seq", "kv_bytes")},
        }
        rec = cl.make_record(
            "GDN3_to1_matched_vs_ATTN4", "GDN_3to1", "compute_matched_gdn_vs_full_attn",
            "3 GDN + 1 RoPE attention (D=64, 4 distinct layers) vs 4 distinct full RoPE attention layers "
            "(D=64) at matched params/MACs on mix_induction (T=16) + T=64/T=128 latency & KV bytes",
            "Kerna v0.7.0 arch_v6.py (compute-matched 5-seed paired ablation, mix_induction task)",
            "n/a", "n/a", our_scale,
            f"paired on identical seeds {seeds}; both arms rerun under v0.7.0 runtime in the same window",
            {"arch": "GDN_3to1_vs_ATTN4", "gdn": sum_gdn["config"], "attn4": sum_attn["config"],
             "task": TASK, "title": "compute-matched GDN_3to1 vs ATTN4 (D=64, 4 distinct layers)"},
            our_result, verdict, reason, sum_gdn["run_paths"], next_action,
            float(sum_gdn["train_macs_per_step"] * 2 * args.steps * len(seeds)), 0.0, sha, dirty,
            extra={"paired_vs_ATTN4": pce, "paired_ms_per_step": pms, "task": TASK,
                   "attn4_run_paths": sum_attn["run_paths"],
                   "compute_match": out["compute_match"], "latency": latency,
                   "kv_bytes_comparison": {"GDN_3to1": sum_gdn["kv_bytes"], "ATTN4": sum_attn["kv_bytes"]}})
        with Path(args.ledger).open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if Path(args.ledger).exists():
            cl.write_ledger_md(args.ledger, args.ledger_md)
            print(f"appended ledger record GDN3_to1_matched_vs_ATTN4; rewrote {args.ledger_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
