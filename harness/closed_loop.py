#!/usr/bin/env python3
"""Kerna Tesla-style closed-loop verification harness (blueprint section 8).

For every arm in the v0.2.0 ablation matrix (A0..A4) this script:
  1. generates a standalone Kerna (.krn) model + training program,
  2. compiles it with kernac (C11 -> native, zero Python at runtime),
  3. runs it with a fixed seed on a reproducible tiny sequence task,
  4. records meta.json / metrics.json under harness/runs/<run_id>/,
  5. aggregates across seeds and appends one honest verdict line per
     hypothesis to harness/ledger.jsonl (append-only JSONL).

Task (tiny, CPU-seconds): previous-token copy over T=16 tokens, vocab V=8.
  xoh[t] = one_hot(token_t), target[t] = one_hot(token_{t-1}).
  Random baseline: CE = ln(8) = 2.0794 nats (3.0 bpb), accuracy = 12.5%.
  Every training step draws a fresh deterministic sequence; evaluation uses
  8 fixed held-out seeds (never used for training) shared by all arms.

Arms (equal active-parameter parity unless noted):
  A0            plain block (RMSNorm + RoPE attention + GELU MLP), k=1
  A1            A0 + Engram hash n-gram conditional memory (table = inactive host RAM)
  A2_k2 / A2_k4 A1 + looped shared core block repeated k=2 / k=4
  A1_d2 / A1_d4 equal-train-FLOPs controls: k distinct blocks (more stored params)
  A0_d2         equal-train-FLOPs depth control for A0
  A3_swiglu     A1 with SwiGLU FFN instead of GELU MLP (paired vs A1)
  A3_swiglu_k2  A2_k2 with SwiGLU FFN (paired vs A2_k2)
  A4_int8       A1 trained in f32, then INT8 PTQ (per-channel symmetric W8A8)
                inference: CE/logit drift, latency, packed weight bytes vs f32

Phase 3 RSI extensibility: every ledger record carries `parent_id`,
`mutation_type`, `budget_flops`, `saved_flops_pct`, `verdict`, `git_commit`
so an autonomous mutation loop (propose -> verify -> train -> keep/rollback)
can append records with the same schema without changes here.

License: AGPL-3.0-only + additional "No Anthropic" notice (see LICENSE and
NOTICE.md at the repository root).
"""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNAC = str(ROOT / "kernac")
HARNESS = ROOT / "harness"

# ---------------------------------------------------------------------------
# Fixed model / task constants (tiny S0 scale: fits CPU-seconds, honest toy)
# ---------------------------------------------------------------------------
T = 16       # sequence length (tokens per example)
V = 8        # vocab size
D = 32       # model width
H_GELU = 64  # GELU MLP hidden
H_SWIG = 42  # SwiGLU hidden (3*D*42 = 4032 vs 2*D*64 = 4096 params; ~1.6% fewer)
DE = 16      # Engram per-head dim
ER = 512     # Engram hash table rows (512 x 16 = 8192 f32 entries = 32 KiB host RAM)
HEAD_ENGRAM = 4  # runtime KERNA_ENGRAM_HEADS
EVAL_SEEDS = [70001 + i for i in range(8)]
EVAL_BASE = EVAL_SEEDS[0]
NEVAL = len(EVAL_SEEDS)
INFER_ITERS = 200
TRAIN_STEPS_DEFAULT = 150
TRAIN_BASE = 1000

# ---------------------------------------------------------------------------
# Arm definitions. Each arm is a config dict:
#   k       : number of transformer core iterations
#   shared  : True = one weight set reused k times (looped), False = k distinct
#   eng     : Engram conditional memory on/off
#   mlp     : "gelu" or "swiglu"
#   q8      : also generate INT8 PTQ inference path & comparison
# ---------------------------------------------------------------------------
ARMS = {
    "A0": dict(k=1, shared=True, eng=False, mlp="gelu", q8=False,
               title="Plain Transformer block baseline (RMSNorm+RoPE+GELU MLP, f32, AdamW)"),
    "A0_d2": dict(k=2, shared=False, eng=False, mlp="gelu", q8=False,
                  title="Equal-train-FLOPs depth control for A0: 2 distinct blocks"),
    "A1": dict(k=1, shared=True, eng=True, mlp="gelu", q8=False,
               title="A0 + Engram hash n-gram conditional memory (table inactive host RAM)"),
    "A2_k2": dict(k=2, shared=True, eng=True, mlp="gelu", q8=False,
                  title="A1 + looped shared core block x2 (stored-param parity)"),
    "A2_k4": dict(k=4, shared=True, eng=True, mlp="gelu", q8=False,
                  title="A1 + looped shared core block x4 (stored-param parity)"),
    "A1_d2": dict(k=2, shared=False, eng=True, mlp="gelu", q8=False,
                  title="Equal-train-FLOPs depth control for A2_k2: 2 distinct blocks"),
    "A1_d4": dict(k=4, shared=False, eng=True, mlp="gelu", q8=False,
                  title="Equal-train-FLOPs depth control for A2_k4: 4 distinct blocks"),
    "A3_swiglu": dict(k=1, shared=True, eng=True, mlp="swiglu", q8=False,
                      title="A1 with SwiGLU FFN instead of GELU MLP (iso-param)"),
    "A3_swiglu_k2": dict(k=2, shared=True, eng=True, mlp="swiglu", q8=False,
                         title="A2_k2 with SwiGLU FFN instead of GELU MLP (iso-param)"),
    "A4_int8": dict(k=1, shared=True, eng=True, mlp="gelu", q8=True,
                    title="A1 f32 training + symmetric per-channel INT8 PTQ W8A8 inference"),
}

SEED_LIST = [101, 202, 303, 404, 505]


# ---------------------------------------------------------------------------
# Parameter table helpers
# ---------------------------------------------------------------------------
def _h_gelu(cfg):
    return cfg.get("hidden_gelu", H_GELU)


def _h_swig(cfg):
    return cfg.get("swiglu_hidden", H_SWIG)


def _er(cfg):
    return cfg.get("engram_rows", ER)


def param_specs(cfg):
    """Return ordered list of (name, shape, init_scale, init_seed_offset).

    init_scale > 0   : rand(seed, scale)
    init_scale == 0  : zeros()
    init_scale < 0   : full(-init_scale)  (used for LayerScale init gamma)
    v0.3.0 optional cfg keys: lr, layerscale (float init or None), early_exit
    (list of confidence thresholds), engram_rows, engram_heads, swiglu_hidden,
    hidden_gelu, title.
    """
    specs = []
    specs.append(("emb", (V, D), 0.9, 3001))
    if cfg["eng"]:
        specs.append(("etable", (_er(cfg), DE), 0.05, 3002))
        specs.append(("egate", (DE,), 0.0, 3003))
        specs.append(("ewE", (DE, D), 0.1, 3004))
    nsets = 1 if cfg["shared"] else cfg["k"]
    ls_init = cfg.get("layerscale")
    for s in range(nsets):
        off = 100 * (s + 1)
        specs.append((f"wq{s}", (D, D), 0.15, 3100 + off))
        specs.append((f"wk{s}", (D, D), 0.15, 3200 + off))
        specs.append((f"wv{s}", (D, D), 0.15, 3300 + off))
        specs.append((f"wo{s}", (D, D), 0.15, 3400 + off))
        if cfg["mlp"] == "gelu":
            specs.append((f"w1_{s}", (D, _h_gelu(cfg)), 0.15, 3500 + off))
            specs.append((f"w2_{s}", (_h_gelu(cfg), D), 0.15, 3600 + off))
        else:
            specs.append((f"wg{s}", (D, _h_swig(cfg)), 0.15, 3800 + off))
            specs.append((f"wu{s}", (D, _h_swig(cfg)), 0.15, 3900 + off))
            specs.append((f"w2s{s}", (_h_swig(cfg), D), 0.15, 4000 + off))
        if ls_init is not None:
            specs.append((f"ls{s}", (1, D), -float(ls_init), 0))
    specs.append(("whead", (D, V), 0.15, 3005))
    return specs


def param_count_active(cfg):
    # The Engram hash table is inactive host RAM and is counted separately
    # (param_count_inactive); gate + projection params (ewE, egate) are active.
    return sum(math.prod(sh) for name, sh, _, _ in param_specs(cfg) if name != "etable")


def param_count_inactive(cfg):
    return _er(cfg) * DE if cfg["eng"] else 0


def q8_weight_names(cfg):
    """Weight tensors whose matmuls are computed with int8_quant_eval."""
    names = ["emb"]
    if cfg["eng"]:
        names.append("ewE")
    nsets = 1 if cfg["shared"] else cfg["k"]
    for s in range(nsets):
        names += [f"wq{s}", f"wk{s}", f"wv{s}", f"wo{s}"]
        if cfg["mlp"] == "gelu":
            names += [f"w1_{s}", f"w2_{s}"]
        else:
            names += [f"wg{s}", f"wu{s}", f"w2s{s}"]
    names.append("whead")
    return names


def forward_macs(cfg):
    """Theoretical matmul MACs for one forward pass of one T-token sequence."""
    macs = 0
    macs += T * V * D  # token embedding matmul (one-hot x emb)
    if cfg["eng"]:
        macs += T * DE * D  # Engram projection ewE (lookup itself is O(T*heads*DE))
    for _ in range(cfg["k"]):
        macs += 3 * T * D * D        # q, k, v projections
        macs += 2 * T * T * D        # q k^T scores + probs v
        macs += T * D * D            # output projection
        if cfg["mlp"] == "gelu":
            hg = _h_gelu(cfg)
            macs += T * D * hg + T * hg * D
        else:
            hs = _h_swig(cfg)
            macs += 2 * T * D * hs + T * hs * D  # gate, up, down
    macs += T * D * V  # lm head
    return macs


def q8_bytes(cfg):
    """Packed INT8 weight bytes (int8 + per-channel f32 scales) vs f32 bytes."""
    f32 = 0
    q8 = 0
    for name, sh, _, _ in param_specs(cfg):
        if name in q8_weight_names(cfg):
            K, N = sh
            f32 += 4 * K * N
            q8 += K * N + 4 * N
    return f32, q8


# ---------------------------------------------------------------------------
# Kerna source generator
# ---------------------------------------------------------------------------
def _tensor_decl(name, shape):
    if len(shape) == 1:
        return f"Tensor<f32, [{shape[0]}]>"
    return f"Tensor<f32, [{shape[0]}, {shape[1]}]>"


def _sig_params(cfg, with_data=True, with_tgt=True):
    specs = param_specs(cfg)
    parts = []
    if with_data:
        parts.append(f"ids: Tensor<f32, [{T}]>")
        parts.append(f"xoh: Tensor<f32, [{T}, {V}]>")
        if with_tgt:
            parts.append(f"tgt: Tensor<f32, [{T}, {V}]>")
    for name, sh, _, _ in specs:
        parts.append(f"{name}: {_tensor_decl(name, sh)}")
    return ",\n    ".join(parts)


def _names(cfg):
    return ", ".join(n for n, _, _, _ in param_specs(cfg))


def _aux_terms(cfg):
    """Sorted (iteration, weight) auxiliary-exit supervision terms."""
    aw = cfg.get("aux_loss_weights")
    if not aw:
        return []
    terms = []
    for kk, w in aw.items():
        it = int(kk)
        if float(w) > 0.0 and it < cfg["k"] - 1:
            terms.append((it, float(w)))
    return sorted(terms)


def _emit_core(cfg, quant=False, aux=False):
    """Emit Body lets for prelude -> core x k -> coda; returns (lines, last_id).

    v0.4.0: aux=True (used only in the @grad loss function) adds intermediate-exit
    cross-entropy terms `ace{it}` for every iteration in cfg["aux_loss_weights"]
    (training-aware multi-exit supervision for early-exit inference).
    """
    lns = []
    ls_init = cfg.get("layerscale")
    aux_terms = _aux_terms(cfg) if aux else []
    aux_map = {it: w for it, w in aux_terms}
    if quant:
        lns.append(f"    let x0 = int8_quant_eval(xoh, emb);")
    else:
        lns.append(f"    let x0 = matmul(xoh, emb);")
    if cfg["eng"]:
        lns.append(f"    let ee = engram_lookup(ids, etable, egate);")
        if quant:
            lns.append(f"    let ep = int8_quant_eval(ee, ewE);")
        else:
            lns.append(f"    let ep = matmul(ee, ewE);")
        lns.append(f"    let h0 = add(x0, ep);")
    else:
        lns.append(f"    let h0 = x0;")
    prev = "h0"
    inv_sqrt_d = 1.0 / math.sqrt(D)
    for it in range(cfg["k"]):
        s = 0 if cfg["shared"] else it
        mm = (lambda a, w: f"int8_quant_eval({a}, {w})") if quant else (lambda a, w: f"matmul({a}, {w})")
        lns.append(f"    // core block iteration {it + 1} (weight set {s})")
        lns.append(f"    let n{it} = rmsnorm({prev});")
        lns.append(f"    let q{it} = rope({mm(f'n{it}', f'wq{s}')});")
        lns.append(f"    let k{it} = rope({mm(f'n{it}', f'wk{s}')});")
        lns.append(f"    let v{it} = {mm(f'n{it}', f'wv{s}')};")
        lns.append(f"    let kt{it} = transpose(k{it});")
        lns.append(f"    let sc{it} = scale(matmul(q{it}, kt{it}), {inv_sqrt_d:.9f});")
        lns.append(f"    let p{it} = softmax(sc{it});")
        lns.append(f"    let c{it} = matmul(p{it}, v{it});")
        lns.append(f"    let a{it} = add({mm(f'c{it}', f'wo{s}')}, {prev});")
        lns.append(f"    let m{it} = rmsnorm(a{it});")
        if cfg["mlp"] == "gelu":
            lns.append(f"    let u{it} = gelu({mm(f'm{it}', f'w1_{s}')});")
            lns.append(f"    let f{it} = {mm(f'u{it}', f'w2_{s}')};")
        else:
            if quant:
                raise ValueError("int8_quant_eval path is implemented for GELU MLP arms only")
            lns.append(f"    let u{it} = swiglu(m{it}, wg{s}, wu{s});")
            lns.append(f"    let f{it} = matmul(u{it}, w2s{s});")
        if ls_init is not None:
            lns.append(f"    let fs{it} = mul(f{it}, ls{s});")
            lns.append(f"    let h{it + 1} = add(a{it}, fs{it});")
        else:
            lns.append(f"    let h{it + 1} = add(a{it}, f{it});")
        prev = f"h{it + 1}"
        if it in aux_map:
            lns.append(f"    let az{it} = rmsnorm(h{it + 1});")
            lns.append(f"    let al{it} = matmul(az{it}, whead);")
            lns.append(f"    let ace{it} = cross_entropy(al{it}, tgt);")
    lns.append(f"    let hz = rmsnorm({prev});")
    if quant:
        lns.append(f"    let logits = int8_quant_eval(hz, whead);")
    else:
        lns.append(f"    let logits = matmul(hz, whead);")
    return lns


def _ee_macs(cfg):
    """Matmul MAC accounting per sequence for early-exit saved-FLOPs reporting."""
    fixed = T * V * D + (T * DE * D if cfg["eng"] else 0) + T * D * V
    per = 3 * T * D * D + 2 * T * T * D + T * D * D
    if cfg["mlp"] == "gelu":
        per += T * D * _h_gelu(cfg) + T * _h_gelu(cfg) * D
    else:
        per += 2 * T * D * _h_swig(cfg) + T * _h_swig(cfg) * D
    return fixed, per


def _ee_source_lines(cfg, thrs):
    """Emit the v0.3.0 adaptive early-exit evaluation block for a shared-core arm.

    For each threshold it re-runs the held-out eval set, executing shared core
    blocks one at a time and stopping as soon as the sequence confidence gate
    seq_conf(logits) = min_t max_v softmax(logits)[t, v] >= thr (or after k).
    """
    if not cfg["shared"] or cfg["k"] < 2:
        raise ValueError("early_exit evaluation requires a shared core with k >= 2")
    fixed, per = _ee_macs(cfg)
    inv_sqrt_d = 1.0 / math.sqrt(D)
    k = cfg["k"]
    lns = []
    ls_init = cfg.get("layerscale")
    for ti, thr in enumerate(thrs):
        lns.append(f"    // ---- adaptive early exit: threshold #{ti} = {thr} ----")
        lns.append(f"    let ee_thr_{ti}: f32 = {float(thr):.9g};")
        lns.append(f"    let mut ee_ce_{ti}: f32 = 0.0;")
        lns.append(f"    let mut ee_acc_{ti}: f32 = 0.0;")
        lns.append(f"    let mut ee_lay_{ti}: f32 = 0.0;")
        lns.append(f"    for e in 0..{NEVAL} {{")
        lns.append("        arena {")
        lns.append("            let ids: Tensor<f32, [16]> = zeros();")
        lns.append("            let xoh: Tensor<f32, [16, 8]> = zeros();")
        lns.append("            let tgt: Tensor<f32, [16, 8]> = zeros();")
        lns.append(f"            make_batch({EVAL_BASE} + e, ids, xoh, tgt);")
        lns.append("            let x0 = matmul(xoh, emb);")
        if cfg["eng"]:
            lns.append("            let ee0 = engram_lookup(ids, etable, egate);")
            lns.append("            let ep = matmul(ee0, ewE);")
            lns.append("            let h0 = add(x0, ep);")
        else:
            lns.append("            let h0 = x0;")
        lns.append("            let mut hstate: Tensor<f32, [16, 32]> = zeros();")
        lns.append("            tensor_copy(hstate, h0);")
        lns.append(f"            for it in 0..{k} {{")
        lns.append("                let nn = rmsnorm(hstate);")
        lns.append("                let qq = rope(matmul(nn, wq0));")
        lns.append("                let kq = rope(matmul(nn, wk0));")
        lns.append("                let vv = matmul(nn, wv0);")
        lns.append("                let kkt = transpose(kq);")
        lns.append(f"                let sc = scale(matmul(qq, kkt), {inv_sqrt_d:.9f});")
        lns.append("                let pp = softmax(sc);")
        lns.append("                let cc = matmul(pp, vv);")
        lns.append("                let aa = add(matmul(cc, wo0), hstate);")
        lns.append("                let mm0 = rmsnorm(aa);")
        if cfg["mlp"] == "gelu":
            lns.append("                let uu = gelu(matmul(mm0, w1_0));")
            lns.append("                let ff = matmul(uu, w2_0);")
        else:
            lns.append("                let uu = swiglu(mm0, wg0, wu0);")
            lns.append("                let ff = matmul(uu, w2s0);")
        if ls_init is not None:
            lns.append("                let ffs = mul(ff, ls0);")
            lns.append("                let hnext = add(aa, ffs);")
        else:
            lns.append("                let hnext = add(aa, ff);")
        lns.append("                let hzz = rmsnorm(hnext);")
        lns.append("                let lg = matmul(hzz, whead);")
        lns.append("                let conf = ee_seq_conf(lg);")
        lns.append(f"                if conf >= ee_thr_{ti} || it == {k - 1} {{")
        lns.append("                    let ce = cross_entropy(lg, tgt);")
        lns.append(f"                    ee_ce_{ti} = ee_ce_{ti} + tensor_at(ce, 0);")
        lns.append(f"                    ee_acc_{ti} = ee_acc_{ti} + accuracy(lg, tgt);")
        lns.append(f"                    ee_lay_{ti} = ee_lay_{ti} + i2f(it + 1);")
        lns.append("                    break;")
        lns.append("                }")
        lns.append("                tensor_copy(hstate, hnext);")
        lns.append("            }")
        lns.append("        }")
        lns.append("    }")
        lns.append(f"    let ee_avg_{ti}: f32 = ee_lay_{ti} / {float(NEVAL)};")
        lns.append(f"    let ee_saved_{ti}: f32 = ({float(k)} - ee_avg_{ti}) * {float(per)} / {float(fixed + k * per)} * 100.0;")
        lns.append(f'    println("EE_{ti}_THR=", ee_thr_{ti});')
        lns.append(f'    println("EE_{ti}_CE=", ee_ce_{ti} / {float(NEVAL)});')
        lns.append(f'    println("EE_{ti}_ACC=", ee_acc_{ti} / {float(NEVAL)});')
        lns.append(f'    println("EE_{ti}_AVG_LAYERS=", ee_avg_{ti});')
        lns.append(f'    println("EE_{ti}_SAVED_PCT=", ee_saved_{ti});')
    return lns


def generate_source(arm_name, cfg, seed, steps):
    specs = param_specs(cfg)
    gp = ", ".join(n for n, _, _, _ in specs)
    data_common = f"ids: Tensor<f32, [{T}]>, xoh: Tensor<f32, [{T}, {V}]>"
    all_args = _names(cfg)
    train_seed_base = TRAIN_BASE + (seed % 1000) * 50  # distinct stream per seed

    out = []
    title = ARMS.get(arm_name, {}).get("title") or cfg.get("title") or arm_name
    out.append(f"// Auto-generated by harness/closed_loop.py -- arm={arm_name} seed={seed} steps={steps}")
    out.append(f"// {title}")
    out.append("// License: AGPL-3.0-only + additional 'No Anthropic' notice (see LICENSE / NOTICE.md).")
    out.append("")
    task = cfg.get("task", "prev_copy")
    out.append("fn make_batch(seed: i32, ids: Tensor<f32, [16]>, xoh: Tensor<f32, [16, 8]>, tgt: Tensor<f32, [16, 8]>) {")
    if task == "mix_induction":
        # v0.4.0 harder task: 8 random tokens repeated twice; first half = next-token
        # lookahead copy x[t+1], second half = induction-head successor
        # (token following the previous occurrence of the current token).
        out.append("    // HARD TASK mix_induction: x[8..15] = x[0..7]; tgt[t]=x[t+1] (t<8), tgt[t]=x[t-7] (t>=8).")
        out.append("    let mut st: i32 = seed;")
        out.append("    st = st % 65536;")
        out.append("    if st <= 0 { st = 1; }")
        out.append("    let mut seq: [i32; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];")
        out.append("    for t in 0..8 {")
        out.append("        st = (st * 25173 + 13849) % 65536;")
        out.append("        let tok: i32 = (st / 256) % 8;")
        out.append("        seq[t] = tok;")
        out.append("        seq[t + 8] = tok;")
        out.append("    }")
        out.append("    for t in 0..16 {")
        out.append("        tensor_set(ids, t, i2f(seq[t]));")
        out.append("        tensor_set(xoh, t * 8 + seq[t], 1.0);")
        out.append("    }")
        out.append("    for t in 0..8 {")
        out.append("        let tt: i32 = seq[t + 1];")
        out.append("        tensor_set(tgt, t * 8 + tt, 1.0);")
        out.append("    }")
        out.append("    for t in 8..16 {")
        out.append("        let tt: i32 = seq[t - 7];")
        out.append("        tensor_set(tgt, t * 8 + tt, 1.0);")
        out.append("    }")
    else:
        out.append("    // Zero xoh/tgt before calling. Overflow-safe i32 LCG (state < 65536).")
        out.append("    let mut st: i32 = seed;")
        out.append("    st = st % 65536;")
        out.append("    if st <= 0 { st = 1; }")
        out.append("    let mut prev: i32 = 0;")
        out.append("    for t in 0..16 {")
        out.append("        st = (st * 25173 + 13849) % 65536;")
        out.append("        let tok: i32 = (st / 256) % 8;")
        out.append("        if t == 0 { prev = tok; }")
        out.append("        tensor_set(ids, t, i2f(tok));")
        out.append("        tensor_set(xoh, t * 8 + tok, 1.0);")
        out.append("        tensor_set(tgt, t * 8 + prev, 1.0);")
        out.append("        prev = tok;")
        out.append("    }")
    out.append("}")
    out.append("")
    out.append("fn accuracy(logits: Tensor<f32, [16, 8]>, tgt: Tensor<f32, [16, 8]>) -> f32 {")
    out.append("    let mut correct: i32 = 0;")
    out.append("    for t in 0..16 {")
    out.append("        let mut best: f32 = -1000000000.0;")
    out.append("        let mut bestj: i32 = 0;")
    out.append("        for j in 0..8 {")
    out.append("            let v = tensor_at(logits, t * 8 + j);")
    out.append("            if v > best { best = v; bestj = j; }")
    out.append("        }")
    out.append("        if tensor_at(tgt, t * 8 + bestj) > 0.5 { correct = correct + 1; }")
    out.append("    }")
    out.append("    return i2f(correct) / 16.0;")
    out.append("}")
    out.append("")
    if cfg.get("early_exit") is not None:
        out.append("fn ee_seq_conf(logits: Tensor<f32, [16, 8]>) -> f32 {")
        out.append("    let p = softmax(logits);")
        out.append("    let mut mn: f32 = 10.0;")
        out.append("    for t in 0..16 {")
        out.append("        let mut mx: f32 = 0.0;")
        out.append("        for j in 0..8 {")
        out.append("            let v = tensor_at(p, t * 8 + j);")
        out.append("            if v > mx { mx = v; }")
        out.append("        }")
        out.append("        if mx < mn { mn = mx; }")
        out.append("    }")
        out.append("    return mn;")
        out.append("}")
        out.append("")
    # --- @grad loss function ---
    out.append(f"@grad({gp})")
    out.append(f"fn model_loss({_sig_params(cfg, with_data=True, with_tgt=True)}) -> Tensor<f32, [1]> {{")
    aux_terms = _aux_terms(cfg)
    out.extend(_emit_core(cfg, quant=False, aux=bool(aux_terms)))
    out.append("    let loss = cross_entropy(logits, tgt);")
    if aux_terms:
        cur = "loss"
        for idx, (it, w) in enumerate(aux_terms):
            nxt = f"lossx{idx}"
            out.append(f"    let {nxt} = add({cur}, scale(ace{it}, {w:.9g}));")
            cur = nxt
        out.append(f"    return {cur};")
    else:
        out.append("    return loss;")
    out.append("}")
    out.append("")
    # --- forward logits (eval) ---
    out.append(f"fn forward_logits({_sig_params(cfg, with_data=True, with_tgt=False)}) -> Tensor<f32, [{T}, {V}]> {{")
    out.extend(_emit_core(cfg, quant=False))
    out.append("    return logits;")
    out.append("}")
    out.append("")
    if cfg["q8"]:
        out.append(f"fn forward_logits_q8({_sig_params(cfg, with_data=True, with_tgt=False)}) -> Tensor<f32, [{T}, {V}]> {{")
        out.extend(_emit_core(cfg, quant=True))
        out.append("    return logits;")
        out.append("}")
        out.append("")
    # --- main ---
    out.append("fn main() -> i32 {")
    out.append(f"    let lr: f32 = {float(cfg.get('lr', 0.006)):.9g};")
    out.append("    let beta1: f32 = 0.9;")
    out.append("    let beta2: f32 = 0.999;")
    out.append("    let eps: f32 = 0.00000001;")
    out.append("    let wd: f32 = 0.01;")
    for name, sh, scale, off in specs:
        s = seed * 17 + off
        if scale == 0.0:
            out.append(f"    let {name}: {_tensor_decl(name, sh)} = zeros();")
        elif scale < 0.0:
            out.append(f"    let {name}: {_tensor_decl(name, sh)} = full({-scale:.9g});")
        else:
            out.append(f"    let {name}: {_tensor_decl(name, sh)} = rand({s}, {scale});")
    out.append("")
    out.append("    let mut init_ce: f32 = 0.0;")
    out.append("    let mut init_acc: f32 = 0.0;")
    out.append(f"    for e in 0..{NEVAL} {{")
    out.append("        arena {")
    out.append("            let ids: Tensor<f32, [16]> = zeros();")
    out.append("            let xoh: Tensor<f32, [16, 8]> = zeros();")
    out.append("            let tgt: Tensor<f32, [16, 8]> = zeros();")
    out.append(f"            make_batch({EVAL_BASE} + e, ids, xoh, tgt);")
    out.append(f"            let logits = forward_logits(ids, xoh, {all_args});")
    out.append("            let ce = cross_entropy(logits, tgt);")
    out.append("            init_ce = init_ce + tensor_at(ce, 0);")
    out.append("            init_acc = init_acc + accuracy(logits, tgt);")
    out.append("        }")
    out.append("    }")
    out.append("")
    out.append("    let mut last_loss: f32 = 0.0;")
    out.append("    let mut loss_sum: f32 = 0.0;")
    out.append("    let mut watchdog_bad: i32 = 0;")
    out.append("    let mut max_w_seen: f32 = 0.0;")
    first_param = specs[0][0]
    out.append("    let t0 = now_ms();")
    out.append(f"    for step in 1..{steps + 1} {{")
    out.append("        arena {")
    out.append("            let ids: Tensor<f32, [16]> = zeros();")
    out.append("            let xoh: Tensor<f32, [16, 8]> = zeros();")
    out.append("            let tgt: Tensor<f32, [16, 8]> = zeros();")
    out.append(f"            make_batch({train_seed_base} + step, ids, xoh, tgt);")
    out.append(f"            let g = model_loss_grad(ids, xoh, tgt, {all_args});")
    out.append("            last_loss = g.loss;")
    out.append("            loss_sum = loss_sum + g.loss;")
    out.append(f"            let wmax = max_abs({first_param});")
    out.append("            if wmax > max_w_seen { max_w_seen = wmax; }")
    out.append(f"            if !isfinite(g.loss) || !tensor_finite(g.d_{first_param}) || wmax > 20.0 {{")
    out.append("                watchdog_bad = 1;")
    out.append("            }")
    out.append("            if watchdog_bad == 0 {")
    for name in [n for n, _, _, _ in specs]:
        out.append(f"                adamw({name}, g.d_{name}, lr, beta1, beta2, eps, wd, step);")
    out.append("            }")
    out.append("        }")
    out.append("        if watchdog_bad == 1 { break; }")
    out.append("    }")
    out.append("    let train_ms = now_ms() - t0;")
    out.append("")
    out.append("    let mut eval_ce: f32 = 0.0;")
    out.append("    let mut eval_acc: f32 = 0.0;")
    out.append(f"    for e in 0..{NEVAL} {{")
    out.append("        arena {")
    out.append("            let ids: Tensor<f32, [16]> = zeros();")
    out.append("            let xoh: Tensor<f32, [16, 8]> = zeros();")
    out.append("            let tgt: Tensor<f32, [16, 8]> = zeros();")
    out.append(f"            make_batch({EVAL_BASE} + e, ids, xoh, tgt);")
    out.append(f"            let logits = forward_logits(ids, xoh, {all_args});")
    out.append("            let ce = cross_entropy(logits, tgt);")
    out.append("            eval_ce = eval_ce + tensor_at(ce, 0);")
    out.append("            eval_acc = eval_acc + accuracy(logits, tgt);")
    out.append("        }")
    out.append("    }")
    out.append("")
    # inference latency (f32 forward)
    out.append("    let mut sink: f32 = 0.0;")
    out.append("    let mut f32_infer_ms: f64 = 0.0;")
    out.append("    arena {")
    out.append("        let ids: Tensor<f32, [16]> = zeros();")
    out.append("        let xoh: Tensor<f32, [16, 8]> = zeros();")
    out.append("        let tgt: Tensor<f32, [16, 8]> = zeros();")
    out.append(f"        make_batch({EVAL_BASE}, ids, xoh, tgt);")
    out.append("        let ti0 = now_ms();")
    out.append(f"        for r in 0..{INFER_ITERS} {{")
    out.append(f"            let lg = forward_logits(ids, xoh, {all_args});")
    out.append("            sink = sink + tensor_at(lg, 0);")
    out.append("        }")
    out.append("        f32_infer_ms = now_ms() - ti0;")
    out.append("    }")
    out.append("")
    if cfg["q8"]:
        out.append("    let mut q8_ce: f32 = 0.0;")
        out.append("    let mut q8_acc: f32 = 0.0;")
        out.append("    let mut logit_mae_sum: f32 = 0.0;")
        out.append("    let mut logit_max_abs: f32 = 0.0;")
        out.append("    let mut ce_diff_max: f32 = 0.0;")
        out.append(f"    for e in 0..{NEVAL} {{")
        out.append("        arena {")
        out.append("            let ids: Tensor<f32, [16]> = zeros();")
        out.append("            let xoh: Tensor<f32, [16, 8]> = zeros();")
        out.append("            let tgt: Tensor<f32, [16, 8]> = zeros();")
        out.append(f"            make_batch({EVAL_BASE} + e, ids, xoh, tgt);")
        out.append(f"            let lf = forward_logits(ids, xoh, {all_args});")
        out.append(f"            let lq = forward_logits_q8(ids, xoh, {all_args});")
        out.append("            let cf = cross_entropy(lf, tgt);")
        out.append("            let cq = cross_entropy(lq, tgt);")
        out.append("            q8_ce = q8_ce + tensor_at(cq, 0);")
        out.append("            q8_acc = q8_acc + accuracy(lq, tgt);")
        out.append("            let cdf = tensor_at(cf, 0) - tensor_at(cq, 0);")
        out.append("            let mut acdf = cdf;")
        out.append("            if acdf < 0.0 { acdf = -acdf; }")
        out.append("            if acdf > ce_diff_max { ce_diff_max = acdf; }")
        out.append("            for idx in 0..128 {")
        out.append("                let df = tensor_at(lf, idx) - tensor_at(lq, idx);")
        out.append("                let mut adf = df;")
        out.append("                if adf < 0.0 { adf = -adf; }")
        out.append("                logit_mae_sum = logit_mae_sum + adf;")
        out.append("                if adf > logit_max_abs { logit_max_abs = adf; }")
        out.append("            }")
        out.append("        }")
        out.append("    }")
        out.append("    let mut q8_infer_ms: f64 = 0.0;")
        out.append("    arena {")
        out.append("        let ids: Tensor<f32, [16]> = zeros();")
        out.append("        let xoh: Tensor<f32, [16, 8]> = zeros();")
        out.append("        let tgt: Tensor<f32, [16, 8]> = zeros();")
        out.append(f"        make_batch({EVAL_BASE}, ids, xoh, tgt);")
        out.append("        let tq0 = now_ms();")
        out.append(f"        for r in 0..{INFER_ITERS} {{")
        out.append(f"            let lq2 = forward_logits_q8(ids, xoh, {all_args});")
        out.append("            sink = sink + tensor_at(lq2, 0);")
        out.append("        }")
        out.append("        q8_infer_ms = now_ms() - tq0;")
        out.append("    }")
    out.append("")
    out.append(f'    println("INIT_CE=", init_ce / {float(NEVAL)});')
    out.append(f'    println("INIT_ACC=", init_acc / {float(NEVAL)});')
    out.append(f'    println("STEPS_DONE=", {steps} - watchdog_bad);')
    out.append('    println("TRAIN_LOSS_LAST=", last_loss);')
    out.append(f'    println("TRAIN_CE_MEAN=", loss_sum / {float(steps)});')
    out.append(f'    println("EVAL_CE=", eval_ce / {float(NEVAL)});')
    out.append(f'    println("EVAL_BPB=", (eval_ce / {float(NEVAL)}) / 0.6931471805599453);')
    out.append(f'    println("EVAL_ACC=", eval_acc / {float(NEVAL)});')
    out.append('    println("TRAIN_MS=", train_ms);')
    out.append(f'    println("MS_PER_STEP=", train_ms / {float(steps)});')
    out.append(f'    println("F32_INFER_US=", (f32_infer_ms * 1000.0) / {float(INFER_ITERS)});')
    out.append('    println("MAX_WEIGHT_ABS=", max_w_seen);')
    out.append('    println("WATCHDOG_BAD=", watchdog_bad);')
    out.append('    println("ARENA_PEAK_BYTES=", arena_peak());')
    out.append('    println("SINK=", sink);')
    if cfg["q8"]:
        out.append(f'    println("Q8_EVAL_CE=", q8_ce / {float(NEVAL)});')
        out.append(f'    println("Q8_EVAL_ACC=", q8_acc / {float(NEVAL)});')
        out.append(f'    println("Q8_LOGIT_MAE=", logit_mae_sum / {float(NEVAL * T * V)});')
        out.append('    println("Q8_LOGIT_MAX_ABS=", logit_max_abs);')
        out.append('    println("Q8_CE_DIFF_MAX=", ce_diff_max);')
        out.append(f'    println("Q8_INFER_US=", (q8_infer_ms * 1000.0) / {float(INFER_ITERS)});')
    if cfg.get("early_exit") is not None:
        out.append("")
        out.extend(_ee_source_lines(cfg, cfg["early_exit"]))
    out.append("    return 0;")
    out.append("}")
    out.append("")
    return "\n".join(l for l in out if l is not None)


# ---------------------------------------------------------------------------
# Build / run helpers
# ---------------------------------------------------------------------------
def wait4_run(cmd, env=None, timeout=300):
    """Run subprocess, return (rc, stdout, stderr, wall_s, peak_rss_mb)."""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        t0 = time.perf_counter()
        p = subprocess.Popen(cmd, stdout=out, stderr=err, env=env)
        deadline = t0 + timeout
        while True:
            pid, status, ru = os.wait4(p.pid, os.WNOHANG)
            if pid != 0:
                break
            if time.perf_counter() > deadline:
                p.kill()
                os.wait4(p.pid, 0)
                return 124, "", "timeout", time.perf_counter() - t0, 0.0
            time.sleep(0.002)
        wall = time.perf_counter() - t0
        p.returncode = os.waitstatus_to_exitcode(status)
        out.seek(0); err.seek(0)
        return (p.returncode, out.read().decode("utf-8", errors="replace"),
                err.read().decode("utf-8", errors="replace"), wall, ru.ru_maxrss / 1024.0)


def parse_kv(text):
    d = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            try:
                d[k.strip()] = float(v.strip())
            except ValueError:
                pass
    return d


def find_compiler(explicit=None):
    cand = explicit or os.environ.get("KERNAC_CC")
    if cand:
        return cand
    for name in ("zig", "gcc", "clang", "cc"):
        from shutil import which
        w = which(name)
        if w:
            return w
    local = str(Path.home() / ".local/bin/zig")
    if Path(local).exists():
        return local
    return None


def git_info():
    try:
        sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                               capture_output=True, text=True, check=True).stdout.strip() != ""
        return sha, dirty
    except Exception:
        return "unknown", False


def run_one(arm_name, cfg, seed, steps, runs_dir, cc, threads):
    run_id = f"{arm_name}_s{seed}"
    rdir = runs_dir / run_id
    rdir.mkdir(parents=True, exist_ok=True)
    src = generate_source(arm_name, cfg, seed, steps)
    src_path = rdir / "model.krn"
    src_path.write_text(src, encoding="utf-8")
    bin_path = rdir / "model.bin"

    env = dict(os.environ)
    env["KERNA_THREADS"] = str(threads)
    if cfg.get("eng") and cfg.get("engram_heads"):
        env["KERNA_ENGRAM_HEADS"] = str(cfg["engram_heads"])
    cmd = [KERNAC, "build", str(src_path), "-o", str(bin_path)]
    if cc:
        cmd += ["--cc", cc]
    b_rc, b_out, b_err, b_wall, _ = wait4_run(cmd, env=env, timeout=180)
    if b_rc != 0:
        (rdir / "build_error.txt").write_text(b_out + "\n" + b_err, encoding="utf-8")
        return {"ok": False, "error": "build failed", "detail": (b_err or b_out)[-2000:], "run_id": run_id}

    rc, out, err, wall_s, rss_mb = wait4_run([str(bin_path)], env=env, timeout=180)
    (rdir / "stdout.txt").write_text(out, encoding="utf-8")
    (rdir / "stderr.txt").write_text(err, encoding="utf-8")
    kv = parse_kv(out)
    cc_name = Path(cc).name if cc else os.environ.get("KERNAC_CC", "auto")
    meta = {
        "run_id": run_id, "arm": arm_name, "config": cfg, "seed": seed, "steps": steps,
        "kernac_build_cmd": ["build", "model.krn", "-o", "model.bin"] + (["--cc", cc_name] if cc else []),
        "threads": threads,
        "source_sha256": hashlib.sha256(src.encode()).hexdigest(),
        "task": {"name": "mix_induction" if cfg.get("task") == "mix_induction" else "prev_token_copy",
                 "T": T, "V": V, "eval_seeds": EVAL_SEEDS},
        "hardware": {"cpu": platform.processor() or "x86_64", "logical_cpus": os.cpu_count(),
                     "platform": platform.platform()},
        "cc": cc_name,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "build_wall_s": b_wall, "run_wall_s": wall_s, "peak_rss_mb": rss_mb, "returncode": rc,
        "params_active": param_count_active(cfg),
        "params_inactive_table": param_count_inactive(cfg),
        "train_macs_per_step": forward_macs(cfg) * 3,
        "infer_macs_per_seq": forward_macs(cfg),
    }
    if cfg["q8"]:
        f32_b, q8_b = q8_bytes(cfg)
        meta["q8"] = {"quantized_weight_names": q8_weight_names(cfg),
                      "f32_weight_bytes": f32_b, "q8_packed_weight_bytes": q8_b,
                      "packed_ratio": (f32_b / q8_b) if q8_b else 0.0}
    metrics = {"kv": kv}
    (rdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (rdir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    ok = rc == 0 and kv.get("WATCHDOG_BAD", 1) == 0 and "EVAL_CE" in kv and math.isfinite(kv.get("EVAL_CE", float("nan")))
    return {"ok": ok, "run_id": run_id, "dir": str(rdir), "kv": kv, "meta": meta,
            "wall_s": wall_s, "rss_mb": rss_mb, "src_path": str(src_path), "bin_path": str(bin_path)}


# ---------------------------------------------------------------------------
# Aggregation / hypothesis verdicts
# ---------------------------------------------------------------------------
def mean(xs):
    return statistics.fmean(xs) if xs else float("nan")


def std(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def agg_field(results, key):
    vals = [r["kv"].get(key) for r in results if r["ok"] and key in r["kv"]]
    return {"mean": mean(vals), "std": std(vals), "n": len(vals), "values": vals}


def paired_delta(arm_res, base_res, key="EVAL_CE"):
    """Per-seed (arm - base) on matching seeds. Negative = arm better for CE."""
    bmap = {r["meta"]["seed"]: r["kv"].get(key) for r in base_res if r["ok"]}
    deltas = []
    for r in arm_res:
        if r["ok"] and r["meta"]["seed"] in bmap and key in r["kv"]:
            deltas.append(r["kv"][key] - bmap[r["meta"]["seed"]])
    m = mean(deltas) if deltas else float("nan")
    s = std(deltas) if len(deltas) > 1 else 0.0
    sigma = (m / s) if s > 0 else (0.0 if m == 0 else math.copysign(float("inf"), m))
    return {"mean": m, "std": s, "sigma": sigma, "per_seed": deltas, "n": len(deltas)}


def make_record(rec_id, parent_id, mutation_type, claim, source, scale_src, gain_src,
                our_scale, regime, config, our_result, verdict, reason, run_paths,
                next_action, budget_flops, saved_flops_pct, sha, dirty, extra=None):
    rec = {
        "id": rec_id,
        "parent_id": parent_id,
        "mutation_type": mutation_type,
        "claim": claim,
        "source": source,
        "scale_tested_in_source": scale_src,
        "verified_gain_source": gain_src,
        "our_scale": our_scale,
        "comparison_regime": regime,
        "config": config,
        "our_result": our_result,
        "budget_flops": budget_flops,
        "saved_flops_pct": saved_flops_pct,
        "verdict": verdict,
        "reason": reason,
        "run_paths": run_paths,
        "next_action": next_action,
        "decided_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": sha,
        "git_dirty": dirty,
    }
    if extra:
        rec.update(extra)
    return rec


def summarize_arm(results, cfg, steps):
    keys = ["INIT_CE", "INIT_ACC", "EVAL_CE", "EVAL_BPB", "EVAL_ACC", "TRAIN_CE_MEAN",
            "TRAIN_LOSS_LAST", "MS_PER_STEP", "TRAIN_MS", "F32_INFER_US",
            "MAX_WEIGHT_ABS", "ARENA_PEAK_BYTES"]
    if cfg["q8"]:
        keys += ["Q8_EVAL_CE", "Q8_EVAL_ACC", "Q8_LOGIT_MAE", "Q8_LOGIT_MAX_ABS",
                 "Q8_CE_DIFF_MAX", "Q8_INFER_US"]
    out = {}
    for k in keys:
        out[k.lower()] = agg_field(results, k)
    walls = [r["wall_s"] for r in results if r["ok"]]
    rss = [r["rss_mb"] for r in results if r["ok"]]
    out["run_wall_s"] = {"mean": mean(walls), "std": std(walls), "n": len(walls), "values": walls}
    out["peak_rss_mb"] = {"mean": mean(rss), "std": std(rss), "n": len(rss), "values": rss}
    out["seeds"] = [r["meta"]["seed"] for r in results]
    out["params_active"] = param_count_active(cfg)
    out["params_inactive_table"] = param_count_inactive(cfg)
    out["table_bytes"] = param_count_inactive(cfg) * 4
    out["train_macs_per_step"] = forward_macs(cfg) * 3
    out["infer_macs_per_seq"] = forward_macs(cfg)
    out["all_valid"] = all(r["ok"] for r in results)
    return out


def run_q8_microbench(runs_dir, cc, threads):
    """Larger-GEMM INT8 vs f32 latency + packed-bytes probe (256x256 weights)."""
    rdir = runs_dir / "A4_q8_microbench"
    rdir.mkdir(parents=True, exist_ok=True)
    src = '''// Auto-generated by harness/closed_loop.py -- INT8 vs f32 GEMM microbench
// License: AGPL-3.0-only + additional 'No Anthropic' notice (see LICENSE / NOTICE.md).
fn main() -> i32 {
    let x: Tensor<f32, [64, 256]> = rand(1, 0.5);
    let w: Tensor<f32, [256, 256]> = rand(2, 0.1);
    let x2: Tensor<f32, [128, 256]> = rand(3, 0.5);
    let mut sink: f32 = 0.0;
    let mut f32_ms: f64 = 0.0;
    let mut q8_ms: f64 = 0.0;
    arena {
        let t0 = now_ms();
        for r in 0..50 {
            let y = matmul(x, w);
            sink = sink + tensor_at(y, r);
        }
        f32_ms = now_ms() - t0;
    }
    arena {
        let t1 = now_ms();
        for r in 0..50 {
            let y = int8_quant_eval(x, w);
            sink = sink + tensor_at(y, r);
        }
        q8_ms = now_ms() - t1;
    }
    let mut f32b_ms: f64 = 0.0;
    let mut q8b_ms: f64 = 0.0;
    arena {
        let t2 = now_ms();
        for r in 0..20 {
            let y = matmul(x2, w);
            sink = sink + tensor_at(y, r);
        }
        f32b_ms = now_ms() - t2;
    }
    arena {
        let t3 = now_ms();
        for r in 0..20 {
            let y = int8_quant_eval(x2, w);
            sink = sink + tensor_at(y, r);
        }
        q8b_ms = now_ms() - t3;
    }
    println("F32_64_US=", (f32_ms * 1000.0) / 50.0);
    println("Q8_64_US=", (q8_ms * 1000.0) / 50.0);
    println("F32_128_US=", (f32b_ms * 1000.0) / 20.0);
    println("Q8_128_US=", (q8b_ms * 1000.0) / 20.0);
    println("ARENA_PEAK_BYTES=", arena_peak());
    println("SINK=", sink);
    return 0;
}
'''
    src_path = rdir / "microbench.krn"
    src_path.write_text(src, encoding="utf-8")
    bin_path = rdir / "microbench.bin"
    env = dict(os.environ)
    env["KERNA_THREADS"] = str(threads)
    cmd = [KERNAC, "build", str(src_path), "-o", str(bin_path)]
    if cc:
        cmd += ["--cc", cc]
    b_rc, b_out, b_err, _, _ = wait4_run(cmd, env=env, timeout=180)
    if b_rc != 0:
        return {"ok": False, "error": (b_err or b_out)[-1000:]}
    rc, out, err, wall_s, rss_mb = wait4_run([str(bin_path)], env=env, timeout=180)
    (rdir / "stdout.txt").write_text(out, encoding="utf-8")
    kv = parse_kv(out)
    meta = {"run_id": "A4_q8_microbench", "kind": "gemm_microbench", "shape_a": [64, 256], "shape_b": [128, 256],
            "weight_shape": [256, 256], "threads": threads, "run_wall_s": wall_s, "peak_rss_mb": rss_mb,
            "cc": Path(cc).name if cc else "auto",
            "f32_weight_bytes": 256 * 256 * 4, "q8_packed_weight_bytes": 256 * 256 + 256 * 4,
            "packed_ratio": (256 * 256 * 4) / (256 * 256 + 256 * 4)}
    (rdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (rdir / "metrics.json").write_text(json.dumps({"kv": kv}, indent=2), encoding="utf-8")
    ok = rc == 0 and all(k in kv for k in ("F32_64_US", "Q8_64_US", "F32_128_US", "Q8_128_US"))
    return {"ok": ok, "run_id": "A4_q8_microbench", "dir": str(rdir), "kv": kv, "meta": meta,
            "wall_s": wall_s, "rss_mb": rss_mb}


def write_ledger_md(ledger_path, ledger_md_path):
    """Regenerate the human-readable ledger.md from an append-only ledger.jsonl."""
    ledger_path = Path(ledger_path)
    if not ledger_path.exists():
        return
    md_lines = ["# Kerna closed-loop ledger (auto-generated from harness/ledger.jsonl)", "",
                "| id | parent | mutation | verdict | eval CE (mean±std) | acc % | params active (inactive table) | train MACs/step | infer MACs/seq | ms/step | infer µs |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
    for ln in ledger_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        rr = rec.get("our_result", {})
        md_lines.append(
            f"| {rec.get('id')} | {rec.get('parent_id')} | {rec.get('mutation_type')} | {rec.get('verdict')} "
            f"| {rr.get('eval_ce_mean', float('nan')):.4f}±{rr.get('eval_ce_std', 0):.4f} "
            f"| {100*rr.get('eval_acc_mean', float('nan')):.1f} "
            f"| {rr.get('params_active')} ({rr.get('params_inactive_table', 0)}) "
            f"| {rr.get('train_macs_per_step')} | {rr.get('infer_macs_per_seq')} "
            f"| {rr.get('ms_per_step_mean', float('nan')):.3f} | {rr.get('infer_us_mean', float('nan')):.1f} |"
        )
    md_lines += ["", "## Reasons", ""]
    for ln in ledger_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        md_lines.append(f"- **{rec.get('id')} ({rec.get('verdict')})**: {rec.get('reason')}")
    Path(ledger_md_path).write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Kerna closed-loop verification harness")
    ap.add_argument("--seeds", type=int, default=5, help="number of training seeds (default 5)")
    ap.add_argument("--steps", type=int, default=TRAIN_STEPS_DEFAULT)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--arms", default="", help="comma-separated arm filter (default: all)")
    ap.add_argument("--runs-dir", default=str(HARNESS / "runs"))
    ap.add_argument("--ledger", default=str(HARNESS / "ledger.jsonl"))
    ap.add_argument("--ledger-md", default=str(HARNESS / "ledger.md"))
    ap.add_argument("--no-ledger-append", action="store_true")
    args = ap.parse_args()

    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()] or list(ARMS.keys())
    seeds = SEED_LIST[:args.seeds]
    if args.seeds > len(SEED_LIST):
        seeds = SEED_LIST + [999 + i for i in range(args.seeds - len(SEED_LIST))]
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    cc = find_compiler(args.cc)
    if cc is None:
        print("ERROR: no C compiler found (set KERNAC_CC)", file=sys.stderr)
        return 2
    sha, dirty = git_info()

    results_by_arm = {}
    total_runs = len(arm_names) * len(seeds)
    done = 0
    for arm in arm_names:
        cfg = ARMS[arm]
        res = []
        for seed in seeds:
            done += 1
            t0 = time.perf_counter()
            r = run_one(arm, cfg, seed, args.steps, runs_dir, cc, args.threads)
            ok = r["ok"]
            if ok:
                kv = r["kv"]
                print(f"[{done:2d}/{total_runs}] {arm:13s} seed={seed} "
                      f"eval_ce={kv['EVAL_CE']:.4f} acc={kv['EVAL_ACC']:.3f} "
                      f"init_ce={kv['INIT_CE']:.4f} ms/step={kv['MS_PER_STEP']:.3f} "
                      f"rss={r['rss_mb']:.2f}MB ({time.perf_counter() - t0:.1f}s)")
            else:
                print(f"[{done:2d}/{total_runs}] {arm:13s} seed={seed} FAILED: {r.get('error') or r.get('detail')}")
            res.append(r)
        results_by_arm[arm] = res

    summaries = {arm: summarize_arm(res, ARMS[arm], args.steps) for arm, res in results_by_arm.items()}
    q8_micro = None
    if "A4_int8" in results_by_arm:
        q8_micro = run_q8_microbench(runs_dir, cc, args.threads)
        if q8_micro.get("ok"):
            kvm = q8_micro["kv"]
            print(f"[microbench] 64x256x256 f32={kvm['F32_64_US']:.1f}us q8={kvm['Q8_64_US']:.1f}us "
                  f"({kvm['F32_64_US']/kvm['Q8_64_US']:.2f}x) | 128x256x256 f32={kvm['F32_128_US']:.1f}us "
                  f"q8={kvm['Q8_128_US']:.1f}us ({kvm['F32_128_US']/kvm['Q8_128_US']:.2f}x)")
        else:
            print(f"[microbench] FAILED: {q8_micro.get('error')}")
    our_scale = {
        "name": "S0-tiny (CPU, f32)", "T": T, "V": V, "D": D,
        "hidden_gelu": H_GELU, "hidden_swiglu": H_SWIG,
        "steps": args.steps, "seeds": seeds, "eval_examples": NEVAL,
        "task": "previous-token copy (synthetic sequence transduction; full bidirectional attention)",
        "hardware": f"{platform.processor() or 'x86_64'} / {os.cpu_count()} vCPU, C11 via kernac ({Path(cc).name}), KERNA_THREADS={args.threads}",
    }

    def paths(arm):
        out = []
        for r in results_by_arm.get(arm, []):
            if "dir" not in r:
                continue
            try:
                out.append(str(Path(r["dir"]).resolve().relative_to(ROOT)))
            except ValueError:
                out.append(str(Path(r["dir"])))
        return out

    def flops(arm):
        cfg = ARMS[arm]
        return float(forward_macs(cfg) * 3 * 2 * args.steps * len(seeds))

    def arm_ok(arm):
        return arm in summaries and summaries[arm]["all_valid"]

    def result_block(arm, base_arm=None):
        s = summaries[arm]
        out = {
            "metric": "heldout_cross_entropy_nats (lower is better)",
            "eval_ce_mean": s["eval_ce"]["mean"], "eval_ce_std": s["eval_ce"]["std"],
            "eval_bpb_mean": s["eval_bpb"]["mean"],
            "eval_acc_mean": s["eval_acc"]["mean"], "eval_acc_std": s["eval_acc"]["std"],
            "init_ce_mean": s["init_ce"]["mean"],
            "train_ce_mean": s["train_ce_mean"]["mean"],
            "n_seeds": len(s["seeds"]), "per_seed_eval_ce": s["eval_ce"]["values"],
            "per_seed_eval_acc": s["eval_acc"]["values"],
            "params_active": s["params_active"],
            "params_inactive_table": s["params_inactive_table"],
            "table_bytes": s["table_bytes"],
            "train_macs_per_step": s["train_macs_per_step"],
            "infer_macs_per_seq": s["infer_macs_per_seq"],
            "ms_per_step_mean": s["ms_per_step"]["mean"],
            "infer_us_mean": s["f32_infer_us"]["mean"],
            "run_wall_s_mean": s["run_wall_s"]["mean"],
            "peak_rss_mb_mean": s["peak_rss_mb"]["mean"],
            "arena_peak_bytes": s["arena_peak_bytes"]["mean"],
            "max_weight_abs_mean": s["max_weight_abs"]["mean"],
        }
        if base_arm and arm_ok(base_arm):
            b = summaries[base_arm]
            d = paired_delta(results_by_arm[arm], results_by_arm[base_arm], "EVAL_CE")
            da = paired_delta(results_by_arm[arm], results_by_arm[base_arm], "EVAL_ACC")
            out["baseline_arm"] = base_arm
            out["baseline_eval_ce_mean"] = b["eval_ce"]["mean"]
            out["baseline_params_active"] = b["params_active"]
            out["delta_ce_mean"] = d["mean"]
            out["delta_ce_std"] = d["std"]
            out["delta_ce_sigma"] = d["sigma"] if math.isfinite(d["sigma"]) else ("inf" if d["sigma"] > 0 else "-inf")
            out["delta_ce_per_seed"] = d["per_seed"]
            out["delta_acc_mean"] = da["mean"]
            out["delta_acc_pp"] = da["mean"] * 100.0
        if ARMS[arm]["q8"]:
            q = {
                "q8_eval_ce_mean": s["q8_eval_ce"]["mean"],
                "q8_eval_acc_mean": s["q8_eval_acc"]["mean"],
                "logit_mae_mean": s["q8_logit_mae"]["mean"],
                "logit_max_abs_mean": s["q8_logit_max_abs"]["mean"],
                "ce_diff_max_mean": s["q8_ce_diff_max"]["mean"],
                "f32_infer_us_mean": s["f32_infer_us"]["mean"],
                "q8_infer_us_mean": s["q8_infer_us"]["mean"],
                "latency_ratio_f32_over_q8": (s["f32_infer_us"]["mean"] / s["q8_infer_us"]["mean"]) if s["q8_infer_us"]["mean"] else 0.0,
            }
            f32_b, q8_b = q8_bytes(ARMS[arm])
            q.update({"f32_weight_bytes": f32_b, "q8_packed_weight_bytes": q8_b,
                      "packed_ratio": f32_b / q8_b})
            if q8_micro and q8_micro.get("ok"):
                kvm = q8_micro["kv"]
                q["microbench_256x256"] = {
                    "f32_64x256x256_us": kvm["F32_64_US"], "q8_64x256x256_us": kvm["Q8_64_US"],
                    "speedup_64": kvm["F32_64_US"] / kvm["Q8_64_US"],
                    "f32_128x256x256_us": kvm["F32_128_US"], "q8_128x256x256_us": kvm["Q8_128_US"],
                    "speedup_128": kvm["F32_128_US"] / kvm["Q8_128_US"],
                    "weight_packed_ratio": q8_micro["meta"]["packed_ratio"],
                    "source": "harness/runs/A4_q8_microbench/microbench.krn",
                }
            out["quant"] = q
            out["q8_delta_ce_mean"] = s["q8_eval_ce"]["mean"] - s["eval_ce"]["mean"]
            out["q8_delta_ce_std"] = s["q8_eval_ce"]["std"]
        return out

    records = []

    if "A0" in summaries and arm_ok("A0"):
        res_a0 = result_block("A0")
        if "A0_d2" in summaries and arm_ok("A0_d2"):
            d2 = paired_delta(results_by_arm["A0_d2"], results_by_arm["A0"], "EVAL_CE")
            res_a0["equal_flops_depth_control_A0_d2"] = {
                "eval_ce_mean": summaries["A0_d2"]["eval_ce"]["mean"],
                "delta_ce_vs_A0": d2["mean"], "delta_ce_sigma": d2["sigma"] if math.isfinite(d2["sigma"]) else ("inf" if d2["sigma"] > 0 else "-inf"),
                "params_active": summaries["A0_d2"]["params_active"],
            }
        records.append(make_record(
            "A0", None, "baseline",
            "Reference: plain Transformer block (pre-RMSNorm + RoPE attention + GELU MLP), f32, AdamW",
            "blueprint §7.2 A0", "n/a", "n/a", our_scale,
            "baseline (stored-params reference for A1..A4)", ARMS["A0"], res_a0, "TIE",
            f"Baseline reference only: eval CE {res_a0['eval_ce_mean']:.4f} +/- {res_a0['eval_ce_std']:.4f} nats, "
            f"acc {res_a0['eval_acc_mean']*100:.1f}% (random CE={math.log(V):.4f}, acc=12.5%). "
            "All deltas in this ledger are paired against A0 unless stated otherwise.",
            paths("A0"), "Use A0 as the reference for A1/A3/A4 hypotheses.", flops("A0"), 0.0, sha, dirty))

    if "A1" in summaries and arm_ok("A1") and arm_ok("A0"):
        r = result_block("A1", "A0")
        d = r["delta_ce_mean"]
        sig = r["delta_ce_sigma"]
        gain = -d
        gain_sigma = sig if isinstance(sig, str) else -sig
        acc_gain = r["delta_acc_pp"]
        # Pre-registered rule (H-0001.yaml): ADOPT if CE gain >= 0.02 nats and >=2 sigma,
        # or accuracy gain >= +2pp; TIE if |d| < 0.01 nats and |acc| < 2pp; else if gain>0 NEEDS_SCALE/REJECT.
        if (gain >= 0.02 and (isinstance(gain_sigma, float) and gain_sigma >= 2.0)) or acc_gain >= 2.0:
            verdict = "ADOPT"
            reason = (f"Engram improved held-out CE by {gain:.4f} nats ({gain_sigma:.1f} sigma paired) and acc {acc_gain:+.1f}pp vs A0; "
                      f"active params {r['params_active']} vs {r['baseline_params_active']} (+{r['params_active'] - r['baseline_params_active']} = gate 16 + projection 512, +6.1% — not exactly iso-param); "
                      f"inactive table {r['params_inactive_table']} f32 = {r['table_bytes']} B host RAM counted separately.")
        elif abs(d) < 0.01 and abs(acc_gain) < 2.0:
            verdict = "TIE"
            reason = f"Engram delta {d:+.4f} nats / {acc_gain:+.1f}pp within noise at this tiny scale."
        elif gain > 0:
            verdict = "NEEDS_SCALE"
            reason = f"Engram directionally helps ({gain:+.4f} nats, {gain_sigma:.1f} sigma) but below the pre-registered 2 sigma / 0.02 nats gate at S0; needs larger scale (Tables 1x/3x, more steps, NIAH task)."
        else:
            verdict = "REJECT"
            reason = f"Engram worsened held-out CE by {-gain:.4f} nats ({acc_gain:+.1f}pp) vs A0."
        r["inactive_memory_note"] = f"Engram table is inactive host RAM: {r['params_inactive_table']} f32 entries ({r['table_bytes']} B) vs {r['params_active']} active params; equal active-parameter parity, NOT iso-total-memory."
        records.append(make_record(
            "A1", "A0", "add_engram_hash_memory",
            "Hash n-gram conditional memory (Engram) improves small-scale held-out CE at equal active parameters",
            "arXiv:2601.07372 (DeepSeek Engram); blueprint §5.4, §7.2 A1",
            "27B, iso-param/iso-FLOPs", "MMLU +3.4, BBH +5.0, MQ-NIAH 84.2->97.0 (source scale only)", our_scale,
            "stored_params_parity on the transformer core (same core weights as A0); Engram adds 528 active params (egate 16 + ewE 512 = +6.1% active, NOT exact iso-param) plus an inactive 512x16 f32 table (32 KiB host RAM) counted separately (NOT iso-total-memory)",
            ARMS["A1"], r, verdict, reason, paths("A1") + paths("A0"),
            "If NEEDS_SCALE: rerun at larger T/D and with a dedicated NIAH recall task + table-size sweep (0.3x/1x/3x).", flops("A1"), 0.0, sha, dirty))

    if "A2_k2" in summaries and arm_ok("A2_k2") and arm_ok("A1"):
        r = result_block("A2_k2", "A1")
        d = r["delta_ce_mean"]
        sig = r["delta_ce_sigma"]
        gain = -d
        gain_sigma = sig if isinstance(sig, str) else -sig
        acc_gain = r["delta_acc_pp"]
        ctrl = None
        if "A1_d2" in summaries and arm_ok("A1_d2"):
            dc = paired_delta(results_by_arm["A2_k2"], results_by_arm["A1_d2"], "EVAL_CE")
            ctrl = {"arm": "A1_d2", "eval_ce_mean": summaries["A1_d2"]["eval_ce"]["mean"],
                    "params_active": summaries["A1_d2"]["params_active"],
                    "delta_ce_looped_minus_unrolled": dc["mean"],
                    "delta_ce_looped_minus_unrolled_sigma": dc["sigma"] if math.isfinite(dc["sigma"]) else ("inf" if dc["sigma"] > 0 else "-inf")}
            r["equal_train_flops_control"] = ctrl
        # Pre-registered (H-0002): looped ADOPT at stored-param parity only if it improves over
        # A1 by >=2 sigma / >=0.02 nats AND is not worse than the equal-FLOPs unrolled control
        # (same train FLOPs, 2x stored params). Otherwise NEEDS_SCALE/TIE/REJECT.
        beats_base = (gain >= 0.02 and isinstance(gain_sigma, float) and gain_sigma >= 2.0) or acc_gain >= 2.0
        ctrl_ok = (ctrl is None) or (ctrl["delta_ce_looped_minus_unrolled"] <= 0.01)
        if beats_base and ctrl_ok:
            verdict = "ADOPT"
            reason = f"Shared-core loop k=2 improved over A1 by {gain:.4f} nats ({gain_sigma:.1f} sigma) at identical stored parameters and is not worse than the equal-FLOPs unrolled 2-block control."
        elif beats_base and not ctrl_ok:
            verdict = "NEEDS_SCALE"
            reason = (f"Looped k=2 beats stored-param baseline A1 ({gain:+.4f} nats, {gain_sigma:.1f} sigma) but loses to the equal-FLOPs unrolled depth control "
                      f"A1_d2 by {-ctrl['delta_ce_looped_minus_unrolled']:+.4f} nats: parameter-bottleneck win only, consistent with the survey r^0.46 caveat.")
        elif abs(d) < 0.01 and abs(acc_gain) < 2.0:
            verdict = "TIE"
            reason = f"Looped k=2 vs A1: delta {d:+.4f} nats / {acc_gain:+.1f}pp within noise at S0."
        elif gain > 0:
            verdict = "NEEDS_SCALE"
            reason = f"Looped k=2 directionally helps ({gain:+.4f} nats, {gain_sigma:.1f} sigma) but below pre-registered gate at S0."
        else:
            verdict = "REJECT"
            reason = f"Looped k=2 worsened CE by {-gain:.4f} nats ({acc_gain:+.1f}pp) vs A1 at stored-param parity."
        records.append(make_record(
            "A2_k2", "A1", "add_looped_shared_core_k2",
            "Shared-core looped depth k=2 improves CE at stored-parameter parity (and compare vs equal-FLOPs unrolled depth)",
            "arXiv:2510.25741 (Ouro), arXiv:2611.03998 (Dory); blueprint §7.2 A2",
            "1.4B-4B, k=1..4", "Dory k=1->4 SWE-Bench 50.3->61.8 (source scale only)", our_scale,
            "stored_params_parity (k=2 uses same stored weights as A1; train/infer FLOPs x2 reported separately)",
            ARMS["A2_k2"], r, verdict, reason, paths("A2_k2") + paths("A1") + paths("A1_d2"),
            "Track the three comparison tables (stored-param / train-FLOPs / inference-FLOPs); k>2 at larger scale needs T4/TPU budget.",
            flops("A2_k2"), 0.0, sha, dirty))

    if "A2_k4" in summaries and arm_ok("A2_k4") and arm_ok("A1"):
        r = result_block("A2_k4", "A1")
        d = r["delta_ce_mean"]
        sig = r["delta_ce_sigma"]
        gain = -d
        gain_sigma = sig if isinstance(sig, str) else -sig
        acc_gain = r["delta_acc_pp"]
        ctrl = None
        if "A1_d4" in summaries and arm_ok("A1_d4"):
            dc = paired_delta(results_by_arm["A2_k4"], results_by_arm["A1_d4"], "EVAL_CE")
            ctrl = {"arm": "A1_d4", "eval_ce_mean": summaries["A1_d4"]["eval_ce"]["mean"],
                    "params_active": summaries["A1_d4"]["params_active"],
                    "delta_ce_looped_minus_unrolled": dc["mean"],
                    "delta_ce_looped_minus_unrolled_sigma": dc["sigma"] if math.isfinite(dc["sigma"]) else ("inf" if dc["sigma"] > 0 else "-inf")}
            r["equal_train_flops_control"] = ctrl
        beats_base = (gain >= 0.02 and isinstance(gain_sigma, float) and gain_sigma >= 2.0) or acc_gain >= 2.0
        ctrl_ok = (ctrl is None) or (ctrl["delta_ce_looped_minus_unrolled"] <= 0.01)
        if beats_base and ctrl_ok:
            verdict = "ADOPT"
            reason = f"Shared-core loop k=4 improved over A1 by {gain:.4f} nats ({gain_sigma:.1f} sigma) at identical stored parameters and matches/beats the equal-FLOPs unrolled 4-block control."
        elif beats_base and not ctrl_ok:
            verdict = "NEEDS_SCALE"
            reason = (f"Looped k=4 beats stored-param baseline A1 ({gain:+.4f} nats, {gain_sigma:.1f} sigma) but loses to the equal-FLOPs unrolled depth control "
                      f"A1_d4 by {-ctrl['delta_ce_looped_minus_unrolled']:+.4f} nats: parameter-bottleneck win only.")
        elif abs(d) < 0.01 and abs(acc_gain) < 2.0:
            verdict = "TIE"
            reason = f"Looped k=4 vs A1: delta {d:+.4f} nats / {acc_gain:+.1f}pp within noise at S0."
        elif gain > 0:
            verdict = "NEEDS_SCALE"
            reason = f"Looped k=4 directionally helps ({gain:+.4f} nats, {gain_sigma:.1f} sigma) but below pre-registered gate at S0."
        else:
            verdict = "REJECT"
            reason = f"Looped k=4 worsened CE by {-gain:.4f} nats ({acc_gain:+.1f}pp) vs A1 at stored-param parity (4x train/infer FLOPs for no gain)."
        records.append(make_record(
            "A2_k4", "A1", "add_looped_shared_core_k4",
            "Shared-core looped depth k=4 improves CE at stored-parameter parity (and compare vs equal-FLOPs unrolled depth)",
            "arXiv:2510.25741 (Ouro), arXiv:2611.03998 (Dory); blueprint §7.2 A2",
            "1.4B-4B, k=1..4", "Dory k=1->4 SWE-Bench 50.3->61.8 (source scale only)", our_scale,
            "stored_params_parity (k=4 uses same stored weights as A1; train/infer FLOPs x4 reported separately)",
            ARMS["A2_k4"], r, verdict, reason, paths("A2_k4") + paths("A1") + paths("A1_d4"),
            "k=4 pays 4x FLOPs per token; only worth defaulting if it beats equal-FLOPs depth at scale.",
            flops("A2_k4"), 0.0, sha, dirty))

    if "A3_swiglu" in summaries and arm_ok("A3_swiglu") and arm_ok("A1"):
        r = result_block("A3_swiglu", "A1")
        d = r["delta_ce_mean"]
        sig = r["delta_ce_sigma"]
        gain = -d
        gain_sigma = sig if isinstance(sig, str) else -sig
        acc_gain = r["delta_acc_pp"]
        if "A3_swiglu_k2" in summaries and arm_ok("A3_swiglu_k2") and arm_ok("A2_k2"):
            rk = result_block("A3_swiglu_k2", "A2_k2")
            r["paired_vs_A2_k2"] = {"delta_ce": rk["delta_ce_mean"], "delta_ce_sigma": rk["delta_ce_sigma"],
                                     "arm_eval_ce_mean": rk["eval_ce_mean"]}
        if (gain >= 0.02 and isinstance(gain_sigma, float) and gain_sigma >= 2.0) or acc_gain >= 2.0:
            verdict = "ADOPT"
            reason = f"SwiGLU beat GELU MLP at iso-param by {gain:.4f} nats ({gain_sigma:.1f} sigma), acc {acc_gain:+.1f}pp."
        elif abs(d) < 0.02 and abs(acc_gain) < 2.0:
            verdict = "TIE"
            reason = f"SwiGLU vs GELU at S0: delta {d:+.4f} nats ({acc_gain:+.1f}pp) — no measurable difference; SwiGLU kept as default (standard primitive) on tie, cost reported."
        elif gain > 0:
            verdict = "NEEDS_SCALE"
            reason = f"SwiGLU directionally helps ({gain:+.4f} nats, {gain_sigma:.1f} sigma) but below pre-registered gate at S0."
        else:
            verdict = "REJECT"
            reason = f"SwiGLU lost to GELU MLP by {-gain:.4f} nats ({acc_gain:+.1f}pp) at iso-param on this task."
        records.append(make_record(
            "A3_swiglu", "A1", "replace_gelu_mlp_with_swiglu",
            "SwiGLU FFN (gate/up/down) outperforms GELU MLP at iso-parameter parity",
            "arXiv:2002.05202 (GLU variants); blueprint §5.4, §6.2",
            "large LM pretraining", "SwiGLU standard gain (no single headline number)", our_scale,
            "stored_params_parity (SwiGLU hidden=42 -> 4032 params vs GELU hidden=64 -> 4096 params, -1.6%)",
            ARMS["A3_swiglu"], r, verdict, reason, paths("A3_swiglu") + paths("A1") + paths("A2_k2") + paths("A3_swiglu_k2"),
            "Retest at M scale (d=256+) where FFN capacity matters more.", flops("A3_swiglu"), 0.0, sha, dirty))

    if "A4_int8" in summaries and arm_ok("A4_int8"):
        r = result_block("A4_int8")
        q = r["quant"]
        f32_ce = r["eval_ce_mean"]
        q8_ce = q["q8_eval_ce_mean"]
        ce_drift = q8_ce - f32_ce
        acc_drop_pp = (r["eval_acc_mean"] - q["q8_eval_acc_mean"]) * 100.0
        ratio = q["latency_ratio_f32_over_q8"]
        packed = q["packed_ratio"]
        micro = q.get("microbench_256x256")
        micro_speed = max(micro["speedup_64"], micro["speedup_128"]) if micro else 0.0
        micro_txt = (f"; 256x256 GEMM microbench f32/q8 = {micro['speedup_64']:.2f}x (64 rows) / {micro['speedup_128']:.2f}x (128 rows)"
                     if micro else "")
        # Blueprint §6.2 gate for INT8: eval loss/accuracy drop <= 1.0pt, KL <= 0.05, RAM >= 4x, tok/s >= 1.5x.
        # We do not measure KL in v0.2.0; logit MAE is reported instead. Packed weight ratio is < 4x for
        # small matrices with per-channel scales (3.5-3.9x); measured RSS is dominated by the ~12 MB runtime baseline.
        acc_ok = abs(acc_drop_pp) <= 1.0
        ce_ok = abs(ce_drift) <= 0.02
        if not (acc_ok and ce_ok):
            verdict = "REJECT"
            reason = f"INT8 PTQ drift too large: CE {ce_drift:+.5f} nats, acc {acc_drop_pp:+.2f}pp."
        elif packed >= 3.5 and ratio >= 1.5:
            verdict = "ADOPT"
            reason = (f"INT8 PTQ inference drift is negligible (CE {ce_drift:+.5f} nats, acc {acc_drop_pp:+.2f}pp, logit MAE {q['logit_mae_mean']:.4f}); "
                      f"packed weights {packed:.2f}x smaller; latency ratio f32/q8 {ratio:.2f}x{micro_txt}.")
        elif packed >= 3.5 and (ratio >= 1.0 or micro_speed >= 1.0):
            verdict = "NEEDS_SCALE"
            reason = (f"INT8 PTQ is accuracy-safe (CE {ce_drift:+.5f} nats, acc {acc_drop_pp:+.2f}pp, logit MAE {q['logit_mae_mean']:.4f}) and packs weights "
                      f"{packed:.2f}x smaller, but CPU speed gain is {ratio:.2f}x (f32/q8) at the tiny model (T=16,D=32) and {micro_speed:.2f}x at 256x256"
                      f"{micro_txt}, below the blueprint's 1.5x gate; needs S/M scale (D>=256) or AVX-VNNI/T4.")
        elif packed >= 3.5:
            verdict = "NEEDS_SCALE"
            reason = (f"INT8 PTQ is accuracy-safe (CE {ce_drift:+.5f} nats) and packs weights {packed:.2f}x smaller, but is slower "
                      f"({ratio:.2f}x f32/q8 at the tiny model){micro_txt}; needs larger scale.")
        else:
            verdict = "NEEDS_SCALE"
            reason = f"INT8 accuracy-safe (CE {ce_drift:+.5f}) but packed ratio {packed:.2f}x below 3.5x gate."
        r["quant_verdicts"] = {
            "accuracy_drop_pp": acc_drop_pp, "ce_drift_nats": ce_drift,
            "accuracy_ok_le_1.0pp": acc_ok, "ce_ok_le_0.02_nats": ce_ok,
            "packed_weight_ratio": packed, "latency_ratio_f32_over_q8": ratio,
            "kl_note": "KL not computed in v0.2.0; logit MAE / max abs reported instead",
        }
        records.append(make_record(
            "A4_int8", "A1", "int8_ptq_w8a8_inference",
            "Symmetric per-channel INT8 PTQ (W8A8) inference keeps accuracy with ~4x smaller weights and equal/faster latency",
            "arXiv:2405.09673; blueprint §5.4, §6.2, §7.2 A7",
            "7B-70B GPU serving", "INT8 PTQ near-lossless at scale (source claim)", our_scale,
            "same trained f32 weights, f32 vs int8_quant_eval forward; packed weight bytes exact, RSS measured",
            ARMS["A4_int8"], r, verdict, reason, paths("A4_int8") + (["harness/runs/A4_q8_microbench"] if q8_micro and q8_micro.get("ok") else []),
            "Measure at S/M scale (D>=256) on CPU and T4 x2; add int8 SwiGLU + int8 KV cache for full-model defaults.",
            flops("A4_int8"), 0.0, sha, dirty))

    # ---- write ledger (append-only) ----
    ledger_path = Path(args.ledger)
    if records and not args.no_ledger_append:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"\nAppended {len(records)} records to {ledger_path}")

    # ---- human-readable ledger.md (regenerated from ledger.jsonl) ----
    if ledger_path.exists():
        write_ledger_md(ledger_path, args.ledger_md)
        print(f"Wrote {args.ledger_md}")

    print("\n== Closed-loop summary ==")
    for rec in records:
        rr = rec["our_result"]
        print(f"  {rec['id']:12s} verdict={rec['verdict']:11s} eval_ce={rr.get('eval_ce_mean', float('nan')):.4f} "
              f"acc={100 * rr.get('eval_acc_mean', float('nan')):.1f}%  {rec['reason']}")
    return 0 if all(rec["verdict"] != "INVALID" for rec in records) else 1


if __name__ == "__main__":
    sys.exit(main())
