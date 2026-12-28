#!/usr/bin/env python3
"""Kerna v0.6.0 5-seed paired ablation: Kerna-Arch v5 GDN hybrid vs v4_loop4_LS.

Arm V5_gdn = the 3:1 GDN : full-attention hybrid of examples/kerna_arch_v5_gdn.krn:
  Engram (1024x16) prelude -> 3 x Gated DeltaNet blocks (fused gdn_scan,
  per-head RMSNorm, write/decay gates) + 1 x full RoPE attention block,
  LayerScale(0.1) on all 8 residual branches, SwiGLU(d=64, d_ff=128).
  D=64, H=4 (dh=16), T=16, V=8, 167,952 dense + 16,384 Engram table params.

Pair arm V4_loop4_LS (rerun under the same v0.6.0 runtime/window for fairness):
  Engram + SwiGLU(42) + shared core looped k=4 + LayerScale(0.1), D=32,
  9,200 dense + 16,384 table params (the v0.4.0 champion core).

Protocol (identical to harness/arch_v4.py):
  task mix_induction (T=16, V=8), 1200 AdamW steps, lr 0.006, beta1 0.9,
  beta2 0.999, eps 1e-8, wd 0.01; seeds [101,202,303,404,505]; per-seed
  init stream rand(seed*17 + offset); train stream 1000 + (seed % 1000)*50 + step;
  8 fixed held-out eval sequences (seeds 70001..70008).

V5 init offsets reproduce examples/kerna_arch_v5_gdn.krn exactly for seed 101.
Outputs harness/arch_v5_results.json and appends one truthful verdict record to
harness/ledger.jsonl (ADOPT / TIE / REJECT / NEEDS_SCALE).

Usage:
  python3 harness/arch_v5.py [--seeds 101,202,303,404,505] [--steps 1200]
                             [--threads 4] [--cc zig]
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

# ---- V5 geometry ----
D = 64; H = 4; DH = 16; FF = 128; T = 16; V = 8
ETAB_ROWS = 1024; ETAB_DIM = 16
GDN_BLOCKS = [0, 1, 2]
ATTN_BLOCK = 3

V4_CFG = dict(k=4, shared=True, eng=True, mlp="swiglu", q8=False, swiglu_hidden=42,
              layerscale=0.1, engram_rows=1024, lr=0.006, task=TASK)

# Parameter ordering for the @grad annotation (identical to the example).
V5_PARAMS = ["emb", "etable", "egate", "ewE", "whead"]
for _b in GDN_BLOCKS:
    for _nm in ("wq", "wk", "wv", "wbg", "wag", "wo", "wg", "wu", "w2", "lso", "lsf"):
        V5_PARAMS.append(f"{_nm}{_b}")
for _nm in ("wq", "wk", "wv", "wo", "wg", "wu", "w2", "lso", "lsf"):
    V5_PARAMS.append(f"{_nm}{ATTN_BLOCK}")

# init scale per param name (matches the example)
def v5_init_scale(name):
    if name == "egate":
        return 0.0            # zeros()
    if name.startswith("lso") or name.startswith("lsf"):
        return -0.1           # full(0.1) LayerScale init
    if name == "emb":
        return 0.9
    if name == "etable":
        return 0.05
    if name == "ewE":
        return 0.1
    return 0.15

# rand seed offsets reproducing the example at seed=101 (seed*17=1717):
# emb 4718, etable 4719, ewE 4721, whead 4722, then 5001..5034 in the example's
# per-block init order (wq, wk, wv, wo, wbg, wag, wg, wu, w2).
V5_OFFSETS = {"emb": 3001, "etable": 3002, "egate": 0, "ewE": 3004, "whead": 3005}
_seq = 3284
_init_order = []
for _b in GDN_BLOCKS:
    for _nm in ("wq", "wk", "wv", "wo", "wbg", "wag", "wg", "wu", "w2"):
        _init_order.append(f"{_nm}{_b}")
for _nm in ("wq", "wk", "wv", "wo", "wg", "wu", "w2"):
    _init_order.append(f"{_nm}{ATTN_BLOCK}")
for _p in _init_order:
    V5_OFFSETS[_p] = _seq
    _seq += 1
for _p in V5_PARAMS:
    if _p not in V5_OFFSETS:
        V5_OFFSETS[_p] = 0


def v5_sig_param(name):
    if name == "emb": return f"Tensor<f32, [{V}, {D}]>"
    if name == "etable": return f"Tensor<f32, [{ETAB_ROWS}, {ETAB_DIM}]>"
    if name == "egate": return f"Tensor<f32, [{ETAB_DIM}]>"
    if name == "ewE": return f"Tensor<f32, [{ETAB_DIM}, {D}]>"
    if name == "whead": return f"Tensor<f32, [{D}, {V}]>"
    if name.startswith("wbg") or name.startswith("wag"):
        return f"Tensor<f32, [{D}, {H}]>"
    if name.startswith("wg") or name.startswith("wu"):
        return f"Tensor<f32, [{D}, {FF}]>"
    if name.startswith("w2"):
        return f"Tensor<f32, [{FF}, {D}]>"
    if name.startswith("lso") or name.startswith("lsf"):
        return f"Tensor<f32, [1, {D}]>"
    return f"Tensor<f32, [{D}, {D}]>"


def v5_param_count_active():
    total = 0
    for p in V5_PARAMS:
        if p == "etable":
            continue
        s = v5_sig_param(p)
        dims = s[s.index("[") + 1:s.index("]")].split(",")
        n = 1
        for d in dims:
            n *= int(d.strip())
        total += n
    return total


def v5_forward_macs():
    macs = T * V * D                      # xoh @ emb
    macs += T * ETAB_DIM * D              # engram projection ewE
    for _ in GDN_BLOCKS:
        macs += 4 * T * D * D             # q, k, v, o projections
        macs += 2 * T * D * H             # write/decay gate projections
        macs += 3 * T * H * DH * DH       # gdn_scan: pred + update + readout
        macs += 2 * T * D * FF + T * FF * D  # SwiGLU (wg, wu, w2)
    macs += 4 * T * D * D                 # attn q, k, v, o projections
    macs += 2 * T * T * D                 # qk^T + pv
    macs += 2 * T * D * FF + T * FF * D   # SwiGLU
    macs += T * D * V                     # lm head
    return macs


def v5_kv_bytes(Tlen):
    gdn = 3 * H * DH * DH * 4
    attn = 2 * Tlen * D * 4
    full4 = 4 * attn
    return {"T": Tlen, "gdn_3layers_bytes": gdn, "attn_1layer_bytes": attn,
            "hybrid_total_bytes": gdn + attn, "full4_attn_bytes": full4,
            "saved_vs_full4_pct": round((1.0 - (gdn + attn) / full4) * 100.0, 2)}


def v5_body_lines():
    L = []
    L.append("    let x0 = matmul(xoh, emb);")
    L.append("    let ee = engram_lookup(ids, etable, egate);")
    L.append("    let ep = matmul(ee, ewE);")
    L.append("    let h0 = add(x0, ep);")
    prev = "h0"
    for b in GDN_BLOCKS:
        nxt = f"h{b + 1}"
        L.append(f"    // ---- block {b}: GDN (fused gdn_scan, 3:1 hybrid) ----")
        L.append(f"    let n{b} = rmsnorm({prev});")
        L.append(f"    let q{b} = matmul(n{b}, wq{b});")
        L.append(f"    let k{b} = matmul(n{b}, wk{b});")
        L.append(f"    let v{b} = matmul(n{b}, wv{b});")
        L.append(f"    let bg{b} = matmul(n{b}, wbg{b});")
        L.append(f"    let ag{b} = matmul(n{b}, wag{b});")
        L.append(f"    let o{b} = gdn_scan(q{b}, k{b}, v{b}, bg{b}, ag{b});")
        L.append(f"    let a{b} = add(mul(matmul(o{b}, wo{b}), lso{b}), {prev});")
        L.append(f"    let m{b} = rmsnorm(a{b});")
        L.append(f"    let u{b} = swiglu(m{b}, wg{b}, wu{b});")
        L.append(f"    let f{b} = matmul(u{b}, w2{b});")
        L.append(f"    let {nxt} = add(a{b}, mul(f{b}, lsf{b}));")
        prev = nxt
    b = ATTN_BLOCK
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
    L.append(f"    let h{b + 1} = add(a{b}, mul(f{b}, lsf{b}));")
    L.append(f"    let hz = rmsnorm(h{b + 1});")
    L.append("    let logits = matmul(hz, whead);")
    return L


def generate_v5_source(seed, steps, arm_name="V5_gdn"):
    train_seed_base = cl.TRAIN_BASE + (seed % 1000) * 50
    body = v5_body_lines()
    sig = [
        f"    emb: Tensor<f32, [{V}, {D}]>",
        f"    etable: Tensor<f32, [{ETAB_ROWS}, {ETAB_DIM}]>",
        f"    egate: Tensor<f32, [{ETAB_DIM}]>",
        f"    ewE: Tensor<f32, [{ETAB_DIM}, {D}]>",
        f"    whead: Tensor<f32, [{D}, {V}]>",
    ]
    for b in GDN_BLOCKS:
        for nm in ("wq", "wk", "wv"):
            sig.append(f"    {nm}{b}: Tensor<f32, [{D}, {D}]>")
        sig.append(f"    wbg{b}: Tensor<f32, [{D}, {H}]>")
        sig.append(f"    wag{b}: Tensor<f32, [{D}, {H}]>")
        sig.append(f"    wo{b}: Tensor<f32, [{D}, {D}]>")
        sig.append(f"    wg{b}: Tensor<f32, [{D}, {FF}]>")
        sig.append(f"    wu{b}: Tensor<f32, [{D}, {FF}]>")
        sig.append(f"    w2{b}: Tensor<f32, [{FF}, {D}]>")
        sig.append(f"    lso{b}: Tensor<f32, [1, {D}]>")
        sig.append(f"    lsf{b}: Tensor<f32, [1, {D}]>")
    for nm in ("wq", "wk", "wv", "wo"):
        sig.append(f"    {nm}{ATTN_BLOCK}: Tensor<f32, [{D}, {D}]>")
    for nm in ("wg", "wu"):
        sig.append(f"    {nm}{ATTN_BLOCK}: Tensor<f32, [{D}, {FF}]>")
    sig.append(f"    w2{ATTN_BLOCK}: Tensor<f32, [{FF}, {D}]>")
    sig.append(f"    lso{ATTN_BLOCK}: Tensor<f32, [1, {D}]>")
    sig.append(f"    lsf{ATTN_BLOCK}: Tensor<f32, [1, {D}]>")

    out = []
    out.append(f"// Auto-generated by harness/arch_v5.py -- arm={arm_name} seed={seed} steps={steps}")
    out.append("// Kerna-Arch v5: 3 GDN blocks (fused gdn_scan) + 1 RoPE attention block, Engram, SwiGLU, LayerScale(0.1)")
    out.append("// License: AGPL-3.0-only + additional 'No Anthropic' notice (see LICENSE / NOTICE.md).")
    out.append("")
    out.append("fn make_batch(seed: i32, ids: Tensor<f32, [16]>, xoh: Tensor<f32, [16, 8]>, tgt: Tensor<f32, [16, 8]>) {")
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
    out.append(f"@grad({', '.join(V5_PARAMS)})")
    out.append("fn model_loss(ids: Tensor<f32, [16]>,")
    out.append("    xoh: Tensor<f32, [16, 8]>,")
    out.append("    tgt: Tensor<f32, [16, 8]>,")
    out.append(",\n".join(sig) + ") -> Tensor<f32, [1]> {")
    out.extend(body)
    out.append("    let loss = cross_entropy(logits, tgt);")
    out.append("    return loss;")
    out.append("}")
    out.append("")
    out.append("fn forward_logits(ids: Tensor<f32, [16]>,")
    out.append("    xoh: Tensor<f32, [16, 8]>,")
    out.append(",\n".join(sig) + ") -> Tensor<f32, [16, 8]> {")
    out.extend(body)
    out.append("    return logits;")
    out.append("}")
    out.append("")
    out.append("fn main() -> i32 {")
    out.append("    let lr: f32 = 0.006;")
    out.append("    let beta1: f32 = 0.9;")
    out.append("    let beta2: f32 = 0.999;")
    out.append("    let eps: f32 = 0.00000001;")
    out.append("    let wd: f32 = 0.01;")
    decl_order = ["emb", "etable", "egate", "ewE", "whead"]
    for b in GDN_BLOCKS:
        for nm in ("wq", "wk", "wv", "wo", "wbg", "wag", "wg", "wu", "w2", "lso", "lsf"):
            decl_order.append(f"{nm}{b}")
    for nm in ("wq", "wk", "wv", "wo", "wg", "wu", "w2", "lso", "lsf"):
        decl_order.append(f"{nm}{ATTN_BLOCK}")
    for p in decl_order:
        sc = v5_init_scale(p)
        decl = f"    let {p}: {v5_sig_param(p)} ="
        if sc == 0.0:
            out.append(f"{decl} zeros();")
        elif sc < 0.0:
            out.append(f"{decl} full({-sc:.9g});")
        else:
            s = seed * 17 + V5_OFFSETS[p]
            out.append(f"{decl} rand({s}, {sc:.9g});")
    fwd_args = ", ".join(["ids", "xoh"] + V5_PARAMS)
    grad_args = ", ".join(["ids", "xoh", "tgt"] + V5_PARAMS)
    adamw_calls = "\n".join(
        f"                adamw({p}, g.d_{p}, lr, beta1, beta2, eps, wd, step);" for p in V5_PARAMS)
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

    let gdn_state_3 = 3.0 * 4.0 * 16.0 * 16.0 * 4.0;
    let attn_kv_16 = 2.0 * 16.0 * 64.0 * 4.0;
    let attn_kv_512 = 2.0 * 512.0 * 64.0 * 4.0;
    let full4_16 = 4.0 * attn_kv_16;
    let full4_512 = 4.0 * attn_kv_512;
    let hybrid_16 = gdn_state_3 + attn_kv_16;
    let hybrid_512 = gdn_state_3 + attn_kv_512;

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
    println("KV_GDN_3LAYER_BYTES=", gdn_state_3);
    println("KV_HYBRID_T16_BYTES=", hybrid_16);
    println("KV_FULL4_T16_BYTES=", full4_16);
    println("KV_SAVED_T16_PCT=", (1.0 - hybrid_16 / full4_16) * 100.0);
    println("KV_HYBRID_T512_BYTES=", hybrid_512);
    println("KV_FULL4_T512_BYTES=", full4_512);
    println("KV_SAVED_T512_PCT=", (1.0 - hybrid_512 / full4_512) * 100.0);
    println("SINK=", sink);
    return 0;
}}
""")
    return "\n".join(out)


def run_one_v5(arm_name, seed, steps, runs_dir, cc, threads):
    run_id = f"{arm_name}_s{seed}"
    rdir = runs_dir / run_id
    rdir.mkdir(parents=True, exist_ok=True)
    src = generate_v5_source(seed, steps, arm_name)
    src_path = rdir / "model.krn"
    src_path.write_text(src, encoding="utf-8")
    bin_path = rdir / "model.bin"
    env = dict(os.environ)
    env["KERNA_THREADS"] = str(threads)
    cmd = [KERNAC, "build", str(src_path), "-o", str(bin_path)]
    if cc:
        cmd += ["--cc", cc]
    b_rc, b_out, b_err, b_wall, _ = cl.wait4_run(cmd, env=env, timeout=240)
    if b_rc != 0:
        (rdir / "build_error.txt").write_text(b_out + "\n" + b_err, encoding="utf-8")
        return {"ok": False, "error": "build failed", "detail": (b_err or b_out)[-2000:], "run_id": run_id}
    rc, out, err, wall_s, rss_mb = cl.wait4_run([str(bin_path)], env=env, timeout=300)
    (rdir / "stdout.txt").write_text(out, encoding="utf-8")
    (rdir / "stderr.txt").write_text(err, encoding="utf-8")
    kv = cl.parse_kv(out)
    cc_name = Path(cc).name if cc else os.environ.get("KERNAC_CC", "auto")
    cfg = {"arch": "kerna_arch_v5_gdn", "gdn_blocks": 3, "attn_blocks": 1, "D": D, "H": H,
           "dh": DH, "swiglu_hidden": FF, "layerscale": 0.1, "engram_rows": ETAB_ROWS,
           "lr": 0.006, "q8": False, "task": TASK}
    meta = {
        "run_id": run_id, "arm": arm_name, "config": cfg, "seed": seed, "steps": steps,
        "kernac_build_cmd": ["build", "model.krn", "-o", "model.bin"] + (["--cc", cc_name] if cc else []),
        "threads": threads,
        "source_sha256": hashlib.sha256(src.encode()).hexdigest(),
        "task": {"name": TASK, "T": T, "V": V, "eval_seeds": cl.EVAL_SEEDS},
        "hardware": {"cpu": platform.processor() or "x86_64", "logical_cpus": os.cpu_count(),
                     "platform": platform.platform()},
        "cc": cc_name, "built_at": datetime.now(timezone.utc).isoformat(),
        "build_wall_s": b_wall, "run_wall_s": wall_s, "peak_rss_mb": rss_mb, "returncode": rc,
        "params_active": v5_param_count_active(),
        "params_inactive_table": ETAB_ROWS * ETAB_DIM,
        "train_macs_per_step": v5_forward_macs() * 3,
        "infer_macs_per_seq": v5_forward_macs(),
        "kv_bytes": {"T16": v5_kv_bytes(16), "T512": v5_kv_bytes(512)},
    }
    (rdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (rdir / "metrics.json").write_text(json.dumps({"kv": kv}, indent=2), encoding="utf-8")
    ok = rc == 0 and kv.get("WATCHDOG_BAD", 1) == 0 and "EVAL_CE" in kv and math.isfinite(kv.get("EVAL_CE", float("nan")))
    return {"ok": ok, "run_id": run_id, "dir": str(rdir), "kv": kv, "meta": meta,
            "wall_s": wall_s, "rss_mb": rss_mb, "src_path": str(src_path), "bin_path": str(bin_path)}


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


def summarize_v5(rows):
    ok = [r for r in rows if r.get("ok")]
    kvs = [r["kv"] for r in ok]
    return {
        "n_seeds": len(ok),
        "seeds": [r["meta"]["seed"] for r in ok],
        "all_valid": len(ok) == len(rows),
        "per_seed_eval_ce": [kv.get("EVAL_CE") for kv in kvs],
        "per_seed_eval_acc": [kv.get("EVAL_ACC") for kv in kvs],
        "per_seed_ms_per_step": [kv.get("MS_PER_STEP") for kv in kvs],
        "eval_ce_mean": mean([kv.get("EVAL_CE") for kv in kvs]),
        "eval_ce_std": std([kv.get("EVAL_CE") for kv in kvs]),
        "eval_acc_mean": mean([kv.get("EVAL_ACC") for kv in kvs]),
        "eval_acc_std": std([kv.get("EVAL_ACC") for kv in kvs]),
        "init_ce_mean": mean([kv.get("INIT_CE") for kv in kvs]),
        "train_ce_mean": mean([kv.get("TRAIN_CE_MEAN") for kv in kvs]),
        "ms_per_step_mean": mean([kv.get("MS_PER_STEP") for kv in kvs]),
        "infer_us_mean": mean([kv.get("F32_INFER_US") for kv in kvs]),
        "arena_peak_bytes_mean": mean([kv.get("ARENA_PEAK_BYTES") for kv in kvs]),
        "max_weight_abs_mean": mean([kv.get("MAX_WEIGHT_ABS") for kv in kvs]),
        "params_active": v5_param_count_active(),
        "params_inactive_table": ETAB_ROWS * ETAB_DIM,
        "table_bytes": ETAB_ROWS * ETAB_DIM * 4,
        "train_macs_per_step": v5_forward_macs() * 3,
        "infer_macs_per_seq": v5_forward_macs(),
        "run_wall_s_mean": mean([r["wall_s"] for r in ok]),
        "kv_bytes": {"T16": v5_kv_bytes(16), "T512": v5_kv_bytes(512)},
    }


def _rel(p):
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def main():
    ap = argparse.ArgumentParser(description="Kerna v0.6.0 5-seed paired ablation: V5_gdn vs V4_loop4_LS")
    ap.add_argument("--seeds", default="101,202,303,404,505")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--runs-dir", default=str(HARNESS / "runs"))
    ap.add_argument("--out", default=str(HARNESS / "arch_v5_results.json"))
    ap.add_argument("--ledger", default=str(HARNESS / "ledger.jsonl"))
    ap.add_argument("--ledger-md", default=str(HARNESS / "ledger.md"))
    ap.add_argument("--no-ledger-append", action="store_true")
    args = ap.parse_args()

    cc = cl.find_compiler(args.cc)
    if cc is None:
        print("ERROR: no C compiler found", file=sys.stderr)
        return 2
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    sha, dirty = cl.git_info()

    print(f"== Kerna v0.6.0 paired ablation: V5_gdn vs V4_loop4_LS | task={TASK} steps={args.steps} seeds={seeds} ==")
    # --- V5_gdn ---
    rows_v5 = []
    for seed in seeds:
        t0 = time.perf_counter()
        r = run_one_v5("V5_gdn", seed, args.steps, runs_dir, cc, args.threads)
        rows_v5.append(r)
        kv = r.get("kv", {}) if r.get("ok") else {}
        print(f"  V5_gdn      seed={seed} ok={r.get('ok')} CE={kv.get('EVAL_CE', float('nan')):.4f} "
              f"acc={kv.get('EVAL_ACC', float('nan')):.3f} ms/step={kv.get('MS_PER_STEP', float('nan')):.3f} "
              f"({time.perf_counter() - t0:.1f}s)")
    sum_v5 = summarize_v5(rows_v5)
    sum_v5["config"] = {"arch": "kerna_arch_v5_gdn", "gdn_blocks": 3, "attn_blocks": 1, "D": D, "H": H,
                        "dh": DH, "swiglu_hidden": FF, "layerscale": 0.1, "engram_rows": ETAB_ROWS,
                        "lr": 0.006, "q8": False, "task": TASK}
    sum_v5["run_paths"] = [_rel(r["dir"]) for r in rows_v5 if r.get("dir")]

    # --- V4_loop4_LS rerun under v0.6.0 in the same window ---
    rows_v4 = []
    cfg4 = dict(V4_CFG)
    cfg4["title"] = "V4 champion core rerun under v0.6.0: Engram + SwiGLU(42) + looped k=4 + LayerScale(0.1)"
    for seed in seeds:
        t0 = time.perf_counter()
        r = cl.run_one("V4_loop4_LS_v060", cfg4, seed, args.steps, runs_dir, cc, args.threads)
        rows_v4.append(r)
        kv = r.get("kv", {}) if r.get("ok") else {}
        print(f"  V4_loop4_LS seed={seed} ok={r.get('ok')} CE={kv.get('EVAL_CE', float('nan')):.4f} "
              f"acc={kv.get('EVAL_ACC', float('nan')):.3f} ms/step={kv.get('MS_PER_STEP', float('nan')):.3f} "
              f"({time.perf_counter() - t0:.1f}s)")
    def agg_mean(rr, key):
        return mean([r["kv"].get(key) for r in rr if r.get("ok") and key in r["kv"]])
    def agg_std(rr, key):
        return std([r["kv"].get(key) for r in rr if r.get("ok") and key in r["kv"]])
    sum_v4 = {
        "n_seeds": sum(1 for r in rows_v4 if r.get("ok")),
        "seeds": [r["meta"]["seed"] for r in rows_v4 if r.get("ok")],
        "all_valid": all(r.get("ok") for r in rows_v4),
        "per_seed_eval_ce": [r["kv"].get("EVAL_CE") for r in rows_v4 if r.get("ok")],
        "per_seed_eval_acc": [r["kv"].get("EVAL_ACC") for r in rows_v4 if r.get("ok")],
        "per_seed_ms_per_step": [r["kv"].get("MS_PER_STEP") for r in rows_v4 if r.get("ok")],
        "eval_ce_mean": agg_mean(rows_v4, "EVAL_CE"),
        "eval_ce_std": agg_std(rows_v4, "EVAL_CE"),
        "eval_acc_mean": agg_mean(rows_v4, "EVAL_ACC"),
        "eval_acc_std": agg_std(rows_v4, "EVAL_ACC"),
        "init_ce_mean": agg_mean(rows_v4, "INIT_CE"),
        "train_ce_mean": agg_mean(rows_v4, "TRAIN_CE_MEAN"),
        "ms_per_step_mean": agg_mean(rows_v4, "MS_PER_STEP"),
        "infer_us_mean": agg_mean(rows_v4, "F32_INFER_US"),
        "arena_peak_bytes_mean": agg_mean(rows_v4, "ARENA_PEAK_BYTES"),
        "max_weight_abs_mean": agg_mean(rows_v4, "MAX_WEIGHT_ABS"),
        "params_active": cl.param_count_active(cfg4),
        "params_inactive_table": cl.param_count_inactive(cfg4),
        "table_bytes": cl.param_count_inactive(cfg4) * 4,
        "train_macs_per_step": cl.forward_macs(cfg4) * 3,
        "infer_macs_per_seq": cl.forward_macs(cfg4),
        "run_wall_s_mean": mean([r["wall_s"] for r in rows_v4 if r.get("ok")]),
        "config": cfg4,
        "run_paths": [_rel(r["dir"]) for r in rows_v4 if r.get("dir")],
        "kv_bytes": {
            "note": "v4_loop4_LS is full RoPE attention (no linear-attention state); one attention layer "
                    "K/V cache = 2*T*D*4: T=16 -> 8,192 B (D=32), T=512 -> 262,144 B (D=32). It is looped k=4.",
            "T16_1layer_attn_bytes": 2 * 16 * 32 * 4,
            "T512_1layer_attn_bytes": 2 * 512 * 32 * 4,
            "T16_4_iter_attn_bytes": 4 * 2 * 16 * 32 * 4,
            "T512_4_iter_attn_bytes": 4 * 2 * 512 * 32 * 4,
            "gdn_state_per_layer_bytes": 0,
        },
    }

    pce = paired_delta(sum_v5["per_seed_eval_ce"], sum_v4["per_seed_eval_ce"])
    pce["arm_ce_mean"] = mean(sum_v5["per_seed_eval_ce"])
    pce["base_ce_mean"] = mean(sum_v4["per_seed_eval_ce"])
    pce["arm_acc_mean"] = sum_v5["eval_acc_mean"]
    pce["base_acc_mean"] = sum_v4["eval_acc_mean"]
    pce["acc_delta_pp"] = (sum_v5["eval_acc_mean"] - sum_v4["eval_acc_mean"]) * 100.0
    pms = paired_delta(sum_v5["per_seed_ms_per_step"], sum_v4["per_seed_ms_per_step"])
    pms["arm_ms_mean"] = sum_v5["ms_per_step_mean"]
    pms["base_ms_mean"] = sum_v4["ms_per_step_mean"]
    pms["ratio_arm_over_base"] = sum_v5["ms_per_step_mean"] / sum_v4["ms_per_step_mean"]

    # pre-registered gate (same as arch_v4): CE gain <= -0.02 nats AND <= -2 sigma, or acc gain >= +2pp
    ce_win = (pce["mean"] <= -0.02 and pce["sigma"] <= -2.0)
    acc_win = pce["acc_delta_pp"] >= 2.0
    ce_lose = (pce["mean"] >= 0.02 and pce["sigma"] >= 2.0)
    acc_lose = pce["acc_delta_pp"] <= -2.0
    param_ratio = sum_v5["params_active"] / sum_v4["params_active"]
    mac_ratio = sum_v5["train_macs_per_step"] / sum_v4["train_macs_per_step"]
    caveat = (f"V5_gdn is NOT iso-param/iso-compute: {sum_v5['params_active']:,} vs "
              f"{sum_v4['params_active']:,} dense params ({param_ratio:.1f}x) and "
              f"{sum_v5['train_macs_per_step']:,} vs {sum_v4['train_macs_per_step']:,} train MACs/step "
              f"({mac_ratio:.2f}x).")
    if (ce_win or acc_win) and not (ce_lose or acc_lose):
        verdict = "NEEDS_SCALE"
        next_action = ("Gain is confounded with ~18x params / ~5x MACs: run a compute-matched control "
                       "(v5 shrunk to v4 param/MAC budget, or v4 widened to v5 budget) before adopting")
    elif ce_lose or acc_lose:
        verdict = "REJECT"
        next_action = "Keep v4_loop4_LS as the S0-tiny champion; GDN hybrid is worse on CE/acc at this budget"
    else:
        verdict = "TIE"
        next_action = "No significant CE/acc separation at this budget; report KV state profile only"
    reason = (
        f"V5_gdn (3 GDN + 1 RoPE attention, D=64, Engram+SwiGLU+LayerScale) vs V4_loop4_LS (looped k=4, D=32) "
        f"on mix_induction, 5 paired seeds, {args.steps} steps: CE {pce['base_ce_mean']:.4f} -> "
        f"{pce['arm_ce_mean']:.4f} (delta {pce['mean']:+.4f} nats, {pce['sigma']:+.2f} paired sigma), "
        f"acc {pce['base_acc_mean']*100:.1f}% -> {pce['arm_acc_mean']*100:.1f}% ({pce['acc_delta_pp']:+.1f}pp); "
        f"ms/step {pms['base_ms_mean']:.3f} vs {pms['arm_ms_mean']:.3f} ({pms['ratio_arm_over_base']:.2f}x). "
        f"{caveat} "
        f"Analytic KV at T=16/T=512: V5 hybrid 20,480 B (-37.5% vs 4 full-attn layers) / 274,432 B (-73.8%); "
        f"V4 one full-attn layer K/V 8,192 B (T=16) / 262,144 B (T=512) (D=32, looped k=4, no linear state). "
        f"Gate: CE gain <= -0.02 nats & <= -2 sigma or acc gain >= +2pp -> {'PASS' if (ce_win or acc_win) else 'FAIL'}; "
        f"verdict {verdict}."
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
        "arms": {"V5_gdn": sum_v5, "V4_loop4_LS": sum_v4},
        "paired": {"V5_gdn_minus_V4_loop4_LS_ce": pce,
                   "V5_gdn_minus_V4_loop4_LS_ms_per_step": pms},
        "verdict": verdict, "reason": reason,
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")
    print("== summary ==")
    for aid, r in out["arms"].items():
        print(f"  {aid:16s} CE={r['eval_ce_mean']:.4f}+/-{r['eval_ce_std']:.4f} "
              f"acc={r['eval_acc_mean']*100:.1f}% ms/step={r['ms_per_step_mean']:.3f} "
              f"params={r['params_active']} train_MACs={r['train_macs_per_step']}")
    print(f"  paired CE delta: {pce['mean']:+.4f} nats ({pce['sigma']:+.2f} sigma), acc {pce['acc_delta_pp']:+.1f}pp")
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
            **{k: sum_v5[k] for k in ("eval_ce_mean", "eval_ce_std", "eval_acc_mean", "eval_acc_std",
                                      "init_ce_mean", "train_ce_mean", "n_seeds", "per_seed_eval_ce",
                                      "per_seed_eval_acc", "per_seed_ms_per_step", "params_active",
                                      "params_inactive_table", "table_bytes", "train_macs_per_step",
                                      "infer_macs_per_seq", "ms_per_step_mean", "infer_us_mean",
                                      "run_wall_s_mean", "arena_peak_bytes_mean", "max_weight_abs_mean",
                                      "all_valid", "kv_bytes")},
            "v4_loop4_LS_rerun_v060": {k: sum_v4[k] for k in (
                "eval_ce_mean", "eval_ce_std", "eval_acc_mean", "eval_acc_std", "per_seed_eval_ce",
                "per_seed_eval_acc", "per_seed_ms_per_step", "ms_per_step_mean", "infer_us_mean",
                "params_active", "params_inactive_table", "table_bytes", "train_macs_per_step",
                "infer_macs_per_seq", "kv_bytes")},
        }
        rec = cl.make_record(
            "V5_gdn", "V4_loop4_LS", "gdn_3to1_hybrid_attention",
            "3:1 Gated-DeltaNet:RoPE-attention hybrid (D=64) vs looped-k4 full attention (D=32) on mix_induction",
            "Kerna v0.6.0 arch_v5.py (5-seed paired ablation, mix_induction task)",
            "n/a", "n/a", our_scale,
            f"paired on identical seeds {seeds}; both arms rerun under v0.6.0 runtime in the same window",
            {"arch": "kerna_arch_v5_gdn", "v5": sum_v5["config"], "v4_rerun": "V4_loop4_LS (D=32, k=4 shared)",
             "task": TASK, "title": "V5_gdn 3:1 GDN hybrid vs V4_loop4_LS"},
            our_result, verdict, reason, sum_v5["run_paths"], next_action,
            float(sum_v5["train_macs_per_step"] * 2 * args.steps * len(seeds)), 0.0, sha, dirty,
            extra={"paired_vs_V4_loop4_LS": pce, "paired_ms_per_step": pms, "task": TASK,
                   "v4_rerun_run_paths": sum_v4["run_paths"],
                   "kv_bytes_comparison": {"v5": sum_v5["kv_bytes"], "v4": sum_v4["kv_bytes"]},
                   "confounded_scale": {"params_ratio": param_ratio, "train_macs_ratio": mac_ratio}})
        with Path(args.ledger).open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if Path(args.ledger).exists():
            cl.write_ledger_md(args.ledger, args.ledger_md)
            print(f"appended ledger record V5_gdn; rewrote {args.ledger_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
