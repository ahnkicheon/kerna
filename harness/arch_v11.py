#!/usr/bin/env python3
"""Kerna v1.1.0 benchmark model: 4-layer causal multi-head / GQA transformer.

All attention blocks use the v1.1.0 fused tiled flash_attn_rope with
causal=1 and an explicit query head count hq:

  MHA_4to4 : hq=4, hkv=4, dh=16  (k/v width 64)  - baseline MHA causal flash
  GQA_4to2 : hq=4, hkv=2, dh=16  (k/v width 32)  - 50% KV cache vs MHA
  GQA_8to2 : hq=8, hkv=2, dh=8   (k/v width 16)  - 75% KV cache vs MHA

Shared backbone (same as harness/arch_v6.py ATTN4, D=64, 4 distinct layers,
SwiGLU FF=128, LayerScale(0.1), Engram 1024x16 prelude, seed-101 init stream):
only the k/v projection width and the flash head layout differ across arms, so
the arms are the same architecture family with MHA vs GQA k/v sharing.

Latency model (mode="lat"): T-generic random-token batches, 5 warmup + lat_steps
measured forward+backward+AdamW steps, 200 forward-only inference reps.
Prints LAT_T, LAT_STEPS_DONE, LAT_TRAIN_MS, LAT_F32_INFER_US, WATCHDOG_BAD,
ARENA_PEAK_BYTES, ARENA_CAP_BYTES, KV_LAYER_BYTES, KV_TOTAL_BYTES,
KV_MHA_BYTES, KV_SAVED_PCT, SINK.
"""

import math
from pathlib import Path

import closed_loop as cl

D = 64
FF = 128
V = 8
ETAB_ROWS = 1024
ETAB_DIM = 16

ARMS = {
    "MHA_4to4": {"hq": 4, "hkv": 4, "dh": 16},
    "GQA_4to2": {"hq": 4, "hkv": 2, "dh": 16},
    "GQA_8to2": {"hq": 8, "hkv": 2, "dh": 8},
}
N_LAYERS = 4
ATTN_SIG = ("wq", "wk", "wv", "wo", "wg", "wu", "w2", "lso", "lsf")


def arm_params():
    params = ["emb", "etable", "egate", "ewE", "whead"]
    for b in range(N_LAYERS):
        for nm in ATTN_SIG:
            params.append(f"{nm}{b}")
    return params


def arm_shapes(arm):
    spec = ARMS[arm]
    dkv = spec["hkv"] * spec["dh"]
    shapes = {"emb": (V, D), "etable": (ETAB_ROWS, ETAB_DIM), "egate": (ETAB_DIM,),
              "ewE": (ETAB_DIM, D), "whead": (D, V)}
    for b in range(N_LAYERS):
        shapes[f"wq{b}"] = (D, D)
        shapes[f"wk{b}"] = (D, dkv)
        shapes[f"wv{b}"] = (D, dkv)
        shapes[f"wo{b}"] = (D, D)
        shapes[f"wg{b}"] = (D, FF)
        shapes[f"wu{b}"] = (D, FF)
        shapes[f"w2{b}"] = (FF, D)
        shapes[f"lso{b}"] = (1, D)
        shapes[f"lsf{b}"] = (1, D)
    return shapes


def sig_str(shape):
    if len(shape) == 1:
        return f"Tensor<f32, [{shape[0]}]>"
    return f"Tensor<f32, [{shape[0]}, {shape[1]}]>"


def param_count_active(arm):
    total = 0
    for p, sh in arm_shapes(arm).items():
        if p == "etable":
            continue
        n = 1
        for d in sh:
            n *= d
        total += n
    return total


def init_scale(name):
    if name == "egate":
        return 0.0
    if name.startswith("lso") or name.startswith("lsf"):
        return -0.1  # full(0.1)
    if name == "emb":
        return 0.9
    if name == "etable":
        return 0.05
    if name == "ewE":
        return 0.1
    return 0.15


def init_offsets(arm):
    offs = {"emb": 3001, "etable": 3002, "egate": 0, "ewE": 3004, "whead": 3005}
    seq = 3284
    for b in range(N_LAYERS):
        for nm in ATTN_SIG:
            offs[f"{nm}{b}"] = seq
            seq += 1
    return offs


def kv_bytes(arm, T):
    """Analytic f32 KV cache per sequence (all N_LAYERS attention layers)."""
    spec = ARMS[arm]
    dkv = spec["hkv"] * spec["dh"]
    per_layer = 2 * T * dkv * 4
    total = N_LAYERS * per_layer
    mha = N_LAYERS * 2 * T * D * 4
    return {
        "T": T, "n_layers": N_LAYERS, "hq": spec["hq"], "hkv": spec["hkv"], "dh": spec["dh"],
        "kv_per_layer_bytes": per_layer, "total_bytes": total,
        "mha_equivalent_bytes": mha,
        "saved_vs_mha_pct": (1.0 - total / mha) * 100.0 if mha else 0.0,
    }


def forward_macs(arm, T):
    spec = ARMS[arm]
    dkv = spec["hkv"] * spec["dh"]
    q_dim = spec["hq"] * spec["dh"]
    macs = T * V * D + T * ETAB_DIM * D
    for _ in range(N_LAYERS):
        macs += T * D * q_dim           # wq
        macs += 2 * T * D * dkv         # wk, wv
        macs += T * q_dim * D           # wo (q_dim == D)
        # causal attention core: lower triangle ~ T(T+1)/2 scores + values
        macs += T * (T + 1) // 2 * q_dim * 2
        macs += 2 * T * D * FF + T * FF * D
    macs += T * D * V
    return macs


def flash_scale(arm):
    return 1.0 / math.sqrt(ARMS[arm]["dh"])


def body_lines(arm, tl):
    spec = ARMS[arm]
    hq = spec["hq"]
    dkv = spec["hkv"] * spec["dh"]
    scale = flash_scale(arm)
    L = []
    L.append("    let x0 = matmul(xoh, emb);")
    L.append("    let ee = engram_lookup(ids, etable, egate);")
    L.append("    let ep = matmul(ee, ewE);")
    L.append("    let h0 = add(x0, ep);")
    prev = "h0"
    for b in range(N_LAYERS):
        nxt = f"h{b + 1}"
        L.append(f"    // ---- block {b}: causal flash attention hq={hq} hkv={spec['hkv']} dh={spec['dh']} (k/v width {dkv}) ----")
        L.append(f"    let n{b} = rmsnorm({prev});")
        L.append(f"    let q{b} = matmul(n{b}, wq{b});")
        L.append(f"    let k{b} = matmul(n{b}, wk{b});")
        L.append(f"    let v{b} = matmul(n{b}, wv{b});")
        L.append(f"    let c{b} = flash_attn_rope(q{b}, k{b}, v{b}, {tl}, {scale:.11g}, 1, {hq});")
        L.append(f"    let a{b} = add(mul(matmul(c{b}, wo{b}), lso{b}), {prev});")
        L.append(f"    let m{b} = rmsnorm(a{b});")
        L.append(f"    let u{b} = swiglu(m{b}, wg{b}, wu{b});")
        L.append(f"    let f{b} = matmul(u{b}, w2{b});")
        L.append(f"    let {nxt} = add(a{b}, mul(f{b}, lsf{b}));")
        prev = nxt
    L.append(f"    let hz = rmsnorm(h{N_LAYERS});")
    L.append("    let logits = matmul(hz, whead);")
    return L


def _sig_lines(arm):
    shapes = arm_shapes(arm)
    return [f"    {p}: {sig_str(shapes[p])}" for p in arm_params()]


def generate_source(arm, seed=101, t_len=512, lat_steps=200):
    spec = ARMS[arm]
    shapes = arm_shapes(arm)
    offs = init_offsets(arm)
    params = arm_params()
    body = body_lines(arm, t_len)
    tl = t_len
    kv = kv_bytes(arm, tl)
    out = []
    out.append(f"// Auto-generated by harness/arch_v11.py -- arm={arm} seed={seed} T={tl} "
               f"hq={spec['hq']} hkv={spec['hkv']} dh={spec['dh']}")
    out.append("// 4-layer causal flash_attn_rope transformer (Engram prelude, SwiGLU, LayerScale 0.1).")
    out.append("// License: AGPL-3.0-only + additional 'No Anthropic' notice (see LICENSE / NOTICE.md).")
    out.append("")
    out.append(f"fn make_batch(seed: i32, ids: Tensor<f32, [{tl}]>, xoh: Tensor<f32, [{tl}, 8]>, "
               f"tgt: Tensor<f32, [{tl}, 8]>) {{")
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
    out.append(f"        let tt: i32 = seq[(t + 1) % {tl}];")
    out.append("        tensor_set(tgt, t * 8 + tt, 1.0);")
    out.append("    }")
    out.append("}")
    out.append("")
    out.append(f"@grad({', '.join(params)})")
    out.append(f"fn model_loss(ids: Tensor<f32, [{tl}]>,")
    out.append(f"    xoh: Tensor<f32, [{tl}, 8]>,")
    out.append(f"    tgt: Tensor<f32, [{tl}, 8]>,")
    out.append(",\n".join(_sig_lines(arm)) + ") -> Tensor<f32, [1]> {")
    out.extend(body)
    out.append("    let loss = cross_entropy(logits, tgt);")
    out.append("    return loss;")
    out.append("}")
    out.append("")
    out.append(f"fn forward_logits(ids: Tensor<f32, [{tl}]>,")
    out.append(f"    xoh: Tensor<f32, [{tl}, 8]>,")
    out.append(",\n".join(_sig_lines(arm)) + f") -> Tensor<f32, [{tl}, 8]> {{")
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
    for p in params:
        sc = init_scale(p)
        line = f"    let {p}: {sig_str(shapes[p])} ="
        if sc == 0.0:
            out.append(f"{line} zeros();")
        elif sc < 0.0:
            out.append(f"{line} full({-sc:.9g});")
        else:
            out.append(f"{line} rand({seed * 17 + offs[p]}, {sc:.9g});")
    fwd_args = ", ".join(["ids", "xoh"] + params)
    grad_args = ", ".join(["ids", "xoh", "tgt"] + params)
    adamw_calls = "\n".join(
        f"                adamw({p}, g.d_{p}, lr, beta1, beta2, eps, wd, step);" for p in params)
    train_seed_base = cl.TRAIN_BASE + (seed % 1000) * 50
    out.append(f"""
    let mut watchdog_bad: i32 = 0;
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
    println("ARENA_CAP_BYTES=", arena_cap());
    println("KV_LAYER_BYTES=", {float(kv['kv_per_layer_bytes'])});
    println("KV_TOTAL_BYTES=", {float(kv['total_bytes'])});
    println("KV_MHA_BYTES=", {float(kv['mha_equivalent_bytes'])});
    println("KV_SAVED_PCT=", {float(kv['saved_vs_mha_pct'])});
    println("SINK=", sink);
    return 0;
}}
""")
    return "\n".join(out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="GQA_4to2")
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--out")
    a = ap.parse_args()
    src = generate_source(a.arm, 101, a.T, 200)
    if a.out:
        Path(a.out).write_text(src)
    else:
        print(src[:2000])
