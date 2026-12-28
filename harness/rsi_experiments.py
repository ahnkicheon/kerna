#!/usr/bin/env python3
"""Kerna v0.3.0 RSI primitive experiments (real, honest, CPU-only).

Phases (select with --phases early_exit,net2net,lr_sweep or run all):

  1. early_exit : build + run examples/rsi_early_exit.krn (shared core x4,
                  SwiGLU + RoPE + Engram, 150 AdamW steps) and report the
                  measured held-out CE / accuracy / average executed layers /
                  FLOPs saved % for each confidence threshold.
  2. net2net    : Static-Small (SwiGLU hidden 32) vs Self-Grown (32 -> 64 via
                  runtime Net2Net width growth when train loss drops below a
                  plateau threshold) vs Static-Large (hidden 64). 3 seeds each,
                  identical task/data/init seeds as closed_loop.py.
                  Reports held-out CE/acc, wall-clock, grow step, and the exact
                  forward-output invariance error at the growth step.
  3. lr_sweep   : per-arm LR sweep + LayerScale (learned per-channel residual
                  scale gamma, init 0.1) on the A2_k2 / A2_k4 looped GELU arms
                  that were REJECTed in v0.2.0 (tests whether the failure was a
                  shared-LR / residual-scale bug or fundamental at S0-tiny).

Writes harness/rsi_v030_results.json. Uses only the stdlib + kernac.
"""

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARNESS = ROOT / "harness"
KERNAC = str(ROOT / "kernac")

sys.path.insert(0, str(HARNESS))
import closed_loop as cl  # noqa: E402

T = cl.T
V = cl.V
D = cl.D
DE = cl.DE
EVAL_BASE = cl.EVAL_BASE
NEVAL = cl.NEVAL
TRAIN_BASE = cl.TRAIN_BASE
EVAL_SEEDS = cl.EVAL_SEEDS


def mean(xs):
    return statistics.fmean(xs) if xs else float("nan")


def std(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def build_and_run(src_path, bin_path, cc, threads, extra_env=None, timeout=180):
    env = dict(os.environ)
    env["KERNA_THREADS"] = str(threads)
    if extra_env:
        env.update(extra_env)
    cmd = [KERNAC, "build", str(src_path), "-o", str(bin_path)]
    if cc:
        cmd += ["--cc", cc]
    b_rc, b_out, b_err, b_wall, _ = cl.wait4_run(cmd, env=env, timeout=timeout)
    if b_rc != 0:
        return {"ok": False, "error": "build failed", "detail": (b_err or b_out)[-2000:]}
    rc, out, err, wall_s, rss_mb = cl.wait4_run([str(bin_path)], env=env, timeout=timeout)
    return {"ok": rc == 0, "rc": rc, "kv": cl.parse_kv(out), "stdout": out, "stderr": err,
            "wall_s": wall_s, "rss_mb": rss_mb, "build_wall_s": b_wall}


# ---------------------------------------------------------------------------
# Phase 1: early exit (examples/rsi_early_exit.krn)
# ---------------------------------------------------------------------------
def early_exit_experiment(runs_dir, cc, threads):
    rdir = runs_dir / "v030_early_exit"
    rdir.mkdir(parents=True, exist_ok=True)
    src = ROOT / "examples" / "rsi_early_exit.krn"
    binpath = rdir / "early_exit.bin"
    r = build_and_run(src, binpath, cc, threads)
    if not r["ok"]:
        raise RuntimeError(f"early-exit example failed: {r.get('detail') or r.get('stderr')}")
    (rdir / "stdout.txt").write_text(r["stdout"], encoding="utf-8")
    kv = r["kv"]
    rows = []
    for ti in range(7):
        if f"EE_{ti}_CE" not in kv:
            continue
        rows.append({
            "threshold": kv[f"EE_{ti}_THR"],
            "eval_ce": kv[f"EE_{ti}_CE"],
            "eval_acc": kv[f"EE_{ti}_ACC"],
            "avg_layers": kv[f"EE_{ti}_AVG_LAYERS"],
            "saved_flops_pct": kv[f"EE_{ti}_SAVED_PCT"],
        })
    full = next((x for x in rows if x["threshold"] >= 2.0), rows[-1])
    for x in rows:
        x["delta_ce_vs_full"] = x["eval_ce"] - full["eval_ce"]
    res = {
        "source": str(src.relative_to(ROOT)),
        "task": "prev_token_copy T=16 V=8, shared core k=4, SwiGLU H=42, Engram 64x16, 150 steps lr=0.004",
        "eval_seeds": EVAL_SEEDS,
        "train_ms": kv.get("TRAIN_MS"),
        "ms_per_step": kv.get("MS_PER_STEP"),
        "full_eval_ce": full["eval_ce"],
        "full_eval_acc": full["eval_acc"],
        "thresholds": rows,
        "note": "Post-hoc confidence gate seq_conf = min_t max_v softmax(logits): the least confident token must exceed thr. thr=2.0 never exits early (4 layers). Training itself used all 4 layers (no early-exit aware training).",
        "stdout": r["stdout"],
    }
    (rdir / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("== early_exit ==")
    for x in rows:
        print(f"  thr={x['threshold']:<5g} CE={x['eval_ce']:.4f} (Δ{x['delta_ce_vs_full']:+.4f}) "
              f"acc={x['eval_acc']*100:.1f}% avg_layers={x['avg_layers']:.2f} saved={x['saved_flops_pct']:.1f}%")
    return res


# ---------------------------------------------------------------------------
# Phase 2: Net2Net self-growth (Static Small vs Self-Grown vs Static Large)
# ---------------------------------------------------------------------------
SG_ER = 512
SG_H_SMALL = 32
SG_H_LARGE = 64


SG_W_SMALL = ("wg", "wu", "w2s")
SG_W_WIDE = ("wgw", "wuw", "w2w")


def _sg_model_params(h, wnames, with_target=True):
    wg, wu, w2 = wnames
    params = [
        "ids: Tensor<f32, [16]>", "xoh: Tensor<f32, [16, 8]>",
        "emb: Tensor<f32, [8, 32]>",
        f"etable: Tensor<f32, [{SG_ER}, {DE}]>, egate: Tensor<f32, [{DE}]>, ewE: Tensor<f32, [{DE}, 32]>",
        "wq: Tensor<f32, [32, 32]>, wk: Tensor<f32, [32, 32]>",
        "wv: Tensor<f32, [32, 32]>, wo: Tensor<f32, [32, 32]>",
        f"{wg}: Tensor<f32, [32, {h}]>, {wu}: Tensor<f32, [32, {h}]>, {w2}: Tensor<f32, [{h}, 32]>",
        "whead: Tensor<f32, [32, 8]>",
    ]
    if with_target:
        params.insert(2, "tgt: Tensor<f32, [16, 8]>")
    return params


def _sg_body(h, wnames):
    wg, wu, w2 = wnames
    return [
        "    let x0 = matmul(xoh, emb);",
        "    let ee = engram_lookup(ids, etable, egate);",
        "    let ep = matmul(ee, ewE);",
        "    let h0 = add(x0, ep);",
        "    let n0 = rmsnorm(h0);",
        "    let q0 = rope(matmul(n0, wq));",
        "    let k0 = rope(matmul(n0, wk));",
        "    let v0 = matmul(n0, wv);",
        "    let kt0 = transpose(k0);",
        "    let sc0 = scale(matmul(q0, kt0), 0.176776695);",
        "    let pr0 = softmax(sc0);",
        "    let cx0 = matmul(pr0, v0);",
        "    let at0 = add(matmul(cx0, wo), h0);",
        "    let fnr0 = rmsnorm(at0);",
        f"    let sg0 = swiglu(fnr0, {wg}, {wu});",
        f"    let ml0 = matmul(sg0, {w2});",
        "    let h1 = add(at0, ml0);",
    ]


def _sg_loss_fn(name, h, wnames):
    wg, wu, w2 = wnames
    lines = [f"@grad(emb, etable, egate, ewE, wq, wk, wv, wo, {wg}, {wu}, {w2}, whead)"]
    lines.append(f"fn {name}(")
    lines.append("    " + ",\n    ".join(_sg_model_params(h, wnames)))
    lines.append(") -> Tensor<f32, [1]> {")
    lines += _sg_body(h, wnames)
    lines += [
        "    let hz = rmsnorm(h1);",
        "    let logits = matmul(hz, whead);",
        "    let loss = cross_entropy(logits, tgt);",
        "    return loss;",
        "}",
        "",
    ]
    return lines


def _sg_logits_fn(name, h, wnames):
    params = _sg_model_params(h, wnames, with_target=False)
    lines = [f"fn {name}("]
    lines.append("    " + ",\n    ".join(params))
    lines.append(") -> Tensor<f32, [16, 8]> {")
    lines += _sg_body(h, wnames)
    lines += [
        "    let hz = rmsnorm(h1);",
        "    let logits = matmul(hz, whead);",
        "    return logits;",
        "}",
        "",
    ]
    return lines


def gen_self_grow_source(mode, seed, steps=150, grow_thr=1.6, lr=0.006,
                         engram_heads=4, symmetry_noise=0.002):
    """Generate a standalone .krn program for one of: small / grown / large."""
    assert mode in ("small", "grown", "large")
    h_small, h_large = SG_H_SMALL, SG_H_LARGE
    train_base = TRAIN_BASE + (seed % 1000) * 50
    out = []
    out.append(f"// Auto-generated by harness/rsi_experiments.py -- Net2Net self-growth {mode} seed={seed} steps={steps}")
    out.append("// Task: previous-token copy T=16 V=8, D=32, SwiGLU FFN, Engram 512x16, AdamW.")
    out.append("// License: AGPL-3.0-only + additional 'No Anthropic' notice (see LICENSE / NOTICE.md).")
    out.append("")
    out.append("fn make_batch(seed: i32, ids: Tensor<f32, [16]>, xoh: Tensor<f32, [16, 8]>, tgt: Tensor<f32, [16, 8]>) {")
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
    if mode in ("small", "grown"):
        out += _sg_loss_fn("loss_small", h_small, SG_W_SMALL)
        out += _sg_logits_fn("logits_small", h_small, SG_W_SMALL)
    if mode in ("large", "grown"):
        out += _sg_loss_fn("loss_wide", h_large, SG_W_WIDE)
        out += _sg_logits_fn("logits_wide", h_large, SG_W_WIDE)

    out.append("fn main() -> i32 {")
    out.append(f"    let lr: f32 = {lr:.9g};")
    out.append("    let beta1: f32 = 0.9;")
    out.append("    let beta2: f32 = 0.999;")
    out.append("    let eps: f32 = 0.00000001;")
    out.append("    let wd: f32 = 0.01;")
    s = seed * 17
    out.append(f"    let emb: Tensor<f32, [8, 32]> = rand({s + 3001}, 0.9);")
    out.append(f"    let etable: Tensor<f32, [{SG_ER}, {DE}]> = rand({s + 3002}, 0.05);")
    out.append(f"    let egate: Tensor<f32, [{DE}]> = zeros();")
    out.append(f"    let ewE: Tensor<f32, [{DE}, 32]> = rand({s + 3004}, 0.1);")
    out.append(f"    let wq: Tensor<f32, [32, 32]> = rand({s + 3200}, 0.15);")
    out.append(f"    let wk: Tensor<f32, [32, 32]> = rand({s + 3300}, 0.15);")
    out.append(f"    let wv: Tensor<f32, [32, 32]> = rand({s + 3400}, 0.15);")
    out.append(f"    let wo: Tensor<f32, [32, 32]> = rand({s + 3500}, 0.15);")
    if mode in ("small", "grown"):
        out.append(f"    let wg: Tensor<f32, [32, {h_small}]> = rand({s + 3900}, 0.15);")
        out.append(f"    let wu: Tensor<f32, [32, {h_small}]> = rand({s + 4000}, 0.15);")
        out.append(f"    let w2s: Tensor<f32, [{h_small}, 32]> = rand({s + 4100}, 0.15);")
    if mode in ("large", "grown"):
        out.append(f"    let wgw: Tensor<f32, [32, {h_large}]> = rand({s + 3900}, 0.15);")
        out.append(f"    let wuw: Tensor<f32, [32, {h_large}]> = rand({s + 4000}, 0.15);")
        out.append(f"    let w2w: Tensor<f32, [{h_large}, 32]> = rand({s + 4100}, 0.15);")
    out.append(f"    let whead: Tensor<f32, [32, 8]> = rand({s + 3005}, 0.15);")
    out.append("")
    out.append("    let mut last_loss: f32 = 0.0;")
    out.append("    let mut loss_sum: f32 = 0.0;")
    out.append("    let mut watchdog_bad: i32 = 0;")
    out.append("    let mut max_w_seen: f32 = 0.0;")
    out.append("    let mut grown: i32 = 0;")
    out.append("    let mut grow_step: i32 = 0;")
    out.append("    let mut grow_err: f32 = 0.0;")
    out.append("")
    out.append("    let t0 = now_ms();")
    out.append(f"    for step in 1..{steps + 1} {{")
    out.append("        arena {")
    out.append("            let ids: Tensor<f32, [16]> = zeros();")
    out.append("            let xoh: Tensor<f32, [16, 8]> = zeros();")
    out.append("            let tgt: Tensor<f32, [16, 8]> = zeros();")
    out.append(f"            make_batch({train_base} + step, ids, xoh, tgt);")

    def adam_block(prefix_g, suffix, lr_step="step"):
        return [f"                adamw({name}, g.d_{name}, lr, beta1, beta2, eps, wd, {lr_step});"
                for name in prefix_g]

    shared_names = ["emb", "etable", "egate", "ewE", "wq", "wk", "wv", "wo"]
    small_names = shared_names + ["wg", "wu", "w2s", "whead"]
    wide_names = shared_names + ["wgw", "wuw", "w2w", "whead"]

    if mode == "small":
        out.append("            let g = loss_small_grad(ids, xoh, tgt, emb, etable, egate, ewE, wq, wk, wv, wo, wg, wu, w2s, whead);")
        out.append("            last_loss = g.loss;")
        out.append("            loss_sum = loss_sum + g.loss;")
        out.append("            let wmax = max_abs(wg);")
        out.append("            if wmax > max_w_seen { max_w_seen = wmax; }")
        out.append("            if !isfinite(g.loss) || !tensor_finite(g.d_wg) || wmax > 20.0 { watchdog_bad = 1; }")
        out.append("            if watchdog_bad == 0 {")
        out += adam_block(small_names, "")
        out.append("            }")
    elif mode == "large":
        out.append("            let g = loss_wide_grad(ids, xoh, tgt, emb, etable, egate, ewE, wq, wk, wv, wo, wgw, wuw, w2w, whead);")
        out.append("            last_loss = g.loss;")
        out.append("            loss_sum = loss_sum + g.loss;")
        out.append("            let wmax = max_abs(wgw);")
        out.append("            if wmax > max_w_seen { max_w_seen = wmax; }")
        out.append("            if !isfinite(g.loss) || !tensor_finite(g.d_wgw) || wmax > 20.0 { watchdog_bad = 1; }")
        out.append("            if watchdog_bad == 0 {")
        out += adam_block(wide_names, "")
        out.append("            }")
    else:  # grown
        out.append("            if grown == 0 {")
        out.append("                let g = loss_small_grad(ids, xoh, tgt, emb, etable, egate, ewE, wq, wk, wv, wo, wg, wu, w2s, whead);")
        out.append("                last_loss = g.loss;")
        out.append("                loss_sum = loss_sum + g.loss;")
        out.append("                let wmax = max_abs(wg);")
        out.append("                if wmax > max_w_seen { max_w_seen = wmax; }")
        out.append("                if !isfinite(g.loss) || !tensor_finite(g.d_wg) || wmax > 20.0 { watchdog_bad = 1; }")
        out.append("                if watchdog_bad == 0 {")
        out += ["    " + l for l in adam_block(small_names, "")]
        out.append("                }")
        out.append(f"                if grown == 0 && watchdog_bad == 0 && g.loss < {grow_thr:.9g} && step < {steps} {{")
        out.append("                    // Net2Net function-preserving width growth 32 -> 64")
        out.append("                    net2net_grow_swiglu(wg, wu, w2s, wgw, wuw, w2w);")
        out.append("                    grown = 1;")
        out.append("                    grow_step = step;")
        out.append("                    arena {")
        out.append("                        let ids2: Tensor<f32, [16]> = zeros();")
        out.append("                        let xoh2: Tensor<f32, [16, 8]> = zeros();")
        out.append("                        let tgt2: Tensor<f32, [16, 8]> = zeros();")
        out.append(f"                        make_batch({EVAL_BASE}, ids2, xoh2, tgt2);")
        out.append("                        let ls = logits_small(ids2, xoh2, emb, etable, egate, ewE, wq, wk, wv, wo, wg, wu, w2s, whead);")
        out.append("                        let lw = logits_wide(ids2, xoh2, emb, etable, egate, ewE, wq, wk, wv, wo, wgw, wuw, w2w, whead);")
        out.append("                        let mut me: f32 = 0.0;")
        out.append("                        for i in 0..128 {")
        out.append("                            let dd = tensor_at(ls, i) - tensor_at(lw, i);")
        out.append("                            let mut ad = dd;")
        out.append("                            if ad < 0.0 { ad = -ad; }")
        out.append("                            if ad > me { me = ad; }")
        out.append("                        }")
        out.append("                        grow_err = me;")
        out.append("                    }")
        out.append(f"                    // Net2Net symmetry breaking AFTER the exact invariance check:")
        out.append(f"                    // duplicate halves would otherwise stay identical forever.")
        out.append(f"                    net2net_break_symmetry_swiglu(wgw, wuw, {symmetry_noise:.9g}, {seed * 131 + 17});")
        out.append("                }")
        out.append("            } else {")
        out.append("                let g = loss_wide_grad(ids, xoh, tgt, emb, etable, egate, ewE, wq, wk, wv, wo, wgw, wuw, w2w, whead);")
        out.append("                last_loss = g.loss;")
        out.append("                loss_sum = loss_sum + g.loss;")
        out.append("                let wmax = max_abs(wgw);")
        out.append("                if wmax > max_w_seen { max_w_seen = wmax; }")
        out.append("                if !isfinite(g.loss) || !tensor_finite(g.d_wgw) || wmax > 20.0 { watchdog_bad = 1; }")
        out.append("                let wstep = step - grow_step;")
        out.append("                if watchdog_bad == 0 {")
        # shared weights keep the global Adam step; newly grown MLP uses its own fresh step counter
        out.append("                    adamw(wgw, g.d_wgw, lr, beta1, beta2, eps, wd, wstep);")
        out.append("                    adamw(wuw, g.d_wuw, lr, beta1, beta2, eps, wd, wstep);")
        out.append("                    adamw(w2w, g.d_w2w, lr, beta1, beta2, eps, wd, wstep);")
        for name in shared_names + ["whead"]:
            out.append(f"                    adamw({name}, g.d_{name}, lr, beta1, beta2, eps, wd, step);")
        out.append("                }")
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
    if mode == "small":
        out.append("            let lg = logits_small(ids, xoh, emb, etable, egate, ewE, wq, wk, wv, wo, wg, wu, w2s, whead);")
        out.append("            let ce = cross_entropy(lg, tgt);")
        out.append("            eval_ce = eval_ce + tensor_at(ce, 0);")
        out.append("            eval_acc = eval_acc + accuracy(lg, tgt);")
    elif mode == "large":
        out.append("            let lg = logits_wide(ids, xoh, emb, etable, egate, ewE, wq, wk, wv, wo, wgw, wuw, w2w, whead);")
        out.append("            let ce = cross_entropy(lg, tgt);")
        out.append("            eval_ce = eval_ce + tensor_at(ce, 0);")
        out.append("            eval_acc = eval_acc + accuracy(lg, tgt);")
    else:
        out.append("            if grown == 1 {")
        out.append("                let lg = logits_wide(ids, xoh, emb, etable, egate, ewE, wq, wk, wv, wo, wgw, wuw, w2w, whead);")
        out.append("                let ce = cross_entropy(lg, tgt);")
        out.append("                eval_ce = eval_ce + tensor_at(ce, 0);")
        out.append("                eval_acc = eval_acc + accuracy(lg, tgt);")
        out.append("            } else {")
        out.append("                let lg = logits_small(ids, xoh, emb, etable, egate, ewE, wq, wk, wv, wo, wg, wu, w2s, whead);")
        out.append("                let ce = cross_entropy(lg, tgt);")
        out.append("                eval_ce = eval_ce + tensor_at(ce, 0);")
        out.append("                eval_acc = eval_acc + accuracy(lg, tgt);")
        out.append("            }")
    out.append("        }")
    out.append("    }")
    out.append("")
    out.append('    println("TRAIN_LOSS_LAST=", last_loss);')
    out.append(f'    println("TRAIN_CE_MEAN=", loss_sum / {float(steps)});')
    out.append(f'    println("EVAL_CE=", eval_ce / {float(NEVAL)});')
    out.append(f'    println("EVAL_ACC=", eval_acc / {float(NEVAL)});')
    out.append('    println("TRAIN_MS=", train_ms);')
    out.append(f'    println("MS_PER_STEP=", train_ms / {float(steps)});')
    out.append('    println("WATCHDOG_BAD=", watchdog_bad);')
    out.append('    println("MAX_WEIGHT_ABS=", max_w_seen);')
    out.append('    println("GREW=", grown);')
    out.append('    println("GROW_STEP=", grow_step);')
    out.append('    println("GROW_INVARIANCE_MAX_ABS=", grow_err);')
    out.append('    println("ARENA_PEAK_BYTES=", arena_peak());')
    out.append("    return 0;")
    out.append("}")
    out.append("")
    return "\n".join(out)


def net2net_experiment(runs_dir, cc, threads, seeds=(101, 202, 303), steps=150,
                       grow_thr=1.6, lr=0.006, engram_heads=4):
    results = {}
    print("== net2net self-growth ==")
    for mode in ("small", "grown", "large"):
        rows = []
        for seed in seeds:
            rid = f"N2N_{mode}_s{seed}"
            rdir = runs_dir / rid
            rdir.mkdir(parents=True, exist_ok=True)
            src = gen_self_grow_source(mode, seed, steps=steps, grow_thr=grow_thr, lr=lr)
            src_path = rdir / "model.krn"
            src_path.write_text(src, encoding="utf-8")
            bin_path = rdir / "model.bin"
            r = build_and_run(src_path, bin_path, cc, threads,
                              extra_env={"KERNA_ENGRAM_HEADS": str(engram_heads)})
            if not r["ok"]:
                raise RuntimeError(f"net2net {mode} seed {seed} failed: {r.get('detail') or r.get('stderr')}")
            (rdir / "stdout.txt").write_text(r["stdout"], encoding="utf-8")
            kv = r["kv"]
            rows.append({"seed": seed, "run_id": rid, "dir": str(rdir.relative_to(ROOT)),
                         "eval_ce": kv.get("EVAL_CE"), "eval_acc": kv.get("EVAL_ACC"),
                         "train_loss_last": kv.get("TRAIN_LOSS_LAST"),
                         "train_ms": kv.get("TRAIN_MS"), "ms_per_step": kv.get("MS_PER_STEP"),
                         "watchdog_bad": kv.get("WATCHDOG_BAD"),
                         "grew": kv.get("GREW"), "grow_step": kv.get("GROW_STEP"),
                         "grow_invariance_max_abs": kv.get("GROW_INVARIANCE_MAX_ABS")})
            print(f"  {mode:5s} seed={seed} eval_ce={kv['EVAL_CE']:.4f} acc={kv['EVAL_ACC']*100:.1f}% "
                  f"ms/step={kv['MS_PER_STEP']:.3f} train_ms={kv['TRAIN_MS']:.1f} "
                  f"grow_step={kv.get('GROW_STEP', 0):.0f} inv_err={kv.get('GROW_INVARIANCE_MAX_ABS', 0):.3e}")
        results[mode] = {
            "n_seeds": len(rows),
            "eval_ce_mean": mean([r["eval_ce"] for r in rows]),
            "eval_ce_std": std([r["eval_ce"] for r in rows]),
            "eval_acc_mean": mean([r["eval_acc"] for r in rows]),
            "eval_acc_std": std([r["eval_acc"] for r in rows]),
            "train_loss_last_mean": mean([r["train_loss_last"] for r in rows]),
            "ms_per_step_mean": mean([r["ms_per_step"] for r in rows]),
            "train_ms_mean": mean([r["train_ms"] for r in rows]),
            "grow_steps": [r["grow_step"] for r in rows],
            "grow_invariance_max_abs_max": max((r["grow_invariance_max_abs"] or 0.0) for r in rows),
            "all_watchdog_ok": all((r["watchdog_bad"] or 0) == 0 for r in rows),
            "per_seed": rows,
        }
    results["config"] = {"steps": steps, "grow_thr": grow_thr, "lr": lr,
                         "h_small": SG_H_SMALL, "h_large": SG_H_LARGE, "engram_rows": SG_ER,
                         "engram_heads": engram_heads, "seeds": list(seeds), "symmetry_noise": 0.002,
                         "params_active_small": cl.param_count_active(dict(k=1, shared=True, eng=True, mlp="swiglu", swiglu_hidden=SG_H_SMALL)),
                         "params_active_large": cl.param_count_active(dict(k=1, shared=True, eng=True, mlp="swiglu", swiglu_hidden=SG_H_LARGE)),
                         "note": "Static-Small trains H=32 for 150 steps. Self-Grown trains H=32 until the first step where train loss < grow_thr, applies runtime net2net_grow_swiglu (H=32 -> 64, output-preserving), then continues training the wide model for the remaining steps (shared weights keep the global Adam step; new wide MLP weights use a fresh step counter). Static-Large trains H=64 from step 1. All three use identical init seeds for the shared weights."}
    out_path = runs_dir / "v030_net2net_result.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("  summary: " + " | ".join(
        f"{m}: CE {results[m]['eval_ce_mean']:.4f}±{results[m]['eval_ce_std']:.4f} acc {results[m]['eval_acc_mean']*100:.1f}% "
        f"ms/step {results[m]['ms_per_step_mean']:.3f}" for m in ("small", "grown", "large")))
    return results


# ---------------------------------------------------------------------------
# Phase 3: per-arm LR sweep + LayerScale on A2_k2 / A2_k4 looped blocks
# ---------------------------------------------------------------------------
def lr_sweep_experiment(runs_dir, cc, threads, arms=("A2_k2", "A2_k4"),
                        lrs=(0.003, 0.006, 0.012), layerscales=(None, 0.1),
                        seeds=(101, 202, 303), steps=150):
    out = {}
    print("== LR sweep + LayerScale on looped arms ==")
    for arm in arms:
        base = dict(cl.ARMS[arm])
        for lr in lrs:
            for ls in layerscales:
                ls_tag = "off" if ls is None else f"ls{ls:g}"
                arm_name = f"LR_{arm}_lr{lr:g}_{ls_tag}"
                cfg = dict(base, lr=lr, layerscale=ls,
                           title=f"{arm} lr={lr} layerscale={ls} ({base['title']})")
                rows = []
                for seed in seeds:
                    r = cl.run_one(arm_name, cfg, seed, steps, runs_dir, cc, threads)
                    if not r["ok"]:
                        rows.append({"seed": seed, "ok": False, "error": r.get("error") or r.get("detail")})
                        continue
                    kv = r["kv"]
                    rows.append({"seed": seed, "ok": True, "eval_ce": kv.get("EVAL_CE"),
                                 "eval_acc": kv.get("EVAL_ACC"), "watchdog_bad": kv.get("WATCHDOG_BAD"),
                                 "ms_per_step": kv.get("MS_PER_STEP")})
                oks = [r for r in rows if r.get("ok") and r.get("watchdog_bad", 1) == 0]
                key = f"{arm}_lr{lr:g}_{ls_tag}"
                out[key] = {
                    "arm": arm, "lr": lr, "layerscale": ls, "seeds": list(seeds), "steps": steps,
                    "n_ok": len(oks),
                    "eval_ce_mean": mean([r["eval_ce"] for r in oks]),
                    "eval_ce_std": std([r["eval_ce"] for r in oks]),
                    "eval_acc_mean": mean([r["eval_acc"] for r in oks]),
                    "ms_per_step_mean": mean([r["ms_per_step"] for r in oks]),
                    "params_active": cl.param_count_active(cfg),
                    "per_seed": rows,
                    "run_dir": f"harness/runs/{arm_name}_s{seeds[0]}",
                }
                print(f"  {key:28s} CE={out[key]['eval_ce_mean']:.4f}±{out[key]['eval_ce_std']:.4f} "
                      f"acc={out[key]['eval_acc_mean']*100 if oks else float('nan'):.1f}% n_ok={len(oks)}/{len(seeds)}")
    (runs_dir / "v030_lr_sweep_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser(description="Kerna v0.3.0 RSI experiments")
    ap.add_argument("--phases", default="early_exit,net2net,lr_sweep")
    ap.add_argument("--seeds", default="101,202,303")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--grow-thr", type=float, default=1.6)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--runs-dir", default=str(HARNESS / "runs"))
    ap.add_argument("--emit-example", action="store_true",
                    help="write examples/rsi_self_grow.krn (seed 101, grown mode) and exit")
    args = ap.parse_args()

    if args.emit_example:
        src = gen_self_grow_source("grown", 101, steps=args.steps, grow_thr=args.grow_thr)
        header = ("// Kerna v0.3.0 RSI primitive #2: Net2Net function-preserving self-growth (32 -> 64).\n"
                  "// Standalone example (seed 101): trains a SwiGLU hidden-32 model, grows its hidden\n"
                  "// width to 64 with net2net_grow_swiglu at the loss plateau (train loss < grow_thr),\n"
                  "// prints the exact forward-output invariance error at the growth step, then\n"
                  "// continues training the wide model. Generated reproducibly by\n"
                  "// `python3 harness/rsi_experiments.py --emit-example`.\n"
                  "// Build: ./kernac build examples/rsi_self_grow.krn -o build/rsi_self_grow\n\n")
        (ROOT / "examples" / "rsi_self_grow.krn").write_text(header + src, encoding="utf-8")
        print("wrote examples/rsi_self_grow.krn")
        return 0

    cc = cl.find_compiler(args.cc)
    if cc is None:
        print("ERROR: no C compiler found", file=sys.stderr)
        return 2
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    seeds = tuple(int(x) for x in args.seeds.split(",") if x.strip())
    phases = [p.strip() for p in args.phases.split(",") if p.strip()]

    all_res = {"date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "hardware": {"cpu": platform.processor() or "x86_64", "logical_cpus": os.cpu_count(),
                            "platform": platform.platform()},
               "threads": args.threads, "seeds": list(seeds), "steps": args.steps}
    if "early_exit" in phases:
        all_res["early_exit"] = early_exit_experiment(runs_dir, cc, args.threads)
    if "net2net" in phases:
        all_res["net2net"] = net2net_experiment(runs_dir, cc, args.threads, seeds=seeds,
                                                steps=args.steps, grow_thr=args.grow_thr)
    if "lr_sweep" in phases:
        all_res["lr_sweep"] = lr_sweep_experiment(runs_dir, cc, args.threads, seeds=seeds,
                                                  steps=args.steps)
    out_path = HARNESS / "rsi_v030_results.json"
    out_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
