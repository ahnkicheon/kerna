#!/usr/bin/env python3
"""Kerna v1.2.0 paired benchmark harness: v1.1.0 runtime vs v1.2.0 runtime.

Everything is compiled and run locally on CPU (0 KRW, no paid compute).

The v1.1.0 baseline compiler/runtime is a checkout of tag v1.1.0 (commit
5dad95d), e.g.:

    git worktree add /tmp/kerna_v110 v1.1.0
    python3 harness/bench_v120.py --stage paired --old-kernac /tmp/kerna_v110/kernac ...

Stages (each merges into --out, harness/paired_v120_results.json):

  paired   : model-level interleaved paired check. For each T and each arm of
             harness/arch_v11.py (MHA_4to4 / GQA_4to2 / GQA_8to2) the SAME
             generated model.krn source is compiled once with the v1.1.0
             kernac/runtime and once with the v1.2.0 kernac/runtime; the two
             binaries alternate (order rotated per trial) at KERNA_THREADS.
             Every run records /proc/loadavg 1-min BEFORE and AFTER,
             LAT_TRAIN_MS/LAT_STEPS_DONE (ms/step), LAT_F32_INFER_US,
             ARENA_PEAK_BYTES, WATCHDOG_BAD.
  scaling  : 1T / 2T / 4T parallel scaling of both runtimes on the same model
             sources, interleaved; reports speedup vs 1T, parallel efficiency
             and the old-vs-new ratio at each thread count (same loadavg
             recording).
  micro    : isolated microbenchmarks:
               flash_micro  : flash_attn_rope forward and @grad step, old vs
                              new runtime (same source), at 1T/2T/4T
               decode_micro : streaming single-token decode, f32 vs INT8 KV
                              (flash_attn_decode vs flash_attn_decode_i8),
                              net of the token-copy baseline + cache bytes
               topk_micro   : top_k_idx / argmax on [1, V] logits, AVX-512
                              block-skip fast path vs KERNA_SIMD=scalar
                              reference insertion scan (same binary)
  finalize : builds benchmarks/v120_release_results.json from the merged
             results + harness/tests_v120.json and embeds v1_2_0_release_bench
             into benchmarks/results.json.

Usage:
  python3 harness/bench_v120.py --stage paired  --tlens 512 --trials 2 --threads 1
  python3 harness/bench_v120.py --stage scaling --tlens 512 --lat-steps 100 --trials 2
  python3 harness/bench_v120.py --stage micro
  python3 harness/bench_v120.py --stage finalize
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
sys.path.insert(0, str(HARNESS))
import closed_loop as cl  # noqa: E402
import arch_v11 as a11  # noqa: E402

ARMS = ("MHA_4to4", "GQA_4to2", "GQA_8to2")
V110_COMMIT = "5dad95d"


def loadavg():
    try:
        return float(Path("/proc/loadavg").read_text().split()[0])
    except Exception:
        return None


def rel(p):
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def parse_memplan(text):
    out = {}
    for key, pat in (("predicted_peak_arena", r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B"),
                     ("predicted_auto_arena_cap", r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B")):
        import re
        m = re.search(pat, text)
        if m:
            out[key] = int(m.group(1).replace(",", ""))
    return out


def load_prev(path):
    if Path(path).exists():
        return json.loads(Path(path).read_text(encoding="utf-8"))
    return {}


def base_doc(args):
    return {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kerna_version": "1.2.0",
        "baseline": f"v1.1.0 (commit {V110_COMMIT}) via --old-kernac",
        "old_kernac": str(args.old_kernac) if args.old_kernac else None,
        "new_kernac": str(args.new_kernac),
        "hardware": {
            "cpu_model": next((ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                               if ln.lower().startswith("model name")), "x86_64"),
            "logical_cpus": os.cpu_count(), "platform": platform.platform(),
        },
        "load_note": ("Shared 4-vCPU host. Every run records /proc/loadavg 1-min BEFORE and AFTER the run; "
                      "never compare rows across different load windows. Repeated trials are listed per arm."),
        "git_commit": cl.git_info()[0],
        "model_paired": {}, "model_scaling": {}, "flash_micro": {}, "decode_micro": {}, "topk_micro": {},
        "pool_spin_sweep": {},
    }


STAGE_KEYS = ("model_paired", "model_scaling", "flash_micro", "decode_micro", "topk_micro", "pool_spin_sweep")


def doc_from_prev(args):
    """Load the merged results doc and preserve every existing stage block."""
    out = load_prev(args.out) if args.merge else {}
    doc = base_doc(args)
    for k, v in out.items():
        if k not in doc:
            doc[k] = v
    for k in STAGE_KEYS:
        doc[k] = out.get(k, {})
    return doc


def run_checked(binpath, env, timeout=1800):
    la_before = loadavg()
    rc, out, err, wall, rss = cl.wait4_run([str(binpath)], env=env, timeout=timeout)
    la_after = loadavg()
    kv = cl.parse_kv(out) if rc == 0 else {}
    return rc, kv, wall, rss, la_before, la_after, err


def build_model_pair(args, cc_env, tl, arm, lat_steps):
    src = a11.generate_source(arm, 101, tl, lat_steps)
    rdir = Path(args.runs_dir) / f"V120PAIR_T{tl}_{arm}_s101"
    rdir.mkdir(parents=True, exist_ok=True)
    src_path = rdir / "model.krn"
    src_path.write_text(src, encoding="utf-8")
    old_bin = rdir / "model_v110.bin"
    new_bin = rdir / "model_v120.bin"
    for tag, kernac, outbin in (("old", args.old_kernac, old_bin), ("new", args.new_kernac, new_bin)):
        cmd = [str(kernac), "build", str(src_path), "-o", str(outbin)]
        if args.cc:
            cmd += ["--cc", args.cc]
        rc, out, err, wall, _ = cl.wait4_run(cmd, env=cc_env, timeout=600)
        if rc != 0:
            raise RuntimeError(f"build failed ({tag}) {rdir}: {(err or out)[-800:]}")
    mp = cl.wait4_run([str(args.new_kernac), "check", str(src_path), "--print-mem-plan"],
                      env=cc_env, timeout=300)
    return rdir, old_bin, new_bin, parse_memplan(mp[1] or "")


def stage_paired(args):
    cc_env = dict(os.environ)
    if args.cc:
        cc_env["KERNAC_CC"] = args.cc
    doc = doc_from_prev(args)
    doc["date_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    tlens = [int(x) for x in args.tlens.split(",") if x.strip()]
    for tl in tlens:
        lat_steps = args.lat_steps or (200 if tl <= 1024 else 50)
        bins = {}
        for arm in ARMS:
            rdir, old_bin, new_bin, plan = build_model_pair(args, cc_env, tl, arm, lat_steps)
            bins[arm] = {"old": old_bin, "new": new_bin, "plan": plan, "dir": rdir}
            print(f"built T={tl} {arm} (lat_steps={lat_steps}) plan={plan}", flush=True)
        recs = {arm: {"old": [], "new": []} for arm in ARMS}
        for trial in range(args.trials):
            order = list(ARMS)
            if trial % 2 == 1:
                order = order[::-1]
            for arm in order:
                pair = ["old", "new"] if trial % 2 == 0 else ["new", "old"]
                for tag in pair:
                    env = dict(cc_env)
                    env["KERNA_THREADS"] = str(args.threads)
                    rc, kv, wall, rss, la_b, la_a, err = run_checked(bins[arm][tag], env)
                    steps = kv.get("LAT_STEPS_DONE")
                    rec = {
                        "trial": trial, "tag": tag, "rc": rc, "wall_s": wall, "peak_rss_mb": rss,
                        "load1_before": la_b, "load1_after": la_a,
                        "steps_done": float(steps) if steps else None,
                        "train_ms": float(kv["LAT_TRAIN_MS"]) if kv.get("LAT_TRAIN_MS") else None,
                        "ms_per_step": (float(kv["LAT_TRAIN_MS"]) / float(steps)
                                        if steps and float(steps) > 0 else None),
                        "infer_us": float(kv["LAT_F32_INFER_US"]) if kv.get("LAT_F32_INFER_US") else None,
                        "arena_peak_bytes": float(kv["ARENA_PEAK_BYTES"]) if kv.get("ARENA_PEAK_BYTES") else None,
                        "arena_cap_bytes": float(kv["ARENA_CAP_BYTES"]) if kv.get("ARENA_CAP_BYTES") else None,
                        "watchdog_bad": kv.get("WATCHDOG_BAD"),
                    }
                    recs[arm][tag].append(rec)
                    print(f"  paired T={tl} {arm:9s} trial {trial + 1}/{args.trials} {tag}: "
                          f"ms/step={rec['ms_per_step']} infer_us={rec['infer_us']} "
                          f"load1={la_b}->{la_a}", flush=True)
        cell = {}
        for arm in ARMS:
            o = [r for r in recs[arm]["old"] if r["rc"] == 0 and r["ms_per_step"]]
            n = [r for r in recs[arm]["new"] if r["rc"] == 0 and r["ms_per_step"]]
            entry = {
                "old_trials": recs[arm]["old"], "new_trials": recs[arm]["new"],
                "memplan": bins[arm]["plan"],
                "arena_peak_matches_plan": (bins[arm]["plan"].get("predicted_peak_arena") is not None
                                            and o and abs(o[0]["arena_peak_bytes"] - bins[arm]["plan"]["predicted_peak_arena"]) == 0),
                "old_min_ms_per_step": min(r["ms_per_step"] for r in o) if o else None,
                "new_min_ms_per_step": min(r["ms_per_step"] for r in n) if n else None,
                "old_median_ms_per_step": statistics.median([r["ms_per_step"] for r in o]) if o else None,
                "new_median_ms_per_step": statistics.median([r["ms_per_step"] for r in n]) if n else None,
                "old_min_infer_us": min(r["infer_us"] for r in o) if o else None,
                "new_min_infer_us": min(r["infer_us"] for r in n) if n else None,
                "old_median_infer_us": statistics.median([r["infer_us"] for r in o]) if o else None,
                "new_median_infer_us": statistics.median([r["infer_us"] for r in n]) if n else None,
                "lat_steps": lat_steps,
            }
            if o and n:
                entry["train_speedup_x"] = entry["old_min_ms_per_step"] / entry["new_min_ms_per_step"]
                entry["train_median_speedup_x"] = entry["old_median_ms_per_step"] / entry["new_median_ms_per_step"]
                entry["infer_speedup_x"] = entry["old_min_infer_us"] / entry["new_min_infer_us"]
                loads = [x for r in (o + n) for x in (r["load1_before"], r["load1_after"]) if x is not None]
                entry["load1_min"] = min(loads)
                entry["load1_max"] = max(loads)
            cell[arm] = entry
        doc["model_paired"][f"T{tl}_{args.threads}T"] = cell
        Path(args.out).write_text(json.dumps(doc, indent=2), encoding="utf-8")
    doc["loadavg_1min_end"] = loadavg()
    Path(args.out).write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"wrote {args.out} (stage paired)")


def stage_scaling(args):
    cc_env = dict(os.environ)
    if args.cc:
        cc_env["KERNAC_CC"] = args.cc
    doc = doc_from_prev(args)
    tlens = [int(x) for x in args.tlens.split(",") if x.strip()]
    thread_list = [int(x) for x in args.thread_list.split(",") if x.strip()]
    for tl in tlens:
        lat_steps = args.lat_steps or (100 if tl <= 1024 else 25)
        cell = {}
        for arm in ARMS:
            rdir, old_bin, new_bin, plan = build_model_pair(args, cc_env, tl, arm, lat_steps)
            bins = {"old": old_bin, "new": new_bin}
            rec = {"old": {str(t): [] for t in thread_list}, "new": {str(t): [] for t in thread_list}}
            combos = [(tag, t) for t in thread_list for tag in ("old", "new")]
            for trial in range(args.trials):
                order = combos if trial % 2 == 0 else combos[::-1]
                for tag, th in order:
                    env = dict(cc_env)
                    env["KERNA_THREADS"] = str(th)
                    rc, kv, wall, rss, la_b, la_a, err = run_checked(bins[tag], env)
                    steps = kv.get("LAT_STEPS_DONE")
                    r = {
                        "trial": trial, "rc": rc, "wall_s": wall,
                        "load1_before": la_b, "load1_after": la_a,
                        "steps_done": float(steps) if steps else None,
                        "ms_per_step": (float(kv["LAT_TRAIN_MS"]) / float(steps)
                                        if steps and float(steps) > 0 else None),
                        "infer_us": float(kv["LAT_F32_INFER_US"]) if kv.get("LAT_F32_INFER_US") else None,
                        "watchdog_bad": kv.get("WATCHDOG_BAD"),
                    }
                    rec[tag][str(th)].append(r)
                    print(f"  scaling T={tl} {arm:9s} {tag} threads={th} trial {trial + 1}: "
                          f"ms/step={r['ms_per_step']} infer_us={r['infer_us']} load1={la_b}->{la_a}", flush=True)
            entry = {"memplan": plan, "lat_steps": lat_steps, "threads": {}, "raw": rec}
            for tag in ("old", "new"):
                by_t = {}
                for th in thread_list:
                    ok = [r for r in rec[tag][str(th)] if r["rc"] == 0 and r["ms_per_step"]]
                    if not ok:
                        continue
                    by_t[str(th)] = {
                        "min_ms_per_step": min(r["ms_per_step"] for r in ok),
                        "median_ms_per_step": statistics.median([r["ms_per_step"] for r in ok]),
                        "min_infer_us": min(r["infer_us"] for r in ok),
                        "load1_min": min(x for r in ok for x in (r["load1_before"], r["load1_after"]) if x is not None),
                        "load1_max": max(x for r in ok for x in (r["load1_before"], r["load1_after"]) if x is not None),
                    }
                if "1" in by_t:
                    for th in thread_list:
                        k = str(th)
                        if k in by_t:
                            by_t[k]["speedup_vs_1t_train"] = by_t["1"]["min_ms_per_step"] / by_t[k]["min_ms_per_step"]
                            by_t[k]["parallel_efficiency"] = by_t[k]["speedup_vs_1t_train"] / th
                            by_t[k]["speedup_vs_1t_infer"] = by_t["1"]["min_infer_us"] / by_t[k]["min_infer_us"]
                entry["threads"][tag] = by_t
            for th in thread_list:
                k = str(th)
                o = entry["threads"]["old"].get(k, {}).get("min_ms_per_step")
                n = entry["threads"]["new"].get(k, {}).get("min_ms_per_step")
                if o and n:
                    entry["threads"].setdefault("new_vs_old_train_x", {})[k] = o / n
            cell[arm] = entry
        doc["model_scaling"][f"T{tl}"] = cell
        Path(args.out).write_text(json.dumps(doc, indent=2), encoding="utf-8")
    Path(args.out).write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"wrote {args.out} (stage scaling)")


# --------------------------------------------------------------------------- micro


def gen_flash_micro(tl, arm):
    spec = a11.ARMS[arm]
    hq, dh, dkv = spec["hq"], spec["dh"], spec["hkv"] * spec["dh"]
    scale = 1.0 / math.sqrt(dh)
    reps_f = 20 if tl <= 512 else (10 if tl <= 1024 else 4)
    reps_b = 10 if tl <= 512 else (5 if tl <= 1024 else 2)
    fn = f"fa_bwd_T{tl}_{arm}"
    return f"""// Auto-generated by harness/bench_v120.py: isolated flash_attn_rope fwd + @grad
@grad(q, k, v)
fn {fn}(q: Tensor<f32, [{tl}, 64]>, k: Tensor<f32, [{tl}, {dkv}]>, v: Tensor<f32, [{tl}, {dkv}]>,
        tgt: Tensor<f32, [{tl}, 64]>) -> Tensor<f32, [1]> {{
    let c = flash_attn_rope(q, k, v, {tl}, {scale:.11g}, 1, {hq});
    let loss = mse_loss(c, tgt);
    return loss;
}}

fn main() -> i32 {{
    let mut sink: f32 = 0.0;
    let mut tf: f64 = 0.0;
    let mut tb: f64 = 0.0;
    arena {{
        let q: Tensor<f32, [{tl}, 64]> = rand(9101, 0.4);
        let k: Tensor<f32, [{tl}, {dkv}]> = rand(9102, 0.4);
        let v: Tensor<f32, [{tl}, {dkv}]> = rand(9103, 0.4);
        let tgt: Tensor<f32, [{tl}, 64]> = rand(9104, 0.4);
        for rr in 0..2 {{
            let c = flash_attn_rope(q, k, v, {tl}, {scale:.11g}, 1, {hq});
            sink = sink + tensor_at(c, 0);
        }}
        let t0 = now_ms();
        for rr in 0..{reps_f} {{
            let c = flash_attn_rope(q, k, v, {tl}, {scale:.11g}, 1, {hq});
            sink = sink + tensor_at(c, 0);
        }}
        tf = now_ms() - t0;
        for rr in 0..2 {{
            let g = {fn}_grad(q, k, v, tgt);
            sink = sink + g.loss;
        }}
        let t1 = now_ms();
        for rr in 0..{reps_b} {{
            let g = {fn}_grad(q, k, v, tgt);
            sink = sink + g.loss;
        }}
        tb = now_ms() - t1;
    }}
    println("FWD_US=", tf * 1000.0 / {reps_f}.0);
    println("BWD_US=", tb * 1000.0 / {reps_b}.0);
    println("SINK=", sink);
    return 0;
}}
"""


def gen_decode_micro(tl, arm, kind):
    spec = a11.ARMS[arm]
    hq, dh, dkv, hkv = spec["hq"], spec["dh"], spec["hkv"] * spec["dh"], spec["hkv"]
    scale = 1.0 / math.sqrt(dh)
    roww = dkv // 4 + hkv
    if kind == "f32":
        kc_decl = f"    let kc: Tensor<f32, [{tl}, {dkv}]> = zeros();\n    let vc: Tensor<f32, [{tl}, {dkv}]> = zeros();"
        call = f"flash_attn_decode(qt, kt, vt, kc, vc, t, {tl}, {scale:.11g}, {hq})"
        cache_bytes = 2 * tl * dkv * 4
    else:
        kc_decl = f"    let kc: Tensor<f32, [{tl}, {roww}]> = zeros();\n    let vc: Tensor<f32, [{tl}, {roww}]> = zeros();"
        call = f"flash_attn_decode_i8(qt, kt, vt, kc, vc, t, {tl}, {scale:.11g}, {hq})"
        cache_bytes = 2 * tl * roww * 4
    body_copy = f"""        for d in 0..64 {{ tensor_set(qt, d, tensor_at(q, t * 64 + d)); }}
        for d in 0..{dkv} {{
            tensor_set(kt, d, tensor_at(k, t * {dkv} + d));
            tensor_set(vt, d, tensor_at(v, t * {dkv} + d));
        }}"""
    return f"""// Auto-generated by harness/bench_v120.py: streaming decode ({kind}) T={tl} {arm}
fn main() -> i32 {{
    let mut sink: f32 = 0.0;
    let mut tcopy: f64 = 0.0;
    let mut tdec: f64 = 0.0;
    let mut tdec2: f64 = 0.0;
    arena {{
        let q: Tensor<f32, [{tl}, 64]> = rand(9201, 0.4);
        let k: Tensor<f32, [{tl}, {dkv}]> = rand(9202, 0.4);
        let v: Tensor<f32, [{tl}, {dkv}]> = rand(9203, 0.4);
{kc_decl}
        let qt: Tensor<f32, [1, 64]> = zeros();
        let kt: Tensor<f32, [1, {dkv}]> = zeros();
        let vt: Tensor<f32, [1, {dkv}]> = zeros();
        let tc0 = now_ms();
        for t in 0..{tl} {{
{body_copy}
            sink = sink + tensor_at(qt, 0);
        }}
        tcopy = now_ms() - tc0;
        let t0 = now_ms();
        for t in 0..{tl} {{
{body_copy}
            let ot = {call};
            sink = sink + tensor_at(ot, 0);
        }}
        tdec = now_ms() - t0;
        let t1 = now_ms();
        for t in 0..{tl} {{
{body_copy}
            let ot = {call};
            sink = sink + tensor_at(ot, 0);
        }}
        tdec2 = now_ms() - t1;
    }}
    println("COPY_MS=", tcopy);
    println("DEC_MS=", tdec);
    println("DEC2_MS=", tdec2);
    println("CACHE_BYTES=", {float(cache_bytes)});
    println("SINK=", sink);
    return 0;
}}
"""


def gen_topk_micro(vocab, k):
    reps = 200 if vocab <= 32768 else 100
    return f"""// Auto-generated by harness/bench_v120.py: top_k_idx / argmax on [1, {vocab}] logits, k={k}
fn main() -> i32 {{
    let mut sink: f32 = 0.0;
    let mut tt: f64 = 0.0;
    let mut ta: f64 = 0.0;
    arena {{
        let x: Tensor<f32, [1, {vocab}]> = rand(9301, 3.0);
        let w0 = top_k_idx(x, {k});
        sink = sink + tensor_at(w0, 0);
        let a0 = argmax(x);
        sink = sink + i2f(a0);
        let t0 = now_ms();
        for rr in 0..{reps} {{
            let ids = top_k_idx(x, {k});
            sink = sink + tensor_at(ids, 0);
        }}
        tt = now_ms() - t0;
        let t1 = now_ms();
        for rr in 0..{reps} {{
            let am = argmax(x);
            sink = sink + i2f(am);
        }}
        ta = now_ms() - t1;
    }}
    println("TOPK_US=", tt * 1000.0 / {reps}.0);
    println("ARGMAX_US=", ta * 1000.0 / {reps}.0);
    println("SINK=", sink);
    return 0;
}}
"""


def build_kernac(kernac, src_path, outbin, cc_env, cc):
    cmd = [str(kernac), "build", str(src_path), "-o", str(outbin)]
    if cc:
        cmd += ["--cc", cc]
    rc, out, err, wall, _ = cl.wait4_run(cmd, env=cc_env, timeout=600)
    if rc != 0:
        raise RuntimeError(f"build failed {src_path}: {(err or out)[-800:]}")


def stage_micro(args):
    cc_env = dict(os.environ)
    if args.cc:
        cc_env["KERNAC_CC"] = args.cc
    doc = doc_from_prev(args)
    runs = Path(args.runs_dir)

    # ---- flash_micro: old vs new runtime, 1T/2T/4T ----
    for tl in [int(x) for x in args.micro_tlens.split(",") if x.strip()]:
        for arm in ARMS:
            mdir = runs / f"V120MICRO_flash_T{tl}_{arm}"
            mdir.mkdir(parents=True, exist_ok=True)
            src_path = mdir / "micro.krn"
            src_path.write_text(gen_flash_micro(tl, arm), encoding="utf-8")
            bins = {}
            for tag, kernac in (("old", args.old_kernac), ("new", args.new_kernac)):
                b = mdir / f"micro_{tag}.bin"
                build_kernac(kernac, src_path, b, cc_env, args.cc)
                bins[tag] = b
            cell = {"trials": []}
            for trial in range(args.micro_trials):
                combos = [("old", 1), ("new", 1), ("new", 2), ("new", 4), ("old", 4)]
                if trial % 2 == 1:
                    combos = combos[::-1]
                for tag, th in combos:
                    env = dict(cc_env)
                    env["KERNA_THREADS"] = str(th)
                    rc, kv, wall, rss, la_b, la_a, err = run_checked(bins[tag], env, timeout=600)
                    cell["trials"].append({
                        "trial": trial, "tag": tag, "threads": th, "rc": rc,
                        "fwd_us": float(kv["FWD_US"]) if kv.get("FWD_US") else None,
                        "bwd_us": float(kv["BWD_US"]) if kv.get("BWD_US") else None,
                        "load1_before": la_b, "load1_after": la_a})
                    print(f"  flash_micro T={tl} {arm} trial {trial + 1} {tag}@{th}T: "
                          f"fwd_us={cell['trials'][-1]['fwd_us']} bwd_us={cell['trials'][-1]['bwd_us']} "
                          f"load1={la_b}->{la_a}", flush=True)
            def best(tag, th, key):
                xs = [r[key] for r in cell["trials"] if r["tag"] == tag and r["threads"] == th
                      and r["rc"] == 0 and r[key] is not None]
                return min(xs) if xs else None
            cell["summary"] = {
                "old_fwd_1t_us": best("old", 1, "fwd_us"), "new_fwd_1t_us": best("new", 1, "fwd_us"),
                "old_bwd_1t_us": best("old", 1, "bwd_us"), "new_bwd_1t_us": best("new", 1, "bwd_us"),
                "new_fwd_2t_us": best("new", 2, "fwd_us"), "new_fwd_4t_us": best("new", 4, "fwd_us"),
                "new_bwd_2t_us": best("new", 2, "bwd_us"), "new_bwd_4t_us": best("new", 4, "bwd_us"),
                "old_fwd_4t_us": best("old", 4, "fwd_us"), "old_bwd_4t_us": best("old", 4, "bwd_us"),
            }
            s = cell["summary"]
            if s["old_fwd_1t_us"] and s["new_fwd_1t_us"]:
                s["fwd_speedup_x"] = s["old_fwd_1t_us"] / s["new_fwd_1t_us"]
                s["bwd_speedup_x"] = s["old_bwd_1t_us"] / s["new_bwd_1t_us"]
            if s["new_fwd_1t_us"] and s["new_fwd_4t_us"]:
                s["new_fwd_4t_speedup"] = s["new_fwd_1t_us"] / s["new_fwd_4t_us"]
                s["new_bwd_4t_speedup"] = s["new_bwd_1t_us"] / s["new_bwd_4t_us"]
                s["new_fwd_2t_speedup"] = s["new_fwd_1t_us"] / s["new_fwd_2t_us"]
                s["new_bwd_2t_speedup"] = s["new_bwd_1t_us"] / s["new_bwd_2t_us"]
            if s["old_fwd_4t_us"] and s["new_fwd_4t_us"]:
                s["fwd_4t_speedup_x"] = s["old_fwd_4t_us"] / s["new_fwd_4t_us"]
                s["bwd_4t_speedup_x"] = s["old_bwd_4t_us"] / s["new_bwd_4t_us"]
            doc["flash_micro"][f"T{tl}_{arm}"] = cell
            Path(args.out).write_text(json.dumps(doc, indent=2), encoding="utf-8")

    # ---- decode_micro: f32 vs INT8 KV streaming decode (new runtime) ----
    for tl in [int(x) for x in args.decode_tlens.split(",") if x.strip()]:
        for arm in ARMS:
            dm = doc["decode_micro"].setdefault(f"T{tl}_{arm}", {"trials": []})
            dm["trials"] = []
            card = {}
            for kind in ("f32", "i8"):
                mdir = runs / f"V120MICRO_dec_{kind}_T{tl}_{arm}"
                mdir.mkdir(parents=True, exist_ok=True)
                src_path = mdir / "micro.krn"
                src_path.write_text(gen_decode_micro(tl, arm, kind), encoding="utf-8")
                b = mdir / "micro.bin"
                build_kernac(args.new_kernac, src_path, b, cc_env, args.cc)
                card[kind] = {"bin": b}
            for trial in range(args.micro_trials):
                order = ["f32", "i8"] if trial % 2 == 0 else ["i8", "f32"]
                for kind in order:
                    env = dict(cc_env)
                    env["KERNA_THREADS"] = "1"
                    rc, kv, wall, rss, la_b, la_a, err = run_checked(card[kind]["bin"], env, timeout=600)
                    rec = {"trial": trial, "kind": kind, "rc": rc,
                           "copy_ms": float(kv["COPY_MS"]) if kv.get("COPY_MS") else None,
                           "dec_ms": float(kv["DEC_MS"]) if kv.get("DEC_MS") else None,
                           "dec2_ms": float(kv["DEC2_MS"]) if kv.get("DEC2_MS") else None,
                           "cache_bytes": float(kv["CACHE_BYTES"]) if kv.get("CACHE_BYTES") else None,
                           "load1_before": la_b, "load1_after": la_a}
                    if rec["dec2_ms"] is not None and rec["copy_ms"] is not None:
                        rec["net_us_per_token"] = (min(rec["dec_ms"], rec["dec2_ms"]) - rec["copy_ms"]) * 1000.0 / tl
                    dm["trials"].append(rec)
                    print(f"  decode_micro T={tl} {arm} trial {trial + 1} {kind}: "
                          f"net_us/tok={rec.get('net_us_per_token')} cache={rec.get('cache_bytes')} "
                          f"load1={la_b}->{la_a}", flush=True)
            def best(kind):
                xs = [r["net_us_per_token"] for r in dm["trials"]
                      if r["kind"] == kind and r["rc"] == 0 and r.get("net_us_per_token")]
                return min(xs) if xs else None
            dm["f32_us_per_token_min"] = best("f32")
            dm["i8_us_per_token_min"] = best("i8")
            dm["cache_bytes_f32"] = card["f32"] and next(
                (r["cache_bytes"] for r in dm["trials"] if r["kind"] == "f32" and r["cache_bytes"]), None)
            dm["cache_bytes_i8"] = next(
                (r["cache_bytes"] for r in dm["trials"] if r["kind"] == "i8" and r["cache_bytes"]), None)
            if dm["f32_us_per_token_min"] and dm["i8_us_per_token_min"]:
                dm["i8_vs_f32_latency_x"] = dm["i8_us_per_token_min"] / dm["f32_us_per_token_min"]
            if dm["cache_bytes_f32"] and dm["cache_bytes_i8"]:
                dm["cache_bytes_ratio"] = dm["cache_bytes_f32"] / dm["cache_bytes_i8"]
            Path(args.out).write_text(json.dumps(doc, indent=2), encoding="utf-8")

    # ---- topk_micro: fast block-skip vs KERNA_SIMD=scalar reference ----
    for (vocab, k) in [(8192, 40), (32768, 40), (32768, 128), (131072, 40)]:
        key = f"V{vocab}_k{k}"
        mdir = runs / f"V120MICRO_topk_{key}"
        mdir.mkdir(parents=True, exist_ok=True)
        src_path = mdir / "micro.krn"
        src_path.write_text(gen_topk_micro(vocab, k), encoding="utf-8")
        b = mdir / "micro.bin"
        build_kernac(args.new_kernac, src_path, b, cc_env, args.cc)
        cell = doc["topk_micro"].setdefault(key, {"trials": []})
        cell["trials"] = []
        for trial in range(args.micro_trials):
            order = ["fast", "scalar"] if trial % 2 == 0 else ["scalar", "fast"]
            for mode in order:
                env = dict(cc_env)
                env["KERNA_THREADS"] = "1"
                if mode == "scalar":
                    env["KERNA_SIMD"] = "scalar"
                rc, kv, wall, rss, la_b, la_a, err = run_checked(b, env, timeout=600)
                cell["trials"].append({
                    "trial": trial, "mode": mode, "rc": rc,
                    "topk_us": float(kv["TOPK_US"]) if kv.get("TOPK_US") else None,
                    "argmax_us": float(kv["ARGMAX_US"]) if kv.get("ARGMAX_US") else None,
                    "load1_before": la_b, "load1_after": la_a})
                print(f"  topk_micro {key} trial {trial + 1} {mode}: "
                      f"topk_us={cell['trials'][-1]['topk_us']} argmax_us={cell['trials'][-1]['argmax_us']} "
                      f"load1={la_b}->{la_a}", flush=True)
        def best_t(mode, keyname):
            xs = [r[keyname] for r in cell["trials"] if r["mode"] == mode and r["rc"] == 0 and r[keyname]]
            return min(xs) if xs else None
        cell["fast_topk_us"] = best_t("fast", "topk_us")
        cell["scalar_topk_us"] = best_t("scalar", "topk_us")
        cell["fast_argmax_us"] = best_t("fast", "argmax_us")
        cell["scalar_argmax_us"] = best_t("scalar", "argmax_us")
        if cell["fast_topk_us"] and cell["scalar_topk_us"]:
            cell["topk_speedup_x"] = cell["scalar_topk_us"] / cell["fast_topk_us"]
        if cell["fast_argmax_us"] and cell["scalar_argmax_us"]:
            cell["argmax_speedup_x"] = cell["scalar_argmax_us"] / cell["fast_argmax_us"]
        Path(args.out).write_text(json.dumps(doc, indent=2), encoding="utf-8")

    Path(args.out).write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"wrote {args.out} (stage micro)")


def stage_spin(args):
    """Pool spin-budget sweep at KERNA_THREADS=4 (barrier/spin bottleneck probe).
    Uses the T=512 GQA_4to2 model source of arch_v11 and runs the v1.2.0
    binary with KERNA_POOL_SPIN in {0, 64, 4000, 20000} and unset (adaptive
    default), interleaved, recording loadavg before/after every run."""
    cc_env = dict(os.environ)
    if args.cc:
        cc_env["KERNAC_CC"] = args.cc
    doc = doc_from_prev(args)
    tl = args.spin_t
    arm = args.spin_arm
    lat_steps = args.lat_steps or 200
    rdir, old_bin, new_bin, plan = build_model_pair(args, cc_env, tl, arm, lat_steps)
    modes = ["auto", "0", "64", "4000", "20000"]
    cell = {"T": tl, "arm": arm, "threads": args.threads, "lat_steps": lat_steps,
            "trials": [], "summary": {}}
    for trial in range(args.trials):
        order = modes if trial % 2 == 0 else modes[::-1]
        for mode in order:
            env = dict(cc_env)
            env["KERNA_THREADS"] = str(args.threads)
            env.pop("KERNA_POOL_SPIN", None)
            if mode != "auto":
                env["KERNA_POOL_SPIN"] = mode
            rc, kv, wall, rss, la_b, la_a, err = run_checked(new_bin, env)
            steps = kv.get("LAT_STEPS_DONE")
            rec = {"trial": trial, "mode": mode, "rc": rc,
                   "ms_per_step": (float(kv["LAT_TRAIN_MS"]) / float(steps)
                                   if steps and float(steps) > 0 else None),
                   "load1_before": la_b, "load1_after": la_a}
            cell["trials"].append(rec)
            print(f"  spin_sweep trial {trial + 1} mode={mode}: ms/step={rec['ms_per_step']} load1={la_b}->{la_a}", flush=True)
    for mode in modes:
        xs = [r["ms_per_step"] for r in cell["trials"] if r["mode"] == mode and r["rc"] == 0 and r["ms_per_step"]]
        if xs:
            cell["summary"][mode] = {"min_ms_per_step": min(xs), "median_ms_per_step": statistics.median(xs)}
    doc["pool_spin_sweep"] = cell
    Path(args.out).write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"wrote {args.out} (stage spin)")


def stage_finalize(args):
    src = load_prev(args.out)
    tests = json.loads(Path(args.tests_json).read_text(encoding="utf-8")) if Path(args.tests_json).exists() else {}
    release = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kerna_version": "1.2.0",
        "baseline_compared": src.get("baseline"),
        "old_kernac": src.get("old_kernac"), "new_kernac": src.get("new_kernac"),
        "hardware": src.get("hardware"),
        "git_commit": src.get("git_commit"),
        "load_note": src.get("load_note"),
        "source": "harness/bench_v120.py",
        "raw_file": rel(args.out),
        "model_paired": src.get("model_paired", {}),
        "model_scaling": src.get("model_scaling", {}),
        "flash_micro": src.get("flash_micro", {}),
        "decode_micro": src.get("decode_micro", {}),
        "topk_micro": src.get("topk_micro", {}),
        "pool_spin_sweep": src.get("pool_spin_sweep", {}),
        "unit_test_summary": {
            "passed": tests.get("passed"), "failures": tests.get("failures"),
            "v12": tests.get("v12"), "v12_nopthread": tests.get("v12_nopthread"),
            "v12_parity": tests.get("v12_parity"), "v12_memplan": tests.get("v12_memplan"),
            "v11": {k: tests.get("v11", {}).get(k) for k in ("passed", "checks", "max_abs_diff")},
            "compile_fail_passed": sum(1 for x in tests.get("compile_fail", []) if x.get("passed")),
            "compile_fail_total": len(tests.get("compile_fail", [])),
            "grad_fixtures": len(tests.get("grad_verify", [])),
        },
        "test_summary_file": rel(args.tests_json),
    }
    if Path(args.tests_json).exists():
        tj = tests
        release["unit_test_summary"]["passed"] = tj.get("passed")
    Path(args.release_out).write_text(json.dumps(release, indent=2), encoding="utf-8")

    rj_path = Path(args.results_json)
    if rj_path.exists():
        rj = json.loads(rj_path.read_text(encoding="utf-8"))
        rj["v1_2_0_release_bench"] = {
            "date_utc": release["date_utc"], "kerna_version": "1.2.0",
            "baseline_compared": release["baseline_compared"],
            "hardware": release["hardware"], "git_commit": release["git_commit"],
            "load_note": release["load_note"], "source": release["source"],
            "release_file": rel(args.release_out), "raw_file": rel(args.out),
            "model_paired": release["model_paired"], "model_scaling": release["model_scaling"],
            "flash_micro": release["flash_micro"], "decode_micro": release["decode_micro"],
            "topk_micro": release["topk_micro"], "pool_spin_sweep": release["pool_spin_sweep"],
            "unit_test_summary": release["unit_test_summary"],
        }
        rj_path.write_text(json.dumps(rj, indent=2), encoding="utf-8")
        print(f"embedded v1_2_0_release_bench into {args.results_json}")
    print(f"wrote {args.release_out}")


def main():
    ap = argparse.ArgumentParser(description="Kerna v1.2.0 paired benchmark harness")
    ap.add_argument("--stage", choices=["paired", "scaling", "micro", "spin", "finalize", "all"], default="all")
    ap.add_argument("--old-kernac", default=os.environ.get("KERNA_V110_KERNAC"))
    ap.add_argument("--new-kernac", default=str(ROOT / "kernac"))
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--tlens", default="512,1024,2048")
    ap.add_argument("--thread-list", default="1,2,4")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--lat-steps", type=int, default=0)
    ap.add_argument("--micro-trials", type=int, default=3)
    ap.add_argument("--micro-tlens", default="512,1024")
    ap.add_argument("--decode-tlens", default="256,512")
    ap.add_argument("--runs-dir", default=str(HARNESS / "runs"))
    ap.add_argument("--out", default=str(HARNESS / "paired_v120_results.json"))
    ap.add_argument("--release-out", default=str(ROOT / "benchmarks" / "v120_release_results.json"))
    ap.add_argument("--results-json", default=str(ROOT / "benchmarks" / "results.json"))
    ap.add_argument("--tests-json", default=str(HARNESS / "tests_v120.json"))
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--spin-t", type=int, default=512)
    ap.add_argument("--spin-arm", default="GQA_4to2")
    args = ap.parse_args()

    if args.stage == "finalize":
        stage_finalize(args)
        return 0
    if not args.old_kernac and args.stage in ("paired", "scaling", "micro", "spin"):
        print("ERROR: --old-kernac (or KERNA_V110_KERNAC) is required", file=sys.stderr)
        return 2
    if args.stage in ("paired", "all"):
        stage_paired(args)
    if args.stage in ("scaling", "all"):
        stage_scaling(args)
    if args.stage in ("spin", "all"):
        stage_spin(args)
    if args.stage in ("micro", "all"):
        stage_micro(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
