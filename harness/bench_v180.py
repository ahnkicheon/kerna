#!/usr/bin/env python3
"""Kerna v1.8.0 benchmark harness: per-channel INT8 snapshot-stack GDN tree
verification (outlier-10x fix) + integrated example.

Everything is compiled and run locally on CPU (0 KRW, no paid compute).

v1.8.0 adds `gdn_verify_tree_i8c(q, k, v, wb, wa, parents, state0)` — the
v1.4.0 TreeStack GDN tree verifier with PER-CHANNEL (per-column) symmetric
INT8 snapshot slots (one f32 scale per (head, column j); the active working
state stays f32). This harness measures the honest f32-vs-per-head-i8-vs-
per-channel-i8c A/B on identical inputs on the five TreeStack shapes of
v1.4.0 (chain16, bin31, bin63, bin127, bin255; H=4, dh=16, D=64), for BOTH
uniform and outlier-10x inputs:

  tree     : per (shape, input kind) one generated micro binary that
               - prints the i8 (per-head) and i8c (per-channel) error stats vs
                 the f32 tree on the same inputs: MAXDIFF, MAE, REL_L2_SQ
                 (and slot / stack bytes),
               - times (µs per call, mean of REPS inside the binary):
                   f32  = gdn_verify_tree      (v1.4.0 f32 snapshot slots)
                   i8   = gdn_verify_tree_i8   (v1.7.0 per-head int8 slots)
                   i8c  = gdn_verify_tree_i8c  (v1.8.0 per-channel int8 slots)
                   scan = gdn_scan             (flat sequential GDN over N nodes)
             Arms: avx512 (KERNA_THREADS=1) and scalar (KERNA_SIMD=scalar),
             interleaved across --trials runs (arm order reversed on odd
             trials), recording /proc/loadavg 1-min before/after every run.
             The tree kernels are single-threaded (DFS sequential), so the
             thread knob only changes host noise (covered by run_tests.py
             1T-vs-4T parity); this harness pins KERNA_THREADS=1.
  finalize : builds benchmarks/v180_release_results.json from the merged raw
             results + harness/v180_parity.json + harness/tests_v180.json and
             embeds v1_8_0_release_bench into benchmarks/results.json.

Usage:
  python3 tests/test_v18_parity.py --json-out harness/v180_parity.json
  python3 harness/bench_v180.py --stage tree
  python3 harness/bench_v180.py --stage finalize
"""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARNESS = ROOT / "harness"
sys.path.insert(0, str(HARNESS))
import closed_loop as cl  # noqa: E402

V170_COMMIT = "3ddcc56"
TREE_SHAPES = ("bin31", "bin63", "bin127", "bin255", "chain16")
TREE_KINDS = ("uniform", "outlier10x")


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


def load_prev(path):
    if Path(path).exists():
        return json.loads(Path(path).read_text(encoding="utf-8"))
    return {}


def base_doc(args):
    return {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kerna_version": "1.8.0",
        "baseline_compared": (f"v1.4.0 f32 snapshot-stack gdn_verify_tree (commit d3b4671), "
                              f"v1.7.0 per-head gdn_verify_tree_i8 (commit {V170_COMMIT}) and v1.6.0 runtime; "
                              f"same binary / same inputs"),
        "new_kernac": str(args.new_kernac),
        "hardware": {
            "cpu_model": next((ln.split(":", 1)[1].strip()
                               for ln in Path("/proc/cpuinfo").read_text().splitlines()
                               if ln.lower().startswith("model name")), "x86_64"),
            "logical_cpus": os.cpu_count(),
            "platform": platform.platform(),
        },
        "load_note": ("Shared 4-vCPU host. Every run records /proc/loadavg 1-min BEFORE and AFTER; "
                      "never compare absolute µs across load windows — the f32/i8/i8c/scan ratio inside "
                      "one run is the signal. Tree kernels are single-threaded (DFS sequential); "
                      "KERNA_THREADS=1 is pinned here, 1T-vs-4T parity is checked in run_tests.py. "
                      "Trials alternate arm order to spread drift."),
        "git_commit": cl.git_info()[0],
        "source": "harness/bench_v180.py",
        "tree_micro": {},
    }


def gen_tree_micro(shape, N, kind):
    if N <= 16:
        reps = 2000
    elif N <= 31:
        reps = 1000
    elif N <= 63:
        reps = 600
    elif N <= 127:
        reps = 300
    else:
        reps = 150
    if shape == "chain":
        par_code = f"        for i in 1..{N} {{ tensor_set(par, i, i2f(i - 1)); }}"
    else:
        par_code = f"        for i in 1..{N} {{ tensor_set(par, i, i2f((i - 1) / 2)); }}"
    out_code = ""
    if kind == "outlier10x":
        out_code = f"""        for t in 0..{N} {{
            for h in 0..4 {{
                tensor_set(q, t * 64 + h * 16, tensor_at(q, t * 64 + h * 16) * 10.0);
                tensor_set(k, t * 64 + h * 16, tensor_at(k, t * 64 + h * 16) * 10.0);
                tensor_set(v, t * 64 + h * 16 + 3, tensor_at(v, t * 64 + h * 16 + 3) * 10.0);
            }}
        }}
"""
    tot = N * 64
    return f"""// Auto-generated by harness/bench_v180.py: gdn_verify_tree (f32 slots) vs
// gdn_verify_tree_i8 (v1.7.0 per-head INT8 slots) vs gdn_verify_tree_i8c
// (v1.8.0 per-channel INT8 slots) vs gdn_scan ({shape} N={N}, {kind})
fn main() -> i32 {{
    let mut sink: f32 = 0.0;
    let mut t32: f64 = 0.0;
    let mut t8: f64 = 0.0;
    let mut t8c: f64 = 0.0;
    let mut tsc: f64 = 0.0;
    arena {{
        let q: Tensor<f32, [{N}, 64]> = rand(9411, 0.4);
        let k: Tensor<f32, [{N}, 64]> = rand(9412, 0.4);
        let v: Tensor<f32, [{N}, 64]> = rand(9413, 0.4);
        let wb: Tensor<f32, [{N}, 4]> = rand(9414, 0.5);
        let wa: Tensor<f32, [{N}, 4]> = rand(9415, 0.5);
{out_code}        let par: Tensor<f32, [{N}]> = zeros();
        tensor_set(par, 0, -1.0);
{par_code}
        let st0: Tensor<f32, [4, 256]> = zeros();
        let o32 = gdn_verify_tree(q, k, v, wb, wa, par, st0);
        let o8 = gdn_verify_tree_i8(q, k, v, wb, wa, par, st0);
        let o8c = gdn_verify_tree_i8c(q, k, v, wb, wa, par, st0);
        let sc0 = gdn_scan(q, k, v, wb, wa);
        sink = sink + tensor_at(o32, 0) + tensor_at(o8, 0) + tensor_at(o8c, 0) + tensor_at(sc0, 0);
        let slots = gdn_tree_slots(par);
        let mut hmaxd: f32 = 0.0;
        let mut hsumabs: f32 = 0.0;
        let mut hsumsq: f32 = 0.0;
        let mut cmaxd: f32 = 0.0;
        let mut csumabs: f32 = 0.0;
        let mut csumsq: f32 = 0.0;
        let mut refsq: f32 = 0.0;
        for idx in 0..{tot} {{
            let b = tensor_at(o32, idx);
            let mut dh: f32 = tensor_at(o8, idx) - b;
            if dh < 0.0 {{ dh = -dh; }}
            if dh > hmaxd {{ hmaxd = dh; }}
            hsumabs = hsumabs + dh;
            hsumsq = hsumsq + dh * dh;
            let mut dc: f32 = tensor_at(o8c, idx) - b;
            if dc < 0.0 {{ dc = -dc; }}
            if dc > cmaxd {{ cmaxd = dc; }}
            csumabs = csumabs + dc;
            csumsq = csumsq + dc * dc;
            refsq = refsq + b * b;
        }}
        println("SLOTS=", i2f(slots));
        println("I8_MAXDIFF=", hmaxd);
        println("I8_MAE=", hsumabs / {tot}.0);
        println("I8_REL_L2_SQ=", hsumsq / refsq);
        println("I8C_MAXDIFF=", cmaxd);
        println("I8C_MAE=", csumabs / {tot}.0);
        println("I8C_REL_L2_SQ=", csumsq / refsq);
        println("STACK_F32_BYTES=", (1.0 + i2f(slots)) * 4096.0);
        println("STACK_I8_BYTES=", 4096.0 + i2f(slots) * 1040.0);
        println("STACK_I8C_BYTES=", 4096.0 + i2f(slots) * 1280.0);
        println("SLOT_F32_BYTES=", 4096.0);
        println("SLOT_I8_BYTES=", 1040.0);
        println("SLOT_I8C_BYTES=", 1280.0);
        let t0 = now_ms();
        for rr in 0..{reps} {{
            let oo = gdn_verify_tree(q, k, v, wb, wa, par, st0);
            sink = sink + tensor_at(oo, 0);
        }}
        t32 = now_ms() - t0;
        let t1 = now_ms();
        for rr in 0..{reps} {{
            let oi = gdn_verify_tree_i8(q, k, v, wb, wa, par, st0);
            sink = sink + tensor_at(oi, 0);
        }}
        t8 = now_ms() - t1;
        let t1c = now_ms();
        for rr in 0..{reps} {{
            let oic = gdn_verify_tree_i8c(q, k, v, wb, wa, par, st0);
            sink = sink + tensor_at(oic, 0);
        }}
        t8c = now_ms() - t1c;
        let t2 = now_ms();
        for rr in 0..{reps} {{
            let ss = gdn_scan(q, k, v, wb, wa);
            sink = sink + tensor_at(ss, 0);
        }}
        tsc = now_ms() - t2;
    }}
    println("F32_US=", t32 * 1000.0 / {reps}.0);
    println("I8_US=", t8 * 1000.0 / {reps}.0);
    println("I8C_US=", t8c * 1000.0 / {reps}.0);
    println("SCAN_US=", tsc * 1000.0 / {reps}.0);
    println("REPS=", {float(reps)});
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


def stage_tree(args):
    cc_env = dict(os.environ)
    if args.cc:
        cc_env["KERNAC_CC"] = args.cc
    doc = load_prev(args.out) if args.merge else base_doc(args)
    for key in base_doc(args):
        if key not in doc:
            doc[key] = base_doc(args)[key]
    doc["date_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    doc["git_commit"] = cl.git_info()[0]
    doc.setdefault("tree_micro", {})
    runs = Path(args.runs_dir)
    for shp in [x.strip() for x in args.tree_shapes.split(",") if x.strip()]:
        if shp == "chain16":
            shape, N = "chain", 16
        elif shp.startswith("bin"):
            shape, N = "bin", int(shp[3:])
        elif shp.startswith("chain"):
            shape, N = "chain", int(shp[5:])
        else:
            raise ValueError(f"unknown tree shape {shp}")
        for kind in [x.strip() for x in args.tree_kinds.split(",") if x.strip()]:
            cell_key = f"{shp}_{kind}"
            mdir = runs / f"V180MICRO_tree_{shp}_{kind}"
            mdir.mkdir(parents=True, exist_ok=True)
            src_path = mdir / "micro.krn"
            src_path.write_text(gen_tree_micro(shape, N, kind), encoding="utf-8")
            b = mdir / "micro.bin"
            build_kernac(args.new_kernac, src_path, b, cc_env, args.cc)
            cell = doc["tree_micro"].setdefault(cell_key, {"trials": []})
            cell["trials"] = []
            cell.update({"shape": shape, "N": N, "H": 4, "dh": 16, "kind": kind})
            arms = [("avx512", {"KERNA_THREADS": "1"}),
                    ("scalar", {"KERNA_THREADS": "1", "KERNA_SIMD": "scalar"})]
            for trial in range(args.trials):
                order = list(arms) if trial % 2 == 0 else list(reversed(arms))
                for arm, extra in order:
                    env = dict(cc_env)
                    env.update(extra)
                    la_b = loadavg()
                    rc, out, err, wall, rss = cl.wait4_run([str(b)], env=env, timeout=900)
                    la_a = loadavg()
                    kv = cl.parse_kv(out) if rc == 0 else {}
                    rec = {"trial": trial, "arm": arm, "rc": rc,
                           "f32_us": kv.get("F32_US"), "i8_us": kv.get("I8_US"),
                           "i8c_us": kv.get("I8C_US"), "scan_us": kv.get("SCAN_US"),
                           "slots": int(kv["SLOTS"]) if "SLOTS" in kv else None,
                           "i8_maxdiff": kv.get("I8_MAXDIFF"), "i8_mae": kv.get("I8_MAE"),
                           "i8_rel_l2_sq": kv.get("I8_REL_L2_SQ"),
                           "i8c_maxdiff": kv.get("I8C_MAXDIFF"), "i8c_mae": kv.get("I8C_MAE"),
                           "i8c_rel_l2_sq": kv.get("I8C_REL_L2_SQ"),
                           "stack_f32_bytes": kv.get("STACK_F32_BYTES"),
                           "stack_i8_bytes": kv.get("STACK_I8_BYTES"),
                           "stack_i8c_bytes": kv.get("STACK_I8C_BYTES"),
                           "load1_before": la_b, "load1_after": la_a,
                           "wall_s": wall, "rss_kb": rss}
                    cell["trials"].append(rec)
                    print(f"  tree_micro {cell_key} trial {trial + 1} {arm}: "
                          f"f32={rec['f32_us']} i8={rec['i8_us']} i8c={rec['i8c_us']} scan={rec['scan_us']} us "
                          f"i8_relL2sq={rec['i8_rel_l2_sq']} i8c_relL2sq={rec['i8c_rel_l2_sq']} "
                          f"load1={la_b}->{la_a}", flush=True)

            def best_t(arm, field):
                xs = [r[field] for r in cell["trials"]
                      if r["arm"] == arm and r["rc"] == 0 and r[field] is not None]
                return min(xs) if xs else None

            first = next((r for r in cell["trials"] if r["rc"] == 0 and r["i8c_maxdiff"] is not None), None)
            slots = next((r["slots"] for r in cell["trials"] if r["slots"] is not None), None)
            cell["slots"] = slots
            cell["peak_states"] = (slots + 1) if slots is not None else None
            cell["naive_states"] = N
            cell["state_f32_bytes"] = 4 * 16 * 16 * 4
            cell["slot_f32_bytes"] = 4096
            cell["slot_i8_bytes"] = 1040
            cell["slot_i8c_bytes"] = 1280
            cell["slots_f32_bytes"] = (slots + 1) * 4096 if slots is not None else None
            cell["slots_i8_bytes"] = (4096 + slots * 1040) if slots is not None else None
            cell["slots_i8c_bytes"] = (4096 + slots * 1280) if slots is not None else None
            cell["naive_bytes"] = N * 4096
            if slots is not None:
                cell["per_slot_x_i8c"] = 4096.0 / 1280.0
                cell["per_slot_x_i8"] = 4096.0 / 1040.0
                cell["total_state_x_f32_vs_i8c"] = cell["slots_f32_bytes"] / cell["slots_i8c_bytes"]
                cell["total_state_x_f32_vs_i8"] = cell["slots_f32_bytes"] / cell["slots_i8_bytes"]
                cell["saving_vs_naive_f32_x"] = cell["naive_bytes"] / cell["slots_f32_bytes"]
                cell["saving_vs_naive_i8c_x"] = cell["naive_bytes"] / cell["slots_i8c_bytes"]
                cell["saving_vs_naive_i8_x"] = cell["naive_bytes"] / cell["slots_i8_bytes"]
            if first is not None:
                cell["accuracy"] = {
                    "i8_max_abs": first["i8_maxdiff"], "i8_mae": first["i8_mae"],
                    "i8_rel_l2_sq": first["i8_rel_l2_sq"],
                    "i8_rel_l2": (first["i8_rel_l2_sq"] ** 0.5) if first["i8_rel_l2_sq"] is not None else None,
                    "i8c_max_abs": first["i8c_maxdiff"], "i8c_mae": first["i8c_mae"],
                    "i8c_rel_l2_sq": first["i8c_rel_l2_sq"],
                    "i8c_rel_l2": (first["i8c_rel_l2_sq"] ** 0.5) if first["i8c_rel_l2_sq"] is not None else None,
                }
                if first["i8c_rel_l2_sq"]:
                    cell["accuracy"]["rel_l2_gain_x"] = (first["i8_rel_l2_sq"] / first["i8c_rel_l2_sq"]) ** 0.5
            for arm, _ in arms:
                cell[arm] = {f: best_t(arm, f) for f in ("f32_us", "i8_us", "i8c_us", "scan_us")}
            va, vs = cell["avx512"], cell["scalar"]
            if va.get("f32_us") and va.get("i8_us"):
                cell["i8_over_f32_avx"] = va["i8_us"] / va["f32_us"]
            if va.get("f32_us") and va.get("i8c_us"):
                cell["i8c_over_f32_avx"] = va["i8c_us"] / va["f32_us"]
            if va.get("i8c_us") and va.get("i8_us"):
                cell["i8c_over_i8_avx"] = va["i8c_us"] / va["i8_us"]
            if va.get("f32_us") and va.get("scan_us"):
                cell["f32_over_scan_avx"] = va["f32_us"] / va["scan_us"]
            if va.get("i8c_us") and va.get("scan_us"):
                cell["i8c_over_scan_avx"] = va["i8c_us"] / va["scan_us"]
            if vs.get("f32_us") and vs.get("i8c_us"):
                cell["i8c_over_f32_scalar"] = vs["i8c_us"] / vs["f32_us"]
            if va.get("i8c_us") and vs.get("i8c_us"):
                cell["avx_vs_scalar_i8c_x"] = vs["i8c_us"] / va["i8c_us"]
            if va.get("f32_us") and vs.get("f32_us"):
                cell["avx_vs_scalar_f32_x"] = vs["f32_us"] / va["f32_us"]
            Path(args.out).write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"wrote {args.out} (stage tree)")


def stage_finalize(args):
    src = load_prev(args.out)
    parity = load_prev(args.parity_json)
    tests = load_prev(args.tests_json)
    release = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kerna_version": "1.8.0",
        "baseline_compared": src.get("baseline_compared"),
        "new_kernac": src.get("new_kernac"),
        "hardware": src.get("hardware"),
        "git_commit": src.get("git_commit"),
        "load_note": src.get("load_note"),
        "source": "harness/bench_v180.py",
        "raw_file": rel(args.out),
        "parity_file": rel(args.parity_json),
        "tree_micro": src.get("tree_micro", {}),
        "variant_summary": parity.get("variant_summary", {}),
        "outlier_pattern_probe": parity.get("outlier_pattern_probe", {}),
        "fixtures": parity.get("fixtures", {}),
        "parity_rows": len(parity.get("rows", [])),
        "parity_max_abs_diff": parity.get("max_abs_diff"),
        "parity_max_abs_diff_torch": parity.get("max_abs_diff_torch"),
        "parity_max_abs_diff_numpy": parity.get("max_abs_diff_numpy"),
        "quantized_parity_note": parity.get("quantized_parity_note"),
        "numpy_available": parity.get("numpy_available"),
        "torch_available": parity.get("torch_available"),
        "unit_test_summary": {
            "passed": tests.get("passed"), "failures": tests.get("failures"),
            "sections": 21,
            "v18": tests.get("v18"),
            "v18_nopthread": tests.get("v18_nopthread"),
            "v18_memplan": tests.get("v18_memplan"),
            "v18_example": tests.get("v18_example"),
            "v18_parity": {k: tests.get("v18_parity", {}).get(k)
                           for k in ("ran", "passed", "rows", "max_abs_diff",
                                     "max_abs_diff_torch", "max_abs_diff_numpy")},
            "compile_fail_passed": sum(1 for x in tests.get("compile_fail", []) if x.get("passed")),
            "compile_fail_total": len(tests.get("compile_fail", [])),
            "grad_fixtures": len(tests.get("grad_verify", [])),
        },
        "test_summary_file": rel(args.tests_json),
    }
    Path(args.release_out).write_text(json.dumps(release, indent=2), encoding="utf-8")

    rj_path = Path(args.results_json)
    if rj_path.exists():
        rj = json.loads(rj_path.read_text(encoding="utf-8"))
        rj["v1_8_0_release_bench"] = {
            "date_utc": release["date_utc"], "kerna_version": "1.8.0",
            "baseline_compared": release["baseline_compared"],
            "hardware": release["hardware"], "git_commit": release["git_commit"],
            "load_note": release["load_note"], "source": release["source"],
            "release_file": rel(args.release_out), "raw_file": rel(args.out),
            "parity_file": release["parity_file"],
            "tree_micro": release["tree_micro"],
            "variant_summary": release["variant_summary"],
            "outlier_pattern_probe": release["outlier_pattern_probe"],
            "fixtures": release["fixtures"],
            "parity_rows": release["parity_rows"],
            "parity_max_abs_diff": release["parity_max_abs_diff"],
            "parity_max_abs_diff_torch": release["parity_max_abs_diff_torch"],
            "parity_max_abs_diff_numpy": release["parity_max_abs_diff_numpy"],
            "quantized_parity_note": release["quantized_parity_note"],
            "numpy_available": release["numpy_available"],
            "torch_available": release["torch_available"],
            "unit_test_summary": release["unit_test_summary"],
        }
        rj_path.write_text(json.dumps(rj, indent=2), encoding="utf-8")
        print(f"embedded v1_8_0_release_bench into {args.results_json}")
    print(f"wrote {args.release_out}")


def main():
    ap = argparse.ArgumentParser(description="Kerna v1.8.0 benchmark harness")
    ap.add_argument("--stage", choices=["tree", "finalize"], default="tree")
    ap.add_argument("--new-kernac", default=str(ROOT / "kernac"))
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--tree-shapes", default=",".join(TREE_SHAPES))
    ap.add_argument("--tree-kinds", default=",".join(TREE_KINDS))
    ap.add_argument("--runs-dir", default=str(HARNESS / "runs"))
    ap.add_argument("--out", default=str(HARNESS / "v180_bench_results.json"))
    ap.add_argument("--release-out", default=str(ROOT / "benchmarks" / "v180_release_results.json"))
    ap.add_argument("--results-json", default=str(ROOT / "benchmarks" / "results.json"))
    ap.add_argument("--parity-json", default=str(HARNESS / "v180_parity.json"))
    ap.add_argument("--tests-json", default=str(HARNESS / "tests_v180.json"))
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.stage == "tree":
        stage_tree(args)
    else:
        stage_finalize(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
