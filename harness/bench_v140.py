#!/usr/bin/env python3
"""Kerna v1.4.0 benchmark harness: parallel top-k/argmax tournament +
sample_topk_topp sampling chain + TreeStack GDN tree verification.

Everything is compiled and run locally on CPU (0 KRW, no paid compute).

Stages (each merges into --out, harness/v140_bench_results.json):

  topk     : isolated microbenchmarks on [1, V] logits (V = 8192, 16384,
             32768, 65536, 131072, 200000): top_k_idx(k=40), argmax,
             sample_topk_topp(k=40, top_p=0.9, temp=0.8, seed=1234).
             Arms: KERNA_THREADS 1 (single-thread baseline), 2 and 4 with the
             compiled default thresholds (65536), and a 4-thread "force"
             arm (KERNA_V14_TOPK_PAR_MIN_V=1 / KERNA_V14_ARGMAX_PAR_MIN_V=1)
             that runs the parallel tournament even at small V -> threshold
             crossover evidence. Interleaved trials; /proc/loadavg 1-min
             recorded before/after every run.
  tree     : gdn_verify_tree vs sequential gdn_scan on the same inputs for
             perfect binary draft trees N = 31, 63, 127, 255 (H=4, dh=16)
             and a 16-node chain, in AVX-512 and KERNA_SIMD=scalar modes:
             us/call, slots (= E0-1), peak states, naive per-node-clone
             bytes vs our stack bytes, RSS.
  finalize : builds benchmarks/v140_release_results.json from the merged raw
             results + harness/v140_parity.json + harness/tests_v140.json and
             embeds v1_4_0_release_bench into benchmarks/results.json.

Usage:
  python3 tests/run_tests.py --threads 4 --json-out harness/tests_v140.json
  python3 tests/test_v14_parity.py --threads 4 --json-out harness/v140_parity.json
  python3 harness/bench_v140.py --stage topk
  python3 harness/bench_v140.py --stage tree
  python3 harness/bench_v140.py --stage finalize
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

V130_COMMIT = "283b4af"
VOCABS = (8192, 16384, 32768, 65536, 131072, 200000, 1048576, 4194304, 8388608, 16777216)
TREE_SHAPES = ("bin31", "bin63", "bin127", "bin255", "chain16")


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


def compiled_thresholds():
    import re
    out = {}
    try:
        txt = (ROOT / "runtime" / "kerna.h").read_text(encoding="utf-8")
        for name in ("KERNA_V14_TOPK_PAR_MIN_V", "KERNA_V14_ARGMAX_PAR_MIN_V"):
            m = re.search(rf"#define {name} (\d+)", txt)
            if m:
                out[name.lower()] = int(m.group(1))
    except Exception:
        pass
    return out


def base_doc(args):
    return {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kerna_version": "1.4.0",
        "baseline_compared": (f"v1.3.0 (commit {V130_COMMIT}) single-thread "
                              "top_k_idx / argmax scan; same binary"),
        "new_kernac": str(args.new_kernac),
        "hardware": {
            "cpu_model": next((ln.split(":", 1)[1].strip()
                               for ln in Path("/proc/cpuinfo").read_text().splitlines()
                               if ln.lower().startswith("model name")), "x86_64"),
            "logical_cpus": os.cpu_count(),
            "platform": platform.platform(),
        },
        "load_note": ("Shared 4-vCPU host. Every run records /proc/loadavg 1-min BEFORE and AFTER; "
                      "never compare rows across different load windows. Repeated trials are listed "
                      "per arm. The tree kernel is single-threaded; gdn_scan uses the pool only when "
                      "T*H*dh*dh >= 200000 (not reached at N<=255) -> 1T/4T mostly host noise."),
        "git_commit": cl.git_info()[0],
        "compiled_thresholds": compiled_thresholds(),
        "source": "harness/bench_v140.py",
        "topk_micro": {},
        "tree_micro": {},
    }


def doc_from_prev(args):
    out = load_prev(args.out) if args.merge else {}
    doc = base_doc(args)
    for k, v in out.items():
        if k not in doc:
            doc[k] = v
    doc["topk_micro"] = out.get("topk_micro", doc["topk_micro"])
    doc["tree_micro"] = out.get("tree_micro", doc["tree_micro"])
    return doc


def run_checked(binpath, env, timeout=900):
    la_before = loadavg()
    rc, out, err, wall, rss = cl.wait4_run([str(binpath)], env=env, timeout=timeout)
    la_after = loadavg()
    kv = cl.parse_kv(out) if rc == 0 else {}
    return rc, kv, wall, rss, la_before, la_after, err


def build_kernac(kernac, src_path, outbin, cc_env, cc):
    cmd = [str(kernac), "build", str(src_path), "-o", str(outbin)]
    if cc:
        cmd += ["--cc", cc]
    rc, out, err, wall, _ = cl.wait4_run(cmd, env=cc_env, timeout=600)
    if rc != 0:
        raise RuntimeError(f"build failed {src_path}: {(err or out)[-800:]}")


# --------------------------------------------------------------------------- topk
def gen_topk_micro(vocab, k):
    if vocab <= 16384:
        reps = 800
    elif vocab <= 32768:
        reps = 500
    elif vocab <= 65536:
        reps = 300
    elif vocab <= 131072:
        reps = 200
    elif vocab <= 200000:
        reps = 150
    elif vocab <= 1048576:
        reps = 40
    elif vocab <= 4194304:
        reps = 15
    elif vocab <= 8388608:
        reps = 8
    else:
        reps = 5
    return f"""// Auto-generated by harness/bench_v140.py: top_k_idx / argmax / sample_topk_topp on [1, {vocab}]
fn main() -> i32 {{
    let mut sink: f32 = 0.0;
    let mut tt: f64 = 0.0;
    let mut ta: f64 = 0.0;
    let mut ts: f64 = 0.0;
    arena {{
        let x: Tensor<f32, [1, {vocab}]> = rand(9401, 3.0);
        let w0 = top_k_idx(x, {k});
        let a0 = argmax(x);
        let s0 = sample_topk_topp(x, {k}, 0.9, 0.8, 1234);
        sink = sink + tensor_at(w0, 0) + i2f(a0) + tensor_at(s0, 0);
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
        let t2 = now_ms();
        for rr in 0..{reps} {{
            let sm = sample_topk_topp(x, {k}, 0.9, 0.8, 1234);
            sink = sink + tensor_at(sm, 0);
        }}
        ts = now_ms() - t2;
    }}
    println("TOPK_US=", tt * 1000.0 / {reps}.0);
    println("ARGMAX_US=", ta * 1000.0 / {reps}.0);
    println("SAMPLE_US=", ts * 1000.0 / {reps}.0);
    println("REPS=", {float(reps)});
    println("SINK=", sink);
    return 0;
}}
"""


def stage_topk(args):
    cc_env = dict(os.environ)
    if args.cc:
        cc_env["KERNAC_CC"] = args.cc
    doc = doc_from_prev(args)
    doc["date_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    runs = Path(args.runs_dir)
    for vocab in [int(x) for x in args.vocabs.split(",") if x.strip()]:
        key = f"V{vocab}"
        mdir = runs / f"V140MICRO_topk_{key}"
        mdir.mkdir(parents=True, exist_ok=True)
        src_path = mdir / "micro.krn"
        src_path.write_text(gen_topk_micro(vocab, args.topk_k), encoding="utf-8")
        b = mdir / "micro.bin"
        build_kernac(args.new_kernac, src_path, b, cc_env, args.cc)
        cell = doc["topk_micro"].setdefault(key, {"trials": []})
        cell["trials"] = []
        cell["vocab"] = vocab
        cell["k"] = args.topk_k
        arms = [
            ("1T", {"KERNA_THREADS": "1"}),
            ("2T", {"KERNA_THREADS": "2"}),
            ("4T", {"KERNA_THREADS": "4"}),
            ("4T_force_par", {"KERNA_THREADS": "4",
                              "KERNA_V14_TOPK_PAR_MIN_V": "1",
                              "KERNA_V14_ARGMAX_PAR_MIN_V": "1"}),
        ]
        for trial in range(args.trials):
            order = list(arms) if trial % 2 == 0 else list(reversed(arms))
            for arm, extra in order:
                env = dict(cc_env)
                env.update(extra)
                rc, kv, wall, rss, la_b, la_a, err = run_checked(b, env)
                rec = {"trial": trial, "arm": arm, "rc": rc,
                       "topk_us": float(kv["TOPK_US"]) if kv.get("TOPK_US") else None,
                       "argmax_us": float(kv["ARGMAX_US"]) if kv.get("ARGMAX_US") else None,
                       "sample_us": float(kv["SAMPLE_US"]) if kv.get("SAMPLE_US") else None,
                       "load1_before": la_b, "load1_after": la_a, "wall_s": wall, "rss_kb": rss}
                cell["trials"].append(rec)
                print(f"  topk_micro {key} trial {trial + 1} {arm}: "
                      f"topk={rec['topk_us']} argmax={rec['argmax_us']} sample={rec['sample_us']} us "
                      f"load1={la_b}->{la_a}", flush=True)

        def best_t(arm, field):
            xs = [r[field] for r in cell["trials"]
                  if r["arm"] == arm and r["rc"] == 0 and r[field] is not None]
            return min(xs) if xs else None

        for arm, _ in arms:
            cell[arm] = {f: best_t(arm, f) for f in ("topk_us", "argmax_us", "sample_us")}
        b1 = cell["1T"]
        for arm, _ in arms[1:]:
            ba = cell[arm]
            cell[f"speedup_vs_1T_{arm}"] = {
                f: (b1[f] / ba[f] if b1.get(f) and ba.get(f) else None)
                for f in ("topk_us", "argmax_us", "sample_us")}
        Path(args.out).write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"wrote {args.out} (stage topk)")


# --------------------------------------------------------------------------- tree
def gen_tree_micro(shape, N):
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
        par_code = "for i in 1..%d { tensor_set(par, i, i2f(i - 1)); }" % N
    else:
        par_code = "for i in 1..%d { tensor_set(par, i, i2f((i - 1) / 2)); }" % N
    return f"""// Auto-generated by harness/bench_v140.py: gdn_verify_tree vs gdn_scan ({shape} N={N})
fn main() -> i32 {{
    let mut sink: f32 = 0.0;
    let mut ttree: f64 = 0.0;
    let mut tscan: f64 = 0.0;
    arena {{
        let q: Tensor<f32, [{N}, 64]> = rand(9411, 0.4);
        let k: Tensor<f32, [{N}, 64]> = rand(9412, 0.4);
        let v: Tensor<f32, [{N}, 64]> = rand(9413, 0.4);
        let wb: Tensor<f32, [{N}, 4]> = rand(9414, 0.5);
        let wa: Tensor<f32, [{N}, 4]> = rand(9415, 0.5);
        let par: Tensor<f32, [{N}]> = zeros();
        tensor_set(par, 0, -1.0);
        {par_code}
        let st0: Tensor<f32, [4, 256]> = zeros();
        let o0 = gdn_verify_tree(q, k, v, wb, wa, par, st0);
        let sc0 = gdn_scan(q, k, v, wb, wa);
        sink = sink + tensor_at(o0, 0) + tensor_at(sc0, 0);
        let slots = gdn_tree_slots(par);
        println("SLOTS=", i2f(slots));
        let t0 = now_ms();
        for rr in 0..{reps} {{
            let oo = gdn_verify_tree(q, k, v, wb, wa, par, st0);
            sink = sink + tensor_at(oo, 0);
        }}
        ttree = now_ms() - t0;
        let t1 = now_ms();
        for rr in 0..{reps} {{
            let ss = gdn_scan(q, k, v, wb, wa);
            sink = sink + tensor_at(ss, 0);
        }}
        tscan = now_ms() - t1;
    }}
    println("TREE_US=", ttree * 1000.0 / {reps}.0);
    println("SCAN_US=", tscan * 1000.0 / {reps}.0);
    println("REPS=", {float(reps)});
    println("SINK=", sink);
    return 0;
}}
"""


def stage_tree(args):
    cc_env = dict(os.environ)
    if args.cc:
        cc_env["KERNAC_CC"] = args.cc
    doc = doc_from_prev(args)
    doc["date_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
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
        mdir = runs / f"V140MICRO_tree_{shp}"
        mdir.mkdir(parents=True, exist_ok=True)
        src_path = mdir / "micro.krn"
        src_path.write_text(gen_tree_micro(shape, N), encoding="utf-8")
        b = mdir / "micro.bin"
        build_kernac(args.new_kernac, src_path, b, cc_env, args.cc)
        cell = doc["tree_micro"].setdefault(shp, {"trials": []})
        cell["trials"] = []
        cell["N"] = N
        cell["shape"] = shape
        cell["H"] = 4
        cell["dh"] = 16
        arms = [("avx512", {"KERNA_THREADS": "1"}),
                ("scalar", {"KERNA_THREADS": "1", "KERNA_SIMD": "scalar"})]
        for trial in range(args.trials):
            order = list(arms) if trial % 2 == 0 else list(reversed(arms))
            for arm, extra in order:
                env = dict(cc_env)
                env.update(extra)
                rc, kv, wall, rss, la_b, la_a, err = run_checked(b, env)
                rec = {"trial": trial, "arm": arm, "rc": rc,
                       "tree_us": float(kv["TREE_US"]) if kv.get("TREE_US") else None,
                       "scan_us": float(kv["SCAN_US"]) if kv.get("SCAN_US") else None,
                       "slots": int(kv["SLOTS"]) if "SLOTS" in kv else None,
                       "load1_before": la_b, "load1_after": la_a, "wall_s": wall, "rss_kb": rss}
                cell["trials"].append(rec)
                print(f"  tree_micro {shp} trial {trial + 1} {arm}: "
                      f"tree={rec['tree_us']} scan={rec['scan_us']} us slots={rec['slots']} "
                      f"load1={la_b}->{la_a}", flush=True)

        def best_t(arm, field):
            xs = [r[field] for r in cell["trials"]
                  if r["arm"] == arm and r["rc"] == 0 and r[field] is not None]
            return min(xs) if xs else None

        slots = next((r["slots"] for r in cell["trials"] if r["slots"] is not None), None)
        cell["slots"] = slots
        cell["peak_states"] = (slots + 1) if slots is not None else None
        cell["naive_states"] = N
        cell["state_bytes"] = 4 * 16 * 16 * 4
        cell["stack_bytes"] = (slots + 1) * cell["state_bytes"] if slots is not None else None
        cell["naive_bytes"] = N * cell["state_bytes"]
        cell["saving_x"] = (N / (slots + 1)) if slots is not None else None
        for arm, _ in arms:
            cell[arm] = {"tree_us": best_t(arm, "tree_us"), "scan_us": best_t(arm, "scan_us")}
        va, vs = cell["avx512"], cell["scalar"]
        cell["avx_vs_scan_x"] = (vs.get("scan_us") / va["tree_us"]
                                 if va.get("tree_us") and vs.get("scan_us") else None)
        cell["avx_vs_scalar_tree_x"] = (vs.get("tree_us") / va["tree_us"]
                                        if va.get("tree_us") and vs.get("tree_us") else None)
        Path(args.out).write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"wrote {args.out} (stage tree)")


# --------------------------------------------------------------------------- finalize
def stage_finalize(args):
    src = load_prev(args.out)
    parity = load_prev(args.parity_json)
    tests = load_prev(args.tests_json)
    release = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kerna_version": "1.4.0",
        "baseline_compared": src.get("baseline_compared"),
        "new_kernac": src.get("new_kernac"),
        "hardware": src.get("hardware"),
        "git_commit": src.get("git_commit"),
        "load_note": src.get("load_note"),
        "compiled_thresholds": src.get("compiled_thresholds"),
        "source": "harness/bench_v140.py",
        "raw_file": rel(args.out),
        "parity_file": rel(args.parity_json),
        "topk_micro": src.get("topk_micro", {}),
        "tree_micro": src.get("tree_micro", {}),
        "parity_rows": len(parity.get("rows", [])),
        "parity_max_abs_diff": parity.get("max_abs_diff"),
        "numpy_available": parity.get("numpy_available"),
        "torch_available": parity.get("torch_available"),
        "tree_memory": parity.get("tree_memory", {}),
        "unit_test_summary": {
            "passed": tests.get("passed"), "failures": tests.get("failures"),
            "sections": 17,
            "v14": tests.get("v14"),
            "v14_nopthread": tests.get("v14_nopthread"),
            "v14_memplan": tests.get("v14_memplan"),
            "v14_parity": {k: tests.get("v14_parity", {}).get(k)
                           for k in ("ran", "passed", "rows", "max_abs_diff")},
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
        rj["v1_4_0_release_bench"] = {
            "date_utc": release["date_utc"], "kerna_version": "1.4.0",
            "baseline_compared": release["baseline_compared"],
            "hardware": release["hardware"], "git_commit": release["git_commit"],
            "load_note": release["load_note"],
            "compiled_thresholds": release["compiled_thresholds"],
            "source": release["source"],
            "release_file": rel(args.release_out), "raw_file": rel(args.out),
            "parity_file": release["parity_file"],
            "topk_micro": release["topk_micro"],
            "tree_micro": release["tree_micro"],
            "parity_rows": release["parity_rows"],
            "parity_max_abs_diff": release["parity_max_abs_diff"],
            "numpy_available": release["numpy_available"],
            "torch_available": release["torch_available"],
            "tree_memory": release["tree_memory"],
            "unit_test_summary": release["unit_test_summary"],
        }
        rj_path.write_text(json.dumps(rj, indent=2), encoding="utf-8")
        print(f"embedded v1_4_0_release_bench into {args.results_json}")
    print(f"wrote {args.release_out}")


def main():
    ap = argparse.ArgumentParser(description="Kerna v1.4.0 benchmark harness")
    ap.add_argument("--stage", choices=["topk", "tree", "finalize"], default="topk")
    ap.add_argument("--new-kernac", default=str(ROOT / "kernac"))
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--vocabs", default=",".join(str(v) for v in VOCABS))
    ap.add_argument("--topk-k", type=int, default=40)
    ap.add_argument("--tree-shapes", default=",".join(TREE_SHAPES))
    ap.add_argument("--runs-dir", default=str(HARNESS / "runs"))
    ap.add_argument("--out", default=str(HARNESS / "v140_bench_results.json"))
    ap.add_argument("--release-out", default=str(ROOT / "benchmarks" / "v140_release_results.json"))
    ap.add_argument("--results-json", default=str(ROOT / "benchmarks" / "results.json"))
    ap.add_argument("--parity-json", default=str(HARNESS / "v140_parity.json"))
    ap.add_argument("--tests-json", default=str(HARNESS / "tests_v140.json"))
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.stage == "topk":
        stage_topk(args)
    elif args.stage == "tree":
        stage_tree(args)
    else:
        stage_finalize(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
