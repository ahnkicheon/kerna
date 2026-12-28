#!/usr/bin/env python3
"""Kerna test suite runner.

Covers:
  1. general-purpose runtime test (recursion, structs, arrays, loops, arena)
  2. compile-fail tests (shape mismatch + mutability diagnostics)
  3. finite-difference gradient verification (--verify-grad) on all ops + examples
  4. numerical parity against PyTorch (when TORCH_PYTHON / torch is available)

Usage:
  python3 tests/run_tests.py [--cc /path/to/zig|gcc] [--threads 4] [--json-out out.json]
Env:
  KERNAC_CC          C compiler (gcc/clang/zig)
  TORCH_PYTHON       Python interpreter that has torch (for parity)
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNAC = str(ROOT / "kernac")


def run(cmd, env=None, timeout=300):
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", default=os.environ.get("KERNAC_CC"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json-out")
    args = ap.parse_args()

    base_env = dict(os.environ)
    if args.cc:
        base_env["KERNAC_CC"] = args.cc
    base_env["KERNA_THREADS"] = str(args.threads)
    results = {"cc": args.cc or base_env.get("KERNAC_CC", "auto"), "threads": args.threads,
               "general": {}, "compile_fail": [], "grad_verify": [], "parity": {}}
    failures = []

    with tempfile.TemporaryDirectory(prefix="kerna-tests-") as td:
        td = Path(td)
        # 1) general purpose
        print("== [1/4] general-purpose runtime test ==")
        src = ROOT / "tests" / "test_general.krn"
        outbin = td / "test_general"
        p = run([KERNAC, "build", str(src), "-o", str(outbin)], env=base_env)
        expected = [
            "fib(10)=55",
            "p=3,4",
            "p.x=13",
            "sum=15 arr2=30",
            "area=20",
            "acc=18",
            "tmp=3",
            "tile_sum=28",
            "branch-ok",
        ]
        got_lines = [ln.strip() for ln in p.stdout.splitlines() if not ln.startswith(("emitted", "built:"))]
        if p.returncode != 0:
            failures.append("general build failed")
            print(p.stderr)
        else:
            r = run([str(outbin)], env=base_env)
            got = [ln.strip() for ln in r.stdout.splitlines()]
            ok = (r.returncode == 0 and got == expected)
            results["general"] = {"passed": ok, "expected": expected, "actual": got}
            print("\n".join(got))
            print("GENERAL_PASS" if ok else "GENERAL_FAIL")
            if not ok:
                failures.append("general output mismatch")

        # 2) compile-fail tests
        print("\n== [2/4] compile-fail diagnostics (shape + mutability) ==")
        expected_fail = [
            ("shape_fail_matmul.krn", "shape mismatch in matmul", 5),
            ("shape_fail_add.krn", "shape mismatch in add", 5),
            ("shape_fail_bias.krn", "shape mismatch in add", 5),
            ("shape_fail_mse.krn", "shape mismatch in mse_loss", 5),
            ("shape_fail_return.krn", "return type mismatch", 4),
            ("shape_fail_grad_output.krn", "must return a scalar loss", 3),
            ("immutable_assign.krn", "cannot assign to immutable", 4),
            ("shape_fail_rank.krn", "requires rank-2 tensors", 5),
        ]
        for fname, needle, line in expected_fail:
            fpath = ROOT / "tests" / "compile_fail" / fname
            r = run([KERNAC, "check", str(fpath)], env=base_env)
            err = r.stderr.strip()
            ok = (r.returncode != 0 and needle in err and f":{line}:" in err)
            results["compile_fail"].append({
                "file": fname, "passed": ok, "exit_code": r.returncode,
                "expected": needle, "diagnostic": err,
            })
            print(f"{'PASS' if ok else 'FAIL'}  {fname}: {err}")
            if not ok:
                failures.append(f"compile-fail {fname}")

        # 3) gradient verification
        print("\n== [3/4] finite-difference gradient verification (tolerance 1e-3) ==")
        grad_targets = [
            ("tests/grad_ops.krn", "all tensor ops"),
            ("examples/mlp_train.krn", "MLP ReLU/AdamW example"),
            ("examples/transformer_block.krn", "Transformer block example"),
        ]
        for rel, label in grad_targets:
            outbin = td / ("verify_" + Path(rel).stem)
            r = run([KERNAC, "verify-grad", str(ROOT / rel), "-o", str(outbin),
                     "--threads", str(args.threads)], env=base_env)
            lines = [ln for ln in r.stdout.splitlines() if ln.startswith("VERIFY_GRAD")]
            max_errs = []
            all_pass = (r.returncode == 0 and "ALL_GRAD_CHECKS_PASSED" in r.stdout)
            for ln in lines:
                m = re.search(r"max_abs_err=([0-9.eE+-]+)", ln)
                if m:
                    max_errs.append(float(m.group(1)))
                if "PASS" not in ln:
                    all_pass = False
            overall_max = max(max_errs) if max_errs else None
            results["grad_verify"].append({
                "file": rel, "label": label, "passed": all_pass,
                "functions": len(lines), "max_abs_err": overall_max,
                "output": lines,
            })
            print(f"{'PASS' if all_pass else 'FAIL'}  {rel} ({label}): {len(lines)} @grad fns, max_abs_err={overall_max}")
            for ln in lines:
                print("   " + ln)
            if not all_pass:
                print(r.stderr)
                failures.append(f"grad verify {rel}")

        # 4) PyTorch parity
        print("\n== [4/4] PyTorch numerical parity ==")
        torch_py = os.environ.get("TORCH_PYTHON")
        candidates = [torch_py] if torch_py else []
        candidates += [sys.executable]
        parity_ok = False
        parity_skipped = True
        for py in candidates:
            if not py:
                continue
            chk = run([py, "-c", "import torch"])
            if chk.returncode != 0:
                continue
            parity_skipped = False
            cmd = [py, str(ROOT / "tests" / "test_parity.py"), "--kernac", KERNAC,
                   "--threads", str(args.threads)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env)
            print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "(no output)")
            for ln in r.stdout.splitlines():
                if any(ln.startswith(k) for k in ("PyTorch ", "max_loss", "metric", "INITIAL", "GRAD", "LOSS_STEP")):
                    print("   " + ln)
            parity_ok = (r.returncode == 0)
            if not parity_ok:
                print(r.stderr)
                failures.append("parity")
            results["parity"] = {"ran": True, "passed": parity_ok, "python": py}
            break
        if parity_skipped:
            print("SKIP: torch not available (set TORCH_PYTHON to a Python with torch)")
            results["parity"] = {"ran": False, "passed": False, "reason": "torch not available"}
        results["passed"] = len(failures) == 0
        results["failures"] = failures
        print("\n== SUMMARY ==")
        print("ALL_TESTS_PASSED" if not failures else "TESTS_FAILED: " + "; ".join(failures))
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(results, indent=2))
        return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
