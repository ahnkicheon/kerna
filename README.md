# Kerna

> **AI-generated experimental language / AI로 생성된 실험적 언어입니다.**
>
> **Feedback, bug reports, benchmark critiques, and PRs are warmly welcomed!**
> **피드백 · 버그 리포트 · 벤치마크 검증 · PR 대환영!**
>
> **License:** GNU AGPL-3.0-only + **additional "No Anthropic" restriction** in
> [`NOTICE.md`](NOTICE.md). Because of the entity-specific restriction, this project
> is **source-available, not strict OSI open-source** (AGPL-3.0 itself is OSI-approved,
> but OSI licenses cannot discriminate against specific entities). Please read
> [`NOTICE.md`](NOTICE.md) and [`LICENSE`](LICENSE).

**Kerna** is a brand-new general-purpose + AI-training programming language
(`.krn`, compiler `kernac`) that compiles ahead of time to **standalone C11** and
native executables. It has **no Python runtime, no garbage collector, and no
runtime autograd tape**. Its purpose is to explore whether a small, statically
typed language with compile-time shape checking, compile-time reverse-mode
autodiff, and deterministic arena memory can be extremely lean and fast for
small/medium CPU training loops.

> **v0.3.0 (Phase 3)** adds hand-written **AVX2+FMA f32 GEMM** and **AVX2 INT8
> W8A8 GEMM** microkernels (scalar fallback + runtime `KERNA_SIMD` A/B switch),
> **adaptive early-exit** inference (`examples/rsi_early_exit.krn`),
> **Net2Net function-preserving self-growth** (`net2net_grow_mlp` /
> `net2net_grow_swiglu` + `examples/rsi_self_grow.krn`), and a **3-generation
> automated RSI mutation loop** (`harness/rsi_loop.py` → `harness/ledger.jsonl`).
> See [v0.3.0 results](#v030--phase-3-avx2-kernels--rsi-primitives-cpu-s0-tiny)
> for the honest wins AND losses.
>
> **v0.2.0 (Phase 2)** adds default lightweight primitives — fused `swiglu`,
> `rope`, deterministic 4-head n-gram hash `engram_lookup` conditional memory,
> symmetric per-channel `int8_quant_eval` / `int8_dequant` PTQ inference,
> numerical-watchdog helpers, compile-time `--print-mem-plan`, the working
> `examples/kerna_arch_v2.krn` (looped shared core × k + SwiGLU + RoPE + Engram),
> and the Tesla-style closed-loop verification harness (`harness/closed_loop.py` →
> `harness/ledger.jsonl`). See
> [v0.2.0 closed-loop results](#v020--phase-2-primitives--closed-loop-results-cpu-s0-tiny).
>
> Honest framing: Kerna v0.3.0 is still an experimental compiler/language, not a
> mature replacement for PyTorch, JAX, Mojo, C++, or CUDA. "Beats PyTorch" below
> refers **only** to the measured v0.1.0 CPU cold-start, RSS, and small/medium f32
> training-loop cases on one machine — PyTorch is far broader and wins on large
> GEMMs/GPU/ecosystem. Every test, ablation, and benchmark number in this README
> was actually compiled and run on the local CPU; nothing was cherry-picked or
> invented. See [Honest limits](#honest-limits-and-what-is-not-claimed).

---

## What works today

| Area | Status |
|---|---|
| General-purpose C11-compiled language | ✅ functions, recursion, `let`/`mut`, `i32/i64/f32/f64/bool`, `if/else`, `while`, `for i in a..b`, arrays, structs, indexing, field assignment, `break`/`continue`, `arena { }`, `print`/`println`, `assert`, `now_ms()` |
| AI-native tensor type | ✅ `Tensor<f32, [M,N]>` / `Tensor<f32, [N]>`, **compile-time shape checking** with `file:line:col` errors |
| Tensor ops | ✅ `matmul`, `add`, `sub`, `mul` (+ broadcasting), `relu`, `gelu` (exact erf), `rmsnorm`, `softmax`, `transpose`, `scale`, `mse_loss`, `cross_entropy` (soft targets), `sgd`, `adamw`, `tensor_sum`, `tensor_at`, `tensor_set`, `i2f` |
| v0.3.0 primitives | ✅ AVX2+FMA f32 GEMM (8×8 register tile, KC=128 blocking, scalar tail) and AVX2 INT8 W8A8 GEMM (`_mm256_cvtepi8_epi16` + `_mm256_madd_epi16`), scalar fallback via `KERNA_SIMD=0|scalar`; `tensor_copy`, `net2net_grow_mlp`, `net2net_grow_swiglu`, `net2net_break_symmetry_mlp/swiglu`, `simd_available`, `simd_enabled`; runtime `KERNA_ENGRAM_HEADS=1..8` |
| v0.2.0 primitives | ✅ `swiglu(x, w_gate, w_up)`, `rope(x[, period])`, `engram_lookup(ids, table, gate)`, `int8_quant_eval(x, w)`, `int8_dequant(w)`, `max_abs`, `tensor_finite`, `isfinite`, `arena_peak` — all with compile-time shape checks and finite-difference `--verify-grad` |
| Static memory plan | ✅ `kernac check <file> --print-mem-plan` (also on `build` / `verify-grad`): persistent state, Engram table, AdamW heap, INT8 packed buffers, forward/gradient slabs, peak arena, estimated peak RSS |
| Closed-loop harness | ✅ `harness/closed_loop.py` + `harness/ledger.jsonl` (append-only) running real A0–A4 ablations on the CPU |
| RSI loop & experiments (v0.3.0) | ✅ `harness/rsi_loop.py` (3-generation propose → build → `--verify-grad` → train/eval → keep/reject loop, logs `parent_id`, `mutation_type`, `budget_flops`, `saved_flops_pct`, `verdict`, `git_commit`); `harness/rsi_experiments.py` (early-exit, Net2Net self-growth, LR sweep + LayerScale) |
| Static reverse-mode autodiff | ✅ `@grad(...)` functions compiled to straight-line C11 forward + fused reverse kernels; **zero runtime tape**; generated `<fn>_grad` returns `g.loss` and `g.d_<param>` |
| Arena memory | ✅ bump allocator, 64-byte alignment, `arena { }` + automatic per-loop-body mark/restore, **no `malloc`/`free` in the hot training loop** |
| Gradient verifier | ✅ `kernac verify-grad` emits/runs finite-difference checks automatically (`eps=1e-3`, tolerance `1e-3`) |
| CPU backend (tested) | ✅ portable C11 + persistent pthread pool + AVX2/FMA f32 & INT8 microkernels (v0.3.0) with exact scalar fallback; `-march=native -ffast-math` |
| CUDA backend (experimental) | ⚠️ `--backend cuda` emits a self-contained `.cu` kernel library + GPU self-test; **not compiled/run on a GPU by the author yet**; no full GPU autodiff lowering |
| PyTorch parity | ✅ identical seed/init/architecture MLP for 20 AdamW steps; max loss diff `4.84e-8`, max gradient-sum diff `5.96e-8` |
| Kaggle runner | ⚠️ `benchmarks/kaggle_t4_test.ipynb` + `benchmarks/kaggle_run.sh` are provided for a real T4 x2 / TPU v5e-8 run; **not yet executed on Kaggle by the author** |

## Architecture

```
 .krn source
     │
     ▼
 compiler/lexer.py ─► parser.py ─► sema.py
                                   │  name resolution, type checking,
                                   │  exact tensor shape/broadcast checking
                                   ▼
                           autodiff.py
                                   │  static SSA DAG plan for @grad functions
                                   ▼
                           codegen.py ──────────────► CudaCodegen (experimental .cu)
                                   │
                                   ▼
                     standalone C11 translation unit
                     + runtime/kerna.h (single-header runtime)
                                   │
                     gcc / clang / zig cc
                     -std=c11 -O3 -funroll-loops -march=native -ffast-math
                     -pthread -lm
                                   ▼
                     native executable (zero Python at runtime)
```

- Compiler: pure Python 3, **zero third-party dependencies** (`compiler/`).
- Runtime: pure C11 single header (`runtime/kerna.h`), no BLAS/MKL linkage, no OpenMP runtime dependency (the tested work-sharing implementation is a persistent pthread pool with static row partitioning; the authoring container had no `omp.h`).
- Generated binaries are small native executables (≈26–188 KB in our tests) that link libc/libm/pthread only.

## Quickstart

```bash
# 1) Compiler detection: gcc / clang / zig cc; or set KERNAC_CC=/path/to/zig
./kernac check examples/mlp_train.krn

# 2) Build and run the general-purpose example
./kernac build examples/general_prime.krn -o build/general_prime
./build/general_prime

# 3) Build and run full MLP training (200 steps, static autodiff + AdamW)
./kernac build examples/mlp_train.krn -o build/mlp_train
KERNA_THREADS=4 ./build/mlp_train

# 4) Automatic finite-difference gradient verification
./kernac verify-grad tests/grad_ops.krn -o build/grad_ops_verify --threads 4

# 5) Full test suite (general, compile-fail shapes, gradients, PyTorch parity)
TORCH_PYTHON=/path/to/python-with-torch python3 tests/run_tests.py --threads 4

# 6) Honest head-to-head benchmarks (writes benchmarks/results.json)
TORCH_PYTHON=/path/to/python-with-torch python3 benchmarks/run_benchmarks.py \
    --torch-python /path/to/python-with-torch --threads 4 --trials 5

# 6b) v0.2.0: looped+SwiGLU+RoPE+Engram example, static memory plan, closed loop
./kernac check examples/kerna_arch_v2.krn --print-mem-plan
./kernac build examples/kerna_arch_v2.krn -o build/kerna_arch_v2 && KERNA_THREADS=4 ./build/kerna_arch_v2
./kernac verify-grad examples/kerna_arch_v2.krn -o build/arch_v2_verify --threads 4
python3 harness/closed_loop.py --seeds 5 --steps 150 --threads 4   # appends harness/ledger.jsonl

# 6c) v0.3.0: early-exit, Net2Net self-growth, LR/LayerScale sweep, 3-gen RSI loop  (all FREE/CPU)
./kernac build examples/rsi_early_exit.krn -o build/rsi_early_exit && KERNA_THREADS=4 ./build/rsi_early_exit
./kernac build examples/rsi_self_grow.krn -o build/rsi_self_grow && KERNA_THREADS=4 ./build/rsi_self_grow
python3 harness/rsi_experiments.py --phases early_exit,net2net,lr_sweep --seeds 101,202,303
python3 harness/rsi_loop.py --seeds 101,202,303 --steps 150 --threads 4   # appends harness/ledger.jsonl
# AVX2 vs v0.2.0 scalar vs PyTorch GEMM microbenchmark (needs a torch python for the PyTorch columns)
TORCH_PYTHON=/path/to/python-with-torch python3 benchmarks/bench_gemm_v030.py --threads 4 --trials 7

# 7) Experimental CUDA source emission (surface-validated locally; run on GPU)
./kernac build examples/transformer_block.krn --backend cuda -o build/kerna_block.cu
nvcc -O2 -arch=native build/kerna_block.cu -o build/kerna_cuda_selftest
./build/kerna_cuda_selftest
```

`kernac` finds `gcc`, `clang`, `cc`, or `zig` on `PATH` (and falls back to
`KERNAC_CC`/`--cc`). With Zig, `kernac` invokes `zig cc`.

## Exact test results

These are the actual results from this repository's test suite on the authoring
machine (Linux x86_64, AMD EPYC 9R14, 4 logical CPUs visible, AVX2/AVX-512,
4 GB RAM; Zig 0.15.2 `zig cc`; PyTorch `2.16.0+cpu`; `threads=4`).

**v0.3.0 suite summary (`ALL_TESTS_PASSED`):** general-purpose runtime PASS,
compile-fail **15/15 PASS** (8 v0.1 + 5 v0.2 + 2 v0.3 shape tests),
finite-difference gradient verification PASS on **7 fixtures / 18 `@grad`
functions** (worst new-op error **7.148e-06**; v0.3 examples `6.110e-06` and
`3.971e-06`), `test_ops_v2.krn` **23/23** independent checks, `test_v3_ops.krn`
**8/8** v0.3 checks (AVX2 vs scalar f32 max abs diff **0.0**, INT8 max abs diff
**0.0**, Net2Net growth invariance **2.98e-08** < 1e-5), static `--print-mem-plan`
peak equals runtime `arena_peak()` exactly (243,584 B on
`examples/kerna_arch_v2.krn`), PyTorch parity PASS for both v0.1 MLP trajectory
(`4.841e-08`) and v0.2 primitives (max abs diff `6.0e-08`).

(v0.2.0 suite at the time: 13/13 compile-fail, 5 fixtures / 15 `@grad` functions,
23/23 `test_ops_v2.krn`.)

### 1. General-purpose runtime — PASS

`tests/test_general.krn` exercises recursion, structs, nested structs, arrays,
indexing/assignment, `for`, `while`, `if/else`, `continue`/`break`, mutable fields,
a tensor `full` in an `arena` block, and prints:

```
fib(10)=55
p=3,4
p.x=13
sum=15 arr2=30
area=20
acc=18
tmp=3
tile_sum=28
branch-ok
```

`examples/general_prime.krn` additionally prints primes below 50 and
`prime_count=15`.

### 2. Compile-fail shape / mutability tests — 15/15 PASS (8 v0.1 + 5 v0.2 + 2 v0.3)

| Test | Compiler diagnostic (file:line:col) |
|---|---|
| `shape_fail_matmul.krn` | `shape mismatch in matmul: [4, 8] @ [9, 4] requires inner dimensions 8 == 9` |
| `shape_fail_add.krn` | `shape mismatch in add: cannot broadcast [4, 8] with [4, 7]` |
| `shape_fail_bias.krn` | `shape mismatch in add: cannot broadcast [4, 8] with [7]` |
| `shape_fail_mse.krn` | `shape mismatch in mse_loss: [4, 8] vs [4, 7] (must be identical)` |
| `shape_fail_return.krn` | `return type mismatch: expected Tensor<f32, [1]>, got Tensor<f32, [4]>` |
| `shape_fail_grad_output.krn` | `@grad functions must return a scalar loss Tensor<f32, [1]>` |
| `shape_fail_rank.krn` | `matmul requires rank-2 tensors, got Tensor<f32, [8]> and Tensor<f32, [8, 2]>` |
| `immutable_assign.krn` | `cannot assign to immutable variable 'x' (declare it with 'mut')` |
| `shape_fail_swiglu.krn` (v0.2) | `shape mismatch in swiglu: x [4, 6] @ w_gate [5, 8] requires inner dimensions 6 == 5` |
| `shape_fail_swiglu_up.krn` (v0.2) | `shape mismatch in swiglu: w_gate [6, 8] and w_up [6, 9] must have identical shapes` |
| `shape_fail_rope_odd.krn` (v0.2) | `rope requires an even head dimension, got dim=5 in Tensor<f32, [4, 5]>` |
| `shape_fail_engram_gate.krn` (v0.2) | `shape mismatch in engram_lookup: gate [7] must match table width 8` |
| `shape_fail_q8.krn` (v0.2) | `shape mismatch in int8_quant_eval: [4, 6] @ [5, 8] requires inner dimensions 6 == 5` |
| `shape_fail_net2net.krn` (v0.3) | `shape mismatch in net2net_grow_mlp: expected w1 [D,H], w2 [H,D], w1_wide [D,2H], w2_wide [2H,D]; got [4, 6], [6, 4], [4, 9], [9, 4]` |
| `shape_fail_tensor_copy.krn` (v0.3) | `shape mismatch in tensor_copy: [4, 6] vs [4, 5] (must be identical)` |

All fifteen fail during `kernac check` (exit code 1) **before** invoking a C compiler,
with exact file:line:col locations.

### 3. Gradient verification (`--verify-grad`, tolerance 1e-3) — PASS (7 fixtures / 18 @grad functions)

| Fixture | `@grad` functions | Max absolute finite-difference error |
|---|---:|---:|
| `tests/grad_ops.krn` (all v0.1 ops) | 7 | **3.026e-05** |
| `tests/grad_ops_v2.krn` (swiglu / rope / engram) | 5 | **7.148e-06** |
| `examples/mlp_train.krn` (ReLU MLP) | 1 | **7.240e-07** |
| `examples/transformer_block.krn` (attention + MLP) | 1 | **1.520e-06** |
| `examples/kerna_arch_v2.krn` (looped core + SwiGLU + RoPE + Engram) | 1 | **5.511e-06** |
| `examples/rsi_early_exit.krn` (v0.3 shared core ×4 + SwiGLU + RoPE + Engram) | 1 | **6.110e-06** |
| `examples/rsi_self_grow.krn` (v0.3 Net2Net example: small + wide `@grad`) | 2 | **3.971e-06** |
| `benchmarks/mlp_b64.krn` | 1 | 4.032e-07 |
| `benchmarks/block_b32_d256.krn` | 1 | 1.216e-06 |

v0.2 per-function errors in `tests/grad_ops_v2.krn`:

| Function (ops covered) | Max err |
|---|---:|
| `loss_swiglu` (swiglu x/w_gate/w_up + mse) | 6.434e-07 |
| `loss_swiglu_chain` (swiglu + rmsnorm + mse, only x/w_gate listed) | 7.148e-06 |
| `loss_rope` (rope over [5,6]) | 3.118e-07 |
| `loss_rope_batched` (`rope(x, period=4)` over [12,6]) | 1.915e-07 |
| `loss_engram` (engram_lookup ids/table/gate, sparse table grad) | 4.283e-07 |

Per-function errors in `tests/grad_ops.krn`:

| Function (ops covered) | Max err |
|---|---:|
| `loss_matmul_gelu` (matmul, broadcast add, gelu, mse) | 3.369e-07 |
| `loss_relu` (relu, mse) | 3.286e-07 |
| `loss_rmsnorm` (rmsnorm, mse) | 3.026e-05 |
| `loss_softmax` (softmax, mse) | 1.644e-06 |
| `loss_cross_entropy` (soft-target cross entropy) | 2.900e-06 |
| `loss_attention` (transpose, scale, matmul, softmax, matmul, mse) | 2.049e-06 |
| `loss_broadcast` (mul/sub/add broadcast, mse) | 2.233e-06 |

All checks are below the `1e-3` tolerance; output ends with
`ALL_GRAD_CHECKS_PASSED`.

### 4. PyTorch numerical parity (identical seed/inputs, 20 AdamW steps) — PASS

`tests/parity_mlp.krn` and `tests/test_parity.py` emulate Kerna's xorshift32
`rand(seed, scale)` initialization bit-for-bit in PyTorch (`torch 2.16.0+cpu`,
4 threads, f32). Maximum differences across 11 metrics (initial loss, 6 gradient
sums, losses at steps 1/5/10/20):

- **Max loss abs diff: `4.841e-08`**
- **Max gradient-sum abs diff: `5.963e-08`**

Selected values:

| Metric | Kerna | PyTorch | Abs diff |
|---|---:|---:|---:|
| Initial loss | 0.133505717 | 0.133505732 | 1.482e-08 |
| `GRAD_W1_SUM` | -0.0299940202 | -0.0299940221 | 1.901e-09 |
| `GRAD_W2_SUM` | 0.63643682 | 0.63643688 | 5.963e-08 |
| Loss at step 5 | 0.042560257 | 0.0425602086 | 4.841e-08 |
| Loss at step 20 | 0.00274093007 | 0.00274092797 | 2.098e-09 |

Strict trajectory parity was checked through 20 steps. Over 200 steps, the loss
approaches ~`1e-6` and tiny f32 reduction-order differences (Kerna's tiled loops
vs MKL/oneDNN) can change ReLU dead-neuron boundaries and AdamW rounding; final
micro-loss values can therefore differ in relative terms while both remain near
zero (e.g. MLP B=32: Kerna `3.47e-06`, PyTorch `3.32e-11`). Training timing is
unaffected.

v0.2.0 primitives parity (`tests/test_v2_parity.py`, same fixed inputs as
`tests/test_ops_v2.krn`, `torch 2.16.0+cpu`): max abs diff vs PyTorch reference
— SwiGLU `2.0e-09`, RoPE `3.9e-10`, Engram `6.0e-08` (f32 1/4 averaging),
INT8 PTQ `3.6e-12` (bit-identical quantized W8A8 result).

### 5. v0.3.0 SIMD parity + Net2Net growth invariance (`tests/test_v3_ops.krn`) — 8/8 PASS

The suite builds `tests/test_v3_ops.krn` once and runs it twice in the same
binary: `KERNA_SIMD=scalar` (v0.2.0 scalar kernels) and default (AVX2+FMA path).
Shapes deliberately include non-multiple-of-8 tails: `[17,35]@[35,42]`,
`[64,32]@[32,42]`, `[33,64]@[64,64]`.

| Check | Result |
|---|---|
| `simd_available()` / `simd_enabled()` | `true` / `true` (AVX2 build) vs `false` when `KERNA_SIMD=scalar` |
| f32 AVX2 vs scalar max abs diff (sums, elements, max_abs) | **0.0** (tol 1e-4) |
| INT8 `int8_quant_eval` AVX2 vs scalar max abs diff | **0.0** (near-exact) |
| `tensor_copy` max diff | **0** |
| Net2Net MLP growth `[6,5]→[6,10]` output invariance (max abs diff) | **2.98e-08** (tol 1e-5) |
| Net2Net SwiGLU growth `D=12, H=20→40` output invariance (max abs diff) | **2.98e-08** (tol 1e-5) |
| Duplication invariants (copied cols equal, halved rows exact) | **0** |
| `--verify-grad` on v0.3 examples | `rsi_early_exit.krn` 6.110e-06, `rsi_self_grow.krn` 3.971e-06 (2 fns) |

---

## v0.2.0 — Phase 2 primitives & closed-loop results (CPU S0-tiny)

All numbers below were produced by `kernac`-compiled native binaries on the same
authoring machine (4 vCPU, zig 0.15.2 `zig cc`, `KERNA_THREADS=4`, f32, no GPU,
no Kaggle). Full raw records: [`harness/ledger.jsonl`](harness/ledger.jsonl),
[`harness/ledger.md`](harness/ledger.md), and `harness/runs/<arm>_s<seed>/`.

### New primitives (default lightweight, verified)

| Primitive | What it does | Verified |
|---|---|---|
| `swiglu(x, w_gate, w_up)` | fused `silu(x@Wg)·(x@Wu)`, forward + reverse ops for all 3 inputs (keeps gate/up slabs for the fused backward) | `--verify-grad` 6.4e-07 / 7.1e-06; PyTorch diff 2.0e-09 |
| `rope(x[, period])` | interleaved rotary embedding on rank-2 `[positions, dim]`, base 10000; `period` enables `[B·H·T, d]` head-batched rows | `--verify-grad` 3.1e-07 / 1.9e-07; PyTorch diff 3.9e-10 |
| `engram_lookup(ids, table, gate)` | deterministic 4-head n-gram hash (1/2/3/4-gram, splitmix64 over token bit patterns) → `sigmoid(gate)·mean_h table[row_h]`; sparse row updates for the table adjoint | `--verify-grad` 4.3e-07; independent 64-bit hash replica diff 6.0e-08 |
| `int8_quant_eval(x, w)` / `int8_dequant(w)` | symmetric per-output-channel INT8 PTQ (cached per weight tensor, heap) + dynamic per-row INT8 activations, int8×int8→int32 accumulate, f32 rescale | exact match with reference quantizer (`3.6e-12`) |
| `tensor_set`, `i2f`, `max_abs`, `tensor_finite`, `isfinite`, `arena_peak` | data construction + bit-level (`-ffast-math` safe) numerical watchdog + runtime arena high-water mark | 23/23 checks in `tests/test_ops_v2.krn` |

### `examples/kerna_arch_v2.krn` — working looped architecture

`prelude (embedding + Engram injection) → shared core block × k=2 → coda (RMSNorm + head)`,
with pre-RMSNorm, RoPE attention, SwiGLU FFN, AdamW, and a runtime numerical
watchdog (every step checks loss / gradient slabs for NaN/Inf via raw float bits
and max |weight| for explosion; a bad step halts cleanly). Measured on this CPU:

- 150 steps, T=16 tokens, V=8, D=32, SwiGLU hidden 42, Engram table 64×16 → **EVAL_CE 0.157 nats (0.227 bpb), EVAL_ACC 96.9%**, 0.141 ms/step, `WATCHDOG_OK=true`, `MAX_WEIGHT_ABS 0.500`
- `--verify-grad`: max finite-difference error **5.511e-06** (`ALL_GRAD_CHECKS_PASSED`)
- static `--print-mem-plan` peak **243,584 B** == runtime `arena_peak()` **243,584 B** (exact)

### `--print-mem-plan` sample output

```
$ ./kernac check examples/kerna_arch_v2.krn --print-mem-plan
Kerna static memory plan (compile-time estimate, 64-byte aligned arena)
  source                          : examples/kerna_arch_v2.krn
  persistent tensor state (arena) : 40,768 B (12 tensor decls)
    - Engram table(s) [inactive]  : 4,096 B (1,024 f32 entries, 1 table(s))
  AdamW optimizer state (malloc)  : 81,536 B (2 x f32 moments, 12 bound tensor(s))
  INT8 packed weights (malloc)    : 0 B (int8 + per-channel f32 scales, 0 quantized tensor(s))
  KV cache                        : 0 B (no kv_cache primitive in this program)
  largest @grad call (arch_v2_loss)
    - forward activation slabs    : 85,312 B
    - gradient adjoint slabs      : 116,416 B
    - total per call              : 201,728 B
  peak arena usage (static sim)   : 243,584 B
  estimated total peak RSS        : ~12.31 MB (baseline ~12.0 MB zig-cc C11 binary + arena peak + AdamW + INT8 buffers)
```

(For v0.1's `examples/transformer_block.krn` the plan estimates 14.36 MB — within
~1% of the 14.3 MB peak RSS measured in v0.1.0.)

### Closed-loop ablation `A0–A4` (honest, S0-tiny)

**Task** (reproducible, CPU-seconds): previous-token copy over T=16 tokens,
vocab V=8 — input `one_hot(token_t)`, target `one_hot(token_{t-1})`. Random
baseline CE = ln 8 = 2.0794 nats (3.0 bpb), accuracy 12.5%. Every training step
draws a fresh deterministic sequence from an overflow-safe LCG; evaluation uses
8 fixed held-out seeds shared by all arms. Model width D=32, single head,
pre-RMSNorm, RoPE attention (full, bidirectional — this is a sequence transduction
copy task, **not** an autoregressive LM). 150 AdamW steps (lr 0.006, wd 0.01),
**5 seeds** [101, 202, 303, 404, 505], paired deltas on identical seeds.
Pre-registered claims/gates: `harness/hypotheses/H-0001..H-0005.yaml`.

| Arm | Mutation | Active params (inactive Engram table) | Train MACs/step | Infer MACs/seq | Held-out CE (mean±std, nats) | Acc % | Verdict |
|---|---|---|---:|---:|---:|---:|---|
| `A0` | plain block baseline (RMSNorm+RoPE+GELU MLP, k=1, f32, AdamW) | 8,704 | 466,944 | 155,648 | 0.3759 ± 0.3166 | 89.5 | reference (TIE) |
| `A1` | **+ Engram** hash n-gram memory | 9,232 (+528 gate/proj; **8,192** table = 32 KiB host RAM) | 491,520 | 163,840 | **0.1011 ± 0.1079** | **97.8** | **ADOPT** (ΔCE −0.2748 nats, Δacc +8.3pp) |
| `A2_k2` | A1 + looped shared core ×2 | 9,232 (8,192) | 933,888 | 311,296 | 0.2575 ± 0.4771 | 91.7 | **REJECT** vs A1 (ΔCE +0.1564, −6.1pp) |
| `A2_k4` | A1 + looped shared core ×4 | 9,232 (8,192) | 1,818,624 | 606,208 | 0.4974 ± 0.8320 | 82.5 | **REJECT** vs A1 (ΔCE +0.3963, −15.3pp) |
| `A3_swiglu` | A1 with SwiGLU FFN (hidden 42, 4,032) vs GELU MLP (hidden 64, 4,096) | 9,168 (8,192) | 488,448 | 162,816 | 0.1132 ± 0.1100 | 97.3 | **TIE** (ΔCE +0.0120, −0.5pp) |
| `A4_int8` | A1 f32 weights → symmetric per-channel INT8 PTQ W8A8 inference | 9,232 (8,192) | 491,520 | 163,840 | 0.1011 ± 0.1079 | 97.8 | **NEEDS_SCALE** (accuracy-safe, speed < 1.5× gate) |

Equal-train-FLOPs depth controls (distinct weights, 2×/4× stored params, same
train MACs as the looped arms): `A1_d2` 2 blocks = **0.1763** CE (17,424 active
params), `A1_d4` 4 blocks = **0.2172** CE (33,808 active params). The looped arms
(`A2_k2` 0.2575, `A2_k4` 0.4974) were worse than both A1 (same stored params,
0.1011) and the equal-FLOPs unrolled controls at this scale — the opposite of a
stored-parameter bottleneck win; at 150 steps and shared lr=0.006 the deeper
shared loops simply underfit. `A3_swiglu_k2` (0.0572) vs `A2_k2` (0.2575) was
also noisy/directionally better for SwiGLU but not a pre-registered gate
(Δ −0.2004 nats, paired σ −0.41).

**INT8 PTQ (A4) honest details:** same trained f32 weights evaluated with f32
vs `int8_quant_eval`: CE drift **−0.00024 nats**, accuracy drop **0.00pp**,
logit MAE 0.0084 / max 0.0688, max per-batch CE diff 0.0019; packed weight bytes
36,864 B → 10,400 B (**3.54×** smaller; 3.94× for a 256×256 matrix). Inference
latency on the tiny model: 24.4 µs (f32) vs 24.4 µs (int8) → **1.01×**; larger
GEMM microbench (`harness/runs/A4_q8_microbench/microbench.krn`, 256×256 weights):
64×256×256 52.8 µs vs 50.8 µs (**1.04×**), 128×256×256 102.7 µs vs 87.0 µs
(**1.18×**) — real but below the blueprint's 1.5× gate, hence **NEEDS_SCALE**
(CPU tiny GEMM overhead / no AVX-VNNI intrinsics). Measured process RSS was
21.9 MB for every arm (dominated by the ~12 MB zig-cc static binary baseline +
thread stacks), so RSS is not a useful memory signal at this scale; packed
weight bytes are exact.

**What this ablation does and does not show (anti-deception notes):**

- This is an **S0-tiny diagnostic** (D=32, 150 steps, one lr=0.006 shared by all
  arms — **no per-arm LR sweep** at the time; blueprint §7.1 asks for 3-point LR sweeps at
  real scale; v0.3.0 re-tested LR + LayerScale on these looped arms below). Some seeds saturate at 100% accuracy (ceiling effect), so the
  paired σ is large and CE deltas are noisy; A1's ADOPT passes via the
  pre-registered accuracy gate (+8.3pp ≥ +3pp analogue) while its CE gain is
  only 1.1 paired σ. A2/A3 verdicts are within-noise REJECT/TIE, not proof that
  looped depth or SwiGLU are useless.
- A1 is **not exactly iso-param**: Engram adds 528 active params (gate 16 +
  projection 512, +6.1% over A0) besides the 8,192-entry (32 KiB) inactive table.
  The task is also n-gram-memory friendly by construction (target token is in the
  context n-gram), which is where Engram is designed to help (NIAH-style recall);
  this does not transfer automatically to broad language modeling.
- Every run passed the numerical watchdog (no NaN/Inf/weight explosion);
  `git_commit` in the ledger is `85afa10` with `git_dirty: true` because the
  harness writes `ledger.jsonl`/`runs/` into the tree during measurement.
- Nothing here touches Kaggle. The next honest step is the same harness at
  M scale (D=256+, more steps, per-arm LR sweep) and on **Kaggle T4 x2 (f16/int8)
  / TPU v5e-8 (bf16, JAX reference)** — those numbers do not exist yet.

## v0.3.0 — Phase 3: AVX2 kernels + RSI primitives (CPU S0-tiny)

All numbers below come from `kernac`-compiled native binaries on the same 4-vCPU
authoring container (AMD EPYC 9R14, AVX2 + FMA + AVX-512, zig 0.15.2 `zig cc`,
`KERNA_THREADS=4`, f32, no GPU). Raw data:
[`benchmarks/gemm_results_v030.json`](benchmarks/gemm_results_v030.json),
[`benchmarks/results.json`](benchmarks/results.json) (`v0_3_0_gemm_microbench`),
[`harness/rsi_v030_results.json`](harness/rsi_v030_results.json),
[`harness/rsi_loop_summary.json`](harness/rsi_loop_summary.json), and the
appended records in [`harness/ledger.jsonl`](harness/ledger.jsonl) /
[`harness/ledger.md`](harness/ledger.md).

### New primitives (v0.3.0)

| Primitive | What it does | Verified |
|---|---|---|
| AVX2+FMA f32 GEMM microkernel | cache-blocked **8×8 register tile** (`_mm256_fmadd_ps`, packed A panel per K-block `KC=128`, software prefetch), scalar row/col tails, persistent pthread row split; scalar fallback via `KERNA_SIMD=0|scalar` (or compile-time `-DKERNA_NO_SIMD`) | `tests/test_v3_ops.krn` parity on tail shapes: f32 max abs diff **0.0** (tol 1e-4); microbench checksums identical to the v0.2.0 runtime binary |
| AVX2 INT8 W8A8 microkernel | signed int8×int8 → i16 (`_mm256_cvtepi8_epi16`) → pairwise `_mm256_madd_epi16` int32 accumulate for 8 output columns at once + horizontal reduce; per-channel dequant scale + dynamic per-row activation quant unchanged | int32 sums bit-exact vs scalar: INT8 max abs diff **0.0**; PyTorch PTQ parity still `3.6e-12` |
| `tensor_copy(dst, src)` | in-place equal-shape copy so a hidden state can survive per-loop arena reuse (makes early-exit loops expressible in Kerna) | `COPY_MAXDIFF = 0` |
| `net2net_grow_mlp(w1,w2,w1w,w2w)` / `net2net_grow_swiglu(wg,wu,w2,wgw,wuw,w2w)` | function-preserving width doubling **H → 2H**: duplicate hidden columns of incoming weights, duplicate outgoing rows **×0.5** → output preserved exactly (0.5y+0.5y=y) | invariance max abs diff **2.98e-08** (both MLP and SwiGLU) < 1e-5; duplication invariants exact 0 |
| `net2net_break_symmetry_swiglu(wgw, wuw, scale, seed)` (and `_mlp`) | deterministic xorshift noise in ±scale on the **duplicated half only**, applied **after** the invariance check so the copies can specialise (Net2WiderNet-style); without it the two halves get identical gradients forever and add no capacity | used in the self-growth run (scale 0.002) |
| runtime `KERNA_ENGRAM_HEADS=1..8` (default 4) | Engram hash head count override | exercised by the RSI loop's `engram_heads 4→2` mutation |
| `simd_available()` / `simd_enabled()` | compile-time AVX2 availability / active runtime path | checked in `test_v3_ops.krn` |

### AVX2 f32 / INT8 GEMM vs v0.2.0 scalar vs PyTorch 2.16.0+cpu (MKL/oneDNN)

Method: one `.krn` source (`benchmarks/gemm_microbench.krn`) compiled three ways —
(a) the **exact v0.2.0 `runtime/kerna.h`** from git commit `68bcfa8`,
(b) the v0.3.0 binary with `KERNA_SIMD=scalar` (same scalar kernel path in-process),
(c) the v0.3.0 binary default (AVX2+FMA). 7 interleaved rounds per config;
headline = **min ms/op** over rounds (median and every trial are in the JSON).
The shared host was busy during measurement (`loadavg_1min` 4.3 → 6.2 recorded
in the JSON), so absolute GFLOP/s are lower and noisier than an idle machine —
compare columns within this table, not across runs. PyTorch (`torch 2.16.0+cpu`,
4 threads) ran its own 7 interleaved rounds in the same period. `torch._int_mm`
is a **raw int8×int8→int32 GEMM** (no activation quantization or scales), while
Kerna's INT8 column is the full W8A8 `int8_quant_eval` (dynamic per-row
activation quant + per-channel dequant).

**f32 matmul** (`2·N³` FLOPs per op):

| Size | v0.2.0 runtime ms | GFLOP/s | v0.3.0 scalar ms | v0.3.0 AVX2 ms | GFLOP/s | Speedup vs v0.2.0 | PyTorch f32 ms | GFLOP/s | PyTorch ms / v0.3 AVX2 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.0126 | 41.6 | 0.0125 | **0.0046** | **113.6** | **2.73×** | 0.0167 | 31.5 | 3.61× (Kerna faster) |
| 256 | 0.1845 | 181.9 | 0.1452 | **0.1123** | **298.9** | **1.64×** | 0.1444 | 232.3 | 1.29× (Kerna faster) |
| 512 | 1.3424 | 200.0 | 1.3324 | **0.9780** | **274.5** | **1.37×** | 1.4122 | 190.1 | 1.44× (Kerna faster) |
| 1024 | 12.1989 | 176.0 | 14.0523 | 9.2675 | 231.7 | **1.32×** | 7.2923 | **294.5** | 0.79× (**PyTorch faster**) |

**INT8 W8A8** (`2·N³` ops per call; Kerna = `int8_quant_eval`, PyTorch = `torch._int_mm`):

| Size | v0.2.0 runtime ms | GOPS | v0.3.0 AVX2 ms | GOPS | Speedup vs v0.2.0 | PyTorch `_int_mm` ms | GOPS | PyTorch ms / v0.3 INT8 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.0107 | 49.2 | **0.0071** | **73.6** | **1.50×** | 0.0085 | 61.7 | 1.20× (Kerna faster) |
| 256 | 0.1407 | 238.5 | 0.1075 | 312.3 | **1.31×** | 0.0429 | **781.3** | 0.40× (PyTorch faster) |
| 512 | 0.9638 | 278.5 | 0.8658 | 310.0 | **1.11×** | 0.0888 | **3022.5** | 0.10× (PyTorch faster) |
| 1024 | 7.2831 | 294.9 | 4.8040 | **447.0** | **1.52×** | 0.7371 | **2913.6** | 0.15× (PyTorch faster) |

Checksum parity across all three Kerna builds: f32 max relative diff **0.0**, INT8
max relative diff **0.0** (printed to 9 significant digits).

**Honest notes on the GEMM table:**

- The AVX2 microkernels are **1.3–2.7× faster than the v0.2.0 scalar runtime for
  f32** and **1.1–1.5× faster for INT8** — real, reproducible wins, but modest
  because the v0.2.0 row loop was already partially auto-vectorized by clang at
  `-O3 -march=native -ffast-math` (the v0.3.0 "scalar" column confirms it runs
  at similar speed to v0.2.0).
- Against PyTorch: in this run Kerna AVX2 f32 is faster at 64/256/512 and
  **loses at 1024** (231.7 vs 294.5 GFLOP/s); PyTorch's oneDNN `_int_mm` wins
  decisively at 256–1024 (2.5–10× faster) because Kerna's INT8 kernel re-reads
  each weight row once per activation row (memory-bound, no row blocking) and
  also pays per-row activation quantization + per-channel dequant.
- The k=64 Kerna number (0.0046 ms/op) is a tiny 262k-MAC op dominated by
  dispatch/pool threshold; the min-of-7 statistic is also optimistic relative to
  the median (see JSON). This is not a claim to beat MKL/oneDNN generally.

### RSI #1 — Dynamic layer skipping / adaptive early exit

`examples/rsi_early_exit.krn`: a shared-core **k=4** model (SwiGLU H=42, RoPE,
Engram 64×16, D=32, T=16, V=8) trained 150 AdamW steps (lr 0.004) on the
previous-token-copy task, then evaluated on 8 fixed held-out seeds with a
confidence gate `seq_conf(logits) = min_t max_v softmax(logits)[t,v]` (the
*least* confident token must exceed `thr`). Inference runs core blocks one at a
time and stops at the first block where `seq_conf ≥ thr`; `thr=2.0` never exits
early (full 4-layer reference). Training is **not** early-exit aware (post-hoc
gate). FLOPs saved counts matmul MACs only: fixed prelude+coda 16,384 MACs;
146,432 MACs per core block; full 4-block sequence = 602,112 MACs.

| Gate thr (`seq_conf ≥`) | Held-out CE | ΔCE vs full | Acc % | Avg layers executed (of 4) | FLOPs saved % |
|---:|---:|---:|---:|---:|---:|
| 0.0 (always exit after layer 1) | 1.9041 | +1.8649 | 31.2 | 1.00 | 73.0 |
| 0.5 | 0.1492 | +0.1100 | 100.0 | 2.62 | 33.4 |
| 0.8 | 0.0583 | +0.0191 | 100.0 | 3.00 | 24.3 |
| 0.9 | 0.0559 | +0.0167 | 100.0 | 3.12 | 21.3 |
| 0.95 | 0.0392 | 0.0000 | 100.0 | 4.00 | 0.0 |
| 0.99 | 0.0392 | 0.0000 | 100.0 | 4.00 | 0.0 |
| 2.0 (full model) | 0.0392 | — | 100.0 | 4.00 | 0.0 |

**Honest reading:** the gate does skip redundant tail work — thr 0.9 executes
3.12/4 blocks on average (**21.3% inference FLOPs saved**) with accuracy still
100%, but held-out CE rises **+0.0167 nats** (the tokens where it exits early
keep slightly softer predictions); thr 0.8 saves 24.3% for +0.019 nats; the
loose gate 0.5 saves 33.4% but costs +0.110 nats. `thr=0.0` shows layer 1 alone
is far from sufficient (CE 1.90), i.e. depth is genuinely used. Single trained
model (one seed), 8 eval sequences, tiny task — not a claim about large LMs.

### RSI #2 — Net2Net function-preserving self-growth (hidden 32 → 64)

`examples/rsi_self_grow.krn` (seed 101 standalone) and `harness/rsi_experiments.py`
(3 seeds). Architecture: one shared core block + SwiGLU FFN + Engram 512×16 +
RoPE, D=32, T=16, V=8, lr 0.006, 150 AdamW steps, 8 held-out seeds.
**Static Small** trains hidden H=32 for 150 steps; **Static Large** trains H=64
from step 1; **Self-Grown** trains H=32 until the first step where train loss
drops below **1.6 nats** (the loss plateau ~1.6–2.1 nats spans steps 20–60),
then calls `net2net_grow_swiglu` (H=32→64, exact), measures the forward-output
invariance error on the held-out batch, applies `net2net_break_symmetry_swiglu`
(±0.002 noise on the duplicated half only), and continues training the wide
model for the remaining steps (shared weights keep the global Adam step; the
new wide MLP weights use a fresh Adam step counter).

| Variant | Active params | Held-out CE (mean±std, 3 seeds) | Acc % | Per-seed CE (101 / 202 / 303) | Growth step | Invariance max abs diff |
|---|---:|---:|---:|---|---:|---:|
| Static Small (H=32) | 8,208 | 0.1178 ± 0.0840 | 97.9 | 0.0215 / 0.1762 / 0.1557 | — | — |
| Self-Grown (32→64) | 11,280 (final) | **0.1005 ± 0.0632** | **98.7** | 0.0280 / 0.1296 / 0.1440 | 51 / 51 / 69 | **1.19e-07** |
| Static Large (H=64) | 11,280 | 0.1512 ± 0.0348 | 97.7 | 0.1138 / 0.1572 / 0.1827 | — | — |

Wall-clock (`TRAIN_MS` mean over 3 seeds, shared host under load): small 11.6 ms,
grown 7.1 ms, large 10.6 ms — i.e. indistinguishable/noisy at this size (per-step
matmul MACs: small ~147k, large ~197k forward), so no speed claim is made.

**Honest reading:** at S0-tiny the self-grown model has the best mean CE and
accuracy, beating **Static Large** from random init at equal final capacity and
the same 150 steps (0.1005 vs 0.1512 nats, 98.7% vs 97.7%) — a warm-start
benefit — and it also edges **Static Small** on the mean (0.1005 vs 0.1178) but
**loses to Static Small on seed 101** (0.0280 vs 0.0215) and across seeds the
standard deviations are large (n=3, no significance test). What is solid: the
growth operator is **numerically exact** (max |Δlogit| = 1.19e-07 ≪ 1e-5; test
2.98e-08 after f32 rounding) and symmetry breaking is required for the extra
width to be usable. Growth only doubles hidden width (H→2H) of the FFN pair.

### Looped-block rescue — per-arm LR sweep + LayerScale on `A2_k2` / `A2_k4`

v0.2.0 rejected the shared-core looped arms (`A2_k2`, `A2_k4`) using a single
shared lr=0.006 and unscaled residual branches. `harness/rsi_experiments.py`
re-tests them with lr ∈ {0.003, 0.006, 0.012} × LayerScale (learned per-channel
residual scale `mul(f, ls)` with `ls:[1,32]` initialized to 0.1, +32 active
params) on 3 seeds [101,202,303], 150 steps, v0.3.0 AVX2 build:

| Arm | lr | LayerScale | Held-out CE (mean±std) | Acc % |
|---|---:|---|---:|---:|
| `A2_k2` | 0.003 | off | 0.4127 ± 0.3977 | 93.5 |
| `A2_k2` | 0.003 | 0.1 | 0.3523 ± 0.1970 | 94.0 |
| `A2_k2` | 0.006 | off | 0.3918 ± 0.6220 | 86.7 |
| `A2_k2` | 0.006 | **0.1** | **0.0682 ± 0.0610** | **99.5** |
| `A2_k2` | 0.012 | off | 0.8579 ± 0.9086 | 69.0 |
| `A2_k2` | 0.012 | 0.1 | 0.5147 ± 0.4344 | 83.6 |
| `A2_k4` | 0.003 | off | 0.2137 ± 0.1290 | 98.7 |
| `A2_k4` | 0.003 | 0.1 | 0.1364 ± 0.0386 | 99.7 |
| `A2_k4` | 0.006 | off | 0.3816 ± 0.3270 | 90.4 |
| `A2_k4` | 0.006 | **0.1** | **0.0297 ± 0.0092** | **100.0** |
| `A2_k4` | 0.012 | off | 1.9464 ± 0.1499 | 19.0 |
| `A2_k4` | 0.012 | 0.1 | 1.2551 ± 0.9950 | 54.2 |

**Honest reading:** the v0.2.0 looped-block REJECT was largely an
optimization/conditioning problem, not a fundamental failure at S0-tiny. With
LayerScale (γ init 0.1) at lr 0.006, `A2_k2` drops **0.3918 → 0.0682** CE
(acc 86.7 → 99.5%) and `A2_k4` drops **0.3816 → 0.0297** (90.4 → 100.0%) —
both beat the v0.2.0 A1 baseline (0.1011 over 5 seeds; 0.1325 over these 3
seeds in the RSI loop). Lowering lr alone helps only mildly (`A2_k4`
0.3816 → 0.2137). Note the "off" rows were measured with the v0.3.0 AVX2 build,
whose f32 reduction order differs in the last bits from v0.2.0, so unstable
configs can diverge to different trajectories (e.g. `A2_k4` seed 303: 1.9768 in
the v0.2.0 ledger → 0.7478 here); per-seed values are in the JSON. Caveat: one
toy task, 3 seeds, one LayerScale init value — the conclusion is "LR/LayerScale
was a real confound in v0.2.0", not "looped blocks beat unrolled depth".

### RSI #3 — 3-generation automated mutation loop (`harness/rsi_loop.py`)

Loop: gen-0 parent = v0.2.0 ADOPT arm A1 (Engram + GELU, k=1, lr 0.006). Each
generation proposes 2 bounded mutations → `closed_loop.generate_source` →
`kernac build` → **`kernac verify-grad` (must PASS)** → train/eval on 3 seeds
[101,202,303], 150 steps → keep (ADOPT) / reject (REJECT) by pre-registered
gates → append a ledger record (with `parent_id`, `mutation_type`,
`budget_flops`, `saved_flops_pct`, `verdict`, `git_commit`) → best kept proposal
becomes the next parent. Gates: paired CE gain ≥ 0.02 nats **and** ≥ 2 paired σ,
or accuracy ≥ +2pp; for early-exit: early-exit CE within +0.02 nats of the
parent **and** ≥ 20% inference MACs saved.

| Gen | Candidate (`id`) | Mutation | verify-grad max err | Held-out CE | Acc % | ΔCE vs parent (paired σ) | saved FLOPs % | Verdict |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 0 | `RSI_G0_parent` | baseline A1 (Engram+GELU, k=1, lr 0.006) | 6.43e-06 | 0.1325 | 96.6 | — | 0.0 | BASELINE |
| 1 | `RSI_G1_C1_lr_up` | lr 0.006 → 0.012 | 6.43e-06 | 0.3410 | 92.7 | +0.2085 (−2.0σ) | 0.0 | REJECT |
| 1 | `RSI_G1_C2_table_up` | Engram table rows 512 → 1024 | 6.13e-06 | 0.0625 | 99.5 | −0.0701 (0.7σ; **acc +2.9pp**) | 0.0 | **ADOPT** (accuracy gate) → parent |
| 2 | `RSI_G2_C1_swiglu_width` | GELU hidden 64 → SwiGLU hidden 42 (iso-param) | 5.12e-06 | 0.1878 | 95.1 | +0.1253 (−1.2σ) | 0.62 | REJECT |
| 2 | `RSI_G2_C2_heads_m2` | Engram heads 4 → 2 (`KERNA_ENGRAM_HEADS`) | 4.04e-06 | **0.0295** | 99.7 | −0.0330 (0.9σ; acc +0.3pp) | 0.0 | REJECT (below 2σ gate) |
| 3 | `RSI_G3_C1_early_exit_0p9` | shared core k=1→2 + early exit thr 0.9 | 5.93e-06 | 0.3208 (EE CE; avg 1.67/2 layers) | 89.3 | +0.2583 | 15.8 | REJECT (CE and <20% saved) |
| 3 | `RSI_G3_C2_lr_down` | lr 0.006 → 0.003 | 6.13e-06 | 0.2868 | 93.5 | +0.2244 (−1.1σ) | 0.0 | REJECT |

**Outcome:** all 3 generations ran autonomously end-to-end (7 candidate configs,
21 builds, 7 `--verify-grad` runs, **all PASS**). Generation 1 adopted Engram
table 512→1024 (CE 0.1325 → 0.0625, acc 96.6% → 99.5%); generations 2–3 rejected
every proposal and kept the gen-1 parent unchanged. **Final parent:
`RSI_G1_C2_table_up`, held-out CE 0.0625, acc 99.5%** (vs gen-0 0.1325 / 96.6%).

**Honest notes on the loop:**

- The gen-1 ADOPT passed via the **accuracy gate only** (CE gain 0.7 paired σ),
  exactly the same weak-evidence gate that adopted A1 in v0.2.0. Doubling the
  Engram table size only adds inactive host RAM (8,192 → 16,384 f32 entries =
  32 → 64 KiB); it does not change active params or matmul MACs.
- Gen 2's heads 4→2 reached the **lowest CE of the whole loop (0.0295)** but was
  **rejected** by the pre-registered 2σ gate (0.9σ, acc +0.3pp): the loop kept a
  worse-CE parent by rule. At 3 seeds the gate is noisy; this is reported as-is,
  not overridden.
- lr ±2× and ÷2 both hurt the Engram+GELU arm; SwiGLU at hidden 42 lost to GELU
  hidden 64 here (opposite direction to the A3_swiglu TIE in v0.2.0, within
  noise); the k=2 early-exit candidate failed both its gates
  (EE CE 0.3208 vs parent 0.0625, saved only 15.8%).
- Every loop record in `harness/ledger.jsonl` carries `git_commit` `6b8553e`
  (the v0.3.0 implementation commit) and `git_dirty: true` because running the
  loop writes results/runs into the tree (same convention as v0.2.0).

---

## Honest head-to-head CPU benchmarks

Raw data: [`benchmarks/results.json`](benchmarks/results.json). Reproduce with
`benchmarks/run_benchmarks.py`.

### Environment

- CPU: **AMD EPYC 9R14 96-Core Processor** (container sees **4 logical CPUs**),
  SIMD flags include `avx2`, `avx512f`, `avx512vl`, `fma`; RAM: 4 GB.
- OS: Linux x86_64 container.
- Threads: **4** for both Kerna (`KERNA_THREADS=4`) and PyTorch
  (`torch.set_num_threads(4)`, `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`).
- Kerna C compiler: **Zig 0.15.2 `zig cc`** with
  `-std=c11 -O3 -funroll-loops -march=native -ffast-math -pthread -lm`.
- Kerna parallel threshold: `KERNA_PAR_MIN_WORK=2000000` (ops below 2M MACs stay
  single-threaded; smaller jobs caused pthread wake-up overhead on this machine).
- PyTorch: **`2.16.0+cpu`** built with **Intel MKL 2026.2** and **oneDNN 3.14.1**;
  CPU capability AVX-512. CPU eager only; no GPU.
- `torch.compile`: **not measured / unavailable** — warmup failed with
  `InductorError: InvalidCxxCompiler: No working C++ compiler found ... ('g++')`.
  No claim is made against `torch.compile`.
- Timing: Kerna loop ms/step is the in-program monotonic-clock median over 5 fresh
  processes; PyTorch eager loop ms/step is the median over 5 in-process trials after
  10 warmup steps. End-to-end wall times are measured by an external Python parent
  around a single subprocess (Kerna: executable startup + setup + full training;
  PyTorch: Python + `import torch` + setup + full training). Peak RSS is measured
  via `wait4(2)` `ru_maxrss`.

### Results (actual measured numbers)

| Case | Steps | Kerna ms/step | PyTorch Eager ms/step | Speedup (PyTorch/Kerna) | Kerna e2e ms | PyTorch e2e ms | Kerna RSS MB | PyTorch RSS MB | Kerna binary bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mlp_b32` (`[32,128]→256→256→10`) | 200 | **0.5328** | 1.0357 | **1.94×** | 109.2 | 3994.9 | **14.3** | 298.9 | 124,728 |
| `mlp_b64` (`[64,128]→256→256→10`) | 200 | **0.7815** | 1.2042 | **1.54×** | 159.9 | 3347.1 | **14.3** | 299.5 | 124,744 |
| `block_b16_d128` (RMSNorm+QKV+attn+GELU MLP) | 100 | **0.4413** | 1.1174 | **2.53×** | 47.4 | 3546.7 | **14.3** | 302.9 | 188,160 |
| `block_b32_d256` (RMSNorm+QKV+attn+GELU MLP) | 100 | **2.1661** | 2.9397 | **1.36×** | 223.5 | 3980.6 | **14.3** | 310.6 | 174,360 |

All four cases use FP32, AdamW (`betas=(0.9,0.999)`, `eps=1e-8`, `weight_decay=0.01`),
and MSE loss. The Transformer block includes RMSNorm, Q/K/V projections, single-head
scaled dot-product attention + softmax, output projection + residual, GELU MLP +
residual. Losses decreased in every case:

| Case | Kerna initial → final loss | PyTorch initial → final loss |
|---|---|---|
| `mlp_b32` | 0.133505717 → 3.465e-06 | 0.133505732 → 3.319e-11 |
| `mlp_b64` | 0.134579882 → 5.884e-05 | 0.134579867 → 4.619e-06 |
| `block_b16_d128` | 0.092440322 → 2.421e-05 | 0.092440322 → 1.025e-04 |
| `block_b32_d256` | 0.086712770 → 7.247e-06 | 0.086712770 → 3.912e-05 |

### Cold start & binary size

| Metric | Kerna native minimal binary | PyTorch (`import torch`) | bare Python startup |
|---|---:|---:|---:|
| Median cold start | **0.95 ms** | 1304.8 ms | 11.2 ms |
| Binary/package footprint | **25,920 bytes** | ~hundreds of MB installed | — |

(15 runs for Kerna cold start; 7 runs each for `import torch` and bare Python.)

### Honest notes on the benchmark

- **Measurement runtime:** the four-case training table above was measured on the
  v0.2.0 runtime (scalar matmul kernels, 2026-12-28T11:14Z) and is left
  unchanged. A v0.3.0 rerun on the same shared host hit load average ~3–6 and
  produced erratic PyTorch timings (e.g. 7,233 vs 191 ms/step for the same
  case), so that run was discarded rather than reported. The v0.3.0 AVX2 GEMM
  microbenchmark (with recorded load average and min-of-7 interleaved trials) is
  embedded in `benchmarks/results.json` under `v0_3_0_gemm_microbench` and
  reported in the [v0.3.0 section](#avx2-f32--int8-gemm-vs-v020-scalar-vs-pytorch-2160cpu-mkllonednn).
  The four-case training numbers are expected to shift with the v0.3.0 AVX2
  kernels, but we only re-publish numbers from a clean, interleaved run.
- **Where PyTorch wins / does not lose:** on this machine and these four pure-CPU
  f32 small/medium cases, PyTorch Eager lost ms/step, end-to-end wall time, peak
  RSS, and cold start to Kerna. **We did not find a case here where PyTorch Eager
  won**, but that is not a claim that Kerna beats PyTorch generally.
- **Where PyTorch is expected to win (not measured here):** large GEMMs (MKL's
  hand-tuned AVX-512 multi-threaded GEMM), GPU/CUDA training, `torch.compile`,
  convolutions, embeddings, >2-D batched ops, autograd through arbitrary control
  flow, distributed training, and the entire Python ecosystem.
- **Threading:** on this 4-vCPU container, PyTorch Eager at 4 threads was sometimes
  slower than 1 thread for these tiny models; Kerna's auto threshold keeps small
  ops on one thread and parallelizes only ≥2M MACs. Both were run at the same
  4-thread setting as reported.
- **`torch.compile`:** unavailable because the container has no working C++
  compiler (`g++`), so no comparison is claimed.
- **E2E number interpretation:** PyTorch e2e includes ~1.3 s `import torch` plus
  first-run initialization; the in-process ms/step is the fairer compute comparison.
  Kerna e2e includes executable startup + persistent weight/AdamW setup + training.
- **No BLAS:** Kerna C11 links no CBLAS/OpenBLAS/MKL; it uses its own row-oriented
  kernels compiled with `-O3 -march=native -ffast-math`.
- **Raw values:** every trial, RSS, and note is in `benchmarks/results.json`.
  Benchmarks are sensitive to host load; rerun `run_benchmarks.py` on your own
  machine before relying on absolute numbers.

## Kaggle GPU/TPU validation kit (not yet run)

- [`benchmarks/kaggle_t4_test.ipynb`](benchmarks/kaggle_t4_test.ipynb) — Kaggle
  notebook for T4 x2: environment check, clone, full tests, CPU benchmarks, CUDA
  emission, `nvcc` compile, GPU self-test; plus a TPU v5e-8 section (`torch_xla`
  check). TPU cannot execute CUDA; a TPU/PJRT backend is roadmap only.
- [`benchmarks/kaggle_run.sh`](benchmarks/kaggle_run.sh) — one-command runner
  (`!bash benchmarks/kaggle_run.sh`) that writes artifacts to
  `/kaggle/working/kerna_kaggle_out/`; v0.2.0 adds `tests/run_tests.py` (13 compile-fail,
  5 grad fixtures, v2 parity) and the CPU closed-loop harness (`harness/closed_loop.py`
  → `$OUT/harness_ledger.jsonl`, `$OUT/harness_runs/`).
- The CUDA source is only structurally validated locally (balanced delimiters,
  expected kernel symbols, 9 `__global__` kernels). Real GPU compilation and
  execution have **not** been performed by the author; the notebook is the honest
  next step.

## Repository layout

```
kerna/
  kernac                     CLI driver (build/check/verify-grad/--print-mem-plan, C11 + CUDA emit)
  compiler/
    lexer.py parser.py ast.py
    typesys.py sema.py       type + compile-time shape checking
    autodiff.py              static SSA reverse-mode planner
    codegen.py               C11 emitter + finite-difference verifier emitter
    memplan.py               compile-time static memory plan (--print-mem-plan)
    cuda_codegen.py          experimental CUDA kernel emitter
  runtime/kerna.h            single-header C11 runtime (arena, pool, scalar + AVX2/FMA f32
                             and AVX2 INT8 microkernels, SwiGLU, RoPE, Engram (runtime
                             heads override), INT8 PTQ, Net2Net growth/symmetry-break,
                             AdamW, watchdog helpers)
  examples/
    general_prime.krn        general-purpose primes example
    mlp_train.krn            MLP training (static @grad + AdamW)
    transformer_block.krn    v0.1 Transformer block training example
    kern_arch_v2.krn         v0.2 looped shared core + SwiGLU + RoPE + Engram + watchdog
    rsi_early_exit.krn       v0.3 RSI #1: shared core k=4 + confidence-gated early exit eval
    rsi_self_grow.krn        v0.3 RSI #2: Net2Net SwiGLU 32->64 self-growth standalone example
  tests/
    run_tests.py             runs all checks below
    test_general.krn         general-purpose runtime output test
    grad_ops.krn             v0.1 all-ops finite-difference gradient verification
    grad_ops_v2.krn          v0.2 swiglu / rope / engram_lookup gradient verification
    test_ops_v2.krn          v0.2 primitive runtime + independent reference checks
    test_v3_ops.krn          v0.3 AVX2-vs-scalar parity + Net2Net growth invariance
    parity_mlp.krn           v0.1 PyTorch parity fixture
    test_parity.py           v0.1 torch parity runner
    test_v2_parity.py        v0.2 primitives parity runner (swiglu/rope/engram/int8)
    compile_fail/            15 compile-time diagnostics tests (8 v0.1 + 5 v0.2 + 2 v0.3)
  harness/
    closed_loop.py           Tesla-style closed loop: generate .krn -> build -> run -> ledger
    rsi_experiments.py       v0.3 RSI #1/#2 + LR/LayerScale sweep (early-exit, Net2Net, A2 rescue)
    rsi_loop.py              v0.3 RSI #3: 3-generation bounded mutation loop -> ledger
    hypotheses/H-0001..5.yaml pre-registered claims, gates, falsification conditions
    ledger.jsonl ledger.md   append-only verdict ledger (A0-A4 + 3-gen RSI records)
    rsi_v030_results.json    early-exit / Net2Net / LR-sweep raw results
    rsi_loop_summary.json    per-generation RSI loop proposals, verdicts, final parent
    runs/<run_id>/           generated model.krn + meta.json + metrics.json + stdout/stderr
  benchmarks/
    results.json             raw measured benchmark data (v0.1.0 cases + v0_3_0_gemm_microbench)
    gemm_results_v030.json   v0.3.0 GEMM microbench raw (all trials, loadavg, parity)
    run_benchmarks.py        benchmark harness (wait4 RSS, warmup, medians)
    bench_pytorch.py         PyTorch eager baseline replicas
    bench_gemm_v030.py       v0.3.0 GEMM bench driver (v0.2.0 runtime from git vs v0.3 AVX2 vs PyTorch)
    bench_gemm_pytorch.py    PyTorch torch.mm / torch._int_mm reference
    gemm_microbench.krn      GEMM microbenchmark source (64..1024 square, f32 + INT8)
    mlp_b32.krn mlp_b64.krn
    block_b16_d128.krn block_b32_d256.krn
    coldstart.krn
    kaggle_run.sh kaggle_t4_test.ipynb
  SPEC.md README.md LICENSE NOTICE.md .gitignore
```

## Honest limits and what is NOT claimed

- **Not production-ready:** v0.3.0 is a compact research/experimental language. It
  lacks generics, modules, traits, closures, dynamic arrays, first-class strings,
  file I/O, packaging, IDE tooling, and many tensor ops (conv, embedding, >2-D, etc.).
- **`@grad` is straight-line SSA only:** no differentiable control flow, loops, or
  mutable tensor locals; helper functions cannot be differentiated inside `@grad`.
  The "looped" block is unrolled in source with the same weight variables reused
  k times, so k is a compile-time constant. Adaptive early-exit exists only as an
  inference-time Kerna loop (`tensor_copy` + `break`), not as a differentiable
  halting head, and the early-exit example was trained without the exit gate.
- **Tensor rank ≤ 2, f32 only.**
- **v0.2.0 primitives are tested at S0-tiny scale only:** the A0–A4 ablation uses
  D=32, T=16, 150 steps, 2–5 seeds, and a synthetic copy task whose results do
  NOT establish large-scale gains. INT8 PTQ W8A8 is accuracy-safe and packs
  weights 3.5–3.9× smaller, but on this CPU its speedup over the scalar kernel is
  now **1.1–1.5×** with the AVX2 microkernel (vs PyTorch `torch._int_mm` which is
  still 2.5–10× faster at 256–1024); INT8 covers matmuls only (not SwiGLU), and
  there is no KV-cache/GQA/sliding-window primitive yet.
- **v0.3.0 RSI results are S0-tiny, few-seed diagnostics:** early-exit (1 model,
  8 eval sequences), Net2Net self-growth (3 seeds, width doubling only, one grow
  threshold, one symmetry-noise value), the LR/LayerScale sweep (3 seeds × 12
  configs, one toy task) and the 3-generation RSI loop (2 proposals per gen,
  3 seeds, pre-registered gates) are honest small-scale measurements. The loop's
  gen-1 ADOPT passed only the accuracy gate (0.7σ CE), and gen-2's best-CE
  proposal (0.0295) was rejected by the 2σ gate — no claim of large-scale RSI
  gains, of beating MKL/oneDNN at large GEMMs, or of looped blocks beating
  unrolled depth is made.
- **Benchmark host load:** the authoring container is shared (load average ~3–6
  during v0.3.0 measurements); GEMM numbers are min-of-7 interleaved trials with
  medians in the JSON, and the four-case training table is from the earlier
  v0.2.0-runtime run (see the honest notes in the benchmark section).
- **CPU-only tested:** the tested backend is single-machine shared-memory CPU C11.
  No GPU execution, multi-GPU collectives, or TPU backend has been validated.
  Full GPU autodiff is roadmap; the new v0.2 ops are not lowered to CUDA yet.
- **CUDA emitter is not a working end-to-end CUDA backend:** it emits forward
  kernels + a self-test and is untested on real hardware here.
- **"Beats PyTorch" is scoped:** on this machine's four small/medium CPU cases,
  Kerna wins cold start, memory, and training loop latency vs PyTorch Eager 4-thread
  CPU. No claim is made for large models, GPU, `torch.compile`, or ecosystem breadth.
- **License is source-available, not strict OSI open-source** because of the
  "No Anthropic" additional restriction; see [`NOTICE.md`](NOTICE.md). This is not
  legal advice.

## Korean summary (한국어 요약)

**AI로 생성된 실험적 언어입니다. 피드백 · 버그 제보 · 벤치마크 검증 · PR을 대환영합니다!**

Kerna(컴파일러 `kernac`, 확장자 `.krn`)는 **C11로 AOT 컴파일되는 다용도 + AI 학습 언어**입니다.
Python 런타임·GC·런타임 autograd 테이프가 없고, 작은/중간 크기 CPU 학습 루프에서
얼마나 가볍고 빠르게 갈 수 있는지 실험합니다.

- **되는 것:** 함수·재귀·구조체·배열·`if/while/for`·`arena`, `Tensor<f32,[M,N]>`
  컴파일 타임 shape 검사, `matmul/add/sub/mul/relu/gelu/rmsnorm/softmax/transpose/scale/mse_loss/cross_entropy/sgd/adamw`,
  `@grad(...)` 정적 역전파(런타임 테이프 없음), `kernac verify-grad` 유한차분 검사,
  arena 기반 고정 메모리(학습 루프 안 `malloc/free` 없음).
  **v0.2.0 추가:** `swiglu`, `rope`, `engram_lookup`(4헤드 n-gram 해시 조건부 기억),
  `int8_quant_eval`/`int8_dequant`(대칭 per-channel INT8 PTQ W8A8 추론),
  수치 감시(`max_abs/tensor_finite/isfinite`), `arena_peak()`, `--print-mem-plan` 정적 메모리 플랜,
  `examples/kerna_arch_v2.krn`(공유 코어 루프 k=2 + SwiGLU + RoPE + Engram + watchdog),
  `harness/closed_loop.py` + `harness/ledger.jsonl` 폐쇄 루프 검증 하네스.
- **v0.3.0 (Phase 3) 추가:** **AVX2+FMA f32 GEMM**·**AVX2 INT8 W8A8 GEMM** 마이크로커널
  (스칼라 폴백, `KERNA_SIMD=0|scalar` 로 런타임 A/B), `tensor_copy`,
  `net2net_grow_mlp`/`net2net_grow_swiglu`(+`net2net_break_symmetry_*`), `simd_available`/`simd_enabled`,
  `KERNA_ENGRAM_HEADS=1..8` 런타임 헤드 수, `examples/rsi_early_exit.krn`(공유 코어 k=4 +
  신뢰도 게이트 조기 종료), `examples/rsi_self_grow.krn`(Net2Net 32→64 자기 성장),
  `harness/rsi_loop.py`(3세대 자동 변이 루프 → `harness/ledger.jsonl`, `parent_id`·`mutation_type`·
  `budget_flops`·`saved_flops_pct`·`verdict`·`git_commit` 기록).
- **v0.3.0 실측 (CPU S0-tiny, 4 vCPU, 공유 호스트 loadavg 4.3→6.2 기록):**
  - GEMM f32 (min-of-7, ms/op · GFLOP/s): 64 → **0.0046 ms·113.6** (v0.2.0 0.0126·41.6 대비 **2.73×**,
    PyTorch 0.0167·31.5 대비 3.61× 빠름); 256 → **0.1123·298.9** (v0.2 대비 **1.64×**, PyTorch 0.1444·232.3);
    512 → **0.978·274.5** (1.37×, PyTorch 1.412·190.1); 1024 → 9.268·231.7 (1.32×, **PyTorch 7.292·294.5 에 패배**).
  - GEMM INT8 W8A8: 64 **0.0071 ms·73.6 GOPS** (v0.2 대비 1.50×, PyTorch `_int_mm` 0.0085·61.7 대비 빠름);
    256 0.1075·312.3 (1.31×, PyTorch 0.0429·781.3 에 패배); 512 0.8658·310.0 (1.11×, PyTorch 0.0888·3022.5);
    1024 4.804·447.0 (1.52×, PyTorch 0.737·2913.6 — `_int_mm` 이 6× 빠름). 체크섬 패리티 f32/INT8 모두 **0.0**.
  - **조기 종료** (`rsi_early_exit.krn`, k=4, full CE 0.0392·acc 100%): thr 0.9 → 3.12/4층 실행,
    **FLOPs 21.3% 절감**, CE +0.0167 (acc 100%); thr 0.8 → 24.3% 절감·CE +0.0191; thr 0.5 → 33.4% 절감·CE +0.110;
    thr 0.0(1층만) → CE 1.904·acc 31.2% (깊이가 실제로 쓰임).
  - **Net2Net 32→64** (3시드, 150스텝): Static Small 0.1178±0.0840 (97.9%) / Self-Grown **0.1005±0.0632** (98.7%,
    성장 스텝 51/51/69, 성장 직후 출력 불변성 오차 **1.19e-07**) / Static Large 0.1512±0.0348 (97.7%).
    같은 최종 용량의 무작위 초기화 Large 를 이겼지만 시드 101 에서는 Small(0.0215)이 Grown(0.0280)보다 좋음.
  - **루프 블록 구조 테스트** (`A2_k2`/`A2_k4` lr×LayerScale): v0.2.0 의 REJECT 는 최적화 문제 —
    LayerScale(γ init 0.1)+lr 0.006 에서 `A2_k2` 0.3918→**0.0682** (99.5%), `A2_k4` 0.3816→**0.0297** (100.0%).
  - **3세대 RSI 변이 루프**: gen0 부모(A1) 0.1325·96.6% → gen1 Engram 표 512→1024 **ADOPT** 0.0625·99.5%
    (acc 게이트, 0.7σ) → gen2 SwiGLU 폭 REJECT, heads 4→2 는 최저 CE 0.0295 였지만 2σ 게이트 미달로 REJECT →
    gen3 조기종료 REJECT, lr↓ REJECT → 최종 부모 `RSI_G1_C2_table_up` **CE 0.0625·acc 99.5%**. 모든 후보 `--verify-grad` PASS.
- **검증 (v0.3.0):** 일반 PASS, 컴파일 실패 **15/15** (8 v0.1 + 5 v0.2 + 2 v0.3),
  유한차분 gradient 7 fixture / **18개 `@grad`** PASS (v0.3 예제 6.11e-06 / 3.97e-06),
  `test_ops_v2.krn` 23/23, `test_v3_ops.krn` **8/8** (AVX2 vs 스칼라 f32·INT8 최대차 **0.0**, Net2Net 불변성 2.98e-08),
  mem-plan 피크 == `arena_peak()` 243,584 B, PyTorch 패리티 유지(4.84e-08 / 6.0e-08).
- **검증 (v0.2.0):** 일반 프로그램 PASS, shape 오류 컴파일 실패 **13/13**,
  유한차분 gradient 검사 5개 fixture/15개 `@grad` 함수 PASS (신규 연산 최대 오차 `7.15e-06`,
  `kerna_arch_v2` `5.51e-06`), `test_ops_v2.krn` **23/23** 독립 참조 검사,
  `--print-mem-plan` 정적 아레나 피크 `243,584 B` == 실제 `arena_peak()` (정확히 일치),
  PyTorch 패리티 v0.1 MLP `4.84e-08` / v0.2 신규 연산 최대 `6.0e-08` (INT8 `3.6e-12`).
- **v0.2.0 폐쇄 루프 실측 (CPU S0-tiny: T=16, V=8, D=32, 150스텝, 시드 5, 이전 토큰 복사 과제):**
  - `A0` 기준선: eval CE **0.3759±0.3166**, acc **89.5%**
  - `A1` **+Engram**: **0.1011±0.1079**, **97.8%** → **ADOPT** (ΔCE −0.2748, acc +8.3pp; 비활성 표 8,192 f32=32 KiB)
  - `A2_k2`/`A2_k4` **+Looped 공유 코어**: 0.2575 / 0.4974 → 이 규모에서 **REJECT** (150스텝·고정 lr에서 깊은 루프 미수렴)
  - `A3_swiglu`: 0.1132 → **TIE** (ΔCE +0.0120, −0.5pp; iso-param)
  - `A4_int8` PTQ: CE 드리프트 **−0.00024**, acc 0.00pp, 가중치 **3.54×** 압축(256×256 3.94×),
    속도 1.01×(모델)~1.18×(256×256 GEMM) → **NEEDS_SCALE** (1.5× 게이트 미달)
  - 동일 train-FLOPs 대조군 `A1_d2` 0.1763 / `A1_d4` 0.2172 (파라미터 2×/4×).
- **검증 (v0.1.0):** 일반 프로그램 테스트 통과, shape 오류 컴파일 실패 8/8 통과,
  전 연산 gradient 최대 오차 `3.03e-05` (허용치 `1e-3`),
  PyTorch와 동일 시드 20스텝 MLP 손실 궤적 최대 차이 `4.84e-08`
  (gradient 합 최대 차이 `5.96e-08`).
- **실측 벤치마크 (AMD EPYC 9R14 4 vCPU, 4스레드, Zig 0.15.2 `zig cc`, PyTorch 2.16.0+cpu MKL/oneDNN):**
  - `mlp_b32` 200스텝: Kerna **0.5328 ms/step** vs PyTorch Eager 1.0357 → **1.94×**
  - `mlp_b64` 200스텝: **0.7815** vs 1.2042 → **1.54×**
  - `block_b16_d128` 100스텝: **0.4413** vs 1.1174 → **2.53×**
  - `block_b32_d256` 100스텝: **2.1661** vs 2.9397 → **1.36×**
  - 콜드 스타트: **0.95 ms** vs `import torch` 1304.8 ms
  - 피크 RSS: **14.3 MB** vs 298.9–310.6 MB
  - 실행 파일 크기: 26 KB(최소)~188 KB
  - `torch.compile`은 이 환경에 동작하는 `g++`이 없어 측정 불가(Inductor 오류).
- **정직한 한계:** 위 수치는 **이 머신의 작은/중간 CPU f32 모델에 한정**됩니다.
  대형 GEMM·GPU·`torch.compile`·생태계에서는 PyTorch가 훨씬 유리합니다.
  `Tensor`는 rank 1~2, f32만; `@grad`는 제어흐름 없는 직선 SSA만;
  v0.2 폐쇄 루프는 S0-tiny·단일 lr·합성 복사 과제 결과라 대규모 전이를 입증하지 않습니다.
  INT8은 matmul 전용(SwiGLU 미지원)·KV 캐시 없음. CUDA `--backend cuda`는 커널/자체
  테스트 소스 방출만 하며 **실제 GPU에서 아직 컴파일·실행해 보지 않았습니다**
  (Kaggle 노트북/스크립트 제공, TPU는 미지원·로드맵).
- **라이선스:** `LICENSE`는 **GNU AGPL-3.0-only** 전문이고, `NOTICE.md`에
  **No Anthropic 추가 제한**이 있습니다. 기업별 제외 조항 때문에 엄밀한 OSI
  오픈소스가 아닌 **source-available**로 취급해야 합니다. 법률 조언이 아닙니다.
- **다음 단계:** Kaggle T4 x2(`f16/int8`)/TPU v5e-8(`bf16`, JAX 기준 구현)에서
  M 스케일 실측, Net2Net 폭 성장(2× 외 비율·깊이 성장)과 조기 종료 학습 인지(halting loss),
  INT8 마이크로커널 행 블로킹(가중치 재사용), 그리고 RSI 루프를 더 많은 시드·제안 수로 확장.
