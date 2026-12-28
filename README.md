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

> **v0.2.0 (Phase 2)** adds default lightweight primitives — fused `swiglu`,
> `rope`, deterministic 4-head n-gram hash `engram_lookup` conditional memory,
> symmetric per-channel `int8_quant_eval` / `int8_dequant` PTQ inference,
> numerical-watchdog helpers, compile-time `--print-mem-plan`, the working
> `examples/kerna_arch_v2.krn` (looped shared core × k + SwiGLU + RoPE + Engram),
> and the Tesla-style closed-loop verification harness (`harness/closed_loop.py` →
> `harness/ledger.jsonl`). See
> [v0.2.0 closed-loop results](#v020--phase-2-primitives--closed-loop-results-cpu-s0-tiny).
>
> Honest framing: Kerna v0.2.0 is still an experimental compiler/language, not a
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
| v0.2.0 primitives | ✅ `swiglu(x, w_gate, w_up)`, `rope(x[, period])`, `engram_lookup(ids, table, gate)`, `int8_quant_eval(x, w)`, `int8_dequant(w)`, `max_abs`, `tensor_finite`, `isfinite`, `arena_peak` — all with compile-time shape checks and finite-difference `--verify-grad` |
| Static memory plan | ✅ `kernac check <file> --print-mem-plan` (also on `build` / `verify-grad`): persistent state, Engram table, AdamW heap, INT8 packed buffers, forward/gradient slabs, peak arena, estimated peak RSS |
| Closed-loop harness | ✅ `harness/closed_loop.py` + `harness/ledger.jsonl` (append-only, Phase 3 RSI-ready schema) running real A0–A4 ablations on the CPU |
| Static reverse-mode autodiff | ✅ `@grad(...)` functions compiled to straight-line C11 forward + fused reverse kernels; **zero runtime tape**; generated `<fn>_grad` returns `g.loss` and `g.d_<param>` |
| Arena memory | ✅ bump allocator, 64-byte alignment, `arena { }` + automatic per-loop-body mark/restore, **no `malloc`/`free` in the hot training loop** |
| Gradient verifier | ✅ `kernac verify-grad` emits/runs finite-difference checks automatically (`eps=1e-3`, tolerance `1e-3`) |
| CPU backend (tested) | ✅ portable C11 + persistent pthread pool + SIMD-friendly row kernels; optional `-march=native -ffast-math` |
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

**v0.2.0 suite summary (`ALL_TESTS_PASSED`):** general-purpose runtime PASS,
compile-fail **13/13 PASS** (8 v0.1 + 5 v0.2 shape tests), finite-difference
gradient verification PASS on 5 fixtures / 15 `@grad` functions (worst new-op
error **7.148e-06**), `test_ops_v2.krn` **23/23** independent checks, static
`--print-mem-plan` peak equals runtime `arena_peak()` exactly (243,584 B on
`examples/kerna_arch_v2.krn`), PyTorch parity PASS for both v0.1 MLP trajectory
(`4.841e-08`) and v0.2 primitives (max abs diff `6.0e-08`).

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

### 2. Compile-fail shape / mutability tests — 8/8 PASS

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

All eight fail during `kernac check` (exit code 1) **before** invoking a C compiler,
with exact file:line:col locations.

### 3. Gradient verification (`--verify-grad`, tolerance 1e-3) — PASS

| Fixture | `@grad` functions | Max absolute finite-difference error |
|---|---:|---:|
| `tests/grad_ops.krn` (all v0.1 ops) | 7 | **3.026e-05** |
| `tests/grad_ops_v2.krn` (swiglu / rope / engram) | 5 | **7.148e-06** |
| `examples/mlp_train.krn` (ReLU MLP) | 1 | **7.240e-07** |
| `examples/transformer_block.krn` (attention + MLP) | 1 | **1.520e-06** |
| `examples/kerna_arch_v2.krn` (looped core + SwiGLU + RoPE + Engram) | 1 | **5.511e-06** |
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
  arms — **no per-arm LR sweep**; blueprint §7.1 asks for 3-point LR sweeps at
  real scale). Some seeds saturate at 100% accuracy (ceiling effect), so the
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
  runtime/kerna.h            single-header C11 runtime (arena, pool, kernels, SwiGLU,
                             RoPE, Engram, INT8 PTQ, AdamW, watchdog helpers)
  examples/
    general_prime.krn        general-purpose primes example
    mlp_train.krn            MLP training (static @grad + AdamW)
    transformer_block.krn    v0.1 Transformer block training example
    kern_arch_v2.krn         v0.2 looped shared core + SwiGLU + RoPE + Engram + watchdog
  tests/
    run_tests.py             runs all checks below
    test_general.krn         general-purpose runtime output test
    grad_ops.krn             v0.1 all-ops finite-difference gradient verification
    grad_ops_v2.krn          v0.2 swiglu / rope / engram_lookup gradient verification
    test_ops_v2.krn          v0.2 primitive runtime + independent reference checks
    parity_mlp.krn           v0.1 PyTorch parity fixture
    test_parity.py           v0.1 torch parity runner
    test_v2_parity.py        v0.2 primitives parity runner (swiglu/rope/engram/int8)
    compile_fail/            13 compile-time diagnostics tests (8 v0.1 + 5 v0.2)
  harness/
    closed_loop.py           Tesla-style closed loop: generate .krn -> build -> run -> ledger
    hypotheses/H-0001..5.yaml pre-registered claims, gates, falsification conditions
    ledger.jsonl ledger.md   append-only verdict ledger (Phase 3 RSI-ready schema)
    runs/<arm>_s<seed>/      generated model.krn + meta.json + metrics.json + stdout/stderr
  benchmarks/
    results.json             raw measured benchmark data (v0.1.0)
    run_benchmarks.py        benchmark harness (wait4 RSS, warmup, medians)
    bench_pytorch.py         PyTorch eager baseline replicas
    mlp_b32.krn mlp_b64.krn
    block_b16_d128.krn block_b32_d256.krn
    coldstart.krn
    kaggle_run.sh kaggle_t4_test.ipynb
  SPEC.md README.md LICENSE NOTICE.md .gitignore
```

## Honest limits and what is NOT claimed

- **Not production-ready:** v0.2.0 is a compact research/experimental language. It
  lacks generics, modules, traits, closures, dynamic arrays, first-class strings,
  file I/O, packaging, IDE tooling, and many tensor ops (conv, embedding, >2-D, etc.).
- **`@grad` is straight-line SSA only:** no differentiable control flow, loops, or
  mutable tensor locals; helper functions cannot be differentiated inside `@grad`.
  The "looped" block is unrolled in source with the same weight variables reused
  k times, so k is a compile-time constant (no dynamic early-exit yet — Phase 3).
- **Tensor rank ≤ 2, f32 only.**
- **v0.2.0 primitives are tested at S0-tiny scale only:** the A0–A4 ablation uses
  D=32, T=16, 150 steps, one shared learning rate (no per-arm LR sweep), 5 seeds,
  and a synthetic copy task whose results do NOT establish large-scale gains.
  INT8 PTQ speedup measured here is 1.01× (tiny model) to 1.18× (256×256 GEMM),
  below the 1.5× target; INT8 covers matmuls only (not SwiGLU), and there is no
  KV-cache/GQA/sliding-window primitive yet.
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
  M 스케일·arm별 LR 스윕 실측, 이후 동적 조기 종료·자기 성장 토폴로지 같은 Phase 3 RSI
  기본요소(원장 스키마에 `parent_id`, `mutation_type`, `budget_flops`, `saved_flops_pct`,
  `verdict`, `git_commit` 준비됨).
