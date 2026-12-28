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

> Honest framing: Kerna v0.1.0 is an experimental compiler/language, not a mature
> replacement for PyTorch, JAX, Mojo, C++, or CUDA. "Beats PyTorch" below refers
> **only** to the measured CPU cold-start, RSS, and small/medium f32 training-loop
> cases on one machine — PyTorch is far broader and wins on large GEMMs/GPU/ecosystem.
> Every test and benchmark number in this README was actually run; nothing was
> cherry-picked or invented. See [Honest limits](#honest-limits-and-what-is-not-claimed).

---

## What works today

| Area | Status |
|---|---|
| General-purpose C11-compiled language | ✅ functions, recursion, `let`/`mut`, `i32/i64/f32/f64/bool`, `if/else`, `while`, `for i in a..b`, arrays, structs, indexing, field assignment, `break`/`continue`, `arena { }`, `print`/`println`, `assert`, `now_ms()` |
| AI-native tensor type | ✅ `Tensor<f32, [M,N]>` / `Tensor<f32, [N]>`, **compile-time shape checking** with `file:line:col` errors |
| Tensor ops | ✅ `matmul`, `add`, `sub`, `mul` (+ broadcasting), `relu`, `gelu` (exact erf), `rmsnorm`, `softmax`, `transpose`, `scale`, `mse_loss`, `cross_entropy` (soft targets), `sgd`, `adamw`, `tensor_sum`, `tensor_at` |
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
| `tests/grad_ops.krn` (all ops) | 7 | **3.026e-05** |
| `examples/mlp_train.krn` (ReLU MLP) | 1 | **7.240e-07** |
| `examples/transformer_block.krn` (attention + MLP) | 1 | **1.520e-06** |
| `benchmarks/mlp_b64.krn` | 1 | 4.032e-07 |
| `benchmarks/block_b32_d256.krn` | 1 | 1.216e-06 |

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
  `/kaggle/working/kerna_kaggle_out/`.
- The CUDA source is only structurally validated locally (balanced delimiters,
  expected kernel symbols, 9 `__global__` kernels). Real GPU compilation and
  execution have **not** been performed by the author; the notebook is the honest
  next step.

## Repository layout

```
kerna/
  kernac                     CLI driver (build/check/verify-grad, C11 + CUDA emit)
  compiler/
    lexer.py parser.py ast.py
    typesys.py sema.py       type + compile-time shape checking
    autodiff.py              static SSA reverse-mode planner
    codegen.py               C11 emitter + finite-difference verifier emitter
    cuda_codegen.py          experimental CUDA kernel emitter
  runtime/kerna.h            single-header C11 runtime (arena, pool, kernels, AdamW)
  examples/
    general_prime.krn        general-purpose primes example
    mlp_train.krn            MLP training (static @grad + AdamW)
    transformer_block.krn    Transformer block training example
  tests/
    run_tests.py             runs all checks below
    test_general.krn         general-purpose runtime output test
    grad_ops.krn             all-ops finite-difference gradient verification
    parity_mlp.krn           PyTorch parity fixture
    test_parity.py           torch parity runner
    compile_fail/            8 compile-time diagnostics tests
  benchmarks/
    results.json             raw measured benchmark data
    run_benchmarks.py        benchmark harness (wait4 RSS, warmup, medians)
    bench_pytorch.py         PyTorch eager baseline replicas
    mlp_b32.krn mlp_b64.krn
    block_b16_d128.krn block_b32_d256.krn
    coldstart.krn
    kaggle_run.sh kaggle_t4_test.ipynb
  SPEC.md README.md LICENSE NOTICE.md .gitignore
```

## Honest limits and what is NOT claimed

- **Not production-ready:** v0.1.0 is a compact research/experimental language. It
  lacks generics, modules, traits, closures, dynamic arrays, first-class strings,
  file I/O, packaging, IDE tooling, and many tensor ops (conv, embedding, >2-D, etc.).
- **`@grad` is straight-line SSA only:** no differentiable control flow, loops, or
  mutable tensor locals; helper functions cannot be differentiated inside `@grad`.
- **Tensor rank ≤ 2, f32 only.**
- **CPU-only tested:** the tested backend is single-machine shared-memory CPU C11.
  No GPU execution, multi-GPU collectives, or TPU backend has been validated.
  Full GPU autodiff is roadmap.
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
- **검증:** 일반 프로그램 테스트 통과, shape 오류 컴파일 실패 8/8 통과,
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
  CUDA `--backend cuda`는 커널/자체 테스트 소스 방출만 하며 **실제 GPU에서
  아직 컴파일·실행해 보지 않았습니다** (Kaggle 노트북/스크립트 제공, TPU는 미지원·로드맵).
- **라이선스:** `LICENSE`는 **GNU AGPL-3.0-only** 전문이고, `NOTICE.md`에
  **No Anthropic 추가 제한**이 있습니다. 기업별 제외 조항 때문에 엄밀한 OSI
  오픈소스가 아닌 **source-available**로 취급해야 합니다. 법률 조언이 아닙니다.
- **다음 단계:** Kaggle T4 x2에서 `benchmarks/kaggle_t4_test.ipynb` /
  `kaggle_run.sh`로 CUDA 커널 컴파일·자체 테스트 실행, 이후 GPU autodiff 백엔드와
  대형 행렬 최적화가 로드맵입니다.
