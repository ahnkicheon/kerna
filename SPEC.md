# Kerna Language Specification (v0.3.0)

Kerna is an ahead-of-time compiled, statically typed language for general-purpose
programming and AI training. A `.krn` source is compiled by `kernac` to a
standalone C11 translation unit and then to a native executable. There is no
Python runtime, no garbage collector, and no runtime autograd tape.

> Status: experimental v0.3.0, created with AI assistance. This document describes
> what the current compiler actually implements (not a wish list).
>
> v0.2.0 adds the lightweight Phase 2 primitives: `swiglu`, `rope`,
> `engram_lookup`, `int8_quant_eval` / `int8_dequant`, general-purpose
> `tensor_set` / `i2f`, numerical-watchdog helpers (`max_abs`, `tensor_finite`,
> `isfinite`, `arena_peak`) and the compile-time `--print-mem-plan` report.
>
> v0.3.0 adds the Phase 3 RSI/runtime primitives: `tensor_copy`,
> `net2net_grow_mlp`, `net2net_grow_swiglu`, `net2net_break_symmetry_mlp`,
> `net2net_break_symmetry_swiglu`, `simd_available`, `simd_enabled`; AVX2+FMA
> f32 and AVX2 INT8 GEMM microkernels with scalar fallback (`KERNA_SIMD=0|scalar`);
> a runtime Engram head count override (`KERNA_ENGRAM_HEADS=1..8`, default 4);
> and adaptive early-exit written in Kerna via `tensor_copy` + `break`.

## 1. Source model

- Source encoding: UTF-8; comments `// line` and `/* block */`.
- Top-level items: functions, structs, and functions annotated with `@grad(...)`.
- Entry point: `fn main() -> i32` (required for a normal executable build).
- Identifiers: `[A-Za-z_][A-Za-z0-9_]*`.
- Keywords: `fn let mut if else while for in return break continue struct arena true false`.
- Literals: decimal integers, floats (with optional exponent), double-quoted strings
  (escapes `\n \t \r \\ \" \0`), `true`, `false`.

## 2. Grammar (EBNF)

```ebnf
program      := { struct_decl | grad_decl | fn_decl } ;

struct_decl  := "struct" IDENT "{" [ field { "," field } [ "," ] ] "}" ;
field        := IDENT ":" type ;

grad_decl    := "@grad" "(" [ IDENT { "," IDENT } ] ")" fn_decl ;
fn_decl      := "fn" IDENT "(" [ param { "," param } ] ")" [ "->" type ] block ;
param        := IDENT ":" type ;

type         := "i32" | "i64" | "f32" | "f64" | "bool" | "void"
              | "Tensor" "<" "f32" "," shape ">"
              | "[" type ";" INT "]"
              | IDENT ;
shape        := "[" INT { "," INT } "]" ;       (* rank 1 or 2 *)

block        := "{" { stmt } "}" ;
stmt         := var_decl | assign | if_stmt | while_stmt | for_stmt
              | "return" [ expr ] ";" | "break" ";" | "continue" ";"
              | arena_block | expr ";"
              | expr ( "=" | "+=" | "-=" | "*=" | "/=" | "%=" ) expr ";" ;
var_decl     := ( "let" [ "mut" ] | "mut" ) IDENT [ ":" type ] "=" expr ";" ;
arena_block  := "arena" block ;
if_stmt      := "if" expr block [ "else" ( if_stmt | block ) ] ;
while_stmt   := "while" expr block ;
for_stmt     := "for" IDENT "in" expr ".." expr block ;
assign       := expr ( "=" | "+=" | "-=" | "*=" | "/=" | "%=" ) expr ";" ;

expr         := binary expression (precedence below), unary, postfix, primary ;
precedence   := "||"  <  "&&"  <  "==" "!="  <  "<" "<=" ">" ">="
              <  "+" "-"  <  "*" "/" "%"  <  unary  <  postfix ;
postfix      := expr "(" [ expr { "," expr } ] ")"
              | expr "." IDENT
              | expr "[" expr "]" ;
primary      := INT | FLOAT | STRING | "true" | "false" | IDENT
              | "(" expr ")" | array_literal | struct_literal ;
array_literal := "[" [ expr { "," expr } ] "]" ;
struct_literal := IDENT "{" IDENT ":" expr { "," IDENT ":" expr } "}" ;
```

Struct literals are recognized when `IDENT {` is followed by `field:` (or empty);
this avoids ambiguity with `if condition { ... }` / `while condition { ... }`.

Ranges `start..end` are half-open (`start` inclusive, `end` exclusive) and are only
valid in `for` loops.

## 3. Type system

### Primitive and composite types

| Type | C mapping | Notes |
|---|---|---|
| `i32` | `int32_t` | default integer literal type |
| `i64` | `int64_t` | explicit only |
| `f32` | `float` | default float literal type; only tensor element type |
| `f64` | `double` | used by `now_ms()`; print/math only |
| `bool` | `bool` | conditions and `assert` |
| `void` | `void` | non-value return |
| `Tensor<f32, [N]>` | `KernaTensor` (1×N) | rank-1 vector |
| `Tensor<f32, [M, N]>` | `KernaTensor` (M×N) | rank-2 matrix |
| `[T; N]` | `T name[N]` | local arrays only; initialized by array literal |
| `struct S` | `typedef struct` | value semantics; recursive-by-value rejected |

Tensor dimensions are positive integer literals; symbolic/generic dimensions are
not implemented in v0.1.0. Only `f32` tensors are accepted.

### Mutability / lvalues

- Bindings are immutable by default; `let mut x`, `mut x`, `mut x: T = ...` allow
  reassignment.
- Assignment targets: mutable variables, fields/indexes rooted at a mutable variable.
- Arrays cannot be function parameters or return values; structs and tensors are
  passed and returned by value (a `KernaTensor` is a small `{float* d, rows, cols, size}`
  descriptor whose data lives in the arena).

### Builtin functions

| Signature (informal) | Result | Notes |
|---|---|---|
| `zeros()`, `ones()`, `rand(seed: i32, scale: f32)` | expected tensor type | shape comes from context type annotation |
| `full(v: f32)` | expected tensor type | fills with scalar |
| `matmul(a, b)` | `[M,N]` | requires `a: [M,K]`, `b: [K,N]`, rank 2 |
| `add/sub/mul(a, b)` | broadcast shape | elementwise |
| `relu(x)`, `gelu(x)`, `rmsnorm(x)`, `softmax(x)` | same shape | RMSNorm uses `eps=1e-6`, no gain/bias; GELU exact (erf) |
| `transpose(x)` | `[N,M]` | rank 2 |
| `scale(x, alpha: f32)` | same shape | `x*alpha` |
| `mse_loss(pred, target)` | `[1]` | identical shapes |
| `cross_entropy(logits, target)` | `[1]` | soft targets allowed: `-mean Σ_j t_ij log softmax(logits)_ij` |
| `sgd(w, g, lr)` | void | in-place `w -= lr*g` |
| `adamw(w, g, lr, b1, b2, eps, wd, step: i32)` | void | in-place decoupled AdamW with bias correction |
| `tensor_sum(t)`, `tensor_at(t, i: i32)` | f32 | inspection helpers |
| `print(...)`, `println(...)` | void | scalars, bool, string literals, tensors (summary) |
| `assert(cond: bool)` | void | aborts with message |
| `now_ms()` | f64 | monotonic wall-clock milliseconds |

#### v0.2.0 builtins (default lightweight primitives)

| Signature (informal) | Result | Notes |
|---|---|---|
| `swiglu(x, w_gate, w_up)` | `[M, N]` | fused `silu(x@w_gate) * (x@w_up)`; `x:[M,K]`, both weights `[K,N]` (identical shapes); differentiable for all three inputs |
| `rope(x)` / `rope(x, period: i32)` | same shape | rotary position embedding, interleaved pairs (2p, 2p+1), base 10000; rank-2 `[positions, dim]` with even `dim`; position = `row % period` (default `period = rows`, enables `[B*H*T, d]` head-batched layout); differentiable |
| `engram_lookup(ids, table, gate)` | `[T, dim]` | deterministic 4-head n-gram hash lookup: head h uses the last h+1 tokens ending at t (1/2/3/4-gram, splitmix64 over raw f32 bit patterns, missing positions padded with `0x7FC00000`); `out[t,:] = sigmoid(gate[:]) * mean_h table[hash(t,h) % rows, :]`; `ids:[T]` (rank-1 token ids stored as f32), `table:[rows,dim]`, `gate:[dim]`; differentiable for `table` and `gate` (`ids` is non-differentiable) |
| `int8_quant_eval(x, w)` | `[M, N]` | inference-only W8A8 matmul: symmetric per-output-channel INT8 weight quantization (cached once per weight tensor in a heap registry) + dynamic per-row INT8 activation quantization, int8 x int8 -> int32 accumulation, FP32 rescale; `x:[M,K]`, `w:[K,N]`; not allowed inside `@grad` |
| `int8_dequant(w)` | `[K, N]` | returns the dequantized f32 view of the INT8-quantized weight (for accuracy-drift checks) |
| `tensor_set(t, idx: i32, v: f32)` | void | in-place flat-index write into a tensor (general-purpose; used for data construction) |
| `i2f(x: i32)` | f32 | integer -> float conversion |
| `max_abs(t)` | f32 | maximum absolute element (numerical watchdog) |
| `tensor_finite(t)` | bool | bit-level NaN/Inf check of all elements (`-ffast-math` safe) |
| `isfinite(x: f32)` | bool | bit-level NaN/Inf check of a scalar |
| `arena_peak()` | i64 | runtime arena high-water mark in bytes (validates `--print-mem-plan`) |

#### v0.3.0 builtins (Phase 3 RSI / SIMD runtime helpers)

| Signature (informal) | Result | Notes |
|---|---|---|
| `tensor_copy(dst, src)` | void | copy an equal-shape tensor's elements in place (used to carry a hidden state across loop iterations whose arena allocations are reclaimed); compile-time shape equality check |
| `net2net_grow_mlp(w1, w2, w1_wide, w2_wide)` | void | Net2Net function-preserving width growth `H -> 2H`: `w1 [D,H] -> [D,2H]` (each hidden column duplicated), `w2 [H,D] -> [2H,D]` (each row duplicated and halved). Forward output preserved exactly (0.5y+0.5y=y) up to f32 rounding; shape mismatch is a compile-time error |
| `net2net_grow_swiglu(wg, wu, w2, wg_wide, wu_wide, w2_wide)` | void | SwiGLU variant of the same operator: `wg/wu [D,H] -> [D,2H]`, `w2 [H,D] -> [2H,D]` |
| `net2net_break_symmetry_mlp(w1_wide, scale: f32, seed: i32)` | void | adds deterministic xorshift noise in `[-scale, +scale]` to the duplicated (second-half) columns of a wide MLP `w1` so the copies can specialise during training (Net2WiderNet-style symmetry breaking; apply after measuring growth invariance) |
| `net2net_break_symmetry_swiglu(wg_wide, wu_wide, scale: f32, seed: i32)` | void | same for both wide SwiGLU gate/up matrices |
| `simd_available()` | bool | true when the binary was compiled with `__AVX2__` and `__FMA__` (and not `KERNA_NO_SIMD`) |
| `simd_enabled()` | bool | true when the AVX2 path will actually be used at runtime (false if `KERNA_SIMD=0|scalar|off`) |

Runtime environment knobs (v0.3.0):

- `KERNA_SIMD=0|scalar|off` forces the v0.2.0 scalar kernels inside an AVX2 binary
  (used for in-process A/B parity and benchmark comparison).
- `KERNA_ENGRAM_HEADS=1..8` overrides the Engram hash head count (default 4).

User functions cannot overload builtin names.

## 4. Compile-time shape checking

All tensor shapes are checked before any C code is generated. A violation produces
`file:line:col: error: ...` and exit code 1; no C compiler is invoked.

Rules for binary elementwise `add`/`sub`/`mul`:

1. Rank 1 + rank 1: lengths must be equal; result rank 1.
2. Rank 1 + rank 2 (or vice versa): the rank-1 tensor is treated as `[1, N]`.
3. For rank 2: each dimension must be equal or one operand's dimension must be 1
   (standard NumPy-style broadcast). Example: `[M,N] + [N]` and `[M,N] + [1,N]`
   are valid; `[M,N] + [M]` is valid only if `M == N` or `M == 1` (because rank-1
   aligns to columns).
4. Otherwise: `shape mismatch in <op>: cannot broadcast [..] with [..]`.

Other rules:

- `matmul`: both rank 2, `A.cols == B.rows`, result `[A.rows, B.cols]`.
- `transpose`: rank 2 only.
- `relu/gelu/rmsnorm/softmax`: any rank 1/2 tensor; result same shape.
- `mse_loss`: shapes must be identical; result `[1]`.
- `cross_entropy`: shapes must be identical rank-2 `[batch, classes]`; result `[1]`.
- `sgd`/`adamw`: parameter and gradient shapes must be identical.
- Function calls: argument count and exact types (including tensor shapes) must match
  the declaration; return type must match exactly.
- Integer and float literals may coerce to the contextual numeric type.

The compiler-fail suite in `tests/compile_fail/` verifies these diagnostics.

## 5. Static reverse-mode autodiff (`@grad`)

### Syntax and generated API

```kerna
@grad(w1, b1)
fn loss_fn(x: Tensor<f32,[32,128]>, target: Tensor<f32,[32,10]>,
           w1: Tensor<f32,[128,256]>, b1: Tensor<f32,[256]>) -> Tensor<f32,[1]> {
    let z = add(matmul(x, w1), b1);
    let h = gelu(z);
    return mse_loss(h, target);
}
```

- Annotated parameters must be tensor parameters of the function; the loss return
  must be `Tensor<f32,[1]>`.
- The compiler synthesizes a function `<name>_grad` with the same parameter list and
  a generated struct return value:
  - `g.loss: f32`
  - `g.d_<param>: Tensor<f32, same shape>` for each name in `@grad(...)`.
- The forward function `<name>` is also emitted normally.

### Compile-time transform

- The body of a `@grad` function must be **straight-line SSA**: only tensor
  `let` bindings and a final `return`. Mutable bindings, control flow, loops, and
  scalar-typed locals inside `@grad` functions are rejected with a diagnostic.
- Tensor expressions may be named variables or nested calls to the differentiable
  builtins: `matmul`, `add`, `sub`, `mul`, `relu`, `gelu`, `rmsnorm`, `softmax`,
  `transpose`, `scale`, `mse_loss`, `cross_entropy`, `swiglu`, `rope`,
  `engram_lookup`. Nested calls are flattened
  into an SSA DAG at compile time. `int8_quant_eval` is inference-only and is
  rejected inside `@grad`. `engram_lookup` accumulates sparse row updates into
  the table adjoint and a dense gradient for the gate; `swiglu` keeps two extra
  `[M,N]` gate/up slabs per SSA value for the fused backward pass.
- Every SSA value gets a forward slab and an adjoint slab in the current arena.
  Adjoint slabs are zeroed, the loss adjoint is seeded with `1.0`, and a generated
  reverse sweep calls fused gradient kernels in reverse SSA order, accumulating
  with `+=` into adjoints. There is **no runtime tape, graph object, or dynamic
  dispatch allocation**.
- `cross_entropy` uses soft-target semantics. With `p = softmax(logits)` and
  `S_i = Σ_j target_ij`, the gradient is `dy/M * (S_i p_ij - target_ij)` for logits
  and `dy/M * (logsumexp_i - logits_ij)` for targets.
- Codegen may fuse kernels at the primitive level (each op is a specialized C loop
  with static dimensions). General arbitrary operator fusion across graphs is not
  implemented.

### Generated gradient verifier (`--verify-grad`)

`kernac verify-grad` (or `kernac build ... --verify-grad`) emits an executable whose
`main` initializes every tensor parameter with deterministic well-conditioned
`rand(seed, scale)` values, calls each `<fn>_grad`, copies analytic gradient slabs,
and performs central finite differences with `eps = 1e-3` in f32:

`numeric = (L(x + eps) - L(x - eps)) / (2*eps)`

- Tensors up to 24 elements are fully checked; larger tensors are sampled at 24
  evenly spaced indices per gradient parameter.
- Pass criterion: `max_abs_err <= 1e-3` for every `@grad` function.
- The verifier prints one `VERIFY_GRAD <fn> ... PASS|FAIL` line per function and
  `ALL_GRAD_CHECKS_PASSED` or `GRAD_CHECKS_FAILED`.
- This verifier is a finite-difference audit of analytic gradients, not a proof of
  correctness for arbitrary inputs.

## 6. Arena memory model

### `--print-mem-plan` (compile-time static memory plan)

`kernac check <file> --print-mem-plan` (also accepted by `build` / `verify-grad`)
prints a deterministic compile-time estimate that mirrors codegen's allocation
sequence: persistent tensor state, Engram table bytes (inactive host RAM), AdamW
optimizer state (2 x f32 moments, malloc), INT8 packed weight buffers (int8 +
per-channel f32 scales, malloc), KV cache bytes (0 in v0.2.0), the largest
`@grad` call's forward-activation and gradient-adjoint slab totals, the peak
arena usage from an abstract simulation of every allocation (loop bodies and
`arena { }` blocks reset their bump mark), and an estimated total peak RSS
(baseline ~12.0 MB zig-cc C11 binary + arena peak + AdamW + INT8). No runtime
guessing: calling the builtin `arena_peak()` in the program prints the actual
arena high-water mark, and the test suite asserts it equals the static plan for
`examples/kerna_arch_v2.krn` (243,584 bytes).

- A `KernaCtx` owns one contiguous arena slab (`aligned_alloc(64, capacity)`).
  Default executable capacity: 64 MiB; verifier: 128 MiB. Environment variable
  `KERNA_ARENA_BYTES` may raise it.
- `kerna_arena_alloc` is a 64-byte-aligned bump pointer; allocation does not call
  `malloc`, `calloc`, `free`, or `realloc`. Exhaustion is a hard runtime error with
  a diagnostic.
- Every tensor value and adjoint slab is allocated from the arena. An explicit
  `arena { ... }` block saves a mark on entry and restores it on exit.
- Every `for`/`while` loop body in generated C automatically saves/restores an arena
  mark, so tensor temporaries inside loops are reused every iteration and cannot
  grow the arena across iterations. `break`/`continue` restore all active marks up
  to and including the innermost loop mark before branching.
- AdamW moment buffers (`m`, `v`) are persistent, not per-step temporaries. The
  compiler scans each function for `adamw(w, ...)` calls and emits
  `kerna_adamw_bind(&w)` at the declaration of `w`, before the training loop.
  `kerna_adamw` lookup takes a fixed registry scan and performs no allocation in
  the loop.
- `cross_entropy` uses a stack buffer for `classes <= 4096`; larger class counts use
  an arena scratch allocation (still no `malloc`/`free`).
- The only allocations in generated training programs happen during context/pool
  init, tensor declarations outside loops, and AdamW binding — none in the hot step.
- Caveat: early `return` from inside a loop/`arena` block does not restore the mark
  (the returned tensor may point into that arena region). Avoid returning tensors
  allocated inside an `arena { ... }` block whose mark you expect to be reclaimed.

## 7. Execution backends

### Tested: portable C11 + pthread work-sharing pool + AVX2/FMA microkernels

- `kernac` emits a single C11 file and compiles with
  `-std=c11 -O3 -funroll-loops -march=native -ffast-math -pthread -lm`
  (unless `--no-native` / `--no-fast-math`).
- **f32 matmul (v0.3.0):** when compiled with AVX2+FMA (`-march=native` on an AVX2
  host) the runtime calls a cache-blocked, register-tiled 8-row x 8-column
  microkernel (`KERNA_GEMM_KC=128`; 8 ymm accumulators, packed A panel,
  `_mm256_fmadd_ps`, software prefetch). Non-multiple-of-8 row/column tails and the
  `KERNA_SIMD=scalar` path use the exact v0.2.0 scalar outer-product row kernel.
  ABI: both paths agree within `<1e-4` (in practice identical to printed precision
  on the test shapes).
- **INT8 W8A8 (v0.3.0):** the AVX2 path widens signed int8 x int8 to 16-bit
  (`_mm256_cvtepi8_epi16`) and accumulates pairwise products with
  `_mm256_madd_epi16` into int32 lanes for 8 output columns at once, followed by a
  horizontal reduction; the int32 sums are bit-exact with the scalar path, so
  dequantized outputs are identical. Requires `__AVX2__` (FMA not needed).
- Parallelism: a persistent pthread pool splits rows across `KERNA_THREADS` (default
  = online CPUs). Operations parallelize only when estimated work
  `rows*cols*inner >= KERNA_PAR_MIN_WORK` (default 2,000,000 MACs for matmul; small
  ops stay single-threaded to avoid synchronization overhead). The authoring
  container had no system `omp.h`, so the built-in pthread pool is the tested
  work-sharing implementation; the generated code has no OpenMP dependency.
- No CBLAS/OpenBLAS/MKL linkage is used; the SIMD microkernels are hand-written
  intrinsics in `runtime/kerna.h`.

### Experimental, untested on GPU: `--backend cuda`

- Emits a self-contained `.cu` file with forward CUDA kernels for the tensor ops
  (`matmul`, binop, unary/GELU, RMSNorm, softmax, transpose, scale, MSE,
  cross-entropy), host launch wrappers, and a GPU self-test `main()`.
- Validated on the authoring host only structurally (balanced delimiters, expected
  kernel symbols). It has **not been compiled with nvcc or run on an NVIDIA GPU**.
- It does not lower arbitrary Kerna programs or autodiff to GPU yet. GPU training,
  multi-GPU collectives, and a TPU/PJRT backend are roadmap items.

## 8. Limits of v0.3.0

- No generics, modules, traits, closures, methods, strings as first-class values,
  dynamic arrays, or file I/O libraries.
- Tensor rank is limited to 1 or 2; only f32; no slicing, reshape, gather, conv,
  embedding, or batched >2-D ops. (Token embeddings are done as one-hot matmul;
  `rope(x, period)` supports the `[B*H*T, d]` head-batched layout on rank 2.)
- `@grad` functions are straight-line SSA; no differentiable control flow. The
  shared-core looped block is unrolled in source (same weight variables reused
  k times), so k is a compile-time constant. Adaptive early-exit is an inference
  loop (`for it ... { ... if conf >= thr { break; } tensor_copy(...) }`) written
  in Kerna, not a differentiable halting unit.
- Net2Net growth in the runtime is **width-doubling only** (`H -> 2H`) for an MLP
  or SwiGLU FFN pair; no depth growth, no cross-layer cell surgery.
- `mse_loss`/`cross_entropy` produce `[1]`; no reduction axes.
- `int8_quant_eval` covers matrix multiplications only (not SwiGLU); no int8
  KV cache; KL divergence is not computed by the runtime.
- No KV-cache primitive or GQA/sliding-window attention builtin in v0.3.0.
- The CPU backend is optimized for small/medium MLP/Transformer-block shapes; no
  claim is made that it beats MKL/PyTorch for large GEMMs, GPU workloads, or full
  LLM training. PyTorch `torch._int_mm` (oneDNN int8 GEMM) is still 6-15x faster
  than Kerna's W8A8 `int8_quant_eval` at 256-1024 because Kerna's kernel re-reads
  the weight matrix once per activation row and also quantizes activations.
- Compiler diagnostics are single-error (first error aborts compilation).
