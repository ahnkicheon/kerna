# Kerna Language Specification (v1.14.0)

Kerna is an ahead-of-time compiled, statically typed language for general-purpose
programming and AI training. A `.krn` source is compiled by `kernac` to a
standalone C11 translation unit and then to a native executable. There is no
Python runtime, no garbage collector, and no runtime autograd tape.

> Status: experimental v1.0.0, created with AI assistance. This document describes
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
>
> v0.4.0 adds the Phase 4 runtime primitives: `int8_gemm_raw(x, w)` (raw
> pre-quantized INT8 GEMM, no activation quantization / scale = 1) and
> `simd_level()` (0 scalar, 2 AVX2+FMA, 512 AVX-512); AVX-512 packed-B f32 GEMM
> (8x32 FMA microkernel, cooperative B-panel packing + barrier, MC/NC/KC
> blocking, AVX2 8x8 fallback below 65,536 MACs) and AVX-512 VNNI INT8 W8A8
> (VNNI packed weights cached once per weight matrix, `-128*sum(w)` bias
> correction, vectorized activation quantization) when compiled with
> `__AVX512F__/__AVX512BW__/__AVX512VL__/__AVX512DQ__` (+ `__AVX512VNNI__` for
> INT8), with the v0.3.0 AVX2 and exact scalar paths kept as fallbacks.
>
> v0.5.0 adds the Phase 5 runtime primitives and tuning: **`gdn_scan(q, k, v,
> wb, wa)`** (fused Gated DeltaNet linear-attention delta-rule scan with
> per-head L2-normalized q/k and per-head RMSNorm output; AVX-512 fast path for
> `dh = D/H = 16`, scalar fallback for other head dims; static reverse-mode
> backward and `--verify-grad`), **`gram_cos_loss(student_h, teacher_h)`** (PRH
> cosine-Gram geometric alignment loss: column-center, L2-normalize rows, mean
> squared difference of the two N×N cosine-Gram matrices; static backward), a
> compile-time **KV-savings report** in `--print-mem-plan` for `gdn_scan` call
> sites, a **spin-then-sleep work-sharing pool** and spin-then-sleep GEMM B-pack
> barrier (`KERNA_POOL_SPIN`), a 64-wide + raw-fast-path AVX-512 INT8 activation
> quantizer, and row-parallel `rope` / `softmax` / tiled `transpose` / `scale`.
>
> v0.6.0 adds Phase 6 runtime improvements (no new source-level builtins):
> **AVX-512 vectorized `gdn_scan` backward for `dh = 16`** (the reverse sweep
> keeps the 16 adjoint rows `dS` in zmm registers across T, mirrors the forward
> recompute in zmm, scalar fallback for other `dh` / `KERNA_SIMD=scalar`), a
> **precomputed RoPE cos/sin cache keyed by `(period, D)`** (forward and
> backward tables, zero `sin/cos` calls in the hot loop, AVX-512 16-wide
> rotation when `D % 16 == 0`, scalar fallback uses the same tables), and an
> **AVX-512 Cody-Waite + degree-6 polynomial fast `expf` inside `softmax`**
> (for rows with `D >= 16` and SIMD enabled; max relative error `1.18e-7` over
> 4M points in `[-88, 88]`, inputs `< -88` flushed to 0, double-precision row
> sum, scalar `expf` fallback). `tests/test_v6_ops.krn` / `tests/grad_ops_v6.krn`
> cover parity (`<= 1e-4` vs scalar) and finite-difference gradients.
>
> v0.7.0 adds Phase 7 runtime improvements and two elementwise builtins:
> **`sigmoid(x)`** and **`silu(x)`** (differentiable; AVX-512 16-wide using
> `kerna_exp512`, scalar fallback), **AVX-512 RMSNorm** forward + backward
> (16-wide float FMA sum + `vrsqrt14ps`/Newton inverse RMS; scalar fallback
> keeps the double accumulator; parity `< 1e-5`), **AVX-512 SwiGLU**
> (forward-only fused gate/up 16-column dot blocks + `silu512`; backward uses
> `kerna_sigmoid512` for `dg/du`, 16-wide FMA reduction for `dx` and 16-wide
> rank-1 updates for `dWg`/`dWu`), a clamped scalar `kerna_sigmoidf`
> (`-x` clamped to `[-88, 88]`, preventing `-ffast-math` NaN on extreme
> inputs), and `KERNA_NO_PTHREAD` single-threaded build parity (verified
> bit-identical). `tests/test_v7_ops.krn` / `tests/grad_ops_v7.krn` cover
> scalar-vs-AVX-512 parity (`<= 1e-5` normalized) and finite-difference
> gradients (incl. `D=37`/`N=40` tails and `D=512`).

> v0.8.0 adds Phase 8 runtime improvements (no new source-level builtins):
> **row-blocked parallel + AVX-512 `kerna_grad_swiglu`**. The M rows are split
> across the pool threads; each thread walks its rows in groups of `rg` rows
> (8 for the usual `D=64 -> FF=128` shape, shrunk so `rg*N <= 4096`) with
> thread-private `dg/du` `[rg,N]` buffers so each `Wg/Wu` row and each
> thread-private `dWg/dWu` partial panel is loaded once per group instead of
> once per row. `dx` rows are written only by their owning thread; `dWg/dWu`
> accumulate into per-thread `[K,N]` panels and after a spin-then-sleep barrier
> the partials are reduced in parallel (disjoint slices) straight into the
> caller's `dWg/dWu`. Parallel path engages when `M*K*N >= 200,000`
> (`KERNA_V8_GRAD_MIN_WORK` overrides); `nth == 1` keeps the same `rg` blocking
> and accumulates directly. `KERNA_SIMD=scalar` runs the same blocking with
> scalar loops, every AVX-512 path keeps its `N % 16 != 0` scalar tail, and the
> result differs from the v0.7.0 serial kernel only in the association of the
> final partial-sum reduction (~1 ulp; 62-key parity `2.13e-07` scalar-vs-SIMD,
> `2.24e-07` 1T-vs-4T and `-DKERNA_NO_PTHREAD`).
> Also fixes a latent **StoreLoad (Dekker) lost-wakeup race** in the
> spin-then-sleep pool and both spin-then-sleep barriers: the `sleepers` load
> after publishing `seq`/`ready` could be reordered before the store on x86
> TSO, letting a worker increment `sleepers` yet read the old `seq` and sleep
> while the main thread saw `sleepers == 0` and skipped the broadcast (all
> threads asleep forever). A `__atomic_thread_fence(__ATOMIC_SEQ_CST)` after
> the publish store plus `__ATOMIC_SEQ_CST` on the `sleepers` increment close
> the window (reproduced intermittently with a traced T=256 4-thread model;
> 40/40 clean runs after the fix). New example
> `examples/kerna_arch_v8_attn4.krn` promotes the v0.7.0 ablation winner
> `ATTN4` (4 distinct full RoPE attention layers, D=64: 100.0% acc / 0.0004 CE
> on `mix_induction`), and `harness/bench_longctx_v080.py` measures the real
> T=64/128/256/512 `ATTN4` vs `GDN_3to1` crossover (`ms/step`, `infer_us`,
> `arena_peak()`, analytic KV bytes). `tests/test_v8_ops.krn` /
> `tests/grad_ops_v8.krn` cover the parallel backward (parallel threshold
> shapes, `N=40` tail, uneven 71-row split, two-call accumulation).

> v0.9.0 adds Phase 9: **auto-sized static arena** and the fused tiled
> online-softmax flash attention + RoPE builtin **`flash_attn_rope(q, k, v [,
> period [, scale]])`**. `kernac` now emits the compile-time static arena peak
> from the `--print-mem-plan` simulation plus headroom `max(64 KiB, peak/16)`
> (64 B rounded, 1 MiB floor) as the single `aligned_alloc` slab instead of the
> fixed 64 MiB (`kerna_ctx_init(&ctx, <bytes>)`), so `T=1024` models run without
> blowing up small binaries; the generated verifier gets its own auto size
> (params + largest `@grad` call + forward call + headroom); runtime overrides
> are `KERNA_ARENA_MB=N` (raise or lower) and `KERNA_ARENA_BYTES=N` (raise
> only); new builtin `arena_cap()` reports the active slab capacity.
> `flash_attn_rope` computes `softmax(scale · rope(q,period) @ rope(k,period)^T)
> @ v` with Br=32 × Bc=64 blocks and an online `(m, l, O)` rescale — **no
> [T, T] score/probability matrix is materialized** in forward or backward.
> Scores use an AVX-512 4-row×4-zmm kernel (or scalar); online `m/l` are
> accumulated in double with `kerna_exp512`; O/P@V, dQ, dK, dV are 16-wide
> across D with scalar tails for `D % 16 != 0` and a full scalar fallback
> (`KERNA_SIMD=scalar`); RoPE uses the v0.6.0 `(period, D)` cos/sin cache
> tables and the backward applies the inverse rotation with `kerna_grad_rope`.
> The static backward recomputes block scores in two passes per query block
> (pass A row max/sum, pass B dQ/dK/dV), keeps per-thread `[T, D]` dK/dV
> partials reduced in fixed tid order, and parallelizes query blocks when
> `T >= 64` and `T²·D >= 2,000,000`. Auxiliary memory is cached heap scratch
> O(T·D) (realloc-grown once, freed in `kerna_ctx_free`). New official example
> `examples/kerna_arch_v9_flash.krn`, new tests `tests/test_v9_ops.krn` /
> `tests/grad_ops_v9.krn`, and the T=512/T=1024 three-way bench
> `harness/bench_longctx_v090.py` (`ATTN4` vs `ATTN4_flash` vs `GDN_3to1`).

> v1.0.0 is the **milestone release** of the v0.9.0 language and runtime: it
> introduces **no new syntax, builtins or runtime behaviour** (only the
> `__version__` string changes). It integrates and verifies the two v0.9.0
> long-context pieces in one model: the new official example
> `examples/kerna_arch_v10_hybrid_flash.krn` (Engram + 3×`gdn_scan` + 1×
> `flash_attn_rope` + SwiGLU + LayerScale(0.1), D=64, H=4, dh=16 — block 3
> alone uses `flash_attn_rope(qr3, kr3, v3)` instead of the reference
> `rope → qkᵀ → scale → softmax → pv` pipeline), the fourth benchmark arm
> `GDN_3to1_flash` in `harness/bench_longctx_v100.py` with real T=512 / 1024 /
> 2048 measurements (standard `ATTN4` skipped at T=2048 because its predicted
> static arena peak 488,673,536 B exceeds the 256 MB OOM-risk threshold), test
> section 13/13, and tag `v1.0.0`. At T=2048 `GDN_3to1_flash` measures
> 31.51 ms/step (min of 3 interleaved trials), 73.84 MB `arena_peak()`,
> 92.7 MB peak RSS and 1,060,864 B analytic KV/state (−74.7% vs 4 full
> attention layers); the v10 example reaches 100.0% acc / 0.000658 CE with
> `arena_peak()` 2,040,192 B == static plan and `--verify-grad` 2.192e-05.
> A 5-seed T=16 paired check (`harness/v10_seed_check_results.json`) shows the
> block-3 flash rewrite does not change model quality systematically (mean CE
> 0.2089 vs 0.1678, acc 93.4% vs 94.8%, paired ΔCE +0.10σ; the 1200-step toy
> trajectory is chaotic and seed 101 flips basin), so the official example
> uses the arch_v6 generator's seed-202 streams.

> v1.2.0 adds Phase 12 runtime primitives (no syntax change). (1) **GQA-batched
> `flash_attn_rope` dispatch**: work items are `(KV head, query block)` and all
> `G = HQ/HKV` query heads of a KV head share one K-block transpose (forward,
> backward pass A, and the K/V transposes of pass B); items are stolen in
> descending query-block order through an atomic `next_w` cursor; `dh=8`
> accumulation GEMMs/scale pack **two output rows per zmm** (16 active lanes
> instead of 8), `dh=16` accumulation GEMMs block **4 output rows** per B-row
> load; dK/dV partials stay per-thread and reduce in fixed tid order. (2)
> **`flash_attn_decode_i8(q_t, k_t, v_t, kcache, vcache, pos [, period [, scale
> [, hq]]])`**: INT8 quantized streaming KV decode; `kcache`/`vcache` are
> `[CAP, DKV/4 + HKV]` f32 tensors whose row bytes `[0, DKV)` hold `DKV`
> signed int8 codes (4 per f32 word, little-endian) and whose `HKV` floats at
> word offset `DKV/4` hold per-(row, kv-head) f32 dequant scales
> (`scale = amax/127`, round half away from zero, clamp ±127); K/V are
> dequantized on the fly in registers (no f32 cache copy); cache is 2.67×
> (dh=8) / 3.20× (dh=16) smaller than the f32 GQA cache; inference-only.
> (3) **`top_k_idx(x, k)`** → `[rows, k]` f32 token indices (descending logit
> order, stable ties = smaller index first; `k` positive literal `<= 128`,
> `<= x.cols`; sorted top-k threshold + 64-wide AVX-512 block-max skip) and
> **`argmax(x)`** → i32 flattened index of the first maximum (AVX-512
> two-pass, scalar fallback `< 16` elements). `--print-mem-plan` reports the
> INT8 decode cache vs f32 GQA and MHA-equivalent bytes. New tests
> `tests/test_v12_ops.krn`, `tests/test_v12_parity.py`; bench
> `harness/bench_v120.py` (paired v1.1.0 vs v1.2.0, scaling, micro, spin).
>
> v1.3.0 adds Phase 13, a mixed-precision **GALA-style KV decode** builtin (no
> syntax change): **`flash_attn_decode_gala_i84(q_t, k_t, v_t, kcache, vcache,
> pos [, period [, scale [, hq [, pos_dims]]]])`**. Every cache row stores a
> per-(row, kv-head) symmetric **INT8 base** (`scale = amax/127`, round half
> away from zero, clamp ±127) plus a per-(row, kv-head) symmetric **INT4 stage
> residual** on the content dims (`r = x − base`, `s4 = amax(r)/7`, 4-bit
> two's-complement nibbles packed 8 per f32 word, clamp ±7). The positional
> (RoPE) channels exist in the KEY only: per head the **last `pos_dims` dims**
> (slowest-rotating RoPE pair(s); default `pos_dims = (dh/4)` rounded down to
> an even number: 4 for dh=16, 2 for dh=8) stay at base INT8 only (no stage
> nibble), so the positional key component is never below 8 bits; because the
> value has no positional part, all value dims are stage-refined. The cache is
> therefore asymmetric: `kcache : [CAP, ROW_WK]` with
> `ROW_WK = DKV/4 + ceil(HKV*(dh−pos_dims)/8) + HKV + (HKV if content > 0)` and
> `vcache : [CAP, ROW_WV]` with `ROW_WV = DKV/4 + ceil(HKV*dh/8) + 2*HKV`.
> K/V are reconstructed on the fly in registers (base code × s8 + stage code ×
> s4); AVX-512 fast paths for dh=16 (16-wide base + masked 16-wide stage, nibble
> unpack via SSE `_mm_unpacklo_epi8`) and dh=8 (256-bit), scalar fallback;
> inference-only (`@grad` rejects it at build time); single-threaded like the
> other decode kernels. `--print-mem-plan` reports the mixed 8b/4b cache vs
> f32 GQA, MHA-equivalent and v1.2 INT8 bytes (K/V row words, content dims,
> B/token). Measured on identical fixtures (GQA 4:2 dh=16 T=64, uniform):
> rel L2 0.0220% vs 0.3514% for INT8 (16× better) at 124 B/tok vs 80 B/tok
> INT8 and 256 B/tok f32 (2.06× smaller than f32 GQA, −75.8% vs MHA);
> outlier-10× KV: rel L2 0.0664% vs 0.8126% INT8; per-token decode latency
> +56% vs f32 dh=16 / +35% vs f32 dh=8 (on-the-fly nibble unpack + second
> FMA). New tests `tests/test_v13_ops.krn`, `tests/test_v13_parity.py`;
> bench `harness/bench_v130.py`; test suite **16/16**.

> v1.4.0 adds Phase 14 (no syntax change). **(1) Parallel block-max tournament**
> for `argmax` / `top_k_idx` on large vocab: when V >= the compiled threshold
> (`KERNA_V14_TOPK_PAR_MIN_V` / `KERNA_V14_ARGMAX_PAR_MIN_V`, both 2^22 =
> 4,194,304 measured on the shared 4-vCPU host) and the pthread pool has
> nth > 1 threads, each thread scans a contiguous chunk with the same 64-wide
> AVX-512 block-max skip (or scalar insertion) scan and keeps its local top-k /
> (max value, first index); partials merge under the strict order (logit desc,
> index asc) so the result is identical for every thread count. Small V keeps
> the v1.2 single-thread path (no pool overhead). Env overrides
> `KERNA_V14_TOPK_PAR_MIN_V` / `KERNA_V14_ARGMAX_PAR_MIN_V` set the threshold
> (`1` forces the tournament; used by the unit test/bench). **(2)
> `sample_topk_topp(x, k, top_p, temp, seed)`** → `[rows]` f32 token ids:
> stable top-k candidates → temperature softmax over the k candidates
> (`expf((logit_i − logit_0)/temp)`) → top-p nucleus prefix (smallest m with
> cumulative >= top_p · total) → inverse-CDF draw from a splitmix64 stream
> seeded by `seed ^ row·0x9E3779B97F4A7C15` (`u = (next >> 11)/2^53`, first
> cumsum > u · kept prefix sum, else last kept). Inference-only (`@grad`
> rejects it); deterministic for a given row logits/k/top_p/temp/seed. **(3)
> `gdn_verify_tree(q, k, v, wb, wa, parents, state0)`** (TreeStack-style,
> arXiv:2612.44947 minimal C11 prototype) → `[N, H·D]` output for every node of
> a draft tree given as `parents [N]` (f32 integers, parent[i] < i, −1 = root
> attached to the flattened initial state `state0 [H, dh·dh]`): one working GDN
> state + a minimal snapshot stack ordered by Ershov/Sethi-Ullman demand with
> the largest-demand child visited last (Ershov-Last). Peak live saved slots =
> E(tree) − 1 (`gdn_tree_slots(parents)` returns it): 0 for a chain, 4 for a
> 31-node perfect binary tree, 6 for 127 nodes, 7 for 255 nodes — 6.2× / 18.1×
> / 31.9× less state memory than naive per-node cloning. Restore is an exact
> snapshot copy (no inverse-update error); dh=16 AVX-512 step (same op order as
> v0.5.0 `gdn_scan`) + scalar fallback; inference-only; single-threaded; a
> chain's output is bit-identical to sequential `gdn_scan` (max abs diff 0.0 in
> tests). Test suite **17/17** (`ALL_TESTS_PASSED`, 32/32 compile-fail, 18 grad
> fixtures), NumPy/PyTorch parity 87/87 (max 1.72e-05; top-k/argmax/sampling
> token ids exact, GDN tree all nodes vs sequential recurrence), scalar-vs-AVX
> 2.45e-07, 1T-vs-4T / NO_PTHREAD 0.0, `arena_peak()` 524,544 B == plan.

> v1.5.0 adds Phase 15 (no syntax change beyond one optional literal). **(1)
> Packed IEEE binary16 scales** on **`flash_attn_decode_gala_i84(q_t, k_t, v_t,
> kcache, vcache, pos [, period [, scale [, hq [, pos_dims [, scale_f16]]]]])`**:
> `scale_f16` is an integer literal `0` (default, v1.3.0 f32-scale layout
> unchanged) or `1`. With `scale_f16=1` each (row, kv-head) stores its two
> scales in **one f32 word** — low 16 bits = base scale `s8`, high 16 bits =
> stage scale `s4` (0 if no key stage) — as IEEE 754 binary16 (software
> round-to-nearest-even conversion, normal fast path + subnormal/Inf/NaN,
> f16 overflow saturates to 65,504); row widths become `ROW_WK = DKV/4 +
> ceil(HKV*(dh−pos_dims)/8) + HKV`, `ROW_WV = DKV/4 + ceil(HKV*dh/8) + HKV`.
> The scale is **round-tripped through binary16 before quantizing**, so codes
> and residual use the exact scale the decoder reads. **(2) dh=32/64 AVX-512
> chunk kernels**: the GALA decode key/value loops are general 16-dim AVX-512
> chunks for any `dh` multiple of 16 up to 256 (dh=16 = 1 chunk, 32 = 2,
> 64 = 4), `dh=8` keeps its 256-bit path, other head dims are scalar.
> Measured (PyTorch reference of the exact rules, 143/143, max 1.91e-05):
> dh=16 f16-scale rel L2 **2.63e-4** (f32-scale 2.20e-4, INT8 3.51e-3) at
> **108 B/tok** (6,912 B) vs 124 f32-scale / 80 INT8 / 256 f32; dh=32
> **2.47e-4** (2.44e-4 / 3.36e-3) at 200 B/tok; dh=64 **2.71e-4** (2.74e-4 /
> 3.63e-3) at 384 B/tok; dh=8 **2.10e-4** (1.93e-4 / 3.25e-3) at 64 B/tok;
> f16 saves 16 B/tok at hkv=2 (8 B/tok when the key has no stage) and costs
> **1.10–1.23×** decode latency vs f32-scale GALA (software conversion in the
> per-row scale path); GALA is still 1.33–1.41× larger than INT8. Subnormal/
> underflow limit: at input amplitude ~1e-6 (`s8 < 2^-25`) the f16 scale
> rounds to 0 and accuracy collapses (rel L2 7.7% vs 0.021% f32-scale).
> **(3)** new integration example `examples/kerna_infer_v15_pipeline.krn`
> (GDN_3to1_flash prefill + GALA f16 KV cache warm + `gdn_verify_tree` chain
> + `sample_topk_topp`, `arena_peak()` 904,384 B == plan). Test suite
> **18/18** (`ALL_TESTS_PASSED`, 34/34 compile-fail, 18 grad fixtures),
> scalar-vs-AVX 7.98e-08 over 145 keys, 1T-vs-4T / NO_PTHREAD 0.0.

> v1.6.0 adds Phase 16 (no syntax change beyond one more optional literal
> value). **(1) F16C hardware f16 conversion**: the GALA f16 scale path uses
> the single hardware instructions `_cvtss_sh` / `_cvtsh_ss` when the runtime
> is compiled with F16C (`-march=native` on this host defines `__F16C__`);
> the v1.5.0 software converter stays as the fallback and
> `KERNA_F16C=0|scalar|off` forces it at runtime for a same-binary A/B. The
> hardware and software converters are bit-identical for every finite/Inf
> value (all 65,536 f16 patterns + 2M random f32; only NaN payloads differ).
> The hardware/software decision is hoisted to one `int hw` per decode call
> (a per-conversion branch cost ~37% in the hot loop); measured same-input
> 1T decode: F16C is **1.09–1.18× faster** than the software path in the same
> binary (dh=16 1.18×, dh=32 1.17×, dh=8 1.14×, dh=64 1.09×), so the
> f16-scale arm is now **1.06–1.12×** of f32-scale GALA (v1.5.0 software was
> 1.10–1.23×; 1.6–2.4× of f32 flash). **(2) packed 8-bit E8M0 exponent-only
> scales (`scale_f16=2`)** on `flash_attn_decode_gala_i84`: one byte per
> base/stage scale, value `2^(e−127)` with `e` the **ceiling** power-of-two
> exponent of `amax/127` (range `2^-127..2^+127`; `e=254` max, `e=255`
> reserved/NaN never stored; `e=0` = 2^-127, so the scale never underflows the
> way binary16 did). Row widths `ROW_WK = DKV/4 +
> ceil(HKV*(dh−pos_dims)/8) + ceil((HKV + (HKV if content > 0))/4)`,
> `ROW_WV = DKV/4 + ceil(HKV*dh/8) + ceil(2*HKV/4)` → **100 / 192 / 376 /
> 56 B/tok** at dh=16 / 32 / 64 / 8 (f16 108/200/384/64, f32-scale
> 124/216/400/80; E8M0 saves **8 B/tok** vs f16 and **24 B/tok** vs f32-scale
> at hkv=2, 16 B/tok when the key has no stage). The v1.5.0 underflow limit
> is gone: at amplitude 1e-6 (where f16 collapses to rel L2 7.7%) E8M0 gives
> **rel L2 5.70e-4** (f32-scale 2.13e-4); a PyTorch “clamp f16 to 2^-24”
> fallback was compared and only reaches 3.49e-2. The honest cost:
> power-of-two scales are ~1.86–2.17× the f32-scale rel L2 on normal inputs
> (dh=16 5.10e-4 vs 2.20e-4; dh=32 5.14e-4 vs 2.44e-4; dh=64 5.88e-4 vs
> 2.74e-4; dh=8 4.35e-4 vs 1.93e-4 — still 6–7× better than INT8 3.3–3.6e-3)
> and E8M0 decode is **1.08–1.13× slower** than f32-scale GALA but
> **0.97–1.07×** of the F16C f16 path (no longer clearly faster than f16 once
> F16C landed). **(3) multi-block long-row softmax**: a single row (or fewer
> rows than threads) with `D >= 16384` (AVX-512; 4096 on the scalar path) is
> split into `nth` column blocks across the pool (3 passes + 2 internal spin
> barriers; env `KERNA_SOFTMAX_LONG_MIN_D` overrides the threshold). Measured
> min-of-51-reps in a loadavg 0.76–0.86 window: D=131072 30.3→**9.07 µs**
> (3.34× at 4T, 2.00× at 2T), D=65536 14.8→5.40 µs (2.74×), D=32768
> 7.43→3.61 µs (2.06×), D=24576 5.57→2.99 µs (1.86×), D=16384 3.74→2.46 µs
> (1.52×); below the threshold the default run stays single-thread (D≤8192
> 4T == 1T; forcing the long path at D=1024 costs 6.7×, at 4096 1.0× slower
> than default, at 12288 it already wins 1.31×). AVX-512 row vs scalar is
> 5.7–6.5×. **PyTorch parity 211/211** (max 1.91e-05), scalar-vs-AVX
> 1.60e-07 over 213 keys, 1T-vs-4T / F16C-sw-vs-hw / NO_PTHREAD **0.0**,
> tests **19/19** (`ALL_TESTS_PASSED`, 35/35 compile-fail, 18 grad fixtures),
> `arena_peak()` 1,048,576 B == plan.

> v1.7.0 adds Phase 17 (no syntax change): **`gdn_verify_tree_i8(q, k, v, wb,
> wa, parents, state0) -> [N, H*D]`**, the v1.4.0 TreeStack GDN tree verifier
> with **per-head symmetric INT8 snapshot slots** (the Track B M4_GALA probe
> finding that a GDN recurrent state tolerates int8). Same arguments, Ershov-
> Last tree plan and per-node math as `gdn_verify_tree`; every saved snapshot
> slot stores one int8 code per state element (`scale = amax(S_head)/127`,
> round half away from zero via `kerna_q8_round`, clamp ±127) plus one f32
> scale per head, and RESTORE dequantizes `code*scale` back into the f32
> working state. A snapshot slot shrinks from `H*dh*dh*4` B to
> `H*dh*dh + 4*H` B = **3.94× at dh=16** (1,040 vs 4,096 B; 3.76× at dh=8),
> so total tree state `(1+slots)` shrinks **2.48× / 2.64× / 2.77× / 2.88×** for
> the 31/63/127/255-node perfect binary trees (20,480→8,256 / 24,576→9,296 /
> 28,672→10,336 / 32,768→11,376 B; chain16 has 0 slots so its 4,096 B working
> state is unchanged), and 91.8× less than naive per-node clones at N=255.
> The working state stays f32: a chain (slots == 0) is **bit-identical** to
> `gdn_verify_tree` / `gdn_scan` (max abs diff 0.0), and each branch restore
> pays exactly one int8 round trip. Honest A/B vs the f32 tree on identical
> inputs (H=4, dh=16, D=64; PyTorch/NumPy reference agrees with the kernel;
> shared 4-vCPU host, loadavg 6.13–6.40 window): uniform bin31/63/127/255
> rel L2 **0.0041–0.0048** (max abs 0.037–0.088, MAE 0.0023–0.0027); outlier-10×
> rel L2 **0.0090–0.0171** (max abs 0.13–0.63, MAE 0.0037–0.0043). The
> rejected alternative — quantizing the *working* state to int8 after every
> node step (simulated in NumPy/PyTorch, whole buffer would be 3.94× smaller
> including chain16) — is 1.18–1.45× worse in rel L2 on the trees and gives
> **0.37–2.18% rel L2 on chains where the shipped design is exact**, so it was
> not implemented in C. Cost in latency: 1.14–1.16× the f32 tree per call on
> AVX-512 (7.2 vs 6.2 µs bin31, 59.3 vs 52.1 µs bin255; 1.06× on scalar) due
> to the pack/unpack; still 1.65–1.71× slower than a flat `gdn_scan` (the win
> is memory, as in v1.4.0). Inference-only (`@grad` rejects it, incl. compile-
> fail fixtures `grad_fail_tree_i8.krn` / `shape_fail_tree_i8_state.krn`);
> `--print-mem-plan` prints a **GDN tree-verify INT8 snapshot stack** report
> line per `gdn_verify_tree_i8` shape (f32 working state, i8 slot bytes,
> per-slot ratio, slot=0/4/6/7 totals). Tests **20/20** (`ALL_TESTS_PASSED`,
> 36/36 compile-fail, 18 grad fixtures); v1.7 PyTorch/NumPy parity **221/221**
> (torch max 4.57e-05; numpy 0.0247 = one 1-LSB int8 code flip at a rounding
> boundary in BIN127), scalar-vs-AVX **3.10e-06** over 133 keys, 1T-vs-4T /
> `KERNA_NO_PTHREAD` **0.0**, `arena_peak()` 339,712 B == plan.

> v1.8.0 adds Phase 18 (no syntax change): **`gdn_verify_tree_i8c(q, k, v, wb,
> wa, parents, state0) -> [N, H*D]`**, the same TreeStack GDN tree verifier
> with **per-channel (per-column) symmetric INT8 snapshot slots** — one f32
> scale per (head, column `j`) of the `[dh*dh]` state (`scale_j = max_i
> |S[i,j]| / 127`, round half away from zero, clamp ±127). The choice came
> from a NumPy/PyTorch variant A/B on the same uniform + outlier-10× fixtures:
> per-head (v1.7.0) outlier rel L2 0.90–1.71% → per-row 0.43–0.47% → **per-
> column 0.16–0.24% (4.6–7.2× better; shipped)** → WHT-2D rotated per-head
> 0.21–0.28% outlier but 0.59–0.66% uniform (1.4× worse than per-head; rejected)
> → row×col geometric 0.18–0.20% (1,536 B slot; not shipped) → fp16 slots
> 0.008–0.010% (2,048 B slot; accuracy ceiling simulated in torch only).
> Per-column also improves uniform (0.24–0.30% vs 0.41–0.48%). A snapshot slot
> is `H*dh*dh + 4*H*dh` B = **1,280 B at dh=16** (3.20× smaller than the
> 4,096 B f32 slot; 192 vs 512 B = 2.67× at dh=8), so total `(1+slots)` tree
> state shrinks **2.22× / 2.34× / 2.43× / 2.51×** at bin31/63/127/255
> (20,480→9,216 / 24,576→10,496 / 28,672→11,776 / 32,768→13,056 B; 80.0× less
> than naive clones at N=255); the v1.7.0 per-head kernel stays unchanged
> (its 1,040 B slot gave 2.48–2.88×). The working state stays f32: chains are
> **bit-identical** (0.0) to `gdn_verify_tree` / `gdn_scan`. Bench A/B
> (seeds 9411–9415, AVX-512 1T, loadavg 0.23–0.40 window, 3 interleaved
> trials): outlier-10× rel L2 **0.145–0.261%** (max abs 0.040–0.177, MAE
> 0.00041–0.00054) vs per-head 0.644–1.255% — **3.3–4.8×** — uniform
> **0.264–0.278%** (1.68–1.83× better), outlier error no longer worse than
> uniform; latency **1.15–1.16×** the f32 tree on AVX-512 (same ~15% tax as
> v1.7.0; i8c/i8 0.99–1.00×, 1.25–1.28× scalar), 1.64–1.67× flat `gdn_scan`.
> The dh=16 AVX-512 pack/unpack uses one zmm per state row (a column-strided
> scalar loop was 3× slower and was replaced). New one-stop integrated
> example **`examples/kerna_infer_v18_full.krn`**: GDN_3to1_flash prefill →
> GALA E8M0 KV cache (1,600 B; no-underflow check amp 1e-6: E8M0 rel L2²
> 3.247e-07 vs packed-f16 5.967e-03) → 8-node branching draft tree verified
> with `gdn_verify_tree_i8c` (slots 1; block-0 rel L2² 5.420e-06 vs per-head
> 2.727e-05) → main-chain E8M0 decode → `sample_topk_topp` (`GEN =
> 19,62,15,50,47,25`) with `arena_peak()` 948,288 B == plan and `arena_cap()`
> 1,048,576 B == auto plan. Tests **21/21** (`ALL_TESTS_PASSED`, 37/37
> compile-fail, 18 grad fixtures); v1.8 PyTorch/NumPy parity **312/312**
> (torch max 3.391e-03 boundary flip; numpy 0.0247 one flip); scalar-vs-AVX
> **1.018e-05** (one 1-LSB flip, BIN63_I8C_SUM, 188 keys); 1T-vs-4T /
> `KERNA_NO_PTHREAD` **0.0**.
> v1.9.0 adds Phase 19 (no syntax change), two runtime families:
>
> **(a) BF16 activation path with F32 islands.** `matmul_bf16(A, B)` computes
> `C = round_bf16(round_bf16(A) @ round_bf16(B))` with f32 accumulation: A/B are
> packed to 2 B/element, a 4-row × 64-column tile keeps 16 zmm accumulators and
> stores the bf16-rounded result with `_mm512_cvtne2ps_pbh` (no horizontal
> reduction per output), and each k-pair broadcast feeds 4 panel loads into 16
> `_mm512_dpbf16_ps` (1,024 MACs). `add_bf16(a, b)` is the residual add in the
> activation dtype (`round_bf16(round_bf16(a) + round_bf16(b))`, equal to
> `cast_bf16(add(cast_bf16(a), cast_bf16(b)))` bit-for-bit, measured 0.0).
> `cast_bf16(x)` is IEEE round-to-nearest-even f32 → bf16 (`_mm512_cvtne2ps_pbh`
> on AVX512_BF16; bit-identical to the software rounder for every finite value,
> NaN payloads quieted), `bf16_hw_enabled()` reports the compiled-in hardware
> path. `KERNA_BF16=0|off|scalar|sw` forces the software rounder + f32-FMA path
> for a same-binary A/B. A Kerna bf16 activation is still an f32 arena slot
> holding a bf16-rounded value, so `arena_peak()` is unchanged; what changes is
> the packed working set (2 B/element) and the dot-product throughput. Measured
> block (two linears + residual, D = 256, loadavg 0.13–0.26): **1.78× / 1.68× /
> 1.59×** faster than f32 at T = 256/512/1024 (163–199 GFLOP/s vs 92–125) with
> rel L2 **0.40%** (max abs 0.094–0.105), and 1.53× / 1.34× / 1.30× with a 10×
> activation-channel outlier. Raw instruction throughput: `vdpbf16ps` 359
> GFLOP/s vs `vfmadd` 134 GFLOP/s (2.7×). Precision-sensitive pieces stay f32
> simply by not switching them — `gdn_scan` gates and recurrent state, output
> projection, head RMSNorm, router softmax, RoPE/Q keys — which is exactly what
> `examples/kerna_v19_bf16_islands.krn` does (`arena_peak()` 153,600 B == plan).
>
> **(b) Key-quantization axis study.** `flash_attn_decode_kaxis(q, k, v, kcache,
> vcache, kaux, kstage, pos [, period [, scale [, hq [, k_bits [, v_bits [,
> key_group]]]]]])` is the streaming single-token decode with the bit split and
> the key quantizer geometry as literals: `k_bits`/`v_bits` ∈ {8, 4} (signed
> per-token symmetric codes, `scale = amax/(2^(b-1)-1)`), `key_group = 0` →
> per-token symmetric keys, `key_group = g` → **grouped per-channel affine**
> keys (KIVI geometry, `scale = (max-min)/(2^b-1)`, zero point `min`, unsigned
> codes `0..2^b-1`, one group row per `g` tokens in `kaux`, the in-flight group
> staged exactly in `kstage` and re-quantized on every append). Values are always
> per-token symmetric, so K8V4 vs K4V8 is equal payload. The decode hoists
> `q·s` and `Σ q·z` per (query head, group), so grouped keys have no per-row
> dequant cost. Measured (batch 1, GQA 4:2, dh = 16, DKV = 32, full replay
> including the append, loadavg 0.26–0.32): cache **64.0–64.4 B/token** for
> K8V4/K4V8 (2.48–2.50× smaller than f32 GQA), decode **1.18–1.55×** the f32
> decode at L = 512/1024/4096 (grouped keys add 1.5–15% over per-token). Grouped
> keys cut the key reconstruction rel L2 **0.684% → 0.360%** (K8) and **11.35% →
> 5.69%** (K4) but the K8/K4 gap stays **15.7–17.8×** — the collapse reported for
> LLM acceptance (−0.25 pp) is **not reproduced** by this kernel-level metric on
> synthetic fixtures, and at g = 16 the 4-bit affine arm's attention weights are
> slightly worse than per-token (0.00990 vs 0.00949 L1) because of the per-group
> zero-point offset. Inference-only (`@grad` rejects it). Tests **22/22**
> (`ALL_TESTS_PASSED`, 39/39 compile-fail); v1.9 NumPy/PyTorch parity **33/33**
> (max abs 4.47e-08; bf16 RNE matches `torch.bfloat16` exactly), scalar-vs-AVX
> **1.20e-07** over 41 keys, 1T-vs-4T / `KERNA_BF16=0` / `KERNA_NO_PTHREAD`
> **0.0**.
> v1.10.0 adds Phase 20 (no syntax change), two runtime additions:
>
> **(a) `flash_attn_decode_gala_pc4(q, k, v, kcache, vcache, kaux, vaux, kstage, vstage,
> pos [, period [, scale [, hq [, group]]]])`** implements the Track B
> `pc_all22_4bit` format at the kernel level: one f16 scale + f16 zero point per
> (channel, group of `group` tokens, default 128), every K/V channel at 4 bits
> (2 codes per byte), the exact in-flight group staged in `kstage`/`vstage` and
> quantized once when it completes (`s = round_f16(max((max-min)/15, 1e-8))`,
> `z = round_f16(min)`), fused in-place decode (per-group `q·s` / `q·z` hoisting;
> value zero point folded once per group with the group's softmax weight sum;
> register accumulators for `dh % 16 == 0`). Cache 34.0 B/tok at group 128 vs
> 256 f32 GQA / 124 gala_i84 f32-scale / 108 f16-scale (7.53x / 3.65x / 3.18x);
> kernel-level rel L2 5.42% / 10.8% / 8.41% at L=512/1024/4096 vs gala_i84
> 0.02-0.05%; decode 1.53-1.91x f32 (slower than gala_i84 1.25-1.52x); open
> group exact (8-token replay rel L2^2 0.0). Inference-only.
>
> **(b) Neo-style measured-feedback tile autotuner** for `matmul_bf16`:
> runtime tile `{mc, ncb, kt, nth}` (row block / 4x16,4x32,4x64 panel microkernels /
> k-block pairs / pool threads via `kerna_pool_run_n`), `KERNA_BF16_TILE` override,
> generated `runtime/kerna_autotune_bf16.h` (one accepted shape 64x256x256:
> `mc=8,ncb=4,kt=0,nth=2`, 1.88x tuner / 1.32x release-bench wall, 1.55x CPU;
> 7 other shapes kept the v1.9.0 fixed tile), `tools/neo_autotune.py`.
> Tests **23/23** (`ALL_TESTS_PASSED`, 41/41 compile-fail); v1.10 NumPy/PyTorch
> parity **21/21** (max abs 3.88e-05), scalar-vs-AVX 4.17e-07, 1T-vs-4T /
> NO_PTHREAD 0.0, `arena_peak()` 114,432 B == plan.
>
> v1.14.0 adds Phase 24 (no syntax change): the **Gated DeltaNet-2 scan**
> **`gdn2_scan(q, k, v, eb, ww, wd, H) -> [T, H*dh]`** (clean-room C11 of
> NVlabs/GatedDeltaNet-2, arXiv:2605.22791): channel-wise erase gate
> `b_t∈[0,1]^dh` (key axis, logits `eb> [T,D]`), channel-wise write gate
> `w_t∈[0,1]^dh` (value axis, logits `ww [T,D]`) and channel-wise decay
> `a_t∈[0,1]^dh` (key axis, logits `wd [T,D]`): `S_t = (I − k_t(b_t⊙k_t)^T)
> D_t S_{t−1} + k_t(w_t⊙v_t)^T`; `H` is a positive integer literal
> (`D % H == 0`, `dh <= 64`); same per-head L2 norm, `1/sqrt(dh)` scale,
> `H·dh²` f32 state and per-head RMSNorm (eps 1e-6) as `gdn_scan`. AVX-512
> `dh=16` path + C11 scalar fallback; broadcast gates collapse to `gdn_scan`
> (rel L2² 2.30e-14); inference-only (`@grad` rejected at compile time).
> Same-binary scalar→AVX-512 paired median 15.40× (353.09 -> 23.02 µs/call,
> T=128 D=64 H=4, 9 trials), ×1.09 over `gdn_scan` AVX-512, dh=32/64 scalar
> only (×0.99). Tests 27/27, compile-fail 56/56, v1.14 NumPy parity 23/23.
>
> v1.15.0 adds Phase 25 (no syntax change): **`flash_attn_decode_kvarn(q, k, v,
> kcache, vcache, kaux, vaux, kstage, vstage, pos [, period [, scale [, hq
> [, tile [, k_bits [, v_bits [, rotate]]]]]]]) -> [1, DQ]`**, a clean-room C11
> implementation of the KVarN principle (huawei-csl/KVarN, arXiv:2606.03458,
> preset `kvarn_k4v2_g128`): orthonormal Hadamard channel rotation on post-RoPE
> keys and values (q rotated by the same H, output rotated back; `rotate=0`
> disables H), 4-iteration log-domain VarN alternating variance normalization
> over the tile (double recurrence, log scales clamped [-0.3, 10], variance
> clamped [1e-8, 1e8], best-imbalance snapshot), asymmetric RTN K per channel
> (`k_bits` ∈ {2,4,8}, default 4) / V per token (`v_bits`, default 2) with the
> VarN scales folded into f16 metadata (K `kr[r]·(ks[d]·c+kz[d])`, V
> `vc[d]·(vs[r]·c+vz[r])`), exact in-flight tile in `kstage/vstage`, remainder
> tail tile flushed at `pos = CAP-1` with its true row count. Inference-only.
> Honest verdict: keep as option (conditional) — at dh=16 tile=16 K4V2 loses to
> pc4 (rel L2² 0.0989 vs 0.00345 at the same 48.0 B/tok; K8V2 == K4V2, V2 is the
> bottleneck) and is 1.31–2.67× slower; `rotate=0` K4V4 beats pc4 (0.00243);
> bytes win only at dh≥32–64 (dh=64 tile=128 K4V2 114.0 vs pc4 136.0 B/tok).
> Tests 28/28, compile-fail 60/60, v1.15 NumPy parity 54/54.
>
> v1.16.0 adds Phase 26 (no syntax change, no new builtin): a **block-tiled
> fast path inside `gdn2_scan`** (llama.cpp CPU GDN tiling idea, clean-room
> C11). For a chunk of B tokens (default 16, 8 for dh>32; `KERNA_GDN2_CHUNK=1..16`
> overrides) it precomputes the token-independent work — q/k L2 norm, the three
> channel-wise sigmoids (AVX-512 `kerna_exp512` + `rcp14` + one Newton step; scalar
> Cody-Waite polynomial twin), `bk = b·k̂`, `wv = w·v`, `qk = q̂·k̂` — into
> per-head stack buffers, uses the exact readout identity
> `o = q̂ᵀ(a⊙S_old) + (q̂·k̂)·err`, keeps dh=16 state rows in zmm registers
> (4-way accumulators) and runs **new AVX-512 2-pass L1-tiled paths for
> dh=32/48/64** (W = dh/16 zmm per row; 1 store + 2 loads per state element per
> token); tail blocks `T % chunk` are exact. `KERNA_GDN2_TILE=0` restores the
> v1.14.0 kernels bit-for-bit in the same binary. Zero extra arena bytes
> (arena_peak unchanged). Same-binary A/B vs v1.14.0 baseline (1T, 7 trials,
> loadavg ~3.1): paired-median **×1.56–1.66** (dh=16), **×26.8–27.5** (dh=32),
> **×33.0–33.8** (dh=64); tiled scalar→AVX ×2.4–4.6; full-output rel L2² vs
> baseline ≤ 4.3e-14, vs NumPy float64 ≤ 2.7e-14 (max abs 1.7e-6); chunk
> 1/3/7 sweep bit-identical; 4T pool arms slower than 1T on the loaded shared
> host for both kernels (no 4T gain claimed); tests 29/29, compile-fail 60/60.
>
> v1.17.0 adds Phase 27 (no syntax change, no new builtin): **`gdn2_scan` is
> now differentiable inside `@grad(...)` functions** (it was inference-only in
> v1.14.0–v1.16.0). The static-AD planner accepts `gdn2_scan(q, k, v, eb, ww,
> wd, H)` (six tensor SSA inputs + the `H` literal) and codegen emits the
> reverse-mode kernel **`kerna_grad_gdn2_scan`** producing all six adjoints
> `(dq, dk, dv, deb, dww, dwd)`. Per head and token descending with `carry =
> dL/dS_t`: RMSNorm backward `do = r dy − (r²/dh)(dy·y) o`; `dq̂ = S_t do`,
> `dS = carry + q̂ doᵀ`; `derr = dSᵀ k̂`, `dk̂ = dS err`; `dA = dS − (b⊙k̂)
> derrᵀ`, `dbk = −A derr`, `db = dbk·k̂`, `dk̂ += dbk·b`, `da = ⟨dA, S_{t−1}⟩`,
> `carry ← a⊙dA`; `dv += w⊙derr`, `dww += v⊙derr·w(1−w)`, `deb += db·b(1−b)`,
> `dwd += da·a(1−a)`; per-head L2-norm chain rule with the 1e-12 clamp branch
> (`q` carries `1/sqrt(dh)`). **AVX-512 register-resident dh=16 reverse kernel**
> (`kerna_gdn2_grad_head16_avx512`) + generic scalar path for every `dh <= 64`
> (dh=32/48/64 have no AVX-512 gradient kernel in v1.17.0 — added in v1.18.0); reverse
> scratch `T·(dh²+2dh+1)` f32 per head lives in the shared heap scratch outside
> the arena (arena_peak unchanged); head-parallel pool when `T·H·dh² >= 200,000`
> and `H > 1`. The obsolete `@grad` rejection (`grad_fail_gdn2.krn`) is removed.
> Checks: `verify-grad` on `grad_ops_v117.krn` (7 `@grad` fns: dh=8/12/16/32/64,
> chain, scale) max abs err **6.14e-4** (tol 1e-3); float64 reference vs central
> differences rel-norm **<=1.2e-6** (max abs <=2.0e-10, all 6 inputs); kernel vs
> NumPy float64 **8/8 shapes** worst rel L2² **4.33e-12**, max abs **1.49e-6**;
> broadcast gates collapse to the `gdn_scan` gradient (`dq, dk, dv` and
> `Σdeb+Σdww == dwb`, `Σdwd == dwa`, rel L2² **<=2.5e-12**); in-kernel FD
> **1.45e-5**; AdamW training sanity loss **0.02004 -> 3.44e-6** (300 steps);
> `arena_peak()` 1,048,704 B == plan. Bench (1T, 7 trials, loadavg 3.61, D=64):
> dh=16 forward ×4.49–4.61, full `@grad` call **×3.55–4.09** (21.69→85.88 µs/call
> AVX vs 89.31→310.46 scalar at T=32→128); dh=32 `@grad` call ×1.07 (scalar
> grad kernel, forward inside the call AVX ×2.4). Tests **30/30**, compile-fail
> **60/60**, v1.17 parity 8/8 shapes + 4 FD shapes.
>
> v1.18.0 adds Phase 28 (no syntax change, no new builtin): **AVX-512 wide-head
> reverse-mode kernels for `gdn2_scan` at dh=32/48/64**
> (`kerna_gdn2_grad_head{32,48,64}_avx512`, macro
> `KERNA_GDN2_GRAD_DEFINE_WIDE_AVX512(NAME, DH, W)`; W = dh/16 zmm per channel
> vector, each state row a W-zmm stack row, `KERNA_GDN2_NOINLINE`). The grad
> kernel's forward recompute now uses the v1.16 chunk precompute
> (`kerna_gdn2_pre_avx512` + `kerna_gdn2_chunk(DH)` + readout identity
> `o = oA + (q̂·k̂) err`) and the reverse sweep never materialises
> `dS = carry + q̂ doᵀ`: pass 1 `derr_acc ← carryᵀk̂`, `dk̂_i ← ⟨carry_i, err⟩`,
> `dq̂_i ← ⟨S_t,i, do⟩`, `derr = derr_acc + (q̂·k̂) do`, `dk̂_i += q̂_i (do·err)`;
> pass 2 `dA_i = carry_i + q̂_i do − (b_i k̂_i) derr`, `da_i = ⟨dA_i, S_{t−1,i}⟩`,
> `dbk_i = −a_i ⟨S_{t−1,i}, derr⟩`, `carry_i ← a_i dA_i`, then vector `dv/dww`,
> `deb/dwd` and the per-head L2-norm chain rules (gates via
> `kerna_gdn2_sigmoid512`, same 1e-12 clamp branch). dh=16 keeps its
> register-resident kernel; non-multiples of 16 keep the scalar path; stack
> buffers only (zero extra arena bytes; heap scratch `T·(dh²+2dh+1)` f32/head
> unchanged). Checks: `verify-grad` on `grad_ops_v118.krn` (7 `@grad` fns:
> dh=32 T=1/5/17, dh=48 T=4, dh=64 T=3/9, chain) max abs err **1.00e-4**
> (tol 1e-3); kernel vs NumPy float64 **9/9 wide-head shapes** (dh=32/48/64 ×
> T=1/2/3/5/9/17/32, AVX and scalar) worst rel L2² **2.74e-12**, max abs
> **2.24e-7**, AVX-vs-scalar max rel **2.23e-6**; `test_v118_ops.krn` 14/14
> checks, 73 keys (in-kernel FD dh=32 **7.82e-6**, dh=64 **8.60e-6**; dh=32
> collapse ≤ 1.6e-12; T=256 dh=32 pool path; 1T-vs-4T **0.0**; chunk-3 **0.0**;
> AdamW dh=32 loss **0.03459 → 8.35e-6**; `arena_peak()` 1,048,704 B == plan).
> Bench (1T, 7 trials, loadavg 3.89–3.97, D=64): `@grad` call **dh=32 ×4.25 /
> 3.90 / 3.62** (27.56/57.18/119.45 µs vs scalar 116.98/220.39/430.55 at
> T=32/64/128 — v1.17.0 was scalar-only ×1.07), **dh=64 ×6.46 / 5.34 / 5.27**
> (37.53/84.53/174.23 vs 240.31/464.04/931.21), dh=16 unchanged ×3.60–4.18.
> Honest: 4 row-dot horizontal reductions per state row remain (transposed
> carry = future work); gates/norms recomputed in the reverse pass; 1T only;
> dh=48 parity-checked but not benchmarked. Tests **31/31**, compile-fail
> **60/60**, v1.18 parity 9/9 wide-head shapes.
>
> v1.19.0 adds Phase 29 (no syntax change, no new builtin): the dh=32/48/64
> `gdn2_scan` reverse kernels are rebuilt **transposed (column-major state)**
> (`KERNA_GDN2_GRAD_DEFINE_WIDE_AVX512(NAME, DH, W)` →
> `kerna_gdn2_grad_head{32,48,64}_avx512`): a state column is W = dh/16 zmm
> over i blocks, the internal forward recompute is a **single fused
> column-major pass** (`A_j = a⊙S_{t−1,j}`, `pred_j = ⟨b·k̂, A_j⟩`,
> `oa_j = ⟨q̂, A_j⟩` via paired `kerna_red2_512`, `err_j`, `o_j = oa_j + (q̂·k̂) err_j`,
> `S_t[:,j] = A_j + err_j k̂` → unchanged `Sstore` scratch, layout unchanged),
> and the reverse sweep accumulates over columns: pass DA
> (`dq̂ = Σ_j do_j S_t,j`, `dk̂ = Σ_j err_j carry_j + q̂ (do·err)`,
> `derr_j = ⟨k̂, carry_j⟩ + (q̂·k̂) do_j` with `dh/2` paired `kerna_red2_512` per
> token instead of `4·dh` horizontal row reduces), pass B (`dS = carry + q̂⊗do`,
> `da = Σ_j dS⊙S_{t−1,j} − (b·k̂)⊙⟨S_{t−1}, derr⟩`,
> `dbk = −a⊙⟨S_{t−1}, derr⟩`, `carry = a⊙dS − (a·b·k̂)⊗derr`), then a vectorised
> per-channel epilogue (`dk̂ += dbk·b + q̂ do_err`, `deb += dbk·k̂ b(1−b)`,
> `dwd += da a(1−a)`, dq/dk L2-norm chain rule). Also new: pure-C11
> **`kerna_kv_block_hash(tokens, n, lookahead_tokens)`** — MTP/EAGLE
> `lookahead_tokens=1` speculative KV block-hash guard: the block is
> `tokens[0..n-1]`, the lookahead window `tokens[n..n+lookahead-1]`, and both
> the window length and the window tokens are domain-separated into the
> 64-bit key (FNV-1a seed → `kerna_splitmix64` per slot), so a lookahead=0
> prefix cache and a lookahead=1 query never share a key at a block boundary
> (hit rate 0% explicitly instead of silent wrong-key reuse). Checks:
> v1.18 NumPy float64 parity re-run **9/9** (worst rel L2² **3.84e-12**, max
> abs **2.02e-7**); `test_v118_ops.krn` 14/14 (FD dh=32 **7.83e-6**, dh=64
> **8.61e-6**; AdamW 0.03459 → 8.35e-6); new `test_v119_ops.krn` 54 keys
> (scalar-vs-AVX **3.11e-6**, 1T / chunk-3 / NO_PTHREAD **0.0**; `arena_peak()`
> 1,048,704 B == plan); `tests/test_v119_kvhash.c` **29/29**. Paired A/B vs the
> v1.18.0 runtime (same `.krn` built twice, 1T, 15 trials, clean-pair median,
> loadavg 1.37): `@grad` call **dh=32 ×1.32 / 1.29 / 1.27**, **dh=48 ×1.29 /
> 1.27 / 1.21**, **dh=64 ×1.23 / 1.22 / 1.18** (T=32/64/128); `bwd~` est
> ×1.18–1.40; kernel-only ×1.33–1.45; dh=16 unchanged (×0.99–1.03). Honest:
> `derr_j` keeps one paired horizontal reduce per column pair; gates/norms
> recomputed; 1T only; fused single-loop backward (1.02–1.10× slower) and
> row-major+mirror forward (1.07–1.14× slower) measured and rejected. Tests
> **32/32**, compile-fail **60/60**, v1.19 kvhash 29/29.
>
> v1.20.0 adds Phase 30: the compiler builtin **`ternary_matmul(x, w)`** — a clean-room
> port of `projects/kerna-lut-lab/` `lut_mm` v0.3 into `runtime/kerna_lut_mm.h`
> (single-header static port: 5-trits-per-byte = 1.600 b/w packed ternary weights,
> tiled mirror `wt`, radix-32 `VPERMI2B` AVX-512 VBMI kernel, VPERMI2W and scalar
> fallbacks, per-token absmax int8 quantizer, roofline `lut_mm_auto_pick`) wired as
> `kerna_lut_matmul` / `kerna_lut_bind` in `runtime/kerna.h`. Dispatch: LUT only when
> the lamp is on (`KERNA_LUT_MM`, `0|off` disables), `KERNA_SIMD=scalar` is off,
> AVX-512 F+BW is compiled in, the shape rule picks LUT, and the call has at most
> `KERNA_LUT_MAX_T` tokens (default **6**, `0` = no limit); everything else is the
> existing W8A8 `kerna_int8_matmul` path. Paired A/B (same binary `KERNA_LUT_MM=0` and
> the v1.19.0 runtime baseline, 1T, 7 trials, loadavg 1.08–1.23): decode T=1
> **×1.42 (512²), ×2.29 (1024²), ×3.36 (4096×1024), ×3.30 (4096²), ×3.34 (8192×2048)**
> (563–678 vs 192–298 Gop/s); T=4/6 LUT ×2.07/×2.04; at T=8/16/64 the gate keeps
> int8 (×1.68–1.72 faster than forced LUT); dense-shape rule D1x4096 / D64x4096 → int8
> (×0.96–1.01); 256² borderline tie (×1.09); weight bytes 1.602 b/w (w only) /
> 3.203 b/w (with tiled `wt`) vs int8 1 B/w vs f32 4 B/w — memory win, NOT a claim over
> f32 GEMM. Also fixes a stale-slot bug in the pointer-keyed INT8 slot registry
> (v0.4–v1.19): `KernaQ8Slot` and `KernaLutSlot` now carry a sampled content
> fingerprint (`kerna_weight_fp`) and rebuild in place when it differs. Tests
> **33/33**, compile-fail **61/61**, `test_v120_ops.krn` 40 keys / 19 checks,
> `tests/test_v120_lut_mm.c` 50/50 checks (5 env modes + NO_PTHREAD).
>
> v1.21.0 adds Phase 31 (no new syntax/builtin): **`KERNA_LUT_COMPACT=1`** (or `on`/`true`, read at
> container build time) makes `lut_mat_make_tiled()` return with `wt = NULL` — the heap container is
> the block-major **1.600 b/w** `w` only (4096²: 3,358,720 B + 16,384 B scales = 3,375,104 B vs
> 6,733,824 B tiled vs 16,793,600 B int8 = **4.98× smaller than dense int8**; measured RSS delta
> 3,300 vs 6,584 KB), the VBMI kernels read it with the natural `Mpad` stride (`pf_r256` prefetch
> above the 1 MiB L2 gate), output is bit-identical and the speed cost is **0.4–3.5 %** on the
> EPYC 9R14 test host. The token gate becomes **thread-aware**: `kerna_lut_use(M, N, K, nth)` defaults
> to `M ≤ max(7, 4·nth)` (1T **7**, 2T **8**, 4T **16**) plus the ragged int8 edge clause
> (`M % 8 ≥ 5` with fewer 8-row blocks than pool threads → LUT: 4T T=21–23), with `KERNA_LUT_MAX_T=N`
> still a fixed override (`0` = no gate; suppresses the clause) and the gate applied only when the
> AVX-512 VNNI int8 path is the alternative (`-mno-avx512vnni` rebuild: no token limit). Measured on
> 1024², 7 trials, same binary 4 env modes × 1/2/4 threads, shared EPYC 9R14 loadavg 1m 1.33–3.73:
> boundary 1T 7 (T=7 55.5 vs 70.8 µs ×1.27 — v1.20.0's default 6 misrouted it), 2T 8, 4T 16; LUT
> 4-thread scaling ~3.6× (T=8 17.3 vs int8 38.0 µs ×2.2); `auto` worst 1.051× of the best forced path
> on all 19 boundary T at each thread count (2T T=17; 1T max 1.006, 4T max 1.030); decode LUT/int8 ×1.56 (1024²), ×1.83
> (4096×1024), ×2.35 (4096²), ×2.28 (8192×2048), ×1.27 (16384×512, new), 4096×256 ×0.98 tie leaning
> int8 (roofline picks LUT → auto +2–8 %, recorded as calibration follow-up); prefill T=64 int8
> ×1.49–1.54. Tests **34/34**, compile-fail **61/61**, `test_v121_ops.krn` 13/13 checks (7 env modes
> + non-VNNI build), `tests/test_v121_lut_compact.c` 26/26 checks (5 env modes + NO_PTHREAD),
> `benchmarks/v121_lut.krn` + `harness/bench_v121_lut.py` + `harness/memprobe_v121.c`.
>
> v1.26.0 adds Phase 36 (no new syntax/builtin): **GDN Tape-and-Fold lossless speculative verification rollback + row-invariant fixed-K-split reductions + position-keyed sampling** —
> new clean-room pure C11 header `runtime/kerna_tape_fold.h` (included last by `runtime/kerna.h`, clean-room of the GGUFlash `arXiv:2612.48743` principles only).
> The committed recurrent state `S_t` is never written by verification: one scratch working state walks the `N = k+1` verified rows (anchor row 0 + `k` draft
> candidates ≤ 16) and logs the per-row delta tape `alpha` (decay), `bk = beta*khat` and `err` (delta error) — `H*(2*dh+1)*4` B/row, i.e. **7.76× / 15.75× /
> 31.75× smaller** than one `[dh,dh]` state snapshot at dh 16/32/64. `kerna_tape_fold_fold(state, tape, a)` applies only rows `0..a` (anchor + `a` accepted
> candidates, `S ← alpha_r·S + bk_r⊗err_r`, `a ∈ [0,k]`, `-1` = reject all) so rows > a can never pollute the committed state (**0 bytes**); rounding-pinned
> `kerna_tf_mul_rn/add_rn/sub_rn/div_rn` (empty asm barriers, `divss` division) make fold(a) **bit-identical** to the verifier's working state at row a and to a
> sequential 1-row decode (batch k=1..16 vs sequential **0 bytes / 0 ULP**). `kerna_tape_fold_commit(tp, state, work, accepted)` copies the working state when
> `accepted == k` (bit-identical to fold(k)); `kerna_tape_fold_cycle` = verify + commit. **Row-invariant fixed-K-split reduction** `kerna_tf_dot_fixed` (16 fixed lane
> accumulators `lane[j & 15]` over K + fixed pairwise tree), `kerna_tf_proj_rowinv` / `_batched` (R=1..16 == single-row, exact bits) and **position-keyed sampling**
> `kerna_tf_pos_key_hash/u32/uniform/categorical` (pure `(seed, position, salt)` splitmix64, rejected drafts never shift later draws). Exact bytes
> `kerna_tape_fold_mem(k, H, dh)`: per-row **7.76×–31.75×**, total footprint (committed + 1 working state + tape vs committed + N candidate states)
> **2.27×–7.10×** (dh=64 k=16: 1,179,648 → **166,160 B**). Snapshot-per-candidate baseline `kerna_tf_snapshot_verify/commit` (committed + N full-state copies) in the
> same binary. Parity: `tests/test_v126_tape_fold.c` **438/438** checks (f64 ref out 1.594e-7 / fold 1.083e-7; rollback / fold==work / row-invariance / dot / RNG /
> snapshot-vs-tape / cross-block all **0**; 3 env modes + NO_PTHREAD), `tests/test_v126_parity.py` **35 arms × 3 accepted lengths** (out 1.887e-7, fold 1.254e-7,
> exact RNG/reduction bits). Paired same-binary bench (`benchmarks/v1260_release_results.json`, 5 alternating rounds × 7 trials, 1T, 27 arms: dh 16/32/64 × k 4/8/16 ×
> a 0/k÷2/k, loadavg 1m 1.67–1.79): **honest verdict — memory win, CPU speed at best a tie** (verify −1.3 %; cycle ratio median a=0 **1.014×**, a=k/2 **1.137×**,
> a=k **0.976×** with the copy shortcut; pure fold path at a=k 1.267× slower; 11/27 arms faster). Tests **39/39**, compile-fail **61/61**; run_tests sections
> **[39/39]** + 39b.
>
> v1.29.0 adds Phase 39 (compiler only, no runtime kernel changes): **dogfood P0 silent slab-clobber fix + P1 `@grad` unlock** — R25 dogfooding found that a `mut` tensor assignment inside a loop/`arena { }` block
> rebound the binding to the iteration's transient slab (freed by `kerna_arena_restore`, later allocations overwrite it silently; probe24 `s_after` `-4.786857` vs `s_mid` `-24.839468`). v1.29.0
> emits `kerna_tensor_copy` into the binding's own slab when the assignment sits in a deeper restoring scope than the declaration (no extra allocation; memplan unchanged), and gives a `let mut X = ...`
> binding with a non-fresh-builtin initializer (`Ident`/helper call/field/index) a dedicated slab + copy counted by memplan (`init_is_fresh_tensor`). `@grad` now accepts non-differentiable scalar parameters
> (`f32/f64/i32/i64/bool`), compile-time scalar `let` expression folding, **static-range `for` loop unrolling** (constant bounds, nested, loop var in scalar expressions incl. `i2f(k)`, cap 4096) and
> **`let mut` tensor reassignment SSA-versioned per assignment**; `sema.validate_grad_body` delegates to the planner so `kernac check` == `build`; `--verify-grad` handles scalar params. Evidence:
> `tests/test_v129_mut_loop.krn` (probe24 `s_after=-24.839468` == `s_mid` == 2·s0; probe15 NS5 direct arm `4.35213515` == arena+`tensor_copy` arm, maxdiff 0; nested/arena/runtime-loop/helper-init; `arena_peak()`
> 62,464 B == memplan), `tests/test_v129_grad_loop.krn` (5 `@grad` fns: `for 0..4` Boundary-Sum EMA gate loop with `beta`/`invT` + straight-line flat twin bit-identical (all 8 gradient diffs 0), `for 0..24`
> WSMG-style unroll with `i2f(j)` scalar lets, nested 2×3, scalar-param only; `verify-grad` max abs err **2.312e-6**; `arena_peak()` 148,928 B == memplan), `examples/bseg_grad_loop.krn` (5.151e-7), 2 check-time
> negative fixtures; bonus wide-head 2-pass step partial unroll ×2 **honestly rejected** (dh64 0.93–0.94×). run_tests **[42/42]**, compile-fail 61/61.
>
> v1.30.0 adds Phase 40 (dogfood **P2** + bonus P3 ①): **differentiable rank-2 views `tensor_row(x, i)` `[M,N]→[1,N]`, `tensor_col(x, j)` `[M,N]→[M,1]`, `reshape(x)` `[M,N]→[M',N']` (`M·N == M'·N'`, static target shape from the type annotation) + scalar libm wrappers `sqrt/exp/log/pow/cos/tanh` (f32/f64)**.
> The row/col index is any i32 scalar expression (literal, unrolled loop variable, scalar `let`, scalar `i32` parameter); literal indices are bounds-checked at `kernac check`, dynamic indices by `kerna_fatal` in the kernel. All three are materialised fresh-slab tensors (`kerna_tensor_row/col`, `kerna_reshape`; `reshape` is a flat copy, never an alias) and live in `TENSOR_OPS` /
> `TENSOR_RESULT_BUILTINS`, so memplan counts them exactly. Reverse rules are **scatter-ADD** (`kerna_grad_tensor_row`: `dx[i,:] += dy`; `kerna_grad_tensor_col`: `dx[:,j] += dy`; `kerna_grad_reshape`: flat `+=`), so a tensor read through several views (and its ordinary uses) accumulates every path in one adjoint slab — the Boundary-Sum gate
> `add(tensor_row(w1, 0), transpose(tensor_col(w2, 7)))` built **inside `@grad`** now ties `d_w1` row 0 / `d_w2` last column automatically: `bseg_tied_loss` vs `bseg_untied_loss` + manual scatter **max diff 0**, tied−untied delta sum `0.000967468844` == `tensor_sum(d_gvec)` (w2 `0.000967468761`).
> `tests/test_v130_views.krn` 6 `@grad` fns `verify-grad` worst **6.611e-7** (tied 5.031e-7, untied 4.479e-7, views_rt 2.233e-7, flat 6.386e-7, rowcol 1.464e-7, temp 6.611e-7; gate ≤1e-5), view/reshape forward diffs 0, `arena_peak()` 77,888 B == memplan; `examples/bseg_auto_tieback.krn` 5.031e-7 / 25,536 B == memplan; 5 check-time negative fixtures; run_tests **[43/43]**, compile-fail 61/61.
>
> v1.35.0 adds Phase 45 (**`cfdn_scan` inline dh-specialised precompute + FP64 underflow error-bound guard + `@grad` reverse kernel**, `runtime/kerna.h` + `compiler/{autodiff,codegen}.py`): `KERNA_CFDN_V135_PRE(BITS,DH)` inline precompute specialisations for dh 16/32/48/64 (single-pass q/k load, vector norm accumulators + packed horizontal sums `kerna_cfdn_hsum2_512`/`hsum3_512`, immediate BK/QR/AA/WV stores, `β·(1/dh)`, `1/κ` via `kerna_rb_fdiv`; v1.34 toggle/pre removed because its legacy call forced 16 state zmm spills on dh16). `cfdn_scan` now shares the v1.33.0 `KERNA_GDN_FP64=auto|0|eager|1` guard + `kerna_gdn_fp64_stat`: chunk flag (prefix a-decay < 2^-126) → bound screen with CFDN coupling amplification `amp *= 1 + ‖BK‖₁(‖UPD‖₁ fr + cinv) + ‖UPD‖₁ fr cb + cinv cb`, M = max(1,max|S0|,max|m0|,max|v|), tracked min|o|/min|delta|, FP64 chunk recompute `kerna_cfdn_fp64_chunk`; `kerna_cfdn_dparams` clamps θ to ±88 to mirror the FP32 sigmoid clamp. `@grad`: `kerna_grad_cfdn_scan` double forward recompute (heap scratch, arena Δ 0) + double reverse sweep for all 8 inputs `dq,dk,dv,deb,dww,dwd,dtheta,du`; compiler `@grad` acceptance (inference-only restriction removed); verify-grad 6 fns (dh 8/16/32/64) max abs err ≤ 7.70e-5 (<1e-3), grad pool-vs-1T 0.0. Measured AVX-512 paired median vs `gdn2_scan`: ×1.029 dh64, ×1.099 dh32, ×1.142 dh48, ×1.236 dh16 T64, ×1.248 dh16 T256 (v1.34 ×1.043/×1.097/×1.147/×1.356/×1.360; interleaved dh16 ×1.347→×1.242), scalar ×1.05–1.14; float64 rel ≤ 3.46e-7, collapse ≤ 1.37e-7, NumPy 11/11 worst 1.54e-7; guard fast ordinary 0/180 triggers 0 bytes, rel 2.79e-7, adversarial long-tail fp32 5.9e-2–1.5e-1 → gated 4.2e-4–1.5e-3 (38–74/128–256 selective triggers, eager 100 %), arena Δ 0. Tests `test_v135_cfdn.c`, `test_v135_guard.c`, `grad_ops_v135.krn`, `test_v135_bad_grad_u.krn`; run_tests **[48/48]**, compile-fail 61/61.
>
> v1.36.0 adds Phase 46 (**R40 G-search 5-trit row-scale quantizer + `cfdn_scan` `@grad` AVX-512 double backward**, `runtime/kerna_lut_mm.h` + `runtime/kerna.h` + `tests/run_tests.py` section 49; no compiler change): `kerna_quant_5trit_gsearch` (row `w[0..K-1]` → trits `{-1,0,+1}` + per-row fp32 scale: `amax = max|w|` clamped ≥1e-12, 31 candidates `s = amax·2^(g/16)` g=−15..+15 with float32 `2^(g/16)` table, `trit = clamp(round_half_even(w/s),−1,1)` (±1 iff |w/s|>0.5), first strictly-lowest double row SSE wins (g=−15 tie-break; g=0 ≡ maxabs RTN ⇒ never worse); the chosen scale replaces the existing per-row fp32 scale → **0 extra storage bits**, payload unchanged 5 trits/byte), `kerna_quant_5trit_rtn`, `kerna_quant_5trit_gsearch_rows`, `kerna_lut_gsearch_pack_row` (row → `ceil(K/5)` signed bytes [-121,121], zero padding trits), `kerna_lut_gsearch_build` (M×K f32 → tiled `lut_mat_t` + `wscale[M]`). Measured: Gaussian row MSE reduction 61.7/63.7/63.9 % (K 72/144/512, 100 % rows improved), Student-t(3) 34.6 %, outlier-10x 15.1 %, 0 rows worse than RTN; e2e `lut_mm_e2e_lut_f32` rel L2 0.506 vs RTN 0.830; NumPy+torch parity 98,185 trits 0 mismatches. `kerna_grad_cfdn_scan` v1.36 backward: 8-lane AVX-512 double sigmoid (`kerna_cfdn_sig_pd8`: Cody-Waite reduction + degree-10 Taylor + `_mm512_scalef_pd`, max abs err 5.69e-14 vs libm) computed once in the forward pass and cached for the reverse (v1.35 called libm `exp` 6·dh times/token), double state log (S/o/r/delta/drem/m + b/a/w gates), explicit AVX-512 double hot loops for dh%8==0 (`kerna_cfdn_grad_fwd_mv2`, `_fwd_state`, `_rev_state`, `_rev_outer`), ping-pong state-adjoint carry buffers (no per-token memcpy), scalar double fallback otherwise; per-thread heap scratch `2·(T·(dh²+7dh+1)+3dh²+dh)` floats (arena Δ 0). Paired bench v1.35.1→v1.36.0 (1T, 15 alternating rounds, loadavg 1.64): ×3.148 dh16 T64, ×3.008 dh16 T256, ×3.341 dh32, ×3.224 dh48, ×2.957 dh64, ×2.052 dh12 scalar (worst) — all faster; pool(4T)==1T 0.0, verify-grad 6 fns max abs err 7.696e-5 ≤ 1e-4, directional derivative vs f64 ref rel 2.26e-7; run_tests **[49/49]**, compile-fail 61/61.

> v1.49.0 adds Phase 59 (**BLT Cue-Aware Byte Patcher helper + RowNorm LM-Head Optimizer helper**, `runtime/kerna_cue_patch.h` + `runtime/kerna_rownorm.h` (both included by `runtime/kerna.h`) + `tests/run_tests.py` section 62; **no compiler change, no new `.krn` builtin**): **BLT cue patching (`kerna_cue_line_starts` / `_plan_fixed` / `_plan_fixed_pool`)** — R66 Part 1b ADOPT: static const `.rodata` tables `kerna_cue_class[256]`, `kerna_cue_table[19][19]` (top context `=$` p=0.999837), `kerna_cue_entropy[19][19]` (default log2(17)=4.087463); modes CUE (`table + 1e-6·H`), ENTROPY (H fallback), MARKER (after `=`/`$` + digit); budget 10 % of 32 = 3 starts/line incl. position 0, cap enforced, offsets ascending, ties by smaller position; exact R66 400-line coverage: cue 754/1200 overall, 375/796 after `=`, 379/404 after `$`, control 0 vs entropy 0/1200 overall, control 218/1200; 4T==1T pool plan 0/3,600 offsets; arena Δ 0. **RowNorm LM head (`kerna_rownorm_prn_f32/_pool`, `kerna_rownorm_apply_f32/_apply_pool`)** — R66 Part 2a ADOPT: `PRN(G)=P·RN(P·G)`, `applied=(η/2)·PRN`, `W←W(1−lr·wd)−applied`, row diameter `D(S_RN)≤η` (measured D(PRN) 1.8425, D(S)/η 0.9213), AVX-512 16-lane / AVX2 8-lane paths bit-identical to scalar (0/13,561 elems, checksum 2171e3b9dd2ac48f, paths 512/0/2), 4T pool==1T 0/11,329 elems, arena Δ 0, fp64 reference rel L2 ≤ 7.57e-8 (8 fixtures / 11,183 elems), metrics `row_diameter` / `hilbert_rms` / `row_mean_max`, analytic FLOPs 32×48 = 12,416, 64×64 = 32,960; honest paired bench 0.39–0.43 µs vs naive scalar 2.69–2.90 µs = 6.7–7.0× across runs (15/15 wins, 0 parity diffs, 1T, 32×48). R66 sanitized report (+ R66 overlap matrix) archived in `research/reports/` (R29–R66 complete); public-hygiene PASS; run_tests **[62/62]**, compile-fail 61/61.\n>\n> v1.48.0 adds Phase 58 (**Muon NS5 Newton-Schulz helper + 2DSD Shared-KV Looped-Pass Slot helper**, `runtime/kerna_muon.h` + `runtime/kerna_2dsd_kv.h` (both included by `runtime/kerna.h`) + `tests/run_tests.py` section 61; **no compiler change, no new `.krn` builtin**): **Muon NS5 (`kerna_muon_ns5_f32` / `_pool`)** — exact R65 quintic Newton-Schulz (`X ← X/(‖X‖_F+1e-7)`; 5 × {`A=XX^T`, `B=bA+cA²`, `X=aX+BX`}, a=3.4445 b=−4.7750 c=2.0315, p=min(m,n) rows), caller scratch `3pq+2p²` floats (64×64 20,480), AVX-512 (16-lane) / AVX2 (8-lane) column-lane paths **bit-identical** to the scalar reference (0 diffs over 30,736 elems incl. 48×32, 100×36 tails), 4T pool == 1T 0/29,776, arena Δ 0, `.rodata` const coefficient table, `.init_array` 0; fp64 reference rel L2 ≤ 3.26e-6, fp64 orthogonality residual rms ≤ 0.136 / max ≤ 0.470 (== fp64 reference residual 2.8e-6 rel); R65 wd_scale helpers `shrink_ratio = wd‖W‖_F/‖U‖_F`, `wd_for_shrink`, `wd_refine` (match rel 1.9e-8) and analytic FLOPs 64×64 5 steps = 7,864,320 (12 matrices / 2048 tokens = 46,080); honest paired bench 105.3 µs vs naive scalar 1,308.9 µs = 12.4× (15/15 wins, 0 parity diffs; 15 pairs, 1T, 64×64, -O2). **2DSD shared-KV (`kerna_2dsd_init/prefill/stage_drafts/plan_greedy/commit_plan/get_stats`)** — ONE fp16 K/V cache (cap × d × 4 B) read by all K looped passes, R64 Part 3 bytes reproduced (L=32/128/512/2048 +16 gen, d=32: 6,144/18,432/67,584/264,192 B vs separate K=4 24,576/73,728/270,336/1,056,768 B, ratio 0.75; staged draft tail gamma slots in the same buffer = +512 B, live 74.95 % saving), deterministic commit/rollback indices (plan_greedy → accepted, mismatch_at, correction, commit_from/to, rollback_from/to, correction_pos, needs_deep_step, next_argmax; 4 exact plan cases + guards), 100 % greedy parity across L=32..2048 (12 runs / 192 tokens 0 mismatches, accept 0.5461: 166/304, 39 corrections, 99 rolled-back slots, replay identical), arena Δ 0. Reports R64/R65 (+ R64/R65 overlap matrices) archived sanitized in `research/reports/` (R29–R65 complete); public-hygiene PASS; run_tests **[61/61]**, compile-fail 61/61.\n>\n> v1.47.0 adds Phase 57 (**Unified LUT Signed-Digit K/V helper + LRU Temporal Expert Cache helper**, `runtime/kerna_sdkv.h` + `runtime/kerna_expert_cache.h` (both included by `runtime/kerna.h`) + `tests/run_tests.py` section 60; **no compiler change, no new `.krn` builtin**): **SD-KV (`kerna_sdkv_*`)** — 2-plane / 3-plane signed-digit K/V packing (4-trit block codes, fp16 per-group×plane scales, greedy Lloyd-refined ternary decomposition), query-derived 81-entry block LUT dot (`kerna_sdkv_lut_build` / `scores` / `scores_pool`) and sign-add value accumulation (`value_accum` / `value_accum_pool`), `attention` chain, `mem_account` / `arith_account`; **no dense FP16/FP32 K/V buffer**; R59 Part 2 accounting reproduced (P=2 peak 25,664 B = 0.392× fp16, P=3 35,904 B = 0.548× fp16, inversion 0, stored 5.0/7.5 b/v, LUT 5,184 B; arithmetic P=2 45,952 = 0.701×, P=3 67,968 = 1.037×, mul 0.0625×/0.0938×, lookups 8,192/12,288 separate); bit-exact vs naive decoded-digit reference over 20 shapes (21,251 score + 12,136 value cells 0 diffs), 4T pool == 1T 0/24,572, arena Δ 0, `.rodata` const tables, `.init_array` 0; honest paired bench scalar LUT 503/764 µs vs dense predecoded 21.1/21.1 µs (nq=24, N=256, d=64, -O2; LUT 0.042×/0.028×). **Expert cache (`kerna_ec_*`)** — fixed-arena zero-malloc per-layer LRU (doubly linked list + open-addressing hash, backward-shift deletion, O(1)), deterministic accesses/hits/misses/evictions, per-slot hits/last_tok, R62 `simulate_cache` tie-break (equal last_used → lowest id), cap-0 bypass; equals an independent R62 reference over 18 cases / 147,456 accesses (0 diffs), synthetic shifting-regime cap sweep hit 0.035/0.231/0.441/0.663/0.849 (cap 1/2/4/8/16), cap-8 8,548 B/token (−66.4 %), replay identical. Reports R59/R62/R63 (+ R63 overlap matrix) archived sanitized in `research/reports/` (R29–R63 complete); public-hygiene PASS; run_tests **[60/60]**, compile-fail 61/61.\n>\n> v1.46.0 adds Phase 56 (**DeltaProduct AVX2 fused fast paths + RegLUT `KERNA_SIMD=avx2` consistency + Kerna-Core v2.1 selective-precision metadata helper**, `runtime/kerna_deltaprod.h` + `runtime/kerna_reglut.h` + `runtime/kerna_dispatch.h` (split include: target/regime layer before `kerna_reglut.h`, executor emitted by the second include after it) + `runtime/kerna_corev21.h` (new, included by `runtime/kerna.h`) + `tests/run_tests.py` section 59; **no compiler change, no new `.krn` builtin**): **AVX2 fused fast paths** for DeltaProduct d=16/32/64 (`nh=1..4`) — the v1.45.0 fused/interleaved scheme with 8-float ymm lanes: d=16 NB=2 and d=32 NB=4 interleave every row block per column loop; d=64 (8 blocks) dots all 8 blocks at once and runs axpy / fused last pass in two 4-block groups; decay folded into factor 0, last factor axpy+write+readout fused; active when `kerna_dp_simd_path()==2` (AVX2-only build or `KERNA_SIMD=avx2`), diagnosed by `kerna_dp_fast_kind_avx2(d)` = 16/32/64 (the v1.45.0 `kerna_dp_fast_kind(d)` stays AVX-512-only). **Bit-identical to v1.44.0**: 99 shapes / 399,040 elements 0 diffs vs the embedded v1.44.0 scalar reference AND vs the unchanged v1.44.0 AVX2 generic kernel `kerna_dp_step_avx2`; checksum `eb61e33058a60365` == default (AVX-512) == scalar == forced/AVX2-only (v1.45 suite pin `2b9a0d3dc354a225` unchanged); independent float64 reference 12 fixtures rel L2 1.280e-7 / 1.904e-7 ≤ 1e-6; 4T head-split pool == 1T 0 / 71,808 bits; arena Δ 0; canary/guards OK. **Paired 15-interleaved AVX2 benchmark** (1T, H=4, nh=2; v1.44.0 AVX2 generic scan vs v1.46.0 fused AVX2 scan): d=16 T=256 **0.1040 → 0.0524 µs/step ×1.99** (15/15), d=32 T=64 **0.2842 → 0.1562 ×1.82** (14/15), d=64 T=64 **1.1518 → 0.6041 ×1.91** (14/15). **RegLUT honours the effective arch**: `kerna_reglut_simd_path()` consults `kerna_dispatch_arch()` (512 if effective ≥ AVX512_VBMI and compiled, 2 if ≥ AVX2, else 0), so a native VBMI build under `KERNA_SIMD=avx2` runs the AVX2 RegLUT worker (v1.45.0 limitation fixed) and a `-march=native` binary never executes VBMI on a host without it; forced-avx2 `kerna_lut_mm_dispatch_auto` 4 shapes / 6,208 elements 0 diffs (summary vbmi=0, path reglut_row_split), i2 `matmul2` AVX2==scalar 0 diffs, scalar env path 0, default path 512 on VBMI / 2 on AVX2-only; `.init_array` 0, constructor 0, probe asm SIMD 0, ARM cross-compile OK. **Kerna-Core v2.1 selective-precision metadata helper** (`kerna_corev21_*`, names/masks only — zero weight data, 16-byte plan struct): leaf-name `wq/wk/wu` → FP32-protected (SEQ mask 0x7), ROLM mask 0x0 (block.wq/wk/wv protection REJECT), `plan_check` accepts only the two R61-verified plans, `check_quant_list` rejects a 5-trit list containing a protected tensor, `audit_targets` classifies the R61 list as 3 fp32 / 8 trit5. Verified (`tests/test_v146_avx2.c`, **284 checks**, 3 builds: native AVX-512, `KERNA_SIMD=scalar`, AVX2-only `-march=haswell`); R58/R60/R61 reports archived sanitized in `research/reports/` (R29–R61 complete); public-hygiene PASS; run_tests **[59/59]**, compile-fail 61/61.
>
> v1.45.0 adds Phase 55 (**Universal regime dispatch layer + DeltaProduct d=16/32/64 fused fast paths**, `runtime/kerna_dispatch.h` (included by `runtime/kerna.h` after `kerna_reglut.h`, before `kerna_deltaprod.h`) + `runtime/kerna_deltaprod.h` + `tests/run_tests.py` section 58; **no compiler change, no new `.krn` builtin**): a pure C11 dispatch layer that resolves **two axes at runtime** with no `.init_array`, no constructor attribute and no pre-main SIMD. **Target axis** (`kerna_arch_t`: `KERNA_ARCH_SCALAR` < `KERNA_ARCH_NEON` < `KERNA_ARCH_AVX2` < `KERNA_ARCH_AVX512F` < `KERNA_ARCH_AVX512_VBMI`): x86_64/i386 probe = CPUID leaf 1 (OSXSAVE/AVX/FMA) + XGETBV(XCR0 bits 1,2 then 5,6,7) + leaf 7 (AVX2, AVX512F/BW/VL/DQ, AVX512_VBMI) — integer/CPUID only; aarch64/`__ARM_NEON` probe = Linux `getauxval(AT_HWCAP)` ASIMD bit (compile-time NEON fallback; header cross-compiles with `zig cc -target aarch64-linux-gnu`). Effective arch = **min(hardware, compiled tier, env cap)**; `KERNA_SIMD=scalar|avx2|avx512` caps the tier manually (unknown value ignored); lazy 1x caches are `_Atomic int` acquire/release (4 concurrent first-fill threads agree), `kerna_dispatch_reset()` re-probes for in-process overrides. `kerna_dp_simd_path()` respects the effective arch, so a `-march=native` binary does not execute AVX-512 on an AVX2-only CPU (SIGILL 0). **Regime axis** — `kerna_select_lut_regime(M, K, N, workers, spin_mode)` and `kerna_dispatch_summary(...)` (full rationale struct: hw/effective arch, env, simd level, vbmi, regime, n_class, path, spin hint, workers_eff, ws_bytes, work, reason): working-set estimate `ws = ceil(M·K/5) + 4M + N·K + 4·N·M` bytes (pins: (64,64,1)=1 396, (512,512,1)=57 037, (1024,1024,1)=218 932) → **L1** ≤ 32 KiB, **L2** ≤ 1 MiB, **DRAM** above; N class single (N=1) / small batch (1<N<workers) / large batch (N≥workers). Path decision: invalid / workers≤1 / scalar or NEON arch / work < 2 000 000 (`KERNA_DISPATCH_MIN_WORK`, same default as `kerna_par_min_work()`) → `single_thread_fast`; else `N < workers` → `reglut_row_split` (RegLUT output-row-split pool, workers_eff=min(M,workers)); `N ≥ workers` + AVX-512 VBMI → `lut_mm_token_split` (workers_eff=min(N,workers)); `N ≥ workers` without VBMI → `reglut_row_split` (AVX2 world). **Adaptive `pool_spin` hint** (v1.44.0 finding: `KERNA_POOL_SPIN=200000` cost ~10 ms per pooled call on the oversubscribed 4-vCPU VM): `KERNA_SPIN_AUTO` (default) returns hint **0** (futex wake) for every regime; `KERNA_SPIN_LOW_LATENCY` returns 4000 for pooled paths / 0 for single-thread; `KERNA_SPIN_ZERO` returns 0; unknown values normalise to AUTO. The hint is advisory (never mutates a caller's pool). `kerna_lut_mm_dispatch_auto(ctx, W, X, N, Y, rws, diag)` executes the selected world using the existing RegLUT / `lut_mm_vbmi_ws` kernels (exact integer output bit-identical across worlds: 5 shapes / 20 544 elements 0 diffs, parts mask single|row|token = 7 on the VBMI run, forced AVX2 and scalar arms 0 diffs). **DeltaProduct d=16/32/64 fast paths** (`kerna_dp_fast_kind(d)` = 16/32/64 on AVX-512, else 0): d=16 holds the whole 16×16 state in 16 zmm registers (1 load + 1 store pass per token); d=32 (NB=2) / d=64 (NB=4) interleave all row blocks in every column loop to hide the FMA dependency chain, fold the key-axis decay into factor 0's dot+axpy (rounded `mul` identical to the v1.44.0 colscale pass) and fuse the last factor's axpy + write + readout into one pass (each intermediate fma rounded exactly as before). **Bit-identical to v1.44.0**: embedded v1.44.0 scalar reference kernels vs current scan/step API over 99 shapes d∈{16,32,64} × T∈{1,3,5,7,9,13,19,37} × nh 1..4 × alpha on/off × H∈{1,3} → **0 / 399 040** differing bits; SIMD==scalar==forced-AVX2 checksum `2b9a0d3dc354a225` (equal across default/scalar/AVX2-only builds); independent float64 reference 12 fixtures state rel L2 **1.199e-7** / output **1.724e-7** (≤ 1e-6); 4T head-split pool == 1T **0 / 96 888** bits; arena Δ **0**; canary/guards OK. **Paired 15-interleaved benchmark** (1T, H=4, nh=2, same process, embedded v1.44.0 AVX-512 kernel vs v1.45.0 scan): d=16 T=256 **0.0971 → 0.0408 µs/step ×2.38** (15/15), d=32 T=64 **0.2241 → 0.1179 ×1.90** (15/15), d=64 T=64 **0.8191 → 0.3571 ×2.29** (15/15) on a shared 4-vCPU host (loadavg ~5). **Honest limits**: fast paths are AVX-512 only (AVX2/scalar keep the v1.44.0 kernels), bit-exactness forbids reassociating each dot accumulation so d=16 is bounded by its sequential FMA chain, and paired timings remain host-load sensitive. Verified (`tests/test_v145_dispatch.c`, **292 checks**, 3 builds: native AVX-512, `KERNA_SIMD=scalar`, AVX2-only `-march=haswell`): arch avx512vbmi (hw 4; env scalar/avx2/avx512 cap → 0/2/4), 420-arm regime grid (L1/L2/DRAM × single/row/token = 256/59/105), all AUTO spin hints 0, static hygiene (no `.init_array`, no constructor, no SIMD in the runtime probe assembly). R57 report archived sanitized (R29–R57 complete); run_tests **[58/58]**, compile-fail 61/61.
>
> v1.44.0 adds Phase 54 (**DeltaProduct rank-n_h Householder recurrent state operator**, `runtime/kerna_deltaprod.h` (included by `runtime/kerna.h`) + **two-world 4T lut_mm dispatch** `kerna_lut_mm_dispatch_pool` in `runtime/kerna_reglut.h` + `tests/run_tests.py` section 57; **no compiler change, no new `.krn` builtin**): pure C11 clean-room DeltaProduct operator `H_i = I − β_i k_i k_iᵀ` (`n_h ∈ {1..4}`), `A_t = H_1…H_{n_h}`, `S_t = (S_{t−1} diag(α_t)) A_t + β_w v_t k_{t,1}ᵀ`, `y_t = S_t q_t`, column-major state `S[c*d + r]` (`kerna_dp_*`). Each Householder factor is applied directly as rank-1 row operations (`dot[r] = Σ_c S[c][r] k[c]`, `S[c][r] += (−β k[c]) dot[r]`) → **O((n_h + 3) d²)** per step, `A_t` is never formed and no dense d×d multiply is done. Column-major lane-wise kernels (no horizontal reductions): AVX-512 16 rows/block (masked tail) · AVX2 8 rows/block + scalar tail · portable scalar (`KERNA_SIMD=scalar`) — **bit-identical** (same per-element FMA sequence over c = 0..d−1; checksum `55c6e4c2d0f62d16` on native / scalar / AVX2-only builds). Verified (`tests/test_v144_deltaprod.c`, **329 checks**, 3 builds): independent **float64 dense** reference (explicit H_i, dense O(d³) A and update) over **30 fixtures** d ∈ {1,2,3,5,7,8,15,16,17,31,32,33,47,48,63,64,65} × T ∈ {1,3,5,7,13,17,37} × nh 1..4 → final state rel L2 **1.71e-7**, outputs rel L2 **2.04e-6**; **n_h = 1 == GDN/rank-1 delta rule** (independent f64 GDN-layout reference `T ← (I−βkkᵀ) diag(α) T + β_w k vᵀ`, 14 fixtures) rel **1.74e-7**; **A4 3-cycle** (two β=2 transposition reflections, n_h=2) reproduces P to **1.19e-7**, P³=I after 3 steps **2.38e-7**, rank(P−I)=2, while a single Householder stays at Frobenius distance **≥ 1.9365** (analytic √(β²−3β+6) min √15/2); SIMD == scalar == AVX2 checksum `55c6e4c2d0f62d16` (0/15,840 differing bits in-process); 4T head-split pool == 1T **0/39,362** bits; arena Δ **0**; canary/alias/NULL/d>256/double-free guards. Paired benchmark (15 interleaved pairs, 1T & 4T, H=4, nh=2, `KERNA_POOL_SPIN=0`, shared 4-vCPU host loadavg ~5–7): d=16 (T=256) / 32 (64) / 64 (64) — 1T **0.1048 / 0.2793 / 1.0556 µs/step** vs `gdn2_scan` 0.0247 / 0.0871 / 0.2051 → honest overhead **×4.25 / ×3.21 / ×5.15**; 4T **0.1535 / 0.3540 / 0.7286 µs/step** (×5.47 / ×3.04 / ×3.64). **Two-world 4T dispatch** `kerna_lut_mm_dispatch_pool(ctx, W, X, N, Y, rws)`: `N < workers → RegLUT output-row split` (`kerna_reglut_matmul5_pool`), `N ≥ workers → existing lut_mm token-split pool` (`lut_mm_vbmi_ws` per worker token range, own `lut_mm_ws_t`); 1T / non-VBMI / scalar → exact RegLUT path; both worlds output the exact integer Y (0 diffs). Verified (`tests/test_v144_lutdispatch.c`, **124 checks**, 3 builds): parity 12 shapes / 9,787 elements 0 diffs, branch counts row 5/token 7, transitions N=1/2/3 vs 4/5/8/17 4T == 1T 0/10,280, checksum `7cb0c2fb2ef12367` == scalar == AVX2, arena Δ 0, canary. 15-pair 4T benchmark (20 paired sets: 1024² & 4096² × N 1/4/16/32/64 × token/RegLUT baselines, spin 0, all outputs 0 diffs): at 1024² N=4..64 dispatch runs the token-split world (vs token baseline ≈1.00) and beats the RegLUT pool **×1.038–×1.074**, consistent with v1.43.0; at N=1 dispatch runs the RegLUT row-split path (vs RegLUT pool 0.98–1.00; vs token 1024² ×0.69–×0.83, 4096² ×0.99–×0.99 across runs). **Honest limits**: on this loaded host the N=1 row-split path did **not** reproduce v1.43.0's ×1.87 (worker wake/scheduling latency exceeds the small compute saving; v1.43.0 measured ×1.87 on a quieter host), and 4096² ms-scale pairs were unstable run to run (RegLUT ratios 0.83–1.20, identical-code token path 0.37–1.02 → host preemption noise; no verdict claimed). `KERNA_POOL_SPIN=200000` costs ~10 ms per pooled call on this VM (slow `pause`), so spin 0 is used. R55 + R56 reports archived sanitized (R29–R56 complete); run_tests **[57/57]**, compile-fail 61/61.
>
> v1.43.0 adds Phase 53 (**RegLUT register-blocked, tile-shared 5-trit / 2-bit ternary LUT batch/prefill kernel**, `runtime/kerna_reglut.h` (included by `runtime/kerna.h`) + `tests/run_tests.py` section 56; **no compiler change, no new `.krn` builtin**): a pure C11, clean-room re-derivation of RegLUT (`arXiv:2612.08817v1`, no external code copied) for Kerna's packed ternary weight containers (`lut_mat_t` 5-trit 1.600 b/w, `i2_mat_t` 2-bit), int8 activations, exact int32 accumulation. `kerna_reglut_matmul5` / `kerna_reglut_matmul2` (M output rows × N-token tile) and `_pool` variants. Per token tile (NT ∈ 1/2/4) a G=32-block LUT group (Q/R int8 halves, 256 B per token·block) is built **once** into an L1-sized per-worker buffer and shared across all output-row tiles; each 64-row weight chunk is loaded once per block per tile and reused across the NT tokens (abs/sign-mask once, 4 `vpermt2b` table lookups per token); partial sums stay in **vector registers** (int8 Q/R over 6 blocks → int16 `tlo`/`thi` over 32 blocks → int32 flush into Y; no L1 spill, single Y pass). Register-blocked tiles `4×1` / `2×2` (auto) / `1×4`; AVX-512 VBMI / AVX2 (int32 tables + `vpgatherdd`) / portable scalar (`KERNA_SIMD=scalar`) **bit-identical** (parity grid 75 odd shapes, **0 / 75,753** diffs) vs int64 `lut_mm_ref`, `lut_mm_vbmi_ws`, `lut_mm_lut_scalar` and naive trit loop; SIMD == scalar == AVX2-only checksum `95e94c1418ecc2ac`; 4T pool == 1T **0 / 32,162** diffs; `ctx.arena.off/peak` Δ **0** (heap/caller buffers, `ws == NULL` temporary workspace, double-free safe); compile-time `static const` `.rodata` tables `g_reglut_i2_code[256]` / `g_reglut_i2_code32[256]` / `g_reglut_i2_digits[4][128]` (0 `.init_array`, 0 constructor). Paired benchmark (15 interleaved pairs, AMD EPYC 9R45, zig cc 0.17.1, shared 4-vCPU host): vs `kerna_lut_mm` (`lut_mm_vbmi_ws`) **1T ×0.93–×0.99** (parity — the existing kernel already register-blocks narrow partial sums), vs naive trit loop **×4.6–×4.9**, 4T pool **N=1 ×1.87 (15/15)** (row-split; existing token-split pool cannot use workers) and **N≥4 ×0.89–×0.96**. R53 + R54 reports archived sanitized (R29–R54 complete); run_tests **[56/56]**, compile-fail 61/61.
>
> v1.42.0 adds Phase 52 (**BTc-SSM multiscale shift-add recurrence runtime helper + compile-time constant-LUT hygiene**, `runtime/kerna_btc_ssm.h` (included by `runtime/kerna.h`) + `runtime/kerna_lut_mm.h` + `tests/run_tests.py` section 55; **no compiler change, no new `.krn` builtin**): a pure C11, clean-room re-derivation of the BTc 1.0 / BTc-SSM idea (no external code copied). One `int32` Q12 fixed-point state per channel (`KERNA_BTC_ONE = 4096`; `D = 4096` → exactly 16,384 B = 16 KiB); per-channel multiscale decay shift `shift(d) = 2 + floor(5·d / D)` (5 contiguous groups, no stored table) with **one-op round-to-nearest decay** `v -= (v + (1 << (k-1))) >> k` (the `+half` add removes the arithmetic shift's floor-toward-−∞ bias: 16,384-step Q12 audit at D=4096 error vs FP64 dyadic-EMA reference RNE **−0.000122** vs naive truncation **+0.002905** = **23.91× lower**, cosine **0.999999997** vs 0.999999395); a **1-bit polarity input** (`+1/-1` → ±4096 as a bitmask, no data-dependent branch) plus packed-bit input; **0 multiply / 0 floating point in the inner step** (verified on the `-S` assembly of `kerna_btc_kernel_*`: 7 kernels, 0 forbidden mnemonics). AVX-512 (16 lanes, immediate `vpsrad`, masked tail) / AVX2 (8 lanes + scalar tail) / portable scalar fallback (`KERNA_SIMD=scalar`) are **bit-identical** (0 diffs over 25 odd-offset classes + equal 512-step trajectory hash across the default and scalar binaries); public API == independent int64 reference **0 / 435,358** mismatches; `kerna_btc_ssm_step_pool` 4T == 1T **0 diffs** (64 steps × D=4096); `ctx.arena.off/peak` Δ **0** (heap/caller buffers only); measured throughput **0.174 µs/step** explicit AVX-512 / 0.156 µs/step portable scalar (clang auto-vectorised; AMD EPYC 9R45, zig cc 0.17.1, 1 thread, median 3×20,000 steps). **Constant-LUT hygiene** (`runtime/kerna_lut_mm.h`, Strata #12918 `SIGILL` lesson): the runtime-built LUT globals `g_digits` / `g_u32` / `g_w32` / `g_idxu` / `g_idxw` / `g_i2_lut` are now compile-time `static const` `.rodata` tables bit-identical to the old builder; `lut_mm_init()` / `i2_lut_init()` are no-op shims, and no writable table, `.init_array`, `__attribute__((constructor))` or pre-main SIMD exists in `runtime/*.h`. Guards: NULL / uninitialised / freed store, `D <= 0`, shift outside `[2..6]` → −1 (state unchanged), double free safe. R52 report archived (`research/reports/R52_Beyond_CED_CSA2_RL_2027-01-02.md`); run_tests **[55/55]**, compile-fail 61/61.
>
> v1.41.0 adds Phase 51 (**Sapience-style versioned K-Cartridge + conditional query routing** (R51 Part 2, 3/3 ADOPT), `runtime/kerna_sapience.h` (included by `runtime/kerna.h`) + `tests/run_tests.py` section 54; **no compiler change, no new `.krn` builtin**): a pure C11, heap-only (`arena Δ 0`) versioned exact-match fact store `kerna_vcart` — append-order rows `kerna_vcart_row {key, value, version, generation, id, prev_id, superseded_by, is_current, alive}` plus an open-addressing hash table (splitmix64 finalizer, load ≤ 0.7, power-of-two growth) that holds exactly the current row per key. Per-row `is_current` / `superseded_by` flags, per-key 1-based `version`, and a store `generation` epoch (`kerna_vcart_new_generation`, stamped on each row at write). `kerna_vcart_upsert(st, key, value) -> row_id` is the **zero-step update**: it appends a new version, marks the previous row `is_current=0, superseded_by=new_id`, increments `version`/`n_superseded`, and moves the hash bucket to the new row — no gradient step, no weight change (R51 timeline: 84 rows = 72 current + 12 superseded). **Per-query conditional routing** `kerna_vcart_route_lookup(st, qtype, key, out)`: `KERNA_VCART_Q_FACT` searches only `is_current` rows (stale leak 0, `stale_blocked` flags a filtered superseded version), `KERNA_VCART_Q_NONFACT` (arithmetic/skill) returns the parametric-reader path (`abstain=1`), and a fact miss abstains to the reader; `kerna_vcart_route_lookup_ex(..., filter, out)` and `kerna_vcart_lookup_filter` expose the deliberate ablation control `KERNA_VCART_FILTER_ALL` (is_current ignored, oldest version answers). **Optional `is_current` replay filter**: `kerna_vcart_replay_iter_init(st, it, filter)` / `kerna_vcart_replay_iter_next(it, &row)` (superseded rows are never returned under `FILTER_CURRENT`), `kerna_vcart_replay_count`, `kerna_vcart_replay_collect`. `kerna_vcart_get` (1/0/−1), `kerna_vcart_find_current`, `kerna_vcart_version_count`, `kerna_vcart_make_key(x, y)`. Result `kerna_vcart_result {routed, abstain, stale, stale_blocked, value, row_id, version, generation, key_version_count}`. Guards: NULL / uninitialised / freed store, bad qtype / filter, negative `value_mod` → −1; `kerna_vcart_free` zeroes the struct (magic 0). Verified (`tests/test_v141_sapience.c`, 361 checks, 3 seeds of the R51 world): superseded leak **0/72** with `is_current` vs **72/72 (100%)** filter-OFF control; latest **1.000** (216/216), updated-key current **1.000**, non-superseded D1 preserved **1.000**; zero-step upsert (49 upserts incl. v3 chain, 0 gradient steps); replay iterator current-only **216 rows / 0 superseded** vs unfiltered **252 / 36**; conditional routing **1.000 (324/324)** vs always-on full memory **0.630** (stale 0.528, arithmetic 0.065) / always-on current **0.688** (stale 0, arithmetic 0.065) / conditional full-versions **0.889** (stale 1.000) / reader-only facts < 0.25 — gains **+37.0 pp** / **+31.2 pp**; **4T == 1T bit-exact** on 1,760 concurrent route lookups (4-thread Kerna pool, shared store); `ctx.arena.off/peak` Δ **0**; hash-growth stress **6,004 rows / 5,004 current / 1,000 superseded** (incl. key 0 and `UINT64_MAX`) leak 0/1,000 vs control 1,000/1,000; 500 misses abstain. R51 report archived (`research/reports/`, R29–R51 complete); run_tests **[54/54]**, compile-fail 61/61.

> v1.40.0 adds Phase 50 (**EchoQuant (arXiv:2612.48228) low-bit anchor-reuse runtime helper**, `runtime/kerna_lut_mm.h` + `runtime/kerna.h` + `tests/run_tests.py` section 53; **no compiler change, no new `.krn` builtin**): for a weight `W [K, N]` reused over a loop, the anchor step computes the exact `Y^(a) = W X^(a)` once and caches `(X^(a), Y^(a))`; every later step evaluates `Y^(t) = Y^(a) + W_hi (X^(t) − X^(a))` using only a compact per-column high-bit approximation `W_hi` (INT8 symmetric `N·K+4N` B, INT4 nibble-packed `N·ceil(K/2)+4N` B, TRIT5 per-column R40 5-trit G-search `N·ceil(K/5)+4N` B, or exact F32 validation mode `4KN` B). `kerna_echo_anchor_init / _set / _reuse_step / _reuse_step_pool / _whi_matmul / _breakeven / _free`; every output element is an independent double accumulation over k (bit-exact under any output-column pool split). Verified (`tests/test_v140_echoquant.c`, 246 checks): `X^(t)==X^(a)` → `Y^(t)==Y^(a)` 0 bit-diff / maxabs 0.0 all modes; `W_hi==W` rel L2 2.56e-7 max (512² 5.33e-8 < 1e-6); int8-valued W + INT8 `W_hi` recon maxabs 0.0; int8 W with INT4/TRIT5 `W_hi` at 5% drift echo 3.62e-3 / 1.62e-2 vs naive `W_hi X^(t)` 7.28e-2 / 3.35e-1; honest byte accounting incl. `X^(a)+Y^(a)` reads/writes + break-even n=1 {2,2,2} / n=32 {3,2,2}; 4T==1T bit-exact (n=8 and n=1 column split); arena Δ 0. `.krn` dogfood `tests/test_v140_echoquant.krn` (no new builtin): E1 W_hi==W rel2 7.14e-14, E2 echo rel2 2.59e-4 vs naive 1.07e-1 (LUT-vs-int8 MSD 0.1064, lamp0/scalar 0), 4T==1T bit-exact, memplan LUT 54,784 B / 1 tensor, arena_peak 1,146,880 == plan. R45–R49 reports archived (`research/reports/`, R29–R49 complete); run_tests **[53/53]**, compile-fail 61/61.
>
> v1.39.0 adds Phase 49 (**opt-in `fp16` column scales (`wscale_f16`) for `KernaLutSlot`**, `runtime/kerna.h` + `runtime/kerna_lut_mm.h` + `tests/run_tests.py` section 52; **no compiler change, no new `.krn` builtin**): the default fp32 column-scale path is unchanged (all v1.36–v1.38 numbers bit-identical). `KernaLutSlot` gains `wscale_f16` (`uint16_t *`, NULL in fp32 mode) and `wscale_mode` (0 = fp32 default, 1 = fp16), registry key `(w->d, fingerprint, mode, wscale_mode)` so fp32 + fp16 slots for one weight coexist; env lamp `KERNA_LUT_WSCALE_F16=1|fp16|on`, runtime setter `kerna_lut_set_wscale_f16(mode)` (1 fp16 / 0 fp32 / <0 re-read env), explicit pack/eval API `kerna_lut_pack_gsearch_f16`, `kerna_lut_pack_gsearch_idelta_f16`, `kerna_lut_matmul_gsearch_f16`, `kerna_lut_matmul_gsearch_idelta_f16`, shared `kerna_lut_dispatch(ctx, out, x, w, mode, ws16)`, byte accounting `kerna_lut_slot_scale_bytes` (2N fp16 / 4N fp32) and `kerna_lut_slot_total_bytes`. Codec (`runtime/kerna_lut_mm.h`): safe IEEE-754 half conversion `lut_f16_from_f32` (RNE, finite |f| ≥ 65504 saturates to ±65504 `0x7BFF`/`0xFBFF` — never ±Inf — ±Inf → ±65504, NaN → quiet NaN `0x7E00`, subnormals exact) / `lut_f16_to_f32` (exact for all non-NaN patterns, NaN → quiet NaN matching F16C `_cvtsh_ss`) / `lut_f16_scale_eff` (`max(f16→f32, 1e-12)`, the R43-lab encoder/decoder clamp); `kerna_quant_5trit_gsearch_f16` / `kerna_quant_5trit_gsearch_idelta_f16` keep the fp32 G-search decision (same 16 active candidates, same double SSE, same trits against the chosen fp32 scale) and narrow ONLY the stored scale field to IEEE binary16; `kerna_lut_gsearch_f16_build`, `kerna_lut_gsearch_idelta_f16_build`, `lut_mm_dequant_i32_to_f32_f16`, `lut_mm_e2e_lut_f32_f16scale` (`lut_mm_e2e_impl` internal; existing `lut_mm_e2e_f32` signatures unchanged), `kerna_lut_worker` chooses the fp16 dequant when `s->wscale_f16 != NULL`. Byte accounting: **`rule_bank [256,64]` mode-2 slot = 3,328 B payload + 512 B fp16 scales = 3,840 B** (fp32: 3,328 + 1,024 = 4,352 B; the R43 lab stored size exactly), Gaussian `[512,512]` 52,736 + 1,024 = 53,760 B (fp32 54,784 B). Verified (`tests/test_v139_fp16scale.c`, 55 checks): all 65,536 f16 patterns decode 0 mismatches vs v1.5.0 converter (NaN → NaN), all finite halves round-trip, 2M random f32 == `kerna_f32_to_f16_bits` in range and ≥ 65504 saturates (0 Inf outputs, 0 NaN from finite, 1,070 saturations), subnormal halves exact (0x0001 = 2^-24, `max(f16, 1e-12)` floor); 10,000 mixed rows (K 1..512, 9 distributions incl. 1e30 / 1e-20 / 0): fp16-scale trits == independent full 31-candidate fp32 reference trits (0 mismatches), scale bits == `lut_f16_from_f32(31-cand scale)` (0 mismatches), max rel scale rounding 4.87e-4 ≤ 2^-11, 0 NaN/Inf/negative scales; rule_bank slot scales/trits 0 mismatches vs the 31-cand row codec (diagnostic: lab-style re-quantisation against the fp16 scale flips 7/471,721 trits, 1/16,384 for rule_bank → rel L2 ~1.4e-2, so not used); parity vs fp32 scales — Gaussian WQ rel L2 **1.84e-4** / e2e **1.82e-4**, rule_bank I+Δ WQ **1.58e-4** / e2e **1.65e-4**, cos **1.000000** (contract < 1e-3 / ≥ 0.9999); 4-thread pool == 1T **bit-exact 0 diffs** (M=12 pooled, `KERNA_LUT_MAX_T=0`, `KERNA_THREADS=4`); ctx arena off/peak Δ **0**; env lamp / setter / cleanup. `.krn` dogfood (`tests/test_v139_fp16scale.krn`, no new builtin): existing `lut_mm_gsearch_idelta` (C1 rule_bank shape K=64 N=256, C2 K=512² w=I+noise T=8, C4 T=1 K=512 N=1024) + `lut_mm_gsearch` (C3 K=512² Gaussian) run with default fp32 vs `KERNA_LUT_WSCALE_F16=1`: LUT-vs-int8 MSD 0.2910 / 0.0372 / 0.1089 / 0.2015, fp16-vs-fp32 max rel DOT **2.69e-4** (Y2/DOT/MAXABS/INT8_MSD < 1e-3, YSUM < 2e-3, sample diffs ≤ 1e-3·MAXABS), fp16 engaged in every fixture, 4T == 1T bit-identical, `KERNA_LUT_MM=0` / `KERNA_SIMD=scalar` → int8 exact 0.0, memplan LUT **223,488 B / 4 tensors**, `arena_peak` **2,244,608 B == plan** (Δ 0 fp16 vs fp32). R42 + R44 reports archived (`research/reports/R42_Real_Entropy_Distillation_and_AR_Diffusion_Ceiling_2027-01-01.md`, `R44_Auto_RSI_v1_2027-01-01.md`, R29–R44); run_tests **[52/52]**, compile-fail 61/61.
>
> v1.38.0 adds Phase 48 (**`I + Δ` (`trit5_g_idelta`, R43) `.krn` builtin `lut_mm_gsearch_idelta` + AVX-512 16-candidate G-search**, `compiler/{sema,codegen,memplan,autodiff}.py` + `runtime/kerna.h` + `runtime/kerna_lut_mm.h` + `tests/run_tests.py` section 51): first-class `.krn` builtin `lut_mm_gsearch_idelta(x [M,K], w [K,N]) -> [M,N]` with **N % K == 0** (sema rejects N % K != 0; rank-2 + inner-dim check identical to `ternary_matmul`; `@grad` rejects it as inference-only), emitting `kerna_lut_bind_gsearch_idelta(ctx, &w)` at the weight declaration and `kerna_lut_matmul_gsearch_idelta(ctx, &out, &x, &w)` at each call. The runtime keeps the block-identity base `B[k][j] = 1 iff k == j % K` (`[I_K | I_K | ... | I_K]`, b = N/K blocks) **implicit at 0 stored bits**; `KernaLutSlot.mode` = 2 (`kerna_lut_build_gsearch_idelta_slot`) subtracts `1.0f` at `j % K` from each output column (Δ = W − B in f32) and G-search 5-trit packs only Δ into the SAME tiled container + per-column fp32 `wscale` as `trit5_g` (**0 extra bytes**: `ceil(K/5)·Mpad + 4N`). `Kerna-Core v1.1` `rule_bank` `[4,d,d]`→`reshape(4d,d)` has base `[I_d; I_d; ...]`; runtime layout `w = rule_bank^T [K=d, N=4d]` has base `[I_d|I_d|...]` = its transpose (shape parity verified on synthetic `[4,64,64]`: same trits/scales/container as row-form `[256,64]`). Inference `kerna_lut_matmul_gsearch_idelta` = per-token absmax i8 activation quant → LUT matmul on Δ → dequant with the G-search `wscale` → exact base term `(x @ B)[t][j] = x[t][j % K]` added in `kerna_lut_worker` (`lut_mm_idelta_add_base`), i.e. `x @ (B + Q_g(W − B))`; same runtime lamps / token gate / dense-shape fallback to `kerna_int8_matmul` on the original weight. New helpers `kerna_quant_5trit_gsearch_idelta`, `kerna_lut_gsearch_idelta_pack_row`, `kerna_lut_gsearch_idelta_build`, `lut_5trit_idelta_diag`, `lut_mm_idelta_add_base`; runtime API `kerna_lut_pack_gsearch_idelta`, `kerna_lut_bind_gsearch_idelta`, `kerna_lut_matmul_gsearch_idelta`. `lut_5trit_gsearch_best` (AVX-512 path): the 16 active candidates (g ∈ [−15,0]) held in **two `__m512d` vectors** (idx 0..7, 8..15), k looped sequentially so each lane's double SSE order and IEEE double quotient are identical to the scalar loop (`lut_5trit_round` = `clamp(round_half_even(r),−1,1)` via `vrndscalepd` + min/max). Verified (`test_v138_idelta.c`, 28 checks): 10,000 mixed rows AVX vs frozen v1.37.0 scalar → **0 trit / 0 scale / 0 idx mismatches**; idelta codec 10,000 rows → 0 mismatches, reconstruction `B + Q_g(W−B)` max abs **0.0**; 0 extra bytes vs `trit5_g`; synthetic `rule_bank [4,64,64]` I+Δ cos **0.9503** / rel-MSE 0.0985 vs full-W `trit5_g` cos **0.7053**; exact parity vs explicit `x @ (B + quant5_g(W−B))` **max_abs 1.639e-7 < 1e-6** (rel 3.3e-9); gated 512×512 e2e ref max_abs 3.8e-6 / rel 4.4e-8; `idelta(W) == x + lut_mm_gsearch(x, W−I)` **bit-exact 0.0**; shape guard. `.krn` e2e `test_v138_idelta.krn`: C1 `y == x + gsearch(x, Δ)` diff **0**, C2 `w=[I256|I256]` → `[x|x]` diff **0**, C3 T=1 K=512 N=1024, C4 rule_bank shape K=64 N=256 LUT MSD 0.2962; lamp0/scalar int8-exact 0.0; 4T==1T; memplan LUT **252,160 B / 5 tensors**; arena_peak 2,152,448 B == plan; `@grad` reject; N % K ≠ 0 check-time reject. Paired bench v1.37.0→v1.38.0 (1T, 15 alternating rounds, 768 Gaussian rows × K=512): **839.71 → 503.00 µs = ×1.661 paired median** (min ×1.561, max ×2.030; loadavg 5.16), trit+scale hash `dcabb9aafcf365bb` identical → kept (≥1.5× and bit-exact). R41 + R43 reports archived (`research/reports/R41_Kerna_Core_v1_2027-01-01.md`, `R43_Kerna_Core_v1_1_2027-01-01.md`, public-hygiene PASS); run_tests **[51/51]**, compile-fail 61/61.
>
> v1.37.0 adds Phase 47 (**G-search 5-trit packer exposed to `.krn` + `cfdn_scan` forward late-scalar dh16/wide kernels**, `compiler/{sema,codegen,memplan,autodiff}.py` + `runtime/kerna.h` + `runtime/kerna_lut_mm.h` + `tests/run_tests.py` section 50): first-class `.krn` builtins `ternary_matmul_gsearch(x [M,K], w [K,N]) -> [M,N]` (alias `lut_mm_gsearch(x, w)`) accept **arbitrary f32 weights** (rank-2 + inner-dim check identical to `ternary_matmul`, `@grad` rejects them as inference-only), emit `kerna_lut_bind_gsearch(ctx, &w)` at the weight declaration and `kerna_lut_matmul_gsearch(ctx, &out, &x, &w)` at each call; memplan counts the identical 1.600 b/w LUT heap. `KernaLutSlot.mode` (0 exact-ternary, 1 0-bit G-search) keys the registry on `(w->d, fingerprint, mode)`; `kerna_lut_build_gsearch_slot` G-search-quantizes every output column (arbitrary f32 accepted — the mode-0 exact slot stays ready=0 for non-ternary weights) into the same `wscale` layout (**0 extra bytes** vs RTN); new runtime API `kerna_lut_pack_gsearch`, `kerna_lut_bind_gsearch`, `kerna_lut_matmul_gsearch` (per-token absmax i8 activation quant → LUT matmul → dequant; same runtime lamp/token gate/dense-shape fallback to W8A8 int8 as `ternary_matmul`). `runtime/kerna_lut_mm.h`: `LUT_5TRIT_GSEARCH_ACTIVE` = 16 (g ∈ [−15,0]) — `g > 0` (s > amax) is provably SSE-dominated under ternary rounding (per-element error ≥ error at amax) and `g = 0` is always reached first, so `lut_5trit_gsearch_best` skips idx 16..30: **10,000 mixed rows (K 1..512, 8 distributions) vs the v1.36.0 full 31-candidate scan → 0 trit / 0 scale / 0 index mismatches** (theorem violations 0), search **×1.85–1.89 faster** (1,694→895 µs / 768×512 rows). `cfdn_scan` forward late-scalar kernels: precompute stores `ADR` (shared address, no invk) + one 4-float scalar row `S3=[bsum,km,aqd]` (dh16 pre16 / wide `KERNA_CFDN_V137_PRE` + `KERNA_CFDN_V137_WIDE_STEP`), and the per-token scalar coefficient block (κ, `1/κ` via rcp14+Newton on dh16 / `kerna_rb_fdiv` wide, CB/CINV/FR, `frinv=FR·invk` folded into `drem2`, `o = oa + (scale·sr·aqd)·drem2 + CR·mnew`, state `s_i = a_i s_i + ADR_i·drem2`) runs in the latency-bound step; guard screen arrays derived from `S3`/`ADR` only on flagged chunks. Paired bench v1.36.0→v1.37.0 (1T, 15 alternating rounds ×15 reps, loadavg 1.03): dh16 T64 **×1.038**, dh16 T256 **×1.034**, dh32 **×1.036**, dh48 **×1.025**, dh64 **×1.001** (worst, neutral) — all paired medians ≥1.000; v1.37 cfdn/gdn2 overhead dh16 **×1.193/×1.192**, dh32 ×1.051, dh48 ×1.095, dh64 ×1.035. Accuracy f64 rel worst **1.62e-7 ≤1e-6**, scalar-vs-AVX 1.79e-7, collapse 1.74e-7, 4T==1T bit-identical **0.0**, arena Δ **0**; rejected slower micro-opts (extra UPF/OK arrays ×0.990/×0.983; packed coefficient struct + vector scalar math ×0.906/×0.912). R39 report archived (`research/reports/R39_Distillation_Crossover_and_Diagnostics_2027-01-01.md`, public-hygiene PASS); run_tests **[50/50]**, compile-fail 61/61.> v1.34.0 adds Phase 44 (**Context-First DeltaNet scan `cfdn_scan`**, `arXiv:2610.28887` Appendix D.1, clean-room C11 in `runtime/kerna.h` + compiler wiring in `compiler/{sema,codegen,memplan,autodiff}.py`): GDN2's recurrent matrix `S` (`dh×dh`) plus ONE shared recurrent context vector `m` (`dh`). Per head/token: `ρ=σ(θ)/8, s=√(1−ρ), c=√ρ, μ=u/(8√(1+‖u‖²))`; `β=mean(b)`, `κ=1+(1−ρ)(‖μ‖²−2kᵀμ)`, `addr=s(k−μ)`, `e=b⊙addr`, `S̄=diag(a)S`; `δ = w⊙v − (S̄ᵀe + cβm)`; **vector first** `m ← m + (c/κ)δ`; `δ_rem = (1 − c²β/κ)δ`; `S ← S̄ + (addr/κ)δ_remᵀ`; readout `o = (sSᵀ(q−μ) + cm)/√dk` + per-head RMSNorm. `cfdn_scan(q, k, v, eb, ww, wd, theta, u, H) -> [T, H*dh]` (`theta [H,1]`, `u [H,dh]`, `H` literal, `dh ≤ 64`); `θ→−100, u=0` collapses to `gdn2_scan` (rel L2 1.55e-7). AVX-512 dh=16 register-resident state + `m` (4-way accumulators) and wide dh=32/48/64 2-pass L1-tiled + scalar dh 1..64. Float64 paper-recurrence rel L2 ≤ 2.19e-7 (16 fixtures), NumPy parity 11/11 worst 1.58e-7 (<1e-5), scalar-vs-AVX ≤ 2.33e-7, 4T-vs-1T 0.0, arena Δ 0 (28,992 B == memplan). Honest paired median vs `gdn2_scan` (1T, 15 alternating rounds): ×1.043 (dh64), ×1.097 (dh32), ×1.147 (dh48), ×1.356 (dh16 T=64), ×1.360 (dh16 T=256) — not zero CPU overhead (+4–15 % wide, +35 % dh16); scalar ×0.92–1.09. `cfdn_scan` is inference-only in v1.34.0 (`@grad` rejects it); no FP64 underflow guard wired for cfdn. Tests `test_v134_ops.krn`, `test_v134_cfdn.c`, `test_v134_parity.py`, `test_v134_arena.krn`; run_tests **[47/47]**, compile-fail 61/61.
>
> v1.33.0 adds Phase 43 (GDN underflow error-bound guard + conditional FP64 fallback, `onnxruntime#34852` principle; chunk buffer slimming, `basalt#5494` principle): every shipped FP32 `gdn_scan`/`gdn2_scan` kernel screens each chunk — prefix decay product below `FLT_MIN` (2^-126) flags the chunk; a flagged chunk is bound-screened (M = max(1, max|S0|, max|v| chunk), e = M·2^-126, amp = Π(1+‖bk‖₁) over the affected suffix, bound = 2^24·e·amp) and recomputed in FP64 from the chunk-start state only when min|o| or min|err| < bound (otherwise the FP32 chunk is kept bit-for-bit). `KERNA_GDN_FP64=auto|0|eager|1`; `kerna_gdn_fp64_stat` (gated / flagged / recomputed / always chunks). `gdn_scan` scalar gate alpha is `AL[chunk]` (the dh-wide `AA[chunk×dh]` broadcast copy is gone); dh>32 chunk buffers are `KERNA_GDN_WIDE_MAX_CHUNK` 8 rows (KERNA_GDN_CHUNK/KERNA_GDN2_CHUNK 1..8 for dh>32). Measured: fast decay 5–20 nats/token ordinary data — gated == pure FP32 0 bytes, 0/384 FP64 triggers, rel L2 1.39–1.51e-7 vs float64; always-FP64 5.6–12.6× slower, eager 6.8–11.8× slower; adversarial tail rows 1.00 → 7.5e-4–2.2e-3; arena_peak 49,792 B → 49,792 B (Δ 0), max kernel stack frame 37,696 → 27,584 B; tests `test_v133_gdn_guard.c`, `test_v133_arena.krn`; run_tests **[46/46]**, compile-fail 61/61.
>
> v1.32.0 adds Phase 42 (R25b dogfood **B2/B1/B3**): **B2 (P0)** — a scalar `let` or scalar argument inside `@grad` that reads a tensor derived from a differentiated parameter is rejected at `check` (`scalar let 's' reads tensor 'z' inside @grad, which depends on a differentiated parameter; tensor-derived scalars are folded as constants and would silently drop their gradient …`); taint is propagated through the SSA plan, non-differentiated tensor **parameters** may still be read as scalars (constant w.r.t. the grad params; `test_v132_b2_allow.krn` 3.710e-7), derived untainted tensors are rejected. **B1** — `@grad` plans with ≥ 64 non-param SSA ops are emitted as `KERNA_NOINLINE` forward / adjoint-alloc / reverse helpers over one stack struct `KernaGradLocals_<fn>` (arena allocation order unchanged; < 64 ops keeps straight-line emission): `probe30` N=24 builds 3.35 s / 207 MB (v1.31.0 OOM 2.15 GB) with `verify-grad` 2.411e-5 PASS; N=16 1.34 GB → 181 MB; N ≤ 20 outputs bit-identical to v1.31.0. **B3** — `load_f32(path, rows, cols)` (raw little-endian f32, exact `rows*cols*4`-byte length, fresh slab, `kerna_fatal` on open/size/short-read mismatch), `save_f32(path, x)`, `print_tensor(x [, n])`: `tests/test_v132_io.krn` roundtrip diff 0, 60-step `sgd` linear regression on loaded X/Y loss 0.2495 → 2.725e-4; run_tests **[45/45]**, compile-fail 61/61.
>
> v1.31.0 adds Phase 41 (dogfood **P2** remainder + **P3**): **general `tensor_slice(x, r0, r1, c0, c1)` + differentiable P3 tensor math `exp`/`log`/`div`, `row_mean`/`col_mean`, `layernorm(x, eps)`**. `tensor_slice` takes a half-open rank-2 box `[M,N]→[r1−r0, c1−c0]` (literal bounds constant-folded + bounds-checked at `check`; runtime bounds from loop variables / scalar lets / scalar `i32` params take the result shape from the type annotation and are checked by the kernel with `kerna_fatal`), materialises a fresh slab, and reverses as a scatter-ADD into `dx[r0:r1, c0:c1]` (`kerna_grad_tensor_slice`), so a `[N*D, D]` weight stack sliced per layer inside `for j in 0..N` of `@grad` runs **distinct per-layer weights** with all gradients accumulated in the one `d_ws` slab. `exp`/`log` are overloaded (tensor → elementwise, differentiable; scalar f32/f64 → the v1.30 libm wrapper); `div(a, b)` broadcasts like `mul`; `row_mean` `[M,N]→[M,1]`, `col_mean` `[M,N]→[1,N]` (double accumulators; the R25 `ones@S` matmul trick is gone) and `layernorm(x, eps)` `[M,N]→[M,N]` per-row `(x−mean)/sqrt(var+eps)` (population variance, no affine; R23 BSEG's `nn.LayerNorm` no longer substituted by `rmsnorm`) all carry reverse rules. Evidence: `tests/test_v131_slice_ln.krn` 6 `@grad` fns `verify-grad` worst **1.744e-6** (stack 9.498e-7, flat twin 1.139e-6, slice_rt 1.952e-7, overlap 1.348e-7, ops 1.744e-6, rowmean 4.052e-7; gate ≤1e-5); `stack_loss` (4-layer stack LayerNorm + `row_mean` EMA gate + silu + `col_mean` + `exp/log/div`) == `stack_flat_loss` (4 separate weights) **loss and `d_ws` diff 0**, shared grads 0, 4/4 bands live; runtime-bounds window grad and overlapping-slice accumulation **diff 0**; forward diffs slice/exp/log/div 0, means ≤1.5e-8, layernorm 1.79e-7; `arena_peak()` 119,616 B == memplan; `examples/stack_slice_layernorm.krn` 9.498e-7 / 23,168 B == memplan; WSMG N=24 forward stack loop deterministic + layer-17 sensitive; 9 check-time negatives + 1 kernel runtime bounds-guard fixture; run_tests **[44/44]**, compile-fail 61/61.
>
> v1.28.0 adds Phase 38 (no new syntax/builtin): **fused batch precompute + WaveFit mixed-length KV-decode split scheduler** — `runtime/kerna.h` replaces the out-of-line generic
> v1.27 precompute with **dh-specialized single-pass inline** `kerna_gdn_v128_pre2/pre1_{16,32,48,64}` (W compile-time, q/k loaded once, identical v1.27 arithmetic + NaN-preserving
> clamp), adopted for `gdn2_scan` all dh (dh16 ×1.03, dh32 ×1.00–1.01, dh48 ×1.18, dh64 ×1.19) and `gdn_scan` dh16 (×1.03) with `KERNA_GDN_V127=1` / `kerna_gdn_v127_force()` freezing
> v1.27 (`gdn_scan` dh32/48/64 keep the v1.27 kernel: the v1.28 inlined precompute measured 0.82–0.90× → rejected). New `runtime/kerna_wavefit.h` (clean-room C11 of WaveFit,
> arXiv:2612.48034 principles): wave-aware split scheduler (`kerna_wavefit_plan`: uniform vs proportional `S_i = ceil(P_i/P_max)` over wave budgets, list-schedule `T_hat = T_run + T_red`,
> fewest CTAs within 1.5 %) + **split-KV pc4 INT4 decode attention** (`kerna_wavefit_decode`: per-(seq, split, KV head) partials `(m, l, acc)` merged with log-sum-exp, page = 128 tokens =
> pc4 group). Mixed-length 4-thread bench: skew 1-KV-head batch ×1.66–1.79 vs uniform default (balance 0.52 → 0.97), ≈×1.00 vs tuned uniform with fewer CTAs (12 vs 14), rel L2 ≤ 9.0e-6.
> `tests/test_v128_fused_pre.c` 226 checks, `tests/test_v128_wavefit.c` 3310 checks, `tests/test_v128_parity.py` 36 GDN arms + 21 WaveFit arms; run_tests [41/41].
>
> v1.27.0 adds Phase 37 (no new syntax/builtin): **GDN 2-pass fusion — decay-folded gates + register-resident state + NaN-preserving clamp** — clean-room C11 (0 lines of external code copied) of the CPU GDN
> kernel principles in `ggml-org/llama.cpp` PR #32028 (`[dh×dh]` GDN state walked 4× per token → 2-pass state schedule + gate precompute) and `ikawrakow/ik_llama.cpp` PR #3401 (drop per-token
> stack temporaries, state resident in zmm registers, NaN-preserving min/max clamp). Audit first: `gdn2_scan` dh=16 (v1.16) was already register-resident / 2-phase but decayed the state
> *before* the pred chain; `gdn2_scan` dh=32/48/64 multiplied the decay twice per element (5 ops); `gdn_scan` (v0.5) walked the state 4× per token with `S[16]` spilled in a C array and libm
> sigmoid. v1.27.0 folds the decay into the precomputed block buffers `QA = q̂·a`, `BK = (b·k̂)·a`, `AA = a`, `KH = k̂`, `WV = w·v`, `QK = q̂·k̂`: pass 1 reads `S_old` only
> (`pred = Σ BK·S`, `oA = Σ QA·S`), `err = WV − pred`, `o = oA + QK·err`, pass 2 `S'_i = a_i·S_i + k̂_i·err` — **4 vector ops per state element per token** (was 5 on wide heads), the decay
> leaves the recurrence critical path, dh=16 keeps its 16 state rows in named zmm registers the whole T loop, dh=32/48/64 stay 2-pass L1-tiled with row-pair accumulators, and the generic
> scalar `gdn_scan` path is folded 2-pass row-major. The folded **scalar `gdn2_scan`** specialisation measured 0.88–0.96× → **rejected** (scalar `gdn2_scan` keeps the v1.16 scalar tiled
> kernel). **NaN-preserving clamp**: `kerna_clamp512_nan` (inline asm `vmaxps/vminps`, bound first — `_mm512_max_ps/min_ps` were lowered to the symmetric `llvm.maxnum` and swallowed NaN under
> `-ffast-math`), `kerna_clamp_f_nan` (asm `maxss/minss`), used by `kerna_exp512`, `kerna_sigmoidf`, `kerna_gdn2_expf`; `kerna_gdn_v127_sigmoid512` (no underflow mask) is bit-identical to
> `kerna_gdn2_sigmoid512` on every non-NaN input (2066 probes, 0 mismatches). Exact `kerna_fsqrt_nan` (`sqrtss`) / `kerna_rb_fdiv` (`divss`) pin the precompute bits, and the dh=16 tree step
> (`gdn_verify_tree`, `_i8`, `_i8c`) now calls the **same v1.27 kernel** with `T=1` and a state in/out buffer (`Sio`) — AVX and scalar — so a chain tree stays **bit-identical to sequential
> `gdn_scan`** (0 bytes). Env: `KERNA_GDN_V126=1|on` restores the frozen v1.26.0 kernels of both ops in the same binary; `KERNA_GDN_CHUNK=1..16` sets the `gdn_scan` block size (dh≤32 default 16,
> dh>32 default 8). Parity: `tests/test_v127_fold_gdn.c` **181/181** checks (f64 parity grid both ops dh 8/12/16/32/48/64 × T 1/7/13/17/33/64 + release grid dh 16/32/48/64 × T 16/64/128/256 +
> pool fixtures: worst rel L2 gdn2 **1.676e-7** / gdn_scan **1.612e-7**; chunk sweep 1/3/7/default **0 differing bytes**; NaN propagation head-local dh 16/32/64; gate sigmoid bit-identity;
> broadcast collapse; edges; 5 env modes + NO_PTHREAD; cross-mode checksum keys default-vs-scalar **3.60e-7**, default-vs-legacy **6.90e-7**, 1T **0.0**), `tests/test_v127_parity.py`
> **36 arms** (gdn2_scan + gdn_scan × 18 shapes × 3 modes vs NumPy float64: worst rel L2² **2.879e-14** / max abs **1.639e-6**; default-vs-scalar ≤ **4.95e-14**, default-vs-legacy ≤ **4.84e-14**).
> Paired same-binary bench (`harness/bench_v127_gdn_fold.c` + `.py` → `benchmarks/v1270_release_results.json`, 15 alternating rounds × 9 trials, 1T, 32 arms per suite, loadavg 1m
> **5.91–6.66**): AVX-512 **32/32 faster, 0 unchanged, 0 slower** — `gdn2_scan` **×1.06–1.13** (dh16 1.084–1.101, dh32 1.102–1.128, dh48 1.060–1.072, dh64 1.077–1.092), `gdn_scan` dh16
> **×2.32–2.34**, dh32 **×10.7–11.0**, dh48 **×11.4–11.9**, dh64 **×11.5–12.0** (median **1.724×**); scalar suite `gdn_scan` **16/16 faster** (dh16 ×1.58–1.63, wide ×3.24–3.78), `gdn2_scan`
> **16/16 unchanged** (identical v1.16 scalar kernel in both modes — noise control), 0 slower; worst cross-mode checksum diff **5.42e-7**. Honest: the big gains are `gdn_scan` vs its v0.5
> kernel; `gdn2_scan`'s fused win is modest (already register-resident/2-phase in v1.16), precompute is now 61/31/24/20 % of the kernel at dh 16/32/48/64, and the host was busy.
> Test-threshold notes: v17/v18 INT8-sum parity tolerance for the documented one-code boundary flip now applies to torch too (`BIN127_I8_SUM` diff 0.0247, MAE 2e-6 — v1.27 dh=16 tree arithmetic
> moved one node across a 0.5 rounding boundary), and `run_tests` v1.18 `scalar_vs_simd` 1e-5 → 2e-5 (diagnostic ratio `V118_FD64_REL` 6.86e-5 vs 5.45e-5). Tests **40/40**, compile-fail
> **61/61**; run_tests sections **[40/40]** + 40b.
>
> v1.25.0 adds Phase 35 (no new syntax/builtin): **TreeWY dh-dependent topology cutoff + star rule + masked-tail AVX-512 verify kernel** —
> `runtime/kerna_treewy.h` + new `runtime/kerna_treewy_avx.inl`: the flat v1.24.0 cutoff `guard && dh >= 32 && mean_depth <= 20` is replaced by
> `kerna_treewy_max_mean_depth(dh)` — `1` at dh 8/16 (register-resident snapshot kernels win for non-star trees), `15 + dh/8` at dh 32/48/64
> (both paths AVX-512 → 19/21/23), `9*dh/4 - 6` at the other full-chunk dh 24/40/56 (48/84/120), `7*dh/4 - 4` at tail-chunk dh
> (17/31/45/59/73/87/101 for 12/20/28/36/44/52/60), because the snapshot node step (`kerna_gdn_tree_enter`) is AVX-512 only for dh 8/16/32/48/64
> and runs scalar for every other dh — plus a **star rule**: `max_depth <= 1` (star / star forest) → TreeWY at every dh 8..64 inside the guard
> (includes the dh=16 star region; `kerna_treewy_topo_ok` / `kerna_treewy_decide` now require `dh ∈ 8..64`, shape-only `kerna_treewy_use` stays
> conservative `guard && dh >= 32`, `KERNA_TREEWY_STAR_MIN_DH` 8, `KERNA_TREEWY_V125`). The AVX-512 f32 **verify** kernel now covers every dh 8..64:
> two clones generated from `kerna_treewy_avx.inl` — `kerna_treewy_f32_verify_avx512` (dh % 8 == 0, plain 8-lane loads, the v1.24.0 loop) and
> `kerna_treewy_f32_verify_avx512_tail` (AVX-512VL masked 256-bit tail chunk, `_mm256_maskz_loadu_ps` / `_mm256_mask_storeu_ps`); a runtime tail
> mask inside the full-chunk loop cost 13–20% and was rejected. Tail dh keeps the **scalar commit** template (a masked-AVX commit measured 2.3–3.2×
> slower and was rejected); dh % 8 == 0 keeps `kerna_treewy_f32_commit_avx512`. Paired before/after (same bench C compiled against the v1.24.0
> runtime and the v1.25.0 tree, 11 alternating rounds × 7 trials, 1T, 35 arms, shared 4-vCPU EPYC 9R45 loadavg 1m 2.62–4.82): **15/35 arms flip
> path** — 14 snapshot→TreeWY for **×1.08–4.72** (star32 dh 8/16 ×1.15/×1.08; forest15 dh=24 **×4.72**, quad_d3 dh=24 **×4.50**, binary_d5 dh=24
> **×4.01** / dh=20 **×3.07** / dh=12 **×2.14**, ladder48 dh=24 **×2.56**, chain32 dh=24 **×2.15**, chain48 dh=24 ×1.64, chain64 dh=24 ×1.35,
> chain96 dh=36 ×1.16, chain96 dh=24 tie ×0.98), 1 treewy→snapshot (chain40 dh=32 ×0.96, paired 1.039); 20 unchanged arms 0.96–1.03× except
> quad_d3 dh=44 **×2.08** (same TreeWY path, masked-tail AVX verify instead of scalar); **auto regret ≤ 1.055×** (v1.24.0 auto worst 4.79×);
> AVX verifies vs scalar template **bit-identical (0.0)** for every dh 1..64; TreeWY↔snapshot 2.088e-7; dispatcher vs f64 ref 1.923e-7;
> NumPy parity `tests/test_v125_parity.py` 12 shapes × 15 dh × 5 env modes = 180 arms worst **2.006e-7**, path mismatches 0, 59/180 auto flips vs
> the v1.24 rule. Tests **38/38**, compile-fail **61/61**: new `tests/test_v125_treewy_cutoff.c` 18/18 checks (6 env modes + NO_PTHREAD), updated
> `tests/test_v124_treewy_dispatch.c` 25/25, `tests/test_v124_parity.py` 45×5, `tests/test_v123_treewy.c` 34/34; `harness/bench_v125_treewy_cutoff.c`
> + `.py`, `benchmarks/v1250_release_results.json`, `benchmarks/v1250_cutoff_probe.csv`; run_tests sections **[38/38]** + 38b.
>
> v1.24.0 adds Phase 34 (no new syntax/builtin): **TreeWY dh × topology auto dispatch + AVX-512 f32 kernel** — `runtime/kerna_treewy.h` gains `KernaTreeWYTopo` / `kerna_treewy_topo(N, parents)` (O(N) mean strict-ancestor depth from
> `parents[]`; 1024-int stack array, heap fallback N>1024, `valid=0` on malformed parents), `kerna_treewy_topo_ok(topo, dh)`,
> `kerna_treewy_decide(N, dh, parents)` and the latency dispatch **`auto = guard(N,dh) && dh >= 32 && mean_depth <= 20`** (dh=8/16
> → the register-resident AVX-512 snapshot kernels; deep chains mean ≥ 23.5 → snapshot with 0 TreeStack slots; branching trees at
> dh=32/48/64 → TreeWY). `kerna_treewy_use(N, dh)` is now the shape-only gate (`guard && dh >= 32`); `KERNA_TREEWY=1|on|treewy`
> forces TreeWY, `=0|off|snapshot` forces snapshot, `=guard|legacy` restores the v1.23.0 guard-only auto. New **AVX-512 f32 verify
> and commit kernels** (`kerna_treewy_f32_verify_avx512` / `kerna_treewy_f32_commit_avx512`, `dh % 8 == 0`, selected when
> `KERNA_HAS_AVX512 && kerna_simd_enabled()`, `KERNA_SIMD=scalar` keeps the scalar template): chunk-outer loops with f64 zmm
> accumulators, one-sweep S0 pass (both matvecs, 2-chunk unroll) and a **fused ancestor walk** (forward-sub `U_t` + readout `O_t`
> share one `parent→root` walk); `kerna_gdn_verify_tree_wy` reuses a grow-only state buffer (no per-call malloc/free — that cost
> +14–19% at quad_d3 dh=64 / binary_d6 dh=48–64). Paired before/after (same bench C compiled against the v1.23.0 runtime and the
> v1.24.0 tree, 5 alternating rounds × 15 trials, 1T, 32 arms, shared 4-vCPU EPYC 9R45 loadavg 1m 4.17–4.92): 9/32 arms flip
> to the faster path for ×1.80–5.30 (paired ratio 0.194–0.558), kept TreeWY arms ×1.86–2.36 (paired kernel ratio median 0.535;
> AVX-512 vs scalar template median 2.27×, range 1.51–2.88×), unchanged snapshot arms 0.96–1.07× (noise floor), auto regret
> ≤ 1.070× of the faster direct kernel (v1.23.0 auto worst 5.38×), commit paired median 0.94. Parity: dispatcher vs f64 ref
> 1.952e-7, TreeWY↔snapshot 2.075e-7, AVX-512 vs scalar template bit-identical (0.0) on 5 shapes × dh 8/16/24/32/48/64 +
> zero-state0 + commit; NumPy parity `tests/test_v124_parity.py` 45 arms × 5 env modes worst 1.998e-7, path mismatches 0/225.
> Tests **37/37**, compile-fail **61/61**: new `tests/test_v124_treewy_dispatch.c` 25/25 checks (6 env modes + NO_PTHREAD),
> updated `tests/test_v123_treewy.c` 34/34, `harness/bench_v124_treewy_dispatch.c` + `harness/bench_v124_treewy_dispatch.py`,
> `benchmarks/v1240_release_results.json`, run_tests sections **[37/37]** and 37b.
>
> v1.23.0 adds Phase 33 (no new syntax/builtin): **TreeWY snapshot-free GDN tree verification** —
> `runtime/kerna_treewy.h` (included last by `runtime/kerna.h`, v1.22.0 runtime / `kerna_lut_mm.h`
> untouched), clean-room pure C11 closed form of `hf/2608.20961`: `g_t = Π a` root→t,
> `(I + diag(b) G) U = R`, `O_t = g_t S0ᵀ q̂_t + Σ_{i≼t} (g_t/g_i)(q̂_t·k̂_i) U_i` (RMSNorm, same node
> math as `gdn_verify_tree`), `commit(a)` `S_a = g_a S0 + Σ_{i≼a} (g_a/g_i) k̂_i U_iᵀ`. The strictly
> lower-triangular G matrix is **folded on the fly** along `parent[]` chains (solve + output walk
> `parent[t] → root`): stored state = `U` (N·H·dh f32) + `khat` (N·H·dh f32) + `g` (N·H f64), no O(N²)
> G, no per-node snapshots. Kernel template instantiated f32 (runtime) and f64 (reference).
> Guard `N < dh·(dh−1)` (R16 crossover) → automatic fallback to the v1.4.0 snapshot-stack
> `gdn_verify_tree` through `kerna_gdn_verify_tree_wy`; `KERNA_TREEWY=0|off` forces snapshot,
> `1|on` forces TreeWY. Parity vs f64 sequential per-node ref (binary_d5/quad_d3/chain32/binary_d3/
> forest15 × dh 8/16/32/48/64, H=4): f32 max rel L2 **6.06e-8**, f64 **4.1e-16**, f32 commit
> **5.11e-8**, tiny-decay chain (g₃₁≈1e-68) **6.11e-8**, dispatcher **1.42e-7**. Exact bytes vs
> store-all snapshot: **3.56× (d=8) … 31.51× (d=64)** (binary_d5 N=63 H=4 d=64: 4,128,768 →
> 131,040 B; deleted G matrix = 63,504 B); honest vs the runtime's TreeStack slots: 3.00×
> (binary_d5 d=64) / 3.71× (quad_d3 d=64) but 0.72–0.89× at d=16 and 0.11–0.98× on chains.
> CPU latency (median of 15, shared 4-vCPU EPYC 9R14 loadavg 1m 2.12–2.16): TreeWY **0.54–0.70×**
> of the AVX-512 snapshot path at dh=32/48/64 branching trees, 1.33–4.28× slower at dh=8/16,
> 1.16–1.44× on chain32; commit 0.25–49.8 µs. Tests **36/36**, compile-fail **61/61**, new
> `tests/test_v123_treewy.c` 27/27 checks (5 env modes + NO_PTHREAD), `harness/bench_v123_treewy.c`
> + `harness/bench_v123_treewy.py`, `benchmarks/v1230_release_results.json`.
>
> v1.22.0 adds Phase 32 (no new syntax/builtin): **tiled-only single LUT layout** — the packed container `w` itself is stored in the row-tile order the VBMI kernel traverses (group b0 of 32 blocks → row tile r0, `trows = 64·auto_row_block(M)` rows → block g < gc → trows rows; `off(b,r) = b0·Mpad + (r/trows)·(trows·gc) + (b−b0)·trows + r%trows`), deleting the second `wt` copy: one `nb·Mpad` buffer = **1.600 b/w with a linear tile stream**. 4096² container **3,375,104 B = 3.375 MB** (3,358,720 packed + 16,384 scales) vs v1.21.0 tiled 6,733,824 B (**×1.995**, RSS delta 3,348 vs 6,584 KB) vs dense int8 16,793,600 B (**4.98× smaller**); 1024² 214,016 vs 423,936 B; 16384×512 1,679,872 vs 3,357,696 B. Every VBMI/VBMI16/VPERMI2W/prefetch kernel, `lut_mm_ref`, `lut_mm_lut_scalar` and `lut_mat_unpack` read the same layout through `lut_mat_t.trows` (`lut_mat_off` helper for scalar paths; explicit kernels with R ≠ trows/64 use per-chunk base pointers and remain correct). `lut_mm_compact()` / `lut_mat_make_tiled()` / `KERNA_LUT_COMPACT` removed (obsolete, ignored); `KernaLutSlot.packed_bytes = nb·Mpad`; memplan LUT heap `ceil(K/5)·round_up(N,256) + 4N`. Speed vs v1.21.0 tiled (same `benchmarks/v122_lut.krn` built against a v1.21.0 export and the v1.22.0 tree, `KERNA_LUT_MAX_T=0`, 7 trials, loadavg 1m 1.20–2.23 mean 1.84): 1T decode ×1.001/1.001/1.000/1.005/0.966/0.998/1.006 (512², 1024², 4096×1024, 4096², 8192×2048, 16384×512, 4096×256); T=1..128 1T 0.966–1.025 (median 1.002), 2T 0.964–1.046 (median 1.012); kernel-only A/B 0.96–1.02 (median ~0.99); checksums v1.21 == v1.22 on all 26 arms. Tests **35/35**, compile-fail **61/61**, new `tests/test_v122_tiled_only.c` 20/20 checks (4 env modes + NO_PTHREAD), updated `test_v120_lut_mm.c` 50/50 and `test_v121_lut_compact.c` 25 checks, `benchmarks/v122_lut.krn` + `harness/bench_v122_lut.py` + `harness/memprobe_v122.c`.
>
> v1.13.0 adds Phase 23 (no syntax change): the **Orbit `r ≥ d−1` safety
> guard** (`gdn_hybrid_select_mode(modes, H, r, min_rank) -> i32`; optional
> literal `min_rank` on `gdn_step_hybrid_i8(..., pos [, min_rank])` and
> `gdn_hybrid_i8_dense(..., H [, min_rank])`; a ReBasis head with effective
> rank below `min_rank` falls back to `dense_i8` regardless of its decay gate,
> state layout follows the effective modes, 0/omitted = v1.12.0
> bit-identical), the dense→hybrid int8 state pack **`gdn_hybrid_i8_from_dense
> (Sd, modes, r, dh, H) -> [1, Wt]`** (truncated-SVD ReBasis factors) and
> **`gdn_verify_tree_i8c` AVX-512 for dh = 8/32/48/64** (tree step +
> per-column int8 snapshot pack/unpack, scalar fallback). Reflection ladder
> (16×16, T=64): S6 r4 unguarded 0.594 -> guarded 1.000 == dense; S5 r4 1.000,
> r3 0.516 -> guarded 1.000. i8c code flips 0, paired-median speedup
> 2.20×/3.78×/2.37×/2.59×/3.54×. Tests 26/26, compile-fail 52/52, v1.13 NumPy
> parity 81/81.
>
> v1.12.0 adds Phase 22 (no syntax change): the **Per-Head Hybrid GDN int8
> step** and **AVX-512 SIMD** paths. **`gdn_step_hybrid_i8(q, k, v, wb, wa, Hst, modes, r, pos)`**
> routes each head with a 2-bit field of the i32 literal `modes`
> (`(modes >> 2h) & 3`: 0 = dense int8 `[dh×dh]` state + f16 scale,
> 1 = ReBasis int8 factors rank `r`, 2 = ReBasis rank `r/2`) and keeps all
> heads in one flat word tensor `Hst [1, Wt]` without padding (4·Wt bytes);
> **`gdn_hybrid_i8_dense(Hst, modes, r, dh, H)`** materialises `[H, dh*dh]`.
> Mixed decay fixture (α 0.5/0.5/0.5/0.95, dh16 H4, T=64): uniform r4 ReBasis
> 8.49e-2 rel L2² (long head 0.329) → hybrid modes=21 1.24e-3 (long head
> 3.88e-4) at 656 B/seq; `gdn_scan_i8` and `gdn_step_rebasis_i8` gain
> AVX-512 paths (12.38→3.74 µs/step r4 i8 dh16, 1.90→0.39 `gdn_scan_i8`)
> numerically identical to the scalar fallback (int8 code flips 0, max abs
> ≤ 7.2e-7). Tests 25/25, compile-fail 48/48, v1.12 parity 72/72.
>
> v1.11.0 adds Phase 21 (no syntax change): the Track B round-7 **ReBasis
> online low-rank GDN recurrent state** (arXiv:2612.27979) as streaming C11
> step kernels. **`gdn_step_rebasis(q, k, v, wb, wa, U, M, r, pos)`** keeps f32
> factors `S ≈ U M` (`U [H, dh*r]`, `M [H, r*dh]`, rank `r` literal 1..dh):
> rank grows 0→r one direction per token (`rc = min(pos, r)`), then each token
> expands to r+1 directions (`U' = [U, u]`, `M' = [[αM + cδᵀ], [ρδᵀ]]`), reads
> the output from the expanded state (`M'ᵀ(U'ᵀq̂)`, RMSNorm), and truncates with
> the smallest eigenvector of `G = M'M'ᵀ` (cyclic Jacobi in f64) and the
> Householder complement `Q` (`U ← U'Q`, `M ← QᵀM'`). **`gdn_step_rebasis_i8`**
> stores the factors per-head symmetric int8 (`Uw [H, ceil(dh*r/4)]`,
> `Mw [H, ceil(r*dh/4)]` codes 4/word, `sc [H, 1]` word = low16 f16 U scale +
> high16 f16 M scale); stored pre-QR codes are dequantized and re-orthonormalized
> by modified Gram-Schmidt QR at load (R absorbed into M). **`gdn_scan_i8`**
> dense GDN with per-head int8 state (baseline), **`gdn_final_state`**,
> **`gdn_rebasis_i8_unpack`**, **`gdn_dense_i8_unpack`** state materializers.
> State at dh=16 H=4 r=4: f32 2,048 B/seq, **i8 528 B/seq (132 B/head) = 7.76×
> smaller than dense f32, 3.88× vs dense fp16, 1.97× vs dense int8**; dh=32
> H=2 r4 i8 520 B (15.75×). Honest A/B (T=256 random sequences): α=0.5 rel L2²
> r4 f32 1.60e-3 / r4 i8 1.64e-3 / r2 i8 3.52e-2 / r8 i8 6.6e-5 / r16(=dh)
> f32 4.4e-14 / dense int8 4.31e-5, QR orth max|UᵀU−I| 2.4e-7; **α=0.95 limit:
> r4 rel L2² 0.39 (dh16) / 0.54 (dh32)** while dense int8 stays 3.4e-4 / 4.7e-4.
> Scalar: r4 i8 12.5 µs/step vs dense `gdn_scan` 0.13 µs (dh16 AVX-512) — the
> win is bytes. Tests **24/24** (`ALL_TESTS_PASSED`, 44/44 compile-fail); v1.11
> NumPy/PyTorch parity **74/74** (37 keys × 2 engines, independent `eigh`),
> scalar-vs-default 3.58e-7, 1T-vs-4T / NO_PTHREAD 0.0, example `arena_peak()`
> 37,056 B == plan.


---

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
| `sigmoid(x)`, `silu(x)` (v0.7.0) | same shape | elementwise `1/(1+exp(-x))` and `x*sigmoid(x)`; AVX-512 16-wide fast-exp, scalar fallback; differentiable (see v0.7.0 builtins) |
| `transpose(x)` | `[N,M]` | rank 2 |
| `tensor_row(x, i: i32)`, `tensor_col(x, j: i32)` (v1.30.0) | `[1,N]` / `[M,1]` | rank-2 row / column extraction, contiguous materialised copy (`kerna_tensor_row/col`); i32 index may be literal, loop variable or scalar (`i32` param inside `@grad` too); literal index bounds checked at check time (`tensor_row index 8 out of bounds for Tensor<f32, [8, 16]> (rows 0..7)`), dynamic index checked by the kernel; differentiable scatter-ADD reverse (`dx[i,:] += dy` / `dx[:,j] += dy`) |
| `reshape(x)` (v1.30.0) | expected tensor type | shape change with equal element count (`M·N == M'·N'`); target shape comes from the context type annotation (like `zeros()`); flat copy into a fresh slab (`kerna_reshape`, never aliases the source); differentiable (flat `dx += dy`) |
| `sqrt/exp/log/cos/tanh(x)`, `pow(x, y)` (v1.30.0) | f32 or f64 | scalar libm wrappers (`sqrtf`… for f32, double for f64); also folded as compile-time scalar `let` templates inside `@grad`; non-differentiable |
| `tensor_slice(x, r0, r1, c0, c1)` (v1.31.0) | `[r1−r0, c1−c0]` | general rank-2 half-open box slice, materialised fresh slab (`kerna_tensor_slice`); literal bounds folded + bounds-checked at `check` (`tensor_slice range r[0:9] c[0:8] out of bounds for …`); runtime bounds require a tensor annotation for the result shape and are checked in-kernel (`kerna_fatal`); differentiable scatter-ADD reverse (`dx[r0:r1, c0:c1] += dy`) |
| `exp(x)`, `log(x)` (v1.31.0 tensor) | same shape | elementwise `expf` / `logf` (`kerna_exp` / `kerna_log`); overloaded on the argument type: tensor → differentiable tensor builtin, scalar f32/f64 → v1.30 libm wrapper; reverse `dx += dy*exp(x)` (forward slab reused) / `dx += dy/x` |
| `div(a, b)` (v1.31.0) | broadcast shape | elementwise `a / b` with `mul`'s `[1,N]` / `[M,1]` broadcast (`kerna_div` → `kerna_binop` op 3); reverse `dA += dY/B`, `dB −= dY·A/B²` with broadcast reduction |
| `row_mean(x)` (v1.31.0) | `[M,1]` | mean of each row (double accumulator, `kerna_row_mean`); reverse `dx[i,:] += dy[i]/N` |
| `col_mean(x)` (v1.31.0) | `[1,N]` | mean of each column (double accumulator, `kerna_col_mean`); reverse `dx[:,j] += dy[j]/M`; replaces the `ones@S` matmul trick |
| `layernorm(x, eps: f32)` (v1.31.0) | same shape `[M,N]` | per-row `(x − mean)/sqrt(var + eps)`, population variance, no affine gamma/beta (`kerna_layernorm`); differentiable: `dx_k += inv·dy_k − inv·Σdy/N − inv³·xhat_k·Σ(dy·xhat)/N` |
| `load_f32(path: string, rows: i32, cols: i32)` (v1.32.0) | annotated tensor type | reads a raw little-endian IEEE-754 binary32 file of exactly `rows*cols*4` bytes into a fresh arena slab (`kerna_load_f32`; in `TENSOR_RESULT_BUILTINS`); a tensor type annotation is required (`cannot infer tensor shape for load_f32(); add a tensor type annotation`); literal `rows`/`cols` are checked at `check` against the annotation, runtime i32 dims are checked in-kernel (`load_f32: shape arguments do not match the annotated tensor shape`); open failure / byte-length mismatch / short read call `kerna_fatal` |
| `save_f32(path: string, x: Tensor)` (v1.32.0) | `void` | writes `x.size` raw f32 values (`kerna_save_f32`); open failure or short write calls `kerna_fatal` |
| `print_tensor(x: Tensor [, n: i32])` (v1.32.0) | `void` | prints `Tensor[rows, cols]{…}` with the first `min(n, size)` values (default 8) and `, ...` when truncated (`kerna_print_tensor_n`; `print`/`println` on a tensor use the same format) |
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
| `ternary_matmul(x, w)` (v1.20.0) | `[M, N]` | inference-only ternary-weight **LUT matmul** (`lut_mm` v0.3 port, 1.600 b/w = 5 trits/byte packed weights, **v1.22.0 tiled-only single layout** (v1.20/v1.21: `w` + tiled mirror `wt`) + radix-32 `VPERMI2B` AVX-512 VBMI kernel; VPERMI2W / scalar fallbacks): `x:[M,K]` f32, `w:[K,N]` f32 ternary `{-1,0,+1}` optionally times a per-output-column scale (column `j`: `s_j = max_k |w[k][j]|`, trit = round-half-away(`w/s_j`); accepted only if `|w − trit·s_j| ≤ 1e-4·s_j`, all-zero column → scale 1). Per-token absmax int8 activation quantization with the `kerna_q8_round` convention, exact int32 accumulation, dequant `((float)acc · sx) · s_j`. The packed container is malloc'd outside the arena and built once per weight tensor (`kerna_lut_bind` at declaration), cached by `w->d` + sampled content fingerprint. Falls back to `kerna_int8_matmul` (W8A8, bit-exact `int8_quant_eval`) when the weight is not ternary, the roofline `lut_mm_auto_pick(N, K)` is DENSE (tiny shapes e.g. `w[4096,64]`; 256×256 borderline), the call is above the token gate (v1.20.0 default 6; **v1.21.0**: thread-aware default `T ≤ max(7, 4·nth)` → 1T 7, 2T 8, 4T 16, plus ragged int8 edge clause `T % 8 ≥ 5` with fewer 8-row blocks than threads → LUT; `KERNA_LUT_MAX_T=N` fixed override, `0` = no limit), `KERNA_LUT_MM=0|off`, `KERNA_SIMD=scalar`, or no AVX-512 F+BW. `KERNA_LUT_COMPACT=1` (v1.21.0) is obsolete since v1.22.0 (tiled-only is the only layout; the env is ignored). Rank-2 shape check `[M,K] @ [K,N] → [M,N]` (same diagnostic as `int8_quant_eval`); inference-only (not allowed inside `@grad`) |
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

#### v0.4.0 builtins (Phase 4 GEMM / introspection)

| Signature (informal) | Result | Notes |
|---|---|---|
| `int8_gemm_raw(x, w)` | `[M, N]` | raw pre-quantized INT8 GEMM: `x:[M,K]` holds already-quantized signed int8 integers as f32 (-127..127), **no activation amax pass, sx = 1**; uses the same per-channel symmetric INT8 weight slot (packed VNNI layout when AVX-512 VNNI is compiled in) and the exact int32 accumulation + per-channel dequant `(float)acc * scale[j]`; inference-only (not allowed inside `@grad`); compile-time shape check identical to `int8_quant_eval` |
| `simd_level()` | i32 | active kernel level at runtime: `0` scalar (`KERNA_SIMD=scalar` or no SIMD compile), `2` AVX2+FMA (v0.3.0 8x8 f32 / AVX2 INT8 kernels), `512` AVX-512 packed-B f32 GEMM plus AVX-512 VNNI INT8 when `__AVX512VNNI__` is available |

#### v0.5.0 builtins (Phase 5: fused Gated DeltaNet scan, PRH cosine-Gram loss)

| Signature (informal) | Result | Notes |
|---|---|---|
| `gdn_scan(q, k, v, wb, wa)` | `[T, H*D]` | fused Gated DeltaNet delta-rule linear-attention scan. `q, k, v:[T, H*D]` (identical rank-2 shapes; per head `dh = D/H`, `1 <= H`, `dh <= 64`), `wb, wa:[T, H]` gate **logits** (beta = sigmoid(wb) write gate, alpha = sigmoid(wa) decay gate). Per head over t = 0..T-1: `q_hat = q/max(‖q‖,1e-12)/sqrt(dh)`, `k_hat = k/max(‖k‖,1e-12)`, `P_t = α_t S_{t-1}`, `err_t = v_t − P_tᵀ k_hat_t`, `S_t = P_t + β_t k_hat_t err_tᵀ`, `o_t = S_tᵀ q_hat_t`, then a per-head RMSNorm (`eps = 1e-6`, no gain) written to the output. The delta-rule state `S` is `H·dh·dh` f32 (constant in T): 4,096 B per layer for H=4, dh=16, versus `2·T·D·4` B for full attention K/V at the same width. Forward uses an AVX-512 fast path when `dh == 16` and `KERNA_SIMD` is not scalar (the 16 state rows stay in zmm registers for the whole T loop); other `dh` use the exact scalar reference. Differentiable for all five inputs; `@grad` emits a fused reverse sweep (`kerna_grad_gdn_scan`, recomputes and stores `S_t, o_t, err_t, r_t` into a reusable heap scratch). **v0.6.0:** when `dh == 16` and SIMD is enabled the backward also has an AVX-512 fast path (forward recompute in zmm; the reverse sweep keeps the 16 adjoint rows `dS` in zmm across T); other `dh` and `KERNA_SIMD=scalar` use the exact scalar sweep |
| `gram_cos_loss(student_h, teacher_h)` | `[1]` | PRH cosine-Gram geometric alignment loss (the relational term of `geo_align_loss` in arch-lab `distill_prh.py`). `student_h:[N, Ds]`, `teacher_h:[N, Dt]` — **widths may differ**; only the row count N must match. Each input is column-centered (mean over the N rows subtracted per dim), rows are L2-normalized (`max(‖x‖,1e-12)`), and the loss is `L = mean_{i,j} (Gs_ij − Gt_ij)²` over the two N×N cosine-Gram matrices (includes the diagonal, where both are 1). Differentiable for both inputs (static backward `kerna_grad_gram_cos`) |

#### v0.7.0 builtins (AVX-512 fast-exp elementwise sigmoid / SiLU)

| Signature (informal) | Result | Notes |
|---|---|---|
| `sigmoid(x)` | same shape | elementwise `1/(1+exp(-x))`, rank-1 or rank-2 f32. AVX-512: 16-wide `1/(1+kerna_exp512(-x))` (`x < -88 -> 1/(1+e^88) ~ 6.05e-39`, `x > 88 -> 1`); scalar fallback clamps `-x` to `[-88, 88]` so `expf` cannot overflow under `-ffast-math`. Differentiable: `kerna_grad_sigmoid` accumulates `dy * s * (1-s)` (AVX-512 + scalar) |
| `silu(x)` | same shape | elementwise `x * sigmoid(x)`; same AVX-512 fast-exp path and scalar fallback; differentiable: `kerna_grad_silu` accumulates `dy * (s + silu*(1-s))` |

#### v0.9.0 builtins (fused tiled flash attention + RoPE, arena introspection)

| Signature (informal) | Result | Notes |
|---|---|---|
| `flash_attn_rope(q, k, v)` / `flash_attn_rope(q, k, v, period: i32)` / `flash_attn_rope(q, k, v, period: i32, scale: f32)` | same shape `[T, D]` | fused tiled online-softmax attention with RoPE: `out = softmax(scale · rope(q,period) @ rope(k,period)^T) @ v`. `q, k, v` identical rank-2 `[T, D]` shapes, `D` even; default `period = T`, default `scale = 1/sqrt(D)`. Block-tiled **Br=32 query rows × Bc=64 keys** online `(m, l, O)` rescale — the `[T, T]` score/probability matrices are never materialized (forward or backward). AVX-512 forward (4-row×4-zmm score kernel, 16-wide across D for O/P@V and gradients) + scalar fallback (`KERNA_SIMD=scalar` or `D % 16 != 0` tails); double-precision online `m/l` with `kerna_exp512`; RoPE via the v0.6.0 cached `(period, D)` cos/sin tables. Differentiable for all three inputs: static backward recomputes block scores in two passes per query block (pass A row max/sum; pass B `dP = dO·Vᵀ`, `dR = scale·P·(dP − delta)`, `dQ/dK/dV`), dK/dV use per-thread `[T, D]` partials reduced in fixed tid order, inverse RoPE via `kerna_grad_rope`. Query blocks parallel when `T >= 64` and `T²·D >= 2,000,000`; cached heap scratch O(T·D) grown on first use and freed in `kerna_ctx_free`; the arena only receives the `[T, D]` output slab. Executes 7·T²·D MACs per layer fwd+bwd (standard stored-P attention: 6·T²·D — one extra score pass) |
| `arena_cap()` | i64 | active arena slab capacity in bytes: the compiler's auto size (`--print-mem-plan` peak + headroom) or the `KERNA_ARENA_MB` / `KERNA_ARENA_BYTES` override |

#### v1.1.0 builtins (causal + GQA flash attention, streaming KV decode)

| Signature (informal) | Result | Notes |
|---|---|---|
| `flash_attn_rope(q, k, v [, period [, scale [, causal [, hq]]]])` | `[T, HQ*dh]` (same shape as `q`) | v1.1.0 extension of the v0.9.0 fused tiled flash attention. `q:[T, DQ]`, `k,v:[T, DKV]` (k and v identical, same row count T); `hq` is a **positive integer literal** (compile-time head count, default 1): `HQ = hq`, `dh = DQ / HQ`, `HKV = DKV / dh`, `HQ % HKV == 0` (GQA group `G = HQ/HKV`, query head `h` reads KV head `h / G`, contiguous grouping); `dh` must be even. When `hq` is omitted (3–5 args) `q/k/v` must have identical shapes (legacy single-head `dh = DQ`). `causal != 0` applies the lower-triangular mask (query row `i` attends keys `j <= i`, diagonal included); diagonal-crossing blocks are clamped to the causal frontier and key blocks past the frontier are skipped. Output `[T, DQ]`, head `hq` slice written at columns `hq*dh ..`. Per-head RoPE uses the cached `(period, dh)` table (4-slot cache; default `period = T`), default `scale = 1/sqrt(dh)`. Same Br=32/Bc=64 online softmax (no `[T,T]` matrix), AVX-512 scores/GEMM for `dh % 16 == 0`, masked-lane AVX-512 GEMM for `dh == 8`, scalar fallback otherwise (`KERNA_SIMD=scalar`). Differentiable for `q, k, v`: static backward recomputes per-(head, query block) two-pass scores; dK/dV accumulate into per-thread `[T, DKV]` partials (GQA query heads sharing a KV head sum) and reduce in fixed tid order; per-head inverse RoPE. Parallel when `T >= 64` and `T*T*dh*HQ >= 2,000,000`. Executes 7·T(T+1)/2·DQ MACs per layer fwd+bwd when causal (6·…·DQ standard stored-P) |
| `flash_attn_decode(q_t, k_t, v_t, kcache, vcache, pos [, period [, scale [, hq]]])` | `[1, DQ]` (same shape as `q_t`) | v1.1.0 single-token streaming KV decode (inference-only, not allowed in `@grad`). `q_t:[1, DQ]`, `k_t,v_t:[1, DKV]`, `kcache,vcache:[CAP, DKV]` (identical shapes, in/out), `pos: i32` (`0 <= pos < CAP`), `period: i32` (`<= 0` → `CAP`), `scale: f32` (`<= 0` → `1/sqrt(dh)`), `hq` literal as above (`HQ % HKV == 0`, `dh` even). One call rotates `q_t`/`k_t` per head at absolute position `pos`, stores rotated K and raw V into `kcache[pos]`/`vcache[pos]`, then computes causal attention of the single query over cache rows `0..pos` (softmax over `pos+1` keys per query head). Cost `O(pos·HQ·dh)` per token; no `[T,T]` recompute. Cache footprint `2·CAP·HKV·dh·4` B (reported by `--print-mem-plan` with the MHA-equivalent saving) |

#### v1.2.0 builtins (INT8 quantized KV decode, fused top-k / argmax)

| Signature (informal) | Result | Notes |
|---|---|---|
| `flash_attn_decode_i8(q_t, k_t, v_t, kcache, vcache, pos [, period [, scale [, hq]]])` | `[1, DQ]` (same shape as `q_t`) | v1.2.0 INT8 quantized streaming KV decode (inference-only, not allowed in `@grad`). Same argument contract as `flash_attn_decode` except: `kcache, vcache : [CAP, DKV/4 + HKV]` f32 (identical shapes, in/out), requires `DKV % 4 == 0`; each row's bytes `[0, DKV)` hold `DKV` signed int8 codes packed 4 per f32 word (little-endian: byte `b` = component `b`) and the `HKV` floats at word offset `DKV/4` are per-(row, kv-head) dequant scales. Per (row, head): `scale = amax/127`, `code = clamp(round_half_away(x/scale), -127, 127)` (`kerna_q8_round`, same rule as the W8A8 weight quantizer). One call rotates `q_t`/`k_t`, appends quantized K (post-RoPE) and V at row `pos`, then attends over rows `0..pos` with on-the-fly in-register dequantization (`dh=16`: 16-wide product + in-register V accumulator; `dh=8`: 256-bit product + 256-bit accumulator; scalar fallback). Cache bytes `2·CAP·(DKV + 4·HKV)` = 2.67× (dh=8) / 3.20× (dh=16) smaller than the f32 GQA cache; measured error vs f32 (T≤64 random fixtures): max abs 1.39e-03 / 1.52e-03, MAE 1.65e-04 / 1.88e-04, rel L2 0.351% / 0.325% (`tests/test_v12_parity.py`) |
| `top_k_idx(x, k)` | `[rows, k]` f32 | v1.2.0 fused top-k partial select on rank-2 logits `[rows, vocab]`. `k` is a **positive integer literal** (`1 <= k <= 128`, `k <= vocab`). Returns per row the `k` largest entries' column indices in descending logit order; ties keep the smaller index first (stable, same as `argsort(stable=True)`). Implementation: sorted top-k threshold array + 64-wide AVX-512 block scan that skips a block when its vector max `<=` the k-th largest logit (llama.cpp b13735 pattern); `KERNA_SIMD=scalar` runs the plain O(V·k) insertion scan. NaN entries never enter the candidate set |
| `argmax(x)` | `i32` | v1.2.0 flattened row-major index of the first maximum over all `rows*cols` elements (AVX-512 max + first-equal mask, scalar fallback for `< 16` elements; NaN entries skipped, `-1` if every entry is NaN) |

#### v1.3.0 builtins (mixed-precision GALA-style KV decode: INT8 base + INT4 stage)

| Signature (informal) | Result | Notes |
|---|---|---|
| `flash_attn_decode_gala_i84(q_t, k_t, v_t, kcache, vcache, pos [, period [, scale [, hq [, pos_dims]]]])` | `[1, DQ]` (same shape as `q_t`) | v1.3.0 mixed-precision streaming KV decode (inference-only, rejected inside `@grad`). Same argument contract as `flash_attn_decode_i8` except the two caches have **different row widths** and an optional `pos_dims` literal: `kcache : [CAP, ROW_WK]`, `vcache : [CAP, ROW_WV]` f32 with `ROW_WK = DKV/4 + ceil(HKV*(dh−pos_dims)/8) + HKV + (HKV if HKV*(dh−pos_dims) > 0 else 0)` and `ROW_WV = DKV/4 + ceil(HKV*dh/8) + 2*HKV`; `DKV % 4 == 0`, `dh` even, `0 <= pos_dims <= dh` even literal (default `(dh/4) & ~1` → dh=16: 4, dh=8: 2). Row layout (f32 words): `[0, DKV/4)` base INT8 codes (4 per word, byte `b` = component `b`, head-major `h*DH + d`); `[DKV/4, DKV/4+SW)` stage INT4 residual nibbles (8 per word, nibble `n` → byte `n/2`, low nibble if `n` even else high nibble, 4-bit two's complement in `[-7, 7]`); then `HKV` base scales (f32); then `HKV` stage scales (f32, present when content dims > 0). Per (row, kv head): `s8 = amax(x)/127`, `c = clamp(round_half_away(x/s8), -127, 127)`, `base = c*s8`; on the per-head content dims `r = x − base`, `s4 = amax(r)/7`, `w = clamp(round_half_away(r/s4), -7, 7)`, `stage = w*s4`; `recon[d] = base[d] + stage[d]` (content) / `base[d]` (positional). **Key** content dims are `[0, dh − pos_dims)` per head (the last `pos_dims` dims are the slowest-rotating RoPE pair(s) and stay at base INT8 only — the positional key component never drops below 8 bits); **value** content dims are all `dh` dims (no RoPE positional part). One call rotates `q_t`/`k_t`, appends the quantized key (post-RoPE) at `kcache[pos]` and value at `vcache[pos]`, then attends over rows `0..pos` with on-the-fly reconstruction in registers (dh=16: 16-wide base + masked 16-wide stage from an SSE nibble unpack; dh=8: 256-bit; scalar fallback). Measured error vs f32 flash (T≤64 random fixtures, PyTorch reference of the same rule agrees to 7.66e-06 over 57 metrics): uniform dh=16 max abs 1.01e-04 / MAE 9.96e-06 / rel L2 0.0220% (INT8: 1.39e-03 / 1.65e-04 / 0.3514%); uniform dh=8 max abs 9.27e-05 / rel L2 0.0193% (INT8: 1.52e-03 / 0.3254%); outlier-10× dh=16 max abs 1.84e-03 / rel L2 0.0664% (INT8: 1.25e-02 / 0.8126%). Cache bytes: dh=16 GQA 4:2 7,936 B (124 B/tok) = 2.06× smaller than f32 GQA 16,384 B, −75.8% vs MHA 32,768 B, 1.55× **larger** than the v1.2 INT8 cache 5,120 B (the 4-bit stage + its per-head f32 scale cost 0.55 B/elem at dh=16); dh=8 GQA 8:2 2,560 B (80 B/tok) = 1.60× vs f32, 1.67× larger than INT8 1,536 B. Per-token decode latency (same binary, 1T, net of token copy): 0.999 vs 0.640 µs/tok f32 vs 0.673 INT8 (dh=16), 0.887 vs 0.656 f32 vs 0.615 INT8 (dh=8) — +56% / +35% vs f32 for the nibble unpack + second FMA. `--print-mem-plan` report line: `mixed 8b/4b KV cache N B (K row a + V row b words) vs f32 GQA ... (x smaller) vs MHA-equivalent ... -> -p%; vs INT8 (v1.2) ... -> yx larger (4-bit residual stage on n key / m value content dims); B/tok ...` |

#### v1.4.0 builtins (parallel top-k/argmax tournament, deterministic sampling chain, TreeStack GDN tree verification)

| Signature (informal) | Result | Notes |
|---|---|---|
| `sample_topk_topp(x, k, top_p, temp, seed)` | `[rows]` f32 | v1.4.0 deterministic inference-only sampling chain (rejected inside `@grad`). `x:[rows, vocab]` logits; `k` positive integer literal `<= 128` and `<= vocab`; `top_p` f32 in `(0, 1]`; `temp` f32 `> 0`; `seed` i32 (runtime `kerna_fatal` on invalid temp/top_p). Per row: (1) stable top-k candidates (`logit desc`, tie smaller index first) via the same single-thread/parallel tournament as `top_k_idx`; (2) `w_i = expf((logit_i − logit_0)/temp)` in float, accumulated in double; (3) nucleus prefix = smallest `m` with `sum_{i<m} w_i >= top_p * sum_all w` (1..k); (4) `u = (splitmix64_next(seed ^ row*0x9E3779B97F4A7C15) >> 11) / 2^53`, `thr = u * sum_{i<m} w_i`, pick first `i` with `cumsum > thr` (else last kept). Output is the token id as f32 (no int tensor type) |
| `gdn_verify_tree(q, k, v, wb, wa, parents, state0)` | `[N, H*D]` | v1.4.0 TreeStack-style snapshot-free GDN tree verification (inference-only). `q,k,v:[N, H*dh]` (identical), `wb,wa:[N, H]` (identical), `parents:[N]` f32 integers (`parents[i] < i`, −1 = root attached to `state0`), `state0:[H, dh*dh]` flattened per-head state `S[i*dh+j]` (zeros = fresh prefix). Per node/head the GDN delta-rule step, L2 norms, q scale `1/sqrt(dh)` and per-head RMSNorm output are identical to `gdn_scan` (dh=16 AVX-512 op order + scalar fallback). Traversal keeps ONE working state and a minimal snapshot stack: children sorted ascending Ershov/Sethi-Ullman demand, largest-demand child last (Ershov-Last); a snapshot is saved only for non-last children and its slot reused after each restored subtree, so peak live saved slots = `E(tree) − 1` (0 for a chain, 4 / 5 / 6 / 7 for perfect binary trees N=31/63/127/255). Restores are exact snapshot copies (no inverse-update error), single-threaded, heap scratch `(1+slots)*H*dh*dh*4` B grown once (not in `arena_peak()`) |
| `gdn_tree_slots(parents)` | `i32` | v1.4.0 peak live snapshot slot count `E0 − 1` for a `parents` rank-1 tensor (histogram/sort-free O(N·deg) plan build; validates integer parents in `[-1, i-1]` at runtime). A 31-node perfect binary tree returns 4 (5 live states incl. the working state vs 31 naive per-node clones = 6.2×), 127 nodes returns 6 (7 states vs 127 = 18.1×), 255 nodes returns 7 (8 vs 255 = 31.9×) |

#### v1.5.0 GALA additions (packed f16 scale option, dh=32/64 AVX-512 chunk kernels)

| Signature (informal) | Result | Notes |
|---|---|---|
| `flash_attn_decode_gala_i84(q_t, k_t, v_t, kcache, vcache, pos [, period [, scale [, hq [, pos_dims [, scale_f16]]]]])` | `[1, DQ]` (same shape as `q_t`) | v1.5.0 extends the v1.3.0 builtin with an optional 11th **integer literal** `scale_f16` in `{0, 1}` (default `0` = the v1.3.0 f32-scale layout described above, byte-for-byte unchanged). **`scale_f16=1`**: per (row, kv head) one f32 word holds two IEEE binary16 values — low 16 bits base scale `s8`, high 16 bits stage scale `s4` (0 when `pos_dims = dh`, no key stage). `ROW_WK = DKV/4 + ceil(HKV*(dh−pos_dims)/8) + HKV`, `ROW_WV = DKV/4 + ceil(HKV*dh/8) + HKV`. Software f32↔f16 conversion is round-to-nearest-even (normal fast path; subnormal/Inf/NaN slow path; binary16 overflow saturates the scale to 65,504; no F16C intrinsic, so scalar and AVX-512 paths are bit-identical). The scale is **round-tripped through binary16 before quantizing** (`s8 = f16(amax/127)`, codes/residual computed against the stored scale; same for `s4`), so the decoder reads the exact scale the encoder used. AVX-512 fast path: general **16-dim chunks** for any `dh` multiple of 16 up to 256 (dh=16/32/64 = 1/2/4 chunks per head, base 16-int8 × s8 + masked 16-nibble stage × s4; value fully staged), `dh=8` 256-bit path, scalar fallback otherwise. `--print-mem-plan` prints a separate `scale_f16=1` line: `mixed 8b/4b KV cache (packed f16 scales) N B (K row a + V row b words; 1 base+stage f16 scale word per head) ... vs f32-scale gala M B -> x smaller (Y B/tok saved)`. Inference-only (`@grad` rejects it at build time, incl. the 11-arg form). Measured (PyTorch reference of the exact rules incl. `torch.float16` RNE cast, 143/143 parity, max abs diff 1.91e-05): rel L2 dh=16 **2.63e-4** / dh=32 **2.47e-4** / dh=64 **2.71e-4** / dh=8 **2.10e-4** (vs f32-scale 2.20e-4 / 2.44e-4 / 2.74e-4 / 1.93e-4 and INT8 3.51e-3 / 3.36e-3 / 3.63e-3 / 3.25e-3); cache **108 / 200 / 384 / 64 B/tok** (f32-scale 124 / 216 / 400 / 80; f16 saves 16 B/tok at hkv=2, 8 B/tok with no key stage); decode latency **1.10–1.23×** f32-scale GALA (1.10× dh=64, 1.20× dh=32, 1.23× dh=8/16) and 1.9–2.5× f32; underflow when `s8 = amax/127 < 2^-25` (input amplitude ~1e-6): rel L2 7.7% vs 0.021% f32-scale |
| `examples/kerna_infer_v15_pipeline.krn` | executable example | v1.5.0 integration pipeline in one arena: GDN_3to1_flash prefill (3×`gdn_scan` + 1×`flash_attn_rope`, D=64, T0=8) → `sample_topk_topp` (S0=32) → GALA f16 KV cache warm through `flash_attn_decode_gala_i84(..., pos_dims=4, scale_f16=1)` at pos 0..7 (1,728 B cache, cross-checked vs f32 flash) → 6-token draft chain verified by 3×`gdn_verify_tree` (chain, 0 slots, equals `gdn_scan` 0.0) → chain decoded at pos 8..13 through the GALA f16 cache → `sample_topk_topp` (GEN=[17,1,1,19,2,3]). `arena_peak()` 904,384 B == `--print-mem-plan` peak, `arena_cap()` 1,048,576 B == auto plan |

#### v1.6.0 additions (F16C conversion, E8M0 scales, long-row multi-block softmax)

| Signature (informal) | Result | Notes |
|---|---|---|
| `flash_attn_decode_gala_i84(q_t, k_t, v_t, kcache, vcache, pos [, period [, scale [, hq [, pos_dims [, scale_f16]]]]])` | `[1, DQ]` | v1.6.0 extends the 11th literal `scale_f16` to `{0, 1, 2}` (0 = v1.3.0 f32 scales, 1 = v1.5.0 packed IEEE binary16 scales, **2 = packed 8-bit E8M0 exponent-only scales**). Format 1 now converts f16↔f32 with the F16C hardware instructions `_cvtss_sh` / `_cvtsh_ss` when compiled with F16C (`-march=native` / `-mf16c`), software fallback (bit-identical on all finite/Inf values) and `KERNA_F16C=0|scalar|off` runtime switch; the decision is hoisted to one `int hw` per decode call. Format 2 stores one **byte** per base/stage scale: `e = E + (mantissa != 0)` of `amax/127` (f32 biased exponent `E`, ceiling power of two, clamped `[0,254]`; `a = 0` → `e = 0` → `2^-127`), `s = 2^(e−127)`, inverse exact by exponent `254−e`; base scale bytes `[0, HKV)` then stage scale bytes `[HKV, HKV + (NC>0 ? HKV : 0))`, little-endian inside f32 words at `row[DKVW+SW..]`. Row widths `ROW_WK = DKV/4 + ceil(HKV*(dh−pos_dims)/8) + ceil((HKV + (NC>0 ? HKV : 0))/4)`, `ROW_WV = DKV/4 + ceil(HKV*dh/8) + ceil(2*HKV/4)`. Codes/residual use the stored power-of-two scale exactly (base clamp ±127, stage clamp ±7; ceiling choice means no clipping). `--print-mem-plan` prints a `scale_f16=2` line: `mixed 8b/4b KV cache (packed 8-bit E8M0 scales) N B (K row a + V row b words; one-byte exponent-only base+stage scales, range 2^-127..2^127) ... vs f16 gala M B -> x smaller (Y B/tok saved)`. Inference-only (`@grad` rejects all forms). Measured (PyTorch reference of the exact rules, 211/211 parity across E8M0 + F16C f16 + softmax, max 1.91e-05): E8M0 rel L2 dh=16 **5.10e-4** / dh=32 **5.14e-4** / dh=64 **5.88e-4** / dh=8 **4.35e-4** / dh=16 pd=16 **5.37e-4** (f32-scale 2.20e-4 / 2.44e-4 / 2.74e-4 / 1.93e-4 / 2.53e-4; f16 2.63e-4 / 2.47e-4 / 2.71e-4 / 2.10e-4 / 2.88e-4; INT8 3.51e-3 / 3.36e-3 / 3.63e-3 / 3.25e-3); cache **100 / 192 / 376 / 56 / 88 B/tok** (f16 108 / 200 / 384 / 64 / 96; f32-scale 124 / 216 / 400 / 80 / 104); underflow fixture (amp 1e-6) **5.70e-4** vs f16 7.72e-2 vs f32-scale 2.13e-4 vs “clamp f16 to 2^-24” 3.49e-2; decode latency 1T: E8M0 **1.08–1.13×** f32-scale GALA, 0.97–1.07× f16-F16C, 1.65–2.48× f32, 1.68–2.11× INT8; f16 scale_f16=1 with F16C **1.06–1.12×** f32-scale GALA (1.09–1.18× faster than software f16 in the same binary) |
| `softmax(x)` (runtime path, v1.6.0) | same shape | Multi-block long-row path: when a row is long — `rows < pool threads` (usually a single row) and `D >= threshold` — it is split into `nth` contiguous column blocks across the pool: pass 1 per-block max (16-wide AVX-512 max or scalar), spin-then-sleep internal barrier + global max, pass 2 `exp(x−max)` into `out` + per-block double sum (`kerna_exp512` or `expf`), second barrier + global sum, pass 3 normalize the block. Compiled default threshold **16384 columns with AVX-512, 4096 with `KERNA_SIMD=scalar`** (measured crossover on the shared 4-vCPU host), env `KERNA_SOFTMAX_LONG_MIN_D` overrides it (`1` forces the long path; `0`/unset = compiled default); rows ≥ threads keep the existing row-parallel path, small rows and `KERNA_THREADS=1` the single-thread row kernel. Measured min-of-51 (loadavg 0.76–0.86): AVX-512 4T vs 1T D=131072 30.3→9.07 µs (3.34×), D=65536 14.8→5.40 µs (2.74×), D=32768 7.43→3.61 µs (2.06×), D=24576 5.57→2.99 µs (1.86×), D=16384 3.74→2.46 µs (1.52×), D≤12288 default stays single-thread (4T==1T; forced long path: D=1024 6.7× slower, D=4096 2.0× slower than single-thread, D=12288 1.31× faster); scalar path 4T D=4096 1.81×, 32768 2.91×, 131072 3.15×; AVX-512 vs scalar 1T 5.7–6.5× |

#### v1.7.0 additions (INT8 snapshot-stack GDN tree verification)

| Signature (informal) | Result | Notes |
|---|---|---|
| `gdn_verify_tree_i8(q, k, v, wb, wa, parents, state0)` | `[N, H*D]` | v1.7.0 TreeStack GDN tree verification with **per-head symmetric INT8 snapshot slots** (inference-only, rejected inside `@grad`). Same arguments, shape rules, tree plan (`gdn_tree_slots`), traversal (Ershov-Last, non-last children saved/restored) and per-node math as `gdn_verify_tree`; the active working state `W` stays f32 and `state0` is loaded exactly. On SAVE each head's `[dh*dh]` state is quantized: `scale = amax(S_head)/127`, `code = clamp(round_half_away(S/scale), -127, 127)` (`kerna_q8_round`), stored as `H*dh*dh` int8 bytes + `H` f32 scales; on RESTORE `S = code*scale` writes the dequantized state back into `W`. A chain (slots == 0) never snapshots → bit-identical to `gdn_verify_tree` / `gdn_scan` (max abs diff 0.0); a branch restore pays one single int8 round trip (no per-step requantization error accumulation). Heap scratch (grown once, freed in `kerna_ctx_free` via `kerna_v17_cleanup_all`, not in `arena_peak()`): `H*dh*dh*4` B f32 working state + `slots * (H*dh*dh + 4*H)` B. Per-slot ratio `4*dh*dh/(dh*dh+4)` = **3.94× at dh=16** (1,040 vs 4,096 B), 3.76× at dh=8; total `(1+slots)` state **2.48× / 2.64× / 2.77× / 2.88×** smaller at bin31/63/127/255 (chain16 unchanged 4,096 B). Single-threaded; AVX-512 dh=16 step + scalar fallback. Honest A/B vs the f32 tree (H=4, dh=16, D=64; PyTorch/NumPy reference agrees): uniform bin31/63/127/255 rel L2 **0.0041–0.0048** (max abs 0.037–0.088, MAE 0.0023–0.0027); outlier-10× (q,k channel 0 of every head ×10, v channel 3 ×10) rel L2 **0.0090–0.0171** (max abs 0.13–0.63, MAE 0.0037–0.0043); chains 0.0. Latency: **1.14–1.16×** the f32 tree per call on AVX-512 (pack/unpack cost: 7.2 vs 6.2 µs bin31 … 59.3 vs 52.1 µs bin255; 1.06× scalar), still 1.65–1.71× slower than flat `gdn_scan`. |

#### v1.9.0 additions (BF16 activation path + K-axis quantizer study)

| Signature (informal) | Result | Notes |
|---|---|---|
| `matmul_bf16(A, B)` | `[M, N]` | BF16 activation × BF16 weight GEMM with **f32 accumulation**: `C = round_bf16(round_bf16(A) @ round_bf16(B))`. Packed A/B at 2 B/element; 4-row × 64-column tile (4 panels of 16) with 16 zmm accumulators, `_mm512_dpbf16_ps` on 4×4 (a,b) pairs per k-pair and `_mm512_cvtne2ps_pbh` for the bf16-rounded store; cooperative B pack + spin/condvar barrier; heap pack scratch outside `arena_peak()`. On AVX512_BF16 with work ≥ 16,384 MACs the hardware path runs; `KERNA_BF16=0|off|scalar|sw`, no AVX512_BF16, or small work use the software path (B rounded once, f32 FMA rows, bf16-rounded result — the same numeric definition). |
| `add_bf16(a, b)` | same broadcast shape | Residual add in the activation dtype: `round_bf16(round_bf16(a) + round_bf16(b))`; identical to `cast_bf16(add(cast_bf16(a), cast_bf16(b)))` (measured max diff 0.0). Pool-parallel over rows above `KERNA_PAR_MIN_WORK`. |
| `cast_bf16(x)` | same shape (rank 1 or 2) | IEEE round-to-nearest-even f32 → bf16 (top 16 bits of f32; `u += 0x7FFF + ((u>>16)&1)`; NaN quieted). Vectorised with `_mm512_cvtne2ps_pbh`; bit-identical to the software rounder for all finite values (checked on 4 rounding classes + π + the bf16 minimum subnormal 9.1835e-41 vs NumPy and `torch.bfloat16`). |
| `bf16_hw_enabled()` | `i32` | 1 when the AVX512_BF16 path is compiled in and not disabled by `KERNA_BF16`; 0 otherwise. |
| `flash_attn_decode_kaxis(q, k, v, kcache, vcache, kaux, kstage, pos [, period [, scale [, hq [, k_bits [, v_bits [, key_group]]]]]])` | `[1, DQ]` | Streaming single-token decode (same contract as `flash_attn_decode_i8`) with the key/value bit width and the key quantizer geometry as literals (inference-only). `k_bits`, `v_bits` ∈ {8, 4}; `key_group = 0` → per-token symmetric keys (`scale = amax/(2^(b-1)-1)` per (row, kv head), stored in the row's last `HKV` words), `key_group = g > 0` → grouped per-channel affine keys (one scale + zero point per (kv head, channel, group of `g` tokens) in `kaux [ceil(CAP/g), 2*HKV*dh]`, the in-flight group's exact post-RoPE keys staged in `kstage [g, DKV]` and the whole group re-quantized on every append). Values are per-token symmetric always. Cache rows: K `DKV*k_bits/32` words (+`HKV` when `key_group = 0`), V `DKV*v_bits/32 + HKV` words; 4-bit codes need `DKV % 8 == 0`, 8-bit `DKV % 4 == 0`. The grouped arm hoists `q·s` and `Σ q·z` per (query head, group), so its per-row loop is the per-token dot product plus one add. |
| `examples/kerna_v19_bf16_islands.krn` (v1.9.0) | program | Integrated example: BF16 linears (Q/K/V projections, SwiGLU FFN) and `add_bf16` residuals, with F32 islands — GDN gate logits + recurrent state (`gdn_scan`), output projection, head RMSNorm, router logits + `softmax`, RoPE/Q keys — then 14 positions decoded through a K4V8 grouped-per-channel-key cache (`key_group = 8`). `arena_peak()` 153,600 B == plan, `arena_cap()` 1,048,576 B == auto plan; block bf16-vs-f32 rel L2² 9.85e-05, K4V8-grouped decode rel L2² 1.17e-03. |

#### v1.12.0 additions (Per-Head Hybrid GDN int8 + AVX-512 SIMD)

| Signature (informal) | Result | Notes |
|---|---|---|
| `gdn_step_hybrid_i8(q, k, v, wb, wa, Hst, modes, r, pos)` | `[1, D]` | Per-head hybrid int8 GDN token step (inference-only). `q/k/v [1, D]` identical, `wb/wa [1, H]` identical, `D % H == 0`, `H <= 16`, `dh = D/H <= 64`. `modes` non-negative i32 literal with 2 bits per head (`(modes >> 2h) & 3`): **0 = dense_i8** (`ceil(dh*dh/4)+1` words: symmetric int8 state + f16 scale word, `gdn_scan_i8` math), **1 = ReBasis int8 factors rank `r`** (`ceil(dh*r/4) + ceil(r*dh/4) + 1` words, `gdn_step_rebasis_i8` math), **2 = ReBasis rank `r/2`** (`r` even ≥ 2). Mode 3 is rejected. `r` positive integer literal ≤ 64 (`r <= dh` for mode 1; `r/2 <= dh` for mode 2). `Hst [1, Wt]` where `Wt` is the sum of the per-head word counts in head order — heads packed without padding, state bytes = `4*Wt`. `pos` i32 drives `rc = min(pos, rr)` for the ReBasis heads. |
| `gdn_hybrid_i8_dense(Hst, modes, r, dh, H)` | `[H, dh*dh]` | Materialise the hybrid state: dense heads dequantised; ReBasis heads dequantised, MGS-QR re-orthonormalised (R absorbed into M), reconstructed `Q·M`. Literals `modes/r/dh/H` must describe the same layout as `Hst [1, Wt]`. Inference-only. |
| `tests/test_v112_ops.krn`, `tests/test_v112_parity.py`, `benchmarks/v112_hybrid.krn`, `harness/bench_v112_hybrid.py` (v1.12.0) | tests / bench | 18/18 checks (37 keys): MIX α 0.5/0.5/0.5/0.95 (dh16 H4, T=64) uniform r4 8.49e-2 rel L2² (long 0.329) → hybrid modes=21 1.24e-3 (short 1.54e-3, long 3.88e-4) at 656 B/seq, ladder modes=22 8.17e-3 at 592 B, dense i8 1.25e-4 at 1,040 B; hybrid short heads `MAXDIFF 0` vs `gdn_step_rebasis_i8`, long head 0 vs `gdn_scan_i8`, all-r4 modes=85 0 vs `gdn_step_rebasis_i8`; state rel Frob² 1.90e-3 (ladder 8.56e-3); D32 hybrid modes=1 1,288 B rel 6.71e-4 (uniform r4 0.160); scalar-vs-SIMD max norm diff 6.98e-7, hybrid sums bit-identical, 1T==4T, NO_PTHREAD 0.0; SIMD **12.38→3.74 µs/step (3.31×)** dh16 r4 i8, 9.51→5.32 (1.79×) dh32, hybrid 9.85→3.81 (2.59×) / 6.54→5.55 (1.18×), `gdn_scan_i8` 1.90→0.39 (4.87×) / 3.40→0.88 (3.88×); parity 72/72. |

#### v1.19.0 additions (transposed-carry wide-head `gdn2_scan` backward + `kerna_kv_block_hash`)

| Signature (informal) | Result | Notes |
|---|---|---|
| `kerna_gdn2_grad_head{32,48,64}_avx512` (v1.19.0, column-major rewrite of the v1.18.0 kernels) | `dq, dk, dv, deb, dww, dwd` `[T, D]` accumulated (`+=`) | Same contract / dispatch as v1.18.0 (dh=16 → v1.17.0 kernel, dh=32/48/64 → wide kernels, other dh ≤ 64 → scalar). State stored **column-major**: a state column is W=dh/16 zmm over i blocks (`carry[DH*W]` stack); fused single-pass column-major forward recompute (per column: `A_j`, `pred_j`, `oa_j` via paired `kerna_red2_512`, `err_j`, `o_j`, `S_t[:,j]` → unchanged `Sstore` heap scratch `T·(dh²+2dh+1)` f32/head); column-major reverse sweep (pass DA: `dq̂`, `dk̂`, `derr_j = ⟨k̂, carry_j⟩ + (q̂·k̂) do_j` with dh/2 paired reductions per token; pass B: `dS`, `da`, `dbk`, `carry`); vectorised per-channel epilogue. Zero extra arena bytes. |
| `kerna_kv_block_hash(const int32_t *tokens, int n, int lookahead_tokens) -> uint64_t` (v1.19.0, pure C11) | 64-bit deterministic block key | Block `tokens[0..n-1]` + speculative lookahead window `tokens[n..n+lookahead-1]`; window length and window tokens domain-separated (FNV-1a seed → `kerna_splitmix64` per slot with position + window marker). Caller provides `n + lookahead_tokens` tokens; negative n/lookahead clamp to 0. lookahead=0 vs 1 keys differ at every block boundary (no cross-convention aliasing; hit rate 0% explicitly). |
| `tests/test_v119_ops.krn`, `tests/test_v119_kvhash.c`, `benchmarks/v119_gdn2_grad_wide.krn`, `harness/bench_v119.py` (v1.19.0) | tests / bench | `test_v119_ops.krn` 54 keys: dh=32 T=2/7, dh=48 T=5, dh=64 T=6, dh=64 T=1 (`Sprev==NULL`), T=256 dh=32 pool; scalar vs AVX max rel **3.11e-6** (`V119_W32_T2_DK_SUM`), 1T vs 4T **0.0**, `KERNA_GDN2_CHUNK=3` **0.0**, `KERNA_NO_PTHREAD` **0.0**; `arena_peak()` 1,048,704 B == plan, `arena_cap()` 1,114,304 B == auto plan. `test_v119_kvhash.c` 29/29 checks (determinism, 4/4 boundary divergence, 0 aliases, 4/4 matching-convention hits, 0/4 mismatched hits, rejected-draft miss, streaming, 4096-block collision sanity). Bench (paired: same .krn built against v1.19.0 runtime and git tag `v1.18.0` runtime, 1T, 15 trials, clean-pair median, loadavg 1.37, D=64 H=64/dh, dh=48 D=48 H=1): `@grad` call **dh=32 ×1.316/1.291/1.272**, **dh=48 ×1.291/1.266/1.207**, **dh=64 ×1.230/1.215/1.182** (T=32/64/128; v1.19 µs 20.95/43.58/92.74, 19.00/38.67/91.21, 30.45/62.31/149.77 vs v1.18 26.92/55.10/115.32, 24.12/48.48/110.15, 37.16/77.32/172.10); `bwd~` est ×1.18–1.40; fwd control clean 0.989–1.017; dh=16 control 1.000–1.032; checksums 0.0; kernel-only microbench ×1.33–1.45. Rejected: fused single-loop backward (1.02–1.10× slower), row-major+mirror forward (1.07–1.14× slower). |
| `tests/run_tests.py` verify-grad section (v1.19.0; 24 fixtures since v1.35.0) | test infra | The 24 verify-grad fixtures (v1.30.0 adds `examples/bseg_auto_tieback.krn`; v1.31.0 adds `examples/stack_slice_layernorm.krn`; v1.35.0 adds `tests/grad_ops_v135.krn`; 79 `@grad` fns) build/run concurrently (`ThreadPoolExecutor`, bounded by `--threads`), reported in the original order; the suite adds sections **[43/43]** and **[44/44]**, v1.32.0 adds **[45/45]** (B1 outlined N=24 loop + B2 allow verify-grad, B2/B3 compile-time negatives, B3 real-data I/O roundtrip + training + 3 runtime guards; 25 verify-grad fixtures / 75 `@grad` fns in total), and v1.33.0 adds **[46/46]** (GDN underflow bound guard C test `test_v133_gdn_guard.c` + arena probe `test_v133_arena.krn`). |

#### v1.42.0 additions (BTc-SSM `kerna_btc_ssm_*`, `runtime/kerna_btc_ssm.h`, included by `runtime/kerna.h`; constant-LUT hygiene in `runtime/kerna_lut_mm.h`; `tests/run_tests.py` section 55)

| API / symbol (v1.42.0) | kind | Behaviour |
|---|---|---|
| `kerna_btc_ssm` (`s, D, owns, magic`) | runtime struct | `int32_t *s` = D Q12 channel states (heap or caller buffer), `magic` guard (`KERNA_BTC_MAGIC 0x42544353`) |
| `KERNA_BTC_ONE` / `KERNA_BTC_SHIFT_MIN/MAX` / `KERNA_BTC_N_SCALES` | constants | 1.0 in Q12 = 4096; shift range [2..6]; 5 scales |
| `kerna_btc_state_bytes(D)` | inline helper | `4*D` bytes (0 for D ≤ 0); D=4096 → **16,384 B (16 KiB)** |
| `kerna_btc_channel_shift(d, D)` / `kerna_btc_group_bounds(g, D, &lo, &hi)` | inline helpers | multiscale bank `shift(d) = 2 + floor(5d/D)`; contiguous group range `[ceil(gD/5), ceil((g+1)D/5))` |
| `kerna_btc_ssm_init(st, D)` / `_init_buf(st, state, D)` / `_free(st)` | runtime API | heap calloc / caller `int32[D]` / free + zero struct (UAF guard, double-free safe); heap/caller buffers only → arena Δ 0 |
| `kerna_btc_ssm_reset(st)` | runtime API | zero the Q12 state |
| `kerna_btc_ssm_step(st, x)` | runtime API | multiscale bank step; `x` int8 polarity (`x >= 0` → +1, `x < 0` → −1) → ±4096 |
| `kerna_btc_ssm_step_shift(st, x, shift)` | runtime API | uniform shift `shift ∈ [2..6]`; out of range → −1 (state unchanged) |
| `kerna_btc_ssm_step_bits(st, bits)` / `_step_shift_bits(st, bits, shift)` | runtime API | packed 1-bit polarity input (bit d of `bits[d>>3]`, 1 → +1, 0 → −1; scalar) |
| `kerna_btc_ssm_step_pool(ctx, st, x)` | runtime API | channel split over `ctx->pool` (gate `D >= kerna_par_min_work()`), bit-identical to 1T |
| `kerna_btc_simd_path()` | runtime API | 0 scalar / 2 AVX2 / 512 AVX-512 (respects `KERNA_SIMD=scalar`) |
| `kerna_btc_kernel_x_{scalar,avx2_s2..s6,avx512_s2..s6}` / `kerna_btc_kernel_bits_scalar` | runtime kernels | inner step: **0 multiply / 0 float / no data-dependent branch** (asm-checked); AVX-512 immediate `vpsrad` + masked tail |
| `g_digits` / `g_u32` / `g_w32` / `g_idxu` / `g_idxw` / `g_i2_lut` | const tables | `static const` `.rodata` compile-time initializers (bit-identical to the old runtime builder); `lut_mm_init()` / `i2_lut_init()` no-op shims |
| `tests/test_v142_btc_ssm.c` | C test | 186 checks: reference 0/435,358 bad, SIMD==scalar 0 diffs, 16,384-step bias audit RNE −0.000122 vs trunc +0.002905 (23.91×), cos 0.999999997, D=4096 state 16,384 B, canary ok, 4T==1T 0 diffs, arena Δ 0, throughput 0.174 µs/step, LUT parity/hygiene |
| `research/reports/R52_Beyond_CED_CSA2_RL_2027-01-02.md` | report | sanitized R52 (Beyond CED · Beyond CSA2 · Beyond RL); R29–R52 complete |
| `run_tests.py` section **[55/55]** | suite 55/55 | compile-fail 61/61; `compiler/__init__.py` 1.42.0 |

#### v1.49.0 additions (BLT cue-aware byte patcher helper `runtime/kerna_cue_patch.h`; RowNorm LM-head helper `runtime/kerna_rownorm.h`; `tests/run_tests.py` section 62)

| API / symbol (v1.49.0) | kind | Behaviour |
|---|---|---|
| `kerna_cue_class[256]` / `kerna_cue_table[19][19]` / `kerna_cue_entropy[19][19]` | .rodata tables | static const tables fitted on the R66 Part 1b corpus (seed 51000, 3,000 lines): byte → 19 classes (0..16 = `"0123456789+-=$:; "`, 17 other, 18 BOS); cue P(value start | 2-byte ctx) (top `=$` 0.999837); next-byte trigram entropy (-1 = unseen → default log2(17)) |
| `kerna_cue_version()` / `kerna_cue_classify(b)` / `kerna_cue_entropy_default()` / `kerna_cue_budget(len, frac)` | API | version 14900; class 0..18; default entropy 4.087463; round-half-up budget clamp [1,len] (32 @ 10 % → 3) |
| `kerna_cue_score_at(bytes, len, t, mode)` | API | modes `KERNA_CUE_MODE_CUE` (cue + 1e-6·H tie-break), `_ENTROPY` (H threshold fallback), `_MARKER` (1 after `=`/`$` + digit); context = (class(x[t-2]), class(x[t-1])) BOS-padded |
| `kerna_cue_valid_len(line, line_len)` | API | valid span = through last `;` else trailing NUL/space trimmed (min 1) |
| `kerna_cue_scratch_floats(line_len)` / `kerna_cue_pool_scratch_floats(line_len, n_threads)` | API | caller scratch floats (line_len; ×workers for pool), zero heap, arena Δ 0 |
| `kerna_cue_line_starts(bytes, len, mode, budget, out, out_cap, scratch)` | API | pos 0 always start; top budget−1 scores among 1..len−1 (ties smaller t); sorted ascending; returns n (≥1) or −1 invalid / −2 out_cap |
| `kerna_cue_plan_fixed(buf, n_lines, line_len, mode, budget, out, out_cap, scratch, stats)` | API | fixed-stride batch plan → global offsets `line*line_len + t`; stats lines/starts/budget/capped/max_line_len; −2 without writes |
| `kerna_cue_plan_fixed_pool(ctx, …)` | API | lines split across ctx->pool, one worker per line, serial prefix index → 4T == 1T identical offsets (0/3,600) |
| `kerna_rownorm_version()` / `kerna_rownorm_scratch_floats(rows, cols)` / `kerna_rownorm_simd_path()` | API | version 14900; scratch = cols + rows floats; simd path 0 scalar / 2 AVX2 / 512 AVX-512 via dispatch arch + kerna_simd_enabled() |
| `kerna_rownorm_prn_f32(G, rows, cols, out, scratch)` / `_pool(ctx, …)` | API | out = PRN(G) = P RN(P G): row-centre, row-normalise (0 if norm ≤ 1e-8), row-centre; 4T pool == 1T bit-exact |
| `kerna_rownorm_apply_f32(W, G, rows, cols, eta, lr, wd, applied, scratch)` / `_apply_pool(ctx, …)` | API | applied = (eta/2)·PRN(G) with D(applied) ≤ eta; W ← W·(1 − lr·wd) − applied |
| `kerna_rownorm_row_diameter(S, rows, cols)` / `kerna_rownorm_hilbert_rms(S, rows, cols, H, n_hidden)` / `kerna_rownorm_row_mean_max(S, rows, cols)` | API | R66 geometry metrics: D(S)=max‖s_i−s_j‖₂; sqrt(mean_k (max_i(S h_k)_i − min_i(S h_k)_i)²); max column |row mean| |
| `kerna_rownorm_flops(rows, cols)` | API | analytic O(V·d): 8·V·d + 2·d + V (32×48 = 12,416; 64×64 = 32,960) |
| `tests/test_v149_cue_rownorm.c` | C test | 111 checks (`-O2 -ffp-contract=off`): cue tables/classes/budget, exact R66 coverage (754/1200, 375/796, 379/404 vs entropy 0/1200 ctrl 218/1200; marker 800), budget cap/guards/replay/mixed stream, 4T==1T cue plan 0/3,600, arena Δ 0; RowNorm fp64 parity 7.57e-8 (8 fixtures / 11,183 elems), PRN geometry (D(PRN) 1.8425, D(S)/η 0.9213), AVX-512==AVX2==scalar 0/13,561 bit diffs, 4T pool==1T 0/11,329, Hilbert/diameter metrics, apply semantics, FLOPs 12,416/32,960, paired bench 0.39–0.43 vs 2.69–2.90 µs (6.7–7.0×, 15/15, parity 0) |
| `research/reports/R66_Untapped_3Axes_Lare_BLT_RowNorm_DualMTP_BHyT_2027-01-02.md`, `R66_overlap_matrix_2027-01-02.md` | reports | sanitized R66 (Lare REJECT · BLT cue patching ADOPT 4/4 · RowNorm LM head ADOPT 6.56×↓ diameter / 3.16×↓ Hilbert · Dual-MTP TIE/REJECT · BHyT CONDITIONAL / DyT REJECT); R29–R66 complete |
| `run_tests.py` section **[62/62]** | suite 62/62 | compile-fail 61/61; `compiler/__init__.py` 1.49.0 |

#### v1.48.0 additions (Muon NS5 helper `runtime/kerna_muon.h`; 2DSD shared-KV helper `runtime/kerna_2dsd_kv.h`; `tests/run_tests.py` section 61)

| API / symbol (v1.48.0) | kind | Behaviour |
|---|---|---|
| `kerna_muon_ns5_coef[3]` / `kerna_muon_ns5_scratch_floats(m,n)` / `kerna_muon_version()` | .rodata table / API | NS5 coefficients a=3.4445 b=−4.7750 c=2.0315 (12 B static const in `.rodata`); scratch floats = 3·p·q + 2·p·p (p=min, q=max; 64×64 20,480; 32×64 8,192; invalid → 0); version 14800 |
| `kerna_muon_ns5_f32(X,m,n,scratch)` | runtime API | in-place R65 quintic NS5: normalise `X/(‖X‖_F+1e-7)`, transpose to p×q when m>n, 5 × {A=XX^T; B=bA+c(AA); X=aX+BX}, transpose back; 0 ok / −1 invalid; zero heap, arena Δ 0 |
| `kerna_muon_ns5_pool(ctx,X,m,n,scratch)` / `kerna_muon_simd_path()` | runtime API | each stage splits output rows over ctx->pool → 4T == 1T bit-exact (tiny work < kerna_par_min_work falls back to 1T); simd path 0 scalar / 2 AVX2 / 512 AVX-512 via kerna_dispatch_arch + kerna_simd_enabled() |
| AVX-512 / AVX2 column-lane kernels (`kerna_muon_gram_rows_*`, `_bquad_rows_*`, `_bx_rows_*`) | internal kernels | vectorise across output j (16/8 lanes), each lane accumulates k ascending from 0.0f with separate rounded mul+add (no FMA), scalar tail; bit-identical to scalar (30,736 elems 0 diff, checksum `4ea551870590ba6b`) |
| `kerna_muon_fro_norm(M,count)` / `kerna_muon_shrink_ratio(wd,W,U,count)` | runtime API | ‖M‖_F in double; R65 per-update shrinkage ratio r = wd·‖W‖_F/(‖U‖_F+1e-30) (lr cancels; wd≤0 → 0) |
| `kerna_muon_wd_for_shrink(target,W,U,count)` / `kerna_muon_wd_refine(wd,r_measured,r_target)` | runtime API | wd = target·‖U‖_F/‖W‖_F for the current snapshot; calibration refinement step wd·r_target/r_measured (R65: 0.0191597 @ 0.0254351 → 0.0254263) |
| `kerna_muon_ns5_flops(m,n,steps)` | runtime API | R65 analytic 2×MAC: steps·2·(2·min²·max + min³); 64×64 5 steps = 7,864,320; 12 matrices / 2048 tokens = 46,080 |
| `kerna_2dsd_cache_t` + `kerna_2dsd_init(c,cap,d,k_loops,mem,bytes)` / `reset(c)` / `cache_bytes(cap,d)` / `separate_bytes(cap,d,K)` / `saved_ratio(K)` / `saved_bytes(cap,d,K)` | runtime struct / API | ONE shared fp16 K/V cache (K and V [cap][d] uint16 rows, 4·d B/token, total cap·d·4 B) backing all K≥2 looped passes; invalid → −1 / 0; saved ratio (K−1)/K = 0.75 at K=4 |
| `kerna_2dsd_prefill(c,k,v,n)` / `kerna_2dsd_stage_drafts(c,k,v,gamma)` / `kerna_2dsd_put_kv(c,pos,count,k,v)` | runtime API | append committed KV; stage gamma draft KV rows at [T, T+gamma) of the SAME buffer (no per-pass/draft buffer; gamma ≤ 64; staged must be 0); absolute-slot write helper |
| `kerna_2dsd_plan_t` + `kerna_2dsd_plan_greedy(committed,gamma,prev_argmax,drafts,verify_argmax,plan)` | runtime struct / API | deterministic greedy speculative plan: accepted prefix, mismatch_at, correction token, n_commit, commit_from/to, rollback_from/to, n_rollback, correction_pos, needs_deep_step, next_argmax |
| `kerna_2dsd_commit_plan(c,plan,k_corr,v_corr)` / `kerna_2dsd_get_stats(c,stats)` / `kerna_2dsd_accept_rate(c)` / `kerna_2dsd_policy_name()` | runtime API | apply plan in place: accepted draft KV kept, correction slot overwritten with correction token KV, staged tail discarded by index, committed advances; counters rounds/draft_tokens/accepted/corrections/rollback_tokens/commits; policy "shared-final-pass-kv"; version 14800 |
| `kerna_2dsd_f32_to_f16(f)` / `kerna_2dsd_f16_to_f32(h)` | runtime API | IEEE binary16 round-to-nearest-even / exact decode |
| `tests/test_v148_muon_2dsd.c` | C test | 85 checks (`-O2 -ffp-contract=off`): Muon tables/guards, 10 fixtures vs fp64 ref (rel 3.26e-6) + fp64 orthogonality (rms 0.136 / max 0.470), AVX-512==AVX2==scalar 0/30,736 bit diffs, 4T pool==1T 0/29,776, arena Δ 0, canary, wd_scale (rel 1.9e-8) + FLOPs 7,864,320, paired bench 105.3 vs 1,308.9 µs (12.4×, 15/15, parity 0); 2DSD bytes == R64 (264,192 vs 1,056,768 B at L=2048, ratio 0.75, stage +512 B), 4 exact plan cases + guards, 100 % greedy parity 192/192 tokens across L=32..2048 (accept 0.5461, 39 corrections, 99 rollbacks, replay identical), arena Δ 0, canary |
| `research/reports/R64_SDA_LinQuant_2DSD_WitnessPlay_2027-01-02.md`, `R64_overlap_matrix_2027-01-02.md`, `R65_Beyond_Muon_Optimizers_KL_GaNSZO_2027-01-02.md`, `R65_overlap_matrix_2027-01-02.md` | reports | sanitized R64 (SDA group-16 decay gate · LinQuant invariance REJECT · 2DSD shared-KV CONDITIONAL ADOPT · WitnessPlay ADOPT), R65 (Beyond-Muon 1:1 bake-off · KL distillation negative not reproduced · GaNsZO REJECT_WORST_REGRESS); R29–R65 complete |
| `run_tests.py` section **[61/61]** | suite 61/61 | compile-fail 61/61; `compiler/__init__.py` 1.48.0 |

#### v1.47.0 additions (SD-KV helper `runtime/kerna_sdkv.h`; expert cache helper `runtime/kerna_expert_cache.h`; `tests/run_tests.py` section 60)

| API / symbol (v1.47.0) | kind | Behaviour |
|---|---|---|
| `kerna_sdkv_cache_t` + `kerna_sdkv_cache_bytes(N,d,G,P)` / `init(c,&N,d,G,P,mem,bytes)` | runtime struct / API | caller-memory packed cache: `codesK/codesV` `[N][P][nb]` uint8 block codes (0..80), `scalesK/scalesV` `[N][ng][P]` IEEE binary16; d ≤ 256, G ≤ 256, G % 4 == 0, d % G == 0, P ∈ {1,2,3}; invalid dims → 0 / −1; zero heap, arena Δ 0 |
| `kerna_sdkv_encode(cache,K,V)` / `kerna_sdkv_encode_vec(X,N,d,G,P,codes,scales)` | runtime API | greedy Lloyd-refined P-plane signed-digit quantizer (4 scale grids {0.55,0.70,0.85,1.00}·max|r| × 5 iterations, best residual); fp16 stored scale used for the next plane's residual |
| `kerna_sdkv_digit_tab[81][4]` / `kerna_sdkv_pow3[4]` / `kerna_sdkv_decode_block(code,out[4])` | .rodata tables / API | signed ternary digits in {−1,0,+1}; code = Σ (d_j+1)·3^j; 324 B + 4 B static const |
| `kerna_sdkv_lut_build(q,d,lut)` / `kerna_sdkv_scores(c,q,nq,scores)` / `scores_pool(ctx,...)` | runtime API | LUT[blk][code] = Σ_j q[blk·4+j]·digit_j built in place (80 adds/block); score = Σ_p Σ_g s^K[key,g,p]·Σ_{blk∈g} LUT (bit-exact vs naive decoded-digit reference); pool splits query rows 4T==1T |
| `kerna_sdkv_value_accum(c,w,nq,out)` / `value_accum_pool(ctx,...)` / `kerna_sdkv_attention(c,q,nq,logit_scale,out,scratch)` | runtime API | sign-add V accumulation out[j] = Σ_p Σ_key ±(w[key]·s^V[key,g,p]) (no digit multiply); attention = LUT scores × scale → softmax → sign-add |
| `kerna_sdkv_mem_account(N,d,G,P,&m)` / `kerna_sdkv_arith_account(N,d,G,P,&a)` | runtime API | R59 Part 2 accounting: P=2 25,664 B (0.392× fp16), P=3 35,904 B (0.548×), inversion 0, stored 5.0/7.5 b/v, LUT 5,184 B; P=2 mul 2,048 / add 43,904 / lookups 8,192 / arith 45,952 (0.701×), P=3 mul 3,072 / add 64,896 / lookups 12,288 / arith 67,968 (1.037×) |
| `kerna_sdkv_f32_to_f16_bits(f)` / `kerna_sdkv_f16_bits_to_f32(h)` / `kerna_sdkv_version()` / `kerna_sdkv_lut_bytes(d)` | runtime API | IEEE binary16 round-to-nearest-even / exact decode; version 14700; LUT bytes = nb·81·4 |
| `kerna_expert_cache_t` + `kerna_ec_init(c,cap,mem,bytes)` / `reset(c)` / `kerna_ec_arena_bytes(cap)` / `kerna_ec_ht_size_for(cap)` | runtime struct / API | fixed-arena zero-malloc LRU: cap slots (24 B slot) + power-of-two ht ≥ 2·cap (min 8); cap 8 = 320 B; cap 0 = bypass (0 bytes); invalid args −1 |
| `kerna_ec_access(c,id,tok)` / `access_batch(c,ids,k,tok)` / `contains(c,id)` / `stats(c,&h,&m,&e,&rate)` | runtime API | 1 hit / 0 miss / −1 invalid; deterministic accesses/hits/misses/evictions; O(1) hash lookup + backward-shift delete; R62 eviction tie-break: min(last_used, id); contains is a side-effect-free probe |
| `kerna_ec_mru(c)` / `kerna_ec_lru(c)` / `kerna_ec_resident(c)` / `kerna_ec_capacity(c)` / `kerna_ec_policy_name()` / `kerna_ec_version()` | runtime API | diagnostics: MRU/LRU expert id, resident count, capacity, policy "lru", version 14700 |
| `tests/test_v147_sdkv_cache.c` | C test | 272 checks (`-O2 -ffp-contract=off`): SD-KV tables/encode, bit-exact scores 20 shapes/21,251 cells 0 diffs, accum 20 shapes/12,136 cells 0 diffs, attention cos ≥ 0.999, 4T==1T 0/24,572, arena Δ 0, memory/arithmetic == R59, paired bench (reported, 0 parity diff); expert cache init/LRU/tie-break/batch, R62 reference 18 cases/147,456 accesses 0 diffs, cap sweep hit 0.663 cap-8 / 8,548 B/token, replay, arena Δ 0, canary |
| `research/reports/R59_DeltaProduct_Scale_SignedDigitKV_2027-01-02.md`, `R62_FineMoE_EMA_Router_TemporalCache_2027-01-02.md`, `R63_Beyond_EMA_MoE_Bakeoff_2027-01-02.md`, `R63_overlap_matrix_2027-01-02.md` | reports | sanitized R59 (DeltaProduct S4/A5 + adaptive n_h · SD-KV Part 2 · MESH audit), R62 (EMA router bake-off · LRU temporal cache · tail skip LOO), R63 (Multi-View/reViT/PKM/Spar_M@K bake-off · combos LOO · roofline honesty); R29–R63 complete |
| `run_tests.py` section **[60/60]** | suite 60/60 | compile-fail 61/61; `compiler/__init__.py` 1.47.0 |

#### v1.46.0 additions (DeltaProduct AVX2 fast paths in `runtime/kerna_deltaprod.h`; RegLUT env consistency in `runtime/kerna_reglut.h` + `runtime/kerna_dispatch.h`; Core v2.1 metadata helper `runtime/kerna_corev21.h`; `tests/run_tests.py` section 59)

| API / symbol (v1.46.0) | kind | Behaviour |
|---|---|---|
| `kerna_dp_fast_kind_avx2(d)` + `kerna_dp_fast_d16_avx2` / `kerna_dp_fast_nb4_avx2` / `kerna_dp_fast_d64_avx2` | runtime API / kernels | 16/32/64 when the fused AVX2 path is active (`kerna_dp_simd_path()==2`) for this d else 0; d=16 NB=2, d=32 NB=4 interleaved 8-row blocks, d=64 dot over 8 blocks + two 4-block axpy/fused passes; decay folded into factor 0, last factor axpy+write+readout fused; bit-identical to v1.44.0 AVX2 generic (`kerna_dp_step_avx2`) and scalar |
| `kerna_dp_scan_pool` / `kerna_dp_step` (v1.46.0 dispatch) | runtime API | `path==2` now selects the fused AVX2 kernels for d=16/32/64 (other d keep the v1.44.0 AVX2 kernel); `path==512` keeps the v1.45.0 AVX-512 fast paths |
| `kerna_reglut_simd_path()` (v1.46.0) | runtime API (reglut.h) | 512 if effective arch ≥ AVX512_VBMI and compiled VBMI, 2 if effective ≥ AVX2, else 0 — consults `kerna_dispatch_arch()` when `kerna_dispatch.h` is visible (kerna.h includes it before kerna_reglut.h) |
| `runtime/kerna_dispatch.h` split sections | header | `KERNA_DISPATCH_H` (target + regime layer) and `KERNA_DISPATCH_EXEC_H` (executor `kerna_lut_mm_dispatch_auto`, emitted on any pass where `kerna_reglut.h` + `kerna_lut_mm.h` are visible — second include in `kerna.h`) |
| `kerna_corev21_plan_t` (16 B: `module`, `fp32_mask`, `trit_bits`, `rule_version`) | runtime struct | metadata only — zero weight data / data pointers; modules `KERNA_COREV21_MODULE_SEQ` (mask default `0x7`) / `_ROLM` (`0x0`); `KERNA_COREV21_BIT_WQ/WK/WU` 0x1/0x2/0x4; `KERNA_COREV21_VERSION` 14600 |
| `kerna_corev21_leaf_slot(name)` / `default_mask(module)` / `plan_default(module,&plan)` / `plan_check(module,mask)` / `mask_name(module,mask)` | runtime API | leaf after last `.`: wq→0, wk→1, wu→2, else −1; SEQ mask 0x7, ROLM mask 0x0; plan_check 0 only for SEQ+0x7 and ROLM+0x0 (partial / ROLM-protected / stray masks −1) |
| `kerna_corev21_fp32_required(module, mask, name)` | runtime API | 1 = keep FP32 (SEQ leaf wq/wk/wu with bit set), 0 = quantize 5-trit; ROLM always 0 (block.wq/wk/wv protection REJECT) |
| `kerna_corev21_check_quant_list(module, mask, names, n, &n_viol, &n_ok)` / `audit_targets(module, mask, names, n, &n_fp32, &n_trit5)` | runtime API | enforce: a 5-trit quant list with any protected tensor → −1 (n_viol = count); empty list 0; classify a full target list (R61 list: 3 fp32 / 8 trit5) |
| `tests/test_v146_avx2.c` | C test | 284 checks: tier diagnostics (avx2 forces dp 2 / reglut 2 / fast kinds 16/32/64 / vbmi 0; scalar → 0), AVX2 fast parity 99 shapes / 399,040 elems 0 diffs vs scalar & v1.44.0 AVX2 generic, checksum `eb61e33058a60365` == default == scalar == avx2, f64 1.280e-7/1.904e-7, 4T==1T 0/71,808, arena Δ 0, canary, 15-pair AVX2 benchmark ×1.99/×1.82/×1.91, RegLUT forced-avx2 auto 4 shapes / 6,208 elems 0 diffs + direct matmul5 / matmul2, Core v2.1 helper matrix |
| `research/reports/R58_Stack_v2_DP_Control_2027-01-02.md`, `R60_Nestor_AutoP_KEEP_SPARE_2027-01-02.md`, `R61_ELM_Elastic_Depth_Core_v2_1_2027-01-02.md` | reports | sanitized R58 (2-step rank-1 control · Core v2 stack + LOO), R60 (AutoP/CompleteP+Muon · Nestor · EMA routing · KEEP×SPARE), R61 (ELM/Accordion/ReZero/DMO · Core v2.1 selective precision); R29–R61 complete |
| `run_tests.py` section **[59/59]** | suite 59/59 | compile-fail 61/61; `compiler/__init__.py` 1.46.0 |

#### v1.45.0 additions (universal regime dispatch `kerna_dispatch_*`, `runtime/kerna_dispatch.h`, included by `runtime/kerna.h`; DeltaProduct fused fast paths in `runtime/kerna_deltaprod.h`; `tests/run_tests.py` section 58)

| API / symbol (v1.45.0) | kind | Behaviour |
|---|---|---|
| `kerna_arch_t` (SCALAR/NEON/AVX2/AVX512F/AVX512_VBMI) | enum | target-axis levels in capability order |
| `kerna_dispatch_hw_arch()` / `kerna_dispatch_arch()` / `kerna_dispatch_reset()` | runtime API | detected hardware arch / effective = min(hw, compiled, env cap), lazy 1× `_Atomic int` cache / clear caches for re-probe |
| `kerna_dispatch_arch_name(a)` / `kerna_dispatch_arch_simd_level(a)` / `KERNA_DISPATCH_COMPILED_ARCH` / `KERNA_DISPATCH_VERSION` (14500) | runtime API | name string / 0·2·512 level / compiled tier / version |
| `kerna_dispatch_env_forced()` / `kerna_dispatch_env_value()` | runtime API | `KERNA_SIMD=scalar|avx2|avx512` override status and raw value |
| `kerna_dispatch_lut_ws_bytes(M,K,N)` / `kerna_select_lut_regime(M,K,N,workers,spin_mode)` / `kerna_dispatch_summary(..., out)` | runtime API | working-set estimate; compact regime struct; full rationale struct (arch, regime, path, spin hint, workers_eff, n_class, ws_bytes, work, reason); invalid → valid=0, NULL out → −1 |
| `kerna_spin_mode_t` (`KERNA_SPIN_AUTO`=0, `LOW_LATENCY`=1, `ZERO`=2) · `KERNA_DISPATCH_L1_BYTES` 32 KiB · `KERNA_DISPATCH_L2_BYTES` 1 MiB · `KERNA_DISPATCH_MIN_WORK` 2 000 000 · `KERNA_DISPATCH_SPIN_LOW_LATENCY` 4000 | constants | AUTO → hint 0 everywhere; LOW_LATENCY → 4000 pooled / 0 single; ZERO → 0 |
| `kerna_lut_mm_dispatch_auto(ctx, W, X, N, Y, rws, diag)` | runtime API (dispatch.h) | runs the selected path with existing RegLUT / `lut_mm_vbmi_ws` kernels; exact integer output identical across paths |
| `kerna_dp_fast_kind(d)` + `kerna_dp_fast_d16_avx512` / `kerna_dp_fast_nb2_avx512` / `kerna_dp_fast_nb4_avx512` | runtime API / kernels | 16/32/64 when fused AVX-512 path active for this d else 0; bit-identical to v1.44.0 kernels; `kerna_dp_simd_path()` gated on effective arch |
| `tests/test_v145_dispatch.c` | C test | 292 checks: arch detection (env scalar/avx2/avx512 cap, cache, 4-thread fill), 420-arm regime grid + boundary/ws pins, spin hints, auto LUT executor 5 shapes / 20 544 elems 0 diffs, v1.44→v1.45 DP parity 99 shapes / 399 040 elems 0 diffs, f64 1.199e-7 / 1.724e-7, checksum `2b9a0d3dc354a225`, 4T==1T 0/96 888, arena Δ 0, 15-pair bench ×2.38/×1.90/×2.29 (15/15 each) |
| `research/reports/R57_DUET_Speed_DGA_2027-01-02.md` | report | sanitized R57 (Beyond DUET · Beyond Latent Speed Law · Beyond DGA); R29–R57 complete |
| `run_tests.py` section **[58/58]** | suite 58/58 | compile-fail 61/61; `compiler/__init__.py` 1.45.0 |

#### v1.44.0 additions (DeltaProduct `kerna_dp_*`, `runtime/kerna_deltaprod.h`, included by `runtime/kerna.h`; dispatch helper in `runtime/kerna_reglut.h`; `tests/run_tests.py` section 57)

| API / symbol (v1.44.0) | kind | Behaviour |
|---|---|---|
| `kerna_dp_state_t` (`S, d, owns, magic`) | runtime struct | float32 state `S[c*d + r]` (column-major: c = key coordinate, r = value coordinate), `KERNA_DP_MAGIC 0x44505244`; `KERNA_DP_MAX_NH 4`, `KERNA_DP_MAX_D 256` |
| `kerna_dp_state_init(st, d)` / `_init_buf(st, S, d)` / `_free(st)` / `_reset(st)` | runtime API | heap calloc (zeroed) / caller buffer (NOT zeroed, owns=0) / free + zero struct (double-free safe) / zero state; all heap or caller-owned → arena Δ 0 |
| `kerna_dp_step(st, q, v, alpha, nh, k, beta, beta_w, y)` | runtime API | one token: `S ← S diag(α)` (if `alpha`), `S ← S H_1…H_nh` with `H_i = I − beta[i] k[i] k[i]ᵀ`, `S ← S + beta_w v k[0]ᵀ`, `y = S q`; `k` = nh pointers to `[d]` key vectors; O((nh+3)d²), no dense A matrix; guards (NULL/freed/nh∉[1..4]/d>256/y alias) → −1 state unchanged |
| `kerna_dp_step_rank1(st, q, k, v, beta, beta_w, alpha, y)` | runtime API | convenience wrapper nh=1 (with unit k, α=1, beta=beta_w: GDN rank-1 delta rule in transposed layout) |
| `kerna_dp_readout(st, q, y)` | runtime API | `y = S q` without a step (guards; alias-safe) |
| `kerna_dp_scan_pool(ctx, S, H, d, T, Q, V, Alpha, nh, K, Beta, beta_w, Y)` | runtime API | T tokens × H independent heads; `S [H][d][d]`, `Q/V/Alpha/Y [T][H][d]`, `K [T][H][nh][d]`, `Beta [T][H][nh]`, `Alpha` may be NULL; pool splits heads (gate `ctx->pool && threads>1 && H>1 && work ≥ kerna_par_min_work()`) → 4T == 1T bit-exact |
| `kerna_dp_simd_path()` / `kerna_dp_state_bytes(d)` | runtime API | 0 scalar / 2 AVX2 / 512 AVX-512 (respects `KERNA_SIMD=scalar`) / `d*d*4` B (0 if d ≤ 0) |
| `kerna_dp_{dot,colaxpy,colscale,colouter}_{scalar,avx2,avx512}` · `kerna_dp_step_{scalar,avx2,avx512}` | runtime kernels | column-major lane-wise FMA kernels (AVX-512 masked 16-row tail, AVX2 8-row + scalar tail, scalar) — same per-element FMA order → bit-identical |
| `kerna_lut_mm_dispatch_pool(ctx, W, X, N, Y, rws)` + `kerna_lut_mm_dispatch_row_split(N, nth)` | runtime API (reglut.h) | two-world 4T dispatch for 5-trit int8→int32: `N < nth` → `kerna_reglut_matmul5_pool` output-row split; else existing `lut_mm_vbmi_ws` token-split pool (`g_kerna_lutd_tok_ws[8]` per-worker zeroed workspaces); 1T / non-VBMI / scalar → RegLUT exact path; outputs bit-identical |
| `tests/test_v144_deltaprod.c` | C test | 329 checks: f64 dense parity (30 fixtures, state 1.71e-7 / out 2.04e-6), nh=1 GDN parity (14 fixtures 1.74e-7), A4 3-cycle rank2 1.19e-7 / P³ 2.38e-7 / rank-1 min dist 1.9365, SIMD==scalar==AVX2 checksum `55c6e4c2d0f62d16`, 4T==1T 0/39,362, arena Δ 0, canary, gdn2_scan paired bench (d 16/32/64 nh=2; 1T overhead ×4.25/×3.14/×5.17; 4T ×5.35/×2.78/×4.05) |
| `tests/test_v144_lutdispatch.c` | C test | 124 checks: parity 12 shapes / 9,787 0 diffs, branch row 5 / token 7, transitions 0/10,280, checksum `7cb0c2fb2ef12367` == scalar == AVX2, arena Δ 0, canary, 15-pair 4T bench (20 sets, 1024²/4096²) all outputs 0 diffs |
| `research/reports/R55_Depth_Loop_EBR_EasyMem_Sapience_2027-01-02.md` · `R56_DeltaProduct_ROLM_MoE_2027-01-02.md` | reports | sanitized R55 (Depth×Loop · EasyMem×Sapience v2) · R56 (DeltaProduct×CFDN · ROLM · MoE pruning); R29–R56 complete |
| `run_tests.py` section **[57/57]** | suite 57/57 | compile-fail 61/61; `compiler/__init__.py` 1.44.0 |

#### v1.43.0 additions (RegLUT `kerna_reglut_*`, `runtime/kerna_reglut.h`, included by `runtime/kerna.h`; `tests/run_tests.py` section 56)

| API / symbol (v1.43.0) | kind | Behaviour |
|---|---|---|
| `kerna_reglut_ws_t` (`magic, M, K, nblocks5, nblocks2, Mpad64, tables, repack2, owns`) | runtime struct | workspace: `KERNA_REGLUT_WS_SLOTS=8` per-worker L1 table slots (each `NT·G·512` B = 64 KiB max), block-major 2-bit repack buffer, `KERNA_REGLUT_MAGIC 0x52474C54` |
| `kerna_reglut_ws_init(ws, M, K)` / `_init_buf(ws, M, K, tables, tables_bytes, repack2, repack2_bytes)` / `_free(ws)` | runtime API | heap (`aligned_alloc` 64 B) / caller buffers (64 B aligned, size-checked `kerna_reglut_tables_bytes()` / `kerna_reglut_repack2_bytes(M,K)`) / free + zero struct (UAF guard, double-free safe); arena Δ 0 |
| `kerna_reglut_matmul5(W, X, N, Y, ws)` / `kerna_reglut_matmul2(W2, X, N, Y, ws)` | runtime API | 5-trit `lut_mat_t` / 2-bit `i2_mat_t` batch matmul: `Y[t][r] = Σ_k W[r][k]·X[t][k]`, int8 `X[N*K]`, exact int32 `Y[N*M]`; `ws == NULL` → temporary workspace; guards → −1 (NULL, N≤0, ws shape mismatch, freed ws) |
| `kerna_reglut_matmul5_pool(ctx, W, X, N, Y, ws)` / `kerna_reglut_matmul2_pool(ctx, W2, X, N, Y, ws)` | runtime API | 4T pool (gate `ctx->pool && threads>1 && path!=0 && work >= kerna_par_min_work()`, ≤ 8 workers): whole token tiles per worker (per-worker tables, no sync); N < workers → output-row split with duplicated small tile table; bit-exact 4T == 1T |
| `kerna_reglut_simd_path()` | runtime API | 512 (AVX-512 VBMI `vpermt2b`) / 2 (AVX2 int32 tables + `vpgatherdd`) / 0 (scalar, `KERNA_SIMD=scalar`) |
| `kerna_reglut_tile_mode()` / env `KERNA_REGLUT_TILE` | runtime API | tile 0 auto (`2×2`; pool `4×1` for large N, `1×4` when N ≥ workers) / `4x1` / `2x2` / `1x4` |
| `kerna_reglut5_tile_{nt4_r1,nt2_r2,nt1_r4}` / `2` variants / `_avx2_*` / `_scalar` | runtime kernels | register-blocked tile kernels (R chunks × NT tokens; G=32-block tables; int8 → int16 → int32 flush into Y); scalar reference `kerna_reglut5_scalar` / `kerna_reglut2_scalar` |
| `g_reglut_i2_code[256]` / `g_reglut_i2_code32[256]` / `g_reglut_i2_digits[4][128]` | const tables | `static const` `.rodata`: byte → offset `40 + Σ d_j 3^j` (code 3 → 0), balanced-trit digits (zero for i ≥ 81) |
| `tests/test_v143_reglut.c` | C test | 281 checks: parity 75 odd shapes / 75,753 elems 0 diffs (5-trit + 2-bit + vs `lut_mm_vbmi_ws`/`lut_mm_lut_scalar`/naive), checksum SIMD==scalar==AVX2 `95e94c1418ecc2ac`, crafted 2-bit code-3 bytes, adversarial K=1024, 4T==1T 0/32,162, arena Δ 0, canary, const tables `.rodata`, paired 15-pair 1T/4T/naive benchmark |
| `research/reports/R53_Beyond_TTT_S2LMem_2027-01-02.md` · `R54_Trit5_ActCal_Echo_PATree_2027-01-02.md` | reports | sanitized R53 (Beyond TTT/S2LMem) · R54 (5-trit act-cal G-search · Echo · PA tree); R29–R54 complete |
| `run_tests.py` section **[56/56]** | suite 56/56 | compile-fail 61/61; `compiler/__init__.py` 1.43.0 |

#### v1.41.0 additions (Sapience versioned K-Cartridge `kerna_vcart_*`, `runtime/kerna_sapience.h`, included by `runtime/kerna.h`, `tests/run_tests.py` section 54)

| API / symbol (v1.41.0) | kind | Behaviour |
|---|---|---|
| `kerna_vcart` (`rows, n_rows, cap_rows, buckets, n_buckets, n_current, n_superseded, generation, value_mod, n_upserts, magic`) | runtime struct | append-order versioned history (heap) + open-addressing hash (current row per key); `magic` guard (`KERNA_VCART_MAGIC 0x5341504B`) |
| `kerna_vcart_row` (`key, value, version, generation, id, prev_id, superseded_by, is_current, alive`) | runtime struct | one versioned fact row; `version` 1-based per key, `generation` = store epoch at write |
| `kerna_vcart_init(st, value_mod)` / `kerna_vcart_free(st)` | runtime API | heap buffers → arena Δ 0; `free` zeroes struct (magic 0) → use-after-free calls return −1 |
| `kerna_vcart_new_generation(st)` | runtime API | bumps store `generation` epoch (returns new gen; −1 invalid) |
| `kerna_vcart_upsert(st, key, value) -> row_id` | runtime API | **zero-step update**: append new version, old current row → `is_current=0, superseded_by=new_id`; hash bucket → new row; `version=prev+1`, `generation=st->generation` |
| `kerna_vcart_find_current` / `_get` / `_version_count` | runtime API | current row id (−1 miss) / 1 hit · 0 miss · −1 invalid / version chain length |
| `kerna_vcart_lookup_filter(st, key, filter, out)` | runtime API | `KERNA_VCART_FILTER_CURRENT` (is_current only → stale 0) or `KERNA_VCART_FILTER_ALL` (ablation control, oldest version answers); miss → reader path (abstain) |
| `kerna_vcart_route_lookup(st, qtype, key, out)` / `_ex(..., filter, out)` | runtime API | per-query conditional gate: `KERNA_VCART_Q_FACT` → current-version cartridge; `KERNA_VCART_Q_NONFACT` (arithmetic/skill) → reader; fact miss → abstain. `kerna_vcart_result` = `routed, abstain, stale, stale_blocked, value, row_id, version, generation, key_version_count` |
| `kerna_vcart_replay_iter_init(st, it, filter)` / `_next(it, &row)` | runtime API | optional `is_current` replay filter: `FILTER_CURRENT` never returns superseded rows; `FILTER_ALL` generic-replay control; freed store → −1 |
| `kerna_vcart_replay_count` / `_collect(st, filter, vals, keys, cap)` | runtime API | replay pool size / collect values+keys up to caller capacity |
| `kerna_vcart_make_key(x, y)` | inline helper | pack two uint32 into a uint64 store key |
| `tests/test_v141_sapience.c` | C test | 361 checks: superseded leak 0/72 vs filter-OFF control 72/72 (100%), latest/updated-current/unchanged 1.000, zero-step upsert (49 upserts, 0 grad steps), conditional routing 1.000 vs always-on full 0.630 / current 0.688 / conditional full-versions 0.889 (stale 1.000), current-only replay 216 rows / 0 superseded vs all 252 / 36, 4T==1T bit-exact (1,760 concurrent lookups), arena Δ 0, 6,004-row hash-growth stress leak 0/1,000 vs control 1,000/1,000 |
| `research/reports/R51_Grok5_LoopRL_ReAscent_Sapience_2027-01-02.md` | report | sanitized R51 (Grok 5 loop-RL reproduction Part 1 + Sapience Part 2, 3/3 ADOPT); R29–R51 complete |
| `run_tests.py` section **[54/54]** | suite 54/54 | compile-fail 61/61; `compiler/__init__.py` 1.41.0 |

#### v1.40.0 additions (EchoQuant low-bit anchor reuse `kerna_echo_anchor_*`, `runtime/kerna.h`, `runtime/kerna_lut_mm.h`, `tests/run_tests.py` section 53)

| API / symbol (v1.40.0) | kind | Behaviour |
|---|---|---|
| `kerna_echo_anchor` (`K, N, n, hi_mode, ready, W, whi, Xa, Ya, anchor_bytes, step_bytes, whi_only_bytes, naive_full_bytes, reuse_steps`) | runtime struct | cached anchor pair + compact `W_hi` + honest traffic fields; all buffers heap (arena Δ 0) |
| `kerna_echo_anchor_init(e, K, N, hi_mode)` | runtime API | validates K,N > 0 and `hi_mode` ∈ {`KERNA_ECHO_HI_INT8` 0, `KERNA_ECHO_HI_INT4` 1, `KERNA_ECHO_HI_TRIT5` 2, `KERNA_ECHO_HI_F32` 3}; returns 0 / −1 |
| `kerna_echo_anchor_set(e, W, Xa, n)` | runtime API | fused single pass over W: quantizes `W_hi` column j (`kerna_echo_whi_set_col`) and computes the exact anchor `Y^(a) = W X^(a)` (double accumulation); fills byte accounting |
| `kerna_echo_anchor_reuse_step(e, Xt, n, Yt)` | runtime API | `Y^(t) = Y^(a) + W_hi (X^(t) − X^(a))`; `n` must equal the anchor batch; a row with `X^(t)==X^(a)` is copied from `Y^(a)` (exact 0.0); returns 0 / −1 |
| `kerna_echo_anchor_reuse_step_pool(ctx, e, Xt, n, Yt)` | runtime API | same result, splits output columns over `ctx->pool` (bit-exact with 1T) |
| `kerna_echo_anchor_whi_matmul(e, X, n, Y)` | runtime API | naive `W_hi X` baseline (no anchor correction reuse) |
| `kerna_echo_anchor_breakeven(e, n_batch)` | runtime API | smallest t ≥ 1 with `anchor + t·step <= t·naive_full`; 0 if never |
| `kerna_echo_anchor_free(e)` | runtime API | releases `Xa`, `Ya`, `W_hi`; resets K/N/mode |
| `kerna_echo_whi_t` + `kerna_echo_whi_begin / _free / _set_col / _col / _dot_col / _matmul_range` | `runtime/kerna_lut_mm.h` | column-major compact `W_hi`: INT8 (`scale=amax/127`, K bytes/col), INT4 (nibble-packed, `scale=amax/7`, ceil(K/2) B/col), TRIT5 (R40 G-search, ceil(K/5) B/col), F32 (`wref`, no payload); `+ 4N` fp32 scales except F32 |
| `tests/test_v140_echoquant.c` | C test | 246 checks: Xeq bit-diff 0, W_hi==W rel L2 2.56e-7, int8-W INT4/TRIT5 echo vs naive 3.62e-3/7.28e-2 · 1.62e-2/3.35e-1, byte accounting + break-even n=1 {2,2,2} / n=32 {3,2,2}, 4T==1T 0 diffs, arena Δ 0 |
| `tests/test_v140_echoquant.krn` | .krn dogfood | no new builtin; E1 `[4,64]²` W_hi==W rel2 7.14e-14, E2 `[2,512]×[512,512]` echo rel2 2.59e-4 vs naive 1.07e-1; 4T==1T; memplan LUT 54,784 B / 1 tensor; arena_peak 1,146,880 == plan |
| `research/reports/R45…R49` | reports | sanitized R45–R49 (epistemic abstention, inventions v1, Auto-RSI v2, R48 tax removal + PinForge audit, inventions v2); R29–R49 complete |
| `run_tests.py` section **[53/53]** | suite 53/53 | compile-fail 61/61; `compiler/__init__.py` 1.40.0 |

#### v1.39.0 additions (opt-in `fp16` column scales `wscale_f16`, `runtime/kerna.h`, `runtime/kerna_lut_mm.h`, `tests/run_tests.py` section 52)

| API / symbol (v1.39.0) | kind | Behaviour |
|---|---|---|
| `KernaLutSlot.wscale_f16`, `.wscale_mode` | runtime struct | fp32 column scales remain the default (`wscale`, mode 0); mode 1 stores `uint16_t wscale_f16[N]` and leaves `wscale == NULL`; registry key `(w->d, fp, mode, wscale_mode)` |
| `KERNA_LUT_WSCALE_F16=1` / `kerna_lut_set_wscale_f16(mode)` | lamp / API | opt-in switch for the existing public entry points (`kerna_lut_pack_gsearch[_idelta]`, `kerna_lut_matmul_*`); 0 / unset stays fp32; `<0` re-reads env |
| `kerna_lut_pack_gsearch_f16`, `kerna_lut_pack_gsearch_idelta_f16`, `kerna_lut_matmul_gsearch_f16`, `kerna_lut_matmul_gsearch_idelta_f16` | runtime API | explicit fp16-column-scale pack/eval (mode 1 / mode 2), independent of the env lamp; shared `kerna_lut_dispatch` |
| `kerna_lut_slot_scale_bytes`, `kerna_lut_slot_total_bytes` | runtime API | 2N / 4N scale bytes; rule_bank [256,64] = 3,328 + 512 = **3,840 B** (fp32 4,352 B), Gaussian [512,512] 53,760 B (fp32 54,784 B) |
| `lut_f16_from_f32`, `lut_f16_to_f32`, `lut_f16_scale_eff` | `runtime/kerna_lut_mm.h` | safe IEEE binary16 conversion: RNE, saturating overflow (±65504, never ±Inf), NaN → qNaN, exact subnormals, effective scale `max(f16→f32, 1e-12)` |
| `kerna_quant_5trit_gsearch[_idelta]_f16`, `kerna_lut_gsearch[_idelta]_f16_build` | codec | same fp32 G-search decision/trits; only the stored column scale is narrowed to binary16 (lab-style fp16-scale re-quantisation rejected: moves rel L2 to ~1.4e-2) |
| `lut_mm_dequant_i32_to_f32_f16`, `lut_mm_e2e_lut_f32_f16scale`, `lut_mm_e2e_impl` | `runtime/kerna_lut_mm.h` | fp16-scale dequant + e2e pipeline (existing `lut_mm_e2e_f32` / `_lut_f32` / `_dense_f32` signatures unchanged) |
| `tests/test_v139_fp16scale.c` | C test | 55 checks: half conversion (65,536 patterns + 2M random), 10,000-row quantizer 0 mismatches, 3,840 B accounting, parity rel L2 1.82e-4 / 1.65e-4 cos 1.000000, 4T==1T 0 diffs, arena Δ 0 |
| `tests/test_v139_fp16scale.krn` | .krn dogfood | no new builtin; existing `lut_mm_gsearch_idelta` / `lut_mm_gsearch` under `KERNA_LUT_WSCALE_F16=1` vs fp32: max rel DOT 2.69e-4, 4T==1T bit-identical, lamp0/scalar int8-exact, memplan LUT 223,488 B / 4 tensors, arena_peak 2,244,608 == plan (Δ 0) |
| `research/reports/R42_…`, `R44_Auto_RSI_v1_…` | reports | sanitized R42 (real-entropy distillation crossover N\* ≈ 50,000 · AR+diffusion ceiling) and R44 (Auto-RSI v1 honest reject, `periodic_grow` 0.995); R29–R44 |
| `run_tests.py` section **[52/52]** | suite 52/52 | compile-fail 61/61; `compiler/__init__.py` 1.39.0 |

#### v1.38.0 additions (`I + Δ` `trit5_g_idelta` builtin + AVX-512 16-candidate G-search, `compiler/{sema,codegen,memplan,autodiff}.py`, `runtime/kerna.h`, `runtime/kerna_lut_mm.h`, `tests/run_tests.py` section 51)

| API / symbol (v1.38.0) | kind | Behaviour |
|---|---|---|
| `.krn` `lut_mm_gsearch_idelta(x [M,K], w [K,N]) -> [M,N]` | builtin | requires N % K == 0 (implicit block-identity base `B[k][j] = k == j % K`); computes `x @ (B + Q_g(W − B))`; inference-only (`@grad` rejects it) |
| `kerna_lut_pack_gsearch_idelta(ctx, w) -> int` | runtime API | build the mode-2 I+Δ slot (Δ = W − B G-search 5-trit, 0 extra bytes vs `trit5_g`); 1 = ready, 0 = lamp/shape gate or N % K != 0 |
| `kerna_lut_bind_gsearch_idelta(ctx, w)` | codegen hook | declaration-time bind emitted for `lut_mm_gsearch_idelta` weight tensors |
| `kerna_lut_matmul_gsearch_idelta(ctx, out, x, w)` | runtime API | i8 activation quant → LUT matmul on Δ → dequant → add `(x @ B)[t][j] = x[t][j % K]`; falls back to `kerna_int8_matmul` on the original w when the LUT path is not taken |
| `KernaLutSlot.mode` = 2, `kerna_lut_build_gsearch_idelta_slot`, `kerna_lut_get_mode` | runtime internal | registry key `(w->d, fingerprint, mode)`; mode 2 packs `col[j % K] -= 1.0f` (Δ) with the existing G-search quantizer into the same tiled container + fp32 `wscale` |
| `kerna_quant_5trit_gsearch_idelta`, `kerna_lut_gsearch_idelta_pack_row`, `kerna_lut_gsearch_idelta_build`, `lut_5trit_idelta_diag`, `lut_mm_idelta_add_base` | `runtime/kerna_lut_mm.h` helpers | row form `Δ = w − e_diag` (diag = r % K for R43 `[4d, d]` rule_bank rows), pack/build, base add `Y[t][j] += X[t][j % K]` |
| AVX-512 `lut_5trit_gsearch_best` | runtime internal | 16 active candidates in 2× `__m512d`, sequential k → bit-identical SSE per candidate (0 mismatches on 10,000 rows); paired ×1.663 |
| `tests/test_v138_idelta.c` | C test | 28 checks: AVX 10,000 rows 0 mism; idelta 10,000 rows 0 mism + recon 0.0; 0 extra bytes; rule_bank shape parity cos 0.9503 vs full 0.7053; exact parity 1.639e-7 < 1e-6; e2e add diff 0.0; shape guards |
| `tests/test_v138_idelta.krn` | .krn test | 4 fixtures: C1 `y == x + gsearch(x, Δ)` 0; C2 `[I256|I256]` → `[x|x]` 0; C3 decode; C4 rule_bank shape K=64 N=256; lamp0/scalar int8-exact; 4T==1T; memplan LUT 252,160 B / 5 tensors; arena_peak == plan; @grad reject; N % K check reject |
| `harness/bench_v138_gsearch.{c,py}` | bench harness | v1.37.0 (git show) vs v1.38.0 runtime, 15 alternating paired rounds × 7 inner reps, 1T; writes `benchmarks/v1380_gsearch_avx512_results.json` |
| `research/reports/R41_Kerna_Core_v1_2027-01-01.md`, `R43_Kerna_Core_v1_1_2027-01-01.md` | reports | sanitized R41 (`Kerna-Core v1` shield + QAT, 81,800 B) and R43 (`Kerna-Core v1.1` I+Δ + frozen-scale QAT, 76,936 B); public-hygiene PASS |
| `run_tests.py` section **[51/51]** | suite 51/51 | compile-fail 61/61; `compiler/__init__.py` 1.38.0 |

#### v1.37.0 additions (G-search `.krn` builtins + late-scalar `cfdn_scan` forward, `compiler/{sema,codegen,memplan,autodiff}.py`, `runtime/kerna.h`, `runtime/kerna_lut_mm.h`, `tests/run_tests.py` section 50)

| API / symbol (v1.37.0) | kind | Behaviour |
|---|---|---|
| `.krn` `ternary_matmul_gsearch(x [M,K], w [K,N]) -> [M,N]` | builtin | arbitrary f32 weight → 0-bit G-search 5-trit pack → lut_mm e2e inference; alias `lut_mm_gsearch`; inference-only (`@grad` rejects) |
| `kerna_lut_pack_gsearch(ctx, w) -> int` | runtime API | eagerly build the mode-1 G-search slot for arbitrary f32 w [K,N]; 1 = ready, 0 = lamp off / no AVX-512 BW / scalar / dense shape rule |
| `kerna_lut_bind_gsearch(ctx, w)` | codegen hook | declaration-time bind emitted for gsearch weight tensors (calls pack) |
| `kerna_lut_matmul_gsearch(ctx, out, x, w)` | runtime API | per-token absmax i8 quant → LUT matmul → dequant with G-search `wscale`; same shape/lamp/token gate as `kerna_lut_matmul` (fallback → `kerna_int8_matmul`) |
| `KernaLutSlot.mode`, `kerna_lut_build_gsearch_slot`, `kerna_lut_get_mode` | runtime internal | registry key `(w->d, fingerprint, mode)`; mode 0 exact-ternary, mode 1 G-search (0 extra bytes vs RTN: `ceil(K/5)·Mpad + 4N`) |
| `LUT_5TRIT_GSEARCH_ACTIVE` = 16 | constant | `lut_5trit_gsearch_best` scans g ∈ [−15,0] only (g>0 provably SSE-dominated; bit-exact vs full 31) |
| `kerna_cfdn_v137_pre16` / `KERNA_CFDN_V137_PRE(BITS,DH)` | precompute | store `ADR` + `S3[b]=[bsum,km,aqd]`; scalar coefficient block moved to the step |
| `KERNA_CFDN_V137_DH16_STEP` / `KERNA_CFDN_V137_WIDE_STEP` | step macros | late scalar κ/invk (rcp14+Newton dh16, rb_fdiv wide), `drem2=frinv·delta`, `o=oa+(scale·sr·aqd)·drem2+CR·mnew`, state `a_i s_i + ADR_i·drem2` |
| `tests/test_v137_gsearch.c` | C test | 14 checks: 10,000 rows vs v1.36 full scan (0 mismatches), theorem 0, search ×1.85, hook mode-1 vs mode-0 ready=0, 0 extra bytes, wscale bit-exact, e2e ref max abs 0.0, G-search vs RTN −41.9 % |
| `tests/test_v137_gsearch.krn` | .krn test | 3 fixtures e2e builtin: LUT-vs-int8 MSD 0.1139/0.1035/0.1360, alias diff 0, lamp0/scalar int8-exact 0, 4T==1T, memplan LUT 216,576 B / 3 tensors, arena_peak == plan, @grad reject |
| `tests/test_v137_cfdn_fwd.c` | C test | 24 checks: f64 rel 1.62e-7 ≤1e-6 (dh16/32/48/64), scalar-vs-AVX 1.79e-7, collapse 1.74e-7, 4T==1T 0.0, arena Δ 0 |
| `harness/bench_v137_cfdn.{c,py}` | bench harness | same bench compiled against `git show v1.36.0:runtime/*` vs v1.37.0; 15 alternating paired rounds × 15 inner reps, 1T; writes `benchmarks/v1370_cfdn_forward_results.json` |
| `research/reports/R39_Distillation_Crossover_and_Diagnostics_2027-01-01.md` | report | sanitized R39 archive (no runtime change); public-hygiene PASS |
| `run_tests.py` section **[50/50]** | suite 50/50 | compile-fail 61/61; `compiler/__init__.py` 1.37.0 |

#### v1.36.0 additions (R40 G-search 5-trit quantizer + `cfdn_scan` `@grad` AVX-512 double backward, `runtime/kerna_lut_mm.h`, `runtime/kerna.h`, `tests/run_tests.py` section 49)

| API / symbol (v1.36.0) | kind | Behaviour |
|---|---|---|
| `LUT_5TRIT_GSEARCH_STEP` / `_GMAX` / `_CANDS`, `lut_5trit_gsearch_fac[31]` | constants | 1/16-octave grid, g∈[-15,+15], 31 `float32(2^(g/16))` factors (0.522136867 … 1.91520655) |
| `lut_5trit_round(double x)` | helper | ternary rounding `x>0.5 ? 1 : (x<-0.5 ? -1 : 0)` = `clamp(round_half_even(x),-1,1)` (ratio evaluated in double) |
| `lut_5trit_gsearch_best(w,K,&best_idx)` | helper | clamped amax + best candidate (first strictly-lowest double row SSE) |
| `kerna_quant_5trit_gsearch(w,K,trits)->float` | runtime API | G-search one row → trits `{-1,0,+1}` + chosen fp32 scale (same slot as maxabs) |
| `kerna_quant_5trit_rtn(w,K,trits)->float` | runtime API | maxabs RTN baseline (same rounding, scale = amax clamped ≥1e-12) |
| `kerna_quant_5trit_gsearch_rows(W,M,K,trits,wscale)` | runtime API | row-major M×K f32 → trits + per-row scales |
| `kerna_lut_gsearch_pack_row(w,K,packed,&scale)` | runtime API | quantize + pack to `ceil(K/5)` signed balanced-ternary bytes [-121,121] (uint8 = v+121), zero padding trits, returns 0/-1 |
| `kerna_lut_gsearch_build(L,W,M,K,wscale)` | runtime API | M×K f32 → tiled `lut_mat_t` (1.600 b/w) + `wscale[M]`, usable with `lut_mm_*` kernels |
| `kerna_cfdn_sig_pd8(__m512)` / `kerna_cfdn_sig_row(src,n,dst)` | AVX-512 helper | 8-lane double sigmoid (Cody-Waite ln2 split + deg-10 Taylor + `_mm512_scalef_pd`), scalar tail; max abs err 5.69e-14 vs libm |
| `kerna_cfdn_grad_fwd_mv2` / `_fwd_state` / `_rev_state` / `_rev_outer` | AVX-512 double loops | dh%8==0: forward `pred/oa` matvec, fused state update `S_t = diag(a)S_{t-1}+upd⊗drem` writing the double log directly, reverse state adjoint (`da, dupd, ddrem, dSprev`), `dSprev += qr⊗g − bk⊗ddelta` + `dqr/dbk` dots (i-outer contiguous j); scalar double fallback preserved |
| `kerna_cfdn_grad_head` v1.36 | reverse kernel | double log `S/o/r/delta/drem/m` + cached gate sigmoids `b/a/w`, reverse reads them (no `exp` in reverse, no third `dsig` in forward state update), ping-pong carry (`bufA/bufB` in scratch), scratch `2·(T·(dh²+7dh+1)+3dh²+dh)` floats/thread |
| `tests/test_v136_gsearch.c` | C test | 38 checks: 243/243 codec, R40 reference parity (172,800 trits 0 mism), MSE win stats (Gauss −61.7/−63.7/−63.9 %, t3 −34.6 %, outlier −15.1 %, 0 rows worse), pack/storage 0 extra bytes, build 256×512 + e2e matmul −39.0 %, edges |
| `tests/test_v136_parity.py` | parity | NumPy R40 reference + torch `round` path: 8 fixtures, 98,185 trits, 0 trit/scale/pack mismatches |
| `tests/test_v136_cfdn_grad.c` | C test + bench | 19 checks: sigmoid 5.69e-14, pool-vs-1T 0.0, arena Δ 0, directional derivative vs f64 ref 2.26e-7 (dh 8/12/16/32), in-process bench arms |
| `harness/bench_v136_grad.{c,py}` | bench harness | compiles the same bench against `git show v1.35.1:runtime/*` and v1.36.0; 15 alternating paired rounds, 1T, medians + paired ratio per arm; writes `benchmarks/v1360_release_results.json` |
| `run_tests.py` section **[49/49]** | suite 49/49 | compile-fail 61/61; `compiler/__init__.py` 1.36.0 |

#### v1.35.0 additions (`cfdn_scan` inline precompute + FP64 underflow guard + `@grad` reverse kernel, `runtime/kerna.h`, `compiler/{autodiff,codegen}.py`, `tests/run_tests.py` section 48)

| API / symbol (v1.35.0) | kind | Behaviour |
|---|---|---|
| `KERNA_CFDN_V135_PRE(BITS,DH)` | inline precompute macro | instantiated for (16,16),(32,32),(48,48),(64,64): one q/k pass, vector norm accumulators + `kerna_cfdn_hsum2_512`/`hsum3_512`, BK/QR/AA/WV stores, `UPD=adr·invk`, CB/CINV/RC/FR/CR stores; replaces the out-of-line generic `kerna_cfdn_pre_avx512` (v1.34 toggle removed) |
| `kerna_cfdn_dparams` | double param helper | per-head `rho,s,c,mu,mu2` in double from float `theta,u`; θ clamped to ±88 (matches FP32 sigmoid clamp so the FP64 model does not shift constants at θ→−100) |
| `kerna_cfdn_fp64_run` / `_scan` / `_chunk` | FP64 fallback | whole-scan / chunk recompute of the paper recurrence in double (vec 18·dh doubles); `_chunk` maps float S0,m0 → float Sout,mout,out; transient heap block |
| `kerna_cfdn_guard_screen` / `_screen512` | bound screen | CFDN amplification `amp *= 1 + ‖BK‖₁(‖UPD‖₁ fr + cinv) + ‖UPD‖₁ fr cb + cinv cb`; M = max(1,max\|S0\|,max\|m0\|,max\|v\|); bound = 2^24·M·2^-126·amp |
| guard in `kerna_cfdn_head16_avx512`, wide kernels, `kerna_cfdn_head_scalar` | kernels | shared `KERNA_GDN_FP64=auto\|0\|eager\|1` + `kerna_gdn_fp64_stat`; track min\|o\|, min\|delta\|; recompute FP64 chunk on `< bound`; state copy in lazy `kerna_gdn_guard_scratch(2·(dh²+dh))`; arena Δ 0 |
| `kerna_grad_cfdn_scan(ctx, dq,dk,dv,deb,dww,dwd,dtheta,du, dy, q,k,v,eb,ww,wd,theta,u, H)` | runtime entry | static reverse-mode AD for `cfdn_scan`; head-parallel pool when `H > 1` and `T·H·dh² ≥ 200,000`; heap scratch `T·(dh²+4dh+1)` floats per thread (`kerna_v5_scratch_floats`); adjoints float `+=` |
| `kerna_cfdn_grad_head` | reverse kernel | double forward recompute saving `S_t,o_t,r_t,delta_t,drem_t,m_t`; double reverse sweep RMSNorm → readout → m/delta/drem → state update → bk/qr/upd/adr/qd → scalar chain β, κ, invk, aqd, μ₂, ρ, s, c → θ `ρ(1−8ρ)dρ` (0 in clamp) → u→μ Jacobian → q/k L2-normalise + sigmoid gate derivatives |
| `@grad` compiler support | compiler | `compiler/autodiff.py`: `cfdn_scan` in `TENSOR_OPS`, `resolve_tensor` branch (8 tensor args + H literal; error `cfdn_scan head count H must be a positive integer literal inside @grad`); `compiler/codegen.py`: forward + backward emit branches (inline and outlined `@grad`); inference-only diagnostic removed |
| `tests/test_v135_cfdn.c` | C test + bench | 85 checks default/scalar (80 quick): float64 rel ≤ 3.459e-7 (16 fixtures), scalar-vs-AVX ≤ 4.377e-7, collapse ≤ 1.365e-7, extreme 1.281e-7, pool 4T-vs-1T 0.0, arena Δ 0, `@grad` pool-vs-1T 0.0 + grad arena Δ 0, paired bench vs gdn2 (×1.029 dh64 … ×1.236 dh16 T64, ×1.248 dh16 T256 worst) |
| `tests/test_v135_guard.c` | C test + bench | 155 checks full / 149 quick (+ NO_PTHREAD): T1 ordinary dh 16/32/48/64 gated == FP32 0 bytes, 0/180 triggers, rel 2.787e-7; T2 adversarial T=1024 long-tail dh 16/32/48/64 + scalar dh16 fp32 5.9e-2–1.5e-1 → gated 4.2e-4–1.5e-3 (always 3.5e-5–9.2e-5), 38–74/128–256 triggers, eager 100 %; T3-T5 modes/stats/determinism/NaN/partial chunk; T6 guard bench (fast λ=10 gated +15–22 % fp32 / always 8.2× gated; adversarial gated 3.8× fp32 / always 2.0× gated); T7 arena Δ 0 |
| `tests/grad_ops_v135.krn`, `tests/test_v135_bad_grad_u.krn` | tests / negative | 6 `@grad` fns (dh 8/16/32/64, chain rmsnorm→scale→mse, scale→mse; all 8 inputs) verify-grad max abs err 7.699e-5 < 1e-3 (section 3 and standalone in section 48); negative fixture: `shape mismatch in cfdn_scan: u must be [H=4, dh=16], got [4, 8]`; v1.34 `test_v134_grad_inferonly.krn` now accepted |
| `run_tests.py` section **[48/48]** | suite 48/48 | compile-fail 61/61; `compiler/__init__.py` 1.35.0; `harness/bench_v135_cfdn.py` → `benchmarks/v1350_release_results.json` |

#### v1.34.0 additions (Context-First DeltaNet scan `cfdn_scan` — vector-first update + learned origin, `runtime/kerna.h`, `compiler/{sema,codegen,memplan,autodiff}.py`, `tests/run_tests.py` section 47)

| API / symbol (v1.34.0) | kind | Behaviour |
|---|---|---|
| `cfdn_scan(q, k, v, eb, ww, wd, theta, u, H) -> [T, H*dh]` | builtin (inference-only) | `q,k,v,eb,ww,wd` `[T,D]` (channel-wise erase/write/decay gate logits, same conventions as `gdn2_scan`); `theta` `[H,1]` (origin weight logit, `ρ = σ(θ)/8`); `u` `[H,dh]` (raw origin, `μ = u/(8√(1+‖u‖²))`); `H` positive integer literal; `D = H*dh`, `dh ≤ 64`; output `[T,D]` per-head RMSNorm of the raw readout |
| `kerna_cfdn_scan(ctx, out, q, k, v, eb, ww, wd, theta, u, H)` | runtime entry | validates T/H/dh/theta/u shapes (`kerna_fatal`), dispatches per head (`ctx->pool` when `H > 1` and `T·H·dh² ≥ 200,000`) |
| `kerna_cfdn_head_params` | helper | per-head `rho`, `s`, `c`, `mu[0..dh)`, `mu2` from `theta[h]`, `u[h]` |
| `kerna_cfdn_head_scalar` | scalar kernel (dh 1..64) | 2-pass decay-folded scalar recurrence; `S[64×64]`, `m[64]`, chunk buffers on stack (0 arena bytes) |
| `kerna_cfdn_head16_avx512` | AVX-512 dh=16 kernel | 16 state rows + `m` in named zmm registers; 4-way accumulators for `pred`/`oA`; block precompute 16 tokens |
| `kerna_cfdn_head{32,48,64}_avx512` (`KERNA_CFDN_DEFINE_WIDE_AVX512`) | AVX-512 wide kernels | 2-pass L1-tiled state, `m` in W = dh/16 zmm; chunk 16 (dh32) / 8 (dh48/64) |
| `kerna_cfdn_pre_avx512` | block precompute | per token: L2 norms (`kerna_fsqrt_nan`/`kerna_rb_fdiv`), 3 vector sigmoids, `BK = (b⊙addr)⊙a`, `QR = scale·(s a)⊙(q−μ)`, `AA = a`, `UPD = addr/κ`, `WV = w⊙v`, scalars `CB = cβ`, `CINV = c/κ`, `RC = scale·s(addr·(q−μ))/κ`, `FR = 1 − c²β/κ`, `CR = scale·c` |
| `recurrence` | math | `δ = w⊙v − (S̄ᵀe + cβm)`; `m ← m + (c/κ)δ` (vector first); `δ_rem = (1 − c²β/κ)δ`; `S ← S̄ + (addr/κ)δ_remᵀ`; `o = (sSᵀ(q−μ) + cm)/√dk`; collapse `θ→−100, u=0` ⇒ `gdn2_scan` |
| `tests/test_v134_cfdn.c` | C test + bench | 81 checks default/scalar, 76 quick: T1 float64 paper-recurrence rel L2 ≤ 2.19e-7 (16 fixtures dh 16/32/48/64 × T 1/5/13/17/37 × H 1/2/3/4), T2 collapse ≤ 1.55e-7, T3 scalar-vs-AVX ≤ 2.33e-7, T4 extreme θ/u 1.27e-7, T5 pool 4T-vs-1T 0.0, T6 paired median bench vs `gdn2_scan` (5 arms), T7 arena Δ 0; 3 env modes + NO_PTHREAD |
| `tests/test_v134_ops.krn`, `tests/test_v134_parity.py`, `tests/test_v134_arena.krn` | tests | 9 fixtures / 35 keys (collapse rel² 6.6e-15 vs gdn2, 1.2e-14 vs gdn_scan; scalar-vs-AVX 2.13e-6; 1T 0.0); NumPy float64 11 rows worst rel L2 1.58e-7; `arena_peak()` 28,992 B == memplan |
| `tests/test_v134_grad_inferonly.krn`, `tests/test_v134_bad_theta.krn` | negatives | `@grad` rejects `cfdn_scan` ("cfdn_scan is inference-only …"); theta shape check diagnostic |
| `run_tests.py` section **[47/47]** | suite 47/47 | compile-fail 61/61; `compiler/__init__.py` 1.34.0 |

#### v1.33.0 additions (GDN underflow bound guard + conditional FP64 fallback · chunk buffer slimming, `runtime/kerna.h`, `tests/run_tests.py` section 46)

| API / symbol (v1.33.0) | kind | Behaviour |
|---|---|---|
| `KERNA_GDN_FP64` (`auto` default / `0` / `eager` / `1`) | env mode | `auto`: FP32 chunk + underflow bound guard; `0`: pure FP32 (guard off); `eager`: FP64 for every underflow-flagged chunk (the behaviour the bound replaces); `1`: whole scan in FP64 (double state for all T); `kerna_gdn_fp64_reset_mode()` re-reads it |
| `kerna_gdn_fp64_stat(which)` / `kerna_gdn_fp64_reset_stats()` | stats | 0 gated chunks, 1 underflow-flagged chunks, 2 FP64 recomputed chunks, 3 always-FP64 chunks (atomic adds; scans may run on the worker pool) |
| `kerna_gdn_fp64_scan(is_gdn2, q, k, v, g0, g1, g2, out, T, D, H, dh, h, chunk)` | FP64 baseline | whole-sequence double recurrence of one head (folded: QA=qhat·a, BK=b·khat·a, KH=khat, WV=w·v / beta·v, QK=qhat·khat); transient heap block (dh² + 9·dh doubles) |
| `kerna_gdn_fp64_chunk(...)` | conditional fallback | recompute tokens [t0, t0+nb) in double from the chunk-start state S0 (float [dh·dh]), overwrite chunk outputs and the carried state; heap block freed before return (168 B stack frame) |
| `kerna_gdn_guard_screen` / `kerna_gdn_guard_screen512` / `kerna_gdn_guard_maxabs` | bound screen | first affected token index (prefix decay × M < 2^-126) and amp = Π_b (1 + ‖bk_b‖₁) over the affected suffix; vectorised (AVX-512) twin for the SIMD kernels |
| guard in `kerna_gdn2_v128_head{16,32,48,64}_avx512_tiled`, `kerna_gdn2_head_scalar_tiled`, `kerna_gdn_v128_head16_avx512_tiled`, `kerna_gdn_v127_head{32,48,64}_avx512_tiled`, `kerna_gdn_v127_head_scalar_tiled` | kernels | chunk screen (1 vector multiply / token; gdn_scan: product of AL[b], gdn2_scan: lane-wise product of AA rows) → bound screen → FP32 chunk with TRACK=1 min-|o|/min-|err| vmin (compile-time constant: the non-flagged path is bit-identical to v1.32.0) → FP64 recompute from S0 if min < bound; S0 in a lazy `_Thread_local` heap buffer (2·dh·dh floats) |
| `KERNA_GDN_WIDE_MAX_CHUNK` = 8 | chunk buffer | dh>32 wide kernels use 8-row chunk buffers (was 16 rows padded for an 8-token chunk); `KERNA_GDN_CHUNK` / `KERNA_GDN2_CHUNK` overrides 1..8 for dh>32 |
| `AL[chunk]` scalar gate alpha | buffer slimming | `gdn_scan` v127/v128 pre1 write `AL[b] = alpha` instead of a dh-wide `AA[chunk×dh]` broadcast; `kerna_gdn_v127_step_scalar` takes the scalar alpha; `KERNA_GDN_V127/V128_WIDE_STEP(DH, W, TRACK)` read `KERNA_GDN_ALPHA(i)` |
| `tests/test_v133_gdn_guard.c` | regression + bench | 124 checks: T1 ordinary fixtures (dh 16/32/48/64 × λ {5,10,20,0.05,0.2}) gated == pure FP32 0 bytes / 0 triggers / rel L2 ≤ 2e-5; T2/T3 adversarial tails (fp32 1.00 → gated 7.5e-4–2.2e-3 = always-FP64, trigger 2/2); T5 chunk 1/3/7/default 0 bytes + NaN mask; T6 benchmark keys (`V133_SUM_*`); T7 arena + chunk-buffer mirror |
| `tests/test_v133_arena.krn` | arena probe | gdn2_scan + gdn_scan inside `arena { }`: `arena_peak()` 49,792 B == `--print-mem-plan` peak == v1.32.0 probe (Δ 0) |
| `run_tests.py` section **[46/46]** (46a guard C test: default / KERNA_THREADS=1 / KERNA_SIMD=scalar / NO_PTHREAD + benchmark assertions; 46b arena probe) | suite 46/46 | compile-fail 61/61; `compiler/__init__.py` 1.33.0 |

#### v1.32.0 additions (B2 `@grad` tensor-derived scalar reject · B1 outlined `@grad` emission · B3 `load_f32`/`save_f32`/`print_tensor`, `compiler/{autodiff,codegen,sema,memplan}.py`, `runtime/kerna.h`)

| API / symbol (v1.32.0) | kind | Behaviour |
|---|---|---|
| `SSAVal.tainted`, `check_scalar_expr`, `tensor_idents` (`compiler/autodiff.py`) | planner trust check | taint: a param in `@grad(...)` is tainted; an op with any tainted input is tainted. Every scalar `let` (after `subst`) and every scalar argument position (`scale` alpha, `tensor_row`/`tensor_col` index, `tensor_slice` bounds, `layernorm` eps, `rope` period, `flash_attn_rope` args) is scanned for tensor `Ident`s: tainted → `scalar … reads tensor 'x' inside @grad, which depends on a differentiated parameter; tensor-derived scalars are folded as constants and would silently drop their gradient (use a differentiable tensor op such as tensor_row/tensor_col/tensor_slice instead)`; untainted derived tensor → rejected; untainted tensor **parameter** → allowed (constant w.r.t. grad params) |
| `Codegen.emit_grad_function_outlined`, `grad_scalar_inits` (`compiler/codegen.py`) | outlined codegen | plans with ≥ 64 non-param SSA ops: `typedef struct KernaGradLocals_<fn> { KernaTensor sN, aN; …scalars… }` on the grad stack; `KERNA_NOINLINE static void <kgrad>_hlp_f<k>(KernaCtx *ctx, KernaGradLocals_<fn> *L)` ≤ 40 forward ops each, allocating `L->sN` right before the op (`_hlp_a<k>` adjoint alloc + zero ≤ 128 values in SSA order; `_hlp_b<k>` ≤ 40 reverse ops in reverse SSA order); the entry point aliases tensor params, evaluates scalar locals, calls the helpers, sets the loss adjoint to 1 and builds `out`. < 64 ops: old straight-line emitter unchanged |
| `KERNA_NOINLINE` (`runtime/kerna.h`) | macro | `__attribute__((noinline))` on GCC/Clang, empty otherwise |
| `kerna_load_f32(ctx, path, rows, cols, out_rows, out_cols)`, `kerna_save_f32(path, t)` (`runtime/kerna.h`) | runtime I/O | plain C11 `fopen`/`fseek`/`ftell`/`fread`/`fwrite`; raw f32 host-order arrays, no header; every failure path is `kerna_fatal` with a `load_f32:` / `save_f32:` message |
| `kerna_print_tensor_n(t, n)` (`runtime/kerna.h`) | runtime print | `Tensor[r, c]{v0, …, ...}` for the first `n` elements; `kerna_print_tensor(t)` = `_n(t, 8)` |
| `tests/test_v132_b1_loop24.krn` | regression | N=24 BSEG EMA-gate `@grad` loop (408 ops): verify-grad **2.411e-5** (gate ≤ 1e-4), deterministic (diff 0), `arena_peak()` 140,160 B == memplan |
| `tests/test_v132_b2_allow.krn` | regression / positive control | scalar `let` from a non-differentiated tensor param: verify-grad **3.710e-7** (gate ≤ 1e-5) |
| `tests/test_v132_io.krn` | regression | `load_f32` → `print_tensor` (8 / 3) → `matmul` → `save_f32` → reload diff 0, saved bytes vs float64 ref 9.97e-8, 60-step `sgd` linear regression on loaded X/Y loss 0.2495 → 2.725e-4 |
| `tests/test_v132_io_{badshape,badlen,missing}.krn` | runtime-guard fixtures | runtime dims mismatch, 96-byte file for 4×8, missing file → non-zero exit + `kerna runtime error: load_f32: …` |
| `tests/test_v132_bad_grad_scalar_{at,sum,arg}.krn`, `tests/test_v132_bad_{load_shape,load_noanno,load_path,save_arg,print_tensor}.krn` | negative fixtures | 8 check-time diagnostics (line/col pinned); the 2 scalar-`let` B2 fixtures also fail `build` with the same diagnostic |
| `run_tests.py` section **[45/45]** (45a B1 runtime + memplan, 45b verify-grad, 45c diagnostics + allow control, 45d B3 roundtrip + training + runtime guards) | suite 45/45 | compile-fail 61/61; `compiler/__init__.py` = 1.32.0 |

#### v1.31.0 additions (general `tensor_slice` + P3 tensor math `exp`/`log`/`div` · `row_mean`/`col_mean` · `layernorm`, `compiler/{sema,autodiff,codegen,memplan}.py`, `runtime/kerna.h`)

| API / symbol (v1.31.0) | kind | Behaviour |
|---|---|---|
| `tensor_slice(x, r0, r1, c0, c1)` (`compiler/sema.py`, `autodiff.py`, `codegen.py`) | differentiable builtin | `[M,N]` → `[r1−r0, c1−c0]`; i32 bounds: integer-constant expressions (`+ - *`, unary ±) are folded — result shape derived automatically, compile-time error `tensor_slice range r[0:9] c[0:8] out of bounds for … (rows 0..8, cols 0..16; a non-empty half-open box is required)`; runtime bounds (ordinary loop var, scalar let, scalar `i32` param) require a result annotation (`cannot infer the result shape for tensor_slice() with runtime bounds; add a tensor type annotation (or use integer-literal bounds)`); literal slice vs wrong annotation → `tensor_slice result shape mismatch: slice gives [4, 8] but the annotation is [4, 4]`; rank-1 → `tensor_slice requires a rank-2 tensor`; in `TENSOR_OPS` + `TENSOR_RESULT_BUILTINS`; reverse `kerna_grad_tensor_slice` (scatter-ADD) |
| `exp(x)`, `log(x)` tensor overload (`compiler/sema.py` dispatch on the argument type) | differentiable builtins | tensor → elementwise `kerna_exp` / `kerna_log` (same shape; `TENSOR_OPS` + `TENSOR_RESULT_BUILTINS`, memplan guards `expr.type == tensor` so scalar `exp`/`log` stay zero-allocation libm wrappers); reverse `kerna_grad_exp(dx, dy, y)` (`y = exp(x)` forward slab) / `kerna_grad_log(dx, dy, x)` |
| `div(a, b)` | differentiable builtin | joins the `add/sub/mul` binary branch (`broadcast` shapes incl. rank-1 promotion); `kerna_bin_worker` op 3; reverse `kerna_grad_div(ctx, dA, dB, dY, A, B)` with broadcast reduction; shape error `shape mismatch in div: cannot broadcast [8, 16] with [4, 8]` |
| `row_mean(x)`, `col_mean(x)` | differentiable builtins | rank-2 required (`row_mean requires a rank-2 tensor`); `[M,N]→[M,1]` / `[M,N]→[1,N]`, double accumulators, no arena scratch; reverse `kerna_grad_row_mean` (`dx[i,:] += dy[i]/N`) / `kerna_grad_col_mean` (`dx[:,j] += dy[j]/M`) |
| `layernorm(x, eps)` | differentiable builtin | rank-2 + f32 eps (`layernorm eps must be an f32 scalar, got i32`); eps is a scalar expression substituted like `scale`'s alpha (`int32_t`/`float epsN` local in `@grad`); forward `kerna_layernorm` (per-row population variance, double accumulators); reverse `kerna_grad_layernorm` |
| `kerna_tensor_slice`, `kerna_exp`, `kerna_log`, `kerna_div`, `kerna_row_mean`, `kerna_col_mean`, `kerna_layernorm` (`runtime/kerna.h`) | runtime kernels | forward, materialised fresh slabs; kernel-side guards: `tensor_slice range out of bounds`, `tensor_slice output shape mismatch`, `row_mean/col_mean/layernorm output shape mismatch`, `… on an empty tensor` → `kerna_fatal`; scalar loops, no AVX-512 path yet |
| `kerna_grad_tensor_slice`, `kerna_grad_exp`, `kerna_grad_log`, `kerna_grad_div`, `kerna_grad_row_mean`, `kerna_grad_col_mean`, `kerna_grad_layernorm` | reverse kernels | all accumulate (`+=`) into the source adjoint; slice reverse re-checks the range in the kernel |
| `tests/test_v131_slice_ln.krn` | regression | 6 `@grad` fns (`stack_loss` 9.498e-7, `stack_flat_loss` 1.139e-6, `slice_rt_loss` 1.952e-7, `slice_overlap_loss` 1.348e-7, `ops_loss` 1.744e-6, `rowmean_loss` 4.052e-7), stacked-slice `d_ws` == 4 separate params diff 0, runtime window grad / overlap accumulation diff 0, forward diffs slice/exp/log/div 0, means ≤1.5e-8, layernorm 1.79e-7, WSMG N=24 forward loop, `arena_peak()` 119,616 B == memplan |
| `examples/stack_slice_layernorm.krn` | example | 4-layer stacked `[32,8]` weights sliced in `for j in 0..4` of `@grad` (LayerNorm + `row_mean` gate + `col_mean` + `exp/log/div`); verify 9.498e-7; `arena_peak()` 23,168 B == memplan; section-3 target (23 fixtures / 73 `@grad` fns) |
| `tests/test_v131_rt_oob.krn` | runtime-guard fixture | runtime bound (scalar let `r = 6`, `r+8 > 8` rows) passes `check`; the built binary exits non-zero with `kerna runtime error: tensor_slice range out of bounds` |
| `tests/test_v131_bad_{slice_oob,slice_empty,slice_rank,slice_noanno,slice_anno,layernorm_rank,layernorm_eps,rowmean_rank,div_bcast}.krn` | negative fixtures | 9 check-time diagnostics (not in the 61 compile-fail list) |
| `run_tests.py` sections **[44/44]** (44a runtime + memplan, 44b verify-grad, 44c negatives + runtime guard, 44d example) | suite 44/44 | compile-fail 61/61; `compiler/__init__.py` = 1.31.0 |

#### v1.30.0 additions (P2 differentiable `tensor_row` / `tensor_col` views + `reshape` + auto Boundary-Sum tie-back + scalar libm wrappers, `compiler/{sema,autodiff,codegen,memplan}.py`, `runtime/kerna.h`)

| API / symbol (v1.30.0) | kind | Behaviour |
|---|---|---|
| `tensor_row(x, i)`, `tensor_col(x, j)` (`compiler/sema.py`, `codegen.py`, `autodiff.py`) | differentiable builtins | rank-2 → `[1,N]` / `[M,1]`; i32 index expression (literal / loop var / scalar let / scalar i32 param); check-time literal bounds error; `TENSOR_RESULT_BUILTINS`; forward slab of the result type in `@grad` |
| `reshape(x)` | differentiable builtin | `[M,N]` → expected `[M',N']` (or rank-1) with `M·N == M'·N'`; error `reshape element-count mismatch: …` / `cannot infer the target shape for reshape(); add a tensor type annotation`; materialises a fresh slab |
| `sqrt/exp/log/pow/cos/tanh` | scalar builtins | libm wrappers, f32 (`sqrtf`…) or f64 (double), scalar argument positions and `@grad` scalar `let` templates |
| `kerna_tensor_row(KernaCtx*, KernaTensor* out, const KernaTensor* a, int32_t i)`, `kerna_tensor_col(..., int32_t j)`, `kerna_reshape(KernaCtx*, KernaTensor* out, const KernaTensor* a)` (`runtime/kerna.h`) | runtime kernels | forward: row memcpy, column gather, flat memcpy; `kerna_fatal` on dynamic index out of range / output shape or size mismatch |
| `kerna_grad_tensor_row(KernaTensor* dx, const KernaTensor* dy, int32_t i)`, `kerna_grad_tensor_col(..., int32_t j)`, `kerna_grad_reshape(KernaTensor* dx, const KernaTensor* dy)` | reverse kernels | scatter-ADD: `dx[i,:] += dy`, `dx[:,j] += dy`, `dx[k] += dy[k]` — weight tying falls out of accumulation |
| `tests/test_v130_views.krn` | regression | 6 `@grad` fns (`bseg_tied_loss` 5.031e-7, `bseg_untied_loss` 4.479e-7, `views_rt_loss` 2.233e-7, `flat_loss` 6.386e-7, `rowcol_loss` 1.464e-7, `temp_loss` 6.611e-7), tie-back identity max diff 0 on `d_w1`/`d_w2`, forward diffs 0, `arena_peak()` 77,888 B == memplan |
| `examples/bseg_auto_tieback.krn` | example | Boundary-Sum EMA gate with the gate built from `tensor_row`/`tensor_col` inside `@grad`; verify 5.031e-7; `arena_peak()` 25,536 B == memplan; section-3 target (22 fixtures / 72 `@grad` fns) |
| `tests/test_v130_bad_row_idx.krn`, `test_v130_bad_col_idx.krn`, `test_v130_bad_reshape.krn`, `test_v130_bad_row_rank.krn`, `test_v130_bad_reshape_anno.krn` | negative fixtures | check-time diagnostics (not in the 61 compile-fail list) |
| `run_tests.py` sections **[43/43]** (43a runtime + tie-back + memplan, 43b verify-grad, 43c negatives) | suite 43/43 | compile-fail 61/61; `compiler/__init__.py` = 1.30.0 |

#### v1.29.0 additions (P0 loop-assign slab fix + P1 `@grad` static for-unroll / scalar parameters / mutable tensor SSA, `compiler/{codegen,memplan,autodiff,sema}.py`)

| API / symbol (v1.29.0) | kind | Behaviour |
|---|---|---|
| tensor assignment inside a deeper restoring scope (`compiler/codegen.py` `gen_stmt`, `tensor_decl_depth`) | codegen rule | `X = expr` on a tensor binding declared in an enclosing scope while `len(marks) > decl_depth` (marks: `for`/`while` body, `arena { }` block) emits `if (dst.d != val.d) kerna_tensor_copy(&dst, &val);` into the binding's own slab — no rebind to the transient slab, no extra allocation, memplan numbers unchanged |
| `init_is_fresh_tensor(expr)` (`compiler/memplan.py`), used by codegen `gen_var_decl` and memplan `walk_stmt` | helper | `True` only for builtin tensor results (`TENSOR_RESULT_BUILTINS`); a `let mut X = ...` whose initializer is not fresh (identifier, helper call, field/index read) gets a dedicated slab (`kerna_tensor_alloc` + `kerna_tensor_copy`) counted in the plan, so in-loop assignment cannot mutate an aliased source (e.g. a parameter) |
| scalar `@grad` parameters `f32/f64/i32/i64/bool` (`compiler/sema.py` `register_grad`, `compiler/autodiff.py` `GradPlan.scalar_params`) | planner / codegen | non-differentiable runtime values already present in the generated `<fn>_grad` signature; only tensor params may be listed in `@grad(...)` and receive adjoints; verifier initializes scalars to 0.75 / 2 / true and skips them in FD; `memplan.verifier_peak` counts tensor params only |
| scalar `let` bindings (`autodiff.py` `env_scalar` + `subst`) | planner | compile-time expression templates substituted into scalar argument positions (`scale(x, 1.0 - beta)`); `mut` scalars rejected with `@grad scalar bindings must be compile-time constants: use 'let' (no 'mut')` |
| static `for k in a..b { ... }` unroll (`autodiff.py` `const_int`, `process_block`; `MAX_GRAD_UNROLL = 4096`) | planner | integer-constant bounds (literals, constant arithmetic, `i32` scalar lets; runtime parameters rejected: `static 'for' range inside @grad must be an integer constant expression`); loop var substituted as `IntLit` into scalar expressions (incl. `i2f(k)`); nested unroll; block-scoped shadow/restore |
| `let mut` tensor reassignment (`autodiff.py` `process_stmt` `Assign`) | planner | each `=` appends a new SSA value and updates `var_ssa[name]`; loop chains / residual stacks become SSA DAGs; gradients accumulate through the existing reverse sweep; compound assignment rejected |
| `sema.validate_grad_body` → `autodiff.build_plan` | sema | `kernac check` runs the planner so check and build diagnostics agree; the inference-only message text / line positions used by `grad_fail_*` checks are preserved |
| `tests/test_v129_mut_loop.krn` | P0 regression | probe24 (`s_mid -24.839468` → `s_after_later_alloc -24.839468`, `x0_after == s0`, `max_abs(X, 2·X0) == 0`), probe15 NS5 (`sum1 == sum2 == 4.35213515`, maxdiff 0), nested 2.25×, arena 8×, runtime loop 1.5⁴×, helper-call init 2× (source untouched); `arena_peak()` 62,464 B == memplan |
| `tests/test_v129_grad_loop.krn` | P1 regression | 5 `@grad` fns — `bseg_loop_loss` (`for 0..4` Boundary-Sum EMA gate, `beta`/`invT` scalars, scalar lets) **5.961e-7**, `bseg_flat_loss` straight-line twin **4.751e-7** (loop vs flat bit-identical: loss equal, all 8 gradient diffs 0), `wsgm24_loss` (`for 0..24` unroll, `i2f(j)` scalar let, pre-loop `wt = transpose(w1)`) **2.312e-6**, `nested_loss` (2×3) **9.187e-7**, `scaled_loss` **9.170e-7**; `arena_peak()` 148,928 B == memplan |
| `examples/bseg_grad_loop.krn` | example | Boundary-Sum EMA Gate `@grad` with `for j in 0..2`, scalar `beta`/`invT` and `let T: f32 = 0.3`; `verify-grad` 5.151e-7; `arena_peak()` 24,576 B == memplan; added to the section-3 verify-grad targets (21 fixtures / 71 `@grad` fns) |
| `tests/test_v129_bad_loop_bound.krn`, `tests/test_v129_bad_scalar_mut.krn` | negative fixtures | check-time diagnostics (not in the 61 compile-fail list): runtime-param loop bound → `integer constant expression` (`:6:`); `mut` scalar → `compile-time constants` (`:5:`) |
| `harness/bench_v129_wide_step.c`, `benchmarks/v1290_wide_unroll_experiment.json` | bonus bench (rejected) | wide-head 2-pass step partial unroll ×2 vs v1.28 `KERNA_GDN_V128_WIDE_STEP`: v0/v1 ratio dh32 1.002/1.003/1.011, dh48 0.986/0.981/0.960, dh64 0.934/0.940/0.928 (T=128/256/512) → rejected (register pressure); runtime unchanged |
| `run_tests.py` sections **[42/42]** (new 42: 42a P0, 42b P1 verify-grad + run, 42c negatives) | suite 42/42 | compile-fail 61/61; `compiler/__init__.py` = 1.29.0 |

#### v1.28.0 additions (fused batch precompute + WaveFit mixed-length KV-decode split scheduler, `runtime/kerna.h`, `runtime/kerna_wavefit.h`)

| API / symbol (v1.28.0) | kind | Behaviour |
|---|---|---|
| `KERNA_GDN_V128_PRE2(BITS, DH)` / `KERNA_GDN_V128_PRE1(BITS, DH)` macros → `kerna_gdn_v128_pre2_16/32/48/64`, `kerna_gdn_v128_pre1_16/32/48/64` | `static inline` | dh-specialized single-pass block precompute: `W = dh/16` compile-time, q/k zmm loaded once (norm + scale), same buffer layout `QA/KH/BK/AA/WV/QK` and identical v1.27 arithmetic (`kerna_fsqrt_nan`, `kerna_rb_fdiv`, `kerna_gdn_v127_sigmoid512` with NaN-preserving `kerna_clamp512_nan`) |
| `kerna_gdn2_v128_head{16,32,48,64}_avx512_tiled`, `kerna_gdn_v128_head{16,32,48,64}_avx512_tiled` (dh16 carries `float *Sio`), `KERNA_GDN_V128_WIDE_STEP(DH, W)` | `static`, `KERNA_NOINLINE` | v1.27 folded 2-pass kernels with the v128 precompute inlined; identical state math |
| `kerna_gdn_v127_enabled()` / `kerna_gdn_v127_force(int)` | int / void | same-binary toggle: env `KERNA_GDN_V127=1\|on` or `force(1)` restores the frozen v1.27.0 kernels (`force(0)` = v1.28); dispatch: `gdn2_scan` all dh and `gdn_scan` dh16 → v128, `gdn_scan` dh32/48/64 → frozen v1.27 kernels (v128 inlined measured 0.82–0.90× → rejected) |
| `kerna_gdn_tree_step16_avx512` | static | follows the scan dispatch (v128 vs v127) so a chain tree stays bit-identical to sequential `gdn_scan` (0 bytes) |
| `KERNA_WF_PAGE` (128), `KERNA_WF_MAX_B` (64), `KERNA_WF_MAX_SLOTS` (32), `KERNA_WF_MAX_SPLITS` (64), `KERNA_WF_MAX_CTAS` (1024), `KERNA_WF_MAX_CAND` (128), `KERNA_WAVEFIT_V128` | constants | `runtime/kerna_wavefit.h` (included last by `runtime/kerna.h`) |
| `KernaWaveFitCfg` `{B, L, H, W, t_fix, t_page, t_red, max_splits}` / `KernaWaveFitPlan` `{policy, K, Pmax, S_uniform, nsplit, ncta, nwave, t_fix, t_run, t_red, t_hat, pages_mean, pages_max, balance}` / `KernaWfCta` `{seq, split, hkv, p0, p1, slot}` | structs | scheduler inputs / chosen plan / CTA task with slot assignment |
| `kerna_wavefit_pages(L)` | int | `ceil(L/128)` |
| `kerna_wavefit_build(cfg, splits, order_prop, ctas, max_ctas, slot_load, slot_pages)` | int | balanced page carve into exactly `S_i` non-empty splits, greedy list-scheduling over the `W` slots (longest split first when `order_prop`, batch order otherwise); returns ncta or -1 |
| `kerna_wavefit_eval(cfg, splits, order_prop, plan)` | int | `ncta`, simulated makespan `t_run` (per-CTA `t_fix + t_page*pages` inside the slot loads), `t_red = t_red * Σ (S_i-1) H`, `t_hat = t_run + t_red`, `pages_mean/pages_max/balance` |
| `kerna_wavefit_plan(cfg, policy, plan, splits)` | int | `policy 0` uniform only, `1` proportional only, `2` auto (both families); budgets `{1,2,3,4,6,8,12,16,24,32}`, skip `K < ceil(B/floor(W/H))`, proportional `Pmax` by binary search (smallest ≥ 2 fitting the budget), candidates de-duplicated; **fewest CTAs among candidates within 1.5 % of the best `t_hat`** |
| `kerna_wavefit_build_plan(cfg, plan, splits, ctas, max_ctas, slot_pages)` | int | CTA list for a chosen plan (proportional plans ordered longest split first) |
| `KernaWaveFitDecode` `{B, HQ, HKV, DH, DKV, scale, q, kc, ka, vc, va, L, out}` | struct | batch decode inputs: pc4 key/value codes `[P*128][DKV/2 bytes]` + aux `[P][DKV]` f32 words (low16 f16 scale, high16 f16 zero), GQA `HQ % HKV == 0`, `DKV == HKV*DH` |
| `kerna_wavefit_decode(ctx, dec, ctas, ncta, nslots, splits, stats)` | int | runs the static slot schedule on the Kerna pool (`kerna_pool_run_n`), per-CTA partial `(m, l, acc[DH])` per query head (pc4 fused key dot, zero-point folded value accumulation with online-softmax page rescale), log-sum-exp merge across splits; fills `KernaWfRunStats` `{wall_us, slot_us[W], ncta, nsplit, nslots, balance_measured}` (planned balance comes from the plan) |
| `kerna_wf_quant_pages`, `kerna_wf_dequant` | static | pc4 page quantize (`kerna_pc4_quant_group`, tail page over its own rows) / dequantize helpers for tests and benches |
| `tests/test_v128_fused_pre.c` | 226/226 checks | toggle audit v1.28↔v1.27 (0 bytes on bit-identical arms, ≤ 2 ULP on `gdn2` dh64 / `gdn1` dh16, worst rel L2 7.6e-8), f64 parity grid (worst rel L2 2.004e-7 / 2.364e-7), NaN mask identical + head-local, chunk sweep 0 bytes, pool vs 1T 0 bytes, dh16 tree chain 0 bytes, precompute-buffer identity, 3 env modes + NO_PTHREAD |
| `tests/test_v128_wavefit.c` | 3310/3310 checks | scheduler invariants (feasibility, `S_i = ceil(P_i/Pmax)`, Pmax minimality, uniform clamp, accounting, auto within 1.5 %, fewest-CTA tie rule, invalid input), split-KV decode vs f64 over 8 GQA configs × 12 tail lengths × splits {{1,2,3,7}} + 4 mixed batches × 3 policies (worst rel L2 1.085e-5), split invariance ≤ 1e-5, 1T vs 4T bit-identical, edges (zero kv/q, large logits, DH 48/24), run stats, 3 env modes + NO_PTHREAD |
| `tests/test_v128_parity.py` | NumPy f64 parity | 36 GDN arms in 4 modes (default / `KERNA_GDN_V127=1` / `KERNA_SIMD=scalar` / `KERNA_GDN_V126=1`): worst rel L2² 2.879e-14, default-vs-v1.27 6.55e-15; 21 WaveFit arms (3 plans × 7 configs): worst rel L2 6.33e-6 |
| `harness/bench_v128_fused_pre.c`, `harness/bench_v128_wavefit.c`, `harness/bench_v128_release.py`, `benchmarks/v1280_release_results.json` | bench | Part 1 interleaved in-process pairs (21 pairs × 200 µs, 1T, 32 arms): 16–20/32 faster, 0 slower; `gdn2` dh16 ×1.028, dh32 ×1.004, dh48 ×1.182, dh64 ×1.188, `gdn1` dh16 ×1.028, dh32/48/64 ×1.000; worst chk diff 1.64e-7. Part 2: 4 mixed-length batches, 4 threads, 31 reps: skew 8-seq 1-KV-head batch ×1.66–1.79 vs uniform default (balance 0.52 → 0.97), ≈×1.00 vs uniform-best with fewer CTAs, rel L2 ≤ 9.0e-6 |
| `run_tests.py` sections **[41/41]** (41, 41b, 41c) | suite 41/41 | 41 = `test_v128_fused_pre.c` + `test_v128_wavefit.c` (3 env modes + NO_PTHREAD, key parity), 41c = `tests/test_v128_parity.py`; compile-fail 61/61; `compiler/__init__.py` = 1.28.0 |

#### v1.27.0 additions (GDN 2-pass fusion — decay-folded gates + register-resident state + NaN-preserving clamp, `runtime/kerna.h`)

| Signature (informal) | Result | Notes |
|---|---|---|
| `kerna_clamp512_nan(x, lo, hi)` (v1.27.0) | `__m512` | NaN-preserving range clamp: inline asm `vmaxps %x, lo, lo` / `vminps %v, hi, hi` (bound first so x86 MAXPS/MINPS return the NaN second source). `_mm512_max_ps/min_ps` lowered to symmetric `llvm.maxnum` swallowed NaN under `-ffast-math` (measured) |
| `kerna_clamp_f_nan(x, lo, hi)` (v1.27.0) | f32 | scalar NaN-preserving clamp via asm `maxss`/`minss` with the bound in the destination; used by `kerna_sigmoidf` and `kerna_gdn2_expf` |
| `kerna_fsqrt_nan(x)` / `kerna_rb_fdiv(a, b)` (v1.27.0) | f32 | exact IEEE `sqrtss` / `divss` inline asm (fast-math had lowered `sqrtf` to rsqrt+NR in one context and `1.0f/nk` to an inexact reciprocal, splitting bit-identical kernel pairs) |
| `kerna_exp512` (v1.27.0 semantics) | `__m512` | clamp now `kerna_clamp512_nan(x, -88, 88)` (NaN-preserving; finite bits unchanged) |
| `kerna_sigmoidf`, `kerna_gdn2_sigmoidf`, `kerna_gdn2_expf` (v1.27.0 semantics) | f32 / `__m512` | NaN input → NaN output (clamp via `kerna_clamp_f_nan`; removed the `x < -88 → 0` branch that returned finite on NaN) |
| `kerna_gdn_v127_exp512` / `kerna_gdn_v127_sigmoid512` (v1.27.0) | `__m512` | gate exp without the underflow mask + rcp14 sigmoid, bit-identical to `kerna_gdn2_sigmoid512` for non-NaN inputs (2066 probes, 0 mismatches), NaN-propagating |
| `kerna_gdn_chunk(dh)` (v1.27.0) | int | `KERNA_GDN_CHUNK` override 1..16 (dh≤32 default 16, dh>32 default 8) |
| `kerna_gdn_v127_pre2_avx512` / `kerna_gdn_v127_pre1_avx512` (v1.27.0) | static | decay-folded block precompute: `QA = q̂·a`, `BK = (b·k̂)·a`, `AA = a`, `KH = k̂`, `WV = w·v`, `QK = q̂·k̂` (pass 1 reads `S_old` only) |
| `kerna_gdn2_v127_head{16,32,48,64}_avx512_tiled` / `kerna_gdn_v127_head{16,32,48,64}_avx512_tiled` (v1.27.0) | static, `KERNA_NOINLINE` | fused 2-pass state kernels: `pred = Σ BK·S`, `oA = Σ QA·S`, `err = WV − pred`, `o = oA + QK·err`, `S' = a·S + k̂·err` (4 vector ops/element/token). dh16: 16 named zmm state rows for the whole T loop, 4-way p/u accumulators; dh32/48/64: 2-pass L1-tiled, row-pair accumulators. `gdn_scan` dh16 carries `float *Sio` (optional in/out state for the T=1 tree step) |
| `kerna_gdn_v127_head_scalar_tiled(..., float *Sio)` (v1.27.0) | static | folded 2-pass row-major scalar `gdn_scan` kernel (was 4-pass column-strided); `Sio` in/out state for the T=1 scalar tree step |
| `kerna_gdn2_v127_worker`, `kerna_gdn_v127_worker`, `kerna_gdn_v127_scan` (v1.27.0) | static | dispatch: `kerna_gdn_scan` → v1.27 scan unless `KERNA_GDN_V126=1`; `kerna_gdn2_scan` → v1.27 kernels when tiled and not V126; scalar `gdn2_scan` falls back to the unchanged v1.16 `kerna_gdn2_head_scalar_tiled` (folded scalar gdn2 measured 0.88–0.96× → rejected) |
| `kerna_gdn_v126_enabled()` (v1.27.0) | int | `KERNA_GDN_V126=1\|on` → frozen v1.26.0 kernels of both ops in the same binary (paired A/B) |
| `kerna_gdn_tree_step16_avx512` / `kerna_gdn_tree_enter` dh=16 branch (v1.27.0) | static | tree dh=16 node step calls the v1.27 `gdn_scan` kernel with `T=1, chunk=1, Sio=S` (AVX) or `kerna_gdn_v127_head_scalar_tiled` (scalar) → chain tree **bit-identical to sequential `gdn_scan`** (0 bytes) in both modes |
| `tests/test_v127_fold_gdn.c` (v1.27.0) | 181/181 checks (5 env modes + NO_PTHREAD) | T1 f64 parity grid both ops dh 8/12/16/32/48/64 × T 1/7/13/17/33/64 + release grid dh 16/32/48/64 × T 16/64/128/256 + pool fixtures (worst rel L2 1.676e-7 / 1.612e-7); T2 chunk sweep 1/3/7/default 0 differing bytes; T3 NaN clamp/sigmoid + kernel NaN head-local propagation dh 16/32/64; T4 gate sigmoid bit-identity; T5 collapse; T6 edges; 12 cross-mode checksum keys (default-vs-scalar 3.60e-7, default-vs-legacy 6.90e-7, 1T 0.0) |
| `tests/test_v127_parity.py` (v1.27.0) | NumPy float64 parity | 36 arms: `gdn2_scan` + `gdn_scan` × 18 shapes (release grid + tails + pool) in default / `KERNA_SIMD=scalar` / `KERNA_GDN_V126=1`; worst default-vs-f64 rel L2² **2.879e-14** / max abs 1.639e-6; default-vs-scalar 4.95e-14; default-vs-legacy 4.84e-14 |
| `harness/bench_v127_gdn_fold.c`, `harness/bench_v127_gdn_fold.py`, `benchmarks/v1270_release_results.json` (v1.27.0) | paired same-binary bench | 32 arms per suite (`gdn2_scan`/`gdn_scan` × dh 16/32/48/64 × T 16/64/128/256; H=4/2/2/1), 15 alternating rounds × 9 trials, 1T, per-round loadavg, `chk` cross-mode checksum; AVX 32/32 faster (gdn2 ×1.06–1.13, gdn1 dh16 ×2.32–2.34, wide ×10.7–12.0), scalar gdn1 16/16 faster (×1.58–3.78), scalar gdn2 16/16 unchanged (identical kernel) |
| `run_tests.py` sections **[40/40]** / 40b (v1.27.0) | suite 40/40 | section 40 runs `test_v127_fold_gdn.c` in default / `KERNA_SIMD=scalar` / `KERNA_GDN_V126=1` / legacy+scalar / `KERNA_THREADS=1` + NO_PTHREAD; 40b runs `tests/test_v127_parity.py`; thresholds updated: v17/v18 parity INT8-sum one-code boundary flip tolerance for torch, v1.18 `scalar_vs_simd` 1e-5 → 2e-5 (FD diagnostic ratio only). Compile-fail **61/61** unchanged. `compiler/__init__.py` = 1.27.0 |

#### v1.26.0 additions (GDN Tape-and-Fold speculative rollback + row-invariant reductions + position-keyed sampling, `runtime/kerna_tape_fold.h`)

| Signature (informal) | Result | Notes |
|---|---|---|
| `KernaTapeFoldTape`, `kerna_tape_fold_tape_init(&tp, k, H, dh)` / `kerna_tape_fold_tape_free(&tp)` (v1.26.0) | struct `{k, N=k+1, H, dh, cap_rows, alpha[N*H], bk[N*H*dh], err[N*H*dh]}` | `k ∈ 0..16` (`KERNA_TAPEFOLD_MAX_K`), `dh ∈ 1..64`, `H ≥ 1`; heap scratch outside the arena. Tape bytes per row = `H*(2*dh+1)*4` |
| `kerna_tape_fold_verify_ex(&tp, work, &out, &state, &q, &k, &v, &wb, &wa)` / `kerna_tape_fold_verify(&tp, …)` (v1.26.0) | void; `out [N, H*dh]` RMSNorm'ed; tape filled; `state [H, dh*dh]` **const, never written** | `q/k/v [N, H*dh]`, `wb/wa [N, H]` gate logits (sigmoid), `state` committed `S_t`. Working state = one `[H, dh*dh]` scratch (caller buffer or grow-only static). Row kernel = same math/order as `kerna_gdn_head_scalar` (per-head L2 norm, q·1/√dh, decay → pred → err → update → readout, RMSNorm) with the fixed-K-split reductions |
| `kerna_tape_fold_fold(&state, &tp, accepted)` (v1.26.0) | void; `accepted ∈ [-1, k]` | applies rows `0..accepted` (anchor + accepted candidates) to `state`: `S ← alpha_r·S` then `S[i,j] += bk_r[i]·err_r[j]` with rounded `mul_rn/add_rn`; `-1` = no-op (reject all). Rows > accepted never read. Bit-identical to the verifier working state at row accepted |
| `kerna_tape_fold_commit(&tp, &state, work, accepted)` / `kerna_tape_fold_cycle(&tp, &state, &out, &q, &k, &v, &wb, &wa, accepted)` (v1.26.0) | void | `commit`: copies the verifier working state when `accepted == k` (bit-identical to `fold(k)`), else folds (`work == NULL` forces fold). `cycle` = verify (grow-only scratch) + commit |
| `kerna_tape_fold_committed_rows(a)` (v1.26.0) | `a + 1` | accepted length a commits the anchor + a candidates |
| `kerna_tf_mul_rn / add_rn / sub_rn / div_rn` (v1.26.0) | f32 | one IEEE round-to-nearest op per helper; empty asm barriers stop `-ffast-math` FMA contraction/reassociation; `divss` for exact division |
| `kerna_tf_dot_fixed(x, w, K, wstride)` (v1.26.0) | f32 | 16 fixed lanes `lane[j & 15]`, `lane[l] = add_rn(lane[l], mul_rn(x[j], w[j*wstride]))` for j ascending, then fixed pairwise tree (`KERNA_TF_ROWINV_LANES` 16) |
| `kerna_tf_proj_rowinv(y, x, R, w, K, M)` / `kerna_tf_proj_rowinv_batched(...)` (v1.26.0) | `y [R, M] = x[R,K] @ w[K,M]` | row-invariant: each `y[r,m]` uses `dot_fixed`; batched path (8-row × column outer) gives identical bits; R arbitrary |
| `kerna_tf_pos_key_hash(seed, position, salt)` / `_u32` / `_uniform` / `_categorical` (v1.26.0) | `u64` / `u32` / f32 [0,1) / int index | pure `splitmix64` chain of `(seed, position, salt)` (negative positions allowed); `uniform = (u32 >> 8) * 2^-24`; categorical = f32 cumulative walk `u < acc`, last positive fallback |
| `KernaTapeFoldMem`, `kerna_tape_fold_mem(k, H, dh)` (v1.26.0) | struct of exact byte counts | `state_B = H*dh*dh*4`, `snapshot_per_candidate_B = N*state_B`, `snapshot_baseline_B = (N+1)*state_B`, `tape_row_B = H*(2*dh+1)*4`, `tape_B = N*tape_row_B`, `working_state_B = state_B`, `tape_fold_total_B = state_B + working_state_B + tape_B`, `ratio_per_row`, `ratio_total` |
| `kerna_tf_snapshot_bytes(N, H, dh)`, `kerna_tf_snapshot_verify(cand_states, &out, &state, &q, &k, &v, &wb, &wa, N, H, dh)`, `kerna_tf_snapshot_commit(&state, cand_states, N, H, dh, accepted)` (v1.26.0) | baseline | snapshot-per-candidate: `cand_states [(N+1)*H*dh*dh]`, chained in-place candidate states with one `memcpy` per row + one commit copy; output/state bytes identical to tape-and-fold |
| `KERNA_TAPEFOLD_V126`, `KERNA_TAPEFOLD_MAX_K` 16, `KERNA_TAPEFOLD_MAX_DH` 64, `KERNA_TAPEFOLD_MAX_ROWS` 17, `KERNA_TF_ROWINV_LANES` 16 (v1.26.0) | macros | API marker + limits |
| `tests/test_v126_tape_fold.c` (v1.26.0) | 438/438 checks (3 env modes + NO_PTHREAD) | T1 parity grid dh 8/12/16/32/48/64 × k 0/1/4/8/16 vs f64 ref + fold==work; T2 rollback/reject independence 0 bytes; T3 batch k=1..16 vs sequential decode 0 ULP; T4 fixed-K-split reduction; T5 position-keyed RNG; T6 pinned memory bytes; T7 snapshot baseline bit-identical; T8 edges; T9 cross-block == one 13-row block |
| `tests/test_v126_parity.py` (v1.26.0) | NumPy float64 parity | 7 dh × 5 k × 3 accepted lengths (35 arms) + position RNG (960 points) + fixed-reduction exact bits (36 checks); worst out 1.887e-7, fold 1.254e-7; 0 mismatches |
| `harness/bench_v126_tape_fold.c`, `harness/bench_v126_tape_fold.py`, `benchmarks/v1260_release_results.json` (v1.26.0) | paired same-binary bench | 27 arms (dh 16/32/64 × k 4/8/16 × a 0/k÷2/k), H=4, 1T, 5 alternating paired rounds × 7 trials, 3 ms target, per-round loadavg; snapshot cycle vs tape cycle + pure fold + verify only + memory bytes |
| `run_tests.py` sections **[39/39]** / 39b (v1.26.0) | suite 39/39 | section 39 runs `test_v126_tape_fold.c` in default / `KERNA_SIMD=scalar` / `KERNA_THREADS=1` + NO_PTHREAD; 39b runs `tests/test_v126_parity.py`. Compile-fail **61/61** unchanged. `compiler/__init__.py` = 1.26.0 |

#### v1.25.0 additions (TreeWY dh-dependent topology cutoff + star rule + masked-tail AVX-512 verify kernel)

| Signature (informal) | Result | Notes |
|---|---|---|
| `kerna_treewy_max_mean_depth(dh)` (v1.25.0) | int | dh-dependent mean-depth cutoff: 0 outside 8..64; 1 at dh 8/16; `15 + dh/8` at 32/48/64 (19/21/23); `9*dh/4 - 6` at 24/40/56 (48/84/120); `7*dh/4 - 4` at tail-chunk dh (17/31/45/59/73/87/101 for 12/20/28/36/44/52/60). Calibrated on `benchmarks/v1250_cutoff_probe.csv` |
| `kerna_treewy_topo_ok(&topo, dh)` (v1.25.0 semantics) | int | `valid && dh ∈ 8..64 && (max_depth <= 1 || sum_depth <= N * cutoff(dh))` — star / star forest rule first |
| `kerna_treewy_decide(N, dh, parents)` (v1.25.0) | int | full rule: mode 1 → 1, mode 2 → 0, guard false → 0, mode 3 (`guard\|legacy`) → 1, `parents == NULL` → `dh >= 32`, else `kerna_treewy_topo_ok` |
| `kerna_treewy_use(N, dh)` (unchanged shape-only gate) | int | env force/off, else `guard(N,dh) && dh >= 32` (conservative without parents[]) |
| `KERNA_TREEWY_STAR_MIN_DH` 8, `KERNA_TREEWY_MIN_DH` 32, `KERNA_TREEWY_V125` (v1.25.0) | macros | star-rule minimum dh, shape-only gate width, API marker; `KERNA_TREEWY_MAX_MEAN_DEPTH` removed (flat cutoff) |
| `kerna_treewy_f32_verify_avx512(...)` (v1.25.0) | f32 verify kernel, dh % 8 == 0 | the v1.24.0 loop structure (plain 8-lane loads/stores) in its own clone; selected by `kerna_treewy_state_verify` when `KERNA_HAS_AVX512 && kerna_simd_enabled() && dh % 8 == 0` |
| `kerna_treewy_f32_verify_avx512_tail(...)` (v1.25.0) | f32 verify kernel, any dh 8..64 | AVX-512VL masked 256-bit tail chunk (`_mm256_maskz_loadu_ps` / `_mm256_mask_storeu_ps`), same chunk-outer S0 pass + fused ancestor walk; selected for `dh % 8 != 0`; bit-identical to the scalar template for every dh 1..64 |
| `kerna_treewy_f32_commit_avx512(...)` (v1.25.0) | f32 commit kernel, dh % 8 == 0 only | selected only when `(dh & 7) == 0`; tail dh keeps the scalar `kerna_treewy_f32_commit` (masked-AVX tail commit measured 2.3–3.2× slower — rejected) |
| `runtime/kerna_treewy_avx.inl` (v1.25.0) | included twice | kernel template parameterized by `KERNA_TWY_AVX_TAIL` (0 full chunk / 1 masked tail) + `KERNA_TWY_AVX_SUF`; commit generated for the full-chunk clone only |
| `tests/test_v125_treewy_cutoff.c` (v1.25.0) | 18/18 checks (6 env modes + NO_PTHREAD) | T1 cutoff table + topo_ok boundary chain(2·cut+1)/chain(2·cut+2) at 15 dh + star rule; T2 32-case decide/use table incl. star55/56 dh=8 guard boundary; T4 dispatcher e2e on 20 boundary arms (memcmp + ≤1e-6 vs f64 ref); T5 AVX full/tail clones vs scalar for every dh 1..64 (out/U/khat/g/commit/zero-state0) |
| `tests/test_v125_parity.py` (v1.25.0) | NumPy float64 parity | 12 shapes × 15 dh (8..64) × 5 env modes = 180 arms; worst auto 2.006e-7, path mismatches 0/900, auto flips vs v1.24 rule 59/180 |
| `harness/bench_v125_treewy_cutoff.c`, `harness/bench_v125_treewy_cutoff.py`, `benchmarks/v1250_release_results.json` (v1.25.0) | paired bench | same C source built against the v1.24.0 runtime (git tag export) and v1.25.0; 11 alternating rounds × 7 trials, 35 arms, per-round loadavg; paired ratios + paired AVX-vs-scalar kernel + regret |
| `benchmarks/v1250_cutoff_probe.csv` (v1.25.0) | calibration probe | 262 rows: chain sweep 16..400 × dh 12..64 + star/branching dh 8/16, TreeWY vs snapshot medians, mean/max depth, loadavg |
| `run_tests.py` sections **[38/38]** / 38b (v1.25.0) | suite 38/38 | section 38 runs `test_v125_treewy_cutoff.c` in default / KERNA_TREEWY=0 / 1 / guard / KERNA_SIMD=scalar / KERNA_THREADS=1 + NO_PTHREAD; 38b runs `tests/test_v125_parity.py`. Compile-fail **61/61** unchanged. `compiler/__init__.py` = 1.25.0 |

#### v1.24.0 additions (TreeWY dh×topology auto dispatch + AVX-512 f32 kernel)

| Signature (informal) | Result | Notes |
|---|---|---|
| `KernaTreeWYTopo`, `kerna_treewy_topo(N, parents_f32)` (v1.24.0) | struct `{N, nroots, max_depth, sum_depth, mean_depth, valid}` | O(N) depth pass (`depth[t] = depth[parent]+1`, root 0 = strict ancestors); 1024-int stack array, malloc fallback for N > 1024; `valid=0` on non-integer / `p >= t` parents |
| `kerna_treewy_topo_ok(&topo, dh)` (v1.24.0) | int | `valid && dh >= 32 && sum_depth <= 20·N` |
| `kerna_treewy_use(N, dh)` (v1.24.0 semantics) | int | shape-only gate: env force/off, else `guard(N,dh) && dh >= 32` (topology lives in `decide`) |
| `kerna_treewy_decide(N, dh, parents)` (v1.24.0) | int | full rule: mode 1 → 1, mode 2 → 0, guard false → 0, mode 3 (`guard\|legacy`) → 1, dh < 32 → 0, `parents == NULL` → 1, else `kerna_treewy_topo_ok` |
| `kerna_treewy_mode()` (v1.24.0) | int | `KERNA_TREEWY`: unset/other = 0 auto, `1\|on\|treewy` = 1, `0\|off\|snapshot` = 2, `guard\|legacy` = 3 |
| `KERNA_TREEWY_MIN_DH` 32, `KERNA_TREEWY_MAX_MEAN_DEPTH` 20, `KERNA_TREEWY_V124` (v1.24.0) | macros | latency dispatch constants + API marker for harnesses that compile against both v1.23.0 and v1.24.0 |
| `kerna_treewy_f32_verify_avx512(out, U, khat, g, q, k, v, wb, wa, parents, state0)` (v1.24.0) | f32 runtime kernel | selected by `kerna_treewy_state_verify` when `KERNA_HAS_AVX512 && kerna_simd_enabled() && dh % 8 == 0`; chunk-outer f64 zmm accumulators, one-sweep S0 pass (2-chunk unroll), fused ancestor walk, f32-rounded self term; bit-identical to the scalar template on the test fixtures |
| `kerna_treewy_f32_commit_avx512(S_out, U, khat, g, parents, state0, accepted_node, N, H, dh)` (v1.24.0) | f32 commit kernel | selected by `kerna_treewy_state_commit` on the same condition; bit-identical to the scalar commit template |
| `kerna_gdn_verify_tree_wy` dispatcher state (v1.24.0) | grow-only static `U`/`khat`/`g` | no per-call malloc/free; single-threaded like the v1.4.0 scratch buffers |
| `tests/test_v124_treewy_dispatch.c` (v1.24.0) | 25/25 checks (6 env modes + NO_PTHREAD) | T1 topo stats/invalid/chain2000 heap, T2 decision table + guard boundaries N=991/992 dh=32, N=4031/4032 dh=64, T4 dispatcher memcmp-identical to the reported kernel + ≤1e-6 vs f64 ref, T5 AVX vs scalar verify (incl. dh 8/16/24 + zero-state0 + odd dh 12/20), T6 AVX vs scalar commit |
| `tests/test_v124_parity.py` (v1.24.0) | NumPy float64 parity | 9 shapes × dh 8/16/32/48/64 × 5 env modes (auto, =1, =0, =guard, SIMD=scalar), rel L2 ≤ 1e-6, pinned path expectations — worst auto 1.998e-7, path mismatches 0/225 |
| `harness/bench_v124_treewy_dispatch.c`, `harness/bench_v124_treewy_dispatch.py`, `benchmarks/v1240_release_results.json` (v1.24.0) | paired bench | same C source built against the v1.23.0 runtime (git tag export) and v1.24.0; 5 alternating rounds × 15 trials, 32 arms (20 main + 12 topology), 20 memory rows, per-round loadavg; paired ratios + paired AVX-vs-scalar kernel + regret |
| `run_tests.py` sections **[37/37]** / 37b (v1.24.0) | suite 37/37 | section 37 runs `test_v124_treewy_dispatch.c` in default / KERNA_TREEWY=0 / 1 / guard / KERNA_SIMD=scalar / KERNA_THREADS=1 + NO_PTHREAD; 37b runs `tests/test_v124_parity.py`. Compile-fail **61/61** unchanged. `compiler/__init__.py` = 1.24.0 |

#### v1.23.0 additions (TreeWY snapshot-free GDN tree verification, `runtime/kerna_treewy.h`)

| Signature (informal) | Result | Notes |
|---|---|---|
| `kerna_treewy_state_init(&st, N, H, dh)` / `kerna_treewy_state_free(&st)` | `KernaTreeWYState` (U, khat, g) | f32 working state, `N ≥ 1`, `H ≥ 1`, `dh ∈ 1..64`; malloc'd (heap scratch, outside `arena_peak()`). f64 reference state `KernaTreeWYStateF64` + `kerna_treewy_state64_init/free` |
| `kerna_treewy_state_verify(&st, out, q, k, v, wb, wa, parents, state0)` | void, `out [N, H*dh]` RMSNorm'ed | forced TreeWY f32 (ignores env/guard). Same contract as `gdn_verify_tree`: `q/k/v [N, H*dh]`, `wb/wa [N, H]` gate logits (sigmoid), `parents [N]` topological integer floats (`-1` root), `state0 [H, dh*dh]` (all-zero = fresh prefix). Fills `st->U`, `st->khat`, `st->g` |
| `kerna_treewy_state_commit(&st, S_out, parents, state0, accepted_node)` | void, `S_out [H, dh*dh]` | `S_a = g_a S0 + Σ_{i≼a} (g_a/g_i) k̂_i U_iᵀ` from `U`/`khat`/`g` alone (ancestor walk `a → root`, double accumulation) |
| `kerna_treewy_state64_verify(&st64, double *out, …)` / `kerna_treewy_state64_commit(&st64, double *S_out, …)` | f64 buffers | f64 instantiation (reference / high-accuracy verification) |
| `kerna_gdn_verify_tree_wy(ctx, out, q, k, v, wb, wa, parents, state0) -> int` | 1 = TreeWY, 0 = snapshot | guarded runtime entry point: `kerna_treewy_use(N, dh)` → TreeWY (alloc state, verify, free) else `kerna_gdn_verify_tree(...)` (v1.4.0 snapshot stack) |
| `kerna_treewy_guard(N, dh)` / `kerna_treewy_use(N, dh)` / `kerna_treewy_mode()` | int | guard `N < dh·(dh−1)` (dh 1..64); mode from `KERNA_TREEWY`: auto (unset) = guard [v1.24.0: guard && dh ≥ 32 && mean depth ≤ 20 for `kerna_treewy_decide` / the dispatcher, `kerna_treewy_use` = guard && dh ≥ 32 — see v1.24.0 additions], `1\|on\|treewy` = force TreeWY, `0\|off\|snapshot` = force snapshot, `guard\|legacy` = v1.23.0 guard-only auto |
| `kerna_treewy_mem_accounting(N, H, dh) -> KernaTreeWYMem` / `kerna_treewy_scratch_bytes(N, H, dh, f64)` | exact bytes struct | `snapshot_all_B = N·H·dh²·4`, `U_B = khat_B = N·H·dh·ew`, `g_B = N·H·8`, `treewy_total_B`, `fullG_extra_B = H·N²·4` (deleted G), `ratio_snapshot_over_treewy`, `guard_max_N = dh·(dh−1)−1` |
| `tests/test_v123_treewy.c` (v1.23.0) | 27/27 checks (5 env modes + NO_PTHREAD) | P1–P5 parity vs f64 sequential ref (binary_d5/quad_d3/chain32/binary_d3/forest15 × dh 8/16/32/48/64), P6 tiny-decay chain, C1/C2 commit (root/mid/leaf, both state0), G1 guard truth table, G2 dispatcher path + output, G3 concrete guard cases, M1/M2 exact bytes |
| `harness/bench_v123_treewy.c`, `harness/bench_v123_treewy.py`, `benchmarks/v1230_release_results.json` (v1.23.0) | bench | 20 latency arms (chain32/binary_d3/binary_d5/quad_d3 × dh 8/16/32/48/64, H=4, 15 trials, median+min, loadavg per arm) + 20 memory rows (store-all snapshot, TreeWY U+khat+g, TreeStack slots) |
| `run_tests.py` section **[36/36]** (v1.23.0) | suite 36/36 | section 36 runs `test_v123_treewy.c` in default / `KERNA_TREEWY=0` / `KERNA_TREEWY=1` / `KERNA_SIMD=scalar` / `KERNA_THREADS=1` + NO_PTHREAD build. Compile-fail **61/61** unchanged. `compiler/__init__.py` = 1.23.0 |

#### v1.22.0 additions (tiled-only single LUT layout)

| Signature (informal) | Result | Notes |
|---|---|---|
| `lut_mat_t` (v1.22.0, `runtime/kerna_lut_mm.h`) | struct | `wt`/`wt_trows` removed; `trows` = layout row-tile height `64·lut_mm_auto_row_block(M)` (64/128/256). `w` = `nblocks·Mpad` bytes in the tiled-only layout: group b0 of 32 blocks → row tile r0 (trows rows) → block g < gc → trows rows; `off(b,r) = b0·Mpad + (r/trows)·(trows·gc) + (b−b0)·trows + r%trows`, `gc = min(32, nb−b0)`. `packed_bytes = nb·Mpad` (1.600 b/w). |
| `lut_mat_build` / `lut_mat_build_tiled` (v1.22.0) | 0 / -1 | validates all trits first (`-1/0/+1`), then writes the packed bytes sequentially in the tiled layout into one `aligned_alloc64(nb·Mpad)` buffer; `lut_mat_build_tiled` = alias (same build). `lut_mm_compact()` / `lut_mat_make_tiled()` removed. `lut_mat_off(m,b,r)` = the byte offset helper for scalar oracle / scalar LUT / unpack. |
| VBMI3 / VBMI16 / VPERMI2W kernels (v1.22.0) | `y[M] int32` == int64 oracle | all read the tiled-only layout: per row tile `basej[j] = w + b0·Mpad + (rj/trows)·trows·gc + rj%trows` (`rj = r0 + 64j`), block stride `trows`; auto route `R==1 → r64`, `R==2 → r128`, else `stream ≤ 512 KiB → u6_r256`, else `r256` (linear stream always; no prefetch special case). `pf`/`u4pf` (next tile) guarded by `canon = (trows == 64·R)`, `pfblk` by `gg+8 < gc`. Explicit kernels with R ≠ trows/64 still correct (mismatched-R addressing). |
| `tests/test_v122_tiled_only.c` (v1.22.0) | 20/20 checks (4 env modes + NO_PTHREAD) | K1 layout byte identity vs the formula on 6 shapes (incl. nb ∤ 32, M tails) + `lut_mat_off` bijection on `[0, nblocks·Mpad)` + zero padding + unpack round-trip + `trows`; K2 11-shape sweep vs int64 oracle: ref/lut_scalar, vbmi auto/r64/r128/r256/u2/u4/u6, pf/u4pf/pfblk/r128/r64, vbmi16 auto/r64/r128/r256, avx512 auto/r64/r128/r256/ws, vbmi_ws, auto, auto_ws; K3 4096² accounting (3,358,720 B packed, 3,375,104 B + scales, 1.6016 b/w, 4.98× vs int8); K4 runtime slot N=600 K=70 (`trows 256`, partial group nb=14, `packed_bytes == nb·Mpad`, bit-exact vs scalar LUT ref). |
| `benchmarks/v122_lut.krn`, `harness/bench_v122_lut.py`, `harness/memprobe_v122.c` (v1.22.0) | bench | 26 arms (same as v121; BT128 30 reps matching the harness table). Same `.krn` built against a v1.21.0 tree export (`--baseline-root`) and v1.22.0 → modes `v121`/`lut`/`i8`/`auto` × threads 1/2/4, 7 trials rotating, `--part/--merge`, fastest-wall filter, loadavg per run. `memprobe_v122.c`: `packed_bytes`, `trows`, scale bytes, container total, v1.21-vs-v1.22 ratio, int8 ratio, VmRSS delta, roofline. Results `benchmarks/v1220_release_results.json` (+ `v1_22_0_release_bench`). |
| `run_tests.py` section **[35/35]** (v1.22.0) | suite 35/35 | section 35 runs `test_v122_tiled_only.c` (4 env modes + NO_PTHREAD); section 33/34 updated (`test_v120_lut_mm.c` 50/50, `test_v121_lut_compact.c` 25 checks). Compile-fail **61/61** unchanged. `compiler/__init__.py` = 1.22.0; memplan LUT heap halved. |

#### v1.21.0 additions (`KERNA_LUT_COMPACT=1` + thread-aware token gate)

| Signature (informal) | Result | Notes |
|---|---|---|
| `lut_mm_compact()` (v1.21.0, `runtime/kerna_lut_mm.h`) | int | `KERNA_LUT_COMPACT=1\|on\|true` (read at container build time); `lut_mat_make_tiled()` returns 0 early with `wt = NULL`, `wt_trows = 0` → `lut_mat_build_tiled` / `kerna_lut_bind` build the block-major `w` only (`packed_bytes = nblocks·Mpad`, 1.600 b/w). All VBMI kernels already handle `wt == NULL` (`u6_r256`/`r256` ≤ L2, `pf_r256` prefetch above the 1 MiB L2 gate). Bit-identical to the tiled container. |
| `kerna_lut_use(M, N, K, nth)` (v1.21.0; was `(M, N, K)` in v1.20.0) | int (1 = LUT) | `nth` = pool threads that run this call: `kerna_lut_matmul` passes `ctx->threads` only when `ctx->pool && M > 1 && work ≥ KERNA_PAR_MIN_WORK`, else 1. Default gate `M ≤ max(7, 4·nth)` (1T 7, 2T 8, 4T 16) **+ ragged int8 edge clause** `M % 8 ≥ 5 && ceil(M/8) < nth` → LUT (4T T=21–23). `KERNA_LUT_MAX_T=N` (positive) forces a fixed limit for every nth and suppresses the clause; `0` = no gate. Only applied under `KERNA_HAS_AVX512_VNNI`; lamp/shape rule unchanged. |
| `tests/test_v121_ops.krn` (v1.21.0) | 13/13 checks | T=7/8/16/17/22 × 1024² exact-trit weights; 7 env modes (default 4T, `KERNA_LUT_COMPACT=1`, `KERNA_THREADS=1`, `THREADS=1 KERNA_LUT_MAX_T=0`, `THREADS=1 COMPACT LUT_MAX_T=0`, `KERNA_LUT_MM=0`, `KERNA_LUT_MAX_T=6`) + `-mno-avx512vnni` rebuild: MSD = 0 exactly on the int8 path, 0 < MSD ≤ 1e-10 on LUT (1.78–2.01e-15); compact YSUM == tiled YSUM bit-exact at 4T and on the forced-LUT 1T pair. |
| `tests/test_v121_lut_compact.c` (v1.21.0) | 26/26 checks default, 12 lamp-off, 25 `KERNA_THREADS=1`, 25 `-DKERNA_NO_PTHREAD` | pure C11: compact `lut_mat_build_tiled` → `wt == NULL` on 6 shapes, `lut_mm_vbmi[_ws]` == int64 oracle == tiled; 1024×8192 compact large-stream (`pf_r256`, stream 1.68 MB) == oracle; slot compact `packed_bytes == nb·Mpad` vs tiled `nb·Mpad·2`, result bit-exact == scalar LUT ref == tiled; gate boundaries nth=1/2/4 + ragged clause (4T T=21–23 LUT, T=18/20/24/29 int8, 2T T=22 int8) + `KERNA_LUT_MAX_T=6/0`; real-call boundary (1T T=7 LUT / T=8 int8; 4T T=16 LUT / T=17 int8 / T=22 LUT) bit-exact vs scalar refs. |
| `benchmarks/v121_lut.krn`, `harness/bench_v121_lut.py`, `harness/memprobe_v121.c` (v1.21.0) | bench | 26 arms: decode T=1 (S512, S1024, S4096x1024, S4096, S8192x2048, S16384x512, S4096x256), boundary T=2..128 on 1024², prefill P64_4096x1024. Modes `lut` (`KERNA_LUT_MAX_T=0`), `lutc` (`+ KERNA_LUT_COMPACT=1`), `i8` (`KERNA_LUT_MM=0`), `auto`, at `KERNA_THREADS=1/2/4`, 7 trials rotating, loadavg per run, `--part/--merge` for a loaded host. `memprobe_v121.c` prints exact `slot->packed_bytes`, `wt` flag, scales, bits/weight, int8 ratio, VmRSS delta and `lut_mm_auto_predict`. Results `benchmarks/v1210_release_results.json` (+ `v1_21_0_release_bench` in `results.json`). |
| `run_tests.py` section **[34/34]** (v1.21.0) | suite 34/34 | section 34 runs `test_v121_ops.krn` (7 env modes + non-VNNI rebuild) and `test_v121_lut_compact.c` (5 env modes + NO_PTHREAD). Compile-fail list unchanged **61/61**. `compiler/__init__.py` = 1.21.0 (compiler code unchanged). |

#### v1.20.0 additions (ternary-weight 1.600 b/w LUT matmul `ternary_matmul`)

| Signature (informal) | Result | Notes |
|---|---|---|
| `ternary_matmul(x, w)` (v1.20.0, compiler builtin → `kerna_lut_matmul`) | `[M, N]` | `x:[M,K]` f32, `w:[K,N]` ternary `{-1,0,+1}` (× per-column f32 scale). LUT path when `kerna_lut_use(M,N,K)` is true (lamp on, `KERNA_SIMD` on, AVX-512 F+BW, `lut_mm_auto_pick(N,K)` = LUT, `M ≤ KERNA_LUT_MAX_T` (default 6; `0` = no limit)), else W8A8 `kerna_int8_matmul` (bit-exact `int8_quant_eval`). Inference-only. |
| `runtime/kerna_lut_mm.h` (v1.20.0, static single-header) | `lut_mm` v0.3 API (all `static`) | 5 trits/byte pack/decode (`LUT_BYTE_MIN/MAX` ±121), `lut_mat_build` / `lut_mat_build_tiled` (`w` block-major + tiled mirror `wt` in v1.20/v1.21; **v1.22.0 tiled-only**: `w` itself is the row-tile order, `wt` removed, `trows`), `lut_mm_vbmi[_r64|_r128|_r256]` radix-32 VPERMI2B kernels (+ v0.2 radix-16 `lut_mm_vbmi16*`), `lut_mm_avx512*` VPERMI2W, scalar mirror-LUT `lut_mm_lut_scalar`, `lut_mm_ref` int64 oracle, dense VPDPBUSD / I2 baselines, `lut_mm_quant_f32_to_i8` (SIMD == scalar bit-exact, `kerna_q8_round` convention), `lut_mm_e2e_{lut,dense,}_f32`, `lut_mm_auto_pick` / `lut_mm_auto_predict` / `lut_mm_auto[_ws]`, `lut_mm_ws_{init,reserve,free}`. |
| `KernaLutSlot`, `kerna_lut_get`, `kerna_lut_bind`, `kerna_lut_worker`, `kerna_lut_matmul`, `kerna_lut_use`, `kerna_lut_cleanup_all` (v1.20.0) | runtime internals | Registry keyed by `w->d` + sampled content fingerprint (`kerna_weight_fp`: K, N, 4 float bit patterns) — a stale slot (arena address reuse / tensor filled after bind) is rebuilt in place. Heap: `ceil(K/5)·round_up(N,256)` bytes (v1.22.0 single tiled container; ×2 `w`+`wt` in v1.20/v1.21) + `4N` scales per tensor, outside the arena, freed in `kerna_ctx_free`. Pool splits the M token rows; per-thread `lut_mm_ws_t[KERNA_MAX_THREADS]`. Lamps `KERNA_LUT_MM=0\|off`, `KERNA_LUT_MAX_T=N`. `KernaQ8Slot` gains the same fingerprint. |
| `compiler/{sema,codegen,autodiff,memplan}.py` (v1.20.0) | compiler | `ternary_matmul` in `BUILTIN_NAMES`; rank-2 check `[M,K] @ [K,N] → [M,N]` with the `int8_quant_eval` diagnostic text; codegen `kerna_lut_matmul(ctx, &tmp, x, w)` + `kerna_lut_bind(ctx, &w)` at the weight declaration; inference-only message; `TENSOR_RESULT_BUILTINS` entry and `--print-mem-plan` line `LUT ternary packed weights (malloc, v1.20.0)` (`lut_heap` = Σ `ceil(K/5)·round_up(N,256)·2 + 4N`; upper bound — dense-rule shapes build nothing). |
| `tests/test_v120_ops.krn` (v1.20.0) | 40 keys, 19/19 checks | C1 T=6 512², C2 odd K=513, C3 N tail 257·K=2048, C4 per-column scaled ternary (+ vs f32 `matmul`), C5 non-ternary → int8, C6 `w[4096,64]` dense rule, C7 T=4 K=N=1024 pool (work 4.2M), C8 64² tiny, C9 T=64 token gate. Default / `KERNA_LUT_MM=0` / `off` / `KERNA_SIMD=scalar` / `KERNA_THREADS=1` / `KERNA_LUT_MAX_T=0` / `KERNA_NO_PTHREAD`: LUT vs int8 max rel **7.63e-6** (`V120_C3_MAXABS`), MSD ≤ 2.4e-15, 1T vs 4T **0.0**, int8 fallback cases exact **0**, C9 = 0 by default and 1.97e-15 with `KERNA_LUT_MAX_T=0`, `arena_peak()` 4,292,608 B == plan, `arena_cap()` 4,560,896 B == auto plan. |
| `tests/test_v120_lut_mm.c` (v1.20.0) | 50/50 checks (43 with the lamp off) | pure-C11: pack/decode bijection (243), scalar mirror-LUT/kernel sweep (15 shapes, odd M/K tails, edge activations) vs int64 oracle — VBMI r64/r128/r256, v0.2 radix-16, VPERMI2W, workspace, auto all exact int32; tiled `wt` permutation + unpack round-trip; quantizer SIMD == scalar bit-exact (ties, padding, range); e2e f32 pipeline bit-exact (LUT/dense/auto/wscale, invalid-arg reject); roofline rule (1×4096, 64×4096 → DENSE; 512²+ → LUT); slot path (512² T=6, odd K, N tail, scaled ternary, non-ternary → int8, dense rule, zero col/row, pool T=4 K=N=1024, stale-slot rebuild, token gate T=64 + `KERNA_LUT_MAX_T=0`); env lamps. 5 env modes + `-DKERNA_NO_PTHREAD`. |
| `benchmarks/v120_lut.krn`, `harness/bench_v120_lut.py` (v1.20.0) | bench | 8 decode T=1 arms (D1x4096, D64x4096, B256, L512, L1024, L4096x1024, L4096, L8192x2048) + token sweep TS_T4/T6/T8/T16/T64 (K=N=1024). Same `.krn` built against the v1.20.0 runtime (env modes `auto`, `lut`=`KERNA_LUT_MAX_T=0`, `i8`=`KERNA_LUT_MM=0`) and the v1.19.0 runtime header (shim `ternary_matmul → kerna_int8_matmul`, bind calls stripped); 1T, 7 trials, rotating mode order, loadavg 1.08–1.23. Decode `i8/auto` **×1.42 / ×2.29 / ×3.36 / ×3.30 / ×3.34** (512²…8192×2048; LUT 563–678 Gop/s vs int8 192–298); T=4/6 ×2.07/×2.04; T=8/16/64 auto = int8 (forced LUT ×0.59–0.60 of int8); D1x4096/D64x4096 ×0.96–1.01 (dense rule), B256 ×1.09; checksums 0 for int8 fallback and v1.19 baseline, ≤1.17e-5 rel for LUT. |
| `tests/compile_fail/{shape_fail_ternary_matmul,grad_fail_ternary_matmul}.krn` (v1.20.0) | compile-fail | `shape mismatch in ternary_matmul: [8, 16] @ [12, 4] requires inner dimensions 16 == 12` at `:4:`; `ternary_matmul` rejected as inference-only inside `@grad` at `:5:`. Compile-fail list **61/61**; suite section **[33/33]**. |
| portability (v1.20.0) | runtime | `kerna_rb8_householder_avx512` unused `tmpv` parameter is `float *` (was `double *` receiving `ws->vt` `float[64·8]`): the runtime compiles under clang 22 (zig 0.17.1) again as well as zig 0.15.2. |

#### v1.18.0 additions (AVX-512 wide-head reverse-mode kernels for `gdn2_scan` — dh=32/48/64)

| Signature (informal) | Result | Notes |
|---|---|---|
| `kerna_grad_gdn2_scan` wide-head kernel dispatch (v1.18.0) | `dq, dk, dv, deb, dww, dwd` `[T, D]` accumulated (`+=`) | Same contract and reverse-sweep equations as v1.17.0 (no new builtin, no syntax change). `kerna_gdn2_grad_head` now dispatches: dh=16 → `kerna_gdn2_grad_head16_avx512` (v1.17.0); **dh=32 → `kerna_gdn2_grad_head32_avx512` (W=2), dh=48 → `..._48_...` (W=3), dh=64 → `..._64_...` (W=4)** (v1.18.0, `KERNA_GDN2_GRAD_DEFINE_WIDE_AVX512(NAME, DH, W)`, `KERNA_GDN2_NOINLINE`); all other dh ≤ 64 → scalar. Wide kernels: W zmm per channel vector, state rows in `__m512 S[DH*W]` / `carry[DH*W]` stack buffers (L1); forward recompute via `kerna_gdn2_pre_avx512` chunks (`kerna_gdn2_chunk(DH)`: 16 for dh≤32, 8 for dh>32) + readout identity `o = oA + (q̂·k̂) err`, saving `S_t, o_t, err_t, r_t`; reverse sweep without a `dS` matrix (pass 1: `derr = carryᵀk̂ + (q̂·k̂) do`, `dk̂_i = ⟨carry_i, err⟩ + q̂_i(do·err)`, `dq̂_i = ⟨S_t,i, do⟩`; pass 2: `dA_i = carry_i + q̂_i do − (b_i k̂_i) derr`, `da_i = ⟨dA_i, S_{t−1,i}⟩`, `dbk_i = −a_i ⟨S_{t−1,i}, derr⟩`, `carry_i ← a_i dA_i`), gates via `kerna_gdn2_sigmoid512`, per-head L2-norm chain rules with the 1e-12 clamp branch, one zmm-accumulated horizontal reduce per scalar. Scratch `T·(dh²+2dh+1)` f32/head unchanged (heap, outside the arena); arena peak unchanged. |
| `tests/grad_ops_v118.krn`, `tests/test_v118_ops.krn`, `tests/test_v118_parity.py`, `benchmarks/v118_gdn2_grad_wide.krn`, `harness/bench_v118.py` (v1.18.0) | tests / bench | `verify-grad` 7 `@grad` fns (dh=32 T=1/5/17, dh=48 T=4, dh=64 T=3/9, chain; 144 samples each) max abs err **1.002e-4** (tol 1e-3); ops 14/14 checks, 73 keys (dh=32 T=4/17, dh=48 T=3, dh=64 T=10 sums/spot values; in-kernel FD dh=32 **7.82e-6**, dh=64 **8.60e-6**; dh=32 collapse `dq/dk/dv` ≤ 4.08e-13, `(deb+dww)/dwb` 3.96e-13, `dwd/dwa` 1.61e-12; T=256 dh=32 pool path; AdamW dh=32 loss 0.03459 → 8.35e-6; `arena_peak()` 1,048,704 B == plan, `arena_cap()` 1,114,304 B == auto plan); scalar vs AVX max rel key diff **7.85e-6**; 1T vs 4T **0.0**; `KERNA_GDN2_CHUNK=3` **0.0**; `KERNA_NO_PTHREAD` max rel 2.23e-8 (only the pre-existing `gdn_scan` scalar-grad reference path `V118_COLL_DWB_SUM`; v1.18 kernel keys 0.0); parity **9/9 wide-head shapes** (dh=32 T=1/3/5/17/32, dh=48 T=3, dh=64 T=2/9/17) worst rel L2² **2.74e-12** / max abs **2.24e-7** vs float64, AVX-vs-scalar max rel **2.23e-6**; bench 1T 7 trials loadavg 3.89–3.97, D=64, dh ∈ {16,32,64} × T ∈ {32,64,128}: dh=32 fwd 5.67/11.18/22.26 vs scalar 13.77/27.12/54.01 (×2.45–2.48), `@grad` call **27.56/57.18/119.45 vs 116.98/220.39/430.55 (×4.25/3.90/3.62)**, bwd~ est 21.88/46.00/97.18; dh=64 fwd 7.71/15.40/30.69 vs 18.29/35.25/71.00 (×2.34–2.42), `@grad` call **37.53/84.53/174.23 vs 240.31/464.04/931.21 (×6.46/5.34/5.27)**, bwd~ est 29.83/69.12/143.54; dh=16 unchanged (grad ×3.60–4.18); checksum diff 0.0 (dh16/32), 1.1e-7/3.25e-7 (dh64 T=64/128). |
| `gdn2_scan` AVX-512 fast path note (v1.18.0) | — | The v1.14.0 row's "AVX-512 fast path at dh = 16" is the forward-only v1.14 description; since v1.16.0 the forward uses block-tiled AVX-512 for dh=16/32/48/64 (see v1.16.0 additions) and since v1.18.0 the `@grad` backward uses AVX-512 kernels for dh=16/32/48/64. |

#### v1.17.0 additions (static-AD backward for `gdn2_scan` — `@grad`)

| Signature (informal) | Result | Notes |
|---|---|---|
| `@grad(q, k, v, eb, ww, wd)` over `gdn2_scan(q, k, v, eb, ww, wd, H)` | generated struct `loss`, `d_q`, `d_k`, `d_v`, `d_eb`, `d_ww`, `d_wd` (only the listed params get adjoints) | `gdn2_scan` is a differentiable tensor builtin inside `@grad` functions. Forward is the same `kerna_gdn2_scan` (v1.16 block-tiled fast path / `KERNA_GDN2_TILE=0` baseline); the compiler emits `kerna_grad_gdn2_scan(ctx, &dq..&dwd, &dy, &q..&wd, H)` in the reverse sweep after the loss adjoint is seeded (`1.0`). Uses the generic static-AD slab policy: one forward slab per SSA value + one zeroed adjoint slab per value; `memplan` counts them (largest fixture `g2_pool`: 65,600 B forward + 524,352 B adjoint per call; arena peak 1,048,704 B == plan). |
| `kerna_grad_gdn2_scan` (reverse-mode kernel) | `dq, dk, dv, deb, dww, dwd` `[T, D]` accumulated (`+=`) | Per head, forward recompute saves `S_t, o_t, err_t, r_t` (`T*(dh²+2dh+1)` f32 per head in `kerna_v5_scratch_floats`, outside the arena); reverse sweep with carry `dL/dS_t`: RMSNorm back `do = r dy − (r²/dh)(dy·y) o`; `dq̂ = S_t do`; `dS = carry + q̂ doᵀ`; `derr = dSᵀ k̂`; `dk̂ = dS err`; `dA = dS − (b⊙k̂) derrᵀ`; `dbk = −A derr`; `db = dbk·k̂`; `dk̂ += dbk·b`; `da = ⟨dA, S_{t−1}⟩`; `carry ← a⊙dA`; `dv += w⊙derr`; `dww += v⊙derr·w(1−w)`; `deb += db·b(1−b)`; `dwd += da·a(1−a)`; L2-norm chain rule for `q` (scale `1/sqrt(dh)`) and `k` with the clamp branch (`raw norm < 1e-12` → norm frozen, linear term only). AVX-512 register-resident dh=16 path (16 state rows + 16 `dS` rows in zmm, `kerna_gdn2_sigmoid512` gates); scalar path for every `dh <= 64`. Pool for `T*H*dh² >= 200,000 && H > 1` (per-thread scratch slices). |
| `gdn2_scan` broadcast collapse (gradients) | — | With `eb = ww = broadcast(wb)` and `wd = broadcast(wa)` per head: `dq, dk, dv` equal `gdn_scan` static-AD gradients and `Σ_c deb + Σ_c dww == dwb` (per t, head), `Σ_c dwd == dwa`; kernel rel L2² ≤ 2.5e-12, float64 refs ≤ 1.3e-15. |
| `tests/grad_ops_v117.krn`, `tests/test_v117_ops.krn`, `tests/test_v117_parity.py`, `benchmarks/v117_gdn2_grad.krn`, `harness/bench_v117.py` (v1.17.0) | tests / bench | `verify-grad` 7 `@grad` fns (dh=8/12/16/32/64 + chain + scale; 144 samples each) max abs err 6.14e-4 (tol 1e-3); ops 13/13 checks, 61 keys (dh=8/16/32 sums/spot values, in-kernel FD max abs 1.45e-5, collapse rels, T=256 pool path, AdamW training sanity 0.02004 → 3.44e-6, ARENA_PEAK == memplan); scalar vs AVX max rel key diff 8.94e-7; 1T vs 4T 0.0; `KERNA_GDN2_TILE=0` 6.39e-7; `KERNA_NO_PTHREAD` 0.0; parity 8/8 shapes (dh 4/8/12/16/32/64, T 1/3/4/5/32) worst rel L2² 4.33e-12 / max abs 1.49e-6 vs float64, float64 FD rel-norm ≤1.21e-6 (max abs ≤4.36e-10); bench 1T 7 trials loadavg 3.61: dh16 fwd 3.19/6.32/12.67 vs scalar 14.44/29.19/58.05 µs (×4.49–4.61), grad call 21.69/42.54/85.88 vs 89.31/161.62/310.46 (×3.55–4.09), bwd~ est 18.50/36.22/73.21; dh32 fwd 5.66/11.16/22.36 vs 13.92/27.01/53.60 (×2.39–2.42), grad 108.65/202.16/397.13 vs 117.49/219.26/426.24 (×1.07, scalar grad kernel only), bwd~ est 102.99/191.00/374.78. |

#### v1.16.0 additions (block-tiled `gdn2_scan` fast path — same signature, no new builtin)

| Signature (informal) | Result | Notes |
|---|---|---|
| `gdn2_scan(q, k, v, eb, ww, wd, H)` (v1.16.0 fast path) | `[T, D]` | Same contract as v1.14.0. Block-tiled implementation: per-chunk (B=16, 8 for dh>32) block precompute into stack buffers (zero arena bytes), readout identity `o = qA + qk·err`, 4-way accumulators, register-resident dh=16, 2-pass L1-tiled state for dh=32/48/64, exact tail blocks. Runtime env toggles: `KERNA_GDN2_TILE=0|off` = v1.14.0 kernels (bit-for-bit), `KERNA_GDN2_CHUNK=1..16` = block size override. `KERNA_SIMD=scalar` selects the tiled scalar path (inline Cody-Waite exp, no libm `expf`). Head-parallel pool unchanged (`T*H*dh² >= 200,000`, `H > 1`). |
| `tests/test_v116_ops.krn`, `tests/test_v116_parity.py`, `benchmarks/v116_gdn2_tile.krn`, `harness/bench_v116.py` (v1.16.0) | tests / bench | 13/13 ops checks (38 keys): tail T=17 (dh16), T=33 (dh32), T=23 (dh48 D=96), T=19 (dh64), T=13 (dh8), T=5; pool paths T=256 dh=16 and T=192 dh=32; collapse `gdn2_scan == gdn_scan` rel L2² 2.42e-14; tiled vs v1.14.0 baseline max rel 2.14e-6 on cancelled sums (per-element ~2e-7); chunk 1/3/7 sweep 0.0; 1T vs 4T 0.0; NO_PTHREAD 0.0; arena_peak 458,752 B == plan (same tiled/base/scalar). Full-output parity 18 shapes: rel L2² vs baseline ≤4.29e-14 (max abs ≤1.73e-6), vs NumPy float64 ≤2.66e-14 (max abs ≤1.67e-6). Bench 1T 7 trials loadavg 3.11–3.18: dh16 6.48→10.79 µs/call (T=64, ×1.66) … 53.85→86.97 (T=512, ×1.56); dh32 11.11→300.46 (×27.2) … 87.84→2438.91 (×27.5); dh64 15.79→527.29 (×33.0) … 124.50→4192.26 (×33.0); tiled scalar→AVX ×4.5–4.6 / ×2.6 / ×2.4–2.5; 4T arms 5–18× slower than 1T for tiled and baseline (shared-host pool jitter, no gain claimed). |

#### v1.15.0 additions (KVarN tile variance-normalized asymmetric KV decode)

| Signature (informal) | Result | Notes |
|---|---|---|
| `flash_attn_decode_kvarn(q, k, v, kcache, vcache, kaux, vaux, kstage, vstage, pos [, period [, scale [, hq [, tile [, k_bits [, v_bits [, rotate]]]]]]])` | `[1, DQ]` | v1.15.0 KVarN KV decode (inference-only, rejected inside `@grad`). Same streaming single-token contract as `flash_attn_decode_gala_pc4` (RoPE on q/k, causal softmax over `0..pos`). Literals: `tile` (default 128, ≤ CAP), `k_bits`/`v_bits` ∈ {2,4,8} (defaults 4/2), `rotate` ∈ {0,1} (default 1 = Hadamard channel rotation). Per tile per kv head: Hadamard `1/sqrt(dh)·FWHT` of the post-RoPE keys and values → 4-iteration log-domain VarN (double recurrence) → RTN: K per channel over tile rows (`ks,kz` per channel absorb Sc, `kr` f16 per token = Sr), V per token over channels (`vs,vz` per token absorb Sr, `vc` f16 per channel = Sc); codes unsigned, packed 2/4/8 bits. Cache: `kcache [CAP, DKV*k_bits/32]`, `vcache [CAP, DKV*v_bits/32]` f32 words; `kaux [ceil(CAP/tile), HKV*(dh+ceil(tile/2))]` (per channel word = f16 ks\|kz, per token pair word = 2×f16 kr); `vaux [ceil(CAP/tile), HKV*(tile+ceil(dh/2))]` (per token word = f16 vs\|vz, per channel pair word = 2×f16 vc); `kstage/vstage [tile, DKV]` exact rotated in-flight rows. Tail: final partial tile quantized at `pos = CAP-1` with nrow = pos % tile + 1. Bit packing requires `dh*bits % 8 == 0` and `DKV*bits % 32 == 0`. AVX-512 16-dim chunks + dh=8 256-bit path + scalar; `--print-mem-plan` kvarn report counts all metadata bytes. |
| `tests/test_v115_ops.krn`, `tests/test_v115_parity.py`, `examples/kerna_infer_v115_kvarn.krn`, `benchmarks/v115_kvarn.krn`, `harness/bench_v115.py` (v1.15.0) | tests / bench / example | 29/29 ops checks (59 keys): MAIN GQA 4:2 dh=16 CAP=64 tile=16 (K4V2 0.09895, K8V2 0.09898, K4V4 0.005528, K4V4 rotate=0 0.002429, pc4 0.003451, gala_i84 f32 1.80e-7, partial-8 1.68e-14 exact stage, tile-16 0.07370), OUT10 ×10 outlier (K4V2 0.09895, rotate=0 0.002428, pc4 0.003454), NRM normal-like (K4V2 0.09383, rotate=0 0.002789, pc4 0.003923), TAIL160 tile=128 CAP=160 (t=127 0.07566 / t=159 0.09829 tail flush), dh=8/12/32 paths; scalar-vs-AVX 2.39e-7, 1T-vs-4T and NO_PTHREAD 0.0; memplan test 3,072 B (48.00 B/tok) = pc4 same tile, dh=64 tile=128 K4V2 114.0 vs pc4 136.0 B/tok; parity 54/54 (max abs diff 1.63e-4); bench 7 trials loadavg 3.46: S64 2.70 vs pc4 1.45 vs f32 0.69 µs/call (×1.86/×3.93), L256 5.58 vs 4.31 vs 2.53 (×1.31/×2.26), D64 5.84 vs 2.21 vs 1.12 (×2.67/×5.17), scalar→AVX 1.40/1.50/1.05. |

#### v1.14.0 additions (Gated DeltaNet-2 scan: channel-wise erase / write / decay gates)

| Signature (informal) | Result | Notes |
|---|---|---|
| `gdn2_scan(q, k, v, eb, ww, wd, H)` | `[T, D]` (`D = H*dh`) | v1.14.0 Gated DeltaNet-2 scan (inference-only in v1.14.0–v1.16.0; **differentiable inside `@grad` since v1.17.0** — see the v1.17.0 additions table). `q, k, v, eb, ww, wd` are rank-2 `[T, D]` tensors with identical shapes (compile-time checked); `H` is a positive integer literal, `D % H == 0`, `dh = D/H <= 64`. Per head: L2-normalized q/k (`eps 1e-12`), `q *= 1/sqrt(dh)`; channel-wise gates `b = sigmoid(eb)`, `w = sigmoid(ww)`, `a = sigmoid(wd)`; per step (state `S[i*dh+j]`, row i = key coordinate, column j = value coordinate): `A[i][j] = a_i S[i][j]`, `pred[j] = Σ_i (b_i k_i) A[i][j]`, `err[j] = w_j v_j − pred[j]`, `S[i][j] = A[i][j] + k_i err[j]`, `o[j] = Σ_i q_i S[i][j]`; output = per-head RMSNorm (`eps 1e-6`). With `eb/ww/wd` broadcast over a head's channels (`b = w = β`, `a = α`) the recurrence equals `gdn_scan`. AVX-512 fast path at `dh = 16` (`kerna_gdn2_head16_avx512`, 16 zmm state rows, 3 vector sigmoids), C11 scalar fallback otherwise; head-parallel pool for `T*H*dh² >= 200,000`. |
| `tests/test_v114_ops.krn`, `tests/test_v114_parity.py`, `examples/kerna_infer_v114_gdn2.krn`, `benchmarks/v114_gdn2.krn`, `harness/bench_v114.py` (v1.14.0) | tests / bench / example | 10/10 ops checks (23 keys: collapse fixture `gdn2_scan == gdn_scan` rel L2² 2.30e-14 maxdiff 8.72e-7; dh=8/16/32/64; T=256 pool path; scalar-vs-SIMD 5.44e-7; 1T-vs-4T 0.0; `KERNA_NO_PTHREAD` 0.0; `@grad` rejection; 4 shape compile-fail files); 23/23 NumPy float64 parity (max abs diff 7.49e-6); bench 9 trials (same binary scalar vs AVX-512, KERNA_THREADS=1, loadavg ~2.2): G2_D16 353.09 -> 23.02 µs/call (15.34×, paired median 15.40×), GDN_D16 110.41 -> 20.89 (5.28× / 5.23×), G2_D32 322.99 -> 327.81 (0.99×, scalar only), G2_D64 288.12 -> 290.69 (0.99×, scalar only); `gdn2`/`gdn_scan` default-mode paired median ×1.09; example arena_peak 191,296 B == plan, arena_cap 1,048,576 B == auto plan, collapse rel 3.66e-14, S0=3. |

#### v1.13.0 additions (Orbit r ≥ d−1 safety guard, hybrid dense→int8 state pack, i8c AVX-512 head dims)

| Signature (informal) | Result | Notes |
|---|---|---|
| `gdn_hybrid_select_mode(modes, H, r, min_rank)` | `i32` | v1.13.0 Orbit `r ≥ d−1` guard as a pure helper (runtime i32 arguments): returns the effective 2-bit per-head mode mask of `gdn_step_hybrid_i8`. For each head `md = (modes >> 2h) & 3`, effective rank `rr = r` (mode 1) / `r/2` (mode 2) / 0 (mode 0); if `md != 0 && rr < min_rank` the head is rewritten to mode 0 (`dense_i8`) regardless of its decay gate. `min_rank <= 0` (or `H` outside 1..16) returns `modes` unchanged. |
| `gdn_step_hybrid_i8(q, k, v, wb, wa, Hst, modes, r, pos [, min_rank])` | `[1, D]` | v1.12.0 kernel + optional 10th integer-literal argument `min_rank` (0..64; `0` or omitted = v1.12.0 bit-identical). The effective modes (`gdn_hybrid_select_mode`) drive head routing **and** the flat state layout: `Wt` and the `Hst [1, Wt]` shape check (sema/memplan) follow the effective modes (e.g. `modes=21 r=4 min_rank=5` → 4 dense heads → 260 words = 1,040 B). `pos` semantics unchanged. Inference-only. |
| `gdn_hybrid_i8_dense(Hst, modes, r, dh, H [, min_rank])` | `[H, dh*dh]` | Materialiser with the same optional guard literal: `Hst` is interpreted (and shape-checked) with the effective modes. |
| `gdn_hybrid_i8_from_dense(Sd, modes, r, dh, H)` | `[1, Wt]` | Pack a dense f32 state `Sd [H, dh*dh]` into the hybrid int8 word layout of `modes`. Dense heads: per-head symmetric int8 (round half away from zero, `amax/127` f16 scale word). ReBasis heads: truncated-SVD rank-`rr` factors — f64 cyclic Jacobi eigendecomposition of `SᵀS`, top-`rr` singular triplets (`u_j = S v_j / σ_j`, `m_j = σ_j v_jᵀ`), f32 factors packed as the per-head int8 U/M codes + f16 scale pair word. `Wt` follows `modes`. Inference-only. |
| Orbit reflection fixture `tests/test_v113_orbit.krn` | test program | 16×16 head state `S₀ = I_d` embedded, `α = β = 1` (gate logit 20 → sigmoid 1.0f), `v = −Sᵀk` from the arm's own materialised state, one transposition = Householder reflection; 64 steps, decoded against all `d!` permutation templates. S6 r4 unguarded 38/64 → guarded (min_rank 5) 64/64 == dense arm sum; S6 r5 64/64; S5 r4 64/64; S5 r3 33/64 → guarded 64/64. |
| `gdn_verify_tree_i8c` AVX-512 head dims (`dh = 8, 32, 48, 64`) | runtime | v1.8.0's AVX-512 path covered `dh = 16` only: v1.13.0 adds the AVX-512 tree step (`dh = 8` masked 8-lane zmm rows; `dh = 32/48/64` streaming zmm column blocks of 16; the one step dispatch shared by `gdn_verify_tree` / `gdn_verify_tree_i8` / `gdn_verify_tree_i8c`, so chain == f32 tree stays bit-identical at every dh) and the AVX-512 per-column int8 snapshot pack/unpack for all `dh ∈ {8, 16, 32, 48, 64}`, with the C11 scalar fallback (`KERNA_SIMD=scalar`). Scalar vs AVX-512: int8 code flips 0, scale bit diffs 0, unpack maxdiff 0, step state maxdiff ≤ 7.5e-9, output ≤ 7.2e-7. |
| `tests/test_v113_ops.krn`, `tests/test_v113_orbit.krn`, `tests/test_v113_parity.py`, `benchmarks/v113_i8c_tree.krn`, `harness/bench_v113.py`, `examples/kerna_infer_v113_unified.krn` (v1.13.0) | tests / bench / example | 17/17 ops checks (57 keys, scalar-vs-SIMD 7.84e-7, NO_PTHREAD 0.0) + 9/9 orbit checks + 81/81 NumPy parity; i8c rel L2² vs f32 8.05e-6 / 3.74e-6 / 1.44e-6 / 3.26e-6 (dh 8/32/48/64, slots 3/3/2/2); paired-median AVX-512 speedup 2.20× / 3.78× / 2.37× / 2.59× / 3.54× (dh 8/16/32/48/64; scalar 7.68/33.15/54.68/25.05/43.29 → 3.45/8.67/22.92/9.66/13.37 µs/call, 7 trials, loadavg ~5.4); example arena_peak 422,656 B == memplan. |

#### v1.11.0 additions (ReBasis online low-rank GDN state + dense-int8 baseline)

| Signature (informal) | Result | Notes |
|---|---|---|
| `gdn_step_rebasis(q, k, v, wb, wa, U, M, r, pos)` | `[1, D]` | ReBasis single-token GDN step on f32 factors (inference-only, rejected inside `@grad`). `q/k/v` `[1, D]`, `wb/wa` `[1, H]`, `U` `[H, dh*r]` (row-major `U[h][i*r + j]`), `M` `[H, r*dh]` (`M[h][j*dh + l]`), `r` positive integer literal `1..dh`, `pos` i32 token index -> `rc = min(pos, r)` (rank grows from 0 one direction per token; after `rc == r` every step expands to r+1 and truncates). Math: L2-normalized q/k, q scale `1/sqrt(dh)`, `α = sigmoid(wa)`, `β = sigmoid(wb)`, `c = Uᵀk̂`, `pred = Mᵀc`, `δ = β(v − α·pred)`, `resid = k̂ − Uc`, `ρ = ‖resid‖`, `u = resid/max(ρ, 1e-12)`, `U' = [U, u]`, `M' = [[αM + cδᵀ], [ρδᵀ]]`, readout `o = M'ᵀ(U'ᵀq̂)` before truncation + RMSNorm (eps 1e-6); truncation (`rc == r`): `G = M'M'ᵀ` ((r+1)×(r+1)) -> smallest eigenvector `w` by cyclic Jacobi in f64 (60 sweeps, tolerance 1e-30‖G‖²) -> Householder complement `Q = H[:, 1:]` ((r+1)×r, f64 -> f32) -> `U_new = U'Q`, `M_new = QᵀM'`; else `U_new = [U', 0]`, `M_new = [M'; 0]`. State updated in place in the arena tensors. Scalar, single-threaded, inference-only. |
| `gdn_step_rebasis_i8(q, k, v, wb, wa, Uw, Mw, sc, r, pos)` | `[1, D]` | Same step with per-head symmetric int8 factor storage: `Uw [H, ceil(dh*r/4)]`, `Mw [H, ceil(r*dh/4)]` f32 words holding int8 codes in memory byte order (code `e` at byte `e`), `sc [H, 1]` word = low16 f16 U scale + high16 f16 M scale. Quantizer: `amax = max(max\|x\|, 1e-8)`, `s = round_f16(amax/127)`, `code = clamp(q8_round(x/s), −127, 127)`, `x_dq = code·s`. After the step the new factors are quantized and stored (pre-QR); at the start of the next step (`rc > 0`) the dequantized `U` is re-orthonormalized by modified Gram-Schmidt QR with `R` absorbed into `M` (`U ← Q`, `M ← R·M_dq`, product unchanged) — one int8 round trip per factor per token. Scalar, single-threaded, inference-only. |
| `gdn_scan_i8(q, k, v, wb, wa, Sw, sc)` | `[T, D]` | Dense GDN scan (`T >= 1`, same step math as `gdn_scan`) whose per-head `[dh×dh]` state is stored per-head symmetric int8 (`Sw [H, ceil(dh*dh/4)]`, `sc [H, 1]` low16 f16 scale, same quantizer, `amax` min 1e-8) and rounded back to int8 after every token (readout before the round trip) — the lab `dense_int8` baseline. Scalar step, inference-only. |
| `gdn_final_state(q, k, v, wb, wa)` | `[H, dh*dh]` | Dense f32 final GDN state after the sequence (`S[i*dh + j]` per head, zero-initialized state, scalar step identical to `gdn_scan`). Inference-only. |
| `gdn_rebasis_i8_unpack(Uw, Mw, sc, r, dh)` | `[H, dh*r + r*dh]` | Materialize the int8 ReBasis factor state exactly as the next `gdn_step_rebasis_i8` call loads it: dequantize, MGS QR of `U` with `R` absorbed into `M`; per head: `U [dh×r]` row-major followed by `M [r×dh]` row-major. `r`, `dh` literal. Inference-only. |
| `gdn_dense_i8_unpack(Sw, sc, dh)` | `[H, dh*dh]` | Dequantize the dense int8 state of `gdn_scan_i8` (`dh` literal). Inference-only. |
| `tests/test_v111_ops.krn`, `tests/test_v111_parity.py`, `benchmarks/v111_rebasis.krn`, `harness/bench_v111_rebasis.py`, `examples/kerna_infer_v111_rebasis_pc4.krn` (v1.11.0) | tests / bench / example | 21/21 checks (41 keys): r16 f32 rel L2² 4.37e-14, r4 f32 1.653e-3, r4 i8 1.723e-3, r2 i8 3.392e-2, r8 i8 6.623e-5, r16 i8 7.08e-5, dense i8 4.442e-5 (dh16); dh32 r4 f32 1.284e-3, r4 i8 1.312e-3, r2 i8 2.953e-2; state Frobenius² r4 f32 2.76e-3 / r4 i8 2.84e-3; orth 2.38e-7 (f32 and i8); scalar-vs-default 3.58e-7, 1T-vs-4T & NO_PTHREAD 0.0; arena_peak 97,408 B == plan; parity 74/74; example ReBasis r4 i8 rel L2² 1.08e-3 + GALA pc4 5.03e-4, arena_peak 37,056 B == plan. |

#### v1.10.0 additions (pc_all22_4bit per-channel affine 4-bit KV decode + Neo tile autotuner)

| Signature (informal) | Result | Notes |
|---|---|---|
| `flash_attn_decode_gala_pc4(q, k, v, kcache, vcache, kaux, vaux, kstage, vstage, pos [, period [, scale [, hq [, group]]]])` | `[1, DQ]` | Streaming single-token decode (RoPE on q/k, causal softmax over `0..pos`, same contract as `flash_attn_decode_i8`) with per-channel affine 4-bit KV storage (Track B `pc_all22_4bit` format, inference-only, rejected inside `@grad`). `kcache`/`vcache` `[CAP, DKV/8]` f32 words = DKV/2 bytes per row, 2 channels per byte (channel d → byte d>>1, low nibble if d even), unsigned codes 0..15; `kaux`/`vaux` `[ceil(CAP/group), DKV]` = one f32 word per (channel, group): low16 IEEE binary16 scale, high16 binary16 zero point (group min); `kstage`/`vstage` `[group, DKV]` f32 exact in-flight group rows. When `pos % group == group - 1` the whole group is quantized once: `mn/mx` over the group, `s = round_f16(max((mx-mn)/15, 1e-8))`, `z = round_f16(mn)`, `c = clamp(round_half_away((x-z)/s), 0, 15)` (s=0 → c=0); encoder and decoder both use the f16-rounded s and z. Rows of completed groups decode from the 4-bit cache, rows of the open group decode exactly from the stage. Fused decode: `score_j = Σ_d (q[d]*s_k[d])*code_j[d] + Σ_d q[d]*z_k[d]` (hoisted per (head, group)); `out[d] = Σ_g (s_v[d]*Σ_{j∈g} e_j*code_j[d] + z_v[d]*Σ_{j∈g} e_j)` with one register accumulator per 16-dim chunk for `dh % 16 == 0`, a 4-byte-safe 256-bit unpack for `dh == 8`, scalar fallback otherwise. `group` is a literal (default 128) and must be ≤ CAP; `DKV % 8 == 0`. `--print-mem-plan` prints a `KV cache, pc_all22_4bit per-channel affine 4-bit decode (v1.10.0, analytic, per sequence)` line (codes, metadata, stage scratch, vs f32 GQA / v1.3.0 gala_i84 f32-scale / f16-scale). |
| `matmul_bf16` runtime tile (v1.10.0) | `[M, N]` | Same numeric definition as v1.9.0 (`round_bf16(round_bf16(A) @ round_bf16(B))`, f32 accumulate in increasing k-pair order — bit-identical across tiles). `KernaBf16Tile {mc, ncb, kt, nth}`: row block `mc` (multiple of 4, unit of the M-block thread split), `ncb` ∈ {1,2,4} 16-col panels per tile (4×16 / 4×32 / 4×64 microkernels; `mrows==4 && ncb==4 && kt==0` keeps the v1.9.0 4×64 fast path), `kt` k pairs per k-block (0 = full K; blocking accumulates through a 4×64 f32 tile in L1), `nth` threads used (`kerna_pool_run_n`; ≤1 runs inline). Selection: `KERNA_BF16_TILE="mc,ncb,kt,nth"` env override → else exact-shape lookup in the generated `runtime/kerna_autotune_bf16.h` → else fixed default `{64, 4, 0, all}`. |
| `tools/neo_autotune.py` + `runtime/kerna_autotune_bf16.h` | tool / header | Measured-feedback search over `(mc ∈ {4,8,16,32,64}, ncb ∈ {1,2,4}, kt ∈ {0,128 if K>256}, nth ∈ {1,2,4})` per shape. Generates a C harness that includes `runtime/kerna.h`, sweeps configs in one process via `kerna_bf16_set_tile()`, times every call with CLOCK_MONOTONIC (wall min, selection metric) and summed per-thread CLOCK_THREAD_CPUTIME_ID (`kerna_cpu_ms`), checks output checksum equality, then refines top-6 + baseline interleaved and requires a fresh confirmation run (5% default margin, CPU ≤ 1.05×). 8 shapes: accepted only `64×256×256 → {mc=8, ncb=4, kt=0, nth=2}` (1.875× tuner, confirmation 1.16×; release bench 1.318× wall, 1.551× CPU, 208→274 GFLOP/s, checksum equal); T=256/512/1024/2048, 256×1024×256, 512×64×512 kept the fixed tile (gains ≤ 3%), 1024×256×1024's 1.378× candidate was rejected (CPU 1.05× boundary, unconfirmed). |
| `tests/test_v1100_ops.krn`, `tests/test_v1100_parity.py`, `benchmarks/v1100_pc4_decode.krn`, `benchmarks/v1100_neo_block.krn`, `harness/bench_v1100.py` (v1.10.0) | tests / bench | 16/16 checks (24 keys): main GQA 4:2 dh=16 CAP=64 group=16 (rel L2^2 3.451e-3 vs f32, gala_i84 1.805e-07, gala f16 2.059e-07, partial-8 0.0, group-16 3.870e-3), dh=8 (2.152e-3), dh=12 scalar (5.711e-3), dh=32 two chunks (3.405e-3); scalar-vs-AVX 4.17e-07, 1T-vs-4T and NO_PTHREAD 0.0; memplan pc4 test 3,072 B (48.00 B/tok) vs f32 16,384 B / gala f32-scale 7,936 B (2.58×) / f16-scale 6,912 B (2.25×); parity 21/21 max 3.88e-05 (f16 metadata round-trip bit-identical to numpy/torch float16 on 512 metadata values). |

#### v1.8.0 additions (per-channel INT8 snapshot-stack GDN tree verification)

| Signature (informal) | Result | Notes |
|---|---|---|
| `gdn_verify_tree_i8c(q, k, v, wb, wa, parents, state0)` | `[N, H*D]` | v1.8.0 TreeStack GDN tree verification with **per-channel (per-column) symmetric INT8 snapshot slots** (inference-only, rejected inside `@grad`). Same arguments, shape rules, tree plan (`gdn_tree_slots`), traversal (Ershov-Last) and per-node math as `gdn_verify_tree`; the active working state `W` stays f32 and `state0` loads exactly. On SAVE each head's `[dh*dh]` state is quantized **per column `j`**: `scale_j = max_i |S[i*dh+j]| / 127`, `code[i*dh+j] = clamp(round_half_away(S[i*dh+j] / scale_j), -127, 127)`, stored as `H*dh*dh` int8 bytes + `H*dh` f32 scales; on RESTORE `S[i*dh+j] = code[i*dh+j] * scale_j` writes the dequantized state back into `W`. Chains (slots == 0) never snapshot → bit-identical to `gdn_verify_tree` / `gdn_scan` (max abs diff 0.0); each branch restore pays one single int8 round trip. Heap scratch (not in `arena_peak()`): `H*dh*dh*4` B f32 working state + `slots * (H*dh*dh + 4*H*dh)` B (int8 codes grown via the v1.7 scratch, column scales inside the v14 float scratch). Per-slot ratio `4*dh/(dh+4)` = **3.20× at dh=16** (1,280 vs 4,096 B), 2.67× at dh=8 (192 vs 512 B); total `(1+slots)` state **2.22× / 2.34× / 2.43× / 2.51×** smaller at bin31/63/127/255 (chain16 unchanged 4,096 B; 80.0× vs naive clones at N=255). Single-threaded; AVX-512 dh=16 pack/unpack is one zmm per state row (row-major scalar fallback for other dh and `KERNA_SIMD=scalar`). Honest A/B vs the f32 tree (H=4, dh=16, D=64; PyTorch/NumPy reference agrees): uniform bin31/63/127/255 rel L2 **0.00239–0.00299** (max abs 0.016–0.044, MAE 0.0013–0.0016); outlier-10× rel L2 **0.00162–0.00241** (max abs 0.023–0.128, MAE 0.00046–0.00057) — **4.61–7.20×** better than the v1.7.0 per-head slots (0.00895–0.01713) and no longer worse than uniform; chains 0.0. Latency: **1.15–1.16×** the f32 tree on AVX-512 (1.25–1.28× scalar), i8c/i8 0.99–1.00×, 1.64–1.67× flat `gdn_scan`. Chosen over per-row (0.43–0.47% outlier), WHT-2D (0.21–0.28% outlier, 0.59–0.66% uniform — worse), row×col (0.18–0.20%, 1,536 B slot) and fp16 (0.008–0.010%, 2,048 B slot, simulated only); single-sided outlier probe: k10x per-head 1.089 / per-row 0.223 / per-col 0.574 / row×col 0.307 / fp16 0.011%, v10x 1.508 / 0.736 / 0.363 / 0.356 / 0.014% (per-column is one axis — the value-channel axis of the outlier-10× rule). |
| `examples/kerna_infer_v18_full.krn` (v1.8.0) | program | One-stop integrated example: GDN_3to1_flash prefill T=8 → `sample_topk_topp` S0 + 7 draft tokens → 8-node branching draft tree (`parents = -1,0,1,2,3,4,1,3`, slots 1) → GALA E8M0 cache warm (1,600 B) + amp-1e-6 no-underflow check → 3×`gdn_verify_tree_i8c` (+ block-0 f32 / per-head cross-checks) → main-chain E8M0 decode → `sample_topk_topp` (`GEN = 19,62,15,50,47,25`). `arena_peak()` 948,288 B == plan, `arena_cap()` 1,048,576 B == auto plan. The attention decode covers the main chain only (no tree-attention mask builtin); weights are deterministic `rand()` tensors, zero state0. |

Runtime environment knobs (v0.3.0/v0.4.0):
- `KERNA_SIMD=0|scalar|off` forces the v0.2.0 scalar reference kernels inside a
  SIMD binary (used for in-process A/B parity and benchmark comparison).
- `KERNA_ENGRAM_HEADS=1..8` overrides the Engram hash head count (default 4).
- `KERNA_THREADS=N` sets the pthread pool width (default = online CPUs).
- `KERNA_PAR_MIN_WORK=MACs` sets the minimum work for a matmul to use the pool
  (default 2,000,000 MACs).
- `KERNA_POOL_SPIN=N` sets the number of PAUSE iterations idle pool workers
  spin on the job sequence number before blocking on the condvar (default
  `4000`, ~86 µs on the authoring host; `0` = always block, the v0.4.0
  behaviour). The GEMM B-pack barrier uses the same spin limit.
- `KERNA_ARENA_MB=N` (v0.9.0) overrides the compiler-computed auto arena
  capacity (raises or lowers it; fractional values allowed).
- `KERNA_ARENA_BYTES=N` overrides the arena capacity (raises only).
- `KERNA_V14_TOPK_PAR_MIN_V=N` / `KERNA_V14_ARGMAX_PAR_MIN_V=N` (v1.4.0) set the
  vocab-size threshold of the parallel block-max tournament for `top_k_idx`
  (and the top-k stage of `sample_topk_topp`) / `argmax` (compiled default
  4,194,304 = 2^22 measured on the shared host; `1` forces the tournament at
  every V — used by the v1.4 unit test and bench; `0` disables it).
- `KERNA_F16C=0|scalar|off` (v1.6.0) forces the v1.5.0 software f32↔f16
  converter in the GALA `scale_f16=1` path (compiled default: F16C hardware
  conversion when the runtime is built with F16C; `KERNA_SIMD=scalar` does NOT
  disable F16C — the two switches are independent).
- `KERNA_BF16_TILE="mc,ncb,kt,nth"` (v1.10.0) overrides the `matmul_bf16`
  tile selection (otherwise the exact-shape table in
  `runtime/kerna_autotune_bf16.h` is consulted, else the v1.9.0 fixed
  `{64, 4, 0, all threads}`); `nth` is clamped to the pool width. The
  C harness hooks `kerna_bf16_set_tile()` / `kerna_cpu_ms()` are for
  `tools/neo_autotune.py` (in-process tile sweep and summed per-thread CPU
  time); `KERNA_POOL_SPIN=0` was used there so idle-worker spin cycles are
  not counted as CPU time.
- `KERNA_SOFTMAX_LONG_MIN_D=N` (v1.6.0) overrides the multi-block long-row
  softmax column threshold (compiled default 16384 with AVX-512, 4096 with
  `KERNA_SIMD=scalar`; `1` forces the long path at every D — used by the v1.6
  bench; values < 1 mean compiled default).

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
- `gdn_scan`: `q`, `k`, `v` must be rank-2 with **identical** shapes `[T, D]`;
  `wb`, `wa` must be rank-2 `[T, H]` with the same `T` and identical to each
  other; `H >= 1`, `D % H == 0`, and per-head dim `D/H <= 64`; result `[T, D]`.
- `gram_cos_loss`: both inputs rank-2 with the **same row count** `N`; column
  counts may differ; result `[1]`.
- `flash_attn_rope` (v1.1.0): `q`, `k`, `v` rank-2 with the same row count `T`,
  `k`/`v` identical; `hq` must be an integer literal with `DQ % hq == 0`,
  `DKV % dh == 0`, `hq % HKV == 0` (`dh = DQ/hq`, `HKV = DKV/dh`), and `dh`
  even; with `hq` omitted or 1, `q/k/v` must be identical shapes.
- `flash_attn_decode` (v1.1.0): `q/k/v` — first dimension must be 1 (`[1, D]`),
  `k`/`v` identical, `kcache`/`vcache` identical `[CAP, DKV]`, cache width ==
  k/v width, `hq` rules as `flash_attn_rope`.
- `flash_attn_decode_i8` (v1.2.0): `q/k/v` first dimension 1, `k`/`v` identical,
  `kcache`/`vcache` identical `[CAP, DKV/4 + HKV]` (row width must equal
  `DKV/4 + HKV` with `HKV = DKV/dh`, and `DKV % 4 == 0`), `hq` rules as
  `flash_attn_rope`.
- `flash_attn_decode_gala_i84` (v1.3.0/v1.5.0/v1.6.0): `q/k/v` first dimension 1,
  `k`/`v` identical `[1, DKV]`, same `CAP` for both caches, `hq`/`dh`/`hkv`
  GQA rules as `flash_attn_rope`, `dh` even, `DKV % 4 == 0`; `pos_dims`
  optional even integer literal in `[0, dh]` (default `(dh/4) & ~1`);
  `scale_f16` optional integer literal `0`, `1` or `2` (default 0). Row widths:
  `kcache [CAP, ROW_WK]` with `ROW_WK = DKV/4 + ceil(HKV*(dh−pos_dims)/8) +
  HKV (+ HKV if content > 0), and with scale_f16=1: + HKV, with scale_f16=2:
  + ceil((HKV + (HKV if content > 0))/4)`; `vcache [CAP, ROW_WV]` with
  `ROW_WV = DKV/4 + ceil(HKV*dh/8) + 2*HKV (scale_f16=0) / + HKV (scale_f16=1) /
  + ceil(2*HKV/4) (scale_f16=2)`.
- `flash_attn_decode_gala_pc4` (v1.10.0): `q/k/v` first dimension 1, `k`/`v` identical
  `[1, DKV]`, same `CAP` for both caches, `hq`/`dh`/`hkv` GQA rules as
  `flash_attn_rope`, `dh` even, `DKV % 8 == 0`; `kcache`/`vcache` `[CAP, DKV/8]`
  f32 words (DKV/2 bytes per row, 2 nibbles per byte); `kaux`/`vaux`
  `[ceil(CAP/group), DKV]` (one word per (channel, group)); `kstage`/`vstage`
  `[group, DKV]`; `group` optional positive integer literal (default 128) with
  `group <= CAP`; inference-only.
- `flash_attn_decode_kvarn` (v1.15.0): `q/k/v` first dimension 1, `k`/`v` identical
  `[1, DKV]`, same `CAP` for both caches, `hq`/`dh`/`hkv` GQA rules as
  `flash_attn_rope`, `dh` even, `dh*k_bits % 8 == 0`, `DKV*k_bits % 32 == 0`
  (same for `v_bits`); `kcache [CAP, DKV*k_bits/32]`, `vcache [CAP, DKV*v_bits/32]`;
  `kaux [ceil(CAP/tile), HKV*(dh + ceil(tile/2))]`, `vaux [ceil(CAP/tile),
  HKV*(tile + ceil(dh/2))]`, `kstage`/`vstage [tile, DKV]`; literals `tile`
  (default 128, `tile <= CAP`), `k_bits`/`v_bits` ∈ {2,4,8}, `rotate` ∈ {0,1};
  inference-only.
- `gdn_step_rebasis` (v1.11.0): `q/k/v` `[1, D]` identical, `wb/wa` `[1, H]`
  identical, `D % H == 0`, `dh = D/H <= 64`; `U` `[H, dh*r]`, `M` `[H, r*dh]`;
  `r` positive integer literal `1..dh` (diagnostic `rank r=N exceeds per-head
  dim dh=M`); `pos` i32; result `[1, D]`.
- `gdn_step_rebasis_i8` (v1.11.0): same q/k/v/wb/wa/r/pos rules;
  `Uw [H, ceil(dh*r/4)]`, `Mw [H, ceil(r*dh/4)]`, `sc [H, 1]`; result `[1, D]`.
- `gdn_scan_i8` (v1.11.0): `q/k/v` identical `[T, D]` (`T >= 1`), `wb/wa`
  identical `[T, H]`, `dh <= 64`; `Sw [H, ceil(dh*dh/4)]`, `sc [H, 1]`; result
  `[T, D]`.
- `gdn_final_state` (v1.11.0): same q/k/v/wb/wa rules as `gdn_scan_i8`; result
  `[H, dh*dh]`.
- `gdn_rebasis_i8_unpack` (v1.11.0): `Uw [H, ceil(dh*r/4)]`, `Mw [H, ceil(r*dh/4)]`,
  `sc [H, 1]`, literal `r` `1..dh`, literal `dh` `1..64`; result `[H, dh*r + r*dh]`.
- `gdn_dense_i8_unpack` (v1.11.0): `Sw [H, ceil(dh*dh/4)]`, `sc [H, 1]`, literal
  `dh` `1..64`; result `[H, dh*dh]`.
- `gdn_step_hybrid_i8` (v1.12.0): `q/k/v [1, D]` identical, `wb/wa [1, H]`
  identical, `D % H == 0`, `1 <= H <= 16`, `dh = D/H <= 64`; `modes` i32 literal
  `< 2^(2H)` with no 2-bit field equal to 3; `r` literal `1..64` (`r <= dh`
  for mode 1 heads, even `r >= 2` and `r/2 <= dh` for mode 2 heads);
  `Hst [1, Wt]`, `Wt = Σ_h words(dh, mode_h, r)` with dense `ceil(dh*dh/4)+1`
  and ReBasis `ceil(dh*rr/4)+ceil(rr*dh/4)+1`; `pos` i32; result `[1, D]`.
  Diagnostics: `shape mismatch in gdn_step_hybrid_i8: Hst must be [1, Wt=...]`,
  `gdn_step_hybrid_i8: head N mode 3 is invalid`, `rank r=N exceeds per-head
  dim dh=M (head H is rebasis mode 1)`.
- `gdn_hybrid_i8_dense` (v1.12.0): literals `modes`, `r`, `dh` `1..64`,
  `H` `1..16` with the same mode validation; `Hst [1, Wt]` for that layout;
  result `[H, dh*dh]`.
- `top_k_idx` (v1.2.0): `x` rank-2 `[rows, vocab]`; `k` must be a positive
  integer literal with `k <= 128` and `k <= vocab`; result `[rows, k]`.
- `argmax` (v1.2.0): `x` rank-1 or rank-2 tensor; result `i32`.
- `sample_topk_topp` (v1.4.0): `x` rank-2 `[rows, vocab]`; `k` positive integer
  literal `<= 128` and `<= vocab`; `top_p`, `temp` f32 (literals coerce), `seed`
  i32; result `[rows]`.
- `gdn_verify_tree` (v1.4.0): `q/k/v` rank-2 identical `[N, D]`, `wb/wa` rank-2
  identical `[N, H]`, `parents` rank-1 `[N]`, `state0` rank-2 `[H, dh*dh]`
  (`H >= 1`, `D % H == 0`, `dh = D/H <= 64`); result `[N, D]`.
- `gdn_verify_tree_i8` (v1.7.0): identical shape rules to `gdn_verify_tree`
  (diagnostics name `gdn_verify_tree_i8`); result `[N, D]`.
- `gdn_verify_tree_i8c` (v1.8.0): identical shape rules to `gdn_verify_tree`
  (diagnostics name `gdn_verify_tree_i8c`); result `[N, D]`.
- `gdn_tree_slots` (v1.4.0): `parents` rank-1 `[N]`; result `i32`.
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
  must be `Tensor<f32,[1]>`. v1.29.0: the function may also declare
  non-differentiable scalar parameters (`f32/f64/i32/i64/bool`) — they are not
  listed in `@grad(...)` and receive no adjoint.
- The compiler synthesizes a function `<name>_grad` with the same parameter list and
  a generated struct return value:
  - `g.loss: f32`
  - `g.d_<param>: Tensor<f32, same shape>` for each name in `@grad(...)`.
- The forward function `<name>` is also emitted normally.

### Compile-time transform

- The body of a `@grad` function still lowers to a static SSA DAG (no runtime
  control flow, no tape), but **v1.29.0** widens what the planner accepts:
  - tensor `let` bindings and a final `return`;
  - **scalar (non-differentiable) parameters** of type `f32`/`f64`/`i32`/`i64`/`bool`
    (only tensor parameters may appear in `@grad(...)`; scalar parameters are
    passed through `<name>_grad` and folded into scalar argument positions such
    as `scale(x, beta)` or `rope(x, period)`);
  - **scalar `let` bindings** are compile-time expression templates substituted
    into the scalar argument positions (no scalar slab); `mut` scalars are
    rejected (`@grad scalar bindings must be compile-time constants`);
  - **static-range `for k in a..b { ... }`** with integer-constant bounds
    (literals, constant arithmetic, `i32` scalar lets; runtime parameters are
    rejected) is **unrolled at compile time**: `k` is substituted as an integer
    literal in every scalar expression (including `i2f(k)`), nested loops unroll
    recursively, block-scoped `let`s shadow/restore, and the unroll budget is
    4096 iterations;
  - **`let mut` tensor bindings with `=` reassignment** are SSA-versioned per
    assignment (`h = add(h, ...)` in a loop appends a new SSA value and updates
    the binding); gradients accumulate through the existing reverse sweep.
  - **tensor views and reshape (v1.30.0)**: `tensor_row(x, i)` → `[1,N]`,
    `tensor_col(x, j)` → `[M,1]` and `reshape(x)` (target shape from the type
    annotation) are differentiable inside `@grad`; the row/col index is
    substituted like any scalar argument (literal, unrolled loop variable,
    scalar `let`, scalar `i32` parameter) into an `int32_t idxN` local, and
    the reverse sweep emits scatter-ADD kernels (`kerna_grad_tensor_row/col`,
    `kerna_grad_reshape`), so every view of a tensor accumulates into its one
    adjoint slab.
  - **general slice + P3 tensor math (v1.31.0)**: `tensor_slice(x, r0, r1, c0, c1)`
    (bounds substituted like scalar arguments — loop-variable arithmetic after
    unroll, scalar lets, scalar `i32` params), `exp(x)` / `log(x)` (tensor
    overload), `div(a, b)` (broadcast like `mul`), `row_mean(x)`,
    `col_mean(x)` and `layernorm(x, eps)` are differentiable inside `@grad`
    (the eps of `layernorm` is a scalar argument like `scale`'s alpha). A
    `for j in 0..N` unroll can therefore slice N distinct per-layer weight
    blocks out of one `[N*D, D]` stack; every slice's reverse rule scatter-ADDs
    into the stack's single adjoint slab.
  - **tensor-derived scalar reject + outlined emission (v1.32.0)**: scalar `let`s and scalar argument
    positions whose AST reads a tensor derived from a differentiated parameter are rejected at
    `check` (taint tracked through the SSA plan; non-differentiated tensor parameters may still be
    read as scalars). Plans with ≥ 64 non-param SSA ops are emitted as `KERNA_NOINLINE` helpers
    (forward ≤ 40 ops, adjoint alloc/zero ≤ 128 values, reverse ≤ 40 ops) sharing one
    `KernaGradLocals_<fn>` state struct, so a `for j in 0..24` unroll (408 op sites) builds in
    207 MB RSS instead of OOMing the C compiler.
  - Still rejected (check-time diagnostics; `sema.validate_grad_body` calls the
    planner so `kernac check` and `kernac build` agree): `if`/`while`/
    `break`/`continue`, `return` inside a loop, compound assignment, `mut`
    scalars, helper function calls, and inference-only builtins.
- Tensor expressions may be named variables or nested calls to the differentiable
  builtins: `matmul`, `add`, `sub`, `mul`, `relu`, `gelu`, `rmsnorm`, `softmax`,
  `transpose`, `scale`, `mse_loss`, `cross_entropy`, `swiglu`, `rope`,
  `engram_lookup`, `gdn_scan`, `gdn2_scan`, `gram_cos_loss`, `flash_attn_rope`,
  `tensor_row`, `tensor_col`, `reshape`. Nested calls are flattened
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
- v1.29.0: non-differentiable scalar parameters are initialized to fixed values
  (`f32`/`f64` 0.75, `i32`/`i64` 2, `bool` true) and skipped by the
  finite-difference loop; the verifier arena counts tensor parameter slabs only.

## 6. Arena memory model

### `--print-mem-plan` (compile-time static memory plan)

`kernac check <file> --print-mem-plan` (also accepted by `build` / `verify-grad`)
prints a deterministic compile-time estimate that mirrors codegen's allocation
sequence: persistent tensor state, Engram table bytes (inactive host RAM), AdamW
optimizer state (2 x f32 moments, malloc), INT8 packed weight buffers (int8 +
per-channel f32 scales, malloc), KV cache bytes (0 in v0.2.0), the largest
`@grad` call's forward-activation and gradient-adjoint slab totals, an analytic
**KV / linear-attention state report** for every `gdn_scan` call site (per
unique `[T, D, H]` shape: delta-rule state `H·dh·dh·4` B constant in T versus
full RoPE attention K/V `2·T·D·4` B at the same T and the percentage saved),
the analytic cache footprints of `flash_attn_decode` (v1.1.0),
`flash_attn_decode_i8` (v1.2.0: INT8 cache vs f32 GQA vs MHA-equivalent) and
`flash_attn_decode_gala_i84` (v1.3.0: mixed 8b/4b cache with K/V row words,
content dims per K/V, vs f32 GQA / MHA / v1.2 INT8 and B per token; v1.5.0:
a separate `scale_f16=1` line for packed f16 scales with the same figures plus
vs f32-scale gala bytes and B/tok saved; v1.6.0: a `scale_f16=2` line for
packed 8-bit E8M0 scales plus vs f32-scale and vs f16 gala savings),
the v1.4.0 `sample_topk_topp` / `gdn_verify_tree` result allocations (added to
`TENSOR_RESULT_BUILTINS`; `gdn_tree_slots` is scalar; no new report lines),
the v1.7.0 **GDN tree-verify INT8 snapshot stack** report per unique
`gdn_verify_tree_i8` shape `[N, D, H]` (`dh = D/H`: f32 working state bytes,
INT8 snapshot slot bytes = `H*dh*dh` code bytes + `H` f32 scales, vs the f32
slot, per-slot ratio, and total `(1+slots)` state for chain `s=0` and binary
trees `s=4/6/7`; heap scratch, outside the arena),
the v1.8.0 **GDN tree-verify per-channel INT8 snapshot stack** report per unique
`gdn_verify_tree_i8c` shape `[N, D, H]` (f32 working state bytes, per-channel
slot bytes = `H*dh*dh` code bytes + `H*dh` f32 column scales, vs the f32 slot,
per-slot ratio, vs the v1.7.0 per-head slot, and total `(1+slots)` state for
`slots=0/4/6/7`; a `tree_i8c sites:` line; heap scratch, outside the arena),
the v1.11.0 **ReBasis online low-rank step** report per unique
`gdn_step_rebasis` / `gdn_step_rebasis_i8` shape `[D, H, r, mode]` (f32 state
bytes = `H*(dh*r + r*dh)*4`, int8 = code bytes + `4*H` B scale words, vs dense
f32 / dense fp16 / dense int8; a `rebasis sites:` line) and the **GDN dense
int8 state** report per unique `gdn_scan_i8` shape `[T, D, H]` (int8 codes +
scale words vs dense f32; a `gdn_scan_i8 sites:` line),
the v1.12.0 **GDN per-head hybrid int8 state** report per unique
`gdn_step_hybrid_i8` site `[D, H, dh, modes, r]` (state `B/seq` and `B/head`,
per-class breakdown `n× dense_i8` / `n× rebasis rR`, vs all-dense int8, dense
f32 and uniform rebasis r; a `gdn_step_hybrid_i8 sites:` line),
the peak arena usage from an abstract simulation of every allocation (loop bodies and
`arena { }` blocks reset their bump mark), and an estimated total peak RSS
(baseline ~12.0 MB zig-cc C11 binary + arena peak + AdamW + INT8). No runtime
guessing: calling the builtin `arena_peak()` in the program prints the actual
arena high-water mark, and the test suite asserts it equals the static plan for
`examples/kerna_arch_v2.krn` (243,584 bytes).

- A `KernaCtx` owns one contiguous arena slab (`aligned_alloc(64, capacity)`).
  **v0.9.0 auto-sized default:** `kernac` computes the static plan peak with the
  same simulation as `--print-mem-plan` and emits
  `kerna_ctx_init(&ctx, <peak + headroom>)` — `headroom = max(64 KiB, peak/16)`
  rounded to 64 B with a 1 MiB floor (still one `aligned_alloc` slab, zero
  malloc in the hot step). Generated verifiers use params + largest `@grad`
  call + forward call + headroom. Runtime override: `KERNA_ARENA_MB=N` sets the
  capacity (raise or lower); `KERNA_ARENA_BYTES=N` still raises it.
  `arena_cap()` reports the active slab and `arena_peak()` the high-water mark;
  `--print-mem-plan` prints both the static peak and the compiled auto sizes.
- `kerna_arena_alloc` is a 64-byte-aligned bump pointer; allocation does not call
  `malloc`, `calloc`, `free`, or `realloc`. Exhaustion is a hard runtime error with
  a diagnostic naming `KERNA_ARENA_MB` / `KERNA_ARENA_BYTES`.
- Every tensor value and adjoint slab is allocated from the arena. An explicit
  `arena { ... }` block saves a mark on entry and restores it on exit.
- Every `for`/`while` loop body in generated C automatically saves/restores an arena
  mark, so tensor temporaries inside loops are reused every iteration and cannot
  grow the arena across iterations. `break`/`continue` restore all active marks up
  to and including the innermost loop mark before branching.
- **v1.29.0 — assignment to an outer tensor binding inside a loop/`arena` block**:
  `X = expr` on a tensor binding declared in an enclosing scope (scope depth
  smaller than the current `for`/`while`/`arena` mark depth) emits an in-place
  `kerna_tensor_copy(&X, &tmp)` into the binding's own slab instead of rebinding
  `X` to the iteration's transient slab (which the restore frees at the end of
  the iteration). The binding keeps a stable address across iterations and the
  RHS temporary is the same one the static plan already counts (no extra arena
  bytes for this path). A `let mut X = ...` binding whose initializer is not a
  fresh builtin tensor result (`let mut h = z`, a helper call, a field/index
  read) gets its own dedicated slab + copy, counted by `--print-mem-plan`
  (`init_is_fresh_tensor`), so in-loop assignment can never mutate the aliased
  source. Aliases made with `let Y = X` share `X`'s slab (tensor descriptors are
  reference-like): in-place assignment updates what they see, exactly like
  `tensor_copy` inside an `arena { }` block.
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

### Tested: portable C11 + pthread work-sharing pool + AVX-512 / AVX2 microkernels

- `kernac` emits a single C11 file and compiles with
  `-std=c11 -O3 -funroll-loops -march=native -ffast-math -pthread -lm`
  (unless `--no-native` / `--no-fast-math`).
- **f32 matmul (v0.4.0, AVX-512 packed-B):** when compiled with AVX-512
  F/BW/VL/DQ (`-march=native` on a Zen4/Zen5 or Ice-Lake+ host) and the work is at
  least 65,536 MACs, `kerna_matmul` runs the packed-B cache-blocked kernel:
  `MC=64 / NC=128 / KC=256` blocking, B packed once per call into `[NC/32][KC][32]`
  panels **cooperatively by the pool threads** behind a spin-then-sleep
  release/acquire barrier (v0.5.0: spins on an atomic flag for up to
  `KERNA_POOL_SPIN` PAUSE iterations before blocking on the condvar), A blocks packed per thread into `[MR=8][KC][8]` micro-panels, and an
  8x32 FMA microkernel (2 zmm per row, 16 accumulators, `_mm512_fmadd_ps`,
  masked edge path for `mr<8` or `ncol<32`). Smaller shapes and AVX2-only hosts
  use the v0.3.0 cache-blocked 8x8 AVX2+FMA kernel (`KERNA_GEMM_KC=128`); the
  `KERNA_SIMD=scalar` path is the exact v0.2.0 scalar outer-product row kernel.
  Accumulation over k stays sequential (KC chunks accumulate in C), so SIMD
  results agree with the scalar reference to f32 rounding (`<1e-4`; printed
  parity on the test fixtures is exactly 0.0).
- **INT8 W8A8 (v0.4.0, AVX-512 VNNI):** when compiled with `__AVX512VNNI__`, the
  first `int8_quant_eval` / `int8_gemm_raw` on a weight matrix builds and caches a
  VNNI packed layout (`[ceil(N/32)][Kp/4][32 cols x 4 k]`, K padded to a multiple
  of 4) plus a per-column bias `vbias[j] = -128 * sum_k w[j,k]` (v1.20.0: the slot — and the
  LUT ternary slot — also stores a sampled content fingerprint `kerna_weight_fp`, so a
  weight tensor at a reused `arena { }` address or filled after its declaration-time
  bind rebuilds the slot in place instead of reusing stale weights). Activations are
  quantized per row to unsigned `u8 = s8 + 128` (`sx = amax/127`, round-half-away,
  clamp to +-127, vectorized with AVX-512) and an 8x32 `_mm512_dpbusd_epi32`
  microkernel accumulates int32 starting from `vbias`, so
  `sum (s8+128)w - 128 sum w = sum s8 w` is bit-exact with the scalar signed-int8
  reference; dequant keeps the scalar expression order. AVX2-only hosts fall back
  to the v0.3.0 AVX2 INT8 kernel (`_mm256_cvtepi8_epi16` + `_mm256_madd_epi16`,
  bit-exact int32 sums); `KERNA_SIMD=scalar` uses the scalar row kernel.
- **Raw INT8 GEMM (`int8_gemm_raw`):** pre-quantized integer activations (stored
  as f32) skip the amax/scale pass (`sx = 1`) and run the same packed kernel +
  per-channel dequant, giving a like-for-like comparison with
  `torch._int_mm`.
- Parallelism: a persistent pthread pool splits rows across `KERNA_THREADS` (default
  = online CPUs). v0.5.0 replaces the condvar-per-job wakeup with a
  **spin-then-sleep** pool: the main thread publishes each job with an atomic
  release store of the job sequence number, idle workers spin with PAUSE for up
  to `KERNA_POOL_SPIN` iterations before sleeping, and sleeping workers are only
  woken through the mutex when the `sleepers` count is non-zero (v0.4.0's no-op
  job round trip cost ~22 µs on the authoring host; v0.5.0 ~0.8 µs).
  **v0.8.0:** a `__atomic_thread_fence(__ATOMIC_SEQ_CST)` now sits between the
  `seq` publish store and the `sleepers` check (and between `ready` and
  `sleepers` in both spin-then-sleep barriers), with the `sleepers` increment
  `__ATOMIC_SEQ_CST`: x86 TSO may reorder the later load ahead of the store,
  which caused an intermittent all-threads-asleep lost wakeup. The same v0.8.0
  change parallelizes `kerna_grad_swiglu` (see below).
  `rope`, `softmax`, `transpose` (32×32 tiled) and `scale` are row-parallel
  above 16,384 elements; `gdn_scan` / its backward parallelize over heads.
  **v0.6.0:** `rope` reads a precomputed `(period, D)` cos/sin table (forward
  and backward layouts, 4×`period×D×4` B cached until the key changes) and
  rotates 8 pairs per zmm with 2 `vpermps` + 1 FMA when `D % 16 == 0`;
  `softmax` uses `kerna_exp512` (Cody-Waite ln2 hi/lo split + degree-6
  polynomial + `vscalefps`, max rel error 1.18e-7, `< -88` flushed to 0) for
  rows with `D >= 16` and SIMD enabled (double-precision sum, scalar tail for
  `D % 16 != 0`); both fall back to the exact scalar paths under
  `KERNA_SIMD=scalar`.
  `int8_quantize_rows_vnni` packs 64 activations per two 32-byte stores and has
  a dedicated raw-INT8 integer path (`cvttps + 128` only, no amax/round). Operations parallelize only when estimated work
  `rows*cols*inner >= KERNA_PAR_MIN_WORK` (default 2,000,000 MACs for matmul; small
  ops stay single-threaded to avoid synchronization overhead). The authoring
  container had no system `omp.h`, so the built-in pthread pool is the tested
  work-sharing implementation; the generated code has no OpenMP dependency.

  **v0.7.0:** `sigmoid` / `silu` (forward and backward), `rmsnorm` (forward and
  backward) and `swiglu` (forward-only fused gate/up dot blocks and the
  backward `dg/du`, `dx`, `dWg`/`dWu` loops) run 16-wide with AVX-512 when SIMD
  is enabled: `kerna_sigmoid512` / `kerna_silu512` reuse `kerna_exp512`;
  `kerna_rmsnorm` / `kerna_grad_rmsnorm` use float FMA sum-of-squares (or
  `sum x²`, `sum dy·x`) with `_mm512_reduce_add_ps` and a `vrsqrt14ps` +
  one-Newton inverse RMS (`rmsnorm` rows parallelize above
  `size*8 >= KERNA_PAR_MIN_WORK`, same guard as unary ops; the backward stays
  serial); `kerna_swiglu_worker` computes 16 output columns per block with two
  zmm accumulators sweeping `k` and closes with `silu512(ag)*au`, while
  `kerna_grad_swiglu` computes `dg/du` with `kerna_sigmoid512`, the per-`k` `dx`
  dot as a 16-wide FMA reduction and the `dWg`/`dWu` rank-1 updates 16-wide
  (scalar tails for `N % 16 != 0`). `KERNA_SIMD=scalar` keeps the exact scalar
  loops (with the clamped `kerna_sigmoidf`); a `-DKERNA_NO_PTHREAD` build of
  `tests/test_v7_ops.krn` produces bit-identical output (`max_abs_diff 0.0`).
  Parity vs scalar on `test_v7_ops.krn`: 87 keys, max normalized diff
  `2.16e-07` (tolerance `1e-5`). Note: the v0.6.0 scalar `rmsnorm` loop was
  already auto-vectorized by clang (`-O3 -ffast-math -march=native`), so the
  explicit AVX-512 RMSNorm forward is only 1.08–1.15× faster in the isolated
  microbench (backward 1.37–1.43×, SwiGLU forward-only 14.1–15.1×, SwiGLU
  step 1.19–1.29×, sigmoid 9.1–9.2×, silu 8.7–8.8×).

  **v0.8.0:** `kerna_grad_swiglu` is row-blocked parallel with a thread pool:
  thread `tid` takes rows `[r0,r1)` (split via `kerna_split_range`), walks them
  in groups of `rg` rows (`rg = 8` capped by `rg*N <= 4096`) holding `dg/du`
  for the group in a thread-private scratch `[rg,N]` pair, and reuses loads of
  each `Wg/Wu` 16-wide block and each `dWg/dWu` partial-panel block across the
  whole row group (stage B `dx` fixed accumulators `a0..a7`; stage C panel
  load/store once per group, first row stores as the partial init). Each
  thread's `dWg/dWu` partials live in its own `[K,N]` panel (no shared writes);
  a one-shot spin-then-sleep barrier, then a parallel reduce over disjoint
  `[0,K*N)` slices, adds the partials into the caller's `dWg/dWu`. `nth == 1`
  (small shapes, no pool, `KERNA_NO_PTHREAD`) accumulates directly into
  `dWg/dWu` with the same `rg` blocking and is bit-identical to v0.7.0.
  Parallel threshold `M*K*N >= 200,000` (`KERNA_V8_GRAD_MIN_WORK`). The
  scratch is one lazily grown global (`kerna_v8_cleanup_all` frees it at
  `kerna_ctx_free`). Measured SWIGLU_STEP (`@grad` swiglu fwd+bwd) v0.7.0 →
  v0.8.0: **2.31× / 2.45× / 3.15× / 3.03×** at S=64/128/256/512 (`S=64`
  78.98 → 34.20 µs, `S=512` 581.2 → 192.0 µs), all 7 unchanged-kernel control
  families 0.98–1.02×; end-to-end `examples/kerna_arch_v8_attn4.krn` (T=16
  step, the parallel path is not reached at M=16, gain is the rg-blocked
  single-thread path) 0.3163 → 0.2949 ms/step (**1.073×**), inference
  0.984× (unchanged kernel, noise). Real long-context crossover (seed 101,
  200 steps + 200 inference reps, min of 3 interleaved trials): `GDN_3to1` vs
  `ATTN4` `ms/step` ratio **1.061× / 0.959× / 0.894× / 0.778×** at
  T=64/128/256/512 (crossover at T=128), `infer_us` ratio **1.031× / 0.957× /
  0.639× / 0.815×**, `arena_peak()` ratio **0.874× / 0.792× / 0.681× /
  0.558×** (ATTN4 4.50/8.32/18.32/47.77 MB vs GDN_3to1 3.93/6.59/12.49/
  26.64 MB), analytic KV/state savings **65.6% / 70.3% / 72.7% / 73.8%**, and
  train MACs ratio **0.930× / 0.834× / 0.705× / 0.566×** (vs 1.026× at T=16).
  **v1.4.0:** parallel block-max tournaments for `argmax` / `top_k_idx`
  (per-chunk AVX-512 block-max skip or scalar insertion scan + strict-order
  merge, bit-identical across 1T/2T/4T), the deterministic `sample_topk_topp`
  chain (splitmix64 RNG), and the TreeStack-style `gdn_verify_tree` /
  `gdn_tree_slots` snapshot-stack kernel (Ershov-Last child ordering, one
  working GDN state + `E−1` saved slots; AVX-512 dh=16 step + scalar fallback).
  Heap scratch is shared and freed in `kerna_ctx_free` (`kerna_v14_cleanup_all`).
  **v1.5.0:** `flash_attn_decode_gala_i84` packed IEEE binary16 scales
  (`scale_f16=1`, software RNE conversion) and AVX-512 16-dim chunk kernels
  for dh=32/64 (any multiple of 16 up to 256); f16 mode reads scales through
  the conversion in the per-row path (1.10–1.23× slower than f32-scale GALA).
  **v1.6.0:** F16C hardware f16 conversion in the GALA `scale_f16=1` path
  (`_cvtss_sh`/`_cvtsh_ss`, `KERNA_F16C=0` software fallback, decision hoisted
  per decode call), packed 8-bit E8M0 exponent-only scales (`scale_f16=2`,
  one byte per scale, ceiling power-of-two, no underflow), and the multi-block
  long-row `softmax` path (column blocks across the pool for single rows with
  `D >= 16384` AVX-512 / 4096 scalar, two internal spin barriers, existing
  row-parallel / single-thread paths otherwise).
  **v1.7.0:** `gdn_verify_tree_i8` — the v1.4.0 tree verifier with per-head
  symmetric INT8 snapshot slots (`amax/127`, round half away from zero, one
  f32 scale per head) and the f32 working state kept in place (chains exact,
  one round trip per restored branch); heap scratch = `H*dh*dh*4` B working
  state + `slots*(H*dh*dh + 4*H)` B INT8 slots (freed in
  `kerna_v17_cleanup_all`).
  **v1.8.0:** `gdn_verify_tree_i8c` — the same verifier with **per-channel
  (per-column)** symmetric INT8 snapshot slots (`scale_j = max_i |S[i,j]|/127`,
  round half away from zero, `dh` f32 scales per head); heap scratch =
  `H*dh*dh*4` B working state + `slots*(H*dh*dh + 4*H*dh)` B slots; the dh=16
  AVX-512 pack/unpack is one zmm per state row (`_mm512_cvtepi32_epi8` /
  `_mm512_cvtepi8_epi32`, row-major scalar fallback), 1.15–1.16× the f32 tree
  (i8c/i8 0.99–1.00×).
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

## 8. Limits of v1.13.0

- No generics, modules, traits, closures, methods, strings as first-class values,
  dynamic arrays, or file I/O libraries. Since v1.32.0 there are three narrow I/O
  builtins — `load_f32(path, rows, cols)`, `save_f32(path, x)` (raw f32 arrays, no
  header/endian conversion) and `print_tensor(x [, n])` — but no general file, string
  or `argv` support.
- Tensor rank is limited to 1 or 2; only f32; no gather, conv, embedding, or
  batched >2-D ops. Since v1.30.0 single-row / single-column extraction
  (`tensor_row(x, i)`, `tensor_col(x, j)`) and whole-tensor `reshape` exist, and
  since v1.31.0 a general rank-2 box slice `tensor_slice(x, r0, r1, c0, c1)`
  does too (all materialised copies, differentiable); negative indices and
  strided zero-copy views do not. (Token embeddings are done as one-hot matmul;
  `rope(x, period)` supports the `[B*H*T, d]` head-batched layout on rank 2.)
- `@grad` has no *differentiable runtime* control flow: since v1.29.0 a
  static-range `for` loop with integer-constant bounds is unrolled at compile
  time (nested loops too; budget 4096 iterations) and `let mut` tensor bindings
  are SSA-versioned per assignment. `while`, `if`, runtime loop bounds and
  compound assignment remain rejected. Since v1.31.0 a `for j in 0..N` unroll
  can slice distinct per-layer weights out of a `[N*D, D]` stack with
  `tensor_slice` (scatter-ADD reverse into the one `d_ws` slab); true per-layer
  tensor arrays and array-of-tensor parameters still do not exist. Scalar
  parameters of `@grad` functions are non-differentiable constants. Adaptive
  early-exit is an inference loop
  (`for it ... { ... if conf >= thr { break; } tensor_copy(...) }`) written in
  Kerna, not a differentiable halting unit. Since v1.32.0 plans with ≥ 64 SSA ops
  are outlined into non-inline helper functions, which bounds the C compiler's
  memory (N=24 on `probe30` builds in 207 MB; v1.31.0 OOM'd at 2.15 GB) — the loop
  is still unrolled at compile time and the generated C still grows O(N).
- Net2Net growth in the runtime is **width-doubling only** (`H -> 2H`) for an MLP
  or SwiGLU FFN pair; no depth growth, no cross-layer cell surgery.
- `mse_loss`/`cross_entropy` produce `[1]`; the only axis reductions are
  `row_mean` / `col_mean` (v1.31.0; `[M,N]→[M,1]` / `[1,N]`); no row/col sum,
  max or general `reduce(axis)`.
- **`layernorm` (v1.31.0) is affine-free**: per-row `(x−mean)/sqrt(var+eps)`
  with population variance; gamma/beta must be applied outside (`mul`/`add`).
  `exp`/`log`/`div`/`row_mean`/`col_mean`/`layernorm` and `tensor_slice` are
  plain scalar-loop kernels with no AVX-512 path or thread-pool split.
- **Design note — unmaterialised views (`kiln`-style):** v1.31.0 keeps every
  slice/view/mean/LayerNorm result as a fresh materialised slab (exact memplan,
  alias-safe, `KernaTensor` is `{rows, cols, size, d}` with no stride field).
  Fusing `reshape/transpose/slice/concat` as index arithmetic into consumers
  (the `kiln` idea noted in `research/daily/2027-01-01-evening-sweep.md`) needs
  a stride/offset field on `KernaTensor`, strided addressing in every kernel
  that takes a tensor operand, and a memplan that counts views as 0 bytes — a
  larger, separate change (v1.32+ candidate), not attempted here.
- `int8_quant_eval` covers matrix multiplications only (not SwiGLU); no int8
  KV cache; KL divergence is not computed by the runtime.
- `gdn_scan` is a single-sequence rank-2 builtin (`[T, D]`, batch packed along
  rows is treated as one long sequence) with AVX-512 fast paths for `dh == 16`
  (v0.6.0 adds the vectorized reverse sweep; other `dh` and `KERNA_SIMD=scalar`
  stay scalar), no short convolution, no chunked parallel form, and a per-head
  RMSNorm without gain. `gram_cos_loss` covers only the cosine-Gram relational
  term (no Procrustes residual term) and is single-threaded. `rope` has a
  single-entry `(period, D)` cos/sin cache (rebuilt when T/period or D changes;
  no multi-shape cache); `softmax`'s fast `expf` is an approximation (max
  relative error 1.18e-7, not correctly rounded), is used only for rows with
  `D >= 16` and SIMD enabled, and clamps `x > 88` / flushes `x < -88`.
  The 5-seed `V5_gdn` vs `V4_loop4_LS` ablation on `mix_induction` (v0.6.0) is a
  TIE and is not iso-param/iso-compute (V5 18.3× params, 4.75× MACs, 3.17×
  slower per step); `gdn_scan` step is still 1.18× slower than full RoPE
  attention at T=64 (0.57–0.95× for T>=128). The **v0.7.0 compute-matched**
  ablation (`GDN_3to1` 3 GDN + 1 RoPE attn vs `ATTN4` 4 distinct full RoPE
  attention layers, both D=64, 0.99× params / 0.97× MACs) is a **REJECT** for
  the GDN hybrid: held-out CE 0.0006 (ATTN4) vs 0.1678 (GDN_3to1), accuracy
  100% vs 94.8% (−5.2pp, acc gate failed), 0.325 vs 0.364 ms/step at T=16.
  **v0.8.0 measured the full T=64/128/256/512 crossover** (real binaries, seed
  101, 200 steps, min of 3 interleaved trials, `harness/longctx_v080_results.json`):
  `GDN_3to1`/`ATTN4` `ms/step` ratio 1.061× / 0.959× / 0.894× / 0.778× and
  `infer_us` ratio 1.031× / 0.957× / 0.639× / 0.815× — the crossover is at
  **T=128**; `arena_peak()` ratio 0.874× / 0.792× / 0.681× / 0.558×; analytic
  KV/state savings 37.5% (T=16) / 65.6% / 70.3% / 72.7% / 73.8% (T=512). So
  the hybrid is a long-context (>T=64) latency+memory option only. `sigmoid`/
  `silu` are approximations via `kerna_exp512` (max rel err ~1e-7, clamped at
  ±88), and their gradients are elementwise only. RMSNorm forward is
  float-accumulated in AVX-512 vs double in the scalar fallback (parity
  `< 1e-5` normalized, measured 2.2e-07). `kerna_grad_swiglu` (v0.8.0) is
  row-blocked parallel with a parallel threshold `M*K*N >= 200,000`: shapes
  below it (incl. the T=16 arch example, M=16) stay single-threaded; the
  SWIGLU_STEP speedup vs v0.7.0 is 2.31–3.15× at S=64–512 on this 4-vCPU host
  (parallel scaling itself is limited by the host's multi-thread memory
  bandwidth: ~2.3× wall on the backward kernel at 4 threads), and the parallel
  path's dW reduction changes float association by ~1 ulp (parity 2.2e-07).
- No general KV-cache / GQA / sliding-window attention builtin; `gdn_scan` is
  the only state-compressing primitive (its state is reported analytically by
  `--print-mem-plan`, not allocated by a cache object). **v0.9.0**
  `flash_attn_rope` covers full (causal-free) single-head attention over one
  rank-2 `[T, D]` sequence — no multi-head/batched layout, causal mask,
  sliding window, or KV-cache object (its KV remains `2·T·D·4` B per layer,
  the same as the standard pipeline; only the O(T²) activations are removed).
  Its backward recomputes block scores twice (**7·T²·D** MACs/layer vs
  6·T²·D), so it executes +10.2%/+12.7% MACs at T=512/1024 while still being
  0.637–0.662× ms/step and 0.259–0.407× `arena_peak()` vs the standard
  pipeline on this host (memory-bound standard path); at T=16 it is ~6%
  slower (0.3118 vs 0.2942 ms/step). It is not bit-identical to the reference
  pipeline: double online `m/l` + `kerna_exp512` give ~4e-8 forward parity
  (gradients ~3e-11 vs the reference `@grad`). Auxiliary rotated Q/K and
  per-thread dK/dV partials live in a cached heap scratch O(T·D) (realloc on
  first use, freed in `kerna_ctx_free`; ≈0.66/3.67 MB forward/backward at
  T=1024, D=64, 4 threads) — the first-call `realloc` is outside the warm
  hot loop. The T=512/1024 three-way benchmark is a single-seed (101)
  random-token latency fixture (min of 3 interleaved trials, loadavg
  0.63→2.31); the 5-seed T=16 accuracy ablation was not re-run with the
  flash op (examples: `kerna_arch_v9_flash.krn` 100.0% / 0.000464 CE vs
  `kerna_arch_v8_attn4.krn` 100.0% / 0.000402).
- **v1.5.0 caveats:** packed f16 GALA scales trade 10–23% decode latency
  (software f16↔f32 conversion in the per-row scale path; no F16C intrinsic,
  no precomputed scale table — both tested/reverted) for 4–20% less cache
  (16 B/tok at hkv=2; 8 B/tok when the key has no stage). GALA f16 is still
  1.33–1.41× larger than the v1.2 INT8 cache (the 4-bit stage dominates at
  real head sizes), so the v1.3 byte limit is reduced, not removed. Binary16
  subnormal scales lose precision and scales below 2^-25 (amax ≲ 3.8e-6)
  round to zero (rel L2 collapses to 7.7% at 1e-6 amplitude); there is no
  per-tensor exponent offset and f16 overflow saturates at 65,504.
  `pos_dims`/`scale_f16`/`hq` must be literals; the AVX-512 chunk kernel
  requires `dh % 16 == 0` (dh=16/32/64 measured; dh=8 256-bit; others scalar),
  no masked tail chunk, single-threaded, inference-only. Scalar-vs-AVX differs
  by ~8e-8 (16-wide accumulation order); 1T-vs-4T and NO_PTHREAD are 0.0.
  The pipeline example is an integration/memplan demo with random weights (GDN
  chain starts from zero state; draft chain sampled from prefill logits) — not
  a trained model, and its random-weight activations (|V| ≈ 2.4) show the
  GALA positional-dim score error growing with KV amplitude (max abs 0.0059,
  rel L2 0.18% vs the unit-fixture 9.5e-5 / 2.6e-4 at amplitude 0.4).
- **v1.9.0 caveats:** BF16 is an **arithmetic** path, not a storage format — a
  bf16 activation stays an f32 arena slot holding a bf16-rounded value, so
  `arena_peak()` does not move; only the packed GEMM operands are 2 B/element
  (heap, outside the arena) and the dot products run on `vdpbf16ps`. The block
  speedup is **1.59–1.78×** (1.30–1.53× with a 10× activation outlier), not the
  2.7× raw instruction ratio, because of A packing, the per-call B-pack barrier
  and the bf16 round-trip of every result; error is bf16's 8-bit mantissa
  (0.40% rel L2 on random operands, max abs 0.094–0.105). The conversion itself
  is exact RNE and hardware==software bit-identical, so `KERNA_BF16=0` changes
  speed only. The K-axis study is a **kernel-level** measurement on synthetic
  random fixtures with a 10× per-channel key outlier — no trained model, no
  token acceptance, no long-context retrieval; the scalar NumPy reference in
  `tests/test_v19_parity.py` matches the C kernels to 9e-8 (16-token groups,
  exact in-flight staging, no BF16 residual key window). Grouped per-channel
  keys cut key reconstruction rel L2 **0.684% → 0.360%** (K8) and **11.35% →
  5.69%** (K4), but the K8/K4 gap stays **15.7–17.8×**: the collapse the paper
  reports for LLM acceptance (−0.25 pp) is **not reproduced** by this metric,
  and at g = 16 the 4-bit affine arm's attention weights are slightly worse
  than per-token's (0.00990 vs 0.00949 L1) because the per-group zero point
  contributes a group-constant score offset. All quantized arms are **slower
  than the f32 decode at L ≤ 4096** (1.18–1.55×) since the cache is still
  cache-resident there; the 2.5× B/token saving only pays off once the cache
  leaves the last level, which was not testable in this container (16K+
  batch-1 replays exceeded its budget). Grouped-mode metadata (`kaux`,
  `kstage`) is caller-allocated and visible in the memplan report; `key_group`
  is a literal and the last group is re-quantized on every append (no padding,
  no residual window). Bench windows: BF16 loadavg 0.13–0.26, K-axis
  0.26–0.32; absolute times move 2× or more with host load, only in-run ratios
  are claims.
- **v1.13.0 caveats:** the Orbit guard is static rank gating: `min_rank` is a
  compile-time integer literal supplied by the caller (e.g. `d−1` for a tracked
  non-commutative `S_d`); the kernel does not detect the group or its
  commutativity, and `min_rank=0`/omitted keeps the v1.12.0 α-rule behaviour.
  The guard changes the required `Hst` layout (size it from the effective
  modes; sema/memplan report it). `gdn_hybrid_i8_from_dense` uses the top-`rr`
  truncated SVD (degenerate singular values keep the standard basis in index
  order). The new i8c AVX-512 paths are single-threaded, 1T-vs-4T identical,
  the new dh=8/32/48/64 step kernels are shared by all three tree builtins
  (chain == f32 tree stays bit-identical; the dh=16 behaviour is unchanged)
  while the new AVX-512 snapshot pack/unpack paths are per-column (i8c)
  only; speed numbers come from a shared busy host (paired median of 7
  alternating scalar/AVX-512 trials).
- **v1.12.0 caveats:** the hybrid mode mask is a compile-time literal (the
  flat state shape depends on it) — the α-rule (`r / n_eff` from lab round 9)
  is applied by the caller, no adaptive rank per token. SIMD head-parallelism
  is capped by the head count: `gdn_step_rebasis_i8` gets 3.3× at H=4 but
  1.8× at H=2, and `r > 8` stays scalar; the hybrid kernel batches only its
  ReBasis heads of the same rank class (DH16 3×r4: 2.59×, DH32 1×r4: 1.18×).
  To make scalar and vector paths round identically the scalar int8 steps
  use pinned explicit `fmaf`/`divss` order, so v1.11.0 scalar numbers move in
  the last ulp; ReBasis i8 still shows ≤ 1 ulp output differences between
  scalar and SIMD on a minority of steps (≤ 7.2e-7 over 64–256 tokens, 0 int8
  code flips on all tested fixtures). Random synthetic fixtures only (no
  trained model / Δloss); measurements from a shared 4-vCPU host, min of
  trials, scalar arm bimodal in some windows.
- **v1.11.0 caveats:** `gdn_step_rebasis` / `gdn_step_rebasis_i8` reproduce the
  lab's ReBasis algorithm (one int8 round trip per factor per token, load-time
  MGS QR re-orthonormalization, stored pre-QR codes) on **random synthetic
  sequences** — no trained model and no task loss: the lab's model-level Δloss
  0.0000 (r=4 i8 lossless, 6,144 → 1,584 B/seq over 12 heads) is not re-run.
  The rank-4 tier is only safe when the state is low-rank: with the decay gate
  pinned to α=0.5 rel L2² is 1.6e-3 (dh16) / 1.8e-3 (dh32) vs dense int8
  4.3e-5 / 4.2e-5, but at α=0.95 (memory ~20 tokens) the state is not low-rank
  and r=4 collapses (rel L2² 0.39 dh16, 0.54 dh32; state Frobenius² 0.30 /
  0.51) while dense int8 stays 3.4e-4 / 4.7e-4; there is no adaptive rank
  (r is a literal; r=2 i8 is the 15–31× byte tier with 3e-2 error at α=0.5).
  At r=dh f32 the state stays exact (rel L2² 4.4e-14) although U loses
  orthogonality (max|UᵀU−I| ≈ 0.65) because the truncated direction is the left
  null vector of M' (product unchanged); i8 storage restores orthogonality
  (≤ 2.4e-7) via MGS QR. The int8 quantizer is discontinuous at rounding
  boundaries (1-LSB code flips: relative metrics move ~1e-5, raw output sums
  up to ~0.03% of the L1 scale — parity uses 5e-4·L1 tolerance for sums).
  Small-matrix eigensolver is cyclic Jacobi in f64 on (r+1)×(r+1) with the
  Householder complement cast to f32 (an r=dh=64 case would be a 65×65 Jacobi).
  All new kernels are scalar, single-threaded and inference-only: r4 i8 costs
  12.5 µs/step at dh16 H=4 (≈90× the dense `gdn_scan` AVX-512 path 0.13 µs),
  9.5 µs at dh32 H=2 (vs 0.77 µs) — the gain is state bytes, not speed;
  `gdn_scan_i8` is scalar too (14× dense f32 at dh16 is not apples-to-apples).
  The host had loadavg 0.37–0.40 during the benchmark window; absolute times
  are window-specific.
- **v1.10.0 caveats:** `flash_attn_decode_gala_pc4` reproduces the *format* of the
  Track B `pc_all22_4bit` latent arm (per-channel affine 4-bit, f16 scale + f16
  zero, group 128, all channels), not the trained GALA latent model: Kerna's
  caches hold post-RoPE K and V directly (no 22-channel shared latent, no
  up-projection), so the model-level `Δloss 0.0000` lossless claim is **not
  re-run**; the kernel-level error on random GQA 4:2 dh=16 fixtures is rel L2
  **5.42% / 10.8% / 8.41%** at L=512/1024/4096 (rel L2² 2.94e-3 / 1.17e-2 /
  7.07e-3) for group 128 and 4.48–8.47% for group 16, against gala_i84's
  0.02–0.05%. Positional (RoPE) dims are quantized like every other channel
  (the all22 arm had no pos_dims exemption). f16 metadata rounds scale/zero to
  binary16: a range below ~1e-7 rounds the scale to 0 and collapses the group
  to its zero point (absolute error ≤ 1.5e-7); no f32/E8M0 metadata variant.
  pc4 decode is **1.53–1.91× the f32 decode** at L ≤ 4096 and slower than
  gala_i84 (1.25–1.52×) because of the per-row unsigned nibble unpack and
  per-group metadata; the benefit is the 34.0 B/tok cache (7.53× smaller than
  f32 GQA, 3.65× / 3.18× smaller than gala_i84 f32/f16-scale). The stage
  buffers (2 × group × DKV × 4 B) are caller scratch outside the B/tok figure.
  Single-threaded, inference-only, literal group, last partial group (< group)
  stays exact in the stage. Autotuner: the authoring host was under loadavg
  ~4–5 so wall minima swing 2–3×; the tool times summed per-thread CPU time
  with ns-resolution clocks and takes per-call minima over interleaved
  configs/passes, yet a `CLOCK_PROCESS_CPUTIME_ID`-based measurement is
  tick-coarse here and was not used. The generated table is an exact-shape
  lookup from this host; only 64×256×256 cleared the 5% margin (mc=8, ncb=4,
  kt=0, nth=2; 1.88× tuner, 1.32× release-bench wall, 1.16× confirmation) —
  the other 7 measured shapes kept the fixed tile, and ncb 1/2 microkernels
  and kt blocking were never selected. `KERNA_POOL_SPIN=0` is used by the
  tuner harness so idle worker spin time is not counted. The full test suite
  was run as 3 consecutive parts (host load exceeded the single-command time
  budget); every part printed `ALL_TESTS_PASSED` and `harness/tests_v1100.json`
  merges the results (41/41 compile-fail, v1.10 parity 21/21).
- **v1.8.0 caveats:** `gdn_verify_tree_i8c` fixes the outlier-10× limit of
  v1.7.0 with per-channel (per-column) INT8 snapshot slots: outlier-10× rel L2
  **0.145–0.261%** (bench seeds; test seeds 0.162–0.241%) vs per-head
  0.64–1.26% (test 0.90–1.71%), uniform **0.264–0.278%** vs 0.454–0.485%,
  chains still exact (0.0) — on random fixtures (state-output parity, not a
  trained-model loss). Costs: the slot is 1,280 B instead of 1,040 B (per-slot
  saving 3.20× vs 3.94×; bin255 stack 13,056 B = 2.51× vs 2.88×, still 2.51×
  on `(1+slots)` and 80.0× vs naive clones), latency 1.15–1.16× the f32 tree
  (1.25–1.28× scalar; i8c/i8 0.99–1.00×) and 1.64–1.67× flat `gdn_scan`.
  **Per-column is one axis:** it fixes the value-channel (state column) axis
  of the outlier-10× rule; a key-channel-only outlier (k10x probe) leaves
  0.574% (per-head 1.089%, per-row 0.223%, row×col 0.307%) — the two-axis
  row×col geometric scale (1,536 B slot) was simulated only; fp16 slots
  (0.008–0.014%, 2,048 B, 1.78× bin255 stack) simulated only; WHT-2D rejected
  (1.4× worse uniform). Quantization is discontinuous at 0.5 rounding
  boundaries: scalar-vs-AVX-512 differs by 1.018e-05 on BIN63_I8C_SUM (one
  1-LSB flip; tolerance 5e-5), torch max 3.391e-03 / numpy 0.0247 (one flip
  each); 1T-vs-4T and NO_PTHREAD are 0.0. Single-threaded, inference-only,
  heap scratch outside `arena_peak()`, benchmark window loadavg 0.23–0.40.
  The integrated example `kerna_infer_v18_full.krn` decodes attention only on
  the main chain (no tree-attention mask builtin; branches verified in the GDN
  trunk only), uses random weights and zero state0, and is an
  integration/memplan demo (arena 948,288 B == plan).
- **v1.7.0 caveats:** `gdn_verify_tree_i8` trades accuracy and ~15%
  latency for tree-stack memory: the snapshot-slot savings are exact
  (**3.94× per slot at dh=16**, 3.76× at dh=8) but the total `(1+slots)` state
  saving depends on the tree (2.48–2.88× at bin31–255; a chain with 0 slots
  keeps its 4,096 B f32 working state unchanged — 1.00×). The int8 snapshot
  round trip is lossy on restored subtrees: rel L2 **0.41–0.48%** (max abs
  0.037–0.088) uniform and **0.90–1.71%** (max abs 0.13–0.63) outlier-10× on
  random fixtures (H=4, dh=16, D=64); this is a state-output error on random
  inputs, not a trained-model loss measurement (the Track B M4_GALA probe saw
  no *model-loss* change at int8 GDN state — 0.1627 equal to fp32 — on its
  164k-param synthetic task, which is why the quantization was tried here).
  Symmetric per-head `amax/127` sets the scale from the largest state element,
  so a single 10× outlier column costs ~2–3× rel L2 (the outlier bounds above)
  — there is no per-row/per-channel scale, no Hadamard rotation, no 4-bit or
  fp16 mode. The active state is NOT quantized (rejected alternative: per-step
  int8 working state, simulated in NumPy/PyTorch, is 1.18–1.45× worse on
  trees and 0.37–2.18% rel L2 on chains where this kernel is exact; it would
  shrink the whole buffer 3.94× incl. chain16 but was not implemented in C).
  Quantization is discontinuous at 0.5 rounding boundaries: torch agrees with
  the kernel's `I8_SUM` to ≤4.6e-5 on all 13 fixtures, while the independent
  numpy reference's f32 state differs by ~1e-6 and flips one int8 code in
  BIN127 (`I8_SUM` diff 0.0247, MAE stat diff 2e-6). Single-threaded,
  inference-only; heap scratch outside `arena_peak()`; latency 1.14–1.16× the
  f32 tree per call on AVX-512 (1.06× scalar) and 1.65–1.71× slower than flat
  `gdn_scan`; benchmark window loadavg 6.13–6.40 (shared 4-vCPU host) so the
  µs values are window-specific while the in-run f32/i8/scan ratios are the
  signal. No new `examples/` pipeline and no training result.
- **v1.6.0 caveats:** F16C conversion is compiled in only when the C compiler
  enables `__F16C__` (`-march=native` on this host, or `-mf16c`); otherwise
  the software converter runs and the F16C speedup is 0. `KERNA_F16C` is a
  process-wide switch, not per call. E8M0 (`scale_f16=2`) fixes the f16
  underflow (5.70e-4 vs 7.72e-2 at amp 1e-6) and saves another 8 B/tok vs f16
  (24 B/tok vs f32-scale at hkv=2), but its power-of-two scales cost
  **1.86–2.17× the f32-scale rel L2** on normal amplitudes (rel L2 4.3–5.9e-4
  vs 1.9–2.7e-4; still ~6–7× better than INT8) and it is 1.08–1.13× slower
  than f32-scale GALA and only 0.97–1.07× of the F16C f16 path; it is still
  1.17–1.38× larger than the v1.2 INT8 cache (the 4-bit stage dominates at
  real head sizes). The E8M0 encoder is ceiling-only (no nearest/round), so
  up to one bit of the INT8 range can be wasted; the exponent range is
  checked (`e` clamps to 254, no NaN/Inf scale encoding). Row widths count
  whole f32 words: an odd HKV / partial scale word wastes padding bytes
  (HKV=1 gets no byte saving over f16; HKV=2 saves 1 word per row = 8 B/tok
  K+V). The softmax long-row path is host-load sensitive: in the clean
  0.76–0.86 loadavg window 4T beats 1T by 1.52–3.34× for D=16K–131K, but in a
  loadavg 3–5 window the pthread pool's 4T dispatch measured 200–280 µs
  (the same CFS-quota effect seen in v1.4.0), making the 4T path ~25–30×
  slower than 1T at every D — hence the conservative compiled threshold
  (16384 AVX-512, 4096 scalar), the env override, and the fact that small rows
  never enter the pool path. The long path adds a second thread-parallel
  schedule for `rows < nth` only; `rows >= nth` still parallelises over rows
  (no 2-D block split), and the multi-block sum reduces per-block double sums
  in thread order (≤1 ulp difference vs the single-thread kernel; measured
  0.0 on the test fixtures because the f32 inverse rounds identically).
- **v1.4.0 caveats:** the parallel tournament only pays off at multi-million
  vocab on the shared 4-vCPU authoring host: the pthread pool's 4-thread no-op
  dispatch measured ~390 µs (3T ~59 µs, 2T ~0.7 µs hot) in a loadavg 4.7 window,
  so at typical vocab (≤200K, where the single-thread AVX-512 scan is already
  0.6–10 µs) the 4T tournament was slower (up to ~50×); in loadavg 3.8–4.1
  windows the measured crossover was ~4M vocab (4M: top_k 225→84 µs, argmax
  251→71 µs; 8M: 762→428 / 718→423 µs; 16.7M: top_k tie, argmax 6.9→3.3 ms)
  and the compiled threshold is 2^22 for both. The threshold is host-load
  dependent and env-overridable; in one cleaner window 4T-forced at 65K–200K
  was 2.2–3.0× faster for argmax but 1.5–1.6× slower for top_k, so the shared
  threshold is conservative. `sample_topk_topp` is a single-step deterministic
  sampler over top-k candidates only (k ≤ 128): no min-p / repetition penalty /
  typical sampling, no multi-token loop, and the softmax uses libm `expf` in
  float32 (the NumPy/PyTorch reference applies exp in float32; token ids agree
  exactly on all 17 sampling token outputs). `gdn_verify_tree` is a single-layer GDN
  prototype over one `[H, dh, dh]` state: no attention KV-cache tree
  verification, no short convolution, no batched/ragged trees (one rank-2
  `parents` array), single-threaded, and AVX-512 vs scalar differs by ~1–2e-7.
  The memory saving is analytic (peak live states 1+slots vs N naive node
  clones; stack scratch is heap, outside `arena_peak()`); the kernel is
  1.0–1.45× slower than a flat sequential `gdn_scan` of the same N node updates
  in the AVX-512 bench (DFS event dispatch + per-node state load/store) — the
  win is state memory (6.2–31.9× here), not speed.
- **v1.3.0 caveats:** `flash_attn_decode_gala_i84` packs int8 base codes and
  4-bit stage nibbles inside f32 tensors (no int8/int4 tensor type; `tensor_sum`
  on a packed cache is meaningless), requires `DKV % 4 == 0`, is single-threaded
  and inference-only. The mixed cache is **larger than the v1.2 INT8 cache**
  (1.55× at dh=16, 1.67× at dh=8) — it is an accuracy upgrade (rel L2 16×
  smaller), not a byte saving over INT8; vs f32 GQA it is 2.06× (dh=16) / 1.60×
  (dh=8) smaller. At this tiny head dim the two per-head f32 scales cost
  8/dh B/elem (0.5 B/elem at dh=16, 1.0 at dh=8), so 124 B/tok (dh=16) is
  roughly what a hypothetical fp16 cache (128 B/tok) would cost; the packing
  only beats fp16 for dh ≥ 64 or with a half-precision scale type (not
  implemented). The 4-bit stage is an **additive residual refinement**, not
  GALA's shared low-rank base amortized over visits/layers (this single-layer
  decode kernel has no visit dimension and no learned up-projection), so the
  GALA-8 38-vs-50 B/token byte win does not carry over directly. Accuracy was
  measured on random fixtures (T ≤ 64, uniform + one 10×-outlier channel per
  head) only — not on trained-model KV distributions or long contexts; the
  `pos_dims` choice (key positional dims kept at base INT8 only) costs almost
  nothing in the measured fixtures (rel L2 0.0220% at pos_dims=4 vs 0.0208% at
  pos_dims=0) because the value quantization dominates the output error, but
  protecting the same dims in the **value** as well costs ~5–9× accuracy
  (symmetric protection: rel L2 0.104% at pd=2, 0.201% at pd=4). Per-token
  decode is +56% (dh=16) / +35% (dh=8) slower than f32 decode on this CPU
  (nibble unpack + second FMA), measured on a loaded shared host (loadavg
  4.21, 3 interleaved trials, 1T/2T/4T identical within ~2% because the decode
  kernels are single-threaded). `@grad` rejects the builtin at build time
  (`inference-only`), covered by `tests/compile_fail/grad_fail_decode_gala.krn`.
- **v1.2.0 caveats:** `flash_attn_decode_i8` stores packed int8 codes inside
  f32 tensors (no int8 tensor type; `tensor_sum` on a packed cache is
  meaningless), requires `DKV % 4 == 0`, is single-threaded and inference-only;
  its accuracy was measured only on random fixtures (T ≤ 64), not on trained
  model KV distributions or long contexts, and per-head amax scaling degrades
  ~2.2× on outlier-heavy KV (Walsh–Hadamard rotation and 4-bit were evaluated
  in `tests/test_v12_parity.py` and not shipped). `flash_attn_rope` now hands
  work items out with an atomic work-stealing cursor, so per-thread dK/dV
  partial grouping — and thus the last bits of the gradient sum — depend on
  thread scheduling (run-to-run differences ≤ ~2e-9 normalized, tolerance
  1e-5). `top_k_idx`/`argmax` cover finite logits: NaN entries are never
  selected (NaN inside the first `k` entries of a row is unspecified); no
  top-p/temperature/RNG sampling chain exists. 1T/2T/4T scaling was measured on
  an externally loaded shared 4-vCPU host: 2T scales (1.65–1.82×), 4T is not
  reproducible (0.63–2.12×) and all numbers carry their loadavg windows in
  `harness/paired_v120_results.json`.
- **v1.1.0 caveats:** `flash_attn_rope` now supports causal masking and GQA
  (head layout must be fixed by an integer-literal `hq`; no runtime head count),
  and `flash_attn_decode` provides a single-token KV cache (cache tensors are
  explicit rank-2 `[CAP, HKV*dh]` buffers; no paged/batched cache, no
  sliding-window attention, no decode autodiff — decode is inference-only).
  RoPE caches 4 `(period, D)` tables (LRU-by-round-robin eviction); GQA
  requires the query head count to be a multiple of the KV head count with
  contiguous grouping. The AVX-512 GEMM fast paths cover `dh % 16 == 0` plus a
  masked-lane path for `dh == 8`; other head dims (e.g. 24) use the scalar
  GEMM tail (correct but slow). The T=512/1024/2048 MHA-vs-GQA benchmark was
  recorded on a noisy shared 4-vCPU host (loadavg 3.2–7.0; 4-thread per-trial
  ms/step was bimodal) — all loadavg windows and raw trials are stored in
  `harness/longctx_v110_results.json`, and a stable single-thread alternating
  paired check is stored in `harness/paired_v110_results.json`. GQA's measured
  win is KV cache bytes (50% / 75%) and arena/RSS, not step latency (GQA_4to2
  ≈ 0.92–0.99× MHA single-thread; GQA_8to2 1.65–2.13× slower with `dh=8`).
  PyTorch parity (flash fwd+bwd+decode 63 metrics max 3.84e-06; GDN_3to1_flash
  full model 49 metrics max 3.95e-05) is CPU-only; GPU/CUDA and Kaggle
  T4/TPU were not run in this version (zero paid compute).
- **v1.0.0 caveats:** no compiler/runtime changes (milestone release); the
  T=512/1024/2048 4-arm benchmark (`harness/longctx_v100_results.json`,
  `benchmarks/v100_release_results.json`) is a single-seed (101) random-token
  latency fixture from a loaded shared-host window (loadavg 2.44→4.09, 3
  interleaved trials, min-of-3 headline, large per-trial spread) — the ordering
  (`GDN_3to1_flash` fastest at every T on min and median; `ATTN4_flash`
  0.55–0.57% smaller `arena_peak()`; `GDN_3to1`/`GDN_3to1_flash` tie for the
  smallest KV) is the result, absolute numbers are window-specific. Standard
  `ATTN4` has no measured T=2048 row (skipped by the 256 MB predicted-arena
  rule; 488,673,536 B predicted). The 5-seed T=16 paired check of the flash
  rewrite and the T=16 op parity spot check (2.98e-08 fwd, ≤8.7e-11 grad) were
  scratch binaries saved in `harness/v10_seed_check_results.json`, not a
  committed driver. The v10 example's seed-202 streams are a deliberate
  choice (seed 101 = 75% under the flash numeric path; see the JSON). No GPU
  backend exists yet: the `--backend cuda` emitter is source-emission only and
  untested on hardware — a real CUDA/HIP/T4/TPU backend, multi-head/GQA/causal
  `flash_attn_rope` and a streaming KV cache for T≥4096 remain v1.1+ work.
- **v0.9.0 auto arena caveats:** the compiled slab is the static-plan peak +
  `max(64 KiB, peak/16)` (floor 1 MiB); the simulation is exact for the
  tested programs (runtime `arena_peak()` == plan for every example and
  benchmark build), but recursive functions that allocate tensors are only
  counted through their first active frame and arena use that depends on
  runtime data is bounded only by the static peak — raise the slab with
  `KERNA_ARENA_MB` in those cases. `KERNA_ARENA_MB=0.01` on `test_v9_ops.krn`
  fails cleanly with `arena exhausted` (exit 1), confirming the override.
- The CPU backend is optimized for small/medium square GEMM and MLP/Transformer-block
  shapes on AVX-512-VNNI hosts; no claim is made that it beats MKL/PyTorch for
  large GEMMs, GPU workloads, or full LLM training. On the authoring host (v0.4.0,
  min-of-9 interleaved, loadavg 4.5-6.0) the packed-B f32 kernel beat PyTorch MKL
  at 64-1024 (1.6-3.1x) and the VNNI W8A8 kernel beat `torch._int_mm` at 64 but
  was 0.65-0.92x at 256-1024 (raw INT8: 9.6x faster at 64, 0.68x at 256, 1.02x
  at 512, 1.17x at 1024). Non-AVX-512 hosts use the slower v0.3.0 AVX2 kernels.
- One W8A8 activation row out of 1024 in the 1024x1024 x 1024 random microbench
  quantizes one element 1 LSB differently from the (clang auto-vectorized, FMA-
  contracted) scalar reference (checksum rel diff 2.85e-05); int32 dot products
  are exact and raw INT8 (sx = 1) parity is 0.0.
- The v0.4.0 champion and RSI gens 4-6 results are S0-tiny (T=16, V=8, D=32, one
  synthetic `mix_induction` task, <= 1200 steps); the looped k=4 core uses 3.7x
  the MACs of A1 at stored-parameter parity (no equal-FLOPs unrolled control at
  this budget).
- Compiler diagnostics are single-error (first error aborts compilation).
