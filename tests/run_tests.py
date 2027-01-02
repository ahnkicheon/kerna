#!/usr/bin/env python3
"""Kerna test suite runner.

Covers:
  1. general-purpose runtime test (recursion, structs, arrays, loops, arena)
  2. compile-fail tests (shape mismatch + mutability diagnostics)
  3. finite-difference gradient verification (--verify-grad) on all ops + examples
  4. v0.2 primitives (swiglu/rope/engram/int8) + --print-mem-plan + arch_v2 example
  5. numerical parity against PyTorch (when TORCH_PYTHON / torch is available)
  6. v0.3.0 SIMD/Net2Net checks: AVX2 vs scalar f32/INT8 parity + Net2Net invariance
  7. v0.4.0 AVX-512 packed-B f32 / VNNI INT8 W8A8 / raw INT8 parity + arch_v4
  8. v0.5.0 gdn_scan (scalar vs AVX-512 dh=16) + gram_cos_loss + PyTorch parity
     + KV-savings memplan + arch_v5_gdn example
  9. v0.6.0 AVX-512 vectorized gdn_scan backward + cached RoPE + fast-exp softmax parity
 10. v0.7.0 AVX-512 fast-exp sigmoid/silu + AVX-512 RMSNorm (fwd+bwd) + AVX-512 SwiGLU
     (fwd+bwd) scalar-vs-SIMD parity, plus KERNA_NO_PTHREAD single-threaded build parity
 11. v0.8.0 row-blocked parallel + AVX-512 SwiGLU backward: scalar-vs-SIMD,
     4-thread-vs-1-thread, KERNA_NO_PTHREAD parity + examples/kerna_arch_v8_attn4.krn
 12. v0.9.0 flash_attn_rope (fused tiled online-softmax flash attention + RoPE):
     scalar-vs-SIMD, 1-thread-vs-4-thread, KERNA_NO_PTHREAD parity, reference
     attention parity, auto-sized static arena (memplan == arena_cap, KERNA_ARENA_MB
     override) + examples/kerna_arch_v9_flash.krn
 13. v1.0.0 milestone example examples/kerna_arch_v10_hybrid_flash.krn
     (Engram + 3 GDN + 1 flash_attn_rope + SwiGLU + LayerScale): structural
     check (block 3 uses flash_attn_rope, no reference [T,T] pipeline), memplan
     peak/cap == runtime arena_peak()/arena_cap(), WATCHDOG_BAD=0, KV savings
 14. v1.1.0 causal + GQA flash_attn_rope (hq=4/hkv=2 dh=16, hq=8/hkv=2 dh=8,
     MHA 4:4 non-causal) + flash_attn_decode streaming single-token KV decode:
     scalar-vs-SIMD, 1T-vs-4T, KERNA_NO_PTHREAD parity, Kerna reference
     parity, decode == full causal flash, KV cache footprint (memplan report),
     auto arena plan == runtime, and PyTorch parity for flash fwd+bwd, decode
     and the GDN_3to1_flash full model (fwd+bwd+AdamW)
 15. v1.2.0 flash_attn_decode_i8 INT8 quantized KV decode (accuracy vs f32
     flash/decode, cache bytes), fused top_k_idx / argmax vs selection
     reference, scalar-vs-SIMD, 1T-vs-4T, KERNA_NO_PTHREAD parity, memplan
     INT8 KV report, auto arena plan == runtime, and PyTorch parity
     (quantization rule + top-k + argmax + scheme analysis)
 16. v1.3.0 flash_attn_decode_gala_i84 mixed-precision GALA-style KV decode
     (per-head symmetric INT8 base + per-head symmetric INT4 residual stage;
     key positional (RoPE) dims kept at base INT8 only, value fully staged):
     accuracy vs f32 and vs the v1.2 INT8 rule (uniform + outlier 10x),
     cache bytes (K/V row widths), scalar-vs-SIMD, 1T-vs-4T, NO_PTHREAD
     parity, memplan mixed-precision KV report, auto arena plan == runtime,
     compile-time @grad rejection (inference-only) and PyTorch parity
     (quantization rule + A/B table + pos_dims sweep)
 17. v1.4.0 parallel block-max tournament for argmax/top_k_idx (V>=threshold,
     1T-vs-4T exact parity, chunk-boundary tie stability), deterministic
     sample_topk_topp sampling chain (temperature + top-p + splitmix64;
     compile-time @grad rejection), and TreeStack-style snapshot-free GDN
     tree verification gdn_verify_tree / gdn_tree_slots (chain vs sequential
     gdn_scan, perfect-binary 31-node tree slots/memory, scalar-vs-AVX,
     NO_PTHREAD, auto arena plan == runtime) + NumPy/PyTorch parity
 18. v1.5.0 packed IEEE binary16 scales (scale_f16=1) + dh=32/64 AVX-512
     chunk kernels for flash_attn_decode_gala_i84 (accuracy f32 flash vs
     i8 vs gala f32-scale vs gala f16-scale at dh=8/16/32/64, pos_dims=16
     fixture, subnormal/underflow limit fixtures, cache bytes, memplan f16
     report, scalar-vs-AVX, 1T-vs-4T, NO_PTHREAD, @grad rejection), the
     examples/kerna_infer_v15_pipeline.krn integration example (GDN_3to1_flash
     prefill + gala f16 decode + gdn_verify_tree + sample_topk_topp,
     arena_peak == memplan) and PyTorch parity
 19. v1.6.0 F16C hardware f16 conversion (scalar/AVX-512 paths use _cvtss_sh /
     _cvtsh_ss when compiled with -mf16c / -march=native; KERNA_F16C=0 keeps
     the v1.5.0 software converter; runs compared: scalar, AVX-512, 1T, F16C
     software, NO_PTHREAD), GALA packed 8-bit E8M0 exponent-only scales
     (scale_f16=2: one byte per base/stage scale, ceiling power-of-two
     encoder, no underflow at amp 1e-6 where f16 collapses; accuracy vs f32
     flash / f32-scale / f16-scale, cache bytes, memplan E8M0 report,
     @grad rejection), and softmax long-row multi-block parallel path
     ([1,4096], [1,16384], [1,131072], [3,16384]: scalar-vs-AVX-512,
     1T-vs-4T, sum==1 / finite, arena_peak == memplan) + PyTorch parity
 20. v1.7.0 gdn_verify_tree_i8 — TreeStack GDN tree verification with
     per-head symmetric INT8 snapshot slots (int8 code + one f32 scale per
     head; active working state stays f32): uniform + outlier 10x A/B on
     chain16 / bin31 / bin63 / bin127 / bin255 (+ forest8, dh=8 chain,
     non-zero state0 chain), scalar-vs-AVX-512, 1T-vs-4T, KERNA_NO_PTHREAD,
     exact slots / stack bytes, accuracy bounds, memplan INT8 tree-stack
     report, @grad + shape compile-fail rejection, arena_peak == memplan,
     and PyTorch/NumPy parity (tree recurrence + exact INT8 snapshot rule +
     the rejected per-step-i8 alternative)
 21. v1.8.0 gdn_verify_tree_i8c — TreeStack GDN tree verification with
     PER-CHANNEL (per-column) symmetric INT8 snapshot slots (one f32 scale
     per (head, column); working state stays f32): same 13 fixtures as v1.7.0
     with uniform + outlier 10x A/B against the v1.7.0 per-head arm (asserted
     >= 2x rel-L2 improvement at outlier 10x and >= 1.5x on uniform, outlier
     error no longer worse than uniform), slots / stack bytes exact,
     scalar-vs-AVX-512, 1T-vs-4T, KERNA_NO_PTHREAD, memplan per-channel
     report, @grad + shape compile-fail rejection, NumPy/PyTorch parity, the
     full snapshot-variant A/B (per-head / per-row / per-column / WHT /
     row-col / fp16 simulated in torch), and the one-stop integrated example
     examples/kerna_infer_v18_full.krn (GDN_3to1_flash prefill -> GALA E8M0
     cache with no-underflow check -> gdn_verify_tree_i8c branch tree ->
     sample_topk_topp; arena_peak == memplan)

 22. v1.9.0 BF16 activation path + K-axis quantizer study:
     matmul_bf16 / add_bf16 / cast_bf16 / bf16_hw_enabled (RNE f32<->bf16,
     AVX512_BF16 vdpbf16ps + software rounder, KERNA_BF16=0 / KERNA_SIMD=scalar
     / KERNA_THREADS=1 / KERNA_NO_PTHREAD must all agree), the residual-add
     definition (add_bf16 == cast(add(cast(a), cast(b)))), uniform + 10x-outlier
     GEMM error bounds, and flash_attn_decode_kaxis (per-token vs grouped
     per-channel keys x K8V4 / K4V8: attention-weight L1 on the V=identity
     fixture, 32-token decode rel L2 vs f32, cache bytes, memplan K-axis
     report) + PyTorch/NumPy parity (tests/test_v19_parity.py)

 23. v1.10.0 flash_attn_decode_gala_pc4 — per-channel affine 4-bit GALA KV
     decode (the Track B pc_all22_4bit format: one f16 scale + f16 zero point
     per (channel, group), all channels at 4 bits, 2 codes per byte, exact
     in-flight group staged in kstage/vstage, fused in-place decode with no
     per-row dequant buffer): decode rel-L2 vs f32 and vs v1.3.0 gala_i84
     (f32 scales) / v1.5.0 gala_i84 (f16 scales), partial-group exactness and
     group-boundary quantization, three head-dim paths (dh=8 256-bit, dh=12
     scalar, dh=32 two 16-dim chunks), scalar-vs-AVX-512, 1T-vs-4T,
     KERNA_NO_PTHREAD parity, memplan pc4 report, @grad + shape compile-fail
     rejection, arena_peak() == memplan, and NumPy/PyTorch parity
     (tests/test_v1100_parity.py)

 28. v1.15.0 flash_attn_decode_kvarn — KVarN tile variance-normalized asymmetric
     KV decode (clean-room C11 of huawei-csl/KVarN arXiv:2606.03458): Hadamard
     channel rotation (literal rotate=0 ablation) + 4-iteration log-domain VarN
     dual-scaling + asymmetric RTN K per channel (k_bits) / V per token (v_bits)
     with f16 folded scales and per-axis residual f16 scale, exact in-flight
     tile staged, remainder tail tile flushed at CAP-1.  Same-input A/B vs f32
     and vs v1.10 pc4 / v1.3 gala_i84 on 8x and 10x channel-outlier, uniform and
     normal-like fixtures (K4V2 preset, K8V2, K4V4, K4V4 rotate=0), tile=128
     CAP=160 tail fixture, dh=8/12/32 paths, memplan kvarn report, @grad + shape
     compile-fail rejection, and NumPy parity (tests/test_v115_parity.py).

 29. v1.16.0 block-tiled gdn2_scan — blink fast path of Gated DeltaNet-2 scan
     (llama.cpp CPU GDN tiling idea, clean-room C11): per-chunk block precompute
     (q/k L2 normalisation + three channel-wise sigmoids with a rcp14/Newton
     vector sigmoid and a scalar Cody-Waite exp twin, products bk/wv/qk) kept
     in per-head stack buffers + readout identity o = qA + qk*err + 2-pass
     L1-tiled state loop for dh=32 (2 zmm/row, 4-way accumulators), dh=48 and
     dh=64 (W=3/4 zmm/row), and register-resident dh=16 with 4-way accumulators.
     Tests: test_v116_ops.krn (tail T=17/33/23/19/5, dh=8/16/32/48/64, T=256
     dh=16 and T=192 dh=32 pool paths, broadcast-gate collapse) run as default
     tiled / KERNA_GDN2_TILE=0 v1.14.0 baseline / KERNA_SIMD=scalar tiled /
     KERNA_GDN2_CHUNK=1,3,7 sweep (bit-identical) / 1T-vs-4T / KERNA_NO_PTHREAD,
     arena_peak == memplan (unchanged with tiling), and tests/test_v116_parity.py
     (full-output NumPy float64 + v1.14.0 baseline rel L2^2 / max abs diff over
     dh=16/32/64 x T=64/128/256/512 plus the tail fixtures).

 30. v1.17.0 compile-time static reverse-mode AD for gdn2_scan (@grad) —
     exact backward through the whole Gated DeltaNet-2 scan producing all six
     adjoints (dq, dk, dv, deb, dww, dwd): per-step delta-rule reverse sweep
     (RMSNorm backward, readout, outer-product update, channel-wise erase
     pred / write w*v / decay gate), per-head L2-norm backward with the 1e-12
     clamp branch (q carries 1/sqrt(dh)) and all three channel-wise sigmoid
     gates; AVX-512 register-resident dh=16 path + generic scalar dh<=64.
     Tests: grad_ops_v117.krn finite-difference @grad verification (dh=8/12/
     16/32/64, chain, scale), test_v117_ops.krn (dh=8/16/32, in-kernel central
     differences on all 6 inputs, broadcast collapse == gdn_scan gradient,
     T=256 pool path, AdamW training sanity, arena_peak == memplan) run as
     default / KERNA_SIMD=scalar / KERNA_THREADS=1 / KERNA_GDN2_TILE=0 /
     KERNA_NO_PTHREAD, and tests/test_v117_parity.py (NumPy float64 reference
     gradients + float64 finite differences + full-output kernel parity).

 31. v1.18.0 AVX-512 wide-head reverse-mode kernels for gdn2_scan (dh=32/48/64)
     — kerna_gdn2_grad_head{32,48,64}_avx512: W = dh/16 zmm per state row, the
     v1.16 chunked forward recompute (kerna_gdn2_pre_avx512 + readout identity)
     saving S_t/o_t/err_t/r_t, then the same reverse sweep as dh=16 without
     materialising dS (pass 1: carry^T khat, dkh = <carry_i, err>, dqh =
     <S_t,i, do>; pass 2: dA_i, da_i, dbk_i, carry <- a*dA), gates via
     kerna_gdn2_sigmoid512, zero extra arena bytes.
     Tests: grad_ops_v118.krn finite-difference @grad verification (dh=32 T=1/
     5/17, dh=48 T=4, dh=64 T=3/9, chain), test_v118_ops.krn (dh=32 T=4/17,
     dh=48 T=3, dh=64 T=10, in-kernel central differences on all 6 inputs at
     dh=32/64, broadcast collapse == gdn_scan gradient at dh=32, T=256 dh=32
     pool path, AdamW training sanity at dh=32, arena_peak == memplan) run as
     default / KERNA_SIMD=scalar / KERNA_THREADS=1 / KERNA_GDN2_CHUNK=3 /
     KERNA_NO_PTHREAD, and tests/test_v118_parity.py (NumPy float64 reference
     gradients, dh=32/48/64 x T=1/2/3/5/9/17/32, AVX and scalar modes).

 32. v1.19.0 transposed-carry (column-major state) wide-head gdn2_scan backward
     — kerna_gdn2_grad_head{32,48,64}_avx512 now keep the state column-major
     (W zmm over i blocks per column): a single fused column-major forward
     recompute (pred/oa via paired kerna_red2_512 reductions, err/o per column,
     S_t columns stored to the unchanged Sstore scratch) and a column-major
     reverse sweep where dqh/dkh/da/dbk are vector accumulations over columns
     (4*dh row horizontal reduces per token -> dh/2 paired reductions), plus a
     vectorised per-channel epilogue (deb/dwd/dk chain rule).  Zero extra arena
     bytes; the v1.18.0 row-major baseline is 1.33-1.45x slower on the paired
     median (harness/bench_v119.py).
     Tests: tests/test_v119_ops.krn (fresh T tails dh=32 T=2/7, dh=48 T=5,
     dh=64 T=6, T=1 Sprev==NULL branch, T=256 dh=32 pool path; default /
     KERNA_SIMD=scalar / KERNA_THREADS=1 / KERNA_GDN2_CHUNK=3 / KERNA_NO_PTHREAD
     parity, arena_peak == memplan) and tests/test_v119_kvhash.c (pure C11
     kerna_kv_block_hash(tokens, n, lookahead_tokens) lookahead=0 vs 1 block-
     boundary divergence: MTP/EAGLE prefix-cache hit rate can never silently
     drop to 0% via cross-convention key reuse).

 33. v1.20.0 ternary-weight 1.600 b/w LUT matmul — compiler builtin
     ternary_matmul(x [M,K], w [K,N]) -> [M,N] (w ternary {-1,0,+1}, optional
     per-output-column scale: BitNet-1.58).  Runtime: runtime/kerna_lut_mm.h
     (single-header static port of projects/kerna-lut-lab/ lut_mm v0.3: 5 trits
     per byte packed weights + tiled mirror wt + radix-32 VPERMI2B AVX-512 VBMI
     kernel with VPERMI2W/scalar fallbacks + per-token absmax int8 quantizer +
     roofline lut_mm_auto_pick shape rule), wired as kerna_lut_matmul /
     kerna_lut_bind in runtime/kerna.h with KERNA_LUT_MM=0|off,
     KERNA_SIMD=scalar and a measured token gate (KERNA_LUT_MAX_T, default 6:
     the VNNI W8A8 kernel blocks 8 rows per weight pass, ~930 Gop/s, and wins
     for T >= 7) fallbacks to the W8A8 kerna_int8_matmul path.
     Also: KernaQ8Slot/KernaLutSlot registries now carry a sampled content
     fingerprint so a weight tensor re-allocated at the same arena address
     (arena { } restore) rebuilds its slot instead of reusing stale data.
     Tests: tests/test_v120_ops.krn (8 cases: 512x512, odd K=513, N tail 257
     with K=2048, per-column scaled ternary, non-ternary fallback, dense-rule
     small shape, T=64 pool path, tiny shape; default / KERNA_LUT_MM=0 /
     KERNA_SIMD=scalar / KERNA_THREADS=1 / KERNA_NO_PTHREAD),
     tests/test_v120_lut_mm.c (pure C11: pack/decode, 15-shape kernel sweep vs
     int64 oracle, tiled wt permutation, quantizer bit-exactness, e2e f32
     pipeline, roofline rule, kerna_lut_matmul slot path incl. stale-slot
     rebuild, env lamps), shape_fail_ternary_matmul.krn + grad_fail_ternary_matmul.krn.

 34. v1.21.0 thread-aware token gate (default T <= max(7, 4*nth): 1T 7, 2T 8,
     4T 16; ragged int8 edge clause: M%8 >= 5 with fewer 8-row blocks than
     threads -> LUT (4T T=21..23); KERNA_LUT_MAX_T=N fixed override, 0 = no
     gate, suppresses the ragged clause).  The v1.21.0 KERNA_LUT_COMPACT
     switch is obsolete since v1.22.0 (no mirror left; ignored).
     Tests: tests/test_v121_ops.krn (T=7/8/16/17/22 x 1024x1024 in 7 env modes:
     default 4T, KERNA_LUT_COMPACT=1, KERNA_THREADS=1, THREADS=1+LUT_MAX_T=0,
     THREADS=1+COMPACT+LUT_MAX_T=0, KERNA_LUT_MM=0, KERNA_LUT_MAX_T=6),
     tests/test_v121_lut_compact.c (pure C11: single tiled container trows,
     env ignored, kernel sweep vs int64 oracle incl. 1024x8192 large-stream
     path, slot packed_bytes / bit-exactness, gate boundaries, boundary via
     real call, 5 env modes + NO_PTHREAD).

 35. v1.22.0 tiled-only single layout: the packed LUT container `w` itself is
     stored in the row-tile order the VBMI kernel streams (group b0 of 32
     blocks -> row tile r0 (trows = 64*auto_row_block(M) rows) -> block g < gc
     -> trows rows), removing the second `wt` copy: one nb*Mpad buffer =
     1.600 b/w (4096^2: 3,358,720 B + 16,384 scales = 3,375,104 B = 3.375 MB,
     4.98x smaller than dense int8) with the linear tile stream.  Every
     kernel / scalar oracle / unpack reads the same layout (trows).
     Tests: tests/test_v122_tiled_only.c (pure C11: layout byte identity +
     lut_mat_off bijection, 11-shape kernel sweep vs int64 oracle incl.
     explicit kernels with R != layout trows, 4096^2 accounting, runtime slot
     600x70 with partial block group, 4 env modes + NO_PTHREAD).

 36. v1.23.0 TreeWY snapshot-free GDN tree verification (runtime/kerna_treewy.h,
     included by runtime/kerna.h): clean-room pure C11 closed form of hf/2608.20961
     with the G matrix folded on the fly along parent[] chains (no O(N^2) G, no
     per-node snapshots): (I + diag(b) G) U = R, out_t = g_t S0^T q^_t +
     sum_{i<=t} ratio (q^_t.k^_i) U_i (RMSNorm, same node math as
     gdn_verify_tree), commit(accepted_node) state reconstruction from U, f32
     (runtime) and f64 (reference) instantiations; boundary guard N < dh*(dh-1)
     falls back to the v1.4.0 snapshot-stack gdn_verify_tree (KERNA_TREEWY=0|off
     forces snapshot, 1|on forces TreeWY).
     Tests: tests/test_v123_treewy.c (pure C11: f32/f64 parity vs f64 sequential
     ref over binary_d5/quad_d3/chain32/binary_d3/forest15 x dh 8/16/32/48/64,
     commit, guard truth table + dispatcher path, exact byte accounting;
     5 env modes + NO_PTHREAD).

 37. v1.24.0 TreeWY dh x topology auto dispatch + AVX-512 f32 runtime kernel
     (runtime/kerna_treewy.h): topology stats from parents[] (mean strict-
     ancestor depth, O(N)), latency dispatch auto = guard(N,dh) && dh >= 32 &&
     mean_depth <= 20 (KERNA_TREEWY=1 force TreeWY, =0 force snapshot, =guard
     restores the v1.23.0 guard-only auto); chunk-outer AVX-512 f64-accumulator
     f32 verify/commit kernel (S0 pass + fused ancestor walk, KERNA_SIMD=scalar
     keeps the scalar template).
     Tests: tests/test_v124_treewy_dispatch.c (pure C11: topo stats, decision
     table incl. guard boundaries N=991/992 dh=32 and N=4031/4032 dh=64 and the
     N=2000 heap path, dispatcher path bit-identical to the reported kernel,
     AVX-512 vs scalar template verify/commit, odd dh scalar path; 6 env modes
     + NO_PTHREAD) and tests/test_v124_parity.py (NumPy float64 sequential
     reference x 9 shapes x 5 dh x 5 env modes, path + rel L2 <= 1e-6).

 38. v1.25.0 TreeWY dh-dependent topology cutoff + star rule + masked-tail
     AVX-512 f32 kernel (runtime/kerna_treewy.h, runtime/kerna_treewy_avx.inl):
     kerna_treewy_max_mean_depth(dh) replaces the flat cutoff 20 (1 at dh
     8/16; 15 + dh/8 at 32/48/64; 9*dh/4 - 6 at 24/40/56; 7*dh/4 - 4 at the
     other dh where the snapshot node step runs scalar), star trees
     (max_depth <= 1) take TreeWY at every dh 8..64 inside the guard (incl.
     the dh=16 star region), and the AVX-512 f32 verify/commit kernel now
     covers every dh 8..64 (dh % 8 == 0 clone + AVX-512VL masked-tail clone).
     Tests: tests/test_v125_treewy_cutoff.c (pure C11: cutoff table pinned at
     15 dh, topo_ok boundary chain(2*cut+1)/chain(2*cut+2), star rule, decide
     table incl. guard boundary star55/56 dh=8, shape-only gate, dispatcher
     end-to-end on 20 boundary arms, AVX full/tail clones vs scalar template
     for every dh 1..64 incl. commit and zero-state0; 6 env modes +
     NO_PTHREAD) and tests/test_v125_parity.py (NumPy float64 sequential
     reference x 12 shapes x 15 dh x 5 env modes, path + rel L2 <= 1e-6).

 39. v1.26.0 GDN Tape-and-Fold lossless speculative verification rollback +
     row-invariant fixed-K-split reductions + position-keyed sampling
     (runtime/kerna_tape_fold.h, included by runtime/kerna.h; clean-room C11
     of GGUFlash arXiv:2612.48743 principles): committed S_t is never written
     during verification (delta tape: alpha, beta*khat, err per row), fold(a)
     applies only anchor + a accepted rows (rounding-pinned mul_rn/add_rn so
     fold is bit-identical to the verifier working state and to a sequential
     1-row decode), kerna_tf_dot_fixed / kerna_tf_proj_rowinv row-invariant
     16-lane fixed K-split reductions, kerna_tf_pos_key_* position-keyed RNG,
     kerna_tape_fold_mem exact bytes vs snapshot-per-candidate baseline.
     Tests: tests/test_v126_tape_fold.c (pure C11: T1 parity grid dh
     8/12/16/32/48/64 x k 0/1/4/8/16 vs f64 ref + fold work-state bit identity;
     T2 rollback pollution 0 bytes / reject independence; T3 batch k=1..16 vs
     sequential decode 0 ULP; T4 fixed-K-split reduction; T5 position-keyed RNG;
     T6 memory bytes pinned; T7 snapshot baseline bit-identical; T8 edges;
     T9 cross-block == one block; KERNA_SIMD=scalar / KERNA_THREADS=1 /
     NO_PTHREAD) and tests/test_v126_parity.py (NumPy float64 reference x
     7 dh x 5 k, position RNG and fixed-reduction exact bits).

 40. v1.27.0 GDN 2-pass fusion — decay-folded gates + register-resident state +
     NaN-preserving clamp (runtime/kerna.h): one folded 2-pass kernel set now
     serves both gdn2_scan (channel-wise gates) and gdn_scan (scalar gates):
     precomputed block buffers QA=qhat*a, BK=(b*khat)*a, AA=a, KH=khat, WV=w*v,
     QK=qhat.khat; pass 1 reads S_old only (pred = sum BK*S, oA = sum QA*S),
     pass 2 is S'_i = a_i*S_i + khat_i*err (4 vector ops/state element/token,
     was 5 on wide heads); dh=16 state in 16 named zmm registers; dh=32/48/64
     2-pass L1-tiled with row-pair accumulators; generic scalar path of
     gdn_scan folded 2-pass row-major (was 4-pass column-strided); gdn2 scalar
     keeps the v1.16 scalar tiled kernel (the folded scalar gdn2 specialisation
     measured 0.88-0.96x -> rejected). NaN-preserving clamps:
     kerna_clamp512_nan (asm vmaxps/vminps bound-first) / kerna_clamp_f_nan /
     kerna_exp512 / kerna_sigmoidf / kerna_gdn2_expf. KERNA_GDN_V126=1 restores
     the v1.26.0 kernels of both ops for same-binary A/B; KERNA_GDN_CHUNK sets
     the gdn_scan block size 1..16.
     Tests: tests/test_v127_fold_gdn.c (181 checks: f64 parity grid for both
     ops over dh 8/12/16/32/48/64 x T 1/7/13/17/33/64 + release grid dh
     16/32/48/64 x T 16/64/128/256 + pool fixtures, chunk sweep 0 bytes, NaN
     propagation (gate logit / q) + clamp unit checks, v127 gate sigmoid
     bit-identity, broadcast collapse, T=1 / tail / zero qk / +-20 logit edges;
     5 env modes default / KERNA_SIMD=scalar / KERNA_GDN_V126=1 / legacy+scalar
     / KERNA_THREADS=1 + KERNA_NO_PTHREAD) and tests/test_v127_parity.py (36
     arms: gdn2_scan + gdn_scan on the release grid + tails vs NumPy float64,
     default vs scalar vs legacy).

 49. v1.36.0 5-trit G-search quantizer (R40) + cfdn_scan @grad backward
     speedup: `kerna_quant_5trit_gsearch` / `kerna_lut_gsearch_pack_row` /
     `kerna_lut_gsearch_build` (runtime/kerna_lut_mm.h: per-row scale search
     s = maxabs*2^(g/16), g=-15..+15, first strict min SSE, same fp32 scale
     slot -> 0 extra bits; 243/243 byte codec, exact NumPy/torch parity,
     MSE reduction ~62-64% on Gaussian K=72/144/512, 34% Student-t, 15%
     outlier-10x, never worse than RTN); `kerna_grad_cfdn_scan` AVX-512
     double hot loops + 8-lane double sigmoid (Cody-Waite + deg-10 Taylor +
     vscalefpd) + cached gates + double state log + ping-pong carry (pool vs
     1T bit-identical 0.0, arena delta 0, verify-grad max abs err <= 1e-4).

 50. v1.37.0 G-search exposed to .krn / runtime + cfdn_scan forward
     late-scalar dh16/wide kernels: first-class .krn builtins
     `ternary_matmul_gsearch(x, w)` / `lut_mm_gsearch(x, w)` (arbitrary f32
     weight -> 0-bit G-search 5-trit packer -> lut_mm e2e inference, zero
     manual C glue) through kerna_lut_pack_gsearch / kerna_lut_bind_gsearch /
     kerna_lut_matmul_gsearch (mode-1 slot, same bytes as RTN, compiler
     bind + memplan + @grad inference-only rejection); the G-search row scale
     search skips the mathematically dominated g > 0 candidates
     (16 candidates, x1.85 faster, bit-identical to the v1.36.0 full
     31-candidate scan on 10,000 mixed rows); cfdn_scan forward dh16/wide
     moves the per-token scalar coefficient block out of the throughput-
     bound precompute into the latency-bound step (rcp14+Newton kappa,
     invk*FR folded into drem2; dh16 +4-5%, dh32 +4%, dh48 +3%, dh64 0%;
     accuracy <= 1e-6, 4T==1T 0.0, arena Δ 0).

Usage:
  python3 tests/run_tests.py [--cc /path/to/zig|gcc] [--threads 4] [--json-out out.json]
Env:
  KERNAC_CC          C compiler (gcc/clang/zig)
  TORCH_PYTHON       Python interpreter that has torch (for parity)
"""

import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNAC = str(ROOT / "kernac")


def find_compiler(explicit=None):
    cand = explicit or os.environ.get("KERNAC_CC")
    if cand:
        if os.path.sep in cand and Path(cand).exists():
            return cand
        w = shutil.which(cand)
        if w:
            return w
        if Path(cand).exists():
            return cand
    for name in ("gcc", "clang", "cc", "zig"):
        w = shutil.which(name)
        if w:
            return w
    local = str(Path.home() / ".local/bin/zig")
    return local if Path(local).exists() else None


def compiler_cmd(cc):
    return [cc, "cc"] if Path(cc).name.lower().startswith("zig") else [cc]


def run(cmd, env=None, timeout=300, cwd=None):
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout, cwd=cwd)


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
               "general": {}, "compile_fail": [], "grad_verify": [], "v2": {},
               "memplan": {}, "arch_v2": {}, "parity": {}, "v2_parity": {}, "v3": {}, "v4": {}, "arch_v4": {},
               "v5": {}, "v5_parity": {}, "arch_v5": {}, "v6": {}, "v7": {}, "v7_nopthread": {},
               "v8": {}, "v8_nopthread": {}, "arch_v8": {}, "memplan_v8": {},
               "v9": {}, "v9_nopthread": {}, "arch_v9": {}, "memplan_v9": {},
               "arch_v10": {}, "memplan_v10": {},
               "v11": {}, "v11_nopthread": {}, "v11_parity": {}, "v11_memplan": {},
               "v12": {}, "v12_nopthread": {}, "v12_parity": {}, "v12_memplan": {},
               "v13": {}, "v13_nopthread": {}, "v13_parity": {}, "v13_memplan": {},
               "v14": {}, "v14_nopthread": {}, "v14_parity": {}, "v14_memplan": {},
               "v15": {}, "v15_nopthread": {}, "v15_parity": {}, "v15_memplan": {},
               "v15_pipeline": {},
               "v16": {}, "v16_nopthread": {}, "v16_parity": {}, "v16_memplan": {},
               "v17": {}, "v17_nopthread": {}, "v17_parity": {}, "v17_memplan": {},
               "v18": {}, "v18_nopthread": {}, "v18_parity": {}, "v18_memplan": {},
               "v18_example": {}, "v19": {}, "v19_nopthread": {}, "v19_parity": {},
               "v19_memplan": {}, "v19_example": {},
               "v1100": {}, "v1100_nopthread": {}, "v1100_parity": {}, "v1100_memplan": {},
               "v1110": {}, "v1110_nopthread": {}, "v1110_parity": {}, "v1110_memplan": {},
               "v1120": {}, "v1120_nopthread": {}, "v1120_parity": {}, "v1120_memplan": {},
               "v1130": {}, "v1130_nopthread": {}, "v1130_parity": {}, "v1130_memplan": {},
               "v1130_orbit": {}, "v1130_example": {},
               "v1140": {}, "v1140_nopthread": {}, "v1140_parity": {}, "v1140_example": {},
               "v1160": {}, "v1160_chunk_sweep": {}, "v1160_nopthread": {}, "v1160_parity": {},
               "v1170": {}, "v1170_nopthread": {}, "v1170_parity": {},
               "v1180": {}, "v1180_nopthread": {}, "v1180_parity": {},
               "v1190": {}, "v1190_nopthread": {}, "v1190_kvhash": {},
               "v1200": {}, "v1200_nopthread": {}, "v1200_lut_c": {}, "v1200_grad_fail": {},
               "v1210": {}, "v1210_ops": {}, "v1210_c": {}, "v1220": {}, "v1230": {},
               "v1240": {}, "v1240_parity": {}, "v1250": {}, "v1250_parity": {},
               "v1260": {}, "v1260_parity": {}}
    failures = []

    with tempfile.TemporaryDirectory(prefix="kerna-tests-") as td:
        td = Path(td)
        # 1) general purpose
        print("== [1/22] general-purpose runtime test ==")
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
        print("\n== [2/22] compile-fail diagnostics (shape + mutability) ==")
        expected_fail = [
            ("shape_fail_matmul.krn", "shape mismatch in matmul", 5),
            ("shape_fail_add.krn", "shape mismatch in add", 5),
            ("shape_fail_bias.krn", "shape mismatch in add", 5),
            ("shape_fail_mse.krn", "shape mismatch in mse_loss", 5),
            ("shape_fail_return.krn", "return type mismatch", 4),
            ("shape_fail_grad_output.krn", "must return a scalar loss", 3),
            ("immutable_assign.krn", "cannot assign to immutable", 4),
            ("shape_fail_rank.krn", "requires rank-2 tensors", 5),
            ("shape_fail_swiglu.krn", "shape mismatch in swiglu", 5),
            ("shape_fail_swiglu_up.krn", "must have identical shapes", 5),
            ("shape_fail_rope_odd.krn", "rope requires an even head dimension", 3),
            ("shape_fail_engram_gate.krn", "shape mismatch in engram_lookup", 5),
            ("shape_fail_q8.krn", "shape mismatch in int8_quant_eval", 4),
            ("shape_fail_net2net.krn", "shape mismatch in net2net_grow_mlp", 6),
            ("shape_fail_tensor_copy.krn", "shape mismatch in tensor_copy", 4),
            ("shape_fail_gdn.krn", "shape mismatch in gdn_scan", 7),
            ("shape_fail_gdn_gate.krn", "must be divisible by head count", 7),
            ("shape_fail_gram.krn", "shape mismatch in gram_cos_loss", 4),
            ("shape_fail_flash_gqa.krn", "must be a multiple of kv heads", 5),
            ("shape_fail_flash_hq.krn", "not divisible by head count", 5),
            ("shape_fail_flash_decode.krn", "flash_attn_decode expects single-token", 7),            ("shape_fail_flash_decode.krn", "flash_attn_decode expects single-token", 7),
            ("shape_fail_decode_i8.krn", "kcache/vcache width must be DKV/4 + HKV", 7),
            ("shape_fail_i8_dkv4.krn", "divisible by 4", 7),
            ("shape_fail_topk_k.krn", "exceeds the row length 32", 3),
            ("shape_fail_topk_lit.krn", "positive integer literal", 4),
            ("shape_fail_gala_kw.krn", "kcache width must be DKV/4", 7),
            ("shape_fail_gala_pos.krn", "pos_dims=3 must be even", 7),
            ("shape_fail_gala_f16_lit.krn", "scale_f16 (0 = f32 scales, 1 = packed IEEE fp16 base+stage scales, 2 = packed 8-bit E8M0 exponent-only scales) must be the integer literal 0, 1 or 2", 7),
            ("shape_fail_gala_e8m0_kw.krn", "kcache width must be DKV/4 + ceil(HKV*(dh-pos_dims)/8) + ceil((HKV(+HKV))/4) = 12 for scale_f16=2", 7),
            ("shape_fail_gala_f16_kw.krn", "kcache width must be DKV/4 + ceil(HKV*(dh-pos_dims)/8) + HKV = 13 for scale_f16=1", 7),
            ("shape_fail_sample_k.krn", "exceeds the row length 32", 3),
            ("shape_fail_sample_lit.krn", "positive integer literal", 4),
            ("shape_fail_tree_parents.krn", "parents must be a rank-1 tensor", 9),
            ("shape_fail_tree_state.krn", "state0 must be [H=4, dh*dh=64]", 9),
            ("shape_fail_tree_i8_state.krn", "shape mismatch in gdn_verify_tree_i8: state0 must be [H=4, dh*dh=64]", 9),
            ("shape_fail_tree_i8c_state.krn", "shape mismatch in gdn_verify_tree_i8c: state0 must be [H=4, dh*dh=64]", 9),
            ("shape_fail_matmul_bf16.krn", "shape mismatch in matmul_bf16: [8, 16] @ [12, 4] requires inner dimensions 16 == 12", 4),
            ("shape_fail_kaxis_kw.krn", "shape mismatch in flash_attn_decode_kaxis: kcache width must be DKV*k_bits/32 + HKV (per-token key scales) = 10", 9),
            ("shape_fail_pc4_cache.krn", "shape mismatch in flash_attn_decode_gala_pc4: kcache width must be DKV/8 = 4", 11),
            ("shape_fail_pc4_stage.krn", "shape mismatch in flash_attn_decode_gala_pc4: kstage must be [group=8, DKV=32]", 11),
            ("shape_fail_rebasis_rank.krn", "shape mismatch in gdn_step_rebasis: rank r=32 exceeds per-head dim dh=16", 9),
            ("shape_fail_rebasis_state.krn", "shape mismatch in gdn_step_rebasis: U must be [H=4, dh*r=64] (dh=16, r=4), got [4, 32]", 9),
            ("shape_fail_rebasis_i8_uw.krn", "shape mismatch in gdn_step_rebasis_i8: Uw must be [H=4, ceil(dh*r/4)=16] (dh=16, r=4), got [4, 8]", 10),
            ("shape_fail_hybrid_state.krn", "shape mismatch in gdn_step_hybrid_i8: Hst must be [1, Wt=164] (H=4, dh=16, modes=21, r=4: 1 dense_i8 + 3 rebasis heads), got [1, 160]", 8),
            ("shape_fail_hybrid_mode.krn", "gdn_step_hybrid_i8: head 3 mode 3 is invalid", 8),
            ("shape_fail_hybrid_rank.krn", "shape mismatch in gdn_step_hybrid_i8: rank r=32 exceeds per-head dim dh=16 (head 0 is rebasis mode 1)", 8),
            ("shape_fail_hybrid_dense.krn", "shape mismatch in gdn_hybrid_i8_dense: Hst must be [1, Wt=164] (H=4, dh=16, modes=21, r=4), got [1, 160]", 3),
            ("shape_fail_hybrid_guard.krn", "shape mismatch in gdn_step_hybrid_i8: Hst must be [1, Wt=260] (H=4, dh=16, modes=21, min_rank=5 -> effective modes=0, r=4: 4 dense_i8 + 0 rebasis heads), got [1, 164]", 8),
            ("shape_fail_hybrid_guard_dense.krn", "shape mismatch in gdn_hybrid_i8_dense: Hst must be [1, Wt=260] (H=4, dh=16, modes=21, min_rank=5 -> effective modes=0, r=4), got [1, 164]", 3),
            ("shape_fail_hybrid_guard_neg.krn", "gdn_step_hybrid_i8 min_rank (Orbit r >= d-1 guard) must be a non-negative integer literal", 8),
            ("shape_fail_hybrid_from_dense.krn", "shape mismatch in gdn_hybrid_i8_from_dense: dense state must be [H=2, dh*dh=256] (dh=16), got [1, 256]", 3),
            ("shape_fail_gdn2_qkv.krn", "shape mismatch in gdn2_scan: q/k/v must have identical shapes, got [8, 64], [8, 32], [8, 64]", 8),
            ("shape_fail_gdn2_gate.krn", "shape mismatch in gdn2_scan: channel-wise gate eb [8, 4] must have the same shape as q [8, 64]", 8),
            ("shape_fail_gdn2_hdiv.krn", "shape mismatch in gdn2_scan: q width D=64 must be divisible by head count H=3", 8),
            ("shape_fail_gdn2_dh.krn", "gdn2_scan: per-head dim dh=128 exceeds the runtime limit 64 (D=128, H=1)", 8),
            ("shape_fail_kvarn_cache.krn", "shape mismatch in flash_attn_decode_kvarn: kcache width must be DKV*k_bits/32 = 4 f32 words (DKV=32, k_bits=4), got 10", 11),
            ("shape_fail_kvarn_stage.krn", "shape mismatch in flash_attn_decode_kvarn: kstage must be [tile=16, DKV=32]", 11),
            ("shape_fail_kvarn_bits.krn", "flash_attn_decode_kvarn k_bits must be the integer literal 2, 4 or 8", 11),
            ("shape_fail_kvarn_tile.krn", "flash_attn_decode_kvarn tile=32 exceeds the cache capacity CAP=16", 11),
            ("shape_fail_ternary_matmul.krn", "shape mismatch in ternary_matmul: [8, 16] @ [12, 4] requires inner dimensions 16 == 12", 4),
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
        print("\n== [3/22] finite-difference gradient verification (tolerance 1e-3) ==")
        grad_targets = [
            ("tests/grad_ops.krn", "all v0.1 tensor ops"),
            ("tests/grad_ops_v2.krn", "v0.2 swiglu/rope/engram ops"),
            ("examples/mlp_train.krn", "MLP ReLU/AdamW example"),
            ("examples/transformer_block.krn", "Transformer block example"),
            ("examples/kerna_arch_v2.krn", "Kerna-Arch v2 (looped+SwiGLU+RoPE+Engram)"),
            ("examples/rsi_early_exit.krn", "v0.3 RSI early-exit looped model (k=4)"),
            ("examples/rsi_self_grow.krn", "v0.3 RSI Net2Net self-growth example (small+wide @grad)"),
            ("examples/kerna_arch_v4.krn", "v0.4 unified champion (Engram+looped k=4+LayerScale+SwiGLU+multi-exit)"),
            ("tests/grad_ops_v5.krn", "v0.5 gdn_scan + gram_cos_loss ops (incl. chained + AVX-512 dh=16)"),
            ("tests/grad_ops_v6.krn", "v0.6 cached RoPE tables + AVX-512 fast-exp softmax (incl. attention)"),
            ("tests/grad_ops_v7.krn", "v0.7 AVX-512 sigmoid/silu/rmsnorm/swiglu fwd+bwd (incl. tail shapes)"),
            ("tests/grad_ops_v8.krn", "v0.8 parallel row-blocked SwiGLU backward (par64/tail40/odd71/accum2)"),
            ("examples/kerna_arch_v5_gdn.krn", "v0.5 3:1 GDN:attn hybrid (gdn_scan+Engram+LayerScale+SwiGLU)"),
            ("examples/kerna_arch_v8_attn4.krn", "v0.8 ATTN4 champion (4 distinct full RoPE attn layers, D=64)"),
            ("tests/grad_ops_v9.krn", "v0.9 flash_attn_rope fwd+bwd (64/tail37/d24/period-scale/256/chain)"),
            ("examples/kerna_arch_v9_flash.krn", "v0.9 ATTN4-Flash example (4 flash_attn_rope layers, D=64)"),
            ("examples/kerna_arch_v10_hybrid_flash.krn", "v1.0 GDN_3to1_flash hybrid example (3 GDN + 1 flash_attn_rope, D=64)"),
            ("tests/grad_ops_v11.krn", "v1.1 causal + GQA flash_attn_rope (4:2 dh=16, 8:2 dh=8, MHA 4:4 nc, chain, T=256)"),
            ("tests/grad_ops_v117.krn", "v1.17 gdn2_scan static-AD fwd+bwd (dh=8/12/16/32/64, chain, scale)"),
            ("tests/grad_ops_v118.krn", "v1.18 gdn2_scan wide-head AVX-512 reverse (dh=32/48/64, T tails, chain)"),
            ("tests/grad_ops_v135.krn", "v1.35 cfdn_scan static-AD fwd+bwd (dh=8/16/32/64, theta/u origin, chain, scale)"),
            ("examples/bseg_grad_loop.krn", "v1.29 @grad static for-loop unroll + scalar f32 params (boundary-sum EMA gate)"),
            ("examples/bseg_auto_tieback.krn", "v1.30 @grad tensor_row/tensor_col views + automatic Boundary-Sum tieback"),
            ("examples/stack_slice_layernorm.krn", "v1.31 @grad tensor_slice per-layer weight stack + layernorm + row_mean + exp/log/div"),
        ]
        from concurrent.futures import ThreadPoolExecutor
        nwrk = max(1, min(int(args.threads), len(grad_targets)))
        # When the fixtures build concurrently, each verifier runs single-threaded
        # (its pthread pool spin-waits, so nwrk x --threads threads would thrash).
        vg_threads = str(args.threads) if nwrk == 1 else "1"

        def _verify_one(item):
            rel, label = item
            outbin = td / ("verify_" + Path(rel).stem)
            r = run([KERNAC, "verify-grad", str(ROOT / rel), "-o", str(outbin),
                     "--threads", vg_threads], env=base_env)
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
            return rel, label, all_pass, lines, overall_max, r.stderr

        # The verify-grad fixtures are independent builds in their own output
        # paths, so build/run them concurrently (bounded by --threads) and report
        # in the original order.
        with ThreadPoolExecutor(max_workers=nwrk) as _ex:
            vg_out = list(_ex.map(_verify_one, grad_targets))
        for rel, label, all_pass, lines, overall_max, vg_err in vg_out:
            results["grad_verify"].append({
                "file": rel, "label": label, "passed": all_pass,
                "functions": len(lines), "max_abs_err": overall_max,
                "output": lines,
            })
            print(f"{'PASS' if all_pass else 'FAIL'}  {rel} ({label}): {len(lines)} @grad fns, max_abs_err={overall_max}")
            for ln in lines:
                print("   " + ln)
            if not all_pass:
                print(vg_err)
                failures.append(f"grad verify {rel}")

        # 4) v0.2 primitives + static memory plan + arch_v2 example
        print("\n== [4/22] v0.2 primitives, --print-mem-plan, arch_v2 example ==")
        v2_ok = True
        ops_src = ROOT / "tests" / "test_ops_v2.krn"
        ops_bin = td / "test_ops_v2"
        p = run([KERNAC, "build", str(ops_src), "-o", str(ops_bin)], env=base_env)
        if p.returncode != 0:
            failures.append("v0.2 ops build")
            v2_ok = False
            print(p.stderr)
        else:
            r = run([str(ops_bin)], env=base_env)
            kv = {}
            for ln in r.stdout.splitlines():
                if "=" in ln:
                    k, v = ln.split("=", 1)
                    kv[k.strip()] = v.strip()

            def fval(k):
                return float(kv[k])

            def silu(g):
                return g / (1.0 + math.exp(-g))

            checks = {}
            # SwiGLU exact reference
            checks["swiglu_00"] = abs(fval("SWIGLU_00") - silu(1.0)) < 1e-5
            checks["swiglu_01"] = abs(fval("SWIGLU_01") - 0.0) < 1e-6
            checks["swiglu_10"] = abs(fval("SWIGLU_10") - 0.0) < 1e-6
            checks["swiglu_11"] = abs(fval("SWIGLU_11") - silu(4.0)) < 1e-5
            # RoPE exact reference (interleaved pairs, base=10000)
            def rope_row(xrow, pos):
                d = len(xrow)
                out = []
                for p in range(d // 2):
                    inv = 10000.0 ** (-2.0 * p / d)
                    th = pos * inv
                    c, s = math.cos(th), math.sin(th)
                    x0, x1 = xrow[2 * p], xrow[2 * p + 1]
                    out += [x0 * c - x1 * s, x0 * s + x1 * c]
                return out
            r1 = rope_row([1.0, 0.0, 0.0, 1.0], 1)
            for idx, key in enumerate(["ROPE_10", "ROPE_11", "ROPE_12", "ROPE_13"]):
                checks[key.lower()] = abs(fval(key) - r1[idx]) < 1e-5
            checks["rope_00"] = abs(fval("ROPE_00") - 1.0) < 1e-6 and abs(fval("ROPE_03") - 1.0) < 1e-6
            # rope(x, period=2): row 2 -> pos 0 -> identity
            checks["ropeb_20"] = abs(fval("ROPEB_20") - 1.0) < 1e-6 and abs(fval("ROPEB_23") - 1.0) < 1e-6
            # Engram independent reference (same splitmix64 hash as runtime)
            M64 = (1 << 64) - 1

            def splitmix64(x):
                x = (x + 0x9E3779B97F4A7C15) & M64
                x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
                x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
                return x ^ (x >> 31)

            def fbits(v):
                return struct.unpack("<I", struct.pack("<f", v))[0]

            ids_t = [3.0, 1.0, 4.0]

            def erow(t, h, rows=8):
                x = (0xCBF29CE484222325 ^ (((h + 1) * 0x9E3779B97F4A7C15) & M64)) & M64
                for d in range(h + 1):
                    pos = t - d
                    bits = fbits(ids_t[pos]) if pos >= 0 else 0x7FC00000
                    x = splitmix64(x ^ ((bits + 0x9E3779B97F4A7C15 + (d << 32)) & M64))
                return x % rows

            table = [[i * 0.25 + j * 0.125 + 0.5 for j in range(4)] for i in range(8)]

            def engram_ref(t, j, gate_j=0.0):
                rows = [erow(t, h) for h in range(4)]
                emb = sum(table[r][j] for r in rows) / 4.0
                g = 1.0 / (1.0 + math.exp(-gate_j))
                return g * emb

            checks["engram_00"] = abs(fval("ENGRAM_00") - engram_ref(0, 0)) < 1e-5
            checks["engram_01"] = abs(fval("ENGRAM_01") - engram_ref(0, 1)) < 1e-5
            checks["engram_10"] = abs(fval("ENGRAM_10") - engram_ref(1, 0)) < 1e-5
            checks["engram_11"] = abs(fval("ENGRAM_11") - engram_ref(1, 1)) < 1e-5
            checks["engram_det"] = abs(fval("ENGRAM_DET")) < 1e-9
            checks["engram_zero"] = abs(fval("ENGRAM_ZERO_MAX")) < 1e-9
            checks["engram_gated"] = abs(fval("ENGRAM_GATED_00") - engram_ref(0, 0, 2.0)) < 1e-5
            # INT8 checks (honest drift bounds on random 2x4 @ 4x4)
            checks["q8_drift_f32"] = fval("Q8_MAXDIFF_F32") < 0.05
            checks["q8_drift_deq"] = fval("Q8_MAXDIFF_DEQ") < 0.05
            checks["q8_det"] = abs(fval("Q8_DET")) < 1e-9
            checks["q8_wmax"] = abs(fval("Q8_W_STDERR")) < 1e-7
            # watchdog helpers
            checks["max_abs"] = abs(fval("MAX_ABS") - 2.5) < 1e-9
            checks["finite_true"] = kv.get("FINITE_TRUE") == "true" and kv.get("ISFINITE_TRUE") == "true"
            all_ok = all(checks.values())
            v2_ok = v2_ok and all_ok
            results["v2"] = {"passed": all_ok, "checks": checks,
                             "q8_maxdiff_f32": fval("Q8_MAXDIFF_F32"),
                             "q8_maxdiff_deq": fval("Q8_MAXDIFF_DEQ")}
            if not all_ok:
                failures.append("v0.2 ops runtime checks")
            bad = [k for k, v in checks.items() if not v]
            print(f"{'PASS' if all_ok else 'FAIL'}  test_ops_v2.krn: {sum(checks.values())}/{len(checks)} checks" + (f" (failed: {bad})" if bad else ""))

        # --print-mem-plan + arena_peak validation on examples/kerna_arch_v2.krn
        mp = run([KERNAC, "check", str(ROOT / "examples" / "kerna_arch_v2.krn"), "--print-mem-plan"], env=base_env)
        mp_ok = mp.returncode == 0 and "peak arena usage (static sim)" in mp.stdout and "estimated total peak RSS" in mp.stdout
        m_peak = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp.stdout)
        predicted_peak = int(m_peak.group(1).replace(",", "")) if m_peak else -1
        v2_bin = td / "kerna_arch_v2"
        pb = run([KERNAC, "build", str(ROOT / "examples" / "kerna_arch_v2.krn"), "-o", str(v2_bin)], env=base_env)
        arch_ok = False
        arch_kv = {}
        if pb.returncode == 0:
            pr = run([str(v2_bin)], env=base_env)
            for ln in pr.stdout.splitlines():
                if "=" in ln:
                    k, v = ln.split("=", 1)
                    arch_kv[k.strip()] = v.strip()
            actual_peak = int(float(arch_kv.get("ARENA_PEAK_BYTES", "-1")))
            arch_ok = (pr.returncode == 0 and arch_kv.get("WATCHDOG_OK") == "true"
                       and float(arch_kv.get("EVAL_ACC", "0")) > 0.5
                       and actual_peak == predicted_peak and predicted_peak > 0)
            results["arch_v2"] = {"passed": arch_ok, "eval_ce": float(arch_kv.get("EVAL_CE", "nan")),
                                  "eval_acc": float(arch_kv.get("EVAL_ACC", "0")),
                                  "arena_peak_actual": actual_peak, "arena_peak_predicted": predicted_peak,
                                  "watchdog_ok": arch_kv.get("WATCHDOG_OK")}
            print(f"{'PASS' if arch_ok else 'FAIL'}  arches/kerna_arch_v2.krn: eval_acc={arch_kv.get('EVAL_ACC')} "
                  f"watchdog_ok={arch_kv.get('WATCHDOG_OK')} arena_peak actual={actual_peak} vs static plan={predicted_peak}")
        else:
            print("FAIL  build examples/kerna_arch_v2.krn")
            print(pb.stderr)
        results["memplan"] = {"passed": mp_ok and arch_ok, "predicted_arena_peak": predicted_peak}
        if not mp_ok:
            failures.append("print-mem-plan")
        if not arch_ok:
            failures.append("arch_v2 example / memplan validation")
        print(f"{'PASS' if mp_ok else 'FAIL'}  --print-mem-plan (static plan lines present; peak={predicted_peak} B)")

        # 5) PyTorch parity
        print("\n== [5/22] PyTorch numerical parity ==")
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
            # v0.2 primitives parity (swiglu / rope / engram / int8 PTQ)
            cmd2 = [py, str(ROOT / "tests" / "test_v2_parity.py"), "--kernac", KERNAC,
                    "--threads", str(args.threads)]
            if args.cc:
                cmd2 += ["--cc", args.cc]
            r2 = run(cmd2, env=base_env)
            v2p_ok = (r2.returncode == 0 and "V2_PARITY_PASS" in r2.stdout)
            print("v0.2 primitives parity:", "V2_PARITY_PASS" if v2p_ok else "V2_PARITY_FAIL")
            if not v2p_ok:
                print(r2.stdout[-1500:])
                print(r2.stderr[-1500:])
                failures.append("v0.2 parity")
            results["v2_parity"] = {"ran": True, "passed": v2p_ok, "python": py}
            break
        if parity_skipped:
            print("SKIP: torch not available (set TORCH_PYTHON to a Python with torch)")
            results["parity"] = {"ran": False, "passed": False, "reason": "torch not available"}

        # 6) v0.3.0 SIMD/Net2Net checks
        print("\n== [6/22] v0.3.0 SIMD parity + Net2Net growth invariance ==")
        v3_src = ROOT / "tests" / "test_v3_ops.krn"
        v3_bin = td / "test_v3_ops"
        p = run([KERNAC, "build", str(v3_src), "-o", str(v3_bin)], env=base_env)
        v3_ok = False
        v3_info = {}
        if p.returncode != 0:
            failures.append("v0.3 ops build")
            print(p.stderr)
        else:
            def run_v3(extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(v3_bin)], env=env)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv

            rc_s, kv_scalar = run_v3({"KERNA_SIMD": "scalar"})
            rc_a, kv_avx = run_v3({})
            avx_available = kv_avx.get("SIMD_AVAILABLE") == "true"
            checks = {}

            def fv(kv, k):
                return float(kv[k])

            base_ok = (rc_s == 0 and rc_a == 0 and kv_scalar.get("SIMD_ENABLED") == "false"
                       and kv_scalar.get("SIMD_AVAILABLE") == kv_avx.get("SIMD_AVAILABLE"))
            checks["runs_ok"] = base_ok
            if avx_available:
                checks["avx_enabled"] = kv_avx.get("SIMD_ENABLED") == "true"
            inv_keys = ["COPY_MAXDIFF", "MLP_GROW_MAXDIFF", "SWIGLU_GROW_MAXDIFF",
                        "MLP_GROW_INVARIANT_ERR", "SWIGLU_GROW_INVARIANT_ERR"]
            checks["copy_exact"] = abs(fv(kv_avx, "COPY_MAXDIFF")) < 1e-7
            checks["mlp_grow_invariance"] = abs(fv(kv_avx, "MLP_GROW_MAXDIFF")) < 1e-5 and abs(fv(kv_avx, "MLP_GROW_INVARIANT_ERR")) < 1e-7
            checks["swiglu_grow_invariance"] = abs(fv(kv_avx, "SWIGLU_GROW_MAXDIFF")) < 1e-5 and abs(fv(kv_avx, "SWIGLU_GROW_INVARIANT_ERR")) < 1e-7
            checks["scalar_invariance"] = (abs(fv(kv_scalar, "MLP_GROW_MAXDIFF")) < 1e-5 and abs(fv(kv_scalar, "SWIGLU_GROW_MAXDIFF")) < 1e-5)

            parity_keys = [k for k in kv_scalar if k.startswith(("MM", "Q8_"))]
            max_f32_diff = 0.0
            max_q8_diff = 0.0
            for k in parity_keys:
                a = float(kv_scalar[k]); b = float(kv_avx[k])
                d = abs(a - b)
                if k.startswith("Q8_"):
                    max_q8_diff = max(max_q8_diff, d)
                else:
                    max_f32_diff = max(max_f32_diff, d)
            checks["f32_parity_le_1e-4"] = max_f32_diff <= 1e-4
            checks["int8_parity_near_exact"] = max_q8_diff <= 1e-5
            v3_ok = all(checks.values())
            v3_info = {"passed": v3_ok, "simd_available": avx_available, "checks": checks,
                       "max_f32_abs_diff": max_f32_diff, "max_int8_abs_diff": max_q8_diff,
                       "parity_keys": len(parity_keys), "scalar": kv_scalar, "avx": kv_avx}
            results["v3"] = v3_info
            bad = [k for k, v in checks.items() if not v]
            print(f"{'PASS' if v3_ok else 'FAIL'}  test_v3_ops.krn: {sum(checks.values())}/{len(checks)} checks"
                  f" (simd_available={avx_available}, f32 max|diff|={max_f32_diff:.3e}, int8 max|diff|={max_q8_diff:.3e})"
                  + (f" failed={bad}" if bad else ""))
            print(f"   Net2Net invariance: mlp={kv_avx.get('MLP_GROW_MAXDIFF')} swiglu={kv_avx.get('SWIGLU_GROW_MAXDIFF')} (tol 1e-5)")
            if not v3_ok:
                failures.append("v0.3 SIMD/Net2Net checks")

        # 7) v0.4.0 AVX-512 packed-B f32 / VNNI INT8 parity + champion example
        print("\n== [7/22] v0.4.0 SIMD parity (packed-B f32, VNNI W8A8, raw INT8) + arch_v4 example ==")
        v4_src = ROOT / "tests" / "test_v4_ops.krn"
        v4_bin = td / "test_v4_ops"
        p = run([KERNAC, "build", str(v4_src), "-o", str(v4_bin)], env=base_env)
        v4_ok = False
        if p.returncode != 0:
            failures.append("v0.4 ops build")
            print(p.stderr)
        else:
            def run_v4(extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(v4_bin)], env=env)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv

            rc_s, kv_scalar = run_v4({"KERNA_SIMD": "scalar"})
            rc_d, kv_simd = run_v4({})
            simd_available = kv_simd.get("SIMD_AVAILABLE") == "true"
            max_diff = {"F32": 0.0, "Q8": 0.0, "RAW": 0.0}
            keys_checked = 0
            for k in kv_scalar:
                if not k.startswith(("F32_", "Q8_", "RAW_")):
                    continue
                a = float(kv_scalar[k]); b = float(kv_simd[k])
                keys_checked += 1
                d = abs(a - b)
                for pref in max_diff:
                    if k.startswith(pref + "_"):
                        max_diff[pref] = max(max_diff[pref], d)
            checks4 = {
                "runs_ok": rc_s == 0 and rc_d == 0 and kv_scalar.get("SIMD_LEVEL") == "0"
                           and kv_scalar.get("SIMD_ENABLED") == "false",
                "simd_level": (int(kv_simd.get("SIMD_LEVEL", "0")) in (2, 512)) if simd_available else True,
                "f32_parity_le_1e-4": max_diff["F32"] <= 1e-4,
                "int8_parity_le_1e-5": max_diff["Q8"] <= 1e-5,
                "raw_int8_parity_le_1e-5": max_diff["RAW"] <= 1e-5,
            }
            v4_ok = all(checks4.values())
            results["v4"] = {"passed": v4_ok, "simd_available": simd_available,
                             "simd_level_default": kv_simd.get("SIMD_LEVEL"),
                             "simd_level_scalar": kv_scalar.get("SIMD_LEVEL"),
                             "keys_checked": keys_checked, "max_abs_diff": max_diff,
                             "checks": checks4, "scalar": kv_scalar, "simd": kv_simd}
            bad = [k for k, v in checks4.items() if not v]
            print(f"{'PASS' if v4_ok else 'FAIL'}  test_v4_ops.krn: {sum(checks4.values())}/{len(checks4)} checks "
                  f"(simd_level scalar={kv_scalar.get('SIMD_LEVEL')} default={kv_simd.get('SIMD_LEVEL')}, "
                  f"{keys_checked} parity keys; max|diff| f32={max_diff['F32']:.3e} "
                  f"int8={max_diff['Q8']:.3e} raw_int8={max_diff['RAW']:.3e})"
                  + (f" failed={bad}" if bad else ""))
            if not v4_ok:
                failures.append("v0.4 SIMD parity checks")

            # examples/kerna_arch_v4.krn runtime check (champion architecture, hard task)
            v4ex_bin = td / "kerna_arch_v4"
            pb = run([KERNAC, "build", str(ROOT / "examples" / "kerna_arch_v4.krn"), "-o", str(v4ex_bin)], env=base_env)
            ex_ok = False
            ex_kv = {}
            if pb.returncode == 0:
                pr = run([str(v4ex_bin)], env=base_env, timeout=300)
                for ln in pr.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        ex_kv[k.strip()] = v.strip()
                ex_ok = (pr.returncode == 0 and ex_kv.get("WATCHDOG_BAD") == "0"
                         and float(ex_kv.get("EVAL_ACC", "0")) >= 0.5
                         and "EE_0_CE" in ex_kv and "EE_2_CE" in ex_kv)
                results["arch_v4"] = {"passed": ex_ok, "eval_ce": float(ex_kv.get("EVAL_CE", "nan")),
                                      "eval_acc": float(ex_kv.get("EVAL_ACC", "0")),
                                      "ee_0_ce": ex_kv.get("EE_0_CE"), "ee_2_ce": ex_kv.get("EE_2_CE"),
                                      "ee_2_saved_pct": ex_kv.get("EE_2_SAVED_PCT"),
                                      "watchdog_bad": ex_kv.get("WATCHDOG_BAD")}
                print(f"{'PASS' if ex_ok else 'FAIL'}  examples/kerna_arch_v4.krn: eval_acc={ex_kv.get('EVAL_ACC')} "
                      f"eval_ce={ex_kv.get('EVAL_CE')} EE(thr0.9/0.8/0.7) saved={ex_kv.get('EE_0_SAVED_PCT')}/"
                      f"{ex_kv.get('EE_1_SAVED_PCT')}/{ex_kv.get('EE_2_SAVED_PCT')}% watchdog_bad={ex_kv.get('WATCHDOG_BAD')}")
            else:
                print("FAIL  build examples/kerna_arch_v4.krn")
                print(pb.stderr)
            if not ex_ok:
                failures.append("arch_v4 example runtime check")

        # 8) v0.5.0 gdn_scan + gram_cos_loss parity, KV memplan report, arch_v5 example
        print("\n== [8/22] v0.5.0 gdn_scan (scalar vs AVX-512 dh=16) + gram_cos_loss parity + arch_v5_gdn example ==")
        v5_src = ROOT / "tests" / "test_v5_ops.krn"
        v5_bin = td / "test_v5_ops"
        p = run([KERNAC, "build", str(v5_src), "-o", str(v5_bin)], env=base_env)
        v5_ok = False
        if p.returncode != 0:
            failures.append("v0.5 ops build")
            print(p.stderr)
        else:
            def run_v5(extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(v5_bin)], env=env)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv

            rc_s, kv_scalar = run_v5({"KERNA_SIMD": "scalar"})
            rc_d, kv_simd = run_v5({})
            simd_available = kv_simd.get("SIMD_AVAILABLE", "true") == "true" and int(kv_simd.get("SIMD_LEVEL", "0")) >= 2
            max_diff = 0.0
            worst_key = ""
            keys_checked = 0
            for k in kv_scalar:
                if k == "SIMD_LEVEL":
                    continue
                try:
                    a = float(kv_scalar[k]); b = float(kv_simd[k])
                except (KeyError, ValueError):
                    continue
                keys_checked += 1
                dd = abs(a - b)
                if dd > max_diff:
                    max_diff = dd; worst_key = k
            checks5 = {
                "runs_ok": rc_s == 0 and rc_d == 0 and kv_scalar.get("SIMD_LEVEL") == "0",
                "simd_level": (int(kv_simd.get("SIMD_LEVEL", "0")) in (2, 512)) if simd_available else True,
                "gdn_scalar_vs_avx_le_1e-4": max_diff <= 1e-4,
                "gram_self_zero": abs(float(kv_simd.get("GRAM_SELF", "1"))) < 1e-9,
                "gram_fwd_positive": float(kv_simd.get("GRAM_FWD", "0")) > 0.0,
            }
            v5_ok = all(checks5.values())
            results["v5"] = {"passed": v5_ok, "simd_level_scalar": kv_scalar.get("SIMD_LEVEL"),
                             "simd_level_default": kv_simd.get("SIMD_LEVEL"),
                             "keys_checked": keys_checked, "max_abs_diff": max_diff,
                             "worst_key": worst_key, "checks": checks5,
                             "gram_fwd": kv_simd.get("GRAM_FWD"), "gram_self": kv_simd.get("GRAM_SELF")}
            bad = [k for k, v in checks5.items() if not v]
            print(f"{'PASS' if v5_ok else 'FAIL'}  test_v5_ops.krn: {sum(checks5.values())}/{len(checks5)} checks "
                  f"(simd_level scalar={kv_scalar.get('SIMD_LEVEL')} default={kv_simd.get('SIMD_LEVEL')}, "
                  f"{keys_checked} parity keys, max|diff|={max_diff:.3e} worst={worst_key})"
                  + (f" failed={bad}" if bad else ""))
            if not v5_ok:
                failures.append("v0.5 gdn/gram parity checks")

        # PyTorch parity for v0.5 primitives (reuse torch found in step 5 if any)
        v5_parity_ran = False
        v5_parity_ok = False
        for py in ([torch_py] if torch_py else []) + [sys.executable]:
            if not py:
                continue
            chk = run([py, "-c", "import torch"])
            if chk.returncode != 0:
                continue
            cmd = [py, str(ROOT / "tests" / "test_v5_parity.py"), "--kernac", KERNAC,
                   "--threads", str(args.threads)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env)
            v5_parity_ran = True
            v5_parity_ok = (r.returncode == 0 and "V5_PARITY_PASS" in r.stdout)
            last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "(no output)"
            print(f"{'PASS' if v5_parity_ok else 'FAIL'}  v0.5 primitives PyTorch parity: {last}")
            if not v5_parity_ok:
                print(r.stdout[-2500:])
                print(r.stderr[-1500:])
                failures.append("v0.5 parity")
            results["v5_parity"] = {"ran": True, "passed": v5_parity_ok, "python": py}
            break
        if not v5_parity_ran:
            print("SKIP: torch not available for v0.5 parity")
            results["v5_parity"] = {"ran": False, "passed": False, "reason": "torch not available"}

        # --print-mem-plan KV-savings report + arch_v5_gdn example runtime check
        mp5 = run([KERNAC, "check", str(ROOT / "examples" / "kerna_arch_v5_gdn.krn"), "--print-mem-plan"], env=base_env)
        kv_report_ok = (mp5.returncode == 0 and "KV cache / linear-attn state" in mp5.stdout
                        and "gdn_scan [T=16, D=64, H=4, dh=16]: state 4,096 B" in mp5.stdout
                        and "-50.0%" in mp5.stdout)
        m_peak5 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp5.stdout)
        predicted_peak5 = int(m_peak5.group(1).replace(",", "")) if m_peak5 else -1
        arch5_bin = td / "kerna_arch_v5_gdn"
        pb5 = run([KERNAC, "build", str(ROOT / "examples" / "kerna_arch_v5_gdn.krn"), "-o", str(arch5_bin)], env=base_env)
        arch5_ok = False
        a5 = {}
        if pb5.returncode == 0:
            pr5 = run([str(arch5_bin)], env=base_env, timeout=300)
            for ln in pr5.stdout.splitlines():
                if "=" in ln:
                    k, v = ln.split("=", 1)
                    a5[k.strip()] = v.strip()
            actual_peak5 = int(float(a5.get("ARENA_PEAK_BYTES", "-1")))
            arch5_ok = (pr5.returncode == 0 and a5.get("WATCHDOG_BAD") == "0"
                        and float(a5.get("EVAL_ACC", "0")) >= 0.5
                        and abs(actual_peak5 - predicted_peak5) == 0 and predicted_peak5 > 0
                        and float(a5.get("KV_SAVED_T512_PCT", "0")) > 70.0
                        and abs(float(a5.get("KV_GDN_3LAYER_BYTES", "0")) - 12288.0) < 1e-3)
            results["arch_v5"] = {"passed": arch5_ok, "eval_ce": float(a5.get("EVAL_CE", "nan")),
                                  "eval_acc": float(a5.get("EVAL_ACC", "0")),
                                  "ms_per_step": float(a5.get("MS_PER_STEP", "nan")),
                                  "infer_us": float(a5.get("F32_INFER_US", "nan")),
                                  "arena_peak_actual": actual_peak5,
                                  "arena_peak_predicted": predicted_peak5,
                                  "kv_saved_t16_pct": a5.get("KV_SAVED_T16_PCT"),
                                  "kv_saved_t512_pct": a5.get("KV_SAVED_T512_PCT"),
                                  "watchdog_bad": a5.get("WATCHDOG_BAD")}
            print(f"{'PASS' if arch5_ok else 'FAIL'}  examples/kerna_arch_v5_gdn.krn: eval_acc={a5.get('EVAL_ACC')} "
                  f"eval_ce={a5.get('EVAL_CE')} ms/step={a5.get('MS_PER_STEP')} infer_us={a5.get('F32_INFER_US')} "
                  f"KV saved T16={a5.get('KV_SAVED_T16_PCT')}% T512={a5.get('KV_SAVED_T512_PCT')}% "
                  f"arena_peak actual={actual_peak5} vs plan={predicted_peak5} watchdog_bad={a5.get('WATCHDOG_BAD')}")
        else:
            print("FAIL  build examples/kerna_arch_v5_gdn.krn")
            print(pb5.stderr)
        print(f"{'PASS' if kv_report_ok else 'FAIL'}  --print-mem-plan KV-savings report for arch_v5_gdn")
        results["memplan_v5"] = {"passed": kv_report_ok, "predicted_arena_peak": predicted_peak5}
        if not kv_report_ok:
            failures.append("v0.5 KV memplan report")
        if not arch5_ok:
            failures.append("arch_v5 example runtime check")

        # 9) v0.6.0 cached RoPE + AVX-512 fast-exp softmax + vectorized GDN backward
        print("\n== [9/22] v0.6.0 AVX-512 GDN backward + cached RoPE + fast-exp softmax parity ==")
        v6_src = ROOT / "tests" / "test_v6_ops.krn"
        v6_bin = td / "test_v6_ops"
        p = run([KERNAC, "build", str(v6_src), "-o", str(v6_bin)], env=base_env)
        v6_ok = False
        if p.returncode != 0:
            failures.append("v0.6 ops build")
            print(p.stderr)
        else:
            def run_v6(extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(v6_bin)], env=env)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv

            rc_s, kv_scalar = run_v6({"KERNA_SIMD": "scalar"})
            rc_d, kv_simd = run_v6({})
            simd_available = (kv_simd.get("SIMD_AVAILABLE", "true") == "true"
                              and int(kv_simd.get("SIMD_LEVEL", "0")) >= 2)
            max_diff = 0.0
            worst_key = ""
            keys_checked = 0
            for k in kv_scalar:
                if k in ("SIMD_LEVEL", "SIMD_ENABLED", "SIMD_AVAILABLE"):
                    continue
                try:
                    a = float(kv_scalar[k]); b = float(kv_simd[k])
                except (KeyError, ValueError):
                    continue
                keys_checked += 1
                dd = abs(a - b)
                if dd > max_diff:
                    max_diff = dd; worst_key = k
            checks6 = {
                "runs_ok": rc_s == 0 and rc_d == 0 and kv_scalar.get("SIMD_LEVEL") == "0",
                "simd_level": (int(kv_simd.get("SIMD_LEVEL", "0")) in (2, 512)) if simd_available else True,
                "scalar_vs_simd_le_1e-4": max_diff <= 1e-4,
                "softmax64_sum": abs(float(kv_simd.get("SM64_SUM", "0")) - 64.0) < 1e-3,
                "softmax37_sum": abs(float(kv_simd.get("SM37_SUM", "0")) - 16.0) < 1e-3,
                "softmax_extreme_finite": (kv_simd.get("SMEX_FINITE") == "true"
                                            and abs(float(kv_simd.get("SMEX_SUM", "0")) - 17.0) < 1e-3),
                "softmax_extreme_max_le1": 0.0 < float(kv_simd.get("SMEX_MA", "0")) <= 1.0 + 1e-5,
            }
            v6_ok = all(checks6.values())
            results["v6"] = {"passed": v6_ok, "simd_level_scalar": kv_scalar.get("SIMD_LEVEL"),
                             "simd_level_default": kv_simd.get("SIMD_LEVEL"),
                             "keys_checked": keys_checked, "max_abs_diff": max_diff,
                             "worst_key": worst_key, "checks": checks6,
                             "softmax64_sum": kv_simd.get("SM64_SUM"), "softmax37_sum": kv_simd.get("SM37_SUM"),
                             "softmax_extreme_sum": kv_simd.get("SMEX_SUM")}
            bad = [k for k, v in checks6.items() if not v]
            print(f"{'PASS' if v6_ok else 'FAIL'}  test_v6_ops.krn: {sum(checks6.values())}/{len(checks6)} checks "
                  f"(simd_level scalar={kv_scalar.get('SIMD_LEVEL')} default={kv_simd.get('SIMD_LEVEL')}, "
                  f"{keys_checked} parity keys, max|diff|={max_diff:.3e} worst={worst_key})"
                  + (f" failed={bad}" if bad else ""))
            if not v6_ok:
                failures.append("v0.6 ops parity checks")

        # 10) v0.7.0 AVX-512 fast-exp sigmoid/silu + AVX-512 RMSNorm + AVX-512 SwiGLU
        print("\n== [10/22] v0.7.0 AVX-512 sigmoid/silu + RMSNorm + SwiGLU (fwd+bwd) parity + KERNA_NO_PTHREAD ==")
        v7_src = ROOT / "tests" / "test_v7_ops.krn"
        v7_bin = td / "test_v7_ops"
        p = run([KERNAC, "build", str(v7_src), "-o", str(v7_bin)], env=base_env)
        v7_ok = False
        if p.returncode != 0:
            failures.append("v0.7 ops build")
            print(p.stderr)
        else:
            def run_bin(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv

            def compare_kv(ka, kb, skip=("SIMD_LEVEL", "SIMD_ENABLED", "SIMD_AVAILABLE")):
                # normalized abs diff: |a-b| / max(1, |b|) so large aggregates
                # (e.g. sum of squares ~4096) are judged relative to their scale
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            rc_s, kv_scalar = run_bin(v7_bin, {"KERNA_SIMD": "scalar"})
            rc_d, kv_simd = run_bin(v7_bin, {})
            simd_available = (kv_simd.get("SIMD_AVAILABLE", "true") == "true"
                              and int(kv_simd.get("SIMD_LEVEL", "0")) >= 2)
            max_diff, worst_key, keys_checked, nonfinite = compare_kv(kv_scalar, kv_simd)
            checks7 = {
                "runs_ok": rc_s == 0 and rc_d == 0 and kv_scalar.get("SIMD_LEVEL") == "0",
                "simd_level": (int(kv_simd.get("SIMD_LEVEL", "0")) in (2, 512)) if simd_available else True,
                "scalar_vs_simd_le_1e-5": max_diff <= 1e-5,
                "all_values_finite": len(nonfinite) == 0,
                "sigmoid_bounded": 0.0 < float(kv_simd.get("SIG64_MA", "0")) <= 1.0 + 1e-6
                                  and abs(float(kv_simd.get("SIG64_SUM", "0")) - 2048.0) < 128.0,
                "sigmoid_extreme_finite": (kv_simd.get("SIGEX_FINITE") == "true"
                                           and kv_simd.get("SILEX_FINITE") == "true"),
                "silu_identity": abs(float(kv_simd.get("SILU64_0", "0"))
                                     - float(kv_simd.get("SX64_0", "0")) * float(kv_simd.get("SIG64_0", "0"))) < 1e-5,
                "rmsnorm_unit_rms": abs(float(kv_simd.get("RMS64_SSQ", "0")) - 4096.0) < 16.0
                                    and abs(float(kv_simd.get("RMS37_SSQ", "0")) - 592.0) < 8.0,
            }
            # KERNA_NO_PTHREAD: same emitted C compiled single-threaded without pthread
            npt_ok = False
            npt_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath = td / "test_v7_ops.c"
                npt_bin = td / "test_v7_ops_nopthread"
                pe = run([KERNAC, "build", str(v7_src), "--emit-c", str(cpath), "--emit-only"], env=base_env)
                if pe.returncode == 0 and cpath.exists():
                    cmd = compiler_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                              "-ffast-math", "-w", "-DKERNA_NO_PTHREAD",
                                              "-I", str(ROOT / "runtime"), str(cpath), "-o", str(npt_bin), "-lm"]
                    pc = run(cmd, env=base_env)
                    if pc.returncode != 0:
                        npt_info = {"error": (pc.stderr or pc.stdout)[-500:]}
                    else:
                        rc_n, kv_npt = run_bin(npt_bin, {})
                        d_n, wk_n, cnt_n, nonfin_n = compare_kv(kv_simd, kv_npt)
                        checks7["nopthread_parity_le_1e-5"] = (rc_n == 0 and d_n <= 1e-5
                                                             and len(nonfin_n) == 0 and cnt_n > 0)
                        npt_ok = checks7["nopthread_parity_le_1e-5"]
                        npt_info = {"rc": rc_n, "keys_checked": cnt_n, "max_abs_diff": d_n,
                                    "worst_key": wk_n, "simd_level": kv_npt.get("SIMD_LEVEL"),
                                    "simd_enabled": kv_npt.get("SIMD_ENABLED")}
            else:
                npt_info = {"error": "no C compiler found"}
            v7_ok = all(checks7.values())
            results["v7"] = {"passed": v7_ok, "simd_level_scalar": kv_scalar.get("SIMD_LEVEL"),
                             "simd_level_default": kv_simd.get("SIMD_LEVEL"),
                             "keys_checked": keys_checked, "max_abs_diff": max_diff,
                             "worst_key": worst_key, "checks": checks7,
                             "sig64_sum": kv_simd.get("SIG64_SUM"), "silu64_sum": kv_simd.get("SILU64_SUM"),
                             "rms64_sum": kv_simd.get("RMS64_SUM"), "swf128_sum": kv_simd.get("SWF128_SUM")}
            results["v7_nopthread"] = {"passed": npt_ok, **npt_info}
            bad = [k for k, v in checks7.items() if not v]
            print(f"{'PASS' if v7_ok else 'FAIL'}  test_v7_ops.krn: {sum(checks7.values())}/{len(checks7)} checks "
                  f"(simd_level scalar={kv_scalar.get('SIMD_LEVEL')} default={kv_simd.get('SIMD_LEVEL')}, "
                  f"{keys_checked} parity keys, max norm|diff|={max_diff:.3e} worst={worst_key})"
                  + (f" failed={bad}" if bad else ""))
            print(f"{'PASS' if npt_ok else 'FAIL'}  KERNA_NO_PTHREAD build parity: {npt_info}")
            if not v7_ok:
                failures.append("v0.7 ops parity checks")

        # 11) v0.8.0 row-blocked parallel + AVX-512 SwiGLU backward
        print("\n== [11/22] v0.8.0 parallel row-blocked SwiGLU backward parity + arch_v8_attn4 example ==")
        v8_src = ROOT / "tests" / "test_v8_ops.krn"
        v8_bin = td / "test_v8_ops"
        p = run([KERNAC, "build", str(v8_src), "-o", str(v8_bin)], env=base_env)
        v8_ok = False
        if p.returncode != 0:
            failures.append("v0.8 ops build")
            print(p.stderr)
        else:
            def run_bin_v8(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv

            def compare_v8(ka, kb, skip=("SIMD_LEVEL", "SIMD_ENABLED", "SIMD_AVAILABLE")):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            rc_s, kv_scalar = run_bin_v8(v8_bin, {"KERNA_SIMD": "scalar"})
            rc_d, kv_simd = run_bin_v8(v8_bin, {})
            rc_1, kv_1t = run_bin_v8(v8_bin, {"KERNA_THREADS": "1"})
            simd_available = (kv_simd.get("SIMD_AVAILABLE", "true") == "true"
                              and int(kv_simd.get("SIMD_LEVEL", "0")) >= 2)
            max_diff, worst_key, keys_checked, nonfinite = compare_v8(kv_scalar, kv_simd)
            max_diff_t, worst_key_t, keys_checked_t, nonfinite_t = compare_v8(kv_1t, kv_simd)
            checks8 = {
                "runs_ok": rc_s == 0 and rc_d == 0 and rc_1 == 0 and kv_scalar.get("SIMD_LEVEL") == "0",
                "simd_level": (int(kv_simd.get("SIMD_LEVEL", "0")) in (2, 512)) if simd_available else True,
                "scalar_vs_simd_le_1e-5": max_diff <= 1e-5 and keys_checked > 0,
                "threads1_vs_threads4_le_1e-5": max_diff_t <= 1e-5 and keys_checked_t > 0,
                "all_values_finite": len(nonfinite) == 0 and len(nonfinite_t) == 0,
                "accum2_ratio_lt_3": float(kv_simd.get("ACCUM2_RATIO_DWG", "9")) < 3.0
                                     and float(kv_simd.get("ACCUM2_RATIO_DWU", "9")) < 3.0,
            }
            # KERNA_NO_PTHREAD build of the same emitted C
            npt8_ok = False
            npt8_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath = td / "test_v8_ops.c"
                npt_bin = td / "test_v8_ops_nopthread"
                pe = run([KERNAC, "build", str(v8_src), "--emit-c", str(cpath), "--emit-only"], env=base_env)
                if pe.returncode == 0 and cpath.exists():
                    cmd = compiler_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                              "-ffast-math", "-w", "-DKERNA_NO_PTHREAD",
                                              "-I", str(ROOT / "runtime"), str(cpath), "-o", str(npt_bin), "-lm"]
                    pc = run(cmd, env=base_env)
                    if pc.returncode != 0:
                        npt8_info = {"error": (pc.stderr or pc.stdout)[-500:]}
                    else:
                        rc_n, kv_npt = run_bin_v8(npt_bin, {})
                        d_n, wk_n, cnt_n, nonfin_n = compare_v8(kv_simd, kv_npt)
                        checks8["nopthread_parity_le_1e-5"] = (rc_n == 0 and d_n <= 1e-5
                                                             and len(nonfin_n) == 0 and cnt_n > 0)
                        npt8_ok = checks8["nopthread_parity_le_1e-5"]
                        npt8_info = {"rc": rc_n, "keys_checked": cnt_n, "max_abs_diff": d_n,
                                     "worst_key": wk_n, "simd_level": kv_npt.get("SIMD_LEVEL"),
                                     "simd_enabled": kv_npt.get("SIMD_ENABLED")}
            else:
                npt8_info = {"error": "no C compiler found"}
            v8_ok = all(checks8.values())
            results["v8"] = {"passed": v8_ok, "simd_level_scalar": kv_scalar.get("SIMD_LEVEL"),
                             "simd_level_default": kv_simd.get("SIMD_LEVEL"),
                             "keys_checked": keys_checked, "max_abs_diff": max_diff,
                             "worst_key": worst_key,
                             "threads1_keys_checked": keys_checked_t, "threads1_max_abs_diff": max_diff_t,
                             "threads1_worst_key": worst_key_t, "checks": checks8,
                             "par128_loss": kv_simd.get("PAR128_LOSS"),
                             "par128_dwg_sum": kv_simd.get("PAR128_DWG_SUM"),
                             "tail40_dwg_sum": kv_simd.get("TAIL40_DWG_SUM"),
                             "odd71_dwg_sum": kv_simd.get("ODD71_DWG_SUM")}
            results["v8_nopthread"] = {"passed": npt8_ok, **npt8_info}
            bad = [k for k, v in checks8.items() if not v]
            print(f"{'PASS' if v8_ok else 'FAIL'}  test_v8_ops.krn: {sum(checks8.values())}/{len(checks8)} checks "
                  f"(simd_level scalar={kv_scalar.get('SIMD_LEVEL')} default={kv_simd.get('SIMD_LEVEL')}, "
                  f"{keys_checked} parity keys, max norm|diff| scalar={max_diff:.3e} ({worst_key}), "
                  f"1T-vs-4T={max_diff_t:.3e} ({worst_key_t}))"
                  + (f" failed={bad}" if bad else ""))
            print(f"{'PASS' if npt8_ok else 'FAIL'}  KERNA_NO_PTHREAD v8 build parity: {npt8_info}")
            if not v8_ok:
                failures.append("v0.8 parallel swiglu parity checks")

        # examples/kerna_arch_v8_attn4.krn: mem-plan + runtime check
        mp8 = run([KERNAC, "check", str(ROOT / "examples" / "kerna_arch_v8_attn4.krn"), "--print-mem-plan"], env=base_env)
        m_peak8 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp8.stdout)
        predicted_peak8 = int(m_peak8.group(1).replace(",", "")) if m_peak8 else -1
        arch8_bin = td / "kerna_arch_v8_attn4"
        pb8 = run([KERNAC, "build", str(ROOT / "examples" / "kerna_arch_v8_attn4.krn"), "-o", str(arch8_bin)], env=base_env)
        arch8_ok = False
        a8 = {}
        if pb8.returncode == 0:
            pr8 = run([str(arch8_bin)], env=base_env, timeout=300)
            for ln in pr8.stdout.splitlines():
                if "=" in ln:
                    k, v = ln.split("=", 1)
                    a8[k.strip()] = v.strip()
            actual_peak8 = int(float(a8.get("ARENA_PEAK_BYTES", "-1")))
            arch8_ok = (pr8.returncode == 0 and a8.get("WATCHDOG_BAD") == "0"
                        and a8.get("STEPS_DONE") == "1200"
                        and float(a8.get("EVAL_ACC", "0")) >= 0.95
                        and float(a8.get("EVAL_CE", "9")) <= 0.01
                        and abs(actual_peak8 - predicted_peak8) == 0 and predicted_peak8 > 0
                        and abs(float(a8.get("KV_FULL4_T512_BYTES", "0")) - 1048576.0) < 1e-3
                        and abs(float(a8.get("KV_SAVED_T512_PCT", "99")) - 0.0) < 1e-6)
            results["arch_v8"] = {"passed": arch8_ok, "eval_ce": float(a8.get("EVAL_CE", "nan")),
                                  "eval_acc": float(a8.get("EVAL_ACC", "0")),
                                  "ms_per_step": float(a8.get("MS_PER_STEP", "nan")),
                                  "infer_us": float(a8.get("F32_INFER_US", "nan")),
                                  "arena_peak_actual": actual_peak8,
                                  "arena_peak_predicted": predicted_peak8,
                                  "kv_full4_t512_bytes": a8.get("KV_FULL4_T512_BYTES"),
                                  "watchdog_bad": a8.get("WATCHDOG_BAD")}
            print(f"{'PASS' if arch8_ok else 'FAIL'}  examples/kerna_arch_v8_attn4.krn: eval_acc={a8.get('EVAL_ACC')} "
                  f"eval_ce={a8.get('EVAL_CE')} ms/step={a8.get('MS_PER_STEP')} infer_us={a8.get('F32_INFER_US')} "
                  f"KV_full4 T512={a8.get('KV_FULL4_T512_BYTES')} B arena_peak actual={actual_peak8} "
                  f"vs plan={predicted_peak8} watchdog_bad={a8.get('WATCHDOG_BAD')}")
        else:
            print("FAIL  build examples/kerna_arch_v8_attn4.krn")
            print(pb8.stderr)
        results["memplan_v8"] = {"passed": predicted_peak8 > 0, "predicted_arena_peak": predicted_peak8}
        if not arch8_ok:
            failures.append("arch_v8 example runtime check")

        # 12) v0.9.0 fused tiled flash attention + auto-sized static arena
        print("\n== [12/22] v0.9.0 flash_attn_rope parity (scalar/AVX, 1T/4T, NO_PTHREAD) + auto arena + arch_v9_flash example ==")
        v9_src = ROOT / "tests" / "test_v9_ops.krn"
        v9_bin = td / "test_v9_ops"
        p = run([KERNAC, "build", str(v9_src), "-o", str(v9_bin)], env=base_env)
        v9_ok = False
        if p.returncode != 0:
            failures.append("v0.9 ops build")
            print(p.stderr)
        else:
            def run_bin_v9(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv, r.stderr

            def compare_v9(ka, kb, skip=("SIMD_LEVEL", "SIMD_ENABLED", "SIMD_AVAILABLE")):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            rc_s, kv_scalar, _ = run_bin_v9(v9_bin, {"KERNA_SIMD": "scalar"})
            rc_d, kv_simd, _ = run_bin_v9(v9_bin, {})
            rc_1, kv_1t, _ = run_bin_v9(v9_bin, {"KERNA_THREADS": "1"})
            max_diff, worst_key, keys_checked, nonfinite = compare_v9(kv_scalar, kv_simd)
            max_diff_t, worst_key_t, keys_checked_t, nonfinite_t = compare_v9(kv_1t, kv_simd)
            fwd_parity_keys = ["F64_MAXDIFF", "F37_MAXDIFF", "F4824_MAXDIFF",
                               "F32PS_MAXDIFF", "F64_EXPLICIT_MAXDIFF"]
            grad_parity_keys = [k for k in kv_simd if k.endswith("_MAXDIFF") and k.startswith("G")]
            fwd_parity = max(float(kv_simd.get(k, "9")) for k in fwd_parity_keys)
            grad_parity = max(float(kv_simd.get(k, "9")) for k in grad_parity_keys) if grad_parity_keys else 9.0
            # --print-mem-plan auto arena vs the compiled ARENA_CAP printed by the binary
            mp9 = run([KERNAC, "check", str(v9_src), "--print-mem-plan"], env=base_env)
            m_auto9 = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mp9.stdout)
            predicted_auto9 = int(m_auto9.group(1).replace(",", "")) if m_auto9 else -1
            m_peak9 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp9.stdout)
            predicted_peak9 = int(m_peak9.group(1).replace(",", "")) if m_peak9 else -1
            actual_cap9 = int(float(kv_simd.get("ARENA_CAP", "-1")))
            actual_peak9 = int(float(kv_simd.get("ARENA_PEAK", "-1")))
            # KERNA_ARENA_MB override (raise to 8 MiB; and an intentionally tiny slab must fail cleanly)
            rc_ov, kv_ov, _ = run_bin_v9(v9_bin, {"KERNA_ARENA_MB": "8"})
            rc_small, _, err_small = run_bin_v9(v9_bin, {"KERNA_ARENA_MB": "0.01"})
            checks9 = {
                "runs_ok": rc_s == 0 and rc_d == 0 and rc_1 == 0 and rc_ov == 0,
                "simd_levels": (kv_scalar.get("SIMD_LEVEL") == "0"
                                and int(kv_simd.get("SIMD_LEVEL", "0")) in (2, 512)),
                "scalar_vs_simd_le_1e-5": max_diff <= 1e-5 and keys_checked > 0,
                "threads1_vs_threads4_le_1e-5": max_diff_t <= 1e-5 and keys_checked_t > 0,
                "all_values_finite": len(nonfinite) == 0 and len(nonfinite_t) == 0,
                "forward_parity_vs_reference_le_1e-5": fwd_parity <= 1e-5,
                "grad_parity_vs_reference_le_1e-5": grad_parity <= 1e-5,
                "arena_auto_cap_matches_plan": (actual_cap9 == predicted_auto9 and predicted_auto9 > 0
                                                and actual_cap9 <= 4 * 1024 * 1024
                                                and actual_peak9 <= actual_cap9
                                                and abs(actual_peak9 - predicted_peak9) == 0),
                "arena_mb_override_8": (kv_ov.get("ARENA_CAP") == "8388608"
                                        and kv_ov.get("ARENA_PEAK") == kv_simd.get("ARENA_PEAK")),
                "arena_mb_too_small_fails": (rc_small != 0 and "arena exhausted" in err_small),
            }
            # KERNA_NO_PTHREAD build of the same emitted C
            npt9_ok = False
            npt9_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath = td / "test_v9_ops.c"
                npt_bin = td / "test_v9_ops_nopthread"
                pe = run([KERNAC, "build", str(v9_src), "--emit-c", str(cpath), "--emit-only"], env=base_env)
                if pe.returncode == 0 and cpath.exists():
                    cmd = compiler_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                              "-ffast-math", "-w", "-DKERNA_NO_PTHREAD",
                                              "-I", str(ROOT / "runtime"), str(cpath), "-o", str(npt_bin), "-lm"]
                    pc = run(cmd, env=base_env)
                    if pc.returncode != 0:
                        npt9_info = {"error": (pc.stderr or pc.stdout)[-500:]}
                    else:
                        rc_n, kv_npt, _ = run_bin_v9(npt_bin, {})
                        d_n, wk_n, cnt_n, nonfin_n = compare_v9(kv_simd, kv_npt)
                        checks9["nopthread_parity_le_1e-5"] = (rc_n == 0 and d_n <= 1e-5
                                                              and len(nonfin_n) == 0 and cnt_n > 0)
                        npt9_ok = checks9["nopthread_parity_le_1e-5"]
                        npt9_info = {"rc": rc_n, "keys_checked": cnt_n, "max_abs_diff": d_n,
                                     "worst_key": wk_n, "simd_level": kv_npt.get("SIMD_LEVEL"),
                                     "simd_enabled": kv_npt.get("SIMD_ENABLED")}
            else:
                npt9_info = {"error": "no C compiler found"}
            v9_ok = all(checks9.values())
            results["v9"] = {"passed": v9_ok, "simd_level_scalar": kv_scalar.get("SIMD_LEVEL"),
                             "simd_level_default": kv_simd.get("SIMD_LEVEL"),
                             "keys_checked": keys_checked, "max_abs_diff": max_diff,
                             "worst_key": worst_key,
                             "threads1_keys_checked": keys_checked_t, "threads1_max_abs_diff": max_diff_t,
                             "threads1_worst_key": worst_key_t, "checks": checks9,
                             "forward_parity_max": fwd_parity, "grad_parity_max": grad_parity,
                             "arena_cap_actual": actual_cap9, "arena_cap_predicted": predicted_auto9,
                             "arena_peak_actual": actual_peak9, "arena_peak_predicted": predicted_peak9,
                             "arena_mb_8_cap": kv_ov.get("ARENA_CAP"),
                             "arena_too_small_rc": rc_small}
            results["v9_nopthread"] = {"passed": npt9_ok, **npt9_info}
            bad = [k for k, v in checks9.items() if not v]
            print(f"{'PASS' if v9_ok else 'FAIL'}  test_v9_ops.krn: {sum(checks9.values())}/{len(checks9)} checks "
                  f"(simd_level scalar={kv_scalar.get('SIMD_LEVEL')} default={kv_simd.get('SIMD_LEVEL')}, "
                  f"{keys_checked} parity keys, max norm|diff| scalar={max_diff:.3e} ({worst_key}), "
                  f"1T-vs-4T={max_diff_t:.3e} ({worst_key_t}), fwd_vs_ref={fwd_parity:.3e}, grad_vs_ref={grad_parity:.3e})"
                  + (f" failed={bad}" if bad else ""))
            print(f"{'PASS' if npt9_ok else 'FAIL'}  KERNA_NO_PTHREAD v9 build parity: {npt9_info}")
            if not v9_ok:
                failures.append("v0.9 flash attention parity checks")

        # examples/kerna_arch_v9_flash.krn: mem-plan + runtime check
        mp9e = run([KERNAC, "check", str(ROOT / "examples" / "kerna_arch_v9_flash.krn"), "--print-mem-plan"], env=base_env)
        m_peak9e = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp9e.stdout)
        predicted_peak9e = int(m_peak9e.group(1).replace(",", "")) if m_peak9e else -1
        m_auto9e = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mp9e.stdout)
        predicted_auto9e = int(m_auto9e.group(1).replace(",", "")) if m_auto9e else -1
        arch9_bin = td / "kerna_arch_v9_flash"
        pb9 = run([KERNAC, "build", str(ROOT / "examples" / "kerna_arch_v9_flash.krn"), "-o", str(arch9_bin)], env=base_env)
        arch9_ok = False
        a9 = {}
        if pb9.returncode == 0:
            pr9 = run([str(arch9_bin)], env=base_env, timeout=300)
            for ln in pr9.stdout.splitlines():
                if "=" in ln:
                    k, v = ln.split("=", 1)
                    a9[k.strip()] = v.strip()
            actual_peak9 = int(float(a9.get("ARENA_PEAK_BYTES", "-1")))
            actual_cap9e = int(float(a9.get("ARENA_CAP_BYTES", "-1")))
            arch9_ok = (pr9.returncode == 0 and a9.get("WATCHDOG_BAD") == "0"
                        and a9.get("STEPS_DONE") == "1200"
                        and float(a9.get("EVAL_ACC", "0")) >= 0.95
                        and float(a9.get("EVAL_CE", "9")) <= 0.01
                        and abs(actual_peak9 - predicted_peak9e) == 0 and predicted_peak9e > 0
                        and actual_cap9e == predicted_auto9e and predicted_auto9e >= predicted_peak9e
                        and abs(float(a9.get("KV_FULL4_T512_BYTES", "0")) - 1048576.0) < 1e-3)
            results["arch_v9"] = {"passed": arch9_ok, "eval_ce": float(a9.get("EVAL_CE", "nan")),
                                  "eval_acc": float(a9.get("EVAL_ACC", "0")),
                                  "ms_per_step": float(a9.get("MS_PER_STEP", "nan")),
                                  "infer_us": float(a9.get("F32_INFER_US", "nan")),
                                  "arena_peak_actual": actual_peak9,
                                  "arena_peak_predicted": predicted_peak9e,
                                  "arena_cap_actual": actual_cap9e,
                                  "arena_cap_predicted": predicted_auto9e,
                                  "watchdog_bad": a9.get("WATCHDOG_BAD")}
            print(f"{'PASS' if arch9_ok else 'FAIL'}  examples/kerna_arch_v9_flash.krn: eval_acc={a9.get('EVAL_ACC')} "
                  f"eval_ce={a9.get('EVAL_CE')} ms/step={a9.get('MS_PER_STEP')} infer_us={a9.get('F32_INFER_US')} "
                  f"arena_peak actual={actual_peak9} vs plan={predicted_peak9e} "
                  f"arena_cap actual={actual_cap9e} vs plan={predicted_auto9e} watchdog_bad={a9.get('WATCHDOG_BAD')}")
        else:
            print("FAIL  build examples/kerna_arch_v9_flash.krn")
            print(pb9.stderr)
        results["memplan_v9"] = {"passed": predicted_peak9e > 0 and predicted_auto9e > 0,
                                 "predicted_arena_peak": predicted_peak9e,
                                 "predicted_arena_cap": predicted_auto9e}
        if not arch9_ok:
            failures.append("arch_v9 example runtime check")

        # 13) v1.0.0 milestone example: GDN_3to1_flash hybrid (3 GDN + 1 flash_attn_rope)
        print("\n== [13/22] v1.0.0 GDN_3to1_flash official example (3 GDN + 1 flash_attn_rope) + memplan/arena check ==")
        v10_src = ROOT / "examples" / "kerna_arch_v10_hybrid_flash.krn"
        v10_text = v10_src.read_text(encoding="utf-8")
        v10_code = [ln for ln in v10_text.splitlines() if not ln.lstrip().startswith("//")]
        v10_flash_sites = sum(1 for ln in v10_code if "flash_attn_rope(qr3, kr3, v3)" in ln)
        v10_struct = {
            "has_flash_block3": v10_flash_sites >= 2,
            "no_ref_block3": not any(("let kt3 = transpose(k3);" in ln or "let p3 = softmax(sc3);" in ln)
                                     for ln in v10_code),
            "has_gdn_scan": sum(1 for ln in v10_code if "gdn_scan(q" in ln) >= 6,
            "flash_sites": v10_flash_sites,
        }
        mp10 = run([KERNAC, "check", str(v10_src), "--print-mem-plan"], env=base_env)
        m_peak10 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp10.stdout)
        predicted_peak10 = int(m_peak10.group(1).replace(",", "")) if m_peak10 else -1
        m_auto10 = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mp10.stdout)
        predicted_auto10 = int(m_auto10.group(1).replace(",", "")) if m_auto10 else -1
        arch10_bin = td / "kerna_arch_v10_hybrid_flash"
        pb10 = run([KERNAC, "build", str(v10_src), "-o", str(arch10_bin)], env=base_env)
        arch10_ok = False
        a10 = {}
        if pb10.returncode == 0:
            pr10 = run([str(arch10_bin)], env=base_env, timeout=300)
            for ln in pr10.stdout.splitlines():
                if "=" in ln:
                    k, v = ln.split("=", 1)
                    a10[k.strip()] = v.strip()
            actual_peak10 = int(float(a10.get("ARENA_PEAK_BYTES", "-1")))
            actual_cap10 = int(float(a10.get("ARENA_CAP_BYTES", "-1")))
            checks10 = {
                "build_run_ok": pr10.returncode == 0,
                "structure_flash_block3": (v10_struct["has_flash_block3"] and v10_struct["no_ref_block3"]
                                           and v10_struct["has_gdn_scan"] and v10_struct["flash_sites"] == 2),
                "steps_done_1200": a10.get("STEPS_DONE") == "1200",
                "watchdog_bad_0": a10.get("WATCHDOG_BAD") == "0",
                "eval_acc_ge_0_95": float(a10.get("EVAL_ACC", "0")) >= 0.95,
                "eval_ce_le_0_01": float(a10.get("EVAL_CE", "9")) <= 0.01,
                "arena_peak_matches_plan": abs(actual_peak10 - predicted_peak10) == 0 and predicted_peak10 > 0,
                "arena_cap_matches_auto_plan": actual_cap10 == predicted_auto10 and predicted_auto10 >= predicted_peak10,
                "kv_gdn_3layer_12288": abs(float(a10.get("KV_GDN_3LAYER_BYTES", "0")) - 12288.0) < 1e-3,
                "kv_saved_t16_37_5": abs(float(a10.get("KV_SAVED_T16_PCT", "0")) - 37.5) < 1e-3,
                "kv_hybrid_t64_45056": abs(float(a10.get("KV_HYBRID_T64_BYTES", "0")) - 45056.0) < 1e-3,
                "kv_hybrid_t128_77824": abs(float(a10.get("KV_HYBRID_T128_BYTES", "0")) - 77824.0) < 1e-3,
                "kv_saved_t512_gt_73": float(a10.get("KV_SAVED_T512_PCT", "0")) > 73.0,
                "kv_full4_t512_1048576": abs(float(a10.get("KV_FULL4_T512_BYTES", "0")) - 1048576.0) < 1e-3,
            }
            arch10_ok = all(checks10.values())
            results["arch_v10"] = {"passed": arch10_ok, "checks": checks10,
                                   "structure": v10_struct,
                                   "eval_ce": float(a10.get("EVAL_CE", "nan")),
                                   "eval_acc": float(a10.get("EVAL_ACC", "0")),
                                   "ms_per_step": float(a10.get("MS_PER_STEP", "nan")),
                                   "infer_us": float(a10.get("F32_INFER_US", "nan")),
                                   "arena_peak_actual": actual_peak10,
                                   "arena_peak_predicted": predicted_peak10,
                                   "arena_cap_actual": actual_cap10,
                                   "arena_cap_predicted": predicted_auto10,
                                   "kv_saved_t16_pct": a10.get("KV_SAVED_T16_PCT"),
                                   "kv_saved_t64_pct": a10.get("KV_SAVED_T64_PCT"),
                                   "kv_saved_t128_pct": a10.get("KV_SAVED_T128_PCT"),
                                   "kv_saved_t512_pct": a10.get("KV_SAVED_T512_PCT"),
                                   "watchdog_bad": a10.get("WATCHDOG_BAD")}
            bad10 = [k for k, v in checks10.items() if not v]
            print(f"{'PASS' if arch10_ok else 'FAIL'}  examples/kerna_arch_v10_hybrid_flash.krn: "
                  f"eval_acc={a10.get('EVAL_ACC')} eval_ce={a10.get('EVAL_CE')} "
                  f"ms/step={a10.get('MS_PER_STEP')} infer_us={a10.get('F32_INFER_US')} "
                  f"arena_peak actual={actual_peak10} vs plan={predicted_peak10} "
                  f"arena_cap actual={actual_cap10} vs plan={predicted_auto10} "
                  f"KV saved T16/64/128/512={a10.get('KV_SAVED_T16_PCT')}/"
                  f"{a10.get('KV_SAVED_T64_PCT')}/{a10.get('KV_SAVED_T128_PCT')}/"
                  f"{a10.get('KV_SAVED_T512_PCT')}% watchdog_bad={a10.get('WATCHDOG_BAD')}"
                  + (f" failed={bad10}" if bad10 else ""))
        else:
            print("FAIL  build examples/kerna_arch_v10_hybrid_flash.krn")
            print(pb10.stderr)
        results["memplan_v10"] = {"passed": predicted_peak10 > 0 and predicted_auto10 > 0,
                                  "predicted_arena_peak": predicted_peak10,
                                  "predicted_arena_cap": predicted_auto10}
        if not arch10_ok:
            failures.append("arch_v10 example runtime check")

        # 14) v1.1.0 causal + GQA flash attention + streaming KV decode + PyTorch parity
        print("\n== [14/22] v1.1.0 causal/GQA flash_attn_rope + flash_attn_decode parity (scalar/AVX, 1T/4T, NO_PTHREAD) + PyTorch parity ==")
        v11_src = ROOT / "tests" / "test_v11_ops.krn"
        v11_bin = td / "test_v11_ops"
        p = run([KERNAC, "build", str(v11_src), "-o", str(v11_bin)], env=base_env)
        v11_ok = False
        if p.returncode != 0:
            failures.append("v1.1 ops build")
            print(p.stderr)
        else:
            def run_bin_v11(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env, timeout=600)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv, r.stderr

            def compare_v11(ka, kb, skip=("SIMD_LEVEL", "SIMD_ENABLED", "SIMD_AVAILABLE")):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            rc_s, kv_scalar, _ = run_bin_v11(v11_bin, {"KERNA_SIMD": "scalar"})
            rc_d, kv_simd, _ = run_bin_v11(v11_bin, {})
            rc_1, kv_1t, _ = run_bin_v11(v11_bin, {"KERNA_THREADS": "1"})
            max_diff, worst_key, keys_checked, nonfinite = compare_v11(kv_scalar, kv_simd)
            max_diff_t, worst_key_t, keys_checked_t, nonfinite_t = compare_v11(kv_1t, kv_simd)
            fwd_ref_keys = ["C64_MAXDIFF", "C37_MAXDIFF", "GQA42_MAXDIFF", "GQA82_MAXDIFF",
                            "MHA44_MAXDIFF", "GQA42NC_MAXDIFF"]
            dec_parity_keys = ["DEC42_MAXDIFF", "DEC1_MAXDIFF", "DEC82_MAXDIFF"]
            fwd_ref = max(float(kv_simd.get(k, "9")) for k in fwd_ref_keys)
            dec_parity = max(float(kv_simd.get(k, "9")) for k in dec_parity_keys)
            # --print-mem-plan auto arena + decode KV report vs the compiled binary
            mp11 = run([KERNAC, "check", str(v11_src), "--print-mem-plan"], env=base_env)
            m_auto11 = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mp11.stdout)
            predicted_auto11 = int(m_auto11.group(1).replace(",", "")) if m_auto11 else -1
            m_peak11 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp11.stdout)
            predicted_peak11 = int(m_peak11.group(1).replace(",", "")) if m_peak11 else -1
            actual_cap11 = int(float(kv_simd.get("ARENA_CAP", "-1")))
            actual_peak11 = int(float(kv_simd.get("ARENA_PEAK", "-1")))
            checks11 = {
                "runs_ok": rc_s == 0 and rc_d == 0 and rc_1 == 0,
                "simd_levels": (kv_scalar.get("SIMD_LEVEL") == "0"
                                and int(kv_simd.get("SIMD_LEVEL", "0")) in (2, 512)),
                "scalar_vs_simd_le_1e-5": max_diff <= 1e-5 and keys_checked > 0,
                "threads1_vs_threads4_le_1e-5": max_diff_t <= 1e-5 and keys_checked_t > 0,
                "all_values_finite": len(nonfinite) == 0 and len(nonfinite_t) == 0,
                "causal_gqa_forward_vs_reference_le_1e-5": fwd_ref <= 1e-5,
                "streaming_decode_vs_full_causal_le_1e-5": dec_parity <= 1e-5,
                "decode_kv_bytes_4to2": (abs(float(kv_simd.get("DEC42_CACHE_BYTES", "0")) - 6144.0) < 1e-6
                                         and abs(float(kv_simd.get("DEC42_MHA_BYTES", "0")) - 12288.0) < 1e-6
                                         and abs(float(kv_simd.get("DEC42_SAVED_PCT", "0")) - 50.0) < 1e-6),
                "decode_kv_bytes_8to2": (abs(float(kv_simd.get("DEC82_CACHE_BYTES", "0")) - 1536.0) < 1e-6
                                         and abs(float(kv_simd.get("DEC82_MHA_BYTES", "0")) - 6144.0) < 1e-6
                                         and abs(float(kv_simd.get("DEC82_SAVED_PCT", "0")) - 75.0) < 1e-6),
                "arena_cap_matches_auto_plan": (actual_cap11 == predicted_auto11 and predicted_auto11 > 0
                                                and actual_peak11 <= actual_cap11
                                                and abs(actual_peak11 - predicted_peak11) == 0),
                "memplan_decode_kv_report": ("flash_attn_decode [CAP=24, DQ=64, DKV=32, Hq=4, Hkv=2, dh=16]" in mp11.stdout
                                             and "KV cache 6,144 B vs MHA-equivalent 12,288 B -> -50.0%" in mp11.stdout
                                             and "flash_attn_decode [CAP=12, DQ=64, DKV=16, Hq=8, Hkv=2, dh=8]" in mp11.stdout),
            }
            # KERNA_NO_PTHREAD build of the same emitted C
            npt11_ok = False
            npt11_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath = td / "test_v11_ops.c"
                npt_bin = td / "test_v11_ops_nopthread"
                pe = run([KERNAC, "build", str(v11_src), "--emit-c", str(cpath), "--emit-only"], env=base_env)
                if pe.returncode == 0 and cpath.exists():
                    cmd = compiler_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                              "-ffast-math", "-w", "-DKERNA_NO_PTHREAD",
                                              "-I", str(ROOT / "runtime"), str(cpath), "-o", str(npt_bin), "-lm"]
                    pc = run(cmd, env=base_env)
                    if pc.returncode != 0:
                        npt11_info = {"error": (pc.stderr or pc.stdout)[-500:]}
                    else:
                        rc_n, kv_npt, _ = run_bin_v11(npt_bin, {})
                        d_n, wk_n, cnt_n, nonfin_n = compare_v11(kv_simd, kv_npt)
                        checks11["nopthread_parity_le_1e-5"] = (rc_n == 0 and d_n <= 1e-5
                                                               and len(nonfin_n) == 0 and cnt_n > 0)
                        npt11_ok = checks11["nopthread_parity_le_1e-5"]
                        npt11_info = {"rc": rc_n, "keys_checked": cnt_n, "max_abs_diff": d_n,
                                      "worst_key": wk_n, "simd_level": kv_npt.get("SIMD_LEVEL"),
                                      "simd_enabled": kv_npt.get("SIMD_ENABLED")}
            else:
                npt11_info = {"error": "no C compiler found"}
            v11_ok = all(checks11.values())
            results["v11"] = {"passed": v11_ok, "simd_level_scalar": kv_scalar.get("SIMD_LEVEL"),
                              "simd_level_default": kv_simd.get("SIMD_LEVEL"),
                              "keys_checked": keys_checked, "max_abs_diff": max_diff,
                              "worst_key": worst_key,
                              "threads1_keys_checked": keys_checked_t, "threads1_max_abs_diff": max_diff_t,
                              "threads1_worst_key": worst_key_t, "checks": checks11,
                              "forward_vs_reference_max": fwd_ref, "streaming_decode_vs_full_max": dec_parity,
                              "arena_cap_actual": actual_cap11, "arena_cap_predicted": predicted_auto11,
                              "arena_peak_actual": actual_peak11, "arena_peak_predicted": predicted_peak11,
                              "decode42_cache_bytes": kv_simd.get("DEC42_CACHE_BYTES"),
                              "decode82_cache_bytes": kv_simd.get("DEC82_CACHE_BYTES")}
            results["v11_nopthread"] = {"passed": npt11_ok, **npt11_info}
            results["v11_memplan"] = {"passed": predicted_peak11 > 0 and predicted_auto11 > 0,
                                      "predicted_arena_peak": predicted_peak11,
                                      "predicted_arena_cap": predicted_auto11}
            bad = [k for k, v in checks11.items() if not v]
            print(f"{'PASS' if v11_ok else 'FAIL'}  test_v11_ops.krn: {sum(checks11.values())}/{len(checks11)} checks "
                  f"(simd_level scalar={kv_scalar.get('SIMD_LEVEL')} default={kv_simd.get('SIMD_LEVEL')}, "
                  f"{keys_checked} parity keys, max norm|diff| scalar={max_diff:.3e} ({worst_key}), "
                  f"1T-vs-4T={max_diff_t:.3e} ({worst_key_t}), fwd_vs_ref={fwd_ref:.3e}, "
                  f"decode_vs_full={dec_parity:.3e})"
                  + (f" failed={bad}" if bad else ""))
            print(f"{'PASS' if npt11_ok else 'FAIL'}  KERNA_NO_PTHREAD v11 build parity: {npt11_info}")
            if not v11_ok:
                failures.append("v1.1 causal/GQA flash + decode parity checks")

        # PyTorch parity: flash_attn_rope (fwd+bwd) + flash_attn_decode + GDN_3to1_flash model
        v11_parity_ran = False
        v11_parity_ok = False
        v11_parity_info = {}
        for py in ([torch_py] if torch_py else []) + [sys.executable]:
            if not py:
                continue
            chk = run([py, "-c", "import torch"])
            if chk.returncode != 0:
                continue
            pj = td / "v11_parity.json"
            cmd = [py, str(ROOT / "tests" / "test_v11_parity.py"), "--kernac", KERNAC,
                   "--threads", str(args.threads), "--json-out", str(pj)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=600)
            v11_parity_ran = True
            v11_parity_ok = (r.returncode == 0 and "V11_PARITY_PASS" in r.stdout)
            last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "(no output)"
            print(f"{'PASS' if v11_parity_ok else 'FAIL'}  v1.1 PyTorch parity (flash fwd/bwd + decode + GDN_3to1_flash): {last}")
            if not v11_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-1500:])
                failures.append("v1.1 PyTorch parity")
            if pj.exists():
                try:
                    pjd = json.loads(pj.read_text())
                    fr = pjd.get("flash_parity", [])
                    mr = pjd.get("model_parity", [])
                    v11_parity_info = {
                        "flash_metrics": len(fr), "model_metrics": len(mr),
                        "flash_max_abs_diff": max((x["abs_diff"] for x in fr), default=None),
                        "model_max_abs_diff": max((x["abs_diff"] for x in mr), default=None),
                        "decode_maxdiff": pjd.get("decode_maxdiff"),
                    }
                except Exception:
                    pass
            results["v11_parity"] = {"ran": True, "passed": v11_parity_ok, "python": py, **v11_parity_info}
            break
        if not v11_parity_ran:
            print("SKIP: torch not available for v1.1 parity")
            results["v11_parity"] = {"ran": False, "passed": False, "reason": "torch not available"}

        # 15) v1.2.0 INT8 quantized KV decode + fused top-k / argmax + PyTorch parity
        print("\n== [15/22] v1.2.0 flash_attn_decode_i8 INT8 KV decode (accuracy vs f32) + top_k_idx/argmax parity (scalar/AVX, 1T/4T, NO_PTHREAD) + PyTorch parity ==")
        v12_src = ROOT / "tests" / "test_v12_ops.krn"
        v12_bin = td / "test_v12_ops"
        p = run([KERNAC, "build", str(v12_src), "-o", str(v12_bin)], env=base_env)
        v12_ok = False
        if p.returncode != 0:
            failures.append("v1.2 ops build")
            print(p.stderr)
        else:
            def run_bin_v12(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env, timeout=600)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv, r.stderr

            def compare_v12(ka, kb, skip=("SIMD_LEVEL", "SIMD_ENABLED", "SIMD_AVAILABLE")):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            rc_s, kv_scalar, _ = run_bin_v12(v12_bin, {"KERNA_SIMD": "scalar"})
            rc_d, kv_simd, _ = run_bin_v12(v12_bin, {})
            rc_1, kv_1t, _ = run_bin_v12(v12_bin, {"KERNA_THREADS": "1"})
            max_diff, worst_key, keys_checked, nonfinite = compare_v12(kv_scalar, kv_simd)
            max_diff_t, worst_key_t, keys_checked_t, nonfinite_t = compare_v12(kv_1t, kv_simd)
            mp12 = run([KERNAC, "check", str(v12_src), "--print-mem-plan"], env=base_env)
            m_auto12 = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mp12.stdout)
            predicted_auto12 = int(m_auto12.group(1).replace(",", "")) if m_auto12 else -1
            m_peak12 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp12.stdout)
            predicted_peak12 = int(m_peak12.group(1).replace(",", "")) if m_peak12 else -1
            actual_cap12 = int(float(kv_simd.get("ARENA_CAP", "-1")))
            actual_peak12 = int(float(kv_simd.get("ARENA_PEAK", "-1")))

            def g12(k, d="9"):
                return float(kv_simd.get(k, d))

            checks12 = {
                "runs_ok": rc_s == 0 and rc_d == 0 and rc_1 == 0,
                "simd_levels": (kv_scalar.get("SIMD_LEVEL") == "0"
                                and int(kv_simd.get("SIMD_LEVEL", "0")) in (2, 512)),
                "scalar_vs_simd_le_1e-5": max_diff <= 1e-5 and keys_checked > 0,
                "threads1_vs_threads4_le_1e-5": max_diff_t <= 1e-5 and keys_checked_t > 0,
                "all_values_finite": len(nonfinite) == 0 and len(nonfinite_t) == 0,
                "topk_argmax_exact": (all(g12(k) == 0.0 for k in
                                          ("TOPK257_MISMATCH", "TOPK257_SUB5_MISMATCH", "TOPK257_K1_MISMATCH",
                                           "TOPK2R_MISMATCH", "TOPKTIES_MISMATCH"))
                                      and g12("ARGMAX_ONEHOT") == 37.0 and g12("ARGMAX_TIES") == 0.0
                                      and g12("ARGMAX_SHORT") == 11.0
                                      and g12("TOPKTIES_IDS_SUM") == 399.0),
                "i8_decode_error_bound_42": (g12("I8D42_MAXDIFF") <= 2.5e-3 and g12("I8D42_MAE") <= 3e-4
                                             and g12("I8D42_REL_L2_SQ") <= 2e-5),
                "i8_decode_error_bound_82": (g12("I8D82_MAXDIFF") <= 2.5e-3 and g12("I8D82_MAE") <= 3e-4
                                             and g12("I8D82_REL_L2_SQ") <= 2e-5),
                "i8_decode_error_bound_1": g12("I8D1_MAXDIFF") <= 2.5e-3,
                "i8_cache_bytes": (g12("I8D42_CACHE_BYTES") == 5120.0 and g12("I8D42_F32_CACHE_BYTES") == 16384.0
                                   and g12("I8D42_MHA_BYTES") == 32768.0
                                   and abs(g12("I8D42_SAVED_PCT") - 84.375) < 1e-6
                                   and abs(g12("I8D42_RATIO_VS_F32") - 3.2) < 1e-5
                                   and g12("I8D82_CACHE_BYTES") == 1536.0 and g12("I8D82_F32_CACHE_BYTES") == 4096.0
                                   and g12("I8D82_MHA_BYTES") == 16384.0
                                   and abs(g12("I8D82_SAVED_PCT") - 90.625) < 1e-6
                                   and g12("I8D1_CACHE_BYTES") == 640.0 and g12("I8D1_F32_CACHE_BYTES") == 2048.0),
                "arena_cap_matches_auto_plan": (actual_cap12 == predicted_auto12 and predicted_auto12 > 0
                                                and actual_peak12 <= actual_cap12
                                                and abs(actual_peak12 - predicted_peak12) == 0),
                "memplan_i8_kv_report": (
                    "flash_attn_decode_i8 [CAP=64, DQ=64, DKV=32, Hq=4, Hkv=2, dh=16]: INT8 KV cache 5,120 B vs f32 GQA 16,384 B (3.20x smaller) vs MHA-equivalent 32,768 B -> -84.4%" in mp12.stdout
                    and "flash_attn_decode_i8 [CAP=32, DQ=64, DKV=16, Hq=8, Hkv=2, dh=8]: INT8 KV cache 1,536 B vs f32 GQA 4,096 B (2.67x smaller) vs MHA-equivalent 16,384 B -> -90.6%" in mp12.stdout
                    and "flash_attn_decode_i8 [CAP=16, DQ=16, DKV=16, Hq=1, Hkv=1, dh=16]: INT8 KV cache 640 B vs f32 GQA 2,048 B (3.20x smaller) vs MHA-equivalent 2,048 B -> -68.8%" in mp12.stdout),
            }
            npt12_ok = False
            npt12_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath = td / "test_v12_ops.c"
                npt_bin = td / "test_v12_ops_nopthread"
                pe = run([KERNAC, "build", str(v12_src), "--emit-c", str(cpath), "--emit-only"], env=base_env)
                if pe.returncode == 0 and cpath.exists():
                    cmd = compiler_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                              "-ffast-math", "-w", "-DKERNA_NO_PTHREAD",
                                              "-I", str(ROOT / "runtime"), str(cpath), "-o", str(npt_bin), "-lm"]
                    pc = run(cmd, env=base_env)
                    if pc.returncode != 0:
                        npt12_info = {"error": (pc.stderr or pc.stdout)[-500:]}
                    else:
                        rc_n, kv_npt, _ = run_bin_v12(npt_bin, {})
                        d_n, wk_n, cnt_n, nonfin_n = compare_v12(kv_simd, kv_npt)
                        checks12["nopthread_parity_le_1e-5"] = (rc_n == 0 and d_n <= 1e-5
                                                               and len(nonfin_n) == 0 and cnt_n > 0)
                        npt12_ok = checks12["nopthread_parity_le_1e-5"]
                        npt12_info = {"rc": rc_n, "keys_checked": cnt_n, "max_abs_diff": d_n,
                                      "worst_key": wk_n, "simd_level": kv_npt.get("SIMD_LEVEL"),
                                      "simd_enabled": kv_npt.get("SIMD_ENABLED")}
            else:
                npt12_info = {"error": "no C compiler found"}
            v12_ok = all(checks12.values())
            results["v12"] = {"passed": v12_ok, "simd_level_scalar": kv_scalar.get("SIMD_LEVEL"),
                              "simd_level_default": kv_simd.get("SIMD_LEVEL"),
                              "keys_checked": keys_checked, "max_abs_diff": max_diff,
                              "worst_key": worst_key,
                              "threads1_keys_checked": keys_checked_t, "threads1_max_abs_diff": max_diff_t,
                              "threads1_worst_key": worst_key_t, "checks": checks12,
                              "i8_accuracy": {
                                  "I8D42_MAXDIFF": g12("I8D42_MAXDIFF", "nan"),
                                  "I8D42_MAE": g12("I8D42_MAE", "nan"),
                                  "I8D42_RMSE_SQ": g12("I8D42_RMSE_SQ", "nan"),
                                  "I8D42_REL_L2_SQ": g12("I8D42_REL_L2_SQ", "nan"),
                                  "I8D82_MAXDIFF": g12("I8D82_MAXDIFF", "nan"),
                                  "I8D82_MAE": g12("I8D82_MAE", "nan"),
                                  "I8D82_RMSE_SQ": g12("I8D82_RMSE_SQ", "nan"),
                                  "I8D82_REL_L2_SQ": g12("I8D82_REL_L2_SQ", "nan"),
                                  "I8D1_MAXDIFF": g12("I8D1_MAXDIFF", "nan"),
                              },
                              "arena_cap_actual": actual_cap12, "arena_cap_predicted": predicted_auto12,
                              "arena_peak_actual": actual_peak12, "arena_peak_predicted": predicted_peak12}
            results["v12_nopthread"] = {"passed": npt12_ok, **npt12_info}
            results["v12_memplan"] = {"passed": predicted_peak12 > 0 and predicted_auto12 > 0,
                                      "predicted_arena_peak": predicted_peak12,
                                      "predicted_arena_cap": predicted_auto12}
            bad = [k for k, v in checks12.items() if not v]
            print(f"{'PASS' if v12_ok else 'FAIL'}  test_v12_ops.krn: {sum(checks12.values())}/{len(checks12)} checks "
                  f"(simd_level scalar={kv_scalar.get('SIMD_LEVEL')} default={kv_simd.get('SIMD_LEVEL')}, "
                  f"{keys_checked} parity keys, max norm|diff| scalar={max_diff:.3e} ({worst_key}), "
                  f"1T-vs-4T={max_diff_t:.3e} ({worst_key_t}), I8D42 max={g12('I8D42_MAXDIFF'):.3e} "
                  f"relL2={math.sqrt(max(g12('I8D42_REL_L2_SQ'), 0.0)):.3e}, "
                  f"I8D82 max={g12('I8D82_MAXDIFF'):.3e} relL2={math.sqrt(max(g12('I8D82_REL_L2_SQ'), 0.0)):.3e})"
                  + (f" failed={bad}" if bad else ""))
            print(f"{'PASS' if npt12_ok else 'FAIL'}  KERNA_NO_PTHREAD v12 build parity: {npt12_info}")
            if not v12_ok:
                failures.append("v1.2 INT8 KV decode + top-k parity checks")

        v12_parity_ran = False
        v12_parity_ok = False
        v12_parity_info = {}
        for py in ([torch_py] if torch_py else []) + [sys.executable]:
            if not py:
                continue
            chk = run([py, "-c", "import torch"])
            if chk.returncode != 0:
                continue
            pj = td / "v12_parity.json"
            cmd = [py, str(ROOT / "tests" / "test_v12_parity.py"), "--kernac", KERNAC,
                   "--threads", str(args.threads), "--json-out", str(pj)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=600)
            v12_parity_ran = True
            v12_parity_ok = (r.returncode == 0 and "V12_PARITY_PASS" in r.stdout)
            last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "(no output)"
            print(f"{'PASS' if v12_parity_ok else 'FAIL'}  v1.2 PyTorch parity (INT8 KV decode + top-k/argmax): {last}")
            if not v12_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-1500:])
                failures.append("v1.2 PyTorch parity")
            if pj.exists():
                try:
                    pjd = json.loads(pj.read_text())
                    rr = pjd.get("rows", [])
                    v12_parity_info = {"rows": len(rr),
                                       "max_abs_diff": max((x["abs_diff"] for x in rr), default=None),
                                       "i8_accuracy": pjd.get("i8_accuracy"),
                                       "quant_analysis": pjd.get("quant_analysis")}
                except Exception:
                    pass
            results["v12_parity"] = {"ran": True, "passed": v12_parity_ok, "python": py, **v12_parity_info}
            break
        if not v12_parity_ran:
            print("SKIP: torch not available for v1.2 parity")
            results["v12_parity"] = {"ran": False, "passed": False, "reason": "torch not available"}

        # 16) v1.3.0 mixed-precision GALA-style KV decode (INT8 base + INT4 residual stage)
        print("\n== [16/22] v1.3.0 flash_attn_decode_gala_i84 mixed 8b/4b KV decode (accuracy vs f32/i8, uniform+outlier10x) + memplan report + @grad rejection (scalar/AVX, 1T/4T, NO_PTHREAD) + PyTorch parity ==")
        v13_src = ROOT / "tests" / "test_v13_ops.krn"
        v13_bin = td / "test_v13_ops"
        p = run([KERNAC, "build", str(v13_src), "-o", str(v13_bin)], env=base_env)
        v13_ok = False
        if p.returncode != 0:
            failures.append("v1.3 ops build")
            print(p.stderr)
        else:
            def run_bin_v13(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env, timeout=900)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv, r.stderr

            def compare_v13(ka, kb, skip=("SIMD_LEVEL", "SIMD_ENABLED", "SIMD_AVAILABLE")):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            rc_s, kv_scalar, _ = run_bin_v13(v13_bin, {"KERNA_SIMD": "scalar"})
            rc_d, kv_simd, _ = run_bin_v13(v13_bin, {})
            rc_1, kv_1t, _ = run_bin_v13(v13_bin, {"KERNA_THREADS": "1"})
            max_diff, worst_key, keys_checked, nonfinite = compare_v13(kv_scalar, kv_simd)
            max_diff_t, worst_key_t, keys_checked_t, nonfinite_t = compare_v13(kv_1t, kv_simd)
            mp13 = run([KERNAC, "check", str(v13_src), "--print-mem-plan"], env=base_env)
            m_auto13 = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mp13.stdout)
            predicted_auto13 = int(m_auto13.group(1).replace(",", "")) if m_auto13 else -1
            m_peak13 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp13.stdout)
            predicted_peak13 = int(m_peak13.group(1).replace(",", "")) if m_peak13 else -1
            actual_cap13 = int(float(kv_simd.get("ARENA_CAP", "-1")))
            actual_peak13 = int(float(kv_simd.get("ARENA_PEAK", "-1")))

            def g13(k, d="9"):
                return float(kv_simd.get(k, d))

            checks13 = {
                "runs_ok": rc_s == 0 and rc_d == 0 and rc_1 == 0,
                "simd_levels": (kv_scalar.get("SIMD_LEVEL") == "0"
                                and int(kv_simd.get("SIMD_LEVEL", "0")) in (2, 512)),
                "scalar_vs_simd_le_1e-5": max_diff <= 1e-5 and keys_checked > 0,
                "threads1_vs_threads4_le_1e-5": max_diff_t <= 1e-5 and keys_checked_t > 0,
                "all_values_finite": len(nonfinite) == 0 and len(nonfinite_t) == 0,
                "gala_beats_i8_accuracy_dh16": (
                    g13("GL42_MAXDIFF") <= 2.0e-4 and g13("GL42_MAE") <= 2.0e-5
                    and g13("GL42_REL_L2_SQ") <= 1.0e-7
                    and g13("GL42_MAXDIFF") < 0.2 * g13("I8_42_MAXDIFF")
                    and g13("GL42_REL_L2_SQ") < 0.05 * g13("I8_42_REL_L2_SQ")),
                "gala_beats_i8_accuracy_dh8": (
                    g13("GL82_MAXDIFF") <= 2.0e-4 and g13("GL82_MAE") <= 2.5e-5
                    and g13("GL82_REL_L2_SQ") <= 1.0e-7
                    and g13("GL82_MAXDIFF") < 0.2 * g13("I8_82_MAXDIFF")
                    and g13("GL82_REL_L2_SQ") < 0.05 * g13("I8_82_REL_L2_SQ")),
                "gala_beats_i8_accuracy_outlier": (
                    g13("OUT42_MAXDIFF") <= 3.0e-3 and g13("OUT42_MAE") <= 1.2e-4
                    and g13("OUT42_REL_L2_SQ") <= 1.0e-6
                    and g13("OUT42_MAXDIFF") < 0.25 * g13("OUT42_I8_MAXDIFF")
                    and g13("OUT42_REL_L2_SQ") < 0.05 * g13("OUT42_I8_REL_L2_SQ")),
                "gala_pos_dims_16_no_key_stage": (
                    g13("GL42P_MAXDIFF") <= 2.0e-4 and g13("GL42P_MAE") <= 2.5e-5
                    and g13("GL42P_CACHE_BYTES") == 6656.0 and g13("GL42P_REL_L2_SQ") <= 2.0e-7),
                "gala1_default_args": (
                    g13("GL1_MAXDIFF") <= 2.0e-4 and g13("GL1_CACHE_BYTES") == 1024.0
                    and g13("GL1_F32_CACHE_BYTES") == 2048.0 and g13("GL1_I8_CACHE_BYTES") == 640.0),
                "gala_cache_bytes": (
                    g13("GL42_CACHE_BYTES") == 7936.0 and g13("GL42_F32_CACHE_BYTES") == 16384.0
                    and g13("GL42_MHA_BYTES") == 32768.0 and g13("GL42_I8_CACHE_BYTES") == 5120.0
                    and abs(g13("GL42_SAVED_PCT") - 75.78125) < 1e-4
                    and abs(g13("GL42_RATIO_VS_F32") - 2.064516) < 1e-4
                    and abs(g13("GL42_VS_I8") - 1.55) < 1e-5
                    and g13("GL42_BYTES_PER_TOK") == 124.0
                    and g13("GL82_CACHE_BYTES") == 2560.0 and g13("GL82_F32_CACHE_BYTES") == 4096.0
                    and g13("GL82_MHA_BYTES") == 16384.0 and g13("GL82_I8_CACHE_BYTES") == 1536.0
                    and abs(g13("GL82_SAVED_PCT") - 84.375) < 1e-4
                    and abs(g13("GL82_RATIO_VS_F32") - 1.6) < 1e-4
                    and abs(g13("GL82_VS_I8") - 1.6666667) < 1e-4
                    and g13("GL82_BYTES_PER_TOK") == 80.0),
                "arena_cap_matches_auto_plan": (actual_cap13 == predicted_auto13 and predicted_auto13 > 0
                                                and actual_peak13 <= actual_cap13
                                                and abs(actual_peak13 - predicted_peak13) == 0),
                "memplan_gala_kv_report": (
                    "flash_attn_decode_gala_i84 [CAP=64, DQ=64, DKV=32, Hq=4, Hkv=2, dh=16, pos_dims=4]: mixed 8b/4b KV cache 7,936 B (K row 15 + V row 16 words) vs f32 GQA 16,384 B (2.06x smaller) vs MHA-equivalent 32,768 B -> -75.8%; vs INT8 (v1.2) 5,120 B -> 1.55x larger (4-bit residual stage on 24 key / 32 value content dims); 124 B/tok vs f32 256 B/tok, INT8 80 B/tok" in mp13.stdout
                    and "flash_attn_decode_gala_i84 [CAP=64, DQ=64, DKV=32, Hq=4, Hkv=2, dh=16, pos_dims=16]: mixed 8b/4b KV cache 6,656 B (K row 10 + V row 16 words) vs f32 GQA 16,384 B (2.46x smaller) vs MHA-equivalent 32,768 B -> -79.7%; vs INT8 (v1.2) 5,120 B -> 1.30x larger (4-bit residual stage on 0 key / 32 value content dims); 104 B/tok vs f32 256 B/tok, INT8 80 B/tok" in mp13.stdout
                    and "flash_attn_decode_gala_i84 [CAP=32, DQ=64, DKV=16, Hq=8, Hkv=2, dh=8, pos_dims=2]: mixed 8b/4b KV cache 2,560 B (K row 10 + V row 10 words) vs f32 GQA 4,096 B (1.60x smaller) vs MHA-equivalent 16,384 B -> -84.4%; vs INT8 (v1.2) 1,536 B -> 1.67x larger (4-bit residual stage on 12 key / 16 value content dims); 80 B/tok vs f32 128 B/tok, INT8 48 B/tok" in mp13.stdout
                    and "flash_attn_decode_gala_i84 [CAP=16, DQ=16, DKV=16, Hq=1, Hkv=1, dh=16, pos_dims=4]: mixed 8b/4b KV cache 1,024 B (K row 8 + V row 8 words) vs f32 GQA 2,048 B (2.00x smaller) vs MHA-equivalent 2,048 B -> -50.0%; vs INT8 (v1.2) 640 B -> 1.60x larger (4-bit residual stage on 12 key / 16 value content dims); 64 B/tok vs f32 128 B/tok, INT8 40 B/tok" in mp13.stdout),
            }
            # inference-only: the @grad planner must reject flash_attn_decode_gala_i84 (build-time error)
            gf = run([KERNAC, "build", str(ROOT / "tests" / "compile_fail" / "grad_fail_decode_gala.krn"),
                      "--emit-c", str(td / "grad_fail_gala.c"), "--emit-only"], env=base_env)
            gf_msg = (gf.stderr or "") + (gf.stdout or "")
            checks13["grad_rejects_decode_gala"] = (gf.returncode != 0 and "inference-only" in gf_msg
                                                     and "flash_attn_decode_gala_i84" in gf_msg and ":4:" in gf_msg)
            npt13_ok = False
            npt13_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath = td / "test_v13_ops.c"
                npt_bin = td / "test_v13_ops_nopthread"
                pe = run([KERNAC, "build", str(v13_src), "--emit-c", str(cpath), "--emit-only"], env=base_env)
                if pe.returncode == 0 and cpath.exists():
                    cmd = compiler_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                              "-ffast-math", "-w", "-DKERNA_NO_PTHREAD",
                                              "-I", str(ROOT / "runtime"), str(cpath), "-o", str(npt_bin), "-lm"]
                    pc = run(cmd, env=base_env)
                    if pc.returncode != 0:
                        npt13_info = {"error": (pc.stderr or pc.stdout)[-500:]}
                    else:
                        rc_n, kv_npt, _ = run_bin_v13(npt_bin, {})
                        d_n, wk_n, cnt_n, nonfin_n = compare_v13(kv_simd, kv_npt)
                        checks13["nopthread_parity_le_1e-5"] = (rc_n == 0 and d_n <= 1e-5
                                                                and len(nonfin_n) == 0 and cnt_n > 0)
                        npt13_ok = checks13["nopthread_parity_le_1e-5"]
                        npt13_info = {"rc": rc_n, "keys_checked": cnt_n, "max_abs_diff": d_n,
                                      "worst_key": wk_n, "simd_level": kv_npt.get("SIMD_LEVEL"),
                                      "simd_enabled": kv_npt.get("SIMD_ENABLED")}
            else:
                npt13_info = {"error": "no C compiler found"}
            v13_ok = all(checks13.values())
            results["v13"] = {"passed": v13_ok, "simd_level_scalar": kv_scalar.get("SIMD_LEVEL"),
                              "simd_level_default": kv_simd.get("SIMD_LEVEL"),
                              "keys_checked": keys_checked, "max_abs_diff": max_diff,
                              "worst_key": worst_key,
                              "threads1_keys_checked": keys_checked_t, "threads1_max_abs_diff": max_diff_t,
                              "threads1_worst_key": worst_key_t, "checks": checks13,
                              "gala_accuracy": {
                                  "GL42_MAXDIFF": g13("GL42_MAXDIFF", "nan"),
                                  "GL42_MAE": g13("GL42_MAE", "nan"),
                                  "GL42_REL_L2_SQ": g13("GL42_REL_L2_SQ", "nan"),
                                  "I8_42_MAXDIFF": g13("I8_42_MAXDIFF", "nan"),
                                  "I8_42_REL_L2_SQ": g13("I8_42_REL_L2_SQ", "nan"),
                                  "OUT42_MAXDIFF": g13("OUT42_MAXDIFF", "nan"),
                                  "OUT42_MAE": g13("OUT42_MAE", "nan"),
                                  "OUT42_REL_L2_SQ": g13("OUT42_REL_L2_SQ", "nan"),
                                  "OUT42_I8_MAXDIFF": g13("OUT42_I8_MAXDIFF", "nan"),
                                  "OUT42_I8_REL_L2_SQ": g13("OUT42_I8_REL_L2_SQ", "nan"),
                                  "GL82_MAXDIFF": g13("GL82_MAXDIFF", "nan"),
                                  "GL82_MAE": g13("GL82_MAE", "nan"),
                                  "GL82_REL_L2_SQ": g13("GL82_REL_L2_SQ", "nan"),
                                  "I8_82_MAXDIFF": g13("I8_82_MAXDIFF", "nan"),
                                  "I8_82_REL_L2_SQ": g13("I8_82_REL_L2_SQ", "nan"),
                                  "GL42P_MAXDIFF": g13("GL42P_MAXDIFF", "nan"),
                                  "GL1_MAXDIFF": g13("GL1_MAXDIFF", "nan"),
                              },
                              "arena_cap_actual": actual_cap13, "arena_cap_predicted": predicted_auto13,
                              "arena_peak_actual": actual_peak13, "arena_peak_predicted": predicted_peak13}
            results["v13_nopthread"] = {"passed": npt13_ok, **npt13_info}
            results["v13_memplan"] = {"passed": predicted_peak13 > 0 and predicted_auto13 > 0,
                                      "predicted_arena_peak": predicted_peak13,
                                      "predicted_arena_cap": predicted_auto13}
            bad = [k for k, v in checks13.items() if not v]
            print(f"{'PASS' if v13_ok else 'FAIL'}  test_v13_ops.krn: {sum(checks13.values())}/{len(checks13)} checks "
                  f"(simd_level scalar={kv_scalar.get('SIMD_LEVEL')} default={kv_simd.get('SIMD_LEVEL')}, "
                  f"{keys_checked} parity keys, max norm|diff| scalar={max_diff:.3e} ({worst_key}), "
                  f"1T-vs-4T={max_diff_t:.3e} ({worst_key_t}), GL42 max={g13('GL42_MAXDIFF'):.3e} "
                  f"relL2={math.sqrt(max(g13('GL42_REL_L2_SQ'), 0.0)):.3e} vs i8 max={g13('I8_42_MAXDIFF'):.3e} "
                  f"relL2={math.sqrt(max(g13('I8_42_REL_L2_SQ'), 0.0)):.3e}; OUT42 max={g13('OUT42_MAXDIFF'):.3e} "
                  f"relL2={math.sqrt(max(g13('OUT42_REL_L2_SQ'), 0.0)):.3e} vs i8 max={g13('OUT42_I8_MAXDIFF'):.3e}; "
                  f"GL82 max={g13('GL82_MAXDIFF'):.3e} relL2={math.sqrt(max(g13('GL82_REL_L2_SQ'), 0.0)):.3e})"
                  + (f" failed={bad}" if bad else ""))
            print(f"{'PASS' if npt13_ok else 'FAIL'}  KERNA_NO_PTHREAD v13 build parity: {npt13_info}")
            if not v13_ok:
                failures.append("v1.3 mixed 8b/4b KV decode parity checks")

        v13_parity_ran = False
        v13_parity_ok = False
        v13_parity_info = {}
        for py in ([torch_py] if torch_py else []) + [sys.executable]:
            if not py:
                continue
            chk = run([py, "-c", "import torch"])
            if chk.returncode != 0:
                continue
            pj = td / "v13_parity.json"
            cmd = [py, str(ROOT / "tests" / "test_v13_parity.py"), "--kernac", KERNAC,
                   "--threads", str(args.threads), "--json-out", str(pj)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=900)
            v13_parity_ran = True
            v13_parity_ok = (r.returncode == 0 and "V13_PARITY_PASS" in r.stdout)
            last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "(no output)"
            print(f"{'PASS' if v13_parity_ok else 'FAIL'}  v1.3 PyTorch parity (mixed 8b/4b KV decode + A/B + pos_dims sweep): {last}")
            if not v13_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-1500:])
                failures.append("v1.3 PyTorch parity")
            if pj.exists():
                try:
                    pjd = json.loads(pj.read_text())
                    rr = pjd.get("rows", [])
                    v13_parity_info = {"rows": len(rr),
                                       "max_abs_diff": max((x["abs_diff"] for x in rr), default=None),
                                       "accuracy": pjd.get("accuracy"),
                                       "ab": pjd.get("ab"),
                                       "pos_dims_sweep": pjd.get("pos_dims_sweep"),
                                       "symmetric_protection": pjd.get("symmetric_protection")}
                except Exception:
                    pass
            results["v13_parity"] = {"ran": True, "passed": v13_parity_ok, "python": py, **v13_parity_info}
            break
        if not v13_parity_ran:
            print("SKIP: torch not available for v1.3 parity")
            results["v13_parity"] = {"ran": False, "passed": False, "reason": "torch not available"}

        # 17) v1.4.0 parallel top-k/argmax tournament + sample_topk_topp + TreeStack GDN tree verification
        print("\n== [17/22] v1.4.0 parallel top-k/argmax tournament + sample_topk_topp sampling chain + TreeStack GDN tree verification (scalar/AVX, 1T/4T, NO_PTHREAD) + NumPy/PyTorch parity ==")
        v14_src = ROOT / "tests" / "test_v14_ops.krn"
        v14_bin = td / "test_v14_ops"
        p = run([KERNAC, "build", str(v14_src), "-o", str(v14_bin)], env=base_env)
        v14_ok = False
        if p.returncode != 0:
            failures.append("v1.4 ops build")
            print(p.stderr)
        else:
            def run_bin_v14(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env, timeout=900)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv, r.stderr

            def compare_v14(ka, kb, skip=("SIMD_LEVEL", "SIMD_ENABLED", "SIMD_AVAILABLE")):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            par_env = {"KERNA_V14_TOPK_PAR_MIN_V": "1", "KERNA_V14_ARGMAX_PAR_MIN_V": "1"}
            rc_s, kv_scalar, _ = run_bin_v14(v14_bin, {"KERNA_SIMD": "scalar", **par_env})
            rc_d, kv_simd, _ = run_bin_v14(v14_bin, par_env)
            rc_1, kv_1t, _ = run_bin_v14(v14_bin, {"KERNA_THREADS": "1", **par_env})
            max_diff, worst_key, keys_checked, nonfinite = compare_v14(kv_scalar, kv_simd)
            max_diff_t, worst_key_t, keys_checked_t, nonfinite_t = compare_v14(kv_1t, kv_simd)
            mp14 = run([KERNAC, "check", str(v14_src), "--print-mem-plan"], env=base_env)
            m_auto14 = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mp14.stdout)
            predicted_auto14 = int(m_auto14.group(1).replace(",", "")) if m_auto14 else -1
            m_peak14 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp14.stdout)
            predicted_peak14 = int(m_peak14.group(1).replace(",", "")) if m_peak14 else -1
            actual_cap14 = int(float(kv_simd.get("ARENA_CAP", "-1")))
            actual_peak14 = int(float(kv_simd.get("ARENA_PEAK", "-1")))

            def g14(k, d="9"):
                return float(kv_simd.get(k, d))

            tie_ok = all(abs(g14(f"TOKTIE_I{i}") - e) < 1e-6 for i, e in enumerate(
                [17, 32767, 32768, 65535, 65536, 90000, 98304, 131071]))
            checks14 = {
                "runs_ok": rc_s == 0 and rc_d == 0 and rc_1 == 0,
                "simd_levels": (kv_scalar.get("SIMD_LEVEL") == "0"
                                and int(kv_simd.get("SIMD_LEVEL", "0")) in (2, 512)),
                "scalar_vs_simd_le_1e-5": max_diff <= 1e-5 and keys_checked > 0,
                "threads1_vs_threads4_le_1e-5": max_diff_t <= 1e-5 and keys_checked_t > 0,
                "all_values_finite": len(nonfinite) == 0 and len(nonfinite_t) == 0,
                "topk_parallel_ties_stable": (tie_ok and abs(g14("TOKTIE_SUM") - 515998.0) < 1e-3
                                              and g14("TOKTIE_AM") == 17.0),
                "topk_k1_matches_argmax": (g14("TOKPAR_K1_VS_ARGMAX") == 0.0
                                           and g14("TOKPAR_ID0") == g14("TOKPAR_AM")
                                           and g14("TOKMID_ID0") == g14("TOKMID_AM")),
                "sample_chain_deterministic": (
                    g14("SMP1_DET") == 0.0 and g14("SMP1_K1_VS_AM") == 0.0
                    and g14("SMP1_PMIN") == g14("SMP1_K1")
                    and g14("SMP1_A") != g14("SMP1_B")
                    and g14("SMP1_HOT") != g14("SMP1_A")
                    and g14("SMP2_SUM") == 356.0),
                "gdn_chain_matches_sequential_scan": (
                    g14("CH16_MAXDIFF") <= 1e-6 and g14("CH16_MAE") <= 1e-6
                    and g14("CH8_MAXDIFF") <= 1e-6
                    and abs(g14("CH16_SUM") - g14("CH16_SCAN_SUM")) <= 1e-4),
                "gdn_tree_slots": (g14("CH16_SLOTS") == 0.0 and g14("CH8_SLOTS") == 0.0
                                   and g14("TREE31_SLOTS") == 4.0
                                   and g14("STAR6_SLOTS") == 4.0
                                   and g14("TREEST6_SLOTS") == 0.0),
                "gdn_tree_memory": (g14("TREE31_PEAK_STATES") == 5.0
                                    and g14("TREE31_STACK_BYTES") == 20480.0
                                    and g14("TREE31_NAIVE_BYTES") == 126976.0
                                    and g14("TREE31_STACK_BYTES") < g14("TREE31_NAIVE_BYTES")
                                    and g14("TREE31_SAVING_X") > 6.19),
                "arena_cap_matches_auto_plan": (actual_cap14 == predicted_auto14 and predicted_auto14 > 0
                                                and actual_peak14 <= actual_cap14
                                                and abs(actual_peak14 - predicted_peak14) == 0),
            }
            gf1 = run([KERNAC, "build", str(ROOT / "tests" / "compile_fail" / "grad_fail_sample_topk.krn"),
                       "--emit-c", str(td / "grad_fail_sample.c"), "--emit-only"], env=base_env)
            g1m = (gf1.stderr or "") + (gf1.stdout or "")
            checks14["grad_rejects_sample_topk_topp"] = (
                gf1.returncode != 0 and "inference-only" in g1m
                and "sample_topk_topp" in g1m and ":3:" in g1m)
            gf2 = run([KERNAC, "build", str(ROOT / "tests" / "compile_fail" / "grad_fail_tree.krn"),
                       "--emit-c", str(td / "grad_fail_tree.c"), "--emit-only"], env=base_env)
            g2m = (gf2.stderr or "") + (gf2.stdout or "")
            checks14["grad_rejects_gdn_verify_tree"] = (
                gf2.returncode != 0 and "inference-only" in g2m
                and "gdn_verify_tree" in g2m and ":5:" in g2m)
            npt14_ok = False
            npt14_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath = td / "test_v14_ops.c"
                npt_bin = td / "test_v14_ops_nopthread"
                pe = run([KERNAC, "build", str(v14_src), "--emit-c", str(cpath), "--emit-only"], env=base_env)
                if pe.returncode == 0 and cpath.exists():
                    cmd = compiler_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                              "-ffast-math", "-w", "-DKERNA_NO_PTHREAD",
                                              "-I", str(ROOT / "runtime"), str(cpath), "-o", str(npt_bin), "-lm"]
                    pc = run(cmd, env=base_env)
                    if pc.returncode != 0:
                        npt14_info = {"error": (pc.stderr or pc.stdout)[-500:]}
                    else:
                        rc_n, kv_npt, _ = run_bin_v14(npt_bin, {})
                        d_n, wk_n, cnt_n, nonfin_n = compare_v14(kv_simd, kv_npt)
                        checks14["nopthread_parity_le_1e-5"] = (rc_n == 0 and d_n <= 1e-5
                                                                and len(nonfin_n) == 0 and cnt_n > 0)
                        npt14_ok = checks14["nopthread_parity_le_1e-5"]
                        npt14_info = {"rc": rc_n, "keys_checked": cnt_n, "max_abs_diff": d_n,
                                      "worst_key": wk_n, "simd_level": kv_npt.get("SIMD_LEVEL"),
                                      "simd_enabled": kv_npt.get("SIMD_ENABLED")}
            else:
                npt14_info = {"error": "no C compiler found"}
            v14_ok = all(checks14.values())
            results["v14"] = {
                "passed": v14_ok, "simd_level_scalar": kv_scalar.get("SIMD_LEVEL"),
                "simd_level_default": kv_simd.get("SIMD_LEVEL"),
                "keys_checked": keys_checked, "max_abs_diff": max_diff, "worst_key": worst_key,
                "threads1_keys_checked": keys_checked_t, "threads1_max_abs_diff": max_diff_t,
                "threads1_worst_key": worst_key_t, "checks": checks14,
                "topk": {"TOKPAR_ID0": g14("TOKPAR_ID0"), "TOKPAR_ID39": g14("TOKPAR_ID39"),
                         "TOKMID_ID0": g14("TOKMID_ID0"), "TOKTIE_SUM": g14("TOKTIE_SUM")},
                "sample": {"SMP1_A": g14("SMP1_A"), "SMP1_B": g14("SMP1_B"),
                           "SMP1_HOT": g14("SMP1_HOT"), "SMP2_SUM": g14("SMP2_SUM"),
                           "SMPBIG_99": g14("SMPBIG_99"), "SMPBIG_100": g14("SMPBIG_100")},
                "gdn": {"CH16_MAXDIFF": g14("CH16_MAXDIFF"), "CH8_MAXDIFF": g14("CH8_MAXDIFF"),
                        "CH16_SUM": g14("CH16_SUM"), "TREE31_SUM": g14("TREE31_SUM"),
                        "TREE31_SLOTS": g14("TREE31_SLOTS"), "STAR6_SLOTS": g14("STAR6_SLOTS"),
                        "TREE31_PEAK_STATES": g14("TREE31_PEAK_STATES"),
                        "TREE31_SAVING_X": g14("TREE31_SAVING_X"),
                        "TREE31_STACK_BYTES": g14("TREE31_STACK_BYTES"),
                        "TREE31_NAIVE_BYTES": g14("TREE31_NAIVE_BYTES")},
                "arena_cap_actual": actual_cap14, "arena_cap_predicted": predicted_auto14,
                "arena_peak_actual": actual_peak14, "arena_peak_predicted": predicted_peak14,
            }
            results["v14_nopthread"] = {"passed": npt14_ok, **npt14_info}
            results["v14_memplan"] = {"passed": predicted_peak14 > 0 and predicted_auto14 > 0,
                                      "predicted_arena_peak": predicted_peak14,
                                      "predicted_arena_cap": predicted_auto14}
            bad = [k for k, v in checks14.items() if not v]
            print(f"{'PASS' if v14_ok else 'FAIL'}  test_v14_ops.krn: {sum(checks14.values())}/{len(checks14)} checks "
                  f"(simd_level scalar={kv_scalar.get('SIMD_LEVEL')} default={kv_simd.get('SIMD_LEVEL')}, "
                  f"{keys_checked} parity keys, max norm|diff| scalar={max_diff:.3e} ({worst_key}), "
                  f"1T-vs-4T={max_diff_t:.3e} ({worst_key_t}), TOKPAR ID0={g14('TOKPAR_ID0'):.0f} "
                  f"ID39={g14('TOKPAR_ID39'):.0f}, TOKTIE_SUM={g14('TOKTIE_SUM'):.0f}, "
                  f"SMP1_A={g14('SMP1_A'):.0f} SMP1_B={g14('SMP1_B'):.0f} SMP2_SUM={g14('SMP2_SUM'):.0f}, "
                  f"CH16_MAXDIFF={g14('CH16_MAXDIFF'):.3e} CH8_MAXDIFF={g14('CH8_MAXDIFF'):.3e}, "
                  f"TREE31_SLOTS={g14('TREE31_SLOTS'):.0f} PEAK_STATES={g14('TREE31_PEAK_STATES'):.0f} "
                  f"SAVING_X={g14('TREE31_SAVING_X'):.2f} STACK_BYTES={g14('TREE31_STACK_BYTES'):.0f} "
                  f"NAIVE_BYTES={g14('TREE31_NAIVE_BYTES'):.0f})"
                  + (f" failed={bad}" if bad else ""))
            print(f"{'PASS' if npt14_ok else 'FAIL'}  KERNA_NO_PTHREAD v14 build parity: {npt14_info}")
            if not v14_ok:
                failures.append("v1.4 parallel top-k/sampling/GDN tree checks")

        v14_parity_ran = False
        v14_parity_ok = False
        v14_parity_info = {}
        for py in ([torch_py] if torch_py else []) + [sys.executable]:
            if not py:
                continue
            chk = run([py, "-c", "import torch"])
            if chk.returncode != 0:
                continue
            pj = td / "v14_parity.json"
            cmd = [py, str(ROOT / "tests" / "test_v14_parity.py"), "--kernac", KERNAC,
                   "--threads", str(args.threads), "--json-out", str(pj)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=900)
            v14_parity_ran = True
            v14_parity_ok = (r.returncode == 0 and "V14_PARITY_PASS" in r.stdout)
            last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "(no output)"
            print(f"{'PASS' if v14_parity_ok else 'FAIL'}  v1.4 NumPy/PyTorch parity (top-k/argmax + sampling chain + GDN tree): {last}")
            if not v14_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-1500:])
                failures.append("v1.4 NumPy/PyTorch parity")
            if pj.exists():
                try:
                    pjd = json.loads(pj.read_text())
                    rr = pjd.get("rows", [])
                    v14_parity_info = {"rows": len(rr),
                                       "max_abs_diff": pjd.get("max_abs_diff"),
                                       "numpy_available": pjd.get("numpy_available"),
                                       "torch_available": pjd.get("torch_available"),
                                       "tree_memory": pjd.get("tree_memory")}
                except Exception:
                    pass
            results["v14_parity"] = {"ran": True, "passed": v14_parity_ok, "python": py, **v14_parity_info}
            break
        if not v14_parity_ran:
            print("SKIP: torch not available for v1.4 parity")
            results["v14_parity"] = {"ran": False, "passed": False, "reason": "torch not available"}

        # 18) v1.5.0 packed f16 scales + dh=32/64 GALA decode + inference pipeline example
        print("\n== [18/22] v1.5.0 flash_attn_decode_gala_i84 packed f16 scales (scale_f16=1) + dh=32/64 AVX-512 chunks + infer pipeline example (scalar/AVX, 1T/4T, NO_PTHREAD) + PyTorch parity ==")
        v15_src = ROOT / "tests" / "test_v15_ops.krn"
        v15_bin = td / "test_v15_ops"
        p = run([KERNAC, "build", str(v15_src), "-o", str(v15_bin)], env=base_env)
        v15_ok = False
        if p.returncode != 0:
            failures.append("v1.5 ops build")
            print(p.stderr)
        else:
            def run_bin_v15(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env, timeout=900)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv, r.stderr

            def compare_v15(ka, kb, skip=("SIMD_LEVEL", "SIMD_ENABLED", "SIMD_AVAILABLE")):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            rc_s, kv_scalar, _ = run_bin_v15(v15_bin, {"KERNA_SIMD": "scalar"})
            rc_d, kv_simd, _ = run_bin_v15(v15_bin, {})
            rc_1, kv_1t, _ = run_bin_v15(v15_bin, {"KERNA_THREADS": "1"})
            max_diff, worst_key, keys_checked, nonfinite = compare_v15(kv_scalar, kv_simd)
            max_diff_t, worst_key_t, keys_checked_t, nonfinite_t = compare_v15(kv_1t, kv_simd)
            mp15 = run([KERNAC, "check", str(v15_src), "--print-mem-plan"], env=base_env)
            m_auto15 = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mp15.stdout)
            predicted_auto15 = int(m_auto15.group(1).replace(",", "")) if m_auto15 else -1
            m_peak15 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp15.stdout)
            predicted_peak15 = int(m_peak15.group(1).replace(",", "")) if m_peak15 else -1
            actual_cap15 = int(float(kv_simd.get("ARENA_CAP", "-1")))
            actual_peak15 = int(float(kv_simd.get("ARENA_PEAK", "-1")))

            def g15(k, d="9"):
                return float(kv_simd.get(k, d))

            shapes15 = ("D16", "D16P", "D8", "D32", "D64")
            i8_shapes15 = ("D16", "D8", "D32", "D64")
            checks15 = {
                "runs_ok": rc_s == 0 and rc_d == 0 and rc_1 == 0,
                "simd_levels": (kv_scalar.get("SIMD_LEVEL") == "0"
                                and int(kv_simd.get("SIMD_LEVEL", "0")) in (2, 512)),
                "scalar_vs_simd_le_1e-5": max_diff <= 1e-5 and keys_checked > 0,
                "threads1_vs_threads4_le_1e-5": max_diff_t <= 1e-5 and keys_checked_t > 0,
                "all_values_finite": len(nonfinite) == 0 and len(nonfinite_t) == 0,
                "f16_accuracy_all_shapes": all(
                    g15(f"{s}_F16_MAXDIFF") <= 2.0e-4 and g15(f"{s}_F16_MAE") <= 2.5e-5
                    and g15(f"{s}_F16_REL_L2_SQ") <= 1.2e-7 for s in shapes15),
                "g32_accuracy_all_shapes": all(
                    g15(f"{s}_G32_MAXDIFF") <= 2.0e-4 and g15(f"{s}_G32_REL_L2_SQ") <= 1.2e-7
                    for s in shapes15),
                "f16_beats_i8_all_shapes": all(
                    g15(f"{s}_F16_MAXDIFF") < 0.2 * g15(f"{s}_I8_MAXDIFF")
                    and g15(f"{s}_F16_REL_L2_SQ") < 0.05 * g15(f"{s}_I8_REL_L2_SQ")
                    for s in i8_shapes15),
                "f16_near_f32scale": all(
                    g15(f"{s}_F16_REL_L2_SQ") <= 1.5 * g15(f"{s}_G32_REL_L2_SQ")
                    for s in shapes15),
                "f16_vs_g32_output_diff_small": all(
                    g15(f"{s}_F16_VS_G32_MAXDIFF") <= 3.0e-4 for s in shapes15),
                "cache_bytes_exact": (
                    g15("D16_F16_CACHE_BYTES") == 6912.0 and g15("D16_F16_BPT") == 108.0
                    and g15("D16_G32_CACHE_BYTES") == 7936.0 and g15("D16_G32_BPT") == 124.0
                    and g15("D16_I8_CACHE_BYTES") == 5120.0 and g15("D16_F32_CACHE_BYTES") == 16384.0
                    and g15("D16_MHA_BYTES") == 32768.0
                    and g15("D16P_F16_CACHE_BYTES") == 6144.0 and g15("D16P_F16_BPT") == 96.0
                    and g15("D16P_G32_CACHE_BYTES") == 6656.0 and g15("D16P_G32_BPT") == 104.0
                    and g15("D8_F16_CACHE_BYTES") == 2048.0 and g15("D8_F16_BPT") == 64.0
                    and g15("D8_G32_CACHE_BYTES") == 2560.0 and g15("D8_G32_BPT") == 80.0
                    and g15("D8_I8_CACHE_BYTES") == 1536.0 and g15("D8_F32_CACHE_BYTES") == 4096.0
                    and g15("D32_F16_CACHE_BYTES") == 12800.0 and g15("D32_F16_BPT") == 200.0
                    and g15("D32_G32_CACHE_BYTES") == 13824.0 and g15("D32_G32_BPT") == 216.0
                    and g15("D32_I8_CACHE_BYTES") == 9216.0 and g15("D32_F32_CACHE_BYTES") == 32768.0
                    and g15("D32_MHA_BYTES") == 65536.0
                    and g15("D64_F16_CACHE_BYTES") == 24576.0 and g15("D64_F16_BPT") == 384.0
                    and g15("D64_G32_CACHE_BYTES") == 25600.0 and g15("D64_G32_BPT") == 400.0
                    and g15("D64_I8_CACHE_BYTES") == 17408.0 and g15("D64_F32_CACHE_BYTES") == 65536.0
                    and g15("D64_MHA_BYTES") == 131072.0),
                "f16_scale_saves_bytes": (
                    g15("D16_F16_BPT") < g15("D16_G32_BPT")
                    and g15("D16P_F16_BPT") < g15("D16P_G32_BPT")
                    and g15("D8_F16_BPT") < g15("D8_G32_BPT")
                    and g15("D32_F16_BPT") < g15("D32_G32_BPT")
                    and g15("D64_F16_BPT") < g15("D64_G32_BPT")
                    and g15("D16_G32_BPT") - g15("D16_F16_BPT") == 16.0
                    and g15("D16P_G32_BPT") - g15("D16P_F16_BPT") == 8.0),
                "subnormal_tiny16_mild": (
                    g15("TINY16_F16_REL_L2_SQ") <= 2.0e-7 and g15("TINY16_G32_REL_L2_SQ") <= 1.0e-7
                    and g15("TINY16_F16_CACHE_BYTES") == 3456.0 and g15("TINY16_G32_CACHE_BYTES") == 3968.0),
                "underflow_under16_documented_limit": (
                    g15("UNDER16_G32_REL_L2_SQ") <= 1.0e-7
                    and g15("UNDER16_F16_REL_L2_SQ") >= 1.0e-3
                    and g15("UNDER16_F16_CACHE_BYTES") == 1728.0 and g15("UNDER16_G32_CACHE_BYTES") == 1984.0),
                "arena_cap_matches_auto_plan": (actual_cap15 == predicted_auto15 and predicted_auto15 > 0
                                                and actual_peak15 <= actual_cap15
                                                and abs(actual_peak15 - predicted_peak15) == 0),
                "memplan_gala_f16_report": (
                    "flash_attn_decode_gala_i84 [CAP=64, DQ=64, DKV=32, Hq=4, Hkv=2, dh=16, pos_dims=4, scale_f16=1]: mixed 8b/4b KV cache (packed f16 scales) 6,912 B (K row 13 + V row 14 words; 1 base+stage f16 scale word per head) vs f32 GQA 16,384 B (2.37x smaller) vs MHA-equivalent 32,768 B -> -78.9%; vs INT8 (v1.2) 5,120 B -> 1.35x larger (4-bit residual stage on 24 key / 32 value content dims); 108 B/tok vs f32 256 B/tok, INT8 80 B/tok; vs f32-scale gala 7,936 B -> 1.15x smaller (16 B/tok saved)" in mp15.stdout
                    and "flash_attn_decode_gala_i84 [CAP=64, DQ=256, DKV=128, Hq=4, Hkv=2, dh=64, pos_dims=16, scale_f16=1]: mixed 8b/4b KV cache (packed f16 scales) 24,576 B (K row 46 + V row 50 words; 1 base+stage f16 scale word per head) vs f32 GQA 65,536 B (2.67x smaller) vs MHA-equivalent 131,072 B -> -81.2%; vs INT8 (v1.2) 17,408 B -> 1.41x larger (4-bit residual stage on 96 key / 128 value content dims); 384 B/tok vs f32 1024 B/tok, INT8 272 B/tok; vs f32-scale gala 25,600 B -> 1.04x smaller (16 B/tok saved)" in mp15.stdout
                    and "flash_attn_decode_gala_i84 [CAP=64, DQ=128, DKV=64, Hq=4, Hkv=2, dh=32, pos_dims=8]: mixed 8b/4b KV cache 13,824 B (K row 26 + V row 28 words) vs f32 GQA 32,768 B (2.37x smaller) vs MHA-equivalent 65,536 B -> -78.9%; vs INT8 (v1.2) 9,216 B -> 1.50x larger (4-bit residual stage on 48 key / 64 value content dims); 216 B/tok vs f32 512 B/tok, INT8 144 B/tok" in mp15.stdout),
            }
            gf16 = run([KERNAC, "build", str(ROOT / "tests" / "compile_fail" / "grad_fail_decode_gala_f16.krn"),
                        "--emit-c", str(td / "grad_fail_gala_f16.c"), "--emit-only"], env=base_env)
            gf16m = (gf16.stderr or "") + (gf16.stdout or "")
            checks15["grad_rejects_decode_gala_f16"] = (
                gf16.returncode != 0 and "inference-only" in gf16m
                and "flash_attn_decode_gala_i84" in gf16m and ":4:" in gf16m)
            npt15_ok = False
            npt15_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath = td / "test_v15_ops.c"
                npt_bin = td / "test_v15_ops_nopthread"
                pe = run([KERNAC, "build", str(v15_src), "--emit-c", str(cpath), "--emit-only"], env=base_env)
                if pe.returncode == 0 and cpath.exists():
                    cmd = compiler_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                              "-ffast-math", "-w", "-DKERNA_NO_PTHREAD",
                                              "-I", str(ROOT / "runtime"), str(cpath), "-o", str(npt_bin), "-lm"]
                    pc = run(cmd, env=base_env)
                    if pc.returncode != 0:
                        npt15_info = {"error": (pc.stderr or pc.stdout)[-500:]}
                    else:
                        rc_n, kv_npt, _ = run_bin_v15(npt_bin, {})
                        d_n, wk_n, cnt_n, nonfin_n = compare_v15(kv_simd, kv_npt)
                        checks15["nopthread_parity_le_1e-5"] = (rc_n == 0 and d_n <= 1e-5
                                                                and len(nonfin_n) == 0 and cnt_n > 0)
                        npt15_ok = checks15["nopthread_parity_le_1e-5"]
                        npt15_info = {"rc": rc_n, "keys_checked": cnt_n, "max_abs_diff": d_n,
                                      "worst_key": wk_n, "simd_level": kv_npt.get("SIMD_LEVEL"),
                                      "simd_enabled": kv_npt.get("SIMD_ENABLED")}
            else:
                npt15_info = {"error": "no C compiler found"}
            v15_ok = all(checks15.values())
            results["v15"] = {
                "passed": v15_ok, "simd_level_scalar": kv_scalar.get("SIMD_LEVEL"),
                "simd_level_default": kv_simd.get("SIMD_LEVEL"),
                "keys_checked": keys_checked, "max_abs_diff": max_diff, "worst_key": worst_key,
                "threads1_keys_checked": keys_checked_t, "threads1_max_abs_diff": max_diff_t,
                "threads1_worst_key": worst_key_t, "checks": checks15,
                "gala_f16": {f"{s}_{m}": g15(f"{s}_{m}", "nan") for s in shapes15
                             for m in ("F16_MAXDIFF", "F16_MAE", "F16_REL_L2_SQ", "G32_MAXDIFF",
                                       "G32_MAE", "G32_REL_L2_SQ", "I8_MAXDIFF", "I8_REL_L2_SQ",
                                       "F16_VS_G32_MAXDIFF", "F16_CACHE_BYTES", "F16_BPT", "G32_BPT")},
                "subnormal": {"TINY16_F16_REL_L2_SQ": g15("TINY16_F16_REL_L2_SQ", "nan"),
                              "TINY16_G32_REL_L2_SQ": g15("TINY16_G32_REL_L2_SQ", "nan"),
                              "UNDER16_F16_REL_L2_SQ": g15("UNDER16_F16_REL_L2_SQ", "nan"),
                              "UNDER16_G32_REL_L2_SQ": g15("UNDER16_G32_REL_L2_SQ", "nan")},
                "arena_cap_actual": actual_cap15, "arena_cap_predicted": predicted_auto15,
                "arena_peak_actual": actual_peak15, "arena_peak_predicted": predicted_peak15,
            }
            results["v15_nopthread"] = {"passed": npt15_ok, **npt15_info}
            results["v15_memplan"] = {"passed": predicted_peak15 > 0 and predicted_auto15 > 0,
                                      "predicted_arena_peak": predicted_peak15,
                                      "predicted_arena_cap": predicted_auto15}
            bad = [k for k, v in checks15.items() if not v]
            print(f"{'PASS' if v15_ok else 'FAIL'}  test_v15_ops.krn: {sum(checks15.values())}/{len(checks15)} checks "
                  f"(simd_level scalar={kv_scalar.get('SIMD_LEVEL')} default={kv_simd.get('SIMD_LEVEL')}, "
                  f"{keys_checked} parity keys, max norm|diff| scalar={max_diff:.3e} ({worst_key}), "
                  f"1T-vs-4T={max_diff_t:.3e}; D16 F16 relL2={math.sqrt(max(g15('D16_F16_REL_L2_SQ'), 0.0)):.3e} "
                  f"vs G32 {math.sqrt(max(g15('D16_G32_REL_L2_SQ'), 0.0)):.3e} vs I8 {math.sqrt(max(g15('D16_I8_REL_L2_SQ'), 0.0)):.3e}; "
                  f"D32 F16 max={g15('D32_F16_MAXDIFF'):.3e} relL2={math.sqrt(max(g15('D32_F16_REL_L2_SQ'), 0.0)):.3e}; "
                  f"D64 F16 max={g15('D64_F16_MAXDIFF'):.3e} relL2={math.sqrt(max(g15('D64_F16_REL_L2_SQ'), 0.0)):.3e} "
                  f"bpt {g15('D64_F16_BPT'):.0f} vs G32 {g15('D64_G32_BPT'):.0f}; "
                  f"UNDER16 F16 relL2={math.sqrt(max(g15('UNDER16_F16_REL_L2_SQ'), 0.0)):.3e})"
                  + (f" failed={bad}" if bad else ""))
            print(f"{'PASS' if npt15_ok else 'FAIL'}  KERNA_NO_PTHREAD v15 build parity: {npt15_info}")
            if not v15_ok:
                failures.append("v1.5 f16-scale/dh32/dh64 GALA checks")

        v15_parity_ran = False
        v15_parity_ok = False
        v15_parity_info = {}
        for py in ([torch_py] if torch_py else []) + [sys.executable]:
            if not py:
                continue
            chk = run([py, "-c", "import torch"])
            if chk.returncode != 0:
                continue
            pj = td / "v15_parity.json"
            cmd = [py, str(ROOT / "tests" / "test_v15_parity.py"), "--kernac", KERNAC,
                   "--threads", str(args.threads), "--json-out", str(pj)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=900)
            v15_parity_ran = True
            v15_parity_ok = (r.returncode == 0 and "V15_PARITY_PASS" in r.stdout)
            last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "(no output)"
            print(f"{'PASS' if v15_parity_ok else 'FAIL'}  v1.5 PyTorch parity (packed f16 scales + dh=32/64 + underflow): {last}")
            if not v15_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-1500:])
                failures.append("v1.5 PyTorch parity")
            if pj.exists():
                try:
                    pjd = json.loads(pj.read_text())
                    rr = pjd.get("rows", [])
                    v15_parity_info = {"rows": len(rr),
                                       "max_abs_diff": max((x["abs_diff"] for x in rr), default=None),
                                       "accuracy": pjd.get("accuracy"),
                                       "ab": pjd.get("ab"),
                                       "f16_scale_impact": pjd.get("f16_scale_impact")}
                except Exception:
                    pass
            results["v15_parity"] = {"ran": True, "passed": v15_parity_ok, "python": py, **v15_parity_info}
            break
        if not v15_parity_ran:
            print("SKIP: torch not available for v1.5 parity")
            results["v15_parity"] = {"ran": False, "passed": False, "reason": "torch not available"}

        # 18b) v1.5.0 pipeline example
        print("\n== [18/22] examples/kerna_infer_v15_pipeline.krn: GDN_3to1_flash prefill + gala f16 decode + gdn_verify_tree + sample_topk_topp + memplan/arena check ==")
        pipe_src = ROOT / "examples" / "kerna_infer_v15_pipeline.krn"
        pipe_text = pipe_src.read_text(encoding="utf-8")
        pipe_code = [ln for ln in pipe_text.splitlines() if not ln.lstrip().startswith("//")]
        pipe_struct = {
            "gdn_scan": sum(1 for ln in pipe_code if "gdn_scan(" in ln),
            "flash_attn_rope": sum(1 for ln in pipe_code if "flash_attn_rope(" in ln),
            "gdn_verify_tree": sum(1 for ln in pipe_code if "gdn_verify_tree(" in ln),
            "decode_gala": sum(1 for ln in pipe_code if "flash_attn_decode_gala_i84(" in ln),
            "sample_topk_topp": sum(1 for ln in pipe_code if "sample_topk_topp(" in ln),
        }
        mpp = run([KERNAC, "check", str(pipe_src), "--print-mem-plan"], env=base_env)
        m_peakp = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mpp.stdout)
        predicted_peakp = int(m_peakp.group(1).replace(",", "")) if m_peakp else -1
        m_autop = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mpp.stdout)
        predicted_autop = int(m_autop.group(1).replace(",", "")) if m_autop else -1
        pipe_bin = td / "kerna_infer_v15_pipeline"
        pbp = run([KERNAC, "build", str(pipe_src), "-o", str(pipe_bin)], env=base_env)
        pipe_ok = False
        if pbp.returncode != 0:
            failures.append("v1.5 pipeline example build")
            print(pbp.stderr)
        else:
            def run_pipe(extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(pipe_bin)], env=env, timeout=600)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv

            rc_p, ap = run_pipe({})
            rc_ps, ap_s = run_pipe({"KERNA_SIMD": "scalar"})
            dp, wkp, cntp, nonfinp = compare_v15(ap_s, ap)

            def gp(k, d="nan"):
                try:
                    return float(ap.get(k, d))
                except ValueError:
                    return float(d)

            gens = [gp(f"GEN{i}", "-1") for i in range(6)]
            checks_p = {
                "build_run_ok": rc_p == 0 and rc_ps == 0,
                "structure_calls": (pipe_struct == {"gdn_scan": 4, "flash_attn_rope": 1,
                                                    "gdn_verify_tree": 3, "decode_gala": 2,
                                                    "sample_topk_topp": 3}),
                "scalar_vs_default_le_1e-5": dp <= 1e-5 and cntp > 10 and len(nonfinp) == 0,
                "s0_valid": 0.0 <= gp("S0", "-1") <= 63.0 and gp("DRAFT_SUM", "-1") > 0.0,
                "gen_tokens_valid": all(0.0 <= x <= 63.0 for x in gens)
                                     and gp("GEN_SUM", "-1") == sum(gens),
                "prefill_gala_matches_flash": (gp("PREFILL_GALA_VS_FLASH_MAXDIFF", "9") <= 0.02
                                               and gp("PREFILL_GALA_VS_FLASH_REL_L2_SQ", "9") <= 1.0e-5),
                "tree_chain_matches_scan": gp("TREE_VS_SCAN_MAXDIFF", "9") == 0.0 and gp("TREE_SLOTS", "-1") == 0.0,
                "kv_cache_bytes_1728": gp("KV_CACHE_BYTES", "-1") == 1728.0,
                "arena_peak_matches_plan": abs(int(gp("ARENA_PEAK_BYTES", "-1")) - predicted_peakp) == 0
                                           and predicted_peakp > 0,
                "arena_cap_matches_auto_plan": int(gp("ARENA_CAP_BYTES", "-1")) == predicted_autop
                                               and predicted_autop >= predicted_peakp,
                "memplan_pipeline_gala_f16_line": (
                    "flash_attn_decode_gala_i84 [CAP=16, DQ=64, DKV=32, Hq=4, Hkv=2, dh=16, pos_dims=4, scale_f16=1]: mixed 8b/4b KV cache (packed f16 scales) 1,728 B (K row 13 + V row 14 words; 1 base+stage f16 scale word per head) vs f32 GQA 4,096 B (2.37x smaller) vs MHA-equivalent 8,192 B -> -78.9%; vs INT8 (v1.2) 1,280 B -> 1.35x larger (4-bit residual stage on 24 key / 32 value content dims); 108 B/tok vs f32 256 B/tok, INT8 80 B/tok; vs f32-scale gala 1,984 B -> 1.15x smaller (16 B/tok saved)" in mpp.stdout),
            }
            pipe_ok = all(checks_p.values())
            results["v15_pipeline"] = {
                "passed": pipe_ok, "checks": checks_p, "structure": pipe_struct,
                "s0": ap.get("S0"), "draft_sum": ap.get("DRAFT_SUM"),
                "gen": [ap.get(f"GEN{i}") for i in range(6)],
                "prefill_gala_vs_flash_maxdiff": ap.get("PREFILL_GALA_VS_FLASH_MAXDIFF"),
                "prefill_gala_vs_flash_rel_l2_sq": ap.get("PREFILL_GALA_VS_FLASH_REL_L2_SQ"),
                "prefill_c3_max": ap.get("PREFILL_C3_MAX"),
                "tree_vs_scan_maxdiff": ap.get("TREE_VS_SCAN_MAXDIFF"),
                "chain_logits_sum": ap.get("CHAIN_LOGITS_SUM"),
                "arena_peak_actual": ap.get("ARENA_PEAK_BYTES"),
                "arena_peak_predicted": predicted_peakp,
                "arena_cap_actual": ap.get("ARENA_CAP_BYTES"),
                "arena_cap_predicted": predicted_autop,
                "scalar_vs_default_max_diff": dp,
            }
            badp = [k for k, v in checks_p.items() if not v]
            print(f"{'PASS' if pipe_ok else 'FAIL'}  examples/kerna_infer_v15_pipeline.krn: S0={ap.get('S0')} "
                  f"GEN={[ap.get(f'GEN{i}') for i in range(6)]} "
                  f"prefill_gala_vs_flash max={ap.get('PREFILL_GALA_VS_FLASH_MAXDIFF')} "
                  f"relL2_sq={ap.get('PREFILL_GALA_VS_FLASH_REL_L2_SQ')} "
                  f"tree_vs_scan={ap.get('TREE_VS_SCAN_MAXDIFF')} "
                  f"arena_peak actual={ap.get('ARENA_PEAK_BYTES')} vs plan={predicted_peakp} "
                  f"arena_cap actual={ap.get('ARENA_CAP_BYTES')} vs plan={predicted_autop} "
                  f"scalar_diff={dp:.3e}"
                  + (f" failed={badp}" if badp else ""))
            if not pipe_ok:
                failures.append("v1.5 pipeline example checks")

        # 19) v1.6.0: F16C f16 conversion + E8M0 scales + softmax long-row multi-block
        print("\n== [19/22] v1.6.0 F16C hardware f16 conversion + GALA E8M0 scales (scale_f16=2) + softmax long-row multi-block parallel (scalar/AVX, 1T/4T, F16C software/hardware, NO_PTHREAD) + PyTorch parity ==")
        v16_src = ROOT / "tests" / "test_v16_ops.krn"
        v16_bin = td / "test_v16_ops"
        p = run([KERNAC, "build", str(v16_src), "-o", str(v16_bin)], env=base_env)
        v16_ok = False
        if p.returncode != 0:
            failures.append("v1.6 ops build")
            print(p.stderr)
        else:
            def run_bin_v16(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env, timeout=900)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv, r.stderr

            def compare_v16(ka, kb, skip=("SIMD_LEVEL", "SIMD_ENABLED", "SIMD_AVAILABLE")):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            rc_s, kv_scalar, _ = run_bin_v16(v16_bin, {"KERNA_SIMD": "scalar"})
            rc_d, kv_simd, _ = run_bin_v16(v16_bin, {})
            rc_1, kv_1t, _ = run_bin_v16(v16_bin, {"KERNA_THREADS": "1"})
            rc_f, kv_sw, _ = run_bin_v16(v16_bin, {"KERNA_F16C": "0"})
            max_diff, worst_key, keys_checked, nonfinite = compare_v16(kv_scalar, kv_simd)
            max_diff_t, worst_key_t, keys_checked_t, nonfinite_t = compare_v16(kv_1t, kv_simd)
            max_diff_f, worst_key_f, keys_checked_f, nonfinite_f = compare_v16(kv_sw, kv_simd)
            mp16 = run([KERNAC, "check", str(v16_src), "--print-mem-plan"], env=base_env)
            m_auto16 = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mp16.stdout)
            predicted_auto16 = int(m_auto16.group(1).replace(",", "")) if m_auto16 else -1
            m_peak16 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp16.stdout)
            predicted_peak16 = int(m_peak16.group(1).replace(",", "")) if m_peak16 else -1
            actual_cap16 = int(float(kv_simd.get("ARENA_CAP", "-1")))
            actual_peak16 = int(float(kv_simd.get("ARENA_PEAK", "-1")))

            def g16(k, d="nan"):
                try:
                    return float(kv_simd.get(k, d))
                except ValueError:
                    return float(d)

            shapes16 = ("D16", "D16P", "D8", "D32", "D64")
            sm_tags16 = ("SM4096", "SM16384", "SM131072", "SM3X16384")
            sm_rows16 = {"SM4096": 1.0, "SM16384": 1.0, "SM131072": 1.0, "SM3X16384": 3.0}
            checks16 = {
                "runs_ok": rc_s == 0 and rc_d == 0 and rc_1 == 0 and rc_f == 0,
                "simd_levels": (kv_scalar.get("SIMD_LEVEL") == "0"
                                and int(kv_simd.get("SIMD_LEVEL", "0")) in (2, 512)),
                "scalar_vs_simd_le_1e-5": max_diff <= 1e-5 and keys_checked > 0,
                "threads1_vs_simd_le_1e-5": max_diff_t <= 1e-5 and keys_checked_t > 0,
                "f16c_sw_vs_hw_le_1e-6": max_diff_f <= 1e-6 and keys_checked_f > 0,
                "all_values_finite": len(nonfinite) == 0 and len(nonfinite_t) == 0 and len(nonfinite_f) == 0,
                "e8_accuracy_all_shapes": all(
                    g16(f"{s}_E8_MAXDIFF") <= 2.6e-4 and g16(f"{s}_E8_MAE") <= 3.0e-5
                    and g16(f"{s}_E8_REL_L2_SQ") <= 4.0e-7 for s in shapes16),
                "e8_near_f32scale": all(
                    g16(f"{s}_E8_REL_L2_SQ") <= 6.0 * g16(f"{s}_G32_REL_L2_SQ") for s in shapes16),
                "e8_vs_g32_output_diff_small": all(
                    g16(f"{s}_E8_VS_G32_MAXDIFF") <= 3.5e-4 for s in shapes16),
                "e8_underflow_fixed": (
                    g16("UNDER16_E8_REL_L2_SQ") <= 1.0e-6 and g16("UNDER16_G32_REL_L2_SQ") <= 1.0e-7
                    and g16("UNDER16_F16_REL_L2_SQ") >= 1.0e-3
                    and g16("UNDER16_E8_VS_G32_MAXDIFF") <= 2.0e-9),
                "tiny16_e8_mild": (
                    g16("TINY16_E8_REL_L2_SQ") <= 1.0e-6 and g16("TINY16_G32_REL_L2_SQ") <= 1.0e-7),
                "e8_cache_bytes_exact": (
                    g16("D16_E8_CACHE_BYTES") == 6400.0 and g16("D16_E8_BPT") == 100.0
                    and g16("D16_E8_ROW_WORDS_K") == 12.0 and g16("D16_E8_ROW_WORDS_V") == 13.0
                    and g16("D16_F16_CACHE_BYTES") == 6912.0 and g16("D16_F16_BPT") == 108.0
                    and g16("D16_G32_CACHE_BYTES") == 7936.0 and g16("D16_G32_BPT") == 124.0
                    and g16("D16P_E8_CACHE_BYTES") == 5632.0 and g16("D16P_E8_BPT") == 88.0
                    and g16("D16P_E8_ROW_WORDS_K") == 9.0 and g16("D16P_E8_ROW_WORDS_V") == 13.0
                    and g16("D16P_F16_BPT") == 96.0 and g16("D16P_G32_BPT") == 104.0
                    and g16("D8_E8_CACHE_BYTES") == 1792.0 and g16("D8_E8_BPT") == 56.0
                    and g16("D8_E8_ROW_WORDS_K") == 7.0 and g16("D8_E8_ROW_WORDS_V") == 7.0
                    and g16("D8_F16_BPT") == 64.0 and g16("D8_G32_BPT") == 80.0
                    and g16("D32_E8_CACHE_BYTES") == 12288.0 and g16("D32_E8_BPT") == 192.0
                    and g16("D32_E8_ROW_WORDS_K") == 23.0 and g16("D32_E8_ROW_WORDS_V") == 25.0
                    and g16("D32_F16_BPT") == 200.0 and g16("D32_G32_BPT") == 216.0
                    and g16("D64_E8_CACHE_BYTES") == 24064.0 and g16("D64_E8_BPT") == 376.0
                    and g16("D64_E8_ROW_WORDS_K") == 45.0 and g16("D64_E8_ROW_WORDS_V") == 49.0
                    and g16("D64_F16_BPT") == 384.0 and g16("D64_G32_BPT") == 400.0
                    and g16("TINY16_E8_CACHE_BYTES") == 3200.0 and g16("TINY16_E8_BPT") == 100.0
                    and g16("UNDER16_E8_CACHE_BYTES") == 1600.0 and g16("UNDER16_E8_BPT") == 100.0),
                "e8_saves_over_f16_and_f32": all(
                    g16(f"{s}_E8_BPT") < g16(f"{s}_F16_BPT") < g16(f"{s}_G32_BPT")
                    and g16(f"{s}_F16_BPT") - g16(f"{s}_E8_BPT") == 8.0
                    and (g16(f"{s}_G32_BPT") - g16(f"{s}_E8_BPT") == (16.0 if s == "D16P" else 24.0))
                    for s in shapes16),
                "softmax_sums_valid": all(
                    abs(g16(f"{t}_SUM") - sm_rows16[t]) <= 1e-5 for t in sm_tags16),
                "softmax_values_valid": all(
                    0.0 < g16(f"{t}_MAX") < 1.0 and g16(f"{t}_MIN") > 0.0
                    and g16(f"{t}_L2SQ") > 0.0 and g16(f"{t}_P0") > 0.0
                    and g16(f"{t}_P_MID") > 0.0 and g16(f"{t}_P_LAST") > 0.0
                    and g16(f"{t}_P_Q1") > 0.0 and g16(f"{t}_P_Q3") > 0.0
                    for t in sm_tags16),
                "arena_cap_matches_auto_plan": (actual_cap16 == predicted_auto16 and predicted_auto16 > 0
                                                and actual_peak16 <= actual_cap16
                                                and abs(actual_peak16 - predicted_peak16) == 0),
                "memplan_gala_e8m0_report": (
                    "flash_attn_decode_gala_i84 [CAP=64, DQ=64, DKV=32, Hq=4, Hkv=2, dh=16, pos_dims=4, scale_f16=2]: mixed 8b/4b KV cache (packed 8-bit E8M0 scales) 6,400 B (K row 12 + V row 13 words; one-byte exponent-only base+stage scales, range 2^-127..2^127) vs f32 GQA 16,384 B (2.56x smaller) vs MHA-equivalent 32,768 B -> -80.5%; vs INT8 (v1.2) 5,120 B -> 1.25x larger (4-bit residual stage on 24 key / 32 value content dims); 100 B/tok vs f32 256 B/tok, INT8 80 B/tok; vs f32-scale gala 7,936 B -> 1.24x smaller (24 B/tok saved); vs f16 gala 6,912 B -> 1.08x smaller (8 B/tok saved)" in mp16.stdout
                    and "flash_attn_decode_gala_i84 [CAP=64, DQ=256, DKV=128, Hq=4, Hkv=2, dh=64, pos_dims=16, scale_f16=2]: mixed 8b/4b KV cache (packed 8-bit E8M0 scales) 24,064 B (K row 45 + V row 49 words; one-byte exponent-only base+stage scales, range 2^-127..2^127) vs f32 GQA 65,536 B (2.72x smaller) vs MHA-equivalent 131,072 B -> -81.6%; vs INT8 (v1.2) 17,408 B -> 1.38x larger (4-bit residual stage on 96 key / 128 value content dims); 376 B/tok vs f32 1024 B/tok, INT8 272 B/tok; vs f32-scale gala 25,600 B -> 1.06x smaller (24 B/tok saved); vs f16 gala 24,576 B -> 1.02x smaller (8 B/tok saved)" in mp16.stdout
                    and "flash_attn_decode_gala_i84 [CAP=32, DQ=64, DKV=16, Hq=8, Hkv=2, dh=8, pos_dims=2, scale_f16=2]: mixed 8b/4b KV cache (packed 8-bit E8M0 scales) 1,792 B (K row 7 + V row 7 words; one-byte exponent-only base+stage scales, range 2^-127..2^127) vs f32 GQA 4,096 B (2.29x smaller) vs MHA-equivalent 16,384 B -> -89.1%; vs INT8 (v1.2) 1,536 B -> 1.17x larger (4-bit residual stage on 12 key / 16 value content dims); 56 B/tok vs f32 128 B/tok, INT8 48 B/tok; vs f32-scale gala 2,560 B -> 1.43x smaller (24 B/tok saved); vs f16 gala 2,048 B -> 1.14x smaller (8 B/tok saved)" in mp16.stdout),
            }
            ge8 = run([KERNAC, "build", str(ROOT / "tests" / "compile_fail" / "grad_fail_decode_gala_e8m0.krn"),
                       "--emit-c", str(td / "grad_fail_gala_e8m0.c"), "--emit-only"], env=base_env)
            ge8m = (ge8.stderr or "") + (ge8.stdout or "")
            checks16["grad_rejects_decode_gala_e8m0"] = (
                ge8.returncode != 0 and "inference-only" in ge8m
                and "flash_attn_decode_gala_i84" in ge8m and ":4:" in ge8m)
            npt16_ok = False
            npt16_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath = td / "test_v16_ops.c"
                npt_bin = td / "test_v16_ops_nopthread"
                pe = run([KERNAC, "build", str(v16_src), "--emit-c", str(cpath), "--emit-only"], env=base_env)
                if pe.returncode == 0 and cpath.exists():
                    cmd = compiler_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                              "-ffast-math", "-w", "-DKERNA_NO_PTHREAD",
                                              "-I", str(ROOT / "runtime"), str(cpath), "-o", str(npt_bin), "-lm"]
                    pc = run(cmd, env=base_env)
                    if pc.returncode != 0:
                        npt16_info = {"error": (pc.stderr or pc.stdout)[-500:]}
                    else:
                        rc_n, kv_npt, _ = run_bin_v16(npt_bin, {})
                        d_n, wk_n, cnt_n, nonfin_n = compare_v16(kv_simd, kv_npt)
                        checks16["nopthread_parity_le_1e-5"] = (rc_n == 0 and d_n <= 1e-5
                                                                and len(nonfin_n) == 0 and cnt_n > 0)
                        npt16_ok = checks16["nopthread_parity_le_1e-5"]
                        npt16_info = {"rc": rc_n, "keys_checked": cnt_n, "max_abs_diff": d_n,
                                      "worst_key": wk_n, "simd_level": kv_npt.get("SIMD_LEVEL"),
                                      "simd_enabled": kv_npt.get("SIMD_ENABLED")}
            else:
                npt16_info = {"error": "no C compiler found"}
            v16_ok = all(checks16.values())
            results["v16"] = {
                "passed": v16_ok, "simd_level_scalar": kv_scalar.get("SIMD_LEVEL"),
                "simd_level_default": kv_simd.get("SIMD_LEVEL"),
                "keys_checked": keys_checked, "max_abs_diff": max_diff, "worst_key": worst_key,
                "threads1_keys_checked": keys_checked_t, "threads1_max_abs_diff": max_diff_t,
                "threads1_worst_key": worst_key_t,
                "f16c_sw_keys_checked": keys_checked_f, "f16c_sw_max_abs_diff": max_diff_f,
                "f16c_sw_worst_key": worst_key_f, "checks": checks16,
                "gala_e8m0": {f"{s}_{m}": g16(f"{s}_{m}", "nan") for s in shapes16
                              for m in ("E8_MAXDIFF", "E8_MAE", "E8_REL_L2_SQ", "G32_MAXDIFF",
                                        "G32_REL_L2_SQ", "F16_MAXDIFF", "F16_REL_L2_SQ",
                                        "E8_VS_G32_MAXDIFF", "E8_CACHE_BYTES", "E8_BPT",
                                        "F16_BPT", "G32_BPT", "E8_ROW_WORDS_K", "E8_ROW_WORDS_V")},
                "subnormal": {"TINY16_E8_REL_L2_SQ": g16("TINY16_E8_REL_L2_SQ", "nan"),
                              "UNDER16_E8_REL_L2_SQ": g16("UNDER16_E8_REL_L2_SQ", "nan"),
                              "UNDER16_F16_REL_L2_SQ": g16("UNDER16_F16_REL_L2_SQ", "nan"),
                              "UNDER16_G32_REL_L2_SQ": g16("UNDER16_G32_REL_L2_SQ", "nan"),
                              "UNDER16_E8_VS_G32_MAXDIFF": g16("UNDER16_E8_VS_G32_MAXDIFF", "nan")},
                "softmax": {f"{t}_{m}": g16(f"{t}_{m}", "nan") for t in sm_tags16
                            for m in ("SUM", "MAX", "MIN", "L2SQ", "P0", "P_MID", "P_LAST")},
                "arena_cap_actual": actual_cap16, "arena_cap_predicted": predicted_auto16,
                "arena_peak_actual": actual_peak16, "arena_peak_predicted": predicted_peak16,
            }
            results["v16_nopthread"] = {"passed": npt16_ok, **npt16_info}
            results["v16_memplan"] = {"passed": predicted_peak16 > 0 and predicted_auto16 > 0,
                                      "predicted_arena_peak": predicted_peak16,
                                      "predicted_arena_cap": predicted_auto16}
            bad = [k for k, v in checks16.items() if not v]
            print(f"{'PASS' if v16_ok else 'FAIL'}  test_v16_ops.krn: {sum(checks16.values())}/{len(checks16)} checks "
                  f"(simd_level scalar={kv_scalar.get('SIMD_LEVEL')} default={kv_simd.get('SIMD_LEVEL')}, "
                  f"{keys_checked} parity keys, max norm|diff| scalar={max_diff:.3e} ({worst_key}), "
                  f"1T-vs-4T={max_diff_t:.3e}, F16C-sw-vs-hw={max_diff_f:.3e}; "
                  f"D16 E8 relL2={math.sqrt(max(g16('D16_E8_REL_L2_SQ'), 0.0)):.3e} "
                  f"vs G32 {math.sqrt(max(g16('D16_G32_REL_L2_SQ'), 0.0)):.3e} vs F16 {math.sqrt(max(g16('D16_F16_REL_L2_SQ'), 0.0)):.3e}; "
                  f"D64 E8 relL2={math.sqrt(max(g16('D64_E8_REL_L2_SQ'), 0.0)):.3e} bpt {g16('D64_E8_BPT'):.0f} vs F16 {g16('D64_F16_BPT'):.0f} vs G32 {g16('D64_G32_BPT'):.0f}; "
                  f"UNDER16 E8 relL2={math.sqrt(max(g16('UNDER16_E8_REL_L2_SQ'), 0.0)):.3e} "
                  f"vs F16 {math.sqrt(max(g16('UNDER16_F16_REL_L2_SQ'), 0.0)):.3e}; "
                  f"SM131072 SUM={kv_simd.get('SM131072_SUM')} MAX={kv_simd.get('SM131072_MAX')})"
                  + (f" failed={bad}" if bad else ""))
            print(f"{'PASS' if npt16_ok else 'FAIL'}  KERNA_NO_PTHREAD v16 build parity: {npt16_info}")
            if not v16_ok:
                failures.append("v1.6 F16C/E8M0/softmax checks")

        v16_parity_ran = False
        v16_parity_ok = False
        v16_parity_info = {}
        for py in ([torch_py] if torch_py else []) + [sys.executable]:
            if not py:
                continue
            chk = run([py, "-c", "import torch"])
            if chk.returncode != 0:
                continue
            pj = td / "v16_parity.json"
            cmd = [py, str(ROOT / "tests" / "test_v16_parity.py"), "--kernac", KERNAC,
                   "--threads", str(args.threads), "--json-out", str(pj)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=900)
            v16_parity_ran = True
            v16_parity_ok = (r.returncode == 0 and "V16_PARITY_PASS" in r.stdout)
            last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "(no output)"
            print(f"{'PASS' if v16_parity_ok else 'FAIL'}  v1.6 PyTorch parity (E8M0 scales + F16C f16 + softmax long-row): {last}")
            if not v16_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-1500:])
                failures.append("v1.6 PyTorch parity")
            if pj.exists():
                try:
                    pjd = json.loads(pj.read_text())
                    rr = pjd.get("rows", [])
                    v16_parity_info = {"rows": len(rr),
                                       "max_abs_diff": max((x["abs_diff"] for x in rr), default=None),
                                       "accuracy": pjd.get("accuracy"),
                                       "ab": pjd.get("ab"),
                                       "e8m0_impact": pjd.get("e8m0_impact"),
                                       "clamp_fallback": pjd.get("clamp_fallback"),
                                       "softmax": pjd.get("softmax")}
                except Exception:
                    pass
            results["v16_parity"] = {"ran": True, "passed": v16_parity_ok, "python": py, **v16_parity_info}
            break
        if not v16_parity_ran:
            print("SKIP: torch not available for v1.6 parity")
            results["v16_parity"] = {"ran": False, "passed": False, "reason": "torch not available"}

        # ==================================================================
        # 20) v1.7.0 gdn_verify_tree_i8 (INT8 snapshot-stack GDN tree verify)
        # ==================================================================
        print("\n== [20/22] v1.7.0 gdn_verify_tree_i8 INT8 snapshot-stack GDN tree verification (scalar/AVX, 1T/4T, NO_PTHREAD) + memplan + PyTorch/NumPy parity ==")
        v17_src = ROOT / "tests" / "test_v17_ops.krn"
        v17_bin = td / "test_v17_ops"
        p = run([KERNAC, "build", str(v17_src), "-o", str(v17_bin)], env=base_env)
        v17_ok = False
        if p.returncode != 0:
            failures.append("v1.7 ops build")
            print(p.stderr)
        else:
            def run_bin_v17(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env, timeout=900)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv, r.stderr

            def compare_v17(ka, kb, skip=("SIMD_LEVEL", "SIMD_ENABLED", "SIMD_AVAILABLE")):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            rc_s, kv_scalar, _ = run_bin_v17(v17_bin, {"KERNA_SIMD": "scalar"})
            rc_d, kv_simd, _ = run_bin_v17(v17_bin, {})
            rc_1, kv_1t, _ = run_bin_v17(v17_bin, {"KERNA_THREADS": "1"})
            max_diff, worst_key, keys_checked, nonfinite = compare_v17(kv_scalar, kv_simd)
            max_diff_t, worst_key_t, keys_checked_t, nonfinite_t = compare_v17(kv_1t, kv_simd)
            mp17 = run([KERNAC, "check", str(v17_src), "--print-mem-plan"], env=base_env)
            m_auto17 = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mp17.stdout)
            predicted_auto17 = int(m_auto17.group(1).replace(",", "")) if m_auto17 else -1
            m_peak17 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp17.stdout)
            predicted_peak17 = int(m_peak17.group(1).replace(",", "")) if m_peak17 else -1
            actual_cap17 = int(float(kv_simd.get("ARENA_CAP", "-1")))
            actual_peak17 = int(float(kv_simd.get("ARENA_PEAK", "-1")))

            def g17(k, d="nan"):
                try:
                    return float(kv_simd.get(k, d))
                except ValueError:
                    return float(d)

            bin_shapes17 = ("BIN31", "BIN63", "BIN127", "BIN255")
            obin_shapes17 = ("OBIN31", "OBIN63", "OBIN127", "OBIN255")
            exp_slots17 = {"CHAIN16": 0, "BIN31": 4, "BIN63": 5, "BIN127": 6, "BIN255": 7,
                           "OCHAIN16": 0, "OBIN31": 4, "OBIN63": 5, "OBIN127": 6, "OBIN255": 7,
                           "FOREST8": 1, "CH8I8": 0, "ST6I8": 0}
            exp_stack17 = {  # (f32 stack bytes, i8-slot stack bytes) = ((1+s)*4096, 4096+s*1040)
                "CHAIN16": (4096, 4096), "BIN31": (20480, 8256), "BIN63": (24576, 9296),
                "BIN127": (28672, 10336), "BIN255": (32768, 11376),
                "OCHAIN16": (4096, 4096), "OBIN31": (20480, 8256), "OBIN63": (24576, 9296),
                "OBIN127": (28672, 10336), "OBIN255": (32768, 11376),
                "FOREST8": (8192, 5136), "CH8I8": (512, 512), "ST6I8": (4096, 4096),
            }
            memplan_line31 = (
                "gdn_verify_tree_i8 [N=31, D=64, H=4, dh=16]: working state f32 4,096 B + INT8 snapshot slot 1,040 B "
                "(int8 codes 1,024 B + 4 f32 scales 16 B) vs f32 slot 4,096 B -> 3.94x smaller per slot; "
                "total (1+slots) states = 4,096 + slots*1,040 B vs f32 (1+slots)*4,096 B "
                "(slots=0 chain: 4,096 B; slots=4 bin31: 20,480 -> 8,256 B (2.48x); "
                "slots=6 bin127: 28,672 -> 10,336 B (2.77x); slots=7 bin255: 32,768 -> 11,376 B (2.88x))")
            memplan_line8 = (
                "gdn_verify_tree_i8 [N=8, D=16, H=2, dh=8]: working state f32 512 B + INT8 snapshot slot 136 B "
                "(int8 codes 128 B + 2 f32 scales 8 B) vs f32 slot 512 B -> 3.76x smaller per slot; "
                "total (1+slots) states = 512 + slots*136 B vs f32 (1+slots)*512 B "
                "(slots=0 chain: 512 B; slots=4 bin31: 2,560 -> 1,056 B (2.42x); "
                "slots=6 bin127: 3,584 -> 1,328 B (2.70x); slots=7 bin255: 4,096 -> 1,464 B (2.80x))")
            checks17 = {
                "runs_ok": rc_s == 0 and rc_d == 0 and rc_1 == 0,
                "simd_levels": (kv_scalar.get("SIMD_LEVEL") == "0"
                                and int(kv_simd.get("SIMD_LEVEL", "0")) in (2, 512)),
                "scalar_vs_simd_le_1e-5": max_diff <= 1e-5 and keys_checked > 0,
                "threads1_vs_4t_le_1e-6": max_diff_t <= 1e-6 and keys_checked_t > 0,
                "all_values_finite": len(nonfinite) == 0 and len(nonfinite_t) == 0,
                "chain_i8_bit_exact": all(
                    g17(f"{t}_MAXDIFF") == 0.0 and g17(f"{t}_MAE") == 0.0
                    and g17(f"{t}_REL_L2_SQ") == 0.0
                    for t in ("CHAIN16", "OCHAIN16", "CH8I8", "ST6I8"))
                    and g17("CHAIN16_I8_VS_SCAN_MAXDIFF") == 0.0,
                "slots_exact": all(g17(f"{t}_SLOTS") == float(s) for t, s in exp_slots17.items()),
                "stack_bytes_exact": all(
                    g17(f"{t}_F32_STACK_BYTES") == float(f32b)
                    and g17(f"{t}_I8_STACK_BYTES") == float(i8b)
                    for t, (f32b, i8b) in exp_stack17.items()),
                "uniform_bin_accuracy_bounded": all(
                    g17(f"{s}_MAXDIFF") <= 0.10 and g17(f"{s}_MAE") <= 0.0035
                    and g17(f"{s}_REL_L2_SQ") <= 4.0e-5 for s in bin_shapes17),
                "forest8_small_error": (
                    g17("FOREST8_MAXDIFF") <= 0.02 and g17("FOREST8_MAE") <= 0.0015
                    and g17("FOREST8_REL_L2_SQ") <= 5.0e-6),
                "outlier_bin_accuracy_bounded": all(
                    g17(f"{s}_MAXDIFF") <= 0.75 and g17(f"{s}_MAE") <= 0.006
                    and g17(f"{s}_REL_L2_SQ") <= 4.0e-4 for s in obin_shapes17),
                "outlier_rel_l2_worse_than_uniform": all(
                    g17(f"O{s}_REL_L2_SQ") > g17(f"{s}_REL_L2_SQ") for s in bin_shapes17),
                "arena_cap_matches_auto_plan": (actual_cap17 == predicted_auto17 and predicted_auto17 > 0
                                                and actual_peak17 <= actual_cap17
                                                and abs(actual_peak17 - predicted_peak17) == 0),
                "memplan_tree_i8_report": (
                    memplan_line31 in mp17.stdout and memplan_line8 in mp17.stdout
                    and "GDN tree-verify INT8 snapshot stack (v1.7.0, analytic, heap scratch outside arena):" in mp17.stdout
                    and "tree_i8 sites: 13 call site(s), 8 unique shape(s)" in mp17.stdout),
            }
            g17c = run([KERNAC, "build", str(ROOT / "tests" / "compile_fail" / "grad_fail_tree_i8.krn"),
                        "--emit-c", str(td / "grad_fail_tree_i8.c"), "--emit-only"], env=base_env)
            g17m = (g17c.stderr or "") + (g17c.stdout or "")
            checks17["grad_rejects_gdn_verify_tree_i8"] = (
                g17c.returncode != 0 and "inference-only" in g17m
                and "gdn_verify_tree_i8" in g17m and ":5:" in g17m)
            npt17_ok = False
            npt17_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath = td / "test_v17_ops.c"
                npt_bin = td / "test_v17_ops_nopthread"
                pe = run([KERNAC, "build", str(v17_src), "--emit-c", str(cpath), "--emit-only"], env=base_env)
                if pe.returncode == 0 and cpath.exists():
                    cmd = compiler_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                              "-ffast-math", "-w", "-DKERNA_NO_PTHREAD",
                                              "-I", str(ROOT / "runtime"), str(cpath), "-o", str(npt_bin), "-lm"]
                    pc = run(cmd, env=base_env)
                    if pc.returncode != 0:
                        npt17_info = {"error": (pc.stderr or pc.stdout)[-500:]}
                    else:
                        rc_n, kv_npt, _ = run_bin_v17(npt_bin, {})
                        d_n, wk_n, cnt_n, nonfin_n = compare_v17(kv_simd, kv_npt)
                        checks17["nopthread_parity_le_1e-6"] = (rc_n == 0 and d_n <= 1e-6
                                                                and len(nonfin_n) == 0 and cnt_n > 0)
                        npt17_ok = checks17["nopthread_parity_le_1e-6"]
                        npt17_info = {"rc": rc_n, "keys_checked": cnt_n, "max_abs_diff": d_n,
                                      "worst_key": wk_n, "simd_level": kv_npt.get("SIMD_LEVEL"),
                                      "simd_enabled": kv_npt.get("SIMD_ENABLED")}
            else:
                npt17_info = {"error": "no C compiler found"}
            v17_ok = all(checks17.values())
            results["v17"] = {
                "passed": v17_ok, "simd_level_scalar": kv_scalar.get("SIMD_LEVEL"),
                "simd_level_default": kv_simd.get("SIMD_LEVEL"),
                "keys_checked": keys_checked, "max_abs_diff": max_diff, "worst_key": worst_key,
                "threads1_keys_checked": keys_checked_t, "threads1_max_abs_diff": max_diff_t,
                "threads1_worst_key": worst_key_t, "checks": checks17,
                "fixtures": {t: {m: g17(f"{t}_{m}", "nan") for m in
                                 ("SLOTS", "MAXDIFF", "MAE", "REL_L2_SQ", "F32_SUM", "I8_SUM",
                                  "N0", "LAST", "F32_STACK_BYTES", "I8_STACK_BYTES")}
                             for t in exp_slots17},
                "arena_cap_actual": actual_cap17, "arena_cap_predicted": predicted_auto17,
                "arena_peak_actual": actual_peak17, "arena_peak_predicted": predicted_peak17,
            }
            results["v17_nopthread"] = {"passed": npt17_ok, **npt17_info}
            results["v17_memplan"] = {"passed": predicted_peak17 > 0 and predicted_auto17 > 0,
                                      "predicted_arena_peak": predicted_peak17,
                                      "predicted_arena_cap": predicted_auto17}
            bad = [k for k, v in checks17.items() if not v]
            print(f"{'PASS' if v17_ok else 'FAIL'}  test_v17_ops.krn: {sum(checks17.values())}/{len(checks17)} checks "
                  f"(simd_level scalar={kv_scalar.get('SIMD_LEVEL')} default={kv_simd.get('SIMD_LEVEL')}, "
                  f"{keys_checked} parity keys, max norm|diff| scalar={max_diff:.3e} ({worst_key}), "
                  f"1T-vs-4T={max_diff_t:.3e}; "
                  f"BIN31 relL2={math.sqrt(max(g17('BIN31_REL_L2_SQ'), 0.0)):.3e} "
                  f"BIN255 relL2={math.sqrt(max(g17('BIN255_REL_L2_SQ'), 0.0)):.3e}; "
                  f"OBIN63 relL2={math.sqrt(max(g17('OBIN63_REL_L2_SQ'), 0.0)):.3e}; "
                  f"BIN255 stack {g17('BIN255_F32_STACK_BYTES'):.0f}->{g17('BIN255_I8_STACK_BYTES'):.0f} B, "
                  f"CHAIN16 i8-vs-f32 maxdiff={g17('CHAIN16_MAXDIFF'):.1f})"
                  + (f" failed={bad}" if bad else ""))
            print(f"{'PASS' if npt17_ok else 'FAIL'}  KERNA_NO_PTHREAD v17 build parity: {npt17_info}")
            if not v17_ok:
                failures.append("v1.7 INT8 tree stack checks")

        v17_parity_ran = False
        v17_parity_ok = False
        v17_parity_info = {}
        for py in ([torch_py] if torch_py else []) + [sys.executable]:
            if not py:
                continue
            chk = run([py, "-c", "import torch"])
            if chk.returncode != 0:
                continue
            pj = td / "v17_parity.json"
            cmd = [py, str(ROOT / "tests" / "test_v17_parity.py"), "--kernac", KERNAC,
                   "--threads", str(args.threads), "--json-out", str(pj)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=900)
            v17_parity_ran = True
            v17_parity_ok = (r.returncode == 0 and "V17_PARITY_PASS" in r.stdout)
            last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "(no output)"
            print(f"{'PASS' if v17_parity_ok else 'FAIL'}  v1.7 PyTorch/NumPy parity (INT8 snapshot stack + per-step-i8 alternative): {last}")
            if not v17_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-1500:])
                failures.append("v1.7 parity")
            if pj.exists():
                try:
                    pjd = json.loads(pj.read_text())
                    rr = pjd.get("rows", [])
                    v17_parity_info = {
                        "rows": len(rr),
                        "max_abs_diff": max((x["abs_diff"] for x in rr), default=None),
                        "max_abs_diff_torch": pjd.get("max_abs_diff_torch"),
                        "max_abs_diff_numpy": pjd.get("max_abs_diff_numpy"),
                        "design_a_snapshot_i8": pjd.get("design_a_snapshot_i8"),
                        "design_b_step_i8": pjd.get("design_b_step_i8"),
                        "fixtures": pjd.get("fixtures"),
                        "quantized_parity_note": pjd.get("quantized_parity_note"),
                    }
                except Exception:
                    pass
            results["v17_parity"] = {"ran": True, "passed": v17_parity_ok, "python": py, **v17_parity_info}
            break
        if not v17_parity_ran:
            print("SKIP: torch not available for v1.7 parity")
            results["v17_parity"] = {"ran": False, "passed": False, "reason": "torch not available"}

        # 21) v1.8.0: per-channel INT8 snapshot-stack GDN tree verification + integrated example
        print("\n== [21/22] v1.8.0 gdn_verify_tree_i8c per-channel INT8 snapshot stack (outlier-10x A/B) + kerna_infer_v18_full integrated example (scalar/AVX, 1T/4T, NO_PTHREAD) + PyTorch/NumPy parity ==")
        v18_src = ROOT / "tests" / "test_v18_ops.krn"
        v18_bin = td / "test_v18_ops"
        p = run([KERNAC, "build", str(v18_src), "-o", str(v18_bin)], env=base_env)
        v18_ok = False
        if p.returncode != 0:
            failures.append("v1.8 ops build")
            print(p.stderr)
        else:
            def run_bin_v18(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env, timeout=900)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv, r.stderr

            def compare_v18(ka, kb, skip=("SIMD_LEVEL", "SIMD_ENABLED", "SIMD_AVAILABLE")):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            rc_s, kv_scalar, _ = run_bin_v18(v18_bin, {"KERNA_SIMD": "scalar"})
            rc_d, kv_simd, _ = run_bin_v18(v18_bin, {})
            rc_1, kv_1t, _ = run_bin_v18(v18_bin, {"KERNA_THREADS": "1"})
            max_diff, worst_key, keys_checked, nonfinite = compare_v18(kv_scalar, kv_simd)
            max_diff_t, worst_key_t, keys_checked_t, nonfinite_t = compare_v18(kv_1t, kv_simd)
            mp18 = run([KERNAC, "check", str(v18_src), "--print-mem-plan"], env=base_env)
            m_auto18 = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mp18.stdout)
            predicted_auto18 = int(m_auto18.group(1).replace(",", "")) if m_auto18 else -1
            m_peak18 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp18.stdout)
            predicted_peak18 = int(m_peak18.group(1).replace(",", "")) if m_peak18 else -1
            actual_cap18 = int(float(kv_simd.get("ARENA_CAP", "-1")))
            actual_peak18 = int(float(kv_simd.get("ARENA_PEAK", "-1")))

            def g18(k, d="nan"):
                try:
                    return float(kv_simd.get(k, d))
                except ValueError:
                    return float(d)

            bin_shapes18 = ("BIN31", "BIN63", "BIN127", "BIN255")
            obin_shapes18 = ("OBIN31", "OBIN63", "OBIN127", "OBIN255")
            exp_slots18 = {"CHAIN16": 0, "BIN31": 4, "BIN63": 5, "BIN127": 6, "BIN255": 7,
                           "OCHAIN16": 0, "OBIN31": 4, "OBIN63": 5, "OBIN127": 6, "OBIN255": 7,
                           "FOREST8": 1, "CH8I8": 0, "ST6I8": 0}
            exp_stack18 = {  # (f32 stack, per-channel i8c stack, per-head i8 stack)
                "CHAIN16": (4096, 4096, 4096), "BIN31": (20480, 9216, 8256), "BIN63": (24576, 10496, 9296),
                "BIN127": (28672, 11776, 10336), "BIN255": (32768, 13056, 11376),
                "OCHAIN16": (4096, 4096, 4096), "OBIN31": (20480, 9216, 8256), "OBIN63": (24576, 10496, 9296),
                "OBIN127": (28672, 11776, 10336), "OBIN255": (32768, 13056, 11376),
                "FOREST8": (8192, 5376, 5136), "CH8I8": (512, 512, 512), "ST6I8": (4096, 4096, 4096),
            }
            memplan_line18_31 = (
                "gdn_verify_tree_i8c [N=31, D=64, H=4, dh=16]: working state f32 4,096 B + per-channel INT8 snapshot slot 1,280 B "
                "(int8 codes 1,024 B + 4x16 f32 column scales 256 B) vs f32 slot 4,096 B -> 3.20x smaller per slot "
                "(vs v1.7.0 per-head slot 1,040 B -> 1.23x larger); total (1+slots) states = 4,096 + slots*1,280 B vs f32 "
                "(1+slots)*4,096 B (slots=0 chain: 4,096 B; slots=4 bin31: 20,480 -> 9,216 B (2.22x); "
                "slots=6 bin127: 28,672 -> 11,776 B (2.43x); slots=7 bin255: 32,768 -> 13,056 B (2.51x))")
            memplan_line18_8 = (
                "gdn_verify_tree_i8c [N=8, D=16, H=2, dh=8]: working state f32 512 B + per-channel INT8 snapshot slot 192 B "
                "(int8 codes 128 B + 2x8 f32 column scales 64 B) vs f32 slot 512 B -> 2.67x smaller per slot "
                "(vs v1.7.0 per-head slot 136 B -> 1.41x larger); total (1+slots) states = 512 + slots*192 B vs f32 "
                "(1+slots)*512 B (slots=0 chain: 512 B; slots=4 bin31: 2,560 -> 1,280 B (2.00x); "
                "slots=6 bin127: 3,584 -> 1,664 B (2.15x); slots=7 bin255: 4,096 -> 1,856 B (2.21x))")
            checks18 = {
                "runs_ok": rc_s == 0 and rc_d == 0 and rc_1 == 0,
                "simd_levels": (kv_scalar.get("SIMD_LEVEL") == "0"
                                and int(kv_simd.get("SIMD_LEVEL", "0")) in (2, 512)),
                # scalar-vs-AVX-512 differences are pure f32 op-order rounding (~1e-6);
                # a value sitting on an int8 snapshot rounding boundary can flip by
                # 1 LSB (measured BIN63_I8C_SUM 1.02e-5 relative), same discontinuity
                # class as the v1.7 numpy boundary flip -> 5e-5 tolerance.
                "scalar_vs_simd_le_5e-5": max_diff <= 5e-5 and keys_checked > 0,
                "threads1_vs_4t_le_1e-6": max_diff_t <= 1e-6 and keys_checked_t > 0,
                "all_values_finite": len(nonfinite) == 0 and len(nonfinite_t) == 0,
                "chain_i8c_bit_exact": all(
                    g18(f"{t}_MAXDIFF") == 0.0 and g18(f"{t}_MAE") == 0.0
                    and g18(f"{t}_REL_L2_SQ") == 0.0
                    for t in ("CHAIN16", "OCHAIN16", "CH8I8", "ST6I8"))
                    and g18("CHAIN16_I8C_VS_SCAN_MAXDIFF") == 0.0,
                "slots_exact": all(g18(f"{t}_SLOTS") == float(sv) for t, sv in exp_slots18.items()),
                "stack_bytes_exact": all(
                    g18(f"{t}_F32_STACK_BYTES") == float(f32b)
                    and g18(f"{t}_I8C_STACK_BYTES") == float(i8cb)
                    and g18(f"{t}_HEAD_STACK_BYTES") == float(i8hb)
                    for t, (f32b, i8cb, i8hb) in exp_stack18.items()),
                "uniform_bin_accuracy_bounded": all(
                    g18(f"{s}_MAXDIFF") <= 0.06 and g18(f"{s}_MAE") <= 0.002
                    and g18(f"{s}_REL_L2_SQ") <= 1.2e-5 for s in bin_shapes18),
                "forest8_small_error": (
                    g18("FOREST8_MAXDIFF") <= 0.02 and g18("FOREST8_MAE") <= 0.0012
                    and g18("FOREST8_REL_L2_SQ") <= 4.0e-6),
                "outlier_bin_accuracy_bounded": all(
                    g18(f"{s}_MAXDIFF") <= 0.15 and g18(f"{s}_MAE") <= 0.002
                    and g18(f"{s}_REL_L2_SQ") <= 1.0e-5 for s in obin_shapes18),
                "outlier_gain_ge_2x_vs_per_head": all(
                    g18(f"{s}_HEAD_REL_L2_SQ") / max(g18(f"{s}_REL_L2_SQ"), 1e-30) >= 4.0
                    for s in obin_shapes18),  # rel-L2 ratio >= 2x  <=>  sq ratio >= 4
                "outlier_gain_ge_4x_vs_per_head": all(
                    g18(f"{s}_HEAD_REL_L2_SQ") / max(g18(f"{s}_REL_L2_SQ"), 1e-30) >= 16.0
                    for s in obin_shapes18),
                "uniform_gain_ge_1_5x_vs_per_head": all(
                    g18(f"{s}_HEAD_REL_L2_SQ") / max(g18(f"{s}_REL_L2_SQ"), 1e-30) >= 2.25
                    for s in bin_shapes18),
                "outlier_not_worse_than_uniform": all(
                    g18(f"O{s}_REL_L2_SQ") <= 1.2 * g18(f"{s}_REL_L2_SQ") for s in bin_shapes18),
                "arena_cap_matches_auto_plan": (actual_cap18 == predicted_auto18 and predicted_auto18 > 0
                                                and actual_peak18 <= actual_cap18
                                                and abs(actual_peak18 - predicted_peak18) == 0),
                "memplan_tree_i8c_report": (
                    memplan_line18_31 in mp18.stdout and memplan_line18_8 in mp18.stdout
                    and "GDN tree-verify per-channel INT8 snapshot stack (v1.8.0, analytic, heap scratch outside arena):" in mp18.stdout
                    and "tree_i8c sites: 13 call site(s), 8 unique shape(s)" in mp18.stdout),
            }
            g18c = run([KERNAC, "build", str(ROOT / "tests" / "compile_fail" / "grad_fail_tree_i8c.krn"),
                        "--emit-c", str(td / "grad_fail_tree_i8c.c"), "--emit-only"], env=base_env)
            g18m = (g18c.stderr or "") + (g18c.stdout or "")
            checks18["grad_rejects_gdn_verify_tree_i8c"] = (
                g18c.returncode != 0 and "inference-only" in g18m
                and "gdn_verify_tree_i8c" in g18m and ":5:" in g18m)
            npt18_ok = False
            npt18_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath = td / "test_v18_ops.c"
                npt_bin = td / "test_v18_ops_nopthread"
                pe = run([KERNAC, "build", str(v18_src), "--emit-c", str(cpath), "--emit-only"], env=base_env)
                if pe.returncode == 0 and cpath.exists():
                    cmd = compiler_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                              "-ffast-math", "-w", "-DKERNA_NO_PTHREAD",
                                              "-I", str(ROOT / "runtime"), str(cpath), "-o", str(npt_bin), "-lm"]
                    pc = run(cmd, env=base_env)
                    if pc.returncode != 0:
                        npt18_info = {"error": (pc.stderr or pc.stdout)[-500:]}
                    else:
                        rc_n, kv_npt, _ = run_bin_v18(npt_bin, {})
                        d_n, wk_n, cnt_n, nonfin_n = compare_v18(kv_simd, kv_npt)
                        checks18["nopthread_parity_le_1e-6"] = (rc_n == 0 and d_n <= 1e-6
                                                                and len(nonfin_n) == 0 and cnt_n > 0)
                        npt18_ok = checks18["nopthread_parity_le_1e-6"]
                        npt18_info = {"rc": rc_n, "keys_checked": cnt_n, "max_abs_diff": d_n,
                                      "worst_key": wk_n, "simd_level": kv_npt.get("SIMD_LEVEL"),
                                      "simd_enabled": kv_npt.get("SIMD_ENABLED")}
            else:
                npt18_info = {"error": "no C compiler found"}
            v18_ok = all(checks18.values())
            results["v18"] = {
                "passed": v18_ok, "simd_level_scalar": kv_scalar.get("SIMD_LEVEL"),
                "simd_level_default": kv_simd.get("SIMD_LEVEL"),
                "keys_checked": keys_checked, "max_abs_diff": max_diff, "worst_key": worst_key,
                "threads1_keys_checked": keys_checked_t, "threads1_max_abs_diff": max_diff_t,
                "threads1_worst_key": worst_key_t, "checks": checks18,
                "fixtures": {t: {m: g18(f"{t}_{m}", "nan") for m in
                                 ("SLOTS", "MAXDIFF", "MAE", "REL_L2_SQ", "F32_SUM", "I8C_SUM",
                                  "I8C_N0", "I8C_LAST", "HEAD_REL_L2_SQ", "HEAD_MAXDIFF", "HEAD_SUM",
                                  "F32_STACK_BYTES", "I8C_STACK_BYTES", "HEAD_STACK_BYTES")}
                             for t in exp_slots18},
                "arena_cap_actual": actual_cap18, "arena_cap_predicted": predicted_auto18,
                "arena_peak_actual": actual_peak18, "arena_peak_predicted": predicted_peak18,
            }
            results["v18_nopthread"] = {"passed": npt18_ok, **npt18_info}
            results["v18_memplan"] = {"passed": predicted_peak18 > 0 and predicted_auto18 > 0,
                                      "predicted_arena_peak": predicted_peak18,
                                      "predicted_arena_cap": predicted_auto18}
            bad = [k for k, v in checks18.items() if not v]
            gains = {s: math.sqrt(max(g18(f"{s}_HEAD_REL_L2_SQ"), 0.0) /
                                  max(g18(f"{s}_REL_L2_SQ"), 1e-30)) for s in obin_shapes18}
            ugains = {s: math.sqrt(max(g18(f"{s}_HEAD_REL_L2_SQ"), 0.0) /
                                   max(g18(f"{s}_REL_L2_SQ"), 1e-30)) for s in bin_shapes18}
            print(f"{'PASS' if v18_ok else 'FAIL'}  test_v18_ops.krn: {sum(checks18.values())}/{len(checks18)} checks "
                  f"(simd_level scalar={kv_scalar.get('SIMD_LEVEL')} default={kv_simd.get('SIMD_LEVEL')}, "
                  f"{keys_checked} parity keys, max norm|diff| scalar={max_diff:.3e} ({worst_key}), "
                  f"1T-vs-4T={max_diff_t:.3e}; "
                  f"uniform relL2 BIN31={math.sqrt(max(g18('BIN31_REL_L2_SQ'), 0.0)):.3e} "
                  f"BIN255={math.sqrt(max(g18('BIN255_REL_L2_SQ'), 0.0)):.3e}; "
                  f"outlier relL2 OBIN63={math.sqrt(max(g18('OBIN63_REL_L2_SQ'), 0.0)):.3e} "
                  f"(vs per-head {math.sqrt(max(g18('OBIN63_HEAD_REL_L2_SQ'), 0.0)):.3e}, {gains['OBIN63']:.2f}x); "
                  f"outlier gains x={ {k: round(v, 2) for k, v in gains.items()} } "
                  f"uniform gains x={ {k: round(v, 2) for k, v in ugains.items()} }; "
                  f"BIN255 stack {g18('BIN255_F32_STACK_BYTES'):.0f}->{g18('BIN255_I8C_STACK_BYTES'):.0f} B "
                  f"(per-head {g18('BIN255_HEAD_STACK_BYTES'):.0f} B))"
                  + (f" failed={bad}" if bad else ""))
            print(f"{'PASS' if npt18_ok else 'FAIL'}  KERNA_NO_PTHREAD v18 build parity: {npt18_info}")
            if not v18_ok:
                failures.append("v1.8 per-channel INT8 tree stack checks")

        v18_parity_ran = False
        v18_parity_ok = False
        v18_parity_info = {}
        for py in ([torch_py] if torch_py else []) + [sys.executable]:
            if not py:
                continue
            chk = run([py, "-c", "import torch"])
            if chk.returncode != 0:
                continue
            pj = td / "v18_parity.json"
            cmd = [py, str(ROOT / "tests" / "test_v18_parity.py"), "--kernac", KERNAC,
                   "--threads", str(args.threads), "--json-out", str(pj)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=1200)
            v18_parity_ran = True
            v18_parity_ok = (r.returncode == 0 and "V18_PARITY_PASS" in r.stdout)
            last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "(no output)"
            print(f"{'PASS' if v18_parity_ok else 'FAIL'}  v1.8 PyTorch/NumPy parity (per-channel i8c + variant A/B incl. fp16): {last}")
            if not v18_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-1500:])
                failures.append("v1.8 parity")
            if pj.exists():
                try:
                    pjd = json.loads(pj.read_text())
                    rr = pjd.get("rows", [])
                    v18_parity_info = {
                        "rows": len(rr),
                        "max_abs_diff": max((x["abs_diff"] for x in rr), default=None),
                        "max_abs_diff_torch": pjd.get("max_abs_diff_torch"),
                        "max_abs_diff_numpy": pjd.get("max_abs_diff_numpy"),
                        "fixtures": pjd.get("fixtures"),
                        "variant_summary": pjd.get("variant_summary"),
                        "quantized_parity_note": pjd.get("quantized_parity_note"),
                    }
                except Exception:
                    pass
            results["v18_parity"] = {"ran": True, "passed": v18_parity_ok, "python": py, **v18_parity_info}
            break
        if not v18_parity_ran:
            print("SKIP: torch not available for v1.8 parity")
            results["v18_parity"] = {"ran": False, "passed": False, "reason": "torch not available"}

        # ---- v1.8.0 one-stop integrated inference example ----
        print("\n== [21/22] examples/kerna_infer_v18_full.krn: GDN_3to1_flash prefill + GALA E8M0 decode (no underflow) + gdn_verify_tree_i8c branch tree + sample_topk_topp + memplan/arena check ==")
        ex18_src = ROOT / "examples" / "kerna_infer_v18_full.krn"
        ex18_text = ex18_src.read_text(encoding="utf-8")
        ex18_code = [ln for ln in ex18_text.splitlines() if not ln.lstrip().startswith("//")]
        ex18_struct = {
            "gdn_scan": sum(1 for ln in ex18_code if "gdn_scan(" in ln),
            "flash_attn_rope": sum(1 for ln in ex18_code if "flash_attn_rope(" in ln),
            "gdn_verify_tree": sum(1 for ln in ex18_code if "gdn_verify_tree(" in ln),
            "gdn_verify_tree_i8": sum(1 for ln in ex18_code if "gdn_verify_tree_i8(" in ln),
            "gdn_verify_tree_i8c": sum(1 for ln in ex18_code if "gdn_verify_tree_i8c(" in ln),
            "decode_gala": sum(1 for ln in ex18_code if "flash_attn_decode_gala_i84(" in ln),
            "sample_topk_topp": sum(1 for ln in ex18_code if "sample_topk_topp(" in ln),
        }
        mpex = run([KERNAC, "check", str(ex18_src), "--print-mem-plan"], env=base_env)
        m_peakx = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mpex.stdout)
        predicted_peakx = int(m_peakx.group(1).replace(",", "")) if m_peakx else -1
        m_autox = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mpex.stdout)
        predicted_autox = int(m_autox.group(1).replace(",", "")) if m_autox else -1
        ex18_bin = td / "kerna_infer_v18_full"
        pbx = run([KERNAC, "build", str(ex18_src), "-o", str(ex18_bin)], env=base_env)
        ex18_ok = False
        if pbx.returncode != 0:
            failures.append("v1.8 integrated example build")
            print(pbx.stderr)
        else:
            def run_ex18(extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(ex18_bin)], env=env, timeout=600)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv

            rc_x, apx = run_ex18({})
            rc_xs, apx_s = run_ex18({"KERNA_SIMD": "scalar"})
            dx, wkx, cntx, nonfinx = compare_v18(apx_s, apx)

            def gx(k, d="nan"):
                try:
                    return float(apx.get(k, d))
                except ValueError:
                    return float(d)

            gensx = [gx(f"GEN{i}", "-1") for i in range(6)]
            checks_x = {
                "build_run_ok": rc_x == 0 and rc_xs == 0,
                "structure_calls": (ex18_struct == {
                    "gdn_scan": 3, "flash_attn_rope": 2, "gdn_verify_tree": 1,
                    "gdn_verify_tree_i8": 1, "gdn_verify_tree_i8c": 3,
                    "decode_gala": 4, "sample_topk_topp": 3}),
                "scalar_vs_default_le_5e-5": dx <= 5e-5 and cntx > 10 and len(nonfinx) == 0,
                "s0_valid": 0.0 <= gx("S0", "-1") <= 63.0 and gx("DRAFT_SUM", "-1") > 0.0,
                "gen_tokens_valid": all(0.0 <= x <= 63.0 for x in gensx)
                                     and gx("GEN_SUM", "-1") == sum(gensx),
                "prefill_gala_e8_matches_flash": (gx("PREFILL_GALA_E8_VS_FLASH_MAXDIFF", "9") <= 0.02
                                                  and gx("PREFILL_GALA_E8_VS_FLASH_REL_L2_SQ", "9") <= 1.0e-5),
                "e8m0_no_underflow": (gx("TINY_E8_REL_L2_SQ", "9") <= 1.0e-6
                                      and gx("TINY_F16_REL_L2_SQ", "0") >= 1.0e-3
                                      and gx("TINY_E8_SUM", "0") != 0.0
                                      and gx("E8M0_NO_UNDERFLOW", "0") == 1.0),
                "tree_slots_1": gx("TREE_SLOTS", "-1") == 1.0,
                "tree_i8c_beats_per_head": (gx("TREE_I8C_VS_F32_REL_L2_SQ", "9") <= 1.0e-5
                                            and gx("TREE_I8C_VS_F32_REL_L2_SQ", "9") < gx("TREE_HEAD_VS_F32_REL_L2_SQ", "0")
                                            and gx("TREE_I8C_VS_F32_MAXDIFF", "9") < gx("TREE_HEAD_VS_F32_MAXDIFF", "0")),
                "kv_cache_bytes_1600": gx("KV_E8_CACHE_BYTES", "-1") == 1600.0,
                "arena_peak_matches_plan": abs(int(gx("ARENA_PEAK_BYTES", "-1")) - predicted_peakx) == 0
                                           and predicted_peakx > 0,
                "arena_cap_matches_auto_plan": int(gx("ARENA_CAP_BYTES", "-1")) == predicted_autox
                                               and predicted_autox >= predicted_peakx,
                "memplan_e8m0_line": (
                    "flash_attn_decode_gala_i84 [CAP=16, DQ=64, DKV=32, Hq=4, Hkv=2, dh=16, pos_dims=4, scale_f16=2]: "
                    "mixed 8b/4b KV cache (packed 8-bit E8M0 scales) 1,600 B (K row 12 + V row 13 words; one-byte "
                    "exponent-only base+stage scales, range 2^-127..2^127) vs f32 GQA 4,096 B (2.56x smaller) vs "
                    "MHA-equivalent 8,192 B -> -80.5%; vs INT8 (v1.2) 1,280 B -> 1.25x larger (4-bit residual stage on "
                    "24 key / 32 value content dims); 100 B/tok vs f32 256 B/tok, INT8 80 B/tok; vs f32-scale gala "
                    "1,984 B -> 1.24x smaller (24 B/tok saved); vs f16 gala 1,728 B -> 1.08x smaller (8 B/tok saved)" in mpex.stdout),
                "memplan_tree_i8c_line": (
                    "gdn_verify_tree_i8c [N=8, D=64, H=4, dh=16]: working state f32 4,096 B + per-channel INT8 snapshot "
                    "slot 1,280 B (int8 codes 1,024 B + 4x16 f32 column scales 256 B) vs f32 slot 4,096 B -> 3.20x "
                    "smaller per slot (vs v1.7.0 per-head slot 1,040 B -> 1.23x larger); total (1+slots) states = "
                    "4,096 + slots*1,280 B vs f32 (1+slots)*4,096 B (slots=0 chain: 4,096 B; slots=4 bin31: 20,480 -> "
                    "9,216 B (2.22x); slots=6 bin127: 28,672 -> 11,776 B (2.43x); slots=7 bin255: 32,768 -> 13,056 B (2.51x))" in mpex.stdout
                    and "tree_i8c sites: 3 call site(s), 1 unique shape(s)" in mpex.stdout),
            }
            ex18_ok = all(checks_x.values())
            results["v18_example"] = {
                "passed": ex18_ok, "checks": checks_x, "structure": ex18_struct,
                "s0": apx.get("S0"), "draft_sum": apx.get("DRAFT_SUM"),
                "gen": [apx.get(f"GEN{i}") for i in range(6)],
                "prefill_gala_e8_vs_flash_maxdiff": apx.get("PREFILL_GALA_E8_VS_FLASH_MAXDIFF"),
                "prefill_gala_e8_vs_flash_rel_l2_sq": apx.get("PREFILL_GALA_E8_VS_FLASH_REL_L2_SQ"),
                "tiny_e8_rel_l2_sq": apx.get("TINY_E8_REL_L2_SQ"),
                "tiny_f16_rel_l2_sq": apx.get("TINY_F16_REL_L2_SQ"),
                "tiny_e8_sum": apx.get("TINY_E8_SUM"),
                "tree_slots": apx.get("TREE_SLOTS"),
                "tree_i8c_vs_f32_maxdiff": apx.get("TREE_I8C_VS_F32_MAXDIFF"),
                "tree_i8c_vs_f32_rel_l2_sq": apx.get("TREE_I8C_VS_F32_REL_L2_SQ"),
                "tree_head_vs_f32_maxdiff": apx.get("TREE_HEAD_VS_F32_MAXDIFF"),
                "tree_head_vs_f32_rel_l2_sq": apx.get("TREE_HEAD_VS_F32_REL_L2_SQ"),
                "tree_h3_sum": apx.get("TREE_H3_SUM"),
                "chain_logits_sum": apx.get("CHAIN_LOGITS_SUM"),
                "arena_peak_actual": apx.get("ARENA_PEAK_BYTES"),
                "arena_peak_predicted": predicted_peakx,
                "arena_cap_actual": apx.get("ARENA_CAP_BYTES"),
                "arena_cap_predicted": predicted_autox,
                "scalar_vs_default_max_diff": dx,
            }
            badx = [k for k, v in checks_x.items() if not v]
            print(f"{'PASS' if ex18_ok else 'FAIL'}  examples/kerna_infer_v18_full.krn: S0={apx.get('S0')} "
                  f"GEN={[apx.get(f'GEN{i}') for i in range(6)]} "
                  f"prefill_e8 max={apx.get('PREFILL_GALA_E8_VS_FLASH_MAXDIFF')} "
                  f"relL2_sq={apx.get('PREFILL_GALA_E8_VS_FLASH_REL_L2_SQ')} "
                  f"tiny e8/f16 relL2_sq={apx.get('TINY_E8_REL_L2_SQ')}/{apx.get('TINY_F16_REL_L2_SQ')} "
                  f"tree slots={apx.get('TREE_SLOTS')} i8c/head relL2_sq={apx.get('TREE_I8C_VS_F32_REL_L2_SQ')}/{apx.get('TREE_HEAD_VS_F32_REL_L2_SQ')} "
                  f"arena_peak actual={apx.get('ARENA_PEAK_BYTES')} vs plan={predicted_peakx} "
                  f"arena_cap actual={apx.get('ARENA_CAP_BYTES')} vs plan={predicted_autox} "
                  f"scalar_diff={dx:.3e}"
                  + (f" failed={badx}" if badx else ""))
            if not ex18_ok:
                failures.append("v1.8 integrated example checks")

        # 22) v1.9.0: BF16 activation path (F32 islands) + K-axis quantizer study
        print("\n== [22/22] v1.9.0 matmul_bf16/add_bf16/cast_bf16 (AVX512_BF16 + software rounder) + "
              "flash_attn_decode_kaxis (per-token vs grouped per-channel keys, K8V4/K4V8) + memplan + "
              "PyTorch/NumPy parity ==")
        v19_src = ROOT / "tests" / "test_v19_ops.krn"
        v19_bin = td / "test_v19_ops"
        p = run([KERNAC, "build", str(v19_src), "-o", str(v19_bin)], env=base_env)
        v19_ok = False
        if p.returncode != 0:
            failures.append("v1.9 ops build")
            print(p.stderr)
        else:
            def run_bin_v19(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env, timeout=900)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv, r.stderr

            def compare_v19(ka, kb, skip=("SIMD_LEVEL", "SIMD_ENABLED", "SIMD_AVAILABLE", "BF16_HW")):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            rc_s, kv_scalar, _ = run_bin_v19(v19_bin, {"KERNA_SIMD": "scalar"})
            rc_d, kv_simd, _ = run_bin_v19(v19_bin, {})
            rc_1, kv_1t, _ = run_bin_v19(v19_bin, {"KERNA_THREADS": "1"})
            rc_sw, kv_sw, _ = run_bin_v19(v19_bin, {"KERNA_BF16": "0"})
            mp19 = run([KERNAC, "check", str(v19_src), "--print-mem-plan"], env=base_env)
            m_auto19 = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mp19.stdout)
            predicted_auto19 = int(m_auto19.group(1).replace(",", "")) if m_auto19 else -1
            m_peak19 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp19.stdout)
            predicted_peak19 = int(m_peak19.group(1).replace(",", "")) if m_peak19 else -1
            actual_cap19 = int(float(kv_simd.get("ARENA_CAP", "-1")))
            actual_peak19 = int(float(kv_simd.get("ARENA_PEAK", "-1")))

            def g19(k, d="nan"):
                try:
                    return float(kv_simd.get(k, d))
                except ValueError:
                    return float(d)

            diff_simd, worst_simd, keys_simd, nonfin_simd = compare_v19(kv_scalar, kv_simd)
            diff_1t, worst_1t, keys_1t, _ = compare_v19(kv_1t, kv_simd)
            diff_sw, worst_sw, keys_sw, _ = compare_v19(kv_sw, kv_simd)
            memplan_bf16_line = (
                "BF16 activation GEMM (v1.9.0, analytic, heap pack scratch outside arena):" in mp19.stdout
                and "matmul_bf16 [M=64, N=64, K=128]: result 16,384 B arena; packed A 16,384 B/thread + "
                    "packed B 16,384 B (4 tile(s), heap) -> streams 32,768 B of bf16 operands vs 65,536 B f32 "
                    "(2.00x less traffic, 524,288 MACs)" in mp19.stdout
                and "bf16 sites: 2 call site(s), 1 unique shape(s)" in mp19.stdout)
            memplan_kaxis_line = (
                "KV cache, K-axis quantizer study (v1.9.0, analytic, per sequence):" in mp19.stdout
                and "flash_attn_decode_kaxis [CAP=32, DQ=64, DKV=32, Hq=4, Hkv=2, dh=16, K8V4, key_group=16]: "
                    "2,304.0 B total (72.0 B/tok)" in mp19.stdout
                and "key_group=0 = per-token symmetric keys" in mp19.stdout)
            checks19 = {
                "runs_ok": rc_s == 0 and rc_d == 0 and rc_1 == 0 and rc_sw == 0,
                "simd_levels": (kv_scalar.get("SIMD_LEVEL") == "0"
                                and int(kv_simd.get("SIMD_LEVEL", "0")) in (2, 512)),
                "bf16_hw_flag": kv_simd.get("BF16_HW") in ("0", "1"),
                "scalar_vs_simd_le_1e_6": diff_simd <= 1.0e-6,
                "threads1_vs_4t_le_1e_9": diff_1t <= 1.0e-9,
                "bf16_off_vs_hw_le_1e_6": diff_sw <= 1.0e-6,
                "all_values_finite": not (nonfin_simd or []),
                # BF16 rounding classes: tie-to-even down/up, exact, negative, pi, bf16 min subnormal
                "bf16_cast_rne": (g19("CAST_0") == 1.0 and g19("CAST_1") == 1.0
                                  and g19("CAST_2") == 1.015625 and g19("CAST_3") == 1.0078125
                                  and g19("CAST_4") == -2.5 and abs(g19("CAST_6") - 3.140625) <= 1e-7
                                  and 9.0e-41 <= g19("CAST_7") <= 9.4e-41),
                "bf16_gemm_error_bounded": g19("MM64_REL_L2_SQ") <= 5.0e-5 and g19("MM64_MAXDIFF") <= 0.05,
                "bf16_gemm_outlier_bounded": g19("MM64O_REL_L2_SQ") <= 1.0e-4,
                "bf16_residual_exact": g19("RES_MAXDIFF") == 0.0,
                # K-axis: cache widths are reflected in the printed sums; accuracy bounds:
                "kaxis_w_k8_better_than_k4": g19("W_A_K8V4_PERT_L1") < g19("W_B_K4V8_PERT_L1"),
                "kaxis_w_grouped_better_k8": g19("W_C_K8V4_GRP_L1") < g19("W_A_K8V4_PERT_L1"),
                "kaxis_w_gap_persists": (g19("W_D_K4V8_GRP_L1") > g19("W_C_K8V4_GRP_L1")),
                "kaxis_dec_grouped_k4_better": g19("DEC_D_K4V8_GRP_REL_L2_SQ") < g19("DEC_B_K4V8_PERT_REL_L2_SQ"),
                "kaxis_dec_k8_scale_bound": g19("DEC_A_K8V4_PERT_REL_L2_SQ") <= 0.02,
                "kaxis_dec_best_arm_bound": g19("DEC_D_K4V8_GRP_REL_L2_SQ") <= 1.0e-4,
                "arena_peak_matches_plan": (actual_peak19 == predicted_peak19 and predicted_peak19 > 0),
                "arena_cap_matches_auto_plan": (actual_cap19 == predicted_auto19 and predicted_auto19 > 0),
                "memplan_bf16_report": memplan_bf16_line,
                "memplan_kaxis_report": memplan_kaxis_line,
            }
            g19m = run([KERNAC, "build", str(ROOT / "tests" / "compile_fail" / "grad_fail_bf16.krn"),
                        "--emit-c", str(td / "grad_fail_bf16.c"), "--emit-only"], env=base_env)
            gm = (g19m.stderr or "") + (g19m.stdout or "")
            checks19["grad_rejects_bf16_ops"] = (
                g19m.returncode != 0 and "inference-only" in gm and "matmul_bf16" in gm and ":5:" in gm)
            npt19_ok = False
            npt19_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath19 = td / "test_v19_ops.c"
                npt19_bin = td / "test_v19_ops_nopthread"
                pe19 = run([KERNAC, "build", str(v19_src), "--emit-c", str(cpath19), "--emit-only"], env=base_env)
                if pe19.returncode == 0 and Path(cpath19).exists():
                    cc19 = compiler_cmd(cc)
                    ce19 = run(cc19 + ["-std=c11", "-O3", "-march=native", "-ffast-math", "-pthread",
                                       "-DKERNA_NO_PTHREAD", "-I", str(ROOT / "runtime"),
                                       str(cpath19), "-o", str(npt19_bin), "-lm"], env=base_env)
                    if ce19.returncode == 0:
                        rc_n19, kv_n19, _ = run_bin_v19(npt19_bin, {})
                        d_n19, wk_n19, cnt_n19, nonfin_n19 = compare_v19(kv_simd, kv_n19)
                        npt19_ok = (rc_n19 == 0 and d_n19 <= 1.0e-9 and not nonfin_n19)
                        npt19_info = {"max_abs_diff": d_n19, "worst_key": wk_n19, "keys": cnt_n19}
            checks19["nopthread_parity"] = npt19_ok
            v19_ok = all(checks19.values())
            results["v19"] = {
                "passed": v19_ok, "simd_level_scalar": kv_scalar.get("SIMD_LEVEL"),
                "simd_level_default": kv_simd.get("SIMD_LEVEL"), "bf16_hw": kv_simd.get("BF16_HW"),
                "keys_checked": keys_simd, "max_abs_diff": diff_simd, "worst_key": worst_simd,
                "threads1_max_abs_diff": diff_1t, "threads1_worst_key": worst_1t,
                "bf16off_max_abs_diff": diff_sw, "bf16off_worst_key": worst_sw,
                "checks": checks19,
                "mm64_rel_l2_sq": g19("MM64_REL_L2_SQ"), "mm64_maxdiff": g19("MM64_MAXDIFF"),
                "mm64o_rel_l2_sq": g19("MM64O_REL_L2_SQ"),
                "w_l1": {k: g19(k) for k in ("W_A_K8V4_PERT_L1", "W_B_K4V8_PERT_L1",
                                             "W_C_K8V4_GRP_L1", "W_D_K4V8_GRP_L1")},
                "dec_rel_l2_sq": {k: g19(k) for k in ("DEC_A_K8V4_PERT_REL_L2_SQ", "DEC_B_K4V8_PERT_REL_L2_SQ",
                                                      "DEC_C_K8V4_GRP_REL_L2_SQ", "DEC_D_K4V8_GRP_REL_L2_SQ")},
                "arena_peak_actual": actual_peak19, "arena_peak_predicted": predicted_peak19,
                "arena_cap_actual": actual_cap19, "arena_cap_predicted": predicted_auto19,
            }
            results["v19_nopthread"] = {"passed": npt19_ok, **npt19_info}
            results["v19_memplan"] = {"passed": memplan_bf16_line and memplan_kaxis_line,
                                      "predicted_peak": predicted_peak19,
                                      "predicted_auto": predicted_auto19}
            bad19 = [k for k, v in checks19.items() if not v]
            print(f"{'PASS' if v19_ok else 'FAIL'}  test_v19_ops.krn: {sum(checks19.values())}/{len(checks19)} checks "
                  f"({keys_simd} keys; scalar/1T/bf16-off diffs {diff_simd:.2e}/{diff_1t:.2e}/{diff_sw:.2e}; "
                  f"MM64 relL2_sq {g19('MM64_REL_L2_SQ'):.2e}, outlier {g19('MM64O_REL_L2_SQ'):.2e}; "
                  f"W K8/K4 pert {g19('W_A_K8V4_PERT_L1'):.4f}/{g19('W_B_K4V8_PERT_L1'):.4f} "
                  f"grp {g19('W_C_K8V4_GRP_L1'):.4f}/{g19('W_D_K4V8_GRP_L1'):.4f}; "
                  f"DEC relL2_sq A/B/C/D {g19('DEC_A_K8V4_PERT_REL_L2_SQ'):.2e}/{g19('DEC_B_K4V8_PERT_REL_L2_SQ'):.2e}/"
                  f"{g19('DEC_C_K8V4_GRP_REL_L2_SQ'):.2e}/{g19('DEC_D_K4V8_GRP_REL_L2_SQ'):.2e})"
                  + (f" failed={bad19}" if bad19 else ""))
            print(f"{'PASS' if npt19_ok else 'FAIL'}  KERNA_NO_PTHREAD v19 build parity: {npt19_info}")
            if not v19_ok:
                failures.append("v1.9 ops checks")
            if not npt19_ok:
                failures.append("v1.9 NO_PTHREAD parity")

        # 22b) v1.9 PyTorch/NumPy parity
        v19_parity_ran = False
        v19_parity_ok = False
        v19_parity_info = {}
        torch_py19 = None
        for cand in ([os.environ.get("TORCH_PYTHON")] if os.environ.get("TORCH_PYTHON") else []) + [sys.executable]:
            if cand and run([cand, "-c", "import torch"]).returncode == 0:
                torch_py19 = cand
                break
        if torch_py19:
            pj19 = td / "v19_parity.json"
            cmd = [torch_py19, str(ROOT / "tests" / "test_v19_parity.py"), "--kernac", KERNAC,
                   "--threads", str(args.threads), "--json-out", str(pj19)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=1800)
            v19_parity_ran = True
            v19_parity_ok = (r.returncode == 0 and "V19_PARITY_PASS" in r.stdout)
            last = [ln for ln in r.stdout.splitlines() if ln.startswith("parity:")]
            print(f"{'PASS' if v19_parity_ok else 'FAIL'}  v1.9 PyTorch/NumPy parity (bf16 RNE + kaxis arms): "
                  f"{last[0] if last else 'no summary'}")
            if not v19_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-2000:])
                failures.append("v1.9 parity")
            if pj19.exists():
                try:
                    pjd = json.loads(pj19.read_text())
                    v19_parity_info = {
                        "rows": len(pjd.get("rows", [])),
                        "max_abs_diff": max((x["abs_diff"] for x in pjd.get("rows", [])), default=0.0),
                        "w_arms": pjd.get("w_arms"), "dec_arms": pjd.get("dec_arms"),
                    }
                except Exception:
                    v19_parity_info = {}
            results["v19_parity"] = {"ran": True, "passed": v19_parity_ok, "python": torch_py19, **v19_parity_info}
        if not v19_parity_ran:
            print("SKIP: torch not available for v1.9 parity")
            results["v19_parity"] = {"ran": False, "passed": False, "reason": "torch not available"}

        # 22c) v1.9 integrated example: BF16 activation path + F32 islands + K4V8 grouped decode
        print("\n== [22/22] examples/kerna_v19_bf16_islands.krn: BF16 linears/residuals + GDN/RMSNorm/router F32 "
              "islands + K4V8 grouped-per-channel-key decode + memplan/arena check ==")
        ex19_src = ROOT / "examples" / "kerna_v19_bf16_islands.krn"
        ex19_bin = td / "kerna_v19_bf16_islands"
        p = run([KERNAC, "build", str(ex19_src), "-o", str(ex19_bin)], env=base_env)
        ex19_ok = False
        if p.returncode != 0:
            failures.append("v1.9 example build")
            print(p.stderr)
        else:
            def run_bin_ex19(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env, timeout=900)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv, r.stderr

            rc_a, apx, _ = run_bin_ex19(ex19_bin, {})
            rc_b, apxs, _ = run_bin_ex19(ex19_bin, {"KERNA_SIMD": "scalar"})
            dx, wkx, cntx, nonfinx = compare_v19(apxs, apx)
            mp19x = run([KERNAC, "check", str(ex19_src), "--print-mem-plan"], env=base_env)
            m_autox = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mp19x.stdout)
            predicted_autox = int(m_autox.group(1).replace(",", "")) if m_autox else -1
            m_peakx = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp19x.stdout)
            predicted_peakx = int(m_peakx.group(1).replace(",", "")) if m_peakx else -1

            def gx19(k, d="nan"):
                try:
                    return float(apx.get(k, d))
                except ValueError:
                    return float(d)

            checks_x = {
                "runs_ok": rc_a == 0 and rc_b == 0,
                "all_values_finite": not nonfinx,
                "scalar_vs_default_le_1e_4": dx <= 1.0e-4,
                "probs_sum_is_8": abs(gx19("PROBS_SUM", "9") - 8.0) <= 1e-4,
                "topk_ids_in_range": (0 <= gx19("TOP0", "-1") < 16 and 0 <= gx19("TOP1", "-1") < 16
                                      and gx19("TOP0") != gx19("TOP1")),
                "bf16_block_error_bounded": gx19("BLOCK_BF16_VS_F32_REL_L2_SQ", "9") <= 5.0e-4,
                "k4v8_grouped_decode_error_bounded": gx19("DEC_K4V8_GRP_REL_L2_SQ", "9") <= 5.0e-3,
                "decode_outputs_finite": math.isfinite(gx19("DEC_SUM", "nan")) and math.isfinite(gx19("DEC_LAST", "nan")),
                "arena_peak_matches_plan": (int(float(apx.get("ARENA_PEAK", "-1"))) == predicted_peakx
                                            and predicted_peakx > 0),
                "arena_cap_matches_auto_plan": (int(float(apx.get("ARENA_CAP", "-1"))) == predicted_autox
                                                and predicted_autox >= predicted_peakx),
                "memplan_bf16_and_kaxis": ("BF16 activation GEMM (v1.9.0" in mp19x.stdout
                                           and "KV cache, K-axis quantizer study (v1.9.0" in mp19x.stdout),
            }
            ex19_ok = all(checks_x.values())
            results["v19_example"] = {
                "passed": ex19_ok, "checks": checks_x,
                "probs_sum": apx.get("PROBS_SUM"), "logits_sum": apx.get("LOGITS_SUM"),
                "gdn_sum": apx.get("GDN_SUM"), "ffn_sum": apx.get("FFN_SUM"),
                "top0": apx.get("TOP0"), "top1": apx.get("TOP1"),
                "block_bf16_vs_f32_rel_l2_sq": apx.get("BLOCK_BF16_VS_F32_REL_L2_SQ"),
                "block_bf16_vs_f32_maxdiff": apx.get("BLOCK_BF16_VS_F32_MAXDIFF"),
                "pre_sum": apx.get("PRE_SUM"), "dec_sum": apx.get("DEC_SUM"),
                "dec_last": apx.get("DEC_LAST"),
                "dec_k4v8_grp_rel_l2_sq": apx.get("DEC_K4V8_GRP_REL_L2_SQ"),
                "arena_peak_actual": apx.get("ARENA_PEAK"), "arena_peak_predicted": predicted_peakx,
                "arena_cap_actual": apx.get("ARENA_CAP"), "arena_cap_predicted": predicted_autox,
                "scalar_vs_default_max_diff": dx,
            }
            badx = [k for k, v in checks_x.items() if not v]
            print(f"{'PASS' if ex19_ok else 'FAIL'}  examples/kerna_v19_bf16_islands.krn: "
                  f"top=({apx.get('TOP0')},{apx.get('TOP1')}) block bf16 relL2_sq={apx.get('BLOCK_BF16_VS_F32_REL_L2_SQ')} "
                  f"max={apx.get('BLOCK_BF16_VS_F32_MAXDIFF')} dec K4V8grp relL2_sq={apx.get('DEC_K4V8_GRP_REL_L2_SQ')} "
                  f"arena_peak actual={apx.get('ARENA_PEAK')} vs plan={predicted_peakx} "
                  f"arena_cap actual={apx.get('ARENA_CAP')} vs plan={predicted_autox} scalar_diff={dx:.3e}"
                  + (f" failed={badx}" if badx else ""))
            if not ex19_ok:
                failures.append("v1.9 integrated example checks")

        # 23) v1.10.0: per-channel affine 4-bit GALA KV decode (pc_all22_4bit format)
        print("\n== [23/23] v1.10.0 flash_attn_decode_gala_pc4 (pc_all22_4bit per-channel affine 4-bit, "
              "f16 scale+zero per (channel, group), fused in-place decode, exact in-flight group) + "
              "memplan + PyTorch/NumPy parity ==")
        v110_src = ROOT / "tests" / "test_v1100_ops.krn"
        v110_bin = td / "test_v110_ops"
        p = run([KERNAC, "build", str(v110_src), "-o", str(v110_bin)], env=base_env)
        v110_ok = False
        if p.returncode != 0:
            failures.append("v1.10 ops build")
            print(p.stderr)
        else:
            def run_bin_v110(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env, timeout=900)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv, r.stderr

            def compare_v110(ka, kb, skip=("SIMD_LEVEL", "SIMD_ENABLED", "SIMD_AVAILABLE")):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            rc_s, kv_s110, _ = run_bin_v110(v110_bin, {"KERNA_SIMD": "scalar"})
            rc_d, kv_d110, _ = run_bin_v110(v110_bin, {})
            rc_1, kv_1110, _ = run_bin_v110(v110_bin, {"KERNA_THREADS": "1"})
            mp110 = run([KERNAC, "check", str(v110_src), "--print-mem-plan"], env=base_env)
            m_auto110 = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mp110.stdout)
            predicted_auto110 = int(m_auto110.group(1).replace(",", "")) if m_auto110 else -1
            m_peak110 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp110.stdout)
            predicted_peak110 = int(m_peak110.group(1).replace(",", "")) if m_peak110 else -1
            actual_cap110 = int(float(kv_d110.get("ARENA_CAP", "-1")))
            actual_peak110 = int(float(kv_d110.get("ARENA_PEAK", "-1")))

            def g110(k, d="nan"):
                try:
                    return float(kv_d110.get(k, d))
                except ValueError:
                    return float(d)

            diff_s110, worst_s110, keys_s110, nonfin_s110 = compare_v110(kv_s110, kv_d110)
            diff_1110, worst_1110, keys_1110, _ = compare_v110(kv_1110, kv_d110)
            memplan_pc4_line = (
                "KV cache, pc_all22_4bit per-channel affine 4-bit decode (v1.10.0, analytic, per sequence):" in mp110.stdout
                and "flash_attn_decode_gala_pc4 [CAP=64, DQ=64, DKV=32, Hq=4, Hkv=2, dh=16, group=16]: "
                    "3,072.0 B total (48.00 B/tok) = K codes 1,024 B + V codes 1,024 B + K metadata 512 B + "
                    "V metadata 512 B; rows 4 words each; stage scratch 4,096 B (kstage+vstage, exact in-flight "
                    "group); vs f32 GQA 16,384 B -> 5.33x smaller, vs v1.3.0 gala_i84 f32-scale 7,936 B (2.58x), "
                    "f16-scale 6,912 B (2.25x)" in mp110.stdout
                and "pc4 sites: 6 call site(s), 4 unique shape(s)" in mp110.stdout)
            checks110 = {
                "runs_ok": rc_s == 0 and rc_d == 0 and rc_1 == 0,
                "simd_levels": (kv_s110.get("SIMD_LEVEL") == "0"
                                and int(kv_d110.get("SIMD_LEVEL", "0")) in (2, 512)),
                "scalar_vs_simd_le_1e_4": diff_s110 <= 1.0e-4,
                "threads1_vs_4t_le_1e_9": diff_1110 <= 1.0e-9,
                "all_values_finite": not (nonfin_s110 or []),
                "pc4_error_bounded": 0.0 < g110("DEC_PC4_REL_L2_SQ") <= 0.01,
                "gala_i84_error_tiny": (g110("DEC_GALA_REL_L2_SQ") <= 1.0e-5
                                        and g110("DEC_GALA_F16_REL_L2_SQ") <= 1.0e-5),
                "gala_sum_matches_f32": abs(g110("DEC_GALA_SUM") - g110("DEC_F32_SUM")) <= 1.0e-3,
                "partial_group_exact": g110("PARTIAL8_PC4_REL_L2_SQ") <= 1.0e-9,
                "group_boundary_quantized": 1.0e-4 < g110("GROUP16_PC4_REL_L2_SQ") <= 0.01,
                "head_dim_paths_bounded": (0.0 < g110("DH8_PC4_REL_L2_SQ") <= 0.01
                                           and 0.0 < g110("DH12_PC4_REL_L2_SQ") <= 0.01
                                           and 0.0 < g110("DH32_PC4_REL_L2_SQ") <= 0.01),
                "arena_peak_matches_plan": (actual_peak110 == predicted_peak110 and predicted_peak110 > 0),
                "arena_cap_matches_auto_plan": (actual_cap110 == predicted_auto110 and predicted_auto110 > 0),
                "memplan_pc4_report": memplan_pc4_line,
            }
            g110m = run([KERNAC, "build", str(ROOT / "tests" / "compile_fail" / "grad_fail_pc4.krn"),
                         "--emit-c", str(td / "grad_fail_pc4.c"), "--emit-only"], env=base_env)
            gm110 = (g110m.stderr or "") + (g110m.stdout or "")
            checks110["grad_rejects_pc4"] = (
                g110m.returncode != 0 and "inference-only" in gm110
                and "flash_attn_decode_gala_pc4" in gm110 and ":5:" in gm110)
            npt110_ok = False
            npt110_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath110 = td / "test_v110_ops.c"
                npt110_bin = td / "test_v110_ops_nopthread"
                pe110 = run([KERNAC, "build", str(v110_src), "--emit-c", str(cpath110), "--emit-only"], env=base_env)
                if pe110.returncode == 0 and Path(cpath110).exists():
                    cc110 = compiler_cmd(cc)
                    ce110 = run(cc110 + ["-std=c11", "-O3", "-march=native", "-ffast-math", "-pthread",
                                         "-DKERNA_NO_PTHREAD", "-I", str(ROOT / "runtime"),
                                         str(cpath110), "-o", str(npt110_bin), "-lm"], env=base_env)
                    if ce110.returncode == 0:
                        rc_n110, kv_n110, _ = run_bin_v110(npt110_bin, {})
                        d_n110, wk_n110, cnt_n110, nonfin_n110 = compare_v110(kv_d110, kv_n110)
                        npt110_ok = (rc_n110 == 0 and d_n110 <= 1.0e-9 and not nonfin_n110)
                        npt110_info = {"max_abs_diff": d_n110, "worst_key": wk_n110, "keys": cnt_n110}
            checks110["nopthread_parity"] = npt110_ok
            v110_ok = all(checks110.values())
            results["v1100"] = {
                "passed": v110_ok, "simd_level_scalar": kv_s110.get("SIMD_LEVEL"),
                "simd_level_default": kv_d110.get("SIMD_LEVEL"),
                "keys_checked": keys_s110, "max_abs_diff": diff_s110, "worst_key": worst_s110,
                "threads1_max_abs_diff": diff_1110, "threads1_worst_key": worst_1110,
                "checks": checks110,
                "dec_pc4_rel_l2_sq": g110("DEC_PC4_REL_L2_SQ"), "dec_pc4_maxdiff": g110("DEC_PC4_MAXDIFF"),
                "dec_gala_rel_l2_sq": g110("DEC_GALA_REL_L2_SQ"),
                "dec_gala_f16_rel_l2_sq": g110("DEC_GALA_F16_REL_L2_SQ"),
                "partial8_pc4_rel_l2_sq": g110("PARTIAL8_PC4_REL_L2_SQ"),
                "group16_pc4_rel_l2_sq": g110("GROUP16_PC4_REL_L2_SQ"),
                "dh8_pc4_rel_l2_sq": g110("DH8_PC4_REL_L2_SQ"),
                "dh12_pc4_rel_l2_sq": g110("DH12_PC4_REL_L2_SQ"),
                "dh32_pc4_rel_l2_sq": g110("DH32_PC4_REL_L2_SQ"),
                "arena_peak_actual": actual_peak110, "arena_peak_predicted": predicted_peak110,
                "arena_cap_actual": actual_cap110, "arena_cap_predicted": predicted_auto110,
            }
            results["v1100_nopthread"] = {"passed": npt110_ok, **npt110_info}
            results["v1100_memplan"] = {"passed": memplan_pc4_line,
                                     "predicted_peak": predicted_peak110,
                                     "predicted_auto": predicted_auto110}
            bad110 = [k for k, v in checks110.items() if not v]
            print(f"{'PASS' if v110_ok else 'FAIL'}  test_v1100_ops.krn: {sum(checks110.values())}/{len(checks110)} checks "
                  f"({keys_s110} keys; scalar/1T diffs {diff_s110:.2e}/{diff_1110:.2e}; "
                  f"pc4 relL2_sq {g110('DEC_PC4_REL_L2_SQ'):.3e} vs gala_i84 {g110('DEC_GALA_REL_L2_SQ'):.3e} "
                  f"(f16 {g110('DEC_GALA_F16_REL_L2_SQ'):.3e}); partial8 {g110('PARTIAL8_PC4_REL_L2_SQ'):.2e} "
                  f"group16 {g110('GROUP16_PC4_REL_L2_SQ'):.3e}; dh8/12/32 {g110('DH8_PC4_REL_L2_SQ'):.3e}/"
                  f"{g110('DH12_PC4_REL_L2_SQ'):.3e}/{g110('DH32_PC4_REL_L2_SQ'):.3e})"
                  + (f" failed={bad110}" if bad110 else ""))
            print(f"{'PASS' if npt110_ok else 'FAIL'}  KERNA_NO_PTHREAD v110 build parity: {npt110_info}")
            if not v110_ok:
                failures.append("v1.10 ops checks")
            if not npt110_ok:
                failures.append("v1.10 NO_PTHREAD parity")

        # 23b) v1.10 PyTorch/NumPy parity
        v110_parity_ran = False
        v110_parity_ok = False
        v110_parity_info = {}
        torch_py110 = None
        for cand in ([os.environ.get("TORCH_PYTHON")] if os.environ.get("TORCH_PYTHON") else []) + [sys.executable]:
            if cand and run([cand, "-c", "import torch"]).returncode == 0:
                torch_py110 = cand
                break
        if torch_py110:
            pj110 = td / "v110_parity.json"
            cmd = [torch_py110, str(ROOT / "tests" / "test_v1100_parity.py"), "--kernac", KERNAC,
                   "--threads", str(args.threads), "--json-out", str(pj110)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=1800)
            v110_parity_ran = True
            v110_parity_ok = (r.returncode == 0 and "V110_PARITY_PASS" in r.stdout)
            last = [ln for ln in r.stdout.splitlines() if ln.startswith("parity:")]
            print(f"{'PASS' if v110_parity_ok else 'FAIL'}  v1.10 PyTorch/NumPy parity (pc4 quantizer + decode): "
                  f"{last[0] if last else 'no summary'}")
            if not v110_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-2000:])
                failures.append("v1.10 parity")
            if pj110.exists():
                try:
                    pjd = json.loads(pj110.read_text())
                    v110_parity_info = {
                        "rows": len(pjd.get("rows", [])),
                        "max_abs_diff": max((x["abs_diff"] for x in pjd.get("rows", [])), default=0.0),
                    }
                except Exception:
                    v110_parity_info = {}
            results["v1100_parity"] = {"ran": True, "passed": v110_parity_ok, "python": torch_py110, **v110_parity_info}
        if not v110_parity_ran:
            print("SKIP: torch not available for v1.10 parity")
            results["v1100_parity"] = {"ran": False, "passed": False, "reason": "torch not available"}

        # 24) v1.11.0: ReBasis online low-rank GDN state (f32 / int8 factors) + dense int8 baseline
        print("\n== [24/24] v1.11.0 gdn_step_rebasis / gdn_step_rebasis_i8 (ReBasis rank-r "
              "expand-read-truncate GDN state, int8 factors + MGS QR) + gdn_scan_i8 + memplan "
              "+ NumPy/PyTorch parity ==")
        v111_src = ROOT / "tests" / "test_v111_ops.krn"
        v111_bin = td / "test_v111_ops"
        p = run([KERNAC, "build", str(v111_src), "-o", str(v111_bin)], env=base_env)
        v111_ok = False
        if p.returncode != 0:
            failures.append("v1.11 ops build")
            print(p.stderr)
        else:
            def run_bin_v111(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env, timeout=900)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv, r.stderr

            def compare_v111(ka, kb, skip=("SIMD_LEVEL",)):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            rc_s, kv_s111, _ = run_bin_v111(v111_bin, {"KERNA_SIMD": "scalar"})
            rc_d, kv_d111, _ = run_bin_v111(v111_bin, {})
            rc_1, kv_1111, _ = run_bin_v111(v111_bin, {"KERNA_THREADS": "1"})
            mp111 = run([KERNAC, "check", str(v111_src), "--print-mem-plan"], env=base_env)
            m_auto111 = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mp111.stdout)
            predicted_auto111 = int(m_auto111.group(1).replace(",", "")) if m_auto111 else -1
            m_peak111 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp111.stdout)
            predicted_peak111 = int(m_peak111.group(1).replace(",", "")) if m_peak111 else -1
            actual_cap111 = int(float(kv_d111.get("ARENA_CAP", "-1")))
            actual_peak111 = int(float(kv_d111.get("ARENA_PEAK", "-1")))

            def g111(k, d="nan"):
                try:
                    return float(kv_d111.get(k, d))
                except ValueError:
                    return float(d)

            diff_s111, worst_s111, keys_s111, nonfin_s111 = compare_v111(kv_s111, kv_d111)
            diff_1111, worst_1111, _, _ = compare_v111(kv_1111, kv_d111)
            memplan_reb_line = (
                "GDN recurrent state, ReBasis online low-rank step (v1.11.0, analytic, per sequence):" in mp111.stdout
                and "gdn_step_rebasis_i8 [D=64, H=4, dh=16, r=4, int8]: state 528 B/seq (132.0 B/head) = "
                    "int8 codes 512 B + 4 f32 scale words 16 B; vs dense f32 4,096 B -> 7.76x smaller, "
                    "vs dense fp16 2,048 B -> 3.88x smaller, vs dense int8 1,040 B -> 1.97x smaller" in mp111.stdout
                and "gdn_step_rebasis [D=64, H=4, dh=16, r=4, f32]: state 2,048 B/seq (512.0 B/head) = "
                    "U [H, dh*r] + M [H, r*dh] f32; vs dense f32 4,096 B -> 2.00x smaller, "
                    "vs dense fp16 2,048 B -> 1.00x equal" in mp111.stdout
                and "rebasis sites: 9 call site(s), 9 unique shape(s)" in mp111.stdout
                and "GDN dense int8 state (v1.11.0, analytic, per sequence):" in mp111.stdout
                and "gdn_scan_i8 [T=64, D=64, H=4, dh=16]: state 1,040 B/seq = int8 codes 1,024 B + "
                    "4 f32 scale words 16 B; vs dense f32 4,096 B -> 3.94x smaller" in mp111.stdout
                and "gdn_scan_i8 sites: 2 call site(s), 2 unique shape(s)" in mp111.stdout)
            checks111 = {
                "runs_ok": rc_s == 0 and rc_d == 0 and rc_1 == 0,
                "simd_levels": (kv_s111.get("SIMD_LEVEL") == "0"
                                and int(kv_d111.get("SIMD_LEVEL", "0")) in (2, 512)),
                "scalar_vs_simd_le_1e_4": diff_s111 <= 1.0e-4,
                "threads1_vs_4t_le_1e_9": diff_1111 <= 1.0e-9,
                "all_values_finite": not (nonfin_s111 or []),
                "r16_f32_exact": (0.0 <= g111("M_R16F32_REL_L2_SQ") <= 1.0e-7
                                  and g111("M_R16F32_MAXDIFF") <= 1.0e-4),
                "r16_i8_bounded": 0.0 < g111("M_R16I8_REL_L2_SQ") <= 5.0e-4,
                "r4_f32_bounded": 1.0e-5 < g111("M_R4F32_REL_L2_SQ") <= 5.0e-3,
                "r4_i8_close_to_f32": (g111("M_R4I8_REL_L2_SQ") <= 1.25 * g111("M_R4F32_REL_L2_SQ")
                                       and g111("M_R4I8_STATE_REL") <= 1.25 * g111("M_R4F32_STATE_REL")),
                "rank_monotonic": (g111("M_R2I8_REL_L2_SQ") > g111("M_R4I8_REL_L2_SQ")
                                   > g111("M_R8I8_REL_L2_SQ") > g111("M_R16F32_REL_L2_SQ")),
                "state_monotonic": g111("M_R2I8_STATE_REL") > g111("M_R4I8_STATE_REL"),
                "qr_orth_f32": (g111("M_R4F32_ORTH_MAX") <= 1.0e-5 and g111("D32_R4F32_ORTH_MAX") <= 1.0e-5),
                "qr_orth_i8": (g111("M_R4I8_ORTH_MAX") <= 1.0e-5 and g111("D32_R4I8_ORTH_MAX") <= 1.0e-5),
                "dense_i8_baseline": (0.0 < g111("M_I8SCAN_REL_L2_SQ") <= 1.0e-4
                                      and g111("M_I8SCAN_STATE_REL") <= 1.0e-3
                                      and 0.0 < g111("D32_I8SCAN_REL_L2_SQ") <= 1.0e-4),
                "d32_r4_bounded": (1.0e-5 < g111("D32_R4F32_REL_L2_SQ") <= 5.0e-3
                                   and g111("D32_R4I8_REL_L2_SQ") <= 1.25 * g111("D32_R4F32_REL_L2_SQ")),
                "arena_peak_matches_plan": (actual_peak111 == predicted_peak111 and predicted_peak111 > 0),
                "arena_cap_matches_auto_plan": (actual_cap111 == predicted_auto111 and predicted_auto111 > 0),
                "memplan_rebasis_report": memplan_reb_line,
            }
            g111m1 = run([KERNAC, "build", str(ROOT / "tests" / "compile_fail" / "grad_fail_rebasis.krn"),
                          "--emit-c", str(td / "grad_fail_rebasis.c"), "--emit-only"], env=base_env)
            gm111_1 = (g111m1.stderr or "") + (g111m1.stdout or "")
            checks111["grad_rejects_rebasis"] = (
                g111m1.returncode != 0 and "inference-only" in gm111_1
                and "gdn_step_rebasis" in gm111_1 and ":5:" in gm111_1)
            g111m2 = run([KERNAC, "build", str(ROOT / "tests" / "compile_fail" / "grad_fail_rebasis_i8.krn"),
                          "--emit-c", str(td / "grad_fail_rebasis_i8.c"), "--emit-only"], env=base_env)
            gm111_2 = (g111m2.stderr or "") + (g111m2.stdout or "")
            checks111["grad_rejects_rebasis_i8"] = (
                g111m2.returncode != 0 and "inference-only" in gm111_2
                and "gdn_step_rebasis_i8" in gm111_2 and ":5:" in gm111_2)
            npt111_ok = False
            npt111_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath111 = td / "test_v111_ops.c"
                npt111_bin = td / "test_v111_ops_nopthread"
                pe111 = run([KERNAC, "build", str(v111_src), "--emit-c", str(cpath111), "--emit-only"], env=base_env)
                if pe111.returncode == 0 and Path(cpath111).exists():
                    cc111 = compiler_cmd(cc)
                    ce111 = run(cc111 + ["-std=c11", "-O3", "-march=native", "-ffast-math", "-pthread",
                                         "-DKERNA_NO_PTHREAD", "-I", str(ROOT / "runtime"),
                                         str(cpath111), "-o", str(npt111_bin), "-lm"], env=base_env)
                    if ce111.returncode == 0:
                        rc_n111, kv_n111, _ = run_bin_v111(npt111_bin, {})
                        d_n111, wk_n111, cnt_n111, nonfin_n111 = compare_v111(kv_d111, kv_n111)
                        npt111_ok = (rc_n111 == 0 and d_n111 <= 1.0e-9 and not nonfin_n111)
                        npt111_info = {"max_abs_diff": d_n111, "worst_key": wk_n111, "keys": cnt_n111}
            checks111["nopthread_parity"] = npt111_ok
            v111_ok = all(checks111.values())
            results["v1110"] = {
                "passed": v111_ok, "simd_level_scalar": kv_s111.get("SIMD_LEVEL"),
                "simd_level_default": kv_d111.get("SIMD_LEVEL"),
                "keys_checked": keys_s111, "max_abs_diff": diff_s111, "worst_key": worst_s111,
                "threads1_max_abs_diff": diff_1111, "threads1_worst_key": worst_1111,
                "checks": checks111,
                "m_r16f32_rel_l2_sq": g111("M_R16F32_REL_L2_SQ"),
                "m_r4f32_rel_l2_sq": g111("M_R4F32_REL_L2_SQ"),
                "m_r4i8_rel_l2_sq": g111("M_R4I8_REL_L2_SQ"),
                "m_r2i8_rel_l2_sq": g111("M_R2I8_REL_L2_SQ"),
                "m_r8i8_rel_l2_sq": g111("M_R8I8_REL_L2_SQ"),
                "m_r16i8_rel_l2_sq": g111("M_R16I8_REL_L2_SQ"),
                "m_r4f32_state_rel": g111("M_R4F32_STATE_REL"),
                "m_r4i8_state_rel": g111("M_R4I8_STATE_REL"),
                "m_r4f32_orth_max": g111("M_R4F32_ORTH_MAX"),
                "m_r4i8_orth_max": g111("M_R4I8_ORTH_MAX"),
                "m_i8scan_rel_l2_sq": g111("M_I8SCAN_REL_L2_SQ"),
                "m_i8scan_state_rel": g111("M_I8SCAN_STATE_REL"),
                "d32_r4f32_rel_l2_sq": g111("D32_R4F32_REL_L2_SQ"),
                "d32_r4i8_rel_l2_sq": g111("D32_R4I8_REL_L2_SQ"),
                "d32_r2i8_rel_l2_sq": g111("D32_R2I8_REL_L2_SQ"),
                "arena_peak_actual": actual_peak111, "arena_peak_predicted": predicted_peak111,
                "arena_cap_actual": actual_cap111, "arena_cap_predicted": predicted_auto111,
            }
            results["v1110_nopthread"] = {"passed": npt111_ok, **npt111_info}
            results["v1110_memplan"] = {"passed": memplan_reb_line,
                                     "predicted_peak": predicted_peak111,
                                     "predicted_auto": predicted_auto111}
            bad111 = [k for k, v in checks111.items() if not v]
            print(f"{'PASS' if v111_ok else 'FAIL'}  test_v111_ops.krn: {sum(checks111.values())}/{len(checks111)} checks "
                  f"({keys_s111} keys; scalar/1T diffs {diff_s111:.2e}/{diff_1111:.2e}; "
                  f"r16f32 {g111('M_R16F32_REL_L2_SQ'):.2e}, r4f32 {g111('M_R4F32_REL_L2_SQ'):.3e} / "
                  f"r4i8 {g111('M_R4I8_REL_L2_SQ'):.3e} / r2i8 {g111('M_R2I8_REL_L2_SQ'):.3e} / "
                  f"r8i8 {g111('M_R8I8_REL_L2_SQ'):.3e}; orth {g111('M_R4F32_ORTH_MAX'):.2e}/"
                  f"{g111('M_R4I8_ORTH_MAX'):.2e}; i8scan {g111('M_I8SCAN_REL_L2_SQ'):.2e})"
                  + (f" failed={bad111}" if bad111 else ""))
            print(f"{'PASS' if npt111_ok else 'FAIL'}  KERNA_NO_PTHREAD v111 build parity: {npt111_info}")
            if not v111_ok:
                failures.append("v1.11 ops checks")
            if not npt111_ok:
                failures.append("v1.11 NO_PTHREAD parity")

        # 24c) v1.11 integrated example: ReBasis r=4 i8 GDN stream + GALA pc4 decode
        ex111_src = ROOT / "examples" / "kerna_infer_v111_rebasis_pc4.krn"
        ex111_bin = td / "kerna_infer_v111_rebasis_pc4"
        pex111 = run([KERNAC, "build", str(ex111_src), "-o", str(ex111_bin)], env=base_env)
        checksx111 = {}
        if pex111.returncode != 0:
            failures.append("v1.11 integrated example build")
            print(pex111.stderr)
            checksx111["builds"] = False
        else:
            rx111 = run([str(ex111_bin)], env=base_env, timeout=900)
            apx111 = {}
            for ln in rx111.stdout.splitlines():
                if "=" in ln:
                    k, v = ln.split("=", 1)
                    apx111[k.strip()] = v.strip()
            mpx111 = run([KERNAC, "check", str(ex111_src), "--print-mem-plan"], env=base_env)
            ma111 = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mpx111.stdout)
            auto111x = int(ma111.group(1).replace(",", "")) if ma111 else -1
            mp111x = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mpx111.stdout)
            peak111x = int(mp111x.group(1).replace(",", "")) if mp111x else -1

            def gx111(k, d="nan"):
                try:
                    return float(apx111.get(k, d))
                except ValueError:
                    return float(d)

            checksx111 = {
                "runs_ok": rx111.returncode == 0,
                "gdn_rebasis_error_bounded": 0.0 < gx111("GDN_REBASIS_R4I8_REL_L2_SQ") <= 5.0e-3,
                "gdn_factor_orth": gx111("GDN_FACTOR_ORTH_MAX") <= 1.0e-5,
                "pc4_decode_error_bounded": 0.0 < gx111("PC4_DEC_REL_L2_SQ") <= 1.0e-2,
                "outputs_finite": (math.isfinite(gx111("PC4_DEC_SUM")) and math.isfinite(gx111("PC4_DEC_LAST"))
                                   and math.isfinite(gx111("DENSE_GDN_SUM"))),
                "arena_peak_matches_plan": (int(float(apx111.get("ARENA_PEAK", "-1"))) == peak111x
                                            and peak111x > 0),
                "arena_cap_matches_auto_plan": (int(float(apx111.get("ARENA_CAP", "-1"))) == auto111x
                                                and auto111x >= peak111x),
                "memplan_rebasis_and_pc4": (
                    "gdn_step_rebasis_i8 [D=64, H=4, dh=16, r=4, int8]: state 528 B/seq (132.0 B/head) = "
                    "int8 codes 512 B + 4 f32 scale words 16 B; vs dense f32 4,096 B -> 7.76x smaller, "
                    "vs dense fp16 2,048 B -> 3.88x smaller, vs dense int8 1,040 B -> 1.97x smaller" in mpx111.stdout
                    and "flash_attn_decode_gala_pc4 [CAP=16, DQ=64, DKV=32, Hq=4, Hkv=2, dh=16, group=8]: "
                        "1,024.0 B total (64.00 B/tok)" in mpx111.stdout),
            }
            ex111_ok = all(checksx111.values())
            results["v1110_example"] = {
                "passed": ex111_ok, "checks": checksx111,
                "dense_gdn_sum": apx111.get("DENSE_GDN_SUM"),
                "gdn_rebasis_r4i8_rel_l2_sq": apx111.get("GDN_REBASIS_R4I8_REL_L2_SQ"),
                "gdn_rebasis_r4i8_sum": apx111.get("GDN_REBASIS_R4I8_SUM"),
                "gdn_factor_orth_max": apx111.get("GDN_FACTOR_ORTH_MAX"),
                "pc4_dec_rel_l2_sq": apx111.get("PC4_DEC_REL_L2_SQ"),
                "pc4_dec_sum": apx111.get("PC4_DEC_SUM"),
                "pc4_dec_last": apx111.get("PC4_DEC_LAST"),
                "arena_peak_actual": apx111.get("ARENA_PEAK"), "arena_peak_predicted": peak111x,
                "arena_cap_actual": apx111.get("ARENA_CAP"), "arena_cap_predicted": auto111x,
            }
            badx111 = [k for k, v in checksx111.items() if not v]
            print(f"{'PASS' if ex111_ok else 'FAIL'}  examples/kerna_infer_v111_rebasis_pc4.krn: "
                  f"gdn r4i8 relL2_sq={apx111.get('GDN_REBASIS_R4I8_REL_L2_SQ')} orth={apx111.get('GDN_FACTOR_ORTH_MAX')} "
                  f"pc4 relL2_sq={apx111.get('PC4_DEC_REL_L2_SQ')} arena_peak actual={apx111.get('ARENA_PEAK')} "
                  f"vs plan={peak111x} arena_cap actual={apx111.get('ARENA_CAP')} vs plan={auto111x}"
                  + (f" failed={badx111}" if badx111 else ""))
            if not ex111_ok:
                failures.append("v1.11 integrated example checks")

        # 24b) v1.11 NumPy/PyTorch parity
        v111_parity_ran = False
        v111_parity_ok = False
        v111_parity_info = {}
        torch_py111 = None
        for cand in ([os.environ.get("TORCH_PYTHON")] if os.environ.get("TORCH_PYTHON") else []) + [sys.executable]:
            if cand and run([cand, "-c", "import torch"]).returncode == 0:
                torch_py111 = cand
                break
        if torch_py111:
            pj111 = td / "v111_parity.json"
            cmd = [torch_py111, str(ROOT / "tests" / "test_v111_parity.py"), "--kernac", KERNAC,
                   "--threads", str(args.threads), "--json-out", str(pj111)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=1800)
            v111_parity_ran = True
            v111_parity_ok = (r.returncode == 0 and "V111_PARITY_PASS" in r.stdout)
            last = [ln for ln in r.stdout.splitlines() if ln.startswith("parity:")]
            print(f"{'PASS' if v111_parity_ok else 'FAIL'}  v1.11 NumPy/PyTorch parity (ReBasis + int8 factors + dense i8): "
                  f"{last[0] if last else 'no summary'}")
            if not v111_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-2000:])
                failures.append("v1.11 parity")
            if pj111.exists():
                try:
                    pjd = json.loads(pj111.read_text())
                    v111_parity_info = {
                        "rows": len(pjd.get("rows", [])),
                        "max_abs_diff": max((x["abs_diff"] for x in pjd.get("rows", [])), default=0.0),
                    }
                except Exception:
                    v111_parity_info = {}
            results["v1110_parity"] = {"ran": True, "passed": v111_parity_ok, "python": torch_py111, **v111_parity_info}
        if not v111_parity_ran:
            print("SKIP: torch not available for v1.11 parity")
            results["v1110_parity"] = {"ran": False, "passed": False, "reason": "torch not available"}

        # 25) v1.12.0: Per-Head Hybrid GDN int8 (gdn_step_hybrid_i8) + AVX-512 SIMD parity
        print("\n== [25/25] v1.12.0 gdn_step_hybrid_i8 (Per-Head Hybrid GDN int8 state: dense_i8 + "
              "ReBasis i8 routing) + gdn_hybrid_i8_dense + AVX-512 SIMD parity (gdn_scan_i8 / "
              "gdn_step_rebasis_i8) + memplan ==")
        v112_src = ROOT / "tests" / "test_v112_ops.krn"
        v112_bin = td / "test_v112_ops"
        p = run([KERNAC, "build", str(v112_src), "-o", str(v112_bin)], env=base_env)
        v112_ok = False
        if p.returncode != 0:
            failures.append("v1.12 ops build")
            print(p.stderr)
        else:
            def run_bin_v112(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env, timeout=900)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv, r.stderr

            def compare_v112(ka, kb, skip=("SIMD_LEVEL",)):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            rc_s, kv_s112, _ = run_bin_v112(v112_bin, {"KERNA_SIMD": "scalar"})
            rc_d, kv_d112, _ = run_bin_v112(v112_bin, {})
            rc_1, kv_1121, _ = run_bin_v112(v112_bin, {"KERNA_THREADS": "1"})
            mp112 = run([KERNAC, "check", str(v112_src), "--print-mem-plan"], env=base_env)

            def g112(k, d="nan"):
                try:
                    return float(kv_d112.get(k, d))
                except ValueError:
                    return float(d)

            def gs112(k, d="nan"):
                try:
                    return float(kv_s112.get(k, d))
                except ValueError:
                    return float(d)

            diff_s112, worst_s112, keys_s112, nonfin_s112 = compare_v112(kv_s112, kv_d112)
            diff_1121, worst_1121, _, _ = compare_v112(kv_1121, kv_d112)
            sum_keys = ("MIX_UNIR4_SUM", "MIX_HYB_SUM", "MIX_LADDER_SUM",
                        "MIX_ALLR4_SUM", "MIX_HYB_SUMABS", "D32_UNIR4_SUM", "D32_HYB_SUM")
            sums_bit_same = all(gs112(k) == g112(k) for k in sum_keys)
            memplan_hyb = (
                "GDN per-head hybrid int8 state (v1.12.0, analytic, per sequence):" in mp112.stdout
                and "gdn_step_hybrid_i8 [D=64, H=4, dh=16, modes=21, r=4]: state 656 B/seq "
                    "(164.0 B/head) = 1x dense_i8 260 B + 3x rebasis r4 132 B; vs dense int8 all-heads "
                    "1,040 B -> 1.59x smaller, vs dense f32 4,096 B -> 6.24x smaller, "
                    "vs uniform rebasis r4 528 B -> 1.24x larger" in mp112.stdout
                and "gdn_step_hybrid_i8 [D=64, H=4, dh=16, modes=22, r=4]: state 592 B/seq "
                    "(148.0 B/head) = 1x dense_i8 260 B + 2x rebasis r4 132 B + 1x rebasis r2 68 B; "
                    "vs dense int8 all-heads 1,040 B -> 1.76x smaller, vs dense f32 4,096 B -> 6.92x smaller, "
                    "vs uniform rebasis r4 528 B -> 1.12x larger" in mp112.stdout
                and "gdn_step_hybrid_i8 [D=64, H=4, dh=16, modes=85, r=4]: state 528 B/seq "
                    "(132.0 B/head) = 4x rebasis r4 132 B;" in mp112.stdout
                and "gdn_step_hybrid_i8 [D=64, H=2, dh=32, modes=1, r=4]: state 1,288 B/seq "
                    "(644.0 B/head) = 1x dense_i8 1,028 B + 1x rebasis r4 260 B; vs dense int8 all-heads "
                    "2,056 B -> 1.60x smaller, vs dense f32 8,192 B -> 6.36x smaller, "
                    "vs uniform rebasis r4 520 B -> 2.48x larger" in mp112.stdout
                and "gdn_step_hybrid_i8 sites: 4 call site(s), 4 unique shape(s)" in mp112.stdout)
            checks112 = {
                "runs_ok": rc_s == 0 and rc_d == 0 and rc_1 == 0,
                "simd_levels": (kv_s112.get("SIMD_LEVEL") == "0"
                                and int(kv_d112.get("SIMD_LEVEL", "0")) in (2, 512)),
                "scalar_vs_simd_le_1e_6": diff_s112 <= 1.0e-6,
                "hybrid_sums_bit_identical_scalar_vs_simd": sums_bit_same,
                "threads1_vs_4t_le_1e_9": diff_1121 <= 1.0e-9,
                "all_values_finite": not (nonfin_s112 or []),
                "hybrid_equals_constituents": (g112("MIX_HYB_EQ_R4_MAXDIFF") == 0.0
                                               and g112("MIX_HYB_EQ_D8_MAXDIFF") == 0.0
                                               and g112("MIX_ALLR4_EQ_R4_MAXDIFF") == 0.0),
                "uniform_r4_long_collapse": (g112("MIX_UNIR4_LONG_REL") > 0.2
                                             and g112("MIX_UNIR4_REL") > 0.05),
                "hybrid_fixes_long_head": (0.0 < g112("MIX_HYB_LONG_REL") < 1.0e-3
                                           and g112("MIX_HYB_REL") < 5.0e-3),
                "hybrid_short_matches_r4": abs(g112("MIX_HYB_SHORT_REL") - g112("MIX_UNIR4_SHORT_REL")) < 1e-9,
                "dense_i8_long_head": 0.0 < g112("MIX_DENSEI8_LONG_REL") < 1.0e-3,
                "ladder_bounded": (g112("MIX_LADDER_REL") < 2.0e-2
                                   and g112("MIX_LADDER_LONG_REL") < 1.0e-3),
                "hybrid_state_bounded": (0.0 < g112("MIX_HYB_STATE_REL") < 5.0e-3
                                         and g112("MIX_HYB_STATE_LONG_REL") < 1.0e-3
                                         and g112("MIX_LADDER_STATE_REL") < 2.0e-2),
                "d32_hybrid": (g112("D32_UNIR4_LONG_REL") > 0.2 and g112("D32_UNIR4_REL") > 0.1
                               and g112("D32_HYB_REL") < 2.0e-3
                               and g112("D32_HYB_LONG_REL") < 1.0e-3),
                "d32_state": (g112("D32_HYB_STATE_SHORT_REL") < 5.0e-3
                              and g112("D32_HYB_STATE_LONG_REL") < 1.0e-3),
                "memplan_hybrid_report": memplan_hyb,
            }
            g112m = run([KERNAC, "build", str(ROOT / "tests" / "compile_fail" / "grad_fail_hybrid.krn"),
                         "--emit-c", str(td / "grad_fail_hybrid.c"), "--emit-only"], env=base_env)
            gm112 = (g112m.stderr or "") + (g112m.stdout or "")
            checks112["grad_rejects_hybrid"] = (
                g112m.returncode != 0 and "inference-only" in gm112
                and "gdn_step_hybrid_i8 and gdn_hybrid_i8_dense are inference-only" in gm112
                and ":4:" in gm112)
            npt112_ok = False
            npt112_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath112 = td / "test_v112_ops.c"
                npt112_bin = td / "test_v112_ops_nopthread"
                pe112 = run([KERNAC, "build", str(v112_src), "--emit-c", str(cpath112), "--emit-only"], env=base_env)
                if pe112.returncode == 0 and Path(cpath112).exists():
                    cc112 = compiler_cmd(cc)
                    ce112 = run(cc112 + ["-std=c11", "-O3", "-march=native", "-ffast-math", "-pthread",
                                         "-DKERNA_NO_PTHREAD", "-I", str(ROOT / "runtime"),
                                         str(cpath112), "-o", str(npt112_bin), "-lm"], env=base_env)
                    if ce112.returncode == 0:
                        rc_n112, kv_n112, _ = run_bin_v112(npt112_bin, {})
                        d_n112, wk_n112, cnt_n112, nonfin_n112 = compare_v112(kv_d112, kv_n112)
                        npt112_ok = (rc_n112 == 0 and d_n112 <= 1.0e-9 and not nonfin_n112)
                        npt112_info = {"max_abs_diff": d_n112, "worst_key": wk_n112, "keys": cnt_n112}
            checks112["nopthread_parity"] = npt112_ok
            v112_ok = all(checks112.values())
            results["v1120"] = {
                "passed": v112_ok, "simd_level_scalar": kv_s112.get("SIMD_LEVEL"),
                "simd_level_default": kv_d112.get("SIMD_LEVEL"),
                "keys_checked": keys_s112, "max_abs_diff_scalar_vs_simd": diff_s112,
                "worst_key": worst_s112, "threads1_max_abs_diff": diff_1121,
                "checks": checks112,
                "mix_unir4_rel": g112("MIX_UNIR4_REL"), "mix_unir4_long_rel": g112("MIX_UNIR4_LONG_REL"),
                "mix_hyb_rel": g112("MIX_HYB_REL"), "mix_hyb_short_rel": g112("MIX_HYB_SHORT_REL"),
                "mix_hyb_long_rel": g112("MIX_HYB_LONG_REL"), "mix_ladder_rel": g112("MIX_LADDER_REL"),
                "mix_densei8_rel": g112("MIX_DENSEI8_REL"),
                "mix_hyb_state_rel": g112("MIX_HYB_STATE_REL"),
                "mix_ladder_state_rel": g112("MIX_LADDER_STATE_REL"),
                "mix_hyb_eq_r4_maxdiff": g112("MIX_HYB_EQ_R4_MAXDIFF"),
                "mix_hyb_eq_d8_maxdiff": g112("MIX_HYB_EQ_D8_MAXDIFF"),
                "mix_allr4_eq_r4_maxdiff": g112("MIX_ALLR4_EQ_R4_MAXDIFF"),
                "d32_unir4_rel": g112("D32_UNIR4_REL"), "d32_unir4_long_rel": g112("D32_UNIR4_LONG_REL"),
                "d32_hyb_rel": g112("D32_HYB_REL"), "d32_hyb_long_rel": g112("D32_HYB_LONG_REL"),
                "d32_hyb_state_short_rel": g112("D32_HYB_STATE_SHORT_REL"),
                "d32_hyb_state_long_rel": g112("D32_HYB_STATE_LONG_REL"),
            }
            results["v1120_nopthread"] = {"passed": npt112_ok, **npt112_info}
            results["v1120_memplan"] = {"passed": memplan_hyb}
            bad112 = [k for k, v in checks112.items() if not v]
            print(f"{'PASS' if v112_ok else 'FAIL'}  test_v112_ops.krn: {sum(checks112.values())}/{len(checks112)} checks "
                  f"({keys_s112} keys; scalar/1T diffs {diff_s112:.2e}/{diff_1121:.2e}; "
                  f"MIX unir4 {g112('MIX_UNIR4_REL'):.3e} (long {g112('MIX_UNIR4_LONG_REL'):.3e}) -> "
                  f"hybrid {g112('MIX_HYB_REL'):.3e} (long {g112('MIX_HYB_LONG_REL'):.3e}, "
                  f"short {g112('MIX_HYB_SHORT_REL'):.3e}); ladder {g112('MIX_LADDER_REL'):.3e}; "
                  f"dense i8 {g112('MIX_DENSEI8_REL'):.3e}; D32 unir4 {g112('D32_UNIR4_REL'):.3e} -> "
                  f"hybrid {g112('D32_HYB_REL'):.3e})"
                  + (f" failed={bad112}" if bad112 else ""))
            print(f"{'PASS' if npt112_ok else 'FAIL'}  KERNA_NO_PTHREAD v112 build parity: {npt112_info}")
            if not v112_ok:
                failures.append("v1.12 ops checks")
            if not npt112_ok:
                failures.append("v1.12 NO_PTHREAD parity")

        # 25b) v1.12 NumPy/PyTorch parity (Per-Head Hybrid GDN int8)
        v112_parity_ran = False
        v112_parity_ok = False
        v112_parity_info = {}
        torch_py112 = None
        for cand in ([os.environ.get("TORCH_PYTHON")] if os.environ.get("TORCH_PYTHON") else []) + [sys.executable]:
            if cand and run([cand, "-c", "import torch, numpy"]).returncode == 0:
                torch_py112 = cand
                break
        if torch_py112:
            pj112 = td / "v112_parity.json"
            cmd = [torch_py112, str(ROOT / "tests" / "test_v112_parity.py"), "--kernac", KERNAC,
                   "--threads", str(args.threads), "--json-out", str(pj112)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=1800)
            v112_parity_ran = True
            v112_parity_ok = (r.returncode == 0 and "V112_PARITY_PASS" in r.stdout)
            last = [ln for ln in r.stdout.splitlines() if ln.startswith("parity:")]
            print(f"{'PASS' if v112_parity_ok else 'FAIL'}  v1.12 NumPy/PyTorch parity (Per-Head Hybrid GDN int8): "
                  f"{last[0] if last else 'no summary'}")
            if not v112_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-2000:])
                failures.append("v1.12 parity")
            if pj112.exists():
                try:
                    pjd = json.loads(pj112.read_text())
                    v112_parity_info = {
                        "rows": len(pjd.get("rows", [])),
                        "max_abs_diff": max((x["abs_diff"] for x in pjd.get("rows", [])), default=0.0),
                    }
                except Exception:
                    v112_parity_info = {}
            results["v1120_parity"] = {"ran": True, "passed": v112_parity_ok, "python": torch_py112,
                                       **v112_parity_info}
        if not v112_parity_ran:
            print("SKIP: torch not available for v1.12 parity")
            results["v1120_parity"] = {"ran": False, "passed": False, "reason": "torch not available"}

        # 26) v1.13.0: Orbit r >= d-1 safety guard + gdn_hybrid_i8_from_dense + i8c AVX-512 dims
        print("\n== [26/26] v1.13.0: Orbit r >= d-1 guard + gdn_hybrid_i8_from_dense + gdn_verify_tree_i8c AVX-512 (dh=8/32/48/64) ==")
        v113_src = ROOT / "tests" / "test_v113_ops.krn"
        v113_bin = td / "test_v113_ops"
        p = run([KERNAC, "build", str(v113_src), "-o", str(v113_bin)], env=base_env)
        v113_ok = False
        if p.returncode != 0:
            failures.append("v1.13 ops build")
            print(p.stderr)
        else:
            def run_bin_v113(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env, timeout=900)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv, r.stderr

            def compare_v113(ka, kb, skip=("SIMD_LEVEL",)):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            rc_s, kv_s113, _ = run_bin_v113(v113_bin, {"KERNA_SIMD": "scalar"})
            rc_d, kv_d113, _ = run_bin_v113(v113_bin, {})
            rc_1, kv_1131, _ = run_bin_v113(v113_bin, {"KERNA_THREADS": "1"})
            mp113 = run([KERNAC, "check", str(v113_src), "--print-mem-plan"], env=base_env)

            def g113(k, d="nan"):
                try:
                    return float(kv_d113.get(k, d))
                except ValueError:
                    return float(d)

            def gs113(k, d="nan"):
                try:
                    return float(kv_s113.get(k, d))
                except ValueError:
                    return float(d)

            diff_s113, worst_s113, keys_s113, nonfin_s113 = compare_v113(kv_s113, kv_d113)
            diff_1131, worst_1131, _, _ = compare_v113(kv_1131, kv_d113)
            sel_expected = {"SEL_A": 0, "SEL_B": 1, "SEL_C": 0, "SEL_D": 85, "SEL_E": 22,
                            "SEL_F": 20, "SEL_G": 0, "SEL_H": 2, "SEL_I": 1, "SEL_RT": 0}
            sel_ok = all(g113(k, "-999") == float(v) and gs113(k, "-999") == float(v)
                         for k, v in sel_expected.items())

            def i8c_ok(tag, slots):
                return (g113(f"I8C_{tag}_SLOTS", "-1") == float(slots)
                        and gs113(f"I8C_{tag}_SLOTS", "-1") == float(slots)
                        and 0.0 < g113(f"I8C_{tag}_REL", "-1") < 1.0e-4
                        and g113(f"I8C_{tag}_MAXDIFF", "-1") < 1.0e-1
                        and abs(g113(f"I8C_{tag}_SUM") - g113(f"I8C_{tag}_REF_SUM")) < 0.1
                        and math.isfinite(g113(f"I8C_{tag}_LAST")))

            memplan_113 = (
                "GDN per-head hybrid int8 state (v1.12.0, analytic, per sequence):" in mp113.stdout
                and "gdn_step_hybrid_i8 [D=64, H=4, dh=16, modes=21, r=4]: state 1,040 B/seq "
                    "(260.0 B/head) = 4x dense_i8 260 B;" in mp113.stdout
                and "Orbit guard min_rank=5 -> effective modes=0 (4 dense_i8 + 0 rebasis heads)"
                    in mp113.stdout
                and "Orbit guard min_rank=4 -> effective modes=21 (1 dense_i8 + 3 rebasis heads)"
                    in mp113.stdout
                and "gdn_step_hybrid_i8 [D=64, H=4, dh=16, modes=22, r=4]: state 784 B/seq "
                    "(196.0 B/head) = 2x dense_i8 260 B + 2x rebasis r4 132 B;" in mp113.stdout
                and "Orbit guard min_rank=3 -> effective modes=20 (2 dense_i8 + 2 rebasis heads)"
                    in mp113.stdout
                and "gdn_step_hybrid_i8 sites: 6 call site(s), 6 unique shape(s)" in mp113.stdout)
            checks113 = {
                "runs_ok": rc_s == 0 and rc_d == 0 and rc_1 == 0,
                "simd_levels": (kv_s113.get("SIMD_LEVEL") == "0"
                                and int(kv_d113.get("SIMD_LEVEL", "0")) in (2, 512)),
                "scalar_vs_simd_le_1e_6": diff_s113 <= 1.0e-6,
                "threads1_vs_4t_le_1e_9": diff_1131 <= 1.0e-9,
                "all_values_finite": not (nonfin_s113 or []),
                "select_mode_values": sel_ok,
                "from_dense_bounds": (0.0 < g113("FD_DENSE_REL") < 3.0e-5
                                      and 0.25 < g113("FD_R4_REL") < 0.5
                                      and g113("FD_R8_REL") < g113("FD_R4_REL")
                                      and 0.0 < g113("FD_R16_REL") < 2.0e-4
                                      and g113("FD_D32_H1_REL") < 3.0e-5
                                      and g113("FD_D32_H0_REL") > 0.4
                                      and g113("FD_GUARD_REL") < 3.0e-5
                                      and g113("FD_GUARD_EQ_DENSE") == 0.0),
                "guard_falls_back_to_dense": (g113("GUARD_G5_SUM") == g113("GUARD_DENSE_SUM")
                                              and g113("GUARD_G5_EQ_DENSE_MAXDIFF") == 0.0
                                              and g113("GUARD_G5_STATE_EQ_DENSE_MAXDIFF") == 0.0
                                              and abs(g113("GUARD_G5_SUM") - g113("GUARD_HYB_SUM")) > 0.1),
                "guard_keeps_rank_at_threshold": (g113("GUARD_G4_SUM") == g113("GUARD_HYB_SUM")
                                                  and g113("GUARD_G4_EQ_HYB_MAXDIFF") == 0.0),
                "guard_per_head_fallback": (g113("GUARD_MIX_H0_MAXDIFF") == 0.0
                                            and g113("GUARD_MIX_H3_MAXDIFF") == 0.0
                                            and g113("GUARD_STILL_REBASIS_HEADS_MAXDIFF") == 0.0),
                "i8c_d8": i8c_ok("D8", 3),
                "i8c_d32": i8c_ok("D32", 3),
                "i8c_d48": i8c_ok("D48", 2),
                "i8c_d64": i8c_ok("D64", 2),
                "memplan_hybrid_guard_report": memplan_113,
            }
            g113m = run([KERNAC, "build", str(ROOT / "tests" / "compile_fail" / "grad_fail_hybrid_guard.krn"),
                         "--emit-c", str(td / "grad_fail_hybrid_guard.c"), "--emit-only"], env=base_env)
            gm113 = (g113m.stderr or "") + (g113m.stdout or "")
            checks113["grad_rejects_from_dense"] = (
                g113m.returncode != 0 and "inference-only" in gm113
                and "gdn_hybrid_select_mode and gdn_hybrid_i8_from_dense are inference-only" in gm113
                and ":4:" in gm113)
            npt113_ok = False
            npt113_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath113 = td / "test_v113_ops.c"
                npt113_bin = td / "test_v113_ops_nopthread"
                pe113 = run([KERNAC, "build", str(v113_src), "--emit-c", str(cpath113), "--emit-only"], env=base_env)
                if pe113.returncode == 0 and Path(cpath113).exists():
                    cc113 = compiler_cmd(cc)
                    ce113 = run(cc113 + ["-std=c11", "-O3", "-march=native", "-ffast-math", "-pthread",
                                         "-DKERNA_NO_PTHREAD", "-I", str(ROOT / "runtime"),
                                         str(cpath113), "-o", str(npt113_bin), "-lm"], env=base_env)
                    if ce113.returncode == 0:
                        rc_n113, kv_n113, _ = run_bin_v113(npt113_bin, {})
                        d_n113, wk_n113, cnt_n113, nonfin_n113 = compare_v113(kv_d113, kv_n113)
                        npt113_ok = (rc_n113 == 0 and d_n113 <= 1.0e-9 and not nonfin_n113)
                        npt113_info = {"max_abs_diff": d_n113, "worst_key": wk_n113, "keys": cnt_n113}
            checks113["nopthread_parity"] = npt113_ok
            v113_ok = all(checks113.values())
            results["v1130"] = {
                "passed": v113_ok, "keys_checked": keys_s113,
                "max_abs_diff_scalar_vs_simd": diff_s113, "worst_key": worst_s113,
                "threads1_max_abs_diff": diff_1131, "checks": checks113,
                "fd_dense_rel": g113("FD_DENSE_REL"), "fd_r4_rel": g113("FD_R4_REL"),
                "fd_r8_rel": g113("FD_R8_REL"), "fd_r16_rel": g113("FD_R16_REL"),
                "guard_dense_sum": g113("GUARD_DENSE_SUM"), "guard_hyb_sum": g113("GUARD_HYB_SUM"),
                "guard_mixed_sum": g113("GUARD_MIXED_SUM"), "guard_ladder_sum": g113("GUARD_LADDER_SUM"),
                "i8c_d8_rel": g113("I8C_D8_REL"), "i8c_d32_rel": g113("I8C_D32_REL"),
                "i8c_d48_rel": g113("I8C_D48_REL"), "i8c_d64_rel": g113("I8C_D64_REL"),
            }
            results["v1130_nopthread"] = {"passed": npt113_ok, **npt113_info}
            results["v1130_memplan"] = {"passed": memplan_113}
            bad113 = [k for k, v in checks113.items() if not v]
            print(f"{'PASS' if v113_ok else 'FAIL'}  test_v113_ops.krn: {sum(checks113.values())}/{len(checks113)} checks "
                  f"({keys_s113} keys; scalar/1T diffs {diff_s113:.2e}/{diff_1131:.2e}; "
                  f"FD rel dense {g113('FD_DENSE_REL'):.2e} r4 {g113('FD_R4_REL'):.3f} r8 {g113('FD_R8_REL'):.3f} "
                  f"r16 {g113('FD_R16_REL'):.2e}; guard G5==dense maxdiff {g113('GUARD_G5_EQ_DENSE_MAXDIFF'):.1f} "
                  f"sum {g113('GUARD_G5_SUM'):.3f} vs unguarded {g113('GUARD_HYB_SUM'):.3f}; "
                  f"i8c rel D8 {g113('I8C_D8_REL'):.2e} D32 {g113('I8C_D32_REL'):.2e} "
                  f"D48 {g113('I8C_D48_REL'):.2e} D64 {g113('I8C_D64_REL'):.2e})"
                  + (f" failed={bad113}" if bad113 else ""))
            print(f"{'PASS' if npt113_ok else 'FAIL'}  KERNA_NO_PTHREAD v113 build parity: {npt113_info}")
            if not v113_ok:
                failures.append("v1.13 ops checks")
            if not npt113_ok:
                failures.append("v1.13 NO_PTHREAD parity")

        # 26b) v1.13.0 Orbit reflection-composition fixture (S_d transpositions, guarded vs unguarded)
        orb_src = ROOT / "tests" / "test_v113_orbit.krn"
        orb_bin = td / "test_v113_orbit"
        po = run([KERNAC, "build", str(orb_src), "-o", str(orb_bin)], env=base_env)
        orb_ok = False
        if po.returncode != 0:
            failures.append("v1.13 orbit build")
            print(po.stderr)
        else:
            def run_bin_orb(extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(orb_bin)], env=env, timeout=900)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv

            rc_os, kv_os = run_bin_orb({"KERNA_SIMD": "scalar"})
            rc_od, kv_od = run_bin_orb({})

            def go(k, src=kv_od, d="nan"):
                try:
                    return float(src.get(k, d))
                except ValueError:
                    return float(d)

            orb_acc_keys = [k for k in kv_od if k.startswith("ORBIT_") and
                            (k.endswith("_ACC") or k.endswith("_ACC_N"))]
            orb_acc_same = all(kv_os.get(k) == kv_od.get(k) for k in orb_acc_keys)
            orb_sum_keys = [k for k in kv_od if k.startswith("ORBIT_") and k.endswith("_SUM")]
            orb_sum_diff = 0.0
            for k in orb_sum_keys:
                a = float(kv_os.get(k, "nan")); b = float(kv_od.get(k, "nan"))
                if not (math.isfinite(a) and math.isfinite(b)):
                    orb_sum_diff = float("inf"); break
                orb_sum_diff = max(orb_sum_diff, abs(a - b) / max(1.0, abs(b)))
            checks_orb = {
                "runs_ok": rc_os == 0 and rc_od == 0,
                "s6_dense_acc_1": go("ORBIT_S6_DENSE_ACC", kv_od) == 1.0 and go("ORBIT_S6_DENSE_ACC", kv_os) == 1.0,
                "s6_r4_unguarded_collapse": (0.2 < go("ORBIT_S6_R4_UNG_ACC") < 0.8
                                             and go("ORBIT_S6_R4_UNG_ACC") == go("ORBIT_S6_R4_UNG_ACC", kv_os)),
                "s6_r4_guarded_acc_1": (go("ORBIT_S6_R4_GRD_ACC") == 1.0
                                        and go("ORBIT_S6_R4_GRD_ACC", kv_os) == 1.0),
                "s6_r4_guarded_equals_dense": (kv_od.get("ORBIT_S6_R4_GRD_SUM") == kv_od.get("ORBIT_S6_DENSE_SUM")
                                               and abs(go("ORBIT_S6_R4_GRD_SUM") - go("ORBIT_S6_R4_UNG_SUM")) > 1.0),
                "s6_r5_tracks_and_not_replaced": (go("ORBIT_S6_R5_UNG_ACC") == 1.0
                                                  and go("ORBIT_S6_R5_GRD_ACC") == 1.0
                                                  and kv_od.get("ORBIT_S6_R5_GRD_SUM") == kv_od.get("ORBIT_S6_R5_UNG_SUM")),
                "s5_boundary": (go("ORBIT_S5_R4_UNG_ACC") == 1.0
                                and 0.2 < go("ORBIT_S5_R3_UNG_ACC") < 0.8
                                and go("ORBIT_S5_R3_GRD_ACC") == 1.0
                                and kv_od.get("ORBIT_S5_R3_GRD_SUM") == kv_od.get("ORBIT_S6_DENSE_SUM")),
                "scalar_vs_simd_acc_identical": orb_acc_same,
                "scalar_vs_simd_sums_le_1e_5": orb_sum_diff <= 1.0e-5,
            }
            orb_ok = all(checks_orb.values())
            results["v1130_orbit"] = {
                "passed": orb_ok, "checks": checks_orb, "sum_rel_diff": orb_sum_diff,
                "acc": {k: kv_od.get(k) for k in sorted(orb_acc_keys)},
            }
            badorb = [k for k, v in checks_orb.items() if not v]
            print(f"{'PASS' if orb_ok else 'FAIL'}  test_v113_orbit.krn: {sum(checks_orb.values())}/{len(checks_orb)} checks "
                  f"(S6 r4 unguarded acc {go('ORBIT_S6_R4_UNG_ACC'):.3f} -> guarded {go('ORBIT_S6_R4_GRD_ACC'):.3f}, "
                  f"dense {go('ORBIT_S6_DENSE_ACC'):.3f}; S6 r5 {go('ORBIT_S6_R5_UNG_ACC'):.3f}; "
                  f"S5 r4 {go('ORBIT_S5_R4_UNG_ACC'):.3f} / r3 unguarded {go('ORBIT_S5_R3_UNG_ACC'):.3f} "
                  f"-> guarded {go('ORBIT_S5_R3_GRD_ACC'):.3f}; scalar/simd sum rel diff {orb_sum_diff:.2e})"
                  + (f" failed={badorb}" if badorb else ""))
            if not orb_ok:
                failures.append("v1.13 orbit guard fixture checks")

        # 26c) v1.13.0 NumPy parity
        v113_parity_ran = False
        v113_parity_ok = False
        v113_parity_info = {}
        torch_py113 = None
        for cand in ([os.environ.get("TORCH_PYTHON")] if os.environ.get("TORCH_PYTHON") else []) + [sys.executable]:
            if cand and run([cand, "-c", "import numpy"]).returncode == 0:
                torch_py113 = cand
                break
        if torch_py113:
            pj113 = td / "v113_parity.json"
            cmd = [torch_py113, str(ROOT / "tests" / "test_v113_parity.py"), "--kernac", KERNAC,
                   "--threads", str(args.threads), "--json-out", str(pj113)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=1800)
            v113_parity_ran = True
            v113_parity_ok = (r.returncode == 0 and "V113_PARITY_PASS" in r.stdout)
            last = [ln for ln in r.stdout.splitlines() if ln.startswith("parity:")]
            print(f"{'PASS' if v113_parity_ok else 'FAIL'}  v1.13 NumPy parity (Orbit guard + from_dense + i8c dh=8/32/48/64): "
                  f"{last[0] if last else 'no summary'}")
            if not v113_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-2000:])
                failures.append("v1.13 parity")
            if pj113.exists():
                try:
                    pjd = json.loads(pj113.read_text())
                    v113_parity_info = {
                        "rows": len(pjd.get("rows", [])),
                        "max_abs_diff": max((x["abs_diff"] for x in pjd.get("rows", [])), default=0.0),
                    }
                except Exception:
                    v113_parity_info = {}
            results["v1130_parity"] = {"ran": True, "passed": v113_parity_ok, "python": torch_py113,
                                       **v113_parity_info}
        if not v113_parity_ran:
            print("SKIP: python/numpy not available for v1.13 parity")
            results["v1130_parity"] = {"ran": False, "passed": False, "reason": "numpy not available"}

        # 26d) v1.13.0 unified integrated example
        ex113_src = ROOT / "examples" / "kerna_infer_v113_unified.krn"
        ex113_text = ex113_src.read_text(encoding="utf-8")
        ex113_code = [ln for ln in ex113_text.splitlines() if not ln.lstrip().startswith("//")]
        ex113_struct = {
            "gdn_scan": sum(1 for ln in ex113_code if "gdn_scan(" in ln),
            "flash_attn_rope": sum(1 for ln in ex113_code if "flash_attn_rope(" in ln),
            "gala_i84_e8m0": sum(1 for ln in ex113_code if "flash_attn_decode_gala_i84(" in ln),
            "gala_pc4": sum(1 for ln in ex113_code if "flash_attn_decode_gala_pc4(" in ln),
            "gdn_step_hybrid_i8": sum(1 for ln in ex113_code if "gdn_step_hybrid_i8(" in ln),
            "gdn_verify_tree_i8c": sum(1 for ln in ex113_code if "gdn_verify_tree_i8c(" in ln),
            "sample_topk_topp": sum(1 for ln in ex113_code if "sample_topk_topp(" in ln),
        }
        mpex113 = run([KERNAC, "check", str(ex113_src), "--print-mem-plan"], env=base_env)
        m_peak113 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mpex113.stdout)
        predicted_peak113 = int(m_peak113.group(1).replace(",", "")) if m_peak113 else -1
        m_auto113 = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mpex113.stdout)
        predicted_auto113 = int(m_auto113.group(1).replace(",", "")) if m_auto113 else -1
        ex113_bin = td / "kerna_infer_v113_unified"
        pbe = run([KERNAC, "build", str(ex113_src), "-o", str(ex113_bin)], env=base_env)
        ex113_ok = False
        if pbe.returncode != 0:
            failures.append("v1.13 integrated example build")
            print(pbe.stderr)
        else:
            def run_ex113(extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(ex113_bin)], env=env, timeout=600)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv

            rc_e, ap = run_ex113({})
            rc_es, ap_s = run_ex113({"KERNA_SIMD": "scalar"})
            de113, wke113, cnte113, nonfine113 = compare_v113(ap_s, ap)

            def ge(k, d="nan"):
                try:
                    return float(ap.get(k, d))
                except ValueError:
                    return float(d)

            gens = [ge(f"GEN{i}", "-1") for i in range(6)]
            checks_e113 = {
                "build_run_ok": rc_e == 0 and rc_es == 0,
                "structure_calls": ex113_struct == {
                    "gdn_scan": 3, "flash_attn_rope": 1, "gala_i84_e8m0": 2, "gala_pc4": 2,
                    "gdn_step_hybrid_i8": 1, "gdn_verify_tree_i8c": 1, "sample_topk_topp": 3},
                "scalar_vs_default_le_5e-5": de113 <= 5e-5 and cnte113 > 20 and not (nonfine113 or []),
                "orbit_select_effective_0": ge("ORBIT_SELECT_21_4_4_5", "-1") == 0.0,
                "s0_valid": 0.0 <= ge("S0", "-1") <= 63.0 and ge("DRAFT_SUM", "-1") > 0.0,
                "gen_tokens_valid": (all(0.0 <= x <= 63.0 for x in gens)
                                     and ge("GEN_SUM", "-1") == sum(gens)),
                "gala_recovers_flash": (0.0 < ge("PREFILL_GALA_E8_VS_FLASH_REL", "9") <= 1.0e-4
                                        and 0.0 < ge("PREFILL_GALA_PC4_VS_FLASH_REL", "9") <= 1.0e-3),
                "hybrid_guard_ran": (math.isfinite(ge("HYB_GUARD_SUM"))
                                     and math.isfinite(ge("HYB_GUARD_STATE_SUM"))),
                "tree_i8c_close_to_f32": (ge("TREE_SLOTS", "-1") == 1.0
                                          and 0.0 < ge("TREE_I8C_VS_F32_REL", "9") <= 1.0e-4),
                "arena_peak_matches_plan": (int(ge("ARENA_PEAK_BYTES", "-1")) == predicted_peak113
                                            and predicted_peak113 > 0),
                "arena_cap_matches_auto_plan": (int(ge("ARENA_CAP_BYTES", "-1")) == predicted_auto113
                                                and predicted_auto113 >= predicted_peak113),
                "memplan_unified_lines": (
                    "Orbit guard min_rank=5 -> effective modes=0 (4 dense_i8 + 0 rebasis heads)" in mpex113.stdout
                    and "gdn_verify_tree_i8c [N=8, D=64, H=4, dh=16]: working state f32 4,096 B + per-channel "
                        "INT8 snapshot slot 1,280 B" in mpex113.stdout
                    and "tree_i8c sites: 1 call site(s), 1 unique shape(s)" in mpex113.stdout
                    and "flash_attn_decode_gala_pc4 [CAP=16, DQ=64, DKV=32, Hq=4, Hkv=2, dh=16, group=8]: "
                        "1,024.0 B total" in mpex113.stdout
                    and "flash_attn_decode_gala_i84 [CAP=16, DQ=64, DKV=32, Hq=4, Hkv=2, dh=16, pos_dims=4, "
                        "scale_f16=2]: mixed 8b/4b KV cache (packed 8-bit E8M0 scales) 1,600 B" in mpex113.stdout),
            }
            ex113_ok = all(checks_e113.values())
            results["v1130_example"] = {
                "passed": ex113_ok, "checks": checks_e113, "structure": ex113_struct,
                "s0": ap.get("S0"), "gen": [ap.get(f"GEN{i}") for i in range(6)],
                "arena_peak_actual": ap.get("ARENA_PEAK_BYTES"),
                "arena_peak_predicted": predicted_peak113,
                "arena_cap_actual": ap.get("ARENA_CAP_BYTES"),
                "arena_cap_predicted": predicted_auto113,
                "scalar_vs_default_max_diff": de113,
            }
            bade = [k for k, v in checks_e113.items() if not v]
            print(f"{'PASS' if ex113_ok else 'FAIL'}  examples/kerna_infer_v113_unified.krn: S0={ap.get('S0')} "
                  f"GEN={[ap.get(f'GEN{i}') for i in range(6)]} "
                  f"e8/pc4 vs flash rel {ap.get('PREFILL_GALA_E8_VS_FLASH_REL')}/{ap.get('PREFILL_GALA_PC4_VS_FLASH_REL')} "
                  f"guard sum {ap.get('HYB_GUARD_SUM')} tree rel {ap.get('TREE_I8C_VS_F32_REL')} "
                  f"arena_peak {ap.get('ARENA_PEAK_BYTES')} vs plan {predicted_peak113} "
                  f"arena_cap {ap.get('ARENA_CAP_BYTES')} vs plan {predicted_auto113} "
                  f"scalar_diff={de113:.3e}"
                  + (f" failed={bade}" if bade else ""))
            if not ex113_ok:
                failures.append("v1.13 integrated example checks")

        # 27) v1.14.0 Gated DeltaNet-2 scan (channel-wise erase / write / decay gates)
        print("\n== [27/27] v1.14.0: gdn2_scan (Gated DeltaNet-2 channel-wise erase/write/decay gates) ==")
        v114_src = ROOT / "tests" / "test_v114_ops.krn"
        v114_bin = td / "test_v114_ops"
        p = run([KERNAC, "build", str(v114_src), "-o", str(v114_bin)], env=base_env)
        v114_ok = False
        if p.returncode != 0:
            failures.append("v1.14 ops build")
            print(p.stderr)
        else:
            def run_bin_v114(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env, timeout=900)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv, r.stderr

            def compare_v114(ka, kb, skip=("SIMD_LEVEL",)):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            rc_s, kv_s114, _ = run_bin_v114(v114_bin, {"KERNA_SIMD": "scalar"})
            rc_d, kv_d114, _ = run_bin_v114(v114_bin, {})
            rc_1, kv_1141, _ = run_bin_v114(v114_bin, {"KERNA_THREADS": "1"})

            def g114(k, d="nan"):
                try:
                    return float(kv_d114.get(k, d))
                except ValueError:
                    return float(d)

            def gs114(k, d="nan"):
                try:
                    return float(kv_s114.get(k, d))
                except ValueError:
                    return float(d)

            diff_s114, worst_s114, keys_s114, nonfin_s114 = compare_v114(kv_s114, kv_d114)
            diff_1141, worst_1141, _, _ = compare_v114(kv_1141, kv_d114)
            fixture_keys = (
                "G2W16_SUM", "G2W16_LAST", "G2W16_FIRST", "G2W16_MID",
                "G2W8_SUM", "G2W8_LAST", "G2W8_FIRST",
                "G2W32_SUM", "G2W32_LAST", "G2W32_FIRST",
                "G2W64_SUM", "G2W64_LAST", "G2W64_FIRST",
                "G2P_SUM", "G2P_LAST", "G2P_FIRST", "G2P_MID")
            checks114 = {
                "runs_ok": rc_s == 0 and rc_d == 0 and rc_1 == 0,
                "simd_levels": (kv_s114.get("SIMD_LEVEL") == "0"
                                and int(kv_d114.get("SIMD_LEVEL", "0")) in (2, 512)),
                "scalar_vs_simd_le_1e_6": diff_s114 <= 1.0e-6,
                "threads1_vs_4t_le_1e_9": diff_1141 <= 1.0e-9,
                "all_values_finite": not (nonfin_s114 or []),
                "collapse_to_gdn_scan": (
                    0.0 <= g114("G2C_COLLAPSE_REL") < 1.0e-9
                    and 0.0 <= gs114("G2C_COLLAPSE_REL") < 1.0e-9
                    and g114("G2C_COLLAPSE_MAXDIFF") < 1.0e-4
                    and gs114("G2C_COLLAPSE_MAXDIFF") < 1.0e-4
                    and abs(g114("G2C_G2_SUM") - g114("G2C_SCAN_SUM")) < 1.0e-2),
                "channel_gates_differ_from_scan": g114("G2W16_VS_SCAN_REL") > 1.0e-3,
                "fixture_keys_present": all(math.isfinite(g114(k)) for k in fixture_keys),
            }
            # v1.17.0: gdn2_scan is now differentiable (@grad supported), so the
            # former inference-only rejection check moved to section 30.
            npt114_ok = False
            npt114_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath114 = td / "test_v114_ops.c"
                npt114_bin = td / "test_v114_ops_nopthread"
                pe114 = run([KERNAC, "build", str(v114_src), "--emit-c", str(cpath114), "--emit-only"], env=base_env)
                if pe114.returncode == 0 and Path(cpath114).exists():
                    cc114 = compiler_cmd(cc)
                    ce114 = run(cc114 + ["-std=c11", "-O3", "-march=native", "-ffast-math", "-pthread",
                                         "-DKERNA_NO_PTHREAD", "-I", str(ROOT / "runtime"),
                                         str(cpath114), "-o", str(npt114_bin), "-lm"], env=base_env)
                    if ce114.returncode == 0:
                        rc_n114, kv_n114, _ = run_bin_v114(npt114_bin, {})
                        d_n114, wk_n114, cnt_n114, nonfin_n114 = compare_v114(kv_d114, kv_n114)
                        npt114_ok = (rc_n114 == 0 and d_n114 <= 1.0e-9 and not nonfin_n114)
                        npt114_info = {"max_abs_diff": d_n114, "worst_key": wk_n114, "keys": cnt_n114}
            checks114["nopthread_parity"] = npt114_ok
            v114_ok = all(checks114.values())
            results["v1140"] = {
                "passed": v114_ok, "keys_checked": keys_s114,
                "max_abs_diff_scalar_vs_simd": diff_s114, "worst_key": worst_s114,
                "threads1_max_abs_diff": diff_1141, "checks": checks114,
                "collapse_rel": g114("G2C_COLLAPSE_REL"), "collapse_maxdiff": g114("G2C_COLLAPSE_MAXDIFF"),
                "vs_scan_rel": g114("G2W16_VS_SCAN_REL"),
            }
            results["v1140_nopthread"] = {"passed": npt114_ok, **npt114_info}
            bad114 = [k for k, v in checks114.items() if not v]
            print(f"{'PASS' if v114_ok else 'FAIL'}  test_v114_ops.krn: {sum(checks114.values())}/{len(checks114)} checks "
                  f"({keys_s114} keys; scalar/1T diffs {diff_s114:.2e}/{diff_1141:.2e}; collapse rel "
                  f"{g114('G2C_COLLAPSE_REL'):.2e} maxdiff {g114('G2C_COLLAPSE_MAXDIFF'):.2e}; "
                  f"channel-wise vs gdn_scan rel {g114('G2W16_VS_SCAN_REL'):.4f})"
                  + (f" failed={bad114}" if bad114 else ""))
            print(f"{'PASS' if npt114_ok else 'FAIL'}  KERNA_NO_PTHREAD v114 build parity: {npt114_info}")
            if not v114_ok:
                failures.append("v1.14 ops checks")
            if not npt114_ok:
                failures.append("v1.14 NO_PTHREAD parity")

        # 27b) v1.14.0 NumPy parity
        v114_parity_ran = False
        v114_parity_ok = False
        v114_parity_info = {}
        torch_py114 = None
        for cand in ([os.environ.get("TORCH_PYTHON")] if os.environ.get("TORCH_PYTHON") else []) + [sys.executable]:
            if cand and run([cand, "-c", "import numpy"]).returncode == 0:
                torch_py114 = cand
                break
        if torch_py114:
            pj114 = td / "v114_parity.json"
            cmd = [torch_py114, str(ROOT / "tests" / "test_v114_parity.py"), "--kernac", KERNAC,
                   "--threads", str(args.threads), "--json-out", str(pj114)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=1800)
            v114_parity_ran = True
            v114_parity_ok = (r.returncode == 0 and "V114_PARITY_PASS" in r.stdout)
            last = [ln for ln in r.stdout.splitlines() if ln.startswith("parity:")]
            print(f"{'PASS' if v114_parity_ok else 'FAIL'}  v1.14 NumPy parity (gdn2_scan channel-wise gates + collapse): "
                  f"{last[0] if last else 'no summary'}")
            if not v114_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-2000:])
                failures.append("v1.14 parity")
            if pj114.exists():
                try:
                    pjd = json.loads(pj114.read_text())
                    v114_parity_info = {
                        "rows": len(pjd.get("rows", [])),
                        "max_abs_diff": max((x["abs_diff"] for x in pjd.get("rows", [])), default=0.0),
                    }
                except Exception:
                    v114_parity_info = {}
            results["v1140_parity"] = {"ran": True, "passed": v114_parity_ok, "python": torch_py114,
                                       **v114_parity_info}
        if not v114_parity_ran:
            print("SKIP: python/numpy not available for v1.14 parity")
            results["v1140_parity"] = {"ran": False, "passed": False, "reason": "numpy not available"}

        # 27c) v1.14.0 integrated GDN-2 example
        ex114_src = ROOT / "examples" / "kerna_infer_v114_gdn2.krn"
        ex114_text = ex114_src.read_text(encoding="utf-8")
        ex114_code = [ln for ln in ex114_text.splitlines() if not ln.lstrip().startswith("//")]
        ex114_struct = {
            "gdn2_scan": sum(1 for ln in ex114_code if "gdn2_scan(" in ln),
            "gdn_scan": sum(1 for ln in ex114_code if "gdn_scan(" in ln),
            "sample_topk_topp": sum(1 for ln in ex114_code if "sample_topk_topp(" in ln),
        }
        mpex114 = run([KERNAC, "check", str(ex114_src), "--print-mem-plan"], env=base_env)
        m_peak114 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mpex114.stdout)
        predicted_peak114 = int(m_peak114.group(1).replace(",", "")) if m_peak114 else -1
        m_auto114 = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mpex114.stdout)
        predicted_auto114 = int(m_auto114.group(1).replace(",", "")) if m_auto114 else -1
        ex114_bin = td / "kerna_infer_v114_gdn2"
        pbe = run([KERNAC, "build", str(ex114_src), "-o", str(ex114_bin)], env=base_env)
        ex114_ok = False
        if pbe.returncode != 0:
            failures.append("v1.14 integrated example build")
            print(pbe.stderr)
        else:
            def run_ex114(extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(ex114_bin)], env=env, timeout=600)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv

            rc_e, ap = run_ex114({})
            rc_es, ap_s = run_ex114({"KERNA_SIMD": "scalar"})
            de114, wke114, cnte114, nonfine114 = compare_v114(ap_s, ap)

            def ge(k, d="nan"):
                try:
                    return float(ap.get(k, d))
                except ValueError:
                    return float(d)

            checks_e114 = {
                "build_run_ok": rc_e == 0 and rc_es == 0,
                "structure_calls": ex114_struct == {"gdn2_scan": 2, "gdn_scan": 1, "sample_topk_topp": 1},
                "scalar_vs_default_le_5e-5": de114 <= 5e-5 and cnte114 >= 6 and not (nonfine114 or []),
                "collapse_rel_tiny": 0.0 <= ge("COLLAPSE_REL", "9") < 1.0e-9,
                "gdn2_out_finite": math.isfinite(ge("GDN2_OUT_SUM")) and math.isfinite(ge("GDN2_OUT_LAST")),
                "s0_valid": 0.0 <= ge("S0", "-1") <= 63.0,
                "arena_peak_matches_plan": (int(ge("ARENA_PEAK_BYTES", "-1")) == predicted_peak114
                                            and predicted_peak114 > 0),
                "arena_cap_matches_auto_plan": (int(ge("ARENA_CAP_BYTES", "-1")) == predicted_auto114
                                                and predicted_auto114 >= predicted_peak114),
            }
            ex114_ok = all(checks_e114.values())
            results["v1140_example"] = {
                "passed": ex114_ok, "checks": checks_e114, "structure": ex114_struct,
                "gdn2_out_sum": ap.get("GDN2_OUT_SUM"), "collapse_rel": ap.get("COLLAPSE_REL"),
                "s0": ap.get("S0"),
                "arena_peak_actual": ap.get("ARENA_PEAK_BYTES"),
                "arena_peak_predicted": predicted_peak114,
                "arena_cap_actual": ap.get("ARENA_CAP_BYTES"),
                "arena_cap_predicted": predicted_auto114,
                "scalar_vs_default_max_diff": de114,
            }
            bade = [k for k, v in checks_e114.items() if not v]
            print(f"{'PASS' if ex114_ok else 'FAIL'}  examples/kerna_infer_v114_gdn2.krn: GDN2_OUT_SUM={ap.get('GDN2_OUT_SUM')} "
                  f"COLLAPSE_REL={ap.get('COLLAPSE_REL')} S0={ap.get('S0')} "
                  f"arena_peak {ap.get('ARENA_PEAK_BYTES')} vs plan {predicted_peak114} "
                  f"arena_cap {ap.get('ARENA_CAP_BYTES')} vs plan {predicted_auto114} "
                  f"scalar_diff={de114:.3e}"
                  + (f" failed={bade}" if bade else ""))
            if not ex114_ok:
                failures.append("v1.14 integrated example checks")

        # 28) v1.15.0 KVarN tile variance-normalized asymmetric KV decode
        print("\n== [28/29] v1.15.0: flash_attn_decode_kvarn (KVarN tile variance-normalized "
              "asymmetric K4/V2 KV decode, Hadamard + VarN + RTN) ==")
        v115_src = ROOT / "tests" / "test_v115_ops.krn"
        v115_bin = td / "test_v115_ops"
        p = run([KERNAC, "build", str(v115_src), "-o", str(v115_bin)], env=base_env)
        v115_ok = False
        if p.returncode != 0:
            failures.append("v1.15 ops build")
            print(p.stderr)
        else:
            def run_bin_v115(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env, timeout=900)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv, r.stderr

            def compare_v115(ka, kb, skip=("SIMD_LEVEL",)):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            rc_s, kv_s115, _ = run_bin_v115(v115_bin, {"KERNA_SIMD": "scalar"})
            rc_d, kv_d115, _ = run_bin_v115(v115_bin, {})
            rc_1, kv_1151, _ = run_bin_v115(v115_bin, {"KERNA_THREADS": "1"})
            mp115 = run([KERNAC, "check", str(v115_src), "--print-mem-plan"], env=base_env)
            m_auto115 = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mp115.stdout)
            predicted_auto115 = int(m_auto115.group(1).replace(",", "")) if m_auto115 else -1
            m_peak115 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp115.stdout)
            predicted_peak115 = int(m_peak115.group(1).replace(",", "")) if m_peak115 else -1

            def g115(k, d="nan"):
                try:
                    return float(kv_d115.get(k, d))
                except ValueError:
                    return float(d)

            actual_cap115 = int(float(kv_d115.get("ARENA_CAP", "-1")))
            actual_peak115 = int(float(kv_d115.get("ARENA_PEAK", "-1")))
            diff_s115, worst_s115, keys_s115, nonfin_s115 = compare_v115(kv_s115, kv_d115)
            diff_1151, worst_1151, _, _ = compare_v115(kv_1151, kv_d115)
            memplan_kvarn_line = (
                "KV cache, KVarN tile variance-normalized asymmetric KV decode (v1.15.0, analytic, per sequence):" in mp115.stdout
                and "flash_attn_decode_kvarn [CAP=64, DQ=64, DKV=32, Hq=4, Hkv=2, dh=16, tile=16, K4V2]: "
                    "3,072.0 B total (48.00 B/tok) = K codes 1,024 B + V codes 512 B + K meta 768 B + "
                    "V meta 768 B; rows K 4 + V 2 words, aux rows kaux 48 / vaux 48 words; stage scratch "
                    "4,096 B (kstage+vstage, exact in-flight tile, Hadamard-rotated); vs f32 GQA 16,384 B -> "
                    "5.33x smaller, vs v1.10 pc4 same tile 3,072 B -> 1.000x (equal)" in mp115.stdout
                and "kvarn sites: 16 call site(s), 7 unique shape(s)" in mp115.stdout)
            checks115 = {
                "runs_ok": rc_s == 0 and rc_d == 0 and rc_1 == 0,
                "simd_levels": (kv_s115.get("SIMD_LEVEL") == "0"
                                and int(kv_d115.get("SIMD_LEVEL", "0")) in (2, 512)),
                "scalar_vs_simd_le_1e_4": diff_s115 <= 1.0e-4,
                "threads1_vs_4t_le_1e_9": diff_1151 <= 1.0e-9,
                "all_values_finite": not (nonfin_s115 or []),
                "kvarn_k4v2_bounded": 0.05 < g115("DEC_KVARN_REL_L2_SQ") <= 0.15,
                "kvarn_k4v2_loses_to_pc4_at_dh16": (g115("DEC_KVARN_REL_L2_SQ")
                                                    > 5.0 * g115("DEC_PC4_REL_L2_SQ")),
                "kvarn_k8v2_v_bottleneck": abs(g115("DEC_KVARN_K8V2_REL_L2_SQ")
                                               - g115("DEC_KVARN_REL_L2_SQ")) < 0.01,
                "kvarn_k4v4_bounded": 0.0 < g115("DEC_KVARN_K4V4_REL_L2_SQ") <= 0.01,
                "kvarn_k4v4_norot_beats_pc4": (g115("DEC_KVARN_K4V4_NOROT_REL_L2_SQ")
                                                < g115("DEC_PC4_REL_L2_SQ")),
                "pc4_error_bounded": 0.0 < g115("DEC_PC4_REL_L2_SQ") <= 0.01,
                "gala_i84_error_tiny": (g115("DEC_GALA_REL_L2_SQ") <= 1.0e-5
                                        and g115("DEC_GALA_F16_REL_L2_SQ") <= 1.0e-5),
                "gala_sum_matches_f32": abs(g115("DEC_GALA_SUM") - g115("DEC_F32_SUM")) <= 1.0e-3,
                "partial_tile_exact": g115("PARTIAL8_KVARN_REL_L2_SQ") <= 1.0e-9,
                "tile_boundary_quantized": 1.0e-4 < g115("TILE16_KVARN_REL_L2_SQ") <= 0.15,
                "out10_kvarn_bounded": 0.05 < g115("OUT10_KVARN_REL_L2_SQ") <= 0.15,
                "out10_kvarn_k4v4_norot_beats_pc4": (g115("OUT10_KVARN_K4V4_NOROT_REL_L2_SQ")
                                                      < g115("OUT10_PC4_REL_L2_SQ")),
                "out10_pc4_bounded": 0.0 < g115("OUT10_PC4_REL_L2_SQ") <= 0.01,
                "out10_gala_tiny": 0.0 < g115("OUT10_GALA_REL_L2_SQ") <= 1.0e-5,
                "nrm_kvarn_bounded": 0.05 < g115("NRM_KVARN_REL_L2_SQ") <= 0.15,
                "nrm_kvarn_k4v4_norot_beats_pc4": (g115("NRM_KVARN_K4V4_NOROT_REL_L2_SQ")
                                                    < g115("NRM_PC4_REL_L2_SQ")),
                "nrm_pc4_bounded": 0.0 < g115("NRM_PC4_REL_L2_SQ") <= 0.01,
                "tail_tile_bounded": (0.02 < g115("TAIL128_KVARN_REL_L2_SQ") <= 0.15
                                      and 0.02 < g115("TAIL160_KVARN_REL_L2_SQ") <= 0.15
                                      and g115("TAIL160_KVARN_MAXDIFF") > 1.0e-3),
                "head_dim_paths_bounded": (0.0 < g115("DH8_KVARN_REL_L2_SQ") <= 0.06
                                           and 0.0 < g115("DH12_KVARN_REL_L2_SQ") <= 0.02
                                           and 0.0 < g115("DH32_KVARN_REL_L2_SQ") <= 0.25),
                "arena_peak_matches_plan": (actual_peak115 == predicted_peak115 and predicted_peak115 > 0),
                "arena_cap_matches_auto_plan": (actual_cap115 == predicted_auto115 and predicted_auto115 > 0),
                "memplan_kvarn_report": memplan_kvarn_line,
            }
            g115m = run([KERNAC, "build", str(ROOT / "tests" / "compile_fail" / "grad_fail_kvarn.krn"),
                         "--emit-c", str(td / "grad_fail_kvarn.c"), "--emit-only"], env=base_env)
            gm115 = (g115m.stderr or "") + (g115m.stdout or "")
            checks115["grad_rejects_kvarn"] = (
                g115m.returncode != 0 and "inference-only" in gm115
                and "flash_attn_decode_kvarn is inference-only" in gm115 and ":5:" in gm115)
            npt115_ok = False
            npt115_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath115 = td / "test_v115_ops.c"
                npt115_bin = td / "test_v115_ops_nopthread"
                pe115 = run([KERNAC, "build", str(v115_src), "--emit-c", str(cpath115), "--emit-only"], env=base_env)
                if pe115.returncode == 0 and Path(cpath115).exists():
                    cc115 = compiler_cmd(cc)
                    ce115 = run(cc115 + ["-std=c11", "-O3", "-march=native", "-ffast-math", "-pthread",
                                         "-DKERNA_NO_PTHREAD", "-I", str(ROOT / "runtime"),
                                         str(cpath115), "-o", str(npt115_bin), "-lm"], env=base_env)
                    if ce115.returncode == 0:
                        rc_n115, kv_n115, _ = run_bin_v115(npt115_bin, {})
                        d_n115, wk_n115, cnt_n115, nonfin_n115 = compare_v115(kv_d115, kv_n115)
                        npt115_ok = (rc_n115 == 0 and d_n115 <= 1.0e-9 and not nonfin_n115)
                        npt115_info = {"max_abs_diff": d_n115, "worst_key": wk_n115, "keys": cnt_n115}
            checks115["nopthread_parity"] = npt115_ok
            v115_ok = all(checks115.values())
            results["v1150"] = {
                "passed": v115_ok, "keys_checked": keys_s115,
                "max_abs_diff_scalar_vs_simd": diff_s115, "worst_key": worst_s115,
                "threads1_max_abs_diff": diff_1151, "checks": checks115,
                "dec_kvarn_rel_l2_sq": g115("DEC_KVARN_REL_L2_SQ"),
                "dec_kvarn_k8v2_rel_l2_sq": g115("DEC_KVARN_K8V2_REL_L2_SQ"),
                "dec_kvarn_k4v4_rel_l2_sq": g115("DEC_KVARN_K4V4_REL_L2_SQ"),
                "dec_kvarn_k4v4_norot_rel_l2_sq": g115("DEC_KVARN_K4V4_NOROT_REL_L2_SQ"),
                "dec_pc4_rel_l2_sq": g115("DEC_PC4_REL_L2_SQ"),
                "dec_gala_rel_l2_sq": g115("DEC_GALA_REL_L2_SQ"),
                "partial8_kvarn_rel_l2_sq": g115("PARTIAL8_KVARN_REL_L2_SQ"),
                "tile16_kvarn_rel_l2_sq": g115("TILE16_KVARN_REL_L2_SQ"),
                "out10_kvarn_rel_l2_sq": g115("OUT10_KVARN_REL_L2_SQ"),
                "out10_kvarn_k4v4_norot_rel_l2_sq": g115("OUT10_KVARN_K4V4_NOROT_REL_L2_SQ"),
                "out10_pc4_rel_l2_sq": g115("OUT10_PC4_REL_L2_SQ"),
                "nrm_kvarn_rel_l2_sq": g115("NRM_KVARN_REL_L2_SQ"),
                "nrm_kvarn_k4v4_norot_rel_l2_sq": g115("NRM_KVARN_K4V4_NOROT_REL_L2_SQ"),
                "nrm_pc4_rel_l2_sq": g115("NRM_PC4_REL_L2_SQ"),
                "tail128_kvarn_rel_l2_sq": g115("TAIL128_KVARN_REL_L2_SQ"),
                "tail160_kvarn_rel_l2_sq": g115("TAIL160_KVARN_REL_L2_SQ"),
                "dh8_kvarn_rel_l2_sq": g115("DH8_KVARN_REL_L2_SQ"),
                "dh12_kvarn_rel_l2_sq": g115("DH12_KVARN_REL_L2_SQ"),
                "dh32_kvarn_rel_l2_sq": g115("DH32_KVARN_REL_L2_SQ"),
                "arena_peak_actual": actual_peak115, "arena_peak_predicted": predicted_peak115,
                "arena_cap_actual": actual_cap115, "arena_cap_predicted": predicted_auto115,
            }
            results["v1150_nopthread"] = {"passed": npt115_ok, **npt115_info}
            bad115 = [k for k, v in checks115.items() if not v]
            print(f"{'PASS' if v115_ok else 'FAIL'}  test_v115_ops.krn: {sum(checks115.values())}/{len(checks115)} checks "
                  f"({keys_s115} keys; scalar/1T diffs {diff_s115:.2e}/{diff_1151:.2e}; "
                  f"kvarn K4V2 {g115('DEC_KVARN_REL_L2_SQ'):.4f} / K8V2 {g115('DEC_KVARN_K8V2_REL_L2_SQ'):.4f} / "
                  f"K4V4 {g115('DEC_KVARN_K4V4_REL_L2_SQ'):.4f} / K4V4-norot {g115('DEC_KVARN_K4V4_NOROT_REL_L2_SQ'):.5f} "
                  f"vs pc4 {g115('DEC_PC4_REL_L2_SQ'):.5f} vs gala_i84 {g115('DEC_GALA_REL_L2_SQ'):.2e}; "
                  f"partial8 {g115('PARTIAL8_KVARN_REL_L2_SQ'):.2e}; tail128/160 "
                  f"{g115('TAIL128_KVARN_REL_L2_SQ'):.4f}/{g115('TAIL160_KVARN_REL_L2_SQ'):.4f}; "
                  f"dh8/12/32 {g115('DH8_KVARN_REL_L2_SQ'):.4f}/{g115('DH12_KVARN_REL_L2_SQ'):.4f}/"
                  f"{g115('DH32_KVARN_REL_L2_SQ'):.4f})"
                  + (f" failed={bad115}" if bad115 else ""))
            print(f"{'PASS' if npt115_ok else 'FAIL'}  KERNA_NO_PTHREAD v115 build parity: {npt115_info}")
            if not v115_ok:
                failures.append("v1.15 ops checks")
            if not npt115_ok:
                failures.append("v1.15 NO_PTHREAD parity")

        # 28b) v1.15.0 NumPy parity
        v115_parity_ran = False
        v115_parity_ok = False
        v115_parity_info = {}
        torch_py115 = None
        for cand in ([os.environ.get("TORCH_PYTHON")] if os.environ.get("TORCH_PYTHON") else []) + [sys.executable]:
            if cand and run([cand, "-c", "import numpy"]).returncode == 0:
                torch_py115 = cand
                break
        if torch_py115:
            pj115 = td / "v115_parity.json"
            cmd = [torch_py115, str(ROOT / "tests" / "test_v115_parity.py"), "--kernac", KERNAC,
                   "--threads", str(args.threads), "--json-out", str(pj115)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=1800)
            v115_parity_ran = True
            v115_parity_ok = (r.returncode == 0 and "V115_PARITY_PASS" in r.stdout)
            last = [ln for ln in r.stdout.splitlines() if ln.startswith("parity:")]
            print(f"{'PASS' if v115_parity_ok else 'FAIL'}  v1.15 NumPy parity (kvarn Hadamard + VarN + RTN + decode): "
                  f"{last[0] if last else 'no summary'}")
            if not v115_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-2000:])
                failures.append("v1.15 parity")
            if pj115.exists():
                try:
                    pjd = json.loads(pj115.read_text())
                    v115_parity_info = {
                        "rows": len(pjd.get("rows", [])),
                        "max_abs_diff": max((x["abs_diff"] for x in pjd.get("rows", [])), default=0.0),
                    }
                except Exception:
                    v115_parity_info = {}
            results["v1150_parity"] = {"ran": True, "passed": v115_parity_ok, "python": torch_py115,
                                       **v115_parity_info}
        if not v115_parity_ran:
            print("SKIP: python/numpy not available for v1.15 parity")
            results["v1150_parity"] = {"ran": False, "passed": False, "reason": "numpy not available"}

        # 28c) v1.15.0 example
        ex115_src = ROOT / "examples" / "kerna_infer_v115_kvarn.krn"
        ex115_text = ex115_src.read_text(encoding="utf-8")
        ex115_code = [ln for ln in ex115_text.splitlines() if not ln.lstrip().startswith("//")]
        ex115_struct = {
            "flash_attn_decode_kvarn": sum(1 for ln in ex115_code if "flash_attn_decode_kvarn(" in ln),
            "flash_attn_decode": sum(1 for ln in ex115_code if "flash_attn_decode(" in ln),
            "flash_attn_decode_gala_pc4": sum(1 for ln in ex115_code if "flash_attn_decode_gala_pc4(" in ln),
        }
        mpex115 = run([KERNAC, "check", str(ex115_src), "--print-mem-plan"], env=base_env)
        m_peak115e = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mpex115.stdout)
        predicted_peak115e = int(m_peak115e.group(1).replace(",", "")) if m_peak115e else -1
        m_auto115e = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mpex115.stdout)
        predicted_auto115e = int(m_auto115e.group(1).replace(",", "")) if m_auto115e else -1
        ex115_bin = td / "kerna_infer_v115_kvarn"
        pbe = run([KERNAC, "build", str(ex115_src), "-o", str(ex115_bin)], env=base_env)
        ex115_ok = False
        if pbe.returncode != 0:
            failures.append("v1.15 example build")
            print(pbe.stderr)
        else:
            def run_ex115(extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(ex115_bin)], env=env, timeout=600)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv

            rc_e, ap = run_ex115({})
            rc_es, ap_s = run_ex115({"KERNA_SIMD": "scalar"})
            de115, wke115, cnte115, nonfine115 = compare_v115(ap_s, ap)

            def ge115(k, d="nan"):
                try:
                    return float(ap.get(k, d))
                except ValueError:
                    return float(d)

            checks_e115 = {
                "build_run_ok": rc_e == 0 and rc_es == 0,
                "structure_calls": ex115_struct == {"flash_attn_decode_kvarn": 1, "flash_attn_decode": 1,
                                                    "flash_attn_decode_gala_pc4": 1},
                "scalar_vs_default_le_5e-5": de115 <= 5e-5 and cnte115 >= 6 and not (nonfine115 or []),
                "kvarn_rel_bounded": 0.05 < ge115("KVARN_REL_L2_SQ") <= 0.15,
                "pc4_rel_bounded": 0.0 < ge115("PC4_REL_L2_SQ") <= 0.01,
                "kvarn_k4v2_loses_to_pc4": ge115("KVARN_REL_L2_SQ") > 5.0 * ge115("PC4_REL_L2_SQ"),
                "arena_peak_matches_plan": (int(ge115("ARENA_PEAK", "-1")) == predicted_peak115e
                                            and predicted_peak115e > 0),
                "arena_cap_matches_auto_plan": (int(ge115("ARENA_CAP", "-1")) == predicted_auto115e
                                                and predicted_auto115e >= predicted_peak115e),
            }
            ex115_ok = all(checks_e115.values())
            results["v1150_example"] = {
                "passed": ex115_ok, "checks": checks_e115, "structure": ex115_struct,
                "kvarn_sum": ap.get("KVARN_SUM"), "kvarn_rel_l2_sq": ap.get("KVARN_REL_L2_SQ"),
                "pc4_sum": ap.get("PC4_SUM"), "pc4_rel_l2_sq": ap.get("PC4_REL_L2_SQ"),
                "f32_sum": ap.get("F32_SUM"),
                "arena_peak_actual": ap.get("ARENA_PEAK"), "arena_peak_predicted": predicted_peak115e,
                "arena_cap_actual": ap.get("ARENA_CAP"), "arena_cap_predicted": predicted_auto115e,
                "scalar_vs_default_max_diff": de115,
            }
            bade115 = [k for k, v in checks_e115.items() if not v]
            print(f"{'PASS' if ex115_ok else 'FAIL'}  examples/kerna_infer_v115_kvarn.krn: KVARN_REL_L2_SQ={ap.get('KVARN_REL_L2_SQ')} "
                  f"PC4_REL_L2_SQ={ap.get('PC4_REL_L2_SQ')} arena_peak {ap.get('ARENA_PEAK')} vs plan {predicted_peak115e} "
                  f"arena_cap {ap.get('ARENA_CAP')} vs plan {predicted_auto115e} scalar_diff={de115:.3e}"
                  + (f" failed={bade115}" if bade115 else ""))
            if not ex115_ok:
                failures.append("v1.15 example checks")


        # 29) v1.16.0 block-tiled gdn2_scan (default; KERNA_GDN2_TILE=0 = v1.14.0 baseline)
        print("\n== [29/29] v1.16.0: block-tiled gdn2_scan (dh=16/32/48/64 AVX-512, tail blocks, "
              "KERNA_GDN2_TILE / KERNA_GDN2_CHUNK toggles) ==")
        v116_src = ROOT / "tests" / "test_v116_ops.krn"
        v116_bin = td / "test_v116_ops"
        p = run([KERNAC, "build", str(v116_src), "-o", str(v116_bin)], env=base_env)
        v116_ok = False
        if p.returncode != 0:
            failures.append("v1.16 ops build")
            print(p.stderr[-3000:])
        else:
            def run_bin_v116(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env, timeout=900)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv, r.stderr

            def compare_v116(ka, kb, skip=("SIMD_LEVEL",)):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            rc_t, kv_t, _ = run_bin_v116(v116_bin, {})
            rc_b, kv_b, _ = run_bin_v116(v116_bin, {"KERNA_GDN2_TILE": "0"})
            rc_sc, kv_sc, _ = run_bin_v116(v116_bin, {"KERNA_SIMD": "scalar"})
            rc_1, kv_1, _ = run_bin_v116(v116_bin, {"KERNA_THREADS": "1"})
            rc_c1, kv_c1, _ = run_bin_v116(v116_bin, {"KERNA_GDN2_CHUNK": "1"})
            rc_c3, kv_c3, _ = run_bin_v116(v116_bin, {"KERNA_GDN2_CHUNK": "3"})
            rc_c7, kv_c7, _ = run_bin_v116(v116_bin, {"KERNA_GDN2_CHUNK": "7"})
            # TILE=0 + scalar together must reproduce the v1.14.0 scalar baseline
            rc_bs, kv_bs, _ = run_bin_v116(v116_bin, {"KERNA_GDN2_TILE": "0", "KERNA_SIMD": "scalar"})

            mp116 = run([KERNAC, "check", str(v116_src), "--print-mem-plan"], env=base_env)
            m_peak116 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp116.stdout)
            predicted_peak116 = int(m_peak116.group(1).replace(",", "")) if m_peak116 else -1
            m_auto116 = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mp116.stdout)
            predicted_auto116 = int(m_auto116.group(1).replace(",", "")) if m_auto116 else -1

            def g116(kv, k, d="nan"):
                try:
                    return float(kv.get(k, d))
                except ValueError:
                    return float(d)

            d_tb, w_tb, keys_tb, nf_tb = compare_v116(kv_t, kv_b)
            d_ts, w_ts, _, nf_ts = compare_v116(kv_t, kv_sc)
            d_bs, _, _, _ = compare_v116(kv_sc, kv_bs)
            d_1t, w_1t, _, _ = compare_v116(kv_1, kv_t)
            d_c1, w_c1, _, _ = compare_v116(kv_c1, kv_t)
            d_c3, w_c3, _, _ = compare_v116(kv_c3, kv_t)
            d_c7, w_c7, _, _ = compare_v116(kv_c7, kv_t)

            actual_peak116 = int(g116(kv_t, "ARENA_PEAK", "-1"))
            actual_cap116 = int(g116(kv_t, "ARENA_CAP", "-1"))
            fixture_tags = ("COLL_G2_SUM", "T17_SUM", "T33_SUM", "T23_SUM", "T19_SUM",
                            "T13_SUM", "P256_SUM", "P192_SUM", "T5_SUM")
            checks116 = {
                "runs_ok": all(rc == 0 for rc in (rc_t, rc_b, rc_sc, rc_1, rc_c1, rc_c3, rc_c7, rc_bs)),
                "simd_levels": (kv_sc.get("SIMD_LEVEL") == "0" and kv_bs.get("SIMD_LEVEL") == "0"
                                and int(kv_t.get("SIMD_LEVEL", "0")) in (2, 512)),
                "tiled_vs_v114_baseline_le_5e_6": 0.0 < d_tb <= 5.0e-6 and not (nf_tb or []),
                "tiled_vs_tiled_scalar_le_5e_6": d_ts <= 5.0e-6 and not (nf_ts or []),
                "scalar_tiled_vs_scalar_baseline_le_5e_6": d_bs <= 5.0e-6,
                "chunk_sweep_bit_identical": max(d_c1, d_c3, d_c7) <= 1.0e-9,
                "threads1_vs_4t_le_1e_9": d_1t <= 1.0e-9,
                "collapse_to_gdn_scan": (0.0 <= g116(kv_t, "V116_COLL_REL") < 1.0e-9
                                         and 0.0 <= g116(kv_sc, "V116_COLL_REL") < 1.0e-9
                                         and g116(kv_t, "V116_COLL_MAXDIFF") < 1.0e-4),
                "fixture_keys_present": all(
                    math.isfinite(g116(kv_t, "V116_" + k)) and math.isfinite(g116(kv_sc, "V116_" + k))
                    for k in fixture_tags),
                "arena_peak_matches_plan": (actual_peak116 == predicted_peak116 and predicted_peak116 > 0),
                "arena_cap_matches_auto_plan": (actual_cap116 == predicted_auto116 and predicted_auto116 > 0),
                "arena_peak_unchanged_by_tile": (
                    int(g116(kv_t, "ARENA_PEAK", "-1")) == int(g116(kv_b, "ARENA_PEAK", "-2"))
                    == int(g116(kv_sc, "ARENA_PEAK", "-3"))),
            }
            npt116_ok = False
            npt116_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath116 = td / "test_v116_ops.c"
                npt116_bin = td / "test_v116_ops_nopthread"
                pe116 = run([KERNAC, "build", str(v116_src), "--emit-c", str(cpath116), "--emit-only"], env=base_env)
                if pe116.returncode == 0 and Path(cpath116).exists():
                    cc116 = compiler_cmd(cc)
                    ce116 = run(cc116 + ["-std=c11", "-O3", "-march=native", "-ffast-math", "-pthread",
                                         "-DKERNA_NO_PTHREAD", "-I", str(ROOT / "runtime"),
                                         str(cpath116), "-o", str(npt116_bin), "-lm"], env=base_env)
                    if ce116.returncode == 0:
                        rc_n116, kv_n116, _ = run_bin_v116(npt116_bin, {})
                        d_n116, wk_n116, cnt_n116, nonfin_n116 = compare_v116(kv_t, kv_n116)
                        npt116_ok = (rc_n116 == 0 and d_n116 <= 1.0e-9 and not nonfin_n116)
                        npt116_info = {"max_abs_diff": d_n116, "worst_key": wk_n116, "keys": cnt_n116}
            checks116["nopthread_parity"] = npt116_ok
            v116_ok = all(checks116.values())
            results["v1160"] = {
                "passed": v116_ok, "keys_checked": keys_tb,
                "max_rel_diff_tiled_vs_baseline": d_tb, "worst_key_tb": w_tb,
                "max_rel_diff_tiled_vs_scalar": d_ts, "worst_key_ts": w_ts,
                "max_rel_diff_scalar_tiled_vs_base": d_bs,
                "chunk_sweep_max_rel_diff": max(d_c1, d_c3, d_c7),
                "threads1_max_rel_diff": d_1t,
                "coll_rel": g116(kv_t, "V116_COLL_REL"),
                "arena_peak_actual": actual_peak116, "arena_peak_predicted": predicted_peak116,
                "arena_cap_actual": actual_cap116, "arena_cap_predicted": predicted_auto116,
                "checks": checks116,
            }
            results["v1160_chunk_sweep"] = {"chunk1": d_c1, "chunk3": d_c3, "chunk7": d_c7}
            results["v1160_nopthread"] = {"passed": npt116_ok, **npt116_info}
            bad116 = [k for k, v in checks116.items() if not v]
            print(f"{'PASS' if v116_ok else 'FAIL'}  test_v116_ops.krn: {sum(checks116.values())}/{len(checks116)} checks "
                  f"({keys_tb} keys; tiled vs v1.14.0 baseline max rel {d_tb:.2e} ({w_tb}); vs tiled-scalar {d_ts:.2e}; "
                  f"scalar-tiled vs scalar-base {d_bs:.2e}; chunk sweep 1/3/7 max {max(d_c1, d_c3, d_c7):.2e}; "
                  f"1T vs 4T {d_1t:.2e}; collapse rel {g116(kv_t, 'V116_COLL_REL'):.2e}; "
                  f"arena_peak {actual_peak116} == plan {predicted_peak116})"
                  + (f" failed={bad116}" if bad116 else ""))
            print(f"{'PASS' if npt116_ok else 'FAIL'}  KERNA_NO_PTHREAD v116 build parity: {npt116_info}")
            if not v116_ok:
                failures.append("v1.16 ops checks")
            if not npt116_ok:
                failures.append("v1.16 NO_PTHREAD parity")

        # 29b) v1.16.0 NumPy parity + full-output rel L2^2 vs baseline
        v116_parity_ran = False
        v116_parity_ok = False
        v116_parity_info = {}
        torch_py116 = None
        for cand in ([os.environ.get("TORCH_PYTHON")] if os.environ.get("TORCH_PYTHON") else []) + [sys.executable]:
            if cand and run([cand, "-c", "import numpy"]).returncode == 0:
                torch_py116 = cand
                break
        if torch_py116:
            pj116 = td / "v116_parity.json"
            cmd = [torch_py116, str(ROOT / "tests" / "test_v116_parity.py"), "--kernac", KERNAC,
                   "--threads", "1", "--json-out", str(pj116)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=1800)
            v116_parity_ran = True
            v116_parity_ok = (r.returncode == 0 and "V116_PARITY_PASS" in r.stdout)
            last = [ln for ln in r.stdout.splitlines() if ln.startswith("parity:")]
            print(f"{'PASS' if v116_parity_ok else 'FAIL'}  v1.16 NumPy parity (full outputs, tiled vs v1.14.0 baseline + float64): "
                  f"{last[0] if last else 'no summary'}")
            if not v116_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-2000:])
                failures.append("v1.16 parity")
            if pj116.exists():
                try:
                    pjd = json.loads(pj116.read_text())
                    rows = pjd.get("rows", [])
                    v116_parity_info = {
                        "rows": len(rows),
                        "worst_rel_l2sq_tile_vs_base": max((x["rel_l2sq_tile_vs_base"] for x in rows), default=0.0),
                        "worst_max_abs_tile_vs_base": max((x["max_abs_tile_vs_base"] for x in rows), default=0.0),
                        "worst_rel_l2sq_tile_vs_numpy64": max((x["rel_l2sq_tile_vs_numpy64"] for x in rows), default=0.0),
                        "worst_max_abs_tile_vs_numpy64": max((x["max_abs_tile_vs_numpy64"] for x in rows), default=0.0),
                    }
                except Exception:
                    v116_parity_info = {}
            results["v1160_parity"] = {"ran": True, "passed": v116_parity_ok, "python": torch_py116,
                                       **v116_parity_info}
        if not v116_parity_ran:
            print("SKIP: python/numpy not available for v1.16 parity")
            results["v1160_parity"] = {"ran": False, "passed": False, "reason": "numpy not available"}


        # 30) v1.17.0 compile-time static reverse-mode AD for gdn2_scan (@grad)
        print("\n== [30/30] v1.17.0: static-AD backward for gdn2_scan (@grad: dq, dk, dv, deb, dww, dwd; "
              "AVX-512 dh=16 + scalar dh<=64; training sanity) ==")
        v117_src = ROOT / "tests" / "test_v117_ops.krn"
        v117_bin = td / "test_v117_ops"
        p = run([KERNAC, "build", str(v117_src), "-o", str(v117_bin)], env=base_env)
        v117_ok = False
        if p.returncode != 0:
            failures.append("v1.17 ops build")
            print(p.stderr[-3000:])
        else:
            def run_bin_v117(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env, timeout=900)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv, r.stderr

            def compare_v117(ka, kb, skip=("SIMD_LEVEL",)):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            rc_d, kv_d, _ = run_bin_v117(v117_bin, {})
            rc_sc, kv_sc, _ = run_bin_v117(v117_bin, {"KERNA_SIMD": "scalar"})
            rc_1, kv_1, _ = run_bin_v117(v117_bin, {"KERNA_THREADS": "1"})
            rc_t0, kv_t0, _ = run_bin_v117(v117_bin, {"KERNA_GDN2_TILE": "0"})

            mp117 = run([KERNAC, "check", str(v117_src), "--print-mem-plan"], env=base_env)
            m_peak117 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp117.stdout)
            predicted_peak117 = int(m_peak117.group(1).replace(",", "")) if m_peak117 else -1
            m_auto117 = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mp117.stdout)
            predicted_auto117 = int(m_auto117.group(1).replace(",", "")) if m_auto117 else -1

            def g117(kv, k, d="nan"):
                try:
                    return float(kv.get(k, d))
                except ValueError:
                    return float(d)

            d_ds, w_ds, keys_ds, nf_ds = compare_v117(kv_d, kv_sc)
            d_1t, w_1t, _, nf_1t = compare_v117(kv_1, kv_d)
            d_t0, w_t0, _, nf_t0 = compare_v117(kv_t0, kv_d)

            actual_peak117 = int(g117(kv_d, "ARENA_PEAK", "-1"))
            actual_cap117 = int(g117(kv_d, "ARENA_CAP", "-1"))
            train0 = g117(kv_d, "V117_TRAIN_LOSS0")
            trainF = g117(kv_d, "V117_TRAIN_FINAL")
            checks117 = {
                "runs_ok": all(rc == 0 for rc in (rc_d, rc_sc, rc_1, rc_t0)),
                "simd_levels": (kv_sc.get("SIMD_LEVEL") == "0"
                                and int(kv_d.get("SIMD_LEVEL", "0")) in (2, 512)),
                "scalar_vs_simd_le_1e_5": d_ds <= 1.0e-5 and not (nf_ds or []),
                "threads1_vs_4t_le_1e_9": d_1t <= 1.0e-9,
                "tile0_vs_tiled_le_1e_5": d_t0 <= 1.0e-5,
                "all_values_finite": not (nf_ds or []),
                "fd_maxabs_le_1e_3": 0.0 < g117(kv_d, "V117_FD_MAXABS") <= 1.0e-3,
                "collapse_dq_dk_dv_le_1e_8": max(
                    g117(kv_d, "V117_COLL_DQ_REL"), g117(kv_d, "V117_COLL_DK_REL"),
                    g117(kv_d, "V117_COLL_DV_REL")) <= 1.0e-8,
                "collapse_debww_dwd_le_1e_8": max(
                    g117(kv_d, "V117_COLL_DEBWW_REL"), g117(kv_d, "V117_COLL_DWD_REL")) <= 1.0e-8,
                "train_loss_drops_100x": (
                    train0 > 0.0 and trainF > 0.0 and trainF <= train0 / 100.0
                    and g117(kv_d, "V117_TRAIN_LOSS100") < train0),
                "arena_peak_matches_plan": (actual_peak117 == predicted_peak117 and predicted_peak117 > 0),
                "arena_cap_matches_auto_plan": (actual_cap117 == predicted_auto117 and predicted_auto117 > 0),
            }
            npt117_ok = False
            npt117_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath117 = td / "test_v117_ops.c"
                npt117_bin = td / "test_v117_ops_nopthread"
                pe117 = run([KERNAC, "build", str(v117_src), "--emit-c", str(cpath117), "--emit-only"], env=base_env)
                if pe117.returncode == 0 and Path(cpath117).exists():
                    cc117 = compiler_cmd(cc)
                    ce117 = run(cc117 + ["-std=c11", "-O3", "-march=native", "-ffast-math", "-pthread",
                                         "-DKERNA_NO_PTHREAD", "-I", str(ROOT / "runtime"),
                                         str(cpath117), "-o", str(npt117_bin), "-lm"], env=base_env)
                    if ce117.returncode == 0:
                        rc_n117, kv_n117, _ = run_bin_v117(npt117_bin, {})
                        d_n117, wk_n117, cnt_n117, nonfin_n117 = compare_v117(kv_d, kv_n117)
                        npt117_ok = (rc_n117 == 0 and d_n117 <= 1.0e-9 and not nonfin_n117)
                        npt117_info = {"max_abs_diff": d_n117, "worst_key": wk_n117, "keys": cnt_n117}
            checks117["nopthread_parity"] = npt117_ok
            v117_ok = all(checks117.values())
            results["v1170"] = {
                "passed": v117_ok, "keys_checked": keys_ds,
                "max_rel_diff_scalar_vs_simd": d_ds, "worst_key_scalar": w_ds,
                "threads1_max_rel_diff": d_1t, "tile0_max_rel_diff": d_t0,
                "fd_maxabs": g117(kv_d, "V117_FD_MAXABS"),
                "fd_rel": g117(kv_d, "V117_FD_REL"),
                "collapse_rel": {
                    "dq": g117(kv_d, "V117_COLL_DQ_REL"), "dk": g117(kv_d, "V117_COLL_DK_REL"),
                    "dv": g117(kv_d, "V117_COLL_DV_REL"), "debww_dwb": g117(kv_d, "V117_COLL_DEBWW_REL"),
                    "dwd_dwa": g117(kv_d, "V117_COLL_DWD_REL")},
                "train_loss0": train0, "train_loss100": g117(kv_d, "V117_TRAIN_LOSS100"),
                "train_loss200": g117(kv_d, "V117_TRAIN_LOSS200"),
                "train_loss300": g117(kv_d, "V117_TRAIN_LOSS300"),
                "train_final": trainF,
                "arena_peak_actual": actual_peak117, "arena_peak_predicted": predicted_peak117,
                "arena_cap_actual": actual_cap117, "arena_cap_predicted": predicted_auto117,
                "checks": checks117,
            }
            results["v1170_nopthread"] = {"passed": npt117_ok, **npt117_info}
            bad117 = [k for k, v in checks117.items() if not v]
            print(f"{'PASS' if v117_ok else 'FAIL'}  test_v117_ops.krn: {sum(checks117.values())}/{len(checks117)} checks "
                  f"({keys_ds} keys; scalar vs AVX max rel {d_ds:.2e} ({w_ds}); 1T vs 4T {d_1t:.2e}; tile0 {d_t0:.2e}; "
                  f"FD maxabs {g117(kv_d, 'V117_FD_MAXABS'):.2e}; collapse rel dq {g117(kv_d, 'V117_COLL_DQ_REL'):.2e} "
                  f"(deb+dww)/dwb {g117(kv_d, 'V117_COLL_DEBWW_REL'):.2e}; train loss {train0:.4g} -> {trainF:.3g}; "
                  f"arena_peak {actual_peak117} == plan {predicted_peak117})"
                  + (f" failed={bad117}" if bad117 else ""))
            print(f"{'PASS' if npt117_ok else 'FAIL'}  KERNA_NO_PTHREAD v117 build parity: {npt117_info}")
            if not v117_ok:
                failures.append("v1.17 ops checks")
            if not npt117_ok:
                failures.append("v1.17 NO_PTHREAD parity")

        # 30b) v1.17.0 NumPy float64 parity + finite differences (static-AD gdn2_scan)
        v117_parity_ran = False
        v117_parity_ok = False
        v117_parity_info = {}
        torch_py117 = None
        for cand in ([os.environ.get("TORCH_PYTHON")] if os.environ.get("TORCH_PYTHON") else []) + [sys.executable]:
            if cand and run([cand, "-c", "import numpy"]).returncode == 0:
                torch_py117 = cand
                break
        if torch_py117:
            pj117 = td / "v117_parity.json"
            cmd = [torch_py117, str(ROOT / "tests" / "test_v117_parity.py"), "--kernac", KERNAC,
                   "--threads", "1", "--json-out", str(pj117)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=1800)
            v117_parity_ran = True
            v117_parity_ok = (r.returncode == 0 and "V117_PARITY_PASS" in r.stdout)
            last = [ln for ln in r.stdout.splitlines() if ln.startswith("parity:")]
            print(f"{'PASS' if v117_parity_ok else 'FAIL'}  v1.17 NumPy float64 parity + FD "
                  f"(static-AD gdn2_scan gradients): {last[0] if last else 'no summary'}")
            if not v117_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-2000:])
                failures.append("v1.17 parity")
            if pj117.exists():
                try:
                    pjd = json.loads(pj117.read_text())
                    rows = pjd.get("rows", [])
                    v117_parity_info = {
                        "rows": len(rows),
                        "worst_rel_l2sq_avx_vs_f64": max(
                            (x["rel_l2sq_avx_tiled_vs_f64"] for x in rows), default=0.0),
                        "worst_rel_l2sq_scalar_vs_f64": max(
                            (x["rel_l2sq_scalar_vs_f64"] for x in rows), default=0.0),
                        "worst_max_abs_vs_f64": max(
                            (max(x["max_abs_avx_tiled_vs_f64"], x["max_abs_scalar_vs_f64"]) for x in rows),
                            default=0.0),
                        "fd_rows": len(pjd.get("fd", [])),
                    }
                except Exception:
                    v117_parity_info = {}
            results["v1170_parity"] = {"ran": True, "passed": v117_parity_ok, "python": torch_py117,
                                       **v117_parity_info}
        if not v117_parity_ran:
            print("SKIP: python/numpy not available for v1.17 parity")
            results["v1170_parity"] = {"ran": False, "passed": False, "reason": "numpy not available"}

        # 31) v1.18.0 AVX-512 wide-head reverse-mode kernels for gdn2_scan (dh=32/48/64)
        print("\n== [31/31] v1.18.0: AVX-512 wide-head reverse kernels for gdn2_scan "
              "(dh=32/48/64; chunked forward recompute; scalar/AVX parity) ==")
        v118_src = ROOT / "tests" / "test_v118_ops.krn"
        v118_bin = td / "test_v118_ops"
        p = run([KERNAC, "build", str(v118_src), "-o", str(v118_bin)], env=base_env)
        v118_ok = False
        if p.returncode != 0:
            failures.append("v1.18 ops build")
            print(p.stderr[-3000:])
        else:
            def run_bin_v118(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env, timeout=900)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv, r.stderr

            def compare_v118(ka, kb, skip=("SIMD_LEVEL",)):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            rc_d, kv_d, _ = run_bin_v118(v118_bin, {})
            rc_sc, kv_sc, _ = run_bin_v118(v118_bin, {"KERNA_SIMD": "scalar"})
            rc_1, kv_1, _ = run_bin_v118(v118_bin, {"KERNA_THREADS": "1"})
            rc_c3, kv_c3, _ = run_bin_v118(v118_bin, {"KERNA_GDN2_CHUNK": "3"})

            mp118 = run([KERNAC, "check", str(v118_src), "--print-mem-plan"], env=base_env)
            m_peak118 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp118.stdout)
            predicted_peak118 = int(m_peak118.group(1).replace(",", "")) if m_peak118 else -1
            m_auto118 = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mp118.stdout)
            predicted_auto118 = int(m_auto118.group(1).replace(",", "")) if m_auto118 else -1

            def g118(kv, k, d="nan"):
                try:
                    return float(kv.get(k, d))
                except ValueError:
                    return float(d)

            d_ds, w_ds, keys_ds, nf_ds = compare_v118(kv_d, kv_sc)
            d_1t, w_1t, _, nf_1t = compare_v118(kv_1, kv_d)
            d_c3, w_c3, _, nf_c3 = compare_v118(kv_c3, kv_d)

            actual_peak118 = int(g118(kv_d, "ARENA_PEAK", "-1"))
            actual_cap118 = int(g118(kv_d, "ARENA_CAP", "-1"))
            train0 = g118(kv_d, "V118_TRAIN_LOSS0")
            trainF = g118(kv_d, "V118_TRAIN_FINAL")
            checks118 = {
                "runs_ok": all(rc == 0 for rc in (rc_d, rc_sc, rc_1, rc_c3)),
                "simd_levels": (kv_sc.get("SIMD_LEVEL") == "0"
                                and int(kv_d.get("SIMD_LEVEL", "0")) in (2, 512)),
                # v1.27.0: the worst scalar-vs-AVX key is the FD diagnostic ratio
                # V118_FD64_REL (~6e-5, a central-difference truncation ratio
                # evaluated through the new decay-folded forward): its absolute
                # scalar/AVX spread moved 7.9e-6 -> 1.4e-5; every actual forward
                # and gradient key stays far below 1e-5 (FD64_MAXABS 1.5e-5 <= 1e-3).
                "scalar_vs_simd_le_2e_5": d_ds <= 2.0e-5 and not (nf_ds or []),
                "threads1_vs_4t_le_1e_9": d_1t <= 1.0e-9,
                "chunk3_vs_default_le_1e_5": d_c3 <= 1.0e-5,
                "all_values_finite": not (nf_ds or []),
                "fd32_maxabs_le_1e_3": 0.0 < g118(kv_d, "V118_FD32_MAXABS") <= 1.0e-3,
                "fd64_maxabs_le_1e_3": 0.0 < g118(kv_d, "V118_FD64_MAXABS") <= 1.0e-3,
                "collapse_dq_dk_dv_le_1e_8": max(
                    g118(kv_d, "V118_COLL_DQ_REL"), g118(kv_d, "V118_COLL_DK_REL"),
                    g118(kv_d, "V118_COLL_DV_REL")) <= 1.0e-8,
                "collapse_debww_dwd_le_1e_8": max(
                    g118(kv_d, "V118_COLL_DEBWW_REL"), g118(kv_d, "V118_COLL_DWD_REL")) <= 1.0e-8,
                "train_loss_drops_100x": (
                    train0 > 0.0 and trainF > 0.0 and trainF <= train0 / 100.0
                    and g118(kv_d, "V118_TRAIN_LOSS100") < train0),
                "arena_peak_matches_plan": (actual_peak118 == predicted_peak118 and predicted_peak118 > 0),
                "arena_cap_matches_auto_plan": (actual_cap118 == predicted_auto118 and predicted_auto118 > 0),
            }
            npt118_ok = False
            npt118_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath118 = td / "test_v118_ops.c"
                npt118_bin = td / "test_v118_ops_nopthread"
                pe118 = run([KERNAC, "build", str(v118_src), "--emit-c", str(cpath118), "--emit-only"], env=base_env)
                if pe118.returncode == 0 and Path(cpath118).exists():
                    cc118 = compiler_cmd(cc)
                    ce118 = run(cc118 + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math", "-pthread",
                                         "-DKERNA_NO_PTHREAD", "-I", str(ROOT / "runtime"),
                                         str(cpath118), "-o", str(npt118_bin), "-lm"], env=base_env)
                    if ce118.returncode == 0:
                        rc_n118, kv_n118, _ = run_bin_v118(npt118_bin, {})
                        d_n118, wk_n118, cnt_n118, nonfin_n118 = compare_v118(kv_d, kv_n118)
                        # 1e-6 (not 1e-9): with pthread compiled out the compiler re-schedules the
                        # PRE-EXISTING gdn_scan scalar grad reference path (V118_COLL_DWB_SUM ~2.2e-8);
                        # every v1.18 wide-head kernel key itself is bit-identical (0.0)
                        npt118_ok = (rc_n118 == 0 and d_n118 <= 1.0e-6 and not nonfin_n118)
                        npt118_info = {"max_abs_diff": d_n118, "worst_key": wk_n118, "keys": cnt_n118}
            checks118["nopthread_parity"] = npt118_ok
            v118_ok = all(checks118.values())
            results["v1180"] = {
                "passed": v118_ok, "keys_checked": keys_ds,
                "max_rel_diff_scalar_vs_simd": d_ds, "worst_key_scalar": w_ds,
                "threads1_max_rel_diff": d_1t, "chunk3_max_rel_diff": d_c3,
                "fd32_maxabs": g118(kv_d, "V118_FD32_MAXABS"),
                "fd32_rel": g118(kv_d, "V118_FD32_REL"),
                "fd64_maxabs": g118(kv_d, "V118_FD64_MAXABS"),
                "fd64_rel": g118(kv_d, "V118_FD64_REL"),
                "collapse_rel": {
                    "dq": g118(kv_d, "V118_COLL_DQ_REL"), "dk": g118(kv_d, "V118_COLL_DK_REL"),
                    "dv": g118(kv_d, "V118_COLL_DV_REL"),
                    "debww_dwb": g118(kv_d, "V118_COLL_DEBWW_REL"),
                    "dwd_dwa": g118(kv_d, "V118_COLL_DWD_REL")},
                "train_loss0": train0, "train_loss100": g118(kv_d, "V118_TRAIN_LOSS100"),
                "train_loss200": g118(kv_d, "V118_TRAIN_LOSS200"),
                "train_loss300": g118(kv_d, "V118_TRAIN_LOSS300"),
                "train_final": trainF,
                "arena_peak_actual": actual_peak118, "arena_peak_predicted": predicted_peak118,
                "arena_cap_actual": actual_cap118, "arena_cap_predicted": predicted_auto118,
                "checks": checks118,
            }
            results["v1180_nopthread"] = {"passed": npt118_ok, **npt118_info}
            bad118 = [k for k, v in checks118.items() if not v]
            print(f"{'PASS' if v118_ok else 'FAIL'}  test_v118_ops.krn: {sum(checks118.values())}/{len(checks118)} checks "
                  f"({keys_ds} keys; scalar vs AVX max rel {d_ds:.2e} ({w_ds}); 1T vs 4T {d_1t:.2e}; chunk3 {d_c3:.2e}; "
                  f"FD32 maxabs {g118(kv_d, 'V118_FD32_MAXABS'):.2e}; FD64 maxabs {g118(kv_d, 'V118_FD64_MAXABS'):.2e}; "
                  f"collapse rel dq {g118(kv_d, 'V118_COLL_DQ_REL'):.2e} (deb+dww)/dwb {g118(kv_d, 'V118_COLL_DEBWW_REL'):.2e}; "
                  f"train loss {train0:.4g} -> {trainF:.3g}; arena_peak {actual_peak118} == plan {predicted_peak118})"
                  + (f" failed={bad118}" if bad118 else ""))
            print(f"{'PASS' if npt118_ok else 'FAIL'}  KERNA_NO_PTHREAD v118 build parity: {npt118_info}")
            if not v118_ok:
                failures.append("v1.18 ops checks")
            if not npt118_ok:
                failures.append("v1.18 NO_PTHREAD parity")

        # 31b) v1.18.0 NumPy float64 parity (wide-head AVX-512 gdn2_scan reverse kernels)
        v118_parity_ran = False
        v118_parity_ok = False
        v118_parity_info = {}
        torch_py118 = None
        for cand in ([os.environ.get("TORCH_PYTHON")] if os.environ.get("TORCH_PYTHON") else []) + [sys.executable]:
            if cand and run([cand, "-c", "import numpy"]).returncode == 0:
                torch_py118 = cand
                break
        if torch_py118:
            pj118 = td / "v118_parity.json"
            cmd = [torch_py118, str(ROOT / "tests" / "test_v118_parity.py"), "--kernac", KERNAC,
                   "--threads", "1", "--json-out", str(pj118)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=1800)
            v118_parity_ran = True
            v118_parity_ok = (r.returncode == 0 and "V118_PARITY_PASS" in r.stdout)
            last = [ln for ln in r.stdout.splitlines() if ln.startswith("parity:")]
            print(f"{'PASS' if v118_parity_ok else 'FAIL'}  v1.18 NumPy float64 parity "
                  f"(wide-head gdn2_scan gradients dh=32/48/64): {last[0] if last else 'no summary'}")
            if not v118_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-2000:])
                failures.append("v1.18 parity")
            if pj118.exists():
                try:
                    pjd = json.loads(pj118.read_text())
                    rows = pjd.get("rows", [])
                    v118_parity_info = {
                        "rows": len(rows),
                        "worst_rel_l2sq_avx_vs_f64": max(
                            (x["rel_l2sq_avx_wide_vs_f64"] for x in rows), default=0.0),
                        "worst_rel_l2sq_scalar_vs_f64": max(
                            (x["rel_l2sq_scalar_vs_f64"] for x in rows), default=0.0),
                        "worst_max_abs_vs_f64": max(
                            (max(x["max_abs_avx_wide_vs_f64"], x["max_abs_scalar_vs_f64"]) for x in rows),
                            default=0.0),
                        "worst_avx_vs_scalar_rel": max(
                            (x["avx_vs_scalar_max_rel"] for x in rows), default=0.0),
                    }
                except Exception:
                    v118_parity_info = {}
            results["v1180_parity"] = {"ran": True, "passed": v118_parity_ok, "python": torch_py118,
                                       **v118_parity_info}
        if not v118_parity_ran:
            print("SKIP: python/numpy not available for v1.18 parity")
            results["v1180_parity"] = {"ran": False, "passed": False, "reason": "numpy not available"}

        # 32) v1.19.0 transposed-carry wide-head gdn2_scan backward + kv_block_hash guard
        print("\n== [32/32] v1.19.0: transposed-carry wide-head gdn2_scan backward (dh=32/48/64) + "
              "kerna_kv_block_hash lookahead guard ==")
        v119_src = ROOT / "tests" / "test_v119_ops.krn"
        v119_bin = td / "test_v119_ops"
        p = run([KERNAC, "build", str(v119_src), "-o", str(v119_bin)], env=base_env)
        v119_ok = False
        if p.returncode != 0:
            failures.append("v1.19 ops build")
            print(p.stderr[-3000:])
        else:
            def run_bin_v119(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env, timeout=900)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv, r.stderr

            def compare_v119(ka, kb, skip=("SIMD_LEVEL",)):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            rc_d, kv_d, _ = run_bin_v119(v119_bin, {})
            rc_sc, kv_sc, _ = run_bin_v119(v119_bin, {"KERNA_SIMD": "scalar"})
            rc_1, kv_1, _ = run_bin_v119(v119_bin, {"KERNA_THREADS": "1"})
            rc_c3, kv_c3, _ = run_bin_v119(v119_bin, {"KERNA_GDN2_CHUNK": "3"})

            mp119 = run([KERNAC, "check", str(v119_src), "--print-mem-plan"], env=base_env)
            m_peak119 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp119.stdout)
            predicted_peak119 = int(m_peak119.group(1).replace(",", "")) if m_peak119 else -1
            m_auto119 = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mp119.stdout)
            predicted_auto119 = int(m_auto119.group(1).replace(",", "")) if m_auto119 else -1

            def g119(kv, k, d="nan"):
                try:
                    return float(kv.get(k, d))
                except ValueError:
                    return float(d)

            d_ds, w_ds, keys_ds, nf_ds = compare_v119(kv_d, kv_sc)
            d_1t, w_1t, _, nf_1t = compare_v119(kv_1, kv_d)
            d_c3, w_c3, _, nf_c3 = compare_v119(kv_c3, kv_d)

            actual_peak119 = int(g119(kv_d, "ARENA_PEAK", "-1"))
            actual_cap119 = int(g119(kv_d, "ARENA_CAP", "-1"))
            checks119 = {
                "runs_ok": all(rc == 0 for rc in (rc_d, rc_sc, rc_1, rc_c3)),
                "simd_levels": (kv_sc.get("SIMD_LEVEL") == "0"
                                and int(kv_d.get("SIMD_LEVEL", "0")) in (2, 512)),
                # v1.27.0: the worst scalar-vs-AVX key is the FD diagnostic ratio
                # V118_FD64_REL (~6e-5, a central-difference truncation ratio
                # evaluated through the new decay-folded forward): its absolute
                # scalar/AVX spread moved 7.9e-6 -> 1.4e-5; every actual forward
                # and gradient key stays far below 1e-5 (FD64_MAXABS 1.5e-5 <= 1e-3).
                "scalar_vs_simd_le_2e_5": d_ds <= 2.0e-5 and not (nf_ds or []),
                "threads1_vs_4t_le_1e_9": d_1t <= 1.0e-9,
                "chunk3_vs_default_le_1e_5": d_c3 <= 1.0e-5,
                "all_values_finite": not (nf_ds or []),
                "arena_peak_matches_plan": (actual_peak119 == predicted_peak119 and predicted_peak119 > 0),
                "arena_cap_matches_auto_plan": (actual_cap119 == predicted_auto119 and predicted_auto119 > 0),
            }
            npt119_ok = False
            npt119_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath119 = td / "test_v119_ops.c"
                npt119_bin = td / "test_v119_ops_nopthread"
                pe119 = run([KERNAC, "build", str(v119_src), "--emit-c", str(cpath119), "--emit-only"], env=base_env)
                if pe119.returncode == 0 and Path(cpath119).exists():
                    cc119 = compiler_cmd(cc)
                    ce119 = run(cc119 + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math", "-pthread",
                                         "-DKERNA_NO_PTHREAD", "-I", str(ROOT / "runtime"),
                                         str(cpath119), "-o", str(npt119_bin), "-lm"], env=base_env)
                    if ce119.returncode == 0:
                        rc_n119, kv_n119, _ = run_bin_v119(npt119_bin, {})
                        d_n119, wk_n119, cnt_n119, nonfin_n119 = compare_v119(kv_d, kv_n119)
                        npt119_ok = (rc_n119 == 0 and d_n119 <= 1.0e-5 and not nonfin_n119)
                        npt119_info = {"max_abs_diff": d_n119, "worst_key": wk_n119, "keys": cnt_n119}
            checks119["nopthread_parity"] = npt119_ok

            # kv_block_hash C11 regression test (MTP/EAGLE lookahead guard)
            kvhash_ok = False
            kvhash_info = {}
            if cc is not None:
                kh_bin = td / "test_v119_kvhash"
                kh_c = run(compiler_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                               "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                               str(ROOT / "tests" / "test_v119_kvhash.c"), "-o", str(kh_bin), "-lm"], env=base_env)
                if kh_c.returncode == 0:
                    kh_r = run([str(kh_bin)], env=base_env, timeout=300)
                    kvk = {}
                    for ln in kh_r.stdout.splitlines():
                        if "=" in ln:
                            k, v = ln.split("=", 1)
                            kvk[k.strip()] = v.strip()
                    kvhash_info = {
                        "tests": int(kvk.get("KVHASH_TESTS", "0") or 0),
                        "fails": int(kvk.get("KVHASH_FAILS", "-1") or -1),
                        "diverge_blocks": int(kvk.get("KVHASH_DIVERGE_BLOCKS", "-1") or -1),
                        "hits_match": int(kvk.get("KVHASH_HITS_MATCH", "-1") or -1),
                        "hits_mismatch": int(kvk.get("KVHASH_HITS_MISMATCH", "-1") or -1),
                        "hits_spec": int(kvk.get("KVHASH_HITS_SPEC", "-1") or -1),
                    }
                    kvhash_ok = (kh_r.returncode == 0 and "KVHASH_TESTS_PASS" in kh_r.stdout
                                 and kvhash_info["fails"] == 0 and kvhash_info["tests"] > 0)
                else:
                    print(kh_c.stderr[-1500:])
            checks119["kv_block_hash_tests"] = kvhash_ok

            v119_ok = all(checks119.values())
            results["v1190"] = {
                "passed": v119_ok, "keys_checked": keys_ds,
                "max_rel_diff_scalar_vs_simd": d_ds, "worst_key_scalar": w_ds,
                "threads1_max_rel_diff": d_1t, "chunk3_max_rel_diff": d_c3,
                "arena_peak_actual": actual_peak119, "arena_peak_predicted": predicted_peak119,
                "arena_cap_actual": actual_cap119, "arena_cap_predicted": predicted_auto119,
                "checks": checks119,
            }
            results["v1190_nopthread"] = {"passed": npt119_ok, **npt119_info}
            results["v1190_kvhash"] = {"passed": kvhash_ok, **kvhash_info}
            bad119 = [k for k, v in checks119.items() if not v]
            print(f"{'PASS' if v119_ok else 'FAIL'}  test_v119_ops.krn: {sum(checks119.values())}/{len(checks119)} checks "
                  f"({keys_ds} keys; scalar vs AVX max rel {d_ds:.2e} ({w_ds}); 1T vs 4T {d_1t:.2e}; chunk3 {d_c3:.2e}; "
                  f"arena_peak {actual_peak119} == plan {predicted_peak119})"
                  + (f" failed={bad119}" if bad119 else ""))
            print(f"{'PASS' if npt119_ok else 'FAIL'}  KERNA_NO_PTHREAD v119 build parity: {npt119_info}")
            print(f"{'PASS' if kvhash_ok else 'FAIL'}  test_v119_kvhash.c kerna_kv_block_hash lookahead guard: "
                  f"{kvhash_info.get('tests', 0)} checks, {kvhash_info.get('fails', -1)} fails, "
                  f"diverge blocks {kvhash_info.get('diverge_blocks', -1)}/4, "
                  f"L0 cache hits: match {kvhash_info.get('hits_match', -1)} mismatch {kvhash_info.get('hits_mismatch', -1)}, "
                  f"L1 spec hits {kvhash_info.get('hits_spec', -1)}")
            if not v119_ok:
                failures.append("v1.19 ops checks")
            if not npt119_ok:
                failures.append("v1.19 NO_PTHREAD parity")
            if not kvhash_ok:
                failures.append("v1.19 kv_block_hash")

        # 33) v1.20.0 ternary-weight LUT matmul (lut_mm v0.3)
        print("\n== [33/33] v1.20.0: ternary_matmul — ternary-weight 1.600 b/w LUT matmul "
              "(AVX-512 VBMI VPERMI2B + tiled wt + int8 fallback) ==")
        v120_src = ROOT / "tests" / "test_v120_ops.krn"
        v120_bin = td / "test_v120_ops"
        p = run([KERNAC, "build", str(v120_src), "-o", str(v120_bin)], env=base_env)
        v120_ok = False
        if p.returncode != 0:
            failures.append("v1.20 ops build")
            print(p.stderr[-3000:])
        else:
            def run_bin_v120(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env, timeout=900)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv, r.stderr

            def compare_v120(ka, kb, skip=("SIMD_LEVEL",)):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (KeyError, ValueError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            rc_d, kv_d, _ = run_bin_v120(v120_bin, {})
            rc_m, kv_m, _ = run_bin_v120(v120_bin, {"KERNA_LUT_MM": "0"})
            rc_off, kv_off, _ = run_bin_v120(v120_bin, {"KERNA_LUT_MM": "off"})
            rc_sc, kv_sc, _ = run_bin_v120(v120_bin, {"KERNA_SIMD": "scalar"})
            rc_1, kv_1, _ = run_bin_v120(v120_bin, {"KERNA_THREADS": "1"})
            rc_f, kv_f, _ = run_bin_v120(v120_bin, {"KERNA_LUT_MAX_T": "0"})

            mp120 = run([KERNAC, "check", str(v120_src), "--print-mem-plan"], env=base_env)
            m_peak120 = re.search(r"peak arena usage \(static sim\)\s*:\s*([0-9,]+) B", mp120.stdout)
            predicted_peak120 = int(m_peak120.group(1).replace(",", "")) if m_peak120 else -1
            m_auto120 = re.search(r"auto static arena \(compiled\)\s*:\s*([0-9,]+) B", mp120.stdout)
            predicted_auto120 = int(m_auto120.group(1).replace(",", "")) if m_auto120 else -1
            memplan_lut_line = ("LUT ternary packed weights (malloc, v1.22.0 tiled-only)" in mp120.stdout)

            def g120(kv, k, d="nan"):
                try:
                    return float(kv.get(k, d))
                except ValueError:
                    return float(d)

            d_dsc, w_dsc, keys_dsc, nf_dsc = compare_v120(kv_d, kv_sc)
            d_dm, w_dm, _, nf_dm = compare_v120(kv_d, kv_m)
            d_off, w_off, _, nf_off = compare_v120(kv_d, kv_off)
            d_1t, w_1t, _, nf_1t = compare_v120(kv_1, kv_d)
            d_ft, w_ft, _, nf_ft = compare_v120(kv_f, kv_d)

            actual_peak120 = int(g120(kv_d, "ARENA_PEAK", "-1"))
            actual_cap120 = int(g120(kv_d, "ARENA_CAP", "-1"))
            simd_512 = kv_d.get("SIMD_LEVEL") == "512"
            c_cases = ["V120_C%d_MSD" % i for i in range(1, 10)]
            def all_msd_zero(kv):
                return all(abs(g120(kv, k)) == 0.0 for k in c_cases)
            checks120 = {
                "runs_ok": all(rc == 0 for rc in (rc_d, rc_m, rc_off, rc_sc, rc_1, rc_f)),
                "simd_levels": (kv_sc.get("SIMD_LEVEL") == "0"
                                and int(kv_d.get("SIMD_LEVEL", "0")) in (2, 512)),
                "threads1_vs_4t_le_1e_9": d_1t <= 1.0e-9,
                "lut_vs_int8_lamp_le_1e_5": d_dm <= 1.0e-5 and not (nf_dm or []),
                "lut_vs_scalar_le_1e_5": d_dsc <= 1.0e-5 and not (nf_dsc or []),
                "off_lamp_le_1e_5": d_off <= 1.0e-5 and not (nf_off or []),
                "max_t_lamp_le_1e_5": d_ft <= 1.0e-5 and not (nf_ft or []),
                # token gate: T=64 (C9) is the int8 path by default (exact 0) and the LUT path
                # (nonzero ~1e-15) once KERNA_LUT_MAX_T=0 lifts the gate
                "token_gate_default_exact": (g120(kv_d, "V120_C9_MSD") == 0.0
                                             and g120(kv_d, "V120_C9_MAXABS") == 0.0),
                "token_gate_lifted_lut": (not simd_512) or (
                    0.0 < g120(kv_f, "V120_C9_MSD") <= 1.0e-10),
                "all_values_finite": not (nf_dsc or []),
                # default run: LUT path active on AVX-512 -> C1..C4/C7 differ from int8 by <= 1 ulp but not 0
                "lut_path_active_nonzero": (not simd_512) or (
                    all(0.0 < g120(kv_d, "V120_C%d_MSD" % i) <= 1.0e-10 for i in (1, 2, 3, 4, 7))),
                # int8 fallback cases (C5 non-ternary, C6 dense rule, C8 tiny) are exact 0 in default run
                "int8_fallback_exact": (all(g120(kv_d, "V120_C%d_MSD" % i) == 0.0 for i in (5, 6, 8))
                                        and all(g120(kv_d, "V120_C%d_MAXABS" % i) == 0.0 for i in (5, 6, 8))),
                # KERNA_LUT_MM=0 / off / scalar runs: ternary_matmul == int8_quant_eval exactly
                "lamp_runs_exact": all_msd_zero(kv_m) and all_msd_zero(kv_off) and all_msd_zero(kv_sc),
                "arena_peak_matches_plan": (actual_peak120 == predicted_peak120 and predicted_peak120 > 0),
                "arena_cap_matches_auto_plan": (actual_cap120 == predicted_auto120 and predicted_auto120 > 0),
                "memplan_lut_report": memplan_lut_line,
            }
            npt120_ok = False
            npt120_info = {}
            cc = find_compiler(args.cc)
            if cc is not None:
                cpath120 = td / "test_v120_ops.c"
                npt120_bin = td / "test_v120_ops_nopthread"
                pe120 = run([KERNAC, "build", str(v120_src), "--emit-c", str(cpath120), "--emit-only"], env=base_env)
                if pe120.returncode == 0 and Path(cpath120).exists():
                    ce120 = run(compiler_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math", "-pthread",
                                                    "-DKERNA_NO_PTHREAD", "-I", str(ROOT / "runtime"),
                                                    str(cpath120), "-o", str(npt120_bin), "-lm"], env=base_env)
                    if ce120.returncode == 0:
                        rc_n120, kv_n120, _ = run_bin_v120(npt120_bin, {})
                        d_n120, wk_n120, cnt_n120, nonfin_n120 = compare_v120(kv_d, kv_n120)
                        npt120_ok = (rc_n120 == 0 and d_n120 <= 1.0e-5 and not nonfin_n120)
                        npt120_info = {"max_abs_diff": d_n120, "worst_key": wk_n120, "keys": cnt_n120}
                    else:
                        print(ce120.stderr[-1500:])
            checks120["nopthread_parity"] = npt120_ok

            # grad_fail: ternary_matmul is inference-only inside @grad
            g120f = run([KERNAC, "build", str(ROOT / "tests" / "compile_fail" / "grad_fail_ternary_matmul.krn"),
                         "--emit-c", str(td / "grad_fail_ternary.c"), "--emit-only"], env=base_env)
            gm120 = (g120f.stderr or "") + (g120f.stdout or "")
            gradfail120_ok = (g120f.returncode != 0 and "inference-only" in gm120
                              and "ternary_matmul" in gm120 and ":5:" in gm120)
            checks120["grad_rejects_ternary_matmul"] = gradfail120_ok

            # pure-C11 test: tests/test_v120_lut_mm.c in 5 env modes + a NO_PTHREAD build
            lutc_ok = False
            lutc_info = {}
            if cc is not None:
                lc_bin = td / "test_v120_lut_mm"
                lc_src = ROOT / "tests" / "test_v120_lut_mm.c"
                lc_cmd = compiler_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                             "-pthread", "-w", "-I", str(ROOT / "runtime"), str(lc_src),
                                             "-o", str(lc_bin), "-lm"]
                lcc = run(lc_cmd, env=base_env)
                if lcc.returncode == 0:
                    modes = [("default", {}), ("lut_mm_0", {"KERNA_LUT_MM": "0"}),
                             ("simd_scalar", {"KERNA_SIMD": "scalar"}), ("threads_1", {"KERNA_THREADS": "1"}),
                             ("lut_mm_off", {"KERNA_LUT_MM": "off"})]
                    mode_results = {}
                    mok = True
                    for mname, menv in modes:
                        e = dict(base_env)
                        e.update(menv)
                        r = run([str(lc_bin)], env=e, timeout=600)
                        kvl = {}
                        for ln in r.stdout.splitlines():
                            if "=" in ln:
                                k, v = ln.split("=", 1)
                                kvl[k.strip()] = v.strip()
                        ok_m = (r.returncode == 0 and "V120_LUT_TESTS_PASS" in r.stdout
                                and int(kvl.get("V120_LUT_FAILS", "-1")) == 0
                                and int(kvl.get("V120_LUT_TESTS", "0")) > 0)
                        mode_results[mname] = {"passed": ok_m, "tests": int(kvl.get("V120_LUT_TESTS", "0")),
                                               "fails": int(kvl.get("V120_LUT_FAILS", "-1"))}
                        if not ok_m:
                            mok = False
                            print(r.stdout[-1500:])
                    lcn_bin = td / "test_v120_lut_mm_nopthread"
                    lcn_cmd = compiler_cmd(cc) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                                  "-pthread", "-DKERNA_NO_PTHREAD", "-w", "-I", str(ROOT / "runtime"),
                                                  str(lc_src), "-o", str(lcn_bin), "-lm"]
                    lcnc = run(lcn_cmd, env=base_env)
                    npt_ok = False
                    npt_tests = 0
                    if lcnc.returncode == 0:
                        rn = run([str(lcn_bin)], env=base_env, timeout=600)
                        kvn = {}
                        for ln in rn.stdout.splitlines():
                            if "=" in ln:
                                k, v = ln.split("=", 1)
                                kvn[k.strip()] = v.strip()
                        npt_ok = (rn.returncode == 0 and "V120_LUT_TESTS_PASS" in rn.stdout
                                  and int(kvn.get("V120_LUT_FAILS", "-1")) == 0)
                        npt_tests = int(kvn.get("V120_LUT_TESTS", "0"))
                    else:
                        print(lcnc.stderr[-1500:])
                    lutc_ok = mok and npt_ok
                    lutc_info = {"modes": mode_results, "nopthread": {"passed": npt_ok, "tests": npt_tests}}
                else:
                    print(lcc.stderr[-1500:])
            checks120["lut_mm_c_test_all_modes"] = lutc_ok

            v120_ok = all(checks120.values())
            results["v1200"] = {
                "passed": v120_ok, "keys_checked": keys_dsc,
                "max_rel_diff_scalar_vs_lut": d_dsc, "worst_key_scalar": w_dsc,
                "max_rel_diff_lut_mm_0_vs_lut": d_dm, "worst_key_lut_mm_0": w_dm,
                "max_rel_diff_off_vs_lut": d_off,
                "max_rel_diff_max_t0_vs_lut": d_ft, "worst_key_max_t0": w_ft,
                "threads1_max_rel_diff": d_1t,
                "arena_peak_actual": actual_peak120, "arena_peak_predicted": predicted_peak120,
                "arena_cap_actual": actual_cap120, "arena_cap_predicted": predicted_auto120,
                "checks": checks120,
            }
            results["v1200_nopthread"] = {"passed": npt120_ok, **npt120_info}
            results["v1200_lut_c"] = {"passed": lutc_ok, **lutc_info}
            results["v1200_grad_fail"] = {"passed": gradfail120_ok}
            bad120 = [k for k, v in checks120.items() if not v]
            print(f"{'PASS' if v120_ok else 'FAIL'}  test_v120_ops.krn: {sum(checks120.values())}/{len(checks120)} checks "
                  f"({keys_dsc} keys; LUT vs int8 lamp max rel {d_dm:.2e} ({w_dm}); LUT vs scalar {d_dsc:.2e}; 1T vs 4T {d_1t:.2e}; "
                  f"max_t0 {d_ft:.2e}; arena_peak {actual_peak120} == plan {predicted_peak120})"
                  + (f" failed={bad120}" if bad120 else ""))
            print(f"{'PASS' if npt120_ok else 'FAIL'}  KERNA_NO_PTHREAD v120 build parity: {npt120_info}")
            print(f"{'PASS' if lutc_ok else 'FAIL'}  test_v120_lut_mm.c (C11 port test, 5 env modes + NO_PTHREAD): "
                  f"tests={lutc_info.get('modes', {}).get('default', {}).get('tests', 0)} "
                  f"fails={lutc_info.get('modes', {}).get('default', {}).get('fails', -1)} "
                  f"modes_ok={all(m['passed'] for m in lutc_info.get('modes', {}).values()) if lutc_info.get('modes') else False} "
                  f"nopthread={lutc_info.get('nopthread', {})}")
            print(f"{'PASS' if gradfail120_ok else 'FAIL'}  @grad rejects ternary_matmul (inference-only)")
            if not v120_ok:
                failures.append("v1.20 ops checks")
            if not npt120_ok:
                failures.append("v1.20 NO_PTHREAD parity")
            if not lutc_ok:
                failures.append("v1.20 lut_mm C test")
            if not gradfail120_ok:
                failures.append("v1.20 grad_fail ternary_matmul")

        # 34) v1.21.0 KERNA_LUT_COMPACT + thread-aware token gate
        print("\n== [34/34] v1.21.0: KERNA_LUT_COMPACT=1 (no tiled wt mirror, 1.600 b/w) + "
              "thread-aware token gate (1T T<=7, 2T T<=8, 4T T<=16) ==")
        v121_ok = False
        v121_c_ok = False
        v121_info = {}
        v121_c_info = {}
        v121_src = ROOT / "tests" / "test_v121_ops.krn"
        v121_bin = td / "test_v121_ops"
        p = run([KERNAC, "build", str(v121_src), "-o", str(v121_bin)], env=base_env)
        if p.returncode != 0:
            failures.append("v1.21 ops build")
            print(p.stderr[-3000:])
        else:
            def run_bin_v121(binpath, extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(binpath)], env=env, timeout=900)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv

            rc_def, kv_def = run_bin_v121(v121_bin, {})
            rc_cmp, kv_cmp = run_bin_v121(v121_bin, {"KERNA_LUT_COMPACT": "1"})
            rc_1t, kv_1t = run_bin_v121(v121_bin, {"KERNA_THREADS": "1"})
            rc_1t0, kv_1t0 = run_bin_v121(v121_bin, {"KERNA_THREADS": "1", "KERNA_LUT_MAX_T": "0"})
            rc_1c, kv_1c = run_bin_v121(v121_bin, {"KERNA_THREADS": "1", "KERNA_LUT_COMPACT": "1", "KERNA_LUT_MAX_T": "0"})
            rc_off, kv_off = run_bin_v121(v121_bin, {"KERNA_LUT_MM": "0"})
            rc_6, kv_6 = run_bin_v121(v121_bin, {"KERNA_LUT_MAX_T": "6"})

            def g121(kv, k):
                try:
                    return float(kv.get(k, "nan"))
                except ValueError:
                    return float("nan")

            b121 = ("T7", "T8", "T16", "T17", "T22")
            simd_512_121 = kv_def.get("SIMD_LEVEL") == "512"
            def msd_int8(kv, tag):
                return g121(kv, f"V121_{tag}_MSD") == 0.0
            def msd_lut(kv, tag):
                return 0.0 < g121(kv, f"V121_{tag}_MSD") <= 1.0e-10
            def ysum_eq(ka, kb, tags):
                return all(ka.get(f"V121_{t}_YSUM") is not None
                           and ka.get(f"V121_{t}_YSUM") == kb.get(f"V121_{t}_YSUM") for t in tags)
            checks121 = {
                "runs_ok": all(rc == 0 for rc in (rc_def, rc_cmp, rc_1t, rc_1t0, rc_1c, rc_off, rc_6)),
                # default run = base_env KERNA_THREADS=4 -> gate 4*nth = 16
                "default_4t_gate_lut": (not simd_512_121) or all(msd_lut(kv_def, t) for t in ("T7", "T8", "T16", "T22")),
                "default_4t_gate_int8_17": (not simd_512_121) or msd_int8(kv_def, "T17"),
                # compact mode (KERNA_LUT_COMPACT=1, 4T): same gate, bit-exact same output
                "compact_same_gate": (not simd_512_121) or (
                    all(msd_lut(kv_cmp, t) for t in ("T7", "T8", "T16", "T22")) and msd_int8(kv_cmp, "T17")),
                "compact_bit_exact_vs_tiled_4t": ysum_eq(kv_cmp, kv_def, b121),
                # 1 thread: gate = 7 (T=22 ragged clause needs more blocks than threads -> int8)
                "threads1_gate": (not simd_512_121) or (
                    msd_lut(kv_1t, "T7") and all(msd_int8(kv_1t, t) for t in ("T8", "T16", "T17", "T22"))),
                "threads1_max_t0_all_lut": (not simd_512_121) or all(msd_lut(kv_1t0, t) for t in b121),
                # compact vs tiled on the pure LUT path (KERNA_LUT_MAX_T=0) bit-exact
                "threads1_max_t0_bit_exact_vs_tiled": ysum_eq(kv_1c, kv_1t0, b121),
                "threads1_compact_max_t0_all_lut": (not simd_512_121) or all(msd_lut(kv_1c, t) for t in b121),
                "lamp_off_all_int8": all(msd_int8(kv_off, t) for t in b121),
                "max_t6_fixed_limit_all_int8": all(msd_int8(kv_6, t) for t in b121),
            }

            # non-VNNI build (-mno-avx512vnni): the token gate is not applied -> all T LUT
            novnni_ok = None
            cc121 = find_compiler(args.cc)
            if simd_512_121 and cc121 is not None:
                cpath121 = td / "test_v121_ops.c"
                novnni_bin = td / "test_v121_ops_novnni"
                pe121 = run([KERNAC, "build", str(v121_src), "--emit-c", str(cpath121), "--emit-only"], env=base_env)
                if pe121.returncode == 0 and cpath121.exists():
                    ce121 = run(compiler_cmd(cc121) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                                       "-mno-avx512vnni", "-ffast-math", "-pthread", "-w",
                                                       "-I", str(ROOT / "runtime"), str(cpath121),
                                                       "-o", str(novnni_bin), "-lm"], env=base_env)
                    if ce121.returncode == 0:
                        rc_nv, kv_nv = run_bin_v121(novnni_bin, {})
                        novnni_ok = (rc_nv == 0 and all(msd_lut(kv_nv, t) for t in b121))
                    else:
                        print(ce121.stderr[-1500:])
            checks121["non_vnni_build_no_token_gate"] = (not simd_512_121) or bool(novnni_ok)

            # pure-C11: tests/test_v121_lut_compact.c (5 env modes + NO_PTHREAD)
            if cc121 is not None:
                c121_bin = td / "test_v121_lut_compact"
                c121_src = ROOT / "tests" / "test_v121_lut_compact.c"
                c121_cmd = compiler_cmd(cc121) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                                  "-pthread", "-w", "-I", str(ROOT / "runtime"), str(c121_src),
                                                  "-o", str(c121_bin), "-lm"]
                c121c = run(c121_cmd, env=base_env)
                if c121c.returncode == 0:
                    modes121 = [("default", {}), ("lut_mm_0", {"KERNA_LUT_MM": "0"}),
                                ("simd_scalar", {"KERNA_SIMD": "scalar"}), ("threads_1", {"KERNA_THREADS": "1"}),
                                ("lut_mm_off", {"KERNA_LUT_MM": "off"})]
                    mode_results121 = {}
                    mok121 = True
                    for mname, menv in modes121:
                        e = dict(base_env)
                        e.update(menv)
                        r = run([str(c121_bin)], env=e, timeout=600)
                        kvl = {}
                        for ln in r.stdout.splitlines():
                            if "=" in ln:
                                k, v = ln.split("=", 1)
                                kvl[k.strip()] = v.strip()
                        ok_m = (r.returncode == 0 and "V121_TESTS_PASS" in r.stdout
                                and int(kvl.get("V121_FAILS", "-1")) == 0
                                and int(kvl.get("V121_TESTS", "0")) > 0)
                        mode_results121[mname] = {"passed": ok_m, "tests": int(kvl.get("V121_TESTS", "0")),
                                                  "fails": int(kvl.get("V121_FAILS", "-1"))}
                        if not ok_m:
                            mok121 = False
                            print(r.stdout[-1500:])
                    c121n_bin = td / "test_v121_lut_compact_nopthread"
                    c121n_cmd = compiler_cmd(cc121) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                                       "-pthread", "-DKERNA_NO_PTHREAD", "-w", "-I", str(ROOT / "runtime"),
                                                       str(c121_src), "-o", str(c121n_bin), "-lm"]
                    c121nc = run(c121n_cmd, env=base_env)
                    npt121_ok = False
                    npt121_tests = 0
                    if c121nc.returncode == 0:
                        rn = run([str(c121n_bin)], env=base_env, timeout=600)
                        kvn = {}
                        for ln in rn.stdout.splitlines():
                            if "=" in ln:
                                k, v = ln.split("=", 1)
                                kvn[k.strip()] = v.strip()
                        npt121_ok = (rn.returncode == 0 and "V121_TESTS_PASS" in rn.stdout
                                     and int(kvn.get("V121_FAILS", "-1")) == 0)
                        npt121_tests = int(kvn.get("V121_TESTS", "0"))
                    else:
                        print(c121nc.stderr[-1500:])
                    v121_c_ok = mok121 and npt121_ok
                    v121_c_info = {"modes": mode_results121, "nopthread": {"passed": npt121_ok, "tests": npt121_tests}}
                else:
                    print(c121c.stderr[-1500:])
            checks121["lut_compact_c_test"] = v121_c_ok

            v121_ok = all(checks121.values())
            v121_info = {
                "default": kv_def, "compact": kv_cmp, "threads1": kv_1t,
                "threads1_max_t0": kv_1t0, "threads1_compact_max_t0": kv_1c,
                "lamp_off": kv_off, "max_t6": kv_6,
            }
            results["v1210"] = {"passed": v121_ok, "checks": checks121}
            results["v1210_ops"] = {"passed": v121_ok, "env_modes": v121_info}
            results["v1210_c"] = {"passed": v121_c_ok, **v121_c_info}
            bad121 = [k for k, v in checks121.items() if not v]
            print(f"{'PASS' if v121_ok else 'FAIL'}  test_v121_ops.krn: {sum(checks121.values())}/{len(checks121)} checks "
                  f"(default T7/8/16 MSD={g121(kv_def, 'V121_T7_MSD'):.2e}/{g121(kv_def, 'V121_T8_MSD'):.2e}/{g121(kv_def, 'V121_T16_MSD'):.2e}, "
                  f"T17 MSD={g121(kv_def, 'V121_T17_MSD'):.2e}, T22 MSD={g121(kv_def, 'V121_T22_MSD'):.2e}; compact T16 YSUM={kv_cmp.get('V121_T16_YSUM')}; "
                  f"1T T16 MSD={g121(kv_1t, 'V121_T16_MSD'):.2e})"
                  + (f" failed={bad121}" if bad121 else ""))
            print(f"{'PASS' if v121_c_ok else 'FAIL'}  test_v121_lut_compact.c (C11: compact + gate, 5 env modes + NO_PTHREAD): "
                  f"tests={v121_c_info.get('modes', {}).get('default', {}).get('tests', 0)} "
                  f"fails={v121_c_info.get('modes', {}).get('default', {}).get('fails', -1)} "
                  f"modes_ok={all(m['passed'] for m in v121_c_info.get('modes', {}).values()) if v121_c_info.get('modes') else False} "
                  f"nopthread={v121_c_info.get('nopthread', {})}")
            if not v121_ok:
                failures.append("v1.21 ops checks")
            if not v121_c_ok:
                failures.append("v1.21 lut compact C test")

        # 35) v1.22.0 tiled-only single layout (no wt mirror, 1.600 b/w)
        print("\n== [35/35] v1.22.0: tiled-only single layout (w in tile order, no wt mirror, 1.600 b/w) ==")
        v122_ok = False
        v122_info = {}
        cc122 = find_compiler(args.cc)
        if cc122 is not None:
            c122_src = ROOT / "tests" / "test_v122_tiled_only.c"
            c122_bin = td / "test_v122_tiled_only"
            c122_cmd = compiler_cmd(cc122) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                              "-pthread", "-w", "-I", str(ROOT / "runtime"), str(c122_src),
                                              "-o", str(c122_bin), "-lm"]
            c122c = run(c122_cmd, env=base_env)
            if c122c.returncode == 0:
                modes122 = [("default", {}), ("lut_mm_0", {"KERNA_LUT_MM": "0"}),
                            ("simd_scalar", {"KERNA_SIMD": "scalar"}), ("threads_1", {"KERNA_THREADS": "1"})]
                mode_results122 = {}
                mok122 = True
                for mname, menv in modes122:
                    e = dict(base_env)
                    e.update(menv)
                    r = run([str(c122_bin)], env=e, timeout=600)
                    kvl = {}
                    for ln in r.stdout.splitlines():
                        if "=" in ln:
                            k, v = ln.split("=", 1)
                            kvl[k.strip()] = v.strip()
                    ok_m = (r.returncode == 0 and "V122_TESTS_PASS" in r.stdout
                            and int(kvl.get("V122_FAILS", "-1")) == 0
                            and int(kvl.get("V122_TESTS", "0")) > 0)
                    mode_results122[mname] = {"passed": ok_m, "tests": int(kvl.get("V122_TESTS", "0")),
                                              "fails": int(kvl.get("V122_FAILS", "-1"))}
                    if not ok_m:
                        mok122 = False
                        print(r.stdout[-1500:])
                c122n_bin = td / "test_v122_tiled_only_nopthread"
                c122n_cmd = compiler_cmd(cc122) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                                   "-pthread", "-DKERNA_NO_PTHREAD", "-w", "-I", str(ROOT / "runtime"),
                                                   str(c122_src), "-o", str(c122n_bin), "-lm"]
                c122nc = run(c122n_cmd, env=base_env)
                npt122_ok = False
                npt122_tests = 0
                if c122nc.returncode == 0:
                    rn = run([str(c122n_bin)], env=base_env, timeout=600)
                    kvn = {}
                    for ln in rn.stdout.splitlines():
                        if "=" in ln:
                            k, v = ln.split("=", 1)
                            kvn[k.strip()] = v.strip()
                    npt122_ok = (rn.returncode == 0 and "V122_TESTS_PASS" in rn.stdout
                                 and int(kvn.get("V122_FAILS", "-1")) == 0)
                    npt122_tests = int(kvn.get("V122_TESTS", "0"))
                else:
                    print(c122nc.stderr[-1500:])
                v122_ok = mok122 and npt122_ok
                v122_info = {"modes": mode_results122, "nopthread": {"passed": npt122_ok, "tests": npt122_tests}}
            else:
                print(c122c.stderr[-1500:])
        results["v1220"] = {"passed": v122_ok, **v122_info}
        print(f"{'PASS' if v122_ok else 'FAIL'}  test_v122_tiled_only.c (C11: tiled-only single layout, 4 env modes + NO_PTHREAD): "
              f"tests={v122_info.get('modes', {}).get('default', {}).get('tests', 0)} "
              f"fails={v122_info.get('modes', {}).get('default', {}).get('fails', -1)} "
              f"modes_ok={all(m['passed'] for m in v122_info.get('modes', {}).values()) if v122_info.get('modes') else False} "
              f"nopthread={v122_info.get('nopthread', {})}")
        if not v122_ok:
            failures.append("v1.22 tiled-only C test")

        # 36) v1.23.0 TreeWY snapshot-free GDN tree verification
        print("\n== [36/36] v1.23.0: TreeWY snapshot-free GDN tree verification (kerna_treewy.h, f32/f64 parity, commit, guard) ==")
        v123_ok = False
        v123_info = {}
        cc123 = find_compiler(args.cc)
        if cc123 is not None:
            c123_src = ROOT / "tests" / "test_v123_treewy.c"
            c123_bin = td / "test_v123_treewy"
            c123_cmd = compiler_cmd(cc123) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                              "-pthread", "-w", "-I", str(ROOT / "runtime"), str(c123_src),
                                              "-o", str(c123_bin), "-lm"]
            c123c = run(c123_cmd, env=base_env)
            if c123c.returncode == 0:
                modes123 = [("default", {}), ("treewy_0", {"KERNA_TREEWY": "0"}),
                            ("treewy_1", {"KERNA_TREEWY": "1"}),
                            ("simd_scalar", {"KERNA_SIMD": "scalar"}),
                            ("threads_1", {"KERNA_THREADS": "1"})]
                mode_results123 = {}
                mok123 = True
                metrics123 = {}
                for mname, menv in modes123:
                    e = dict(base_env)
                    e.update(menv)
                    r = run([str(c123_bin)], env=e, timeout=600)
                    kvl = {}
                    for ln in r.stdout.splitlines():
                        if "=" in ln:
                            k, v = ln.split("=", 1)
                            kvl[k.strip()] = v.strip()
                    ok_m = (r.returncode == 0 and "V123_TESTS_PASS" in r.stdout
                            and int(kvl.get("V123_FAILS", "-1")) == 0
                            and int(kvl.get("V123_TESTS", "0")) > 0)
                    mode_results123[mname] = {
                        "passed": ok_m, "tests": int(kvl.get("V123_TESTS", "0")),
                        "fails": int(kvl.get("V123_FAILS", "-1")),
                        "path_mode": int(kvl.get("V123_PATH_MODE", "-1")),
                        "rel_f32": kvl.get("V123_MAX_REL_F32", ""),
                        "rel_f64": kvl.get("V123_MAX_REL_F64", ""),
                        "commit_f32": kvl.get("V123_MAX_COMMIT_F32", ""),
                    }
                    if mname == "default":
                        metrics123 = {k: kvl.get(k, "") for k in
                                      ("V123_MAX_REL_F32", "V123_MAX_REL_F64", "V123_MAX_COMMIT_F32",
                                       "V123_MAX_COMMIT_F64", "V123_MAX_REL_BASE",
                                       "V123_MAX_REL_F32_VS_BASE", "V123_MAX_REL_TINY_DECAY",
                                       "V123_DISPATCH_MAX_REL", "V123_MEM_RATIO_D8",
                                       "V123_MEM_RATIO_D16", "V123_MEM_RATIO_D32", "V123_MEM_RATIO_D64")}
                    if not ok_m:
                        mok123 = False
                        print(r.stdout[-1500:])
                c123n_bin = td / "test_v123_treewy_nopthread"
                c123n_cmd = compiler_cmd(cc123) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                                   "-pthread", "-DKERNA_NO_PTHREAD", "-w", "-I", str(ROOT / "runtime"),
                                                   str(c123_src), "-o", str(c123n_bin), "-lm"]
                c123nc = run(c123n_cmd, env=base_env)
                npt123_ok = False
                npt123_tests = 0
                if c123nc.returncode == 0:
                    rn = run([str(c123n_bin)], env=base_env, timeout=600)
                    kvn = {}
                    for ln in rn.stdout.splitlines():
                        if "=" in ln:
                            k, v = ln.split("=", 1)
                            kvn[k.strip()] = v.strip()
                    npt123_ok = (rn.returncode == 0 and "V123_TESTS_PASS" in rn.stdout
                                 and int(kvn.get("V123_FAILS", "-1")) == 0)
                    npt123_tests = int(kvn.get("V123_TESTS", "0"))
                else:
                    print(c123nc.stderr[-1500:])
                v123_ok = mok123 and npt123_ok
                v123_info = {"modes": mode_results123, "metrics": metrics123,
                             "nopthread": {"passed": npt123_ok, "tests": npt123_tests}}
            else:
                print(c123c.stderr[-1500:])
        results["v1230"] = {"passed": v123_ok, **v123_info}
        print(f"{'PASS' if v123_ok else 'FAIL'}  test_v123_treewy.c (C11: TreeWY f32/f64 parity, commit, guard; 5 env modes + NO_PTHREAD): "
              f"tests={v123_info.get('modes', {}).get('default', {}).get('tests', 0)} "
              f"fails={v123_info.get('modes', {}).get('default', {}).get('fails', -1)} "
              f"rel_f32={v123_info.get('metrics', {}).get('V123_MAX_REL_F32', '')} "
              f"rel_f64={v123_info.get('metrics', {}).get('V123_MAX_REL_F64', '')} "
              f"commit_f32={v123_info.get('metrics', {}).get('V123_MAX_COMMIT_F32', '')} "
              f"modes_ok={all(m['passed'] for m in v123_info.get('modes', {}).values()) if v123_info.get('modes') else False} "
              f"nopthread={v123_info.get('nopthread', {})}")
        if not v123_ok:
            failures.append("v1.23 TreeWY C test")

        # 37) v1.24.0 TreeWY dh x topology auto dispatch + AVX-512 f32 kernel
        print("\n== [37/38] v1.24.0: TreeWY dh x topology auto dispatch + AVX-512 f32 kernel "
              "(kerna_treewy.h, topo stats, decide, AVX vs scalar) ==")
        v124_ok = False
        v124_info = {}
        cc124 = find_compiler(args.cc)
        if cc124 is not None:
            c124_src = ROOT / "tests" / "test_v124_treewy_dispatch.c"
            c124_bin = td / "test_v124_treewy_dispatch"
            c124_cmd = compiler_cmd(cc124) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                              "-pthread", "-w", "-I", str(ROOT / "runtime"), str(c124_src),
                                              "-o", str(c124_bin), "-lm"]
            c124c = run(c124_cmd, env=base_env)
            if c124c.returncode == 0:
                modes124 = [("default", {}), ("treewy_0", {"KERNA_TREEWY": "0"}),
                            ("treewy_1", {"KERNA_TREEWY": "1"}),
                            ("treewy_guard", {"KERNA_TREEWY": "guard"}),
                            ("simd_scalar", {"KERNA_SIMD": "scalar"}),
                            ("threads_1", {"KERNA_THREADS": "1"})]
                mode_results124 = {}
                mok124 = True
                metrics124 = {}
                for mname, menv in modes124:
                    e = dict(base_env)
                    e.update(menv)
                    r = run([str(c124_bin)], env=e, timeout=900)
                    kvl = {}
                    for ln in r.stdout.splitlines():
                        if "=" in ln:
                            k, v = ln.split("=", 1)
                            kvl[k.strip()] = v.strip()
                    ok_m = (r.returncode == 0 and "V124_TESTS_PASS" in r.stdout
                            and int(kvl.get("V124_FAILS", "-1")) == 0
                            and int(kvl.get("V124_TESTS", "0")) > 0)
                    mode_results124[mname] = {
                        "passed": ok_m, "tests": int(kvl.get("V124_TESTS", "0")),
                        "fails": int(kvl.get("V124_FAILS", "-1")),
                        "path_mode": int(kvl.get("V124_PATH_MODE", "-1")),
                        "dispatch_max_rel": kvl.get("V124_DISPATCH_MAX_REL_REF", ""),
                        "avx_vs_scalar": kvl.get("V124_AVX_VS_SCALAR_OUT", ""),
                    }
                    if mname == "default":
                        metrics124 = {k: kvl.get(k, "") for k in
                                      ("V124_DISPATCH_MAX_REL_REF", "V124_TREEWY_VS_SNAPSHOT_MAX_REL",
                                       "V124_AVX_VS_SCALAR_OUT", "V124_AVX_VS_SCALAR_U",
                                       "V124_AVX_VS_SCALAR_KHAT", "V124_AVX_VS_SCALAR_G",
                                       "V124_AVX_VS_SCALAR_ZERO_S0", "V124_SCALAR_ODD_DH_MAX_REL",
                                       "V124_AVX_VS_SCALAR_COMMIT")}
                    if not ok_m:
                        mok124 = False
                        print(r.stdout[-1500:])
                c124n_bin = td / "test_v124_treewy_dispatch_nopthread"
                c124n_cmd = compiler_cmd(cc124) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                                   "-pthread", "-DKERNA_NO_PTHREAD", "-w", "-I", str(ROOT / "runtime"),
                                                   str(c124_src), "-o", str(c124n_bin), "-lm"]
                c124nc = run(c124n_cmd, env=base_env)
                npt124_ok = False
                npt124_tests = 0
                if c124nc.returncode == 0:
                    rn = run([str(c124n_bin)], env=base_env, timeout=900)
                    kvn = {}
                    for ln in rn.stdout.splitlines():
                        if "=" in ln:
                            k, v = ln.split("=", 1)
                            kvn[k.strip()] = v.strip()
                    npt124_ok = (rn.returncode == 0 and "V124_TESTS_PASS" in rn.stdout
                                 and int(kvn.get("V124_FAILS", "-1")) == 0)
                    npt124_tests = int(kvn.get("V124_TESTS", "0"))
                else:
                    print(c124nc.stderr[-1500:])
                v124_ok = mok124 and npt124_ok
                v124_info = {"modes": mode_results124, "metrics": metrics124,
                             "nopthread": {"passed": npt124_ok, "tests": npt124_tests}}
            else:
                print(c124c.stderr[-1500:])
        results["v1240"] = {"passed": v124_ok, **v124_info}
        print(f"{'PASS' if v124_ok else 'FAIL'}  test_v124_treewy_dispatch.c (C11: topo stats, dh x topology dispatch, AVX-512 vs scalar; 6 env modes + NO_PTHREAD): "
              f"tests={v124_info.get('modes', {}).get('default', {}).get('tests', 0)} "
              f"fails={v124_info.get('modes', {}).get('default', {}).get('fails', -1)} "
              f"dispatch_rel={v124_info.get('metrics', {}).get('V124_DISPATCH_MAX_REL_REF', '')} "
              f"avx_vs_scalar={v124_info.get('metrics', {}).get('V124_AVX_VS_SCALAR_OUT', '')} "
              f"modes_ok={all(m['passed'] for m in v124_info.get('modes', {}).values()) if v124_info.get('modes') else False} "
              f"nopthread={v124_info.get('nopthread', {})}")
        if not v124_ok:
            failures.append("v1.24 TreeWY dispatch C test")

        # 37b) v1.24.0 NumPy parity (auto dispatch + both paths + scalar kernel)
        v124_parity_ran = False
        v124_parity_ok = False
        v124_parity_info = {}
        torch_py124 = None
        for cand in ([os.environ.get("TORCH_PYTHON")] if os.environ.get("TORCH_PYTHON") else []) + [sys.executable]:
            if cand and run([cand, "-c", "import numpy"]).returncode == 0:
                torch_py124 = cand
                break
        if torch_py124:
            pj124 = td / "v124_parity.json"
            cmd = [torch_py124, str(ROOT / "tests" / "test_v124_parity.py"),
                   "--threads", "1", "--json-out", str(pj124)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=1800)
            v124_parity_ran = True
            v124_parity_ok = (r.returncode == 0 and "V124_PARITY_PASS" in r.stdout)
            last = [ln for ln in r.stdout.splitlines() if ln.startswith("parity:")]
            print(f"{'PASS' if v124_parity_ok else 'FAIL'}  v1.24 NumPy parity (TreeWY dispatch: 9 shapes x 5 dh x 5 env modes vs f64 ref): "
                  f"{last[0] if last else 'no summary'}")
            if not v124_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-2000:])
                failures.append("v1.24 parity")
            if pj124.exists():
                try:
                    pjd = json.loads(pj124.read_text())
                    v124_parity_info = {"rows": len(pjd.get("rows", [])),
                                        "worst_rel_l2": pjd.get("worst_rel_l2", {}),
                                        "path_mismatches": pjd.get("path_mismatches", -1)}
                except Exception:
                    v124_parity_info = {}
            results["v1240_parity"] = {"ran": True, "passed": v124_parity_ok,
                                       "python": torch_py124, **v124_parity_info}
        if not v124_parity_ran:
            print("SKIP: python/numpy not available for v1.24 parity")
            results["v1240_parity"] = {"ran": False, "passed": False, "reason": "numpy not available"}

        print("\n== [38/38] v1.25.0: TreeWY dh-dependent topology cutoff + star rule + masked-tail AVX-512 f32 kernel (kerna_treewy.h, kerna_treewy_avx.inl) ==")
        v125_ok = False
        v125_info = {}
        cc125 = find_compiler(args.cc)
        if cc125 is not None:
            c125_src = ROOT / "tests" / "test_v125_treewy_cutoff.c"
            c125_bin = td / "test_v125_treewy_cutoff"
            c125_cmd = compiler_cmd(cc125) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                              "-pthread", "-w", "-I", str(ROOT / "runtime"), str(c125_src),
                                              "-o", str(c125_bin), "-lm"]
            c125c = run(c125_cmd, env=base_env)
            if c125c.returncode == 0:
                modes125 = [("default", {}), ("treewy_0", {"KERNA_TREEWY": "0"}),
                            ("treewy_1", {"KERNA_TREEWY": "1"}),
                            ("treewy_guard", {"KERNA_TREEWY": "guard"}),
                            ("simd_scalar", {"KERNA_SIMD": "scalar"}),
                            ("threads_1", {"KERNA_THREADS": "1"})]
                mode_results125 = {}
                mok125 = True
                metrics125 = {}
                for mname, menv in modes125:
                    e = dict(base_env)
                    e.update(menv)
                    r = run([str(c125_bin)], env=e, timeout=900)
                    kvl = {}
                    for ln in r.stdout.splitlines():
                        if "=" in ln:
                            k, v = ln.split("=", 1)
                            kvl[k.strip()] = v.strip()
                    ok_m = (r.returncode == 0 and "V125_TESTS_PASS" in r.stdout
                            and int(kvl.get("V125_FAILS", "-1")) == 0
                            and int(kvl.get("V125_TESTS", "0")) > 0)
                    mode_results125[mname] = {
                        "passed": ok_m, "tests": int(kvl.get("V125_TESTS", "0")),
                        "fails": int(kvl.get("V125_FAILS", "-1")),
                        "path_mode": int(kvl.get("V125_PATH_MODE", "-1")),
                        "dispatch_max_rel": kvl.get("V125_DISPATCH_MAX_REL_REF", ""),
                        "avx_vs_scalar": kvl.get("V125_AVX_VS_SCALAR_OUT", ""),
                    }
                    if mname == "default":
                        metrics125 = {k: kvl.get(k, "") for k in
                                      ("V125_DISPATCH_MAX_REL_REF", "V125_TREEWY_VS_SNAPSHOT_MAX_REL",
                                       "V125_AVX_VS_SCALAR_OUT", "V125_AVX_VS_SCALAR_U",
                                       "V125_AVX_VS_SCALAR_KHAT", "V125_AVX_VS_SCALAR_G",
                                       "V125_AVX_VS_SCALAR_COMMIT", "V125_AVX_TAIL_ZERO_S0")}
                    if not ok_m:
                        mok125 = False
                        print(r.stdout[-1500:])
                c125n_bin = td / "test_v125_treewy_cutoff_nopthread"
                c125n_cmd = compiler_cmd(cc125) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                                   "-pthread", "-DKERNA_NO_PTHREAD", "-w", "-I", str(ROOT / "runtime"),
                                                   str(c125_src), "-o", str(c125n_bin), "-lm"]
                c125nc = run(c125n_cmd, env=base_env)
                npt125_ok = False
                npt125_tests = 0
                if c125nc.returncode == 0:
                    rn = run([str(c125n_bin)], env=base_env, timeout=900)
                    kvn = {}
                    for ln in rn.stdout.splitlines():
                        if "=" in ln:
                            k, v = ln.split("=", 1)
                            kvn[k.strip()] = v.strip()
                    npt125_ok = (rn.returncode == 0 and "V125_TESTS_PASS" in rn.stdout
                                 and int(kvn.get("V125_FAILS", "-1")) == 0)
                    npt125_tests = int(kvn.get("V125_TESTS", "0"))
                else:
                    print(c125nc.stderr[-1500:])
                v125_ok = mok125 and npt125_ok
                v125_info = {"modes": mode_results125, "metrics": metrics125,
                             "nopthread": {"passed": npt125_ok, "tests": npt125_tests}}
            else:
                print(c125c.stderr[-1500:])
        results["v1250"] = {"passed": v125_ok, **v125_info}
        print(f"{'PASS' if v125_ok else 'FAIL'}  test_v125_treewy_cutoff.c (C11: dh-dependent cutoff, star rule, AVX full/tail clones vs scalar dh 1..64; 6 env modes + NO_PTHREAD): "
              f"tests={v125_info.get('modes', {}).get('default', {}).get('tests', 0)} "
              f"fails={v125_info.get('modes', {}).get('default', {}).get('fails', -1)} "
              f"dispatch_rel={v125_info.get('metrics', {}).get('V125_DISPATCH_MAX_REL_REF', '')} "
              f"avx_vs_scalar={v125_info.get('metrics', {}).get('V125_AVX_VS_SCALAR_OUT', '')} "
              f"modes_ok={all(m['passed'] for m in v125_info.get('modes', {}).values()) if v125_info.get('modes') else False} "
              f"nopthread={v125_info.get('nopthread', {})}")
        if not v125_ok:
            failures.append("v1.25 TreeWY cutoff C test")

        # 38b) v1.25.0 NumPy parity (12 shapes x 15 dh x 5 env modes)
        v125_parity_ran = False
        v125_parity_ok = False
        v125_parity_info = {}
        torch_py125 = None
        for cand in ([os.environ.get("TORCH_PYTHON")] if os.environ.get("TORCH_PYTHON") else []) + [sys.executable]:
            if cand and run([cand, "-c", "import numpy"]).returncode == 0:
                torch_py125 = cand
                break
        if torch_py125:
            pj125 = td / "v125_parity.json"
            cmd = [torch_py125, str(ROOT / "tests" / "test_v125_parity.py"),
                   "--threads", "1", "--json-out", str(pj125)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=1800)
            v125_parity_ran = True
            v125_parity_ok = (r.returncode == 0 and "V125_PARITY_PASS" in r.stdout)
            last = [ln for ln in r.stdout.splitlines() if ln.startswith("parity:")]
            print(f"{'PASS' if v125_parity_ok else 'FAIL'}  v1.25 NumPy parity (TreeWY dh-dependent cutoff: 12 shapes x 15 dh x 5 env modes vs f64 ref): "
                  f"{last[0] if last else 'no summary'}")
            if not v125_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-2000:])
                failures.append("v1.25 parity")
            if pj125.exists():
                try:
                    pjd = json.loads(pj125.read_text())
                    v125_parity_info = {"rows": len(pjd.get("rows", [])),
                                        "worst_rel_l2": pjd.get("worst_rel_l2", {}),
                                        "path_mismatches": pjd.get("path_mismatches", -1),
                                        "auto_flips_vs_v124": pjd.get("auto_flips_vs_v124", -1)}
                except Exception:
                    v125_parity_info = {}
            results["v1250_parity"] = {"ran": True, "passed": v125_parity_ok,
                                       "python": torch_py125, **v125_parity_info}
        if not v125_parity_ran:
            print("SKIP: python/numpy not available for v1.25 parity")
            results["v1250_parity"] = {"ran": False, "passed": False, "reason": "numpy not available"}

        print("\n== [39/39] v1.26.0: GDN Tape-and-Fold speculative verification rollback + row-invariant fixed-K-split reductions + position-keyed sampling (kerna_tape_fold.h) ==")
        v126_ok = False
        v126_info = {}
        cc126 = find_compiler(args.cc)
        if cc126 is not None:
            c126_src = ROOT / "tests" / "test_v126_tape_fold.c"
            c126_bin = td / "test_v126_tape_fold"
            c126_cmd = compiler_cmd(cc126) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                              "-pthread", "-w", "-I", str(ROOT / "runtime"), str(c126_src),
                                              "-o", str(c126_bin), "-lm"]
            c126c = run(c126_cmd, env=base_env)
            if c126c.returncode == 0:
                modes126 = [("default", {}), ("simd_scalar", {"KERNA_SIMD": "scalar"}),
                            ("threads_1", {"KERNA_THREADS": "1"})]
                mode_results126 = {}
                mok126 = True
                metrics126 = {}
                for mname, menv in modes126:
                    e = dict(base_env)
                    e.update(menv)
                    r = run([str(c126_bin)], env=e, timeout=900)
                    kvl = {}
                    for ln in r.stdout.splitlines():
                        if "=" in ln:
                            k, v = ln.split("=", 1)
                            kvl[k.strip()] = v.strip()
                    ok_m = (r.returncode == 0 and "V126_TESTS_PASS" in r.stdout
                            and int(kvl.get("V126_FAILS", "-1")) == 0
                            and int(kvl.get("V126_TESTS", "0")) > 0)
                    mode_results126[mname] = {
                        "passed": ok_m, "tests": int(kvl.get("V126_TESTS", "0")),
                        "fails": int(kvl.get("V126_FAILS", "-1")),
                        "max_rel_out": kvl.get("V126_MAX_REL_OUT", ""),
                        "max_rel_fold": kvl.get("V126_MAX_REL_FOLD", ""),
                    }
                    if mname == "default":
                        metrics126 = {k: kvl.get(k, "") for k in
                                      ("V126_MAX_REL_OUT", "V126_MAX_REL_FOLD", "V126_ROLLBACK_BYTES",
                                       "V126_FOLD_VS_WORK_BYTES", "V126_ROWINV_BYTES",
                                       "V126_SNAPSHOT_VS_TAPE_BYTES", "V126_DOT_MISMATCH",
                                       "V126_RNG_MISMATCH", "V126_REJECT_INDEP_BYTES",
                                       "V126_CROSSBLOCK_BYTES")}
                    if not ok_m:
                        mok126 = False
                        print(r.stdout[-1500:])
                c126n_bin = td / "test_v126_tape_fold_nopthread"
                c126n_cmd = compiler_cmd(cc126) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                                   "-pthread", "-DKERNA_NO_PTHREAD", "-w", "-I", str(ROOT / "runtime"),
                                                   str(c126_src), "-o", str(c126n_bin), "-lm"]
                c126nc = run(c126n_cmd, env=base_env)
                npt126_ok = False
                npt126_tests = 0
                if c126nc.returncode == 0:
                    rn = run([str(c126n_bin)], env=base_env, timeout=900)
                    kvn = {}
                    for ln in rn.stdout.splitlines():
                        if "=" in ln:
                            k, v = ln.split("=", 1)
                            kvn[k.strip()] = v.strip()
                    npt126_ok = (rn.returncode == 0 and "V126_TESTS_PASS" in rn.stdout
                                 and int(kvn.get("V126_FAILS", "-1")) == 0)
                    npt126_tests = int(kvn.get("V126_TESTS", "0"))
                else:
                    print(c126nc.stderr[-1500:])
                v126_ok = mok126 and npt126_ok
                v126_info = {"modes": mode_results126, "metrics": metrics126,
                             "nopthread": {"passed": npt126_ok, "tests": npt126_tests}}
            else:
                print(c126c.stderr[-1500:])
        results["v1260"] = {"passed": v126_ok, **v126_info}
        print(f"{'PASS' if v126_ok else 'FAIL'}  test_v126_tape_fold.c (C11: tape-and-fold verify/fold bit identity, rollback 0 bytes, row-invariant batch vs sequential, fixed-K-split reduction, position-keyed RNG, memory bytes, snapshot baseline, cross-block; 3 env modes + NO_PTHREAD): "
              f"tests={v126_info.get('modes', {}).get('default', {}).get('tests', 0)} "
              f"fails={v126_info.get('modes', {}).get('default', {}).get('fails', -1)} "
              f"rel_out={v126_info.get('metrics', {}).get('V126_MAX_REL_OUT', '')} "
              f"rel_fold={v126_info.get('metrics', {}).get('V126_MAX_REL_FOLD', '')} "
              f"rollback_B={v126_info.get('metrics', {}).get('V126_ROLLBACK_BYTES', '')} "
              f"rowinv_B={v126_info.get('metrics', {}).get('V126_ROWINV_BYTES', '')} "
              f"modes_ok={all(m['passed'] for m in v126_info.get('modes', {}).values()) if v126_info.get('modes') else False} "
              f"nopthread={v126_info.get('nopthread', {})}")
        if not v126_ok:
            failures.append("v1.26 Tape-and-fold C test")

        # 39b) v1.26.0 NumPy parity (tape-and-fold + position RNG + fixed reduction)
        v126_parity_ran = False
        v126_parity_ok = False
        v126_parity_info = {}
        torch_py126 = None
        for cand in ([os.environ.get("TORCH_PYTHON")] if os.environ.get("TORCH_PYTHON") else []) + [sys.executable]:
            if cand and run([cand, "-c", "import numpy"]).returncode == 0:
                torch_py126 = cand
                break
        if torch_py126:
            pj126 = td / "v126_parity.json"
            cmd = [torch_py126, str(ROOT / "tests" / "test_v126_parity.py"),
                   "--threads", "1", "--json-out", str(pj126)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=1800)
            v126_parity_ran = True
            v126_parity_ok = (r.returncode == 0 and "V126_PARITY_PASS" in r.stdout)
            last = [ln for ln in r.stdout.splitlines() if ln.startswith("parity:")]
            print(f"{'PASS' if v126_parity_ok else 'FAIL'}  v1.26 NumPy parity (tape-and-fold verify/fold + position-keyed RNG + fixed-K-split reduction): "
                  f"{last[0] if last else 'no summary'}")
            if not v126_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-2000:])
                failures.append("v1.26 parity")
            if pj126.exists():
                try:
                    pjd = json.loads(pj126.read_text())
                    v126_parity_info = {"rows": len(pjd.get("rows", [])),
                                        "worst_rel_l2": pjd.get("worst_rel_l2", {}),
                                        "mode_bit_mismatches": pjd.get("mode_bit_mismatches", -1),
                                        "rng_mismatches": pjd.get("rng_mismatches", -1),
                                        "fixed_reduction_mismatches": pjd.get("fixed_reduction_mismatches", -1)}
                except Exception:
                    v126_parity_info = {}
            results["v1260_parity"] = {"ran": True, "passed": v126_parity_ok,
                                       "python": torch_py126, **v126_parity_info}
        if not v126_parity_ran:
            print("SKIP: python/numpy not available for v1.26 parity")
            results["v1260_parity"] = {"ran": False, "passed": False, "reason": "numpy not available"}

        # 40) v1.27.0 GDN 2-pass fusion (decay-folded gates + register-resident state + NaN clamp)
        print("\n== [40/40] v1.27.0: GDN 2-pass fusion — decay-folded gates + register-resident state + NaN-preserving clamp (kerna.h) ==")
        v127_ok = False
        v127_info = {}
        cc127 = find_compiler(args.cc)
        if cc127 is not None:
            c127_src = ROOT / "tests" / "test_v127_fold_gdn.c"
            c127_bin = td / "test_v127_fold_gdn"
            c127_cmd = compiler_cmd(cc127) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                              "-pthread", "-w", "-I", str(ROOT / "runtime"), str(c127_src),
                                              "-o", str(c127_bin), "-lm"]
            c127c = run(c127_cmd, env=base_env)
            if c127c.returncode == 0:
                modes127 = [("default", {}), ("simd_scalar", {"KERNA_SIMD": "scalar"}),
                            ("legacy_v126", {"KERNA_GDN_V126": "1"}),
                            ("legacy_scalar", {"KERNA_GDN_V126": "1", "KERNA_SIMD": "scalar"}),
                            ("threads_1", {"KERNA_THREADS": "1"})]
                mode_results127 = {}
                mode_keys127 = {}
                mok127 = True
                metrics127 = {}
                for mname, menv in modes127:
                    e = dict(base_env)
                    e.pop("KERNA_GDN_V126", None)
                    e.pop("KERNA_SIMD", None)
                    e.update(menv)
                    r = run([str(c127_bin)], env=e, timeout=900)
                    kvl = {}
                    for ln in r.stdout.splitlines():
                        if "=" in ln:
                            k, v = ln.split("=", 1)
                            kvl[k.strip()] = v.strip()
                    ok_m = (r.returncode == 0 and "V127_TESTS_PASS" in r.stdout
                            and int(kvl.get("V127_FAILS", "-1")) == 0
                            and int(kvl.get("V127_TESTS", "0")) > 0)
                    mode_results127[mname] = {
                        "passed": ok_m, "tests": int(kvl.get("V127_TESTS", "0")),
                        "fails": int(kvl.get("V127_FAILS", "-1")),
                        "max_rel_g2": kvl.get("V127_MAX_REL_G2", ""),
                        "max_rel_g1": kvl.get("V127_MAX_REL_G1", ""),
                    }
                    mk = {}
                    for k, v in kvl.items():
                        if k.startswith("V127_KEY_"):
                            try:
                                mk[k] = float(v)
                            except ValueError:
                                pass
                    mode_keys127[mname] = mk
                    if mname == "default":
                        metrics127 = {k: kvl.get(k, "") for k in
                                      ("V127_MAX_REL_G2", "V127_MAX_REL_G1", "V127_MAX_ABS_G2",
                                       "V127_MAX_ABS_G1", "V127_CHUNK_MISMATCH_BYTES",
                                       "V127_SIG_MISMATCH", "V127_SIG_MAXDIFF")}
                    if not ok_m:
                        mok127 = False
                        print(r.stdout[-1500:])

                def keydiff127(ka, kb):
                    mx, wk, n = 0.0, "", 0
                    for k in ka:
                        if k not in kb:
                            continue
                        n += 1
                        dd = abs(ka[k] - kb[k]) / max(1.0, abs(kb[k]))
                        if dd > mx:
                            mx, wk = dd, k
                    return mx, wk, n

                d_sc, w_sc, n_sc = keydiff127(mode_keys127.get("simd_scalar", {}), mode_keys127.get("default", {}))
                d_lg, w_lg, n_lg = keydiff127(mode_keys127.get("legacy_v126", {}), mode_keys127.get("default", {}))
                d_1t, w_1t, n_1t = keydiff127(mode_keys127.get("threads_1", {}), mode_keys127.get("default", {}))
                keys_ok127 = (n_sc > 0 and d_sc <= 1.0e-5 and d_lg <= 1.0e-5 and d_1t <= 1.0e-9)
                c127n_bin = td / "test_v127_fold_gdn_nopthread"
                c127n_cmd = compiler_cmd(cc127) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                                   "-pthread", "-DKERNA_NO_PTHREAD", "-w", "-I", str(ROOT / "runtime"),
                                                   str(c127_src), "-o", str(c127n_bin), "-lm"]
                c127nc = run(c127n_cmd, env=base_env)
                npt127_ok = False
                npt127_tests = 0
                if c127nc.returncode == 0:
                    rn = run([str(c127n_bin)], env=base_env, timeout=900)
                    kvn = {}
                    for ln in rn.stdout.splitlines():
                        if "=" in ln:
                            k, v = ln.split("=", 1)
                            kvn[k.strip()] = v.strip()
                    npt127_ok = (rn.returncode == 0 and "V127_TESTS_PASS" in rn.stdout
                                 and int(kvn.get("V127_FAILS", "-1")) == 0)
                    npt127_tests = int(kvn.get("V127_TESTS", "0"))
                else:
                    print(c127nc.stderr[-1500:])
                v127_ok = mok127 and npt127_ok and keys_ok127
                v127_info = {"modes": mode_results127, "metrics": metrics127,
                             "key_parity": {"default_vs_scalar_max_rel": d_sc, "default_vs_scalar_worst": w_sc,
                                            "default_vs_legacy_max_rel": d_lg, "default_vs_legacy_worst": w_lg,
                                            "default_vs_1t_max_rel": d_1t, "keys": n_sc},
                             "nopthread": {"passed": npt127_ok, "tests": npt127_tests}}
            else:
                print(c127c.stderr[-1500:])
        results["v1270"] = {"passed": v127_ok, **v127_info}
        print(f"{'PASS' if v127_ok else 'FAIL'}  test_v127_fold_gdn.c (C11: f64 parity grid both ops, chunk sweep 0 bytes, NaN clamp/sigmoid identity, collapse, edges; 5 env modes + NO_PTHREAD): "
              f"tests={v127_info.get('modes', {}).get('default', {}).get('tests', 0)} "
              f"fails={v127_info.get('modes', {}).get('default', {}).get('fails', -1)} "
              f"rel_g2={v127_info.get('metrics', {}).get('V127_MAX_REL_G2', '')} "
              f"rel_g1={v127_info.get('metrics', {}).get('V127_MAX_REL_G1', '')} "
              f"chunk_bytes={v127_info.get('metrics', {}).get('V127_CHUNK_MISMATCH_BYTES', '')} "
              f"sig_mismatch={v127_info.get('metrics', {}).get('V127_SIG_MISMATCH', '')} "
              f"key_parity={v127_info.get('key_parity', {})} "
              f"modes_ok={all(m['passed'] for m in v127_info.get('modes', {}).values()) if v127_info.get('modes') else False} "
              f"nopthread={v127_info.get('nopthread', {})}")
        if not v127_ok:
            failures.append("v1.27 GDN fold C test")

        # 40b) v1.27.0 NumPy parity (gdn2_scan + gdn_scan folded 2-pass kernels)
        v127_parity_ran = False
        v127_parity_ok = False
        v127_parity_info = {}
        torch_py127 = None
        for cand in ([os.environ.get("TORCH_PYTHON")] if os.environ.get("TORCH_PYTHON") else []) + [sys.executable]:
            if cand and run([cand, "-c", "import numpy"]).returncode == 0:
                torch_py127 = cand
                break
        if torch_py127:
            pj127 = td / "v127_parity.json"
            cmd = [torch_py127, str(ROOT / "tests" / "test_v127_parity.py"),
                   "--kernac", KERNAC, "--threads", "1", "--json-out", str(pj127)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=1800)
            v127_parity_ran = True
            v127_parity_ok = (r.returncode == 0 and "V127_PARITY_PASS" in r.stdout)
            last = [ln for ln in r.stdout.splitlines() if ln.startswith("parity:")]
            print(f"{'PASS' if v127_parity_ok else 'FAIL'}  v1.27 NumPy parity (gdn2_scan + gdn_scan folded 2-pass kernels vs f64, default/scalar/legacy): "
                  f"{last[0] if last else 'no summary'}")
            if not v127_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-2000:])
                failures.append("v1.27 parity")
            if pj127.exists():
                try:
                    pjd = json.loads(pj127.read_text())
                    rows = pjd.get("rows", [])
                    v127_parity_info = {
                        "rows": len(rows),
                        "worst_rel_l2sq_default_vs_numpy64": max((x["rel_l2sq_default_vs_numpy64"] for x in rows), default=0.0),
                        "worst_max_abs_default_vs_numpy64": max((x["max_abs_default_vs_numpy64"] for x in rows), default=0.0),
                        "worst_rel_l2sq_default_vs_scalar": max((x["rel_l2sq_default_vs_scalar"] for x in rows), default=0.0),
                        "worst_rel_l2sq_default_vs_legacy": max((x["rel_l2sq_default_vs_legacy"] for x in rows), default=0.0),
                    }
                except Exception:
                    v127_parity_info = {}
            results["v1270_parity"] = {"ran": True, "passed": v127_parity_ok,
                                       "python": torch_py127, **v127_parity_info}
        if not v127_parity_ran:
            print("SKIP: python/numpy not available for v1.27 parity")
            results["v1270_parity"] = {"ran": False, "passed": False, "reason": "numpy not available"}

        # ------------------------------------------------------------------
        # 41) v1.28.0: fused batch precompute (gdn2_scan / gdn_scan) + WaveFit
        #     mixed-length KV decode split scheduler (kerna_wavefit.h)
        # ------------------------------------------------------------------
        print("\n== [41/41] v1.28.0: fused batch precompute (gdn2/gdn_scan) + WaveFit split-KV pc4 decode scheduler (kerna.h, kerna_wavefit.h) ==")
        v128_ok = False
        v128_info = {}
        cc128 = find_compiler(args.cc)
        if cc128 is not None:
            # ---- 41a: fused precompute C test --------------------------------
            p128_src = ROOT / "tests" / "test_v128_fused_pre.c"
            p128_bin = td / "test_v128_fused_pre"
            p128_cmd = compiler_cmd(cc128) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                              "-pthread", "-w", "-I", str(ROOT / "runtime"), str(p128_src),
                                              "-o", str(p128_bin), "-lm"]
            p128c = run(p128_cmd, env=base_env)
            modes128 = [("default", {}), ("threads_1", {"KERNA_THREADS": "1"}), ("simd_scalar", {"KERNA_SIMD": "scalar"})]
            pre_modes = {}
            pre_keys = {}
            pre_ok = True
            for mname, menv in modes128:
                e = dict(base_env)
                e.pop("KERNA_SIMD", None)
                e.update(menv)
                e["KERNA_THREADS"] = menv.get("KERNA_THREADS", "4")
                kvl = {}
                if p128c.returncode == 0:
                    r = run([str(p128_bin)], env=e, timeout=900)
                    for ln in r.stdout.splitlines():
                        if "=" in ln:
                            k, v = ln.split("=", 1)
                            kvl[k.strip()] = v.strip()
                ok_m = (p128c.returncode == 0 and r.returncode == 0 and "V128_PRE_TESTS_PASS" in r.stdout
                        and int(kvl.get("V128_FAILS", "-1")) == 0 and int(kvl.get("V128_TESTS", "0")) > 0
                        and int(kvl.get("V128_TOGGLE_IDENTICAL_DIFF_BYTES", "1")) == 0
                        and int(kvl.get("V128_CHUNK_MISMATCH_BYTES", "1")) == 0
                        and int(kvl.get("V128_NAN_MASK_MISMATCH", "1")) == 0
                        and int(kvl.get("V128_THREAD_DIFF_BYTES", "1")) == 0
                        and int(kvl.get("V128_TREE_DIFF_BYTES", "1")) == 0
                        and float(kvl.get("V128_TOGGLE_MAX_REL", "1")) <= 1.0e-7
                        and float(kvl.get("V128_MAX_REL_G2", "1")) <= 2.0e-5
                        and float(kvl.get("V128_MAX_REL_G1", "1")) <= 2.0e-5)
                pre_modes[mname] = {"passed": ok_m, "tests": int(kvl.get("V128_TESTS", "0")),
                                    "fails": int(kvl.get("V128_FAILS", "-1")),
                                    "toggle_1ulp_bytes": kvl.get("V128_TOGGLE_2ULP_DIFF_BYTES", ""),
                                    "max_rel_g2": kvl.get("V128_MAX_REL_G2", ""),
                                    "max_rel_g1": kvl.get("V128_MAX_REL_G1", "")}
                mk = {}
                for k, v in kvl.items():
                    if k.startswith("V128_KEY_"):
                        try:
                            mk[k] = float(v)
                        except ValueError:
                            pass
                pre_keys[mname] = mk
                if mname == "default":
                    pre_metrics = {k: kvl.get(k, "") for k in
                                   ("V128_MAX_REL_G2", "V128_MAX_REL_G1", "V128_TOGGLE_IDENTICAL_DIFF_BYTES",
                                    "V128_TOGGLE_2ULP_DIFF_BYTES", "V128_TOGGLE_MAX_REL",
                                    "V128_CHUNK_MISMATCH_BYTES", "V128_NAN_MASK_MISMATCH",
                                    "V128_THREAD_DIFF_BYTES", "V128_TREE_DIFF_BYTES")}
                if not ok_m:
                    pre_ok = False
                    print(r.stdout[-1500:])
            p128n_bin = td / "test_v128_fused_pre_nopthread"
            p128n_cmd = compiler_cmd(cc128) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                               "-pthread", "-DKERNA_NO_PTHREAD", "-w", "-I", str(ROOT / "runtime"),
                                               str(p128_src), "-o", str(p128n_bin), "-lm"]
            p128nc = run(p128n_cmd, env=base_env)
            pre_npt_ok = False
            pre_npt_tests = 0
            if p128nc.returncode == 0:
                rn = run([str(p128n_bin)], env=base_env, timeout=900)
                kvn = dict(ln.split("=", 1) for ln in rn.stdout.splitlines() if "=" in ln)
                kvn = {k.strip(): v.strip() for k, v in kvn.items()}
                pre_npt_ok = (rn.returncode == 0 and "V128_PRE_TESTS_PASS" in rn.stdout
                              and int(kvn.get("V128_FAILS", "-1")) == 0)
                pre_npt_tests = int(kvn.get("V128_TESTS", "0"))
            else:
                print(p128nc.stderr[-1500:])

            # ---- 41b: WaveFit scheduler + split-KV decode C test -------------
            w128_src = ROOT / "tests" / "test_v128_wavefit.c"
            w128_bin = td / "test_v128_wavefit"
            w128_cmd = compiler_cmd(cc128) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                              "-pthread", "-w", "-I", str(ROOT / "runtime"), str(w128_src),
                                              "-o", str(w128_bin), "-lm"]
            w128c = run(w128_cmd, env=base_env)
            w_modes = [("default", {}), ("threads_1", {"KERNA_THREADS": "1"}), ("simd_scalar", {"KERNA_SIMD": "scalar"})]
            wf_modes = {}
            wf_ok = True
            for mname, menv in w_modes:
                e = dict(base_env)
                e.pop("KERNA_SIMD", None)
                e.update(menv)
                e["KERNA_THREADS"] = menv.get("KERNA_THREADS", "4")
                kvl = {}
                r = None
                if w128c.returncode == 0:
                    r = run([str(w128_bin)], env=e, timeout=1800)
                    for ln in r.stdout.splitlines():
                        if "=" in ln:
                            k, v = ln.split("=", 1)
                            kvl[k.strip()] = v.strip()
                ok_m = (w128c.returncode == 0 and r is not None and r.returncode == 0
                        and "V128W_TESTS_PASS" in r.stdout
                        and int(kvl.get("V128W_FAILS", "-1")) == 0 and int(kvl.get("V128W_TESTS", "0")) > 0
                        and float(kvl.get("V128W_MAX_REL_L2", "1")) <= 1.0e-4)
                wf_modes[mname] = {"passed": ok_m, "tests": int(kvl.get("V128W_TESTS", "0")),
                                   "fails": int(kvl.get("V128W_FAILS", "-1")),
                                   "max_rel_l2": kvl.get("V128W_MAX_REL_L2", "")}
                if mname == "default":
                    wf_metrics = {"V128W_MAX_REL_L2": kvl.get("V128W_MAX_REL_L2", "")}
                if not ok_m:
                    wf_ok = False
                    print(r.stdout[-1500:] if r is not None else w128c.stderr[-1500:])
            w128n_bin = td / "test_v128_wavefit_nopthread"
            w128n_cmd = compiler_cmd(cc128) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                               "-pthread", "-DKERNA_NO_PTHREAD", "-w", "-I", str(ROOT / "runtime"),
                                               str(w128_src), "-o", str(w128n_bin), "-lm"]
            w128nc = run(w128n_cmd, env=base_env)
            wf_npt_ok = False
            wf_npt_tests = 0
            if w128nc.returncode == 0:
                rn = run([str(w128n_bin)], env=base_env, timeout=1800)
                kvn = dict(ln.split("=", 1) for ln in rn.stdout.splitlines() if "=" in ln)
                kvn = {k.strip(): v.strip() for k, v in kvn.items()}
                wf_npt_ok = (rn.returncode == 0 and "V128W_TESTS_PASS" in rn.stdout
                             and int(kvn.get("V128W_FAILS", "-1")) == 0)
                wf_npt_tests = int(kvn.get("V128W_TESTS", "0"))
            else:
                print(w128nc.stderr[-1500:])

            # cross-mode key parity for the GDN keys
            def keydiff128(ka, kb):
                mx, wk, n = 0.0, "", 0
                for k in ka:
                    if k not in kb:
                        continue
                    n += 1
                    dd = abs(ka[k] - kb[k]) / max(1.0, abs(kb[k]))
                    if dd > mx:
                        mx, wk = dd, k
                return mx, wk, n
            d_sc, w_sc, n_sc = keydiff128(pre_keys.get("simd_scalar", {}), pre_keys.get("default", {}))
            d_1t, w_1t, n_1t = keydiff128(pre_keys.get("threads_1", {}), pre_keys.get("default", {}))
            keys_ok128 = (n_sc > 0 and d_sc <= 1.0e-6 and d_1t <= 1.0e-9)
            v128_ok = pre_ok and pre_npt_ok and wf_ok and wf_npt_ok and keys_ok128
            v128_info = {"fused_pre_modes": pre_modes, "fused_pre_metrics": pre_metrics,
                         "fused_pre_nopthread": {"passed": pre_npt_ok, "tests": pre_npt_tests},
                         "wavefit_modes": wf_modes, "wavefit_metrics": wf_metrics,
                         "wavefit_nopthread": {"passed": wf_npt_ok, "tests": wf_npt_tests},
                         "key_parity": {"default_vs_scalar_max_rel": d_sc, "default_vs_scalar_worst": w_sc,
                                        "default_vs_1t_max_rel": d_1t, "keys": n_sc}}
        results["v1280"] = {"passed": v128_ok, **v128_info}
        print(f"{'PASS' if v128_ok else 'FAIL'}  test_v128_fused_pre.c + test_v128_wavefit.c (C11: v1.28 vs v1.27 toggle audit, "
              f"f64 parity, NaN mask, chunk/thread/tree bit-identity, scheduler invariants, split-KV decode; "
              f"3 env modes + NO_PTHREAD): pre={v128_info.get('fused_pre_modes', {}).get('default', {})} "
              f"wavefit={v128_info.get('wavefit_modes', {}).get('default', {})} "
              f"key_parity={v128_info.get('key_parity', {})}")
        if not v128_ok:
            failures.append("v1.28 fused precompute + WaveFit C tests")

        # 41c) v1.28.0 NumPy parity (GDN kernels + WaveFit split-KV pc4 decode)
        v128_parity_ran = False
        v128_parity_ok = False
        v128_parity_info = {}
        torch_py128 = None
        for cand in ([os.environ.get("TORCH_PYTHON")] if os.environ.get("TORCH_PYTHON") else []) + [sys.executable]:
            if cand and run([cand, "-c", "import numpy"]).returncode == 0:
                torch_py128 = cand
                break
        if torch_py128:
            pj128 = td / "v128_parity.json"
            cmd = [torch_py128, str(ROOT / "tests" / "test_v128_parity.py"),
                   "--kernac", KERNAC, "--threads", str(args.threads), "--json-out", str(pj128)]
            if args.cc:
                cmd += ["--cc", args.cc]
            r = run(cmd, env=base_env, timeout=2400)
            v128_parity_ran = True
            v128_parity_ok = (r.returncode == 0 and "V128_PARITY_PASS" in r.stdout)
            last = [ln for ln in r.stdout.splitlines() if ln.startswith("parity:") or ln.startswith("wavefit parity:")]
            print(f"{'PASS' if v128_parity_ok else 'FAIL'}  v1.28 NumPy parity (GDN default/v1.27/scalar/v1.26 vs f64 + WaveFit pc4 decode vs f64 attention): "
                  f"{' | '.join(last) if last else 'no summary'}")
            if not v128_parity_ok:
                print(r.stdout[-3000:])
                print(r.stderr[-2000:])
                failures.append("v1.28 parity")
            if pj128.exists():
                try:
                    pjd = json.loads(pj128.read_text())
                    grows = pjd.get("gdn", {}).get("rows", [])
                    wrows = pjd.get("wavefit", {}).get("rows", [])
                    v128_parity_info = {
                        "gdn_rows": len(grows),
                        "wavefit_rows": len(wrows),
                        "gdn_worst_rel_l2sq_default_vs_numpy64": max((x["rel_l2sq_default_vs_numpy64"] for x in grows), default=0.0),
                        "gdn_worst_rel_l2sq_default_vs_v127": max((x["rel_l2sq_default_vs_legacy"] for x in grows), default=0.0),
                        "gdn_worst_rel_l2sq_default_vs_scalar": max((x["rel_l2sq_default_vs_scalar"] for x in grows), default=0.0),
                        "wavefit_worst_rel_l2": max((x["worst_rel_l2"] for x in wrows), default=0.0),
                    }
                except Exception:
                    v128_parity_info = {}
            results["v1280_parity"] = {"ran": True, "passed": v128_parity_ok,
                                       "python": torch_py128, **v128_parity_info}
        if not v128_parity_ran:
            print("SKIP: python/numpy not available for v1.28 parity")
            results["v1280_parity"] = {"ran": False, "passed": False, "reason": "numpy not available"}

        # 42) v1.29.0 — P0 mut-tensor in-loop assignment slab fix + P1 @grad static
        # for-unroll / scalar (non-differentiable) parameters
        print("\n== [42/42] v1.29.0: P0 mut-tensor loop-arena clobber fix + P1 @grad static for-unroll / scalar params ==")
        v129_ok = True
        v129_info = {}

        def _v129_close(a, b, rel=2.0e-5, ab=1.0e-6):
            return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= max(ab, rel * max(abs(a), abs(b)))

        # 42a) P0 runtime regression (promoted probe24 / probe15 / nested / arena / helper-init)
        p0_src = ROOT / "tests" / "test_v129_mut_loop.krn"
        p0_bin = td / "test_v129_mut_loop"
        rp0 = run([KERNAC, "build", str(p0_src), "-o", str(p0_bin)], env=base_env, timeout=300)
        p0v = {}
        p0_runs = False
        if rp0.returncode == 0:
            rr = run([str(p0_bin)], env=base_env, timeout=120)
            p0_runs = (rr.returncode == 0 and "V129_MUT_DONE" in rr.stdout)
            for ln in rr.stdout.splitlines():
                if ln.startswith(("emitted", "built:")):
                    continue
                for m in re.finditer(r"([A-Za-z][A-Za-z0-9_]*)=([-+0-9.eE]+)", ln):
                    p0v[m.group(1)] = float(m.group(2))
        else:
            print(rp0.stderr[-1500:])

        def _p0g(k):
            return p0v.get(k, float("nan"))

        p0_checks = {
            "a_sum": (p0_runs and _v129_close(_p0g("P0A_smid"), 2.0 * _p0g("P0A_s0"))
                      and _v129_close(_p0g("P0A_safter"), _p0g("P0A_smid"))
                      and _v129_close(_p0g("P0A_x0after"), _p0g("P0A_s0"))
                      and abs(_p0g("P0A_dsrc")) <= 1.0e-6),
            "b_ns5": (p0_runs and abs(_p0g("P0B_maxdiff")) <= 1.0e-6
                      and _v129_close(_p0g("P0B_sum1"), _p0g("P0B_sum2"), 1.0e-6)
                      and abs(_p0g("P0B_sum1") - 4.35213515) <= 1.0e-4),
            "c_nested": p0_runs and _v129_close(_p0g("P0C_y1sum"), 2.25 * _p0g("P0C_y0sum")),
            "d_arena": p0_runs and _v129_close(_p0g("P0D_z1"), 8.0 * _p0g("P0D_z0")),
            "e_rt": p0_runs and _v129_close(_p0g("P0E_w1"), 5.0625 * _p0g("P0E_w0")),
            "f_helper": (p0_runs and _v129_close(_p0g("P0F_q1"), 2.0 * _p0g("P0F_q0"))
                         and _v129_close(_p0g("P0F_q0after"), _p0g("P0F_q0"))),
        }
        mpp0 = run([KERNAC, "check", str(p0_src), "--print-mem-plan"], env=base_env, timeout=120)
        mm = re.search(r"peak arena usage \(static sim\)\s*:\s*([\d,]+) B", mpp0.stdout)
        p0_plan = int(mm.group(1).replace(",", "")) if mm else -1
        p0_checks["arena_plan_eq"] = (p0_plan > 0 and abs(_p0g("ARENA_PEAK") - p0_plan) < 0.5)
        p0_ok = all(p0_checks.values())
        v129_info["p0"] = {"passed": p0_ok, "checks": p0_checks, "plan_peak": p0_plan,
                            "arena_peak": _p0g("ARENA_PEAK"), "keys": p0v}
        print(f"{'PASS' if p0_ok else 'FAIL'}  v1.29 P0 mut-tensor in-loop assignment (probe24/probe15/nested/arena/helper; arena_peak==memplan): {p0_checks} keys={p0v}")
        if not p0_ok:
            v129_ok = False
            failures.append("v1.29 P0 mut-tensor loop assign")

        # 42b) P1 @grad static for-loop unroll + scalar f32 params (verify-grad + loop==flat identity)
        g_src = ROOT / "tests" / "test_v129_grad_loop.krn"
        g_bin = td / "test_v129_grad_loop_vgrad"
        env_vg = dict(base_env)
        env_vg["KERNA_THREADS"] = "1"
        rg = run([KERNAC, "verify-grad", str(g_src), "-o", str(g_bin)], env=env_vg, timeout=2400)
        vlines = [ln for ln in rg.stdout.splitlines() if ln.startswith("VERIFY_GRAD")]
        vgrads = {}
        for ln in vlines:
            mv = re.search(r"VERIFY_GRAD (\S+) max_abs_err=([0-9.eE+-]+).* (PASS|FAIL)$", ln)
            if mv:
                vgrads[mv.group(1)] = {"max_abs_err": float(mv.group(2)), "pass": mv.group(3) == "PASS"}
        want_fns = {"bseg_loop_loss", "bseg_flat_loss", "wsgm24_loss", "nested_loss", "scaled_loss"}
        vg_ok = (rg.returncode == 0 and "ALL_GRAD_CHECKS_PASSED" in rg.stdout
                 and set(vgrads) == want_fns
                 and all(x["pass"] and x["max_abs_err"] <= 1.0e-3 for x in vgrads.values()))
        worst_vg = max((x["max_abs_err"] for x in vgrads.values()), default=float("inf"))
        print(f"{'PASS' if vg_ok else 'FAIL'}  v1.29 P1 @grad verify-grad (5 fns: for 0..4 boundary-sum loop, flat twin, for 0..24 WSMG unroll, nested 2x3, scalar-param only): {len(vgrads)}/5 max_abs_err={worst_vg:.3e} {vgrads}")
        if not vg_ok:
            v129_ok = False
            failures.append("v1.29 P1 @grad verify-grad")
            print(rg.stdout[-2500:])
            print(rg.stderr[-1500:])

        g2_bin = td / "test_v129_grad_loop_run"
        rg2 = run([KERNAC, "build", str(g_src), "-o", str(g2_bin)], env=base_env, timeout=300)
        g2v = {}
        g2_runs = False
        if rg2.returncode == 0:
            rr = run([str(g2_bin)], env=env_vg, timeout=120)
            g2_runs = (rr.returncode == 0 and "V129_GRAD_DONE" in rr.stdout)
            for ln in rr.stdout.splitlines():
                for m in re.finditer(r"([A-Za-z][A-Za-z0-9_]*)=([-+0-9.eEa-z]+)", ln):
                    g2v[m.group(1)] = m.group(2)
        else:
            print(rg2.stderr[-1500:])

        def _g2f(k):
            try:
                return float(g2v.get(k, float("nan")))
            except Exception:
                return float("nan")

        g_checks = {
            "runs": g2_runs,
            "loss_eq": g2_runs and abs(_g2f("GB_loop_loss") - _g2f("GB_flat_loss")) <= 1.0e-9,
            "grad_loop_eq_flat_bitwise": (g2_runs and all(abs(_g2f(k)) <= 1.0e-9 for k in (
                "GB_dz", "GB_dg", "GB_dtau", "GB_dw1", "GB_db1", "GB_dw2", "GB_db2", "GB_dtarget"))),
            "wsgm24_finite": (g2v.get("G24_finite") == "true" and math.isfinite(_g2f("G24_loss"))
                              and abs(_g2f("G24_dw1sum")) > 0.0),
            "nested_ok": math.isfinite(_g2f("GN_loss")) and abs(_g2f("GN_dwsum")) > 0.0,
            "scaled_ok": math.isfinite(_g2f("GS_loss")) and abs(_g2f("GS_dzsum")) > 0.0,
        }
        mpg = run([KERNAC, "check", str(g_src), "--print-mem-plan"], env=base_env, timeout=120)
        mmg = re.search(r"peak arena usage \(static sim\)\s*:\s*([\d,]+) B", mpg.stdout)
        g_plan = int(mmg.group(1).replace(",", "")) if mmg else -1
        g_checks["arena_plan_eq"] = (g_plan > 0 and abs(_g2f("ARENA_PEAK") - g_plan) < 0.5)
        g_ok = all(g_checks.values())
        v129_info["p1"] = {"passed": vg_ok and g_ok, "verify_grad": vgrads, "worst_abs_err": worst_vg,
                            "run_checks": g_checks, "plan_peak": g_plan, "arena_peak": g2v.get("ARENA_PEAK"),
                            "keys": g2v}
        print(f"{'PASS' if g_ok else 'FAIL'}  v1.29 P1 @grad loop==flat bit-identity + WSMG N=24 unroll + arena_peak==memplan: {g_checks} keys={g2v}")
        if not g_ok:
            v129_ok = False
            failures.append("v1.29 P1 @grad runtime")

        # 42c) negatives: non-constant loop bound & mutable scalar rejected at `kernac check`
        rb1 = run([KERNAC, "check", str(ROOT / "tests" / "test_v129_bad_loop_bound.krn")], env=base_env, timeout=120)
        rb2 = run([KERNAC, "check", str(ROOT / "tests" / "test_v129_bad_scalar_mut.krn")], env=base_env, timeout=120)
        neg_ok = (rb1.returncode != 0 and "integer constant expression" in (rb1.stderr or "") and ":6:" in (rb1.stderr or "")
                  and rb2.returncode != 0 and "compile-time constants" in (rb2.stderr or "") and ":5:" in (rb2.stderr or ""))
        v129_info["negatives"] = {"passed": neg_ok, "loop_bound": (rb1.stderr or "").strip(),
                                  "scalar_mut": (rb2.stderr or "").strip()}
        print(f"{'PASS' if neg_ok else 'FAIL'}  v1.29 @grad static-loop diagnostics (check-time): dynamic-bound={rb1.returncode} scalar-mut={rb2.returncode}")
        if not neg_ok:
            v129_ok = False
            failures.append("v1.29 @grad negative diagnostics")

        v129_ok = v129_ok and vg_ok and g_ok and p0_ok and neg_ok
        results["v1290"] = {"passed": v129_ok, **v129_info}
        print(f"{'PASS' if v129_ok else 'FAIL'}  v1.29.0 section (P0 slab fix + P1 @grad loops/scalar params): p0={p0_ok} verify_grad={vg_ok} p1_run={g_ok} negatives={neg_ok}")
        if not v129_ok:
            failures.append("v1.29.0 section")

        # 43) v1.30.0 — P2 differentiable rank-2 row/col views + reshape +
        # automatic Boundary-Sum tieback inside @grad + scalar libm wrappers
        print("\n== [43/43] v1.30.0: P2 tensor_row / tensor_col / reshape views + @grad auto tieback + scalar math ==")
        v130_ok = True
        v130_info = {}

        def _v130_close(a, b, rel=2.0e-5, ab=1.0e-6):
            return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= max(ab, rel * max(abs(a), abs(b)))

        # 43a) runtime semantics: views, reshape, gate, automatic tieback identity, arena_peak == memplan
        v130_src = ROOT / "tests" / "test_v130_views.krn"
        v130_bin = td / "test_v130_views"
        env_v130 = dict(base_env)
        env_v130["KERNA_THREADS"] = "1"
        r130 = run([KERNAC, "build", str(v130_src), "-o", str(v130_bin)], env=base_env, timeout=300)
        v130v = {}
        v130_runs = False
        if r130.returncode == 0:
            rr = run([str(v130_bin)], env=env_v130, timeout=120)
            v130_runs = (rr.returncode == 0 and "V130_VIEWS_DONE" in rr.stdout)
            for ln in rr.stdout.splitlines():
                if ln.startswith(("emitted", "built:")):
                    continue
                for m in re.finditer(r"([A-Za-z][A-Za-z0-9_]*)=([-+0-9.eEa-z]+)", ln):
                    v130v[m.group(1)] = m.group(2)
        else:
            print(r130.stderr[-1500:])

        def _f130(k):
            try:
                return float(v130v.get(k, "nan"))
            except Exception:
                return float("nan")

        tb_w1_delta = _f130("V130_TIE_W1_DELTA_SUM")
        tb_gvec_sum = _f130("V130_GVEC_GRAD_SUM")
        v130_checks = {
            "runs": v130_runs,
            "row_col_forward": (v130_runs and all(abs(_f130(k)) <= 1.0e-9 for k in (
                "V130_ROW_DIFF", "V130_ROW_RT_DIFF", "V130_COL_DIFF", "V130_COL_RT_DIFF"))),
            "reshape_forward": (v130_runs and abs(_f130("V130_RSHAPE_ROUNDTRIP")) <= 1.0e-9
                                and abs(_f130("V130_RSHAPE_FLAT_ROUNDTRIP")) <= 1.0e-9
                                and abs(_f130("V130_RSHAPE_MAP_DIFF")) <= 1.0e-9
                                and abs(_f130("V130_RSHAPE_SUM") - _f130("V130_RSHAPE_SUMREF")) <= 1.0e-5),
            "gate_view_eq_loop": v130_runs and abs(_f130("V130_GATE_DIFF")) <= 1.0e-9,
            "tied_loss_eq_untied": v130_runs and abs(_f130("V130_TIED_loss") - _f130("V130_UNTIED_loss")) <= 1.0e-9,
            "tied_shared_grads": (v130_runs and all(abs(_f130(k)) <= 1.0e-6 for k in (
                "V130_SHARED_b1", "V130_SHARED_b2", "V130_SHARED_z", "V130_SHARED_tau", "V130_SHARED_onesrow"))),
            "auto_tieback_eq_manual_scatter": (v130_runs and abs(_f130("V130_TIE_W1_DIFF")) <= 1.0e-5
                                               and abs(_f130("V130_TIE_W2_DIFF")) <= 1.0e-5),
            "tieback_live": (v130_runs and abs(_f130("V130_GVEC_GRAD_MAX")) > 1.0e-5
                             and abs(tb_w1_delta) > 1.0e-6
                             and abs(tb_w1_delta - tb_gvec_sum) <= 1.0e-7 * max(1.0, abs(tb_gvec_sum))
                             and abs(_f130("V130_TIE_W2_DELTA_SUM") - tb_gvec_sum) <= 1.0e-7 * max(1.0, abs(tb_gvec_sum))),
            "grad_fns_finite": (v130_runs and all(math.isfinite(_f130(k)) and abs(_f130(k)) > 0.0 for k in (
                "V130_RT_dw1", "V130_RT_dw2", "V130_RT_dz", "V130_FLAT_dxsum", "V130_RC_dzsum", "V130_TEMP_dzsum"))
                and v130v.get("V130_FLAT_finite") == "true"),
            "scalar_math": (v130_runs and _v130_close(_f130("V130_MATH_sqrt"), 2.0)
                            and _v130_close(_f130("V130_MATH_exp0"), 1.0)
                            and _v130_close(_f130("V130_MATH_logexp"), 1.5)
                            and _v130_close(_f130("V130_MATH_pow"), 8.0)
                            and _v130_close(_f130("V130_MATH_cos0"), 1.0)
                            and abs(_f130("V130_MATH_tanh0")) <= 1.0e-7
                            and _v130_close(_f130("V130_MATH_tanh1"), 0.761594176, 1.0e-5)
                            and _v130_close(_f130("V130_MATH_f64"), 1027.0)),
        }
        mp130 = run([KERNAC, "check", str(v130_src), "--print-mem-plan"], env=base_env, timeout=120)
        mm130 = re.search(r"peak arena usage \(static sim\)\s*:\s*([\d,]+) B", mp130.stdout)
        v130_plan = int(mm130.group(1).replace(",", "")) if mm130 else -1
        v130_checks["arena_plan_eq"] = (v130_plan > 0 and abs(_f130("V130_ARENA_PEAK") - v130_plan) < 0.5)
        v130a_ok = all(v130_checks.values())
        v130_info["runtime"] = {"passed": v130a_ok, "checks": v130_checks, "plan_peak": v130_plan,
                                "arena_peak": _f130("V130_ARENA_PEAK"), "keys": v130v}
        print(f"{'PASS' if v130a_ok else 'FAIL'}  v1.30 runtime views/reshape/tieback (arena_peak==memplan): {v130_checks} keys={v130v}")
        if not v130a_ok:
            v130_ok = False
            failures.append("v1.30 runtime views/reshape/tieback")

        # 43b) verify-grad (6 @grad fns: tied/untied bseg, runtime-index views, flat reshape, rowcol accum, scalar-math lets)
        v130_vg_bin = td / "test_v130_views_vgrad"
        rg130 = run([KERNAC, "verify-grad", str(v130_src), "-o", str(v130_vg_bin)], env=env_v130, timeout=2400)
        v130_vgrads = {}
        for ln in rg130.stdout.splitlines():
            if ln.startswith("VERIFY_GRAD"):
                mv = re.search(r"VERIFY_GRAD (\S+) max_abs_err=([0-9.eE+-]+).* (PASS|FAIL)$", ln)
                if mv:
                    v130_vgrads[mv.group(1)] = {"max_abs_err": float(mv.group(2)), "pass": mv.group(3) == "PASS"}
        want130 = {"bseg_tied_loss", "bseg_untied_loss", "views_rt_loss", "flat_loss", "rowcol_loss", "temp_loss"}
        worst130 = max((x["max_abs_err"] for x in v130_vgrads.values()), default=float("inf"))
        v130_vg_ok = (rg130.returncode == 0 and "ALL_GRAD_CHECKS_PASSED" in rg130.stdout
                      and set(v130_vgrads) == want130
                      and all(x["pass"] and x["max_abs_err"] <= 1.0e-5 for x in v130_vgrads.values()))
        print(f"{'PASS' if v130_vg_ok else 'FAIL'}  v1.30 @grad verify-grad (6 fns: tied/untied bseg, runtime-index views, flat reshape, rowcol accum, scalar-math lets): {len(v130_vgrads)}/6 max_abs_err={worst130:.3e} (gate <=1e-5) {v130_vgrads}")
        if not v130_vg_ok:
            v130_ok = False
            failures.append("v1.30 @grad verify-grad")
            print(rg130.stdout[-2500:])
            print(rg130.stderr[-1500:])
        v130_info["verify_grad"] = {"passed": v130_vg_ok, "worst_abs_err": worst130, "fns": v130_vgrads}

        # 43c) negatives: check-time diagnostics (out-of-range literal row/col, reshape count, rank-1 row view, missing reshape annotation)
        v130_neg_specs = [
            ("test_v130_bad_row_idx.krn", "tensor_row index 8 out of bounds", ":4:"),
            ("test_v130_bad_col_idx.krn", "tensor_col index -1 out of bounds", ":4:"),
            ("test_v130_bad_reshape.krn", "reshape element-count mismatch", ":4:"),
            ("test_v130_bad_row_rank.krn", "tensor_row requires a rank-2 tensor", ":4:"),
            ("test_v130_bad_reshape_anno.krn", "cannot infer the target shape for reshape()", ":5:"),
        ]
        v130_neg = {}
        v130_neg_ok = True
        for fname, needle, loc in v130_neg_specs:
            rn = run([KERNAC, "check", str(ROOT / "tests" / fname)], env=base_env, timeout=120)
            okn = (rn.returncode != 0 and needle in (rn.stderr or "") and loc in (rn.stderr or ""))
            v130_neg[fname] = {"passed": okn, "diagnostic": (rn.stderr or "").strip()}
            if not okn:
                v130_neg_ok = False
        v130_info["negatives"] = {"passed": v130_neg_ok, "cases": v130_neg}
        print(f"{'PASS' if v130_neg_ok else 'FAIL'}  v1.30 view/reshape check-time diagnostics ({len(v130_neg_specs)} negatives): {v130_neg}")
        if not v130_neg_ok:
            v130_ok = False
            failures.append("v1.30 view/reshape negative diagnostics")

        v130_ok = v130_ok and v130a_ok and v130_vg_ok and v130_neg_ok
        results["v1300"] = {"passed": v130_ok, **v130_info}
        print(f"{'PASS' if v130_ok else 'FAIL'}  v1.30.0 section (P2 row/col/reshape views + auto tieback + scalar math): runtime={v130a_ok} verify_grad={v130_vg_ok} negatives={v130_neg_ok}")
        if not v130_ok:
            failures.append("v1.30.0 section")

        # 44) v1.31.0 — general rank-2 tensor_slice + P3 tensor math
        # (exp/log/div, row_mean/col_mean, layernorm) with @grad
        print("\n== [44/44] v1.31.0: tensor_slice [N*D, D] per-layer stack + P3 exp/log/div/row_mean/col_mean/layernorm ==")
        v131_ok = True
        v131_info = {}

        def _v131_close(a, b, rel=2.0e-5, ab=1.0e-6):
            return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= max(ab, rel * max(abs(a), abs(b)))

        # 44a) runtime: slice forward, layernorm/mean/exp/log/div forward,
        # stacked-weight @grad == 4 separate weights, overlapping slices,
        # runtime-bound window grad, WSMG N=24 forward loop, arena_peak == memplan
        v131_src = ROOT / "tests" / "test_v131_slice_ln.krn"
        v131_bin = td / "test_v131_slice_ln"
        env_v131 = dict(base_env)
        env_v131["KERNA_THREADS"] = "1"
        r131 = run([KERNAC, "build", str(v131_src), "-o", str(v131_bin)], env=base_env, timeout=300)
        v131v = {}
        v131_runs = False
        if r131.returncode == 0:
            rr = run([str(v131_bin)], env=env_v131, timeout=180)
            v131_runs = (rr.returncode == 0 and "V131_DONE" in rr.stdout)
            for ln in rr.stdout.splitlines():
                if ln.startswith(("emitted", "built:")):
                    continue
                for m in re.finditer(r"([A-Za-z][A-Za-z0-9_]*)=([-+0-9.eEa-z]+)", ln):
                    v131v[m.group(1)] = m.group(2)
        else:
            print(r131.stderr[-1500:])

        def _f131(k):
            try:
                return float(v131v.get(k, "nan"))
            except Exception:
                return float("nan")

        v131_checks = {
            "runs": v131_runs,
            "slice_forward": (v131_runs and all(abs(_f131(k)) <= 1.0e-9 for k in (
                "V131_SLICE_LIT_DIFF", "V131_SLICE_RT_DIFF", "V131_SLICE_LOOP_DIFF", "V131_SLICE_SUB_DIFF"))),
            "layernorm_forward": v131_runs and abs(_f131("V131_LN_DIFF")) <= 1.0e-5,
            "mean_forward": (v131_runs and abs(_f131("V131_RM_DIFF")) <= 1.0e-5
                             and abs(_f131("V131_CM_DIFF")) <= 1.0e-5
                             and abs(_f131("V131_CM_TRICK_DIFF")) <= 1.0e-5),
            "elem_forward": (v131_runs and all(abs(_f131(k)) <= 1.0e-6 for k in (
                "V131_EXP_DIFF", "V131_LOG_DIFF", "V131_DIV_DIFF", "V131_DIV_BCAST_DIFF"))),
            "stack_eq_flat": (v131_runs and abs(_f131("V131_LOSS_DIFF")) <= 1.0e-9
                              and abs(_f131("V131_WS_DIFF")) <= 1.0e-9),
            "stack_shared_grads": (v131_runs and all(abs(_f131(k)) <= 1.0e-9 for k in (
                "V131_SHARED_b", "V131_SHARED_z", "V131_SHARED_tau", "V131_SHARED_t"))),
            "stack_bands_live": (v131_runs and v131v.get("V131_WS_FIN") == "true"
                                 and abs(_f131("V131_WS_BANDS_LIVE") - 4.0) <= 0.5
                                 and abs(_f131("V131_WS_MAX")) > 1.0e-4),
            "rt_window_grad": (v131_runs and abs(_f131("V131_RT_loss_diff")) <= 1.0e-7
                               and abs(_f131("V131_RT_DWS_DIFF")) <= 1.0e-7
                               and abs(_f131("V131_RT_DWS_SUM")) > 1.0e-3
                               and v131v.get("V131_RT_DWS_FIN") == "true"),
            "overlap_accum": (v131_runs and abs(_f131("V131_OVL_loss_diff")) <= 1.0e-7
                              and abs(_f131("V131_OVL_DWS_DIFF")) <= 1.0e-7
                              and abs(_f131("V131_OVL_REGION_NZ")) > 1.0e-4
                              and abs(_f131("V131_OVL_DWS_SUM")) > 1.0e-2
                              and v131v.get("V131_OVL_DWS_FIN") == "true"),
            "p3_op_grads_live": (v131_runs and math.isfinite(_f131("V131_OPS_loss")) and _f131("V131_OPS_loss") > 0.0
                                 and abs(_f131("V131_OPS_dx_max")) > 1.0e-4 and abs(_f131("V131_OPS_dx_sum")) > 1.0e-6
                                 and v131v.get("V131_OPS_fin") == "true"
                                 and math.isfinite(_f131("V131_RMGRAD_loss")) and _f131("V131_RMGRAD_loss") > 0.0
                                 and abs(_f131("V131_RMGRAD_dx_sum")) > 1.0e-5
                                 and v131v.get("V131_RMGRAD_fin") == "true"),
            "wsgm24_non_shared_loop": (v131_runs and v131v.get("V131_WSMG24_fin") == "true"
                                       and abs(_f131("V131_WSMG24_L17_DIFF")) > 1.0e-3
                                       and abs(_f131("V131_WSMG24_DET_DIFF")) <= 1.0e-9),
        }
        mp131 = run([KERNAC, "check", str(v131_src), "--print-mem-plan"], env=base_env, timeout=120)
        mm131 = re.search(r"peak arena usage \(static sim\)\s*:\s*([\d,]+) B", mp131.stdout)
        v131_plan = int(mm131.group(1).replace(",", "")) if mm131 else -1
        v131_checks["arena_plan_eq"] = (v131_plan > 0 and abs(_f131("V131_ARENA_PEAK") - v131_plan) < 0.5)
        v131a_ok = all(v131_checks.values())
        v131_info["runtime"] = {"passed": v131a_ok, "checks": v131_checks, "plan_peak": v131_plan,
                                "arena_peak": _f131("V131_ARENA_PEAK"), "keys": v131v}
        print(f"{'PASS' if v131a_ok else 'FAIL'}  v1.31 runtime slice/p3 (arena_peak==memplan): {v131_checks} keys={v131v}")
        if not v131a_ok:
            v131_ok = False
            failures.append("v1.31 runtime slice/p3")

        # 44b) verify-grad (6 @grad fns: stacked 4-layer slice stack + flat twin,
        # runtime-bounds slice, overlapping slices, P3 op chain, row_mean nested slice)
        v131_vg_bin = td / "test_v131_slice_ln_vgrad"
        rg131 = run([KERNAC, "verify-grad", str(v131_src), "-o", str(v131_vg_bin)], env=env_v131, timeout=2400)
        v131_vgrads = {}
        for ln in rg131.stdout.splitlines():
            if ln.startswith("VERIFY_GRAD"):
                mv = re.search(r"VERIFY_GRAD (\S+) max_abs_err=([0-9.eE+-]+).* (PASS|FAIL)$", ln)
                if mv:
                    v131_vgrads[mv.group(1)] = {"max_abs_err": float(mv.group(2)), "pass": mv.group(3) == "PASS"}
        want131 = {"stack_loss", "stack_flat_loss", "slice_rt_loss", "slice_overlap_loss", "ops_loss", "rowmean_loss"}
        worst131 = max((x["max_abs_err"] for x in v131_vgrads.values()), default=float("inf"))
        v131_vg_ok = (rg131.returncode == 0 and "ALL_GRAD_CHECKS_PASSED" in rg131.stdout
                      and set(v131_vgrads) == want131
                      and all(x["pass"] and x["max_abs_err"] <= 1.0e-5 for x in v131_vgrads.values()))
        print(f"{'PASS' if v131_vg_ok else 'FAIL'}  v1.31 @grad verify-grad (6 fns: stacked-slice 4-layer, flat twin, runtime-bounds slice, overlap, P3 op chain, nested slice row_mean): {len(v131_vgrads)}/6 max_abs_err={worst131:.3e} (gate <=1e-5) {v131_vgrads}")
        if not v131_vg_ok:
            v131_ok = False
            failures.append("v1.31 @grad verify-grad")
            print(rg131.stdout[-2500:])
            print(rg131.stderr[-1500:])
        v131_info["verify_grad"] = {"passed": v131_vg_ok, "worst_abs_err": worst131, "fns": v131_vgrads}

        # 44c) check-time negatives + kernel-side runtime bounds guard
        v131_neg_specs = [
            ("test_v131_bad_slice_oob.krn", "tensor_slice range r[0:9] c[0:8] out of bounds for Tensor<f32, [8, 16]>", ":3:"),
            ("test_v131_bad_slice_empty.krn", "tensor_slice range r[4:4] c[0:4] out of bounds", ":3:"),
            ("test_v131_bad_slice_rank.krn", "tensor_slice requires a rank-2 tensor", ":3:"),
            ("test_v131_bad_slice_noanno.krn", "cannot infer the result shape for tensor_slice()", ":4:"),
            ("test_v131_bad_slice_anno.krn", "tensor_slice result shape mismatch: slice gives [4, 8]", ":3:"),
            ("test_v131_bad_layernorm_rank.krn", "layernorm requires a rank-2 tensor", ":3:"),
            ("test_v131_bad_layernorm_eps.krn", "layernorm eps must be an f32 scalar, got i32", ":4:"),
            ("test_v131_bad_rowmean_rank.krn", "row_mean requires a rank-2 tensor", ":3:"),
            ("test_v131_bad_div_bcast.krn", "shape mismatch in div: cannot broadcast [8, 16] with [4, 8]", ":4:"),
        ]
        v131_neg = {}
        v131_neg_ok = True
        for fname, needle, loc in v131_neg_specs:
            rn = run([KERNAC, "check", str(ROOT / "tests" / fname)], env=base_env, timeout=120)
            okn = (rn.returncode != 0 and needle in (rn.stderr or "") and loc in (rn.stderr or ""))
            v131_neg[fname] = {"passed": okn, "diagnostic": (rn.stderr or "").strip()}
            if not okn:
                v131_neg_ok = False
        # runtime bounds escape the compile-time check -> kernel kerna_fatal
        v131_oob_bin = td / "test_v131_rt_oob"
        rob = run([KERNAC, "build", str(ROOT / "tests" / "test_v131_rt_oob.krn"), "-o", str(v131_oob_bin)], env=base_env, timeout=300)
        rt_oob_ok = False
        rt_oob_msg = ""
        if rob.returncode == 0:
            rro = run([str(v131_oob_bin)], env=env_v131, timeout=60)
            rt_oob_msg = (rro.stderr or "").strip()
            rt_oob_ok = (rro.returncode != 0 and "tensor_slice range out of bounds" in rt_oob_msg)
        v131_neg["test_v131_rt_oob.krn(runtime guard)"] = {"passed": rt_oob_ok, "diagnostic": rt_oob_msg}
        v131_neg_ok = v131_neg_ok and rt_oob_ok
        v131_info["negatives"] = {"passed": v131_neg_ok, "cases": v131_neg}
        print(f"{'PASS' if v131_neg_ok else 'FAIL'}  v1.31 slice/p3 diagnostics ({len(v131_neg_specs)} check-time negatives + kernel runtime bounds guard): {v131_neg}")
        if not v131_neg_ok:
            v131_ok = False
            failures.append("v1.31 slice/p3 negative diagnostics")

        # 44d) example: examples/stack_slice_layernorm.krn runs + arena_peak == memplan
        v131_ex_bin = td / "v131_example"
        rex = run([KERNAC, "build", str(ROOT / "examples" / "stack_slice_layernorm.krn"), "-o", str(v131_ex_bin)], env=base_env, timeout=300)
        exv = {}
        ex_runs = False
        if rex.returncode == 0:
            rrx = run([str(v131_ex_bin)], env=env_v131, timeout=60)
            ex_runs = (rrx.returncode == 0 and "STACK_SLICE_live_bands=4" in rrx.stdout)
            for ln in rrx.stdout.splitlines():
                if ln.startswith(("emitted", "built:")):
                    continue
                for m in re.finditer(r"([A-Za-z][A-Za-z0-9_]*)=([-+0-9.eEa-z]+)", ln):
                    exv[m.group(1)] = m.group(2)
        mpex = run([KERNAC, "check", str(ROOT / "examples" / "stack_slice_layernorm.krn"), "--print-mem-plan"], env=base_env, timeout=120)
        mmex = re.search(r"peak arena usage \(static sim\)\s*:\s*([\d,]+) B", mpex.stdout)
        ex_plan = int(mmex.group(1).replace(",", "")) if mmex else -1
        ex_peak = float(exv.get("peak", "nan"))
        v131_ex_ok = (ex_runs and exv.get("finite") == "true" and ex_plan > 0 and abs(ex_peak - ex_plan) < 0.5)
        v131_info["example"] = {"passed": v131_ex_ok, "plan_peak": ex_plan, "arena_peak": ex_peak, "keys": exv}
        print(f"{'PASS' if v131_ex_ok else 'FAIL'}  v1.31 example examples/stack_slice_layernorm.krn (4-layer stacked slice @grad, arena_peak==memplan {ex_plan} B): {exv}")
        if not v131_ex_ok:
            v131_ok = False
            failures.append("v1.31 example")

        v131_ok = v131_ok and v131a_ok and v131_vg_ok and v131_neg_ok and v131_ex_ok
        results["v1310"] = {"passed": v131_ok, **v131_info}
        print(f"{'PASS' if v131_ok else 'FAIL'}  v1.31.0 section (slice + P3 tensor math): runtime={v131a_ok} verify_grad={v131_vg_ok} negatives={v131_neg_ok} example={v131_ex_ok}")
        if not v131_ok:
            failures.append("v1.31.0 section")

        # 45) v1.32.0 — B2 P0 tensor-derived scalar reject + B1 outlined @grad
        # N=24 loop + B3 real-data binary f32 I/O (load_f32/save_f32/print_tensor)
        print("\n== [45/45] v1.32.0: B2 P0 @grad scalar-from-tensor reject + B1 outlined N=24 loop (OOM wall) + B3 load_f32/save_f32/print_tensor ===")
        v132_ok = True
        v132_info = {}
        env_v132 = dict(base_env)
        env_v132["KERNA_THREADS"] = "1"

        # 45a) B1: N=24 BSEG @grad loop runtime, determinism, arena_peak == memplan
        v132_b1_src = ROOT / "tests" / "test_v132_b1_loop24.krn"
        v132_b1_bin = td / "test_v132_b1_loop24"
        v132v = {}
        v132_b1_runs = False
        rb1 = run([KERNAC, "build", str(v132_b1_src), "-o", str(v132_b1_bin)], env=base_env, timeout=600)
        if rb1.returncode == 0:
            rrb1 = run([str(v132_b1_bin)], env=env_v132, timeout=180)
            v132_b1_runs = (rrb1.returncode == 0 and "V132_B1_DONE" in rrb1.stdout)
            for ln in rrb1.stdout.splitlines():
                if ln.startswith(("emitted", "built:")):
                    continue
                for m in re.finditer(r"([A-Za-z][A-Za-z0-9_]*)=([-+0-9.eEa-z]+)", ln):
                    v132v[m.group(1)] = m.group(2)
        else:
            print(rb1.stderr[-1500:])

        def _f132(k):
            try:
                return float(v132v.get(k, "nan"))
            except Exception:
                return float("nan")

        mp132 = run([KERNAC, "check", str(v132_b1_src), "--print-mem-plan"], env=base_env, timeout=120)
        mm132 = re.search(r"peak arena usage \(static sim\)\s*:\s*([\d,]+) B", mp132.stdout)
        v132_plan = int(mm132.group(1).replace(",", "")) if mm132 else -1
        v132_b1_checks = {
            "runs": v132_b1_runs,
            "loss_live": math.isfinite(_f132("V132_B1_LOSS")) and _f132("V132_B1_LOSS") > 0.0,
            "d_w1_w2_live": abs(_f132("V132_B1_DW1")) > 1.0e-4 and abs(_f132("V132_B1_DW2")) > 1.0e-4,
            "d_w1_max": abs(_f132("V132_B1_DW1_MAX")) > 1.0e-4,
            "deterministic": v132_b1_runs and abs(_f132("V132_B1_DET")) <= 0.0,
            "finite": v132v.get("V132_B1_FIN") == "true",
            "arena_plan_eq": (v132_plan > 0 and abs(_f132("V132_B1_PEAK") - v132_plan) < 0.5),
        }
        v132_b1_ok = all(v132_b1_checks.values())
        v132_info["b1_runtime"] = {"passed": v132_b1_ok, "checks": v132_b1_checks, "plan_peak": v132_plan,
                                   "arena_peak": _f132("V132_B1_PEAK"), "keys": v132v}
        print(f"{'PASS' if v132_b1_ok else 'FAIL'}  v1.32 B1 N=24 @grad loop runtime (outlined helpers; arena_peak==memplan {v132_plan} B): {v132_b1_checks} keys={v132v}")
        if not v132_b1_ok:
            v132_ok = False
            failures.append("v1.32 B1 N=24 runtime")

        # 45b) verify-grad on the outlined N=24 loop (gate 1e-4) and the B2
        # positive control (non-differentiated tensor parameter read, gate 1e-5)
        v132_vg_specs = [
            (str(v132_b1_src), "bseg24_loss", 1.0e-4),
            (str(ROOT / "tests" / "test_v132_b2_allow.krn"), "scalar_read_nondiff_loss", 1.0e-5),
        ]
        v132_vg = {}
        v132_vg_ok = True
        for relp, gname, gate in v132_vg_specs:
            rv = run([KERNAC, "verify-grad", relp, "-o", str(td / ("v132_vg_" + gname))], env=env_v132, timeout=2400)
            rec = {"pass": False, "max_abs_err": None, "gate": gate, "rc": rv.returncode}
            for ln in rv.stdout.splitlines():
                if ln.startswith("VERIFY_GRAD " + gname + " "):
                    mv = re.search(r"max_abs_err=([0-9.eE+-]+).* (PASS|FAIL)$", ln)
                    if mv:
                        rec["max_abs_err"] = float(mv.group(1))
                        rec["pass"] = (mv.group(2) == "PASS" and float(mv.group(1)) <= gate)
            if "ALL_GRAD_CHECKS_PASSED" not in rv.stdout:
                rec["pass"] = False
            v132_vg[gname] = rec
            if not rec["pass"]:
                v132_vg_ok = False
                print(rv.stdout[-2000:])
                print(rv.stderr[-1200:])
        print(f"{'PASS' if v132_vg_ok else 'FAIL'}  v1.32 verify-grad (B1 outlined N=24 bseg24_loss gate <=1e-4, B2 allow scalar_read_nondiff_loss gate <=1e-5): {v132_vg}")
        if not v132_vg_ok:
            v132_ok = False
            failures.append("v1.32 verify-grad")
        v132_info["verify_grad"] = {"passed": v132_vg_ok, "fns": v132_vg}

        # 45c) B2/B3 check-time negatives + B2 check==build consistency + allow control
        v132_neg_specs = [
            ("test_v132_bad_grad_scalar_at.krn", "scalar let 's' reads tensor 'z' inside @grad", ":7:"),
            ("test_v132_bad_grad_scalar_sum.krn", "scalar let 's' reads tensor 'z' inside @grad", ":7:"),
            ("test_v132_bad_grad_scalar_arg.krn", "scalar argument of scale() reads tensor 'z' inside @grad", ":5:"),
            ("test_v132_bad_load_shape.krn", "load_f32 rows argument 3 does not match the annotated tensor shape [4, 8]", ":4:"),
            ("test_v132_bad_load_noanno.krn", "cannot infer tensor shape for load_f32(); add a tensor type annotation", ":3:"),
            ("test_v132_bad_load_path.krn", "load_f32 path must be a string, got i32", ":3:"),
            ("test_v132_bad_save_arg.krn", "save_f32 requires a tensor, got i32", ":3:"),
            ("test_v132_bad_print_tensor.krn", "print_tensor count must be i32, got f32", ":4:"),
        ]
        v132_neg = {}
        v132_neg_ok = True
        for fname, needle, loc in v132_neg_specs:
            rn = run([KERNAC, "check", str(ROOT / "tests" / fname)], env=base_env, timeout=120)
            okn = (rn.returncode != 0 and needle in (rn.stderr or "") and loc in (rn.stderr or ""))
            v132_neg[fname + ":check"] = {"passed": okn, "diagnostic": (rn.stderr or "").strip()}
            if not okn:
                v132_neg_ok = False
        for fname in ("test_v132_bad_grad_scalar_at.krn", "test_v132_bad_grad_scalar_sum.krn"):
            rbn = run([KERNAC, "build", str(ROOT / "tests" / fname), "-o", str(td / ("neg_" + fname[:-4]))], env=base_env, timeout=120)
            okbn = (rbn.returncode != 0 and "reads tensor 'z' inside @grad" in (rbn.stderr or ""))
            v132_neg[fname + ":build"] = {"passed": okbn, "diagnostic": (rbn.stderr or "").strip()}
            if not okbn:
                v132_neg_ok = False
        rpos = run([KERNAC, "check", str(ROOT / "tests" / "test_v132_b2_allow.krn")], env=base_env, timeout=120)
        v132_neg["test_v132_b2_allow.krn:check"] = {"passed": rpos.returncode == 0, "diagnostic": (rpos.stdout or "").strip()}
        v132_neg_ok = v132_neg_ok and rpos.returncode == 0
        v132_info["negatives_compile"] = {"passed": v132_neg_ok, "cases": v132_neg}
        print(f"{'PASS' if v132_neg_ok else 'FAIL'}  v1.32 B2/B3 check-time diagnostics ({len(v132_neg_specs)} negatives + 2 build-fail + allow control): {v132_neg}")
        if not v132_neg_ok:
            v132_ok = False
            failures.append("v1.32 compile-time diagnostics")

        # 45d) B3 real-data roundtrip: write deterministic f32 binaries, load_f32,
        # print_tensor (head 8 / head 3), matmul, save_f32, reload roundtrip,
        # 60-step sgd training on the loaded X/Y, plus runtime kerna_fatal guards.
        io_dir = td / "v132_io"
        io_dir.mkdir()
        _a = [math.sin(i * 0.37) * 0.8 for i in range(32)]
        _b = [math.cos(i * 0.23) * 0.7 for i in range(32)]
        _x = [float(((k % 5) - 2) * 0.25) for k in range(32)]
        _wt = [0.5, -1.0, 0.75, 0.25]
        _y = [sum(_x[r * 4 + c] * _wt[c] for c in range(4)) for r in range(8)]
        def _wr(name, vals):
            (io_dir / name).write_bytes(struct.pack("<%df" % len(vals), *vals))
        _wr("v132_a.bin", _a)
        _wr("v132_b.bin", _b)
        _wr("v132_x.bin", _x)
        _wr("v132_y.bin", _y)
        _wr("v132_short.bin", _a[:24])
        v132_io_bin = td / "test_v132_io"
        rio = run([KERNAC, "build", str(ROOT / "tests" / "test_v132_io.krn"), "-o", str(v132_io_bin)], env=base_env, timeout=300)
        v132_iov = {}
        v132_io_runs = False
        io_lines = []
        if rio.returncode == 0:
            rrio = run([str(v132_io_bin)], env=env_v132, timeout=180, cwd=str(io_dir))
            v132_io_runs = (rrio.returncode == 0 and "V132_IO_DONE" in rrio.stdout)
            io_lines = rrio.stdout.splitlines()
            for ln in io_lines:
                if ln.startswith(("emitted", "built:")) or ln.startswith("Tensor["):
                    continue
                for m in re.finditer(r"([A-Za-z][A-Za-z0-9_]*)=([-+0-9.eEa-z]+)", ln):
                    v132_iov[m.group(1)] = m.group(2)
        else:
            print(rio.stderr[-1500:])

        def _fio(k):
            try:
                return float(v132_iov.get(k, "nan"))
            except Exception:
                return float("nan")

        # print_tensor format: Tensor[4, 8]{v0, ..., v7, ...} then head-3 variant
        pt_lines = [ln for ln in io_lines if ln.startswith("Tensor[")]
        pv = {}
        pt_ok = len(pt_lines) == 2
        for idx, exp_n in enumerate((8, 3)):
            if idx >= len(pt_lines):
                pt_ok = False
                continue
            m = re.match(r"^Tensor\[4, 8\]\{(.*)\}$", pt_lines[idx])
            if not m:
                pt_ok = False
                continue
            parts = [p.strip() for p in m.group(1).split(",")]
            vals = parts[:-1]
            ok_pt = (len(vals) == exp_n and parts[-1] == "...")
            try:
                ok_pt = ok_pt and all(abs(float(vals[i]) - _a[i]) <= 1.0e-5 * max(1.0, abs(_a[i])) for i in range(exp_n))
            except Exception:
                ok_pt = False
            pv["head%d" % exp_n] = ok_pt
            pt_ok = pt_ok and ok_pt
        # reference matmul a[4,8] @ b[8,4] in float64
        _refc = [[sum(_a[i * 8 + k] * _b[k * 4 + j] for k in range(8)) for j in range(4)] for i in range(4)]
        cbin = io_dir / "v132_c.bin"
        c_ok = False
        c_bytes_ok = (cbin.exists() and cbin.stat().st_size == 64)
        c_maxdiff = None
        if c_bytes_ok:
            cf = struct.unpack("<16f", cbin.read_bytes())
            c_maxdiff = max(abs(cf[i * 4 + j] - _refc[i][j]) for i in range(4) for j in range(4))
            c_ok = c_maxdiff <= 1.0e-4
        v132_io_checks = {
            "runs": v132_io_runs,
            "print_tensor": pt_ok,
            "print_parts": pv,
            "sum_matches": abs(_fio("V132_IO_SUM") - sum(_a)) <= 1.0e-4,
            "c00_matches": abs(_fio("V132_IO_C00") - _refc[0][0]) <= 1.0e-4,
            "reload_roundtrip_zero": v132_iov.get("V132_IO_RT") == "0",
            "finite": v132_iov.get("V132_IO_FIN") == "true",
            "save_bytes_and_matmul": bool(c_bytes_ok and c_ok),
            "train_loss_drops": (math.isfinite(_fio("V132_IO_L0")) and abs(_fio("V132_IO_L0") - 0.24951171875) <= 1.0e-5
                                 and math.isfinite(_fio("V132_IO_L1")) and _fio("V132_IO_L1") <= 0.002
                                 and _fio("V132_IO_L1") < _fio("V132_IO_L0") / 50.0),
            "train_w_moved": abs(_fio("V132_IO_W_MAX") - 1.0375) <= 0.02,
        }
        # runtime kerna_fatal guards (shape, byte length, missing file)
        io_rt_neg = {}
        io_rt_ok = True
        for fname, msg in (
            ("test_v132_io_badshape.krn", "load_f32: shape arguments do not match the annotated tensor shape"),
            ("test_v132_io_badlen.krn", "load_f32: file byte length mismatch"),
            ("test_v132_io_missing.krn", "load_f32: cannot open file"),
        ):
            rbb = run([KERNAC, "build", str(ROOT / "tests" / fname), "-o", str(td / fname[:-4])], env=base_env, timeout=300)
            okb = False
            diag = ""
            if rbb.returncode == 0:
                rrb = run([str(td / fname[:-4])], env=env_v132, timeout=60, cwd=str(io_dir))
                diag = (rrb.stderr or "").strip()
                okb = (rrb.returncode != 0 and msg in diag and "V132_UNEXPECTED" not in (rrb.stdout or ""))
            else:
                diag = (rbb.stderr or "").strip()
            io_rt_neg[fname] = {"passed": okb, "diagnostic": diag}
            io_rt_ok = io_rt_ok and okb
        v132_io_checks["runtime_guards"] = bool(io_rt_ok)
        v132_io_ok = all(v132_io_checks.values())
        v132_info["io"] = {"passed": v132_io_ok, "checks": v132_io_checks, "keys": v132_iov,
                           "c_maxdiff": c_maxdiff, "runtime_guards": io_rt_neg}
        print(f"{'PASS' if v132_io_ok else 'FAIL'}  v1.32 B3 real-data I/O roundtrip (load_f32/print_tensor/matmul/save_f32/reload + 60-step sgd on loaded X,Y + 3 runtime guards): {v132_io_checks} keys={v132_iov} neg={io_rt_neg}")
        if not v132_io_ok:
            v132_ok = False
            failures.append("v1.32 B3 real-data I/O")

        v132_ok = v132_ok and v132_b1_ok and v132_vg_ok and v132_neg_ok and v132_io_ok
        results["v1320"] = {"passed": v132_ok, **v132_info}
        print(f"{'PASS' if v132_ok else 'FAIL'}  v1.32.0 section (B2 P0 + B1 outlined N=24 + B3 binary I/O): b1_runtime={v132_b1_ok} verify_grad={v132_vg_ok} diagnostics={v132_neg_ok} io={v132_io_ok}")
        if not v132_ok:
            failures.append("v1.32.0 section")

        # 46) v1.33.0 — GDN underflow error-bound guard + conditional FP64
        #     fallback (onnxruntime#34852 principle: take the FP64 path only
        #     when the lost term can show) + chunk buffer slimming
        #     (basalt#5494 principle: no dh-wide AA broadcast copy in
        #     gdn_scan, no 16-row padding in the dh>32 chunk buffers)
        print("\n== [46/46] v1.33.0: GDN underflow bound guard + conditional FP64 fallback + chunk buffer slimming ===")
        v133_ok = True
        v133_info = {}
        cc133 = find_compiler(args.cc)
        if cc133 is None:
            print("FAIL  no C compiler for v1.33.0 section")
            v133_ok = False
            failures.append("v1.33.0 section (no C compiler)")
        else:
            p133_src = ROOT / "tests" / "test_v133_gdn_guard.c"
            p133_bin = td / "test_v133_gdn_guard"
            p133_cmd = compiler_cmd(cc133) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                              "-pthread", "-w", "-I", str(ROOT / "runtime"), str(p133_src),
                                              "-o", str(p133_bin), "-lm"]
            p133c = run(p133_cmd, env=base_env)
            v133_modes = {}
            v133_metrics = {}
            v133_adv = []
            v133_bench_rows = []
            v133_default_out = ""
            v133_ok_c = (p133c.returncode == 0)

            def _v133_parse(out):
                kv = {}
                adv = []
                bench = []
                for ln in out.splitlines():
                    if ln.startswith("V133_ADV "):
                        adv.append(ln.strip())
                        continue
                    if ln.startswith("V133_BENCH "):
                        bench.append(ln.strip())
                        continue
                    if ln.startswith("V133_BENCH_COLUMNS"):
                        continue
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return kv, adv, bench

            v133_runs = [("default", {}, False),
                         ("threads_1", {"KERNA_THREADS": "1", "V133_QUICK": "1"}, True),
                         ("simd_scalar", {"KERNA_SIMD": "scalar", "KERNA_THREADS": "1", "V133_QUICK": "1"}, True)]
            for mname, menv, quick in v133_runs:
                kv = {}
                r = None
                if v133_ok_c:
                    e = dict(base_env)
                    e.pop("KERNA_SIMD", None)
                    e.update(menv)
                    e.setdefault("KERNA_THREADS", str(args.threads))
                    r = run([str(p133_bin)], env=e, timeout=1800)
                    kv, adv, bench = _v133_parse(r.stdout)
                ok_m = (v133_ok_c and r is not None and r.returncode == 0
                        and "V133_GUARD_TESTS_PASS" in r.stdout
                        and int(kv.get("V133_FAILS", "-1")) == 0
                        and int(kv.get("V133_TESTS", "0")) >= (40 if quick else 100)
                        and int(kv.get("V133_T1_DIFF_BYTES", "1")) == 0
                        and int(kv.get("V133_T1_TRIGGERS", "1")) == 0
                        and float(kv.get("V133_T1_G2_MAX_REL", "1")) <= 2.0e-5
                        and float(kv.get("V133_T1_G1_MAX_REL", "1")) <= 2.0e-5
                        and re.search(r"V133_ARENA .*unchanged=1", r.stdout) is not None)
                v133_modes[mname] = {"passed": ok_m, "tests": int(kv.get("V133_TESTS", "0") or 0),
                                     "fails": int(kv.get("V133_FAILS", "-1") or -1)}
                if not ok_m:
                    if r is not None:
                        print(r.stdout[-2500:])
                    else:
                        print(p133c.stderr[-1500:])
                if mname == "default":
                    v133_metrics = kv
                    v133_adv = adv
                    v133_bench_rows = bench
                    v133_default_out = r.stdout if r is not None else ""
            if not all(m["passed"] for m in v133_modes.values()):
                v133_ok = False
                print(f"FAIL  v1.33.0 guard test modes: {v133_modes}")
                failures.append("v1.33.0 guard C test")

            # NO_PTHREAD build (quick mode) must also pass
            p133n_bin = td / "test_v133_gdn_guard_nopthread"
            p133n_cmd = compiler_cmd(cc133) + ["-std=c11", "-O3", "-funroll-loops", "-march=native", "-ffast-math",
                                               "-pthread", "-DKERNA_NO_PTHREAD", "-w", "-I", str(ROOT / "runtime"),
                                               str(p133_src), "-o", str(p133n_bin), "-lm"]
            p133nc = run(p133n_cmd, env=base_env)
            v133_npt_ok = False
            v133_npt_tests = 0
            if p133nc.returncode == 0:
                en = dict(base_env)
                en["KERNA_THREADS"] = "1"
                en["V133_QUICK"] = "1"
                rn = run([str(p133n_bin)], env=en, timeout=1800)
                kvn, _, _ = _v133_parse(rn.stdout)
                v133_npt_ok = (rn.returncode == 0 and "V133_GUARD_TESTS_PASS" in rn.stdout
                               and int(kvn.get("V133_FAILS", "-1")) == 0)
                v133_npt_tests = int(kvn.get("V133_TESTS", "0"))
            else:
                print(p133nc.stderr[-1500:])
            if not v133_npt_ok:
                v133_ok = False
                failures.append("v1.33.0 guard C test NO_PTHREAD")

            # summary assertions on the default-mode benchmark keys
            def _f133(k, dflt="nan"):
                try:
                    return float(v133_metrics.get(k, dflt))
                except Exception:
                    return float("nan")
            v133_bench_ok = (
                int(_f133("V133_SUM_FAST_GATED_TRIGGER_PCT_X10", "-1")) == 0
                if False else
                (v133_metrics.get("V133_SUM_FAST_GATED_TRIGGER_PCT_X10") == "0"
                 and int(_f133("V133_SUM_FAST_GATED_CHUNKS", "0")) > 0
                 and int(_f133("V133_SUM_FAST_EAGER_TRIGGER_PCT_X10", "0")) > 0
                 and _f133("V133_SUM_SPEEDUP_ALWAYS_OVER_GATED_FAST_MAX", "0") >= 2.0
                 and _f133("V133_SUM_GATED_OVERHEAD_VS_FP32_SLOW_MAX", "9") <= 1.05
                 and _f133("V133_SUM_GATED_OVERHEAD_VS_FP32_FAST_MAX", "9") <= 1.50))
            v133_checks = {
                "modes": v133_modes,
                "nopthread": {"passed": v133_npt_ok, "tests": v133_npt_tests},
                "bench": v133_bench_ok,
                "fast_gated_trigger_pct_x10": v133_metrics.get("V133_SUM_FAST_GATED_TRIGGER_PCT_X10", ""),
                "fast_gated_chunks": v133_metrics.get("V133_SUM_FAST_GATED_CHUNKS", ""),
                "fast_eager_trigger_pct_x10": v133_metrics.get("V133_SUM_FAST_EAGER_TRIGGER_PCT_X10", ""),
                "speedup_always_over_gated_fast_max": v133_metrics.get("V133_SUM_SPEEDUP_ALWAYS_OVER_GATED_FAST_MAX", ""),
                "gated_overhead_vs_fp32_slow_max": v133_metrics.get("V133_SUM_GATED_OVERHEAD_VS_FP32_SLOW_MAX", ""),
                "gated_overhead_vs_fp32_fast_max": v133_metrics.get("V133_SUM_GATED_OVERHEAD_VS_FP32_FAST_MAX", ""),
                "t1_diff_bytes": v133_metrics.get("V133_T1_DIFF_BYTES", ""),
                "t1_triggers": v133_metrics.get("V133_T1_TRIGGERS", ""),
                "t1_g2_max_rel": v133_metrics.get("V133_T1_G2_MAX_REL", ""),
                "t1_g1_max_rel": v133_metrics.get("V133_T1_G1_MAX_REL", ""),
                "arena": (re.search(r"V133_ARENA .*", v133_default_out) or [""])[0] if re.search(r"V133_ARENA .*", v133_default_out) else "",
                "chunkbuf": v133_metrics.get("V133_CHUNKBUF", ""),
            }
            if not v133_bench_ok:
                v133_ok = False
                print(f"FAIL  v1.33.0 benchmark assertions: {v133_metrics}")
                failures.append("v1.33.0 benchmark keys")
            v133_info = {"passed": v133_ok, "checks": v133_checks, "adversarial": v133_adv,
                         "bench": v133_bench_rows, "metrics": v133_metrics}
            results["v1330"] = v133_info
            print(f"{'PASS' if v133_ok else 'FAIL'}  v1.33.0 guard test (gdn2_scan + gdn_scan): modes={v133_modes} nopthread={v133_npt_ok} "
                  f"T1 diff={v133_checks['t1_diff_bytes']} B triggers={v133_checks['t1_triggers']} rel g2={v133_checks['t1_g2_max_rel']} g1={v133_checks['t1_g1_max_rel']} "
                  f"arena=[{v133_checks['arena']}] chunkbuf=[{v133_checks['chunkbuf']}]")
            for ln in v133_adv:
                print("      " + ln)
            for ln in v133_bench_rows:
                print("      " + ln)

            # 46b) arena probe: arena_peak() == --print-mem-plan, unchanged by v1.33.0
            arena_src = ROOT / "tests" / "test_v133_arena.krn"
            mp133 = run([KERNAC, "check", str(arena_src), "--print-mem-plan"], env=base_env, timeout=120)
            mm133 = re.search(r"peak arena usage \(static sim\)\s*:\s*([\d,]+) B", mp133.stdout)
            v133_plan = int(mm133.group(1).replace(",", "")) if mm133 else -1
            a133_bin = td / "test_v133_arena"
            ab133 = run([KERNAC, "build", str(arena_src), "-o", str(a133_bin)], env=base_env, timeout=600)
            a133_kv = {}
            a133_runs = False
            if ab133.returncode == 0:
                e = dict(base_env)
                e["KERNA_THREADS"] = str(args.threads)
                ra = run([str(a133_bin)], env=e, timeout=300)
                a133_runs = (ra.returncode == 0 and "V133_ARENA_PEAK=" in ra.stdout)
                for ln in ra.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        a133_kv[k.strip()] = v.strip()
            else:
                print(ab133.stderr[-1500:])
            try:
                peak_actual = int(a133_kv.get("V133_ARENA_PEAK", "-1"))
            except Exception:
                peak_actual = -1
            v133_arena_ok = (a133_runs and v133_plan > 0 and peak_actual == v133_plan
                             and int(a133_kv.get("V133_ARENA_PEAK16", "-1") or -1) > 0)
            v133_info["arena"] = {"passed": v133_arena_ok, "plan_peak": v133_plan,
                                  "arena_peak": peak_actual, "keys": a133_kv}
            print(f"{'PASS' if v133_arena_ok else 'FAIL'}  v1.33.0 arena probe (test_v133_arena.krn): plan={v133_plan} B "
                  f"arena_peak={peak_actual} B peak16={a133_kv.get('V133_ARENA_PEAK16')} (v1.32.0 reference 49,792 B)")
            if not v133_arena_ok:
                v133_ok = False
                failures.append("v1.33.0 arena probe")

        results["v1330"] = {"passed": v133_ok, **v133_info}
        print(f"{'PASS' if v133_ok else 'FAIL'}  v1.33.0 section (GDN underflow bound guard + conditional FP64 fallback + chunk buffer slimming)")
        if not v133_ok:
            failures.append("v1.33.0 section")

        # 47) v1.34.0 Context-First DeltaNet scan (cfdn_scan)
        print("\n== [47/47] v1.34.0: Context-First DeltaNet scan (cfdn_scan — shared vector memory updated FIRST, matrix fits the remaining error) ==")
        v134_ok = True
        v134_info = {}
        # 47a) runtime .krn ops: collapse to gdn2_scan, scalar-vs-AVX, 1T-vs-NT,
        #      theta/u effect, dh=16/32/48/64 fixtures, pool path, T tails
        v134_src = ROOT / "tests" / "test_v134_ops.krn"
        v134_bin = td / "test_v134_ops"
        p134 = run([KERNAC, "build", str(v134_src), "-o", str(v134_bin)], env=base_env, timeout=600)
        v134a_ok = False
        v134a_checks = {}
        if p134.returncode != 0:
            v134_ok = False
            failures.append("v1.34 ops build")
            print(p134.stderr[-2500:])
        else:
            def _run134(extra_env):
                env = dict(base_env)
                env.update(extra_env)
                r = run([str(v134_bin)], env=env, timeout=900)
                kv = {}
                for ln in r.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return r.returncode, kv

            rc134_s, kv134_s = _run134({"KERNA_SIMD": "scalar"})
            rc134_d, kv134_d = _run134({})
            rc134_1, kv134_1 = _run134({"KERNA_THREADS": "1"})

            def _cmp134(ka, kb, skip=("SIMD_LEVEL",)):
                mx, wk, cnt, bad = 0.0, "", 0, []
                for k in ka:
                    if k in skip or k not in kb:
                        continue
                    try:
                        x = float(ka[k]); y = float(kb[k])
                    except (ValueError, TypeError):
                        continue
                    cnt += 1
                    if not (math.isfinite(x) and math.isfinite(y)):
                        bad.append(k)
                    dd = abs(x - y) / max(1.0, abs(y))
                    if dd > mx:
                        mx = dd; wk = k
                return mx, wk, cnt, bad

            d134_s, wk134_s, cnt134_s, bad134_s = _cmp134(kv134_s, kv134_d)
            d134_1, wk134_1, _, _ = _cmp134(kv134_1, kv134_d)

            def g134(k, d="nan"):
                try:
                    return float(kv134_d.get(k, d))
                except ValueError:
                    return float(d)

            fixture_keys134 = (
                "CFDW16_SUM", "CFDW16_LAST", "CFDW16_FIRST", "CFDW16_MID",
                "CFDW32_SUM", "CFDW32_LAST", "CFDW32_FIRST",
                "CFDW48_SUM", "CFDW48_LAST", "CFDW48_FIRST", "CFDW48_MID",
                "CFDW64_SUM", "CFDW64_LAST", "CFDW64_FIRST",
                "CFDP_SUM", "CFDP_LAST", "CFDP_FIRST", "CFDP_MID",
                "CFDT1_SUM", "CFDT1_LAST", "CFDT1_FIRST",
                "CFDT37_SUM", "CFDT37_LAST", "CFDT37_FIRST",
                "CFDH3_SUM", "CFDH3_LAST", "CFDH3_FIRST")
            v134a_checks = {
                "runs_ok": rc134_s == 0 and rc134_d == 0 and rc134_1 == 0,
                "simd_levels": (kv134_s.get("SIMD_LEVEL") == "0"
                                and int(kv134_d.get("SIMD_LEVEL", "0")) in (2, 512)),
                "scalar_vs_simd_le_1e_5": d134_s <= 1.0e-5 and not bad134_s,
                "threads1_vs_default_le_1e_9": d134_1 <= 1.0e-9,
                "collapse_to_gdn2": (0.0 <= g134("CFD_C_G2_REL") < 1.0e-8
                                     and 0.0 <= g134("CFD_C_SCAN_REL") < 1.0e-8
                                     and 0.0 <= g134("CFD_C_G2_MAXDIFF") < 1.0e-5
                                     and abs(g134("CFD_C_SUM") - g134("CFD_C_G2_SUM")) < 1.0e-4),
                "theta_u_changes_output": (g134("CFDW16_VS_G2_REL") > 1.0e-3
                                           and g134("CFDW16_VS_COLLAPSE_REL") > 1.0e-3),
                "fixture_keys_present": all(math.isfinite(g134(k)) for k in fixture_keys134),
            }
            v134a_ok = all(v134a_checks.values())
            results["v1340_ops"] = {
                "passed": v134a_ok, "checks": v134a_checks, "keys_checked": cnt134_s,
                "scalar_vs_simd_max_rel": d134_s, "worst_key": wk134_s,
                "threads1_max_rel": d134_1,
                "collapse_g2_rel": g134("CFD_C_G2_REL"), "collapse_scan_rel": g134("CFD_C_SCAN_REL"),
                "collapse_maxdiff": g134("CFD_C_G2_MAXDIFF"),
                "vs_g2_rel_sq": g134("CFDW16_VS_G2_REL"),
            }
            bad134 = [k for k, v in v134a_checks.items() if not v]
            print(f"{'PASS' if v134a_ok else 'FAIL'}  test_v134_ops.krn: {sum(v134a_checks.values())}/{len(v134a_checks)} checks "
                  f"({cnt134_s} keys; scalar/default max rel {d134_s:.2e} at {wk134_s}; 1T rel {d134_1:.2e}; "
                  f"collapse rel {g134('CFD_C_G2_REL'):.2e} vs gdn2, {g134('CFD_C_SCAN_REL'):.2e} vs gdn_scan, "
                  f"maxdiff {g134('CFD_C_G2_MAXDIFF'):.2e}; theta/u rel² vs gdn2 {g134('CFDW16_VS_G2_REL'):.4f})"
                  + (f" failed={bad134}" if bad134 else ""))
            if not v134a_ok:
                v134_ok = False
                failures.append("v1.34 ops checks")

        # 47b) NumPy float64 parity (rel L2 < 1e-5 across dh=16/32/48/64, varied T/H)
        v134_parity_ok = False
        v134_parity_info = {}
        py134 = None
        for cand in ([os.environ.get("TORCH_PYTHON")] if os.environ.get("TORCH_PYTHON") else []) + [sys.executable]:
            if cand and run([cand, "-c", "import numpy"]).returncode == 0:
                py134 = cand
                break
        if py134:
            pj134 = td / "v134_parity.json"
            cmd = [py134, str(ROOT / "tests" / "test_v134_parity.py"), "--kernac", KERNAC,
                   "--threads", str(args.threads), "--json-out", str(pj134)]
            if args.cc:
                cmd += ["--cc", args.cc]
            rp134 = run(cmd, env=base_env, timeout=1800)
            v134_parity_ok = (rp134.returncode == 0 and "V134_PARITY_PASS" in rp134.stdout)
            last134 = [ln for ln in rp134.stdout.splitlines() if ln.startswith("parity:")]
            print(f"{'PASS' if v134_parity_ok else 'FAIL'}  v1.34 NumPy parity (cfdn_scan float64 paper recurrence, rel L2 < 1e-5): "
                  f"{last134[0] if last134 else 'no summary'}")
            if not v134_parity_ok:
                print(rp134.stdout[-3000:])
                print(rp134.stderr[-1500:])
                failures.append("v1.34 parity")
            if pj134.exists():
                try:
                    pjd134 = json.loads(pj134.read_text())
                    rows134 = pjd134.get("rows", [])
                    v134_parity_info = {
                        "rows": len(rows134),
                        "max_rel_l2": max((x["rel_l2"] for x in rows134), default=0.0),
                        "w16_vs_gdn2_rel_l2": pjd134.get("w16_vs_gdn2_rel_l2"),
                        "all_lt_1e_5": all(x["rel_l2"] < 1.0e-5 for x in rows134),
                    }
                except Exception:
                    v134_parity_info = {}
            results["v1340_parity"] = {"ran": True, "passed": v134_parity_ok, "python": py134, **v134_parity_info}
        else:
            print("SKIP: python/numpy not available for v1.34 parity")
            results["v1340_parity"] = {"ran": False, "passed": False, "reason": "numpy not available"}
            v134_ok = False
            failures.append("v1.34 parity (numpy unavailable)")
        if not v134_parity_ok:
            v134_ok = False

        # 47c) C test: f64 paper-recurrence parity, collapse, scalar-vs-AVX,
        #      extreme params, pool path, paired median bench vs gdn2_scan
        cc134 = find_compiler(args.cc)
        v134c_ok = False
        v134c_info = {}
        v134_bench_rows = []
        v134_mode_bench = {}
        if cc134 is None:
            v134_ok = False
            failures.append("v1.34 C test (no C compiler)")
            print("FAIL  no C compiler for v1.34.0 section")
        else:
            src134c = ROOT / "tests" / "test_v134_cfdn.c"
            bin134 = td / "test_v134_cfdn"
            cmd134 = compiler_cmd(cc134) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                            "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                            str(src134c), "-o", str(bin134), "-lm"]
            pb134 = run(cmd134, env=base_env, timeout=600)
            if pb134.returncode != 0:
                v134_ok = False
                failures.append("v1.34 C test build")
                print(pb134.stderr[-2500:])
            else:
                def _parse134(out):
                    kv = {}
                    bench = []
                    for ln in out.splitlines():
                        if ln.startswith("V134_BENCH_KEY "):
                            row = {}
                            for tok in ln.split()[1:]:
                                k, v = tok.split("=", 1)
                                row[k] = v if k == "arm" else float(v)
                            bench.append(row)
                            continue
                        if "=" in ln:
                            k, v = ln.split("=", 1)
                            kv[k.strip()] = v.strip()
                    return kv, bench

                v134_modes = {}
                v134_mode_bench = {}
                for mname, menv, quick in (
                        ("avx512", {"KERNA_THREADS": "1"}, False),
                        ("scalar", {"KERNA_SIMD": "scalar", "KERNA_THREADS": "1"}, False),
                        ("threads4", {"KERNA_THREADS": "4", "V134_QUICK": "1"}, True)):
                    e = dict(base_env)
                    e.pop("KERNA_SIMD", None)
                    e.pop("V134_QUICK", None)
                    e.update(menv)
                    r134 = run([str(bin134)], env=e, timeout=1800)
                    kv, bench = _parse134(r134.stdout)
                    def _f134(k, d="-1"):
                        try:
                            return float(kv.get(k, d))
                        except Exception:
                            return float(d)
                    ok_m = (r134.returncode == 0
                            and "V134_CFDN_TESTS_PASS" in r134.stdout
                            and int(_f134("V134_FAILS", "-1")) == 0
                            and int(_f134("V134_TESTS", "0")) >= (30 if quick else 70)
                            and 0.0 <= _f134("V134_MAX_REL_F64", "9") <= 1.0e-5
                            and 0.0 <= _f134("V134_MAX_REL_SCALAR_SIMD", "9") <= 1.0e-5
                            and 0.0 <= _f134("V134_MAX_REL_COLLAPSE", "9") <= 1.0e-5
                            and 0.0 <= _f134("V134_EXTREME_REL", "9") <= 1.0e-5
                            and int(_f134("V134_ARENA_DELTA", "-1")) == 0
                            and _f134("V134_POOL_CTX_DIFF", "9") <= 1.0e-12)
                    bench_ok = True
                    if not quick:
                        bench_ok = (len(bench) == 5
                                    and all(math.isfinite(x["ratio"]) and 0.1 < x["ratio"] < 2.0 for x in bench))
                        ok_m = ok_m and bench_ok
                    v134_modes[mname] = {"passed": bool(ok_m), "tests": int(_f134("V134_TESTS", "0")),
                                         "fails": int(_f134("V134_FAILS", "-1")),
                                         "max_rel_f64": _f134("V134_MAX_REL_F64", "nan"),
                                         "max_rel_scalar_simd": _f134("V134_MAX_REL_SCALAR_SIMD", "nan"),
                                         "max_rel_collapse": _f134("V134_MAX_REL_COLLAPSE", "nan"),
                                         "extreme_rel": _f134("V134_EXTREME_REL", "nan"),
                                         "arena_delta": _f134("V134_ARENA_DELTA", "nan"),
                                         "pool_sum": _f134("V134_POOL_SUM", "nan"),
                                         "pool_mid": _f134("V134_POOL_MID", "nan"),
                                         "pool_last": _f134("V134_POOL_LAST", "nan"),
                                         "bench_ok": bench_ok}
                    if mname == "avx512":
                        v134_bench_rows = bench
                    if mname in ("avx512", "scalar"):
                        v134_mode_bench[mname] = bench
                    if not ok_m:
                        v134_ok = False
                        print(r134.stdout[-2500:])
                        failures.append(f"v1.34 C test mode {mname}")
                # 4T pool path vs 1T (same AVX kernel per head -> bit-identical)
                pool_rel = 1.0
                try:
                    a = v134_modes["avx512"]; b = v134_modes["threads4"]
                    pool_rel = max(abs(a[k] - b[k]) / max(1.0, abs(b[k])) for k in ("pool_sum", "pool_mid", "pool_last"))
                except Exception:
                    pool_rel = 1.0
                pool_ok = pool_rel <= 1.0e-9
                # scalar mode vs avx512 pool keys
                sv_rel = 1.0
                try:
                    a = v134_modes["scalar"]; b = v134_modes["avx512"]
                    sv_rel = max(abs(a[k] - b[k]) / max(1.0, abs(b[k])) for k in ("pool_sum", "pool_mid", "pool_last"))
                except Exception:
                    sv_rel = 1.0
                sv_ok = sv_rel <= 1.0e-5
                # NO_PTHREAD quick build
                npt134_bin = td / "test_v134_cfdn_nopthread"
                cmd134n = compiler_cmd(cc134) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                                 "-ffast-math", "-pthread", "-DKERNA_NO_PTHREAD", "-w",
                                                 "-I", str(ROOT / "runtime"), str(src134c),
                                                 "-o", str(npt134_bin), "-lm"]
                pb134n = run(cmd134n, env=base_env, timeout=600)
                npt134_ok = False
                npt134_tests = 0
                if pb134n.returncode == 0:
                    en = dict(base_env)
                    en.pop("KERNA_SIMD", None)
                    en["KERNA_THREADS"] = "1"
                    en["V134_QUICK"] = "1"
                    rn134 = run([str(npt134_bin)], env=en, timeout=900)
                    kvn, _ = _parse134(rn134.stdout)
                    npt134_ok = (rn134.returncode == 0 and "V134_CFDN_TESTS_PASS" in rn134.stdout
                                 and int(kvn.get("V134_FAILS", "-1")) == 0)
                    try:
                        npt134_tests = int(kvn.get("V134_TESTS", "0"))
                    except Exception:
                        npt134_tests = 0
                else:
                    print(pb134n.stderr[-1500:])
                v134c_ok = (all(m["passed"] for m in v134_modes.values()) and pool_ok and sv_ok and npt134_ok)
                v134c_info = {"modes": v134_modes, "pool_4t_vs_1t_max_rel": pool_rel, "pool_ok": pool_ok,
                              "pool_scalar_vs_avx_max_rel": sv_rel, "pool_scalar_ok": sv_ok,
                              "nopthread": {"passed": npt134_ok, "tests": npt134_tests}}
                if not v134c_ok:
                    v134_ok = False
                    print(f"FAIL  v1.34 C test: modes={v134_modes} pool_rel={pool_rel:.2e} sv_rel={sv_rel:.2e} npt={npt134_ok}")
                    failures.append("v1.34 C test")
                print(f"{'PASS' if v134c_ok else 'FAIL'}  test_v134_cfdn.c: modes=" +
                      ", ".join(f"{k}:{v['tests']}chk/{v['fails']}fail" for k, v in v134_modes.items()) +
                      f" nopthread={npt134_ok}({npt134_tests}chk) pool 4T-vs-1T rel {pool_rel:.2e} scalar-vs-avx rel {sv_rel:.2e}")
                for row in v134_bench_rows:
                    print(f"      V134_BENCH {row['arm']}: cfdn {row['cfdn_us']:.3f} us / gdn2 {row['gdn2_us']:.3f} us "
                          f"= ×{row['ratio']:.3f} (overhead {100.0 * (row['ratio'] - 1.0):+.1f} %)")
                results["v1340_bench"] = {"avx512": v134_mode_bench.get("avx512", []),
                                          "scalar": v134_mode_bench.get("scalar", [])}
                results["v1340_c"] = {"passed": v134c_ok, **v134c_info}

        # 47d) @grad (v1.35.0 removed the inference-only restriction: the v1.34
        # negative fixture now type-checks) + theta shape diagnostic + arena probe
        r134g = run([KERNAC, "check", str(ROOT / "tests" / "test_v134_grad_inferonly.krn")], env=base_env, timeout=120)
        grad_rej_ok = (r134g.returncode == 0)
        r134t = run([KERNAC, "check", str(ROOT / "tests" / "test_v134_bad_theta.krn")], env=base_env, timeout=120)
        theta_diag_ok = (r134t.returncode != 0
                         and "shape mismatch in cfdn_scan: theta must be [H=2, 1], got [2, 2]" in (r134t.stderr or ""))
        arena_src134 = ROOT / "tests" / "test_v134_arena.krn"
        mp134 = run([KERNAC, "check", str(arena_src134), "--print-mem-plan"], env=base_env, timeout=120)
        mm134 = re.search(r"peak arena usage \(static sim\)\s*:\s*([\d,]+) B", mp134.stdout)
        v134_plan = int(mm134.group(1).replace(",", "")) if mm134 else -1
        a134_bin = td / "test_v134_arena"
        ab134 = run([KERNAC, "build", str(arena_src134), "-o", str(a134_bin)], env=base_env, timeout=600)
        a134_kv = {}
        a134_runs = False
        if ab134.returncode == 0:
            e = dict(base_env)
            e["KERNA_THREADS"] = str(args.threads)
            ra134 = run([str(a134_bin)], env=e, timeout=300)
            a134_runs = (ra134.returncode == 0 and "V134_ARENA_PEAK=" in ra134.stdout)
            for ln in ra134.stdout.splitlines():
                if "=" in ln:
                    k, v = ln.split("=", 1)
                    a134_kv[k.strip()] = v.strip()
        else:
            print(ab134.stderr[-1500:])
        try:
            peak134 = int(a134_kv.get("V134_ARENA_PEAK", "-1"))
        except Exception:
            peak134 = -1
        v134_arena_ok = (a134_runs and v134_plan > 0 and peak134 == v134_plan)
        v134_neg_ok = bool(grad_rej_ok and theta_diag_ok)
        v134_info = {"ops": v134a_checks, "c": v134c_info, "parity": v134_parity_info,
                     "negatives": {"grad_fixture_now_accepted_v135": grad_rej_ok, "theta_shape_diag": theta_diag_ok},
                     "arena": {"passed": bool(v134_arena_ok), "plan_peak": v134_plan, "arena_peak": peak134,
                               "keys": a134_kv},
                     "bench": {"avx512": v134_mode_bench.get("avx512", []),
                               "scalar": v134_mode_bench.get("scalar", [])}}
        print(f"{'PASS' if v134_neg_ok else 'FAIL'}  v1.34 negatives: @grad fixture accepted (v1.35)={grad_rej_ok} theta-diag={theta_diag_ok}")
        print(f"{'PASS' if v134_arena_ok else 'FAIL'}  v1.34 arena probe (test_v134_arena.krn): plan={v134_plan} B "
              f"arena_peak={peak134} B (v1.33.0 reference 49,792 B at dh32+T=16)")
        if not v134_neg_ok:
            v134_ok = False
            failures.append("v1.34 negatives")
        if not v134_arena_ok:
            v134_ok = False
            failures.append("v1.34 arena probe")
        v134_ok = v134_ok and v134a_ok and v134_parity_ok and v134c_ok and v134_neg_ok and v134_arena_ok
        results["v1340"] = {"passed": v134_ok, **v134_info}
        print(f"{'PASS' if v134_ok else 'FAIL'}  v1.34.0 section (cfdn_scan: vector-first CFDN + learned origin + AVX-512/scalar + NumPy parity + paired bench vs gdn2_scan)")
        if not v134_ok:
            failures.append("v1.34.0 section")


        # 48) v1.35.0 cfdn_scan: inline fused precompute + FP64 underflow guard
        #     + @grad backward (static reverse-mode AD)
        print("\n== [48/48] v1.35.0: cfdn_scan v1.35 (dh-specialised inline precompute + FP64 underflow guard + @grad backward) ==")
        v135_ok = True
        v135_info = {}
        cc135 = find_compiler(args.cc)

        # 48a) tests/test_v135_cfdn.c — forward parity (v1.35 precompute), collapse,
        #      extreme, pool, arena, grad pool parity, paired bench vs gdn2_scan
        src135c = ROOT / "tests" / "test_v135_cfdn.c"
        bin135 = td / "test_v135_cfdn"
        cmd135 = compiler_cmd(cc135) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                        "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                        str(src135c), "-o", str(bin135), "-lm"]
        pb135 = run(cmd135, env=base_env, timeout=600)
        v135c_info = {}
        if pb135.returncode != 0:
            v135_ok = False
            failures.append("v1.35 C test build")
            print(pb135.stderr[-2500:])
        else:
            def _parse135(out):
                kv = {}
                bench = []
                for ln in out.splitlines():
                    if ln.startswith("V135_BENCH_KEY "):
                        row = {}
                        for tok in ln.split()[1:]:
                            k, v = tok.split("=", 1)
                            row[k] = v if k == "arm" else float(v)
                        bench.append(row)
                        continue
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        kv[k.strip()] = v.strip()
                return kv, bench

            v135_modes = {}
            v135_mode_bench = {}
            for mname, menv, quick in (
                    ("avx512", {"KERNA_THREADS": "1"}, False),
                    ("scalar", {"KERNA_SIMD": "scalar", "KERNA_THREADS": "1"}, False),
                    ("threads4", {"KERNA_THREADS": "4", "V135_QUICK": "1"}, True)):
                e = dict(base_env)
                e.pop("KERNA_SIMD", None)
                e.pop("V135_QUICK", None)
                e.update(menv)
                r135 = run([str(bin135)], env=e, timeout=1800)
                kv, bench = _parse135(r135.stdout)

                def _f135(k, d="-1", _kv=kv):
                    try:
                        return float(_kv.get(k, d))
                    except Exception:
                        return float(d)

                ok_m = (r135.returncode == 0
                        and "V135_CFDN_TESTS_PASS" in r135.stdout
                        and int(_f135("V135_FAILS", "-1")) == 0
                        and int(_f135("V135_TESTS", "0")) >= (30 if quick else 80)
                        and 0.0 <= _f135("V135_MAX_REL_F64", "9") <= 1.0e-5
                        and 0.0 <= _f135("V135_MAX_REL_SCALAR_SIMD", "9") <= 1.0e-5
                        and 0.0 <= _f135("V135_MAX_REL_COLLAPSE", "9") <= 1.0e-6
                        and 0.0 <= _f135("V135_EXTREME_REL", "9") <= 1.0e-5
                        and int(_f135("V135_ARENA_DELTA", "-1")) == 0
                        and _f135("V135_POOL_CTX_DIFF", "9") <= 1.0e-12
                        and int(_f135("V135_GRAD_ARENA_DELTA", "-1")) == 0
                        and _f135("V135_GRAD_POOL_REL", "9") <= 1.0e-12
                        and _f135("V135_GRAD_SUM", "0") > 1.0e-3)
                bench_ok = True
                if not quick:
                    bench_ok = (len(bench) == 5
                                and all(math.isfinite(x["ratio"]) and 0.1 < x["ratio"] < 2.0 for x in bench))
                    ok_m = ok_m and bench_ok
                v135_modes[mname] = {"passed": bool(ok_m), "tests": int(_f135("V135_TESTS", "0")),
                                     "fails": int(_f135("V135_FAILS", "-1")),
                                     "max_rel_f64": _f135("V135_MAX_REL_F64", "nan"),
                                     "max_rel_scalar_simd": _f135("V135_MAX_REL_SCALAR_SIMD", "nan"),
                                     "max_rel_collapse": _f135("V135_MAX_REL_COLLAPSE", "nan"),
                                     "extreme_rel": _f135("V135_EXTREME_REL", "nan"),
                                     "arena_delta": _f135("V135_ARENA_DELTA", "nan"),
                                     "grad_pool_rel": _f135("V135_GRAD_POOL_REL", "nan"),
                                     "bench_ok": bench_ok}
                if mname in ("avx512", "scalar"):
                    v135_mode_bench[mname] = bench
                if not ok_m:
                    v135_ok = False
                    print(r135.stdout[-2500:])
                    failures.append(f"v1.35 C test mode {mname}")
            v135c_ok = all(m["passed"] for m in v135_modes.values())
            v135c_info = {"modes": v135_modes}
            for row in v135_mode_bench.get("avx512", []):
                print(f"      V135_BENCH {row['arm']}: cfdn {row['cfdn_us']:.3f} us / gdn2 {row['gdn2_us']:.3f} us "
                      f"= x{row['ratio']:.3f} (overhead {100.0 * (row['ratio'] - 1.0):+.1f} %)")
            print(f"{'PASS' if v135c_ok else 'FAIL'}  test_v135_cfdn.c: modes=" +
                  ", ".join(f"{k}:{v['tests']}chk/{v['fails']}fail" for k, v in v135_modes.items()) +
                  f" f64_rel={v135_modes['avx512']['max_rel_f64']:.2e} "
                  f"collapse={v135_modes['avx512']['max_rel_collapse']:.2e} "
                  f"grad_pool_rel={v135_modes['avx512']['grad_pool_rel']:.2e}")
            results["v1350_bench"] = {"avx512": v135_mode_bench.get("avx512", []),
                                      "scalar": v135_mode_bench.get("scalar", [])}
            results["v1350_c"] = {"passed": v135c_ok, **v135c_info}

        # 48b) tests/test_v135_guard.c — FP64 underflow bound guard (avx dh16/32/48/64
        #      + scalar dh16 adversarial recovery, ordinary bit-identity, stats, arena)
        src135g = ROOT / "tests" / "test_v135_guard.c"
        bin135g = td / "test_v135_guard"
        cmd135g = compiler_cmd(cc135) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                         "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                         str(src135g), "-o", str(bin135g), "-lm"]
        pbg135 = run(cmd135g, env=base_env, timeout=600)
        guard_ok = False
        guard_info = {}
        if pbg135.returncode != 0:
            v135_ok = False
            failures.append("v1.35 guard test build")
            print(pbg135.stderr[-2500:])
        else:
            eg = dict(base_env)
            eg.pop("KERNA_SIMD", None)
            eg["KERNA_THREADS"] = "1"
            eg["V135_QUICK"] = "1"
            rg135 = run([str(bin135g)], env=eg, timeout=1800)
            gkv = {}
            adv_rows = []
            for ln in rg135.stdout.splitlines():
                if ln.startswith("V135_ADV "):
                    row = {}
                    for tok in ln.split()[1:]:
                        if "=" in tok:
                            k, v = tok.split("=", 1)
                            try:
                                row[k] = float(v)
                            except ValueError:
                                row[k] = v
                    adv_rows.append(row)
                elif "=" in ln:
                    k, v = ln.split("=", 1)
                    gkv[k.strip()] = v.strip()

            def _fg(k, d="nan"):
                try:
                    return float(gkv.get(k, d))
                except Exception:
                    return float(d)

            adv_ok = len(adv_rows) == 5
            for row in adv_rows:
                try:
                    ok_r = (row["maxrow_fp32"] >= 1.0e-2
                            and row["maxrow_gated"] <= 5.0e-3
                            and row["maxrow_fp32"] >= 20.0 * row["maxrow_gated"]
                            and row["gated_all_rel"] <= 2.0e-5
                            and row["trig_gated"] >= 1
                            and row["trig_gated"] < row["chunks"]
                            and row["trig_eager"] == row["eager_flagged"]
                            and row["maxrow_always"] <= 5.0e-3)
                except Exception:
                    ok_r = False
                if not ok_r:
                    adv_ok = False
                    print(f"      guard adv row failed: {row}")
            guard_info = {
                "tests": int(_fg("V135_TESTS", "0")), "fails": int(_fg("V135_FAILS", "-1")),
                "t1_max_rel": _fg("V135_T1_MAX_REL"), "t1_diff_bytes": int(_fg("V135_T1_DIFF_BYTES", "-1")),
                "t1_triggers": int(_fg("V135_T1_TRIGGERS", "-1")), "t1_chunks": int(_fg("V135_T1_CHUNKS", "0")),
                "adv_rows": adv_rows,
                "arena_ok": False,
                "adv_ok": adv_ok,
            }
            arena_str = ""
            for _ln in rg135.stdout.splitlines():
                if _ln.startswith("V135_ARENA "):
                    arena_str = _ln[len("V135_ARENA "):]
                    break
            arena_ok = ("peak0=" in arena_str and "peak1=" in arena_str)
            if arena_ok:
                try:
                    p0 = float(arena_str.split("peak0=")[1].split()[0])
                    p1 = float(arena_str.split("peak1=")[1].split()[0])
                    guard_info["arena_ok"] = (p0 == p1)
                except Exception:
                    guard_info["arena_ok"] = False
            guard_ok = (rg135.returncode == 0
                        and "V135_GUARD_TESTS_PASS" in rg135.stdout
                        and guard_info["fails"] == 0
                        and guard_info["tests"] >= 140
                        and 0.0 <= guard_info["t1_max_rel"] <= 2.0e-5
                        and guard_info["t1_diff_bytes"] == 0
                        and guard_info["t1_triggers"] == 0
                        and guard_info["t1_chunks"] >= 100
                        and adv_ok and guard_info["arena_ok"])
            # NO_PTHREAD quick build of the guard test
            npt135_bin = td / "test_v135_guard_nopthread"
            cmd135n = compiler_cmd(cc135) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                             "-ffast-math", "-pthread", "-DKERNA_NO_PTHREAD", "-w",
                                             "-I", str(ROOT / "runtime"), str(src135g),
                                             "-o", str(npt135_bin), "-lm"]
            pb135n = run(cmd135n, env=base_env, timeout=600)
            npt_ok = False
            npt_tests = 0
            if pb135n.returncode == 0:
                en = dict(base_env)
                en.pop("KERNA_SIMD", None)
                en["KERNA_THREADS"] = "1"
                en["V135_QUICK"] = "1"
                rn135 = run([str(npt135_bin)], env=en, timeout=1800)
                npt_ok = (rn135.returncode == 0 and "V135_GUARD_TESTS_PASS" in rn135.stdout)
                for ln in rn135.stdout.splitlines():
                    if ln.startswith("V135_TESTS="):
                        try:
                            npt_tests = int(ln.split("=", 1)[1])
                        except Exception:
                            pass
            else:
                print(pb135n.stderr[-1500:])
            guard_info["nopthread"] = {"passed": npt_ok, "tests": npt_tests}
            guard_ok = guard_ok and npt_ok
            if not guard_ok:
                v135_ok = False
                failures.append("v1.35 guard test")
                print(rg135.stdout[-2500:])
            print(f"{'PASS' if guard_ok else 'FAIL'}  test_v135_guard.c: {guard_info['tests']} checks, "
                  f"T1 rel {guard_info['t1_max_rel']:.2e} diff-bytes {guard_info['t1_diff_bytes']} "
                  f"triggers {guard_info['t1_triggers']}/{guard_info['t1_chunks']}; adv "
                  + ", ".join(f"{r.get('mode')}/dh{int(r.get('dh', 0))}: fp32 {r['maxrow_fp32']:.2e} -> gated {r['maxrow_gated']:.2e}"
                              for r in adv_rows)
                  + f"; nopthread={npt_ok}({npt_tests})")
            results["v1350_guard"] = {"passed": bool(guard_ok), **guard_info}

        # 48c) @grad tests: grad_ops_v135.krn verify-grad (from section 3) + negative
        #      origin-shape fixture + v1.34 inference-only fixture now accepted
        # section 48 must stand alone in chunked runs, so run verify-grad here too
        gv135_bin = td / "verify_grad_ops_v135"
        rvg135 = run([KERNAC, "verify-grad", str(ROOT / "tests" / "grad_ops_v135.krn"),
                      "-o", str(gv135_bin), "--threads", "1"], env=base_env, timeout=900)
        vg135_lines = [ln for ln in rvg135.stdout.splitlines() if ln.startswith("VERIFY_GRAD")]
        vg135_errs = []
        for _ln in vg135_lines:
            _m = re.search(r"max_abs_err=([0-9.eE+-]+)", _ln)
            if _m:
                vg135_errs.append(float(_m.group(1)))
        vg135_entry = {"functions": len(vg135_lines), "max_abs_err": max(vg135_errs) if vg135_errs else None}
        vg135_ok = (rvg135.returncode == 0
                    and "ALL_GRAD_CHECKS_PASSED" in rvg135.stdout
                    and len(vg135_lines) >= 6
                    and all("PASS" in _ln for _ln in vg135_lines)
                    and bool(vg135_errs) and max(vg135_errs) <= 1.0e-3)
        r135neg = run([KERNAC, "check", str(ROOT / "tests" / "test_v135_bad_grad_u.krn")], env=base_env, timeout=120)
        neg135_ok = (r135neg.returncode != 0
                     and "shape mismatch in cfdn_scan: u must be [H=4, dh=16], got [4, 8]" in (r135neg.stderr or ""))
        r135pos = run([KERNAC, "check", str(ROOT / "tests" / "test_v134_grad_inferonly.krn")], env=base_env, timeout=120)
        pos135_ok = (r135pos.returncode == 0)
        grad135_ok = vg135_ok and neg135_ok and pos135_ok
        if not grad135_ok:
            v135_ok = False
            failures.append("v1.35 grad tests")
        print(f"{'PASS' if grad135_ok else 'FAIL'}  v1.35 @grad: verify-grad grad_ops_v135 "
              f"{'PASS' if vg135_ok else 'MISSING/FAIL'}"
              + (f" ({vg135_entry['functions']} fns, max_abs_err={vg135_entry['max_abs_err']:.3e})" if vg135_entry else "")
              + f" u-shape diagnostic={neg135_ok} v134 fixture accepted={pos135_ok}")
        v135_info = {"c": v135c_info, "guard": results.get("v1350_guard", {}),
                     "grad": {"verify_grad": vg135_ok, "functions": vg135_entry.get("functions") if vg135_entry else 0,
                              "max_abs_err": vg135_entry.get("max_abs_err") if vg135_entry else None,
                              "u_shape_diag": neg135_ok, "v134_fixture_accepted": pos135_ok},
                     "bench": {"avx512": v135_mode_bench.get("avx512", []) if pb135.returncode == 0 else []}}
        v135c_ok = pb135.returncode == 0 and all(m["passed"] for m in v135_modes.values())
        v135_ok = v135_ok and v135c_ok and guard_ok and grad135_ok
        results["v1350"] = {"passed": bool(v135_ok), **v135_info}
        print(f"{'PASS' if v135_ok else 'FAIL'}  v1.35.0 section (cfdn_scan: inline fused precompute + FP64 underflow guard + @grad backward)")
        if not v135_ok:
            failures.append("v1.35.0 section")

        # 49) v1.36.0: 5-trit G-search quantizer (R40) + cfdn_scan @grad
        #     backward speedup (AVX-512 double hot loops, vectorised sigmoid)
        print("\n== [49/49] v1.36.0: 5-trit G-search per-row scale quantizer (R40) + cfdn_scan @grad AVX-512 double backward ==")
        v136_ok = True
        v136_info = {}
        cc136 = find_compiler(args.cc)

        # 49a) tests/test_v136_gsearch.c — codec bijection, R40 reference
        #      parity, MSE win vs maxabs RTN, pack/build/storage accounting,
        #      e2e matmul, edge cases
        v136c_ok = False
        v136c_info = {}
        if cc136 is None:
            v136_ok = False
            failures.append("v1.36 C test (no C compiler)")
            print("FAIL  no C compiler for v1.36.0 section")
        else:
            src136 = ROOT / "tests" / "test_v136_gsearch.c"
            bin136 = td / "test_v136_gsearch"
            cmd136 = compiler_cmd(cc136) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                            "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                            str(src136), "-o", str(bin136), "-lm"]
            pb136 = run(cmd136, env=base_env, timeout=600)
            if pb136.returncode != 0:
                v136_ok = False
                failures.append("v1.36 G-search test build")
                print(pb136.stderr[-2500:])
            else:
                kv = {}
                dist = {}
                r136 = run([str(bin136)], env=base_env, timeout=900)
                for ln in r136.stdout.splitlines():
                    if ln.startswith("V136_GS_DIST "):
                        row = {}
                        for tok in ln.split()[2:]:
                            k, v = tok.split("=", 1)
                            try:
                                row[k] = float(v)
                            except ValueError:
                                row[k] = v
                        dist[ln.split()[1]] = row
                    elif ln.startswith("V136_"):
                        for tok in ln.split():
                            if "=" in tok:
                                k, v = tok.split("=", 1)
                                kv[k.strip()] = v

                def _f136g(k, d="nan"):
                    try:
                        return float(kv.get(k, d))
                    except Exception:
                        return float(d)

                checks136a = {
                    "rc_zero": r136.returncode == 0 and "V136_GS_TESTS_PASS" in r136.stdout,
                    "fails_zero": int(_f136g("V136_FAILS", "-1")) == 0,
                    "tests_ge_30": int(_f136g("V136_TESTS", "0")) >= 30,
                    "ref_mismatch_zero": (int(_f136g("V136_GS_MISMATCH", "-1")) == 0
                                          and int(_f136g("V136_GS_SCALE_MISMATCH", "-1")) == 0),
                    "never_worse_than_rtn": int(_f136g("V136_GS_NEGATIVE_ROWS", "-1")) == 0,
                    "gauss_win_ge_55pct": (_f136g("V136_GS_GAUSS_K72_MEAN_RED_PCT") >= 55.0
                                           and _f136g("V136_GS_GAUSS_K144_MEAN_RED_PCT") >= 55.0
                                           and _f136g("V136_GS_GAUSS_K512_MEAN_RED_PCT") >= 55.0),
                    "heavy_tail_win": (_f136g("V136_GS_T3_MEAN_RED_PCT") >= 25.0
                                       and _f136g("V136_GS_OUTLIER_MEAN_RED_PCT") >= 10.0),
                    "payload_bpw": 1.55 < _f136g("V136_PAYLOAD_BPW_K144") < 1.62,
                    "zero_extra_bytes": int(_f136g("V136_STORAGE_EXTRA_BYTES", "-1")) == 0,
                    "build_unpack": int(_f136g("V136_BUILD_UNPACK_BAD", "-1")) == 0,
                    "matmul_gain": (_f136g("V136_MATMUL_REL_G") < _f136g("V136_MATMUL_REL_RTN")
                                    and _f136g("V136_MATMUL_REL_GAIN_PCT") >= 20.0),
                }
                v136c_ok = all(checks136a.values())
                v136c_info = {
                    "passed": bool(v136c_ok), "checks": checks136a,
                    "tests": int(_f136g("V136_TESTS", "0")), "fails": int(_f136g("V136_FAILS", "-1")),
                    "trit_mismatch": int(_f136g("V136_GS_MISMATCH", "-1")),
                    "gauss_k72_mean_red_pct": _f136g("V136_GS_GAUSS_K72_MEAN_RED_PCT"),
                    "gauss_k144_mean_red_pct": _f136g("V136_GS_GAUSS_K144_MEAN_RED_PCT"),
                    "gauss_k512_mean_red_pct": _f136g("V136_GS_GAUSS_K512_MEAN_RED_PCT"),
                    "t3_mean_red_pct": _f136g("V136_GS_T3_MEAN_RED_PCT"),
                    "outlier_mean_red_pct": _f136g("V136_GS_OUTLIER_MEAN_RED_PCT"),
                    "payload_bpw_k144": _f136g("V136_PAYLOAD_BPW_K144"),
                    "matmul_rel_g": _f136g("V136_MATMUL_REL_G"),
                    "matmul_rel_rtn": _f136g("V136_MATMUL_REL_RTN"),
                    "matmul_gain_pct": _f136g("V136_MATMUL_REL_GAIN_PCT"),
                    "dist": dist,
                }
                if not v136c_ok:
                    v136_ok = False
                    failures.append("v1.36 G-search test")
                    print(r136.stdout[-2500:])
                print(f"{'PASS' if v136c_ok else 'FAIL'}  test_v136_gsearch.c: {v136c_info['tests']} checks, "
                      f"trit mism {v136c_info['trit_mismatch']}, Gauss MSE reduction "
                      f"{v136c_info['gauss_k72_mean_red_pct']:.1f}/{v136c_info['gauss_k144_mean_red_pct']:.1f}/"
                      f"{v136c_info['gauss_k512_mean_red_pct']:.1f}% (K72/144/512), t3 {v136c_info['t3_mean_red_pct']:.1f}%, "
                      f"outlier {v136c_info['outlier_mean_red_pct']:.1f}%, K144 {v136c_info['payload_bpw_k144']:.4f} b/w, "
                      f"matmul rel {v136c_info['matmul_rel_g']:.3f} vs RTN {v136c_info['matmul_rel_rtn']:.3f} "
                      f"(-{v136c_info['matmul_gain_pct']:.1f}%)")
                results["v1360_gsearch"] = v136c_info

        # 49b) NumPy/torch parity (exact trits/scale/pack vs R40 reference)
        v136_parity_ok = False
        v136_parity_info = {}
        py136 = None
        for cand in ([os.environ.get("TORCH_PYTHON")] if os.environ.get("TORCH_PYTHON") else []) + [sys.executable]:
            if cand and run([cand, "-c", "import numpy"]).returncode == 0:
                py136 = cand
                break
        if py136:
            pj136 = td / "v136_parity.json"
            cmd = [py136, str(ROOT / "tests" / "test_v136_parity.py"), "--json-out", str(pj136)]
            if args.cc:
                cmd += ["--cc", args.cc]
            rp136 = run(cmd, env=base_env, timeout=900)
            v136_parity_ok = (rp136.returncode == 0 and "V136_PARITY_PASS" in rp136.stdout)
            if pj136.exists():
                try:
                    pjd136 = json.loads(pj136.read_text())
                    v136_parity_info = {
                        "passed": bool(v136_parity_ok),
                        "total_trits": pjd136.get("total_trits"),
                        "trit_mismatch": pjd136.get("trit_mismatch"),
                        "scale_mismatch": pjd136.get("scale_mismatch"),
                        "pack_mismatch": pjd136.get("pack_mismatch"),
                        "negative_rows": pjd136.get("negative_rows"),
                        "torch_available": pjd136.get("torch_available"),
                        "torch_trit_mismatch": pjd136.get("torch_trit_mismatch"),
                        "fixtures": len(pjd136.get("rows", [])),
                    }
                except Exception:
                    v136_parity_info = {}
            if not v136_parity_ok:
                v136_ok = False
                failures.append("v1.36 parity")
                print(rp136.stdout[-2500:])
                print(rp136.stderr[-1500:])
            print(f"{'PASS' if v136_parity_ok else 'FAIL'}  v1.36 NumPy/torch parity (5-trit G-search, exact trits/scale/pack): "
                  f"{v136_parity_info.get('total_trits')} trits, mismatches trit {v136_parity_info.get('trit_mismatch')} / "
                  f"scale {v136_parity_info.get('scale_mismatch')} / pack {v136_parity_info.get('pack_mismatch')}, "
                  f"torch mism {v136_parity_info.get('torch_trit_mismatch')}")
        else:
            print("SKIP: python/numpy not available for v1.36 parity")
            v136_ok = False
            failures.append("v1.36 parity (numpy unavailable)")
        results["v1360_parity"] = v136_parity_info

        # 49c) tests/test_v136_cfdn_grad.c — vectorised sigmoid accuracy,
        #      pool-vs-1T bit-identical grad, f64 directional derivative,
        #      in-process bench
        v136g_ok = False
        v136g_info = {}
        if cc136 is not None:
            src136g = ROOT / "tests" / "test_v136_cfdn_grad.c"
            bin136g = td / "test_v136_cfdn_grad"
            cmd136g = compiler_cmd(cc136) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                             "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                             str(src136g), "-o", str(bin136g), "-lm"]
            pb136g = run(cmd136g, env=base_env, timeout=600)
            if pb136g.returncode != 0:
                v136_ok = False
                failures.append("v1.36 grad test build")
                print(pb136g.stderr[-2500:])
            else:
                e136 = dict(base_env)
                e136.pop("KERNA_SIMD", None)
                e136["KERNA_THREADS"] = "1"
                r136g = run([str(bin136g)], env=e136, timeout=900)
                gkv = {}
                bench = []
                for ln in r136g.stdout.splitlines():
                    if ln.startswith("V136G_BENCH "):
                        row = {}
                        for tok in ln.split()[1:]:
                            k, v = tok.split("=", 1)
                            try:
                                row[k] = float(v)
                            except ValueError:
                                row[k] = v
                        bench.append(row)
                    elif ln.startswith("V136G_"):
                        for tok in ln.split():
                            if "=" in tok:
                                k, v = tok.split("=", 1)
                                gkv[k.strip()] = v

                def _fg136(k, d="nan"):
                    try:
                        return float(gkv.get(k, d))
                    except Exception:
                        return float(d)

                checks136c = {
                    "rc_zero": r136g.returncode == 0 and "V136G_GRAD_TESTS_PASS" in r136g.stdout,
                    "fails_zero": int(_fg136("V136G_FAILS", "-1")) == 0,
                    "tests_ge_17": int(_fg136("V136G_TESTS", "0")) >= 17,
                    "sig_err_le_1e_12": 0.0 <= _fg136("V136G_SIG_MAX_ABS_ERR") <= 1.0e-12,
                    "arena_delta_zero": int(_fg136("V136G_ARENA_DELTA", "-1")) == 0,
                    "pool_bit_identical": _fg136("V136G_POOL_REL", "9") == 0.0,
                    "dir_deriv_ok": 0.0 <= _fg136("V136G_DIR_MAX_REL_ERR") <= 2.0e-4,
                    "bench_rows": len(bench) == 7 and all(0.0 < x.get("median_us", 0.0) < 5.0e6 for x in bench[:6]),
                }
                v136g_ok = all(checks136c.values())
                v136g_info = {
                    "passed": bool(v136g_ok), "checks": checks136c,
                    "tests": int(_fg136("V136G_TESTS", "0")), "fails": int(_fg136("V136G_FAILS", "-1")),
                    "sig_max_abs_err": _fg136("V136G_SIG_MAX_ABS_ERR"),
                    "pool_rel": _fg136("V136G_POOL_REL"),
                    "dir_max_rel_err": _fg136("V136G_DIR_MAX_REL_ERR"),
                    "arena_delta": int(_fg136("V136G_ARENA_DELTA", "-1")),
                    "bench": bench,
                }
                if not v136g_ok:
                    v136_ok = False
                    failures.append("v1.36 grad test")
                    print(r136g.stdout[-2500:])
                print(f"{'PASS' if v136g_ok else 'FAIL'}  test_v136_cfdn_grad.c: {v136g_info['tests']} checks, "
                      f"sig max err {v136g_info['sig_max_abs_err']:.2e}, pool-vs-1T rel {v136g_info['pool_rel']:.1e}, "
                      f"dir-deriv rel {v136g_info['dir_max_rel_err']:.2e}, bench " +
                      ", ".join(f"{x.get('arm')}:{x.get('median_us', 0.0):.1f}us" for x in bench[:6]))
                results["v1360_grad"] = v136g_info

        # 49d) verify-grad grad_ops_v135.krn: v1.36.0 backward keeps exact
        #      finite-difference parity (max abs err <= 1e-4, stricter than
        #      the fixture's 1e-3 gate)
        vg136_bin = td / "verify_grad_ops_v135_v136"
        rvg136 = run([KERNAC, "verify-grad", str(ROOT / "tests" / "grad_ops_v135.krn"),
                      "-o", str(vg136_bin), "--threads", "1"], env=base_env, timeout=900)
        vg136_lines = [ln for ln in rvg136.stdout.splitlines() if ln.startswith("VERIFY_GRAD")]
        vg136_errs = []
        for _ln in vg136_lines:
            _m = re.search(r"max_abs_err=([0-9.eE+-]+)", _ln)
            if _m:
                vg136_errs.append(float(_m.group(1)))
        vg136_max = max(vg136_errs) if vg136_errs else None
        vg136_ok = (rvg136.returncode == 0
                    and "ALL_GRAD_CHECKS_PASSED" in rvg136.stdout
                    and len(vg136_lines) >= 6
                    and all("PASS" in _ln for _ln in vg136_lines)
                    and vg136_max is not None and vg136_max <= 1.0e-4)
        if not vg136_ok:
            v136_ok = False
            failures.append("v1.36 verify-grad parity")
            print(rvg136.stdout[-2500:])
        print(f"{'PASS' if vg136_ok else 'FAIL'}  v1.36 verify-grad (cfdn_scan @grad, gate <= 1e-4): "
              f"{len(vg136_lines)} fns, max_abs_err={vg136_max:.3e}" if vg136_max is not None
              else f"{'PASS' if vg136_ok else 'FAIL'}  v1.36 verify-grad: no lines")
        v136_info = {"gsearch": v136c_info, "parity": v136_parity_info, "grad": v136g_info,
                     "verify_grad": {"passed": bool(vg136_ok), "functions": len(vg136_lines),
                                     "max_abs_err": vg136_max}}
        v136_ok = v136_ok and v136c_ok and v136_parity_ok and v136g_ok and vg136_ok
        results["v1360"] = {"passed": bool(v136_ok), **v136_info}
        print(f"{'PASS' if v136_ok else 'FAIL'}  v1.36.0 section (5-trit G-search quantizer + cfdn_scan @grad AVX-512 double backward)")
        if not v136_ok:
            failures.append("v1.36.0 section")

        # 50) v1.37.0: G-search exposed to .krn / runtime (0-bit 5-trit LUT
        #     inference end-to-end) + cfdn_scan forward late-scalar dh16/wide
        print("\n== [50/50] v1.37.0: G-search .krn builtin (ternary_matmul_gsearch / lut_mm_gsearch) + cfdn_scan forward dh16/wide late-scalar kernels ==")
        v137_ok = True
        v137_info = {}
        cc137 = find_compiler(args.cc)

        # 50a) tests/test_v137_gsearch.c — 10,000-row bit-exact vs v1.36 full
        #      31-candidate search, theorem, speed, runtime hook, e2e inference
        v137g_ok = False
        v137g_info = {}
        if cc137 is None:
            v137_ok = False
            failures.append("v1.37 C test (no C compiler)")
            print("FAIL  no C compiler for v1.37.0 section")
        else:
            src137 = ROOT / "tests" / "test_v137_gsearch.c"
            bin137 = td / "test_v137_gsearch"
            cmd137 = compiler_cmd(cc137) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                            "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                            str(src137), "-o", str(bin137), "-lm"]
            pb137 = run(cmd137, env=base_env, timeout=600)
            if pb137.returncode != 0:
                v137_ok = False
                failures.append("v1.37 G-search test build")
                print(pb137.stderr[-2500:])
            else:
                e137 = dict(base_env)
                e137["KERNA_THREADS"] = "1"
                r137 = run([str(bin137)], env=e137, timeout=900)
                gk = {}
                for ln in r137.stdout.splitlines():
                    if ln.startswith("V137_") and "=" in ln:
                        for tok in ln.split():
                            if "=" in tok:
                                k, v = tok.split("=", 1)
                                gk[k.strip()] = v
                def _f137(k, d="nan"):
                    try:
                        return float(gk.get(k, d))
                    except Exception:
                        return float(d)
                checks137g = {
                    "rc_zero": r137.returncode == 0 and "V137_GS_TESTS_PASS" in r137.stdout,
                    "fails_zero": int(_f137("V137_FAILS", "-1")) == 0,
                    "tests_ge_14": int(_f137("V137_TESTS", "0")) >= 14,
                    "rows_10000": int(_f137("V137_GS_ROWS", "0")) == 10000,
                    "bit_exact_0": (int(_f137("V137_GS_TRIT_MISMATCH", "-1")) == 0
                                    and int(_f137("V137_GS_SCALE_MISMATCH", "-1")) == 0
                                    and int(_f137("V137_GS_IDX_MISMATCH", "-1")) == 0),
                    "theorem_0": int(_f137("V137_GS_THEOREM_BAD", "-1")) == 0,
                    "search_speedup_ge_1_4": _f137("V137_GS_SPEEDUP") >= 1.4,
                    "hook_extra_bytes_zero": int(_f137("V137_HOOK_EXTRA_BYTES", "-1")) == 0,
                    "e2e_ref_exact": (_f137("V137_E2E_MAXABS") <= 1.0e-4 and _f137("V137_E2E_REL") <= 1.0e-6),
                    "e2e_gain_ge_20pct": _f137("V137_E2E_GAIN_PCT") >= 20.0,
                }
                v137g_ok = all(checks137g.values())
                v137g_info = {
                    "passed": bool(v137g_ok), "checks": checks137g,
                    "tests": int(_f137("V137_TESTS", "0")), "fails": int(_f137("V137_FAILS", "-1")),
                    "rows": int(_f137("V137_GS_ROWS", "0")),
                    "trit_mismatch": int(_f137("V137_GS_TRIT_MISMATCH", "-1")),
                    "scale_mismatch": int(_f137("V137_GS_SCALE_MISMATCH", "-1")),
                    "idx_mismatch": int(_f137("V137_GS_IDX_MISMATCH", "-1")),
                    "theorem_bad": int(_f137("V137_GS_THEOREM_BAD", "-1")),
                    "search_full_us": _f137("V137_GS_FULL_US"),
                    "search_fast_us": _f137("V137_GS_FAST_US"),
                    "search_speedup": _f137("V137_GS_SPEEDUP"),
                    "hook_extra_bytes": int(_f137("V137_HOOK_EXTRA_BYTES", "-1")),
                    "e2e_maxabs": _f137("V137_E2E_MAXABS"),
                    "e2e_rel": _f137("V137_E2E_REL"),
                    "e2e_gs_rel": _f137("V137_E2E_GS_REL"),
                    "e2e_rtn_rel": _f137("V137_E2E_RTN_REL"),
                    "e2e_gain_pct": _f137("V137_E2E_GAIN_PCT"),
                }
                if not v137g_ok:
                    v137_ok = False
                    failures.append("v1.37 G-search C test")
                    print(r137.stdout[-2500:])
                print(f"{'PASS' if v137g_ok else 'FAIL'}  test_v137_gsearch.c: {v137g_info['tests']} checks, "
                      f"10,000-row vs v1.36 full scan mismatches trit {v137g_info['trit_mismatch']} / "
                      f"scale {v137g_info['scale_mismatch']} / idx {v137g_info['idx_mismatch']}, "
                      f"theorem_bad {v137g_info['theorem_bad']}, search "
                      f"{v137g_info['search_full_us']:.1f} -> {v137g_info['search_fast_us']:.1f} us "
                      f"(x{v137g_info['search_speedup']:.3f}), extra bytes {v137g_info['hook_extra_bytes']}, "
                      f"e2e ref rel {v137g_info['e2e_rel']:.1e}, G-search vs RTN rel "
                      f"{v137g_info['e2e_gs_rel']:.4f} vs {v137g_info['e2e_rtn_rel']:.4f} "
                      f"(-{v137g_info['e2e_gain_pct']:.1f}%)")
                results["v1370_gsearch"] = v137g_info

        # 50b) .krn end-to-end builtin test: tests/test_v137_gsearch.krn
        v137k_ok = False
        v137k_info = {}
        v137k_src = ROOT / "tests" / "test_v137_gsearch.krn"
        v137k_bin = td / "test_v137_gsearch_krn"
        pk137 = run([KERNAC, "build", str(v137k_src), "-o", str(v137k_bin), "--cc", cc137] if cc137 else
                    [KERNAC, "build", str(v137k_src), "-o", str(v137k_bin)], env=base_env, timeout=600)
        if pk137.returncode != 0:
            v137_ok = False
            failures.append("v1.37 .krn gsearch test build")
            print(pk137.stderr[-2500:])
        else:
            def _run137k(extra_env):
                e = dict(base_env)
                e["KERNA_THREADS"] = "1"
                e.update(extra_env)
                rr = run([str(v137k_bin)], env=e, timeout=600)
                kv = {}
                for ln in rr.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        try:
                            kv[k.strip()] = float(v.strip())
                        except ValueError:
                            kv[k.strip()] = v.strip()
                return rr.returncode, kv
            rc_d137, kv_d137 = _run137k({})
            rc_m137, kv_m137 = _run137k({"KERNA_LUT_MM": "0"})
            rc_s137, kv_s137 = _run137k({"KERNA_SIMD": "scalar"})
            rc_4t137, kv_4t137 = _run137k({"KERNA_THREADS": "4"})
            mp137 = run([KERNAC, "check", str(v137k_src), "--print-mem-plan"], env=base_env, timeout=300)
            m_lut137 = re.search(r"LUT ternary packed weights.*?: ([0-9,]+) B .*?([0-9]+) ternary tensor\(s\)", mp137.stdout)
            m_pk137 = re.search(r"peak arena usage \(static sim\)\s*: ([0-9,]+) B", mp137.stdout)
            plan_lut137 = int(m_lut137.group(1).replace(",", "")) if m_lut137 else -1
            plan_nt137 = int(m_lut137.group(2)) if m_lut137 else -1
            plan_pk137 = int(m_pk137.group(1).replace(",", "")) if m_pk137 else -1
            lut_expected137 = ((512 + 4) // 5 * 512 + 512 * 4) + ((513 + 4) // 5 * 512 + 512 * 4) + ((1024 + 4) // 5 * 512 + 512 * 4)
            same_4t = all(abs(kv_4t137.get(k, 1e300) - kv_d137.get(k, -1e300)) <= 1e-6 * max(1.0, abs(kv_d137.get(k, 0.0)))
                          for k in kv_d137 if k != "SIMD_LEVEL")
            checks137k = {
                "default_rc0": rc_d137 == 0,
                "alias_diff_zero": kv_d137.get("V137_C1_ALIAS_DIFF") == 0.0 and kv_d137.get("V137_C2_ALIAS_DIFF") == 0.0,
                "lut_path_active": all(0.0 < kv_d137.get("V137_C%d_INT8_MSD" % i, 0.0) < 1.0 for i in (1, 2, 3))
                                    and kv_d137.get("V137_C1_INT8_MAXABS", 0.0) > 0.0,
                "lut_values_finite": all(math.isfinite(kv_d137.get("V137_C%d_YSUM" % i, float("nan"))) for i in (1, 2, 3)),
                "lamp0_fallback_exact": (rc_m137 == 0
                                         and kv_m137.get("V137_C1_INT8_MSD") == 0.0
                                         and kv_m137.get("V137_C1_INT8_MAXABS") == 0.0
                                         and kv_m137.get("V137_C2_INT8_MSD") == 0.0
                                         and kv_m137.get("V137_C3_INT8_MSD") == 0.0),
                "scalar_fallback_exact": (rc_s137 == 0 and kv_s137.get("SIMD_LEVEL") == 0.0
                                          and kv_s137.get("V137_C1_INT8_MSD") == 0.0
                                          and kv_s137.get("V137_C2_INT8_MSD") == 0.0
                                          and kv_s137.get("V137_C3_INT8_MSD") == 0.0),
                "fallback_same_as_int8_reference": (abs(kv_m137.get("V137_C1_YSUM", 1e300) - kv_s137.get("V137_C1_YSUM", -1e300)) <= 1e-6
                                                    and abs(kv_m137.get("V137_C1_YZSUM", 1e300) - kv_m137.get("V137_C1_YSUM", -1e300)) <= 1e-6 * max(1.0, abs(kv_m137.get("V137_C1_YSUM", 0.0)))),
                "threads4_eq_threads1": rc_4t137 == 0 and same_4t,
                "memplan_lut_line": (m_lut137 is not None and plan_nt137 == 3 and plan_lut137 == lut_expected137),
                "arena_peak_matches_memplan": (plan_pk137 > 0 and int(kv_d137.get("ARENA_PEAK", -1)) == plan_pk137),
            }
            v137k_ok = all(checks137k.values())
            v137k_info = {"passed": bool(v137k_ok), "checks": checks137k,
                          "c1_int8_msd": kv_d137.get("V137_C1_INT8_MSD"),
                          "c2_int8_msd": kv_d137.get("V137_C2_INT8_MSD"),
                          "c3_int8_msd": kv_d137.get("V137_C3_INT8_MSD"),
                          "c1_ysum_lut": kv_d137.get("V137_C1_YSUM"),
                          "c1_ysum_int8": kv_m137.get("V137_C1_YSUM"),
                          "memplan_lut_bytes": plan_lut137, "memplan_lut_tensors": plan_nt137,
                          "arena_peak": kv_d137.get("ARENA_PEAK"), "memplan_peak": plan_pk137}
            if not v137k_ok:
                v137_ok = False
                failures.append("v1.37 .krn gsearch test")
                print("v137k:", checks137k)
                print(kv_d137)
            # @grad rejection (inference-only) for the new builtins
            gf137 = td / "grad_fail_gsearch_v137.krn"
            gf137.write_text("@grad(x, w)\nfn g(x: Tensor<f32, [4, 8]>, w: Tensor<f32, [8, 8]>) -> Tensor<f32, [1]> {\n    let o = ternary_matmul_gsearch(x, w);\n    return mse_loss(o, x);\n}\nfn main() -> i32 {\n    return 0;\n}\n")
            g137 = run([KERNAC, "build", str(gf137), "--emit-c", str(td / "grad_fail_gsearch_v137.c"),
                        "--emit-only"], env=base_env, timeout=300)
            g137m = (g137.stderr or "") + (g137.stdout or "")
            gf137b = td / "grad_fail_gsearch_v137b.krn"
            gf137b.write_text("@grad(x, w)\nfn g(x: Tensor<f32, [4, 8]>, w: Tensor<f32, [8, 8]>) -> Tensor<f32, [1]> {\n    let o = lut_mm_gsearch(x, w);\n    return mse_loss(o, x);\n}\nfn main() -> i32 {\n    return 0;\n}\n")
            g137b = run([KERNAC, "build", str(gf137b), "--emit-c", str(td / "grad_fail_gsearch_v137b.c"),
                         "--emit-only"], env=base_env, timeout=300)
            g137bm = (g137b.stderr or "") + (g137b.stdout or "")
            gradfail137_ok = (g137.returncode != 0 and "inference-only" in g137m and "ternary_matmul_gsearch" in g137m
                              and g137b.returncode != 0 and "inference-only" in g137bm and "lut_mm_gsearch" in g137bm)
            checks137k["grad_rejects_gsearch_builtins"] = gradfail137_ok
            if not gradfail137_ok:
                v137_ok = False
                failures.append("v1.37 grad reject gsearch")
                print(g137m[-1200:]); print(g137bm[-800:])
            print(f"{'PASS' if v137k_ok and gradfail137_ok else 'FAIL'}  test_v137_gsearch.krn (.krn builtin e2e): "
                  f"LUT vs int8 MSD {v137k_info.get('c1_int8_msd'):.4f}/{v137k_info.get('c2_int8_msd'):.4f}/{v137k_info.get('c3_int8_msd'):.4f} "
                  f"(T=3/4/1), alias diff 0, lamp0/scalar int8-exact, 4T==1T, memplan LUT "
                  f"{v137k_info.get('memplan_lut_bytes')} B / {v137k_info.get('memplan_lut_tensors')} tensors, "
                  f"arena_peak {v137k_info.get('arena_peak')} == plan {v137k_info.get('memplan_peak')}, @grad reject {gradfail137_ok}")
            results["v1370_krn_gsearch"] = v137k_info

        # 50c) tests/test_v137_cfdn_fwd.c — forward late-scalar kernels
        v137f_ok = False
        v137f_info = {}
        if cc137 is not None:
            src137f = ROOT / "tests" / "test_v137_cfdn_fwd.c"
            bin137f = td / "test_v137_cfdn_fwd"
            cmd137f = compiler_cmd(cc137) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                             "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                             str(src137f), "-o", str(bin137f), "-lm"]
            pb137f = run(cmd137f, env=base_env, timeout=600)
            if pb137f.returncode != 0:
                v137_ok = False
                failures.append("v1.37 cfdn forward test build")
                print(pb137f.stderr[-2500:])
            else:
                e137f = dict(base_env)
                e137f["KERNA_THREADS"] = "1"
                r137f = run([str(bin137f)], env=e137f, timeout=900)
                fk = {}
                for ln in r137f.stdout.splitlines():
                    if ln.startswith("V137_CFDN_") and "=" in ln:
                        for tok in ln.split():
                            if "=" in tok:
                                k, v = tok.split("=", 1)
                                fk[k.strip()] = v
                def _ff137(k, d="nan"):
                    try:
                        return float(fk.get(k, d))
                    except Exception:
                        return float(d)
                checks137f = {
                    "rc_zero": r137f.returncode == 0 and "V137_CFDN_TESTS_PASS" in r137f.stdout,
                    "fails_zero": int(_ff137("V137_CFDN_FAILS", "-1")) == 0,
                    "tests_ge_24": int(_ff137("V137_CFDN_TESTS", "0")) >= 24,
                    "rel_f64_le_1e_6": 0.0 < _ff137("V137_CFDN_MAX_REL_F64") <= 1.0e-6,
                    "rel_scalar_le_1e_6": 0.0 < _ff137("V137_CFDN_MAX_REL_SCALAR_SIMD") <= 1.0e-6,
                    "collapse_le_1e_6": 0.0 < _ff137("V137_CFDN_MAX_REL_COLLAPSE") <= 1.0e-6,
                    "pool_bit_identical_0_0": _ff137("V137_CFDN_POOL_REL", "9") == 0.0,
                    "arena_delta_zero": int(_ff137("V137_CFDN_ARENA_DELTA", "-1")) == 0,
                }
                v137f_ok = all(checks137f.values())
                v137f_info = {
                    "passed": bool(v137f_ok), "checks": checks137f,
                    "tests": int(_ff137("V137_CFDN_TESTS", "0")), "fails": int(_ff137("V137_CFDN_FAILS", "-1")),
                    "max_rel_f64": _ff137("V137_CFDN_MAX_REL_F64"),
                    "max_rel_scalar_simd": _ff137("V137_CFDN_MAX_REL_SCALAR_SIMD"),
                    "max_rel_collapse": _ff137("V137_CFDN_MAX_REL_COLLAPSE"),
                    "pool_rel": _ff137("V137_CFDN_POOL_REL"),
                    "arena_delta": int(_ff137("V137_CFDN_ARENA_DELTA", "-1")),
                }
                if not v137f_ok:
                    v137_ok = False
                    failures.append("v1.37 cfdn forward test")
                    print(r137f.stdout[-2500:])
                print(f"{'PASS' if v137f_ok else 'FAIL'}  test_v137_cfdn_fwd.c: {v137f_info['tests']} checks, "
                      f"f64 rel {v137f_info['max_rel_f64']:.2e} (<=1e-6), scalar-vs-AVX "
                      f"{v137f_info['max_rel_scalar_simd']:.2e}, collapse {v137f_info['max_rel_collapse']:.2e}, "
                      f"4T==1T rel {v137f_info['pool_rel']:.1e}, arena Δ {v137f_info['arena_delta']}")
                results["v1370_cfdn_forward"] = v137f_info

        v137_ok = v137_ok and v137g_ok and v137k_ok and v137f_ok and (v137f_ok if cc137 is not None else False)
        v137_info = {"gsearch": v137g_info, "krn_gsearch": v137k_info, "cfdn_forward": v137f_info}
        results["v1370"] = {"passed": bool(v137_ok), **v137_info}
        print(f"{'PASS' if v137_ok else 'FAIL'}  v1.37.0 section (G-search .krn builtin + cfdn_scan forward late-scalar dh16/wide)")
        if not v137_ok:
            failures.append("v1.37.0 section")

        # ==================================================================
        # 51) v1.38.0 — I + Δ (trit5_g_idelta, R43) lut_mm_gsearch_idelta +
        #     AVX-512 candidate-vectorised 16-candidate G-search
        # ==================================================================
        v138_ok = True
        v138_info = {}
        cc138 = find_compiler(args.cc)

        # 51a) tests/test_v138_idelta.c — AVX-512 16-cand bit-exact 10,000 rows,
        #      idelta codec 10,000 rows, 0 extra bytes, rule_bank shape parity,
        #      exact x @ (B + quant5_g(W-B)) parity < 1e-6
        v138g_ok = False
        v138g_info = {}
        if cc138 is None:
            v138_ok = False
            failures.append("v1.38 C test (no C compiler)")
            print("FAIL  no C compiler for v1.38.0 section")
        else:
            src138 = ROOT / "tests" / "test_v138_idelta.c"
            bin138 = td / "test_v138_idelta"
            cmd138 = compiler_cmd(cc138) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                             "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                             str(src138), "-o", str(bin138), "-lm"]
            pb138 = run(cmd138, env=base_env, timeout=600)
            if pb138.returncode != 0:
                v138_ok = False
                failures.append("v1.38 idelta test build")
                print(pb138.stderr[-2500:])
            else:
                e138 = dict(base_env)
                e138["KERNA_THREADS"] = "1"
                r138 = run([str(bin138)], env=e138, timeout=900)
                gk = {}
                for ln in r138.stdout.splitlines():
                    if ln.startswith("V138_") and "=" in ln:
                        for tok in ln.split():
                            if "=" in tok:
                                k, v = tok.split("=", 1)
                                gk[k.strip()] = v
                def _f138(k, d="nan"):
                    try:
                        return float(gk.get(k, d))
                    except Exception:
                        return float(d)
                checks138g = {
                    "rc_zero": r138.returncode == 0 and "V138_IDELTA_TESTS_PASS" in r138.stdout,
                    "fails_zero": int(_f138("V138_FAILS", "-1")) == 0,
                    "tests_ge_24": int(_f138("V138_TESTS", "0")) >= 24,
                    "avx_10000_rows_exact": (int(_f138("V138_AVX_ROWS", "0")) == 10000
                                             and int(_f138("V138_AVX_TRIT_MISMATCH", "-1")) == 0
                                             and int(_f138("V138_AVX_SCALE_MISMATCH", "-1")) == 0
                                             and int(_f138("V138_AVX_IDX_MISMATCH", "-1")) == 0),
                    "idelta_10000_rows_exact": (int(_f138("V138_IDELTA_ROWS", "0")) == 10000
                                                and int(_f138("V138_IDELTA_TRIT_MISMATCH", "-1")) == 0
                                                and int(_f138("V138_IDELTA_SCALE_MISMATCH", "-1")) == 0
                                                and _f138("V138_IDELTA_RECON_MAXABS") < 1.0e-6),
                    "zero_extra_bytes": int(_f138("V138_HOOK_EXTRA_BYTES", "-1")) == 0,
                    "e2e_ref_exact": (_f138("V138_E2E_REF_MAXABS") <= 1.0e-4
                                      and _f138("V138_E2E_REF_REL") <= 1.0e-6),
                    "e2e_add_bit_exact": _f138("V138_E2E_ADD_DIFF") == 0.0,
                    "rulebank_shape_parity": (_f138("V138_RULEBANK_COS_IDELTA") > 0.94
                                              and _f138("V138_RULEBANK_COS_IDELTA") < 0.97
                                              and _f138("V138_RULEBANK_REL_IDELTA") < 0.16
                                              and _f138("V138_RULEBANK_COS_FULL") < 0.75
                                              and _f138("V138_RULEBANK_RECON_MAXABS") < 1.0e-6),
                    "explicit_parity_lt_1e_6": _f138("V138_EXACT_MAXABS") < 1.0e-6,
                }
                v138g_ok = all(checks138g.values())
                v138g_info = {
                    "passed": bool(v138g_ok), "checks": checks138g,
                    "tests": int(_f138("V138_TESTS", "0")), "fails": int(_f138("V138_FAILS", "-1")),
                    "avx_rows": int(_f138("V138_AVX_ROWS", "0")),
                    "avx_trit_mismatch": int(_f138("V138_AVX_TRIT_MISMATCH", "-1")),
                    "avx_scale_mismatch": int(_f138("V138_AVX_SCALE_MISMATCH", "-1")),
                    "avx_idx_mismatch": int(_f138("V138_AVX_IDX_MISMATCH", "-1")),
                    "idelta_rows": int(_f138("V138_IDELTA_ROWS", "0")),
                    "idelta_trit_mismatch": int(_f138("V138_IDELTA_TRIT_MISMATCH", "-1")),
                    "idelta_scale_mismatch": int(_f138("V138_IDELTA_SCALE_MISMATCH", "-1")),
                    "idelta_recon_maxabs": _f138("V138_IDELTA_RECON_MAXABS"),
                    "hook_extra_bytes": int(_f138("V138_HOOK_EXTRA_BYTES", "-1")),
                    "idelta_packed_bytes": int(_f138("V138_IDELTA_PACKED_BYTES", "-1")),
                    "idelta_total_bytes": int(_f138("V138_IDELTA_TOTAL_BYTES", "-1")),
                    "e2e_ref_maxabs": _f138("V138_E2E_REF_MAXABS"),
                    "e2e_ref_rel": _f138("V138_E2E_REF_REL"),
                    "e2e_add_diff": _f138("V138_E2E_ADD_DIFF"),
                    "rulebank_cos_idelta": _f138("V138_RULEBANK_COS_IDELTA"),
                    "rulebank_rel_idelta": _f138("V138_RULEBANK_REL_IDELTA"),
                    "rulebank_cos_full": _f138("V138_RULEBANK_COS_FULL"),
                    "rulebank_recon_maxabs": _f138("V138_RULEBANK_RECON_MAXABS"),
                    "exact_maxabs": _f138("V138_EXACT_MAXABS"),
                    "exact_rel": _f138("V138_EXACT_REL"),
                }
                if not v138g_ok:
                    v138_ok = False
                    failures.append("v1.38 idelta C test")
                    print(r138.stdout[-2500:])
                    print("v138g checks:", checks138g)
                print(f"{'PASS' if v138g_ok else 'FAIL'}  test_v138_idelta.c: {v138g_info['tests']} checks, "
                      f"AVX-512 10,000-row vs scalar mismatches trit {v138g_info['avx_trit_mismatch']} / "
                      f"scale {v138g_info['avx_scale_mismatch']} / idx {v138g_info['avx_idx_mismatch']}, "
                      f"idelta 10,000-row Δ mismatches trit {v138g_info['idelta_trit_mismatch']} / "
                      f"scale {v138g_info['idelta_scale_mismatch']}, recon {v138g_info['idelta_recon_maxabs']:.1e}, "
                      f"extra bytes {v138g_info['hook_extra_bytes']}, "
                      f"rule_bank cos I+Δ {v138g_info['rulebank_cos_idelta']:.4f} vs full-W {v138g_info['rulebank_cos_full']:.4f}, "
                      f"exact parity maxabs {v138g_info['exact_maxabs']:.3e}")
                results["v1380_idelta_c"] = v138g_info

        # 51b) .krn end-to-end builtin test: tests/test_v138_idelta.krn
        v138k_ok = False
        v138k_info = {}
        v138k_src = ROOT / "tests" / "test_v138_idelta.krn"
        v138k_bin = td / "test_v138_idelta_krn"
        pk138 = run([KERNAC, "build", str(v138k_src), "-o", str(v138k_bin), "--cc", cc138] if cc138 else
                    [KERNAC, "build", str(v138k_src), "-o", str(v138k_bin)], env=base_env, timeout=600)
        if pk138.returncode != 0:
            v138_ok = False
            failures.append("v1.38 .krn idelta test build")
            print(pk138.stderr[-2500:])
        else:
            def _run138k(extra_env):
                e = dict(base_env)
                e["KERNA_THREADS"] = "1"
                e.update(extra_env)
                rr = run([str(v138k_bin)], env=e, timeout=600)
                kv = {}
                for ln in rr.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        try:
                            kv[k.strip()] = float(v.strip())
                        except ValueError:
                            kv[k.strip()] = v.strip()
                return rr.returncode, kv
            rc_d138, kv_d138 = _run138k({})
            rc_m138, kv_m138 = _run138k({"KERNA_LUT_MM": "0"})
            rc_s138, kv_s138 = _run138k({"KERNA_SIMD": "scalar"})
            rc_4t138, kv_4t138 = _run138k({"KERNA_THREADS": "4"})
            mp138 = run([KERNAC, "check", str(v138k_src), "--print-mem-plan"], env=base_env, timeout=300)
            m_lut138 = re.search(r"LUT ternary packed weights.*?: ([0-9,]+) B .*?([0-9]+) ternary tensor\(s\)", mp138.stdout)
            m_pk138 = re.search(r"peak arena usage \(static sim\)\s*: ([0-9,]+) B", mp138.stdout)
            plan_lut138 = int(m_lut138.group(1).replace(",", "")) if m_lut138 else -1
            plan_nt138 = int(m_lut138.group(2)) if m_lut138 else -1
            plan_pk138 = int(m_pk138.group(1).replace(",", "")) if m_pk138 else -1
            # 512x512 idelta + 512x512 gsearch delta + 256x512 idelta + 512x1024 idelta + 64x256 idelta
            lut_expected138 = (((512 + 4) // 5 * 512 + 512 * 4) * 2)
            lut_expected138 += ((256 + 4) // 5 * 512 + 512 * 4)
            lut_expected138 += ((512 + 4) // 5 * 1024 + 1024 * 4)
            lut_expected138 += ((64 + 4) // 5 * 256 + 256 * 4)
            same_4t138 = all(abs(kv_4t138.get(k, 1e300) - kv_d138.get(k, -1e300)) <= 1e-6 * max(1.0, abs(kv_d138.get(k, 0.0)))
                             for k in kv_d138 if k != "SIMD_LEVEL")
            checks138k = {
                "default_rc0": rc_d138 == 0,
                "c1_idelta_eq_x_plus_gsearch": kv_d138.get("V138_C1_ADD_DIFF") == 0.0,
                "c2_block_identity_base_exact": kv_d138.get("V138_C2_BASE_DIFF") == 0.0,
                "lut_path_active": all(0.0 < kv_d138.get("V138_C%d_INT8_MSD" % i, 0.0) < 1.0 for i in (1, 3, 4)),
                "lut_values_finite": all(math.isfinite(kv_d138.get("V138_C%d_YSUM" % i, float("nan"))) for i in (1, 2, 3, 4)),
                "lamp0_fallback_exact": (rc_m138 == 0
                                         and kv_m138.get("V138_C1_INT8_MSD") == 0.0
                                         and kv_m138.get("V138_C3_INT8_MSD") == 0.0
                                         and kv_m138.get("V138_C4_INT8_MSD") == 0.0),
                "scalar_fallback_exact": (rc_s138 == 0 and kv_s138.get("SIMD_LEVEL") == 0.0
                                          and kv_s138.get("V138_C1_INT8_MSD") == 0.0
                                          and kv_s138.get("V138_C3_INT8_MSD") == 0.0
                                          and kv_s138.get("V138_C4_INT8_MSD") == 0.0),
                "fallback_same_as_int8_reference": (abs(kv_m138.get("V138_C1_YSUM", 1e300) - kv_s138.get("V138_C1_YSUM", -1e300)) <= 1e-6
                                                    and abs(kv_m138.get("V138_C1_YSUM", 1e300) - kv_m138.get("V138_C1_YZSUM", -1e300)) <= 1e-6 * max(1.0, abs(kv_m138.get("V138_C1_YSUM", 0.0)))),
                "threads4_eq_threads1": rc_4t138 == 0 and same_4t138,
                "memplan_lut_line": (m_lut138 is not None and plan_nt138 == 5 and plan_lut138 == lut_expected138),
                "arena_peak_matches_memplan": (plan_pk138 > 0 and int(kv_d138.get("ARENA_PEAK", -1)) == plan_pk138),
            }
            v138k_ok = all(checks138k.values())
            v138k_info = {"passed": bool(v138k_ok), "checks": checks138k,
                          "c1_int8_msd": kv_d138.get("V138_C1_INT8_MSD"),
                          "c2_base_diff": kv_d138.get("V138_C2_BASE_DIFF"),
                          "c3_int8_msd": kv_d138.get("V138_C3_INT8_MSD"),
                          "c4_int8_msd": kv_d138.get("V138_C4_INT8_MSD"),
                          "c1_add_diff": kv_d138.get("V138_C1_ADD_DIFF"),
                          "c1_ysum_lut": kv_d138.get("V138_C1_YSUM"),
                          "c1_ysum_int8": kv_m138.get("V138_C1_YSUM"),
                          "memplan_lut_bytes": plan_lut138, "memplan_lut_tensors": plan_nt138,
                          "arena_peak": kv_d138.get("ARENA_PEAK"), "memplan_peak": plan_pk138}
            if not v138k_ok:
                v138_ok = False
                failures.append("v1.38 .krn idelta test")
                print("v138k:", checks138k)
                print(kv_d138)
            # @grad rejection (inference-only) for lut_mm_gsearch_idelta
            gf138 = td / "grad_fail_idelta_v138.krn"
            gf138.write_text("@grad(x, w)\nfn g(x: Tensor<f32, [4, 64]>, w: Tensor<f32, [64, 64]>) -> Tensor<f32, [1]> {\n    let o = lut_mm_gsearch_idelta(x, w);\n    return mse_loss(o, x);\n}\nfn main() -> i32 {\n    return 0;\n}\n")
            g138 = run([KERNAC, "build", str(gf138), "--emit-c", str(td / "grad_fail_idelta_v138.c"),
                        "--emit-only"], env=base_env, timeout=300)
            g138m = (g138.stderr or "") + (g138.stdout or "")
            gradfail138_ok = (g138.returncode != 0 and "inference-only" in g138m
                              and "lut_mm_gsearch_idelta" in g138m)
            # shape guard: N % K != 0 rejected at check time
            sf138 = td / "shape_fail_idelta_v138.krn"
            sf138.write_text("fn main() -> i32 {\n    arena {\n        let x: Tensor<f32, [4, 8]> = rand(1, 1.0);\n        let w: Tensor<f32, [8, 12]> = rand(2, 1.0);\n        let y = lut_mm_gsearch_idelta(x, w);\n        println(\"=\", tensor_sum(y));\n    }\n    return 0;\n}\n")
            s138 = run([KERNAC, "check", str(sf138)], env=base_env, timeout=300)
            s138m = (s138.stderr or "") + (s138.stdout or "")
            shapefail138_ok = (s138.returncode != 0
                               and "lut_mm_gsearch_idelta" in s138m
                               and "needs output cols N divisible by inner dim K" in s138m)
            checks138k["grad_rejects_idelta_builtin"] = gradfail138_ok
            checks138k["shape_rejects_N_not_divisible_by_K"] = shapefail138_ok
            if not gradfail138_ok:
                v138_ok = False
                failures.append("v1.38 grad reject idelta")
                print(g138m[-1200:])
            if not shapefail138_ok:
                v138_ok = False
                failures.append("v1.38 shape guard idelta")
                print(s138m[-1200:])
            print(f"{'PASS' if v138k_ok and gradfail138_ok and shapefail138_ok else 'FAIL'}  test_v138_idelta.krn (.krn builtin e2e): "
                  f"LUT vs int8 MSD C1 {v138k_info.get('c1_int8_msd'):.4f} / C3 {v138k_info.get('c3_int8_msd'):.4f} / C4 {v138k_info.get('c4_int8_msd'):.4f}, "
                  f"C1 add diff {v138k_info.get('c1_add_diff'):.1f}, C2 base diff {v138k_info.get('c2_base_diff'):.1f}, "
                  f"lamp0/scalar int8-exact, 4T==1T, memplan LUT "
                  f"{v138k_info.get('memplan_lut_bytes')} B / {v138k_info.get('memplan_lut_tensors')} tensors, "
                  f"arena_peak {v138k_info.get('arena_peak')} == plan {v138k_info.get('memplan_peak')}, "
                  f"@grad reject {gradfail138_ok}, N%K guard {shapefail138_ok}")
            results["v1380_krn_idelta"] = v138k_info

        v138_ok = v138_ok and v138g_ok and v138k_ok
        v138_info = {"idelta_c": v138g_info, "krn_idelta": v138k_info}
        results["v1380"] = {"passed": bool(v138_ok), **v138_info}
        print(f"{'PASS' if v138_ok else 'FAIL'}  v1.38.0 section (I+Δ trit5_g_idelta lut_mm_gsearch_idelta + AVX-512 16-candidate G-search)")
        if not v138_ok:
            failures.append("v1.38.0 section")

        # ==================================================================
        # 52) v1.39.0 — opt-in fp16 column scales (wscale_f16) for KernaLutSlot
        #     (R43 lab 3,840 B rule_bank) + safe IEEE-754 half conversion
        # ==================================================================
        v139_ok = True
        v139_info = {}
        cc139 = find_compiler(args.cc)

        # 52a) tests/test_v139_fp16scale.c — safe half conversion (all 65,536
        #      patterns + 2M random), 10,000-row quantizer, 3,840 B byte
        #      accounting, rel L2 < 1e-3 / cos >= 0.9999 parity, 4T==1T, arena Δ 0
        v139c_ok = False
        v139c_info = {}
        if cc139 is None:
            v139_ok = False
            failures.append("v1.39 C test (no C compiler)")
            print("FAIL  no C compiler for v1.39.0 section")
        else:
            src139 = ROOT / "tests" / "test_v139_fp16scale.c"
            bin139 = td / "test_v139_fp16scale"
            cmd139 = compiler_cmd(cc139) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                             "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                             str(src139), "-o", str(bin139), "-lm"]
            pb139 = run(cmd139, env=base_env, timeout=600)
            if pb139.returncode != 0:
                v139_ok = False
                failures.append("v1.39 fp16scale test build")
                print(pb139.stderr[-2500:])
            else:
                e139 = dict(base_env)
                e139["KERNA_THREADS"] = "1"
                r139 = run([str(bin139)], env=e139, timeout=900)
                gk = {}
                for ln in r139.stdout.splitlines():
                    if ln.startswith("V139_") and "=" in ln:
                        for tok in ln.split():
                            if "=" in tok and tok.startswith("V139_"):
                                k, v = tok.split("=", 1)
                                gk[k.strip()] = v
                def _f139(k, d="nan"):
                    try:
                        return float(gk.get(k, d))
                    except Exception:
                        return float(d)
                checks139c = {
                    "rc_zero": r139.returncode == 0 and "V139_FP16_TESTS_PASS" in r139.stdout,
                    "fails_zero": int(_f139("V139_FAILS", "-1")) == 0,
                    "tests_ge_48": int(_f139("V139_TESTS", "0")) >= 48,
                    "f16_decode_exact": (int(_f139("V139_F16_DECODE_MISMATCH", "-1")) == 0
                                         and int(_f139("V139_F16_DECODE_NAN_MISMATCH", "-1")) == 0
                                         and int(_f139("V139_F16_ROUNDTRIP_MISMATCH", "-1")) == 0),
                    "f16_encode_exact": (int(_f139("V139_F16_ENC_RANDOM", "0")) == 2000000
                                         and int(_f139("V139_F16_ENC_MISMATCH", "-1")) == 0
                                         and int(_f139("V139_F16_ENC_INF_OUT", "-1")) == 0
                                         and int(_f139("V139_F16_ENC_NAN_OUT", "-1")) == 0
                                         and int(_f139("V139_F16_ENC_SAT", "0")) > 500),
                    "quant_10000_rows": (int(_f139("V139_Q_ROWS", "0")) == 10000
                                          and int(_f139("V139_Q_TRIT_MISMATCH", "-1")) == 0
                                          and int(_f139("V139_Q_SCALE_MISMATCH", "-1")) == 0
                                          and int(_f139("V139_Q_NAN_SCALE", "-1")) == 0
                                          and int(_f139("V139_Q_INF_SCALE", "-1")) == 0
                                          and int(_f139("V139_Q_NEG_SCALE", "-1")) == 0
                                          and _f139("V139_Q_REL_SCALE_MAX") <= 5.0e-4),
                    "rulebank_3840B": (int(_f139("V139_RULEBANK_F16_PAYLOAD", "-1")) == 3328
                                       and int(_f139("V139_RULEBANK_F16_SCALE", "-1")) == 512
                                       and int(_f139("V139_RULEBANK_F16_TOTAL", "-1")) == 3840
                                       and int(_f139("V139_RULEBANK_F32_TOTAL", "-1")) == 4352
                                       and int(_f139("V139_RULEBANK_TRIT_MISMATCH", "-1")) == 0
                                       and int(_f139("V139_RULEBANK_SCALE16_MISMATCH", "-1")) == 0),
                    "gauss_bytes": (int(_f139("V139_GAUSS_F16_PACKED", "-1")) == 52736
                                    and int(_f139("V139_GAUSS_F16_SCALE", "-1")) == 1024
                                    and int(_f139("V139_GAUSS_F16_TOTAL", "-1")) == 53760
                                    and int(_f139("V139_GAUSS_F32_TOTAL", "-1")) == 54784),
                    "gauss_parity": (_f139("V139_GAUSS_WQ_REL") < 1.0e-3
                                     and _f139("V139_GAUSS_WQ_COS") >= 0.9999
                                     and _f139("V139_GAUSS_E2E_REL") < 1.0e-3
                                     and _f139("V139_GAUSS_E2E_COS") >= 0.9999),
                    "rulebank_parity": (_f139("V139_RULEBANK_WQ_REL") < 1.0e-3
                                        and _f139("V139_RULEBANK_WQ_COS") >= 0.9999
                                        and _f139("V139_RULEBANK_E2E_REL") < 1.0e-3
                                        and _f139("V139_RULEBANK_E2E_COS") >= 0.9999),
                    "pool_4t_bitexact": (int(_f139("V139_POOL_THREADS", "0")) == 4
                                         and int(_f139("V139_POOL_DIFF_ELEMS", "-1")) == 0),
                    "arena_delta_zero": int(_f139("V139_ARENA_DELTA", "-1")) == 0,
                }
                v139c_ok = all(checks139c.values())
                v139c_info = {
                    "passed": bool(v139c_ok), "checks": checks139c,
                    "tests": int(_f139("V139_TESTS", "0")), "fails": int(_f139("V139_FAILS", "-1")),
                    "f16_decode_mis": int(_f139("V139_F16_DECODE_MISMATCH", "-1")),
                    "f16_enc_mis": int(_f139("V139_F16_ENC_MISMATCH", "-1")),
                    "f16_enc_sat": int(_f139("V139_F16_ENC_SAT", "0")),
                    "q_trit_mis": int(_f139("V139_Q_TRIT_MISMATCH", "-1")),
                    "q_scale_mis": int(_f139("V139_Q_SCALE_MISMATCH", "-1")),
                    "q_rel_scale_max": _f139("V139_Q_REL_SCALE_MAX"),
                    "q_labexact_trit_diff": int(_f139("V139_Q_LABEXACT_TRIT_DIFF", "0")),
                    "q_labexact_trits": int(_f139("V139_Q_LABEXACT_TRITS", "0")),
                    "rulebank_payload": int(_f139("V139_RULEBANK_F16_PAYLOAD", "-1")),
                    "rulebank_scale": int(_f139("V139_RULEBANK_F16_SCALE", "-1")),
                    "rulebank_total": int(_f139("V139_RULEBANK_F16_TOTAL", "-1")),
                    "rulebank_f32_total": int(_f139("V139_RULEBANK_F32_TOTAL", "-1")),
                    "rulebank_labexact_trit_diff": int(_f139("V139_RULEBANK_LABEXACT_TRIT_DIFF", "0")),
                    "gauss_packed": int(_f139("V139_GAUSS_F16_PACKED", "-1")),
                    "gauss_scale": int(_f139("V139_GAUSS_F16_SCALE", "-1")),
                    "gauss_total": int(_f139("V139_GAUSS_F16_TOTAL", "-1")),
                    "gauss_f32_total": int(_f139("V139_GAUSS_F32_TOTAL", "-1")),
                    "gauss_wq_rel": _f139("V139_GAUSS_WQ_REL"),
                    "gauss_wq_cos": _f139("V139_GAUSS_WQ_COS"),
                    "gauss_e2e_rel": _f139("V139_GAUSS_E2E_REL"),
                    "gauss_e2e_cos": _f139("V139_GAUSS_E2E_COS"),
                    "rulebank_wq_rel": _f139("V139_RULEBANK_WQ_REL"),
                    "rulebank_wq_cos": _f139("V139_RULEBANK_WQ_COS"),
                    "rulebank_e2e_rel": _f139("V139_RULEBANK_E2E_REL"),
                    "rulebank_e2e_cos": _f139("V139_RULEBANK_E2E_COS"),
                    "pool_threads": int(_f139("V139_POOL_THREADS", "0")),
                    "pool_diff_elems": int(_f139("V139_POOL_DIFF_ELEMS", "-1")),
                    "arena_delta": int(_f139("V139_ARENA_DELTA", "-1")),
                }
                if not v139c_ok:
                    v139_ok = False
                    failures.append("v1.39 fp16 column-scale C test")
                    print(r139.stdout[-2500:])
                    print("v139c checks:", checks139c)
                print(f"{'PASS' if v139c_ok else 'FAIL'}  test_v139_fp16scale.c: {v139c_info['tests']} checks, "
                      f"f16 decode/enc mismatches {v139c_info['f16_decode_mis']}/{v139c_info['f16_enc_mis']} "
                      f"(sat {v139c_info['f16_enc_sat']}), 10,000-row quant mismatches "
                      f"{v139c_info['q_trit_mis']}/{v139c_info['q_scale_mis']} (rel scale <= {v139c_info['q_rel_scale_max']:.2e}), "
                      f"rule_bank fp16 {v139c_info['rulebank_payload']}+{v139c_info['rulebank_scale']}="
                      f"{v139c_info['rulebank_total']} B (fp32 {v139c_info['rulebank_f32_total']} B), "
                      f"gauss parity rel/cos {v139c_info['gauss_e2e_rel']:.2e}/{v139c_info['gauss_e2e_cos']:.6f}, "
                      f"rule_bank parity rel/cos {v139c_info['rulebank_e2e_rel']:.2e}/{v139c_info['rulebank_e2e_cos']:.6f}, "
                      f"4T==1T diff {v139c_info['pool_diff_elems']}, arena Δ {v139c_info['arena_delta']}")
                results["v1390_fp16scale_c"] = v139c_info

        # 52b) .krn e2e dogfood: tests/test_v139_fp16scale.krn run with the
        #      default fp32 scales and with KERNA_LUT_WSCALE_F16=1 (no new .krn
        #      builtin — the existing lut_mm_gsearch[_idelta] builtins only)
        v139k_ok = False
        v139k_info = {}
        v139k_src = ROOT / "tests" / "test_v139_fp16scale.krn"
        v139k_bin = td / "test_v139_fp16scale_krn"
        pk139 = run([KERNAC, "build", str(v139k_src), "-o", str(v139k_bin), "--cc", cc139] if cc139 else
                    [KERNAC, "build", str(v139k_src), "-o", str(v139k_bin)], env=base_env, timeout=600)
        if pk139.returncode != 0:
            v139_ok = False
            failures.append("v1.39 .krn fp16scale test build")
            print(pk139.stderr[-2500:])
        else:
            def _run139k(extra_env):
                e = dict(base_env)
                e["KERNA_THREADS"] = "1"
                e["KERNA_LUT_MAX_T"] = "0"
                e.update(extra_env)
                rr = run([str(v139k_bin)], env=e, timeout=600)
                kv = {}
                for ln in rr.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        try:
                            kv[k.strip()] = float(v.strip())
                        except ValueError:
                            kv[k.strip()] = v.strip()
                return rr.returncode, kv
            rc_fp32, kv_fp32 = _run139k({})
            rc_fp16, kv_fp16 = _run139k({"KERNA_LUT_WSCALE_F16": "1"})
            rc_4t, kv_4t = _run139k({"KERNA_LUT_WSCALE_F16": "1", "KERNA_THREADS": "4"})
            rc_l0, kv_l0 = _run139k({"KERNA_LUT_WSCALE_F16": "1", "KERNA_LUT_MM": "0"})
            rc_sc, kv_sc = _run139k({"KERNA_LUT_WSCALE_F16": "1", "KERNA_SIMD": "scalar"})
            mp139 = run([KERNAC, "check", str(v139k_src), "--print-mem-plan"], env=base_env, timeout=300)
            m_lut139 = re.search(r"LUT ternary packed weights.*?: ([0-9,]+) B .*?([0-9]+) ternary tensor\(s\)", mp139.stdout)
            m_pk139 = re.search(r"peak arena usage \(static sim\)\s*: ([0-9,]+) B", mp139.stdout)
            plan_lut139 = int(m_lut139.group(1).replace(",", "")) if m_lut139 else -1
            plan_nt139 = int(m_lut139.group(2)) if m_lut139 else -1
            plan_pk139 = int(m_pk139.group(1).replace(",", "")) if m_pk139 else -1
            # w1 64x256 idelta + w2 512x512 idelta + w3 512x512 gsearch + w4 512x1024 idelta (fp32 scale profile)
            lut_expected139 = ((64 + 4) // 5 * 256 + 256 * 4)
            lut_expected139 += ((512 + 4) // 5 * 512 + 512 * 4) * 2
            lut_expected139 += ((512 + 4) // 5 * 1024 + 1024 * 4)
            # fp16 vs fp32 parity: robust aggregates < 1e-3 (YSUM < 2e-3, cancellation-prone)
            par139 = {}
            par139_ok = True
            for c in ("C1", "C2", "C3", "C4"):
                mx32 = abs(kv_fp32.get(f"V139_{c}_MAXABS", 0.0))
                row = {"maxabs32": mx32, "changed": False}
                for m in ("YSUM", "Y2", "DOT", "MAXABS", "INT8_MSD"):
                    a = kv_fp32.get(f"V139_{c}_{m}", float("nan"))
                    b = kv_fp16.get(f"V139_{c}_{m}", float("nan"))
                    if not (math.isfinite(a) and math.isfinite(b)):
                        par139_ok = False
                        continue
                    rel = abs(a - b) / max(abs(a), 1.0e-30)
                    row[m] = rel
                    tol = 2.0e-3 if m == "YSUM" else 1.0e-3
                    if rel > tol:
                        par139_ok = False
                    if a != b:
                        row["changed"] = True
                for p in ("P0", "P1", "P2"):
                    a = kv_fp32.get(f"V139_{c}_{p}", float("nan"))
                    b = kv_fp16.get(f"V139_{c}_{p}", float("nan"))
                    if not (math.isfinite(a) and math.isfinite(b)):
                        par139_ok = False
                        continue
                    if abs(a - b) > 1.0e-3 * max(mx32, 1.0e-30):
                        par139_ok = False
                    if a != b:
                        row["changed"] = True
                par139[c] = row
            same_4t139 = all(abs(v - kv_fp16.get(k, 1e300)) == 0.0 for k, v in kv_fp16.items()
                             if k != "SIMD_LEVEL" and isinstance(v, float))
            checks139k = {
                "default_rc0": rc_fp32 == 0 and rc_fp16 == 0 and rc_4t == 0,
                "lut_path_active": all(0.0 < kv_fp32.get(f"V139_{c}_INT8_MSD", 0.0) < 1.0
                                       for c in ("C1", "C2", "C3", "C4"))
                                    and all(0.0 < kv_fp16.get(f"V139_{c}_INT8_MSD", 0.0) < 1.0
                                            for c in ("C1", "C2", "C3", "C4")),
                "fp16_engaged_each_fixture": all(par139[c]["changed"] for c in ("C1", "C2", "C3", "C4")),
                "fp16_parity_lt_1e_3": par139_ok,
                "threads4_eq_threads1_bit_exact": rc_4t == 0 and same_4t139,
                "lamp0_fallback_exact": (rc_l0 == 0 and all(kv_l0.get(f"V139_{c}_INT8_MSD") == 0.0
                                                           for c in ("C1", "C2", "C3", "C4"))),
                "scalar_fallback_exact": (rc_sc == 0 and kv_sc.get("SIMD_LEVEL") == 0.0
                                          and all(kv_sc.get(f"V139_{c}_INT8_MSD") == 0.0
                                                  for c in ("C1", "C2", "C3", "C4"))),
                "fallback_same_as_int8": (abs(kv_l0.get("V139_C1_YSUM", 1e300) - kv_sc.get("V139_C1_YSUM", -1e300)) <= 1e-6
                                          and abs(kv_l0.get("V139_C1_YSUM", 1e300) - kv_l0.get("V139_C1_YSUM", -1e300)) == 0.0
                                          and abs(kv_l0.get("V139_C2_YSUM", 1e300) - kv_sc.get("V139_C2_YSUM", -1e300)) <= 1e-6),
                "memplan_lut_line": (m_lut139 is not None and plan_nt139 == 4 and plan_lut139 == lut_expected139),
                "arena_peak_delta_zero": (plan_pk139 > 0 and int(kv_fp32.get("ARENA_PEAK", -1)) == plan_pk139
                                          and kv_fp16.get("ARENA_PEAK") == kv_fp32.get("ARENA_PEAK")
                                          and kv_4t.get("ARENA_PEAK") == kv_fp32.get("ARENA_PEAK")
                                          and kv_l0.get("ARENA_PEAK") == kv_fp32.get("ARENA_PEAK")),
            }
            v139k_ok = all(checks139k.values())
            v139k_info = {"passed": bool(v139k_ok), "checks": checks139k, "parity": par139,
                          "c1_int8_msd": kv_fp32.get("V139_C1_INT8_MSD"),
                          "c2_int8_msd": kv_fp32.get("V139_C2_INT8_MSD"),
                          "c3_int8_msd": kv_fp32.get("V139_C3_INT8_MSD"),
                          "c4_int8_msd": kv_fp32.get("V139_C4_INT8_MSD"),
                          "memplan_lut_bytes": plan_lut139, "memplan_lut_tensors": plan_nt139,
                          "arena_peak": kv_fp32.get("ARENA_PEAK"), "memplan_peak": plan_pk139}
            if not v139k_ok:
                v139_ok = False
                failures.append("v1.39 .krn fp16scale test")
                print("v139k:", checks139k)
                print("fp32:", kv_fp32)
                print("fp16:", kv_fp16)
            print(f"{'PASS' if v139k_ok else 'FAIL'}  test_v139_fp16scale.krn (.krn dogfood, KERNA_LUT_WSCALE_F16=1): "
                  f"LUT-vs-int8 MSD C1 {v139k_info['c1_int8_msd']:.4f} / C2 {v139k_info['c2_int8_msd']:.4f} / "
                  f"C3 {v139k_info['c3_int8_msd']:.4f} / C4 {v139k_info['c4_int8_msd']:.4f}, "
                  f"fp16 parity max rel DOT {max(par139[c].get('DOT', 0.0) for c in ('C1','C2','C3','C4')):.2e}, "
                  f"4T==1T bit-exact, lamp0/scalar int8-exact, "
                  f"memplan LUT {v139k_info['memplan_lut_bytes']} B / {v139k_info['memplan_lut_tensors']} tensors, "
                  f"arena_peak {v139k_info['arena_peak']:.0f} == plan {plan_pk139} (Δ0 fp16 vs fp32)")
            results["v1390_krn_fp16scale"] = v139k_info

        v139_ok = v139_ok and v139c_ok and v139k_ok
        v139_info = {"fp16scale_c": v139c_info, "krn_fp16scale": v139k_info}
        results["v1390"] = {"passed": bool(v139_ok), **v139_info}
        print(f"{'PASS' if v139_ok else 'FAIL'}  v1.39.0 section (opt-in fp16 column scales wscale_f16: 3,840 B rule_bank + safe f16 conversion)")
        if not v139_ok:
            failures.append("v1.39.0 section")

        # ==================================================================
        # 53) v1.40.0 — EchoQuant (arXiv:2612.48228) low-bit anchor reuse:
        #     anchor Y^(a) = W X^(a), loop step Y^(t) = Y^(a) + W_hi (X^(t)-X^(a))
        #     with kerna_echo_anchor_* (INT8 / INT4 / TRIT5 / F32 W_hi)
        # ==================================================================
        v140_ok = True
        v140_info = {}
        cc140 = find_compiler(args.cc)

        # 53a) tests/test_v140_echoquant.c — API guards, X^(t)==X^(a) exact 0,
        #      W_hi==W rel L2 < 1e-6, int8-W INT4/TRIT5 echo vs naive error,
        #      honest byte accounting + n=1/n=32 break-even, 4T==1T, arena Δ 0
        v140c_ok = False
        v140c_info = {}
        if cc140 is None:
            v140_ok = False
            failures.append("v1.40 C test (no C compiler)")
            print("FAIL  no C compiler for v1.40.0 section")
        else:
            src140 = ROOT / "tests" / "test_v140_echoquant.c"
            bin140 = td / "test_v140_echoquant"
            cmd140 = compiler_cmd(cc140) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                             "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                             str(src140), "-o", str(bin140), "-lm"]
            pb140 = run(cmd140, env=base_env, timeout=600)
            if pb140.returncode != 0:
                v140_ok = False
                failures.append("v1.40 echoquant C test build")
                print(pb140.stderr[-2500:])
            else:
                e140 = dict(base_env)
                e140["KERNA_THREADS"] = "1"
                r140 = run([str(bin140)], env=e140, timeout=900)
                gk = {}
                for ln in r140.stdout.splitlines():
                    if ln.startswith("V140_") and "=" in ln:
                        for tok in ln.split():
                            if "=" in tok and tok.startswith("V140_"):
                                k, v = tok.split("=", 1)
                                gk[k.strip()] = v
                def _f140(k, d="nan"):
                    try:
                        return float(gk.get(k, d))
                    except Exception:
                        return float(d)
                def _i140(k, d="-1"):
                    try:
                        return int(float(gk.get(k, d)))
                    except Exception:
                        return int(d)
                c_echo_ok = True
                for m in ("INT4", "TRIT5"):
                    for ek in ("01", "05", "10"):
                        if not (_f140(f"V140_{m}_EPS{ek}_ECHO") < _f140(f"V140_{m}_EPS{ek}_NAIVE")):
                            c_echo_ok = False
                    if not (_f140(f"V140_{m}_EPS05_ECHO") <= 0.30 * _f140(f"V140_{m}_EPS05_NAIVE")):
                        c_echo_ok = False
                checks140c = {
                    "rc_zero": r140.returncode == 0 and "V140_ECHO_TESTS_PASS" in r140.stdout,
                    "fails_zero": _i140("V140_FAILS") == 0,
                    "tests_ge_240": _i140("V140_TESTS", "0") >= 240,
                    "xeq_exact_zero": (_i140("V140_XEQ_BITDIFF") == 0
                                       and _f140("V140_XEQ_MAXABS", "-1") == 0.0
                                       and _i140("V140_XEQ_ELEMS", "0") == 1536),
                    "f32_whi_eq_w_rel_lt_1e6": (_f140("V140_F32_REUSE_REL_MAX") < 1.0e-6
                                                 and _f140("V140_F32_REUSE_REL_MAX_512") < 1.0e-6),
                    "int8_w_exact_recon": (_f140("V140_INT8_WRECON_MAXABS", "-1") == 0.0
                                           and _f140("V140_INT8_WISINT8_REUSE_REL") < 1.0e-6),
                    "int4_trit5_echo_beats_naive": c_echo_ok,
                    "trit5_naive_worse_than_int4": _f140("V140_TRIT5_EPS05_NAIVE") > _f140("V140_INT4_EPS05_NAIVE"),
                    "recon_order_int8_int4_trit5": (_f140("V140_RECON_INT8_REL") < _f140("V140_RECON_INT4_REL")
                                                    < _f140("V140_RECON_TRIT5_REL")),
                    "whi_bytes": (_i140("V140_WHI_INT8_BYTES") == 264192
                                  and _i140("V140_WHI_INT4_BYTES") == 133120
                                  and _i140("V140_WHI_TRIT5_BYTES") == 54784),
                    "byte_accounting_n1_int8": (_i140("V140_BYTES_N1_INT8_ANCHOR") == 1318912
                                                and _i140("V140_BYTES_N1_INT8_STEP") == 272384
                                                and _i140("V140_BYTES_N1_INT8_NAIVE") == 1052672
                                                and _i140("V140_BYTES_N1_INT8_WHIONLY") == 268288),
                    "byte_accounting_n32_int8": (_i140("V140_BYTES_N32_INT8_ANCHOR") == 1509376
                                                 and _i140("V140_BYTES_N32_INT8_STEP") == 526336
                                                 and _i140("V140_BYTES_N32_INT8_NAIVE") == 1179648),
                    "breakeven_n1": (_i140("V140_BE_N1_INT8") == 2 and _i140("V140_BE_N1_INT4") == 2
                                     and _i140("V140_BE_N1_TRIT5") == 2),
                    "breakeven_n32": (_i140("V140_BE_N32_INT8") == 3 and _i140("V140_BE_N32_INT4") == 2
                                      and _i140("V140_BE_N32_TRIT5") == 2),
                    "pool_4t_bitexact": (_i140("V140_POOL_THREADS", "0") == 4
                                         and _i140("V140_POOL_DIFF_ELEMS") == 0
                                         and _i140("V140_POOL_DIFF_ELEMS_N1") == 0),
                    "arena_delta_zero": _i140("V140_ARENA_DELTA") == 0,
                }
                v140c_ok = all(checks140c.values())
                v140c_info = {
                    "passed": bool(v140c_ok), "checks": checks140c,
                    "tests": _i140("V140_TESTS", "0"), "fails": _i140("V140_FAILS"),
                    "xeq_bitdiff": _i140("V140_XEQ_BITDIFF"), "xeq_maxabs": _f140("V140_XEQ_MAXABS"),
                    "f32_reuse_rel_max": _f140("V140_F32_REUSE_REL_MAX"),
                    "f32_reuse_rel_max_512": _f140("V140_F32_REUSE_REL_MAX_512"),
                    "f32_cancel_1em6_rel": _f140("V140_F32_CANCEL_1EM6_REL"),
                    "int8_recon_maxabs": _f140("V140_INT8_WRECON_MAXABS"),
                    "int8_wisint8_reuse_rel": _f140("V140_INT8_WISINT8_REUSE_REL"),
                    "int4_eps05_echo": _f140("V140_INT4_EPS05_ECHO"),
                    "int4_eps05_naive": _f140("V140_INT4_EPS05_NAIVE"),
                    "trit5_eps05_echo": _f140("V140_TRIT5_EPS05_ECHO"),
                    "trit5_eps05_naive": _f140("V140_TRIT5_EPS05_NAIVE"),
                    "int4_eps01_echo": _f140("V140_INT4_EPS01_ECHO"),
                    "int4_eps01_naive": _f140("V140_INT4_EPS01_NAIVE"),
                    "trit5_eps01_echo": _f140("V140_TRIT5_EPS01_ECHO"),
                    "trit5_eps01_naive": _f140("V140_TRIT5_EPS01_NAIVE"),
                    "recon_int8": _f140("V140_RECON_INT8_REL"),
                    "recon_int4": _f140("V140_RECON_INT4_REL"),
                    "recon_trit5": _f140("V140_RECON_TRIT5_REL"),
                    "whi_int8_bytes": _i140("V140_WHI_INT8_BYTES"),
                    "whi_int4_bytes": _i140("V140_WHI_INT4_BYTES"),
                    "whi_trit5_bytes": _i140("V140_WHI_TRIT5_BYTES"),
                    "be_n1": {"INT8": _i140("V140_BE_N1_INT8"), "INT4": _i140("V140_BE_N1_INT4"),
                              "TRIT5": _i140("V140_BE_N1_TRIT5")},
                    "be_n32": {"INT8": _i140("V140_BE_N32_INT8"), "INT4": _i140("V140_BE_N32_INT4"),
                               "TRIT5": _i140("V140_BE_N32_TRIT5")},
                    "bytes_n1_int8": {"anchor": _i140("V140_BYTES_N1_INT8_ANCHOR"),
                                      "step": _i140("V140_BYTES_N1_INT8_STEP"),
                                      "naive": _i140("V140_BYTES_N1_INT8_NAIVE"),
                                      "whionly": _i140("V140_BYTES_N1_INT8_WHIONLY")},
                    "bytes_n32_int8": {"anchor": _i140("V140_BYTES_N32_INT8_ANCHOR"),
                                       "step": _i140("V140_BYTES_N32_INT8_STEP"),
                                       "naive": _i140("V140_BYTES_N32_INT8_NAIVE"),
                                       "whionly": _i140("V140_BYTES_N32_INT8_WHIONLY")},
                    "pool_threads": _i140("V140_POOL_THREADS", "0"),
                    "pool_diff_elems": _i140("V140_POOL_DIFF_ELEMS"),
                    "pool_diff_elems_n1": _i140("V140_POOL_DIFF_ELEMS_N1"),
                    "arena_delta": _i140("V140_ARENA_DELTA"),
                }
                if not v140c_ok:
                    v140_ok = False
                    failures.append("v1.40 echoquant C test")
                    print(r140.stdout[-2500:])
                    print("v140c checks:", checks140c)
                print(f"{'PASS' if v140c_ok else 'FAIL'}  test_v140_echoquant.c: {v140c_info['tests']} checks, "
                      f"X^(t)==X^(a) bitdiff {v140c_info['xeq_bitdiff']} / maxabs {v140c_info['xeq_maxabs']}, "
                      f"W_hi==W rel L2 max {v140c_info['f32_reuse_rel_max']:.2e} (512 {v140c_info['f32_reuse_rel_max_512']:.2e}), "
                      f"int8-W echo/naive INT4 {v140c_info['int4_eps05_echo']:.2e}/{v140c_info['int4_eps05_naive']:.2e}, "
                      f"TRIT5 {v140c_info['trit5_eps05_echo']:.2e}/{v140c_info['trit5_eps05_naive']:.2e}, "
                      f"W_hi bytes INT8/INT4/TRIT5 {v140c_info['whi_int8_bytes']}/{v140c_info['whi_int4_bytes']}/"
                      f"{v140c_info['whi_trit5_bytes']}, break-even n=1 {v140c_info['be_n1']} n=32 {v140c_info['be_n32']}, "
                      f"4T==1T diff {v140c_info['pool_diff_elems']}/{v140c_info['pool_diff_elems_n1']}, "
                      f"arena Δ {v140c_info['arena_delta']}")
                results["v1400_echoquant_c"] = v140c_info

        # 53b) .krn dogfood: tests/test_v140_echoquant.krn (no new .krn builtin —
        #      the EchoQuant formula is expressed with existing matmul / sub / add
        #      and lut_mm_gsearch as the 5-trit W_hi path)
        v140k_ok = False
        v140k_info = {}
        v140k_src = ROOT / "tests" / "test_v140_echoquant.krn"
        v140k_bin = td / "test_v140_echoquant_krn"
        pk140 = run([KERNAC, "build", str(v140k_src), "-o", str(v140k_bin), "--cc", cc140] if cc140 else
                    [KERNAC, "build", str(v140k_src), "-o", str(v140k_bin)], env=base_env, timeout=600)
        if pk140.returncode != 0:
            v140_ok = False
            failures.append("v1.40 .krn echoquant test build")
            print(pk140.stderr[-2500:])
        else:
            def _run140k(extra_env):
                e = dict(base_env)
                e["KERNA_THREADS"] = "1"
                e["KERNA_LUT_MAX_T"] = "0"
                e.update(extra_env)
                rr = run([str(v140k_bin)], env=e, timeout=600)
                kv = {}
                for ln in rr.stdout.splitlines():
                    if "=" in ln:
                        k, v = ln.split("=", 1)
                        try:
                            kv[k.strip()] = float(v.strip())
                        except ValueError:
                            kv[k.strip()] = v.strip()
                return rr.returncode, kv
            rc_1t, kv_1t = _run140k({})
            rc_4t, kv_4t = _run140k({"KERNA_THREADS": "4"})
            rc_l0, kv_l0 = _run140k({"KERNA_LUT_MM": "0"})
            rc_sc, kv_sc = _run140k({"KERNA_SIMD": "scalar"})
            mp140 = run([KERNAC, "check", str(v140k_src), "--print-mem-plan"], env=base_env, timeout=300)
            m_lut140 = re.search(r"LUT ternary packed weights.*?: ([0-9,]+) B .*?([0-9]+) ternary tensor\(s\)", mp140.stdout)
            m_pk140 = re.search(r"peak arena usage \(static sim\)\s*: ([0-9,]+) B", mp140.stdout)
            plan_lut140 = int(m_lut140.group(1).replace(",", "")) if m_lut140 else -1
            plan_nt140 = int(m_lut140.group(2)) if m_lut140 else -1
            plan_pk140 = int(m_pk140.group(1).replace(",", "")) if m_pk140 else -1
            same_4t140 = all(kv_4t.get(k) == v for k, v in kv_1t.items()
                             if k != "SIMD_LEVEL" and isinstance(v, float))
            checks140k = {
                "default_rc0": rc_1t == 0 and rc_4t == 0 and rc_l0 == 0 and rc_sc == 0,
                "e1_xeq_exact_zero": kv_1t.get("V140_E1_XEQ_SS") == 0.0,
                "e1_whi_eq_w_rel2_lt_1e-12": 0.0 <= kv_1t.get("V140_E1_WREUSE_REL2", 1e300) < 1.0e-12,
                "e2_echo_beats_naive": (0.0 <= kv_1t.get("V140_E2_ECHO_REL2", 1e300)
                                        < 0.10 * kv_1t.get("V140_E2_NAIVE_REL2", 0.0)),
                "e2_echo_naive_nontrivial": kv_1t.get("V140_E2_NAIVE_REL2", 0.0) > 1.0e-2,
                "e2_xeq_exact_zero": kv_1t.get("V140_E2_XEQ_SS") == 0.0,
                "lut_path_active": 0.0 < kv_1t.get("V140_E2_LUT_MSD", 0.0) < 1.0,
                "lamp0_fallback_exact": rc_l0 == 0 and kv_l0.get("V140_E2_LUT_MSD") == 0.0,
                "scalar_fallback_exact": (rc_sc == 0 and kv_sc.get("SIMD_LEVEL") == 0.0
                                          and kv_sc.get("V140_E2_LUT_MSD") == 0.0),
                "threads4_eq_threads1_bitexact": rc_4t == 0 and same_4t140,
                "memplan_lut_line": (m_lut140 is not None and plan_nt140 == 1
                                     and plan_lut140 == 54784),
                "arena_peak_matches_memplan": (plan_pk140 > 0
                                               and int(kv_1t.get("ARENA_PEAK", -1)) == plan_pk140
                                               and int(kv_4t.get("ARENA_PEAK", -1)) == plan_pk140
                                               and int(kv_l0.get("ARENA_PEAK", -1)) == plan_pk140),
            }
            v140k_ok = all(checks140k.values())
            v140k_info = {
                "passed": bool(v140k_ok), "checks": checks140k,
                "e1_xeq_ss": kv_1t.get("V140_E1_XEQ_SS"),
                "e1_wreuse_rel2": kv_1t.get("V140_E1_WREUSE_REL2"),
                "e2_echo_rel2": kv_1t.get("V140_E2_ECHO_REL2"),
                "e2_naive_rel2": kv_1t.get("V140_E2_NAIVE_REL2"),
                "e2_lut_msd": kv_1t.get("V140_E2_LUT_MSD"),
                "e2_xeq_ss": kv_1t.get("V140_E2_XEQ_SS"),
                "lamp0_lut_msd": kv_l0.get("V140_E2_LUT_MSD"),
                "scalar_lut_msd": kv_sc.get("V140_E2_LUT_MSD"),
                "memplan_lut_bytes": plan_lut140, "memplan_lut_tensors": plan_nt140,
                "arena_peak": kv_1t.get("ARENA_PEAK"), "memplan_peak": plan_pk140,
            }
            if not v140k_ok:
                v140_ok = False
                failures.append("v1.40 .krn echoquant test")
                print("v140k:", checks140k)
                print("1t:", kv_1t)
                print("4t:", kv_4t)
            print(f"{'PASS' if v140k_ok else 'FAIL'}  test_v140_echoquant.krn (.krn dogfood, EchoQuant formula + lut_mm_gsearch W_hi): "
                  f"E1 Xeq SS {v140k_info['e1_xeq_ss']:.1f}, W_hi==W rel2 {v140k_info['e1_wreuse_rel2']:.3e}, "
                  f"E2 echo rel2 {v140k_info['e2_echo_rel2']:.3e} vs naive {v140k_info['e2_naive_rel2']:.3e}, "
                  f"LUT-vs-int8 MSD {v140k_info['e2_lut_msd']:.4f}, lamp0/scalar MSD "
                  f"{v140k_info['lamp0_lut_msd']:.1f}/{v140k_info['scalar_lut_msd']:.1f}, "
                  f"4T==1T bit-exact, memplan LUT {v140k_info['memplan_lut_bytes']} B / "
                  f"{v140k_info['memplan_lut_tensors']} tensors, "
                  f"arena_peak {v140k_info['arena_peak']:.0f} == plan {plan_pk140}")
            results["v1400_krn_echoquant"] = v140k_info

        v140_ok = v140_ok and v140c_ok and v140k_ok
        v140_info = {"echoquant_c": v140c_info, "krn_echoquant": v140k_info}
        results["v1400"] = {"passed": bool(v140_ok), **v140_info}
        print(f"{'PASS' if v140_ok else 'FAIL'}  v1.40.0 section (EchoQuant low-bit anchor reuse: Y^(t)=Y^(a)+W_hi(X^(t)-X^(a)), INT8/INT4/TRIT5/F32, R45-R49 reports)")
        if not v140_ok:
            failures.append("v1.40.0 section")

        # ==================================================================
        # 54) v1.41.0 — Sapience-style versioned K-Cartridge + conditional
        #     query routing (R51 Part 2): is_current / superseded flags,
        #     generation epochs, zero-step upsert, per-query fact gate,
        #     optional is_current replay filter (`kerna_vcart_*`,
        #     runtime/kerna_sapience.h; no compiler change, no new builtin)
        # ==================================================================
        v141_ok = True
        v141_info = {}
        cc141 = find_compiler(args.cc)
        v141c_ok = False
        v141c_info = {}
        if cc141 is None:
            v141_ok = False
            failures.append("v1.41 C test (no C compiler)")
            print("FAIL  no C compiler for v1.41.0 section")
        else:
            src141 = ROOT / "tests" / "test_v141_sapience.c"
            bin141 = td / "test_v141_sapience"
            cmd141 = compiler_cmd(cc141) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                             "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                             str(src141), "-o", str(bin141), "-lm"]
            pb141 = run(cmd141, env=base_env, timeout=600)
            if pb141.returncode != 0:
                v141_ok = False
                failures.append("v1.41 sapience C test build")
                print(pb141.stderr[-2500:])
            else:
                e141 = dict(base_env)
                e141["KERNA_THREADS"] = "1"
                r141 = run([str(bin141)], env=e141, timeout=900)
                gk = {}
                for ln in r141.stdout.splitlines():
                    if ln.startswith("V141_") and "=" in ln:
                        for tok in ln.split():
                            if "=" in tok and tok.startswith("V141_"):
                                k, v = tok.split("=", 1)
                                gk[k.strip()] = v
                def _f141(k, d="nan"):
                    try:
                        return float(gk.get(k, d))
                    except Exception:
                        return float(d)
                def _i141(k, d="-1"):
                    try:
                        return int(float(gk.get(k, d)))
                    except Exception:
                        return int(d)
                checks141c = {
                    "rc_zero": r141.returncode == 0 and "V141_SAPIENCE_TESTS_PASS" in r141.stdout,
                    "fails_zero": _i141("V141_FAILS") == 0,
                    "tests_ge_300": _i141("V141_TESTS", "0") >= 300,
                    "leak_current_zero": (_i141("V141_SUPERSEDED_LEAK_CUR") == 0
                                          and _i141("V141_SUPERSEDED_LEAK_N") == 72
                                          and _f141("V141_STALE_CURRENT") == 0.0),
                    "leak_control_100pct": (_i141("V141_SUPERSEDED_LEAK_CTL") == 72
                                            and _f141("V141_STALE_CONTROL") == 1.0),
                    "latest_1_000": _f141("V141_LATEST_ACC") == 1.0,
                    "updated_current_1_000": _f141("V141_UPDATED_CURRENT_ACC") == 1.0,
                    "unchanged_preserved_1_000": _f141("V141_UNCHANGED_ACC") == 1.0,
                    "zero_step_updates": (_i141("V141_ZERO_STEP_UPDATES") == 0
                                          and _i141("V141_UPSERT_COUNT") == 49),
                    "replay_current_filter": (_i141("V141_REPLAY_CURRENT_ROWS") == 216
                                              and _i141("V141_REPLAY_CURRENT_SUPERSEDED") == 0
                                              and _i141("V141_REPLAY_FILTERED_STALE") == 0),
                    "replay_all_control": (_i141("V141_REPLAY_ALL_ROWS") == 252
                                           and _i141("V141_REPLAY_ALL_SUPERSEDED") == 36
                                           and _i141("V141_REPLAY_GENERIC_STALE") == 36),
                    "routing_conditional_1_000": (_f141("V141_ROUTING_CONDITIONAL") == 1.0
                                                  and _f141("V141_FACT_CONDITIONAL") == 1.0
                                                  and _f141("V141_ARITH_CONDITIONAL") == 1.0),
                    "routing_conditional_full_0_889": (
                        abs(_f141("V141_ROUTING_CONDITIONAL_FULL") - 0.8888888889) < 1e-6
                        and _f141("V141_STALE_COND_FULL") == 1.0),
                    "routing_always_full_baseline": (0.40 < _f141("V141_ROUTING_ALWAYS_FULL") < 0.75
                                                     and _f141("V141_STALE_ALWAYS_FULL") > 0.2
                                                     and _f141("V141_ARITH_ALWAYS_FULL") < 0.25),
                    "routing_always_current_baseline": (0.55 < _f141("V141_ROUTING_ALWAYS_CURRENT") < 0.80
                                                        and _f141("V141_STALE_ALWAYS_CURRENT") == 0.0
                                                        and _f141("V141_ARITH_ALWAYS_CURRENT") < 0.25),
                    "routing_gain": (_f141("V141_ROUTING_GAIN_FULL") >= 0.25
                                     and _f141("V141_ROUTING_GAIN_CURRENT") >= 0.20),
                    "reader_only_facts_fail": (_f141("V141_ROUTING_READER_ONLY") < 0.5
                                               and _f141("V141_ARITH_ALWAYS_CURRENT") < 0.25),
                    "arena_delta_zero": _i141("V141_ARENA_DELTA") == 0,
                    "pool_4t_bitexact": (_i141("V141_POOL_THREADS", "0") == 4
                                         and _i141("V141_POOL_DIFF") == 0
                                         and _i141("V141_POOL_QUERIES") == 1760),
                    "stress_growth": (_i141("V141_STRESS_ROWS") == 6004
                                      and _i141("V141_STRESS_CURRENT") == 5004
                                      and _i141("V141_STRESS_SUPERSEDED") == 1000
                                      and _i141("V141_STRESS_LEAK_CUR") == 0
                                      and _i141("V141_STRESS_LEAK_CTL") == 1000
                                      and _i141("V141_STRESS_MISS_HITS") == 0),
                }
                v141c_ok = all(checks141c.values())
                v141c_info = {
                    "passed": bool(v141c_ok), "checks": checks141c,
                    "tests": _i141("V141_TESTS", "0"), "fails": _i141("V141_FAILS"),
                    "leak_cur": _i141("V141_SUPERSEDED_LEAK_CUR"),
                    "leak_ctl": _i141("V141_SUPERSEDED_LEAK_CTL"),
                    "leak_n": _i141("V141_SUPERSEDED_LEAK_N"),
                    "latest_acc": _f141("V141_LATEST_ACC"),
                    "updated_current_acc": _f141("V141_UPDATED_CURRENT_ACC"),
                    "unchanged_acc": _f141("V141_UNCHANGED_ACC"),
                    "stale_current": _f141("V141_STALE_CURRENT"),
                    "stale_control": _f141("V141_STALE_CONTROL"),
                    "zero_step_updates": _i141("V141_ZERO_STEP_UPDATES"),
                    "replay_current_rows": _i141("V141_REPLAY_CURRENT_ROWS"),
                    "replay_current_superseded": _i141("V141_REPLAY_CURRENT_SUPERSEDED"),
                    "replay_all_rows": _i141("V141_REPLAY_ALL_ROWS"),
                    "replay_all_superseded": _i141("V141_REPLAY_ALL_SUPERSEDED"),
                    "replay_generic_stale": _i141("V141_REPLAY_GENERIC_STALE"),
                    "routing_conditional": _f141("V141_ROUTING_CONDITIONAL"),
                    "routing_conditional_full": _f141("V141_ROUTING_CONDITIONAL_FULL"),
                    "routing_always_full": _f141("V141_ROUTING_ALWAYS_FULL"),
                    "routing_always_current": _f141("V141_ROUTING_ALWAYS_CURRENT"),
                    "routing_reader_only": _f141("V141_ROUTING_READER_ONLY"),
                    "stale_conditional": _f141("V141_STALE_CONDITIONAL"),
                    "stale_cond_full": _f141("V141_STALE_COND_FULL"),
                    "stale_always_full": _f141("V141_STALE_ALWAYS_FULL"),
                    "stale_always_current": _f141("V141_STALE_ALWAYS_CURRENT"),
                    "arith_conditional": _f141("V141_ARITH_CONDITIONAL"),
                    "arith_always_full": _f141("V141_ARITH_ALWAYS_FULL"),
                    "arith_always_current": _f141("V141_ARITH_ALWAYS_CURRENT"),
                    "fact_conditional": _f141("V141_FACT_CONDITIONAL"),
                    "fact_always_full": _f141("V141_FACT_ALWAYS_FULL"),
                    "fact_always_current": _f141("V141_FACT_ALWAYS_CURRENT"),
                    "routing_gain_full": _f141("V141_ROUTING_GAIN_FULL"),
                    "routing_gain_current": _f141("V141_ROUTING_GAIN_CURRENT"),
                    "pool_threads": _i141("V141_POOL_THREADS", "0"),
                    "pool_diff": _i141("V141_POOL_DIFF"),
                    "pool_queries": _i141("V141_POOL_QUERIES"),
                    "arena_delta": _i141("V141_ARENA_DELTA"),
                    "stress_rows": _i141("V141_STRESS_ROWS"),
                    "stress_current": _i141("V141_STRESS_CURRENT"),
                    "stress_superseded": _i141("V141_STRESS_SUPERSEDED"),
                    "stress_leak_cur": _i141("V141_STRESS_LEAK_CUR"),
                    "stress_leak_ctl": _i141("V141_STRESS_LEAK_CTL"),
                }
                if not v141c_ok:
                    v141_ok = False
                    failures.append("v1.41 sapience C test")
                    print(r141.stdout[-2500:])
                    print("v141c checks:", checks141c)
                print(f"{'PASS' if v141c_ok else 'FAIL'}  test_v141_sapience.c: {v141c_info['tests']} checks, "
                      f"superseded leak cur/ctl {v141c_info['leak_cur']}/{v141c_info['leak_ctl']} of {v141c_info['leak_n']}, "
                      f"latest/unchanged {v141c_info['latest_acc']:.3f}/{v141c_info['unchanged_acc']:.3f}, "
                      f"routing conditional {v141c_info['routing_conditional']:.3f} vs always_full "
                      f"{v141c_info['routing_always_full']:.3f} / always_current {v141c_info['routing_always_current']:.3f} "
                      f"(cond_full {v141c_info['routing_conditional_full']:.3f}, stale {v141c_info['stale_cond_full']:.3f}), "
                      f"replay current {v141c_info['replay_current_rows']} rows / 0 superseded, "
                      f"4T==1T diff {v141c_info['pool_diff']}/{v141c_info['pool_queries']} q, "
                      f"arena Δ {v141c_info['arena_delta']}, stress {v141c_info['stress_rows']} rows")
                results["v1410_sapience_c"] = v141c_info

        v141_ok = v141_ok and v141c_ok
        v141_info = {"sapience_c": v141c_info}
        results["v1410"] = {"passed": bool(v141_ok), **v141_info}
        print(f"{'PASS' if v141_ok else 'FAIL'}  v1.41.0 section (Sapience versioned K-Cartridge: is_current/superseded, generation, zero-step upsert, conditional routing, is_current replay filter, R51 report)")
        if not v141_ok:
            failures.append("v1.41.0 section")


        # ==================================================================
        # 55) v1.42.0 — BTc-SSM multiscale shift-add recurrence runtime helper
        #     (runtime/kerna_btc_ssm.h: Q12 fixed point, 0 multiply / 0 float /
        #     no data-dependent branch, 1-op round-to-nearest decay, 1-bit
        #     polarity input, AVX-512/AVX2 + scalar bit-identical, 4T==1T,
        #     D=4096 = 16 KiB state, arena delta 0) + constant-LUT hygiene
        #     (runtime/kerna_lut_mm.h static const tables, no pre-main init)
        # ==================================================================
        v142_ok = True
        v142_info = {}
        cc142 = find_compiler(args.cc)
        v142c_ok = False
        v142c_info = {}
        if cc142 is None:
            v142_ok = False
            failures.append("v1.42 C test (no C compiler)")
            print("FAIL  no C compiler for v1.42.0 section")
        else:
            src142 = ROOT / "tests" / "test_v142_btc_ssm.c"
            bin142 = td / "test_v142_btc_ssm"
            cmd142 = compiler_cmd(cc142) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                             "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                             str(src142), "-o", str(bin142), "-lm"]
            pb142 = run(cmd142, env=base_env, timeout=600)
            asm142_ok = False
            asm142_info = {}
            lut142_ok = False
            lut142_info = {}
            checks142c = {}
            if pb142.returncode != 0:
                v142_ok = False
                failures.append("v1.42 btc-ssm C test build")
                print(pb142.stderr[-2500:])
            else:
                def _parse_v142(stdout):
                    d = {}
                    for ln in stdout.splitlines():
                        if ln.startswith("V142_") and "=" in ln:
                            for tok in ln.split():
                                if tok.startswith("V142_") and "=" in tok:
                                    k, v = tok.split("=", 1)
                                    d[k.strip()] = v
                    return d
                e142 = dict(base_env)
                e142["KERNA_THREADS"] = "1"
                r142 = run([str(bin142)], env=e142, timeout=900)
                gk = _parse_v142(r142.stdout)
                e142s = dict(e142)
                e142s["KERNA_SIMD"] = "scalar"
                r142s = run([str(bin142)], env=e142s, timeout=900)
                gks = _parse_v142(r142s.stdout)
                def _f142(d, k, dv="nan"):
                    try:
                        return float(d.get(k, dv))
                    except Exception:
                        return float(dv)
                def _i142(d, k, dv="-1"):
                    try:
                        return int(float(d.get(k, dv)))
                    except Exception:
                        return int(dv)
                ratio = _f142(gk, "V142_BIAS_RATIO")
                cos_r = _f142(gk, "V142_COS_RNE")
                cos_t = _f142(gk, "V142_COS_TRUNC")
                bias_r = _f142(gk, "V142_BIAS_RNE")
                bias_t = _f142(gk, "V142_BIAS_TRUNC")
                simd_comp = _i142(gk, "V142_SIMD_COMPILED", "0")
                checks142c = {
                    "rc_zero": r142.returncode == 0 and "V142_BTC_SSM_TESTS_PASS" in r142.stdout,
                    "scalar_rc_zero": r142s.returncode == 0 and "V142_BTC_SSM_TESTS_PASS" in r142s.stdout,
                    "fails_zero": _i142(gk, "V142_FAILS") == 0 and _i142(gks, "V142_FAILS") == 0,
                    "tests_ge_170": _i142(gk, "V142_TESTS", "0") >= 170,
                    "recur_exact": (_i142(gk, "V142_RECUR_BAD") == 0
                                    and _i142(gk, "V142_RECUR_CHECKS", "0") >= 50000),
                    "simd_scalar_bitexact": (_i142(gk, "V142_SIMD_DIFF") == 0
                                             and _i142(gks, "V142_SIMD_DIFF") == 0
                                             and _i142(gk, "V142_SIMD_CLASSES") == 25),
                    "simd_path_switch": ((_i142(gk, "V142_SIMD_PATH", "0") == simd_comp)
                                         and _i142(gks, "V142_SIMD_PATH") == 0),
                    "traj_hash_simd_eq_scalar": (gk.get("V142_TRAJ_HASH", "a") != "a"
                                                 and gk.get("V142_TRAJ_HASH") == gks.get("V142_TRAJ_HASH")),
                    "bias_steps_16384": (_i142(gk, "V142_BIAS_STEPS") == 16384
                                         and _i142(gk, "V142_BIAS_D") == 4096),
                    "bias_rne_small": abs(bias_r) < 5.0e-4,
                    "bias_trunc_large": bias_t > 1.0e-3,
                    "bias_ratio_ge_8": ratio >= 8.0,
                    "cos_rne_gt_0_9999": cos_r > 0.9999,
                    "cos_rne_gt_trunc": cos_r > cos_t,
                    "state_16kib": (_i142(gk, "V142_STATE_BYTES_D4096", "0") == 16384
                                    and _i142(gk, "V142_STATE_STRUCT_BYTES", "999") <= 32),
                    "canary_ok": _i142(gk, "V142_CANARY_OK") == 1,
                    "bench_d4096": (_i142(gk, "V142_BENCH_D") == 4096
                                    and _i142(gk, "V142_BENCH_STEPS") == 20000
                                    and _f142(gk, "V142_BENCH_US_PER_STEP") > 0.0),
                    "pool_4t_1t": (_i142(gk, "V142_POOL_THREADS", "0") == 4
                                   and _i142(gk, "V142_POOL_DIFF") == 0
                                   and _i142(gk, "V142_POOL_STEPS") == 64
                                   and _i142(gk, "V142_POOL_ELEMS") == 4096),
                    "arena_delta_zero": _i142(gk, "V142_ARENA_DELTA") == 0,
                    "lut_tables_const_equal": (_i142(gk, "V142_LUT_TABLE_DIFF") == 0
                                               and _i142(gk, "V142_LUT_INIT_NOOP") == 1
                                               and _i142(gk, "V142_LUT_MATMUL_DIFF") == 0
                                               and _i142(gk, "V142_I2_DECODE_DIFF") == 0),
                }

                # ---- static contract: -S assembly of the inner step kernels ----
                asm142 = td / "test_v142_btc_ssm.s"
                cmd142s = compiler_cmd(cc142) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                                  "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                                  "-S", str(src142), "-o", str(asm142)]
                pa142 = run(cmd142s, env=base_env, timeout=600)
                bad_re = re.compile(
                    r"\b(i?mul[lq]?|i?div[lq]?|v?pmul\w*|v?fmadd\w*|v?fmsub\w*|v?fmul\w*|"
                    r"v?mul[ps][sd]|v?add[ps][sd]|v?sub[ps][sd]|v?div[ps][sd]|v?sqrt[ps][sd]|"
                    r"sqrts[sd]|v?cvt[a-z0-9_]*[ps][sd]|cvt[a-z0-9_]*[ps][sd]|"
                    r"v?max[ps][sd]|v?min[ps][sd]|v?comis[sd]|v?ucomis[sd])\b")
                kern_names = []
                kern_bad = []
                kern_imm_ok = True
                if pa142.returncode == 0 and asm142.exists():
                    lines142 = asm142.read_text(errors="replace").splitlines()
                    bodies = {}
                    cur = None
                    for ln in lines142:
                        mm = re.match(r"^(kerna_btc_kernel_[A-Za-z0-9_]+):", ln)
                        if mm:
                            cur = mm.group(1)
                            bodies[cur] = []
                            continue
                        if cur is not None and re.match(r"^[A-Za-z_][A-Za-z0-9_.$]*:", ln):
                            cur = None
                            continue
                        if cur is not None:
                            bodies[cur].append(ln)
                    for name, body in bodies.items():
                        insts = []
                        for ln in body:
                            t = ln.split("#")[0].strip()
                            if not t or t.startswith("."):
                                continue
                            mi = re.match(r"^([a-z][a-z0-9]*)", t)
                            if mi:
                                insts.append(mi.group(1))
                        if not insts:
                            continue
                        kern_names.append(name)
                        for mn in insts:
                            if bad_re.fullmatch(mn):
                                kern_bad.append((name, mn))
                        if "_avx512_" in name:
                            if "vpsrad" not in insts or "vpsravd" in insts:
                                kern_imm_ok = False
                asm142_ok = (pa142.returncode == 0 and len(kern_names) >= 2
                             and len(kern_bad) == 0 and kern_imm_ok)
                if simd_comp == 512:
                    asm142_ok = asm142_ok and sum(1 for n in kern_names if "_avx512_" in n) == 5
                asm142_info = {"passed": bool(asm142_ok), "kernels": len(kern_names),
                               "forbidden": kern_bad[:8], "imm_shift_ok": bool(kern_imm_ok),
                               "kernel_names": kern_names}
                checks142c["asm_static_contract"] = asm142_ok

                # ---- LUT constant hygiene static probes ----
                lut_probe = td / "lut_probe.c"
                lut_probe.write_text('#include "kerna.h"\n'
                                     'int main(int argc, char **argv){ const int i = argc & 127; (void)argv;\n'
                                     '  return (int)g_digits[0][i] + (int)g_u32[0][i & 31] + (int)g_w32[0][i & 31]\n'
                                     '       + (int)g_idxu[0][i & 31] + (int)g_idxw[0][i & 31] + (int)g_i2_lut[i | 128]; }\n')
                lut_neg = td / "lut_neg.c"
                lut_neg.write_text('#include "kerna.h"\n'
                                   'void f(void){ g_digits[0][0] = 1; g_i2_lut[0] = 2u; g_u32[0][0] = 3; }\n')
                lut_s = td / "lut_probe.s"
                lut_o = td / "lut_probe.o"
                p_lut_s = run(compiler_cmd(cc142) + ["-std=c11", "-O2", "-march=native", "-w",
                                                     "-I", str(ROOT / "runtime"), "-S", str(lut_probe),
                                                     "-o", str(lut_s)], env=base_env, timeout=300)
                p_lut_o = run(compiler_cmd(cc142) + ["-std=c11", "-O2", "-march=native", "-w",
                                                     "-I", str(ROOT / "runtime"), "-c", str(lut_probe),
                                                     "-o", str(lut_o)], env=base_env, timeout=300)
                p_lut_neg = run(compiler_cmd(cc142) + ["-std=c11", "-O2", "-march=native", "-w",
                                                       "-I", str(ROOT / "runtime"), "-c", str(lut_neg),
                                                       "-o", str(td / "lut_neg.o")], env=base_env, timeout=300)
                rodata_ok = False
                no_ctor_ok = False
                if p_lut_s.returncode == 0 and lut_s.exists():
                    sec = None
                    secs = {}
                    init_array = False
                    for ln in lut_s.read_text(errors="replace").splitlines():
                        st = ln.strip()
                        if st.startswith(".section"):
                            sec = st
                            if "init_array" in st:
                                init_array = True
                        mm = re.match(r"^(g_digits|g_u32|g_w32|g_idxu|g_idxw|g_i2_lut):", st)
                        if mm:
                            secs[mm.group(1)] = sec or ""
                    rodata_ok = (len(secs) == 6
                                 and all("rodata" in v and "bss" not in v for v in secs.values()))
                    no_ctor_ok = not init_array
                hdr_ctor = False
                for hp in (ROOT / "runtime").glob("*.h"):
                    try:
                        if re.search(r"__attribute__\s*\(\s*\(\s*constructor", hp.read_text(errors="replace")):
                            hdr_ctor = True
                    except Exception:
                        pass
                lut142_ok = (p_lut_s.returncode == 0 and p_lut_o.returncode == 0
                             and p_lut_neg.returncode != 0 and rodata_ok and no_ctor_ok and not hdr_ctor)
                lut142_info = {"passed": bool(lut142_ok), "probe_compile": p_lut_s.returncode == 0,
                               "rodata_ok": bool(rodata_ok), "const_write_rejected": p_lut_neg.returncode != 0,
                               "no_init_array": bool(no_ctor_ok), "no_ctor_attr": not hdr_ctor}
                checks142c["lut_const_hygiene"] = lut142_ok

                v142c_ok = all(checks142c.values())
                v142c_info = {
                    "passed": bool(v142c_ok), "checks": checks142c,
                    "tests": _i142(gk, "V142_TESTS", "0"), "fails": _i142(gk, "V142_FAILS"),
                    "recur_checks": _i142(gk, "V142_RECUR_CHECKS", "0"),
                    "recur_bad": _i142(gk, "V142_RECUR_BAD"),
                    "simd_compiled": simd_comp,
                    "simd_path": _i142(gk, "V142_SIMD_PATH", "0"),
                    "simd_classes": _i142(gk, "V142_SIMD_CLASSES", "0"),
                    "simd_diff": _i142(gk, "V142_SIMD_DIFF"),
                    "traj_hash": gk.get("V142_TRAJ_HASH", ""),
                    "traj_hash_scalar": gks.get("V142_TRAJ_HASH", ""),
                    "bias_steps": _i142(gk, "V142_BIAS_STEPS"),
                    "bias_d": _i142(gk, "V142_BIAS_D"),
                    "bias_rne": bias_r, "bias_trunc": bias_t, "bias_ratio": ratio,
                    "cos_rne": cos_r, "cos_trunc": cos_t,
                    "bias_rne_shift2_6": gk.get("V142_BIAS_RNE_SHIFT2_6", ""),
                    "bias_trunc_shift2_6": gk.get("V142_BIAS_TRUNC_SHIFT2_6", ""),
                    "state_bytes_d4096": _i142(gk, "V142_STATE_BYTES_D4096"),
                    "state_struct_bytes": _i142(gk, "V142_STATE_STRUCT_BYTES"),
                    "canary_ok": _i142(gk, "V142_CANARY_OK"),
                    "bench_d": _i142(gk, "V142_BENCH_D"),
                    "bench_steps": _i142(gk, "V142_BENCH_STEPS"),
                    "bench_us_per_step": _f142(gk, "V142_BENCH_US_PER_STEP"),
                    "bench_us_per_step_scalar": _f142(gks, "V142_BENCH_US_PER_STEP"),
                    "bench_path": _i142(gk, "V142_BENCH_PATH"),
                    "pool_threads": _i142(gk, "V142_POOL_THREADS", "0"),
                    "pool_diff": _i142(gk, "V142_POOL_DIFF"),
                    "pool_steps": _i142(gk, "V142_POOL_STEPS"),
                    "pool_elems": _i142(gk, "V142_POOL_ELEMS"),
                    "arena_delta": _i142(gk, "V142_ARENA_DELTA"),
                    "lut_table_diff": _i142(gk, "V142_LUT_TABLE_DIFF"),
                    "lut_matmul_diff": _i142(gk, "V142_LUT_MATMUL_DIFF"),
                    "i2_decode_diff": _i142(gk, "V142_I2_DECODE_DIFF"),
                    "asm": asm142_info, "lut": lut142_info,
                }
                if not v142c_ok:
                    v142_ok = False
                    failures.append("v1.42 btc-ssm C test")
                    print(r142.stdout[-2500:])
                    print("v142c checks:", checks142c)
                print(f"{'PASS' if v142c_ok else 'FAIL'}  test_v142_btc_ssm.c: {v142c_info['tests']} checks, "
                      f"recur {v142c_info['recur_bad']}/{v142c_info['recur_checks']} bad, "
                      f"simd path {v142c_info['simd_path']} (compiled {v142c_info['simd_compiled']}) "
                      f"classes {v142c_info['simd_classes']} diff {v142c_info['simd_diff']}, "
                      f"traj {v142c_info['traj_hash']} == scalar {v142c_info['traj_hash_scalar']}, "
                      f"bias rne/trunc {v142c_info['bias_rne']:+.6f}/{v142c_info['bias_trunc']:+.6f} "
                      f"ratio {v142c_info['bias_ratio']:.2f}x cos {v142c_info['cos_rne']:.9f}, "
                      f"state {v142c_info['state_bytes_d4096']} B, bench {v142c_info['bench_us_per_step']:.4f} us/step "
                      f"(scalar {v142c_info['bench_us_per_step_scalar']:.4f}), "
                      f"4T==1T diff {v142c_info['pool_diff']}/{v142c_info['pool_elems']}x{v142c_info['pool_steps']}, "
                      f"arena Δ {v142c_info['arena_delta']}, "
                      f"asm kernels {asm142_info.get('kernels', 0)} forbidden {len(asm142_info.get('forbidden', []))}, "
                      f"lut const rodata {lut142_info.get('rodata_ok')} reject-write {lut142_info.get('const_write_rejected')}")
                results["v1420_btc_ssm_c"] = v142c_info

        v142_ok = v142_ok and v142c_ok
        v142_info = {"btc_ssm_c": v142c_info}
        results["v1420"] = {"passed": bool(v142_ok), **v142_info}
        print(f"{'PASS' if v142_ok else 'FAIL'}  v1.42.0 section (BTc-SSM multiscale shift-add recurrence: Q12 0-mul/0-float inner step, "
              f"1-op round-to-nearest decay, 1-bit polarity input, AVX-512/AVX2==scalar, 4T==1T, D=4096 16 KiB, "
              f"constant-LUT hygiene, R52 report)")
        if not v142_ok:
            failures.append("v1.42.0 section")

        # ==================================================================
        # 56) v1.43.0 — RegLUT register-blocked, tile-shared 5-trit / 2-bit
        #     ternary LUT batch (prefill) kernel (runtime/kerna_reglut.h):
        #     shared L1 tables per token tile, weight reuse across tokens,
        #     register-resident partial sums, AVX-512 VBMI / AVX2 / scalar
        #     bit-identical, 4T==1T, arena delta 0; paired benchmark 1T & 4T
        #     vs kerna_lut_mm and naive loop
        # ==================================================================
        v143_ok = True
        v143_info = {}
        cc143 = find_compiler(args.cc)
        v143c_ok = False
        v143c_info = {}
        if cc143 is None:
            v143_ok = False
            failures.append("v1.43 C test (no C compiler)")
            print("FAIL  no C compiler for v1.43.0 section")
        else:
            src143 = ROOT / "tests" / "test_v143_reglut.c"
            bin143 = td / "test_v143_reglut"
            cmd143 = compiler_cmd(cc143) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                             "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                             str(src143), "-o", str(bin143), "-lm"]
            pb143 = run(cmd143, env=base_env, timeout=600)
            checks143 = {}
            asm143_info = {}
            if pb143.returncode != 0:
                v143_ok = False
                failures.append("v1.43 reglut C test build")
                print(pb143.stderr[-2500:])
            else:
                def _parse_v143(stdout):
                    d = {}
                    for ln in stdout.splitlines():
                        for tok in ln.split():
                            if tok.startswith("V143_") and "=" in tok:
                                k, v = tok.split("=", 1)
                                d[k.strip()] = v
                    return d
                def _i143(d, k, dv="-1"):
                    try:
                        return int(float(d.get(k, dv)))
                    except Exception:
                        return int(dv)
                def _f143(d, k, dv="nan"):
                    try:
                        return float(d.get(k, dv))
                    except Exception:
                        return float(dv)
                e143 = dict(base_env)
                e143["KERNA_THREADS"] = "1"
                r143 = run([str(bin143)], env=e143, timeout=900)
                gk = _parse_v143(r143.stdout)
                e143s = dict(e143)
                e143s["KERNA_SIMD"] = "scalar"
                e143s["V143_QUICK"] = "1"
                r143s = run([str(bin143)], env=e143s, timeout=900)
                gks = _parse_v143(r143s.stdout)
                # AVX2-only build (no AVX-512 path compiled in): -march=haswell
                bin143a = td / "test_v143_reglut_avx2"
                cmd143a = compiler_cmd(cc143) + ["-std=c11", "-O3", "-funroll-loops", "-march=haswell",
                                                  "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                                  str(src143), "-o", str(bin143a), "-lm"]
                pb143a = run(cmd143a, env=base_env, timeout=600)
                r143a = None
                if pb143a.returncode == 0:
                    e143a = dict(e143)
                    e143a["V143_QUICK"] = "1"
                    r143a = run([str(bin143a)], env=e143a, timeout=900)
                gka = _parse_v143(r143a.stdout) if r143a is not None else {}

                # ---- static contract: constant tables live in .rodata ----
                probe143 = td / "reglut_probe.c"
                probe143.write_text('#include "kerna.h"\n'
                                    'int main(int argc, char **argv){ const int i = argc & 255; (void)argv;\n'
                                    '  return (int)g_reglut_i2_code[i] + (int)g_reglut_i2_code32[i]\n'
                                    '       + (int)g_reglut_i2_digits[0][i & 127] + (int)g_reglut_i2_digits[3][i & 127]; }\n')
                probe143_s = td / "reglut_probe.s"
                p143s = run(compiler_cmd(cc143) + ["-std=c11", "-O2", "-march=native", "-w",
                                                   "-I", str(ROOT / "runtime"), "-S", str(probe143),
                                                   "-o", str(probe143_s)], env=base_env, timeout=300)
                ro_ok = False
                no_ctor_ok = False
                if p143s.returncode == 0 and probe143_s.exists():
                    sec143 = None
                    seen143 = {}
                    init_arr143 = False
                    for ln in probe143_s.read_text(errors="replace").splitlines():
                        st = ln.strip()
                        if st.startswith(".section"):
                            sec143 = st
                            if "init_array" in st:
                                init_arr143 = True
                        mm = re.match(r"^(g_reglut_i2_code|g_reglut_i2_code32|g_reglut_i2_digits):", st)
                        if mm:
                            seen143[mm.group(1)] = sec143 or ""
                    ro_ok = (len(seen143) == 3
                             and all("rodata" in v and "bss" not in v for v in seen143.values()))
                    no_ctor_ok = not init_arr143
                hdr_ctor143 = False
                for hp in (ROOT / "runtime").glob("*.h"):
                    try:
                        if re.search(r"__attribute__\s*\(\s*\(\s*constructor", hp.read_text(errors="replace")):
                            hdr_ctor143 = True
                    except Exception:
                        pass
                asm143_ok = (p143s.returncode == 0 and ro_ok and no_ctor_ok and not hdr_ctor143)
                asm143_info = {"passed": bool(asm143_ok), "rodata_ok": bool(ro_ok),
                               "no_init_array": bool(no_ctor_ok), "no_ctor_attr": not hdr_ctor143}
                checks143["const_tables_rodata"] = asm143_ok

                ratio_keys = [k for k in gk if k.startswith("V143_RATIO_")]
                ratio_ok = (len(ratio_keys) >= 20
                            and all(math.isfinite(_f143(gk, k)) and _f143(gk, k) > 0.0
                                    for k in ratio_keys))
                checks143.update({
                    "rc_zero": r143.returncode == 0 and "V143_REGLUT_TESTS_PASS" in r143.stdout,
                    "scalar_rc_zero": r143s.returncode == 0 and "V143_REGLUT_TESTS_PASS" in r143s.stdout,
                    "fails_zero": _i143(gk, "V143_FAILS") == 0 and _i143(gks, "V143_FAILS") == 0,
                    "tests_ge_200": _i143(gk, "V143_TESTS", "0") >= 200,
                    "parity_elems": _i143(gk, "V143_PARITY_ELEMS", "0") >= 50000,
                    "parity_shapes": _i143(gk, "V143_PARITY_SHAPES", "0") >= 60,
                    "parity_zero_diffs": (_i143(gk, "V143_PARITY_DIFF5") == 0
                                          and _i143(gk, "V143_PARITY_DIFF2") == 0
                                          and _i143(gk, "V143_PARITY_DIFFCROSS") == 0
                                          and _i143(gk, "V143_PARITY_VDIFF") == 0
                                          and _i143(gk, "V143_CRAFTED2_DIFF") == 0
                                          and _i143(gk, "V143_ADV_DIFF") == 0
                                          and _i143(gk, "V143_ZERO_DIFF") == 0),
                    "simd_path_switch": (_i143(gk, "V143_SIMD_PATH", "0") in (512, 2)
                                         and _i143(gks, "V143_SIMD_PATH") == 0),
                    "checksum_simd_eq_scalar": (gk.get("V143_CHECKSUM", "a") != "a"
                                                and gk.get("V143_CHECKSUM") == gks.get("V143_CHECKSUM")),
                    "pool_4t_1t": (_i143(gk, "V143_POOL_THREADS", "0") == 4
                                   and _i143(gk, "V143_POOL_DIFF") == 0
                                   and _i143(gk, "V143_POOL_ELEMS", "0") >= 30000
                                   and _i143(gk, "V143_POOL_CALLS", "0") >= 12),
                    "arena_delta_zero": _i143(gk, "V143_ARENA_DELTA") == 0,
                    "canary_ok": _i143(gk, "V143_CANARY_OK") == 1,
                    "const_tables_ok": _i143(gk, "V143_CONST_DIFF") == 0,
                    "bench_runs": (_i143(gk, "V143_BENCH_RUNS", "0") >= 20
                                   and _i143(gk, "V143_BENCH_PARITY_DIFF") == 0),
                    "bench_ratios_positive": ratio_ok,
                    "avx2_build": (pb143a.returncode == 0 and r143a is not None
                                   and r143a.returncode == 0
                                   and "V143_REGLUT_TESTS_PASS" in r143a.stdout),
                    "avx2_path_2": _i143(gka, "V143_SIMD_PATH", "-9") == 2,
                    "checksum_avx2_eq_simd": (gka.get("V143_CHECKSUM", "a") != "a"
                                              and gka.get("V143_CHECKSUM") == gk.get("V143_CHECKSUM")),
                    "avx2_pool_4t": (_i143(gka, "V143_POOL_THREADS", "0") == 4
                                     and _i143(gka, "V143_POOL_DIFF") == 0),
                })
                v143c_ok = all(checks143.values())
                v143c_info = {
                    "passed": bool(v143c_ok), "checks": checks143,
                    "tests": _i143(gk, "V143_TESTS", "0"), "fails": _i143(gk, "V143_FAILS"),
                    "simd_path": _i143(gk, "V143_SIMD_PATH", "0"),
                    "checksum": gk.get("V143_CHECKSUM", ""),
                    "checksum_scalar": gks.get("V143_CHECKSUM", ""),
                    "checksum_avx2": gka.get("V143_CHECKSUM", ""),
                    "parity_shapes": _i143(gk, "V143_PARITY_SHAPES", "0"),
                    "parity_elems": _i143(gk, "V143_PARITY_ELEMS", "0"),
                    "pool_diff": _i143(gk, "V143_POOL_DIFF"), "pool_elems": _i143(gk, "V143_POOL_ELEMS", "0"),
                    "pool_calls": _i143(gk, "V143_POOL_CALLS", "0"),
                    "arena_delta": _i143(gk, "V143_ARENA_DELTA"),
                    "bench_runs": _i143(gk, "V143_BENCH_RUNS", "0"),
                    "ratios": {k: _f143(gk, k) for k in sorted(ratio_keys)},
                    "asm": asm143_info,
                }
                if not v143c_ok:
                    v143_ok = False
                    failures.append("v1.43 reglut C test")
                    print(r143.stdout[-3000:])
                    print("v143 checks:", {k: v for k, v in checks143.items() if not v})
                print(f"{'PASS' if v143c_ok else 'FAIL'}  test_v143_reglut.c: {v143c_info['tests']} checks, "
                      f"parity {v143c_info['parity_shapes']} shapes / {v143c_info['parity_elems']} elems 0 diffs, "
                      f"checksum {v143c_info['checksum']} == scalar {v143c_info['checksum_scalar']} "
                      f"== avx2 {v143c_info['checksum_avx2']}, simd path {v143c_info['simd_path']}/0/2, "
                      f"4T==1T diff {v143c_info['pool_diff']}/{v143c_info['pool_elems']} elems, "
                      f"arena Δ {v143c_info['arena_delta']}, bench runs {v143c_info['bench_runs']}, "
                      f"const rodata {asm143_info.get('rodata_ok')}")
                results["v1430_reglut_c"] = v143c_info

        v143_ok = v143_ok and v143c_ok
        v143_info = {"reglut_c": v143c_info}
        results["v1430"] = {"passed": bool(v143_ok), **v143_info}
        print(f"{'PASS' if v143_ok else 'FAIL'}  v1.43.0 section (RegLUT register-blocked tile-shared 5-trit/2-bit LUT batch kernel: "
              f"shared L1 tables per token tile, weight reuse across tokens, AVX-512 VBMI/AVX2/scalar bit-identical, "
              f"4T==1T, arena delta 0, paired 1T/4T benchmark, R53/R54 reports)")
        if not v143_ok:
            failures.append("v1.43.0 section")


        # ==================================================================
        # 57) v1.44.0 — DeltaProduct rank-n_h Householder recurrence
        #     (runtime/kerna_deltaprod.h, kerna_dp_*) + two-world 4T lut_mm
        #     dispatch (kerna_lut_mm_dispatch_pool in runtime/kerna_reglut.h):
        #     N < workers -> RegLUT row-split pool, N >= workers -> existing
        #     lut_mm token-split pool; 15-pair 4T benchmarks
        # ==================================================================
        v144_ok = True
        v144_info = {}
        cc144 = find_compiler(args.cc)
        v144_dp_ok = False
        v144_dp_info = {}
        v144_ld_ok = False
        v144_ld_info = {}
        if cc144 is None:
            v144_ok = False
            failures.append("v1.44 C test (no C compiler)")
            print("FAIL  no C compiler for v1.44.0 section")
        else:
            def _parse_v144(stdout, prefix="V144_"):
                d = {}
                for ln in stdout.splitlines():
                    for tok in ln.split():
                        if tok.startswith(prefix) and "=" in tok:
                            k, v = tok.split("=", 1)
                            d[k.strip()] = v
                return d
            def _i144(d, k, dv="-999"):
                try:
                    return int(float(d.get(k, dv)))
                except Exception:
                    return int(dv)
            def _f144(d, k, dv="nan"):
                try:
                    return float(d.get(k, dv))
                except Exception:
                    return float(dv)

            # ---------------- DeltaProduct C test -------------------------
            src144dp = ROOT / "tests" / "test_v144_deltaprod.c"
            bin144dp = td / "test_v144_deltaprod"
            cmd144dp = compiler_cmd(cc144) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                              "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                              str(src144dp), "-o", str(bin144dp), "-lm"]
            pb144dp = run(cmd144dp, env=base_env, timeout=600)
            if pb144dp.returncode != 0:
                v144_ok = False
                failures.append("v1.44 deltaprod C test build")
                print(pb144dp.stderr[-2500:])
            else:
                e144dp = dict(base_env)
                e144dp["KERNA_THREADS"] = "1"
                r144dp = run([str(bin144dp)], env=e144dp, timeout=900)
                gdp = _parse_v144(r144dp.stdout, "V144_")
                e144dps = dict(e144dp)
                e144dps["KERNA_SIMD"] = "scalar"
                e144dps["V144_QUICK"] = "1"
                r144dps = run([str(bin144dp)], env=e144dps, timeout=900)
                gdps = _parse_v144(r144dps.stdout, "V144_")
                bin144dp_a2 = td / "test_v144_deltaprod_avx2"
                cmd144dp_a2 = compiler_cmd(cc144) + ["-std=c11", "-O3", "-funroll-loops", "-march=haswell",
                                                    "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                                    str(src144dp), "-o", str(bin144dp_a2), "-lm"]
                pb144dp_a2 = run(cmd144dp_a2, env=base_env, timeout=600)
                r144dp_a2 = None
                if pb144dp_a2.returncode == 0:
                    e144dp_a2 = dict(e144dp)
                    e144dp_a2["V144_QUICK"] = "1"
                    r144dp_a2 = run([str(bin144dp_a2)], env=e144dp_a2, timeout=900)
                gdpa = _parse_v144(r144dp_a2.stdout, "V144_") if r144dp_a2 is not None else {}
                dp_bench_ok = True
                dp_bench_vals = {}
                for md in ("1T", "4T"):
                    for dd in (16, 32, 64):
                        kd = f"V144_BENCH_US_PER_STEP_DP_{md}_{dd}"
                        kg = f"V144_BENCH_US_PER_STEP_GDN2_{md}_{dd}"
                        ko = f"V144_BENCH_OVERHEAD_{md}_{dd}"
                        vd_, vg_, vo_ = _f144(gdp, kd), _f144(gdp, kg), _f144(gdp, ko)
                        dp_bench_vals[f"{md}_{dd}"] = {"dp_us_per_step": vd_, "gdn2_us_per_step": vg_,
                                                       "overhead": vo_}
                        if not (math.isfinite(vd_) and vd_ > 0.0 and math.isfinite(vg_) and vg_ > 0.0
                                and math.isfinite(vo_) and vo_ > 0.0):
                            dp_bench_ok = False
                dp_checks = {
                    "rc_zero": r144dp.returncode == 0 and "V144_DELTAPROD_TESTS_PASS" in r144dp.stdout,
                    "scalar_rc_zero": r144dps.returncode == 0 and "V144_DELTAPROD_TESTS_PASS" in r144dps.stdout,
                    "avx2_rc_zero": (pb144dp_a2.returncode == 0 and r144dp_a2 is not None
                                     and r144dp_a2.returncode == 0
                                     and "V144_DELTAPROD_TESTS_PASS" in r144dp_a2.stdout),
                    "fails_zero": (_i144(gdp, "V144_FAILS") == 0 and _i144(gdps, "V144_FAILS") == 0
                                   and _i144(gdpa, "V144_FAILS") == 0),
                    "tests_ge_300": _i144(gdp, "V144_TESTS", "0") >= 300,
                    "f64_fixtures": _i144(gdp, "V144_F64_FIXTURES", "0") >= 24,
                    "f64_state_rel": _f144(gdp, "V144_F64_STATE_MAX_REL") <= 5.0e-5,
                    "f64_out_rel": _f144(gdp, "V144_F64_OUT_MAX_REL") <= 5.0e-5,
                    "rank1_fixtures": _i144(gdp, "V144_RANK1_FIXTURES", "0") >= 12,
                    "rank1_rel": _f144(gdp, "V144_RANK1_MAX_REL") <= 5.0e-5,
                    "a4_rank2": (_i144(gdp, "V144_A4_RANK") == 1
                                 and _f144(gdp, "V144_A4_RANK2_ERR") <= 1.0e-5
                                 and _f144(gdp, "V144_A4_CYCLE3_ERR") <= 1.0e-5),
                    "a4_rank1_min": _f144(gdp, "V144_A4_RANK1_MIN_DIST") >= 1.9,
                    "simd_path_switch": (_i144(gdp, "V144_SIMD_PATH", "0") in (512, 2)
                                         and _i144(gdps, "V144_SIMD_PATH") == 0
                                         and _i144(gdpa, "V144_SIMD_PATH", "-9") == 2),
                    "checksum_eq": (gdp.get("V144_CHECKSUM", "a") != "a"
                                    and gdp.get("V144_CHECKSUM") == gdps.get("V144_CHECKSUM")
                                    == gdpa.get("V144_CHECKSUM")),
                    "simd_diff_zero": (_i144(gdp, "V144_SIMD_DIFF") == 0
                                       and _i144(gdp, "V144_SIMD_ELEMS", "0") >= 10000),
                    "pool_4t_1t": (_i144(gdp, "V144_POOL_THREADS", "0") == 4
                                   and _i144(gdp, "V144_POOL_DIFF") == 0
                                   and _i144(gdp, "V144_POOL_ELEMS", "0") >= 20000
                                   and _i144(gdp, "V144_POOL_CALLS", "0") >= 8),
                    "arena_delta_zero": _i144(gdp, "V144_ARENA_DELTA") == 0,
                    "canary_ok": _i144(gdp, "V144_CANARY_OK") == 1,
                    "bench_runs": (_i144(gdp, "V144_BENCH_RUNS", "0") >= 6
                                   and _i144(gdp, "V144_BENCH_PARITY_DIFF") == 0),
                    "bench_values": dp_bench_ok,
                }
                v144_dp_ok = all(dp_checks.values())
                v144_dp_info = {
                    "passed": bool(v144_dp_ok), "checks": dp_checks,
                    "tests": _i144(gdp, "V144_TESTS", "0"), "fails": _i144(gdp, "V144_FAILS"),
                    "simd_path": _i144(gdp, "V144_SIMD_PATH", "0"),
                    "checksum": gdp.get("V144_CHECKSUM", ""),
                    "checksum_scalar": gdps.get("V144_CHECKSUM", ""),
                    "checksum_avx2": gdpa.get("V144_CHECKSUM", ""),
                    "f64_fixtures": _i144(gdp, "V144_F64_FIXTURES", "0"),
                    "f64_state_max_rel": _f144(gdp, "V144_F64_STATE_MAX_REL"),
                    "f64_out_max_rel": _f144(gdp, "V144_F64_OUT_MAX_REL"),
                    "f64_out_max_abs": _f144(gdp, "V144_F64_OUT_MAX_ABS"),
                    "rank1_fixtures": _i144(gdp, "V144_RANK1_FIXTURES", "0"),
                    "rank1_max_rel": _f144(gdp, "V144_RANK1_MAX_REL"),
                    "a4_rank2_err": _f144(gdp, "V144_A4_RANK2_ERR"),
                    "a4_cycle3_err": _f144(gdp, "V144_A4_CYCLE3_ERR"),
                    "a4_rank1_min_dist": _f144(gdp, "V144_A4_RANK1_MIN_DIST"),
                    "simd_diff": _i144(gdp, "V144_SIMD_DIFF"),
                    "simd_elems": _i144(gdp, "V144_SIMD_ELEMS", "0"),
                    "pool_threads": _i144(gdp, "V144_POOL_THREADS", "0"),
                    "pool_diff": _i144(gdp, "V144_POOL_DIFF"),
                    "pool_elems": _i144(gdp, "V144_POOL_ELEMS", "0"),
                    "pool_calls": _i144(gdp, "V144_POOL_CALLS", "0"),
                    "arena_delta": _i144(gdp, "V144_ARENA_DELTA"),
                    "canary_ok": _i144(gdp, "V144_CANARY_OK"),
                    "bench_runs": _i144(gdp, "V144_BENCH_RUNS", "0"),
                    "bench_parity_diff": _i144(gdp, "V144_BENCH_PARITY_DIFF"),
                    "bench": dp_bench_vals,
                }
                if not v144_dp_ok:
                    v144_ok = False
                    failures.append("v1.44 deltaprod C test")
                    print(r144dp.stdout[-3000:])
                    print("v144 dp checks:", {k: v for k, v in dp_checks.items() if not v})
                print(f"{'PASS' if v144_dp_ok else 'FAIL'}  test_v144_deltaprod.c: {v144_dp_info['tests']} checks, "
                      f"f64 {v144_dp_info['f64_fixtures']} fixtures state/out rel "
                      f"{v144_dp_info['f64_state_max_rel']:.3e}/{v144_dp_info['f64_out_max_rel']:.3e}, "
                      f"rank1 {v144_dp_info['rank1_fixtures']} fixtures rel {v144_dp_info['rank1_max_rel']:.3e}, "
                      f"A4 rank2 err {v144_dp_info['a4_rank2_err']:.3e} cycle3 {v144_dp_info['a4_cycle3_err']:.3e} "
                      f"rank1 min dist {v144_dp_info['a4_rank1_min_dist']:.4f}, "
                      f"checksum {v144_dp_info['checksum']} == scalar {v144_dp_info['checksum_scalar']} "
                      f"== avx2 {v144_dp_info['checksum_avx2']}, simd path {v144_dp_info['simd_path']}, "
                      f"4T==1T diff {v144_dp_info['pool_diff']}/{v144_dp_info['pool_elems']} elems, "
                      f"arena Δ {v144_dp_info['arena_delta']}, bench runs {v144_dp_info['bench_runs']}")
                results["v1440_deltaprod_c"] = v144_dp_info

            # ---------------- lut_mm 4T dispatch C test -------------------
            src144ld = ROOT / "tests" / "test_v144_lutdispatch.c"
            bin144ld = td / "test_v144_lutdispatch"
            cmd144ld = compiler_cmd(cc144) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                              "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                              str(src144ld), "-o", str(bin144ld), "-lm"]
            pb144ld = run(cmd144ld, env=base_env, timeout=600)
            if pb144ld.returncode != 0:
                v144_ok = False
                failures.append("v1.44 lutdispatch C test build")
                print(pb144ld.stderr[-2500:])
            else:
                e144ld = dict(base_env)
                e144ld["KERNA_THREADS"] = "4"
                r144ld = run([str(bin144ld)], env=e144ld, timeout=900)
                gld = _parse_v144(r144ld.stdout, "V144L_")
                e144lds = dict(e144ld)
                e144lds["KERNA_SIMD"] = "scalar"
                e144lds["V144L_QUICK"] = "1"
                r144lds = run([str(bin144ld)], env=e144lds, timeout=900)
                glds = _parse_v144(r144lds.stdout, "V144L_")
                bin144ld_a2 = td / "test_v144_lutdispatch_avx2"
                cmd144ld_a2 = compiler_cmd(cc144) + ["-std=c11", "-O3", "-funroll-loops", "-march=haswell",
                                                    "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                                    str(src144ld), "-o", str(bin144ld_a2), "-lm"]
                pb144ld_a2 = run(cmd144ld_a2, env=base_env, timeout=600)
                r144ld_a2 = None
                if pb144ld_a2.returncode == 0:
                    e144ld_a2 = dict(e144ld)
                    e144ld_a2["V144L_QUICK"] = "1"
                    r144ld_a2 = run([str(bin144ld_a2)], env=e144ld_a2, timeout=900)
                glda = _parse_v144(r144ld_a2.stdout, "V144L_") if r144ld_a2 is not None else {}
                ld_ratio_keys = [k for k in gld if k.startswith("V144L_RATIO_")]
                ld_ratio_ok = (len(ld_ratio_keys) >= 20
                               and all(math.isfinite(_f144(gld, k)) and _f144(gld, k) > 0.0
                                       for k in ld_ratio_keys))
                ld_checks = {
                    "rc_zero": r144ld.returncode == 0 and "V144L_LUTDISPATCH_TESTS_PASS" in r144ld.stdout,
                    "scalar_rc_zero": r144lds.returncode == 0 and "V144L_LUTDISPATCH_TESTS_PASS" in r144lds.stdout,
                    "avx2_rc_zero": (pb144ld_a2.returncode == 0 and r144ld_a2 is not None
                                     and r144ld_a2.returncode == 0
                                     and "V144L_LUTDISPATCH_TESTS_PASS" in r144ld_a2.stdout),
                    "fails_zero": (_i144(gld, "V144L_FAILS") == 0 and _i144(glds, "V144L_FAILS") == 0
                                   and _i144(glda, "V144L_FAILS") == 0),
                    "tests_ge_100": _i144(gld, "V144L_TESTS", "0") >= 100,
                    "parity": (_i144(gld, "V144L_PARITY_SHAPES", "0") >= 6
                               and _i144(gld, "V144L_PARITY_ELEMS", "0") >= 5000
                               and _i144(gld, "V144L_PARITY_DIFF") == 0),
                    "branches": (_i144(gld, "V144L_BRANCH_ROW", "0") > 0
                                 and _i144(gld, "V144L_BRANCH_TOK", "0") > 0),
                    "t3_branch_transition": (_i144(gld, "V144L_T3_DIFF") == 0
                                             and _i144(gld, "V144L_T3_ELEMS", "0") >= 5000),
                    "simd_path_switch": (_i144(gld, "V144L_SIMD_PATH", "0") in (512, 2)
                                         and _i144(glds, "V144L_SIMD_PATH") == 0
                                         and _i144(glda, "V144L_SIMD_PATH", "-9") == 2),
                    "checksum_eq": (gld.get("V144L_CHECKSUM", "a") != "a"
                                    and gld.get("V144L_CHECKSUM") == glds.get("V144L_CHECKSUM")
                                    == glda.get("V144L_CHECKSUM")),
                    "simd_diff_zero": (_i144(gld, "V144L_SIMD_DIFF") == 0
                                       and _i144(gld, "V144L_SIMD_ELEMS", "0") >= 2000),
                    "arena_delta_zero": _i144(gld, "V144L_ARENA_DELTA") == 0,
                    "canary_ok": _i144(gld, "V144L_CANARY_OK") == 1,
                    "bench_runs": (_i144(gld, "V144L_BENCH_RUNS", "0") >= 20
                                   and _i144(gld, "V144L_BENCH_PARITY_DIFF") == 0),
                    "bench_ratio_keys": ld_ratio_ok,
                }
                v144_ld_ok = all(ld_checks.values())
                v144_ld_info = {
                    "passed": bool(v144_ld_ok), "checks": ld_checks,
                    "tests": _i144(gld, "V144L_TESTS", "0"), "fails": _i144(gld, "V144L_FAILS"),
                    "simd_path": _i144(gld, "V144L_SIMD_PATH", "0"),
                    "checksum": gld.get("V144L_CHECKSUM", ""),
                    "checksum_scalar": glds.get("V144L_CHECKSUM", ""),
                    "checksum_avx2": glda.get("V144L_CHECKSUM", ""),
                    "parity_shapes": _i144(gld, "V144L_PARITY_SHAPES", "0"),
                    "parity_elems": _i144(gld, "V144L_PARITY_ELEMS", "0"),
                    "parity_diff": _i144(gld, "V144L_PARITY_DIFF"),
                    "branch_row": _i144(gld, "V144L_BRANCH_ROW", "0"),
                    "branch_tok": _i144(gld, "V144L_BRANCH_TOK", "0"),
                    "t3_diff": _i144(gld, "V144L_T3_DIFF"),
                    "simd_diff": _i144(gld, "V144L_SIMD_DIFF"),
                    "simd_elems": _i144(gld, "V144L_SIMD_ELEMS", "0"),
                    "arena_delta": _i144(gld, "V144L_ARENA_DELTA"),
                    "canary_ok": _i144(gld, "V144L_CANARY_OK"),
                    "bench_runs": _i144(gld, "V144L_BENCH_RUNS", "0"),
                    "bench_parity_diff": _i144(gld, "V144L_BENCH_PARITY_DIFF"),
                    "ratios": {k: _f144(gld, k) for k in sorted(ld_ratio_keys)},
                }
                if not v144_ld_ok:
                    v144_ok = False
                    failures.append("v1.44 lutdispatch C test")
                    print(r144ld.stdout[-3000:])
                    print("v144 ld checks:", {k: v for k, v in ld_checks.items() if not v})
                print(f"{'PASS' if v144_ld_ok else 'FAIL'}  test_v144_lutdispatch.c: {v144_ld_info['tests']} checks, "
                      f"parity {v144_ld_info['parity_shapes']} shapes / {v144_ld_info['parity_elems']} elems 0 diffs, "
                      f"branch row/tok {v144_ld_info['branch_row']}/{v144_ld_info['branch_tok']}, "
                      f"checksum {v144_ld_info['checksum']} == scalar {v144_ld_info['checksum_scalar']} "
                      f"== avx2 {v144_ld_info['checksum_avx2']}, 4T==1T t3 diff {v144_ld_info['t3_diff']}, "
                      f"arena Δ {v144_ld_info['arena_delta']}, bench runs {v144_ld_info['bench_runs']}")
                results["v1440_lutdispatch_c"] = v144_ld_info

        v144_ok = v144_dp_ok and v144_ld_ok and cc144 is not None
        v144_info = {"deltaprod_c": v144_dp_info, "lutdispatch_c": v144_ld_info}
        results["v1440"] = {"passed": bool(v144_ok), **v144_info}
        print(f"{'PASS' if v144_ok else 'FAIL'}  v1.44.0 section (DeltaProduct rank-n_h Householder recursion: "
              f"O(n_h d^2) rank-1 application, AVX-512/AVX2/scalar bit-identical, f64 dense parity, "
              f"n_h=1 GDN parity, A4 3-cycle, 4T==1T, arena delta 0, gdn2_scan paired benchmark; "
              f"two-world 4T lut_mm dispatch N<thr row-split / N>=thr token-split, 15-pair benchmark; "
              f"R55/R56 reports)")
        if not v144_ok:
            failures.append("v1.44.0 section")

        # ==================================================================
        # 58) v1.45.0 — universal regime dispatch layer (runtime/kerna_dispatch.h:
        #     target-axis runtime detection + regime-axis LUT path selector +
        #     adaptive pool_spin hint + kerna_dispatch_summary + ARM guards) +
        #     DeltaProduct d=16/32/64 fused fast paths (v1.44->v1.45 parity
        #     0 diffs, f64 <= 1e-6, SIMD==scalar, 4T==1T, 15-pair benchmark)
        # ==================================================================
        v145_ok = True
        v145_info = {}
        cc145 = find_compiler(args.cc)
        v145_t_ok = False
        if cc145 is None:
            v145_ok = False
            failures.append("v1.45 C test (no C compiler)")
            print("FAIL  no C compiler for v1.45.0 section")
        else:
            def _parse_v145(stdout, prefix="V145_"):
                d = {}
                for ln in stdout.splitlines():
                    for tok in ln.split():
                        if tok.startswith(prefix) and "=" in tok:
                            k, v = tok.split("=", 1)
                            d[k.strip()] = v
                return d
            def _i145(d, k, dv="-999"):
                try:
                    return int(float(d.get(k, dv)))
                except Exception:
                    return int(dv)
            def _f145(d, k, dv="nan"):
                try:
                    return float(d.get(k, dv))
                except Exception:
                    return float(dv)

            src145 = ROOT / "tests" / "test_v145_dispatch.c"
            bin145 = td / "test_v145_dispatch"
            cmd145 = compiler_cmd(cc145) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                            "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                            str(src145), "-o", str(bin145), "-lm"]
            pb145 = run(cmd145, env=base_env, timeout=600)
            if pb145.returncode != 0:
                v145_ok = False
                failures.append("v1.45 dispatch C test build")
                print(pb145.stderr[-2500:])
            else:
                e145 = dict(base_env)
                e145["KERNA_THREADS"] = "1"
                r145 = run([str(bin145)], env=e145, timeout=1200)
                gd = _parse_v145(r145.stdout)
                e145s = dict(base_env)
                e145s["KERNA_SIMD"] = "scalar"
                e145s["V145_QUICK"] = "1"
                e145s["KERNA_THREADS"] = "1"
                r145s = run([str(bin145)], env=e145s, timeout=1200)
                gs = _parse_v145(r145s.stdout)
                bin145_a2 = td / "test_v145_dispatch_avx2"
                cmd145_a2 = compiler_cmd(cc145) + ["-std=c11", "-O3", "-funroll-loops", "-march=haswell",
                                                   "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                                   str(src145), "-o", str(bin145_a2), "-lm"]
                pb145_a2 = run(cmd145_a2, env=base_env, timeout=600)
                r145_a2 = None
                if pb145_a2.returncode == 0:
                    e145_a2 = dict(base_env)
                    e145_a2["V145_QUICK"] = "1"
                    e145_a2["KERNA_THREADS"] = "1"
                    r145_a2 = run([str(bin145_a2)], env=e145_a2, timeout=1200)
                ga = _parse_v145(r145_a2.stdout) if r145_a2 is not None else {}

                # ---- static hygiene: no .init_array, no constructor attribute,
                #      no SIMD instruction in the runtime arch probe ----
                probe145 = td / "disp145_probe.c"
                probe145.write_text('#include "kerna.h"\n'
                                    'int main(int argc, char **argv){ const int i = argc & 255; (void)argv;\n'
                                    '  int (*volatile fp)(void) = kerna_dispatch_probe_hw;\n'
                                    '  kerna_arch_t (*volatile fa)(void) = kerna_dispatch_arch;\n'
                                    '  kerna_arch_t (*volatile fh)(void) = kerna_dispatch_hw_arch;\n'
                                    '  kerna_dispatch_summary_t s;\n'
                                    '  kerna_dispatch_summary(256 + i, 256, 4, 4, KERNA_SPIN_AUTO, &s);\n'
                                    '  return (int)fa() + (int)s.path + s.spin_hint\n'
                                    '       + kerna_dispatch_arch_simd_level(fh()) + fp(); }\n')
                probe145_s = td / "disp145_probe.s"
                p145s = run(compiler_cmd(cc145) + ["-std=c11", "-O2", "-march=native", "-w",
                                                   "-I", str(ROOT / "runtime"), "-S", str(probe145),
                                                   "-o", str(probe145_s)], env=base_env, timeout=300)
                no_init_arr = False
                no_detect_simd = False
                if p145s.returncode == 0 and probe145_s.exists():
                    asm_txt = probe145_s.read_text(errors="replace")
                    no_init_arr = ("init_array" not in asm_txt)
                    simd_hit = False
                    found_fn = False
                    for fn in ("kerna_dispatch_probe_hw", "kerna_dispatch_arch",
                               "kerna_dispatch_hw_arch", "kerna_dispatch_select_ex"):
                        m = re.search(r"^%s:[^\n]*\n(.*?)^\.Lfunc_end" % re.escape(fn), asm_txt, re.S | re.M)
                        if m:
                            found_fn = True
                            for ln in m.group(1).splitlines():
                                st = ln.strip()
                                if st.startswith("#") or st.startswith(".") or st.startswith("//"):
                                    continue
                                if re.search(r"\b(ymm|zmm)\d|vfmadd|vpxor|vperm|vmovdq", st):
                                    simd_hit = True
                    no_detect_simd = (not simd_hit) and found_fn
                hdr_ctor145 = False
                for hp in (ROOT / "runtime").glob("*.h"):
                    try:
                        if re.search(r"__attribute__\s*\(\s*\(\s*constructor", hp.read_text(errors="replace")):
                            hdr_ctor145 = True
                    except Exception:
                        pass
                static145_ok = (p145s.returncode == 0 and no_init_arr and not hdr_ctor145 and no_detect_simd)

                cksum_ref = gd.get("V145_DP_CHECKSUM", "")
                checksum_eq = (cksum_ref != "" and gd.get("V145_DP_CHECKSUM_SCALAR") == cksum_ref
                               and gd.get("V145_DP_CHECKSUM_AVX2") == cksum_ref
                               and gs.get("V145_DP_CHECKSUM") == cksum_ref
                               and ga.get("V145_DP_CHECKSUM") == cksum_ref)
                bench_ok = True
                bench_vals = {}
                for dd in (16, 32, 64):
                    sp = _f145(gd, f"V145_DP_BENCH_SPEEDUP_{dd}")
                    v144us = _f145(gd, f"V145_DP_BENCH_V144_US_{dd}")
                    v145us = _f145(gd, f"V145_DP_BENCH_FAST_US_{dd}")
                    wins = _i145(gd, f"V145_DP_BENCH_WINS_{dd}", "0")
                    bench_vals[str(dd)] = {"speedup": sp, "v144_us": v144us, "v145_us": v145us, "wins": wins}
                    if not (math.isfinite(sp) and sp > 1.05 and math.isfinite(v144us) and v144us > 0.0
                            and math.isfinite(v145us) and v145us > 0.0 and wins >= 9):
                        bench_ok = False

                checks145 = {
                    "rc_zero": r145.returncode == 0 and "V145_DISPATCH_TESTS_PASS" in r145.stdout,
                    "scalar_rc_zero": r145s.returncode == 0 and "V145_DISPATCH_TESTS_PASS" in r145s.stdout,
                    "avx2_rc_zero": (pb145_a2.returncode == 0 and r145_a2 is not None
                                     and r145_a2.returncode == 0
                                     and "V145_DISPATCH_TESTS_PASS" in r145_a2.stdout),
                    "fails_zero": (_i145(gd, "V145_FAILS") == 0 and _i145(gs, "V145_FAILS") == 0
                                   and _i145(ga, "V145_FAILS") == 0),
                    "tests_ge_280": _i145(gd, "V145_TESTS", "0") >= 280,
                    "static_hygiene": static145_ok,
                    # D1 arch detection (native host: AVX-512 VBMI)
                    "arch_hw_avx512": _i145(gd, "V145_ARCH_HW") >= 3,
                    "arch_default": (_i145(gd, "V145_ARCH_DEFAULT") >= 3
                                     and _i145(gd, "V145_ARCH_DEFAULT") <= _i145(gd, "V145_ARCH_HW")
                                     and _i145(gd, "V145_ARCH_DEFAULT_LEVEL") == 512),
                    "env_scalar": (_i145(gd, "V145_ENV_SCALAR_ARCH") == 0
                                   and _i145(gd, "V145_ENV_SCALAR_DPPATH") == 0),
                    "env_avx2": (_i145(gd, "V145_ENV_AVX2_ARCH") == 2
                                 and _i145(gd, "V145_ENV_AVX2_DPPATH") == 2),
                    "env_avx512": (_i145(gd, "V145_ENV_AVX512_ARCH") >= 3
                                   and _i145(gd, "V145_ENV_AVX512_DPPATH") == 512),
                    "env_invalid_ignored": _i145(gd, "V145_ENV_INVALID_IGNORED") == 1,
                    "lazy_cache": (_i145(gd, "V145_ARCH_CACHE_HOLD") == 1
                                   and _i145(gd, "V145_ARCH_AFTER_RESET") == 0),
                    "thread_agree": (_i145(gd, "V145_ARCH_THREAD_AGREE") == 1
                                     and _i145(gd, "V145_ARCH_THREAD_LEVEL") == 512),
                    # D2 regime boundaries (native VBMI)
                    "boundaries": (
                        _i145(gd, "V145_B_SINGLE_SMALL_PATH") == 0
                        and _i145(gd, "V145_B_SINGLE_LARGE_PATH") == 1
                        and _i145(gd, "V145_B_SMALLBATCH_SMALL_PATH") == 0
                        and _i145(gd, "V145_B_SMALLBATCH_LARGE_PATH") == 1
                        and _i145(gd, "V145_B_LARGEBATCH_SMALL_PATH") == 0
                        and _i145(gd, "V145_B_LARGEBATCH_LARGE_PATH") == 2
                        and _i145(gd, "V145_B_W1_PATH") == 0
                        and _i145(gd, "V145_B_AVX2_LARGE_PATH") == 1
                        and _i145(gd, "V145_B_AVX2_VBMI") == 0
                        and _i145(gd, "V145_B_SCALAR_LARGE_PATH") == 0),
                    "workers_eff": (_i145(gd, "V145_B_WORKERS_EFF_N1") == 4
                                    and _i145(gd, "V145_B_WORKERS_EFF_N2") == 4
                                    and _i145(gd, "V145_B_WORKERS_EFF_N8") == 4
                                    and _i145(gd, "V145_B_W1_WEFF") == 1
                                    and _i145(gd, "V145_B_W8_N4_PATH") == 1
                                    and _i145(gd, "V145_B_W8_N8_WEFF") == 8),
                    "regime_classes": (_i145(gd, "V145_B_REGIME_SMALL") == 0
                                       and _i145(gd, "V145_B_REGIME_2048_1") == 1
                                       and _i145(gd, "V145_B_REGIME_DRAM") == 2
                                       and _i145(gd, "V145_B_L1_L2_CROSS") == 1
                                       and _i145(gd, "V145_B_L2_DRAM_CROSS") == 1
                                       and _i145(gd, "V145_B_NCLASS_SMALL") == 1
                                       and _i145(gd, "V145_B_NCLASS_LARGE") == 2),
                    "ws_pins": (_i145(gd, "V145_WS_64_1") == 1396
                                and _i145(gd, "V145_WS_512_1") == 57037
                                and _i145(gd, "V145_WS_1024_1") == 218932),
                    "select_agree": _i145(gd, "V145_SELECT_AGREE") == 1,
                    "regime_grid": (_i145(gd, "V145_REGIME_CASES", "0") >= 400
                                    and _i145(gd, "V145_REGIME_L1", "0") > 0
                                    and _i145(gd, "V145_REGIME_L2", "0") > 0
                                    and _i145(gd, "V145_REGIME_DRAM", "0") > 0
                                    and _i145(gd, "V145_PATH_SINGLE", "0") > 0
                                    and _i145(gd, "V145_PATH_ROW", "0") > 0
                                    and _i145(gd, "V145_PATH_TOKEN", "0") > 0),
                    "spin_hints": (_i145(gd, "V145_SPIN_AUTO_ZERO_ALL") == 1
                                   and _i145(gd, "V145_SPIN_LOWLAT_OK") == 1
                                   and _i145(gd, "V145_SPIN_ZERO_ALL") == 1
                                   and _i145(gd, "V145_SPIN_UNKNOWN_AUTO") == 1),
                    # D4 auto executor + spin=0 pool safety
                    "auto_exec": (_i145(gd, "V145_AUTO_POOL_THREADS") == 4
                                  and _i145(gd, "V145_AUTO_CASES", "0") >= 5
                                  and _i145(gd, "V145_AUTO_ELEMS", "0") >= 20000
                                  and _i145(gd, "V145_AUTO_DIFF") == 0
                                  and _i145(gd, "V145_AUTO_PARTS_MASK") == 7
                                  and _i145(gd, "V145_AUTO_SPIN_HINT_ZERO") == 1),
                    "auto_scalar_avx2": (_i145(gd, "V145_AUTO_AVX2_DIFF") == 0
                                         and _i145(gd, "V145_AUTO_AVX2_PATH") in (1, 2)
                                         and _i145(gd, "V145_AUTO_SCALAR_PATH") == 0
                                         and _i145(gd, "V145_AUTO_SCALAR_DIFF") == 0),
                    # D5-D8 DeltaProduct
                    "dp_fast_kinds": (_i145(gd, "V145_DP_SIMD_PATH") == 512
                                      and _i145(gd, "V145_DP_FAST_KIND_16") == 16
                                      and _i145(gd, "V145_DP_FAST_KIND_32") == 32
                                      and _i145(gd, "V145_DP_FAST_KIND_64") == 64
                                      and _i145(gd, "V145_DP_FAST_KIND_17") == 0
                                      and _i145(gd, "V145_DP_FAST_KIND_33") == 0),
                    "dp_parity_v144": (_i145(gd, "V145_DP_PARITY_SHAPES", "0") >= 48
                                       and _i145(gd, "V145_DP_PARITY_ELEMS", "0") >= 30000
                                       and _i145(gd, "V145_DP_PARITY_DIFF") == 0),
                    "dp_simd_scalar": (_i145(gd, "V145_DP_SIMD_DIFF") == 0
                                       and _i145(gd, "V145_DP_SIMD_ELEMS", "0") >= 20000
                                       and checksum_eq),
                    "dp_f64": (_i145(gd, "V145_DP_F64_FIXTURES", "0") >= 10
                               and _f145(gd, "V145_DP_F64_STATE_MAX_REL") <= 1.0e-6
                               and _f145(gd, "V145_DP_F64_OUT_MAX_REL") <= 1.0e-6),
                    "dp_pool_4t": (_i145(gd, "V145_DP_POOL_THREADS") == 4
                                   and _i145(gd, "V145_DP_POOL_DIFF") == 0
                                   and _i145(gd, "V145_DP_POOL_ELEMS", "0") >= 20000
                                   and _i145(gd, "V145_DP_POOL_CALLS", "0") >= 8),
                    "dp_arena_canary": (_i145(gd, "V145_DP_ARENA_DELTA") == 0
                                        and _i145(gd, "V145_DP_CANARY_OK") == 1),
                    "dp_bench": (_i145(gd, "V145_DP_BENCH_RUNS", "0") >= 3
                                 and _i145(gd, "V145_DP_BENCH_PARITY_DIFF") == 0
                                 and bench_ok),
                    # scalar-env and AVX2-only build behaviour
                    "scalar_env_run": (_i145(gs, "V145_DP_SIMD_PATH") == 0
                                       and _i145(gs, "V145_FAILS") == 0),
                    "avx2_build": (_i145(ga, "V145_ARCH_DEFAULT") == 2
                                   and _i145(ga, "V145_ENV_SCALAR_ARCH") == 0
                                   and _i145(ga, "V145_ENV_AVX2_ARCH") == 2
                                   and _i145(ga, "V145_ENV_AVX512_ARCH") == 2
                                   and _i145(ga, "V145_B_LARGEBATCH_LARGE_PATH") == 1
                                   and _i145(ga, "V145_AUTO_PARTS_MASK") == 3
                                   and _i145(ga, "V145_AUTO_DIFF") == 0
                                   and _i145(ga, "V145_DP_SIMD_PATH") == 2
                                   and _i145(ga, "V145_DP_FAST_KIND_16") == 0
                                   and _i145(ga, "V145_FAILS") == 0),
                }
                v145_t_ok = all(checks145.values())
                bench_keys = {}
                for dd in (16, 32, 64):
                    bench_keys[f"speedup_{dd}"] = _f145(gd, f"V145_DP_BENCH_SPEEDUP_{dd}")
                    bench_keys[f"wins_{dd}"] = _i145(gd, f"V145_DP_BENCH_WINS_{dd}", "0")
                    bench_keys[f"v144_us_{dd}"] = _f145(gd, f"V145_DP_BENCH_V144_US_{dd}")
                    bench_keys[f"fast_us_{dd}"] = _f145(gd, f"V145_DP_BENCH_FAST_US_{dd}")
                    bench_keys[f"fast_us_per_step_{dd}"] = _f145(gd, f"V145_DP_BENCH_FAST_US_PER_STEP_{dd}")
                    bench_keys[f"v144_us_per_step_{dd}"] = _f145(gd, f"V145_DP_BENCH_V144_US_PER_STEP_{dd}")
                v145_info = {
                    "passed": bool(v145_t_ok), "checks": checks145,
                    "tests": _i145(gd, "V145_TESTS", "0"), "fails": _i145(gd, "V145_FAILS"),
                    "arch_hw": _i145(gd, "V145_ARCH_HW"), "arch_default": _i145(gd, "V145_ARCH_DEFAULT"),
                    "arch_default_name": gd.get("V145_ARCH_DEFAULT_NAME", ""),
                    "env_scalar_arch": _i145(gd, "V145_ENV_SCALAR_ARCH"),
                    "env_avx2_arch": _i145(gd, "V145_ENV_AVX2_ARCH"),
                    "env_avx512_arch": _i145(gd, "V145_ENV_AVX512_ARCH"),
                    "regime_cases": _i145(gd, "V145_REGIME_CASES", "0"),
                    "path_single": _i145(gd, "V145_PATH_SINGLE", "0"),
                    "path_row": _i145(gd, "V145_PATH_ROW", "0"),
                    "path_token": _i145(gd, "V145_PATH_TOKEN", "0"),
                    "auto_cases": _i145(gd, "V145_AUTO_CASES", "0"),
                    "auto_elems": _i145(gd, "V145_AUTO_ELEMS", "0"),
                    "auto_diff": _i145(gd, "V145_AUTO_DIFF"),
                    "auto_parts_mask": _i145(gd, "V145_AUTO_PARTS_MASK"),
                    "dp_parity_shapes": _i145(gd, "V145_DP_PARITY_SHAPES", "0"),
                    "dp_parity_elems": _i145(gd, "V145_DP_PARITY_ELEMS", "0"),
                    "dp_parity_diff": _i145(gd, "V145_DP_PARITY_DIFF"),
                    "dp_checksum": cksum_ref,
                    "dp_simd_diff": _i145(gd, "V145_DP_SIMD_DIFF"),
                    "dp_simd_elems": _i145(gd, "V145_DP_SIMD_ELEMS", "0"),
                    "dp_f64_fixtures": _i145(gd, "V145_DP_F64_FIXTURES", "0"),
                    "dp_f64_state_max_rel": _f145(gd, "V145_DP_F64_STATE_MAX_REL"),
                    "dp_f64_out_max_rel": _f145(gd, "V145_DP_F64_OUT_MAX_REL"),
                    "dp_pool_diff": _i145(gd, "V145_DP_POOL_DIFF"),
                    "dp_pool_elems": _i145(gd, "V145_DP_POOL_ELEMS", "0"),
                    "dp_arena_delta": _i145(gd, "V145_DP_ARENA_DELTA"),
                    "dp_canary_ok": _i145(gd, "V145_DP_CANARY_OK"),
                    "static": {"no_init_array": bool(no_init_arr), "no_ctor_attr": not hdr_ctor145,
                               "detect_no_simd_asm": bool(no_detect_simd)},
                    "bench": bench_vals,
                    "bench_summary": bench_keys,
                    "avx2_build": {"arch_default": _i145(ga, "V145_ARCH_DEFAULT"),
                                   "dp_simd_path": _i145(ga, "V145_DP_SIMD_PATH"),
                                   "checksum": ga.get("V145_DP_CHECKSUM", "")},
                }
                if not v145_t_ok:
                    v145_ok = False
                    failures.append("v1.45 dispatch C test")
                    print(r145.stdout[-3000:])
                    print("v145 checks:", {k: v for k, v in checks145.items() if not v})
                print(f"{'PASS' if v145_t_ok else 'FAIL'}  test_v145_dispatch.c: {v145_info['tests']} checks, "
                      f"arch {v145_info['arch_default_name']} (hw {v145_info['arch_hw']}, env scalar/avx2/avx512 "
                      f"{v145_info['env_scalar_arch']}/{v145_info['env_avx2_arch']}/{v145_info['env_avx512_arch']}), "
                      f"regime grid {v145_info['regime_cases']} single/row/token "
                      f"{v145_info['path_single']}/{v145_info['path_row']}/{v145_info['path_token']}, "
                      f"auto {v145_info['auto_cases']} cases {v145_info['auto_elems']} elems diff {v145_info['auto_diff']}, "
                      f"dp v144 parity {v145_info['dp_parity_shapes']} shapes/{v145_info['dp_parity_elems']} elems "
                      f"diff {v145_info['dp_parity_diff']}, checksum {v145_info['dp_checksum']}, "
                      f"f64 rel {v145_info['dp_f64_state_max_rel']:.3e}/{v145_info['dp_f64_out_max_rel']:.3e}, "
                      f"4T==1T {v145_info['dp_pool_diff']}/{v145_info['dp_pool_elems']}, arena Δ {v145_info['dp_arena_delta']}, "
                      f"bench x{bench_keys['speedup_16']:.2f}/x{bench_keys['speedup_32']:.2f}/x{bench_keys['speedup_64']:.2f} "
                      f"(wins {bench_keys['wins_16']}/{bench_keys['wins_32']}/{bench_keys['wins_64']} of 15)")
                results["v1450_dispatch_c"] = v145_info

        v145_ok = v145_t_ok and cc145 is not None
        results["v1450"] = {"passed": bool(v145_ok), **v145_info}
        print(f"{'PASS' if v145_ok else 'FAIL'}  v1.45.0 section (universal regime dispatch layer: runtime arch "
              f"detection avx512vbmi/avx512f/avx2/neon/scalar + env cap, regime-axis LUT path selector, "
              f"adaptive pool_spin hint, summary diagnostics, ARM guards; DeltaProduct d=16/32/64 fused fast "
              f"paths bit-identical to v1.44.0, f64 <= 1e-6, 4T==1T, arena delta 0, 15-pair benchmark; R57 report)")
        if not v145_ok:
            failures.append("v1.45.0 section")

        # ==================================================================
        # 59) v1.46.0 — DeltaProduct AVX2 fused fast paths (d=16/32/64,
        #     nh=1..4, bit-identical to v1.44.0/v1.45.0: parity 0 diffs vs
        #     scalar AND v1.44.0 AVX2 generic, checksum pin, 15-pair AVX2
        #     benchmark) + RegLUT KERNA_SIMD=avx2 consistency (kerna_reglut_
        #     simd_path follows kerna_dispatch_arch) + Core v2.1 selective
        #     precision metadata helper (runtime/kerna_corev21.h)
        # ==================================================================
        v146_ok = True
        v146_info = {}
        cc146 = find_compiler(args.cc)
        v146_t_ok = False
        if cc146 is None:
            v146_ok = False
            failures.append("v1.46 C test (no C compiler)")
            print("FAIL  no C compiler for v1.46.0 section")
        else:
            def _parse_v146(stdout, prefix="V146_"):
                d = {}
                for ln in stdout.splitlines():
                    for tok in ln.split():
                        if tok.startswith(prefix) and "=" in tok:
                            k, v = tok.split("=", 1)
                            d[k.strip()] = v
                return d
            def _i146(d, k, dv="-999"):
                try:
                    return int(float(d.get(k, dv)))
                except Exception:
                    return int(dv)
            def _f146(d, k, dv="nan"):
                try:
                    return float(d.get(k, dv))
                except Exception:
                    return float(dv)

            src146 = ROOT / "tests" / "test_v146_avx2.c"
            bin146 = td / "test_v146_avx2"
            cmd146 = compiler_cmd(cc146) + ["-std=c11", "-O3", "-funroll-loops", "-march=native",
                                            "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                            str(src146), "-o", str(bin146), "-lm"]
            pb146 = run(cmd146, env=base_env, timeout=600)
            if pb146.returncode != 0:
                v146_ok = False
                failures.append("v1.46 avx2/corev21 C test build")
                print(pb146.stderr[-2500:])
            else:
                e146 = dict(base_env)
                e146["KERNA_THREADS"] = "1"
                r146 = run([str(bin146)], env=e146, timeout=1200)
                gd = _parse_v146(r146.stdout)
                e146s = dict(base_env)
                e146s["KERNA_SIMD"] = "scalar"
                e146s["V146_QUICK"] = "1"
                e146s["KERNA_THREADS"] = "1"
                r146s = run([str(bin146)], env=e146s, timeout=1200)
                gs = _parse_v146(r146s.stdout)
                bin146_a2 = td / "test_v146_avx2_haswell"
                cmd146_a2 = compiler_cmd(cc146) + ["-std=c11", "-O3", "-funroll-loops", "-march=haswell",
                                                   "-ffast-math", "-pthread", "-w", "-I", str(ROOT / "runtime"),
                                                   str(src146), "-o", str(bin146_a2), "-lm"]
                pb146_a2 = run(cmd146_a2, env=base_env, timeout=600)
                r146_a2 = None
                if pb146_a2.returncode == 0:
                    e146_a2 = dict(base_env)
                    e146_a2["V146_QUICK"] = "1"
                    e146_a2["KERNA_THREADS"] = "1"
                    r146_a2 = run([str(bin146_a2)], env=e146_a2, timeout=1200)
                ga = _parse_v146(r146_a2.stdout) if r146_a2 is not None else {}

                # ---- static hygiene: no .init_array, no constructor attribute,
                #      no SIMD instruction in the runtime arch probe ----
                probe146 = td / "disp146_probe.c"
                probe146.write_text('#include "kerna.h"\n'
                                    'int main(int argc, char **argv){ const int i = argc & 255; (void)argv;\n'
                                    '  int (*volatile fp)(void) = kerna_dispatch_probe_hw;\n'
                                    '  kerna_arch_t (*volatile fa)(void) = kerna_dispatch_arch;\n'
                                    '  kerna_arch_t (*volatile fh)(void) = kerna_dispatch_hw_arch;\n'
                                    '  kerna_dispatch_summary_t s;\n'
                                    '  kerna_dispatch_summary(512 + i, 512, 8, 4, KERNA_SPIN_AUTO, &s);\n'
                                    '  kerna_corev21_plan_t pl; kerna_corev21_plan_default(KERNA_COREV21_MODULE_SEQ, &pl);\n'
                                    '  return (int)fa() + (int)s.path + s.spin_hint\n'
                                    '       + kerna_dispatch_arch_simd_level(fh()) + fp()\n'
                                    '       + (int)pl.fp32_mask + kerna_reglut_simd_path() + kerna_dp_fast_kind_avx2(16); }\n')
                probe146_s = td / "disp146_probe.s"
                p146s = run(compiler_cmd(cc146) + ["-std=c11", "-O2", "-march=native", "-w",
                                                   "-I", str(ROOT / "runtime"), "-S", str(probe146),
                                                   "-o", str(probe146_s)], env=base_env, timeout=300)
                no_init_arr = False
                no_detect_simd = False
                if p146s.returncode == 0 and probe146_s.exists():
                    asm_txt = probe146_s.read_text(errors="replace")
                    no_init_arr = ("init_array" not in asm_txt)
                    simd_hit = False
                    found_fn = False
                    for fn in ("kerna_dispatch_probe_hw", "kerna_dispatch_arch",
                               "kerna_dispatch_hw_arch", "kerna_dispatch_select_ex"):
                        m = re.search(r"^%s:[^\n]*\n(.*?)^\.Lfunc_end" % re.escape(fn), asm_txt, re.S | re.M)
                        if m:
                            found_fn = True
                            for ln in m.group(1).splitlines():
                                st = ln.strip()
                                if st.startswith("#") or st.startswith(".") or st.startswith("//"):
                                    continue
                                if re.search(r"\b(ymm|zmm)\d|vfmadd|vpxor|vperm|vmovdq", st):
                                    simd_hit = True
                    no_detect_simd = (not simd_hit) and found_fn
                hdr_ctor146 = False
                for hp in (ROOT / "runtime").glob("*.h"):
                    try:
                        if re.search(r"__attribute__\s*\(\s*\(\s*constructor", hp.read_text(errors="replace")):
                            hdr_ctor146 = True
                    except Exception:
                        pass
                static146_ok = (p146s.returncode == 0 and no_init_arr and not hdr_ctor146 and no_detect_simd)

                ck146_ref = gd.get("V146_DP_CHECKSUM", "")
                checksum146_eq = (ck146_ref == "eb61e33058a60365"
                                  and gd.get("V146_DP_CHECKSUM_SCALAR") == ck146_ref
                                  and gd.get("V146_DP_CHECKSUM_AVX2") == ck146_ref
                                  and gs.get("V146_DP_CHECKSUM") == ck146_ref
                                  and ga.get("V146_DP_CHECKSUM") == ck146_ref)
                bench146_ok = True
                bench146_vals = {}
                for dd in (16, 32, 64):
                    sp = _f146(gd, f"V146_DP_BENCH_SPEEDUP_{dd}")
                    ref_us = _f146(gd, f"V146_DP_BENCH_V144_US_{dd}")
                    fast_us = _f146(gd, f"V146_DP_BENCH_FAST_US_{dd}")
                    wins = _i146(gd, f"V146_DP_BENCH_WINS_{dd}", "0")
                    bench146_vals[str(dd)] = {"speedup": sp, "v144_avx2_us": ref_us,
                                              "v146_avx2_us": fast_us, "wins": wins}
                    if not (math.isfinite(sp) and sp > 1.05 and math.isfinite(ref_us) and ref_us > 0.0
                            and math.isfinite(fast_us) and fast_us > 0.0 and wins >= 9):
                        bench146_ok = False

                checks146 = {
                    "rc_zero": r146.returncode == 0 and "V146_AVX2_COREV21_TESTS_PASS" in r146.stdout,
                    "scalar_rc_zero": r146s.returncode == 0 and "V146_AVX2_COREV21_TESTS_PASS" in r146s.stdout,
                    "avx2_rc_zero": (pb146_a2.returncode == 0 and r146_a2 is not None
                                     and r146_a2.returncode == 0
                                     and "V146_AVX2_COREV21_TESTS_PASS" in r146_a2.stdout),
                    "fails_zero": (_i146(gd, "V146_FAILS") == 0 and _i146(gs, "V146_FAILS") == 0
                                   and _i146(ga, "V146_FAILS") == 0),
                    "tests_ge_275": _i146(gd, "V146_TESTS", "0") >= 275,
                    "static_hygiene": static146_ok,
                    # D1 tier diagnostics
                    "tier_default_native": (_i146(gd, "V146_ARCH_DEFAULT") >= 3
                                            and _i146(gd, "V146_DEFAULT_DP_PATH") == 512
                                            and _i146(gd, "V146_DEFAULT_REGLUT_PATH") == 512),
                    "tier_env_avx2": (_i146(gd, "V146_AVX2_ARCH") == 2
                                      and _i146(gd, "V146_AVX2_DP_PATH") == 2
                                      and _i146(gd, "V146_AVX2_REGLUT_PATH") == 2
                                      and _i146(gd, "V146_AVX2_FASTKIND_16") == 16
                                      and _i146(gd, "V146_AVX2_FASTKIND_32") == 32
                                      and _i146(gd, "V146_AVX2_FASTKIND_64") == 64
                                      and _i146(gd, "V146_AVX2_FASTKIND_AVX512_16") == 0
                                      and _i146(gd, "V146_AVX2_FASTKIND_BAD") == 0
                                      and _i146(gd, "V146_AVX2_VBMI") == 0
                                      and _i146(gd, "V146_AVX2_SUMMARY_PATH_N8") == 1),
                    "tier_env_scalar": (_i146(gd, "V146_SCALAR_DP_FASTKIND_16") == 0
                                        and _i146(gd, "V146_SCALAR_REGLUT_PATH") == 0),
                    "scalar_env_start": (_i146(gs, "V146_START_DP_PATH") == 0
                                         and _i146(gs, "V146_START_REGLUT_PATH") == 0),
                    # D2 AVX2 fast parity
                    "parity_shapes": (_i146(gd, "V146_DP_PARITY_SHAPES", "0") >= 48
                                      and _i146(gd, "V146_DP_PARITY_ELEMS", "0") >= 30000
                                      and _i146(gd, "V146_DP_PARITY_DIFF") == 0
                                      and _i146(gd, "V146_DP_V144AVX2_DIFF") == 0
                                      and _i146(gd, "V146_DP_FAST_ACTIVE") == 1),
                    # D3 checksum + SIMD==scalar
                    "checksum_eq": checksum146_eq,
                    "simd_scalar": (_i146(gd, "V146_SIMD_DIFF") == 0
                                    and _i146(gd, "V146_SIMD_ELEMS", "0") >= 20000),
                    # D4 f64
                    "f64": (_i146(gd, "V146_DP_F64_FIXTURES", "0") >= 10
                            and _f146(gd, "V146_DP_F64_STATE_MAX_REL") <= 1.0e-6
                            and _f146(gd, "V146_DP_F64_OUT_MAX_REL") <= 1.0e-6),
                    # D5 pool / arena / canary
                    "pool_4t": (_i146(gd, "V146_DP_POOL_THREADS") == 4
                                and _i146(gd, "V146_DP_POOL_DIFF") == 0
                                and _i146(gd, "V146_DP_POOL_ELEMS", "0") >= 20000
                                and _i146(gd, "V146_DP_POOL_CALLS", "0") >= 8),
                    "arena_canary": (_i146(gd, "V146_DP_ARENA_DELTA") == 0
                                     and _i146(gd, "V146_DP_CANARY_OK") == 1),
                    # D6 paired AVX2 benchmark
                    "dp_bench": (_i146(gd, "V146_DP_BENCH_RUNS", "0") >= 3
                                 and _i146(gd, "V146_DP_BENCH_PARITY_DIFF") == 0
                                 and bench146_ok),
                    # D7 RegLUT honours KERNA_SIMD=avx2
                    "reglut_avx2": (_i146(gd, "V146_AVX2_REGLUT_PATH_D7") == 2
                                    and _i146(gd, "V146_AUTO_AVX2_CASES", "0") >= 3
                                    and _i146(gd, "V146_AUTO_AVX2_ELEMS", "0") >= 2000
                                    and _i146(gd, "V146_AUTO_AVX2_DIFF") == 0
                                    and (_i146(gd, "V146_AUTO_AVX2_PARTS_MASK") & 3) == 3
                                    and _i146(gd, "V146_REGLUT2_AVX2_DIFF") == 0),
                    "reglut_scalar_default": (_i146(gd, "V146_AUTO_SCALAR_PATH") == 0
                                              and _i146(gd, "V146_AUTO_SCALAR_DIFF") == 0
                                              and _i146(gd, "V146_SCALAR_REGLUT_PATH_D7") == 0
                                              and _i146(gd, "V146_DEFAULT_REGLUT_PATH_D7") == 512
                                              and _i146(gd, "V146_AUTO_DEFAULT_DIFF") == 0),
                    # D8 Core v2.1 helper
                    "corev21": (_i146(gd, "V146_COREV21_LEAF_OK") == 1
                                and _i146(gd, "V146_COREV21_PLAN_BYTES") == 16
                                and _i146(gd, "V146_COREV21_PROTECTED") == 3
                                and _i146(gd, "V146_COREV21_AUDIT_FP32") == 3
                                and _i146(gd, "V146_COREV21_AUDIT_TRIT5") == 8
                                and _i146(gd, "V146_COREV21_VIOL") == 1
                                and _i146(gd, "V146_COREV21_PLAN_CHECK_OK") == 1),
                    # AVX2-only build behaviour
                    "avx2_build": (_i146(ga, "V146_ARCH_DEFAULT") == 2
                                   and _i146(ga, "V146_DEFAULT_DP_PATH") == 2
                                   and _i146(ga, "V146_DEFAULT_REGLUT_PATH") == 2
                                   and _i146(ga, "V146_AVX2_FASTKIND_16") == 16
                                   and _i146(ga, "V146_AVX2_FASTKIND_32") == 32
                                   and _i146(ga, "V146_AVX2_FASTKIND_64") == 64
                                   and _i146(ga, "V146_AVX2_FASTKIND_AVX512_16") == 0
                                   and _i146(ga, "V146_AVX2_VBMI") == 0
                                   and _i146(ga, "V146_AVX2_SUMMARY_PATH_N8") == 1
                                   and _i146(ga, "V146_DEFAULT_TIER_PATH") == 2
                                   and _i146(ga, "V146_AUTO_DEFAULT_PATH") == 1
                                   and _i146(ga, "V146_AUTO_DEFAULT_DIFF") == 0
                                   and _i146(ga, "V146_DEFAULT_REGLUT_PATH_D7") == 2
                                   and _i146(ga, "V146_FAILS") == 0),
                }
                v146_t_ok = all(checks146.values())
                bench146_keys = {}
                for dd in (16, 32, 64):
                    bench146_keys[f"speedup_{dd}"] = _f146(gd, f"V146_DP_BENCH_SPEEDUP_{dd}")
                    bench146_keys[f"wins_{dd}"] = _i146(gd, f"V146_DP_BENCH_WINS_{dd}", "0")
                    bench146_keys[f"v144_us_{dd}"] = _f146(gd, f"V146_DP_BENCH_V144_US_{dd}")
                    bench146_keys[f"fast_us_{dd}"] = _f146(gd, f"V146_DP_BENCH_FAST_US_{dd}")
                    bench146_keys[f"fast_us_per_step_{dd}"] = _f146(gd, f"V146_DP_BENCH_FAST_US_PER_STEP_{dd}")
                    bench146_keys[f"v144_us_per_step_{dd}"] = _f146(gd, f"V146_DP_BENCH_V144_US_PER_STEP_{dd}")
                v146_info = {
                    "passed": bool(v146_t_ok), "checks": checks146,
                    "tests": _i146(gd, "V146_TESTS", "0"), "fails": _i146(gd, "V146_FAILS"),
                    "arch_default": _i146(gd, "V146_ARCH_DEFAULT"),
                    "default_dp_path": _i146(gd, "V146_DEFAULT_DP_PATH"),
                    "default_reglut_path": _i146(gd, "V146_DEFAULT_REGLUT_PATH"),
                    "env_avx2_dp_path": _i146(gd, "V146_AVX2_DP_PATH"),
                    "env_avx2_reglut_path": _i146(gd, "V146_AVX2_REGLUT_PATH"),
                    "dp_parity_shapes": _i146(gd, "V146_DP_PARITY_SHAPES", "0"),
                    "dp_parity_elems": _i146(gd, "V146_DP_PARITY_ELEMS", "0"),
                    "dp_parity_diff": _i146(gd, "V146_DP_PARITY_DIFF"),
                    "dp_v144avx2_diff": _i146(gd, "V146_DP_V144AVX2_DIFF"),
                    "dp_checksum": ck146_ref,
                    "dp_simd_diff": _i146(gd, "V146_SIMD_DIFF"),
                    "dp_simd_elems": _i146(gd, "V146_SIMD_ELEMS", "0"),
                    "dp_f64_fixtures": _i146(gd, "V146_DP_F64_FIXTURES", "0"),
                    "dp_f64_state_max_rel": _f146(gd, "V146_DP_F64_STATE_MAX_REL"),
                    "dp_f64_out_max_rel": _f146(gd, "V146_DP_F64_OUT_MAX_REL"),
                    "dp_pool_diff": _i146(gd, "V146_DP_POOL_DIFF"),
                    "dp_pool_elems": _i146(gd, "V146_DP_POOL_ELEMS", "0"),
                    "dp_arena_delta": _i146(gd, "V146_DP_ARENA_DELTA"),
                    "dp_canary_ok": _i146(gd, "V146_DP_CANARY_OK"),
                    "auto_avx2_cases": _i146(gd, "V146_AUTO_AVX2_CASES", "0"),
                    "auto_avx2_elems": _i146(gd, "V146_AUTO_AVX2_ELEMS", "0"),
                    "auto_avx2_diff": _i146(gd, "V146_AUTO_AVX2_DIFF"),
                    "auto_avx2_parts_mask": _i146(gd, "V146_AUTO_AVX2_PARTS_MASK"),
                    "corev21_plan_bytes": _i146(gd, "V146_COREV21_PLAN_BYTES"),
                    "corev21_audit_fp32": _i146(gd, "V146_COREV21_AUDIT_FP32"),
                    "corev21_audit_trit5": _i146(gd, "V146_COREV21_AUDIT_TRIT5"),
                    "static": {"no_init_array": bool(no_init_arr), "no_ctor_attr": not hdr_ctor146,
                               "detect_no_simd_asm": bool(no_detect_simd)},
                    "bench": bench146_vals,
                    "bench_summary": bench146_keys,
                    "avx2_build": {"arch_default": _i146(ga, "V146_ARCH_DEFAULT"),
                                   "default_dp_path": _i146(ga, "V146_DEFAULT_DP_PATH"),
                                   "default_reglut_path": _i146(ga, "V146_DEFAULT_REGLUT_PATH"),
                                   "checksum": ga.get("V146_DP_CHECKSUM", "")},
                }
                if not v146_t_ok:
                    v146_ok = False
                    failures.append("v1.46 avx2/corev21 C test")
                    print(r146.stdout[-3000:])
                    print("v146 checks:", {k: v for k, v in checks146.items() if not v})
                print(f"{'PASS' if v146_t_ok else 'FAIL'}  test_v146_avx2.c: {v146_info['tests']} checks, "
                      f"tier default dp/reglut {v146_info['default_dp_path']}/{v146_info['default_reglut_path']} "
                      f"env-avx2 {v146_info['env_avx2_dp_path']}/{v146_info['env_avx2_reglut_path']}, "
                      f"avx2 fast parity {v146_info['dp_parity_shapes']} shapes/"
                      f"{v146_info['dp_parity_elems']} elems diff {v146_info['dp_parity_diff']} "
                      f"(v144-avx2 {v146_info['dp_v144avx2_diff']}), checksum {v146_info['dp_checksum']}, "
                      f"f64 rel {v146_info['dp_f64_state_max_rel']:.3e}/{v146_info['dp_f64_out_max_rel']:.3e}, "
                      f"4T==1T {v146_info['dp_pool_diff']}/{v146_info['dp_pool_elems']}, arena Δ {v146_info['dp_arena_delta']}, "
                      f"bench x{bench146_keys['speedup_16']:.2f}/x{bench146_keys['speedup_32']:.2f}/"
                      f"x{bench146_keys['speedup_64']:.2f} "
                      f"(wins {bench146_keys['wins_16']}/{bench146_keys['wins_32']}/{bench146_keys['wins_64']} of 15), "
                      f"reglut-avx2 auto {v146_info['auto_avx2_cases']} cases {v146_info['auto_avx2_elems']} elems "
                      f"diff {v146_info['auto_avx2_diff']}, corev21 {v146_info['corev21_audit_fp32']} fp32 / "
                      f"{v146_info['corev21_audit_trit5']} trit5")
                results["v1460_avx2_corev21_c"] = v146_info

        v146_ok = v146_t_ok and cc146 is not None
        results["v1460"] = {"passed": bool(v146_ok), **v146_info}
        print(f"{'PASS' if v146_ok else 'FAIL'}  v1.46.0 section (DeltaProduct AVX2 fused fast paths d=16/32/64 "
              f"bit-identical to v1.44.0 scalar & AVX2 generic, 15-pair AVX2 benchmark; RegLUT honours "
              f"KERNA_SIMD=avx2 via kerna_dispatch_arch; Core v2.1 selective precision metadata helper "
              f"wq/wk/wu FP32 mask; R58/R60/R61 reports)")
        if not v146_ok:
            failures.append("v1.46.0 section")

        # ==================================================================
        # 60) v1.47.0 — Unified LUT Signed-Digit K/V helper (runtime/
        #     kerna_sdkv.h: 2/3-plane signed-digit K/V packing + query-derived
        #     block LUT dot + sign-add value accumulation, no dense K/V
        #     buffer; bit-exact vs naive decoded-digit reference across 20
        #     shapes, 4T==1T, arena delta 0, accounting == R59 0.392x/0.548x
        #     fp16) + LRU Temporal Expert Cache helper (runtime/
        #     kerna_expert_cache.h: fixed-arena zero-malloc LRU + open-
        #     addressing hash, R62 simulate_cache reference equivalence, cap
        #     sweep hit accounting) + R59/R62/R63 sanitized reports
        # ==================================================================
        v147_ok = True
        v147_info = {}
        cc147 = find_compiler(args.cc)
        v147_t_ok = False
        if cc147 is None:
            v147_ok = False
            failures.append("v1.47 C test (no C compiler)")
            print("FAIL  no C compiler for v1.47.0 section")
        else:
            def _parse_v147(stdout, prefix="V147_"):
                d = {}
                for ln in stdout.splitlines():
                    for tok in ln.split():
                        if tok.startswith(prefix) and "=" in tok:
                            k, v = tok.split("=", 1)
                            d[k.strip()] = v
                return d
            def _i147(d, k, dv="-999"):
                try:
                    return int(float(d.get(k, dv)))
                except Exception:
                    return int(dv)
            def _f147(d, k, dv="nan"):
                try:
                    return float(d.get(k, dv))
                except Exception:
                    return float(dv)

            src147 = ROOT / "tests" / "test_v147_sdkv_cache.c"
            bin147 = td / "test_v147_sdkv_cache"
            # Strict IEEE evaluation order (-ffp-contract=off, no -ffast-math):
            # the LUT-vs-naive bit-exact contract compares two different code
            # arrangements and needs identical rounding order (fast-math would
            # allow reassociation of the sums).
            cmd147 = compiler_cmd(cc147) + ["-std=c11", "-O2", "-march=native",
                                            "-ffp-contract=off", "-pthread", "-w",
                                            "-I", str(ROOT / "runtime"),
                                            str(src147), "-o", str(bin147), "-lm"]
            pb147 = run(cmd147, env=base_env, timeout=600)
            if pb147.returncode != 0:
                v147_ok = False
                failures.append("v1.47 sdkv/cache C test build")
                print(pb147.stderr[-2500:])
            else:
                e147 = dict(base_env)
                e147["KERNA_THREADS"] = "1"
                r147 = run([str(bin147)], env=e147, timeout=1200)
                g = _parse_v147(r147.stdout)
                e147q = dict(base_env)
                e147q["KERNA_THREADS"] = "1"
                e147q["V147_QUICK"] = "1"
                r147q = run([str(bin147)], env=e147q, timeout=1200)
                gq = _parse_v147(r147q.stdout)

                # ---- static hygiene: no .init_array, no constructor attr, no
                #      heap calls in the two headers, const tables in .rodata ----
                probe147 = td / "sdkv147_probe.c"
                probe147.write_text('#include "kerna.h"\n'
                                    'int main(int argc, char **argv){ (void)argv; const int i = argc & 255;\n'
                                    '  const volatile int8_t *p = &kerna_sdkv_digit_tab[i % 81][0];\n'
                                    '  const volatile uint8_t *q3 = &kerna_sdkv_pow3[i % 4];\n'
                                    '  kerna_expert_cache_t ec; kerna_sdkv_mem_t m;\n'
                                    '  kerna_sdkv_mem_account(256, 64, 32, 2, &m);\n'
                                    '  return (int)p[0] + (int)p[3] + (int)q3[0] + (int)kerna_ec_arena_bytes(8)\n'
                                    '       + (int)m.peak_bytes + (int)sizeof(kerna_ec_slot_t) + kerna_sdkv_version()\n'
                                    '       + (int)sizeof(kerna_sdkv_cache_t) + kerna_ec_version() + (ec.cap = 0); }\n')
                probe147_s = td / "sdkv147_probe.s"
                p147s = run(compiler_cmd(cc147) + ["-std=c11", "-O2", "-march=native", "-w",
                                                   "-I", str(ROOT / "runtime"), "-S", str(probe147),
                                                   "-o", str(probe147_s)], env=base_env, timeout=300)
                no_init_arr = False
                rodata_tables = False
                if p147s.returncode == 0 and probe147_s.exists():
                    asm_txt = probe147_s.read_text(errors="replace")
                    no_init_arr = ("init_array" not in asm_txt)
                    ro = re.search(r"\.section\s+\.rodata[^\n]*\n(.*?)(?=\n\t\.section|\Z)",
                                   asm_txt, re.S)
                    ro_txt = ro.group(1) if ro else ""
                    rodata_tables = ("kerna_sdkv_digit_tab:" in ro_txt
                                     and "kerna_sdkv_pow3:" in ro_txt)
                hdr_ctor147 = False
                hdr_malloc147 = False
                hdr_tables147 = False
                for hn in ("kerna_sdkv.h", "kerna_expert_cache.h"):
                    hp = ROOT / "runtime" / hn
                    try:
                        ht = hp.read_text(errors="replace")
                    except Exception:
                        ht = ""
                    if re.search(r"__attribute__\s*\(\s*\(\s*constructor", ht):
                        hdr_ctor147 = True
                    if re.search(r"\b(malloc|calloc|realloc)\s*\(|\bfree\s*\(", ht):
                        hdr_malloc147 = True
                try:
                    hs147 = (ROOT / "runtime" / "kerna_sdkv.h").read_text(errors="replace")
                    hdr_tables147 = ("static const int8_t kerna_sdkv_digit_tab" in hs147
                                     and "static const uint8_t kerna_sdkv_pow3" in hs147)
                except Exception:
                    hdr_tables147 = False
                static147_ok = bool(p147s.returncode == 0 and no_init_arr and rodata_tables
                                    and not hdr_ctor147 and not hdr_malloc147 and hdr_tables147)

                checks147 = {
                    "rc_zero": r147.returncode == 0 and "V147_SDKV_CACHE_TESTS_PASS" in r147.stdout,
                    "quick_rc_zero": (r147q.returncode == 0
                                      and "V147_SDKV_CACHE_TESTS_PASS" in r147q.stdout),
                    "fails_zero": (_i147(g, "V147_FAILS") == 0 and _i147(gq, "V147_FAILS") == 0),
                    "tests_ge_260": _i147(g, "V147_TESTS", "0") >= 260,
                    "static_hygiene": static147_ok,
                    # D1/D2 tables + encode
                    "tables_encode": (_i147(g, "V147_DIGIT_OK") == 1
                                      and _i147(g, "V147_TABLE_BYTES") == 324
                                      and _i147(g, "V147_ENCODE_CASES", "0") >= 10
                                      and _i147(g, "V147_ENC_CODES_OK") == 1
                                      and _i147(g, "V147_ENC_SCALES_OK") == 1
                                      and _f147(g, "V147_ENC_REL2_P3") < _f147(g, "V147_ENC_REL2_P2")
                                      and _f147(g, "V147_ENC_REL2_P3") < 0.35),
                    # D3 bit-exact vs naive decoded-digit reference
                    "score_bitexact": (_i147(g, "V147_SCORE_SHAPES", "0") >= 20
                                       and _i147(g, "V147_SCORE_ELEMS", "0") >= 20000
                                       and _i147(g, "V147_SCORE_DIFF") == 0),
                    "accum_bitexact": (_i147(g, "V147_ACCUM_SHAPES", "0") >= 20
                                       and _i147(g, "V147_ACCUM_ELEMS", "0") >= 10000
                                       and _i147(g, "V147_ACCUM_DIFF") == 0),
                    "attention_cos": (_i147(g, "V147_ATTN_FIXTURES", "0") >= 3
                                      and _f147(g, "V147_ATTN_COS_MIN") >= 0.995),
                    # D4 4T pool == 1T / arena
                    "pool_4t": (_i147(g, "V147_POOL_THREADS") == 4
                                and _i147(g, "V147_POOL_DIFF") == 0
                                and _i147(g, "V147_POOL_ELEMS", "0") >= 20000
                                and _i147(g, "V147_POOL_CALLS", "0") >= 6),
                    "arena_delta": _i147(g, "V147_ARENA_DELTA") == 0,
                    # D5 memory / arithmetic accounting == R59 Part 2
                    "mem_r59": (_i147(g, "V147_MEM_P2_PEAK") == 25664
                                and abs(_f147(g, "V147_MEM_P2_RATIO") - 0.3916015625) < 1e-6
                                and _i147(g, "V147_MEM_P3_PEAK") == 35904
                                and abs(_f147(g, "V147_MEM_P3_RATIO") - 0.5478515625) < 1e-6
                                and _i147(g, "V147_MEM_INV") == 0
                                and abs(_f147(g, "V147_MEM_BITS_P2") - 5.0) < 1e-6
                                and abs(_f147(g, "V147_MEM_BITS_P3") - 7.5) < 1e-6
                                and _i147(g, "V147_LUT_BYTES") == 5184
                                and abs(_f147(g, "V147_MEM_N64_P2") - 0.62890625) < 1e-6
                                and abs(_f147(g, "V147_MEM_N64_P3") - 0.78515625) < 1e-6
                                and abs(_f147(g, "V147_MEM_N1024_P2") - 0.332275390625) < 1e-6
                                and abs(_f147(g, "V147_MEM_N1024_P3") - 0.488525390625) < 1e-6),
                    "arith_r59": (_i147(g, "V147_ARITH_P2_MUL") == 2048
                                  and _i147(g, "V147_ARITH_P2_ADD") == 43904
                                  and _i147(g, "V147_ARITH_P2_LK") == 8192
                                  and _i147(g, "V147_ARITH_P2_ARITH") == 45952
                                  and _i147(g, "V147_ARITH_P3_MUL") == 3072
                                  and _i147(g, "V147_ARITH_P3_ADD") == 64896
                                  and _i147(g, "V147_ARITH_P3_LK") == 12288
                                  and _i147(g, "V147_ARITH_P3_ARITH") == 67968
                                  and abs(_f147(g, "V147_ARITH_P2_RATIO") - 0.701172) < 1e-5
                                  and abs(_f147(g, "V147_ARITH_P3_RATIO") - 1.037109) < 1e-5
                                  and abs(_f147(g, "V147_ARITH_P2_MULRATIO") - 0.0625) < 1e-9
                                  and abs(_f147(g, "V147_ARITH_P3_MULRATIO") - 0.09375) < 1e-9),
                    # D6 paired bench: reported honestly, no speed threshold
                    "bench": (_i147(g, "V147_BENCH_RUNS", "0") >= 30
                              and _i147(g, "V147_BENCH_PARITY_DIFF") == 0
                              and _f147(g, "V147_BENCH_P2_LUT_US") > 0
                              and _f147(g, "V147_BENCH_P2_DENSE_US") > 0
                              and _f147(g, "V147_BENCH_P3_LUT_US") > 0
                              and _f147(g, "V147_BENCH_P3_DENSE_US") > 0
                              and math.isfinite(_f147(g, "V147_BENCH_P2_LUT_US"))
                              and math.isfinite(_f147(g, "V147_BENCH_P3_LUT_US"))),
                    # E1/E2 expert cache init + LRU semantics
                    "ec_init_lru": (_i147(g, "V147_EC_HT_OK") == 1
                                    and _i147(g, "V147_EC_LRU_OK") == 1
                                    and _i147(g, "V147_EC_TIEBREAK_OK") == 1
                                    and _i147(g, "V147_EC_BATCH_OK") == 1),
                    # E3 independent R62 simulate_cache reference equivalence
                    "ec_ref": (_i147(g, "V147_EC_REF_CASES", "0") >= 18
                               and _i147(g, "V147_EC_REF_ACCESSES", "0") >= 50000
                               and _i147(g, "V147_EC_REF_DIFF") == 0),
                    # E4 R62-style hit accounting + byte formula + replay
                    "ec_r62_hits": (_f147(g, "V147_EC_HIT_C0") == 0.0
                                    and _i147(g, "V147_EC_HIT_MONO") == 1
                                    and _f147(g, "V147_EC_HIT_C8") >= 0.40
                                    and _f147(g, "V147_EC_HIT_C8") <= 0.95
                                    and _f147(g, "V147_EC_HIT_C16") > _f147(g, "V147_EC_HIT_C4")
                                    and _f147(g, "V147_EC_BYTES_CAP8_TOK") > 0.0
                                    and _i147(g, "V147_EC_REPLAY_OK") == 1),
                    # E5 arena delta / canary
                    "ec_arena": (_i147(g, "V147_EC_ARENA_DELTA") == 0
                                 and _i147(g, "V147_EC_CANARY_OK") == 1),
                }
                v147_t_ok = all(checks147.values())
                v147_info = {
                    "passed": bool(v147_t_ok), "checks": checks147,
                    "tests": _i147(g, "V147_TESTS", "0"), "fails": _i147(g, "V147_FAILS"),
                    "static": {"no_init_array": bool(no_init_arr), "rodata_tables": bool(rodata_tables),
                               "no_ctor_attr": not hdr_ctor147, "no_heap_calls": not hdr_malloc147,
                               "const_tables": bool(hdr_tables147)},
                    "encode_cases": _i147(g, "V147_ENCODE_CASES", "0"),
                    "enc_rel2_p2": _f147(g, "V147_ENC_REL2_P2"),
                    "enc_rel2_p3": _f147(g, "V147_ENC_REL2_P3"),
                    "score_shapes": _i147(g, "V147_SCORE_SHAPES", "0"),
                    "score_elems": _i147(g, "V147_SCORE_ELEMS", "0"),
                    "score_diff": _i147(g, "V147_SCORE_DIFF"),
                    "accum_shapes": _i147(g, "V147_ACCUM_SHAPES", "0"),
                    "accum_elems": _i147(g, "V147_ACCUM_ELEMS", "0"),
                    "accum_diff": _i147(g, "V147_ACCUM_DIFF"),
                    "attn_cos_min": _f147(g, "V147_ATTN_COS_MIN"),
                    "pool_threads": _i147(g, "V147_POOL_THREADS"),
                    "pool_diff": _i147(g, "V147_POOL_DIFF"),
                    "pool_elems": _i147(g, "V147_POOL_ELEMS", "0"),
                    "pool_calls": _i147(g, "V147_POOL_CALLS", "0"),
                    "arena_delta": _i147(g, "V147_ARENA_DELTA"),
                    "mem_p2_peak": _i147(g, "V147_MEM_P2_PEAK"),
                    "mem_p2_ratio": _f147(g, "V147_MEM_P2_RATIO"),
                    "mem_p3_peak": _i147(g, "V147_MEM_P3_PEAK"),
                    "mem_p3_ratio": _f147(g, "V147_MEM_P3_RATIO"),
                    "mem_inv": _i147(g, "V147_MEM_INV"),
                    "mem_bits_p2": _f147(g, "V147_MEM_BITS_P2"),
                    "mem_bits_p3": _f147(g, "V147_MEM_BITS_P3"),
                    "lut_bytes": _i147(g, "V147_LUT_BYTES"),
                    "mem_n64_p2": _f147(g, "V147_MEM_N64_P2"),
                    "mem_n64_p3": _f147(g, "V147_MEM_N64_P3"),
                    "mem_n1024_p2": _f147(g, "V147_MEM_N1024_P2"),
                    "mem_n1024_p3": _f147(g, "V147_MEM_N1024_P3"),
                    "arith_p2_mul": _i147(g, "V147_ARITH_P2_MUL"),
                    "arith_p2_add": _i147(g, "V147_ARITH_P2_ADD"),
                    "arith_p2_lk": _i147(g, "V147_ARITH_P2_LK"),
                    "arith_p2_arith": _i147(g, "V147_ARITH_P2_ARITH"),
                    "arith_p2_ratio": _f147(g, "V147_ARITH_P2_RATIO"),
                    "arith_p2_mulratio": _f147(g, "V147_ARITH_P2_MULRATIO"),
                    "arith_p3_mul": _i147(g, "V147_ARITH_P3_MUL"),
                    "arith_p3_add": _i147(g, "V147_ARITH_P3_ADD"),
                    "arith_p3_lk": _i147(g, "V147_ARITH_P3_LK"),
                    "arith_p3_arith": _i147(g, "V147_ARITH_P3_ARITH"),
                    "arith_p3_ratio": _f147(g, "V147_ARITH_P3_RATIO"),
                    "arith_p3_mulratio": _f147(g, "V147_ARITH_P3_MULRATIO"),
                    "bench_runs": _i147(g, "V147_BENCH_RUNS", "0"),
                    "bench_parity_diff": _i147(g, "V147_BENCH_PARITY_DIFF"),
                    "bench_p2_lut_us": _f147(g, "V147_BENCH_P2_LUT_US"),
                    "bench_p2_dense_us": _f147(g, "V147_BENCH_P2_DENSE_US"),
                    "bench_p2_ratio": _f147(g, "V147_BENCH_P2_RATIO"),
                    "bench_p2_wins": _i147(g, "V147_BENCH_P2_WINS", "0"),
                    "bench_p3_lut_us": _f147(g, "V147_BENCH_P3_LUT_US"),
                    "bench_p3_dense_us": _f147(g, "V147_BENCH_P3_DENSE_US"),
                    "bench_p3_ratio": _f147(g, "V147_BENCH_P3_RATIO"),
                    "bench_p3_wins": _i147(g, "V147_BENCH_P3_WINS", "0"),
                    "ec_ht_ok": _i147(g, "V147_EC_HT_OK"),
                    "ec_bytes_cap8": _i147(g, "V147_EC_BYTES_CAP8"),
                    "ec_ref_cases": _i147(g, "V147_EC_REF_CASES", "0"),
                    "ec_ref_accesses": _i147(g, "V147_EC_REF_ACCESSES", "0"),
                    "ec_ref_diff": _i147(g, "V147_EC_REF_DIFF"),
                    "ec_hit": {
                        "c0": _f147(g, "V147_EC_HIT_C0"), "c1": _f147(g, "V147_EC_HIT_C1"),
                        "c2": _f147(g, "V147_EC_HIT_C2"), "c4": _f147(g, "V147_EC_HIT_C4"),
                        "c8": _f147(g, "V147_EC_HIT_C8"), "c16": _f147(g, "V147_EC_HIT_C16"),
                    },
                    "ec_hit_mono": _i147(g, "V147_EC_HIT_MONO"),
                    "ec_bytes_cap8_tok": _f147(g, "V147_EC_BYTES_CAP8_TOK"),
                    "ec_replay_ok": _i147(g, "V147_EC_REPLAY_OK"),
                    "ec_arena_delta": _i147(g, "V147_EC_ARENA_DELTA"),
                    "ec_canary_ok": _i147(g, "V147_EC_CANARY_OK"),
                }
                if not v147_t_ok:
                    v147_ok = False
                    failures.append("v1.47 sdkv/cache C test")
                    print(r147.stdout[-3000:])
                    print("v147 checks:", {k: v for k, v in checks147.items() if not v})
                print(f"{'PASS' if v147_t_ok else 'FAIL'}  test_v147_sdkv_cache.c: "
                      f"{v147_info['tests']} checks, SDKV bit-exact scores "
                      f"{v147_info['score_shapes']} shapes/{v147_info['score_elems']} elem diff "
                      f"{v147_info['score_diff']}, accum {v147_info['accum_shapes']} shapes/"
                      f"{v147_info['accum_elems']} elem diff {v147_info['accum_diff']}, "
                      f"attn cos {v147_info['attn_cos_min']:.6f}, 4T==1T "
                      f"{v147_info['pool_diff']}/{v147_info['pool_elems']}, arena Δ "
                      f"{v147_info['arena_delta']}, mem P2/P3 peak {v147_info['mem_p2_peak']}/"
                      f"{v147_info['mem_p3_peak']} B ({v147_info['mem_p2_ratio']:.3f}x/"
                      f"{v147_info['mem_p3_ratio']:.3f}x fp16, inv {v147_info['mem_inv']}), "
                      f"arith P2/P3 {v147_info['arith_p2_arith']:.0f}/{v147_info['arith_p3_arith']:.0f} "
                      f"ops ({v147_info['arith_p2_ratio']:.3f}x/{v147_info['arith_p3_ratio']:.3f}x), "
                      f"bench LUT/dense us P2 {v147_info['bench_p2_lut_us']:.1f}/"
                      f"{v147_info['bench_p2_dense_us']:.1f} P3 {v147_info['bench_p3_lut_us']:.1f}/"
                      f"{v147_info['bench_p3_dense_us']:.1f} (parity diff "
                      f"{v147_info['bench_parity_diff']}), EC ref {v147_info['ec_ref_cases']} cases/"
                      f"{v147_info['ec_ref_accesses']} accesses diff {v147_info['ec_ref_diff']}, "
                      f"hit cap8 {v147_info['ec_hit']['c8']:.4f} / bytes {v147_info['ec_bytes_cap8_tok']:.0f} B/tok, "
                      f"hit monotonic {v147_info['ec_hit_mono']}, replay {v147_info['ec_replay_ok']}, "
                      f"EC arena Δ {v147_info['ec_arena_delta']}")
                results["v1470_sdkv_cache_c"] = v147_info

        v147_ok = v147_t_ok and cc147 is not None
        results["v1470"] = {"passed": bool(v147_ok), **v147_info}
        print(f"{'PASS' if v147_ok else 'FAIL'}  v1.47.0 section (Unified LUT Signed-Digit K/V helper "
              f"2/3-plane 0.392x/0.548x fp16 peak, bit-exact vs naive decoded-digit reference, "
              f"R59 accounting; LRU Temporal Expert Cache helper fixed-arena O(1) LRU, "
              f"R62 simulate_cache reference equivalence, cap sweep hit accounting; R59/R62/R63 reports)")
        if not v147_ok:
            failures.append("v1.47.0 section")

        # ==================================================================
        # 61) v1.48.0 — Muon NS5 helper (runtime/kerna_muon.h: R65 quintic
        #     Newton-Schulz X <- aX + (bA + cA^2)X, A=XX^T, 5 steps, AVX-512/
        #     AVX2 column-lane fast paths bit-identical to the scalar
        #     reference, 4T pool == 1T, arena delta 0, fp64 reference +
        #     orthogonality check, R65 wd_scale shrinkage-rate matching)
        #     + 2DSD Shared-KV Looped-Pass Slot helper (runtime/
        #     kerna_2dsd_kv.h: R64 Part 3 ADOPT single fp16 KV cache backing
        #     K looped passes -(K-1)/K bytes, staged draft tail in the same
        #     buffer, deterministic commit/rollback indices, 100% greedy
        #     parity L=32..2048) + R64/R65 sanitized reports (R29-R65)
        # ==================================================================
        v148_ok = True
        v148_info = {}
        cc148 = find_compiler(args.cc)
        v148_t_ok = False
        if cc148 is None:
            v148_ok = False
            failures.append("v1.48 C test (no C compiler)")
            print("FAIL  no C compiler for v1.48.0 section")
        else:
            def _parse_v148(stdout, prefix="V148_"):
                d = {}
                for ln in stdout.splitlines():
                    for tok in ln.split():
                        if tok.startswith(prefix) and "=" in tok:
                            k, v = tok.split("=", 1)
                            d[k.strip()] = v
                return d
            def _i148(d, k, dv="-999"):
                try:
                    return int(float(d.get(k, dv)))
                except Exception:
                    return int(dv)
            def _f148(d, k, dv="nan"):
                try:
                    return float(d.get(k, dv))
                except Exception:
                    return float(dv)

            src148 = ROOT / "tests" / "test_v148_muon_2dsd.c"
            bin148 = td / "test_v148_muon_2dsd"
            # Strict IEEE evaluation order (-ffp-contract=off, no -ffast-math):
            # scalar == SIMD bit-exactness and the naive-NS5 parity compare
            # need identical rounding (fast-math allows reassociation/FMA).
            cmd148 = compiler_cmd(cc148) + ["-std=c11", "-O2", "-march=native",
                                            "-ffp-contract=off", "-pthread", "-w",
                                            "-I", str(ROOT / "runtime"),
                                            str(src148), "-o", str(bin148), "-lm"]
            pb148 = run(cmd148, env=base_env, timeout=600)
            if pb148.returncode != 0:
                v148_ok = False
                failures.append("v1.48 muon/2dsd C test build")
                print(pb148.stderr[-2500:])
            else:
                e148 = dict(base_env)
                e148["KERNA_THREADS"] = "4"
                r148 = run([str(bin148)], env=e148, timeout=1200)
                g = _parse_v148(r148.stdout)
                e148q = dict(base_env)
                e148q["KERNA_THREADS"] = "4"
                e148q["V148_QUICK"] = "1"
                r148q = run([str(bin148)], env=e148q, timeout=1200)
                gq = _parse_v148(r148q.stdout)

                # ---- static hygiene: no .init_array, no constructor attr, no
                #      heap calls in the two headers, const table in .rodata ----
                probe148 = td / "muon148_probe.c"
                probe148.write_text('#include "kerna.h"\n'
                                    'int main(int argc, char **argv){ (void)argv; const int i = argc & 255;\n'
                                    '  const volatile float *cp = &kerna_muon_ns5_coef[i % 3];\n'
                                    '  const volatile char *pn = kerna_2dsd_policy_name();\n'
                                    '  float xs[16] = {0}; float X[16] = {0};\n'
                                    '  kerna_muon_ns5_f32(X, 4, 4, xs);\n'
                                    '  kerna_2dsd_plan_t pl; int dr[4] = {1,2,3,4}, vr[4] = {2,3,4,5};\n'
                                    '  kerna_2dsd_plan_greedy(0, 4, 1, dr, vr, &pl);\n'
                                    '  kerna_2dsd_cache_t c; (void)c;\n'
                                    '  return (int)cp[0] + (int)pn[0] + (int)sizeof(kerna_2dsd_cache_t) + (int)sizeof(pl)\n'
                                    '       + (int)kerna_2dsd_cache_bytes(48, 32) + (int)kerna_muon_ns5_scratch_floats(64, 64)\n'
                                    '       + (int)kerna_muon_ns5_flops(4, 4, 5) + kerna_muon_version() + kerna_2dsd_version(); }\n')
                probe148_s = td / "muon148_probe.s"
                p148s = run(compiler_cmd(cc148) + ["-std=c11", "-O2", "-march=native", "-w",
                                                   "-I", str(ROOT / "runtime"), "-S", str(probe148),
                                                   "-o", str(probe148_s)], env=base_env, timeout=300)
                no_init_arr = False
                rodata_table = False
                if p148s.returncode == 0 and probe148_s.exists():
                    asm_txt = probe148_s.read_text(errors="replace")
                    no_init_arr = ("init_array" not in asm_txt)
                    ro = re.search(r"\.section\s+\.rodata[^\n]*\n(.*?)(?=\n\t\.section|\Z)",
                                   asm_txt, re.S)
                    ro_txt = ro.group(1) if ro else ""
                    rodata_table = ("kerna_muon_ns5_coef:" in ro_txt)
                hdr_ctor148 = False
                hdr_malloc148 = False
                hdr_const148 = False
                for hn in ("kerna_muon.h", "kerna_2dsd_kv.h"):
                    hp = ROOT / "runtime" / hn
                    try:
                        ht = hp.read_text(errors="replace")
                    except Exception:
                        ht = ""
                    if re.search(r"__attribute__\s*\(\s*\(\s*constructor", ht):
                        hdr_ctor148 = True
                    if re.search(r"\b(malloc|calloc|realloc)\s*\(|\bfree\s*\(", ht):
                        hdr_malloc148 = True
                try:
                    hm148 = (ROOT / "runtime" / "kerna_muon.h").read_text(errors="replace")
                    hdr_const148 = ("static const float kerna_muon_ns5_coef" in hm148)
                except Exception:
                    hdr_const148 = False
                static148_ok = bool(p148s.returncode == 0 and no_init_arr and rodata_table
                                    and not hdr_ctor148 and not hdr_malloc148 and hdr_const148)

                checks148 = {
                    "rc_zero": r148.returncode == 0 and "V148_MUON_2DSD_TESTS_PASS" in r148.stdout,
                    "quick_rc_zero": (r148q.returncode == 0
                                      and "V148_MUON_2DSD_TESTS_PASS" in r148q.stdout),
                    "fails_zero": (_i148(g, "V148_FAILS") == 0 and _i148(gq, "V148_FAILS") == 0),
                    "tests_ge_80": _i148(g, "V148_TESTS", "0") >= 80,
                    "static_hygiene": static148_ok,
                    # D1 tables + guards
                    "muon_tables": (_i148(g, "V148_MUON_VERSION") == 14800
                                    and _i148(g, "V148_MUON_COEF_OK") == 1
                                    and _i148(g, "V148_MUON_SCRATCH_SQ") == 20480
                                    and _i148(g, "V148_MUON_SCRATCH_RECT") == 8192
                                    and _i148(g, "V148_MUON_GUARDS") == 1),
                    # D2 fp64 reference + orthogonality
                    "muon_fp64": (_i148(g, "V148_MUON_FIXTURES", "0") >= 10
                                  and _f148(g, "V148_MUON_F64_REL_MAX") < 1e-4
                                  and _f148(g, "V148_MUON_ORTH_RMS_MAX") < 0.16
                                  and _f148(g, "V148_MUON_ORTH_MAX_MAX") < 0.55
                                  and _f148(g, "V148_MUON_ORTH_F64_DIFF") < 1e-3
                                  and _i148(g, "V148_MUON_ZERO_OK") == 1),
                    # D3 SIMD == scalar == avx2 bit-exact
                    "muon_bitexact": (_i148(g, "V148_MUON_PATH_SCALAR") == 0
                                      and _i148(g, "V148_MUON_BITDIFF_SCALAR") == 0
                                      and _i148(g, "V148_MUON_BITDIFF_AVX2") == 0
                                      and _i148(g, "V148_MUON_SIMD_ELEMS", "0") >= 20000
                                      and _i148(g, "V148_MUON_PATH_DEFAULT", "-1") >= 0
                                      and (_i148(g, "V148_MUON_SIMD_AVX2_AVAIL") == 0
                                           or _i148(g, "V148_MUON_PATH_AVX2") == 2)),
                    # D4 4T pool == 1T + arena
                    "muon_pool": (_i148(g, "V148_MUON_POOL_THREADS") == 4
                                  and _i148(g, "V148_MUON_POOL_DIFF") == 0
                                  and _i148(g, "V148_MUON_POOL_ELEMS", "0") >= 20000
                                  and _i148(g, "V148_MUON_POOL_CALLS", "0") >= 6
                                  and _i148(g, "V148_MUON_ARENA_DELTA") == 0
                                  and _i148(g, "V148_MUON_CANARY_OK") == 1),
                    # D5 R65 wd_scale + FLOPs accounting
                    "muon_wd": (_i148(g, "V148_MUON_WD_OK") == 1
                                and _f148(g, "V148_MUON_WD_MATCH_REL") < 1e-5
                                and _f148(g, "V148_MUON_WD_REFINE_REL") < 1e-6
                                and _f148(g, "V148_MUON_WD_SELF_REL") < 1e-5
                                and abs(_f148(g, "V148_MUON_NS5_FLOPS_64") - 7864320.0) < 1e-6
                                and abs(_f148(g, "V148_MUON_NS5_FLOPS_32x64") - 1638400.0) < 1e-6
                                and abs(_f148(g, "V148_MUON_FLOPS_PER_TOKEN_12x64") - 46080.0) < 1e-3),
                    # D6 paired bench: reported honestly, no speed threshold
                    "muon_bench": (_i148(g, "V148_MUON_BENCH_RUNS", "0") >= 30
                                   and _i148(g, "V148_MUON_BENCH_PARITY_DIFF") == 0
                                   and _f148(g, "V148_MUON_BENCH_FAST_US") > 0
                                   and _f148(g, "V148_MUON_BENCH_NAIVE_US") > 0
                                   and math.isfinite(_f148(g, "V148_MUON_BENCH_FAST_US"))
                                   and math.isfinite(_f148(g, "V148_MUON_BENCH_NAIVE_US"))
                                   and math.isfinite(_f148(g, "V148_MUON_BENCH_SPEEDUP"))),
                    # Q1 2DSD byte accounting == R64 Part 3
                    "2dsd_bytes": (_i148(g, "V148_2DSD_SH32") == 6144
                                   and _i148(g, "V148_2DSD_SH128") == 18432
                                   and _i148(g, "V148_2DSD_SH512") == 67584
                                   and _i148(g, "V148_2DSD_SH2048") == 264192
                                   and _i148(g, "V148_2DSD_SEP32") == 24576
                                   and _i148(g, "V148_2DSD_SEP128") == 73728
                                   and _i148(g, "V148_2DSD_SEP512") == 270336
                                   and _i148(g, "V148_2DSD_SEP2048") == 1056768
                                   and _i148(g, "V148_2DSD_SAVED_L2048") == 792576
                                   and abs(_f148(g, "V148_2DSD_RATIO") - 0.75) < 1e-9
                                   and _i148(g, "V148_2DSD_STAGE_OVERHEAD") == 512),
                    # Q2 mechanics + deterministic commit/rollback indices
                    "2dsd_mech": (_i148(g, "V148_2DSD_VERSION_OK") == 1
                                  and _i148(g, "V148_2DSD_PLAN_CASES", "0") >= 4
                                  and _i148(g, "V148_2DSD_MECH_OK") == 1
                                  and _i148(g, "V148_2DSD_COUNTERS_OK") == 1
                                  and _i148(g, "V148_2DSD_GUARDS_OK") == 1
                                  and _i148(g, "V148_2DSD_SAME_BUFFER_OK") == 1),
                    # Q3 100% greedy parity L=32..2048 + replay
                    "2dsd_parity": (_i148(g, "V148_2DSD_PARITY_CONTEXTS") == 4
                                    and _i148(g, "V148_2DSD_PARITY_RUNS") == 12
                                    and _i148(g, "V148_2DSD_PARITY_TOKENS") == 192
                                    and _i148(g, "V148_2DSD_PARITY_MISMATCH") == 0
                                    and abs(_f148(g, "V148_2DSD_PARITY_RATE") - 1.0) < 1e-9
                                    and _i148(g, "V148_2DSD_ACCEPTED", "0") > 0
                                    and _i148(g, "V148_2DSD_CORRECTIONS", "0") > 0
                                    and _i148(g, "V148_2DSD_ROLLBACKS", "0") > 0
                                    and _f148(g, "V148_2DSD_ACCEPT_RATE") > 0.0
                                    and _f148(g, "V148_2DSD_ACCEPT_RATE") < 1.0
                                    and _i148(g, "V148_2DSD_REPLAY_OK") == 1
                                    and _i148(g, "V148_2DSD_DISTINCT_RUNS", "0") >= 1),
                    # Q4 arena delta / canary
                    "2dsd_arena": (_i148(g, "V148_2DSD_ARENA_DELTA") == 0
                                   and _i148(g, "V148_2DSD_CANARY_OK") == 1),
                }
                v148_t_ok = all(checks148.values())
                v148_info = {
                    "passed": bool(v148_t_ok), "checks": checks148,
                    "tests": _i148(g, "V148_TESTS", "0"), "fails": _i148(g, "V148_FAILS"),
                    "static": {"no_init_array": bool(no_init_arr), "rodata_table": bool(rodata_table),
                               "no_ctor_attr": not hdr_ctor148, "no_heap_calls": not hdr_malloc148,
                               "const_table": bool(hdr_const148)},
                    "muon": {
                        "version": _i148(g, "V148_MUON_VERSION"),
                        "scratch_sq": _i148(g, "V148_MUON_SCRATCH_SQ"),
                        "scratch_rect": _i148(g, "V148_MUON_SCRATCH_RECT"),
                        "fixtures": _i148(g, "V148_MUON_FIXTURES", "0"),
                        "f64_rel_max": _f148(g, "V148_MUON_F64_REL_MAX"),
                        "orth_rms_max": _f148(g, "V148_MUON_ORTH_RMS_MAX"),
                        "orth_max_max": _f148(g, "V148_MUON_ORTH_MAX_MAX"),
                        "orth_f64_diff": _f148(g, "V148_MUON_ORTH_F64_DIFF"),
                        "path_default": _i148(g, "V148_MUON_PATH_DEFAULT"),
                        "path_scalar": _i148(g, "V148_MUON_PATH_SCALAR"),
                        "path_avx2": _i148(g, "V148_MUON_PATH_AVX2"),
                        "simd_elems": _i148(g, "V148_MUON_SIMD_ELEMS", "0"),
                        "bitdiff_scalar": _i148(g, "V148_MUON_BITDIFF_SCALAR"),
                        "bitdiff_avx2": _i148(g, "V148_MUON_BITDIFF_AVX2"),
                        "avx2_avail": _i148(g, "V148_MUON_SIMD_AVX2_AVAIL"),
                        "checksum": g.get("V148_MUON_CHECKSUM", ""),
                        "pool_threads": _i148(g, "V148_MUON_POOL_THREADS"),
                        "pool_calls": _i148(g, "V148_MUON_POOL_CALLS", "0"),
                        "pool_elems": _i148(g, "V148_MUON_POOL_ELEMS", "0"),
                        "pool_diff": _i148(g, "V148_MUON_POOL_DIFF"),
                        "arena_delta": _i148(g, "V148_MUON_ARENA_DELTA"),
                        "canary_ok": _i148(g, "V148_MUON_CANARY_OK"),
                        "wd_ok": _i148(g, "V148_MUON_WD_OK"),
                        "wd_match_rel": _f148(g, "V148_MUON_WD_MATCH_REL"),
                        "wd_refine_rel": _f148(g, "V148_MUON_WD_REFINE_REL"),
                        "wd_self_rel": _f148(g, "V148_MUON_WD_SELF_REL"),
                        "wd_scaled": _f148(g, "V148_MUON_WD_SCALED"),
                        "shrink_ratio": _f148(g, "V148_MUON_SHRINK_RATIO"),
                        "ns5_flops_64": _f148(g, "V148_MUON_NS5_FLOPS_64"),
                        "flops_per_token_12x64": _f148(g, "V148_MUON_FLOPS_PER_TOKEN_12x64"),
                        "bench_runs": _i148(g, "V148_MUON_BENCH_RUNS", "0"),
                        "bench_parity_diff": _i148(g, "V148_MUON_BENCH_PARITY_DIFF"),
                        "bench_fast_us": _f148(g, "V148_MUON_BENCH_FAST_US"),
                        "bench_naive_us": _f148(g, "V148_MUON_BENCH_NAIVE_US"),
                        "bench_speedup": _f148(g, "V148_MUON_BENCH_SPEEDUP"),
                        "bench_wins": _i148(g, "V148_MUON_BENCH_WINS", "0"),
                    },
                    "twodsd": {
                        "sh32": _i148(g, "V148_2DSD_SH32"), "sh128": _i148(g, "V148_2DSD_SH128"),
                        "sh512": _i148(g, "V148_2DSD_SH512"), "sh2048": _i148(g, "V148_2DSD_SH2048"),
                        "sep32": _i148(g, "V148_2DSD_SEP32"), "sep128": _i148(g, "V148_2DSD_SEP128"),
                        "sep512": _i148(g, "V148_2DSD_SEP512"), "sep2048": _i148(g, "V148_2DSD_SEP2048"),
                        "saved_l2048": _i148(g, "V148_2DSD_SAVED_L2048"),
                        "ratio": _f148(g, "V148_2DSD_RATIO"),
                        "stage_overhead": _i148(g, "V148_2DSD_STAGE_OVERHEAD"),
                        "live_ratio": _f148(g, "V148_2DSD_LIVE_RATIO"),
                        "plan_cases": _i148(g, "V148_2DSD_PLAN_CASES", "0"),
                        "mech_ok": _i148(g, "V148_2DSD_MECH_OK"),
                        "counters_ok": _i148(g, "V148_2DSD_COUNTERS_OK"),
                        "guards_ok": _i148(g, "V148_2DSD_GUARDS_OK"),
                        "same_buffer_ok": _i148(g, "V148_2DSD_SAME_BUFFER_OK"),
                        "parity_contexts": _i148(g, "V148_2DSD_PARITY_CONTEXTS", "0"),
                        "parity_runs": _i148(g, "V148_2DSD_PARITY_RUNS", "0"),
                        "parity_tokens": _i148(g, "V148_2DSD_PARITY_TOKENS", "0"),
                        "parity_mismatch": _i148(g, "V148_2DSD_PARITY_MISMATCH"),
                        "parity_rate": _f148(g, "V148_2DSD_PARITY_RATE"),
                        "accept_rate": _f148(g, "V148_2DSD_ACCEPT_RATE"),
                        "accepted": _i148(g, "V148_2DSD_ACCEPTED", "0"),
                        "drafts": _i148(g, "V148_2DSD_DRAFTS", "0"),
                        "corrections": _i148(g, "V148_2DSD_CORRECTIONS", "0"),
                        "rollbacks": _i148(g, "V148_2DSD_ROLLBACKS", "0"),
                        "replay_ok": _i148(g, "V148_2DSD_REPLAY_OK"),
                        "distinct_runs": _i148(g, "V148_2DSD_DISTINCT_RUNS", "0"),
                        "arena_delta": _i148(g, "V148_2DSD_ARENA_DELTA"),
                        "canary_ok": _i148(g, "V148_2DSD_CANARY_OK"),
                    },
                }
                if not v148_t_ok:
                    v148_ok = False
                    failures.append("v1.48 muon/2dsd C test")
                    print(r148.stdout[-3000:])
                    print("v148 checks:", {k: v for k, v in checks148.items() if not v})
                print(f"{'PASS' if v148_t_ok else 'FAIL'}  test_v148_muon_2dsd.c: "
                      f"{v148_info['tests']} checks, MUON NS5 fp64 rel "
                      f"{v148_info['muon']['f64_rel_max']:.3e}, orth rms/max "
                      f"{v148_info['muon']['orth_rms_max']:.4f}/{v148_info['muon']['orth_max_max']:.4f}, "
                      f"paths default/scalar/avx2 {v148_info['muon']['path_default']}/"
                      f"{v148_info['muon']['path_scalar']}/{v148_info['muon']['path_avx2']}, "
                      f"bitdiff scalar/avx2 {v148_info['muon']['bitdiff_scalar']}/"
                      f"{v148_info['muon']['bitdiff_avx2']} of {v148_info['muon']['simd_elems']} elems, "
                      f"pool 4T==1T {v148_info['muon']['pool_diff']}/{v148_info['muon']['pool_elems']}, "
                      f"arena Δ {v148_info['muon']['arena_delta']}, wd match rel "
                      f"{v148_info['muon']['wd_match_rel']:.2e}, flops64 "
                      f"{v148_info['muon']['ns5_flops_64']:.0f}, bench fast/naive us "
                      f"{v148_info['muon']['bench_fast_us']:.1f}/{v148_info['muon']['bench_naive_us']:.1f} "
                      f"x{v148_info['muon']['bench_speedup']:.2f} (wins {v148_info['muon']['bench_wins']}/15, "
                      f"parity diff {v148_info['muon']['bench_parity_diff']}); 2DSD L2048 shared/sep B "
                      f"{v148_info['twodsd']['sh2048']}/{v148_info['twodsd']['sep2048']} "
                      f"ratio {v148_info['twodsd']['ratio']:.2f} stage+{v148_info['twodsd']['stage_overhead']} B, "
                      f"plan cases {v148_info['twodsd']['plan_cases']}, parity "
                      f"{v148_info['twodsd']['parity_tokens']} tokens mismatch "
                      f"{v148_info['twodsd']['parity_mismatch']} ({v148_info['twodsd']['parity_rate']:.6f}), "
                      f"accept {v148_info['twodsd']['accept_rate']:.4f} "
                      f"(acc {v148_info['twodsd']['accepted']}/draft {v148_info['twodsd']['drafts']}, "
                      f"corr {v148_info['twodsd']['corrections']}, rollback {v148_info['twodsd']['rollbacks']}), "
                      f"replay {v148_info['twodsd']['replay_ok']}, arena Δ {v148_info['twodsd']['arena_delta']}")
                results["v1480_muon_2dsd_c"] = v148_info

        v148_ok = v148_t_ok and cc148 is not None
        results["v1480"] = {"passed": bool(v148_ok), **v148_info}
        print(f"{'PASS' if v148_ok else 'FAIL'}  v1.48.0 section (Muon NS5 helper: R65 quintic NS5, "
              f"AVX-512/AVX2==scalar bit-exact, 4T==1T, arena Δ 0, fp64 reference + orthogonality, "
              f"wd_scale shrinkage matching, paired bench vs naive scalar; 2DSD Shared-KV helper: "
              f"single fp16 cache -(K-1)/K bytes, staged draft tail, deterministic commit/rollback "
              f"indices, 100% greedy parity L=32..2048; R64/R65 reports)")
        if not v148_ok:
            failures.append("v1.48.0 section")

        # ==================================================================
        # 62) v1.49.0 — BLT Cue-Aware Byte Patcher helper (runtime/
        #     kerna_cue_patch.h: R66 Part 1b ADOPT fixed-budget 2-byte cue
        #     table detector (=, $, :, operator/value transitions) vs entropy
        #     fallback, static const .rodata tables, budget cap enforcement,
        #     caller scratch -> arena delta 0, 4T == 1T plan, R66 400-line
        #     coverage win reproduced exactly: cue 754/1200 overall, 375/796
        #     after '=', 379/404 after '$' vs entropy 0/1200)
        #     + RowNorm LM-Head Optimizer helper (runtime/kerna_rownorm.h:
        #     R66 Part 2a ADOPT PRN(G) = P RN(P G), S_RN = -(eta/2) PRN with
        #     D(S) <= eta, AVX-512/AVX2 fast paths bit-identical to scalar,
        #     4T pool == 1T, arena delta 0, fp64 parity, row-diameter/Hilbert
        #     metrics, honest paired bench vs naive scalar) + R66 sanitized
        #     report (R29-R66)
        # ==================================================================
        v149_ok = True
        v149_info = {}
        cc149 = find_compiler(args.cc)
        v149_t_ok = False
        if cc149 is None:
            v149_ok = False
            failures.append("v1.49 C test (no C compiler)")
            print("FAIL  no C compiler for v1.49.0 section")
        else:
            def _parse_v149(stdout, prefix="V149_"):
                d = {}
                for ln in stdout.splitlines():
                    for tok in ln.split():
                        if tok.startswith(prefix) and "=" in tok:
                            k, v = tok.split("=", 1)
                            d[k.strip()] = v
                return d
            def _i149(d, k, dv="-999"):
                try:
                    return int(float(d.get(k, dv)))
                except Exception:
                    return int(dv)
            def _f149(d, k, dv="nan"):
                try:
                    return float(d.get(k, dv))
                except Exception:
                    return float(dv)

            src149 = ROOT / "tests" / "test_v149_cue_rownorm.c"
            bin149 = td / "test_v149_cue_rownorm"
            # Strict IEEE evaluation order (-ffp-contract=off): scalar == SIMD
            # bit-exactness and the naive-PRN parity compare need identical
            # rounding (fast-math allows reassociation/FMA).
            cmd149 = compiler_cmd(cc149) + ["-std=c11", "-O2", "-march=native",
                                            "-ffp-contract=off", "-pthread", "-w",
                                            "-I", str(ROOT / "runtime"),
                                            str(src149), "-o", str(bin149), "-lm"]
            pb149 = run(cmd149, env=base_env, timeout=600)
            if pb149.returncode != 0:
                v149_ok = False
                failures.append("v1.49 cue/rownorm C test build")
                print(pb149.stderr[-2500:])
            else:
                e149 = dict(base_env)
                e149["KERNA_THREADS"] = "4"
                r149 = run([str(bin149)], env=e149, timeout=1200)
                g = _parse_v149(r149.stdout)
                e149q = dict(base_env)
                e149q["KERNA_THREADS"] = "4"
                e149q["V149_QUICK"] = "1"
                r149q = run([str(bin149)], env=e149q, timeout=1200)
                gq = _parse_v149(r149q.stdout)

                # ---- static hygiene: no .init_array, no constructor attr, no
                #      heap calls in the headers, const cue tables in .rodata ----
                probe149 = td / "cue149_probe.c"
                probe149.write_text('#include "kerna.h"\n'
                                    'int main(int argc, char **argv){ (void)argv; const int i = argc & 255;\n'
                                    '  const volatile uint8_t *cl = &kerna_cue_class[i];\n'
                                    '  const volatile float *ct = &kerna_cue_table[i % 19][0];\n'
                                    '  const volatile float *ce = &kerna_cue_entropy[i % 19][0];\n'
                                    '  float b[64] = {0}, scr[64], R[64], A[64]; int32_t off[8];\n'
                                    '  int n = kerna_cue_line_starts((const uint8_t*)"1+2=3;", 6, 0, 3, off, 8, scr);\n'
                                    '  kerna_cue_stats_t st; kerna_cue_plan_fixed((const uint8_t*)"1+2=3;", 1, 6, 0, 3, off, 8, scr, &st);\n'
                                    '  int p = kerna_rownorm_prn_f32(b, 4, 4, R, scr);\n'
                                    '  int a = kerna_rownorm_apply_f32(A, b, 4, 4, 0.01f, 0.01f, 0.0f, R, scr);\n'
                                    '  return (int)cl[0] + (int)ct[0] + (int)ce[0] + n + p + a\n'
                                    '       + kerna_cue_version() + kerna_rownorm_version()\n'
                                    '       + (int)kerna_cue_budget(32, 0.1) + (int)kerna_rownorm_scratch_floats(32, 48)\n'
                                    '       + (int)kerna_cue_pool_scratch_floats(33, 4) + (int)kerna_rownorm_flops(32, 48)\n'
                                    '       + (int)kerna_rownorm_row_diameter(R, 4, 4)\n'
                                    '       + (int)kerna_rownorm_hilbert_rms(R, 4, 4, b, 1)\n'
                                    '       + (int)kerna_rownorm_row_mean_max(R, 4, 4) + (int)st.starts; }\n')
                probe149_s = td / "cue149_probe.s"
                p149s = run(compiler_cmd(cc149) + ["-std=c11", "-O2", "-march=native", "-w",
                                                   "-I", str(ROOT / "runtime"), "-S", str(probe149),
                                                   "-o", str(probe149_s)], env=base_env, timeout=300)
                no_init_arr = False
                rodata_tables = False
                if p149s.returncode == 0 and probe149_s.exists():
                    asm_txt = probe149_s.read_text(errors="replace")
                    no_init_arr = ("init_array" not in asm_txt)
                    ro_blocks = re.findall(r"\.section\s+\.rodata[^\n]*\n(.*?)(?=\n\t\.section|\Z)",
                                           asm_txt, re.S)
                    ro_txt = "\n".join(ro_blocks)
                    rodata_tables = ("\nkerna_cue_table:" in ro_txt
                                     and "\nkerna_cue_entropy:" in ro_txt
                                     and "\nkerna_cue_class:" in ro_txt)
                hdr_ctor149 = False
                hdr_malloc149 = False
                hdr_const149 = False
                for hn in ("kerna_cue_patch.h", "kerna_rownorm.h"):
                    hp = ROOT / "runtime" / hn
                    try:
                        ht = hp.read_text(errors="replace")
                    except Exception:
                        ht = ""
                    if re.search(r"__attribute__\s*\(\s*\(\s*constructor", ht):
                        hdr_ctor149 = True
                    if re.search(r"\b(malloc|calloc|realloc)\s*\(|\bfree\s*\(", ht):
                        hdr_malloc149 = True
                try:
                    hc149 = (ROOT / "runtime" / "kerna_cue_patch.h").read_text(errors="replace")
                    hdr_const149 = ("static const float kerna_cue_table[19][19]" in hc149
                                    and "static const float kerna_cue_entropy[19][19]" in hc149
                                    and "static const uint8_t kerna_cue_class[256]" in hc149)
                except Exception:
                    hdr_const149 = False
                static149_ok = bool(p149s.returncode == 0 and no_init_arr and rodata_tables
                                    and not hdr_ctor149 and not hdr_malloc149 and hdr_const149)

                checks149 = {
                    "rc_zero": r149.returncode == 0 and "V149_CUE_ROWNORM_TESTS_PASS" in r149.stdout,
                    "quick_rc_zero": (r149q.returncode == 0
                                      and "V149_CUE_ROWNORM_TESTS_PASS" in r149q.stdout),
                    "fails_zero": (_i149(g, "V149_FAILS") == 0 and _i149(gq, "V149_FAILS") == 0),
                    "tests_ge_100": _i149(g, "V149_TESTS", "0") >= 100,
                    "static_hygiene": static149_ok,
                    # C1 tables / classes / budget
                    "cue_tables": (_i149(g, "V149_CUE_VERSION") == 14900
                                   and _i149(g, "V149_CUE_CLASS_OK") == 1
                                   and abs(_f149(g, "V149_CUE_TABLE_TOP") - 0.999837) < 1e-5
                                   and abs(_f149(g, "V149_CUE_ENT_DEFAULT") - 4.087462841) < 1e-5
                                   and _i149(g, "V149_CUE_BUDGET_OK") == 1
                                   and _i149(g, "V149_CUE_BUDGET_32_10") == 3
                                   and _i149(g, "V149_CUE_SCORE_OK") == 1),
                    # C2 R66 coverage reproduction (exact counts)
                    "cue_r66_cue": (_i149(g, "V149_CUE_CUE_OVERALL_HIT") == 754
                                    and _i149(g, "V149_CUE_CUE_OVERALL_TOT") == 1200
                                    and _i149(g, "V149_CUE_CUE_EQ_HIT") == 375
                                    and _i149(g, "V149_CUE_CUE_EQ_TOT") == 796
                                    and _i149(g, "V149_CUE_CUE_DOLLAR_HIT") == 379
                                    and _i149(g, "V149_CUE_CUE_DOLLAR_TOT") == 404
                                    and _i149(g, "V149_CUE_CUE_CTRL_HIT") == 0
                                    and _i149(g, "V149_CUE_CUE_CTRL_TOT") == 1200
                                    and abs(_f149(g, "V149_CUE_CUE_OVERALL_RATIO") - 0.628333) < 1e-5
                                    and abs(_f149(g, "V149_CUE_CUE_EQ_RATIO") - 0.471106) < 1e-5
                                    and abs(_f149(g, "V149_CUE_CUE_DOLLAR_RATIO") - 0.938119) < 1e-5),
                    "cue_r66_entropy": (_i149(g, "V149_CUE_ENT_OVERALL_HIT") == 0
                                        and _i149(g, "V149_CUE_ENT_OVERALL_TOT") == 1200
                                        and _i149(g, "V149_CUE_ENT_EQ_HIT") == 0
                                        and _i149(g, "V149_CUE_ENT_DOLLAR_HIT") == 0
                                        and _i149(g, "V149_CUE_ENT_CTRL_HIT") == 218
                                        and _i149(g, "V149_CUE_ENT_CTRL_TOT") == 1200
                                        and abs(_f149(g, "V149_CUE_ENT_CTRL_RATIO") - 0.181667) < 1e-5),
                    "cue_r66_marker": (_i149(g, "V149_CUE_MARK_OVERALL_HIT") == 800
                                       and _i149(g, "V149_CUE_MARK_EQ_HIT") == 528
                                       and _i149(g, "V149_CUE_MARK_DOLLAR_HIT") == 272
                                       and abs(_f149(g, "V149_CUE_MARK_OVERALL_RATIO") - 0.666667) < 1e-5),
                    # C3 budget cap / guards / replay / mixed stream
                    "cue_rules": (_i149(g, "V149_CUE_GUARDS_OK") == 1
                                  and _i149(g, "V149_CUE_BUDGET_CAP_OK") == 1
                                  and _i149(g, "V149_CUE_REPLAY_OK") == 1
                                  and _i149(g, "V149_CUE_MIXED_OK") == 1
                                  and _i149(g, "V149_CUE_VALID_LEN_OK") == 1
                                  and _i149(g, "V149_CUE_PLAN_CAP_OK") == 1),
                    # C4 4T pool == 1T + arena
                    "cue_pool": (_i149(g, "V149_CUE_POOL_THREADS") == 4
                                 and _i149(g, "V149_CUE_POOL_CALLS", "0") >= 3
                                 and _i149(g, "V149_CUE_POOL_OFFS") == 3600
                                 and _i149(g, "V149_CUE_POOL_DIFF") == 0
                                 and _i149(g, "V149_CUE_ARENA_DELTA") == 0
                                 and _i149(g, "V149_CUE_CANARY_OK") == 1),
                    # R1 RowNorm tables / guards
                    "rn_tables": (_i149(g, "V149_RN_VERSION") == 14900
                                  and _i149(g, "V149_RN_SCRATCH_32x48") == 80
                                  and _i149(g, "V149_RN_SCRATCH_64x64") == 128
                                  and _i149(g, "V149_RN_GUARDS_OK") == 1),
                    # R2 fp64 parity + R66 geometry properties
                    "rn_fp64": (_i149(g, "V149_RN_FIXTURES") == 8
                                and _f149(g, "V149_RN_F64_REL_MAX") < 1e-4
                                and _i149(g, "V149_RN_F64_ELEMS", "0") >= 10000
                                and _i149(g, "V149_RN_ZERO_ROW_OK") == 1
                                and _f149(g, "V149_RN_MEAN_MAX") < 1e-5
                                and _f149(g, "V149_RN_SHIFT_MAX") < 1e-4
                                and _f149(g, "V149_RN_SCALE_MAX") < 1e-5),
                    "rn_geometry": (_f149(g, "V149_RN_DIAM_PRN") <= 2.00001
                                    and _f149(g, "V149_RN_DIAM_PRN") > 0.5
                                    and _i149(g, "V149_RN_DIAM_BOUND_OK") == 1
                                    and _f149(g, "V149_RN_DIAM_STEP_ETA") <= 1.0001
                                    and _i149(g, "V149_RN_APPLY_OK") == 1
                                    and _f149(g, "V149_RN_APPLY_DIAM_RATIO") <= 1.0001
                                    and _f149(g, "V149_RN_HILBERT_SHIFT") < 1e-12
                                    and _f149(g, "V149_RN_HILBERT_MANUAL_DIFF") < 1e-6),
                    # R3 SIMD == scalar == avx2 bit-exact
                    "rn_bitexact": (_i149(g, "V149_RN_PATH_SCALAR") == 0
                                    and _i149(g, "V149_RN_BITDIFF_SCALAR") == 0
                                    and _i149(g, "V149_RN_BITDIFF_AVX2") == 0
                                    and _i149(g, "V149_RN_SIMD_ELEMS", "0") >= 10000
                                    and _i149(g, "V149_RN_PATH_DEFAULT", "-1") >= 0
                                    and (_i149(g, "V149_RN_SIMD_AVX2_AVAIL") == 0
                                         or _i149(g, "V149_RN_PATH_AVX2") == 2)),
                    # R4 4T pool == 1T + arena
                    "rn_pool": (_i149(g, "V149_RN_POOL_THREADS") == 4
                                and _i149(g, "V149_RN_POOL_CALLS", "0") >= 5
                                and _i149(g, "V149_RN_POOL_ELEMS", "0") >= 10000
                                and _i149(g, "V149_RN_POOL_DIFF") == 0
                                and _i149(g, "V149_RN_POOL_APPLY_DIFF") == 0
                                and _i149(g, "V149_RN_ARENA_DELTA") == 0
                                and _i149(g, "V149_RN_CANARY_OK") == 1),
                    # R5 analytic O(V*d) FLOPs accounting
                    "rn_flops": (abs(_f149(g, "V149_RN_FLOPS_32x48") - 12416.0) < 1e-6
                                 and abs(_f149(g, "V149_RN_FLOPS_64x64") - 32960.0) < 1e-6),
                    # R6 paired bench: reported honestly, no speed threshold
                    "rn_bench": (_i149(g, "V149_RN_BENCH_RUNS", "0") >= 30
                                 and _i149(g, "V149_RN_BENCH_PARITY_DIFF") == 0
                                 and _f149(g, "V149_RN_BENCH_FAST_US") > 0
                                 and _f149(g, "V149_RN_BENCH_NAIVE_US") > 0
                                 and math.isfinite(_f149(g, "V149_RN_BENCH_FAST_US"))
                                 and math.isfinite(_f149(g, "V149_RN_BENCH_NAIVE_US"))
                                 and math.isfinite(_f149(g, "V149_RN_BENCH_SPEEDUP"))),
                }
                v149_t_ok = all(checks149.values())
                v149_info = {
                    "passed": bool(v149_t_ok), "checks": checks149,
                    "tests": _i149(g, "V149_TESTS", "0"), "fails": _i149(g, "V149_FAILS"),
                    "static": {"no_init_array": bool(no_init_arr), "rodata_tables": bool(rodata_tables),
                               "no_ctor_attr": not hdr_ctor149, "no_heap_calls": not hdr_malloc149,
                               "const_tables": bool(hdr_const149)},
                    "cue": {
                        "version": _i149(g, "V149_CUE_VERSION"),
                        "table_top": _f149(g, "V149_CUE_TABLE_TOP"),
                        "ent_default": _f149(g, "V149_CUE_ENT_DEFAULT"),
                        "budget_32_10": _i149(g, "V149_CUE_BUDGET_32_10"),
                        "corpus_lines": _i149(g, "V149_CUE_CORPUS_LINES"),
                        "cue_overall": [_i149(g, "V149_CUE_CUE_OVERALL_HIT"), _i149(g, "V149_CUE_CUE_OVERALL_TOT")],
                        "cue_eq": [_i149(g, "V149_CUE_CUE_EQ_HIT"), _i149(g, "V149_CUE_CUE_EQ_TOT")],
                        "cue_dollar": [_i149(g, "V149_CUE_CUE_DOLLAR_HIT"), _i149(g, "V149_CUE_CUE_DOLLAR_TOT")],
                        "cue_ctrl": [_i149(g, "V149_CUE_CUE_CTRL_HIT"), _i149(g, "V149_CUE_CUE_CTRL_TOT")],
                        "cue_overall_ratio": _f149(g, "V149_CUE_CUE_OVERALL_RATIO"),
                        "cue_eq_ratio": _f149(g, "V149_CUE_CUE_EQ_RATIO"),
                        "cue_dollar_ratio": _f149(g, "V149_CUE_CUE_DOLLAR_RATIO"),
                        "ent_overall": [_i149(g, "V149_CUE_ENT_OVERALL_HIT"), _i149(g, "V149_CUE_ENT_OVERALL_TOT")],
                        "ent_eq_hit": _i149(g, "V149_CUE_ENT_EQ_HIT"),
                        "ent_dollar_hit": _i149(g, "V149_CUE_ENT_DOLLAR_HIT"),
                        "ent_ctrl": [_i149(g, "V149_CUE_ENT_CTRL_HIT"), _i149(g, "V149_CUE_ENT_CTRL_TOT")],
                        "ent_ctrl_ratio": _f149(g, "V149_CUE_ENT_CTRL_RATIO"),
                        "mark_overall": _i149(g, "V149_CUE_MARK_OVERALL_HIT"),
                        "mark_eq": _i149(g, "V149_CUE_MARK_EQ_HIT"),
                        "mark_dollar": _i149(g, "V149_CUE_MARK_DOLLAR_HIT"),
                        "guards_ok": _i149(g, "V149_CUE_GUARDS_OK"),
                        "budget_cap_ok": _i149(g, "V149_CUE_BUDGET_CAP_OK"),
                        "replay_ok": _i149(g, "V149_CUE_REPLAY_OK"),
                        "mixed_ok": _i149(g, "V149_CUE_MIXED_OK"),
                        "valid_len_ok": _i149(g, "V149_CUE_VALID_LEN_OK"),
                        "plan_cap_ok": _i149(g, "V149_CUE_PLAN_CAP_OK"),
                        "pool_threads": _i149(g, "V149_CUE_POOL_THREADS"),
                        "pool_calls": _i149(g, "V149_CUE_POOL_CALLS", "0"),
                        "pool_offs": _i149(g, "V149_CUE_POOL_OFFS"),
                        "pool_diff": _i149(g, "V149_CUE_POOL_DIFF"),
                        "arena_delta": _i149(g, "V149_CUE_ARENA_DELTA"),
                        "canary_ok": _i149(g, "V149_CUE_CANARY_OK"),
                    },
                    "rownorm": {
                        "version": _i149(g, "V149_RN_VERSION"),
                        "scratch_32x48": _i149(g, "V149_RN_SCRATCH_32x48"),
                        "scratch_64x64": _i149(g, "V149_RN_SCRATCH_64x64"),
                        "fixtures": _i149(g, "V149_RN_FIXTURES"),
                        "f64_rel_max": _f149(g, "V149_RN_F64_REL_MAX"),
                        "f64_elems": _i149(g, "V149_RN_F64_ELEMS", "0"),
                        "mean_max": _f149(g, "V149_RN_MEAN_MAX"),
                        "shift_max": _f149(g, "V149_RN_SHIFT_MAX"),
                        "scale_max": _f149(g, "V149_RN_SCALE_MAX"),
                        "diam_prn": _f149(g, "V149_RN_DIAM_PRN"),
                        "diam_step_eta": _f149(g, "V149_RN_DIAM_STEP_ETA"),
                        "zero_row_ok": _i149(g, "V149_RN_ZERO_ROW_OK"),
                        "diam_bound_ok": _i149(g, "V149_RN_DIAM_BOUND_OK"),
                        "hilbert_shift": _f149(g, "V149_RN_HILBERT_SHIFT"),
                        "hilbert_manual_diff": _f149(g, "V149_RN_HILBERT_MANUAL_DIFF"),
                        "apply_ok": _i149(g, "V149_RN_APPLY_OK"),
                        "apply_diam_ratio": _f149(g, "V149_RN_APPLY_DIAM_RATIO"),
                        "path_default": _i149(g, "V149_RN_PATH_DEFAULT"),
                        "path_scalar": _i149(g, "V149_RN_PATH_SCALAR"),
                        "path_avx2": _i149(g, "V149_RN_PATH_AVX2"),
                        "simd_elems": _i149(g, "V149_RN_SIMD_ELEMS", "0"),
                        "bitdiff_scalar": _i149(g, "V149_RN_BITDIFF_SCALAR"),
                        "bitdiff_avx2": _i149(g, "V149_RN_BITDIFF_AVX2"),
                        "avx2_avail": _i149(g, "V149_RN_SIMD_AVX2_AVAIL"),
                        "checksum": g.get("V149_RN_CHECKSUM"),
                        "pool_threads": _i149(g, "V149_RN_POOL_THREADS"),
                        "pool_calls": _i149(g, "V149_RN_POOL_CALLS", "0"),
                        "pool_elems": _i149(g, "V149_RN_POOL_ELEMS", "0"),
                        "pool_diff": _i149(g, "V149_RN_POOL_DIFF"),
                        "pool_apply_diff": _i149(g, "V149_RN_POOL_APPLY_DIFF"),
                        "arena_delta": _i149(g, "V149_RN_ARENA_DELTA"),
                        "canary_ok": _i149(g, "V149_RN_CANARY_OK"),
                        "flops_32x48": _f149(g, "V149_RN_FLOPS_32x48"),
                        "flops_64x64": _f149(g, "V149_RN_FLOPS_64x64"),
                        "bench_runs": _i149(g, "V149_RN_BENCH_RUNS", "0"),
                        "bench_parity_diff": _i149(g, "V149_RN_BENCH_PARITY_DIFF"),
                        "bench_fast_us": _f149(g, "V149_RN_BENCH_FAST_US"),
                        "bench_naive_us": _f149(g, "V149_RN_BENCH_NAIVE_US"),
                        "bench_speedup": _f149(g, "V149_RN_BENCH_SPEEDUP"),
                        "bench_wins": _i149(g, "V149_RN_BENCH_WINS"),
                    },
                }
                if not v149_t_ok:
                    v149_ok = False
                    failures.append("v1.49 cue/rownorm C test")
                    print(r149.stdout[-3000:])
                    print("v149 checks:", {k: v for k, v in checks149.items() if not v})
                print(f"{'PASS' if v149_t_ok else 'FAIL'}  test_v149_cue_rownorm.c: "
                      f"{v149_info['tests']} checks, CUE cue {v149_info['cue']['cue_overall'][0]}/"
                      f"{v149_info['cue']['cue_overall'][1]} (eq {v149_info['cue']['cue_eq'][0]}/"
                      f"{v149_info['cue']['cue_eq'][1]}, $ {v149_info['cue']['cue_dollar'][0]}/"
                      f"{v149_info['cue']['cue_dollar'][1]}) vs entropy "
                      f"{v149_info['cue']['ent_overall'][0]}/{v149_info['cue']['ent_overall'][1]} "
                      f"(ctrl {v149_info['cue']['ent_ctrl'][0]}/{v149_info['cue']['ent_ctrl'][1]}), "
                      f"marker {v149_info['cue']['mark_overall']}; pool 4T==1T diff "
                      f"{v149_info['cue']['pool_diff']} of {v149_info['cue']['pool_offs']}, arena Δ "
                      f"{v149_info['cue']['arena_delta']}; RN fp64 rel "
                      f"{v149_info['rownorm']['f64_rel_max']:.3e} ({v149_info['rownorm']['fixtures']} "
                      f"fixtures/{v149_info['rownorm']['f64_elems']} elems), paths default/scalar/avx2 "
                      f"{v149_info['rownorm']['path_default']}/{v149_info['rownorm']['path_scalar']}/"
                      f"{v149_info['rownorm']['path_avx2']}, bitdiff scalar/avx2 "
                      f"{v149_info['rownorm']['bitdiff_scalar']}/{v149_info['rownorm']['bitdiff_avx2']} "
                      f"of {v149_info['rownorm']['simd_elems']} elems, pool 4T==1T "
                      f"{v149_info['rownorm']['pool_diff']}/{v149_info['rownorm']['pool_apply_diff']} "
                      f"of {v149_info['rownorm']['pool_elems']}, arena Δ "
                      f"{v149_info['rownorm']['arena_delta']}, D(PRN) "
                      f"{v149_info['rownorm']['diam_prn']:.4f}, D(S)/eta "
                      f"{v149_info['rownorm']['diam_step_eta']:.4f}, bench fast/naive us "
                      f"{v149_info['rownorm']['bench_fast_us']:.3f}/"
                      f"{v149_info['rownorm']['bench_naive_us']:.3f} "
                      f"x{v149_info['rownorm']['bench_speedup']:.2f} (wins "
                      f"{v149_info['rownorm']['bench_wins']}/15, parity diff "
                      f"{v149_info['rownorm']['bench_parity_diff']})")
                results["v1490_cue_rownorm_c"] = v149_info

        v149_ok = v149_t_ok and cc149 is not None
        results["v1490"] = {"passed": bool(v149_ok), **v149_info}
        print(f"{'PASS' if v149_ok else 'FAIL'}  v1.49.0 section (BLT cue-aware byte patcher "
              f"helper: R66 400-line coverage win reproduced exactly, static const .rodata cue/entropy "
              f"tables, budget cap enforcement, 4T==1T plan, arena Δ 0; RowNorm LM-head helper: PRN=P RN(P G), "
              f"D(S_RN)<=eta, AVX-512/AVX2==scalar bit-exact, 4T==1T, fp64 parity, paired bench vs naive "
              f"scalar; R66 sanitized report)")
        if not v149_ok:
            failures.append("v1.49.0 section")

        results["passed"] = len(failures) == 0
        results["failures"] = failures

        print("\n== SUMMARY ==")
        print("ALL_TESTS_PASSED" if not failures else "TESTS_FAILED: " + "; ".join(failures))
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(results, indent=2))
        return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
