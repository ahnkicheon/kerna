# Kerna closed-loop verification harness

Implements blueprint §8 ("Tesla-style closed loop"): pre-register -> implement in
Kerna -> static verify -> run on fixed seeds -> gate/verdict -> record in an
append-only ledger.

```
harness/
  closed_loop.py          generates .krn per arm, compiles with kernac, runs,
                          aggregates seeds, appends verdict records
  rsi_experiments.py      v0.3.0 RSI #1/#2: early-exit, Net2Net self-growth,
                          LR + LayerScale sweep on A2_k2/A2_k4
  rsi_loop.py             v0.3.0 RSI #3: 3-generation bounded mutation loop
                          (propose -> build -> verify-grad -> train/eval -> keep/reject)
  arch_v4.py              v0.4.0 champion architecture ablation on the HARDER
                          `mix_induction` task (6 arms x 5 seeds, 1200 steps)
  rsi_loop_v4.py          v0.4.0 RSI gens 4-6: 3-seed screen, >1 sigma ->
                          automatic 5-seed confirmation rerun, pre-registered gates
  rsi_v030_results.json   early-exit / Net2Net / LR-sweep raw results
  rsi_loop_summary.json   per-generation RSI loop proposals, verdicts, final parent
  arch_v4_results.json    v0.4.0 ablation raw results (paired deltas, EE thresholds)
  rsi_loop_v4_summary.json v0.4.0 RSI gens 4-6 screen/confirmation logs
  hypotheses/H-000*.yaml  pre-registered claims, gates, falsification conditions
  ledger.jsonl            append-only, one JSON record per verdict
  ledger.md               human-readable table generated from ledger.jsonl
  runs/<arm>_s<seed>/     model.krn (generated source), meta.json, metrics.json,
                          stdout.txt, stderr.txt (binaries are git-ignored)
```

## Reproduce

```bash
export KERNAC_CC=/path/to/zig          # or gcc / clang
python3 harness/closed_loop.py --seeds 5 --steps 150 --threads 4
# v0.3.0 RSI experiments (early-exit, Net2Net self-growth, LR/LayerScale sweep)
python3 harness/rsi_experiments.py --phases early_exit,net2net,lr_sweep --seeds 101,202,303
# v0.3.0 3-generation automated mutation loop (appends to harness/ledger.jsonl)
python3 harness/rsi_loop.py --seeds 101,202,303 --steps 150 --threads 4
# v0.4.0 unified champion ablation on the harder mix_induction task (5 seeds, 1200 steps)
python3 harness/arch_v4.py --steps 1200 --threads 4 --emit-example
# v1.9.0 release bench: BF16 activation block (f32 vs bf16) + K-axis KV decode arms
python3 harness/bench_v190.py --threads 4 --trials 3      # -> benchmarks/v190_release_results.json
# v1.9.0 NumPy/PyTorch parity (bf16 RNE against torch.bfloat16 + K-axis arms)
python3 tests/test_v19_parity.py --kernac ./kernac --threads 4
# v1.10.0 release bench: pc4 decode arms (f32 / gala_i84 / pc4 group 128,16) + Neo matmul_bf16 tile A/B
python3 harness/bench_v1100.py --threads 4 --trials 5     # -> benchmarks/v1100_release_results.json
# v1.10.0 Neo measured-feedback tile autotuner (writes benchmarks/neo_autotune_results.json + runtime/kerna_autotune_bf16.h)
python3 tools/neo_autotune.py --cc "$KERNAC_CC" --threads 4 --trials 5
# v1.10.0 NumPy/PyTorch parity (pc4 quantizer + decode)
python3 tests/test_v1100_parity.py --kernac ./kernac --threads 4
# v1.11.0 release bench: ReBasis low-rank GDN state arms (dense f32 / dense int8 / r4 f32 / r4 i8 / r2 i8,
#   dh=16,32 x alpha=0.5,0.95) -> benchmarks/v111_release_results.json
python3 harness/bench_v111_rebasis.py --threads 4 --trials 5
# v1.11.0 NumPy/PyTorch parity (ReBasis f32/i8 steps + dense-int8 baseline)
python3 tests/test_v111_parity.py --kernac ./kernac --threads 4
# v0.4.0 RSI gens 4-6 (mix_induction, 600-step frontier, 3-seed screen -> 5-seed confirmation)
python3 harness/rsi_loop_v4.py --steps 600 --threads 4
```

The task is a reproducible tiny sequence task (previous-token copy, T=16,
vocab=8, D=32, 150 AdamW steps, 5 seeds, 8 fixed held-out sequences). Every
number in `ledger.jsonl` was measured by actually compiling and running the
generated Kerna programs on the local CPU (no Kaggle, 0 USD). This is an S0-tiny
diagnostic, not a claim about large-scale training; each record carries
`our_scale` and `scale_tested_in_source` so source-scale claims are never mixed
with our scale.

## Ledger record schema (v0.2.0, Phase 3 RSI-ready)

| field | meaning |
|---|---|
| `id` | arm / record id (A0, A1, A2_k2, A2_k4, A3_swiglu, A4_int8) |
| `parent_id` | arm this record is a mutation of (`null` for baseline) |
| `mutation_type` | machine-readable change (e.g. `add_engram_hash_memory`, `add_looped_shared_core_k2`, `replace_gelu_mlp_with_swiglu`, `int8_ptq_w8a8_inference`) |
| `claim`, `source`, `scale_tested_in_source`, `verified_gain_source` | source hypothesis metadata (never conflated with `our_scale`) |
| `our_scale`, `comparison_regime`, `config` | our measured setting and comparison table (stored-param / train-FLOPs / inference-FLOPs) |
| `our_result` | per-metric mean/std/n, paired deltas vs baseline, params active/inactive table, train/infer MACs, latency, RSS, arena peak, INT8 quant block |
| `budget_flops` | theoretical training FLOPs spent by the arm (2 x MACs x steps x seeds) |
| `saved_flops_pct` | percent of FLOPs saved vs parent (0.0 for additive v0.2 arms; the Phase 3 early-exit/halting gate fills this) |
| `verdict` | `ADOPT` / `REJECT` / `TIE` / `NEEDS_SCALE` / `INVALID` |
| `reason` | evidence-based verdict explanation |
| `run_paths` | per-run artifacts for audit |
| `decided_at`, `git_commit`, `git_dirty` | timestamp and the commit that produced the measurement |

v0.4.0 records: `V4_<arm>` from `arch_v4.py` (task `mix_induction`, 5 seeds) and
`RSI_G4..G6_*` from `rsi_loop_v4.py` (extra fields `screen`,
`confirmation`, `verify_grad`, `mutation_description`; a `confirmation` block
exists when the >1-sigma screen triggered the automatic 5-seed rerun).

v0.3.0 RSI loop records (`harness/rsi_loop.py`) use the same schema: ids
`RSI_G<gen>_C<n>_<mutation>`, `mutation_type` in {`lr`, `engram_table_rows`,
`engram_heads`, `swiglu_width`, `early_exit_threshold`}, `saved_flops_pct` filled
from the measured early-exit MAC saving (or static MAC reduction), plus
`verify_grad` evidence and paired `delta_ce_vs_parent` / `delta_sigma_vs_parent`.

Phase 3 extensibility: an autonomous mutation loop only needs to emit configs
with the same record fields (`parent_id`, `mutation_type`, `budget_flops`,
`saved_flops_pct`, `verdict`, `git_commit`) — for example a halting-gate /
layer-skip arm would set `mutation_type: "dynamic_early_exit"`,
`saved_flops_pct: <measured>`, `budget_flops: <spent>`, and a Net2Net expansion
would point `parent_id` at the checkpoint arm it grew from. Append-only: never
edit a prior line; record reversals as new lines with a reason.
# v1.24.0 release bench: TreeWY dh x topology auto dispatch + AVX-512 f32 kernel, before (v1.23.0 runtime
#   exported from the git tag) vs after (v1.24.0 tree), same C source compiled against both, 5 alternating
#   paired rounds x 15 trials, 32 arms (20 main + 12 topology), 1T -> benchmarks/v1240_release_results.json
python3 harness/bench_v124_treewy_dispatch.py --cc "$KERNAC_CC" --rounds 5 --trials 15 --target-us 12000

# v1.24.0 NumPy parity: dispatcher auto/force/guard x 9 topologies x dh 8/16/32/48/64 vs float64 sequential ref
python3 tests/test_v124_parity.py --cc "$KERNAC_CC"

# v1.16.0 release bench: block-tiled gdn2_scan vs v1.14.0 baseline (same binary; 4 modes:
#   default tiled / KERNA_GDN2_TILE=0 / KERNA_SIMD=scalar / TILE=0+scalar; dh=16/32/64 x T=64/128/256/512,
#   KERNA_THREADS=1 and 4) -> benchmarks/v116_release_results.json
python3 harness/bench_v116.py --threads 1,4 --trials 7

# v1.16.0 NumPy parity: full outputs over dh=16/32/64 x T=64/128/256/512 + tail fixtures,
#   tiled vs v1.14.0 baseline and vs NumPy float64 (rel L2^2 + max abs diff)
python3 tests/test_v116_parity.py --kernac ./kernac --threads 1

# v1.14.0 release bench: gdn2_scan (Gated DeltaNet-2 channel-wise erase/write/decay gates, scalar vs AVX-512
#   same binary: G2_D16 / GDN_D16 / G2_D32 / G2_D64) -> benchmarks/v114_release_results.json
python3 harness/bench_v114.py --threads 1 --trials 9

# v1.15.0: flash_attn_decode_kvarn (KVarN K4/V2) vs pc4 vs f32 streaming decode
#   (same binary: S64 / L256 / D64 arms, scalar vs AVX-512) -> benchmarks/v115_release_results.json
python3 harness/bench_v115.py --threads 1 --trials 7

python3 tests/test_v115_parity.py --kernac ./kernac --threads 4
# v1.14.0 NumPy parity (gdn2_scan channel-wise gates + broadcast-gate collapse to gdn_scan, 23 keys)
python3 tests/test_v114_parity.py --kernac ./kernac --threads 4
# v1.13.0 release bench: gdn_verify_tree_i8c AVX-512 head dims (dh 8/16/32/48/64, scalar vs AVX-512 same
#   binary, paired median ratios) + in-process int8 code-flip / step parity probe -> benchmarks/v113_release_results.json
python3 harness/bench_v113.py --threads 1 --trials 7
# v1.13.0 NumPy parity (Orbit r >= d-1 reflection fixture + gdn_hybrid_i8_from_dense + i8c dh=8/32/48/64)
python3 tests/test_v113_parity.py --kernac ./kernac --threads 4
# v1.12.0 release bench: Per-Head Hybrid GDN + AVX-512 SIMD (R4I8 / HYB / DENSE_I8,
#   dh16 modes=21, dh32 modes=1, scalar vs default same binary) -> benchmarks/v112_release_results.json
python3 harness/bench_v112_hybrid.py --threads 4 --trials 11
# v1.12.0 NumPy/PyTorch parity (Per-Head Hybrid GDN int8, 36 keys x 2 engines)
python3 tests/test_v112_parity.py --kernac ./kernac --threads 4
