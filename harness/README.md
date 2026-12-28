# Kerna closed-loop verification harness

Implements blueprint §8 ("Tesla-style closed loop"): pre-register -> implement in
Kerna -> static verify -> run on fixed seeds -> gate/verdict -> record in an
append-only ledger.

```
harness/
  closed_loop.py          generates .krn per arm, compiles with kernac, runs,
                          aggregates seeds, appends verdict records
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

Phase 3 extensibility: an autonomous mutation loop only needs to emit configs
with the same record fields (`parent_id`, `mutation_type`, `budget_flops`,
`saved_flops_pct`, `verdict`, `git_commit`) — for example a halting-gate /
layer-skip arm would set `mutation_type: "dynamic_early_exit"`,
`saved_flops_pct: <measured>`, `budget_flops: <spent>`, and a Net2Net expansion
would point `parent_id` at the checkpoint arm it grew from. Append-only: never
edit a prior line; record reversals as new lines with a reason.
