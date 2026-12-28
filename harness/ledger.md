# Kerna closed-loop ledger (auto-generated from harness/ledger.jsonl)

| id | parent | mutation | verdict | eval CE (mean±std) | acc % | params active (inactive table) | train MACs/step | infer MACs/seq | ms/step | infer µs |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | None | baseline | TIE | 0.3759±0.3166 | 89.5 | 8704 (0) | 466944 | 155648 | 0.064 | 24.4 |
| A1 | A0 | add_engram_hash_memory | ADOPT | 0.1011±0.1079 | 97.8 | 9232 (8192) | 491520 | 163840 | 0.067 | 25.1 |
| A2_k2 | A1 | add_looped_shared_core_k2 | REJECT | 0.2575±0.4771 | 91.7 | 9232 (8192) | 933888 | 311296 | 0.123 | 47.2 |
| A2_k4 | A1 | add_looped_shared_core_k4 | REJECT | 0.4974±0.8320 | 82.5 | 9232 (8192) | 1818624 | 606208 | 0.235 | 93.0 |
| A3_swiglu | A1 | replace_gelu_mlp_with_swiglu | TIE | 0.1132±0.1100 | 97.3 | 9168 (8192) | 488448 | 162816 | 0.059 | 29.4 |
| A4_int8 | A1 | int8_ptq_w8a8_inference | NEEDS_SCALE | 0.1011±0.1079 | 97.8 | 9232 (8192) | 491520 | 163840 | 0.067 | 24.4 |

## Reasons

- **A0 (TIE)**: Baseline reference only: eval CE 0.3759 +/- 0.3166 nats, acc 89.5% (random CE=2.0794, acc=12.5%). All deltas in this ledger are paired against A0 unless stated otherwise.
- **A1 (ADOPT)**: Engram improved held-out CE by 0.2748 nats (1.1 sigma paired) and acc +8.3pp vs A0; active params 9232 vs 8704 (+528 = gate 16 + projection 512, +6.1% — not exactly iso-param); inactive table 8192 f32 = 32768 B host RAM counted separately.
- **A2_k2 (REJECT)**: Looped k=2 worsened CE by 0.1564 nats (-6.1pp) vs A1 at stored-param parity.
- **A2_k4 (REJECT)**: Looped k=4 worsened CE by 0.3963 nats (-15.3pp) vs A1 at stored-param parity (4x train/infer FLOPs for no gain).
- **A3_swiglu (TIE)**: SwiGLU vs GELU at S0: delta +0.0120 nats (-0.5pp) — no measurable difference; SwiGLU kept as default (standard primitive) on tie, cost reported.
- **A4_int8 (NEEDS_SCALE)**: INT8 PTQ is accuracy-safe (CE -0.00024 nats, acc +0.00pp, logit MAE 0.0084) and packs weights 3.54x smaller, but CPU speed gain is 1.01x (f32/q8) at the tiny model (T=16,D=32) and 1.18x at 256x256; 256x256 GEMM microbench f32/q8 = 1.04x (64 rows) / 1.18x (128 rows), below the blueprint's 1.5x gate; needs S/M scale (D>=256) or AVX-VNNI/T4.
