# Kerna closed-loop ledger (auto-generated from harness/ledger.jsonl)

| id | parent | mutation | verdict | eval CE (mean±std) | acc % | params active (inactive table) | train MACs/step | infer MACs/seq | ms/step | infer µs |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | None | baseline | TIE | 0.3759±0.3166 | 89.5 | 8704 (0) | 466944 | 155648 | 0.064 | 24.4 |
| A1 | A0 | add_engram_hash_memory | ADOPT | 0.1011±0.1079 | 97.8 | 9232 (8192) | 491520 | 163840 | 0.067 | 25.1 |
| A2_k2 | A1 | add_looped_shared_core_k2 | REJECT | 0.2575±0.4771 | 91.7 | 9232 (8192) | 933888 | 311296 | 0.123 | 47.2 |
| A2_k4 | A1 | add_looped_shared_core_k4 | REJECT | 0.4974±0.8320 | 82.5 | 9232 (8192) | 1818624 | 606208 | 0.235 | 93.0 |
| A3_swiglu | A1 | replace_gelu_mlp_with_swiglu | TIE | 0.1132±0.1100 | 97.3 | 9168 (8192) | 488448 | 162816 | 0.059 | 29.4 |
| A4_int8 | A1 | int8_ptq_w8a8_inference | NEEDS_SCALE | 0.1011±0.1079 | 97.8 | 9232 (8192) | 491520 | 163840 | 0.067 | 24.4 |
| RSI_G0_parent | A1 | baseline | BASELINE | 0.1325±0.1382 | 96.6 | 9232 (8192) | 491520 | 163840 | 0.115 | 35.7 |
| RSI_G1_C1_lr_up | RSI_G0_parent | lr | REJECT | 0.3410±0.2145 | 92.7 | 9232 (8192) | 491520 | 163840 | 0.087 | 22.8 |
| RSI_G1_C2_table_up | RSI_G0_parent | engram_table_rows | ADOPT | 0.0625±0.0416 | 99.5 | 9232 (16384) | 491520 | 163840 | 0.088 | 19.8 |
| RSI_G2_C1_swiglu_width | RSI_G1_C2_table_up | swiglu_width | REJECT | 0.1878±0.1382 | 95.1 | 9168 (16384) | 488448 | 162816 | 0.101 | 48.3 |
| RSI_G2_C2_heads_m2 | RSI_G1_C2_table_up | engram_heads | REJECT | 0.0295±0.0122 | 99.7 | 9232 (16384) | 491520 | 163840 | 0.083 | 25.1 |
| RSI_G3_C1_early_exit_0p9 | RSI_G1_C2_table_up | early_exit_threshold | REJECT | 0.3155±0.4902 | 89.3 | 9232 (16384) | 933888 | 311296 | 0.100 | 27.6 |
| RSI_G3_C2_lr_down | RSI_G1_C2_table_up | lr | REJECT | 0.2868±0.2376 | 93.5 | 9232 (16384) | 491520 | 163840 | 0.115 | 27.8 |

## Reasons

- **A0 (TIE)**: Baseline reference only: eval CE 0.3759 +/- 0.3166 nats, acc 89.5% (random CE=2.0794, acc=12.5%). All deltas in this ledger are paired against A0 unless stated otherwise.
- **A1 (ADOPT)**: Engram improved held-out CE by 0.2748 nats (1.1 sigma paired) and acc +8.3pp vs A0; active params 9232 vs 8704 (+528 = gate 16 + projection 512, +6.1% — not exactly iso-param); inactive table 8192 f32 = 32768 B host RAM counted separately.
- **A2_k2 (REJECT)**: Looped k=2 worsened CE by 0.1564 nats (-6.1pp) vs A1 at stored-param parity.
- **A2_k4 (REJECT)**: Looped k=4 worsened CE by 0.3963 nats (-15.3pp) vs A1 at stored-param parity (4x train/infer FLOPs for no gain).
- **A3_swiglu (TIE)**: SwiGLU vs GELU at S0: delta +0.0120 nats (-0.5pp) — no measurable difference; SwiGLU kept as default (standard primitive) on tie, cost reported.
- **A4_int8 (NEEDS_SCALE)**: INT8 PTQ is accuracy-safe (CE -0.00024 nats, acc +0.00pp, logit MAE 0.0084) and packs weights 3.54x smaller, but CPU speed gain is 1.01x (f32/q8) at the tiny model (T=16,D=32) and 1.18x at 256x256; 256x256 GEMM microbench f32/q8 = 1.04x (64 rows) / 1.18x (128 rows), below the blueprint's 1.5x gate; needs S/M scale (D>=256) or AVX-VNNI/T4.
- **RSI_G0_parent (BASELINE)**: Gen-0 parent: held-out CE 0.1325 ± 0.1382 nats, acc 96.6% (n=3 seeds); verify-grad PASS (max err 6.43e-06).
- **RSI_G1_C1_lr_up (REJECT)**: held-out CE 0.3410 vs parent 0.1325 (gain -0.2085 nats, -2.00 paired σ), acc -3.9pp: below the pre-registered 0.02 nats / 2σ / +2pp keep gate.
- **RSI_G1_C2_table_up (ADOPT)**: ADOPT via accuracy gate: acc +2.9pp >= +2pp (CE gain +0.0701 nats, 0.7 paired σ below CE gate) vs parent RSI_G0_parent (parent CE 0.1325 → candidate CE 0.0625, acc 96.6% → 99.5%); verify-grad PASS (max err 6.13e-06).
- **RSI_G2_C1_swiglu_width (REJECT)**: held-out CE 0.1878 vs parent 0.0625 (gain -0.1253 nats, -1.22 paired σ), acc -4.4pp: below the pre-registered 0.02 nats / 2σ / +2pp keep gate.
- **RSI_G2_C2_heads_m2 (REJECT)**: held-out CE 0.0295 vs parent 0.0625 (gain +0.0330 nats, 0.94 paired σ), acc +0.3pp: below the pre-registered 0.02 nats / 2σ / +2pp keep gate.
- **RSI_G3_C1_early_exit_0p9 (REJECT)**: early-exit candidate rejected: EE CE 0.3208 vs parent 0.0625 (Δ +0.2583 nats > +0.02 gate); saved 15.8% < 20% gate (avg layers 1.67/2).
- **RSI_G3_C2_lr_down (REJECT)**: held-out CE 0.2868 vs parent 0.0625 (gain -0.2244 nats, -1.13 paired σ), acc -6.0pp: below the pre-registered 0.02 nats / 2σ / +2pp keep gate.
