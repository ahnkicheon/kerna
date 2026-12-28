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
| V4_A1 | V4_A0 | add_engram_hash_memory | ADOPT | 0.3494±0.2058 | 90.3 | 9232 (16384) | 491520 | 163840 | 0.086 | 20.8 |
| V4_loop4_LS | V4_A1 | looped_k4_layerscale_swiglu | ADOPT | 0.1281±0.1095 | 96.4 | 9200 (16384) | 1806336 | 602112 | 0.166 | 80.2 |
| V4_loop4_LS_EE | V4_loop4_LS | multi_exit_supervision_early_exit | ADOPT | 0.1218±0.1103 | 96.7 | 9200 (16384) | 1806336 | 602112 | 0.195 | 79.5 |
| V4_loop4_LS_EE_noaux | V4_loop4_LS | posthoc_early_exit_no_aux | TIE | 0.1281±0.1095 | 96.4 | 9200 (16384) | 1806336 | 602112 | 0.196 | 79.9 |
| V4_loop4_LS_EE_strong | V4_loop4_LS | heavy_multi_exit_supervision_early_exit | TIE | 0.2385±0.1393 | 94.7 | 9200 (16384) | 1806336 | 602112 | 0.215 | 80.5 |
| V4_A0 | None | baseline | BASELINE | 0.4300±0.1684 | 88.3 | 8704 (0) | 466944 | 155648 | 0.090 | 19.2 |
| RSI_G4_parent | RSI_G1_C2_table_up | baseline | BASELINE | 0.2366±0.1206 | 94.8 | 9200 (16384) | 1806336 | 602112 | nan | nan |
| RSI_G4_C1_headsm2 | RSI_G4_parent | engram_heads | REJECT | 0.1872±0.1467 | 95.8 | 9200 (16384) | 1806336 | 602112 | nan | nan |
| RSI_G4_C2_table_up | RSI_G4_parent | engram_table_rows | REJECT | 0.1750±0.0660 | 94.8 | 9200 (32768) | 1806336 | 602112 | nan | nan |
| RSI_G5_C1_ls_0p05 | RSI_G4_parent | layerscale | REJECT | 0.2330±0.0310 | 95.1 | 9200 (16384) | 1806336 | 602112 | nan | nan |
| RSI_G5_C2_ls_0p2 | RSI_G4_parent | layerscale | REJECT | 0.1494±0.0921 | 96.1 | 9200 (16384) | 1806336 | 602112 | nan | nan |
| RSI_G5_C3_swiglu_x1p5 | RSI_G4_parent | swiglu_width | REJECT | 0.2024±0.1082 | 95.0 | 11216 (16384) | 2193408 | 731136 | nan | nan |
| RSI_G6_C1_early_exit_0p7 | RSI_G4_parent | early_exit_threshold | REJECT | 0.2755±0.1347 | 93.9 | 9200 (16384) | 1806336 | 602112 | nan | nan |
| RSI_G6_C2_swiglu_x0p75 | RSI_G4_parent | swiglu_width | REJECT | 0.8855±1.0347 | 66.9 | 8240 (16384) | 1622016 | 540672 | nan | nan |
| V5_gdn | V4_loop4_LS | gdn_3to1_hybrid_attention | TIE | 0.1741±0.1702 | 96.1 | 167952 (16384) | 8577024 | 2859008 | 0.377 | 410.0 |
| GDN3_to1_matched_vs_ATTN4 | GDN_3to1 | compute_matched_gdn_vs_full_attn | REJECT | 0.1678±0.2383 | 94.8 | 167952 (16384) | 8577024 | 2859008 | 0.364 | 91.0 |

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
- **V4_A1 (ADOPT)**: A1 vs A0 on mix_induction: CE 0.4300 -> 0.3494 (delta -0.0806 nats, -1.30 paired sigma), acc 88.3% -> 90.3% (+2.0pp).
- **V4_loop4_LS (ADOPT)**: V4_loop4_LS vs A1 on mix_induction: CE 0.3494 -> 0.1281 (delta -0.2213 nats, -1.15 paired sigma), acc 90.3% -> 96.4% (+6.1pp); train/infer MACs = 1806336/602112 vs A1 491520/163840.
- **V4_loop4_LS_EE (ADOPT)**: V4_loop4_LS_EE (multi-exit aux CE after core iteration 3, weight 0.2 + early-exit gate sweep 0.9/0.8/0.7): thr 0.9: EE CE 0.1253 (delta -0.0029 vs champion CE 0.1281), acc 96.7%, avg layers 3.45/4, saved 13.4%; thr 0.8: EE CE 0.1282 (delta +0.0000 vs champion CE 0.1281), acc 96.7%, avg layers 3.35/4, saved 15.8%; thr 0.7: EE CE 0.1448 (delta +0.0166 vs champion CE 0.1281), acc 96.9%, avg layers 2.85/4, saved 28.0% [PASS]. Paired EE CE thr0.8 vs champion full CE: delta +0.0000 nats (+0.00 sigma).
- **V4_loop4_LS_EE_noaux (TIE)**: Diagnostic: post-hoc early-exit gate without aux supervision: thr 0.9: EE CE 0.1290 (delta +0.0009 vs champion CE 0.1281), acc 96.6%, avg layers 3.67/4, saved 7.9%; thr 0.8: EE CE 0.1382 (delta +0.0100 vs champion CE 0.1281), acc 96.6%, avg layers 3.42/4, saved 14.0%; thr 0.7: EE CE 0.1610 (delta +0.0329 vs champion CE 0.1281), acc 96.4%, avg layers 2.95/4, saved 25.5%. (same trained weights as V4_loop4_LS, only the inference gate differs)
- **V4_loop4_LS_EE_strong (TIE)**: Diagnostic: heavier multi-exit supervision (exits after iterations 1,2,3, weight 0.1 each): full-model CE 0.2385 +/- 0.1393 (acc 94.7%); thr 0.9: EE CE 0.2451 (delta +0.1170 vs champion CE 0.1281), acc 94.7%, avg layers 3.42/4, saved 14.0%; thr 0.8: EE CE 0.2642 (delta +0.1360 vs champion CE 0.1281), acc 94.5%, avg layers 2.48/4, saved 37.1%; thr 0.7: EE CE 0.2756 (delta +0.1475 vs champion CE 0.1281), acc 94.4%, avg layers 2.12/4, saved 45.6%
- **V4_A0 (BASELINE)**: A0 baseline on mix_induction: CE 0.4300 +/- 0.1684, acc 88.3% (random CE=2.0794, acc=12.5%).
- **RSI_G4_parent (BASELINE)**: Gen-4 parent: held-out CE 0.2366 ± 0.1206 nats, acc 94.8% on mix_induction (n=3 screen seeds); verify-grad PASS (max err 5.27e-06).
- **RSI_G4_C1_headsm2 (REJECT)**: 5-seed confirmation (n=5): below gate: 5-seed CE gain +0.0267 nats (-0.25 paired σ), acc +0.5pp. Parent CE 0.2138 → candidate 0.1872; verify-grad PASS (max err 4.26e-06).
- **RSI_G4_C2_table_up (REJECT)**: screen (3 seeds) below the >1σ trigger: CE 0.1750 vs parent 0.2366 (screen: CE gain +0.0617 nats (0.83 paired σ), acc +0.0pp); no 5-seed confirmation run.
- **RSI_G5_C1_ls_0p05 (REJECT)**: screen (3 seeds) below the >1σ trigger: CE 0.2330 vs parent 0.2366 (screen: CE gain +0.0037 nats (0.04 paired σ), acc +0.3pp); no 5-seed confirmation run.
- **RSI_G5_C2_ls_0p2 (REJECT)**: 5-seed confirmation (n=5): below gate: 5-seed CE gain +0.0644 nats (-0.47 paired σ), acc +0.8pp. Parent CE 0.2138 → candidate 0.1494; verify-grad PASS (max err 5.27e-06).
- **RSI_G5_C3_swiglu_x1p5 (REJECT)**: 5-seed confirmation (n=5): below gate: 5-seed CE gain +0.0114 nats (-0.15 paired σ), acc -0.3pp. Parent CE 0.2138 → candidate 0.2024; verify-grad PASS (max err 3.71e-06).
- **RSI_G6_C1_early_exit_0p7 (REJECT)**: 5-seed confirmation (n=5): EE CE 0.2751 vs parent full CE 0.2138 (Δ +0.0613, gate <= +0.02), EE acc 93.9%, avg layers 3.20/4, saved 19.5% inference MACs (gate >= 20%): REJECT.
- **RSI_G6_C2_swiglu_x0p75 (REJECT)**: screen (3 seeds) below the >1σ trigger: CE 0.8855 vs parent 0.2366 (screen: CE gain -0.6489 nats (-0.56 paired σ), acc -27.9pp); no 5-seed confirmation run.
- **V5_gdn (TIE)**: V5_gdn (3 GDN + 1 RoPE attention, D=64, Engram+SwiGLU+LayerScale) vs V4_loop4_LS (looped k=4, D=32) on mix_induction, 5 paired seeds, 1200 steps: CE 0.1184 -> 0.1741 (delta +0.0557 nats, +0.25 paired sigma), acc 96.7% -> 96.1% (-0.6pp); ms/step 0.119 vs 0.377 (3.17x). V5_gdn is NOT iso-param/iso-compute: 167,952 vs 9,200 dense params (18.3x) and 8,577,024 vs 1,806,336 train MACs/step (4.75x). Analytic KV at T=16/T=512: V5 hybrid 20,480 B (-37.5% vs 4 full-attn layers) / 274,432 B (-73.8%); V4 one full-attn layer K/V 8,192 B (T=16) / 262,144 B (T=512) (D=32, looped k=4, no linear state). Gate: CE gain <= -0.02 nats & <= -2 sigma or acc gain >= +2pp -> FAIL; verdict TIE.
- **GDN3_to1_matched_vs_ATTN4 (REJECT)**: Compute-matched 5-seed paired ablation (seeds [101, 202, 303, 404, 505], 1200 AdamW steps, mix_induction T=16 V=8, both arms rerun under Kerna v0.7.0 runtime in one window). GDN_3to1 = 3 GDN + 1 RoPE attn (D=64, 4 distinct layers, Engram+SwiGLU128+LayerScale0.1): 167,952 dense params, 8,577,024 train MACs/step. ATTN4 = 4 distinct full RoPE attn layers (D=64, same prelude/MLP/LayerScale): 166,416 dense params, 8,355,840 train MACs/step. Match: params ratio 1.009x, train-MAC ratio 1.026x. CE 0.0006 (ATTN4) -> 0.1678 (GDN_3to1): delta +0.1672 nats (+0.70 paired sigma); acc 100.0% -> 94.8% (-5.2pp); ms/step T=16 0.325 vs 0.364 (1.12x). Latency T=64: GDN_3to1 1.321 vs ATTN4 1.253 ms/step (ratio 1.05x); T=128: GDN_3to1 2.695 vs ATTN4 2.820 ms/step (ratio 0.96x). Analytic KV/state (f32): GDN_3to1 20,480/45,056/77,824/274,432 B at T=16/64/128/512 vs ATTN4 32,768/131,072/262,144/1,048,576 B -> saves 37.5%/65.6%/70.3%/73.8%. Gate: CE gain <= -0.02 nats & <= -2 sigma or acc gain >= +2pp -> FAIL; verdict REJECT.
