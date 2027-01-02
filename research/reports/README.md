# Kerna research — verified experiment reports (`R29`–`R51`, 2027-01-01–02)

> **License:** GNU AGPL-3.0-only + “No Anthropic” restriction (see [`../../LICENSE`](../../LICENSE) and
> [`../../NOTICE.md`](../../NOTICE.md)). **AI-generated** research — feedback very welcome.
> **Weights are private:** no checkpoints, cartridges or other trained weights live in this repository
> (see [`../NOTICE.md`](../NOTICE.md)).

Every report is a self-contained, sanitized summary of one research round: setup, measured tables
(3 seeds, mean ± std, worst seed), a **Radical Self-Doubt Audit** (shortcut/leakage checks, confounds,
honest limits) and an explicit verdict for every hypothesis — **`ADOPT-eligible`, `CONDITIONAL` or
`REJECT`**. Negative results are kept on purpose, in the same table as the positive ones.

| Round | Theme | Report |
|---|---|---|
| R29 | K-I Split & DKT (knowledge in a read-only K-Cartridge, intelligence in a small loop I-Core) | [`R29_K-I_Split_and_DKT_2027-01-01.md`](R29_K-I_Split_and_DKT_2027-01-01.md) |
| R30 | Selective Distillation Cutoff & Continual RSI | [`R30_Selective_Cutoff_and_Continual_RSI_2027-01-01.md`](R30_Selective_Cutoff_and_Continual_RSI_2027-01-01.md) |
| R31 | FaP / KVBits / SENSE — low-bit KV cache and external memory | [`R31_FaP_KVBits_SENSE_2027-01-01.md`](R31_FaP_KVBits_SENSE_2027-01-01.md) |
| R32 | DKT teacher-surpass & depth recipe audit | [`R32_DKT_Teacher_Surpass_2027-01-01.md`](R32_DKT_Teacher_Surpass_2027-01-01.md) |
| R33 | 2-scale loop (Macro/Micro) & CFDN/uTTT & mmap cartridge tiers | [`R33_TwoScale_Loop_and_CFDN_2027-01-01.md`](R33_TwoScale_Loop_and_CFDN_2027-01-01.md) |
| R34 | Nullify-ActSteer mod-8 (exact token collision) | [`R34_Nullify_ActSteer_mod8_2027-01-01.md`](R34_Nullify_ActSteer_mod8_2027-01-01.md) |
| R35 | Deep-loop `reinject_sandwich` + DUME + Gibbs 1/E² + Parcae audit | [`R35_DeepLoop_reinject_sandwich_2027-01-01.md`](R35_DeepLoop_reinject_sandwich_2027-01-01.md) |
| R36 | OPRD-Bridge / SimOPD / RED eRank / CKA + Matched-FLOPs audit | [`R36_OPRD_Bridge_and_Matched_FLOPs_Audit_2027-01-01.md`](R36_OPRD_Bridge_and_Matched_FLOPs_Audit_2027-01-01.md) |
| R37 | Soft-MTP / TST / FPoT vs Kerna 5-trit | [`R37_Soft_MTP_TST_FPoT_2027-01-01.md`](R37_Soft_MTP_TST_FPoT_2027-01-01.md) |
| R38 | Kerna-Core v0 — unified system (`research/kernacore_v0/`) | [`R38_Kerna_Core_v0_2027-01-01.md`](R38_Kerna_Core_v0_2027-01-01.md) |
| R39 | Data-limited distillation crossover · Δ-diagnostic · Muon/HSGD probe (no crossover N\*; all KD rejected; support coverage bottleneck) | [`R39_Distillation_Crossover_and_Diagnostics_2027-01-01.md`](R39_Distillation_Crossover_and_Diagnostics_2027-01-01.md) |
| R40 | 5-trit Block-0 shield · STE QAT · MTP drafter sensitivity (G-search → `runtime/kerna_lut_mm.h` v1.36.0) | [`R40_5trit_Block0_Shield_and_QAT_2027-01-01.md`](R40_5trit_Block0_Shield_and_QAT_2027-01-01.md) |
| R41 | `Kerna-Core v1` — R38 + R40 0-bit G-search 5-trit + input/latch/first-recurrent-block shield + 200-step STE QAT (ADOPT 81,800 B; `rule_bank` limit → R43) | [`R41_Kerna_Core_v1_2027-01-01.md`](R41_Kerna_Core_v1_2027-01-01.md) |
| R43 | `Kerna-Core v1.1` — `rule_bank` `I + Δ` (`trit5_g_idelta`, 0-bit identity base) + frozen-scale G-search QAT (ADOPT **76,936 B**, 24,576 queries 0 errors; → `lut_mm_gsearch_idelta` v1.38.0) | [`R43_Kerna_Core_v1_1_2027-01-01.md`](R43_Kerna_Core_v1_1_2027-01-01.md) |
| R42 | Real-entropy distillation crossover (`N* ≈ 50,000` sequences on an HMM with true entropy 0.923 nats) · AR vs AR + 2-step masked-diffusion refinement head (quality REJECT, speed-only 4.55× fewer FLOPs/token) | [`R42_Real_Entropy_Distillation_and_AR_Diffusion_Ceiling_2027-01-01.md`](R42_Real_Entropy_Distillation_and_AR_Diffusion_Ceiling_2027-01-01.md) |
| R44 | `Auto-RSI v1` — fully autonomous growth/rollback closed loop (LACE + NORACL + NAGN → Gate-Zero → replay 50% → harness gate → PROMOTE/ROLLBACK + MILO): loop works (12 runs unattended, 15/15 alarms precise, step-0 bit-exact), **`auto_rsi_v1` performance REJECT (v1)** 0.860±0.130 worst 0.735 vs **`periodic_grow` 0.995±0.008 worst 0.986**; 73/73 tests | [`R44_Auto_RSI_v1_2027-01-01.md`](R44_Auto_RSI_v1_2027-01-01.md) |
| R45 | Epistemic abstention (`1 → 10` inference): K-I Split + position-aligned atom exposure + compound-trace RL + I-CALM `+γ` abstention reward (FCR 0.660 → 0.039±0.024 worst 0.072, AER 0.947, ECE 0.027, coverage 0.740 → 0.281; calibration-only fails; sample-efficiency curve) | [`R45_Epistemic_Abstention_and_Scarcity_2027-01-01.md`](R45_Epistemic_Abstention_and_Scarcity_2027-01-01.md) |
| R46 | Inventions v1 — H1 provenance-bit epistemic path (**ADOPT**: FCR 0.0000, KNOWN precision 1.000; HYPOTHESIS util 0.0755 < PCFP prior 0.1069) · H2 null-projected dynamic growth (**CONDITIONAL_ADOPT**: 0.9663 worst 0.9192 vs replay_0 0.4058, forgetting 0.000, +0.744× FLOPs) · H3 generalized shared-base residual quant (**REJECT**: Hadamard/DCT \|cos\|≤0.008, SVD4 QAT 0.9967 < all-5-trit 0.9974, 65,672 B > 57,480 B) | [`R46_Inventions_Provenance_Nullspace_SharedBase_2027-01-01.md`](R46_Inventions_Provenance_Nullspace_SharedBase_2027-01-01.md) |
| R47 | `Auto-RSI v2` — plateau re-trigger + slope/EFE adaptive probation gate + small DGM-H stepping-stone archive: mechanism works (re-trigger 9 probes → 2 growths, step-0 bit-exact, archive restore 1, 24 runs unattended), **`auto_rsi_v2` performance REJECT** 0.827±0.146 worst 0.722 vs `auto_rsi_v1` 0.860 / **`periodic_grow` 0.995±0.008 worst 0.986**; slope/EFE gate alone ≡ v1 bit-identical; 143/143 tests | [`R47_Auto_RSI_v2_2027-01-01.md`](R47_Auto_RSI_v2_2027-01-01.md) |
| R48 | R45 tax removal (`−λ` falsification penalty · FCR-constrained τ · EFE active lookup) + `PinForge` L0 `μ_K` DC-centering audit: best frontier `λ0.50_fcr05` known 0.951 worst 0.852 · FCR 0.045 worst 0.057 · cov 0.293 (**CONDITIONAL**); 1 verification lookup + softmax selection **ADOPT** (zero-tax), pure EFE IG **REJECT**; PinForge L0 99.8% **REJECT** (not reproduced), `μ_K` centering **ADOPT** (NoPE 2-bit 9.8×↓ rotated Key MSE), ΔCE **CONDITIONAL**, peak inversion under naive restore; 24/24 + 9/9 tests | [`R48_Tax_Removal_and_PinForge_Audit_2027-01-01.md`](R48_Tax_Removal_and_PinForge_Audit_2027-01-01.md) |
| R49 | Inventions v2 — H1b exact-join top-k provenance gate (**ADOPT**: KNOWN recall 0.5600 → **1.0000**, FCR 0.0000, precision 1.0000; same-model top-k ablation only 0.6030/0.8144) · H1c prior fallback (**ADOPT**: HYPOTHESIS util 0.1088 vs 0.1069) · H2b amortized last-token null projection (**ADOPT**: 0.9899 worst 0.9697, forgetting 0.0000, overhead **+0.0373×**, 20× lower) — replay_50 0.9933 still ahead (honest miss); 218/218 tests | [`R49_Inventions_v2_2027-01-01.md`](R49_Inventions_v2_2027-01-01.md) |
| R51 | Grok 5 loop-RL high-variance reproduction + `ReAscent` duel (Part 1) · Sapience versioned K-Cartridge + conditional routing (Part 2) | Part 1: grad-norm step SNR 2.09(k1) → 1.29(k4) → 1.26(k6) but fold SNR flat (0.412/0.414/0.444) → **CONDITIONAL** partial reproduction; loop recipe (`grpo_norm_clip_loop`) **CONDITIONAL ADOPT (loops only)** 3/4 cells (k4 mr 0.520 vs 0.434, k4 mf 0.416 vs 0.385, k6 mr 0.386 vs 0.342, k6 mf 0.293 vs 0.305); `ReAscent` **REJECT** (6/6 cells below naive, no plateau to break); loop-vs-nonloop **REJECT** at this scale (matched-FLOPs k1 0.865 vs k4 0.385 / k6 0.305). Part 2 **Sapience 3/3 ADOPT**: `is_current`-only replay stale **0.000** vs generic replay **0.444** / volume-matched 0.389, latest **1.000** vs 0.926/0.843; read-only versioned K-Cartridge (0 gradient steps T2/T3) stale 0.000 · latest 1.000 · arithmetic 1.000; conditional routing **1.000** (mixed 108 queries) vs always-on full **0.642**, current **0.694**, blend **0.901**; filter-off stale **1.000** → version flag load-bearing. → `runtime/kerna_sapience.h` (`kerna_vcart_*`, v1.41.0). 1000/1000 tests. · [report](R51_Grok5_LoopRL_ReAscent_Sapience_2027-01-02.md) |

The curated index with the headline verdicts is in [`../README.md`](../README.md).

**Scope note.** All rounds ran on synthetic toy worlds at zero cost on local CPU (torch, 1 thread per
process). The reports describe the original per-round lab folders (each round ran in its own folder); only the
R38 **Kerna-Core v0** reference code is bundled in this repository (`../kernacore_v0/`). Checkpoints
trained during those rounds stayed local and are **not** published. File paths inside a report such as
`results/r35_summary_2027-01-01.json` refer to that round's lab folder, not to this one.
