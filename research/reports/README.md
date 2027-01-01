# Kerna research — verified experiment reports (`R29`–`R44`, 2027-01-01)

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

The curated index with the headline verdicts is in [`../README.md`](../README.md).

**Scope note.** All rounds ran on synthetic toy worlds at zero cost on local CPU (torch, 1 thread per
process). The reports describe the original per-round lab folders (each round ran in its own folder); only the
R38 **Kerna-Core v0** reference code is bundled in this repository (`../kernacore_v0/`). Checkpoints
trained during those rounds stayed local and are **not** published. File paths inside a report such as
`results/r35_summary_2027-01-01.json` refer to that round's lab folder, not to this one.
