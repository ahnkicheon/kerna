# R64 — Sub-mechanism overlap matrix (Anti-Soup; written before gate runs and combo claims)

Date: 2027-01-02 · Gate evidence: `kerna-harness v2.1.0 anti-soup` (`r64_gate_antisoup_*.json`).

Anti-Soup rule (`ANTI_SOUP_ORTHOGONAL_COMPOSITION_2027_01_02`): never stack sub-mechanisms
serving the same role/target axis/operand; 1:1 bake-off first; only orthogonal pairs may be
combined, with LOO + matched-budget + CREST-strict worst-seed gates.

| # | mechanism (R64) | role (canonical) | target_axis | operates_on | updates state? | modifies logits? | source |
|---|---|---|---|---|---|---|---|
| M1 | `group16_decay_gate` (1 gate / 16 key channels, 2 gates/head) | decay_gate | key_channel_decay | recurrent_state_decay | shared recurrent state (decay) | no | SDA arXiv:2612.08728v1 |
| M2 | `kda_per_channel_decay_gate` (32 gates/head) | decay_gate | key_channel_decay | recurrent_state_decay | shared recurrent state (decay) | no | KDA |
| M3 | `rank2_householder_transition` (DP nh=2 product) | state_transition | state_update_rule | recurrent_state_update | shared recurrent state (update) | no | DeltaProduct / R58 |
| M4 | `value_diag_rescale` (D⁻¹ on v, D on wo) | reparameterization | value_channel_scale | value_readout_weights | no (folded weights) | no | LinQuant arXiv:2610.39418v2 |
| M5 | `decay_write_placement` (write before decay, α·(A S + β/α k vᵀ)) | arithmetic_placement | recurrence_order | recurrent_state_update | no (same weights) | no | LinQuant |
| M6 | `trit5_actcal_qat_quantizer` (all-target 5-trit G-search + QAT) | weight_precision | weight_precision_bitwidth | linear_weight_matrices | no (weights) | yes (all linears) | R54/R58 |
| M7 | `shared_final_pass_kv_cache` (1 KV copy, read by all loops) | kv_cache_sharing | cache_memory_layout | committed_history_kv | no (cache only) | no | 2DSD (@Jayyun98_dev) |
| M8 | `early_pass_speculative_decoding` (early pass draft, deep pass verify) | speculative_decoding | draft_verify_schedule | token_proposal_stream | no (decode schedule) | yes (output stream) | 2DSD |
| M9 | `witnessplay_verifier_curriculum` (counterfactual fault-exposing prompts) | curriculum_generator | prompt_distribution | rollout_prompt_stream | yes (training data stream) | no | WitnessPlay arXiv:2612.32032v1 |

## Pairwise anti-soup gate results (kerna-harness v2.1.0 `anti-soup`)

| spec file | pair | verdict | reason |
|---|---|---|---|
| `r64_antisoup_p1_sda_x_rank2` | M1 × M3 (**combined in arm `sda_g16_dp`**) | **ALLOW_ORTHOGONAL** | decay gate (key-channel decay) vs state transition rule (update) — distinct roles/axes |
| `r64_antisoup_p1_kda_x_sda_block` | M2 × M1 | **BLOCK_OVERLAP** (SAME_ROLE, SAME_TARGET_AXIS) | both are decay gates on the same key-channel-decay axis → **never combined**; only a 1:1 bake-off (Part 1 arms `kda_ch` vs `sda_g16`) |
| `r64_antisoup_p2_diag_x_place` | M4 × M5 (**combined in `place_diag_value`**) | **ALLOW_ORTHOGONAL** | weight reparameterization (value scale) vs arithmetic placement (recurrence order) |
| `r64_antisoup_p2_5trit_x_dp_warn` | M6 × M3 | **WARN_CHECK** (`EMPIRICAL_INTERFERENCE`) | structurally orthogonal, but R58/R64 measured −28.3pt A4 interference on shared axis `wq,wk,wu` (Part 2 reproduces: fp32 0.990 → all-5-trit 0.707) |
| `r64_antisoup_p3_sharedkv_x_specdecode` | M7 × M8 (**combined in 2DSD decoder**) | **ALLOW_ORTHOGONAL** | cache memory layout vs draft/verify schedule |

Additional structural obstructions found in Part 2 (not combined, documented in report §2):
- **orthogonal rotation invariance (LinQuant) × channel-wise decay gate** is NOT exact:
  `diag(Rα)·R ≠ R·diag(α)` for non-monomial R (numerically max |Δlogit| = 0.659 on the R58 DP
  checkpoint). It is exact only with a scalar per-head decay gate (max |Δ| = 4.8e-7 on the
  retrained `dp_scalar`). So rotation is applied only in the scalar-decay family
  (`scalar_rot_all`), never to the channel-decay checkpoints.
- key-side diagonal rescaling is broken by the delta prediction-correction term (`k kᵀS` scales
  by D², beta is scalar); only value-side diagonal rescaling is exact (`diag_value`).

**Decision rule applied**: Part 1 compares decay-gate granularities as 1:1 alternatives (KDA vs
SDA vs GDN2, never stacked); the only orthogonal stack tested is `group16_decay_gate` on the
`rank2_householder` backbone (`sda_g16_dp` / `kda_ch_dp`, LOO relative to `deltaprod_nh2`).
Part 2 tests the three LinQuant invariances individually (1:1) and then the orthogonal pair
`value_diag_rescale` + `decay_write_placement`; rotation is confined to the scalar-decay family.
Part 3 combines shared-KV cache (memory layout) with early-pass speculative decoding (schedule).
Part 4 compares three curriculum arms as 1:1 alternatives (no stacking).
