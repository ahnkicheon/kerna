# R66 — 미개척 3축 Anti-Soup Orthogonal Axes Matrix (written BEFORE any experiment)

Date: 2027-01-02 · Round: R66 · Folder: round-only working folder at the time (only this sanitized report is archived here)
Rule source: `ANTI_SOUP_ORTHOGONAL_COMPOSITION_2027_01_02` — "같은 목적의 것들을 무작적 합치지 말고 결합·통합해야 한다. 세부적인 게 다르면 합쳐도 괜찮지만 세부적인 게 같으면 문제가 많이 생긴다."

**Conclusion fixed before running: the five R66 mechanisms sit on five distinct target axes and are run as five independent 1:1 experiments — no combined/stacked arm is built, so no cross-mechanism interference is inferred.**

## Mechanism table (5 mechanisms, 0 overlaps)

| # | id | role | target_axis | operates_on | updates same state? | modifies same logits? | state_keys | logits_keys |
|---|---|---|---|---|---|---|---|---|
| 1 | `lare_loss_reweighting` | training_loss_weighting | per_domain_loss_weights | domain_loss_scalars | NO | NO | domain_loss_ema | — |
| 2 | `blt_cue_patching` | input_patch_boundary_policy | byte_patch_starts | input_byte_boundaries | NO | NO | patch_start_mask | — |
| 3 | `rownorm_lm_head` | head_update_geometry | lm_head_step_diameter | lm_head_weight_update | NO | NO | head_weight | — |
| 4 | `dual_mtp_supervision` | mtp_training_supervision | mtp_context_mask | mtp_head_training_targets | NO | NO | mtp_head_params | mtp_logits |
| 5 | `bhyt_normalization` | block_normalization | activation_bounding | block_input_statistics | NO | NO | block_norm_gamma | — |

## Gate evidence (`kerna-harness v2.1.0 anti-soup`)

- verdict **`ALLOW_ORTHOGONAL`** — mechanisms 5, blocked `false`, observed interference 0
- source `r66_antisoup_spec_2027-01-02.json` → `r66_gate_antisoup_2027-01-02.json`
- note: R66 runs these as five independent experiments (one axis per experiment); no combined arm is built, so no interference is inferred.

=> Every mechanism targets a different axis (loss weights / byte patch starts / LM-head update geometry / MTP context mask / block normalization statistics); R66 reports them as five independent results and never stacks them.

