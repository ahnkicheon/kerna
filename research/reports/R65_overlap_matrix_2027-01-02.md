# R65 — Optimizer Anti-Soup Overlap Matrix (written BEFORE any experiment)

Date: 2027-01-02 · Round: R65 · Folder: round-only working folder at the time (only this sanitized report is archived here)
Rule source: `ANTI_SOUP_ORTHOGONAL_COMPOSITION_2027_01_02` — "같은 목적의 것들을 무작적 합치지 말고 결합·통합해야 한다. 세부적인 게 다르면 합쳐도 괜찮지만 세부적인 게 같으면 문제가 많이 생긴다."

**Conclusion fixed before running: optimizers are mutually exclusive 1:1 arms. NO optimizer is ever stacked/combined with another optimizer, and no cross-part composition exists (Part 1 pretraining ≠ Part 2 distillation ≠ Part 3 backprop-free ZO).**

## 1. Part 1 — Pretraining optimizer arms (5 mutually exclusive 1:1 arms)

| # | arm | role (canonical) | target_axis | operates_on | updates same state? | state it writes | paper | overlap with any other arm? |
|---|---|---|---|---|---|---|---|---|
| 1 | `adamw` | optimizer_update | parameter_update | model_weights | YES | model_weights, m, v | baseline | — |
| 2 | `muon_default_wd` | optimizer_update | parameter_update | model_weights | YES | model_weights, momentum | arXiv:2612.45397v1 (untuned wd=0.1) | SAME role+axis+state as every other arm |
| 3 | `muon_scaled_wd` | optimizer_update | parameter_update | model_weights | YES | model_weights, momentum | arXiv:2612.45397v1 (rescaled wd) | SAME as `muon_default_wd` except wd scalar → 1:1 pair, never combined |
| 4 | `foam_onesided` | optimizer_update | parameter_update | model_weights | YES | model_weights, m, S_in, row/col | arXiv:2611.16905v1 | SAME role+axis → BLOCK if stacked |
| 5 | `spikeflat_kl` | optimizer_update | parameter_update | model_weights | YES | model_weights, m, row/col, U_out, U_in | arXiv:2612.27616v1 | SAME role+axis → BLOCK if stacked |

**Gate evidence (`kerna-harness v2.1.0 anti-soup`):**
`results/r65_antisoup_spec_p1_stack_all_2027-01-02.json` → **`BLOCK_OVERLAP`**
(SAME_ROLE, SAME_TARGET_AXIS, SAME_OPERATES_ON, SHARED_STATE_CONTENTION) —
`results/r65_gate_antisoup_p1_stack_all_2027-01-02.json`.

=> All five are different algorithms competing for the SAME job (updating the same model weights): they are run as **1:1 independent arms on identical model / data order / token budget / evaluation**, with identical non-matrix AdamW handling, and never combined.

## 2. Part 2 — KL-distillation student optimizer arms (4 mutually exclusive 1:1 arms)

| # | arm | role | target_axis | operates_on | overlap |
|---|---|---|---|---|---|
| 1 | `adamw` | optimizer_update | parameter_update | student_weights | baseline |
| 2 | `adagrad` | optimizer_update | parameter_update | student_weights | SAME role+axis → BLOCK if stacked |
| 3 | `muon_scaled_wd` | optimizer_update | parameter_update | student_weights | SAME role+axis → BLOCK if stacked |
| 4 | `foam_onesided` | optimizer_update | parameter_update | student_weights | SAME role+axis → BLOCK if stacked |

Gate: `results/r65_gate_antisoup_p2_stack_all_2027-01-02.json` → **`BLOCK_OVERLAP`**.
Frozen teacher is SHARED input (not an arm), student objective = forward KL(p_T ‖ p_S) at every position.

## 3. Part 3 — Backprop-free fine-tuning methods (2 mutually exclusive 1:1 methods + 1 reference)

| # | method | role | target_axis | operates_on | overlap |
|---|---|---|---|---|---|
| 1 | `mezo` | zeroth_order_update | parameter_update | model_weights | fixed-lr rank-1 ZO step |
| 2 | `ganszo` | zeroth_order_update | parameter_update | model_weights | SAME role+axis → BLOCK if stacked (stage-2 scalar stepsize of the SAME rank-1 ZO direction) |
| ref | `adamw_backprop_ref` | full_backprop_update | parameter_update | model_weights | memory + convergence reference only (not an arm to combine) |

Gate: `results/r65_gate_antisoup_p3_stack_zo_2027-01-02.json` → **`BLOCK_OVERLAP`**.
GaNsZO replaces MeZO's fixed lr by the Gauss-Newton scalar stepsize on the identical perturbation direction: 1:1 comparison only.

## 4. Orthogonality across the three parts

| axis | Part 1 | Part 2 | Part 3 |
|---|---|---|---|
| objective | pretraining CE on online stream | forward KL to frozen teacher | fine-tune CE on shifted rule map |
| compute regime | backprop, token budget 1.64M | backprop, 400 steps + teacher fwd | backprop-free, 300 steps |
| What is compared | optimizer algorithm | optimizer algorithm | ZO stepsize estimator |

No mechanism is stacked across parts; the only shared elements are the world generator, R65LM architecture, and 3 evaluation seeds 0/1/2 (tuning on seed 100 only).
