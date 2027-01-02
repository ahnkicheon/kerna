# R63 — Sub-mechanism overlap matrix (written BEFORE running any combo)

Date: 2027-01-02 (written after Part 1 1:1 bake-off, before Part 2 combo/LOO runs).
Gate evidence: `kerna-harness v2.1.0 anti-soup` (see `r63_gate_antisoup_*.json`).

| # | mechanism | role (canonical) | target_axis | operates_on | updates state? | modifies same logits? | paper |
|---|---|---|---|---|---|---|---|
| 1 | `ema_route` (EMA-smoothed top-1 token dispatch) | router | routing_coordinates | router_selector_inputs | buffer: EMA scores, sel_bias | gate weight only | R60/R62 EMA routing |
| 2 | `pkm_sparse_mem` (split-key product lookup) | memory_lookup | memory_table_lookup | key_value_memory | K/V/W_out weights | no | arXiv:2611.37471v1 |
| 3 | `multiview_latent_moe` (R=2 sigmoid routers + 2 low-rank views modulating selected expert input) | input_modulation | expert_input_features | hidden_state_input | view projections + 2 routers | selection score only | arXiv:2610.40577v2 |
| 4 | `revit_weight_merge` (softmax coefs merged into 1 dense FFN) | weight_space_merge | ffn_weight_bank | expert_weights | merged dense weights | no | arXiv:2610.12448v1 |
| 5 | `spar_m_at_k` (router-free competition: winner carries gradient; router attached for inference) | training_competition_objective | expert_winner_assignment | expert_utility_loss | expert weights (winner only) | router (post-hoc) only | arXiv:2612.03136v1 |

**All five are distinct sub-mechanisms**: token-dispatch (1), memory lookup (2), input
modulation (3), weight-space merge (4), and training competition (5) never share the same
role/target_axis pair.

## Pairwise orthogonality pre-check (kerna-harness v2.1.0 `anti-soup`)

| pair | verdict | reason |
|---|---|---|
| `spar_m_at_k` × `multiview_latent_moe` | **ALLOW_ORTHOGONAL** | competition objective (winner assignment / utility loss) vs input modulation (hidden-state input features) — no shared role/axis/state |
| `revit_weight_merge` × `pkm_sparse_mem` | **ALLOW_ORTHOGONAL** | weight-space merge (ffn weight bank) vs memory lookup (key-value memory table) |
| `revit_weight_merge` × `multiview_latent_moe` | **BLOCK_OVERLAP** (SAME_ROLE `ffn_selection`, SAME_TARGET_AXIS `path_selection`) | both decide the per-token FFN selection path → NOT an orthogonal combo, not tested |

**Decision rule applied before Part 2**: Part 1 winners by matched-budget accuracy are
Multi-View (+12.2pt) and reViT (+2.3pt), but that pair is anti-soup BLOCK (same role/axis) so it
is NOT combined. The top-2 *orthogonal* winners are **Multi-View** (input modulation) and
**Spar_M@K** (competition objective — wins its own paper metrics: hindsight acc +10.6pt over EMA
ref, prediction margin 0.55 nats, Oracle-NLL −40.9%; its attached-router inference loses 0.462 vs
0.756, see Part 1). (Pre-registration written before the Part 2 runs; final post-bugfix numbers.). Therefore
Part 2 tests the orthogonal combo **`spar_m_at_k` + `multiview_latent_moe`** with full LOO:
- Full = Spar_M@K competition × Multi-View modulation (`spar_multiview_combo`)
- −A (drop Spar, keep MV) = `multiview_latent_moe` (Part 1 arm 3, 3 seeds)
- −B (drop MV, keep Spar) = `spar_m_at_k` (Part 1 arm 5, 3 seeds)
- Reference = `ema_moe_ref` (Part 1 arm 1, 3 seeds)
