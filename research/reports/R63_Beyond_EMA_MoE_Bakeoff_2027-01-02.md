# R63 — Beyond-EMA-MoE Head-to-Head Bake-off (PKM · Multi-View Latent MoE · reViT · Spar_M@K)

- Date: 2027-01-02 · Isolated lab: round-only working folder at the time (only this sanitized report is archived here)
- Cost: **KRW 0** (local CPU only, no network at run time, no external repo edits, checkpoints local under `results/ckpt/`, PII 0, private knowledge base 0)
- Host: AMD EPYC 9R45 (4 vCPU container), 1 thread per run, PyTorch 2.16 CPU
- World: 16-domain mixed-rule token task (V_SYM=32 symbols + 16 domain markers = 48 vocab, SEQ_LEN=64)
  - rule families: 1st-order affine `(a·x+b) mod 32`, **2nd-order** affine `(a·x + b·y + c) mod 32` (needs 2 tokens back), bitwise `x^y`, `x^k`, `x+b`.
  - sequence = domain-marker + segment of L=5..14 symbols; supervised = symbol→symbol inside segment. Train: 8 hot-pair phases (2 domains 70%). Eval: 8 batches × 32 seqs = 8 shifting phases (10,240 supervised tokens).
  - Pilot/design seed **100** (never one of eval seeds 0/1/2). Non-trivial: EMA-MoE ref only reaches ~0.76 @ matched budget (easy 1st-order domains ~0.9+, 2nd-order/XOR domains ~0.5–0.7).
- Model: identical backbone for all arms — 2-layer causal transformer, d=64, 4 heads, learned abs position embedding, LM head 64→32. Only the FFN sublayer is swapped, sized to the **same active FFN budget = one d=64,dff=32 expert (8,192 + 192 FLOPs/token/layer, 2×MAC)**.
- Training: AdamW lr 3e-3 wd 0.01, cosine + 100 warmup, batch 32×64, clip 5.0, **1000 steps** (~2.05 M tokens), 3 seeds 0/1/2.

## 0. Verdicts (one line each)

| arm | acc mean [worst] | verdict |
|---|---|---|
| `ema_moe_ref` (baseline, E=16 top-1, EMA router+bias, 93.75% skip) | 0.7558 [0.7438] | reference |
| `multiview_latent_moe` (R=2 sigmoid routers + 2 rank-4 latent views → input modulation) | **0.8779 [0.8728]** | **ADOPT** (+12.21pt, CE 0.4044 vs 0.7632; score–utility Spearman +0.206 vs +0.093 = **+121%**) |
| `revit_weight_merge` (softmax coefs over E=16 bank merged into 1 contiguous dense FFN) | 0.7785 [0.7648] | **ADOPT (qualified)** (+2.27pt, CE 0.6797; dispatch ops **0**, fastest measured µs) |
| `pkm_sparse_mem` (Product Key Memory 2×32 keys, cap 1024, top-2 values) | 0.7332 [0.7234] | **REJECT on accuracy at matched FLOPs** (−2.26pt); **capacity mechanism CONFIRMED** (×64 capacity at equal FLOPs/bytes; 256→1,048,576 slots flat accuracy) |
| `spar_m_at_k` (router-free competition M=4 → attached linear router) | 0.4619 [0.4507] | **REJECT at matched inference** (−29.4pt) but **core diagnostics reproduce**: hindsight 0.862, Oracle-NLL 0.451 (= **−40.9%** vs ref CE 0.763; paper −38%), margin 0.550 nats, zero collapse; attached router agreement 0.30/0.31 (chance 0.25) |
| `spar_m_at_k × multiview_latent_moe` combo | 0.4574 [0.4434] | **REJECT by LOO** (drop Spar → 0.8779 = +42.1pt; drop MV → 0.4619 = +0.46pt) |
| `revit × pkm` layer-stack (L0 reViT + L1 PKM) | 0.7498 [0.7473] | **REJECT** (swap order 0.7594; revit-only 0.7785 > PKM-only 0.7332; no super-additivity; dropping PKM raises +1.9pt) |

## 1. Sub-mechanism overlap matrix (pre-registered BEFORE any combo)

Full file: `results/R63_overlap_matrix_2027-01-02.md` (written after Part 1 1:1 bake-off, before Part 2).

| # | mechanism | role | target_axis | operates_on | updates state | same logits |
|---|---|---|---|---|---|---|
| 1 | `ema_route` | router | routing_coordinates | router_selector_inputs | EMA scores, sel_bias | gate weight only |
| 2 | `pkm_sparse_mem` | memory_lookup | memory_table_lookup | key_value_memory | K/V/W_out | no |
| 3 | `multiview_latent_moe` | input_modulation | expert_input_features | hidden_state_input | views + 2 routers | selection score only |
| 4 | `revit_weight_merge` | weight_space_merge | ffn_weight_bank | expert_weights | merged dense weights | no |
| 5 | `spar_m_at_k` | training_competition_objective | expert_winner_assignment | expert_utility_loss | expert weights (winner only) | router only |

All 5 are distinct sub-mechanisms. `kerna-harness v2.1.0 anti-soup` pre-check verdicts:
- `spar_m_at_k × multiview_latent_moe` → **ALLOW_ORTHOGONAL** (`results/r63_gate_antisoup_spar_mv_2027-01-02.json`)
- `revit_weight_merge × pkm_sparse_mem` → **ALLOW_ORTHOGONAL** (`r63_gate_antisoup_revit_pkm_2027-01-02.json`)
- `revit_weight_merge × multiview_latent_moe` → **BLOCK_OVERLAP** (SAME_ROLE `ffn_selection`, SAME_TARGET_AXIS `path_selection`) → NOT combined even though they are the top-2 by accuracy (`r63_gate_antisoup_revit_mv_blockcheck_2027-01-02.json`).
- post-hoc with measured interference (Spar×MV −27.7pt vs −Spar): **WARN_CHECK** `EMPIRICAL_INTERFERENCE` (`r63_gate_antisoup_spar_mv_posthoc_2027-01-02.json`).

## 2. Part 1 — 1:1 bake-off (3 seeds, matched active FLOPs)

### 2.1 Accuracy / CE / routing

| arm | acc mean [worst] | seeds | CE | NMI | expert purity | consecutive same-expert | router/coef entropy | active FLOPs/tok | bytes/tok (cold) |
|---|---|---|---|---|---|---|---|---|---|
| ema_moe_ref | 0.7558 [0.7438] | .7438/.7557/.7680 | 0.7632 | 0.340 | 0.366 | 0.755 | 0.935 | 123,360 | 41,856 |
| pkm_sparse_mem | 0.7332 [0.7234] | .7234/.7303/.7459 | 0.8250 | 0.120 | 0.177 | 0.216 | 0.806 | 123,520 | 42,240 |
| multiview_latent_moe | **0.8779 [0.8728]** | .8879/.8729/.8728 | **0.4044** | 0.088 | 0.185 | 0.147 | 0.982 | 132,480 | 58,112 |
| revit_weight_merge | 0.7785 [0.7648] | .7648/.7825/.7883 | 0.6797 | 0.088 | 0.124 | 1.000 (dense, no token route) | 0.374* | 123,424 | 42,048 |
| spar_m_at_k (router-mode) | 0.4619 [0.4507] | .4507/.4572/.4777 | 2.5392 | 0.082 | 0.164 | 0.162 | 0.968 | 123,264 | 41,856 |

*reViT `load_entropy_norm` is over the argmax of the per-sequence softmax coefficients (misleading: it executes a **mixture**, not argmax). Actual coefficient distributions: **entropy 0.948 ± / 0.670** (layer0/layer1), max share 0.140 / 0.313 → genuine multi-expert mixture, NOT collapsed to one expert.
Note: EMA-MoE experts do specialize by domain (NMI 0.34, purity 0.366); Multi-View experts are far less domain-aligned (NMI 0.088) yet score +12.2pt — its gain is the input modulation + dual-router selection, not domain partitioning.

### 2.2 Multi-View specific diagnostics (requested)

- **Zero extra expert FLOPs verified analytically**: expert FLOPs per layer = 8,384 (= 8,192 MAC-FLOPs + 192 bias/GELU) **identical** for EMA-ref, Multi-View, Spar and both Combo banks; Multi-View's extra cost is counted honestly in the router column: 2 sigmoid routers (4,096 FLOPs) + 2 rank-4 views (2,048 FLOPs) + gate ops (≈640) = **+4,560 FLOPs/layer** → total active 132,480 vs 123,360 (+7.4%, candidate ≥ baseline so strict budget cap holds).
- **Score–utility rank correlation** (per token over 192 eval tokens, last layer; utility = −CE of next-token prediction with expert e alone):

| | Spearman ρ mean [worst] | Pearson r mean [worst] | selector regret CE (selected − best expert) |
|---|---|---|---|
| ema_moe_ref | +0.093 [0.073] | +0.109 [0.061] | 0.760 |
| multiview_latent_moe | **+0.206 [0.173]** | **+0.205 [0.172]** | **0.480** |

Spearman **+121%** relative (paper reports +58% in the worst layer of a 10B-A1B model); regret −37%. Claim `r63_p1_multiview_vs_ema_ref_score_utility_spearman` = **ADOPT** (strict, worst seed above ref).

### 2.3 Spar_M@K diagnostics (requested)

| metric | mean [worst] | seeds | vs EMA-ref |
|---|---|---|---|
| competition hindsight acc (winner by utility among M=4) | **0.8620 [0.8572]** | .8572/.8638/.8649 | **+10.6pt** over ref acc 0.756 |
| Oracle-NLL (CE of best-of-4 candidate) | **0.4513 [0.4700]** | .4700/.4416/.4422 | **−40.9%** vs ref CE 0.7632 (paper −38%) |
| prediction margin (top1−top2 utility, nats) | **0.5498 [0.5392]** | .5708/.5395/.5392 | >0, decisive |
| oracle best-of-E acc / CE (all 16, 192 tokens) | 0.8889 / 0.3494 | .9062/.8385/.9219 | upper bound |
| winner collapse (L0 / L1) entropy_norm | **0.9993 / 0.9995** | — | zero collapse |
| winner max share (L0 / L1) | 0.070 / 0.068 | — | ideal balance |
| dead experts | 0.0 | — | — |
| router–winner agreement held-out (L0 / L1) | 0.297 / 0.310 | — | chance = 0.25 |
| router-mode val acc | 0.4619 [0.4507] | — | **−29.4pt vs ref** |

Honest reading: the router-free competition does what the paper claims for the experts (margin, Oracle-NLL, hindsight, zero collapse), **but the attached linear router cannot recover the winners from h** (agreement ≈ chance, predicted logits near-uniform 0.99 entropy). A dual-sigmoid-router variant (`spar_multiview_dual`, pilot seed 100: acc 0.4437, hindsight 0.855) fails the same way, so it is not a linear-router artefact. Inference router-mode is therefore **REJECT** at matched active FLOPs.
Training-cost disclosure: competition forward = M=4 candidate experts per token per layer + layer-0 aux probe head (d→32) → ≈4.4× FFN-side training FLOPs of ref; inference router-mode is matched (123,264 FLOPs/token). Implementation deviation: layer-1 utility uses the true LM head, layer-0 utility uses a shared aux probe trained on all M candidate outputs (documented).
Bug disclosure: an earlier build had a layer-0 utility sign bug (u = +CE → picked the *worst* candidate). Fixed before final runs; pilot seed 100 before→after fix: hindsight 0.840→0.862, margin 0.35→0.55, router-mode 0.604→0.46. All final numbers above are post-fix.

### 2.4 PKM capacity-vs-compute (requested)

Main arm: 2 subkeys × 32 keys × 32-d, top-2 sparse softmax value read (16-d per subkey → 32 → out proj 32→64), **capacity 32²=1,024 slots**, matched FLOPs 123,520 (ref 123,360) and bytes 42,240 (ref 41,856).
Capacity sweep (pilot seed 100, 1000 steps, all at **matched active FLOPs ≈ 123.3–123.6k** and matched bytes ≈ 41.7–42.5 KB):

| variant | subkeys × keys | capacity (slots) | ×MoE-16 | FLOPs/tok | bytes/tok | params | pilot acc |
|---|---|---|---|---|---|---|---|
| pkm_2sub_16key | 2×16 | 256 | ×16 | 123,648 | 42,496 | 6,208 | 0.7341 |
| **pkm_2sub_32key (main)** | 2×32 | **1,024** | **×64** | 123,520 | 42,240 | 6,720 | 0.7377 |
| pkm_2sub_64key | 2×64 | 4,096 | ×256 | 123,264 | 41,728 | 6,208 | 0.7414 |
| **pkm_4sub_32key** | 4×32 | **1,048,576** | **×65,536** | 123,520 | 42,240 | 6,720 | 0.7328 |

→ **4096× capacity span (256 → 1,048,576 slots) at constant active FLOPs/bytes, accuracy flat within 0.86pt (0.733–0.741)**: the "capacity >> compute" regime reproduces in miniature. Against EMA-MoE: ×64 (main) to ×65,536 (4-subkey) capacity at equal active FLOPs/bytes, accuracy −2.3pt vs ref (no accuracy win at equal *capacity-free* budget). DRAM bytes/token are essentially equal because key scoring (8 KB) and out-proj weights (8.4 KB) dominate; PKM's memory saving is value rows (128–256 B).

## 3. Part 2 — Orthogonal combos + full LOO

### 3.1 Primary (pre-registered): `spar_m_at_k × multiview_latent_moe`
Training = router-free competition (M=4 candidates, winner by utility) with Multi-View latent views modulating **each candidate's** input (h·gate) and 2 sigmoid routers blending views; inference = attached router selects, views modulate (matched FLOPs + MV overhead = 136,576).

| arm | acc mean [worst] | CE | role |
|---|---|---|---|
| Full combo `spar_multiview_combo` | 0.4574 [0.4434] | 2.6506 | Spar selection (competition+router) + MV views |
| **−A: drop Spar** → `multiview_latent_moe` | **0.8779 [0.8728]** | 0.4044 | +42.1pt → **Spar is net-negative in combo** |
| **−B: drop MV** → `spar_m_at_k` | 0.4619 [0.4507] | 2.5392 | +0.46pt → **MV modulation is not load-bearing in combo** |
| ref `ema_moe_ref` | 0.7558 [0.7438] | 0.7632 | — |

LOO verdict: **REJECT combo**. Structurally orthogonal (anti-soup ALLOW) but empirically interfering (anti-soup post-hoc WARN_CHECK `EMPIRICAL_INTERFERENCE`). Mechanism: both Spar and Multi-View want to own the *selection* axis at inference; competition winner + attached router is near-chance, and the Multi-View router's own selection (which drives its +12.2pt) is discarded in the combo. Hindsight of the combo (0.854) ≈ Spar alone (0.862), so adding views did not improve the competition expert bank either.

### 3.2 Secondary (brief's other suggested pair): `revit_weight_merge × pkm_sparse_mem` layer-stack
Orthogonal modules stacked across the 2 layers (anti-soup ALLOW), matched FLOPs 123,472, bytes 42,144:

| config | acc mean [worst] | seeds | CE |
|---|---|---|---|
| L0 reViT + L1 PKM | 0.7498 [0.7473] | .7473/.7475/.7547 | 0.7690 |
| L0 PKM + L1 reViT (order control) | 0.7594 [0.7505] | .7551/.7505/.7725 | 0.7513 |
| reViT both layers (Part 1) | **0.7785 [0.7648]** | .7648/.7825/.7883 | 0.6797 |
| PKM both layers (Part 1) | 0.7332 [0.7234] | .7234/.7303/.7459 | 0.8250 |

→ No super-additivity: both mixed orders sit between the components (order effect +0.96pt for PKM-first); dropping PKM (→ reViT-only) **raises +1.9pt** → PKM net-negative in the mix. **REJECT combo** (PKM load-bearing ∩ reViT load-bearing, but the combination is not better than reViT alone).

## 4. Part 3 — Hardware honesty (logical sparsity ≠ roofline ≠ measured µs)

Method: paired same-process **interleaved** timing of all arms (21 rounds × 3 seeds, inference-only no_grad, batch 32×64 = 2048 tokens, 1 thread, 3 warmups); analytic FLOPs = 2×MAC/token, analytic cold DRAM bytes = weights/rows fetched once. Peak for the "mfu_effective" column = theoretical single-thread AVX-512 FMA peak 64 flop/cycle × 2.6 GHz = **1.66e11 FLOP/s** (formula only, NOT a hardware counter).

| arm | logical sparsity (work skipped %) | active FLOPs/tok | dense ref | bytes/tok cold | bytes/tok cache-adj* | **measured µs/tok median (min, IQR)** | tok/s (1T) | energy proxy/tok | mfu_effective (analytic/peak) | dispatch ops/tok |
|---|---|---|---|---|---|---|---|---|---|---|
| ema_moe_ref | **67.09%** (93.75% of FFN expert work) | 123,360 | 374,880 (all 16 experts) | 41,856 | 16,522 | 5.23 (4.37, 2.10) | 191k | 45,711 | 0.142 | 4 |
| pkm_sparse_mem | **4.46%** (compute vs all-values read; **99.90%** of 1024 memory slots unused) | 123,520 | 129,280 | 42,240 | 42,240 | 6.71 (5.47, 3.08) | 149k | 46,100 | 0.111 | 4 |
| multiview_latent_moe | **65.50%** (93.75% of expert work) | 132,480 | 384,000 | 58,112 | 53,187 | 6.94 (5.91, 5.60) | 144k | 62,252 | 0.115 | 4 |
| revit_weight_merge | **0.00%** (executes 1 dense FFN — no FLOP skipping; its win is 0 dispatch) | 123,424 | 123,424 (own dense) | 42,048 | 42,048 | **4.86 (3.75, 1.62)** | 206k | 45,905 | 0.153 | **0** |
| spar_m_at_k (router) | 67.11% (93.75% of expert work) | 123,264 | 374,784 | 41,856 | 36,422 | 5.12 (4.26, 1.25) | 195k | 45,708 | 0.145 | 4 |
| spar_multiview_combo | 64.81% | 136,576 | 388,096 | 66,432 | 66,432 | 6.34 (5.51, 0.88) | 158k | 70,700 | 0.130 | 4 |

\*cache-adjusted = cold − 2·hit·expert_bytes (1-entry expert cache; hit = measured consecutive-same-expert rate: ref 0.755, MV 0.147, spar 0.162; PKM/reViT have no token-indexed expert fetch). Energy proxy relative = bytes·1.0 + flops·0.03125.

Hardware honesty notes:
- **Logical sparsity is NOT MFU**: the work-skipped column (67% total / 93.75% FFN) is separated from mfu_effective (0.11–0.15, an analytic active-FLOPs/theoretical-peak ratio, not a measured hardware counter). `kerna-harness efficiency-roofline` on all 6 arms: **6/6 HONEST** (`results/r63_gate_efficiency_roofline_2027-01-02.json`, per-claim reports in `results/claims/`).
- **Measured CPU µs does not show PKM's "7.6× mobile throughput vs MoE"** in this toy: PKM 6.71 vs ref 5.23 µs/tok (1.28× *slower*). Reason: at d=64/dff=32 the pure-PyTorch reference is dominated by fixed kernel/Python overhead and PKM's key-scoring matmul (8 KB keys read) is as large as MoE's router+expert; bytes/token are equal. The 7.6× claim needs the capacity>>compute + fused-kernel mobile regime, not reproduced here — report as unverified for this scale, capacity advantage confirmed instead.
- **reViT is the fastest measured** (4.86 µs/tok, −7% vs ref) and is the only arm with **zero token-indexed dispatch ops** and no routing index tensors; its accuracy win is small (+2.3pt) and its coefficient pooling is a **sequence-level (non-causal) summary** — flagged limitation; the causal (first-token) variant was not run and is the next check before adopting it.
- Multi-View costs +36% energy proxy (2 routers + views + larger bytes 58KB vs 42KB) for +12.2pt accuracy — the best accuracy-per-token trade in this bake-off; measured +1.7 µs/tok.
- Measured µs is noisy on the shared 4-vCPU host (IQR 1–5.6 µs/tok); interleaved pairing keeps the rank order (revit < spar ≈ ref < combo < pkm ≈ mv) across repeated runs. Not a fused-kernel benchmark; no GPU/MFU claim.

## 5. Verification & gate results (kerna-harness v2.1.0)

| gate | result | artifact |
|---|---|---|
| `matched-flops --strict-budget-cap` | **ALLOW** — 13 claims, 6 win claims, block 0, warn 0, budget_cap_checked 5, budget_cap_exceeded 0 | `results/r63_gate_matched_flops_2027-01-02.json` |
| `crest-strict` | 6 STRICT_IMPROVE / 7 REJECT_TIE_NOISE / 0 REJECT_WORST_REGRESS (exit 1 expected: losses/ties present) | `results/r63_gate_crest_strict_2027-01-02.json` |
| `leakage-audit` | **CLEAN** — train 3,072 / eval 768 samples, exact 0, near 0 | `results/r63_gate_leakage_2027-01-02.json` |
| `efficiency-roofline` | **6/6 HONEST** (no SPARSITY_AS_MFU, no FAKE_E2E_MFU, no BANDWIDTH_BOUND_ILLUSION, no FRAGMENTATION) | `results/r63_gate_efficiency_roofline_2027-01-02.json` |
| `anti-soup` (pre) | Spar×MV **ALLOW_ORTHOGONAL** · reViT×PKM **ALLOW_ORTHOGONAL** · reViT×MV **BLOCK_OVERLAP** | `results/r63_gate_antisoup_*.json` |
| `anti-soup` (post) | Spar×MV **WARN_CHECK** (`EMPIRICAL_INTERFERENCE` δ −0.2774 val_acc) | `results/r63_gate_antisoup_spar_mv_posthoc_2027-01-02.json` |
| unit tests | **119/119 PASS (100%)** | `results/test_results_2027-01-02.json` |

FLOPs declaration policy: analytic FLOPs fields attached only when `candidate_flops ≥ baseline_flops` (MV 132,480, reViT 123,424, combo 136,576 satisfy; PKM 123,520 ≥ 123,360 declared on its loss claims too; Spar 123,264 < ref → flops fields omitted on its loss claims) — no false budget-cap block, every declared claim budget-capped.

## 6. Limitations / next steps

1. Toy scale: 2 layers, d=64, active dff=32, 16 domains, 1000 steps. Absolute accuracies are not LLM claims; mechanism ordering is the deliverable.
2. Spar_M@K: strong oracle/hindsight diagnostics but attached-router inference fails (linear and dual-sigmoid both ~0.44–0.46). Next: router capacity (MLP router costs +6.6% total FLOPs — must be budget-matched by shrinking experts), or a "router-free at inference" variant (M-candidate competition at inference, honest FLOPs = M× expert), or utility regression on multi-token context to denoise winner labels.
3. reViT: sequence-pooled merge coefficients are non-causal for a streaming LM. Next: causal prefix-pooled / chunked merge variant (merge cost × chunks) to see if the +2.3pt survives without the future summary; also check recurrent/depth-programmed setting (the paper's native setting) rather than 2 non-recurrent layers.
4. Multi-View: ADOPT is the only clear accuracy winner (+12.2pt, rank corr +121%, regret −37%). Next: views-only vs dual-router-only ablation, rank sweep (2/4/8), and larger-scale (wider d/dff, more steps) to see whether the +7.4% FLOPs overhead shrinks as experts dominate.
5. PKM: capacity scaling confirmed (256→1,048,576 slots flat at equal FLOPs/bytes) but no accuracy gain and no CPU speedup in this regime; its regime is capacity-heavy long-tail memory with fused lookup kernels (Kerna runtime), not tiny dense FFN parity.
6. Measured µs is a pure-PyTorch reference on a shared container — directional only; no fused kernel (Kerna C11 runtime) benchmark was run.

## 7. Artifacts

- Code: `common.py`, `r63_model.py`, `part1_bakeoff.py`, `part3_hw_roofline.py`, `make_audit_data.py`, `build_summary.py`, `tests/test_core.py`, `run_r63.sh`
- Results: `results/r63_part1_agg_2027-01-02.json`, `results/r63_part2b_mixed_agg_2027-01-02.json`, `results/r63_summary_2027-01-02.json`, `results/r63_crest_evals_2027-01-02.json`, `results/r63_part3_hw_roofline_2027-01-02.json`, `results/r63_efficiency_claims_2027-01-02.json`, `results/r63_pkm_capacity_sweep_2027-01-02.json`, `results/r63_gate_*.json`, `results/R63_overlap_matrix_2027-01-02.md`, `results/test_results_2027-01-02.json`
- Per-run raw JSON: `results/runs/{p1,p2,p3,pilot}_*.json`; local checkpoints `results/ckpt/` (never published); leakage sample files `results/data/r63_{train,eval}_samples_2027-01-02.jsonl`
- Lessons line appended to 비공개 운영 로그 `LESSONS_LOG.jsonl` (id `R63`).
