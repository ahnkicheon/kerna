# R36 — Cross-Architecture Ultra-Efficient Distillation: OPRD-Bridge · SimOPD · RED eRank · CKA

**Date**: 2027-01-01 (Asia/Seoul) · **Folder**: isolated lab folder for this round · **Cost**: ₩0, local CPU only (no network, no external repo edits, no weight push, no PII)
**Papers referenced in the brief**: OPRD-Bridge (`arXiv:2606.06021`), RED `eRank` Preservation (`arXiv:2605.29327`), SimOPD Relational Transfer (`arXiv:2610.23306v1`). Implemented from the mechanism descriptions in the brief; the arXiv IDs themselves were not fetched.
**Runtime**: torch 2.16.0+cpu, 4 shared CPU cores (sibling jobs on the host → timing noisy), 1 thread per seed process, 3 seeds (0,1,2) each for everything.

---

## 1. Setup

**Task (multi-step symbolic reasoning, unseen-depth OOD)** — composed modular-arithmetic chains (mod 5, `+`/`-`):
`[BOS] a0 op1 a1 op2 a2 … opD aD [EQ]` → predict the final value token at the last `[EQ]` position.
Vocabulary 10 tokens (PAD, BOS, digits 0-4, `+`, `-`, `=`), length `2·D+3`.
- **Train depths**: D ∈ {1,2,3}, fresh random batches every step (never repeats a fixed train file).
- **In-dist test**: fixed 1024 examples per depth D=1..1024 each (depths 1,2,3; mean over 3 depths = `indist_mean`).
- **Unseen-depth OOD test**: D=4 and D=5 (never generated in training), same 1024 each; `ood_mean` = mean(D4,D5). Chance = 0.20.
- Unique input support: D1=50, D2=500, D3=5,000, D4=50,000, D5=500,000.

**Teacher → Student (deliberate architecture, width, depth-type and parameter mismatch)**

| model | architecture | d | heads | params | ratio |
|---|---|---|---|---|---|
| Teacher | 4 × MHA Transformer (Pre-LN, MLP 4×, learned pos emb, full vocab head) | 96 | 4 | **450,730** | 1.00× |
| Student | 4-layer heterogeneous hybrid `[CFDN-gated-delta-rule, MHA, CFDN, MHA]` (each with 4× MLP, Pre-LN) | 48 | 4 | **115,562** | **0.2564×** |

`CFDN` block = naive gated delta-rule recurrence: `S_t = α_t S_{t−1} + β_t (v_t − α_t S_{t−1} k_t) k_tᵀ`, `o_t = S_t q_t` per head (α,β sigmoid gates; k,q L2-normalised). Different inductive bias from the teacher's softmax attention.

**Training**: AdamW (wd 0.01), warmup 50 + cosine to 0.1×lr; teacher 1200 steps lr 1e-3 batch 128; every student run 650 steps lr 1.5e-3 batch 128 (batch split 43/43/42 over depths 1/2/3). Student init seed is identical for every method/regime (`seed*100+7`). All runs use the same fixed hyper-parameters (no tuning on eval sets; only one pre-registration sanity pilot on seed 0 at a different step count).

**Regimes**
- **Regime A (shared vocab)**: `A:ce_only`, `A:output_kl`, `A:oprd_rand`, `A:oprd_aa`, `A:simopd`, `A:oprd_aa+simopd`, `A:ce_only_flops` (matched-FLOPs baseline).
- **Regime B (scrambled vocab, simulating cross-tokenizer)**: student sees token ids and labels mapped through a fixed derangement `perm = [4,2,7,8,6,3,5,1,9,0]` (digit answer ids {2..6} → {7,8,6,3,5}); teacher keeps original ids → **logit-space KL is unusable, output-KL is not run in B**. `B:ce_only`, `B:oprd_rand`, `B:oprd_aa`, `B:simopd`. (CE is still on scrambled labels, so the student task is statistically isomorphic; the only removed option is logit KL.)

**Methods** (loss = CE + λ·term; λ_kl=1, T=2; λ_oprd=1; λ_sim=2; all on the last-position hidden state)
- **OPRD-Bridge**: frozen rank-r teacher→student projector `P` (48×96, r=8) fitted **once** on hidden states of 2048 **unlabeled** probe inputs (no labels, no logits, no answer tokens):
  - `oprd_aa` (activation-aware): teacher top-r PCA activation subspace × student-init top-r PCA activation subspace, RMS-calibrated to student hidden RMS.
  - `oprd_rand`: random orthonormal r-dim subspaces in both spaces, same RMS calibration.
  - loss `MSE(unit(h_s), unit(P h_t))`, gradient only into the student (P frozen, requires_grad=False).
- **SimOPD**: relational similarity-matrix matching in each model's own space: `MSE(G_s, G_t)` where `G = unit(H) unit(H)ᵀ` (128×128 batch Gram of last-position hidden). No projection, no token alignment needed.
- **output_KL**: `KL(softmax(t/T) ‖ softmax(s/T))·T²` on the 5-class answer slice (Regime A only).

**FLOPs accounting** (`~6·P·T` per student train step, `~2·P·T` per teacher forward; tokens/step = 128×7):
student train step 0.621 GFLOP, teacher forward 0.808 GFLOP → KD step 1.429 GFLOP (**+130%**). Matched-FLOPs CE step ratio = `1 + P_t/(3P_s)` = **2.300×** → **1495 steps** of CE_only at the same total FLOPs as 650 steps of any KD run.

---

## 2. Results

### 2.1 Teacher (1200 steps, 1 thread)

| seed | D1 | D2 | D3 (hardest taught) | D4 OOD | D5 OOD | indist mean | OOD mean | wall | ms/step |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.000 | 1.000 | **0.839** | 0.229 | 0.194 | 0.946 | 0.212 | 46.2 s | 38.2 |
| 1 | 1.000 | 1.000 | 0.648 | 0.198 | 0.212 | 0.883 | 0.205 | 50.1 s | 41.5 |
| 2 | 1.000 | 1.000 | 0.654 | 0.217 | 0.192 | 0.885 | 0.205 | 47.2 s | 39.0 |

Teacher fails completely on unseen depth (D4/D5 ≈ chance 0.20) and has large seed variance on D3 (0.648–0.839).

### 2.2 Student main table — 3 seeds, mean ± sd (worst seed), 650 steps unless noted

| method | steps | indist mean±sd | worst seed | D3 mean±sd | OOD(D4-5) | CKA vs T | eRank | sim-corr | OPRD cos | ms/step | wall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A:ce_only | 650 | 0.917±0.080 | 0.839 | 0.750±0.240 | 0.194 | 0.816 | 18.8 | 0.812 | – | 39.4 | 27.8 s |
| A:output_kl | 650 | 0.875±0.069 | 0.827 | 0.624±0.208 | 0.208 | **0.891** | 18.4 | 0.888 | – | 51.8 | 35.4 s |
| A:oprd_rand | 650 | 0.910±0.076 | 0.863 | 0.731±0.229 | 0.205 | 0.803 | 18.7 | 0.798 | 0.260 | 54.5 | 38.1 s |
| A:oprd_aa | 650 | 0.907±0.095 | 0.810 | 0.722±0.280 | 0.197 | 0.804 | 19.0 | 0.796 | 0.268 | 52.1 | 35.9 s |
| A:simopd | 650 | 0.901±0.083 | 0.829 | 0.704±0.248 | 0.199 | **0.910** | 22.1 | 0.908 | – | 54.7 | 38.1 s |
| A:oprd_aa+simopd | 650 | 0.914±0.069 | 0.845 | 0.741±0.207 | 0.198 | 0.907 | 22.3 | 0.905 | 0.219 | 80.5* | 56.4 s |
| **A:ce_only_flops (matched FLOPs)** | **1495** | **0.9999±0.0002** | **0.9997** | **1.000±0.001** | 0.199 | 0.858 | 15.4 | 0.854 | – | 59.4* | 91.8 s |
| B:ce_only | 650 | 0.931±0.050 | 0.887 | 0.793±0.149 | 0.218 | 0.796 | 17.5 | 0.790 | – | 71.9* | 50.4 s |
| B:oprd_rand | 650 | 0.932±0.041 | 0.884 | 0.796±0.124 | 0.217 | 0.807 | 17.7 | 0.802 | 0.198 | 68.5* | 47.1 s |
| **B:oprd_aa** | 650 | **0.982±0.012** | **0.971** | **0.947±0.037** | 0.224 | 0.809 | 15.8 | 0.803 | 0.284 | 57.8 | 40.4 s |
| B:simopd | 650 | 0.854±0.071 | 0.810 | 0.561±0.213 | 0.203 | 0.892 | 24.0 | 0.890 | – | 87.5* | 60.4 s |

\* step-time measured under shared-host CPU contention (sibling agents); timings vary ~2× across runs of the same config, so only the qualitative cost (KD adds the teacher forward, ≈+30–50% FLOPs on top of the student step; full KD step = 2.30× student CE step analytically) is reliable.

Per-seed `indist_mean` (mean is dominated by seed difficulty — see §4.3):
- `A:ce_only` [0.913, 0.839, 0.999]; `A:output_kl` [0.843, 0.827, 0.954]; `A:oprd_rand` [0.870, 0.863, 0.998]; `A:oprd_aa` [0.911, 0.810, 0.999]; `A:simopd` [0.829, 0.884, 0.992]; `A:oprd_aa+simopd` [0.845, 0.912, 0.984]; `A:ce_only_flops` [1.000, 0.9997, 1.000];
- `B:ce_only` [0.887, 0.985, 0.922]; `B:oprd_rand` [0.884, 0.958, 0.954]; `B:oprd_aa` [0.980, 0.995, 0.971]; `B:simopd` [0.936, 0.816, 0.810].

**Deltas vs same-step `A:ce_only`** (per-seed Δindist, wins/3):
- `A:output_kl` −0.042 (seeds −0.070, −0.011, −0.045; **0/3 wins**) but CKA +0.075 (3/3)
- `A:oprd_rand` −0.006 (1/3), CKA −0.013
- `A:oprd_aa` −0.010 (1/3), CKA −0.013
- `A:simopd` −0.015 (1/3), CKA **+0.094** (3/3), eRank **+3.35**
- `A:oprd_aa+simopd` −0.003 (1/3), CKA **+0.091**, eRank +3.56
- `A:ce_only_flops` **+0.083** (3/3) — **1.000 on every seed**.

**Regime B deltas vs same-step `B:ce_only`** (output KL unavailable):
- `B:oprd_rand` +0.001 −0.003, −0.027, +0.032 (1/3 wins)
- **`B:oprd_aa` +0.051** +0.093, +0.011, +0.050 (**3/3 wins**)
- `B:simopd` −0.077 +0.049, −0.169, −0.112 (1/3 wins)

### 2.3 CKA / Platonic convergence

- **Within training trajectories** (33 runs × 5 checkpoints, step 0/162/325/487/650): correlation between CKA(student, teacher) and in-dist accuracy **mean r = 0.944 (median 0.957)** — representation alignment rises with learning, as Platonic-convergence predicts.
- **Across final models** (33 runs): CKA vs accuracy **r = −0.10** (spearman −0.08); SimOPD/output-KL get the highest final CKA (0.892–0.910) yet not higher accuracy, while the best final model `B:oprd_aa` has CKA 0.809. So CKA is a *progress* correlate, not a cross-method performance predictor here.
- Projected-teacher/student CKA: activation-aware target CKA 0.80 vs random target 0.65–0.74 for non-OPRD methods → the `aa` subspace is more aligned with student representations than a random rank-8 view.
- SimOPD raises relational similarity-matrix correlation with the teacher from 0.812 (CE) to 0.908 (and output-KL to 0.888) — relational alignment is achieved by KL/SimOPD, but it does not translate into higher accuracy.

### 2.4 RED `eRank` diagnostics (implemented, results **do not support** an eRank-drop → collapse causal story in this setting)

Definition used: `eRank = exp(H(normalized singular values))` of the column-centered last-position hidden matrix (n=512 probe samples).

- **Projected target eRank vs student eRank** (probe, seed means): teacher hidden eRank = 31.3 / 33.4 / 27.9 (max 96); rank-8 OPRD target eRank = **6.25 (aa) vs 6.13 (rand)** (seed means; e.g. seed 0: 6.33 vs 6.25); student final eRank = 18.8 (CE), 19.0 (`oprd_aa`), 18.7 (`oprd_rand`), 22.1 (`simopd`), 22.3 (`aa+simopd`), 15.4 (CE, matched FLOPs). Random vs activation-aware initialization of the projection matrix changes target eRank by only ~0.13 and student eRank by ~0.3 — **no eRank collapse under a low-rank frozen bridge**.
- **Rank sweep (seed 0, 650 steps, activation-aware unless tagged)**:

| bridge | rank | target eRank | student eRank | indist | D3 | OOD |
|---|---|---|---|---|---|---|
| aa_r2 | 2 | 2.00 | 19.03 | 0.900 | 0.700 | 0.212 |
| aa_r8 (main) | 8 | 6.33 | 19.03 | 0.910 | 0.732 | 0.197 |
| aa_r16 | 16 | 10.43 | 18.81 | 0.919 | 0.758 | 0.210 |
| aa_r48 | 48 | 22.15 | 18.62 | 0.920 | 0.760 | 0.197 |
| rand_r48 | 48 | 21.38 | 18.96 | 0.897 | 0.690 | 0.195 |

  Student eRank is flat (18.6–19.0) across a 24× change in target eRank; accuracy varies only 0.020. Activation-aware beats random at both r=8 (+0.040) and r=48 (+0.023) on seed 0, but the magnitude is within seed noise.
- **Multi-step collapse vs eRank**: accuracy collapses on unseen depth (D4/D5 → 0.20 ≈ chance) while **eRank rises** with depth — teacher eRank 17.3 → 32.1 → 41.7 → 42.2 → 42.3 over D1–D5; student (CE) eRank 14.1 → 19.3 → 23.7 → 27.3 → 24.5. Depth-wise eRank–accuracy correlation is **−0.80 (teacher)** / **−0.75 (student)** — *higher* eRank at the collapsed depths.
- **Across checkpoints/runs**: eRank–accuracy correlation −0.34 across 162 checkpoints; final-step across 33 runs **r = −0.77**; within-run trajectory median r = −0.63. **Lower eRank is associated with better accuracy** (compression with learning: `ce_only_flops` reaches 1.000 at eRank 15.4), while SimOPD *inflates* eRank (+3.35 vs CE) with no accuracy gain. No evidence that an eRank drop precedes reasoning collapse; if anything eRank inflation without alignment is the failure signature observed.

---

## 3. Mandatory Radical Self-Doubt Audit

### 3.1 Shortcut / leakage audit
- **Bridge fitting is label-free and hidden-only**: `make_act_aware_bridge_t2s(Ht, Hs, r)` / `make_random_bridge_t2s(seed, Ht, Hs, r)` take hidden tensors only (unit test asserts the signatures contain no label argument); probe labels are explicitly generated and discarded (`probe_x, _ = gen_batch(...)`); the regression probe uses a separate RNG stream (`888000+seed`) from the tracking probe (`777000+seed`) and from eval (`9000+17d`). Determinism test: identical hidden states → identical bridge (nothing else can influence it). OPRD/SimOPD losses use teacher hidden states only; Regime B never touches teacher logits (`assert not (regime=="B" and use_kl)`), and teacher forwards are under `torch.no_grad()`.
- **Train / eval split — honest finite-support audit**: the task is a deterministic finite function whose support is 50 / 500 / 5,000 sequences for D1/D2/D3. Training draws fresh from the full support every step, so literal token-row disjointness is impossible at taught depths: replaying a seed-0 student stream shows coverage of unique eval rows = 100% (D1), 100% (D2), **99.7% (D3)**. The unseen-depth OOD eval sets (D4, D5; 50,000 / 500,000 support) have **0% overlap** and are never generated in training. This is stated openly: in-dist numbers measure iid function learning, not held-out-combination generalization; the only held-out axis is depth, and every model (teacher included) is at chance there.
- **No test data used for any decision**: fixed hyper-parameters (λ, lr, T, rank) chosen before the 3-seed runs; student init seeds identical across methods; checkpoint evaluations are 512-row slices of the same fixed eval sets; no early stopping or model selection.
- **Scrambled-vocab regime**: permutation is a derangement (bijection tested), and CE/SimOPD/OPRD are computed without any token alignment between teacher and student.
- **Residual caveat**: A and B student runs use different training RNG streams (`seed+5000` vs `seed+5100`) and scrambled embedding ids, so cross-regime comparisons (e.g. B:oprd_aa 0.982 vs A:oprd_aa 0.907) are **confounded with data-stream/embedding-seed luck**; only within-regime deltas vs the same-regime CE baseline are interpretable.

### 3.2 Matched-FLOPs / matched-steps simple-baseline ablation
- **Matched steps (650)**: `CE_only` vs `output_KL_only` (when vocab shared) vs `random_proj_OPRD` vs `oprd_aa` vs `SimOPD` vs combo: none of the KD methods beats `CE_only` reliably in-dist — Δindist −0.042 to −0.003, wins ≤1/3 seeds each (except B:oprd_aa +0.051, 3/3). Output-KL *hurts* accuracy on all 3 seeds despite +0.075 CKA.
- **Matched FLOPs** (analytic 2.300× step ratio, 1495 CE steps): `A:ce_only_flops` reaches **0.9999 ± 0.0002** in-dist (D3 1.000±0.001) on all 3 seeds — it **dominates every KD method**, whose extra teacher-forward compute (0.808 GFLOP/step, +130%) buys no accuracy at 650 steps. This is the headline result of the audit: in this small-CPU regime, distillation is not FLOP-efficient compared to simply training the small student longer.
- KD runs also cost more wall-clock per step (teacher forward), and combined `oprd_aa+simopd` was the slowest config (80.5 ms/step).
- **Failure modes**: (i) unseen-depth OOD stays at chance for teacher and every student (no length generalization); (ii) seed variance (0.84–1.00 for identical CE config) is larger than any KD-vs-CE difference; (iii) `SimOPD` boosts both CKA (+0.09) and eRank (+3.3) yet lowers accuracy (−0.015 A, −0.077 B) — representation alignment/expansion ≠ better task accuracy; (iv) `output_KL` aligns representations most cheaply and most (CKA +0.075) but lowers accuracy; (v) low-rank bridge rank (2→48) barely matters for student eRank or accuracy; (vi) activation-aware vs random bridge is worth at most ~+0.02–0.05 accuracy on this task (fragile, sometimes 0/3 on A seeds).

### 3.3 Worst-seed variance (headline)
- Range of identical-config runs: `A:ce_only` 0.839–0.999 (range 0.160; D3 0.516–0.996); `A:oprd_aa` 0.810–0.999 (range 0.189); teacher D3 0.648–0.839.
- Worst individual run overall: `A:oprd_aa` seed 1 = **0.810**; then `B:simopd` seed 2 = 0.810, seed 1 = 0.816, `A:output_kl` seed 1 = 0.827.
- Most method-vs-CE deltas (|Δ| ≤ 0.015) are well inside one seed's spread (σ ≈ 0.07–0.09); only `A:ce_only_flops` (+0.083, 3/3), `B:oprd_aa` vs B:CE (+0.051, 3/3), `A:output_kl` (−0.042, 0/3), and `B:simopd` (−0.077, 1/3) exceed noise in the sense of sign consistency across all seeds.

---

## 4. Verdicts

- **OPRD-Bridge (frozen rank-8 hidden projector)**: *Weak positive at best.* Same-step gain vs CE is null on average in Regime A (−0.010 aa, −0.006 rand), but activation-aware OPRD gives a consistent gain in the scrambled-vocab Regime B (+0.051, 3/3 seeds, worst seed still +0.011) where output KL is unusable, and beats random init in the rank-sweep (+0.040 at r=8, +0.023 at r=48). At matched FLOPs it is far behind simply training CE longer. Rank r=2→48 barely changes anything.
- **SimOPD (relational similarity matching)**: *No accuracy benefit.* It is the strongest relational/CKA aligner (+0.09 CKA, sim-corr 0.91 vs 0.81) and works across tokenizers/widths by construction, but it inflates student eRank (+3.3) and slightly *reduces* accuracy (A −0.015, B −0.077; worst seed 0.810). Good diagnostic tool, not a performance method here.
- **output_KL (shared vocab)**: *Aligns, doesn't help.* Highest CKA gain per cost (+0.075) but accuracy −0.042 with 0/3 wins; at matched FLOPs strictly dominated by CE.
- **RED `eRank` hypothesis (eRank drop tracks multi-step collapse)**: *Not reproduced.* Student eRank never collapses (15–24 out of 48), is insensitive to bridge rank (18.6–19.0 for target eRank 2→22), and higher eRank is associated with *lower* accuracy at final step (r = −0.77) while unseen-depth collapse happens with eRank *rising* (depth-wise r = −0.80). Compression (lower eRank) accompanies successful learning here.
- **Platonic convergence (CKA)**: *Holds along training, not across methods.* Within-run CKA–accuracy r = 0.94; across final models r = −0.10.
- **Matched-FLOPs verdict**: in this CPU/₩0 regime the simple baseline (`CE_only` at 1495 steps = 2.30× steps) wins outright (1.000 vs ≤0.917 mean). The cross-architecture distillation recipes as implemented are **not** FLOP-efficient at this scale.

---

## 5. Honest limits & what would change the conclusion
- Tiny synthetic task (mod-5 ± chains), ≤13 tokens, tiny models (0.45M/0.12M params), 3 seeds. All accuracy differences except the matched-FLOPs baseline and B:oprd_aa are within seed noise.
- Teacher itself is weak on the hardest taught depth (D3 0.648–0.839 across seeds) and at chance on unseen depth → distillation ceiling is low; OOD is only measurable as near-chance length failure.
- Regime B is statistically isomorphic to A (no true separate tokenizer); its A/B differences are confounded with data-stream/embedding seed (see §3.1).
- Activation-aware bridge = top-r PCA subspaces of teacher and student-init activations, RMS-calibrated; with a randomly initialized student there is no linear cross-covariance to learn, so it differs from random only in subspace selection (sign/score alignment not available). A trained warm-up before fitting the bridge could change this.
- No student weights were saved, so a held-out-combination re-evaluation of D1–D3 (only ~0.3% of D3 rows are unseen anyway) was not possible; finite-support overlap is reported instead.
- Wall-clock/step numbers are noisy (shared host, 1 thread); rely on analytic FLOPs.
- Training memory: peak RSS 359–426 MB per process (dominated by the torch runtime; teacher 1.80 MB + student 0.46 MB in fp32); no GPU, no disk checkpoints of students.
- "Avg response/loop steps": every question is answered in **1 forward pass** (no autoregressive decoding); the student's recurrent CFDN blocks execute **T loop steps per forward** = 5/7/9 for D1-3 (mean 7.0 in training; in-dist eval mean 7.0; OOD D4/D5 = 11/13) → 2 CFDN blocks × 7 = **14 recurrent cell updates per training forward**.

---

## 6. Artifacts & reproduction

```
<r36 lab folder>/
  common.py task36.py models36.py methods36.py r36.py analyze36.py
  pilots/proto*.py pilots/rank_sweep.py
  tests/test_core.py                       # 15/15 PASS (results/test_core_results.json)
  results/R36_2027-01-01.md                # this report
  results/r36_summary_2027-01-01.json      # all tables, deltas, diagnostics
  results/runs/seed{0,1,2}.json            # per-seed full results (11 runs each)
  results/runs/seed{0,1,2}_teacher.pt, seed{0,1,2}_bridges.pt
  results/runs/seed0_ranksweep.json
```
Reproduce: `python3 r36.py --stage teacher --seed S` (≈46–50 s) → `python3 r36.py --stage students --seed S --methods "<keys>"` (each run 28–90 s at 1 thread) → `python3 analyze36.py` → `python3 tests/test_core.py` (15/15 PASS).
