# R35 — Deep-Loop Contraction (`Parcae`) + `DUME` Closed-Form Expert Add/Remove + `Gibbs 1/E²` Attractor Weighting

- **Date**: 2027-01-01 · **Cost**: ₩0 · **Compute**: local CPU only (4 vCPU, torch 2.16.0+cpu, 1 thread/worker, 3 workers)
- **Wall time**: ~131 s total for all 9 headline runs + pilots (run_all p2,p3,p1_main 70.5 s; p1_hard 61.0 s)
- **Folder**: isolated lab folder for this round · **No external repo edits, no public weights, no PII, no network**
- Sources: `arXiv:2604.11791` / `2604.15259v3` (input re-injection + sandwich norm), `arXiv:2604.12946` (Parcae negative-diagonal contraction `Ā = exp(Δ·Diag(-exp(log_A)))`, `ρ(Ā)<1`), `arXiv:2603.29765v2` (DUME closed-form ridge expert merging), `arXiv:2606.24543` (Gibbs `1/E²` attractor weighting).

---

## 0. Headline verdicts

| # | Item | Verdict | One-line evidence (3 seeds unless noted) |
|---|------|---------|------------------------------------------|
| P1-a | `vanilla_loop` (R32-style) | **collapses** | k=2→8: V16 `1.000 → 0.084±0.014` (chance 0.0625); V64 `0.980 → 0.032±0.009` (chance 0.0156); state norm explodes ×11–14, prediction collapses to a constant token (top-1 share 0.54–0.92 at V16). |
| P1-b | `reinject_sandwich` | **ADOPT-eligible (design rule)** | V16 k=8 `1.000` (0/1536 wrong); V64 k=8 `0.967±0.044` (worst 0.917, seed 0); over-iteration k=16/32 stays `0.955–1.000`; state norm constant `7.6–7.8`. |
| P1-c | `parcae_contract` (+ contraction gate) | **REJECT (extra complexity, no gain)** | V16 at ceiling `1.000` (= sandwich); V64 k=8 `0.810±0.100` (worst 0.708) — **worse than sandwich on all 3 seeds**; `ρ(Ā)=0.695±0.023 < 1` verified, but stability already comes from sandwich norm. |
| P1-d | `parcae_adaptive` (k~U{1..4}) | **CONDITIONAL** | V16 `1.000`; V64 k=8 `0.924±0.019` < sandwich `0.967±0.044`; no seed broke at k=8. Depth randomization gave no extrapolation benefit over plain k=2 training + sandwich norm. |
| P2-a | `DUME` add C / remove B with **quad360** ridge gate | **ADOPT-eligible (conditional on router features)** | add C: forgetting A `0.0002`, B `0.0005`; remove B: A `1.000`, C `1.000` (Δ vs ABC `0.000`); matches oracle individual experts (`1.000/1.000/1.000`) and matched-FLOPs dense (`1.000/0.999/1.000`); **no retraining** (gates unchanged). |
| P2-b | `DUME` with **linear60** (raw one-hot) ridge gate | **CONDITIONAL / router gap confirmed** | routing acc overall `0.701±0.013`; task C routing `0.106` → ABC C `0.751` vs oracle `1.000` (**gap 0.249**); removing B lifts C `0.751→0.916`. |
| P2-c | `naive_avg_merge` | baseline (worse) | A `0.996`, B `0.986`, C `0.890` (C −11 pt vs DUME). |
| P3-a | `Gibbs 1/E²` on 3-digit addition (K=12, T=1.0) | **REJECT as a claimed win (toy scale)** | greedy `0.816`, uniform `0.803`, gibbs-NLL `0.816`, gibbs-entropy `0.794`; oracle best-of-12 `0.973` unused headroom. `1/E²` only recovers the damage uniform vote suffers from sampling noise; `gibbs−greedy = 0.000±0.020`. |
| P3-b | Negative control (overconfident wrong lookup) | **confirms failure mode** | on corrupted keys: uniform `0.409` → gibbs-NLL `0.370` (**−3.9 pt, hurts in all 3 seeds**: −2.4/−7.4/−1.9). Entropy-energy did not hurt (+3.5 pt). |

---

## 1. Part 1 — Deep-Loop Depth Extrapolation (`k=2` train → `k=1..8` eval)

**Task (non-memorizable, randomized per batch).** "Absorbing pointer chase" on a fresh random acyclic functional graph per example: `V` state tokens; random topological order with a spine `L~U{4..13}` giving depths `0..L-1`, remaining tokens attach to an earlier token or become roots (p=0.12). Prompt = `V` (key, value=f(key)) slots (random key order) + query `q`; answer after `k` loops = `f^k(q)`. No graph repeats across samples; chance = `1/V`.

**Model (same for all variants, weight-tied loop, d=64, hidden=128, ~41–62k params).** Latent state `s`; per step: key-match attention over the V memory slots with `Wq(s)` → weighted value read → MLP update.
- (a) `vanilla_loop`: `s ← s + MLP([s, read])` (no norm, no re-injection).
- (b) `reinject_sandwich`: pre-RMSNorm + post-RMSNorm, `s ← Norm(s + MLP([Norm(s), read, x0]))` (x0 = query embedding re-injected every step).
- (c) `parcae_contract`: (b) + `s ← Norm(Ā⊙s + (1−Ā)⊙upd)`, `Ā = exp(−softplus(dt)·exp(log_A))`, `ρ(Ā) = max Ā < 1` guaranteed.
- (d) `parcae_adaptive`: (c) architecture, trained with `k ~ U{1,2,3,4}` (label `f^k(q)`), eval k=1..8.
Training: 16384 random (world, query) pairs, Adam lr 2e-3 cosine, batch 256. Evaluation: fresh worlds, 1024 queries of **exact depth = k** per `k`.

### 1.1 Regime A — V=16, 700 steps (saturating regime; primary)

| Variant | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 | worst-seed k=8 |
|---|---|---|---|---|---|---|---|---|---|
| vanilla_loop | 1.000 | 1.000 | 1.000 | 0.949±0.055 | 0.704±0.175 | 0.346±0.136 | 0.132±0.034 | **0.084±0.014** | 0.072 (s0) |
| reinject_sandwich | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | **1.000±0.000** | 1.000 |
| parcae_contract | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | **1.000±0.000** | 1.000 |
| parcae_adaptive | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | **1.000±0.000** | 1.000 |

`V=16`, chance = 0.0625. Note the **ceiling plateau**: at this regime variants (b)(c)(d) saturate at 1.000 for all k≤8 — the task cannot separate them.

**Over-iteration / fixed-point stability** (queries of depth 4 or 8, looped far past the answer; absorbing root ⇒ correct answer stays the root):

| Variant | d4,k4 | d4,k8 | d4,k16 | d4,k32 | d8,k8 | d8,k16 | d8,k32 |
|---|---|---|---|---|---|---|---|
| vanilla_loop | 0.947 | 0.117 | 0.058 | 0.058 | 0.081 | 0.066 | 0.066 |
| reinject_sandwich | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| parcae_contract | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| parcae_adaptive | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

### 1.2 Regime B — V=64, 600 steps (non-saturated, harder; primary differentiator)

| Variant | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 | worst-seed k=8 |
|---|---|---|---|---|---|---|---|---|---|
| vanilla_loop | 0.995 | 0.980±0.018 | 0.956±0.036 | 0.743±0.105 | 0.394±0.128 | 0.118±0.044 | 0.049±0.007 | **0.032±0.009** | 0.022 (s2) |
| reinject_sandwich | 1.000 | 0.992±0.011 | 0.986±0.016 | 0.979±0.029 | 0.981±0.024 | 0.975±0.032 | 0.967±0.036 | **0.967±0.044** | 0.917 (s0) |
| parcae_contract | 0.994 | 0.959±0.016 | 0.925±0.037 | 0.898±0.050 | 0.850±0.080 | 0.848±0.081 | 0.793±0.104 | **0.810±0.100** | 0.708 (s2) |
| parcae_adaptive | 1.000 | 0.986±0.003 | 0.965±0.016 | 0.962±0.006 | 0.951±0.008 | 0.934±0.008 | 0.913±0.018 | **0.924±0.019** | 0.901 (s2) |

`V=64`, chance = 0.0156. Over-iteration at V64 (mean): sandwich d4,k32 `0.971` / d8,k32 `0.955`; adaptive `0.934`/`0.905`; contract `0.902`/`0.810`; vanilla `0.011`/`0.014`.

**Diagnostics (V=64 / V=16):**
- **State norm at k=8 trace** — vanilla explodes `14.1→202.0` (V64) / `21.2→242.8` (V16); sandwich/contract/adaptive stay flat `7.5–7.8` (RMSNorm).
- **Step-wise decode accuracy at k=8** (does the state after step t decode to `f^t(q)`?): vanilla `[0.993,0.973,0.943,0.699,0.351,0.134,0.042,0.032]` = errors compound from step 4; sandwich `[1.0,0.994,0.991,0.984,0.976,0.971,0.966,0.967]` (V64).
- **`ρ(Ā)` at convergence**: contract `0.695±0.020` (V64), `0.709±0.004` (V16); adaptive `0.695±0.011` / `0.732±0.006`; `Ā` mean `0.62–0.67` — bound holds.
- **Vanilla failure is a collapse to a constant token**: at V16 k=8 vanilla's top-1 prediction share is `0.918 / 0.877 / 0.541` (seeds 0/1/2) vs target top-1 share `0.08–0.10`; sandwich's prediction share equals the target share (`0.096`, `0.041`) — no constant-prediction shortcut. Vanilla error pattern at k=8 (seed 0, 465/512 wrong): predictions spread over chain steps (`step0:30, step1:33, step2:42, step3:35, step4:30, step5:24, step6:45, step7:25, step8:0, root:23`) — i.e. it outputs some intermediate chain token, never the right one.
- **Shuffled-value control (leakage audit)**: replace the value column by an independent random permutation of values. The exact oracle iteration on the shuffled table agrees with the original target at rate `0.168` (V16) / `0.065` (V64); the sandwich models score `0.175` / `0.065` — i.e. the model performs **exact iteration on whatever table it is given** (no memorized mapping or label leak). Vanilla 0.085/0.020 (near its collapse).

---

## 2. Part 2 — `DUME` training-free closed-form ridge expert merging

**Setup.** Shared 10-class output, input = 6 one-hot tokens (vocab 10 → 60-d). Three domains, **disjoint input supports** (verified in `tests/test_core.py`):
- **A arithmetic**: tokens ∈ {5..9}; `label = (t0+t1) mod 10`
- **B lookup/composition**: tokens ∈ {0..4}; `label = (P[Q[t0]] + P2[Q2[t1]]) mod 10` (fixed random permutations `P,Q,P2,Q2`)
- **C sequence pattern**: tokens `t_i = (a + i·d) mod 10`, `d∈1..9`; `label = d` (progressions that would fall into A/B input space are rejected)

Each expert is a 60→64→10 MLP (4,554 params), trained **independently** (800-step-equivalent: 500 steps, batch 128, lr 2e-3 cosine; ~1 s each). No joint retraining anywhere. Router = per-expert closed-form ridge gate over features `F(x)`:
`A_l = Σ FᵀF + λI`, `b_l = Σ FᵀY_l` (one-hot), `W_l = A_l⁻¹ b_l`; score `s_l(x) = max_c (F(x)W_l)_c`; gate `g = softmax(s/τ)`; output `p = Σ_l g_l p_l`.
Feature tiers: **linear60** = raw one-hot (60-d); **quad360** = one-hot + 3 token-pair blocks (t0,t1),(t1,t2),(t0,t2) (360-d). λ chosen per run from {0.01,0.1,1,10} by gate label accuracy on a validation split (quad: λ=0.01; linear: λ=10/10/0.01 across seeds). τ chosen from {0.02,0.05,0.1,0.2,0.5} on a validation mixture (quad τ=0.02; linear τ=0.5).

### 2.1 Results (mean over 3 seeds; test 2048/task)

| Method | Task A | Task B | Task C |
|---|---|---|---|
| individual expert (= oracle router / oracle individual) | 1.000 | 1.000 | 1.000 |
| **DUME quad360 — ABC (after add C)** | **1.000** | **1.000** | **1.000** |
| DUME quad360 — hard gate (τ→0) | 1.000 | 1.000 | 1.000 |
| DUME quad360 — AC (after remove B) | 1.000 | (0.090: B retired) | 1.000 |
| DUME quad360 — AB (before add C) | 1.000 | 1.000 | (0.154: C not yet added) |
| DUME linear60 — ABC | 1.000 | 1.000 | **0.751** |
| DUME linear60 — AC (after remove B) | 1.000 | (0.093) | 0.916 |
| naive_avg_merge (uniform, 3 experts) | 0.996 | 0.986 | 0.890 |
| dense_joint (matched FLOPs: 1 model × 1500 steps on A∪B∪C) | 1.000 | 0.999 | 1.000 |

**Dynamic add / remove (DUME quad360, per-seed):**
- **Add C dynamically**: forgetting on A = `0.0000 / 0.0000 / 0.0005` (seeds 0/1/2), on B = `0.0000 / 0.0015 / 0.0000`. Accuracy on C after add = `1.000` (vs expert C alone `1.000`).
- **Remove B dynamically**: A = `1.000 / 1.000 / 0.9995`, C = `1.000 / 1.000 / 1.000` — Δ vs ABC = `0.000` (clean recovery, no residue). (Once B is removed, B accuracy collapses to `0.079–0.108` as expected — the retired expert is really gone.)
- **Router oracle vs learned feature routing gap** (oracle individual − learned DUME ABC):
  - quad360: A `0.000`, B `0.001`, C `0.000`; routing accuracy `1.000/1.000/1.000` (overall 1.000).
  - linear60: A `0.000`, B `0.000`, C **`0.249`** (per-seed 0.236 / 0.255 / 0.256); routing accuracy A `0.997`, B `1.000`, C **`0.106`** (overall `0.701±0.013`); gate label acc `0.601/0.562/0.328`.
  - Removing B *improves* linear60 C from `0.751 → 0.916` (Δ `+0.165`): the mis-gated B expert was diluting C.

**Diagnosis of the router gap.** The linear ridge gate cannot fit the mod-10 labels (label acc 0.33 on C vs 1.000 with quad features), so its confidence scores are uninformative on C and C inputs get routed mostly to A/B (gate selects C on only 7–15% of C inputs). With quad360 the ridge gate itself predicts all three task labels perfectly (gate label acc 1.000) — the routes are then unambiguous because the domains have disjoint token supports. So DUME's zero-forgetting result here is **conditional on the router features being strong enough to solve the domain-routing problem**; when they are not, the "oracle − learned" gap is ~25 pt.

---

## 3. Part 3 — `Gibbs 1/E²` Attractor Retrieval (`K=12` trajectories)

**Positive setting.** Tiny causal Transformer (2 layers, d=64, 4 heads, 150k-ish params) trained to add two 3-digit numbers (`"abc+def=" → 4-digit answer`, digit tokens only), 1000 steps, batch 128, lr 2e-3 cosine; loss on answer tokens. Test = 256 fresh additions; `K=12` trajectories sampled at temperature `T` from the model's own softmax; trajectory energy `E = Σ_t −log p(y_t)` (also a secondary energy = mean per-token predictive entropy). Voting over the full answer string. `ε=1e-3`.

### 3.1 Positive setting (3 seeds, mean [per-seed])

| Decoding | T=1.0 acc | T=0.8 acc |
|---|---|---|
| greedy | 0.816 [0.945, 0.863, 0.641] | 0.816 |
| uniform_majority (self-consistency) | 0.803 [0.953, 0.875, 0.582] | 0.826 |
| **gibbs 1/E² (trajectory NLL)** | **0.816** [0.953, 0.867, 0.629] | **0.827** |
| gibbs 1/E² (mean entropy energy) | 0.794 [0.949, 0.879, 0.555] | 0.827 |
| oracle_any_correct_of_K (best-of-12 ceiling) | 0.973 [1.000, 0.996, 0.922] | 0.969 |
| frac correct trajectories | 0.670 | 0.724 |
| mean NLL correct traj / wrong traj | **0.391 / 2.104** | 0.381 / 1.595 |

- Paired deltas (T=1.0): `gibbs−uniform = +0.013±0.030` [0.000, −0.008, +0.047]; `gibbs−greedy = 0.000±0.020` [+0.008, +0.004, −0.012]; `uniform−greedy = −0.013±0.036`.
- The **premise holds** (correct trajectories are much lower energy: 0.39 vs 2.10 NLL) and best-of-12 headroom is large (0.973 vs 0.816), yet at K=12 neither uniform vote nor 1/E² weighting converts that headroom: sampling noise on confident digits splits the plurality vote (uniform < greedy on seed 2: 0.582 vs 0.641), and 1/E² only partly repairs it (seed 2: 0.629, still below greedy 0.641). At T=0.8 the sampling noise is lower so uniform ≈ greedy ≈ gibbs (+0.9–1.0 pt, all seeds positive but tiny).
- **Pilot / pre-registered 600-step protocol** (preserved in `results/runs/part3/part3_gibbs_seed*_steps600.json`): seeds 0/1 learned (`greedy 0.688/0.613`), seed 2 **failed to train** (`greedy 0.012`, a training collapse at lr=2e-3). On seed 0 gibbs did beat both (`0.711 vs greedy 0.688 vs uniform 0.648`). Because 1/3 seeds collapsed, the headline protocol was raised to 1000 steps (same lr, all seeds learn). Reported as a counterexample, not hidden.

### 3.2 Honest negative control — overconfident hallucination lookup

Same TinyLM, 400 fixed keys (4 random digits each) `key='→ label'`; 40% of keys are **corrupted**: the training label is the WRONG label 55% of the time (`p_wrong=0.55`) and the true label 45%; eval compares against the true label, K=12 at T=1.0.

| Subset | greedy | uniform | gibbs 1/E² (NLL) | gibbs 1/E² (entropy) | oracle best-of-12 | mean p(true) / p(greedy) |
|---|---|---|---|---|---|---|
| clean keys (n=237) | 0.969 | 0.968 | 0.969 | 0.969 | 1.000 | 0.928 / 0.937 |
| **corrupted keys (n=163)** | **0.342** | **0.409** | **0.370** | 0.444 | 0.963 | 0.388 / 0.597 |
| all (n=400) | 0.713 | 0.740 | 0.725 | 0.755 | 0.985 | 0.708 / 0.798 |

- On corrupted keys **`gibbs−uniform = −0.039±0.030`** (per-seed −0.024 / −0.074 / −0.018) — **1/E² weighting hurts in all 3 seeds** when the wrong trajectories are the low-NLL ("overconfident") ones; `uniform−greedy = +0.068` (uniform vote partly rescues the confident-wrong bias, 1/E² gives part of that back). The effect is modest at 163 keys/seed but directional and consistent.
- Interesting nuance: the **entropy energy** did NOT hurt (`gibbs_ent−uniform = +0.035` on corrupted keys, `+0.015` on all) — entropy weighting is much less fooled by overconfident wrong answers than trajectory NLL.
- On clean keys all methods are identical (0.97) — no cost.

---

## 4. Radical Self-Doubt Audit (mandatory)

### 4.1 Claimed win W1 — "reinject_sandwich fixes deep-loop extrapolation" (ADOPT-eligible)

1. **Shortcut / leakage audit.**
   - Graph and mapping are fresh random **per batch** (no memorizable graph); target `f^k(q)` is a deterministic function of the prompt only; chance = `1/V` (0.0625 / 0.0156).
   - **Shuffled-value control**: replacing the value column by an independent random permutation gives an exact-iteration oracle agreement of 0.168 (V16) / 0.065 (V64) with the original target; the sandwich model scores 0.175 / 0.065 — identical to the shuffled oracle, i.e. the model literally iterates the table it is given (no lookup/label leak, no memorized answer).
   - **Prediction distribution**: sandwich `pred_top1_share` = `0.041–0.057` equals the target share (`0.041–0.057`) — no constant-output shortcut. Vanilla's `0.54–0.92` top-1 share reveals its k=8 failure is a collapse to a constant token, not a subtle accuracy drop.
   - **Step-wise decode check**: at k=8, sandwich decodes `f^t(q)` correctly at every intermediate step t=1..8 (0.966–1.000), so the accuracy is produced by genuine step-by-step iteration.
2. **Matched-steps / matched-FLOPs simple-baseline ablation.**
   - `vanilla_loop` = same data, batch, optimizer, steps, loop count, same MLP/attention trunk; only norms/re-injection differ. Parameter counts are **not exactly matched**: vanilla 41,360 vs sandwich 49,552 (V16, +19.8%); vanilla 53,696 vs sandwich 61,888 (V64, +15.3%) — the difference is the two RMSNorms + extra input dim. We flag this: the comparison is matched-steps, **not** parameter-matched; however vanilla is already perfect at k≤3 with its smaller budget (capacity is not the bottleneck), and its failure at k≥4 is a dynamical instability (norm blow-up ×11–14), not undertraining. Additional simple baselines: chance 6.25%/1.56%, constant-predictor, and "static f²(q) predictor" (0% at k≥3 by construction since depth=k ⇒ f^k(q)≠f²(q)).
   - The 600-step V16 pilot showed `reinject_sandwich` also converges *faster* than `parcae_contract` (200-step pilot: sandwich k2=1.000, contract k2=0.945) — extra gate slows optimization.
3. **Worst seed / counterexamples.**
   - V16: 0 wrong / 1536 queries at k=8 across 3 seeds.
   - V64 worst seed = seed 0: 38/512 wrong at k=8 (0.917); errors are intermediate-step collisions (`step3:3, step5:4, step7:8`) — the model outputs an intermediate chain token when uncertain, never step 8; 13 of 38 were roots. Over-iteration worst is d8,k32 = 0.955 (mild decay, no collapse).
   - Vanilla worst seed: k4 falls to 0.886 (V16 seed 2) / 0.643 (V64 seed 2); at V64 k6 = 0.072 — collapse begins around k=4–5.

### 4.2 Claimed win W2 — "Parcae contraction gate adds stability" (**NOT supported**)

1. **Shortcut audit**: `ρ(Ā)=0.695±0.020` (V64) / `0.709±0.004` (V16) < 1, formula verified exactly in `test_parcae_contraction_rho_bound` (including extreme `dt, log_A`). No leakage issue (identical data/controls as W1: shuffled-value 0.065/0.175, prediction share uniform).
2. **Matched ablation**: against `reinject_sandwich` (b) with the *same* trunk, +128 gate params, same steps: V16 both 1.000 (ceiling — no room to show anything); **V64 every seed is worse for contract** (k8 0.908 vs 0.917; 0.812 vs 1.000; 0.708 vs 0.984; mean 0.810 vs 0.967). Over-iteration d4,k32: 0.902 vs 0.971. The contraction gate costs optimization speed and buys nothing over RMSNorm-bounded states at k≤32.
3. **Worst seed / counterexample**: V64 seed 2 contract k8 = 0.708 vs sandwich 0.984 — the *best* counterexample is the whole point: sandwich norm alone gives the stability; the gate is redundant here.

### 4.3 Claimed win W3 — "DUME closed-form ridge add/remove has zero forgetting" (ADOPT-eligible, conditional)

1. **Shortcut / leakage audit.**
   - Domains have disjoint input supports by construction (A tokens ≥5, B ≤4, C mixed progressions; test-enforced). So routing is separable in feature space — this is a **favorable** router setting and should not be read as "routing is easy in general". Within a domain the label is a genuine function of the input (no task-id input; the model/gate only sees x).
   - **Circularity check**: with quad360 the ridge gate *itself* predicts every task's label perfectly (gate label acc 1.000) — so the "gate confidence" is just a second (linear) classifier solving the same task as the expert. The ridge gate's success is therefore not only "routing" but also "the gate is a full linear predictor". With linear60 the gate is a weak classifier and routing collapses on C (acc 0.106). This is the honest boundary of the claim.
   - Features are hand-engineered quadratic token-pair blocks (3 of the 15 possible pairs) — we do not claim this is a generic router; we report both tiers.
2. **Matched-FLOPs / simple baselines.**
   - `dense_joint` trained on the union with 3× steps (matched total FLOPs) reaches 1.000/0.999/1.000 — **no accuracy advantage for DUME**; its benefit is purely "no retraining" (add/remove are algebraic: gates A,B unchanged bit-for-bit when C is added).
   - `naive_avg_merge` 0.996/0.986/0.890 — DUME beats it by up to +11 pt on C; but individual experts are already 1.000, and oracle_router = individual (0 gap for quad360, 25 pt gap for linear60).
   - No "104% of dense" effect observed: all methods sit at the task ceiling (ceiling confound).
3. **Worst seed / counterexamples.**
   - Worst forgetting: seed 1, task B, 0.0015 (3/2048 examples) when adding C — effectively zero but not exactly zero (softmax renormalization changes the mixture weights slightly: mean gate on A drops from 1.000 to 0.966 when C carries 0.034 average gate mass).
   - Worst router gap: linear60 seed 1, C = 0.255 gap (ABC 0.745 vs 1.000); hard-gate C accuracy 0.199–0.291 (worse than soft gate because probabilities are wrong on C).

### 4.4 Claimed win W4 — "Gibbs 1/E² beats majority vote" (**NOT supported at this scale; honest negative**)

1. **Shortcut / leakage audit.**
   - Test additions are fresh random pairs, evaluation is exact-string match; no oracle verifier is used in any method (the only oracle number is the best-of-12 ceiling, clearly labelled).
   - Energy separation is real (correct 0.391 vs wrong 2.104 mean NLL) — the method's premise is satisfied, yet the win does not materialize; this is a *negative* result, not a leak.
   - Negative control is a genuine trained model, not synthetic probabilities: overconfident wrong labels (mean p(greedy)=0.597 vs p(true)=0.388 on corrupted keys) — 1/E² downweights the rarer, higher-NLL correct samples and loses to uniform vote in 3/3 seeds.
2. **Matched-K / matched-model ablation.** All methods use the exact same model, same 256 test items, same K=12 sampled trajectories (paired comparison). greedy uses 1 trajectory (matched-ish). T=0.8 secondary check reported: deltas shrink to ~+0.1–1.0 pt, still no reliable gain over greedy.
3. **Worst seed / counterexamples.**
   - Positive setting seed 2 (hardest, greedy 0.641): uniform 0.582 (−5.9 pt vs greedy), gibbs-NLL 0.629 (−1.2 pt) — both voting rules lose to greedy on the seed with most errors.
   - Seed 0/1 (600-step pilot / 1000-step): gains are ≤ +0.8 pt.
   - Pilot 600-step seed 2: training collapse (greedy 0.012) — reported.
   - Negative control: gibbs-NLL −3.9 pt vs uniform on corrupted keys (worst seed −7.4 pt).

---

## 5. Verdicts

| Item | Verdict | Condition / reason |
|---|---|---|
| Input re-injection `x0` + pre/post RMSNorm in weight-tied deep loops | **ADOPT-eligible** | Turns k=8 accuracy from chance (0.084/0.032) to 1.000/0.967; stability holds to k=32 (0.955–1.000); costs ~2 norms + 1 input concat. Use as default deep-loop recipe (kernels / Kerna arch lab). |
| Parcae negative-diagonal contraction gate (`Ā=exp(Δ·Diag(−exp(log_A)))`) | **REJECT (for now, at ≤32 loops)** | ρ<1 holds by construction but adds 128 params and slows convergence; strictly worse than sandwich norm at V64 (0.810 vs 0.967 at k=8, all 3 seeds). Re-test only in a regime where state norm is unbounded without norm layers (e.g. norm-free loops, k≥100) — our sandwich norm makes it redundant. |
| Adaptive depth training `k~U{1..4}` | **CONDITIONAL** | Safe (0.924 at k=8, no break) but no gain over plain k=2 sandwich (0.967). Worth trying only if multi-depth supervision is free. |
| DUME closed-form ridge add/remove (quad360 gate) | **ADOPT-eligible (conditional)** | Exact zero-forgetting (≤0.15 pt), clean removal recovery, no retraining, matches oracle & dense. Condition: router features must solve domain separation (linear60 gap = 0.249 on C). |
| DUME with plain linear gate | **CONDITIONAL** | Works on A/B but fails to route C (routing 0.106; ABC 0.751). Needs a gate whose confidence is calibrated per domain. |
| Gibbs `1/E²` trajectory-NLL weighting | **REJECT (toy scale) / CONDITIONAL** | Equal to greedy (0.000±0.020), +1.3 pt over uniform at T=1.0 (not significant, worst seed −0.8), and harms on the overconfident-wrong control (−3.9 pt, 3/3 seeds). Entropy-energy variant avoids the negative control harm (+3.5 pt) and behaves like uniform vote — worth a follow-up only as entropy weighting, not NLL `1/E²`. |
| `naive_avg_merge` | baseline | Beaten by DUME by up to 11 pt (C). |

---

## 6. Limitations

- Tiny synthetic tasks on CPU; 3 seeds; single architecture family; ~130 s wall total.
- Part 1 V16 is at ceiling for (b)(c)(d); only V64 discriminates, and V64 at 600 steps is itself under-trained (k2 0.96–0.99) — longer training would compress differences.
- Part 1 sandwich has +15–20% more parameters than vanilla (not param-matched); matched-steps only.
- Part 2: task ceiling (individual experts 1.000) prevents testing the "104% of dense" claim; domains are separable by construction, a favorable setting for routing; quadratic features are engineered; λ/τ tuned on small validation splits per seed.
- Part 3: K=12, one temperature family, 3-digit addition only (4-digit did not learn at this budget: greedy 0.008 at 800 steps); negative control uses 163 corrupted keys/seed → ±4 pt noise (but sign consistent in 3/3 seeds).
- `parcae_contract` was tested only as the brief specified (sandwich + gate); the gate's behavior in norm-free / very deep (k≥100) loops remains untested.

---

## 7. Reproduction

```bash
cd <R35 lab folder>
python3 run_all.py p2,p3,p1_main   # ~70 s wall (3 workers): Part2, Part3 (3 seeds each), Part1 V16
python3 run_all.py p1_hard         # ~61 s wall: Part1 V64 (3 seeds)
python3 build_summary.py           # -> results/r35_summary_2027-01-01.json
python3 tests/test_core.py         # 11/11 PASS (100%)
# optional: reproduce the 600-step Part3 pilot (seed2 collapse counterexample)
python3 -c "import part3_gibbs as p3; [p3.main(s, add_L=3, add_steps=600) for s in (0,1,2)]"
```

## 8. Artifacts

- `results/R35_2027-01-01.md` (this report)
- `results/r35_summary_2027-01-01.json` (all aggregates, per-seed values, worst seeds)
- `results/runs/part1/part1_V16_*_seed{0,1,2}.json`, `part1_V64_*_seed{0,1,2}.json` (24 files)
- `results/runs/part2/part2_dume_seed{0,1,2}.json`
- `results/runs/part3/part3_gibbs_seed{0,1,2}.json` (+ `*_steps600.json` pilot)
- `results/runs/run_all_timings_*.json`
- Code: `common.py`, `part1_deeploop.py`, `part2_dume.py`, `part3_gibbs.py`, `run_all.py`, `build_summary.py`, `tests/test_core.py`
- Lesson appended to the project lessons log (domain `r35-frontier`, verdicts + audit).
