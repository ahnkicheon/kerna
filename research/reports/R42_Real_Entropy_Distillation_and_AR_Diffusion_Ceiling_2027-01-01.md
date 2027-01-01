# R42 — Real-Entropy Distillation Crossover (N\*) · AR vs AR + 2-step Diffusion Refinement Head

**Date**: 2027-01-01 (Asia/Seoul) · **Lab**: isolated per-round lab folder (this repository holds the report only) · **Cost**: ₩0, local CPU only
(4 cores, 1 thread/process; no network, no external repo edits, no PII, no weight push — the 3 teacher
checkpoints in `results/runs/` are 0.4 MB local-only files, never committed/published)
**Runtime** (3 seeds in parallel): teacher 3×61 s · Part 1 3×~150 s · extended N=50,000 3×~35 s · Part 2 3×~42 s
· oracle ~8 s · analysis+gate ~15 s.
**Tooling**: `torch 2.16.0+cpu`, `numpy 2.5.4`; gate = **`kerna-harness v1.5.0` `matched-flops` CLI** (exact
invocation and verdict in §5).

---

## 0. TL;DR — verdicts (honest)

| item | verdict | evidence |
|---|---|---|
| **P1 task carries real dark knowledge** | **ADOPT** | Exact Bayes conditional entropy **0.923 nats** (target band 0.5–1.2). Teacher (102,538 params = **3.84×** student 26,698) entropy **0.922 nats**, **KL(one-hot(y)‖teacher) = 0.921 nats**, **KL(teacher‖Bayes) = 0.0017 nats**, 0 % of positions with max-prob > 0.99 (R39's deterministic teacher: 0.007–0.017 nats, 96–98 % > 0.99). |
| **P1 crossover N\* exists?** | **YES — N\* ≈ 50,000 sequences** | Best KD (`output_KL T=2`) beats matched-FLOPs `CE_only` at **N = 500 / 1,500 / 5,000 / 15,000**: Δ_online = **+0.975 / +0.142 / +0.0085 / +0.0011** nats (3/3 seeds each; amortized-cache matched: +0.265 / +0.0234 / +0.0042 / +0.0016). At extended **N = 50,000** the matched-FLOPs CE reaches parity (Δ = +0.00002 amort / −0.00005 online, below the 1e-3 threshold) and at **unlimited** it wins (Δ = −0.00043). Monotone shrinking crossover. **R39 had no N\* at all.** |
| **P1 `output_KL` T=1 vs T=2** | **T=2 dominates** | T=2 < T=1 at every budget (N=500: 0.9382 vs 0.9500). T=1 misses the 1e-3 threshold only vs the online-matched baseline at N=15,000 (+0.00083). |
| **P2 `AR + 2-step diff refinement` quality** | **REJECT** | CE 1.0937±0.0140 [worst 1.1034] (confidence schedule) vs AR **0.9217±0.0002** [worst 0.9218] → **+0.172 nats worse**; best fixed schedule (0,2) still +0.101 nats (1.0227). 0/3 seeds win. |
| **P2 speed** | **ADOPT (speed only)** | Exact analytic inference: **98,300 vs 447,168 FLOPs/token** (cache-free; **4.55× fewer**), **12 vs 16 forward passes → 1.333× tokens/forward-pass**. (Against an AR with KV cache — 51,968 FLOPs/token — the hybrid is still 1.89× cheaper.) |
| **P2 root cause** | architectural, not capacity | Exact **Bayes-optimal 2-step block-factorization ceilings**: 1.0959 nats (conf), 1.0941 (0,1), **1.0149 (0,2)**, 1.0150 (0,3) vs **sequential Bayes 0.9193**. Trained hybrid is within **0.008 nats** of its restricted oracle (1.0227 vs 1.0149 at (0,2)). |
| **matched-FLOPs gate (kerna-harness v1.5.0 CLI)** | **ALLOW** | 25 claims, **17 win claims all eligible**, 0 block, 0 warn; the 8 non-wins are marked REJECT and are not gate-checked (§5). |

---

## 1. Task — ambiguous Markov-mixture (HMM) with an exact analytical Bayes ceiling

A `K=6`-state hidden Markov model over a `V=10`-token vocabulary, sequence length `L=16` (4 blocks × 4):

```
s_0 ~ Uniform(K);  x_0 ~ E[s_0];  s_t ~ T[s_{t-1}];  x_t ~ E[s_t]   (t = 1..15)
E[s,s] = 0.93, E[s,j] = 0.07/9   (emit_self = 0.93)
T[s,s] = 0.90, T[s,s'] = 0.10/5  (sticky = 0.90)
```

The Bayes-optimal next-token predictive `p(x_t | x_<t)` is computed **exactly** by the forward filter
(`task42.bayes_predictive`, float64; no learning). Because the data is drawn from the model,
`CE_bayes = E[−log p_Bayes(x_t | x_<t)] = E[H(p_Bayes(· | x_<t))]` exactly — verified on the eval set
(−0.0033 nats finite-sample gap) and by exhaustive enumeration of the 100 length-2 sequences
(`bayes_ce_L2 = bayes_entropy_L2 = 2.8350766314`, total mass 1.0). The filter is also verified against
brute-force summation over all `K^{t+1}` hidden paths (max abs error < 1e-10).

**Bayes ceiling on the fixed eval set** (4,096 sequences = 65,536 tokens):

| quantity | value |
|---|---|
| Bayes-optimal CE (nats/token) | **0.919346** |
| Bayes-optimal accuracy (argmax) | **0.763153** |
| Mean conditional entropy `E[H(p_Bayes)]` (nats) | **0.922694** (target band 0.5–1.2 ✔) |
| entropy at position 0 / first 4 / last 4 | 1.9177 (marginal, uniform over the 6 state tokens) / 1.1363 / 0.8512 |
| unigram CE (`ln 10`) | 2.3026 (dependence is worth 1.38 nats → a real sequence model is needed) |

**Splits.** eval (4,096), val (2,048) and every finite training budget `N ∈ {500, 1500, 5000, 15000}`
(+ extended `N = 50,000`) are **independent i.i.d. draws** of the HMM on separate RNG streams
(`SPLIT_SEED + STREAM_EVAL/VAL/TRAIN`, per-N and per-seed streams). Because this discrete distribution has
heavy atoms (e.g. the sticky run `{j}^16` has probability ≈ 1.1 %; collision probability
`Σ_x p(x)² = 7.83e-4` MC), independent draws **necessarily** share some identical token rows
(eval↔val: 190 distinct rows; eval↔train: 50 / 119 / 319 / 530 / 715 rows for N = 500 / 1.5k / 5k / 15k / 50k,
i.e. 1.2 % / 2.9 % / 7.8 % / 12.9 % / 17.5 % of eval rows). This is a property of the distribution, not
leakage — the train stream never reads eval/val. The no-leakage audit is therefore statistical:
**the empirical distribution of every training set matches eval** (Bayes CE of train vs eval 0.9193:
N=500 0.9161, 1,500 0.9218, 5,000 0.9126, 15,000 0.9176, 50,000 0.9219 — all within ±0.008) and the
observed overlap is the small atom overlap expected from an independent draw.

> **Bug caught and fixed during the run (reported for honesty).** The first version of `make_train_set`
> de-duplicated token rows (carried over from R39's finite deterministic support). On a *stochastic* task that
> flattens the distribution away from the truth: the N=15,000 train set's Bayes CE became 1.038 instead of
> 0.919, i.e. training saw a biased, harder distribution. It was replaced by pure i.i.d. draws
> (`task42.make_train_set`) and **all Part-1 numbers reported here are from the fixed re-runs**
> (teachers/oracle/Part 2 never used the train sets and were unaffected). A unit test now guards this
> (`test_splits_no_leakage_and_distribution_match`, `test_splits_sizes_determinism_and_iid_draws`).

---

## 2. Models, training, and matched-FLOPs accounting

| model | architecture | params | vs student |
|---|---|---|---|
| Teacher (Part 1) | Pre-LN causal Transformer, d=64, 2 layers, 4 heads, MLP 4×, vocab 11 (10 tokens + BOS), pos 17 | **102,538** | **3.84×** |
| Student / AR baseline | same family, d=32, 2 layers, 4 heads | **26,698** | 1.00× |
| `AR_plus_DiffRefine` (Part 2) | trunk d=26, 2 layers, 2 heads + refinement head d_h=22, 1 layer (self-attn over 4 queries + cross-attn to trunk ctx + FFN), MASK token | **26,622** | **0.9972×** |

**Training** (no sweeps; values fixed from the prototypes): AdamW, wd 0.01, warmup 50, cosine to 0.1×lr.
Teacher: unlimited fresh stream, 2,000 steps, batch 128, lr 1e-3 (3 seeds, init seed = 1000+seed).
Student: 800 steps, batch 64 (1,024 tokens/step), lr 2.5e-3, init seed = 100·seed+7 (same init and same
paired batch stream for every method at a given (seed, budget); longer matched-FLOPs CE runs start from the
same generator so their first 800 steps equal the `CE_only` run). Unlimited budgets draw fresh i.i.d.
sequences every step via a reader shared across methods; for KD the teacher forward is paid **online**.
Finite-N KD uses the teacher logits cached once (amortized accounting) — both accountings are reported.

**Exact FLOPs** (2 FLOPs/MAC; forward linear+attention+Lm head over all 17 positions; training = 3× forward; batch 64):
student step = **176,726,016** FLOPs; 800 steps = **141.38 GFLOP**. Teacher forward = **3,512,064** FLOPs/sequence.

| N | teacher cache FLOPs | amortized ratio → matched CE steps | online ratio → matched CE steps |
|---|---|---|---|
| 500 | 1.756 GFLOP | 1.0124 → **810** | 2.2719 → **1,817** |
| 1,500 | 5.268 GFLOP | 1.0373 → **830** | 2.2719 → **1,817** |
| 5,000 | 17.56 GFLOP | 1.1242 → **899** | 2.2719 → **1,817** |
| 15,000 | 52.68 GFLOP | 1.3726 → **1,098** | 2.2719 → **1,817** |
| 50,000 (ext.) | 175.6 GFLOP | 2.2421 → **1,794** | 2.2719 → **1,817** |
| unlimited | — | — | 2.2719 → **1,817** |

`output_KL` loss = `CE + KL(softmax(teacher/T) ‖ softmax(student/T))·T²` on all 16 token positions (λ=1, T=1 or 2).
A "matched-FLOPs CE baseline" is `CE_only` trained for exactly the matched step count above (same data stream/order).

---

## 3. Part 1 — Real-entropy distillation crossover

### 3.1 Teacher quality & soft-label information (the dark knowledge)

Teacher per seed (eval set, 65,536 tokens):

| seed | eval CE | eval acc | teacher entropy (nats) | **KL(teacher‖Bayes)** | **KL(one-hot(y_true)‖teacher)** = CE | KL(teacher‖one-hot) | mean max prob | frac maxp>0.99 | H(T=2) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.92116 | 0.76311 | 0.9278 | **0.00173** | **0.9212** | −0.0067 | 0.7611 | **0.000** | 1.9234 |
| 1 | 0.92114 | 0.76199 | 0.9121 | **0.00170** | **0.9211** | +0.0091 | 0.7656 | **0.000** | 1.9174 |
| 2 | 0.92128 | 0.76193 | 0.9274 | **0.00160** | **0.9213** | −0.0061 | 0.7606 | **0.000** | 1.9244 |

`KL(teacher‖one-hot)` scatters around 0 (±0.007) because a calibrated near-Bayes teacher is already the
conditional distribution; the informative one-hot measure is `KL(one-hot(y_true)‖teacher) = −log p_T(y) =
CE_T = 0.921 nats` (vs 0.007–0.017 nats in R39). Soft labels the **students actually see** (training sets):

| N | mean entropy | mean max prob | frac > 0.99 | KL(one-hot‖teacher) | KL(teacher‖Bayes) | H(T=2) |
|---|---|---|---|---|---|---|
| 500 | 0.9222 | 0.7624 | 0.000 | 0.9225 | 0.00169 | 1.9216 |
| 1,500 | 0.9231 | 0.7621 | 0.000 | 0.9257 | 0.00168 | 1.9219 |
| 5,000 | 0.9223 | 0.7625 | 0.000 | 0.9213 | 0.00168 | 1.9217 |
| 15,000 | 0.9223 | 0.7625 | 0.000 | 0.9214 | 0.00167 | 1.9217 |
| 50,000 | 0.9225 | 0.7624 | 0.000 | 0.9234 | 0.00167 | 1.9218 |

### 3.2 Main grid — eval CE (nats/token), mean ± sd over seeds 0/1/2, `[worst]` = worst seed (max CE)

| method | N=500 | N=1,500 | N=5,000 | N=15,000 | N=50,000 (ext.) | unlimited |
|---|---|---|---|---|---|---|
| `CE_only` (800 steps) | 1.1983 ± 0.0107 [1.2048] | 0.9470 ± 0.0050 [0.9518] | 0.9275 ± 0.0006 [0.9281] | 0.9247 ± 0.0005 [0.9252] | 0.9237 ± 0.0005 [0.9240] | 0.9236 ± 0.0002 [0.9238] |
| `output_KL`, T=1 (800 steps) | 0.9500 ± 0.0019 [0.9520] | 0.9270 ± 0.0008 [0.9277] | 0.9238 ± 0.0002 [0.9240] | 0.9229 ± 0.0003 [0.9232] | 0.9226 ± 0.0004 [0.9229] | 0.9226 ± 0.0002 [0.9228] |
| `output_KL`, T=2 (800 steps) | **0.9382 ± 0.0004 [0.9386]** | **0.9252 ± 0.0003 [0.9255]** | **0.9232 ± 0.0002 [0.9234]** | **0.9226 ± 0.0003 [0.9229]** | 0.9223 ± 0.0002 [0.9226] | 0.9223 ± 0.0002 [0.9225] |
| `CE` matched-per-step | 1.2028 ± 0.0130 [1.2107] | 0.9487 ± 0.0054 [0.9542] | 0.9274 ± 0.0005 [0.9277] | 0.9242 ± 0.0001 [0.9243] | 0.9224 ± 0.0003 [0.9226] | — |
| `CE` matched-online (1,817 steps) | 1.9132 ± 0.0253 [1.9407] | 1.0673 ± 0.0291 [1.1008] | 0.9317 ± 0.0008 [0.9326] | 0.9237 ± 0.0003 [0.9239] | 0.9223 ± 0.0004 [0.9227] | **0.9219 ± 0.0002 [0.9222]** |
| *Bayes-oracle ceiling* | **0.9193** (acc 0.7632) | | | | | |

Accuracy (teacher-forced, argmax) behaves identically (e.g. N=500 CE_only 0.7104±0.0042 vs KD T=2
0.7556±0.0003; Bayes 0.7632). Note the CE_only student at N=500 is *below* Bayes accuracy because it
over-fits the 500 sequences; the matched-online baseline with 1,817 steps on 500 sequences over-fits even
harder (CE 1.913 — more passes over the same tiny set).

### 3.3 Deltas (paired per seed, `Δ = CE_baseline − CE_KD`, positive = KD better) and crossover scan

Best KD = `output_KL T=2` at every budget (T=1 is 0.0003–0.012 nats worse; T=2 values below).

| N | best KD CE | Δ same-step (vs CE_only) | Δ amortized matched | wins/3 | Δ online matched | wins/3 | KD win at matched FLOPs? |
|---|---|---|---|---|---|---|---|
| 500 | 0.9382 | +0.2600 | +0.2646 | 3/3 | **+0.9750** | 3/3 | **YES** |
| 1,500 | 0.9252 | +0.0218 | +0.0234 | 3/3 | **+0.1421** | 3/3 | **YES** |
| 5,000 | 0.9232 | +0.0043 | +0.0042 | 3/3 | **+0.0085** | 3/3 | **YES** |
| 15,000 | 0.9226 | +0.0021 | +0.0016 | 3/3 | **+0.0011** | 3/3 | **YES** (barely ≥1e-3) |
| 50,000 (ext.) | 0.9223 | +0.0013 | +0.00002 | 2/3 | −0.00005 | 1/3 | **no** |
| unlimited | 0.9223 | +0.0012 | — | — | −0.00043 | 0/3 | **no** |

Per-seed Δ_online for T=2: N=500 [0.970, 0.953, 1.002]; 1,500 [0.123, 0.128, 0.175]; 5,000 [0.0094, 0.0079,
0.0082]; 15,000 [0.00126, 0.00089, 0.00122]; 50,000 [−0.00003, −0.00010, +0.00004]; unlimited [−0.00054,
−0.00034, −0.00040]. T=1 per-seed Δ_online: 500 [0.959, 0.941, 0.989]; 1,500 [0.122, 0.126, 0.173]; 5,000
[0.0088, 0.0073, 0.0077]; 15,000 [0.00107, 0.00057, 0.00087] (below the 1e-3 threshold → not counted as a win);
50,000 ~0; unlimited −0.00068.

**Win rule (pre-declared in `analyze42.py`)**: a KD win requires (i) mean paired Δ ≥ **1e-3 nats** (≈ 0.1 %
relative CE, ~2× the across-seed sd at N=15k), (ii) Δ > 0 in ≥ 2/3 seeds, (iii) against **both** matched-FLOPs
CE baselines (amortized cache and online teacher; online only for unlimited). **N\* = the first budget where
the best KD no longer wins = 50,000 sequences** (extended scan beyond the brief's grid, added to pin the
crossover; in the brief's own grid the crossover is at "unlimited").

**Interpretation.**
- Restoring real teacher entropy (0.92 nats vs R39's 0.01) flips R39's null result: KD is a **real matched-FLOPs
  win in the data-limited regime**. Mechanism: the teacher soft labels are ≈ the exact Bayes posterior
  (KL 0.0017); with few sequences the CE student cannot estimate the posterior filter from the data and
  over-fits (N=500: CE 1.198 vs Bayes 0.919), while the KD student inherits the full conditional distribution
  per prefix (N=500 T=2: 0.938, only 0.019 nats above Bayes) and at N=5000 is within **0.0039 nats** of Bayes.
- The crossover is **monotone**: +0.975 → +0.142 → +0.0085 → +0.0011 → ≈0 (50k) → −0.00043 (unlimited).
  In the brief's grid the win survives to N=15,000 but is already negligible in practice (0.12 % of CE); the
  practically relevant region is **N ≤ 1,500–5,000**. At unlimited the online teacher cost (2.27× FLOPs → CE
  gets 1,817 steps) makes plain CE the winner by 0.00043 nats.
- Amortized-cache accounting (teacher pass over N sequences once: 1.01–2.24× FLOPs) never flips the sign vs
  same-step CE; online accounting is the stricter test and is what the gate claims use for N ≤ 50k.
- T=2 beats T=1 everywhere: sharper T=1 targets behave closer to hard labels (T=2 softens the teacher from
  H=0.92→1.92 nats, transferring more of the small non-top probabilities).

---

## 4. Part 2 — AR baseline vs AR + 2-step masked-diffusion 4-token refinement head

**Architecture.** Same task, unlimited stream, 3 seeds, 2,400 steps each at matched training FLOPs.
- `AR_baseline`: `CausalLM` d=32, 2 layers, **26,698** params; 2,400 steps → **6.627 GFLOP** train compute
  (`6.6272256e9`).
- `AR_plus_DiffRefine`: shared causal trunk d=26 (2 layers, 2 heads) + lightweight refinement head (d_h=22,
  1 layer: bidirectional self-attn over the 4 block queries + cross-attn to the trunk context + FFN),
  **26,622** params (0.9972×); **2,414 steps** → **6.6275308 GFLOP** (ratio **1.000046**).
  Training objective: masked-diffusion CE on masked block positions only; mask pattern = 50 % all-4-masked
  (step-1 style) + 50 % random k∈{1,2,3} subset. 2-step inference: step 1 all 4 MASK → unmask the 2 most
  confident positions; step 2 feed those 2 tokens (true for NLL, predicted for generation) → predict the
  remaining 2 in parallel. Blocks are generated sequentially (4 blocks).

**Results** (eval 4,096 sequences; CE nats/token mean±sd [worst]; teacher-forced token accuracy):

| method | schedule / S1 | CE | vs AR | acc | greedy free-running acc |
|---|---|---|---|---|---|
| Bayes sequential ceiling | — | 0.9193 | −0.0024 | 0.7632 | — |
| **AR baseline** | token-by-token | **0.9217 ± 0.0002 [0.9218]** | 0 | **0.7624** | 0.1621 |
| AR + DiffRefine | conf (learned top-2) | **1.0937 ± 0.0140 [1.1034]** | **+0.1721** | 0.6880 | 0.1611 |
| AR + DiffRefine | fixed (0,1) | 1.1023 ± 0.0019 [1.1035] | +0.1807 | 0.6864 | — |
| AR + DiffRefine | fixed (0,2) — best | **1.0227 ± 0.0006 [1.0232]** | **+0.1010** | 0.7020 | 0.1616 |
| AR + DiffRefine | fixed (0,3) | 1.0281 ± 0.0012 [1.0294] | +0.1064 | 0.6880 | — |
| *Bayes 2-step oracle* | conf / (0,1) / (0,2) / (0,3) | 1.0959 / 1.0941 / **1.0149** / 1.0150 | | 0.688 / 0.692 / 0.704 / 0.692 | — |

(2-step oracle computed on the first 1,024 eval sequences with the exact Bayes joint block distribution via
`task42.bayes_2step_oracle`, verified against brute-force V⁴ enumeration to <1e-8.) Hybrid wins 0/3 seeds at
every schedule. The hybrid is within **0.002–0.008 nats** of its own restricted oracle (conf 1.0937 vs 1.0959;
(0,2) 1.0227 vs 1.0149) → **the gap is architectural, not capacity or optimization**: in the 2-step scheme 2 of
every 4 tokens are predicted conditionally independently of their neighbours, and this sticky HMM has strong
intra-block dependence (knowing x_i tells a lot about x_{i+1}).

**Inference cost (exact analytic, cache-free full-forward generation of 16 tokens):**

| | passes | tokens / pass | forward FLOPs / seq | FLOPs / token |
|---|---|---|---|---|
| AR baseline (prefix recompute) | 16 | 1.000 | 7,154,688 | **447,168** |
| AR baseline with KV cache (reference) | 16 | 1.000 | 831,488 | 51,968 |
| AR + DiffRefine (4 trunk + 8 head passes) | **12** | **1.333** | 1,572,800 (trunk 965,952 + head 606,848) | **98,300** |

→ **4.549×** fewer inference FLOPs per token vs cache-free AR; still **1.89×** cheaper per token than an
AR with KV cache (51,968/98,300 = 0.53). Tokens-per-forward-pass speedup **1.333×** (12 vs 16 passes).
Free-running greedy accuracy is degenerate for both models (≈0.16 vs chance 0.10) because greedy decoding of
an entropy-0.92 stochastic process compounds errors; likelihood (CE) is the primary metric.

**Verdict**: **REJECT for quality** at matched params/training FLOPs; the only defensible use is a **speed/quality
trade-off** (+0.10 nats CE at best schedule for 4.55× cheaper decoding), e.g. as a speculative draft head rather
than as an AR replacement. Next tests if pursued: 1-token blocks (recovers AR — sanity), alternating schedule
(0,2) as the default S1, 3–4 diffusion steps, larger blocks.

---

## 5. `kerna-harness v1.5.0` `matched-flops` gate — exact CLI verdict

```
$ python3 -m kerna_harness matched-flops \
    ../kerna-r42-entropy-diff/results/r42_summary_2027-01-01.json \
    --json --out ../kerna-r42-entropy-diff/results/r42_matched_flops_gate_2027-01-01.json
```

Gate output (stored: `results/r42_matched_flops_gate_2027-01-01.json` + `..._gate_2027-01-01.txt`):

```
kerna matched-flops gate: ALLOW (ADOPT/WIN allowed)
  claims=25 win_claims=17 block=0 warn=0 info=0 adapter=claims
format kerna-matchedflops-gate/v1 · ok true
```

Every one of the **17 ADOPT win claims is eligible (no findings)**: 15 finite-N KD win claims
(`output_KL T1/T2` × N=500/1500/5000/15000 × {amortized, online} matched baselines = 16 cells, minus
`N15000:output_kl_T1_vs_ce_matched_online` which is REJECT) plus the 2 Part-2 speed claims. Each claim carries
`matched_flops_baseline {name, value, budget: matched_flops, matched: true}`, its 3 per-seed values and its
worst seed (max CE for lower-is-better CE claims) — the gate's `MISSING_WORST_SEED` /
`WORST_SEED_INCONSISTENT` checks pass. The **8 REJECT claims** are explicit non-wins and are not gate-blocked:
`N15000:T1 vs online` (Δ=0.00083 < 1e-3), all four `N50000` claims, both `unlimited` KD claims (matched CE
0.9219 beats KD 0.9223) and `P2:hybrid_2step_ce_conf_vs_ar` (hybrid CE 1.0937 loses to AR 0.9217).

A unit test (`test_gate_cli_is_not_vacuous_blocks_beaten_claim`) feeds the gate a fake ADOPT claim whose
matched-FLOPs baseline is better and confirms it returns **BLOCK** (`MATCHED_BASELINE_BEATS_CLAIM`), so the
ALLOW above is not vacuous.

---

## 6. Honest limitations

- **One task family** (the HMM above), one student/teacher size pair, one fixed 800-step student budget
  (chosen from prototype convergence, not tuned per N). The crossover point N\* is task-specific.
- **Teacher is near-Bayes, not exact**: KL(teacher‖Bayes) = 0.0017 nats; its entropy on eval (0.912–0.928)
  brackets the Bayes 0.9227. The "Bayes oracle" rows use the exact filter, not the teacher.
- **The N=15,000 win is statistically clear (3/3 seeds, 5–8× sd) but practically tiny** (+0.0011 nats,
  0.12 % of CE). The N=50,000 point was added beyond the brief's grid (extended scan) and shows parity
  (Δ within ±0.0001); without it the crossover is "at unlimited".
- **Atomic stochastic distribution**: independent splits share some identical rows (documented in §1); the
  train-set overlap with eval reaches 12.9 % of eval rows at N=15,000. The eval CE is a population estimate
  for this fixed eval set; paired per-seed comparisons (same eval set, same init, same batch order) carry the
  verdicts and the distribution-match test confirms no distribution bias.
- **FLOPs are analytic** matmul counts (elementwise LN/softmax/GELU excluded, <1–2 %); training = 3× forward
  standard approximation; the hybrid's cross-attention K,V projection of the context is included per step.
  Wall-clock on this shared CPU is noisy (reported in JSON, not used for verdicts).
- **Free-running greedy accuracy is uninformative** here (≈0.16 for both models); all quality claims are
  likelihood (CE) / teacher-forced accuracy claims.
- The hybrid's confidence-based S1 selection is one inference policy; we also report three fixed schedules
  and the exact oracle for each; the "conf" oracle uses the Bayes marginal's top-2, which is not identical to
  the model's learned confidence (the trained model is 0.002 nats *better* than that policy's oracle because
  its confidence picks a better S1).

## 7. Artifacts

- `results/R42_2027-01-01.md` (this report)
- `results/r42_summary_2027-01-01.json` (all aggregates, deltas, crossover, teacher softness, claims, gate summary, verdicts)
- `results/r42_matched_flops_gate_2027-01-01.json` / `.txt` (exact kerna-harness v1.5.0 CLI output)
- `results/r42_oracle_2027-01-01.json` (Bayes ceiling, exact L=2 enumeration, 2-step oracles, FLOPs meta)
- `results/runs/seed{0,1,2}_{teacher,part1,part1_ext,part2}.json`, `seed{0,1,2}_teacher.pt` (local-only checkpoints)
- `results/test_core_results.json` (unit-test results, 100 % PASS)
- Code: `task42.py` (HMM + exact Bayes filter + 2-step oracle + splits), `models42.py` (CausalLM, HybridLM, FLOPs counters),
  `methods42.py` (KD losses, softness, hybrid/AR eval), `r42.py` (stages oracle/teacher/part1/part1_ext/part2),
  `analyze42.py` (aggregation + gate CLI), `tests/test_core.py`
- Internal lessons-ledger record `R42` (kept outside this repository).
