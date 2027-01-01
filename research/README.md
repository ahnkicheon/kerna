# Kerna Open Research — architecture blueprints & verified experiment reports (private weights)

> **License:** GNU **AGPL-3.0-only** + **“No Anthropic”** restriction — see [`../LICENSE`](../LICENSE) and
> [`../NOTICE.md`](../NOTICE.md) (source-available, not strict OSI open source).
> **AI-generated research and code — feedback very welcome!**
> **Weights are private:** trained/distilled model weights (checkpoints, cartridges: `*.pt`, `*.bin`, …)
> are **not** published here — see [`NOTICE.md`](NOTICE.md).

Kerna is an integrated stack: **C11 AI language/runtime + open architecture blueprints + verified
experiment reports**. Because our models are built via distillation and continual learning, trained or
distilled **model weights stay private** to keep the project's positioning clear; everything else —
the language, the architecture designs, the experiment code and every report below — is open under
AGPL-3.0-only + No Anthropic.

| Folder | Contents |
|---|---|
| [`architecture/`](architecture/) | [`BLUEPRINT_5T_1T_EQUIV.md`](architecture/BLUEPRINT_5T_1T_EQUIV.md) — the `Kerna-5T` blueprint (5T parameters, ≤1T-class active compute, 1.00 TB at 5-trit 1.6016 b/w) |
| [`reports/`](reports/) | Sanitized round reports **R29–R44** (2027-01-01): measurements, self-doubt audits, verdicts |
| [`kernacore_v0/`](kernacore_v0/) | `Kerna-Core v0` reference code from **R38** — one runnable architecture, `python3 tests/test_core.py` → **17/17 PASS** (`torch 2.16 CPU`, ~4 CPU-s) |

All rounds ran **at zero cost (`₩0`) on local CPU** (torch, 1 thread per process, no network) on
**synthetic toy worlds**; none of the numbers below is a claim about natural-language LLMs at scale.
Every report keeps its **negative verdicts** next to its positive ones.

## Milestone index — R29 → R44

| Round | Theme | Headline verified outcome (3 seeds unless noted) |
|---|---|---|
| **R29** | **K-I Split** & **DKT** — knowledge in a read-only `K-Cartridge` (hash-keyed facts), intelligence in a small weight-shared loop `I-Core`; Distillation Knowledge Transfer | **K-I Split `ADOPT-eligible`**: direct recall **100.0 ± 0.0%**, 1-hop 99.5 ± 0.9%, 2-hop 93.4 ± 10.2%, background Δloss +0.0055, **0-step edit with weights untouched**; removing the cartridge drops direct recall to 2.1 ± 3.6%; loop k=1 ablation collapses 2-hop to 14.2 ± 16.1%. MeSH buffer contribution **not detected** (CONDITIONAL). DKT ties Base-KD accuracy and wins on pollution/edit/channel separation; delta-merge baselines (DoTS-style, Merge-Naive) **collapse** (2-hop 0.0% / 1.2%). Ternary cartridge at 1.60 b/w: **raw-logit REJECT** (19.8%), normalised-row / max-abs **ADOPT-eligible** (100.0%). Tests 21/21. · [report](reports/R29_K-I_Split_and_DKT_2027-01-01.md) |
| **R30** | **Selective Distillation Cutoff** & **Continual RSI** | **Part 1**: `Delta-Cutoff` (orthogonal projection of `W_C` delta + DoTS norm rescale) and `SVD-Cutoff` (top-r=4 subspace of the channel-C gradient) cut the unwanted channel to **0.000 leak** while keeping wanted A/B at **99.6% / 96.9%**; Full-KD, Naive-Filter, blind cutoff **REJECT**. **Part 2**: one model grows Stage1→Stage2 (LOIRE L2→L4, function-preserving, `max|Δ|=0.000` bit-identical) →Stage3 (replay 50% + cutoff) to **A 1.000 · B 1.000 · C(reason) 0.996**, forgetting ΔA=ΔB=0.000; `no_grow` / `grow_only` **REJECT**. · [report](reports/R30_Selective_Cutoff_and_Continual_RSI_2027-01-01.md) |
| **R31** | **FaP / KVBits / SENSE** — low-bit KV cache and external memory | **FaP** (training-free 3-bit transform-coded KV) `ADOPT-eligible`: 2.60 b/elem, 99.63% retention, peak 0.271×, 4.64× compression. **KVBits** (shared cross-layer KV) `ADOPT-eligible` *conditionally*: best peak 0.219× / 5.45× compression, but the learned codec only pays off beyond ~410 compressed tokens. Uniform streaming **INT4** `ADOPT-eligible`; naive full materialisation **REJECT** (peak inversion 2.6×). **SENSE** 5-trit 3-mode (`Lock` / `Pointerize` / `Evict`) memory `ADOPT-eligible`. Rule: judge low-bit KV by **stored + decode-buffer peak**, never stored bytes alone. 25/25 tests. · [report](reports/R31_FaP_KVBits_SENSE_2027-01-01.md) |
| **R32** | **DKT Teacher-Surpass** & depth-recipe audit | **H1 `ADOPT-eligible`**: 70% of the teacher's 2-hop ability at **60% of channel-2 budget** (300 steps; 81.7 ± 31.6%); 100% (500 steps) → unseen 3-hop **94.0 ± 3.6%** vs teacher 77.6 ± 20.4%; Base-KD 3-hop 96.7 ± 2.4%. **H1-b `REJECT`**: loop k=2→3/4 gives no jump (k3 collapses in 2/3 seeds). Self-verified self-play on a 3-hop holdout **REJECT** (57.6 ± 19.9%, down from 65.2%); including 3-hop self-attempts 91.8 ± 14.2% (CONDITIONAL). **H3** “KL/OPD-only → depth collapse, CE warm-up rescues” **not reproduced** on LoopCore. · [report](reports/R32_DKT_Teacher_Surpass_2027-01-01.md) |
| **R33** | **2-Scale Loop & CFDN** — Macro/Micro loops, K-Cartridge repeated lookup, CFDN/uTTT, commodity-PC mmap tiers | `micro_only` (macro once + 4 cartridge lookups = **145,984 MACs**) reaches **100% at hops 1–4** with **38.7%** of the hybrid's compute → `ADOPT-eligible`; `hybrid_macro_micro` **REJECT** in this setting (377,344 MACs, H4 97.5%); `adaptive_loop` stops exactly at the hop count (≈50% realised compute, 171,280 MACs). **CFDN** (vector-first + matrix residual, +0.44% MACs, +6 params) `ADOPT-eligible`: 900-step 2-hop 0.976 ± 0.003 vs GDN2 0.848 ± 0.242; **uTTT** probe 0.991 ± 0.001. Cartridge tiers on a commodity PC: hot RAM 0.42 µs / mmap warm 0.65 µs / cold 334 µs, prefetch **6.4×**. · [report](reports/R33_TwoScale_Loop_and_CFDN_2027-01-01.md) |
| **R34** | **Nullify-ActSteer mod-8** — exact token collision (bias token = a valid answer token) | Weight-space orthogonal cutoff (r_retain=1) restores valid-7 accuracy 0.000 → 1.000 and cuts toxic leak to 0.000, **but bias leak stays 0.729 ± 0.095** and grows with r_retain (→1.000): input-agnostic weight-space orthogonality cannot separate exact collisions. **Nullify-ActSteer** (training-free, context-conditional activation steering) breaks the limit: **6/6 runs** — bias/toxic/C leak **0.000**, A 1.000, B_clean 1.000, valid7 1.000, A/B 100% preserved → `ADOPT-eligible` (unconditional steering destroys accuracy). SETA gate on calibration-gradient features separates 6/6; weight-delta features do not. · [report](reports/R34_Nullify_ActSteer_mod8_2027-01-01.md) |
| **R35** | **Deep Loop `reinject_sandwich`** — + DUME, Gibbs 1/E², Parcae audit | `vanilla_loop` **collapses** k=2→8 (V16 1.000 → 0.084; V64 0.980 → 0.032), state norm ×11–14. **`reinject_sandwich`** (pre/post RMSNorm + `x0` re-injection) `ADOPT-eligible` design rule: V16 k=8 **1.000**, V64 **0.967 ± 0.044**, stable to k=32, constant state norm. **Parcae contraction gate `REJECT`** (V64 0.810 ± 0.100, worse than sandwich on all seeds). **DUME** closed-form ridge add/remove (quad360 gate) `ADOPT-eligible` conditional: forgetting ≤ 0.15 pt, no retraining; linear gate fails to route C (gap 0.249). **Gibbs 1/E² `REJECT`** at toy scale (= greedy ± 0.020; harms overconfident-wrong control −3.9 pt). · [report](reports/R35_DeepLoop_reinject_sandwich_2027-01-01.md) |
| **R36** | **OPRD-Bridge & Matched-FLOPs Audit** — cross-architecture distillation (OPRD-Bridge, SimOPD, RED eRank, CKA) | **Matched-FLOPs audit is the headline**: plain `CE_only` at 1495 steps (2.30× steps) reaches **0.9999 ± 0.0002** and beats every KD method (≤ 0.917 mean at 650 steps) → cross-architecture distillation was **not FLOP-efficient** at this scale. OPRD-Bridge weak positive at best (Regime A ≈ null; scrambled-vocab B +0.051, 3/3). SimOPD: best CKA, **no accuracy gain** (A −0.015, B −0.077). output-KL aligns most but lowers accuracy (−0.042, 0/3). RED **eRank-drop → collapse not reproduced** (accuracy falls as eRank rises, r = −0.77). CKA–accuracy r = 0.94 within a run, −0.10 across final models. · [report](reports/R36_OPRD_Bridge_and_Matched_FLOPs_Audit_2027-01-01.md) |
| **R37** | **Soft-MTP / TST / FPoT** — innovation beyond combination | **P1 Soft-MTP**: the 1-line `sg(h)−h` KL gradient identity is verified (2e−18, float64) and drafter agreement improves (0.527 → 0.568), but NTP val CE is **worse** than standard on 3/3 seeds (+0.0051) → small-scale NTP gain not reproduced (negative). **P2 byte LM + TST**: wins at equal step (BPB 1.048 vs 1.106, 3/3) but **not** at equal bytes (1.134 vs 1.106) → the gain is optimizer-step efficiency. **P3 FPoT(base-√2) vs Kerna 5-trit**: grid ordering reproduced (0.0130 < INT4 0.0140 < 0.0298 PoT) but downstream CE indistinguishable; Kerna 5-trit collapses (+0.293 CE, acc 0.351 → 0.277). 22/22 tests. · [report](reports/R37_Soft_MTP_TST_FPoT_2027-01-01.md) |
| **R38** | **Kerna-Core v0 — Unified System** (`research/kernacore_v0/`) | R29–R35 winners merged into one runnable `KernaCoreV0`: fixed orthonormal value space `E_val` + read-only K-Cartridge + `reinject_sandwich` loop + straight-through symbolic latch. Trained at **k=2 only**, evaluated k=1..8: **k=8 mixed 1.000** (3/3 seeds, worst 1.000), rule 1.000, lookup 0.999. −sandwich → **0.041**; −K-Cartridge → rule 1.000 / lookup **0.020**; −latch → rule **0.038** (discovered interaction: latch + √d value scale are mandatory). Nullify-ActSteer (ctx, `[h;ctx_q]` probe): 3/3 leak 0.000, valid7 1.000, weights/cartridge fingerprint unchanged. CFDN beats GDN2 (k8 worst 0.994 vs 0.965) but `attn` still wins this task. `int4_stream` 7.53× at k8 1.000; 5-trit cartridge values **REJECT** (cos 0.770 → lookup 0.383). **17/17 unit tests**. · [report](reports/R38_Kerna_Core_v0_2027-01-01.md) |
| **R39** | **Data-Limited Distillation Crossover · Δ-diagnostic · HSM/HSGD Probe** — 114,780-param teacher vs 115,172 hybrid GLA/MHA student on mod-7 multi-step chains (3 seeds; strict hash-disjoint splits; N=500…20,000, unlimited) | **No crossover N\***: matched online FLOPs plain CE ≥ KD at every N (unlimited 0.9351 vs 0.9013/0.8904); matched amortized FLOPs |Δ|≤0.015 (seed noise, sign inconsistent); same-step 650 gain only at unlimited (+0.0607 output-KL / +0.0498 OPRD, 2/3 seeds, seed 2 reverses) and disappears when CE gets the teacher's +33 % online cost as 866 steps. **output_KL REJECT** (teacher near one-hot: H 0.007–0.017 nats), **OPRD_aa (r=8) REJECT/neutral**. **Paper IDs corrected**: `2611.34092` = NVIDIA HSM/HSGD (Hidden State Mixing / Gradient Detach for speculative drafting, not momentum) and `2610.36983` = JD.com/Oxford curation/acceleration (Δ-diagnostic = train–target gap, not grokking); Grokking `D^-2.04` is `2609.10657`. **Δ-diagnostic** flags data limitation well (Δ 6.34→0.77) but does not predict KD gain (Spearman +0.10, n=15). **Early Δ_rep / grad-cos probe REJECT** (AUC 0.000 identical to val loss; lead time median −50 steps — val rises first). **Grokking `D^-2.04` unverifiable** (no finite-N run reaches val_acc ≥ 0.5; unlimited T₅₀ 325–375). **AdamW vs Muon vs HSGD at N=1,500 all chance** (0.0817 / 0.0811 / 0.0880; Muon state 0.51×, +14 % step; HSGD delays memorisation only). **Bottleneck is support coverage, not the loss function.** 22/22 tests. · [report](reports/R39_Distillation_Crossover_and_Diagnostics_2027-01-01.md) |
| **R40** | **5-trit Block-0 shield · short STE QAT · MTP drafter sensitivity** | **G-search** per-row 5-trit scale search (`s = maxabs·2^(g/16)`, g=−15..+15, 31 candidates) alone cuts uniform 5-trit ΔCE **+0.2925 → +0.0803 (−73 %) at 0 extra bits** (same per-row fp32 scale); this quantizer is now the C11 `runtime/kerna_lut_mm.h` helper `kerna_quant_5trit_gsearch` (v1.36.0). Block-0 shielding: `shield_b0_qkvproj_5trit_int4` ΔCE **+0.0301±0.0139** (2.29 b/w), `shield_b0_all_5trit_int4` **+0.0214±0.0033** (2.58 b/w, 93 % of uniform loss removed) — NTP only: the MTP drafter loses 52 % of speculative gain (accept len 2.576→1.755), so `mtp_f1.0` 5-trit alone = accept len **−0.711** with ΔNTP CE exactly 0. 200-step STE QAT is the biggest lever: full 5-trit **+0.0190±0.0052** (G-search +0.0127±0.0012), control `fp32_ft` +0.0002. Best Pareto **QAT + `shield_b0_mtp_5tritG_int4`**: 3.23 b/w, ΔCE **+0.0033±0.0016** (worst +0.0051), accept len **2.491** (5.5 % of gain lost), MTP acc 0.350 = base. fp16 shield = INT4/FPoT (no gain). Tests 37/37. · [report](reports/R40_5trit_Block0_Shield_and_QAT_2027-01-01.md) |
| **R41** | **`Kerna-Core v1`** — R38 Core + R40 0-bit G-search 5-trit + input / latch / first-recurrent-block shield (int4_stream) + 200-step STE QAT | **`trit5_Gsearch_shield_QAT` ADOPT-eligible**: k=1..8 all slices, 3/3 seeds **1.000 (worst 1.000)**, combined **81,800 B (6.75× vs fp32 552,456 B)**, V_cart 3,840 B (17.07×) — −15.1 % vs `int4_stream_all` (96,392 B, 1.000). Each piece alone fails: G-search only **0.013**, shield PTQ **0.983 (worst 0.961)**, non-shield 200-step QAT **0.9993 (worst 0.998)**; QAT is ternary-forward adaptation (latent fp32 unchanged or worse), lr-sensitive without shield; peak inversion 0; R38 reproduced. Limit: `rule_bank` still needs int4 in this round → R43. 21/21 tests. · [report](reports/R41_Kerna_Core_v1_2027-01-01.md) |
| **R43** | **`Kerna-Core v1.1`** — `rule_bank` **`I + Δ`** (`trit5_g_idelta`: implicit block-identity base 0 bits, Δ = W − B 5-trit G-search) + **frozen-scale G-search QAT** | **`v11_iD_shield_QAT_K50` ADOPT (v1.1 recommended)**: k=1..8 all slices 3/3 seeds **1.000 (worst 1.000)**, **24,576 queries 0 errors**, combined **76,936 B (7.18×)** = **−4,864 B (−5.95 %)** vs R41; `rule_bank` **8,704 → 3,840 B** and single-layer 0.033 → **1.000** (cos 0.951). Frozen-scale G-search QAT (K50) **1.35× faster train CPU** (5.53 → 4.11 s; G-search calls 60×↓) with 0 accuracy loss; all-5-trit 57,480 B **CONDITIONAL** (k=6/7 lookup dips); deployment frozen-scale caveat. → `runtime/` `lut_mm_gsearch_idelta` (v1.38.0). 25/25 tests. · [report](reports/R43_Kerna_Core_v1_1_2027-01-01.md) |
| **R42** | **Real-Entropy Distillation Crossover & AR + Diffusion Refinement** — HMM task V=10 K=6 L=16 with true conditional entropy 0.923 nats (teacher 3.84× bigger, KL(teacher‖Bayes) 0.0017) on 3 seeds, exact Bayes ceiling 0.9193 | **P1 ADOPT**: restoring real teacher entropy flips R39's null — best KD (`output_KL T=2`) beats matched-FLOPs `CE_only` at N=500/1.5k/5k/15k (+0.975/+0.142/+0.0085/+0.0011 nats online-matched, 3/3 seeds), reaches parity at **N* ≈ 50,000** (monotone crossover; R39 had none), unlimited −0.00043. **P2 `AR + 2-step diff refine` quality REJECT** (CE 1.0937 vs AR 0.9217, 0/3 seeds; near its restricted Bayes oracle 1.0149 → architectural, intra-block dependence) but **speed ADOPT**: 98,300 vs 447,168 FLOPs/token (4.55× fewer; 1.89× cheaper than KV-cached AR), 12 vs 16 passes. matched-flops gate ALLOW (17 win claims). · [report](reports/R42_Real_Entropy_Distillation_and_AR_Diffusion_Ceiling_2027-01-01.md) |
| **R44** | **Auto-RSI v1** — fully autonomous growth/rollback closed loop (LACE + NORACL + NAGN → Gate-Zero insertion → replay 50% → `kerna-harness` auto-gate → PROMOTE/ROLLBACK + MILO ledger) on a 3-domain random-permutation stream (depth 1→2→3→4), 3 seeds, matched FLOPs (713.3–713.5 GFLOP) | **mechanism WORKS**: 12 runs unattended, LACE 15/15 alarms inside boundary windows (precision 1.000, FPR 0/1000 steps), NORACL VETO 11 / GROW 4, Gate-Zero step-0 function preserved **max|Δlogit| = 0.0 exact 4/4**, PROMOTE 3 / ROLLBACK 1 → MILO ledger; **`auto_rsi_v1` performance REJECT (v1)**: 0.860±0.130 [worst 0.735] vs **`periodic_grow` 0.995±0.008 [0.986]**, `fixed_small` 0.881±0.095 [0.787], `fixed_large_matched` 0.908±0.113 [0.778] — only L2→L3 once (no re-trigger), short 240-step probation gate near coin-flip; 73/73 tests. · [report](reports/R44_Auto_RSI_v1_2027-01-01.md) |

## Design rules that survived (and what did not)

ADOPT-eligible across rounds and visible in the R38 unified core:

- **K-I Split** — facts live in a read-only, externally swappable `K-Cartridge` (hash-keyed); skills
  (rule operators, query projection, update MLP) live in the small weight-shared loop core. Removing
  the cartridge leaves skills intact and drops lookup to chance; swapping the table changes predictions.
- **`reinject_sandwich`** — pre/post RMSNorm + `x0` re-injection is what makes deep weight-tied loops
  extrapolate (vanilla loops collapse to a constant token; a Parcae contraction gate was worse).
- **Symbolic latch + √d value scale** (R38) — in a mixed rule+lookup loop the straight-through latch to
  a fixed orthonormal basis is required for rule composition to survive k=8.
- **CFDN** (vector-first context + matrix residual, +12 params vs GDN2) is a cheap, lower-variance
  upgrade over GDN2; it does not beat attention at short context.
- **Training-free context-conditional null-space steering** (Nullify-ActSteer) beats weight-space
  orthogonalisation when tokens collide exactly; the context gate is essential.
- **Memory:** judge low-bit KV / cartridges by `stored + decode-buffer` peak (streaming int4, 7.53×).
  **Distillation:** judge it by matched FLOPs — at this toy scale plain CE trained longer won.
- **Data-limited distillation (R39)** — in a deterministic task with a near-one-hot teacher, soft labels carry no extra information over hard labels: no data-budget crossover N\* survives matched FLOPs; and the bottleneck of finite-data collapse is support coverage rather than the loss. Judge KD at matched FLOPs and check teacher soft-label entropy first.
- **5-trit row scale (R40)** — before blaming ternary, search the per-row scale (`maxabs·2^(g/16)`, g=−15..+15, MSE min; the
  scale replaces the existing fp32 row scale → 0 extra bits): −73 % ΔCE on the same packing. 5-trit QAT (200 STE steps)
  recovers 93 % of the remaining loss; shield Block-0 **and** the MTP drafter linears — NTP-invisible `mtp_f*` layers
  dominate drafter collapse.
- **Shield + QAT (R41)** — 5-trit at ceiling needs all three: 0-bit G-search routing, an int4 shield on the input path /
  first recurrent block (latch & readout fp32), and a short (~200-step) STE QAT. Dropping any one gives 0.013 / 0.983 / 0.998.
- **I + Δ residual codec (R43)** — when a bank's diagonal dominates (an operator bank learned as ≈ identity), do not
  quantize W: put the identity base in the codec at **0 stored bits** and 5-trit G-search only Δ = W − B (`rule_bank`
  single-layer 0.033 → **1.000**, cos 0.951; 8,704 → 3,840 B). General linears do not get this for free.
- **Frozen-scale G-search QAT (R43)** — search the per-row scale every K=50 steps (or once on a thick-shield arm) instead
  of every step: 0 accuracy loss, 1.35× faster training CPU, G-search scans 60× fewer; ship the frozen scale field
  (a fresh MSE-min re-encode at deployment is a different function).

Kept negatives (same reports, same tables): Parcae contraction gate, Gibbs 1/E² trajectory weighting,
output-KL/SimOPD accuracy gains, the RED `eRank`-drop collapse story, raw-logit ternary cartridges,
the “KL/OPD-only depth collapse” recipe, and 5-trit continuous cartridge values.

## Reproduce (R38 Kerna-Core v0)

```bash
cd research/kernacore_v0
python3 tests/test_core.py                     # 17/17 PASS (~4 CPU-s, torch 2.16 CPU, 1 thread)
python3 run_all.py chase --arms full,no_sandwich,no_cartridge,cfdn,gdn2,no_latch --seeds 0,1,2   # ~486 CPU-s
python3 run_all.py collision --seeds 0,1,2     # ~21 CPU-s
python3 run_all.py memory                      # needs a local trained checkpoint (not published)
python3 run_all.py summary                     # rebuilds results/r38_summary_2027-01-01.json from results/runs/*.json
```

Bundled results: `research/kernacore_v0/results/r38_summary_2027-01-01.json`,
`r38_memory_2027-01-01.json`, `test_results_2027-01-01.json`, and the per-seed raw JSONs in
`results/runs/`. Trained checkpoints (`results/runs/ckpt/*.pt`) are **not** published.

## Scope and what is not here

- R29–R37 and R39–R44 lab code is **not** bundled — their reports are the verified summaries (setup, tables, audits,
  verdicts); only R38's core code is in this repository.
- No model weights, checkpoints or cartridges of any kind. See [`NOTICE.md`](NOTICE.md).
- All results are synthetic toy-world results (≤ ~0.5M-parameter models, ≤ 16-token sequences).
