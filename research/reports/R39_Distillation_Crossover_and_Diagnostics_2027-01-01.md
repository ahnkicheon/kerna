# R39 — Data-Limited Distillation Crossover · Δ-diagnostic · HSM/HSGD Probe

**날짜**: 2027-01-01 (Asia/Seoul) · **비용**: **₩0** (로컬 CPU만 — 네트워크·외부 저장소 수정·공개 가중치 푸시·PII 없음)
**코드**: 격리 실험실(이 라운드 전용 폴더 — 저장소에는 보고서만 수록) · **요약 JSON**: `results/r39_summary_2027-01-01.json` · **테스트**: `tests/test_core.py` (**22/22 PASS**)
**Kerna 반영**: 이 라운드는 진단·교차점 분석 라운드로 런타임 코드 변경은 없다. R39의 matched-FLOPs/증류 교차점 결론과 Δ-diagnostic·early-probe·Muon/HSGD 실패 모드는 R36–R40의 설계 규칙(ADOPT/REJECT)과 함께 아카이브한다.
**Runtime**: torch 2.16.0+cpu, 4 shared CPU cores (sibling jobs on host → wall-clock noisy), 1 thread per process, 3 seeds (0/1/2) each for everything. Part 1 student wall 3413 core-s across 3 seeds (3 seed processes in parallel), teacher 3×80–92 s, Part 3 ~180 core-s.

---

## 0. Papers — what the two arXiv IDs actually are (verified by fetching them)

The brief's parenthetical descriptions do **not** match the two papers those IDs point to. I fetched both abstracts/pages:

| brief에 적힌 것 | arXiv 실제 논문 | 내용 |
|---|---|---|
| `arXiv:2611.34092`, "HSM/HSGD, HSGD-style spectral/hyperbolic-smoothed momentum" | **NVIDIA, "Improving Tail-Augmented Speculative Drafting with Hidden State Mixing and Gradient Detach"** (2026-11-25) | **HSM = Hidden State Mixing**, **HSGD = Hidden State Gradient Detach**. MTP(EAGLE/MTP) speculative-drafting용 *학습 시에만* 쓰는 두 기법. 최적화기(momentum)가 아님. |
| `arXiv:2610.36983`, "Δ-diagnostic (early overfit/generalization probe), Grokking D^-2.04" | **JD.com/Oxford, "Advancement or Acceleration? How Data Curation Improves LLM Training"** (2026-11-23) | **Δ-diagnostic** = 데이터 큐레이션 *이전에* 단일 uncurated baseline을 학습해 계산하는 **train–target loss gap** 진단량. grokking 예측 지표가 아님. |
| "Grokking D^-2.04" | **arXiv:2609.10657** (Kataria, "Quantifying the Memorization-to-Generalization Transition", 2026-09) | `log T_grok = α log H + β log D + γ log η + δ log λ + c`, `T_grok ∝ H^-0.27 D^-2.04 η^-0.50 λ^-0.64`. 여기서 D^-2.04가 온 것. |

**처리 방침(브리핑의 요구는 그대로 수행)**:
- **Part 1** — brief대로 데이터 제한 crossover 그리드(`CE_only` vs `output_KL` vs `OPRD_aa r=8`, Regime A/B, N={500,1500,5000,unlimited}, amortized/online 교사 비용 및 matched-FLOPs 비교).
- **Part 2** — ① 실제 `2610.36983`의 Δ-diagnostic을 데이터 제한 격자에 그대로 적용(단일 baseline run에서 계산)해 증류 이득(advancement)을 예측하는지, ② brief가 말한 조기 표현변화 Δ(1−CKA)·gradient/curvature 지표가 최종 일반화 붕괴를 val loss보다 *먼저* 예측하는지, ③ grokking `D^-2.04` 스케일링이 이 격자에서 측정 가능한지 점검.
- **Part 3** — AdamW vs Muon vs **실제 논문의 HSGD**(Hidden State Gradient Detach: 순전파는 유지하고 hidden-state/embedding 경로의 gradient를 확률적으로 차단)를 우리 student에 clean-room 적응해 비교. "spectral/hyperbolic-smoothed momentum"이라는 HSGD는 문헌에서 확인되지 않아 구현하지 않았고, spectral 직교화는 별도로 **Muon**으로 비교.

---

## 1. Setup

**Task (mod-7 ± multi-step chains, held-out combinations)** — `[BOS] a0 op1 a1 … opD aD [EQ]` → `[EQ]` 위치에서 마지막 mod-7 값을 답 토큰으로 예측.
- VOCAB 12 (PAD 0, BOS 1, digits 0..6 → 2..8, `+` 9, `-` 10, `=` 11), 길이 2D+3 (5/7/9).
- Support(고유 시퀀스): **D1 = 98, D2 = 1,372, D3 = 19,208** (총 20,678). Chance = 1/7 = **0.1429**.
- **Depth 혼합은 유한 N과 unlimited에서 동일하게 1/3–1/3–1/3** (unlimited 생성기와 동일). 파일럿에서 depth-3 단독 및 (2,3) 혼합은 650 스텝 안에 전혀 학습되지 않았고(depth-1 curriculum이 필요), depth-1/2 support가 작아 N/3이 pool을 넘으면 presentation이 반복된다(고유 행 수 별도 기록).

**Strict disjoint splits** (고정 seed 20270101, depth별 무작위 순열, exact token-row hash):

| depth | support | eval | val | train pool |
|---|---|---|---|---|
| 1 | 98 | 32 | 32 | 34 |
| 2 | 1,372 | 256 | 128 | 988 |
| 3 | 19,208 | 1,024 | 512 | 17,672 |
| 합 | 20,678 | **1,312** | **672** | **18,694** |

hash overlap eval∩val = 0, eval∩pool = 0, val∩pool = 0 (테스트로 검증).

**Fixed data budgets (N = 학습 presentation 수; eval/val과 overlap 0)**

| N | depth1 (고유/표시) | depth2 | depth3 | 고유 행 합계 |
|---|---|---|---|---|
| 500 | 34 / 167 | 167 / 167 | 166 / 166 | 367 |
| 1,500 | 34 / 500 | 500 / 500 | 500 / 500 | 1,034 |
| 5,000 | 34 / 1,667 | 988 / 1,667 | 1,666 / 1,666 | 2,688 |
| 10,000 | 34 / 3,334 | 988 / 3,333 | 3,333 / 3,333 | 4,355 |
| 20,000 | 34 / 6,667 | 988 / 6,667 | 6,666 / 6,666 | 7,688 |
| unlimited | 매 스텝 새 샘플(depth 1/2/3 각 43/43/42) | | | — |

N ∈ {10,000, 20,000}은 crossover 경계를 더 촘촘히 보기 위한 **확장 스캔(Regime A만)**.

**Models**

| model | architecture | params | ratio |
|---|---|---|---|
| Teacher | 4층 Pre-LN MHA Transformer, d=48, 4 heads, MLP 4× | **114,780** | 1.00 |
| Student | 4층 hybrid `[GLA, MHA, GLA, MHA]`, d=48, 4 heads (GLA = vectorised gated linear attention, data-dependent per-head decay, recurrent state·softmax 없음) | **115,172** | 0.9966 |

**Training**: teacher = unlimited fresh chains 3,500 steps (AdamW lr 1e-3, wd 0.01, warmup 50 + cosine, batch 128). Student = **650 steps** (AdamW lr 2.5e-3, wd 0.01, warmup 50 + cosine floor 0.1, batch 128, 유한 N은 per-depth 43/43/42 샘플). Student 초기화 seed = `seed*100+7` (모든 method/regime/optimizer 동일), 데이터 RNG stream = `seed*100000 + Ncode*100 + (0/1)` → 같은 (seed, N, regime)의 모든 method가 **동일 미니배치 순서**를 본다(paired 비교).
Student lr 2.5e-3는 메인 실행 전 seed 0 unlimited 파일럿에서 고른 값(1.5e-3는 650스텝에서 0.76, 2.5e-3는 0.81); 이후 3-seed 그리드에서 변경 없음.

**Teacher (3 seeds)**

| seed | steps | wall | final loss | eval macro | per-depth (1/2/3) |
|---|---|---|---|---|---|
| 0 | 3,500 | 84.7 s | 0.0038 | **0.9987** | 1.000 / 1.000 / 0.996 |
| 1 | 3,500 | 92.2 s | 0.0012 | **1.0000** | 1.000 / 1.000 / 1.000 |
| 2 | 3,500 | 79.7 s | 0.0036 | **1.0000** | 1.000 / 1.000 / 1.000 |

**Teacher soft-label information (왜 output_KL이 정보를 못 더하는지 직접 측정)** — teacher 로짓의 answer 슬라이스(7-class) 통계:

| seed | N | mean max prob | entropy (nats) | entropy at T=2 | KL(one-hot ‖ teacher) | frac max prob > 0.99 |
|---|---|---|---|---|---|---|
| 0 | 500 | 0.9957 | 0.0166 | 0.2289 | 0.0105 | 0.960 |
| 1 | 500 | 0.9988 | 0.0074 | 0.2068 | 0.0062 | 0.978 |
| 2 | 500 | 0.9975 | 0.0124 | 0.2518 | 0.0096 | 0.976 |
| 0/1/2 | 5000 | 0.997/0.999/0.998 | 0.013/0.007/0.012 | – | – | 0.967/0.981/0.971 |

→ 최대 엔트로피 ln 7 = 1.9459와 비교하면 teacher는 **거의 one-hot**: 결정적(deterministic) 함수라 teacher가 정답에 확신하면 soft label이 hard label과 같은 정보만 담는다.

**Methods (student loss = CE + λ·term; R36과 동일 고정 하이퍼파라미터, sweep 없음)**
- `CE_only`: answer 위치 cross-entropy.
- `output_KL` (Regime A만): `KL(softmax(t/T)‖softmax(s/T))·T²`, T=2, λ=1, 7-class answer slice. Regime B(어휘 스크램블)에서는 로짓 정렬이 없어 불가.
- `OPRD_aa` (r=8): teacher hidden → student 공간의 **frozen rank-8 projector** `P`를 **unlabeled** probe 2,048개(별도 RNG stream 777,000+seed, label 폐기)의 hidden activation top-8 PCA 부분공간끼리 맞춰 1회 적합(RMS 보정). loss `MSE(unit(h_s), unit(P h_t))`, λ=1, gradient는 student로만.
- **Regime B**: 12-토큰 어휘 고정 derangement `perm`으로 student의 입력/라벨 id를 뒤섞음(teacher는 원래 어휘). CE/OPRD는 토큰 정렬 없이 계산, output_KL 없음.
- **비용 회계(둘 다 보고)**: ① *amortized* — 유한 N이면 teacher forward를 train set 전체에 대해 **1회만 캐시**(logits+hidden), student 스텝 비용은 CE와 동일; ② *online/per-step* — teacher forward를 매 스텝 다시 계산하는 경우(우리는 unlimited에서 실제로 이렇게 실행).
  - `student train step = 6·P_s·tokens_step` (894 tok → **617.78 MFLOP/step**), `teacher fwd = 2·P_t·tokens_step` (205.2 MFLOP/step).
  - amortized teacher cache = `2·P_t·tokens_total(N)`; online 비율 = `1 + P_t/(3P_s)` = **1.3322** → matched CE steps = round(650×1.3322) = **866**; amortized matched CE steps = round(650 + cache/(6·P_s·894)) = **651 / 654 / 663 / 676 / 702** (N=500…20,000).

---

## 2. Part 1 — Data-Limited Crossover

### 2.1 Matched steps (650) — eval = held-out combinations, macro over depths 1–3 (chance 0.1429)

`mean ± sd` over seeds 0/1/2; `[w]` = worst seed; per-seed list in parentheses.

| method | N=500 | N=1,500 | N=5,000 | N=10,000 | N=20,000 | unlimited |
|---|---|---|---|---|---|---|
| **A:ce_only** | 0.0818±0.0174 [0.065] | 0.0817±0.0068 [0.075] | 0.1302±0.0137 [0.120] | 0.0944±0.0137 [0.079] | 0.0888±0.0317 [0.070] | **0.8406±0.0789 [0.756]** |
| **A:output_kl** | 0.0852±0.0121 [0.072] | 0.0960±0.0095 [0.089] | 0.1138±0.0061 [0.107] | 0.1058±0.0051 [0.103] | 0.1107±0.0385 [0.083] | **0.9013±0.1251 [0.757]** |
| **A:oprd_aa** | 0.0927±0.0087 [0.085] | 0.0960±0.0180 [0.076] | 0.1268±0.0372 [0.093] | 0.0857±0.0041 [0.082] | 0.0853±0.0406 [0.062] | **0.8904±0.1098 [0.766]** |
| **B:ce_only** | 0.0905±0.0121 [0.078] | 0.1082±0.0167 [0.089] | 0.1186±0.0463 [0.084] | – | – | 0.6286±0.0612 [0.558] |
| **B:oprd_aa** | 0.0823±0.0087 [0.073] | 0.1023±0.0069 [0.096] | 0.1147±0.0351 [0.089] | – | – | 0.6285±0.2121 [0.443] |

**depth-3 (가장 어려운 held-out) mean±sd**

| method | N=500 | N=1,500 | N=5,000 | N=10,000 | N=20,000 | unlimited |
|---|---|---|---|---|---|---|
| A:ce_only | 0.132±0.007 | 0.125±0.003 | 0.165±0.025 | 0.133±0.010 | 0.153±0.024 | 0.596±0.141 [w 0.464] |
| A:output_kl | 0.127±0.007 | 0.137±0.008 | 0.157±0.008 | 0.155±0.009 | 0.152±0.010 | 0.730±0.330 [w 0.350] |
| A:oprd_aa | 0.132±0.002 | 0.121±0.003 | 0.158±0.030 | 0.130±0.019 | 0.148±0.023 | 0.712±0.270 [w 0.406] |
| B:ce_only | 0.139±0.011 | 0.131±0.006 | 0.151±0.032 | – | – | 0.258±0.042 |
| B:oprd_aa | 0.141±0.002 | 0.130±0.006 | 0.150±0.027 | – | – | 0.298±0.271 |

**train_sub_acc at final step** (고정 train subset 256개에 대한 정확도 — 암기 여부): N=500/1,500은 모든 method **1.000** (완전 암기), N=5,000은 0.55–0.65, N=10,000 0.47–0.53, N=20,000 0.43–0.53, unlimited는 측정 대상 아님(fresh stream). 즉 유한 N≤20,000은 전부 "암기 또는 미학습"이고 eval은 chance(0.1429) **아래**로까지 떨어진다(예: N=500 CE 0.082 — 암기한 train 답 분포로 예측이 쏠려 held-out 균등 주변분포와 어긋남).

**Δ vs 같은 regime·같은 step의 CE (per-seed Δ, wins/3)**

| N | A:output_kl − CE | A:oprd_aa − CE | B:oprd_aa − CE |
|---|---|---|---|
| 500 | +0.0034 (2/3) [0.015, −0.012, 0.007] | +0.0109 (2/3) [0.004, −0.008, 0.037] | −0.0083 (0/3) |
| 1,500 | +0.0143 (3/3) [0.011, 0.014, 0.018] | +0.0143 (3/3) [0.028, 0.001, 0.015] | −0.0059 (1/3) |
| 5,000 | −0.0164 (0/3) | −0.0034 (1/3) | −0.0039 (1/3) |
| 10,000 | +0.0114 (2/3) | −0.0087 (1/3) | – |
| 20,000 | +0.0219 (2/3) [−0.031, +0.084, +0.013] | −0.0035 (1/3) | – |
| unlimited | **+0.0607** (2/3) [+0.070, +0.208, −0.096] | **+0.0498** (2/3) [+0.060, +0.177, −0.088] | −0.0001 (1/3) [−0.087, −0.115, +0.202] |

### 2.2 Matched-FLOPs baselines (CE with exactly the same total FLOPs as a KD run)

| N | amortized-KD matched CE (steps → eval macro) | online-KD matched CE (steps → eval macro) |
|---|---|---|
| 500 | 651 → 0.0933±0.0152 [0.077] | 866 → 0.0845±0.0098 [0.077] |
| 1,500 | 654 → 0.0932±0.0039 [0.089] | 866 → 0.1063±0.0171 [0.088] |
| 5,000 | 663 → 0.1380±0.0200 [0.118] | 866 → 0.1590±0.0191 [0.137] |
| 10,000 | 676 → 0.0905±0.0144 [0.074] | 866 → 0.1227±0.0445 [0.084] |
| 20,000 | 702 → 0.1012±0.0484 [0.069] | 866 → **0.1516±0.1177** [0.064] |
| unlimited | – (캐시 불가) | 866 → **0.9351±0.0539** [0.887] (per-seed 0.9935 / 0.9245 / 0.8874) |

Regime B matched-FLOPs CE: amortized 0.0795 / 0.1052 / 0.1260 (N=500/1500/5000); online 0.0800 / 0.0826 / 0.1386 / **0.8402** (unlimited, per-seed 0.958 / 0.730 / 0.833).

### 2.3 Exact FLOPs & wall-clock (means over 3 seeds)

| N | steps | tok/step | stu step MFLOP | stu total GFLOP | cache GFLOP | amort steps (ratio) | online ratio | online steps | wall CE650 | wall CE_amort | wall CE_online | wall out_kl | wall oprd_aa | cache wall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 500 | 650 | 894 | 617.78 | 401.56 | 0.80 | 651 (1.0020) | 1.3322 | 866 | 21.2 s | 20.2 s | 27.6 s | 22.8 s | 34.9 s | 0.045 s |
| 1,500 | 650 | 894 | 617.78 | 401.56 | 2.41 | 654 (1.0060) | 1.3322 | 866 | 22.2 s | 29.9 s | 42.0 s | 23.0 s | 28.5 s | 0.128 s |
| 5,000 | 650 | 894 | 617.78 | 401.56 | 8.03 | 663 (1.0200) | 1.3322 | 866 | 20.6 s | 23.3 s | 29.7 s | 21.7 s | 19.8 s | 0.786 s |
| 10,000 | 650 | 894 | 617.78 | 401.56 | 16.07 | 676 (1.0400) | 1.3322 | 866 | 20.0 s | 28.7 s | 30.9 s | 20.8 s | 21.7 s | 0.692 s |
| 20,000 | 650 | 894 | 617.78 | 401.56 | 32.14 | 702 (1.0800) | 1.3322 | 866 | 19.8 s | 23.1 s | 28.2 s | 20.3 s | 19.6 s | 2.223 s |
| unlimited | 650 | 894 | 617.78 | 401.56 | – | – | 1.3322 | 866 | 36.0 s | – | 30.6 s | 28.0 s | 25.8 s | – |

- 유한 N의 KD 실행은 **캐시된 teacher 출력**으로 학습하므로 스텝당 wall이 CE와 같다(예: N=500 oprd_aa 34.9 s는 호스트 경합 변동; CE 21.2 s). online 계정의 KD는 unlimited에서 실제로 teacher forward를 매 스텝 지불했다(KD step ms: output_kl 37.8, oprd_aa 34.7 vs 같은 스텝 CE 46.6 — 경합으로 수치가 뒤집혀 보이지만 해석적 FLOP 비율 1.3322가 신뢰값).
- amortized KD 총 FLOPs = 401.56 + cache GFLOP (N=20,000에서 1.080×); online KD = 534.96 GFLOP (1.3322×).
- Wall-clock은 공유 호스트 경합으로 같은 설정도 ~2× 출렁인다(위 표의 CE_amort가 CE650보다 느린 것도 그 때문). **비용 판단은 해석적 FLOPs 사용**.

### 2.4 Crossover scan — best KD vs CE at matched steps / matched amortized FLOPs / matched online FLOPs

| N | CE@650 | best KD@650 | Δ(KD−CE) | CE_amort | Δ_amort | CE_online | Δ_online |
|---|---|---|---|---|---|---|---|
| 500 | 0.0818 | 0.0927 (A:oprd_aa) | +0.0109 | 0.0933 | −0.0006 | 0.0845 | +0.0081 |
| 1,500 | 0.0817 | 0.0960 (output_kl/oprd_aa) | +0.0143 | 0.0932 | +0.0028 | 0.1063 | −0.0103 |
| 5,000 | 0.1302 | 0.1268 (A:oprd_aa) | −0.0034 | 0.1380 | −0.0112 | 0.1590 | −0.0321 |
| 10,000 | 0.0944 | 0.1058 (A:output_kl) | +0.0114 | 0.0905 | +0.0153 | 0.1227 | −0.0169 |
| 20,000 | 0.0888 | 0.1107 (A:output_kl) | +0.0219 | 0.1012 | +0.0095 | 0.1516 | −0.0409 |
| unlimited | 0.8406 | **0.9013** (A:output_kl) | **+0.0607** | – | – | **0.9351** | **−0.0339** |

**Crossover N\*: 존재하지 않음 (no N\* in this grid).**
- **Matched online FLOPs: 모든 N에서 CE ≥ KD** (KD가 이기는 N 없음; 유일한 큰 차이인 unlimited도 CE_online 0.9351 > KD 0.9013/0.8904).
- **Matched amortized FLOPs**: 1·10·20k에서 Δ = +0.003/+0.015/+0.010으로 부호가 양이지만 크기는 seed 노이즈(sd 0.004–0.048) 이하이고, 500·5,000에서는 음수; 일관된 우위 없음.
- **같은 스텝(650)**: 유한 N에서 Δ는 −0.016…+0.022 (노이즈 범위, 부호 불일치); **unlimited에서만** output_kl +0.061, oprd_aa +0.050 (둘 다 2/3 seed, seed 2에서는 −0.09로 역전). 그러나 teacher를 매 스텝 다시 계산하는 online 회계로 CE에 같은 FLOPs(866 스텝)를 주면 CE가 0.935로 KD를 앞선다.
- 즉 이 설정에서 "증류가 교사 비용을 치르고도 CE를 이기는 데이터 예산 N\*"는 관측되지 않았다. KD의 같은 스텝 이득은 **데이터가 무제한(unlimited)일 때만** 나타나며, 교사 비용(+33% online)을 환산하면 사라진다. amortized 회계(유한 N, teacher 캐시 1회: 총 비용 1.002–1.080×)에서는 애초에 KD와 CE의 차이가 노이즈 이하다.

**왜 유한 N에서 아무도 학습하지 못하는가**: 데이터 제한 구간에서 모델은 train을 암기하지만 held-out 조합으로 일반화하지 못한다. teacher의 soft label은 거의 one-hot(§1 표; H≈0.007–0.017 nats)이라 KL은 label smoothing 수준의 정보만 주고, OPRD hidden matching도 암기를 막지 못한다. 일반화는 unlimited 스트림에서만 나타나는데, 650스텝 동안 depth-3를 27,300회 뽑으면 support 19,208개의 약 76%를 덮는 반면, N=20,000은 depth-3 고유 6,666개(35%)뿐이다 — 이 과제의 병목은 최적화가 아니라 **support 커버리지**다.

**Regime B 요약**: B:oprd_aa − B:ce_only = −0.008 (N=500), −0.006 (1,500), −0.004 (5,000), −0.0001 (unlimited; per-seed −0.087/−0.115/+0.202). B는 유한 N에서 CE와 동일하게 붕괴, unlimited에서 CE 0.629±0.061로 A(0.841±0.079)보다 낮다 — 같은 과제의 동형(isomorphic) 스크램블인데 embedding-index 초기화가 달라져 학습 곡선의 급경사 구간에서 궤적이 달라진 것으로, **A/B 교차 비교는 confounded이고 같은 regime 안의 Δ만 해석 가능**하다 (R36과 동일한 주의).

---

## 3. Part 2 — Δ-diagnostic + early representation-change probe

### 3.1 (a) 논문 그대로의 Δ-diagnostic (`arXiv:2610.36983` Eq.1–2; 단일 도메인 K=J=1, S₁={1})

`d(θ) = L_target(θ) − L_train(θ)`, `Δ = |d(θ_baseline@50% budget) − d(θ_ref@init)|`. baseline = `A:ce_only` (각 N·seed), θ_ref = 같은 초기화의 미학습 모델, L_target = 고정 eval 1,312행 CE(micro), L_train = 고정 train subset 256행 CE. 논문과 같이 **학습 예산 50%(step 325)** 시점에서 계산.

| N | Δ mean (per-seed) | CE eval mean | best KD gain mean |
|---|---|---|---|
| 500 | **6.3425** (6.21 / 6.30 / 6.52) | 0.0818 | +0.0145 |
| 1,500 | **3.0852** (3.01 / 2.87 / 3.37) | 0.0817 | +0.0200 |
| 5,000 | 0.8884 (0.82 / 0.85 / 1.01) | 0.1302 | +0.0013 |
| 10,000 | 0.8069 (0.74 / 0.75 / 0.93) | 0.0944 | +0.0114 |
| 20,000 | 0.7740 (0.66 / 0.73 / 0.93) | 0.0888 | +0.0344 |
| unlimited | Δ ≡ 0 (train 분포 ≡ target 분포) | 0.8406 | +0.0607 |

- **Spearman(Δ, KD-best − CE) = +0.100 (n=15 baseline runs)** → Δ는 증류 이득을 예측하지 못한다. Spearman(Δ, CE eval) = −0.407.
- 해석(논문 틀): Δ는 "correctable train–target gap"의 존재를 표시하지만, 논문도 명시하듯 **gap을 교정할 수 있는 정책이 있을 때만** advancement가 된다. 여기서 gap은 실재(Δ 6.3)하지만 증류는 이 gap을 교정하는 정책이 아니다 — teacher의 soft label이 near one-hot이라 추가 정보가 없다.

### 3.2 (b) brief의 early-training metric probe (Part 1 전체 132 runs, step ≤100)

Outcome: generalized = final eval macro ≥ 0.5 (**20 runs**, 전부 unlimited 계열), collapsed = 유한 N에서 final train_sub_acc ≥ 0.95 & eval < 0.2 (**54 runs**). Early feature = step 25–100 checkpoint 평균/값.

| early metric (≤100 steps) | generalized mean | collapsed mean | AUC (gen vs col) | Spearman vs final d3 |
|---|---|---|---|---|
| **delta_rep** (1−CKA, 직전 ckpt 대비) | **0.0101** | **0.2410** | **0.000** (완전 분리, 낮을수록 generalize) | −0.496 |
| grad_cos (curvature proxy) | 0.2887 | 0.3259 | 0.353 | −0.236 |
| grad_norm | 1.4716 | 1.8096 | 0.144 | −0.286 |
| **val_loss @100** | **1.9620** | **3.2742** | **0.000** | −0.319 |
| val_acc @100 | 0.1568 | 0.1020 | 0.791 | +0.131 |
| erank_probe @100 | 16.68 | 24.25 | 0.000 | −0.533 |

- 초기 Δ_rep(낮음=천천히 변함)는 최종 일반화를 완벽히 분리하지만 **early val loss와 정확히 같은 분리력(AUC 0.000)** 이다 — "val loss보다 더 이른" 예측이 아니다. 게다가 두 신호 모두 "unlimited(일반화) vs 유한 N(암기)"이라는 데이터 regime과 일치하므로, 순수한 일반화 예측기라기보다 **암기 개시 여부의 조기 지표**로 읽어야 한다.
- grad_cos/grad_norm(곡률 proxy)은 분리력이 거의 없다(AUC 0.35/0.14).

### 3.3 (c) Lead time — Δ_rep 감쇠가 val 정확도 상승보다 먼저인가? (generalized 20 runs)

- median t_peak(Δ_rep) = 200 step; median t(val_acc ≥ 50% final) = **300 step**.
- Δ_rep가 peak의 25% 아래로 떨어진 시점이 관측된 10 runs에서: t_drep median ≈ 362 step, lead = t_val − t_drep: **median −50 step, range [−158, +25], 8/10 음수**.
- 즉 **val 정확도가 먼저 오르고 Δ_rep 감쇠(표현이 안정됨)가 뒤따른다** — "Δ가 val loss보다 먼저 예측" 가설은 반대 방향이다.

### 3.4 (d) Grokking D^-2.04 스케일링

- 유한 N(≤20,000) 어떤 run도 650–866스텝 안에 val_acc ≥ 0.5에 도달하지 못했다(최대 val_acc per seed: N=20,000 [0.122, 0.128, 0.104]).
- unlimited에서만 T(val_acc ≥ 0.5) = 325 / 325 / 375 step (3 seeds).
- 따라서 이 격자에서 T_grok(D) 곡선은 ** fit 불가** — 지수 −2.04를 검증할 수 없다. 관측된 것은 N=20,000(depth-3 고유 35%)과 unlimited(650스텝에 support ~76% 커버) 사이의 급격한 데이터량 문턱이다.

---

## 4. Part 3 — AdamW vs Muon vs HSGD (N=1,500, CE objective, 650 steps, 3 seeds, matched steps)

- **Muon** (clean-room): hidden 2D block weight에 Nesterov momentum + quintic Newton–Schulz 5회 직교화, `scale = 0.2·sqrt(max(rows,cols))`, lr 0.01 (Moonlight 표준 스케일, 사전 고정); embedding/head/norm/bias는 AdamW(같은 lr schedule). `newton_schulz5(48×24)`의 특이값 [0.68, 1.13], 조건수 5.84 → 1.66.
- **HSGD** (clean-room adaptation of arXiv:2611.34092의 Hidden State Gradient Detach): forward 계산은 그대로 두고, 매 스텝 확률 p=0.5로 token-embedding 경로를 detach, 확률 p=0.5로 residual-stream 경계 하나(layer 0..L−2 중 균일)를 detach. AdamW 기반. (테스트: forward는 bit-identical, detach 시 emb·상위 block grad 0, 하위 block grad > 0.)

| optimizer | eval macro mean±sd [worst] | d3 mean | train_sub_acc | train_sub_loss | final grad norm | step ms | optimizer state bytes | peak RSS MB | per-seed eval |
|---|---|---|---|---|---|---|---|---|---|
| **AdamW** | 0.0817±0.0068 [0.075] | 0.125 | 1.000 | 0.0093 | 0.152 | 25.4 | **921,376** (0.88 MiB) | 381.5 | 0.082 / 0.075 / 0.089 |
| **Muon** | 0.0811±0.0196 [0.059] | 0.118 | 1.000 | **0.0015** | 0.204 | 29.0 (+14%) | **471,136** (0.45 MiB, 0.51×) | 381.5 | 0.059 / 0.088 / 0.096 |
| **HSGD** | 0.0880±0.0233 [0.062] | 0.129 | **0.949** | **0.1902** | 1.517 | 22.5 | 921,376 (0.88 MiB) | 381.5 | 0.107 / 0.094 / 0.062 |

- 세 optimizer 모두 N=1,500에서 **chance 수준(0.06–0.11)**: 차이는 seed 표준편차(0.007–0.023) 안이다.
- Muon: optimizer state 메모리 절반(이 모델에선 0.45 vs 0.88 MiB; 모델 파라미터 0.44 MiB), train fit은 가장 촘촘(train loss 0.0015, AdamW 0.0093), Newton–Schulz 비용으로 스텝 +14%. 일반화 이득 없음.
- HSGD: 유일하게 train을 완전히 외우지 않음(train_sub_acc 0.949, loss 0.190, grad norm 1.5) — 암기를 늦추는 정규화 효과는 보이나 eval 평균 0.088은 여전히 chance이고 최악 seed 0.062.
- peak RSS는 모두 ~381 MB (torch runtime 지배, optimizer buffer 차이 0.44 MiB는 묻힘).

---

## 5. Mandatory Radical Self-Doubt Audit

### 5.1 Leakage / split audit
- eval / val / train pool은 고정 seed의 무작위 분할 후 **exact token-row hash로 상호 overlap 0** (테스트 `test_splits_disjoint_and_sized`, `test_train_sets_fixed_third_mixture_and_no_eval_overlap`). 모든 유한 N train set은 eval/val과 overlap 0, depth-3 고유 행은 N에 대해 nested.
- OPRD bridge는 **hidden-only, unlabeled**: `make_act_aware_bridge_t2s(Ht, Hs, r)` 시그니처에 label 인자 없음(테스트), probe 2,048개는 별도 RNG stream `777000+seed`로 새로 생성해 label을 버림. Δ_rep probe는 `555000+seed`, eval은 split seed 20270101, run 데이터 stream은 `seed*100000+Ncode*100+regime` — 모두 분리. Teacher cache는 유한 train set에만 계산.
- Regime B에서 output_KL은 assert로 금지, 그리고 파일럿 출력에 `output_kl`이 하나도 없음을 테스트로 확인.
- 하이퍼파라미터 선택: λ=1, T=2, rank 8, teacher 3500 steps, student 650 steps는 메인 3-seed 실행 전에 고정. student lr 2.5e-3는 seed 0 unlimited 파일럿 1회로 결정(1.5e-3 → 0.76, 2.5e-3 → 0.81); Muon lr 0.01은 표준 스케일로 사전 고정(튜닝 없음). **정직한 한계**: 태스크 설계 자체(depth-3 단독 → (2,3) → 1/3–1/3–1/3 혼합)는 seed-0 파일럿 관찰로 여러 번 바꿨다(파일럿 로그 `pilots/`). 최종 태스크와 격자는 3-seed 그리드 전에 고정.
- Eval set 크기: depth-1 eval 32행(작음), depth-2 256, depth-3 1,024. 유의미한 차이는 depth-3 지표에서도 동일 결론.

### 5.2 Matched-FLOPs AND matched-data
- 위 §2.1(같은 스텝 650, 같은 데이터 노출)과 §2.2–2.3(정확 FLOPs 및 wall-clock, amortized/online 둘 다)에 모두 보고. FLOPs는 해석적 공식(6·P_s·T, 2·P_t·T)으로 정확히 계산; wall은 경합으로 노이즈.
- **캐시 사용 여부가 곧 회계 차이**: 유한 N KD는 캐시만 사용(추가 teacher 비용 = 1회 pass, 0.80–32.14 GFLOP = 0.2–8% of student total); unlimited KD는 매 스텝 teacher forward(정확히 1.3322×). KD 학습 자체는 어느 쪽이든 동일한 손실을 쓰므로 amortized/online은 비용 계산만 다르다.

### 5.3 3 seeds, worst seed, failure modes
- 모든 요구 셀은 3 seeds(0/1/2) mean±sd + worst seed + per-seed 값 보고(§2–4). 시드 노이즈(sd: 유한 N 0.004–0.048, unlimited 0.054–0.212)가 KD−CE 차이 대부분과 같거나 더 크다.
- **Failure modes**:
  1. **암기 붕괴가 chance 미만**: N≤1,500에서 train 1.000, eval macro 0.06–0.11 < 0.1429. Soft label/OPRD 모두 이를 못 막음.
  2. **N=5,000–20,000은 미학습**: train_sub_acc 0.43–0.65, eval chance 수준. 650스텝 예산에서 generalization 문턱은 N=20,000과 unlimited 사이.
  3. **unlimited seed 2 역전**: output_kl 0.757, oprd_aa 0.766 vs CE 0.853 (KD 이득은 seed 0·1에서만).
  4. **Regime B 최악 run**: B:oprd_aa unlimited seed 1 = **0.443** (B:ce_only seed1 0.558보다 낮음); B의 OPRD는 seed 2에서 +0.202로 역전.
  5. **OPRD hidden matching이 암기 붕괴를 못 막음**: N≤1,500에서 eval −0.008…+0.014.
  6. **Teacher over-confidence**: teacher를 강하게(3500스텝) 키운 것이 soft-label 정보를 지운 측면 — 더 약한/덜 확신하는 teacher나 higher T에서는 output_KL 이득이 달라질 수 있으나, "genuinely stronger teacher" 요구와 정면으로 맞바꿔야 하는 트레이드오프.
  7. **Wall-clock 노이즈**: 같은 설정 ~2× 변동.

### 5.4 정직한 한계
- Teacher와 student 파라미터 수가 거의 같다(114,780 vs 115,172). "더 강한 teacher"는 크기가 아니라 학습량(3500스텝 unlimited → macro 0.999–1.000)으로 강하다. 따라서 online 교사 오버헤드는 +33%(R36의 0.25× student는 +130%).
- 유한 N 데이터셋은 shallow pool(d1 98, d2 1,372 support)이 소진되면 presentation이 반복된다 — N은 "presentation 수"이고 고유 행 수는 367–7,688. N=5,000 이상의 "데이터량"은 실질적으로 depth-3 고유 행 수(1,666 / 3,333 / 6,666)로 스케일.
- 단일 태스크(mod-7 ± chains), 단일 스텝 예산(650; online matched 866), 3 seeds, KD 하이퍼파라미터 1세트(T=2, λ=1). SparseKD는 brief의 methods 목록에 없어 미구현.
- Student 체크포인트 저장은 없음(결과 JSON만).
- Hash 기반 split이라 support가 작은 depth-1/2는 고유 데이터가 빠르게 소진된다.

---

## 6. Verdicts

| 항목 | 판정 | 근거 |
|---|---|---|
| **Crossover N\*** | **없음 (not observed)** | online matched FLOPs에서 모든 N에서 CE ≥ KD; amortized matched도 차이 ≤0.015(seed sd 이하, 부호 불일치). 같은 스텝 이득은 unlimited에서만 +0.06/+0.05 (2/3 seed)이고 matched-FLOPs CE(866스텝, 0.935)가 이를 이긴다. |
| **output_KL** | **REJECT (효율 이득 없음)** | 유한 N: Δ −0.016…+0.022(노이즈); unlimited 같은 스텝 +0.061(2/3)이나 worst seed 0.757로 CE(0.853, seed2)에 짐. Teacher near-one-hot(H 0.007–0.017 nats) → 정보량 ≈ label smoothing. |
| **OPRD_aa (r=8)** | **REJECT/중립** | 유한 N Δ −0.009…+0.014; unlimited +0.050(2/3, worst 0.766); Regime B −0.008…−0.0001 (unlimited seed1 0.443). |
| **Δ-diagnostic (논문)** | **예측력 없음 (이 설정)** | Δ 6.34/3.09/0.89/0.81/0.77 (N=500…20k)로 데이터 제한을 잘 표시하지만 KD 이득과 Spearman +0.10 (n=15). gap은 실재하나 증류가 교정 정책이 아님. |
| **Early Δ_rep probe** | **기각** | early Δ_rep은 val loss와 동일한 완전 분리(AUC 1.00 both at step 100), 더 이르지 않음; lead-time median −50 step (8/10에서 val이 먼저). |
| **Grokking D^-2.04** | **검증 불가** | 유한 N ≤20,000에서 650–866스텝 내 val_acc ≥ 0.5 도달 0회; unlimited만 T₅₀=325–375. |
| **AdamW vs Muon vs HSGD (N=1,500)** | **전부 chance, 우열 없음** | eval 0.082/0.081/0.088 (sd 0.007–0.023). Muon = optimizer state 0.51×, 더 촘촘한 fit, 스텝 +14%. HSGD = 암기 지연(train_sub 0.949 vs 1.000)뿐 일반화 이득 없음. |
| **Matched-FLOPs** | **CE 우세** | online 회계 모든 N; amortized 회계 노이즈 이내 동률. |
| **교사 soft-label 정보** | 확인 | H=0.007–0.017 nats (ln7=1.946), 96–98% max prob>0.99, KL(one-hot‖teacher)=0.006–0.011. |

**핵심 교훈**: 결정적(deterministic) 과제에서 데이터가 제한되고 teacher가 완벽에 가까우면, soft target은 수학적으로 hard label과 같은 정보만 담는다 — 그래서 "데이터 제한에서 증류가 CE를 이기는 교차점"은 이 과제에서 생기지 않는다. 또한 데이터 제한 구간의 병목은 손실 함수가 아니라 support 커버리지여서, 어떤 증류 손실도 암기 붕괴를 막지 못했다. KD의 같은 스텝 이득(빠른 수렴)은 unlimited에서 관측되지만 교사 forward 비용(+33% online)을 같은 FLOPs로 CE에 돌려주면 사라진다.

---

## 7. Artifacts & reproduction

```
<격리 실험실 폴더>/
  common.py task39.py models39.py methods39.py r39.py analyze39.py
  pilots/  (bench*.py, teacher_probe.py, student_probe.py, mix_probe.py, long_probe.py + *.log)
  tests/test_core.py                      # 22/22 PASS (results/test_core_results.json)
  results/R39_2027-01-01.md               # this report
  results/r39_summary_2027-01-01.json     # all tables, deltas, diagnostics
  results/analysis_stdout.txt             # printed analysis tables
  results/runs/seed{0,1,2}_meta.json      # teacher, bridge, splits, config, FLOPs
  results/runs/seed{0,1,2}_teacher.pt, _bridges.pt, _cache.pt  (lab-only checkpoints, NOT in this repo)
  results/runs/seed{0,1,2}_part1.json     # 44 runs each (132 total)
  results/runs/seed{0,1,2}_part3.json     # 3 optimizer runs each (9 total)
```
Reproduce:
```
cd <이 라운드 격리 실험실 폴더>
python3 r39.py --stage teacher --seed S        # ~50–90 s per seed (3 seeds parallel)
python3 r39.py --stage part1   --seed S        # 44 runs per seed; chunk with --only "<comma-separated exact run keys>"
python3 r39.py --stage part3   --seed S        # adamw,muon,hsgd at N=1500
python3 analyze39.py                           # writes summary JSON + analysis_stdout.txt
python3 tests/test_core.py                     # 22/22 PASS
```
Config: `r39.CFG` (student_steps 650, batch 128, student_lr 2.5e-3, teacher_steps 3500, teacher_lr 1e-3, wd 0.01, T 2.0, λ_kl 1, λ_oprd 1, rank 8, ckpt_every 25, muon_lr 0.01, hsgd_p_embed 0.5, hsgd_p_hidden 0.5).
