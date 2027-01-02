# 🧬 R60 — AutoP/CompleteP+Muon 스케일 단조성 · Nestor 초희소(90→99% 스킵) · 미세 MoE EMA 라우팅 · KEEP×SPARE

- 날짜: 2027-01-02 (KST) · 격리 폴더: 당시 라운드 전용 작업 폴더(본 리포에는 살균된 보고서만 수록)
- 비용: ₩0 (로컬 CPU 4코어, 실행 시 네트워크 0) · 외부 리포 수정 0 · PII 0 · 사설 지식베이스 0
- 가중치/체크포인트: `results/ckpt/` 로컬 전용 (외부 게시 0)
- 3시드 `0/1/2` paired mean±std + worst seed, held-out 보정 시드 `100`(p1 lr·p2 EMA·p3 4번째 모델), 자가의심 감사 포함
- 단위 테스트 `tests/test_core.py`: **30/30 PASS (100%)** → `results/test_results_2027-01-02.json`
- 실행형 게이트 (`kerna-harness v2.0.0`):
  - `matched-flops --strict-budget-cap` → **ALLOW** (93 claims, 50 win, 0 block, 0 warn, budget-cap checked 50 / exceeded 0) → `results/r60_gate_matched_flops.json`
  - `crest-strict` → 93 eval = **52 STRICT_IMPROVE · 41 REJECT_TIE_NOISE · 0 REJECT_WORST_REGRESS** (exit 1 = 전부 strict 아님, 정직 기록) → `results/r60_gate_crest_strict.json`
  - `leakage-audit` → p1 **BLOCK_LEAKAGE** (near 38/512=7.42%) · p2 **BLOCK_LEAKAGE** (exact 214/217=98.6%, 유한 결정론적 세계) · p3 **BLOCK_LEAKAGE** (near 17/510=3.33%) → `results/r60_gate_leakage_{p1,p2,p3}.json` + 사후 신규성 검사 `results/r60_leakage_novelty_check_2027-01-02.json` (§6.3)
- 원칙: 논문을 그대로 복제하지 않고 원문 기준선과 원문을 넘는 변형을 동일 파라미터·동일 활성 FLOPs 조건에서 1:1 비교, **논리 희소도(%)와 실측 FLOPs/바이트 절감률을 절대 섞지 않음**.
- 근거(당시 내부 청사진 노트 — 비공개 작업 메모; 사용자 지시 2027-01-02 11:20 + 11:27 Anti-Soup + 11:36 `moe_fine_ema_route` 추가 제안):
  - `AutoP` (`arXiv:2612.46437`) — maximal-balance 원리로 임의 학습 프로그램의 파라미터화 지수 유도
  - `CompleteP + Muon` (`arXiv:2612.32809v1`) — `h_{l+1}=h_l+L_m^{-α}f_l(h_l)`, `η_hidden=η_base m_d^{-1} L_m^{α-1}`, `ε_hidden=ε_base m_d^{-1} L_m^{-α}`, `α=1` + Muon 직교 업데이트; `α=1/2`는 lazy block
  - `Nestor` (`arXiv:2610.31818`) — column-routed attention(각 열이 자기 attention + E experts 보유)이 MoE와 **중첩** 조건부 희소화
  - `KEEP` (`arXiv:2611.36547v1`) — prefill 라우팅 통계 → ridge 예측기로 디코딩 전문가 saliency 예측 → 프롬프트별 동적 유지
  - `SPARE` (`arXiv:2610.29662v1`) — 층별 top-K 라우팅 엔트로피로 층별 프루닝 예산 배분 (`R_ℓ=(H̄_ℓ−min)/(max−min)`, `W=(R)^p`)

## 결론 요약

| 파트 | 판정 | 한 줄 |
|---|---|---|
| Part 1 — `completep_muon_a1` (α=1 + L⁻¹ 잔차 + Muon) | **CONDITIONAL ADOPT** (스케일 안정, 엄격한 증가는 아님) | 소형(L2,d32) lr 고정 전달에서 **유일하게 스케일 열화 ≈ 0**: loss Δ(L2→L16)=**−0.0001**(−0.0002 nats, 스케일 향상), Δ(d32→d128)=**−0.0077** (d64에서 −0.0129 최저), acc Δdepth −0.28pt/d64 +0.25pt(노이즈 내); 모든 (L≥4, d≥64)에서 4개 arm 중 최저 loss·최고 acc. 반면 `standard_sp`는 depth **+0.0246** nats·width **+0.1231** nats 열화(−2.8pt acc), `completep_adam_a1`(Muon 없음)은 depth에서 SP처럼 +0.0247 열화. **단, 작은 모델에서 이미 Bayes 바닥(loss≈1.05)에 포화되어 "더 크면 더 좋다"는 strict 증가는 입증 못 함** → 안정성만 입증. |
| Part 1 — lazy block | **ADOPT (진단)** | α=1/2(`muP_half`)는 깊이에 따라 블록 함수 변화가 `rel_change ~ L^-0.497`로 감소(깊은 블록이 덜 일함 = lazy), α=1(`completep_*`)은 `L^-0.003`으로 깊이 무관하게 일정(비-lazy). 잔차 상대노름 ρ도 α=1/2 `L^-1.425` vs α=1 `L^-1.485`. 깊은 블록 상대 기여 ρ는 L16에서 muP_half 0.15 vs completep_muon 0.18 (둘 다 초기블록 6.8~7.7의 ~1/40) — 절대적 "lazy" 진단은 함수 변화율로만 성립. |
| Part 2 — `moe_only_sparse` (거친 MoE top-k) | **CONDITIONAL ADOPT** | **90% 스킵(활성 10.42%=80/768 units)까지 정확도 손실 없음**: acc 0.851 [worst 0.806] (100% 0.809, 최고 25% 0.879). **98% 스킵(2.08%=16u, 거친 expert 입자 바닥)에서 0.343로 붕괴** → 이 토이에서 임계 희소도는 활성 10.4%~2.1% 사이. |
| Part 2 — `nestor_nested_sparse` | **REJECT (90~99% 스킵 구간)** / 100% 활성에서는 최고 | 100% 활성에서 **0.895 [0.889]** 로 coarse(0.809)·fine(0.684) 압도(동일 총 파라미터·동일 활성 768u). 그러나 스킵이 늘면 급락: 50% 0.770 · 25% 0.576 · **10.4% 0.317** · 1.17% 0.259 (worst 0.237). 원인: C=8열 중 K_c=1(10%)·K_c=2(25%)면 열 라우팅 attention이 토큰당 시퀀스의 1/8~2/8만 문맥으로 봄 → 직전 토큰(아핀 규칙의 핵심)을 못 봐서 23토큰 짧은 문맥에서 attention 기아. forgetting은 낮은 활성률에서 0.19~0.25로 작지만 정확도 자체가 붕괴(바닥효과)이며, 정확도가 맞는 100%에서는 0.692 vs coarse 0.676으로 우위 없음. |
| Part 2 — **`moe_fine_ema_route`** (사용자 추가 지시) | **CONDITIONAL ADOPT (미세 MoE 계열 내부)** | 같은 fine 체크포인트에서 **EMA(β=0.8)+히스테리시스 vs 단발 top-k**: 50% 0.751 vs 0.711(+4.0pt) · 25% 0.752 vs 0.662(**+9.0pt**) · **10.4% 0.728 vs 0.571 (+15.7pt)** · 2.08% 0.487 vs 0.341(+14.6pt) · 1.17% 0.204 vs 0.159. **라우팅 캐시 미스(토큰당 새 활성 유닛 비율) 0.11~0.21 vs 0.44~0.72 (60~75% 감소)**. 히스테리시스 δ 그리드(보정 시드100, 10%): β0.8 δ0→δ0.25→δ0.5 = acc 0.521→0.486→0.461, new/tok 14.0→5.1→2.7 (캐시-정확도 트레이드오프). 정직한 비용: **미세 입자(dff=4) 자체는 동일 활성 유닛의 거친 expert(dff=32)보다 ~10pt 낮음**(0.728 vs 0.851 @10.4%) — 작은 MLP 합은 넓은 MLP의 비선형 표현력을 잃음. |
| Part 3 — `keep_dynamic` (KEEP) | **CONDITIONAL ADOPT** | 50% 프루닝: **0.8472 [0.843]** = R56 정적 선택기(0.8471)와 동률, static_uniform(0.8414) 상회, dense 대비 보존율 **99.2%** (논문 "50%에서 ≥99%"와 일치). 75%: **0.7636 [0.743] vs static_uniform 0.7305 [0.677]** (+3.3pt, worst +6.6pt), 보존율 89.4% (논문 "75%에서 90~97%"에 근접). 90%: 0.4785(보존 56.0%), oracle 0.6349(74.3%) — **90% 스킵은 달성 못 함**. |
| Part 3 — `spare_alloc` (SPARE) | **REJECT** | 50% 0.812 vs 균일 static 0.841(−2.9pt), **75% 0.479 vs 0.731로 붕괴**: 층3 라우팅 엔트로피가 0.27~0.30으로 다른 층(0.49~0.58)보다 훨씬 낮아 정규화 R에서 W_3≈0.05 → 배분 `[30,30,30,6]`(3개 층이 expert 2개만 유지). 감쇠 변형(soft, W=0.5+0.5R)은 50%에서 동률(0.840)만 회복, 75%는 0.663으로 여전히 열세. |
| Part 3 — `keep_plus_spare` (직교 결합) | **REJECT (LOO 소거 실패)** | Leave-One-Out: SPARE를 빼면(=`keep_dynamic`) 50% **+1.1pt**, 75% **+29.6pt**, 90% **+5.8pt** 모두 향상. KEEP을 빼면(=`spare_alloc`) 75% +1pt, 90% +3.2pt 향상(50%는 −3.5pt). 즉 **어느 쪽을 빼도 대체로 더 좋아짐** → 결합 시너지 없음; soft-SPARE 결합도 50% 동률(0.8467 vs 0.8472), 75% −8.6pt. "축이 직교한다 ≠ 이득이 가산된다"(SPARE 자체가 순-음수). |
| 전체 | **CONDITIONAL_ADOPT** | P1 CompleteP+Muon 스케일 안정(엄격 증가 미입증) · P2 90% 스킵은 MoE-only에서 무손실, 99%는 미달성(Nestor REJECT, EMA 라우팅은 미세 MoE 내부 강한 캐시 인식 승리) · P3 KEEP 75%까지 유효, SPARE·결합 REJECT. |

---

## Part 1 — AutoP / CompleteP+Muon 스케일 단조성

### 1.1 과제·모델·arm

- 과제: 합성 in-context **lagged-copy + 2-successor Markov LM** (vocab 41 = 32 심볼 + BOS + 5 lag + 3 rate, T=31 입력, 본문 29 타깃 예측, cross-entropy). 헤더 `[BOS, lag∈{3..7}, rate∈{0,0.35,0.7}]`로 시퀀스마다 복사 지연·확률이 달라 induction/attention이 필요.
- 데이터: train 4096 (seed 2027) · val 1024 (seed 2028, 보고용) · calib-val 1024 (seed 2029, **lr 선택 전용**). 모든 시퀀스 토큰 단위 고유(누수 감사 §6.3).
- 모델: pre-LN transformer LM, H=4, FFN 4d, GELU, bias 없음. **grid: depth L∈{2,4,8,16} at d=32; width d∈{32,64,128} at L=2** (6점, L2d32 공통). 학습 800스텝, batch 32, AdamW(β 0.9/0.95), cosine+warmup 10%, grad clip 1.0. Muon: Nesterov recurrence+NS5 직교화, shape scale `sqrt(max(1, out/in))`.
- **AutoP/CompleteP 규칙** (paper eq.1, `m_d=d/32`, `L_m=L/2`):

| arm | 잔차 배율 | logit 배율 | hidden lr (AdamW) / Muon lr | hidden eps | optimizer |
|---|---|---|---|---|---|
| `standard_sp` | 1 | 1 | η | 1e-8 | AdamW |
| `muP_half` | `L_m^{-1/2}` | `1/m_d` | `η·m_d^{-1}·L_m^{-1/2}` | `1e-8·m_d^{-1}·L_m^{-1/2}` | AdamW |
| `completep_adam_a1` (절제: Muon 제거) | `L_m^{-1}` | `1/m_d` | `η·m_d^{-1}` | `1e-8·m_d^{-1}·L_m^{-1}` | AdamW |
| **`completep_muon_a1`** | `L_m^{-1}` | `1/m_d` | Muon `η_μ·m_d^{-1}` (깊이 인자 없음, α=1) + 비-hidden AdamW `η_a` | — | Muon + AdamW |

- init: SP는 `std=1/√fan_in`, μP/CompleteP는 base(d=32) fan-in 분산을 `1/m_d`로 나눔(fan-in 독립), emb/pos/head 0.02. attention 스케일은 모든 arm 공통 `1/√d_h`(논문의 μP `1/d_head` 규칙은 사용 안 함 — 한계 §6.1).
- **소형(L=2,d=32)에서 lr 튜닝 후 고정 전달** (`results/r60_p1_lr_calibration_2027-01-02.json`, 보정 시드 100, calib-val 2029): AdamW arm η=0.016 (grid 1e-3..3e-2 중 최적), `completep_muon_a1` η_μ=0.02, η_a=0.008 (4×3 grid). L2d32에서는 `standard_sp`/`muP_half`/`completep_adam_a1`이 동일 규칙이므로 동일 loss 1.0783.

### 1.2 결과 (시드 0/1/2, 800스텝, mean±std [worst seed])

| arm | L=2,d=32 | L=4,d=32 | L=8,d=32 | L=16,d=32 | d=64 (L2) | d=128 (L2) |
|---|---|---|---|---|---|---|
| `standard_sp` loss | 1.0813±.013 [1.0947] | 1.1038±.003 | 1.1070±.006 | 1.1059±.003 [1.1078] | 1.1652±.004 | 1.2044±.010 [1.2161] |
| `muP_half` loss | 1.0813 | 1.0839±.002 | 1.0875±.008 | 1.0840±.004 [1.0878] | 1.0652±.004 | 1.0808±.019 [1.1022] |
| `completep_adam_a1` loss | 1.0813 | 1.1039±.004 | 1.1050±.012 | 1.1060±.004 [1.1109] | 1.0652±.004 | 1.0808±.019 [1.1022] |
| **`completep_muon_a1` loss** | **1.0538±.002** | **1.0571±.002** | **1.0544±.008** | **1.0536±.003 [1.0574]** | **1.0409±.004 [1.0432]** | **1.0461±.004 [1.0498]** |
| `standard_sp` acc | 0.4893 | 0.4801 | 0.4787 | 0.4797 [0.4765] | 0.4694 | 0.4616 [0.4602] |
| `muP_half` acc | 0.4893 | 0.4876 | 0.4877 | 0.4873 [0.4853] | 0.4930 | 0.4896 [0.4845] |
| `completep_adam_a1` acc | 0.4893 | 0.4806 | 0.4805 | 0.4814 [0.4774] | 0.4930 | 0.4896 [0.4845] |
| **`completep_muon_a1` acc** | **0.4975** | 0.4949 | **0.4959** | **0.4947 [0.4939]** | **0.5000 [0.4995]** | **0.4969 [0.4946]** |

**스케일 기울기 (Δloss/Δscale, 음수=스케일 향상; Δacc/doubling, ≥0=단조 증가)**

| arm | depth Δloss(L2→L16)/시드 | depth Δloss/doubling 평균 | depth Δacc 단계 (2→4→8→16) | depth Δacc≥0 단계수 | width Δloss(d32→d128) | width Δloss/doubling | width Δacc 단계 (32→64→128) | width Δacc≥0 단계수 |
|---|---|---|---|---|---|---|---|---|
| `standard_sp` | **+0.0246** | +0.0082 | −0.0092,−0.0014,+0.0010 | 1/3 | **+0.1231** | +0.0616 | −0.0199,−0.0078 | **0/2** |
| `muP_half` | +0.0027 | +0.0009 | −0.0017,+0.0001,−0.0004 | 1~2/3 | −0.0005 | −0.0002 | +0.0037,−0.0034 | 1/2 |
| `completep_adam_a1` | **+0.0247** | +0.0082 | −0.0087,−0.0002,+0.0010 | 1~2/3 | −0.0005 | −0.0002 | +0.0037,−0.0034 | 1/2 |
| **`completep_muon_a1`** | **−0.0001** | −0.00004 | −0.0026,+0.0009,−0.0011 | 1/3 (노이즈 ±0.005 이내) | **−0.0077** | −0.0039 | +0.0024,−0.0030 | 1/2 |
| per-seed `completep_muon_a1` depth Δloss | −0.0013 / +0.0012 / +0.0002 | | | | | | | |
| per-seed `completep_muon_a1` width Δloss/doubling | +0.0034 / +0.0070 / +0.0011 | | | | | | | |

- **판정 기준 해석**: "스케일 단조성(Δacc/Δscale ≥ 0)"을 *열화 없음*으로 보면 loss 방향은 Δloss ≤ 0. `completep_muon_a1`은 depth에서 loss가 오히려 −0.0001 개선, width에서 d64 −0.0129·d128 −0.0077 개선(대비 기준 d32) → **스케일 열화 없음**(단, L2→L4에서 +0.0033 미세 상승, acc는 모든 인접 스텝이 노이즈 ±0.005 이내로 strict ≥0은 시드별 1/3~2/3). `standard_sp`는 확실히 음의 기울기(depth +0.0246, width +0.1231; acc worst −2.8pt), `completep_adam_a1`은 **Muon 없이는 depth 전달 실패**(SP와 동일 +0.0247) — 논문의 "CompleteP+AdamW control은 depth 전달 잘 못함"과 일치. `muP_half`는 depth 안정(+0.0027)이나 width가 비단조(d64 개선 → d128 후퇴).
- **matched-flops**: 같은 (L,d)에서 4 arm 파라미터·FLOPs 동일(예: L16d32 = 200,288 params, 398,464 선형 FLOPs/token · attention 포함 461,952). 승리 주장은 모두 동일 예산 비교(`candidate_flops==baseline_flops`, cap OK).

### 1.3 lazy-block (블록 활성 노름·함수 변화)

- rho_l = ‖잔차 분기 출력‖/‖블록 입력‖ (학습 후 val 128시퀀스 평균, 블록 평균), rel_change_l = ‖f_l(θ_T)−f_l(θ_0)‖/‖f_l(θ_0)‖ (논문의 함수 변화 lazy 지표, 학습된 블록 입력에서 평가).
- L16에서 블록별 rho: `muP_half` [6.78, 0.38, 0.22, 0.20, 0.19, 0.16, …, 0.14, 0.15], `completep_adam` [8.21, 0.22,…,0.14], `completep_muon` [7.71, 0.47, 0.30, …, 0.15, 0.18], `standard_sp` [70.7(!), 0.20,…,0.13] — 1번 블록이 거의 전부를 담당(SP는 초기 블록 rho 70.7로 폭주).
- 블록별 rel_change(L16): muP_half [3.28, 1.61, 1.34, …, 1.46, 1.44] vs completep_muon [6.02, 3.41, 3.04, …, 3.28, 3.51] (깊이 감소 없음) vs standard_sp [13.2, 3.15, …, 5.72, 4.42] (초기 블록 폭주).

| arm | γ_rel_change (y~L^-γ) mean±std [seeds] | γ_rho | 해석 |
|---|---|---|---|
| `standard_sp` | −0.011±.045 [0.033,−0.058,−0.008] | 0.442 | 깊은 블록 기능 변화 감소 없음(초기 블록 폭주로 상대적) |
| `muP_half` | **0.497±.040 [0.515,0.451,0.526]** | **1.425** | 깊이마다 블록 변화 ~L^-0.5, rho ~L^-1.43 → **깊은 블록이 점점 덜 일함(lazy)** |
| `completep_adam_a1` | −0.001±.058 | 1.382 | 기능 변화 깊이 무관 (비-lazy) — 그러나 loss 전달 실패 |
| **`completep_muon_a1`** | **0.003±.011 [0.011,−0.009,0.005]** | 1.485 | 기능 변화 깊이 무관 = **비-lazy** (논문 α=1 γ~0.24, α=1/2 γ~0.97 방향과 일치) |

### 1.4 Part 1 판정

- **`completep_muon_a1`**: **CONDITIONAL ADOPT** — 소형 lr 고정 전달에서 유일하게 스케일 열화 ≈ 0(모든 L≥4·d≥64에서 최저 loss·최고 acc, worst seed 포함 3/3), lazy 아님(γ≈0.003). 정직한 한계: (a) strict "더 크면 더 좋다"는 입증 못 함(과제가 L2d32에서 이미 포화, loss≈1.05 = Bayes 바닥 추정치), (b) L2→L4 미세 후퇴(+0.0033)와 width d64→d128 미세 후퇴(+0.0052) 존재, (c) acc 개선 폭은 노이즈(±0.005)와 동급.
- `standard_sp`: **REJECT** (스케일 열화: depth +0.025 nats, width +0.123 nats, acc −2.8pt, 초기 블록 rho 70.7 폭주).
- `muP_half`: width 비단조·깊은 블록 lazy → **REJECT (스케일 단조 아님)**, 단 depth 안정성은 있음.
- `completep_adam_a1`: **REJECT** — α=1만으로는 depth 전달 실패(Muon이 핵심; 논문 control과 일치). Muon vs AdamW 절제가 이 대세를 격리함.

---

## Part 2 — Nestor 중첩 조건부 희소화 100→1% 활성률 스윕 (+ `moe_fine_ema_route`)

### 2.1 세계·모델·동일 예산 설계

- 세계: 공유 알파벳 V=32 + 8 도메인 마커 토큰(총 40), 8개 아핀 규칙 `next=(a·x+b) mod 32`: (1,1),(3,1),(5,7),(9,11),(11,3),(13,5),(15,13),(17,19). **Task A={0..3}, Task B={4..7}**, seq_len 24 (23 예측). 평가는 도메인별 32시퀀스(태스크당 128) 고정 eval(seed 424242). **주의: 이 세계는 결정론적(노이즈 0)이라 가능한 시퀀스가 8×32=256개뿐 → eval은 입력공간 전수 열거**(§6.3).
- 모델 family (총 파라미터·유닛 동일): d=16, H=2, L=2, **1 unit = 미세 expert(dff=4) = 2·16·4=128 mults, 1 attention op = 8 units**, **총 768 units/층** (coarse 8+95×8=768 · fine 8+760=768 · nestor 8×(8+88)=768). 유닛당 비용을 동일(128 mults)하게 설계해 **동일 활성 유닛 수 = 동일 선형 FLOPs = 동일 논리 희소도**가 성립(단, 라우터·attention-score·바이트는 별도 표기).
- arm (모두 각 예산에서 **처음부터 학습**, 스테이지 A 180스텝 → B 180스텝, batch 16, lr 2e-3 AdamW cosine, 시드 0/1/2):
  - `moe_only_sparse`: dense attention(8u) + **95 거친 expert(dff=32, 8u씩)**, top-k 라우팅(renormalized softmax).
  - `nestor_nested_sparse`: **C=8열**, 각 열이 자기 attention(8u) + 자기 expert 88개(dff=4). 토큰이 top-K_c 열(renormalized gating, K_c=1→weight 1)을 고르고, 선택 열의 attention은 **그 열로 라우팅된 서브시퀀스에만** causal attention; 각 활성 열에서 top-K_e expert. 열 라우터 load-balance aux 0.01.
  - `moe_fine_ema_route`: dense attention + **760 미세 expert(dff=4)**. 라우팅 점수를 토큰 방향 EMA `ema_t=β·ema_{t-1}+(1−β)·z_t`(β=0.8)로 평활해 top-k 선택, 가중치는 선택 expert의 raw logit softmax. 추론 시 히스테리시스 δ(직전 활성 expert에 점수 보너스) 선택 가능.
  - `moe_fine_topk` (절제): **같은 fine 체크포인트**를 단발 top-k(EMA·히스테리시스 없음)로 평가.
- **스윕 = 각 예산에서 별도 학습 모델** (추론 시 절단이 아니라 학습 자체가 그 희소도 — Nestor 논문의 "equal compute & equal sparsity" 비교 방식):

| 라벨 | 활성 유닛(비율) | coarse k | fine k | nestor (K_c,K_e) | 선형 FLOPs/token/층 |
|---|---|---|---|---|---|
| 100 | 768 (100%) | 95 | 760 | (8,88) | 196,608 |
| 50 | 384 (50%) | 47 | 376 | (4,88) | 98,304 |
| 25 | 192 (25%) | 23 | 184 | (2,88) | 49,152 |
| 10 | 80 (10.42%) | 9 | 72 | (1,72) | 20,480 |
| 1 | **9 (1.17%)** (coarse는 **16u=2.08% 바닥**) | 1→16u | 1→9u | (1,1)→9u | 2,304 (coarse 4,096) |
| f16 | 16 (2.08%) (coarse 1% 바닥과 매칭) | — | 8 | (1,8) | 4,096 |

### 2.2 결과 (시드 0/1/2, Task A 학습 후 acc_A, mean±std [worst]; forget = acc_A(afterA)−acc_A(afterB))

| arm | 라벨(활성%) | acc_A | worst | loss_A | forget | acc_B(afterB) | new units/tok | miss rate |
|---|---|---|---|---|---|---|---|---|
| `coarse` | 100 (100%) | 0.8091±.028 | 0.7792 | 1.929 | 0.676 | 0.946 | 0.00 | 0.000 |
| `coarse` | 50 | 0.8637±.021 | 0.8465 | 1.816 | 0.703 | 0.951 | 19.79 | 0.052 |
| `coarse` | 25 | **0.8792±.012** | 0.8719 | 1.765 | 0.711 | 0.952 | 14.65 | 0.076 |
| `coarse` | 10 (10.42%) | 0.8512±.047 | 0.8060 | 1.815 | 0.707 | 0.948 | 6.89 | 0.086 |
| `coarse` | 1 (2.08% 바닥) | 0.3431±.006 | 0.3366 | 2.692 | 0.247 | 0.587 | 0.92 | 0.058 |
| `nestor` | 100 | **0.8953±.007** | 0.8889 | **1.737** | 0.692 | 0.955 | 0.00 | 0.000 |
| `nestor` | 50 | 0.7698±.035 | 0.7435 | 1.919 | 0.653 | 0.921 | 190.47 | 0.496 |
| `nestor` | 25 | 0.5756±.068 | 0.4997 | 2.147 | 0.488 | 0.722 | 146.77 | 0.764 |
| `nestor` | 10 | 0.3166±.005 | 0.3105 | 2.542 | 0.251 | 0.365 | 67.96 | 0.849 |
| `nestor` | 1 (1.17%) | 0.2591±.027 | 0.2374 | 2.772 | 0.188 | 0.300 | 1.91 | 0.213 |
| `nestor` | f16 (2.08%) | 0.3147±.017 | 0.2955 | 2.583 | 0.244 | 0.388 | 8.84 | 0.552 |
| `fine` (EMA) | 100 | 0.6841±.053 | 0.6260 | 2.090 | 0.533 | 0.905 | 0.00 | 0.000 |
| `fine` (EMA) | 50 | 0.7509±.026 | 0.7221 | 2.026 | 0.591 | 0.931 | 42.66 | 0.111 |
| `fine` (EMA) | 25 | 0.7518±.021 | 0.7320 | 2.027 | 0.598 | 0.929 | 31.72 | 0.165 |
| `fine` (EMA) | 10 (10.42%) | 0.7280±.029 | 0.6950 | 2.068 | 0.576 | 0.902 | 16.67 | 0.208 |
| `fine` (EMA) | 1 (1.17%) | 0.2040±.052 | 0.1444 | 2.924 | 0.117 | 0.327 | 0.55 | 0.061 |
| `fine` (EMA) | f16 (2.08%) | 0.4865±.061 | 0.4338 | 2.458 | 0.353 | 0.696 | 1.87 | 0.117 |
| *`fine_topk` 절제* | 50 | 0.7113 | — | — | — | — | 166.92 | 0.435 |
| *`fine_topk` 절제* | 25 | 0.6619 | — | — | — | — | 121.21 | 0.631 |
| *`fine_topk` 절제* | **10** | **0.5708** | — | — | — | — | 57.31 | 0.716 |
| *`fine_topk` 절제* | f16 | 0.3406 | — | — | — | — | 6.80 | 0.425 |
| *`fine_topk` 절제* | 1 | 0.1591 | — | — | — | — | 0.95 | 0.105 |

- **Nestor**: 100% 활성에서 최고(0.895 vs coarse 0.809, matched FLOPs 196,608) — 그러나 스킵에 취약(10.4%: 0.317 vs coarse 0.851). K_c=1일 때 열 attention 문맥이 시퀀스의 1/8(~2.9토큰)뿐이라 "직전 토큰 → 다음 토큰" 규칙을 풀 수 없음. 25% (K_c=2)에서도 0.576. → **90~99% 스킵 구간 REJECT**, 100% 활성 한정 ADOPT.
- **연속학습 망각**: 모든 arm이 100~10% 구간에서 심한 망각(0.53~0.71). Nestor의 forgetting이 낮은 구간(50% 0.653, 25% 0.488, 10% 0.251)은 **정확도 붕괴에 따른 바닥효과**(Task A를 거의 못 배운 상태)이며, 정확도가 동등한 100%에서는 0.692 vs coarse 0.676으로 차이 없음 → "Nestor가 덜 잊는다"는 주장을 이 토이에서는 지지하지 않음(정직).
- **`moe_fine_ema_route`**: 같은 체크포인트에서 EMA 라우팅이 단발 top-k를 전 구간에서 이기고(50% +4.0pt · 25% +9.0pt · 10.4% +15.7pt · 2.08% +14.6pt · 1.17% +4.5pt) **캐시 미스(토큰당 새 활성 유닛 비율)를 60~76% 감소**(0.111 vs 0.435 @50%; 0.208 vs 0.716 @10%; 0.117 vs 0.425 @2.08%). 히스테리시스 δ 그리드(보정 시드100, k=72, held-out calib eval seed 525252): β=0.8에서 δ 0→0.25→0.5: acc 0.521→0.486→0.461, new/tok 14.0→5.1→2.7 (보정 선택은 최고 acc인 δ=0; δ>0는 **캐시 절감 3~5× 대가로 −3.5~−6.0pt** 트레이드오프 곡선으로 보고). 정직한 비용: **미세 입자 자체가 손해** — 동일 활성 유닛에서 fine EMA(0.728 @10.4%) < coarse(0.851); dff=4 micro-expert 합은 dff=32 expert의 MLP 비선형 표현력을 못 냄(단, 2.08% 16u 매칭에서 fine EMA 0.4865 vs coarse 0.3431로 fine이 우세 — 거친 expert는 2개만 남으면 붕괴).

### 2.3 활성률/스킵률 vs FLOPs·바이트·지연 분리표 (Part 2, 전체 시퀀스 기준 아님: 단일 토큰·층)

| arm | 라벨 | **논리 활성 유닛%** | 스킵% | 선형 FLOPs/token/층 | 총 FLOPs 추정*(라우터+attn-score 포함) | 선형 FLOPs 비율(vs 100%) | 활성 가중치 바이트/token/층(fp32) | 실측 eval 시간(A 128시퀀스, s) |
|---|---|---|---|---|---|---|---|---|
| coarse | 100 | 100% | 0% | 196,608 | 200,416 | 100% | 393,216 | 0.074 |
| coarse | 50 | 50% | 50% | 98,304 | 102,112 | 50% | 196,608 | 0.164 |
| coarse | 10 | 10.42% | 89.6% | 20,480 | 24,288 | 10.4% | 40,960 | 0.064 |
| coarse | 1 | 2.08% | 97.9% | 4,096 | 7,904 | 2.1% | 8,192 | 0.019 |
| nestor | 10 | 10.42% | 89.6% | 20,480 | 23,648 | 10.4% | 40,960 | 0.288 |
| nestor | 1 | 1.17% | 98.8% | 2,304 | 5,472 | 1.2% | 4,608 | 0.081 |
| fine EMA | 10 | 10.42% | 89.6% | 20,480 | **45,568** | 10.4% | 40,960 | 0.269 |
| fine EMA | 1 | 1.17% | 98.8% | 2,304 | **27,392** | 1.2% | 4,608 | 0.024 |

\* 라우터(2·D·E/token)와 attention-score 항(4·D·(T+1)/2 ≈ 2,944 flops)을 포함한 해석적 추정. **핵심 분리**: 99% 스킵에서 선형 FLOPs는 1.2%까지 줄지만 **라우터(고정비용)가 총 FLOPs의 80~90%를 차지**(fine 1%: 선형 2,304 vs 라우터 24,320) — "논리 99% 스킵"을 "실측 99% 절감"으로 부르지 않는다. 실측 eval 시간은 파이썬 루프·호스트 부하(load avg 6~9)로 이론 절감과 무관하게 비단조(coarse 50%가 100%보다 느림) → 벽시계는 증거로 쓰지 않고 해석적 회계만 사용.

### 2.4 Part 2 판정

- `moe_only_sparse`: **CONDITIONAL ADOPT** — 90% 스킵까지 무손실(0.851 vs 0.809/0.879), 98%에서 붕괴.
- `nestor_nested_sparse`: **REJECT (90~99% 스킵)** · 100% 활성 **ADOPT** — 동일 예산에서 100% 활성 최고지만 희소화 취약, 짧은 문맥에서 열 라우팅 attention 기아.
- `moe_fine_ema_route`: **CONDITIONAL ADOPT** — 미세 MoE 내부에서 EMA+히스테리시스가 정확도·캐시 미스 모두 개선(같은 체크포인트 대조), 그러나 미세 입자 자체의 표현력 손실로 거친 MoE에는 못 미침; δ는 캐시-정확도 트레이드오프 손잡이.

---

## Part 3 — KEEP 동적 전문가 × SPARE 층별 엔트로피 차등 희소화 (Leave-One-Out)

### 3.1 세계·모델·보정 (training-free)

- 세계: Part 2와 같은 8 아핀 도메인(V=32+8, seq 24)이나 **확률적 리셋 토큰 15%**를 추가해 프롬프트 공간을 크게 함(§6.3). 프롬프트=토큰 0..10(11개, prefill 위치 0..10 무제한), 응답=토큰 11..23, **decode 정확도는 위치 11..22(토큰 12..23 예측)** 에서 측정.
- 모델: **4층 MoE LM d=64, H=4, E=32 experts/층, top-2, expert dff=32, 605,824 params**, 800스텝 batch 32 lr 2e-3, 시드 0/1/2 + 보정 모델 시드 100. eval 512시퀀스(도메인당 64, seed 777). dense decode acc **0.8543** (15% 노이즈로 천장 ≈0.877).
- 보정(모델별, 별도 보정 프롬프트 96개=도메인당 12, seed 90000+seed):
  - 정적 선택기(R56 계열): `f_e`(평균 게이트 가중) × `spec_e=8·max_d(도메인 share)`(도메인 집중도) × `n_e`(기여 노름 `E[g·‖f‖₂]`).
  - **SPARE**: 층별 평균 top-2 라우팅 엔트로피 `H̄_ℓ` → `R_ℓ=(H̄−min)/(max−min)` → `W_ℓ=max(R_ℓ,0.05)` → `m_ℓ=clip(round(λW_ℓ),0,30)` 이분법으로 `Σm_ℓ = round(s·128)`. (soft 변형: `W=0.5+0.5R`, 2:1 이내 감쇠 — 원문 밖 가드)
  - **KEEP**: prefill 활성률 `r_{p,j}=|X_j^p|/(2·11)` → ridge `T_ℓ∈R^{32×32}` (λ=0.05) 로 `√s_{p}` 예측 (`s_{p,j}`=decode 위치 `Σg·‖f‖` 정규화). 서빙: prefill은 full 모델로 `r_p` 관측 → `r_p T_ℓ` 상위 (32−m_ℓ)개 유지 → decode 라우터 마스크·재정규화.
  - 보정 관측: `H̄` 시드0 [0.527, 0.518, 0.514, **0.295**], 시드1 [0.560, 0.544, 0.527, **0.270**], 시드2 [0.533, 0.580, 0.493, **0.276**] — **4층(최상위)만 라우팅이 훨씬 집중**. ridge fit MSE 0.003~0.010.

### 3.2 결과 (시드 0/1/2, decode 정확도 mean±std [worst], 보존율=dense 대비)

| arm | 50% 프루닝 | 75% | 90% |
|---|---|---|---|
| `dense_full` | 0.8543 (1.000) | 0.8543 | 0.8543 |
| `static_uniform` (균일·빈도 선택) | 0.8414±.010 [0.835] (0.985) | 0.7305±.064 [0.677] (0.855) | 0.4696±.033 [0.449] (0.550) |
| `r56_freq_entropy` (균일·f×spec×n) | 0.8471±.007 [0.840] (0.991) | — | — |
| **`keep_dynamic`** (균일·KEEP) | 0.8472±.004 [0.843] (0.992) | **0.7636±.030 [0.743] (0.894)** | 0.4785±.038 [0.454] (0.560) |
| `spare_alloc` (SPARE 배분·정적 f×spec×n) | 0.8117±.028 [0.791] (0.950) | 0.4791±.045 [0.434] (0.561) | 0.4526±.055 [0.405] (0.530) |
| `spare_soft_alloc` (감쇠 배분·정적) | 0.8402±.015 [0.824] (0.983) | 0.6632±.033 [0.644] (0.776) | 0.4526±.055 [0.405] (0.530) |
| `keep_plus_spare` (KEEP×SPARE) | 0.8359±.008 [0.829] (0.978) | 0.4676±.027 [0.440] (0.547) | 0.4204±.047 [0.382] (0.492) |
| `keep_plus_soft_spare` | 0.8467±.004 [0.844] (0.991) | 0.6772±.032 [0.650] (0.793) | 0.4204±.047 [0.382] (0.492) |
| `keep_oracle` (진단: 실제 decode saliency) | 0.8543 (1.000) | 0.8513 [0.850] (0.996) | 0.6349±.025 [0.620] (0.743) |
| `spare_inverse_50` (역 엔트로피 배분 통제) | 0.8208±.013 [0.809] | — | — |
| `keep_random_50` (프롬프트별 무작위 통제) | 0.4783±.013 [0.464] | — | — |

- 시드별: `keep_dynamic_75` [0.798,0.743,0.750] vs `static_uniform_75` [0.802,0.677,0.712] → 2승1패이나 **worst seed +6.6pt**; `keep_plus_spare_75` [0.495,0.440,0.468] vs keep_dynamic 75 — 전 시드 열세.
- SPARE 배분(시드0): 50% `[22,21,20,1]`, **75% `[30,30,30,6]`**, 90% `[30,30,30,25]` — 75%에서 3개 층이 최대 제거(2 expert만 유지)로 붕괴; soft 75% `[28,27,27,14]`도 여전히 3개 층 4~5 expert만 유지. 시드 0/1/2 모두 동일 패턴.
- **Leave-One-Out (KEEP×SPARE)**: SPARE 제거(→keep_dynamic) 시 +1.1pt(50)/**+29.6pt(75)**/+5.8pt(90); KEEP 제거(→spare_alloc) 시 −3.5pt(50)/+1.1pt(75)/+3.2pt(90). → **결합은 어느 단독보다 낫지 않음(50%는 keep_dynamic과 동률 0.8472 vs 0.836; soft 결합 0.8467도 동률)** → LOO 소거 감사 실패, **REJECT**.
- KEEP vs oracle: 50% oracle=dense(1.000)를 0.992로 재현(거의 oracle), 75% oracle 0.851 vs KEEP 0.764(격차 8.7pt — 예측기 개선 여지), 90% oracle 0.635 vs KEEP 0.479(격차 15.6pt).
- 정직한 비용(프루닝 vs dense): KEEP 50% −0.7pt / 75% −9.1pt / 90% −37.6pt; `keep_dynamic_90` vs `static_uniform_90` 차이 +0.9pt는 margin 1% 미만(tie).
- KEEP은 90%에서 oracle조차 0.635(74%) — 이 토이에서는 **90% 스킵 자체가 천장 이하**(expert 32개·4층·top-2 구조에서 3~4 expert 유지).

### 3.3 Part 3 판정

- `keep_dynamic` (KEEP): **CONDITIONAL ADOPT** — 50% 99.2% 보존(R56 정적과 동률), 75%에서 static 대비 +3.3pt·worst +6.6pt(3시드 중 2승, worst 우위), oracle 75% 99.6%로 예측기 여지 확인; **90%는 미달성(보존 56%)**.
- `spare_alloc` (SPARE): **REJECT** — 이 토이에서 층별 엔트로피 이질성(최상위 층 0.27~0.30 vs 0.49~0.58)이 정규화 R에서 `W_3≈0.05`로 증폭되어 극단 배분([30,30,30,6]) → 붕괴. soft 감쇠도 50% 동률에 그침.
- `keep_plus_spare`: **REJECT** — Leave-One-Out에서 어느 쪽을 빼도 대개 더 좋음; "누구 vs 몇 개" 직교 개념은 성립하나 **한 축(SPARE)이 순-음수**여서 가산 이득 없음.

---

## 4. Anti-Soup 메커니즘 중복표 (실제 작동 원리 기준 사전 검증)

| 결합 후보 | 표면 이름 | 실제 작동 원리(결정 변수) | 겹침 판정 | 결과 |
|---|---|---|---|---|
| CompleteP α=1 × Muon | 파라미터화 × optimizer | α=1 = 잔차 배율·lr·eps의 깊이 스케일 지수; Muon = 은닉 2D 행렬 업데이트의 직교화(스펙트럼 정규화) | **직교** (스케일 지수 vs 업데이트 기하) | 두 축을 각각 절제(`completep_adam_a1`는 α=1만, `muP_half`는 α=1/2 lr) → α=1만으로 depth 전달 실패, Muon 결합 시 통과 |
| `nestor` 중첩 희소화 × MoE | 열 라우팅 attention × FFN top-k | 열 선택 = 문맥(어떤 토큰을 보는가)+attention 파라미터; expert 선택 = FFN 파라미터 | **직교하나 중첩(계층)** — 한 라우팅 결정이 둘을 함께 구동 | 100% 활성 이득, 희소화 시 attention 기아로 패배 |
| `moe_fine_ema_route` (미세화 × EMA) | 입자 세분화 × 라우팅 평활 | 미세화 = expert 입자 크기; EMA+히스테리시스 = 선택 시계열 평활(캐시 지역성) | **직교** (용량 입자 vs 선택 동역학) | 같은 체크포인트 절제(`fine_topk`)로 EMA 몫 격리: acc +4~16pt·미스 −60~76% |
| `KEEP` × `SPARE` | 동적 전문가 × 차등 희소화 | KEEP = 프롬프트별 **누구를** 남길지(전문가 정체성, 프롬프트 조건); SPARE = 층별 **몇 개**를 남길지(층 예산, 정적) | **직교**(정체성 vs 예산) | LOO에서 가산 이득 없음(SPARE 순-음수) → REJECT. 직교성만으로 결합 금지 |
| `KEEP`/`SPARE` × R56 정적 선택기 | — | SPARE의 층 내 선택기로 R56 정적 점수를 재사용(중복 선택 아님), KEEP 결합 시엔 선택기를 KEEP으로 교체 | 중복 아님(선택기 1개만 활성) | — |

---

## 5. 활성률/스킵률 vs FLOPs/바이트 분리표 (전 파트 공통 원칙)

| 파트 | 논리 지표(게이트가 실제로 고른 유닛 %) | 해석적 선형 FLOPs 비율 | 실측 바이트/지연 | 분리 결론 |
|---|---|---|---|---|
| P1 | — (희소화 아님; arm별 동일 100% 유닛) | arm 간 동일(동일 (L,d) 아키텍처) | — | 이 파트의 주장은 스케일 기울기이며 FLOPs 동등 비교(cap OK) |
| P2 | 표 §2.3: 100/50/25/10.42/[1.17 fine·nestor | 2.08 coarse] | 선형은 논리%와 일치(유닛 등가 설계), **총 FLOPs는 라우터·attn-score 포함 시 1.2%→총 12~14%**(fine 1%: 27,392/196,608=13.9%) | 활성 가중치 fp32 바이트는 논리%와 동일(유닛 등가); 실측 eval 시간은 비단조 | "99% 스킵"은 **선형 가중치 기준 논리적 수치**; 라우터는 스킵되지 않아 실제 절감은 작음 |
| P3 | expert 제거율 50/75/90% (**decode 전용**, prefill 무제한) | 토큰·층당 선형 FLOPs = attention 32,768 + router 4,096 + expert(top-2) 16,384 = 53,248 → expert 몫 0.308. 시퀀스 전체 절감 ≈ 제거율 × decode 토큰 비율(12/23=0.522) × 0.308: **50%→8.0%, 75%→12.0%, 90%→14.4%** (prefill·attention·router 불변) | decode expert 가중치 바이트만 제거율만큼 감소 | "90% 전문가 프루닝" ≠ "90% 전체 FLOPs/에너지 절감"; prefill·attention·router·embedding 그대로 |

---

## 6. kerna-harness v2.0.0 실행형 게이트

- `matched-flops --strict-budget-cap` (`results/r60_gate_matched_flops.json`): **ALLOW**, claims 93 (win 50, block 0, warn 0, info 0, **budget_cap_checked 50 / exceeded 0**), exit 0.
  - P1: 같은 (L,d) arm 간 파라미터·FLOPs 동일을 `candidate_flops=baseline_flops`로 명시(예: L16d32 선형 398,464 FLOPs/token), 스케일 열화 주장은 각 arm 최대 스케일 FLOPs로 매칭.
  - P2: 매칭 라벨(100/50/25/10)에서 선형 FLOPs 동일(196,608 / 98,304 / 49,152 / 20,480), 라우터·attn-score 차이는 총 FLOPs 표에 별도 기록. 16u 바닥 매칭 포함.
  - P3: 동일 총 유지 expert 예산(프루닝 50/75/90% → 유지 expert-units 64/32/13)으로 `candidate_flops=baseline_flops`. dense 대비 비용 주장은 candidate<baseline 예산(작은 쪽)으로 cap 통과.
  - 손실/무승 주장은 `REJECT_NO_WIN`/`REJECT_TIE_NO_WIN`으로 그대로 기록(예: nestor 50/25/10, fine vs coarse 10~50%, keep_plus_spare vs keep_dynamic).
- `crest-strict` (`results/r60_gate_crest_strict.json`): 93 eval → **52 STRICT_IMPROVE · 41 REJECT_TIE_NOISE · 0 REJECT_WORST_REGRESS** (exit 1). worst-seed 회귀 0건. margin: P1 loss 0.004/0.002, P1 acc 0.01/0.005, P2 0.02/0.01, P3 0.01/0.005.
- `leakage-audit` (train vs eval, `r60_gate_leakage_{p1,p2,p3}.json`): **p1** exact 0, near **38/512 (7.42%)** → BLOCK; **p2** exact **214/217 (98.6%)**, near 2 → BLOCK; **p3** exact 0, near **17/510 (3.33%)** → BLOCK.
  - §6.3 신규성 검사(`results/r60_leakage_novelty_check_2027-01-02.json`): p1 near 부분집합 loss 0.789 vs 신규 1.088 (완두콩끼리 비교하면 arm 격차 동일: completep 0.789/1.088 vs standard 0.790/1.149) — near 부분집합은 **모든 모델에 똑같이 더 쉬운 저엔트로피 copy-heavy 시퀀스**이므로 memorization 누수 아님(arm 순위 불변). p3 near 부분집합 decode acc 0.8627 vs 신규 0.8541 (+0.9pt, 노이즈 토큰이 적어 본래 쉬움; 3시드 전부 동일) — 누수 아님.
  - p2는 세계가 결정론적이어서 가능한 입력이 8도메인×32시작=256개뿐 → **eval이 입력공간 전수 열거**이며 학습이 그 분포를 반복 샘플한 것이라 exact 겹침은 구조적(일반화 추정이 아니라 "규칙을 전수에서 맞히는가" 테스트). p1·p3는 확률적 시퀀스로 공간을 키웠고, p1·p3의 near 겹침은 구조적 저엔트로피 문자열 때문임을 위 검사로 확인.
- 단위 테스트: `tests/test_core.py` **30/30 PASS** (3.55s) → `results/test_results_2027-01-02.json`.

## 6.3 누수 감사 상세
- p1 eval 512 중 38개가 train 1024 샘플의 어느 시퀀스와 token 3-gram Jaccard ≥0.8 (exact 0): lag=3·p_copy=0.7 같은 주기적 copy 시퀀스 충돌.
- p3 eval 510 중 17개 near (exact 0): 15% 노이즈가 한 번도 안 걸린 무노이즈 접두사 충돌.
- p2: 256개 가능 시퀀스 전수 중 eval 217개 고유, 그중 214개가 train 1024 샘플(고유 253개)에 exact로 존재.

---

## 7. 자가의심 감사 (self-doubt audit)

1. **Part 1 "스케일 단조성"의 진짜 의미**: 우리 과제(lagged-copy + Markov)는 L=2,d=32에서 이미 loss≈1.05(추정 Bayes 바닥 ~1.04)로 포화되어 **큰 모델이 더 좋아질 여지가 없다**. 따라서 입증한 것은 "CompleteP+Muon은 스케일 열화 없음(안정)", 실패한 것은 "스케일이 클수록 더 좋음(strict gain)"의 시연. 과제 난도를 높이거나(LAG 확대·2-hop 복사·vocab 확대) 학습 스텝을 줄여 미수렴 구간에서 재시험해야 strict 증가를 주장할 수 있다 — 다음 라운드 과제.
2. **Part 1 Muon vs α=1 분리**: `completep_muon_a1`의 우위는 α=1과 Muon의 결합 효과다. `completep_adam_a1`(α=1, AdamW)는 depth에서 SP처럼 실패(+0.0247) → Muon이 필수임을 보였으나, `muP_half`는 optimizer가 AdamW로 다르다(α=1/2 + Muon 절제는 없음). "α=1 vs α=1/2"의 순수 비교는 두 arm의 optimizer가 달라 confound — 논문의 "α=1+Muon vs α=1/2+Muon" 표를 우리는 재현하지 못했다(시간/예산).
3. **Part 1 lr 전달의 한계**: L=2에서 튜닝한 lr을 고정 전달했고, 논문은 "L≥4 프록시에서 튜닝 권장"이라 명시한다. 우리는 지시대로 L=2/d=32 base를 씀 — L=2 최적 lr이 깊은 모델에 약간 어긋날 수 있다(그럼에도 completep_muon은 depth에서 안정). 또한 attention scaling `1/√d_h` 공통 사용(μP의 `1/d_head` 미적용)과 weight decay(AdamW 0.01, Muon 0.01)는 논문 부록과 다를 수 있다.
4. **Part 1 σ(분산)**: 시드 3개뿐, acc 차이 0.25~0.5pt는 ±0.5pt std와 동급. loss 차이(0.02~0.05 nats)는 std(0.002~0.013) 대비 명확하나 acc는 노이즈 지배 → acc 단조성 주장은 "노이즈 내"로 한정.
5. **Part 2 Nestor 구현 충실도**: 원문은 블록 M층마다 1회 열 라우팅(M>1), C=8·K_c를 깊이 따라 3→8로 증가, gating은 선택 열 renormalized softmax. 우리는 M=1(층마다 라우팅), K_c는 예산별 고정, load-balance aux 0.01. 23토큰의 짧은 시퀀스에서 K_c=1/8이면 열 서브시퀀스가 ~2.9토큰 → attention 무력화는 구조적이므로 이 토이 결과는 "짧은 문맥·작은 C"에 한정. 긴 문맥(K=1024+)에서 Nestor가 이긴다는 원문 주장을 반박하지 않는다.
6. **Part 2 학습 예산**: 180스텝×2스테이지·batch 16·d=16으로 작아 dense 100%도 0.68~0.90에 머문다. coarse/nestor/fine의 100% acc 차이(0.809/0.895/0.684)는 아키텍처 훈련 난이도 차이(밀집 혼합의 최적화 난이도, 8열 앙상블 효과, 760 expert softmax dilution)도 섞여 있어 "순수 아키텍처 우열"로 읽으면 안 된다. 예산별 독립 학습은 원문 방식이지만 각 예산에서의 test-acc는 노이즈(±0.02~0.05)가 크다.
7. **Part 2 `moe_fine_ema_route` 공정성**: EMA 절제는 **같은 EMA-학습 체크포인트**를 단발 top-k로 평가한 것이라 "추론 시 EMA 이득"을 격리한다(EMA로 학습한 모델을 top-k로 평가하면 분포 이동이 있을 수 있어 EMA 이득이 다소 과대평가될 수 있음). 반대로 "거친 MoE vs 미세 MoE" 비교는 서로 다른 모델(파라미터 수 201k/223k, 사실상 동일)이며 미세 입자 손실(−10pt)이 granularity와 라우팅 난이도(760개 중 선택)를 함께 포함한다. EMA β·δ는 보정 시드100(별도 calib eval seed 525252)에서 고른 뒤 시드 0/1/2에 고정 — 평가 시드로 튜닝하지 않음.
8. **Part 2 "실질 메모리 효율"**: new units/token과 miss rate는 논리적 캐시 미스 카운트(활성 집합 차집합)이며 실제 하드웨어 캐시·대역폭 측정이 아니다. 실측 eval 시간은 호스트 부하(load avg 6~9)로 비단조여 증거로 쓰지 않았다.
9. **Part 3 SPARE 구현 민감도**: 원문은 `W_base=(R)^p`(p=1)과 선택기(EASY-EP/REAP)를 쓰며, 우리는 `max(R,0.05)` floor를 넣었다. floor가 `[30,30,30,6]` 극단 배분을 만든 주범일 수 있다(R=0이면 floor 없이도 W=0→m=0→나머지 3층이 30씩 채우고 6이 남아 유사한 극단). 즉 **엔트로피 이질성이 큰(0.27 vs 0.55) 4층 토이에서 정규화 R 증폭이 SPARE의 구조적 약점**이며, 48층 LLM처럼 다층 분포에서도 최상위/최하위 층 편중이 생길 수 있다 — 원문은 50%에서 큰 이득을 보고했지만 우리 토이는 층 수(4)와 top-2 상한(E−K=30) 때문에 75%에서 최대 제거 한계에 걸려 재현 실패. soft 감쇠 도입은 우리가 원문 밖에서 추가한 것임.
10. **Part 3 KEEP 예측기·프롬프트 구조**: KEEP predictor는 모델당 96개 보정 프롬프트로 ridge(λ=0.05 고정, 튜닝 없음). 프롬프트=11토큰·응답=12토큰으로 짧고 도메인 마커가 첫 토큰에 있어 prefill 라우팅이 도메인을 즉시 드러내 KEEP에 유리한 조건이다. 실제 LLM처럼 프롬프트가 길고 도메인 신호가 늦게 드러나면 KEEP 예측 난도가 커진다. oracle 75% 0.851 vs KEEP 0.764 격차는 예측기 개선 여지를 정직하게 남긴다.
11. **Part 3 15% 노이즈의 대가**: 프롬프트 공간을 키우려고 넣은 리셋 노이즈가 dense 천장을 0.877로 낮춰 보존율 곡선의 동적 범위를 줄였다(50%·75% 구간이 천장 근처). 노이즈 없는 결정론적 세계는 leakage-audit에 전수열거로 걸린다.
12. **최악 시드 정리**: P1 — completep_muon L16 loss worst 1.0574(시드1), acc worst 0.4939; standard_sp L2d128 worst 1.2161. P2 — coarse 10 acc worst 0.8060(시드1), nestor 10 worst 0.3105, fine EMA 10 worst 0.6950, fine_topk 10 0.5708. P3 — keep_dynamic_75 worst 0.7432(시드1), static_uniform_75 worst 0.6774(시드1). 모두 표·게이트 입력에 그대로 반영.
13. **게이트·수치 위생**: matched-flops는 93 claim 전부 `budget_cap_checked`(초과 0), crest-strict는 41건이 tie/noise로 정직 기각(무승 주장 포함). leakage-audit 3건 모두 BLOCK이나 사후 신규성 검사로 arm 순위 불변 확인. p1 loss 방향(`higher_is_better`) 집계 버그를 중간에 발견해 수정 후 재집계·재게이트했다(초기 잘못된 방향으로 만든 요약은 폐기).

---

## 8. 한계와 다음 단계

- **P1**: (a) 미수렴 구간 또는 난도 높은 과제(2-hop induction, vocab 64, LAG 3..12)로 "strict 이득" 재시험, (b) `muP_half + Muon` 절제로 optimizer confound 제거, (c) L≥4 프록시 튜닝 버전과 L=2 튜닝 비교, (d) μP `1/d_head` attention 규칙, (e) AutoP 자동 지수 유도(현재는 수동 규칙 표) — AutoP 논문의 자동화 부분은 재현하지 않음.
- **P2**: 긴 문맥(T≥128, C=8·K_c=3)과 M>1 블록에서 Nestor 재검증; Nestor의 열 attention이 문맥 기아 없이 동작하는 과제(다중 스트림 상호교차 도메인) 설계; `moe_fine_ema_route`는 dff를 8~16으로 키워 표현력 손실 완화 + EMA를 학습 시점부터 적응적 β로; continuous batching에서의 캐시 모델(활성 집합 상한 LRU)로 실측 캐시 미스 시뮬레이션; forgetting은 더 긴 스테이지·리허설(replay) 결합 필요.
- **P3**: 층 수 8~16과 E=64+에서 SPARE 재검증(최대 제거 상한여유 확보), SPARE의 엔트로피 이질성 대응(층별 신뢰구간·보정 강도 p<1) 원문 대비 절제, KEEP 예측기에 피처 추가(prefill saliency·길이), 90% 구간은 oracle 상한이 0.74이므로 90% 스킵은 이 모델 규모에서 불가능함을 명시.
- **Kerna C11 반영 후보**: (1) α=1 residual + Muon 직교화 업데이트 커널(스케일 전이 규칙 표), (2) EMA 라우팅+히스테리시스 선택기(캐시 지역성 목표)와 zero-fetch sparse expert 로더, (3) KEEP형 프롬프트별 유지 집합 + oracle 대비 gap 모니터링.

## 9. 재현

```bash
cd <당시 라운드 전용 작업 폴더>
./run_r60.sh   # Part1 lr-calib(4 shard) → grid(4 shard) → agg · Part2 EMA-calib → arm sweep → agg · Part3 train/calib/eval → agg · summary → gates → tests
```
개별: `python3 part1_autop.py --mode calib --steps 800 --shard i/4` → `--mode finalize` → `--mode grid --steps 800 --shard i/4` → `--mode agg --steps 800`; `python3 part2_nestor.py --mode data|calib|armrun|agg --steps 180`; `python3 part3_keep_spare.py --mode data|run|agg --steps 800`; `python3 build_summary.py`; `python3 novelty_check.py`; `python3 tests/test_core.py`. 게이트는 kerna-harness에서 `python3 -m kerna_harness matched-flops <summary> --strict-budget-cap --json --out ...` 등.

## 10. 산출물

- `results/R60_2027-01-02.md` (본 보고서)
- `results/r60_part1_agg_2027-01-02.json`, `results/r60_p1_lr_calibration_2027-01-02.json`
- `results/r60_part2_agg_2027-01-02.json`, `results/r60_p2_ema_calibration_2027-01-02.json`
- `results/r60_part3_agg_2027-01-02.json`
- `results/r60_summary_2027-01-02.json` (93 claims), `results/r60_crest_evals_2027-01-02.json` (93 evals)
- `results/r60_gate_matched_flops.json` (ALLOW, strict cap, 50/50 checked), `results/r60_gate_crest_strict.json` (52/41/0), `results/r60_gate_leakage_{p1,p2,p3}.json` (BLOCK×3), `results/r60_leakage_novelty_check_2027-01-02.json`
- `results/test_results_2027-01-02.json` (30/30 PASS)
- `results/data/p{1,2,3}_{train,eval}_samples.jsonl` (leakage-audit 입력)
- `results/runs/p1_*` (84 run: 4 arm×7 config×3 seed) · `p2cal_*` (30) · `p1cal_*` (30) · `p2_<arm>_<label>_s<seed>.json` (51) · `p3_seed{0,1,2,100}.json` (4, seed100은 보정 모델 4번째 검증 — 시드0/1/2 집계 제외)
- `results/ckpt/` 로컬 전용 체크포인트(`p1_*.pt`, `p2_*.pt`, `p3_moe_s*.pt`) — 외부 게시 0
- 코드: `common.py`, `part1_autop.py`, `part2_nestor.py`, `part3_keep_spare.py`, `build_summary.py`, `novelty_check.py`, `tests/test_core.py`, `pilots/*`, `run_r60.sh`, `README.md`

## 11. 최종 판정 요약

| 항목 | 판정 | 핵심 근거 |
|---|---|---|
| P1 `completep_muon_a1` | **CONDITIONAL ADOPT** | 스케일 열화 ≈0 (loss ΔL2→L16 −0.0001, Δd32→d128 −0.0077; 모든 L≥4·d≥64 최고), 비-lazy(γ=0.003); strict 증가는 미입증(포화) |
| P1 `standard_sp` / `completep_adam_a1` / `muP_half` | **REJECT** (단조 아님) | SP: depth +0.0246·width +0.1231 nats 열화·acc −2.8pt; α=1+AdamW: depth +0.0247; μP_half: width 비단조·lazy(γ=0.497) |
| P2 `moe_only_sparse` | **CONDITIONAL ADOPT** | 90% 스킵(10.42%, 80u) 0.851 [0.806] 무손실, 98%(2.08%, 16u) 0.343 붕괴 |
| P2 `nestor_nested_sparse` | **REJECT** @90~99% / ADOPT @100% | 100%: 0.895 최고; 50% 0.770 → 10.4% 0.317 → 1.17% 0.259; forgetting 우위 없음 |
| P2 `moe_fine_ema_route` | **CONDITIONAL ADOPT (미세 계열 내)** | 같은 체크포인트 대비 +4~+16pt, 캐시 미스 −60~76%; 거친 MoE 대비 −10pt(입자 표현력) |
| P3 `keep_dynamic` | **CONDITIONAL ADOPT** | 50% 0.8472[0.843] 동률·보존 99.2%, 75% 0.7636[0.743] vs static 0.7305[0.677] (+3.3pt), 90% 보존 56% |
| P3 `spare_alloc` | **REJECT** | 75% 붕괴 0.479 vs 0.731 (극단 배분 [30,30,30,6]); soft도 50% 동률만 |
| P3 `keep_plus_spare` | **REJECT** | LOO: SPARE 제거 시 +1.1/+29.6/+5.8pt, KEEP 제거 시 −3.5/+1.1/+3.2pt → 가산 이득 없음 |
| 게이트 | matched-flops **ALLOW** (strict cap, 93 claim/50 win/0 block/0 warn/50 checked) · crest-strict **52 STRICT / 41 TIE·NOISE / 0 WORST_REGRESS** · leakage **BLOCK×3** (구조적, 신규성 검사로 누수 아님 확인) | 정직 판정 |
| 비용/위생 | ₩0 로컬 CPU · 실행 시 네트워크 0 · 외부 리포 0 · PII 0 · 사설 지식베이스 0 · 체크포인트 로컬 전용 | — |
