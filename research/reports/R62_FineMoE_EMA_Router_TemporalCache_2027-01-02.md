# 🧬 R62 — 세분화 MoE × EMA 라우팅 (GGLR vs CoRM 1:1) · CECAR/PSR 시간 캐시 × Albus 테일 스킵 직교 LOO (타일 정렬 부분 활성화)

- **일자**: 2027-01-02 · **폴더**: 당시 라운드 전용 작업 폴더(본 리포에는 살균된 보고서만 수록) · **비용**: ₩0 로컬 CPU (런타임 네트워크 0, 외부 repo 수정 0, PII 0, private knowledge base 0)
- **체크포인트**: `results/ckpt/` 로컬 전용 (공개 push 없음)
- **요약**: `results/r62_summary_2027-01-02.json` (45 claims, 3 seeds 0/1/2 + worst seed, pilot seed 100)

> **먼저: 서브 메커니즘 겹침 행렬 (Anti-Soup Rule — 실험 전에 고정)**
>
> | A | B | A 서브 메커니즘 | B 서브 메커니즘 | 겹침? | 결정 |
> |---|---|---|---|---|---|
> | **GGLR** (`arXiv:2612.07026v1`, `gglr_ema_center`) | **CoRM** (EMNLP 2026, `corm_ema_contrast`) | EMA population mean/scale로 selector 입력 중심화·스케일 + selection-only bias | layer EMA reference state `x̄_t=(1−α)x̄_{t−1}+αm_t` 대비 contrastive score | **YES — 둘 다 layer-wise EMA 기준 상태로 라우팅 좌표를 재조정** | **1:1 head-to-head ONLY, 절대 stack 안 함** |
> | GGLR | `loss_free_bias` | EMA 중심화/스케일 + selection-only histogram bias | selection-only histogram bias, zero aux loss | PARTIAL — selection-only bias 성분 공유 | 동일 보정 `bias_gamma`로 1:1 비교해 EMA 중심화 델타 분리 |
> | `std_aux_bal` | EMA/bias 라우터들 | Switch-style aux balance loss | loss-free bias / EMA coordinates | NO — 직교 균형 메커니즘 | 공통 기준선(대조군), backbone·E·top-2·데이터 순서·FLOPs 동일 |
> | Part 1 승자 라우터 | **CECAR/PSR 시간 캐시** | 토큰별 expert 선택 | 연속 토큰 간 expert 가중치 상주(캐시 hit/miss, DRAM bytes) — 라우팅 로짓 불변 | NO — 직교 축 | LOO `-cache`로 합성 |
> | 승자 라우터/캐시 | **Albus 테일 스킵** | 누가 선택되는가 / 어디에 상주하는가 | 토큰당 몇 개 expert 슬롯을 dispatch하는가 (`p2 < τ=β/E`면 2번째 expert 스킵, floor p=1) | NO — 직교 축 | LOO `-tail_skip`으로 합성 |
> | 위 MoE 기제들 | **타일 정렬 블록 희소성** | 라우팅/캐시/테일 스킵 | E=32 = 4타일×8 expert, 타일 단위 활성/바이트 회계 | NO — 회계/측정 축 | 논리 희소성 %와 타일 바이트를 분리 보고; **SNN 스파이크 없음** |
>
> 합성은 오직 직교 3축: **[Part 1 승자 라우터] × [시간 캐시] × [테일 스킵] + LOO (`-router_ema`, `-cache`, `-tail_skip`)**.

---

## 1. 프로토콜 (3 seeds 0/1/2, pilot seed 100)

**월드 — 다중 도메인·이동 체제 토큰 스트림**
- `V_SYM=64` = 16개 도메인 × 4심볼(도메인 d는 4d..4d+3 소유 → 심볼이 도메인을 식별), 도메인 마커 64..79, `VOCAB=80`.
- 도메인 d마다 서로 다른 **2차 Z4 규칙** `s_{t+1} = (a_d·s_t + b_d·s_{t-1} + c_d) mod 4` (16개 서로 다른 (a,b,c), a 홀수). 세그먼트는 `[마커, 2개 부트스트랩 심볼, 이어서 규칙 궤적]` (L=4..12; 앞 두 심볼 전이는 미지도, L−2개 전이만 지도). `SEQ_LEN=48`.
- **이동 체제**: 학습 스트림은 16 페이즈(8개 hot pair 순환 ×2), 각 페이즈는 한 도메인 쌍이 세그먼트의 70%(0.35+0.35), 나머지 14개 도메인은 0.30/14≈0.0214. 평가 스트림은 8배치×32시퀀스 = 8 페이즈(hot pair 하나씩)로 페이즈마다 체제가 바뀜.
- 모델: 2-layer causal transformer, `d=32`, heads 2, FFN을 세분화 MoE로 대체 (`E=32, top-2, expert d_ff=24`), head는 V_SYM=64 로짓. 총 **117,056 params = 468,224 B fp32**. 모든 라우터 arm 동일 파라미터·동일 weight 바이트·동일 expert 활성 FLOPs(top-2×2층 = 12,736 FLOPs/token).
- 학습: AdamW lr 2e-3 wd 0.01 cosine warmup 100, batch 32, **2,000 steps**, 데이터 순서는 arm 간 동일(paired).

**파일럿 보정 (seed 100, 800 steps, `calib_batches(100)` 평가)** — `results/pilots_router_hp_2027-01-02.json`, `r62_pilot_hp_2027-01-02.json`
- `std_aux_bal`: `aux_coef=0.003` (0.3756 CE) · `loss_free_bias`: `bias_gamma=0.003` (0.3875) · `gglr_ema_center`: `ema_alpha=0.1` + `bias_gamma=0.003` (0.3757; 추가 α×γ 그리드 6점) · `corm_ema_contrast`: `ema_alpha=0.1` (0.3801).
- Albus 테일 스킵 `β` 보정 (seed 100, 승자 `std_aux_bal` 2,000-step 체크포인트, 사전 선언 규칙: `Δacc ≥ −0.005` & `ΔCE ≤ +0.02` 만족 중 최대 `logical_skip%`): **β=2.0 (τ=β/E=0.0625), logical skip 10.2%, Δacc −0.21pt, ΔCE +0.0019** → **채택**. 참고 공격적 β=3.0은 skip 36.9%지만 Δacc −1.72pt/ΔCE +0.042(규칙 초과), β≥4는 floor p=1 때문에 최대 50%에서 포화.

**회계 정의 (엄격 분리)**
- **논리 활성**: `dispatched expert slots / (E=32)` per layer/token — top-2 = **6.25%**. 테일 스킵 후 `logical_skip% = 1 − dispatched/2`.
- **타일 정렬**: E=32 = 4타일×`TILE_SIZE=8`; 토큰의 활성 expert가 걸린 타일 전체를 1회 fetch로 계산 (`tile_active_frac = 평균 활성 타일 수/4`), 타일 바이트 = 타일 수×50,944 B.
- **해석적 바이트**: fp32 expert 1개 = 1,592 params = **6,368 B**, 타일 1개 = **50,944 B**; top-2×2층 = **25,472 B/token**; dense 32 expert×2층 = **407,552 B/token**. 캐시 hit면 해당 fetch 0.
- **해석적 FLOPs**: 2×MAC, attn 22,528 + router(arm별 4,096/4,160/4,352) + dispatched expert 3,184/회 → `std_aux_bal` **39,360 FLOPs/token**.
- **루프라인**: 가정 대역폭 3.35 TB/s에서의 DRAM 하한(µs/token)과 arithmetic intensity(FLOPs/byte)만 계산. **하드웨어 MFU 아님, 실행 시간 실측 아님, GPU/CUDA 커널 미실행.**

---

## 2. Part 1 — 라우터 1:1 베이크오프 (E=32 top-2, 3 seeds)

| Router | val acc (mean [worst]) | val CE (mean [worst]) | 전역 최대 부하불균형 max/mean (mean [worst]) | min/mean | dead expert % | 도메인-전문가 NMI | purity | 도메인겹침 cos | 연속 expert-set Jaccard | 타일 활성 frac | FLOPs/token | 라우터 상태 B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **`std_aux_bal`** (승자) | **0.9452 [0.9424]** | **0.1711 [0.1791]** | **1.895 [2.073]** | 0.204 | 0.0% | 0.5093 | 0.4565 | 0.1462 | 0.2112 | 0.4442 | 39,360 | 0 |
| `loss_free_bias` | 0.9408 [0.9395] | 0.1841 [0.1852] | 2.313 [2.781] | 0.308 | 0.0% | 0.5143 | 0.4702 | 0.1327 | 0.2248 | 0.4414 | 39,424 | 256 |
| `gglr_ema_center` | 0.9368 [0.9332] | 0.1940 [0.2034] | 2.045 [2.310] | **0.466** | 0.0% | 0.5067 | 0.4647 | 0.1335 | 0.2230 | 0.4366 | 39,616 | 768 |
| `corm_ema_contrast` | 0.9415 [0.9399] | 0.1797 [0.1802] | 2.181 [2.417] | 0.004 | **4.17%** | 0.5112 | 0.4505 | 0.1597 | 0.2324 | 0.4433 | 39,424 | 256 |

- **승자 = `std_aux_bal` (기준선 aux-loss 라우터)** — 정직한 음성 결과: 동일 active FLOPs/바이트에서 어떤 EMA 라우터도 표준 aux-loss 라우터를 acc/CE/최대 불균형에서 이기지 못했다.
- **GGLR vs CoRM 1:1 (스택 없음)**: CoRM이 CE 0.1797 < GGLR 0.1940, acc 0.9415 > 0.9368; GGLR은 최소부하 0.466으로 가장 고르게 퍼지지만 (dead 0%) 정확도가 낮다. CoRM은 bias가 없어 **dead expert 4.17%**(최대 6.25%)·최소부하 0.004·부하 CV 0.538로 붕괴 경향.
- **EMA 중심화 분리(GGLR vs loss_free_bias, 동일 γ=0.003)**: GGLR이 acc −0.40pt / CE +0.0099 / max/mean은 오히려 2.31→2.04 개선·min/mean 0.308→0.466 — "고르게 퍼뜨리지만 정확도는 손해".
- **매칭 FLOPs 패리티**: 39,360 (std) / 39,424 (loss_free, CoRM) / 39,616 (GGLR) — 최대 **+0.65%** (EMA/bias 연산 오버헤드만). 활성 expert FLOPs는 arm 간 완전 동일.
- **전문성/겹침**: 모든 arm이 부분적 도메인 특화 (NMI ~0.51, purity ~0.45-0.47, 도메인 간 expert 사용 cosine ~0.13-0.16). 연속 expert-set Jaccard ~0.21-0.23 (심볼이 매 토큰 바뀌어 라우팅 세트가 회전). 페이즈별 acc 범위: std 0.913–0.981, gglr 0.900–0.979 등 hot-pair 체제에 따라 변동.

---

## 3. Part 2 — 시간 캐시 × 테일 스킵 직교 축 + LOO (승자 `std_aux_bal`, τ=0.0625, 3 seeds)

| Arm | val acc mean [worst] | val CE mean [worst] | 논리 skip % | active FLOPs/token | 분석 bytes/token (nocache→cache) | 절감 vs top-2 / dense | 캐시 hit (cap8 LRU / reuse-pred 박제) | 타일 활성 frac | 타일 bytes/token (nocache→tilecache) | 부하 max/mean |
|---|---|---|---|---|---|---|---|---|---|---|
| `cecar_temporal_cache` (캐시만) | 0.9452 [0.9424] | 0.1711 [0.1791] | 0.00% | 39,360 | 25,472 → **8,500** | 66.6% / 97.9% | **0.666** / 0.271 | 0.4442 | 203,778 → 82,531 | 1.895 |
| `albus_tail_skip` (스킵만) | 0.9427 [0.9371] | 0.1773 [0.1898] | **11.06%** [12.89%] | **37,951** | 25,472 → 22,654 | 11.1% / 94.4% | 0 (캐시 없음) | 0.4012 | 181,227 → 71,762 | 1.977 |
| **`full_orthogonal_combo`** | 0.9427 [0.9371] | 0.1773 [0.1898] | **11.06%** [12.89%] | **37,951** | 25,472 → **7,421** | **70.9% / 98.2%** | **0.672** / 0.291 | 0.4012 | 181,227 → 71,762 | 1.977 |
| `minus_router_ema` (CoRM 스왑) | 0.9397 [0.9381] | 0.1832 [0.1836] | 13.15% [13.84%] | 37,750 | 25,472 → 6,382 | 74.9% / 98.4% | 0.712 / 0.308 | 0.3919 | 176,988 → 66,152 | 2.362 |

**캐시 용량/정책 스윕 (full combo, 3-seed mean hit / bytes per token)** — `expert_cap_sweep`
| cap experts/layer | LRU hit | LRU bytes | reuse-pred hit | reuse-pred bytes |
|---|---|---|---|---|
| 2 (6.25% E) | 0.227 | 17,520 | 0.084 | 20,756 |
| 4 (12.5%) | 0.498 | 11,374 | 0.147 | 19,330 |
| **8 (25%, 채택)** | **0.672** | **7,421** | **0.291** | 16,061 |
| 16 (50%) | 0.830 | 3,857 | 0.586 | 9,385 |

타일 캐시(4타일 중 cap): cap1 LRU 0.266 hit / 132,978 B; cap2 LRU **0.604** / **71,762 B** (reuse-pred 0.535). 상주 바이트: expert cap8 = 101,888 B, tile cap2 = 203,778 B.
- **LRU ≫ CECAR 재사용거리 예측기 (음성)**: 체제가 바뀌는 스트림에서 재사용 간격 EMA 예측기는 오래된/새 항목 우선순위에서 thrash하여 27-29% hit에 그침 (순수 LRU 67%). primary 캐시 정책은 검증된 LRU 채택, reuse-pred는 박제로 보고.
- **다음 토큰 expert 예측률 (short moving-average window, 다음 토큰 활성 슬롯이 직전 W토큰 활성 집합에 있었던 비율)**: W=1 **22.8%**, W=4 **58.9%**, **W=8 65.8%** [worst 65.6%], W=16 **72.3%**; W=8 빈도 상위 top-2 예측기의 슬롯 커버리지 26.3%, 완전집합 일치 13.2%. 논문(~90%)보다 낮음 — 16도메인×4심볼로 토큰마다 expert 세트가 회전하기 때문; 짧은 창(W=4→8→16)이 단조 증가하는 완만한 국소성.
- **테일 스킵 캘리브레이션 그리드(seed 100)**: β=1.0 skip 0.2% (ΔCE −0.0001), **β=2.0 skip 10.2% (Δacc −0.21pt, ΔCE +0.0019)** ← 채택, β=3.0 skip 36.9% (Δacc −1.72pt, ΔCE +0.042), β=4.0 47.4% (−2.80pt, +0.074), β≥6 50% 포화(floor p=1).
- **LOO (full 기준 델타, mean over 3 seeds)**
  | LOO | 대응 arm | Δacc | ΔCE | Δbytes/token | ΔFLOPs/token | Δ부하불균형 |
  |---|---|---|---|---|---|---|
  | `-router_ema` (승자→CoRM) | `minus_router_ema` | **−0.305pt** | **+0.0059** | −1,040 (skip 13.1%로 더 많이 건너뜀) | −201 | **+0.385 (악화)** |
  | `-cache` | `albus_tail_skip` | 0 | 0 | **+15,232** | 0 | 0 |
  | `-tail_skip` | `cecar_temporal_cache` | **+0.252pt** | **−0.0062** | +1,079 | **+1,409** | −0.082 |
  - 라우터 축: 승자 `std_aux_bal`이 정확도·CE·부하균형 모두 우수 (단 full vs CoRM CE 차이는 worst seed 역전으로 **REJECT_WORST_REGRESS** 정직 표기). 캐시 축: 정확도 중립, 바이트만 크게 절감. 테일 스킵 축: 논리 skip 11%·FLOPs −3.5%·캐시 포함 바이트 −2.5 KB/token을 위해 정확도 −0.25pt/CE +0.006를 지불.

**논리 희소성 vs 해석적 루프라인/바이트 (혼동 금지)**
- 논리 skip% = **11.06%** (top-2 슬롯 중 미dispatch 비율, 정확한 카운트) — 타일 활성 frac 44.4%→40.1%와 **다른 양**이며, 타일 단위로는 2 expert가 서로 다른 타일에 걸리는 경우가 많아 논리 절감 11%가 타일 절감 ~10%p (44.4→40.1% 타일 활성 = 타일 바이트 181,227 B, top-2 nocache 203,778 B 대비 −11.1%).
- 캐시만: 분석 DRAM bytes/token 25,472→8,500 (**−66.6%**, top-2 대비), dense 32-expert fetch 407,552 B 대비 −97.9%; full combo 7,421 B/token (**−70.9%** vs top-2, **−98.2%** vs dense).
- 해석적 arithmetic intensity: cache 4.63, full 5.12, minus_router 5.92 FLOPs/byte; 가정 3.35 TB/s에서 DRAM 하한 **2.54 / 2.22 / 1.90 µs/token** — **분석적 하한일 뿐 MFU·실측 wall-clock 아님**. 어떤 수치도 SNN 스파이크/실제 하드웨어 속도 향상으로 주장하지 않는다.

---

## 4. 검증 · 게이트 · 산출물

- **kerna-harness v2.0.0 `matched-flops --strict-budget-cap`**: **ALLOW** — claims 45, win 18, block 0, warn 0, budget_cap_checked 5, exceeded 0 (`results/r62_gate_matched_flops_2027-01-02.json`).
- **`crest-strict`**: 45 evaluations = **18 STRICT_IMPROVE / 26 REJECT_TIE_NOISE / 1 REJECT_WORST_REGRESS** (worst-seed honest veto: full vs minus_router_ema CE) (`results/r62_gate_crest_strict_2027-01-02.json`).
- **`leakage-audit`**: **CLEAN** — train 256 / eval 256 samples, exact 0 / near 0 / total 0 (`results/r62_gate_leakage_p1_2027-01-02.json`).
- **단위 테스트**: `tests/test_core.py` **125/125 PASS** (`results/test_results_2027-01-02.json`).
- **원자료**: `r62_part1_agg_2027-01-02.json`, `r62_part2_agg_2027-01-02.json`, `r62_summary_2027-01-02.json`, `r62_crest_evals_2027-01-02.json`, `pilots_router_hp_2027-01-02.json`, `pilots_router_hp_gglr2_2027-01-02.json`, `r62_pilot_hp_2027-01-02.json`, `r62_pilot_tail_calibration_2027-01-02.json`, `results/runs/`, `results/data/`, `results/ckpt/` (로컬 전용).
- **재현**: `./run_r62.sh` (로컬 CPU, ₩0, 런타임 네트워크 0).

## 5. 판정 및 정직한 한계

- **판정**: `CONDITIONAL_ADOPT` — Part 1은 `std_aux_bal` 승리 (EMA 라우터 GGLR/CoRM 모두 패배; 겹침 규칙대로 1:1만, stack 없음). Part 2는 캐시 **ADOPT for analytic bytes** (LRU cap8 hit 0.666, −66.6% expert bytes, 정확도 동일), Albus 테일 스킵 **CONDITIONAL ADOPT** (logical skip 11.06%, acc −0.25pt/CE +0.006), EMA 라우터 스왑 LOO는 정확도·CE·부하균형 모두 손해.
- **한계**: (1) 합성 소형 월드(d=32, 117k params, 2,000 steps)에서 GGLR/CoRM 구현은 논문 서술 수준의 재현(인용된 1.79B 결과 재현 아님)이며, EMA 라우터의 패배가 실규모에서도 일반화된다고 주장하지 않는다. (2) 캐시/테일 스킵은 추론 시뮬레이션·해석적 바이트이며 GPU DRAM 실측·CUDA 커널·MFU·wall-clock은 측정하지 않았다. (3) W=8 predictability 65.8%는 논문 90%보다 낮다(작은 도메인 알파벳/토큰별 회전). (4) reuse-distance 예측 캐시는 LRU보다 크게 나빠 채택하지 않았다. (5) 타일 정렬 회계는 TILE_SIZE=8 고정 1점이며 다른 타일 크기/커널 스케줄링은 미탐색. (6) 모든 수치는 3 seeds + worst seed이며 seed 표본이 작다.
