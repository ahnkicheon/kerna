# 🧠 R53 — Beyond TTT (Stability-Aware LR + AdaWrite + Rank-Collapse Monitor) + Beyond S2LMem (Version-Aware SLC + Explicit Correction Pairs)

- 날짜: 2027-01-02 (KST) · 격리 폴더: 당시 라운드 전용 작업 폴더(본 리포에는 살균된 보고서만 수록)
- 비용: ₩0 (로컬 CPU, numpy만), 실행 시 네트워크 0, 외부 리포 수정 0 (비공개 운영 로그에 R53 1줄만 추가), PII 0, 사설 지식베이스 0
- 가중치/체크포인트: `results/ckpt/*.npz` 로컬 전용 (외부 게시 0)
- 3시드 `0/1/2` paired mean±std + worst seed, 자가의심 감사 포함
- 원칙: 논문 기법을 **기준선**으로 구현하고, 원문을 넘어서는 개선 변형을 동일 파라미터/FLOPs 예산으로 1:1 대결

근거 논문(2027-01-02 애드덤 노트):
- `2612.50590` Stability-Aware TTT LR (chunk key 곡률 `λmax(KᵀW K)`에서 해석적 내부 학습률)
- `2612.48634` AdaWrite (적응형 쓰기 깊이 라우팅, 반복 채움 청크에서 deep 쓰기 스킵)
- `2612.29065` Deep TTT Stability (발산·조용한 랭크 붕괴: 손실이 숨기고, 상태 rank가 신호; 참여비 `pr(W)=(Σs²)²/Σs⁴`)
- `2612.48083` S2LMem (단기+장기 product-key content-addressable memory, 빈도 기반 보호 `SLC` α 사다리)
- `2612.51103v1` Forgetting Is the Easy Part (구 사실 생략만으로는 변경을 못 가르침 → 명시적 교정 쌍 필요)


- **Kerna 반영 (v1.43.0)**: 컴파일러·런타임 변경 없음(연구 보고서로만 수록). 같은 릴리스의 순수 C11 `RegLUT` 배치/prefill 커널(`runtime/kerna_reglut.h`, `kerna_reglut_*`)은 R53이 검증한 것과 같은 5-trit 1.600 b/w LUT 컨테이너(`runtime/kerna_lut_mm.h`의 `lut_mat_t`)를 소비한다.

---

## Part 1 — Beyond TTT

### 1.1 세계와 과업 (장문 니들 / 반복 채움 회상)

- 64청크 × C=16 토큰, 키/값 차원 D=DV=48 (단위 벡터). 청크 단위 anchored TTT 선형 fast-weight 스택 L=4층
  (층별 상태 `W_l ∈ R^{48×48}`, 총 9,216 fast-weight 파라미터; 느린 쓰기 게이트 `σ=0.10` 모두 공통:
  `θ_t = σ·λ_base`).
- **반복 채움 청크**: 동일한 filler 키→값 쌍을 16회 반복 → 청크 키 헤시안 `λmax(Kᵀ diag(w) K) ≈ 15.9`
  (곡률 큼, 안정 학습률 상한 작음).
- **니들 청크**: 니들 토큰 1개(단위 값) + 서로 다른 저정보 distractor 15개(키는 단위, 값 노름 0.2) →
  `λmax ≈ 1.9~2.1` (곡률 작음, 안정 학습률 상한 큼). 즉 청크 간 곡률이 ~7.6배 차이.
- 니들 키: **hot 6개 × 4회 방문**(초기 + 값 개정 3회), **cold 4개 × 1회 초기 방문** → 장문 스트림에서
  오래된 cold 니들의 붕괴/망각을 측정. 스트림 후 **6청크 저장 프로브**(새 쌍 6개 쓰기→회상)로 용량 측정.
- 감쇠 게이트 `α=0.001/토큰` (`P=(1-α)^C=0.9841`).
- 읽기: 층 평균 상태 `W̄=mean_l W_l`, 질의 `o=W̄ q`, 후보 값 프로토타입(16개: hot 6×3값 + cold 4)에 대한 cosine argmax.
- 시드별 8개 시퀀스(총 24 시퀀스/arm, 시드별 192 니들 질의).

### 1.2 Arm 정의 (구현 충실도)

| arm | 내부 LR | 쓰기 깊이 | 랭크 모니터 | 비고 |
|---|---|---|---|---|
| `ttt_fixed_lr` | 고정 `θ_eff=σ·λ_base`. held-out seed 100 그리드에서 **최대 calibration recall**(무발산) 선택 → `θ_eff=0.12` (λ_base=1.2) | dense L=4 | 없음 | 논문 TTT의 "coarse grid에서 가장 큰 안정값" 관행. caliber 선택은 seed 100만 사용 |
| `ttt_analytic_lr` | `2612.50590` 식(13): `λ_[k] = c(1+P)/2 / λmax(Kᵀ diag(w) K)`, c=1.9, `θ_eff=σ·λ_[k]`. λmax는 10회 power iteration | dense L=4 | 없음 | 감쇠 게이트 포함 형태. `c`·P 정의는 원문 그대로 |
| `ttt_adawrite` | 고정 `θ_eff=0.12` | **AdaWrite 라우터**(GTCF 학습) | 없음 | `2612.48634`: 청크별 per-layer early-exit 게이트; exit 시 상위 층 fast state 보존(변경 없음). 라우터는 full-depth teacher의 최대토큰 반사실 이득(gain>τ=0.15) + 계산 페널티 라벨로 logistic gate 학습(보정 시드 100, 8 seq) |
| `ttt_analytic_adawrite` | 해석적 LR | AdaWrite | 없음 | 절제(ablation) |
| **`ttt_analytic_adawrite_rankguard`** | 해석적 LR | AdaWrite | **있음** | **원문 초월 후보**: `2612.29065`의 상태 랭크 붕괴 모니터. `MONITOR_EVERY=2`청크마다 층별 low-cost 랜덤 스케치(r=6)로 참여비 `pr_est` 추정(정확 SVD 대비 저비용); `pr_est < 0.25·r`이면 붕괴 판정 후 **직교 리프레시**(polar factor 방향으로 β=0.5 블렌드: 특이값 균등화) + 소량 직교 노이즈 주입(0.01). 모니터·리프레시 FLOPs 전부 계상 |

- 라우터: 입력특징은 **층0 상태만** 사용(모든 arm에서 매 청크 갱신 → teacher/student 분포 일치) — 평균/최대 잔차, 청크 키 평균 cosine, 잔차>0.1 비율, log λmax(6차원). 청크별 continue 임계값은 등급형 `[0.50, 0.60, 0.70]`.
- FLOPs: 해석적 MAC × 2 (공유 헤시안, 층 쓰기 `W S_w`, power iteration, 라우터 특징/점수, 랭크 모니터 스케치, 리프레시 SVD 포함 전부). 라우터 오프라인 학습·데이터 생성은 prefill FLOPs에서 제외(고정 비용).
- `slots`/`σ` 등 하이퍼파라미터는 held-out calibration(seed 100, 8 seq)에서만 선택: `SIGMA` sweep {0.05,0.08,0.10,0.125,0.15,0.20,0.25} → **0.10** 선택(`r53_p1_calib_sigma_2027-01-02.json`). 평가 시드 0/1/2는 튜닝에 미사용.

### 1.3 결과 (평가 시드 0/1/2, 24 시퀀스/arm, mean±std [worst seed])

| arm | latest_recall ↑ | cold_recall ↑ | hot_latest ↑ | stale_rate ↓ | storage_acc ↑ | eff_rank(pr) ↑ | prefill FLOPs | speedup vs dense | depth mean |
|---|---|---|---|---|---|---|---|---|---|
| `ttt_fixed_lr` | 0.588±0.038 [0.550] | 0.146 [0.094] | 0.882 [0.854] | 0.046 [0.050] | 1.000 | 1.67 | 74.83M | 1.000 | 4.00 |
| `ttt_analytic_lr` | 0.617±0.044 [0.575] | 0.250 [0.188] | 0.861 [0.833] | 0.058 [0.063] | 0.993 | 1.64 | 81.29M | 1.000 | 4.00 |
| `ttt_adawrite` | 0.758±0.007 [0.750] | 0.448 [0.438] | 0.965 [0.958] | 0.021 [0.025] | 1.000 | 11.64 | 61.78M | 1.211 | 2.46 |
| `ttt_analytic_adawrite` (abl) | 0.763±0.033 [0.738] | 0.542 [0.500] | 0.910 [0.896] | 0.054 [0.063] | 1.000 | 12.03 | 63.35M | 1.283 | 2.55 |
| **candidate** | **0.800±0.033 [0.775]** | **0.656 [0.625]** | 0.896 [0.875] | 0.058 [0.075] | 1.000 | **12.39** | 70.03M | 1.161 | 2.56 |

- 시드별 `latest_recall` (candidate): `[0.7875, 0.7750, 0.8375]`; ablation `[0.7375, 0.7500, 0.8000]`; adawrite default `[0.7500, 0.7625, 0.7625]`; fixed dense `[0.5875, 0.5500, 0.6250]`; analytic dense `[0.6125, 0.5750, 0.6625]`. **3/3 시드에서 candidate > ablation/adawrite/fixed/analytic**.
- cold_recall 시드별 candidate `[0.656, 0.625, 0.688]` vs ablation `[0.500, 0.531, 0.594]` vs adawrite `[0.438, 0.438, 0.469]` vs analytic dense `[0.250, 0.188, 0.313]`.
- **랭크 궤적**: dense arm들은 장문 반복 채움에서 `eff_rank_final≈1.6`로 붕괴(48차원 중 ~1.6 방향만 에너지 지배; 손실은 filler 청크에서 계속 ~0이라 "조용한 붕괴"). 라우팅 arm은 심층층이 니들만 받아 `pr≈11.6~12.4` 유지. rankguard는 층별 스케치에서 붕괴(주로 층0)를 감지해 평균 2.9회/시퀀스 리프레시 → pr 12.03→12.39, cold 0.542→0.656.
- **FLOPs 내역 (MAC 기준, candidate)**: shared_hessian 5.16M + analytic_lambda 3.23M + router_features 2.69M + layer_write 20.63M + rank_monitor 2.02M + guard_refresh 1.29M = 35.02M MAC = **70.03M FLOPs** (ablation 63.35M의 +10.5%, 기본 AdaWrite 61.78M의 +13.3%, dense analytic 81.29M의 −13.9%).
- **발산 스트레스** (같은 설계를 C∈{16,24,32,64}로 재청킹, 각 6 run; 발산=비유한 또는 상태 노름>1e3):

| arm | C=16 | C=24 | C=32 | C=64 | 총 발산 |
|---|---|---|---|---|---|
| `ttt_fixed_lr` | 0/6 | 6/6 | 6/6 | 6/6 | **18/24 (75%)** |
| `ttt_analytic_lr` | 0/6 | 0/6 | 0/6 | 0/6 | **0/24** |
| `ttt_adawrite` (fixed LR) | 0/6 | 6/6 | 6/6 | 6/6 | **18/24 (75%)** |
| `ttt_analytic_adawrite` | 0/6 | 0/6 | 0/6 | 0/6 | **0/24** |
| **candidate** | 0/6 | 0/6 | 0/6 | 0/6 | **0/24** |

- **matched-FLOPs 라우팅 기준선** (candidate의 calibration 평균 FLOPs 70.17M을 예산으로, 라우터 continue 임계값을 완화(scale 0.05 → `[0.025,0.03,0.035]`)해 같은 예산을 쓰게 한 기준선; 평가 시드에서 예산이 더 큼):
  - `ttt_adawrite` @70.83M FLOPs: latest 0.688 [worst 0.675], cold 0.333, pr 3.59
  - `ttt_analytic_adawrite` @70.03M FLOPs: latest 0.708 [0.675], cold 0.417, pr 4.56
  - **candidate @70.03M**: latest **0.800 [0.775]**, cold **0.656**, pr **12.39**
  (해석: AdaWrite에 추가 FLOPs를 강제로 태우면 filler 청크까지 깊게 써서 오히려 정확도가 떨어짐 — AdaWrite의 가치는 "filler를 건너뛰는 것" 자체. 기본 AdaWrite와의 정직한 비교는 candidate가 **+13.3% FLOPs로 latest +4.2pp(0.800 vs 0.758), cold +20.8pp**.)

### 1.4 Part 1 판정

- **candidate vs dense baselines**: **ADOPT** — latest 0.800 vs 0.588/0.617, cold 0.656 vs 0.146/0.250, eff_rank 12.39 vs 1.67/1.64, FLOPs 70.0M vs 74.8M/81.3M (더 적음), 스트레스 발산 0/24 vs fixed 18/24.
- **candidate vs budget-matched AdaWrite/ablation**: **ADOPT** — latest 0.800 vs 0.688/0.708, cold 0.656 vs 0.333/0.417, eff_rank 12.39 vs 3.59/4.56.
- **정직한 손실(REJECT_NO_WIN)**: (a) hot_latest_acc 0.896 vs ablation 0.910 (worst 0.875 vs 0.896) — rankguard가 차가운 기억을 살리는 대가로 최신 hot 정확도를 조금 잃음; (b) stale_rate 0.058 vs ablation 0.054 / 기본 AdaWrite 0.021; (c) FLOPs 70.0M vs 기본 AdaWrite 61.8M (+13.3%).
- **`ttt_analytic_lr` 단독**: CONDITIONAL — dense fixed 대비 latest +2.9pp(0.617 vs 0.588)와 스트레스 발산 0/24(고정 LR은 18/24)라는 원문의 핵심 이점은 재현되지만, 쓰기 게이트 없이 `c=1.9` 안정경계를 그대로 쓰면 간섭으로 인해 dense 장문에서 랭크가 붕괴(eff_rank 1.64)한다. 원문처럼 σ_t<1 학습 게이트와 결합해야 이득.
- Part 1 종합: **ADOPT (candidate, with documented hot/stale/FLOPs trade-offs)**.

---

## Part 2 — Beyond S2LMem + 명시적 교정 쌍

### 2.1 세계 (다중 태스크 연속 학습 + renamed/superseded 사실 업데이트, R51 Sapience 연장)

- D=16 키 임베딩, 12 값 클래스, 42 엔티티, 4 태스크:
  - T0: 24 엔티티(심볼 0..23). hot(검색 빈도 가중치 4): 엔티티 0..5(이후 T1에서 rename)와 18..23(끝까지 유지). 6..17 가중치 1(각각 T2/T3에서 rename).
  - T1: 신규 6(심볼 24..29) + 엔티티 0..5 **rename**(구 심볼 폐기, 새 심볼·새 값 발급).
  - T2: 신규 6(30..35) + 6..11 rename. T3: 신규 6(36..41) + 12..17 rename.
- 평가 프로브 42개:
  - renamed 18개: **구 심볼(OLD symbol)**을 질의 → **새 값(NEW value)** 기대. `latest_changed_acc`↑, `stale_error_rate`(구 값 응답)↓.
  - 비대체 24개(18..23 + 24..41): 현재 심볼 → 자기 값. `non_superseded_forgetting`↓.
- hot 그룹은 심볼 임베딩을 클러스터링(동결된 초기 `W_q, K_r, K_c`에서 상위-2 halfkey 집합이 그룹 간 서로소가 되도록 rejection 샘플링) — 빈도 기반 보호(SLC)가 실제로 hot 사실에 작동하도록.

### 2.2 학습기 (미니어처 S2LMem product-key 메모리 뱅크)

- 뱅크: `W_q (8×16, T0 이후 동결)`, `K_r, K_c (256×4)`, `V (256×256×12)`; `N=256` → 65,536 주소, halfkey 512개. **sparse read**(원문 그대로): 샘플마다 top-2 row halfkey × top-2 col halfkey → 4 후보 → 상위 2 주소 소프트맥스 가중합 → 클래스 logits. halfkey는 L2 정규화(스케일 폭주 방지).
- 학습: 태스크마다 STM←LTM 복사 → 태스크 데이터로 Adam 300 step(batch 24, lr 0.03; 행 예산·step 수 모든 arm 동일) → SLC 병합.
- SLC(원문 `2612.48083`): 태스크 데이터 재-forward로 상위 K2 주소의 row/col halfkey 검색빈도 누적 → m개 halfkey를 보호집합 P에 추가 → 보호 halfkey와 그 row/col의 V는 이동평균 `α_old=0.25`(기존 선택), `α_value=0.50`(기존 보호 halfkey와 연관된 V), `α_new=0.90`(신규 선택), 그 외는 STM 덮어쓰기. `SLC_M=12`, `CORR_FRAC=0.20`, `CORR_ROWS_PER_FACT=6` (held-out world 100–102 calibration에서 선택; `r53_p2_calibration_2027-01-02.json`).

| arm | 메커니즘 |
|---|---|
| `flat_memory` | 단일 뱅크를 태스크마다 직접 학습(STM/LTM 분리·보호·버전·교정 없음) |
| `s2lmem_slc` | 원문 S2LMem: 이중 뱅크 + 빈도 보호 SLC(버전 개념·교정 없음) |
| `omit_old_fact` | S2LMem + **버전 인식 보호 감쇠**(대체된 구 사실의 빈도 기여를 즉시 감쇠; 현재 지지 top-K), **교정 쌍 없음** (2612.51103 current-only) |
| `s2lmem_slc_corr_only` | 절제: `s2lmem_slc` + **명시적 교정 쌍만**(버전 감쇠 없음 → 보호집합에 의한 α 감쇄 시험) |
| **`s2lmem_slc_versioned_corr`** | **원문 초월 후보**: 버전 인식 SLC(대체 플래그 즉시 감쇠) + **명시적 교정 쌍(old_symbol→new_value, 변경 사실당 6행 = Sapience 용량, hot 엔티티는 빈도 가중 4)**. 행/step 예산 일치(교정행이 draw의 20% 차지, 나머지 80% 태스크 행) |

- 파라미터(학습 가능): 공유 W_q+γ 129 + 뱅크당 `2·N·(DK/2)+N²·12 = 2·256·4 + 256²·12 = 788,480`.
  - `flat_memory`: 788,609 (+0)
  - `s2lmem_slc` / `omit_old_fact` / `corr_only` / **candidate**: 1,577,089 (= dual bank, flat 대비 **+788,480**)
  - **candidate는 `s2lmem_slc` 대비 학습 파라미터 +0** (18개 superseded 플래그는 비학습 메타데이터).

### 2.3 결과 (시드 0/1/2 × world 4개 = 12 run/arm, mean±std [worst seed])

| arm | latest_changed_acc ↑ | stale_error_rate ↓ | non_sup_forgetting ↓ | trainable params | (+vs flat) |
|---|---|---|---|---|---|
| `flat_memory` | 0.037±0.021 [0.014] | 0.634 [0.681] | 0.191 [0.271] | 788,609 | +0 |
| `s2lmem_slc` | 0.028±0.024 [0.000] | 0.685 [0.750] | **0.118 [0.146]** | 1,577,089 | +788,480 |
| `omit_old_fact` | 0.019±0.008 [0.014] | 0.671 [0.750] | **0.122 [0.167]** | 1,577,089 | +788,480 |
| `s2lmem_slc_corr_only` (abl) | 0.685±0.088 [0.583] | 0.204 [0.250] | 0.254 [0.302] | 1,577,089 | +788,480 |
| **`s2lmem_slc_versioned_corr`** | **0.782±0.021 [0.764]** | **0.148 [0.153]** | 0.205 [0.229] | 1,577,089 | +788,480 |

- 시드별 `latest_changed_acc`: candidate `[0.806, 0.764, 0.778]` vs ablation `[0.736, 0.583, 0.736]` vs s2lmem_slc `[0.000, 0.042, 0.042]`. **3/3 시드 우위**.
- 시드별 `stale_error_rate`: candidate `[0.153, 0.153, 0.139]` vs ablation `[0.208, 0.250, 0.153]` vs s2lmem_slc `[0.750, 0.583, 0.722]`.
- 태스크별 (시드0 평균): candidate latest T1 0.667 / T2 0.792 / T3 0.958, stale T1 0.250 / T2 0.167 / T3 0.042; ablation latest T1 0.458 / T2 0.833 / T3 0.917, stale T1 0.375. → **버전 인식 보호 감쇠가 없으면**(ablation) 초기(T1) 교정이 SLC 보호 α 감쇄에 눌려 LTM에 덜 남는다(stale 0.375 vs 0.250). Sapience 발견("구 사실 생략만으로는 변경을 못 가르침")은 `omit_old_fact`(latest 0.019, stale 0.671)로 재현.
- **정직한 대가**: `non_superseded_forgetting` 0.205 vs `s2lmem_slc` 0.118 (+8.7pp), `omit_old_fact` 0.122 (+8.3pp), `flat_memory` 0.191 (+1.4pp). 교정 행 20%가 추가 학습 표본이 되어 공유 halfkey drift를 늘리기 때문. 단, 교정-만 절제(0.254)보다는 4.8pp 낮음 → 버전 인식 감쇠가 망각 비용도 줄임. calibration(100–102)에서는 gap +2.8pp로 admissible이었으나 평가 시드에서 +8.7pp로 벌어짐(정직 기록).
- `s2lmem_slc`의 stale 0.685는 "구 심볼 질의→현재 값"이라는 rename 프로브 정의 때문에 구조적으로 발생(이중 뱅크는 구 심볼을 old 값으로 유지; 빈도 보호가 hot 구 심볼을 고정). 교정 쌍이 이 격차를 닫는다(latest +75.5pp, stale −53.7pp vs s2lmem_slc).

### 2.4 Part 2 판정

- **ADOPT (갱신 정확도·stale 제거)**: candidate latest 0.782[0.764] vs s2lmem_slc 0.028 / omit_old_fact 0.019 / corr_only 0.685; stale 0.148 vs 0.685 / 0.671 / 0.204. **3/3 시드 우위**, 학습 파라미터 `s2lmem_slc` 대비 +0.
- **CONDITIONAL (비대체 망각 비용)**: forgetting 0.205[0.229] vs s2lmem_slc 0.118[0.146] / omit_old_fact 0.122[0.167] → S2LMem/omit_old_fact 대비 REJECT_NO_WIN (비용 있음). corr_only(0.254)와 flat(0.191) 대비로는 우위/근접.
- 버전 인식 SLC는 **load-bearing**: 교정만 추가한 ablation 대비 latest +9.7pp, stale −5.6pp, forgetting −4.8pp (3/3 시드).
- Part 2 종합: **CONDITIONAL ADOPT** — stale 오답 제거·최신 변경 정답률은 큰 폭 ADOPT, 비대체 망각은 S2LMem 기준선보다 8~9pp 높음(트레이드오프).

---

## 3. kerna-harness 실행형 게이트

- `matched-flops` (`r53_gate_matched_flops.json`): **ALLOW** — claims 33 (win claims 24, block 0, warn 0), exit 0.
  - 모든 win 주장에 matched-FLOPs 기준선·시드별 값·worst seed 포함. Part 1 라우팅 기준선은 **예산 일치(matched-FLOPs) 변형**의 값 사용; Part 2는 동일 뱅크·동일 step/row 예산(동일 FLOPs) 기준선.
  - 손실/타이는 정직하게 `REJECT_NO_WIN`/`REJECT_TIE_NO_WIN`으로 기록(Part 1 hot/stale/FLOPs vs 기본 AdaWrite 3건, Part 2 forgetting 3건, 파라미터 동률 1건).
- `crest-strict` (`r53_gate_crest_strict.json`): 32 evaluations → **24 STRICT_IMPROVE · 8 REJECT_TIE_NOISE · 0 REJECT_WORST_REGRESS** (exit 1; 일부 비승리는 의도된 정직 기록).
  - STRICT_IMPROVE 예: Part 1 latest/cold/eff_rank/FLOPs vs dense·budget-matched(12건), stress divergence(0 vs 0.75), Part 2 latest/stale vs s2lmem_slc·omit_old_fact·corr_only·flat(10건), Part 2 corr_only 대비 forgetting(1건).
  - REJECT_TIE_NOISE 예: Part 1 matched stale rate 2건(0.058 vs 0.038/0.054), hot_latest vs ablation, FLOPs vs default AdaWrite, stale vs default AdaWrite, Part 2 forgetting vs s2lmem_slc/omit_old_fact/flat 3건.
- 테스트: `tests/test_core.py` **236/236 PASS** (`results/test_results_2027-01-02.json`), 2.0s.

---

## 4. 자가의심 감사 (self-doubt audit)

1. **Part 1 고정 LR 기준선의 공정성**: calibration 그리드에서 `θ_eff=0.14`도 무발산이지만 recall 0.033(랭크 붕괴)이라 `0.12`(recall 0.583)를 선택했다. "가장 큰 안정값"을 문자 그대로 택했다면 기준선이 더 약해졌을 것 — 우리는 기준선에 유리한(최고 recall) 값을 택해 보수적으로 비교했다. 또한 고정 LR은 C=16에서만 튜닝하고 C=24/32/64에는 재튜닝하지 않았다(논문의 문제 설정: 하나의 λ가 모든 청크·헤드에 보수적이어야 함). 만약 청크 크기별로 fixed LR을 재튜닝하면 C=32에서도 발산을 피할 수 있으므로, "고정 LR 18/24 발산"은 **재튜닝 없는 일반화** 주장으로만 읽어야 한다.
2. **Part 1 σ(쓰기 게이트) 선택**: σ=0.10이 calibration에서 candidate 최고 recall(0.838)로 뽑혔고, σ≥0.125에서는 해석적 LR이 간섭으로 더 나빠졌다(σ=0.25에서 0.637). σ는 모든 arm 공통 상수로, calibration 시드에서만 골랐다. 평가 시드에서도 동일 방향(candidate 0.800)이 재현됐지만, σ 선택이 calibration에 다소 과적합됐을 수 있다(calibration 0.838 → eval 0.800).
3. **Part 1 rankguard의 대가**: hot_latest_acc가 ablation보다 낮고(0.896 vs 0.910, worst 0.875 vs 0.896) stale_rate도 약간 높다(0.058 vs 0.054). polar 리프레시가 특이값을 균등화하며 최신 hot 방향 에너지까지 재분배하는 부작용으로 해석. 이는 REJECT_NO_WIN으로 기록했다. 또한 `guard_events`가 시드별 2.1~4.1회로 적어, 개선폭(latest +3.7pp, cold +11.4pp vs ablation)이 소수 이벤트에 의존한다.
4. **Part 1 토이의 한계**: 선형 fast-weight만 사용(느린 backbone·비선형 MLP 메모리 없음), 쓰기 게이트 상수 σ, 층 평균 읽기, 저노름 distractor(값 0.2) 등으로 절대 정확도를 LM과 비교할 수 없다. 메커니즘(해석적 LR의 안정성 일반화, AdaWrite의 filler 스킵, rankguard의 붕괴 감지)만 검증한다. FLOPs는 해석적 MAC×2이며 라우터 학습·데이터 생성 비용은 제외했다.
5. **matched-FLOPs 기준선의 성격**: 예산을 맞추려 라우터 임계값을 0.05배로 완화한 AdaWrite 기준선은 **더 많은 FLOPs를 쓰고도 정확도가 떨어진다**(0.688 vs 기본 0.758). 이는 "AdaWrite에 추가 compute를 강제로 태우면 filler에 deep 쓰기를 해서 손해"라는 발견이지만, "matched-FLOPs에서 AdaWrite를 이겼다"는 표현은 예산 강제 방식 덕분일 수 있으므로, 기본 AdaWrite 대비 정직한 비교(candidate +13.3% FLOPs, latest +4.2pp, cold +20.8pp)를 함께 본다.
6. **Part 2 forgetting 악화**: calibration(100–102)에서는 gap +2.8pp로 admissible이었으나, held-out 평가(0–2 × world 4개)에서 +8.7pp로 벌어졌다. calibration 기준 선택이 낙관적이었다는 증거이며, 최종 판정을 CONDITIONAL로 낮춘 주 원인. 교정 행 비율(20%)·보호 수(m=12)를 줄이면 forgetting은 낮아지지만 latest가 떨어지는 트레이드오프가 있다(m=12 cf=0.25에서 gap 0.014였고 latest 0.667).
7. **Part 2 세계 설계 편향**: rename 프로브가 "구 심볼→새 값"이므로 S2LMem/SLC는 구조적으로 stale이 높다(0.685). 이는 Sapience 논문의 rename 프로브를 의도적으로 옮긴 것이지만, S2LMem 원 논문의 class-incremental 설정과는 다르다. hot 클러스터링도 SLC 보호가 작동하도록 설계한 개입이다. W_q는 T0에서 학습하지 않고 동결 랜덤(원문은 태스크0에서 W_q·W_v·γ 학습 후 동결), V가 클래스 logits을 직접 저장(원문은 ViT residual) — 충실도 편차를 명시한다. 또한 halfkey가 T0 학습 중 이동해 초기 클러스터 서소성이 부분적으로 깨지는 것을 관측했다.
8. **최악 시드**: candidate의 worst seed는 Part 1 0.775(시드 1), Part 2 0.764(시드 1). Part 1 hot/stale, Part 2 forgetting에서 worst seed 비퇴행 조건이 깨지는 항목이 있어 crest-strict에서 REJECT_TIE_NOISE로 남겼다(REJECT_WORST_REGRESS 0건은 순수 최악시드 역전이 없었다는 뜻이 아니라, 해당 항목들이 이미 mean에서 지거나 margin 미달로 tie/noise 판정을 받았기 때문 — 결과 JSON의 각 eval worst 값을 함께 봐야 한다).
9. **재현성**: 모든 평가 결과는 결정적(같은 시드 → 같은 값)이며, 시드 0/1/2와 모든 world를 버리지 않고 보고했다. `resolved` 설정·선택 기준·그리드는 calibration JSON에 남겼다.

---

## 5. 한계와 다음 단계

- Part 1: 비선형(TTT-MLP/Titans 2층) 메모리에서 곡률-상태 되먹임(2612.29065의 발산 루프)과 쓰기 크기 상한(unit/usq)까지 포함하면 analytic LR의 이득이 더 커질 수 있음. Adam/anchored momentum 버전(2612.50590 Prop 3.2)도 미검증. rankguard의 직교 리프레시를 Muon식 Newton-Schulz(2스텝)로 근사하면 리프레시 FLOPs를 절반으로 줄일 수 있음.
- Part 2: forgetting 비용을 줄이려면 (a) 교정 행을 적은 step으로 분리(교정 전용 미세 step), (b) 보호집합을 사실 단위로 세분화(현재 halfkey 단위 공유로 인한 과잉 감쇠 방지), (c) 교정 후 새 버전을 보호집합에 '교체 등록'(old 보호를 new 보호로 즉시 승계)하는 version-aware SLC v2 설계가 유망. 다중 revision(같은 엔티티 2회 이상 rename)과 31-night 스트림으로 확장 검증 필요.
- 하네스: matched-flops 게이트에 "budget-matched baseline의 FLOPs ≤ candidate FLOPs" 검사를 넣으면 이번처럼 예산을 초과한 기준선(70.83M > 70.03M)을 자동으로 잡아낼 수 있음 — `kerna-harness v1.8+` 제안.

---

## 6. 재현

```bash
cd <R53 랩 폴더>
./run_r53.sh   # calibration → Part1 → Part2 → summary → gates → tests (~2분, ₩0, 로컬 CPU)
```
개별: `python3 part1_ttt.py --stage sigma`, `python3 part1_ttt.py --stage all`, `python3 part2_s2lmem.py`,
`python3 build_summary.py`, `python3 tests/test_core.py`.

## 7. 산출물

- `results/R53_2027-01-02.md` (본 보고서)
- `results/r53_part1_agg_2027-01-02.json`, `r53_part1_stress_2027-01-02.json`, `r53_part1_matched_flops_2027-01-02.json`, `r53_p1_calibration_2027-01-02.json`, `r53_p1_calib_sigma_2027-01-02.json`, `r53_p1_router_2027-01-02.json`
- `results/r53_part2_agg_2027-01-02.json`, `r53_p2_calibration_2027-01-02.json`
- `results/r53_summary_2027-01-02.json` (33 claims), `r53_crest_evals_2027-01-02.json` (32 evals)
- `results/r53_gate_matched_flops.json` (ALLOW), `r53_gate_crest_strict.json` (24/8/0)
- `results/test_results_2027-01-02.json` (236/236 PASS)
- `results/ckpt/` 로컬 전용 체크포인트(`r53_p1_*_s0_seq0.npz`, `r53_p2_*_s0.npz`) — 외부 게시 0
- 코드: `common.py`, `part1_ttt.py`, `part2_s2lmem.py`, `build_summary.py`, `run_r53.sh`, `tests/test_core.py`, `pilots/pilot_p1.py`(탐색 감사 추적), `pilots/pilot_p2_calib.py`

## 8. 최종 판정 요약

| 항목 | 판정 |
|---|---|
| Part 1 `ttt_analytic_adawrite_rankguard` | **ADOPT** — latest 0.800[0.775] (최고), cold 0.656, eff_rank 12.39, 발산 0/24, dense 대비 FLOPs −7~−14%. 손실: hot_latest 0.896 vs 0.910, 기본 AdaWrite 대비 +13.3% FLOPs |
| Part 1 `ttt_analytic_lr` (원문 기준선) | **CONDITIONAL** — dense fixed 대비 +2.9pp 및 스트레스 발산 0/24 (핵심 주장 재현); 단독으로는 σ 없이 랭크 붕괴 |
| Part 2 `s2lmem_slc_versioned_corr` | **CONDITIONAL ADOPT** — latest 0.782[0.764] (3/3 시드), stale 0.148 (s2lmem_slc 0.685 대비 −53.7pp), 파라미터 +0 vs S2LMem; 비대체 망각 0.205 vs 0.118 (+8.7pp 비용). 버전 인식 SLC는 ablation 대비 3/3 시드 우위로 필수적 |
| 게이트 | matched-flops **ALLOW** (33 claims, 24 win, 0 block) · crest-strict **24 STRICT_IMPROVE / 8 REJECT_TIE_NOISE / 0 REJECT_WORST_REGRESS** |
| 비용/위생 | ₩0 로컬 CPU, 실행 시 네트워크 0, 외부 리포 0, PII 0, 사설 지식베이스 0, 체크포인트 로컬 전용 |
