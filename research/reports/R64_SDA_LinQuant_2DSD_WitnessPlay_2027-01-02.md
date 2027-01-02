# 🔬 R64 — SDA 그룹 감쇠 게이트 · LinQuant 함수 불변성(5-trit DP) · 2DSD 공유KV 루프 추론 · WitnessPlay 반사실 검증자

- 날짜: 2027-01-02 (KST) · 격리 폴더: 당시 라운드 전용 작업 폴더(본 리포에는 살균된 보고서만 수록)
- 비용: ₩0 (로컬 CPU 4코어, 실행 시 네트워크 0) · 외부 리포 수정 0 · PII 0 · 사설 지식베이스 0
- 가중치/체크포인트: `results/ckpt/`, `results/ckpt_ref/` 로컬 전용 (외부 게시 0)
- 3시드 `0/1/2` paired mean±std [worst seed]; 설계 파일럿은 시드 `100` // 보정 rng `777`(Part 2), 평가 rng `9000+`(전부)
- 근거 지시: `research/daily/2027-01-02-jan2-x-and-new-directions-sweep.md` (R64 큐: SDA · LinQuant · 2DSD · WitnessPlay)
- Anti-Soup 하위 메커니즘 중복 행렬: `results/R64_overlap_matrix_2027-01-02.md` (게이트 실행 전 작성)
- 단위 테스트 `tests/test_core.py`: `results/test_results_2027-01-02.json` (별도 기재)
- 실행형 게이트 (`kerna-harness v2.1.0`):
  - `matched-flops --strict-budget-cap` → **ALLOW** (claims **68**, win 39, block 0, warn 0, **budget_cap_checked 8, exceeded 0**) → `results/r64_gate_matched_flops_2027-01-02.json`
  - `crest-strict` → 68 eval = **39 STRICT_IMPROVE · 27 REJECT_TIE_NOISE · 2 REJECT_WORST_REGRESS** (exit 1 = 전부 통과 아님을 정직 기록) → `results/r64_gate_crest_strict_2027-01-02.json`
  - `leakage-audit` 2종 (Part 1 SDA과제 / Part 2 R58과제) → **CLEAN × 2** (Part 2는 짧은 parity/recall 행의 near-dup 904건을 사전 제거·기재) → `results/r64_gate_leakage_{p1,p2}_2027-01-02.json`
  - `efficiency-roofline` 2종 (Part 1 SDA gate-proj, Part 3 2DSD shared-KV) → **HONEST × 2** (논리적 희소성을 MFU로 부르지 않음, 측정 지연은 별도 기재) → `results/r64_gate_roofline_{p1,p3}_2027-01-02.json`
  - `anti-soup` 5종 → **ALLOW_ORTHOGONAL × 3 · BLOCK_OVERLAP × 1 (KDA×SDA는 같은 역할이라 결합 안 함) · WARN_CHECK × 1 (5-trit×DP 간섭)** → `results/r64_gate_antisoup_*_2027-01-02.json`

---

## 0. 결론 요약 (ADOPT / CONDITIONAL / REJECT)

| Part | 항목 | 판정 | 한 줄 요약 |
|---|---|---|---|
| **1** | **SDA 그룹-16 감쇠 게이트** vs KDA(채널별) vs GDN2(헤드별) vs DeltaProduct(nh=2) | **CONDITIONAL** | GEMM-친화·비용 우위는 확인: gate 투영 FLOPs/토큰 **256 vs 4,096**(KDA 대비 1/16, 논리적 희소성 0.9375), gate 파라미터 66 vs 1,056/층, `gemm_compatible_decay=True` vs False, 측정 CPU 지연 **10.19 vs 17.81 µs/token (0.57×)**. 정확도는 축에 따라 엇갈림: 단일스텝 델타 회상에서 **SDA 0.792 > KDA 0.648 > GDN2 0.436** (ID), 그러나 rank-2 DP 백본 A4에서 `sda_g16_dp` **0.637±0.496**(시드1 **0.070 붕괴**) vs `kda_ch_dp` 0.996·`deltaprod_nh2` 0.989, 회상에서도 `sda_g16_dp` 0.558 < `kda_ch_dp` 0.719. → 비용·지연 이점은 채택 근거, 안정성(1/3 시드 비수렴)이 조건. |
| **1** | 단일스텝 델타 계열(KDA/SDA/GDN2) A4 상태추적 | **REJECT (구조적)** | β=2σ∈(0,2) 반사강도여도 단일 rank-1 델타는 A4 전 길이 **chance**(ID 0.088–0.102, chance 0.083) — R58 “rank-1 계열은 A4 불가, 원인은 rank-2 반사”와 일치. |
| **2** | **LinQuant 함수 불변성 → 5-trit DP 간섭 회복?** | **REJECT (회복 불가)** | R58/R61 간섭을 정확히 재현(fp32 A4 **0.990** → all-5-trit **0.707**, overall 0.691; selective fp32 0.943/0.769). 세 불변성 중 **어느 것도 간섭을 회복하지 못함**: value-diag **+4.6pt A4**(+64 B), decay/write placement **+0.0pt**(비트 동일), scalar-decay 회전 불변성 **−5.0pt A4**. 게다가 **회전 불변성은 채널별 감쇠 게이트에서 수학적으로 성립하지 않음**(`diag(Rα)R≠R diag(α)`, 수치 오차 0.659; 스칼라 헤드 감쇠에서만 4.8e-7로 정확). 실제 해법은 여전히 **R61 selective fp32(wq,wk,wu)** (+23.6pt A4, +7.9pt overall, 31,659 B). |
| **3** | **2DSD 공유KV 루프드 추측 디코딩** (early-pass draft + deep-pass verify) | **CONDITIONAL ADOPT** | **탐욕 디코드 패리티 100.000%**(모든 시드×문맥 32/128/512/2048, 토큰 일치 1.0000) · **KV 캐시 −75%**(K=4, 2,048문맥 264,192 vs 1,056,768 B fp16) · 공유 최종패스 KV 캐시는 구조적으로 채택. 다만 소형 CPU 토이에서 벽시계 속도는 L=32 0.96×(worst 0.69×), L=128 1.03×(worst 0.38×), L=512 1.06×(worst 0.70×), L=2048 **1.18×**(worst 0.98×, 수락률 1.0)에 그쳤고, 수락률 붕괴 시 **0.38–0.70×**로 역전. 해석적 FLOPs는 수락률 100%에서도 **+25%**(초안 패스 오버헤드) → 속도 이득은 MAC 절감이 아니라 배치 검증·캐시 공유에서 옴. |
| **4** | **WitnessPlay 반사실 실행가능 검증자 커리큘럼** | **ADOPT** | held-out 규칙 정확도 **0.617 [worst 0.560]** vs uniform **0.418 [0.364]** vs random-mutation **0.165 [0.149]**; 0.50 도달 롤아웃 **130,560**(3/3 시드, 121.6k–142.1k) vs uniform/random **200k 내 0/3**; 규칙 해결률 16.7% vs 2.1% vs 0%. |
| **전체** | | **CONDITIONAL ADOPT** | Part 2·4는 명확한 결론(간섭 회복 불가 / WitnessPlay 채택), Part 1·3은 구조적 이득(GEMM-친화 감쇠·공유KV 100% 패리티·−75% 메모리)은 확정이나 정확도 안정성·속도 이득은 조건부. |

---

## 1. Part 1 — SDA 그룹 감쇠 게이트 (`arXiv:2612.08728v1`) vs GDN2 vs KDA vs DeltaProduct(nh=2)

### 1.1 설계 (동일 백본·동일 과제·감쇠 게이트 입도만 변경)

- 백본: 2층, `d=32`, `heads=1` (`d_k=32`, 상태 32×32), `d_ff=64`, `batch=32`, AdamW lr 3e-3 cosine+warmup 30, 2,500스텝(A4)/1,500스텝(회상), 3시드.
- 감쇠 게이트 입도: **KDA** G=1(채널별 32 gate/head) · **SDA** G=16(16채널당 1 gate → 2 gate/head, toy d_k=32에 비례) · **GDN2** G=32(헤드당 1 scalar gate). β=2σ∈(0,2) 반사강도( R58: β 범위가 A4 가능 여부를 결정).
- **DeltaProduct (nh=2)**: Householder 2회 곱 전이 + 헤드당 감쇠 1개(기준선).
- 추가 대조(LOO): `sda_g16_dp`, `kda_ch_dp` = DeltaProduct rank-2 전이에 감쇠 입도만 SDA/KDA로 바꾼 arm(안티수프 `ALLOW_ORTHOGONAL`: 감쇠 게이트 × 상태 전이 규칙).
- 과제: `a4`(A4 3-순환 상태추적, 12클래스 chance 0.083; 학습 L 2–16, 평가 L=8/16 ID, 32/64 OOD), `recall`(멀티키 회상 K=16 V=8, 8클래스 chance 0.125; N=4 ID, 8/16 OOD).
- 평가 예제: 512/셀, 평가 rng `9000+seed*17+task`. 설계 파일럿: 시드 100(`pilot_p1_*`).

### 1.2 해석적 비용 / GEMM-호환성 (`r64_part1_latency_2027-01-02.json`)

| arm | gate/head (G) | gates/token | gate 파라미터/층 | gate 투영 FLOPs/token | 전체 FLOPs/token | params(10/10) | 상태 B(f32) | GEMM-호환 감쇠 | 측정 지연 µs/token (3시드 평균) |
|---|---|---|---|---|---|---|---|---|---|
| `kda_ch` | 32 (G=1) | 32 | 1,056 | 4,096 | 53,376 | 19,724 | 8,192 | **False** | 17.81 |
| `sda_g16` | 2 (G=16) | 2 | 66 | **256** | **49,536** | 17,744 | 8,192 | **True** | **10.19 (0.57×)** |
| `gdn2_head` | 1 (G=32) | 1 | 33 | 128 | 49,408 | 17,678 | 8,192 | True | 9.05 (0.51×) |
| `deltaprod_nh2` | 1 (G=32) | 1 | 33 | 128 | 61,824 | 19,792 | 8,192 | True | 11.70 (0.66×) |
| `kda_ch_dp` | 32 (G=1) | 32 | 1,056 | 4,096 | 65,792 | 21,838 | 8,192 | False | 18.30 (1.03×) |
| `sda_g16_dp` | 2 (G=16) | 2 | 66 | 256 | 61,952 | 19,858 | 8,192 | True | 12.65 (0.71×) |

- GEMM-호환 판정 기준: 16채널 이상 블록 또는 헤드 스칼라 감쇠는 타일 GEMM의 키/쿼리 스케일로 흡수 가능(채널별 G=1은 원소별 대각 연산 필요). SDA는 KDA 대비 gate 투영 FLOPs **1/16**(논리적 희소성 **0.9375**), gate 시그모이드 4 vs 64/토큰, 측정 지연 **0.57×** (논리적 희소성을 MFU로 표기하지 않음: `efficiency-roofline` HONEST).
- 정직 고지: 지연은 공유 CPU(4 vCPU)에서 추정된 소형 모델 값이며, gate 투영 외 재귀·FFN FLOPs는 동일(재귀 16,384 vs DP 24,576).

### 1.3 결과 (3시드 mean±std [worst], %)

**A4 상태추적 (chance 8.3%)**

| arm | acc ID (L8,16) | acc OOD (L32,64) | OOD 4× (L64) | 비고 |
|---|---|---|---|---|
| `kda_ch` (단일스텝) | 10.2±0.7 [9.4] | 8.5±0.6 [7.8] | 7.9 | chance — 단일 rank-1 구조 한계 |
| `sda_g16` (단일스텝) | 8.8±0.5 [8.3] | 8.5±1.4 [7.1] | 7.6 | chance |
| `gdn2_head` (단일스텝) | 9.0±0.3 [8.8] | 8.8±0.4 [7.9] | 8.2 | chance |
| **`deltaprod_nh2`** | **98.9±1.8 [96.9]** | **70.5±9.2 [63.4]** | 49.7 | rank-2 기준선 |
| **`kda_ch_dp`** (rank-2×채널감쇠) | **99.6±0.4 [99.3]** | 68.9±3.5 [65.5] | 46.5 | DP와 사실상 동률 |
| `sda_g16_dp` (rank-2×그룹16) | **63.7±49.6 [7.0]** | 41.1±35.0 [7.8] | 32.2 | **시드1 비수렴(0.070)** — 2/3 시드 0.85/0.99 |

**멀티키 회상 (chance 12.5%)**

| arm | acc ID (N4) | acc OOD (N8,16) | OOD 4× (N16) | 비고 |
|---|---|---|---|---|
| `kda_ch` | 64.8±27.8 [45.3] | 40.6±23.1 [26.2] | 31.1 | |
| **`sda_g16`** | **79.2±24.9 [50.4]** | **46.5±18.1 [30.1]** | 34.7 | 단일스텝 계열 1위 (KDA +14.4pt ID) |
| `gdn2_head` | 43.6±1.5 [42.8] | 27.1±1.6 [25.6] | 22.4 | 헤드 스칼라 약함 |
| **`deltaprod_nh2`** | **89.2±16.7 [69.9]** | **60.9±25.8 [32.2]** | 49.6 | 전체 1위 |
| `kda_ch_dp` | 71.9±24.7 [50.8] | 43.3±23.1 [30.2] | 34.0 | |
| `sda_g16_dp` | 55.8±15.6 [44.5] | 31.6±4.7 [28.7] | 25.8 | 회상은 DP백본에서 KDA보다 낮음 |

- **SDA 주장 검증**: “SDA는 KDA와 0.1% 이내 정확도” — 단일스텝 회상에서는 SDA가 KDA보다 **+14.4pt** 높음(과논문 0.1% 목표보다 유리한 방향), rank-2 A4 수렴 시드에서는 SDA 0.85/0.99 vs KDA 1.00/0.99로 대체로 근접하나 **시드 불안정**이 결정적 결함. 회상 DP 백본에서는 KDA가 SDA보다 +16.1pt.
- **판정**: `sda_group16_decay` **CONDITIONAL** — 비용·GEMM·지연 이득 확정(gate FLOPs 1/16, 지연 0.57×), 정확도는 1:1 과제에 따라 우위/열위 혼재, A4 rank-2 1/3 시드 붕괴로 무조건 채택 보류. `kda_ch_dp`/`deltaprod_nh2`는 A4·회상에서 안정적(둘 사이 우열 불결정). 단일스텝 KDA/SDA/GDN2는 A4 불가(구조).

---

## 2. Part 2 — LinQuant 함수 불변성 (`arXiv:2610.39418v2`)을 5-trit DeltaProduct에 적용

### 2.1 정확성(함수 보존) 분석 — 먼저 수학부터 검증 (`tests/test_core.py`)

R58 델타프로덕트 갱신(채널별 감쇠 α∈(0,1)^dh, 하우스홀더 반사 b=2σ, 쓰기 β=σ):
`S ← α·A₂A₁S + β k vᵀ`, `A₁=I−b₁kkᵀ`, `A₂=I−b₂uuᵀ`, 판독 `o=Sᵀq`.

| 불변성 | 채널별 감쇠 DP (R58) | 스칼라 헤드 감쇠 DP (`dp_scalar` 재학습) | 수치(최대 \|Δlogit\|) |
|---|---|---|---|
| **직교 회전 R** (wq,wk,wu 행 회전) | **성립 안 함** — `diag(Rα)·R ≠ R·diag(α)` (비-mononomial R) | **정확** (αI가 R과 가환) | 채널: **0.659(파괴)** / 스칼라: **4.8e-7** |
| **대각 재스케일(키측)** | **성립 안 함** — 델타 보정 `k kᵀS`가 D²로 스케일, β는 스칼라 | 동일 | — |
| **대각 재스케일(값측)** (v←D⁻¹v, wo←woD) | **정확** | 정확 | **6.2e-6** |
| **감쇠/쓰기 배치** (`α(A S + (β/α) k vᵀ)`) | **정확** (가중치 무변경) | 정확 | **5.4e-6** |
| 부호/순열(monomial) | 정확하나 행-wise 양자화 오차 불변 → 이득 0 | — | — |

→ **LinQuant의 연속 불변성(회전·키측 대각)은 델타 규칙+채널별 감쇠 게이트를 가진 DeltaProduct에서는 애초에 정확한 재매개화가 성립하지 않는다.** 그래서 스칼라 감쇠 DP(`dp_scalar`, R58 프로토콜·동일 시드로 재학습; fp32 A4 0.964)에서만 회전 불변성을 검증했고, 나머지는 R58 동결 체크포인트(`results/ckpt_ref/`, md5 R58/R61과 동일)로 검증했다.

### 2.2 파이프라인 (R54/R58 프로토콜 동일)

보정 Hessian rng 777(4×256 시퀀스) → 31후보 actcal G-search → 50스텝 STE QAT(lr 1e-3, batch 192) → 평가 rng 9000+seed*17+task, 1024쿼리/셀. 회전 R 후보(identity·Hadamard₁₆·QR 랜덤 4)는 보정셋의 5-trit RTN logit-MSE로 선택(대체로 identity 선택 6/9, parity에서 qr/hadamard 선택).

### 2.3 결과 (3시드 mean; %; bytes는 A4 기준)

**R58 동결 채널별 감쇠 DP (실제 간섭 재현)**

| variant | overall | A4 mean | A4 ID | A4 OOD4 | parity | recall | bytes | Δ vs all-5trit (overall / A4) |
|---|---|---|---|---|---|---|---|---|
| `fp32_dp` | 0.785 | 0.990 | 1.000 | 0.960 | 0.904 | 0.460 | 87,760 | +9.4 / **+28.3pp** |
| `rtn_all` | 0.463 | 0.151 | 0.211 | 0.074 | 0.924 | 0.313 | 8,696 | −22.8 / −55.5pp |
| **`actcal_qat_all`** (기준) | 0.691 | **0.707** | 0.926 | 0.333 | 0.942 | 0.423 | 8,696 | 0 / 0 |
| **`selective_fp32`** (R61 v2.1) | **0.769** | **0.943** | 1.000 | 0.784 | 0.909 | 0.456 | 31,659 | **+7.9 / +23.6pp** |
| `place_all` (감쇠/쓰기 배치) | 0.691 | 0.707 | 0.926 | 0.333 | 0.942 | 0.423 | 8,696 | **0.0 / 0.0pp** |
| `diag_value` (값측 대각) | 0.703 | 0.753 | 0.951 | 0.379 | 0.936 | 0.420 | 8,760 (+64B) | +1.2 / +4.6pp |
| `place_diag_value` (직교 결합) | 0.703 | 0.753 | 0.951 | 0.379 | 0.936 | 0.420 | 8,760 | +1.2 / +4.6pp |

**재학습 스칼라-감쇠 DP (`dp_scalar`, 회전 불변성이 정확한 경우)**

| variant | overall | A4 mean | A4 ID | A4 OOD4 | parity | recall | bytes | Δ vs all-5trit (overall / A4) |
|---|---|---|---|---|---|---|---|---|
| `scalar_fp32` | 0.809 | 0.964 | 1.000 | 0.855 | 0.957 | 0.506 | 79,840 | +11.8 / +22.0pp |
| `scalar_rtn_all` | 0.391 | 0.156 | 0.216 | 0.088 | 0.690 | 0.327 | 7,952 | −30.0 / −58.8pp |
| `scalar_actcal_qat_all` | 0.691 | 0.744 | 0.946 | 0.361 | 0.869 | 0.461 | 7,952 | 0 / 0 |
| `scalar_rot_all` (회전) | 0.696 | **0.694** | 0.898 | 0.329 | 0.937 | 0.458 | 7,952 (+512B R) | +0.5 / **−5.0pp** |
| `scalar_selective_fp32` | **0.795** | **0.928** | 1.000 | 0.731 | 0.946 | 0.509 | 30,915 | **+10.3 / +18.4pp** |
| `scalar_place_all` | 0.691 | 0.744 | 0.946 | 0.361 | 0.869 | 0.461 | 7,952 | 0.0 / 0.0pp |

- R58/R61 수치 **정확 재현**: fp32 DP A4 0.990, all-5-trit actcal 0.707(overall 0.691), selective 0.943(0.769) — R61 `v2_0_full_dp`/`v2_1_selective_dp`와 시드0까지 일치(0.667).
- **판정**: 불변성 변환은 5-trit×DP 간섭을 **회복하지 못한다**(최선 `diag_value` +4.6pt, selective +23.6pt의 20% 수준; 회전은 −5.0pt). `place_all`은 비트 수준 동일 결과. → `selective_fp32`(R61 Kerna-Core v2.1) 유지. 부수 성과: “회전 불변성은 채널별 감쇠 게이트에서 깨진다”는 정확성 정리(수치 검증 포함).

---

## 3. Part 3 — 2DSD 공유KV 루프드 추측 디코딩 (`@Jayyun98_dev`, 2027-01-02)

### 3.1 토이 루프드 백본·과제

- 읽기 1회 KV(토큰 임베딩에서만 K/V 투영 → 루프 패스 독립; ROLM식) + 가중치 공유 4루프(`K=4`) + ALiBi 상대위치 어텐션, `d=32`, `heads=2`, `d_ff=64`, 어휘 16.
- 학습: 주기 패턴 복사 언어(주기 p∈{2,3}, 패턴 랜덤, 길이 32), 1,500스텝, batch 32, AdamW 2e-3; 최종패스 CE + 0.1×1패스 CE. 평가: deep acc 0.79/0.71/0.90, early acc 0.71/0.73/0.67 (시드 0/1/2).
- 디코딩 비교(문맥 L=32/128/512/2048, 16토큰 생성, 3시드, 하루 3회 반복 최소값):
  - `baseline_separate_kv`: 루프드 순진 증분 디코드 — 패스별 **별도 KV 캐시 K개**(토큰마다 K번 KV 저장·패스 K회), 추측 없음.
  - `2dsd_shared_kv`: 1패스 초안 γ=4토큰 → K패스 깊은 검증(γ토큰 1회 배치 전방) → 최장 일치 접두 수락(+불일치 시 deep argmax 보정토큰), 커밋된 히스토리 KV는 **최종패스 KV 1벌(공유 캐시)**에만 저장.
- 안티수프: 공유KV 캐시(역할 kv_cache_sharing / 축 cache_memory_layout) × 조기패스 추측(역할 speculative_decoding / 축 draft_verify_schedule) → `ALLOW_ORTHOGONAL`.

### 3.2 결과 (3시드 평균; 벽시계는 디코드만, prefill 제외)

| 문맥 L | 2DSD 탐욕 패리티 | 캐시 separate → shared (fp16) | 절감 | 수락률 | 벽시계 속도 (시드별) | 해석적 FLOPs/gen-token (base → 2DSD) |
|---|---|---|---|---|---|---|
| 32 | **1.0000 (100% 일치)** | 24,576 → 6,144 B | **75%** | 0.638 | 0.96× (1.02/1.16/0.69) | 69,632 → 162,475 (+2.3×) |
| 128 | **1.0000** | 73,728 → 18,432 B | **75%** | 0.725 | 1.03× (1.35/0.38/1.36) | 118,784 → 247,467 (+2.1×) |
| 512 | **1.0000** | 270,336 → 67,584 B | **75%** | 0.833 | 1.06× (1.30/1.19/0.70) | 315,392 → 499,371 (+1.58×) |
| 2048 | **1.0000** | 1,056,768 → 264,192 B | **75%** | **1.000** | **1.18× (1.00/1.56/0.98)** | 1,101,824 → 1,377,280 (+1.25×) |

- **패리티**: 전 시드·전 문맥에서 기준선(별도 패스별 KV·순수 깊은패스 탐욕 디코드)과 **토큰 100% 일치**(192/192 토큰/문맥, 전체 1.0000). 공유 최종패스 KV가 읽기1회 KV 구조에서 초안패스에도 동일하게 유효하므로 패리티가 구조적으로 보장됨을 실제 디코드로 확인.
- **캐시**: `K×T×(K,V)×d×2B` → `1×…`, **(K−1)/K=75% 절감**, 문맥 길이와 무관하게 정확히 4× 절감.
- **속도·FLOPs 정직 기록**: 소형 CPU 토이에서는 벽시계 이득이 문맥이 길 때(배치 검증·캐시 공유 이득)만 양수(최대 1.18× mean, 최고 시드 1.56×)이고, 조기패스 수락률이 낮은 문맥·시드에서는 역전(0.38–0.70×). 해석적 FLOPs는 초안 패스(패스1) 오버헤드로 수락률 100%에서도 1.25× 늘어남 — 2DSD의 이득은 MAC 절감이 아니라 **캐시 메모리 4× 절감 + 깊은 검증의 배치화**이며, Ouro-2.6B 32K에서의 4.72→9.54×는 GPU 배치 효율·대형 깊은패스 비중에 기인한다는 해석과 일관.
- **판정**: 공유 최종패스 KV 캐시 = **ADOPT**(패리티 100%·메모리 −75%, 추가 정확도 비용 0). 추측 초안(early-pass) = **CONDITIONAL** — 수락률 모니터링 하에만 사용(수락률 <~0.5 구간에서는 손해). `efficiency-roofline`(KV 투영 작업 75% 스킵, 논리적 희소성 0.75 ≠ MFU) **HONEST**.

---

## 4. Part 4 — WitnessPlay 반사실 실행가능 검증자 (`arXiv:2612.32032v1`)

### 4.1 과제·구성

- **실행가능 규칙 검증자**(결정적): 프롬프트 `(c,v,k,a,b)` — `c∈{0,1,2}` 조건종류(`a≥v`/`b≥v`/`(a+b)%8≥v`), `v∈0..7`, `k∈0..3`; 참이면 `y=(a+v+k)%8`, 거짓이면 `y=(b+v+k)%8`. 답 공간 8(찬스 1/8).
- 규칙 96개 = 3×8×4; **학습 규칙 80개**, **held-out 규칙 16개**(idx%6==5, 학습에 미사용) × 입력 64개 = 1,024 held-out 프롬프트. held-out 정확도는 감독 상한(supervised MLP 0.80)이 존재하는 보간 과제임을 확인.
- 정책: MLP(31→256→256→8), GRPO식 REINFORCE(프롬프트당 8표본, batch-mean advantage, entropy 0.01, Adam lr 3e-3). 업데이트당 **롤아웃 예산 64회 동일**(총 200,000 롤아웃, 3시드).
- 커리큘럼 3종:
  - `uniform`: 학습 규칙×입력 균일 샘플 64롤아웃/업데이트.
  - `random_mutation`: 직전 프롬프트의 필드 1–2개를 균일 변이(검증자 피드백 없음) 후 링버퍼 재사용.
  - `witnessplay`: 규칙 파라미터(`v±1,±2`, `k`, `c`)와 경계 입력(a,b∈{0,1,7,랜덤})을 **반사실 변이**해 후보 32개를 생성 → 현재 정책 탐욕답을 **실행가능 검증자**로 채점해 **실패를 노출하는 프롬프트만** 수집(스캔 롤아웃 32회 포함) → 남은 32롤아웃을 그 실패 프롬프트에 RL로 소비.

### 4.2 결과 (3시드 mean [worst], 200k 롤아웃)

| arm | held-out 프롬프트 정확도 | held-out 규칙 해결률(≥75% 입력 정답) | 0.50 도달 롤아웃 | 도달 시드 | 학습 보상(최근) |
|---|---|---|---|---|---|
| **`witnessplay`** | **0.617 [0.560]** (0.639/0.653/0.560) | **0.167 [0.063]** | **130,560 [142,080]** | **3/3** | 0.228 |
| `uniform` | 0.418 [0.364] (0.488/0.401/0.364) | 0.021 [0.000] | 미달 (200,001 cap) | 0/3 | 0.402 |
| `random_mutation` | 0.165 [0.149] (0.174/0.173/0.149) | 0.000 | 미달 | 0/3 | 0.118 |

학습 곡선 (held-out 정확도, 3시드 평균):
- `witnessplay`: 1.3k 0.134 → 51k 0.263 → 101k 0.431 → 151k 0.530 → 200k **0.617**
- `uniform`: 0.126 → 0.160 → 0.282 → 0.354 → 0.418
- `random_mutation`: 0.117 → 0.160 → 0.146 → 0.186 → 0.165 (분포 표류로 정체·후퇴)

- **판정**: **ADOPT** — 검증자 반사실 변이로 “현재 정책이 틀리는” 프롬프트를 합성하는 커리큘럼이 균일 샘플링 대비 최종 held-out **+19.9pt**, 규칙 해결률 **8×**(16.7% vs 2.1%), 목표 도달 롤아웃 **35% 절감**(130.6k vs 200k+ 미도달)을 3/3 시드에서 재현. 스캔 롤아웃을 예산에 포함한 보수적 계상에서도 우위. MLP 상한(supervised 0.80) 대비 0.617은 RL 탐색 여지가 남았음을 보여줌.
- `kerna-harness v2.2.0` SkillOpt(val-gated skill evolution) 제안으로 연결: WitnessPlay식 “실패 노출 프롬프트 합성 → 검증자 채점 → 소수 표적 업데이트”를 스킬 업데이트 게이트에 이식.

---

## 5. 게이트·테스트·정직 기록

- `matched-flops --strict-budget-cap`: **ALLOW** — 68 claims(39 win), block 0, warn 0, **budget_cap_checked 8 / exceeded 0** (승리 주장 중 후보 FLOPs ≥ 기준 FLOPs인 8건에만 FLOPs 필드를 부착; SDA처럼 후보가 더 싼 주장은 엄격 예산상한 규칙에 따라 FLOPs 필드 생략·본문 기재).
- `crest-strict`: 68 eval = 39 STRICT_IMPROVE · 27 REJECT_TIE_NOISE · 2 REJECT_WORST_REGRESS (`r64_p3_L512_speedup_wall_vs_1x`: 평균 1.060×지만 최악 시드 0.699× < 1.0; `r64_p3_L2048_speedup_wall_vs_1x`: 평균 1.180× 최악 시드 0.980× < 1.0 → 정직 기각). exit 1.
- `leakage-audit`: Part 1 CLEAN(학습 2,876 / 평가 1,792), Part 2 CLEAN(학습 3,936 / 평가 1,912; 짧은 parity/recall 행의 near-dup 904건 사전 제거). exact 0.
- `efficiency-roofline`: Part 1 SDA gate-proj **HONEST**(logical sparsity 0.9375; MFU 주장 안 함), Part 3 2DSD shared-KV **HONEST**(logical sparsity 0.75 = (K−1)/K; 논리 희소성을 MFU·속도로 혼동하지 않음, 측정 지연·속도는 별도 필드로만 기재).
- `anti-soup`: ALLOW_ORTHOGONAL 3 (SDA계 감쇠×rank-2 전이, value-diag×placement, shared-KV×spec-decode) · BLOCK_OVERLAP 1 (KDA×SDA = 같은 감쇠 게이트 역할 → 1:1 대결만) · WARN_CHECK 1 (5-trit actcal × DeltaProduct, 실측 −28.3pt A4 간섭).
- 정직 고지: (1) Part 1 `sda_g16_dp` 시드1 비수렴(0.070) — worst-seed 게이트가 정확히 포착. (2) Part 3 속도는 소형 CPU 토이·Python 루프 측정치로 GPU 대형 모델의 수치가 아님; 수락률 붕괴 문맥에서 속도 역전을 그대로 보고. (3) Part 2 `diag_value` +4.6pt는 A4 4× OOD 0.333→0.379의 부분 회복에 그침. (4) 초기 챌린지: Part 2 최초 구현에서 래퍼의 중첩 `head` 이름이 `seq_target_names`에서 누락되어 5-trit 기준선이 0.432로 오측정 → 수정 후 R61 시드0과 정확히 일치(0.66699) 재확인.

## 6. 산출물 (당시 라운드 전용 작업 폴더)

- 코드: `common.py`, `seq_layers.py`, `stack_quant.py`, `seq_part1_ref.py` (R61/R58에서 복사), `part1_sda.py`, `part2_linquant.py`, `part3_2dsd.py`, `part4_witnessplay.py`, `make_audit_data.py`, `build_summary.py`, `tests/test_core.py`
- 결과 집계: `results/r64_part1_agg_2027-01-02.json`, `r64_part1_latency_2027-01-02.json`, `r64_part2_agg_2027-01-02.json`, `r64_part3_2dsd_agg_2027-01-02.json`, `r64_part4_witnessplay_agg_2027-01-02.json`, `r64_summary_2027-01-02.json`, `r64_crest_evals_2027-01-02.json`, `r64_audit_data_2027-01-02.json`
- 게이트: `results/r64_gate_{matched_flops,crest_strict,leakage_p1,leakage_p2,roofline_p1,roofline_p3,antisoup_*}_2027-01-02.json`
- 원시 실행: `results/runs/` (Part1 36 + pilot, Part2 117+9, Part3 3 train+3 decode, Part4 9), 체크포인트 `results/ckpt/`, `results/ckpt_ref/`(R58 18개 동결, md5 동일)
- 보고서: `results/R64_2027-01-02.md`, `results/R64_overlap_matrix_2027-01-02.md`, `results/test_results_2027-01-02.json`
