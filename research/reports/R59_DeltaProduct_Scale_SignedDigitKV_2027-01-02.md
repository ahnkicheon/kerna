# 🧬 R59 — DeltaProduct S4/A5 + 토큰게이트 adaptive n_h · Unified LUT Signed-Digit K/V · MESH 실전감사

- 날짜: 2027-01-02 (KST) · 격리 폴더: 당시 라운드 전용 작업 폴더(본 리포에는 살균된 보고서만 수록)
- 비용: ₩0 (로컬 CPU만, 실행 시 네트워크 0) · 외부 리포 수정 0 · PII 0 · 사설 지식베이스 0 · 체크포인트 `results/ckpt/` 로컬 전용
- 3시드 `0/1/2` mean±std [worst seed], held-out 보정 시드 `100`(adaptive λ 확인), 자가의심 감사 포함
- 단위 테스트 `tests/test_core.py`: **42/42 PASS (100%)** → `results/test_results_2027-01-02.json`
- 게이트: `matched-flops --strict-budget-cap` → **ALLOW** (63 claims, 24 win, block 0, warn 0, budget_cap 14/14 통과) · `crest-strict` → 47 eval = **14 STRICT_IMPROVE · 33 REJECT_TIE_NOISE · 0 REJECT_WORST_REGRESS** (exit 1 = 일부 비승리, 정직 기록) · `leakage-audit` → **CLEAN** (train 600/eval 240, exact·near 0) · `mesh-belief-ledger` → **CLEAN** (50 rounds, findings 0)

## 결론 요약

| 파트 | 판정 | 한 줄 |
|---|---|---|
| Part 1 — S4 전이곡선 | **nh3/nh4 ADOPT · nh1/nh2 REJECT(미해결)** | S4(24원, odd 반사 포함): `nh1` 57.9/27.0/20.9/15.3%, `nh2` 84.4/56.1/30.4/18.8%, **`nh3` 100/100/99.9/87.9%**, **`nh4` 100/100/100/97.9%**. `nh2`는 S4를 풀지 못함 → 이 과제·예산에서 상전이 임계는 **n_h=3**. |
| Part 1 — A5 전이곡선 | **nh3 ADOPT(vs nh1·nh2) · nh4 REJECT(평균 열세)** | A5(60원 단순군): `nh1` 28.1/4.2/1.8/1.4%, `nh2` 82.7/49.4/24.1/10.8%, **`nh3` 92.7/72.6/46.8/30.4%** (시드2: 99.0/96.5/93.5/80.7로 사실상 해결, 시드1: 80.8/39.5/9.7/2.0), `nh4` 92.0/71.6/43.3/19.8% (mean < nh3). 시드 분산이 매우 큼(정직). |
| Part 1 — `adaptive_nh3` (후보) | **CONDITIONAL ADOPT (S4) / A5 부정** | S4: 정확도는 nh3와 동일(100/100/100/88.1)하게 유지하면서 **평균 2.218 스텝 [worst 2.323]** → 스텝 −26.1%, 재귀 FLOPs −19.4%, **총 FLOPs −3.65%** (64,253 vs 66,688), 대가 +396 params(+1.48%)·fine-tune 500스텝; 최악 시드 L64 71.9 vs nh3 75.7(정직한 소폭 열세). A5: 게이트가 k=3에 머물러 **절감 0%**(스텝 3.0, FLOPs +1.15%). |
| Part 2 — `signed_digit_lut_kv` (후보) | **CONDITIONAL ADOPT (메모리·곱셈 경로)** | N=256: **피크역전 0** — 3-plane LUT 35,904 B(**0.548× fp16**)·2-plane 25,664 B(0.392×) vs int4 naive 83,968 B(**1.281× 역전**)·3-plane dense 대조 101,440 B(1.548× 역전). 저장 7.5/5.0 bits per K or V value vs fp16 16. LUT == 동일 양자화의 dense-dequant 대조(score 최대오차 0.003= fp16 반올림). 품질: 3-plane cos 0.9911 ≈ int4 0.9905 (outlier) / 0.9937 vs 0.9950 (iid), 정확도 0.6315 vs fp16 0.6445(−1.3pt) → **품질 우위는 없음(REJECT_NO_WIN)**. 곱셈 −90.6%지만 **총 산술연산은 3-plane +3.7%**(V sign-add 지배), 2-plane −29.9%. |
| Part 3 — `mesh-belief-ledger` 실전감사 | **CLEAN** | `LESSONS_LOG.jsonl` R50–R58 가용 완료 엔트리(감사 중 R57·R58 로그 추가됨) → 50 가설 라운드: **ADOPT 20 / CONDITIONAL 14 / REJECT 16**, **적중률 0.400**, 부분적중률 0.540, **반증 16회**, ROI 0.540, grounded 1.0, findings 0. (제외 4: controls/overall/OVERALL, 미파싱 4: 상태 토큰 없음) |
| 전체 | **CONDITIONAL_ADOPT** | S4는 n_h=3이 실질 임계(adaptive가 S4에서 −3.65% FLOPs로 동일 정확도), A5는 nh3 우세지만 시드 분산 큼·adaptive 절감 없음. SD-KV는 피크역전 없이 int4급 품질·−90% 곱셈·−45~61% 피크를 냈으나 품질 자체의 개선은 없음. |

---

## Part 1 — DeltaProduct 비가환군 확장 (S4 / A5) + adaptive n_h

### 1.1 과제 (모두 query-at-end 분류 + 학습 길이 외삽)

토큰: 생성자 4종(0..3) + 항등 토큰(4), Q=5, PAD=6 (vocab 7). 학습 L∈[2,16] 가변·패딩, 평가 L=8,16 (ID) / 32 (OOD 2×) / 64 (OOD 4×), 평가 1024 샘플/시드.

| 과제 | 군 | 생성 토큰 (자연 표현 rank(P−I)) | 클래스 | chance |
|---|---|---|---|---|
| `s4` | S4 (24원) | 전치 (01) **1**, 3-순환 (012) **2**, 4-순환 (0123) **3**, 이중전치 (01)(23) **2**, 항등 | 24 | 4.17% |
| `a5` | A5 (60원 단순군) | 3-순환 (012) **2**, 5-순환 (01234) **4**(자연표현)/2(3차원), 3-순환 (123) **2**, 이중전치 (01)(23) **2**, 항등 | 60 | 1.67% |

- 이론 메모: S4와 A5는 모두 3차원 회전군(정육면체·정이십면체, SO(3))으로 충실히 표현되므로 **원리상 2개의 Householder 반사로 모든 원소가 표현 가능**하다(S4는 부호 비틀림 표현 std⊗sign). 그러나 이 학습 예산·초기화에서 옵티마이저는 그 2반사 표현을 찾지 못했다(S4 `nh2` 미해결). 자연 표현 기준 최소 반사 수는 S4 4-순환이 3, A5 5-순환이 4다.

### 1.2 모델·arm (모든 고정 arm이 **같은 투영 파라미터 집합** 공유, 차이는 스텝 할당뿐)

- 백본 2층, d=32, heads=2(dh=16), d_ff=64. 투영: q,k,v,u2,u3,u4 (d×d), α(채널 감쇠), β_j(j=1..4) — **고정 arm 파라미터 수 동일**(S4 26,696 / A5 27,884). adaptive는 토큰 게이트 `TokenGate(d→heads×3)`만 추가(+396, RNG 미소비 → 공유 가중치 초기화가 고정 arm과 비트 동일).
- 갱신 규칙: `S_t = diag(α) (H_k … H_1) S_{t-1} + β_1 k vᵀ`, `H_j = I − 2σ(β_j) u_j u_jᵀ` (강도 ∈(0,2), 2에서 정확한 반사), 읽기 `o = S_tᵀ q`.
- `gdn2_rank1`: β∈(0,1) 수축 rank-1(R56 대조, S4만 보충 실행).
- `deltaprod_nh1`: 반사 강도 2σ를 허용한 **1스텝 rank-1 대조군**(R56 자가의심 #1의 "계산량 맞춘 rank-1 대조").
- `deltaprod_nh2/nh3/nh4`: 토큰당 2/3/4 반사.
- **`adaptive_nh3`**: 토큰 임베딩에 대한 선형 게이트가 head별로 k∈{1,2,3} 로짓을 출력. **2단계 훈련**: (1) 게이트 고정·k=3 강제로 고정 nh3와 **비트 동일** 학습(S4 2000스텝/A5 3600스텝) → (2) 게이트 해금(초기 k=3, temp 0.5→0.25), 미분가능한 soft 혼합 `S=Σp_j S_j, o=Σp_j o_j`로 fine-tune(S4 500스텝/A5 300스텝, 백본 lr 0.1×, 게이트 lr 정상), 비용 페널티 λ=0.001을 fine 구간 25%에서 선형 램프. 추론은 하드 k* 스텝만 실행.

### 1.3 결과 (시드 0/1/2, 1024 샘플/시드, mean±std [worst], %)

**S4 (chance 4.2%)**

| arm | L=8 (ID) | L=16 (ID) | L=32 (OOD 2×) | L=64 (OOD 4×) | FLOPs/토큰 | params |
|---|---|---|---|---|---|---|
| `gdn2_rank1` (보충) | 13.9±2.4 [11.1] | 4.5±0.2 [4.2] | 4.3±0.7 [3.7] | 3.7±0.4 [3.4] | 58,496 | 26,696 |
| `deltaprod_nh1` | 57.9±12.9 [44.7] | 27.0±10.9 [14.7] | 20.9±10.9 [8.7] | 15.3±7.5 [6.8] | 58,496 | 26,696 |
| `deltaprod_nh2` | 84.4±10.3 [73.0] | 56.1±8.3 [47.1] | 30.4±2.8 [27.1] | 18.8±7.3 [10.4] | 62,592 | 26,696 |
| **`deltaprod_nh3`** | **100.0±0.0** | **100.0±0.0** | **99.9±0.1 [99.9]** | 87.9±11.9 [75.7] | 66,688 | 26,696 |
| **`deltaprod_nh4`** | **100.0±0.0** | **100.0±0.0** | **100.0±0.0** | **97.9±1.8 [95.8]** | 70,784 | 26,696 |
| `adaptive_nh3` | 100.0±0.0 | 100.0±0.0 | 100.0±0.1 [99.9] | 88.1±14.5 [71.9] | **64,253** (mean steps 2.218) | 27,092 |

- S4 L64 시드별: nh3 [0.887, 0.757, 0.994], nh4 [0.958, 0.985, 0.993], adaptive [0.926, 0.719, 0.999].
- adaptive 게이트 분포(전체 토큰·층·head): k=1 35.7%, k=2 6.7%, k=3 57.5%. 토큰별 평균 k: 전치(0) 1.75 · 3-순환(1) 2.50 · 4-순환(2) 2.50 · 이중전치(3) 2.42 · 항등(4) 1.83 · Q(5) 2.75 (방향은 합리적이나 시드별 변동 큼, §5).
- 연산: adaptive FLOPs k=1 59,264 / k=2 63,360 / k=3 67,456. 측정 mean steps 2.218 → 64,253(고정 nh3 66,688 대비 **−3.65%**; 재귀만 보면 4,128→3,327/layer, **−19.4%**). 고정 arm들은 FLOPs +7.0%(nh2)·+14.0%(nh3)·+21.0%(nh4) vs nh1, 파라미터 동일 — 모든 승리 claim에 후보/기준 FLOPs를 명시해 `--strict-budget-cap` 14건 전부 통과(baseline FLOPs ≤ candidate).

**A5 (chance 1.7%)**

| arm | L=8 (ID) | L=16 (ID) | L=32 (OOD 2×) | L=64 (OOD 4×) | FLOPs/토큰 | params |
|---|---|---|---|---|---|---|
| `deltaprod_nh1` | 28.1±6.8 [23.9] | 4.2±1.5 [3.3] | 1.8±0.1 [1.7] | 1.4±0.6 [0.8] | 58,496 | 27,884 |
| `deltaprod_nh2` | 82.7±16.1 [64.3] | 49.4±24.5 [21.3] | 24.1±19.4 [3.5] | 10.8±13.3 [1.7] | 62,592 | 27,884 |
| **`deltaprod_nh3`** | **92.7±10.3 [80.8]** | **72.6±29.6 [39.5]** | **46.8±42.7 [9.7]** | **30.4±43.7 [2.0]** | 66,688 | 27,884 |
| `deltaprod_nh4` | 92.0±6.1 [88.3] | 71.6±15.6 [57.6] | 43.3±21.2 [27.1] | 19.8±18.6 [7.0] | 70,784 | 27,884 |
| `adaptive_nh3` | 93.0±9.6 [81.9] | 72.6±31.7 [37.1] | 47.4±43.6 [9.1] | 29.2±41.1 [2.6] | 67,456 (steps 3.000) | 28,280 |

- A5 시드별 L32/L64: nh3 `[0.373,0.097,0.935]/[0.086,0.020,0.807]`, nh4 `[0.271,0.354,0.673]/[0.070,0.112,0.411]`, nh2 `[0.420,0.267,0.035]/[0.260,0.047,0.017]`. 시드2에서 nh3가 99.0/96.5/93.5/80.7로 A5를 사실상 해결; 시드1은 80.8/39.5/9.7/2.0. **최악 시드가 지배적**이며 nh4가 일부 시드(L32·L64 시드2)에서 nh3보다 낫지만 평균은 nh3 우세.
- adaptive A5: 게이트가 끝까지 k=3(100%)에 머물러 절감 0, 게이트 오버헤드로 FLOPs +1.15%(67,456 vs 66,688). 정확도는 nh3와 사실상 동일(같은 백본에서 출발해 fine-tune).

### 1.4 Part 1 판정

- **S4**: `nh3` **ADOPT** vs `nh1`(L32 99.9 vs 20.9)·`nh2`(99.9 vs 30.4) — 이 과제·예산에서 n_h=2로는 부족; `nh2` **ADOPT** vs `nh1`(부분 개선, 30.4 vs 20.9, 해결 아님). `nh4` **ADOPT** vs `nh3` OOD 4× 97.9 [95.8] vs 87.9 [75.7] (추가 1스텝이 장문 안정성 구매, FLOPs +6.1%). `nh1` > `gdn2_rank1`(L8 57.9 vs 13.9, 같은 FLOPs) — 반사 강도 2σ 허용만으로 rank-1이 개선.
- **A5**: `nh3` **ADOPT** vs `nh1`(L8 92.7 vs 28.1)·`nh2`(L16 72.6 vs 49.4); `nh4` **REJECT_NO_WIN** (평균 nh3 미만); `nh2` **ADOPT** vs `nh1`(부분). A5는 nh3로 "해결 가능"이나 시드 분산이 커 최악 시드 주장은 약함.
- **adaptive**: S4 **CONDITIONAL ADOPT** — nh3와 동일 정확도로 FLOPs −3.65%(스텝 −26.1%), 단 최악 시드 L64 −3.8pt(nh3 75.7 vs 71.9)·+396 params·추가 500 fine-tune 스텝. A5는 **게이트 미작동(k=3 고정, 절감 0)**으로 부정. 게이트의 토큰별 배분은 시드마다 달라 "의미론적으로 최소 반사 수를 학습했다"고 주장하지 않는다.

---

## Part 2 — Unified LUT Signed-Digit K/V (`arXiv:2608.03229` 클린룸)

### 2.1 세계·arm

- 세계: 연상 회상 어텐션 — N=256 KV 슬롯, d=64, 16클래스(정규직교 프로토타입), 질의 256개(저장 키 + 잡음 0.12×key std), logit scale은 평균 자기 내적이 6이 되도록 설정(날카롭지만 포화 전). 두 regime: **outlier**(채널 스케일 log-normal σ=0.55 + 토큰 스케일 변동) / iid. 시드 0/1/2.
- 부호 자릿수 양자화: 그룹 G=32마다, plane p=1..P에 대해 잔차를 `s_{g,p}·d_{g,p}` (d∈{−1,0,1})로 그리디 Lloyd 분해(초기 s 4개 격자 + 5회 반복), 스케일 fp16. K·V를 K/V 블록 코드로 저장(b=4 trit → 1 uint8/블록 = 2 bits/trit).
- LUT 어텐션: 질의당 블록별 `LUT[blk, code]=Σ_j q_j·digit(code)_j` (81엔트리, **plane 공통** — digit 테이블이 plane 독립이므로 LUT 5,184 B/질의) → `score = Σ_p Σ_g s^K_{key,g,p} Σ_블록 LUT[blk, code]`, V는 부호-가산(digits × attn·scale, 곱셈 없이 mask add/sub). **K/V 밀집 물질화 0**.
- arms: `fp16_kv_attn`(천장) · `int8_naive_kv` · `int4_naive_kv`(밀집 fp16 역양자화 → 피크역전 대조) · **`sdkv_2plane_lut` / `sdkv_3plane_lut`** · **대조 `sdkv_2plane_dense` / `sdkv_3plane_dense`**(동일 양자화 + 밀집 dequant + dense attention).

### 2.2 품질 (3시드 mean [worst])

| regime | arm | 정확도 | 보존율 | 출력 cos | 출력 MSE | 어텐션 MSE | LUT↔dense score 최대오차 |
|---|---|---|---|---|---|---|---|
| outlier | `fp16_kv_attn` | 0.6445 [0.5312] | 1.000 | 1.0000 | 0 | 0 | — |
| outlier | `int8_naive_kv` | 0.6419 [0.5312] | 0.996 | 1.0000 | 0 | 4.9e-9 | — |
| outlier | `int4_naive_kv` | 0.6315 [0.5234] | 0.980 | 0.9905 | 3.3e-4 | 1.5e-6 | — |
| outlier | **`sdkv_3plane_lut`** | 0.6315 [0.5391] | 0.980 | 0.9911 | 3.4e-4 | 4.4e-6 | 0.0030 (out 4.7e-4) |
| outlier | `sdkv_2plane_lut` | 0.6237 [0.5430] | 0.967 | 0.9662 | 1.3e-3 | 2.3e-5 | 0.0034 (out 4.6e-4) |
| outlier | `sdkv_3plane_dense` (대조) | 0.6328 [0.5430] | 0.981 | 0.9911 | 3.4e-4 | 4.4e-6 | (동일) |
| iid | `fp16_kv_attn` | 0.8125 [0.8047] | 1.000 | 1.0000 | 0 | 0 | — |
| iid | `int4_naive_kv` | 0.8112 [0.7969] | 0.998 | 0.9950 | 9.9e-5 | 4.4e-7 | — |
| iid | **`sdkv_3plane_lut`** | 0.8034 [0.7852] | 0.989 | 0.9937 | 1.2e-4 | 2.5e-6 | 0.0020 |
| iid | `sdkv_2plane_lut` | 0.7826 [0.7695] | 0.963 | 0.9789 | 4.8e-4 | 1.5e-5 | 0.0027 |

- LUT 경로와 dense-dequant 대조는 **같은 양자화**에서 수치적으로 동치: score 최대오차 ≈ fp16 반올림 크기(0.002~0.003), 출력 최대오차 ≤ 5e-4; outlier 시드0에서 경계 argmax 한 건 차이(0.539 vs 0.543)로 정확도 평균 0.0003 차이.
- 품질 판정: `sdkv_3plane_lut`는 **int4 naive와 동급**(cos +0.0006 outlier/−0.0013 iid, acc 동일/Δ−0.8pt, `REJECT_NO_WIN`/`REJECT_TIE_NO_WIN`), fp16 대비 −1.3pt(outlier)/−0.9pt(iid) **REJECT_NO_WIN**. `sdkv_2plane_lut`는 int4보다 열세(cos 0.966 vs 0.991 outlier). **양자화 품질 자체의 우위는 입증되지 않음** — 이 후보의 승리는 메모리·곱셈·물질화 회피에 있다.

### 2.3 저장·피크 메모리 (K와 V 합산, 질의 1회 기준; N=256, d=64, G=32, b=4)

| arm | bits per K or V value | 저장 KV B | 작업 B/질의 | **피크 B/질의** | 피크/fp16 | **피크역전** |
|---|---|---|---|---|---|---|
| `fp16_kv_attn` | 16.0 | 65,536 | 0 | 65,536 | 1.000 | False |
| `int4_naive_kv` | 4.5 | 18,432 | 65,536 (밀집 fp16) | 83,968 | **1.281** | **True** |
| `int8_naive_kv` | 8.5 | 34,816 | 65,536 | 100,352 | 1.531 | True |
| **`sdkv_3plane_lut`** | 7.5 (cold 5-trit 6.3) | 30,720 | 5,184 (LUT) | **35,904** | **0.548** | **False** |
| **`sdkv_2plane_lut`** | 5.0 (cold 5-trit 4.2) | 20,480 | 5,184 (LUT) | **25,664** | **0.392** | **False** |
| `sdkv_3plane_dense` (대조) | 7.5 | 30,720 | 65,536+LUT | 101,440 | 1.548 | True |
| `sdkv_2plane_dense` (대조) | 5.0 | 20,480 | 65,536+LUT | 91,200 | 1.392 | True |

- 문맥 길이 스케일(피크/fp16): N=64 → 3-plane 0.785·2-plane 0.629; N=256 → 0.548·0.392; N=1024 → 0.489·0.332 (LUT는 질의당 고정 5,184 B라 N이 커질수록 비율 개선). int4 naive는 N과 무관하게 1.281로 항상 역전.
- 저장 레이아웃: 런타임 블록 코드 = 1 byte/4 trit(2 bits/trit). 5-trit 패킹(1.6 bits/trit)은 `pack_trits/unpack_trits`로 구현·테스트했고 cold 저장 기준 2-plane 4.2 / 3-plane 6.3 bits/value(피크 회계에는 보수적으로 런타임 레이아웃 사용).

### 2.4 연산 (질의 1회, N=256, d=64)

| arm | 곱셈 | 덧셈 | 룩업 | 산술 합 | fp16 대비 산술 | fp16 대비 곱셈 |
|---|---|---|---|---|---|---|
| `fp16_kv_attn` | 32,768 | 32,768 | 0 | 65,536 | 1.000 | 1.000 |
| `int4_naive_kv` (밀집 dequant) | 65,536 | 32,768 | 0 | 98,304 | 1.500 | 2.000 |
| **`sdkv_2plane_lut`** | **2,048** | 43,904 | 8,192 | **45,952** | **0.701** | **0.062** |
| **`sdkv_3plane_lut`** | **3,072** | 64,896 | 12,288 | 67,968 | **1.037** | **0.094** |

- 점수 경로는 LUT(질의당 1,920 add 빌드 + 룩업/합)로 곱셈을 거의 제거(곱셈 −90.6% / −93.8%)하지만, **V 누적이 P×부호-가산(3-plane 49,152 adds)**을 써서 3-plane 총 산술은 fp16 대비 +3.7%다. 2-plane은 총 산술도 −29.9%. 룩업은 산술과 별도로 집계했다.

### 2.5 Part 2 판정

- **메모리/피크역전**: **ADOPT** — 3-plane LUT 피크 35,904 B(0.548× fp16, −45.2%), 2-plane 25,664 B(0.392×, −60.8%) vs int4 naive 83,968 B(+28.1% 역전)·dense 대조 101,440 B(+54.8% 역전). 피크역전 **0** 확인.
- **곱셈 감축**: **ADOPT** — 3-plane 곱셈 −90.6%, 2-plane −93.8%; 총 산술은 2-plane만 −29.9%, 3-plane은 +3.7%(정직한 손실, V 누적이 병목).
- **품질**: **REJECT_NO_WIN** — 3-plane은 int4 동급(엄격 개선 없음), fp16 대비 −1.3pt; 2-plane은 int4 미만. "정밀도 손실 없이 압축"은 아님.
- **경로 등가성**: **ADOPT(구조)** — LUT == 동일 양자화의 dense-dequant(fp16 반올림 수준), 대조 대비 피크 −64.6%.
- 종합: **CONDITIONAL ADOPT** — 피크역전 없는 KV 캐시·곱셈 감축 경로로 채택 가능하나 품질 이득은 없고 3-plane의 V 누적이 다음 병목.

---

## Part 3 — `kerna-harness v2.0.0` `mesh-belief-ledger` 실전 감사

- 입력: 비공개 운영 로그 `LESSONS_LOG.jsonl`(읽기 전용, 해시 불변 테스트 통과)의 완료 실험 **R50–R58** (실행 중 R57·R58 엔트리가 로그에 추가되어 포함; 가용 범위 전체). 엔트리별 `verdicts` 딕셔너리의 각 가설을 MESH 라운드(belief·mechanism·intervention·expected_outcome·observed_outcome·status·evidence)로 변환.
- 상태 매핑: 텍스트 앞 3토큰의 상태 키워드(CONDITIONAL*→CONDITIONAL; ADOPT*/CONFIRMED/RESOLVED→ADOPT; REJECT*/NO_WIN/HONEST_NO_WIN/TIE/MIXED→REJECT)를 우선, 없으면 R50처럼 키에 박힌 상태 토큰(`..._REJECT`, `..._ADOPT_modest`) 사용. 비가설 키 4개(`controls`, `R54 overall`, `R56 OVERALL`, `R58 OVERALL`) 제외, 상태 토큰이 없는 4개(`R50:P2_4bit_ceiling`, `R53:P2_Sapience_reproduction`, `R55:P2_S2_S3_ablations`, `R58:P2_LOO`) 미파싱 기록. R58의 `RESOLVED (falsification NOT triggered)`→ADOPT, `DIAGNOSTIC ADOPT`→ADOPT로 매핑.
- 예산·gain은 로그에 없어 **ledger 기본값**(budget 1.0, gain ADOPT 1.0/CONDITIONAL 0.5/REJECT 0.0) 사용 — `budget_source=default, gain_source=derived`.

**결과 (`results/r59_gate_mesh_belief_ledger_2027-01-02.json`, exit 0)**

| 지표 | 값 |
|---|---|
| verdict | **CLEAN** (findings 0, STALE_REFUTED_HYPOTHESIS 0, UNGROUNDED_BELIEF 0) |
| rounds / hypotheses | 50 / 50 (중복 hypothesis_id 없음 → 반증 횟수 per hypothesis ≤1) |
| ADOPT / CONDITIONAL / REJECT | 20 / 14 / 16 (**반증 16회**) |
| 적중률 hit_rate / 부분적중률 | **0.400** (20/50) / **0.540** (20+0.5×14)/50 |
| grounded_ratio / stale_reinsertions | 1.000 / 0 |
| total_budget / total_gain / **ROI** | 50.0 / 27.0 / **0.540** |
| action | INVEST 20 (모두 ADOPT) · PROBE 30 (CONDITIONAL/REJECT) · RETIRE 0 |

- **`next_budget_weights`**: 상위 20개 전부 INVEST, 가중치 **0.035294** 동률(기본 gain/budget이 상태만으로 결정되므로 같은 상태의 가설은 모두 동점). 상위권 예: `P1_deltaprod_vs_rank1`, `P1_deltaprod_nh2`, `P1_selfdoubt_2step_rank1`, `P1_gdn2_2step_refl`, `P1_H1_neo_late_vs_early_uniform`, `P1_candidate_vs_dense`, `P1_qat`, `P2_S1_sapience_v2`. PROBE(반증 1회)는 낮은 가중치, RETIRE는 없음(반증 임계 2 미달).
- 해석: R50–R58은 가설 대부분이 라운드마다 새로 정의되어 재투입·반복 반증 구조가 없었고(반증 횟수 per hypothesis 0/1, stale 0), 로그에 예산/gain이 없어 `next_budget_weights`의 변별력은 "상태(ADOPT>CONDITIONAL>REJECT)" 이상은 아니다. 이것이 이 감사로 얻은 정직한 한계다.

---

## 4. 게이트·테스트

- `matched-flops --strict-budget-cap` (`results/r59_gate_matched_flops.json`): **ALLOW, exit 0** — claims 63(win 24), block 0, warn 0, info 0, **budget_cap_checked 14 / exceeded 0**. 승리 claim(Part 1 nh3·nh4·nh1>gdn2, Part 2 메모리·곱셈·2-plane 산술)에는 모두 수치 기준선과 최악 시드가 있고, FLOPs를 명시한 14개 승리 claim은 모두 baseline FLOPs ≤ candidate FLOPs(예: nh3 vs nh1 66,688 ≥ 58,496; nh4 vs nh3 70,784 ≥ 66,688). adaptive의 정확도 claim은 후보가 더 싸므로 FLOPs 수치를 넣지 않았고(비용 주장으로만 기록), 손실/타이(adaptive vs nh3 A5·A5 nh4 vs nh3·SD-KV 품질)는 `REJECT_NO_WIN`/`REJECT_TIE_NO_WIN`으로 그대로 기록.
- `crest-strict` (`results/r59_gate_crest_strict.json`): 47 eval = **14 STRICT_IMPROVE · 33 REJECT_TIE_NOISE · 0 REJECT_WORST_REGRESS**, exit 1(비승리 존재, 의도된 정직 기록). STRICT_IMPROVE는 S4 nh3>nh1·nh2, nh4>nh3, nh1>gdn2, A5 nh3>nh1·nh2, nh2>nh1, Part 2 메모리·곱셈·2-plane 산술 등. REJECT_TIE_NOISE에는 adaptive의 S4 L64(평균 +0.20pt < margin 1pt, 최악 시드 0.719<0.757), A5 adaptive-vs-nh3, SD-KV 품질·등가성 등이 포함.
- `leakage-audit` (`results/r59_gate_leakage_p1.json`): **CLEAN** — train 600 / eval 240 (S4·A5 각 300/120), exact 0, near 0, ratio 0.0; eval은 train과 exact·trigram Jaccard≥0.7 근접 중복 제거 후 구성.
- `mesh-belief-ledger`: **CLEAN** (위 Part 3).
- 단위 테스트: **42/42 PASS, 0.36s** (`results/test_results_2027-01-02.json`). 그룹 차수·생성·rank, 과제 배치, arm 파라미터/초기화 동일성, adaptive 강제 k == 고정 nh_k(전방 수치 동일), soft 혼합 게이트 gradient, 디지트 테이블·인코딩·5-trit 패킹·양자화·LUT 등가·메모리/연산 회계, MESH 파서·payload 50라운드·하네스 CLEAN, 요약/게이트 산출물 검사.

---

## 5. 자가의심 감사 (self-doubt audit)

1. **S4/A5 난이도와 "n_h 임계" 주장의 범위**: S4·A5는 SO(3) 회전군으로 2반사 표현이 이론상 가능하지만 `nh2`는 해결하지 못했다(S4 84/56/30/19%, A5 83/49/24/11%). 이는 "n_h=2가 원리적으로 불가능"이 아니라 **이 초기화·최적화·학습예산에서 찾지 못했다**는 실증이다. 생성 토큰 집합·시드 수(3)·길이 범위를 바꾸면 결과가 달라질 수 있다. 반면 `nh1`은 β∈(0,2) 반사까지 허용해도 S4 21%(L32)·A5 1.8%로 구조적으로 부족(한 번의 반사로는 3·4·5-순환 불가).
2. **과제별 학습 설정 차이**: S4는 2000스텝·batch 48·lr 2e-3, A5는 3600스텝·batch 24·lr 3e-3. 과제 난이도(60클래스)에 맞춘 것이라 **과제 간 비교가 아니라 과제 내 arm 비교**로만 주장한다(과제 내에서는 모든 arm 동일 예산). A5는 여전히 포화 전이며 시드 분산이 크다(최악 시드 L32 9.7%, 최고 시드 93.5%). A5 "nh3 ADOPT"는 평균·3시드 우위에 근거하며 단일 시드에서는 불안정.
3. **adaptive 2단계 훈련의 비교 공정성**: adaptive 1단계는 고정 nh3와 비트 동일(초기화 RNG 미소비 게이트, k=3 강제)이므로 정확도 차이는 순수하게 fine-tune(게이트+백본 lr 0.1×) 효과다. 대가는 **추가 fine-tune 500스텝(S4)/300스텝(A5)**이라는 훈련 비용(추론 비용 아님)과 게이트 +396 파라미터. 또한 λ=0.001은 시드0 파일럿에서 0.002(게이트가 k=1로 조기 붕괴, 정확도 43%) 대비 선택했고, held-out 시드100에서 확인했다(100/100/100/96.4, 평균 2.563스텝 — 평가 시드들 2.16~2.32보다 보수적). 최악 시드 L64는 nh3 75.7 vs adaptive 71.9로 소폭 낮고, `crest-strict`에서도 margin 미달 REJECT_TIE_NOISE다. S4 게이트 토큰별 k는 시드마다 순서가 달라(3-순환 토큰이 3.0/2.5/2.0) **의미론적 최소 반사 수를 학습했다고 주장하지 않는다**. A5는 게이트가 전혀 압축하지 못했고(k=3 100%), 300 fine 스텝으로는 부족했다는 것이 정직한 결론.
4. **초기화·수치 안정성 이력**: adaptive의 soft 상태 혼합에 hard+STE를 겹치면 시간 방향 야코비안이 2배가 되어(α≈1, b≈0) 기울기가 폭주(수천)했고, 이를 제거(출력만 STE/최종적으로 완전 soft 혼합+하드 평가)해 안정화했다. 또한 adaptive 게이트 초기화가 RNG를 소비하면 공유 가중치 초기화가 고정 arm과 달라지므로(seed0에서 정확도 62% vs 100%) RNG 미소비 `TokenGate`로 고정 arm과 초기화를 일치시켰다.
5. **Part 2 세계·지표의 한계**: 합성 연상 회상 세계(N=256, d=64, 16클래스, logit scale로 평균 자기 내적 6)로 fp16 천장 정확도가 53~82%인 부분 포화 영역이다(완전 포화면 양자화 차이가 더 드러나거나 덜 드러날 수 있음). G=32, b=4, P∈{2,3}만 시험했다. LUT가 plane 공통임을 구현 중 발견해 LUT 5,184 B로 회계했고, 런타임 블록 코드는 2 bits/trit(5-trit cold 패킹보다 큼)로 보수적으로 계산했다. 밀집 대조는 fp16으로 dequant하므로 LUT(fp32 누적)와 0.002~0.003의 차이가 생기며 경계 argmax 한 건이 뒤집혔다. V 누적이 3-plane 총 산술 +3.7%의 원인이며 LUT 최적화 여지는 K 점수 경로에 국한된다. 어텐션 가중치 MSE는 ~1e-5로 매우 작아 지표 변별력이 낮다.
6. **Part 3 매핑의 주관성**: `expected_outcome`은 로그에 명시가 없어 "가설 성립 시 ADOPT"라는 균일 문장으로 채웠고, `mechanism`은 엔트리 제목, `observed_outcome`은 verdict 원문이다. 상태 토큰이 없는 4개 verdict와 비가설 키 4개는 제외했으며, 예산·gain 기본값 때문에 `next_budget_weights`가 상태별 동률(INVEST 20개 모두 0.035294)이 된다. 반증 횟수는 라운드 수준(16)이지 반복 재투입 가설별 횟수가 아니다 — 로그에 그런 재투입 구조가 없기 때문이다.
7. **실행 환경**: 호스트 부하(loadavg 2~8.8)로 작업당 벽시계가 2배 이상 흔들려, Part 1은 시간제한 체크포인트·재개(`R59_TIME_LIMIT`, `results/ckpt/prog_*.pt`)로 진행했다. S4 시드0 고정 arm 4개는 동일 설정의 파일럿 실행 결과를 `provenance` 표시와 함께 정규 run으로 편입했다(체크포인트는 없음). `gdn2_rank1`은 S4만 보충 실행(3시드)했고 A5에는 없다.
8. **튜닝 분리**: 평가 시드 0/1/2는 임계값 선택에 쓰지 않았다(λ는 파일럿 후 시드100 확인). 모든 승리·손실·타이 63 claim·47 eval을 빠짐없이 기록했다.

---

## 6. 한계와 다음 단계

- **Part 1**: (a) S4/A5 3차원 회전 표현(2반사)을 유도하는 초기화/정규화(예: 회전행렬 스펙트럼 제약, u_j 직교화)로 "이론 하한 vs 학습 하한" 분리; (b) A5 더 긴 학습·더 큰 batch로 포화; (c) adaptive의 게이트를 토큰-ID 테이블로·λ 스케줄 튜닝, A5에서도 압축이 일어나게 fine-tune 예산 확대; (d) C11 커널 `kerna_deltaprod.h`에 n_h·게이트 선택 파라미터화.
- **Part 2**: 실제 트랜스포머 KV 분포(학습 모델의 K/V)에서 재검증, K/V 혼합 정밀도(예: K 3-plane·V 2-plane), V 누적의 LUT/저비트 최적화로 3-plane 총 산술 역전 해소, N·d·G·b 스윕, 5-trit 패킹을 런타임 경로에 반영한 피크 재측정.
- **Part 3**: LESSONS_LOG에 `expected_outcome`·`budget`·`gain`·`hypothesis_id`를 기록하도록 스키마 개선(그래야 `next_budget_weights`와 stale-refuted가 실질 변별력을 가짐).

## 7. 재현

```bash
cd <당시 라운드 전용 작업 폴더>
./run_r59.sh     # Part1(resume-safe) → Part2 → summary → gates → Part3 → tests (로컬 CPU, ₩0)
```
게이트 CLI: kerna-harness에서 `python3 -m kerna_harness matched-flops|crest-strict|leakage-audit|mesh-belief-ledger ... --json --out ...`.

## 8. 산출물

- `results/R59_2027-01-02.md` (본 보고서)
- `results/r59_part1_agg_2027-01-02.json` (2과제×5arm(+S4 gdn2 보충)×4길이, seeds), `results/runs/p1_*.json` 30개(+pilots)
- `results/r59_part2_raw_2027-01-02.json`, `results/r59_part2_agg_2027-01-02.json` (품질·메모리·연산·스케일링)
- `results/r59_part3_mesh_payload_2027-01-02.json` (50 rounds), `results/r59_part3_mesh_audit_2027-01-02.json`, `results/r59_gate_mesh_belief_ledger_2027-01-02.json`
- `results/r59_summary_2027-01-02.json` (63 claims), `results/r59_crest_evals_2027-01-02.json` (47 evals)
- `results/r59_gate_matched_flops.json` (ALLOW), `results/r59_gate_crest_strict.json` (14/33/0), `results/r59_gate_leakage_p1.json` (CLEAN)
- `results/test_results_2027-01-02.json` (42/42 PASS)
- `results/data/p1_train_samples.jsonl`, `p1_eval_samples.jsonl`
- `results/ckpt/` 로컬 전용 체크포인트(`p1_*.pt`) — 외부 게시 0
- 코드: `common.py`, `seq_layers.py`, `part1.py`, `run_specs.py`, `sdkv.py`, `part2_sdkv.py`, `part3_mesh.py`, `build_summary.py`, `tests/test_core.py`, `run_r59.sh`, `README.md`, `pilots/`(파일럿·λ 확인)

## 9. 최종 판정 요약

| 항목 | 판정 | 핵심 근거 |
|---|---|---|
| Part 1 S4 `nh3` | **ADOPT** | 100/100/99.9/87.9 vs nh1 20.9·nh2 30.4 (L32); FLOPs +14.0%/+6.5% 명시 |
| Part 1 S4 `nh4` | **ADOPT** | OOD 4× 97.9 [95.8] vs nh3 87.9 [75.7]; FLOPs +6.1% |
| Part 1 A5 `nh3` | **ADOPT(vs nh1·nh2)** | L8 92.7 vs 28.1/82.7, L16 72.6 vs 4.2/49.4; 최악 시드 분산 큼 |
| Part 1 A5 `nh4` | **REJECT_NO_WIN** | 평균 92.0/71.6/43.3/19.8 < nh3 |
| Part 1 `adaptive_nh3` | **CONDITIONAL ADOPT (S4) / A5 부정** | S4 동일 정확도로 스텝 −26.1%·총 FLOPs −3.65%, 최악 시드 L64 −3.8pt; A5 절감 0% |
| Part 2 SD-KV 메모리/곱셈 | **ADOPT** | 피크역전 0: 0.548×/0.392× fp16 (int4 naive 1.281× 역전), 곱셈 −90.6%/−93.8% |
| Part 2 SD-KV 품질 | **REJECT_NO_WIN** | 3-plane ≈ int4(cos 0.991), fp16 −1.3pt; 2-plane < int4 |
| Part 2 종합 | **CONDITIONAL ADOPT** | 피크역전 0·곱셈 감축·경로 등가 확인, 품질 이득 없음·3-plane 총 산술 +3.7% |
| Part 3 MESH 감사 | **CLEAN** | 50 rounds(R50–R58), 20/14/16, hit 0.400, 반증 16, ROI 0.540, findings 0 |
| 게이트/테스트 | matched-flops **ALLOW**(63/24 win/0 block/0 warn, budget cap 14/14) · crest-strict 14/33/0 · leakage **CLEAN** · tests 42/42 | 정직 판정 |
| 비용/위생 | ₩0 로컬 CPU · 실행 시 네트워크 0 · 외부 리포 0 · PII 0 · private knowledge base 0 · 체크포인트 로컬 전용 | — |
