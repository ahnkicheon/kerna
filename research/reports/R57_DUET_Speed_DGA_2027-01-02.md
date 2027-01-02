# R57 — Beyond DUET (마스터 없는 5-trit) · Beyond Latent Speed Law (오차/에너지 연동 정지) · Beyond DGA (에너지-깁스 RL)

- 날짜: 2027-01-02 · 격리 폴더: 당시 라운드 전용 작업 폴더(본 리포에는 살균된 보고서만 수록)
- 비용: ₩0 (로컬 CPU만, 프로세스당 1스레드) · 실행 시 네트워크 0 · 외부 리포 수정 0
- 가중치: `results/ckpt/` 로컬 전용(외부 게시 0) · PII 0 · 사설 지식베이스 0
- 시드: 모든 파트 `0/1/2` (mean±std + 최악 시드) · 게이트: `kerna-harness v1.9.0`
- 원천 논문(웹 확인): DUET `arXiv:2612.18371v1` · Latent Reasoning Dynamics `arXiv:2612.02425v1` · DGA `arXiv:2612.45238v1`

## 한눈에 보기 (정직 판정)

| 파트 | 가설 | 판정 |
|---|---|---|
| P1 | DUET 이산 전이를 Kerna `5-trit` + R54 활성 캘리브레이션 `G-search` 스케일로 확장하면 FP32 마스터 없이 STE 천장(1.000)에 도달하며 학습 메모리가 크게 줄어든다 | **CONDITIONAL ADOPT** — 검증선택 체크포인트에서 3시드 모두 k=4/8/16 `1.000 [최악 1.000]` (STE 마스터와 동일 천장), 학습상태 **17.38 b/w 피크 · 10.98 b/w 지속** vs STE 마스터 **128 / 96 b/w** (**7.4× / 8.7× 절감**). 단 **최종 스텝**에서는 이산 진동으로 0.906 [0.718] < STE 1.000 → 마지막 스텝만 보면 미달. 원문 `AbsMean` ternary 그리드는 이 규모에서 붕괴(0.059) |
| P2 | 속도/업데이트 크기를 잔차 에너지(엔트로피) 감소율과 결합한 `landscape_aware_stop`이 깊이 기반 감속/고정 정지보다 동일 평균 FLOPs에서 낫다 | **ADOPT (깊이·속도 기반 대비) / CONDITIONAL (고정 깊이 대비)** — 깊이기반 `depth_decay_stop`·개별속도 `speed_only_stop`에 전 예산에서 +10~13pt; 예산 4.0에서 평균 3.44루프로 0.7874(고정 k=4: 4.0루프 0.7961), 쉬움/어려움 스텝 분리도 **+3.01** (고정 0.00, depth_decay −2.58). 예산 2.0에서는 고정 깊이 k=2를 +2.0pt 상회. 루프 3 이상에서는 정확도 곡선이 포화돼 최고 고정깊이와의 차이는 미미 |
| P3 | 대조 에너지 랭킹 + 가중 정렬(DGA)이 R52의 제약 다중홉 과제에서 GRPO를 이긴다 | **REJECT** — GRPO 0.1427 [0.1311] 최강, `dga_no_energy` 0.1416 [0.1196] 동률, `dga_energy_rank` 0.1276, `dga_paper` 0.0957, `grpo_energy_hybrid` 0.1012 (SFT 베이스 0.1313 미만으로 붕괴). 미학습(held-out) 프롬프트에서는 어떤 RL 팔도 베이스(0.1143)를 넘지 못함 |

---

## Part 1 — Beyond DUET: 마스터 없는 5-trit 학습

### 설정 (R54 Part 1 / R50 프로토콜 재현)
- 모델: `EchoLoopTransformer57` d=64, dff=128, R=2, heads=4 (41,537 파라미터; 양자화 대상 8행렬 40,960), World57 `circle_add`(64클래스, b=(1,2,4,8)), k=2 학습손실(`ce_final + 0.5·ce_steps`).
- fp32 베이스 3시드 재학습: 모두 k=1/2/4/8 `1.000` (R54 재현).
- 5-trit 형식: 코드 q∈{−1,0,+1} × 행별 fp16 스케일(31개 G-search 후보 `s=maxabs·2^(g/16)`, 활성 Hessian H에 대한 출력공간 오차 `d^T H d` 최소), 5 trit→1바이트(3⁵=243) = **1.6 b/w** + 스케일 0.25 b/w.
- 캘리브레이션 재현: step-0 actcal G-search PTQ k=8 **0.1115 [0.0400, 0.2046, 0.0898]** = R54 값과 정확히 일치.
- 학습: batch 2×256, lr 1e-3 cosine→1e-4, wd=0(모든 팔 동일). 두 프로토콜: **300스텝**(수렴 곡선)과 **50스텝**(R54 QAT 지평 비교). 체크포인트 10/25/50/75/100/150/200/300에서 k=8/k=4 test(salt 0, n=1024) + k=8 val(salt 11, n=1024) 측정, 최종 k=4/8 n=2048·k=16 n=1024.

### 팔 (3시드, 300스텝)

| 팔 | 최종 k8 (최악) | k4 | k16 | 검증선택 k8 (최악) | 최초 1.000 스텝 | Hamming(STE 대비) | 피크 b/w | 지속 b/w |
|---|---|---|---|---|---|---|---|---|
| `trit5_ste_master` (FP32 마스터+STE, 기준선) | **1.0000** (1.000) | 1.0000 | 1.0000 | 1.000 (1.000) | 50 / 25 / 10 | 0.000 | **128.00** | **96.00** |
| `trit5_sr_nomaster` (SR, actcal 그리드) | 0.9764 (0.929) | 0.9881 | 0.9473 | 1.000 (1.000) | 150 / 75 / 25 | 0.172 | 97.83 | 65.83 |
| `duet_ternary_nomaster` (원문 DUET, AbsMean) | 0.0592 (0.000) | 0.1719 | 0.0947 | 0.083 (0.028) | — | 0.370 | 97.83 | 65.83 |
| `trit5_sr_absmean` (절제: AbsMean 그리드) | 0.0182 (0.000) | 0.0555 | 0.0244 | 0.057 (0.028) | — | 0.427 | 97.83 | 65.83 |
| **`duet_trit5_actcal_nomaster`** (초월: DUET+actcal 5-trit+압축 옵티마이저) | 0.9059 (0.718) | 0.9468 | 0.8499 | **1.000 (1.000)** | 75 / 75 / 10 | **0.069** | **17.38** | **10.98** |
| `duet_trit5_actcal_denseopt` (절제: 같은 그리드+할당, fp32 Adam 상태) | 0.9902 (0.971) | 0.9961 | 0.9772 | 1.000 (1.000) | 75 / 200 / 50 | 0.128 | 97.83 | 65.83 |

- 50스텝 프로토콜(R54 QAT 지평): STE 1.000(3/3), SR 0.9782 [0.935], DUET-actcal-압축 0.8055 [0.515], denseopt 0.8647 [0.722], AbsMean 계열 0.058~0.066. → **50스텝만으로는** 마스터 없는 팔이 천장에 못 미침(수렴에 75~150스텝 필요).
- 수렴 스텝(≥1.000): DUET-actcal-압축 평균 **53.3**, 최악 75 vs SR 평균 83.3, 최악 150. denseopt는 108.3.
- STE 최종 코드와 Hamming 거리: DUET-actcal-압축 6.9%(가장 가까움), denseopt 12.8%, SR 17.2%.

### 메모리 회계 (8행렬 가중치당, 데이터구조 실측 바이트; forward 활성·언팩 임시버퍼는 전 팔 공통 제외)
| 팔 | 구성 | 피크 b/w | 지속 b/w |
|---|---|---|---|
| `trit5_ste_master` | master 32 + m 32 + v 32 + grad 32 | 128.00 | 96.00 |
| SR / DUET(AbsMean) / denseopt | packed 1.6 + scale 0.25 + m 32 + v 32 + grad 32 | 97.83 | 65.83 |
| **`duet_trit5_actcal_nomaster`** | packed 1.6 + scale 0.25 + **MXINT8 m 8.25**(int8+fp8 block-32) + **Adafactor v (32/O+32/D≈0.9)** , direct grad accumulation(그래디언트 버퍼 없음; backward 훅에서 행렬별 즉시 흡수) | **17.38** (지속+최대 행렬 1개의 fp32 grad 6.4) | **10.98** |

- 압축 구현: m은 블록-32 int8 + `float8_e4m3fn` 스케일(확률적 반올림), v는 Adafactor 행/열 인자(fp32), 가중치는 `pack5`(uint8 1.6 b/w) 실제 텐서로 저장, 그래디언트는 `register_post_accumulate_grad_hook`로 각 행렬 grad가 준비되는 즉시 m/v에 흡수 후 `grad=None` 해제.
- 폭 스케일(해석적, R54 형상 d=64/256/512): 지속 비트 10.97→10.10→9.97 b/w, STE 대비 지속 절감 **11.7×→12.7×→12.8×**; 피크 절감은 **7.37×→6.65×→6.70×** (피크의 대부분이 ‘한 행렬의 fp32 그래디언트’ 9.1 b/w로, 행 단위 스트리밍 backward를 쓰면 피크도 지속 수준으로 내려가 12× 이상이 됨 — 한계 절 참조).

### Part 1 자가의심 감사
- **천장 포화**: fp32·STE·3 actcal 팔이 모두 1.000 → 정확도는 판별력이 약하고, 실제 승부는 메모리·수렴 스텝이다. STE와의 정확도 "승리" 주장은 하지 않는다(동일 천장).
- **최종 스텝 진동**: 이산 전이 학습은 마지막 스텝에서 불안정(DUET-actcal-압축 k8 0.718~1.000; denseopt도 0.971~1.000). 정직한 운영 지표는 검증선택 체크포인트(=1.000, 3/3). 압축 옵티마이저가 dense보다 최악 시드에서 낮은 것(0.718 vs 0.971)은 MXINT8 m + Adafactor v의 근사 오차로 보이며, 절제 실험(파일럿: m8+full v / mfp+Adafactor / m8+v8block)에서도 어느 한 요소만으로 무너지지 않고 모두 진동 → 압축 자체보다 후기 이산 진동이 주원인.
- **AbsMean 붕괴**: 원문 DUET의 AbsMean α(행 평균 |W|)로는 행 스케일이 maxabs보다 작아 초기 PTQ가 0.007(k8) → 학습이 회복 못 함(0.059). 이는 "그리드가 병목"임을 보이는 절제이며, R54의 활성 캘리브레이션 G-search가 결정적.
- **SR과의 우열**: 같은 그리드의 SR은 최종 0.9764로 DUET-actcal-압축(0.906)보다 최종 스텝이 높지만, 수렴 스텝은 DUET가 빠르고(53.3 vs 83.3) 검증선택은 둘 다 1.000. → SR을 "이긴다"고 주장하지 않는다(`crest_honest` ev13 REJECT_TIE_NOISE).
- **스케일 한계**: 41k 파라미터 모델에서의 실험이며, 이론적 이득(마스터 제거로 인한 비트 절감)은 폭이 커질수록 커지지만(지속 12.8×) 본 실험은 소형 모델로 검증. 또한 forward의 fp32 언팩 버퍼·활성은 회계에서 제외되어 있음을 명시.

---

## Part 2 — Beyond Latent Reasoning Speed Law: 오차/에너지 연동 감속·조기정지

### 설정
- 과제: 문맥 내 무작위 순열 거듭제곱 `p^L(x0)` (N_STATE=6, 6클래스). 프롬프트 `[SOS, x0, L, p(0)..p(5), EQ]`, L은 1..8 균일(난이도: 쉬움 L∈{1,2}, 중간 {3,4,5}, 어려움 {6,7,8}), 평가는 L별 고정 salt 세트 512개×8=4096.
- 모델 `RefineLoop` (46,678 파라미터): 프롬프트를 **한 번만** 인코딩해 K/V 메모리로 두고, 단일 잠재 스크래치 벡터 x_t를 8루프 동안 cross-attention+FFN으로 정제(`x_t = x_{t−1}+o(attn(ln(x_{t−1}+e_t),mem))+w2(silu(w1(ln2(...))))`), 매 루프 EQ 위치에서 readout(깊은 감독: 8루프 CE 평균). 1루프 ≈ 문맥 표 조회 1회 → L홉은 L루프가 필요.
- 3시드 학습: AdamW lr 3e-3 cosine, batch 128, 2000스텝 (학습 16k 예제, 손실 ~0.3–0.57).
- 루프별 기록: 예측/정답 여부, 엔트로피 에너지 `E_t = H(p_t)/log 6`, 속도 `v_t = ||h^t_EQ − h^{t−1}_EQ||₂`.

### 깊이-정확도/엔트로피/속도 (테스트 4096, 3시드 평균)
| 루프 t | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| 정확도 | 0.641 | 0.757 | 0.792 | 0.796 | 0.797 | 0.797 | 0.795 | 0.794 |
| 엔트로피 E_t | 0.447 | 0.284 | 0.241 | 0.231 | 0.226 | 0.223 | 0.220 | 0.217 |
| 속도 v_t | 10.70 | 12.88 | 13.26 | 13.46 | 13.50 | 13.45 | 13.42 | 13.39 |
| L별 k8 정확도 | L1 1.000 | L2 0.995 | L3 0.906 | L4 0.838 | L5 0.664 | L6 0.626 | L7 0.630 | L8 0.689 |

(속도는 깊이에 따라 **증가 후 정체** — 논문의 "깊이에 따라 감속"과 반대 방향.)

### 정지 정책 (예산 4.0: VAL에서 평균 루프 4.0이 되도록 임계 튜닝 → TEST 적용)

| 정책 | 정확도 [최악] | 평균 루프 | 쉬움 루프 | 어려움 루프 | 분리도(어려움−쉬움) |
|---|---|---|---|---|---|
| `fixed_depth_k8` (참조) | 0.794 [0.716] | 8.00 | 8 | 8 | 0 |
| `fixed_depth_k_matched` (k=4) | 0.7961 [0.7202] | 4.00 | 4.00 | 4.00 | 0.00 |
| `depth_decay_stop` (깊이별 속도 분위수) | 0.6869 [0.6592] | 4.02 | 5.96 | 3.38 | **−2.58** |
| **`landscape_aware_stop`** (E 바닥 OR ΔE 정체) | **0.7874** [0.7063] | **3.44** | **1.54** | **4.55** | **+3.01** |
| `energy_floor_stop` (바닥만) | 0.7910 [0.7085] | 3.73 | 1.19 | 5.34 | +4.15 |
| `delta_energy_stop` (ΔE만) | 0.7695 [0.6982] | 3.96 | 4.10 | 3.60 | −0.50 |
| `speed_only_stop` (개별 절대속도) | 0.6764 [0.6599] | 4.01 | 6.03 | 3.47 | −2.57 |
| `random_stop_matched` (통제) | 0.7298 [0.6807] | 3.37 | 3.30 | 3.45 | +0.16 |
| `shuffled_energy_stop` (통제: 남의 E) | 0.7311 [0.6826] | 3.44 | 3.53 | 3.37 | −0.16 |
| `given_L_stop` (참조: L을 읽어 t=L 정지) | 0.7964 [0.7222] | 4.50 | 1.50 | 7.00 | +5.50 |
| `oracle_stop` (참조: 첫 정답 깊이) | 0.8652 [0.8262] | 2.29 | — | — | +1.96 |

### 동일 평균 FLOPs 예산 스윕 (VAL 튜닝 → TEST, 3시드 평균)
| 예산 | fixed k | depth_decay | **landscape** | energy_floor | speed_only | random |
|---|---|---|---|---|---|---|
| 2.0 | 0.7568 (2.00) | 0.6455 (2.01) | **0.7771** (2.03) | 0.7679 (1.96) | 0.6442 (2.01) | 0.7132 (2.01) |
| 3.0 | 0.7916 (3.00) | 0.6594 (2.99) | 0.7854 (2.97) | 0.7821 (2.93) | 0.6571 (3.00) | 0.7271 (2.92) |
| 4.0 | 0.7961 (4.00) | 0.6869 (4.02) | 0.7874 (3.44) | 0.7910 (3.73) | 0.6764 (4.01) | 0.7323 (3.40) |
| 5.0 | 0.7967 (5.00) | 0.7144 (4.97) | 0.7874 (3.44) | 0.7938 (4.07) | 0.7045 (4.97) | 0.7302 (3.39) |
| 6.0 | 0.7970 (6.00) | 0.7406 (6.04) | 0.7874 (3.44) | 0.7936 (4.18) | 0.7278 (5.98) | 0.7317 (3.46) |

### 속도법칙 진단 (수정: 속도 vs 오차 vs 깊이)
| 지표 (4096 예제×8깊이, 3시드 평균) | 값 |
|---|---|
| `R²(v ~ 깊이)` | 0.0217 [0.001, 0.057, 0.007] |
| `R²(v ~ 오류지시자)` | 0.1973 [0.146, 0.236, 0.210] |
| `R²(v ~ 오류확률 1−p_correct)` | 0.3662 |
| `R²(정규화 v ~ 깊이)` / `~ 오류` | 0.0780 / 0.0141 |
| `Pearson(v, 오류지시자)` / `Pearson(v, 오류확률)` | **−0.442** / **−0.604** |
| `Pearson(v, 깊이)` | +0.118 |
| `R²(E ~ 깊이)` / `R²(E ~ 오류지시자)` / `R²(E ~ 오류확률)` | 0.033 / **0.465** / **0.816** |
| 표본 내 상관 평균: `corr(v,깊이)` / `corr(v,오류지시자)` / `corr(v,오류확률)` / `corr(v,E)` | +0.220 / −0.074 / −0.425 / −0.402 |

→ 논문의 "속도는 깊이에 따라 감속(R²=0.80–0.91)하고 오차와 무관(ΔR²≤0.001)"은 이 루프 정제 모델에서는 **재현되지 않는다**: 원시 속도 v는 깊이보다 **오차**와 더 강하게 상관(오차일 때 속도가 낮음, 즉 막힌 예제는 업데이트가 작음). 반면 **잔차 에너지 E(엔트로피)는 오차의 매우 좋은 대리지표**(R²(오류확률)=0.816). 그래서 깊이 기반 속도 스케줄(`depth_decay_stop`)은 실패하고 에너지 기반 `landscape_aware_stop`이 작동한다.

### Part 2 자가의심 감사
- **고정 깊이 대비**: 예산 2.0에서는 고정 k=2를 +2.0pt 상회(0.7771 vs 0.7568, crest STRICT_IMPROVE), 그러나 예산 3·4에서는 정확도 곡선이 t≈3에서 포화돼 고정 깊이와 동률/근소 열세(`crest_honest` ev14/ev15은 REJECT_TIE_NOISE). 이득은 "정확도 상승"보다 **동일 정확도에서 루프 절감 + 쉬운 문제 조기 종료(분리도 +3.01)**.
- **에너지 바닥 단독 변형**이 오히려 조금 더 나은 지점도 있음(예산 4.0: 0.7910 vs 0.7874). ΔE 항은 열등하진 않지만 1.54 vs 1.19 쉬움 루프로 조금 더 보수적. "결합"이 각 구성요소보다 낫다고 주장하지 않는다.
- **표본 투입(leakage) 한계**: 프롬프트 공간이 유한(720×6×8=34,560)해 학습 48k 표본(3시드 합)이 평가 프롬프트의 74.2%와 정확히 겹친다(`leakage-audit` → `BLOCK_LEAKAGE`, 구성상 불가피). **시드별 학습표본(16k)에 없는 프롬프트만**으로 재평가(시드당 2,576–2,601개 / 4096): landscape 0.7733 (3.43루프) vs depth_decay 0.6727 (4.03) vs speed_only 0.6629 vs fixed k4 0.7798 vs random 0.7151, 분리도 +2.93 → 결론 동일. 단, 겹친 프롬프트에서는 암기 가능성이 일부 작용(특히 t=1 정확도 0.64가 L=1(1.000) 외 예제의 암기 이득일 수 있음) — held-out 결과가 이를 통제한다.
- 과제 난이도: L=5..8 정확도 0.63~0.69로 천장이 낮음(작은 모델 한계). `oracle_stop` 0.865는 정지정책의 상한이며, landscape는 그 91% 수준.
- `given_L_stop`(L을 직접 읽어 t=L 정지)은 0.7964/4.50루프로, landscape(0.7874/3.44)와 정확도는 대등하나 루프는 더 씀 — 정직하게 참조로만 제시(입력의 L을 읽는 정책은 실전에서 항상 존재 가능).
- `random_stop_matched`·`shuffled_energy_stop`은 0.73으로 landscape(0.7874)보다 낮아 정지 신호의 표본별 결합이 실제 기여(분포만 맞춘 통제 대비 +5.8pt).

---

## Part 3 — Beyond DGA: 로그확률 없는 에너지-깁스 RL vs GRPO

### 설정 (R52 Part 3 동일 과제·프로토콜 계열)
- 과제: Z_16 위 3-hop affine 합성 (프롬프트 `[SOS, x, op1, op2, op3, EQ]`, 8개 op, 단일 토큰 16-way 정답, 검증 가능 0/1 보상, 우연 6.25%).
- 정책 `ChainLM` 4층 causal transformer d=48 h=4 d_ff=128 (90,864 파라미터). SFT 3000스텝(bs 64, lr 2e-3) → RL **1500스텝 × B=48 프롬프트 × G=8 롤아웃 = 576,000 롤아웃** (전 팔 동일), AdamW lr 5e-4, KL 앵커 β=0.01.
- SFT 베이스(3시드): 0.1355 / 0.1294 / 0.1292 → 평균 0.1313.
- 팔:
  - `grpo`: 그룹 정규화 보상 어드밴티지(기준선)
  - `dga_paper`: 프롬프트 내 대조 에너지 랭킹(Bradley–Terry, E_φ(h_q(정지), 답 토큰)) + 깁스 가중 정렬 `S=R−λ_E z`, `A=K·softmax(S/η)−1`, η=1, λ_E=0.5 (에너지 모델 MLP 64, 매 RL 스텝 2 업데이트)
  - **`dga_energy_rank`** (초월): (1) **전역 보상구조** 대조 랭킹(버퍼 전체의 승/패 쌍, 마진 1.0) + (2) **온도 적응 SNIS**(그룹 보상 분산이 크면 η↓, 전원 동일이면 η→2배) + (3) KL 신뢰영역
  - `dga_no_energy`: λ_E=0 (에너지 없는 순수 깁스 보상 재가중)
  - `grpo_energy_hybrid`: GRPO 어드밴티지 + 에너지 셰이핑(−λ_E z)

### 결과 (테스트 4096, 3시드)

| 팔 | Pass@1 평균±std [최악] | 베이스 대비 | 최종 엔트로피(정규화) | 최종 KL | 최종 보상 |
|---|---|---|---|---|---|
| `grpo` | **0.1427 ±0.0145 [0.1311]** | +0.0113 | 0.584 | 0.439 | 0.158 |
| `dga_no_energy` | 0.1416 ±0.0237 [0.1196] | +0.0103 | 0.626 | 0.308 | 0.156 |
| `dga_energy_rank` | 0.1276 ±0.0008 [0.1270] | −0.0037 | 0.388 | 1.152 | 0.127 |
| `dga_paper` | 0.0957 ±0.0069 [0.0889] | −0.0356 | **0.274** (시드0 0.041) | **2.682** | 0.092 |
| `grpo_energy_hybrid` | 0.1012 ±0.0217 [0.0757] | −0.0302 | **0.180** | **2.608** | 0.112 |
| (참조) SFT 베이스 | 0.1313 | — | — | — | — |

- **held-out 프롬프트만**(1525개; 학습에 없던 프롬프트): 베이스 0.1143, grpo 0.1123, `dga_energy_rank` 0.1176, `dga_no_energy` 0.1060, `dga_paper` 0.0949, hybrid 0.0859 → **어떤 RL 팔도 미학습 프롬프트에서 베이스를 유의하게 넘지 못함**(과제 프롬프트 공간 8,192개가 유한해 학습 8,192표본이 5,190개 고유 프롬프트를 덮음; `leakage-audit` → `BLOCK_LEAKAGE`).

### Part 3 자가의심 감사
- **DGA 붕괴 원인**: `dga_paper`·hybrid는 에너지 셰이핑 `z=(E−그룹평균)/전역std`가 초기 랜덤 에너지의 큰 z 값으로 보상 신호를 덮어쓰고, η=1 깁스 가중이 소수 승자에 과도한 가중 → 엔트로피 붕괴(시드0 0.041)·KL 3.1·보상 0.09(우연 0.0625 근접). `dga_energy_rank`는 전역 랭킹+온도 적응으로 붕괴는 막았지만(엔트로피 0.388) 학습 이득 없음(0.1276, 전 시드 균일).
- **공정성**: 에너지 모델 학습 비용(스텝당 2업데이트 + 전역 쌍 512×512 샘플링)은 후보 쪽 추가 FLOPs이며, 롤아웃 예산은 GRPO와 정확히 동일(576k). 결정적으로, AR 단일토큰 정책에서는 로그확률이 정확히 계산되므로 DGA의 존재 이유(비가산 로그확률 우회)가 원래부터 사라진다 — 그럼에도 "에너지 랭킹이 이득인가"를 공정하게 시험한 결과가 위 표다.
- **문맥**: R52에서 BodyWash+RiskPO+AMIR 하이브리드가 GRPO에 밀린 과제와 동일 계열이며, R57에서도 GRPO가 최강(또는 동률) — 이 계열 소형 AR 과제에서 GRPO 우위 결론이 재확인됨.

---

## 게이트 (kerna-harness v1.9.0)

| 게이트 | 결과 |
|---|---|
| `matched-flops --strict-budget-cap` | **ALLOW** — 43 claims, 승리주장 18, block 0, warn 0, budget-cap 검사 16, 초과 0 (`results/r57_gate_matched_flops_2027-01-02.json`) |
| `crest-strict` primary(11) | **8 STRICT_IMPROVE** / 3 REJECT_TIE_NOISE / 0 REJECT_WORST_REGRESS (`results/r57_gate_crest_strict_primary.json`) — TIE 3건은 P3 DGA 3팔 vs GRPO |
| `crest-strict` honest(5) | 0 STRICT_IMPROVE / 5 REJECT_TIE_NOISE (`results/r57_gate_crest_strict_honest.json`) — P1 최종스텝 vs STE/SR, P2 예산 3·4 vs 고정깊이, P3 하이브리드 |
| `leakage-audit` | `BLOCK_LEAKAGE` (Part2 eval 74.2% 일치, Part3 62.8% 일치 — 유한 기호 프롬프트 공간 때문에 **구성상** 겹침; `results/leakage/`). 별도로 **held-out-prompt 재평가**를 수행(`results/r57_heldout_prompt_check_2027-01-02.json`) |
| 단위 테스트 | **73/73 PASS** (`results/test_results_2027-01-02.json`) |

---

## 한계 (명시)
1. Part 1은 41k 파라미터의 소형 모델·단일 과제(circle_add)뿐이며, forward 언팩 fp32 버퍼·활성 메모리는 회계에서 제외했다. 피크 절감(6.2–7.4×)은 ‘한 행렬 fp32 그래디언트’가 지배하므로, 행 단위 스트리밍 backward(또는 fp16 그래디언트)로 피크를 지속 수준(≈10–11 b/w → 11.7–12.8× 절감)에 더 가깝게 할 여지가 있다.
2. Part 1의 최종 스텝 진동은 마스터 없는 이산 학습의 실질적 약점이며, 검증선택 체크포인트 없이는 STE 대비 불안정하다.
3. Part 2 과제는 작은 모델 천장(≈0.80)과 유한 프롬프트 공간(겹침 74%)을 가지며, 정확도 곡선이 루프 3에서 포화돼 적응 정지의 이득이 "정확도"가 아닌 "루프 절감·조기 종료"로 제한된다. held-out 프롬프트에서도 같은 순위가 유지됨.
4. Part 3의 RL 이득(GRPO +1.1pt)은 미학습 프롬프트에서 사라진다 — 이 과제 규모에서는 RL이 프롬프트·정답 표를 부분적으로 암기하는 수준.
5. 모든 실험은 로컬 CPU·₩0·소형 모델이며, 논문 수치(235B DUET 8.8×, Sudoku +34.2 등)와의 직접 비교는 범위 밖.

## 산출물
- `results/r57_summary_2027-01-02.json` (43 claims, verdicts, 집계)
- `results/r57_p1_300_s{0,1,2}_2027-01-02.json`, `results/r57_p1_50_s{0,1,2}_2027-01-02.json`
- `results/r57_part2_2027-01-02.json`, `results/r57_heldout_prompt_check_2027-01-02.json`
- `results/runs/r57_p3_{arm}_s{seed}.json`, `results/runs/r57_p3_base_s{seed}.json`
- `results/crest_primary/*.json` (11), `results/crest_honest/*.json` (5)
- `results/r57_gate_matched_flops_2027-01-02.json`, `results/r57_gate_crest_strict_{primary,honest}.json`
- `results/leakage/*` (overlap 요약 + leakage-audit 게이트 JSON)
- `results/test_results_2027-01-02.json` (73/73), `results/ckpt/` (로컬 전용 가중치)
- 코드: `common57.py`, `world57.py`, `model57.py`, `trit57.py`, `eval57.py`, `train57.py`, `part1_duet.py`, `part2_speed.py`, `part3_dga.py`, `leakage_check.py`, `heldout_eval.py`, `build_summary57.py`, `tests/test_core.py`, `tests/run_tests.py`, `pilots/` (설계 파일럿)

## 재현
```bash
cd <R57 전용 작업 폴더>
python3 train57.py train --seeds 0,1,2 --tag p1                     # fp32 base (Part1)
for s in 0 1 2; do python3 part1_duet.py --seeds $s --steps 300 --tag p1_300_s$s; done
for s in 0 1 2; do python3 part1_duet.py --seeds $s --steps 50  --tag p1_50_s$s;  done
python3 part2_speed.py --stage train --seeds 0,1,2 --steps 2000
python3 part2_speed.py --stage eval  --seeds 0,1,2 --budget 4.0
python3 part3_dga.py --stage sft --seeds 0,1,2
python3 part3_dga.py --stage rl  --seeds 0,1,2
python3 leakage_check.py && python3 heldout_eval.py
python3 build_summary57.py
python3 tests/run_tests.py
cd ../kerna-harness
python3 -m kerna_harness matched-flops results/r57_summary_2027-01-02.json --json --strict-budget-cap --out results/r57_gate_matched_flops_2027-01-02.json
python3 -m kerna_harness crest-strict results/crest_primary/*.json --json --out results/r57_gate_crest_strict_primary.json
python3 -m kerna_harness crest-strict results/crest_honest/*.json --json --out results/r57_gate_crest_strict_honest.json
```
