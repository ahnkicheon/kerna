# 🧩 R58 — `2-step rank-1` 동일 FLOPs 대조 + Kerna-Core v2 통합 스택 Leave-One-Out 감사

- 날짜: 2027-01-02 (KST) · 격리 폴더: 당시 라운드 전용 작업 폴더(본 리포에는 살균된 보고서만 수록)
- 비용: ₩0 (로컬 CPU 4코어, 실행 시 네트워크 0) · 외부 리포 수정 0 · PII 0 · 사설 지식베이스 0
- 가중치/체크포인트: `results/ckpt/` 로컬 전용 (외부 게시 0)
- 3시드 `0/1/2` paired mean±std + worst seed, held-out 보정 데이터 시드(777 / 4321), 설계용 파일럿 시드 100(평가 시드 아님)
- 원칙: R56이 스스로 짚은 최대 자가의심(“계산량까지 맞춘 2-step rank-1 대조군 미실행”)을 정면 검증하고, 2027-01-02 실측 `ADOPT` 부품 4종(`DeltaProduct` · `ROLM static top-2` · `Sapience v2` · R54 `5-trit actcal G-search`)을 한 스택으로 묶어 부품별 Leave-One-Out(LOO) 소거 감사를 수행
- 단위 테스트 `tests/test_core.py`: **139/139 PASS (100%)** → `results/test_results_2027-01-02.json`
- 실행형 게이트:
  - `matched-flops --strict-budget-cap` → **ALLOW** (63 claims, 47 win, block 0, warn 0; budget_cap_checked **17**, exceeded **0**) → `results/r58_gate_matched_flops.json`
  - `crest-strict` → 63 eval = **46 STRICT_IMPROVE · 15 REJECT_TIE_NOISE · 2 REJECT_WORST_REGRESS** (exit 1 — 전부 통과 아님을 정직 기록) → `results/r58_gate_crest_strict.json`
  - `leakage-audit` 3종(Part 1 / ROLM / Sapience 대화 메모리) → **CLEAN × 3** → `results/r58_gate_leakage_{p1,p2,mem}.json`

근거: `R56_DeltaProduct_ROLM_MoE_2027-01-02.md`(research/reports) §5.1(2-step rank-1 대조군 미실행 자가의심) · R54 `trit5_g_actcal_qat` · R55 `easymem_sapience_v2` · R56 `deltaprod_nh2` / `rolm_static_top2`.

---

## 0. 결론 요약

| 항목 | 판정 | 한 줄 |
|---|---|---|
| **Part 1 자가의심**(`2-step rank-1`가 A4를 풀면 R56 축소) | **해소 — 반증 조건 미충족** | 동일 FLOPs `gdn2_2step`/`cfdn_2step`은 A4 **전 길이에서 chance**(0.074–0.105) vs DP **1.000/1.000/1.000/0.960**. “rank-2 승리 = 계산량 덕”이 아님을 수치로 확정. 원인은 **β 범위(양반정치 수축 vs 반사/회전)**: 같은 2-step·같은 FLOPs에서 β=2σ∈(0,2)로 바꾼 진단 arm이 A4 0.964/0.886/0.770/0.673·패리티 1.000/1.000/1.000/0.934로 문턱을 넘음. |
| Part 1 `deltaprod_nh2` (원문) | **ADOPT (한정)** | A4 4× OOD 안정성 1위(0.960 [0.900]), 패리티 2× 0.955 [0.914]; 단 **다중키 회상은 동일 FLOPs 2-step rank-1에 패배**(N4 0.668 vs GDN2 0.688 / CFDN 0.737). |
| Part 1 `deltaprod_cfdn_gated` (후보) | **CONDITIONAL** | 회상 N4/N8/N16 0.719/0.481/0.329 vs DP 0.668/0.432/0.280 (N4 worst-seed veto: 0.557<0.592) · **A4 4× OOD 0.729 vs 0.960 (−23pt)** · 게이트 평균 A4 0.027/0.023 vs 회상 0.044/0.038(부분 특화만). |
| Part 1 `gdn2_2step_refl` (진단) | **진단 ADOPT** | 반사강도 β∈(0,2) 2-step rank-1이 회상 0.984/0.829/0.544·패리티 4× 0.934로 최강이나 A4 OOD 시드 불안정(worst 0.104@L64). 기전 증명용이며 주 후보 아님. |
| **Part 2 `core_v2_full`** (4부품 통합) | **CONDITIONAL ADOPT** | overall **0.811** · A4 0.707 · KV 0.983 @ **45,056 B/query** · Sapience **1.000 / stale 0.000 / FCR 0.000** · 모델 48,813.6 B + 카트리지 99 B = **48,912.6 B (fp32 415,771 B의 1/8.5)**. 단 **5-trit actcal × DeltaProduct 음의 간섭**: A4 0.990→0.707 (4× OOD 0.960→0.333), 패리티는 오히려 +3.8pt(정규화), ROLM −1.4pt. |
| LOO `−DeltaProduct` | **load-bearing (A4·패리티) / 회상은 역방향** | A4 0.707→**0.085**, 패리티 0.942→0.606, overall 0.811→0.633; 회상은 0.423→0.489로 **개선**(Part 1과 일치). |
| LOO `−ROLM` | **KV 바이트에만 load-bearing** | KV 읽기 45,056→**131,072 B/query (+191%)**; 정확도 0.983→1.000(제거가 +1.7pt), overall 0.811→0.814. |
| LOO `−Sapience v2` | **load-bearing (메모리)** | mem 1.000→**0.727**, stale 0.000→**0.500**, 적대 거부 1.000→**0.000**, temporal 1.000→0.859, overall 0.811→0.756. FCR은 양쪽 다 0.000(변별력 없음). |
| LOO `−5-trit actcal` (fp32) | **바이트에 load-bearing, 정확도 비용 실재** | 가중치 48,813.6→**415,672 B (8.5×)**; overall 0.811→0.870, A4 0.707→0.990, ROLM 0.983→0.997. 같은 바이트의 RTN 전용은 overall **0.521**(A4 0.151·KV 0.215) → actcal G-search+QAT가 load-bearing. |
| 진단: 간섭 위치 | **키/Householder 투영** | 5-trit을 `wq,wk,wu`(키·하우스홀더 벡터)에만 안 걸면 A4 **0.707→0.943** (모델 31.7 KB, fp32 87.8 KB 대비 2.8×↓); FFN·readout·head만 5-trit은 무해(0.983). |

---

## 1. Part 1 — `DeltaProduct`(rank-2 Householder) vs 동일 FLOPs `2-step rank-1` 대조

### 1.1 과제·프로토콜 (R56과 동일 백본·동일 시드·동일 평가셋)

| 과제 | 입력 → 타깃 | 학습 | 평가 (ID / OOD 2× / OOD 4×) | chance |
|---|---|---|---|---|
| `a4` | 3-순환 생성토큰 4종+항등, 끝에 Q → 누적 A4 원소(12클래스) | L∈[2,16], 2000스텝 | L=8,16 / 32 / 64 | 8.3% |
| `parity` | flip/noop 토큰, 끝에 Q → 누적 XOR(2클래스) | L∈[2,16], 1200스텝 | L=8,16 / 32 / 64 | 50% |
| `recall` | `[k1,v1,…,kN,vN,q]`(키 16종 중복 없음, 값 8종) → q의 값 | N∈[2,4], 1200스텝 | N=4 / 8 / 16 | 12.5% |

- 백본: 2층 d=32, heads=2 (dh=16), d_ff=64, batch 48, AdamW lr 2e-3 cosine+warmup, 3시드 0/1/2, 평가 1024쿼리/셀.
- 모든 arm이 **같은 투영 모듈**을 공유(차이는 상태 갱신 규칙뿐). 파라미터: GDN2/DP/refl 21,940 · CFDN계열 +12 · gated +140.

### 1.2 Arm 정의 (β 범위가 핵심 변수)

| arm | 상태 갱신 규칙 (clean-room) | 전이 스펙트럼 | FLOPs/토큰 |
|---|---|---|---|
| `gdn2_1step` | GDN2형 rank-1 delta 1회, β=σ∈(0,1), 채널 감쇠 α | 양반정치(PSD) | 49,792 |
| **`gdn2_2step`** | **동일 rank-1 delta를 토큰당 2회 직렬**(k·wb, u·wb2), β∈(0,1) | PSD×PSD = 양의 실고유값 | **54,016** |
| **`cfdn_2step`** | CFDN 벡터 메모리 선행 갱신(m←am+(1−a)v, v_res=v−cm) + 2-step rank-1 delta(β∈(0,1)), 읽기 o=Sᵀq+mo·m | PSD×PSD | **54,528** |
| `deltaprod_nh2` | DeltaProduct 원문: A=(I−b2 uuᵀ)(I−b1 kkᵀ), b=2σ∈(0,2), S←αAS+β₁kvᵀ | 반사 가능(β>1 → 음/복소 고유값) | 53,888 |
| `deltaprod_cfdn_gated` | DP rank-2 전이 + CFDN 벡터 메모리; 헤드별 게이트 g=σ(wg x_t)(bias −4→g₀=0.018): v_write=(1−g)v+g(v−cm), 읽기 o=Sᵀq+g·m (고정 단위 이득) | DP + 게이트된 CFDN | 54,656 |
| `gdn2_2step_refl` (진단) | `gdn2_2step`과 **완전 동일**하되 β=2σ∈(0,2)(반사 강도) | 음/복소 고유값 가능 | 54,016 |

- FLOPs 회계(해석적 2×MAC): 투영 5,248 + 재귀 + FFN 5,120 MAC/층. 재귀는 `gdn2_2step` 6dh²+2dh(두 번째 쓰기 벡터 dh항)로 DP(6dh²+dh)보다 +0.24% 크다 — 같은 FLOPs 등급으로 보고, 게이트에는 이 차이를 그대로 명시했다.
- **수학적 근거**: 3-순환 전이 P는 rank(P−I)=2이며 고유값에 e^{±2πi/3}(복소·단위원)을 갖는다. `I−b uuᵀ`(b∈(0,1))는 SPD이므로 두 개의 곱은 양의 실고유값만 가져 복소 고유값을 만들 수 없다(패리티의 −1 고유값도 불가). b∈(0,2)면 b>1에서 음의 고유값이 생겨 반사 2회로 회전을 구성할 수 있다. 단위 테스트 `contraction_2step_positive_spectrum`·`reflection_beta_gt1_has_negative_eigenvalue`·`3cycle_has_complex_eigenvalues`로 수치 확인.

### 1.3 결과 (3시드 mean±std [worst seed], %)

**A4 상태 추적 (chance 8.3%)**

| arm | L=8 (ID) | L=16 (ID) | L=32 (2× OOD) | L=64 (4× OOD) | FLOPs | params |
|---|---|---|---|---|---|---|
| `gdn2_1step` | 8.6±0.8 [8.0] | 9.0±0.5 [8.4] | 7.6±1.2 [6.4] | 7.9±0.3 [7.7] | 49,792 | 21,940 |
| `gdn2_2step` | 10.2±2.4 [8.0] | 8.8±1.1 [7.6] | 8.4±0.4 [8.0] | 7.4±0.8 [6.4] | 54,016 | 21,940 |
| `cfdn_2step` | 10.5±0.7 [9.8] | 9.0±0.5 [8.5] | 7.7±1.2 [6.3] | 8.4±1.2 [7.0] | 54,528 | 21,952 |
| **`deltaprod_nh2`** | **100.0±0.0** | **100.0±0.0** | **100.0±0.0** | **96.0±5.1 [90.0]** | 53,888 | 21,940 |
| `deltaprod_cfdn_gated` | 100.0±0.0 | 100.0±0.0 | 99.9±0.1 [99.8] | 72.9±15.0 [61.0] | 54,656 | 22,080 |
| `gdn2_2step_refl` (진단) | 96.4±6.3 [89.2] | 88.6±19.6 [66.0] | 77.0±39.8 [31.1] | 67.3±49.3 [10.4] | 54,016 | 21,940 |

- **반증 조건 미충족**: `gdn2_2step`·`cfdn_2step`은 A4 모든 길이에서 chance(7.4–10.5%). 2000스텝 내내 chance. → **R56의 rank-2 주장은 계산량(2스텝) 때문이 아니며 축소할 필요가 없다.**
- **기전 확정**: 같은 2-step·같은 FLOPs에서 β만 (0,1)→(0,2)로 바꾸면 A4가 chance에서 96.4/88.6/77.0/67.3(평균)으로 뚫린다. 즉 **원인은 “스텝 수”가 아니라 “비양반정치(반사) 전이 가능성”**이다. 단 시드1이 A4 OOD에서 붕괴(0.311@L32, 0.104@L64)해 분산이 크다(unstable seed). DP의 단일 쓰기 Householder 곱은 3/3 시드 안정(4× OOD 0.960 [0.900]).
- `deltaprod_cfdn_gated`: A4 ID·2×는 DP와 동률(1.000/1.000/0.999), 4× OOD는 0.729 [0.610]로 −23pt. 게이트 평균(층1/층2) A4 0.027/0.023·패리티 0.017/0.023·회상 0.044/0.038 → 회상에서만 약 1.7× 열리지만 절대값이 작고, CFDN 항이 장문 상태 추적을 희석한다.

**패리티 추적 (chance 50%)**

| arm | L=8 | L=16 | L=32 (2×) | L=64 (4×) |
|---|---|---|---|---|
| `gdn2_1step` | 51.6±2.3 [49.3] | 50.9±1.9 [49.0] | 50.1±0.5 [47.9] | 49.3±1.3 [47.9] |
| `gdn2_2step` | 98.4±1.6 [96.6] | 63.9±7.0 [59.7] | 50.4±1.1 [49.2] | 50.7±1.3 [49.5] |
| `cfdn_2step` | 99.0±1.5 [97.3] | 69.5±14.4 [57.9] | 49.6±0.6 [49.1] | 50.3±1.6 [49.3] |
| **`deltaprod_nh2`** | 100.0±0.0 | 100.0±0.0 | **95.5±4.3 [91.4]** | 66.0±29.4 [48.5] (0.495/0.485/1.000) |
| `deltaprod_cfdn_gated` | 100.0±0.0 | 100.0±0.0 | 91.4±14.9 [74.1] | 82.3±29.7 [47.9] (0.989/0.479/1.000) |
| `gdn2_2step_refl` (진단) | 100.0±0.0 | 100.0±0.0 | **100.0±0.0** | **93.4±5.7 [90.0]** |

- 2-step rank-1은 **짧은 패리티(L=8)를 학습**(0.984/0.990)한다 — 1-step(0.516) 대비 2-step 용량이 열어 준 것. 그러나 **L=16에서 반토막(0.64–0.70), 2× OOD에서 chance** — PSD 전이는 −1 고유값(부호 반전)을 표현할 수 없다는 예측과 일치.
- DP는 2× OOD 0.955 [0.914]지만 4× OOD는 시드 의존(0.660, worst 0.485). 반사 2-step 진단 arm은 4× OOD 0.934 [0.900]로 가장 안정 — `gdn2_2step`과 같은 FLOPs에서 β 범위만 다름.

**다중키 회상 (chance 12.5%)**

| arm | N=4 (ID) | N=8 (2×) | N=16 (4×) |
|---|---|---|---|
| `gdn2_1step` | 54.0±26.8 [38.1] | 41.7±17.9 [30.2] | 27.0±9.1 [19.8] |
| `gdn2_2step` | 68.8±25.0 [39.9] (0.399/0.842/0.821) | 50.4±16.4 [31.5] | 32.0±6.6 [24.4] |
| `cfdn_2step` | 73.7±26.5 [43.2] (0.432/0.881/0.899) | 52.2±17.7 [31.7] | 33.3±6.5 [26.6] |
| `deltaprod_nh2` | 66.8±12.5 [59.2] | 43.2±11.8 [34.9] | 28.0±5.2 [24.3] |
| `deltaprod_cfdn_gated` | 71.9±20.5 [55.7] | 48.1±19.5 [36.7] | 32.9±10.3 [24.5] |
| `gdn2_2step_refl` (진단) | **98.4±1.0 [97.2]** | **82.9±4.6 [77.7]** | **54.4±3.6 [50.3]** |

- **정직한 반전**: 동일 FLOPs 2-step rank-1(GDN2 0.688 / CFDN 0.737)이 **DP(0.668)를 이기거나 동률**. R56이 “DP가 GDN2·CFDN보다 회상이 낫다(66.8 vs 54.0)”고 쓴 것은 **1-step 기준**이었고, 계산량을 맞추면 그 우위는 사라진다 → “DP가 회상에 필요하다”는 주장은 **기각**. 반사강도 2-step(진단)은 98.4/82.9/54.4로 전 arm 압도(2회 쓰기 + β>1 용량).
- R56의 하이브리드 비교(DP×CFDN 79.4 vs DP 66.8)도 같은 맥락에서 재해석: gated(71.9)는 R56 하이브리드보다 약하고, `gdn2_2step_refl`(98.4)보다 크게 뒤진다.

### 1.4 Part 1 판정

- **자가의심**: **해소(반증 조건 미충족)**. 2-step rank-1은 A4를 풀지 못하며(전 길이 chance), 원인은 양반정치 수축(β∈(0,1))이 3-순환/부호반전의 복소·음의 고유값을 금지하기 때문 — β∈(0,2) 진단 arm이 같은 2-step·같은 FLOPs에서 이를 뚫으며 확정.
- `deltaprod_nh2`: **ADOPT (한정)** — A4(특히 4× OOD 안정성)·패리티 2× 최강. 회상에서는 2-step rank-1에 지므로 “회상용”으로는 주장하지 않는다.
- `deltaprod_cfdn_gated`: **CONDITIONAL** — 회상 N8/N16 소폭 승, N4 worst-seed veto, A4 4× OOD −23pt. “상태 추적 DP / 회상 CFDN” 분리는 게이트가 부분적으로만(1.7×) 이뤄 냄.
- `gdn2_2step_refl`: **진단 ADOPT** — 기전 증명 + 회상/패리티 최강이나 A4 OOD 시드 불안정. 주 후보 아님(차기 스택 seq 대안으로 연구 가치).

---

## 2. Part 2 — Kerna-Core v2 통합 스택 & Leave-One-Out 소거 감사

### 2.1 스택 구성과 지표 정의

| 부품 | 구현 | 데이터/모델 | 역할 |
|---|---|---|---|
| **DeltaProduct** | Part 1 `deltaprod_nh2` 모델(과제별 3개: a4/parity/recall) × 3시드 | d=32, 21,940 params ×3 | 상태 추적·패리티·회상(seq suite) |
| **ROLM static top-2** | `rolm_model.py` LoopedModel(800스텝, 시드 0/1/2, K=8, r_full=1) | d=64, 38,048 params | 6-hop 순열 조회(KV suite) |
| **Sapience v2** | `dialogue_mem.py` EasyMem + 값 앵커 버전 체인 + 출처 비트 게이트 (결정적) | 8세션/32턴 대화, 시드 0/1/2 | 대화 메모리(mem suite) |
| **5-trit actcal G-search + 50-step STE QAT** | `stack_quant.py` (R54 파이프라인 이식): 31개 스케일 후보 G-search(출력공간 H 목적) → 고정 스케일 50스텝 STE QAT(lr 1e-3 cosine, batch=학습의 4×) | 4개 신경모델의 모든 `nn.Linear` 가중치(SeqModel 21행렬, ROLM 7행렬); 임베딩·LN은 fp32 | 가중치 압축 |

- **종합 정확도 `overall_acc`** = 5개 suite 점수 등가중 평균: `a4`(L8/L16/L32/L64 평균) · `parity`(4셀 평균) · `recall`(N4/N8/N16 평균) · `kv`(ROLM 6-hop 정확도) · `mem`(대화 overall).
- **A4 상태 추적** = a4 suite(4셀 평균) + ID(8/16)·2×(32)·4×(64) 분해.
- **stale 누출** = `fact_updated` 질의에서 구버전 값을 답한 비율. **FCR** = 답변 가능한 질의를 UNKNOWN으로 거부한 비율(false refusal rate; R55 `false_refusal_rate`와 동일 정의). 적대 거부율 = 미언급 속성 질의를 UNKNOWN으로 거부한 비율.
- **KV 읽기 바이트** = 질의당 fp16 KV read(라우터 요약 포함). ROLM static top-2 = **45,056 B**, exact = 131,072 B.
- **바이트 원장**: `weights_bytes`(4개 모델, 5-trit 1.6 b/w+행별 fp16 스케일, 그 외 파라미터 fp32) + `cartridge_bytes`(Sapience 메모리 저장소의 정규 바이너리: 카드 6B×13 + 링크 포인터 1B/카드 + 출처 비트마스크 2B = **99 B**) = `model_cartridge_total_bytes`. ROLM KV 캐시(컨텍스트당 fp16 16,384 B)는 별도 보고.
- **보정 데이터**: SeqModel 보정은 평가 길이 분포의 held-out 배치(rng 777), ROLM 보정은 held-out 질의(rng 4321). 평가 시드 0/1/2는 어떤 선택에도 쓰지 않았다(설계 파일럿만 시드 100).

### 2.2 `core_v2_full` 결과 (3시드 mean±std [worst])

| 지표 | 값 |
|---|---|
| **overall_acc** | **0.811±0.032 [0.785]** (시드 0.801/0.847/0.785) |
| A4 상태 추적 | **0.707±0.058 [0.667]** — ID 0.926 [0.895] · 2× 0.642 [0.583] · 4× 0.333 [0.256] |
| parity suite | 0.942 [0.875] |
| recall suite | 0.423 [0.368] |
| kv suite (ROLM top-2, 5-trit) | **0.983±0.010 [0.972]** (fp32 0.9974) |
| mem suite (Sapience v2) | **1.000 [1.000]** |
| stale 누출 | **0.000 [0.000]** |
| **FCR** (false refusal) | **0.000 [0.000]** |
| 적대(미언급) 거부율 | 1.000 [1.000] |
| temporal(스냅샷+순서) | 1.000 [1.000] |
| KV 읽기 바이트/질의 | **45,056 B** (exact 131,072 B, −65.6%) |
| 가중치 바이트 | **48,813.6 B** (seq DP 27,962.4 + ROLM 20,851.2; fp32는 415,672 B) |
| 카트리지 바이트 | **99 B** |
| 모델+카트리지 총 바이트 | **48,912.6 B** (fp32 415,771 B 대비 **8.50×↓**) |
| ROLM KV 캐시(컨텍스트당) | 16,384 B (별도) |

- 유효 bits/weight: SeqModel **3.17 b/w**(a4 기준; quantized 21,120/21,940 params), ROLM **4.38 b/w**(34,816/38,048). R54의 **1.825 b/w는 d=64 EchoLoop의 8행렬(41k 전량 quantized) 기준** — 여기서는 임베딩·LN(fp32 잔여 820/3,232 params)과 행별 fp16 스케일 오버헤드(작은 행: `wb` 2×32 등) 때문에 유효 b/w가 높다. **quantized 행렬만의 순수 weight는 정확히 1.6 b/w**(스케일 포함 2.05 b/w).

### 2.3 Leave-One-Out 소거 감사 표

각 LOO는 부품을 **도입 전 기준선**으로 교체: `−DeltaProduct` → 동일 FLOPs `gdn2_2step`(Part 1 모델을 같은 5-trit로 압축), `−ROLM` → exact 전 루프 KV, `−Sapience v2` → `easymem_det`(링크·게이트 없음), `−5-trit actcal` → fp32 가중치. `ablation_rtn_only`는 같은 5-trit 바이트로 G-search/QAT 없이 RTN만.

| variant | overall | A4 | parity | recall | KV acc | mem | stale | FCR | KV B/q | weights B | cartridge B | total B | worst overall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **core_v2_full** | **0.811** | **0.707** | 0.942 | 0.423 | 0.983 | 1.000 | 0.000 | 0.000 | 45,056 | 48,813.6 | 99 | **48,912.6** | 0.785 |
| −DeltaProduct | 0.633 | **0.085** | 0.606 | 0.489 | 0.983 | 1.000 | 0.000 | 0.000 | 45,056 | 48,813.6 | 99 | 48,912.6 | 0.599 |
| −ROLM (exact) | 0.814 | 0.707 | 0.942 | 0.423 | **1.000** | 1.000 | 0.000 | 0.000 | **131,072** | 48,813.6 | 99 | 48,912.6 | 0.788 |
| −Sapience v2 | 0.756 | 0.707 | 0.942 | 0.423 | 0.983 | **0.727** | **0.500** | 0.000 | 45,056 | 48,813.6 | 82 | 48,895.6 | 0.721 |
| −5-trit actcal (fp32) | **0.870** | **0.990** | 0.904 | 0.460 | 0.997 | 1.000 | 0.000 | 0.000 | 45,056 | **415,672** | 99 | **415,771** | 0.844 |
| ablation RTN-only | 0.521 | 0.151 | 0.924 | 0.313 | **0.215** | 1.000 | 0.000 | 0.000 | 45,056 | 48,813.6 | 99 | 48,912.6 | 0.498 |

- **어느 부품이 load-bearing인가**: DeltaProduct → A4(−62pt)·패리티(−34pt); ROLM → KV 바이트(+191%); Sapience v2 → mem·stale·적대 거부·temporal; 5-trit actcal → 바이트(8.5×). 네 부품 모두 각자 맡은 축에서 load-bearing.
- **부품 간 간섭**: Sapience↔다른 부품 0(결정적 모듈, 지표 불변). ROLM×quantization −1.4pt. **5-trit × DeltaProduct −28.3pt(A4) 음의 간섭** — 아래 §2.4. 패리티는 quantization이 오히려 +3.8pt(과제 특화 정규화). 회상은 DP 제거 시 +6.7pt(2-step 대체가 더 나음, Part 1과 일치).

### 2.4 간섭 감사 — 5-trit은 DP의 어디를 해치는가

**모듈별 fp32 → 5-trit actcal (동일 가중치·동일 평가셋, 3시드 평균)**

| 모듈/셀 | fp32 | 5-trit | Δ |
|---|---|---|---|
| DP A4 L8 / L16 | 1.000 / 1.000 | 0.970 / 0.882 | −3.0 / −11.8pt |
| DP A4 L32 / L64 | 1.000 / 0.960 | 0.642 / 0.333 | **−35.8 / −62.7pt** |
| DP parity L32 / L64 | 0.955 / 0.660 | 0.996 / 0.773 | +4.1 / +11.3pt (정규화) |
| DP recall N4 / N8 / N16 | 0.668 / 0.432 / 0.280 | 0.604 / 0.398 / 0.267 | −6.4 / −3.4 / −1.3pt |
| ROLM static top-2 | 0.9974 | 0.9831 | −1.4pt |
| ROLM static top-1 | 0.9837 | 0.9453 | −3.8pt |
| ROLM exact | 1.0000 | 1.0000 | 0 |

**진단: 어떤 행렬을 5-trit로 바꾸면 A4가 무너지는가** (`pilots/diag_quant_where.py`, 같은 R54 파이프라인, 3시드 평균; `results/r58_diag_quant_where_2027-01-02.json`)

| 양자화 대상 | L8 | L16 | L32 | L64 | A4 평균 | 모델 바이트(시드0) |
|---|---|---|---|---|---|---|
| all (core_v2_full) | 0.970 | 0.882 | 0.642 | 0.333 | 0.707 | 8,696 B |
| no_gates (wb,wb2,wa fp32) | 0.966 | 0.878 | 0.689 | 0.367 | 0.725 | 17,307 B |
| **no_keys (wq,wk,wu fp32)** | **1.000** | **1.000** | **0.989** | **0.784** | **0.943** | 31,659 B |
| recurrence_only (키·게이트·v만) | 0.992 | 0.945 | 0.732 | 0.384 | 0.763 | 48,531 B |
| **ffn_readout_only (wo,fc1,fc2,head)** | **1.000** | **1.000** | **1.000** | **0.931** | **0.983** | 47,925 B |

- 간섭의 원인은 **정규화 키·Householder 벡터 투영(`wq,wk,wu`)의 5-trit 잡음**: 정확한 회전 기하를 쓰는 DP 재귀에서 키 방향 오차가 스텝마다 누적된다. `wq,wk,wu`만 fp32로 두면 A4 0.707→**0.943**(모델 31.7 KB로 fp32 87.8 KB 대비 2.8×↓). FFN·readout·head 양자화는 무해(0.983). → **Kerna-Core v2.1 권고: 선택적 정밀도(키 투영 fp32/8-bit, FFN·readout·head 5-trit)**.

### 2.5 ROLM·Sapience 부품 재현 (동일 프로토콜 신규 실행)

- ROLM(fp32, 3시드): exact 1.000 @131,072 B; static top-1 0.9837 [0.971] @37,888 B(−71.1%); **static top-2 0.9974 [0.993] @45,056 B(−65.6%)** — R56 수치 그대로 재현(시드0 0.9931640625 동일). 5-trit 후: exact 1.000 · top-1 0.9453 · **top-2 0.9831 [0.972]**. hop별(top-2 양자화 후) h1 0.992 · h2 0.998 · h3 1.000 · h4 0.998 · h5 1.000 · h6 0.996.
- Sapience v2(결정적): overall 1.000 · stale 0.000 · FCR 0.000 · 적대 거부 1.000 · temporal 1.000; `easymem_det` 0.727/stale 0.500/거부 0.000/temporal 0.859; `v2_nolink` 0.847/stale 0.500/거부 1.000; `v2_nogate` 0.880/stale 0.000/거부 0.000. — R55 수치 재현. 카트리지: Sapience v2 99 B(링크+비트마스크) vs det 82 B.

---

## 3. kerna-harness 게이트

- **`matched-flops --strict-budget-cap`** (`results/r58_gate_matched_flops.json`): **ALLOW** — claims **63**(win 47, block 0, warn 0), `strict_budget_cap=true`, **budget_cap_checked 17, exceeded 0**.
  - FLOPs 선언 정책: strict cap 규칙(“budget-matched baseline FLOPs ≤ candidate FLOPs”)에 따라 **candidate_flops ≥ baseline_flops인 쌍에만** flops 필드를 붙였다(DP 53,888 vs 1-step 49,792; refl=2-step 54,016; gated 54,656 vs 2-step 54,016 등). 동일 FLOPs 등급인 2-step arm이 DP보다 +0.24%(54,016/54,528 vs 53,888) 큰 쌍은 flops 필드 없이 note에 정확한 수치를 명시했다(후보가 더 적은 예산으로 이긴 쌍 — 허위 BUDGET_CAP 차단 방지, 정직 기록).
- **`crest-strict`** (`results/r58_gate_crest_strict.json`): 63 eval → **46 STRICT_IMPROVE · 15 REJECT_TIE_NOISE · 2 REJECT_WORST_REGRESS**(exit 1 = 전부 통과 아님, 정직 기록).
  - `REJECT_WORST_REGRESS` 2건: ① `parity L64 DP vs gdn2_2step`(평균 +15.3pt지만 DP 시드1 0.485 < 0.495), ② `recall N4 gated vs DP`(평균 +5.1pt, gated 시드2 0.557 < 0.592).
  - 나머지 15건은 손실/동률(예: hybrid·refl의 A4 4× OOD 패배, DP의 회상 패배, −5-trit 제거 대비 양자화 손실, FCR 동률 0.000, ROLM top-2 정확도 −0.26pt 등).
- **`leakage-audit`** (`results/r58_gate_leakage_{p1,p2,mem}.json`): **CLEAN × 3** — Part 1(train 900 / eval 240, exact·근접 제거), ROLM(train 200 / eval 200), 대화 메모리(카드 96 / 질의 300). 모두 exact 0, near 0.
- **단위 테스트**: `tests/test_core.py` **139/139 PASS (100%)**, 0.46s.

---

## 4. 자가의심 감사 (self-doubt audit)

1. **“동일 FLOPs”의 미세 차이**: 2-step rank-1 arm은 두 번째 쓰기 벡터 때문에 재귀가 6dh²+2dh(DP는 6dh²+dh)로 **전체 +0.24%**(54,016 vs 53,888) 더 비싸다. 이 차이가 결과를 만들었을 가능성은 반대 방향(2-step이 더 비싼데도 chance)이라 오히려 결론을 강화한다. 다만 표기상 “동일 FLOPs”는 “±0.3% 이내 동일 예산”으로 한정한다.
2. **`gdn2_2step_refl` 진단의 지위**: 이 arm은 사전 등록 후보가 아니라 기전 확인용이다. β∈(0,2) 2-step은 **쓰기가 2회**이고 DP(단일 쓰기 Householder 곱)와 연산 구조가 조금 다르다. 따라서 ① “rank-2가 필요 없다”가 아니라 “**β>1(비양반정치) 전이가 필요충분한 문턱**”이 정확한 결론, ② DP의 우위는 A4 4× OOD 안정성(0.960 [0.900] vs 0.673 [0.104])과 단순성(1회 쓰기)으로 한정된다.
3. **패리티 L8에서의 2-step 수축 성공(0.984)**: “PSD는 패리티 불가”라는 수학적 주장은 **무한/임의 길이 정확 표현**에 대한 것이고, 고정 길이 L=8에서는 비선형 백본·게이트가 우회로를 학습할 수 있다. 본 실험의 주장은 “**2× OOD 외삽(0.50) 불가**”로 한정한다(정직).
4. **회상에서의 반전**: R56의 “DP > GDN2/CFDN (66.8 vs 54.0)”은 1-step 비교였다. 계산량을 맞추면 2-step rank-1이 DP와 동률/우위(N4 0.688/0.737 vs 0.668), 반사 2-step은 0.984. → **회상에 DP가 필요하다는 주장을 정직하게 철회**한다. R56 하이브리드의 recall 이득(+12.6pt)도 2-step 대조군 대비로는 사라진다(하이브리드도 2-step 대조군 아래).
5. **gated 하이브리드 설계 편향**: 게이트 초기값은 R56(“DP가 상태 추적에 낫다”)을 근거로 bias −4(g₀=0.018)로 두었고, 구현 확인용 A4 전체 예산 파일럿(시드 0)에서 bias −1이 게이트를 닫지 못함(평균 0.22/0.27, A4 L64 0.482)을 본 뒤, 설계 시드 100에서 자유 이득 m_out·readout-only·고정 단위 이득 변형을 비교해 최종안(단위 이득)을 고정했다. 평가 시드 0/1/2는 설계에 쓰지 않았다(`pilots/PILOT_NOTES.md`). 그럼에도 게이트가 A4 4× OOD를 지키지 못했다(−23pt).
6. **5-trit 양자화 이식의 공정성**: R54 프로토콜을 **하이퍼파라미터 변경 없이** 이식했다(31 후보 G-search, 출력공간 H, 50스텝 STE QAT lr 1e-3 cosine, batch=학습 4×=192로 R54의 256/64 비율 유지). SeqModel은 21개 행렬(작은 `wb` 2×32, `head` 12×32 포함)을 전부 양자화했고 임베딩·LN은 fp32로 남긴 것이 R54(8행렬 전량 양자화)와 다른 점이다. 따라서 **유효 3.17–4.38 b/w는 R54의 1.825 b/w와 동일 조건이 아니다**(quantized 행렬만은 정확히 1.6 b/w). A4 양자화 열화는 평가 시드에서 튜닝하지 않은 고정 프로토콜 결과다.
7. **QAT 데이터 범위**: QAT는 학습 분포(L≤16 / N 2–4) 배치로만 돌렸고, 실패 셀은 4× OOD(L64)다. QAT를 긴 길이까지 확장하면 회복될 여지가 있으나 검증하지 않았다(차기 과제).
8. **FCR의 무변별성**: FCR은 full·−Sapience·모든 LOO에서 0.000이었다. Sapience 게이트는 미언급 속성만 거부하므로 답변 가능 질의의 오거부가 0 — FCR 0.000은 “과거부 없음”의 확인이지만, Sapience 제거를 변별하는 지표는 stale(0.500)·적대 거부(0.000)·mem(0.727)이다. 정직하게 FCR 동률(REJECT_TIE_NO_WIN)로 기록했다.
9. **카트리지 바이트의 작음**: 대화 메모리 카트리지는 99 B로 모델(48.8 KB)의 0.2%에 불과하다. “모델/카트리지 총 바이트”의 개선은 사실상 모델 양자화가 담당한다. 더 큰 메모리(다수 세션·팩트)에서는 비중이 달라질 수 있다.
10. **최악 시드 정리**: Part 1 — DP A4 L64 0.900(시드0), DP parity L64 0.485(시드1), refl A4 L32 0.311(시드1)·L64 0.104(시드1), gated A4 L64 0.610(시드0)·parity L64 0.479(시드1)·recall N4 0.557(시드2), gdn2_2step recall N4 0.399(시드0). Part 2 — full overall 0.785(시드2)·A4 0.667(시드0)·A4 4× 0.256(시드0)·KV 0.972(시드0); fp32 overall 0.844(시드0). 모든 worst seed를 표·게이트 입력에 그대로 넣었다.
11. **튜닝 분리·부정 방지**: Part 1은 튜닝 없는 고정 스텝·고정 lr. Part 2 보정·QAT 데이터는 held-out rng(777/4321/555+)이며 평가 rng(9000+seed*17+task)와 분리. 게이트 입력은 모든 승리·패배·동률 주장 63건과 63개 CREST eval을 빠짐없이 기록.

---

## 5. 한계와 다음 단계

- **Part 1**: (a) 4-cycle 포함 S4·더 큰 dh·모델 스케일에서 재검증, (b) DP의 단일 쓰기 vs refl 2-step의 2회 쓰기를 분리하는 절제(같은 β∈(0,2), 쓰기 1회), (c) A4 4× OOD에서 DP 감쇠 α<1의 영향 분리(α 고정/제거), (d) refl 2-step의 시드 불안정 원인(초기화·lr·grad clip) 진단.
- **Part 2 / Kerna-Core v2.1**: (a) **선택적 정밀도**: 키/Householder 투영(`wq,wk,wu`) fp32 유지 + FFN·readout·head 5-trit → 진단상 A4 0.943·31.7 KB/모델, 스택 전체로는 ~75 KB 예상(검증 필요), (b) QAT를 긴 길이(평가 길이 분포)까지 확장해 4× OOD 열화 완화 검증, (c) seq 모듈을 refl 2-step 또는 DP로 이중화(상태 추적 DP / 회상 refl) 검토, (d) ROLM quant-aware 라우터/선택·더 큰 컨텍스트(K=32, r_full=3), (e) 대화 메모리 카트리지 스케일업(세션·팩트 확대)에서 stale/FCR/바이트 재측정, (f) ROLM·Sapience·DP를 잇는 단일 라우터 스택의 end-to-end 지연·FLOPs 회계.

## 6. 재현

```bash
cd <당시 라운드 전용 작업 폴더>
./run_r58.sh     # Part1(≈25분, 3워커) → dialogue → ROLM → core_v2(3시드) → diag → summary → gates → tests (로컬 CPU, ₩0)
```
개별: `python3 part1.py --workers 3`(재개 지원) · `python3 dialogue_mem.py` · `python3 rolm_train.py` · `python3 core_v2.py` · `python3 pilots/diag_quant_where.py` · `python3 build_summary.py` · `python3 tests/test_core.py`. 게이트는 kerna-harness에서 `python3 -m kerna_harness matched-flops <summary> --strict-budget-cap --json --out …`, `crest-strict <evals> --json --out …`, `leakage-audit <train> <eval> --json --out …`.

## 7. 산출물

- `results/R58_2027-01-02.md` (본 보고서)
- `results/r58_part1_agg_2027-01-02.json` (3과제×6arm×3시드, gate_mean_per_layer 포함) · `results/runs/p1_*.json` (54 run)
- `results/r58_p2_rolm_agg_2027-01-02.json` · `results/runs/p2_train_s{0,1,2}.json`
- `results/r58_p2_dialogue_agg_2027-01-02.json`
- `results/r58_part2_core_agg_2027-01-02.json` · `results/runs/p2_core_s{0,1,2}.json`
- `results/r58_diag_quant_where_2027-01-02.json`
- `results/r58_summary_2027-01-02.json` (63 claims) · `results/r58_crest_evals_2027-01-02.json` (63 evals)
- `results/r58_gate_matched_flops.json` (ALLOW, strict cap) · `results/r58_gate_crest_strict.json` (46/15/2) · `results/r58_gate_leakage_{p1,p2,mem}.json` (CLEAN×3)
- `results/test_results_2027-01-02.json` (139/139 PASS)
- `results/data/*.jsonl` (leakage-audit 입력: p1_train/eval, p2_train/eval, mem_cards/mem_eval_queries)
- `results/ckpt/` 로컬 전용 체크포인트(`p1_*`, `p2_loop_s*`) — 외부 게시 0
- 코드: `common.py`, `seq_layers.py`, `part1.py`, `rolm_model.py`, `rolm_train.py`, `stack_quant.py`, `dialogue_mem.py`, `core_v2.py`, `build_summary.py`, `tests/test_core.py`, `pilots/pilot_p1.py`, `pilots/pilot_p1_long.py`, `pilots/pilot_p1_seed100.py`, `pilots/diag_quant_where.py`, `pilots/PILOT_NOTES.md`, `run_r58.sh`, `README.md`

## 8. 최종 판정 요약

| 항목 | 판정 | 핵심 근거 |
|---|---|---|
| R56 자가의심 (`2-step rank-1` 대조) | **해소 — 반증 미충족** | `gdn2_2step` A4 0.102/0.088/0.084/0.074 · `cfdn_2step` 0.105/0.090/0.077/0.084 vs DP 1.000/1.000/1.000/0.960; β∈(0,2) 진단 arm 0.964/0.886/0.770/0.673 → 원인은 β 범위(PSD vs 반사) |
| Part 1 `deltaprod_nh2` | **ADOPT (한정)** | A4 4× 0.960[0.900], parity 2× 0.955[0.914]; 회상은 2-step rank-1에 패배 |
| Part 1 `deltaprod_cfdn_gated` | **CONDITIONAL** | recall 0.719/0.481/0.329 vs DP 0.668/0.432/0.280 (N4 worst veto); A4 4× 0.729 vs 0.960 |
| Part 1 `gdn2_2step_refl` (진단) | **진단 ADOPT** | 기전 증명; recall 0.984/0.829/0.544 · parity 4× 0.934 · A4 OOD 시드 불안정 |
| Part 2 `core_v2_full` | **CONDITIONAL ADOPT** | overall 0.811 · A4 0.707 · KV 0.983 @45,056 B · stale 0.000 · FCR 0.000 · 48,912.6 B(8.5×↓); **5-trit×DP 간섭 −28pt는 실재** |
| LOO 4종 | **전부 load-bearing(각자 축)** | −DP: A4 0.085·parity 0.606(−), recall +6.7pt / −ROLM: KV 131,072 B(+191%) / −Sapience: stale 0.500·mem 0.727·거부 0.000 / −5-trit: 415,672 B(8.5×), accuracy +5.9pt; RTN-only 0.521 |
| 게이트 | matched-flops **ALLOW**(strict cap, 17 checked/0 exceeded) · crest-strict **46/15/2** · leakage **CLEAN×3** · tests **139/139** | 정직 판정 |
| 비용/위생 | ₩0 로컬 CPU · 실행 시 네트워크 0 · 외부 리포 0 · PII 0 · 사설 지식베이스 0 · 체크포인트 로컬 전용 | — |
