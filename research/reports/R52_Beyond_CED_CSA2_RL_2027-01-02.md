# R52 · Beyond CED · Beyond CSA2 · Beyond RL (BodyWash + RiskPO + EEPO + AMIR)

**날짜**: 2027-01-02 · **비용**: ₩0 (로컬 CPU, 4코어 1스레드/프로세스) · **시드**: 0/1/2 · **실행 시 네트워크 0** · **외부 리포 수정 0** (비공개 운영 로그에 R52 1줄만 추가)
**산출물**: `results/r52_part1_agg_2027-01-02.json` · `r52_part2_agg_2027-01-02.json` · `r52_part3_agg_2027-01-02.json` · `r52_summary_2027-01-02.json` · `r52_crest_evals_2027-01-02.json` · `r52_gate_matched_flops.json` · `r52_gate_crest_strict.json` · `test_results_2027-01-02.json`; 코드 `common.py`, `task52.py`, `part1.py`, `part2.py`, `part3.py`, `build_summary.py`, `tests/test_core.py`, `run_p1.sh`/`run_p2.sh`/`run_p3.sh`, `pilots/`; 체크포인트는 로컬 전용(외부 게시 0)
- **원칙**: 논문 복제에서 멈추지 않고 **원문 기법을 기준선으로 두고, 능가하는 개선 변형을 동일 조건(동일 FLOPs/bytes, 3시드 0/1/2, paired mean±std + worst seed, 통제군, 자가의심 감사)으로 대결**.
- **단위 테스트**: 26/26 PASS (100%) → `results/test_results_2027-01-02.json`
- **실행형 게이트**: `kerna-harness matched-flops` → **ALLOW** (claims 33, win 18, block 0, warn 0) · `kerna-harness crest-strict` → 20 eval = **9 STRICT_IMPROVE · 10 REJECT_TIE_NOISE · 1 REJECT_WORST_REGRESS** (정직 기록: CLI exit 1 = 전부 통과는 아님)
- **Kerna 반영 (v1.42.0)**: 같은 릴리스에 S-티어 스윕(2027-01-02)에서 발굴한 **`BTc-SSM`** 원리를 순수 C11 런타임 헬퍼 `runtime/kerna_btc_ssm.h`(`kerna_btc_ssm_*`)로 승격 — Q12 고정소수점 다중스케일 시프트-덧셈 재귀(0곱셈·0실수·데이터 분기 0), 1-op 라운드-투-니어리스트 감쇠(`+(1<<(shift-1))`), 1-bit 극성 입력, AVX-512/AVX2 경로 == 스칼라 폴백 비트동일, `D=4096` 상태 16 KiB, arena Δ 0. 검증 `tests/test_v142_btc_ssm.c` **186 checks**: 16,384-스텝 Q12 DC 바이어스 감사 **RNE −0.000122 vs naive trunc +0.002905 (23.91×↓)**, FP64 EMA 대비 cos **0.999999997** (trunc 0.999999395), 435,358회 독립 int64 참조 대조 0 불일치, SIMD==스칼라 25 클래스 + 512-스텝 궤적 해시 동일, 4T==1T(4096×64) 차이 0, vectorized/스칼라 처리량 (측정 환경: AMD EPYC 9R45, zig cc/clang -O3 -march=native, 1스레드) **0.174 / 0.156 µs/step**, `D=4096` 상태 바이트 **16,384**. 함께 `runtime/kerna_lut_mm.h`의 런타임 LUT 초기화를 **컴파일타임 `static const`(.rodata) 테이블**로 전환(비트동일, `lut_mm_init()` 무동작 심, `.init_array`/생성자 0 — Strata #12918 `SIGILL` 교훈). 컴파일러 변경·새 `.krn` 내장 0 (`tests/run_tests.py` 섹션 55).

## 결론 요약

| 파트 | 판정 | 한 줄 |
|---|---|---|
| Part 1 — Beyond CED | **CONDITIONAL ADOPT** | matched-FLOPs에서 `ced_asym_33_67`(인코더 2 + 디코더 4) **0.986 [worst 0.978]** · `ced_multitap` **0.939 [0.920]** 둘 다 원문 50/50 CED **0.818 [0.699]** 와 `decoder_only` **0.764 [0.708]** 를 능가. 단 matched-**steps**(800 동일)에서는 decoder_only 0.764가 최고 → 승리의 상당 부분은 "싼 디코더 연산량으로 더 많은 스텝" 몫. 글로벌 KV는 전 CED 변형이 decoder_only의 **1/6**(6,912 vs 41,472 B/seq). |
| Part 2 — Beyond CSA2 | **CONDITIONAL ADOPT** | 동일 평균 인덱스 FLOPs(182.1 vs 177.8/lt, +2.4%)에서 엔트로피 게이팅 **0.643 [0.576]** > 정적 [F,R,X]×2 **0.465 [0.332]** (+17.8pt, worst +24.4pt). 단 **random-gated 통제군도 0.625 [0.471]** → 정적 스케줄의 딱딱함을 깬 것이 이득의 대부분, 엔트로피 신호 자체 기여는 mean +1.8pt · worst +10.5pt. full_all(0.710, 272.0 FLOPs) 대비 67% 비용으로 정확도 90.6% 보존. |
| Part 3 — Beyond RL | **REJECT** (이 규모·과제에서) | GRPO **0.217 [0.177]**(+4.4pt over SFT base 0.173)가 최강. RiskPO 0.159 [0.105], EEPO 0.205 [0.147], AMIR-GRPO 0.211 [0.170], BodyWash-Muon 0.199 [0.152], 초월 하이브리드 BodyWash+RiskPO+AMIR **0.153 [0.130]** — 어느 것도 GRPO를 못 이김. 하이브리드는 두 구성요소(BodyWash 0.199, RiskPO 0.159)보다도 나빠 **정직 REJECT**. |

---

## Part 1 — Beyond CED (arXiv:2609.19969, DeepSeek V4.1 Flash)

### 설계 (클린룸 토이, T=36 marked-chain 2-hop recall, chance 12.5%)
- 과제: `[BOS, FILLER, M0, d0, <2개의 순열된 (M_i, op_i) 쌍>, FILLER×26, QUERY, EQ]`, 답 = `op2(op1(d0)) mod 8`. 사실(fact)은 위치 2..7에만 있고 디코더 창(T-8..T-1) 밖 → CED 디코더는 **인코더 글로벌 KV 없이는 풀 수 없음**.
- 모델: L=6, d=48, h=4, d_ff=96 (decoder_only 143,960p / CED 제품군 148,664p — 공유 KV 투영 2d² 만큼 +3.3%, CED 변형끼리는 완전 동일).
- `decoder_only`: 6층 전체 인과 어텐션. `ced_50_50`: 인코더 3층(전체 인과) + 디코더 3층(SWA 창 W=8, **bounded replay** = 디코더 프리필은 마지막 8토큰만 처리, **인코더 마지막 층 KV 투영 1개를 모든 디코더 층이 공유 재사용**).
- 개선 변형: `ced_asym_67_33`(4+2), `ced_asym_33_67`(2+4), `ced_multitap`(단일 마지막 층 대신 **인코더 중간+마지막 2탭 KV 융합**, 탭당 d/2 헤드 → 파라미터·KV 바이트 동일).
- 프로토콜: `matched_flops`(해석적 학습 FLOPs 동일, 3×(프리필 FLOPs)×스텝×배치 모두 1,646~1,647 GFLOPs/런), `matched_steps`(전 팔 800스텝). 배치 64, AdamW lr 2e-3(warmup+cosine), 3시드.

### 결과 — matched_flops (동일 총 FLOPs)
| arm | steps | acc mean±std | worst | seeds | prefill FLOPs/seq | global KV B/seq | local KV B/seq |
|---|---|---|---|---|---|---|---|
| decoder_only | 800 | 0.764±0.076 | 0.708 | .851/.708/.733 | 10.72M | 41,472 | 0 |
| ced_50_50 (원문) | 1231 | 0.818±0.108 | 0.699 | .911/.843/.699 | 6.97M | 6,912 | 4,608 |
| ced_asym_67_33 | 1030 | 0.812±0.096 | 0.744 | .770/.921/.744 | 8.33M | 6,912 | 3,072 |
| **ced_asym_33_67** | 1529 | **0.986±0.008** | **0.978** | .991/.990/.978 | 5.61M | 6,912 | 6,144 |
| **ced_multitap** | 1231 | **0.939±0.027** | **0.920** | .920/.928/.970 | 6.97M | 6,912 | 4,608 |

### 결과 — matched_steps (동일 800스텝)
| arm | acc mean±std | worst |
|---|---|---|
| decoder_only | **0.764±0.076** | **0.708** |
| ced_asym_67_33 | 0.742±0.158 | 0.621 |
| ced_asym_33_67 | 0.723±0.026 | 0.707 |
| ced_multitap | 0.701±0.009 | 0.691 |
| ced_50_50 | 0.687±0.050 | 0.650 |

### 판정과 해석
- **개선 변형이 원문 CED를 능가**: matched_flops에서 `ced_asym_33_67`(얕은 인코더+깊은 디코더) +16.9pt, `ced_multitap` +12.1pt (crest-strict **STRICT_IMPROVE**). 두 변형 모두 원문 50/50과 **파라미터·글로벌 KV 바이트 동일**.
- **비용**: `ced_asym_33_67`은 프리필 FLOPs −19.5% (5.61M vs 6.97M)로 가장 싸고, 글로벌 KV는 원문과 동일(1/6 of decoder_only). `multitap`은 추가 FLOPs 0, 바이트 0으로 정확도 +12.1pt.
- **자가의심**: matched_steps에서 순위가 뒤집힘 → `asym_33_67`의 승리는 "디코더가 싸서 같은 FLOPs에 1.9배 스텝(1529 vs 800)을 받은 것 + 깊은 디코더가 조합(composition)에 유리한 것"의 혼합. `ced_50_50 vs decoder_only`는 mean +5.4pt지만 **worst seed 0.699 < 0.708 → crest-strict REJECT_WORST_REGRESS** (정직 기록). `ced_asym_67_33`은 mean −0.6pt로 원문 대비 미승 (REJECT_NO_WIN). 과제가 1-hop 조합 위주이고 T=36로 짧아 "장문" 일반화 주장은 제한적.

---

## Part 2 — Beyond CSA2 (arXiv:2609.19969 §2.3.1 Full/Reindex/Reuse)

### 설계
- 같은 T=36 과제. 블록 압축 CSA: BLK=2 블록(사실 쌍이 블록 경계에 정렬), 블록 요약=평균 히든. 각 층: (a) 자기 블록 내 토큰 인과 어텐션 + (b) 블록 인덱서 `q_idx(x_t)·k_idx(블록요약)/√d_idx` → 후보 과거 블록 게이트 `g`를 토큰 어텐션 로짓에 `log g[block(j)]`로 가산 → 인덱서가 메인 손실로 end-to-end 학습.
- 모드: **Full**=모든 과거 블록(n_past) 채점, **Reindex**=축소 후보(짝수 블록 ∪ 이전 층 top-2)만 채점, **Reuse**=채점 0, 이전 층 게이트 g 재사용.
- 팔(3시드, 800스텝 동일): `full_all` / `csa2_static`=[F,R,X,F,R,X] / **`csa2_entropy_gated`**(층0 Full, 층≥1은 **이전 층 게이트 엔트로피**로 저→Reuse·중→Reindex·고→Full; 임계값은 학습 후 held-out 보정 스플릿에서 정적 비용과 일치하도록 캘리브레이션) / `csa2_random_gated`(같은 모드 비율(Full .20/Reindex .40/Reuse .40), 신호 없음 — 통제군).

### 결과 (800스텝, 3시드)
| arm | acc mean±std | worst | seeds | index scores/lt | index FLOPs/lt | KV read B/lt | attended tok/lt | F/R/X 비율 |
|---|---|---|---|---|---|---|---|---|
| full_all | 0.710±0.110 | 0.615 | .685/.830/.615 | 8.50 | 272.0 | 1,532 | 15.3 | 1/0/0 |
| csa2_static | 0.465±0.170 | 0.332 | .332/.656/.406 | 5.56 | 177.8 | 1,366 | 13.5 | .33/.33/.33 |
| **csa2_entropy_gated** | **0.643±0.063** | **0.576** | .701/.576/.652 | 5.69 | 182.1 | 1,549 | 14.9 | .39/.18/.43 |
| csa2_random_gated | 0.625±0.178 | 0.471 | .819/.584/.471 | 5.65 | 180.9 | 1,604 | 16.5 | .33/.33/.33 |

### 판정과 해석
- **동일 평균 인덱스 비용(+2.4%)에서 정적 대비 +17.8pt mean / +24.4pt worst** (crest-strict STRICT_IMPROVE). 인덱스 FLOPs는 full_all의 67%, KV read 바이트는 유사~약간 높음(gated가 Full을 고엔트로피 토큰에 몰아줌).
- **자가의심**: random-gated 통제군이 mean 0.625로 gated(0.643)에 근접(차 +1.8pt, worst는 0.471 vs 0.576으로 +10.5pt) → "정적 고정 스케줄을 깨는 것"이 이득의 대부분이며 **엔트로피 신호의 순효과는 작다**. 비용도 gated가 정적보다 2.4% 비쌈. full_all 대비 정확도는 −6.7pt(보존율 90.6%). `static`은 full_all 대비 −24.5pt로 정적 할당 자체가 손해.

---

## Part 3 — Beyond RL (BodyWash · RiskPO · EEPO · AMIR-GRPO)

### 설계 (클린룸 근사 명시)
- 과제: **3-hop affine 합성 over Z_16**(8개 op), 단일 토큰 답, verifiable 0/1 보상, chance 6.25%. 4층 인과 LM 109k 파라미터. SFT base 4000스텝(정확도 21.0/13.3/17.8% — 일부러 약한 base로 RL 여지 확보).
- RL: B=48 프롬프트 × G=8 롤아웃, on-policy 1스텝, 2500스텝(EEPO만 스텝비용 1.375× 반영해 1818스텝 = matched FLOPs), KL(π‖base) β=0.01 공통.
- 팔:
  - `grpo`: 그룹 정규화 advantage + KL (기준선)
  - `riskpo`: arXiv:2510.00911의 **MVaR 번들**을 논문 수식 그대로 — B_q=4 프롬프트 번들, 프롬프트별 랜덤 순열로 G개의 겹치지 않는 번들 점수 R_B, 온라인 quantile 추적(qα=.5, qβ=.9, γ=.1), `A_j = −(1+ω)(qα−R_B)⁺ + g(R_B,qα,qβ)` (ω=1)
  - `eepo`: arXiv:2510.05837v2 — 롤아웃 모델 복사, 1단계 G/2 샘플 → (정규화 엔트로피 이동평균 < α=0.6일 때) 상보 손실 `log(1−clamp(p))`로 **단일 SGD 상승 스텝**(η=0.5)으로 망각 → 2단계 G/2 샘플 → 롤아웃 모델 importance ratio로 GRPO 목적
  - `amir_grpo`: arXiv:2601.03661 — 그룹 내 `r_i>r_j` 쌍에 DPO식 `log σ(β[(ℓθ_i−ℓref_i)−(ℓθ_j−ℓref_j)])`, β=.2, λ=.1 가산
  - `bodywash_muon`: `github.com/zyc00/bodywash` 공개 설명의 **8줄 BodyWash 공식**(Cross-Gram `S=½(M1ᵀM2+M2ᵀM1)` 고유분해, 양/음 모드 분리, polar(Muon) + 음 모드 `κ(1−c)` 감쇠, κ=.5) + Muon polar(5 NS 스텝), 2D 투영 행렬만 spectral, 1D/emb/head는 이중 스트림 비상쇄 2차모멘트 AdamW. 스트림은 그룹 advantage 부호로 양/음 분리(양·음 부분집합 그래디언트 + 보조손실 0.5/0.5 분배). lr_mat .02, lr_1d 5e-4
  - **`bodywash_riskpo_amir`**(초월 하이브리드): BodyWash 이중 스트림 + RiskPO 번들 MVaR advantage + AMIR 쌍대 정규화

### 결과 (3시드, matched FLOPs)
| arm | acc mean±std | worst | seeds | Δbase | 엔트로피 first→last | 스텝 |
|---|---|---|---|---|---|---|
| (SFT base) | 0.1735 | 0.133 | .210/.133/.178 | — | 0.69 | 0 |
| **grpo** | **0.217±0.038** | **0.177** | .251/.177/.224 | **+4.4pt** | .694→.186 | 2500 |
| riskpo | 0.159±0.050 | 0.105 | .203/.105/.169 | −1.4pt | .698→.398 | 2500 |
| eepo | 0.205±0.050 | 0.147 | .242/.147/.225 | +3.1pt | .694→.383 | 1818 (active 1678/931/1609) |
| amir_grpo | 0.211±0.041 | 0.170 | .251/.170/.212 | +3.7pt | .695→.194 | 2500 |
| bodywash_muon | 0.199±0.049 | 0.152 | .249/.152/.194 | +2.5pt | .693→.175 | 2500 |
| bodywash_riskpo_amir | 0.153±0.020 | 0.130 | .169/.130/.159 | −2.1pt | .701→.386 | 2500 |

### 판정과 해석
- **REJECT**: 어떤 단일 기법도, 하이브리드도 GRPO를 못 이김. 하이브리드는 구성요소(BodyWash 0.199, RiskPO 0.159)보다도 낮음 → "단순 합산이 아니라 엔트로피 붕괴 방지·최악 시드 개선" 가설 기각.
- **관찰**: RiskPO 계열(riskpo·hybrid)은 마지막 엔트로피 0.38~0.40으로 거의 붕괴하지 않았지만 보상이 오르지 않음 — 논문 수식대로의 MVaR advantage는 **전부 ≤ 0**(상위 번들 제외, 하위 꼬리만 밀어내림)이라 양성 강화 신호가 없는 구조가 토이 규모(1토큰 응답, 약한 base)에서 학습을 못 굴림. EEPO는 1818스텝으로 FLOPs를 맞춘 탓에 GRPO(2500)보다 약간 낮음(동일 스텝 수 아님).
- **한계**: 단일 토큰 응답·109k 파라미터·약한 SFT base(13~21%)·2500스텝의 작은 규모, bodywash 이중 스트림은 구현상 최대 3회 backward(공유 그래프)지만 해석적 FLOPs는 저장소의 "sign-bucketed ≤1.0×" 기준으로 계산(불일치 가능성 명시). EEPO 엔트로피 임계 α=0.6은 정규화 엔트로피 기준으로 재조정한 클린룸 값.

---

## 자가의심 감사 체크리스트

1. **동일 FLOPs**: P1은 학습 FLOPs를 1,646~1,647 GFLOPs로 3×(프리필 FLOPs)×스텝×배치로 일치(오차 <1%, 단위 테스트 `test_p1_matched_steps_equal_total_flops`). P2는 모든 팔 동일 아키텍처·스텝, 인덱스 FLOPs만 목적에 따라 달라 gated/static을 +2.4% 내로 맞춤(측정치 보고). P3는 스텝 비용 배수로 EEPO만 1818스텝.
2. **동일 bytes/파라미터**: CED 제품군 파라미터 148,664로 완전 동일, multitap은 단일 탭과 KV 바이트·FLOPs 동일. decoder_only는 −3.3%(공유 KV 투영 없음)로 명시.
3. **최악 시드**: 전 표에 worst seed 기록. crest-strict가 `ced_50_50 vs decoder_only`(matched_flops)의 **최악 시드 퇴행**을 자동 적발(REJECT_WORST_REGRESS).
4. **통제군**: P2 random-gated 통제군이 이득의 대부분을 설명(정직하게 본문·판정에 반영). P3는 SFT base(RL 0스텝) 대비 Δ 공개.
5. **해석적 FLOPs vs 구현**: P2 토큰 어텐션은 소형 T에서 dense 마스킹으로 구현(하드웨어 사정)되지만, 보고한 FLOPs/토큰·바이트는 설계(후보 블록 수·게이트 지지도) 기준 해석치. CED도 마찬가지로 해석적 카운트.
6. **데이터 누수**: P1/P2 facts는 위치 2..7(디코더 창 밖), 정답은 마지막 토큰에서만 예측. P2 임계값 캘리브레이션은 별도 보정 스플릿(seed 777), 평가는 seed 202.
7. **게이트**: matched-flops **ALLOW**(18 승리 주장 모두 동일예산 기준선이 엄격히 열위, CKA 지름길 없음). crest-strict는 20개 중 9 STRICT_IMPROVE / 10 REJECT_TIE_NOISE / 1 REJECT_WORST_REGRESS로 혼합(정직).

## 산출물
- `results/r52_part1_agg_2027-01-02.json` · `r52_part2_agg_2027-01-02.json` · `r52_part3_agg_2027-01-02.json` · `r52_summary_2027-01-02.json` · `r52_crest_evals_2027-01-02.json`
- `results/r52_gate_matched_flops.json` (ALLOW) · `results/r52_gate_crest_strict.json`
- `results/test_results_2027-01-02.json` (26/26 PASS)
- 코드: `common.py`, `task52.py`, `part1.py`, `part2.py`, `part3.py`, `build_summary.py`, `tests/test_core.py`, `run_p1.sh`/`run_p2.sh`/`run_p3.sh`, `pilots/`(학습가능성 탐색 파일럿)
- 체크포인트: `results/ckpt/` (63개, 로컬 전용, 게시 금지)
- 비공개 운영 로그에 `R52` 1줄 추가

**재현** (랩 폴더 기준, 로컬 CPU·네트워크 0):
```bash
sh run_p1.sh && sh run_p2.sh && sh run_p3.sh   # 3 seeds 0/1/2, matched-FLOPs/bytes
python3 build_summary.py                       # aggregate -> summary -> gates
python3 -m pytest tests/test_core.py -q        # 26/26 PASS
```

**비용**: ₩0, 로컬 CPU, 네트워크 0, 외부 리포 수정 0, 저장된 가중치 0(체크포인트는 로컬 전용), PII 0, 사설 지식베이스 0.
