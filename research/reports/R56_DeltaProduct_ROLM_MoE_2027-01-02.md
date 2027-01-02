# 🧬 R56 — DeltaProduct×CFDN 하이브리드 (Sequence) · 엔트로피 동적 ROLM (Memory) · 무재학습 MoE 프루닝

- 날짜: 2027-01-02 (KST) · 격리 폴더: 당시 라운드 전용 작업 폴더(본 리포에는 살균된 보고서만 수록)
- 비용: ₩0 (로컬 CPU 4코어, 실행 시 네트워크 0) · 외부 리포 수정 0 · PII 0 · 사설 지식베이스 0
- 가중치/체크포인트: `results/ckpt/` 로컬 전용 (외부 게시 0)
- 3시드 `0/1/2` paired mean±std + worst seed, held-out 보정 시드 `100`, 자가의심 감사 포함
- 원칙: 논문을 그대로 복제하지 않고, **원문 기준선**과 **원문을 넘는 개선 변형**을 동일 파라미터/동일 FLOPs·바이트 조건에서 1:1 대결
- 단위 테스트 `tests/test_core.py`: **39/39 PASS (100%)** → `results/test_results_2027-01-02.json`
- 실행형 게이트: `matched-flops` → **ALLOW** (47 claims, 28 win, 0 block, 0 warn) · `crest-strict` → 42 eval = **25 STRICT_IMPROVE · 16 REJECT_TIE_NOISE · 1 REJECT_WORST_REGRESS** (exit 1 = 전부 통과 아님, 정직 기록) · `leakage-audit` → Part1 **CLEAN** · Part2 **CLEAN**

근거(당시 내부 청사진 노트 — 비공개 작업 메모):
- `DeltaProduct` (`dl.acm.org/doi/10.52202/085713-5141`) — 토큰당 n_h번 Householder 곱으로 rank-n_h 전이
- `BTc-BitNet` (2026-12-30, Q12) — 0곱셈·다중스케일 시프트-덧셈 SSM
- `CFDN` (자사 R33/v1.34 발명) — 벡터 메모리 선행 갱신 + 잔차 행렬 학습
- `ROLM` (`arXiv:2612.46794`) — Read Once Loop Many, KV 청크를 MoE 전문가처럼 top-k 조회
- `2612.51082v1` — 재학습 없는 도메인 특화 MoE 전문가 프루닝

## 결론 요약

| 파트 | 판정 | 한 줄 |
|---|---|---|
| Part 1 — `DeltaProduct` (원문 기준선) | **ADOPT** | rank-2 Householder가 A4 상태 추적 **100.0% [100]** (L8/L16/2× OOD) vs rank-1 GDN2·CFDN·BTc 모두 **chance (~8%)** (2000스텝에서도), 패리티 2× OOD **95.5%** vs 50%, 다중키 회상 N4 **66.8%** vs GDN2 54.0%; 대가 +8.2% FLOPs (파라미터 동일). `BTc-SSM`은 0곱셈·state int8 −75%·FLOPs −16.7%의 비용 Pareto점(정확도는 낮음). |
| Part 1 — `deltaprod_cfdn_hybrid` (원문 초월 후보) | **CONDITIONAL ADOPT** | 다중키 회상 **79.4% [worst 59.0]** vs DP 66.8% [59.2] (OOD 2× 52.7 vs 43.2, 4× 34.0 vs 28.0), A4 ID·2× 동률(99.7 vs 100); **A4 4× OOD 85.5 vs 96.0 · 패리티 4× 57.0 vs 66.0 정직한 패배** · +0.95% FLOPs, +12 params |
| Part 2 — ROLM 정적 top-1/top-2 (원문) | **ADOPT** | KV 트래픽 **−71.1%** (37,888 vs 131,072 B/query)에 정확도 **98.37% [97.1]**, top-2는 **−65.6%**에 **99.74% [99.3]** (전체 100%) — 학습·보정 없는 추론 전용 선택, 동일 모델 |
| Part 2 — 엔트로피/마진 동적 top-k (원문 초월 후보) | **REJECT** | static_top2 트래픽 상한(22,528 values)에서 보정하니 98% top-2로 붕괴 → 정확도 **99.67% [99.1]** vs static top-2 **99.74% [99.3]**, 같은 트래픽 무작위 게이트 통제군 **99.74%** ≥ 후보 → 동일 트래픽에서 신호 기여 0. static top-1 대비로는 +1.3pt를 +18.7% 트래픽으로 산 것. |
| Part 3 — 빈도×특이성×기여노름 프루닝 (원문 초월 후보) | **CONDITIONAL ADOPT** | 50% 전문가 프루닝(동일 프루닝 연산)에서 타깃 보존율 **94.28% [91.5]** vs 원문 빈도만 **91.26% [88.6]** (3/3 시드), 기여노름만 92.61%, 무작위 78.90%; leave-one-out 제거 랭킹 94.06%와는 동률(+0.22pt). 정직한 비용: 비타깃 OOD 하락폭 **13.04% vs 11.82%** (+1.2pt 악화), 전체 대비 타깃 정확도 −5.7pt (전문가 파라미터 −50%, 전체 −38.5%). |
| 전체 | **CONDITIONAL_ADOPT** | Part 1: DeltaProduct(원문)가 핵심 대발견, 하이브리드는 recall 승·장문 OOD 패. Part 2: ROLM 원문 재현 강함, 동적 게이트는 REJECT. Part 3: 특이성×기여 가중이 빈도만보다 타깃 보존 우위(작은 OOD 비용). |

- **Kerna 반영 (v1.44.0)**: Part 1의 `DeltaProduct`(rank-n_h Householder, `H_i = I - beta_i k_i k_i^T`, n_h∈{1..4})를 `runtime/kerna_deltaprod.h`(`kerna_dp_*`)로 순수 C11 런타임 연산자로 승격했다(rank-1 적용 O(n_h d²), AVX-512/AVX2/스칼라 비트동일, n_h=1 == GDN/rank-1 델타 규칙, A4 3-순환 표현력 검증, arena Δ 0). CFDN 벡터메모리 하이브리드와 ROLM 동적 게이트(REJECT)·MoE 프루닝은 런타임에 넣지 않았다(정직 범위). 같은 릴리스에서 4T `N=1` RegLUT 행 분할 / `N≥4` lut_mm 토큰 분할을 고르는 두 세계 디스패치 `kerna_lut_mm_dispatch_pool`(`runtime/kerna_reglut.h`)도 정리했다.

---

## Part 1 — Sequence: DeltaProduct (rank-n_h Householder) vs GDN2 / CFDN / BTc-SSM

### 1.1 과제 (모두 query-at-end 분류 + 학습 길이 외삽)

| 과제 | 입력 | 타깃 | 학습 | 평가 (ID / OOD 2× / OOD 4×) | chance |
|---|---|---|---|---|---|
| `a4` — 상태 추적 | 3-순환 생성토큰 4종 + 항등토큰, 끝에 Q | 누적 A4 원소 (12클래스) | L∈[2,16] (가변, pad) | L=8,16 / **32** / **64** | 1/12 = 8.3% |
| `parity` — 패리티 추적 | flip/noop 토큰, 끝에 Q | 누적 XOR (2클래스) | L∈[2,16] | L=8,16 / **32** / **64** | 50% |
| `recall` — 다중키 회상 | `[k1,v1,…,kN,vN,q]`, 키 16종 중복 없음, 값 8종 | q의 값 (8클래스) | N∈[2,4] (T≤9) | N=4 (T=9) / **8 (T=17)** / **16 (T=33)** | 1/8 = 12.5% |

- `a4`의 핵심: 생성 토큰은 3-순환(예: `(0→1→2→0)`)으로, 그 표현 행렬은 `rank(P−I)=2`다. 즉 **토큰당 전이가 원리적으로 rank-2**라서 rank-1 전이(`diag+rank1`)로는 정확한 군 표현을 만들 수 없다. `parity`는 부호 반전(β=2 반사)이 필요해 β∈(0,1) 양정치 전이로는 풀 수 없다. `recall`은 용량·간섭 과제(dh=16 → OOD 4× N=16은 용량 한계).

### 1.2 모델과 Arm (모든 arm이 **같은 투영 모듈**을 공유 — 차이는 상태 갱신 규칙뿐)

- 백본: 2층, d=32, heads=2 (dh=16), d_ff=64. 각 층: LN→(q,k,v,u₂: d×d, β₁,β₂: d×H, 채널별 감쇠 α: d×d)→상태 갱신→out proj→SwiGLU식 GELU FFN.
- 파라미터: **21,940** (GDN2/DP/BTc) · CFDN 계열 **21,952** (+12: 벡터 메모리 게이트 3×H×2층).
- 학습: AdamW lr 2e-3, wd 0.01, cosine+warmup, batch 48. `a4` 2000스텝 · `parity`/`recall` 1200스텝. 시드 0/1/2.

| arm | 상태 갱신 규칙 (clean-room) | 전이 rank |
|---|---|---|
| `gdn2_rank1` | Gated DeltaNet2형: 채널별 감쇠 `diag(α)` + rank-1 delta `S←diag(α)(I−βkkᵀ)S+βkvᵀ`, β=σ∈(0,1), o=Sᵀq | diag+rank1 |
| `cfdn_rank1` | R33/v1.34 CFDN: 벡터 메모리 `m←a⊙m+(1−a)v` **선행 갱신** → 잔차 `v_res=v−c⊙m`로 rank-1 delta, 읽기 `o=Sᵀq+mo⊙m` | diag+rank1 |
| `btc_ssm_0mul` | BTc-BitNet 클린룸: 키/값을 STE sign(±1)으로 이진화, 채널별 **다이아딕 감쇠** `1−2^−round(3+5σ)`(시프트-감산), 쓰기 β를 {0.25,0.5,0.75,1} 다이아딕 양자화(STE), 읽기 sign-add 누적 → **일반 곱셈 0** (역전파만 surrogate) · state int8 환산 | 곱셈 0 (다이아딕) |
| `deltaprod_nh2` | **DeltaProduct 원문 기준선**: 토큰당 집합적 반사 2회 `A=(I−2β₁u₁u₁ᵀ)(I−2β₂u₂u₂ᵀ)`, β=σ∈(0,1)→강도 2σ∈(0,2), `S←diag(α)AS+β₁u₁vᵀ`, u₁=k, u₂=별도 투영 | diag+rank2 |
| **`deltaprod_cfdn_hybrid`** | **원문 초월 후보**: DeltaProduct rank-2 전이 + **CFDN 벡터우선 잔차 쓰기**(`m←a m+(1−a)v`, `v_res=v−c m`), 읽기 `o=Sᵀq+mo m` | diag+rank2 + 벡터메모리 |

- 해석적 FLOPs/토큰(2×MAC): GDN2 49,792 · CFDN 50,304 · **BTc 41,472** (재귀 곱셈 0) · DP 53,888 · hybrid 54,400 (+0.95% vs DP). state 바이트(2층): fp32 행렬 4,096 B, BTc int8 **1,024 B (−75%)**.
- `matched-flops`: 모든 비교가 같은 백본·같은 파라미터이고, DP/hybrid의 전이 비용 차이(+7~9% vs rank-1, +0.95% hybrid vs DP)는 주장에 명시했다(자가의심 §5.1).

### 1.3 결과 (시드 0/1/2, 1024 쿼리/시드, mean±std [worst seed], %)

**A4 상태 추적 (chance 8.3%)**

| arm | L=8 (ID) | L=16 (ID) | L=32 (OOD 2×) | L=64 (OOD 4×) | FLOPs/토큰 | params |
|---|---|---|---|---|---|---|
| `gdn2_rank1` | 8.6±0.8 [8.0] | 9.0±0.5 [8.4] | 7.6±1.2 [6.4] | 7.9±0.3 [7.7] | 49,792 | 21,940 |
| `cfdn_rank1` | 8.9±0.7 [8.1] | 9.5±0.7 [8.9] | 8.6±1.3 [7.6] | 8.1±0.3 [7.9] | 50,304 | 21,952 |
| `btc_ssm_0mul` | 9.0±0.7 [8.4] | 8.9±0.8 [8.4] | 8.6±1.0 [7.5] | 9.1±1.0 [8.4] | **41,472** | 21,940 |
| **`deltaprod_nh2`** | **100.0±0.0** | **100.0±0.0** | **100.0±0.0** | **96.0±5.1 [90.0]** | 53,888 | 21,940 |
| `deltaprod_cfdn_hybrid` | 100.0±0.0 | 100.0±0.0 | 99.7±0.1 [99.6] | 85.5±5.8 [80.1] | 54,400 | 21,952 |

- rank-1 세 arm은 2000스텝 내내 **chance**에 머묾: β∈(0,1)·양의 감쇠로는 `diag(α)(I−βkkᵀ)`가 양반정치(고유값 ≥0)여서 3-순환(rank-2)·부호반전을 표현할 수 없다. DP는 강도 2σ∈(0,2)의 Householder 반사로 정확한 A4 표현을 학습(학습 길이 16 → 2× OOD 32까지 100%, 4× 64는 감쇠 α=sigmoid<1 때문에 시드 평균 96.0% [90.0]).

**Parity 추적 (chance 50%)**

| arm | L=8 | L=16 | L=32 (OOD 2×) | L=64 (OOD 4×) |
|---|---|---|---|---|
| `gdn2_rank1` | 51.6±2.3 [49.3] | 50.9±1.9 [49.0] | 50.1±0.5 [49.7] | 49.3±1.3 [47.9] |
| `cfdn_rank1` | 68.0±12.8 [53.2] | 50.9±1.3 [49.7] | 49.7±0.7 [48.9] | 50.3±1.6 [49.3] |
| `btc_ssm_0mul` | 69.8±7.8 [60.9] | 51.8±0.8 [50.9] | 49.8±0.1 [49.7] | 49.0±0.9 [47.9] |
| **`deltaprod_nh2`** | **100.0±0.0** | **100.0±0.0** | **95.5±4.3 [91.4]** | **66.0±29.4 [48.5]** (시드별 .495/.485/1.000) |
| `deltaprod_cfdn_hybrid` | 100.0±0.0 | 100.0±0.0 | 95.7±6.9 [87.7] | 57.0±39.6 [18.7] (시드별 .187/.978/.547) |

**다중키 회상 (chance 12.5%)**

| arm | N=4 (ID, T=9) | N=8 (OOD 2×, T=17) | N=16 (OOD 4×, T=33) |
|---|---|---|---|
| `gdn2_rank1` | 54.0±26.8 [38.1] | 41.7±17.9 [30.2] | 27.0±9.1 [19.8] |
| `cfdn_rank1` | 61.7±22.6 [38.7] | 41.8±12.1 [29.6] | 29.0±3.4 [26.6] |
| `btc_ssm_0mul` | 40.4±2.2 [38.2] | 32.7±0.7 [32.3] | 24.9±3.2 [22.0] |
| `deltaprod_nh2` | 66.8±12.5 [59.2] | 43.2±11.8 [34.9] | 28.0±5.2 [24.3] |
| **`deltaprod_cfdn_hybrid`** | **79.4±19.4 [59.0]** | **52.7±19.3 [36.0]** | **34.0±8.6 [28.2]** |

- 시드별 recall N4 — hybrid `[0.590, 0.977, 0.815]` vs DP `[0.592, 0.813, 0.601]`: 시드0은 사실상 동률(0.590 vs 0.592, worst-seed 미세 역전 → crest-strict `REJECT_WORST_REGRESS`), 시드1·2에서 hybrid 우세.
- BTc는 A4·parity에서 chance이고 recall도 GDN2 아래(40.4 vs 54.0, `REJECT_NO_WIN`)이지만, **재귀 곱셈 0 · state int8 1,024 B(−75%) · FLOPs −16.7%**의 비용 Pareto점(정확도 주장 아님).

### 1.4 Part 1 판정

- **`deltaprod_nh2` (원문 기준선) vs rank-1·BTc**: **ADOPT** — A4 100/100/100/96.0 vs 7.6~9.1%, parity 2× 95.5 vs 49.7~50.1%, recall N4 66.8 vs 40.4~61.7. 파라미터 동일, FLOPs +8.2% vs GDN2 (주장에 명시).
- **`deltaprod_cfdn_hybrid` (원문 초월 후보)**: **CONDITIONAL ADOPT** — recall ID·OOD 2×·4× 모두 3시드 평균 우위(79.4 vs 66.8 · 52.7 vs 43.2 · 34.0 vs 28.0; 최악 시드 N8 36.0 vs 34.9, N16 28.2 vs 24.3). 대가는 A4 4× OOD **−10.4pt**(85.5 vs 96.0, worst 80.1 vs 90.0)·parity 4× **−9.0pt**(57.0 vs 66.0, worst 18.7 vs 48.5)·FLOPs +0.95%·params +12. 정직하게 손실 기록(`REJECT_NO_WIN` 4건).
- **BTc-SSM**: 정확도는 열세(`REJECT_NO_WIN`), 비용은 우위(`ADOPT` bytes/flops 2건) — 0곱셈 커널이 목표라면 이 정확도 trade-off를 감수해야 함.

---

## Part 2 — Memory: ROLM (Read Once Loop Many) vs 엔트로피/마진 동적 top-k

### 2.1 세계·모델 (클린룸 루프 트랜스포머)

- 세계: V=32 기호, 무작위 순열 π. 32개 사실 `s→π(s)`를 **L=16 KV 청크 × C=4토큰**(청크당 2쌍) = T=64 토큰 컨텍스트에 배치. 질의 = 시작 기호 + hop h∈{1..6}, 답 = πʰ(s) (32-way, chance 3.1%). h-hop은 h번의 순차 조회 → 루프 h회가 필요(1번 full loop로 시작, 나머지 선택 loop가 hop 2..6 수행).
- 모델: 공유 cross-attention 블록(d=64, heads=4, d_ff=128)을 **K=8 루프** 반복. h₀=E_sym[s]+E_hop[h], 루프마다 선택된 청크 KV에만 어텐션+FFN 잔차, 최종 LN→head(32-class).
- 라우터(파라미터 0, 학습 프리): 청크 요약 = 청크 K 벡터 평균 → 고정 랜덤 저차원 투영(d_r=8, head별) → `q·요약` 점수. 선택 loop 비용 = 요약 L개(d_r 차원 키) 읽기 + 선택 청크 토큰 KV 읽기.
- 학습: **항상 exact full attention**(모든 루프 전체 KV)으로 800스텝, batch 64, lr 2e-3 cosine. ROLM 선택은 **추론 전용(무학습·무보정)** — 같은 학습 모델을 그대로 씀. 모델 시드 0/1/2 + 보정용 시드 100(별도 학습·별도 질의).
- 트래픽(질의당 KV 값, fp16 바이트=2×값): `exact` 65,536 values = **131,072 B**; `rlom_static_top1` (r_full=round(3/32·K)=1 후 hop당 top-1) 18,944 = **37,888 B (−71.1%)**; `rlom_static_top2` 22,528 = **45,056 B (−65.6%)**.

### 2.2 Arm

| arm | 규칙 |
|---|---|
| `exact_all_loops` | 8루프 모두 전체 KV |
| `rolm_static_top1` | 루프1 full, 루프2..8 라우터 top-1 청크 고정 |
| `rolm_static_top2` | 루프1 full, 루프2..8 top-2 (참고 기준선) |
| **`rolm_entropy_dynamic_k`** | 후보: 매 선택 루프에서 원점수 라우터 분포 `softmax(r/τ_ent)`의 정규화 엔트로피 H → H≤τ₁ top-1, H≤τ₂ top-2, 그 외 full. `τ_ent, τ₁, τ₂`는 보정 시드 100에서 **static_top2 트래픽 상한(22,528)** 아래 최고 정확도로 선택: **τ_ent=0.2, τ₁=0.2, τ₂=0.95** |
| `rolm_margin_dynamic_k` | 절제: 라우터 top1−top2 마진 m → m≥m_hi top-1, m≥m_lo top-2, 그 외 top-4. 보정: m_hi=0.6, m_lo=0.0 |
| `rolm_random_dynamic_k` | 통제군: 후보와 같은 평균 top-1/top-2/full 비율(1.9%/98.1%/0.03%)을 신호 없이 무작위 배분 (트래픽 22,468.5 values) |

### 2.3 결과 (시드 0/1/2, 1024 질의/시드, mean±std [worst])

| arm | 정확도 | 정확도 보존율 | KV values/질의 | KV bytes(fp16)/질의 | 트래픽 절감 vs exact |
|---|---|---|---|---|---|
| `exact_all_loops` | 1.0000±0.0000 [1.0000] | 1.0000 | 65,536.0 | 131,072 | 0% |
| `rolm_static_top1` | 0.9837±0.0114 [0.9707] | 0.9837 | **18,944.0** | **37,888** | **−71.1%** |
| `rolm_static_top2` | 0.9974±0.0037 [0.9932] | 0.9974 | 22,528.0 | 45,056 | −65.6% |
| `rolm_entropy_dynamic_k` | 0.9967±0.0048 [0.9912] | 0.9967 | 22,515.5 | 45,031 | −65.6% |
| `rolm_margin_dynamic_k` | 0.9967±0.0048 [0.9912] | 0.9967 | 22,446.5 | 44,893 | −65.8% |
| `rolm_random_dynamic_k` | **0.9974±0.0037 [0.9932]** | 0.9974 | 22,468.5 | 44,937 | −65.7% |

- 시드별 `static_top1`: `[0.9707, 0.9922, 0.9883]`, `static_top2`: `[0.9932, 0.9990, 1.0000]`, `entropy_dynamic`: `[0.9912, 0.9990, 1.0000]`, `random`: `[0.9932, 0.9990, 1.0000]`.
- 보정 시드 100: static_top1 0.9795, static_top2 0.9971, 동적(선택 설정) 0.9971 @22,474.5 values. 트래픽을 static_top1 근처로 조이면(예: τ_ent=0.2, τ₁=0.8, τ₂=0.95 → 19,724.5 values, +4.1%) 보정 정확도 0.9814 vs static_top1 0.9795 → **+0.2pt**에 불과.
- 해석: 라우터 오차가 드물고(static_top1 1.6~2.9% 오차) top-2 비용이 top-1 대비 +19%로 저렴해 동적 전환의 여지가 작다. 보정 상한에서 동적은 **98.1%를 top-2로** 보내며 static_top2와 사실상 같은 정책으로 붕괴했고, 그 정확도는 static_top2(99.74%)와 무작위 통제군(99.74%)보다 오히려 미세하게 낮다 → **동일 트래픽에서 엔트로피/마진 신호의 순기여 0**.

### 2.4 Part 2 판정

- **ROLM 원문 기준선**: **ADOPT** — static top-1: −71.1% 트래픽에 98.37% [97.1] (전체 대비 −1.6pt), static top-2: −65.6%에 99.74% [99.3] (전체 대비 −0.26pt), 무학습·보정 0.
- **엔트로피/마진 동적 top-k (원문 초월 후보)**: **REJECT** (동일 트래픽) — static_top2 트래픽 상한에서 0.9967 [0.9912] vs static top-2 0.9974 [0.9932] (crest `REJECT_TIE_NOISE`), 무작위 통제군 0.9974 ≥ 후보(신호 무기여). static top-1 대비 +1.3pt는 **+18.7% 트래픽**을 지불한 결과(동일 트래픽 아님, `REJECT_NO_WIN` on traffic).

---

## Part 3 — 무재학습 도메인 특화 MoE 프루닝 (`2612.51082v1`)

### 3.1 세계·모델·프루닝

- 세계: 공유 토큰 알파벳 V=32, 4개 도메인이 서로 다른 결정론적 아핀 규칙 `next=(a_d·x+b_d) mod 32` — d0(타깃) `(1,1)` · d1 `(3,1)` · d2 `(5,7)` · d3 `(9,11)`. 위치 0에 도메인 마커 토큰(32..35)이 있어 어텐션이 규칙을 선택. seq_len=24. 사전학습 혼합비 **타깃 d0 10% · d1~d3 각 30%**.
- 모델: 2층 MoE 트랜스포머 LM (d=64, heads=4, **E=16 전문가 top-2**, 전문가 d_ff=32). 전문가 파라미터 134,144 / 전체 174,016. AdamW lr 2e-3 cosine, 800스텝, batch 64, 시드 0/1/2, 보정 데이터 시드 100.
- 프루닝(무재학습): 층당 16→8개(**50% 제거**, 라우터는 유지 전문가로 재정규화). 전문가 파라미터 67,072 유지(−50%, 전체 파라미터 −38.5%).
  - 보정 데이터(타깃 시드 100)에서 전문가별 통계: 사용빈도 `f_e` = 타깃 토큰의 평균 게이트 가중치, 기여 노름 `n_e` = 타깃에서 라우팅된 토큰의 (게이트 가중 × 전문가 출력 L2 노름) 평균, 도메인 특이성 `spec_e = (f_e / Σ_d f_{e,d}) / 0.10` (타깃 편중도; 1=혼합비와 동일, >1=타깃 특화).

| 기준 | 점수 (높을수록 유지) |
|---|---|
| `full_moe` | 프루닝 없음 (기준선) |
| `freq_prune_50` (원문) | `f_e` (타깃 사용빈도 하위 50% 제거) |
| **`freq_entropy_prune_50`** (후보) | **`f_e × spec_e × n_e`** |
| `freq_contrib_prune_50` (절제) | `f_e × n_e` (특이성 제거) |
| `ablation_prune_50` (참고) | 타깃 보정 데이터에서 전문가 단독 제거 시 정확도 하락 (32회 leave-one-out, 역시 무재학습) |
| `random_prune_50` (통제군) | 무작위 8개 유지 |

### 3.2 결과 (시드 0/1/2, 평가 512 시퀀스×4도메인, mean±std [worst])

| 기준 | 타깃 정확도 | 타깃 보존율 ↑ | 비타깃 OOD 정확도 | OOD 하락폭 ↓ | 유지 전문가 파라미터 |
|---|---|---|---|---|---|
| `full_moe` | 0.9597 [0.9596] | 1.0000±0.0000 | 0.9596 | 0.0000 | 134,144 |
| `freq_prune_50` (원문) | 0.8758 [0.8502] | 0.9126±0.0260 [0.8858] | **0.8414** [0.8097] | **0.1182** [0.1498] | 67,072 |
| **`freq_entropy_prune_50`** | **0.9048 [0.8785]** | **0.9428±0.0257 [0.9153]** | 0.8292 [0.8156] | 0.1304 [0.1440] | 67,072 |
| `freq_contrib_prune_50` | 0.8888 [0.8726] | 0.9261±0.0200 [0.9093] | 0.8371 [0.8212] | 0.1225 [0.1383] | 67,072 |
| `ablation_prune_50` | 0.9028 [0.8901] | 0.9406±0.0149 [0.9274] | 0.8405 [0.8066] | 0.1191 [0.1529] | 67,072 |
| `random_prune_50` | 0.7572 [0.6702] | 0.7890±0.0889 [0.6983] | 0.8674 [0.8319] | 0.0922 [0.1276] | 67,072 |

- 타깃 보존율 시드별 — 후보 `[0.947, 0.915, 0.966]` vs freq `[0.914, 0.886, 0.938]` → **3/3 시드 우위** (+3.3/+2.9/+2.8pt). OOD 하락폭 시드별 — 후보 `[0.107, 0.140, 0.144]` vs freq `[0.101, 0.104, 0.150]` → 평균 +1.2pt 악화(정직).
- 도메인별 (3시드 평균) — 후보 d0 0.9048 / d1 0.8252 / d2 0.8281 / d3 0.8342, freq d0 0.8758 / d1 0.8588 / d2 0.8368 / d3 0.8285: 후보는 타깃을 +2.9pt 지키는 대가로 d1을 −3.4pt 잃음(가중치가 타깃 특이적 전문가를 보존하고 범용/타도메인 전문가를 버림).

### 3.3 Part 3 판정

- **후보 vs 원문 빈도 프루닝**: **ADOPT on target** — 보존율 94.28% [91.5] vs 91.26% [88.6], 타깃 정확도 0.9048 vs 0.8758, 3/3 시드 우위. 동일 프루닝 연산·동일 파라미터(67,072).
- **정직한 비용**: 비타깃 OOD 0.8292 vs 0.8414 (**−1.2pt**), OOD 하락폭 0.1304 vs 0.1182 (+1.2pt) → `REJECT_NO_WIN` 2건.
- **절제·참고**: 특이성 항 제거(`freq_contrib`) 0.9261 → 특이성이 +1.7pt 기여. Leave-one-out ablation 0.9406과는 **+0.22pt 동률**(`REJECT_NO_WIN`, crest `REJECT_TIE_NOISE`) — "빈도만보다 낫고, ablation 랭킹과 같은 수준이며 더 싸다(1회 통계 vs 32회 평가)"로 정직하게 한정.
- **full 대비**: 타깃 정확도 −5.7pt를 전문가 파라미터 −50%(전체 −38.5%)로 산 것 (`REJECT_NO_WIN` vs full, `ADOPT` capacity). Part 3 종합: **CONDITIONAL ADOPT**.

---

## 4. kerna-harness v1.8.0 실행형 게이트

- `matched-flops` (`results/r56_gate_matched_flops.json`): **ALLOW** — claims 47 (win claims 28, block 0, warn 0), exit 0.
  - 모든 win 주장에 matched baseline·시드별 값·worst seed 포함; 손실/타이는 `REJECT_NO_WIN`/`REJECT_TIE_NO_WIN`으로 그대로 기록(예: hybrid vs DP A4 4×·parity 4×, P2 동적 vs static top-2, P3 OOD). 비용 주장(`state_bytes` 1,024 vs 4,096 B)은 `matched_bytes`, 파라미터/FLOPs/전문가 용량은 `matched_flops`/해석적 회계.
- `crest-strict` (`results/r56_gate_crest_strict.json`): 42 eval → **25 STRICT_IMPROVE · 16 REJECT_TIE_NOISE · 1 REJECT_WORST_REGRESS** (exit 1 — 일부 비승리는 의도된 정직 기록).
  - `REJECT_WORST_REGRESS`: `recall N4 hybrid vs DP` — 평균 +12.6pt지만 worst seed가 0.590 < 0.592로 미세 역전 → 자동 veto. 나머지 16건은 손실/동률(예: hybrid vs DP A4 L32/L64·parity L64, P2 동적 vs static top2·random, P3 OOD/ablation/full).
- `leakage-audit` (train vs eval, `results/r56_gate_leakage_p1.json`·`r56_gate_leakage_p2.json`): 둘 다 **CLEAN** (exact 0, near 0, leak ratio 0.0). Part1 train 900 / eval 240, Part2 train 200 / eval 200 — eval 샘플은 train과 exact·근접(trigram Jaccard ≥0.7) 중복을 제거해 구성(코드에 명시).
- 단위 테스트: `tests/test_core.py` **39/39 PASS**, 0.42s (`results/test_results_2027-01-02.json`).

---

## 5. 자가의심 감사 (self-doubt audit)

1. **Part 1 FLOPs 동일성의 한계**: 모든 arm이 같은 투영·파라미터(21,940 / CFDN계열 +12)를 쓰지만, 재귀 상태 갱신 자체는 DP/hybrid가 GDN2 대비 +7~9% FLOPs다. 이 추가 연산이 승리의 원인일 수 있는가? 반대 증거: rank-1 세 arm은 **2000스텝 내내 chance**였고(DP는 ~800–1500스텝에서 100% 도달), β∈(0,1)·양의 채널 감쇠는 양반정치 전이만 만들어 3-순환(rank-2)·부호반전을 원리적으로 표현 못 한다. 그러나 **계산량까지 맞춘 rank-1 대조군(예: 토큰당 rank-1 delta 2회 순차 적용 = DP의 특수한 경우)**은 돌리지 않았다 — 다음 라운드 과제.
2. **A4 생성토큰 선택**: 생성토큰을 3-순환으로 직접 두었다(치환 분해가 아님). 만약 토큰이 전치(transposition)라면 전치 자체는 반사 1회(β=2)로 표현되므로 β<1 rank-1과의 격차는 여전하리라 예상되나, 생성토큰 집합을 바꾸면 "rank-1 병목"의 정량적 난이도가 달라진다. 이 실험의 결론은 "이 생성토큰·이 차원(dh=16)·이 학습예산에서의 rank-1 vs rank-2"로 한정한다.
3. **Part 1 4× OOD 붕괴**: 학습 길이 16 → 2× (32)는 DP/hybrid 모두 95~100%지만 4× (64)에서는 α=sigmoid(감쇠)<1 때문에 DP도 패리티 시드별 0.495/0.485/1.000으로 흔들리고 A4도 90~99%로 내려간다. 즉 "길이 외삽" 주장은 2×에서만 견고하며, 4×는 시드 의존적이다. 하이브리드가 4×에서 DP보다 낮은 것은 벡터 메모리 항(`v−c·m`, `+mo·m`)이 예리한 순열 상태를 희석하는 것으로 해석되며, 정직하게 패배로 기록했다.
4. **하이브리드의 recall 우위와 최악 시드**: recall N4에서 하이브리드가 평균 +12.6pt 앞서도 시드0은 0.590 vs 0.592로 동률이고 worst-seed veto(crest `REJECT_WORST_REGRESS`)에 걸린다. 분산이 크다(0.590~0.977). "recall에서 하이브리드가 낫다"는 주장은 평균·OOD(N8/N16)에 근거하며, 단일 시드·ID 과제에서는 확실하지 않다.
5. **BTc-SSM 클린룸 근사**: 우리 BTc는 STE sign 이진 키/값 + 다이아딕 감쇠/쓰기 + sign-add 읽기의 파이썬/토치 근사다(원문은 순수 C99 0분기 커널). 정확도 수치는 이 근사에만 해당하고, 비용 수치(재귀 일반 곱셈 0, int8 state −75%, FLOPs −16.7%)는 구조에서 정확히 따른다. STE 학습은 역전파에서 실수 곱셈을 쓰므로 "학습 중에도 0곱셈" 주장은 아니다.
6. **Part 2 세계의 쉬움·라우터 품질**: 청크당 4토큰·16청크·저차원 라우터(d_r=8)에서도 static_top1 오차는 1.6~2.9%뿐이었고, top-2는 top-1 대비 +19% 트래픽에 불과해 동적 전환의 여지가 매우 작다. 보정이 98% top-2로 붕괴한 것은 이 구조의 결과다. 원문의 K=32·3 full·긴 컨텍스트(청크당 토큰 다수)에서는 동적 이득이 존재할 수 있으나 이 토이에서는 검증되지 않았다. 또한 우리가 추가한 `static_top2`는 원문에 없는 비교 기준인데, 후보를 여기서 이기지 못했다는 사실을 그대로 기록한다.
7. **Part 3 지표의 대리성**: 특이성 `spec_e` = 타깃 편중도/0.10, 기여 노름 = 게이트×출력 L2 노름 평균은 대리 지표다. 더 강한(그러나 여전히 무재학습인) 기준인 leave-one-out ablation 랭킹이 94.06%로 후보(94.28%)와 사실상 동률이므로, 후보의 우위는 "빈도만보다 낫다(+3.0pt)"에 한정되고 "최적에 가깝다"는 주장은 아니다. 타깃 정확도가 0.9597(800스텝)로 포화 전이므로 더 오래 학습하면 절대 격차가 달라질 수 있다. OOD 하락폭 악화(+1.2pt)는 실재 비용이다.
8. **최악 시드 정리**: Part 1 — hybrid recall N4 0.590(시드0)·N8 0.360(시드0)·N16 0.282(시드0)·A4 L64 0.801(시드2)·parity L64 0.187(시드0); DP parity L64 0.485(시드1). Part 2 — 동적 0.9912(시드0), static top-1 0.9707(시드0), top-2 0.9932(시드0). Part 3 — 후보 보존율 0.9153(시드1), freq 0.8858(시드1). 모든 worst seed를 표와 게이트 입력에 그대로 넣었다.
9. **튜닝 분리·부정 방지**: 평가 시드 0/1/2는 어떤 임계값 선택에도 쓰지 않았다. Part 2의 임계값은 held-out 모델·질의 시드 100에서만 선택했고, 그 과정에서 6×8×7 엔트로피 격자 + 10×6 마진 격자를 공개(`r56_p2_calibration_2027-01-02.json`)했다. Part 1은 튜닝 없이 고정 스텝·고정 lr이며, 모든 승리·패배 주장(47 claim, 42 eval)을 빠짐없이 기록했다.

---

## 6. 한계와 다음 단계

- **Part 1**: (a) 계산량까지 맞춘 rank-1 대조군(2-step rank-1), (b) β∈(0,2) 반사 vs β∈(0,1) 수축 절제, (c) dh·모델 스케일 확대 및 S4(4-cycle 포함) 상태 추적, (d) 비선형 TTT 메모리와 결합. **R57 순수 C11 후보**: `kerna_deltaprod.h`(Householder 2σ∈(0,2) + CFDN 벡터우선 잔차)와 `kerna_btc_ssm.h`(다이아딕 shift-add, STE 없이 추론 0곱셈) — 하이브리드는 "recall·단거리에서만 ADOPT"이므로 C 커널은 두 규칙 모두 파라미터로 선택 가능하게 구현 권장.
- **Part 2**: K=32·r_full=3·청크당 토큰 확대·긴 컨텍스트에서 재검증; 라우터를 학습·정규화; static_top2 대비 우위를 보이려면 "per-loop 예산 할당"이 오류를 실제로 집중 포착해야 한다. 현 결과는 동적 게이트 **REJECT**로 남긴다.
- **Part 3**: 더 큰 모델·도메인·혼합비에서 재검증, 특이성/기여 정의 민감도, leave-one-out 대비 비용 이점(1회 통계 vs 32회 평가) 정량화, 실제 LM-MoE(전문가 수십~수백)로 스케일업.

## 7. 재현

```bash
cd <당시 라운드 전용 작업 폴더>
./run_r56.sh     # Part1(≈10분, 3워커) → Part2(≈1.5분) → Part3(≈1.5분) → summary → gates → tests (로컬 CPU, ₩0)
```
개별: `python3 part1.py --workers 3` (재개 지원: 완료된 `results/runs/p1_*.json`은 건너뜀), `python3 part2_rolm.py`, `python3 part3_moe.py --steps 800`, `python3 build_summary.py`, `python3 tests/test_core.py`. 게이트는 `kerna-harness`에서 `python3 -m kerna_harness matched-flops|crest-strict|leakage-audit ... --json --out ...`.

## 8. 산출물

- `results/R56_2027-01-02.md` (본 보고서)
- `results/r56_part1_agg_2027-01-02.json` (3과제×5arm×4길이/n, seeds), `results/r56_part2_agg_2027-01-02.json`, `results/r56_p2_calibration_2027-01-02.json`, `results/r56_part3_agg_2027-01-02.json`
- `results/r56_summary_2027-01-02.json` (47 claims), `results/r56_crest_evals_2027-01-02.json` (42 evals)
- `results/r56_gate_matched_flops.json` (ALLOW), `results/r56_gate_crest_strict.json` (25/16/1), `results/r56_gate_leakage_p1.json` (CLEAN), `results/r56_gate_leakage_p2.json` (CLEAN)
- `results/test_results_2027-01-02.json` (39/39 PASS)
- `results/data/p1_train_samples.jsonl`, `p1_eval_samples.jsonl`, `p2_train_samples.jsonl`, `p2_eval_samples.jsonl` (leakage-audit 입력)
- `results/runs/p1_*` (45 run), `p2_train_s{0,1,2,100}.json`, `p3_full_seed{0,1,2}.json`; `results/ckpt/` 로컬 전용 체크포인트(`p1_*.pt`, `p2_loop_s*.pt`, `p3_moe_s*.pt`) — 외부 게시 0
- 코드: `common.py`, `seq_layers.py`, `part1.py`, `rolm_model.py`, `part2_rolm.py`, `part3_moe.py`, `build_summary.py`, `tests/test_core.py`, `pilots/pilot_p1.py`, `pilot_p2*.py`, `pilot_p3`(내장 `--pilot`), `run_r56.sh`, `README.md`

## 9. 최종 판정 요약

| 항목 | 판정 | 핵심 근거 |
|---|---|---|
| Part 1 `deltaprod_nh2` (원문) | **ADOPT** | A4 100/100/100/96.0 vs rank-1 chance 7.6~9.1; 패리티 2× 95.5 vs 50.1; recall N4 66.8 vs 54.0(GDN2); +8.2% FLOPs |
| Part 1 `deltaprod_cfdn_hybrid` (후보) | **CONDITIONAL ADOPT** | recall 79.4/52.7/34.0 vs DP 66.8/43.2/28.0 (N4 worst 시드 veto); A4·parity 4× OOD 패배(−10.4/−9.0pt); +0.95% FLOPs, +12 params |
| Part 1 `btc_ssm_0mul` | **비용 ADOPT / 정확도 REJECT** | 0곱셈 재귀, int8 state −75%, FLOPs −16.7%; A4·parity chance, recall 40.4 < 54.0 |
| Part 2 `rolm_static_top1/top2` (원문) | **ADOPT** | −71.1% 트래픽에 98.37%[97.1]; top-2 −65.6%에 99.74%[99.3] (exact 100%) |
| Part 2 `rolm_entropy_dynamic_k` (후보) | **REJECT** | static_top2 상한 보정 → 99.67%[99.1] vs 99.74%[99.3], 무작위 통제군 99.74% ≥ 후보; static_top1 대비 +1.3pt는 +18.7% 트래픽 |
| Part 3 `freq_entropy_prune_50` (후보) | **CONDITIONAL ADOPT** | 타깃 보존 94.28%[91.5] vs freq 91.26%[88.6] (3/3 시드), ablation 94.06%와 동률; OOD 하락 +1.2pt 악화; 전문가 −50% |
| 게이트 | matched-flops **ALLOW** (47 claims/28 win/0 block) · crest-strict **25 STRICT / 16 TIE / 1 WORST_REGRESS** · leakage **CLEAN×2** | 정직 판정 |
| 비용/위생 | ₩0 로컬 CPU · 실행 시 네트워크 0 · 외부 리포 0 · PII 0 · 사설 지식베이스 0 · 체크포인트 로컬 전용 | — |
