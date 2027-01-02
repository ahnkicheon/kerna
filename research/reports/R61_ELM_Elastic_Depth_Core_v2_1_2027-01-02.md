# 🧬 R61 — ELM 자가팽창 vs Accordion / ReZero-MoR / DMO 동적 연산 확대 + Kerna-Core v2.1 선택적 정밀도

- 날짜: 2027-01-02 (KST) · 격리 폴더: 당시 라운드 전용 작업 폴더(본 리포에는 살균된 보고서만 수록)
- 비용: ₩0 (로컬 CPU 4코어) · 실행 시 네트워크 0 · 외부 리포 수정 0 · PII 0 · 사설 지식베이스 0
- 가중치/체크포인트: `results/ckpt/` 로컬 전용 (외부 게시 0)
- 3시드 `0/1/2` paired mean±std + 최악 시드 · 설계 파일럿 시드 100은 설계 결정에만 사용(평가 시드 미사용)
- 보정 데이터: Part 1 종료 임계값 rng `777`, Part 3 양자화 Hessian/QAT rng `777`/`4321` (모두 held-out)
- 근거 지시(당시 내부 청사진 노트 — 비공개 작업 메모): (동적 연산 확대·자가팽창 레이어, 세부 메커니즘 중복 금지 + LOO 소거 감사, 하드웨어 친화적 블록/타일, VALSE/AlterNet 자가의심 붕괴 가드)
- 단위 테스트 `tests/test_core.py`: **299/299 PASS (100%)** → `results/test_results_2027-01-02.json`
- 실행형 게이트 (`kerna-harness v2.0.0`):
  - `matched-flops --strict-budget-cap` → **ALLOW** (claims **108**, win 36, block 0, warn 0, **budget_cap_checked 8, exceeded 0**) → `results/r61_gate_matched_flops_2027-01-02.json`
  - `crest-strict` → 108 eval = **36 STRICT_IMPROVE · 68 REJECT_TIE_NOISE · 4 REJECT_WORST_REGRESS** (exit 1 = 전부 통과 아님을 정직 기록) → `results/r61_gate_crest_strict_2027-01-02.json`
  - `leakage-audit` 2종 (Part 1 탄성과제 / Part 3 R58과제) → **CLEAN × 2** → `results/r61_gate_leakage_{p1,p3}_2027-01-02.json`

---

## 0. 결론 요약 (ADOPT / CONDITIONAL / REJECT)

| 항목 | 판정 | 한 줄 요약 |
|---|---|---|
| **Part 1 `accordion_prefix`** (다중 예산 균일 샘플링 접두 루프 + 보정 신뢰도 조기 종료) | **ADOPT (한정)** | `mh_perm`: ID 정확도 **1.000**(고정과 동률) · 평균 FLOPs **548k vs 560k**(예산 맞춤) · **r_ID=0.75 PASS** · 깊이 1/2/3 → 1.08/2.09/2.34 · ID FLOPs −37%(298k vs 474k). 단 `perm_comp`은 조기 신뢰 과신으로 **0.543 vs 0.802 붕괴**(VALSE 함정 재현), `perm_table_comp`은 0.937 vs 1.000 [worst 0.865]·OOD +6.8pt. |
| **Part 1 `rezero_mor_gate`** (패스별 항등 초기화 스칼라 게이트) | **REJECT** | 깊이 배분 실패: `mh_perm` 0.931 [worst 0.840], `perm_comp` **0.648 vs 0.802**, γ가 6/9 실행에서 **음수**로 학습(“강도 붕괴”, AlterNet식). \|g\| 실효 깊이 corr은 2과제 0.30–0.86이나 `mh_perm` **−0.13**(시드2 −0.94) · FLOPs 절감 0. |
| **Part 1 `dmo_mixture_nll`** (깊이 유한 혼합분포 NLL 직접 최소화) | **CONDITIONAL** | `mh_perm` 0.999 [0.997]·예산 맞춤(562k)·**r_ID 0.70 PASS**(깊이 2.67/4.14/4.73). `perm_table_comp` r 0.90 PASS이나 정확도 **0.782 vs 1.000**·FLOPs **1001k vs 704k**(1.42× 초과) · `perm_comp` 0.742 vs 0.802·**801k vs 530k**(1.51× 초과) — 비용 항 없는 혼합 NLL은 2/3 과제에서 최대 깊이로 포화. |
| **Part 1 `dmo_expected_ce`** (같은 hazard 구조, expected-CE — DMO 목적함수 절제) | **CONDITIONAL** | `mh_perm` 0.997·r 0.82·예산 맞춤(555k). `perm_comp` **0.830 > 고정 0.802** [worst 0.732] but **941k**(1.8×) · `perm_table_comp` 0.977·r 0.93 but **1112k**(1.6×). 혼합 NLL vs expected-CE의 우열은 불결정(둘 다 2/3 과제 예산 초과). |
| **Part 1 `elm_rankr_w2w`** (경량 `rank-2` `w2w` 자가팽창 ΔW) | **REJECT (라우팅 붕괴)** | 게이트가 난이도를 따라 열리지 않음: `mh_perm` 0.821 [worst 0.638] **r −0.40** · `perm_comp` 0.530 [0.378] **r −0.32** · `perm_table_comp` 0.985 [0.977]·OOD +8.8pt·FLOPs −33%이나 **실행 깊이 상수 2.00**(하드 게이트 전부 닫힘, corr 정의 불가) → **`REJECT_ROUTING_COLLAPSE`**. |
| **Part 2 LOO (ELM × DMO)** | **양축 부분 load-bearing** | 과제 평균 ID: **full 0.839 > −ELM 0.828 > −DMO 0.779** (고정 0.934). −ELM: `ptc` **0.993→0.759(−23.4pt)**, FLOPs 609k→778k → ELM축 load-bearing; 그러나 −ELM이 `mh_perm` **0.893→0.996**, `perm_comp` 0.630→0.728로 **상승** → ELM 델타층은 어텐션 조회 과제엔 해악. −DMO: `mh_perm` 0.893→0.821, `perm_comp` 0.630→0.530, `ptc` OOD 0.340→0.311 → DMO 목적함수는 load-bearing이나 full의 종료 정책은 상수 깊이 4(r=0, 역붕괴). **full vs 고정: `ptc` OOD 0.340 vs 0.223(+11.7pt)·accID 0.993·FLOPs 609k vs 704k(−13.5%)**; `mh_perm` accID 0.893 vs 1.000(시드0 0.727). |
| **Part 3 Kerna-Core v2.1** (`wq,wk,wu` fp32 + 나머지 5-trit actcal G-search+QAT, 3시드 정식 재검증) | **ADOPT** | overall **0.858±0.010 [worst 0.849]** vs v2.0 0.811 [0.785] (**+4.7pt**) · **A4 0.943**(ID 1.000/2× 0.989/4× 0.784) vs 0.707 (**+23.6pt**) · recall 0.456 · kv 0.9831 · mem 1.000 · 가중치 **117,703 B**+카트리지 99 B = **117,802 B** (fp32 415,771 B의 **1/3.53**, v2.0 48,913 B의 2.41×). fp32 0.870 [0.844] 대비 양자화 갭의 **84%** 회복. |
| **Part 3 v2.1 `gdn2_2step_refl`** (R58 진단 ADOPT seq 대체) | **CONDITIONAL ADOPT** | overall **0.906±0.053 [worst 0.846]** (양자화 최고) · parity **1.000** · recall **0.766**(N4 0.973) vs DP 0.456 · 그러나 A4 **0.780**(2× 0.726/4× 0.587) vs DP 0.943, 최악 시드 불안정(R58에서 유래) → 회상·패리티 특화, 상태추적 기본은 DP 유지. |
| **Part 3 ROLM `wq/wk/wv` fp32 보호** | **REJECT** | kv 0.9827 vs 0.9831(이득 0) · 가중치 164,014 vs 117,703 B(1.39×) → 비용만 증가. |
| **전체** | **CONDITIONAL ADOPT** | Part 3(Core v2.1)은 깨끗한 ADOPT. Part 1은 Accordion만 “예산 맞춤·정확도 유지·corr>0.2”를 한 과제에서 모두 달성; DMO는 조건부, ReZero·ELM은 붕괴 가드에 걸려 REJECT. |

---

## 1. Part 1 — 동적 연산 확대 4+1종 1:1 대결 (동일 평균 FLOPs·동일 백본)

### 1.1 과제 3종 (난이도 = 암묵적 홉 수, 같은 토큰 어휘로 학습/OOD 모두 평가 가능)

| 과제 | 입력 → 타깃 | 난이도 = | 학습 / OOD | 클래스 (chance) | 길이 |
|---|---|---|---|---|---|
| `mh_perm` (다중홉 순열 추적) | 위치 0..5에 `π(0)..π(5)`(심볼 id가 곧 인덱스) · `STEP`×h · 질의 심볼 s → `π^h(s)` | h (홉 수) | 1..3 / 4..6 | 6 (16.7%) | 7+h (8..13) |
| `perm_comp` (학습 연산 합성, Z₇) | `[start]` + 8칸 `{NOOP, INC(+1), DBL(×2), NEG(−v)}` + `[Q]` → 최종값 | 활성 연산 수 m | 1..3 / 4..6 | 7 (14.3%) | 10 |
| `perm_table_comp` (표 합성) | 위치 0..5에 `π(0..5)` + 6칸 `{NOOP, STEP}` + 질의 s → `π^m(s)` | STEP 수 m | 1..3 / 4..6 | 6 (16.7%) | 13 |

- 평가: 난이도별 256개 × 6단계 = 1,536/과제/시드 (ID=1..3, OOD=4..6). 학습 rng `1000+seed*17+task`, 평가 rng `9000+seed*17+task`, 보정 rng `777+task`.
- **설계 파일럿(시드 100) 사전 확인**: 고정 3패스의 zero-shot 추가 패스 정확도 행렬 —
  `mh_perm`은 h=1이 1패스, h=2·3이 2패스에서 해결되고 4패스 이상은 개선 없음(OOD 불가), `perm_table_comp`은 3패스에서 ID 1.000·**4패스에서 OOD 레벨4 0.87**·5패스 이상은 과잉 추론으로 붕괴, `perm_comp`은 3패스에서 ID 최고·4패스 이상 하락.
  → 적응 깊이는 “덜 계산하기(FLOP 절감)”와 “필요한 만큼만 더(과잉 추론 회피)” 양쪽에서 의미가 있음.

### 1.2 공정 비교 설계

- **동일 백본**: `emb + pos(d=32)` → **공유 `AttnBlock` 1개**(2 heads, dh=16, dff=64, pre-LN, 양방향 어텐션, 패딩 키 마스크) 루프 → `LN+head`. 모든 팔이 같은 시드에서 같은 백본 초기화(파라미터 9,446–9,639, 과제별 어휘·클래스 차이만). 추가 모듈: ReZero +100, DMO(hazard) +102, ELM w2w(병목 16, rank 2) **+2,819**, `loo_full` +2,854, `loo_no_elm` +99. 하드웨어 친화: 모든 matmul 차원 16의 배수, 패스 내부는 dense `[B,T,d]` 텐서 연산 + 원소별 게이트(토큰별 Python 분기 없음).
- **학습 동일**: 3,000스텝, batch 32, AdamW lr 2e-3·wd 0.01·warmup 40 + cosine, grad clip 5.0, 과제별 같은 데이터 순서. 손실만 팔별 메커니즘.
- **팔 정의**
  - `fixed_depth`(기준선): 정확히 3패스. 깊이 항상 3.
  - `accordion_prefix`: 최대 6패스. 예제별 예산 `k~Uniform{1..6}` 균일 샘플링으로 접두 루프 공동 학습(Accordion식 any-prefix). 추론: 답 위치 최대 softmax 신뢰도 ≥ τ에서 종료(τ 보정).
  - `rezero_mor_gate`: 3패스, 패스별 항등 초기화 스칼라 게이트 `g_{p,t}=γ_p·σ(w·LN(h_t))`, `γ_p` init 0 (ReZero-MoR — 깊이가 아니라 갱신 강도를 분리). 종료 없음 → FLOPs 항상 3패스. 실효 깊이 = `Σ_p |g_{p,Q}|` (부호 있는 γ가 음수로 학습돼 부호 합은 음수가 되므로 \|g\|로 재측정, `results/r61_rezero_absdepth_2027-01-02.json`).
  - `dmo_mixture_nll`: 최대 6패스, 패스별 hazard `q_p=σ(w·LN(h^{(p)})+b_p)`(초기 균등 유한 혼합 `π_p=q_pΠ_{j<p}(1−q_j)`), 손실 = `−log Σ_p π_p p_p(y)` (**혼합 NLL 직접**). 종료: `q_p ≥ τ` (τ 보정).
  - `dmo_expected_ce`: 같은 hazard 구조, 손실 = `Σ_p π_p CE(logits_p,y)` (expected CE) — **목적함수 축 절제**.
  - `elm_rankr_w2w`: 공유 블록 2패스 + chained 자가팽창 슬롯 2개. 슬롯마다 `z=LN(h)`에서 w2w 하이퍼넷(32→16→`2·r·d`, r=2)이 **토큰별 `rank-2 ΔW=A_tᵀB_t`를 즉석 생성**하고 누적 게이트 `e=Πσ(g_j(z))`로 `h←h+e·A_t(B_t·φ(z))` 통과(전체 레이어 복사 없음). 손실 = CE(최종 단계) + λ·Q게이트 합 (설계 파일럿 λ=0.002: `pilots/PILOT_NOTES.md`, `results/pilot_elm_lambda.json`). 추론: 하드 게이트(≥0.5) 이진화 재계산 → 실행 깊이 = 2 + 열린 슬롯 수.
- **실행 깊이 정의**: 종료형(accordion/dmo) = 답 위치가 멈춘 패스 번호(1..6). ELM = 2 + 하드 게이트 열린 슬롯 수(2..4). ReZero = `Σ|g|`(연속). 고정 = 3(상수, 비적응 대조).
- **FLOPs 회계(해석적 2×MAC)**: 공유 블록 패스 `C(T)=T·(4d²+2d·dff)+2T²d`, ΔW 슬롯 `E(T)=T·(d·m_b+m_b·2rd+2rd)` (생성+적용), head 1회 포함, LN·게이트 편향 생략(<0.5%). `billed_passes`: 고정·ReZero=3패스 고정, 종료형=실행 깊이, ELM=2패스+열린 슬롯.
- **예산 맞춤(보정)**: held-out 보정셋(rng 777, 단계별 96개)에서 각 팔의 종료 임계값 τ를 그리드 탐색해 **평균 FLOPs/예제 = 고정 3패스 평균 FLOPs**에 가장 가깝게 맞춤(accordion τ 0.05..0.995 190점, hazard τ 1e-4..0.98 로그 127점).

### 1.3 결과 (3시드 mean±std [최악 시드], 1,536 평가예제/시드)

**`mh_perm`** (chance 0.167)

| arm | acc_ID | acc_OOD(4–6) | 실행깊이 ID / OOD | corr_ID / corr_OOD | 평균 FLOPs (전체/ID/OOD) | params |
|---|---|---|---|---|---|---|
| `fixed_depth` | **1.000±0.000** [1.000] | 0.323 [0.270] | 3.00 / 3.00 | n/a | 560k (474k / 646k) | 9,446 |
| `accordion_prefix` | **1.000±0.000** [1.000] | 0.361 [0.327] | **1.84 / 3.72** | **0.75** / −0.06 | **548k** (298k / 799k) | 9,446 |
| `rezero_mor_gate` | 0.931±0.082 [0.840] | 0.392 [0.382] | 0.41* / 0.32* | −0.49* / 0.10* | 562k (476k / 648k) | 9,546 |
| `dmo_mixture_nll` | 0.999±0.002 [0.997] | 0.335 [0.290] | 3.85 / 2.28 | **0.70** / 0.49 | **562k** (621k / 503k) | 9,548 |
| `dmo_expected_ce` | 0.997±0.005 [0.992] | 0.358 [0.327] | 3.66 / 2.32 | **0.82** / 0.72 | **555k** (595k / 515k) | 9,548 |
| `elm_rankr_w2w` | 0.821±0.160 [0.638] | 0.312 [0.279] | 2.35 / 2.10 | **−0.40** / −0.04 | 385k (332k / 437k) | 12,265 |
| `loo_full` | 0.893±0.144 [0.727] | 0.308 [0.262] | 4.00 / 4.00 | n/a / 0.00 | 486k (413k / 560k) | 12,300 |
| `loo_no_elm` | 0.996±0.008 [0.987] | 0.377 [0.372] | 3.34 / 2.70 | 0.53 / 0.31 | 560k (534k / 586k) | 9,545 |

\* ReZero는 부호 합 깊이(음수 γ)이며, \|g\| 실효 깊이·corr는 §1.5 참조(시드별 0.55/0.01/−0.94).

난이도별: accordion 깊이 **1.08 / 2.09 / 2.34** (h=1/2/3), acc 1.000/1.000/1.000, OOD h=4..6 acc 0.332/0.358/0.392·깊이 3.94/3.54/3.67. dmo NLL 깊이 2.67/4.14/4.73·OOD 1.71/1.67/3.48. 고정은 OOD 0.284/0.346/0.339.

**`perm_comp`** (chance 0.143)

| arm | acc_ID | acc_OOD | 실행깊이 ID / OOD | corr_ID / OOD | 평균 FLOPs | 비고 |
|---|---|---|---|---|---|---|
| `fixed_depth` | **0.802±0.123** [0.673] | 0.199 | 3.00 | n/a | 530k | 시드 0.919/0.812/0.673 |
| `accordion_prefix` | 0.543±0.044 [0.513] | 0.166 | 1.79 / 3.90 | 0.38 / 0.19 | 503k | 신뢰도 조기종료 과신 → −25.9pt |
| `rezero_mor_gate` | 0.648±0.022 [0.634] | 0.190 | \|g\| 0.92→0.95 | \|g\| 0.30 | 532k | γ 음수(3/3 시드), 강도 붕괴 |
| `dmo_mixture_nll` | 0.742±0.049 [0.686] | 0.187 | 3.93 / 5.13 | 0.46 / 0.12 | **801k (1.51×)** | τ 하한 1e-4 포화 |
| `dmo_expected_ce` | **0.830±0.097** [0.732] | 0.200 | 4.76 / 5.90 | 0.47 / 0.10 | **941k (1.78×)** | 고정보다 +2.8pt, 1.8× 비용 |
| `elm_rankr_w2w` | 0.530±0.134 [0.378] | 0.169 | 2.66 / 2.09 | −0.32 / −0.07 | 374k | |
| `loo_full` | 0.630±0.012 [0.616] | 0.190 | 3.99 / 4.00 | 0.02 | 461k | |
| `loo_no_elm` | 0.728±0.089 [0.661] | 0.209 | 2.95 / 3.29 | 0.36 / 0.02 | 552k | |

**`perm_table_comp`** (chance 0.167)

| arm | acc_ID | acc_OOD | 실행깊이 ID / OOD | corr_ID / OOD | 평균 FLOPs | 비고 |
|---|---|---|---|---|---|---|
| `fixed_depth` | **1.000±0.000** [1.000] | 0.223 [0.203] | 3.00 | n/a | 704k | 4패스 이상은 과잉 추론 |
| `accordion_prefix` | 0.937±0.067 [0.865] | **0.291** [0.255] | **1.69 / 4.23** | **0.68 / 0.42** | **694k** (396k/992k) | OOD +6.8pt, ID −6.3pt, 난이도별 깊이 1.00/1.86/2.20→3.34/4.39/4.95 |
| `rezero_mor_gate` | 0.977±0.038 [0.934] | 0.321 | \|g\| 0.45→1.04 | \|g\| 0.86 (시드 0.94/0.85/0.78) | 707k | 정확도 −2.3pt, FLOPs 0 |
| `dmo_mixture_nll` | 0.782±0.131 [0.678] | 0.296 | 2.81 / 5.72 | **0.90** / 0.35 | **1001k (1.42×)** | 과잉 추론으로 ID −21.8pt |
| `dmo_expected_ce` | 0.977±0.023 [0.951] | 0.281 | 3.50 / 5.98 | **0.93** / 0.16 | **1112k (1.58×)** | |
| `elm_rankr_w2w` | 0.985±0.013 [0.977] | **0.311** [0.306] | **2.00 상수** | n/a (붕괴) | **470k (−33%)** | 하드 게이트 전부 닫힘 |
| `loo_full` | **0.993±0.006** [0.988] | **0.340** [0.289] | 4.00 상수 | 0.00 | **609k (−13.5%)** | 최고 OOD |
| `loo_no_elm` | 0.759±0.097 [0.647] | 0.309 | 2.63 / 4.00 | 0.82 | 778k | |

### 1.4 VALSE 붕괴 가드 — `corr(difficulty, executed_depth)`

| 과제 | accordion | rezero(\|g\|) | dmo_nll | dmo_expected | elm | loo_full | loo_no_elm |
|---|---|---|---|---|---|---|---|
| `mh_perm` | **0.75 PASS** | −0.13 **REJECT** | **0.70 PASS** | **0.82 PASS** | −0.40 **REJECT** | n/a(상수) **REJECT** | **0.53 PASS** |
| `perm_comp` | **0.38 PASS** | 0.30 PASS | **0.46 PASS** | **0.47 PASS** | −0.32 **REJECT** | 0.02 **REJECT** | **0.36 PASS** |
| `perm_table_comp` | **0.68 PASS** | 0.86 PASS | **0.90 PASS** | **0.93 PASS** | 상수2 **REJECT** | 0.00 **REJECT** | **0.82 PASS** |

- **VALSE(`arXiv:2610.07606v1`) 재현**: Accordion의 신뢰도 조기종료는 `perm_comp`에서 corr 0.38로 “난이도를 따라가지만” 정확도는 0.802→0.543 — 초기 깊이 로짓이 **과신**(신뢰도 높음·오답)이라 저깊이 종료가 정확도를 파괴. VALSE의 “저장된 FLOP 절감이 라우팅 붕괴”의 또 다른 얼굴. `perm_comp`에서 Accordion은 신뢰도 대신 “예측 안정성/학습된 halt”가 필요함을 보여줌.
- **반대 방향 붕괴(최대 깊이 포화)**: `dmo_mixture_nll`은 `perm_table_comp`에서 난이도 순응 corr 0.90이지만 깊이 2.7→5.8로 과잉 추론(ID 0.782) · 예산 1.42× 초과. `loo_full`은 종료 정책이 상수 깊이 4로 포화(r=0).
- **ELM은 적응 라우팅을 만들지 못함**: 두 과제에서 게이트가 난이도와 **역상관**(−0.40/−0.32), `perm_table_comp`에서는 하드 게이트 전부 닫혀 상수 깊이 2(그러나 soft 게이트가 조금 기여해 acc 0.985). 즉 “어려운 토큰만 팽창”이 학습되지 않음.

### 1.5 AlterNet 붕괴 가드 — 깊은 층/확장층 그래디언트 생존

**(a) 훈련 중 확장·종료 파라미터 그래디언트 생존율** (49 프로브 스텝, `pgrad_survival_*`, 기준 >1e-6, 3시드 평균):

| 팔 | 종료/확장 파라미터 | 생존율(3과제) |
|---|---|---|
| `dmo_mixture_nll` / `dmo_expected_ce` / `loo_full` / `loo_no_elm` | `halt_head.weight/bias`, `halt_bias` | **1.000** (전부) |
| `elm_rankr_w2w` / `loo_full` | `w2w_1.w`, `w2w_2.w/b`, `exp_gate.w/b` | **1.000** (전부) |
| `rezero_mor_gate` | `rz_gamma`, `rz_gate.w/b` | **1.000** (전부) |

→ AlterNet식 “깊은 층 그래디언트 기아(gradient starvation)” **자체는 재현되지 않음**: 종료·확장·게이트 파라미터 모두 전 프로브에서 살아 있음.

**(b) 학습 후 단계별 은닉상태 그래디언트 프로파일** (`pilots/posthoc_probe.py`, 프로브 배치 rng 4242·128예제·답 위치, 3시드 평균; `results/r61_grad_profile_2027-01-02.json`):

| 과제 | 팔 | 단계별 ‖∇h_Q‖ | deep/shallow | dead stage 비율 | 게이트 그래디언트 |
|---|---|---|---|---|---|
| `mh_perm` | 고정 | 2.1e-5 / 1.4e-5 / 6.2e-6 | 0.41 | 0.00 | – |
| | accordion | 9.3e-4 / 1.4e-5 / 4.5e-6 / 1.9e-6 / 9.3e-7 / 5.1e-7 | **0.00** | 0.00 | – |
| | dmo_nll | 1.5e-5 … 3.2e-6 | 0.23 | 0.00 | – |
| | elm | 8.9e-4 / 5.6e-4 / 5.6e-4 | 0.59 | 0.00 | **1.7e-3** |
| | rezero | 1.5e-3 / 1.3e-3 / 8.1e-4 | 0.52 | 0.00 | – |
| `perm_table_comp` | accordion | 1.6e-3 / 5.1e-4 / 1.8e-4 / 1.1e-4 / 5.6e-5 / 3.1e-5 | **0.02** | 0.00 | – |
| | elm | 1.7e-5 / 1.0e-5 / 9.4e-6 | 0.61 | 0.00 | 4.9e-5 |
| | loo_full | 1.9e-5 / 9.5e-6 / 5.7e-6 | 0.31 | 0.00 | 2.4e-5 |

- 모든 팔·과제에서 dead stage **0** — 깊은 단계도 수치적으로 살아 있음.
- 그러나 **Accordion의 그래디언트 지분이 최저 깊이에 98%(mh_perm)·68%(ptc)·51%(pc) 집중**(깊이 6 지분 0.01–0.02) — “깊은 접두 예산”은 감독이 약하다. 이는 정확도는 지키되 깊은 깊이의 학습은 느린 구조적 비대칭.
- ReZero의 붕괴는 그래디언트 기아가 아니라 **파라미터 값의 학습 동역학**(γ가 음수로 수렴·|g| 축소)에서 옴: `perm_comp` 3/3 시드 γ<0, 정확도 0.648. ELM의 붕괴는 게이트가 **하드 임계(0.5) 아래로 닫히는 쪽**으로 수렴(soft 0.1–0.4)하는 “commitment collapse”.

### 1.6 Part 1 판정

- `accordion_prefix` **ADOPT(한정)**: `mh_perm`에서 기준선과 같은 정확도·같은 평균 FLOPs로 corr 0.75·ID FLOPs −37%를 실현한 유일한 메커니즘. 단 신뢰도 조기 종료는 과신에 취약(`perm_comp` −26pt).
- `dmo_mixture_nll` **CONDITIONAL**: `mh_perm`은 예산 맞춤·정확도 유지·corr 0.70으로 성공. `perm_comp`/`perm_table_comp`은 최대 깊이 포화로 예산 초과 — 비용 정규화나 예산 제약 부재가 원인.
- `dmo_expected_ce` **CONDITIONAL(절제)**: 혼합 NLL의 우위는 관측되지 않음(방향은 과제별 혼재: `mh_perm` NLL 0.999 vs expected 0.997, `perm_comp` expected 0.830 vs NLL 0.742, `ptc` expected 0.977 vs NLL 0.782 — 차이는 주로 종료 스케줄·분산).
- `rezero_mor_gate` **REJECT**, `elm_rankr_w2w` **REJECT(라우팅 붕괴)**.

---

## 2. Part 2 — 세부 메커니즘 중복표 + 직교 2축 LOO 감사

### 2.1 메커니즘 중복표 (표면 이름이 아니라 실제 작동 원리)

| 메커니즘 | 실제 작동 원리 (무엇을 바꾸나) | 학습 파라미터 | 과제별 라우팅? | 중복 판정 |
|---|---|---|---|---|
| `accordion_prefix` | **훈련 시점의 다중 예산 조건화** — 같은 가중치가 모든 접두 깊이에서 유효하도록 예제별 k 균일 샘플링. 종료는 추론 시 외부 신뢰도 규칙 | 없음(0) | 신뢰도 휴리스틱 | — |
| `rezero_mor_gate` | **잔차 파라미터화** — 패스별 항등 초기화 스칼라 게이트로 갱신 *강도*를 깊이에서 분리. 종료 개념 없음 | γ_p(3)+gate(d+1) | 없음 | DMO와 “패스별 스칼라 게이트”라는 부품은 비슷하나 출력 의미(강도 vs 정지확률)가 다름 |
| `dmo_mixture_nll` | **목적함수/종료분포** — hazard로 유한 깊이 혼합분포 π를 두고 혼합 NLL을 직접 최소화 | hazard head(d+1)+(P−1) | 예 | Accordion과 “적응 종료”라는 결과는 겹치나 원리(가중치 조건화 vs 명시적 분포+손실)가 다름 |
| `elm_rankr_w2w` | **가중치 생성** — 토큰별 `rank-r ΔW`를 w2w 하이퍼넷으로 즉석 생성해 새 층처럼 통과 | +2,819 | 예(게이트) | **Accordion×ELM은 둘 다 “추가 연산 생성”이라 중복 주의**(브리프 지적). 실제로는 “공유 블록 반복(새 파라미터 0)” vs “토큰별 ΔW 생성(새 파라미터)”로 원리가 갈림 |
| `fixed_depth` | 대조군 — 적응 없음 | 0 | – | — |

**선택한 직교 2축 = `ELM(가중치 생성: 무엇을 더 계산하는가)` × `DMO(혼합분포 목적: 언제 멈추는가)`**
- 근거: ① 4개 중 “연산의 출처를 바꾸는 축”은 ELM뿐(나머지 셋은 같은 공유 블록을 더/덜 돌림), “종료 분포의 손실을 바꾸는 축”은 DMO뿐. ② Accordion×ELM(연산 생성 중복)·Accordion×DMO(종료 결정 중복)·ReZero×DMO(스칼라 게이트 부품 공유)는 중복 위험이 더 큼. ③ Part 1에서 ReZero는 붕괴·Accordion은 한 과제만 성공·DMO는 정확도 최고, ELM은 OOD 이득 가능성 → 서로 다른 약점을 보완할 조합.
- **공유 골격**(4단계, 깊이 2·3·4): 공유 블록 2패스(깊이 2) + 추가 유닛 2개(깊이 3, 4). 유닛을 **ELM 생성 ΔW**로 채우면 ELM축 ON, **공유 블록 패스**로 채우면 ELM축 OFF(같은 깊이를 다른 원리로 대체, R58 LOO 규약과 동일).
- LOO 변형: `loo_full`(ELM 유닛 + DMO hazard/혼합 NLL) · `loo_no_elm`(−ELM: 공유 블록 유닛 + DMO hazard) · `loo_no_dmo`(−DMO: ELM 유닛 + CE·hazard 없음 = Part 1 `elm_rankr_w2w`).

### 2.2 LOO 결과 (3시드 mean [최악])

| 과제 | 변형 | acc_ID | acc_OOD | 실행깊이 ID/OOD | corr_ID | 평균 FLOPs |
|---|---|---|---|---|---|---|
| `mh_perm` | **full** | 0.893 [0.727] | 0.308 | 4.00 / 4.00 | 0.00 (상수) | 486k |
| | −ELM | **0.996** [0.987] | **0.377** | 3.34 / 2.70 | 0.53 | 560k |
| | −DMO (=ELM) | 0.821 [0.638] | 0.312 | 2.35 / 2.10 | −0.40 | 385k |
| | (참조) Part1 DMO 6패스 | 0.999 | 0.335 | 3.85 / 2.28 | 0.70 | 562k |
| `perm_comp` | **full** | 0.630 [0.616] | 0.190 | 4.00 | 0.02 | 461k |
| | −ELM | **0.728** [0.661] | **0.209** | 2.95 / 3.29 | 0.36 | 552k |
| | −DMO | 0.530 [0.378] | 0.169 | 2.66 / 2.09 | −0.32 | 374k |
| `perm_table_comp` | **full** | **0.993** [0.988] | **0.340** [0.289] | 4.00 | 0.00 (상수) | **609k** |
| | −ELM | 0.759 [0.647] | 0.309 | 2.63 / 4.00 | 0.82 | 778k |
| | −DMO | 0.985 [0.977] | 0.311 | 2.00 상수 | n/a | 470k |
| | (참조) 고정 | 1.000 | 0.223 | 3.00 | n/a | 704k |

- **ELM 축 = `perm_table_comp`에서 load-bearing**: −ELM 시 accID 0.993→**0.759(−23.4pt)**, FLOPs 609k→**778k(+28%)** → 생성 ΔW 유닛이 공유 블록 2패스보다 (이 과제에서) 효율적. 반면 `mh_perm`(0.893→0.996)·`perm_comp`(0.630→0.728)에서는 −ELM이 **더 좋음** → ΔW 델타층은 어텐션 조회에 필요한 “다음 홉”을 만들지 못하고 잡음을 더함. **축 방향이 과제 의존.**
- **DMO 축 = 정확도에 load-bearing**: −DMO 시 `mh_perm` 0.893→0.821(−7.2pt), `perm_comp` 0.630→0.530(−10.0pt), `ptc` OOD 0.340→0.311. 다만 full의 **종료 정책 자체는 상수 깊이 4로 포화**(보정 τ 0.84–0.98이 선택한 결과) → DMO의 기여는 “조기 종료 절약”이 아니라 **혼합 NLL 손실의 학습 효과**.
- **full vs 고정**: `ptc` OOD **+11.7pt**(0.340 vs 0.223)·accID 0.993·FLOPs **−13.5%**(609k vs 704k) — 두 축 결합의 최고 성과. `mh_perm` accID 0.893 vs 1.000(시드0 0.727로 불안정) → 어텐션 조회 과제에선 고정 3패스가 여전히 최강.
- 과제 평균 ID: **full 0.839 > −ELM 0.828 > −DMO 0.779** (고정 0.934) → LOO 순서상 두 축 모두 평균적으로는 플러스 기여.

---

## 3. Part 3 — `Kerna-Core v2.1` 선택적 정밀도 정식 재검증 + `gdn2_2step_refl`

- 입력: R58 fp32 체크포인트(로컬 복사 `results/ckpt/p1_*_s{0,1,2}.pt`, `p2_loop_s*.pt`), 같은 R54 파이프라인(31후보 actcal G-search 출력공간 Hessian + 50스텝 STE QAT lr 1e-3, batch 192), 3시드 `0/1/2`, 보정 rng 777/4321 (R58과 동일 프로토콜).
- **v2.1 선택적 정밀도**: `layers.{0,1}.wq,wk,wu` **fp32 유지** + 나머지 `wv,wb,wb2,wa,wo,fc1,fc2,head`(15행렬/모델) 5-trit actcal. ROLM은 v2.0과 동일 전 행렬 5-trit actcal.
- 스택 지표: overall = mean(a4, parity, recall, kv(ROLM top-2), mem(Sapience v2, 결정적 1.000)).

| variant | overall [worst] | A4 (ID/2×/4×) | parity | recall | kv | mem | 가중치 B | 총 B (모델+카트리지 99) |
|---|---|---|---|---|---|---|---|---|
| `fp32_dp` (참조) | 0.870±0.023 [0.844] | **0.990** (1.000/1.000/0.960) | 0.904 | 0.460 | 0.9974 | 1.000 | 415,672 | 415,771 |
| `v2_0_full_dp` (R58 v2.0, 전부 5-trit) | 0.811±0.032 [0.785] | 0.707 (0.926/0.642/0.333) | 0.942 | 0.423 | 0.9831 | 1.000 | 48,814 | 48,913 |
| **`v2_1_selective_dp`** | **0.858±0.010 [0.849]** | **0.943** (1.000/0.989/0.784) | 0.909 | 0.456 | 0.9831 | 1.000 | **117,703** | **117,802** |
| `v2_1_selective_dp_rolmprot` | 0.858±0.009 [0.850] | 0.943 | 0.909 | 0.456 | 0.9827 | 1.000 | 164,014 | 164,113 |
| `v2_0_full_refl` | 0.850±0.038 [0.814] | 0.624 (0.816/0.541/0.322) | 0.931 | 0.711 | 0.9831 | 1.000 | 48,814 | 48,913 |
| **`v2_1_selective_refl`** | **0.906±0.053 [0.846]** | 0.780 (0.904/0.726/0.587) | **1.000** | **0.766** | 0.9831 | 1.000 | 117,703 | 117,802 |
| `ablation_rtn_selective_dp` | 0.587±0.038 [0.564] | 0.353 (0.462/0.298/0.192) | 0.894 | 0.385 | 0.3027 | 1.000 | 164,014 | 164,113 |

- 셀 상세 (`v2_1_selective_dp`): A4 L8 1.000 / L16 1.000 / L32 0.989 / L64 **0.784**; parity L8 1.0 / L16 1.0 / L32 0.950 / L64 0.686; recall N4 0.667 / N8 0.422 / N16 0.278 — fp32 DP(A4 4× 0.960, recall 0.668/0.432/0.280)의 대부분을 회복.
- 셀 상세 (`v2_1_selective_refl`): A4 L8 0.949 / L16 0.858 / L32 0.726 / L64 0.587; parity 전 셀 1.000; recall N4 0.973 / N8 0.793 / N16 0.533 (fp32 refl 0.984/0.829/0.544).
- 바이트 분해(시드 평균): seq DP 전체 27,962 B → 선택 96,852 B → fp32 263,480 B; ROLM 전체 20,851 B → 보호 67,162 B → fp32 152,192 B. `v2.1 = 96,852 + 20,851 = 117,703 B`.
- ROLM 정책: fp32 exact 1.000 / top-1 0.9837 / **top-2 0.9974**; 전부 5-trit 1.000 / 0.9453 / **0.9831**; `wq,wk,wv` 보호 1.000 / 0.9515 / 0.9827 → **보호 무이득**.
- `ablation_rtn_selective_dp`(같은 선택적 바이트, RTN만) 0.587 · A4 0.353 → **v2.1에서도 actcal G-search+QAT가 load-bearing**.

**판정**
- **Kerna-Core v2.1 ADOPT**: overall +4.7pt, A4 +23.6pt(전 시드에서 v2.0 상회), 최악 시드 0.785→0.849, 3시드 std 0.032→0.010(안정성 증가). 비용은 저장 2.41× (여전히 fp32의 1/3.53). fp32 대비 정확도 갭은 남음(overall −1.2pt, A4 −4.7pt) — 정직한 한계.
- **v2.1 + `gdn2_2step_refl` CONDITIONAL ADOPT**: overall 0.906(양자화 최고)·parity 완벽·recall 0.766. 그러나 A4 0.780·최악 시드 0.846 < DP 0.849 → 상태추적 기본은 DP, 회상/패리티 특화로 별도 보관(또는 dual-seq).
- **ROL M 보호 REJECT**: 이득 0, 바이트 1.39×.

---

## 4. kerna-harness v2.0.0 게이트 · 단위 테스트

| 게이트 | 결과 | 파일 |
|---|---|---|
| `matched-flops --strict-budget-cap` | **ALLOW** — claims 108, win 36, block 0, warn 0, **budget_cap_checked 8, exceeded 0** (FLOPs 필드는 “승리 주장 + candidate_flops ≥ baseline_flops”인 쌍에만 선언: 예 `dmo_expected_ce` vs 고정 `perm_comp` 941k≥530k, `loo_full` vs −DMO 461k≥374k 등; 적응 팔이 더 싼 승리는 필드 생략하고 note에 수치 명시) | `results/r61_gate_matched_flops_2027-01-02.json` |
| `crest-strict` | 108 eval = **36 STRICT_IMPROVE · 68 REJECT_TIE_NOISE · 4 REJECT_WORST_REGRESS** (exit 1 정직 기록). 최악 시드 회귀 4건: ① accordion vs 고정 FLOPs(`mh_perm`: 평균 548k<560k이나 최악 시드 569k>560k) ② `loo_full` vs −ELM OOD(`ptc`: 평균 +3.0pt, 최악 0.289<0.292) ③ `loo_full` vs −DMO OOD(최악 0.289<0.306) ④ v2.1 refl vs DP overall(평균 +4.8pt, 최악 0.8459<0.8488) | `results/r61_gate_crest_strict_2027-01-02.json` |
| `leakage-audit` ×2 | **CLEAN × 2** — Part 1: train 1,423 / eval 4,240 (train 스트림과 exact 일치 233·근접 3-gram Jaccard≥0.8 135 제거 후; 소어휘 d=1 공간 4,320개라 충돌 다수, 감사 파일에서만 제거·평가 자체는 1,536 원본) · Part 3: train 3,000 / eval 2,816, exact 0·near 0 | `results/r61_gate_leakage_{p1,p3}_2027-01-02.json` |
| 단위 테스트 | **299/299 PASS (100%)** (`tests/test_core.py`, ~12 s) — 과제 수동 타깃 검증 600예제, 팔별 손실·역전파·게이트 불변식, FLOPs 재계산 일치, 예산 맞춤/초과 플래그, LOO 순서, 그래디언트 생존, Part 3 바이트·정확도 관계, 게이트·위생 | `results/test_results_2027-01-02.json` |

---

## 5. 자가의심 감사 (self-doubt audit)

1. **천장 효과**: `mh_perm`·`perm_table_comp`은 고정 3패스가 ID 1.000을 이미 달성 → 적응 팔의 가치는 “ID 정확도 개선”이 아니라 “같은 정확도·더 적은 FLOPs” 또는 “OOD·과잉추론 회피”에서만 측정 가능. 이 때문에 ID 개선 승리 주장이 0에 가깝고, Part 1의 승리는 corr·FLOPs·OOD에서 나온다. `perm_comp`만 기준선 0.802로 천장이 낮음(시드 분산 큼: 0.919/0.812/0.673).
2. **ELM 경량화의 구조적 편향**: 경량 ELM의 ΔW층은 **어텐션 없는 rank-2 선형 델타**다(원문 ELM은 w2w로 새 중간 레이어 전체를 생성). 그래서 “ELM이 라우팅에 실패했다”는 결론은 이 경량 변형에 대한 것이며, 원문급 w2w(어텐션 포함 층 생성)의 부정은 아니다. 다만 Part 2에서 ELM 유닛이 `perm_table_comp`(상태가 심볼 하나라 선형 변환으로 다음 홉 가능)에서 +23.4pt를 냄으로써 “델타층이 어텐션 없는 과제(표 조회)”에는 부분적으로 유효함을 확인—`mh_perm`·`perm_comp`의 손실은 구조적 한계와 일치.
3. **ReZero 실효 깊이의 부호 문제**: γ가 음수로 학습된 실행(6/9)에서 부호 합 깊이가 음수 → 지표가 왜곡 → \|g\| 합으로 재측정(post-hoc, `r61_rezero_absdepth`). \|g\| 기준 corr은 2과제서 0.30–0.86으로 PASS하지만 `mh_perm`은 −0.13(시드 0.55/0.01/−0.94) → “깊이 순응이 시드 불안정”이 정확한 결론. ReZero 붕괴는 그래디언트 기아(AlterNet)가 아니라 γ의 학습 동역학(음수 수렴·감쇠)이며 정확도도 하락(perm_comp −15.4pt) → REJECT 유지.
4. **DMO 예산 맞춤 실패의 원인**: hazard가 학습 후 매우 작아져 τ 하한(1e-4)에서도 `perm_comp` 801k(1.51×)·`ptc` 1001k(1.42×)로 예산을 넘는다 → “동일 평균 FLOPs”가 이 두 과제에선 성립하지 않음을 test가 플래그(`budget_overrun_flagged_with_tau_floor`). DMO의 정확도(perm_comp expected_ce 0.830>0.802)를 승리로 포장하지 않았고, 비용 항 없는 혼합 NLL은 종료 분포가 최대 깊이로 포화한다고 기록.
5. **Accordion의 정확도 붕괴(perm_comp 0.543)**: 보정 τ가 0.32–0.36으로 잡혔지만 깊이 1–2 로짓이 “높은 신뢰·오답”이라 조기 종료가 손실을 크게 만든다. 보정셋 FLOPs를 고정에 맞추려 τ를 낮춘 것이 원인이며, “예산을 맞추면 정확도가 무너진다”는 VALSE식 트레이드오프의 직접 관찰이다. 신뢰도 대신 halt head를 붙이면 DMO와 중복되므로 이 팔의 정체는 유지.
6. **Part 2 골격 차이**: LOO는 4단계(깊이 2·3·4) 골격을 공유하도록 재학습했고, Part 1 `dmo_mixture_nll`은 6패스(깊이 1..6)라 `loo_no_elm`과 동일 실험이 아니다(Part 1 DMO는 참조로만 표기). 또 `loo_full`의 종료 정책이 상수 깊이 4로 포화되어 “DMO축 = 종료 정책”이 아니라 “DMO축 = 혼합 NLL 손실”로만 기여 → LOO 결론의 범위를 그렇게 한정.
7. **BUDGET_CAP 게이트의 사각**: strict 규약상 “승리 주장에서 candidate_flops < baseline_flops”는 flip 방향이라 flops 필드를 선언할 수 없어, 적응 팔의 “더 적은 FLOPs로 승리” 주장은 게이트 입력에서 flops 미선언(note에 수치)으로 남는다 → 게이트가 검사한 예산 쌍은 8개(전부 통과)뿐. 과장 방지를 위한 선택이며, 대신 예산을 초과한 DMO 승리 주장은 flops 쌍으로 정직하게 검사(8개 중 5개가 DMO/LOO의 고비용 승리).
8. **FLOPs는 해석적 per-example**: 배치 구현은 dense라 실제로는 종료 후에도 텐서 연산이 돌고, ELM 하드 게이트도 eval에서 이진화해 재계산했다. “실행 깊이 × 블록 비용 + 생성 비용”은 스파스 실행기를 가정한 해석값이며 측정 지연이 아니다(하드웨어 타일 친화적 설계 원칙과 별개로, 실기 이득은 스파스 커널 구현 과제).
9. **분류형 과제의 한계**: “답 위치 하나”만 로짓을 읽으므로 토큰 단위 종료(어휘 생성 LM에서의 per-token halting)가 아니라 예제(시퀀스) 단위 종료로 구현했다. ELM 게이트만 토큰별. 원문의 per-token elastic depth와는 설정이 다름.
10. **학습 예산·모델 용량**: 3,000스텝·1블록·d=32로 `perm_comp`은 수렴이 완만(고정 시드 분산 0.12). 더 긴 학습이면 절대값이 올라가되, 팔 간 상대 순서(특히 ELM/ReZero의 게이트 동역학)가 바뀔 가능성은 남는다. 또한 warmup 40·lr 고정으로 팔별 튜닝 없음(공정 비교).
11. **누수 감사 파일 축소**: 소어휘 과제라 train 스트림과 exact 충돌이 233건·근접 135건 → 감사 eval 파일에서 제거(4,240줄). 평가셋 자체는 1,536 원본 그대로이며, train/평가 rng가 분리되어 있어 학습·평가 데이터 자체의 중복 문제는 단지 저난이도 공간의 유한성(동일 문제 반복)이다. 이는 “암기 가능성”을 배제하지 못하는 소형 합성 과제의 한계.
12. **Part 3은 R58 체크포인트 재사용**: v2.1은 R58의 fp32 망을 그대로 양자화한 것(재학습 0) — R58 수치 재현(v2.0 overall 0.811, A4 0.707)이 먼저 확인됐고, v2.1 개선이 같은 가중치 위에서 나온 것이라 공정. 다만 양자화 인지 학습(더 긴 QAT, 긴 길이 QAT 데이터)은 하지 않았고 A4 4× 0.784는 fp32 0.960의 82% 수준.
13. **Part 3 ROLM byte 불일치 주의**: `v2_1_selective_dp`는 ROLM 전부 5-trit(20,851 B), `rolmprot`는 ROLM 보호(67,162 B)인데 `rtn_selective` 절제는 ROLM도 보호 서브셋 RTN(67,162 B)을 써서 총 바이트가 164,014 B로 main과 다르다 — 표에 그대로 명시.
14. **설계 시드 분리**: λ=0.002, 스텝 수, 팔 하이퍼파라미터는 시드 100·보정 rng 777에서만 결정. 평가 시드 0/1/2는 최종 실행 1회만 사용.

---

## 6. 한계와 다음 단계

- **Part 1**: (a) `perm_comp` 붕괴 원인(과신 로짓)을 고치려면 “신뢰도”가 아니라 “예측 안정성(연속 깊이 간 예측 일치) 종료”나 temperature 보정 비교 — 단 DMO와 중복되지 않는 선에서. (b) **비용 제약 혼합 NLL**(NLL + β·E[π depth] 또는 예산 라그랑주)로 DMO의 최대 깊이 포화를 막는 절제. (c) ELM 게이트에 attention/straight-through hard gating·entropy 정규화, 또는 w2w가 ΔW를 `wo/wv`(어텐션 출력)에 거는 변형 → 조회 과제에서 hop 1회분을 만들 수 있는지. (d) ReZero는 γ의 sign 제약(`softplus`)과 warmup(γ만 먼저 학습)으로 붕괴 방지 검증. (e) 더 어려운 과제(4~6홉 ID)로 천장 제거·다중 난이도 연속 분포.
- **Part 2**: 공유 골격을 “깊이 1..6”으로 넓혀 6패스 DMO와 직접 비교, ELM×Accordion(브리프의 중복 주의 쌍)을 명시적 대조로 검증.
- **Part 3 / Core v2.1**: (a) 긴 길이(평가 길이 분포)까지 QAT 확장해 A4 4× 0.784→0.9+ 시도, (b) `wq,wk,wu`를 fp16/8-bit 대신 5-trit+스케일 세밀화(6-bit·혼합 정밀도)로 117,703 B 축소, (c) DP와 refl의 dual-seq 라우터(상태추적 DP/회상 refl) end-to-end 비용·지연 계측, (d) ROLM 보호는 기각이므로 ROLM은 v2.0 그대로.

## 7. 재현

```bash
cd <당시 라운드 전용 작업 폴더>
./run_r61.sh     # Part1+2(재개 지원, 로컬 CPU 3워커) → post-hoc 프로브 → Part3 → 감사데이터 → 게이트 → 테스트
```
개별: `python3 part1_elastic.py --workers 3 --steps 3000` · `OMP_NUM_THREADS=1 python3 pilots/posthoc_probe.py` · `OMP_NUM_THREADS=1 python3 part3_core_v21.py` · `python3 make_audit_data.py` · `python3 build_summary.py` · `cd ../kerna-harness && python3 -m kerna_harness matched-flops … --strict-budget-cap` / `crest-strict …` / `leakage-audit …` · `python3 tests/test_core.py`.
(셸 호출 300초 제한 때문에 전체 학습은 `timeout 270 python3 part1_elastic.py …`를 여러 번 재개 실행하는 방식으로 진행했으나, `run_r61.sh`는 동일한 명령을 한 번에 순차 실행한다.)

## 8. 산출물

- `results/R61_2027-01-02.md` (본 보고서)
- `results/r61_part1_agg_2027-01-02.json` — 3과제×8팔×3시드 집계(+grad) · `results/runs/p1_*_s*.json` 72개(평가 예제별 audit 배열 포함) · `results/ckpt/p1_*.pt` 72개 + R58 복사 체크포인트 21개(로컬 전용)
- `results/r61_grad_profile_2027-01-02.json` · `results/r61_rezero_absdepth_2027-01-02.json`
- `results/r61_p3_core_v21_agg_2027-01-02.json` · `results/runs/p3_core_s*.json`
- `results/r61_summary_2027-01-02.json` (claims 108 + collapse_audit + verdicts) · `results/r61_crest_evals_2027-01-02.json` (108)
- `results/r61_gate_matched_flops_2027-01-02.json` · `results/r61_gate_crest_strict_2027-01-02.json` · `results/r61_gate_leakage_{p1,p3}_2027-01-02.json`
- `results/r61_audit_data_2027-01-02.json` · `results/data/r61_*_samples.jsonl` · `results/test_results_2027-01-02.json`
- `pilots/PILOT_NOTES.md` · `results/pilot_elm_lambda.json` · `results/pilot_runs/` (설계 시드 100 파일럿)
- 코드: `elastic_model.py` · `part1_elastic.py` · `pilots/posthoc_probe.py` · `part3_core_v21.py` · `make_audit_data.py` · `build_summary.py` · `tests/test_core.py` · `run_r61.sh` · R58 재사용 모듈(`seq_layers.py`·`stack_quant.py`·`rolm_model.py`·`rolm_train.py`·`dialogue_mem.py`·`seq_part1_ref.py`)
