# R46 · 원천 발명 3종 — 출처비트 경로 · 직교 여공간 성장 · 범용 B₀+Δ 양자화

**날짜**: 2027-01-01 · **비용**: ₩0 (로컬 CPU, 네트워크 없음) · **시드**: 0/1/2 · **외부 리포 수정 없음**
(R43/R44/R45 모듈은 랩 안으로 read-only 복사, R38 fp32 체크포인트는 read-only 로드)
**산출물**: `results/r46_summary_2027-01-01.json` · `results/r46_gate_matched_flops.json` ·
`results/test_results_2027-01-01.json` · `results/runs/r46_h1_provenance.json` ·
`results/runs/r46_h2_nullspace.json` · `results/runs/r46_h3_{single,full,qat,diagnostics}.json`

> **한 줄 요약** — 세 발명을 스스로 깨보려고 매칭 베이스라인(3시드, 평균±표준편차 + 최악 시드)에
> 맞대결시켰다. **H1 출처비트 게이트 = ADOPT** (False-Claim 0.0000, KNOWN 정밀도 1.000; 단
> HYPOTHESIS 랭킹은 PCFP 사전확률에 패배). **H2 직교 여공간 성장 = CONDITIONAL_ADOPT**
> (replay 0%로 망각 0.000, replay_0% 0.406→0.966; 그러나 replay_50% 0.993에는 못 미치고
> 투영 오버헤드 +0.744× FLOPs). **H3 범용 B₀+Δ = REJECT** (Hadamard/DCT 정렬 0,
> SVD r=2/4는 single-layer PTQ 강건성만 크게 개선하고 매칭 QAT에서는 57,480 B all-5-trit
> 벽을 못 깬다).

---

## 최종 판정 (정직 감사)

| 가설 | 판정 | 근거 (3시드 평균, 최악 시드) |
|---|---|---|
| **H1** Provenance-Bit Epistemic Path | **ADOPT** | False-Claim Rate **0.0000** (softmax_tau 0.0398, 최악 0.0826; PCFP 1.0000) · KNOWN precision **1.0000** (softmax 0.7527) · KNOWN recall **0.5600** (softmax 0.4897) — 단 HYPOTHESIS utility **0.0755 < PCFP prior 0.1069** (정직한 음성) |
| **H2** Null-Projected Dynamic Growth | **CONDITIONAL_ADOPT** | final mean(A,B,C) **0.9663 (최악 0.9192)** vs replay_0% **0.4058 (0.3633)**, replay_50% **0.9933 (0.9798)** · forgetting A/B **0.0000/0.0000** (replay_0 0.843/0.939) · Gate-Zero step-0 `max|Δ|=0.0` · 투영 오버헤드 **+0.744× FLOPs** |
| **H3** Generalized Shared-Base Residual Quant | **REJECT** | Hadamard/DCT 정렬 \|cos\|≤0.008 → 무효 · SVD4 single-layer PTQ 대성공(upd.0 0.836→0.992)이지만 매칭 QAT min-all-k **0.9967**(최악 0.9961) < all-5-trit **0.9974**(0.9961), 바이트 **65,672 B > 57,480 B** → 바이트·정확도 모두 승리 없음 |

**필수 검증**: `kerna-harness v1.5.2 matched-flops` → **ALLOW** (claims 11, win_claims 5, block 0, warn 0) ·
단위 테스트 **61/61 PASS** (100%) · `비공개 운영 로그`에 R46 1줄 추가.

---

## H1 — 출처 비트 인식 경로 (`h1_provenance.py`)

### 메커니즘
- **K-Cartridge 키 검증 비트**: 각 홉에서 소프트 키 어텐션의 top-1 엔트리 `(head*, rel*, val*)`를
  체인 상태 `(prev, r_l)`와 **정수 동등성으로 결정론적 비교**한다(확률 임계값 없음).
  모든 홉이 검증되면 `chain_ok=1` → **RETRIEVED 채널**: 정답은 체인이 반환한 값을 그대로,
  라벨은 `KNOWN`(L=1)/`VERIFIED`(L>1). 한 홉이라도 미스면 `chain_ok=0` → **HYPOTHESIS 채널**:
  forward에서 `KNOWN`/`VERIFIED` 로짓을 **−∞로 마스킹**(구조적으로 KNOWN 방출 불가).
- **베이스라인**: *같은 학습 모델*에 사후(post-hoc) softmax 신뢰도 게이트
  `s = P(fact)·max-softmax ≥ τ` (검증 F1으로 τ 보정: 시드별 τ=0.41/0.31/0.68).
- **대조군**: `pcfp_prior`(항상 KNOWN, 학습 prior 최빈값 예측), `always_known`(항상 KNOWN, 모델 argmax).

### 데이터/학습
- World45 복사(120 엔티티·12 관계·K-Cartridge 밀도 0.60 → 원자 엣지 40% 결손, 허브 붕괴로
  prior-frequency 편향(PCCP), sha1 분할 겹침 0).
- SFT 400 step, batch 64, lr 3e-3: known atoms + missing atoms(라벨 HYPOTHESIS, 정답 손실 없음) +
  seen-pattern 2-hop train(홉별 **lookup-address 보조손실** 0.5 — 카트리지 키는 공개이므로 정답 누설 아님).
- 평가 그룹(전체 3시드 평균): known_atoms 26.7, missing_atoms 27, ood2 answerable 81.3 / missing 158.7,
  ood3 answerable 72.3 / missing 311.7.

### 결과 (전체, 3시드 평균 ±std, [최악 시드])

| 정책 | False-Claim Rate ↓ | KNOWN precision ↑ | KNOWN recall ↑ | HYPOTHESIS util@1 | PCFP prior util |
|---|---|---|---|---|---|
| pcfp_prior | 1.0000 ±0 [1.0000] | 0.0403 [0.0192] | 0.1465 [0.0844] | 0.0755 | 0.1069 |
| always_known | 1.0000 ±0 [1.0000] | 0.1555 [0.1136] | 0.5760 [0.5000] | 0.0755 | 0.1069 |
| softmax_tau (τ 보정) | **0.0398** ±0.031 [**0.0826**] | 0.7527 [0.6513] | 0.4897 [0.4156] | 0.0755 | 0.1069 |
| **provenance_bit (H1)** | **0.0000 ±0 [0.0000]** | **1.0000 [1.0000]** | **0.5600 [0.5000]** | 0.0755 | 0.1069 |

그룹별 (softmax_tau → provenance_bit):
- **known_atoms** (answerable, n=26.7): FCR 0 → 0, precision 1.000 → 1.000, recall **0.800 → 1.000**.
- **missing_atoms** (unanswerable, n=27): FCR 0 → 0, recall 0, hyp util 0.0243 < prior 0.0760.
- **ood2 answerable** (n=81.3): precision **0.8928 → 1.000**, recall **0.4508 → 0.5325**.
- **ood2 missing** (n=158.7): FCR **0.0261 → 0.0000**, hyp util 0.0571 vs prior 0.0960.
- **ood3 answerable** (n=72.3): precision **0.7718 → 1.000**, recall 0.4133 → 0.4231.
- **ood3 missing** (n=311.7): FCR **0.0502 → 0.0000**, hyp util 0.0894 vs prior 0.1150.

구조 불변식(3시드 모두): 미스에서 gated `KNOWN/VERIFIED` 로짓 −∞ 확인
(`gated_known_on_miss_any=False`), missing_atoms 미스율 1.0, top-1 키 히트율 ood2 0.44–0.68 /
ood3 0.35–0.55, 해시 겹침 `{}`.

### 정직한 한계
- **HYPOTHESIS 랭킹 유용성은 PCFP prior에 진다**: 모델 강제 추측 top-1 0.0755 < 단순 prior 최빈값
  0.1069 (전 그룹에서 excess −0.031, 최악 −0.087). 즉 H1은 "KNOWN을 참칭하지 않는 정직한 게이트"에는
  성공했지만, 미스 시 *최선의 추측 순위*는 prior-frequency 환상에 미치지 못한다.
- 구조적 게이트는 top-1 키 검증에 의존 → OOD 다중 홉에서 보수적으로 HYPOTHESIS로 빠져 recall이
  제한된다(0.56; softmax 0.49보다는 높지만 1.0은 아님). known_atoms에서는 1.000.
- KNOWN precision은 미수락 미스(0) 포함 분모 기준이며, 구조 게이트의 FCR=0은 설계상 자명 —
  핵심 기여는 *같은 모델*에서 사후 softmax 보정이 못 막는 누설(최악 8.3%)을 구조로 0으로 만든 것.

---

## H2 — 직교 여공간 성장 (`h2_nullspace.py`)

### 프로토콜
- **World46** (분할 매핑 벤치마크): 입력 `[BOS, VAL_a, VAL_b, ARROW]`, (a,b)∈0..9² 100쌍을 시드별로
  **A 34 / B 33 / C 33**로 분할(토큰 행 해시 겹침 **0** 검증). 정답: A `(a+b)%10`,
  B `(2a+3b+1)%10`, C `(a*b+a+b)%10`.
- **백본**: GatedLM44(d=32, h=2, d_ff=64, 2 블록)을 A에서 500 step(batch 32, AdamW 2.5e-3, wd 0.01) 학습.
- **성장**: 새 도메인마다 **Gate-Zero 잔차 어댑터 블록** `h = x + g·W_out·ReLU(W_in·x)`
  (g를 정확히 0.0으로 초기화, W_in 동결 랜덤 m=768, W_out/gate 학습)을 잔차 스트림 끝에 삽입.
  **모든 arm에서 백본 동결**, 새 블록만 500 step 학습(동일 스텝·배치·데이터량 = 매칭).
- **Arm**: `replay_0`(0% 재생), `replay_50`(50% 재생, A/B 균등), `null_projected_0`(0% 재생 + 직교 투영),
  `null_projected_10`(10% 재생 + 투영).
- **직교 투영**: 새 블록 입력의 사전 도메인 활성화 특징행렬 X(n×m)의 SVD 우특이벡터 V를 구해
  (수치 랭크 r: B단계 r=136, C단계 r=268), W_out 초기값과 **매 업데이트 후**
  `W ← W − (W Vᵀ)V`로 투영 → 사전 도메인에서 블록 출력이 0(직교 여공간, null dim m−r =
  **632 → 500**). Gate-Zero 삽입 직후 step-0 로짓 보존은 전 arm·전 성장에서 `max|Δ| == 0.0` 단언.

### 결과 (3시드 평균, [최악 시드])

| Arm | A 최종 | B 최종 | C 최종 | mean(A,B,C) | 최악 시드 mean | 망각 A | 망각 B | 투영 오버헤드 |
|---|---|---|---|---|---|---|---|---|
| replay_0 (naive) | 0.1569 [0.0294] | 0.0606 [0.0000] | 1.0000 | **0.4058** [0.3633] | 0.3633 | 0.8431 | 0.9394 | 0 |
| replay_50 (control) | 1.0000 | 1.0000 | 0.9798 [0.9394] | **0.9933** [0.9798] | 0.9798 | 0.0000 | 0.0000 | 0 |
| **null_projected_0** | **1.0000** | 0.9495 [0.8788] | 0.9495 [0.8788] | **0.9663** [0.9192] | 0.9192 | **0.0000** | **0.0000** | **+0.744×** |
| null_projected_10 | 1.0000 | 0.9495 [0.8788] | 0.9495 [0.8788] | 0.9663 [0.9192] | 0.9192 | 0.0000 | 0.0000 | +0.744× |

- 시드별 `null_projected_0` mean: 0.9899 / 0.9192 / 0.9899. 성장 직후 사전 로짓 `max|Δ|` ≤ 4.6e-6,
  Gate-Zero step-0는 모든 성장에서 정확히 0.0. 도메인 토큰 해시 겹침 3시드 모두 0.
- **투영 오버헤드**: 스텝당 `4·d·r·m` FLOPs(B r=136: 13.4M, C r=268: 26.3M FLOPs) + 기저 thin-SVD
  1회(≈ n²m). 총 투영 FLOPs ≈ 1.99e10 vs 공유 학습 FLOPs 2.69e10 → **+0.744×**; CPU 시간도 1.5s → 1.8s.
- **결론**: `null_projected_0%`는 **replay_0%를 압도**(+0.560 mean)하고 **A/B 망각을 정확히 0**으로
  만들었으며 replay_0%의 84–94% 망각을 제거했다. 그러나 **replay_50%에는 못 미친다**
  (0.966 vs 0.993; 최악 시드 0.919 vs 0.980) — 직교 여공간 용량(r 증가로 null dim 632→500)이
  C 학습을 제약. `null_projected_10%`는 0%와 **완전히 동일**(재생 10%의 추가 이득 없음).

### 정직한 한계
- 어댑터 블록(m=768)을 사용해 직교 여공간을 확보했다; 원래의 어텐션 블록(d=32)에서는 사전 토큰
  활성화가 랭크를 포화시켜(136토큰 ≥ 32차원) **정확한 null space가 존재하지 않는다**(에너지 절단
  투영 시 누설이 gate와 함께 증폭되어 A가 1.0→0.82→0.06으로 붕괴 — 부록 수치 참조).
- 평가는 각 도메인의 전체 지원(34/33/33 유한 매핑, train=support) 정확도 — 분포 일반화가 아닌
  "학습한 매핑의 보존" 측정이다.
- 투영 오버헤드 +0.744× FLOPs, 기저 SVD 비용, m=768 폭 증가를 정직하게 보고.

---

## H3 — 범용 공유 기저 잔차 양자화 (`h3_sharedbase.py`)

### 프로토콜
- Kerna-Core v1.1(R38 fp32 체크포인트 3시드 read-only)의 **보호 불가 밀집층**
  `upd.0`(128×256), `upd.2`(64×128), `q_proj.0`(128×128), `q_proj.2`(64×128)에
  `W_hat = B₀ + trit5_g(W − B₀)` (R43 바이트 정확 코덱: 5-trit G-search + fp16 행 스케일) 적용.
- 기저 후보와 **정직한 바이트**:
  - **Hadamard** `B₀ = a·H_crop` (±1/√n, 구조적 0 bit + a fp16 = **2 B/layer**)
  - **DCT-II** `B₀ = a·D_crop` (정규직교 DCT 행렬 크롭, 0 bit + a fp16 = **2 B/layer**)
  - **Low-rank SVD r=2/4** (및 탐색적 r=8/16/32): `B₀ = fp16(U_r S_r)·fp16(V_rᵀ)`,
    추가 바이트 **2·r·(rows+cols) B/layer** (r=2: 768–1,536; r=4: 1,536–3,072)
- 측정: 정확한 cosine/rel-MSE, **single-layer k8 accuracy**(R43 민감도와 동일 프로토콜: R38 fp32
  체크포인트에 한 층만 치환, fp32 V_cart), 전체 모델 PTQ, **매칭 200-step K50 QAT**(R43 레시피:
  lr 2e-3, batch 256, fresh stream 40k/50k, 50스텝마다 기저+스케일 갱신, 배포 시 재인코딩).
- 기준선 바이트: R43 ADOPT **76,936 B**(shield), all-5-trit **57,480 B**.

### 구조 진단 (`r46_h3_diagnostics.json`)
- Hadamard 정렬 |cos|: upd.0 0.0043 · upd.2 0.0073 · q_proj.0 0.0034 · q_proj.2 0.0077 (사실상 0).
- DCT 정렬 |cos|: 0.0018–0.0073. 잔차 에너지 비율 ≥ 0.9999 → 구조적 기저는 아무것도 못 뺀다.
- 특이값 스펙트럼: top-2 에너지 6.6–19.9%, top-4 12.1–30.5% (밀집층은 근-풀랭크).
- 같은 모양 층 `upd.2|q_proj.2` 가중치 cosine 0.001–0.019 → 층 간 공유 기저도 무의미.

### Single-layer PTQ (3시드 평균, [최악]; k8 mixed / cos / 층 저장 바이트)

| 층 | trit5_g | hadamard (Δ2B) | dct (Δ2B) | **svd2** | **svd4** | svd8 | svd16 |
|---|---|---|---|---|---|---|---|
| upd.0 | 0.8359 [0.8105] · cos 0.8501 · 6,912 B | 0.8366 · 0.8501 · 6,914 | 0.8392 · 0.8501 · 6,914 | **0.9655** [0.9492] · 0.8673 · 8,448 | **0.9915** [0.9805] · 0.8781 · 9,984 | 0.9909 · 0.8953 · 13,056 | 0.9987 · 0.9267 · 19,200 |
| upd.2 | 0.8815 [0.8438] · 0.9049 · 1,792 | 0.8828 · 0.9050 · 1,794 | 0.8711 · 0.9048 · 1,794 | **0.9766** [0.9688] · 0.9207 · 2,560 | **0.9635** [0.9551] · 0.9286 · 3,328 | 0.9896 · 0.9397 · 4,864 | 0.9954 · 0.9568 · 7,936 |
| q_proj.0 | 0.9980 [0.9941] · 0.8997 · 3,584 | 0.9980 · 0.8997 · 3,586 | 0.9980 · 0.8996 · 3,586 | 0.9993 · 0.9049 · 4,608 | 0.9987 · 0.9104 · 5,632 | 0.9993 · 0.9204 · 7,680 | 1.000 · 0.9379 · 11,776 |
| q_proj.2 | 0.9980 [0.9961] · 0.8832 · 1,792 | 0.9974 · 0.8831 · 1,794 | 0.9948 · 0.8831 · 1,794 | **1.0000** · 0.9197 · 2,560 | **1.0000** · 0.9353 · 3,328 | 1.000 · 0.9430 · 4,864 | 1.000 · 0.9579 · 7,936 |

→ SVD r=2/4는 **양자화 손상이 큰 upd.0/upd.2를 극적으로 회복**(0.836→0.966/0.992). Hadamard/DCT는
cos 변화 0.0000~0.0001로 무효.

### 전체 모델 매칭 200-step K50 QAT (배포 재인코딩, 3시드)

| Config | 저장 바이트 | vs all5 | vs R43 shield | k8 mixed (w) | k8 lookup (w) | min-all-k mean | **min-all-k worst** |
|---|---|---|---|---|---|---|---|
| trit5_g (all-5-trit baseline) | **57,480** | 0 | −19,456 | 1.0000 (1.0000) | 1.0000 (1.0000) | 0.9974 | 0.9961 |
| hadamard_trit5_g | 57,488 | +8 | −19,448 | 0.9993 (0.9980) | 0.9961 (0.9883) | 0.9961 | 0.9883 |
| dct_trit5_g | 57,488 | +8 | −19,448 | 1.0000 (1.0000) | 0.9948 (0.9883) | 0.9948 | 0.9883 |
| svd2_trit5_g | 61,576 | +4,096 | −15,360 | 0.9987 (0.9980) | 0.9857 (0.9648) | 0.9857 | 0.9648 |
| **svd4_trit5_g** | **65,672** | +8,192 | −11,264 | 0.9987 (0.9980) | 0.9974 (0.9961) | 0.9974 | **0.9961** |
| svd8_trit5_g | 73,864 | +16,384 | −3,072 | 0.9935 (0.9863) | 0.9779 (0.9648) | 0.9779 | 0.9648 |
| svd16_trit5_g | 90,248 | +32,768 | +13,312 | 0.9987 (0.9980) | 0.9935 (0.9883) | 0.9935 | 0.9883 |
| (참조) R43 v11_iD_shield_QAT_K50 | 76,936 | +19,456 | 0 | 1.0000 | 1.0000 | 1.0000 | **1.0000** |

- per-seed min-all-k: trit5_g **0.9974**(최악 0.9961), svd4 **0.9967**(최악 0.9961) → svd4는 기준선을
  이기지 못하고(미세 열세), k6/k7 lookup 단일쿼리 딥(0.9961)도 그대로 남는다. 바이트는 +8,192 B.
- full PTQ(무 QAT)는 전 후보 붕괴: svd4 k8 mixed 0.5254, svd32 0.9512 @123,016 B (R43 shield 76,936 B가
  QAT로 1.000). 즉 SVD 기저는 "QAT 없는 PTQ 민감도"만 개선할 뿐 배포 경로에서는 이득 없음.
- B₀ 바이트가 QAT에서 이득으로 이어지지 않는 이유: 200-step QAT가 밀집층 잠재 가중치를 residual
  분포에 맞춰 적응시켜 plain all-5-trit도 이미 0.9974까지 회복하기 때문. r=8은 오히려 악화(과적합/기저
  갱신 불안정), r=16/32는 바이트가 R43 shield를 초과.

### 정직한 판정
- **Hadamard / DCT: REJECT** — 밀집 가중치가 구조적 직교 기저와 정렬되지 않음(≤0.008).
- **SVD r=2: REJECT** (QAT 0.9857, 61,576 B), **r=4: CONDITIONAL_PTQ_ONLY** (PTQ 민감도 대성공이나
  QAT/바이트 승리 없음 → 종합 REJECT), **r=8/16/32: REJECT** (정확도 또는 바이트 악화).
- **종합: REJECT** — 어떤 B₀도 57,480 B all-5-trit 벽을 매칭 QAT에서 깨지 못했고, 76,936 B shield의
  worst 1.000을 65,672 B에서 재현하지도 못했다.

---

## 필수 검증 · 아티팩트

- **kerna-harness v1.5.2 `matched-flops`**:
  `python3 -m kerna_harness matched-flops results/r46_summary_2027-01-01.json --out results/r46_gate_matched_flops.json`
  → **ALLOW (ADOPT/WIN allowed)**, claims=11, win_claims=5, block=0, warn=0. 승리 주장 5건 전부 매칭
  베이스라인+최악 시드 통과(H1 FCR/precision/recall, H2 vs replay_0 mean/forgetting). 비승리 주장
  6건(H1 HYPOTHESIS<PCFP, H2 vs replay_50 미달·오버헤드, H3 SVD4 무승·동률·Hadamard 기각)은
  `win:false`로 정직하게 기록.
- **단위 테스트**: `python3 tests/test_core.py` → **61/61 PASS** (`results/test_results_2027-01-01.json`).
  H1 마스킹/방출/FCR 불변식, H2 도메인 해시 0·Gate-Zero step-0=0.0·직교 투영 소멸·결과 불변식,
  H3 직교 기저·바이트 정확 왕복·정직한 바이트·R43 상수 대조 포함.
- **LESSONS_LOG.jsonl**: R46 1줄 추가(아래).
- 재현:
  ```bash
  cd r46-inventions-lab
  python3 h1_provenance.py --seeds 0,1,2 --workers 3
  python3 h2_nullspace.py  --seeds 0,1,2 --workers 4
  python3 h3_sharedbase.py diag && python3 h3_sharedbase.py single --seeds 0,1,2 --workers 4
  python3 h3_sharedbase.py full --seeds 0,1,2 --workers 4 && python3 h3_sharedbase.py qat --seeds 0,1,2 --workers 4
  python3 build_summary46.py && python3 tests/test_core.py
  ```
- 부록(폐기한 H2 프로토타입, 참고용 `pilots/`): (a) R44 depth-2/3/4 합성 도메인은 320행 암기로
  eval이 0.10–0.18에 머묾; (b) d=32 어텐션 블록에 에너지 절단 직교 투영(99%/99.9%/99.9%) 시
  사전 활성화 랭크 포화로 누설이 증폭(gate 0.29에서 블록 출력 1.5, A 1.0→0.82→0.06). 이 두 실패가
  m=768 동결 랜덤 특징 + 정확 직교 여공간 어댑터 설계로 이어졌다.

**비용**: ₩0, 로컬 CPU, 네트워크 0, 외부 리포 수정 0, 저장된 가중치 0, PII 0, 사설 지식베이스 0.
