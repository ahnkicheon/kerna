# R55 · Depth × Loop (`SimpleHC`/K-I 2스트림 × `Arcee Neo` 70% 중간층 루프 × `EBR` 에너지 정지) + `EasyMem × Sapience v2` vs `Tikhonov` 닫힌해 어댑터

**날짜**: 2027-01-02 · **비용**: ₩0 (로컬 CPU, 실행 시 네트워크 0) · **시드**: 0/1/2 · **외부 리포 수정 0**
(공용 `LESSONS_LOG.jsonl` R55 1줄만 추가) · **가중치**: `results/ckpt/` 로컬 전용(외부 게시 0)
**산출물**: `results/r55_summary_2027-01-02.json`(claims 26) · `results/r55_gate_matched_flops.json`(**ALLOW**) ·
`results/r55_crest_evals_2027-01-02.json` + `results/r55_gate_crest_strict.json`(17평가: 11 STRICT_IMPROVE / 5 REJECT_TIE_NOISE / 1 REJECT_WORST_REGRESS) ·
`results/leakage_audit_*.json` ×4(**CLEAN**) · `results/r55_part1_agg_2027-01-02.json` · `results/r55_part2_agg_2027-01-02.json` ·
`results/test_results_2027-01-02.json`(**226/226 PASS**) · `results/runs/p1_*.json`(21) + `p2_world_s*.json`(3) · `results/data/*.jsonl`(누수 감사 원본)

> **한 줄 요약** — Part 1(무작위 Z₆ 치환표를 문맥에서 받아 L회 합성, ID L=1..5 / 깊은 OOD L=6..8, 3블록·동일 파라미터·동일 학습 FLOPs ~398 GFLOPs):
> **Neo식 70% 시점 중간층 루프(`neo_late_loop`)는 R51식 초기 균일 루프(`early_uniform_loop`)를 +6.4pt로 이겼다(ADOPT, CREST STRICT_IMPROVE)** — 그러나
> 비루프 PreLN(`preln_fixed`) 대비는 평균 +1.0pt·최악 시드 역전(0.538 < 0.545)으로 **TIE(REJECT_WORST_REGRESS)**,
> 2스트림 `SimpleHC`는 이득 없음, **원문 초월 제안 `ki_stream_neo_ebr`(Obj-Specialized 2스트림+Neo+EBR)는 ID에서 오히려 졌다(0.533 vs 0.579/0.569 → REJECT)**.
> **EBR 학습된 에너지 정지 게이트는 "추론 연산 절감"에서만 조건부 채택**: `neo_late_loop_ebr` EBR 정지 시 0.560@**1.13루프**(고정 k=6 0.554@6루프 대비 −81% 루프),
> `ki_stream_neo_ebr` 0.535@**3.55루프**(고정 6루프 0.533 대비 −41%) — 단 고정 k=3 Neo(0.579@3루프)보다는 −1.9pt 낮다.
> 깊은 OOD(L=6..8)는 전 arm 0.34–0.40(우연 0.167)으로 깊이 외삽은 **미해결**. **파일럿에서 요구한 `k1 < k3`는 확인되지 않았다**(동일 FLOPs 기준
> 비루프가 루프와 동률 또는 우세 — 정직 기록).
> Part 2(장문 다중 세션 대화 기억, 100질의/시드, 3시드): **`easymem_sapience_v2` = 1.000 [w 1.000]**,
> `easymem_det` 0.727 [0.680], `easymem_v2_nolink` 0.847, `easymem_v2_nogate` 0.880, `raw_search` 0.307, `tikhonov_ridge` 0.307 →
> **Sapience v2 ADOPT** (stale 누출 0.000 vs 0.500/1.000, 시간/순서 1.000 vs 0.859/0.205, 적대적 미지 거부 1.000 vs 0.000, 오거부 0.000; 버전 링크·거부 게이트 **둘 다 필수**).
> **`tikhonov_ridge`는 이득 0(예측 0/100 변경)·피크 메모리도 백프롭 대조군보다 큼(48.8 KB vs 13.8 KB, d=32)** → **REJECT**(0 그래디언트 스텝만 확인).

- **Kerna 반영 (v1.44.0)**: 컴파일러·런타임 변경 없음(연구 보고서로만 수록). Part 2의 Sapience 버전 체인 개념은 v1.41.0 `runtime/kerna_sapience.h`(`kerna_vcart_*`)로 이미 C11 런타임에 반영되어 있고, Part 1의 Neo late-loop·EBR은 연구 결과로만 남긴다. R56의 `DeltaProduct`가 같은 릴리스 v1.44.0 `runtime/kerna_deltaprod.h`(`kerna_dp_*`)로 승격됐다.

---

## 최종 판정 (정직 감사)

| 가설 | 판정 | 근거 (3시드 평균±std [최악 시드], 동일 FLOPs ~398 GFLOPs) |
|---|---|---|
| **P1-H1** Neo 70% 중간층 late loop > 초기 균일 루프 (R51 대조) | **ADOPT** | `neo_late_loop` ID **0.579±0.060 [0.538]** vs `early_uniform_loop` **0.515±0.028 [0.498]**, Δ=+6.4pt, CREST STRICT_IMPROVE. (uniform은 같은 FLOPs에서 스텝 804 vs 2002 → 학습 자체가 굶음, loss 1.164 vs 0.664) |
| **P1-H2** Neo late loop가 비루프 PreLN을 이긴다 | **CONDITIONAL/TIE (REJECT_WORST_REGRESS)** | 0.579±0.060 [0.538] vs `preln_fixed` 0.569±0.021 [0.545]: 평균 +1.0pt(노이즈 이내)이고 최악 시드 역전. CREST `REJECT_WORST_REGRESS` |
| **P1-H3** `SimpleHC` 2스트림(공유메모리·믹싱 제거) > PreLN | **REJECT** | 0.558±0.016 [0.545] vs 0.569±0.021 [0.545] (이득 없음, worst 동일) |
| **P1-H4** 원문 초월 `ki_stream_neo_ebr` (Obj-Spec 2스트림+Neo+EBR) > Neo/PreLN | **REJECT (ID)** | 0.533±0.020 [0.509] < Neo 0.579 / PreLN 0.569. 고정 k=6 평가 0.533, OOD 0.388 (Neo 0.365 / PreLN 0.399 — PreLN과 동급). aux 손실(α=0.2)이 주 과제와 간섭(loss 1.564) |
| **P1-H5** `EBR` 학습된 에너지 정지 = 적응적 루프 | **CONDITIONAL ADOPT (연산만)** | `neo_late_loop_ebr`: EBR 0.560±0.034 @ **1.13±0.20루프** (고정 k=6 0.554@6루프; −81% 루프, 동일 정확도). `ki_stream_neo_ebr`: 0.535@**3.55±2.26루프** (고정 6루프 0.533; −41%). 단 고정 k=3 Neo 0.579@3루프보다 −1.9pt. 에너지 θ 캘리브레이션은 학습측 calib 512로만 수행(평가 누수 0) |
| **P1-H6** 깊이/길이 외삽 (OOD L=6..8) | **REJECT / 미해결** | OOD: preln 0.399, neo 0.365, ki_stream_neo_ebr 0.388 (우연 0.167). byL: preln L6 0.31 / L7 0.50 / L8 0.38 — 깊이 방향으로 단조 이득 없음 |
| **P1-파일럿** 과제가 `k1 < k3`를 만족하는가 | **미확인 (정직 기록)** | 동일 FLOPs에서 k=1(비루프 3블록) 0.569 vs k=3 루프 0.579(Neo, 최악 시드 열세) — 유의차 없음. Z₆ 치환표는 3블록 1패스가 L≤5를 상당히 병렬 합성할 수 있어 "1패스로 포화"가 아니면서도 루프 이득이 나오지 않았다(아래 자가의심 감사) |
| **P2-S1** `easymem_sapience_v2` > `easymem_det` | **ADOPT** | overall **1.000±0.000 [1.000]** vs 0.727±0.042 [0.680]; stale 0.000 vs 0.500; 시간/순서 1.000 vs 0.859; 미지 거부 1.000 vs 0.000; 오거부 0.000 |
| **P2-S2** 버전 링크(값 앵커 supersede) 기여 | **ADOPT (필수)** | v2 1.000 vs `easymem_v2_nolink` 0.847 [0.800] (stale 0.500 그대로) |
| **P2-S3** 출처 비트 거부 게이트 기여 | **ADOPT (필수)** | v2 1.000 vs `easymem_v2_nogate` 0.880 [0.880] (미지 거부 0.000) |
| **P2-S4** `tikhonov_ridge`(무역전파 닫힌해) > raw search | **REJECT (이득 0)** | 0.307 = `raw_search` 0.307 (예측 변경 0/100, λ∈{1,0.1,0.01} 모두). 피크 메모리 48.8 KB vs 백프롭 20스텝 대조 13.8 KB(d=32 장난감 규모). **0 그래디언트 스텝**만 확인(ADOPT) |

**필수 검증**: `kerna-harness matched-flops` → **ALLOW** (claims 26, win_claims 17, block 0, warn 0) ·
`kerna-harness crest-strict` → 17평가 중 11 STRICT_IMPROVE / 5 REJECT_TIE_NOISE / 1 REJECT_WORST_REGRESS (종합 verdict는 거부 1건 때문에 REJECT_WORST_REGRESS로 표기됨 — 항목별 판정이 사실) ·
`kerna-harness leakage-audit` → 4쌍 모두 **CLEAN** (exact 0 / near 0) · 단위 테스트 **226/226 PASS** (100%).

---

## Part 1 — Depth × Loop (SimpleHC · Neo 70% 중간층 루프 · EBR)

### 셋업
- **과제**: 문맥 내 **무작위 치환표** `p` (Z₆, 6! = 720가지; 예시마다 새로 뽑음 → 암기 불가).
  프롬프트 `[SOS, x0, L, p(0)..p(5), EQ]` (길이 10 고정), 정답 `p^L(x0)` ∈ Z₆를 EQ 위치에서 예측. 우연 1/6=0.167.
  학습/ID L∈1..5 (8192 학습), **OOD-deep L∈6..8** (더 깊은 합성, 학습에 없음).
  데이터 위생: eval 먼저 고정 시드로 생성 → 학습은 eval과 exact key·3-gram Jaccard≥0.8 근접 중복을 거부(재표집) → `leakage-audit CLEAN`.
- **모델**: 3블록, d=48, h=4, d_ff=128(단일 스트림) 또는 2스트림(폭 24×2, d_ff 144, 공유 concat 읽기+스트림별 read 사영, 스트림 간 믹싱 행렬 없음=SimpleHC식). 파라미터 **86,166~88,270**(±2.4%).
- **동일 학습 FLOPs**: 해석적 forward MAC/토큰(어텐션 T항, read 사영, aux/energy 헤드 포함)을 세고 `preln_fixed` 기준 2400스텝×3블록적용 = **~398.1 GFLOPs (fwd+bwd, ×3)** 에 맞춰 스텝을 역산(실현 FLOPs 오차 <0.1%, `tests/test_core.py`에서 <1% 검증). AdamW lr 2e-3 cosine, wd 0.01, bs 64, grad clip 1.0.
- **arm**:
  - `preln_fixed`: 표준 PreLN 3블록, 단일 스트림, 비루프 (2400스텝).
  - `simple_hc`: 2스트림 SimpleHC식(공유 메모리 읽기, 스트림별 폭 24 서브블록, 믹싱 없음) (2396스텝).
  - `early_uniform_loop`: 3블록 **전부** k=3 루프를 처음부터, no gate (R51 대조) (804스텝).
  - `neo_late_loop`: 앞 70%는 일반 3블록, **70% 시점에 중간 블록만 k=3 루프 + 토큰별 쓰기 게이트**(t≥1에서 `g=σ(W LN(x))`, iter 임베딩은 0초기화라 전환 불연속 최소) (2002스텝).
  - `ki_stream_neo_fixed`: Obj-Specialized 2스트림(I-Core 추론 / K-Recall 표 검색: x0 위치 K-스트림에서 `p(x0)` 예측 aux CE, α=0.2) + Neo late loop, 추론 k=3 고정 (1998스텝).
  - `neo_late_loop_ebr` / `ki_stream_neo_ebr`: 70% 후 **K_max=6 anytime 루프**(각 루프 t마다 back+readout → 중간 정답 CE 평균) + **EBR 학습 에너지** `E_t=MLP(s_t)`는 중간 CE(정규화) 회귀 + 단조 하강 힌지(0.02, 가중 0.5). 추론: `E_t ≤ θ`면 정지, 아니면 k_max=6까지 돌다 에너지 최소 지점 답 채택. θ는 학습측 calib 512에서 "k_max 정확도 −0.3pt 유지하며 평균 스텝 최소"로 선택 (1194/1192스텝).

### 결과 (3시드 평균±std [최악])
| arm | ID acc (L1..5) | 깊은 OOD (L6..8) | 추론 루프 스텝 | 학습 스텝 | 최종 loss | 파라미터 |
|---|---|---|---|---|---|---|
| `preln_fixed` | 0.569±0.021 [0.545] | 0.399±0.027 [0.382] | 1 | 2400 | 0.627 | 86,166 |
| `simple_hc` | 0.558±0.016 [0.545] | 0.365±0.023 [0.344] | 1 | 2396 | 0.829 | 86,598 |
| `early_uniform_loop` | **0.515±0.028 [0.498]** | 0.377±0.005 | 3 | 804 | 1.164 | 86,742 |
| `neo_late_loop` | **0.579±0.060 [0.538]** | 0.365±0.025 [0.337] | 3 | 2002 | 0.664 | 86,887 |
| `ki_stream_neo_fixed` | 0.571±0.034 [0.547] | 0.338±0.037 [0.306] | 3 | 1998 | 1.195 | 87,469 |
| `neo_late_loop_ebr` | 0.554±0.035 [0.534] (k6 고정) · **EBR 0.560±0.034 [0.534]** | 0.362 / 0.360 | 6 → **1.13±0.20** | 1194 | 1.077 | 87,688 |
| `ki_stream_neo_ebr` | 0.533±0.020 [0.509] (k6 고정) · **EBR 0.535±0.019 [0.513]** | **0.388±0.012** / 0.390 | 6 → **3.55±2.26** | 1192 | 1.564 | 88,270 |

**L별 ID 정확도** — preln L1 1.00 / L2 0.55 / L3 0.43 / L4 0.44 / L5 0.49 · neo_late 0.99/0.57/0.43/0.48/0.49 · uniform 0.84/0.37/0.43/0.48/0.48 ·
ki_stream_neo_ebr 0.91/0.36/0.43/0.51/0.49. **OOD L별**(preln) 0.31/0.50/0.38 vs (ki_ebr) 0.36/0.45/0.36.

**EBR 정지 행태** (L별 평균 루프 스텝) — `neo_late_loop_ebr`: L1 **1.00**, L2 1.31, L3 1.20, L4 1.12, L5 1.02, OOD 1.15/1.02/1.02.
`ki_stream_neo_ebr`: L1 2.41, L2 4.00, L3 3.94, L4 3.68, L5 3.62, OOD 3.77/3.57/3.75.
→ 에너지 게이트는 "정확도가 더 안 오르면 멈춘다"를 학습했다(neo_ebr는 루프가 정확도를 거의 못 올려서 거의 항상 1스텝에서 정지 → 연산 −81%에 정확도 손실 0).
"쉬움 k=1 정지·어려움 k=3~6 지속"은 **ki_stream_neo_ebr에서만 부분 성립**(L1 2.4 → L2~5 3.6~4.0)이며, 그 정확도 이득으로는 이어지지 않았다.

**학습 안정성** — 전 arm NaN 0. 70% 전환점 loss 점프(전환 전 50스텝 평균 → 전환 후 50스텝 최대): `neo_late_loop` +0.25~0.36,
`ki_stream_neo_fixed` +0.27~0.34, EBR arm +0.43~2.06(anytime 6루프 감독이 얹히며 상승폭 큼). 전환 후 모두 하강 회복.

### Part 1 해석 (자가의심)
- **Neo 논문의 "70% 시점 + 중간층만 + 토큰별 쓰기 게이트"는 R51식 "처음부터 전체 균일 루프"보다 확실히 낫다**(+6.4pt, worst도 우세). 이는 R51의 음성 결과(루프 이득 없음)를
  "초기 균일 루프가 원인"이라는 방향으로 부분 설명한다.
- 그러나 **비루프 PreLN과는 동률**이고, 이 과제에서 우리의 통합 제안(`ki_stream_neo_ebr`)은 이기지 못했다. 2스트림 Obj-Specialization과 aux 목표는 이 규모에서 **방해**(loss 1.20~1.56)로 작동했다.
  원인 후보: (1) Z₆ 치환표 합성은 3블록 1패스로도 상당히 병렬 합성 가능(파일럿: Z₄ 표는 PreLN이 L≤8까지 1.000), (2) 동일 FLOPs 하에서 루프 arm의 옵티마이저 스텝이 3/(2+k)로 줄어든다,
  (3) 루프 블록이 "한 번에 한 표 원소를 적용"하는 알고리즘을 학습하지 못하고 깊이 3 근처에서 포화.
- **k1 < k3 미확인은 정직한 음성 결과**다. 파일럿(PILOT_NOTES.md)에서 Z₄ 표(1패스가 1.000으로 포화 → 부적합), Z₅/Z₆ 표, 비가환 fold(`v←3v+a`), mod-8 누적합 등을 시험했고,
  동일 FLOPs에서 루프 우위가 나온 과제를 찾지 못했다. Z₆ 표를 채택한 이유는 난이도가 계단식(L1 1.00 → L2~5 0.43~0.57)이고 OOD(깊이 외삽) 측정이 가능하며 암기 불가이기 때문이다.

---

## Part 2 — `EasyMem × Sapience v2` vs `Tikhonov` 닫힌해 어댑터

### 셋업
- **세계**(시드별): 8세션×4턴=32턴 대화. 속성 12개 중 **9개 언급**(초기 진술 9개), **4개 갱신** — **명시적 2개**("my {attr} is now {v}") + **간접 2개**("I switched from {old} to {new}" — 속성어 없음),
  나머지 5개 불변, **3개는 한 번도 언급 안 됨(적대적 미지)**. 시간순 배치(갱신은 초기 진술보다 항상 뒤 일자).
- **질의** 100개/시드: fact_current 20, fact_updated 16(stale 트랩), snapshot 16("What was my X on day D?"), order_change 12("Which did I change first, X or Y?"),
  order_mention 24("Which did I mention first?"), unknown 12. 정답 공간 25(값 12 + 속성명 12 + UNKNOWN). 3시드.
- **arm** (모두 같은 대화 텍스트만 봄; 정답 메타데이터 비노출):
  - `raw_search`: 턴 BM25 → top-1 턴 → 그 턴의 값(동점은 문서 순서=이른 턴). 구조·거부 없음.
  - `tikhonov_ridge`: 동결 소형 리더(문자열 토큰 평균 임베딩 → MLP 32→32→25, 직접 QA 1200스텝으로 1회 사전학습 후 동결) + **두 번의 순전파 은닉차**
    `Δh = h(q, card) − h(q, ∅)` 에 대한 **릿지 닫힌해** `W=(ΔHᵀΔH+λI)⁻¹ΔHᵀY` (λ=1, **그래디언트 스텝 0**), 검색은 raw_search와 동일 BM25 top-1, 로짓 = base + Δh·W.
  - `easymem_det`: Anchor Cards(정규식 파서; 간접 갱신 카드는 속성 라벨 없음) + **Max-RRF**(BM25·속성일치(최신순)·값언급 3랭커의 max 1/(60+r)) + 1토큰 결정론 라우터(fact/snapshot/order) + 결정론 검증기(속성 일치, snapshot 일자 필터). **버전 의미론·거부 게이트 없음**(불일치 시 top-1 카드 값으로 낙하).
  - `easymem_sapience_v2`: 위 + **값 앵커 버전 체인**(간접 갱신의 `old` 값이 어떤 속성의 현재 버전 값과 일치하면 그 속성의 새 버전으로 링크·supersede) + **is_current 필터**(fact/snapshot는 해당 시점 최신 버전만) + **출처 비트 거부 게이트**(근거 버전이 없으면 UNKNOWN).
  - 소거: `easymem_v2_nolink`(게이트만), `easymem_v2_nogate`(버전 링크만).

### 결과 (3시드 평균±std [최악])
| arm | overall | stale 누출↓ | 시간/순서 | 미지 거부↑ | 오거부↓ | 학습 스텝 |
|---|---|---|---|---|---|---|
| `raw_search` | 0.307±0.012 [0.300] | 1.000 | 0.205 | 0.000 | 0.000 | 0 |
| `tikhonov_ridge` | 0.307±0.012 [0.300] | 1.000 | 0.205 | 0.000 | 0.000 | **0** (어댑터) |
| `easymem_det` | 0.727±0.042 [0.680] | 0.500 | 0.859 | 0.000 | 0.000 | 0 |
| `easymem_v2_nolink` | 0.847±0.042 [0.800] | 0.500 | 0.859 | 1.000 | 0.000 | 0 |
| `easymem_v2_nogate` | 0.880±0.000 [0.880] | 0.000 | 1.000 | 0.000 | 0.000 | 0 |
| **`easymem_sapience_v2`** | **1.000±0.000 [1.000]** | **0.000** | **1.000** | **1.000** | **0.000** | 0 |

질의유형별 v2 정확도: fact_current 1.000 · fact_updated 1.000 · snapshot 1.000 · order_change 1.000 · order_mention 1.000 · unknown 1.000.
`easymem_det`: 1.000 / 0.500(간접 갱신 실패) / 0.750 / 0.720 / 1.000 / 0.000.
`tikhonov_ridge`: 1.000 / 0.000 / 0.667 / 0.000 / 0.000 / 0.000 (raw_search와 동일).
- **Tikhonov 비용 실측**: 어댑터 적합 **그래디언트 스텝 0**, 표본 11카드(초기 9 + 명시 갱신 2; 간접 카드는 속성 라벨이 없어 제외), 피크 추적 메모리 **48.8 KB**(닫힌해 풀이) vs 동일 크기 W를 20스텝 AdamW로 적합한 대조군 **13.8 KB** — d=32 장난감 규모에서는 자동그래프 절감이 없어 오히려 더 큼. 예측 변경 **0/100** (λ=1·0.1·0.01 모두).
- **위생**: Part2 카드(트랜스크립트 96줄) vs 평가 질의(300개) `leakage-audit` CLEAN.

### Part 2 해석
- Sapience v2의 이득은 **버전 의미론이 간접(속성어 없는) 갱신까지 값 앵커로 잇는다**는 점과 **출처 비트 거부 게이트**에서 온다. 두 소거 arm이 둘 다 필수임을 보인다(0.847·0.880 < 1.000).
- 동결 리더 + 닫힌해 릿지 어댑터는 이 장난감에서는 **아무 판단도 바꾸지 못했다**. 원인: (1) base 로짓 크기가 Δh·W 기여보다 커 argmax 불변, (2) 갱신된 속성은 같은 질의에 옛값·새값 카드가 둘 다 있어 릿지 목표가 상충해 상쇄. 논문의 −63% VRAM 이득은 대형 모델 활성값 규모에서 나오는 것이며 d=32에서는 재현되지 않는다(정직).

---

## 자가의심 감사 (스스로 의심한 것)
1. **과제가 루프에 유리하지 않을 수 있다** — 파일럿에서 `k1<k3` 미확인. Z₆ 표는 1패스로도 상당히 풀린다. 이 상태로 "Neo late loop ADOPT"를 주장하지 않았고, PreLN 대비는 TIE/최악시드 역전으로 기록했다.
2. **데이터 누수** — 초기 버전은 eval·train 키 공간이 겹쳐(작은 L에서) 정확 중복이 크게 났다(암기로 eval 0.70). eval 선생성 + 학습측 중복 거부(재표집)로 고친 뒤 eval은 0.57로 떨어졌다 — **초기 파일럿 수치(0.70)는 누수로 부풀려진 값**임을 기록한다. 최종 데이터는 4쌍 모두 leakage-audit CLEAN(exact 0/near 0).
3. **동일 FLOPs의 불리함** — 루프 arm은 스텝이 3/(2+k)로 준다. "루프 우위 없음"이 과제 특성인지 예산 배분 때문인지 이 실험만으로 분리하지 못했다(향후: 동일 스텝 + 추론 FLOPs 매칭 프로토콜 병행).
4. **raw_search·tikhonov의 검색기** — 둘 다 BM25 top-1·동점 시 이른 턴이라는 단순 규칙을 공유한다. 최신성 우선 동점처리라면 명시 갱신은 맞힐 수 있다(추가 대조 필요). EasyMem 계열은 파서로 카드를 구조화하는 것이 방법의 일부라 조건이 다르다.
5. **v2 = 1.000이 너무 깔끔하다** — 결정론적 합성 세계의 정답이 버전 체인으로 정확히 유도되도록 설계돼 있어서다. 실제 LoCoMo처럼 파싱 실패·모호한 언급·오탈자가 있는 세계에서는 하락할 것이다(한계).
6. **Tikhonov λ 스윕** — λ 1/0.1/0.01 모두 예측 변경 0. 스케일(α) 조정은 사후 튜닝이라 하지 않았다.
7. **체크포인트** — 21개 `.pt`는 전부 `results/ckpt/`에만 있고 실험 폴더 밖 게시 0(테스트로 강제 확인).

## 한계
- 장난감 규모(d=48, 3블록, 2400~2000스텝), 합성 과제 2종. 실제 LLM/대규모 LoCoMo와 격차 큼.
- Part 1은 3블록 고정으로 파라미터 매칭(±2.4%), 루프 수 k는 학습 스케줄에 baked(추론 시 k_max=6 고정).
- EBR은 simplified instantiation(학습 스칼라 에너지 = 중간 CE 회귀 + 단조 힌지; 논문의 에너지 경사하강 루프 갱신 자체는 미구현).
- OOD 깊이 외삽은 모든 arm 실패 — "길이/깊이 외삽"은 미해결 과제로 남김.
- Part 2 정답은 결정론적 세계에서 유도 가능해 v2가 사실상 oracle; 실세계 견고성은 미검증.

## 다음
- R56(청사진): `DeltaProduct`(rank-n_h Householder) + `BTc-BitNet` SSM + 엔트로피 동적 `ROLM` / MoE 프루닝.
- Part 1 후속: 루프 블록이 "한 루프=한 홉"을 실제로 학습하도록 커리큘럼(L 점증)·상대위치 인코딩·스텝 임베딩을 어텐션 키에 직접 주입하는 변형; 동일 스텝 프로토콜 병행.
- Part 2 후속: EasyMem 결정론 모듈을 `ahnkicheon/kerna`의 `kerna_vcart_*`(Sapience 버전형 카트리지, v1.41.0)에 이식해 C11 런타임으로 승격 검토.
