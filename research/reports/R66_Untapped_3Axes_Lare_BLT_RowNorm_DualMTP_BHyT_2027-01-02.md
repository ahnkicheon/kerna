# 🧬 R66 — 미개척 3축: Lare · BLT 단서 패칭 · RowNorm LM Head · Dual-MTP · BHyT vs DyT vs RMSNorm

- **일자**: 2027-01-02 · **폴더**: 당시 라운드 전용 작업 폴더(본 리포에는 살균된 보고서만 수록) · **비용**: ₩0 로컬 CPU (런타임 네트워크 0, 외부 repo 수정 0, PII 0, 사설 지식베이스 0)
- **체크포인트**: `results/ckpt/` 로컬 전용 (공개 push 없음)
- **프로토콜**: 평가 3 seeds `0/1/2` + worst seed, 파일럿/튜닝 seed `100` 전용 · `kerna-harness v2.1.0` 게이트 5종
- **요약**: `results/r66_summary_2027-01-02.json` (28 claims, 12 win / 14 reject·tie / 2 reference)

> **먼저: Anti-Soup 직교 축 행렬 (실험 전에 고정)** — R66은 5개 기제를 **각각 독립 실험**으로만 돌렸고, 어느 것도 한 모델에 합성(stack)하지 않았다 (`r66_gate_antisoup_2027-01-02.json` → **ALLOW_ORTHOGONAL**, 5 mechanisms, 관측 간섭 0).
>
> | 기제 | 역할(role) | 대상 축(target_axis) | 조작 대상(operates_on) | 다른 기제와 겹침? | 결정 |
> |---|---|---|---|---|---|
> | **Lare** (`arXiv:2610.32141`) | training_loss_weighting | per_domain_loss_weights | domain_loss_scalars | NO | Part 1a 단독 (uniform과 1:1) |
> | **BLT cue patching** (`arXiv:2610.22100v2`) | input_patch_boundary_policy | byte_patch_starts | input_byte_boundaries | NO | Part 1b 단독 (entropy와 1:1, marker는 진단) |
> | **RowNorm LM head** (OPT2026) | head_update_geometry | lm_head_step_diameter | lm_head_weight_update | NO | Part 2a 단독 (adamw/muon head와 1:1, backbone 동일) |
> | **Dual-MTP** (`arXiv:2611.31966v1`) | mtp_training_supervision | mtp_context_mask | mtp_head_training_targets | NO | Part 2b 단독 (std/Soft-MTP와 1:1) |
> | **BHyT** (`arXiv:2601.09719v1`) | block_normalization | activation_bounding | block_input_statistics | NO | Part 3 단독 (DyT/RMSNorm과 1:1) |

---

## 1. 파일럿(seed 100) 설정 선택 · 회계

**파일럿 선택 (모두 seed 100만 사용, `results/r66_pilots_2027-01-02.json`)**
- **Part 1a Lare**: 600스텝에서 rule 도메인이 이미 포화(acc 0.86→0.95)해 Lare 이득이 사라짐을 확인 → **1500스텝, lr 2e-3** 채택 (seed100 uniform: knowledge 1.000 / arithmetic 0.305 / rule 0.955). `lare_beta=0.9`, `lare_floor=0.05`, 도메인별 12 시퀀스/스텝.
- **Part 1b BLT**: 2000스텝·d_g48 (cue EM 5.1% vs entropy 2.8%) → **4000스텝·d_g=d_dec=64** 채택 (seed100: cue 8.3% vs entropy 2.4%). 패치 예산 **10%** = 32바이트 줄당 패치 시작 3개(위치 0 포함 고정).
- **Part 2a RowNorm**: `lr_head` 그리드(seed100): AdamW 0.003 CE 1.5590(최선) · Muon 0.003 1.5718 · RowNorm 0.003 1.5869 / 0.010 1.5635 / 0.030 1.5614. **프로토콜: 모든 head 옵티마이저에 동일 η=3e-3** (논문 프로토콜: 같은 learning rate로 교체). lr_hidden(Muon) 0.02, lr_adam 3e-3, 800스텝.
- **Part 2b Dual-MTP**: 900스텝에서 p_mask 0.15/0.40 둘 다 std보다 낮음 → **1500스텝, p_mask 0.40** 채택 (seed100: dual CE 1.5950·수용길이 1.283 vs std 1.6204·1.454 vs Soft 1.8066·1.872 vs NTP-only 1.5839). K=2, λ=1.0.
- **Part 3 Norm**: 600스텝에서 DyT는 lr 3e-4~2e-2 전 구간에서 CE≈2.13 고착(α≈0.55, tanh 포화) 확인; BHyT λ 2/5/10 중 **λ=10** 최선(2.0513) → **1200스텝, lr 2e-3, BHyT λ=10·κ=10** 채택. 스트레스 lr 0.05에서 DyT γ 음수 채널 비율 0.188(부호 반전 탐침, 파일럿 전용).

**모델·FLOPs 회계 (모두 순수 PyTorch 1-thread 참조 구현, 하드웨어 MFU 아님)**
- Part 1a/2a/2b/3 모델: 2-layer causal Transformer, d=48, 4 heads, FFN×2, RMSNorm(Part 3만 norm 교체). Part 1a vocab 75 (T=24), Part 2a vocab 32 (T=32, 41,760 params, **89,088 FLOPs/token**), Part 2b vocab 33(+MASK, K=2 MTP heads, 55,776 params, 학습 FLOPs/token: NTP-only 89,184 · std/soft 123,168 · **dual 236,832** = 마스킹 문맥 2차 순전파), Part 3 41,760 params(DyT만 α 스칼라 5개 추가 41,765).
- Part 1b 패치 모델: 패치 인코더(평균+오프셋 태그) → 1-layer causal global Transformer(d_g=64) → 로컬 디코더([직전 바이트 emb, 이전 패치들의 global latent, 패치 내 오프셋]→MLP→17심볼). 45,873 params, 패치 3개/줄일 때 **803,840 FLOPs/line** (dense-analog: 전 바이트에서 global 실행 시 3,068,160 → 논리 작업 절감 73.8%).
- Lare 고정 노출: 양 arm 모두 knowledge/arithmetic/rule 각 **18,000 시퀀스** (12×1500) — 동일 배치 스트림(paired rng).

---

## 2. Part 1a — Lare: 손실 역제곱근 재가중 vs 균등 혼합 (고정 노출, 3 seeds)

| Arm | macro acc mean [worst] | worst-domain acc mean [worst] | macro CE mean [worst] | knowledge acc / CE | arithmetic acc / CE | rule acc / CE | 최종 가중치 (K/A/R) |
|---|---|---|---|---|---|---|---|
| `uniform` | **0.7919** [0.7702] | **0.4308** [0.3672] | **1.4010** [1.4205] | 1.000 / 2.041 | **0.4308** / **1.7774** | 0.9449 / 0.3847 | 1.000 / 1.000 / 1.000 |
| `lare` | 0.7623 [0.7446] | 0.3352 [0.2824] | 1.4258 [1.4436] | 1.000 / 2.059 | 0.3352 / 1.8761 | **0.9516** / **0.3424** | 0.668 / 0.699 / **1.633** |

- **판정: REJECT (정직한 음성)** — macro acc **−2.96pt**, worst-domain acc **−9.56pt**, macro CE **+0.025**. 3 seeds 전부 uniform 우세.
- **메커니즘**: Lare는 EMA 도메인 손실의 역제곱근으로 가중해 **가장 낮은 손실의 rule 도메인에 1.63배**, 높은 손실의 arithmetic(0.70)·knowledge(0.67)에 낮은 가중을 줬다. rule은 이미 포화(0.945→0.952, +0.7pt)인데 가중만 커졌고, 아직 배우는 중이던 arithmetic이 −9.6pt를 잃었다. 즉 **고정 데이터 노출을 지켜도, 손실 스케일만으로 재분배하면 "이미 다 배운 도메인"에 최적화 스텝을 낭비**한다 — 데이터 큐레이션의 이득은 train–target 갭 Δ가 실제로 남는 과제(`arXiv:2610.36983v2`)에서만 나오며, 우리 소형 월드는 rule의 Δ가 0이었다는 해석. `arXiv:2610.32141`의 1.5B/240B 결과 재현은 아니다.
- 참고: knowledge는 두 arm 모두 acc 1.000(포화), CE 2.04는 값 뒤에 오는 심볼(64개 균등) 예측 때문 — 도메인 CE의 절대값보다 도메인 간 균형이 핵심.

---

## 3. Part 1b — BLT 단서 인식 vs 엔트로피 패칭 (패치 예산 10%, 3 seeds)

**패처 커버리지 (테스트 400줄·1,200개 계산값 스팬, 결정적)**

| 패처 | 패치 시작/줄 | 값 시작 커버리지 전체 | after `=` (n=796) | after `$` (n=404) | 대조: 공백 뒤 값 |
|---|---|---|---|---|---|
| `entropy` (byte trigram 다음바이트 엔트로피 상위) | 3.0 | **0.0%** | **0.0%** | **0.0%** | 18.2% |
| `cue` (2-byte lookup table, fit 코퍼스에서 학습) | 3.0 | **62.8%** | **47.1%** | **93.8%** | **0.0%** |
| `marker` (손글씨 규칙: `=`/`$` 직후; 진단용) | 3.0 | 66.7% | 66.3% | 67.3% | 0.0% |

→ `arXiv:2610.22100v2`의 핵심 함정을 그대로 재현: **엔트로피 패처는 계산값 시작에 패치를 거의 0%에서만 시작**(다음 바이트가 숫자로 타입이 고정되어 엔트로피가 낮음)하고, cue 테이블은 `=$` 문맥(p≈0.9998)에서 93.8%를 잡는다.

**BLT형 미니 패치 모델 학습 결과 (4000스텝, d_g=64, 3 seeds)**

| Arm | exact match (all) mean [worst] | after `=` | after `$` | digit acc (all) | 대조: 공백 뒤 EM |
|---|---|---|---|---|---|
| `entropy` | 0.0267 [0.0208] | 0.0385 | 0.0033 | 0.1610 | 0.0531 |
| **`cue`** | **0.0803 [0.0717]** | **0.0771** | **0.0866** | **0.2814** | 0.0508 |
| `marker` (참조) | 0.2058 [0.1867] | 0.1884 | 0.2401 | 0.3732 | 0.0550 |

- **판정: `cue` ADOPT (vs entropy, 10% 예산·동일 FLOPs 803,840/line)** — 전체 exact match **+5.36pt**(2.67→8.03%, 3.0배), after `=` **+3.85pt**, after `$` **+8.33pt**, digit acc **+12.04pt**. claims 4/4 ADOPT, worst seed 모두 우세.
- 손글씨 `marker` 규칙이 cue 테이블보다 강하다(EM 20.6% vs 8.0%). 이유: 예산 3스타트/줄에서 cue 테이블은 학습 표본의 빈도 편향으로 after `=` 커버리지가 47%에 그친 반면(문맥 `d=`가 여러 digit로 분산), marker는 모든 `=`/`$` 위치를 정확히 겨냥하지만 3개 중 일부 스팬만 고를 수 있어 커버리지 66.7%. 즉 **2-byte 테이블은 손 규칙의 근사**이며, 소형 모델에서도 "단서를 아는 것"이 엔트로피보다 훨씬 중요하다는 결론은 유지된다 (marker는 채택 방법이 아닌 진단).
- 참고: 패치 모델의 로컬 디코더는 BLT 원논문의 로컬 causal transformer가 아닌 [직전 바이트 + 이전 패치 global latent + 오프셋] MLP로 단순화했다(리포트 한계 참조).

---

## 4. Part 2a — RowNorm LM Head vs Muon head vs AdamW head (Muon wd-scaled backbone, 3 seeds)

구현: `PRN(G)=P·RN(P·G)`, `S_RN=−(η/2)·PRN(m)` (OPT2026 Eq.7, O(Vd)); Muon head `−η·polar(m)`(스펙트럴 노름 1); AdamW head 표준. backbone의 모든 2D 은닉 행렬은 Muon(wd-scaled, aspect √(max(1,out/in)), decoupled WD)로 동일. 헤드 optimizer만 교체.

| Arm | val CE mean [worst] | val acc mean [worst] | 최종 스텝 row diameter D(S) mean | Hilbert RMS perturbation mean | 적용 업데이트 spectral norm | logit RMS (참고) |
|---|---|---|---|---|---|---|
| `adamw_head` | 1.5583 [1.5786] | 0.3720 [0.3667] | 0.001033 | 0.00532 | 0.00368 | 11.8 |
| `muon_head` | 1.5524 [1.5667] | 0.3661 [0.3577] | 0.000227 | 0.00197 | 0.00016 | 2.6 |
| **`rownorm_head`** | **1.5406** [1.5745] | **0.3742** [0.3570] | **0.000157** | **0.001685** | 0.00026 | 4.2 |

- **판정: RowNorm ADOPT (기하 축) + CE ADOPT + acc TIE**
  - 스텝 row diameter **6.56×↓** (AdamW 대비), Hilbert RMS perturbation **3.16×↓** — worst seed도 동일하게 개선(ADOPT).
  - val CE는 오히려 **−0.0177**(개선, 3 seeds mean 1.5406 vs 1.5583, worst도 1.5745 < 1.5786) → 논문이 보고한 "+0.0057~0.0153 손실" 없이 기하 이득만 얻었다. val acc는 +0.22pt(노이즈, TIE).
  - Muon head는 diameter 4.54×↓·Hilbert 2.7×↓지만 CE 이득 0.0059는 min_margin 0.01 미만(TIE), acc −0.58pt. RowNorm vs Muon head diameter는 1.44×↓(ADOPT).
- **스케일 설명**: AdamW의 좌표별 스텝은 행 diameter ≈ √(2d)·η ≈ 9.8η (d=48), RowNorm은 구조적으로 D(S) ≤ η=3e-3…실측 1.58e-4(코사인 말기 η_eff=1.5e-4의 1.05배) → 비율 약 6.6배 ≈ √(2d)/1.05. 논문의 45–60×는 d=4096급에서 √(2d)≈90 스케일과 일치하는 방향이다. **논문은 AdamW 대비였고 우리도 1차 비교는 AdamW head 대비**다.
- 파일럿 그리드(별도 저장): RowNorm에 더 큰 η(0.01)를 주면 CE 1.5635·diameter 0.00053, η=0.03이면 CE 1.5614·diameter 0.00157(AdamW보다 커짐) — **같은 η에서 기하 이득이 가장 크고 손실은 오히려 낫다**.

---

## 5. Part 2b — Dual-MTP vs 표준 MTP vs Soft-MTP (K=2, 1500스텝, 3 seeds)

Dual-MTP 구현: 입력 토큰을 확률 p_mask=0.40으로 MASK(id 32, BOS 제외)로 치환한 마스킹 문맥을 같은 trunk·같은 MTP head로 한 번 더 통과시켜 `L = CE_NTP + λ/K Σ_k ½(CE_MTP_k(full) + CE_MTP_k(masked))` (타깃은 원 시퀀스). 논문의 "정규화 dual loss" 상한은 별도로 구현하지 않은 단순 이중 문맥 CE 변형.

| Arm | 학습 FLOPs/token | NTP CE mean [worst] | NTP acc mean [worst] | MTP acc(평균 head) mean [worst] | MTP CE mean | speculative acceptance length mean [worst] |
|---|---|---|---|---|---|---|
| `ntp_only` (참조, K=0) | 89,184 | 1.6456 [1.7900] | 0.3505 [0.3476] | – | – | – |
| `std_mtp` | 123,168 | 1.6001 [1.6121] | 0.3457 [0.3446] | 0.2971 [0.2692] | 1.7155 | 1.5364 [1.4818] |
| `soft_mtp` (R37) | 123,168 | 1.6809 [1.8051] | 0.3475 [0.3454] | **0.3484** [0.3304] | **1.7133** | **1.7319** [1.6097] |
| `dual_mtp` (p=0.40) | **236,832** | **1.5919** [1.6038] | 0.3468 [0.3458] | 0.2601 [0.2575] | 1.8251 | 1.4767 [1.3673] |

- **판정: Dual-MTP = TIE/REJECT** — NTP CE 소폭 개선(1.5919 vs 1.6001, min_margin 0.01 미만 **TIE**), NTP acc TIE, 그러나 **MTP head acc −3.71pt·수용길이 −0.060(REJECT)** 그리고 학습 FLOPs **1.92배**(236,832 vs 123,168). 마스킹 문맥 감독이 공유 MTP head를 "마스킹된 문맥에서도 맞히는" 쪽으로 끌어가 **추론 시 full-context drafter 성능을 떨어뜨린** 것으로 보인다. 소형 합성 과제에서 논문의 +2.46pt(7B·수학/GLUE) 이득은 재현되지 않았다.
- **Soft-MTP ADOPT (수용길이·MTP 정확도)** — std 대비 수용길이 **+0.196** (1.5364→1.7319, worst 1.6097 > 1.4818), MTP acc **+5.13pt**, 동일 FLOPs. 단 NTP CE는 seed1 이상치(1.805)로 mean·worst 모두 악화(REJECT) — R37의 "KL 그래디언트 회복" 이득이 추론 drafter 쪽에 집중됨을 재확인.
- NTP-only 참조: NTP CE mean 1.6456은 seed1 1.790 이상치 때문(seed0/2는 1.571/1.576) — MTP head 파라미터가 없는 만큼 참고용.

---

## 6. Part 3 — 정규화 레짐 테스트: BHyT vs DyT vs RMSNorm (overfit vs data-rich, 3 seeds)

Overfit(tiny): 고정 64 시퀀스 세트를 1200스텝 반복 학습, 평가는 그 64 시퀀스(primary=학습셋 CE)와 held-out val. Data-rich: 매 스텝 새 스트림, held-out 512 시퀀스 평가. Unigram 기준 CE: data-rich 2.1276 · overfit 2.1290.

| 레짐 | Norm | primary CE mean [worst] | primary acc | held-out val CE | 비고 (진단) |
|---|---|---|---|---|---|
| **overfit_tiny** | `rmsnorm` | **0.1398** [0.1414] | 0.9385 | 8.29 | 과적합(학습셋 0.14, val 8.3) |
| (64 시퀀스) | `bhyt` (λ=10) | 0.1430 [0.1451] | 0.9383 | 7.75 | RMSNorm과 **TIE** (+0.32pt, min_margin 0.01 미만) |
| | `dyt` | 2.1291 [2.1292] | 0.1386 | 2.13 | **3/3 시드 붕괴=unigram 고착** (context 이득 0.000) |
| **data_rich** | `rmsnorm` | **1.5957** [1.6074] | 0.3559 | 1.5957 | 기준 |
| (스트림) | `bhyt` (λ=10) | 1.7411 [1.8017] | 0.3509 | 1.7411 | RMSNorm 대비 **+9.1% 나쁨** (REJECT; seed1 1.623는 근접) |
| | `dyt` | 2.1282 [2.1282] | 0.1248 | 2.1282 | **+33.4% 나쁨, 3/3 시드 unigram 고착(붕괴)** |

- **판정: BHyT CONDITIONAL (overfit TIE / data-rich REJECT, DyT 대비 ADOPT), DyT REJECT (양 레짐 붕괴)**
- **DyT 트랩(arXiv:2604.23434v1) 재현 방향**: DyT는 두 레짐 모두에서 CE≈2.129로 **unigram 예측기(2.1276~2.1290)와 정확히 같아졌다** — 즉 문맥을 전혀 못 배웠다. 진단: α는 초기 0.5에서 거의 움직이지 않고(최종 0.553–0.558), 잔차 스트림 입력 크기가 커지며 tanh가 포화 → 입력 의존 신호·그래디언트 소실(600스텝 파일럿에서 lr 3e-4~2e-2 전부 동일 고착, 2000스텝에서도 2.129). 3 seeds 모두 붕괴(붕괴 기준: primary CE > RMSNorm 평균×2 또는 unigram CE와 차 0.05 미만). 학습 중 비유한값·α<0·γ 다수 반전은 없었고, **스트레스 lr 0.05에서만 γ 음수 채널 0.188(부호 반전)**가 관측됐다(파일럿 전용).
- **BHyT의 입력 유계화는 DyT의 붕괴를 막는다**: κ=10, λ=10에서 α=λ/(κ·s+|μ|)로 입력을 Chebyshev 범위로 묶어 잔차 폭주를 억제 → **overfit에서 RMSNorm과 사실상 동일(0.1430 vs 0.1398)**, data-rich에서는 +9.1% 느림. 논문의 "+15.8% 학습 가속"은 하드웨어 커널/통계 1회 계산 최적화에 기반하므로 이 PyTorch 참조 구현에서는 측정 대상이 아니다(계산량 절감 주장 안 함).
- 주의: 논문(2604.23434)은 "overfit 64M/1M에서 DyT −27.3% 손실"을 보고했지만, 우리 소형 월드(41.8k params, 64 시퀀스)에서는 **DyT가 overfit조차 못 했다**. 아키텍처·초기화 스케일·깊이(2층)가 달라 그 방향의 이득은 재현하지 못했고, 대신 "DyT 취약성/시드 붕괴" 축을 재현했다.
- BHyT는 파라미터가 RMSNorm과 동일(41,760; λ·κ 고정), DyT는 α 스칼라 5개 추가(41,765).

---

## 7. 검증 · 게이트 · 산출물

- **`matched-flops --strict-budget-cap`**: **ALLOW** — claims 28, win 12, block 0, warn 0, budget_cap_checked 12, exceeded 0 (`results/r66_gate_matched_flops_2027-01-02.json`).
- **`crest-strict`**: 28 evals = **13 STRICT_IMPROVE / 15 REJECT_TIE_NOISE / 0 REJECT_WORST_REGRESS** (`results/r66_gate_crest_strict_2027-01-02.json`).
- **`leakage-audit`**: **CLEAN** — train 256 / eval 256, exact 0 / near 0 / total 0 (`results/r66_gate_leakage_2027-01-02.json`).
- **`efficiency-roofline`**: **HONEST ×2** (`r66_p1b_cue_patch_model_cpu_inference`, `r66_p1b_entropy_patch_model_cpu_inference`) — 논리 작업 절감 73.8%(global 모듈 축, dense-analog는 미실행), 실측 forward 12,800 바이트에 cue 10.4ms·entropy 6.8ms(1-thread PyTorch 참조, 중앙값 5회). **논리 희소도 ≠ 물리 MFU**; 분석 MFU 0.185/0.282는 이론 단일스레드 피크 기준이며 하드웨어 카운터·CUDA 커널·wall-clock 최적화 주장이 아니다 (`results/claims/`).
- **`anti-soup`**: **ALLOW_ORTHOGONAL** — 5 mechanisms, 0 충돌, 관측 간섭 0 (`results/r66_gate_antisoup_2027-01-02.json`).
- **단위 테스트**: `tests/test_core.py` **PASS** (`results/test_results_2027-01-02.json`) — 월드/노름 수식/Soft-MTP 전방 항등성·주입 그래디언트/PRN shift-invariance·diameter≤η/Hilbert 0-불변/패처 커버리지·예산/산출물·게이트 일관성.
- **원자료**: `r66_part1a_lare_agg`, `r66_part1b_blt_agg`, `r66_part2a_rownorm_agg`, `r66_part2b_dualmtp_agg`, `r66_part3_norm_agg`, `r66_summary`, `r66_crest_evals`, `r66_efficiency_claims`, `r66_efficiency_measure`, `r66_pilots`, `r66_antisoup_spec` (모두 `*_2027-01-02.json`), `results/runs/`(최종 54 + 파일럿), `results/data/`, `results/ckpt/`(로컬 전용).
- **재현**: `./run_r66.sh` (로컬 CPU, ₩0, 런타임 네트워크 0).

## 8. 판정 및 정직한 한계

- **판정: CONDITIONAL_ADOPT**
  - Part 1a **Lare REJECT** (고정 노출에서도 균등 혼합 대비 macro −3.0pt/worst −9.6pt; 포화 도메인 가중 낭비).
  - Part 1b **BLT cue patching ADOPT** (entropy 대비 EM +5.4pt·after `$` +8.3pt·digit +12.0pt, 동일 10% 예산; marker 손규칙이 더 강함).
  - Part 2a **RowNorm head ADOPT** (AdamW head 대비 diameter 6.56×↓·Hilbert 3.16×↓·CE −0.018로 손실 없음; Muon head 대비 diameter 1.44×↓).
  - Part 2b **Soft-MTP ADOPT(수용길이)** · **Dual-MTP TIE/REJECT** (MTP acc −3.7pt, 수용길이 −0.06, 1.92× FLOPs).
  - Part 3 **BHyT CONDITIONAL**(overfit TIE, data-rich +9.1%) · **BHyT > DyT ADOPT** · **DyT REJECT**(양 레짐 3/3 시드 unigram 고착).
- **한계**: (1) 모두 소형 합성 월드(41k~56k params, 800~4000스텝)의 PyTorch 참조 구현이며 논문 수십억 파라미터 결과의 재현이 아니다. (2) Lare는 단일 3도메인 월드·EMA β=0.9·floor 0.05 1점이며 다른 정규화/스케줄은 미탐색. (3) BLT 패치 모델은 BLT 원구조의 축약(패치 인코더=평균+오프셋 태그, 로컬 디코더=직전 바이트+global latent+오프셋 MLP; 로컬 causal transformer 아님)이고 exact match 절대값이 낮다. (4) RowNorm 비교는 η 동일 1점(추가 그리드는 파일럿 기록만)이며 190M~640M 스케일의 45–60× 기하 이득은 재현하지 않았다. (5) Dual-MTP는 정규화 dual loss 항 없이 단순 이중 문맥 CE로 구현했고 p_mask도 seed100 1점 선택이다. (6) DyT/BHyT는 lr·초기화에 민감해 이 소형 스케일의 붕괴가 실규모 DyT 일반 성능을 반박하지 않는다. (7) 시드 표본 3개로 작다.
