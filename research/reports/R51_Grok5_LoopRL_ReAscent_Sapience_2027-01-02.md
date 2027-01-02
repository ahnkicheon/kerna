# R51 · Grok 5 루프 RL 고분산 재현 + `ReAscent` 대결 + `Sapience` 버전형 K-Cartridge·조건부 라우팅

**날짜**: 2027-01-02 · **비용**: ₩0 (로컬 CPU, 실행 시 네트워크 0) · **시드**: 0/1/2 · **외부 리포 수정 0**
(비공개 운영 로그에 R51 1줄만 추가)
**산출물**: `results/r51_summary_2027-01-02.json`(claims 31) · `results/r51_gate_matched_flops.json` ·
`results/r51_part1_agg_2027-01-02.json` · `results/r51_part2_agg_2027-01-02.json` ·
`results/test_results_2027-01-02.json` · `results/runs/p1_*.json`(54 + 9 base) · `results/runs/p2_*.json`(18 + 3 routing) ·
가중치는 `results/runs/ckpt/` 로컬 전용(외부 게시 0)

- **Kerna 반영 (v1.41.0)**: Sapience Part 2 원칙 3종을 순수 C11 런타임 헬퍼 `runtime/kerna_sapience.h`(`kerna_vcart_*`)로 승격 — `is_current`/`superseded_by` 플래그 + 키별 `version`/store `generation` 세대, 0스텝 업데이트 `kerna_vcart_upsert`, 질의별 조건부 라우팅 `kerna_vcart_route_lookup`(사실 질의만 `is_current` 카트리지, 비-사실/산술은 리더, 미스는 abstain), 선택적 `is_current` 리플레이 필터 `kerna_vcart_replay_iter`. 검증 `tests/test_v141_sapience.c` **361 checks**: 구사실 누출 **0/72** vs 버전 필터 OFF 대조 **72/72 (100%)**, 최신·비대체 정답 **1.000**, 조건부 라우팅 **1.000** vs 상시 전체 메모리 **0.630** / 상시 current **0.688** / conditional_full_versions **0.889**(stale 1.000), 리플레이 current-only 216행·superseded **0** vs 전체 252행·36, 해시 성장 스트레스 6,004행(누출 0/1,000 vs 대조 1,000/1,000), 4T==1T 비트동일, arena Δ **0**. 컴파일러 변경·새 `.krn` 내장 0 (`tests/run_tests.py` 섹션 54).

> **한 줄 요약** — Part 1에서 Grok 5의 "루프 RL 고분산" 전제는 **스텝별 raw 그래디언트 norm SNR**
> 기준으로만 재현됐다(naive matched-FLOPs: k=1 2.09 → k=4 1.29 → k=6 1.26; fold-기반 롤아웃 그래디언트
> SNR은 0.412/0.414/0.444로 깊이 의존성 없음 — 정직한 부분 재현). Grok 5식 레시피(루프 깊이 grad
> 스케일 + 레이어/스텝 클리핑 + 엔트로피/KL 앵커)는 **루프 모델에서만 4개 셀 중 3개 승**
> (k=4 matched-rollouts +8.6pt, k=4 matched-FLOPs +3.1pt, k=6 matched-rollouts +4.4pt; k=6
> matched-FLOPs −1.2pt; k=1 무차이) → **CONDITIONAL ADOPT(루프 한정)**. `ReAscent`(base 리셋 →
> 전임자 OPD → GRPO, 3라운드)는 **6/6 셀에서 연속 naive GRPO보다 낮아 REJECT** — 이 장난감에서는
> naive가 3라운드 내내 계속 상승해(정체 없음) 리셋·OPD 20% 예산을 회수하지 못했다. 루프 vs 비루프
> (동일 파라미터 30,452개): matched-FLOPs k=1 **0.865** vs k=4 0.385 / k=6 0.305 — Grok 5의
> "루프가 더 강한 보상 상승"은 **이 규모에서는 재현 실패(REJECT)**. Part 2는 **Sapience가 깨끗하게
> ADOPT**: versioned store의 `is_current`만 재생하면 stale 오답률 **0.000 [0.000]** vs 일반
> replay **0.444 [0.667]**(5.3/12), volume-matched 통제군 0.389 [0.500], 최신 사실 정답률
> **1.000** vs 0.926/0.843, 과거 비대체 사실 망각률 0.000 vs no_replay 0.833. 0스텝 업데이트의
> 버전형 K-Cartridge(84행 = 72 current + 12 superseded)는 stale 0.000·최신 1.000·신규 도메인
> 1.000·산술 1.000, 조건부 라우팅은 혼합 108쿼리에서 **1.000 [1.000]** vs 상시 전체 메모리
> 0.642 [0.620](+35.8pp)·상시 current 메모리 0.694(+30.6pp)·상시 블렌드 0.901 [0.889](+9.9pp),
> 버전 필터 없이 라우팅만 켜면 stale 1.000(버전 플래그가 필수).

---

## 최종 판정 (정직 감사)

| 가설 | 판정 | 근거 (3시드 평균 ±std [최악 시드]) |
|---|---|---|
| **P1-H1** Grok 5 전제: 루프 깊이가 RL 그래디언트 분산을 키운다 | **CONDITIONAL (부분 재현)** | naive matched-FLOPs 스텝별 raw grad-norm SNR **2.09(k1) → 1.29(k4) → 1.26(k6)**; matched-rollouts **2.70 → 1.17 → 1.06**; raw `grad_norm_std` k1 15.7 → k4 24.7 (matched-FLOPs). **그러나** fold 기반 롤아웃 그래디언트 SNR(진짜 추정량 분산)은 0.412/0.414/0.444로 깊이에 따라 오르지 않음 → 메커니즘은 부분적으로만 지지 |
| **P1-H2** Grok 5식 레시피(`grpo_norm_clip_loop`)가 루프 RL을 고친다 | **CONDITIONAL ADOPT (루프 한정)** | 루프 4셀 중 3승: k4 mr **0.520±0.033 [0.486]** vs naive 0.434 [0.377] (+8.6pt) · k4 mf **0.416±0.054 [0.361]** vs 0.385 [0.354] (+3.1pt) · k6 mr **0.386±0.051 [0.328]** vs 0.342 [0.312] (+4.4pt) · k6 mf 0.293 [0.268] vs 0.305 [0.289] (−1.2pt, 패) · k1 mf/mr 0.861/0.820 vs 0.865/0.822 (무차이). k6 fold-SNR 0.444→0.468, k4 스텝 SNR 1.29→1.40 |
| **P1-H3** `ReAscent`(리셋→OPD→GRPO)가 3라운드 RSI 정체를 돌파 | **REJECT** | 6/6 셀 패: k1 mf 0.809 [0.795] vs 0.865; k1 mr 0.745 [0.721] vs 0.822; k4 mf 0.320 [0.236] vs 0.385; k4 mr 0.377 [0.301] vs 0.434; k6 mf 0.249 [0.162] vs 0.305; k6 mr 0.287 [0.256] vs 0.342. naive가 3라운드 내내 상승(k1 mf 라운드 0.785→0.837→0.865)해 **돌파할 정체가 없었고**, OPD 직후 평가가 전임자에 미달(k1 0.696 vs 0.785)해 20% 예산을 회수 못 함 |
| **P1-H4** 루프가 동등 파라미터 비루프보다 RL 보상 상승이 강하다 | **REJECT (미재현)** | 동일 파라미터 30,452개·matched-FLOPs(63.3~63.7 GFLOPs): 비루프 k1 **0.865±0.013 [0.854]** vs k4 0.385 / k6 0.305. matched-rollouts(230,400 롤아웃 동일): k1 0.822 vs k4 0.434 / k6 0.342. 레시피② 적용 후 mr: k1 0.820 vs k4 0.520 / k6 0.386. 1-block 모델이 이미 푸는 과제라 깊이가 이득 없음 + matched-FLOPs SFT base가 루프를 굶김(0.516/0.186/0.143) |
| **P2-S1** 버전형 store의 `is_current`만 재생(current-only)이 stale·망각을 제거 | **ADOPT** | stale **0.000±0 [0.000]** vs generic 0.444 [0.667] · volume-matched 0.389 [0.500] · no_replay 0.139; 최신 정답률 **1.000** vs 0.926 / 0.843 / 0.583; 비대체 D1 망각률 **0.000** vs no_replay 0.833 [0.917]; D2 신규 도메인 1.000; 산술 1.000 (전 arm) |
| **P2-S2** 읽기 전용 버전형 K-Cartridge(0스텝 업데이트) | **ADOPT** | T2/T3 그래디언트 스텝 **0**(총 150 vs replay 450): stale 0.000, 최신 1.000, D2 1.000, 망각 0.000, 산술 1.000; store 84행(72 current + 12 superseded); 버전 필터 없이 라우팅만 켜면 stale 1.000 → `superseded` 플래그가 load-bearing. reader 단독은 사실 정답률 0.042(우연) — 사실은 store에 있어야 함 |
| **P2-S3** 질의별 조건부 라우팅이 상시 전체 메모리 ON보다 우수 | **ADOPT** | 혼합 108쿼리(72 사실 + 36 산술) overall **1.000 [1.000]** vs 상시 전체 메모리 0.642±0.023 [0.620] (**+35.8pp**; stale 0.472, 산술 0.083) · 상시 current 메모리 0.694 (**+30.6pp**) · 상시 블렌드 0.901±0.011 [0.889] (**+9.9pp**; stale 0.056) · 라우팅+버전필터 둘 다 필요 |

**필수 검증**: `kerna-harness matched-flops` → **ALLOW** (claims 31, win_claims 16, block 0, warn 0) ·
단위 테스트 **1000/1000 PASS** (100%, `results/test_results_2027-01-02.json`) · `비공개 운영 로그`에 R51 1줄.

---

## Part 1 — Grok 5 루프 RL 고분산 재현 + 레시피② + ReAscent

### 셋업
- **과제**: Z₈ 위 affine map 합성 3홉(`x → a₃(a₂(a₁x+b₁)+b₂)+b₃ mod 8`, 4개 op 기호), 프롬프트 `[SOS, start, op1, op2, op3, EQ]`(길이 6), 마지막 위치에서 정답 기호 1개 예측, **검증기 보상 0/1 정확 일치**(우연 0.125). train 8,192 / eval 512 고정.
- **모델**: `TinyLoopLM` — 1 block(d=48, h=4, d_ff=128)을 k번 반복. **k=1(비루프)·k=4·k=6 모두 정확히 30,452 파라미터**(state_dict 키·shape 동일).
- **base**: SFT(CE) matched-FLOPs 360 block-steps → k1 360 / k4 97 / k6 65 스텝(각 25.3 GFLOPs). base eval acc **k1 0.516±0.120 / k4 0.186±0.039 / k6 0.143±0.031**.
- **RL**: GRPO(그룹 G=8, B=32 프롬프트/스텝, 그룹 정규화 advantage, 보상 0/1) × 3 라운드.
  - `naive_grpo`: AdamW lr 5e-4, 클리핑·앵커 없음.
  - `grpo_norm_clip_loop`: block 파라미터 grad ×1/√k(루프 깊이 스케일) + 그룹별(block / emb+head) grad norm clip 1.0 + 전역 clip 1.0 + 엔트로피 보너스 0.05 + base KL 앵커 0.05, lr 5e-4.
  - `reascent`: 라운드 1은 GRPO, 라운드 2·3은 **base로 리셋 → 전임자(직전 라운드 모델)에서 OPD**(soft-label CE, lr 2e-3, 라운드 FLOP 예산의 20%: 학생 fwd+bwd + 교사 fwd 포함) → GRPO.
- **두 프로토콜**: `matched_flops`(총 해석적 FLOPs 동일: 라운드당 600 block-steps → k1 600 / k4 161 / k6 109 스텝; 63.14~63.71 GFLOPs, 차이 <1%) · `matched_rollouts`(모든 k 300스텝×3라운드 = 230,400 롤아웃 동일; FLOPs 31.65 / 117.65 / 174.98 GFLOPs).

### 최종 eval 정확도 (3시드 평균±std [최악])
| k | arm | matched_flops | matched_rollouts |
|---|---|---|---|
| 1 (비루프) | naive_grpo | **0.865±0.013 [0.854]** | 0.822±0.011 [0.811] |
| 1 | grpo_norm_clip_loop | 0.861±0.012 [0.848] | 0.820±0.015 [0.803] |
| 1 | reascent | 0.809±0.016 [0.795] | 0.745±0.032 [0.721] |
| 4 (루프) | naive_grpo | 0.385±0.033 [0.354] | 0.434±0.059 [0.377] |
| 4 | grpo_norm_clip_loop | **0.416±0.054 [0.361]** | **0.520±0.033 [0.486]** |
| 4 | reascent | 0.320±0.077 [0.236] | 0.377±0.073 [0.301] |
| 6 (루프) | naive_grpo | 0.305±0.021 [0.289] | 0.342±0.031 [0.312] |
| 6 | grpo_norm_clip_loop | 0.293±0.026 [0.268] | **0.386±0.051 [0.328]** |
| 6 | reascent | 0.249±0.076 [0.162] | 0.287±0.027 [0.256] |

라운드별 평균(matched_flops): naive k1 0.785→0.837→0.865 · k4 0.292→0.332→0.385 · k6 0.199→0.260→0.305 ·
clip k4 0.288→0.396→0.416 · clip k6 0.208→0.256→0.293 ·
reascent k1 0.785→0.803→0.809 · k4 0.292→0.293→0.320 · k6 0.199→0.227→0.249.
→ **naive는 세 라운드 모두 상승**, 즉 정체(plateau)가 없었다. ReAscent의 라운드 2·3 OPD 직후 평가는
전임자에 미달(k1 평균 0.696 vs 0.785; k4 0.245 vs 0.292; k6 0.183 vs 0.199), OPD KL은 0.07~0.55.

### 실제 그래디언트 분산 (raw, 클리핑 전; 매 20스텝마다 fold 프로브)
| 프로토콜·k·arm | grad_norm_mean | **grad_norm_std** | **스텝 SNR**(mean/std) | **fold SNR** |
|---|---|---|---|---|
| mf k1 naive | 32.6 | 15.7 | **2.09** | 0.412 |
| mf k4 naive | 30.9 | **24.7** | **1.29** | 0.414 |
| mf k6 naive | 19.6 | 15.4 | **1.26** | 0.444 |
| mf k1 clip | 35.7 | 16.6 | 2.17 | 0.406 |
| mf k4 clip | 35.7 | 25.3 | 1.40 | 0.417 |
| mf k6 clip | 19.7 | 14.8 | 1.33 | **0.468** |
| mf k1/k4/k6 reascent | 33.0/18.8/13.6 | 11.4/12.0/9.5 | 2.93/1.49/1.58 | 0.433/0.448/0.446 |
| mr k1/k4/k6 naive | 35.1/39.8/34.5 | 13.1/34.3/32.7 | 2.70/1.17/1.06 | 0.423/0.432/0.437 |
| mr k1/k4/k6 clip | 36.0/49.6/37.8 | 13.3/35.3/31.3 | 2.73/1.40/1.20 | 0.419/0.441/0.431 |

- **스텝 SNR**: naive에서 k1 2.09 → k4 1.29, k6 1.26 (matched-FLOPs), 2.70 → 1.17/1.06 (matched-rollouts)로
  루프에서 명확히 낮아진다. 레시피②가 루프에서 이 SNR을 소폭 올린다(k4 1.29→1.40, k6 1.26→1.33).
- **fold SNR**(같은 프로브 배치를 4 fold로 나눠 각 fold의 정책 그래디언트 벡터를 구하고
  `||mean g||² / mean||g−mean g||²`): 깊이에 따른 하락이 **없다**(0.412 / 0.414 / 0.444; k6 clip 0.468).
  즉 "롤아웃 그래디언트 추정량의 분산" 자체는 이 장난감에서 깊이와 무관하다 — Grok 5 전제의
  증거는 스텝 간 그래디언트 크기 변동성 쪽에만 있다.
- fold 프로브 zero-SNR 비율은 모든 셀에서 0.00 (그룹 정규화 advantage가 같은 답 그룹을 0으로 만드는 현상은 관측되지 않음).

---

## Part 2 — `Sapience` 버전형 store(`superseded`) + 조건부 라우팅

### 셋업
- 세계: 엔티티 24개(D1 0..11 = T1, D2 12..23 = T3) × 관계 3 = 72키 + 산술 기초표 `(a+b) mod 12` 144쌍(모든 arm이 동일하게 재생). 값 0..11.
- 타임라인: **T1** F1 36키 → **T2** 12키 대체(새 값 ≠ 옛 값) → **T3** 신규 도메인 36키. store 최종 84행 = 72 current + 12 superseded.
- reader: `FactReader` MLP 12,364 파라미터((type,x,y) 임베딩 → 64 → 64 → 12), lr 3e-3, batch 64, 시점당 150스텝(replay arm 450스텝; cartridge reader는 산술만 150스텝, T2/T3 **0스텝**).
- replay 정책: `no_replay`(그 시점 신규 행만) · `generic_replay`(역사 전체, superseded 포함) · `volume_matched_drop_random`(current-only와 같은 부피로 역사에서 고정 무작위 추출 — T2 36개 중 12개 제거, superseded 포함) · `sapience_current_only_replay`(store `is_current=True`만: T2 36 / T3 72).

### Replay 정책 (T3 이후, 3시드 평균±std [최악])
| arm | stale 오답률↓ | 최신 사실 정답률↑ | 대체키 최신 정답↑ | 비대체 D1 망각률↓ | 신규 D2↑ | 산술↑ |
|---|---|---|---|---|---|---|
| no_replay | 0.139±0.127 [0.250] | 0.583±0.048 [0.556] | 0.167 | **0.833±0.110 [0.917]** | 1.000 | 1.000 |
| generic_replay | **0.444±0.210 [0.667]** | 0.926±0.035 [0.889] | 0.556 | 0.000 | 1.000 | 1.000 |
| volume_matched_drop_random | 0.389±0.127 [0.500] | 0.843±0.008 [0.833] | 0.611 | 0.056±0.024 [0.083] | 0.852 | 1.000 |
| **sapience_current_only_replay** | **0.000±0 [0.000]** | **1.000±0 [1.000]** | **1.000** | **0.000** | **1.000** | 1.000 |

- Sapience 논문의 "일반 replay는 구 사실을 남긴다" 아날로그: generic replay는 대체된 12키 중 평균 **5.3개**(최악 8/12)에서 옛 값을 답한다; 동일 부피 통제군도 4.7/12. `is_current`만 재생하면 0/12.
- no_replay는 T3에서 D2만 배워 D1의 83%를 잊는다(변하지 않은 24키 포함).
- volume-matched 통제군은 부피가 같아도 superseded가 섞여 stale 0.389·D2 0.852로 current-only에 크게 진다 → 이득은 "부피"가 아니라 `superseded` 플래그에서 온다.

### 버전형 K-Cartridge + 조건부 라우팅 (혼합 108쿼리 = 72 사실 + 36 산술; 3시드 평균 [최악])
| 정책 | overall↑ | 사실↑ | 산술↑ | stale↓ | 망각↓ |
|---|---|---|---|---|---|
| **conditional_current** (store 키→current 버전, 아니면 reader) | **1.000 [1.000]** | 1.000 | 1.000 | **0.000** | 0.000 |
| conditional_full_versions (라우팅 O, 버전필터 X, 첫 일치) | 0.889 [0.889] | 0.833 | 1.000 | **1.000** | 0.000 |
| always_on_full_memory (상시 ON, 모든 버전, abstain 없음) | 0.642±0.023 [0.620] | 0.921 | 0.083 | 0.472±0.210 [0.667] | 0.000 |
| always_on_current_memory (상시 ON, current만, abstain 없음) | 0.694 [0.694] | 1.000 | 0.083 | 0.000 | 0.000 |
| always_on_full_blend (상시 ON, reader와 50/50 로짓 블렌드) | 0.901±0.011 [0.889] | 0.852 | 1.000 | 0.056±0.048 [0.083] | 0.000 |
| reader_only (store 없는 파라메트릭 reader) | — | **0.042** | 1.000 | 0.056 | 0.944 |

- 조건부 라우팅의 이득은 (a) **버전 필터**(stale 0.472/1.000 → 0.000)와 (b) **abstain/라우팅**(산술 0.083 → 1.000) 둘 다에서 나온다.
- current-only reader 위에서 같은 라우팅 절제를 반복해도 동일한 순서(조건부 1.000 vs always_on_full 0.642, always_on_current 0.694)로 재현됐다(`results/runs/p2_routing_ablation_s*.json`).

---

## 자가의심 감사 (Self-doubt audit)

1. **레시피② 하이퍼파라미터 선택 편향**: lr 5e-4 · clip 1.0 · 엔트로피 0.05 · KL 0.05 · block grad 1/√k는
   **시드 0 파일럿 스윕**(4개 설정 × k4,k6)에서 고른 값이고, 3시드 평가에 시드 0이 포함된다. 설정별
   차이가 ±0.03~0.05(std와 동급)라 승리 3/4셀은 **작은 효과**다 → ADOPT가 아니라 CONDITIONAL.
   레시피 구성요소별 절제(스케일만/클립만/앵커만)는 하지 않았다.
2. **전제 검증의 측정 의존성**: 스텝 SNR 하락은 "스텝 간 raw grad-norm 변동"이고, fold SNR은 깊이
   의존성이 없다. 두 지표가 엇갈리므로 "고분산 전제 재현"은 지표를 명시한 조건부 주장이다. fold SNR은
   프롬프트 fold 16개×4(그룹 정규화 advantage 포함)로 계산했고, 프로브 32스텝마다(20스텝 간격) 1회라
   표본이 작다(시드별 27~90회).
3. **matched-FLOPs 비교의 구조적 불리**: 동일 파라미터에서 k=4/6은 스텝당 4~6배 비싸므로 matched-FLOPs에서
   스텝 수가 1/4~1/6(k1 600 vs k4 161 vs k6 109/라운드)이다. 게다가 SFT base도 matched-FLOPs라 루프의
   출발점이 낮다(0.516 vs 0.186/0.143). matched-rollouts(스텝 동일)에서도 k1이 앞서지만, 이는 "깊이가
   필요 없는 과제"라는 설계 한계와 겹친다. 다시 말해 이 실험은 "Grok 5 주장이 거짓"이 아니라
   **"이 과제·규모에서는 루프 이득을 만들지 못했다"**로만 읽어야 한다.
4. **ReAscent 구현의 한계**: 답이 1토큰이라 "on-policy" 상태 방문이 프롬프트 분포와 같아 퇴화한다
   (OPD = 고정 프롬프트에서 교사 soft-label CE). OPD 비중 20%는 임의값이고, OPD 직후 정확도가 전임자에
   미달한 것은 OPD 스텝이 적거나 KL 방향(교사→학생 CE) 때문일 수 있다. 그러나 예산·라운드 수·시드 전부에서
   naive에 졌고, naive에 정체 자체가 없었으므로 "정체 돌파" 주장을 지지할 증거는 없다.
5. **Part 2의 자명성**: exact-key 조회 카트리지가 1.000인 것은 store가 정답을 갖고 있으면 당연하다
   (핵심은 **0스텝**과 라우팅/버전필터 절제). 값이 키마다 무작위·유일해 혼동이 없고, reader는 MLP이며
   산술표는 144쌍 전부 학습(암기 가능)이다. "always-on" 절제의 정의(no abstain / all versions / 50/50 blend)는
   우리가 고른 조작화이므로 세 가지를 모두 보고했다. 3시드 변동은 사실 값·reader 초기화·배치 순서에서만 온다.
6. **지표 방향·게이트**: stale/forget은 낮을수록 좋으므로 claim에 `direction: lower`를 명시했다. 승리
   claim 16개 전부 수치 matched-FLOPs baseline과 worst-seed를 갖는다(게이트 ALLOW, block 0/warn 0).
   부정 결과도 claim으로 남겼다(REJECT_NO_WIN 11개, TIE 1개).
7. **재현성·위생**: 모든 수치는 `results/runs/`에서 `aggregate` 스테이지로 재생성되고 테스트 1000개가
   결과 파일 불변식·하이지엔(체크포인트 로컬 전용, 절대경로·PII·사설 지식 토큰 0)을 검사한다. 실행 시
   네트워크 0, 외부 리포 수정은 비공개 운영 로그 1줄 외 0.

## 한계와 다음 개선 (R52 후보)
1. **깊이가 진짜 필요한 과제**: in-context 함수 합성(포인터 추적)은 이 예산에서 SFT로 학습되지 않았다
   (k=1/4/6 모두 ~0.22, 파일럿 `pilots/pilot_hops.py`). 루프 스텝 임베딩·커리큘럼(1홉 SFT→3홉 RL)을 갖춘
   과제로 루프 이득을 다시 측정.
2. **진짜 on-policy OPD**: 다토큰 추론 답·다도메인 RSI 라운드(라운드마다 과제 이동)로 naive 정체를 실제로
   만든 뒤 ReAscent 재시험. 라운드당 OPD 비중·KL 방향·lr 스윕을 held-out 시드에서 선택.
3. **분산 추정량 자체의 개선**: RLOO/leave-one-out baseline, 드롭아웃 마스크 분산 등 명시적 분산 감소가
   루프 모델의 이득을 회복하는지(그리고 fold SNR을 진짜로 올리는지) 확인.
4. **더 많은 시드(5) + 부트스트랩 CI**, 레시피 구성요소별 절제(스케일/클립/앵커), 2-block 비루프 기준선.
5. **Sapience 확장**: 3홉 store 질의(연쇄 조회), 근접 키/부분 대체, 학습된 라우터 vs 규칙 라우터, store
   버전 압축(오래된 superseded 행 정리 비용).

**재현** (랩 폴더 기준, 로컬 CPU·네트워크 0):
```bash
cd r51-grok5-rl-sapience-lab
sh run_r51.sh      # Part 1 grid -> Part 2 grid -> aggregate -> summary -> matched-flops gate -> 1000 tests
```

**비용**: ₩0, 로컬 CPU, 네트워크 0, 외부 리포 수정 0, 저장된 가중치 0(체크포인트는 로컬 전용), PII 0, 사설 지식베이스 0.
