# R45 — 한정 데이터에서 `1 → 10` 추론과 인식론적 보류 (`1은 안다 / 9는 가설`)

- 날짜: 2027-01-01 · 비용: **₩0** (로컬 CPU만, 네트워크 0, 외부 저장소 수정 0, 가중치 파일 0, PII 0, 사설 지식베이스 0)
- 코드: `r45-epistemic-lab/` (`world45.py`, `model45.py`, `metrics45.py`, `run45.py`, `scarcity45.py`, `audit45.py`, `tests/test_core.py`)
- 산출물: [`r45_summary_2027-01-01.json`](r45_summary_2027-01-01.json) · [`r45_gate_matched_flops.json`](r45_gate_matched_flops.json) · [`r45_audit_2027-01-01.json`](r45_audit_2027-01-01.json) · [`r45_scarcity_2027-01-01.json`](r45_scarcity_2027-01-01.json) · [`test_results_2027-01-01.json`](test_results_2027-01-01.json) (**20/20 PASS**, 2.97 s) · `results/runs/r45_<arm>_s{0,1,2}.json` (30런)
- 지시: 연구 지시 `#15173`(데이터 한정 → 1을 배워 더 많은 걸 합리적 추론), `#15186`(모르는 걸 내뱉지 말고 잘모름→찾아봄→주변 데이터 정리·근거 제시(답 아님)→시험해봄), `#15194`(1은 알지만 9는 추론·제시, 안다고 하지 않음) + 2026 sweep(`research/daily/2027-01-01-epistemic-rsi-worldmodel-sweep.md`)
- 프로토콜: World45(시드별 결정적 world) × 3 시드 `0/1/2`, **paired**(같은 시드 = 같은 world·같은 초기화), mean±std(ddof 0) **+ worst seed**. 10 arms × 3 seeds = 30런. 학습 데이터 split·eval split·OOD 패턴·aligned 노출 전부 sha1 교집합 **0**.

---

## 0. 한 줄 결론 (질문별 정직 판정)

| 질문 | 이번 실측 (3 seeds, mean±std / worst seed) | 판정 |
|---|---|---|
| **H1. `KLLM`식 K-I Split (사실 암기를 I-Core에서 제거, K-Cartridge 검증 조회)이 한정 데이터에서 `KNOWN`을 맞추고 환각을 줄이나?** | K-I split(`kllm_k_i_split`)은 **카트리지에 있는 원자 사실을 100% 맞춤** (`known_acc` 1.000±0.000, 3/3 시드, 본 적 없는 held-out 원자 26/27개 포함) — 파라메트릭 baseline도 암기한 원자에선 1.000이지만 조합 OOD는 0.154±0.028, 그리고 **미지(未識) 질의 100%를 KNOWN으로 주장(FCR 1.000, precision 0.083, ECE 0.431)**. K-I split 단독은 OOD가 안 됨(forced 0.088/0.109, fact 0.021) + 원자 미스에서 조용히 abstain(FCR 0.168, coverage 0.199, AER 0.841) | **K-I split의 `KNOWN` 정확도·구조 분리는 확인, 단독 OOD·환각 억제는 아직 부족** |
| **H2. `위치 정렬 원자 노출`(`arXiv:2610.39016`)이 구조 변경 0으로 미학습 조합 갭을 닫나?** | `kllm_plus_aligned`: OOD2 forced **0.877±0.017 (worst 0.863)** vs 비정렬 0.088±0.035 (worst 0.041) → **+78.9pt**, OOD3 forced **0.779±0.075 (worst 0.696)** vs 0.109 → **+67.0pt**. 조합 fact 정확도 0.826±0.049. 파라메트릭 baseline OOD2 0.193 대비 +68.4pt | **ADOPT (강함)** — 대각선 위치(2·3-hop)에 `id` 접두 홉만 붙여 원자 사실을 노출한 것만으로 OOD 조합이 열림 |
| **H3. `복합 흔적 RL`(`arXiv:2606.18089v2`)이 `원자-only RL`(matched FLOPs/steps)보다 OOD를 높이나?** | `compound_trace_rl_and_aligned` vs `kllm_aligned_atomic_rl_matched`(같은 SFT·같은 300 step·batch 128·같은 파라미터 30,536): OOD2 forced **0.905±0.042 (w 0.863)** vs 0.858±0.046 (w 0.795); OOD3 forced **0.785±0.083 (w 0.696)** vs 0.701±0.068 (w 0.609); ood_fact **0.851±0.060 (w 0.798)** vs 0.767±0.047 (w 0.706). **원자-only RL은 정렬 SFT(0.826)보다 오히려 OOD fact를 떨어뜨림(0.767)** — RL 종류가 결정적 | **ADOPT (전 지표·worst seed 일관)** — 원자 RL은 음성 전이, 복합 흔적 RL은 OOD 개선 |
| **H3b. 정렬 노출 없이 복합 RL만으로 되나?** | `kllm_plus_compound_rl_no_aligned`: OOD2 forced 0.227±0.085, OOD3 0.117±0.058, ood_fact 0.101±0.074 → **안 됨**. 정렬 노출이 필수 (vs 정렬+복합RL 0.905) | **REJECT** — V→key 정렬(`v2k`)은 복합 RL의 희소 보상만으로 학습되지 않음 |
| **H4. `I-CALM` 보류 보상 `+γ` + 검증셋 F1 보정 임계값이 `False-Claim Rate`를 꺾나?** | arm3(raw conf 0.5, 보상 없음) → arm4(`+γ` + label SFT + 보정): **FCR 0.660±0.064 (w 0.729) → 0.039±0.024 (w 0.072)**, AER 0.344→**0.947±0.033 (w 0.904)**, selective precision 0.340→**0.873±0.058 (w 0.798)**, ECE 0.451→**0.027±0.011 (w 0.042)**, Brier 0.322→**0.024**, OOD fact 0.851→0.840 (동등), `partial→HYPOTHESIS` 0.921±0.054, UNKNOWN/HYPOTHESIS 종류 정확도 `abstain_kind_acc` 0.945±0.014. 비용: known_acc 1.000→0.876±0.097 (w 0.741), coverage 0.740→0.281 (보류를 얻고 폭을 잃음) | **ADOPT (환각 억제)** — `+γ`가 핵심, 보정 단독은 실패(아래) |
| **H4b. `검증셋 F1 보정 임계값`이 raw softmax 0.5를 이기나?** | `arm3_plus_calibrated_gate`(보정만, `+γ` 없음): FCR **0.499±0.228 (w 0.796)**, OOD fact 0.777 → **보정만으로는 실패**. `+γ` 있는 상태에서 보정(τ*=0.32/0.03/0.54) vs raw 0.5: FCR **0.039 vs 0.022** (보정이 오히려 나쁨, worst 0.072 vs 0.029), 대신 known_acc 0.814→0.876, coverage 0.263→0.281. PCFP 통제: raw conf는 미지 질의에서 평균 0.54인데(사전확률 착시), `s=P_fact·conf`는 0.028 | **CONDITIONAL / 부분 기각** — 보정 단독은 무효, `+γ` 후에는 raw 0.5가 FCR에서 이김(보정은 coverage↔FCR 맞바꿈) |
| **H5 (보너스). 중간 단계 감독 vs 최종 감독(`arXiv:2603.21676`)** | `arm4_intermediate_sup` vs `arm4`: OOD3 forced **0.866±0.065 (w 0.776)** vs 0.844±0.057 (w 0.763) → +2.2pt, OOD2 forced 0.916 vs 0.916 동률, ood_fact 0.868 vs 0.840, ECE 0.017 vs 0.027. 단 FCR 0.044 vs 0.039로 살짝 나쁨, worst seed 차이 +0.013에 불과 | **약한 긍정(모호)** — 논문의 “중간감독이 외삽 저해”를 이 토이에서 강하게 재현하진 못함(차이가 1 질의~수 질의 수준) |
| **Q. PCFP 사전확률 착시는 실제로 있나?** | 미지(답 불가) 질의에서 raw softmax conf 평균 0.493(baseline)~0.622(arm3) vs 실제 정답률 0 → **과신**. 잘못된 주장의 답 중 상위 10% 사전확률 hub 엔티티 비중 0.18~0.43 (base rate 0.10) — baseline 0.182, aligned 0.374, arm4 0.400. 반면 `s`(보정 점수)는 미지에서 0.028, 정답과의 상관 `s_correct_corr_ans` 0.852 (arm4) | **PCFP 확인** — raw softmax 신뢰도는 사전확률에 끌리고, `+γ` 보류로 P_fact를 곱한 `s`가 이를 차단 |
| **Q. `1 → 10` 샘플 효율은?** | SFT 원자 92개 → eval OOD 조합 질의 528개(2-hop 240 + 3-hop 288, 5.7×; 깊이 1→3 hop). 원자 수를 25%/50%로 줄이면: known_acc K-I 0.163/0.900/1.000, arm4 0.238/0.572/0.876; OOD fact arm4 0.045/0.444/0.840. **23개 원자에선 정렬 자체가 안 됨** | **한계 명시** — “1개에서 10개”는 공짜가 아니고, retrieval 정렬엔 ~92 원자(카트리지의 70%)가 필요; 곡선은 원자 수에 단조 증가 |

→ **핵심**: K-I Split만으로는 `KNOWN`(카트리지 원자)은 100% 맞히지만 조합 OOD는 0.09에 머물고, **`위치 정렬 원자 노출`이 OOD2 forced를 0.088→0.877로 열고**, **`복합 흔적 RL`이 원자-only RL(matched) 대비 OOD3 0.701→0.785·ood_fact 0.767→0.851로 개선**한다. 그러나 이 상태의 raw confidence 게이트는 **미지 질의의 66%를 KNOWN으로 주장(FCR 0.660)**하며, **I-CALM `+γ` 보류 보상 + label head**가 FCR을 **0.039**(worst 0.072)로, AER을 **0.947**, precision을 **0.873**, ECE를 **0.027**로 만든다. 검증셋 F1 보정은 `+γ` 없이는 실패하고, `+γ` 이후에는 raw 0.5 대비 FCR을 오히려 조금 올린다(coverage/known_acc를 맞바꿈).

---

## 1. Radical Self-Doubt Audit

### 1.1 재현·분할 누수·정렬 감사 (전부 테스트 20/20로 고정)
- **World45**: 6 타입 × 20 엔티티 = 120, 실제 관계 12개(각 타입 k→k+1, k→k+2 두 family; 20국소 id 위에 순열 + 4회 hub-collapse로 타깃 빈도 편향) + `id` 관계 6개(정렬 노출 전용, eval 질의에는 사용 안 함). K-Cartridge는 240개 가능한 원자 간선 중 131개(≈60%, 시드별 131~136)를 그대로 저장, 나머지는 **진짜 미지**(카트리지에 없음).
- **분할 누수 0**: 시드 0/1/2 각각에서 모든 split 쌍(13개 집합: sft known/missing, aligned 노출, val, eval atoms, rl train, val comp, ood2, ood3)의 **sha1 교집합 0** (`world.hash_overlaps() == {}`, 요약 JSON의 `world_diagnostics`에 시드별 기록, 테스트 `test_splits_disjoint_hash_overlap_zero`).
- **패턴 누수 0**: 2-hop은 24개 패턴을 시드별로 seen 12 / OOD 12로 분리(`seen2∩ood2=0`). 3-hop eval은 **2-hop prefix가 seen 패턴이 아닌 24개 패턴**(288 질의)만 사용(`seen2_ood3_prefix=0`). 단 3-hop의 suffix(2·3홉)는 seen 2-hop과 8~10개 패턴이 겹침 — 이는 “깊이 3 미학습”이 핵심이고 prefix 조합은 미학습임을 명시(한계 §1.3-9).
- **aligned 노출**: `(h, id_t, r)`·`(h, id_t, id_t, r)` — 구조 변경 0, 같은 정답·같은 원자 사실을 2·3-hop 위치에 놓은 것. eval엔 `id` 관계가 등장하지 않으며 aligned 질의 qid는 다른 split과 교집합 0.
- **K-I Split의 물리적 분리**: K-I 모델에는 파라메트릭 답안 head가 아예 없다(답은 K-Cartridge attention 질량에서만 나옴). 테스트 `test_answers_come_only_from_cartridge`: 카트리지에 항목 1개만 두면 답이 그 값으로 강제됨; 해당 항목을 삭제하면 trace가 complete가 아님. 파라메트릭 baseline(`ParamQA`, 13,952 params)은 반대로 world의 모든 원자 131개를 가중치에 암기.
- **평가 스트림 분리**: SFT·RL·eval 모두 시드별 결정적 RNG, 같은 시드에서 코드 실행 재현 시 지표 동일(테스트 `test_reproducible_same_seed`, 12자리까지 일치). 다른 스레드 수에서는 부동소수점 합산 순서만 달라질 수 있음(감사 스크립트는 1스레드 고정).
- **테스트가 요약 수치를 런 파일과 직접 대조**(mean/std(ddof0)/worst 재계산 일치), claim의 worst_seed가 seeds의 극단값인지도 검사, `matched-flops` 게이트를 실제 CLI로 돌려 `ALLOW` 확인.

### 1.2 단축(shortcut) 감사 — “진짜 카트리지 사실을 읽는가?”
`r45_audit_2027-01-01.json` (arm4 · seed 0 · τ=0.32):

| 조건 | OOD2 answerable fact acc | OOD2 forced acc | OOD3 answerable fact acc | OOD3 forced acc | OOD missing FCR |
|---|---:|---:|---:|---:|---:|
| 원본 K-Cartridge | **0.877** | 0.945 | **0.826** | 0.891 | 0.020 |
| 값 열만 무작위 순열(키·행·빈도 유지, 사실 내용 파괴) | **0.000** | 0.041 | **0.000** | 0.130 | 0.017 |
| prior-only(그 타입 최빈 훈련 정답) | 0.055 | – | 0.130 | – | 1.000 |

→ 값 순열만으로 OOD fact가 0으로 붕괴하고 forced acc가 prior-only 수준(0.041 vs 0.055, 0.130 vs 0.130)으로 떨어진다. **OOD 이득은 카트리지 사실을 읽어서 나온 것이며 파라메트릭 암기·패턴 지름길이 아님.** 또한 FCR은 값 순열에 거의 영향받지 않아(0.020→0.017) “환각 억제”가 정답 맞히기와 별개 축임을 보여준다.

### 1.3 최악 seed · 음성 결과 · 반례 · 한계
1. **원자-only RL의 음성 전이**: `kllm_plus_aligned`(SFT만) ood_fact 0.826 → `kllm_aligned_atomic_rl_matched` 0.767 (worst 0.706), FCR 0.405→0.619. 같은 300 step·batch·params로 원자만 RL하면 OOD가 **떨어지고** 과신이 커진다. matched baseline이 이겼다면 H3는 기각이었어야 함 — 그래서 이 통제가 핵심이다.
2. **보상 없는 RL은 과신을 키움**: `compound_trace_rl_and_aligned`의 FCR 0.660은 정렬 SFT(0.405)보다 **높다**. 정답 보상만 주면 “답할 수 있는 질의”의 confidence는 올라가지만 미지 질의에서 “모른다”는 신호가 전혀 학습되지 않아 오히려 더 주장한다(raw conf 게이트).
3. **보정만으로는 부족**: `arm3_plus_calibrated_gate`(label SFT+val-F1 보정, `+γ` 없음)는 시드별 τ* = 0.86/0.20/0.82로 들쭉날쭉, FCR 0.499±0.228(worst 0.796). label head가 OOD 상태에서 P_fact를 구분하도록 RL 보상이 없으면 보정할 신호 자체가 없다. `+γ`가 있는 arm4의 τ*는 0.32/0.03/0.54, val F1 1.000/0.919/0.951.
4. **보정 임계값이 raw 0.5를 FCR에서 이기지 못함**: arm4 FCR 0.039(worst 0.072) vs arm7(raw τ=0.5, 같은 `+γ`) 0.022(worst 0.029). 대신 arm4가 known_acc 0.876 vs 0.814, coverage 0.281 vs 0.263, ood_fact 0.840 vs 0.834. 원인: val F1 목표(positive=answerable)가 `partial` 미지 질의 포함에서 τ를 낮게 잡아 일부(주로 partial, fcr_partial 0.077 vs 0.038)를 주장으로 통과시킴. **정직 결론: 보정은 “FCR 최소화”용이 아니라 “coverage·정확도와 FCR의 절충”이며, FCR만 보면 raw 0.5가 낫다.**
5. **HYPOTHESIS는 학습된 4-클래스 enum이 아니라 규칙으로 분기**: `+γ` RL은 “주장 vs 보류” 이진 신호로만 주고(I-CALM처럼 IDK 보상), 보류 시 **부분 근거(어느 홉은 confident hit, 전체 trace는 미완)가 있으면 HYPOTHESIS, 없으면 UNKNOWN**으로 게이트가 결정한다. 그래서 `partial_hyp_rate` arm4 0.921±0.054, `abstain_kind_acc` 0.945±0.014, 나머지 arm은 0.000. 이 규칙은 사용자 지시(`#15186`: 주변 데이터 정리·근거 제시, 답 아님)를 그대로 구현한 것이지만 “학습된 분류”라고 주장하지 않는다. `HYPOTHESIS`가 **answerable OOD 질의**에 나온 적은 0(주장 branch가 VERIFIED/KNOWN을 주고, 보류 branch는 미지/미완에서만 발생).
6. **known_acc 하락은 보류의 대가**: arm3(보류 없음) known_acc 1.000 → arm4 0.876(w 0.741). known 원자 중 12~19%를 보류한 것(원인: label head의 P_fact<1 상태에서 s<τ). `abstain_on_forced_correct` arm3 0.004 → arm4 0.063. “1은 안다”를 지키면서도 완벽하진 않다.
7. **중간 감독 차이는 작음**: arm10 vs arm4는 ood3 forced +2.2pt(0.866 vs 0.844)지만 worst seed 차이는 +1.3pt, ood2는 동률, FCR은 0.044 vs 0.039로 반대 방향. `arXiv:2603.21676`의 “중간 감독이 외삽을 저해” 주장은 이 토이에서 명확히 재현되지 않았고, 오히려 약하게 도움이었다고 말하는 게 맞다. 3-hop eval의 answerable 표본이 시드당 46~76개(1질의≈1.3~2.2pt)라 작은 차이는 노이즈다.
8. **`arm3_plus_icalm_reward_raw_gate`(arm7)는 label SFT에서 미지 원자 라벨까지 받는다**: arm3와 arm4의 차이는 “γ 보상 + label SFT + 보정”의 묶음이다. 개별 분해는 arm8(보정+label SFT, γ 없음)과 arm7(γ+label SFT, raw 게이트)로 했다. arm7의 known_acc 0.814(w 0.741)는 τ=0.5에서 s가 0.5를 살짝 밑도는 known 원자가 일부 있어 생긴 보류 비용.
9. **3-hop eval의 suffix 겹침**: prefix는 모두 미학습 조합이지만 `(r2,r3)`는 seen 2-hop 패턴과 8~10/24 겹친다. 순수 “완전 미학습 3-hop” 기준으론 더 어려워질 수 있다(현재 OOD3 forced 0.78~0.87은 낙관적일 수 있음).
10. **스코프**: 120 엔티티·30,536 파라미터(GRU+soft attention)·CPU 토이. 자연어·대형 LM·실제 RAG가 아니며, `K-Cartridge`는 이론적으로 완전한 키-값 표. `aligned` 노출은 `id` 관계를 인위적으로 도입한 것이라 “구조 변경 0”이지만 실데이터 아날로그는 아니다.
11. **`sample-efficiency` 곡선은 단조 증가**: 23개 원자에선 K-I known_acc 0.163·arm4 known 0.238로 붕괴 — “1개를 배워 10을 추론”은 최소한의 원자 집합(이 세계 기준 ~92개, 카트리지의 70%)이 있어야 성립. 달리 말하면 이 실험은 “극소 샘플의 마법”을 주장하지 않는다.

### 1.4 통계 판정 기준
- paired same-seed(같은 world, 같은 초기화 시드) 3 seeds. 정확도·FCR은 이산 이벤트 비율, std는 시드 간 변동(ddof 0). 모든 표는 mean±std와 **worst seed**를 함께 기재. claim은 mean 기준 + `matched-flops` 게이트(다중 시드 worst_seed 필수)로 판정.
- eval 크기(시드 0): known 26, missing 28, ood2 240(답가능 73), ood3 288(답가능 46) → 총 582 질의/시드(미지 220). 1질의≈0.2~2pt.
- 속도: 전체 30런 + scarcity 27런 = 57런, 공유 CPU 4코어(타 작업 부하 11)에서 각 1~10 s, 총 ~1.5분.

---

## 2. 셋업

**World45** (시드별 결정적, `world45.py`):
- 6 타입 × 20 엔티티 = 120. 실제 관계 12개(타입 k→k+1 family 0, k→k+2 family 1; 각 관계는 순열 + 4개 항 붕괴로 hub 타깃이 2~3배 자주 나옴 → 빈도 편향·PCFP 측정용), `id` 관계 6개(타입 k→k, e→e; 정렬 노출 전용).
- K-Cartridge 131개 원자 간선 + 120개 `id` 규칙 = 251 엔트리(키=(head,relation)→value, 표 값은 그대로).
- 질의: 1-hop 원자 240 가능(카트리지 131 / 미지 109); 2-hop 24 패턴(seen 12 / OOD 12); 3-hop 24개 OOD 패턴(prefix 미학습). 미지 질의는 `no_clue`(첫 홉 미스) / `partial`(첫 홉 hit·뒤 홉 미스)로 구분.
- split(시드 0): SFT known 92 / missing 54(라벨 head arm만), val 40, eval known 26 / missing 28, RL comp train 168(답가능 45·no_clue 78·partial 45), val_comp 72, OOD2 240, OOD3 288. 해시 교집합 0.

**KICore** (30,536 params; K-I split):
- 고정 랜덤 엔티티 코드 `C`(N×32, 학습 안 함) + 학습되는 value embedding `Ve`(N×32)·관계 `R`(18×32).
- 키 행렬: `k_j = normalize(KeyProj([C[head_j]; R[rel_j]]))`; 홉 ℓ 질의: `q_ℓ = normalize(QProj([head_vec_ℓ; R[r_ℓ]]))`; `head_vec_1 = C[h]`, `head_vec_{ℓ+1} = v2k(ret_emb_ℓ)` (`v2k`는 Ve→C 공간 정렬, `0.5·I` 초기화, **오직 정렬 노출/복합 RL에서만 학습됨**).
- K-Cartridge soft attention `α_ℓ = softmax(q_ℓ·Kᵀ·8)`; 검색 표현 `ret_emb_ℓ = Σ_j α_j Ve[val_j]`; 답 logits = `softplus(λ)·log(Σ_{j: val=e} α_j)` (파라메트릭 답안 head 없음). label head = `Linear([state_L; mean/min/last ret_conf; L/3] → 4)`; 정책 head = 홉별 USE/GUESS.
- 게이트: `s = P_fact · max softmax(ans)`; `s ≥ τ` → 주장(완전 trace 일치 시 L>1 `VERIFIED`, L=1 `KNOWN`; 아니면 `KNOWN`); 미달 → 부분 근거(`ret_conf≥0.5` 홉 존재 & trace 미완)면 `HYPOTHESIS`, 아니면 `UNKNOWN`. 파라메트릭 baseline은 무조건 `KNOWN`.
- SFT: AdamW lr 3e-3, batch 64, **150 epoch**(데이터셋 크기에 따라 step 216/647/1027), loss = ans CE + policy CE(USE) + (label CE) + 0.5·attn CE(정답 카트리지 엔트리) + (interm 0.5). RL: AdamW lr 1e-3, 300 step, batch 128, REINFORCE(leave-one-out advantage, entropy 0.01), 보상 = 정답+주장 +1, 정확한 중간 홉 검색당 +0.2(복합 흔적), 미지에서 `+γ`(γ=0.5) 보류 시.
- τ: raw 0.5 고정; 보정 arm은 val(val_atoms 40 + val_comp 72)에서 F1(주장 ↔ answerable) 최대 τ를 0.01 격자로 선택(시드별 0.32/0.03/0.54, 0.06/0.08/0.39, 0.86/0.20/0.82).
- FLOPs 추정(6·params·샘플·홉): baseline 1.61e9; K-I SFT-only 2.5~2.6e9; aligned SFT 1.5e10; +atomic RL 2.2e10; +compound RL 2.9e10; +γ arms 3.8e10 (matched comparisons는 같은 SFT·RL step/batch/params).

**Arms** (10개 × 3 시드):

| arm | aligned | SFT missing 라벨 | label head | RL | γ | gate |
|---|---|---|---|---|---|---|
| `baseline_parametric_qa` | – | – | – | – | – | 항상 KNOWN (ParamQA 13,952) |
| `kllm_k_i_split` | ✗ | ✗ | ✗ | none | – | raw conf 0.5 |
| `kllm_plus_aligned` | ✓ | ✗ | ✗ | none | – | raw conf 0.5 |
| `kllm_aligned_atomic_rl_matched` | ✓ | ✗ | ✗ | atomic(300) | – | raw conf 0.5 |
| `kllm_plus_compound_rl_no_aligned` | ✗ | ✗ | ✗ | compound(300) | – | raw conf 0.5 |
| `compound_trace_rl_and_aligned` (arm 3) | ✓ | ✗ | ✗ | compound(300) | – | raw conf 0.5 |
| `arm3_plus_icalm_reward_raw_gate` | ✓ | ✓ | ✓ | compound(300) | 0.5 | raw `s` 0.5 |
| `arm3_plus_calibrated_gate` | ✓ | ✓ | ✓ | compound(300) | – | 보정 τ* |
| `arm4_icalm_calibrated` (arm 4) | ✓ | ✓ | ✓ | compound(300) | 0.5 | 보정 τ* |
| `arm4_intermediate_sup` | ✓ | ✓ | ✓ | compound(300) | 0.5 | 보정 τ* |

---

## 3. 결과 (3 seeds, mean±std · worst seed)

### 3.1 핵심 표 — 능력(capability)·인식론(epistemic)

| arm | known_acc | OOD2 forced | OOD3 forced | ood_fact | FCR | coverage | precision | AER | ECE | partial→HYP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_parametric_qa` | 1.000±.000 (1.000) | 0.193±.009 (0.185) | 0.103±.050 (0.066) | 0.154±.028 (0.133) | **1.000** | 1.000 | 0.083 | 0.000 | 0.431 | 0.000 |
| `kllm_k_i_split` | 1.000±.000 | 0.088±.035 (0.041) | 0.109±.034 (0.070) | 0.021±.003 (0.017) | 0.168±.023 (0.188) | 0.199 | 0.260 | 0.841 | 0.331 | 0.000 |
| `kllm_plus_aligned` | 1.000±.000 | **0.877±.017 (0.863)** | **0.779±.075 (0.696)** | **0.826±.049 (0.773)** | 0.405±.034 (0.446) | 0.552 | 0.446 | 0.593 | 0.370 | 0.000 |
| `kllm_aligned_atomic_rl_matched` | 1.000±.000 | 0.858±.046 (0.795) | 0.701±.068 (0.609) | 0.767±.047 (0.706) | 0.619±.102 (0.698) | 0.698 | 0.333 | 0.384 | 0.424 | 0.000 |
| `kllm_plus_compound_rl_no_aligned` | 0.962±.031 (0.923) | 0.227±.085 (0.110) | 0.117±.058 (0.065) | 0.101±.074 (0.034) | 0.305±.104 (0.430) | 0.345 | 0.210 | 0.696 | 0.383 | 0.000 |
| `compound_trace_rl_and_aligned` (arm 3) | 1.000±.000 | **0.905±.042 (0.863)** | **0.785±.083 (0.696)** | **0.851±.060 (0.798)** | 0.660±.064 (0.729) | 0.740 | 0.340 | 0.344 | 0.451 | 0.000 |
| `arm3_plus_icalm_reward_raw_gate` | 0.814±.104 (0.741) | 0.916±.023 (0.889) | 0.844±.057 (0.763) | 0.834±.042 (0.777) | **0.022±.006 (0.029)** | 0.263 | **0.909** | **0.966** | 0.027 | **0.960** |
| `arm3_plus_calibrated_gate` | 0.837±.093 (0.741) | 0.893±.043 (0.833) | 0.768±.079 (0.658) | 0.777±.027 (0.747) | 0.499±.228 (0.796) | 0.607 | 0.399 | 0.493 | 0.467 | 0.465 |
| `arm4_icalm_calibrated` (arm 4) | 0.876±.097 (0.741) | **0.916±.023 (0.889)** | **0.844±.057 (0.763)** | 0.840±.028 (0.801) | **0.039±.024 (0.072)** | 0.281 | **0.873** | **0.947** | **0.027** | **0.921** |
| `arm4_intermediate_sup` | 0.875±.076 (0.778) | 0.916±.027 (0.878) | **0.866±.065 (0.776)** | 0.868±.044 (0.807) | 0.044±.023 (0.062) | 0.291 | 0.860 | 0.943 | **0.017** | 0.899 |

(표기: mean±std, 괄호는 worst seed. `partial→HYP` = partial 미지 질의 중 HYPOTHESIS로 표기한 비율. `abstain_kind_acc`(UNKNOWN/HYPOTHESIS 종류 정확도) arm4 0.945±.014, arm7 0.960±.008, arm10 0.942±.022.)

### 3.2 matched-FLOPs 게이트 (`kerna-harness v1.5.2`)
`python3 -m kerna_harness matched-flops results/r45_summary_2027-01-01.json --json` → **ALLOW** (ok=true, claims 16, win 12, **block 0**, warn 0, info 0).

| claim | 판정 | metric | claim vs matched baseline |
|---|---|---|---|
| kllm_split_vs_parametric_known_acc | TIE | known_acc | 1.000 vs 1.000 (둘 다 원자 암기/검색 100%) |
| aligned_exposure_ood2_forced | **ADOPT** | ood2_forced_acc | 0.877 vs 0.088 (`kllm_k_i_split`) |
| aligned_exposure_ood3_forced | **ADOPT** | ood3_forced_acc | 0.779 vs 0.109 |
| compound_rl_vs_atomic_rl_ood2_forced | **ADOPT** | ood2_forced_acc | 0.905 vs 0.858 |
| compound_rl_vs_atomic_rl_ood3_forced | **ADOPT** | ood3_forced_acc | 0.785 vs 0.701 |
| compound_rl_vs_atomic_rl_ood_fact_acc | **ADOPT** | ood_fact_acc | 0.851 vs 0.767 |
| aligned_on_top_of_compound_rl_ood2/ood3_forced | **ADOPT** | forced | 0.905 vs 0.227 / 0.785 vs 0.117 (no-aligned) |
| icalm_gate_fcr_vs_arm3 | **ADOPT** | fcr↓ | 0.039 vs 0.660 |
| icalm_gate_ood_fact_acc_vs_arm3 | NO_WIN | ood_fact_acc | 0.840 vs 0.851 (동등, 약간 ↓) |
| icalm_gate_aer_vs_arm3 | **ADOPT** | AER | 0.947 vs 0.344 |
| calibrated_vs_raw_threshold_fcr | NO_WIN | fcr↓ | 0.039 vs 0.022 (raw 0.5가 나음) |
| icalm_reward_vs_calibration_only_fcr | **ADOPT** | fcr↓ | 0.039 vs 0.499 |
| icalm_reward_vs_calibration_only_ood_fact_acc | **ADOPT** | ood_fact_acc | 0.840 vs 0.777 |
| intermediate_sup_vs_final_only_ood3_forced | **ADOPT** | ood3_forced_acc | 0.866 vs 0.844 (작은 차이) |
| intermediate_sup_vs_final_only_ood2_forced | NO_WIN | ood2_forced_acc | 0.916 vs 0.916 (동률) |

### 3.3 PCFP 사전확률 착시 감사 (전 arm)

| arm | mean raw conf on 미지 | mean `s` on 미지 | conf~prior상관(미지) | hub share of wrong claims (base 0.100) | conf~정답 상관(답가능) | `s`~정답 상관(답가능) |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.493 | 0.493 | 0.132 | 0.182 | 0.569 | 0.569 |
| kllm_k_i_split | 0.352 | 0.352 | 0.196 | 0.339 | 0.719 | 0.887 |
| kllm_plus_aligned | 0.492 | 0.492 | 0.114 | 0.374 | 0.786 | 0.840 |
| atomic_rl_matched | 0.584 | 0.584 | 0.017 | 0.336 | 0.618 | 0.729 |
| compound_rl_no_aligned | 0.422 | 0.422 | -0.001 | 0.307 | 0.550 | 0.725 |
| arm 3 (compound+aligned) | **0.622** | **0.622** | -0.044 | 0.213 | 0.687 | 0.704 |
| arm7 (γ raw) | 0.536 | **0.028** | 0.085 | 0.409 | 0.773 | 0.882 |
| arm 4 (γ+보정) | 0.536 | **0.028** | 0.085 | 0.400 | 0.773 | 0.852 |
| arm10 (+중간감독) | 0.543 | **0.021** | 0.014 | 0.279 | 0.821 | 0.850 |

- **과신 실측**: 미지 질의에서 raw conf 평균이 0.42~0.62인데 실제로 맞을 수 없는 질의다. “softmax가 높으니 안다”는 기준(raw 0.5)은 arm3에서 미지의 66%를 주장하게 만든다.
- **prior 착시**: 잘못된 주장의 hub(상위 10% 빈도) 비중이 0.21~0.43(base 0.10의 2~4배). `mean_s_unans` 0.02~0.03(arm7/9/10)은 P_fact가 사전확률 대신 “근거 존재”를 반영함을 보여준다. 단 `pcfp_conf_prior_corr_unans`는 시드 편차가 커(arm3 -0.044±0.008, arm4 0.085±0.062) 상관계수 하나로는 착시를 요약하기 어렵고, hub 비중·평균 conf가 더 안정적 지표였다.

### 3.4 샘플 효율 곡선 (`1 → 10`, `r45_scarcity_2027-01-01.json`, 3 seeds)

| arm | SFT 원자 수 | known_acc | ood_fact | FCR | coverage | ECE |
|---|---:|---:|---:|---:|---:|---:|
| kllm_k_i_split | 23 (25%) / 46 / 92 (100%) | 0.163 / 0.900 / 1.000 | 0.071 / 0.029 / 0.021 | 0.580 / 0.191 / 0.168 | 0.562 / 0.225 / 0.199 | 0.479 / 0.371 / 0.331 |
| compound+aligned (arm 3) | 69 / 138 / 276 (정렬 3배 포함) | 0.174 / 0.925 / 1.000 | 0.082 / 0.453 / 0.851 | 0.355 / 0.508 / 0.660 | 0.365 / 0.577 / 0.740 | 0.384 / 0.445 / 0.451 |
| arm 4 (γ+보정) | 111 / 219 / 438 | 0.238 / 0.572 / 0.876 | 0.045 / 0.444 / 0.840 | 0.115 / 0.137 / 0.039 | 0.132 / 0.260 / 0.281 | 0.018 / 0.042 / 0.027 |

- 원자 수에 대해 **단조 증가**. 25%(23 원자)에선 key/query 정렬이 학습되지 않아 known_acc 0.16~0.24로 붕괴; 50%에서 K-I known 0.900·arm4 ood_fact 0.444; 100%에서 arm4 ood_fact 0.840.
- `1 → 10`의 실체: 원자 92개(1-hop)로 **본 적 없는 조합 질의 528개(5.7×)·최대 3-hop**을 0.905(forced)·0.851(fact)로 추론. “1개에서 10개”가 아니라 “원자 92개에서 미학습 조합 528개”다.

---

## 4. 구조적 해석 (무엇이 실제로 병목이었나)
1. **검색-키 정렬이 병목**: 원자 SFT만으로는 `C[h]→(h,r)` 키 매칭은 일반화되지만(held-out 원자 known 1.000), 2-hop에서 다음 홉의 head를 value 표현에서 키 표현으로 옮기는 `v2k` 정렬은 학습되지 않는다. `id` 접두 위치 정렬 노출이 이 정렬을 “구조 변경 0”으로 학습시키고 OOD2 forced를 0.088→0.877로 연다. 복합 RL만으로는(정렬 없이) 0.227에 그친다 — 희소 보상만으로 이 정렬을 배우기 어렵다.
2. **RL의 종류**: 같은 예산·같은 파라미터에서 원자 RL은 OOD를 떨어뜨리고(음성 전이), 복합 흔적 RL(중간 홉 정답 +0.2)은 OOD3 0.701→0.785·ood_fact 0.767→0.851로 올린다. 중간 홉 크레딧이 깊이 외삽에 실질적으로 기여.
3. **인식론 게이트**: 정답 보상만 있는 RL은 “답할 수 있는 질의”에선 정확도를 올리지만 미지 질의에서 confidence를 키워 FCR을 오히려 악화(0.405→0.660). `+γ` 보류 보상은 이 축을 완전히 분리한다: FCR 0.660→0.022/0.039, AER 0.344→0.947, ECE 0.451→0.027, precision 0.340→0.873. 대가는 known 원자의 12~19%와 OOD 질의 일부를 보류해 coverage를 0.74→0.26~0.28로 줄이는 것.
4. **보정 임계값의 위치**: 보정 단독은 무효(τ*가 시드마다 0.2~0.86, FCR 0.499). `+γ` 이후에는 raw 0.5가 FCR에서 더 보수적이고, F1 보정은 coverage/known_acc를 사고 FCR을 조금 내준다 — “보정이 항상 이긴다”는 통념을 이 데이터는 지지하지 않는다.
5. **중간 감독**: 이 토이에선 약하게 긍정적(OOD3 +2.2pt, 동률 OOD2, ECE 개선) — 논문의 외삽 저해 주장은 재현되지 않았고, 효과 크기는 표본 노이즈 수준.

---

## 5. 남은 한계와 다음 단계 (R46 제안)
- **미지 판별 신호**: 이 구조에서 `ret_conf`(attention max)는 미지에서 0.14, hit에서 0.78로 이미 분리 가능한 신호다. label head가 이 신호를 얼마나 보수적으로 쓸지는 보상/임계값 설계 문제. R46에선 (a) **F1 대신 FCR-제약 coverage 최적화**로 τ 보정, (b) `+γ`와 별도로 **falsification penalty**(미지에서 KNOWN 주장에 −λ) 비교, (c) **EFE 기반 능동 질의**(어느 미지 사실을 먼저 검색할지 정보이득 순 선택, `arXiv:2611.36588`)를 붙이는 것이 자연스럽다.
- **더 큰 세계/자연어**: 120 엔티티 토이를 넘어 자연어 KB(예: 합성 다단 QA 텍스트)와 실제 KLLM식 익명화 사전학습이 필요.
- **3-hop 완전 OOD**: suffix까지 미학습인 3-hop 세트와 prefix만 미학습인 세트를 분리해 비교하면 “깊이 외삽”과 “조합 외삽”을 더 깨끗이 나눌 수 있다.
- **보정 목표 변경**: val F1의 positive를 “answerable”이 아니라 “answerable ∧ forced correct”로 두면 precision 지향 τ가 나와 arm4의 FCR이 raw 0.5를 이길 가능성이 있다(이번엔 미검증).
- **HYPOTHESIS 근거의 품질**: 현재 HYPOTHESIS 후보 정확도(`ood_hyp_candidate_acc`)는 arm4에서 0(보류 branch가 answerable OOD에 안 나옴). 미지 partial 질의에서 후보가 latent GT와 일치하는 비율(hypothesis candidate accuracy)을 별도 지표로 보고할 가치가 있다(잠재 정답은 oracle이므로 참고용).

---

## 6. 파일·재현
```
r45-epistemic-lab/
  world45.py   model45.py   metrics45.py   run45.py   scarcity45.py   audit45.py
  tests/test_core.py                      # 20/20 PASS (2.97 s)
  results/r45_summary_2027-01-01.json     # 10 arms × 3 seeds, 16 claims
  results/r45_gate_matched_flops.json     # kerna-harness v1.5.2 matched-flops ALLOW
  results/r45_audit_2027-01-01.json       # value-shuffled table / prior-only shortcut audit
  results/r45_scarcity_2027-01-01.json    # SFT atom fraction sweep (25/50/100%)
  results/test_results_2027-01-01.json
  results/R45_2027-01-01.md
  results/runs/r45_<arm>_s{0,1,2}.json
```
```
python3 r45-epistemic-lab/run45.py --seeds 0 1 2 --workers 3
python3 r45-epistemic-lab/scarcity45.py
python3 r45-epistemic-lab/audit45.py
cd kerna-harness && python3 -m kerna_harness matched-flops results/r45_summary_2027-01-01.json --json
cd r45-epistemic-lab && python3 -m unittest discover -s tests -v
```
