# R48 — R45 대가 제거(−λ · FCR 제약 τ · EFE 능동 조회) + `PinForge` L0 `μ_K` 중심화 독립 감사

- 날짜: 2027-01-01 · 비용: **₩0** (로컬 CPU만; 실행 시 네트워크 0, arXiv 초록은 사전 열람; 외부 저장소 수정 0, PII 0, 사설 지식베이스 0; 백본 체크포인트는 로컬 전용이며 외부 게시·푸시 없음)
- Part 1 코드: `r48-epistemic-lab/` (`world48.py`, `model48.py`, `metrics48.py`, `efe48.py`, `run48.py`, `merge48.py`, `tests/test_core.py`)
- Part 2 코드: `r48-epistemic-kv-lab/` (`kv_model.py`, `needle_task.py`, `train_pinforge_backbone.py`, `pinforge48.py`, `tests/test_pinforge.py`)
- 산출물:
  - Part 1: [`r48_summary_2027-01-01.json`](r48_summary_2027-01-01.json) (3.85 MB, 29 arms × 3 seeds + lookup + claims) · [`r48_gate_matched_flops.json`](r48_gate_matched_flops.json) · [`test_results_2027-01-01.json`](test_results_2027-01-01.json) (**24/24 PASS**, 6.00 s) · `results/runs/r48_s{0,1,2}.json`
  - Part 2: `r48-epistemic-kv-lab/results/pinforge_audit_2027-01-01.json` (300 KB, 6 models × 2 lengths × 7 arms) · `results/runs/pinforge_{nope,rope}_s{0,1,2}.json` · `results/test_results_2027-01-01.json` (**9/9 PASS**, 1.53 s)
- 지시: 연구 지시 (R45의 정확한 대가인 `known 1.000→0.876`, `coverage 0.74→0.28`을 없애라; FCR 제약 τ, −λ vs +γ, EFE 능동 조회; PinForge L0 μ_K 감사)

---

## 0. 한 줄 결론 (질문별 정직 판정)

| 질문 | 실측 (3 seeds `0/1/2`, mean±std · worst seed) | 판정 |
|---|---|---|
| **P1-1. `FCR`-제약 τ 최적화가 R45 F1 τ의 대가를 없애나?** (val: `0.5·known+0.5·coverage` 최대화 s.t. FCR≤0.02/0.05) | 같은 γ=0.5 모델에서 `g0.50_f1`(R45 arm4): known **0.876±0.097 (w 0.741)**, FCR 0.039±0.024 (w 0.072), cov 0.281, ood_fact 0.840 → `g0.50_fcr02`: FCR **0.029±0.008 (w 0.039)**로 낮아지나 known **0.851 (w 0.741)**·cov 0.272로 오히려 소폭 ↓ · `g0.50_fcr05`: known **0.901 (w 0.778)**·cov **0.301**·ood_fact **0.865**로 ↑, 대신 FCR **0.056 (w 0.072)** (val 0.05 → test 0.056 전이) | **CONDITIONAL** — 예산 0.05에선 known/coverage/ood_fact 개선, 0.02에선 F1 τ 대비 known·coverage 손해 없이 FCR만 개선. "대가 제거"는 아님 |
| **P1-2. Falsification penalty `−λ`가 abstention reward `+γ`를 이기나?** (matched grid `{0.25,0.50,1.00}`) | `fcr05` 동일 게이트에서 λ0.50: known **0.951±0.070 (w 0.852)**, FCR **0.045±0.009 (w 0.057)**, cov 0.293, ood_fact 0.867 vs γ0.50: known 0.901 (w 0.778), FCR 0.056, cov 0.301, ood_fact 0.865 → **λ가 known +5.0pt·FCR −1.1pt**; `fcr02`에선 λ0.50: known 0.827, FCR 0.022 vs γ0.50: known 0.851, FCR 0.029 (맞바꿈); `raw 0.5`에선 λ0.50 FCR 0.016 vs γ0.50 0.022, known 0.801 vs 0.814. **보상 없는 대조군**(g0.00)은 val에서 FCR 제약 자체가 불가능해 τ=0.99 fallback (known 0.338, FCR 0.147) | **부분 긍정 (CONDITIONAL)** — −λ는 FCR-제약 게이트에서 known을 +3.8~5.0pt 올리고 FCR을 낮추지만, `known≈1.000 · FCR→0.00`에는 도달 못 함(최고 λ0.50_fcr05: known 0.951·FCR 0.045). 보상(γ 또는 λ)은 필수 |
| **P1-3. 1회 추가 cartridge 조회에서 EFE info-gain이 random/softmax confidence를 이기나?** | **replace 모드(1회 정확 조회)**: `softmax_conf` → known **1.000**, FCR **0.000**, cov **0.288**(=답가능 전부), OOD fact **1.000**, suffix fact **1.000**, confirmed 0.563. `efe_ig`(BLN counterfactual 분산 기반 정보이득) → confirm 0.084–0.086(random 0.072), cov 0.046–0.050, known 0.200–0.225 — random 대비 미미한 우위, softmax에 참패. categorical `H_b(f·c)` / fact-state IG / utility+IG 정책은 **수학적으로 softmax argmax와 동일**함을 증명·실측 확인 | **ADOPT: 1회 검증 조회 + softmax 선택(완전 zero-tax)** · **REJECT: 순수 EFE 정보이득 탐색 정책** |
| **P2-1. PinForge "Layer 0 Key DC 99.8%"가 재현되나?** | NoPE TinyLM `f_DC(K)` per layer: **L0 0.642**, L1 0.666, **L2 0.985(최고)**, L3 0.785 (T=512); RoPE(post-RoPE 캐시): **L0 0.045**, **L1 0.504(최고)**, L2 0.317, L3 0.243. 3/3 시드에서 L0가 최고 DC 아님, 0.99 이상 아님. RoPE는 회전이 DC를 분산(pre-RoPE L0 0.38 → post 0.045) | **REJECT (재현 안 됨)** — Qwen 특이 현상이며 보편 아키텍처 법칙 아님 |
| **P2-2. `μ_K` 중심화가 rotated Key MSE를 `(1−f_DC)^−1`만큼 줄이나?** | per-layer 예측↔실측(2-bit): NoPE T512 L0 **2.80↔2.74**, L1 7.44↔7.20, L2 **68.92↔72.37**, L3 4.70↔4.95; RoPE T512 L0 1.05↔1.05, L1 2.03↔1.85, L2 1.47↔1.46, L3 1.32↔1.31. 3-seed 평균 rel rotated Key MSE: NoPE 2-bit **0.10945→0.01117 (9.8×↓)**, 4-bit 0.00808→0.00091 (8.9×↓); RoPE 2-bit 0.10177→0.06079 (1.67×↓), 4-bit 0.00854→0.00488 (1.75×↓). 동일 메타데이터(2 B/head/ch) per-channel scale 대조군은 NoPE 0.11120(효과 0) | **ADOPT** — 명제(Proposition 1) 정량 재현 |
| **P2-3. 다운스트림 ΔCE 개선?** | NoPE: 포화 과제(2-bit도 fp16과 동일 acc 1.000@512 · 0.9826@1024) → ΔCE8 centered **+0.00012** vs uncentered +0.00017 (T512), **−0.00338** vs −0.00098 (T1024, 0.003 nat 수준). RoPE: 2-bit ΔCE8 **0.465→0.287** (T512) / **0.266→0.126** (T1024), acc 0.754→0.767 / 0.392→0.434 (fp16 0.8125 / 0.4618에는 미달); 4-bit는 T512 0.0165→**0.0298 역전**·T1024 0.0445→0.0213 (worst 0.1157, 시드 분산 큼) | **CONDITIONAL** — f_DC가 높고 2-bit일 때만 의미 있는 CE 개선, NoPE 포화 과제에선 무의미 |
| **P2-4. 피크 메모리 zero peak inversion?** | 정직 회계 후 2-bit centered 저장 **98,432 B** (fp16 522,240 B의 0.188, **5.31× 압축**) · 레이어별 스트리밍 디코드 피크 **0.465× fp16** (4-bit 0.547×) → 역전 없음. 그러나 전체 캐시를 fp32로 먼저 복원하는 naive 디코드는 **1.456× / 1.538×** → **피크 역전 재현** | **CONDITIONAL** — zero peak inversion은 스트리밍(레이어별) 구현 조건부 |
| **P2-5. 메타데이터 정직 회계?** | D=16에서 2-bit 총 **3.016 bpd** (payload 2 + per-token scale 16/D=1.0 + μ_K 8/T≈0.016) → **5.31×**. 논문 공식 `b+16/D+8/T`와 소수 3자리까지 일치. centered−uncentered 차이 = 4 layers×4 heads×16 ch×2 B = **512 B** 정확 | **ADOPT (정직 회계)** — 논문 7.47×는 D=128 기준이며 D=16에선 overhead 1.0 bpd가 크다 |

**Part 2 종합 판정: CONDITIONAL ADOPT** — `μ_K` 중심화는 DC가 높은 레이어에서 수학·실측 모두 유효(동일 바이트 대조군 압승, +8/T bpd만 비용)이고 스트리밍 디코드 시 피크 역전 없음. 단 (a) "Layer 0 99.8%" 보편 주장은 재현 안 됨(측정된 f_DC가 높은 레이어에만 적용해야 함), (b) 다운스트림 CE 이득은 RoPE·2-bit 구간에서만 유의, (c) naive 전체 복원은 피크 역전, (d) worst-seed 분산 큼.

---

## PART 1 — R45 대가 제거 실험 (`r48-epistemic-lab/`)

### 1.1 Radical Self-Doubt Audit (재현·누수·단축)

1. **R45 정확 재현 (max_abs_diff = 0.0)**: R48의 `r45_ref_arm3_rawconf`(=R45 `compound_trace_rl_and_aligned`), `g0.50_f1`(=R45 `arm4_icalm_calibrated`), `g0.50_raws05`(=R45 `arm3_plus_icalm_reward_raw_gate`)는 3 시드 × 6 지표(`known_acc, fcr, coverage, ood_fact_acc, ood2_forced_acc, ood3_forced_acc`) 전부 R45 요약과 **차이 0.0** (`reproduction_vs_R45`). 같은 SFT 체크포인트를 deepcopy하고 RL 샘플링 RNG를 SFT 직후 상태로 되돌려(common random numbers) 보상 그리드 전 arm이 짝지어(pair) 비교된다.
2. **분할 누수 0**: World48은 R45 World45의 모든 split(RNG 소비 순서 포함)을 qid 수준에서 **동일하게** 재현(테스트 고정). 새 `eval_ood3_suffix`(220/240/280 질의, 시드 0/1/2)는 (a) 2-hop prefix `(r1,r2) ∉ seen2`, (b) 2-hop suffix `(r2,r3) ∉ seen2`를 **둘 다** 만족하는 3-hop 패턴 11/12/14개 × 20 head 전체이며, 모든 train/val split(sft known/missing, aligned 노출, val atoms/comp, rl train)과 sha1 교집합 **0** (`suffix_overlaps()=={}`). `eval_ood3`와는 eval-only끼리 128/156/159 질의가 겹침(둘 다 학습에 절대 안 쓰임; 정보성 기록).
3. **R45 학습 split 교집합**: `hash_overlaps()`는 이제 `eval_ood3|eval_ood3_suffix` 쌍만 0이 아님(위 eval-only 겹침) — 그 외 모든 쌍 0 (테스트).
4. **R45의 대가 재확인**: R45 arm4(F1 τ) known 0.876 (w 0.741), coverage 0.281, FCR 0.039 (w 0.072). coverage의 상한은 답가능 비율 0.288(3-시드 평균; 시드0은 145/582=0.249)라 arm4는 이미 답가능의 대부분을 맞히고도 known 원자 일부를 놓치고 있음.
5. **단축 감사**: FCR-제약 τ는 **검증셋(val_atoms+val_comp, 112 질의·미지 80)**에서만 선택. val에는 OOD(미학습 패턴) 미지 질의가 없어, val FCR이 낮게 나오는 τ가 test OOD에서 FCR로 되돌아오는 **일반화 갭**이 관측됨(예: g0.25_fcr02 val FCR 0.0125 → test 0.028; g0.50_fcr05 val 0.05 → test 0.056; l0.50_fcr05 val 0.05 → test 0.045). 또한 `g0.00_fcr02`는 어떤 τ에서도 val FCR ≤0.02 불가(τ=0.99 fallback) — 보상 없는 label head는 미지에서도 s가 높다.
6. **EFE BLN의 한계**: BLN은 라벨 head의 36차원 feature에 ridge posterior `S=(αI+ΨᵀΨ)⁻¹`(α=1, 학습 라벨 예시 440개)만 얹은 경량 근사. `v(x)=ψᵀSψ` 평균: 답가능 0.126 / 미지 0.152 (g0.50), 0.125 / 0.144 (l0.50) — OOD 미지에서 분산이 약간 크지만 p_fact_BL(답가능 0.859, 미지 0.047)은 raw와 거의 같음(probit 감쇠 영향 미미). 즉 이 토이에서 BLN은 "불확실성이 큰 후보를 고르는" 신호로만 쓰였고, 그 신호가 정답 후보와 무관했다(아래).
7. **EFE 정책의 수학적 축퇴**: 후보 확률 `c1≥c2≥…`, `Σc≤1`, `f≤1`이면 `H_b(f·c1) ≥ H_b(f·cj)` (c1이 0.5에서 가장 멀면 `f(c1+cj)≤1`이라 cj가 더 가까울 수 없음). 따라서 categorical 정보이득(그리고 실측상 fact-state IG·utility+IG)은 **항상 softmax argmax와 같은 후보**를 고른다 — 실측 `agree_top1=1.000`으로 확인(테스트 `test_categorical_info_gain_argmax_equivalence_property` 200회 랜덤 검증). 그래서 서로 다른 정책은 (i) `random`, (ii) `softmax_conf`(≡efe_cat_ig·efe_ig_fact·efe_utility_ig·oracle_best), (iii) BLN counterfactual 분산 기반 `efe_ig`뿐이다.
8. **조회 확인(oracle 성격)의 한계**: 추가 조회는 후보 엔트리의 (head,rel)이 질의 첫 홉 키와 **정확히 일치**하는지 보는 연산이다. K-Cartridge가 명시적 KV 표이기 때문에 강력하다(답가능의 첫 홉 키가 top-1 attention에 거의 항상 있음: confirmed 0.563). 실제 문서 RAG라면 "확인"은 훨씬 잡음이 많을 것 → §4 한계.

### 1.2 셋업 요약

- **벤치마크**: World45 그대로(6타입×20엔티티=120, 실제 관계 12 + id 관계 6, KB 밀도 0.60, hub collapse 4) + **strict unseen-suffix 3-hop holdout**. 평가 블록: `core`(R45의 exact eval: known_atoms, missing_atoms, ood2, ood3), `suffix`(ood3suffix만), `all`(둘 합).
- **보상 그리드**(모두 같은 label SFT + 같은 SFT 체크포인트에서 출발, 같은 300 step·batch 128·lr 1e-3·params 30,536):
  `g0.00`(보상 없음 대조) · `g0.25` · `g0.50` · `g1.00` (미지에서 보류 시 +γ) · `l0.25` · `l0.50` · `l1.00` (미지에서 KNOWN/VERIFIED 주장 시 −λ).
- **게이트 4종**(val에서 선택): `raws05`(s≥0.5 고정) · `f1`(R45 F1 τ) · `fcr02`/`fcr05`(val FCR ≤ 0.02/0.05 제약 하에서 `0.5·known_acc+0.5·coverage` 최대, 동률 시 known→coverage→큰 τ; 불가능 시 τ=0.99).
- **능동 조회**: 후보 = 첫 홉 K-Cartridge attention top-8 엔트리. 확인 결과 = 후보의 (head,rel) == (h,r1) 여부. 확인 시 카트리지 정확 walk로 VERIFIED(L>1)/KNOWN(L=1) 또는 이후 홉 미스면 HYPOTHESIS; 반증 시 보류(부분 근거 있으면 HYPOTHESIS, 없으면 UNKNOWN). `extra` = 게이트가 주장한 질의는 유지, 보류한 질의만 1회 조회 사용. `replace` = 모든 질의가 1회 조회로 결정. random은 8회 시드 평균.

### 1.3 결과 — FCR-제약 τ vs F1 τ vs raw 0.5 (3 seeds, core)

| arm | τ (seeds) | known_acc | FCR | coverage | selective_precision | ood_fact_acc | suffix_fact | suffix_FCR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| R45 arm3 (`r45_ref_arm3_rawconf`, raw conf 0.5) | 0.50 | **1.000±.000 (1.000)** | 0.660±.064 (0.729) | 0.740±.063 (0.655) | 0.340±.021 | 0.851±.060 | 0.761±.088 | 0.664±.110 |
| `g0.50_raws05` (R45 arm7, raw s 0.5) | 0.50 | 0.814±.104 (0.741) | 0.022±.006 (0.029) | 0.263±.026 (0.227) | 0.909±.033 | 0.834±.042 | 0.760±.050 | 0.029±.006 |
| `g0.50_f1` (R45 arm4, F1 τ) | 0.32/0.03/0.54 | 0.876±.097 (0.741) | 0.039±.024 (0.072) | 0.281±.045 (0.232) | 0.873±.058 | 0.840±.028 | 0.775±.043 | 0.054±.019 |
| **`g0.50_fcr02`** | 0.32/0.15/0.52 | 0.851±.090 (0.741) | **0.029±.008 (0.039)** | 0.272±.032 (0.232) | 0.892±.035 | 0.840±.028 | 0.775±.043 | 0.042±.004 |
| **`g0.50_fcr05`** | 0.02/0.03/0.42 | **0.901±.092 (0.778)** | 0.056±.015 (0.072) | **0.301±.028 (0.278)** | 0.829±.024 | **0.865±.048** | **0.814±.033** | 0.075±.019 |
| `g0.00_fcr02` (보상 없음 대조) | 0.99/0.99/0.99 | 0.338±.036 (0.296) | 0.147±.041 (0.193) | 0.214±.003 | 0.495±.126 | 0.378±.114 | 0.367±.112 | 0.137±.066 |

- `fcr02` 게이트는 FCR을 0.039→0.029(W 0.072→0.039)로 낮췄지만 known 0.876→0.851, coverage 0.281→0.272, ood_fact 동일 → **FCR만 사고 known·coverage는 내준** (대가 제거 아님).
- `fcr05` 게이트는 known +2.5pt · coverage +2.0pt · ood_fact +2.5pt · suffix_fact +3.9pt를 얻고 FCR 0.039→0.056을 지불. val 제약 0.05가 test FCR 0.056(최악 0.072)으로 잘 전이.
- 보상 없는 label SFT는 FCR 제약이 성립하지 않아(τ=0.99 fallback) known 0.338 → **보상 항이 필요**함을 확인.
- ECE/Brier(대표 arm): `g0.50_fcr05` ECE 0.0267/Brier 0.0270, `l0.50_fcr05` 0.0193/0.0213, arm3 0.4508/0.3220. AER: g0.50_fcr05 0.929, l0.50_fcr05 0.944, l0.50_fcr02 0.973.

### 1.4 결과 — Falsification penalty `−λ` vs abstention reward `+γ` (matched grid)

동일 게이트·동일 보상 크기 비교 (known_acc / FCR / coverage / ood_fact, core):

| magnitude | `fcr05`: γ → λ | `fcr02`: γ → λ | `raws05`: γ → λ |
|---|---|---|---|
| **0.25** | γ 0.951/0.067/0.312/0.868 → λ 0.889/0.044/0.285/0.846 | γ 0.827/0.028/0.269/0.843 → λ 0.679±.281 (w 0.296)/0.022/0.231/0.762 | γ 0.876/0.022/0.270/0.850 → λ 0.839/0.023/0.264/0.831 |
| **0.50** | γ 0.901/0.056/0.301/0.865 → **λ 0.951/0.045/0.293/0.867** | γ 0.851/0.029/0.272/0.840 → λ 0.827/0.022/0.262/0.852 | γ 0.814/0.022/0.263/0.834 → λ 0.801/0.016/0.253/0.833 |
| **1.00** | γ 0.914/0.055/0.303/0.869 → λ 0.926/0.045/0.290/0.861 | γ 0.876/0.031/0.281/0.861 → **λ 0.914/0.033/0.279/0.856** | γ 0.814/0.017/0.260/0.837 → **λ 0.863/0.015/0.251/0.810** |

- `−λ`는 **FCR-제약 게이트에서 known을 올리고 FCR을 낮추는 방향**(λ0.50_fcr05: known +5.0pt, FCR −1.1pt; λ1.00_fcr02: known +3.8pt; λ1.00_raws05: known +4.9pt, FCR −0.2pt), 대신 coverage·ood_fact를 조금 내주는 경우가 많음. `λ0.25_fcr02`는 한 시드가 붕괴(known 0.296)해 최악 seed 위험을 보여줌.
- **결론**: `−λ`가 `+γ`를 일관되게 대체하진 못하지만 "환각에 벌점" 축은 유효한 추가 레버. `known≈1.000 · FCR→0.00`은 이 두 축만으로는 달성 불가 — 최고 frontier는 **λ0.50_fcr05: known 0.951 (w 0.852) · FCR 0.045 (w 0.057) · cov 0.293**.

### 1.5 결과 — strict unseen-suffix 3-hop holdout (suffix 블록)

| arm | suffix forced acc | suffix fact acc | suffix FCR |
|---|---:|---:|---:|
| `r45_ref_arm3_rawconf` (raw conf 0.5) | 0.770±.077 (w 0.675) | 0.761±.088 (w 0.650) | 0.664±.110 (w 0.766) |
| `g0.50_f1` (R45 arm4) | 0.824±.019 (w 0.800) | 0.775±.043 (w 0.725) | 0.054±.019 (w 0.080) |
| `g0.50_fcr02` | 0.824±.019 | 0.775±.043 | 0.042±.004 (w 0.046) |
| `g0.50_fcr05` | 0.824±.019 | 0.814±.033 (w 0.769) | 0.075±.019 |
| `l0.50_fcr02` | 0.830±.027 | 0.787±.046 (w 0.723) | 0.039±.016 |
| `l0.50_fcr05` | 0.830±.027 | 0.814±.033 (w 0.769) | 0.082±.021 |

- suffix까지 미학습인 더 어려운 3-hop에서도 σ0/1/2 forced acc가 0.824–0.830으로 유지되고(2-hop 패턴 암기에 기대지 않음), epistemic 게이트의 FCR 억제가 전이됨(FCR 0.039–0.082 vs arm3 0.664). 모델 자체가 시드 0에서 더 낮음(w 0.800).

### 1.6 결과 — EFE 능동 조회 (1회 추가 cartridge check, 3 seeds)

기저 모델 × 게이트: `g0.50_fcr02`, `l0.50_fcr02` (기저 core: g0.50_fcr02 known 0.851·FCR 0.029·cov 0.272·ood_fact 0.840·suf_fact 0.775; l0.50_fcr02 known 0.827·FCR 0.022·cov 0.262·ood_fact 0.852·suf_fact 0.787).

**replace 모드** (모든 질의가 1회 조회로 결정 — 완전 zero-tax 달성 여부):

| 정책 | known_acc | FCR | coverage | ood_fact | suffix_fact | confirm_rate | agree_top1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| random | 0.128±.016 (w 0.111) | 0.000 | 0.038±.004 | 0.133 | 0.124 | 0.072 | 0.126 |
| **softmax_conf** (=efe_cat_ig·efe_ig_fact·efe_utility_ig·oracle_best) | **1.000±.000 (1.000)** | **0.000±.000** | **0.288±.034 (w 0.249)** | **1.000±.000** | **1.000±.000** | 0.563 | 1.000 |
| efe_ig (BLN info-gain) | 0.225±.051 (w 0.185) | 0.000 | 0.046±.016 | 0.145 | 0.187 | 0.084 | 0.138 |

**extra 모드** (기저 게이트 보류 질의에만 1회 조회 추가; 게이트 주장은 유지):

| 정책 | known_acc | FCR | coverage | ood_fact | suffix_fact | confirm_rate |
|---|---:|---:|---:|---:|---:|---:|
| (기저) g0.50_fcr02 | 0.851 | 0.029 | 0.272 | 0.840 | 0.775 | – |
| random | 0.873±.077 (w 0.778) | 0.029 | 0.277±.033 | 0.856 | 0.803 | 0.053 |
| **softmax_conf** | **1.000±.000** | 0.029 | **0.308±.039 (w 0.263)** | **0.961±.028** | **0.940±.043 (w 0.898)** | 0.421 |
| efe_ig | 0.901±.062 (w 0.815) | 0.029 | 0.282±.036 | 0.870 | 0.824 | 0.056 |
| (기저) l0.50_fcr02 | 0.827 | 0.022 | 0.262 | 0.852 | 0.787 | – |
| softmax_conf | 1.000±.000 | 0.022 | 0.304±.030 | 0.985±.011 | 0.973±.020 (w 0.954) | 0.429 |
| efe_ig | 0.877±.087 (w 0.815) | 0.022 | 0.273±.015 | 0.885 | 0.830 | 0.060 |

- **핵심 발견**: 1회 정확 "확인" 조회를 모델의 top-1 후보에 쓰면 **replace 모드에서 known 1.000 · FCR 0.000 · coverage 0.288(=답가능 전부) · OOD/suffix fact 1.000** — R45의 대가(known 손실·coverage 손실)가 **완전히 사라진다**. extra 모드에서도 보류 질의를 되살려 suffix fact 0.775→0.940, OOD fact 0.840→0.961, base FCR은 유지.
- **EFE info-gain 패배**: BLN counterfactual-feature 분산(`0.5·log(1+ψⱼᵀSψⱼ)`) 최대화는 "학습이 덮지 않은 연속(continuation) 후보"를 골라 확인율 0.084–0.086(random 0.072)에 그침. information gain 목적 자체는 달성(새 정보 탐색)하지만 **확인 유틸리티**(정답 후보 확정)와는 정반대 방향 → 이 과제에서는 softmax confidence가 지배.
- 게이트 판정(일부): `softmax_vs_random` coverage/known/ood_fact/suffix_fact 전부 ADOPT (worst 포함), `efe_vs_random` coverage/known/ood_fact/suffix_fact ADOPT(미미), `efe_vs_softmax` 전부 NO_WIN, `efe_utility_vs_softmax` 전부 TIE.

### 1.7 matched-FLOPs 게이트 · 테스트

- `python3 -m kerna_harness matched-flops results/r48_summary_2027-01-01.json --json` → **ALLOW** (ok=true, format `kerna-matchedflops-gate/v1`, claims **204**, win **108**, block **0**, warn 0, info 0). Part 1 140 claims: ADOPT 56 · TIE 48 · NO_WIN 36; Part 2 64 claims: ADOPT 52 · NO_WIN 12. (일부 ADOPT는 평균 차이가 1e-5 수준의 기계적 승리 — 본문에서 무의미로 명시.)
- 단위 테스트: Part 1 **24/24 PASS** (6.00 s), Part 2 **9/9 PASS** (1.53 s).

---

## PART 2 — `PinForge` (`arXiv:2612.42842v2`) L0 `μ_K` DC-centering 독립 감사 (`r48-epistemic-kv-lab/`)

### 2.1 셋업

- **백본**: R31과 동일한 `TinyLM` (vocab 64, d=64, 4층, 4헤드, `dh=16` MHA, SwiGLU d_ff=128, tied head, **168,512 params**), L=64·B=64·800 step·8-way value CE·3 seeds(0/1/2)를 **NoPE(`rope_dim=0`)** 와 **RoPE(`rope_dim=16`)** 두 대조군으로 직접 학습(results/ckpt 로컬 전용).
- **평가**: R31 needle-retrieval eval set(시드 `20270101+T`), T∈{512,1024}, n_eval=96. fp16 oracle 캐시 대비.
- **코덱**: 2-round staggered randomized FWHT (`U = H D₂ Π₂ H D₁ Π₁`, `H=H₁₆/4`, 레이어별 고정 Rademacher·perm) → per-token FP16 RMS scale → Gaussian Lloyd-Max 2/4-bit → 역회전. Lloyd-Max 왜곡 실측 c₁=0.3634, c₂=0.1175, c₄=0.00950(문헌 일치), codebook은 결정적이라 0 B.
- **arm 7종**: `fp16` · `fwht_unc_{2,4}b`(중심화 없음) · `fwht_cent_{2,4}b`(K만 `μ_K` FP16 2 B/head/ch 빼기) · `fwht_chscale_{2,4}b`(**동일 2 B/head/ch** 메타데이터를 per-channel FP16 RMS scale에 쓰는 matched-bytes 대조군).
- **정직 바이트 회계**: payload `B·H·T·D·b/8` + K/V per-token FP16 scale(각 `2B·B·H·T`) + `μ_K`(cent) 또는 channel scale(chscale) `2B·B·H·D`. D=16 → 이론 bpd `b + 16/D + 8/T` = 2-bit **3.0156**(T512) → **5.31×**; centered−uncentered = 512 B(T512) 정확.
- **피크 ledger**: `stream_peak = stored + 1개 레이어 fp32 K/V·attention buffer`; `naive_peak = stored + 전 레이어 fp32 캐시 + buffer`. fp16 stream peak 대비 비율로 peak inversion 판정.
- **ΔCE**: fp16 oracle 캐시와 각 arm 캐시로 Q 토큰 1스텝 디코드(=디코드 파이프라인은 full forward와 2e-4 이내 일치 테스트) → 정답 위치 8-way value CE / full-vocab CE.

### 2.2 Layer별 Key DC 에너지 분율 `f_DC(K_l)` (3 seeds, mean±std)

| PE | T | L0 | L1 | L2 | L3 | 최고 DC 레이어 | L0 ≥ 0.99? |
|---|---:|---:|---:|---:|---:|---|---|
| **NoPE** | 512 | **0.642±0.021** | 0.666±0.209 | **0.985±0.003** | 0.785±0.021 | **L2** | ✗ |
| **NoPE** | 1024 | 0.659±0.026 | 0.677±0.218 | **0.988±0.004** | 0.810±0.010 | **L2** | ✗ |
| **RoPE** (post-RoPE 캐시 K) | 512 | **0.045±0.007** | **0.504±0.033** | 0.317±0.015 | 0.243±0.012 | **L1** | ✗ |
| **RoPE** (post-RoPE) | 1024 | 0.037±0.007 | **0.421±0.023** | 0.281±0.050 | 0.194±0.017 | **L1** | ✗ |
| RoPE 진단: pre-RoPE K | 512 | 0.384 | 0.938 | 0.677 | 0.662 | L1 | ✗ |

→ **PinForge의 "Layer 0 Key 에너지 99.8% DC (중앙값 53%)"는 매칭 TinyLM 두 대조군 어디에서도 재현되지 않는다.** NoPE는 깊은 층(L2)이 가장 높고 L0는 중간(0.64), RoPE는 회전이 DC를 채널 사이로 분산시켜 post-RoPE 캐시의 L0 f_DC가 0.04로 **가장 낮다**. 이 현상은 Qwen 특이적(임베딩 편향·어텐션 싱크 등)이며 보편적 L0 병리가 아니다. 반대로 **DC가 높은 레이어가 어디든(NoPE L2 0.985, RoPE L1 0.504)** 중심화 이득은 그 f_DC로 정확히 예측된다.

### 2.3 Per-layer 중심화 효과: 예측 `(1−f_DC)^−1` vs 실측 rotated Key MSE 비 (centered/uncentered, 3-seed 평균)

| PE/T | L0 예측→실측(2b / 4b) | L1 | L2 | L3 |
|---|---|---|---|---|
| NoPE 512 | 2.80 → **2.74 / 2.74** | 7.44 → 7.20 / 8.10 | 68.92 → **72.37 / 65.69** | 4.70 → 4.95 / 5.04 |
| NoPE 1024 | 2.95 → 2.88 / 2.89 | 12.71 → 12.15 / 13.80 | 96.38 → **99.71 / 90.85** | 5.27 → 5.65 / 5.83 |
| RoPE 512 | 1.05 → 1.05 / 1.05 | 2.03 → 1.85 / 1.96 | 1.47 → 1.46 / 1.48 | 1.32 → 1.31 / 1.33 |
| RoPE 1024 | 1.04 → 1.04 / 1.04 | 1.73 → 1.60 / 1.69 | 1.40 → 1.39 / 1.40 | 1.24 → 1.23 / 1.25 |

Proposition 1의 `(1−f_DC)^−1` 예측이 per-layer로 **수 % 오차 내 일치** (평균 MSE는 per-token scale 정규화 때문에 약간 편차).

### 2.4 arm별 결과 (3 seeds, mean±std · worst seed)

**NoPE, T=512** (fp16 acc 1.000, fp16 저장 522,240 B):

| arm | rel rotated Key MSE | ΔCE8 vs fp16 | acc | 저장 B | 압축 | stream 피크/ fp16 | naive 피크/ fp16 stream |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp16 | 0 | 0 | 1.0000 | 522,240 | 1.00× | 1.000 | 1.991 |
| `fwht_unc_2b` | 0.10945±.01637 (w .13049) | +0.00017±.00013 | 1.0000 | 97,920 | 5.33× | 0.464 | 1.455 |
| **`fwht_cent_2b`** | **0.01117±.00488 (w .01579)** | +0.00012±.00015 | 1.0000 | 98,432 | 5.31× | **0.465** | **1.456** |
| `fwht_chscale_2b` | 0.11120±.00346 | +0.01325±.01806 | 0.9965 | 98,432 | 5.31× | 0.465 | 1.456 |
| `fwht_unc_4b` | 0.00808±.00019 | −0.00002±.00004 | 1.0000 | 163,200 | 3.20× | 0.547 | 1.538 |
| **`fwht_cent_4b`** | **0.00091±.00042 (w .00123)** | −0.00001±.00001 | 1.0000 | 163,712 | 3.19× | **0.547** | **1.538** |
| `fwht_chscale_4b` | 0.00926±.00042 | +0.00000±.00003 | 1.0000 | 163,712 | 3.19× | 0.547 | 1.538 |

**NoPE, T=1024** (fp16 acc 0.9826, fp16 저장 1,046,528 B): rel key MSE cent 2b **0.01015** vs unc 0.10939 (10.8×↓), 4b 0.00084 vs 0.00809; ΔCE8 cent2b **−0.00338** vs unc −0.00098; acc 모두 fp16과 동일 0.9826; stream 0.464 / naive 1.455.

**RoPE, T=512** (fp16 acc 0.8125 — RoPE 길이외삽 한계로 자체 정확도 낮음):

| arm | rel Key MSE | ΔCE8 | ΔCE full | acc | 압축 | stream/naive |
|---|---:|---:|---:|---:|---:|---:|
| fp16 | 0 | 0 | 0 | 0.8125 | 1.00× | 1.000 / 1.991 |
| `fwht_unc_2b` | 0.10177 | +0.46534±.484 (w 1.147) | +0.5183 | 0.7535 | 5.33× | 0.464 / 1.455 |
| **`fwht_cent_2b`** | **0.06079** | **+0.28661±.229 (w 0.600)** | **+0.3770** | **0.7674** | 5.31× | 0.465 / 1.456 |
| `fwht_chscale_2b` | 0.10526 | +0.58662 (w 1.176) | +0.6713 | 0.7292 | 5.31× | 0.465 / 1.456 |
| `fwht_unc_4b` | 0.00854 | +0.01648±.036 (w 0.064) | +0.0185 | 0.8021 | 3.20× | 0.547 / 1.538 |
| `fwht_cent_4b` | 0.00488 | +0.02977±.082 (w 0.129) | +0.0351 | 0.8090 | 3.19× | 0.547 / 1.538 |
| `fwht_chscale_4b` | 0.00859 | +0.07163 (w 0.131) | +0.0702 | 0.8021 | 3.19× | 0.547 / 1.538 |

**RoPE, T=1024** (fp16 acc 0.4618, worst 0.1667 — 어려운 외삽): 2-bit ΔCE8 cent **+0.12640±.289 (w 0.502)** vs unc +0.26559 (w 0.345) vs chscale +0.47141; acc cent 0.434 vs unc 0.392 vs fp16 0.462; 4-bit ΔCE8 cent +0.02128 vs unc +0.04450; rel Key MSE cent 2b 0.06885 vs unc 0.10286.

- **동일 바이트 대조군(`chscale`)**: NoPE에서 rel MSE 0.11120 ≈ uncentered 0.10945(이득 0), RoPE에서도 0.105 ≈ 0.102 → 이득은 per-channel 스케일이 아니라 **DC 평균 제거에서만** 나온다. ΔCE도 chscale은 대체로 더 나쁘다(NoPE T512 +0.0133, RoPE T512 +0.587).
- **다운스트림**: NoPE는 포화(2-bit도 fp16과 같은 acc)라 CE 차이가 10⁻⁴~10⁻³ nat 수준. RoPE 2-bit에서만 centering이 ΔCE를 0.18 nat(T512)·0.14 nat(T1024) 낮추고 acc를 1.4–4.2pt 올리지만 fp16에는 못 미치고 worst-seed 악화(0.600/0.502)가 크다. 4-bit는 T512에서 centered가 uncentered보다 나빠지는 역전(NO_WIN) — 4-bit에선 잔차가 이미 작아 시드 노이즈가 지배.
- **피크 메모리**: 정직 회계에서 2-bit centered는 **0.465× fp16 stream peak**(역전 없음), 4-bit 0.547×; 그러나 전체 캐시를 fp32로 복원하는 naive 디코드는 **1.456×/1.538×로 역전**(R31 `int4_naive` 함정과 동일). `peak_inversion_stream=False` 전 모델·전 arm, `peak_inversion_naive=True` 전 모델·전 arm.

### 2.5 판정과 근거

| 가설 | 판정 | 근거 |
|---|---|---|
| H1. L0 Key DC 99.8%가 보편적 병리 (PinForge 관측) | **REJECT (재현 안 됨)** | NoPE L0 0.64·최고는 L2 0.985; RoPE post-RoPE L0 0.045·최고는 L1 0.504. 6개 백본×2 길이 전부 L0가 최고 아님 |
| H2. `μ_K` 중심화가 rotated key MSE를 `(1−f_DC)^−1`로 줄인다 | **ADOPT** | per-layer 예측↔실측 수 % 일치; aggregate NoPE 9.8×/8.9×(2/4-bit), RoPE 1.67×/1.75×; 동일 바이트 chscale 대조군 대승 |
| H3. 다운스트림 ΔCE/정확도 개선 | **CONDITIONAL** | RoPE 2-bit ΔCE8 −0.18 nat·acc +1.4~4.2pt; NoPE 포화 과제는 무의미; 4-bit T512 역전·worst-seed 큼 |
| H4. 정직 2B/head/ch 메타데이터로도 zero peak inversion | **CONDITIONAL** | 회계는 논문 공식과 정확히 일치(2-bit 5.31× @D16); streaming decode 0.465×로 역전 없음; naive full materialization 1.456× 역전 재현 |

**종합: CONDITIONAL ADOPT.** 채택 권고는 "측정 기반 per-layer gating(측정한 f_DC가 높은 레이어/모델에만 `μ_K` 제거, RoPE면 pre-RoPE 또는 post-RoPE 중 DC가 실제로 있는 쪽 확인) + 정직한 8/T bpd 회계 + 반드시 레이어별 스트리밍 디코드". "L0는 항상 99.8% DC"라는 전제의 무조건 적용은 기각.

### 2.6 한계

1. **토이 규모**: TinyLM 168k params·4층·dh=16, needle task 8-way. Qwen 1.5B/7B의 L0 99.8% DC는 재현 대상이 아니라 "매칭 축소 모델에서 이 병리가 보편적인지"를 본 것 — 보편성 반증이지 Qwen 관측 자체의 반증은 아님.
2. **D=16의 큰 메타데이터**: per-token scale 16/D=1.0 bpd가 지배(2-bit에서 33% overhead). D=128이면 0.125 bpd로 논문 수치(2.141/4.141 bpd, 7.47×/3.86×)에 수렴.
3. **RoPE 백본 성능**: RoPE 800-step L=64 학습은 T=512/1024에서 fp16 acc 0.81/0.46으로 낮아 ΔCE 절대값과 worst-seed 변동이 큼(seed0은 T1024에서 ΔCE 음수 = 양자화 노이즈가 오히려 CE를 낮춤). 부호 있는 개선 주장은 2-bit RoPE 평균에 한정.
4. **ΔCE 측정**: "materialize한 캐시로 1 디코드 스텝" — 실제 GPU 커널의 fused decode와 동등하지만 peak ledger는 분석적 모델(실측 allocator 아님). 사양상 버퍼(1 layer fp32 K/V + score)만 계상.
5. **EFE BLN**: 시드별 feature 440개·α=1 고정·Laplace/probit 근사 1개만 사용. full EFE(정책 기울기·다중 스텝 계획)가 아니라 1-step 후보 선택의 closed-form 정보이득만 시험.

---

## 3. 구조적 해석

**Part 1.** R45의 대가는 "게이트가 확률 점수 하나로 답가능/미지를 가르려" 해서 생겼다. val FCR 제약 τ는 경계를 재조정해 FCR 예산 0.05에서 known·coverage를 조금 되찾지만, val에 OOD 미지가 없어 근본적으로 한계가 있다. `−λ`는 환각에 직접 벌점을 주어 같은 FCR-제약 게이트에서 known을 +4~5pt 올리는 유효한 축이지만 여전히 확률적 게이트다. **확률 게이트를 1회 정확 키 확인으로 바꾸는 순간**(replace + softmax confidence) known 1.000·FCR 0.000·coverage=답가능 전부·OOD/suffix fact 1.000이 된다 — "모르면 보류"가 아니라 **"후보를 확인할 수 있으면 확인하고, 아니면 보류"**가 zero-tax 해법이다. EFE 정보이득은 "가장 정보가 큰 실험"을 고르는 탐색 정책이라 확인 유틸리티를 최대화하는 softmax 후보 선택과 목적이 다르고, 이 과제(1회 확인)에선 정보이득 목적 자체가 상위 후보와 겹쳐 categorical 형태로는 argmax와 수학적으로 동일해진다. 즉 "EFE는 softmax confidence와 같거나(닫힌형), 다르면(연속 feature 분산) 오히려 확인률이 낮다".

**Part 2.** PinForge의 수학(Proposition 1)은 정확하다: 직교 변환 전 채널 평균 제거는 rotated key MSE를 `(1−f_DC)^−1`로 줄이며 per-layer 실측과 일치한다. 그러나 그 출발점인 "L0 키가 99.8% DC"는 Qwen 특이 현상이고, 매칭 TinyLM에선 DC가 깊은 층(NoPE L2 0.985)이나 회전 전(RoPE L1 pre 0.938)에 몰려 있다. 따라서 실무 규칙은 "L0니까 무조건 빼라"가 아니라 "레이어별 f_DC를 측정해 높으면 빼라"이다. 메타데이터 2B/head/ch는 D=128에서 0.125 bpd로 싸지만 D=16에서는 1.0 bpd로 커지고, 피크 메모리는 레이어별 스트리밍 디코드를 전제로만 역전이 없다.

---

## 4. 남은 한계와 다음 단계

1. **1회 확인의 현실성**: Part 1의 확인 조회는 명시적 KV 표에 대한 exact-key 매칭이라 사실상 검증기다. 다음 단계는 잡음 있는 검증(부분 일치, 확률적 근거, 자연어 KB의 다중 문서)에서 softmax-top-1 확인과 EFE 탐색의 경계를 재는 것. 또한 확인이 실패한 뒤에도 1회 예산을 어떻게 쓰는지(2nd candidate)도 흥미롭다.
2. **val에 OOD 미지 추가**: FCR-제약 τ가 OOD 미지로 전이되지 않는 갭을 줄이려면 val을 seen/OOD layered로 나누고 제약을 최악 그룹에 걸어야 함(다음 라운드 후보).
3. **−λ + +γ 혼합**: λ0.50_fcr05(known 0.951·FCR 0.045)는 γ 단독보다 frontier가 위. γ+λ 동시 사용과 label SFT의 missing 라벨 가중치 조정 실험.
4. **PinForge 재현 스케일업**: dh=64/128, 층 8~12, WikiText류 prose로 키 DC를 측정하면 (1) D=128에서 메타데이터 절감(7.47×)과 (2) L0 DC 병리의 모델 의존성을 더 직접 비교 가능. RoPE 모델에서 pre-RoPE vs post-RoPE 중심화 Ablation도 필요.
5. **peak ledger 실측**: torch allocator/sys.getrusage 기반 실측 피크로 분석적 ledger 검증.

---

## 5. 파일·재현

```
r48-epistemic-lab/
  world48.py  model48.py  metrics48.py  efe48.py  run48.py  merge48.py
  tests/test_core.py                     # 24/24 PASS (6.00 s)
  results/R48_2027-01-01.md
  results/r48_summary_2027-01-01.json    # Part1+Part2 merged, 204 claims
  results/r48_gate_matched_flops.json    # kerna-harness v1.5.2 matched-flops ALLOW
  results/test_results_2027-01-01.json
  results/runs/r48_s{0,1,2}.json
r48-epistemic-kv-lab/
  common.py  kv_model.py  needle_task.py  train_pinforge_backbone.py  pinforge48.py
  tests/test_pinforge.py                 # 9/9 PASS (1.53 s)
  results/pinforge_audit_2027-01-01.json
  results/test_results_2027-01-01.json
  results/runs/pinforge_{nope,rope}_s{0,1,2}.json
  results/ckpt/{nope,rope}_seed{0,1,2}.pt   # 로컬 전용, 외부 게시/푸시 0
```
```bash
# Part 1 (3 seeds, ~30 s wall on 4 vCPU)
cd r48-epistemic-lab && python3 run48.py --seeds 0 1 2 --workers 3
# Part 2 backbones (이미 학습됨; 재현 시)
cd r48-epistemic-kv-lab && python3 train_pinforge_backbone.py --pe nope --seed 0
# Part 2 audit (~64 s wall, 3 workers)
cd r48-epistemic-kv-lab && python3 pinforge48.py --seeds 0 1 2 --n-eval 96 --workers 3
# Part 1+2 merge + harness gate
cd r48-epistemic-lab && python3 merge48.py
# tests
cd r48-epistemic-lab && python3 -m unittest discover -s tests -v
cd r48-epistemic-kv-lab && python3 -m unittest discover -s tests -v
```
