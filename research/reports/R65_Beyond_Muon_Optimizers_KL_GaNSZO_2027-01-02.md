# ⚡ R65 — Beyond-Muon 옵티마이저 1:1 베이크오프 (FOAM · SpikeFlat-KL · Muon wd-함정) + KL 증류 네거티브 체크 + GaNsZO

- **일자**: 2027-01-02 · **폴더**: 당시 라운드 전용 작업 폴더(본 리포에는 살균된 보고서만 수록) · **비용**: ₩0 로컬 CPU (런타임 네트워크 0, 외부 repo 수정 0, PII 0, 사설 지식베이스 0)
- **체크포인트**: `results/ckpt/` 로컬 전용 (공개 push 없음)
- **요약**: `results/r65_summary_2027-01-02.json` (41 claims, 3 seeds 0/1/2 + worst seed, pilot/calibration seed 100 전용)
- **재현**: `./run_r65.sh` (local CPU only)

> **먼저: Anti-Soup 옵티마이저 겹침 행렬 (실험 전 고정 — `results/R65_ANTI_SOUP_OVERLAP_MATRIX_2027-01-02.md`)**
>
> | A | B | 겹침? | 결정 |
> |---|---|---|---|
> | Part 1의 5개 옵티마이저 (`adamw`, `muon_default_wd`, `muon_scaled_wd`, `foam_onesided`, `spikeflat_kl`) | 서로 모두 | **YES** — 같은 role `optimizer_update` / 같은 target_axis `parameter_update` / 같은 `model_weights` 상태를 갱신 | **상호 배타적 1:1 arm만. 절대 stack 안 함** (`anti-soup` → `BLOCK_OVERLAP`) |
> | Part 2의 4개 학생 옵티마이저 (`adamw`, `adagrad`, `muon_scaled_wd`, `foam_onesided`) | 서로 모두 | **YES** — 동일 학생 가중치 갱신 | 1:1 arm만 (`BLOCK_OVERLAP`) |
> | `mezo` | `ganszo` | **YES** — 같은 rank-1 ZO 방향 위의 scalar stepsize만 다름 | 1:1 비교만, stack 없음 (`BLOCK_OVERLAP`) |
> | Part 1 × Part 2 × Part 3 | — | NO — 목적(사전학습 CE / 교사 KL 증류 / shifted 규칙 미세조정)·계산 체제가 다른 독립 실험 축 | 합성 없음 (공유: 월드·모델·시드뿐) |
>
> 게이트 근거: `r65_gate_antisoup_p1_stack_all`, `_p2_stack_all`, `_p3_stack_zo` 모두 `BLOCK_OVERLAP`.

---

## 1. 프로토콜 (3 seeds 0/1/2 평가 · seed 100 전용 보정)

**월드 — 다중 도메인·이동 체제 알고리즘 토큰 스트림** (R63 계열)
- `V_SYM=32` 심볼, 16 도메인(각기 다른 이계 규칙: affine 2차 mod 32, xor, mask, add), 도메인 마커 32..47, `VOCAB=48`.
- 세그먼트 = [마커 + L=5..14 심볼]; 학습 스트림 16 페이즈(8 hot pair×2, hot pair 70%), 평가 스트림 8배치×32시퀀스(페이즈마다 체제 전환), 보정 배치는 `calib_batches(100)` 전용.
- `SEQ_LEN=64`, 배치 32.

**모델 `R65LM` (모든 arm 완전 동일)**
- 2-layer causal transformer, `d=64`, heads 4, `d_ff=64` (모든 행렬 파라미터 정사각 64×64), learned pos emb, LayerNorm, GELU FFN, LM head 48.
- **행렬 파라미터 12개** (layer마다 wq, wk, wv, wo, fc1, fc2 = 6 × 4096 = 49,152) — **옵티마이저 arm은 이 12개 행렬에만 적용**.
- 비행렬(토큰 임베딩 3,072 · pos emb 4,096 · LN/편향 · head 3,072 = 11,136)은 **모든 arm에서 동일하게 AdamW**.
- 총 **60,288 params = 241,152 B fp32**. 해석적 학습 FLOPs/token = **509,952** (3× forward 169,984; 2×MAC, 하드웨어 MFU 아님).

**Part 1**: 800 steps × 32 × 64 = **1.64M 토큰**, cosine warmup(5%)→10%, grad clip 없음, 옵티마이저별 lr만 seed 100에서 보정.
- AdamW `lr=0.008, wd=0.1` · Muon `lr=0.05`(NS5, Nesterov β=0.95) · `muon_default_wd` = wd **0.1 고정(함정)**, `muon_scaled_wd` = wd **0.01916** · FOAM `lr=0.008, wd=0.1` · SpikeFlat-KL `lr=0.012, rank=4, wd=0.1`.

**Part 2**: 교사 `R65LM`을 seed-100 학습 스트림에서 AdamW(lr 0.008, wd 0.1, 800 steps)로 학습해 동결 (calib CE 0.2203/acc 0.9361; seed100 eval CE 0.1772/acc 0.9520). 학생은 시드 0/1/2 랜덤 초기화에서 같은 온라인 스트림으로 400 steps, 전 위치 **forward KL(p_T‖p_S)** 최소화. arm별 lr: adamw 0.008(wd 0.1) · adagrad 0.01(wd 0) · muon_scaled 0.05(wd 0.01916) · foam 0.012(wd 0.1).

**Part 3**: Part 1의 AdamW 체크포인트(seed s)를 **shifted 규칙**(도메인 0..7 유지, 8..15 → `RULES[(d+1)%16]`) 스트림에서 300 steps(배치 16) 미세조정. ZO 2종은 **순전파 2회·역전파 0회**: `mezo` lr 1e-4, ε=1e-3 (rank-1 z ~ N(0,I) 모든 파라미터) · `ganszo` λ=0.01, α_max=0.05, ε=1e-3. 참고용 `adamw_backprop_ref` lr 3e-3, wd 0.1.

**회계 정의 (혼동 금지)**
- **per-update matrix shrinkage ratio** `r_t = wd·‖W_t‖_F / ‖u_t‖_F` (lr 소거) — decoupled weight decay가 1업데이트당 행렬에 가하는 Frobenius 이동 ÷ 옵티마이저 업데이트 이동. 12개 행렬 평균, 800 step 전체 평균으로 보고.
- **optimizer-state bytes**: 실제 살아있는 상태 텐서 합(fp32). AdamW = 2텐서/파라미터.
- **equal-token**: 동일 steps(토큰). **equal-wall-clock**: 같은 seed에서 AdamW 최종 손실에 도달하는 wall 시각(구간 선형보간)과 AdamW 완료 시각의 arm 손실. **equal-FLOPs(파생)**: AdamW 최종 손실에 도달하는 토큰×해석적 FLOPs/token.
- ℹ️ wall-clock은 **공유 4-vCPU 컨테이너**(AMD EPYC 9R45, 로그 기간 호스트 load avg 8~18)에서 측정되어 외부 부하 노이즈가 있다. same-seed 순차 실행으로 arm 간 짝은 맞췄고, 환경 독립적인 **equal-FLOPs** 파생치를 함께 보고한다.

---

## 2. Part 1 — 사전학습 옵티마이저 1:1 베이크오프 (5 arms, 3 seeds, 800 steps)

| Optimizer | val CE mean [worst] | val acc mean [worst] | wall s mean (ms/step) | per-update shrinkage mean (last q) | × AdamW | optimizer state B (%AdamW) | FLOPs/token (opt) |
|---|---|---|---|---|---|---|---|
| `adamw` (기준선) | 0.2106 [0.2365] | 0.9389 [0.9305] | 30.0 (37.4) | 0.0448 (0.0527) | 1.00× | 482,304 (100%) | 411,913 (265) |
| **`muon_default_wd`** (wd 0.1 함정) | **0.0208 [0.0256]** | **0.9963 [0.9945]** | 46.5 (58.1) | **0.1747** (0.1792) | **3.90×** | **285,696 (59.2%)** | 457,849 (46,201) |
| `muon_scaled_wd` (wd 0.01916) | 0.0239 [0.0289] | 0.9935 [0.9921] | 45.0 (56.2) | 0.0524 (0.0623) | 1.17× | 285,696 (59.2%) | 457,849 (46,201) |
| `foam_onesided` | 0.0591 [0.0744] | 0.9883 [0.9843] | 36.5 (45.6) | 0.0574 (0.0801) | 1.28× | 488,448 (101.3%) | 433,345 (21,697) |
| `spikeflat_kl` | 0.2443 [0.2472] | 0.9241 [0.9191] | 28.5 (35.6) | 0.0555 (0.0584) | 1.24× | **316,416 (65.6%)** | 414,025 (2,377) |

**equal-token 결론**: Muon 두 변종이 AdamW를 압도 (CE 0.021–0.024 vs 0.211, acc 0.994–0.996 vs 0.939; 3 seed 전부 우세 → `ADOPT`). FOAM도 명확히 승리 (CE 0.059, acc 0.988). SpikeFlat-KL은 AdamW보다 근소하게 **패배** (CE 0.244 vs 0.211, acc 0.924 vs 0.939) — 논문의 417M `−0.039 nats` 이득은 d=64·60k 모델에서 재현되지 않았다.

**Muon wd-함정 감사 (`arXiv:2612.45397v1`)**
- **실측 shrinkage 비율**: `muon_default_wd` **3.90×** AdamW (독립 150-step 보정 측정 4.69×), `muon_scaled_wd` **1.17×** AdamW (보정 시점 1.0003×에 맞춤; 학습 중 행렬 노름이 커지며 1.17×로 표류). 논문의 7×~200× 범위에는 못 미침 — 우리 모델은 전 행렬이 64×64 정사각이고 레이어 폭이 작기 때문(논문 수치는 넓은/직사각 층 포함).
- **스케일 보정 결과는 동률**: `muon_default_wd` CE 0.0208 vs `muon_scaled_wd` 0.0239, 차이 0.0031 < margin 0.005 → `REJECT_TIE_NO_WIN`(crest `REJECT_TIE_NOISE`). 즉 이 소형·정사각·쉬운 월드에서는 **wd 함정이 결과를 뒤집지 못했다** (default wd가 평균 CE에서 오히려 근소 우위).

**equal-wall-clock (같은 seed 짝 비교) — AdamW가 이김**

| Arm | AdamW 최종손실 도달 시간 s mean [worst] | speedup vs AdamW mean [worst] | AdamW 완료 시각의 val CE mean [worst] |
|---|---|---|---|
| `adamw` | 29.8 [33.1] | 1.004× | 0.2106 [0.2365] |
| `muon_default_wd` | 32.7 [34.8] | 0.921× [0.769] | 0.3186 [0.5162] |
| `muon_scaled_wd` | 32.6 [35.7] | 0.921× [0.846] | 0.3178 [0.4204] |
| `foam_onesided` | 29.5 [33.1] | 1.027× [0.809] | 0.2352 [0.5191] |
| `spikeflat_kl` | 도달 못함 (3/3 censored) | — | 0.2667 [0.2943] |

→ 원인은 **NS5(5회 행렬곱) CPU 오버헤드**: Muon은 해석적 FLOPs +11.2%지만 wall은 +55% (58.1 vs 37.4 ms/step, 64×64 소형 matmul이 CPU에서 비효율적). equal-wall-clock만 보면 AdamW가 최선.

**equal-FLOPs (파생, 환경 독립): AdamW 최종손실 도달까지**

| Arm | steps-to-target mean [worst] | FLOPs-to-target | vs AdamW (800 steps·6.749e11) |
|---|---|---|---|
| `muon_default_wd` | **547.5** [556.2] | **5.134e11** | **−23.9% (1.31× 절약)** |
| `muon_scaled_wd` | 565.4 [582.5] | 5.301e11 | −21.5% (1.27×) |
| `foam_onesided` | 589.8 [613.7] | 5.235e11 | −22.4% (1.29×) |
| `spikeflat_kl` | 도달 못함 | — | — |

**optimizer-state 메모리**
- AdamW 482,304 B (전체 8 B/param) / Muon 285,696 B (59.2% — 행렬당 momentum 1텐서) / SpikeFlat-KL 316,416 B (65.6%; **행렬 상태 57.8% of FP32 AdamW**, BF16 AdamW 대비 115.6%; 대형 폭 d→∞ 점근 50%+(r+0.5)/d) / FOAM 488,448 B (101.3% — 정사각 64×64에서 `m+S_in+row/col`=8,320 float/행렬; **SOAP 상태의 50.8%** = "½ SOAP" 재현).
- SpikeFlat-KL은 **d² 버퍼 0**: 살아있는 상태 텐서 최대치가 momentum N=4,096뿐(행렬당 4,736 float = N + 128 + 2·64·4), 추가 d² whitener 없음.

---

## 3. Part 2 — 단기 온라인 KL 증류 체크 (`arXiv:2611.19419v1` 정직 검증, 4 arms, 400 steps)

| Arm | student KL to teacher mean [worst] | val acc mean [worst] | val CE | wall s (ms/step) | state B | FLOPs/token (opt) |
|---|---|---|---|---|---|---|
| **`muon_scaled_wd`** | **0.4354 [0.4506]** | **0.8059 [0.7938]** | 0.5668 | 20.3 (50.6) | 285,696 | 595,065 (46,201) |
| `foam_onesided` | 0.5436 [0.5776] | 0.7531 [0.7332] | 0.7334 | 19.4 (48.5) | 488,448 | 570,561 (21,697) |
| `adamw` | 0.9369 [0.9819] | 0.6006 [0.5843] | 1.2225 | 15.5 (38.7) | 482,304 | 549,129 (265) |
| `adagrad` | 1.4850 [1.5574] | 0.4663 [0.4455] | 1.8837 | 15.3 (38.2) | 241,152 | 549,011 (147) |

**equal-wall-clock**: `muon_scaled`는 AdamW 최종 KL에 **11.09 s** (speedup **1.40×** [worst 1.264]), AdamW 완료 시각 KL 0.6107 [0.7186] vs AdamW 0.9369; `foam` 11.71 s (**1.34×**), KL 0.7097 [0.8497]; `adagrad` 도달 못함(KL 1.4993). AdamW 15.41 s.

**정직 판정 — 논문의 네거티브("행렬 옵티마이저 이득이 KL 증류에서 사라진다")는 이 설정에서 재현되지 않았다**: Muon(wd 보정)과 FOAM이 AdamW/AdaGrad를 KL·정확도·wall-clock 모두에서 이겼다 (Muon KL 0.435 vs AdamW 0.937 = 2.15× 낮음; `ADOPT`). AdaGrad는 AdamW보다도 나빴다. 차이점: 우리 Part 2는 **동일 크기(64k) 학생을 랜덤 초기화에서** 온라인 forward-KL로 학습하는 짧은 수평선(400 steps)이며, 논문의 대규모 사전학습 수평선/이질 교사 설정과 다르다 — 이 소형 세계에서는 주파수-가중(preconditioned) 행렬 업데이트가 KL 회귀 목적에서도 명확히 유리하다.

---

## 4. Part 3 — Backprop-Free `GaNsZO` 소형 체크 (`arXiv:2612.07143v2`, 3 seeds, 300 steps)

**과제**: Part 1 AdamW 체크포인트를 upper 8 도메인 규칙이 +1 이동한 스트림에서 미세조정. 초기 평가 CE **4.9298** (acc 0.41, identity 규칙에서는 CE 0.193/acc 0.948). 목표 CE = 초기와 backprop 최종의 중간값(seed별 2.27–2.84).

| Method | final val CE mean [worst] | final acc mean | wall s (ms/step) | 목표 도달 step | 역전파 |
|---|---|---|---|---|---|
| `mezo` (lr 1e-4, ε 1e-3) | 4.4324 [4.7065] | 0.3365 | 10.6 (35.4) | 미도달 (0/3, censored) | 없음 (2 fwd) |
| `ganszo` (λ 0.01, α_max 0.05) | **4.4066** [4.7472] | 0.3393 | 10.0 (33.2) | 미도달 (0/3, censored) | 없음 (2 fwd) |
| `adamw_backprop_ref` | 0.1584 [0.1780] | 0.9633 | 5.7 (18.9) | **13.2 [14.6]** (3/3) | full backprop |

- **GaNsZO = 2회 순전파에서 Gauss-Newton scalar stepsize**: `g_z=(L+−L−)/2ε`, `J=(logits+−logits−)/2ε`, `h_z=mean_sup Var_p(J)`, `α=clip(−g_z/(h_z+λ), ±α_max)`. 실측 **|α| p95 = 0.00238**, h_z 중앙값 8,673, **α_max 클립 발동 0 step** — 실질적으로 lr이 필요 없는 무보정 스텝이었다 (보정은 λ/α_max 1점 고정 + 클립 비결합 확인만).
- **MeZO vs GaNsZO**: 평균 CE는 GaNsZO가 0.026 낮지만 최악 seed는 0.041 높다 → 게이트 판정 `REJECT_WORST_REGRESS` (crest), acc 차이는 동률. 300 steps에서는 두 ZO 모두 사실상 미동(CE 4.93→4.41)으로, **backprop 기준선과는 비교 불가 수준**이며 GaNsZO가 MeZO보다 결정적으로 낫다고 말할 수 없다 (정직: 동급).
- **메모리 (fresh subprocess peak RSS `VmHWM`, 3회 반복 min / median)**

| Run | peak RSS min KB | median KB | control 대비 min Δ KB | 해석적 tensor bytes (fp32) |
|---|---|---|---|---|
| control (import+모델 로드만) | 247,592 | 248,012 | 0 | params 241,152 B |
| `mezo` (20 steps) | 251,740 | 259,620 | **+4,148** | z 241,152 B · grad 0 · opt state 0 |
| `ganszo` (20 steps) | 257,000 | 259,428 | **+9,408** | z 241,152 B + logits± 393,216 B · grad 0 · opt state 0 |
| `adamw_backprop_ref` (20 steps) | 264,548 | 265,004 | **+16,956** | grad 241,152 B + Adam m,v 482,304 B + autograd 활성 |

- 두 ZO 모두 역전파·그래디언트·옵티마이저 상태가 **0 B**여서 backprop AdamW보다 peak RSS가 4–8 MB 낮지만(피크의 ~4–7%, 나머지는 ~230 MB 인터프리터/python+torch 바닥), 60k 초소형 모델에서는 GaNsZO의 logits± 추가분(+393 KB 해석적, RSS median 동일)이 노이즈 안에 묻힌다.
- **ZO 벽시계 역전**: ZO는 2회 순전파인데도 step당 wall이 backprop의 ~1.8× (35.4 vs 18.9 ms/step — 매 step `parameters_to_vector`/`vector_to_parameters`/`randn(60k)` 벡터 연산 오버헤드). tiny 모델이라 backprop이 더 빠르고, 가중치-크기 모델에서 ZO 메모리 이득이 커지는 스케일과 정반대인 지점.

---

## 5. 검증 · 게이트 · 산출물

- **kerna-harness v2.1.0 `matched-flops --strict-budget-cap`**: **ALLOW** — claims 41, win 20, block 0, warn 0, **budget_cap_checked 15, exceeded 0** (`results/r65_gate_matched_flops_2027-01-02.json`). strict-budget-cap 정책: candidate FLOPs ≥ baseline FLOPs인 claim에만 flops 필드 선언; 더 적은 FLOPs로 이기는 claim(ZO 메모리, FLOPs-to-target)은 flops 필드 생략하고 수치를 note에 명시.
- **`crest-strict`**: 41 evaluations = **20 STRICT_IMPROVE / 20 REJECT_TIE_NOISE / 1 REJECT_WORST_REGRESS** (ganszo vs mezo final CE worst-seed) (`results/r65_gate_crest_strict_2027-01-02.json`).
- **`leakage-audit`**: **CLEAN** — train 384 / eval 256 samples, exact 0 / near 0 / total 0 (`results/r65_gate_leakage_2027-01-02.json`).
- **`efficiency-roofline`**: 12 claim(Part 1 ×5, Part 2 ×4, Part 3 ×3) 모두 **HONEST** (코드/플래그 0) — logical sparsity 0(밀집), achieved MFU(1-core AVX-512 FP32 peak 166.4 GF/s 대비) 4.8–17.7%는 공유 호스트 실측치이며 MFU 우위를 주장하지 않음 (`results/r65_gate_efficiency_roofline_2027-01-02.json`, `results/claims/r65_roofline_report_*.json`).
- **`anti-soup`**: 3 spec 모두 **BLOCK_OVERLAP** (stacking 금지 → 1:1 arm만) (`results/r65_gate_antisoup_*_2027-01-02.json`).
- **단위 테스트**: `tests/test_core.py` **87/87 PASS** (`results/test_results_2027-01-02.json`).
- **보정 자료(seed 100만)**: `r65_pilot_calibration_2027-01-02.json` (+detail), `r65_pilot_calibration_p2_2027-01-02.json`, `r65_pilot_calibration_p3_2027-01-02.json` (+detail) — lr/shrinkance 그리드·teacher 메타·GaNsZO α 분포 기록.
- **원자료**: `r65_part1_agg_2027-01-02.json`, `r65_part2_agg_2027-01-02.json`, `r65_part3_agg_2027-01-02.json`, `r65_part3_mem_probe_2027-01-02.json`, `r65_summary_2027-01-02.json`, `r65_crest_evals_2027-01-02.json`, `results/runs/*.json`(36 runs), `results/data/*.jsonl`, `results/ckpt/*.pt`(로컬 전용).

---

## 6. 판정 및 정직한 한계

- **판정**: `CONDITIONAL_ADOPT`
  - **Part 1**: `muon_default_wd` / `muon_scaled_wd` / `foam_onesided` **ADOPT** (equal-token; equal-FLOPs 기준 1.27–1.31× 절약). **SpikeFlat-KL REJECT** (AdamW 근소 패배; state 이득 65.6%는 확인). **Muon wd-함정은 이 규모에서 재현 실패** (shrinkage 3.9× vs 논문 7–200×; wd 스케일 보정은 동률). **equal-wall-clock은 AdamW 승** (NS5/전처리 CPU 오버헤드 — d=64 소형 모델의 wall-clock은 FLOPs 회계와 크게 다르다).
  - **Part 2**: 논문의 네거티브 **재현 안 됨** — Muon(wd 보정)·FOAM이 KL 증류에서도 AdamW/AdaGrad를 크게 이김 (ADOPT 방향이 아니라 "부정적 전이 가설 기각" 증거).
  - **Part 3**: GaNsZO는 lr 없이 MeZO와 동급 (평균 CE 소폭 우위, worst-seed 열위 → `REJECT_WORST_REGRESS`), 300 steps에서 두 ZO 모두 목표 미달; backprop-free 메모리 절약은 peak RSS −4~−8 MB로 확인, GaNsZO 자체의 추가 이득(–43% VRAM은 HiZOO 대비 주장)은 이 초소형 모델에서 측정 불가.
- **한계**:
  1. 모델이 60,288 params·d=64 정사각 행렬뿐인 장난감 규모. 논문 수치(124M–760M, 417M, 300M, Llama-3.1-8B)의 재현이 아니며 구현은 논문 서술 수준의 알고리즘 재구성이다 (FOAM: 입력측 Kronecker+factored moment; SpikeFlat-KL: 양측 저랭크 whitener+factored moment, d² 버퍼 0; GaNsZO: 2회 순전파 Var_p(J) GN scalar step).
  2. SpikeFlat-KL의 "<½ FP32 AdamW 상태"는 d=64에서 57.8%(행렬 상태)/65.6%(전체)로 미달 — 유한 폭 오버헤드 `(r+0.5)/d` 때문이며 d→∞에서 50%에 접근한다. BF16 AdamW 대비 115.6%로 논문의 "35% below BF16"은 재현하지 못했다.
  3. wall-clock은 공유 4-vCPU 호스트(load avg 8–18) 측정으로 노이즈가 크다(같은 seed 순차 짝지음·median은 아니고 3 seed 평균, 환경 독립 지표로 equal-FLOPs 파생치 병기).
  4. Part 2는 동일 크기 학생·랜덤 초기화·400 steps 온라인 forward-KL 단일 설정만 탐색 (사전학습된 학생, 이질 교사, reverse-KL, 긴 수평선 미탐색).
  5. Part 3은 단일 shifted-규칙 과제(초기 CE 4.93) 1점, ε=1e-3 고정, MeZO/GaNsZO 모두 순전파 2회 외의 가속(ZO-Adam, HiZOO, 배치 방향 샘플링 등) 미탐색; 목표 CE 도달은 전부 censored라 "수렴 steps"는 사실상 미달 정보만 제공.
  6. 3 seeds + worst seed 표본은 작고, `adamw_backprop_ref`는 참고 기준선(메모리/수렴)이며 옵티마이저 arm 비교 대상이 아니다.
