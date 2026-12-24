# Plan: USRP n78 Step 1 — Multi-PCI `LS + 2D Linear` A-MMSE & PBCH BLER(MIB CRC) 검증

- **워크트리 / 브랜치**: `c:\workspace\nr_ics-usrp-step1-pbch-bler-ammse` (`feat/usrp-step1-pbch-bler-ammse`, base `ba6165e`)
- **목표**: [`configs/usrp_n78_ssb_spec.json`](configs/usrp_n78_ssb_spec.json) Step 1 통과 기준(`MIB CRC Pass, BLER <= 1%`) 하에서, 다중 PCI(`v = PCI mod 4 ∈ {0,1,2,3}`)의 `LS + 2D Linear` 사전 보간 입력(`720 RE`)을 사용하는 고정 `global_token` A-MMSE 선형 필터의 `PBCH-432` NMSE 및 PBCH BLER 성능을 고전 추정기 및 이론 하한과 공정 비교한다.

---

## 1. 확정 설계 스펙 (`/grill-me` 합의)

| 항목 | 확정 내용 |
| :--- | :--- |
| **시나리오** | `tdl_b_usrp_n78_step1` (NLOS, DS 100–300 ns, 5–40 km/h), `tdl_d_usrp_n78_step1` (LOS, DS 30–100 ns, 120–300 km/h) |
| **잔여 동기 오차** | `Residual STO ∈ [-4, +4] samples (@ N_FFT=512, ±260.42 ns)`, `Residual CFO ∈ [-350, +350] Hz (±4.2°/sym)` |
| **PCI 처리** | 다중 PCI 계층화 샘플링 (`stratify_pci=True`, `v ∈ {0,1,2,3}` 균등) |
| **데이터셋 규모 & 분할** | 각 **20,000 독립 궤적** (`frames_per_traj=1`), `trajectory_id` 기준 Zero-Leakage 분할 (**Train 12,000 / Val 4,000 / Test 4,000**), `seed=42` |
| **사전 보간기 (`Interp_v`)** | **`LS + 2D Linear`** (심볼 1·3은 comb-4 1D 선형 보간 + boundary hold, 심볼 2는 외곽 `0..47, 192..239` 1D 선형 보간 + 중앙 SSS 공백 `48..191`은 심볼 1·3 평균으로 보간 → `v`-무관 연속 `240×3 = 720 RE` 입력 `H_init`) |
| **A-MMSE 모델** | **고정 `global_token` 선형 필터만** ($\mathbf{W}_{\mathrm{A\text{-}MMSE}} \in \mathbb{C}^{720 \times 720}$, 추론 시 $\hat{\mathbf{h}} = \mathbf{W}\hat{\mathbf{h}}_{\mathrm{init}}$ 단일 행렬곱, `RA-A-MMSE` 제외) |
| **학습 SNR 전략** | **SNR별 개별 필터 $\mathbf{W}(\mathrm{SNR})$** 학습 (원 논문 IEEE TWC 2026 방식) |
| **SNR 스윕 (9점)** | **`[-8, -6, -4, -2, 0, 2, 5, 10, 20] dB`** (BLER waterfall `-8~+5 dB` + 고SNR STO/CFO floor `10~20 dB`) |
| **학습 손실 함수** | **`PBCH-432` Masked NMSE Loss** (각 샘플의 `v = pci[b] % 4`에 해당하는 실제 PBCH 432 RE에만 정규화 NMSE 적용 → SSS 공백 제외, 고SNR 수렴 개선) |
| **PBCH RX & BLER** | 3GPP TS 38.212 GPU-native PBCH 인코더 · 1T1R MMSE 등화 · QPSK Demapper · Polar SCL-8 + CRC-24C 벡터화 디코더 (`a183c22` 이식) |
| **등화/LLR $\sigma^2$ & 정규화** | Step 1 시뮬레이션은 참 $\sigma^2$ 사용(추정기 자체 격차 순수 비교); `NRdump` 스칼라 정규화($\sqrt{P_{\mathrm{est}}}$ 동시 정규화 + $\sigma^2/P_{\mathrm{est}}$)는 별도 헬퍼로 구현 및 단위 테스트 |

---

## 2. 아키텍처 및 수학적 정합성

1. **선형 보간 연산자 $\mathbf{B}_v^{(2\mathrm{D})} \in \mathbb{R}^{720 \times 144}$**:
   - 각 $v \in \{0, 1, 2, 3\}$에 대해 역회전 파일럿 $\mathbf{r}_p = \mathbf{D}_p^{\mathsf{H}}\mathbf{y}_p \in \mathbb{C}^{144}$로부터 $\hat{\mathbf{h}}_{\mathrm{init}} = \mathbf{B}_v^{(2\mathrm{D})}\mathbf{r}_p \in \mathbb{C}^{720}$ 생성.
   - 심볼 1(`m_rel=0`), 심볼 3(`m_rel=2`): 60개 파일럿 기반 1D 선형 보간(boundary hold).
   - 심볼 2(`m_rel=1`): 좌측 `k ∈ [0, 47]`(12 파일럿)과 우측 `k ∈ [192, 239]`(12 파일럿)은 각각 1D 선형 보간(boundary hold), 중앙 SSS 구간 `k ∈ [48, 191]`은 `0.5 * (H_init[k, 0] + H_init[k, 2])` (심볼 1·3 평균)로 선형 결합.
2. **A-MMSE `global_token` (`L_in = 720`, `NM = 720`)**:
   - `AMMSEModel(num_pilots=720, n_subcarriers=240, n_symbols=3, num_heads_1=24, num_heads_2=3, d_ffn_mult=2, filter_mode="global_token")`
   - `B=1` 인코더/디코더 구조로 $\mathbf{W}_{\mathrm{A\text{-}MMSE}} \in \mathbb{C}^{720 \times 720}$ 생성 후, 배치 추론은 순수 선형 행렬곱 `h_init @ W.T`만 수행.
   - 수학적 검증 기준선: `Sample Plug-in 2D-LMMSE (on H_init, v-agnostic)`가 $\mathbf{W}\hat{\mathbf{h}}_{\mathrm{init}}$ 클래스의 닫힌해(closed-form optimum)이므로 A-MMSE 수렴 여부를 직접 검증 가능.
3. **`PBCH-432` Masked NMSE Loss**:
   $$\mathcal{L}_{\mathrm{PBCH\text{-}NMSE}} = \frac{1}{B}\sum_{b=1}^{B} \frac{\left\|\hat{\mathbf{h}}_{b,\mathcal{D}(v_b)} - \mathbf{h}_{b,\mathcal{D}(v_b)}\right\|_2^2}{\max\left(\left\|\mathbf{h}_{b,\mathcal{D}(v_b)}\right\|_2^2, 10^{-12}\right)}$$
   여기서 $\mathcal{D}(v_b)$는 `v_b = pci[b] % 4`에 대응하는 432 PBCH RE 인덱스 집합.
4. **1T1R PBCH 등화 & Polar SCL-8 디코딩**:
   - PBCH 432 RE 추출: $y_{d,k} = h_{d,k} x_{d,k} + z_{d,k}$, $z_{d,k} \sim \mathcal{CN}(0, \sigma^2)$.
   - 1T1R Unbiased MMSE/MRC 등화: $\hat{x}_k = \frac{\hat{h}_k^*}{|\hat{h}_k|^2 + \epsilon} y_{d,k}$, 유효 잡음 분산 $\mathrm{no\_eff}_k = \frac{\sigma^2}{|\hat{h}_k|^2 + \epsilon}$ (Sionna `LMMSEEqualizer` 1T1R과 동일 LLR 스케일).
   - Sionna `Demapper("app", "qam", 2)` → PBCH 스크램블링 해제 → Circular buffer 864→512 LLR 결합 → Sub-block 역인터리빙 → `PolarSCLDecoder(list_size=8, crc_degree="24C")` → MIB 24-bit CRC 판정 (`crc_ok`).

---

## 3. 공정 비교 대상 (Estimators)

1. `LS + 1D Linear` (`MultiShiftEstimatorWrapper`, boundary hold)
2. `LS + 2D Linear` (`MultiShiftEstimatorWrapper`, 심볼 2 중앙 심볼 1·3 평균)
3. `LS + FIR (OAI filt8)` (`MultiShiftEstimatorWrapper`, Q14)
4. `1D-LMMSE` (Train 표본 주파수 공분산, `MultiShiftEstimatorWrapper`)
5. `Nominal-Mismatched 2D-LMMSE` (`MultiShiftEstimatorWrapper`)
6. `Sample Plug-in 2D-LMMSE (on H_init)` (Train 표본 기반 `v`-무관 `720×720` 최적 선형 필터 — A-MMSE 수렴 기준)
7. `Sample Plug-in 2D-LMMSE (on r_p)` (Train 표본 기반 `v`별 `720×144` 최적 선형 필터)
8. **`A-MMSE (LS-2D + global_token)`** (본 실험 대상)
9. `Empirical 2D-LMMSE [Ref]` (Test 참 공분산 하한 Reference)
10. `Perfect CSI [Ref]` (이상적 채널 추정 BLER 하한 Reference)

---

## 4. 구현 파일 및 검증 체크리스트

- [ ] **PBCH Polar 체인 & 스칼라 정규화**:
  - `src/standard/pbch.py`: 3GPP TS 38.212 BCH/PBCH 인코더·디코더(`PolarEncoder`, `PolarSCLDecoder`, `CRCEncoder`, `Mapper`, `Demapper`, 벡터화 Gold 시퀀스), 1T1R MMSE 등화 + EVM + BLER 헬퍼, `NRdump` 스칼라 $\sqrt{P_{\mathrm{est}}}$ 동시 정규화 헬퍼 (`normalize_nrdump_scalar`)
- [ ] **LS 2D Linear & `H_init` 기반 Plug-in 2D-LMMSE**:
  - `src/baselines/estimators.py`: `LS2DLinearEstimator` (`W_ls2d ∈ C^{720×144}`), `HInitPluginLMMSE2DEstimator` (`W ∈ C^{720×720}` closed-form on `H_init`) 추가
- [ ] **`PBCH-432` Masked NMSE Loss**:
  - `src/models/losses.py`: `pbch_masked_nmse_loss(h_pred, h_true, pci, grid_mode)` 추가
- [ ] **Step 1 학습 · NMSE/BLER 평가 러너 & CLI**:
  - `src/eval/step1_runner.py`: 다중 PCI `LS + 2D Linear` 입력 A-MMSE 학습 (`CosineAnnealingLR` / `ReduceLROnPlateau` + `EarlyStopping`), 전체 추정기 NMSE(`PBCH-432`, `Full-720`) + `PBCH BLER` + `EVM (%)` 동시 평가
  - `configs/step1_usrp_n78_pbch_bler.json`: 확정 스펙 JSON 설정
  - `scripts/run_step1_usrp_pbch_bler.py`: 데이터 생성/캐싱 → 9 SNR 학습 → NMSE/BLER/EVM 리포트 CSV/JSON & 그래프(`reports/figures/`) 생성 CLI
- [ ] **단위 테스트 (`pytest`)**:
  - `tests/test_pbch_and_step1.py`:
    - PBCH Encode → Ideal AWGN → Decode 0-bit error & CRC Pass (다중 PCI `v=0,1,2,3`, 다양한 `ssb_index`)
    - `normalize_nrdump_scalar` 스케일 불변성 (등화 출력 & LLR & CRC 동일성 검증)
    - `LS2DLinearEstimator` 파일럿 위치 보존 + 심볼 2 중앙 평균 + `v`-별 선형성 검증
    - `pbch_masked_nmse_loss` SSS 공백 그래디언트 0 검증
    - `A-MMSE (num_pilots=720, global_token)` 차원·단일 행렬곱 등가성·스모크 학습 검증
- [ ] **Step 1 본 실험 실행 & 리포트**:
  - `tdl_b_usrp_n78_step1` & `tdl_d_usrp_n78_step1` 20k 궤적, 9 SNR 실행
  - `BLER <= 1%` 달성 SNR 및 추정기별 이득, `A-MMSE` vs `Sample 2D-LMMSE (on H_init / on r_p)` 격차 정리
