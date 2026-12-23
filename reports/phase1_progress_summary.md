# Phase 1 진행 상황 정리 — 5G NR SSB / PBCH DM-RS A-MMSE 채널 추정

> **최종 업데이트**: 2026-12-21  
> **환경**: Python 3.11 / PyTorch 2.9.1+cu128 / NVIDIA Sionna 2.2.1 / RTX 3060 12GB (`seed = 42`, TensorFlow 미사용)  
> **테스트 상태**: `pytest` **37/37 통과 (5.48s)**, `NRdump/` 및 `references/` 원본 미수정 확인

---

## 1. 실험 개요

원본 논문 및 레포지토리([`TaeJun1999/Attention-aided-MMSE`](https://github.com/TaeJun1999/Attention-aided-MMSE.git), Asilomar 2025 / IEEE TWC 2026)의 **Neural Filtering** 패러다임(추론 시 비선형 활성화 없이 단일 선형 행렬-벡터 곱 $\hat{\mathbf{h}} = \mathbf{W}\mathbf{r}_p$)을 5G NR 초기 접속(DL Sync) **SSB 내 PBCH DM-RS 채널 추정**에 PyTorch + Sionna 2.2+ 네이티브로 구현하고 `TDL-B` / `TDL-D` 기준 1차 실험을 완료했습니다.

- **핵심 참조 문서**:
  - [AGENTS.md](file:///C:/Users/i2coinslab/orca/nr_ics/AGENTS.md)
  - [README.md](file:///C:/Users/i2coinslab/orca/nr_ics/README.md)
  - `references/2025_Attention_Aided_MMSE_for_OFDM_Channel_Estimation_md/` (Asilomar 2025)
  - `references/2026_Learning_MMSE_Filters_for_OFDM_Channel_Estimation_md/` (IEEE TWC 2026 / `arXiv:2506.00452`)
  - `references/2026_Attention_Aided_MMSE_with_Ridge_Denoising_md/` (Phase 2 예정: `arXiv:2608.15945v1`)

---

## 2. 훈련 데이터 및 3GPP SSB / PBCH DM-RS 구성

### 2.1 자원 그리드 규격 ([src/standard/ssb.py](file:///C:/Users/i2coinslab/orca/nr_ics/src/standard/ssb.py))

3GPP TS 38.211 기준 1개 SSB는 `240 × 4 = 960 RE`이며, Phase 1은 `pbch_symbols` 모드(**심볼 1~3, `240 × 3 = 720 RE`**)를 기본 타겟으로 사용하고, 설정(`grid_mode: "full_ssb"`)으로 전체 `240 × 4 = 960 RE` 전환이 가능합니다.

| SSB 심볼 | PSS | SSS | Guard/Null | PBCH DM-RS (`v = PCI % 4`) | PBCH 데이터 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 심볼 0 *(기본 제외)* | 127 (`k=56..182`) | — | 113 (`0..55, 183..239`) | 0 | 0 |
| **심볼 1** | — | — | — | **60** (`4n+v`, `n=0..59`) | 180 |
| **심볼 2** | — | 127 (`k=56..182`) | 17 (`48..55, 183..191`) | **24** (`0..47`: 12, `192..239`: 12) | 72 |
| **심볼 3** | — | — | — | **60** (`4n+v`, `n=0..59`) | 180 |
| **합계** | 127 | 127 | 130 | **144 (`L=144`)** | **432** |

- **고정 설정**: `pci = 0` ($v = 0$), `i_ssb = 0`, `n_hf = 0`, 열-우선(column-major) 벡터화 $\mathrm{vec}(\mathbf{H}) \in \mathbb{C}^{720}$ (`idx = k + 240 * m_rel`).
- **시각화**: [gt_ssb_grid_layout.png](file:///C:/Users/i2coinslab/orca/nr_ics/reports/figures/gt_ssb_grid_layout.png)

### 2.2 입력($\mathbf{r}_p$) · 정답($\mathbf{H}$) 생성 및 분할 구조

```text
[Sionna TDL] 정답 채널 H ∈ C^{240×3} (평균 RE 전력 1.0 정규화)
   │
   ├─▶ [정답 Target] vec(H) ∈ C^{720}
   │
   └─▶ [파일럿 추출] h_p ∈ C^{144} (심볼 1: 60, 심볼 2: 24, 심볼 3: 60)
         └─▶ y_p = D_p · h_p + z_p   (D_p = diag(x_p), QPSK Gold 시퀀스, z_p ~ CN(0, σ²I))
               └─▶ [파일럿 위치 LS 역회전] r_p = D_p^H · y_p = h_p + z̄_p ∈ C^{144}
                     └─▶ 추정기 입력 (LS / 1D-LMMSE / 2D-LMMSE / A-MMSE / RA-A-MMSE / Oracle)
```

- **데이터셋 분할** ([src/data/dataset.py](file:///C:/Users/i2coinslab/orca/nr_ics/src/data/dataset.py)): 총 `44,000` 연속 프레임에 대해 엄격한 시간순 **Zero-Leakage 분할** 적용 (`verify_zero_leakage` 통과)
  - **Train**: `0 .. 35,999` (36,000 프레임)
  - **Val**: `36,000 .. 39,999` (4,000 프레임)
  - **Test**: `40,000 .. 43,999` (4,000 프레임)
- **캐시 파일**:
  - [tdl_b_pbch_symbols_44000.pt](file:///C:/Users/i2coinslab/orca/nr_ics/data/processed/tdl_b_pbch_symbols_44000.pt) (254 MB)
  - [tdl_d_pbch_symbols_44000.pt](file:///C:/Users/i2coinslab/orca/nr_ics/data/processed/tdl_d_pbch_symbols_44000.pt) (254 MB)

---

## 3. 채널 모델 설정 및 실측 통계

### 3.1 생성 파라미터 ([src/data/tdl_generator.py](file:///C:/Users/i2coinslab/orca/nr_ics/src/data/tdl_generator.py))

| 항목 | TDL-B ([tdl_b_3p5g_1t1r.json](file:///C:/Users/i2coinslab/orca/nr_ics/configs/tdl_b_3p5g_1t1r.json)) | TDL-D ([tdl_d_3p5g_1t1r.json](file:///C:/Users/i2coinslab/orca/nr_ics/configs/tdl_d_3p5g_1t1r.json)) |
| :--- | :---: | :---: |
| 전파 환경 / 안테나 / 도메인 | NLOS / 1T1R / OFDM 주파수 도메인 | LOS / 1T1R / OFDM 주파수 도메인 |
| 반송파 / SCS / 심볼율 | 3.5 GHz / 30 kHz / 28,000 Hz | 3.5 GHz / 30 kHz / 28,000 Hz |
| 기준 `delay_spread_s` / `speed_kmh` | 100 ns / 30 km/h | 100 ns / 120 km/h |
| `nonstationary_drift` (`chunk_frames=2000`, 22청크) | `DS: 60 → 160 ns`, `speed: 21 → 42 km/h` 단조 증가 | `DS: 60 → 160 ns`, `speed: 84 → 168 km/h` 단조 증가 |
| 청크별 Sionna 호출 방식 | `TDL(..., batch_size=1)` | `TDL(..., batch_size=1)` |

### 3.2 실측 통계 (시각화로 확인된 특성)

| 지표 | TDL-B (Train / Test) | TDL-D (Train / Test) |
| :--- | :---: | :---: |
| 평균 RE 전력 | `1.0000` / `1.0001` | `1.0000` / `1.0000` |
| 실측 IFFT `Tau_rms` | `460.08 ns` / `469.47 ns` | `513.88 ns` / `532.76 ns` |
| 주파수 상관 `|R_f(4)|` | `0.9970` / `0.9931` | `0.9971` / `0.9937` |
| **주파수 상관 `|R_f(24)|`** | **`0.9086` / `0.8270` (격차 0.082)** | **`0.9734` / `0.9666` (격차 0.007)** |
| 시간 상관 `|R_t(1)|` | `0.999884` / `0.999764` | `0.999564` / `0.999247` |
| 시간 상관 `|R_t(2)|` | `0.999536` / `0.999059` | `0.998261` / `0.997002` |

- **시각화**: [gt_tdl_timeline_drift.png](file:///C:/Users/i2coinslab/orca/nr_ics/reports/figures/gt_tdl_timeline_drift.png), [gt_covariance_and_pdp.png](file:///C:/Users/i2coinslab/orca/nr_ics/reports/figures/gt_covariance_and_pdp.png), [gt_sample_frames.png](file:///C:/Users/i2coinslab/orca/nr_ics/reports/figures/gt_sample_frames.png)

### 3.3 현재 데이터 생성에서 확인된 구조적 한계

1. **청크별 단일 궤적(`batch_size=1`) & 매우 높은 시간 상관**: 30 kHz SCS(`T_sym = 35.7 µs`)에서는 SSB 3심볼 간 채널 변화가 극히 작아(`|R_t(1)| ≈ 0.9999`), 22개 청크가 실질적으로 독립 실현 22개 수준에 그쳐 `TDL-B` 청크별 `Tau_rms`가 `415~505 ns`로 크게 출렁입니다.
2. **단조 증가 `delay_spread` 드리프트(`60 → 160 ns`)**: Test(`40,000..43,999`)가 항상 Train(`60~141 ns`)에 없던 최대 지연 확산(`155~160 ns`) 구간에만 배치되어, `TDL-B` Test의 `500~900 ns` 대역 전력이 Train 대비 `+6~8 dB` 높습니다.

---

## 4. 구현된 채널 추정 방법

### 4.1 고전 Baselines 및 이론적 하한 ([src/baselines/estimators.py](file:///C:/Users/i2coinslab/orca/nr_ics/src/baselines/estimators.py))

모든 추정기는 동일한 QPSK 역회전 파일럿 $\mathbf{r}_p \in \mathbb{C}^{144}$을 입력받아 $\hat{\mathbf{h}} \in \mathbb{C}^{720}$을 출력합니다.

| 기법 | 분류 | 동작 방식 |
| :--- | :---: | :--- |
| **`LS` (+ 보간)** | 경쟁 Baseline | 파일럿 144 RE 역회전 값 $\mathbf{r}_p$에 심볼별 1D 선형 주파수 보간(심볼 2 중앙 SSS 공백 `k=48..191` 포함) |
| **`1D-LMMSE`** | 경쟁 Baseline | Train 표본 주파수 공분산 $\tilde{\mathbf{R}}_f \in \mathbb{C}^{240\times240}$ 기반 심볼별 독립 LMMSE (시간축 정보 미사용 → 심볼 2 SSS 공백 복원 한계) |
| **`Nominal-Mismatched 2D-LMMSE`** | 경쟁 Baseline | 균일 PDP($\tau_{\max}=2.34\ \mu\mathrm{s}$, Normal CP) $\otimes$ Jakes($f_{d,\mathrm{nom}}=50\text{ Hz}$) 해석적 공분산 기반 2D-LMMSE |
| **`Sample Plug-in 2D-LMMSE`** | 경쟁 Baseline | Train 36,000 프레임 표본 2차 모멘트 $(\tilde{\mathbf{R}}_{\mathbf{h}\mathbf{h}_p}, \tilde{\mathbf{R}}_{\mathbf{h}_p\mathbf{h}_p})$ 기반 단일 고정 2D-LMMSE 필터 |
| **`Test-Pop Oracle LMMSE [Ref]`** | 이론 하한 | **Test 4,000 프레임 참 공분산**으로 계산한 단일 고정 선형 필터 (고정 $\mathbf{W}$ 클래스의 최하한) |
| **`Per-Frame Oracle LMMSE [Ref]`** | 이론 하한 | **프레임 $t$의 참 채널 $\mathbf{h}(t)$** 기반 랭크-1 필터 (원 논문 TWC 2026 Eq. 35–36, 극단적 하한) |

### 4.2 A-MMSE & RA-A-MMSE ([src/models/ammse.py](file:///C:/Users/i2coinslab/orca/nr_ics/src/models/ammse.py), [src/models/ra_ammse.py](file:///C:/Users/i2coinslab/orca/nr_ics/src/models/ra_ammse.py))

- **아키텍처**:
  - `global_token` (`(1, 2, 144, 1)`, `randn * 0.02`) → Linear Embedding(`1 → 240, bias=False`) + `pilot_pos_emb` (`(1, 288, 240)`, `std=1.0`)
  - **Stage 1 Frequency Encoder**: `d_model1 = 240`, `num_heads_1 = 60` (`head_dim = 4`), `d_ffn = 576`
  - **Stage 2 Temporal Encoder**: `d_model2 = 720`, `num_heads_2 = 3` (`head_dim = 240`), `d_ffn = 576`
  - **메모리 효율화 `TokenWiseResidualFC`**: `(B, 288, 720)` 토큰 축 유지, 3단 Residual Linear+GELU+LayerNorm + `fc4` (`normal_(0, 1e-3)` 초기화) → `(B, 2, 144, 720)` → $\mathbf{W}_{\mathrm{A\text{-}MMSE}} \in \mathbb{C}^{720 \times 144}$
  - `global_token` 모드(`B=1`)에서 `TransformerEncoderBlock` 드롭아웃 비활성화로 단일 필터 내 노이즈 유입 차단
- **학습 설정** ([src/eval/runner.py](file:///C:/Users/i2coinslab/orca/nr_ics/src/eval/runner.py)):
  - GPU 상주(`cuda:0`) 학습, SNR별 단일 결정론적 노이즈 실현, `Adam(lr=3e-4)`, `ReduceLROnPlateau(factor=0.7, patience=4)`, `EarlyStopping(patience=15)`, gradient norm clipping `1.0`, `batch_size=256`, `epochs=120`
  - 손실: `complex_mse_loss` (기본) 및 `complex_huber_loss(delta=1.0)` (`TDL-D` 비교)
  - 지원 필터 모드: `global_token` *(Phase 1 실험 완료)*, `trainable_shared`, `per_sample`, `hybrid` *(구현 완료, 미실험)*
- **RA-A-MMSE**: 고정 $\mathbf{W}_{\mathrm{A\text{-}MMSE}}$ 위에 실수 캐스케이드 $(\mathbf{U}_s, \mathbf{V}_s)$ 학습 후 `complex128` SVD로 $\mathbf{W}_{\mathrm{RA}} = \mathbf{A}\mathbf{B}^{\mathsf{T}}$ 분해 (오차 `< 1e-4` 검증).
  - 랭크 비율 ($L=144$): **`r = 72`** (50%, `[72]`), **`r = 36`** (25%, `[72, 36]`), **`r = 14`** (~10%, `[72, 36, 14]`).

---

## 5. Phase 1 정량 실험 결과

### 5.1 전체 요약 (`0–30 dB` 평균 NMSE 및 추론 복잡도)

원본: [phase1_complexity.csv](file:///C:/Users/i2coinslab/orca/nr_ics/reports/phase1_complexity.csv) | 그래프: [complexity_tradeoff.png](file:///C:/Users/i2coinslab/orca/nr_ics/reports/figures/complexity_tradeoff.png)

| 기법 | FLOPs | 실수 파라미터 | 메모리 (MB) | GPU 지연 (ms) | TDL-B 평균 NMSE | TDL-D 평균 NMSE | 전체 평균 NMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LS` (+ 보간) | 4,320 | 288 | 0.001 | 0.038 | -7.73 dB | -11.79 dB | -9.76 dB |
| `1D-LMMSE` | 275,040 | 69,120 | 0.264 | 2.200 | -11.56 dB | -16.71 dB | -14.14 dB |
| `Nominal-Mismatched 2D-LMMSE` | 828,000 | 207,360 | 0.791 | 0.038 | -22.05 dB | -17.23 dB | -19.64 dB |
| `Sample Plug-in 2D-LMMSE` | 828,000 | 207,360 | 0.791 | 0.038 | -21.48 dB | -22.09 dB | -21.78 dB |
| **`A-MMSE`** | 828,000 | 207,360 | 0.791 | 0.042 | **-21.09 dB** | **-22.07 dB** | **-21.58 dB** |
| `RA-A-MMSE (r=72)` | 496,080 (-40.1%) | 124,416 | 0.475 | 0.084 | -20.69 dB | -21.91 dB | -21.30 dB |
| `RA-A-MMSE (r=36)` | 247,320 (-70.1%) | 62,208 | 0.237 | 0.076 | -20.53 dB | -21.71 dB | -21.12 dB |
| `RA-A-MMSE (r=14)` | 95,300 (-88.5%) | 24,192 | 0.092 | 0.089 | -19.66 dB | -19.82 dB | -19.74 dB |

### 5.2 SNR별 핵심 수치 (`nmse_full_db`, 720 RE)

원본: [phase1_snr_sweep_tdl_b.csv](file:///C:/Users/i2coinslab/orca/nr_ics/reports/phase1_snr_sweep_tdl_b.csv), [phase1_snr_sweep_tdl_d.csv](file:///C:/Users/i2coinslab/orca/nr_ics/reports/phase1_snr_sweep_tdl_d.csv)  
그래프: [nmse_vs_snr_tdl_b.png](file:///C:/Users/i2coinslab/orca/nr_ics/reports/figures/nmse_vs_snr_tdl_b.png), [nmse_vs_snr_tdl_d.png](file:///C:/Users/i2coinslab/orca/nr_ics/reports/figures/nmse_vs_snr_tdl_d.png)

| 시나리오 / SNR | `LS` | `1D-LMMSE` | `Nominal 2D` | `Sample 2D` | **`A-MMSE`** | `RA (r=72/36/14)` | `Test-Pop [Ref]` | `Per-Frame [Ref]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TDL-B / 0 dB** | -1.08 | -7.89 | -8.61 | -12.53 | **-12.49** | -12.46 / -12.44 / -12.25 | -13.75 | -21.53 |
| **TDL-B / 15 dB** | -9.41 | -12.67 | -22.58 | -21.79 | **-21.74** | -21.40 / -21.29 / -20.19 | -27.01 | -36.67 |
| **TDL-B / 30 dB** | -10.32 | -13.59 | **-34.25** | -29.74 | **-27.16** | -27.09 / -26.76 / -25.19 | -40.42 | -51.70 |
| **TDL-D / 0 dB** | -1.52 | -11.69 | -6.80 | -14.47 | **-14.45** | -14.42 / -14.35 / -14.29 | -15.32 | -21.61 |
| **TDL-D / 15 dB** | -13.98 | -17.22 | -18.84 | -22.60 | **-22.59** | -22.51 / -22.33 / -20.30 | -25.94 | -36.70 |
| **TDL-D / 30 dB** | -17.23 | -20.28 | -24.48 | -28.25 | **-28.20** | -27.76 / -27.42 / -23.41 | -38.78 | -51.62 |

### 5.3 추가 분석 (Loss Ablation & SNR Mismatch)

- **`TDL-D` MSE vs Huber (`delta=1.0`)** ([phase1_loss_ablation_tdl_d.csv](file:///C:/Users/i2coinslab/orca/nr_ics/reports/phase1_loss_ablation_tdl_d.csv), [huber_vs_mse_tdl_d.png](file:///C:/Users/i2coinslab/orca/nr_ics/reports/figures/huber_vs_mse_tdl_d.png)):
  - 0~20 dB 및 30 dB에서 차이 `≤ 0.02 dB` (`30 dB`: MSE `-28.20 dB` vs Huber `-28.19 dB`).
  - `25 dB`에서만 MSE(`-27.28 dB`)가 Huber(`-26.57 dB`)보다 `0.71 dB` 우세.
- **SNR Mismatch (`train_snr = 0 / 15 / 30 dB`)** ([phase1_snr_mismatch_tdl_b.csv](file:///C:/Users/i2coinslab/orca/nr_ics/reports/phase1_snr_mismatch_tdl_b.csv), [phase1_snr_mismatch_tdl_d.csv](file:///C:/Users/i2coinslab/orca/nr_ics/reports/phase1_snr_mismatch_tdl_d.csv), [snr_mismatch_tdl_b.png](file:///C:/Users/i2coinslab/orca/nr_ics/reports/figures/snr_mismatch_tdl_b.png), [snr_mismatch_tdl_d.png](file:///C:/Users/i2coinslab/orca/nr_ics/reports/figures/snr_mismatch_tdl_d.png)):
  - `TDL-B` / `TDL-D` 모두 **중간 SNR(`15 dB`) 학습 필터**가 전 구간(`0~30 dB`)에서 가장 균형 잡힌 강건성을 보임 (예: `TDL-B` `15 dB` 학습 시 `0 dB: -12.59`, `15 dB: -21.74`, `30 dB: -22.87 dB`).
  - 반면 `0 dB` 학습 필터는 고 SNR에서 `-15.76 dB`(TDL-B) / `-17.08 dB`(TDL-D)로 조기 포화, `30 dB` 학습 필터는 `0 dB`에서 `-10.06 dB`(TDL-B) / `-8.84 dB`(TDL-D)로 노이즈 증폭 발생.

---

## 6. 논문 그래프 대비 차이점 진단

1. **`A-MMSE` vs `Sample Plug-in 2D-LMMSE`**:
   - 논문(Asilomar Fig. 4 / TWC Fig. 6)에서는 `A-MMSE`가 `LMMSE Mismatch`보다 2~6 dB 낮지만, 현재 구현에서는 **TDL-D에서 거의 일치(`-22.07` vs `-22.09 dB`)**, **TDL-B 30 dB에서는 미수렴(`-27.16` vs `-29.74 dB`)**.
   - 이론적으로 동일한 Train 데이터의 고정 단일 선형 필터(`global_token`) 최적해는 `Sample Plug-in 2D-LMMSE`이므로, TDL-D의 일치는 정상 수렴을 의미함.
2. **`TDL-B` 고 SNR에서 `Nominal-Mismatched` 역전**:
   - Train(`60~141 ns`) → Test(`155~160 ns`) 단조 DS 드리프트 및 `batch_size=1` 청크 표본 분산으로 인해 `|R_f(24)|`가 `0.909 → 0.827`로 어긋났고, 광대역 균일 PDP(`tau_max = 2.34 µs`)를 쓰는 `Nominal`이 15~30 dB 고지연 성분을 편향 없이 통과시키며 우세해짐.
3. **`1D-LMMSE` 바닥**:
   - SSB 심볼 2 중앙 SSS 공백(`k=48..191`) 때문에 시간 축을 안 쓰는 `1D-LMMSE`는 `-13.6 dB`에서 바닥을 침 (SSB 구조 특성).

---

## 7. 추가 검증: 다중 독립 궤적 고정 DS(`TDL-B / C / D`) 순수 고전 추정기 비교

기존 Phase 1 캐시(`batch_size=1`, 단조 `DS` 드리프트)의 표본 분산·OOD 외삽 문제를 분리하고, 사용자 제시 고정 가중치(`OAI filt8_*`, Q14) 아이디어를 검증하기 위해 **독립 스크립트 [compare_ls_fir_lmmse.py](file:///C:/Users/i2coinslab/orca/nr_ics/scripts/compare_ls_fir_lmmse.py)**를 추가 실행했습니다 (`A-MMSE`, `Oracle LMMSE` 제외).

### 7.1 데이터셋 및 정합 통계

- **생성 방식**: `TDL-B (30 km/h)`, `TDL-C (30 km/h)`, `TDL-D (120 km/h)`, 고정 **`DS = 100 ns`**, 각 `5,000` 독립 궤적 × 2 프레임 = **`10,000` 프레임** (궤적 단위 Zero-Leakage 분할: Train `4,000` 궤적 `8,000`프레임 / Test `1,000` 궤적 `2,000`프레임).
- **캐시 파일**:
  - [tdl_b_multitraj_fixedds_5000t.pt](file:///C:/Users/i2coinslab/orca/nr_ics/data/processed/tdl_b_multitraj_fixedds_5000t.pt)
  - [tdl_c_multitraj_fixedds_5000t.pt](file:///C:/Users/i2coinslab/orca/nr_ics/data/processed/tdl_c_multitraj_fixedds_5000t.pt)
  - [tdl_d_multitraj_fixedds_5000t.pt](file:///C:/Users/i2coinslab/orca/nr_ics/data/processed/tdl_d_multitraj_fixedds_5000t.pt)

| 시나리오 | `pow` (Train / Test) | `|R_f(4)|` (Train / Test) | `|R_f(24)|` (Train / Test) | `|R_t(1)|` (Train / Test) |
| :--- | :---: | :---: | :---: | :---: |
| **`TDL-B` (NLOS, 30 km/h)** | `1.0001` / `0.9997` | `0.9950` / `0.9951` | `0.8734` / `0.8728` | `0.99978` / `0.99978` |
| **`TDL-C` (NLOS, 30 km/h)** | `1.0000` / `0.9999` | `0.9931` / `0.9922` | `0.8721` / `0.8623` | `0.99975` / `0.99974` |
| **`TDL-D` (LOS, 120 km/h)** | `1.0000` / `1.0002` | `0.9970` / `0.9971` | `0.9698` / `0.9705` | `0.99945` / `0.99944` |

### 7.2 Q14 고정소수점 및 `Hold` vs `Extrap` 정의

- **Q14 고정소수점**: 실수 `1.0`을 정수 `2^14 = 16384`로 스케일링해 정수 곱셈 + 우측 비트 시프트(`>> 14`)만으로 보간하는 표현 (`0.75 → 12288`, `0.5 → 8192`, `0.25 → 4096`). `comb-4` 선형 가중치가 모두 `1/16384`로 정확히 떨어져 Float 대비 양자화 손실이 `< 0.0001 dB`.
- **`Hold` (경계 유지)**: 양끝 파일럿 바깥쪽(`k < p_0`, `k > p_last`)을 가장 가까운 파일럿 값으로 그대로 복사 (`w = 1.0`). 노이즈 증폭이 없어 저~중 SNR(`0~20 dB`)에서 유리.
- **`Extrap` (선형 외삽)**: 양끝 파일럿 2개의 기울기로 바깥쪽을 선형 연장 (`w = 1 + d/4, -d/4`, 예: `1.25/-0.25`, `1.5/-0.5`, `1.75/-0.75`). 경계 노이즈를 증폭시키지만 고 SNR(`30 dB`)에서는 바깥쪽 채널 기울기를 따라가므로 `Hold`보다 유리.
- **`OAI filt8 FIR (User, Q14)`**: [compare_ls_fir_lmmse.py](file:///C:/Users/i2coinslab/orca/nr_ics/scripts/compare_ls_fir_lmmse.py) 상단 `USER_FILT8_COEFFS`(`filt8_l0`, `filt8_m0`, `filt8_r0`, `filt8_mm0`, `filt8_mr0`)를 직접 수정해 재실행 가능.

### 7.3 비교 결과 (PBCH `432 RE` / Full `720 RE`, 단위: dB)

리포트: [TDL-B CSV](file:///C:/Users/i2coinslab/orca/nr_ics/reports/classical_ls_fir_lmmse_tdl_b.csv) / [TDL-C CSV](file:///C:/Users/i2coinslab/orca/nr_ics/reports/classical_ls_fir_lmmse_tdl_c.csv) / [TDL-D CSV](file:///C:/Users/i2coinslab/orca/nr_ics/reports/classical_ls_fir_lmmse_tdl_d.csv)  
그래프: [TDL-B PNG](file:///C:/Users/i2coinslab/orca/nr_ics/reports/figures/classical_ls_fir_lmmse_tdl_b.png) / [TDL-C PNG](file:///C:/Users/i2coinslab/orca/nr_ics/reports/figures/classical_ls_fir_lmmse_tdl_c.png) / [TDL-D PNG](file:///C:/Users/i2coinslab/orca/nr_ics/reports/figures/classical_ls_fir_lmmse_tdl_d.png)

| 시나리오 / SNR | `LS Q14 (Hold)` | `LS Q14 (Extrap)` | `OAI filt8 (User, Q14)` | `1D-LMMSE` | `Nominal 2D` | **`Sample 2D`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TDL-B` / 0 dB** | -2.25 / -1.00 | -2.02 / -0.89 | -2.02 / -0.89 | -11.04 / -8.49 | -8.45 / -8.37 | **-14.56 / -14.61** |
| **`TDL-B` / 15 dB** | -17.23 / -8.94 | -17.01 / -8.92 | -17.01 / -8.92 | -24.24 / -14.58 | -22.23 / -22.30 | **-27.86 / -28.04** |
| **`TDL-B` / 30 dB** | -31.47 / -9.73 | -31.74 / -9.73 | -31.87 / -9.73 | -38.35 / -20.30 | -33.76 / -34.33 | **-41.06 / -41.44** |
| **`TDL-C` / 0 dB** | -2.29 / -1.21 | -2.06 / -1.10 | -2.06 / -1.09 | -10.76 / -9.12 | -8.59 / -8.51 | **-13.96 / -13.94** |
| **`TDL-C` / 15 dB** | -17.26 / -10.44 | -17.04 / -10.41 | -17.04 / -10.41 | -23.26 / -15.67 | -22.39 / -22.44 | **-26.80 / -26.84** |
| **`TDL-C` / 30 dB** | -31.30 / -11.57 | -31.62 / -11.58 | -31.77 / -11.58 | -37.26 / -20.10 | -33.81 / -34.37 | **-40.19 / -40.45** |
| **`TDL-D` / 0 dB** | -2.24 / -1.53 | -2.01 / -1.41 | -2.00 / -1.41 | -13.08 / -11.87 | -6.91 / -6.84 | **-15.69 / -15.71** |
| **`TDL-D` / 15 dB** | -17.22 / -14.21 | -16.99 / -14.14 | -16.99 / -14.14 | -23.82 / -19.75 | -19.23 / -19.50 | **-26.95 / -27.06** |
| **`TDL-D` / 30 dB** | -31.66 / -17.80 | -31.61 / -17.80 | -31.67 / -17.80 | -37.40 / -26.14 | -25.63 / -26.51 | **-39.81 / -40.16** |

- 다중 독립 궤적으로 Train/Test 통계 정합이 확보되자 `Sample 2D-LMMSE`가 **`TDL-B/C/D` 전 구간에서 `Nominal 2D-LMMSE`를 +5.7 ~ +13.7 dB 압도**함을 확인했습니다.

---

## 8. 다음 개선 과제 (To-Do)

1. **고정 가중치 FIR / 보간 아이디어 검증**: [compare_ls_fir_lmmse.py](file:///C:/Users/i2coinslab/orca/nr_ics/scripts/compare_ls_fir_lmmse.py)의 `USER_FILT8_COEFFS` 및 다양한 `DS` 조건(`--delay-spread-ns`) 테스트.
2. **A-MMSE 재실험 (다중 독립 궤적 데이터 기반)**:
   - 기존 `batch_size=1` 단조 드리프트 대신 다중 독립 궤적(`TDL-B/C/D`) 및 정규화 **NMSE loss** / Cosine LR로 `30 dB` 미수렴 해소.
   - `Stage 1` 헤드 수(`H_1 = 60 → 24/12`) 및 `per_sample` / `hybrid` 동적 필터 모드 비교 (필요 시 심볼별 1D 주파수 패치 `p ∈ {4, 6}` 검토).
3. **Phase 2 확장**:
   - `TDL-A, E` 포함 및 혼합 채널 일반화
   - `Ridge-A-MMSE` (`arXiv:2608.15945v1`) Noisy-target 학습 구현
   - 다중 PCI (`v ∈ {0,1,2,3}`), `1T4R`, 잔여 CFO/STO, `NRdump/` USRP B210 실측 평가
