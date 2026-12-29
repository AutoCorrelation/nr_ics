# Fair Multi-Architecture Model Comparison Report (`144 RE` PBCH DM-RS, TDL-B & TDL-D)

> **목적**: 본 리포트는 현재 레포지토리에 구현된 모든 주요 채널 추정 아키텍처(`U1WienerDC`, `CE-ViT` / `ViT`, `MLP-Mixer` / `Spectral-Delay` / `PhaseEquiv-Hybrid`, `Complex12x3LiteGated`, `A-MMSE` / `PatchMixerAMMSE`)를 **기존 체크포인트 재사용 없이 처음부터 신규 학습**하여, 고전 기준선(`LS+FIR`, `1D-LMMSE`, `Sample 2D-LMMSE`) 및 4-Tier `Oracle LMMSE` 이론적 하한 참고치와 공정하게 비교한 결과를 정리합니다.

---

## 1. 실험 공정성 프로토콜 (Fairness Protocol)

- **데이터셋 & 분할**: Step-1 USRP n78 (`3.5 GHz`, `30 kHz SCS`, `N_FFT=512`, `Residual STO = ±4 samples`, `Residual CFO = ±350 Hz (±4.2 deg/sym)`, 다중 PCI `v = PCI mod 4 ∈ {0,1,2,3}`), `TDL-B` (NLOS) & `TDL-D` (LOS) 각 `20,000` trajectory → **`12k / 4k / 4k` Zero-Leakage** 시간순/실현 단위 분할 (`seed=42`).
- **통합 학습 데이터**: `TDL-B + TDL-D` 합산 `24,000` train / `8,000` val, pure `float32 / complex64` (autocast 미사용).
- **손실 함수**: 모든 통합 Blind 신경망(11종)은 연속 균등 **`[-11, +23] dB`** AWGN 증강 + **Bayes-unbiased SNR-정규화 선형 MSE** (`(pbch_mse + 0.05 * full_mse) / ref_mse(snr)`)로 학습해, 모든 SNR에서 선형 NMSE의 이론 최적점 $\mathbb{E}[\mathbf{h}\mid\mathbf{r}_p]$를 동일하게 목표로 삼습니다.
- **기존 프로덕션 체크포인트 보존**: 모든 신규 체크포인트는 `models/fair_benchmark/` 아래에만 저장했습니다.

### 모델별 입력·`PCI mod 4`·학습 레시피 요약

| 모델명 | 분류 | 입력 & `PCI mod 4` 처리 | RMS 등변 | 학습 설정 (`epochs / bs / lr`) | `best_val` (6-SNR Mean) |
| :--- | :---: | :--- | :---: | :--- | :---: |
| `U1WienerDC-OAI-Lite` | `Blind` | Raw `r_p` + `DelaySubspaceOperators(v)` (수학적 `v`-불변) | O | `100 / 256 / 3e-3` | `-16.80 dB` |
| `U1WienerDC-Pareto` | `Blind` | Raw `r_p` + `DelaySubspaceOperators(v)` (`D=40, L=4, C=24`) | O | `100 / 512 / 3.5e-3` | `-16.93 dB` |
| `ViT-Blind` | `Blind` | `LS2D` `(240, 6)` → `(12, 3)` 패치(`40`토큰), 무토큰 | O | `100 / 256 / 2e-3` | `-14.18 dB` |
| `CE-ViT-Blind` | `Blind` | `LS2D` `(240, 6)` + `r_p` 자체 추정 3-스칼라 토큰 (`SNR·CFO/Dop·DS`) | O | `100 / 256 / 2e-3` | `-14.43 dB` |
| `PatchMixer-12x3+Pos` | `Blind` | `LS2D + PilotMask(v) + SSSMask` (`20`토큰, GELU) | O | `100 / 256 / 2e-3` | `-15.85 dB` |
| `Complex12x3LiteGated` | `Blind` | `LS2D + SSSMask` + Gated `SO(2)` 역회전 + DWConv | O | `100 / 256 / 2e-3` | `-15.56 dB` |
| `Spectral-Delay-12x3` | `Blind` | `LS2D + PilotMask(v) + SSSMask` + Delay-FFT 동적 게이팅 | O | `100 / 256 / 2e-3` | `-15.98 dB` |
| `PhaseEquiv-Hybrid` | `Blind` | `LS2D + PilotMask(v) + SSSMask` + Gated `SO(2)` + Overlap/Delay | O | `100 / 256 / 2e-3` | `-16.48 dB` |
| `AMMSE-Transformer-Blind` | `Blind` | Raw `r_p` → **`v=0` 정규화 + `243×3` 슬라이싱** (`W_eff ∈ C^{729×144}`) | 선형 | `120 / 256 / 1.5e-4`* | `-12.90 dB` |
| `PatchMixerAMMSE-Blind` | `Blind` | `v=0` 정규화 `243×3` `LS2D` (`W_eff = W_patch @ M_ls2d`) | 선형 | `100 / 256 / 1e-3` | `-12.93 dB` |
| `AMMSE-Transformer-PerSample` | `Blind` | Raw `r_p` → `v=0` 정규화 + `243×3` 슬라이싱 (`W(r_p) @ r_p`) | O | `25 / 64 / 5e-4`** | `-13.98 dB` |
| `AMMSE-Transformer-PerSNR` | `Known SNR Ref` | 13개 평가 SNR별 개별 `W_eff(SNR) ∈ C^{729×144}` (`v=0` 슬라이싱) | 선형 | `80 / 256 / 1.5e-4`* | SNR별 `-6.07..-27.88 dB` |

> \* `AMMSE-Transformer-Blind`는 초기 `lr=1e-3`에서 `ep 14` 이후 발산(`-10.04 dB`)이 관찰되어 안정적인 `lr=1.5e-4`로 재학습했으며, 단조 수렴하여 `PatchMixerAMMSE-Blind`(`-12.93 dB`)와 `0.03 dB` 이내로 일치했습니다.  
> \*\* `AMMSE-Transformer-PerSample`은 `bs=64`, `25 epochs = 9,375 gradient steps`로 다른 `100 epochs / bs=256` 모델(`9,400 steps`)과 동일한 총 업데이트 스텝 수로 맞췄습니다. (검증 시 `val_max_samples=500`, 최종 테스트는 전체 `4,000` 프레임 동일 평가.)

> **`CE-ViT` 출처**: [2023_CE_ViT_Robust_Channel_Estimator_OFDM.md](file:///c:/workspace/nr_ics/references/2023_CE_ViT_Robust_Channel_Estimator_OFDM_md/2023_CE_ViT_Robust_Channel_Estimator_OFDM.md) (§III-A, Fig. 1 & 3, Table I) 전문을 그대로 `240×3` 그리드에 매핑하여 [ce_vit.py](file:///c:/workspace/nr_ics/src/models/ce_vit.py)에 구현했습니다. 정답 채널 특성(SNR/Doppler/DS) 유출 없이 `r_p`에서 자체 추정한 스케일 불변 3-스칼라 프록시만 사용합니다.

---

## 2. 마스터 성능 비교표

### 2.1 `TDL-B` (NLOS, `STO ±4 samples / CFO ±350 Hz`, 4,000 test frames)

| 모델명 | 분류 | 9-SNR Mean (dB) | `-8 dB` | `-6 dB` | `0 dB` | `20 dB` | `min1%` BLER | `OOD20` 열화 | `RB-Gap` (20dB) | `SSS-Hole` (20dB) | FLOPs | Params (Inf) | FP32 (MB) | CPU-1T (`µs`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LS + FIR (OAI filt8)` | `Classical Blind` | `-4.02` | `+5.84` | `+3.83` | `-2.15` | `-21.91` | `-2 dB` | `+0.19` | `+0.01` | `+0.46` | `0.005M` | `5,184` | `0.020` | `17` |
| `1D-LMMSE` | `Known SNR` | `-10.43` | `-3.51` | `-4.57` | `-8.49` | `-25.55` | `-4 dB` | `+11.67` | `+0.01` | `-2.20` | `0.275M` | `276,480` | `1.055` | `17` |
| `Sample 2D-LMMSE (on r_p)` | `Known SNR` | `-13.22` | `-5.78` | `-7.08` | `-11.48` | `-28.08` | `-5 dB` | `+13.95` | `+0.38` | `-29.28` | `0.828M` | `829,440` | `3.164` | `17` |
| **`U1WienerDC-Pareto`** | **`Blind`** | **`-14.37`** | **`-6.32`** | **`-7.64`** | **`-12.41`** | **`-30.57`** | **`-5 dB`** | **`+0.15`** | `+0.35` | **`-31.42`** | `3.753M` | `30,904` | `0.118` | `13,266`* |
| **`U1WienerDC-OAI-Lite`** | **`Blind`** | **`-14.24`** | **`-6.20`** | **`-7.54`** | **`-12.34`** | **`-30.23`** | **`-5 dB`** | **`+0.16`** | `+0.48` | `-31.13` | **`1.226M`** | **`9,094`** | **`0.035`** | `7,873`* |
| `PhaseEquiv-Hybrid` | `Blind` | `-14.07` | `-5.96` | `-7.39` | `-12.22` | `-29.93` | `-5 dB` | `+0.60` | `+0.57` | `-30.51` | `30.035M` | `494,870` | `1.888` | `3,387` |
| `Spectral-Delay-12x3` | `Blind` | `-13.80` | `-5.81` | `-7.22` | `-11.94` | `-29.52` | `-5 dB` | `+12.41` | `+0.20` | `-30.05` | `8.989M` | `245,080` | `0.935` | `1,572` |
| `PatchMixer-12x3+Pos` | `Blind` | `-13.68` | `-5.65` | `-7.06` | `-11.88` | `-29.24` | `-5 dB` | `+12.13` | `+0.25` | `-29.55` | `10.941M` | `237,892` | `0.908` | `1,260` |
| `Complex12x3LiteGated` | `Blind` | `-13.43` | `-5.28` | `-6.78` | `-11.71` | `-28.89` | `-5 dB` | `+0.52` | `+0.30` | `-29.14` | `2.516M` | `52,572` | `0.201` | `2,037` |
| `AMMSE-Transformer-PerSNR` | `Known SNR Ref` | `-13.00` | `-5.64` | `-6.91` | `-11.27` | `-27.82` | `-5 dB` | `+13.33` | `+0.38` | `-29.17` | `0.829M` | `209,952` | `0.801` | **`99`** |
| `CE-ViT-Blind` | `Blind` | `-12.36` | `-5.02` | `-6.22` | `-10.53` | `-27.39` | `-5 dB` | `+1.41` | `+0.61` | `-27.49` | `12.244M` | `167,668` | `0.640` | `1,419` |
| `ViT-Blind` | `Blind` | `-12.20` | `-5.00` | `-6.20` | `-10.35` | `-27.05` | `-5 dB` | `+1.29` | `+0.73` | `-27.33` | `12.142M` | `146,980` | `0.561` | `743` |
| `AMMSE-Transformer-PerSample` | `Blind` | `-12.15` | `-4.21` | `-5.78` | `-10.39` | `-27.05` | `-5 dB` | `+14.08` | `+0.43` | `-28.52` | `3,655.4M` | `7,469,559` | `28.494` | `39,279` |
| `PatchMixerAMMSE-Blind` | `Blind` | `-11.09` | `-1.62` | `-3.60` | `-9.55` | `-26.67` | `-5 dB` | `+13.58` | `+0.50` | `-28.32` | `0.829M` | `209,952` | `0.801` | **`97`** |
| `AMMSE-Transformer-Blind` | `Blind` | `-11.07` | `-1.61` | `-3.58` | `-9.54` | `-26.59` | `-5 dB` | `+13.55` | `+0.49` | `-28.16` | `0.829M` | `209,952` | `0.801` | **`96`** |
| `Oracle_TestPop2D` [Ref] | `Oracle` | `-13.26` | `-5.80` | `-7.10` | `-11.51` | `-28.13` | `N/A` | `+1.47` | `+0.37` | `-29.35` | — | — | — | — |
| `Oracle_STO_CFO_Cond` [Ref] | `Oracle` | `-14.42` | `-6.88` | `-8.12` | `-12.48` | `-30.12` | `N/A` | `+0.02` | `+0.33` | `-30.47` | — | — | — | — |
| `Oracle_Bucket_STO_CFO` [Ref] | `Oracle` | `-15.15` | `-7.22` | `-8.53` | `-13.18` | `-31.26` | `N/A` | — | `+0.25` | `-31.91` | — | — | — | — |
| `Oracle_PerFrame_Rank1` [Ref] | `Oracle` | `-23.53` | `-13.90` | `-15.63` | `-21.61` | `-41.61` | `-7 dB` | `+0.02` | `+0.00` | `-41.55` | — | — | — | — |

### 2.2 `TDL-D` (LOS, `STO ±4 samples / CFO ±350 Hz`, 4,000 test frames)

| 모델명 | 분류 | 9-SNR Mean (dB) | `-8 dB` | `-6 dB` | `0 dB` | `20 dB` | `min1%` BLER | `OOD20` 열화 | `RB-Gap` (20dB) | `SSS-Hole` (20dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LS + FIR (OAI filt8)` | `Classical Blind` | `-4.05` | `+5.83` | `+3.83` | `-2.16` | `-22.12` | `-3 dB` | `+0.13` | `+0.01` | `-0.16` |
| `1D-LMMSE` | `Known SNR` | `-11.86` | `-4.53` | `-5.76` | `-10.13` | `-26.60` | `-5 dB` | `+15.38` | `+0.01` | `-4.83` |
| `Sample 2D-LMMSE (on r_p)` | `Known SNR` | `-14.63` | `-7.23` | `-8.65` | `-13.18` | `-28.73` | `-6 dB` | `+17.45` | `+0.24` | `-30.07` |
| **`U1WienerDC-Pareto`** | **`Blind`** | **`-16.81`** | **`-9.67`** | **`-11.03`** | **`-15.34`** | **`-30.87`** | **`-7 dB`** | **`+0.10`** | `+0.12` | **`-32.18`** |
| **`U1WienerDC-OAI-Lite`** | **`Blind`** | **`-16.70`** | **`-9.52`** | **`-10.97`** | **`-15.23`** | **`-30.65`** | **`-7 dB`** | **`+0.12`** | `+0.17` | `-31.89` |
| `PhaseEquiv-Hybrid` | `Blind` | `-16.13` | `-8.24` | `-9.98` | `-14.78` | `-30.48` | `-7 dB` | `+0.28` | `+0.34` | `-31.56` |
| `Spectral-Delay-12x3` | `Blind` | `-15.31` | `-7.40` | `-9.10` | `-13.92` | `-29.61` | `-6 dB` | `+16.39` | `+0.01` | `-30.75` |
| `PatchMixer-12x3+Pos` | `Blind` | `-15.17` | `-7.10` | `-8.80` | `-13.87` | `-29.44` | `-6 dB` | `+15.91` | `+0.03` | `-30.34` |
| `Complex12x3LiteGated` | `Blind` | `-14.79` | `-6.22` | `-7.94` | `-13.45` | `-29.73` | `-6 dB` | `+0.30` | `0.00` | `-30.60` |
| `AMMSE-Transformer-PerSNR` | `Known SNR Ref` | `-13.79` | `-6.73` | `-8.03` | `-12.18` | `-28.09` | `-6 dB` | `+16.85` | `+0.30` | `-29.28` |
| `CE-ViT-Blind` | `Blind` | `-13.71` | `-6.11` | `-7.55` | `-12.22` | `-27.77` | `-6 dB` | `+1.56` | `+0.41` | `-28.48` |
| `ViT-Blind` | `Blind` | `-13.40` | `-5.95` | `-7.36` | `-11.83` | `-27.71` | `-6 dB` | `+1.71` | `+0.47` | `-28.40` |
| `AMMSE-Transformer-PerSample` | `Blind` | `-12.70` | `-4.50` | `-6.18` | `-11.09` | `-27.99` | `-6 dB` | `+17.91` | `+0.21` | `-29.43` |
| `PatchMixerAMMSE-Blind` | `Blind` | `-11.23` | `-1.63` | `-3.60` | `-9.57` | `-27.63` | `-5 dB` | `+17.44` | `+0.28` | `-29.58` |
| `AMMSE-Transformer-Blind` | `Blind` | `-11.20` | `-1.62` | `-3.59` | `-9.56` | `-27.51` | `-5 dB` | `+17.36` | `+0.29` | `-29.47` |
| `Oracle_TestPop2D` [Ref] | `Oracle` | `-14.64` | `-7.23` | `-8.65` | `-13.19` | `-28.78` | `N/A` | `+1.38` | `+0.24` | `-30.12` |
| `Oracle_STO_CFO_Cond` [Ref] | `Oracle` | `-17.44` | `-11.17` | `-12.32` | `-15.97` | `-30.51` | `N/A` | `+0.01` | `+0.11` | `-31.53` |
| `Oracle_Bucket_STO_CFO` [Ref] | `Oracle` | `-17.95` | `-11.25` | `-12.45` | `-16.37` | `-31.75` | `N/A` | — | `+0.06` | `-33.31` |
| `Oracle_PerFrame_Rank1` [Ref] | `Oracle` | `-23.53` | `-13.86` | `-15.64` | `-21.61` | `-41.60` | `-7 dB` | `+0.09` | `0.00` | `-41.58` |

> \* **`U1WienerDC` Python eager CPU-1T 지연시간 주의**: PyTorch CPU-1T(`7,873 µs`, `13,266 µs`)는 수십 개의 소형 복소/고유값 연산의 Python 디스패치 오버헤드 때문입니다. 동일 `U1WienerDC-OAI-Lite`의 순수 연산량은 **`1.226M FLOPs`, `9,094 params (34.7 KB)`**로, 퓨전된 순수 C11 포트(`c_port/`)로 실행 시 오버헤드가 제거됩니다.  
> \*\* `Oracle_TestPop2D`, `Oracle_STO_CFO_Cond`, `Oracle_Bucket_STO_CFO`는 Part B(`-7..2 dB` Low-SNR 스윕)에서 제외하여 `min1%`를 `N/A`로 표기했습니다. (`Perfect CSI [Ref]`는 양 시나리오 모두 `-7 dB`.)

---

## 3. 시각화 결과

- **SNR별 PBCH-432 NMSE & Polar SCL-8 MIB BLER**: [fair_benchmark_nmse_bler.png](file:///c:/workspace/nr_ics/reports/figures/fair_benchmark_nmse_bler.png)
- **연산량(FLOPs) vs 정확도(9-SNR Mean NMSE) 파레토 프론티어**: [fair_benchmark_pareto_flops.png](file:///c:/workspace/nr_ics/reports/figures/fair_benchmark_pareto_flops.png)
- **OOD 동기 오차(`±8 samp / ±700 Hz @ 20 dB`) 강건성 및 영역별 에러 분해**: [fair_benchmark_ood_regions.png](file:///c:/workspace/nr_ics/reports/figures/fair_benchmark_ood_regions.png)

---

## 4. 핵심 아키텍처 비교 인사이트

1. **`U1WienerDC`가 모든 Blind 모델 중 압도적 1위 & 파레토 지배**:
   - `U1WienerDC-Pareto` (`3.753M FLOPs`, `30.9k params`)는 **`TDL-B -14.37 dB` / `TDL-D -16.81 dB`**로 `Oracle_TestPop2D`를 **`+1.11 dB / +2.17 dB` 초과**하고, `Oracle_STO_CFO_Cond`에 **`0.05 dB / 0.63 dB` 이내**로 근접합니다. (`20 dB`에서는 **`-30.57 / -30.87 dB`**로 오히려 `Oracle_STO_CFO_Cond`를 `+0.45 / +0.36 dB` 앞섭니다 — 지연 영역 희소성과 데이터 정합성(Eigen-HQS DC) 덕분.)
   - `U1WienerDC-OAI-Lite` (`1.226M FLOPs`, `9.1k params`)는 `PhaseEquiv-Hybrid`(`30.04M`) 대비 **24.5배 적은 FLOPs, 54배 적은 파라미터**로도 **`+0.17 dB / +0.57 dB`** 더 우수하며, `OOD20` 열화가 **`+0.16 / +0.12 dB`**에 불과합니다.
2. **`CE-ViT` (`CE-ViT-Blind` vs `ViT-Blind`)**:
   - 원 논문 그대로 `r_p`에서 자체 추정한 3-스칼라 프록시 토큰을 추가한 결과, **`TDL-B +0.17 dB` / `TDL-D +0.31 dB`** (특히 `TDL-D 0 dB`에서 **`+0.39 dB`**)의 일관된 개선이 확인되었습니다.
   - 놀랍게도 **`OOD20` 열화가 `+1.29~+1.71 dB`**로 `PatchMixer`(`+12.1~+15.9 dB`) / `Spectral-Delay`(`+12.4~+16.4 dB`) / `Sample 2D-LMMSE`(`+13.9~+17.4 dB`)보다 훨씬 강건합니다.
   - 다만 **실수/허수를 별도 토큰으로 분리하고 Pilot/SSS 마스크 및 Residual Skip이 없는** 구조적 한계 때문에 동일 연산량대(`~10-12M FLOPs`) `Spectral-Delay-12x3` / `PatchMixer-12x3+Pos` 대비 **`~1.4~1.6 dB`**, `U1WienerDC-OAI-Lite`(`10×` 경량) 대비 **`~1.9~3.0 dB`** 낮았습니다.
3. **`MLP-Mixer` 계열 진화 (`PatchMixer-12x3+Pos` → `Complex12x3LiteGated` → `Spectral-Delay-12x3` → `PhaseEquiv-Hybrid`)**:
   - 동일 Bayes-unbiased 선형 MSE 학습 하에서 **`PhaseEquiv-Hybrid` (`-14.07 / -16.13 dB`, `OOD20 +0.60 / +0.28 dB`)**가 2D 그리드 모델 중 최강자였으며, **`Spectral-Delay-12x3`**는 ID에서는 우수(`-13.80 / -15.31 dB`)하지만 위상 역회전이 없어 `OOD20`에서 **`+12.4 / +16.4 dB`**로 무너졌습니다.
   - `Complex12x3LiteGated` (`2.516M`, `52.6k`)는 경량 `SO(2)` 게이팅 덕분에 `OOD20` 열화가 **`+0.52 / +0.30 dB`**로 매우 안정적이나, 저SNR/고SNR 통합 표현력에서 `U1WienerDC-OAI-Lite`(`1.226M`, `9.1k`)보다 **`0.81 / 1.91 dB`** 낮았습니다.
4. **`A-MMSE` 선형 필터 패러다임의 구조적 천장 실증 (`v=0` `243×3` 슬라이싱)**:
   - **`AMMSE-Transformer-Blind` (`-11.07 / -11.20 dB`)**와 **`PatchMixerAMMSE-Blind` (`-11.09 / -11.23 dB`)**가 **`0.03 dB` 이내로 동일 수렴**하여, 단일 고정 선형 행렬 $\mathbf{W}_{\text{blind}} \in \mathbb{C}^{729 \times 144}$의 통합 `[-11, +23] dB` 블라인드 성능 상한을 명확히 드러냈습니다. (특히 `-8 dB`에서 SNR 적응 불가로 **`-1.6 dB`**까지 손실 발생.)
   - **`AMMSE-Transformer-PerSNR [Known SNR Ref]`**는 SNR 정보를 주자 **`+1.93 / +2.58 dB`** 급상승(`-13.00 / -13.79 dB`, `-8 dB: -5.64 / -6.73 dB`)하며 `CPU-1T = 99 µs` (`20.9%` of `500 µs` 예산)로 **실시간 초저지연 선형 필터**의 장점을 입증했습니다. (단일 공유 공분산으로 `TDL-B+D`를 통합 학습했기 때문에 시나리오별 `Sample 2D-LMMSE` 대비 `TDL-B -0.22 dB`, `TDL-D -0.84 dB` 차이.)
   - **`AMMSE-Transformer-PerSample`** (`3,655M FLOPs`, `7.47M params`)은 `W(r_p)`를 샘플별로 생성해 Blind 고정 행렬 대비 **`+1.08 / +1.50 dB`** 향상되었으나, 위상 정렬이 없고 출력이 여전히 선형 필터 곱으로 제한되어 `U1WienerDC-OAI-Lite`보다 **`2.09 / 4.00 dB`** 낮았습니다.

---

## 5. 생성 산출물 목록

- **코드**: [ce_vit.py](file:///c:/workspace/nr_ics/src/models/ce_vit.py), [ammse.py](file:///c:/workspace/nr_ics/src/models/ammse.py), [test_fair_benchmark_models.py](file:///c:/workspace/nr_ics/tests/test_fair_benchmark_models.py)
- **스크립트**: [run_fair_model_benchmark.py](file:///c:/workspace/nr_ics/scripts/run_fair_model_benchmark.py), [plot_fair_model_benchmark.py](file:///c:/workspace/nr_ics/scripts/plot_fair_model_benchmark.py)
- **데이터**: [fair_model_benchmark_9snr.csv](file:///c:/workspace/nr_ics/reports/fair_model_benchmark_9snr.csv) / [.json](file:///c:/workspace/nr_ics/reports/fair_model_benchmark_9snr.json), [fair_model_benchmark_low_snr.csv](file:///c:/workspace/nr_ics/reports/fair_model_benchmark_low_snr.csv) / [.json](file:///c:/workspace/nr_ics/reports/fair_model_benchmark_low_snr.json), [fair_model_benchmark_summary.csv](file:///c:/workspace/nr_ics/reports/fair_model_benchmark_summary.csv) / [.json](file:///c:/workspace/nr_ics/reports/fair_model_benchmark_summary.json)
- **체크포인트**: `models/fair_benchmark/` (12개 모델 전체 신규 저장, 기존 프로덕션 체크포인트 보존)
