# 5G NR 초기 접속(SSB/PBCH) Dump-Aware 경량 딥러닝 채널 추정기 종합 연구 보고서 (2026-11-24 최종)

> 본 문서는 [research_report_ko.md](../../results/dl_channel_estimation/run_01/research_report_ko.md)의 연구 배경·실측 덤프 프로파일링·Ablation 분석에 2026-11-24 추가 작업(**Ideal/Oracle MMSE 상·하한선 브래킷 평가**, **모델 구조 다이어그램**, **OAI B210 이식용 YeDNN C 포팅**)을 통합한 최종 정리 문서입니다.

---

## 1. 연구 배경 및 목적

본 연구는 5G NR 초기 접속 단계의 SS/PBCH Block(SSB) 수신기에서 **PCI(Physical Cell ID) 및 시간/주파수 동기가 검출된 이후의 PBCH DM-RS 기반 채널 추정 성능**을 극대화하기 위해, 경량 딥러닝(DL) Baseline 모델 3종(**ReEsNet**, **Ye et al. DNN**, **LightDnCNN**)을 구현·학습하고, 기존 고전 기법(**LS + interpolation**, **LS + FIR**, **LMMSE**, **DFT/IDFT**), 이론적 채널 추정 하한(**Ideal MMSE**), 그리고 이상적 상한(**Perfect CSI**)과 비교 평가한 결과를 보고합니다.

특히, 상용 USRP로 수집한 국내 3사(LGU+, SKT, KT) 실측 5G NR RF 덤프(`NRdump/`)를 정밀 프로파일링한 결과, 표준 3GPP 시뮬레이션(`TDL-B`, `CDL-B`, Delay Spread 100 ns, Doppler 5 Hz)과는 본질적으로 다른 물리적 특성이 관측되었습니다. 이에 따라 **Dump-Aware vs Dump-Unaware** 학습 방식의 차이와 **Dump-Like vs Dump-Unlike** 평가 환경에서의 성능 격차, **상·하한선(`LS + interpolation` ~ `Ideal MMSE`) 브래킷 검증**, 그리고 **OAI(OpenAirInterface) C 실시간 추론 포팅**까지 일괄 정리합니다.

---

## 2. 실측 `NRdump` 프로파일링 및 핵심 용어 정의

### 2.1 실측 RF 덤프 프로파일 (`NRdump/` 5개 폴더, 총 26개 20 ms 윈도우)
실측 데이터(`dump_00`, `field_dump_01`, `field_dump_02b1`, `field_dump_02parking`, `field_dump_02stairs`)를 분석([dump_profile.csv](../../results/dl_channel_estimation/run_01/dump_profile.csv))하여 도출한 핵심 물리 파라미터 분포는 다음과 같습니다. *(참고: `EstSNRdB > -20 dB` 필터 적용 25개 정상 윈도우 기준; `PeakClip`은 26개 전체 기준)*

| 물리 항목 | 관측 범위 (Min ~ Max) | 중앙값 (Median) | 표준 시뮬레이션 가정 | 비고 |
| :--- | :---: | :---: | :---: | :--- |
| **채널 진폭 스케일 (`RMS_H`)** | `1.34` ~ `57.35` | `19.17` | `~1.0` | 약 35 dB의 수신 이득 편차 |
| **심볼 간 위상 회전 (`Δφ_sym`)** | `-3.13` ~ `+3.14 rad` | `-0.68 rad` | `0 rad` | 사업자별 고유 위상: LGU($\approx +2.35$), SKT($\approx -0.75$), KT($\approx \pm\pi\text{ rad/sym}$) |
| **주파수 축 타이밍 기울기 (`DelaySlope`)** | `-36.0` ~ `+31.7 samples` | `-0.30 samples` | `0 samples` | 잔여 FFT 윈도우 오프셋 |
| **추정 지연 확산 (`DelaySpread`)** | `0` ~ `1,538 ns` | `204.2 ns` | `100 ns` | 10~90% 구간: `53.9` ~ `1,137.6 ns` |
| **ADC 클리핑 비율 (`PeakClip`)** | `0` ~ `0.0439` | `1.87e-5` | `0` | 일부 강전계/주차장 덤프에서 비선형 클리핑 발생 |
| **DM-RS 주파수 시프트 ($v = \text{PCI} \bmod 4$)** | `{0, 1, 2, 3}` 모두 출현 | - | 단일 PCI 고정 지양 | PCI에 따른 4가지 파일럿 격자 오프셋 대응 필요 |

### 2.2 `(Un)Aware` 및 `(Un)Like` 개념 구분

1. **학습 방식 구분: `Dump-Aware` vs `Dump-Unaware`**
   - **`Dump-Aware` 학습 (`ReEsNet`, `DNN`, `LightDnCNN`)**:
     - **학습 채널**: 다양한 3GPP 프로파일(TDL-A/B/C/D, CDL-B/C), 넓은 지연 확산(`30 ~ 800 ns`), 도플러(`0 ~ 80 Hz`)에 더해 실측 덤프에서 관측된 **임의의 RX 이득 스케일, 심볼 간 위상 회전($\Delta\phi_{\text{sym}}$), 타이밍 오프셋($\tau$), ADC 클리핑, 전 대역 $v \in \{0,1,2,3\}$**를 반영하여 학습.
     - **전처리(Blind Alignment)**: 수신 파일럿 격자에서 **스케일($s$)**, **연속 심볼 위상 회전($\Delta\phi_t$)**, **주파수 축 위상 기울기($\omega_f$)**를 블라인드 추정·역회전(derotation)하여 정규화된 채널 공간에서 신경망이 추론한 뒤, 출력단에 동일한 위상·스케일을 복원(restoration).
   - **`Dump-Unaware` 학습 (`ReEsNet_Unaware` — Ablation 대조군)**:
     - **학습 채널**: 표준 3GPP 채널(`TDL-B` 50% + `CDL-B` 50%, `DelaySpread = 100 ns`, `MaxDoppler = 5 Hz`)만 사용.
     - **전처리**: 스케일 RMS 정규화($s$)만 적용하고, 심볼 간 위상 회전 및 타이밍 기울기 정렬을 수행하지 않음($\Delta\phi_t = 0, \omega_f = 0$).

2. **평가 환경 구분: `Dump-Unlike` vs `Dump-Like` (vs `Real USRP Dump`)**
   - **`Dump-Unlike` 환경 (표준 오프라인 채널: `AWGN`, `TDL-B`, `CDL-B`)**:
     - 기존 시뮬레이터 표준 설정(`100 ns`, `5 Hz`, $\Delta\phi=0$, $\tau=0$, $g=1$, 클리핑 없음). `Dump-Unaware` 모델의 학습 분포와 일치하는 이상적 환경.
   - **`Dump-Like` 환경 (현실적 합성 채널)**:
     - 실측 덤프의 물리적 열화(넓은 지연 확산 `50~600 ns`, 도플러 `5~50 Hz`, $\tau \in [-5, +5]$ samples, 사업자 혼합형 $\Delta\phi_{\text{sym}} \in \{0, -\pi/4, +3\pi/4, -\pi\}$, 이득 $g \in [2, 55]$, 25% 확률의 ADC 클리핑)를 반영하고 `nrPerfectChannelEstimate`로 참 채널을 생성한 합성 테스트 환경.
   - **`Real USRP Dump` (100% Hold-out 실측 평가)**:
     - 학습에 전혀 사용하지 않은 실제 USRP 수집 데이터 26개 윈도우 원본 및 클린 14개 윈도우에 시간 영역 AWGN을 주입(Noise-Loading)한 SNR별 평가 환경.

---

## 3. 모델 구조, 파이프라인 및 연산 복잡도 비교

가이드 명세에 따라 3종의 경량 딥러닝 모델을 구현했으며, 모든 모델은 **Interpolation 전의 Raw DM-RS LS 파일럿(`144`개 또는 Zero-filled `60×3` 격자)을 입력으로 받아 `240×4` 전체 SSB 채널(Full CSI)을 직접 출력**합니다. (AI/ML 출력 이후 별도의 interpolation 없음; `LightDnCNN`만 모델 내부 앞단에서 2D 선형 보간 후 잔차 노이즈를 제거함.)

![모델 구조 및 전/후처리 파이프라인 한눈에 보기](../../results/dl_channel_estimation/run_01/figures/fig0_model_architectures.png)

| Estimator | Parameters | MACs (per SSB) | FLOPs (per SSB) | 비고 |
|---|---:|---:|---:|---|
| **ReEsNet (Dump-Aware)** | **55,850** | 10,347,264 | 20,728,128 | ResNet 백본(60×3) + 전치 합성곱 업샘플링 |
| **DNN / YeDNN (Dump-Aware)** | 535,094 | 532,280 | **1,081,750** | MLP (288-500-250-120-1944), **DL 중 최저 FLOPs / OAI C 이식 대상** |
| **LightDnCNN (Dump-Aware)** | **38,434** | 36,495,360 | 73,406,400 | 2D 선형보간 후 6층 CNN (고해상도 240×4 연산) |
| **ReEsNet (Dump-Unaware)** | 55,850 | 10,347,264 | 20,728,128 | ReEsNet과 구조 동일 (Ablation) |
| LS + interpolation (Upper Bound) | 0 | 0 | 6,624 | 고전 최소 연산 기준 (NMSE 상한선) |
| LS + FIR (L=9) | 0 | 0 | 9,504 | 세그먼트 FIR 저역통과 필터 |
| DFT/IDFT | 0 | 0 | 63,553 | 240-pt 지연 영역 윈도잉 |
| LMMSE (online solve / precomputed) | 0 | 0 | 12,414,816 / 1,106,784 | 144×144 공분산 역행렬 연산 포함/제외 |

![복잡도 대비 성능 비교](../../results/dl_channel_estimation/run_01/figures/fig5_complexity_vs_performance.png)

> **학습 수렴 결과**: RTX 3060 GPU에서 60 Epoch(각 24,000 train / 3,000 val) 학습 결과, 정렬된 검증 데이터셋에서 `ReEsNet (Dump-Aware)` **-12.89 dB**, `DNN (Dump-Aware)` **-12.80 dB**, `LightDnCNN (Dump-Aware)` **-11.15 dB**의 검증 NMSE를 달성하여 동일 검증셋의 `LS+interp`(**-0.10 dB**) 대비 11~12.8 dB의 채널 추정 오차 개선을 확인했습니다.

![학습 수렴 곡선](../../results/dl_channel_estimation/run_01/figures/fig6_training_curves.png)

---

## 4. Ideal MMSE 하한선 구현 및 오프라인 성능 평가 (8,800 Trials)

### 4.1 상·하한선(`LS + interpolation` ~ `Ideal MMSE`) 정의
기존 `LMMSE`([estimate_lmmse.m](../../matlab/+nrssb/estimate_lmmse.m))는 고정 `DelaySpread=100 ns`, `Doppler=5 Hz` 및 블라인드 위상 추정을 사용하여 `AWGN`과 `Dump-Like`에서 모델 불일치가 발생하므로 이론적 하한선 역할을 하지 못했습니다. 이에 [ideal_mmse_cov_bank.m](../../experiments/dl_channel_estimation/matlab/+dlce/ideal_mmse_cov_bank.m) 및 [ideal_mmse.m](../../experiments/dl_channel_estimation/matlab/+dlce/ideal_mmse.m)을 구현해 **Ideal/Oracle MMSE 하한선**을 추가했습니다.
* **AWGN:** Rank-1 평탄 채널 닫힌형 MMSE 해 $\sum \text{pls} / (N_p + \text{nv}_{\text{true}})$
* **TDL-B / CDL-B:** 테스트셋과 완전히 분리된 [train_channels_unaware.h5](../../results/dl_channel_estimation/run_01/train_channels_unaware.h5) (각 ~13.5k 독립 채널)로부터 계산한 960×960 2D 공분산 + `nv_true`
* **Dump-Like:** trial별 참값 `(delay_spread, doppler, tau, dphi, gain, nv_true)` 기반 인과 지수 PDP + Jakes 공분산 LMMSE
* **Real Dumps:** [dump_profile.csv](../../results/dl_channel_estimation/run_01/dump_profile.csv)의 클린 윈도우 프로파일(`DelaySpreadNs`, `DelaySlopeSamples`, `SymPhaseStep`) 기반 매칭 LMMSE

### 4.2 SNR별 NMSE (PBCH 432 REs, dB)

![오프라인 NMSE vs SNR](../../results/dl_channel_estimation/run_01/figures/fig1_offline_nmse_vs_snr.png)

- **전 구간 상·하한 브래킷 검증 (`-15 ~ +15 dB`)**:
  - **AWGN**: `LS + interpolation` (`12.72 ~ -17.26 dB`) ~ `Ideal MMSE` (`-7.48 ~ -36.92 dB`) 사이에 모든 추정기 위치 (`DNN` `-1.51 ~ -29.38 dB`, `ReEsNet (Unaware)` `-2.30 ~ -27.36 dB`)
  - **TDL-B**: `LS + interpolation` (`14.98 ~ -15.04 dB`) ~ `Ideal MMSE` (`-2.87 ~ -26.43 dB`)
  - **CDL-B**: `LS + interpolation` (`11.23 ~ -17.82 dB`) ~ `Ideal MMSE` (`-5.72 ~ -29.55 dB`)
  - **Dump-Like**: `LS + interpolation` (`13.78 ~ -15.99 dB`) ~ `Ideal MMSE` (`-2.83 ~ -22.42 dB`) 사이에 모든 `Dump-Aware` 모델(`ReEsNet`: `0.77 ~ -21.20 dB`, `DNN`: `-0.46 ~ -18.45 dB`)이 위치 (`ReEsNet (Dump-Unaware)`만 위상/타이밍 불일치로 `-3.58 dB`에서 바닥 형성)

### 4.3 SNR별 PBCH BLER 및 10% BLER 달성 필요 SNR (dB)

![오프라인 PBCH BLER vs SNR](../../results/dl_channel_estimation/run_01/figures/fig2_offline_bler_vs_snr.png)

| Estimator | AWGN | TDL-B (`Dump-Unlike`) | CDL-B (`Dump-Unlike`) | **`Dump-Like`** |
|---|---:|---:|---:|---:|
| LS + interpolation (Upper Bound) | -3.3 dB | 1.0 dB | -2.1 dB | 0.8 dB |
| LS + FIR | -6.2 dB | -1.9 dB | -4.5 dB | -1.2 dB |
| LMMSE | -3.4 dB | 0.2 dB | -3.5 dB | 0.2 dB |
| DFT/IDFT | -3.3 dB | 0.4 dB | -2.4 dB | 0.5 dB |
| **ReEsNet (Dump-Aware)** | **-6.3 dB** | **-2.4 dB** | **-5.0 dB** | **-2.2 dB** |
| **DNN (Dump-Aware)** | **-6.4 dB** | -2.1 dB | **-5.4 dB** | **-2.7 dB** |
| LightDnCNN (Dump-Aware) | -4.9 dB | -1.1 dB | -4.2 dB | -1.1 dB |
| ReEsNet (Dump-Unaware) | -6.8 dB | -3.3 dB | -7.1 dB | **도달 불가 (18% floor @ 15 dB)** |
| **Ideal MMSE (Lower Bound)** | **-7.9 dB** | **-3.4 dB** | **-7.2 dB** | **-3.7 dB** |
| Perfect CSI (Oracle Upper Bound) | -8.5 dB | -4.0 dB | -8.3 dB | -5.4 dB |

- **`Dump-Like` 환경에서 `Dump-Aware`의 우위**: `DNN (Dump-Aware)`(-2.7 dB)와 `ReEsNet (Dump-Aware)`(-2.2 dB)는 기존 최고 고전 기법인 `LS + FIR`(-1.2 dB) 대비 **1.0 ~ 1.5 dB**, `LS + interpolation`(0.8 dB) 대비 **3.0 ~ 3.5 dB** 낮은 SNR에서 10% BLER을 달성하며 `Ideal MMSE`(-3.7 dB)에 근접했습니다.

---

## 5. 실측 `NRdump` 100% Hold-out 성능 평가

### 5.1 원본 실측 덤프 평가 (잡음 미주입, 전체 26개 윈도우)

![실측 원본 덤프 BLER 및 EVM](../../results/dl_channel_estimation/run_01/figures/fig4_real_dump_raw.png)

| Estimator | Windows | PBCH BLER | CRC Pass 수 | Mean EVM (%) | LGU BLER (8) | SKT BLER (8) | KT BLER (10) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LS + interpolation | 26 | 0.269 | 19 / 26 | 45.5% | 0.38 | 0.00 | 0.40 |
| **LS + FIR** | 26 | **0.192** | **21 / 26** | 45.6% | 0.38 | 0.00 | **0.20** |
| LMMSE | 26 | 0.231 | 20 / 26 | 46.2% | 0.38 | 0.00 | 0.30 |
| DFT/IDFT | 26 | 0.231 | 20 / 26 | 46.2% | 0.38 | 0.00 | 0.30 |
| **ReEsNet (Dump-Aware)** | 26 | **0.192** | **21 / 26** | 47.2% | 0.38 | 0.00 | **0.20** |
| DNN (Dump-Aware) | 26 | 0.231 | 20 / 26 | 47.6% | 0.38 | 0.00 | 0.30 |
| **LightDnCNN (Dump-Aware)** | 26 | **0.192** | **21 / 26** | 47.1% | 0.38 | 0.00 | **0.20** |
| ReEsNet (Dump-Unaware) | 26 | **0.346** | **17 / 26** | **79.2%** | **0.50** | 0.00 | **0.50** |
| Ideal MMSE | 26 | 0.231 | 20 / 26 | 45.7% | 0.38 | 0.00 | 0.30 |

- 원본 실측 덤프에서 `ReEsNet (Dump-Aware)`와 `LightDnCNN (Dump-Aware)`는 `LS + FIR`과 함께 **21/26 CRC Pass (BLER 0.192)**로 최고 성능을 기록한 반면, `Dump-Unaware`는 **17/26 (BLER 0.346, Mean EVM 79.2%)**로 크게 열화되었습니다. *(참고: 26개 중 5개 윈도우는 이미 `nrssb.search` 초기 동기 단계에서 실패/오검출된 상태이므로 BLER 0.192가 초기 동기 한계 바닥임 — 상세 감사: [technical_audit_cfo_sto.md](../../results/dl_channel_estimation/run_01/technical_audit_cfo_sto.md))*

### 5.2 실측 덤프 AWGN Noise-Loading SNR Sweep (1,206 Trials)

원본 SNR이 양호한(≥ 9 dB) 3사 클린 윈도우 14개(`LGU` 5, `SKT` 6, `KT` 3)에 시간 영역 AWGN을 정밀 주입하여 `-15:3:15 dB` 구간에서의 PBCH BLER 및 EVM을 측정했습니다.

![실측 덤프 Noise-Loading BLER vs SNR](../../results/dl_channel_estimation/run_01/figures/fig3_real_dump_bler_vs_snr.png)
![실측 덤프 Noise-Loading EVM vs SNR](../../results/dl_channel_estimation/run_01/figures/fig3b_real_dump_evm_vs_snr.png)

| Estimator | 전체 10% BLER SNR | LGU (10% BLER) | SKT (10% BLER) | KT (10% BLER) |
|---|---:|---:|---:|---:|
| LS + interpolation | -3.3 dB | -3.3 dB | -3.3 dB | -3.3 dB |
| **LS + FIR** | **-6.2 dB** | **-6.3 dB** | **-6.3 dB** | **-5.4 dB** |
| LMMSE | -3.6 dB | -3.5 dB | -4.0 dB | -3.1 dB |
| DFT/IDFT | -3.4 dB | -3.3 dB | -3.4 dB | -3.3 dB |
| **ReEsNet (Dump-Aware)** | **-4.9 dB** | **-4.5 dB** | **-6.3 dB** | **-3.8 dB** |
| DNN (Dump-Aware) | -4.1 dB | -3.7 dB | -6.2 dB | -3.7 dB |
| LightDnCNN (Dump-Aware) | -3.6 dB | -3.5 dB | -4.4 dB | -3.1 dB |
| ReEsNet (Dump-Unaware) | **+8.6 dB** | **+8.0 dB** | -4.2 dB | **+11.1 dB** |
| **Ideal MMSE (Profile-Matched)** | **-6.6 dB** | **-6.5 dB** | **-6.7 dB** | **-6.4 dB** |

- **실측 덤프에서도 입증된 `Dump-Aware` 이득**: `ReEsNet (Dump-Aware)`는 전체 실측 덤프 기준 10% BLER을 **-4.9 dB**에서 달성하여, `LS + interpolation`(-3.3 dB), `DFT/IDFT`(-3.4 dB), `LMMSE`(-3.6 dB) 대비 **1.3 ~ 1.6 dB** 우수하고, `ReEsNet (Dump-Unaware)`(+8.6 dB) 대비 **13.5 dB**의 압도적인 이득을 보였습니다.
- **고전 `LS + FIR` 및 `Ideal MMSE` 비교**: 클린 윈도우 프로파일을 알고 있는 `Ideal MMSE`는 **-6.6 dB**로 가장 낮았고, `LS + FIR`(-6.2 dB) 역시 9-tap 이동평균의 잡음 억제 효과로 저SNR에서 강건했습니다. 반면 `Dump-Aware` 모델들은 합성 `Dump-Like`에서 `LS + FIR`보다 1.0~1.5 dB 우수했으나 실측 저SNR(-6 dB 부근)에서는 1차 블라인드 위상 정렬 추정의 분산 영향으로 `LS + FIR` 대비 약 1.3 dB 차이를 보였습니다.

---

## 6. `(Un)Aware` × `(Un)Like` 종합 비교 분석

![Dump-(Un)Aware 및 Dump-(Un)Like 종합 비교](../../results/dl_channel_estimation/run_01/figures/fig7_dump_aware_ablation.png)

1. **`Dump-Unaware`의 도메인 불일치(Domain Shift) 취약성**:
   - **(a) `Dump-Unlike (TDL-B)`**에서는 `ReEsNet (Dump-Unaware)`가 `-3.3 dB`로 가장 좋은 성능을 보이지만, 이는 학습과 테스트가 동일한 이상적 가정(위상 회전·타이밍 오프셋 0)을 공유하기 때문입니다.
   - **(b) `Dump-Like`** 및 **(c) `Real USRP Dumps`**에 투입되는 순간, `Dump-Unaware`는 **18% 이상의 BLER floor**(`Dump-Like`)와 **+8.6 dB로의 급격한 성능 저하**(`Real Dumps`)를 겪습니다.
   - **(d) NMSE Envelope**: `Dump-Aware` 모델의 NMSE 곡선은 `LS + interpolation` (Upper Bound) ~ `Ideal MMSE` (Lower Bound) 음영 구간 내에서 이상적으로 추종합니다.
2. **사업자별 위상 회전에 따른 붕괴 양상((e) 패널)**:
   - 실측 덤프에서 `SKT`($\Delta\phi \approx -\pi/4$)는 비교적 완만하여 `Unaware`도 `-4.2 dB`에서 복호되지만, 심볼 간 위상 회전이 큰 **`LGU`($+3\pi/4$)와 `KT`($\pm\pi$)**에서는 `Unaware`의 10% BLER SNR이 각각 **+8.0 dB, +11.1 dB**까지 붕괴합니다.
   - 반면 `Dump-Aware` 전처리와 증강 학습을 결합한 모델은 3사 모두에서 일관된 성능(`LGU -4.5 dB`, `SKT -6.3 dB`, `KT -3.8 dB`)을 유지합니다.
3. **경량 딥러닝 모델 간 특성 비교**:
   - **ReEsNet (55.9k params)**: NMSE(`-21.20 dB @ 15 dB Dump-Like`), 오프라인 BLER, 실측 덤프 BLER 전 영역에서 가장 균형 잡힌 최고 성능을 달성했습니다.
   - **DNN / YeDNN (535.1k params)**: FLOPs가 `1.08M`으로 DL 3종 중 가장 적고 오프라인 `Dump-Like` BLER(-2.7 dB @ 10% BLER)이 가장 우수하며, 순수 행렬 곱(MLP) 구조로 **OAI C 실시간 추론 포팅에 가장 적합**합니다.
   - **LightDnCNN (38.4k params)**: 파라미터 수는 최소이지만 240×4 고해상도 격자 전체에서 Conv를 수행하므로 FLOPs(`73.4M`)가 가장 높습니다.

---

## 7. OAI (USRP B210 Host PC) 이식용 YeDNN C 포팅 ([c_oai/](../../experiments/dl_channel_estimation/c_oai/))

학습된 `YeDNN`([dnn_aware.pt](../../results/dl_channel_estimation/run_01/models/dnn_aware.pt), `535,094` params)을 OpenAirInterface(OAI) 물리계층 C 코드에 통합할 수 있도록 순수 C99 구현과 인수인계 문서를 작성했습니다.

* **인수인계서:** [OAI_DNN_HANDOVER_KO.md](../../experiments/dl_channel_estimation/c_oai/OAI_DNN_HANDOVER_KO.md)
* **가중치 C 배열:** [yednn_weights.h](../../experiments/dl_channel_estimation/c_oai/yednn_weights.h), [yednn_weights.c](../../experiments/dl_channel_estimation/c_oai/yednn_weights.c) (약 2.04 MB `.rodata`, `dnn_aware.pt`와 bit-exact 일치 검증 완료)
* **추론 및 전/후처리 C99 구현:** [dlce_yednn.h](../../experiments/dl_channel_estimation/c_oai/dlce_yednn.h), [dlce_yednn.c](../../experiments/dl_channel_estimation/c_oai/dlce_yednn.c)
  * `malloc` 없는 스택 전용 버퍼(~13 KB), Thread-safe
  * `dlce_yednn_estimate_from_grid()` (SSB `[240, 4]` 입력) 및 `dlce_yednn_estimate_from_ls()` (144개 `pilot_order` LS 입력) 제공
* **재추출·검증·빌드:** [export_dnn_weights.py](../../experiments/dl_channel_estimation/c_oai/export_dnn_weights.py), [verify_c_port.py](../../experiments/dl_channel_estimation/c_oai/verify_c_port.py), [test_yednn.c](../../experiments/dl_channel_estimation/c_oai/test_yednn.c), [Makefile](../../experiments/dl_channel_estimation/c_oai/Makefile)

---

## 8. 검증 현황 및 향후 과제

### 8.1 검증 현황
* `verify_dlce_matlab()` ([verify_dlce_matlab.m](../../experiments/dl_channel_estimation/matlab/verify_dlce_matlab.m)): **통과 (`true`)**
* `dlce.run_pipeline --stages eval report`: **정상 완료** (`8,800 × 10`, `26 × 9`, `1,206 × 9` trials) — 전체 수치표: [report.md](../../results/dl_channel_estimation/run_01/report.md)
* `pytest experiments/dl_channel_estimation/tests/test_dlce.py -v`: **15/15 통과**
* `verify_c_port.py`: **가중치 bit-exact 검증 통과** *(OAI Linux 호스트에서 `make && python3 verify_c_port.py`로 C 바이너리 vs PyTorch 추론 오차 추가 검증 필요)*

### 8.2 향후 과제
1. OAI Linux 호스트(`nr-softmodem` / `nr_dlsim` + USRP B210)에 `c_oai/` 모듈을 링크하여 실시간 TTI 내 추론 지연시간 및 CRC Pass율 검증.
2. 저SNR(-6 dB 이하) 실측 덤프에서 블라인드 위상 정렬 추정의 분산을 줄이기 위한 SNR-aware gating 또는 end-to-end 미분 가능한 위상 추정기 결합 연구.
3. 현재 `PCI 및 동기 검출 완료` 가정에서 나아가, PSS/SSS 탐색(MDR)까지 포함한 전체 초기 접속(Initial Cell Search) 파이프라인 통합 평가.
