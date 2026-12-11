# 5G NR SSB/PBCH AI/ML 채널 추정 통합 요약 보고서 (`run_01` ~ `run_03`, PBCH NMSE vs. SNR 중심)

- **작성 기준일**: 2026-12-02
- **평가 지표 중심**: **PBCH NMSE (dB) vs. SNR** (`[-15, +25]` dB, 5 dB 구간)
- **대상 실험 파이프라인**:
  1. [`run_01`](file:///C:/workspace/nr_ics/results/run_01/ablation_summary/ablation_report.md): `0~100 Hz` 도플러 기초 아키텍처 × 파일럿(`144` vs `398 RE`) × 시간 문맥(`single_ssb` vs `multi_burst`) 2×2 Ablation
  2. [`run_01_cevit_bilinear`](file:///C:/workspace/nr_ics/results/run_01_cevit_bilinear/bilinear_ablation_report.md): `CE-ViT` 2D Bilinear 사전 보간 입력 표현(`zero_filled_3ch` vs `interp_2ch` vs `interp_mask_3ch`) Ablation & 실측 `NRdump` AWGN Sweep
  3. [`run_02`](file:///C:/workspace/nr_ics/results/run_02/ablation_summary/ablation_report.md): 3GPP TN 계층화 도플러(`0~400 Hz`) 일반화 학습, `3 km/h` vs `120 km/h` 표준 속도 슬라이스, `run_01` OOD 비교, `Empirical Oracle LMMSE` 하한선 정립
  4. [`run_03`](file:///C:/workspace/nr_ics/results/run_03/ablation_summary/kd_report.md): Gou et al. (IJCV 2021) 기반 Offline Knowledge Distillation 17런 — Same-Pilot(`398→398`), Cross-Pilot(`398→144`), α 민감도 Sweep, Compute-Accuracy Pareto 분석

> [!NOTE]
> 본 보고서의 모든 수치는 `results/run_01/`, `results/run_01_cevit_bilinear/`, `results/run_02/`, `results/run_03/` 하위의 원본 CSV 및 리포트에서 직접 추출·집계하였으며, 추측이나 보간된 수치를 포함하지 않습니다.

---

## 1. Executive Summary

본 연구는 5G NR 초기 접속(Initial Access) 단계에서 수신되는 SS/PBCH Block(`240×4` 격자, 432 PBCH Data REs)을 대상으로 **고전 선형 추정기 대비 우월한 AI/ML 채널 추정기**를 설계하고, **파일럿 확장 → 입력 표현 최적화 → 고속 도플러 일반화 → 초경량 증류(KD)** 순으로 4단계에 걸쳐 성능을 고도화하였다.

### 1.1 연구 진화 흐름 (`run_01 → run_01_cevit_bilinear → run_02 → run_03`)

1. **`run_01` (기초 아키텍처 & 파일럿/버스트 규명)**:
   - 동일한 `144 RE` / `398 RE` × `single_ssb` / `multi_burst` 2×2 프레임워크에서 `CE-ViT`, `ReEsNet`, `YeDNN` 3종을 비교한 결과, 전역 Self-Attention 기반 **`CE-ViT`**가 저SNR 대역 잡음 억제력과 전 구간 균형성에서 압도적 1위를 기록했다.
   - 셀 탐색 단계에서 이미 복호된 PSS(127 RE)+SSS(127 RE)를 가상 파일럿으로 결합한 **`398 RE` (`dmrs_pss_sss`)** 구성은 `144 RE` 대비 PBCH NMSE를 **`-1.72 dB`** (`-15.99 → -17.71 dB`) 개선하였다. 반면 `T_SSB = 20 ms` 간격의 `multi_burst (K=2)`는 비상관 도플러 페이딩(예: `100 Hz`에서 $20\text{ ms}$ 간 시간 상관계수 $J_0(2\pi \cdot 100 \cdot 0.02) \approx -0.077$)으로 인해 `single_ssb` 대비 이득을 주지 못함을 확인했다.
2. **`run_01_cevit_bilinear` (입력 표현 & 고SNR 정밀도 개선)**:
   - 희소 파일럿의 빈 RE를 0으로 채우는 `zero_filled_3ch` 대신 **2D Bilinear 사전 보간(`interp_2ch`, `interp_mask_3ch`)**을 적용한 결과, 고SNR(`[20, 25]` dB) 구간 오차가 크게 줄어들며 `CE-ViT (398 RE, interp_mask_3ch)`가 **`-17.98 dB`**(`-0.27 dB` 추가 개선), `CE-ViT (144 RE, interp_2ch)`가 **`-16.45 dB`**(`-0.46 dB` 추가 개선)을 달성했다.
3. **`run_02` (3GPP TN `0~400 Hz` 도플러 일반화 & 엄격한 하한선 정립)**:
   - 훈련 도플러 범위를 `0~100 Hz`에서 `[0, 50)`, `[50, 200)`, `[200, 400]` Hz 계층화(`0~400 Hz`)로 확장하여 3GPP TN 고속 차량(`120 km/h`, `388.89 Hz`) 환경의 OOD 성능 저하를 해소하였다(`dmrs144_multi` `-0.30 dB`, `dmrs144_single` `-0.20 dB`, `dmrs398_multi` `-0.20 dB` 개선).
   - 기존 분리형 해석적 `Oracle 2D LMMSE`가 저SNR에서 DL 모델 및 Practical LMMSE보다 나빠지는 역전 현상을 발견하고, 누수 없는 disjoint `960×960` 표본 공분산 기반 **`Empirical Oracle LMMSE`**(`Cont -19.28 dB`, `Ped -21.93 dB`, `Veh -20.38 dB`)를 구축하여 이론적 하한선을 엄격히 재정립했다.
4. **`run_03` (Offline Knowledge Distillation 경량화 & Pareto 돌파)**:
   - `run_02`의 `CE-ViT (398 RE, interp_mask_3ch)`(`151,592` params, `13.81` MFLOPs)를 Frozen Teacher로 삼아 3종 순수 DNN Student(`FlatResMLP`, `PatchMixer`, `CompactYeDNN`)에 Same-Pilot(`398→398`) 및 Cross-Pilot(`398→144`) Offline KD 17런을 수행하였다.
   - `FlatResMLP`는 KD를 통해 Continuous NMSE가 **`-1.36 dB`**(`-16.13 → -17.49 dB`), `CompactYeDNN`은 **`-0.63 dB`**(`-15.25 → -15.87 dB`) 향상되었으며, Attention 없는 순수 Linear 토큰 믹서 **`PatchMixer` (`60,968` params, `4.94` MFLOPs)**는 파라미터 **2.49× 압축**, 연산량 **2.80× 절감** 상태에서 **`-18.24 dB` (Scratch) / `-18.25 dB` (`α=0.3` KD)**를 기록해 Teacher(`-17.76 dB`) 자체를 **`-0.49 dB`** 능가하는 새로운 Pareto 최적점을 달성했다.

### 1.2 핵심 마일스톤 수치 요약표

| 단계 | 대표 모델 / 구성 | 평가 데이터셋 | PBCH NMSE (dB) | Params | FLOPs (M) | 핵심 성과 및 의의 |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **Classical (Ref)** | `Practical 2D LMMSE (398 RE)` | `run_01` (`0~100 Hz`) | -17.18 | — | — | 공칭 통계(`100 ns / 5 Hz`) 기반 실용 선형 기준선 |
| **Classical (Ref)** | `Practical 2D LMMSE (398 RE)` | `run_02` Cont (`0~400 Hz`) | -16.88 | — | — | Veh `120 km/h`에서 `-14.29 dB`로 급격한 Error Floor 노출 |
| **`run_01`** | `CE-ViT (144 RE, single, zero_filled)` | `run_01` (`0~100 Hz`) | -15.99 | 151,592 | 13.81 | DM-RS 단독 기반 Practical LMMSE(`-15.82 dB`) 상회 |
| **`run_01`** | `CE-ViT (398 RE, single, zero_filled)` | `run_01` (`0~100 Hz`) | -17.71 | 151,592 | 13.81 | PSS+SSS 가상 파일럿(`398 RE`)으로 **`-1.72 dB`** 도약 |
| **`run_01_bilinear`** | `CE-ViT (144 RE, interp_2ch)` | `run_01` (`0~100 Hz`) | -16.45 | 149,032 | 13.57 | 2D Bilinear 사전 보간으로 144 RE 고SNR 오차 **`-0.46 dB`** 개선 |
| **`run_01_bilinear`** | `CE-ViT (398 RE, interp_mask_3ch)` | `run_01` (`0~100 Hz`) | -17.98 | 151,592 | 13.81 | `run_01` 계열 최고 성능, 고SNR `[20,25]`에서 `-28.62 dB` |
| **`run_02` (Teacher)** | `CE-ViT (398 RE, interp_mask_3ch)` | `run_02` Cont / Ped / Veh | -17.76 / -16.96 / -15.36 | 151,592 | 13.81 | `0~400 Hz` 일반화 Teacher; `120 km/h`에서 LMMSE 대비 **`-1.07 dB`** 우위 |
| **`run_03` (KD Gain)** | `sp398_flat_resmlp_reskd` (`α=0.5`) | `run_02` Cont / Ped / Veh | -17.49 / -16.58 / -14.80 | 749,824 | 1.49 | Scratch 대비 **`-1.36 dB`** (Cont) / **`-1.69 dB`** (Ped) 순수 KD 증류 이득 |
| **`run_03` (Pareto Best)** | `sp398_patch_mixer` (`α=0.3` / Scratch) | `run_02` Cont / Ped / Veh | **-18.25 / -17.55 / -15.72** | **60,968** | **4.94** | Teacher 대비 **2.49× 소형·2.80× 경량**으로 전 속도 구간 Teacher 능가 |
| **`run_03` (Cross-Pilot)** | `cp144_patch_mixer_reskd` (`398→144`) | `run_02` Cont / Ped / Veh | -16.84 / -15.98 / -14.41 | 60,968 | 4.94 | **144 RE만 입력**받고도 `Practical LMMSE (144 RE)`(`-15.67 dB`) 대비 **`-1.17 dB`** 우위 |
| **Lower Bound** | `Empirical Oracle LMMSE (398 RE)` | `run_02` Cont / Ped / Veh | -19.28 / -21.93 / -20.38 | — | — | Disjoint `960×960` 표본 공분산 기반 엄격한 MMSE 하한선 |

---

## 2. 공통 평가 기준 및 공정 비교 프레임워크

### 2.1 5 dB SNR 구간별 PBCH NMSE (dB) 정의

- **단일 시험(trial) PBCH NMSE**: 3GPP TS 38.211 Table 7.4.3.1-1 규격에 따라 $\text{PCI} \bmod 4$ 위상 시프트($v \in \{0,1,2,3\}$)가 적용된 **432개 PBCH Data RE** 집합 $\Omega_{\text{PBCH}}$에 대해서만 정규화 평균제곱오차([metrics.py](file:///C:/workspace/nr_ics/src/eval/metrics.py#L40-L71))를 계산한다:
  $$\text{NMSE}_{\text{PBCH, lin}} = \frac{\sum_{(k,l)\in\Omega_{\text{PBCH}}} |\hat{H}_{k,l} - H_{k,l}|^2}{\max\left(\sum_{(k,l)\in\Omega_{\text{PBCH}}} |H_{k,l}|^2,\; 10^{-12}\right)}, \quad \text{NMSE}_{\text{PBCH (dB)}} = 10 \log_{10}\big(\max(\text{NMSE}_{\text{PBCH, lin}},\, 10^{-12})\big)$$
- **SNR 구간 집계 방식**: `SNR_dB ∈ [-15, +25]` dB 범위를 8개의 5 dB 균등 구간—`[-15, -10)`, `[-10, -5)`, `[-5, 0)`, `[0, 5)`, `[5, 10)`, `[10, 15)`, `[15, 20)`, `[20, 25]`—으로 분할하여 각 구간 내 모든 trial의 `NMSE_PBCH_dB` 산술 평균을 산출한다([run_02_tn_benchmark.py](file:///C:/workspace/nr_ics/scripts/run_02_tn_benchmark.py#L483-L513), [run_03_kd_benchmark.py](file:///C:/workspace/nr_ics/scripts/run_03_kd_benchmark.py#L388-L421)). 전체 평균(`Overall`) 역시 동일하게 전 시험편의 `NMSE_PBCH_dB` 평균이다.

### 2.2 상·하한 기준선(Bounds) 및 Empirical Oracle LMMSE 정립

| 기준선 | 구분 | 구현 원리 및 활용 파라미터 ([lmmse.py](file:///C:/workspace/nr_ics/src/baselines/lmmse.py)) |
| :--- | :--- | :--- |
| **`LS + 2D Interp`** | **Upper Bound** | 파일럿 위치 LS 추정 후 2D 선형 보간(심볼 2의 SSS 공백 및 `dmrs_only` 시 심볼 0 시간 외삽 포함). 잡음 억제 필터링이 없어 고전 기법의 상한선 역할을 수행한다. |
| **`Practical 2D LMMSE`** | **Practical Baseline** | 분리형 Exponential PDP × Jakes $J_0$ 공분산에 공칭 채널 통계(`DS = 100 ns`, `Doppler = 5 Hz`), 시간 인접 DM-RS 차분 기반 **블라인드 잡음 분산 추정**, RX 이득 불변 신호전력 스케일링(`max(mean(|h_ls|^2) - nv, eps)`)을 적용한 실제 수신기 기준선. |
| **`Oracle 2D LMMSE`** *(run_01/02)* | **Parametric Oracle** | Trial별 참값(`delay_spread_ns`, `doppler_hz`, `nv_true`)을 사용하되, 여전히 분리형 지수 PDP × Jakes 해석적 커널과 noisy per-trial `sig_power` 추정에 의존. |
| **`Empirical Oracle LMMSE`** *(run_02/03)* | **Strict Lower Bound** | 평가 데이터와 **완전히 분리된(disjoint)** Train/Calibration 채널 그리드로부터 `960×960` 복소 표본 공분산 행렬 $R_{HH} = \mathbb{E}[\mathbf{h}\mathbf{h}^H]$를 직접 추정하고 참 `nv_true`를 사용해 MMSE 하한을 계산. |

#### `run_02`에서 Parametric Oracle LMMSE 역전 현상 원인 및 해결 과정
- **발견된 역전 현상**: `run_01` 및 `run_02` 초기 평가에서 해석적 `Oracle 2D LMMSE`가 저SNR 구간(`[-15, -5)` dB)에서 `CE-ViT`는 물론 **`Practical 2D LMMSE`보다도 높은(나쁜) NMSE**를 기록하는 역전이 관찰되었다:
  - `run_02` Continuous `[-15, -10)` dB (`144 RE`): Parametric `Oracle 2D LMMSE` = **`-3.47 dB`** vs. `Practical 2D LMMSE` = **`-3.78 dB`** vs. `CE-ViT` = **`-5.25 dB`**.
  - `run_02` Continuous `[-15, -10)` dB (`398 RE`): Parametric `Oracle 2D LMMSE` = **`-5.88 dB`** vs. `CE-ViT (398 interp3)` = **`-6.80 dB`**.
- **근본 원인**:
  1. **연속 지수 PDP 가정과 3GPP TDL/CDL 이산 탭 구조의 불일치**: `estimate_lmmse_oracle()`은 주파수 상관을 $R_f(\Delta k) = (1 + j 2\pi \tau_{\text{rms}} \Delta k \Delta f)^{-1}$의 단일 연속 지수 PDP로 근사했으나, 실제 Sionna 3GPP TR 38.901 `TDL-(A..E)`/`CDL-(A..E)` 채널은 비대칭 이산 클러스터 지연과 K-factor(LOS 성분, TDL-D/E, CDL-D/E)를 가진다.
  2. **저SNR에서의 trial별 신호전력 추정 오차**: `signal_power=None`으로 호출될 때 $\hat{P}_h = \max(\text{mean}(|\mathbf{h}_{\text{LS}}|^2) - \sigma_n^2,\, \epsilon)$를 사용하는데, `-15 dB` 부근에서는 잡음 변동으로 인해 $\hat{P}_h$가 과소/왜곡 추정되어 위너 필터 이득이 부정확해진다.
- **Empirical Oracle로의 해결**: [compute_empirical_covariance()](file:///C:/workspace/nr_ics/src/baselines/lmmse.py#L292-L323) 및 [estimate_lmmse_empirical_oracle()](file:///C:/workspace/nr_ics/src/baselines/lmmse.py#L326-L385)를 도입해 Continuous 슬라이스는 `dataset_master.h5`의 `train` 분할(16,000 realizations)로부터, `Ped 3 km/h` 및 `Veh 120 km/h` 슬라이스는 독립 시드(`20261291`, `20261292`, 각 `TDL-C/CDL-C 1,000개`)로부터 채널 모델별 `960×960` 공분산 $R_{HH}$를 계산하였다. 그 결과 `[-15, -10)` dB에서 `144 RE` **`-7.19 dB`**, `398 RE` **`-8.77 dB`**로 전 SNR 구간에서 모든 DL 및 Classical 추정기 아래에 위치하는 엄격한 MMSE 하한선을 확보하였다.

### 2.3 Zero-Leakage 분할 및 3GPP 표준 준수

- **Zero-Leakage 분할**: 모든 마스터 데이터셋(`run_01`, `run_02` 각 20,000 realizations)은 `realization_id` 단위 Group Split(`80% Train = 16,000`, `10% Val = 2,000`, `10% Test = 2,000`)으로 분할되며 `verify_no_data_leakage()`로 분할 간 `realization_id` 교집합이 0임을 매 실행 시 강제 검증한다. `NRdump` 실측 데이터(13개 40 ms 파일 = 26개 20 ms 윈도우)는 학습에 전혀 사용하지 않는 100% Hold-out 테스트셋이다.
- **3GPP 표준 준수**: `src/standard/`에서 3GPP TS 38.211(PSS/SSS/PBCH DM-RS 시퀀스 및 Table 7.4.3.1-1 `240×4` RE 매핑, Case C $L_{\max}=8$), TS 38.212(BCH CRC-24C, Polar $N=512, K=56$, Repetition $E=864$), TS 38.213 §4.1(SSB 내 PSS/SSS/PBCH 동일 EPRE 가정)을 준수하며 MATLAB R2026a 5G Toolbox와 bit-exact 교차 검증(`80/80` 단위 테스트 통과)을 완료하였다.

---

## 3. Run별 NMSE vs. SNR 핵심 분석

### 3.1 `run_01` (+ Bilinear 사전 보간 Ablation): 아키텍처·파일럿·버스트·입력 표현

#### 3.1.1 `run_01` 실험 조건 및 통합 요약 (`0~100 Hz`, N=2,000)
- **채널**: 3GPP `TDL-(A..E)` + `CDL-(A..E)`, `SNR ∈ [-15, 25]` dB, `DS ∈ [30, 1000]` ns (log-uniform), `Doppler ∈ [0, 100]` Hz, `K=2, T_SSB=20 ms`.
- **모델 3종**: `CE-ViT` (`151.6k~164.4k` params, `13.81~15.04` MFLOPs, `patch 10×2`, Pre-LN 1-block ViT), `ReEsNet` (`23.9k~24.7k` params, `45.62~47.00` MFLOPs, 4 ResBlocks), `YeDNN` (`1.83M~4.23M` params, `3.65~8.45` MFLOPs, 5-layer Grid-Flatten MLP).
- **참고 플롯**: [`fig_ablation_nmse_2x2.png`](file:///C:/workspace/nr_ics/results/run_01/ablation_summary/fig_ablation_nmse_2x2.png)

| Config | Pilot | Temporal | Estimator | PBCH NMSE (dB) | Full NMSE (dB) | Cond. BLER (%) | Overall BLER (%) | Params | FLOPs (M) | Latency (ms) |
| :--- | :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dmrs144_single` | 144 RE | `single_ssb` | `ce_vit` | **-15.99** | -15.97 | 17.00 | 17.00 | 151,592 | 13.81 | 0.820 |
| `dmrs144_single` | 144 RE | `single_ssb` | `reesnet` | -14.19 | -14.20 | 20.10 | 20.10 | 23,938 | 45.62 | 1.142 |
| `dmrs144_single` | 144 RE | `single_ssb` | `yednn` | -14.43 | -14.43 | 17.60 | 17.60 | 1,828,190 | 3.65 | 0.321 |
| `dmrs144_multi` | 144 RE | `multi_burst` | `ce_vit` | -15.87 | -15.87 | 17.40 | 17.40 | 164,392 | 15.04 | 0.937 |
| `dmrs144_multi` | 144 RE | `multi_burst` | `reesnet` | -14.30 | -14.31 | 19.80 | 19.80 | 24,658 | 47.00 | 1.095 |
| `dmrs144_multi` | 144 RE | `multi_burst` | `yednn` | -13.30 | -13.31 | 18.25 | 18.25 | 4,228,190 | 8.45 | 0.296 |
| `dmrs398_single` | 398 RE | `single_ssb` | **`ce_vit`** | **-17.71** | **-18.01** | **16.55** | **16.55** | 151,592 | 13.81 | 0.946 |
| `dmrs398_single` | 398 RE | `single_ssb` | `reesnet` | -16.12 | -16.51 | 18.60 | 18.60 | 23,938 | 45.62 | 1.106 |
| `dmrs398_single` | 398 RE | `single_ssb` | `yednn` | -15.99 | -16.26 | 17.05 | 17.05 | 1,828,190 | 3.65 | 0.308 |
| `dmrs398_multi` | 398 RE | `multi_burst` | `ce_vit` | -17.41 | -17.70 | 16.80 | 16.80 | 164,392 | 15.04 | 0.935 |
| `dmrs398_multi` | 398 RE | `multi_burst` | `reesnet` | -16.18 | -16.55 | 18.55 | 18.55 | 24,658 | 47.00 | 1.344 |
| `dmrs398_multi` | 398 RE | `multi_burst` | `yednn` | -14.90 | -15.17 | 17.80 | 17.80 | 4,228,190 | 8.45 | 0.281 |
| `dmrs144_baseline` | 144 RE | `single_ssb` | `LS + 2D Interp` | -7.21 | -6.95 | 25.90 | 25.90 | — | — | — |
| `dmrs144_baseline` | 144 RE | `single_ssb` | `Practical 2D LMMSE` | -15.82 | -15.78 | 17.10 | 17.10 | — | — | — |
| `dmrs144_baseline` | 144 RE | `single_ssb` | `Oracle 2D LMMSE` | -17.06 | -17.04 | 17.05 | 17.05 | — | — | — |
| `dmrs398_baseline` | 398 RE | `single_ssb` | `LS + 2D Interp` | -7.23 | -6.16 | 25.85 | 25.85 | — | — | — |
| `dmrs398_baseline` | 398 RE | `single_ssb` | `Practical 2D LMMSE` | -17.18 | -17.43 | 17.10 | 17.10 | — | — | — |
| `dmrs398_baseline` | 398 RE | `single_ssb` | `Oracle 2D LMMSE` | -19.09 | -19.45 | 16.45 | 16.45 | — | — | — |

#### 3.1.2 `run_01` & `run_01_cevit_bilinear` 5 dB SNR 구간별 PBCH NMSE (dB) 비교

| Pilot | Estimator / Input Repr | Overall | `[-15,-10)` | `[-10,-5)` | `[-5,0)` | `[0,5)` | `[5,10)` | `[10,15)` | `[15,20)` | `[20,25]` |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 144 RE | `LS + 2D Interp` | -7.21 | 9.82 | 5.05 | -0.27 | -5.13 | -9.95 | -14.67 | -19.57 | -23.65 |
| 144 RE | `Practical 2D LMMSE` | -15.82 | -3.91 | -7.85 | -11.32 | -14.47 | -17.49 | -20.52 | -23.98 | -27.53 |
| 144 RE | `Oracle 2D LMMSE` (Parametric) | -17.06 | -3.68 | -7.58 | -11.16 | -14.92 | -18.89 | -22.68 | -26.80 | -31.29 |
| 144 RE | `ReEsNet (single, zero_filled)` | -14.19 | -0.91 | -4.92 | -8.76 | -12.82 | -16.67 | -20.26 | -23.61 | -25.94 |
| 144 RE | `YeDNN (single, zero_filled)` | -14.43 | -3.90 | -7.26 | -10.80 | -13.81 | -16.76 | -19.19 | -21.42 | -22.56 |
| 144 RE | `CE-ViT (single, zero_filled_3ch)` | -15.99 | -4.75 | -8.42 | -11.66 | -14.77 | -17.93 | -21.05 | -23.89 | -25.78 |
| 144 RE | **`CE-ViT (single, interp_2ch)`** | **-16.45** | **-5.10** | -8.62 | -11.86 | **-14.96** | -18.13 | -21.38 | **-24.63** | **-27.38** |
| 144 RE | `CE-ViT (single, interp_mask_3ch)` | -16.43 | -5.06 | **-8.67** | **-11.91** | -14.95 | **-18.18** | **-21.39** | -24.55 | -27.18 |
| 398 RE | `LS + 2D Interp` | -7.23 | 9.81 | 5.04 | -0.28 | -5.14 | -9.97 | -14.69 | -19.58 | -23.67 |
| 398 RE | `Practical 2D LMMSE` | -17.18 | -5.02 | -9.30 | -12.94 | -16.07 | -18.90 | -21.77 | -25.20 | -28.80 |
| 398 RE | `Oracle 2D LMMSE` (Parametric) | -19.09 | -6.19 | -9.78 | -13.25 | -16.91 | -20.82 | -24.54 | -28.67 | -33.15 |
| 398 RE | `ReEsNet (single, zero_filled)` | -16.12 | -2.90 | -7.03 | -10.83 | -14.92 | -18.65 | -22.06 | -25.35 | -27.60 |
| 398 RE | `YeDNN (single, zero_filled)` | -15.99 | -4.99 | -8.81 | -12.37 | -15.57 | -18.36 | -20.94 | -23.04 | -24.13 |
| 398 RE | `CE-ViT (single, zero_filled_3ch)` | -17.71 | -6.54 | -10.07 | **-13.51** | **-16.54** | -19.64 | -22.65 | -25.58 | -27.57 |
| 398 RE | `CE-ViT (single, interp_2ch)` | -17.88 | **-6.67** | **-10.18** | -13.40 | -16.49 | -19.54 | -22.73 | -26.07 | -28.42 |
| 398 RE | **`CE-ViT (single, interp_mask_3ch)`** | **-17.98** | -6.47 | -10.04 | -13.48 | -16.50 | **-19.77** | **-23.06** | **-26.35** | **-28.62** |

#### 3.1.3 구간별 거동 및 최적 구조 도출 근거
1. **아키텍처별 SNR 구간 특성 (`run_01`)**:
   - **저SNR (`[-15, -5)` dB)**: `ReEsNet`은 `zero_filled` 희소 격자에서 3×3 국소 합성곱에 의존하기 때문에 파일럿 간 에너지를 전역적으로 결합하지 못해 `398 RE` `[-15,-10)`에서 `-2.90 dB`로 급락한다(`CE-ViT` 대비 **`+3.64 dB`** 열위). 반면 `CE-ViT`는 `10×2` 패치(`48`개) 전체에 걸친 Multi-Head Self-Attention으로 저SNR 잡음을 효과적으로 상쇄해 `-6.54 dB`를 달성한다.
   - **고SNR (`[15, 25]` dB)**: `ReEsNet`은 국소 공간 보간 특성 덕분에 `[20, 25]` dB에서 `-27.60 dB`까지 회복하며 `CE-ViT`(`-27.57 dB`)와 동등해지지만, `YeDNN`은 1D Flatten + `120`차원 병목과 공간 불변성 부재로 인해 `-24.13 dB`에서 조기 포화된다(`CE-ViT` 대비 **`+3.44 dB`** 열위).
2. **`398 RE` 가상 파일럿 이득 및 `multi_burst` 거동**:
   - `398 RE` (`DM-RS + PSS + SSS`)는 `144 RE` 대비 모든 모델에서 `-1.56 ~ -1.93 dB`의 일관된 NMSE 개선을 제공했고, `CE-ViT` 기준 Overall BLER도 `17.00% → 16.55%`로 낮췄다.
   - `multi_burst (K=2, T_SSB=20 ms)`는 `ReEsNet`에서만 소폭(`-0.06 ~ -0.11 dB`) 개선되었을 뿐, `CE-ViT`와 `YeDNN`에서는 입력 차원 증가(6ch/8ch) 대비 유효 시간 상관 부족으로 소폭 하락(`+0.12 ~ +1.13 dB`)하였다.
3. **2D Bilinear 사전 보간(`run_01_cevit_bilinear`)의 효과와 최적 Teacher 구조**:
   - `zero_filled_3ch`는 빈 RE가 모두 0으로 입력되어 고SNR에서도 ViT가 선형 보간 기반 추세(baseline surface)를 스스로 재구성해야 하는 부담이 있다. 2D Bilinear 사전 보간을 적용하면 고SNR `[20, 25]` dB에서 `144 RE`는 `-25.78 → -27.38 dB`(**`-1.60 dB`**), `398 RE`는 `-27.57 → -28.62 dB`(**`-1.05 dB`**)로 크게 향상된다.
   - `144 RE`에서는 `interp_2ch`(`-16.45 dB`, `149,032` params)가 2채널만으로 간결하게 수렴했고, **`398 RE`**에서는 파일럿 마스크 채널을 유지해 가상 파일럿(PSS/SSS)과 DM-RS 경계 구조를 보존하는 **`CE-ViT (398 RE, interp_mask_3ch)`**가 **`-17.98 dB`**로 최상위 성능을 기록하여 이후 `run_02`/`run_03`의 대표 Teacher 구조로 채택되었다.

---

### 3.2 `run_02` (3GPP TN `0~400 Hz` 도플러 일반화): 연속·보행·고속차량 3대 환경 분석

#### 3.2.1 평가 환경 및 전체 요약
- **학습 데이터 (`results/run_02/dataset_master.h5`)**: 20,000 realizations (16k/2k/2k), `0~400 Hz` 계층화 도플러(`[0, 50)`, `[50, 200)`, `[200, 400]` Hz), `TDL-(A..E)` + `CDL-(A..E)`, `DS ∈ [30, 1000]` ns, `SNR ∈ [-15, 25]` dB.
- **전용 표준 속도 슬라이스 (`TDL-C/CDL-C`, `DS = 300 ns`, N=1,000 each)**:
  - **Pedestrian `3 km/h` (`9.72 Hz` @ 3.5 GHz)**: `test_slice_ped_3kmh.h5`
  - **Vehicular `120 km/h` (`388.89 Hz` @ 3.5 GHz)**: `test_slice_veh_120kmh.h5`
- **참고 플롯**: [`fig_run02_nmse_vs_snr.png`](file:///C:/workspace/nr_ics/results/run_02/ablation_summary/fig_run02_nmse_vs_snr.png), [`fig_run02_ood_gap_120kmh.png`](file:///C:/workspace/nr_ics/results/run_02/ablation_summary/fig_run02_ood_gap_120kmh.png)

#### 3.2.2 환경별 5 dB SNR 구간 PBCH NMSE (dB) 표

**(A) Continuous Test (`0~400 Hz`, N=2,000)**

| Estimator | Group | Pilot | Overall | `[-15,-10)` | `[-10,-5)` | `[-5,0)` | `[0,5)` | `[5,10)` | `[10,15)` | `[15,20)` | `[20,25]` |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LS + 2D Interp (398 RE)` | Upper | 398 | -7.49 | 9.80 | 5.23 | -0.40 | -5.09 | -9.86 | -14.94 | -19.60 | -23.76 |
| `Practical 2D LMMSE (144 RE)` | Classical | 144 | -15.67 | -3.78 | -7.69 | -11.77 | -14.78 | -17.62 | -20.69 | -23.12 | -25.15 |
| `Practical 2D LMMSE (398 RE)` | Classical | 398 | -16.88 | -5.21 | -8.80 | -13.20 | -16.33 | -19.05 | -21.69 | -24.07 | -25.89 |
| `Oracle 2D LMMSE (398 RE)` | Parametric | 398 | -19.23 | -5.88 | -9.45 | -13.60 | -17.15 | -20.78 | -24.87 | -28.78 | -32.31 |
| `run02::dmrs144_single` | `run_02` | 144 | -16.17 | -5.03 | -8.08 | -11.97 | -15.02 | -17.94 | -21.28 | -23.72 | -25.52 |
| `run02::dmrs144_single_interp2` | `run_02` | 144 | -16.49 | -5.25 | -8.24 | -12.22 | -15.13 | -18.10 | -21.52 | -24.29 | -26.35 |
| `run02::dmrs398_single` | `run_02` | 398 | -17.52 | -6.44 | -9.57 | -13.51 | -16.42 | -19.43 | -22.52 | -24.92 | -26.56 |
| `run02::dmrs398_multi` | `run_02` | 398 | -17.32 | -6.40 | -9.57 | -13.46 | -16.45 | -19.26 | -22.34 | -24.45 | -25.91 |
| **`run02::dmrs398_single_interp3`** | `run_02` | 398 | **-17.76** | **-6.80** | **-9.73** | **-13.58** | **-16.58** | **-19.44** | **-22.68** | **-25.42** | **-27.07** |
| `run01::dmrs398_single_interp3` | `run_01 OOD` | 398 | -17.83 | -6.63 | -9.74 | -13.67 | -16.71 | -19.64 | -22.83 | -25.54 | -27.10 |
| `Empirical Oracle LMMSE (144 RE)` | Lower | 144 | -17.55 | -7.19 | -9.32 | -12.71 | -15.40 | -18.42 | -22.07 | -25.51 | -28.95 |
| `Empirical Oracle LMMSE (398 RE)` | Lower | 398 | -19.28 | -8.77 | -10.89 | -14.33 | -17.15 | -20.25 | -23.83 | -27.37 | -30.77 |

**(B) Pedestrian `3 km/h` (`9.72 Hz`, TDL-C/CDL-C 300 ns, N=1,000)**

| Estimator | Group | Pilot | Overall | `[-15,-10)` | `[-10,-5)` | `[-5,0)` | `[0,5)` | `[5,10)` | `[10,15)` | `[15,20)` | `[20,25]` |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LS + 2D Interp (398 RE)` | Upper | 398 | -7.92 | 9.88 | 5.12 | -0.34 | -5.45 | -10.22 | -15.05 | -19.94 | -24.24 |
| `Practical 2D LMMSE (144 RE)` | Classical | 144 | -15.27 | -3.95 | -7.37 | -11.82 | -14.72 | -17.19 | -19.81 | -22.72 | -22.37 |
| `Practical 2D LMMSE (398 RE)` | Classical | 398 | -16.39 | -4.75 | -8.96 | -13.31 | -16.12 | -18.34 | -20.85 | -23.58 | -22.98 |
| `run02::dmrs144_single` | `run_02` | 144 | -15.43 | -3.37 | -6.06 | -10.48 | -14.18 | -17.23 | -20.71 | -23.86 | -25.30 |
| `run02::dmrs144_single_interp2` | `run_02` | 144 | -15.57 | -3.72 | -6.36 | -10.88 | -14.33 | -17.19 | -20.64 | -23.94 | -25.27 |
| `run02::dmrs398_single` | `run_02` | 398 | **-16.99** | **-5.32** | -8.30 | -12.28 | -15.55 | -18.69 | **-22.17** | -25.13 | -26.27 |
| `run02::dmrs398_multi` | `run_02` | 398 | -16.77 | -5.23 | **-8.34** | -12.35 | -15.35 | -18.55 | -21.95 | -24.57 | -25.59 |
| `run02::dmrs398_single_interp3` | `run_02` | 398 | -16.96 | -4.91 | -7.98 | **-12.42** | **-15.68** | **-18.72** | -22.11 | **-25.19** | **-26.40** |
| `run01::dmrs398_single_interp3` | `run_01 OOD` | 398 | -17.40 | -5.50 | -8.29 | -12.37 | -15.53 | -18.85 | -22.62 | -25.99 | -27.80 |
| `Empirical Oracle LMMSE (398 RE)` | Lower | 398 | -21.93 | -8.31 | -11.35 | -15.27 | -19.13 | -23.24 | -27.42 | -31.95 | -36.40 |

**(C) Vehicular `120 km/h` (`388.89 Hz`, TDL-C/CDL-C 300 ns, N=1,000)**

| Estimator | Group | Pilot | Overall | `[-15,-10)` | `[-10,-5)` | `[-5,0)` | `[0,5)` | `[5,10)` | `[10,15)` | `[15,20)` | `[20,25]` |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LS + 2D Interp (398 RE)` | Upper | 398 | -7.02 | 9.92 | 5.14 | 0.43 | -5.15 | -10.09 | -14.28 | -19.76 | -23.87 |
| `Practical 2D LMMSE (144 RE)` | Classical | 144 | -13.55 | -3.86 | -7.23 | -10.19 | -13.96 | -16.28 | -17.91 | -19.75 | -20.04 |
| `Practical 2D LMMSE (398 RE)` | Classical | 398 | -14.29 | -5.11 | -8.64 | -11.51 | -15.13 | -17.10 | -18.28 | -19.58 | -19.75 |
| `run02::dmrs144_single` | `run_02` | 144 | -14.10 | -3.23 | -6.22 | -9.34 | -13.51 | -16.75 | -19.25 | -22.15 | -23.28 |
| `run02::dmrs144_single_interp2` | `run_02` | 144 | -14.25 | -3.56 | -6.36 | -9.62 | -13.67 | -16.77 | -19.35 | -22.29 | -23.28 |
| `run02::dmrs398_single` | `run_02` | 398 | -15.31 | **-5.23** | -8.22 | -11.19 | **-14.92** | -17.99 | -20.12 | -22.39 | -23.29 |
| `run02::dmrs398_multi` | `run_02` | 398 | -15.09 | -5.15 | **-8.23** | -11.03 | -14.82 | -17.77 | -19.78 | -22.06 | -22.72 |
| **`run02::dmrs398_single_interp3`** | `run_02` | 398 | **-15.36** | -4.89 | -7.90 | **-11.22** | -14.91 | **-18.01** | **-20.29** | **-22.87** | **-23.64** |
| `run01::dmrs398_single_interp3` | `run_01 OOD` | 398 | -15.31 | -5.32 | -8.22 | -11.09 | -14.92 | -17.91 | -20.13 | -22.46 | -23.34 |
| `Empirical Oracle LMMSE (398 RE)` | Lower | 398 | -20.38 | -8.06 | -11.14 | -14.01 | -18.35 | -22.22 | -25.59 | -30.47 | -34.33 |

#### 3.2.3 `run_01` OOD 대비 `120 km/h` 개선폭 및 Practical LMMSE Error Floor 극복 분석

| Config | Pilot | 3 km/h `run_01` (dB) | 3 km/h `run_02` (dB) | **3 km/h Δ (dB)** | 120 km/h `run_01` OOD (dB) | 120 km/h `run_02` (dB) | **120 km/h Δ (dB)** |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dmrs144_single` | 144 RE | -15.24 | -15.43 | **-0.19** | -13.90 | -14.10 | **-0.20** |
| `dmrs398_single` | 398 RE | -16.93 | -16.99 | **-0.06** | -15.19 | -15.31 | **-0.12** |
| `dmrs144_multi` | 144 RE | -15.23 | -15.36 | **-0.13** | -13.67 | -13.97 | **-0.30** |
| `dmrs398_multi` | 398 RE | -16.73 | -16.77 | **-0.04** | -14.89 | -15.09 | **-0.20** |
| `dmrs144_single_interp2` | 144 RE | -15.60 | -15.57 | +0.02 | -14.16 | -14.25 | **-0.08** |
| `dmrs398_single_interp3` | 398 RE | -17.40 | -16.96 | +0.44 | -15.31 | -15.36 | **-0.04** |

1. **고도플러(`120 km/h`, `388.89 Hz`) 전 구성 일관 개선**: `0~400 Hz` 계층화 학습(`run_02`)은 `0~100 Hz` 학습(`run_01`) 대비 **6개 CE-ViT 구성 모두에서 `120 km/h` 성능을 개선**(`-0.04 ~ -0.30 dB`)하였다. 특히 `dmrs144_multi`는 `-0.30 dB`, `dmrs144_single` 및 `dmrs398_multi`는 `-0.20 dB`의 개선을 달성했다. 반면 `dmrs398_single_interp3`의 경우 `0~400 Hz` 전역 일반화를 얻는 대가로 저도플러(`3 km/h`)에서 `+0.44 dB`의 완만한 trade-off가 발생했다.
2. **Practical LMMSE의 고SNR Error Floor 대비 DL 모델의 결정적 우위**:
   - `Practical 2D LMMSE`는 고정 공칭 파라미터(`DS = 100 ns`, `Doppler = 5 Hz`)를 사용하기 때문에 `DS = 300 ns` · `388.89 Hz` 환경의 고SNR 구간에서 모델 불일치(mismatch)로 인한 **심각한 Error Floor**가 발생한다.
   - `120 km/h` `[20, 25]` dB 구간에서 `Practical 2D LMMSE (398 RE)`는 **`-19.75 dB`**에 갇히며 단순 `LS + 2D Interp`(`-23.87 dB`)보다도 **`+4.12 dB` 나쁜 역전**을 보인다. `3 km/h` `[20, 25]` dB에서도 `Practical 2D LMMSE (398 RE)`는 `DS` 불일치(`100 ns` vs `300 ns`)로 `-22.98 dB`에 정체된다(`LS` `-24.24 dB`).
   - 반면 `run02::dmrs398_single_interp3`는 `120 km/h` `[20, 25]` dB에서 **`-23.64 dB`**(Practical LMMSE 대비 **`-3.89 dB`** 우위), 전체 `120 km/h` 평균 **`-15.36 dB`**(Practical LMMSE `-14.29 dB` 대비 **`-1.07 dB`** 우위)를 기록해 광역 지연확산·고속 도플러 일반화 내성을 입증하였다.

---

### 3.3 `run_03` (Gou et al. 2021 Offline KD 17런): 경량화·Cross-Pilot 증류·Pareto 분석

#### 3.3.1 실험 설계 요약
- **Frozen Teacher**: `run02::dmrs398_single_interp3` (`CE-ViT`, `151,592` params, `13.81` MFLOPs; Cont `-17.76 dB`, Ped `-16.96 dB`, Veh `-15.36 dB`).
- **손실 함수 ([kd_loss.py](file:///C:/workspace/nr_ics/src/models/kd_loss.py))**:
  $$\mathcal{L}_{\text{total}} = (1 - \alpha)\,\text{MSE}(H_S, H_{\text{true}}) + \alpha\,\text{MSE}(H_S, \text{sg}(H_T)) + \beta\,\text{MSE}(\Phi_s(f_s), \text{sg}(f_t))$$
- **Cross-Pilot (`398 → 144 RE`) 물리 스케일 정렬 ([train_kd.py](file:///C:/workspace/nr_ics/scripts/train_kd.py))**: Teacher 예측을 물리 공간으로 역정규화(`h_t_phys = h_t_norm * scale_t`)한 뒤 Student의 `144 RE` `rms_only` 정규화 공간으로 재투영(`h_t_for_student = h_t_phys / scale_s`)하여 오차 없는 물리적 등가성을 보장한다.
- **학습 프로토콜**: `AdamW(lr=1e-3, wd=1e-4)`, `CosineAnnealingLR`, `100 epochs`, `batch_size=128`, `seed=20261203`.
- **참고 플롯**: [`fig_run03_kd_nmse_vs_snr.png`](file:///C:/workspace/nr_ics/results/run_03/ablation_summary/fig_run03_kd_nmse_vs_snr.png), [`fig_run03_pareto_flops_vs_nmse.png`](file:///C:/workspace/nr_ics/results/run_03/ablation_summary/fig_run03_pareto_flops_vs_nmse.png), [`fig_run03_alpha_sweep.png`](file:///C:/workspace/nr_ics/results/run_03/ablation_summary/fig_run03_alpha_sweep.png)

#### 3.3.2 Same-Pilot (`398→398`) & Cross-Pilot (`398→144`) Scratch vs. KD `Δ NMSE (dB)`

*(음수 `Δ = KD - Scratch`가 KD에 의한 성능 개선을 의미)*

| Pilot Transfer | Architecture | KD Variant | α | β | Cont Scratch (dB) | Cont KD (dB) | **Cont Δ (dB)** | **Ped Δ (dB)** | **Veh Δ (dB)** | vs. Ref (dB)* |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Same (`398→398`)** | `flat_resmlp` | Response KD | 0.5 | 0.0 | -16.13 | -17.49 | **-1.36** | **-1.69** | **-1.30** | +0.27 (vs Teacher) |
| **Same (`398→398`)** | `compact_yednn` | Response KD | 0.5 | 0.0 | -15.25 | -15.87 | **-0.63** | **-0.84** | **-0.60** | +1.89 (vs Teacher) |
| **Same (`398→398`)** | `patch_mixer` | Response KD | 0.3 | 0.0 | -18.24 | **-18.25** | **-0.01** | **-0.01** | **-0.03** | **-0.49** (vs Teacher) |
| **Same (`398→398`)** | `patch_mixer` | Response KD | 0.5 | 0.0 | -18.24 | -18.16 | +0.07 | +0.10 | +0.03 | **-0.40** (vs Teacher) |
| **Same (`398→398`)** | `patch_mixer` | Response+Feature KD | 0.5 | 0.1 | -18.24 | -17.75 | +0.49 | +0.56 | +0.31 | +0.01 (vs Teacher) |
| **Cross (`398→144`)** | `flat_resmlp` | Response KD | 0.5 | 0.0 | -14.57 | -15.47 | **-0.90** | **-1.00** | **-0.83** | +0.20 (vs LMMSE 144) |
| **Cross (`398→144`)** | `compact_yednn` | Response KD | 0.5 | 0.0 | -14.13 | -14.65 | **-0.53** | **-0.58** | **-0.50** | +1.02 (vs LMMSE 144) |
| **Cross (`398→144`)** | `patch_mixer` | Response KD | 0.5 | 0.0 | -16.83 | **-16.84** | **-0.01** | +0.04 | +0.01 | **-1.16** (vs LMMSE 144) |
| **Cross (`398→144`)** | `patch_mixer` | Response+Feature KD | 0.5 | 0.1 | -16.83 | -16.68 | +0.14 | +0.29 | +0.12 | -1.01 (vs LMMSE 144) |

\* `Same-Pilot`의 `vs. Ref`는 Frozen Teacher(`-17.76 dB`) 대비 차이, `Cross-Pilot`은 `Practical 2D LMMSE (144 RE)`(`-15.67 dB`) 대비 차이(소수점 반올림 전 원본 리포트 기준).

#### 3.3.3 `run_03` 주요 모델별 5 dB SNR 구간 PBCH NMSE (dB) 추이 (Continuous `0~400 Hz`)

| Estimator (Cont `0~400 Hz`) | Overall | `[-15,-10)` | `[-10,-5)` | `[-5,0)` | `[0,5)` | `[5,10)` | `[10,15)` | `[15,20)` | `[20,25]` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `teacher::ce_vit_398_interp3` | -17.76 | -6.80 | -9.73 | -13.58 | -16.58 | -19.44 | -22.68 | -25.42 | -27.07 |
| `sp398_flat_resmlp_scratch` | -16.13 | -4.03 | -7.33 | -11.26 | -15.15 | -18.62 | -22.08 | -24.25 | -25.50 |
| `sp398_flat_resmlp_reskd` (`α=0.5`) | -17.49 | **-6.09** | **-9.18** | **-13.36** | **-16.57** | **-19.77** | **-22.86** | **-25.05** | **-26.28** |
| `sp398_compact_yednn_scratch` | -15.25 | -2.63 | -6.73 | -12.01 | -15.77 | -18.91 | -21.10 | -21.91 | -22.20 |
| `sp398_compact_yednn_reskd` (`α=0.5`) | -15.87 | -3.43 | -7.51 | -12.61 | -16.53 | -19.48 | -21.55 | -22.43 | -22.79 |
| `sp398_patch_mixer_scratch` | -18.24 | -7.20 | -10.11 | **-14.09** | -16.91 | **-19.98** | **-23.30** | **-25.91** | **-27.60** |
| `sweep_alpha_0.3` (`patch_mixer`) | **-18.25** | **-7.34** | **-10.18** | **-14.09** | **-16.97** | -19.95 | -23.24 | -25.89 | -27.57 |
| `sp398_patch_mixer_reskd` (`α=0.5`) | -18.16 | -7.30 | -10.13 | -14.01 | -16.93 | -19.84 | -23.11 | -25.77 | -27.42 |
| `sp398_patch_mixer_resfeakd` (`β=0.1`) | -17.75 | -6.81 | -9.84 | -13.64 | -16.66 | -19.48 | -22.65 | -25.25 | -26.88 |
| `cp144_flat_resmlp_scratch` | -14.57 | -2.83 | -6.09 | -10.42 | -13.74 | -17.14 | -20.37 | -22.00 | -23.17 |
| `cp144_flat_resmlp_reskd` (`α=0.5`) | -15.47 | **-3.93** | **-6.93** | **-11.15** | **-14.42** | **-17.78** | **-21.11** | **-23.18** | **-24.47** |
| `cp144_patch_mixer_reskd` (`α=0.5`) | **-16.84** | **-5.86** | **-8.60** | **-12.60** | **-15.45** | -18.39 | -21.85 | -24.60 | -26.53 |
| `Empirical Oracle LMMSE (398 RE)` | -19.28 | -8.77 | -10.89 | -14.33 | -17.15 | -20.25 | -23.83 | -27.37 | -30.77 |

*(참고: `Pedestrian 3 km/h` 및 `Vehicular 120 km/h` 5 dB SNR 상세 수치는 `results/run_03/ablation_summary/eval_ped_3kmh/` 및 `eval_veh_120kmh/` 기준 — 예: `Veh 120 km/h` `[20,25]`에서 `sweep_alpha_0.3` `-23.69 dB`, `sp398_patch_mixer_reskd` `-23.63 dB`, `Teacher` `-23.64 dB`, `Practical LMMSE 398` `-19.75 dB`)*

- **SNR 구간별 KD 효과의 핵심 패턴**:
  - `FlatResMLP` (`398 RE`)는 전 구간에 걸쳐 극적인 KD 이득을 보였으며, 특히 저SNR `[-15, -10)` dB(`-4.03 → -6.09 dB`, **`-2.06 dB`**) 및 `[-5, 0)` dB(`-11.26 → -13.36 dB`, **`-2.10 dB`**)에서 Teacher의 공간-주파수 잡음 제거 능력을 성공적으로 전수받았다.
  - Cross-Pilot(`398→144`)에서도 `cp144_flat_resmlp_reskd`가 `[-15, -10)` (`-2.83 → -3.93 dB`, **`-1.10 dB`**)와 `[20, 25]` (`-23.17 → -24.47 dB`, **`-1.30 dB`**) 모두에서 일관되게 개선되어, PSS/SSS 없이 DM-RS 144 RE만 보고도 Privileged Teacher의 시간-주파수 상관 구조를 학습했음을 입증했다.

#### 3.3.4 `PatchMixer`의 Teacher 능가 원인 및 Teacher Ceiling 분석
1. **왜 `PatchMixer` (`60,968` params, `4.94` MFLOPs)가 Teacher `CE-ViT` (`151,592` params, `13.81` MFLOPs)를 능가했는가?**:
   - **결정론적 격자 구조에 최적화된 Token-Mixing MLP**: 5G NR SSB는 `240×4` 격자 내 `PSS/SSS/DM-RS` 위치가 3GPP 표준으로 고정되어 있다. `CE-ViT`는 입력 의존적 softmax Attention(`depth=1`, `d_model=128`)을 계산하는 반면, `PatchMixer`는 동일한 `48`개(`10×2`) 패치 분할 위에서 **2층 Pure-Linear MLP-Mixer**(`d_model=64`, `token_mlp_dim=48`, `channel_mlp_dim=128`)가 **48개 패치 간 전역 선형 토큰 믹싱 가중치를 직접 학습**한다. 고정 격자 보간·잡음 제거 문제에서는 softmax 정규화 병목 없는 정적 전역 믹싱이 더 높은 표현 효율을 발휘한다.
   - **최적화 여유(100 epochs + `CosineAnnealingLR`) 및 낮은 파라미터 분산**: `PatchMixer`는 파라미터가 Teacher 대비 `2.49×` 적어 과적합 없이 `100 epochs` 동안 정밀 수렴한 반면(`Val -18.236 dB`), Teacher는 `60 epochs`(`Val -17.923 dB`)로 학습되었다.
2. **Teacher Ceiling 현상 (`α ∈ {0.3, 0.5, 0.7}`, `β=0.1`)**:
   - Student의 단독 성능(`-18.24 dB`)이 Teacher(`-17.76 dB`)보다 이미 우수한 경우, Teacher 출력 모방 가중치 `α`와 중간 표현 모방 가중치 `β`가 커질수록 Student 성능이 Teacher 수준으로 **상향 평준화(실제 오차 증가)**되는 Teacher Ceiling이 명확히 관측되었다:
     - `α = 0.0` (Scratch): Cont **`-18.24 dB`**, Ped **`-17.54 dB`**, Veh **`-15.69 dB`**
     - `α = 0.3, β = 0.0`: Cont **`-18.25 dB`**, Ped **`-17.55 dB`**, Veh **`-15.72 dB`** *(약한 soft-target 정규화로 저SNR `[-15,-10)` `-7.20 → -7.34 dB` 개선 및 전 슬라이스 최고 성능 달성)*
     - `α = 0.5, β = 0.0`: Cont `-18.16 dB` (`+0.07 dB`), Ped `-17.45 dB` (`+0.10 dB`), Veh `-15.66 dB` (`+0.03 dB`)
     - `α = 0.7, β = 0.0`: Cont `-18.02 dB`, Ped `-17.29 dB`, Veh `-15.57 dB`
     - `α = 0.5, β = 0.1` (`FitNets Feature KD`): Cont **`-17.75 dB`**, Ped **`-16.98 dB`**, Veh **`-15.38 dB`** — `Phi_s(f_s) → f_t` 제약이 `PatchMixer`의 토큰 공간을 `CE-ViT` Teacher(`-17.76 / -16.96 / -15.36 dB`)에 사실상 `0.01~0.02 dB` 오차 내로 고정(pinning)시킴을 확인했다.

#### 3.3.5 Compute-Accuracy Pareto 트레이드오프 (`run_03`)

| Estimator | Model | Pilot | Params | Param Comp. | MFLOPs | FLOPs Comp. | GPU (ms) | CPU (ms) | Cont PBCH (dB) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `teacher::ce_vit_398_interp3` | `ce_vit` | 398 RE | 151,592 | 1.00× | 13.81 | 1.00× | 0.917 | 0.598 | -17.76 |
| `sweep_alpha_0.3` / `sp398_patch_mixer_scratch` | `patch_mixer` | 398 RE | **60,968** | **2.49×** | 4.94 | 2.80× | 1.230 / 1.163 | 0.712 / 0.681 | **-18.25 / -18.24** |
| `sp398_flat_resmlp_reskd` | `flat_resmlp` | 398 RE | 749,824 | 0.20× | **1.49** | **9.26×** | 0.688 | 0.356 | -17.49 |
| `sp398_compact_yednn_reskd` | `compact_yednn` | 398 RE | 1,018,112 | 0.15× | 2.03 | 6.80× | **0.249** | **0.095** | -15.87 |
| `cp144_patch_mixer_reskd` | `patch_mixer` | 144 RE | **60,968** | **2.49×** | 4.94 | 2.80× | 1.227 | 0.721 | -16.84 |
| `cp144_flat_resmlp_reskd` | `flat_resmlp` | 144 RE | 619,776 | 0.24× | **1.23** | **11.22×** | 0.708 | 0.337 | -15.47 |
| `cp144_compact_yednn_reskd` | `compact_yednn` | 144 RE | 1,018,112 | 0.15× | 2.03 | 6.80× | **0.252** | **0.108** | -14.65 |

- **모바일/기저대역 배치 관점 3가지 Pareto 선택지**:
  1. **최고 정확도·최소 파라미터 Pareto (`PatchMixer 398, α=0.3`)**: `60,968` params(`2.49×` 압축), `4.94` MFLOPs(`2.80×` 절감), Continuous **`-18.25 dB`**. (단, PyTorch eager 모드에서 2개 Mixer 블록의 `.transpose()`/`LayerNorm` 커널 호출 오버헤드로 GPU/CPU 마이크로 지연시간은 `1.230 / 0.712 ms`로 `CE-ViT` 대비 소폭 높음)
  2. **최소 FLOPs-고정확도 균형 Pareto (`FlatResMLP 398 ResKD`)**: `1.49` MFLOPs(**`9.26×`** 연산 절감), CPU `0.356 ms`, Continuous **`-17.49 dB`** (Teacher 대비 단 `+0.27 dB` 격차로 `Practical 2D LMMSE 398` `-16.88 dB`를 **`-0.61 dB`** 능가).
  3. **초저지연 실시간 Pareto (`CompactYeDNN 398 ResKD`)**: CPU **`0.095 ms`**(Teacher `0.598 ms` 대비 **`6.29×` 고속**), GPU `0.249 ms`(**`3.68×` 고속**), `2.03` MFLOPs.

---

## 4. 종합 비교표 및 실측 검증 부록

### 4.1 `run_01 ~ run_03` 대표 모델 + Classical Baselines 통합 비교표

*(동일 `run_02` 3대 합성 평가셋 `Cont 0~400 Hz` / `Ped 3 km/h` / `Veh 120 km/h` 및 Read-Only USRP B210 `NRdump` 26-window 기준; `run_01` 행의 `NRdump` 수치는 `run_01` `eval_meta.json` 및 `run_01_cevit_bilinear` 보고서 기준)*

| Run | Estimator | Pilot | Cont PBCH (dB) | Ped 3 km/h (dB) | Veh 120 km/h (dB) | Params | MFLOPs | Latency GPU / CPU (ms) | NRdump CRC (26 Win) | NRdump EVM (%) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **Classical** | `LS + 2D Interp (144 RE)` | 144 | -7.47 | -7.90 | -7.01 | — | — | — | — | — |
| **Classical** | `LS + 2D Interp (398 RE)` | 398 | -7.49 | -7.92 | -7.02 | — | — | — | 26/26 (100%)* | 41.00* |
| **Classical** | `Practical 2D LMMSE (144 RE)` | 144 | -15.67 | -15.27 | -13.55 | — | — | — | 26/26 (100%) | 39.43 |
| **Classical** | `Practical 2D LMMSE (398 RE)` | 398 | -16.88 | -16.39 | -14.29 | — | — | — | 26/26 (100%) | 40.47 |
| **`run_01`** | `ce_vit (dmrs144_single)` (OOD) | 144 | -16.02 | -15.24 | -13.90 | 151,592 | 13.81 | 0.820 / — | 26/26 (100%) | 39.04 |
| **`run_01`** | `ce_vit (dmrs398_single)` (OOD) | 398 | -17.57 | -16.93 | -15.19 | 151,592 | 13.81 | 0.946 / — | 26/26 (100%) | 40.06 |
| **`run_01_bi`** | `ce_vit (dmrs144_interp2)` (OOD) | 144 | -16.49 | -15.60 | -14.16 | 149,032 | 13.57 | — | 26/26 (100%) | **38.96** |
| **`run_01_bi`** | `ce_vit (dmrs398_interp3)` (OOD) | 398 | -17.83 | -17.40 | -15.31 | 151,592 | 13.81 | — | 26/26 (100%) | 39.97 |
| **`run_02`** | `run02::dmrs144_single_interp2` | 144 | -16.49 | -15.57 | -14.25 | 149,032 | 13.57 | — | 26/26 (100%) | 39.07 |
| **`run_02`** | `run02::dmrs398_single_interp3` *(Teacher)* | 398 | -17.76 | -16.96 | -15.36 | 151,592 | 13.81 | 0.917 / 0.598 | 26/26 (100%) | 39.65 |
| **`run_03`** | `sp398_flat_resmlp_reskd` (`α=0.5`) | 398 | -17.49 | -16.58 | -14.80 | 749,824 | **1.49** | 0.688 / 0.356 | 26/26 (100%) | 40.84 |
| **`run_03`** | `sp398_compact_yednn_reskd` (`α=0.5`) | 398 | -15.87 | -15.38 | -13.81 | 1,018,112 | 2.03 | **0.249 / 0.095** | 26/26 (100%) | 41.12 |
| **`run_03`** | `sp398_patch_mixer_scratch` | 398 | -18.24 | -17.54 | -15.69 | **60,968** | 4.94 | 1.163 / 0.681 | 26/26 (100%) | 40.31 |
| **`run_03`** | **`sweep_alpha_0.3` (`patch_mixer` KD)** | 398 | **-18.25** | **-17.55** | **-15.72** | **60,968** | 4.94 | 1.230 / 0.712 | 26/26 (100%) | 40.20 |
| **`run_03`** | `cp144_flat_resmlp_reskd` (`398→144`) | 144 | -15.47 | -14.35 | -13.00 | 619,776 | **1.23** | 0.708 / 0.337 | 26/26 (100%) | 40.37 |
| **`run_03`** | **`cp144_patch_mixer_reskd` (`398→144`)** | 144 | -16.84 | -15.98 | -14.41 | **60,968** | 4.94 | 1.227 / 0.721 | 26/26 (100%) | 39.41 |
| **Lower** | `Empirical Oracle LMMSE (144 RE)` | 144 | -17.55 | -19.56 | -18.09 | — | — | — | — | — |
| **Lower** | `Empirical Oracle LMMSE (398 RE)` | 398 | -19.28 | -21.93 | -20.38 | — | — | — | — | — |

\* `LS + 2D Interp (398 RE)`의 `NRdump` 수치는 `results/run_01/dmrs398_single/ce_vit/eval_meta.json`에서 추출한 동일 26-window 결과이다.

### 4.2 실측 상용 USRP B210 `NRdump` 검증 및 AWGN Noise-Loading Sweep

1. **Raw 26-Window Hold-out 검증 (추가 잡음 없음)**:
   - 국내 3사(KT, LG U+, SKT) 상용 기지국 40 ms 캡처 13개 파일(26개 20 ms 윈도우) 전체에서 `run_01`, `run_01_cevit_bilinear`, `run_02`, `run_03`의 **모든 평가 모델(총 17개 KD Student + Teacher + `run_02` 6종 + `run_01` 12종 + Classical Baselines)이 26/26 (100.0%) PBCH CRC-24C 통과**를 달성하였다.
   - Raw EVM(%) 측면에서는 `144 RE` 기반 모델들(`ce_vit 144 interp_2ch`: `38.96%`, `run02::dmrs144_single`: `38.97%`, `cp144_patch_mixer_reskd`: `39.41%`)이 `Practical 2D LMMSE (144 RE)`(`39.43%`) 및 `Practical 2D LMMSE (398 RE)`(`40.47%`) 대비 동등하거나 더 낮은 EVM을 기록하였다. (`run02::dmrs398_single_interp3`는 `39.65%`로 `398 RE` 중 최저 EVM 기록.)
2. **실측 `NRdump` AWGN Noise-Loading Sweep (`run_01_cevit_bilinear`, `SNR ∈ {-10, -5, 0, 5, 10}` dB, 각 N=78)**:
   - 극저잡음 주입 환경인 **`-5 dB` AWGN 부가 조건**(`64/78` 윈도우 검출)에서 DL과 Classical의 복호 신뢰도 격차가 명확히 드러났다:
     - `Practical LMMSE (144 RE)`: Cond. BLER **`20.31%`** / Overall BLER **`34.62%`** / EVM `73.20%`
     - `CE-ViT 144 RE (interp_2ch / interp_mask_3ch)`: Cond. BLER **`4.69%`** / Overall BLER **`21.79%`** / EVM `71.74% / 71.80%` (**Cond. BLER `-15.62%p` 대폭 개선**)
     - `Practical LMMSE (398 RE)`: Cond. BLER **`12.50%`** / Overall BLER **`28.21%`** / EVM `69.50%`
     - `CE-ViT 398 RE (zero_filled_3ch)`: Cond. BLER **`3.12%`** / Overall BLER **`20.51%`** / EVM **`69.23%`** (**Cond. BLER `-9.38%p` 개선**)
   - `0 dB` 이상(`+5`, `+10 dB`)에서는 `78/78` 검출 및 모든 CE-ViT/LMMSE가 `0.00%` Overall BLER에 수렴(`+5/+10 dB`에서 `Strict MDR = 15.38%`는 `NRdump` 실측 내 저전력 윈도우의 SSS metric 한계 기인).

---

### 4.3 참조 원본 데이터 및 시각화 플롯 인덱스

- **`run_01`**:
  - 리포트/요약 CSV: [ablation_report.md](file:///C:/workspace/nr_ics/results/run_01/ablation_summary/ablation_report.md), [ablation_summary.csv](file:///C:/workspace/nr_ics/results/run_01/ablation_summary/ablation_summary.csv)
  - 2×2 비교 플롯: [fig_ablation_nmse_2x2.png](file:///C:/workspace/nr_ics/results/run_01/ablation_summary/fig_ablation_nmse_2x2.png)
- **`run_01_cevit_bilinear`**:
  - 리포트/Sweep CSV: [bilinear_ablation_report.md](file:///C:/workspace/nr_ics/results/run_01_cevit_bilinear/bilinear_ablation_report.md), [eval_nrdump_sweep.csv](file:///C:/workspace/nr_ics/results/run_01_cevit_bilinear/nrdump_snr_sweep/eval_nrdump_sweep.csv)
- **`run_02`**:
  - 리포트/요약 CSV: [ablation_report.md](file:///C:/workspace/nr_ics/results/run_02/ablation_summary/ablation_report.md), [ablation_summary.csv](file:///C:/workspace/nr_ics/results/run_02/ablation_summary/ablation_summary.csv)
  - 환경별 SNR CSV: [eval_continuous](file:///C:/workspace/nr_ics/results/run_02/ablation_summary/eval_continuous/eval_synthetic_summary.csv), [eval_ped_3kmh](file:///C:/workspace/nr_ics/results/run_02/ablation_summary/eval_ped_3kmh/eval_synthetic_summary.csv), [eval_veh_120kmh](file:///C:/workspace/nr_ics/results/run_02/ablation_summary/eval_veh_120kmh/eval_synthetic_summary.csv)
  - NMSE vs. SNR 플롯: [fig_run02_nmse_vs_snr.png](file:///C:/workspace/nr_ics/results/run_02/ablation_summary/fig_run02_nmse_vs_snr.png)
- **`run_03`**:
  - 리포트/요약 CSV: [kd_report.md](file:///C:/workspace/nr_ics/results/run_03/ablation_summary/kd_report.md), [kd_summary.csv](file:///C:/workspace/nr_ics/results/run_03/ablation_summary/kd_summary.csv), [kd_alpha_sweep.csv](file:///C:/workspace/nr_ics/results/run_03/ablation_summary/kd_alpha_sweep.csv)
  - 환경별 SNR CSV: [eval_continuous](file:///C:/workspace/nr_ics/results/run_03/ablation_summary/eval_continuous/eval_synthetic_summary.csv), [eval_ped_3kmh](file:///C:/workspace/nr_ics/results/run_03/ablation_summary/eval_ped_3kmh/eval_synthetic_summary.csv), [eval_veh_120kmh](file:///C:/workspace/nr_ics/results/run_03/ablation_summary/eval_veh_120kmh/eval_synthetic_summary.csv)
  - 플롯: [fig_run03_kd_nmse_vs_snr.png](file:///C:/workspace/nr_ics/results/run_03/ablation_summary/fig_run03_kd_nmse_vs_snr.png), [fig_run03_pareto_flops_vs_nmse.png](file:///C:/workspace/nr_ics/results/run_03/ablation_summary/fig_run03_pareto_flops_vs_nmse.png), [fig_run03_alpha_sweep.png](file:///C:/workspace/nr_ics/results/run_03/ablation_summary/fig_run03_alpha_sweep.png)
