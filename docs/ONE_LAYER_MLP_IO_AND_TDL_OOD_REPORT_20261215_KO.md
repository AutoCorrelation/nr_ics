# 1-Layer MLP 입출력·정렬 비교 및 `TDL-BCD → TDL-AE` 일반화 실험 종합 보고서

> **작성일:** 2026-12-15  
> **관련 실행:** `run_15_one_layer_mlp_cdl` (44개 모델), `run_16_one_layer_mlp_tdl_bcd_ae` (22개 모델), 기준선 `run_11`·`run_13`·`run_14`·`bler_waterfall_144re`  
> **공통 기준:** 3GPP 3.5 GHz (`n78`) Time-Domain SSB (`N_FFT=1024`, `N_CP=72`, `fs=30.72 MHz`), `seed=42`, `AdamW(lr=1e-3, wd=1e-4)`, 300 epochs (`bs=256`), 576-RE PBCH+DM-RS MSE/NMSE

---

## 1. 실험 목적 및 핵심 질문

이전 `run_11`~`run_14` 실험을 통해 구조화된 경량 모델(`MLP-Mixer`, `SP-SepMixer v2`, `CE-ViT`)과 3은닉층 `ExplicitCropMLP`의 성능을 확인한 데 이어, 본 실험은 **가장 단순한 단일 은닉층/선형 구조(`1-Layer MLP`)만으로도 5G NR 초기접속 SSB 채널 추정 문제를 풀 수 있는지**와 **어떤 입력·정규화·위상 정렬·출력·파일럿 설계가 성능을 좌우하는지**를 엄밀히 분해·검증하기 위해 수행되었습니다.

### 검증하고자 한 6가지 핵심 질문
1. **비선형 은닉층 1개의 필요성 (`Linear` vs `MLP1`):** 은닉층·활성화가 전혀 없는 순수 단일 선형 변환(`0-hidden Linear`)과 1개 은닉층 비선형 MLP(`1-hidden MLP1: Linear -> ReLU -> Dropout(0.1) -> Linear`, `H=512`) 간 성능 격차는 얼마인가?
2. **파일럿 범위 확장 효과 (`144-RE` vs `398-RE`):** PBCH DM-RS(`144-RE`)만 쓸 때와, 셀 탐색 직후 이미 알고 있는 PSS+SSS 시퀀스를 결합한 **`398-RE (DM-RS+PSS+SSS)`** 를 쓸 때 단순 MLP/Linear 성능이 얼마나 올라가는가?
3. **입력 표현(Input Representation) 민감도:** 압축 파일럿 벡터(`flat_pilots`), `PCI mod 4` one-hot 추가(`flat_pilots_pci`), 1D 주파수 선형보간(`ls_interp`), 좌표+마스크 그리드(`zf_mask_grid`), Stage A 신호처리 특징(`x_sp`, `x_sp+z_sp`) 중 무엇이 밀집 1층 구조에 가장 유리한가?
4. **정규화 및 블라인드 위상 정렬(`none` vs `rms_only` vs `blind_align` vs `Stage A`):** 수신 게인 정규화와 블라인드 CFO/STO 위상 정렬(특히 저SNR에서의 게이팅 유무)이 1층 선형/비선형 모델에 어떤 영향을 미치는가?
5. **출력 좌표 정렬(`out_576` vs `out_243_crop` vs `out_240x4`):** 비-PBCH RE를 뺀 `576` 직접 출력, `243×4 → 3-(PCI mod 4)` 크롭 출력, `240×4` 전체 출력 간 차이가 있는가?
6. **미학습 채널 프로파일 일반화 (`TDL-BCD → TDL-AE`) vs `MLP-Mixer`:** 학습에 쓰지 않은 채널 프로파일(`TDL-A`, `TDL-E`)로 조기 종료/평가할 때, 밀집 `1-Layer MLP`가 구조화된 토큰·채널 믹싱 모델(`MLP-Mixer L=1, C=64`)을 따라갈 수 있는가?

---

## 2. 실험 설계 및 데이터셋 구성

### 2.1 데이터셋 및 물리 환경

| 항목 | Part A: `CDL-C/D` ([dataset_3gpp_3p5g.h5](file:///C:/workspace/nr_ics/results/dataset_3gpp_3p5g/dataset_3gpp_3p5g.h5)) | Part B: `TDL-BCD → TDL-AE` ([dataset_tdl_bcd_ae.h5](file:///C:/workspace/nr_ics/results/dataset_tdl_bcd_ae/dataset_tdl_bcd_ae.h5) + [id_test](file:///C:/workspace/nr_ics/results/dataset_tdl_bcd_ae/dataset_tdl_bcd_id_test.h5)) |
| :--- | :--- | :--- |
| **채널 생성기** | `SionnaTDSSBChannelGenerator` (`CDL-C`, `CDL-D`) | `SionnaTDSSBChannelGenerator` (`sionna.phy.channel.tr38901.TDL`, `seed=42`) |
| **Train 분할** | `16,000` (`CDL-C` 8,000 + `CDL-D` 8,000) | **`15,000` (`TDL-B` 5,000 + `TDL-C` 5,000 + `TDL-D` 5,000)** |
| **Validation 분할** | `2,000` (`CDL-C` 1,000 + `CDL-D` 1,000) | **`2,000` (`TDL-A` 1,000 + `TDL-E` 1,000)** *(OOD 조기 종료용)* |
| **Test 분할** | `2,000` (`CDL-C` 1,000 + `CDL-D` 1,000) | **`Test_OOD`: `2,000` (`TDL-A/E`)** + **`Test_ID`: `1,500` (`TDL-B/C/D`)** |
| **RF/시간영역 손상** | CP-overflow ISI, CFO-ICI (`±515 Hz`), STO (`±8` samples) | 동일 물리 설정 (`DS 50..400 ns`, `0..150 km/h`, `SNR -15..10 dB`) |
| **누수 검증 (`leakage`)** | `realization_id` 교집합 0 (`PASS`) | `realization_id` 교집합 0 (`PASS`), DM-RS 상관도 `0.961~0.966` |

### 2.2 정답 채널 정의 및 입출력·역위상 손실 파이프라인

데이터셋의 원천 정답 `h_true` (`[240, 4]`)는 순수 전파 채널이 아닌 **수신 FFT 출력 기준 유효 채널**로 정의되어 있습니다 ([td_channel.py](file:///C:/workspace/nr_ics/src/data/td_channel.py#L717-L854)):
$$H_{\text{true}} = \text{DTFT}(h_{\text{time}}) \times \text{CFO}_{\text{sym}} \times \text{STO}_{\text{tot}}$$

```mermaid
flowchart LR
    RX["rx_grid (240x4)"] --> LS["compute_ls_pilots (144 or 398 RE)"]
    LS --> NORM{"norm_mode: none / rms_only / blind_align"}
    NORM --> IN["Input Vector x (288..2884)"]
    IN --> ARCH{"Arch: linear (0-hidden) or mlp1 (H=512, ReLU, drop=0.1)"}
    ARCH --> HEAD{"Output Head: out_576 / out_243_crop / out_240x4"}
    HEAD --> PBCH["pred_576 (B, 2, 576, 1)"]
    PBCH -->|"if blind_align / Stage A"| INV["apply_sp_inverse_phase_torch"]
    PBCH -->|"if none / rms_only"| LOSS["F.mse_loss vs y_576"]
    INV --> LOSS
```

- **`norm=none`**: 입력·정답 모두 정규화 없이 원본 `h_true_576`에 대해 576-RE MSE 학습.
- **`norm=rms_only`**: 파일럿 RMS 크기 `scale`로 입력과 정답 `h_true_576 / scale`을 함께 나누어 학습하고 추론 시 `scale` 복원.
- **`norm=blind_align` / `Stage A`**: 입력 위상을 블라인드 역회전한 뒤, 네트워크 출력 `pred_576` 쪽에 `apply_sp_inverse_phase_torch`를 적용해 원래 위상 프레임으로 복원한 후 `h_true_576 / scale`과 MSE 계산 (따라서 저SNR 위상 추정 오차가 정답 타겟을 오염시키지 않음).
- **통일 손실 함수**: `out_576` (`1152`), `out_243_crop` (`1944 → 3-(PCI%4)` 크롭), `out_240x4` (`1920`) 모두 최종적으로 canonical PBCH+DM-RS `576-RE`에 대해서만 MSE를 계산했습니다 ([simple_one_layer_mlp.py](file:///C:/workspace/nr_ics/src/models/simple_one_layer_mlp.py), [run_one_layer_mlp_benchmark.py](file:///C:/workspace/nr_ics/scripts/run_one_layer_mlp_benchmark.py)).

### 2.3 기준선 정책 (`LS + 1D Interp` & `Ideal LMMSE`)
- **NMSE 비교에서는 `Perfect CSI`를 제외**하고 (BLER 비교 전용), 공정한 고전 기준선으로 **`LS + 1D Freq Interp`** (`144-RE` / `398-RE`)과 각 프로파일의 실제 시간·주파수 자기상관 행렬 $\mathbf{R}_{HH}$·정확한 잡음 전력 $N_0$·동기 위상을 아는 선형 이론 하한선인 **`Ideal LMMSE (True R_HH, N_0)`** 을 사용했습니다.

---

## 3. Part A (`CDL-C/D`, `run_15`) 비교 실험 결과 (`N = 2,000`)

상세 파일: [benchmark_report.md](file:///C:/workspace/nr_ics/results/run_15_one_layer_mlp_cdl/benchmark_report.md), [test_split_summary.csv](file:///C:/workspace/nr_ics/results/run_15_one_layer_mlp_cdl/test_split_summary.csv)  
시각화: [plot_cdl_io_norm_matrix.png](file:///C:/workspace/nr_ics/results/run_15_one_layer_mlp_cdl/plot_cdl_io_norm_matrix.png), [plot_cdl_snr_curves.png](file:///C:/workspace/nr_ics/results/run_15_one_layer_mlp_cdl/plot_cdl_snr_curves.png), [plot_144_vs_398_and_outputs.png](file:///C:/workspace/nr_ics/results/run_15_one_layer_mlp_cdl/plot_144_vs_398_and_outputs.png)

### 3.1 주요 모델·기준선 종합 순위

| 구분 / 모델 | Pilot | Params | Total MFLOPs | GPU ms/SSB | Mean NMSE-576 | `[-15,-10)` | `[5,10]` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Ideal LMMSE (True R_HH, N_0)` | `398-RE` | 0 | 87.170 | N/A | **-16.517 dB** | -10.41 dB | -23.01 dB |
| `Ideal LMMSE (True R_HH, N_0)` | `144-RE` | 0 | 4.816 | N/A | **-14.543 dB** | -8.11 dB | -21.27 dB |
| `CE-ViT (Token, L=1, non-blind)` `[run_11]` | `144-RE` | 146,264 | 14.430 | 1.125 | -12.928 dB | -5.73 dB | -19.68 dB |
| **`MLP-Mixer (L=1, C=64, ls_interp, rms_only)`** `[run_11]` | `144-RE` | 49,096 | 5.017 | 0.723 | **-12.511 dB** | -5.33 dB | -18.95 dB |
| `ExplicitCropMLP (288→1944, drop=0.1)` `[run_14]` | `144-RE` | 535,094 | 1.065 | 0.611 | -12.115 dB | **-5.78 dB** | -17.36 dB |
| `SP-SepMixer v2-L2 (d=40)` `[run_13]` | `144-RE` | 29,060 | 2.049 | 2.834 | -12.113 dB | -4.13 dB | **-20.08 dB** |
| **`398RE \| flat_pilots \| rms_only \| Linear \| out_576`** | `398-RE` | 918,144 | 1.839 | **0.063** | **-12.070 dB** | -3.91 dB | **-18.99 dB** |
| `398RE \| flat_pilots_pci \| none \| MLP1 \| out_576` | `398-RE` | 1,001,088 | 2.001 | 0.153 | -11.980 dB | -3.72 dB | -18.18 dB |
| `398RE \| ls_interp \| rms_only \| Linear \| out_576` | `398-RE` | 2,212,992 | 4.431 | 0.063 | -11.974 dB | -3.65 dB | -19.11 dB |
| `398RE \| ls_interp \| rms_only \| MLP1 \| out_576` | `398-RE` | 1,574,528 | 3.153 | 0.151 | -11.971 dB | -4.47 dB | -18.34 dB |
| `398RE \| flat_pilots \| rms_only \| MLP1 \| out_576` | `398-RE` | 999,040 | 2.000 | 0.158 | -11.844 dB | -4.07 dB | -18.60 dB |
| **`144RE \| flat_pilots_pci \| rms_only \| MLP1 \| out_576`** | `144-RE` | 740,992 | 1.480 | 0.158 | **-11.404 dB** | -4.07 dB | -17.86 dB |
| `144RE \| flat_pilots \| rms_only \| MLP1 \| out_576` | `144-RE` | 738,944 | 1.476 | 0.184 | -11.284 dB | -3.77 dB | -17.90 dB |
| `144RE \| ls_interp \| rms_only \| MLP1 \| out_576` | `144-RE` | 1,181,312 | 2.364 | 0.160 | -11.195 dB | -3.76 dB | -17.62 dB |
| `144RE \| zf_mask_grid \| rms_only \| MLP1 \| out_576` | `144-RE` | 2,066,048 | 4.130 | 0.154 | -10.897 dB | — | — |
| `144RE \| stage_a_xsp_zsp \| gated \| MLP1 \| out_576` | `144-RE` | 2,068,096 | 4.182 | 0.153 | -10.755 dB | -2.93 dB | -18.39 dB |
| `144RE \| flat_pilots_pci \| none \| MLP1 \| out_576` | `144-RE` | 740,992 | 1.480 | 0.226 | -10.579 dB | — | — |
| `144RE \| flat_pilots \| none \| MLP1 \| out_243_crop` | `144-RE` | 1,145,240 | 2.286 | 0.553 | -10.491 dB | -2.83 dB | -16.80 dB |
| `144RE \| flat_pilots \| none \| MLP1 \| out_576` | `144-RE` | 738,944 | 1.475 | 0.160 | -10.409 dB | -2.80 dB | -16.58 dB |
| `144RE \| flat_pilots \| none \| MLP1 \| out_240x4` | `144-RE` | 1,132,928 | 2.262 | 0.233 | -10.395 dB | — | — |
| `144RE \| flat_pilots \| rms_only \| Linear \| out_576` | `144-RE` | 332,928 | 0.665 | 0.065 | -10.313 dB | -2.17 dB | -17.30 dB |
| `144RE \| flat_pilots \| blind_align (ungated) \| MLP1` | `144-RE` | 738,944 | 1.482 | 0.187 | -9.273 dB | **+0.59 dB** | -18.58 dB |
| `LS + 1D Freq Interp` (`398-RE` / `144-RE`) | `398` / `144` | 0 | 0.005 / 0.003 | N/A | +1.175 / +1.183 dB | +11.04 dB | -8.94 dB |

### 3.2 CDL-C/D 축별 핵심 발견

1. **`144-RE` 한계 vs `398-RE` 급상승:**
   - `144-RE`에서는 최고 1-Layer MLP(`flat_pilots_pci rms_only MLP1`, `-11.404 dB`)조차 `MLP-Mixer`(`-12.511 dB`)에 **`1.11 dB`**, 3층 `ExplicitCropMLP`(`-12.115 dB`)에 **`0.71 dB`**, `Ideal LMMSE`(`-14.543 dB`)에 **`3.14 dB`** 뒤졌습니다.
   - 반면 PSS+SSS를 추가한 **`398-RE`** 에서는 은닉층·활성화가 전혀 없는 **`Linear` 1층만으로도 `-12.070 dB`** 에 도달해 모든 `144-RE` 1-layer MLP를 앞질렀고(`0.063 ms/SSB`, `1.84 MFLOPs`), 3층 `ExplicitCropMLP`와 사실상 동등해졌습니다. (단, `398-RE Ideal LMMSE` `-16.517 dB` 대비는 여전히 `4.45 dB` 격차.)
2. **`0-hidden Linear` vs `1-hidden MLP1`:**
   - `144-RE` (`flat_pilots`, `rms_only`)에서는 `MLP1` (`-11.284 dB`)이 `Linear` (`-10.313 dB`)을 **`-0.971 dB`** 개선해 비선형 SNR 수축 및 주파수 상관 학습이 유효했습니다.
   - `398-RE`에서는 `rms_only` 조건에서 `Linear` (`-12.070 dB`)이 `MLP1` (`-11.844 dB`)과 비슷하거나 고SNR(`-18.99` vs `-18.60 dB`)에서 근소하게 앞섰는데, 이는 밀집 `MLP1 (H=512)`가 ep 42 이후 조기 과적합했기 때문입니다(반면 `none` 조건에서는 `MLP1` `-11.869 dB` > `Linear` `-11.209 dB`).
3. **입력 표현 비교 (밀집 FC에는 압축 파일럿 벡터가 1등):**
   - `144-RE rms_only MLP1` 기준: **`flat_pilots_pci` (`-11.404 dB`) > `flat_pilots` (`-11.284 dB`) > `ls_interp` (`-11.195 dB`) > `zf_mask_grid` (`-10.897 dB`)**.
   - 1D 보간이나 sparse 2880차원 그리드보다 **원시 파일럿 벡터 + 4차원 `PCI mod 4` one-hot**이 불필요한 차원·보간 잡음 없이 가장 깔끔하게 학습되었습니다. (`Linear`에서는 `flat_pilots_pci`가 단순 bias 이동만 되어 `flat_pilots`와 `-9.36 dB`로 동일, `MLP1`에서만 `-0.12 ~ -0.17 dB` 이득 발생.)
4. **정규화·위상 정렬 비교 (`rms_only` 승, 비게이팅 `blind_align` 저SNR 붕괴):**
   - **`rms_only`** 가 전 구간 평균 최고였습니다 (`144-RE MLP1`: `-11.284` vs `none` `-10.409 dB`).
   - **게이팅 없는 `blind_align`** 은 고SNR(`[5,10] dB` `-18.58 dB`)에서는 유효했지만, **`[-15,-10) dB`에서 추정한 위상 기울기 오차로 `+0.59 dB`까지 붕괴**해 평균 `-9.273 dB`로 최하위가 되었습니다.
   - 반면 **신뢰도 게이팅(`alpha_conf`)이 포함된 Stage A `x_sp+z_sp`** 는 저SNR 붕괴를 막고(`-2.93 dB`) 고SNR 이득(`-18.39 dB`)을 지켜 `-10.755 dB`를 기록했습니다.
5. **출력 형태 비교 (`out_576` vs `out_243_crop` vs `out_240x4`):**
   - `144-RE flat_pilots (none, MLP1)`에서 `out_243_crop` (`-10.491 dB`) > `out_576` (`-10.409 dB`) ≈ `out_240x4` (`-10.395 dB`)로 `PCI` 쉬프트 크롭 효과가 소폭(`-0.08 dB`) 관찰되었으나, 입력에 `PCI mod 4` one-hot을 주면 `out_576`(`-10.579 dB`)만으로 크롭을 상회했고 `398-RE`에서는 세 출력이 `-11.867 ~ -11.879 dB`로 사실상 같았습니다.

---

## 4. Part B (`TDL-BCD → TDL-AE`, `run_16`) OOD 일반화 및 `MLP-Mixer` 대조

상세 파일: [benchmark_report.md](file:///C:/workspace/nr_ics/results/run_16_one_layer_mlp_tdl_bcd_ae/benchmark_report.md), [test_split_summary.csv](file:///C:/workspace/nr_ics/results/run_16_one_layer_mlp_tdl_bcd_ae/test_split_summary.csv), [test_id_split_summary.csv](file:///C:/workspace/nr_ics/results/run_16_one_layer_mlp_tdl_bcd_ae/test_id_split_summary.csv)  
시각화: [plot_tdl_ood_vs_mlpmixer.png](file:///C:/workspace/nr_ics/results/run_16_one_layer_mlp_tdl_bcd_ae/plot_tdl_ood_vs_mlpmixer.png), [plot_tdl_id_vs_ood_gap.png](file:///C:/workspace/nr_ics/results/run_16_one_layer_mlp_tdl_bcd_ae/plot_tdl_id_vs_ood_gap.png)

### 4.1 `TDL-A/E (OOD Test)` vs `TDL-B/C/D (ID Test)` 전체 비교

| 모델 | Pilot | Params | MFLOPs | OOD (`TDL-A/E`) | ID (`TDL-B/C/D`) | `OOD - ID` | `TDL-A` / `TDL-E` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `Ideal LMMSE (True R_HH, N_0)` | `398-RE` | 0 | 87.17 | **-13.782 dB** | -13.798 dB | +0.016 dB | -12.48 / -15.09 |
| `Ideal LMMSE (True R_HH, N_0)` | `144-RE` | 0 | 4.82 | **-11.997 dB** | -11.962 dB | -0.035 dB | -10.65 / -13.34 |
| **`MLP-Mixer (L=1, C=64, 398RE, rms_only)`** | `398-RE` | **57,320** | 8.36 | **-11.463 dB** | -11.491 dB | +0.028 dB | **-10.74 / -12.18** |
| **`MLP-Mixer (L=1, C=64, 144RE, rms_only)`** | `144-RE` | **49,096** | 5.02 | **-9.972 dB** | -10.001 dB | +0.029 dB | **-9.23 / -10.71** |
| `398RE \| ls_interp \| rms_only \| MLP1` | `398-RE` | 1,574,528 | 3.15 | -9.662 dB | -9.727 dB | +0.065 dB | -9.21 / -10.12 |
| `398RE \| flat_pilots \| none \| MLP1 \| 243crop` | `398-RE` | 1,405,336 | 2.81 | -9.609 dB | -9.645 dB | +0.036 dB | -9.00 / -10.22 |
| `398RE \| flat_pilots \| none \| MLP1 \| out_576` | `398-RE` | 999,040 | 2.00 | -9.604 dB | -9.649 dB | +0.045 dB | — |
| `398RE \| flat_pilots \| rms_only \| MLP1` | `398-RE` | 999,040 | 2.00 | -9.580 dB | -9.593 dB | +0.013 dB | -9.08 / -10.08 |
| `144RE \| flat_pilots \| rms_only \| MLP1` | `144-RE` | 738,944 | 1.48 | -8.889 dB | -8.909 dB | +0.020 dB | -8.20 / -9.58 |
| `144RE \| ls_interp \| rms_only \| MLP1` | `144-RE` | 1,181,312 | 2.36 | -8.784 dB | -8.805 dB | +0.021 dB | -8.14 / -9.43 |
| `144RE \| stage_a_xsp \| gated \| MLP1` | `144-RE` | 2,066,048 | 4.18 | -8.642 dB | -8.644 dB | +0.002 dB | -8.05 / -9.23 |
| `144RE \| flat_pilots \| rms_only \| Linear` | `144-RE` | 332,928 | 0.67 | -8.624 dB | -8.682 dB | +0.058 dB | -8.05 / -9.20 |
| `MLP-Mixer (L=1, C=64, 144RE, blind_align)` | `144-RE` | 49,096 | 5.02 | -8.497 dB | -8.500 dB | +0.003 dB | -7.92 / -9.08 |
| `398RE \| flat_pilots \| blind_align \| Linear` | `398-RE` | 918,144 | 1.85 | -8.319 dB | -8.409 dB | +0.090 dB | — |
| `144RE \| flat_pilots \| none \| MLP1 \| 243crop` | `144-RE` | 1,145,240 | 2.29 | -8.307 dB | -8.364 dB | +0.057 dB | -7.56 / -9.06 |
| `LS + 1D Freq Interp` (`398` / `144`) | `398` / `144` | 0 | 0.005 / 0.003 | +1.454 / +1.462 dB | +1.127 / +1.136 dB | +0.326 dB | +1.62 / +1.30 (`144`) |

### 4.2 TDL 일반화 핵심 인사이트
- **`MLP-Mixer`의 압도적 우위:**
  - `398-RE`: **`MLP-Mixer`** (`-11.463 dB`, 57.3K params) vs 최고 1-Layer MLP (`-9.662 dB`, 1.57M params) → **파라미터 1/27로 `-1.801 dB` 압승** (`Ideal LMMSE` 대비 2.32 dB 격차).
  - `144-RE`: **`MLP-Mixer`** (`-9.972 dB`, 49.1K params) vs 최고 1-Layer MLP (`-8.889 dB`, 739K params) → **파라미터 1/15로 `-1.083 dB` 압승** (`144-RE MLP-Mixer`가 `398-RE` 1-Layer MLP 최고 모델보다도 `-0.31 dB` 우수).
- **ID vs OOD 프로파일 전이:** 모든 모델의 `OOD - ID` 평균 갭이 `0.00 ~ +0.09 dB`로 매우 작아, 프로파일 차이로 모델이 무너지지 않았습니다 (`TDL-A` NLOS가 `TDL-E` LOS보다 ~1.5 dB 더 어렵지만 평균적으로 `TDL-B/C/D`와 유사). 단, **`TDL-BCD`처럼 다중 프로파일이 섞인 복잡한 채널에서는 1-Layer 밀집 MLP의 표현력 한계**가 `CDL-C/D` 때보다 더 뚜렷하게 드러납니다.

---

## 5. 학습 곡선(`Train vs Val`) 수렴·과적합 전수 분석

플롯: [CDL 학습 곡선](file:///C:/workspace/nr_ics/results/run_15_one_layer_mlp_cdl/plot_training_curves_representative.png), [TDL 학습 곡선](file:///C:/workspace/nr_ics/results/run_16_one_layer_mlp_tdl_bcd_ae/plot_training_curves_representative.png)

전체 `run_15`(+참조 5종=49개)와 `run_16`(22개)의 `history.csv`를 분석하면 모델의 일반화 거동이 정확히 **3가지 패턴**으로 구분됩니다.

| 패턴 구분 | 해당 모델군 | `best_ep` | `ep300` 반등 | `va300 / tr300` | 물리적 원인 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **① Train ≈ Val 일치형** | `MLP-Mixer`, `CE-ViT`, `SP-SepMixer v2`, **모든 `0-hidden Linear`** | 210~300 | **+0.00 dB** | **1.01x ~ 1.42x** | 토큰 가중치 공유(저파라미터) 또는 선형 행렬 제약으로 개별 노이즈 암기 불가 |
| **② 조기 정점 후 반등형** | `rms_only` / `Stage A` / `blind_align` 적용 **`MLP1 (H=512)`**, `drop=0.0 ExplicitCropMLP` (`31.74x`) | **13 ~ 43** *(398 align 일부 70~145)* | **+0.18 ~ +1.05 dB** | **1.96x ~ 5.87x** | 초반 20 ep 만에 정규화 스케일 매핑을 마친 뒤 `740K~2M` 비선형 용량으로 훈련 노이즈 과적합 (`early stopping` 필수) |
| **③ Train 독주·Val 평탄형** | `norm=none` **`MLP1 (H=512)`**, `ExplicitCropMLP drop=0.1` (`2.83x`) | 275 ~ 300 *(zf_mask 38)* | **+0.00 dB** | **2.83x ~ 10.37x** | 비정규화 저SNR 큰 진폭 변동이 암묵적 규제처럼 작용해 Val 반등은 억제되나 Train만 개별 샘플을 암기 |

---

## 6. 설계 타당성 검증 & 최종 모델 선택 권고 (`Gemini Decisions API`)

Google AI Studio **`gemini-decision-1`** (output token=0, 보정 확률 기반 판정)을 통해 최적 모델 선택([optimal_model_choice_result.json](file:///C:/Users/i2coinslab/.gemini/antigravity-cli/brain/3c73facf-797c-48a6-8eff-ffbc626a5a34/scratch/decisions/optimal_model_choice_result.json)) 및 실험 설계 타당성([cfo_sto_and_ood_judgment_result.json](file:///C:/Users/i2coinslab/.gemini/antigravity-cli/brain/3c73facf-797c-48a6-8eff-ffbc626a5a34/scratch/decisions/cfo_sto_and_ood_judgment_result.json))을 평가했습니다.

### 6.1 모델 선택 결론
1. **전 영역 종합 최적 Blind 모델 — `MLP-Mixer (L=1, C=64, ls_interp, rms_only, 144-RE)` (`78.6%` / `144-RE` 한정 `91.7%`):**
   - `49,096` 파라미터로 `CDL` `-12.511 dB`(Blind 1위), `CDL PBCH BLER [-9,-7)` `35.2%`(Blind 1위), `TDL-OOD` `-9.972 dB`(144-RE 1위), `Train/Val` 비율 `1.02x~1.04x`로 정확도·일반화·과적합 억제·경량성 모두 1위입니다.
   - **1-Layer MLP 단독으로는 `MLP-Mixer`를 대체할 수 없음 (`96.4%` 확률로 불충분 판정)**.
2. **초경량 단순 GEMM·CPU AVX2 배포 대안 (`~1~2 MFLOPs`, IFFT/Mixer 불필요 시):**
   - `144-RE` 저SNR·BLER 중심이면 **`ExplicitCropMLP (drop=0.1)`** (`1.07 MFLOPs`, CDL `-12.115 dB`, `51.3%`)가 1순위, **`398-RE` 허용 및 단일 행렬곱(`0.063 ms`) 우선**이면 **`398RE flat_pilots rms_only Linear`** (`-12.070 dB`, `1.84 MFLOPs`, `30.6%`)이 가장 실용적입니다.
   - 1-Layer/Linear 채택 시 전처리 최선은 **`flat_pilots (+ PCI mod 4) + rms_only`** (`57.4%`)이며, 비게이팅 `blind_align`은 배제(`1.2%`)합니다.
3. **차기 최우선 검증 과제 — `398-RE` 채택(`96.6%`) 및 `398-RE MLP-Mixer` CDL+BLER 평가(`92.6%`):**
   - `TDL-OOD`에서 `398RE MLP-Mixer` (`57.3K` params)가 `-11.463 dB`로 `144RE MLP-Mixer` 대비 **`-1.491 dB`** 개선되었으므로, 동일 모델의 **`CDL-C/D` NMSE 및 `PBCH Polar SCL BLER Waterfall` 평가**가 다음 최우선 스텝입니다.

### 6.2 CFO·STO 추가 및 OOD Split 설계 판단
- **CFO·STO 추가 타당성 (`94.6%`, 상위 2등급 합 `95.1%`):** 실제 USRP B210 필드 데이터([nrdump_rf_summary.json](file:///C:/workspace/nr_ics/results/nrdump_analysis/nrdump_rf_summary.json#L52-L105))의 잔류 CFO(`-1,227~+827 Hz`)와 STO(`-3.81~+5.53 samples`)에 대응되므로 현실적 **Conditional PBCH BLER** 평가에 필수적입니다. 단, **표준 `PSS/SSS MDR`·`False Alarm`은 DM-RS CE 이전 단계(셀 탐색)에서 지배**되므로(`96.3%`), 표준 MDR/FA/Overall BLER까지 보고하려면 향후 [`summarize_bler_mdr`](file:///C:/workspace/nr_ics/src/eval/metrics.py#L217-L234) 기반 **End-to-End PSS/SSS 획득 + 잡음-only False Alarm 시뮬레이션** 추가가 필요합니다(`97.2%`).
- **`TDL-BCD → TDL-AE` OOD 설계 타당성 (`94.5%` / `82.8%`):** 아키텍처 일반화 벤치마크로는 매우 유효하나(`73.8%`), 최종 실전 배포 모델은 `TDL-A..E + CDL-A..E` 전 프로파일을 학습 풀에 포함해야 하며(`94.5%`), 엄밀한 논문용 OOD 프로토콜에서는 Early-Stopping `Validation`을 학습 도메인(`TDL-B/C/D`)에서 뽑고 `TDL-A/E`는 순수 `Test_OOD`로만 남겨두는 것이 정석입니다(`82.8%`).

---

## 7. 구현·검증 산출물 목록

- **코드 및 설정:**
  - [pilots.py](file:///C:/workspace/nr_ics/src/features/pilots.py) (`build_one_layer_input_features`, `compute_one_layer_preproc_flops`)
  - [simple_one_layer_mlp.py](file:///C:/workspace/nr_ics/src/models/simple_one_layer_mlp.py) & [factory.py](file:///C:/workspace/nr_ics/src/models/factory.py)
  - [data_tdl_bcd_ae.json](file:///C:/workspace/nr_ics/configs/data_tdl_bcd_ae.json) & [generate_dataset_tdl_bcd_ae.py](file:///C:/workspace/nr_ics/scripts/generate_dataset_tdl_bcd_ae.py)
  - [benchmark_one_layer_mlp.json](file:///C:/workspace/nr_ics/configs/benchmark_one_layer_mlp.json) & [run_one_layer_mlp_benchmark.py](file:///C:/workspace/nr_ics/scripts/run_one_layer_mlp_benchmark.py)
  - [test_one_layer_mlp_benchmark.py](file:///C:/workspace/nr_ics/tests/test_one_layer_mlp_benchmark.py)
- **검증 상태 (`seed=42`, `NRdump/`·`archive/` 무변경):**
  - 전체 7개 단위·회귀 테스트 스위트 **`100 passed in 34.26s`** (`pytest`)
  - `run_15` (`CDL-C/D` 44개 모델) & `run_16` (`TDL-BCD→AE` 22개 모델) 전수 300-epoch 실행 완료 및 sanity check 통과
