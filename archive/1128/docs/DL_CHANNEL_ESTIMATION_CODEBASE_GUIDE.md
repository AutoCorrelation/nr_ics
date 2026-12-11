# Dump-Aware 5G NR SSB 딥러닝 채널 추정기 코드베이스 안내서

본 문서는 [OFDM 채널 추정(Channel Estimation) 딥러닝 Baseline 모델 비교 및 구현 가이드](OFDM%20%EC%B1%84%EB%84%90%20%EC%B6%94%EC%A0%95%28Channel%20Estimation%29%20%EB%94%A5%EB%9F%AC%EB%8B%9D%20Baseline%20%EB%AA%A8%EB%8D%B8%20%EB%B9%84%EA%B5%90%20%EB%B0%8F%20%EA%B5%AC%ED%98%84%20%EA%B0%80%EC%9D%B4%EB%93%9C.md)를 바탕으로 구축된 **Dump-Aware 5G NR 초기 접속(SSB/PBCH) 경량 딥러닝 채널 추정 파이프라인**의 전체 구조, 모듈 간 데이터 계약, 핵심 알고리즘 및 실행 방법을 안내합니다.

---

## 1. 저장소 내 위치 및 격리 원칙

기존 저장소의 MATLAB 시뮬레이터([matlab/+nrssb/](../matlab/+nrssb/)), 단위 테스트([tests/matlab/](../tests/matlab/)), 양자화 실험([experiments/threshold_quantized_iq/](../experiments/threshold_quantized_iq/)), 실측 RF 덤프([NRdump/](../NRdump/))는 **전혀 수정하지 않고**, 모든 신규 구현과 산출물을 아래 두 트리에 독립 격리했습니다.

| 구분 | 경로 | 역할 |
| :--- | :--- | :--- |
| **실험 코드/테스트** | [experiments/dl_channel_estimation/](../experiments/dl_channel_estimation/) | MATLAB 데이터 생성·복호 평가, PyTorch 모델·학습·추론·시각화, pytest 단위 테스트 |
| **실행 산출물** | [results/dl_channel_estimation/run_01/](../results/dl_channel_estimation/run_01/) | 프로파일, HDF5 데이터셋, 학습 체크포인트(`.pt`), 평가 CSV, 그래프(`figures/`), 보고서 |
| **진입점 안내** | [experiments/dl_channel_estimation/README.md](../experiments/dl_channel_estimation/README.md) | 간략한 디렉터리 요약 및 재현 명령어 |

---

## 2. 전체 파이프라인 아키텍처 및 데이터 계약

전체 파이프라인은 **MATLAB R2026a (5G Toolbox)**가 3GPP 물리계층 채널·파형 생성 및 PBCH/BCH 표준 복호를 담당하고, **Python PyTorch (`.venv`, CUDA RTX 3060)**가 경량 딥러닝 모델의 GPU 학습·추론·복잡도 측정·리포팅을 담당하는 하이브리드 구조입니다. 오케스트레이션은 [run_pipeline.py](../experiments/dl_channel_estimation/python/dlce/run_pipeline.py)가 수행합니다.

```mermaid
flowchart LR
    subgraph S1["Stage 1: MATLAB 데이터 생성 & 프로파일링"]
        direction TB
        NR["NRdump/ 5개 폴더<br/>(26개 20ms 윈도우)"] --> P["profile_real_dumps.m"]
        P --> DP["dump_profile.json / .csv<br/>real_dump_raw_dataset.h5"]
        P --> RS["build_real_dump_snr_dataset.m<br/>(AWGN Noise-Loading)"]
        RS --> SW["real_dump_noise_sweep.h5<br/>(1,206 trials)"]
        CH["3GPP TDL/CDL 채널"] --> TR["build_training_channels.m"]
        TR --> TRH["train_channels_aware.h5 (27k)<br/>train_channels_unaware.h5 (27k)"]
        CH --> OT["build_offline_test_dataset.m"]
        OT --> OTH["offline_test_dataset.h5<br/>(8,800 trials)"]
    end

    subgraph S2["Stage 2 & 3: Python PyTorch 학습 & 추론 (GPU)"]
        direction TB
        TRH --> AUG["dataset.py Augmenter<br/>+ preprocessing.py"]
        DP -.->|RMSH.max| AUG
        AUG --> TRN["train.py (60 epochs)<br/>ReEsNet / YeDNN / LightDnCNN<br/>+ ReEsNet_Unaware"]
        TRN --> CK["models/*.pt"]
        CK --> INF["infer.py (batch GPU)"]
        OTH --> INF
        DP --> INF
        SW --> INF
        INF --> PR["*_dl_preds.h5<br/>(예측 채널 H_hat)"]
    end

    subgraph S3["Stage 4 & 5: MATLAB 5G Toolbox 복호 & 리포트"]
        direction TB
        PR --> EV["evaluate_estimators_matlab.m<br/>(고전 4종 + Perfect CSI + DL 4종)"]
        EV --> CSV["eval_offline.csv<br/>eval_real_raw.csv<br/>eval_real_sweep.csv"]
        CSV --> PL["plotting.py + complexity.py"]
        PL --> OUT["figures/fig1~fig7.png<br/>complexity_comparison.csv<br/>report.md"]
    end
```

### MATLAB ↔ Python HDF5 축(Axis) 변환 계약
MATLAB은 열 우선(column-major)으로 3차원 복소수 격자를 `[240, 4, N]`(부반송파 × SSB 심볼 × 샘플 수)으로 저장하며, Python `h5py`는 이를 행 우선(row-major) 순서인 `(N, 4, 240)`으로 읽습니다.
- **규칙**: 모든 복소수 배열은 `<name>_real`, `<name>_imag` (`float32`) 쌍으로 저장하며, Python 측 [dataset.py](../experiments/dl_channel_estimation/python/dlce/dataset.py#L18-L26)의 `read_complex()`가 `.transpose(0, 2, 1)`로 `[N, 240, 4]`로 변환하고, `write_complex()`가 다시 `.transpose(0, 2, 1)`로 역변환하여 저장합니다.
- **검증**: 이 계약은 [test_dlce.py](../experiments/dl_channel_estimation/tests/test_dlce.py#L107-L132)의 `test_hdf5_axis_contract_roundtrip` 및 `test_matlab_offline_dataset_axes`에서 단위 테스트로 검증됩니다.

---

## 3. 모듈 및 파일별 상세 매핑

### 3.1 MATLAB 데이터 생성 및 표준 평가 계층 (`experiments/dl_channel_estimation/matlab/`)

#### 공용 헬퍼 패키지 (`+dlce/`)
| 파일 | 주요 심볼 | 역할 및 구현 세부 |
| :--- | :--- | :--- |
| [make_channel.m](../experiments/dl_channel_estimation/matlab/+dlce/make_channel.m) | `dlce.make_channel` | SISO `nrTDLChannel`/`nrCDLChannel` (`30.72 MHz`, `NormalizePathGains=true`, `NormalizeChannelOutputs=true`) 생성 |
| [blind_noise_variance.m](../experiments/dl_channel_estimation/matlab/+dlce/blind_noise_variance.m) | `dlce.blind_noise_variance` | PBCH DM-RS만 사용해 `nrChannelEstimate(..., 'AveragingWindow', [0 1])`로 블라인드 잡음 분산 $\hat{\sigma}_n^2$ 추정 |
| [classical_estimate.m](../experiments/dl_channel_estimation/matlab/+dlce/classical_estimate.m) | `dlce.classical_estimate` | 기존 `nrssb.estimate` 래퍼. `LS + interpolation`, `LS + FIR`, `DFT/IDFT`는 그대로 호출하고, `LMMSE`는 실측 덤프의 큰 진폭 편차(`RMS_H` 1.34~57.35)에 대응하기 위해 파일럿 RMS `s`로 입력 그리드와 `nv`를 정규화(`grid/s`, `nv/s^2`)한 뒤 복원(`s * H`) |
| [h5_put.m](../experiments/dl_channel_estimation/matlab/+dlce/h5_put.m) | `dlce.h5_put` | 실수/복소수 배열(`_real`/`_imag` `single`) HDF5 기록 |
| [analyze_window.m](../experiments/dl_channel_estimation/matlab/+dlce/analyze_window.m) | `dlce.analyze_window` | 20 ms IQ 윈도우 1개에 대해 `nrssb.search` 실행 후 4종 고전 추정기로 `IBar`를 잠그고 `RMSH`, `EstSNRdB`, `DelaySlopeSamples`, `Phase23`, `Phase34`, `SymPhaseStep`, `DelaySpreadNs`, `PeakClip` 추출 |

#### 파이프라인 및 검증 스크립트 (`matlab/`)
| 파일 | 주요 심볼 | 출력물 / 역할 |
| :--- | :--- | :--- |
| [profile_real_dumps.m](../experiments/dl_channel_estimation/matlab/profile_real_dumps.m) | `profile_real_dumps` | `NRdump/` 5개 폴더 26개 윈도우 분석 → `dump_profile.csv`, `dump_profile.json`, `real_dump_raw_dataset.h5` 생성 (`good = ok & EstSNRdB > -20` 기준 분포 요약) |
| [build_training_channels.m](../experiments/dl_channel_estimation/matlab/build_training_channels.m) | `build_training_channels` | `parfor` + `nrPerfectChannelEstimate`로 `240×4` 기저 채널 각 27,000개(24k train / 3k val) 생성. `Mode="aware"`(TDL-A/B/C/D, CDL-B/C, 30~800 ns, 0~80 Hz) vs `Mode="unaware"`(TDL-B/CDL-B, 100 ns, 5 Hz) |
| [build_offline_test_dataset.m](../experiments/dl_channel_estimation/matlab/build_offline_test_dataset.m) | `build_offline_test_dataset` | `nrssb.generate` 파형 단위 테스트셋 8,800 trials 생성 (`AWGN`, `TDL-B`, `CDL-B`, `Dump-Like` × 11 SNR `-15:3:15 dB` × 200 trials). `Dump-Like`는 광대역 지연확산/도플러, 시간 영역 정수 STO `tau ∈ [-5, +5]`, RX 이득 `g`, ADC 클리핑, 복조 후 심볼 간 위상 회전(`0, -π/4, +3π/4, -π`) 반영 |
| [build_real_dump_snr_dataset.m](../experiments/dl_channel_estimation/matlab/build_real_dump_snr_dataset.m) | `build_real_dump_snr_dataset` | 클린 14개 윈도우(`CRC==0 & EstSNRdB >= 9 dB`)에 시간 영역 AWGN을 주입해 `-15:3:15 dB` sweep 데이터셋(`1,206 trials`) 생성 |
| [evaluate_estimators_matlab.m](../experiments/dl_channel_estimation/matlab/evaluate_estimators_matlab.m) | `evaluate_estimators_matlab` | 고전 4종 + (`Perfect CSI`) + DL 4종에 대해 `nrEqualizeMMSE` → `nrPBCHDecode` → CSI 가중치 → `nrBCHDecode(ListLength=8)` 수행 후 `NMSE_PBCH`, `NMSE_Full`, `BlockError`, `EVM`, `MIBMatch` 기록 |
| [verify_dlce_matlab.m](../experiments/dl_channel_estimation/matlab/verify_dlce_matlab.m) | `verify_dlce_matlab` | `nrPerfectChannelEstimate` 정합성, Noise-Loading 격자 잡음 분산 교정(0.2% 오차 이내), 스케일 정규화 `LMMSE` 등가성 자체 검증 |
| [export_geometry_fixture.m](../experiments/dl_channel_estimation/matlab/export_geometry_fixture.m) | `export_geometry_fixture` | Python 단위 테스트용 5G Toolbox `nrPBCHDMRS`, `nrPBCHDMRSIndices`, `nrPBCHIndices` 참조 픽스처(`geometry_fixture.h5`) 생성 |

---

### 3.2 Python PyTorch 모델·학습·추론 계층 (`experiments/dl_channel_estimation/python/dlce/`)

| 파일 | 주요 클래스 / 함수 | 역할 및 핵심 설계 |
| :--- | :--- | :--- |
| [ssb_geometry.py](../experiments/dl_channel_estimation/python/dlce/ssb_geometry.py) | `lattice_mask`, `pilot_order`, `dmrs_reference`, `ls_linear_interp_2d`, `slice_equivariant` | • PBCH DM-RS `60×3` 격자(심볼 2,3,4; 심볼 3 중앙 `m=12..47` SSS 공백 마스킹) 및 TS 38.211 Gold 시퀀스 생성<br/>• `ls_linear_interp_2d`: `nrssb.estimate_ls_interpolation`과 동일한 2D 선형 보간/외삽(GPU 벡터화)<br/>• `slice_equivariant`: `[B, C, 243, 4]` 출력을 `[3-v : 243-v]`로 슬라이싱해 `PCI mod 4`에 대해 shift-equivariant 유지 |
| [preprocessing.py](../experiments/dl_channel_estimation/python/dlce/preprocessing.py) | `extract_pilot_lattice`, `estimate_state`, `align_lattice`, `align_full`, `restore_channel`, `prepare` | • **스케일 정규화**: 파일럿 RMS `s = sqrt(mean(|H_p|^2))` 나눗셈 및 복원<br/>• **Dump-Aware 블라인드 정렬(`enable_align=True`)**: 인접 심볼 쌍(`sym 2→3`, `3→4`)에서 `dphi = angle(ct)` 추정, 인접 파일럿(`Δk=4`)에서 `omega = clip(angle(cf)/4, ±2π·72/1024)` 추정(코히런스 게이트 `0.15`), 정렬 후 복원.<br/>• `Dump-Unaware`(`enable_align=False`)는 `s`만 사용하고 `dphi = omega = 0` |
| [models.py](../experiments/dl_channel_estimation/python/dlce/models.py) | `ReEsNet`, `YeDNN`, `LightDnCNN`, `CONFIGS` | • `ReEsNet` (**55,850 params**): `Conv(2→24)` → 4×`ResBlock` → `Global Skip` → `ConvTranspose2d(kernel=(7,2), stride=(4,1))` → `Conv(24→2)` → `slice_equivariant`<br/>• `YeDNN` (**535,094 params**): 144 유효 파일럿 평탄화(`288`) → `500-250-120-1944` MLP → `slice_equivariant`<br/>• `LightDnCNN` (**38,434 params**): `ls_linear_interp_2d` 결과 위에서 6층 `3×3 Conv+BN+ReLU`로 잔차 잡음 예측 및 차감<br/>• `CONFIGS` 키: `reesnet_aware`, `dnn_aware`, `lightdncnn_aware`, `reesnet_unaware` |
| [dataset.py](../experiments/dl_channel_estimation/python/dlce/dataset.py) | `read_complex`, `write_complex`, `load_channels`, `load_dump_profile`, `adc_clip`, `Augmenter`, `make_example` | • 학습 시 GPU 상에서 실시간 증강(`Dump-Aware`: `SNR∈[-15,25] dB`, `g∈LogU(1, 68.82)`, `Δφ∈75% U(-π,π)+25% N(0,0.15²)`, `τ∈70% U(-5,5)+30% U(-12,12)`, 25% `adc_clip` 및 랜덤 `v`)<br/>• `Dump-Unaware`는 `train_channels_unaware.h5`에 대해 `g=1, Δφ=0, τ=0`, 클리핑 없이 `SNR∈[-15,25] dB` 적용 |
| [train.py](../experiments/dl_channel_estimation/python/dlce/train.py) | `train_one` | `AdamW(lr=2e-3, weight_decay=1e-4)`, `CosineAnnealingLR`, `batch_size=256`, `60 epochs`, aligned MSE 손실, best val-NMSE 체크포인트 저장 |
| [infer.py](../experiments/dl_channel_estimation/python/dlce/infer.py) | `load_model`, `predict`, `infer_dataset` | 3종 평가 HDF5(`offline_test_dataset`, `real_dump_raw_dataset`, `real_dump_noise_sweep`)에 대해 `prepare → model → restore_channel` GPU 배치 추론 후 `*_dl_preds.h5` 생성 |
| [complexity.py](../experiments/dl_channel_estimation/python/dlce/complexity.py) | `profile_model`, `classical_flops`, `preprocessing_flops`, `write_table` | Forward-hook 기반 PyTorch Parameters/MACs/FLOPs(전처리 FLOPs 포함) 및 고전 추정기 4종(LMMSE online/precomputed 구분) 해석적 FLOPs 계산 |
| [plotting.py](../experiments/dl_channel_estimation/python/dlce/plotting.py) | `make_report`, `plot_dump_aware_ablation` | `eval_*.csv`와 모델 학습 이력을 집계해 `complexity_comparison.csv`, `figures/fig1~fig7.png`, `report.md` 생성 |
| [run_pipeline.py](../experiments/dl_channel_estimation/python/dlce/run_pipeline.py) | `main` | `--stages data train infer eval report` 단위로 전체 혹은 일부 단계를 일괄 실행하는 CLI |

---

### 3.3 단위 테스트 (`experiments/dl_channel_estimation/tests/`)

- [test_dlce.py](../experiments/dl_channel_estimation/tests/test_dlce.py) (총 **15개 테스트 통과**):
  1. `test_geometry_matches_matlab`: [geometry_fixture.h5](../experiments/dl_channel_estimation/tests/geometry_fixture.h5) 대비 DM-RS 시퀀스, 인덱스, PBCH 데이터 마스크(432 RE) 정합성 검증
  2. `test_alignment_recovers_injected_phase_and_scale` (6개 파라미터 케이스): `dphi ∈ [-π+0.05, ..., π-0.05]`, `g=37`, `τ=3` 복원 오차 검증
  3. `test_linear_interp_exact_on_linear_field`: 2D 선형 보간/외삽 정확도 검증
  4. `test_models_forward_backward_all_shifts` (3종 모델): 파라미터 수(`55,850` / `535,094` / `38,434`), 출력 크기, 역전파 기울기 유한성 검증
  5. `test_reesnet_shift_equivariance`: `v=0` vs `v=2` 시프트 대칭성 검증
  6. `test_complexity_counts`: MACs/FLOPs 산출 검증
  7. `test_hdf5_axis_contract_roundtrip` & `test_matlab_offline_dataset_axes`: MATLAB `[240,4,N]` ↔ Python `[N,240,4]` 왕복 변환 검증

---

### 3.4 기존 저장소(`+nrssb/`, `+tqiq/`)와의 재사용 매핑

| 신규 모듈 | 호출하는 기존 저장소 심볼 | 용도 |
| :--- | :--- | :--- |
| `profile_real_dumps.m`, `build_real_dump_snr_dataset.m` | `tqiq.load_capture` | `NRdump/` 40 ms `.dat` / `.json` 캡처 로드 |
| `analyze_window.m` | `nrssb.default_config`, `nrssb.search`, `nrssb.decode` | 실측 20 ms 윈도우 블라인드 초기 탐색 및 `IBar` 잠금 |
| `build_real_dump_snr_dataset.m` | `nrssb.core_extract_ssb_grid` | 시간 영역 잡음이 추가된 SSB 구간의 CFO 보정 및 OFDM 복조 |
| `build_offline_test_dataset.m`, `verify_dlce_matlab.m` | `nrssb.load_profile`, `nrssb.generate` | 사업자별 표준 Case C isolated SSB 파형 생성 |
| `classical_estimate.m` | `nrssb.estimate` | 고전 4종 추정기(`LS + interpolation`, `LS + FIR`, `LMMSE`, `DFT/IDFT`) 실행 |

---

## 4. 산출물 맵 (`results/dl_channel_estimation/run_01/`)

| 분류 | 파일 | 설명 |
| :--- | :--- | :--- |
| **문서·보고서** | [report.md](../results/dl_channel_estimation/run_01/report.md)<br/>[research_report_ko.md](../results/dl_channel_estimation/run_01/research_report_ko.md)<br/>[technical_audit_cfo_sto.md](../results/dl_channel_estimation/run_01/technical_audit_cfo_sto.md) | 영문 자동 요약 리포트<br/>교수님 제출용 국문 연구보고서(`(Un)aware`×`(Un)like` 분석 포함)<br/>CFO/STO 및 초기 동기 가정에 대한 코드 단위 기술 감사서 |
| **프로파일 & 복잡도** | [dump_profile.csv](../results/dl_channel_estimation/run_01/dump_profile.csv) / [json](../results/dl_channel_estimation/run_01/dump_profile.json)<br/>[complexity_comparison.csv](../results/dl_channel_estimation/run_01/complexity_comparison.csv) | 26개 실측 윈도우 물리 파라미터 측정표<br/>추정기별 Parameters / MACs / FLOPs 비교표 |
| **평가 CSV** | [eval_offline.csv](../results/dl_channel_estimation/run_01/eval_offline.csv)<br/>[eval_real_raw.csv](../results/dl_channel_estimation/run_01/eval_real_raw.csv)<br/>[eval_real_sweep.csv](../results/dl_channel_estimation/run_01/eval_real_sweep.csv) | 오프라인 8,800 trials × 9 추정기 결과<br/>원본 실측 26개 윈도우 × 8 추정기 결과<br/>실측 Noise-Loading 1,206 trials × 8 추정기 결과 |
| **시각화 (`figures/`)** | [fig1_offline_nmse_vs_snr.png](../results/dl_channel_estimation/run_01/figures/fig1_offline_nmse_vs_snr.png)<br/>[fig2_offline_bler_vs_snr.png](../results/dl_channel_estimation/run_01/figures/fig2_offline_bler_vs_snr.png)<br/>[fig3_real_dump_bler_vs_snr.png](../results/dl_channel_estimation/run_01/figures/fig3_real_dump_bler_vs_snr.png)<br/>[fig3b_real_dump_evm_vs_snr.png](../results/dl_channel_estimation/run_01/figures/fig3b_real_dump_evm_vs_snr.png)<br/>[fig4_real_dump_raw.png](../results/dl_channel_estimation/run_01/figures/fig4_real_dump_raw.png)<br/>[fig5_complexity_vs_performance.png](../results/dl_channel_estimation/run_01/figures/fig5_complexity_vs_performance.png)<br/>[fig6_training_curves.png](../results/dl_channel_estimation/run_01/figures/fig6_training_curves.png)<br/>[fig7_dump_aware_ablation.png](../results/dl_channel_estimation/run_01/figures/fig7_dump_aware_ablation.png) | 오프라인 4채널 NMSE<br/>오프라인 4채널 PBCH BLER<br/>실측 덤프 Noise-Loading BLER (전체 및 3사별)<br/>실측 덤프 Noise-Loading EVM<br/>원본 26개 윈도우 BLER / EVM 막대 그래프<br/>FLOPs vs Dump-Like NMSE 트레이드오프<br/>60 Epoch 검증 NMSE 학습 곡선<br/>`Dump-(Un)Aware` × `Dump-(Un)Like` 2×3 종합 비교 |
| **학습 모델 (`models/`)** | `reesnet_aware.pt`, `dnn_aware.pt`, `lightdncnn_aware.pt`, `reesnet_unaware.pt` (+ `*_history.json`) | RTX 3060에서 60 epoch 학습한 최적 검증 NMSE 가중치 및 학습 이력 |

---

## 5. 실행 및 확장 가이드

### 5.1 단위 테스트 실행
```powershell
# Python 단위 테스트 (15개)
.\.venv\Scripts\python.exe -m pytest experiments/dl_channel_estimation/tests/test_dlce.py -v

# MATLAB 정합성 검증
matlab -batch "addpath('experiments/dl_channel_estimation/matlab'); ok = verify_dlce_matlab(); assert(ok);"
```

### 5.2 전체 또는 단계별 파이프라인 재실행
```powershell
$env:PYTHONPATH = "experiments/dl_channel_estimation/python"

# 전체 실행 (새 run 폴더에 실행하려면 --run-dir 변경)
.\.venv\Scripts\python.exe -m dlce.run_pipeline --run-dir results/dl_channel_estimation/run_02 --epochs 60

# 이미 생성된 run_01 데이터셋 위에서 그래프/리포트만 다시 생성
.\.venv\Scripts\python.exe -m dlce.run_pipeline --run-dir results/dl_channel_estimation/run_01 --stages report
```

### 5.3 신규 DL 모델 추가 및 실험 확장 시 수정 포인트
1. **새 네트워크 추가**: [models.py](../experiments/dl_channel_estimation/python/dlce/models.py)에 `nn.Module` 클래스를 정의(`forward(lattice, v)` 시그니처 준수, `240×4` 출력)하고 `MODELS` 및 `CONFIGS`에 등록합니다.
2. **평가 라벨 연동**: [evaluate_estimators_matlab.m](../experiments/dl_channel_estimation/matlab/evaluate_estimators_matlab.m)의 `display_name()`과 [plotting.py](../experiments/dl_channel_estimation/python/dlce/plotting.py)의 `DL`/`ORDER`/`STYLE`에 해당 키의 표시 이름과 색상을 추가합니다.
3. **현재 구현의 전제 조건(주의점)**: 오프라인 및 Noise-Loading 평가는 `PCI`와 `SSB Index (ibar)` 검출이 완료된 순수 채널 추정 성능 비교용이며, 시간 영역 연속 CFO에 의한 ICI 및 CP 초과 STO는 별도 검증 범위입니다. 상세 내용은 [technical_audit_cfo_sto.md](../results/dl_channel_estimation/run_01/technical_audit_cfo_sto.md)를 참고하세요.
