# Dump-Aware Deep Learning 5G NR SSB Channel Estimation

`docs/OFDM 채널 추정(Channel Estimation) 딥러닝 Baseline 모델 비교 및 구현 가이드.md`의 3가지 경량 딥러닝 모델(`ReEsNet`, `Ye et al. DNN`, `LightDnCNN`)을 실측 USRP `NRdump/` 환경에 맞게 **Dump-Aware** 형태로 구현·학습하고, 기존 고전 추정기(`LS + interpolation`, `LS + FIR`, `LMMSE`, `DFT/IDFT`) 및 `Dump-Unaware` Ablation과 비교하는 파이프라인입니다.

## 주요 구조
- `matlab/+dlce/`, `matlab/*.m`: 실측 `NRdump/` 프로파일링(`profile_real_dumps.m`), 5G Toolbox 기반 학습 채널 생성(`build_training_channels.m`), 오프라인 파형 테스트셋(`build_offline_test_dataset.m`), 실측 덤프 AWGN Noise-Loading sweep(`build_real_dump_snr_dataset.m`), 5G Toolbox PBCH/BCH 복호 평가(`evaluate_estimators_matlab.m`).
- `python/dlce/`:
  - `ssb_geometry.py`: 5G NR PBCH DM-RS 인덱스/Gold 시퀀스 및 `v = mod(PCI, 4)`-equivariant 슬라이싱.
  - `preprocessing.py`: SSB별 파일럿 RMS 정규화 및 연속 심볼 위상(`Δφ_sym`)·주파수 기울기(`ω_f`) 블라인드 정렬/복원.
  - `models.py`: `ReEsNet` (~55.9k params), `YeDNN` (~535.1k params), `LightDnCNN` (~38.4k params).
  - `dataset.py`, `train.py`, `infer.py`: RTX 3060 GPU 학습(AdamW + CosineAnnealingLR, 60 epochs) 및 배치 추론.
  - `complexity.py`, `plotting.py`, `run_pipeline.py`: 파라미터/FLOPs 계산 및 결과 리포트 생성.
- `tests/test_dlce.py`: PyTorch/MATLAB 정합성 단위 테스트 (15개 통과).

## 재현 방법
```powershell
# 1. 단위 테스트
.\.venv\Scripts\python.exe -m pytest experiments/dl_channel_estimation/tests/test_dlce.py -v

# 2. 전체 파이프라인 실행 (또는 단계별 실행: data, train, infer, eval, report)
$env:PYTHONPATH = "experiments/dl_channel_estimation/python"
.\.venv\Scripts\python.exe -m dlce.run_pipeline --run-dir results/dl_channel_estimation/run_01 --epochs 60
```

## 최신 실행 결과
- 종합 리포트: [report.md](../../results/dl_channel_estimation/run_01/report.md)
- 복잡도 비교: [complexity_comparison.csv](../../results/dl_channel_estimation/run_01/complexity_comparison.csv)
- 실측 덤프 프로파일: [dump_profile.csv](../../results/dl_channel_estimation/run_01/dump_profile.csv)
