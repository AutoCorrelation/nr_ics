# NR ICS — GPU-Native Sionna 2.2+ 5G NR SSB/PBCH PHY & Channel Framework

**NVIDIA Sionna 2.2+ (`sionna.phy`) + PyTorch CUDA** 기반으로 5G NR 초기 접속(SSB/PBCH/DM-RS) 채널 생성, 물리계층 송수신, 고전 채널 추정 Baseline, 그리고 실제 USRP B210 측정 캡처(`NRdump/`) 동기화·평가를 End-to-End GPU 텐서로 수행하는 모듈형 프레임워크입니다.

## 주요 특징

- **100% GPU-Native 3GPP NR PHY (`src/standard/`)**:
  - `sequences.py`: TS 38.211/38.213 Gold, PSS, SSS, PBCH DM-RS 시퀀스 및 `240×4` SSB RE 매핑 (`127 PSS + 127 SSS + 144 DM-RS + 432 PBCH + 130 Guard = 960 RE`)
  - `bch.py`: Sionna `CRCEncoder("CRC24C")`, `PolarEncoder`, `PolarSCLDecoder`, `Mapper("qam", 2)`, `Demapper("app", "qam", 2)` 기반 TS 38.212 BCH/PBCH GPU 인코더·디코더 (`N=512, K=56, E=864`)
  - `resource_grid.py`: Sionna `ResourceGrid`, `PilotPattern`, `ResourceGridMapper`, `OFDMModulator`, `OFDMDemodulator` 어댑터
  - `sync.py`: SciPy 의존성 없이 PyTorch GPU 텐서로 구현한 OAI Pre-CE SSB 동기화 (PSS 상관/FFO 추정·보정, OFDM 복조, 15-위상 SSS 검출, PBCH DM-RS 랭킹)
- **일반화 GPU Sionna 채널 생성 및 Zero-Leakage 데이터 파이프라인 (`src/data/`)**:
  - `channel.py`: `TDL-A~E`, `CDL-A~E`, `UMi`, `UMa`, `RMa` 지원, `1T1R` SISO 및 `1T4R` SIMO (`PanelArray` 설정 가능), `3.5 GHz (n78)` / `7 GHz` 다중 대역, `single_ssb` / `multi_burst`, `ofdm` 및 `time` 도메인(CP-overflow ISI, 잔여 CFO-ICI, 연속/정수 STO, RX Gain, ADC 클리핑) 지원
  - `dataset.py`: 디스크 병목 없는 On-the-fly GPU 스트리밍 (`SionnaStreamingDataset`) + 선택적 `.pt`/`.h5` 캐시 (`export_dataset_cache`, `SSBCachedDataset`) + `realization_id`/40ms 그룹 기반 Zero-Leakage 분할 검증 (`verify_no_data_leakage`)
  - `nrdump.py`: `NRdump/*/*_40ms.dat` + `*_40ms.json` **Read-Only** 로더 (20ms × 2 윈도우 분할 및 GPU 동기화)
- **Sionna 내장 GPU Baselines & Stage 2 모델 스캐폴드 (`src/features/`, `src/baselines/`, `src/models/`)**:
  - `features/pilots.py`: GPU 텐서 파일럿 추출 및 `144 RE (dmrs_only)` / `271 RE (dmrs_sss)` / `398 RE (dmrs_pss_sss)` 입력 어댑터
  - `baselines/sionna_estimators.py`: Sionna `LSChannelEstimator`, `LMMSEChannelEstimator` (`tdl_freq_cov_mat`/`tdl_time_cov_mat` 및 TR 38.901 공분산 텐서, `pci % 4` 마스트 캐싱 기반 혼합 PCI GPU 배치 처리), `LMMSEEqualizer` (`1T1R`/`1T4R` SIMO MRC)
  - `models/base.py`: Stage 2 AI/ML 채널 추정기용 `BaseSSBChannelEstimator` 및 `MODEL_REGISTRY`
- **통합 GPU 평가 엔진 및 CLI (`src/eval/`, `scripts/`)**:
  - `metrics.py` & `evaluator.py`: `NMSE (PBCH/DMRS/Full)`, `EVM (%)`, `Conditional/Overall BLER`, `PSS/SSS MDR` 산출 및 `NRdump` AWGN noise-loading SNR sweep 평가 (CSV, JSON, PNG 리포트 출력)

## 디렉터리 구조

```text
nr_ics/
├── NRdump/                 # [Read-Only] USRP B210 실측 40ms 기지국 SSB 캡처
├── configs/                # phy_3p5g_1t1r.json, phy_3p5g_1t4r.json, phy_7g_1t4r.json, eval_nrdump.json
├── data/                   # Git 제외 (raw, interim, processed, external)
├── models/                 # Stage 2 AI/ML 체크포인트 저장 디렉터리
├── notebooks/              # EDA 및 검증용 노트북
├── reports/                # 평가 수치 리포트 및 figures/
├── src/
│   ├── utils/              # seed(42), CUDA/Sionna device, config, logging
│   ├── standard/           # sequences.py, bch.py, resource_grid.py, sync.py
│   ├── data/               # channel.py, dataset.py, nrdump.py
│   ├── features/           # pilots.py
│   ├── baselines/          # sionna_estimators.py
│   ├── models/             # base.py
│   └── eval/               # metrics.py, evaluator.py
├── scripts/                # generate_data.py, evaluate_baselines.py, evaluate_nrdump.py
├── tests/                  # pytest 단위·통합 테스트 스위트
├── .env.example
├── AGENTS.md
└── pyproject.toml
```

## 환경 구성 및 실행

### 1. Python 환경 (`uv`)

```powershell
uv sync --python 3.11
```

### 2. 전체 테스트 실행

```powershell
.\.venv\Scripts\pytest.exe -v
```

### 3. CLI 실행 예시

```powershell
# GPU 스트리밍 데이터 생성 (+ 선택적 .pt/.h5 캐시 저장)
.\.venv\Scripts\python.exe scripts/generate_data.py --config configs/phy_3p5g_1t1r.json --num-realizations 64 --batch-size 16

# 합성 3GPP 채널(1T1R / 1T4R, 3.5 GHz / 7 GHz) Sionna LS / LMMSE 평가
.\.venv\Scripts\python.exe scripts/evaluate_baselines.py --config configs/phy_3p5g_1t4r.json --num-realizations 128 --batch-size 32

# Read-only NRdump GPU 동기화 + AWGN SNR sweep 평가
.\.venv\Scripts\python.exe scripts/evaluate_nrdump.py --pilot-mode dmrs_only --snr-offsets raw 20 10 0 -5
```
