# AGENTS.md

## WORKSPACE

- `NRdump/`: `USRP B210` 으로 실제 측정한 기지국 SSB 동기 신호 (40ms `*_40ms.dat` 및 `*_40ms.json`, Read-Only)
- `configs/`: 실험·채널·PHY·평가 조합별 JSON 설정 (`phy_3p5g_1t1r.json`, `phy_3p5g_1t4r.json`, `phy_7g_1t4r.json`, `eval_nrdump.json`)
- `data/`: Git 제외 데이터 디렉터리 (`raw/`, `interim/`, `processed/`, `external/`) — 선택적 `.pt`/`.h5` 캐시 저장용
- `models/`: 향후 Stage 2 AI/ML 체크포인트 저장 디렉터리
- `notebooks/`: EDA 및 검증용 노트북 디렉터리
- `reports/`: 평가 수치 CSV/JSON 리포트 및 `figures/` 시각화 결과
- `src/utils/`: 공통 유틸리티 (시드 고정 `seed=42`, CUDA/Sionna 디바이스 해석, JSON 설정, 로깅)
- `src/standard/`: GPU-native 3GPP 표준 `SSB`, `PBCH`, `DM-RS` 시퀀스·자원 매핑(`sequences.py`), Sionna FEC 기반 BCH/PBCH Polar+CRC24C(`bch.py`), Sionna `ResourceGrid`/`OFDMModulator`/`OFDMDemodulator` 래퍼(`resource_grid.py`), PyTorch GPU OAI Pre-CE 동기화(`sync.py`)
- `src/data/`: GPU-native Sionna 2.2.1 채널 생성기(`channel.py`: `TDL-A~E`, `CDL-A~E`, `UMi/UMa/RMa`, `ofdm`/`time` 도메인, `1T1R`/`1T4R`, `single_ssb`/`multi_burst`), On-the-fly GPU 스트리밍 및 선택적 `.pt`/`.h5` 캐시·Zero-Leakage 분할(`dataset.py`), Read-Only `NRdump` 로더(`nrdump.py`)
- `src/features/`: GPU 텐서 기반 파일럿 추출 및 모델 입력 어댑터(`pilots.py`: `144 RE` vs `271 RE` vs `398 RE`, `single_ssb` vs `multi_burst`)
- `src/baselines/`: Sionna 내장 GPU 채널 추정기·등화기(`sionna_estimators.py`: `LSChannelEstimator`, `LMMSEChannelEstimator`, `LMMSEEqualizer`)
- `src/models/`: Stage 2 AI/ML 채널 추정 모델 확장 인터페이스(`base.py`: `BaseSSBChannelEstimator`, `MODEL_REGISTRY`)
- `src/eval/`: GPU 평가 지표(`metrics.py`: `NMSE`, `EVM`, `Conditional/Overall BLER`, `PSS/SSS MDR`) 및 통합 평가 엔진(`evaluator.py`)
- `scripts/`: CLI 진입점 (`generate_data.py`, `evaluate_baselines.py`, `evaluate_nrdump.py`)
- `tests/`: 3GPP 규격, Sionna PHY, GPU 채널, Data Leakage 방지, Baseline, NRdump 동기화, 평가 엔진 단위·통합 테스트
- `pyproject.toml`, `.env.example`, `.venv/`: `uv` 기반 Python 3.11 + PyTorch CUDA + Sionna 2.2+ 환경

## 권장사항

- 사용자가 결정하지 않는 사항을 구현할 때 물어보기 (`/grill-me`)
- 코딩 할 때 `/orchestration` 이용해서 반복적인 코딩은 `Hydrogen(Medium)` (`--model gemini-4-hydrogen-medium`), lint/리뷰 역할은 `Neon(Medium)` (`--model gemini-4-neon-medium`) 등 `orca orchestration worker-start` 호출 시 `--model` 플래그로 역할별 모델을 명시적으로 전달하도록 지정하여 각 worker 에게 맞는 모델을 부여한다.
- Seed 는 기본적으로 42 고정.

## 구현 목표

- `SSB` `PBCH` `DM-RS` 를 이용한 완전 GPU 기반 Sionna 2.2+ PHY·채널 생성 및 AI/ML 초기 접속 채널 추정 기반 구축
- 채널 추정을 제일 우선 순위로 하여 모델에 학습 할 채널 환경을 구성한다.
- 데이터는 여러 환경(TDL/CDL/UMi/UMa/RMa, 1T1R/1T4R, 3.5 GHz/7 GHz, Time/OFDM 도메인, 잔여 CFO/STO/ISI/클리핑)에서 Generalized 될 수 있도록 한다.
- 모든 결정 사항에는 reference 의 논문을 찾아야 하고, abstract 만 검토하는 것이 아니라 논문 안의 세부사항이 필요하며 논문 원본을 사용자에게 요청한다.

## 금지 사항

- `NRdump` 및 `NRdump/*.json` 원본 파일을 직접 수정, 덮어쓰기, 삭제하지 않는다.
- Train/Validation/Test 분할 시 동일 40ms 프레임이나 동일 채널 실현(`realization_id`)에서 나온 샘플을 섞어 Data Leakage를 유발하지 않는다.
- `SSB`, `PBCH`, `DM-RS`의 3GPP 표준 자원 매핑 및 시퀀스 생성 규격을 임의로 단순화하거나 하드코딩하지 않는다.
- 채널 환경 파라미터(SNR, 도플러, 지연 확산 등)를 단일 환경에 고정하여 일반화 성능을 저해하지 않는다.
- 논문의 Abstract만 보고 세부 수식이나 하이퍼파라미터를 추측하여 구현하지 않으며, 반드시 원본 논문을 사용자에게 요청해 세부 사항을 확인한다.
- 전통적 채널 추정 기법(Sionna `LS`, `LMMSE`)과의 공정한 비교 기준 없이 단독 성능 지표만으로 모델 성능을 평가하지 않는다.
