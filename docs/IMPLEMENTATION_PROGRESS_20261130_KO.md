# 5G NR 초기 접속(SSB/PBCH/DM-RS) AI/ML 채널 추정기 구현 현황 보고서

- **작성일**: 2026-11-30
- **실행 환경**: Python 3.11.16 (`.venv`), PyTorch `2.9.1+cu128`, Sionna `sionna-no-rt 2.2.0`, NumPy `2.4.6`, SciPy `1.17.1`, `h5py 3.16.0`, `pytest 9.2.0`
- **교차 검증 환경**: MATLAB R2026a + 5G Toolbox (`nrPSS`, `nrSSS`, `nrPBCHDMRS`, `nrPBCHDMRSIndices`, `nrPBCHIndices`, `nrBCH`, `nrPBCH`)
- **통합 테스트 상태**: **`pytest tests/ -v` 80/80 통과 (20.32s, exit code 0)**

---

## 1. 프로젝트 목표 및 아키텍처 개요

본 프로젝트는 5G NR 초기 접속 단계의 SS/PBCH Block(SSB) 채널 추정을 대상으로 아래 두 가지 핵심 구조 축을 공정하게 비교·검증하기 위한 순수 Python + Sionna 2.2 기반 실험 프레임워크입니다.

1. **파일럿 구성 축 (Pilot RE Axis)**:
   - `dmrs_only` (**144 RE**): PBCH DM-RS 단독 사용
   - `dmrs_pss_sss` (**398 RE**): 셀 탐색 단계에서 검출된 PSS(127 RE) + SSS(127 RE)를 가상 파일럿으로 결합 (3GPP TS 38.213 §4.1 동일 EPRE 규약)
2. **시간 문맥 축 (Temporal Context Axis)**:
   - `single_ssb` (`[240, 4]`): 단일 SSB 스냅샷 독립 추론
   - `multi_burst` (`[K, 240, 4]`): `NRdump`(40 ms) 내 연속 다중 SSB 버스트($K=2$, $T_{\text{SSB}}=20\text{ ms}$, 설정상 `5/10/20 ms` 지원) 간 위상·채널 변화를 **복소수 켤레곱(Complex Conjugate Product)**으로 결합

### 현재 디렉터리 및 완료 현황

| 계층 | 경로 | 상태 | 주요 역할 |
| :--- | :--- | :---: | :--- |
| **3GPP 표준 & 동기** | [src/standard/](../src/standard/) | **완료** | TS 38.211/38.212 시퀀스·RE 매핑·BCH/PBCH Polar SCL + OAI Pre-CE 동기화 |
| **데이터 & 실측 로더** | [src/data/](../src/data/) | **완료** | Sionna TDL/CDL 일반화 다중 버스트 생성, `realization_id` Group Split HDF5, `NRdump` Read-Only 로더 |
| **입력 피처 생성** | [src/features/](../src/features/) | **완료** | `144 RE` vs `398 RE` 공통 `[3, 240, 4]` 텐서, 가역 전처리(`rms_only`/`blind_align`), `multi_burst` 켤레곱 피처 |
| **고전 기준선** | [src/baselines/](../src/baselines/) | **완료** | `144 RE`/`398 RE` 지원 `LS + 2D 보간`, `Practical 2D LMMSE`, `Oracle 2D LMMSE` |
| **설정 & 단위 테스트** | [configs/](../configs/), [tests/](../tests/) | **완료** | 기본 JSON 설정 2종 및 단위·교차검증 테스트 5종 (`80/80` 통과) |
| **DL 모델** | [src/models/](../src/models/) | 대기 | 논문 원본(`docs/ML-CE/*.pdf`) 기반 단일/다중 버스트 DL 채널 추정 모델 |
| **평가 & 실행 스크립트** | [src/eval/](../src/eval/), [scripts/](../scripts/) | 대기 | `NMSE`, `Conditional/Overall BLER`, `PSS/SSS MDR`, Ablation 비교 파이프라인 |

---

## 2. 모듈별 구현 상세

### 2.1 `src/standard/` — 3GPP 표준 규격 및 OAI Pre-CE 동기화

| 파일 | 라인 수 | 구현 내용 |
| :--- | ---: | :--- |
| [sequences.py](../src/standard/sequences.py) | 393 | TS 38.211 §7.4.2.2 PSS(127), §7.4.2.3 SSS(127), §7.4.1.4.1 PBCH DM-RS Gold 시퀀스(144 QPSK), Table 7.4.3.1-1 `240×4` SSB RE 매핑($v = \text{PCI}\bmod 4$), Case C (`Lmax=8`) 시작 심볼 매핑 |
| [bch.py](../src/standard/bch.py) | 575 | TS 38.212 §7.1 BCH 페이로드 생성·인터리빙(32 bit), 페이로드 스크램블링, CRC-24C, 다운링크 Polar(`N=512, K=56`) + Repetition Rate Matching(`E=864`), PBCH 스크램블링·QPSK 및 Sionna `PolarSCLDecoder(L=8)` 기반 수신 체인 |
| [sync.py](../src/standard/sync.py) | 640 | [OAI_SSB_PRE_CE_MATLAB_PORT_PROMPT_KO.md](OAI_SSB_PRE_CE_MATLAB_PORT_PROMPT_KO.md) Steps 0–6 충실 구현: 초기 FO 보상, 시간영역 PSS 슬라이딩 상관(`PSS_STEP=4`, `peak > 5*avg`) + 반분할 FFO 추정, `1/8 CP back-off` OFDM 복조(`fftshift_inplace`, `init_timeshift_rotation`), PSS 등화 기반 15-위상 SSS 검출(`>= 3*base_power`) + 잔여 `ffo_sss`, PBCH DM-RS 상관 랭킹 |

### 2.2 `src/data/` — 일반화 채널 생성, Zero-Leakage Split, `NRdump` Read-Only 로더

| 파일 | 라인 수 | 구현 내용 |
| :--- | ---: | :--- |
| [channel.py](../src/data/channel.py) | 632 | Sionna `tr38901` `TDL(A~E)` + `CDL(A~E)` 혼합 채널 생성기. 실현별 랜덤 샘플링: SNR `-15~25 dB`, Delay Spread `30~1000 ns`(log-uniform), Doppler `0~100 Hz`, PCI `0~1007`($v \in \{0..3\}$ 균등 커버), `ssb_index` `0~7`. 연속 도플러 진화로 `[K, 240, 4]`(`K=2`, `T_SSB=5/10/20 ms`) 생성 및 `rf_impairments`(STO/위상회전/RX 이득/클리핑) Config 토글 지원 |
| [dataset.py](../src/data/dataset.py) | 450 | `realization_id` 단위 결정론적 Group Split(80/10/10) 및 분할 간 교집합 0 강제 검증(`verify_no_data_leakage`). HDF5 저장/로드 및 `single_ssb`(`240×4`) / `multi_burst`(`K×240×4`) 공통 PyTorch `Dataset` 제공 |
| [nrdump.py](../src/data/nrdump.py) | 307 | `NRdump/*/*_40ms.dat`(`int16` I/Q) + `*_40ms.json` 100% Read-Only 로더. 각 40 ms 캡처를 `K=2`개 20 ms 윈도우로 분할해 OAI 동기화 후 `[2, 240, 4]` 및 `file_group_id`/`folder_group_id` 메타데이터 반환 (100% Hold-out Test 격리) |

### 2.3 `src/features/` — `144 RE` vs `398 RE` 및 `multi_burst` 입력 생성기

| 파일 | 라인 수 | 구현 내용 |
| :--- | ---: | :--- |
| [pilots.py](../src/features/pilots.py) | 329 | `dmrs_only`(144 RE) 및 `dmrs_pss_sss`(398 RE) LS 파일럿 추출, 공통 Zero-filled `[3, 240, 4]`(`Re`, `Im`, `Pilot Mask`) 텐서 생성 및 모델 어댑터(`to_flat_vector` 288/796, `to_dmrs_compact_grid` `[2, 60, 3]`) |
| [preprocessing.py](../src/features/preprocessing.py) | 315 | 가역 전처리 `normalize()` / `restore()`: 기본값 `rms_only`(파일럿 RMS 스케일 정규화·복원) + Config 토글 `blind_align`(스케일 + 블라인드 STO 위상 기울기 + 심볼 간 위상 회전 정렬·복원). `multi_burst`에서는 기준 버스트의 `NormState`를 모든 $K$개 버스트에 공유해 버스트 간 상대 진폭·위상 보존 |
| [multiburst.py](../src/features/multiburst.py) | 358 | 시퀀스 뷰 `[K, 3, 240, 4]` 및 채널 결합 뷰 `[3*K, 240, 4]` 생성. 위상 래핑($\pm\pi$ 불연속) 방지를 위해 `np.angle()` 대신 **복소수 켤레곱($H_k H_{k-1}^*$)** 정규화 `Re/Im` 채널 제공. 기준 버스트 인덱스 고정(`target_burst_idx = K - 1`)으로 `single_ssb`와 동일 타깃 `h_true` `[2, 240, 4]` 정렬 |

### 2.4 `src/baselines/` — 공정 비교용 고전 채널 추정기

| 파일 | 라인 수 | 구현 내용 |
| :--- | ---: | :--- |
| [ls.py](../src/baselines/ls.py) | 308 | `144 RE` / `398 RE` 지원 `LS + 2D 선형보간`(심볼 2 SSS 공백 처리, 경계 외삽, `dmrs_only` 시 심볼 0 시간 외삽) 및 시간 인접 DM-RS 차분 기반 블라인드 잡음 분산 추정기 |
| [lmmse.py](../src/baselines/lmmse.py) | 297 | 표준 2D Wiener 필터(분리형 Exponential PDP × Jakes $J_0$ 공분산, RX 이득 불변 신호전력 스케일링). `144×144` 및 `398×398` 모두 지원하며 **실용적 2D LMMSE**(공칭 `100 ns / 5 Hz`)와 이론적 하한 검증용 **Oracle 2D LMMSE**(trial 참 `DS / Doppler / nv_true`)를 분리 구현 |

### 2.5 설정 파일 (`configs/`)

- [data_default.json](../configs/data_default.json) (50 lines): 일반화 채널 범위, 다중 버스트(`K=2`, `t_ssb_ms=20.0`), RF 열화 토글, 80/10/10 Group Split 설정
- [features_baselines_default.json](../configs/features_baselines_default.json) (30 lines): `pilot_mode="dmrs_only"`, `norm_mode="rms_only"`, `temporal_mode="single_ssb"`, `target_burst_idx=-1`, `include_conjugate_diff=true`, LMMSE 공칭 파라미터

---

## 3. 검증 결과 요약

### 3.1 통합 단위·교차 검증 (`pytest tests/ -v`)

| 테스트 스위트 | 테스트 수 | 결과 | 핵심 검증 항목 |
| :--- | ---: | :---: | :--- |
| [test_standard_3gpp.py](../tests/test_standard_3gpp.py) | 28 | **PASS** | TS 38.211/38.212 규격, CRC-24C, Polar SCL 왕복, **MATLAB R2026a 5G Toolbox bit-exact 교차 검증 5종** |
| [test_sync_nrdump.py](../tests/test_sync_nrdump.py) | 4 | **PASS** | 합성 `+4300 Hz` CFO OAI 동기 복원, `Lmax=4` half-frame 검출, `lgu_40ms.dat` Read-Only 블라인드 검출 |
| [test_data_leakage.py](../tests/test_data_leakage.py) | 9 | **PASS** | 일반화 파라미터 분포, `5/20 ms` 다중 버스트 및 RF 열화 토글, HDF5 왕복, **Train/Val/Test Zero Data Leakage** |
| [test_features.py](../tests/test_features.py) | 26 | **PASS** | `v=0..3` 전 구간 `144/398 RE` 마스크, `rms_only`/`blind_align` 가역성, `±π` 켤레곱 연속성, 기준 버스트 타깃 일치 |
| [test_baselines.py](../tests/test_baselines.py) | 13 | **PASS** | 무잡음 정합, 25× RX 이득 불변성, **Sionna TDL-B/CDL-B NMSE 순서 및 `398 RE` 이득 검증** |
| **합계** | **80** | **80/80 PASS** | **20.32s, exit code 0** |

### 3.2 고전 기준선 NMSE 검증 수치 (Sionna TDL-B/CDL-B, 24 Trials)

| SNR | Pilot Set | `LS + 2D Interp` | `Practical 2D LMMSE` | `Oracle 2D LMMSE` | 비고 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **0 dB** | `144 RE` (`dmrs_only`) | -2.53 dB | -10.58 dB | -12.78 dB | `Oracle <= Practical < LS` 확인 |
| **0 dB** | `398 RE` (`dmrs_pss_sss`) | — | **-11.89 dB** | **-15.45 dB** | 144 RE 대비 Practical **+1.31 dB**, Oracle **+2.67 dB** 개선 |
| **10 dB** | `144 RE` (`dmrs_only`) | -12.43 dB | -15.98 dB | -21.44 dB | `Oracle <= Practical < LS` 확인 |
| **10 dB** | `398 RE` (`dmrs_pss_sss`) | — | **-17.52 dB** | **-24.49 dB** | 144 RE 대비 Practical **+1.54 dB**, Oracle **+3.05 dB** 개선 |

### 3.3 실측 상용 `NRdump` 전수 검증 (13개 40 ms 파일 = 26개 20 ms 윈도우)

- **OAI Pre-CE 블라인드 동기화 (PSS + SSS)**: **26 / 26 (100.0%)**
- **PBCH DM-RS Top-1 가설 일치율**: **26 / 26 (100.0%)** (2순위 폴백 없음)
- **LS CE + 3GPP Polar SCL + CRC-24C 통과**: **26 / 26 (100.0%)**
- **연속 버스트 SFN 정합성 (`SFN[W2] - SFN[W1] == +2`)**: **13 / 13 쌍 (100.0%)**
- *(참고: `dump_00/KT` PCI 718, `field_dump_02stairs/LG U+` PCI 848은 블라인드 탐색 시 동일 사업자 내 더 강한 인접 상용 셀이 1순위로 검출되어 양쪽 윈도우 모두 CRC-24C 통과 및 SFN +2 정합 확인)*

---

## 4. `AGENTS.md` 준수 여부 체크리스트

- [x] `NRdump/` 및 `NRdump/*.json` 원본 파일 무수정 (100% Read-Only)
- [x] `archive/` 폴더 읽기·수정 제외 준수
- [x] `realization_id` 및 40 ms 파일 단위 분할로 Data Leakage 원천 차단
- [x] 3GPP `SSB`/`PBCH`/`DM-RS` 표준 매핑·시퀀스 무임의 단순화 + MATLAB 5G Toolbox bit-exact 교차 검증
- [x] 단일 채널 환경 고정 배제 (TDL/CDL A~E, 넓은 SNR/DS/Doppler/PCI 범위)
- [x] 공정 비교용 고전 추정기(`LS`, `Practical LMMSE`, `Oracle LMMSE`) 선구축 완료

---

## 5. 다음 단계 (Remaining Work)

1. **`src/models/` 구현**: `docs/ML-CE/` 원본 논문 4편(ReEsNet, YeDNN, DnCNN, ChannelNet)의 세부 아키텍처·하이퍼파라미터를 확인해 단일 스냅샷(`single_ssb`) 및 다중 버스트(`multi_burst`) 모델 구현.
2. **`src/eval/` 구현**: `NMSE`(PBCH 432 RE / Full 960 RE), `Conditional BLER`, `Overall BLER`, `PSS/SSS MDR` 분리 평가 모듈 구축.
3. **`scripts/` 파이프라인 구축**: 데이터 생성 → 학습 → 2×2 Ablation(`144/398 RE` × `single/multi_burst`) vs `LS`/`LMMSE` 공정 비교 및 `NRdump` 100% Hold-out 실측 평가 자동화.
