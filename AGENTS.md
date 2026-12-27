# AGENTS.md

## WORKSPACE

- `references/`: 로컬 참고 논문 마크다운·원본 PDF·Figure 에셋 디렉터리 (**Read-Only** 참조용)
  - `2025_Attention_Aided_MMSE_for_OFDM_Channel_Estimation_md/`: A-MMSE 기본 개념 및 Two-Stage Attention + Huber/MSE 학습 (Asilomar 2025)
  - `2026_Learning_MMSE_Filters_for_OFDM_Channel_Estimation_md/`: A-MMSE 정식 수식화, Global-token 선형 필터 추론, Rank-Adaptive `RA-A-MMSE`, 공분산 불일치(Covariance Mismatch) 및 Oracle LMMSE 하한 분석 (IEEE TWC 2026 / `arXiv:2506.00452`)
  - `2026_Attention_Aided_MMSE_with_Ridge_Denoising_md/`: Clean CSI 없이 Noisy 관측만으로 학습하는 `Ridge-A-MMSE` (Frobenius 필터 페널티 + 고유값 클리핑 공분산 수축 Surrogate 타겟, `arXiv:2608.15945v1` — Phase 2 핵심 참조)
  - `2024_Approaching_MMSE_Bound_Channel_Estimation_ML_md/`: PDP/SNR 불일치 환경의 ML 기반 LMMSE 보정 참조
  - `2026_Efficient_Sim2Real_Deep_Learning_OFDM_CFO_Calibration_md/`: SDR 하드웨어(USRP B210 등) Sim2Real 보정 참조
- `NRdump/`: `USRP B210`으로 실제 측정한 기지국 40ms SSB 동기 신호 (`*_40ms.dat` 및 `*_40ms.json`, **Read-Only**, Phase 2 실측 확장용)
- `configs/`: 실험·채널·모델·SNR 설정 JSON 디렉터리 (예: Phase 1 `tdl_3p5g_1t1r_ammse.json` 등)
- `data/`: Git 제외 데이터 및 캐시 디렉터리 (`raw/`, `interim/`, `processed/`) — Sionna 생성 채널 시퀀스 또는 학습/평가 캐시(`.pt`/`.h5`/`.npz`)
- `models/`: 학습된 A-MMSE 체크포인트, 추출된 고정 선형 필터 $\mathbf{W}_{\mathrm{A\text{-}MMSE}} \in \mathbb{C}^{NM \times L}$, RA-A-MMSE 저랭크 인자 $(\mathbf{A}, \mathbf{B})$ 저장 디렉터리
- `notebooks/`: 채널 상관 구조·어텐션 맵·필터 시각화 및 EDA 노트북 디렉터리
- `reports/`: SNR별/SNR-mismatch NMSE·복잡도(FLOPs/파라미터)·BLER 수치 CSV/JSON 리포트 및 `figures/` 그래프
- `src/utils/`: 공통 유틸리티 (`seed=42` 고정, PyTorch CUDA & Sionna 2.2 `cuda:0` 디바이스 설정, JSON 설정 로더, 로깅)
- `src/standard/`: 3GPP TS 38.211 기반 GPU-native `SSB` (`240×4`), `PBCH` (`432 RE`), `PBCH DM-RS` (`60+24+60=144 RE`, QPSK Gold 시퀀스, $v = \mathrm{PCI} \bmod 4$) 생성·역회전(De-rotation) 및 선택적 BCH/PBCH 체인
- `src/data/`: Sionna 2.2+ GPU 기반 3GPP `TDL-A~E` 주파수(OFDM) 도메인 1T1R 채널 생성기(연속 프레임 비정상성/도플러 업데이트 지원) 및 시간순/실현 단위 Zero-Leakage Train/Val/Test 데이터셋 분할기 (Phase 2: `NRdump` Read-Only 로더 확장)
- `src/baselines/`: 공정 비교용 고전 채널 추정기 (`LS` + 보간, 학습 구간 표본 공분산 기반 `Plug-in/Mismatched 2D-LMMSE`, `1D-LMMSE`, 그리고 이론적 하한 참고치인 `Per-frame/Population Oracle LMMSE`)
- `src/models/`: PyTorch 네이티브 **A-MMSE** (`Two-Stage Attention Encoder`: Frequency Encoder + Temporal Encoder, 메모리 효율화 `ResidualFC` 디코더, Global-token / Shared / Per-sample / Hybrid 필터 모드), **RA-A-MMSE** (고정 $\mathbf{W}_{\mathrm{A\text{-}MMSE}}$ 기반 캐스케이드 $(\mathbf{U}_s, \mathbf{V}_s)$ 학습 및 SVD $\mathbf{A}\mathbf{B}^{\mathsf{T}}$ 분해), 향후 Phase 2 **Ridge-A-MMSE**
- `src/eval/`: NMSE (타겟 그리드 전체 및 PBCH 432 RE 구간), 추론 FLOPs/파라미터/런타임, SNR mismatch 강건성 평가 엔진
- `scripts/`: 데이터 생성, A-MMSE 학습(`train_ammse.py`), RA 모듈 학습(`train_ra.py`), Baseline 및 SNR sweep 평가 CLI 진입점
- `tests/`: 3GPP SSB/PBCH DM-RS 매핑·역회전, Sionna TDL 채널 및 분할 무결성, A-MMSE/RA-A-MMSE 필터 차원·선형 추론 일치성, Baseline 대비 단위·통합 테스트
- `pyproject.toml`, `.venv/`: `uv` 기반 Python 3.11 + PyTorch CUDA + Sionna 2.2+ 환경 (TensorFlow 미사용)

## 권장사항

- 사용자가 결정하지 않는 사항을 구현할 때 물어보기 (`/grill-me`)
- 코딩 할 때 `/orchestration` 이용해서 반복적인 코딩은 `Hydrogen(Medium)` (`--model gemini-4-hydrogen-medium`), lint/리뷰 역할은 `Neon(Medium)` (`--model gemini-4-neon-medium`) 등 `orca orchestration worker-start` 호출 시 `--model` 플래그로 역할별 모델을 명시적으로 전달하도록 지정하여 각 worker 에게 맞는 모델을 부여한다.
- Seed 는 기본적으로 42 고정.
- **SSB 비대칭 파일럿 구조 적응 시 주의사항**:
  - 원본 레포(`TaeJun1999/Attention-aided-MMSE`)는 PDSCH Type-A DM-RS ($N=72, M=14, L=72$, 심볼당 균일 36 파일럿, $x_p=1$) 기준이므로, SSB PBCH DM-RS ($N=240$, 타겟 심볼 $M \in \{3, 4\}$, $L=144$: 심볼 1·2·3에 각각 `60, 24, 60` 배치, QPSK Gold 시퀀스)에 맞게 다음을 반드시 준수한다.
  - **QPSK 역회전 파일럿 입력**: $\mathbf{r}_p = \mathbf{D}_p^{\mathsf{H}}\mathbf{y}_p = \mathbf{h}_p + \bar{\mathbf{z}}_p \in \mathbb{C}^{144}$ 형태로 알려진 파일럿 시퀀스를 역회전하여 입력한다.
  - **Two-Stage Attention 헤드 구성**: Frequency MHA 임베딩 차원은 $d_e = N = 240$으로 두고 헤드 수 $H_1$은 $240$의 약수(예: $60$, $48$, 또는 $24$)로 설정하며, Temporal MHA 임베딩 차원은 $d_p = NM \in \{720, 960\}$, 헤드 수 $H_2 = M \in \{3, 4\}$로 설정한다.
  - **메모리 효율화 디코더**: 원본 `AMMSE.py`의 $(2L \cdot NM) \to (2L \cdot NM)$ 완전 평탄화 Dense 방식을 $L=144, NM \in \{720, 960\}$에 그대로 적용하면 단일 층에 수백억 파라미터가 발생해 OOM이 일어나므로, 토큰별(token-wise) 또는 구조화된 Residual FC 디코더 설계를 확인 후 사용한다.

## 구현 목표 (단계별 로드맵)

- **핵심 목표**: [`TaeJun1999/Attention-aided-MMSE`](https://github.com/TaeJun1999/Attention-aided-MMSE.git) 및 `references/` 논문의 *Neural Filtering* 패러다임(추론 시 비선형 활성화 없이 단일 행렬-벡터 곱 $\hat{\mathbf{h}} = \mathbf{W}\mathbf{r}_p$ 수행)을 5G NR 초기 접속(DL Sync) **SSB 내 PBCH DM-RS 채널 추정**에 PyTorch + Sionna 2.2+ 기반으로 적용 및 검증한다.
- **Phase 1 (현재 집중 범위 — Clean CSI @ 간단한 3GPP TDL)**:
  - `1T1R (SISO)`, `OFDM 주파수 도메인(이상적 동기)`, `3GPP TDL (TDL-A~E, 3.5 GHz, 30 kHz SCS)`, 단일 고정 `PCI` ($v = \mathrm{PCI} \bmod 4$) 조건에서 실험 환경을 구축한다.
  - PBCH 심볼 그리드(`240×3 = 720 RE`, 심볼 1~3) 또는 전체 SSB 그리드(`240×4 = 960 RE`, 심볼 0~3)를 타겟으로 **A-MMSE**(Global-token 고정 필터 / Shared / Per-sample / Hybrid 모드, MSE 및 Huber loss 비교)와 **RA-A-MMSE**(배포 시점 랭크 $r$ 축소 $\mathbf{W}_{\mathrm{RA}} = \mathbf{A}\mathbf{B}^{\mathsf{T}}$)를 구현한다.
  - `LS`, `Plug-in/Mismatched 2D-LMMSE`, `1D-LMMSE`, `Oracle LMMSE`(이론적 하한 Reference) 대비 SNR별 NMSE, SNR mismatch 강건성, 추론 FLOPs/메모리 트레이드오프를 검증한다.
- **Phase 2 (향후 확장 — Noisy-Target 학습 및 실측 `NRdump` 확장)**:
  - `Ridge-A-MMSE` (`arXiv:2608.15945v1`): Clean CSI 없이 수신 파일럿과 Noisy 채널 샘플만으로 필터 Frobenius 정규화($\lambda \|\mathbf{W}_\theta\|_{\mathrm{F}}^2$) 및 고유값 클리핑 공분산 수축 Surrogate 타겟($\hat{\mathbf{h}}_{\mathrm{pre}}$)을 학습한다.
  - 다중 PCI ($v \in \{0, 1, 2, 3\}$), 다중 수신 안테나(`1T4R`), Time-domain 동기 오차(잔여 CFO/STO), 그리고 Read-Only `NRdump/` USRP B210 실측 SSB 데이터 평가로 확장한다.
- **USRP n78 SSB 동기·잔여 오차 하네스 기준 (`configs/usrp_n78_ssb_spec.json`)**:
  - `n78 (3.5 GHz)`, `SCS = 30 kHz (μ=1)`, `N_FFT = 512`, `f_s = 15.36 MS/s`, `T_s = 65.10 ns`, Normal CP `72` (0, 7번 심볼 `88`), SSB `240 SC (7.2 MHz)` + 양측 Guard `136 SC`.
  - **Step 1 (PBCH 채널 추정 단독 검증)**: `Residual STO = ±4 samples (±260.42 ns @ N_FFT=512, TS 38.133)`, `Residual CFO = ±350 Hz (±4.2 deg/sym, TS 38.101-1)` (`SCENARIO_PRESETS`: `tdl_b_usrp_n78_step1`, `tdl_d_usrp_n78_step1`). 통과 기준: `MIB CRC Pass (BLER <= 1%)`.
  - **Step 2 (전체 초기 탐색 통합 검증)**: 임의 시간 지연 + `Initial CFO = ±3~4 kHz` → PSS/SSS 동기화 후 `±4 samples / ±350 Hz` 이내 수렴 및 `MIB CRC Pass`.
  - **Low-SNR 경량 채널 추정 시뮬레이션 기준 (`configs/low_snr_lightweight_ce.json`)**:
    - 1차 목표 SNR 구간: `-6 ~ -2 dB` (MIB CRC waterfall 구간), 평가 그리드: `[-7, -6, -5, -4, -3, -2, -1, 0, 2] dB` (1 dB 조밀 스윕).
    - 동기 오차 조건 유지: `Residual STO = ±4 samples`, `Residual CFO = ±350 Hz (±4.2 deg/sym)`.
    - 실시간 예산: `500 µs` 슬롯 예산 기준 CPU 1-스레드 지연시간(`µs`), FLOPs, 파라미터, FP32 메모리(MB) 병행 평가.
    - 단계적 복호 로드맵: v1은 단일 버스트(20 ms) Polar SCL-8 CRC/BLER + NMSE/EVM, v2는 80 ms(4×20 ms) soft combining 및 RE별 CE 오차 분산 기반 LLR 보정으로 확장.
  - **`NRdump` 실측 후처리 파이프라인 및 주의사항**:
    - 처리 순서: ① `y_p` 추출 (PBCH DM-RS `L=144` RE, 심볼 1·2·3 각 `60, 24, 60`) → ② $\hat{h}_{\mathrm{LS}} = r_p = y_p \cdot x_p^*$ (QPSK 위상 제거 먼저, 정규화 전) → ③ 단일 스칼라 평균 전력 $P_{\mathrm{est}} = \frac{1}{L}\sum |r_p|^2$의 $\sqrt{P_{\mathrm{est}}}$로 `r_p`와 `y_d`를 **동시에** 정규화 (등화/LLR 계산 시 잡음 분산 $\sigma^2$도 동일 스케일로 정규화).
    - **금지**: 개별 심볼/부반송파별 $|r_p|$ 정규화 금지 (다중경로 페이딩 진폭 및 SNR 가중치 정보 소실 방지).
- 모든 설계·수식·하이퍼파라미터 결정 시 `references/` 내 논문 본문과 원본 레포 코드를 끝까지 대조하며, `references/`에 없는 외부 논문이 필요한 경우 Abstract만 보고 추측하지 않고 사용자에게 원본 논문을 요청한다.

## 금지 사항

- `NRdump/`(`*.dat`, `*.json`) 및 `references/` 내 원본 논문·에셋 파일을 직접 수정, 덮어쓰기, 삭제하지 않는다.
- Train/Validation/Test 분할 시 시간적으로 연속된 평가 구간이나 동일 채널 실현(`realization_id`)/동일 40ms 캡처에서 나온 샘플을 섞어 Data Leakage를 유발하지 않는다 (원 논문의 시간순 Test 분리 원칙 준수).
- 3GPP TS 38.211 `SSB`, `PBCH`, `PBCH DM-RS` 규격(특히 심볼 2 중앙 SSS 구간으로 인한 `60 + 24 + 60 = 144 RE` 비대칭 DM-RS 배치, QPSK Gold 시퀀스, `v = PCI mod 4` 오프셋)을 임의의 균일 파일럿으로 왜곡하지 않는다.
- Phase 1은 통제된 `1T1R` OFDM 도메인 3GPP TDL 및 고정 PCI로 단순화해 시작하되, 향후 다중 PCI·다중 채널·Phase 2 확장이 불가능하도록 매직 넘버를 모델 내부에 하드코딩하지 않는다 (그리드 크기 $N, M$, 파일럿 인덱스 $\mathcal{P}$, PCI 등을 설정 기반으로 주입).
- 논문의 Abstract만 보고 세부 수식이나 하이퍼파라미터를 추측하여 구현하지 않으며, 반드시 `references/`의 전문(수식·알고리즘)을 확인하거나 없는 논문은 사용자에게 원본을 요청한다.
- 전통적 채널 추정 기법(`LS`, `Plug-in/Mismatched 2D-LMMSE`, `1D-LMMSE`) 및 이론적 하한 참고치(`Oracle LMMSE` — 실용 경쟁 모델이 아닌 Lower-bound Reference로 명시)와의 공정한 비교 없이 단독 지표만으로 모델 성능을 평가하지 않는다.
