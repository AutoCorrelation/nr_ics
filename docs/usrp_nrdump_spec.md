# USRP n78 SSB 하네스, Low-SNR 시뮬레이션 및 `NRdump` 후처리 규격

본 문서는 [AGENTS.md](../AGENTS.md)에서 분리된 **온디맨드 상세 문서**로, USRP n78 잔여 동기 오차 검증 기준, Low-SNR 경량 채널 추정 시뮬레이션 기준, 그리고 `NRdump` 실측 후처리 파이프라인을 정의한다.

## 1. USRP n78 SSB 동기·잔여 오차 하네스 기준 (`configs/usrp_n78_ssb_spec.json`)

- **PHY 파라미터**:
  - 대역/중심주파수: `n78 (3.5 GHz)`
  - 부반송파 간격: `SCS = 30 kHz (μ=1)`
  - FFT / 샘플링: `N_FFT = 512`, `f_s = 15.36 MS/s`, `T_s = 65.10 ns`
  - CP 길이: Normal CP `72` (0, 7번 심볼 `88`)
  - 점유 대역: SSB `240 SC (7.2 MHz)` + 양측 Guard `136 SC`
- **Step 1 (PBCH 채널 추정 단독 검증)**:
  - `Residual STO = ±4 samples (±260.42 ns @ N_FFT=512, TS 38.133)`
  - `Residual CFO = ±350 Hz (±4.2 deg/sym, TS 38.101-1)`
  - `SCENARIO_PRESETS`: `tdl_b_usrp_n78_step1`, `tdl_d_usrp_n78_step1`
  - 통과 기준: `MIB CRC Pass (BLER <= 1%)`
- **Step 2 (전체 초기 탐색 통합 검증)**:
  - 임의 시간 지연 + `Initial CFO = ±3~4 kHz` → PSS/SSS 동기화 후 `±4 samples / ±350 Hz` 이내 수렴 및 `MIB CRC Pass`

## 2. Low-SNR 경량 채널 추정 시뮬레이션 기준 (`configs/low_snr_lightweight_ce.json`)

- **SNR 범위**:
  - 1차 목표 SNR 구간: `-6 ~ -2 dB` (MIB CRC waterfall 구간)
  - 평가 그리드: `[-7, -6, -5, -4, -3, -2, -1, 0, 2] dB` (1 dB 조밀 스윕)
- **동기 오차 조건 유지**: `Residual STO = ±4 samples`, `Residual CFO = ±350 Hz (±4.2 deg/sym)`.
- **실시간 예산**: `500 µs` 슬롯 예산 기준 CPU 1-스레드 지연시간(`µs`), FLOPs, 파라미터, FP32 메모리(MB) 병행 평가.
- **단계적 복호 로드맵**:
  - **v1**: 단일 버스트(20 ms) Polar SCL-8 CRC/BLER + NMSE/EVM.
  - **v2**: 80 ms(4×20 ms) soft combining 및 RE별 CE 오차 분산 기반 LLR 보정으로 확장.

## 3. `NRdump` 실측 후처리 파이프라인 및 주의사항

- **처리 순서**:
  1. `y_p` 추출 (PBCH DM-RS `L=144` RE, 심볼 1·2·3 각 `60, 24, 60`).
  2. $\hat{h}_{\mathrm{LS}} = r_p = y_p \cdot x_p^*$ (QPSK 위상 제거 먼저, 정규화 전).
  3. 단일 스칼라 평균 전력 $P_{\mathrm{est}} = \frac{1}{L}\sum |r_p|^2$의 $\sqrt{P_{\mathrm{est}}}$로 `r_p`와 `y_d`를 **동시에** 정규화 (등화/LLR 계산 시 잡음 분산 $\sigma^2$도 동일 스케일로 정규화).
- **금지 사항**:
  - 개별 심볼/부반송파별 $|r_p|$ 정규화 금지 (다중경로 페이딩 진폭 및 SNR 가중치 정보 소실 방지).
