---
title: "수신 IQ 이진 Threshold 실험 구현 및 분석 종합 정리"
created: 2026-11-17
updated: 2026-11-20
scope: "experiments/threshold_quantized_iq, matlab/+nrssb, NRdump, NRdump/field_dump_01"
---

# 수신 IQ 이진 Threshold 실험 구현 및 분석 종합 정리

- **작성 기준일**: 2026-11-20 (실험 기간: 2026-11-17 ~ 2026-11-20)
- **관련 디렉터리**: [`experiments/threshold_quantized_iq`](../README.md), [`matlab/+nrssb`](../../../matlab/+nrssb), [`NRdump`](../../../NRdump)

---

## 1. 구현 변경 내역 (`experiments/threshold_quantized_iq`)

### 1.1 기존 구조의 한계 진단 (2026-11-17)
- 초기 구현은 구간 최대 전력 비율(`ThresholdPowerRatio`, `T = sqrt(rho * max(x.^2))`)을 사용했으나, 실측 `NRdump` 3사 캡처는 피크(`max ≈ 1.0`)와 실제 샘플 분포(`kt`: `I_rms=0.04400, I_mad=0.00610`; `lgu`: `I_rms=0.05887, I_mad=0.00790`; `skt`: `I_rms=0.06444, I_mad=0.00565`) 간 격차가 매우 큼.
- 결과적으로 `rho = 0.05`만 되어도 `T ≈ 0.2236` (상위 1% 부근)까지 점프해 `0` 주변의 미세 offset 민감도를 관측할 수 없었고(`rho >= 0.25` 전부 `0/2` 실패), 양(`+`)의 threshold만 허용하는 한계가 있었음.

### 1.2 개선 구현 내역 (2026-11-17)
1. **부호 있는 고정 진폭 offset (`fixed`) 추가**
   - `T`를 정규화 IQ(`int16 / 32768`)에 직접 적용 (`x >= T → +1`, `x < T → -1`), 기본 `sweep` 범위를 `(-20:2:20)/1000` (`-0.02 : 0.002 : 0.02`)으로 변경 (`+tqiq/default_config.m`, `+tqiq/quantize_iq.m`, `+tqiq/make_cases.m`).
2. **축별 MAD 배수 (`mad`) 및 `compare` 모드 추가**
   - 각 20 ms 구간에서 축별 중앙값 절대 편차 `MAD(x) = median(|x - median(x)|)`를 구하고 `T_I = k * MAD(I)`, `T_Q = k * MAD(Q)`로 적용 (`k = -3.0 : 0.25 : 3.0`, `(-12:1:12)/4`).
   - `run_threshold_experiment("compare")`로 `kt`, `skt`, `lgu` 3사에 대해 `none` + `fixed`(21) + `mad`(25)를 동일 실행에서 비교(`+tqiq/run.m`, `+tqiq/plot_results.m`, `+tqiq/plot_comparison.m`).
   - 자동화 테스트 [`tests/test_threshold_quantized_iq.m`](../tests/test_threshold_quantized_iq.m) 갱신 및 검증 완료 (**8 Passed, 0 Failed**, 8.0025 s).
3. **스펙트로그램 시각화 함수 추가 (2026-11-19)**
   - [`+tqiq/plot_spectrogram.m`](../+tqiq/plot_spectrogram.m) 추가: `NRdump` 기본 캡처와 `CaptureDirectory` 기반 외부 캡처(`NRdump/field_dump_01` 등), 그리고 양자화(`Threshold`) 전/후 스펙트로그램 출력 지원.

---

## 2. 고정 진폭 vs MAD 배수 비교 실험 결과 (2026-11-17)

- **실행 산출물**: `results/threshold_quantized_iq/20261117_034434_432_kt-skt-lgu_compare/` (`summary.csv`, `trials.csv`, `crc_summary.png`, `comparison_summary.png`)
- **단독 KT `sweep` 실행**: `results/threshold_quantized_iq/20261117_032537_491_kt_sweep/`

### 2.1 요약 표 (`40 ms` 캡처당 `20 ms` 2윈도우, 총 282 trials)
- **고정 진폭 (`fixed`, `T = -0.02 : 0.002 : 0.02`)**
  - `KT`: `2/2` PASS `[-0.006, +0.002]`, `1/2` PASS `{+0.004, +0.006}`, `|T| >= 0.008` 모두 실패
  - `LGU`: `2/2` PASS `[-0.006, 0.000]`, `1/2` PASS `{+0.002, +0.004, +0.006}`, `|T| >= 0.008` 모두 실패 (단 `T=-0.006`, `+0.006`은 비목표 셀/빔 통과로 `TargetCRCPassCount=0`)
  - `SKT`: `2/2` PASS `[-0.006, +0.004]`, `1/2` PASS `{+0.006}`, `|T| >= 0.008` 모두 실패
- **축별 MAD 배수 (`mad`, `T = k * MAD`, `k = -3.0 : 0.25 : 3.0`)**
  - `KT` (`MAD ≈ 0.00609 / 0.00638`): `2/2` PASS `[-1.00, +0.50]`, `1/2` PASS `{+0.75, +1.00}`
  - `LGU` (`MAD ≈ 0.00792 / 0.00816`): `2/2` PASS `[-0.50, 0.00]`, `1/2` PASS `{-0.75, +0.25, +0.50, +0.75}`
  - `SKT` (`MAD ≈ 0.00571 / 0.00595`): `2/2` PASS `[-1.00, +0.75]`, `1/2` PASS `{-1.25, +1.00}`

### 2.2 핵심 해석
- 두 방식 모두 **`+1` 출력 비율(`MeanPositiveFraction`)이 대략 `0.23 ~ 0.79` (약 25:75 ~ 75:25) 범위를 벗어나면** 상관 직교성이 붕괴하여 CRC PASS가 실패함.
- `LGU`의 `k` 허용 폭이 좁게 나온 이유는 `LGU`의 원 신호 `MAD`(`~0.0080`)가 `KT`/`SKT`보다 커서 `k = ±1.00`에서 이미 절대 진폭 `±0.008`에 도달해 `+1/-1` 비율이 임계치를 넘었기 때문임.

---

## 3. LGU 다중 빔 / 인접 셀 검출 원인 분석 (2026-11-19)

- **원인**: 2차 후보 재탐색 루프가 아니라, [`nrssb.search`](../../../matlab/+nrssb/search.m)가 최대 32개 PSS 후보에 대해 `jointScore = PSSScore * SSSScore` 1등만 고르는 구조에서 **1-bit 양자화의 진폭 평탄화(hard-limiting)로 순위가 뒤바뀐 것**.
- **`trials.csv` 및 원본 Window 2 직접 디코딩 검증**:
  1. **원본 목표 셀/빔**: `PCI 960, SSB 4`, `TimingOffsetSamples = 99,463`, `CFO = -3464.99 / -3799.56 Hz`
  2. **같은 기지국 다른 빔**: `PCI 960, SSB 0`, `TimingOffsetSamples = 68,744` (`99,463` 대비 `-30,719` 샘플 `≈ -1.000 ms`, Case C 2슬롯 간격), `CFO = -3711 ~ -4157 Hz` (원본 W2 직접 검증 시 `CRC=0` PASS)
  3. **실제 다른 인접 셀 (`W2 hard_fixed_t-0.0060`)**: `PCI 429, SSB 6`, `TimingOffsetSamples = 114,823` (`99,463` 대비 `+15,360` 샘플 `= +0.500 ms`, Case C 1슬롯 간격), 양자화 추정 `CFO = -2533.62 Hz` (원본 W2 직접 검증 시 `PSS=0.8042, SSS=0.4755, CFO=-3318.35 Hz, CRC=0` PASS 확인)

---

## 4. 현재 시스템의 CFO 추정 · 채널 추정 및 1-bit 적합성 (2026-11-19)

### 4.1 알고리즘 명세
- **CFO 추정** ([`nrssb.core_estimate_cfo`](../../../matlab/+nrssb/core_estimate_cfo.m)):
  - 별도의 PSS 정수배 CFO 탐색이 아니라, SSB 4개 심볼의 단일 CP 상관값(`cpCorrelation`)으로부터 `measuredPhaseHz`를 계산한 뒤 `CoarseCFOHz = -15000:2500:15000` 격자 최근접점 `coarseHz`를 빼고 잔여 위상 `residualHz`를 다시 더해 `cfoHz = coarseHz + residualHz`로 추정 (추정 가능 범위: `[-15 kHz, +15 kHz)`, Fractional CFO 영역).
- **채널 추정** ([`nrssb.estimate_ls_interpolation`](../../../matlab/+nrssb/estimate_ls_interpolation.m)):
  - PBCH DM-RS 기반 `LS + interpolation` (주파수 축 선형 보간 + 끝단 최근접 파일럿 유지, 시간 축 4개 SSB 심볼 선형 보간/외삽).
  - 잡음 분산은 `nrChannelEstimate(..., 'AveragingWindow', [0 1])`로 추정 후 `nrEqualizeMMSE` 및 `nrPBCHDecode`/`nrBCHDecode`(`ListLength=8`) 수행.
- **MathWorks 레퍼런스 대비 차이**: [NR Cell Search and MIB and SIB1 Recovery](https://www.mathworks.com/help/examples/5g/NRCellSearchMIBAndSIB1RecoveryExample.html)와 달리 PSS 기반 정수배 CFO 보정 및 SIB1 복구 단계 없이 PBCH CRC PASS까지 평가.

### 4.2 NR SSB Burst 적합성 및 복잡도 평가
- **초기 접속**: QPSK + 저부호율 Polar 코드 특성상 `T ≈ 0` 근처(`±1·MAD` 이내)에서는 1-bit(`+1/-1`)로도 CRC PASS 동작 가능. 단, 진폭 정보 소실로 **RSRP 기반 최적 빔 선택에는 부적합**하며 DC offset(`+1/-1` 불균형)에 매우 민감.
- **복잡도**: 고정 `T = 0` 기반 1-bit 비교기 + XNOR/가감산 PSS 상관기는 하드웨어 프론트엔드 복잡도와 비트폭(`32 bit → 2 bit`)을 크게 줄여주지만, `MAD` 계산(`O(N log N)` 정렬)을 실시간에 넣으면 복잡도가 역전되므로 `MAD`는 오프라인 비교 기준으로만 적합.

---

## 5. 스펙트로그램 및 신호 물리 분석 (2026-11-19 ~ 2026-11-20)

- **생성된 스펙트로그램**:
  - 기존 `NRdump` 40 ms 3사: `results/threshold_quantized_iq/spectrograms/nrdump_spectrograms_40ms.png`
  - [`NRdump/field_dump_01`](../../../NRdump/field_dump_01) 40 ms 3사: `results/threshold_quantized_iq/spectrograms/field_dump_01_spectrograms_40ms.png` (`KT PCI 325 SSB 1`, `SKT PCI 508 SSB 1 @ -2.88 MHz`, `LGU PCI 429 SSB 2 @ +0.72 MHz`)
- **KT/SKT(1개) vs LGU(다중) SSB 개수 차이 원인**:
  - 직접 원인은 NSA/SA 모드 자체가 아니라 **기지국의 `ssb-PositionsInBurst` 빔포밍 구성 및 수신 지점에서의 빔 패턴 감쇠 차이**임 (참고로 `logSKT.txt`는 `Cell is barred` NSA 전용 셀, `logLG.txt`는 `SIB1 decoded` SA 지원 셀임을 확인).
- **스펙트로그램 주파수 축 번짐/세로줄의 수학적 원인**:
  - **CFO는 원인이 아님**: $x(t)e^{j2\pi\Delta f t} \leftrightarrow X(f - \Delta f)$에 의해 평행 이동만 유발하며, 실측 CFO `~4 kHz`는 `30 kHz` FFT bin의 `0.13` bin 수준.
  - **실제 원인**: ① STFT 유한 윈도우(`hann(1024)`)가 심볼/버스트 On-Off 경계를 자르며 생기는 스펙트럼 누설($X * W$) 및 짧은 지속시간 버스트의 $\Delta t \cdot \Delta f$ 확장, ② `SKT` 일부 구간의 ADC 클리핑(`peak_int16=32768`, `clipping_ratio=1.8e-5`)에 의한 비선형 IMD 확산, ③ SSB(7.2 MHz)보다 넓은 상용 기지국 트래픽/제어 대역폭.

---

## 6. 향후 실측 덤프 수집 권장 Case
1. **장기 연속(200~400 ms) 또는 다회 반복 덤프** (현재 40 ms = 2윈도우의 통계적 한계 극복)
2. **전계 강도(SNR) 단계별** (강전계 / 중전계 / 약전계·셀 경계 또는 RX Gain 단계 하향)
3. **트래픽 부하별** (저트래픽 유휴 시간 vs 풀 버퍼 다운로드 중)
4. **ADC Gain Backoff별** (포화 없는 clean 캡처 vs clipping 발생 캡처)
5. **다중 셀 경합 / 도심 다중경로(Delay Spread) / 이동(Doppler·CFO) / DC offset 변화 Case**
