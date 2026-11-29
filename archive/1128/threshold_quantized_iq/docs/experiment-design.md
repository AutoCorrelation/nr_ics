# 실험 설계: 수신 IQ 이진 Threshold와 PBCH CRC

## 목적과 범위

저장된 수신 복소 IQ의 실수부 I와 허수부 Q에 Threshold hard decision을 적용한 뒤, 초기 동기화와 PBCH CRC PASS 여부를 평가합니다. 각 IQ 축의 출력은 `+1` 또는 `-1`입니다.

실험 입력에 재밍, AWGN, 인위적 채널, 이득 변화, DC offset, ADC clipping을 추가하지 않습니다. 수신 파일은 수정하지 않고 읽기 전용 입력으로 사용합니다.

## 입력 및 처리 순서

기본 입력은 `NRdump/kt_40ms.dat`와 `NRdump/kt_40ms.json`입니다. IQ는 little-endian interleaved int16 형식으로 읽고 `/32768`을 적용해 double로 변환합니다. 기본 설정은 40 ms를 겹치지 않는 20 ms 구간 두 개로 나눕니다.

```text
원본 IQ 및 메타데이터
  → I/Q 복원 및 double 변환
  → 20 ms 구간별 이진 Threshold 적용
  → SSB 주파수 이동 및 PSS/SSS/timing/CFO 탐색
  → PBCH DM-RS 기반 SSB index 탐색
  → 채널 추정, 등화, BCH 복호화
  → PCI, SSB index, CRC 결과 기록
```

Threshold 처리가 끝난 뒤 기존 수신기에서 SSB 중심 주파수 이동과 동기화를 수행합니다. 동기화 결과는 입력마다 독립적으로 추정합니다.

## 이진 결정 규칙

각 축의 입력 샘플 `x`와 Threshold `T`에 대해 다음 비교를 적용합니다.

| 조건 | 출력 |
| --- | --- |
| `x >= T` | `+1` |
| `x < T` | `-1` |

`ThresholdTypes`에 따라 두 가지 방식으로 `T_I`, `T_Q`를 결정합니다.

1. **`fixed` (고정 진폭 offset)**: `/32768`로 정규화된 `I`, `Q` 진폭에 직접 고정값 적용 (`T_I = T_Q = T`)
2. **`mad` (축별 MAD 배수)**: 각 20 ms 구간의 축별 중앙값 절대 편차 `MAD(x) = median(|x - median(x)|)`에 배수 `k`를 곱해 적용 (`T_I = k * MAD(I)`, `T_Q = k * MAD(Q)`)

```text
q_I = +1 if I >= T_I, else -1
q_Q = +1 if Q >= T_Q, else -1
```

`T=0` (`k=0`)은 부호에 따른 hard decision입니다. `fixed`에서는 `-0.02:0.002:0.02`, `mad`에서는 `-3.0:0.25:3.0`을 sweep하여 0 주변의 음/양 미세 offset에 따른 `+1/-1` 비율 변화와 CRC PASS 민감도를 비교합니다. 구간별 신호를 정규화하거나 DC를 제거하지 않습니다.

## 실행 계획

| 모드 | 대상 사업자 / ThresholdTypes | KT / 전체 기본 시도 수 |
| --- | --- | ---: |
| `baseline` | `kt` / 원본 IQ만 처리합니다. | 2 / 2 |
| `quick` | `kt` / `fixed`: `[-0.02 -0.01 0 0.01 0.02]` | 12 / 12 |
| `sweep` | `kt` / `fixed`: `(-20:2:20)/1000` | 44 / 44 |
| `compare` | `["kt" "skt" "lgu"]` / `fixed` 21개 + `mad` `(-12:1:12)/4` 25개 + `none` | 94 / 282 |

시도 수는 구간 수와 처리 조건 수를 곱해 계산합니다. 기본 40 ms 파일에는 20 ms 구간이 두 개 있습니다. 다른 입력 길이나 구간 길이를 설정하면 시도 수도 달라집니다.

## 수신기와 지표

기본 채널 추정기는 `LS + interpolation`입니다. PBCH DM-RS로 SSB index 가설과 잡음 분산을 추정한 뒤 기존 `nrssb.decode` 수신 체인을 사용합니다. 양자화 후 추정한 잡음 분산은 순수 열잡음 전력으로 해석하지 않습니다.

각 시도는 `CRCPass`, 목표 PCI/SSB index 일치 여부, 동기화 결과, timing, CFO, 축별 전력과 Threshold, `+1` 출력 비율을 저장합니다. 동기화 실패도 시도 수 분모에 포함합니다. CRC 실패와 목표 셀 불일치는 별도로 기록합니다.

## 해석 한계

기본 결과는 하나의 실측 파일에서 선택한 SSB를 두 개의 시간 구간으로 검사합니다. `2/2 PASS`는 해당 파일의 두 구간에서 성공했다는 뜻입니다. 독립적으로 수집한 여러 RF 표본의 수신 성공 확률을 뜻하지 않습니다. 한 구간에서 수신기가 선택한 SSB 하나를 복호화하며 모든 beam을 각각 검사하지 않습니다.
