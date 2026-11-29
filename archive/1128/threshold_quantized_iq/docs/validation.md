# 실험 실행 기록

## 실행 환경

- MATLAB R2026a
- 5G Toolbox
- 입력: `NRdump/kt_40ms.dat`, `NRdump/lgu_40ms.dat`, `NRdump/skt_40ms.dat` (+ 각 `.json`)
- 입력 길이: 40 ms, 30.72 Msps (20 ms 윈도우 2개/사업자)

## 실행 결과 (`compare` 모드: 고정 진폭 vs MAD 배수)

`run_threshold_experiment("compare")`를 실행해 3개 사업자(`kt`, `skt`, `lgu`)에서 원본(`none`), 고정 진폭(`-0.02 : 0.002 : 0.02`), 축별 MAD 배수(`-3.0 : 0.25 : 3.0`) 총 282개 시도를 비교했습니다.

### 1) 고정 진폭 (`fixed`, `T = -0.02 : 0.002 : 0.02`) 요약

| 사업자 | `2/2` CRC PASS 범위 | `1/2` CRC PASS 범위 | `0/2` 실패 범위 | 비고 |
| --- | --- | --- | --- | --- |
| `kt` | `-0.006 ~ +0.002` | `+0.004, +0.006` | `T <= -0.008`, `T >= +0.008` | 모든 PASS가 목표 PCI `325` / SSB `1` 일치 |
| `lgu` | `-0.006 ~ 0.000` | `+0.002 ~ +0.006` | `T <= -0.008`, `T >= +0.008` | `T=-0.006`, `+0.006`은 다른 셀 CRC PASS (`TargetCRCPassCount=0`) |
| `skt` | `-0.006 ~ +0.004` | `+0.006` | `T <= -0.008`, `T >= +0.008` | 모든 PASS가 목표 셀 일치 |

### 2) 축별 MAD 배수 (`mad`, `T = k * MAD`, `k = -3.0 : 0.25 : 3.0`) 요약

| 사업자 | 관측 평균 MAD (`I / Q`) | `2/2` CRC PASS 범위 (`k`) | `1/2` CRC PASS 범위 (`k`) | `0/2` 실패 범위 (`k`) |
| --- | --- | --- | --- | --- |
| `kt` | `0.00609 / 0.00638` | `-1.00 ~ +0.50` | `+0.75, +1.00` | `k <= -1.25`, `k >= +1.25` |
| `lgu` | `0.00792 / 0.00816` | `-0.50 ~ 0.00` | `-0.75`, `+0.25 ~ +0.75` | `k <= -1.00`, `k >= +1.00` |
| `skt` | `0.00571 / 0.00595` | `-1.00 ~ +0.75` | `-1.25, +1.00` | `k <= -1.50`, `k >= +1.25` |

### 산출물 경로

- 3사 비교 실행: `results/threshold_quantized_iq/20261117_034434_432_kt-skt-lgu_compare/` (`trials.csv`, `summary.csv`, `results.mat`, `config.json`, `sources.json`, `crc_summary.png`, `comparison_summary.png`)
- 이전 KT 고정 진폭 단독 실행: `results/threshold_quantized_iq/20261117_032537_491_kt_sweep/`

이 결과는 각 사업자 1개 40 ms 캡처의 두 구간을 요약한 값이며, 독립 표본 기반 수신 성공 확률로 해석하지 않습니다.

## 자동화 테스트 상태

실행 명령:

```matlab
rehash; clear functions; runtests('C:\workspace\nr_ics\experiments\threshold_quantized_iq\tests\test_threshold_quantized_iq.m')
```

- 결과: **8 Passed, 0 Failed, 0 Incomplete** (8.0025 s)
