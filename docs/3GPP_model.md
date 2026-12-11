## 3.5 GHz band (PBCH 채널 추정·복조 단독 평가)

| **파라미터** | **권장 설정값** | **설정 근거** |
| :--- | :--- | :--- |
| **반송파 주파수 / SCS** | **3.5 GHz (n78, TDD) / 30 kHz** | n78은 TDD이며 30 kHz SCS에서 10~100 MHz 대역폭 지원 (TS 38.101-1). SSB Case C (TS 38.213) |
| **FFT 크기 / 샘플링** | **1024**, fs = 30.72 MHz (1 sample ≈ 32.55 ns) | 30 kHz × 1024 = 30.72 MHz. SSB 점유 대역(240 SC, 7.2 MHz)을 충분히 수용하는 구현 가정 |
| **안테나 구성 (Tx/Rx)** | **1T4R** (Main), **1T2R / 1T1R** ((e)RedCap 비교) | n78 UE는 최소 4Rx 요구, (e)RedCap은 1~2Rx 허용 (TS 38.101-1 7.2). PBCH 단일 포트(Port 4000) 전송 (TS 38.211). CDL 시 32/64 TXRUs 단일 빔 적용 (시뮬레이션 가정) |
| **채널 모델** | **CDL-C** (Main, NLOS), **CDL-D** (LOS 비교) | TR 38.901 7.7.1 (CDL-A/B/C: NLOS, CDL-D/E: LOS) |
| **Delay Spread** | **300 ns (Long)**, **100 ns (Nominal)** | TR 38.901 Table 7.7.3-1. 300 ns는 UMa NLOS 중앙값(2~6 GHz에서 363 ns)과 근접. 300 ns에서 DMRS 주파수 간격(4 SC = 120 kHz) 보간 성능 차이 검증 |
| **단말 속도 (UE Speed)** | **3 km/h, 30 km/h, 120 km/h** | 보행자(3), 도심 차량(30), 고속 이동(120) 환경의 시간/주파수 보간 검증 (시뮬레이션 가정) |
| **잔여 CFO** | **기지국 ±0.05 ppm (±175 Hz) / 단말 ±0.1 ppm (±350 Hz)**, 각각 독립 uniform 분포. stress: 단말 ±0.5 ppm (±1750 Hz) | BS: Wide Area BS 주파수 오차 ±0.05 ppm (TS 38.104 Table 6.5.1.2-1). UE: 수신 반송파 대비 ±0.1 ppm (TS 38.101-1 6.4.1). 두 값은 동기 후 추적 정확도 기준이므로 PSS/SSS 추정 후 잔여 CFO는 **시뮬레이션 가정**으로 사용 |
| **잔여 STO** | **±0.13 ~ ±0.26 μs** (**±4 ~ ±8 samples** at 1024-FFT, $f_s=30.72\text{ MHz}$), 학습 시 연속 양방향 `Uniform[-8, +8] samples` (`early < 0` / `late > 0`) | 하향링크(DL) PSS/SSS 1차 동기 후 남은 수신 잔여 타이밍 오차(downlink residual STO) 기준. TS 38.133 Table 7.1.2-1의 $T_e = 8\cdot 64\cdot T_c \approx 0.26\,\mu\text{s}$ (8 samples)는 UE 상향(UL) 전송 타이밍 오차 한계이며 하향 PBCH 수신 STO 규격 한계가 아님을 구분하며, 하향링크 초기 동기 잔여 오차 수준인 $\pm 4 \sim \pm 8\text{ samples}$ ($\pm 0.13 \sim \pm 0.26\,\mu\text{s}$)를 시뮬레이션 가정으로 사용 |
| **CP / ISI 처리** | Normal CP $\approx 2.34\,\mu\text{s}$ (`72 samples` at 30.72 MHz, SSB Case C symbols). STO 부호(`early < 0`: CP 내부 앞당김 / `late > 0`: 후속 심볼 방향 지연)와 시간영역 CP 초과 ISI 및 시간영역 CFO ICI 포함 | `CDL-C 300 ns` 최대 정규화 지연 `8.6523` ($\approx 2.60\,\mu\text{s}$, `-22.8 dB` 탭)이 Normal CP(`2.34 μs`)를 초과하며, `early STO -0.26 μs (-8 samples)` 시 전방 CP 여유가 `2.08 μs`로 줄어 말단 지연 탭에 의한 선행 심볼 ISI가 증가하고 `late STO +0.26 μs (+8 samples)` 시 FFT 윈도우가 후속 심볼로 진입하여 직접적인 후행 심볼 ISI가 발생 (TR 38.901 Table 7.7.1-3) |
| **PBCH / DMRS 구조** | **56-bit Polar** (페이로드 32 + CRC 24, N = 512, E = 864) / **DMRS 4 SC 간격 (subcarrier 4m+v, RB당 3 RE, 1/4 밀도)**, Gold 시퀀스 | TS 38.212 (PBCH 부호화), TS 38.211 (PBCH DMRS 매핑). SCL List 8은 수신기 **구현 가정** |
| **평가 SNR 범위** | **-12 dB ~ +2 dB (0.5 dB 간격)**, 목표 **BLER 1%** (10%는 보조), 1T1R 학습 SNR 집중 구간 **`-15 ~ +10 dB`** | 4Rx 기준 1% BLER 지점을 중심으로 1T2R·1T1R 구간까지 포괄. SNR 정의: active SSB RE당 평균 Rx SNR ($E_s/N_0$, ortho 1024-FFT 기준 시간영역 샘플당 노이즈 분산 $\sigma_w^2 = 10^{-\text{SNR}_{\text{dB}}/10}$) |

## 7 GHz band (PBCH 채널 추정·복조 단독 평가)

| **파라미터** | **권장 설정값** | **설정 근거 (7 GHz / 3GPP 표준)** |
| :--- | :--- | :--- |
| **반송파 주파수 / SCS** | **7 GHz (TDD) / 30 kHz** | 6GR 상향 중대역(~7 GHz) TDD 커버리지 평가 표준 부반송파 간격 |
| **FFT 크기 (FFT Size)** | **1024** ($f_s = 30.72\text{ MHz}$) | 기고문(R1-2609309) 기준 레퍼런스 FFT 크기 ($1\text{ sample} \approx 32.55\text{ ns}$) |
| **안테나 구성 (Tx/Rx)** | **1T4R** (TDL), **128 TXRUs (1-Beam) / 4Rx** (CDL) | 3GPP 6GR 7 GHz Outdoor Combination 1 및 단일 포트 PBCH 전송 기준 |
| **채널 모델** | **CDL-C** (Main), **TDL-C** (비교) | 3GPP 6GR 초기 접속 링크 레벨 시뮬레이션(LLS) 공통 평가 기준 |
| **Delay Spread** | **300 ns** | 7 GHz 환경의 다중 경로 지연 확산 평가 기준 (TR Table A.7-1) |
| **단말 속도 (UE Speed)** | **3 km/h, 120 km/h** | 저속(3) 및 고속 이동(120) 환경 커버리지 검증 |
| **잔여 CFO (채널 추정 시)** | **기지국 ±0.05 ppm / 단말 ±0.1 ppm** | 3GPP 6GR 비초기 동기화(Non-initial) 단계 잔여 주파수 오차 표준 가정 |
| **잔여 STO (채널 추정 시)** | **±0.065 ~ ±0.52 μs** (1024-FFT 기준 **±2 ~ ±16 samples**) | 단일 SSB 내 PBCH DMRS 주파수 축 보간 성능을 결정짓는 잔여 타이밍 오차 기준 |
| **PBCH / DMRS 구조** | **56-bit Polar** / **Comb-4 DMRS** | 32-bit 페이로드 + 24-bit CRC, Polar 부호(SCL List 8), 1/4 밀도 DMRS (6GR PBCH LLS 합의 기준) |
| **평가 SNR 범위** | **-12 dB ~ -2 dB** (1 dB 간격) | 단일 PBCH(No combining) 및 4Rx 기준 1% BLER 목표 구간(약 -6 dB 부근, 기고문 Fig. 29 참조) 정밀 판독 |
