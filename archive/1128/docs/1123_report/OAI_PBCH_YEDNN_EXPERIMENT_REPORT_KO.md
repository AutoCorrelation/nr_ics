# 5G NR PBCH YeDNN 채널 추정기의 OpenAirInterface 5G 통합 및 실신호(USRP B210) 검증 보고서

**작성일:** 2026-11-24  
**구현 위치:** [`c_oai/`](.) 및 OpenAirInterface 5G (`oai5g`, [`build_yednn/`](../build_yednn))  
**비교 기준:** OAI 기존 PBCH 채널 추정기(144-pilot `int16` LS + 1D 16-tap 선형 보간 FIR 필터 `filt16a`) vs. 2D 딥러닝 채널 추정기(`YeDNN`)

---

## 1. 핵심 요약 (Executive Summary)

1. **OAI 수신 파이프라인 통합 및 상용망 호환성 버그 해결**
   - `PyTorch` 의존성 없는 순수 C99 MLP(`288 -> 500 -> 250 -> 120 -> 1944`, `535,094` `float32` 파라미터) 추론 엔진을 OAI UE의 **초기 동기(`nr_initial_sync`)**, **연속 트래킹(`phy_procedures_nr_ue`)**, **유닛 시뮬레이터(`nr_pbchsim`)**에 환경변수(`OAI_PBCH_YEDNN=1`) 기반으로 통합했습니다.
   - 상용 기지국 실신호 검증 과정에서 OAI 기존 트래킹 루프의 2가지 버그(**Half-frame 비트 미반영**, **`Lmax=8`에서의 잘못된 DMRS `n_hf` 인덱스**)를 발견·수정해, 기존 FIR과 YeDNN 모두 상용 LG U+ 셀(`PCI 960`)에서 정상 동작하도록 복구했습니다.

2. **AWGN 시뮬레이션 성능 개선 (`nr_pbchsim`, `OAI_RNGSEED=20261124`)**
   - **PBCH-Only (`106 PRB, NID=2`):** 동일 BLER 기준 기존 `filt16a` 대비 **10% BLER에서 약 3.9 dB**, **0% 오류 도달점(`-13.0 dB` vs. `-9.8 dB`)에서 약 3.2 dB**의 SNR 이득을 달성했습니다.
   - **초기 동기 포함 (`+8 kHz CFO`):** **50% BLER 기준 약 2.1 dB** 이득을 확인했으며, `-13.5 dB` 이하 초저SNR 구간에서는 PSS/SSS 초기 동기 검출 실패가 전체 성능의 하한(floor)을 결정함을 확인했습니다.

3. **USRP B210 상용망(LG U+ 3.450 GHz) 실시간 OTA 수신 성능**
   - 고이득(`HW 18~49 dB`, `RSRP 25~53 dB/RE`) 구간에서는 두 방식 모두 **100.00% PBCH CRC 통과 및 `SIB1` 디코딩**을 달성했습니다.
   - 저이득·저신호강도(`HW 0~10 dB`, `RSRP 10~18 dB/RE`) 구간에서는 기존 FIR이 `--ue-rxgain 56`에서 **75.96%**, `52`에서 **0.72%**, `44~48`에서 **0.00%**로 급락한 반면, YeDNN은 `--ue-rxgain 52` 이상 **100.00%**, `44~48`에서도 **61.79% ~ 84.64%**의 복조 성공률을 유지했습니다.

4. **연산 지연시간 및 실시간성 (`i9-12900KS`)**
   - 고클럭 고립 벤치마크 기준 PBCH 채널 추정 커널은 FIR **0.61 µs** vs. YeDNN **38.35 µs**(약 63배, MLP 계층이 ~82% 차지)로, 전체 PBCH 슬롯 처리 시간은 **8.11 µs vs. 46.01 µs**(`+37.9 µs`)입니다.
   - 반면 OS 전력 관리(`powersave`)와 20 ms 주기 캐시 콜드 미스가 동반된 라이브 `nr-uesoftmodem` 실측에서는 양쪽 모두 약 4.5배 느려져 YeDNN 채널 추정 평균 **164.27~166.43 µs**(최대 **365.43 µs**), PBCH 슬롯 전체 평균 **216.52~220.97 µs**(최대 **489.07 µs**)가 관측되었습니다. 20 ms당 CPU 점유 증가는 `+0.8%`로 작으나 단일 슬롯(500 µs) 피크 마진 확보를 위해 `performance` 거버너 설정 및 추론 경량화가 필요합니다.

---

## 2. 제안 구조 및 OAI 통합 구현

### 2.1 YeDNN 추론 구조 (`c_oai`)

대상 모델은 5G NR 30 kHz SCS Case C SSB(`240` subcarriers × `4` OFDM symbols)를 대상으로 학습된 4층 MLP(`288 -> 500 -> 250 -> 120 -> 1944`, 파라미터 수 `535,094`개, `.rodata` 크기 약 `2.04 MB`, `malloc` 미사용 순수 C99)입니다([yednn_weights.h](yednn_weights.h), [dlce_yednn.c](dlce_yednn.c)).

```mermaid
flowchart LR
    A["OAI rxdataF PBCH 3 Symbols (int16)"] --> B["1. DM-RS LS 추출 (144 Pilots, float32)"]
    B --> C["2. 블라인드 상태 추정 (RMS s, dphi, omega)"]
    C --> D["3. 파일럿 위상/스케일 정렬 (Coherence Gate 0.15)"]
    D --> E["4. YeDNN MLP (288 -> 500 -> 250 -> 120 -> 1944)"]
    E --> F["5. PCI mod 4 Equivariant Slicing (240 x 4 Grid)"]
    F --> G["6. 물리 위상/스케일 복원 및 int16 양자화"]
    G --> H["OAI LLR 생성 / Polar 디코더 / FO·TO 추정"]
```

- **블라인드 정렬/복원 내재화:** AGC 이득 변동(`s`), 심볼 간 위상 회전(`dphi`), 잔여 타이밍/주파수 위상 기울기(`omega`)를 144개 파일럿만으로 추정·정규화해 추론한 뒤 원래 물리 스케일(`1.0x`)과 위상으로 복원합니다.
- **Stand-alone C 포트 검증 ([test_yednn.c](test_yednn.c)):** 무잡음/위상회전/고스케일(`scale=1500`) 테스트 벡터 4종에서 PBCH 심볼 기준 **NMSE `-38.89 ~ -41.27 dB`**를 확인했습니다.
  - `Case 0` (`pci=0, ibar=0, scale=1.0, omega=0, dphi=0`): `NMSE_PBCH = -39.62 dB` (`NMSE_ALL = -39.46 dB`)
  - `Case 1` (`pci=1, ibar=3, scale=1.0, omega=0, dphi=0`): `NMSE_PBCH = -41.27 dB` (`NMSE_ALL = -41.36 dB`)
  - `Case 2` (`pci=2, ibar=5, scale=1500.0, omega=0.02, dphi=0.15`): `NMSE_PBCH = -41.10 dB` (`NMSE_ALL = -41.09 dB`)
  - `Case 3` (`pci=3, ibar=7, scale=1500.0, omega=-0.015, dphi=-0.1`): `NMSE_PBCH = -38.89 dB` (`NMSE_ALL = -38.73 dB`)

### 2.2 OAI 수정 파일 및 상용망 트래킹 버그 해결 내역

| 수정 파일 | 주요 변경 내용 | 비고 |
|---|---|---|
| [CMakeLists.txt](../CMakeLists.txt) | `PHY_NR_UE`에 `c_oai/dlce_yednn.c` 및 `c_oai/yednn_weights.c` 편입 | `dlce_yednn.c`에 `-O3 -march=native -ffast-math` 적용 |
| [nr_estimation.h](../openair1/PHY/NR_UE_ESTIMATION/nr_estimation.h) | `nr_pbch_use_yednn()`, `nr_pbch_channel_estimation_yednn()` 선언 | 환경변수 `OAI_PBCH_YEDNN` 제어 |
| [nr_dl_channel_estimation.c](../openair1/PHY/NR_UE_ESTIMATION/nr_dl_channel_estimation.c#L689-L809) | OAI PBCH 3심볼 래퍼 구현 및 `ssb_start_subcarrier` 범위 초과 방어 | IDLE 주파수 스캔(`1542`) 시 `AssertFatal` 대신 `-1` 반환([L743-L749](../openair1/PHY/NR_UE_ESTIMATION/nr_dl_channel_estimation.c#L743-L749)) |
| [nr_initial_sync.c](../openair1/PHY/NR_UE_TRANSPORT/nr_initial_sync.c#L83-L105) | `nr_pbch_detection()` 초기 동기 경로에 YeDNN 분기 추가 | 3심볼 단위 일괄 추정 후 LLR 생성 |
| [pbchsim.c](../openair1/SIMULATION/NR_PHY/pbchsim.c#L643-L676) | 유닛 시뮬레이터 트래킹 경로에 YeDNN 분기 추가 | — |
| [phy_procedures_nr_ue.c](../openair1/SCHED_NR_UE/phy_procedures_nr_ue.c#L890-L1382) | `pbch_process_yednn_slot()` 구현, **기존 OAI 상용망 버그 2건 수정**, `OAI_PBCH_STATS=1` 통계/연산시간 측정 추가 | `OAI_PBCH_STATS=0`일 때 추가 오버헤드 없음 |

> [!IMPORTANT]
> **상용망(LG U+ `PCI 960`, `hf=1`, `Lmax=8`) 트래킹 중 발견한 OAI 기존 코드 버그 2건**
> 1. **`is_ssb_in_symbol()`의 `half_frame_bit` 무시:** `ssb_period != 0`일 때 `fp->half_frame_bit`를 반영하지 않아, Half-frame 2(`hf=1`, `slot 12`)로 송신하는 LG U+ 셀의 빈 `slot 2`(`hf=0`)를 스캔하던 문제를 수정했습니다.
> 2. **PBCH DMRS `n_hf` 인덱스 오류 (3GPP TS 38.211 §7.4.1.4.1):** `nr_process_pbch_symbol()`이 후반부 하프프레임(`symbIdxInFrame > half_frame_sym`)에서 Band n78(`Lmax == 8`)임에도 `nr_gold_pbch()`에 `n_hf = 1`을 전달해 `i_ssb=4`가 `8`로 왜곡되던 문제를 `fp->Lmax == 4`일 때만 `n_hf = 1`이 되도록 수정했습니다.

---

## 3. AWGN 시뮬레이션 BLER 비교 (`nr_pbchsim`)

동일 랜덤 시드(`OAI_RNGSEED=20261124`)에서 OAI 공식 물리계층 시뮬레이터 `nr_pbchsim`을 사용해 두 방식의 AWGN BLER 곡선을 비교했습니다.

![AWGN BLER Comparison](figures/pbch_bler_yednn_vs_baseline.png)

### 3.1 시뮬레이션 상세 결과

1. **(a) PBCH-Only (`./nr_pbchsim -s-15 -S-9 -n100 -R106 -N2`, `106 PRB, NID=2, n=100 trials/SNR`, Target BLER 1%)**
   - **Baseline (OAI `filt16a`):** `-14.0 dB` **100%** (`100/100`) → `-12.0 dB` **49%** (`49/100`) → `-11.0 dB` **12%** (`12/100`) → `-10.0 dB` **3%** (`3/100`) → `-9.8 dB` **0%** (`0/100`)
   - **YeDNN (`c_oai`):** `-15.0 dB` **27%** (`27/100`) → `-14.4 dB` **7%** (`7/100`) → `-13.6 dB` **2%** (`2/100`) → `-13.2 dB` **2%** (`2/100`) → `-13.0 dB` **0%** (`0/100`)
   - **관측 이득:** **10% BLER 기준 약 +3.9 dB**, **0% 오류 도달 기준 약 +3.2 dB** (`-13.0 dB` vs. `-9.8 dB`).

2. **(b) 초기 동기 포함 + 8 kHz CFO (`./nr_pbchsim -I -o8000 -s-15 -S-9 -n50 -R106`, Target BLER 10%)**
   - **Baseline (`filt16a`):** `-13.6 dB` **100%** (`50/50`) → `-11.6 dB` **54%** (`27/50`) → `-10.4 dB` **14%** (`7/50`) → `-10.2 dB` **0%** (`0/50`)
   - **YeDNN (`c_oai`):** `-15.0 dB` **82%** (`41/50`) → `-13.6 dB` **42%** (`21/50`) → `-11.4 dB` **12%** (`6/50`) → `-10.6 dB` **10%** (`5/50`, target 10% 도달로 종료)
   - **관측 이득:** **50% BLER 기준 약 +2.1 dB**. `-13.5 dB` 이하에서는 PBCH 복조 이전 단계인 **PSS/SSS 시간·주파수 초기 동기 검출 실패**가 전체 BLER 하한으로 작용함을 확인했습니다.

3. **CTest 표준 회귀 테스트 (`ctest -R '^physim\.5g\.nr_pbchsim\.'`, 최종 코드 수정 후 재검증)**
   - **Baseline (`OAI_PBCH_YEDNN=0`):** 9/9 전체 통과 (`100% tests passed, 0 tests failed out of 9`, 총 `63.61 s`)
   - **YeDNN (`OAI_PBCH_YEDNN=1`):** 9/9 전체 통과 (`100% tests passed, 0 tests failed out of 9`, 총 `36.14 s`)

---

## 4. USRP B210 상용망(LG U+) 실시간 OTA 실험 결과

### 4.1 실험 환경 및 관측 셀 제원

- **SDR 장비:** USRP B210 (`serial: 3218D08`, `type: b200`, `UHD_4.8.0.HEAD-0-g308126a4`)
- **수신 설정:** `-C 3450000000 -r 51 --numerology 1 --band 78 --ue-nb-ant-rx 1 --ue-nb-ant-tx 1 -E --ue-fo-compensation --ssb 210 --non-stop --usrp-args type=b200` (`23.04 MSps`)
- **포착된 상용망 셀 제원:** LG U+ 3.450 GHz (`GSCN 7812`, `SSB Ref: 3450.72 MHz`), **`PCI: 960`**, 주로 **`SSB index 4`** (일부 실행에서 `SSB index 3`), **`hf=1`** (`slot 12` / `slot 11`), 관측 CFO **`-3.2 ~ -4.2 kHz`**

![Live USRP B210 PBCH CRC Pass Rate](figures/lgu_usrp_pbch_crc_pass_rate.png)

### 4.2 RX 게인별 실시간 PBCH CRC 통과율 비교 (`nr-uesoftmodem` 연속 트래킹)

OAI UE는 내부 보정 오프셋(약 44–45 dB)을 차감하므로 `--ue-rxgain 44..48`이 실제 UHD `HW RX gain 0..2 dB`에 해당합니다. (`--ue-rxgain 64` YeDNN은 IDLE 범위 가드 수정 후 `10/10` 재검증되었으며, 그 외 스윕 포인트는 해당 IDLE 가드 추가 직전 바이너리 측정값으로 `ssb 210` 정상 트래킹이나 FIR 경로에는 영향을 주지 않습니다.)

| `--ue-rxgain` | 실제 UHD `HW RX gain` | 관측 `RSRP` (`dB/RE`) | **Baseline (OAI FIR)** | **YeDNN (`c_oai`)** | 비고 |
|---:|---:|---:|---:|---:|---|
| **44** | `0.0 dB` | `10 ~ 12` | `0/746` (**0.00%**) | `353/421` (**83.85%**) | 연속 20 ms 버스트 트래킹 |
| **46** | `0.0 dB` | `11` | `0/532` (**0.00%**) | `490/793` (**61.79%**) | FIR 다수 `init_pbch_fail` 발생 |
| **48** | `2.0 dB` | `11 ~ 12` | `0/724` (**0.00%**) | `661/781` (**84.64%**) | 저이득 2 dB 구간 |
| **52** | `6.0 dB` | `13 ~ 14` | `3/414` (**0.72%**) | `140/140` (**100.00%**) | YeDNN 6 dB부터 100% 도달 |
| **56** | `10.0 dB` | `18` | `139/183` (**75.96%**) | `440/440` (**100.00%**) | 중·저SNR 구간 뚜렷한 격차 |
| **64** | `18.0 dB` | `25` | `10/10` (**100.00%**) | `10/10` (**100.00%**) | 양쪽 모두 `SIB1 decoded` 후 상용망 RACH Msg2 실패로 RRC `IDLE` 전환 |
| **92** | `49.0 dB` | `52 ~ 53` | `40/40` (**100.00%**) | `20/20` (**100.00%**) | 양쪽 모두 `SIB1 decoded` 확인 |

> [!NOTE]
> **저이득(`HW 0~10 dB`) 성능 격차 원인 분석**
> 1. **2D 시공간 디노이징:** YeDNN이 PBCH 3심볼 144개 파일럿을 공동 활용해 잡음을 억제하는 반면, OAI `filt16a`는 심볼별 1D 선형 보간만 수행합니다.
> 2. **고정소수점 스케일링 손실:** OAI 기존 `filt16a`는 [filt16a_32.h](../openair1/PHY/NR_UE_ESTIMATION/filt16a_32.h#L6) 계수 합이 `16384`(`>> 16` 기준 **0.25x**)로, `RSRP 10~12 dB/RE` 수준의 미약한 입력에서 `int16` 절삭·양자화 손실이 급증합니다. 반면 YeDNN은 `float32`로 정규화 추론 후 `1.0x` 물리 스케일로 복원해 저이득 구간 내성이 크게 높습니다.

- **보조 실험 (1초 30.72 MSps 캡처 `nr_initial_sync`, 각 50 bursts):** 비포화 1초 B210 IQ 캡처(`HW gain 48, 22, 16, 12, 8, 4, 2, 0 dB`)에서는 `nr_initial_sync` 기준 FIR과 YeDNN 모두 **50/50 (100.0%)** 포착을 확인했습니다.

---

## 5. 연산 지연시간(Runtime Latency) 및 실시간성 분석

### 5.1 측정 환경

- **CPU:** `12th Gen Intel(R) Core(TM) i9-12900KS` (P-코어 `CPU 0~15` 최대 `5.2~5.4 GHz`, E-코어 `CPU 16~23` 최대 `4.0 GHz`)
- **OS 전력 정책:** 24개 논리 CPU 전부 `scaling_governor=powersave` (최저 `800 MHz`)

### 5.2 고립 커널 마이크로벤치마크 (`n=5,000`, 실수신 LG U+ IQ `FFT=1024`)

동기화된 LG U+ 실신호 IQ(`PCI=960, ssb=4, slot=12, FFT=1024`) 입력에서 OAI 정적 라이브러리(`libPHY_NR_UE.a`)의 실제 빌드 함수를 직접 호출해 측정했습니다.

| 측정 대상 (SSB 1회 / 3심볼 기준) | 기본 (`mean` / `p95` / `max`) | P-코어 `CPU 8` (`mean`) | E-코어 `CPU 16` (`mean`) |
|---|---:|---:|---:|
| **FIR CE (`nr_pbch_channel_estimation` × 3)** | **0.61 µs** / 0.66 / 2.64 | 0.79 µs | 1.02 µs |
| **YeDNN CE 전체 (`nr_pbch_channel_estimation_yednn`) — warm** | **38.35 µs** / 45.81 / 79.44 | 35.78 µs | 54.64 µs |
| **YeDNN CE 전체 — 4 MB L1/L2 캐시 플러시 후** | **36.57 µs** / 40.68 / 103.20 | 35.76 µs | 62.34 µs |
| **Full PBCH Slot (`3×FEP + CE + freq2time + 3×LLR + Polar + FO`) — FIR** | **8.11 µs** / 9.10 / 51.81 | 8.38 µs | 15.01 µs |
| **Full PBCH Slot (`3×FEP + CE + freq2time + 3×LLR + Polar + FO`) — YeDNN** | **46.01 µs** / 52.52 / 117.75 | 48.81 µs | 72.60 µs |

**YeDNN 내부 단계별 비중 (warm):**
- Stage 1 (블라인드 상태 추정 + 파일럿 정렬, 144 pilots): **0.85 µs** (`p50 = 0.83 µs`)
- Stage 2 (4층 MLP 순전파 `535,094` params): **31.29 µs** (`p50 = 30.90 µs`, `p95 = 33.95 µs`) — **전체의 약 82%**
- Stage 3 (물리 위상/스케일 복원, 960 REs): **0.96 µs** (`p50 = 0.94 µs`)
- 기타 OAI 래퍼(Gold/DMRS 생성, LS 복소곱, `float->int16` `lrintf` 양자화 등): **~5.25 µs**

*(참고: 50×20ms 전체 `nr_initial_sync` 실행 시간은 FIR `2.68 s` vs. YeDNN `2.87 s`로 PSS/SSS 상관 연산이 전체 소요 시간을 지배합니다.)*

### 5.3 라이브 USRP B210 `nr-uesoftmodem` 실시간 슬롯 지연시간 (`--ue-rxgain 56`, `OAI_PBCH_STATS=1`)

최종 코드([phy_procedures_nr_ue.c](../openair1/SCHED_NR_UE/phy_procedures_nr_ue.c#L890-L1382))에서 실제 USRP B210 RX 스레드가 `20 ms` 주기마다 SSB 슬롯을 처리하는 시간을 직접 측정한 결과입니다.

| 라이브 실행 모드 | 관측 버스트 수 | `PBCH CRC` 통과율 | **채널 추정만 (`ce_us`)**<br>평균 / 최대 | **PBCH 슬롯 전체 (`slot_us`)**<br>평균 / 최대 | 500 µs 슬롯 대비<br>(평균 / 최대) |
|---|---:|---:|---:|---:|---:|
| **Baseline (FIR)** | 30회 (`ssb=4 slot=12`) | 90.00% (`27/30`) | **3.64 µs** / 6.72 µs | **62.55 µs** / 98.43 µs | 12.5% / 19.7% |
| **YeDNN (기본 스케줄)** | 390회 (`ssb=3 slot=11`) | 98.46% (`384/390`) | **166.43 µs** / 365.43 µs | **220.97 µs** / 480.98 µs | 44.2% / 96.2% |
| **YeDNN (P-코어 `0-15` 고정)** | 531회 (`ssb=3 slot=11`) | 96.42% (`512/531`) | **164.27 µs** / 356.61 µs | **216.52 µs** / 489.07 µs | 43.3% / 97.8% |

- **실시간성 분석 (`numerology 1`, 30 kHz SCS: 1 슬롯 = `500 µs`, SSB 주기 = `20,000 µs`):**
  1. **평균 CPU 부하:** PBCH는 20 ms(40슬롯)당 1회만 동작하므로 전체 평균 CPU 점유율 증가는 `+160 µs / 20,000 µs ≈ +0.8%` 수준이며, 라이브 측정 중 UHD overflow/late(`L`/`O`/`U`) 드롭은 **0건**이었습니다.
  2. **라이브 vs. 벤치마크 4.5배 차이 원인:** P-코어 고정 시에도 동일한 `~164 µs`가 관측된 것으로 보아, E-코어 배치가 아니라 **`powersave` 거버너의 저클럭(800 MHz~) 유지 및 20 ms 대기 간 `2.04 MB` 가중치의 L2/L3 캐시 콜드 미스**가 주원인입니다(동일 이유로 FIR CE도 `0.61→3.64 µs`, 전체 슬롯 FEP+LLR+Polar도 `~7.5→~55 µs`로 증가).
  3. **슬롯 피크 리스크:** 현재 PBCH-only 트래킹에서는 무손실 동작했으나, 최악 피크 `slot_us max = 489.07 µs`는 1개 슬롯 시간(`500 µs`)의 **97.8%**에 근접하므로 동일 슬롯에 CORESET0/PDSCH가 중첩되거나 초기 동기 8-가설 실패 스캔(`8 × ~165 µs ≈ 1.32 ms`) 시 실시간 데드라인 여유가 부족해질 수 있습니다.

---

## 6. 결론 및 향후 계획

### 종합 결론
- Pure C99 기반 `YeDNN` 채널 추정기는 OAI 5G UE의 초기 동기·연속 트래킹 파이프라인에 성공적으로 이식되었으며, **AWGN 시뮬레이션에서 +3.2 ~ +3.9 dB BLER 이득**과 **USRP B210 LG U+ 상용망 저이득(`HW 0~10 dB`) 구간에서의 PBCH 복조 성공률 향상(FIR 0.00~0.72% → YeDNN 61.79~100.00%)**을 실증했습니다.
- 연산 지연시간 측면에서 고클럭 환경에서는 약 `38 µs`로 슬롯 예산(`500 µs`) 대비 10% 미만이나, `powersave` 라이브 UE 환경에서는 평균 `~165 µs`(슬롯 전체 피크 `489 µs`)까지 증가함을 정량화했습니다.

### 향후 개선 제안
1. **CPU 전력 정책 및 벡터 연산 최적화:** UE 실행 시 `cpupower frequency-set -g performance` 적용 및 `dlce_yednn.c` 내 `linear_relu()`의 명시적 AVX2 FMA 블로킹/CBLAS 적용을 통해 라이브 환경 지연시간 단축 검증.
2. **모델 경량화 및 양자화:** 현재 4층 MLP 가중치 `2.04 MB`(`500→250→120`)를 은닉층 축소/Structured Pruning 및 `int8`/`fp16` 추론으로 경량화하여 L2 캐시(`1.25 MB`) 내부 적재를 목표로 지연시간을 `20~35 µs` 이내로 절감.
3. **고속 이동·페이딩 채널 확장 평가:** 현재 AWGN 및 정적 실내 USRP OTA 위주 검증에서 나아가, TDL-A/C 등 다중경로 페이딩(`nr_pbchsim`) 및 PDSCH/SIB1 CORESET0 동시 복조 슬롯에서의 실시간성 추가 평가.

---

## 부록: 재현 실행 커맨드

```bash
# 1. CTest 회귀 테스트 (Baseline vs YeDNN)
cd /home/i2coinslab/workspace/oai5g/build_yednn
OAI_PBCH_YEDNN=0 ctest -R '^physim\.5g\.nr_pbchsim\.' --output-on-failure
OAI_PBCH_YEDNN=1 ctest -R '^physim\.5g\.nr_pbchsim\.' --output-on-failure

# 2. AWGN BLER 비교 (동일 시드)
OAI_RNGSEED=20261124 OAI_PBCH_YEDNN=0 ./nr_pbchsim -s-15 -S-9 -n100 -R106 -N2
OAI_RNGSEED=20261124 OAI_PBCH_YEDNN=1 ./nr_pbchsim -s-15 -S-9 -n100 -R106 -N2

# 3. USRP B210 LG U+ 3.450 GHz 실시간 트래킹 통과율 및 연산 지연시간 측정
LD_LIBRARY_PATH=. OAI_PBCH_YEDNN=1 OAI_PBCH_STATS=1 \
  ./nr-uesoftmodem -C 3450000000 -r 51 --numerology 1 --band 78 \
  --ue-nb-ant-rx 1 --ue-nb-ant-tx 1 -E --ue-fo-compensation \
  --ssb 210 --non-stop --usrp-args type=b200 --ue-rxgain 56
```
