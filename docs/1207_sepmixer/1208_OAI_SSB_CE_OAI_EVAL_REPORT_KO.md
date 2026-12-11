# `nr_ssb_ce_oai` OAI 5G NR UE 통합 및 상용 기지국 덤프 기반 PBCH CRC 통과율·지연시간 평가 보고서

**작성일:** 2026-12-07  
**대상 모듈:** [`openair1/PHY/NR_UE_ESTIMATION/nr_ssb_ce_oai/`](.)  
**비교 대상:** `FIR` (OAI `filt16a`), `YeDNN` (`c_oai/`), `SP-SepMixer-v2-L1`, `SP-SepMixer-v2-L2`, `MLP-Mixer-L1`  
**빌드 디렉토리:** `build_yednn/` (`RelWithDebInfo`, CPU `powersave` 거버너 환경)

---

## 1. 핵심 요약

1. **OAI `PHY_NR_UE` 통합 완료**
   - `nr_ssb_ce_oai` 정적 라이브러리를 루트 [CMakeLists.txt](../../../CMakeLists.txt#L1041-L1044)의 `PHY_NR_UE` 타겟에 연결하고, 환경변수 `OAI_PBCH_CE_MODE` (`fir`, `yednn`, `sp_l1`, `sp_l2`, `mlp_mixer`) 및 API(`nr_pbch_set_ce_mode`)로 5종 채널 추정기를 런타임/프로세스 내에서 전환할 수 있도록 통합했습니다.
   - `nr_ssb_ce_estimate_f32()` 출력에 다중 안테나 공통 오버플로 스케일 가드(`max_abs > 32767.0f`일 때 `32767.0f / max_abs`)를 적용한 뒤 `nr_ssb_scatter_576_to_3x240_c16()`로 OAI `dl_ch_estimates` 형식에 매핑했습니다.

2. **상용 기지국 40 ms IQ 덤프 오프라인 평가 (`nr_ssb_dump_eval`)**
   - **Clean 덤프 13종(26 bursts):** 11종은 5개 모델 모두 `2/2 (100.00%)` 통과. `field_dump_02parking/kt_40ms.dat`에서는 **`SP-SepMixer-v2-L2`만 `2/2 (100.00%)`** 를 기록했고 나머지 4종(`FIR`, `YeDNN`, `SP-SepMixer-v2-L1`, `MLP-Mixer-L1`)은 `1/2 (50.00%)`를 기록했습니다. (`field_dump_02parking/lgu_40ms.dat`은 `clipping_ratio=0.020263` 캡처로 5종 모두 `0/2`.)
   - **Paired AWGN 스윕 (실신호 SSB + 합성 잡음):** `field_dump_01` (LGU+/KT/SKT), `field_dump_02parking/kt`, `field_dump_02stairs/kt`, `dump_00/kt` 전 구간에서 AI 모델 4종이 `FIR` 대비 약 **3~4 dB 이상** 높은 CRC 통과율을 보였으며, 전반적으로 `MLP-Mixer-L1` / `SP-SepMixer-v2-L2` / `SP-SepMixer-v2-L1`이 `YeDNN` 대비 저SNR 구간에서 우위를 보였습니다.
   - **Full Initial-Sync (`PSS+SSS+PBCH`) AWGN 스윕 (`field_dump_01/lgu_40ms.dat`):** `-4.0 dB`에서 `FIR 0%` vs `YeDNN 30%` vs `SP-SepMixer-v2-L1/MLP-Mixer-L1 44%` vs **`SP-SepMixer-v2-L2 48%`** 를 기록했습니다.

3. **지연시간(Runtime Latency) 측정 결과 (`N_FFT=1024`, `powersave` 거버너, warm `iters=2000`)**
   - OAI 래퍼 기준 CE-only 평균 지연시간: `FIR` **0.65 µs**, `YeDNN` **36.92 µs**, `SP-SepMixer-v2-L1` **102.82 µs**, `SP-SepMixer-v2-L2` **131.62 µs**, `MLP-Mixer-L1` **194.01 µs**.
   - `SP-SepMixer-v2`는 파라미터 수가 `YeDNN` 대비 ~18–24배 적지만, SP 프론트엔드(60-IFFT/240-FFT, 위상 정렬), LayerNorm/GELU/Depthwise Conv 등 비선형·소형 텐서 연산 비중이 커서 단순 4-layer dense GEMV+ReLU 구조인 `YeDNN`보다 단일 스레드 지연시간은 ~2.8–3.6배 길게 측정되었습니다.

4. **실시간 USRP B210 OTA 상용망(LG U+ 3.450 GHz) 측정 결과**
   - USRP B210 (`serial: 3218D08`, `Bus 002 Device 004`)으로 5종 모델 × 5개 수신 게인(`--ue-rxgain 72, 64, 56, 52, 48`, 각 8~10초) 실시간 OTA 측정을 완료했습니다 (전 구간 UHD 오버플로 `0건`).
   - **`--ue-rxgain 64` (`RSRP 22~23 dB/RE`, 전 모델 `PCI 429`):** `FIR` **72.96%** (`375/514`) vs AI 4종(`YeDNN`, `SP-L1`, `SP-L2`, `MLP-Mixer`) 전부 **100.00%**.
   - **`--ue-rxgain 56` (`RSRP 16~17 dB/RE`, 전 모델 `PCI 429`):** `FIR` **17.13%** (`86/502`) vs `YeDNN` **94.26%**, `SP-SepMixer-v2-L1` **91.78%**, `SP-SepMixer-v2-L2` **78.06%**, `MLP-Mixer-L1` **100.00%**.
   - **`--ue-rxgain 52` (`RSRP 12~14 dB/RE`):** `FIR`는 초기 동기 `0/31` 연속 실패로 추적 진입 불가(**0.00%**), 반면 `YeDNN` **98.49%**, `SP-SepMixer-v2-L1` **99.41%**, `SP-SepMixer-v2-L2` **100.00%** (`PCI 429`; `MLP-Mixer-L1`은 `PCI 960`에 락되어 `75.05%`).
   - **`--ue-rxgain 48` (`RSRP 10~12 dB/RE`):** `FIR` 초기 동기 `0/24` 실패(**0.00%**), `YeDNN` **50.71%**, `SP-SepMixer-v2-L1` **28.49%** (`PCI 960`), `SP-SepMixer-v2-L2` **10.98%** (`PCI 429`), `MLP-Mixer-L1` **3.39%** (`PCI 960`).
   - **라이브 슬롯 지연시간 (`powersave` 거버너, `OAI_PBCH_STATS=1`):** 고립 벤치마크 대비 약 4.0~4.5배 증가하여 평균 `ce_us` / `slot_us`가 `FIR` **3.72~3.88 / 55.15~74.25 µs**, `YeDNN` **163.64~188.38 / 216.27~238.76 µs**, `SP-SepMixer-v2-L1` **406.95~421.40 / 456.97~477.48 µs**, `SP-SepMixer-v2-L2` **528.27~544.32 / 580.67~608.32 µs**, `MLP-Mixer-L1` **738.55~787.88 / 793.52~841.60 µs**로 측정되었습니다.

---

## 2. OAI 통합 내역 및 검증 결과

### 2.1 수정/추가 파일
| 파일 | 변경 내용 |
|---|---|
| [CMakeLists.txt](../../../CMakeLists.txt#L1041-L1044) | `add_subdirectory(.../nr_ssb_ce_oai)` 및 `PHY_NR_UE` 링크 (참고: `README_OAI_INTEGRATION.md`의 `PHY_UE`가 아니라 실제 타겟은 `PHY_NR_UE`) |
| [CMakeLists.txt](../../../CMakeLists.txt#L1985-L1990) | 오프라인 평가기 `nr_ssb_dump_eval` 타겟 추가 |
| [nr_estimation.h](../../../openair1/PHY/NR_UE_ESTIMATION/nr_estimation.h#L59-L69) | `nr_pbch_ce_mode_t`, `nr_pbch_get_ce_mode()`, `nr_pbch_ce_mode_name()`, `nr_pbch_set_ce_mode()` 선언 |
| [nr_dl_channel_estimation.c](../../../openair1/PHY/NR_UE_ESTIMATION/nr_dl_channel_estimation.c#L692-L878) | `OAI_PBCH_CE_MODE` 선택기 및 `nr_pbch_channel_estimation_ssb_ce_oai()` (`pthread_once` + `_Thread_local` workspace + 동적 `out_scale`) 구현 |
| [phy_procedures_nr_ue.c](../../../openair1/SCHED_NR_UE/phy_procedures_nr_ue.c#L1108-L1112) | `OAI_PBCH_STATS=1` 로그에 활성화된 CE 모드명 동적 출력 |
| [nr_ssb_dump_eval.c](../../../openair1/SIMULATION/NR_PHY/nr_ssb_dump_eval.c) | Raw `int16` `.dat` 덤프 CRC 통과율 및 OAI 래퍼 지연시간 측정 CLI 구현 |
| [run_usrp_pbch_eval.py](../../../tools/scripts/run_usrp_pbch_eval.py) | `--ce-mode`, `--build-dir`, `--no-threequarter-fs` 옵션 추가 |

### 2.2 단위/회귀 테스트 검증
- `openair1/PHY/NR_UE_ESTIMATION/nr_ssb_ce_oai/build/test_c_equivalence_avx2`: **PASS** (`AVX2=1`, `test_dmrs_gold`, `test_fft_60_240`, `test_builtin_vs_bin_parity`, `test_oai_c16_wrapper`)
- `openair1/PHY/NR_UE_ESTIMATION/nr_ssb_ce_oai/build/test_pytorch_ref_avx2`: **PASS** (`N=50`, `max|H_c - H_py|`: SP-L1 `2.573e-06`, SP-L2 `2.563e-06`, MLP-Mixer `3.761e-06`)
- `OAI_PBCH_CE_MODE=sp_l2 ctest -R '^physim\.5g\.nr_pbchsim\.' --output-on-failure`: **9/9 PASS** (`47.36 s`)
- `OAI_PBCH_CE_MODE=sp_l1 ./nr_pbchsim -s-11 -S-8 -n30 -R106 -N2`: **PASS** (`n_errors_crc = 0`, `n_errors_payload = 0`)
- `OAI_PBCH_CE_MODE=mlp_mixer ./nr_pbchsim -s-11 -S-8 -n30 -R106 -N2`: **PASS** (`n_errors_crc = 0`, `n_errors_payload = 0`)

---

## 3. 오프라인 상용 기지국 Dump CRC Pass Rate 집계

모든 덤프는 `30.72 MSps`, `N_RB_DL=51`, `mu=1`, `N_FFT=1024`, `Lmax=8`, `40 ms` (`2 x 20 ms` chunks = `2 bursts`) 조건에서 평가했습니다.

### 3.1 Clean Dump 초기 동기 (`Stage 1`, 추가 잡음 없음)
| 덤프 파일 | 사업자 / 메타 RSRP | FIR | YeDNN | SP-SepMixer-v2-L1 | SP-SepMixer-v2-L2 | MLP-Mixer-L1 | 비고 |
|---|---:|---:|---:|---:|---:|---:|---|
| `dump_00/kt_40ms.dat` | KT / `16` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | `PCI=325, ssb=1, hf=1` |
| `dump_00/lgu_40ms.dat` | LGU+ / `69` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | `PCI=960, ssb=4, hf=1` |
| `dump_00/skt_40ms.dat` | SKT / `67` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | `PCI=508, ssb=1, hf=1` |
| `field_dump_01/kt_40ms.dat` | KT / `54` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | `PCI=325, ssb=1, hf=1` |
| `field_dump_01/lgu_40ms.dat` | LGU+ / `62` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | `PCI=429, ssb=2, hf=1` |
| `field_dump_01/skt_40ms.dat` | SKT / `60` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | `PCI=508, ssb=1, hf=1` |
| `field_dump_02b1/kt_40ms.dat` | KT / `63` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | `PCI=325, ssb=1, hf=1` |
| `field_dump_02b1/skt_40ms.dat` | SKT / `71` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | `PCI=508, ssb=1, hf=1` |
| **`field_dump_02parking/kt_40ms.dat`** | KT / `59` | **1/2** | **1/2** | **1/2** | **2/2** | **1/2** | **`SP-SepMixer-v2-L2`만 B1 통과 (`PCI=325`)** |
| `field_dump_02parking/lgu_40ms.dat` | LGU+ / `73` | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 캡처 `clipping_ratio=0.020263` |
| `field_dump_02parking/skt_40ms.dat` | SKT / `71` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | `PCI=508, ssb=1, hf=1` |
| `field_dump_02stairs/kt_40ms.dat` | KT / `46` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | `PCI=698, ssb=1, hf=1` |
| `field_dump_02stairs/lgu_40ms.dat` | LGU+ / `49` | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | `PCI=848, ssb=6, hf=1` |

### 3.2 Paired Synced-PBCH AWGN 스윕 (`Stage 2`, `100 trials/burst/SNR = 200 trials/SNR`)
SNR은 각 클린 버스트의 240-SC PBCH RE 평균 전력(`P_ssb_re`) 대비 시간영역 부가 복소 AWGN 분산 기준입니다.

#### (a) `field_dump_01/lgu_40ms.dat` (`PCI=429, ssb=2`)
| 추가 SNR (dB) | FIR | YeDNN | SP-SepMixer-v2-L1 | SP-SepMixer-v2-L2 | MLP-Mixer-L1 |
|---:|---:|---:|---:|---:|---:|
| -7.0 | 0.00% | 1.00% | 0.00% | 0.50% | 0.00% |
| -6.0 | 0.00% | 4.00% | 2.00% | 3.00% | 3.00% |
| -5.0 | 0.00% | 12.00% | 19.50% | 20.00% | **23.00%** |
| -4.0 | 0.00% | 46.50% | 51.50% | 58.50% | **62.50%** |
| -3.0 | 0.00% | 75.50% | 82.50% | **85.00%** | 83.50% |
| -2.0 | 0.50% | **97.00%** | 96.00% | **97.00%** | **97.00%** |
| -1.0 | 12.50% | **100.00%** | **100.00%** | 99.50% | 99.50% |
| 0.0 | 38.50% | 100.00% | 100.00% | 100.00% | 100.00% |
| +1.0 | 79.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| +2.0 | 94.50% | 100.00% | 100.00% | 100.00% | 100.00% |
| +3.0 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |

#### (b) `field_dump_01/kt_40ms.dat` (`PCI=325, ssb=1`)
| 추가 SNR (dB) | FIR | YeDNN | SP-SepMixer-v2-L1 | SP-SepMixer-v2-L2 | MLP-Mixer-L1 |
|---:|---:|---:|---:|---:|---:|
| -5.0 | 0.00% | 0.50% | 2.50% | **4.50%** | 2.50% |
| -4.0 | 0.00% | 7.50% | 7.00% | 7.00% | **9.00%** |
| -3.0 | 0.00% | 24.00% | 30.50% | 27.00% | **35.50%** |
| -2.0 | 0.00% | 52.00% | 55.00% | 58.00% | **69.00%** |
| -1.0 | 0.50% | 82.50% | 85.00% | 86.50% | **89.50%** |
| 0.0 | 0.50% | 92.50% | 93.00% | 95.00% | **97.00%** |
| +1.0 | 20.50% | 98.00% | **100.00%** | 99.50% | 99.50% |
| +2.0 | 34.50% | 100.00% | 100.00% | 100.00% | 100.00% |
| +3.0 | 61.50% | 99.50% | 100.00% | 100.00% | 100.00% |
| +4.0 | 88.00% | 100.00% | 100.00% | 100.00% | 100.00% |

#### (c) `field_dump_01/skt_40ms.dat` (`PCI=508, ssb=1`)
| 추가 SNR (dB) | FIR | YeDNN | SP-SepMixer-v2-L1 | SP-SepMixer-v2-L2 | MLP-Mixer-L1 |
|---:|---:|---:|---:|---:|---:|
| -6.0 | 0.00% | 3.50% | 6.00% | 7.50% | **8.50%** |
| -5.0 | 0.00% | 22.00% | 20.00% | **28.00%** | 27.50% |
| -4.0 | 0.00% | 45.00% | 54.50% | 53.50% | **57.50%** |
| -3.0 | 0.00% | 77.50% | **86.50%** | 83.50% | **86.50%** |
| -2.0 | 0.00% | 94.00% | 97.00% | 96.50% | **97.50%** |
| -1.0 | 8.00% | 99.50% | **100.00%** | **100.00%** | 99.50% |
| 0.0 | 36.50% | 100.00% | 100.00% | 100.00% | 100.00% |
| +2.0 | 83.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| +4.0 | 99.50% | 100.00% | 100.00% | 100.00% | 100.00% |

#### (d) 기타 현장 덤프 (`field_dump_02parking/kt`, `field_dump_02stairs/kt`, `dump_00/kt`, `200 trials/SNR`)
- **`field_dump_02parking/kt_40ms.dat` (`-4.0 dB`):** `FIR` 18.00%, `YeDNN` 97.00%, `SP-v2-L1` **98.50%**, `SP-v2-L2` **98.50%**, `MLP-Mixer` **98.50%** (`-2.0 dB`에서 `FIR` 56.00% vs AI 4종 100.00%)
- **`field_dump_02stairs/kt_40ms.dat` (`-4.0 / -2.0 / 0.0 dB`):** `FIR` `0.00 / 0.00 / 13.50%` vs `YeDNN` `19.00 / 73.50 / 99.50%` vs `SP-v2-L1` `24.00 / 79.50 / 100.00%` vs `SP-v2-L2` `25.00 / 77.50 / 99.50%` vs `MLP-Mixer` **`28.00 / 81.50 / 100.00%`**
- **`dump_00/kt_40ms.dat` (`-4.0 / -2.0 / 0.0 dB`):** `FIR` `0.00 / 0.50 / 20.00%` vs `YeDNN` `37.50 / 82.50 / 99.00%` vs `SP-v2-L1` `33.00 / 87.50 / 99.50%` vs `SP-v2-L2` `38.00 / 87.00 / 99.50%` vs `MLP-Mixer` **`40.50 / 90.00 / 100.00%`**

### 3.3 Full Initial-Sync (`PSS+SSS+PBCH`) AWGN 스윕 (`Stage 3`, `field_dump_01/lgu_40ms.dat`, `50 trials/SNR`)
| 추가 SNR (dB) | FIR | YeDNN | SP-SepMixer-v2-L1 | SP-SepMixer-v2-L2 | MLP-Mixer-L1 |
|---:|---:|---:|---:|---:|---:|
| -6.0 | 0.00% | **6.00%** | **6.00%** | 2.00% | 4.00% |
| -4.0 | 0.00% | 30.00% | 44.00% | **48.00%** | 44.00% |
| -2.0 | 10.00% | 90.00% | 92.00% | **94.00%** | 92.00% |
| 0.0 | 52.00% | 98.00% | 98.00% | 98.00% | 98.00% |
| +2.0 | 92.00% | 100.00% | 100.00% | 100.00% | 100.00% |

---

## 4. 지연시간(Runtime Latency) 측정 방법 및 비교 결과

### 4.1 지연시간 확인 수단 3가지
1. **OAI 래퍼 통합 벤치마크 (`nr_ssb_dump_eval -B 2000`):** 실제 `field_dump_01/lgu_40ms.dat` 입력에서 5종 모델(`FIR`, `YeDNN`, `SP-L1`, `SP-L2`, `MLP-Mixer`)의 **CE 단독 시간**과 **CE+LLR+Polar 전체 시간**을 `CLOCK_MONOTONIC`으로 측정.
2. **독립 C 커널 벤치마크 (`test_c_equivalence_avx2`):** `nr_ssb_ce_estimate_f32()` 단독 처리 시간 (`warmup=200`, `iters=2000`, `-O3 -mavx2 -mfma`).
3. **실시간 라이브 `nr-uesoftmodem` (`OAI_PBCH_STATS=1`):** [pbch_report_stats](../../../openair1/SCHED_NR_UE/phy_procedures_nr_ue.c#L1079-L1129)가 매 20 ms SSB마다 `ce_us(avg/last/max)`와 `slot_us(avg/last/max)` 출력.

### 4.2 실측 지연시간 비교 (`powersave` 거버너 환경)

#### (1) OAI 래퍼 벤치마크 (`nr_ssb_dump_eval -B 2000`, `PCI=429, ssb=2, N_FFT=1024`)
| CE Mode | CE Only (µs, mean / p95 / max) | CE+LLR+Polar (µs, mean / p95 / max) | 500 µs 슬롯 대비 (mean) |
|---|---:|---:|---:|
| **FIR** | **0.65** / 0.66 / 12.48 | **4.14** / 4.26 / 16.26 | 0.8% |
| **YeDNN** | **36.92** / 46.10 / 103.76 | **41.77** / 52.51 / 116.10 | 8.4% |
| **SP-SepMixer-v2-L1** | **102.82** / 121.73 / 169.74 | **106.93** / 126.41 / 244.06 | 21.4% |
| **SP-SepMixer-v2-L2** | **131.62** / 150.06 / 209.66 | **135.66** / 154.63 / 214.57 | 27.1% |
| **MLP-Mixer-L1** | **194.01** / 218.30 / 283.30 | **197.71** / 222.62 / 287.09 | 39.5% |

#### (2) `nr_ssb_ce_oai` 단독 커널 벤치마크 (`test_c_equivalence_avx2`, `AVX2=1`)
- `sp_sepmixer_v2_l1`: **104.80 µs/SSB**
- `sp_sepmixer_v2_l2`: **144.98 µs/SSB**
- `mlp_mixer_l1_s48`: **207.70 µs/SSB**

#### (3) 라이브 USRP B210 `nr-uesoftmodem` 실측 지연시간 (`OAI_PBCH_STATS=1`, `powersave` 거버너)
| CE Mode | `ce_us` 평균 범위 (µs) | `ce_us` 최대 (µs) | `slot_us` 평균 범위 (µs) | `slot_us` 최대 (µs) | 500 µs 슬롯 대비 (평균) |
|---|---:|---:|---:|---:|---:|
| **FIR** | 3.72 ~ 3.88 | 18.73 | 55.15 ~ 74.25 | 225.08 | 11.0 ~ 14.9% |
| **YeDNN** | 163.64 ~ 188.38 | 285.89 | 216.27 ~ 238.76 | 390.75 | 43.3 ~ 47.8% |
| **SP-SepMixer-v2-L1** | 406.95 ~ 421.40 | 743.55 | 456.97 ~ 477.48 | 826.20 | 91.4 ~ 95.5% |
| **SP-SepMixer-v2-L2** | 528.27 ~ 544.32 | 968.76 | 580.67 ~ 608.32 | 3470.95 | 116.1 ~ 121.7% |
| **MLP-Mixer-L1** | 738.55 ~ 787.88 | 1575.23 | 793.52 ~ 841.60 | 1656.55 | 158.7 ~ 168.3% |

> **참고:** `SP-SepMixer-v2`는 파라미터 수(`22.5k`/`29.1k`)가 `YeDNN`(`535k`)보다 훨씬 적지만, Stage A SP 프론트엔드(60-IFFT/240-FFT 및 위상 정렬)와 LayerNorm/GELU/Depthwise Conv 등 비정형 연산 비율이 높아 단일 4-layer dense GEMV+ReLU인 `YeDNN`보다 실측 지연시간이 약 2.8~3.6배 길게 나타납니다. 또한 `powersave` 거버너 + 20 ms 주기 콜드 캐시 환경의 라이브 실행에서는 고립 벤치마크 대비 약 4.0~4.5배 느려지므로, `SP-SepMixer-v2-L2`(`slot_us avg 580.67~608.32 µs`) 및 `MLP-Mixer-L1`(`slot_us avg 793.52~841.60 µs`)의 실시간 마진 확보를 위해서는 `performance` 거버너 설정 및 프론트엔드/블록 경량화가 필요합니다.

---

## 5. 실시간 USRP B210 OTA 상용망 측정 결과 (LG U+ 3.450 GHz)

### 5.1 측정 조건
- **장비 및 채널:** USRP B210 (`serial: 3218D08`, `Bus 002 Device 004`), `-C 3450000000 -r 51 --numerology 1 --band 78 --ue-nb-ant-rx 1 --ue-nb-ant-tx 1 --ue-fo-compensation --ssb 210 --non-stop --usrp-args type=b200`
- **주의사항:** 3.450 GHz 실내 수신 환경에 동일 통신사 인접 셀 **`PCI 429`**와 **`PCI 960`**이 공존하므로, 저이득(`48~52`) 및 일부 실행에서는 초기 동기에 포착되는 셀(`PCI`)과 빔(`ssb=0/4/6`)이 실행마다 달라질 수 있습니다. 모든 25회 실행에서 UHD 오버플로(`ovf`)는 **0건**이었습니다.

### 5.2 `--ue-rxgain`별 실시간 PBCH CRC 통과율
| `--ue-rxgain` | 관측 `RSRP` (`dB/RE`) | **FIR**                                           | **YeDNN**                                | **SP-SepMixer-v2-L1**                    | **SP-SepMixer-v2-L2**              | **MLP-Mixer-L1**                         |
| -------------: | -------------------: | -------------------------------------------------: | ----------------------------------------: | ----------------------------------------: | ----------------------------------: | ----------------------------------------: |
| **72**        | `29 ~ 32`           | `6/16` (`37.50%`, `PCI 429`, `init 1/12`, `SIB1`) | `30/30` (**100.00%**, `PCI 960`, `SIB1`) | `20/20` (**100.00%**, `PCI 960`, `SIB1`) | `440/440` (**100.00%**, `PCI 960`) | `10/10` (**100.00%**, `PCI 429`, `SIB1`) |
| **64**        | `22 ~ 23`           | `375/514` (`72.96%`, `PCI 429`)                   | `290/290` (**100.00%**, `PCI 429`)       | `80/80` (**100.00%**, `PCI 429`, `SIB1`) | `540/540` (**100.00%**, `PCI 429`) | `540/540` (**100.00%**, `PCI 429`)       |
| **56**        | `16 ~ 17`           | `86/502` (`17.13%`, `PCI 429`)                    | `509/540` (**94.26%**, `PCI 429`)        | `268/292` (**91.78%**, `PCI 429`)        | `427/547` (**78.06%**, `PCI 429`)  | `540/540` (**100.00%**, `PCI 429`)       |
| **52**        | `12 ~ 14`           | `0/31` init fail (**0.00%**)                      | `522/530` (**98.49%**, `PCI 429`)        | `507/510` (**99.41%**, `PCI 429`)        | `520/520` (**100.00%**, `PCI 429`) | `406/541` (`75.05%`, `PCI 960`)          |
| **48**        | `10 ~ 12`           | `0/24` init fail (**0.00%**)                      | `179/353` (**50.71%**, `PCI 960`)        | `98/344` (`28.49%`, `PCI 960`)           | `58/528` (`10.98%`, `PCI 429`)     | `8/236` (`3.39%`, `PCI 960`)             |

- `--ue-rxgain 72`에서 일부 실행의 추적 횟수가 `10~30`회로 짧은 이유는 `SIB1 decoded` 이후 RACH 시도 → Msg2 실패 → `IDLE` 전환 및 중심주파수 재탐색(`3400.86 MHz`)으로 트래킹 루프를 빠져나가기 때문입니다.
- `--ue-rxgain 56`(동일 `PCI 429`, `RSRP 16~17 dB/RE`)에서 `FIR` 17.13% 대비 AI 4종은 78.06~100.00%를 유지했고, `--ue-rxgain 52`에서는 `FIR`가 초기 동기(`0/31`)부터 실패한 반면 `YeDNN`(98.49%), `SP-SepMixer-v2-L1`(99.41%), `SP-SepMixer-v2-L2`(100.00%) 모두 98% 이상을 유지했습니다.

---

## 6. 재현 커맨드 (오프라인 & 실시간 USRP B210)

### 6.1 오프라인 덤프 CRC 통과율 + 지연시간 측정
```bash
cd /home/i2coinslab/workspace/oai5g/build_yednn
./nr_ssb_dump_eval -F ../field_dump_01/lgu_40ms.dat -c 210 -R 51 -m 1 -f 3450000000 \
  -n 100 -s -8 -S 4 -d 1 -I -B 2000 -L -1
```

### 6.2 실시간 USRP B210 OTA 측정
```bash
# 1) 연속 트래킹 CRC Pass Rate + ce_us / slot_us 지연시간 측정 (OAI_PBCH_STATS=1)
cd /home/i2coinslab/workspace/oai5g/build_yednn
LD_LIBRARY_PATH=. OAI_PBCH_CE_MODE=sp_l2 OAI_PBCH_STATS=1 \
  timeout -s INT 10s ./nr-uesoftmodem -C 3450000000 -r 51 --numerology 1 --band 78 \
  --ue-nb-ant-rx 1 --ue-nb-ant-tx 1 --ue-fo-compensation \
  --ssb 210 --non-stop --usrp-args type=b200 --ue-rxgain 56

# 2) 초기 동기 반복 CRC Pass Rate 측정 (30초 후 자동 종료)
cd /home/i2coinslab/workspace/oai5g
python3 tools/scripts/run_usrp_pbch_eval.py \
  --build-dir build_yednn --ce-mode sp_l2 \
  -C 3450000000 -r 51 --numerology 1 --band 78 --ssb 210 \
  --no-threequarter-fs -g 56 --duration 30
```
