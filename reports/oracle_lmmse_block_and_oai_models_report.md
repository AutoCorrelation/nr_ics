# Oracle LMMSE 근접·추월 블록 구조 탐색 및 OAI 경량화 / Pareto 최적 모델 최종 보고서

본 보고서는 5G NR 초기 접속 SSB PBCH DM-RS(`240×3 = 720 RE`, 파일럿 `60+24+60 = 144 RE`, Multi-PCI `v = PCI mod 4`) 환경에서 공정한 학습·추론 조건 하에 **Oracle LMMSE 성능을 잡는 물리 기반 블록 구조(`U1WienerDC`)** 를 도출하고, 이를 기반으로 제작한 **두 종의 최종 모델**(`U1WienerDC-OAI-Lite`, `U1WienerDC-Pareto`)의 종합 검증 결과를 정리합니다.

---

## 1. 공정 평가 프로토콜 및 Oracle LMMSE 계층 정의

- **데이터셋 / 분할**: Sionna 2.2+ 기반 USRP n78 Step 1 프리셋(`tdl_b_usrp_n78_step1` NLOS, `tdl_d_usrp_n78_step1` LOS, `3.5 GHz`, `30 kHz SCS`, `N_FFT = 512`, `Residual STO = ±4 samples`, `Residual CFO = ±350 Hz (±4.2°/sym)`), 궤적 단위 Zero-Leakage `12,000 / 4,000 / 4,000` 분할, `seed = 42`.
- **공정 추론 계약**: 모든 실용 모델(고전 기법 및 신경망)은 추론 시 **오직 `(r_p, pci)`** 만 입력받으며, 실제 `sigma2`, `STO`, `CFO`, 시나리오 라벨을 전혀 사용하지 않습니다 (`pci`는 `v = pci mod 4` 기저 조회에만 사용).
- **정밀도**: 전 학습·추론·평가 파이프라인을 순수 `float32 / complex64` (`bfloat16` autocast 미사용)로 통일했습니다.
- **이론적 하한 참고치 (Oracle Bounds — 실용 경쟁 모델 아님)**:
  1. `Oracle_TestPop2D`: 테스트셋 모집단 공분산 기반 2D-LMMSE (True SNR 사용).
  2. `Oracle_STO_CFO_Cond`: 프레임별 정확한 `(STO, CFO, SNR)`로 공분산을 조건화한 2D-LMMSE.
  3. `Oracle_Bucket_STO_CFO`: 지연 확산 버킷 + 정확한 `(STO, CFO, SNR)` 조건부 2D-LMMSE.
  4. `Oracle_PerFrame_Rank1`: 프레임별 참 채널 `h`를 사용하는 Rank-1 이상적 하한 (Eq. 44-45).

---

## 2. Stage-1: 4종 후보 블록 구조 탐색 및 Ablation

동일 조건(통합 TDL-B+D, `80 epochs`, `float32`)에서 `src/models/delay_ce.py`에 구현된 4종의 `v`-불변 · `U(1)` 등변 · `R_+` 스케일 등변 지연-부분공간 블록을 비교했습니다 ([oracle_block_discovery.csv](file:///c:/workspace/nr_ics/reports/oracle_block_discovery.csv), [oracle_block_discovery.json](file:///c:/workspace/nr_ics/reports/oracle_block_discovery.json)).

| 모델 / Ablation | Params | FLOPs / SSB | TDL-B 평균 | TDL-D 평균 | 20 dB SSS-Hole (B / D) | 비고 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`B1_u1_wiener_dc` (선정)** | **`48,632`** | **`5.750M`** | **`-14.33 dB`** | **`-16.94 dB`** | **`-31.10 / -31.91 dB`** | `B2`와 0.02 dB 이내, FLOPs **2.15× 절감** |
| `B2_delay_attn_dc` | `81,752` | `12.352M` | `-14.35 dB` | `-16.94 dB` | `-31.32 / -32.09 dB` | 지연 어텐션 오버헤드 과다 |
| `B3_dyn_wiener_3x3_dc` | `87,952` | `7.737M` | `-14.33 dB` | `-16.95 dB` | `-31.26 / -32.00 dB` | OOD 동기 오차 상대 취약 |
| `B4_dual_domain_df_dc` | `54,703` | `7.291M` | `-14.34 dB` | `-16.95 dB` | `-31.42 / -32.24 dB` | FLOPs +27% 대비 이득 미미 |
| `Abl_B1_no_align` | `48,270` | `7.009M` | `-14.32 dB` | `-16.92 dB` | `-30.97 / -31.72 dB` | Coherent 정렬 제거 영향 |
| `Abl_B1_no_dc` | `47,084` | `5.437M` | `-14.28 dB` | `-16.90 dB` | **`-28.92 / -29.42 dB`** | **20 dB SSS-홀 +2.18 / +2.49 dB 급락** |
| `Saved_phase_equiv_hybrid` | `493,910` | `28.653M` | `-13.95 dB` | `-16.12 dB` | `-29.17 / -30.45 dB` | 기존 최고 신경망 (5× 무거움) |

### 핵심 설계 원리
1. **정확한 `v`-불변 지연 부분공간 (`k_rel = k - v`)**: `F0 (60×D)`, `F1 (24×D)`, Gram `G0, G1`이 모든 `v ∈ {0..3}`에 대해 동일하며 (`< 1e-13`), `D=40`만으로 TDL-B/D 채널을 `-133.1 dB`까지 표현합니다. 최종 합성 `F_syn[v]`만 `v`를 참조해 RB 경계 불연속이 제거됩니다.
2. **Blind Coherent Front-End**: `U(1)`·`R_+` 엄밀 불변 128-pt unit-L2 Hann IFFT 잡음 분산 추정(`noise_hat`, `0.61 dB MAE`) + bounded 256-pt Periodogram + Soft Gate `(g_f, g_t)` 위상 정렬.
3. **Analytic HQS Data-Consistency + Bias-Free 복소 경로**: 복소 경로의 bias를 완전히 제거하고 `U(1)`-불변 38+C차원 실수 Wiener 게이트로 제어해 임의 위상(`U(1)`)·이득(`R_+`) 등변성을 수학적으로 보장합니다.

---

## 3. Stage-2: 최종 경량화 업그레이드 및 사이징 스윕

Stage-1 진단 결과(`-8 dB` 경계 수축 바이어스 + 2-심볼 Periodogram 피크 오차)를 해결하기 위해 다음 3가지를 적용해 `120 epochs` 학습했습니다 ([stage2_sizing_sweep.json](file:///c:/workspace/nr_ics/reports/stage2_sizing_sweep.json)):
- **Exact Low-Rank Eigen-HQS (`eig_tol=1e-8`)**: `D=36` → `(r0=25, r1=18)`, `D=40` → `(r0=27, r1=20)`으로 활성 고유부분공간만 계산해 연산량을 대폭 축소.
- **3-심볼 144-파일럿 Bounded-CFO Periodogram**: `[-16, -8, 0, +8, +16]°/sym` 탐색으로 TDL-D `-8 dB` STO MAE를 `0.228 → 0.173 samp`로 개선.
- **Bayes-비편향 SNR-정규화 선형 MSE 손실 (`[-11, +23] dB`)**: `(pbch_mse + 0.05·full_mse) / (0.0008 + 0.14·10^{-SNR/10})`.

| 후보 모델 | 선택 | Params | FLOPs / SSB | TDL-B 평균 | TDL-D 평균 | B+D 통합 평균 | OOD 20 dB (B / D) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `U1WienerDC_OAI_Lite_C16` | **OAI-Lite** | **`9,094`** | **`1.226M`** | `-14.25 dB` | `-16.70 dB` | **`-15.473 dB`** | `-30.05 / -30.48 dB` |
| `U1WienerDC_OAI_Lite_C20` | — | `12,270` | `1.527M` | `-14.28 dB` | `-16.75 dB` | `-15.517 dB` | `-30.16 / -30.57 dB` |
| `U1WienerDC_Pareto_M` | **Pareto-Pro** | **`30,904`** | **`3.753M`** | **`-14.40 dB`** | **`-16.86 dB`** | **`-15.631 dB`** | **`-30.54 / -30.84 dB`** |
| `U1WienerDC_Pareto_L` | — | `48,632` | `5.585M` | `-14.43 dB` | `-16.90 dB` | `-15.661 dB` | `-30.61 / -30.90 dB` |

---

## 4. 최종 공정 평가 결과 (9-SNR, Polar SCL-8 BLER, Low-SNR v1, OOD)

### 4.1 복잡도 및 메모리 비교 (`500 µs` 슬롯 예산 기준)

| 기법 | FLOPs / SSB | Params | FP32 메모리 | Python CPU (mean) |
| :--- | :---: | :---: | :---: | :---: |
| `LS + FIR (OAI filt8)` | `0.0046M` | `5,184` | `0.020 MB` | `21.27 µs` |
| `LS + 2D Linear` | `0.0043M` | `6,000` | `0.023 MB` | `18.28 µs` |
| `1D-LMMSE` | `0.275M` | `276,480` | `1.055 MB` | `18.18 µs` |
| `Sample 2D-LMMSE (on r_p)` | `0.828M` | `829,440` | `3.164 MB` | `18.13 µs` |
| `Saved_lite_gated_low_snr` | `2.516M` | `52,572` | `0.201 MB` | `2,236.08 µs` |
| `Saved_spectral_delay_12x3` | `8.620M` | `235,864` | `0.900 MB` | `1,602.30 µs` |
| `Saved_phase_equiv_hybrid` | `28.653M` | `493,910` | `1.884 MB` | `3,545.33 µs` |
| **`U1WienerDC-OAI-Lite`** | **`1.226M`** | **`9,094`** | **`0.035 MB`** | `8,500.71 µs`* |
| **`U1WienerDC-Pareto`** | **`3.753M`** | **`30,904`** | **`0.118 MB`** | `13,906.09 µs`* |

\* Python PyTorch eager 런타임 기준이며 작은 연산 다수의 커널 디스패치 오버헤드가 지배적입니다. Linux C11 배포 코드는 `-O3 -march=native` 및 zero-malloc 고정 버퍼로 실행됩니다.

### 4.2 TDL-B (NLOS, USRP n78 Step 1) — 9-SNR 요약 & 20 dB 경계/SSS-홀

| 기법 | 9-SNR 평균 | -8 dB (BLER) | -6 dB (BLER) | 20 dB | RB-Edge Gap (20 dB) | SSS-Hole (20 dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `LS + FIR (OAI filt8)` | `-4.02 dB` | `+5.84` (99.95%) | `+3.83` (92.62%) | `-21.91` | `0.0056` | `+0.46` |
| `1D-LMMSE` | `-10.43 dB` | `-3.51` (69.25%) | `-4.57` (10.72%) | `-25.55` | `0.0086` | `-2.20` |
| `Sample 2D-LMMSE (on r_p)` | `-13.22 dB` | `-5.78` (32.27%) | `-7.08` (1.55%) | `-28.08` | `0.3781` | `-29.28` |
| `Saved_spectral_delay_12x3` | `-13.71 dB` | `-5.81` (30.08%) | `-7.24` (1.68%) | `-28.97` | `1.3624` | `-25.08` |
| `Saved_phase_equiv_hybrid` | `-13.95 dB` | `-5.78` (30.70%) | `-7.31` (1.55%) | `-29.45` | `0.4050` | `-29.17` |
| **`U1WienerDC-OAI-Lite` (1.23M)** | **`-14.25 dB`** | **`-6.22` (27.52%)** | **`-7.56` (1.38%)** | **`-30.19`** | `0.4938` | **`-31.14`** |
| **`U1WienerDC-Pareto` (3.75M)** | **`-14.40 dB`** | **`-6.36` (26.32%)** | **`-7.65` (1.18%)** | **`-30.65`** | **`0.3289`** | **`-31.49`** |
| *`Oracle_TestPop2D` [Ref]* | *`-13.26 dB`* | *`-5.80` (32.20%)* | *`-7.10` (1.60%)* | *`-28.13`* | *`0.3729`* | *`-29.35`* |
| *`Oracle_STO_CFO_Cond` [Ref]* | *`-14.42 dB`* | *`-6.88` (21.85%)* | *`-8.12` (0.97%)* | *`-30.12`* | *`0.3329`* | *`-30.47`* |
| *`Oracle_Bucket_STO_CFO` [Ref]* | *`-15.15 dB`* | *`-7.22` (19.70%)* | *`-8.53` (0.65%)* | *`-31.26`* | *`0.2501`* | *`-31.91`* |
| *`Oracle_PerFrame_Rank1` [Ref]* | *`-23.53 dB`* | *`-13.90` (4.32%)* | *`-15.63` (0.05%)* | *`-41.61`* | *`0.0005`* | *`-41.55`* |

- **`U1WienerDC-OAI-Lite`** 는 **1.23M FLOPs**로 `Oracle_TestPop2D`를 전 SNR(9/9) 추월하고, `Oracle_STO_CFO_Cond`를 **5 dB (`-16.76` vs `-16.57`), 10 dB (`-21.34` vs `-21.00`), 20 dB (`-30.19` vs `-30.12`)** 에서 추월했습니다.
- **`U1WienerDC-Pareto`** 는 **3.75M FLOPs**로 `Oracle_STO_CFO_Cond`와의 9-SNR 평균 격차를 **`0.02 dB`** 로 좁혔으며 **2~20 dB 구간 전체**와 **20 dB SSS-홀(`+1.02 dB`)** 에서 추월했습니다.

### 4.3 TDL-D (LOS, USRP n78 Step 1) — 9-SNR 요약 & 20 dB 경계/SSS-홀

| 기법 | 9-SNR 평균 | -8 dB (BLER) | -6 dB (BLER) | 20 dB | RB-Edge Gap (20 dB) | SSS-Hole (20 dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `LS + FIR (OAI filt8)` | `-4.05 dB` | `+5.83` (99.92%) | `+3.83` (89.90%) | `-22.12` | `0.0071` | `-0.16` |
| `1D-LMMSE` | `-11.86 dB` | `-4.53` (41.38%) | `-5.76` (1.03%) | `-26.60` | `0.0088` | `-4.83` |
| `Sample 2D-LMMSE (on r_p)` | `-14.63 dB` | `-7.23` (12.40%) | `-8.65` (0.03%) | `-28.73` | `0.2388` | `-30.07` |
| `Saved_spectral_delay_12x3` | `-15.52 dB` | `-7.50` (10.78%) | `-9.36` (0.05%) | `-29.25` | `1.1878` | `-25.56` |
| `Saved_phase_equiv_hybrid` | `-16.12 dB` | `-8.00` (9.10%) | `-9.91` (0.00%) | `-30.31` | `0.1479` | `-30.45` |
| **`U1WienerDC-OAI-Lite` (1.23M)** | **`-16.70 dB`** | **`-9.48` (5.50%)** | **`-10.99` (0.00%)** | **`-30.63`** | `0.1747` | **`-31.95`** |
| **`U1WienerDC-Pareto` (3.75M)** | **`-16.86 dB`** | **`-9.75` (5.30%)** | **`-11.10` (0.00%)** | **`-30.95`** | **`0.1132`** | **`-32.30`** |
| *`Oracle_TestPop2D` [Ref]* | *`-14.64 dB`* | *`-7.23` (12.30%)* | *`-8.65` (0.03%)* | *`-28.78`* | *`0.2372`* | *`-30.12`* |
| *`Oracle_STO_CFO_Cond` [Ref]* | *`-17.44 dB`* | *`-11.17` (3.28%)* | *`-12.32` (0.00%)* | *`-30.51`* | *`0.1059`* | *`-31.53`* |
| *`Oracle_Bucket_STO_CFO` [Ref]* | *`-17.95 dB`* | *`-11.25` (3.12%)* | *`-12.45` (0.00%)* | *`-31.75`* | *`0.0577`* | *`-33.31`* |
| *`Oracle_PerFrame_Rank1` [Ref]* | *`-23.53 dB`* | *`-13.86` (2.27%)* | *`-15.64` (0.00%)* | *`-41.60`* | *`0.0000`* | *`-41.58`* |

### 4.4 Low-SNR v1 벤치마크 (`-6 ~ -2 dB` MIB CRC Waterfall 구간)

| 기법 | TDL-B `win_NMSE` | TDL-B `CRC@-6` | TDL-B `minSNR≤1%` | TDL-D `win_NMSE` | TDL-D `CRC@-6` | TDL-D `minSNR≤1%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `LS + FIR (OAI filt8)` | `+1.83 dB` | `7.38%` | `-2.0 dB` | `+1.83 dB` | `10.10%` | `-3.0 dB` |
| `1D-LMMSE` | `-5.81 dB` | `89.28%` | `-4.0 dB` | `-7.16 dB` | `98.98%` | `-5.0 dB` |
| `Sample 2D-LMMSE` | `-8.51 dB` | `98.45%` | `-5.0 dB` | `-10.17 dB` | `99.98%` | `-6.0 dB` |
| `Saved_lite_gated_low_snr` | `-8.78 dB` | `98.47%` | `-5.0 dB` | `-11.89 dB` | `100.0%` | `-7.0 dB` |
| `Saved_phase_equiv_hybrid` | `-8.91 dB` | `98.45%` | `-5.0 dB` | `-11.66 dB` | `100.0%` | `-6.0 dB` |
| **`U1WienerDC-OAI-Lite`** | **`-9.11 dB`** | **`98.62%`** | `-5.0 dB` | **`-12.45 dB`** | **`100.0%`** | **`-7.0 dB`** |
| **`U1WienerDC-Pareto`** | **`-9.21 dB`** | **`98.83%`** | `-5.0 dB` | **`-12.57 dB`** | **`100.0%`** | **`-7.0 dB`** |
| *`Oracle_PerFrame_Rank1` [Ref]* | *`-17.68 dB`* | *`99.95%`* | *`-7.0 dB`* | *`-17.65 dB`* | *`100.0%`* | *`-7.0 dB`* |

### 4.5 OOD 동기 오차 강건성 (`±8 samples / ±700 Hz`, 학습 대비 2×)

| 기법 | TDL-B 0 dB (drop) | TDL-B 20 dB (drop) | TDL-D 0 dB (drop) | TDL-D 20 dB (drop) |
| :--- | :---: | :---: | :---: | :---: |
| `Sample 2D-LMMSE` | `-7.96` (**`+3.52`**) | `-14.13` (**`+13.95`**) | `-6.09` (**`+7.09`**) | `-11.28` (**`+17.45`**) |
| `Saved_spectral_delay_12x3` | `-9.20` (**`+2.67`**) | `-16.65` (**`+12.32`**) | `-8.34` (**`+5.97`**) | `-12.70` (**`+16.56`**) |
| `Saved_phase_equiv_hybrid` | `-11.99` (`+0.17`) | `-28.74` (`+0.70`) | `-14.43` (`+0.44`) | `-29.97` (`+0.35`) |
| **`U1WienerDC-OAI-Lite`** | **`-12.18` (`+0.16`)** | **`-30.05` (`+0.15`)** | **`-15.00` (`+0.24`)** | **`-30.48` (`+0.15`)** |
| **`U1WienerDC-Pareto`** | **`-12.24` (`+0.19`)** | **`-30.54` (`+0.12`)** | **`-15.11` (`+0.26`)** | **`-30.84` (`+0.11`)** |
| *`Oracle_STO_CFO_Cond` [Ref]* | *`-12.52` (`-0.04`)* | *`-30.10` (`+0.02`)* | *`-15.96` (`+0.01`)* | *`-30.50` (`+0.01`)* |

---

## 5. Pure C11 OAI 포팅 및 검증

- **구현 파일**: [nr_ssb_delay_ce.h](file:///c:/workspace/nr_ics/c_port/include/nr_ssb_delay_ce.h), [nr_ssb_delay_ce.c](file:///c:/workspace/nr_ics/c_port/src/nr_ssb_delay_ce.c), [oai_nr_pbch_delay_ce_hook.h](file:///c:/workspace/nr_ics/c_port/include/oai_nr_pbch_delay_ce_hook.h), [oai_nr_pbch_delay_ce_hook.c](file:///c:/workspace/nr_ics/c_port/src/oai_nr_pbch_delay_ce_hook.c), [test_nr_ssb_delay_ce.c](file:///c:/workspace/nr_ics/c_port/tests/test_nr_ssb_delay_ce.c)
- **Export 산출물**: [u1_wiener_dc_oai_lite.bin](file:///c:/workspace/nr_ics/c_port/weights/u1_wiener_dc_oai_lite.bin) (`341.7 KB`, 사전계산 기저 포함 `87,461 floats`), [u1_wiener_dc_oai_lite.h](file:///c:/workspace/nr_ics/c_port/weights/u1_wiener_dc_oai_lite.h) (`1,547.7 KB`), [golden_delay_ce_vectors.bin](file:///c:/workspace/nr_ics/c_port/tests/golden_delay_ce_vectors.bin) (`16 cases`, `198.2 KB`)
- **Pure-NumPy C11 미러 검증** ([export_oai_c_delay_ce.py](file:///c:/workspace/nr_ics/scripts/export_oai_c_delay_ce.py)):
  - `max_abs_err = 9.537e-07`, `rel_diff = -131.27 dB`
  - `4096× scale_err = 0.000e+00`, `U(1) phase_err = 6.336e-07`
  - 참고: 본 Windows 호스트에는 로컬 `gcc`/`clang`/`cl`이 없으므로 Linux OAI 빌드 환경에서 `cd c_port && make test-delay-ce && make test-delay-ce-static`로 네이티브 컴파일 및 golden vector 테스트를 즉시 수행할 수 있습니다 ([README_OAI_INTEGRATION.md](file:///c:/workspace/nr_ics/c_port/README_OAI_INTEGRATION.md)).

---

## 6. 산출물 목록

- **모델 체크포인트**: [u1_wiener_dc_oai_lite.pt](file:///c:/workspace/nr_ics/models/u1_wiener_dc_oai_lite.pt), [u1_wiener_dc_pareto.pt](file:///c:/workspace/nr_ics/models/u1_wiener_dc_pareto.pt)
- **평가 데이터**: [final_oracle_ce_9snr_eval.csv](file:///c:/workspace/nr_ics/reports/final_oracle_ce_9snr_eval.csv), [final_oracle_ce_9snr_eval.json](file:///c:/workspace/nr_ics/reports/final_oracle_ce_9snr_eval.json), [final_oracle_ce_low_snr_eval.csv](file:///c:/workspace/nr_ics/reports/final_oracle_ce_low_snr_eval.csv), [final_oracle_ce_low_snr_eval.json](file:///c:/workspace/nr_ics/reports/final_oracle_ce_low_snr_eval.json)
- **그래프**: [oracle_ce_nmse_bler_curves.png](file:///c:/workspace/nr_ics/reports/figures/oracle_ce_nmse_bler_curves.png), [oracle_ce_pareto_frontier.png](file:///c:/workspace/nr_ics/reports/figures/oracle_ce_pareto_frontier.png)
- **인터랙티브 아키텍처 설명서**: [u1_wiener_dc_architecture.html](file:///C:/Users/i2coinslab/.gemini/antigravity/brain/54a52fed-5741-4381-ba66-848ace65e9b8/u1_wiener_dc_architecture.html)
- **테스트**: [test_delay_ce.py](file:///c:/workspace/nr_ics/tests/test_delay_ce.py) (`8/8 PASS`), [test_low_snr_sim.py](file:///c:/workspace/nr_ics/tests/test_low_snr_sim.py) (`4/4 PASS`), [test_mixers.py](file:///c:/workspace/nr_ics/tests/test_mixers.py) (`4/4 PASS`)
