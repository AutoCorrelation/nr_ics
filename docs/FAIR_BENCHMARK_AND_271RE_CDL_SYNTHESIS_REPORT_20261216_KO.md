# 5G NR SSB/PBCH AI 채널 추정 통합 실험 및 후속 검증 종합 보고서 (`2026-12-17` 기준)

> **기준일:** 2026-12-17  
> **표준 비교 프로토콜:** `AGENTS.md` Canonical Benchmark Harness ([benchmark_fair_arch_default.json](file:///C:/workspace/nr_ics/configs/benchmark_fair_arch_default.json))  
> **포함 실험 시리즈:**  
> - 기본 공정 트랙: `run_17` (`398-RE TDL` + `500회 BLER`), `run_18` (`144-RE Raw LS TDL`), `run_19` (`144-RE NRdump CDL vs TDL` 공정성 진단), `run_20` (`271-RE dmrs_sss CDL-C/D seed=42` + `BLER Waterfall` + `NRdump Cond. BLER & EVM`), 기준선 `run_15`·`run_16`  
> - 후속 검증 트랙 (`OAI C 포팅 제외`): `bler_waterfall_271re_cdl_500` (`6시나리오 3 km/h 포함 500회/pt`), `fixed_snr_sweep_271re_cdl` (`-6 / -8 dB` DS·Speed·CFO·STO 1D 스윕), `run_21_fair_271re_tdl` (`271-RE TDL-BCD Source-Val` + `NRdump` + `CDL vs TDL 대칭 비교`), `bler_waterfall_271re_tdl_500` (`6시나리오 3 km/h 포함 500회/pt`)  
> **공통 물리 규격:** 3GPP 3.5 GHz (`n78`, $\text{SCS}=30\text{ kHz}$), Time-Domain SSB (`N_FFT=1024`, `N_CP=72`, `fs=30.72 MHz`), `1T1R`, `seed=42`, `AdamW(lr=1e-3, wd=1e-4)`, Warmup+Cosine `300 epochs`, `batch_size=256`

---

## 1. 핵심 요약 (Executive Summary)

1. **`271-RE (dmrs_sss)` 실측 적합 파이프라인 확립 (`run_20`):**
   - 상용 기지국·실측 신호에서 발생 가능한 **PSS 전력 부스팅(Power Boosting)으로 인한 EPRE 불일치를 제거**하기 위해 PSS 심볼(`l=0`)을 입력에서 배제하고 `DM-RS (144 RE) + SSS (127 RE) = 271 RE`를 사용하는 `pilot_mode="dmrs_sss"`를 신규 구현·검증했습니다. (`l=0` PSS 심볼에 $\sqrt{2}$ 스케일 및 임의 섭동을 가해도 5개 모델 모두 출력 변동 `0.0` 검증 완료.)
   - 모든 모델의 출력 헤드를 비선형 포화가 없는 **Unbounded Linear 출력**으로 점검·확정했으며, `MLP1`과 `YeDNN (drop=0.1)` 은닉 활성화는 `LeakyReLU(0.01)`로 구성하고, 이전 TDL BLER 열위 모델(`ReEsNet`, `YeDNN drop=0.0`)은 비교군에서 제외했습니다.

2. **`271-RE CDL-C/D` 합성 성능 및 `NRdump` 실측 성능 1·2위 구도:**
   - 합성 테스트셋(`N=2,000`, `CDL-C/D`)에서는 **`ViT (Blind, L=1, d=128)`** (`-13.476 dB`, `155K` params, `26.22 MFLOPs`)과 **`MLP-Mixer (L=1, C=64)`** (`-13.418 dB`, `60K` params, `8.85 MFLOPs`)가 `0.058 dB` 차의 공동 최상위권을 형성해 `YeDNN` (`-12.753 dB`), `MLP1` (`-12.030 dB`), `Linear` (`-11.618 dB`), `LS + 1D Interp` (`+1.131 dB`)를 큰 폭으로 앞섰습니다.
   - 합성 PBCH BLER(`Polar SCL L=8`)에서는 `MLP-Mixer`, `YeDNN (drop=0.1, LeakyReLU)`, `ViT` 3종이 `-8 dB` 기준 **`35.0~35.5%`** 로 사실상 동률을 기록하며 `MLP1` (`50.0%`), `Linear` (`53.5%`), `LS` (`99.5%`)를 압도했습니다.
   - 실측 `NRdump` 26개 윈도우 기반 AWGN 스윕(`Conditional BLER & EVM` 전용, `-10 ~ +10 dB` 및 `-10 ~ 0 dB` 2 dB 간격)에서는 **`MLP-Mixer (L=1, C=64)`** 가 **`-8 dB` `52.38%` / `-6 dB` `11.11%`** 로 전체 1위를 달성했고, `YeDNN (drop=0.1, LeakyReLU)` (`-8 dB` `57.14%`), `ViT (Blind)` (`61.90%`), `Practical 2D LMMSE` (`80.95%`), `LS + 2D Interp` (`100.00%`) 순이었습니다.

3. **전체 공정 티어(`144-RE` / `271-RE` / `398-RE`)를 관통하는 아키텍처 일관성:**
   - `TDL-BCD Source-Val → TDL-AE OOD` 대조군(`run_17` `398-RE`, `run_18` `144-RE`)과 `CDL-C/D` 본 실험(`run_20` `271-RE`) 모두에서 **구조화된 경량 토큰/패치 믹싱 모델(`ViT (Blind)`, `MLP-Mixer`)** 이 NMSE·BLER·일반화·과적합 억제 전 항목에서 최상위권을 유지했습니다.
   - 특히 **`MLP-Mixer (L=1, C=64)`** 는 **약 `49K~60K` 파라미터 / `4.98~8.85 MFLOPs`** 로 `ViT` 대비 파라미터 약 `1/2.6~1/3.0`, 연산량 약 `1/3` 수준이면서도 `CDL-C/D` NMSE 격차가 `0.06 dB`, `TDL-OOD` 격차가 `0.14~0.16 dB` 이내에 불과해 **파레토 최적(Pareto-Optimal) 배포 후보**로 확인되었습니다.

4. **후속 고정밀 `500회/pt` BLER Waterfall (`3 km/h` 보행자 포함) 및 고정 SNR(`-6 / -8 dB`) 4변수 스윕 검증:**
   - `bler_waterfall_271re_cdl_500` (`54,000` 그리드, `1474.0s`)에서 **`MLP-Mixer`**가 6개 시나리오 통합 BLER 전 핵심 구간(`-8 dB` `36.6%`, `-7 dB` `18.2%`, `-6 dB` `11.6%`, `-5 dB` `6.4%`) 1위를 달성했습니다. 보행자(`3 km/h`, `DS=100ns`) 조건에서는 채널 정지/평탄 깊은 페이딩으로 인해 `CDL-C` `-5 dB` BLER(`19.2~19.8%`)이 고속/고지연(`DS=300ns, 120 km/h`, `1.2~2.6%`)보다 훨씬 높게 유지됨을 정량 확인했습니다.
   - `fixed_snr_sweep_271re_cdl` (`200 trials/pt`, `714.0s`)에서는 **`MLP-Mixer`**와 **`ViT (Blind)`**가 `DS`(`50~400 ns`), `Speed`(`0~150 km/h`), `CFO`(`-600~+600 Hz`), `STO`(`-8~+8 samp`) 전 축에서 전 모델 최상위 NMSE·BLER을 유지했고, `UE Speed`(`0~150 km/h`) 변동보다 **대형 `DS`(`300~400 ns`)·극단 `CFO`(`±600 Hz`)·양(+) 방향 `STO`(`+8 samp`)**가 채널 추정 정확도를 더 크게 제약함을 확인했습니다.

5. **`271-RE` 완전 대칭 `CDL-C/D` vs `TDL-BCD` 실측 비교 (`run_20` vs `run_21`, `Conditional BLER & EVM` 전용):**
   - 과거 `144-RE` `run_19`에서 `DD-NMSE` (`SNR >= 10 dB` 외삽 편향)로 `TDL-BCD`가 앞서 보였던 것과 달리, `DD-NMSE`를 배제하고 동일 `271-RE (dmrs_sss)` + `Source-Val` + 2 dB 저SNR 스윕으로 완전 대칭 비교한 결과 **실측 `NRdump -8 dB` Conditional BLER에서는 `CDL-C/D` 학습군이 5개 아키텍처 모두에서 `TDL-BCD` 학습군을 `-9.5%p ~ -23.8%p` 앞섰습니다** (`MLP-Mixer` CDL **`52.38%`** vs TDL `66.67%`, `YeDNN` **`57.14%`** vs `80.95%`, `ViT` **`61.90%`** vs `71.43%`).
   - 동일 `TDL` 도메인 내에서도 `bler_waterfall_271re_tdl_500` (`1592.5s`) 기준 `ViT` (`-8/-6 dB`: `55.4/24.2%`)와 `MLP-Mixer` (`55.5/24.5%`)가 `LS` (`97.9/83.5%`) 대비 약 `2.5~3.0 dB` 앞선 1위권임을 확인했습니다.

---

## 2. 실험 계보 및 공정 비교 프로토콜 (Canonical Harness)

### 2.1 전체 실험 흐름 및 Pilot Tier 분리 원칙

서로 다른 파일럿 예산(`144-RE`, `271-RE`, `398-RE`)은 관측 정보량 자체가 다르므로, `AGENTS.md` 표준 비교 프로토콜에 따라 **동일 Pilot Tier 내부에서만 아키텍처 우열을 비교**합니다.

```mermaid
flowchart TD
    P["AGENTS.md Canonical Harness<br/>(rms_only | out_576 MSE | Strictly Blind + PCI/Mask | Source-Val | seed=42)"]
    T144["Tier 144-RE (dmrs_only)<br/>PBCH DM-RS만 사용"]
    T398["Tier 398-RE (dmrs_pss_sss)<br/>DM-RS + PSS + SSS 사용"]
    T271["Tier 271-RE (dmrs_sss)<br/>PSS 전력 부스팅 배제: DM-RS + SSS"]

    P --> T144
    P --> T398
    P --> T271

    T144 --> R18["run_18 (TDL-BCD Source-Val -> TDL-AE)<br/>flat_pilots_pci 7모델"]
    T144 --> R19["run_19 (NRdump 실측 매칭 비교)<br/>CDL-C/D vs TDL-BCD 3쌍 + 공정성 진단"]
    T398 --> R17["run_17 (TDL-BCD Source-Val -> TDL-AE)<br/>ls_interp_pci 7모델 + 500회 BLER Waterfall"]
    T271 --> R20["run_20 (CDL-C/D seed=42)<br/>5모델 + 500회 BLER(3km/h) + Fixed-SNR 1D 스윕"]
    T271 --> R21["run_21 (대칭 TDL-BCD Source-Val)<br/>5모델 + 500회 BLER(3km/h) + NRdump 271 대칭 비교"]
```

### 2.2 공통 비교 규격 및 `271-RE` 설계 변경 근거

| 항목 | 적용 규격 (`run_17` / `run_18` / `run_20`) | 설계 의도 및 검증 사항 |
| :--- | :--- | :--- |
| **파일럿 Tier 분리** | `144-RE` (`dmrs_only`) / `271-RE` (`dmrs_sss`) / `398-RE` (`dmrs_pss_sss`) | 파일럿 수 차이로 인한 불공정 비교 차단 (`compare_tiers_separately=true`) |
| **`271-RE` 도입 배경** | `dmrs_sss`: `DM-RS(144)` + `SSS(127)` = `271 RE`, `l=0` PSS 심볼은 `H[:, 1]` 복사 채움 | 상용 gNB의 **PSS Power Boosting** 시 PSS EPRE가 PBCH/DM-RS와 달라져 LS 스케일 오차를 유발하는 문제 원천 회피 (`SSS`는 규격상 PBCH DM-RS와 EPRE 0 dB 정합) |
| **정규화 (`Normalization`)** | `rms_only`: $\text{scale} = \max(\text{rms}(h_{\text{LS,pilots}}), \varepsilon)$ | 게이팅 없는 `blind_align`의 저SNR 붕괴 방지 및 진폭 불변성 확보 (`run_15`/`run_16` 검증 반영) |
| **Blindness & 수신기 상태** | Strictly Blind (`SNR`, `Doppler`, `DS`, `R_HH`, `N_0` 금지), `PCI mod 4` 4-one-hot 허용 | PSS/SSS 검출 직후 확정되는 표준 가용 상태(`PCI`)만 입력; 오라클 Side-Info 모델 제외 |
| **출력단·활성화 점검** | 전 모델 최종 레이어 **무활성화(Unbounded Linear)** 확인; `MLP1`/`YeDNN`은 **`LeakyReLU(0.01)`** 적용 | 복소수 실수·허수부 채널 추정치의 양/음수 대칭 출력 보장 (`SimpleOneLayerEstimator`, `YeDNN`, `MLPMixer`, `CEViT`, `ReEsNet`, `ExplicitCropMLP`, `SPSepMixer`, `CompactYeDNNStudent` 점검) |
| **손실 함수 (`Output & Loss`)** | `576-RE PBCH+DM-RS MSE` (`240×4` 출력 모델도 `extract_pbch_576_torch`로 576-RE만 학습/평가) | 출력 헤드 차이에 따른 손실 스케일 편향 제거 |
| **조기 종료 (`Validation`)** | 학습 도메인과 동일 분포의 **Source-Val** (`realization_id` 기준 분리) 사용 | `run_16`의 `TDL-A/E Val` OOD Target 유출 해소 (`TDL-A/E`는 순수 `Test_OOD` 전용) |
| **실측 `NRdump` 평가 지표** | `run_20`은 **`Conditional BLER` 및 `EVM`만 산출** (`DD-NMSE`, `Overall BLER`, `MDR` 제외) | PSS/SSS 검출은 선행 완료되었다고 가정하고 PBCH 복호·신호품질에 집중; `-10~0 dB` 구간을 2 dB 간격(`-10,-8,-6,-4,-2,0,5,10`)으로 세분화 |

---

## 3. 데이터셋 및 채널 환경 구성

두 핵심 벤치마크 데이터셋 모두 `SionnaTDSSBChannelGenerator` 기반 시간영역 SSB 시뮬레이션으로 CP-overflow ISI, CFO-ICI, 반송파/샘플 타이밍 오프셋(STO)을 포함하며, `realization_id` 단위 분할로 Train/Val/Test 간 누수를 완벽 차단했습니다.

| 파라미터 / 항목 | Dataset A: `CDL-C/D (seed=42)` ([data_cdl_cd_seed42.json](file:///C:/workspace/nr_ics/configs/data_cdl_cd_seed42.json)) | Dataset B: `TDL-BCD Source-Val → TDL-AE` ([sanity_report](file:///C:/workspace/nr_ics/results/dataset_tdl_bcd_source_val/dataset_tdl_bcd_source_val_sanity_report.txt)) |
| :--- | :--- | :--- |
| **적용 실험** | `run_20_fair_271re_cdl`, `bler_waterfall_271re_cdl` | `run_17_fair_398re_tdl`, `run_18_fair_144re_raw_ls_tdl`, `bler_waterfall_398re_tdl` |
| **프로파일 및 분할** | `CDL-C` (50%) + `CDL-D` (50%)<br/>Total `20,000` (`Train 16,000` / `Source-Val 2,000` / `Test 2,000`) | Total `17,000` + `Test_ID 1,500`<br/>`Train 13,000` (`TDL-B/C/D`), `Source-Val 2,000` (`TDL-B/C/D`), `Test_OOD 2,000` (`TDL-A/E`), `Test_ID 1,500` (`TDL-B/C/D`) |
| **지연 확산 (`DS`)** | `50.00 ~ 399.96 ns` (log-uniform, `P50=140.86 ns`, `mean=167.63 ns`) | `50.00 ~ 399.99 ns` (`P50=141.31 ns`) |
| **단말 속도 (`UE Speed`)** | `0.00 ~ 149.99 km/h` (3구간 혼합 `29.6 / 40.1 / 30.3%`, `P50=30.01 km/h`, `fd max=486.43 Hz`) | `0.00 ~ 149.99 km/h` (`29.2 / 40.2 / 30.6%`, `P50=30.73 km/h`, `fd max=486.43 Hz`) |
| **SNR 범위 (`Es/N0`)** | `-15.00 ~ +10.00 dB` (`mean=-2.41 dB`, `std=7.23 dB`) | `-15.00 ~ +10.00 dB` (`P50=-2.49 dB`) |
| **CFO / STO 손상** | `CFO_BS ±0.05 ppm`, `CFO_UE ±0.1 ppm` (합산 `-521.4 ~ +517.6 Hz`), `STO ±8.0 samples` | 동일 물리 설정 (`CFO -514.9 ~ +514.7 Hz`, `STO ±8.0 samples`) |
| **데이터 무결성 검증** | 누수 `0`, 비유한값 `0`, DM-RS 정규화 상관도 **`0.9605`** (`>0.90 PASS`), 이중손상 가드 `PASS` | 누수 `0`, 비유한값 `0`, DM-RS 정규화 상관도 **`0.9611`** (`>0.90 PASS`), 이중손상 가드 `PASS` |

---

## 4. `run_20` — `271-RE (dmrs_sss)` `CDL-C/D` 종합 실험 결과

### 4.1 합성 테스트(`N = 2,000`) NMSE·복잡도·추론 속도·학습 수렴 요약

설정 파일: [benchmark_fair_271re_cdl.json](file:///C:/workspace/nr_ics/configs/benchmark_fair_271re_cdl.json) | 결과 보고서: [benchmark_report.md](file:///C:/workspace/nr_ics/results/run_20_fair_271re_cdl/benchmark_report.md) | 상세 요약: [summary.json](file:///C:/workspace/nr_ics/results/run_20_fair_271re_cdl/summary.json)

| 구분 / 모델 (`271RE \| ls_interp_pci \| rms_only`) | 출력 | Params | Total MFLOPs | GPU Latency (ms/SSB) | Test 576-RE NMSE (dB) | PBCH 432-RE NMSE (dB) | Lin-Avg 576 NMSE (dB) | Gain vs LS (dB) | Delta vs Ideal (dB) | Best Epoch | Val NMSE (dB) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `Ideal LMMSE (True R_HH, N_0) (271-RE)` | `out_576` | 0 | 28.380 | — | **-15.888** | -15.887 | -12.528 | +17.019 | 0.000 | — | — |
| **`ViT (Blind, L=1, d=128)`** | `out_240x4` | 155,160 | 26.220 | 0.8606 | **-13.476** | **-13.475** | -9.953 | **+14.607** | **+2.412** | 292 | -13.577 |
| **`MLP-Mixer (L=1, C=64)`** | `out_240x4` | **60,392** | 8.853 | 0.7380 | **-13.418** | **-13.417** | **-9.969** | **+14.549** | **+2.469** | 292 | -13.568 |
| `YeDNN (drop=0.1, LeakyReLU)` | `out_240x4` | 1,350,190 | **2.701** | 0.3153 | -12.753 | -12.753 | -9.379 | +13.884 | +3.135 | 292 | -12.855 |
| `MLP1(H=512, LeakyReLU)` | `out_576` | 1,576,576 | 3.156 | 0.1481 | -12.030 | -12.029 | -8.603 | +13.161 | +3.858 | **23** | -12.170 |
| `Linear` | `out_576` | 2,217,600 | 4.439 | **0.0659** | -11.618 | -11.615 | -7.428 | +12.749 | +4.269 | 295 | -11.803 |
| `LS + 1D Interp (271-RE)` | `out_576` | 0 | 0.0043 | — | +1.131 | +0.442 | +6.372 | 0.000 | +17.019 | — | — |

- **아키텍처·정규화·수렴 거동 분석:**
  - **`ViT` vs `MLP-Mixer` 초근접 경쟁:** `ViT (Blind)`가 Test 576-RE dB-mean NMSE에서 `-13.476 dB`로 1위, `MLP-Mixer`가 `-13.418 dB` (`0.058 dB` 차)로 2위였으며, 선형 평균 기준 NMSE(`lin_mean_nmse_576_db`)에서는 오히려 `MLP-Mixer`(`-9.969 dB`)가 `ViT`(`-9.953 dB`)를 미세하게 앞섰습니다. `MLP-Mixer`는 `ViT` 대비 **파라미터 `38.9%` (`60.4K` vs `155.2K`), FLOPs `33.8%` (`8.85` vs `26.22 MFLOPs`)** 만으로 사실상 동등한 채널 추정 정확도를 달성했습니다.
  - **`LeakyReLU` 기반 MLP 계열 한계와 과적합 차이:** `MLP1 (H=512, LeakyReLU)`는 `best_epoch=23`에서 조기 정점을 찍은 뒤 과적합이 진행되어(`test -12.030 dB`), 끝까지 일반화된 `YeDNN (drop=0.1, LeakyReLU)`(`best_ep=292`, `-12.753 dB`) 대비 `-0.723 dB` 열세를 보였습니다. 반면 순수 선형 `Linear`(`best_ep=295`, `-11.618 dB`)는 과적합 없이 완만히 수렴했으나 비선형 구간(저SNR/고지연확산) 표현 한계로 5종 중 최하위에 머물렀습니다.

### 4.2 조건별(SNR·프로파일·지연 확산·단말 속도) 성능 분해

상세 분해 데이터: [test_breakdowns.json](file:///C:/workspace/nr_ics/results/run_20_fair_271re_cdl/test_breakdowns.json)

| 분해 기준 | 구간 (표본 수) | `Ideal LMMSE` | `ViT (Blind)` | `MLP-Mixer` | `YeDNN (LReLU)` | `MLP1 (LReLU)` | `Linear` | `LS + 1D Interp` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SNR 구간** | `[-15, -10) dB` (`393`) | -9.759 | **-6.183** | -6.177 | -5.851 | -4.718 | -3.092 | +11.255 |
| (Mean 576-RE | `[-10, -5) dB` (`383`) | -12.739 | -10.272 | **-10.351** | -10.095 | -8.756 | -8.003 | +6.020 |
| NMSE, dB) | `[-5, 0) dB` (`405`) | -15.581 | -13.681 | **-13.767** | -13.222 | -12.467 | -12.073 | +1.386 |
| | `[0, 5) dB` (`423`) | -18.777 | **-17.057** | -16.964 | -16.021 | -15.918 | -15.935 | -3.731 |
| | `[5, 10] dB` (`396`) | -22.242 | **-19.777** | -19.426 | -18.202 | -17.852 | -18.500 | -8.712 |
| **채널 프로파일** | `CDL-C` (NLOS, `1,000`) | -15.321 | **-13.313** | -13.280 | -12.218 | -11.670 | -11.574 | +1.229 |
| | `CDL-D` (LOS, `1,000`) | -16.454 | **-13.638** | -13.556 | -13.288 | -12.390 | -11.663 | +1.033 |
| **지연 확산 (`DS`)** | `<100 ns` (`637`) | -15.929 | **-13.618** | -13.609 | -12.927 | -11.878 | -11.241 | +1.859 |
| | `[100, 200) ns` (`669`) | -16.331 | **-13.940** | -13.939 | -13.352 | -12.434 | -12.010 | +0.916 |
| | `>=200 ns` (`694`) | -15.422 | **-12.897** | -12.741 | -12.016 | -11.780 | -11.587 | +0.670 |
| **단말 속도 (`v`)** | `<15 km/h` (`719`) | -16.042 | **-13.610** | -13.532 | -12.847 | -12.060 | -11.703 | +1.105 |
| | `[15, 60) km/h` (`765`) | -15.838 | **-13.394** | -13.381 | -12.718 | -12.059 | -11.604 | +1.203 |
| | `>=60 km/h` (`516`) | -15.746 | **-13.410** | -13.315 | -12.675 | -11.945 | -11.521 | +1.060 |

- **핵심 관찰:**
  1. **중·저SNR 핵심 구간(`[-10, 0) dB`)에서 `MLP-Mixer` 역전 우위:** `MLP-Mixer`가 `[-10, -5) dB` (`-10.351 dB`)와 `[-5, 0) dB` (`-13.767 dB`)에서 `ViT`(`-10.272`, `-13.681 dB`)를 `0.08~0.09 dB` 앞서며, 실제 초기접속 PBCH 복호 임계 영역과 직접 맞닿아 있습니다. 반대로 고SNR(`[5, 10] dB`)에서는 `ViT`(`-19.777 dB`)가 `MLP-Mixer`(`-19.426 dB`)보다 `-0.35 dB` 정교했습니다.
  2. **NLOS / 고지연확산(`DS >= 200 ns`) 민감도:** `YeDNN`과 `MLP1`은 `CDL-D`(LOS) 대비 `CDL-C`(NLOS)에서 각각 **`+1.07 dB`**, **`+0.72 dB`** 성능이 하락한 반면, `ViT` (`+0.32 dB`)와 `MLP-Mixer` (`+0.28 dB`)는 LOS/NLOS 편차가 가장 작아 주파수 선택성이 큰 NLOS 채널에 훨씬 강인했습니다. 단, 모든 모델이 `DS >= 200 ns`에서는 `[100, 200) ns` 대비 약 `0.9~1.3 dB` 열화되어 고지연확산 영역의 개선 여지가 확인됩니다.

| 시각화 링크 (모두 직접 검증됨) |
| :--- |
| [plot_271re_cdl_snr_nmse_curves.png](file:///C:/workspace/nr_ics/results/run_20_fair_271re_cdl/plot_271re_cdl_snr_nmse_curves.png) / [plot_cdl_channel_breakdowns.png](file:///C:/workspace/nr_ics/results/run_20_fair_271re_cdl/plot_cdl_channel_breakdowns.png) / [plot_complexity_vs_nmse_pareto.png](file:///C:/workspace/nr_ics/results/run_20_fair_271re_cdl/plot_complexity_vs_nmse_pareto.png) |

---

### 4.3 `271-RE CDL-C/D` PBCH Polar SCL(`L=8`) BLER Waterfall (`bler_waterfall_271re_cdl`)

상세 보고서: [bler_waterfall_report.md](file:///C:/workspace/nr_ics/results/bler_waterfall_271re_cdl/bler_waterfall_report.md) | Controlled CSV: [controlled_bler_waterfall.csv](file:///C:/workspace/nr_ics/results/bler_waterfall_271re_cdl/controlled_bler_waterfall.csv) | Test Split CSV: [test_split_bler_2db.csv](file:///C:/workspace/nr_ics/results/bler_waterfall_271re_cdl/test_split_bler_2db.csv)

#### A. Controlled 1-dB Waterfall Sweep (4개 시나리오 평균, 각 SNR 포인트 `200 trials` = `4 × 50`)

시나리오: `CDL-C_DS100ns_30kmh`, `CDL-D_DS100ns_30kmh`, `CDL-C_DS300ns_120kmh`, `CDL-D_DS300ns_120kmh` (`-15 ~ +2 dB`, `1 dB` 간격)

| 방법 (`271-RE`) | -12 dB | -11 dB | -10 dB | -9 dB | -8 dB | -7 dB | -6 dB | -5 dB | -4 dB | -3 dB | -2 dB | -1 dB | 0 dB | +1 dB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `True Channel (Perfect CSI)` | 94.0% | 87.0% | 75.0% | 49.5% | 22.5% | 9.0% | 5.5% | 4.5% | 2.0% | 0.5% | 1.5% | 0.5% | 0.5% | 0.0% |
| `Ideal LMMSE (True R_HH, N_0)` | 96.0% | 90.5% | 82.0% | 54.5% | 27.5% | 12.0% | 6.0% | 4.5% | 2.0% | 0.5% | 1.5% | 0.5% | 1.5% | 0.0% |
| **`YeDNN (drop=0.1, LeakyReLU)`** | **97.0%** | **93.0%** | **86.0%** | **69.5%** | **35.0%** | 19.5% | **8.0%** | **5.0%** | 3.0% | **1.0%** | 1.5% | 1.0% | 2.0% | **0.0%** |
| **`MLP-Mixer (L=1, C=64)`** | 98.0% | 93.5% | 89.0% | 71.0% | 35.5% | **18.5%** | **8.0%** | **5.0%** | **2.5%** | **1.0%** | 1.5% | 1.0% | **1.0%** | **0.0%** |
| **`ViT (Blind, L=1, d=128)`** | 98.0% | 95.0% | 91.0% | 72.5% | 35.5% | 19.0% | 8.5% | **5.0%** | **2.5%** | **1.0%** | 1.5% | **0.5%** | 1.5% | **0.0%** |
| `MLP1 (H=512, LeakyReLU)` | 98.5% | 97.0% | 93.0% | 79.5% | 50.0% | 24.5% | 9.5% | 6.0% | 3.0% | 2.0% | 1.5% | 2.0% | 2.5% | 0.5% |
| `Linear (out_576)` | 98.0% | 97.0% | 94.0% | 79.5% | 53.5% | 24.0% | 8.5% | 5.0% | 3.0% | 2.0% | 1.5% | 1.0% | 1.5% | 0.5% |
| `LS + 1D Interp (271-RE)` | 100.0% | 100.0% | 100.0% | 99.5% | 99.5% | 94.0% | 91.0% | 64.0% | 35.5% | 12.0% | 7.5% | 5.0% | 5.5% | 2.5% |

#### B. Test Split (`N = 2,000`) 2-dB SNR Bin BLER (%)

| 방법 (`271-RE`) | `[-13,-11)` | `[-11,-9)` | `[-9,-7)` | `[-7,-5)` | `[-5,-3)` | `[-3,-1)` | `[-1,+2)` | `[+2,+5)` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `True Channel (Perfect CSI)` | 97.0% | 68.4% | 25.7% | 4.4% | 2.3% | 2.6% | 0.4% | 0.0% |
| `Ideal LMMSE (True R_HH, N_0)` | 98.2% | 70.3% | 29.4% | 5.0% | 2.8% | 1.3% | 0.4% | 0.0% |
| **`MLP-Mixer (L=1, C=64)`** | 99.4% | 78.5% | **35.3%** | **6.2%** | 3.4% | **2.0%** | **0.4%** | 0.0% |
| **`YeDNN (drop=0.1, LeakyReLU)`** | **98.8%** | **76.6%** | 36.0% | **6.2%** | 3.4% | 3.3% | **0.4%** | 0.0% |
| `ViT (Blind, L=1, d=128)` | 99.4% | 79.1% | 37.5% | 8.1% | 4.0% | 2.6% | 0.8% | 0.0% |
| `Linear (out_576)` | 99.4% | 88.6% | 52.9% | 8.8% | 3.4% | 3.3% | 0.4% | 0.0% |
| `MLP1 (H=512, LeakyReLU)` | 100.0% | 86.7% | 52.9% | 13.1% | **2.8%** | 2.6% | 0.4% | 0.0% |
| `LS + 1D Interp (271-RE)` | 100.0% | 100.0% | 100.0% | 86.9% | 40.3% | 9.2% | 4.1% | 0.0% |

- **시나리오 분해 (`50 trials/pt` 한계 포함):**
  - Controlled 스윕 `-8 dB`에서 `YeDNN`/`MLP-Mixer`/`ViT` vs `MLP1`/`Linear`의 차이는 특히 `CDL-D` (`DS=100ns, 30kmh`: `20/20/22%` vs `44/58%`, `DS=300ns, 120kmh`: `20/26/26%` vs `44/46%`)에서 선명하게 벌어졌으며, `BLER=10%` 도달 기준 상위 3개 DL 모델은 `LS` 대비 **약 `3.0~3.3 dB`의 SNR 이득**을 얻고 `Ideal LMMSE`와의 격차도 `~0.5 dB` 이내입니다.
  - 단, `CDL-C_DS100ns_30kmh` 시나리오의 `-2 ~ 0 dB` 부근에서는 포인트당 표본 수(`50회`) 제약으로 인한 몬테카를로 분산(Deep fading 시 `LS 22%`, `MLP1 10%`, `Ideal LMMSE 6%`)이 관찰되었으며([bler_waterfall_controlled.png](file:///C:/workspace/nr_ics/results/bler_waterfall_271re_cdl/bler_waterfall_controlled.png)), 이를 해결하기 위해 아래 **`500회/pt` 확장(`bler_waterfall_271re_cdl_500`)**을 수행했습니다.
  - 시각화: [bler_waterfall_controlled.png](file:///C:/workspace/nr_ics/results/bler_waterfall_271re_cdl/bler_waterfall_controlled.png) / [bler_waterfall_test_split.png](file:///C:/workspace/nr_ics/results/bler_waterfall_271re_cdl/bler_waterfall_test_split.png)

#### C. 고정밀 `500회/pt` Controlled Waterfall 확장 (보행자 `3 km/h` 포함, `bler_waterfall_271re_cdl_500`)

상세 보고서: [bler_waterfall_report.md](file:///C:/workspace/nr_ics/results/bler_waterfall_271re_cdl_500/bler_waterfall_report.md) | Sweep CSV: [controlled_bler_waterfall.csv](file:///C:/workspace/nr_ics/results/bler_waterfall_271re_cdl_500/controlled_bler_waterfall.csv) | 실행 시간: `1474.0s` (`12 workers`, `3,000 trials/SNR`)

6개 시나리오 (`CDL-C/D × [100ns/3kmh, 100ns/30kmh, 300ns/120kmh]`) × `500회/pt` 통합 평균 BLER:

| 방법 (`271-RE CDL 500회/pt`) | -12 dB | -11 dB | -10 dB | -9 dB | -8 dB | -7 dB | -6 dB | -5 dB | -4 dB | -3 dB | -2 dB | -1 dB | 0 dB | +1 dB | +2 dB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `True Channel (Perfect CSI)` | 94.1% | 86.4% | 71.1% | 46.1% | 21.6% | 11.3% | 9.1% | 5.1% | 3.5% | 2.3% | 1.6% | 0.8% | 0.4% | 0.1% | 0.2% |
| `Ideal LMMSE (True R_HH, N_0)` | 95.3% | 88.4% | 74.4% | 52.2% | 25.8% | 13.7% | 9.8% | 5.7% | 3.9% | 2.5% | 1.8% | 0.9% | 0.5% | 0.2% | 0.2% |
| **`MLP-Mixer (L=1, C=64)`** | **97.3%** | **92.6%** | 84.3% | **64.7%** | **36.6%** | **18.2%** | **11.6%** | **6.4%** | **4.6%** | **3.2%** | **2.0%** | **1.1%** | 0.6% | 0.4% | **0.3%** |
| **`YeDNN (drop=0.1, LeakyReLU)`** | 97.8% | 93.2% | **83.6%** | 65.0% | 37.8% | 18.7% | 12.2% | 6.8% | 4.8% | 3.5% | 2.2% | **1.1%** | 0.8% | **0.3%** | 0.4% |
| **`ViT (Blind, L=1, d=128)`** | 97.6% | 93.2% | 83.8% | 65.6% | 38.2% | 18.5% | 11.7% | 6.9% | 4.7% | 3.3% | 2.1% | 1.2% | **0.5%** | 0.4% | **0.3%** |
| `MLP1 (H=512, LeakyReLU)` | 98.7% | 96.2% | 89.2% | 76.3% | 50.4% | 25.5% | 14.2% | 8.4% | 5.4% | 3.8% | 2.3% | 1.4% | 1.0% | 0.4% | 0.4% |
| `Linear (out_576)` | 98.5% | 96.0% | 89.6% | 75.9% | 51.0% | 25.2% | 13.3% | 7.9% | 5.1% | 3.5% | 2.2% | 1.3% | 0.8% | 0.5% | **0.3%** |
| `LS + 1D Interp (271-RE)` | 100.0% | 100.0% | 99.9% | 99.6% | 97.8% | 94.0% | 88.1% | 67.8% | 35.6% | 14.6% | 9.4% | 6.7% | 4.6% | 3.6% | 2.2% |

시나리오별 핵심 SNR (`-8 dB / -6 dB / -5 dB`) 분해 (`500회/pt`):

| 시나리오 (`CDL-C/D`) | `LS + 1D` | `Linear` | `MLP1 (LReLU)` | `YeDNN (LReLU)` | **`MLP-Mixer`** | `ViT (Blind)` | `Ideal LMMSE` | `Perfect CSI` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CDL-C_DS100ns_3kmh` *(보행자)* | 94.2 / 73.0 / 57.0% | 53.4 / 35.8 / 22.4% | 52.4 / 37.4 / 23.8% | 46.8 / 34.0 / 19.6% | **45.6** / 34.0 / **19.2%** | 47.2 / **32.6** / 19.8% | 42.2 / 30.2 / 16.0% | 40.8 / 28.8 / 15.4% |
| `CDL-D_DS100ns_3kmh` *(보행자)* | 100.0 / 95.0 / 74.2% | 51.2 / 0.6 / 0.2% | 48.4 / 1.4 / 0.0% | **29.2** / 0.4 / 0.0% | 30.8 / 0.4 / 0.0% | 32.2 / **0.2** / 0.0% | 16.0 / 0.0 / 0.0% | 12.4 / 0.0 / 0.0% |
| `CDL-C_DS100ns_30kmh` | 92.8 / 74.2 / 56.2% | 48.0 / 33.6 / 22.2% | 51.0 / 35.0 / 23.2% | 45.6 / 31.0 / 18.8% | **43.2 / 28.6 / 17.8%** | 44.8 / 29.6 / 19.2% | 40.8 / 26.0 / 17.4% | 39.6 / 24.6 / 14.0% |
| `CDL-D_DS100ns_30kmh` | 100.0 / 95.4 / 74.8% | 51.4 / 1.2 / 0.0% | 46.4 / 1.2 / 0.0% | 29.2 / **0.4** / 0.0% | **28.0 / 0.4** / 0.0% | **28.0** / 0.8 / 0.0% | 15.0 / 0.2 / 0.0% | 9.4 / 0.0 / 0.0% |
| `CDL-C_DS300ns_120kmh` | 99.8 / 94.8 / 71.0% | 49.8 / 7.0 / 2.6% | 53.6 / 9.0 / 3.2% | 48.2 / 7.2 / 2.0% | **42.2 / 5.6 / 1.2%** | 43.2 / 6.4 / 2.6% | 26.6 / 2.2 / 1.0% | 18.8 / 1.2 / 1.0% |
| `CDL-D_DS300ns_120kmh` | 100.0 / 96.0 / 73.6% | 52.4 / 1.8 / 0.2% | 50.4 / 1.0 / 0.2% | **27.8 / 0.2** / 0.2% | 29.6 / 0.6 / **0.0%** | 33.8 / 0.6 / **0.0%** | 14.4 / 0.0 / 0.0% | 8.4 / 0.0 / 0.0% |

- `500회/pt` 확장을 통해 `0 dB` 이하 비단조 분산이 완전히 사라졌으며([bler_waterfall_controlled.png](file:///C:/workspace/nr_ics/results/bler_waterfall_271re_cdl_500/bler_waterfall_controlled.png)), 보행자 `3 km/h` 및 `30 km/h` + `DS=100ns` `CDL-C`에서는 주파수·시간 다이버시티 부족으로 인한 플랫 깊은 페이딩이 `Perfect CSI` BLER(`-5 dB 15.4% / 14.0%`)까지 끌어올리는 물리적 현상을 정밀 포착했습니다. 반면 `DS=300ns, 120kmh`에서는 주파수 다이버시티 덕분에 `-5 dB` `MLP-Mixer` `1.2%`로 급강하했습니다.
- 시각화: [bler_waterfall_controlled.png](file:///C:/workspace/nr_ics/results/bler_waterfall_271re_cdl_500/bler_waterfall_controlled.png) / [bler_waterfall_test_split.png](file:///C:/workspace/nr_ics/results/bler_waterfall_271re_cdl_500/bler_waterfall_test_split.png)

---

### 4.4 `run_20` 실측 `NRdump` AWGN 스윕 결과 (`Conditional BLER & EVM` 전용)

상세 보고서: [nrdump_271re_report.md](file:///C:/workspace/nr_ics/results/run_20_nrdump_271re_cdl/nrdump_271re_report.md) | Raw CSV: [nrdump_raw_crc_evm.csv](file:///C:/workspace/nr_ics/results/run_20_nrdump_271re_cdl/nrdump_raw_crc_evm.csv) | Sweep CSV: [nrdump_sweep_cond_bler_evm.csv](file:///C:/workspace/nr_ics/results/run_20_nrdump_271re_cdl/nrdump_sweep_cond_bler_evm.csv)

#### A. 무잡음 원본 `NRdump` (26개 윈도우) CRC 통과율 및 평균 EVM
모든 7개 기법이 `26/26 (100.0%)` 검출·CRC 통과를 달성했으며 평균 QPSK EVM은 다음과 같습니다:
`Linear` **`38.73%`** < `ViT (Blind)` **`38.78%`** < `MLP-Mixer` **`38.81%`** < `Practical 2D LMMSE` `39.21%` < `MLP1 (LeakyReLU)` `39.41%` < `YeDNN (LeakyReLU)` `39.96%` < `LS + 2D Interp` `41.00%`.

#### B. AWGN Noise-Loading Sweep (`-10 ~ 0 dB` 2 dB 세분화 + `+5/+10 dB`, `repeats=3`, `seed=42`)

| 추정기 (`271-RE`) | `-10 dB` (`Det=5`) | `-8 dB` (`Det=21`) | `-6 dB` (`Det=45`) | `-4 dB` (`Det=64`) | `-2 dB` (`Det=71`) | `0 dB` (`Det=78`) | `+5 dB` (`Det=78`) | `+10 dB` (`Det=78`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *(표기: Cond. BLER / EVM)* | | | | | | | | |
| **`MLP-Mixer (L=1, C=64)`** | 100.00% / 87.02% | **52.38%** / 79.14% | **11.11%** / 72.72% | **1.56%** / **67.82%** | **0.00%** / 63.96% | **0.00%** / **59.90%** | **0.00%** / **50.46%** | **0.00%** / **43.04%** |
| **`YeDNN (drop=0.1, LReLU)`** | 100.00% / 85.39% | **57.14%** / 79.94% | 13.33% / 73.64% | **1.56%** / 68.62% | **0.00%** / 64.49% | **0.00%** / 60.32% | **0.00%** / 50.97% | **0.00%** / 43.99% |
| `ViT (Blind, L=1, d=128)` | 100.00% / 86.09% | 61.90% / 78.54% | 13.33% / **72.65%** | **1.56%** / 67.86% | **0.00%** / **63.94%** | **0.00%** / 59.98% | **0.00%** / 50.57% | **0.00%** / 43.13% |
| `Linear (out_576)` | 100.00% / 83.38% | 66.67% / **78.22%** | 13.33% / 72.88% | **1.56%** / 68.12% | **0.00%** / 64.52% | **0.00%** / 60.36% | **0.00%** / 50.65% | **0.00%** / 43.20% |
| `MLP1 (H=512, LeakyReLU)` | 100.00% / 86.12% | 66.67% / 79.72% | 13.33% / 73.90% | **1.56%** / 68.71% | **0.00%** / 64.53% | **0.00%** / 60.29% | **0.00%** / 50.91% | **0.00%** / 43.51% |
| `Practical 2D LMMSE` | 100.00% / 88.16% | 80.95% / 83.56% | 22.22% / 74.26% | 7.81% / 68.84% | **0.00%** / 64.72% | 1.28% / 60.68% | **0.00%** / 51.36% | **0.00%** / 43.95% |
| `LS + 2D Interp (271-RE)` | 100.00% / 71.14% | 100.00% / 70.99% | 91.11% / 69.37% | 32.81% / 67.66% | **0.00%** / 65.15% | **0.00%** / 62.01% | **0.00%** / 53.65% | **0.00%** / 46.51% |

- **실측 스윕 핵심 해석:**
  1. **DL 5종 전 모델이 `Practical 2D LMMSE`를 명확히 상회:** 핵심 전이 구간(`-8 ~ -4 dB`)에서 `Practical 2D LMMSE` (`80.95% → 22.22% → 7.81%`) 대비 DL 5종 전부(`52.38~66.67% → 11.11~13.33% → 1.56%`) 크게 낮은 Conditional BLER을 보였고, `LS + 2D Interp` 대비 약 **`3~4 dB`** 수준의 실측 링크 이득을 확인했습니다.
  2. **`MLP-Mixer`의 실측 1위:** 합성 NMSE는 `ViT`와 동률이었으나, 실제 RF 손상·비정상 간섭·다양한 기지국 파라미터가 혼재된 `NRdump`에서는 **`MLP-Mixer`** 가 **`-8 dB` (`52.38%`), `-6 dB` (`11.11%`) 모두 단독 1위**, **`0 ~ +10 dB` EVM 역시 전 모델 최저**(`59.90% / 50.46% / 43.04%`)를 기록했습니다.
  3. **저SNR `LS + 2D` EVM 수치 주의:** `-10 / -8 dB`에서 `LS + 2D Interp`의 EVM(`71.14 / 70.99%`)이 DL/LMMSE(`78~88%`)보다 작아 보이는 현상은 비정규화 LS 추정치가 파일럿 잡음을 그대로 추종하여 성좌점 분산이 왜곡되는 현상이며, 동일 지점 `LS`의 Conditional BLER이 `100.00% / 100.00%`로 전량 복호 실패한 점에서 LLR 품질 기준 실제 우위는 DL 쪽에 있음을 확인할 수 있습니다.
  - 시각화: [nrdump_cond_bler_evm_vs_snr.png](file:///C:/workspace/nr_ics/results/run_20_nrdump_271re_cdl/nrdump_cond_bler_evm_vs_snr.png)

---

### 4.5 고정 SNR(`-6 dB`, `-8 dB`) 4변수 1차원 민감도 스윕 (`fixed_snr_sweep_271re_cdl`)

상세 보고서: [fixed_snr_sweep_report.md](file:///C:/workspace/nr_ics/results/fixed_snr_sweep_271re_cdl/fixed_snr_sweep_report.md) | 전체 CSV: [fixed_snr_sweep_results.csv](file:///C:/workspace/nr_ics/results/fixed_snr_sweep_271re_cdl/fixed_snr_sweep_results.csv) | 실행 시간: `714.0s`

기준 동작점(`DS=100 ns`, `v=30 km/h`, `CFO=0 Hz`, `STO=0 samp`, `CDL-C 100 + CDL-D 100 = 200 trials/pt`)에서 단일 변수만 독립 변화시키며 채널 추정 정확도(576-RE NMSE, `Perfect CSI` 제외)와 PBCH Conditional BLER(%) 민감도를 측정했습니다.

| 스윕 변수 (범위) | 핵심 관찰 지표 (`SNR = -8 dB` 기준) | `Ideal LMMSE` | **`MLP-Mixer`** | **`ViT (Blind)`** | `YeDNN (LReLU)` | `MLP1 (LReLU)` | `Linear` | `LS + 1D` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Delay Spread** | `50 ns → 400 ns` NMSE (dB) | -14.42 → -12.71 | **-11.28 → -9.57** | -10.96 → -9.18 | -10.46 → -9.00 | -8.98 → -8.12 | -7.72 → -7.31 | +6.53 → +6.49 |
| (`50..400 ns`) | `50 / 200 / 400 ns` BLER (%) | 20.0 / 23.0 / 27.0% | **27.5 / 28.5 / 40.0%** | **27.5 / 26.5 / 40.0%** | 31.0 / 29.0 / 41.5% | 43.0 / 38.5 / 55.5% | 43.5 / 43.0 / 53.0% | 98.0 / 100.0 / 100.0% |
| **UE Speed** | `0 → 150 km/h` NMSE (dB) | -13.92 → -13.08 | **-10.98 → -10.40** | -10.74 → -10.18 | -10.50 → -9.77 | -9.02 → -8.55 | -7.66 → -7.35 | +6.64 → +6.81 |
| (`0..150 km/h`) | `3 / 30 / 150 km/h` BLER (%) | 21.0 / 28.0 / 28.5% | 29.5 / 33.0 / **30.5%** | **29.0 / 31.5** / 34.0% | 30.5 / 33.0 / 32.5% | 37.5 / 42.0 / 44.0% | 45.5 / 47.0 / 48.0% | 96.5 / 95.5 / 97.0% |
| **Residual CFO** | `-600 / 0 / +600 Hz` NMSE (dB) | -13.49 / -13.95 / -13.68 | **-9.84 / -10.90 / -9.97** | -9.67 / -10.72 / -9.83 | -9.02 / -10.38 / -9.28 | -8.23 / -8.90 / -8.37 | -7.15 / -7.69 / -7.22 | +6.97 / +6.62 / +6.67 |
| (`-600..+600 Hz`) | `-600 / 0 / +600 Hz` BLER (%) | 32.5 / 30.0 / 27.5% | **39.0** / 37.5 / 35.0% | 40.0 / **36.5 / 32.5%** | 44.0 / 36.0 / 38.0% | 51.5 / 49.5 / 47.0% | 53.0 / 52.5 / 48.0% | 98.0 / 98.5 / 97.0% |
| **Residual STO** | `-8 / 0 / +8 samp` NMSE (dB) | -13.99 / -13.73 / -13.58 | **-9.78 / -10.66 / -9.32** | -9.68 / -10.44 / **-9.50** | -9.59 / -9.90 / -8.87 | -8.18 / -8.53 / -7.70 | -7.36 / -7.27 / -6.82 | +6.68 / +6.70 / +6.79 |
| (`-8..+8 samp`) | `-8 / 0 / +8 samp` BLER (%) | 27.5 / 26.5 / 29.0% | **34.5** / 30.5 / 43.0% | 36.0 / **29.5 / 41.0%** | 38.0 / 33.0 / 41.5% | 51.5 / 43.5 / 56.5% | 51.0 / 48.0 / 61.5% | 95.5 / 98.0 / 97.5% |

*(참고 `SNR = -6 dB`: `MLP-Mixer` NMSE 기준 `DS` 50→400 ns `-12.37 → -11.00 dB`, `Speed` 0→150 km/h `-12.55 → -12.07 dB`, `CFO` 0 vs ±600 Hz `-12.24 vs -11.27/-11.17 dB`, `STO` 0 vs -8/+8 samp `-12.45 vs -11.47/-11.25 dB`이며, BLER은 DS 200→400 ns에서 주파수 다이버시티 효과로 `5.5% → 2.0~3.0%`까지 하락함.)*

- **물리적 민감도 핵심 해석:**
  1. **고지연확산(`DS >= 200 ns`)에서의 NMSE vs BLER 트레이드오프:** `DS`가 `50`에서 `400 ns`로 커질수록 모든 추정기의 **NMSE는 약 `1.6~1.8 dB` 단조 하락**(`MLP-Mixer -11.28 → -9.57 dB`)하지만, `-6 dB` BLER은 `14.0% → 3.0%`, `-8 dB` BLER도 `DS=200 ns`까지는 `Perfect CSI 19.0%`와 함께 최소점(`26.5~28.5%`)을 통과합니다. 이는 주파수 다이버시티 이득이 `DS=200 ns`까지는 채널 추정 오차 증가를 상쇄하나 `DS >= 300 ns`(`40.0%`)부터는 인접 파일럿 보간/추정 열화가 지배함을 의미합니다.
  2. **UE 속도 둔감성 vs CFO/STO 가장자리 열화:** 4-OFDM 심볼(`~143 µs`)의 짧은 SSB 구조 덕분에 `0 → 150 km/h` 도플러 증가는 NMSE `~0.5~0.7 dB` 손실에 그쳤습니다. 반면 학습 최대치를 살짝 벗어난 `CFO ±600 Hz`에서 NMSE `~1.0 dB` 손실, 양의 지연 경계인 `STO +8 samp`에서 `-8 dB` 기준 **`MLP-Mixer` NMSE `-1.34 dB`, BLER `+12.5%p`** 열화가 나타나고 `Ideal LMMSE`와의 갭이 확대되어, 극단 타이밍 오프셋 경계의 강건화가 주요 개선 포인트로 확인됩니다.
  - 시각화: [plot_fixed_snr_bler_sweeps.png](file:///C:/workspace/nr_ics/results/fixed_snr_sweep_271re_cdl/plot_fixed_snr_bler_sweeps.png) / [plot_fixed_snr_nmse_sweeps.png](file:///C:/workspace/nr_ics/results/fixed_snr_sweep_271re_cdl/plot_fixed_snr_nmse_sweeps.png)

---

## 5. `run_17` (`398-RE`) 및 `run_18` (`144-RE Raw LS`) `TDL-BCD → TDL-AE OOD` 공정 벤치마크

이전 `run_16`의 검증 도메인 혼입(`TDL-A/E Val`)을 제거하고 **Strict Source-Val (`TDL-BCD` 기반 조기 종료)** 을 적용한 순수 OOD 일반화 대조 결과입니다.

### 5.1 Tier `398-RE (dmrs_pss_sss, ls_interp_pci, rms_only)` — `run_17` & `500회 BLER Waterfall`

결과: [benchmark_report.md](file:///C:/workspace/nr_ics/results/run_17_fair_398re_tdl/benchmark_report.md) | [complexity.csv](file:///C:/workspace/nr_ics/results/run_17_fair_398re_tdl/complexity.csv) | BLER: [bler_waterfall_report.md](file:///C:/workspace/nr_ics/results/bler_waterfall_398re_tdl/bler_waterfall_report.md)

| 모델 (`398RE \| ls_interp_pci \| rms_only`) | Params | MFLOPs | GPU (ms) | `ID` (`TDL-BCD`, N=1500) | `OOD` (`TDL-AE`, N=2000) | `ID - OOD` (dB) | `OOD` Δ vs Ideal (dB) | Controlled BLER `-9 / -8 / -7 / -6 dB` (`500회/pt`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `Ideal LMMSE (True R_HH, N_0) (398-RE)` | 0 | 87.170 | — | **-13.798** | **-13.782** | -0.016 | 0.000 | 61.3% / 41.2% / 27.5% / 17.2% |
| **`ViT (Blind, L=1, d=128)`** `out_240x4` | 155,160 | 26.222 | 0.9838 | **-11.632** | **-11.568** | -0.063 | **+2.213** | **75.6%** / **54.5%** / 36.0% / **21.5%** |
| **`MLP-Mixer (L=1, C=64)`** `out_240x4` | **60,392** | 8.855 | 0.7124 | -11.431 | -11.410 | **-0.021** | **+2.372** | 76.3% / 54.9% / **35.7%** / 21.6% |
| `ReEsNet` `out_240x4` | 24,370 | 46.456 | 1.0333 | -10.417 | -10.313 | -0.104 | +3.468 | 83.9% / 66.9% / 44.9% / 27.0% |
| `YeDNN (3-hidden, drop=0.1)` `out_240x4` | 1,350,190 | **2.702** | 0.3306 | -10.016 | -10.138 | +0.122 | +3.644 | 78.2% / 57.8% / 39.5% / 24.1% |
| `Linear` `out_576` | 2,217,600 | 4.440 | **0.0628** | -10.164 | -10.080 | -0.084 | +3.702 | 80.0% / 58.7% / 38.2% / 23.6% |
| `MLP1(H=512)` `out_576` | 1,576,576 | 3.157 | 0.1510 | -9.702 | -9.647 | -0.055 | +4.134 | 83.0% / 64.1% / 42.6% / 26.5% |
| `YeDNN (3-hidden, drop=0.0)` `out_240x4` | 1,350,190 | 2.702 | 0.3134 | -9.623 | -9.639 | +0.015 | +4.143 | 81.1% / 61.2% / 39.8% / 24.5% |
| `LS + 1D Interp (398-RE)` | 0 | 0.0051 | — | +1.127 | +1.454 | -0.327 | +15.236 | 99.8% / 98.0% / 93.8% / 84.4% |

*(참고: `True Channel (Perfect CSI)` Controlled BLER `-9 / -8 / -7 / -6 dB` = `54.1% / 32.5% / 20.6% / 12.9%`)*

- **시사점 (`run_20` 제외 사유 도출):**
  1. `ViT (Blind)`와 `MLP-Mixer`가 Source-Val 조건에서도 OOD 격차 `-0.021 ~ -0.063 dB`만으로 `Test_OOD` `-11.568 / -11.410 dB`를 달성하고, `500회` BLER `-8 dB` 기준 `54.5 / 54.9%`로 `Linear` (`58.7%`)·`YeDNN` (`57.8%`)을 앞섰습니다.
  2. **`ReEsNet` 역전 현상:** `ReEsNet`은 `46.46 MFLOPs`의 높은 연산량과 NMSE 3위(`-10.313 dB`)에도 불구하고 BLER `-8 dB` **`66.9%`로 DL 7종 중 최하위**를 기록했고, `YeDNN (drop=0.0)` 역시 `drop=0.1` 대비 NMSE(`-0.50 dB`)·BLER(`-3.4%p` at `-8 dB`) 모두 열위였기 때문에 후속 `run_20` 본 실험에서는 두 모델을 제외했습니다.
  - 시각화: [plot_tdl_id_vs_ood_nmse.png](file:///C:/workspace/nr_ics/results/run_17_fair_398re_tdl/plot_tdl_id_vs_ood_nmse.png) / [plot_bler_waterfall_curves.png](file:///C:/workspace/nr_ics/results/bler_waterfall_398re_tdl/plot_bler_waterfall_curves.png)

### 5.2 Tier `144-RE (dmrs_only, flat_pilots_pci, rms_only)` — `run_18`

결과: [benchmark_report.md](file:///C:/workspace/nr_ics/results/run_18_fair_144re_raw_ls_tdl/benchmark_report.md) | [complexity.csv](file:///C:/workspace/nr_ics/results/run_18_fair_144re_raw_ls_tdl/complexity.csv)

| 모델 (`144RE \| flat_pilots_pci \| rms_only`) | Params | MFLOPs | GPU (ms) | `ID` (`TDL-BCD`, N=1500) | `OOD` (`TDL-AE`, N=2000) | `ID - OOD` (dB) | `OOD` Δ vs Ideal (dB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Ideal LMMSE (True R_HH, N_0) (144-RE)` | 0 | 4.816 | — | **-11.962** | **-11.997** | +0.035 | 0.000 |
| **`ViT (Blind, L=1, d=128)`** `out_576` | 144,152 | 14.280 | 1.0574 | **-9.981** | **-9.917** | -0.064 | **+2.080** |
| `ReEsNet (compact)` `out_240x4` | **24,114** | 9.068 | 0.8937 | -9.910 | -9.825 | -0.085 | +2.172 |
| **`MLP-Mixer (L=1, C=64)`** `out_576` | 48,712 | 4.978 | 0.7030 | -9.829 | -9.773 | -0.056 | +2.224 |
| `MLP1(H=512)` `out_576` | 740,992 | 1.480 | 0.1496 | -8.842 | -8.855 | +0.013 | +3.142 |
| `YeDNN (3-hidden, drop=0.1)` `out_240x4` | 534,190 | 1.065 | 0.3233 | -8.748 | -8.848 | +0.100 | +3.149 |
| `Linear` `out_576` | 337,536 | **0.675** | **0.0675** | -8.663 | -8.608 | -0.055 | +3.389 |
| `YeDNN (3-hidden, drop=0.0)` `out_240x4` | 534,190 | 1.065 | 0.3509 | -8.527 | -8.542 | +0.015 | +3.455 |
| `LS + 1D Interp (144-RE)` | 0 | 0.0035 | — | +1.136 | +1.462 | -0.326 | +13.459 |

- `144-RE` 원시 파일럿 벡터 + `PCI mod 4` 트랙에서도 `ViT (Blind)` (`-9.917 dB`), `ReEsNet (compact)` (`-9.825 dB`), `MLP-Mixer` (`-9.773 dB`) 3종이 `MLP1` (`-8.855 dB`)·`YeDNN` (`-8.848 dB`)·`Linear` (`-8.608 dB`) 대비 약 **`1.0~1.3 dB`** 높은 정확도를 유지했습니다.
- 시각화: [plot_complexity_vs_nmse_pareto.png](file:///C:/workspace/nr_ics/results/run_18_fair_144re_raw_ls_tdl/plot_complexity_vs_nmse_pareto.png)

### 5.3 Tier `271-RE (dmrs_sss, ls_interp_pci, rms_only)` — `run_21` & `500회 TDL BLER Waterfall`

설정: [benchmark_fair_271re_tdl.json](file:///C:/workspace/nr_ics/configs/benchmark_fair_271re_tdl.json) | NMSE 결과: [benchmark_report.md](file:///C:/workspace/nr_ics/results/run_21_fair_271re_tdl/benchmark_report.md) | [complexity.csv](file:///C:/workspace/nr_ics/results/run_21_fair_271re_tdl/complexity.csv) | BLER: [bler_waterfall_report.md](file:///C:/workspace/nr_ics/results/bler_waterfall_271re_tdl_500/bler_waterfall_report.md)

| 모델 (`271RE \| ls_interp_pci \| rms_only` on `TDL`) | Params | MFLOPs | GPU (ms) | `ID` (`TDL-BCD`) | `OOD` (`TDL-AE`) | `ID - OOD` (dB) | `OOD` Δ vs Ideal | `TDL 500회/pt` BLER `-8 / -7 / -6 / -5 dB` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `Ideal LMMSE (True R_HH, N_0) (271-RE)` | 0 | 28.380 | — | **-13.237** | **-13.214** | -0.023 | 0.000 | 42.9% / 28.5% / 19.3% / 12.2% |
| **`ViT (Blind, L=1, d=128)`** `out_240x4` | 155,160 | 26.220 | 0.9620 | **-11.176** | **-11.107** | -0.069 | **+2.107** | **55.4%** / 37.5% / **24.2%** / 15.9% |
| **`MLP-Mixer (L=1, C=64)`** `out_240x4` | **60,392** | 8.853 | 0.7295 | -10.975 | -10.973 | **-0.002** | **+2.241** | 55.5% / **37.3%** / 24.5% / **15.8%** |
| `YeDNN (drop=0.1, LeakyReLU)` `out_240x4` | 1,350,190 | **2.701** | 0.3060 | -9.787 | -9.935 | +0.148 | +3.278 | 57.3% / 39.7% / 26.6% / 17.7% |
| `Linear` `out_576` | 2,217,600 | 4.439 | **0.0645** | -9.801 | -9.727 | -0.075 | +3.487 | 59.0% / 39.2% / 25.4% / 16.2% |
| `MLP1(H=512, LeakyReLU)` `out_576` | 1,576,576 | 3.156 | 0.1533 | -9.554 | -9.463 | -0.090 | +3.750 | 62.6% / 42.8% / 28.5% / 17.8% |
| `LS + 1D Interp (271-RE)` | 0 | 0.0043 | — | +1.127 | +1.454 | -0.327 | +14.668 | 97.9% / 93.5% / 83.5% / 66.8% |

*(참고: `True Channel (Perfect CSI)` TDL Controlled BLER `-8 / -7 / -6 / -5 dB` = `34.1% / 21.8% / 14.0% / 9.1%`; `Test_ID [-7,-5)` BLER `MLP-Mixer 13.7%`, `ViT 14.5%`, `Linear 17.7%`, `MLP1 20.2%`, `YeDNN 21.0%`, `LS 83.9%`; `Test_OOD [-7,-5)` BLER `ViT 15.7%`, `MLP-Mixer 16.3%`, `Linear 18.0%`, `YeDNN 19.7%`, `MLP1 21.9%`, `LS 84.3%`)*

- **핵심 관찰:**
  - `MLP-Mixer`의 **`ID - OOD` 격차 `-0.002 dB`** (`-10.975` vs `-10.973 dB`)로 사실상 완전한 프로파일 무관 전이를 보였고, `Test_ID [-7,-5) dB` BLER **`13.7%`**로 전체 1위 (`Ideal LMMSE 12.9%`에 `0.8%p` 근접)였습니다.
  - 보행자(`3 km/h`) 시나리오에서도 `TDL-C_DS100ns_3kmh` `-8/-6 dB` BLER `MLP-Mixer 51.0/32.8%` vs `TDL-A_DS100ns_3kmh` `53.6/27.8%` vs `TDL-E_DS300ns_120kmh` `54.4/3.4%`로 일관된 우위를 유지했습니다.
  - 시각화: [bler_waterfall_controlled.png](file:///C:/workspace/nr_ics/results/bler_waterfall_271re_tdl_500/bler_waterfall_controlled.png) / [plot_bler_test_id_vs_ood.png](file:///C:/workspace/nr_ics/results/bler_waterfall_271re_tdl_500/plot_bler_test_id_vs_ood.png)

---

## 6. `NRdump` 실측 기반 `CDL-C/D` vs `TDL-BCD` 비교 및 공정성 진단

### 6.1 `run_19` (`144-RE` 과거 비교) 공정성 진단 요약

보고서: [report.md](file:///C:/workspace/nr_ics/results/run_19_nrdump_cdl_vs_tdl_fast/report.md) | 상세 Row CSV: [dd_nmse_rows.csv](file:///C:/workspace/nr_ics/results/run_19_nrdump_cdl_vs_tdl_fast/dd_nmse_rows.csv) | Raw CSV: [eval_nrdump_raw.csv](file:///C:/workspace/nr_ics/results/run_19_nrdump_cdl_vs_tdl_fast/eval_nrdump_raw.csv)

동일 `144-RE` 티어·동일 아키텍처 조건으로 `CDL-C/D` 학습 체크포인트와 `TDL-BCD` 학습 체크포인트 3쌍을 실측 `NRdump` (`26` 윈도우)에 동시 평가한 결과와 공정성 점검 요약입니다.

| 매칭 쌍 (`144-RE`) | TDL 조기종료 도메인 | Raw `DD-NMSE` Δ (TDL - CDL, `n=26`) | `SNR < 10 dB` (`n=15`) | `SNR >= 10 dB` (`n=11`) | AWGN `-5 dB` Cond. BLER (CDL vs TDL) |
| :--- | :---: | ---: | ---: | ---: | :---: |
| **Pair 1:** `MLP-Mixer (ls_interp)` (`run_11` vs `run_16`) | `TDL-A/E Val` (비대칭) | **-0.402 dB** (21/5 승) | **-0.080 dB** | **-0.840 dB** | `3.57%` vs `5.36%` (1블록 차) |
| **Pair 2:** `MLP1 (flat_pilots_pci)` (`run_15` vs `run_18`) | `TDL-BCD Source-Val` (공정) | **-0.164 dB** (17/9 승) | **-0.056 dB** | **-0.311 dB** | `5.36%` vs `7.14%` (1블록 차) |
| **Pair 3:** `MLP1 (ls_interp)` (`run_15` vs `run_16`) | `TDL-A/E Val` (비대칭) | **-0.153 dB** (15/11 승) | **-0.065 dB** | **-0.272 dB** | `5.36%` vs `5.36%` (`0.00%p`) |

- **공정성 감사에서 확인된 4가지 한계:**
  1. **조기 종료 비대칭:** Pair 1·Pair 3의 `TDL` 측은 `run_16` 체크포인트로 `TDL-A/E`에 대해 검증·조기종료된 상태였습니다. (Source-Val 공정 쌍은 Pair 2만 해당.)
  2. **프로파일 다양성 불일치:** `CDL` 2종(`C/D`, `16k train`) vs `TDL` 3종(`B/C/D`, `13k~15k train`).
  3. **고SNR 외삽 편향:** 전체 학습 SNR이 `-15 ~ +10 dB`인데, `NRdump` 26개 윈도우 중 `11개`가 **`10 ~ 22.9 dB`** 외삽 구간이었고 `Pair 1` 격차 `-0.402 dB`의 대부분이 여기서 발생했습니다(`>=10 dB -0.840 dB` vs `<10 dB -0.080 dB`).
  4. **유효 통계력 및 지표:** `26개` 캡처(`7`개 고유 기지국/장소 조합)에서 `-5 dB` BLER 차이가 `0~1 블록` 수준이었으며, Decision-Directed (`DD`) 재변조 채널을 정답 근사치로 삼는 `DD-NMSE`는 오차 전파 편향 소지가 있어 `run_20`부터는 실측 `NRdump` 평가에서 `DD-NMSE`·`Overall BLER`·`MDR`을 배제하고 **`Conditional BLER` 및 `EVM` 중심 평가**로 전환했습니다.
  - 시각화: [nrdump_cdl_vs_tdl_pairs.png](file:///C:/workspace/nr_ics/results/run_19_nrdump_cdl_vs_tdl_fast/nrdump_cdl_vs_tdl_pairs.png)

### 6.2 `run_20` vs `run_21` (`271-RE` 완전 대칭 `CDL-C/D` vs `TDL-BCD`) 실측 비교 (`Conditional BLER & EVM` 전용)

상세 리포트: [cdl_vs_tdl_271re_comparison.md](file:///C:/workspace/nr_ics/results/run_21_nrdump_271re_tdl/cdl_vs_tdl_271re_comparison.md) | `TDL` NRdump 리포트: [nrdump_271re_report.md](file:///C:/workspace/nr_ics/results/run_21_nrdump_271re_tdl/nrdump_271re_report.md) (`elapsed 236.4s`)

`run_19`의 비대칭을 모두 제거(`dmrs_sss 271-RE`, 동일 5모델 + `LeakyReLU`, 동일 Source-Val 조기종료, `DD-NMSE`/`MDR`/`Overall BLER` 완전 배제)한 1:1 대칭 비교 결과:

| 추정기 (`271-RE`, `Conditional BLER / EVM`) | Raw `NRdump` (`26/26` CRC `100%`) EVM (`CDL` / `TDL`) | `-8 dB` (`Det=21`) Cond. BLER (`CDL` / `TDL`) | `-6 dB` (`Det=45`) Cond. BLER (`CDL` / `TDL`) | `-4 dB` (`Det=64`) Cond. BLER (`CDL` / `TDL`) | `-8 dB` CDL 우위 (`CDL - TDL`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`MLP-Mixer (L=1, C=64)`** | 38.81% / 38.30% | **52.38%** / 66.67% | **11.11%** / 13.33% | **1.56% / 1.56%** | **-14.29%p** |
| **`YeDNN (drop=0.1, LeakyReLU)`** | 39.96% / 39.39% | **57.14%** / 80.95% | 13.33% / 13.33% | **1.56% / 1.56%** | **-23.81%p** |
| `ViT (Blind, L=1, d=128)` | 38.78% / **38.18%** | **61.90%** / 71.43% | 13.33% / **11.11%** | **1.56% / 1.56%** | **-9.52%p** |
| `Linear (out_576)` | 38.73% / 38.59% | **66.67%** / 76.19% | 13.33% / 13.33% | **1.56% / 1.56%** | **-9.52%p** |
| `MLP1 (H=512, LeakyReLU)` | 39.41% / 39.24% | **66.67%** / 80.95% | **13.33%** / 20.00% | **1.56% / 1.56%** | **-14.29%p** |
| `Practical 2D LMMSE (271-RE)` | 39.21% | 80.95% | 22.22% | 7.81% | — |
| `LS + 2D Interp (271-RE)` | 41.00% | 100.00% | 91.11% | 32.81% | — |

- **도메인 대조 결론:**
  - 무잡음 Raw `NRdump` EVM은 `TDL`이 `0.14~0.60%p` 낮았으나(`100%` CRC 통과 영역), 실질 복호 성능을 가르는 **저SNR AWGN 스윕(`-8 dB`)에서는 5개 모델 전부 `CDL-C/D` 학습 쪽이 `TDL-BCD`보다 `9.5%p~23.8%p` 낮은 BLER을 달성**했습니다. 특히 `TDL` 학습 `YeDNN`(`80.95%`)과 `MLP1`(`80.95%`)은 `-8 dB`에서 `Practical 2D LMMSE`(`80.95%`)를 넘지 못한 반면, `CDL` 학습 **`MLP-Mixer` (`52.38%`)**와 **`YeDNN` (`57.14%`)**은 고전 2D LMMSE 대비 `23.8~28.6%p` 앞섰습니다.
  - 시각화: [plot_271re_cdl_vs_tdl_nrdump.png](file:///C:/workspace/nr_ics/results/run_21_nrdump_271re_tdl/plot_271re_cdl_vs_tdl_nrdump.png) / [nrdump_cond_bler_evm_vs_snr.png](file:///C:/workspace/nr_ics/results/run_21_nrdump_271re_tdl/nrdump_cond_bler_evm_vs_snr.png)

---

## 7. 구현·수정 산출물 및 검증 상태 (`seed=42`)

### 7.1 주요 신규·수정 파일 목록
- **특징 추출 및 모델:**
  - [pilots.py](file:///C:/workspace/nr_ics/src/features/pilots.py) (`pilot_mode="dmrs_sss"` 지원, `_validate_one_layer_args`, `build_one_layer_input_features`, `compute_one_layer_preproc_flops`)
  - [simple_one_layer_mlp.py](file:///C:/workspace/nr_ics/src/models/simple_one_layer_mlp.py) & [yednn.py](file:///C:/workspace/nr_ics/src/models/yednn.py) (`activation="relu"|"leaky_relu"`, `negative_slope=0.01`, 출력단 무활성화 확인)
- **설정 및 실행 스크립트:**
  - [data_cdl_cd_seed42.json](file:///C:/workspace/nr_ics/configs/data_cdl_cd_seed42.json), [benchmark_fair_271re_cdl.json](file:///C:/workspace/nr_ics/configs/benchmark_fair_271re_cdl.json), [benchmark_fair_271re_tdl.json](file:///C:/workspace/nr_ics/configs/benchmark_fair_271re_tdl.json)
  - [run_fair_271re_cdl_benchmark.py](file:///C:/workspace/nr_ics/scripts/run_fair_271re_cdl_benchmark.py), [run_fair_398re_tdl_benchmark.py](file:///C:/workspace/nr_ics/scripts/run_fair_398re_tdl_benchmark.py) (`dmrs_sss 271-RE` & `LeakyReLU` 지원)
  - [eval_bler_waterfall_271re_cdl.py](file:///C:/workspace/nr_ics/scripts/eval_bler_waterfall_271re_cdl.py) (`6시나리오`·`3 km/h`·TDL `ID/OOD`·`ProcessPoolExecutor` 병렬 Polar 복호·`--test-split-from`), [eval_fixed_snr_sweep_271re.py](file:///C:/workspace/nr_ics/scripts/eval_fixed_snr_sweep_271re.py), [eval_nrdump_271re_cdl.py](file:///C:/workspace/nr_ics/scripts/eval_nrdump_271re_cdl.py), [compare_nrdump_271re_cdl_vs_tdl.py](file:///C:/workspace/nr_ics/scripts/compare_nrdump_271re_cdl_vs_tdl.py), [eval_nrdump_cdl_vs_tdl.py](file:///C:/workspace/nr_ics/scripts/eval_nrdump_cdl_vs_tdl.py)
- **단위·통합 테스트 (전 8개 스위트):**
  - [test_pilots_dmrs_sss.py](file:///C:/workspace/nr_ics/tests/test_pilots_dmrs_sss.py), [test_activation_leaky_relu.py](file:///C:/workspace/nr_ics/tests/test_activation_leaky_relu.py), [test_fair_271re_cdl_pipeline.py](file:///C:/workspace/nr_ics/tests/test_fair_271re_cdl_pipeline.py), [test_eval_271re_cdl.py](file:///C:/workspace/nr_ics/tests/test_eval_271re_cdl.py), [test_fair_271re_tdl_pipeline.py](file:///C:/workspace/nr_ics/tests/test_fair_271re_tdl_pipeline.py), [test_bler_waterfall_271re_extended.py](file:///C:/workspace/nr_ics/tests/test_bler_waterfall_271re_extended.py), [test_fixed_snr_sweep_and_compare_271re.py](file:///C:/workspace/nr_ics/tests/test_fixed_snr_sweep_and_compare_271re.py), [test_eval_nrdump_cdl_vs_tdl.py](file:///C:/workspace/nr_ics/tests/test_eval_nrdump_cdl_vs_tdl.py)

### 7.2 검증 요약
- **원본 보호 (`AGENTS.md` 준수):** `git status -s -- NRdump archive` 출력 0건(`NRdump/` 원본 캡처·`*.json` 및 `archive/` 무변경).
- **최종 실행·테스트 통과 내역:**
  - `271-RE CDL/TDL`·`500회 BLER`·`Fixed-SNR Sweep`·`NRdump` 관련 8개 테스트 스위트 전체 재실행 결과 **`92 passed in 33.26s`** (`.venv\Scripts\python.exe -m pytest ... -q`).
  - 전체 실험 실행 정상 완료(exit code `0`): `run_21_fair_271re_tdl` (`6m52s`), `run_21_nrdump_271re_tdl` (`236.4s`), `fixed_snr_sweep_271re_cdl` (`714.0s`), `bler_waterfall_271re_cdl_500` (`1474.0s`), `bler_waterfall_271re_tdl_500` (`1592.5s`), 기존 `run_20_fair_271re_cdl`·`bler_waterfall_271re_cdl`(`296.4s`)·`run_20_nrdump_271re_cdl`(`209.9s`).

---

## 8. 종합 결론 및 향후 남아 있는 과제

1. **최종 권고 학습 도메인·파일럿·아키텍처 조합 — `271-RE (dmrs_sss)` + `CDL-C/D` + `MLP-Mixer (L=1, C=64)`:**
   - **파일럿:** PSS 전력 부스팅 불변성이 보장되는 **`271-RE (dmrs_sss)`** 사용.
   - **학습 도메인:** 실측 저SNR(`-8 dB`) `NRdump` Conditional BLER 대조 결과, **`CDL-C/D`** 학습 모델이 동일 아키텍처의 `TDL-BCD` 학습 모델보다 `-9.5%p ~ -23.8%p` 우수함 (`MLP-Mixer` CDL **`52.38%`** vs TDL `66.67%`).
   - **주력 아키텍처:** **`MLP-Mixer (L=1, C=64)`** (`60.4K` params, `8.85 MFLOPs`)는 `CDL` 500회/pt BLER 전이구간 1위(`-8 dB 36.6%`, `-7 dB 18.2%`), `TDL` `OOD` 격차 `-0.002 dB`, `DS`/`Speed`/`CFO`/`STO` 4변수 Fixed-SNR 스윕 최상위권, `NRdump` 1위를 모두 동시에 만족하는 파레토 최적 모델입니다.
   - **초경량 단순 GEMV 대안:** `2.70 MFLOPs` 연산 예산이 최우선일 경우 **`YeDNN (drop=0.1, LeakyReLU)`** (`CDL` `-8 dB` BLER `37.8%`, `NRdump` `57.14%`)을 선택하며, `TDL` 도메인 학습보다는 `CDL` 도메인 학습 체크포인트를 사용해야 실측 성능이 유지됩니다.

2. **남아 있는 과제 (이번 실행 범위 제외):**
   - **OAI C 추론기(`nr_ssb_ce_oai`) 포팅 및 실시간 USRP B210 OTA 검증:** 이번 요청에 따라 제외된 C 가중치 export, `271-RE (dmrs_sss)` C 전처리/추론 래퍼 구현, `phy_procedures_nr_ue` 실시간 상용망 OTA 검증.
   - **혼합(`CDL + TDL` 전 프로파일) 및 극단 경계 확장 학습 검토:** `STO +8 samp` 및 `CFO ±600 Hz` 가장자리 열화 완화를 위한 학습 손상 범위 확장(`CFO ±750 Hz`, `STO ±10 samp`) 및 `CDL + TDL` 결합 풀 학습 효과 검증.
