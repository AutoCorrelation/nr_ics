# 5G NR 초기 접속(SSB/PBCH/DM-RS) AI/ML 채널 추정 구현 및 실험 결과 종합 보고서 (`run_01` ~ `run_04_ep300`)

본 문서는 `C:\workspace\nr_ics` 워크스페이스에서 구축한 3GPP TS 38.211/38.212 기반 5G NR SSB(Synchronization Signal Block) 채널 추정 프레임워크의 구현 내역과 `run_01`부터 `run_04_ep300`까지의 전 실험 결과를 종합 정리합니다. 모든 수치는 각 실험 디렉터리의 실제 평가 리포트 및 CSV에서 검증된 값이며, Read-Only 실측 USRP B210 `NRdump` 데이터(26개 20 ms 윈도우) 검증 결과를 포함합니다.

---

## 1. 시스템 구현 아키텍처

### 1.1 모듈 구성 및 검증 현황

| 계층 | 주요 파일 | 핵심 구현 내역 | 단위 테스트 |
| :--- | :--- | :--- | :---: |
| **3GPP 표준 규격** | `src/standard/sequences.py`, `bch.py`, `sync.py` | TS 38.211/38.212 PSS/SSS/PBCH DM-RS 시퀀스·자원 매핑, Polar 5G SCL 디코더, OAI Pre-CE 동기화. MATLAB R2026a 5G Toolbox와 bit-exact 교차 검증 완료. | 32/32 통과 |
| **일반화 채널 데이터** | `src/data/channel.py`, `dataset.py`, `nrdump.py` | Sionna 2.2 CUDA 배치(`cuda:0`) 기반 3GPP TR 38.901 `TDL-(A~E)` 및 `CDL-(A~E)` 생성, `realization_id` 단위 Zero-Leakage HDF5 분할(16k/2k/2k), Read-Only `NRdump` 로더. | 10/10 통과 |
| **특징 공학 (Features)** | `src/features/pilots.py`, `preprocessing.py`, `multiburst.py` | `144 RE` (`dmrs_only`) vs `398 RE` (`dmrs_pss_sss`, 등전력 EPRE), 입력 표현(`zero_filled`, `interp_2ch`, `interp_mask_3ch`), 가역적 `rms_only` 정규화, 다중 버스트 복소 켤레곱($H_k H_{k-1}^*$) Early Fusion. | 38/38 통과 |
| **고전 기준선 (Baselines)** | `src/baselines/ls.py`, `lmmse.py` | `LS + 2D Interp` (Upper Bound), `Practical 2D LMMSE`, `Parametric Oracle LMMSE`, 및 비유출(Leak-Free) 공분산 기반 **`Empirical Oracle LMMSE`** (Strict Lower Bound). | 14/14 통과 |
| **DL / KD 모델** | `src/models/reesnet.py`, `yednn.py`, `ce_vit.py`, `kd_students.py`, `kd_loss.py`, `factory.py` | 원논문 기반 `ReEsNet` (Li et al., WCL 2020), `YeDNN` (Ye et al., WCL 2018), `CE-ViT` (Liu et al., GLOBECOM 2023) 및 Gou et al. (IJCV 2021) 기반 KD Student 3종(`FlatResMLPStudent`, `PatchMixerDNNStudent`, `CompactYeDNNStudent`)과 `ResponseKDLoss`/`FeatureKDLoss`. | 28/28 통과 |
| **평가 및 실행 파이프라인** | `src/eval/metrics.py`, `evaluator.py`, `scripts/train_kd.py`, `scripts/run_02~04_*.py` | PBCH(432 RE)/Full(960 RE) NMSE, EVM(%), Cond./Overall BLER, PSS/SSS MDR, Params/FLOPs/Latency 프로파일링, GPU VRAM 상주 고속 학습(`train_kd.py`). | 7/7 통과 |

### 1.2 실측 USRP B210 `NRdump` 기준 검증
- 13개 40 ms 캡처 파일(총 26개 20 ms 윈도우) 전체에 대해 OAI Pre-CE 동기화, Top-1 SSB 인덱스 검출, MIB 복호(20 ms당 SFN +2 정합성), CRC-24C 통과율 **26/26 (100%)** 검증 완료 (`docs/nrdump_26_verification_report.md`).

---

## 2. 실험별 상세 결과 (`run_01` ~ `run_04_ep300`)

### 2.1 `run_01`: 기본 2×2 Ablation (`144` vs `398 RE` × `single` vs `multi`, 도플러 `0~100 Hz`)
- **설정**: `results/run_01/` — 12개 DL 런(`ReEsNet`, `YeDNN`, `CE-ViT`) + 6개 고전 기준선.
- **핵심 결과**:
  - `398 RE (DM-RS + PSS + SSS)` 가상 파일럿 확장이 전 모델에서 `144 RE` 대비 **약 `-1.5 ~ -1.9 dB`**의 일관된 NMSE 개선을 달성함.
  - 최고 DL 모델은 **`dmrs398_single / CE-ViT`** (`-17.71 dB` PBCH NMSE, Overall BLER `16.55%`, `151,592` params, `13.81 MFLOPs`)로 `Practical 2D LMMSE 398 (-17.18 dB, 17.10%)`을 상회함.
  - 실측 `NRdump` AWGN Noise-Loading **`-5 dB`** 환경에서 `CE-ViT 398`은 **Cond. BLER `3.12%`**를 기록해 `Practical LMMSE 398 (12.50%)` 대비 **4배 낮은 오류율**을 달성함 (`LS` `70.31%`).

| 모델 (`run_01`, `398 RE single`) | PBCH NMSE (dB) | Full NMSE (dB) | Overall BLER (%) | Params | MFLOPs |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `LS + 2D Interp (398 RE)` | -7.23 | -6.16 | 25.85 | - | - |
| `Practical 2D LMMSE (398 RE)` | -17.18 | -17.43 | 17.10 | - | - |
| `Oracle 2D LMMSE (398 RE)` | -19.09 | -19.45 | 16.45 | - | - |
| `YeDNN (398 single)` | -15.99 | -16.26 | 17.05 | 1,828,190 | 3.65 |
| `ReEsNet (398 single)` | -16.12 | -16.51 | 18.60 | 23,938 | 45.62 |
| **`CE-ViT (398 single)`** | **-17.71** | **-18.01** | **16.55** | **151,592** | **13.81** |

![Figure 1. run_01 2x2 Ablation PBCH NMSE (144 vs. 398 RE, single vs. multi)](../results/run_01/ablation_summary/fig_ablation_nmse_2x2.png)
*Figure 1. `run_01` 2×2 Ablation PBCH NMSE 비교 (`144` vs `398 RE` × `single_ssb` vs `multi_burst` 및 고전 기준선).*

![Figure 2. run_01 Complexity vs. PBCH NMSE](../results/run_01/ablation_summary/fig_complexity_vs_nmse.png)
*Figure 2. `run_01` 모델 복잡도(Params / FLOPs) 대비 PBCH NMSE 비교.*

![Figure 3. run_01 Real NRdump AWGN Noise-Loading BLER vs. SNR](../results/run_01/nrdump_snr_sweep/nrdump_bler_vs_snr.png)
*Figure 3. 실측 USRP B210 `NRdump` AWGN Noise-Loading Sweep (`-10 ~ +10 dB`) BLER 비교 (`-5 dB`에서 `CE-ViT 398` `3.12%` vs `Practical LMMSE` `12.50%`).*

---

### 2.2 `run_01_cevit_bilinear`: `CE-ViT` 2D Bilinear 사전 보간 Ablation
- **설정**: `results/run_01_cevit_bilinear/` — `zero_filled_3ch` vs `interp_2ch` vs `interp_mask_3ch` (144 RE 및 398 RE).
- **핵심 결과**:
  - **합성 테스트**: `398 RE interp_mask_3ch`가 `-17.98 dB` (`zero_filled` `-17.71 dB` 대비 `-0.27 dB`), `144 RE interp_2ch`가 `-16.45 dB` (`-0.46 dB` 개선)로 사전 보간의 합성 NMSE 이득 확인.
  - **실측 `NRdump` `-5 dB` 저SNR**: `144 RE`에서는 `interp_2ch`가 Cond. BLER를 `6.25% → 4.69%`로 개선했으나, `398 RE`에서는 `zero_filled_3ch`가 `3.12%`로 최저 BLER를 유지함(`interp_mask_3ch` `6.25%`).

![Figure 4. run_01_cevit_bilinear Real NRdump BLER vs. SNR](../results/run_01_cevit_bilinear/nrdump_snr_sweep/nrdump_bler_vs_snr.png)
*Figure 4. `CE-ViT` 2D Bilinear 사전 보간(`zero_filled_3ch` vs `interp_2ch` vs `interp_mask_3ch`) 실측 `NRdump` BLER Sweep 비교.*

---

### 2.3 `run_02`: 3GPP TN 계층화 도플러 (`0~400 Hz`) & 고속 이동성 벤치마크
- **설정**: `results/run_02/` — 계층화 도플러 `[0,50)`, `[50,200)`, `[200,400]` Hz (20k HDF5), 3GPP TN 평가 슬라이스 `TDL-C/CDL-C 300 ns` 보행자(`3 km/h`, `9.72 Hz`) 및 차량(`120 km/h`, `388.89 Hz`), 합성 평가 NMSE 전용(`eval_bler=False`), 60 epochs 학습.
- **기준선 보정**: 저SNR 구간에서 지수 PDP 불일치(`100 ns` vs `300 ns`)로 인해 `Practical LMMSE`가 모수형 `Oracle LMMSE`를 역전하던 현상을 규명하고, `src/baselines/lmmse.py`에 비유출 **`Empirical Oracle LMMSE`**를 추가하여 전 SNR 구간 Zero-Crossover 하한선을 확립함.
- **핵심 결과**:
  - 최고 Teacher 모델: **`run02::dmrs398_single_interp3` (`CE-ViT`, 60 ep)** — Continuous `-17.76 dB`, Ped 3 km/h `-16.96 dB`, Veh 120 km/h `-15.36 dB` (vs `Practical LMMSE 398`: `-16.88 / -16.39 / -14.29 dB`).
  - `run_01` (`0~100 Hz`) OOD 모델 대비 6개 전 구성이 고속 차량 `120 km/h`에서 **`-0.04 ~ -0.30 dB`** 일관 개선됨.
  - 실측 `NRdump` 26윈도우 전원 **26/26 (100%) CRC-24C 통과** (`38.97 ~ 39.94%` EVM).

![Figure 5. run_02 PBCH NMSE vs. SNR (Continuous / Ped 3 km/h / Veh 120 km/h)](../results/run_02/ablation_summary/fig_run02_nmse_vs_snr.png)
*Figure 5. `run_02` 3-패널 PBCH NMSE vs. SNR 곡선 (`LS + Interp` 상한선 및 `Empirical Oracle LMMSE` 엄밀 하한선 Zero-Crossover 검증).*

![Figure 6. run_01 vs. run_02 120 km/h OOD Gap](../results/run_02/ablation_summary/fig_run02_ood_gap_120kmh.png)
*Figure 6. 고속 차량 `120 km/h (388.89 Hz)` 환경에서 `run_01` (`0~100 Hz` OOD) 대비 `run_02` (`0~400 Hz`) 전 구성의 NMSE 개선폭.*

---

### 2.4 `run_03`: Offline Knowledge Distillation 17런 벤치마크 (100 epochs)
- **설정**: `results/run_03/` — Gou et al. (IJCV 2021) 기반 Offline KD. Frozen Teacher `run_02 CE-ViT (-17.76 dB, 13.81 MFLOPs)`로부터 Same-Pilot(`398→398`, 7런) + Cross-Pilot 특권정보 전이(`398→144`, 7런, 물리 RMS 스케일 정렬) + $\alpha \in \{0.3, 0.5, 0.7\}$ 민감도 스윕(3런) 총 **17런** 수행.
- **핵심 결과**:
  1. **순수 MLP에서의 극적인 KD 이득**: `FlatResMLP (398 RE)`는 Response KD로 **`-1.36 dB`** 급상승(`-16.13 → -17.49 dB`, Ped `-1.69 dB`, Veh `-1.30 dB`)하며 `9.26×` 적은 FLOPs(`1.49 MFLOPs`)로 `Practical LMMSE 398 (-16.88 dB)`을 `-0.61 dB` 상회. Cross-Pilot(`398→144`)에서도 **`-0.90 dB`** (`-14.57 → -15.47 dB`, `11.22×` FLOPs 절감) 전이 이득 확인.
  2. **Attention 없는 `PatchMixerDNNStudent`의 Teacher 역전**: `60,968` params (`2.49×` 압축), `4.94 MFLOPs` (`2.80×` 절감)으로 `α=0.3`에서 **`-18.25 dB`**를 기록하며 Teacher(`-17.76 dB`)를 `-0.49 dB` 능가. Student가 Teacher보다 강할 때 큰 `α (0.5→0.7)`나 `Feature KD (β=0.1)`를 강제하면 오히려 Teacher 수준(`-17.75 dB`)으로 끌려가는 **Teacher Ceiling 현상** 확인.
  3. **Cross-Pilot `144 RE` 실측 최고 성능**: `cp144_patch_mixer_reskd`가 `144 RE`만으로 `-16.84 dB` (`Practical LMMSE 144` 대비 `-1.17 dB`) 및 실측 `NRdump` **최저 EVM `39.41%`**(26/26 CRC 통과) 달성.

![Figure 7. run_03 Offline KD PBCH NMSE vs. SNR](../results/run_03/ablation_summary/fig_run03_kd_nmse_vs_snr.png)
*Figure 7. `run_03` Offline KD 3-패널 PBCH NMSE vs. SNR 비교 (Same-Pilot `398→398`, Cross-Pilot `398→144`, Teacher 및 고전 상·하한선).*

![Figure 8. run_03 Pareto Frontier: Compute (MFLOPs) vs. PBCH NMSE](../results/run_03/ablation_summary/fig_run03_pareto_flops_vs_nmse.png)
*Figure 8. `run_03` 연산량(MFLOPs) 대비 PBCH NMSE 파레토 프론티어 (`FlatResMLP`의 수직 KD 급상승 및 `PatchMixer`의 Teacher 능가).*

![Figure 9. run_03 Alpha Sensitivity Sweep](../results/run_03/ablation_summary/fig_run03_alpha_sweep.png)
*Figure 9. `PatchMixer (398 RE)` Response KD 가중치 $\alpha \in \{0.3, 0.5, 0.7\}$ 민감도 스윕 ($\alpha=0.3$ 최적, `-18.25 dB`).*

---

### 2.5 `run_04_ep300`: 300 Epochs 고에폭 공정 비교 & GPU VRAM 최적화
- **동기**: `run_02` Teacher가 60 ep로 미수렴 상태였고 `run_03` Student가 100 ep였으므로, Teacher와 7개 Same-Pilot Student 전원을 **동일 300 epochs (`AdamW + CosineAnnealingLR`)**로 재학습하여 공정 비교(`results/run_04_ep300/`, 기존 `run_01~03` 무변경).
- **시스템 최적화**: `scripts/train_kd.py`와 `scripts/run_04_epoch_benchmark.py`(`_train_cevit_teacher`) 모두 CPU `DataLoader` 병목을 제거하고 학습/검증 텐서(~820 MB)를 GPU VRAM에 1회 상주시키는 `torch.randperm` 직접 슬라이싱으로 통일해 전 8런을 처음부터 GPU 상주 조건으로 재실행함(에폭당 시간 `CE-ViT` `0.69s → 0.48s`, `CompactYeDNN` `0.67s → 0.22s`, `PatchMixer` `1.02s → 0.62s`).
- **핵심 결과 (`60/100 ep` vs `300 ep`, GPU 전량 상주 재실행 기준)**:

| 모델 (`398 RE`) | 이전 (60/100 ep) | **300 ep (Best Ep)** | $\Delta_{\text{Epoch}}$ | 300 ep $\Delta_{\text{KD}}$ | Ped 3 / Veh 120 (dB) | Params / MFLOPs | CPU (ms) | NRdump EVM (%) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| **`PatchMixer ResKD (α=0.3)`** | -18.25 | **-18.81** (299) | **-0.55** | **-0.18** | **-18.17 / -16.07** | **60,968 / 4.94** | 0.684 | 40.14 |
| `PatchMixer Scratch` | -18.24 | -18.63 (285) | -0.39 | - | -18.11 / -15.96 | 60,968 / 4.94 | 0.723 | 40.24 |
| `PatchMixer Res+FeaKD` | -17.75 | -18.51 (290) | -0.76 | +0.12 | -17.85 / -15.94 | 60,968 / 4.94 | 0.728 | 40.33 |
| **`CE-ViT Teacher`** | -17.76 (60 ep) | **-18.38** (278) | **-0.61** | - | -17.42 / -15.75 | 151,592 / 13.81 | 0.463 | **39.95** |
| **`FlatResMLP ResKD (α=0.5)`** | -17.49 | -17.41 (290) | +0.08 | **-1.58** | -16.48 / -14.70 | 749,824 / **1.49** | 0.356 | 40.97 |
| `FlatResMLP Scratch` | -16.13 | -15.83 (104) | +0.30 (과적합) | - | -14.75 / -13.42 | 749,824 / 1.49 | 0.394 | 41.42 |
| **`CompactYeDNN ResKD (α=0.5)`** | -15.87 | **-16.76** (300) | **-0.88** | **-1.30** | -16.22 / -14.53 | 1,018,112 / 2.03 | **0.085** | 40.55 |
| `CompactYeDNN Scratch` | -15.24 | -15.45 (297) | -0.21 | - | -14.87 / -13.50 | 1,018,112 / 2.03 | 0.096 | 41.03 |
| `Practical LMMSE (398 RE)` | - | -16.88 | - | - | -16.39 / -14.29 | - | - | 40.47 |
| `Empirical Oracle (398 RE)` | - | -19.28 | - | - | -21.93 / -20.38 | - | - | - |

- **300 ep에서 드러난 핵심 인사이트**:
  - `CE-ViT Teacher`가 300 ep로 `-18.38 dB`까지 충분히 수렴한 조건에서도 **`PatchMixer ResKD (α=0.3)`가 `-18.81 dB`**(Full Grid `-18.98 dB`)를 달성해 Teacher를 `-0.43 dB` (Ped `-0.75 dB`, Veh `-0.32 dB`), Scratch를 `-0.18 dB` 앞섰으며 **Empirical Oracle 하한선(`-19.28 dB`)과 단 `0.47 dB` 격차**까지 근접함.
  - `FlatResMLP Scratch`는 ep 104 이후 과적합(`+0.30 dB` 악화)된 반면, `FlatResMLP ResKD`는 ep 290까지 단조 수렴하며 **`-1.58 dB` KD 정규화 효과**를 실증함.
  - `CompactYeDNN ResKD`는 300 ep에서 **`-0.88 dB`** 추가 향상(`-16.76 dB`)하며 `0.085 ms` 초저지연(CPU 기준 `CE-ViT` 대비 `5.4×` 고속)으로 120 km/h에서 `Practical LMMSE (-14.29 dB)`를 `-0.24 dB` 상회함.

![Figure 10. run_04_ep300 Validation PBCH NMSE Convergence (Epoch 1~300)](../results/run_04_ep300/ablation_summary/fig_run04_val_nmse_convergence.png)
*Figure 10. `run_04_ep300` 8개 모델의 Epoch 1~300 검증 PBCH NMSE 수렴 곡선 (`FlatResMLP Scratch`의 ep 130 이후 과적합과 `ResKD`의 단조 수렴 대비).*

![Figure 11. run_04_ep300 Epoch Scaling Gain (60/100 ep vs. 300 ep)](../results/run_04_ep300/ablation_summary/fig_run04_epoch_gain_bar.png)
*Figure 11. `60/100 ep (run_02/03)` 대비 `300 ep (run_04_ep300)` Continuous Test PBCH NMSE 개선폭 비교 (`PatchMixer ResKD` `-18.81 dB`, Oracle `-19.28 dB`와 0.47 dB 격차).*

![Figure 12. run_04_ep300 PBCH NMSE vs. SNR (300 Epochs)](../results/run_04_ep300/ablation_summary/fig_run04_nmse_vs_snr.png)
*Figure 12. `run_04_ep300` 3-패널 PBCH NMSE vs. SNR 최종 비교 (Continuous / Ped 3 km/h / Veh 120 km/h).*

---

## 3. 실험 진화 마일스톤 요약 (`run_01` → `run_04_ep300`)

| 단계 | 실험 디렉터리 | 핵심 질문 / 변경점 | 최고 모델 (Continuous PBCH NMSE) | `Practical LMMSE 398` 대비 | 실측 `NRdump` CRC |
| :--- | :--- | :--- | :--- | ---: | :---: |
| **1** | `results/run_01/` | 144 vs 398 RE, single vs multi, 3종 DL 비교 (`0~100 Hz`) | `CE-ViT 398 single` (`-17.71 dB`) | -0.53 dB | 26/26 (100%) |
| **2** | `results/run_01_cevit_bilinear/` | `CE-ViT` Bilinear 사전 보간 (`zero_filled` vs `interp`) | `CE-ViT 398 interp3` (`-17.98 dB`) | -0.80 dB | 26/26 (100%) |
| **3** | `results/run_02/` | 3GPP TN `0~400 Hz` 계층화 도플러 + 3/120 km/h + Empirical Oracle | `CE-ViT 398 interp3` (60 ep, `-17.76 dB`) | -0.88 dB | 26/26 (100%) |
| **4** | `results/run_03/` | Offline KD 17런 (`398→398`, `398→144`, `α` 스윕, 100 ep) | `PatchMixer ResKD α=0.3` (`-18.25 dB`) | -1.37 dB | 26/26 (100%) |
| **5** | `results/run_04_ep300/` | Teacher·Student 동일 300 ep 공정 비교 + GPU VRAM 최적화 | **`PatchMixer ResKD α=0.3` (`-18.81 dB`)** | **-1.93 dB** | **26/26 (100%)** |

---

## 4. 핵심 요약 (Executive Summary)

1. **가상 파일럿 확장 (`144 → 398 RE`)의 압도적 효과**: 3GPP 규격상 등전력 송신되는 PSS/SSS를 DM-RS와 결합한 `398 RE` 입력은 전 모델과 채널 속도에서 **`-1.5 ~ -1.9 dB`**의 구조적 이득을 제공하며, 실측 `NRdump` `-5 dB` 환경에서 BLER를 `Practical LMMSE` 대비 최대 4배 낮춤.
2. **최종 우승 아키텍처 — `PatchMixerDNNStudent + Response KD (α=0.3, 300 ep)`**:
   - **성능**: Continuous **`-18.81 dB`** (Empirical Oracle LMMSE `-19.28 dB`과 단 **`0.47 dB` 격차**), Ped 3 km/h **`-18.17 dB`**, Veh 120 km/h **`-16.07 dB`**, 실측 `NRdump` **26/26 (100%) CRC 통과 (`40.14%` EVM)**.
   - **효율**: Attention 없는 순수 Linear 패치 믹싱 구조로 `CE-ViT Teacher` 대비 **파라미터 `2.49×` 압축 (`60,968`)**, **연산량 `2.80×` 절감 (`4.94 MFLOPs`)**을 달성하면서도 300 ep `CE-ViT (-18.38 dB)`를 **`-0.43 dB` 상회**.
3. **Knowledge Distillation의 3대 실증 가치 (Gou et al., 2021)**:
   - **대폭 성능 끌어올림**: 순수 MLP(`FlatResMLP`, `CompactYeDNN`)에서 Scratch 대비 **`-1.30 ~ -1.58 dB`** (Ped 최대 `-1.73 dB`) 개선.
   - **과적합 억제**: 고에폭(300 ep)에서 과적합되는 `FlatResMLP Scratch`를 단조 수렴으로 안정화.
   - **특권정보 전이 (`398 → 144 RE`)**: 추론 시 144 DM-RS만 사용하면서도 398-RE Teacher 지식을 전이받아 `FlatResMLP` **`-0.90 dB`** 개선, `PatchMixer 144` 실측 `NRdump` 최저 EVM **`39.41%`** 달성.
4. **배포 목적별 최종 추천 모델 3선**:
   - **최고 정확도 (균형형)**: `PatchMixer ResKD (398 RE, 300 ep)` — **`-18.81 dB`**, `60.9K` params, `4.94 MFLOPs`.
   - **최소 연산량 (FLOPs 최우선)**: `FlatResMLP ResKD (398 RE)` — **`-17.41 ~ -17.49 dB`**, **`1.49 MFLOPs`** (`CE-ViT` 대비 **`9.26×` 절감**), `Practical LMMSE` 상회.
   - **초저지연 (CPU 추론 최우선)**: `CompactYeDNN ResKD (398 RE, 300 ep)` — **`-16.76 dB`** (120 km/h `-14.53 dB`), **CPU `0.085 ms`** (`CE-ViT` 대비 **`5.4×` 고속**).
5. **완전한 재현성 및 무결성**: 3GPP 표준 단위 테스트(129+ tests), Zero-Leakage HDF5 분할, `Empirical Oracle LMMSE` 엄밀 하한선, 그리고 Read-Only USRP B210 `NRdump` 26/26 CRC-24C 검증을 전 실험(`run_01`~`run_04_ep300`)에 일관 적용함.
