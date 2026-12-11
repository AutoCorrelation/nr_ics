# 5G NR 초기 접속(SSB/PBCH/DM-RS) AI/ML 채널 추정 종합 연구 보고서 (`run_01` ~ `run_06`)

본 문서는 `C:\workspace\nr_ics`에서 구축한 3GPP TS 38.211/38.212 기반 5G NR SSB(Synchronization Signal Block) AI/ML 채널 추정 파이프라인의 **전체 실험 흐름(의사결정 근거 체인)** 과 `run_01`부터 `run_06_cdlc_ood`(입력 표현 비교, 배치사이즈 스윕, Attention Map 해석 포함)까지의 유효 실험 결과를 종합 정리합니다.

> **문서 정리 원칙 (Curation Policy)**
> 1. **근거 기반 실험 계보 명시 (§1)**: 각 실험이 **앞선 실험의 어떤 정량적 관측·한계(Trigger)** 때문에 설계되었고, **무슨 결론을 근거로 다음 실험으로 전환되었는지** 순차적 의사결정 흐름을 명확히 기록했습니다.
> 2. **유효 최신 수치 중심 수록 (§3)**: 축별 상세 성능표에서는 구버전 미수렴 수치(`run_02` 60 ep Teacher, `run_03` 100 ep Same-Pilot 중복 등)를 최신 300-epoch 공정 비교(`run_04_ep300`) 및 후속 검증으로 대체해 정리했습니다(단, 실험 전환의 원인이 된 수치는 §1 흐름 분석에 명시).
> 3. **확정 기준선 & 학습 설정**: 고전 기준선은 **`LS + 2D Interp` (Upper Bound)** 와 비유출 공분산 기반 **`Empirical Oracle LMMSE` (Lower Bound)** 로 통일했으며(`Practical 2D LMMSE` 제외), 배치사이즈 스윕 결과에 따라 **향후 기본 학습 배치사이즈는 `bs = 256`** 으로 확정 채택합니다.

---

## 1. 전체 실험 흐름 및 의사결정 근거 (`run_01` → `run_06`)

### 1.1 연구 진화 흐름도

```mermaid
flowchart TD
    S0["Stage 0: 3GPP TS 38.211/38.212 & OAI Pre-CE 검증\n(NRdump 26/26 CRC-24C 통과, Zero-Leakage 20k HDF5)"]
    R1["run_01 (0~100 Hz, zero_filled, rms_only)\n144 vs 398 RE x single vs multi x 3종 DL"]
    R1B["run_01_cevit_bilinear (CE-ViT)\nzero_filled vs interp_2ch vs interp_mask_3ch"]
    R2["run_02 (0~400 Hz 계층화 도플러)\n3 km/h vs 120 km/h OOD & Empirical Oracle 확립"]
    R3["run_03 (Offline KD 17런, 100 ep)\nSame-Pilot 398->398 & Cross-Pilot 398->144"]
    R4["run_04_ep300 (동일 300 ep 공정 비교)\nGPU VRAM 상주 학습 & 과적합/수렴 검증"]
    R5["run_05_dump_aware (실측 RF 열화 대응)\nDump-Aware + blind_align & PatchMixer pos_embed O/X"]
    R6A["run_06 Stage 1-3 (CDL-C 50~120 ns 특화)\n입력 3종 재검증 & ID vs OOD-1/2/3 & DD-NMSE"]
    R6B["run_06 Batch Size Sweep & Attention Viz\nbs in {64,128,256,512} & 4-Head Attention 해석"]

    S0 -->|"표준/실측 무결성 확보"| R1
    R1 -->|"398 RE (-1.72 dB) & single_ssb & CE-ViT 선정\n원논문 Bilinear 사전보간 이득 검증 필요"| R1B
    R1B -->|"interp_mask_3ch (-17.98 dB) 합성 1위\n0~100 Hz 한계 -> 고속 120 km/h 일반화 필요"| R2
    R2 -->|"CE-ViT 398 interp3 확정 (-17.76 dB)\n151.6K/13.81 MFLOPs 경량화 & 144 RE 전이 필요"| R3
    R3 -->|"PatchMixer(60.9K)가 60ep Teacher 추월 (-18.25 dB)\n60ep vs 100ep 불공정 비교 해소 필요"| R4
    R4 -->|"PatchMixer ResKD -18.81 dB (Oracle과 0.47 dB차)\n실측 NRdump EVM ~40% 정체 & RF 열화 미반영 해소 필요"| R5
    R5 -->|"blind_align +0.03 dB 불변성 & -5 dB BLER 3.23%\n단일 프로파일(CDL-C) 특화 시 OOD·STO 입력거동 검증 필요"| R6A
    R6A -->|"zero_filled ID 1위 / 단일 특화 OOD 붕괴 확인\n최적 BS 탐색 및 보간 경계 메커니즘 해석 필요"| R6B
```

### 1.2 단계별 근거–결정 매트릭스 (`Trigger → Design → Evidence → Next Decision`)

| 단계 | 실험 디렉터리 | 앞선 결과에서 도출된 문제·근거 (Trigger) | 실험 설계 핵심 | 핵심 관측 결과 (Evidence) | 다음 실험으로 이어진 결정 (Decision) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | [results/run_01/](../results/run_01/ablation_summary/ablation_report.md) | 초기 접속(SSB) 환경에서 파일럿 수, 다중 버스트 시간 결합, 최적 DL 백본 구조 미정 | `144 vs 398 RE` × `single vs multi(K=2, 20ms)` × `YeDNN / ReEsNet / CE-ViT` (`0~100 Hz`, `zero_filled`) | • `398 RE`가 `144 RE` 대비 **`-1.5~-1.9 dB`** 압승<br>• `20 ms` `multi_burst`는 도플러 비상관으로 `single` 대비 열세(`-17.41` vs `-17.71 dB`)<br>• **`CE-ViT 398 single`** 1위(`-17.71 dB`, `NRdump -5 dB` BLER `3.12%`) | 기본 축을 **`398 RE + single_ssb + CE-ViT`** 로 고정하고, `CE-ViT` 원논문의 2D Bilinear 사전 보간 효과를 확인하기 위해 **Stage 2** 진행 |
| **2** | [results/run_01_cevit_bilinear/](../results/run_01_cevit_bilinear/bilinear_ablation_report.md) | `run_01`은 `zero_filled`만 사용하여 `CE-ViT` 원논문(2D Bilinear Upsampling) 대비 입력 표현 손익 미검증 | `CE-ViT (144/398 RE)` × `{zero_filled, interp_2ch, interp_mask_3ch}` (`run_01` 동일 셋) | • 합성 `398 RE`: `zero_filled (-17.71)` → `interp_2ch (-17.88)` → **`interp_mask_3ch (-17.98 dB)`**<br>• *(단, 실측 `-5 dB` BLER는 `zero_filled 3.12%` < `interp_mask_3ch 6.25%`)* | 합성 NMSE 최고점인 **`interp_mask_3ch`** 를 표준 입력으로 채택하고, `0~100 Hz` 협대역 도플러의 고속 이동성(`120 km/h`) OOD 검증을 위해 **Stage 3** 진행 |
| **3** | [results/run_02/](../results/run_02/ablation_summary/ablation_report.md) | `0~100 Hz` 학습 모델이 3GPP TN 고속 차량(`120 km/h`, `388.89 Hz`)에서 일반화되는지 미확인; 모수형 Oracle LMMSE가 저SNR에서 역전됨 | 계층화 도플러 **`0~400 Hz`** 20k HDF5 + `3 km/h` / `120 km/h` 평가 + 비유출 공분산 **`Empirical Oracle LMMSE`** 신설 | • `Empirical Oracle`로 전 SNR **Zero-Crossover** 하한(`-19.28 dB`) 확립<br>• `run_01` OOD 대비 전 모델 `120 km/h` **`-0.04~-0.30 dB`** 개선<br>• `CE-ViT 398 interp3` (`60 ep`) 최고(`-17.76 dB`) | 고도플러 Teacher(`CE-ViT 398`)를 확보했으나, **`151.6K` params / `13.81 MFLOPs`를 경량화**하고 `144 RE` 전이 가능성을 보기 위해 **Stage 4** 진행 |
| **4** | [results/run_03/](../results/run_03/ablation_summary/kd_report.md) | `CE-ViT`의 연산량 경량화 및 PSS/SSS 없이 `144 RE`만 쓰는 추론기로의 특권정보 증류(`398→144`) 가능성 확인 필요 | Frozen `run_02 CE-ViT` 기반 Offline KD **17런** (`FlatResMLP`, `PatchMixer`, `CompactYeDNN` × Same/Cross-Pilot × $\alpha$ 스윕, `100 ep`) | • 순수 MLP(`FlatResMLP`)가 KD로 **`-1.36 dB`**(`398`), Cross-Pilot **`-0.90 dB`**(`144`) 급상승<br>• **`PatchMixer` (`60.9K`, `4.94 MFLOPs`)가 `α=0.3`에서 `-18.25 dB`로 Teacher(`-17.76 dB`) 추월**<br>• `β=0.1` Feature KD는 Weak-Teacher Ceiling 역효과 | Teacher(`60 ep` 미수렴, `ReduceLROnPlateau`) vs Student(`100 ep`, `CosineLR`)의 **에폭·스케줄 불공정성**과 에폭 부족 해소를 위해 **Stage 5** 진행 |
| **5** | [results/run_04_ep300/](../results/run_04_ep300/ablation_summary/epoch_comparison_report.md) | `run_02` Teacher(60 ep)와 `run_03` Student(100 ep) 모두 완전히 수렴하지 않은 상태여서 `PatchMixer` 우위의 공정 재검증 필요 | Same-Pilot `398 RE` 8개 전 모델 **동일 `300 ep`** (`AdamW + CosineLR`) + **GPU VRAM 상주 학습** 통일 | • Teacher `-18.38 dB` 수렴에도 **`PatchMixer ResKD` `-18.81 dB`**(Oracle과 `0.47 dB` 격차, `-0.43 dB` 우위)<br>• `FlatResMLP Scratch` **ep 104 과적합(`-15.83`)**을 KD가 **`-17.41 dB` (`-1.58 dB`)** 로 방어 | 합성 채널은 Oracle에 근접했으나, **실측 `NRdump` EVM(`~40%`) 정체** 원인(합성셋에 **RX 게인·STO·사업자 CFO·클리핑 미반영**) 및 `PatchMixer pos_embed` 검증 위해 **Stage 6** 진행 |
| **6** | [results/run_05_dump_aware/](../results/run_05_dump_aware/ablation_summary/run05_report.md) | 실측 `NRdump`의 강한 RF 열화(`±π` 심볼 위상 회전, 잔여 STO, 게인 변동, 클리핑)에 Clean 모델 취약성 및 `pos_embed` 유무 차이 규명 필요 | `(Unaware/rms_only vs Aware/blind_align)` × `(Dump-Unlike vs Dump-Like)` 2×2 + `PatchMixer pos_O/pos_X` (`300 ep`, `0~100 Hz`) | • `Unaware`는 `Dump-Like`에서 **`-3.8~-4.0 dB` 폭락**(`+14.4~+15.0 dB`)<br>• **`blind_align`으로 `+0.03 dB` 완전 불변성**, **`PatchMixer pos_O Aware` `-17.12 dB`** (`CE-ViT` 대비 `-1.17 dB`)<br>• 실측 `-5 dB` BLER `17.74% → 3.23%` (`5.5×`) & `pos_O > pos_X` (열화 시) | 실측 채널을 **좁은 단일 프로파일(`CDL-C 50~120 ns`) + 소규모 CFO/STO(`rms_only`)** 로 특화 학습하면 더 나을지(또는 OOD에 무너질지) 및 `rms_only+STO` 입력 3종 재비교를 위해 **Stage 7** 진행 |
| **7** | [results/run_06_cdlc_ood/](../results/run_06_cdlc_ood/ablation_summary/run06_report.md) | 10종 광역(`run_05`) 대비 단일 `CDL-C (50~120 ns)` 특화의 OOD 한계, `rms_only + STO ±6` 조건 입력 3종 재평가, 실측 `DD-NMSE` 정량화 필요 | ① 입력 3종 Ablation(`PatchMixer`&`CE-ViT`)<br>② ID vs OOD-1(광역)/2(`120km/h`)/3(`Dump-Like`)<br>③ 실측 26윈도우 **`PBCH DD-NMSE`** | • `rms_only+STO`에선 **`zero_filled` ID 1위**(`CE-ViT -21.38 dB`), 실측 `DD-NMSE`는 `CE-ViT interp_2ch`(`-8.54 dB`)<br>• `CDL-C` 단일 특화는 **OOD-1/2/3에서 `-14.1 / -11.8 / -3.6 dB` 붕괴**, OOD 구간선 `CE-ViT`가 `PatchMixer`보다 우수(`-0.91 dB`) | 학습 효율을 높일 **최적 `batch_size` 탐색**과, 왜 `zero_filled`가 `rms_only+STO`에서 `interp_*`를 앞섰는지 **내부 메커니즘 해석**을 위해 **Stage 8** 진행 |
| **8** | [batch_size_sweep](../results/run_06_cdlc_ood/batch_size_sweep/ablation_summary/run06_batch_size_sweep_report.md) & [attention_viz](../results/run_06_cdlc_ood/attention_viz/attention_stats.json) | `run_04` GPU 상주 루프 이후 `bs=128` 고정 상태의 최적 배치 크기 미확인; `CE-ViT`의 헤드·보간 경계 Attention 작동 방식 해석 필요 | ① `bs ∈ {64,128,256,512}` (`lr=1e-3`, `300 ep`)<br>② `ce_vit_bs256` + 입력 3종 4-Head Attention Map·`pos_embed` 추출 (`CDL-C N=2,000` & `NRdump 26 wins`) | • **`bs=256`** 이 `CE-ViT (-21.58 dB)`·`PatchMixer (-21.34 dB)` 모두 **최고 ID** + 학습 최대 **2.1× 가속**<br>• `interp_*` 모델은 PSS/SSS 경계(`k≈60, 180`) 불연속에 Attention 쏠림(`0.274 → 0.339`) 확인 | **`bs=256`을 표준 배치사이즈**로 확정하고, 향후 **광역 다중채널 + `Dump-Aware(blind_align)` + `PatchMixer/CE-ViT` 최종 Recipe** 도출 |

### 1.3 핵심 전환 지점 요약 (왜 다음 실험을 그렇게 정했는가?)

1. **파일럿과 구조 선택 (`run_01` → `run_01_cevit_bilinear`)**:
   - `run_01`에서 `398 RE`와 `single_ssb`, 그리고 `CE-ViT`가 경쟁 기법 대비 우위임이 수치로 확정된 뒤, *"추상적인 희소 0-패딩(`zero_filled`) 대신 원논문처럼 2D 사전 보간을 넣으면 어떨까?"* 라는 가설에서 `run_01_cevit_bilinear`를 분기했습니다. 합성 NMSE(`-17.98 dB`)는 개선되었으나 실측 `-5 dB` BLER(`zero_filled 3.12%` vs `interp_mask_3ch 6.25%`)에 남긴 미묘한 괴리는 훗날 `run_05`·`run_06`에서 **잔여 STO/CFO가 2D 직교 보간을 왜곡한다**는 사실로 원인이 규명됩니다.
2. **채널 일반화와 모델 경량화 (`run_02` → `run_03` → `run_04_ep300`)**:
   - `run_02`에서 `0~400 Hz` 도플러와 비유출 `Empirical Oracle` 하한을 세워 `CE-ViT Teacher`를 완성하자, 다음 자연스러운 질문은 *"초기 접속 단말에 얹을 수 있도록 더 가볍고(`PatchMixer`, `FlatResMLP`, `CompactYeDNN`) 적은 파일럿(`144 RE`)으로도 잘 추정할 수 있는가?"* 였고 이것이 `run_03` 17런 KD 실험이 되었습니다.
   - 그런데 `run_03`에서 **`PatchMixer`가 Teacher를 이겨버리는 역전**이 일어나자, *"Teacher가 60 ep 미수렴이라 진 건 아닌가?"* 라는 반증을 검증하기 위해 GPU VRAM 상주 최적화와 함께 **전원 동일 `300 ep` 공정 비교(`run_04_ep300`)** 를 수행했고, Teacher가 `-18.38 dB`까지 수렴해도 `PatchMixer ResKD`가 `-18.81 dB`로 우위임을 최종 확정했습니다.
3. **합성-실측 간극 돌파 (`run_04_ep300` → `run_05_dump_aware`)**:
   - 합성 채널에서는 Oracle과의 격차가 `0.47 dB`까지 좁혀졌음에도 **실측 USRP `NRdump` EVM이 `~40%`대에 정체**된 것이 결정적 신호였습니다. 실제 덤프의 RF 손상(RX 이득·`±π` 심볼 위상·잔여 STO·ADC 클리핑)을 분석해 `apply_dump_aware_impairments` + `blind_align`으로 정면 대응한 `run_05_dump_aware`에서 비로소 실측 `-5 dB` BLER가 `17.74% → 3.23%`로 5.5배 급감했고, 클린 환경과 정반대로 **`PatchMixer`에서 `pos_embed=True`가 필수적(`-0.30 dB`)** 임이 드러났습니다.
4. **특화 모델의 반증과 메커니즘 해석 (`run_05_dump_aware` → `run_06_cdlc_ood` → `bs=256` & `Attention Viz`)**:
   - `run_05`가 10종 광역 채널 기반이었기에, *"타깃 셀 환경(`CDL-C 50~120 ns`)에 좁혀 학습하면 실측 성능이 더 오르지 않을까?"* 를 반증 검증하기 위해 `run_06_cdlc_ood`를 수행했습니다. 결과는 ID(`-21.58 dB`)만 좋을 뿐 OOD 3종(`+7.3~+18.0 dB` 열화)과 실측 `NRdump` EVM(`40.13%`) 모두 `run_05` 광역 `Dump-Aware`(`38.86~39.13%`)에 못 미쳐 **광역 다중채널 + `Dump-Aware` 학습의 필요성**을 못 박았습니다.
   - 마지막으로 `bs=256` 최적 배치사이즈를 확정한 뒤, `CE-ViT` 내부 `4-Head Attention Map` 시각화를 통해 **`interp_*` 계열이 왜 `rms_only + STO`에서 `zero_filled`에 밀렸는지(앞단 보간의 PSS/SSS 경계 `k≈60, 180` 불연속에 어텐션이 쏠림)** 까지 메커니즘 수준에서 연결해 닫았습니다.

---

## 2. 시스템 구현 아키텍처 및 검증 현황

### 2.1 핵심 모듈 및 단위 테스트

| 계층 | 주요 파일 | 구현 내역 | 검증 현황 |
| :--- | :--- | :--- | :---: |
| **3GPP 표준 규격** | [sequences.py](../src/standard/sequences.py), [bch.py](../src/standard/bch.py), [sync.py](../src/standard/sync.py) | TS 38.211/38.212 PSS/SSS/PBCH DM-RS(`144 RE`), Polar 5G SCL 복호기, OAI Pre-CE 동기화. MATLAB R2026a 5G Toolbox와 bit-exact 교차 검증. | 32/32 통과 |
| **일반화 채널 데이터** | [channel.py](../src/data/channel.py), [dataset.py](../src/data/dataset.py), [nrdump.py](../src/data/nrdump.py) | Sionna 2.2 CUDA 배치(`cuda:0`) 기반 3GPP TR 38.901 `TDL-(A~E)`/`CDL-(A~E)` 생성(`3.5~3.55 GHz`, `30 kHz SCS`, `1Rx`, `240×4`), `realization_id` 단위 Zero-Leakage HDF5 분할(16k/2k/2k), Read-Only `NRdump` 로더. | 10/10 통과 |
| **특징 공학 & RF 열화** | [pilots.py](../src/features/pilots.py), [preprocessing.py](../src/features/preprocessing.py), [dump_aware.py](../src/features/dump_aware.py) | `144 RE` vs `398 RE (DM-RS+PSS+SSS)`, `zero_filled`/`interp_2ch`/`interp_mask_3ch`, 가역적 `rms_only`/`blind_align` 정규화, 실측 USRP RF 열화(RX 이득·심볼 위상·STO/CFO·1024-pt IFFT ADC 클리핑). | 62/62 통과 |
| **고전 상·하한선** | [ls.py](../src/baselines/ls.py), [lmmse.py](../src/baselines/lmmse.py) | `LS + 2D Interp` (Upper Bound) 및 학습셋 전용 비유출 공분산 기반 `Empirical Oracle LMMSE` (Strict Zero-Crossover Lower Bound). | 14/14 통과 |
| **DL / KD 모델** | [ce_vit.py](../src/models/ce_vit.py), [kd_students.py](../src/models/kd_students.py), [kd_loss.py](../src/models/kd_loss.py), [factory.py](../src/models/factory.py) | 원논문 기반 `CE-ViT` (Liu et al., GLOBECOM 2023), `PatchMixerDNNStudent` (`use_pos_embed=True/False`, Tolstikhin et al., NeurIPS 2021), `FlatResMLPStudent`, `CompactYeDNNStudent`, Gou et al. (IJCV 2021) Offline KD 손실 함수. | 28/28 통과 |
| **평가, 학습 & 시각화** | [evaluator.py](../src/eval/evaluator.py), [nrdump_dd.py](../src/eval/nrdump_dd.py), [train_kd.py](../scripts/train_kd.py), [visualize_cevit_attention.py](../scripts/visualize_cevit_attention.py) | PBCH(432 RE)/Full(960 RE) NMSE, Real `NRdump` CRC-24C 재부호화 기반 **PBCH Decision-Directed NMSE (`DD-NMSE`)**, EVM(%), BLER, GPU VRAM 상주 학습 루프, `CE-ViT` 4-Head Attention Map 추출·시각화. | 16/16 통과 |

### 2.2 실측 USRP B210 `NRdump` 기준 무결성
- 국내 3사(LGU+, SKT, KT) 40 ms 캡처 13개(총 26개 20 ms 윈도우, Read-Only) 전 구간에서 OAI Pre-CE 동기화, MIB(+2 SFN/20 ms) 및 CRC-24C **26/26 (100%)** 통과 확인([nrdump_26_verification_report.md](nrdump_26_verification_report.md)).

---

## 3. 핵심 설계 축별 실험 결과 (최신 유효 결과 정리)

### 3.1 기초 축 선별: 가상 파일럿 확장(`144 → 398 RE`) 및 초기 모델 비교 (`run_01`)
- **근거 및 목적**: `144 RE (DM-RS only)` vs `398 RE (DM-RS+PSS+SSS)`, `single_ssb` vs `multi_burst (K=2)`, 및 문헌 기반 DL 3종(`ReEsNet`, `YeDNN`, `CE-ViT`) 성능·복잡도 비교 (`0~100 Hz`, `20k` HDF5, `zero_filled`, `rms_only`).
- **확정 결론**:
  - `398 RE` 가상 파일럿 확장은 전 모델에서 `144 RE` 대비 **`-1.5 ~ -1.9 dB`** 의 구조적 이득을 제공함 (`CE-ViT single`: `-15.99 → -17.71 dB`).
  - `20 ms` 간격 `multi_burst (K=2)`는 시간 상관 저하로 인해 `single_ssb`보다 일관되게 열세(`-17.41` vs `-17.71 dB`)로 판명되어 이후 실험에서 `single_ssb`로 통일함.
  - `CE-ViT`가 `ReEsNet`(`-16.12 dB`, `45.62 MFLOPs`)과 `YeDNN`(`-15.99 dB`, `1.83M params`)을 모두 압도하며 기본 백본으로 선정됨.

| 모델 (`run_01`, `398 RE single_ssb`) | PBCH NMSE (dB) | Full NMSE (dB) | Overall BLER (%) | Params | MFLOPs | NRdump `-5 dB` Cond. BLER |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `LS + 2D Interp (Upper)` | -7.23 | -6.16 | 25.85 | - | - | 70.31% |
| `YeDNN (Ye et al., 2018)` | -15.99 | -16.26 | 17.05 | 1,828,190 | 3.65 | - |
| `ReEsNet (Li et al., 2020)` | -16.12 | -16.51 | 18.60 | 23,938 | 45.62 | - |
| **`CE-ViT (Liu et al., 2023)`** | **-17.71** | **-18.01** | **16.55** | **151,592** | **13.81** | **3.12%** |
| `Oracle 2D LMMSE (Lower)` | -19.09 | -19.45 | 16.45 | - | - | - |

![Figure 1. run_01 2x2 Ablation PBCH NMSE](../results/run_01/ablation_summary/fig_ablation_nmse_2x2.png)
*Figure 1. `run_01` 파일럿 수(`144` vs `398 RE`) × 버스트(`single` vs `multi`) 2×2 Ablation 결과 (`398 RE + single_ssb + CE-ViT` 우위 확립).*

![Figure 2. run_01 Real NRdump AWGN Noise-Loading BLER](../results/run_01/nrdump_snr_sweep/nrdump_bler_vs_snr.png)
*Figure 2. `run_01` 실측 `NRdump` AWGN Noise-Loading Sweep (`-5 dB`에서 `CE-ViT 398` Cond. BLER `3.12%` vs `LS` `70.31%`).*

---

### 3.2 고도플러(`0~400 Hz`) 300-Epoch 공정 비교 및 Offline KD (`run_04_ep300` + `run_03` Cross-Pilot)
- **근거 및 목적**: `run_02`에서 구축한 3GPP TN 계층화 도플러(`0~400 Hz`, `3 km/h` ~ `120 km/h`) 환경에서 Frozen `CE-ViT` Teacher와 경량 순수 DNN Student 3종(`PatchMixer`, `FlatResMLP`, `CompactYeDNN`)의 Offline Knowledge Distillation(Gou et al., IJCV 2021) 효과와, `run_03`의 에폭 불균형(`60 vs 100 ep`)을 해소한 동일 `300 ep` 수렴 특성을 GPU VRAM 상주 학습으로 공정 검증 (`interp_mask_3ch`, `rms_only`).
- **Same-Pilot (`398 → 398 RE`, `run_04_ep300`, 300 epochs, 100% GPU VRAM 상주 기준)**:

| 모델 (KD 방식) | Params (압축) | MFLOPs (절감) | CPU (ms) | **Cont `0~400 Hz` (dB)** | **300 ep $\Delta_{\text{KD}}$** | Ped `3 km/h` / Veh `120 km/h` (dB) | NRdump EVM (CRC) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `LS + 2D Interp (Upper)` | - | - | - | -7.49 | - | -7.92 / -7.02 | - |
| **`PatchMixer ResKD (α=0.3)`** | **60,968 (2.49×)** | **4.94 (2.80×)** | 0.684 | **-18.81** | **-0.18 dB** | **-18.17 / -16.07** | 40.14% (26/26) |
| `PatchMixer Scratch` | 60,968 (2.49×) | 4.94 (2.80×) | 0.723 | -18.63 | - | -18.11 / -15.96 | 40.24% (26/26) |
| **`CE-ViT Teacher (300 ep)`** | 151,592 (1.00×) | 13.81 (1.00×) | 0.463 | **-18.38** | - | -17.42 / -15.75 | **39.95%** (26/26) |
| **`FlatResMLP ResKD (α=0.5)`** | 749,824 (0.20×) | **1.49 (9.26×)** | 0.356 | **-17.41** | **-1.58 dB** | -16.48 / -14.70 | 40.97% (26/26) |
| `FlatResMLP Scratch` | 749,824 (0.20×) | 1.49 (9.26×) | 0.394 | -15.83 *(ep 104 과적합)* | - | -14.75 / -13.42 | 41.42% (26/26) |
| **`CompactYeDNN ResKD (α=0.5)`** | 1,018,112 (0.15×) | 2.03 (6.80×) | **0.085** | **-16.76** | **-1.30 dB** | -16.22 / -14.53 | 40.55% (26/26) |
| `CompactYeDNN Scratch` | 1,018,112 (0.15×) | 2.03 (6.80×) | 0.096 | -15.45 | - | -14.87 / -13.50 | 41.03% (26/26) |
| `Empirical Oracle LMMSE (Lower)` | - | - | - | **-19.28** | - | -21.93 / -20.38 | - |

- **Cross-Pilot 특권정보 전이 (`398 → 144 RE`, `run_03` 고유 결과, 100 ep)**:
  - 추론 시 `144 RE (DM-RS only)`만 관측하면서 `398 RE` Teacher의 물리 RMS 스케일 정렬 출력을 증류한 결과:
    - `FlatResMLP (144 RE)`: Scratch `-14.57 dB` → ResKD **`-15.47 dB`** (**`-0.90 dB`** 개선, `1.23 MFLOPs`, Teacher 대비 **`11.22×` 연산량 절감**).
    - `CompactYeDNN (144 RE)`: Scratch `-14.13 dB` → ResKD **`-14.65 dB`** (**`-0.53 dB`** 개선).
    - `PatchMixer (144 RE)`: **`-16.84 dB`** 및 실측 `NRdump` 26윈도우 **최저 EVM `39.41%`** (26/26 CRC 통과).
- **핵심 인사이트** (상세 구조 분석: [cevit_vs_patchmixer_analysis.md](cevit_vs_patchmixer_analysis.md)):
  1. **순수 MLP의 극적인 KD 이득 + 과적합 방지**: 2D 공간 구조가 없는 `FlatResMLP`·`CompactYeDNN`에서 Response KD가 **`-1.30 ~ -1.58 dB`** 개선 및 ep 104 과적합 완전 해소.
  2. **Attention 없는 `PatchMixer`의 Teacher 능가**: 3GPP SSB의 고정된 2D 격자(`240×4`) 특성상 `PatchMixer`가 Scratch부터 Teacher(`-18.38 dB`)를 `-0.25 dB` 앞질렀고, 약한 Response KD(`α=0.3`)에서 **`-18.81 dB`** (Empirical Oracle 하한선 `-19.28 dB`과 단 **`0.47 dB` 격차**) 달성. *(단, Weak-Teacher Ceiling으로 인해 FitNets Feature KD `β=0.1`은 `-18.51 dB`로 소폭 역효과.)*

![Figure 3. run_04_ep300 Validation PBCH NMSE Convergence](../results/run_04_ep300/ablation_summary/fig_run04_val_nmse_convergence.png)
*Figure 3. `run_04_ep300` Epoch 1~300 검증 PBCH NMSE 수렴 곡선 (`FlatResMLP Scratch`의 ep 104 과적합 vs `ResKD`의 단조 수렴 및 `PatchMixer ResKD` 최고 수렴).*

![Figure 4. run_03 Pareto Frontier: Compute (MFLOPs) vs. PBCH NMSE](../results/run_03/ablation_summary/fig_run03_pareto_flops_vs_nmse.png)
*Figure 4. `run_03` 연산량(MFLOPs) 대비 PBCH NMSE 파레토 프론티어 (`FlatResMLP`의 수직 KD 급상승 및 `PatchMixer`의 효율 우위).*

![Figure 5. run_04_ep300 PBCH NMSE vs. SNR (300 Epochs)](../results/run_04_ep300/ablation_summary/fig_run04_nmse_vs_snr.png)
*Figure 5. `run_04_ep300` 3-패널 PBCH NMSE vs. SNR 곡선 (`LS` Upper ~ `Empirical Oracle` Lower Zero-Crossover 검증).*

---

### 3.3 실측 RF 열화 대응: `Dump-Aware` 학습 × `Dump-Like` 평가 & `pos_embed` 검증 (`run_05_dump_aware`)
- **근거 및 목적**: `run_04`의 합성 성능 향상에도 실측 USRP `NRdump` EVM이 `~40%`대에 정체된 원인을 해소하기 위해, 실측에서 관측된 RF 열화 4종(RX 이득 `1~68.8`, 사업자별 심볼 위상 회전 `±π`, 잔여 STO `±5~12 samples`, 25% 확률 1024-pt IFFT ADC 클리핑) + `blind_align` 전처리를 반영한 `Dump-Aware` 학습과, `PatchMixer` 원논문(Tolstikhin et al., NeurIPS 2021 Sec. 2 p. 3)의 `pos_embed=False` (`pos_X`) vs `pos_embed=True` (`pos_O`)를 정밀 검증 (`0~100 Hz` 10종 광역, `398 RE`, `300 ep`).

| 모델 (`run_05`, `398 RE`, `300 ep`) | Regime (`norm_mode`) | Params | Dump-Unlike (dB) | **Dump-Like (dB)** | 불변성 $\Delta_{\text{Like-Unlike}}$ | **NRdump `-5 dB` Cond. BLER** | NRdump Raw EVM (CRC) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `ce_vit_unaware` | Unaware (`rms_only`) | 151,592 | -18.47 | -4.04 *(붕괴)* | +14.42 dB | 12.90% | 40.25% (26/26) |
| **`ce_vit_aware`** | **Aware (`blind_align`)** | 151,592 | -15.98 | **-15.95** | **+0.03 dB** | 6.45% | **38.86%** (26/26) |
| `patch_mixer_posO_unaware` | Unaware (`rms_only`) | 60,968 | -18.69 | -3.83 *(붕괴)* | +14.85 dB | 17.74% | 40.55% (26/26) |
| **`patch_mixer_posO_aware`** | **Aware (`blind_align`)** | **60,968** | **-17.15** | **-17.12** | **+0.03 dB** | **3.23%** | 39.13% (26/26) |
| **`patch_mixer_posX_unaware`** | Unaware (`rms_only`) | **57,896** | **-18.82** | -3.83 *(붕괴)* | +14.99 dB | 14.52% | 40.47% (26/26) |
| `patch_mixer_posX_aware` | **Aware (`blind_align`)** | 57,896 | -16.86 | -16.82 | **+0.04 dB** | 4.84% | 39.21% (26/26) |
| `LS + 2D Interp (Upper)` | Classical | - | -7.23 | -7.19 | +0.04 dB | - | - |
| `Empirical Oracle (Lower)` | Genie-Aligned Oracle | - | -19.22 | -19.16 | +0.06 dB | - | - |

- **핵심 발견**:
  1. **완벽한 RF 열화 불변성 (`+0.03 dB`) & 실측 `-5 dB` BLER 5.5× 개선**: `Dump-Like`에서 모든 `Unaware` 모델은 `-3.8~-4.0 dB`로 붕괴했으나, `Dump-Aware` 모델은 **`-11.91 ~ -13.28 dB`** 이득으로 `+0.03 dB` 불변성을 유지함. 실측 `NRdump` `-5 dB`에서 **`patch_mixer_posO_aware`가 Cond. BLER `3.23%`**를 기록해 `Unaware (17.74%)` 대비 **5.5×**, `CE-ViT Aware (6.45%)` 대비 **2×** 낮은 오류율을 달성하고, 원본 EVM도 전 모델 `-1.27 ~ -1.42%pt` 개선함.
  2. **열화 환경에서 더 커진 `PatchMixer` 우위 (`-1.17 dB`)**: `Dump-Aware` 조건에서 `PatchMixer pos_O (-17.12 dB)`가 `CE-ViT (-15.95 dB)`를 **`-1.17 dB`** 압도함.
  3. **`pos_embed` O vs. X 도메인 분화**: 클린(`Unaware`)에서는 원논문대로 **`pos_X (-18.82 dB)` > `pos_O (-18.69 dB)`** (`-0.13 dB`), 반면 `blind_align` 잔여 위상 지터가 존재하는 **`Dump-Aware` & 실측 `-5 dB`에서는 `pos_O (-17.12 dB, BLER 3.23%)` > `pos_X (-16.82 dB, BLER 4.84%)`** (`-0.30 dB`)로 명시적 위치 임베딩이 유리함.

![Figure 6. run_05 Dump-Unlike vs. Dump-Like PBCH NMSE vs. SNR](../results/run_05_dump_aware/ablation_summary/fig_run05_aware_vs_unaware_nmse.png)
*Figure 6. `run_05_dump_aware` 2-패널 PBCH NMSE vs. SNR (`Unaware`의 `Dump-Like` `-4 dB` 붕괴 vs `Aware`의 완전 불변성).*

![Figure 7. run_05 (Un)Aware x (Un)Like & pos_embed Ablation Bar](../results/run_05_dump_aware/ablation_summary/fig_run05_pos_embed_and_2x2_bar.png)
*Figure 7. `(Un)Aware × (Un)Like` 2×2 막대 비교 및 `PatchMixer pos_O` vs `pos_X` 성능 분화.*

![Figure 8. run_05 Real NRdump AWGN Noise-Loading Sweep](../results/run_05_dump_aware/ablation_summary/fig_run05_nrdump_sweep.png)
*Figure 8. 실측 `NRdump` AWGN Noise-Loading Sweep (`-5 dB`에서 `PatchMixer pos_O Aware` Cond. BLER `3.23%` 최저치).*

---

### 3.4 단일 프로파일(`CDL-C 50~120 ns`) 특화 vs. OOD 일반화, 파일럿 입력, 배치사이즈 & Attention 해석 (`run_06_cdlc_ood`)
- **근거 및 목적**: 실측 권장 파라미터(`CDL-C`, `50~120 ns`, `0~100 Hz`, `3.55 GHz`, Residual CFO `±150 Hz`, Residual STO `±6 samples`, `rms_only`)에 좁혀 특화 학습했을 때의 ① 파일럿 전처리 3종(`zero_filled`, `interp_2ch`, `interp_mask_3ch`) 비교, ② OOD 3종 및 실측 `NRdump` PBCH `DD-NMSE` 검증, ③ 배치사이즈(`64, 128, 256, 512`) 최적화, ④ `CE-ViT` Attention Map 메커니즘 해석을 순차 수행.

#### (a) 파일럿 입력 표현 3종 비교 (`CE-ViT` & `PatchMixer pos_O`, `CDL-C + CFO/STO`, `rms_only`, `300 ep`)

| 아키텍처 | Input Repr | In Ch | **ID PBCH NMSE (dB)** | ID Full (dB) | **NRdump `DD-NMSE` (dB)** | **NRdump EVM (%)** | CRC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`CE-ViT`** | **`zero_filled`** | 3 | **-21.38** *(ID 1위)* | **-21.54** | -8.37 | 40.13% | 26/26 |
| **`CE-ViT`** | **`interp_2ch`** | 2 | -21.32 | -21.49 | **-8.54** *(실측 1위)* | **39.75%** *(실측 1위)* | 26/26 |
| `CE-ViT` | `interp_mask_3ch` | 3 | -21.22 | -21.40 | -8.47 | 39.93% | 26/26 |
| **`PatchMixer pos_O`** | **`zero_filled`** | 3 | **-21.19** *(ID 1위)* | **-21.37** | -8.21 | 40.37% | 26/26 |
| `PatchMixer pos_O` | `interp_2ch` | 2 | -21.14 | -21.30 | -8.24 | 40.18% | 26/26 |
| `PatchMixer pos_O` | `interp_mask_3ch` | 3 | -21.03 | -21.21 | -8.26 | 40.26% | 26/26 |

> **결론**: `rms_only` + 잔여 `STO ±6 samples`에서는 저SNR 선형 보간 위상 왜곡이 없는 **`zero_filled`**가 두 모델 모두에서 ID 1위(`-21.38 / -21.19 dB`), 고SNR 위주인 실측 `NRdump`에서는 **`CE-ViT interp_2ch`**가 최고(`DD-NMSE -8.54 dB, EVM 39.75%`)를 기록함.

![Figure 9. run_06 Stage 1 CE-ViT Pilot Input Representation Ablation](../results/run_06_cdlc_ood/ablation_summary/fig_run06_cevit_pilot_repr_ablation.png)
*Figure 9. `CE-ViT` 파일럿 입력 3종(`zero_filled`, `interp_2ch`, `interp_mask_3ch`) ID NMSE vs. SNR (Bounded / Zoomed) 및 실측 `NRdump` DD-NMSE·EVM.*

#### (b) ID (`CDL-C 50~120 ns`) vs. OOD 3종 & 실측 `NRdump` `DD-NMSE` (`zero_filled`, `300 ep`)

| Estimator (`CDL-C` 특화) | ID `CDL-C` (dB) | OOD-1 광역 10종 ($\Delta$) | OOD-2 차량 `120 km/h` ($\Delta$) | OOD-3 `Dump-Like` ($\Delta$) | NRdump `DD-NMSE` (LGU / SKT / KT) | NRdump EVM |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: |
| **`CE-ViT`** | -21.38 | **-14.10** (+7.27) | **-11.78** (+9.60) | **-3.63** (+17.74) | **-8.37** (-7.90 / -12.63 / -5.33) | **40.13%** |
| `PatchMixer pos_O` | -21.19 | -13.67 (+7.52) | -10.94 (+10.25) | -3.34 (+17.85) | -8.21 (-7.80 / -12.50 / -5.11) | 40.37% |
| **`PatchMixer pos_X`** | **-21.43** | -13.71 (+7.71) | -10.87 (+10.55) | -3.43 (+18.00) | -8.26 (-7.83 / -12.59 / -5.13) | 40.37% |
| `LS + 2D Interp (Upper)` | -8.21 | -7.23 (+0.98) | -7.02 (+1.19) | -7.19 (+1.02) | -8.40 (-6.56 / -14.09 / -5.33) | 41.00% |
| `Empirical Oracle (Lower)` | -25.21 | -19.22 (+5.98) | -18.03 (+7.18) | -19.16 (+6.04) | - | - |

> **결론**: `CDL-C (50~120 ns)` 단일 특화 학습은 ID에서 `-21.43 dB`까지 도달하지만, 광역 OOD-1에서 `-13.7 ~ -14.1 dB`(`run_05` 일반화 `-18.82 dB` 대비 **`4.7 dB` 열화**), 고속 OOD-2에서 `-10.9 ~ -11.8 dB`(`run_04` `-16.07 dB` 대비 **`4.3~5.2 dB` 열화**), 강열화 OOD-3에서 `-3.5 dB`로 붕괴하며, 실측 `NRdump` EVM(`40.13%`)도 `run_05` 광역 `Dump-Aware` (`38.86~39.13%`)보다 `~1.2%pt` 열세임. **또한 OOD 전 구간에서는 `CE-ViT`가 `PatchMixer`보다 일반화 내성이 우수함(`OOD-2` `-0.91 dB` 우위).**

![Figure 10. run_06 ID vs. OOD-1/2/3 PBCH NMSE vs. SNR](../results/run_06_cdlc_ood/ablation_summary/fig_run06_id_ood_nmse_vs_snr.png)
*Figure 10. `CDL-C (50~120 ns)` 특화 모델의 ID 및 OOD 3종 NMSE vs. SNR 곡선 (OOD 고SNR 구간에서의 지연확산 불일치 바닥 확인).*

![Figure 11. run_06 Real NRdump 26-Window DD-NMSE & EVM](../results/run_06_cdlc_ood/ablation_summary/fig_run06_nrdump_dd_nmse.png)
*Figure 11. 실측 `NRdump` 26윈도우 사업자별(`Overall / LGU / SKT / KT`) PBCH `DD-NMSE` 및 `EVM` 비교.*

#### (c) 배치사이즈 스윕 (`bs ∈ {64, 128, 256, 512}`, 고정 `lr=1e-3`, `300 ep`, `zero_filled`)

| 모델 | Batch Size | Best Ep | **ID PBCH (dB)** | NRdump `DD-NMSE` (dB) | NRdump EVM (%) | 학습 시간 (300 ep) | 속도 (`sec/ep`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CE-ViT` | 64 | 296 | -21.52 | **-8.47** | **39.91%** | 272.9s | 0.910s |
| `CE-ViT` | 128 | 296 | -21.38 | -8.37 | 40.13% | 144.9s | 0.483s |
| **`CE-ViT`** | **256** | 296 | **-21.58** *(최적)* | -8.43 | 40.05% | **120.9s** | **0.403s** |
| `CE-ViT` | 512 | 296 | -21.20 | -8.38 | 40.10% | 111.9s | 0.373s |
| `PatchMixer pos_O` | 64 | 82 *(조기 정점)* | -21.28 | **-8.34** | **40.11%** | 337.3s | 1.124s |
| `PatchMixer pos_O` | 128 | 201 | -21.19 | -8.21 | 40.37% | 188.3s | 0.628s |
| **`PatchMixer pos_O`** | **256** | 295 | **-21.34** *(최적)* | -8.14 | 40.52% | **89.3s** | **0.298s** |
| `PatchMixer pos_O` | 512 | 290 | -21.24 | -8.21 | 40.33% | **65.7s** | **0.219s** |

> **채택 결론**: **`bs = 256`**이 `CE-ViT (-21.58 dB)`와 `PatchMixer (-21.34 dB)` 양쪽 모두에서 최고 ID 성능을 달성하면서 기존 `bs = 128` 대비 학습 시간을 최대 **2.1× 단축(`PatchMixer` `89.3s`, `0.298s/ep`)**하고 `bs = 64`의 조기 과적합도 방지하므로, **향후 기본 학습 배치사이즈를 `bs = 256`으로 채택**함.

![Figure 12. run_06 Batch Size Sweep: NMSE, Speed, and Real NRdump](../results/run_06_cdlc_ood/batch_size_sweep/ablation_summary/fig_run06_batch_size_nmse_and_speed.png)
*Figure 12. 배치사이즈별 ID PBCH NMSE, 300-epoch GPU 학습 시간, 및 실측 `NRdump` DD-NMSE·EVM 트레이드오프 (`bs = 256` 최적점).*

![Figure 13. run_06 Batch Size Validation Convergence](../results/run_06_cdlc_ood/batch_size_sweep/ablation_summary/fig_run06_batch_size_convergence.png)
*Figure 13. 배치사이즈별 Epoch 1~300 검증 PBCH NMSE 수렴 곡선 (`bs = 256`의 안정적 최종 수렴 확인).*

#### (d) `CE-ViT` 4-Head Self-Attention Map 시각화 및 입력 표현 메커니즘 해석 ([attention_stats.json](../results/run_06_cdlc_ood/attention_viz/attention_stats.json))
- **대상**: 최신 최고 성능 `CE-ViT` (`ce_vit_bs256`, ID `-21.58 dB`) 및 입력 3종(`zero_filled`, `interp_2ch`, `interp_mask_3ch`) 모델에 대해 `dataset_cdlc.h5` 테스트셋(`N=2,000`) 및 실측 `NRdump`(`N=26` wins)의 48개 패치(`S01=Sym0..1` 24패치 + `S23=Sym2..3` 24패치) Attention Map 추출.
- **핵심 관찰**:
  1. **4-Head 역할 분화**: `Head 0/1`은 동일 부반송파 대역의 시간 양 슬롯(`self_patch` `0.074/0.090` ≈ `same_freq_other_slot` `0.075/0.092`)을 1:1 결합, `Head 2`는 전 대역+외곽 경계 참조(`5.16 bits` 최고 엔트로피), `Head 3`은 인접 대역+중앙 PSS/SSS 앵커링(`0.330/0.312` 최고 중앙 가중치)을 담당함.
  2. **SNR 적응성**: Low SNR(`≤-5 dB`, `N=490`)에서는 넓게 분산해 잡음을 평균화하고, High SNR(`≥+10 dB`, `N=772`)에서는 대각선·경계로 날카롭게 집중함(실측 `NRdump`도 동일 패턴 재현).
  3. **`pos_embed` & `interp_*` vs `zero_filled` 역전 원인 규명**: `pos_embed`가 수작업 2D 인코딩 없이도 거리 기반 대각 코사인 유사도를 자가 학습함. 또한 `interp_2ch`/`interp_mask_3ch`에서는 앞단 2D 선형 보간이 **중앙 PSS/SSS 경계(`k≈60, 180`)에서 파일럿 밀도 급변 불연속**을 만들면서 Attention Key 가중치가 해당 경계에 강하게 쏠리는 현상(중앙 PSS Key 가중치 `zero_filled` 평균 `~0.274` → `interp_mask_3ch` 평균 `~0.339`)이 관측되어, 잔여 `STO + rms_only` 환경에서 `zero_filled`가 `interp_*`보다 ID 성능이 앞선 물리적 원인이 규명됨.

![Figure 14. CE-ViT Multi-Head Self-Attention Maps (bs=256)](../results/run_06_cdlc_ood/attention_viz/fig_cevit_attn_4heads_cdlc.png)
*Figure 14. `ce_vit_bs256`의 Head 0~3 및 평균 `48×48` Attention Map (`S01`/`S23` 시간 정렬 기준 헤드별 역할 분화 확인).*

![Figure 15. CE-ViT pos_embed & Input Repr Attention Comparison](../results/run_06_cdlc_ood/attention_viz/fig_cevit_attn_repr_and_pos_embed.png)
*Figure 15. 학습된 `pos_embed` 코사인 유사도 및 `zero_filled` vs `interp_2ch` vs `interp_mask_3ch` Attention 차이 (`interp_*`의 `k≈60, 180` 수직 띠 쏠림).*

---

## 4. 향후 실험을 위한 확정 표준 프로토콜 (Standard Recipe)

1. **기본 입력 포맷**: `398 RE (DM-RS + PSS + SSS)` + `single_ssb` (`target_burst_idx=-1`).
   - `blind_align` 적용(`Dump-Aware`) 시: `interp_mask_3ch` + `PatchMixer (use_pos_embed=True)` 조합 권장.
   - `rms_only` + 잔여 `STO` 환경 시: `zero_filled` (ID 최적) 또는 `interp_2ch` (고SNR/실측 최적).
2. **학습 데이터 일반화**: 단일 프로파일(`CDL-C 50~120 ns`) 고정 지양 — **3GPP `TDL/CDL (A~E)` 다중 프로파일 + 넓은 지연확산(`30~1,000 ns`) + 목표 도플러(`0~100 Hz` 또는 `0~400 Hz`) + `SNR -15~+25 dB` + `Dump-Aware` RF 열화 증강** 필수.
3. **표준 학습 하이퍼파라미터**: **`batch_size = 256` (확정 기본값)**, `epochs = 300`, `AdamW(lr=1e-3, weight_decay=1e-4)`, `CosineAnnealingLR(T_max=300, eta_min=1e-6)`, GPU VRAM 상주 텐서 슬라이싱.
4. **표준 평가 기준**: 고전 기준선은 **`LS + 2D Interp` (Upper)** 및 **`Empirical Oracle LMMSE` (Lower)** 로 한정(`Practical 2D LMMSE` 제외), 실측 `NRdump`는 26윈도우 **CRC-24C + EVM(%) + PBCH `DD-NMSE`(432 RE)** 및 필요 시 저SNR `-5 dB` Noise-Loading BLER로 검증.

---

## 5. 핵심 요약 (Executive Summary)

1. **근거 중심 실험 진화 (`run_01 → run_06`)**: 기초 파일럿/구조 선별(`run_01~01b`) → `0~400 Hz` 일반화·엄밀 하한(`run_02`) → KD 경량화·`PatchMixer` 발견(`run_03`) → 300 ep 공정 수렴 검증(`run_04`) → 실측 RF 열화 `blind_align` 돌파(`run_05`) → 단일 프로파일 특화 반증·`bs=256` 확정·Attention 해석(`run_06`)까지 매 단계 직전 결과의 정량적 한계를 근거로 다음 실험을 설계·검증함.
2. **최고 성능·경량 균형 아키텍처 — `PatchMixer` (`60,968` params, `4.94 MFLOPs`)**:
   - 고도플러(`0~400 Hz`) 300 ep: `PatchMixer ResKD (α=0.3)` **`-18.81 dB`** (Empirical Oracle `-19.28 dB`과 단 `0.47 dB` 격차, `CE-ViT` 대비 파라미터 `2.49×` 압축 / 연산량 `2.80×` 절감).
   - 실측 RF 열화(`Dump-Aware`): `PatchMixer pos_O (Aware)`가 `Dump-Like` **`-17.12 dB`** (`+0.03 dB` 완전 불변성, `CE-ViT Aware` 대비 `-1.17 dB` 우위) 및 실측 `NRdump` **`-5 dB` Cond. BLER `3.23%`** 달성.
   - 단, 좁은 단일 채널 학습 후 강한 OOD 분포 이동 시에는 `CE-ViT`의 입력 의존적 Self-Attention이 정적 `PatchMixer`보다 OOD 일반화 내성이 더 높음(`OOD-2` `-0.91 dB` 우위).
3. **Knowledge Distillation의 실질적 가치 (Gou et al., 2021)**:
   - 순수 MLP(`FlatResMLP`, `CompactYeDNN`)에서 **`-1.30 ~ -1.58 dB`** 개선 및 고에폭 과적합 완전 해소(`FlatResMLP`: `1.49 MFLOPs`, `9.26×` 연산량 절감 / `CompactYeDNN`: CPU `0.085 ms`, `5.4×` 고속).
   - Cross-Pilot(`398 → 144 RE`) 특권정보 전이로 `FlatResMLP` **`-0.90 dB`** 향상 (`11.22×` 연산량 절감).
4. **일반화 데이터 & `Dump-Aware` 필수성 입증**: `CDL-C (50~120 ns)` 단일 특화는 OOD에서 `+7.3 ~ +18.0 dB` 급락한 반면, `10종 광역 + Dump-Aware` 학습은 합성 `Dump-Like`와 실측 USRP `NRdump` 모두에서 일관된 최고 성능을 입증함.
5. **학습 효율 & 메커니즘 투명성 확보**: GPU VRAM 상주 학습 + **`batch_size = 256`** 채택으로 정확도 손실 없이(`CE-ViT -21.58 dB`, `PatchMixer -21.34 dB` 최고치) 학습 속도를 2배 이상 가속화했으며, `CE-ViT` Attention Map 분석으로 헤드 역할 분화 및 보간 경계 쏠림 현상까지 규명함.
