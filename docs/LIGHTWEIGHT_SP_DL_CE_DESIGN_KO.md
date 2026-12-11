# 3GPP 5G NR SSB 144-RE 초경량 신호처리 결합(SP-DL) 채널 추정기 설계 명세서 (`SP-SepMixer`)

> **범위 안내 (R1 — 설계 전용 산출물)**  
> 본 문서는 3GPP 5G NR SSB `dmrs_only (144 RE)` 환경에서의 신호처리 전처리와 초경량 신경망을 결합한 채널 추정 파이프라인·모델 아키텍처 **기술 설계 명세서**입니다. 요구사항(R1) 및 저장소 규약(`AGENTS.md`)에 따라 본 작업에서는 **설계서 작성만 수행**하며, `src/`, `scripts/`, `tests/`, `configs/`, `results/` 내 코드 구현, 설정 변경, 모델 학습 및 벤치마크 실행은 일체 수행하지 않습니다. 또한 `NRdump/` 및 `archive/` 디렉터리는 일절 참조·열람·수정하지 않았습니다.

---

## 1. 문서 개요 및 설계 목표 (R1–R5)

### 1.1 설계 배경 및 요구사항 요약

기존 `run_11_3gpp_3p5g_144re` 벤치마크(`results/run_11_3gpp_3p5g_144re/benchmark_report.md`)에서 `MLP-Mixer (L=1, C=64, drop=0.0)`는 576-RE Mean NMSE **`-12.511 dB`**를 달성하며 Blind DL 기준선 역할을 수행하였으나, **`49,096`개 파라미터**와 **`5.0170 MFLOPs`**(`5,016,960` FLOPs)를 소모합니다. 반면 `LS + 1D Freq Interp`는 `0.0035 MFLOPs`로 극도로 가볍지만 144-RE Comb-4 환경에서 **`+1.183 dB`**에 그쳐 심각한 잔류 위상·잡음 오차를 보입니다.

본 설계서는 이러한 간극을 해결하기 위해, 3GPP TS 38.211 PBCH DM-RS의 물리·신호처리 구조를 전면 활용하는 2단계 하이브리드 아키텍처 **`SP-SepMixer` (Signal-Processing Front-End + Separable Gap-Aware Conv-Mixer)**를 정의합니다.

- **R1 (설계 전용 범위)**: 텐서 형상, 수학식, 파라미터·FLOPs 산출, 논문 근거 및 검증 계획을 완결된 형태로 명세하되 코드 구현·학습은 후속 마일스톤으로 분리합니다.
- **R2 (144-RE Blind 제약 준수)**: 오직 `dmrs_only` (**144개 PBCH DM-RS RE**)만 사용합니다. `l=0` PSS(127 RE), `l=2` SSS(127 RE), `398 RE`/`271 RE` 확장 파일럿 및 Oracle 메타데이터(`[SNR, Doppler, DelaySpread]`, `cfo_hz`, `sto_samples`, `nv_true`)는 입력·추론 과정에서 엄격히 배제합니다.
- **R3 (초경량화 최우선)**: Stage A(신호처리 전·후처리)와 Stage B(신경망)를 합산한 **End-to-End 총량** 기준으로도 `MLP-Mixer` 대비 파라미터 `< 49,096`, 연산량 `< 5.0170 MFLOPs`를 큰 여유로 하회하는 구조를 설계합니다.
- **R4 (원본 논문 기반 검증 및 Abstract 추측 금지)**: 모든 설계 결정의 문헌 근거를 **Group A(로컬 원본 PDF 검증 완료 / 3GPP 표준·고전 DSP)**와 **Group B(후속 구현 전 사용자에게 원본 PDF 제공을 요청해야 하는 외부 논문)**로 명확히 분리합니다.
- **R5 (공정 벤치마크 및 회귀 테스트 정합성)**: `run_11_3gpp_3p5g_144re` 동일 데이터셋·지표·서브그룹·스윕 및 `tests/` 단위 테스트 불변조건을 후속 검증 계획에 반영합니다.

### 1.2 제안 모델(`SP-SepMixer`) vs 기존 베이스라인 목표 비교표

기준 벤치마크: `results/dataset_3gpp_3p5g/dataset_3gpp_3p5g.h5` (`Test N = 2,000`, `144 RE`, `rms_only`, `seed = 42`, `300 epochs`).

| 기법 / 모델 | Blind 여부 | Mean NMSE 576 (dB) | PBCH 432 NMSE (dB) | Params | Stage A SP FLOPs | Stage B NN FLOPs | Total MFLOPs (E2E) | `MLP-Mixer` 대비 절감률 (Params / MFLOPs) | GPU ms/SSB |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `LS + 1D Freq Interp` | Blind | +1.183 | +0.500 | 0 | 3,456 | 0 | 0.0035 | -100.0% / -99.9% | N/A |
| `MLP-Mixer (L=1, C=64, drop=0.0)` | Blind | **-12.511** | -12.508 | **49,096** | 3,456 | 5,013,504 | **5.0170** | 기준 (0.0% / 0.0%) | 0.7233 |
| `ViT (Blind, L=1, d=128)` | Blind | -12.413 | -12.411 | 144,920 | 3,456 | 14,352,384 | 14.3558 | +195.2% / +186.1% | 0.8253 |
| `CE-ViT (Token, L=1, d=128)` | **Oracle** | -12.928 | -12.927 | 146,264 | 3,456 | 14,426,688 | 14.4301 | +197.9% / +187.6% | 1.1253 |
| `Genie-Aligned Empirical Oracle LMMSE` | **Oracle** | -14.543 | -14.543 | 0 | 4,816,080 (chol) / 668,736 (pre) | 0 | 4.8161 / 0.6687 | — | N/A |
| **`SP-SepMixer-Tiny (d=32, L=2)`** *(제안)* | **Blind** | 목표: ~`-12.5` 근접 | — | **17,752** | 49,375 | 1,204,352 | **1.2537** | **-63.8% / -75.0%** | 목표 < 0.7 |
| **`SP-SepMixer-Base (d=40, L=2)`** *(주력)* | **Blind** | 목표: `-12.511` 근접/상회 | — | **25,044** | 49,375 | 1,751,808 | **1.8012** | **-49.0% / -64.1%** | 목표 < 0.7 |
| **`SP-SepMixer-Plus (d=48, L=2)`** *(제안)* | **Blind** | 목표: `-12.511` 상회 | — | **33,488** | 49,375 | 2,397,824 | **2.4472** | **-31.8% / -51.2%** | 목표 < 0.7 |

> **주**: `SP-SepMixer`의 NMSE 수치는 설계 목표이며, 실제 테스트 성능은 Group B 논문 원본 PDF 확인 및 후속 구현·학습 완료 후 `run_11_3gpp_3p5g_144re`와 동일 파이프라인에서 측정합니다. 위 표의 모든 파라미터 및 FLOPs는 `src/baselines/complexity.py` 및 `src/eval/metrics.py:profile_model_complexity()` 규약에 따라 산술적으로 검증된 확정치입니다.

---

## 2. 3GPP TS 38.211 SSB 144-RE 물리 구조 및 기존 기법 병목 진단

### 2.1 대상 무선 환경 및 3GPP TS 38.211 SSB 144-RE 물리 격자

본 설계가 대상으로 하는 기준 물리 계층(`configs/data_3gpp_3p5g.json`, `results/dataset_3gpp_3p5g/dataset_3gpp_3p5g.h5`)은 다음과 같습니다.

- **반송파 및 OFDM 파라미터**: $f_c = 3.5\text{ GHz}$ (Band n78), 부반송파 간격 $\Delta f = 30\text{ kHz}$ (Case C), $N_{\text{FFT}} = 1024$, Normal CP $N_{\text{CP}} = 72\text{ samples}$ ($\approx 2.34\,\mu\text{s}$), 샘플링 주파수 $f_s = 30.72\text{ MHz}$ ($T_s = 1/f_s \approx 32.55\text{ ns}$), 심볼 길이 $T_{\text{sym}} = (1024 + 72)/30.72\times 10^6 \approx 35.677\,\mu\text{s}$, 1T1R.
- **채널 및 RF 열화 범위 (`rf_impairments_baked=True`)**:
  - 채널 프로파일: `CDL-C` (NLOS 50%, 300 ns 정규화 최대 탭 $8.6523 \approx 2.60\,\mu\text{s}$로 Normal CP 초과 가능) / `CDL-D` (LOS 50%), Test `N = 2,000` (`1,000` CDL-C + `1,000` CDL-D).
  - RMS 지연 확산 $\tau_{\text{rms}} \in [50, 400]\text{ ns}$ (로그 균등), UE 속도 $v_{\text{UE}} \in [0, 150]\text{ km/h}$ ($f_d = v_{\text{UE}} f_c / c \in [0, 486.4]\text{ Hz}$).
  - 활성 SSB RE당 SNR ($E_s/N_0$): $[-15, +10]\text{ dB}$.
  - 잔류 CFO: 기지국 $\pm 0.05\text{ ppm}$ ($\pm 175\text{ Hz}$) + 단말 $\pm 0.1\text{ ppm}$ ($\pm 350\text{ Hz}$) $\implies \text{CFO} \in [-525, +525]\text{ Hz}$ (시간 영역 ICI 및 심볼 간 위상 회전 포함).
  - 잔류 STO: $\text{STO} \in [-8.0, +8.0]\text{ samples}$ ($\approx \pm 0.2604\,\mu\text{s}$; Early $<0$, Late $\ge 0$; 시간 영역 CP/ISI 포함).
- **데이터 분할**: `realization_id` 단위 그룹 분할 (`Train 16,000 / Val 2,000 / Test 2,000`, Data Leakage 0건).

3GPP TS 38.211 기준 SSB 자원은 전체 $240\text{ SC} \times 4\text{ symbols} = 960\text{ RE}$ ($k \in [0, 239]$, $l \in \{0, 1, 2, 3\}$)로 구성되며, PBCH DM-RS의 주파수 오프셋은 물리 셀 ID로부터 $v = N_{\text{ID}}^{\text{cell}} \bmod 4 \in \{0, 1, 2, 3\}$으로 결정됩니다. 모든 3GPP 인덱스·시퀀스는 `src/standard/sequences.py`(`pbch_dmrs_indices`, `pbch_dmrs_sequence` 등)를 통해 생성되며 임의 단순화·하드코딩을 금지합니다.

- **144 DM-RS RE 배치 (`dmrs_only`)**:
  - $l = 1$: 전 대역 240 SC에 걸친 60개 RE ($k = 4m + v,\; m \in \{0, \dots, 59\}$).
  - $l = 2$: 중앙 **SSS/보호 대역 갭($k \in [48, 191]$, 144 SC = 12 RB)**을 사이에 두고 양쪽 외곽에만 24개 RE 배치:
    - 하단 PBCH 대역 ($k \in [0, 47]$, 4 RB): 12개 RE ($k = 4m + v,\; m \in \{0, \dots, 11\}$).
    - 상단 PBCH 대역 ($k \in [192, 239]$, 4 RB): 12개 RE ($k = 4m + v,\; m \in \{48, \dots, 59\}$).
  - $l = 3$: 전 대역 240 SC에 걸친 60개 RE ($k = 4m + v,\; m \in \{0, \dots, 59\}$).
- **정규 48-RB / 576-RE 순서 (`extract_pbch_576_from_grid`, `scatter_pbch_576_to_grid`)**:
  - 인덱스 `0..239` (20 RB, 토큰 `0..19`): $l=1,\; k=0..239$
  - 인덱스 `240..287` (4 RB, 토큰 `20..23`): $l=2,\; k=0..47$
  - 인덱스 `288..335` (4 RB, 토큰 `24..27`): $l=2,\; k=192..239$
  - 인덱스 `336..575` (20 RB, 토큰 `28..47`): $l=3,\; k=0..239$
  - 비-PBCH 32개 RB ($l=0$ 240 RE + $l=2, k=48..191$ 144 RE = 384 RE)는 평가·추론에서 완전히 제외·영마스킹됩니다.
- **엄격한 Blind 제약**: $l=0$ PSS(127 RE), $l=2, k=56..182$ SSS(127 RE), `398 RE` (`dmrs_pss_sss`), `271 RE` (`dmrs_sss`) 및 Oracle 채널 정보(`[SNR, Doppler, DelaySpread]`, `cfo_hz`, `sto_samples`, `nv_true`)는 절대 사용하지 않습니다.

### 2.2 기존 기법(`LS + 1D Interp`, `MLP-Mixer`)의 물리적·연산적 병목 진단

1. **`LS + 1D Freq Interp`가 `+1.183 dB`로 붕괴하는 원인**:
   - Comb-4 파일럿 간격 $\Delta k = 4$ ($120\text{ kHz}$)에서 잔류 $\text{STO} \in [-8, +8]\text{ samples}$만으로도 인접 파일럿 간 선형 위상 회전은 $\Delta\phi_{\text{STO}} = 2\pi \cdot 4 \cdot 8 / 1024 \approx 11.25^\circ/\text{pilot}$에 달하며, `CDL-C` 300–400 ns의 비표본지연 다중경로($\tau_{\max} \approx 2.6\,\mu\text{s}$)가 더해지면 $\Delta\phi = 2\pi \cdot 120\text{ kHz} \cdot 2.6\,\mu\text{s} \approx 112^\circ/\text{pilot}$의 급격한 위상 회전이 발생합니다.
   - 1D 복소 직선(chord) 보간은 단위원 원호 위의 회전을 현(chord)으로 근사하므로 진폭 감쇠($\cos(\Delta\phi/2)$)와 고주파 위상 왜곡을 유발하고, 저SNR($-15\text{ dB}$) 잡음을 억제하지 못해 `+1.183 dB`의 높은 오차를 낳습니다.

2. **`MLP-Mixer (L=1, C=64, S=48)`의 파라미터·연산량 비효율 (`49,096` params, `5.0170 MFLOPs`)**:
   - 구조적 분해(`src/models/mlp_mixer.py` 실측) 결과:
     - **`Channel-MLP` (`64 -> 256 -> 64`)**: **`33,088` params (전체의 67.4%)**, `3,145,728` FLOPs (**NN FLOPs의 62.7%**).
     - **`Token-MLP` (`48 -> 128 -> 48`)**: **`12,464` params (전체의 25.4%)**, `1,572,864` FLOPs (NN FLOPs의 31.4%).
     - `Stem` + `Head` + `LayerNorm`: `3,544` params (7.2%), `294,912` FLOPs (5.9%).
   - 즉 파라미터의 **92.8%**가 48개 토큰 전역 밀집 투영(`Token-MLP`)과 4× 확장 채널 밀집 투영(`Channel-MLP`)에 집중되어 있습니다.
   - 더욱이 입력이 선처리 없는 원시 `LS + 1D Interp` (`[2, 576, 1]`)이므로, `MLP-Mixer`는 제한된 1개 블록 안에서 **이산 푸리에 기저(DFT denoising), STO/CFO 위상 기울기 보정, 비선형 잡음 수축(shrinkage)**을 모두 암묵적으로 학습해야 하는 물리적 비효율을 겪습니다.

3. **Comb-4 (`120 kHz`) 지연 도메인 무왜곡 창 및 60-pt vs 240-pt FFT 등가성**:
   - $l=1$과 $l=3$의 $N_p = 60$개 균일 Comb-4 파일럿($\Delta f_p = 4 \times 30\text{ kHz} = 120\text{ kHz}$)은 지연 도메인에서 비모호 나이퀴스트 창 $T_{\text{unambig}} = 1 / 120\text{ kHz} = 8.333\,\mu\text{s}$ ($\approx 256\text{ samples}$)을 제공합니다. 이는 Normal CP ($2.34\,\mu\text{s}$) + `CDL-C` 최대 초과 지연 ($\approx 2.60\,\mu\text{s}$) + 잔류 STO ($\pm 0.26\,\mu\text{s}$) 합계를 넉넉히 수용하므로 **지연 도메인 에일리어싱(aliasing)이 원리적으로 발생하지 않습니다.**
   - 60-pt Comb-4 IFFT와 240-pt 전체 SSB IFFT는 동일한 $7.2\text{ MHz}$ 대역폭($240 \times 30\text{ kHz}$)을 포괄하므로 지연 탭 간격이 $\Delta\tau = 1 / 7.2\text{ MHz} = 138.89\text{ ns}$로 **완전히 동일**합니다. 따라서 보간 전 60개 파일럿에서 직접 60-pt IFFT를 수행하면 선형 보간 왜곡을 원천 차단하는 동시에 IFFT 연산량을 **`1,772` vs `9,488` FLOPs/심볼(5.35배)**로 절감할 수 있습니다.

---

## 3. 제안 파이프라인 전체 구조 및 텐서 흐름 (End-to-End Pipeline)

제안하는 **`SP-SepMixer`**는 **Stage A (결정론적 3GPP-Aware Blind 신호처리 전·후처리)**와 **Stage B (초경량 분리형 격자 정제 신경망 `ConvSepSSBNet`)**로 구성됩니다.

```mermaid
flowchart TB
    IN["수신 144 DM-RS RE (Blind)<br/>Y[k,l], (k,l) in P_144(pci)"] --> SA1["Stage A-1: Comb-4 LS 추출 & rms_only 정규화<br/>s, h_tilde_LS in C^144"]
    SA1 --> SA1B["Stage A-2a (비순환 선행 잡음 추정):<br/>l=2 외곽 24 SC 차분 d_123_raw -> sigma_n_pre^2 -> alpha_conf"]
    SA1 --> SA2["Stage A-2b: Blind 위상 기울기 (r_f, r_t13)<br/>& alpha_conf 게이팅 + 물리 클램핑<br/>-> (omega_f_hat, dphi_t_hat), 위상 테이블 p_576 저장"]
    SA1B --> SA2
    SA2 --> SA3["역회전 정합 h_tilde_a [C^144]"]
    SA3 --> SA4["Stage A-3: l=2 갭 브리지 (m=12..47)<br/>+ 60-pt IFFT -> 균형 대칭 창 (L_pos=13, L_neg=12)<br/>+ v-shift 보상 -> 240-pt FFT -> H_DFT_576"]
    SA3 --> SA5A["정합 후 직교 시간차분 (d_13, d_123) -> sigma_n^2<br/>& 960 kHz (Delta k=32, 112쌍) 상관 (r_f32, E_pair32)"]
    SA1 --> SA5A
    SA5A --> SA5["Stage A-4: 4차원 Blind SP 벡터 z_SP [B, 4]<br/>(Log-SNR, Bounded DS_32, Doppler, |omega_f|)<br/>+ Train-only Z-score 표준화 -> z_tilde_SP"]
    SA4 --> XSP["5채널 정규 576-RE 입력 X_SP [B, 5, 576, 1]<br/>Ch0-1: H_DFT_576 | Ch2-3: 파일럿 잔차 | Ch4: M_DMRS"]

    XSP --> SB1["Stage B Stem: RB Patch (12x1) -> [B, 48, 60]<br/>Linear(60, d) + pos_embed -> [B, 48, d]"]
    SA5 --> FILM["sp_mlp: Linear(4,16)->GELU->Linear(16, 2*d*L)<br/>-> (gamma_l, beta_l)"]
    SB1 --> BLK["L=2 ConvSepSSBBlock:<br/>Scatter [B,d,20,3] -> dwconv_tf (5x3) -> GELU * gap_mask<br/>-> dwconv_dil (5x1, d=3) -> Gather [B,48,d] + Skip<br/>-> SE -> FiLM(gamma_l, beta_l) -> channel_mlp (2x) + Skip"]
    FILM --> BLK
    BLK --> HEAD["Head: LayerNorm(d) -> Linear(d, 24)<br/>-> Unpatchify Delta_H [B, 2, 576, 1]"]
    XSP -->|"Ch0-1 Residual Skip"| ADD(("+"))
    HEAD --> ADD
    ADD --> HALIGN["정합 공간 출력 H_hat_aligned [B, 2, 576, 1]"]
    HALIGN --> INV["Stage A 후처리: 저장된 p_576* 역위상 복원<br/>H_hat_norm = H_hat_aligned * p_576* [B, 2, 576, 1]"]
    SA2 -.->|"p_576* 재사용"| INV
    INV --> OUT["최종 평가 복원: H_hat_576 = s * (Re + j Im)<br/>(학습 시 F.mse_loss(H_hat_norm, y_norm))"]
```

```text
[비순환 DAG 및 텐서 차원 추적 요약 (Batch B)]
0. 비순환 DAG    : h_tilde_LS -> sigma_n_pre^2 -> alpha_conf -> (omega_f_hat, dphi_t_hat) -> p_576 -> h_tilde_a -> sigma_n^2 -> z_SP[0..2]
1. 원시 관측     : rx_grid[k, l] at P_144 -> h_tilde_LS in C^{B x 144}, scale s in R^{B x 1}
2. 선행 게이트   : d_123_raw (24 SC) -> sigma_n_pre^2 -> alpha_conf -> p_576 in C^{B x 576} (저장) -> h_tilde_a in C^{B x 144}
3. Stage A 출력  : x_sp in R^{B x 5 x 576 x 1},  z_tilde_sp in R^{B x 4}
4. Stem          : [B, 5, 576, 1] -> [B, 48, 60] -> [B, 48, d]   (Base d=40)
5. Spatial Mix   : Scatter [B, 48, d] -> [B, d, 20, 3] -> dwconv_tf -> GELU*mask -> dwconv_dil -> Gather [B, 48, d]
6. Channel Mix   : [B, 48, d] -> SE([B, d]) -> FiLM(gamma, beta) -> MLP(d -> 2d -> d) -> [B, 48, d]
7. Head & Skip   : [B, 48, d] -> [B, 48, 24] -> [B, 2, 576, 1] + x_sp[:, 0:2] -> H_hat_aligned
8. 역위상 복원   : H_hat_norm = H_hat_aligned * p_576* -> [B, 2, 576, 1]  (역정규화 * s -> H_hat_576 in C^{B x 576})
```

---

## 4. Stage A: 3GPP-Aware Blind 신호처리 전처리 설계 (144 RE 전용)

Stage A의 모든 연산은 결정론적이며, Oracle 정보나 비-DM-RS 파일럿 없이 오직 144개 PBCH DM-RS RE($\mathcal{P}_{144}(N_{\text{ID}}^{\text{cell}})$)만으로 동작하며 임의의 수신 이득(RX gain) 스케일링 $g > 0$에 대해 엄격히 불변(scale-invariant)입니다.

### Step 1. Comb-4 LS 추출 및 `rms_only` 정규화

주어진 `pci`와 `ssb_index`에 대해 `src/standard/sequences.py`의 `pbch_dmrs_indices(pci)`와 `pbch_dmrs_sequence(pci, ssb_index)`를 사용하여 144개 파일럿의 LS 추정치 및 `rms_only` 스케일 $s$를 계산합니다($\epsilon = 10^{-8}$):

$$\hat{h}_{\text{LS}}(k, l) = \frac{Y[k, l]}{X_{\text{DMRS}}(k, l)}, \qquad (k, l) \in \mathcal{P}_{144}(N_{\text{ID}}^{\text{cell}})$$

$$s = \max\!\left(\sqrt{\frac{1}{144}\sum_{(k,l)\in\mathcal{P}_{144}} |\hat{h}_{\text{LS}}(k, l)|^2},\; \epsilon\right), \qquad \tilde{h}_{\text{LS}}(k, l) = \frac{\hat{h}_{\text{LS}}(k, l)}{s}.$$

### Step 2. Blind 주파수/시간 위상 기울기 추정, 신뢰도 게이팅 및 정합

기존 `src/features/preprocessing.py:_estimate_blind_phase_params`의 위상차 상관 구조를 144-RE 물리 한계에 맞춰 정밀화합니다.

1. **주파수 위상 기울기 원시 추정 ($\hat{\omega}_{f,\text{raw}}$)**:
   동일 심볼 내에서 $l=2$ 중앙 갭(`48..191`)을 **절대 가로지르지 않고**, 연속된 Comb-4 인접 파일럿 쌍 $\mathcal{E}_f$ ($l=1$: 59쌍, $l=2_{\text{lo}}$: 11쌍, $l=2_{\text{hi}}$: 11쌍, $l=3$: 59쌍, 총 **140쌍**)에 대해 켤레곱 합을 계산합니다:
   $$r_f = \sum_{(k, k+4, l) \in \mathcal{E}_f} \tilde{h}_{\text{LS}}(k+4, l)\,\tilde{h}_{\text{LS}}^*(k, l), \qquad \hat{\omega}_{f,\text{raw}} = \begin{cases} \frac{1}{4}\operatorname{angle}(r_f), & |r_f| > \epsilon, \\ 0, & \text{otherwise.} \end{cases}$$
   정상 동작 범위($|\text{STO}| \le 8\text{ samples}$, 평균 초과지연 $\le 0.4\,\mu\text{s}$)에서 $|4\hat{\omega}_f| \lesssim 0.5\text{ rad} \ll \pi$이므로 위상 wrap-around가 발생하지 않습니다.

2. **심볼 간 위상 기울기 원시 추정 ($\widehat{\Delta\phi}_{t,\text{raw}}$)**:
   $l=1$과 $l=3$이 공유하는 전체 60개 부반송파 $\mathcal{K}_1 = \{4m+v\}_{m=0}^{59}$에 대해 2-심볼 간격을 직접 상관합니다:
   $$r_{t,13} = \sum_{k \in \mathcal{K}_1} \tilde{h}_{\text{LS}}(k, 3)\,\tilde{h}_{\text{LS}}^*(k, 1), \qquad \widehat{\Delta\phi}_{t,\text{raw}} = \begin{cases} \frac{1}{2}\operatorname{angle}(r_{t,13}), & |r_{t,13}| > \epsilon, \\ 0, & \text{otherwise.} \end{cases}$$
   $|\text{CFO}| \le 525\text{ Hz}$에서 $|2\widehat{\Delta\phi}_t| \approx 0.235\text{ rad} \ll \pi$로 $\pm 7\text{ kHz}$까지 모호성 없이 추정됩니다.

3. **비순환 선행 잡음 분산($\hat{\sigma}_{n,\text{pre}}^2$), Blind-SNR 신뢰도 게이팅($\alpha_{\text{conf}}$) 및 물리 한계 클램핑 (저SNR 보호)**:
   $-15\text{ dB}$ 같은 극저 SNR에서는 잡음이 위상 상관을 지배합니다. 만약 무제한 $|\hat{\omega}_{f,\text{raw}}| \approx \pi/4$ ($\approx 128\text{ samples}$ 이동)로 역회전하면 채널 탭이 60-pt DFT 창 $[-12, 12]$ 밖으로 밀려나 손실되고, 잡음에 오염된 $\widehat{\Delta\phi}_{t,\text{raw}}$는 $l=2$ 갭 브리지 $\frac{1}{2}(z_1 + z_3)$를 역위상 상쇄시킬 수 있습니다.
   게이팅 단계에서 $\tilde{h}_a$에 의존하는 $\hat{\sigma}_n^2$를 역참조하는 **순환 의존성($\alpha_{\text{conf}} \leftrightarrow \hat{\sigma}_n^2 \leftrightarrow \tilde{h}_a$)을 원천 차단**하기 위해, 정합 전 원시 $\tilde{h}_{\text{LS}}$의 $l=2$ 외곽 24개 부반송파($k \in \mathcal{K}_2$)에서 선형 CFO/도플러 드리프트가 자연 상쇄되는 직교 시간차분량으로 정합 전(alignment-free) 선행 잡음 분산 $\hat{\sigma}_{n,\text{pre}}^2$을 먼저 산출합니다:
   $$d_{123,\text{raw}}(k) = \tilde{h}_{\text{LS}}(k, 2) - \frac{1}{2}\big(\tilde{h}_{\text{LS}}(k, 1) + \tilde{h}_{\text{LS}}(k, 3)\big), \qquad \hat{\sigma}_{n,\text{pre}}^2 = \max\!\left(\frac{1}{24}\sum_{k \in \mathcal{K}_2} \frac{|d_{123,\text{raw}}(k)|^2}{1.5},\; \epsilon\right).$$
   이로써 Stage A의 실행 순서는 엄격한 비순환 방향 그래프(DAG)를 형성합니다:
   $$\tilde{h}_{\text{LS}} \to \hat{\sigma}_{n,\text{pre}}^2 \to \alpha_{\text{conf}} \to (\hat{\omega}_f, \widehat{\Delta\phi}_t) \to p_{576} \to \tilde{h}_a \to \hat{\sigma}_n^2 \to z_{\text{SP}}[0..2].$$
   선행 잡음 분산 $\hat{\sigma}_{n,\text{pre}}^2$로부터 신뢰도 가중치 $\alpha_{\text{conf}}$를 계산합니다:
   $$\alpha_{\text{conf}} = \begin{cases} 0, & \hat{\sigma}_{n,\text{pre}}^2 \ge \tau_{\text{low}}, \\ \operatorname{clip}\!\left(\dfrac{\max(1 - \hat{\sigma}_{n,\text{pre}}^2,\; 0)}{\tau_{\text{gate}}},\; 0.0,\; 1.0\right), & \text{otherwise}, \end{cases}$$
   여기서 $\tau_{\text{low}} = 0.90$ ($\text{SNR}_{\text{est}} \lesssim -9.5\text{ dB}$에서 위상 보정 완전 비활성화), $\tau_{\text{gate}} = 0.25$ ($\text{SNR}_{\text{est}} \approx -4.8\text{ dB}$에서 게이트 완전 개방)이며, 3GPP 물리 상한 $\omega_{f,\max} = 0.15\text{ rad/SC}$ ($|\text{STO}| \le 8\text{ samples}$ + CDL-C/D 군지연 포괄) 및 $\Delta\phi_{t,\max} = 0.25\text{ rad/sym}$ ($|\text{CFO}| \le 525\text{ Hz}$ + $f_d \le 486.4\text{ Hz}$ 포괄)로 클램핑합니다:
   $$\hat{\omega}_f = \alpha_{\text{conf}}\cdot\operatorname{clip}(\hat{\omega}_{f,\text{raw}},\; -\omega_{f,\max},\; +\omega_{f,\max}), \qquad \widehat{\Delta\phi}_t = \alpha_{\text{conf}}\cdot\operatorname{clip}(\widehat{\Delta\phi}_{t,\text{raw}},\; -\Delta\phi_{t,\max},\; +\Delta\phi_{t,\max}).$$

4. **위상 테이블 $p_{576}$ 생성·재사용 및 역회전 정합**:
   복소 순환 곱셈으로 $p_f[k] = e^{-j\hat{\omega}_f k}$ ($k=0..239$), $p_t[l] = e^{-j\widehat{\Delta\phi}_t l}$ ($l\in\{1,2,3\}$)를 생성한 뒤 정규 576-RE 위상 테이블 $p_{576}[k, l] = p_f[k]\,p_t[l]$를 저장합니다. 이 테이블은 입력 역회전과 Stage B 출력 역위상 복원($p_{576}^*$) 양쪽에 재사용됩니다:
   $$\tilde{h}_a(k, l) = \tilde{h}_{\text{LS}}(k, l)\,p_{576}[k, l], \qquad (k, l) \in \mathcal{P}_{144}.$$

### Step 3. 갭-인식 Comb-4 균형 양측 DFT 초기 추정기 ($H_{\text{DFT}, 576}$)

`src/baselines/dft.py`의 2-sided CP-window 규칙(비정합 기준선 `DEFAULT_SSB_CP_TAPS=17`, `DEFAULT_EXTRA_TAPS=4`의 총 25탭 예산)을 기반으로 하되, Step 2의 $\hat{\omega}_f$ 정합 물리 특성에 맞춰 **균형 대칭 25-탭 지연 창 `(L_pos = 13, L_neg = 12)`**을 Comb-4 파일럿 벡터 위에서 직접 적용합니다.

- **균형 창 `(L_pos = 13, L_neg = 12)` 채택 근거**: 비정합(`unaligned`) 기준선에서는 채널 탭이 주로 양의 지연($\tau \ge 0$)에 분포해 `(21, 4)` 비대칭 창이 적합하나, Step 2에서 $\hat{\omega}_f$로 에너지 무게중심을 $\tau = 0$ 근방으로 역회전 정합하면 특히 강한 초기/LOS 경로가 지배적인 `CDL-D`나 장지연 분산 채널에서 선도(early/LOS) 다중경로 탭이 음의 지연 인덱스 $n < -4$로 이동하게 됩니다. 기존 비대칭 `(21, 4)` 창은 $n \in \{-12, \dots, -5\}$ 구간의 유효 탭을 절단(clipping)하는 반면, 동일한 25-탭 예산($13 + 12 = 25$, 연산량 `450` FLOPs 동일)을 **대칭 구간 $n_{\text{signed}} \in \{-12, \dots, +12\}$ ($[-1.67\,\mu\text{s}, +1.67\,\mu\text{s}]$, 전체 폭 $3.33\,\mu\text{s}$)**로 재배치하면 정합 후 선도/LOS 탭 절단을 방지하고 `CDL-C`/`CDL-D` 모두에서 무왜곡 에너지를 보존합니다.

1. 심볼별 길이-60 Comb-4 벡터 $z_l[m]$ 구성 ($m = 0..59$, $k = 4m + v$):
   - $z_1[m] = \tilde{h}_a(4m+v, 1)$, $z_3[m] = \tilde{h}_a(4m+v, 3)$ (60개 전체 관측).
   - $z_2[m] = \tilde{h}_a(4m+v, 2)$ ($m \in \{0..11\} \cup \{48..59\}$ 외곽 24개), 중앙 SSS/보호 갭 36개 인덱스($m \in \{12..47\}$)는 오직 시간 브리지로만 채웁니다:
     $$z_2[m] = \frac{1}{2}\big(z_1[m] + z_3[m]\big), \qquad m \in \{12, \dots, 47\}.$$
     (SSS/PSS 미사용 원칙을 완벽히 준수하며, 144-SC 결손 갭에서의 급격한 0-패딩 sinc 링잉을 억제합니다.)
2. 각 심볼 $l \in \{1, 2, 3\}$에 대해 60-pt IDFT $g_l[n] = \text{IFFT}_{60}(z_l)$를 계산하고, 균형 양측 지연 창 $\mathcal{W} = \{0, \dots, 12\} \cup \{48, \dots, 59\}$ ($L_{\text{pos}}=13$, $L_{\text{neg}}=12$)만 보존합니다.
3. 보존된 25개 부호 있는 탭 $n_{\text{signed}} \in \{-12, \dots, +12\}$을 길이-240 버퍼로 사상할 때, Comb-4 그리드 시작 오프셋 $v = N_{\text{ID}}^{\text{cell}} \bmod 4$로 인한 선형 위상 편이를 정확히 보상합니다:
   $$g_{240}[n_{\text{signed}} \bmod 240] = g_l[n_{\text{signed}} \bmod 60] \cdot \exp\!\left(+j\frac{2\pi\, v\, n_{\text{signed}}}{240}\right)$$
   (수학적 근거: $z_l[m] = H_l[4m+v] = \sum_n g_{240}[n] e^{-j 2\pi (4m+v) n / 240} = \sum_n \big(g_{240}[n] e^{-j 2\pi v n / 240}\big) e^{-j 2\pi m n / 60}$이므로 $g_l[n \bmod 60] = g_{240}[n] e^{-j 2\pi v n / 240}$이며, 역으로 $e^{+j 2\pi v n_{\text{signed}} / 240}$를 곱하면 $v$-shift에 무관하게 정확한 240-SC 주파수 응답이 복원됩니다.)
4. 240-pt FFT $H_{\text{DFT}}[:, l] = \text{FFT}_{240}(g_{240})$ 수행 후 정규 576 PBCH+DM-RS 위치만 추출하여 $H_{\text{DFT}, 576} \in \mathbb{C}^{576}$을 얻습니다.

### Step 4. 5채널 입력 텐서 $X_{\text{SP}}$ 및 4차원 Blind SP 조건 벡터 $z_{\text{SP}}$

1. **5채널 576-RE 입력 텐서 $X_{\text{SP}} \in \mathbb{R}^{B \times 5 \times 576 \times 1}$**:
   - **Ch 0–1**: $\text{Re}(H_{\text{DFT}, 576}),\; \text{Im}(H_{\text{DFT}, 576})$ — 위상 정합·지연 창 필터링된 초기 채널 추정치.
   - **Ch 2–3**: 파일럿 관측 잔차 $\text{Re}(\tilde{h}_a - H_{\text{DFT}}),\; \text{Im}(\tilde{h}_a - H_{\text{DFT}})$ (144 DM-RS RE에만 값 존재, 432 PBCH 데이터 RE는 `0.0`) — DFT 창 밖 다중경로 성분 및 원시 파일럿 SNR 수준을 Stage B에 보존해 LMMSE형 적응 수축을 가능하게 함.
   - **Ch 4**: 이진 DM-RS 마스크 $M_{\text{DMRS}} \in \{0, 1\}^{576}$ — 144 DM-RS RE에 `1.0`, 432 데이터 RE에 `0.0` ($v$-shift 위치 및 $l=2$ 외곽 대역 경계를 암묵적으로 부호화).

2. **직교 시간차분 통계 기반 4차원 Blind SP 벡터 $z_{\text{SP}} \in \mathbb{R}^{B \times 4}$**:
   `src/baselines/ls.py:estimate_noise_variance_blind`의 직교 시간차분 원리를 정합 영역 $\tilde{h}_a$에 적용하여 84개 부반송파 기반 정밀 잡음 분산을 산출합니다:
   - $d_{13}(k) = \tilde{h}_a(k, 3) - \tilde{h}_a(k, 1)$ (60 SC, $\text{Var}(w_3 - w_1) = 2\sigma_n^2$).
   - $d_{123}(k) = \tilde{h}_a(k, 2) - \frac{1}{2}(\tilde{h}_a(k, 1) + \tilde{h}_a(k, 3))$ (24 외곽 SC, 선형 시간 변화/잔류 CFO 상쇄, $\text{Var} = 1.5\sigma_n^2$).
   - **Blind 정규화 잡음 분산**:
     $$\hat{\sigma}_n^2 = \max\!\left(\operatorname{mean}\!\left(\left[\frac{|d_{13}|^2}{2},\; \frac{|d_{123}|^2}{1.5}\right]\right),\; \epsilon\right)$$
   - **$\Delta k = 32$ ($960\text{ kHz}$, Comb-4 그리드 상 $m \to m+8$) 주파수 상관 및 쌍 에너지 ($E_{\text{pair}, 32}$)**:
     $l=2$ 중앙 갭(`48..191`)을 횡단하지 않는 전체 $52 + 52 + 4 + 4 = 112$개 비횡단 파일럿 쌍 $\mathcal{E}_{f, 32}$ ($l=1$: $m=0..51$, $l=3$: $m=0..51$, $l=2_{\text{lo}}$: $m=0..3$, $l=2_{\text{hi}}$: $m=48..51$)에 대해 다음을 계산합니다:
     $$r_{f,32} = \sum_{(k, k+32, l) \in \mathcal{E}_{f,32}} \tilde{h}_{\text{LS}}(k+32, l)\,\tilde{h}_{\text{LS}}^*(k, l), \qquad E_{\text{pair},32} = \frac{1}{2}\sum_{(k, k+32, l) \in \mathcal{E}_{f,32}} \Big(|\tilde{h}_{\text{LS}}(k+32, l)|^2 + |\tilde{h}_{\text{LS}}(k, l)|^2\Big)$$
     (코시-슈바르츠 부등식에 의해 항상 $|r_{f,32}| \le E_{\text{pair},32}$ 성립. 기존 $\Delta k = 4$ / $120\text{ kHz}$ 상관은 Step 2에서 위상 래핑 없이 $\hat{\omega}_f$를 추정하기 위해 유지하지만, 지연 확산($50\text{–}400\text{ ns}$) 프록시로 직접 쓰면 $1 - |\rho(120\text{ kHz})| \approx 0.01\text{–}0.05$에 불과해 $\text{SNR} \ge 0\text{ dB}$ 샘플의 **61.7%가 `0.0`으로 퇴화(collapse)**하는 문제가 확인되었습니다. 반면 $\Delta k = 32$ ($960\text{ kHz}$) 간격은 $1 - |\rho(960\text{ kHz})|$가 충분한 동적 범위를 확보하여 고SNR·전 지연확산 구간에서 DS 상관성을 회복합니다.)
   - **4차원 Blind SP 특징**:
     - $z_{\text{SP}}[0]$ (**Blind Log-SNR Proxy**): $\operatorname{clip}\!\big(\log_{10}(\max(1 - \hat{\sigma}_n^2, \epsilon)/\hat{\sigma}_n^2),\; -2.5,\; +2.5\big)$ (정규화 전력 $E[|\tilde{h}_{\text{LS}}|^2] = 1 = P_{\text{sig}} + \sigma_{n,\text{norm}}^2$ 이용).
     - $z_{\text{SP}}[1]$ (**Bounded Non-Degenerate Blind Freq-Selectivity / DS Proxy**):
       $$\hat{\rho}_{f,32} = \operatorname{clip}\!\left(\frac{|r_{f,32}|}{\max\!\big(E_{\text{pair},32} - 112\hat{\sigma}_n^2,\; 0.05\,E_{\text{pair},32},\; \epsilon\big)},\; 0.0,\; 1.0\right), \qquad z_{\text{SP}}[1] = 1.0 - \hat{\rho}_{f,32} \in [0.0, 1.0].$$
       (`0.05 E_{pair,32}` 하한과 `[0, 1]` 클램핑을 통해 $\text{SNR} \le -10\text{ dB}$에서의 분모 부호 반전 및 수치 발산을 원천 차단합니다.)
     - $z_{\text{SP}}[2]$ (**Blind Orthogonal Doppler Proxy**): $\sqrt{\max\big(\frac{1}{2}\operatorname{mean}(|d_{13}|^2) - \frac{1}{1.5}\operatorname{mean}(|d_{123}|^2),\; 0\big)}$ (AWGN을 상쇄하면서 도플러 확산 $\propto f_d T_{\text{sym}}$을 포착).
     - $z_{\text{SP}}[3]$ (**Blind Delay/STO Slope Magnitude**): $|\hat{\omega}_f|$ (게이팅·클램핑된 주파수 기울기 크기; 대역 경계 Gibbs 누설 강도 전달).
   - **Train-Only Z-Score 표준화**: 학습 데이터셋(`Train = 16,000`)에서만 평균 $\mu_{\text{SP}} \in \mathbb{R}^4$ 및 표준편차 $\sigma_{\text{SP}} = \max(\text{std}, 10^{-6}) \in \mathbb{R}^4$를 산출하고 (`compute_train_zscore_stats` 규약 준수), Stage B에는 $\tilde{z}_{\text{SP}} = (z_{\text{SP}} - \mu_{\text{SP}}) / \sigma_{\text{SP}}$를 전달합니다. Validation/Test 평가 시에는 저장된 체크포인트(`best.pt` / `train_meta.json`)의 $(\mu_{\text{SP}}, \sigma_{\text{SP}})$를 그대로 사용하여 Data Leakage를 방지합니다.

### Step 5. Stage A 연산량(FLOPs) 정밀 산출표

`src/baselines/complexity.py`의 표준 산정 규약(복소 곱셈 = `6` FLOPs, 복소 덧셈 = `2` FLOPs, 길이-$N$ 복소 FFT/IFFT = `round(5 * N * log2(N))` FLOPs)에 따른 Stage A 전·후처리 전체 FLOPs는 다음과 같습니다.

| 연산 단계 | 세부 산출식 | FLOPs |
| :--- | :--- | ---: |
| 1. Pilot LS 추출 | `144 * 6` | 864 |
| 2. `rms_only` 스케일 및 정규화 | `3*144` (전력) + `146` (평균·역제곱근) + `2*144` (나눗셈) | 866 |
| 3. 비순환 선행 $\hat{\sigma}_{n,\text{pre}}^2$ 추정 | 원시 $l=2$ 외곽 24 RE 기반 `24 * (6 + 4) + 25` | 265 |
| 4. 위상 상관 & $\alpha_{\text{conf}}$ 게이팅 | `r_f` (`140*6 + 139*2 = 1,118`) + `r_t13` (`60*6 + 59*2 = 478`) + `angle`/클램프/게이트 (`40`) | 1,636 |
| 5. 위상 테이블 및 정합/역복원 | `p_f` 순환 (`239*6 + 1`) + `p_t` (`2*6 + 15`) + `p_576` (`576*6`) = `4,918` <br>+ 144-RE 정합 (`144*6 = 864`) + 576-RE 출력 역위상 복원 (`576*6 = 3,456`) | 9,238 |
| 6. $l=2$ 36-RE 시간 브리지 | `36 * 4` (`0.5 * (z1 + z3)`, 복소 RE당 실수 덧셈 2 + 곱셈 2) | 144 |
| 7. $3 \times 60$-pt IFFT | `3 * round(5 * 60 * log2(60)) = 3 * 1,772` | 5,316 |
| 8. $v$-shift 탭 위상 보상 | 3 심볼 × 25개 보존 탭($L_{\text{pos}}=13, L_{\text{neg}}=12$) × `6` | 450 |
| 9. $3 \times 240$-pt FFT | `3 * round(5 * 240 * log2(240)) = 3 * 9,488` | 28,464 |
| 10. 파일럿 관측 잔차 ($\tilde{h}_a - H_{\text{DFT}}$) | `144 * 2` | 288 |
| 11. Blind $z_{\text{SP}}$ 추출 & Z-score | 정합 후 `d_13`/`d_123` 잡음 분산 (`684`) + `r_{f,32}` (`112*6 + 111*2 = 894`) <br>+ `E_{pair,32}` (`112 + 111 + 1 = 224`) + 4차원 요약·클립·Z-score (`42`) | 1,844 |
| **Stage A 합계** | **전처리 + 출력 역위상 복원 전체** | **`49,375` (`0.0494 MFLOPs`)** |

---

## 5. Stage B: 초경량 신경망 정제 블록 (`ConvSepSSBNet`) 및 학습 설정

### 5.1 모델 인터페이스 및 레이어별 상세 구조

Stage B 모델 `ConvSepSSBNet`은 다음과 같은 시그니처를 가지며, 정합 공간에서의 채널 추정치 $\hat{H}_{\text{aligned}}$를 출력합니다:

```python
def forward(self, x_sp: torch.Tensor, z_sp: torch.Tensor) -> torch.Tensor:
    # x_sp: [B, 5, 576, 1], z_sp: [B, 4] (Train-standardized)
    # returns H_hat_aligned = x_sp[:, 0:2] + Delta_H_aligned  -> [B, 2, 576, 1]
```

> **핵심 구현 규약 (`src/eval/metrics.py:profile_model_complexity()` 호환성)**  
> `src/eval/metrics.py`의 `profile_model_complexity()`는 `nn.Conv2d`, `nn.ConvTranspose2d`, `nn.Linear`, `nn.MultiheadAttention`, `MultiHeadSelfAttention`에만 forward hook을 등록하며 **`nn.Conv1d`는 후킹하지 않습니다.** 따라서 모든 공간/주파수 합성곱은 반드시 `nn.Conv2d(..., bias=True)`(예: `kernel_size=(5, 3)` 또는 `(5, 1)`)로 구현하여 `profile_model_complexity(model, input_shape=(1, 5, 576, 1), forward_kwargs={"z_sp": torch.zeros(1, 4)})`가 Stage B의 모든 MAC/FLOPs를 100% 누락 없이 측정하도록 보장합니다.

1. **RB Patch Stem (`patch_size=(12, 1)`, $S = 48$ 활성 PBCH RB 토큰)**:
   - 정규 576-RE 입력 `[B, 5, 576, 1]`을 12-SC(1 RB) 단위로 비겹침 패치화하여 `[B, 48, 60]`을 얻습니다(각 RB 토큰은 정확히 3개의 Comb-4 주기를 포함).
   - `input_proj`: `nn.Linear(60, d)` ($d=40$ Base, $d=32$ Tiny, $d=48$ Plus) + 학습 가능한 위치 임베딩 `pos_embed` $\in \mathbb{R}^{1 \times 48 \times d}$.

2. **Blind SP-FiLM 변조기 (`sp_mlp`)**:
   - `sp_mlp`: `nn.Linear(4, 16) -> GELU -> nn.Linear(16, 2 * d * L)`가 $\tilde{z}_{\text{SP}} \in \mathbb{R}^{B \times 4}$로부터 각 블록 $\ell \in \{0, \dots, L-1\}$의 채널별 스케일/시프트 $(\gamma_\ell, \beta_\ell) \in \mathbb{R}^{B \times 1 \times d}$를 생성합니다.

3. **`L = 2` `ConvSepSSBBlock` (분리형 2D 격자 공간 혼합 + SE-FiLM 채널 혼합)**:
   - **Active-48 $\leftrightarrow$ 2D $(20, 3)$ RB-격자 Scatter/Gather**:
     - `norm1(x)`(`LayerNorm(d)`) 출력 `[B, 48, d]`를 2D RB 격자 $G \in \mathbb{R}^{B \times d \times 20 \times 3}$에 매핑합니다:
       - $l=1$: 토큰 `0..19` $\to G[:, :, 0:20, 0]$
       - $l=2_{\text{lo}}$: 토큰 `20..23` $\to G[:, :, 0:4, 1]$
       - $l=2_{\text{hi}}$: 토큰 `24..27` $\to G[:, :, 16:20, 1]$
       - $l=3$: 토큰 `28..47` $\to G[:, :, 0:20, 2]$
     - 중앙 SSS/보호 대역 12 RB (`[4:16, 1]`)는 고정 이진 버퍼 `gap_mask` $\in \{0, 1\}^{1 \times 1 \times 20 \times 3}$ (`[4:16, 1]`은 `0`, 나머지 48 활성 RB는 `1`)로 명시적으로 영마스킹됩니다.
   - **Sub-block 1 (국소 2D 시-주파수 + 갭 재마스킹 + 팽창 주파수 Depthwise 혼합)**:
     - `dwconv_tf`: `nn.Conv2d(d, d, kernel_size=(5, 3), padding=(2, 1), groups=d, bias=True)` — 국소 5-RB 주파수 평활성과 3-심볼($l \in \{1,2,3\}$) 간 도플러 상관을 포착하며, 대역·갭 경계의 zero-padding으로 경계 효과를 감지합니다.
     - **비선형 활성화 및 중간 갭 재마스킹**:
       $$G \leftarrow \operatorname{GELU}\big(\texttt{dwconv\_tf}(G)\big) \odot \texttt{gap\_mask}$$
       `GELU`를 두 depthwise conv 사이에 두어 선형 결합으로 축퇴(collapse)되는 것을 막고, `gap_mask`를 재적용하여 `dwconv_tf`의 편향(bias) 및 $5\times 3$ 커널 겹침으로 `[4:16, 1]` 갭 영역에 스며든 값을 `dwconv_dil` 진입 전에 정확히 0으로 차단합니다. *(단, `Ablation A3`의 `bridge_gap` 모드에서는 `dwconv_tf` 직전 `[4:16, 1]`을 `0.5 * (G[:, :, 4:16, 0] + G[:, :, 4:16, 2])`로 초기화하고 `dwconv_dil`까지 마스킹 없이 통과시킨 뒤 최종 48-토큰 Gather에서 폐기하여 저SNR/고도플러 트레이드오프를 정량 비교합니다.)*
     - `dwconv_dil`: `nn.Conv2d(d, d, kernel_size=(5, 1), dilation=(3, 1), padding=(6, 0), groups=d, bias=True)` — 단일 층에서 $1 + (5-1)\times 3 = 13\text{ RB}$ 범위를 포괄하며, 2층 적층 시 20-RB 전 대역(240 SC)에 걸친 수용야를 확보해 대역 경계 Gibbs 누설을 억제합니다.
     - 48개 활성 RB 토큰만 `[B, 48, d]`로 Gather한 뒤 Residual Skip을 더합니다 (12개 갭 RB에 대해서는 이후 채널 MLP 연산량 0).
   - **Sub-block 2 (Squeeze-and-Excitation + Blind SP-FiLM + Inverted-Bottleneck Channel-MLP)**:
     - `u = norm2(x)` (`LayerNorm(d)`)
     - `se`: 48개 활성 토큰 전역 평균 풀링(`mean(dim=1)`) $\to$ `Linear(d, d//4) -> GELU -> Linear(d//4, d) -> Sigmoid`로 채널 중요도 재보정 ($u \leftarrow u \odot \sigma(\text{SE}(\bar{u}))$).
     - `FiLM`: $u \leftarrow u \odot (1 + \gamma_\ell) + \beta_\ell$.
     - `channel_mlp`: `Linear(d, 2*d) -> GELU -> Linear(2*d, d)` (`mlp_ratio = 2.0`), Residual Skip 가산.

4. **Head 및 정합 잔차 출력**:
   - `pre_head_norm`: `LayerNorm(d)` $\to$ `output_proj`: `nn.Linear(d, 24)` $\to$ Unpatchify $\Delta H_{\text{aligned}} \in \mathbb{R}^{B \times 2 \times 576 \times 1}$.
   - Residual 출력: $\hat{H}_{\text{aligned}} = x_{\text{sp}}[:, 0:2] + \Delta H_{\text{aligned}}$.

### 5.2 역위상 복원, 손실 함수 및 학습 하이퍼파라미터 규격

- **Stage A 역위상 복원 및 손실 함수 등가성**:
  저장된 위상 테이블의 켤레 $p_{576}^* = \exp(+j(\hat{\omega}_f k + \widehat{\Delta\phi}_t l))$를 적용하여 `rms_only` 정규화 좌표계의 최종 예측 $\hat{H}_{\text{norm}} \in \mathbb{R}^{B \times 2 \times 576 \times 1}$를 얻습니다. 여기서 $|p_{576}[k, l]| = 1$인 유니터리 회전이므로 정합 공간에서의 MSE와 역위상 복원 후 MSE는 수학적으로 완전히 동일합니다:
  $$\big\| \hat{H}_{\text{norm}} - y_{\text{norm}} \big\|_2^2 = \big\| p_{576}^* \odot (\hat{H}_{\text{aligned}} - y_{\text{aligned}}) \big\|_2^2 = \big\| \hat{H}_{\text{aligned}} - y_{\text{aligned}} \big\|_2^2.$$
  따라서 학습 손실은 `run_11_3gpp_3p5g_144re`와 완전히 동일한 `F.mse_loss(h_hat_norm, y_norm)` (576-RE Real/Imag MSE)를 사용합니다.
- **학습 하이퍼파라미터 (`configs/benchmark_3gpp_3p5g_144re.json` 동일)**:
  - Optimizer: `AdamW(lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-4)`
  - Scheduler: 10-epoch `LinearLR(start_factor=0.01, end_factor=1.0, total_iters=10)` + 290-epoch `CosineAnnealingLR(T_max=290, eta_min=1e-6)` (총 `300` epochs)
  - Gradient clipping: `clip_grad_norm_(model.parameters(), 1.0)`
  - Batch size: `256`, `seed = 42`, Best checkpoint 기준: `val_mean_nmse_576_db`.

### 5.3 왜 `SP-SepMixer`가 576-RE 추정에 적합하고 초경량인가? (수학적·신호처리 근거)

1. **위상 정합에 의한 표현 자유도 축소**: 잔류 STO($\pm 8\text{ samples}$)와 CFO($\pm 525\text{ Hz}$)의 1차 선형 위상 기울기를 Stage A에서 명시적으로 제거하므로, 채널 에너지가 지연 도메인 원점 근방 $[-12, +12]$ 대칭 탭에 집중됩니다. 신경망이 모든 가능한 $(\text{STO}, \text{CFO})$ 조합에 대한 위상 회전 기저를 암기할 필요가 없어 채널 폭을 $64 \to 40$으로 줄일 수 있습니다.
2. **Comb-4 직접 DFT 창에 의한 직교 잡음 억제**: 1D 선형 보간 대신 60-pt Comb-4 IFFT $\to$ 25-탭 창 $\to$ 240-pt FFT를 수행함으로써 대역 내 직교 잡음 전력의 상당 부분($\approx 1 - 25/60 = 58.3\%$ 이상)을 학습 가능한 파라미터 0개로 선형 투영 제거합니다.
3. **Dense Token-MLP($O(S^2)$)의 Separable 2D Conv($O(k_f k_t)$) 치환**: `MLP-Mixer`의 `Token-MLP`는 48개 토큰 간 모든 쌍을 밀집 연결(`48 -> 128 -> 48`, `12,464` params)하지만, 무선 채널의 시-주파수 상관은 국소적 다중경로-도플러 구조와 대역 전체 Gibbs 누설로 지배됩니다. 이를 `(5, 3)` 국소 2D depthwise conv + `(5, 1)` `dilation=(3, 1)` 팽창 depthwise conv로 분해하면 `880` params/layer(`1,760` params 전체)만으로 20-RB 전 대역 수용야를 달성해 토큰 혼합 파라미터를 **85.9% 절감**합니다.
4. **Blind SP-FiLM + 채널 축 2× 축소**: `Channel-MLP` 확장 비율을 `4×`에서 `2×`로 줄이고 $d=40$으로 축소하여 파라미터를 `33,088` $\to$ `13,040`으로 **60.6% 절감**하는 대신, `z_sp` 기반 FiLM(`2,800` params, `5,248` FLOPs)과 SE(`1,700` params, `3,200` FLOPs)가 추정 SNR·주파수 선택성·도플러 수준에 따라 각 채널의 수축 강도를 동적으로 조절해 Oracle `CE-ViT (Token)`의 조건부 적응력을 Blind 범위 내에서 모사합니다.

---

## 6. 레이어별 파라미터 수 및 연산량(FLOPs/MFLOPs) 정밀 검증표

모든 NN MACs는 `src/eval/metrics.py:profile_model_complexity()`의 `nn.Conv2d` 및 `nn.Linear` 훅 수식($\text{FLOPs} = 2 \times \text{MACs}$, `bias=True`, 배치 크기 $B=1$)과 100% 일치하도록 산출하였습니다.

### 6.1 주력 모델 `SP-SepMixer-Base` (`d = 40, d_se = 10, L = 2, mlp_ratio = 2.0, bias = True`)

| 구분 | 모듈 / 레이어 | 입출력 텐서 형상 (`B=1`) | 파라미터 수 산출식 | Params | NN MACs 산출식 | NN MACs | FLOPs (`2×MAC` / DSP) |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: |
| **Stage A** | Blind LS + RMS + $\hat{\sigma}_{n,\text{pre}}^2$ + $(\hat{\omega}_f,\widehat{\Delta\phi}_t)$ + 60/240 DFT + $z_{\text{SP}}$ + 역회전 | `[1, 144] -> [1, 5, 576, 1]` | 비학습 결정론적 DSP | 0 | — | — | **49,375** |
| **Stem** | `input_proj`: `Linear(60, 40)` | `[1, 48, 60] -> [1, 48, 40]` | `60*40 + 40` | 2,440 | `48 * 60 * 40` | 115,200 | 230,400 |
| **Stem** | `pos_embed` | `[1, 48, 40]` | `1 * 48 * 40` | 1,920 | `0` | 0 | 0 |
| **SP-FiLM** | `sp_mlp` fc1: `Linear(4, 16)` | `[1, 4] -> [1, 16]` | `4*16 + 16` | 80 | `4 * 16` | 64 | 128 |
| **SP-FiLM** | `sp_mlp` fc2: `Linear(16, 160)` | `[1, 16] -> [1, 160]` | `16*160 + 160` | 2,720 | `16 * 160` | 2,560 | 5,120 |
| **Block ×2** | `norm1`, `norm2`: `LayerNorm(40)` ×4 | `[1, 48, 40]` | `4 * (40 + 40)` | 320 | `0` (표준 훅 미계상) | 0 | 0 |
| **Block ×2** | `dwconv_tf`: `Conv2d(40,40,k=(5,3),g=40)` ×2 | `[1, 40, 20, 3]` | `2 * 40 * (5*3 + 1)` | 1,280 | `2 * 40 * 20 * 3 * (5*3)` | 72,000 | 144,000 |
| **Block ×2** | `dwconv_dil`: `Conv2d(40,40,k=(5,1),d=(3,1),g=40)` ×2 | `[1, 40, 20, 3]` | `2 * 40 * (5*1 + 1)` | 480 | `2 * 40 * 20 * 3 * (5*1)` | 24,000 | 48,000 |
| **Block ×2** | `se`: `Linear(40,10)->Linear(10,40)` ×2 | `[1, 40]` | `2 * ((40*10+10)+(10*40+40))` | 1,700 | `2 * (40*10 + 10*40)` | 1,600 | 3,200 |
| **Block ×2** | `channel_mlp`: `Linear(40,80)->Linear(80,40)` ×2 | `[1, 48, 40]` | `2 * ((40*80+80)+(80*40+40))` | 13,040 | `2 * 48 * (40*80 + 80*40)` | 614,400 | 1,228,800 |
| **Head** | `pre_head_norm`: `LayerNorm(40)` | `[1, 48, 40]` | `40 + 40` | 80 | `0` | 0 | 0 |
| **Head** | `output_proj`: `Linear(40, 24)` | `[1, 48, 40] -> [1, 2, 576, 1]` | `40*24 + 24` | 984 | `48 * 40 * 24` | 46,080 | 92,160 |
| **Stage B 합계** | **신경망 (`ConvSepSSBNet`) 단독** | `[1, 5, 576, 1] -> [1, 2, 576, 1]` | — | **25,044** | — | **875,904** | **1,751,808** |
| **End-to-End** | **Stage A (SP) + Stage B (NN)** | `144 RE -> 576 RE` | — | **25,044** | — | — | **1,801,183 (`1.8012 MFLOPs`)** |

### 6.2 용량 변형 모델 비교표 (`Tiny`, `Base`, `Plus`, 모두 `L = 2, bias = True`)

| 구성 요소 / 지표 | `Tiny (d=32, d_se=8)` | `Base (d=40, d_se=10)` *(주력)* | `Plus (d=48, d_se=12)` |
| :--- | ---: | ---: | ---: |
| Stem (`input_proj` + `pos_embed`) Params / MACs | 3,488 / 92,160 | 4,360 / 115,200 | 5,232 / 138,240 |
| SP-FiLM (`sp_mlp`) Params / MACs | 2,256 / 2,112 | 2,800 / 2,624 | 3,344 / 3,136 |
| `LayerNorm` (×5) Params | 320 | 400 | 480 |
| `dwconv_tf` + `dwconv_dil` (×2) Params / MACs | 1,408 / 76,800 | 1,760 / 96,000 | 2,112 / 115,200 |
| `se` (×2) Params / MACs | 1,104 / 1,024 | 1,700 / 1,600 | 2,424 / 2,304 |
| `channel_mlp` (×2) Params / MACs | 8,384 / 393,216 | 13,040 / 614,400 | 18,720 / 884,736 |
| Head (`output_proj`) Params / MACs | 792 / 36,864 | 984 / 46,080 | 1,176 / 55,296 |
| **총 파라미터 수 (`Params`)** | **17,752** (`-63.8%`) | **25,044** (`-49.0%`) | **33,488** (`-31.8%`) |
| **Stage B NN MACs / NN FLOPs** | 602,176 / 1,204,352 | 875,904 / 1,751,808 | 1,198,912 / 2,397,824 |
| **Stage A SP FLOPs** | 49,375 | 49,375 | 49,375 |
| **End-to-End 총 FLOPs (`Total MFLOPs`)** | **1,253,727 (`1.2537`)** (`-75.0%`) | **1,801,183 (`1.8012`)** (`-64.1%`) | **2,447,199 (`2.4472`)** (`-51.2%`) |

> 괄호 내 절감률은 기준 모델 `MLP-Mixer` (`49,096` params, `5,016,960` FLOPs = `5.0170 MFLOPs`) 대비 수치이며, 세 변형 모두 R3 경량화 상한을 31.8%~75.0% 여유로 충족합니다.

---

## 7. 참고 문헌 근거 및 원본 PDF 확인 요청 목록 (R4 & `AGENTS.md` 준수)

저장소 규칙(`AGENTS.md`) 및 요구사항(R4)에 따라 **Abstract만 보고 세부 수식·하이퍼파라미터를 추측하지 않기 위해**, 이미 로컬 PDF 또는 3GPP 표준으로 검증 완료된 **Group A**와, 선택적 확장으로 미확보 상태인 **Group B**를 엄격히 분리합니다. (`docs/PAPER_EXTRACTION_SP_SEPMIXER_KO.md`의 12편 본문 대조 결과 반영 완료.)

### 7.1 Group A — 로컬 검증 완료 PDF 및 3GPP 표준 / 고전 DSP 근거

| 번호 | 서지 정보 및 검증 출처 | 검증된 세부 절·수식·표·페이지 및 본 설계 적용 범위 |
| :---: | :--- | :--- |
| **A1** | **3GPP TS 38.211 / TS 38.213** (`src/standard/sequences.py`, `tests/test_standard_3gpp.py` 비트 단위 검증) | 240×4 SSB 자원 격자, Case C (`30 kHz`), Comb-4 PBCH DM-RS 배치 ($v = N_{\text{ID}}^{\text{cell}} \bmod 4$) 및 Gold 시퀀스. |
| **A2** | **J.-J. van de Beek, O. Edfors, M. Sandell, S. K. Wilson, and P. O. Börjesson**, *"On channel estimation in OFDM systems,"* Proc. IEEE 45th VTC, vol. 2, pp. 815–819, Jul. 1995 (DOI: 10.1109/VETEC.1995.504981). **[로컬 PDF: `docs/ML-CE/On_channel_estimation_in_OFDM_systems.pdf`]** | Stage A의 양측 지연 도메인 CP-창 DFT 필터링(`LS-K` 25탭 예산, Sec. III-B Eqs. (16)–(17) & Sec. IV-A; 비정합 기준선 `(21, 4)` 및 $\hat{\omega}_f$ 정합 후 균형 대칭 `(13, 12)` 창) 직접 근거. |
| **A3** | **L. Li, H. Chen, H.-H. Chang, and L. Liu**, *"Deep Residual Learning Meets OFDM Channel Estimation,"* IEEE Wireless Commun. Lett., vol. 9, no. 5, pp. 615–618, May 2020. **[로컬 PDF: `docs/ML-CE/Deep_Residual_Learning_Meets_OFDM_Channel_Estimation.pdf`]** | BatchNorm 배제 및 전역 잔차 연결 기반 채널 정제(`ReEsNet`) 설계 근거. |
| **A4** | **I. Tolstikhin et al.**, *"MLP-Mixer: An all-MLP Architecture for Vision,"* Advances in Neural Information Processing Systems (NeurIPS), 2021. **[로컬 PDF: `docs/ML-CE/NeurIPS-2021-mlp-mixer-an-all-mlp-architecture-for-vision-Paper.pdf`]** | 비교 기준선(`MLP-Mixer`) 및 Pre-LN 토큰/채널 분리 혼합 구조 참조. |
| **A5** | **F. Liu, J. Zhang, P. Jiang, C.-K. Wen, and S. Jin**, *"CE-ViT: A Robust Channel Estimator Based on Vision Transformer for OFDM Systems,"* Proc. IEEE GLOBECOM, pp. 4798–4803, Dec. 2023. **[로컬 PDF: `docs/ML-CE/CE-ViT_A_Robust_Channel_Estimator_Based_on_Vision_Transformer_for_OFDM_Systems.pdf`]** | 채널 상태 조건화(`CE-ViT` Token) 동기 및 이를 Blind SP 특징($z_{\text{SP}}$)으로 대체하는 설계 동기. |
| **A6** | **M. Soltani, V. Pourahmadi, A. Mirzaei, and H. Sheikhzadeh**, *"Deep Learning-Based Channel Estimation,"* IEEE Commun. Lett., vol. 23, no. 4, pp. 652–655, Apr. 2019. **[로컬 PDF: `docs/ML-CE/Deep_Learning-Based_Channel_Estimation.pdf`]** | 2D 시간-주파수 격자 상의 잡음 제거 합성곱 정제(`ChannelNet`) 동기. |
| **PDF-2** | **O. Edfors, M. Sandell, J.-J. van de Beek, S. K. Wilson, and P. O. Börjesson**, *"OFDM channel estimation by singular value decomposition,"* Proc. IEEE 46th VTC, pp. 923–927, 1996. *(주의: 기존 1998 TCOM 저널본에서 로컬 PDF인 1996 VTC 학회본으로 서지 정정; TCOM 1998 닫힌형 $(R_{hh})_{k,l}$ 요소식은 본 VTC 1996 PDF에 미포함)* **[로컬 PDF: `docs/ML-Common/OFDM_channel_estimation_by_singular_value_decomposition.pdf`]** | Sec. III-A Eq. (5) (pp. 924–925) 간소화 LMMSE, Sec. III-B Eqs. (6)–(9) & Fig. 4 (p. 925) Landau–Pollak 유효 차원($2BT+1=L+1$) 및 SVD 수축 가중치 $\delta_k$, Sec. III-C Eqs. (10)–(11) & p. 926 불일치 MSE 하한 $\underline{\text{mse}}(p)$·연산량($2pN$). Stage A 대칭 25탭 창 `(13, 12)`의 음의 지연 절단 방지 및 Stage B(`SP-FiLM`) SNR 적응 수축 필수성 근거. |
| **PDF-3** | **M. Speth, S. A. Fechtel, G. Fock, and H. Meyr**, *"Optimum receiver design for wireless broad-band systems using OFDM—Part I & II,"* IEEE Trans. Commun., vol. 47, no. 11, pp. 1668–1677, Nov. 1999 & vol. 49, no. 4, pp. 571–578, Apr. 2001. **[로컬 PDF: `docs/ML-Common/Optimum_receiver_design_for_wireless_broad-band_systems_using_OFDM._I.pdf`, `docs/ML-Common/Optimum_receiver_design_for_wireless_broad-band_systems_using_OFDM._2.pdf`]** | Part I Sec. IV-B Eq. (33) (p. 1672) 창 경계 오차 $\sigma_{\text{add}}^2$, Sec. IV-C Eqs. (39)–(40), (42), (47) (pp. 1673–1674) 심볼 간 위상 회전 및 ICI 전력($\sigma_\Omega^2 \approx -30.0\text{ dB}$, $\sigma_{\text{fad}}^2 \approx -33.6\text{ dB}$); Part II Eq. (2) (p. 572), Sec. IV-C-4 Eqs. (13)–(14) (p. 575) 공액곱 $|H_k|^2$ MRC 가중치·역회전 부호, Sec. IV-D Eq. (20) (p. 576). Stage A의 `r_f`, `r_t13` 및 비모호 범위(`±7,007 Hz`) 검증 완료. |
| **PDF-4** | **A. Trockman and J. Z. Kolter**, *"Patches Are All You Need?,"* TMLR, 2023 (arXiv:2201.09792v1). **[로컬 PDF: `docs/ML-Common/Patches Are All You Need.PDF`]** | Sec. 2 Eqs. (1)–(3) (p. 2) 패치 Stem + DW 잔차 + PW 혼합, App. B Table 3 (p. 11) PW 잔차 배제(`-1.10%` 회피), App. B.1 (p. 12) 대형 DW 커널 우세. `ConvSepSSBBlock` 패치(`12×1`) + 대형 분리 공간 혼합 근거(다중 SNR 안정화를 위한 `BN→Pre-LN` 전환 및 Pre-LN 잔차 MLP 의도적 적응 문서화). |
| **PDF-5** | **Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell, and S. Xie**, *"A ConvNet for the 2020s,"* Proc. IEEE/CVF CVPR, pp. 11976–11986, 2022. **[로컬 PDF: `docs/ML-Common/A ConvNet for the 2020s.pdf`]** | Sec. 2.4–2.6 Fig. 4 (pp. 4–5) DW→단일 LN→1×1→단일 GELU→1×1 블록, Sec. 3.1 (p. 6) & **App. A.1 (p. 9) Isotropic 모델 LayerScale 비활성화 정확 일치**, Table 10 (p. 11) DW 뒤 활성화 제거(`+0.65%`). Stage B `L=2` LayerScale 미사용 및 `mlp_ratio=2.0` 경량 예산 적응 근거. |
| **PDF-6** | **J. Hu, L. Shen, and G. Sun**, *"Squeeze-and-Excitation Networks,"* Proc. IEEE/CVF CVPR, pp. 7132–7141, 2018. **[로컬 PDF: `docs/ML-Common/Squeeze-and-Excitation Networks.pdf`]** | Sec. 3.1 Eqs. (2)–(3) (p. 3) GAP+Excitation, **Sec. 6 & Table 10 (p. 8) `r=4` 최고 성능(`22.25%`)**, **Sec. 6.5 Table 14 (pp. 9–10) 잔차 합산 이전 배치**. Stage B 48-토큰 GAP, `r=4` (`d=40→10`), `channel_mlp` 직전 배치와 정확 일치. |
| **PDF-7** | **A. G. Howard et al.**, *"MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications,"* arXiv:1704.04861, 2017. **[로컬 PDF: `docs/ML-Common/MobileNets- Efficient Convolutional Neural Networks for Mobile Vision Applications.pdf`]** | Sec. 3.1 Eq. (5) (p. 3) Depthwise-Separable 연산 절감비($1/N + 1/D_K^2$), Sec. 3.2 & Table 2 (p. 4) `1×1` PW MAC 점유율(`94.86%`) 및 Depthwise 필터 소량/0 Weight Decay 권장. Stage B 분리형 합성곱 FLOPs 구조 검증. |
| **PDF-8** | **E. Perez, F. Strub, H. de Vries, V. Dumoulin, and A. Courville**, *"FiLM: Visual Reasoning with a General Conditioning Layer,"* Proc. AAAI Conf. Artif. Intell., vol. 32, no. 1, pp. 3942–3951, Feb. 2018 (arXiv:1709.07871). **[로컬 PDF: `docs/ML-Common/FiLM- Visual Reasoning with a General Conditioning Layer.pdf`]** | Sec. 2.1 Eqs. (1)–(2) & Sec. 2.2 (p. 2) 공유 FiLM 생성기 및 직전 정규화 affine 조정, **Sec. 4.3 Table 2 (p. 7) 잔차 분기 내 배치·비제한 $\gamma,\beta$ 필수**, **App. 7.2 Eq. (3) (p. 11) $\gamma = 1 + \Delta\gamma$ 잔차 스케일링**. Stage B `sp_mlp` FiLM 변조 규약과 정확 일치. |
| **A7 (`DeepRx`)** | **Honkala et al.**, *"DeepRx: Fully Convolutional Deep Learning Receiver,"* arXiv:2005.01494v2, 2021. **[로컬 PDF: `docs/ML-Common/DeepRx.pdf`]** | Sec. III, Table I & III, Fig. 3 (pp. 9–12, 27–29): 얕은 망에서 **Dilated DW-Conv 필수성**(`1.63e-3 → 1.14e-1` 붕괴 방지), **일정 채널 폭(`d≥32`)** 유지 근거, 희소 파일럿 잔차+마스크 입력 지지. |
| **A8 (`EqDeepRx`)** | **Honkala et al.**, *"EqDeepRx: Learning a Scalable and Interference Mitigating MIMO Receiver,"* arXiv:2602.11834v2, 2026. **[로컬 PDF: `docs/ML-Common/EqDeepRx - Learning a Scalable and Interference Mitigating MIMO Receiver.pdf`]** | Sec. III, Sec. III-B, Eqs. (11)–(12), Table I & III (pp. 4–8, 13–15): 전단 파일럿 디노이징의 **14.5× FLOPs·14.7× Params 절감(`+0.33 dB`) 실증**, 1D 분해 DW-Conv(`DW_{13×1}+DW_{1×13}`), 단위 이득 정규화 및 위치 인코딩 지지. |
| **A9 (`5G SSB DL-CFO`)** | **Li et al.**, *"Deep Learning-Aided Frequency Offset Estimation Method for 5G System based on Synchronization Signal,"* Proc. IEEE ICSP, pp. 2048–2052, 2023. **[로컬 PDF: `docs/ML-Common/Deep_Learning-Aided_Frequency_Offset_Estimation_Method_for_5G_System_based_on_Synchronization_Signal.pdf`]** | Sec. III–IV, Eqs. (4)–(15), Table I, Figs. 4–7 (pp. 2–5): 30 kHz Case C `l=1,3` ($\Delta l=2$) `±7 kHz` 비모호 CFO 범위 검증 및 `-15 dB` 다중경로에서 단일 피크 CIR 대비 Stage A 60-SC 코히런트 합+$\alpha_{\text{conf}}$ 게이팅의 우위 확인. |
| **A10 (`OTFS Sync`)** | **Men et al.**, *"A Novel Deep Learning-Based Coarse-to-Fine Frame Synchronization Method for OTFS Systems,"* arXiv:2601.05920v1, 2026. **[로컬 PDF: `docs/ML-Common/A Novel Deep Learning-Based Coarse-to-Fine Frame Synchronization Method for OTFS Systems.pdf`]** | Sec. III–IV, Eqs. (4)–(7), Table I–II, Figs. 5–8 (pp. 4–9): `조대 추정 → 결정론적 신호 보상 → 미세 잔차 NN` 2단계 패러다임(`6.18×` FLOPs·`51.2×` Params 절감), `Flatten+FC` 병목(`99.8%`) 배제 및 `-12 dB` 이하 저SNR 게이팅 정당성 검증. |

### 7.2 Group B — 선택적 확장 참고 문헌 (**Pending Optional Reference**)

아래 `PDF-1`은 Stage A의 선택적 적응 탭 임계값(SCTD) 확장을 위한 참고 문헌으로 현재 로컬에 미확보 상태입니다. 단, **`SP-SepMixer` Stage A 기본 구현은 이미 로컬 검증 완료된 Group A `van de Beek (1995)` 고정 대칭 창 `(13, 12)`을 사용하므로 구현 블로커가 아닙니다.**

| 요청 ID | 서지 정보 (원본 PDF 미보유) | 본 설계 내 연관 요소 | 향후 선택적 확장 시 확인할 세부 수식·규칙 |
| :---: | :--- | :--- | :--- |
| **PDF-1** | **Y. Kang, K. Kim, and H. Park**, *"Efficient DFT-based channel estimation for OFDM systems on multipath channels,"* IET Commun., vol. 1, no. 2, pp. 197–202, Apr. 2007 (DOI: 10.1049/iet-com:20050337) | Stage A 선택적 적응 탭 임계값(SCTD) 확장 *(기본 Stage A에서는 미사용)* | MSE 최적 유의 탭 판별 임계값 수식 및 잡음 전력 기반 가중치 규칙 (현재 Stage A 기본안은 검증된 Group A `van de Beek 1995` 고정 창 사용). |

---

## 8. 후속 검증, Ablation 및 `tests/` 평가 계획 (R5)

*(주의: 본 마일스톤(R1)에서는 아래 계획을 실행하지 않으며, Group B PDF 확인 및 후속 구현 마일스톤에서 수행합니다.)*

### 8.1 `run_11_3gpp_3p5g_144re` 동일 조건 공정 벤치마크 계획

- **데이터셋 및 분할**: `results/dataset_3gpp_3p5g/dataset_3gpp_3p5g.h5` (`Train 16,000 / Val 2,000 / Test 2,000`, `realization_id` 그룹 분할).
- **평가 지표**: `Mean NMSE 576 (dB)`, `Gain vs LS (dB)`, `Gap vs Oracle (dB)`, `Lin-Mean NMSE 576 (dB)`, `PBCH 432 NMSE (dB)`, `EVM (%)`, `Params`, `Total MFLOPs` (Stage A `49,375` FLOPs + Stage B NN FLOPs 합산), `GPU ms/SSB` (`tests/test_dl_3gpp_144re.py` 규약에 따라 `CPU ms/SSB`는 출력에서 제외).
- **공정 비교 대상**: `LS + 1D Freq Interp`, `MLP-Mixer (L=1, C=64, drop=0.0)`, `ViT (Blind, L=1, d=128)`, `CE-ViT (Token, L=1, d=128)`, `Genie-Aligned Empirical Oracle LMMSE`.
- **서브그룹 및 파라미터 스윕 검증**:
  - 5종 서브그룹: 채널 프로파일(`CDL-C`, `CDL-D`), SNR 구간(`[-15,-10)..[5,10]`), RMS 지연 확산(`[50,100)..[300,400]`), UE 속도(`[0,10)..[50,150]`), STO 부호(`Early < 0`, `Late >= 0`).
  - 3종 Sample-Paired 스윕: Sweep 1 (SNR `-12..+2 dB`), Sweep 2 (Delay Spread `30..500 ns` @ `0 dB`), Sweep 3 (Max Doppler `0..200 km/h` @ `0 dB`).

### 8.2 필수 Ablation 매트릭스 (`A0`–`A4`)

| 실험 ID | 구성 변경 내용 | 검증 목적 (인과 분리) |
| :---: | :--- | :--- |
| **`A0`** | `LS + 1D Interp` (`[2, 576, 1]`) + `ConvSepSSBNet` (`in_ch=2`, `z_sp` 없음) | Stage A 없이 Stage B 블록 자체의 `MLP-Mixer` 대비 구조적 이득 및 경량화 효과 분리 측정. |
| **`A1`** | Stage A만 단독 실행 (Comb-4 DFT + Blind 위상 정합, Stage B 없음) | 신경망 없이 순수 3GPP-Aware Blind 신호처리 전처리가 확보하는 NMSE 기저선을 측정하고, `CDL-C`/`CDL-D`에서 균형 정합 창 `(L_pos=13, L_neg=12)` vs 비대칭 창 `(L_pos=21, L_neg=4)` 성능을 직접 비교. |
| **`A2`** | `SP-SepMixer`에서 `z_sp` + `sp_mlp` FiLM 제거 (`-2,800` params) | 4차원 Blind SP 조건 벡터(`Log-SNR, DS, Doppler, |omega_f|`)가 제공하는 적응 수축 이득 분리 측정. |
| **`A3`** | `l=2` 중앙 갭 처리 방식 비교: `zero_gap` (`[4:16, 1]=0` 및 중간 재마스킹) vs `bridge_gap` (`0.5*(l1+l3)` 초기화 후 `dwconv_dil`까지 비마스킹) | 저SNR 구간에서의 시간 평균(~3 dB 잡음 감소) 이득(`bridge_gap`)과 고속 이동(`150 km/h`, $f_d \approx 486\text{ Hz}$) / 갭 경계 오염 차단(`zero_gap`) 간 트레이드오프 정량화. |
| **`A4`** | 모델 용량 스윕: `Tiny (d=32)` / `Base (d=40)` / `Plus (d=48)` | 파라미터·MFLOPs 예산 대비 NMSE 파레토 프론티어 검증. |

### 8.3 `tests/` 단위·회귀 테스트 검증 항목 및 향후 파일 배치 로드맵

후속 구현 시 아래 기존 회귀 테스트와 신규 단위 테스트를 모두 통과해야 합니다:

- **기존 저장소 불변조건 테스트 (`tests/`)**:
  - `tests/test_standard_3gpp.py`: 3GPP TS 38.211/38.212 시퀀스 및 RE 매핑 정합성.
  - `tests/test_data_leakage.py`: `realization_id` 기반 분할 무중복(Zero-leakage) 불변조건.
  - `tests/test_baselines_3gpp.py`: `compute_td_rf_phase_factor`, 양측 DFT-CE(`l_pos=21, l_neg=4`), RX 이득 불변성, `estimate_classical_flops` 산정 정합성.
  - `tests/test_features.py`: `rms_only` RX 이득 불변성, `NormState` 가역성, 144-RE 파일럿 엄격 격리.
  - `tests/test_dl_3gpp_144re.py`: `extract_pbch_576_from_grid`/`scatter_pbch_576_to_grid` 비-PBCH 32 RB 영마스킹 및 비의존성, `profile_model_complexity()` 100% MAC/FLOP 포착(`nn.Conv1d` 부재), RFC 8259 엄격 JSON, `CPU ms/SSB` 제외.
  - `tests/test_models.py` & `tests/test_eval.py`: 순전파·역전파 유한성, 그래디언트 흐름, `nmse_pbch`, `nmse_pbch_dmrs_576`, `pbch_evm_percent`, `decode_pbch_with_ce`.
- **향후 구현 마일스톤 파일 배치 로드맵** *(본 설계 마일스톤에서는 미생성·미수정)*:
  1. `src/features/sp_frontend.py`: Stage A Comb-4 Blind 위상 정합, 60/240 DFT 전처리, $z_{\text{SP}}$ 추출기 및 역위상 복원기.
  2. `src/baselines/complexity.py`: Stage A (`49,375` FLOPs) 분석적 FLOPs 산출 헬퍼 추가.
  3. `src/models/sp_sepmixer.py` & `src/models/factory.py`: `ConvSepSSBNet` / `SPSepMixer` 구현 및 팩토리 등록.
  4. `configs/benchmark_sp_dl_144re.json` & `scripts/run_3gpp_3p5g_dl_benchmark.py`: 벤치마크 러너 연동.
  5. `tests/test_sp_sepmixer.py`: RX 이득 불변성, 비-PBCH 32 RB 비의존성, `< 49,096` params 및 `< 5.0170 MFLOPs` 단언, `nn.Conv1d` 미사용 검증, 그래디언트 흐름 단위 테스트.
