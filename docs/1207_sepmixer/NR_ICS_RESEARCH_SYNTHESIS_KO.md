# 5G NR 초기 접속(SSB/PBCH → SIB1) AI/ML 채널 추정 연구 종합 기술 요약서

> **작성 기준:** 본 문서는 `C:\workspace\nr_ics` 프로젝트에서 `Stage 0`(3GPP 규격·데이터 무결성 구축)부터 `run_01`~`run_06` 기반 탐색, `run_11`~`run_13` (`SP-SepMixer A3 → v2`), OAI Pure C99+AVX2 포팅, 그리고 상용 기지국 덤프 및 실시간 USRP B210 OTA 평가(`1208`)까지 전 과정에서 터득하고 검증한 핵심 기술과 정량적 교훈을 종합 정리한 문서입니다.

---

## 1. 연구 전체 진화 로드맵 (한눈에 보기)

```mermaid
flowchart TD
    S0["Stage 0: 3GPP TS 38.211/38.212 & Zero-Leakage 데이터 파이프라인\n(NRdump 26/26 CRC-24C 통과, Empirical Oracle LMMSE 확립)"]
    R1["Phase 1 (run_01 ~ run_02): 파일럿/버스트/백본 선별 & 고도플러 일반화\n(398 vs 144 RE, single vs multi, CE-ViT 선정, 0~400 Hz 계층화)"]
    R2["Phase 2 (run_03 ~ run_04): Offline KD 경량화 & 300-ep 공정 비교\n(PatchMixer가 60.9K params로 CE-ViT Teacher 추월: -18.81 dB)"]
    R3["Phase 3 (run_05 ~ run_06): 합성-실측 간극 규명 & 메커니즘 해석\n(Dump-Aware + blind_align으로 -5 dB BLER 5.5x 개선, Attention Viz)"]
    R4["Phase 4 (run_11 ~ run_13): 144-RE Blind SP-SepMixer A3 -> v2 도출\n(Stage A 물리 정합 + Bridge-Gap + Rank-16 전역 혼합 + Shrinkage Gate)"]
    R5["Phase 5 (OAI C99+AVX2 포팅 & 실시간 USRP B210 OTA 검증)\n(PyTorch 오차 < 3.8e-6, rxgain 52에서 FIR 0% vs SP-v2-L2 100%, CPU 지연 병목 발견)"]
    R6["Next Phase: QCL 기반 SSB -> Type0-PDCCH / SIB1 초기 접속 확장\n(Stage A z_SP 및 위상 정렬을 QCL 채널 추정으로 전이 + 커널 최적화)"]

    S0 --> R1 --> R2 --> R3 --> R4 --> R5 --> R6
```

---

## 2. 핵심 기술 축별 상세 정리

### 2.1 3GPP 표준 기반 데이터·평가 무결성 확립 (`Stage 0` ~ `run_02`)

1. **표준 정합성 및 Zero-Leakage 데이터셋**
   - 3GPP TS 38.211/38.212 기반 PSS, SSS, PBCH DM-RS(`144 RE`), Polar 5G SCL 복호기 및 OAI Pre-CE 동기화를 구현하고, MATLAB 5G Toolbox와 bit-exact 교차 검증을 완료했습니다(`32/32` 단위 테스트 통과).
   - Sionna 기반 3GPP TR 38.901 `TDL-(A~E)` / `CDL-(A~E)` 채널을 `realization_id` 단위로 분할(Train/Val/Test = 16k/2k/2k)하여 동일 채널 실현이나 동일 40 ms 프레임에서 파생된 샘플이 섞이는 Data Leakage를 원천 차단했습니다.
   - 국내 3사(LGU+, SKT, KT) 상용 USRP B210 40 ms 캡처 `NRdump` 13개(26개 20 ms 윈도우, Read-Only) 전 구간에서 OAI Pre-CE 동기화 및 CRC-24C **`26/26 (100%)`** 통과를 확인했습니다.

2. **비유출 하한선 (`Empirical Oracle LMMSE`) 확립 (`run_02`)**
   - 모수형 Oracle LMMSE가 저SNR에서 역전되는 문제를 해결하기 위해, 학습셋 전용 비유출 공분산 기반 **`Empirical Oracle LMMSE`**(`-19.28 dB`, `0~400 Hz` 기준)를 신설하여 전 SNR 구간에서 교차 없는(Zero-Crossover) 공정 기준선을 확립했습니다.

3. **파일럿 수 및 다중 버스트의 물리적 트레이드오프 규명 (`run_01`)**
   - `144 RE` (DM-RS 전용) vs `398 RE` (DM-RS + PSS + SSS 가상 파일럿 확장) 및 `single_ssb` vs `multi_burst (K=2, 20 ms)` 2×2 Ablation 결과:
     - `398 RE`는 `144 RE` 대비 전 모델에서 **`-1.5 ~ -1.9 dB`** 의 구조적 이득을 제공했습니다(`CE-ViT single`: `-15.99 → -17.71 dB`).
     - `20 ms` 간격 `multi_burst (K=2)`는 도플러 비상관으로 인해 `single_ssb`보다 일관되게 열세(`-17.41` vs `-17.71 dB`)로 판명되어, 이후 연구는 **단일 스냅샷(`single_ssb`) 정밀도 극대화**에 집중했습니다.

---

### 2.2 모델 아키텍처 탐색 및 지식 증류 (`run_01` ~ `run_04_ep300`)

| 모델 | 원논문 및 구조 핵심 | 398 RE 복잡도 (Params / MFLOPs) | 핵심 학습 교훈 |
| :--- | :--- | :---: | :--- |
| **`YeDNN`** | Ye et al. (2018), 5-Layer Dense MLP + ReLU | `1.83M` / `3.65` (Flat 144RE: `532k` / `1.06`) | Dense GEMV 위주라 CPU 추론 속도가 매우 빠름 |
| **`ReEsNet`** | Li et al. (2020), 4×ResBlock(No BN) + ConvTranspose2d | `23.9K` / `45.62` | 파라미터는 적으나 전체 `240×4` Conv로 FLOPs 과다 |
| **`CE-ViT`** | Liu et al. (2023), `10×2` 패치 48개 + Pre-LN 4-Head MHSA | `151.6K` / `13.81` | 전역 어텐션 기반 초기 백본 1위 (`-17.71 dB` → 300 ep `-18.38 dB`) |
| **`PatchMixer`** | Tolstikhin et al. (2021), Token/Channel 분리 MLP-Mixer | `60.97K` / `4.94` | `300 ep` ResKD(`α=0.3`)에서 **`-18.81 dB`**로 Teacher 추월 |

- **Offline Knowledge Distillation (`run_03` → `run_04_ep300`):**
  - `60 ep` vs `100 ep` 에폭 불공정성을 해소하기 위해 전 모델을 GPU VRAM 상주 `300 ep` (`AdamW + CosineLR`)으로 공정 재비교한 결과, `PatchMixer ResKD`가 `CE-ViT Teacher`보다 파라미터 `2.49×`, FLOPs `2.80×` 적으면서도 성능은 `-0.43 dB` 더 우수했고 Oracle과 `0.47 dB` 격차까지 좁혔습니다.
  - 반면 중간 Feature KD(`β=0.1`)는 약한 Teacher 상한(Weak-Teacher Ceiling)에 갇히는 역효과가 관찰되었고, `FlatResMLP`는 `Scratch`에서 `ep 104` 과적합(`-15.83 dB`)을 보였으나 KD가 이를 `-17.41 dB`(`-1.58 dB`)로 방어했습니다.

---

### 2.3 합성–실측 간극 규명 및 메커니즘 해석 (`run_05` ~ `run_06`)

1. **실측 `NRdump` EVM 정체(`~40%`)의 원인 규명 (`run_05_dump_aware`)**
   - 합성 채널에서 Oracle에 근접한 모델이 실측 USRP 덤프에서 성능을 내지 못하는 원인이 **RX 이득 변동, `±π` 심볼 위상 회전, 잔여 STO/CFO, 1024-pt IFFT ADC 클리핑** 미반영에 있음을 확인했습니다.
   - 이를 반영한 `Dump-Aware` 학습과 가역 전처리 `blind_align`을 적용하자, `Unaware` 모델의 `Dump-Like` 붕괴(`+14.4~+15.0 dB` 폭락)가 완전히 사라지고(`+0.03 dB` 불변성), 실측 `-5 dB` BLER이 **`17.74% → 3.23%` (5.5배 개선)** 로 감소했습니다.
   - 또한 클린 환경과 달리 RF 열화 환경에서는 `PatchMixer`의 `pos_embed=True`가 필수적(`-0.30 dB`)임을 확인했습니다.

2. **단일 환경 특화의 OOD 붕괴 검증 (`run_06_cdlc_ood`)**
   - 타깃 셀 프로파일(`CDL-C 50~120 ns`)에 좁혀 학습하면 ID 성능(`-21.58 dB`)만 오를 뿐, 광역 채널/고속(`120 km/h`)/`Dump-Like` OOD 3종에서 `-14.1 / -11.8 / -3.6 dB`로 급격히 붕괴하여 **광역 다중 채널 + `Dump-Aware` 학습**이 필수임을 입증했습니다.

3. **사전 보간 경계 현상의 Attention 시각화 규명 (`run_06` Attention Viz)**
   - `rms_only + STO ±6` 조건에서 `zero_filled`가 `interp_2ch`/`interp_mask_3ch`를 앞서는 이유를 `CE-ViT` 4-Head Attention Map으로 분석한 결과, 앞단 2D Bilinear 보간이 만들어낸 **PSS/SSS 경계(`k≈60, 180`)의 인위적 불연속에 어텐션 가중치가 쏠리는 현상(`0.274 → 0.339`)** 을 확인했습니다.

---

### 2.4 물리 정합 `SP-SepMixer` (`A3` → `v2`) 아키텍처 완성 (`run_11` ~ `run_13`)

`144 RE` (`dmrs_only`, Blind) 조건에서 `MLP-Mixer (L=1, C=64)`의 연산량을 대폭 줄이면서 물리적 정밀도를 극대화하기 위해 **결정론적 신호처리 프론트엔드(`Stage A`)** 와 **경량 신경망(`Stage B`)** 을 결합했습니다([SP_SEPMIXER_A3_V2_ARCHITECTURE_EXPLANATION_KO.md](file:///C:/workspace/nr_ics/docs/1207_sepmixer/SP_SEPMIXER_A3_V2_ARCHITECTURE_EXPLANATION_KO.md)).

#### (1) Stage A (`sp_frontend`, `49,375 FLOPs`)
- **`rms_only` 이득 불변 정규화** (`EqDeepRx` 근거).
- **비순환 선행 잡음 분산($\hat{\sigma}_{n,\text{pre}}^2$) & 저SNR 게이팅($\alpha_{\text{conf}}$):** $l=2$ 외곽 24 SC의 직교 시간차분 $d_{123,\text{raw}}$으로 선행 잡음을 측정해 순환 의존성 없이 저SNR 과보상을 차단.
- **$|H_k|^2$ MRC Blind 위상 역회전 정합:** `Speth et al.` Part II의 비정규화 공액곱 합산($r_f, r_{t,13}$)으로 위상 기울기 제거(ICI 전력 $\le -30\text{ dB}$로 무보상 정당화).
- **갭-인식 Comb-4 60/240 균형 대칭 25-탭 DFT `(13, 12)`:** $l=2$ 갭을 시간 브리지($z_2[m] = 0.5(z_1[m]+z_3[m])$)로 채우고, 60-pt IFFT(`5.35×` 연산 절감) + 대칭 창(`Edfors et al.` 탭 절단 방지) + 오프셋 위상 보상으로 $H_{\text{DFT}, 576}$ 생성.
- **5채널 입력($X_{\text{SP}}$) + 4차원 Blind 물리 프록시($z_{\text{SP}}$):** `DeepRx`/`EqDeepRx` 패러다임을 따라 $H_{\text{DFT}}$ I/Q + 144-RE 희소 파일럿 잔차 + DM-RS 마스크를 입력하고, Blind Log-SNR·지연확산·도플러·$|\hat{\omega}_f|$ 프록시를 추출.

#### (2) Stage B (`A3` → `v2` 3대 업그레이드)
1. **`Bridge-Gap` (`A3`):** 2D RB 격자 `[B, d, 20, 3]`에서 비어 있는 `l=2` 중앙 `[4:16, 1]`을 `0.5 * (G_l1 + G_l3)`로 채워 `dwconv_dil (5×1, d=3)`의 수용야 단절을 복원 (`150 km/h` 보간 오차 $1.33\times 10^{-5} \ll 0.01$, 전 속도 일관 **`-0.59 dB`** 향상).
2. **저랭크 전역 48-RB 토큰 혼합기 (`Upgrade 1`, `global_token_rank = 16`):** Landau–Pollak 유효 차원($2BT+1 \approx 17.9$, `Edfors et al.`)에 맞춰 `48→16→48` 병렬 글로벌 믹서를 추가, `Token-MLP` 대비 파라미터 `7.8×`, FLOPs `~10–13×` 절감하면서 저SNR 전역 Wiener 평균화를 복원.
3. **RB별 Blind-SNR 실수 스칼라 수축 게이트 (`Upgrade 2`, `shrink_gate_head` → $g_{576}$):** `A3`의 고정 스킵(`1.0 * H_DFT`)이 `-15 dB`에서 `~42%` 백색잡음을 통과시키는 한계를 `Edfors et al.` 수축 원리($\delta_k$)로 해결(위상 보존 I/Q 동일 스케일링).
4. **깊이/폭 변형 (`Upgrade 3`):** `v2-L1` (`d=48, L=1`, `22.5k` params, `1.59 MFLOPs`), `v2-L2` (`d=40, L=2`, `29.1k` params, `2.05 MFLOPs`), `v2-L1-Wide` (`d=64, L=1`, `33.7k` params, `2.50 MFLOPs`).

#### (3) 아키텍처별 전처리 과정 비교 (`SP-SepMixer` vs `MLP-Mixer` vs `CE-ViT`, 144-RE 기준)

144-RE 벤치마크(`run_12`/`run_13`) 및 OAI C 구현([nr_ssb_sp_frontend.c](../../deploy/oai_c/src/nr_ssb_sp_frontend.c)) 기준, **전력 정규화(`rms_only`)만 공통**이며 **STO·CFO 위상 보정과 보간/디노이징 방식은 동일하지 않습니다.**

| 항목 | `SP-SepMixer` (`A3` / `v2`) | `MLP-Mixer` (`run_11~13` / OAI C) | `CE-ViT` (`run_12~13`) |
| :--- | :--- | :--- | :--- |
| **전처리 FLOPs** | **49,375 FLOPs** (`Stage A`) | **3,456 FLOPs** (`LS + 1D Interp`) | **3,456 FLOPs** (`LS + 1D Interp`) |
| **전력 정규화** | **`rms_only`** (144-RE RMS로 나눔, 추론 후 복원) | **`rms_only`** (동일) | **`rms_only`** (동일) |
| **STO (주파수 위상 기울기) 보정** | **수행함** ($|H_k|^2$ MRC 상관으로 $\hat{\omega}_f$ 추정·역회전 후 복원) | **안 함** (신경망이 직접 학습) | **안 함** (신경망이 직접 학습) |
| **CFO (시간 위상 기울기) 보정** | **수행함** ($\widehat{\Delta\phi}_t$ 추정·역회전 + $\alpha_{\text{conf}}$ 게이팅) | **안 함** (신경망이 직접 학습) | **안 함** (신경망이 직접 학습) |
| **보간 / 1차 디노이징** | **60/240 균형 25-탭 DFT** + `l=2` 시간 브리지 보간 | **1D 주파수 선형 보간** (`interp_comb4_segment_1d`) | **1D 주파수 선형 보간** |
| **모델 입력 구성** | **5채널** ($H_{\text{DFT}}$ I/Q, 파일럿 잔차, 마스크) + **Blind $z_{\text{SP}}$ (4D)** | **2채널** (Re/Im 576 RE) | **2채널** (+ Oracle 메타데이터 토큰 `[SNR, Doppler, DelaySpread]`) |

*(참고: 초기 `398 RE` 실험인 `run_05`에서는 `PatchMixer`·`CE-ViT`에도 가역 `blind_align` 전처리 옵션을 검증한 바 있으나, 최신 `144 RE` 및 OAI C 기준에서는 `SP-SepMixer`만 `Stage A` 위상 정합을 수행합니다.)*

#### (4) 아키텍처별 토큰 처리(Token Processing) 비교 (`SP-SepMixer` vs `MLP-Mixer` vs `CE-ViT`, 144-RE 기준)

전처리(Stage A) 이후 **토큰 생성(Patchify), 토큰 간 혼합(Token Mixing), 채널 혼합·조건부 변조(Channel Mixing & Conditioning), 출력 결합(Output Head)** 단계의 구조적 차이는 다음과 같습니다.

| 단계 / 구성 요소 | `SP-SepMixer v2` (`L=1, d=48` / `L=2, d=40`) | `MLP-Mixer` (`L=1, C=64`) | `CE-ViT` (`L=1, d=128`) |
| :--- | :--- | :--- | :--- |
| **토큰 분할 (Patchify)** | 576 RE × 5ch → **48개 활성 RB 토큰** (`12 SC × 5ch = 60` → `Linear(60, d)` + `pos_embed`) | 576 RE × 2ch → **48개 RB 토큰** (`12 SC × 2ch = 24` → `Linear(24, 64)`, `pos_embed` 없음) | 패치 임베딩 + **`pos_embed`** (+ `CE-ViT Token`: Oracle `[SNR, Doppler, DelaySpread]` 3-FC 토큰) |
| **토큰 혼합 (Token Mixing)** | **이중 병렬 경로:**<br>① **Local 2D:** `[B,d,20,3]` Scatter + `Bridge-Gap`(`l=2` 갭 평균) → `dwconv_tf(5×3)` → `GELU` → `dwconv_dil(5×1, d=3)` → Gather<br>② **Global Low-Rank (`v2`):** `48 → 16 → 48` (Landau–Pollak `rank=16`) | **전역 All-MLP:**<br>`LayerNorm` → `Token-MLP` (`48 → 128 → 48`, `GELU`) + Skip | **Self-Attention:**<br>`LayerNorm` → **4-Head MHSA** (`d_k=32`, `QKV 128→384` + Softmax 어텐션) + Skip |
| **채널 혼합 & 조건부 변조** | `LayerNorm` → **`SE(r=4)`** → **`Blind SP-FiLM`** (`z_SP` 기반 `u*(1+γ)+β`) → **`Channel-MLP` (`d → 2d → d`)** + Skip | `LayerNorm` → **`Channel-MLP` (`64 → 256 → 64`, `4C`)** + Skip *(SE/FiLM 없음)* | `LayerNorm` → **`FFN` (`128 → 256 → 128`, `2d`)** + Skip *(Blind FiLM 없음)* |
| **출력 헤드 & 잔차 결합** | `pre_head_norm` → `Linear(d, 24)` → $\Delta H$<br>**`g_576 * H_DFT + ΔH`** (`shrink_gate`로 저SNR 잡음 차단) | `pre_head_norm` → `Linear(64, 24)` → 직접 $\hat{H}$ 출력 *(전단 스킵 없음)* | `Linear(128, patch_out)` → Unpatchify 직접 $\hat{H}$ 출력 *(전단 스킵 없음)* |
| **토큰 처리 핵심 특성** | 국소 2D 물리 격자 연속성(`Bridge-Gap`) + 저랭크 전역 평균 + Blind 물리 조건화(`FiLM`/`shrink_gate`) 결합 | 전 토큰 쌍을 Dense MLP로 동시 결합 (`Token-MLP` 비용 큼, `5.02 MFLOPs`) | 입력 의존적 동적 어텐션($N^2$ 연산, `14.43 MFLOPs`, Oracle 메타데이터 시 유리) |

#### (5) `SE + Blind SP-FiLM + shrink_gate` 블록 단위 상세 해부 ([sp_sepmixer.py](../../src/models/sp_sepmixer.py))

토큰 혼합(Local 2D + Global Rank-16) 직후, 모델이 **현재 입력 특징과 무선 환경에 맞춰 채널을 조율하고 최종 잡음을 걸러내는 3단계 게이팅/변조 블록**입니다.

```mermaid
flowchart LR
    X["토큰 x [B, 48, d]\n(Token Mixing 후)"] --> LN2["norm2(x)\n[B, 48, d]"]
    LN2 --> SE["1. SE (Squeeze-and-Excitation)\n48-RB 평균 -> d -> d/4 -> d (Sigmoid)\n'내부 특징 채널 중요도 조절'"]
    Z["물리 프록시 z_sp [B, 4]\n(SNR, 지연확산, 도플러, CFO)"] --> SPH["공유 sp_h\nLinear(4,16) -> GELU\n[B, 16]"]
    SPH --> FILM_H["film_head\nLinear(16, 2*d*L)"]
    FILM_H -->|"gamma, beta [B,1,d]"| FILM["2. Blind SP-FiLM\nu * (1 + gamma) + beta\n'외부 무선환경 맞춤 조율'"]
    SE -->|"u [B, 48, d]"| FILM
    FILM --> CMLP["Channel-MLP (d -> 2d -> d)\n+ Residual Skip"]
    CMLP --> HEAD["pre_head_norm -> Linear(d, 24)\n-> Delta_H [B, 2, 576, 1]"]
    SPH --> SHR_H["shrink_gate_head\nLinear(16, 48) -> Sigmoid\nrepeat_12 -> g_576 [B,1,576,1]"]
    HDFT["Stage A H_DFT\n[B, 2, 576, 1]"] --> MUL["3. shrink_gate\ng_576 * H_DFT"]
    SHR_H --> MUL
    MUL --> OUT["최종 출력 H_hat\ng_576 * H_DFT + Delta_H"]
    HEAD --> OUT
```

1. **블록 1 — `SE` (Squeeze-and-Excitation, 자기 주도 채널 어텐션)**
   - **동작:** `u = norm2(x)`의 48개 RB 평균(`u_bar [B, d]`)을 구한 뒤 `Linear(d, d/4) -> ReLU -> Linear(d/4, d) -> Sigmoid`를 거쳐 각 채널의 중요도 가중치(0~1)를 곱합니다(`u = u * se(u_bar)`).
   - **직관적 역할:** `z_sp` 같은 외부 정보 없이 **토큰 내부 특징 자체만 보고** "지금 48개 RB 전체에서 유용한 특징 채널은 키우고, 잡음에 오염된 채널은 줄이는" 내부 필터 역할을 합니다.
2. **블록 2 — `Blind SP-FiLM` (외부 물리 환경 기반 특징 변조)**
   - **동작:** Stage A가 144-RE DM-RS만으로 뽑은 4차원 물리 요약 `z_sp` (`[B, 4]`: SNR, 지연확산, 도플러, $|\hat{\omega}_f|$)를 공유 은닉층 `sp_h = GELU(Linear(4, 16)(z_sp))`에 통과시킨 뒤, `film_head` (`Linear(16, 2*d*L)`)가 블록별 $(\gamma_l, \beta_l)$을 만들어 `u = u * (1 + gamma_l) + beta_l`로 변조합니다. *(가중치·편향 0 초기화로 학습 시작 시 항등 변환 `1 * u + 0`에서 출발)*
   - **직관적 역할:** `SE`가 "내부 특징"을 본다면, `SP-FiLM`은 **"외부 무선 환경(지금이 -15 dB 극저SNR인지, 150 km/h 고속인지, 지연 확산이 큰지)"**을 `Channel-MLP` 직전에 직접 알려주어, 단일 가중치 세트가 여러 채널 환경에 맞게 동작하도록 스위치/다이얼을 돌려줍니다.
3. **블록 3 — `shrink_gate` (`g_576 * H_DFT + Delta_H`, 출력단 실수 스칼라 수축 게이트)**
   - **동작:** `Blind SP-FiLM`과 같은 `sp_h` (`[B, 16]`)를 공유하는 `shrink_gate_head` (`Linear(16, 48) -> Sigmoid`, `weight=0, bias=+1.5` 초기화로 $\sigma(+1.5)\approx 0.818$ 출발)가 48개 RB별 실수 스칼라 $g_{48} \in (0, 1)$을 생성하고, 이를 12개 부반송파로 복제해 $g_{576}$을 만든 뒤 Stage A 출력 $H_{\text{DFT}}$에 곱합니다.
   - **왜 필요한가 (`A3` vs `v2`):** Stage A의 $H_{\text{DFT}}$는 25-탭 직사각형 창 때문에 백색잡음 분산의 `25/60 (~42%)`를 그대로 통과시킵니다. `A3(v1)`은 `1.0 * H_DFT + Delta_H`로 고정해 `-15 dB`에서 Stage B가 거대한 잡음을 역부호로 빼내야 했으나, `v2`의 `shrink_gate`는 고SNR에서는 $g_{576} \to 1$로 $H_{\text{DFT}}$를 그대로 살리고 **저SNR에서는 $g_{576} \to 0.1$ 수준으로 낮춰 잡음을 입구에서 선형 차단**합니다(Edfors et al. SVD-LMMSE 수축 $\delta_k$ 원리). 이때 실수 스칼라를 I/Q에 동일하게 곱하므로 복소 위상은 절대 왜곡되지 않습니다.

#### (6) `run_13` 시뮬레이션 벤치마크 결과 (`Test N = 2,000`, `CDL-C/D`, `SNR -15..+10 dB`)
- **고SNR 압도 (`[+5, +10] dB`):** `v2` 3종(`-20.06 ~ -20.11 dB`)이 `MLP-Mixer`(`-18.949 dB`)뿐 아니라 Oracle 메타데이터를 쓰는 `CE-ViT`(`-19.684 dB`)마저 추월.
- **잔존 한계 (`[-15, -5) dB`):** `v2-L2`가 `A3` 대비 저SNR을 `-0.43 ~ -0.59 dB` 개선했으나(`-4.129 / -8.127 dB`), `MLP-Mixer`(`-5.332 / -9.524 dB`) 대비 `1.2~1.4 dB` 격차가 남아 있음.

---

### 2.5 OAI Pure C99 + AVX2/FMA 포팅 및 실시간 USRP B210 OTA 검증 (`walkthrough.md`, `1208`)

1. **Zero-Dependency, Zero-Malloc C99 + AVX2/FMA 구현**
   - `~135 KB` 고정 워크스페이스(`_Thread_local`), 순수 C99 Mixed-Radix 60-pt IFFT(`4×3×5`) / 240-pt FFT(`16×3×5`, 오차 `0.00e+00`), Channel-last AVX2 커널, 다중 안테나 공통 `int16_t` 오버플로 스케일 가드를 구현하여 PyTorch 대비 `max |H_c - H_py| < 3.8e-6` (`< 7e-7 dB`)로 OAI `PHY_NR_UE`에 통합했습니다([walkthrough.md](file:///C:/workspace/nr_ics/docs/1207_sepmixer/walkthrough.md)).

2. **상용 기지국 덤프 & 실시간 USRP B210 OTA (`LG U+ 3.450 GHz`) 결과**
   - **오프라인 상용 덤프 (`nr_ssb_dump_eval`):** `field_dump_02parking/kt_40ms.dat`에서 5종 모델 중 `SP-SepMixer-v2-L2`만 유일하게 `2/2 (100%)` 통과. Full Initial-Sync(`PSS+SSS+PBCH`) AWGN `-4.0 dB`에서도 `FIR 0%` vs `YeDNN 30%` vs `SP-v2-L1/MLP-Mixer 44%` vs **`SP-v2-L2 48%`** 기록([1208_OAI_SSB_CE_OAI_EVAL_REPORT_KO.md](file:///C:/workspace/nr_ics/docs/1207_sepmixer/1208_OAI_SSB_CE_OAI_EVAL_REPORT_KO.md)).
   - **실시간 OTA (`--ue-rxgain` 스윕):** `--ue-rxgain 52`에서 `FIR`가 초기 동기 `0/31` 실패(`0.00%`)할 때 `SP-v2-L1`(`99.41%`)과 `SP-v2-L2`(`100.00%`)가 안정적 동작을 입증했습니다. (`--ue-rxgain 48`에서는 `YeDNN 50.71%` > `SP-v2-L1 28.49%` > `SP-v2-L2 10.98%`.)

3. **핵심 시스템 교훈: "FLOPs/파라미터 경량화 ≠ CPU 실측 지연시간 단축"**

| 모델 | Params | OAI 래퍼 CE-only (µs, mean) | 라이브 `slot_us` 평균 범위 (µs, `powersave`) | `500 µs` 슬롯 대비 |
| :--- | ---: | ---: | :---: | ---: |
| **`FIR`** | — | 0.65 | 55.15 ~ 74.25 | 11.0 ~ 14.9% |
| **`YeDNN`** | ~535k | **36.92** | **216.27 ~ 238.76** | **43.3 ~ 47.8%** |
| **`SP-SepMixer-v2-L1`** | 22.5k | 102.82 | 456.97 ~ 477.48 | 91.4 ~ 95.5% |
| **`SP-SepMixer-v2-L2`** | 29.1k | 131.62 | **580.67 ~ 608.32** | **116.1 ~ 121.7% (초과)** |
| **`MLP-Mixer-L1`** | 49.1k | 194.01 | 793.52 ~ 841.60 | 158.7 ~ 168.3% |

- `SP-SepMixer-v2`는 `YeDNN`보다 파라미터가 ~18~24배 적고 `MLP-Mixer`보다 FLOPs가 ~59~68% 적지만, **Stage A의 60/240 FFT·위상 정렬과 LayerNorm·GELU·Depthwise Conv 등 비정형 소형 텐서 연산 비중** 때문에 단일 스레드 CPU 지연시간은 단순 4-layer Dense GEMV+ReLU인 `YeDNN`보다 2.8~3.6배 길었습니다.
- 또한 `powersave` 거버너 + 20 ms 주기 콜드 캐시 라이브 실행에서는 고립 벤치마크 대비 ~4.0~4.5배 느려지므로, `performance` 거버너 전환과 함께 프론트엔드·커널 경량화가 필수적입니다.

---

## 3. 현시점 진단 및 향후 연구 방향 (Gemini Decisions API 평가 반영)

Google AI Studio **Gemini Decisions API**(`gemini-decision-1`, `v1beta`)를 통해 ① 현재 `SP-SepMixer` 방향의 연구 지속 가치와 ② SIB1 초기 접속 확장 타당성을 정량 평가한 결과입니다.

### 3.1 `SP-SepMixer` 현행 연구 지속 가치 평가 (`input=2,450 tokens`, `output=0`)

| 질문 항목 | 유형 | 결과 | 신뢰도 (`confidence`) |
| :--- | :---: | :--- | ---: |
| 연구 지속 가치 (`worth_continuing`) | `noul` | **`P(yes) = 0.7837`** (78.4%) | 0.7837 |
| 학술적 신규성/이론 근거 (`has_academic_novelty`) | `noul` | **`P(yes) = 0.7360`** (73.6%) | 0.7360 |
| 현재 `500 µs` 실시간 예산 충족 (`meets_realtime_budget_now`) | `noul` | **`P(yes) = 0.0181`** (불충족) | 0.9819 |
| 최우선 후속 연구 (`recommended_next_focus`) | `choice` | **`latency_and_kernel_optimization`** (`low_snr`: 20.4%, `switch`: 5.7%) | 0.6829 |
| 종합 연구 가치 점수 (`overall_research_value_score`) | `score` | **0-indexed `2.3515` → 1–5점 척도 `3.35 / 5.0`** (`3점` 51.2%, `4점` 33.4%) | 0.5115 |

### 3.2 문제 정의 확장: 단발 SSB PBCH → QCL 기반 SIB1 초기 접속 (`input=1,282 tokens`, `output=0`)

| 질문 항목 | 유형 | 결과 | 신뢰도 (`confidence`) |
| :--- | :---: | :--- | ---: |
| SIB1 확장 시 임팩트 강화 (`sib1_extension_improves_paper`) | `noul` | **`P(yes) = 0.9473`** (94.7%) | 0.9473 |
| QCL 기반 물리 통계 전이 타당성 (`qcl_transfer_is_physically_sound`) | `noul` | **`P(yes) = 0.9617`** (96.2%) | 0.9617 |
| 단순 지표 추가 시 기여 희석 위험 (`risk_of_scope_dilution`) | `noul` | **`P(yes) = 0.7812`** (78.1%) | 0.7812 |
| 최적 SIB1 통합 전략 (`best_sib1_integration_strategy`) | `choice` | **`qcl_ssb_to_sib1_transfer`** (`end_to_end_eval_only`: 17.6%, `joint`: 9.2%) | 0.6497 |
| SIB1 확장 시 논문 임팩트 (`paper_impact_score_with_sib1`) | `score` | **0-indexed `2.8649` → 1–5점 척도 `3.86 / 5.0`** (`4점` 44.2%, `5점` 25.5%) | 0.4423 |

- **최종 전략 요약:**
  1. **커널/지연시간 최적화 (`68.29%`):** `SP-SepMixer-v2-L2`의 라이브 `slot_us`(`580.67~608.32 µs`)를 `500 µs` 이하로 낮추기 위해 `performance` CPU 거버너 검증 및 Stage A/B 경량화·커널 퓨전을 우선 수행합니다.
  2. **QCL 기반 SSB → SIB1 전이 (`64.97%`):** 단순 SIB1 BLER 측정 추가(`end_to_end_eval_only`)는 기여 희석 위험(`78.12%`)이 크므로, **Stage A가 SSB에서 블라인드로 추출한 물리 프록시($z_{\text{SP}}$: 지연확산·도플러·SNR·CFO)와 위상 정렬을 QCL 관계인 Type0-PDCCH 및 SIB1 PDSCH 채널 추정에 직접 전이·활용**하여 논문 임팩트를 `3.35 → 3.86 / 5.0` 수준으로 끌어올립니다.
