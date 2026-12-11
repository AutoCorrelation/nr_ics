# CE-ViT vs. PatchMixer(MLP-Mixer) 구조적 비교 및 KD 이득 분석

본 문서는 `run_03` 및 `run_04_ep300` 실험 결과에서 관측된 **(1) 순수 MLP(`FlatResMLP`, `CompactYeDNN`)와 `PatchMixer` 간 Knowledge Distillation(KD) 이득의 차이**, 그리고 **(2) `CE-ViT`와 `PatchMixer`의 구조적 동질성 및 5G NR SSB 채널 추정에서의 성능 우위 원인**을 원논문 수식과 구현 코드 기반으로 정리한 기술 분석서입니다.

## 참고 문헌
1. Fangyu Liu et al., *"CE-ViT: A Robust Channel Estimator Based on Vision Transformer for OFDM Systems,"* IEEE GLOBECOM 2023. (`src/models/ce_vit.py`)
2. Ilya Tolstikhin et al., *"MLP-Mixer: An all-MLP Architecture for Vision,"* NeurIPS 2021. (`docs/ML-CE/NeurIPS-2021-mlp-mixer-an-all-mlp-architecture-for-vision-Paper.pdf`, `src/models/kd_students.py`)
3. Jianping Gou et al., *"Knowledge Distillation: A Survey,"* IJCV 2021. (`docs/Knowledge Distillation A Survey.pdf`, `src/models/kd_loss.py`)

---

## 1. Scratch 대비 Knowledge Distillation(KD) 이득 분석 (`run_04_ep300`, 300 epochs, 398 RE)

| 모델 | 파라미터 수 | MFLOPs | Scratch (dB) | ResKD (dB) | KD 이득 ($\Delta_{\text{KD}}$) | Teacher(`-18.38 dB`) 대비 | 핵심 메커니즘 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`FlatResMLP`** | 749,824 | **1.49** | -15.83 (ep 104 과적합) | **-17.41** (ep 290) | **-1.58 dB** | +0.96 dB | 2D 공간 정규화 + 과적합 완전 해소 |
| **`CompactYeDNN`** | 1,018,112 | 2.03 | -15.45 (ep 297) | **-16.76** (ep 300) | **-1.30 dB** | +1.62 dB | Denoised Soft Target 기반 일반화 향상 |
| **`PatchMixer`** | **60,968** | 4.94 | **-18.63** (ep 285) | **-18.81** (α=0.3, ep 299) | **-0.18 dB** | **-0.43 dB** | Scratch부터 Teacher 능가; 약한 α에서만 교차구조 앙상블 효과 |
| `PatchMixer (Res+FeaKD)` | 60,968 | 4.94 | -18.63 | -18.51 (β=0.1) | +0.12 dB | -0.13 dB | Weak-Teacher Ceiling (Teacher 특성 강제 정렬 시 성능 저하) |

### 핵심 진단
- **순수 MLP (`FlatResMLP`, `CompactYeDNN`)에서의 명백한 KD 이득**:
  - 평탄 MLP는 2D 시간-주파수 구조(Inductive Bias)가 없고 비정형 가중치가 많아 16,000개 노이즈 학습 샘플에서 잡음을 암기하기 쉽습니다(`FlatResMLP Scratch`는 ep 104 이후 검증 NMSE 악화).
  - Frozen `CE-ViT Teacher`의 출력 $\hat{H}_T$는 이미 2D 패치 상관관계를 통해 잡음이 억제된 매끄러운 채널 추정치(Denoised Soft Target)이므로, $(1-\alpha)H_{\text{true}} + \alpha \hat{H}_T$ 손실이 **구조적 2D 정규화**로 작용하여 **`-1.30 ~ -1.58 dB`**(보행자 최대 `-1.73 dB`, Cross-Pilot `398→144` `-0.90 dB`)의 실질적 KD 이득을 생성합니다.
- **`PatchMixer`에서의 제한적 KD 이득 (Weak-Teacher Ceiling)**:
  - `PatchMixer Scratch (-18.63 dB)`가 이미 300 ep `CE-ViT Teacher (-18.38 dB)`를 `-0.25 dB` 앞지르기 때문에, 전통적 모델 압축 관점의 지식 전이 여지가 작습니다.
  - 따라서 중간 특징을 Teacher에 강제 정렬하는 FitNets Feature KD(`β=0.1`)는 오히려 Teacher 수준으로 성능을 끌어내리며(`+0.12 dB`), 약한 Response KD(`α=0.3`)에서만 서로 다른 두 패치 혼합 구조(Attention vs. Linear Mixer) 간 **경미한 앙상블 정규화(`-0.18 dB`)**가 관측됩니다.

---

## 2. `CE-ViT`와 `PatchMixer(MLP-Mixer)`의 구조적 1:1 비교

Tolstikhin et al. (NeurIPS 2021, Sec. 2 & Fig. 1)은 ViT의 **Isotropic Patch-Token** 거시 구조를 그대로 계승하면서 **Self-Attention 층만 Token-Mixing MLP로 치환**한 구조입니다. 실제 구현된 `CEViT` (`src/models/ce_vit.py`)와 `PatchMixerDNNStudent` (`src/models/kd_students.py`)는 5개 구성 요소 중 4개가 동일합니다.

| 구성 단계 | `CE-ViT` (Liu et al., 2023) | `PatchMixer` (Tolstikhin et al., 2021 Eq. 1) | 동질성 |
| :--- | :--- | :--- | :---: |
| **1. Patchify & Input Proj** | `[B, 3, 240, 4]` → `S=48` 패치(`10×2`), 패치 공유 `Linear(60 → C)` | `[B, 3, 240, 4]` → `S=48` 패치(`10×2`), 패치 공유 `Linear(60 → C)` | **동일** |
| **2. Positional Embedding** | 학습 가능한 `pos_embed [1, 48, C]` 필수 | 원논문(Sec. 2, p. 3)은 **생략**(Token-Mixing 자체가 순서 민감). 현재 구현은 `CE-ViT` 정렬을 위해 포함 → **실험 05에서 O/X 검증 대상** | **차이점(검증 대상)** |
| **3. Sub-block 1 (공간/토큰 혼합)** | **Multi-Head Self-Attention**: $\text{softmax}(QK^\top/\sqrt{d_k})V$ (입력 의존 동적 가중치 $A(X)\in\mathbb{R}^{48\times 48}$, $O(S^2 C)$) | **Token-Mixing MLP**: $U_{*,i}=X_{*,i}+W_2\sigma(W_1\text{LN}(X)_{*,i})$ (학습된 정적 가중치 $W_1, W_2 \in \mathbb{R}^{48\times 48}$, 전 채널 공유, $O(S\cdot D_S\cdot C)$) | **핵심 차이** |
| **4. Sub-block 2 (채널 혼합)** | FFN: $X + W_4\text{GELU}(W_3\text{LN}(X))$ (패치별 공유) | Channel-Mixing MLP: $Y_{j,*}=U_{j,*}+W_4\sigma(W_3\text{LN}(U)_{j,*})$ (패치별 공유) | **완전 동일** |
| **5. Output Proj & Unpatchify** | `Linear(C → 40)` → `[B, 2, 240, 4]` | `Linear(C → 40)` → `[B, 2, 240, 4]` | **동일** |
| **현재 구현 규모** | `1-layer, C=128` (`151,592` params, `13.81 MFLOPs`) | `2-layer, C=64` (`60,968` params, `4.94 MFLOPs`) | `2.49×` 경량 |

---

## 3. 5G NR SSB 채널 추정에서 `PatchMixer`가 동등 이상(`-0.25 ~ -0.43 dB`) 성능을 내는 물리적 이유

1. **고정된 3GPP SSB 격자 기하학 (`240×4`, `S=48`)**:
   - 자연 이미지(ImageNet)에서는 객체 위치가 매 샘플마다 바뀌므로 입력 의존적 가중치를 생성하는 Self-Attention(`ViT`)이 유리합니다.
   - 반면 5G NR SSB는 **PSS(심볼 0), SSS(심볼 2), PBCH DM-RS(심볼 1, 2, 3)의 위치가 3GPP TS 38.211 규격으로 고정된 정적 2D 시간-주파수 격자**입니다. 따라서 패치 간 정적 전역 상관관계를 직접 학습하는 `Token-Mixing MLP`($W_2\sigma(W_1\cdot)$)가 **비선형 2D LMMSE 필터**와 수학적으로 정확히 정합합니다.
2. **저SNR에서의 Softmax Attention 분산**:
   - `-15 ~ 0 dB` 저SNR 구간에서는 잡음 때문에 `CE-ViT`의 $QK^\top$ 어텐션 가중치 자체가 요동치지만, `MLP-Mixer`의 Token-Mixing 가중치는 학습된 통계적 채널 상관구조를 고정 보유하고 전 채널에 공유(*parameter tying across channels*, Tolstikhin et al., p. 3)하므로 저SNR 추정 분산이 낮습니다.
3. **파라미터 효율의 깊이(Depth) 전환**:
   - `CE-ViT`는 `QKV(128→384)` 투영에 파라미터를 소모하여 `1-layer`로 제한되는 반면, `PatchMixer`는 채널 공유 덕분에 **`2.49×` 적은 파라미터(`60.9K`)와 `2.80×` 적은 연산량(`4.94 MFLOPs`)으로도 전역 패치 믹싱을 `2-layer` 수행**하여 더 높은 표현력을 확보합니다.

---

## 4. 실험 05 (`run_05`) 설계 방향
- **핵심 비교군**: `CE-ViT` vs. `PatchMixer (pos_embed=True)` vs. `PatchMixer (pos_embed=False, 원논문 Tolstikhin et al. 2021 충실 버전)`
- **검증 목표**: (1) `pos_embed` 유무가 SSB 고정 격자 채널 추정 NMSE에 미치는 순수 영향 확인, (2) 확장된 도플러 범위 및 실측 `NRdump` 기반 `Dump-Aware` 학습 / `Dump-Like` 평가 환경에서의 `CE-ViT` vs. `PatchMixer` 강건성 정밀 비교.
