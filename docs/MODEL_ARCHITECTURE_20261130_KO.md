# 5G NR SSB AI/ML 채널 추정 모델 구현 구조 정리

- **작성일**: 2026-11-30
- **구현 위치**: [src/models/](../src/models/) (`reesnet.py`, `yednn.py`, `ce_vit.py`, `factory.py`)
- **검증 테스트**: [tests/test_models.py](../tests/test_models.py) (`14/14` 통과)
- **원본 논문 출처**: `docs/ML-CE/` PDF 3편 직접 검토 후 세부 레이어·하이퍼파라미터 반영

---

## 1. 공통 입출력 인터페이스 및 Early Fusion 설계

2×2 Ablation(`144 RE` vs `398 RE`, `single_ssb` vs `multi_burst`)에서 **모델 백본 용량을 동일하게 유지한 채 순수 입력 정보량 이득만 공정 비교**하기 위해, 3종 모델 모두 공통 텐서 인터페이스와 **Early Fusion (입력 채널 동적 확장)** 규약을 따릅니다.

| 실험 모드 | 입력 텐서 형태 | 채널 구성 (`in_channels`) | 출력 텐서 형태 |
| :--- | :---: | :--- | :---: |
| **`single_ssb`** (`144` / `398 RE`) | `[B, 3, 240, 4]` | `Re(H_LS)`, `Im(H_LS)`, `Pilot Mask` | `[B, 2, 240, 4]` |
| **`multi_burst`** ($K=2$, 켤레곱 미포함) | `[B, 6, 240, 4]` | 버스트 0 (`3ch`) + 버스트 1 (`3ch`) | `[B, 2, 240, 4]` |
| **`multi_burst`** ($K=2$, 켤레곱 포함) | `[B, 8, 240, 4]` | 버스트 0 (`3ch`) + 버스트 1 (`3ch`) + `Re/Im(H_1 · H_0*)` (`2ch`) | `[B, 2, 240, 4]` |
| **선택 어댑터 (ReEsNet Compact)** | `[B, 2, 60, 3]` | PBCH DM-RS 압축 격자 (`Re`, `Im`) | `[B, 2, 240, 4]` |
| **선택 어댑터 (YeDNN Flat)** | `[B, 288]` / `[B, 796]` | 1D 파일럿 벡터 (`144×2` / `398×2`) | `[B, 2, 240, 4]` |

- **손실 함수 (`mse_channel_loss`)**: [factory.py](../src/models/factory.py) — 추정 채널 `[B, 2, 240, 4]`과 참 채널 `[B, 2, 240, 4]` 간 Full 960 REs (`240×4`, Real/Imag) 표준 **Mean Squared Error (MSE)**.
- **가역 전처리 연계**: [preprocessing.py](../src/features/preprocessing.py)에서 `rms_only`(기본값) 또는 `blind_align`으로 정규화된 공간에서 추론한 뒤 `restore()`로 원래 수신 스케일·위상을 복원합니다.

---

## 2. 모델별 상세 아키텍처 및 원본 논문 대조

### 2.1 ReEsNet — 경량 Residual CNN ([reesnet.py](../src/models/reesnet.py))

- **원본 논문**: L. Li et al., *"Deep Residual Learning Meets OFDM Channel Estimation,"* IEEE WCL, vol. 9, no. 5, pp. 615–618, May 2020 ([PDF](ML-CE/Deep_Residual_Learning_Meets_OFDM_Channel_Estimation.pdf))
- **논문 추출 스펙 (Section III-C, Fig. 2, Footnote 3)**:
  - Residual Body: **4개 ResBlock**, 필터 폭 **16**, 커널 크기 **3×3** (`padding=1`)
  - 각 ResBlock: `Conv2d(16→16, 3×3) → ReLU → Conv2d(16→16, 3×3) + Identity Skip` (**Batch Normalization 미사용**, EDSR 규약)
  - Global Residual Skip: `head` 출력을 `body_conv` 출력에 직접 가산
  - Upsampling: 학습 가능한 `ConvTranspose2d` (원본 논문 ref [14])
- **5G NR SSB 적용**:
  - `compact_input=False` (기본, 2×2 Ablation 공통): `head = Conv2d(in_channels, 16, 3×3)`, `upsample = ConvTranspose2d(16, 16, 3×3, stride=1, padding=1)` → `[B, 2, 240, 4]`
  - `compact_input=True` (DM-RS 압축 격자용): `[B, C, 60, 3]` 입력 → 비대칭 `ConvTranspose2d(16, 16, kernel=(4,2), stride=(4,1))` → `[B, 2, 240, 4]`

```mermaid
flowchart LR
    X["Input [B, C_in, 240, 4]"] --> H["Conv2d 3x3 (C_in -> 16)"]
    H --> RB["4x ResBlock (Conv3x3-ReLU-Conv3x3 + Skip, No BN)"]
    RB --> BC["Conv2d 3x3 (16 -> 16)"]
    H -->|"Global Skip"| ADD(("+"))
    BC --> ADD
    ADD --> UP["ConvTranspose2d (16 -> 16)"]
    UP --> T["Conv2d 3x3 (16 -> 2)"]
    T --> Y["Output [B, 2, 240, 4]"]
```

---

### 2.2 YeDNN — 5-Layer MLP ([yednn.py](../src/models/yednn.py))

- **원본 논문**: H. Ye, G. Y. Li, and B.-H. Juang, *"Power of Deep Learning for Channel Estimation and Signal Detection in OFDM Systems,"* IEEE WCL, vol. 7, no. 1, pp. 114–117, Feb. 2018 ([PDF](ML-CE/Power_of_Deep_Learning_for_Channel_Estimation_and_Signal_Detection_in_OFDM_Systems.pdf))
- **논문 추출 스펙 (Section II-A, II-C, Fig. 1)**:
  - 5-Layer Fully Connected MLP (`Input → 500 → 250 → 120 → Output`)
  - 은닉층 활성화: **ReLU** (Batch Normalization / Dropout 미사용)
  - 손실 함수: **L2 (MSE) Loss** (Section II-C, Eq. 4)
- **5G NR SSB 적용**:
  - 원본의 16-bit 심볼 검출용 Sigmoid 출력을 복소 채널 계수 회귀용 **Linear 출력층 (`2 × 240 × 4 = 1,920`)**으로 교체 후 `[B, 2, 240, 4]`로 reshape
  - `input_mode="grid"` (기본, Early Fusion): `[B, C_in, 240, 4]` → flatten `[B, C_in × 960]` → `500 → 250 → 120 → 1920`
  - `input_mode="flat"` (경량 파일럿 벡터): `[B, 288]`(144 RE) 또는 `[B, 796]`(398 RE) → `500 → 250 → 120 → 1920`

```mermaid
flowchart LR
    X["Input [B, C_in, 240, 4] or [B, N_flat]"] --> F["Flatten"]
    F --> L1["Linear -> 500 + ReLU"]
    L1 --> L2["Linear 500 -> 250 + ReLU"]
    L2 --> L3["Linear 250 -> 120 + ReLU"]
    L3 --> L4["Linear 120 -> 1920 (Linear)"]
    L4 --> Y["Reshape [B, 2, 240, 4]"]
```

---

### 2.3 CE-ViT — Vision Transformer 채널 추정기 ([ce_vit.py](../src/models/ce_vit.py))

- **원본 논문**: F. Liu, J. Zhang, P. Jiang, C.-K. Wen, and S. Jin, *"CE-ViT: A Robust Channel Estimator Based on Vision Transformer for OFDM Systems,"* Proc. IEEE GLOBECOM, pp. 4798–4803, Dec. 2023 ([PDF](ML-CE/CE-ViT_A_Robust_Channel_Estimator_Based_on_Vision_Transformer_for_OFDM_Systems.pdf))
- **논문 추출 스펙 (Section III-A, Section IV, Fig. 1, Fig. 3, Table I)**:
  - 2D 시간-주파수 패치 임베딩 + 학습 가능한 Positional Encoding (`[1, num_patches, 128]`)
  - **Pre-LN Transformer Encoder Block (`depth = 1`)**:
    - `LayerNorm → Multi-Head Self-Attention (d_model=128, num_heads=4, d_k=32)` + Residual Skip
    - `LayerNorm → FFN (128 → 256 → GELU → 128, mlp_ratio=2.0)` + Residual Skip
  - 선택적 3-FC Token Module (`use_channel_tokens=True`): `[SNR, Doppler, DelaySpread]` 스칼라를 패치별 6차원 토큰으로 매핑 (기본값 `False`: 블라인드 추론 ViT 변형)
  - 손실 함수: **MSE Loss** (Section III-B, Eq. 8)
- **5G NR SSB 적용**:
  - 기본 패치 크기 `patch_size = (10, 2)`: `(240, 4)`를 **`24 × 2 = 48`개 패치**로 균등 분할
  - 각 패치가 10 부반송파 × 2 OFDM 심볼의 공동 시간-주파수 상관을 포착하며, 출력 패치 차원이 `10 × 2 × 2 = 40`으로 **원본 논문의 출력 투영 차원(40)과 정확히 일치**
  - Early Fusion 입력 투영: `Linear(10 × 2 × in_channels → 128)`만 `in_channels`에 맞춰 동적 확장

```mermaid
flowchart LR
    X["Input [B, C_in, 240, 4]"] --> PE["Patchify (10x2 -> 48 patches) + Linear -> 128 + PosEmb"]
    PE --> LN1["LayerNorm -> MHSA (4 heads, d_k=32) + Skip"]
    LN1 --> LN2["LayerNorm -> FFN (128->256 GELU->128) + Skip"]
    LN2 --> OUT["Linear 128 -> 40 + Inverse Patchify"]
    OUT --> Y["Output [B, 2, 240, 4]"]
```

---

## 3. 모델 복잡도 실측 비교 (`profile_model_complexity` 기준)

[metrics.py](../src/eval/metrics.py)의 `profile_model_complexity()`(PyTorch forward hook 기반)로 실측한 1 SSB당 파라미터 수, MACs, FLOPs(`2 × MACs`) 비교입니다.

| 모델 | 입력 모드 (`in_channels` / `in_features`) | Parameters | MACs (per SSB) | FLOPs (per SSB) | 비고 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **ReEsNet** | Grid `C=3` (`single_ssb`) | **23,938** | 22,809,600 | 45,619,200 | 최소 파라미터 (240×4 전 구간 2D Conv) |
| **ReEsNet** | Grid `C=6` (`multi_burst`, diff 없음) | 24,370 | 23,224,320 | 46,448,640 | Early Fusion (+432 params) |
| **ReEsNet** | Grid `C=8` (`multi_burst`, 켤레곱 포함) | 24,658 | 23,500,800 | 47,001,600 | Early Fusion (+720 params) |
| **ReEsNet (Compact)** | Compact `C=2` (`60×3` DM-RS) | **23,538** | 4,429,440 | 8,858,880 | 60×3 백본 + ConvTranspose2d 업샘플링 |
| **YeDNN** | Grid `C=3` (`single_ssb`) | 1,828,190 | 1,825,400 | **3,650,800** | Grid 입력 중 최저 FLOPs |
| **YeDNN** | Grid `C=6` (`multi_burst`, diff 없음) | 3,268,190 | 3,265,400 | 6,530,800 | 입력 FC (`5760 → 500`) 확장 |
| **YeDNN** | Grid `C=8` (`multi_burst`, 켤레곱 포함) | 4,228,190 | 4,225,400 | 8,450,800 | 입력 FC (`7680 → 500`) 확장 |
| **YeDNN (Flat)** | Flat `288` (`144 RE`) | 532,190 | 529,400 | **1,058,800** | 전체 중 최저 FLOPs (실시간 이식 최적) |
| **YeDNN (Flat)** | Flat `796` (`398 RE`) | 786,190 | 783,400 | **1,566,800** | 398 RE 가상 파일럿 1D 벡터 |
| **CE-ViT** | Grid `C=3` (`single_ssb`, `patch 10×2`) | 151,592 | 6,905,856 | 13,811,712 | Grid ReEsNet 대비 **3.3× 낮은 FLOPs**, 전역 Attention |
| **CE-ViT** | Grid `C=6` (`multi_burst`, diff 없음) | 159,272 | 7,274,496 | 14,548,992 | Early Fusion (+7,680 params) |
| **CE-ViT** | Grid `C=8` (`multi_burst`, 켤레곱 포함) | 164,392 | 7,520,256 | 15,040,512 | Early Fusion (+12,800 params) |

---

## 4. 팩토리 및 사용 인터페이스 ([factory.py](../src/models/factory.py))

```python
from src.models.factory import build_model, mse_channel_loss, count_parameters

# single_ssb (in_channels=3) 또는 multi_burst with conjugate diff (in_channels=8)
model = build_model("ce_vit", in_channels=8)
pred = model(x)                       # x: [B, 8, 240, 4] -> pred: [B, 2, 240, 4]
loss = mse_channel_loss(pred, target) # target: [B, 2, 240, 4] (Full 960 RE MSE)
```

- 지원 모델 키 (`SUPPORTED_MODELS`): `"reesnet"`, `"yednn"`, `"ce_vit"`
- 모든 모델은 `tests/test_models.py`에서 `in_channels ∈ {3, 6, 8}`, `compact_input=True`, `input_mode="flat"`(`288/796`), `use_channel_tokens=True` 전 조합에 대해 순전파 출력 형상, 유한성, MSE Loss 및 역전파 그래디언트 흐름이 검증되었습니다.
