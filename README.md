# NR ICS — Attention-Aided MMSE for 5G NR Initial-Access SSB / PBCH DM-RS Channel Estimation

**PyTorch CUDA + NVIDIA Sionna 2.2+ (`sionna.phy`)** 기반으로 5G NR 초기 접속(DL Sync) **SSB 내 PBCH DM-RS ($L=144$)** 채널 추정에 **Attention-Aided MMSE (A-MMSE)** (*Neural Filtering* 패러다임)를 적용·검증하는 실험 프레임워크입니다.

원본 구현([`TaeJun1999/Attention-aided-MMSE`](https://github.com/TaeJun1999/Attention-aided-MMSE.git))의 5G NR PDSCH Type-A DM-RS 실험을 5G NR 초기 접속 SSB/PBCH DM-RS 환경으로 이식하고, **Sionna 2.2+ GPU 3GPP 채널 생성 → PyTorch A-MMSE / RA-A-MMSE 학습 → 단일 선형 필터 추론 및 공정 Baseline 비교**까지 단일 GPU 파이프라인으로 통합합니다.

---

## 연구 배경 및 핵심 아이디어 (Neural Estimation → Neural Filtering)

기존 딥러닝 기반 OFDM 채널 추정기(ChannelNet, Channelformer 등)는 파일럿 관측값을 비선형 신경망에 통과시켜 채널을 직접 추정하는 **Neural Estimator** 방식을 취하기 때문에 추론 시 높은 연산량과 지연이 발생합니다. 반면 고전적 LMMSE는 비정상(Non-stationary) 환경에서 표본 공분산 불일치(Covariance Mismatch, $\Delta_{\mathrm{mis}}$)로 인한 성능 저하와 행렬 역변환 부담을 겪습니다.

본 프로젝트가 적용하는 **A-MMSE (Attention-Aided MMSE)**는 **Neural Filtering** 패러다임을 통해 두 접근의 장점을 결합합니다.

- **학습 단계 (Two-Stage Attention Encoder + ResFC Decoder)**:
  - QPSK Gold 시퀀스로 역회전(De-rotation)된 수신 파일럿 $\mathbf{r}_p = \mathbf{D}_p^{\mathsf{H}}\mathbf{y}_p = \mathbf{h}_p + \bar{\mathbf{z}}_p \in \mathbb{C}^{L}$를 실수/허수 $2L$ 토큰으로 구성합니다.
  - WSSUS 채널의 Kronecker 분리 공분산 구조($\mathbf{R}_{\mathrm{full}} \approx \mathbf{R}_f \otimes \mathbf{R}_t$)를 귀납 편향(Inductive Bias)으로 활용하는 **Frequency Encoder → Temporal Encoder**를 거쳐, **Residual FC Decoder**로 선형 필터 $\mathbf{W}_{\mathrm{A\text{-}MMSE}} \in \mathbb{C}^{NM \times L}$을 생성합니다(기본 Global-token 고정 필터 모드 및 Shared / Per-sample / Hybrid 모드 지원).
- **추론 단계 (비선형 연산 없는 단일 선형 곱)**:
  - 학습이 완료된 후 추론 시에는 어떠한 비선형 활성화 함수도 거치지 않고 **단일 행렬-벡터 곱**으로 전체 타겟 그리드 채널을 복원합니다:
    $$\mathrm{vec}(\hat{\mathbf{H}}_{\mathrm{A\text{-}MMSE}}) = \mathbf{W}_{\mathrm{A\text{-}MMSE}} \, \mathbf{r}_p$$
  - LMMSE와 동일한 선형 추론 복잡도($O(NML)$)를 유지하면서도 데이터 기반으로 비정상 채널 통계를 학습하여 공분산 불일치를 극복합니다.
- **RA-A-MMSE (Rank-Adaptive Deployment)**:
  - 단말(UE)의 메모리·연산 제약에 맞춰 학습된 고정 필터 $\mathbf{W}_{\mathrm{A\text{-}MMSE}}$를 그대로 둔 채 캐스케이드 저랭크 행렬 $(\mathbf{U}_s, \mathbf{V}_s)$만 추가 학습하고, SVD를 통해 $\mathbf{W}_{\mathrm{RA}} = \mathbf{A}\mathbf{B}^{\mathsf{T}}$ ($\mathbf{A} \in \mathbb{C}^{NM \times r}, \mathbf{B} \in \mathbb{C}^{L \times r}, r \le L$)로 분해합니다.
  - 배포 시 2단계 선형 곱 $\mathbf{A}(\mathbf{B}^{\mathsf{T}}\mathbf{r}_p)$를 수행하여 추론 연산량을 약 $\frac{NMr + Lr}{NML}$ 비율로 절감합니다.

---

## 원본 A-MMSE (PDSCH) vs 본 실험 (5G NR 초기 접속 SSB / PBCH DM-RS)

| 비교 항목 | 원본 A-MMSE (`TaeJun1999/Attention-aided-MMSE`) | 본 프로젝트 (5G NR 초기 접속 SSB / PBCH DM-RS) |
| :--- | :--- | :--- |
| **물리 채널 / 타겟 그리드** | PDSCH 6 RB × 1 Slot (`72 × 14 = 1,008 RE`) | **SSB 20 RB (`240 × 3 = 720 RE` PBCH 심볼 구간 또는 `240 × 4 = 960 RE` 전체 SSB)** |
| **파일럿 배치 및 시퀀스** | Type-A DM-RS comb-2 균일 배치 (`36 × 2 = 72 RE`, $x_p = 1$) | **TS 38.211 PBCH DM-RS 비대칭 배치 (`60 + 24 + 60 = 144 RE`, 심볼 2 중앙 SSS 구간 제외, QPSK Gold 시퀀스 + $v = \mathrm{PCI} \bmod 4$)** |
| **모델 입력** | $\mathbf{y}_p \in \mathbb{C}^{72}$ | **QPSK 역회전 파일럿 $\mathbf{r}_p = \mathbf{D}_p^{\mathsf{H}}\mathbf{y}_p \in \mathbb{C}^{144}$** (Phase 1: 단일 고정 PCI) |
| **Two-Stage Encoder 차원** | Stage 1: $d_e=72, H_1=36$<br>Stage 2: $d_p=1008, H_2=14$ | **Stage 1: $d_e=240$, $H_1 \mid 240$ (예: 60 / 48 / 24)**<br>**Stage 2: $d_p \in \{720, 960\}$, $H_2 = M \in \{3, 4\}$** |
| **프레임워크 및 데이터** | TensorFlow 2 (`tf_keras`) + 사전 생성 `.mat` 파일 | **PyTorch 2.9 CUDA + NVIDIA Sionna 2.2+ (`sionna.phy`) GPU-Native 파이프라인** |

> [!NOTE]
> 3GPP TS 38.211 기준 1개의 SSB(`240 × 4 = 960 RE`)는 `127 PSS (심볼 0)` + `127 SSS (심볼 2)` + `144 PBCH DM-RS (심볼 1: 60, 심볼 2: 24, 심볼 3: 60)` + `432 PBCH 데이터` + `130 Guard/Null`로 구성됩니다.

---

## 단계별 실험 로드맵

### Phase 1 — Clean CSI 기반 A-MMSE & RA-A-MMSE @ 3GPP TDL (현재 집중 범위)

- **채널 환경**: `1T1R (SISO)`, `OFDM 주파수 도메인(이상적 동기)`, `3GPP TDL (TDL-A ~ TDL-E)` ($f_c = 3.5\text{ GHz}$, $\mathrm{SCS} = 30\text{ kHz}$), 고정 `PCI` ($v = \mathrm{PCI} \bmod 4$).
- **학습 및 분할**: 시간순 Test 분리 기반 Zero-Leakage 분할(예: 연속 프레임 시퀀스 중 후반 Test 분리, Train/Val/Test 간 채널 실현 격리), MSE 및 Huber loss 비교, Global-token 고정 필터 / Per-sample 동적 필터 / RA-A-MMSE ($r$별 50%, 25%, 10% 랭크) 평가.
- **공정 비교 Baseline & 평가 지표**:
  - **경쟁 Baseline**: `LS`(+ 보간), `Plug-in/Mismatched 2D-LMMSE` (학습 구간 표본 공분산 기반), `1D-LMMSE`
  - **이론적 하한 Reference**: `Oracle LMMSE` (테스트 프레임/모집단 참 공분산 기반 Lower-bound Reference — 실용 경쟁 모델이 아님)
  - **지표**: 타겟 그리드 전체(`720`/`960 RE`) 및 PBCH 데이터(`432 RE`) 구간 NMSE, SNR mismatch 강건성, 추론 FLOPs·메모리·런타임 트레이드오프.

### Phase 2 — Clean-Label-Free `Ridge-A-MMSE` 및 실측 `NRdump` 확장 (향후 로드맵)

- **Ridge-A-MMSE (`arXiv:2608.15945v1`)**: Clean CSI 라벨 없이 수신 파일럿과 Noisy 채널 관측만으로 필터 Frobenius 페널티($\lambda \|\mathbf{W}_\theta\|_{\mathrm{F}}^2$) 및 고유값 클리핑 공분산 수축 Surrogate 타겟($\hat{\mathbf{h}}_{\mathrm{pre}}$) 학습.
- **현실 환경 일반화**: 다중 PCI ($v \in \{0, 1, 2, 3\}$), 다중 수신 안테나(`1T4R` SIMO), Time-domain 동기 오차(잔여 CFO/STO), 그리고 **Read-Only** `NRdump/` USRP B210 실측 SSB 캡처 평가로 확장.

---

## 참고 문헌 및 오픈소스 (`references/`)

- **원본 공식 저장소**: [`https://github.com/TaeJun1999/Attention-aided-MMSE.git`](https://github.com/TaeJun1999/Attention-aided-MMSE.git)
- **로컬 참조 논문 (`references/`, Read-Only)**:
  1. [2025_Attention_Aided_MMSE_for_OFDM_Channel_Estimation.md](file:///C:/Users/i2coinslab/orca/nr_ics/references/2025_Attention_Aided_MMSE_for_OFDM_Channel_Estimation_md/2025_Attention_Aided_MMSE_for_OFDM_Channel_Estimation.md) — Asilomar 2025, Two-Stage Attention 기반 Neural Filtering 및 Huber vs MSE 손실 분석
  2. [2026_Learning_MMSE_Filters_for_OFDM_Channel_Estimation.md](file:///C:/Users/i2coinslab/orca/nr_ics/references/2026_Learning_MMSE_Filters_for_OFDM_Channel_Estimation_md/2026_Learning_MMSE_Filters_for_OFDM_Channel_Estimation.md) — IEEE TWC 2026 (`arXiv:2506.00452`), A-MMSE 정식화, Global-token 고정 필터, `RA-A-MMSE`, 공분산 불일치($\Delta_{\mathrm{mis}}$) 및 Oracle 하한 분석
  3. [2026_Attention_Aided_MMSE_with_Ridge_Denoising.md](file:///C:/Users/i2coinslab/orca/nr_ics/references/2026_Attention_Aided_MMSE_with_Ridge_Denoising_md/2026_Attention_Aided_MMSE_with_Ridge_Denoising.md) — `arXiv:2608.15945v1`, Phase 2 Clean-label-free `Ridge-A-MMSE`
  4. [2024_Approaching_MMSE_Bound_Channel_Estimation_ML.md](file:///C:/Users/i2coinslab/orca/nr_ics/references/2024_Approaching_MMSE_Bound_Channel_Estimation_ML_md/2024_Approaching_MMSE_Bound_Channel_Estimation_ML.md) — 비이상적 PDP/SNR 환경의 LMMSE ML 보정 참조
  5. [2026_Efficient_Sim2Real_Deep_Learning_OFDM_CFO_Calibration.md](file:///C:/Users/i2coinslab/orca/nr_ics/references/2026_Efficient_Sim2Real_Deep_Learning_OFDM_CFO_Calibration_md/2026_Efficient_Sim2Real_Deep_Learning_OFDM_CFO_Calibration.md) — Phase 2 SDR(USRP B210) Sim2Real 보정 참조

---

## 디렉터리 구조 (계획 아키텍처)

```text
nr_ics/
├── NRdump/                 # [Read-Only] USRP B210 실측 40ms 기지국 SSB 캡처 (Phase 2)
├── references/             # [Read-Only] A-MMSE, RA-A-MMSE, Ridge-A-MMSE 등 참고 논문 및 Figure
├── configs/                # 실험·채널·모델·SNR 설정 JSON (예: tdl_3p5g_1t1r_ammse.json)
├── data/                   # Git 제외 (raw, interim, processed) — 생성 채널 및 캐시
├── models/                 # A-MMSE 체크포인트, 추출 필터 W_AMMSE, RA-A-MMSE (A, B) 저장
├── notebooks/              # EDA 및 어텐션 맵·필터 시각화 노트북
├── reports/                # NMSE·FLOPs·SNR mismatch CSV/JSON 리포트 및 figures/
├── src/
│   ├── utils/              # seed(42), PyTorch CUDA / Sionna cuda:0 디바이스, 설정, 로깅
│   ├── standard/           # TS 38.211 SSB (240×4), PBCH (432), PBCH DM-RS (144) 및 역회전
│   ├── data/               # Sionna 2.2+ GPU 3GPP TDL 채널 생성 및 Zero-Leakage 분할
│   ├── baselines/          # LS, Plug-in/Mismatched 2D-LMMSE, 1D-LMMSE, Oracle LMMSE (Reference)
│   ├── models/             # PyTorch A-MMSE, RA-A-MMSE (Phase 2: Ridge-A-MMSE)
│   └── eval/               # NMSE (전체/PBCH), FLOPs/파라미터, SNR mismatch 평가 엔진
├── scripts/                # CLI 진입점 (Phase 1 구현 대상: train_ammse.py, train_ra.py, evaluate.py)
├── tests/                  # pytest 단위·통합 테스트 스위트
├── AGENTS.md
└── pyproject.toml
```

---

## 환경 구성 및 실행 (`uv` + PyTorch CUDA + Sionna 2.2+)

본 저장소는 TensorFlow/Keras를 사용하지 않으며, `.venv`는 **Python 3.11 + PyTorch 2.9 (CUDA 12.8) + Sionna 2.2.1** 환경으로 구성됩니다.

### 1. Python 환경 동기화

```powershell
uv sync --python 3.11
```

### 2. 전체 테스트 실행 (Phase 1 코드 구현 후)

```powershell
.\.venv\Scripts\pytest.exe -v
```

### 3. Phase 1 CLI 실행 블루프린트 (구현 예정)

```powershell
# 1) 3GPP TDL 기반 Clean-CSI A-MMSE 학습 및 고정 선형 필터 W_AMMSE 추출
.\.venv\Scripts\python.exe scripts/train_ammse.py --config configs/tdl_3p5g_1t1r_ammse.json

# 2) 학습된 W_AMMSE 기반 RA-A-MMSE 저랭크 인자 (A, B) 학습 및 SVD 분해
.\.venv\Scripts\python.exe scripts/train_ra.py --w-ammse models/w_ammse.pt --ranks 72 36 18

# 3) LS / Plug-in LMMSE / 1D-LMMSE / Oracle LMMSE(Reference) 대비 SNR sweep 및 mismatch 평가
.\.venv\Scripts\python.exe scripts/evaluate.py --config configs/tdl_3p5g_1t1r_ammse.json
```
