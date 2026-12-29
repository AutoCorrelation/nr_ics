# 실험 로드맵, 공정 비교 기준 및 참고 문헌

본 문서는 [AGENTS.md](../AGENTS.md)에서 분리된 **온디맨드 상세 문서**로, 단계별 실험 범위, 공정 비교 기준, 그리고 `references/` 내 논문 인덱스를 정리한다.

## 1. Phase 1 — Clean CSI @ 간단한 3GPP TDL

- **채널·환경 조건**: `1T1R (SISO)`, `OFDM 주파수 도메인(이상적 동기)`, `3GPP TDL (TDL-A~E, 3.5 GHz, 30 kHz SCS)`, 단일 고정 `PCI` ($v = \mathrm{PCI} \bmod 4$).
- **타겟 그리드**: PBCH 심볼 그리드(`240×3 = 720 RE`, 심볼 1~3) 또는 전체 SSB 그리드(`240×4 = 960 RE`, 심볼 0~3).
- **모델 및 손실**:
  - **A-MMSE**: `Global-token` 고정 필터 / `Shared` / `Per-sample` / `Hybrid` 모드, `MSE` 및 `Huber` loss 비교.
  - **RA-A-MMSE**: 배포 시점 랭크 $r$ 축소 $\mathbf{W}_{\mathrm{RA}} = \mathbf{A}\mathbf{B}^{\mathsf{T}}$.
- **공정 비교 대상**:
  - 경쟁 추정기: `LS`(+ 보간), `Plug-in/Mismatched 2D-LMMSE` (학습 구간 표본 공분산 기반), `1D-LMMSE`.
  - 이론적 하한 참고치: `Oracle LMMSE` (Per-frame / Population — 실용 경쟁 모델이 아닌 **Lower-bound Reference**로 명시).
- **평가 지표**: 타겟 그리드 전체 및 PBCH 432 RE 구간 NMSE, SNR mismatch 강건성, 추론 FLOPs/파라미터/메모리/런타임 트레이드오프.

## 2. Phase 2 — Noisy-Target 학습 및 실측 `NRdump` 확장

- **`Ridge-A-MMSE` (`arXiv:2608.15945v1`)**:
  - Clean CSI 없이 수신 파일럿과 Noisy 채널 샘플만으로 필터 Frobenius 정규화($\lambda \|\mathbf{W}_\theta\|_{\mathrm{F}}^2$) 및 고유값 클리핑 공분산 수축 Surrogate 타겟($\hat{\mathbf{h}}_{\mathrm{pre}}$)을 학습한다.
- **환경·데이터 확장**:
  - 다중 PCI ($v \in \{0, 1, 2, 3\}$), 다중 수신 안테나(`1T4R`), Time-domain 동기 오차(잔여 CFO/STO).
  - Read-Only `NRdump/` USRP B210 실측 SSB 데이터 평가로 확장 (후처리 규격은 [usrp_nrdump_spec.md](usrp_nrdump_spec.md) 참조).

## 3. 참고 문헌 인덱스 (`references/`, Read-Only)

- `2025_Attention_Aided_MMSE_for_OFDM_Channel_Estimation_md/`: A-MMSE 기본 개념 및 Two-Stage Attention + Huber/MSE 학습 (Asilomar 2025)
- `2026_Learning_MMSE_Filters_for_OFDM_Channel_Estimation_md/`: A-MMSE 정식 수식화, Global-token 선형 필터 추론, Rank-Adaptive `RA-A-MMSE`, 공분산 불일치(Covariance Mismatch) 및 Oracle LMMSE 하한 분석 (IEEE TWC 2026 / `arXiv:2506.00452`)
- `2026_Attention_Aided_MMSE_with_Ridge_Denoising_md/`: Clean CSI 없이 Noisy 관측만으로 학습하는 `Ridge-A-MMSE` (Frobenius 필터 페널티 + 고유값 클리핑 공분산 수축 Surrogate 타겟, `arXiv:2608.15945v1` — Phase 2 핵심 참조)
- `2024_Approaching_MMSE_Bound_Channel_Estimation_ML_md/`: PDP/SNR 불일치 환경의 ML 기반 LMMSE 보정 참조
- `2026_Efficient_Sim2Real_Deep_Learning_OFDM_CFO_Calibration_md/`: SDR 하드웨어(USRP B210 등) Sim2Real 보정 참조
- `2023_CE_ViT_Robust_Channel_Estimator_OFDM_md/`: CE-ViT 기반 OFDM 채널 추정기 참조 (로컬 보유)
- `NeurIPS-2021-mlp-mixer-an-all-mlp-architecture-for-vision-Paper.pdf`: MLP-Mixer 아키텍처 원본 PDF (로컬 보유)
