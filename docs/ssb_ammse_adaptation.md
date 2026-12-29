# SSB 비대칭 파일럿 적응 및 A-MMSE / RA-A-MMSE 모델 설계

본 문서는 [AGENTS.md](../AGENTS.md)에서 분리된 **온디맨드 상세 문서**로, `SSB / PBCH DM-RS` 환경에서의 `A-MMSE`, `RA-A-MMSE` 아키텍처 적응 규칙과 수식을 정리한다.

## 1. 핵심 패러다임 (Neural Filtering)

- [`TaeJun1999/Attention-aided-MMSE`](https://github.com/TaeJun1999/Attention-aided-MMSE.git) 및 `references/` 논문의 *Neural Filtering* 패러다임을 따른다.
- 추론 시 비선형 활성화 없이 **단일 행렬-벡터 곱** $\hat{\mathbf{h}} = \mathbf{W}\mathbf{r}_p$를 수행한다.
- 대상 문제는 5G NR 초기 접속(DL Sync) **SSB 내 PBCH DM-RS 채널 추정**이며, `PyTorch + Sionna 2.2+` 기반으로 구현·검증한다.

## 2. SSB 비대칭 파일럿 구조 적응 상세

- **원본 레포 기준**: `TaeJun1999/Attention-aided-MMSE`는 PDSCH Type-A DM-RS ($N=72, M=14, L=72$, 심볼당 균일 36 파일럿, $x_p=1$) 기준이다.
- **SSB PBCH DM-RS 기준 (3GPP TS 38.211)**: $N=240$, 타겟 심볼 $M \in \{3, 4\}$, $L=144$ (심볼 1·2·3에 각각 `60, 24, 60` 배치, 심볼 2 중앙 SSS 구간 제외, QPSK Gold 시퀀스, $v = \mathrm{PCI} \bmod 4$).
- **QPSK 역회전 파일럿 입력**:
  $$\mathbf{r}_p = \mathbf{D}_p^{\mathsf{H}}\mathbf{y}_p = \mathbf{h}_p + \bar{\mathbf{z}}_p \in \mathbb{C}^{144}$$
  알려진 파일럿 시퀀스를 역회전하여 입력한다.
- **Two-Stage Attention 헤드 구성**:
  - **Frequency MHA**: 임베딩 차원 $d_e = N = 240$, 헤드 수 $H_1$은 $240$의 약수(예: `60`, `48`, 또는 `24`).
  - **Temporal MHA**: 임베딩 차원 $d_p = NM \in \{720, 960\}$, 헤드 수 $H_2 = M \in \{3, 4\}$.
- **메모리 효율화 디코더**:
  - 원본 `AMMSE.py`의 $(2L \cdot NM) \to (2L \cdot NM)$ 완전 평탄화 Dense 방식을 $L=144, NM \in \{720, 960\}$에 그대로 적용하면 단일 층에 수백억 파라미터가 발생해 OOM이 일어난다.
  - 따라서 토큰별(token-wise) 또는 구조화된 `ResidualFC` 디코더 설계를 확인 후 사용한다.

## 3. 모델 구성 상세 (`src/models/`)

- **A-MMSE**:
  - `Two-Stage Attention Encoder` (`Frequency Encoder` + `Temporal Encoder`), 메모리 효율화 `ResidualFC` 디코더.
  - 필터 모드: `Global-token` / `Shared` / `Per-sample` / `Hybrid`.
  - 추출된 고정 선형 필터: $\mathbf{W}_{\mathrm{A\text{-}MMSE}} \in \mathbb{C}^{NM \times L}$.
- **RA-A-MMSE**:
  - 고정 $\mathbf{W}_{\mathrm{A\text{-}MMSE}}$ 기반 캐스케이드 $(\mathbf{U}_s, \mathbf{V}_s)$ 학습 및 SVD $\mathbf{W}_{\mathrm{RA}} = \mathbf{A}\mathbf{B}^{\mathsf{T}}$ 분해 (배포 시점 랭크 $r$ 축소).
- **Phase 2 확장 설계 원칙**:
  - `Ridge-A-MMSE` (`arXiv:2608.15945v1`) 및 향후 다중 PCI·다중 채널·Phase 2 확장이 가능하도록 그리드 크기 $N, M$, 파일럿 인덱스 $\mathcal{P}$, PCI 등을 설정 기반으로 주입하며 모델 내부에 매직 넘버를 하드코딩하지 않는다.
