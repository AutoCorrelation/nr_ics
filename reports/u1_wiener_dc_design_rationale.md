# `U1WienerDC` 설계 원리 보고서: 해결하려는 문제와 모델 구조 매핑

본 문서는 5G NR 초기 접속(DL Sync) **SSB PBCH DM-RS(`240×3 = 720 RE`, 파일럿 `60+24+60 = 144 RE`, Multi-PCI $v = \mathrm{PCI} \bmod 4$)** 채널 추정에서 **`U1WienerDC`** ([delay_ce.py](file:///c:/workspace/nr_ics/src/models/delay_ce.py))가 **어떤 물리적·통계적·시스템적 문제를 진단했고**, **각 문제를 어떤 수학적 구조와 연산 모듈로 해결했는지**를 코드와 실측 수치로 1:1 정리합니다.

> **공정성 전제**: 추론 시 모델은 오직 `(r_p, pci)`만 입력받습니다. 실제 $\sigma^2$(SNR), STO, CFO, 시나리오 라벨(TDL-B/TDL-D)은 전혀 사용하지 않으며, 단일 가중치 1개로 `-8 ~ +20 dB` 및 NLOS/LOS 혼합 환경을 동시에 처리합니다.

---

## 1. 요약: 7대 핵심 문제 ↔ `U1WienerDC` 구조 1:1 매핑

| # | 문제 (기존 방식이 무너지는 지점) | `U1WienerDC`의 해결 구조 | 구현 위치 | 정량적 효과 / Ablation 근거 |
| :---: | :--- | :--- | :--- | :--- |
| **1** | 프레임별 랜덤 **Residual STO(`±4 samp`) / CFO(`±350 Hz`)** → 공분산이 뭉개지고 OOD에서 폭주 | **3-심볼 144-파일럿 Bounded-CFO Periodogram + Soft-Gated 선위상 정렬 & 역보상** | [delay_ce.py#L291-L407](file:///c:/workspace/nr_ics/src/models/delay_ce.py#L291-L407), [#L1125-L1228](file:///c:/workspace/nr_ics/src/models/delay_ce.py#L1125-L1228) | TDL-D `-8 dB` STO MAE `0.228 → 0.173 samp`; OOD(`±8 / ±700 Hz`, 20 dB) 열화 **`+0.11~+0.15 dB`** (vs `Sample 2D-LMMSE` `+13.95 / +17.45 dB`) |
| **2** | **`PCI mod 4`($v \in \{0..3\}$) 시프트 혼재** & 패치 기반 **RB 경계 불연속** | **`k_rel = k - v` 엄밀 $v$-불변 지연 부분공간**(`F0, F1, G0, G1` 단일화) + 전역 연속 푸리에 합성 `F_syn[v]` | [delay_ce.py#L40-L163](file:///c:/workspace/nr_ics/src/models/delay_ce.py#L40-L163), [#L1263-L1285](file:///c:/workspace/nr_ics/src/models/delay_ce.py#L1263-L1285) | `v` 오차 `< 1e-13`; `D=40` 표현력 `-133.1 dB`; TDL-B 20 dB RB-edge gap **`0.329 dB`** (vs `Oracle` `0.333`, `Spectral-12x3` `1.362`) |
| **3** | 심볼 2 중앙 **128-SC SSS 홀**(`60+24+60` 비대칭 DM-RS) & 반복 중 측정 정합성 붕괴 | **Analytic HQS Data-Consistency** (`(G_m + \mu I)^{-1}` 폐쇄형 해 + 심볼 1·3 prior 블렌딩 + 파일럿 잔차 `u`) | [delay_ce.py#L225-L289](file:///c:/workspace/nr_ics/src/models/delay_ce.py#L225-L289), [#L597-L648](file:///c:/workspace/nr_ics/src/models/delay_ce.py#L597-L648) | `Abl_B1_no_dc` 대비 20 dB SSS-홀 **`+2.18 / +2.49 dB`** 방어; `Pareto`는 `Oracle_STO_CFO_Cond` 대비 **`-1.02 / -0.77 dB`** 우위 |
| **4** | 복소 위상 회전(**`U(1)`**)·USRP AGC 이득 변동(**`R_+`**) 시 대칭성 붕괴 & 실수망 파라미터 낭비 | **2-경로 엄밀 등변 설계**: RMS 정규화 + **Zero-Bias 복소 Conv/Linear** + **38+C차원 `U(1)`-불변 실수 게이트** | [delay_ce.py#L413-L590](file:///c:/workspace/nr_ics/src/models/delay_ce.py#L413-L590), [#L688-L751](file:///c:/workspace/nr_ics/src/models/delay_ce.py#L688-L751) | C-mirror 검증: `4096×` 스케일 오차 **`0.000e+00`**, `U(1)` 오차 **`6.336e-07`** |
| **5** | **단일 가중치 28 dB SNR 범위(`-8..20 dB`)** + TDL-B/D 블라인드 적응 & 선형 Oracle 한계 | **128-pt Hann 잡음 꼬리 분산(`noise_hat`)** + **12차원 `ctx`** + 비선형 **지연-희소 Wiener 게이트** | [delay_ce.py#L305-L405](file:///c:/workspace/nr_ics/src/models/delay_ce.py#L305-L405), [#L658-L751](file:///c:/workspace/nr_ics/src/models/delay_ce.py#L658-L751) | `noise_hat` MAE `0.61 dB`; **`Oracle_TestPop2D` 9/9 추월**; `Oracle_STO_CFO_Cond` TDL-B `2~20 dB`·TDL-D `10~20 dB` 추월 |
| **6** | Stage-1 저SNR(**`-8 dB`**) 경계 수축 바이어스(10~13% under-shrinkage) | **패딩 학습 범위 `[-11, +23] dB`** + **Bayes-비편향 SNR-정규화 선형 MSE 손실** | [train_final_oracle_ce_models.py#L120-L134](file:///c:/workspace/nr_ics/scripts/train_final_oracle_ce_models.py#L120-L134) | `Pareto_L` 기준 Stage-1 `B1` 대비 TDL-B `-8 dB` **`+0.31 dB`**, `20 dB` **`+0.22 dB`** 동시 개선 |
| **7** | 20-RB(`720 RE`) 차원 폭발과 **OAI 실시간 연산·메모리 예산** | **지연 부분공간 압축(`720 → D=36/40`)** + **저랭크 고유분해 HQS(`eig_tol=1e-8`)** + DW/PW 분리 Conv | [delay_ce.py#L84-L98](file:///c:/workspace/nr_ics/src/models/delay_ce.py#L84-L98), [nr_ssb_delay_ce.c](file:///c:/workspace/nr_ics/c_port/src/nr_ssb_delay_ce.c) | **`OAI-Lite`**: `9,094 params`, **`1.226M FLOPs`**, `341.7 KB .bin`, zero-malloc C11 (기존 `phase_equiv` 대비 **23× 경량**) |

---

## 2. End-to-End 아키텍처 흐름도 및 텐서 차원

```mermaid
flowchart TD
    IN["Input: r_p (B, 144) complex64, pci (B,)"] --> RMS["1. R_+ RMS Normalize<br/>rms = sqrt(mean(|r_p|^2) + 1e-12)<br/>rp_norm = r_p / rms"]
    RMS --> FE["2. Blind Coherent Front-End (U(1) & R_+ invariant)<br/>128-pt Hann noise_hat + 3-sym 5-CFO 256-pt Periodogram<br/>-> ctx (12,), noise_hat (1,), tau_peak, omega_t_peak"]
    FE --> ALIGN["Soft-Gated Phase Align<br/>(g_f, g_t) = sigmoid(align_gate_net(ctx))<br/>rp_al = rp_norm * exp(j*(2pi/512*tau_eff*k_rel - omega_eff*m_rel))"]
    ALIGN --> INIT["3. v-Invariant MF Projection & Low-Rank Eigen-HQS Init<br/>g_mf = [F0^H rp0, F1^H rp1, F0^H rp2] : (B, D, 3)<br/>e0,e1,e2 = Q_r^H g_mf ; g_0 = fast_init_hqs(e, mu0, mu1)<br/>Z_0 = ComplexLinearNoBias([g_mf, g_0]) : (B, C, D)"]
    INIT --> BLK["4. U1WienerDCBlock x L (L=2 OAI-Lite / L=4 Pareto)<br/>(a) AnalyticHQSDC -> g_dc (B,D,3), u = g_mf - G g_cur<br/>(b) Complex Path (bias=0): RMS -> DW(k=5,d=1)+DW(k=5,d=2) -> PW<br/>(c) Real Wiener Gate Path: 38+C U(1)-inv -> DelayInvariantConvNet -> w_z, s_dc<br/>g_next = g_dc * s_dc + ComplexLinearNoBias(Z_next)"]
    BLK --> SYN["5. Exact v-Synthesis: F_syn[v] (240, D)<br/>H_d[b] = F_syn[v_b] @ g_L[b] : (B, 240, 3)"]
    SYN --> OUT["6. Phase Re-modulation & RMS Restore<br/>H_pred = H_d * exp(-j*phase_out) * rms<br/>Output: vec(H_pred) (B, 720) complex64"]
```

### 단계별 텐서·연산량 요약 (`OAI-Lite C16` vs `Pareto-M`)

| 단계 | 출력 텐서 | `OAI-Lite C16` (`D=36, L=2, C=16`) | `Pareto-M` (`D=40, L=4, C=24`) |
| :--- | :---: | :---: | :---: |
| ① Front-End + Init (`fe`) | `ctx (12,)`, `g_0 (D, 3)`, `Z_0 (C, D)` | `0.162M` (13.2%) | `0.194M` (5.2%) |
| ② `U1WienerDCBlock × L` (`bb`) | `g_L (D, 3)`, `Z_L (C, D)` | `0.850M` (69.3%) | `3.322M` (88.5%) |
| ③ `F_syn[v]` 합성·역보상·RMS (`syn`) | `H_hat (720,)` | `0.215M` (17.5%) | `0.238M` (6.3%) |
| **합계** | — | **`1.226M FLOPs` / `9,094 params`** | **`3.753M FLOPs` / `30,904 params`** |

---

## 3. 문제별 심층 해부: 진단 → 설계 → 코드 → 실증

### 문제 1. 프레임별 랜덤 Residual STO / CFO와 OOD 2× 동기 스트레스

- **진단**:
  - USRP n78 Step 1 환경에서는 PSS/SSS 동기화 이후에도 프레임마다 독립적인 잔여 오차 `STO ∈ [-4, +4] samples`(±260.42 ns), `CFO ∈ [-350, +350] Hz`(±4.2°/sym)가 남아 있습니다.
  - 이는 주파수축에 선형 위상 기울기 $e^{-j 2\pi k \tau / N_{\mathrm{FFT}}}$, 시간축에 $e^{j m \omega}$ 회전을 곱합니다. 고정 공분산 기반 `Sample 2D-LMMSE`나 단순 CNN은 이 위상 회전을 평균 내면서 지연 확산이 인위적으로 부풀려지고, 학습 범위 밖(OOD `±8 samp / ±700 Hz`)에서 **치명적으로 붕괴**합니다.
- **설계 해법** (`extract_blind_delay_context`, `align_gate_net`):
  1. **Bounded 256-pt (0.5-sample 해상도) 3-심볼 Coherent Periodogram**:
     - 물리적으로 가능한 지연 창 `tau ∈ [-8.5, +12.0] samples`와 5개 CFO 가설 `ω ∈ {-16, -8, 0, +8, +16}°/sym`에 대해 144개 파일럿 전체(Sym 1/2/3)를 코히런트 합산합니다:
       $$P(\tau, \omega) = \left|Z_0(\tau) e^{j\omega} + Z_1(\tau) + Z_2(\tau) e^{-j\omega}\right|^2$$
     - 로그 포물선 보간으로 서브샘플 `tau_peak`, `Z_2 * Z_0^*` 위상에서 `omega_t_peak`를 추출합니다.
  2. **신뢰도 기반 Soft-Gated 정렬**:
     - 저SNR(`-8 dB`)에서는 잡음 피크에 속아 억지로 정렬하면 오히려 채널이 망가집니다. 따라서 `ctx`를 입력받는 `align_gate_net`이 정렬 강도 $(g_f, g_t) = \sigma(\text{MLP}(\text{ctx})) \in (0, 1)^2$를 자동 학습해, 앞단에서 $\tau_{\text{eff}} = g_f \hat{\tau}$, $\omega_{\text{eff}} = g_t \hat{\omega}$만큼 정렬하고 **출력단에서 정확히 반대 부호로 역보상**합니다.
- **실증 근거**:
  - 2-심볼 → 3-심볼 Periodogram 확장으로 TDL-D `-8 dB` STO MAE가 **`0.228 → 0.173 samp`**, 아웃라이어(`>1 samp`)가 `0.5% → 0.2%`로 감소.
  - 학습된 게이트(SNR 정보 없이 `noise_hat`만으로 자동 적응, [stage2_sizing_sweep.json](file:///c:/workspace/nr_ics/reports/stage2_sizing_sweep.json)):

    | 조건 | `g_f` (STO 정렬 게이트) | `g_t` (CFO 정렬 게이트) | `noise_hat` |
    | :--- | :---: | :---: | :---: |
    | TDL-B / D `-8 dB` | `0.306 / 0.459` | `0.064 / 0.083` | `0.861 / 0.862` |
    | TDL-B / D `0 dB` | `0.699 / 0.899` | `0.253 / 0.311` | `0.494 / 0.493` |
    | TDL-B / D `+20 dB` | **`0.888 / 0.980`** | **`0.900 / 0.872`** | `0.010 / 0.010` |

  - **OOD 동기 스트레스 (`±8 samp / ±700 Hz`, 20 dB)** ([final_oracle_ce_9snr_eval.json](file:///c:/workspace/nr_ics/reports/final_oracle_ce_9snr_eval.json)):
    - `Sample 2D-LMMSE`: `+13.95 dB` (TDL-B), `+17.45 dB` (TDL-D) 폭락
    - `Saved_spectral_delay_12x3`: `+12.32 dB` (TDL-B), `+16.56 dB` (TDL-D) 폭락
    - **`U1WienerDC-OAI-Lite`**: **`+0.15 / +0.15 dB`**
    - **`U1WienerDC-Pareto`**: **`+0.12 / +0.11 dB`** (OOD 20 dB에서 `Oracle_STO_CFO_Cond`까지 `-0.44 / -0.34 dB` 추월)

---

### 문제 2. `PCI mod 4` ($v \in \{0,1,2,3\}$) 시프트 혼재 및 RB 경계 블록 아티팩트

- **진단**:
  - 3GPP TS 38.211 PBCH DM-RS(Comb-4)는 `k = 4n + v`로 이동하므로, 고정 그리드 모델(`2D-LMMSE`, `A-MMSE`, `PatchMixer`)은 4가지 패턴을 섞어 학습하거나 필터/가중치를 4배로 쪼개야 합니다.
  - 또한 `12-SC` RB 패치 단위 모델(`Spectral-Delay-12x3`)은 패치 경계에서 보간 불연속이 발생해 20 dB에서 RB 경계 오차가 내부보다 `1.36 dB` 높았습니다.
- **설계 해법** (`DelaySubspaceOperators.__init__`, Step 5 synthesis):
  - 상대 주파수 좌표 **`k_rel = k - v`** 를 도입하면, 파일럿 위치가 모든 $v \in \{0,1,2,3\}$에 대해 `k_rel = 4n`으로 완전히 동일해집니다.
    $$[\mathbf{F}_0]_{n, d} = e^{-j \frac{2\pi}{N_{\mathrm{FFT}}} (4n) d}, \qquad [\mathbf{F}_1]_{n, d} = e^{-j \frac{2\pi}{N_{\mathrm{FFT}}} (4n) d}\Big|_{n \in [0..11] \cup [48..59]}$$
  - 따라서 **전방 행렬 `F0 (60×D)`, `F1 (24×D)`와 Gram 행렬 `G0, G1`, 고유분해 `(Q_r, lam_r)`가 모두 PCI에 100% 불변**합니다 (`< 1e-13`).
  - 모델 내부 전체가 단일 $v$-불변 지연 부분공간(`g ∈ C^{D×3}`)에서 동작하고, 오직 마지막 합성 행렬 `F_syn[v] (240×D)`만 `v = pci % 4`를 조회해 전체 `240 SC`를 연속 푸리에 기저로 한 번에 복원합니다.
- **실증 근거**:
  - `D = 40` (`d ∈ [-8, +32)`)만으로 TDL-B/D 표현 오차 **`-133.1 dB`** (ID), **`-120.7 dB`** (OOD `±8`).
  - **20 dB RB-Edge Gap** (TDL-B / TDL-D): `Saved_spectral_delay_12x3` **`1.362 / 1.188 dB`** → **`U1WienerDC-Pareto` `0.329 / 0.113 dB`** (`Oracle_STO_CFO_Cond` `0.333 / 0.106 dB`와 동일 수준).

---

### 문제 3. 심볼 2 중앙 128-SC SSS 홀 (`60+24+60` 비대칭 DM-RS) & 측정 정합성 붕괴

- **진단**:
  - 심볼 2의 중앙 144 SC(`k = 48..191`, SSS 127 + guard 17)에는 PBCH DM-RS가 전혀 없습니다.
  - 심볼 2 단독 지연 행렬 `G1 = F1^H F1 / 24`는 심각하게 ill-conditioned하며, 일반 Conv/MLP 레이어가 반복될수록 실제 관측된 144개 파일럿(`r_p`)과의 물리적 정합성(Data Consistency)이 서서히 흐려집니다.
- **설계 해법** (`AnalyticHQSDC`, `fast_init_hqs`, `fast_hqs_and_residual`):
  - 매 층마다 현재 지연 추정 `g_cur`를 파일럿 관측 `g_mf`에 정합시키는 **해석적 HQS(Half-Quadratic Splitting) 근위 연산자**를 닫힌 형태로 풉니다:
    $$\mathbf{g}_m^{\mathrm{dc}} = (\mathbf{G}_m + \mu_m \mathbf{I})^{-1}(\mathbf{g}_m^{\mathrm{mf}} + \mu_m \mathbf{g}_m^{\mathrm{prior}}), \qquad \mathbf{u}_m = \mathbf{g}_m^{\mathrm{mf}} - \mathbf{G}_m \mathbf{g}_m^{\mathrm{cur}}$$
  - 정규화 계수 $\mu_m = \mathrm{softplus}(\mathrm{MLP}(\mathrm{ctx})) \cdot \max(\hat{\sigma}^2, 10^{-4}) + 10^{-4}$는 잡음 분산에 자동 비례합니다.
  - **심볼 2 SSS 홀 보강**: 심볼 2의 prior에 학습된 블렌딩 계수 $b = \sigma(\cdot)$로 심볼 1·3의 정합된 지연 상태를 주입합니다:
    $$\mathbf{g}_1^{\mathrm{prior}} = (1 - b)\,\mathbf{g}_1^{\mathrm{cur}} + b \cdot \frac{1}{2}(\mathbf{g}_0^{\mathrm{dc}} + \mathbf{g}_2^{\mathrm{dc}})$$
  - 파일럿 잔차 `u`를 함께 복소 Conv와 실수 게이트 양쪽에 전달해 "관측과 아직 안 맞는 지연 성분"을 신경망이 명시적으로 보정하게 합니다.
- **실증 근거**:
  - Stage-1 Ablation에서 `AnalyticHQSDC`만 제거한 `Abl_B1_no_dc`는 **20 dB SSS-홀 NMSE가 `+2.18 dB` (TDL-B: `-31.10 → -28.92`), `+2.49 dB` (TDL-D: `-31.91 → -29.42`) 급락**.
  - Stage-2 `U1WienerDC-Pareto`의 20 dB SSS-홀 NMSE는 TDL-B **`-31.49 dB`**, TDL-D **`-32.30 dB`** 로 **`Oracle_STO_CFO_Cond` (`-30.47 / -31.53 dB`)를 `-1.02 / -0.77 dB` 추월**.

---

### 문제 4. 복소 위상(`U(1)`) · USRP AGC 이득(`R_+`) 대칭성 파괴

- **진단**:
  - 무선 채널의 물리 법칙은 임의 전역 위상 회전 $e^{j\phi} \in U(1)$ 및 임의 수신 이득(AGC) 스케일 $s \in \mathbb{R}_+$에 대해 정확히 등변($f(s e^{j\phi} \mathbf{r}_p) = s e^{j\phi} f(\mathbf{r}_p)$)이어야 합니다.
  - Bias가 있거나 실수/허수부를 따로 비선형 활성화(ReLU/GELU/LayerNorm)하는 일반 신경망은 이 대칭성을 깨뜨려, **동일 채널을 모든 위상·진폭으로 외워야 하므로 파라미터와 데이터가 수십 배 낭비**되고 USRP RX Gain 변경 시 출력이 무너집니다.
- **설계 해법 (엄밀 2-경로 Equivariant/Invariant 분리)**:
  1. **`R_+` 스케일 등변**: 입력을 단일 스칼라 `rms = sqrt(mean(|r_p|^2) + 1e-12)`로 나누고 최종 출력에 `rms`를 다시 곱합니다 (`NRdump` 실측 후처리 규격과 동일 — 개별 RE 정규화 금지).
  2. **복소 등변 경로 (`ComplexLinearNoBias`, `ComplexConv1dNoBias`, `complex_rms_norm`)**:
     - 모든 복소 선형/1D Conv에 **`bias = False`**, `y_r = W_r x_r - W_i x_i`, `y_i = W_i x_r + W_r x_i`를 적용하고 정규화도 복소 크기 평균(`rsqrt(mean(|z|^2)+eps)`)만 사용합니다.
     - 어떤 복소 상수 $e^{j\phi}$를 곱해도 선형 교환 법칙이 성립해 오차 없이 통과합니다.
  3. **실수 `U(1)`-불변 게이트 경로 (`extract_delay_invariants`, `DelayInvariantConvNet`)**:
     - 비선형 활성화(`LeakyReLU`, `tanh`)와 Wiener 수축 이득 결정은 **절대 위상이 완전히 소거된 38+C차원 실수 특징**만 봅니다:
       - 크기/로그 크기: `|g_cur|(3), |g_dc|(3), |u|(3), log(|g_dc|+1e-4)(3)` = 12ch
       - 심볼간 Hermitian 교차곱(`g_a * g_b^*`): raw Re/Im(6) + power-normalized Re/Im(6) = 12ch *(CFO/도플러 위상차만 보존, 전역 위상 소거)*
       - 인접 지연 Hermitian 교차곱(`g[d] * g[d-1]^*`): Re/Im = 2ch *(분수 지연 sinc 위상 보존)*
       - 잠재 복소 크기 `|Z|` = `C`ch + 전역 불변 컨텍스트 `ctx` = 12ch
     - 출력된 실수/복소 게이트 `w_z = (1 + tanh(w_r)) + j·0.5 tanh(w_i)`는 `U(1)`-불변이므로, 이를 등변 텐서 `Z_mix`에 원소곱해도 전체 블록이 **수학적으로 엄밀한 `U(1)` 등변**을 유지합니다:
       $$\mathcal{B}(s e^{j\phi} \mathbf{g}, s e^{j\phi} \mathbf{Z}) = \big(s e^{j\phi}\,\mathcal{B}_g(\mathbf{g}, \mathbf{Z}),\; s e^{j\phi}\,\mathcal{B}_Z(\mathbf{g}, \mathbf{Z})\big)$$
- **실증 근거**:
  - PyTorch 테스트 ([test_delay_ce.py](file:///c:/workspace/nr_ics/tests/test_delay_ce.py), `8/8 PASS`) 및 C11 미러 검증 ([export_oai_c_delay_ce.py](file:///c:/workspace/nr_ics/scripts/export_oai_c_delay_ce.py)): `4096×` 이득 오차 **`0.000e+00`**, 임의 위상 회전 오차 **`6.336e-07`**.

---

### 문제 5. 단일 가중치 28 dB 다이나믹 레인지 + 선형 Oracle을 추월하는 이유

- **진단**:
  - 실전 UE는 SNR(`-8 ~ +20 dB`)과 채널 타입(`NLOS TDL-B` vs `LOS TDL-D`)을 미리 알 수 없습니다.
  - 또한 선형 `Oracle_STO_CFO_Cond`는 프레임별 `(STO, CFO, SNR)`을 치팅으로 알더라도 여전히 **고정 평균 PDP 기반 선형 추정기**이므로, 개별 프레임마다 다른 지연 탭 위치·희소성(LOS 주탭 우세 등)을 활용하지 못합니다.
- **설계 해법**:
  1. **128-pt unit-L2 Hann IFFT 잡음 꼬리 분산 `noise_hat`**: 지연 에너지가 없는 tail 구간(`[45:110]`) 평균 전력으로 SNR을 블라인드 추정 (`0.61 dB MAE`).
  2. **12차원 `U(1)`/`R_+`-불변 전역 컨텍스트 `ctx`**: `log(noise_hat)`, 추정 SNR 로그비, periodogram peak-to-mean/noise 비, `peak_coh`, `tau_peak/8`, `omega_t_peak/0.3`, `top3_energy_frac`, `delay_spread_proxy`, `inband_neg_ratio`, `lag4_cf`, `lag2_ct`. 이를 통해 LOS(좁은 지연 확산, 높은 peak-to-mean)와 NLOS(넓은 지연 확산)를 자동 구분합니다.
  3. **비선형 지연-희소 Wiener 수축 게이트**: `DelayInvariantConvNet`(DW k=5 + dilation=2 DW k=3 + 전역 평균 풀링)이 실제 에너지가 없는 지연 빈은 0에 가깝게 누르고 주탭 주변은 보존하는 **프레임 적응형 비선형 tap shrinkage**를 수행합니다.
- **실증 근거**:
  - 단일 가중치만으로 `Oracle_TestPop2D`를 **TDL-B/D 전 SNR(9/9)** 에서 추월 (`TDL-B`: `-14.40` vs `-13.26 dB`, `TDL-D`: `-16.86` vs `-14.64 dB`).
  - 블라인드 추정이 안정되는 중·고SNR에서 **선형 `Oracle_STO_CFO_Cond`마저 추월**:
    - TDL-B: `2 dB` (`-14.18` vs `-14.08`), `5 dB` (`-16.86` vs `-16.57`), `10 dB` (`-21.52` vs `-21.00`), `20 dB` (`-30.65` vs `-30.12`).
    - TDL-D: `10 dB` (`-22.55` vs `-22.50`), `20 dB` (`-30.95` vs `-30.51`).

---

### 문제 6. Stage-1 `-8 dB` 경계 수축 바이어스 해결

- **진단**:
  - Stage-1 진단에서 `B1`이 `-6 ~ 20 dB`에서는 이미 `BlindSTO + True Scenario + True SNR Oracle`과 동급이었지만, **`-8 dB`에서만 `10~13%` 과소 수축(under-shrinkage)** 이 발생했습니다.
  - 원인은 학습 SNR 범위 `Uniform[-8, 20] dB`의 끝점 바이어스(사후 기댓값이 `-8 dB`보다 높은 SNR 쪽으로 치우침)와 `log(NMSE)` 손실의 고/저SNR 기울기 왜곡이었습니다.
- **설계 해법** ([train_final_oracle_ce_models.py#L120-L134](file:///c:/workspace/nr_ics/scripts/train_final_oracle_ce_models.py#L120-L134)):
  - 학습 AWGN 범위를 양측으로 패딩 확장: **`[-11, +23] dB`**.
  - `log(NMSE)` 대신 **Bayes-비편향 SNR-정규화 선형 MSE 손실** 사용:
    $$\mathcal{L} = \mathbb{E}\!\left[\frac{\mathrm{NMSE}_{\mathrm{PBCH}} + 0.05\,\mathrm{NMSE}_{\mathrm{full}}}{0.0008 + 0.14 \cdot 10^{-\mathrm{SNR}_{\mathrm{dB}}/10}}\right]$$
    *(분모의 SNR은 학습 손실 가중치로만 사용되며 추론에는 일절 입력되지 않습니다.)*
- **실증 근거**:
  - 동일 용량 `Pareto_L`이 Stage-1 `B1` 대비 TDL-B 전 구간(특히 `-8 dB`: **`-6.07 → -6.38 dB`**, `20 dB`: **`-30.49 → -30.71 dB`**)에서 동시 개선.

---

### 문제 7. 20-RB (`720 RE`) 차원 폭발과 OAI 실시간 경량화

- **진단**:
  - 원본 A-MMSE의 완전 평탄화 Dense 디코더를 `(N=240, M=3, L=144)`에 적용하면 단일 층만 수십억 파라미터가 됩니다. 또한 Stage-1 후보 중 `B2(DelayAttnDC)`는 `12.35M FLOPs`, `B3(DynWiener3x3DC)`는 `88k params`로 과했습니다.
- **설계 해법**:
  1. **부분공간 압축**: `720 RE` 대신 물리 지연 창 **`D = 36` (`OAI-Lite`, `[-8, +28)`) / `D = 40` (`Pareto`, `[-8, +32)`)** 에서만 연산.
  2. **저랭크 고유분해 HQS (`eig_tol = 1e-8`)**: `G0, G1`의 `≤ -80 dB` 노이즈 모드를 제거해 `D=36 → (r0=25, r1=18)`, `D=40 → (r0=27, r1=20)`으로 대각 나눗셈 + 저랭크 곱만 수행.
  3. **Stage-1 블록 선택 (`B1` 우승)**:
     - `B1 U1WienerDC` (`5.75M FLOPs`, `48.6k params`): `B2(12.35M)`와 `0.02 dB` 이내 동급이면서 FLOPs **2.15× 절감**, `B3(7.74M)` 대비 OOD **`+0.45 dB`** 우위, `B4(7.29M)` 대비 FLOPs **21% 절감**.
  4. **이중 배포 사이징 + Zero-Malloc C11 포팅**:
     - **`U1WienerDC-OAI-Lite` (`C16, L=2, D=36`)**: **`9,094 params` / `1.226M FLOPs` / `0.035 MB` FP32 / `341.7 KB .bin`** ([nr_ssb_delay_ce.c](file:///c:/workspace/nr_ics/c_port/src/nr_ssb_delay_ce.c), C-mirror `rel_diff = -131.27 dB`).
     - **`U1WienerDC-Pareto` (`C24, L=4, D=40`)**: **`30,904 params` / `3.753M FLOPs` / `0.118 MB` FP32** (기존 `phase_equiv_hybrid` `28.65M FLOPs` 대비 **7.6× 경량**).

---

## 4. 현재 구조의 명확한 한계와 다음 단계 연결

1. **초저SNR(`-8 ~ -4 dB`) 블라인드 STO/CFO 추정 한계 (CRLB)**:
   - `144 RE` DM-RS만으로는 `-8 dB`에서 `g_f/g_t`를 보수적으로 줄일 수밖에 없어 `Oracle_STO_CFO_Cond` 대비 `0.5~1.4 dB` 격차가 남습니다.
   - → **다음 실험 연결**: 규격상 `PBCH/SSS EPRE = 0 dB`가 보장되는 **SSS(`127 RE`, Sym 2)를 추가한 `271 RE`** 확장 시, 심볼 2 SSS 홀이 사라지고 코히런트 파일럿 에너지가 `+2.7 dB` 증가해 저SNR Periodogram과 HQS 조건화가 동시에 크게 개선됩니다.
2. **Phase 2 실측 확장**:
   - 현재 모델은 Clean CSI 지도학습 기반이므로, 추후 `Ridge-A-MMSE` (`arXiv:2608.15945v1`) 방식의 Noisy-Target 학습 및 `NRdump/` USRP B210 실측 SSB 평가로 확장할 수 있습니다.
3. **로컬 Linux C11 실측 벤치마크**:
   - Windows 호스트의 Python eager CPU 측정치(`8.5~13.9 ms`)는 커널 디스패치 오버헤드가 지배적이므로, 실제 OAI `500 µs` 슬롯 예산 충족 여부는 Linux 타겟 머신에서 `cd c_port && make test-delay-ce`로 실측해야 합니다.

---

## 관련 문서
- 구현 코드: [delay_ce.py](file:///c:/workspace/nr_ics/src/models/delay_ce.py)
- 최종 성능 보고서: [oracle_lmmse_block_and_oai_models_report.md](file:///c:/workspace/nr_ics/reports/oracle_lmmse_block_and_oai_models_report.md)
- OAI C11 통합 가이드: [README_OAI_INTEGRATION.md](file:///c:/workspace/nr_ics/c_port/README_OAI_INTEGRATION.md)
- 인터랙티브 아키텍처 뷰어: [u1_wiener_dc_architecture.html](file:///C:/Users/i2coinslab/.gemini/antigravity/brain/54a52fed-5741-4381-ba66-848ace65e9b8/u1_wiener_dc_architecture.html)
