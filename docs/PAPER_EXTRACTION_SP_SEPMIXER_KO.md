# `SP-SepMixer` 참고 논문 12편 본문 추출 및 설계 정합성 검증 리포트

> **작성 배경 및 검증 원칙 (`AGENTS.md` 준수)**
> - 대상 폴더: `docs/ML-Common/`에 추가된 **12편의 PDF** (설계서 [`docs/LIGHTWEIGHT_SP_DL_CE_DESIGN_KO.md`](LIGHTWEIGHT_SP_DL_CE_DESIGN_KO.md) 섹션 7.2 요청 목록 Group B 8편 중 7편 `PDF-2~PDF-8` + 추가 무선/5G NR DL 논문 4편; 선택 확장인 `PDF-1 Kang et al. 2007` 미포함).
> - 추출 방식: 3개의 병렬 `gemini-4-hydrogen-high` 워커가 모든 PDF의 본문·수식·표·그림·부록을 직접 열람(Abstract 추측 배제)하여 **정확한 절(Section)·수식(Eq.)·표/그림·페이지 번호**와 함께 추출하고, `SP-SepMixer` (Stage A + Stage B) 설계와 1:1 대조했습니다.
> - 본 작업은 문서 추출 전용이며 `src/`, `scripts/`, `tests/`, `NRdump/`, `archive/`는 일절 수정·참조하지 않았습니다.

---

## 1. 논문 12편 확보 현황 및 `SP-SepMixer` 매핑 총괄

| 구분 | 로컬 PDF 파일 (`docs/ML-Common/`) | 실제 서지 확인 결과 | `SP-SepMixer` 적용 부위 및 판정 |
| :---: | :--- | :--- | :--- |
| **PDF-2** | `OFDM_channel_estimation_by_singular_value_decomposition.pdf` | **Edfors et al., IEEE VTC 1996 (pp. 923–927)** *(주의: 1998 TCOM 저널본 아님)* | Stage A 저랭크 차원($L+1$)·MSE floor 근거 검증 완료 (`TCOM 1998` 닫힌형 $R_{hh}$ 미포함) |
| **PDF-3 (I)** | `Optimum_receiver_design_for_wireless_broad-band_systems_using_OFDM._I.pdf` | Speth et al., IEEE TCOM Nov. 1999 (pp. 1668–1677) | Stage A ICI 무시 가능성(`-30/-33.6 dB`) 및 창 경계 오차 $\sigma_{\text{add}}^2$ 수학 검증 완료 |
| **PDF-3 (II)** | `Optimum_receiver_design_for_wireless_broad-band_systems_using_OFDM._2.pdf` | Speth et al., IEEE TCOM Apr. 2001 (pp. 571–578) | Stage A 공액곱 $|H_k|^2$ MRC 가중치·부호·모호성 범위 검증 완료 |
| **PDF-4** | `Patches Are All You Need.PDF` | Trockman & Kolter, arXiv:2201.09792v1 (ConvMixer) | Stage B 패치+대형 Depthwise 공간 혼합 근거 (BN→Pre-LN 전환은 의도적 적응) |
| **PDF-5** | `A ConvNet for the 2020s.pdf` | Liu et al., CVPR 2022 (ConvNeXt) | **Isotropic 모델 LayerScale 비활성화 정확 일치**; `mlp_ratio=2.0` 경량 적응 문서화 |
| **PDF-6** | `Squeeze-and-Excitation Networks.pdf` | Hu et al., CVPR 2018 (SE-Net) | **`r=4` 최고 성능·48토큰 GAP·잔차 합산 전 배치 일치** (`bias=False`/ReLU 옵션 확인) |
| **PDF-7** | `MobileNets- Efficient Convolutional Neural Networks for Mobile Vision Applications.pdf` | Howard et al., arXiv:1704.04861 (MobileNet) | Depthwise-Separable 분해 FLOPs·**Depthwise low/zero Weight Decay** 권장 확인 |
| **PDF-8** | `FiLM- Visual Reasoning with a General Conditioning Layer.pdf` | Perez et al., AAAI 2018 (FiLM) | **`(1+\Delta\gamma)` 잔차 스케일링·비제한 $\gamma,\beta$·잔차 분기 내 배치 정확 일치** |
| **추가-1** | `DeepRx.pdf` | Honkala et al., arXiv:2005.01494v2 (2021) | 얕은 망에서 **Dilated DW-Conv 필수성**, **일정 채널 폭(`d≥32`)**, 희소 파일럿 잔차+마스크 입력 지지 |
| **추가-2** | `EqDeepRx - Learning a Scalable and Interference Mitigating MIMO Receiver.pdf` | Honkala et al., arXiv:2602.11834v2 (2026) | 파일럿 전단 디노이징의 **14.5× FLOPs 절감 실증**, 1D 분해 DW-Conv, 단위 이득 정규화·위치 인코딩 지지 |
| **추가-3** | `Deep_Learning-Aided_Frequency_Offset_Estimation_Method_for_5G_System_based_on_Synchronization_Signal.pdf` | Li et al., IEEE ICSP 2023 (pp. 2048–2052) | `l=1,3` ($\Delta l=2$) `±7 kHz` 비모호 범위 검증; `-15 dB` 다중경로에서 단일 피크 CIR 대비 코히런트 합 우위 확인 |
| **추가-4** | `A Novel Deep Learning-Based Coarse-to-Fine Frame Synchronization Method for OTFS Systems.pdf` | Men et al., arXiv:2601.05920v1 (2026) | `조대 정합 → 결정론적 보상 → 미세 잔차 NN` 2단계 패러다임 및 `Flatten+FC` 배제·저SNR 과보상 게이팅 검증 |

*(참고: `PDF-1 Kang et al., IET Commun. 2007`은 미추가 상태이나, 설계서 Stage A 기본안은 이미 로컬 검증 완료된 Group A `van de Beek 1995` 고정 창을 사용하므로 구현 블로커가 아닙니다.)*

---

## 2. 고전 OFDM DSP 논문 추출 및 Stage A 대조 (PDF-2, PDF-3 I & II)

### 2.1 Edfors et al. (IEEE VTC 1996, pp. 923–927) — SVD 채널 추정
- **서지 정정**: 로컬 PDF는 1998 TCOM 저널본이 아닌 **1996 VTC 학회본(5쪽)**이므로 설계서 섹션 7.2의 인용을 정정해야 함. (닫힌형 $(R_{hh})_{k,l}$ 요소식과 `$L+1..L+K$` 표기는 본 PDF에 미기재.)
- **핵심 추출 수식**:
  - 데이터 평균 간소화 LMMSE *(Sec. III-A, Eq. 5, pp. 924–925)*: $\widehat{\mathbf{h}} = \mathbf{R}_{hh}(\mathbf{R}_{hh} + \frac{\beta}{\text{SNR}}\mathbf{I})^{-1}\widehat{\mathbf{h}}_{ls}$ ($\beta = E|x_k|^2 E|1/x_k|^2$; QPSK DM-RS는 $\beta=1$).
  - SVD 최적 Rank-$p$ 추정기 *(Sec. III-B, Eq. 6–9, p. 925)*: $\mathbf{R}_{hh} = \mathbf{U}\mathbf{\Lambda}\mathbf{U}^H$, 수축 가중치 $\delta_k = \frac{\lambda_k}{\lambda_k + \beta/\text{SNR}}$ *(Eq. 7)*, $\widehat{\mathbf{h}}_p = \sum_{k=0}^{p-1} (\mathbf{u}_k^H \widehat{\mathbf{h}}_{ls})(\delta_k \mathbf{u}_k)$ *(Eq. 9)*.
  - Landau–Pollak 유효 차원 *(Sec. III-B, Fig. 4, p. 925)*: $2BT + 1 = L + 1$ (Normal CP $2.344\,\mu\text{s} \times 7.2\,\text{MHz} + 1 \approx 17.9$ 탭 → `DEFAULT_SSB_CP_TAPS = 17`과 일치).
  - 불일치 MSE 및 환원 불가 하한 *(Sec. III-C, Eq. 10–11, p. 926)*:
    $$\text{mse}(p) = \sum_{k=0}^{p-1}\left[\widetilde{\lambda}_k(1-\delta_k)^2 + \frac{\beta}{\widetilde{\text{SNR}}}\delta_k^2\right] + \sum_{m=p}^{N-1}\widetilde{\lambda}_m \;\ge\; \underline{\text{mse}}(p) = \sum_{m=p}^{N-1}\widetilde{\lambda}_m.$$
  - 연산량 *(Sec. III-B, p. 926)*: Rank-$p$ SVD는 심볼당 $2pN$ 복소 곱셈(60→240 SC, $p=25$ 시 ~45,000 FLOPs/심볼)으로 Stage A의 60/240 DFT(~11,410 FLOPs/심볼)보다 약 4배 무거움.
- **Stage A 대조 결과**:
  1. 평균 지연 역회전($\hat{\omega}_f$) 후 대칭 25탭 창 **`(L_pos=13, L_neg=12)`** (`[-1.67, +1.67] μs`)은 비대칭 `(21, 4)` 대비 음의 지연 클리핑에 의한 $\underline{\text{mse}}(p)$ 폭발을 방지함.
  2. 단, Stage A 직사각형 창은 Eq. (7)의 SNR 적응 수축 $\delta_k$를 수행하지 않아 저SNR 백색잡음의 $25/60=41.7\%$가 통과하므로, Stage B(`SP-FiLM` + `z_SP`)의 적응 수축 역할이 필수적임.

### 2.2 Speth et al. (IEEE TCOM 1999 Part I & 2001 Part II) — OFDM 수신기 및 CFO/STO
- **핵심 추출 수식**:
  - STO 창 경계 누설 오차 *(Part I, Sec. IV-B, Eq. 33, p. 1672; Part II, Eq. 2, p. 572)*: $\sigma_{\text{add}}^2 = \frac{K}{N}\sum_i |h_i|^2 |1 - W(\tau_i - \varepsilon T)|^2$.
  - CFO/샘플링 오프셋 심볼 간 위상 회전 *(Part I, Sec. IV-C, Eq. 39–40, p. 1673)*: $\Delta\varphi_k = 2\pi(1 + N_g/N)(\Delta f T_u + \zeta k)$.
  - ICI 전력 근사 *(Part I, Eq. 42 & Eq. 47, pp. 1673–1674)*: $\sigma_\Omega^2 \approx \frac{\pi^2}{3}(\Delta f T_u)^2$, $\sigma_{\text{fad}}^2 \approx \frac{\pi^2}{6}(f_D T_u)^2$.
  - 파일럿 위상차 추적 *(Part II, Sec. IV-C-4, Eq. 13–14, p. 575)*: $x_{l,k} = z_{l,k}z^*_{l-1,k} \propto e^{j 2\pi(1+N_g/N)\phi_k}|H_k|^2$ — 비정규화 공액곱 합산은 자연스럽게 **$|H_k|^2$ MRC 가중치**를 부여해 깊은 페이딩 부반송파를 억제함.
  - 유효 채널 타이밍 위상 *(Part II, Sec. IV-D, Eq. 20, p. 576)*: $H_{l,k}^\varepsilon = H_{l,k} e^{j 2\pi(k/N)n_\varepsilon}$.
- **Stage A 대조 결과**:
  1. **ICI 정량 검증**: 3.5 GHz Case C 최대 조건(`|CFO|=525 Hz`, `f_d=486.4 Hz`)에서 $\sigma_\Omega^2 \approx -30.0\text{ dB}$, $\sigma_{\text{fad}}^2 \approx -33.6\text{ dB}$로 `+10 dB` SNR에서도 손실 `< 0.04 dB`. 즉 Stage A가 ICI 역행렬 대신 **위상 회전 정합 + DFT 창 중앙 정렬**에 집중하는 설계가 물리적으로 정확함.
  2. **부호·가중치·모호성 범위 일치**: `r_t13`($\Delta l=2$)과 `r_f`($\Delta k=4$) 모두 $|H_k|^2$ MRC 가중치 및 정확한 역회전 부호 $p_f[k]=e^{-j\hat{\omega}_f k}$, $p_t[l]=e^{-j\widehat{\Delta\phi}_t l}$ 확인. CFO 비모호 범위 `±7,007 Hz` 및 클램프 `Δφ_t,max = 0.25 rad/sym` (`1,115 Hz`) 안전.
  3. **구현 전 검토 항목 (`ω_f,max` 경계)**: 현재 클램프 `ω_f,max = 0.15 rad/SC` (`0.796 μs`)는 `CDL-C 400 ns` 평균 지연(`0.4–0.55 μs`) + `Late STO +8 samples` (`+0.26 μs`) 합산 시 경계(`~0.7–0.8 μs`)에 근접하므로, 구현 시 `0.18–0.20 rad/SC` (`0.95–1.06 μs`) 완화 여부를 확인 권장.

---

## 3. 경량 아키텍처·조건화 논문 추출 및 Stage B 대조 (PDF-4 ~ PDF-8)

| 논문 | 원문 핵심 규약 (절·수식·표·페이지) | `SP-SepMixer` Stage B 대조 및 액션 |
| :--- | :--- | :--- |
| **ConvMixer** *(Trockman & Kolter, 2023)* | 패치 Stem `Conv(p,s=p)->GELU->BN` *(Sec. 2 Eq. 1, p. 2)*; DW 잔차 `BN(GELU(DW(z)))+z` *(Eq. 2)* + PW 비잔차 `BN(GELU(PW(z')))` *(Eq. 3)*; 대형 커널 `k=7..9`가 `k=3` 적층 대비 우세 *(App. B.1, p. 12)*; PW 잔차 추가 시 `-1.10%` 하락 *(App. B Table 3, p. 11)*. | `ConvSepSSBBlock`은 다중 SNR 환경 안정화를 위해 `BN` 대신 **Pre-LN**으로 전환하고, 비등방 `(20,3)` 격자에 맞춘 `5×3`+`5×1(d=3)` 캐스케이드 및 Pre-LN 잔차 MLP를 채택 *(의도적 적응 문서화)*. |
| **ConvNeXt** *(Liu et al., CVPR 2022)* | 블록 순서 `d7×7 -> 단일 LN -> 1×1(4x) -> 단일 GELU -> 1×1` *(Sec. 2.4–2.6, Fig. 4, pp. 4–5)*; 계층형은 LayerScale `1e-6` 사용 *(Sec. 3.1, p. 6)*하나 **Isotropic ConvNeXt-S/B는 LayerScale 비활성화** *(App. A.1, p. 9)*; DW 뒤 활성화 제거로 `+0.65%` *(Table 10, p. 11)*. | **Isotropic `L=2`에서 LayerScale 미사용 정확 일치**. `dwconv_tf`와 `dwconv_dil` 사이 `GELU`는 2단 선형 붕괴 방지용이며 `dwconv_dil` 뒤는 무활성화로 일치. `mlp_ratio=2.0`은 R3 경량 예산 적응으로 명시. |
| **SE-Net** *(Hu et al., CVPR 2018)* | Squeeze GAP *(Sec. 3.1 Eq. 2, p. 3)*; Excitation $\sigma(W_2\delta(W_1 z))$ (`ReLU`+`Sigmoid`, *Eq. 3*); **`r=4`가 Table 10 (`p. 8`) 최고 Top-1(`22.25%`)**; **잔차 합산 이전 배치** 필수 *(Sec. 6.5 Table 14, pp. 9–10)*; **Sec. 6 (`p. 8`)에서 FC `bias=False` 권장**. | 48개 유효 PBCH 토큰 GAP(12개 갭 0-희석 방지), `r=4` (`d=40→10`), `channel_mlp` 직전 배치 모두 **정확 일치**. 구현 시 `SE` FC의 `bias=False` 적용(`-100` params) 선택 가능. |
| **MobileNet** *(Howard et al., 2017)* | DW-Separable 연산 절감비 $1/N + 1/D_K^2$ *(Sec. 3.1 Eq. 5, p. 3)*; `1×1` PW가 전체 MAC의 `94.86%` 점유 *(Table 2, p. 4)*; **Sec. 3.2 (`p. 4`)에서 소수 파라미터 Depthwise 필터에 Weight Decay를 매우 작게 하거나 `0`으로 둘 것 권장**. | `SP-SepMixer`에서도 `channel_mlp`가 블록 MAC의 `86.5%`를 점유하는 동일 구조 확인. 구현 시 `dwconv_tf`/`dwconv_dil` 가중치에 `weight_decay=0.0` 옵션 검토 권장. |
| **FiLM** *(Perez et al., AAAI 2018)* | $\gamma_{i,c} F_{i,c} + \beta_{i,c}$ *(Sec. 2.1 Eq. 1–2, p. 2)*; 단일 공유 FiLM 생성기 *(Sec. 2.2)*; **App. 7.2 Eq. (3) (`p. 11`) $\gamma = 1 + \Delta\gamma$ 잔차 스케일링**; **잔차 분기 내부 배치 우세 & 비제한 $\gamma$ 필수** (`sigmoid`/`tanh` 제한 시 하락, *Sec. 4.3 Table 2, p. 7*); 직전 BN affine 비활성화 *(Sec. 2.2, p. 2)*. | `u * (1 + gamma_l) + beta_l`, 공유 `sp_mlp (Linear 4→16→2*d*L=160)`, 비제한 $(\gamma,\beta)$, 잔차 분기 내부 배치 모두 **정확 일치**. 최종 FC zero-init은 항등 시작용 공학적 확장으로 문서화. |

---

## 4. 보너스 5G NR / 무선 DL 논문 4편 핵심 인사이트

1. **`DeepRx` (Honkala et al., 2021)** — *Sec. III, Table I & III, Fig. 3, pp. 9–12, 27–29*:
   - **얕은 네트워크에서 Dilation 필수**: 3블록 모델에서 dilation 제거 시(`3 M-ND`) 1-pilot BER이 `1.63×10⁻³ → 1.14×10⁻¹`로 붕괴(*Table III, p. 27*). Depthwise-separable conv가 일반 conv 대비 `2.25×` 적은 파라미터로 더 우수한 성능·수렴 안정성 확보(*pp. 28–29*).
   - **일정 폭(`d ≥ 32`) 유지 근거**: `16–64` 좁은 병목(`11 S3`)은 학습 붕괴(`3.72×10⁻¹`)한 반면 일정 폭 `32` ch(`11 S4`, `60k` params)은 정상 동작 → `SP-SepMixer`의 `Tiny(32)/Base(40)/Plus(48)` 일정 폭 설계를 직접 뒷받침.
   - **희소 파일럿 입력**: $\widehat{\mathbf{H}}_r = \mathbf{Y}\odot \mathbf{X}_p^*$ + 마스크를 함께 넣는 방식이 초기 학습을 크게 가속(*p. 9*) → `SP-SepMixer`의 5채널 $X_{\text{SP}}$ (`H_DFT` + 희소 파일럿 잔차 + `M_DMRS`)과 정확히 일치.
2. **`EqDeepRx` (Honkala et al., 2026)** — *Sec. III, Eqs. 11–12, Table I & III, pp. 4–8, 13–15*:
   - **전단 파일럿 디노이징의 압도적 효율 실증**: `EqDeepRx 0.25x` (`0.10 GFLOPs`, `29k` params, `DenoiseNN` 포함)가 `NoDenoise 4x` (`1.45 GFLOPs`, `427k` params)보다 **14.5× 적은 FLOPs·14.7× 적은 파라미터로 `+0.33 dB` 우세**(*Table III, p. 14*). Stage A 전처리 + 초경량 Stage B(`25k` params, `1.80 MFLOPs`) 전략의 직접적인 5G NR 실증 근거.
   - **1D 분해 DW-Conv + 위치 인코딩**: `DW_{13×1} + DW_{1×13}` 분해(*Eq. 12, p. 6*)와 `CoordConv`(*Sec. III-B, pp. 5–6*)가 대역 경계·DMRS 위치 인식에 핵심 → `SP-SepMixer`의 `dwconv_tf`/`dwconv_dil` + `pos_embed` + `gap_mask`와 정합.
3. **`5G SSB DL-CFO` (Li et al., IEEE ICSP 2023)** — *Sec. III–IV, Eqs. 4–15, Table I, Figs. 4–7, pp. 2–5*:
   - 30 kHz Case C에서 `Δl=2` 심볼 간격의 비모호 CFO 범위 `±7 kHz`를 확인하며, 단일 탭 피크 CIR(`arg max P(n)`) 방식은 AWGN `SNR ≥ 0 dB`에만 유효해 `-15 dB` CDL-C/D에서는 Stage A의 **60-SC 주파수 코히런트 합 + $\alpha_{\text{conf}}$ 게이팅**이 훨씬 안전함을 확인. (추후 `multi_burst` 확장 시 다중 lag 특징을 소형 MLP에 넣는 아이디어 활용 가능.)
4. **`OTFS Coarse-to-Fine Sync` (Men et al., 2026)** — *Sec. III–IV, Eqs. 4–7, Table I–II, Figs. 5–8, pp. 4–9*:
   - `Stage 1 조대 추정 → 결정론적 신호 보상 r'(t) → Stage 2 미세 정제` 구조로 연산량 `6.18×`, 파라미터 `51.2×` 절감(*Table II, p. 9*). 동시에 `Flatten+FC`가 전체 파라미터의 `99.8%`(`10.48M/10.50M`)를 소모하는 병목과 `-12 dB` 이하 조대 오추정 급증(*Fig. 8b, p. 8*)을 보여, `SP-SepMixer`의 **Flatten 배제 + $\alpha_{\text{conf}}$ 저SNR 게이팅**의 정당성을 확증.

---

## 5. 구현 착수 전 확정 권장 미세 조정사항 (4건)

1. **`docs/LIGHTWEIGHT_SP_DL_CE_DESIGN_KO.md` 섹션 7.2 서지 갱신**: `PDF-2`를 `Edfors et al., VTC 1996 (pp. 923–927)`으로 정정하고, `PDF-2 ~ PDF-8`을 Group A(원본 PDF 검증 완료)로 승격 + 추가 4편(DeepRx, EqDeepRx, 5G SSB DL-CFO, OTFS) 근거 추가.
2. **Stage A `ω_f,max` 경계 확인**: `0.15 rad/SC` (`0.796 μs`)가 `CDL-C 400 ns + STO +8 samples` 경계에 걸리므로 `0.18–0.20 rad/SC`로 여유를 둘지 Ablation(`A1`)에서 확인.
3. **Stage B `SE` FC bias & `dwconv` Weight Decay**: Hu et al. Sec. 6 (`SE` `bias=False`, `-100` params) 및 Howard et al. Sec. 3.2 (`dwconv` `weight_decay=0.0`) 적용 여부 결정.
4. **Stage A `l=2` DFT 브리지 vs `zero_gap` 검증**: 설계서 섹션 8.2의 `A0` (순수 Stage B vs `MLP-Mixer`) 및 `A1`/`A3` (`l=2` 브리지 vs `zero_gap`) Ablation을 구현 직후 우선 실행하여 실측 검증.
