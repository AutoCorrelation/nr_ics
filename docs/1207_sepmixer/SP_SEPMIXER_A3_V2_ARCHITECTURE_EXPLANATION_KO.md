# `SP-SepMixer` (`A3` → `v2`) 아키텍처 심층 해설 및 개선 설계 문서

> **문서 목적 및 근거 원칙 (`AGENTS.md` 준수)**  
> 본 문서는 3GPP 5G NR SSB `dmrs_only (144 RE)` 환경에서 `run_12_sp_sepmixer_144re` 실측 결과를 바탕으로 `A3 (SP-SepMixer v1 Bridge-Gap)`의 물리적·수학적 작동 원리와 한계를 진단하고, 이를 극복하기 위한 차세대 경량 모델 **`SP-SepMixer v2`** (`v2-L1`, `v2-L2`, `v2-L1-Wide`)의 수식·텐서 형상·연산량·논문 근거를 체계적으로 정리한 기술 해설서입니다.  
> 모든 문헌 근거는 [`docs/PAPER_EXTRACTION_SP_SEPMIXER_KO.md`](PAPER_EXTRACTION_SP_SEPMIXER_KO.md) 및 [`docs/LIGHTWEIGHT_SP_DL_CE_DESIGN_KO.md`](LIGHTWEIGHT_SP_DL_CE_DESIGN_KO.md) 섹션 7에서 로컬 원본 PDF로 직접 검증된 수식·절·표만을 인용합니다.

---

## 1. 개요 및 문제 정의 (Why `A3` → `v2`?)

### 1.1 `run_11` → `run_12` 경과 요약

144-RE SSB PBCH DM-RS(`dmrs_only`) 채널 추정 벤치마크(`Test N = 2,000`, `CDL-C 50% + CDL-D 50%`, `SNR ∈ [-15, +10] dB`, `v_UE ∈ [0, 150] km/h`, `τ_rms ∈ [50, 400] ns`, `CFO ∈ [-525, +525] Hz`, `STO ∈ [-8, +8] samples`)에서 기준선과 `SP-SepMixer v1`의 실측 성적은 다음과 같습니다([`results/run_12_sp_sepmixer_144re/benchmark_report.md`](../results/run_12_sp_sepmixer_144re/benchmark_report.md)).

- **`run_11` Blind 기준선 (`MLP-Mixer L=1, C=64, drop=0.0`)**:
  - Overall Mean NMSE: **`-12.511 dB`** (`Params = 49,096`, `Total MFLOPs = 5.0170`, `GPU ms/SSB = 0.7233 ms`).
- **`run_12` 최우수 모델 (`A3: SP-SepMixer v1 Bridge-Gap, d=40, L=2`)**:
  - Overall Mean NMSE: **`-11.765 dB`** (`Params = 25,044`, `-49.0%`; `Total MFLOPs = 1.8012`, **`-64.1%`** vs `MLP-Mixer`).
  - 고SNR 구간 **`[+5, +10] dB`**에서 **`-19.886 dB`**(`-19.89 dB`)를 달성하여 Blind `MLP-Mixer`(**`-18.949 dB`**)를 **`-0.937 dB`** 앞섰을 뿐만 아니라, 파라미터가 5.8배 크고 Oracle 메타데이터를 사용하는 `CE-ViT (Token)`(**`-19.684 dB`**, `146,264` params, `14.4301 MFLOPs`)마저 **`-0.202 dB`** 추월했습니다.

### 1.2 왜 `A3`에서 `v2`로 진화해야 하는가?

`run_12`의 SNR 구간별 분해 결과([`results/run_12_sp_sepmixer_144re/test_split_breakdowns.json`](../results/run_12_sp_sepmixer_144re/test_split_breakdowns.json))는 `A3`의 강점과 약점이 극명하게 갈려 있음을 보여줍니다.

1. **저SNR 열위 (`[-15, -5) dB`)**: `[+5, +10] dB`에서는 `A3`가 전 모델 중 1위이지만, `[-15, -10) dB`에서는 `-3.696 dB`(vs `MLP-Mixer -5.332 dB`, **`+1.636 dB` 열위**), `[-10, -5) dB`에서는 `-7.533 dB`(vs `MLP-Mixer -9.524 dB`, **`+1.991 dB` 열위**)에 머물렀습니다.
2. **Eager GPU 추론 지연 시간 (`2.3036 ms/SSB` vs `0.7233 ms/SSB`)**: `A3`는 `MLP-Mixer`보다 FLOPs가 `64.1%` 적음에도 불구하고, `L=2` 깊이의 순차적 소규모 CUDA 커널 호출 오버헤드로 인해 GPU 지연 시간이 3.18배 길었습니다.

따라서 **`SP-SepMixer v2`**는 `A3`가 고SNR에서 확보한 **Stage A 물리 정합 + `Bridge-Gap` 정밀도**를 그대로 유지하면서, (1) 저랭크 전역 48-RB 토큰 혼합기(`r = 16`), (2) RB별 Blind-SNR 실수 스칼라 수축 게이트(`shrink_gate`), (3) `L=1` 고속/경량 토폴로지를 결합하여 **저SNR 격차 해소와 GPU 지연 시간 반감을 동시에 달성**하는 것을 목표로 설계되었습니다.

---

## 2. `A3 (SP-SepMixer v1 Bridge-Gap)` 구조의 물리적·수학적 논리

### 2.1 Stage A (`49,375` FLOPs) 단계별 신호처리 근거

Stage A([`src/features/sp_frontend.py`](../src/features/sp_frontend.py))는 비-DM-RS(`l=0` PSS, `l=2` SSS/보호 대역)와 Oracle 메타데이터를 일절 참조하지 않고, 오직 144개 PBCH DM-RS RE($\mathcal{P}_{144}(N_{\text{ID}}^{\text{cell}})$)만으로 동작하는 결정론적 전·후처리 모듈입니다.

1. **Step 1 — Comb-4 LS 추출 및 `rms_only` 이득 불변 정규화 (`864 + 866 = 1,730` FLOPs)**:
   $$\hat{h}_{\text{LS}}(k, l) = \frac{Y[k, l]}{X_{\text{DMRS}}(k, l)}, \qquad s = \max\!\left(\sqrt{\frac{1}{144}\sum_{(k,l)\in\mathcal{P}_{144}}|\hat{h}_{\text{LS}}(k,l)|^2},\;\epsilon\right), \qquad \tilde{h}_{\text{LS}}(k,l) = \frac{\hat{h}_{\text{LS}}(k,l)}{s}.$$
   임의의 수신 이득(RX gain) 스케일 $g > 0$에 대해 $\tilde{h}_{\text{LS}}$가 엄격히 불변이 되도록 정규화합니다(`EqDeepRx` Sec. III 단위 이득 정규화 근거).

2. **Step 2 — 비순환 선행 게이팅 및 Blind 위상 역회전 정합 (`265 + 1,636 = 1,901` FLOPs, 위상 테이블·정합·복원 `9,238` FLOPs)**:
   - **비순환 선행 잡음 분산 $\hat{\sigma}_{n,\text{pre}}^2$**: $l=2$ 외곽 24개 부반송파에서 선형 CFO/도플러 드리프트가 상쇄되는 직교 시간차분 $d_{123,\text{raw}}(k) = \tilde{h}_{\text{LS}}(k,2) - \frac{1}{2}(\tilde{h}_{\text{LS}}(k,1)+\tilde{h}_{\text{LS}}(k,3))$으로부터 $\hat{\sigma}_{n,\text{pre}}^2 = \max(\text{mean}(|d_{123,\text{raw}}|^2 / 1.5), \epsilon)$을 먼저 구해 순환 의존성을 원천 차단합니다.
   - **$|H_k|^2$ MRC 위상 상관 (Speth et al. Part II, Sec. IV-C-4, Eqs. 13–14, p. 575)**:
     - 주파수 기울기 $r_f$ ($l=2$ 갭을 횡단하지 않는 140쌍 인접 Comb-4 곱합 $\implies \hat{\omega}_{f,\text{raw}} = \frac{1}{4}\operatorname{angle}(r_f)$).
     - 심볼 간 기울기 $r_{t,13}$ ($l=1,3$ 공유 60 SC 곱합 $\implies \widehat{\Delta\phi}_{t,\text{raw}} = \frac{1}{2}\operatorname{angle}(r_{t,13})$). 비모호 CFO 범위는 $\pm 7,007\text{ Hz}$로 $|\text{CFO}| \le 525\text{ Hz}$를 충분히 포괄합니다.
     - 비정규화 공액곱 합산은 본질적으로 $|H_k|^2$ 최대비 결합(MRC) 가중치를 부여해 깊은 페이딩 부반송파의 잡음 기여를 억제합니다.
   - **ICI 무시 가능성 (Speth et al. Part I, Sec. IV-C, Eqs. 42 & 47, pp. 1673–1674)**: 3.5 GHz Case C 최대 열화(`|CFO|=525 Hz`, `f_d=486.4 Hz`)에서도 ICI 전력은 $\sigma_\Omega^2 \approx \frac{\pi^2}{3}(\Delta f T_u)^2 \approx -30.0\text{ dB}$, $\sigma_{\text{fad}}^2 \approx \frac{\pi^2}{6}(f_D T_u)^2 \approx -33.6\text{ dB}$로 `+10 dB` SNR에서도 손실 `< 0.04 dB`에 불과합니다. 따라서 Stage A가 복잡한 ICI 역행렬 대신 **위상 회전 정합 + DFT 창 중앙 정렬**에 집중하는 것은 물리적으로 최적입니다.
   - **저SNR 과보상 게이팅 ($\alpha_{\text{conf}}$) & 정합**: $\hat{\sigma}_{n,\text{pre}}^2 \ge \tau_{\text{low}}=0.90$이면 $\alpha_{\text{conf}}=0$, 미만이면 $\operatorname{clip}((1-\hat{\sigma}_{n,\text{pre}}^2)/\tau_{\text{gate}}, 0, 1)$ ($\tau_{\text{gate}}=0.25$)로 위상 기울기를 감쇠하고, $(\omega_{f,\max}=0.15\text{ rad/SC},\; \Delta\phi_{t,\max}=0.25\text{ rad/sym})$로 클램핑한 뒤 $p_{576}[k,l] = e^{-j(\hat{\omega}_f k + \widehat{\Delta\phi}_t l)}$를 곱해 정합 신호 $\tilde{h}_a$를 얻습니다.

3. **Step 3 — 갭-인식 Comb-4 60/240 균형 양측 DFT (`144 + 5,316 + 450 + 28,464 = 34,374` FLOPs)**:
   - $l=2$ 중앙 갭($m \in [12, 47]$, 36개 Comb-4 위치)은 시간 브리지 $z_2[m] = \frac{1}{2}(z_1[m]+z_3[m])$로 채워 `0`-패딩 sinc 링잉을 억제합니다.
   - 60-pt Comb-4 파일럿($\Delta f_p = 120\text{ kHz}$)은 비모호 지연 창 $T_{\text{unambig}} = 8.333\,\mu\text{s}$를 제공하며, 240-pt IFFT와 동일한 지연 분해능 $\Delta\tau = 1/7.2\text{ MHz} = 138.89\text{ ns}$를 5.35배 적은 IFFT 연산(`1,772` vs `9,488` FLOPs/sym)으로 구현합니다.
   - **균형 대칭 25-탭 창 `(L_pos=13, L_neg=12)` ($n_{\text{signed}} \in [-12, +12]$)**: van de Beek et al. (IEEE VTC 1995, Sec. III-B Eqs. 16–17)의 25-탭 예산을 기반으로 하되, Step 2의 $\hat{\omega}_f$ 정합으로 선도/LOS 탭이 음의 지연으로 이동하는 현상에 맞춰 비대칭 `(21, 4)` 대신 대칭 창을 사용하여 Edfors et al. (IEEE VTC 1996, Eq. 10–11)의 탭 절단에 의한 불일치 MSE 하한 $\underline{\text{mse}}(p)$ 폭발을 방지합니다(`run_12` `A1_balanced_13_12`: `-0.911 dB` vs `A1_asym_21_4`: `-0.848 dB`).
   - 이후 정확한 오프셋 위상 보상 $\exp(+j 2\pi v\, n_{\text{signed}} / 240)$ ($v = \text{pci} \bmod 4$)과 240-pt FFT를 거쳐 $H_{\text{DFT}, 576}$을 생성합니다.

4. **Step 4 — 5채널 입력 $X_{\text{SP}}$ 및 4차원 Blind 특징 $z_{\text{SP}}$ (`288 + 1,844 = 2,132` FLOPs)**:
   - $X_{\text{SP}} \in \mathbb{R}^{B \times 5 \times 576 \times 1}$: `Ch 0–1`($\text{Re}/\text{Im}(H_{\text{DFT}})$), `Ch 2–3`(144-RE 희소 파일럿 관측 잔차 $\tilde{h}_a - H_{\text{DFT}}$; 432 데이터 RE는 `0`), `Ch 4`(이진 DM-RS 마스크 $M_{\text{DMRS}}$) — `DeepRx` (p. 9) 및 `EqDeepRx` (Table III, `14.5×` FLOPs 절감)에서 검증된 전단 디노이징 + 희소 파일럿 잔차·마스크 패러다임을 그대로 구현합니다.
   - $z_{\text{SP}} \in \mathbb{R}^{B \times 4}$: `z0`(정합 후 84-SC 직교 시간차분 기반 Blind Log-SNR), `z1`($\Delta k=32 / 960\text{ kHz}$ 112쌍 상관 기반 $1 - \hat{\rho}_{f,32}$ 지연 확산 프록시), `z2`(직교 도플러 프록시), `z3`($|\hat{\omega}_f|$).
   - **고SNR `-2.30 dB` 승리의 이유**: Stage A 없이 원시 `LS + 1D Interp`만 사용하는 `A0`는 `[+5, +10] dB`에서 `-17.591 dB`에 그친 반면, `A3`는 **`-19.886 dB`**로 정확히 **`-2.295 dB` (`-2.30 dB`)** 앞섭니다. 고SNR에서는 $\alpha_{\text{conf}} \to 1$이 되어 STO/CFO 위상 기울기를 결정론적으로 제거하고, `Comb-4 60/240 DFT`가 1D 직선 보간의 현(chord) 진폭 감쇠를 완전히 없애며, `z_SP`가 지연 확산·도플러 정보를 FiLM으로 직접 전달하기 때문입니다.

---

### 2.2 Stage B `ConvSepSSBBlock` 및 `Bridge-Gap`이 전 속도에서 `-0.59 dB` 우세한 이유

Stage B(`ConvSepSSBNet`, [`src/models/sp_sepmixer.py`](../src/models/sp_sepmixer.py))는 48개 활성 RB 토큰(`[B, 48, d]`)을 물리적 2D RB 격자 `[B, d, 20, 3]`에 배치(Scatter)하여 분리형 2D 깊이별 합성곱(`dwconv_tf (5×3)` → `GELU` → `dwconv_dil (5×1, dilation=(3,1))`)을 수행한 뒤, 다시 48개 토큰으로 수집(Gather)하고 `SE` + `Blind SP-FiLM` + `2× Channel-MLP`를 통과시킵니다.

#### 왜 `Zero-Gap`의 `dwconv_dil (5×1, d=3)`에서 수용야 단절이 발생하는가?

`[B, d, 20, 3]` 격자에서 `l=2` 심볼의 중앙 12개 RB인 `[4:16, 1]`(`k=48..191`)에는 SSS 및 보호 대역이 위치해 활성 PBCH 토큰이 존재하지 않습니다.
- **`Zero-Gap` 모드 (`A4-Base`)**: `_scatter_to_grid`가 `[4:16, 1]`을 `0`으로 채우고, `dwconv_tf` 뒤에도 `gap_mask`를 곱해 `[4:16, 1]`을 다시 `0`으로 강제 초기화합니다.
- 이 상태에서 순수 주파수 축 팽창 합성곱인 `dwconv_dil (kernel=(5, 1), dilation=(3, 1))`이 실행되면, 각 RB $r$은 주파수 오프셋 $\{r-6,\; r-3,\; r,\; r+3,\; r+6\}$을 샘플링합니다.
  - 하단 PBCH 대역($l=2_{\text{lo}},\; r \in \{0,1,2,3\}$)에서 $r+3$ (for $r\ge 1$)과 $r+6$ (for $r\in\{0..3\}$) 탭은 **모두 `0`으로 마스킹된 `[4:16, 1]` 내부를 참조**하며, $r=0..3$에서 $r+6 \in \{6..9\} < 16$이므로 상단 대역($r \in \{16..19\}$)에도 전혀 도달하지 못합니다.
  - 상단 PBCH 대역($l=2_{\text{hi}},\; r \in \{16,17,18,19\}$) 역시 $r-3$과 $r-6$ 탭이 모두 `0`인 `[4:16, 1]`에 갇힙니다.
  - 결과적으로 **`l=2`의 유효 PBCH 토큰 8개는 5-탭 `dwconv_dil` 중 1~2개 탭만 유효하고 나머지 3~4개 탭이 `0`으로 절단되는 심각한 수용야 단절(receptive-field discontinuity)**을 겪습니다.

#### 왜 `Bridge-Gap` (`0.5 * (G_l1 + G_l3)`)은 `150 km/h`에서도 `< 0.01` 코히런스 오차로 2D 필터링을 복원하는가?

`A3 (Bridge-Gap)`는 `_scatter_to_grid` 시점에 비어 있는 `[4:16, 1]`을 인접 심볼의 평균으로 초기화하고 `dwconv_dil` 완료 전까지 `gap_mask`를 적용하지 않습니다(`Gather` 시점에만 `[4:16, 1]`을 버림).
$$G[:, :, 4:16, 1] = \frac{1}{2}\big(G[:, :, 4:16, 0] + G[:, :, 4:16, 2]\big)$$

1. **초고속 이동(`150 km/h`)에서도 `< 0.01` 코히런스 오차**:
   - $f_c = 3.5\text{ GHz}$, $v_{\text{UE}} = 150\text{ km/h}$에서 최대 도플러 천이는 $f_d = 486.4\text{ Hz}$이며, 30 kHz SCS Normal CP 심볼 간격은 $T_{\text{sym}} = \frac{1024 + 72}{30.72\times 10^6} \approx 35.677\,\mu\text{s}$ (`35.7 μs`)입니다.
   - 1심볼 간격의 위상 회전 각도는 $2\pi f_d T_{\text{sym}} \approx 0.109\text{ rad}$에 불과해 단일 심볼 코히런스 손실 $1 - J_0(2\pi f_d T_{\text{sym}}) \approx 0.00297 < 0.01$입니다.
   - 특히 `0.5 * (G_l1 + G_l3)`는 $l=2$를 중심으로 좌우 대칭 시점($t - T_{\text{sym}}, t + T_{\text{sym}}$)을 평균하는 **중앙선형보간**이므로 1차 시간 위상 기울기(도플러/잔류 CFO)가 정반대 부호로 상쇄되며, 정규화 보간 오차 $\mathbb{E}[|h(t) - \frac{1}{2}(h(t-T)+h(t+T))|^2]/\mathbb{E}[|h|^2] = 1.5 - 2J_0(\theta) + 0.5J_0(2\theta) \approx 1.33\times 10^{-5} \ll 0.01$입니다.
2. **연속 2D 공간 필터링 복원 + `~3 dB` 잡음 평균 이득**:
   - `[4:16, 1]`이 연속적인 채널 특징으로 채워짐으로써 `dwconv_tf (5×3)` 경계의 급격한 영-절벽(zero cliff)이 사라지고, `dwconv_dil (5×1, d=3)`이 `l=2` 전체 20-RB 축에 걸쳐 5개 탭 모두를 정상 작동시킵니다.
   - 동시에 두 심볼 평균으로 브리지 영역의 독립 잡음 분산이 절반(`~3 dB` 감소)으로 줄어듭니다.
3. **`run_12` 전 속도 구간 실측 검증 (`test_split_breakdowns.json`)**:

| UE 속도 구간 | 샘플 수 (`N`) | `Base (Zero-Gap)` [dB] | `A3 (Bridge-Gap)` [dB] | `A3 - Base` 개선폭 [dB] | `MLP-Mixer` [dB] |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `[0, 10) km/h` (정지/저속) | 615 | -11.027 | **-11.645** | **-0.618** | -12.338 |
| `[10, 50) km/h` (중속) | 770 | -11.521 | **-12.121** | **-0.599** | -12.825 |
| `[50, 150] km/h` (고속) | 615 | -10.879 | **-11.440** | **-0.561** | -12.289 |
| **전체 평균 (`Overall`)** | **2,000** | **-11.172** | **-11.765** | **-0.593 (`-0.59`)** | **-12.511** |

실측 결과 `Bridge-Gap`은 정지(`[0,10)`)에서 `-0.618 dB`, 고속(`[50,150]`)에서도 `-0.561 dB`로 **모든 속도 대역에서 일관되게 약 `-0.59 dB`의 성능 향상**을 달성했습니다.

---

### 2.3 `A3 (v1)` vs `SP-SepMixer v2` 블록 내부 구조 비교 (Mermaid)

```mermaid
flowchart TB
    subgraph V1["A3: SP-SepMixer v1 Bridge-Gap (L=2, d=40)"]
        direction TB
        V1_IN["Tokens x [B, 48, d]\n& Standardized z_sp [B, 4]"] --> V1_SP["sp_mlp: Linear(4,16) -> GELU\n-> Linear(16, 2*d*L) -> (gamma_l, beta_l)"]
        V1_IN --> V1_LN1["norm1(x) [B, 48, d]"]
        V1_LN1 --> V1_SC["Scatter to [B, d, 20, 3]\nBridge [4:16, 1] = 0.5*(G_l1 + G_l3)"]
        V1_SC --> V1_DW1["dwconv_tf (5x3) -> GELU\n-> dwconv_dil (5x1, d=3)"]
        V1_DW1 --> V1_GA["Gather 48 active RBs [B, 48, d]"]
        V1_IN --> V1_ADD1["Residual Add: x + local_dwconv_out"]
        V1_GA --> V1_ADD1
        V1_ADD1 --> V1_LN2["u = norm2(x) -> SE(u_bar) * u"]
        V1_SP --> V1_FILM["Blind SP-FiLM: u * (1 + gamma_l) + beta_l"]
        V1_LN2 --> V1_FILM
        V1_FILM --> V1_MLP["channel_mlp (d -> 2d -> d) + Skip"]
        V1_ADD1 --> V1_MLP
        V1_MLP --> V1_HEAD["Head: pre_head_norm -> Linear(d, 24)\n-> Unpatchify Delta_H [B, 2, 576, 1]"]
        V1_SKIP["Hard Residual: 1.0 * x_sp[:, 0:2]"] --> V1_OUT["H_hat_aligned = 1.0 * H_DFT + Delta_H"]
        V1_HEAD --> V1_OUT
    end

    subgraph V2["SP-SepMixer v2 (Upgrade 1 + 2 + 3: L=1 fast / L=2 deep)"]
        direction TB
        V2_IN["Tokens x [B, 48, d]\n& Standardized z_sp [B, 4]"] --> V2_SPH["Shared sp_h = GELU(Linear(4, 16)(z_sp))"]
        V2_SPH --> V2_FILM_H["film_head: Linear(16, 2*d*L) -> (gamma_l, beta_l)"]
        V2_SPH --> V2_SHR_H["Upgrade 2: shrink_gate_head\nLinear(16, 48) -> Sigmoid -> repeat_12 -> g_576 [B, 1, 576, 1]"]
        V2_IN --> V2_LN1["norm1(x) [B, 48, d]"]
        V2_LN1 --> V2_SC["Local Branch: Scatter + Bridge-Gap\n-> dwconv_tf (5x3) -> GELU -> dwconv_dil (5x1, d=3) -> Gather"]
        V2_LN1 --> V2_GLB["Upgrade 1: Low-Rank Global Token Mixer (r=16)\nLinear(48, 16) -> GELU -> Linear(16, 48)"]
        V2_IN --> V2_ADD1["Combined Residual:\nx = x + local_dwconv_out + global_out"]
        V2_SC --> V2_ADD1
        V2_GLB --> V2_ADD1
        V2_ADD1 --> V2_LN2["u = norm2(x) -> SE(u_bar) * u"]
        V2_FILM_H --> V2_FILM["Blind SP-FiLM: u * (1 + gamma_l) + beta_l"]
        V2_LN2 --> V2_FILM
        V2_FILM --> V2_MLP["channel_mlp (d -> 2d -> d) + Skip"]
        V2_ADD1 --> V2_MLP
        V2_MLP --> V2_HEAD["Head: pre_head_norm -> Linear(d, 24)\n-> Unpatchify Delta_H_aligned [B, 2, 576, 1]"]
        V2_DFT["x_sp[:, 0:2] (H_DFT I/Q)"] --> V2_MUL["Real Shrinkage Gate: g_576 * x_sp[:, 0:2]"]
        V2_SHR_H --> V2_MUL
        V2_MUL --> V2_OUT["H_hat_aligned = g_576 * H_DFT + Delta_H_aligned"]
        V2_HEAD --> V2_OUT
    end
```

---

## 3. `run_12` 실측 기반 `A3`의 3가지 구조적 한계 진단

### 3.1 `run_12` SNR 구간별 정밀 성능표 (`Test N = 2,000`)

아래 표는 [`results/run_12_sp_sepmixer_144re/test_split_breakdowns.json`](../results/run_12_sp_sepmixer_144re/test_split_breakdowns.json)에서 추출한 `by_snr_db` 576-RE Mean NMSE (`dB`) 실측치입니다.

| SNR 구간 (`N`) | `LS+1D` | `A1` (Stage A) | `A0` (No Stage A) | `A2` (No FiLM) | `Base` (Zero-Gap) | **`A3` (Bridge-Gap)** | `MLP-Mixer` (`L=1,C=64`) | `CE-ViT` *(Oracle)* | `Oracle LMMSE` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`[-15, -10)` dB** (`427`) | +11.042 | +8.855 | -3.697 | -2.537 | -3.112 | **-3.696** | **-5.332** | -5.725 | -8.107 |
| **`[-10, -5)` dB** (`384`) | +6.057 | +3.879 | -7.346 | -6.492 | -6.715 | **-7.533** | **-9.524** | -9.831 | -11.422 |
| **`[-5, 0)` dB** (`386`) | +1.210 | -0.945 | -10.816 | -10.971 | -11.146 | **-11.716** | **-12.749** | -13.043 | -14.220 |
| **`[0, 5)` dB** (`387`) | -3.680 | -5.731 | -14.567 | -15.568 | -15.742 | **-16.187** | **-16.236** | -16.572 | -17.832 |
| **`[5, 10]` dB** (`416`) | -8.939 | -10.842 | -17.591 | -19.194 | -19.331 | **-19.886** | -18.949 | -19.684 | -21.271 |
| **Overall (`2,000`)** | **+1.183** | **-0.911** | **-10.765** | **-10.910** | **-11.172** | **-11.765** | **-12.511** | **-12.928** | **-14.543** |

이 표는 매우 명확한 패턴을 드러냅니다.
- **`[+5, +10] dB`**: `A3` (`-19.886 dB`)가 `MLP-Mixer` (`-18.949 dB`)를 **`-0.937 dB`**, `CE-ViT` (`-19.684 dB`)를 **`-0.202 dB`** 압도하며 Oracle LMMSE와의 격차를 단 `1.385 dB`까지 좁힙니다.
- **`[-15, -5) dB`**: 반면 극저 SNR에서는 `A3`가 `MLP-Mixer` 대비 `-1.636 dB` (`[-15,-10)`), `-1.991 dB` (`[-10,-5)`) 뒤처지며, 심지어 Stage A가 없는 `A0`(`-3.697 dB`)보다도 `[-15,-10) dB`에서 개선이 없습니다(`-3.696 dB`).

### 3.2 3가지 구조적 한계의 수학적 진단

1. **한계 1 — `-15 dB`에서의 무수축 고정 잔차 스킵 (`1.0 * H_DFT + Delta_H`)**:
   - Stage A의 직사각형 25-탭 DFT 창은 $60$개 Comb-4 부반송파 중 $25/60 = 41.7\%$ (`~42%`)의 원시 백색잡음 분산을 감쇠 없이 통과시킵니다(Edfors et al., IEEE VTC 1996, Sec. III-B, Eq. 7, p. 925 대비 SNR 적응 수축 $\delta_k$ 부재).
   - Edfors et al. (Eq. 7)에 따르면 최적 LMMSE는 유지된 모드마다 실수 스칼라 $\delta_k = \frac{\lambda_k}{\lambda_k + \beta/\text{SNR}} \in (0, 1)$ ($\beta=1$, QPSK DM-RS)로 수축해야 합니다. $-15\text{ dB}$ ($\text{SNR} \approx 0.0316$)에서는 $\delta_k \ll 1$이 되어야 하지만, `A3`는 출력단에서 $\hat{H}_{\text{aligned}} = 1.0 \cdot x_{\text{sp}}[:, 0:2] + \Delta H_{\text{aligned}}$로 가중치 `1.0`을 강제합니다.
   - 따라서 경량 Stage B의 $\Delta H_{\text{aligned}}$가 매 샘플마다 거대한 잡음 성분 `-0.9 * H_DFT`를 역부호로 합성해 빼내야 하는 비효율이 발생합니다(`A2` No-FiLM이 `[-15,-10) dB`에서 `-2.537 dB`까지 떨어지고, `A3`도 `-3.696 dB`에서 정체되는 직접 원인).

2. **한계 2 — 국소 DW-Conv의 전역 48-RB Wiener 코히런트 평균 부재**:
   - `dwconv_tf (5×3)`와 `dwconv_dil (5×1, d=3)`은 물리적 2D 격자 내 국소 이웃과 단일 심볼 내 희소 팽창 위치만 결합합니다.
   - SNR `-15 ~ -5 dB`에서는 국소 5~13 RB 내의 신호 에너지가 잡음에 파묻히기 때문에, **전 대역 48개 PBCH RB($l=1, 2, 3$ 전체)에 걸친 전역 Wiener 코히런트 평균화**가 필수적입니다. `MLP-Mixer`가 저SNR에서 강한 이유는 `Token-MLP (48 -> 128 -> 48)`가 매 블록마다 48개 전체 토큰을 전역 선형 투영으로 동시 결합하기 때문입니다.

3. **한계 3 — `L=2` 깊이의 CUDA 커널 실행 오버헤드 (`2.3036 ms` vs `0.7233 ms`)**:
   - `A3`의 총 연산량은 `1.8012 MFLOPs`로 `MLP-Mixer` (`5.0170 MFLOPs`)보다 **64.1% 적지만**, GPU eager 지연 시간은 `2.3036 ms/SSB`로 `MLP-Mixer` (`0.7233 ms/SSB`)보다 **3.18배 느립니다**.
   - 배치당 FLOPs가 수 MFLOPs 수준인 초경량 모델에서는 GPU 연산기가 포화되지 않고 **커널 실행 지연(kernel launch overhead)과 메모리 왕복 횟수**가 지연 시간을 지배합니다. `L=2` 블록 구조는 `LayerNorm` → `Scatter(slice/cat/stack)` → `dwconv_tf` → `GELU` → `dwconv_dil` → `Gather(cat/transpose)` → `LayerNorm` → `SE` → `FiLM` → `channel_mlp` 시퀀스를 2회 직렬 반복하므로 CUDA 커널 수가 과다합니다.

---

## 4. `SP-SepMixer v2` 개선 구조의 논리적 도출

`SP-SepMixer v2`는 검증된 **`A3` 기반**(`Stage A` `49,375` FLOPs + `gap_mode="bridge_gap"` + `Blind SP-FiLM` + `SE`) 위에 다음 **3가지 핵심 업그레이드**를 정확히 결합합니다.

### 4.1 Upgrade 1 — 저랭크 전역 48-RB 토큰 혼합기 (`global_token_rank = 16`)

Sub-block 1에서 `norm1(x)` (`[B, 48, d]`)의 출력을 국소 2D Depthwise 경로(`Bridge-Gap` + `dwconv_tf` + `dwconv_dil`)와 **병렬(parallel)**로 저랭크 전역 토큰 MLP에 통과시켜 합산합니다.

- **수식 및 텐서 형상**:
  $$x_{\text{norm}} = \operatorname{norm1}(x) \in \mathbb{R}^{B \times 48 \times d}$$
  $$\text{local\_dwconv\_out} = \operatorname{Gather}\Big(\texttt{dwconv\_dil}\big(\operatorname{GELU}(\texttt{dwconv\_tf}(\operatorname{Scatter}_{\text{bridge}}(x_{\text{norm}})))\big)\Big) \in \mathbb{R}^{B \times 48 \times d}$$
  $$\text{global\_out} = \texttt{global\_token\_mlp}\big(x_{\text{norm}}^\top\big)^\top \in \mathbb{R}^{B \times 48 \times d}, \qquad \texttt{global\_token\_mlp}: \text{Linear}(48, 16) \to \text{GELU} \to \text{Linear}(16, 48)$$
  $$x \leftarrow x + \text{local\_dwconv\_out} + \text{global\_out}$$
- **파라미터 및 FLOPs (블록당)**:
  - 파라미터: $(48 \times 16 + 16) + (16 \times 48 + 48) = 784 + 816 =$ **`1,600` params/block**.
  - MACs / FLOPs: 채널 $d$가 배치 축 역할을 하므로 블록당 $d \times (48\cdot 16 + 16\cdot 48) = 1,536 \cdot d$ MACs = **`3,072 * d` FLOPs/block**.
- **수학적 근거 (Edfors et al., IEEE VTC 1996, Sec. III-B, Fig. 4, p. 925)**:
  - Edfors et al.은 Landau–Pollak 정리에 의해 대역폭 $B$, 최대 지연 $T$인 OFDM 채널 주파수 상관 행렬의 유효 부분공간 차원이 **$2BT + 1$**에 집중됨을 증명했습니다.
  - 7.2 MHz SSB 대역폭($240 \times 30\text{ kHz}$)과 Normal CP($T_{\text{CP}} = 2.344\,\mu\text{s}$)에서 유효 랭크는 $2BT + 1 \approx 7.2\text{ MHz} \times 2.344\,\mu\text{s} + 1 \approx \mathbf{17.9}$입니다.
  - 따라서 48개 RB 토큰 간 전역 Wiener 코히런트 결합을 수행하는 데 `MLP-Mixer`처럼 `48 -> 128 -> 48`로 과확장할 필요가 없으며, 물리적 유효 차원에 정합된 **`rank = 16` 병목 (`48 -> 16 -> 48`)**만으로 저SNR(`[-15, -5) dB`) 전역 평균화 능력을 복원하면서 `MLP-Mixer` `Token-MLP`(`12,464` params, `1,572,864` FLOPs) 대비 **파라미터 `7.8×` 절감**(`1,600` vs `12,464`) 및 **FLOPs `~10–13×` 절감**(`d=48`일 때 `147,456` FLOPs = `10.7×`, `d=40`일 때 `122,880` FLOPs/block = `12.8×`)을 달성합니다.

### 4.2 Upgrade 2 — RB별 Blind-SNR 실수 스칼라 수축 잔차 게이트 (`use_shrink_gate = True`)

기존 `sp_mlp`의 1층 은닉 표현 $h_{\text{sp}} \in \mathbb{R}^{B \times 16}$을 공유하고, 경량 선형 헤드 `shrink_gate_head`를 추가하여 48개 RB별 실수 스칼라 수축 계수 $g_{576}$을 생성합니다.

- **수식 및 초기화**:
  $$h_{\text{sp}} = \operatorname{GELU}\big(\operatorname{Linear}(4, 16)(\tilde{z}_{\text{SP}})\big) \in \mathbb{R}^{B \times 16}$$
  $$g_{48} = \sigma\big(\texttt{shrink\_gate\_head}(h_{\text{sp}})\big) \in (0, 1)^{B \times 48}, \qquad \texttt{shrink\_gate\_head}: \text{Linear}(16, 48)$$
  - **초기화 규칙**: `weight = 0`, `bias = +1.5`로 초기화하여 학습 시작 시 $g_{48} = \sigma(+1.5) \approx \mathbf{0.818}$ (`0.8176`)에서 안정적으로 출발합니다.
  - **12-SC 반복 확장 및 위상 보존 출력**:
    $$g_{576} = g_{48}.\text{repeat\_interleave}(12, \text{dim}=1).\text{reshape}(B, 1, 576, 1) \in (0, 1)^{B \times 1 \times 576 \times 1}$$
    $$\hat{H}_{\text{aligned}} = g_{576} \odot x_{\text{sp}}[:, 0:2] + \Delta H_{\text{aligned}}$$
    여기서 $g_{576}$은 실수 스칼라로서 각 RE의 I/Q 두 채널에 **동일한 양수 배율**로 곱해지므로, $H_{\text{DFT}}$의 복소 위상 $\arg(H_{\text{DFT}})$를 절대 왜곡하지 않습니다.
- **추가 비용**:
  - 파라미터: `16 * 48 + 48 = 816` params (`sp_mlp`의 `Linear(4, 16)`은 FiLM과 공유).
  - MACs / FLOPs: `16 * 48 = 768` MACs = **`1,536` FLOPs**.
- **수학적 근거 (Edfors et al., IEEE VTC 1996, Eq. 7, p. 925)**:
  - Edfors et al. Eq. (7)의 최적 SVD-LMMSE 수축 계수 $\delta_k = \frac{\lambda_k}{\lambda_k + \beta/\text{SNR}} \in (0, 1)$와 동일한 원리로, `g_576`는 `z_sp`가 전달하는 Blind Log-SNR 및 주파수 선택성·도플러 정보를 바탕으로 `-15 dB` 구간에서는 $g_{576} \to 0.1$ 수준으로 $H_{\text{DFT}}$의 `~42%` 잔류 백색잡음을 선형 차단하고, `+10 dB` 구간에서는 $g_{576} \to 1.0$으로 유지하여 고SNR `A3` 정밀도를 해치지 않습니다.

### 4.3 Upgrade 3 — 깊이/지연시간 변형 (`L=1` 고속형 vs `L=2` 심층형)

저랭크 전역 토큰 혼합기(`Upgrade 1`)가 단일 블록 내에서도 48개 전 대역 RB 상호작용을 완결하므로, 블록 깊이를 `L=1`로 축소하고 채널 폭 $d$를 조절한 고속 변형을 함께 설계할 수 있습니다.

- **`v2-L1 (d=48, L=1)` (고속·주력 경량형)**: `22,452` params (`-54.3%` vs `MLP-Mixer`), `1,541,504` NN FLOPs, **`1.5909 MFLOPs` E2E (`-68.3%`)** — `L=2` 대비 CUDA 커널 실행 횟수를 절반으로 줄여 GPU 지연을 극적으로 단축.
- **`v2-L2 (d=40, L=2)` (심층·고정밀형)**: `29,060` params (`-40.8%`), `1,999,104` NN FLOPs, **`2.0485 MFLOPs` E2E (`-59.2%`)** — `A3`와 동일한 `d=40, L=2` 뼈대 위에서 Upgrade 1·2의 순수 구조 이득을 검증.
- **`v2-L1-Wide (d=64, L=1)` (1:1 폭 정합형)**: `33,704` params (`-31.4%`), `2,449,024` NN FLOPs, **`2.4984 MFLOPs` E2E (`-50.2%`)** — `MLP-Mixer (L=1, C=64)`와 동일한 깊이·폭(`L=1, d=64`) 조건에서 1:1 대결.

### 4.4 `SP-SepMixer v2` 레이어별 파라미터 및 FLOPs 정밀 산출표 (`B = 1`)

`src/eval/metrics.py:profile_model_complexity()` 규약(`nn.Conv2d` + `nn.Linear` 훅, `FLOPs = 2 * MACs`, `bias=True`)으로 산출한 3종 변형의 정확한 레이어별 수치입니다.

| 모듈 / 레이어 | `v2-L1 (d=48, L=1)`<br/>Params / NN FLOPs | `v2-L2 (d=40, L=2)`<br/>Params / NN FLOPs | `v2-L1-Wide (d=64, L=1)`<br/>Params / NN FLOPs |
| :--- | ---: | ---: | ---: |
| **Stem** (`input_proj` `Linear(60,d)` + `pos_embed`) | 5,232 / 276,480 | 4,360 / 230,400 | 6,976 / 368,640 |
| **Shared `sp_mlp` fc1** (`Linear(4,16)`) | 80 / 128 | 80 / 128 | 80 / 128 |
| **FiLM Head** (`Linear(16, 2*d*L)`) | 1,632 / 3,072 | 2,720 / 5,120 | 2,176 / 4,096 |
| **Shrinkage Gate Head** (`Linear(16, 48)`) | 816 / 1,536 | 816 / 1,536 | 816 / 1,536 |
| **`LayerNorm`** (`norm1, norm2` × `L` + `pre_head_norm`) | 288 / 0 | 400 / 0 | 384 / 0 |
| **`dwconv_tf` + `dwconv_dil`** (`× L`, `Bridge-Gap`) | 1,056 / 115,200 | 1,760 / 192,000 | 1,408 / 153,600 |
| **`global_token_mlp`** (`48→16→48` `× L`) | 1,600 / 147,456 | 3,200 / 245,760 | 1,600 / 196,608 |
| **`se`** (`d→d/4→d` `× L`) | 1,212 / 2,304 | 1,700 / 3,200 | 2,128 / 4,096 |
| **`channel_mlp`** (`d→2d→d` `× L`) | 9,360 / 884,736 | 13,040 / 1,228,800 | 16,576 / 1,572,864 |
| **Head** (`output_proj` `Linear(d, 24)`) | 1,176 / 110,592 | 984 / 92,160 | 1,560 / 147,456 |
| **Stage B NN 합계** (`Params` / `NN FLOPs`) | **22,452** / **1,541,504** | **29,060** / **1,999,104** | **33,704** / **2,449,024** |
| **Stage A SP FLOPs** | **49,375** | **49,375** | **49,375** |
| **End-to-End Total MFLOPs** | **1.5909 MFLOPs** (`-68.3%`) | **2.0485 MFLOPs** (`-59.2%`) | **2.4984 MFLOPs** (`-50.2%`) |

*(주: 위 표의 `LayerNorm` 288 / 400 / 384 params는 블록 내 `norm1, norm2`와 `pre_head_norm`을 합산한 값이며, `Head` 행은 `output_proj` 단독 수치입니다. 전체 합산 시 `22,452`, `29,060`, `33,704`로 정확히 일치합니다.)*

### 4.5 전체 아키텍처 비교 및 `run_13` 검증 추적표

| 기법 / 모델 | Blind 여부 | Params (`vs Mixer`) | Stage B NN FLOPs | Stage A SP FLOPs | Total MFLOPs E2E (`vs Mixer`) | Mean NMSE 576 [dB] | GPU ms/SSB |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MLP-Mixer (L=1, C=64, drop=0.0)` | Blind | 49,096 (기준) | 5,013,504 | 3,456 | 5.0170 (기준) | -12.511 | 0.7233 |
| `A3: SP-SepMixer v1 Bridge-Gap (d=40, L=2)` | Blind | 25,044 (-49.0%) | 1,751,808 | 49,375 | 1.8012 (-64.1%) | -11.765 | 2.3490 |
| **`SP-SepMixer v2-L1 (d=48, L=1)`** | Blind | **22,452 (-54.3%)** | **1,541,504** | 49,375 | **1.5909 (-68.3%)** | **-11.612** | **1.7787** |
| **`SP-SepMixer v2-L2 (d=40, L=2)`** | Blind | **29,060 (-40.8%)** | **1,999,104** | 49,375 | **2.0485 (-59.2%)** | **-12.113** | **2.8336** |
| **`SP-SepMixer v2-L1-Wide (d=64, L=1)`** | Blind | **33,704 (-31.4%)** | **2,449,024** | 49,375 | **2.4984 (-50.2%)** | **-12.000** | **1.7848** |
| `CE-ViT (Token, L=1, d=128)` *(Oracle 토큰)* | Oracle | 146,264 (+197.9%) | 14,426,688 | 3,456 | 14.4301 (+187.6%) | -12.928 | 1.1253 |
| `Genie-Aligned Empirical Oracle LMMSE` | Oracle | 0 | 0 | — | 4.8161 | -14.543 | N/A |

### 4.6 `run_13` SNR 구간별 실측 검증 결과 (`Test N = 2,000`, `Max |LS_local - LS_ref| = 0.0 dB`)

[`results/run_13_sp_sepmixer_v2_144re/test_split_breakdowns.json`](../results/run_13_sp_sepmixer_v2_144re/test_split_breakdowns.json)의 5개 SNR 구간별 576-RE Mean NMSE (`dB`) 실측치입니다.

| SNR 구간 (`N`) | `A3` (v1 Bridge) | **`v2-L1` (`d=48`)** | **`v2-L2` (`d=40`)** | **`v2-L1-Wide` (`d=64`)** | `MLP-Mixer` (`L=1,C=64`) | `CE-ViT` *(Oracle)* | `Oracle LMMSE` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`[-15, -10)` dB** (`427`) | -3.696 | -3.399 | **-4.129** | -3.923 | -5.332 | -5.725 | -8.107 |
| **`[-10, -5)` dB** (`384`) | -7.533 | -7.058 | **-8.127** | -7.760 | -9.524 | -9.831 | -11.422 |
| **`[-5, 0)` dB** (`386`) | -11.716 | -11.421 | **-12.072** | -11.938 | -12.749 | -13.043 | -14.220 |
| **`[0, 5)` dB** (`387`) | -16.187 | -16.300 | -16.347 | **-16.458** | -16.236 | -16.572 | -17.832 |
| **`[5, 10]` dB** (`416`) | -19.886 | -20.064 | -20.084 | **-20.113** | -18.949 | -19.684 | -21.271 |
| **Overall (`2,000`)** | **-11.765** | **-11.612** | **-12.113** | **-12.000** | **-12.511** | **-12.928** | **-14.543** |

- **전 구간 일관 개선 (`v2-L2` & `v2-L1-Wide` vs `A3`)**: `v2-L2`는 전체 평균에서 `A3` 대비 **`-0.348 dB`** (`-11.765` → **`-12.113 dB`**) 향상되며 `MLP-Mixer`와의 격차를 `0.398 dB`로 축소(`-59.2%` FLOPs, `-40.8%` Params)했고, 특히 저SNR `[-15,-10)`에서 **`-0.433 dB`**, `[-10,-5)`에서 **`-0.594 dB`**를 회복했습니다.
- **양의 SNR 전 구간(`0 ~ +10 dB`) `MLP-Mixer` 추월 & `-20 dB` 돌파**: `v2-L1`, `v2-L2`, `v2-L1-Wide` 3종 모두 `[0, 5)` dB와 `[5, 10]` dB에서 `MLP-Mixer`를 추월했으며, `[5, 10]` dB에서 전원 **`-20.06 ~ -20.11 dB`**를 기록해 `MLP-Mixer` 대비 **`-1.12 ~ -1.16 dB`**, Oracle `CE-ViT` 대비 **`-0.38 ~ -0.43 dB`** 우위를 달성했습니다.
- **`L=1` 고속형 지연 단축**: `v2-L1-Wide (d=64, L=1)`는 `A3 (L=2)` 대비 평균 NMSE를 **`-0.235 dB`** (`-11.765` → `-12.000 dB`) 개선하면서도 GPU 지연 시간을 `2.349 ms` → **`1.785 ms`** (`-24.0%`)로 단축했습니다.

---

## 5. 검증된 원문 논문 근거 매핑표 (`AGENTS.md` 준수)

아래 표의 모든 논문은 로컬 저장소(`docs/ML-CE/` 및 `docs/ML-Common/`)에 PDF 원문이 확보되어 있으며, [`docs/PAPER_EXTRACTION_SP_SEPMIXER_KO.md`](PAPER_EXTRACTION_SP_SEPMIXER_KO.md) 및 [`docs/LIGHTWEIGHT_SP_DL_CE_DESIGN_KO.md`](LIGHTWEIGHT_SP_DL_CE_DESIGN_KO.md) 섹션 7에서 본문 수식·절·표·페이지를 직접 대조 검증한 자료만 기재하였습니다.

| 번호 | 서지 정보 및 로컬 검증 PDF 경로 | 검증된 절·수식·표·페이지 | `SP-SepMixer` (`A3` / `v2`) 적용 요소 |
| :---: | :--- | :--- | :--- |
| **1** | **J.-J. van de Beek et al.**, *"On channel estimation in OFDM systems,"* IEEE VTC 1995, pp. 815–819.<br/>[`docs/ML-CE/On_channel_estimation_in_OFDM_systems.pdf`](ML-CE/On_channel_estimation_in_OFDM_systems.pdf) | Sec. III-B Eqs. (16)–(17), Sec. IV-A (`LS-K` DFT 지연 창 필터링) | Stage A 60/240 Comb-4 25-탭 지연 창(`L_pos=13, L_neg=12`) 직교 잡음 억제 |
| **2** | **O. Edfors et al.**, *"OFDM channel estimation by singular value decomposition,"* IEEE VTC 1996, pp. 923–927.<br/>[`docs/ML-Common/OFDM_channel_estimation_by_singular_value_decomposition.pdf`](ML-Common/OFDM_channel_estimation_by_singular_value_decomposition.pdf) | Sec. III-A Eq. (5) (pp. 924–925); **Sec. III-B Eqs. (6)–(9) & Fig. 4 (p. 925)** Landau–Pollak 차원 $2BT+1 \approx 17.9$, 수축 $\delta_k = \frac{\lambda_k}{\lambda_k + \beta/\text{SNR}}$; Sec. III-C Eqs. (10)–(11) | Stage A 대칭 창 절단 방지 근거 + **`v2` Upgrade 1 (`global_token_rank=16` ≈ 17.9)** + **`v2` Upgrade 2 (`shrink_gate_head` 실수 스칼라 SNR 수축)** |
| **3** | **M. Speth et al.**, *"Optimum receiver design for wireless broad-band systems using OFDM—Part I & II,"* IEEE TCOM Nov. 1999 (pp. 1668–1677) & Apr. 2001 (pp. 571–578).<br/>[`Part I`](ML-Common/Optimum_receiver_design_for_wireless_broad-band_systems_using_OFDM._I.pdf), [`Part II`](ML-Common/Optimum_receiver_design_for_wireless_broad-band_systems_using_OFDM._2.pdf) | Part I Sec. IV-B Eq. (33), Sec. IV-C Eqs. (39)–(40), (42), (47) ($\sigma_\Omega^2 \approx -30.0\text{ dB}$, $\sigma_{\text{fad}}^2 \approx -33.6\text{ dB}$); Part II Sec. IV-C-4 Eqs. (13)–(14) (p. 575) $\|H_k\|^2$ MRC, Sec. IV-D Eq. (20) | Stage A `r_f`/`r_t13` MRC 위상 추정, 역회전 부호, `±7 kHz` 비모호 범위 및 ICI 무보상 정당성 |
| **4** | **I. Tolstikhin et al.**, *"MLP-Mixer: An all-MLP Architecture for Vision,"* NeurIPS 2021.<br/>[`docs/ML-CE/NeurIPS-2021-mlp-mixer-an-all-mlp-architecture-for-vision-Paper.pdf`](ML-CE/NeurIPS-2021-mlp-mixer-an-all-mlp-architecture-for-vision-Paper.pdf) | Sec. 2 Eq. (1), Fig. 1 (p. 3), Table 1 | Pre-LN 토큰/채널 분리 혼합 구조, 비교 기준선(`L=1, C=64`) 및 `v2` 전역 토큰 혼합기 비교 기준 |
| **5** | **A. Trockman & J. Z. Kolter**, *"Patches Are All You Need?,"* TMLR 2023 (arXiv:2201.09792v1).<br/>[`docs/ML-Common/Patches Are All You Need.PDF`](ML-Common/Patches%20Are%20All%20You%20Need.PDF) | Sec. 2 Eqs. (1)–(3) (p. 2), App. B Table 3 (p. 11), App. B.1 (p. 12) | Stage B `12×1` RB 패치 Stem + 대형 깊이별 공간 혼합(`BN → Pre-LN` 다중 SNR 적응) |
| **6** | **Z. Liu et al.**, *"A ConvNet for the 2020s,"* CVPR 2022, pp. 11976–11986.<br/>[`docs/ML-Common/A ConvNet for the 2020s.pdf`](ML-Common/A%20ConvNet%20for%20the%202020s.pdf) | Sec. 2.4–2.6 Fig. 4 (pp. 4–5), **App. A.1 (p. 9)** Isotropic LayerScale 미사용, Table 10 (p. 11) | Stage B Isotropic `L=1/2` 블록에서 LayerScale 배제 및 `dwconv_dil` 뒤 무활성화 규칙 |
| **7** | **J. Hu et al.**, *"Squeeze-and-Excitation Networks,"* CVPR 2018, pp. 7132–7141.<br/>[`docs/ML-Common/Squeeze-and-Excitation Networks.pdf`](ML-Common/Squeeze-and-Excitation%20Networks.pdf) | Sec. 3.1 Eqs. (2)–(3) (p. 3), Sec. 6 Table 10 (`r=4`, p. 8), Sec. 6.5 Table 14 (pp. 9–10) | 48-토큰 GAP, `se_reduction = 4`, 잔차 합산 직전(`channel_mlp` 전) SE 배치 |
| **8** | **A. G. Howard et al.**, *"MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications,"* arXiv:1704.04861, 2017.<br/>[`docs/ML-Common/MobileNets- Efficient Convolutional Neural Networks for Mobile Vision Applications.pdf`](ML-Common/MobileNets-%20Efficient%20Convolutional%20Neural%20Networks%20for%20Mobile%20Vision%20Applications.pdf) | Sec. 3.1 Eq. (5) (p. 3), Sec. 3.2 & Table 2 (p. 4) | Depthwise-Separable FLOPs 분해 효율 및 `channel_mlp` 중심 연산량 분포 검증 |
| **9** | **E. Perez et al.**, *"FiLM: Visual Reasoning with a General Conditioning Layer,"* AAAI 2018, pp. 3942–3951.<br/>[`docs/ML-Common/FiLM- Visual Reasoning with a General Conditioning Layer.pdf`](ML-Common/FiLM-%20Visual%20Reasoning%20with%20a%20General%20Conditioning%20Layer.pdf) | Sec. 2.1–2.2 (p. 2), Sec. 4.3 Table 2 (p. 7), **App. 7.2 Eq. (3) (p. 11)** $\gamma = 1 + \Delta\gamma$ | 공유 `sp_mlp`, 비제한 $(\gamma, \beta)$ 잔차 스케일링 `u * (1 + gamma) + beta`, 잔차 분기 내 배치 |
| **10** | **M. Honkala et al.**, *"DeepRx: Fully Convolutional Deep Learning Receiver,"* arXiv:2005.01494v2, 2021.<br/>[`docs/ML-Common/DeepRx.pdf`](ML-Common/DeepRx.pdf) | Sec. III, Table I & III, Fig. 3 (pp. 9–12, 27–29) | 얕은 망에서의 Dilated DW-Conv(`dwconv_dil`) 필수성, 일정 채널 폭(`d≥32`), 희소 파일럿 잔차+마스크 입력(`X_SP`) |
| **11** | **M. Honkala et al.**, *"EqDeepRx: Learning a Scalable and Interference Mitigating MIMO Receiver,"* arXiv:2602.11834v2, 2026.<br/>[`docs/ML-Common/EqDeepRx - Learning a Scalable and Interference Mitigating MIMO Receiver.pdf`](ML-Common/EqDeepRx%20-%20Learning%20a%20Scalable%20and%20Interference%20Mitigating%20MIMO%20Receiver.pdf) | Sec. III, Sec. III-B, Eqs. (11)–(12), Table I & III (pp. 4–8, 13–15) | 전단 파일럿 디노이징의 `14.5×` FLOPs 절감 실증, 1D 분해 DW-Conv, 단위 이득 정규화(`rms_only`) 및 위치 인코딩(`pos_embed`) |
