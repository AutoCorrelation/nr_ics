# `SP-SepMixer` (`A3` → `v2` → OAI 포팅·OTA 평가) 실험 신규 도입 개념 총정리

> 본 문서는 [docs/1207_sepmixer](.) 내 아키텍처 설계([SP_SEPMIXER_A3_V2_ARCHITECTURE_EXPLANATION_KO.md](SP_SEPMIXER_A3_V2_ARCHITECTURE_EXPLANATION_KO.md)), OAI C 포팅([walkthrough.md](walkthrough.md)), 상용 덤프·실시간 OTA 평가([1208_OAI_SSB_CE_OAI_EVAL_REPORT_KO.md](1208_OAI_SSB_CE_OAI_EVAL_REPORT_KO.md)) 문서를 바탕으로 `SP-SepMixer` 실험 과정에서 새롭게 도입·검증된 개념들을 계층별로 정리한 요약본입니다.

---

## 1. Stage A: 결정론적 물리 정합 프론트엔드 (`sp_frontend`, `49,375 FLOPs`)

비-DM-RS 자원(`l=0` PSS, `l=2` SSS/보호 대역)과 Oracle 메타데이터 없이, 오직 **144개 PBCH DM-RS RE**만으로 동작하는 신호처리 기반 전·후처리 계층입니다.

1. **`rms_only` 이득 불변 정규화 (`1,730 FLOPs`)**
   - Comb-4 LS 추정치 $\hat{h}_{\text{LS}}$의 RMS 전력 $s$로 나누어, 임의의 수신 이득(RX gain) 스케일 $g > 0$에 대해 입력이 엄격히 불변이 되도록 정규화합니다 (`EqDeepRx` 근거).
2. **비순환 선행 잡음 분산 추정 ($\hat{\sigma}_{n,\text{pre}}^2$) 및 저SNR 과보상 게이팅 ($\alpha_{\text{conf}}$)**
   - $l=2$ 외곽 24개 부반송파에서 선형 CFO/도플러 드리프트가 상쇄되는 직교 시간차분 $d_{123,\text{raw}}(k) = \tilde{h}_{\text{LS}}(k,2) - \frac{1}{2}(\tilde{h}_{\text{LS}}(k,1)+\tilde{h}_{\text{LS}}(k,3))$로 $\hat{\sigma}_{n,\text{pre}}^2$를 먼저 산출하여 순환 의존성을 차단합니다.
   - $\hat{\sigma}_{n,\text{pre}}^2 \ge \tau_{\text{low}}=0.90$이면 $\alpha_{\text{conf}}=0$, 미만이면 $\operatorname{clip}((1-\hat{\sigma}_{n,\text{pre}}^2)/0.25, 0, 1)$로 위상 기울기 추정을 감쇠시켜 저SNR 잡음 증폭(과보상)을 방지합니다.
3. **$|H_k|^2$ MRC Blind 위상 역회전 정합 ($r_f, r_{t,13}$)**
   - 비정규화 공액곱 합산(Speth et al. Part II)으로 본질적인 $|H_k|^2$ 최대비 결합(MRC) 가중치를 부여해 주파수 기울기($\hat{\omega}_f$)와 심볼 간 기울기($\widehat{\Delta\phi}_t$, 비모호 CFO 범위 $\pm 7,007\text{ Hz}$)를 추정하고 역회전 정합합니다.
   - 3.5 GHz Case C 최대 열화(`|CFO|=525 Hz`, `f_d=486.4 Hz`)에서도 ICI 전력이 $\le -30.0\text{ dB}$로 무시 가능하므로(Speth et al. Part I), 복잡한 ICI 역행렬 대신 위상 정합에 집중합니다.
4. **갭-인식 Comb-4 60/240 균형 양측 DFT (`34,374 FLOPs`)**
   - **시간 브리지 보간:** $l=2$ 중앙 SSS/보호 대역 갭($m \in [12, 47]$)을 `0`-패딩 대신 인접 심볼 평균 $z_2[m] = \frac{1}{2}(z_1[m]+z_3[m])$로 채워 sinc 링잉을 억제합니다.
   - **60/240 이종 DFT 구조:** 60-pt IFFT로 240-pt IFFT와 동일한 지연 분해능($138.89\text{ ns}$)을 `5.35×` 적은 IFFT 연산(`1,772` vs `9,488 FLOPs/sym`)으로 구현합니다.
   - **균형 대칭 25-탭 창 `(L_pos=13, L_neg=12)`:** Step 2의 $\hat{\omega}_f$ 정합으로 선도/LOS 탭이 음의 지연으로 이동하는 현상에 대응해 비대칭 `(21, 4)` 대신 대칭 창을 적용하여 탭 절단 MSE 폭발을 방지하고(`-0.911` vs `-0.848 dB`), 오프셋 위상 보상 $\exp(+j 2\pi v\, n_{\text{signed}} / 240)$ 후 240-pt FFT로 $H_{\text{DFT}, 576}$을 복원합니다.
5. **5채널 잔차·마스크 입력 ($X_{\text{SP}}$) 및 4차원 Blind 물리 프록시 ($z_{\text{SP}}$)**
   - $X_{\text{SP}} \in \mathbb{R}^{B \times 5 \times 576 \times 1}$: `Ch 0–1`($\text{Re}/\text{Im}(H_{\text{DFT}})$), `Ch 2–3`(144-RE 희소 파일럿 잔차 $\tilde{h}_a - H_{\text{DFT}}$, 비-DM-RS 432 RE는 `0`), `Ch 4`(이진 DM-RS 마스크 $M_{\text{DMRS}}$).
   - $z_{\text{SP}} \in \mathbb{R}^{B \times 4}$: `z0`(정합 후 84-SC Blind Log-SNR), `z1`($\Delta k=32$ 상관 기반 지연 확산 프록시 $1 - \hat{\rho}_{f,32}$), `z2`(직교 도플러 프록시), `z3`($|\hat{\omega}_f|$).

---

## 2. Stage B: `SP-SepMixer` (`A3` → `v2`) 신경망 아키텍처 개념

### 2.1 `A3 (v1)` 핵심 구조
1. **물리적 2D RB 격자 Scatter/Gather & 분리형 2D Depthwise Conv**
   - 48개 활성 RB 토큰(`[B, 48, d]`)을 2D 물리 격자 `[B, d, 20, 3]`에 배치(Scatter)하여 `dwconv_tf (5×3)` → `GELU` → `dwconv_dil (5×1, dilation=(3,1))`을 수행한 뒤 다시 48개 토큰으로 수집(Gather)합니다.
2. **`Bridge-Gap` (`G[:, :, 4:16, 1] = 0.5 * (G_l1 + G_l3)`)**
   - `Zero-Gap` 모드에서 `l=2`의 유효 PBCH 토큰 8개가 `dwconv_dil (5×1, d=3)` 적용 시 `[4:16, 1]` 영-영역 때문에 3~4개 탭이 절단되는 수용야 단절 문제를 해결합니다.
   - `150 km/h` 초고속 이동에서도 중앙선형보간의 정규화 보간 오차가 $1.33 \times 10^{-5} \ll 0.01$이며, 브리지 영역의 독립 잡음 분산이 절반(`~3 dB`)으로 감소해 **전 속도 구간에서 일관되게 `-0.59 dB` (`-0.593 dB`) 성능 향상**을 달성했습니다.
3. **Squeeze-and-Excitation (`SE`, `r=4`) + Blind `SP-FiLM` ($\gamma = 1 + \Delta\gamma$)**
   - 48-토큰 GAP 기반 채널 어텐션(`SE`) 후, `z_SP`로부터 생성한 $(\gamma_l, \beta_l)$로 `u * (1 + gamma_l) + beta_l` 조건부 변조를 수행합니다.

### 2.2 `SP-SepMixer v2` 3대 업그레이드 (`run_12` 한계 극복)
1. **Upgrade 1 — 저랭크 전역 48-RB 토큰 혼합기 (`global_token_rank = 16`)**
   - `A3`의 국소 DW-Conv가 저SNR(`[-15, -5) dB`)에서 전역 Wiener 코히런트 평균화를 수행하지 못하는 한계를 해결하기 위해, `dwconv` 경로와 **병렬**로 `Linear(48, 16) -> GELU -> Linear(16, 48)`을 추가했습니다.
   - 7.2 MHz SSB 대역폭과 Normal CP($2.344\,\mu\text{s}$)에서의 Landau–Pollak 유효 차원 $2BT + 1 \approx 17.9$(Edfors et al.)에 정합된 `rank = 16` 병목으로, `MLP-Mixer`의 `Token-MLP (48→128→48)` 대비 **파라미터 `7.8×`, FLOPs `~10–13×` 절감**하면서 저SNR 격차를 회복했습니다.
2. **Upgrade 2 — RB별 Blind-SNR 실수 스칼라 수축 잔차 게이트 (`shrink_gate_head` → $g_{576}$)**
   - `A3`의 고정 잔차 스킵(`1.0 * H_DFT + Delta_H`)이 `-15 dB`에서 직사각형 25-탭 창의 `~42%` 백색잡음을 그대로 통과시키는 문제를 해결하기 위해, 공유 `sp_h`에서 `Linear(16, 48) -> Sigmoid`로 RB별 실수 스칼라 게이트 $g_{48} \in (0,1)$을 생성합니다.
   - `weight=0, bias=+1.5` 초기화($\sigma(+1.5) \approx 0.818$)로 안정적으로 출발하며, 각 RE의 I/Q에 동일한 양수 배율을 곱해 복소 위상을 보존하면서 Edfors et al.의 SVD-LMMSE 수축 계수 $\delta_k$와 동일하게 저SNR 잔류 잡음을 선형 차단합니다.
3. **Upgrade 3 — 깊이/지연시간 변형 (`L=1` 고속형 vs `L=2` 심층형)**
   - 전역 토큰 혼합기가 단일 블록 내 48-RB 상호작용을 완결하므로 블록 깊이를 `L=1`로 축소한 변형들을 설계했습니다.
   - **`v2-L1` (`d=48, L=1`):** `22,452` params (`-54.3%` vs `MLP-Mixer`), `1.5909 MFLOPs` (`-68.3%`).
   - **`v2-L2` (`d=40, L=2`):** `29,060` params (`-40.8%`), `2.0485 MFLOPs` (`-59.2%`), Overall NMSE `-12.113 dB` (`+5..+10 dB` 구간 `-20.084 dB`).
   - **`v2-L1-Wide` (`d=64, L=1`):** `33,704` params (`-31.4%`), `2.4984 MFLOPs` (`-50.2%`), GPU 지연 `A3` 대비 `-24.0%` 단축 (`2.349 → 1.785 ms`).

---

## 3. OAI Pure C99 + AVX2/FMA 포팅 및 실시간·OTA 평가 체계

1. **Zero-Dependency, Zero-Malloc C99 + AVX2/FMA 런타임 (`nr_ssb_ce_oai`)**
   - **고정 워크스페이스:** `nr_ssb_ce_workspace_t` (`~135 KB`, 32-byte 정렬, `_Thread_local`)로 핫 패스 동적 할당 제거.
   - **Zero-FFTW Mixed-Radix FFT:** 순수 C99 60-pt IFFT(`4×3×5`) 및 240-pt FFT(`16×3×5`) 구현 (`max_err = 0.00e+00`).
   - **AVX2+FMA Zero-Transpose 커널:** Channel-last 가중치 레이아웃(`[5][3][d]`, `[5][d]`), `erff` 기반 정확한 GELU, PyTorch 대비 `max |H_c - H_py| < 3.8e-6` (`< 7e-7 dB` NMSE 차이) 달성.
   - **안전 가드:** CRC32 검증 `.bin` 로더, `NaN` 클램프, 다중 안테나 공통 `int16_t` 오버플로 스케일 가드(`max_abs > 32767.0f` 시 스케일 다운).
2. **OAI `PHY_NR_UE` 런타임 전환 및 프로파일링 인프라**
   - `OAI_PBCH_CE_MODE` (`fir`, `yednn`, `sp_l1`, `sp_l2`, `mlp_mixer`) 및 `nr_pbch_set_ce_mode()`로 5종 추정기 실시간 전환.
   - `OAI_PBCH_STATS=1` 기반 매 20 ms SSB `ce_us` / `slot_us` 실측 프로파일링.
3. **3단계 상용 덤프 오프라인 평가 (`nr_ssb_dump_eval`) & USRP B210 실시간 OTA 검증**
   - **Stage 1 (Clean Dump 13종):** 실측 상용망 캡처 통과율 검증 (`field_dump_02parking/kt`에서 `SP-SepMixer-v2-L2`만 `2/2` 통과).
   - **Stage 2 (Paired Synced-PBCH AWGN 스윕):** 클린 버스트 기준 시간영역 AWGN 부가 CRC 통과율 측정.
   - **Stage 3 (Full Initial-Sync `PSS+SSS+PBCH` AWGN 스윕):** 초기 동기 전체 체인 평가(`-4.0 dB`에서 `SP-v2-L2 48%` 최고).
   - **실시간 USRP B210 OTA (`LG U+ 3.450 GHz`):** `--ue-rxgain` 스윕(`72~48`) 측정으로 `--ue-rxgain 52`에서 `FIR 0%` 대비 `SP-v2-L1 99.41%`, `SP-v2-L2 100.00%` 입증 및 라이브 콜드 캐시 지연시간(`powersave` 거버너) 병목 정량화.
