# 기술 인수인계서: `SP-SepMixer` 핵심 모델 심층 해부 (`A3` vs `v2-L2` vs `v2-L1-Wide`)

> **문서 성격 및 근거 원칙 (`AGENTS.md` 준수)**  
> 본 문서는 3GPP 5G NR SSB `dmrs_only (144 RE)` AI/ML 채널 추정 파이프라인의 차기 담당자가 **`A3 (SP-SepMixer v1 Bridge-Gap)`**, **`v2-L2 (d=40, L=2)`**, **`v2-L1-Wide (d=64, L=1)`** 세 모델의 코드 수준 구조, 물리·수학적 역할 분담, 실측 학습 거동, 복잡도·지연 트레이드오프 및 재현·확장 방법을 즉시 파악할 수 있도록 작성한 **인수인계(Handover) 상세 기술서**입니다.  
> 모든 코드 심볼·텐서 형상·파라미터·FLOPs·체크포인트 통계·성능 수치는 현재 저장소 코드 및 `run_12` / `run_13` 실측 결과 파일에서 직접 검증된 값만 기재하였습니다.

---

## 1. 한눈에 보는 핵심 요약 (Executive Comparison)

### 1.1 왜 `A3`, `v2-L2`, `v2-L1-Wide` 3종을 비교 축으로 삼는가?

| 모델 키 (`method_key`) | 계보 / 세대 | 핵심 구조 설정 (`src/models/sp_sepmixer.py`) | 설계 역할 (Positioning) |
| :--- | :--- | :--- | :--- |
| **`a3_sp_sepmixer_bridge`** (`A3`) | `v1` 완성형 (`run_12` 1위) | `d=40, L=2, bridge_gap`, `global_token_rank=0`, `use_shrink_gate=False` | **순수 물리 정렬 + 2D 분리형 국소 혼합 기준선**. 고SNR(`[5,10]` dB)에서 `MLP-Mixer`·`CE-ViT`를 추월하며 Stage A + `Bridge-Gap` 효율을 입증했으나, 저SNR(`[-15,-5)`)과 Eager GPU 지연(`2.35 ms`)에 한계가 존재. |
| **`sp_sepmixer_v2_l2`** (`v2-L2`) | `v2` 심층·최고정밀형 (`run_13`) | `d=40, L=2, bridge_gap`, **`global_token_rank=16`**, **`use_shrink_gate=True`** | **`A3`와 동일 뼈대(`d=40, L=2`) 위의 순수 `v2` 업그레이드 검증 & Blind 최저 Overall NMSE (`-12.113 dB`) 달성 모델**. Edfors Eq. (7)에 부합하는 학습된 SNR 적응 수축 게이트(`0.10 -> 0.70`)와 2단 전역·국소 믹싱으로 `A3` 대비 전 SNR 구간 우위 확보. |
| **`sp_sepmixer_v2_l1_wide`** (`v2-L1-Wide`) | `v2` 단층·고속형 (`run_13`) | **`d=64, L=1`**, `bridge_gap`, **`global_token_rank=16`**, **`use_shrink_gate=True`** | **`MLP-Mixer (L=1, C=64)`와 1:1 깊이·폭 정합 + GPU 지연시간 단축(`1.785 ms`) & 고SNR 최고 정밀도(`-20.113 dB`) 달성 모델**. `L=1` 단층으로 CUDA 커널 실행 횟수를 절반으로 줄이고, 넓은 채널 용량(`d=64`)으로 직접 잔차 합성 정밀도를 극대화. |

### 1.2 핵심 KPI 대조표 (`Test N = 2,000`, `seed = 42`, `576 PBCH+DM-RS RE`)

| 지표 | `A3` (`v1 Bridge-Gap`) | **`v2-L2` (`d=40, L=2`)** | **`v2-L1-Wide` (`d=64, L=1`)** | `MLP-Mixer` *(Blind Ref)* | `CE-ViT` *(Oracle Token Ref)* | `Oracle LMMSE` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **출처 Run / Checkpoint** | [`run_12`](../results/run_12_sp_sepmixer_144re/a3_sp_sepmixer_bridge/best.pt) (ep 286) | [`run_13`](../results/run_13_sp_sepmixer_v2_144re/sp_sepmixer_v2_l2/best.pt) (ep 296) | [`run_13`](../results/run_13_sp_sepmixer_v2_144re/sp_sepmixer_v2_l1_wide/best.pt) (ep 300) | [`run_11`](../results/run_11_3gpp_3p5g_144re/benchmark_report.md) | [`run_11`](../results/run_11_3gpp_3p5g_144re/benchmark_report.md) | [`baselines`](../results/baselines_3gpp_3p5g/) |
| **Params (`vs MLP-Mixer`)** | `25,044` (-49.0%) | **`29,060`** (-40.8%) | **`33,704`** (-31.4%) | `49,096` (기준) | `146,264` (+197.9%) | `0` |
| **Stage B NN FLOPs** | `1,751,808` | **`1,999,104`** | **`2,449,024`** | `5,013,504` | `14,426,688` | `0` |
| **Stage A SP FLOPs** | `49,375` | `49,375` | `49,375` | `3,456` (`LS+1D`) | `3,456` (`LS+1D`) | — |
| **E2E Total MFLOPs** | `1.8012` (-64.1%) | **`2.0485`** (-59.2%) | **`2.4984`** (-50.2%) | `5.0170` (기준) | `14.4301` (+187.6%) | `4.8161` |
| **GPU Latency (`B=1`, Eager)** | `2.3490 ms` | `2.8336 ms` | **`1.7848 ms`** (-24.0% vs `A3`) | `0.7233 ms` | `1.1253 ms` | N/A |
| **Best Val NMSE (`576 RE`)** | `-11.6953 dB` | **`-12.0315 dB`** | `-11.9528 dB` | — | — | — |
| **Test Overall Mean NMSE** | `-11.765 dB` | **`-12.113 dB`** (`-0.348` vs `A3`) | **`-12.000 dB`** (`-0.235` vs `A3`) | `-12.511 dB` | `-12.928 dB` | `-14.543 dB` |
| **Test Lin-Mean NMSE** | `-7.480 dB` | **`-7.805 dB`** | `-7.599 dB` | `-8.835 dB` | `-9.176 dB` | `-10.850 dB` |
| **Low SNR `[-15, -10)` dB** | `-3.696 dB` | **`-4.129 dB`** (`-0.433` vs `A3`) | `-3.923 dB` (`-0.227` vs `A3`) | `-5.332 dB` | `-5.725 dB` | `-8.107 dB` |
| **Mid-Low `[-10, -5)` dB** | `-7.533 dB` | **`-8.127 dB`** (`-0.594` vs `A3`) | `-7.760 dB` (`-0.227` vs `A3`) | `-9.524 dB` | `-9.831 dB` | `-11.422 dB` |
| **Mid `[-5, 0)` dB** | `-11.716 dB` | **`-12.072 dB`** (`-0.356` vs `A3`) | `-11.938 dB` (`-0.222` vs `A3`) | `-12.749 dB` | `-13.043 dB` | `-14.220 dB` |
| **High-Mid `[0, 5)` dB** | `-16.187 dB` | `-16.347 dB` | **`-16.458 dB`** (`-0.222` vs Mixer) | `-16.236 dB` | `-16.572 dB` | `-17.832 dB` |
| **High SNR `[5, 10]` dB** | `-19.886 dB` | `-20.084 dB` | **`-20.113 dB`** (`-1.164` vs Mixer) | `-18.949 dB` | `-19.684 dB` | `-21.271 dB` |

### 1.3 실무 선택 가이드 (Decision Matrix)

- **`v2-L2 (d=40, L=2)`를 선택해야 할 때**:
  - 전체 평균 NMSE(`-12.113 dB`), 파라미터 효율(`29.1K`), E2E 연산량(`2.05 MFLOPs`, `MLP-Mixer`의 `40.8%`), 그리고 `-15 ~ 0 dB`의 초기 접속 저SNR 내성(Blind 셀 탐색 강인성)이 최우선일 때.
  - 또한 Edfors SNR 적응 수축 게이트가 해석 가능하게 학습되었으므로, 향후 **SNR-aware 분석 / 양자화 / 후속 v3 연구의 기준 베이스라인**으로 가장 적합.
- **`v2-L1-Wide (d=64, L=1)`를 선택해야 할 때**:
  - Eager GPU 추론 지연 시간 제약이 있거나(`1.785 ms`, `v2-L2` 대비 `37.0%` 빠름, `A3` 대비 `24.0%` 빠름), 양의 SNR(`0 ~ +10 dB`)에서의 PBCH 디코딩 잔여 오차 최소화가 최우선일 때(`-20.113 dB`, Blind 모델 중 1위, Oracle `CE-ViT` 대비 `-0.429 dB` 우위).
  - 연산량은 `2.50 MFLOPs`로 여전히 `MLP-Mixer`의 절반(`49.8%`) 수준.
- **`A3 (d=40, L=2)`의 현재 역할**:
  - 전역 토큰 혼합(`global_token_rank=0`)과 SNR 수축 게이트(`use_shrink_gate=False`)를 제외한 **순수 물리 + 국소 2D Conv 대조군(Ablation Anchor)**. `v2-L2`에서 얻은 `+0.348 dB` (저SNR `+0.43 ~ +0.59 dB`) 이득의 원인을 분리 입증하는 기준 모델.

---

## 2. 공통 기반: 576-RE 물리 배치 및 Stage A (`49,375` FLOPs)

`A3`, `v2-L2`, `v2-L1-Wide` 3종 모델은 **동일한 Stage A 전·후처리([`src/features/sp_frontend.py`](../src/features/sp_frontend.py))**와 **동일한 3GPP 48-RB/576-RE 표준 토폴로지**를 공유합니다.

### 2.1 3GPP NR SSB `dmrs_only (144 RE)` & Pure `576 RE` 레이아웃

SSB 전체 그리드는 `(240 Subcarriers, 4 Symbols)`이지만, `l=0`(PSS + 보호대역)과 `l=2` 중앙 12개 RB(`k=48..191`, SSS + 보호대역)는 채널 추정 입력/타겟에서 완전히 배제됩니다([`src/features/pilots.py`](../src/features/pilots.py)).

| OFDM 심볼 | 부반송파 범위 (`k`) | RB 수 | 12-SC PBCH RB 토큰 인덱스 | 포함 DM-RS 파일럿 (`v = pci % 4`) |
| :---: | :--- | :---: | :---: | :--- |
| `l = 0` | `0..239` (PSS/Guard) | — | *미포함* | `0` RE |
| `l = 1` | `0..239` | `20` RBs (`r=0..19`) | `0..19` (`240 RE`) | `60` RE (Comb-4, 4 SC당 1 RE) |
| `l = 2` (하단) | `0..47` | `4` RBs (`r=0..3`) | `20..23` (`48 RE`) | `12` RE |
| `l = 2` (중앙 갭) | `48..191` (SSS/Guard) | `12` RBs (`r=4..15`) | *격자 Gap `[4:16, 1]`* | `0` RE *(Stage A/Bridge에서 보간)* |
| `l = 2` (상단) | `192..239` | `4` RBs (`r=16..19`) | `24..27` (`48 RE`) | `12` RE |
| `l = 3` | `0..239` | `20` RBs (`r=0..19`) | `28..47` (`240 RE`) | `60` RE |
| **합계** | **576 PBCH+DM-RS REs** | **`48` Active RBs** | **Token `0..47`** | **`144` DM-RS REs** |

> **중요 규약**: `MLP-Mixer` / `CE-ViT` (`run_11`)와 달리, `SP-SepMixer` 계열은 144개 DM-RS 외 어떤 비-파일럿 RE도 읽지 않으며, `h_true`의 절대 이득 스케일을 추론 시 누설하지 않는 **`rms_only` 정규화**를 사용합니다.

### 2.2 Stage A 결정론적 신호처리 파이프라인 (`49,375` FLOPs)

[`extract_sp_frontend_sample()`](../src/features/sp_frontend.py#L96)은 단일 `(240, 4)` 복소 수신 그리드 `rx_grid`, `pci`, `ssb_index`를 입력받아 Stage B 입력 텐서 `x_sp [5, 576, 1]`, Blind 상태 벡터 `z_sp [4]`, 그리고 역위상 복원 테이블 `p_576_ri [2, 576, 1]`을 생성합니다.

1. **Step 1 — Comb-4 LS 추출 & `rms_only` 정규화 (`864 + 866 = 1,730` FLOPs, L123–126)**:
   $$\hat{h}_{\text{LS}}(k,l) = \frac{Y[k,l]}{X_{\text{DMRS}}(k,l)}, \qquad s = \max\!\left(\sqrt{\frac{1}{144}\sum_{(k,l)\in\mathcal{P}_{144}}|\hat{h}_{\text{LS}}(k,l)|^2},\;10^{-8}\right), \qquad \tilde{h}_{\text{LS}} = \frac{\hat{h}_{\text{LS}}}{s}$$
2. **Step 2 — 비순환 선행 잡음 분산 + MRC 위상 역회전 정합 (`265 + 1,636 + 9,238 = 11,139` FLOPs, L147–179)**:
   - $l=2$ 외곽 24 SC 직교 시간 차분 $d_{123,\text{raw}}(k) = \tilde{h}_{\text{LS}}(k,2) - \frac{1}{2}(\tilde{h}_{\text{LS}}(k,1)+\tilde{h}_{\text{LS}}(k,3))$로 선행 잡음 분산 $\hat{\sigma}_{n,\text{pre}}^2$ 산출(순환 의존성 차단).
   - 갭 비횡단 140쌍($59+11+11+59$) 인접 Comb-4 상관 $r_f$와 심볼 간 상관 $r_{t,13}$으로 Blind 위상 기울기 $\hat{\omega}_{f,\text{raw}}$, $\widehat{\Delta\phi}_{t,\text{raw}}$ 추정.
   - 신뢰 게이트 $\alpha_{\text{conf}} = 0$ (if $\hat{\sigma}_{n,\text{pre}}^2 \ge 0.90$) else $\operatorname{clip}((1-\hat{\sigma}_{n,\text{pre}}^2)/0.25,\, 0,\, 1)$ 및 클램핑($\pm 0.15\text{ rad/SC},\; \pm 0.25\text{ rad/sym}$) 적용 후 정합 테이블 $p[k,l] = e^{-j(\hat{\omega}_f k + \widehat{\Delta\phi}_t l)}$ 생성, $\tilde{h}_a = \tilde{h}_{\text{LS}} \cdot p$.
3. **Step 3 — 시간 브리지 + Comb-4 `60→240` 균형 25-탭 DFT (`144 + 5,316 + 450 + 28,464 = 34,374` FLOPs, L182–206)**:
   - $l=2$ 중앙 갭($m\in[12, 47]$, 36 SC)을 $z_2[m] = \frac{1}{2}(z_1[m]+z_3[m])$로 브리지 보간(L188–190).
   - 심볼별 `60-pt IFFT` → 균형 대칭 25-탭 창(`l_pos=13, l_neg=12`, $n_{\text{signed}} \in [-12, +12]$) → `v = pci % 4` 위상 보상 $\exp(+j 2\pi v n_{\text{signed}}/240)$ → `240-pt FFT`로 $H_{\text{DFT}, 576}$ 생성.
4. **Step 4 — `5ch` 입력 $X_{\text{SP}}$ & `4D` Blind 특징 $z_{\text{SP}}$ (`288 + 1,844 = 2,132` FLOPs, L209–252)**:
   - **`x_sp` (`[B, 5, 576, 1]`)**:
     - `Ch 0–1`: $\operatorname{Re}(H_{\text{DFT}}),\, \operatorname{Im}(H_{\text{DFT}})$ *(Aligned DFT 초기 추정)*
     - `Ch 2–3`: $\operatorname{Re}(\tilde{h}_a - H_{\text{DFT}}),\, \operatorname{Im}(\tilde{h}_a - H_{\text{DFT}})$ at 144 DM-RS REs (`0` at 432 data REs) *(희소 파일럿 잔차)*
     - `Ch 4`: 이진 DM-RS 위치 마스크 $M_{\text{DMRS}} \in \{0, 1\}$
   - **`z_sp` (`[B, 4]`, Train-only Z-score 표준화 후 Stage B 전달)**:
     - `z0`: 정합 후 84-SC 직교 시간 차분 기반 Blind Log-SNR ($\operatorname{clip}(\log_{10}((1-\hat{\sigma}_n^2)/\hat{\sigma}_n^2), -2.5, 2.5)$)
     - `z1`: $\Delta k=32$ (112쌍) 주파수 선택성 프록시 ($1 - \hat{\rho}_{f,32}$)
     - `z2`: $\text{mean}(\text{est}_{13}) - \text{mean}(\text{est}_{123})$ 기반 도플러 프록시
     - `z3`: $|\hat{\omega}_f|$ (잔류 STO/주파수 기울기 크기)
5. **Step 5 — 학습 타겟 정렬 및 추론 시 복원 ([`apply_sp_inverse_phase_torch()`](../src/features/sp_frontend.py#L271))**:
   - Stage B는 정합 좌표계($\cdot\, p_{576} / s$)에서 예측값 $\hat{H}_{\text{aligned}}$를 출력하며, 추론·평가 시 $\hat{H}_{576} = \hat{H}_{\text{aligned}} \cdot p_{576}^* \cdot s$로 원 좌표계 채널을 무손실 복원합니다.

---

## 3. 아키텍처 심층 비교: `A3` vs `v2-L2` vs `v2-L1-Wide`

### 3.1 전체 블록 구조 및 데이터 흐름 비교 (Mermaid)

```mermaid
flowchart LR
    XSP["x_sp [B, 5, 576, 1]\n& z_sp [B, 4]"] --> STEM["Patchify [B, 48, 60] -> Linear(60, d)\n+ pos_embed [1, 48, d]"]

    subgraph SP_TRUNK["Conditioning Path (Blind z_sp)"]
        ZIN["z_sp_std [B, 4]"] --> SPH["sp_mlp[0..1]: Linear(4,16)->GELU\nsp_h [B, 16]"]
        SPH --> FILM_H["sp_mlp[2]: Linear(16, 2*d*L)\n-> (gamma_l, beta_l) [zero-init]"]
        SPH -. "v2-L2 & v2-L1-Wide ONLY" .-> SHRK["shrink_gate_head: Linear(16,48)\n-> Sigmoid -> repeat(12) -> g_576 [B,1,576,1]"]
    end

    STEM --> BLK["Repeat L blocks (A3: L=2 d=40 | v2-L2: L=2 d=40 | v2-L1-Wide: L=1 d=64)"]

    subgraph BLOCK["Inside ConvSepSSBBlock Layer l"]
        direction TB
        HN["h_norm = LayerNorm(x) [B, 48, d]"] --> LOC["Local 2D Branch:\nScatter [B,d,20,3] + Bridge-Gap\n-> dwconv_tf(5x3) -> GELU\n-> dwconv_dil(5x1, d=3) -> Gather"]
        HN -. "v2-L2 & v2-L1-Wide ONLY" .-> GLB["Global Token Branch (r=16):\nLinear(48,16) -> GELU -> Linear(16,48)\non [B, d, 48]"]
        LOC --> ADD1["A3: x + local_out\nv2: x + local_out + global_out"]
        GLB -.-> ADD1
        ADD1 --> SE["u = LayerNorm(x)\nu = u * SE(mean_48(u)) [r=4]"]
        FILM_H --> FM["u = u * (1 + gamma_l) + beta_l"]
        SE --> FM
        FM --> CMLP["x = x + ChannelMLP(u) [d -> 2d -> d]"]
    end

    BLK --> HEAD["pre_head_norm -> Linear(d, 24)\n-> Unpatchify Delta_H [B, 2, 576, 1]"]
    HEAD --> OUT_A3["A3 Output:\n1.0 * H_DFT + Delta_H"]
    HEAD --> OUT_V2["v2-L2 / v2-L1-Wide Output:\ng_576 * H_DFT + Delta_H"]
    SHRK -.-> OUT_V2
```

### 3.2 구조적 차이점 총정리표

| 구조 요소 (`sp_sepmixer.py` 위치) | `A3` (`v1 Bridge-Gap`) | `v2-L2` | `v2-L1-Wide` | 역할 및 설계 이유 |
| :--- | :---: | :---: | :---: | :--- |
| **채널 폭 `d_model`** (L201) | `40` | `40` | **`64`** | 각 RB 토큰(12 SC)의 잠재 표현 차원. `v2-L1-Wide`는 깊이(`L=1`) 대신 폭(`d=64`)에 용량을 집중. |
| **블록 깊이 `num_layers` (`L`)** (L202) | `2` | `2` | **`1`** | 순차적 2D+전역+채널 정제 횟수. `L=2`는 2단 다중 홉 수용야 확보, `L=1`은 CUDA 커널 호출 수 절반 축소. |
| **패치 스템 `input_proj`** (L250) | `60 -> 40` | `60 -> 40` | `60 -> 64` | 12 SC × 5ch = 60차원 RB 패치를 토큰 차원 `d`로 투영 + 학습형 `pos_embed [1, 48, d]`. |
| **Gap 보간 `gap_mode`** (L138–141) | `"bridge_gap"` | `"bridge_gap"` | `"bridge_gap"` | `_scatter_to_grid` 시 빈 `[4:16, 1]`을 `0.5*(col0[4:16]+col2[4:16])`로 채워 `dwconv_dil` 절단 방지. |
| **국소 2D 혼합 (`dwconv_tf + dil`)** (L87–104) | `2회` 순차 | `2회` 순차 | **`1회`** | `(5,3)` 시간-주파수 결합 + `(5,1, d=3)` 13-RB 대역 팽창 합성곱. `L=2`에서 유효 대역폭이 2배 확장. |
| **전역 48-RB 토큰 혼합 (`global_token_mlp`)** (L105–112) | **없음 (`r=0`)** | **`48->16->48` (2회)** | **`48->16->48` (1회)** | **Upgrade 1**: Edfors $2BT+1 \approx 17.9$ 기반 저랭크 전역 Wiener 결합 (`d`와 병렬 결합). |
| **Squeeze-and-Excitation (`se`)** (L116–122) | `40->10->40` (2회) | `40->10->40` (2회) | `64->16->64` (1회) | 48-토큰 전역 평균(`u.mean(dim=1)`) 기반 채널별 동적 가중치(`r=4`, SE-Net Table 10 최적). |
| **Blind SP-FiLM (`sp_mlp`)** (L254–262) | `4->16->160` | `4->16->160` | `4->16->128` | `z_sp`로 블록별 `(γ_l, β_l)` 변조 (`sp_mlp[-1]` zero-init → 학습 시작 시 정확히 항등 사상). |
| **Channel-MLP (`channel_mlp`)** (L126–130) | `40->80->40` (2회) | `40->80->40` (2회) | **`64->128->64` (1회)** | 전체 NN FLOPs의 `~61–64%`가 집중되는 비선형 채널 변환 엔진 (`mlp_ratio=2.0`). |
| **Blind-SNR 수축 게이트 (`shrink_gate_head`)** (L266–274) | **없음 (`1.0` 고정)** | **`16->48` (`sigmoid`)** | **`16->48` (`sigmoid`)** | **Upgrade 2**: `sp_h` 공유, zero-weight / bias `+1.5` 초기화(`g≈0.818`), I/Q 위상 보존 실수 스칼라 수축. |
| **최종 출력 식** (L355–358) | `1.0 * H_DFT + ΔH` | **`g_576 * H_DFT + ΔH`** | **`g_576 * H_DFT + ΔH`** | `A3`는 고잡음 `H_DFT`를 전량 통과; `v2`는 RB별 `g_576 ∈ (0,1)`로 잡음 감쇠 후 `ΔH` 가산. |

### 3.3 Forward Pass 단계별 코드·텐서 상세 추적

[`ConvSepSSBNet.forward()`](../src/models/sp_sepmixer.py#L307-L360)의 실행 순서를 기준으로 3종 모델의 내부 텐서 변환을 추적하면 다음과 같습니다:

1. **Patchify & Stem (L292–297, L320)**:
   - 입력 `x_sp [B, 5, 576, 1]`을 `48`개 RB × `5`채널 × `12`SC로 재배열 → `[B, 48, 60]`.
   - `tokens = input_proj(x) + pos_embed` → `[B, 48, 40]` (`A3`, `v2-L2`) 또는 `[B, 48, 64]` (`v2-L1-Wide`).
2. **Shared SP Conditioning & Shrinkage Gate (L331–344)**:
   - **`A3`**: `film_params = sp_mlp(z_sp)` → `[B, 2, 2, 40]` (블록 0, 1에 각각 `γ_l, β_l [B, 1, 40]` 제공). `g_576 = None`.
   - **`v2-L2` / `v2-L1-Wide`**:
     - `sp_mlp` 키 이름을 v1과 100% 호환 유지하기 위해 `sp_h = sp_mlp[1](sp_mlp[0](z_sp))` (`[B, 16]`)를 먼저 추출하고, `film_params = sp_mlp[2](sp_h)`로 FiLM 계수를 생성합니다.
     - 동시에 `g_rb = sigmoid(shrink_gate_head(sp_h))` (`[B, 48]`)를 RB당 1개 실수 스칼라로 산출한 뒤, `.unsqueeze(1).unsqueeze(-1).repeat_interleave(12, dim=2)`로 **`[B, 1, 576, 1]`** 브로드캐스트 마스크 `g_576`을 만듭니다.
     - **물리적 핵심**: 채널 축 크기가 `1`이므로 I 채널(`x_sp[:, 0:1]`)과 Q 채널(`x_sp[:, 1:2]`)에 **정확히 동일한 양의 실수**가 곱해집니다. 따라서 $H_{\text{DFT}}$의 복소 위상 $\arg(H_{\text{DFT}})$는 1비트도 왜곡되지 않고 진폭만 LMMSE 수축 규칙($\delta_k = \lambda_k / (\lambda_k + \beta/\text{SNR})$)에 따라 조절됩니다.
3. **Sub-block 1 — 국소 2D `Bridge-Gap` vs 병렬 전역 48-RB 혼합 (L172–184)**:
   - `h_norm = norm1(x)` (`[B, 48, d]`).
   - **국소 경로 (`A3`, `v2-L2`, `v2-L1-Wide` 공통)**:
     - `_scatter_to_grid(h_norm)`가 `l=1` (`0:20`), `l=2` (`20:24` & `24:28`), `l=3` (`28:48`)을 `[B, d, 20, 3]` 물리 격자에 배치하고, 비어 있는 `[4:16, 1]`을 `0.5 * (col0[:, :, 4:16] + col2[:, :, 4:16])`로 채웁니다.
     - `dwconv_tf (5×3, pad=(2,1))` → `GELU` → `dwconv_dil (5×1, dilation=(3,1), pad=(6,0))`를 거친 뒤 `_gather_from_grid`로 `[4:16, 1]`을 제외하고 다시 48개 토큰 `[B, 48, d]`로 모읍니다(`bridge_gap`에서는 중간 `gap_mask` 곱셈을 건너뛰므로 `dwconv_dil`이 `l=2` 전 대역을 관통).
   - **전역 경로 (`v2-L2`, `v2-L1-Wide`만 존재)**:
     - `h_norm.transpose(1, 2)` (`[B, d, 48]`)를 `global_token_mlp` (`Linear(48,16) -> GELU -> Linear(16,48)`)에 통과시킨 뒤 다시 `.transpose(1, 2)`하여 `x = x + local_out + global_out`로 합산합니다.
     - **왜 `dwconv_dil`과 `global_token_mlp` 둘 다 필요한가?**: `global_token_mlp`는 채널 간 상호작용 없이 48-RB 축의 전역 평균화(저SNR SNR-gain 확보)를 담당하고, `dwconv_tf + dwconv_dil`은 인접 시간(`l=1,2,3`) 및 20-RB 물리 격자 상의 국소/중거리 주파수 선택적 변화(고 Delay Spread 위상·진폭 굴곡 추적)를 담당합니다.
4. **Sub-block 2 — `SE` + `Blind SP-FiLM` + `Channel-MLP` (L186–192)**:
   - `u = norm2(x)` → `u = u * se(u.mean(dim=1)).unsqueeze(1)` → `u = u * (1 + gamma) + beta` → `x = x + channel_mlp(u)`.
5. **Output Head & Residual Fusion (L354–359)**:
   - `delta_h = _unpatchify(output_proj(pre_head_norm(tokens)))` (`[B, 2, 576, 1]`).
   - `A3`: `return x_sp[:, 0:2] + delta_h`
   - `v2-L2` / `v2-L1-Wide`: `return g_576 * x_sp[:, 0:2] + delta_h`

---

## 4. 모듈별 정밀 파라미터 & FLOPs 예산 해부 (`B = 1`)

아래 수치는 [`src/eval/metrics.py:profile_model_complexity()`](../src/eval/metrics.py) (`FLOPs = 2 * MACs`, `bias=True`)를 실제 모델 인스턴스에 실행하여 추출한 **단일 오차도 없는 실측 분해표**입니다.

| 계층 / 모듈명 | `A3` (`d=40, L=2`)<br/>Params / FLOPs | `v2-L2` (`d=40, L=2`)<br/>Params / FLOPs | `v2-L1-Wide` (`d=64, L=1`)<br/>Params / FLOPs | `v2` 대비 증감 / 핵심 해석 |
| :--- | ---: | ---: | ---: | :--- |
| **`input_proj`** (`Linear(60, d)`) | `2,440` / `230,400` | `2,440` / `230,400` | `3,904` / `368,640` | `48 * 60 * d * 2` FLOPs |
| **`pos_embed`** (`[1, 48, d]`) | `1,920` / `0` | `1,920` / `0` | `3,072` / `0` | 48-RB 고정 위치 임베딩 |
| **`sp_mlp[0]`** (`Linear(4, 16)`) | `80` / `128` | `80` / `128` | `80` / `128` | FiLM & Shrinkage Gate **공유 트렁크** |
| **`sp_mlp[2]`** (`Linear(16, 2*d*L)`) | `2,720` / `5,120` | `2,720` / `5,120` | `2,176` / `4,096` | `v2-L1-Wide`는 `L=1`이라 FiLM 출력 차원이 `128` (`160` 대비 20% 감소) |
| **`shrink_gate_head`** (`Linear(16, 48)`) | **0 / 0** | **`816` / `1,536`** | **`816` / `1,536`** | 단 `816` params (`2.8%`)로 48-RB Blind-SNR 수축 구현 |
| **`norm1 + norm2` (`×L`) + `pre_head_norm`** | `400` / `0` | `400` / `0` | `384` / `0` | `(2L+1) * 2d` params |
| **`dwconv_tf` (`5×3`, `×L`)** | `1,280` / `144,000` | `1,280` / `144,000` | `1,024` / `115,200` | 블록당 `72,000` (`d=40`) vs `115,200` (`d=64`) |
| **`dwconv_dil` (`5×1, d=3`, `×L`)** | `480` / `48,000` | `480` / `48,000` | `384` / `38,400` | 블록당 `24,000` (`d=40`) vs `38,400` (`d=64`) |
| **`global_token_mlp` (`48→16→48`, `×L`)** | **0 / 0** | **`3,200` / `245,760`** | **`1,600` / `196,608`** | 블록당 `1,600` params; `3,072 * d * L` FLOPs |
| **`se` (`d→d/4→d`, `×L`)** | `1,700` / `3,200` | `1,700` / `3,200` | `2,128` / `4,096` | 블록당 `850 / 1,600` (`d=40`) vs `2,128 / 4,096` (`d=64`) |
| **`channel_mlp` (`d→2d→d`, `×L`)** | `13,040` / `1,228,800` | `13,040` / `1,228,800` | **`16,576` / `1,572,864`** | **연산량 최대 비중**: `A3` 70.1%, `v2-L2` 61.5%, `v2-L1-Wide` 64.2% |
| **`output_proj`** (`Linear(d, 24)`) | `984` / `92,160` | `984` / `92,160` | `1,560` / `147,456` | 48 RB × 12 SC × (I/Q 2ch) 복원 투영 |
| **Stage B NN 합계** | **`25,044` / `1,751,808`** | **`29,060` / `1,999,104`** | **`33,704` / `2,449,024`** | `v2-L2`는 `A3` 대비 **+4,016 params (+16.0%)**, **+247,296 FLOPs (+14.1%)** |
| **Stage A SP 전처리** | `49,375` | `49,375` | `49,375` | 3모델 100% 동일 |
| **E2E Total FLOPs (`MFLOPs`)** | **`1,801,183` (`1.8012`)** | **`2,048,479` (`2.0485`)** | **`2,498,399` (`2.4984`)** | `MLP-Mixer (5.0170)` 대비 각각 `-64.1%` / `-59.2%` / `-50.2%` |

---

## 5. 심층 거동 분석: `v2-L2`와 `v2-L1-Wide`는 실제로 어떻게 다르게 동작하는가?

단순한 파라미터 수 차이 외에, 학습된 체크포인트([`run_13`](../results/run_13_sp_sepmixer_v2_144re/)) 내부 가중치와 Test/Sweep 1–3 데이터를 검사해 보면 **`v2-L2`와 `v2-L1-Wide`가 문제를 푸는 물리적 전략 자체가 극명하게 갈렸음**이 실증됩니다.

### 5.1 핵심 발견: 학습된 Shrinkage Gate `g_rb`의 물리적 분화 (`Test N = 2,000` 실측)

두 모델 모두 `shrink_gate_head`를 `weight = 0, bias = +1.5` (`g_0 = 0.8176`)로 동일하게 초기화해 300 epoch 학습한 뒤, Test Split 2,000개 샘플에서 실제 출력된 `g_rb = sigmoid(shrink_gate_head(sp_h))`를 측정한 결과입니다:

| Test SNR 구간 (`N`) | `v2-L2` 평균 `g_rb` (`std`) | `v2-L2` 심볼별 (`l=1` / `l=2` / `l=3`) | `v2-L1-Wide` 평균 `g_rb` (`std`) | `v2-L1-Wide` (`l=1` / `l=2` / `l=3`) |
| :--- | :---: | :---: | :---: | :---: |
| **`[-15, -10)` dB** (`427`) | **`0.1020`** (`0.0437`) | `0.1055` / `0.0839` / `0.1058` | `0.2078` (`0.0320`) | `0.2092` / `0.2035` / `0.2081` |
| **`[-10, -5)` dB** (`384`) | **`0.1720`** (`0.0593`) | `0.1783` / `0.1415` / `0.1780` | `0.2178` (`0.0235`) | `0.2197` / `0.2143` / `0.2172` |
| **`[-5, 0)` dB** (`386`) | **`0.2964`** (`0.0862`) | `0.3071` / `0.2468` / `0.3054` | `0.2233` (`0.0209`) | `0.2256` / `0.2211` / `0.2218` |
| **`[0, 5)` dB** (`387`) | **`0.4818`** (`0.1005`) | `0.4978` / `0.4090` / `0.4948` | `0.2272` (`0.0208`) | `0.2305` / `0.2235` / `0.2255` |
| **`[5, 10]` dB** (`416`) | **`0.7002`** (`0.0882`, max `0.8903`) | `0.7199` / `0.6090` / `0.7169` | `0.2485` (`0.0226`, max `0.3450`) | `0.2539` / `0.2370` / `0.2478` |
| *학습된 Bias* | `mean = 0.9757` (`0.8359..1.0540`) | `weight L2 = 9.4397` | `mean = 1.0783` (`0.9491..1.1913`) | `weight L2 = 7.3234` |

**이 실측치가 말해주는 두 모델의 본질적 역할 차이**:
1. **`v2-L2 (d=40, L=2)` = 정석적 "Adaptive Wiener Shrinkage + 2단 잔차 보정기"**:
   - `A3`의 단점(`1.0 * H_DFT`로 `-15 dB` 잡음 41.7%를 그대로 통과)을 정면으로 교정하여, 저SNR(`[-15,-10)`)에서는 `g_rb ≈ 0.10`으로 $H_{\text{DFT}}$ 잡음을 90% 차단하고, 고SNR(`[5,10]`)에서는 `g_rb ≈ 0.70` (최대 `0.89`)까지 열어 Stage A의 고정밀 $H_{\text{DFT}}$를 그대로 신뢰합니다.
   - 놀랍게도, 사전 감독 없이도 `l=2` (`8`개 외곽 RB)의 게이트 값(`0.084 -> 0.609`)이 `l=1, 3` (`0.106 -> 0.720`)보다 약 10~18% 낮게 학습되었습니다. `l=2`는 중앙 12-RB가 시간 브리지(`0.5*(z1+z3)`)로 채워진 심볼이므로, Stage B가 2개 블록(`L=2`)의 `Bridge-Gap` 2D 합성곱으로 더 강하게 재합성(`ΔH`)하는 것이 유리하다는 물리 구조를 네트워크가 스스로 발견한 것입니다.
2. **`v2-L1-Wide (d=64, L=1)` = "Direct Wide-Channel Synthesizer"**:
   - 단 1개 블록(`L=1`)만으로는 2단 국소·전역 반복 정제가 불가능한 대신 `d=64`의 2.56배 넓은 채널 용량(`channel_mlp`: `64→128→64`)을 갖고 있기 때문에, `H_DFT`를 약 21~25%(`g_rb = 0.21 -> 0.25`)의 약한 앵커로만 남기고 대부분의 채널 형태를 `ΔH`가 직접 합성하는 전략으로 수렴했습니다.
   - 그 결과 `v2-L1-Wide`는 **고SNR(`[0, 5)` `-16.458 dB`, `[5, 10]` `-20.113 dB`)에서 최고 정밀도**를 기록한 반면, 2단 전역 토큰 혼합(`48→16→48` × 2회)이 작동하는 `v2-L2`에 비해 **저SNR(`[-15, -5)`)에서는 `0.21 ~ 0.37 dB` 뒤처졌습니다**.

### 5.2 다차원 채널 환경별 성능 분해 (`Test N = 2,000` & 3GPP Paired Sweeps)

#### (A) 채널 프로파일, Delay Spread, UE 속도, STO 부호별 (`test_split_breakdowns.json`)

| 조건 축 | 구간 (`N`) | `A3` | **`v2-L2`** | **`v2-L1-Wide`** | `v2-L2 - A3` | `MLP-Mixer` | `Oracle LMMSE` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **프로파일** | `CDL-C` (`1,000`) | -11.917 | **-12.206** | -12.042 | **-0.289** | -12.388 | -14.096 |
| **프로파일** | `CDL-D` (`1,000`) | -11.614 | **-12.020** | -11.957 | **-0.406** | -12.633 | -14.991 |
| **Delay Spread** | `[50, 100) ns` (`652`) | -12.219 | **-12.636** | -12.525 | **-0.417** | -13.263 | -14.933 |
| **Delay Spread** | `[100, 200) ns` (`668`) | -11.764 | **-12.085** | -11.962 | **-0.321** | -12.430 | -14.619 |
| **Delay Spread** | `[200, 300) ns` (`417`) | -11.677 | **-12.013** | -11.864 | **-0.336** | -12.191 | -14.455 |
| **Delay Spread** | `[300, 400] ns` (`263`) | -10.782 | **-11.045** | -11.008 | **-0.263** | -11.357 | -13.525 |
| **UE Speed** | `[0, 10) km/h` (`615`) | -11.645 | **-11.993** | -11.963 | **-0.348** | -12.338 | -14.508 |
| **UE Speed** | `[10, 50) km/h` (`770`) | -12.121 | **-12.460** | -12.323 | **-0.339** | -12.825 | -14.831 |
| **UE Speed** | `[50, 150] km/h` (`615`) | -11.440 | **-11.798** | -11.632 | **-0.358** | -12.289 | -14.219 |
| **STO Sign** | `Early (< 0)` (`989`) | -11.756 | **-12.117** | -11.947 | **-0.361** | -12.391 | -14.492 |
| **STO Sign** | `Late (>= 0)` (`1,011`) | -11.774 | **-12.108** | -12.051 | **-0.334** | -12.628 | -14.594 |

- **`CDL-D` (LOS 강함) & 고속(`50..150 km/h`) 개선**: `v2-L2`는 `CDL-D`에서 `A3` 대비 `-0.406 dB`, 고속 이동 구간에서도 `-0.358 dB` 일관 개선을 달성했으며 Early/Late STO 비대칭 편향도 `0.009 dB` 이내로 완벽히 대칭입니다.

#### (B) Out-of-Distribution(OOD) 3GPP Sweep 2 (Delay Spread `30..500 ns`, `SNR=0 dB`, `30 km/h`) & Sweep 3 (Doppler `0..200 km/h`, `SNR=0 dB`)

- **고 지연 확산 OOD (`400–500 ns`, 학습 범위 `50..400 ns` 초과)**:
  - `CDL-C DS=300 ns @0dB`: `v2-L1-Wide` (`-13.984 dB`) · `v2-L2` (`-13.865 dB`) · `A3` (`-13.803 dB`) 모두 **`MLP-Mixer` (`-13.462 dB`)를 추월**.
  - `CDL-C DS=400 ns @0dB`: `v2-L1-Wide` (**`-12.950 dB`**)가 `MLP-Mixer` (`-12.800 dB`)와 `A3` (`-12.650 dB`)를 모두 추월.
  - `CDL-C DS=500 ns @0dB`: `v2-L1-Wide` (`-11.416 dB`) · `v2-L1` (`-11.800 dB`)가 `A3` (`-11.020 dB`) 및 `MLP-Mixer` (`-10.903 dB`)를 앞섬. (`CDL-C` 고 DS에서는 25-탭 DFT가 고지연 탭을 일부 절단할 때 넓은 `L=1` 잔차 합성이 더 유연하게 보상)
- **초고속 OOD (`200 km/h`, $f_d = 648.6\text{ Hz}$, 학습 범위 `0..150 km/h` 초과)**:
  - `CDL-C DS=100 ns, v=200 km/h`: **`v2-L2` (`-13.727 dB`)** 가 `A3` (`-13.611 dB`), `v2-L1-Wide` (`-13.587 dB`), `MLP-Mixer` (`-13.602 dB`)를 모두 상회.
  - `CDL-C DS=300 ns, v=200 km/h`: `A3` (`-13.321 dB`), `v2-L2` (`-13.367 dB`), `v2-L1-Wide` (`-13.386 dB`) 3종 모두 `MLP-Mixer` (`-12.997 dB`)보다 `-0.32 ~ -0.39 dB` 우수.

### 5.3 왜 `v2-L2`는 FLOPs가 `MLP-Mixer`의 `40.8%`인데 GPU 지연 시간은 더 길까?

- 실측 Eager PyTorch `B=1` CUDA 지연 시간 (`NVIDIA GeForce RTX 3060`):
  - `MLP-Mixer (L=1, C=64)`: `5.0170 MFLOPs` → **`0.7233 ms/SSB`**
  - `v2-L1-Wide (L=1, d=64)`: `2.4984 MFLOPs` → **`1.7848 ms/SSB`**
  - `A3 (L=2, d=40)`: `1.8012 MFLOPs` → `2.3490 ms/SSB`
  - `v2-L2 (L=2, d=40)`: `2.0485 MFLOPs` → `2.8336 ms/SSB`
- **원인**: `B=1` SSB 추정처럼 텐서 크기가 매우 작을 때(`48 × 64` = `3,072` floats)는 GPU 연산기(Tensor/CUDA Core)가 포화되지 않고 **커널 실행(launch) 오버헤드와 텐서 재정렬(`_scatter_to_grid`의 slice/cat/stack, `_gather_from_grid`의 cat/transpose/contiguous, `repeat_interleave`)** 이 지연을 지배합니다.
- `v2-L1-Wide`는 `L=1`로 블록을 1층으로 줄여 커널 실행 횟수를 절반 가까이 감축했기 때문에 `A3`보다 `24.0%`, `v2-L2`보다 **`37.0%` 더 빠른 GPU 지연(`1.785 ms`)**을 달성했습니다.

---

## 6. 실전 인수인계 가이드 (사용·체크포인트·재현·확장)

### 6.1 모델 생성 및 추론 파이프라인 최소 예제

```python
import numpy as np
import torch
from src.features.sp_frontend import (
    SPFrontendConfig,
    apply_sp_inverse_phase_torch,
    apply_sp_zscore,
    extract_sp_frontend_sample,
)
from src.models.factory import build_model

# 1. 체크포인트 로드 (v2-L2 또는 v2-L1-Wide; v1 A3도 동일 인터페이스로 로드 가능)
ckpt_path = "results/run_13_sp_sepmixer_v2_144re/sp_sepmixer_v2_l2/best.pt"
ckpt = torch.load(ckpt_path, map_location="cuda", weights_only=False)

model = build_model(ckpt["model_name"], **ckpt["model_kwargs"]).to("cuda").eval()
model.load_state_dict(ckpt["model_state_dict"], strict=True)  # v1/v2 모두 strict=True

mu_sp = np.asarray(ckpt["mu_sp"], dtype=np.float32)    # 반드시 Train-only 통계 사용!
std_sp = np.asarray(ckpt["std_sp"], dtype=np.float32)
sp_cfg = SPFrontendConfig(**ckpt["sp_frontend_cfg"])

# 2. Stage A 전처리 (단일 (240, 4) 복소 grid 입력)
fe = extract_sp_frontend_sample(rx_grid, pci=int(pci), ssb_index=int(ssb_index), cfg=sp_cfg)
x_sp = torch.from_numpy(fe["x_sp"]).unsqueeze(0).to("cuda")                    # [1, 5, 576, 1]
z_sp = torch.from_numpy(apply_sp_zscore(fe["z_sp"][None, :], mu_sp, std_sp)).to("cuda")  # [1, 4]
p_576_ri = torch.from_numpy(fe["p_576_ri"]).unsqueeze(0).to("cuda")            # [1, 2, 576, 1]
scale = float(fe["scale"])

# 3. Stage B 추론 + Stage A 역위상/이득 복원 -> 최종 576-RE 복소 채널 추정치
with torch.no_grad():
    h_aligned = model(x_sp, z_sp=z_sp)                                         # [1, 2, 576, 1]
    h_unaligned_ri = apply_sp_inverse_phase_torch(h_aligned, p_576_ri) * scale # [1, 2, 576, 1]
```

### 6.2 체크포인트 스키마 및 `v1 ↔ v2` 호환 규약

- **`best.pt` 공통 키**: `run_name`, `method_key`, `display_label`, `ablation_group`, `model_name` (`"sp_sepmixer"`), `model_kwargs`, `use_stage_a`, `use_sp_film`, `pilot_mode`, `norm_mode`, `token_layout`, `sp_frontend_cfg`, `mu_sp`, `std_sp`, `seed`, `epoch`, `best_val_mean_nmse_576_db`, `best_val_lin_nmse_576_db`, `best_val_loss`, `model_state_dict`.
- **`v1 (A3)` 하위 호환 보장 장치**:
  - `ConvSepSSBNet`의 기본값은 `global_token_rank=0, use_shrink_gate=False`입니다.
  - `sp_mlp` 레이어 구조(`Sequential(Linear(4,16), GELU, Linear(16, 2*d*L))`)와 키 이름을 변경하지 않고 `forward`에서 `sp_mlp[0..1]`만 슬라이싱해 공유했기 때문에, [`run_12`](../results/run_12_sp_sepmixer_144re/a3_sp_sepmixer_bridge/best.pt) v1 체크포인트 6종 모두 **`strict=True`**로 무수정 로드됩니다([`tests/test_sp_sepmixer.py`](../tests/test_sp_sepmixer.py) 검증 완료).

### 6.3 유지보수 시 절대 지켜야 할 규약 & 함정 (Pitfalls)

1. **`nn.Conv1d` 금지**: [`src/eval/metrics.py:profile_model_complexity()`](../src/eval/metrics.py)는 `nn.Conv2d`와 `nn.Linear`만 훅킹합니다. 토큰 축 연산은 반드시 `nn.Linear(48, r)`처럼 `Linear`를 쓰거나 2D `nn.Conv2d`를 사용해야 FLOPs 누락이 발생하지 않습니다.
2. **Stage A Z-score Data Leakage 금지**: `z_sp` 표준화 평균/표준편차(`mu_sp`, `std_sp`)는 오직 Train Split에서만 `compute_sp_zscore_stats()`로 산출하며, Val/Test/Sweep에서는 반드시 체크포인트에 저장된 값을 그대로 사용해야 합니다.
3. **HDF5 `rx` 텐서 차원 주의**: `dataset_3gpp_3p5g.h5`의 `rx` shape은 `[N, 1, 240, 4]`입니다. `extract_sp_frontend_sample()`은 `(240, 4)`를 요구하므로 `rx[i, 0]`으로 안테나 축을 제거해야 합니다.
4. **3GPP Sweep 샘플 페어링 검증**: 새 모델이나 설정을 평가할 때는 반드시 [`scripts/run_sp_sepmixer_v2_benchmark.py`](../scripts/run_sp_sepmixer_v2_benchmark.py)의 `_sync_cal_gen_rng_state` 및 `Max |LS_local - LS_ref| <= 1e-4 dB` 어설션을 유지해야 `run_11`/`run_12` 곡선과 공정 비교가 보장됩니다.
5. **보호 디렉토리**: `NRdump/` 원본과 `archive/`는 절대 읽기·수정·삭제하지 마십시오(`AGENTS.md`).

### 6.4 단위 테스트 & 벤치마크 재현 커맨드 (Windows PowerShell 5.1)

```powershell
# 1. 단위 테스트 (SP-SepMixer v1/v2 + 144RE + Model Factory, 48 tests)
.\.venv\Scripts\python.exe -m pytest tests\test_sp_sepmixer.py tests\test_dl_3gpp_144re.py tests\test_models.py -v

# 2. 빠른 E2E 스모크 테스트 (임시 폴더 사용 후 삭제 권장)
.\.venv\Scripts\python.exe scripts\run_sp_sepmixer_v2_benchmark.py --config configs\benchmark_sp_dl_v2_144re.json --fast-smoke --output-dir results\_tmp_v2_smoke

# 3. 300-epoch 전체 학습 및 Sweep 1-3 평가 재실행 (RTX 3060 기준 약 15~20분)
.\.venv\Scripts\python.exe scripts\run_sp_sepmixer_v2_benchmark.py --config configs\benchmark_sp_dl_v2_144re.json --device auto

# 4. 학습 없이 플롯만 재생성 (--replot-only)
.\.venv\Scripts\python.exe scripts\run_sp_sepmixer_v2_benchmark.py --config configs\benchmark_sp_dl_v2_144re.json --replot-only
```

### 6.5 후속 `v3` 연구·엔지니어링 권장 과제 (현재 남아 있는 격차 기반)

1. **저SNR `-1.2 dB` 격차 해소 (`v2-L2 -4.129` vs `MLP-Mixer -5.332 dB` in `[-15,-10)`)**:
   - 원인 가설: `v2`는 `Bridge-Gap` 뒤 출력단에서 `g_576 * H_DFT`를 한 번만 수축하지만, `x_sp[:, 0:2]`와 `x_sp[:, 2:4]`가 `input_proj`를 통과할 때부터 이미 `25/60` 잡음을 포함한 `H_DFT` 스케일에 묶여 있습니다. **Stem 입력 전단(`x_sp`)에서도 Blind-SNR 스케일링 또는 $r=24 \sim 32$ 토큰 혼합을 `L=1/2`에 적용**하는 방향을 검토할 가치가 있습니다.
2. **`v2-L2` GPU 지연 시간 절반 단축 (`2.83 ms` → `< 1.0 ms`)**:
   - `_scatter_to_grid` / `_gather_from_grid`의 동적 `slice + cat + stack + contiguous` 호출 대신 사전 계산된 고정 인덱스 텐서(`register_buffer`) 기반 단일 `scatter`/`index_select` 또는 `torch.compile` / TensorRT 퓨전으로 커널 런치 오버헤드를 제거할 수 있습니다.
3. **다중 버스트(`multi_burst`) 및 실제 BLER 평가 (`src/eval/`) 확장**:
   - 현재까지 `144 RE` 단일 스냅샷 NMSE 기준으로 검증되었으며, 다음 마일스톤에서는 학습된 `A3` / `v2-L2` / `v2-L1-Wide` 체크포인트를 PBCH 디코딩(BLER) 및 다중 버스트 시나리오로 연계할 수 있습니다.

---

## 7. 검증된 원문 논문 근거 색인 (`docs/PAPER_EXTRACTION_SP_SEPMIXER_KO.md`)

| 적용 구조 요소 | 검증된 원문 논문 및 절/수식 |
| :--- | :--- |
| Stage A 25-탭 DFT 창 (`L+=13, L-=12`) | **van de Beek et al.**, IEEE VTC 1995, Sec. III-B Eqs. (16)–(17) ([`PDF`](ML-CE/On_channel_estimation_in_OFDM_systems.pdf)) |
| `v2` Low-Rank `global_token_rank=16` ($2BT+1 \approx 17.9$) & **Blind-SNR Shrinkage Gate `g_576`** ($\delta_k$) | **Edfors et al.**, IEEE VTC 1996, Sec. III-B Eqs. (6)–(9), Fig. 4, p. 925 ([`PDF`](ML-Common/OFDM_channel_estimation_by_singular_value_decomposition.pdf)) |
| Stage A $\|H_k\|^2$ MRC 위상 추정 (`r_f, r_t13`) & ICI 무시 정당성 | **Speth et al.**, IEEE TCOM 1999/2001 Part I Eq. (42),(47) & Part II Eqs. (13)–(14) ([`Part I`](ML-Common/Optimum_receiver_design_for_wireless_broad-band_systems_using_OFDM._I.pdf), [`Part II`](ML-Common/Optimum_receiver_design_for_wireless_broad-band_systems_using_OFDM._2.pdf)) |
| Pre-LN Token/Channel 분리 구조 & 기준선 `MLP-Mixer` | **Tolstikhin et al.**, NeurIPS 2021, Sec. 2 Eq. (1), Fig. 1 ([`PDF`](ML-CE/NeurIPS-2021-mlp-mixer-an-all-mlp-architecture-for-vision-Paper.pdf)) |
| `12×1` RB 패치 스템 + 대형 깊이별 공간 혼합 | **Trockman & Kolter**, TMLR 2023, Sec. 2 Eqs. (1)–(3) ([`PDF`](ML-Common/Patches%20Are%20All%20You%20Need.PDF)) |
| Isotropic 블록 내 LayerScale 미사용 & `dwconv_dil` 뒤 무활성화 | **Liu et al.**, CVPR 2022 (*ConvNeXt*), App. A.1 p. 9 ([`PDF`](ML-Common/A%20ConvNet%20for%20the%202020s.pdf)) |
| `se_reduction=4`, 48-토큰 GAP, `channel_mlp` 전 배치 | **Hu et al.**, CVPR 2018 (*SE-Net*), Sec. 3.1 & Table 10 p. 8 ([`PDF`](ML-Common/Squeeze-and-Excitation%20Networks.pdf)) |
| Depthwise-Separable FLOPs 효율 분해 | **Howard et al.**, arXiv:1704.04861 (*MobileNets*), Sec. 3.1–3.2 ([`PDF`](ML-Common/MobileNets-%20Efficient%20Convolutional%20Neural%20Networks%20for%20Mobile%20Vision%20Applications.pdf)) |
| 공유 `sp_mlp` + `u * (1 + gamma) + beta` 비제한 FiLM | **Perez et al.**, AAAI 2018 (*FiLM*), App. 7.2 Eq. (3) p. 11 ([`PDF`](ML-Common/FiLM-%20Visual%20Reasoning%20with%20a%20General%20Conditioning%20Layer.pdf)) |
| `dwconv_dil` 얕은 망 필수성 & `X_SP` 5ch 희소 잔차+마스크 입력 | **Honkala et al.**, *DeepRx* Sec. III, Fig. 3 ([`PDF`](ML-Common/DeepRx.pdf)); *EqDeepRx* Sec. III, Table III (`14.5×` 절감) ([`PDF`](ML-Common/EqDeepRx%20-%20Learning%20a%20Scalable%20and%20Interference%20Mitigating%20MIMO%20Receiver.pdf)) |
