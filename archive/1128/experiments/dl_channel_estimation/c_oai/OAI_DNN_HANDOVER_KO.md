# OAI (USRP B210) 이식용 YeDNN 5G NR SSB 채널 추정기 C 구현 인수인계서

> **대상 모델:** Dump-Aware `YeDNN` (MLP `288 -> 500 -> 250 -> 120 -> 1944`)  
> **원본 체크포인트:** [dnn_aware.pt](../../../results/dl_channel_estimation/run_01/models/dnn_aware.pt) (`535,094` `float32` parameters, Best Val NMSE `-12.80 dB`)  
> **원본 Python 참조:** [models.py](../python/dlce/models.py), [preprocessing.py](../python/dlce/preprocessing.py), [ssb_geometry.py](../python/dlce/ssb_geometry.py), [infer.py](../python/dlce/infer.py)

---

## 1. 산출물 구성 (`experiments/dl_channel_estimation/c_oai/`)

| 파일 | 역할 | 비고 |
|---|---|---|
| [yednn_weights.h](yednn_weights.h) | 가중치 차원 매크로 및 `extern const float` 선언 | 4개 Linear 계층 (`w0,b0` ~ `w3,b3`) |
| [yednn_weights.c](yednn_weights.c) | `dnn_aware.pt`에서 추출한 `float32` 가중치 배열 | 총 `535,094`개 (~2.04 MB `.rodata`) |
| [dlce_yednn.h](dlce_yednn.h) | C99 추론 및 전/후처리 API 헤더 | Grid 입력용 / LS 파일럿 입력용 2종 제공 |
| [dlce_yednn.c](dlce_yednn.c) | DM-RS 생성, LS 추출, 블라인드 정렬, MLP 순전파, 채널 복원 구현 | 순수 C99 (`malloc` 없음, 스택 ~13 KB, Thread-safe) |
| [export_dnn_weights.py](export_dnn_weights.py) | `.pt` → `yednn_weights.h/.c` 재생성 스크립트 | 재학습 시 동일 명령으로 가중치 갱신 |
| [test_yednn.c](test_yednn.c) | 바이너리 테스트 벡터 실행용 C CLI | Linux/OAI 호스트에서 PyTorch 일치성 검증용 |
| [verify_c_port.py](verify_c_port.py) | 가중치 bit-exact 검증 및 C 바이너리 vs PyTorch 오차 검증 | C 컴파일러가 있으면 `test_yednn` 자동 빌드/비교 |
| [Makefile](Makefile) | Linux 호스트 단독 빌드 스크립트 | `make`로 `test_yednn` 빌드 |

---

## 2. 전체 파이프라인 개요

본 모델은 **OAI의 기존 보간(Interpolation) 결과를 입력으로 받지 않습니다.**  
PBCH DM-RS 위치에서 구한 **Raw LS 파일럿 144개**만 입력받아 전처리(블라인드 정규화·위상 정렬) 후 MLP를 통과시키고, **전체 SSB 그리드 `[240, 4]` 채널**을 출력합니다.

```mermaid
flowchart LR
    A["수신 SSB 그리드<br/>rx [240, 4] complex"] --> B["1. DM-RS LS 추출<br/>144개 파일럿 (Interpolation 전)"]
    B --> C["2. 블라인드 상태 추정<br/>(s, dphi, omega)"]
    C --> D["3. 파일럿 정렬<br/>exp(-j*(omega*k' + dphi*t)) / s"]
    D --> E["4. YeDNN MLP 순전파<br/>288 -> 500 -> 250 -> 120 -> 1944"]
    E --> F["5. v = PCI mod 4<br/>Equivariant Slicing [243,4] -> [240,4]"]
    F --> G["6. 물리 스케일/위상 복원<br/>* exp(+j*(omega*k' + dphi*l)) * s"]
    G --> H["최종 추정 채널<br/>H_hat [240, 4] -> PBCH 432 RE 등화"]
```

---

## 3. 전처리 파이프라인 상세 규격 (Pre-processing)

### 3.1 SSB 그리드 및 DM-RS 파일럿 배치 규약

* **대상 규격:** 5G NR 30 kHz SCS Case C SSB (`240` subcarriers $\times$ `4` OFDM symbols)
* **C 메모리 레이아웃:** `[k * 4 + sym]` (`k ∈ [0..239]`, `sym ∈ [0..3]`, Row-major)
* **PBCH DM-RS 위치 (`144`개):**
  * 부반송파 인덱스: `k = 4 * m + v`, 여기서 `v = PCI mod 4` (`m ∈ [0..59]`)
  * 심볼 인덱스: `sym = t + 1` (`t ∈ {0, 1, 2}` → SSB 심볼 2, 3, 4번째)
  * **SSS Gap 제외:** `t = 1` (`sym = 2`)에서는 중앙 `m ∈ [12..47]`(36개)이 SSS 구간이므로 제외됩니다. 따라서 유효 파일럿 수는 `60 + 24 + 60 = 144`개입니다.

> [!IMPORTANT]
> **파일럿 입력 순서 (`pilot_order`) 고정**  
> `YeDNN`의 첫 번째 계층은 `t`가 바깥 루프, `m`이 안쪽 루프인 column-major 순서에 맞춰 학습되었습니다.  
> * `p = 0..59`: `t = 0` (`sym = 1`), `m = 0..59`  
> * `p = 60..71`: `t = 1` (`sym = 2`), `m = 0..11`  
> * `p = 72..83`: `t = 1` (`sym = 2`), `m = 48..59`  
> * `p = 84..143`: `t = 2` (`sym = 3`), `m = 0..59`  
>
> OAI에서 이미 추출한 LS 파일럿을 `dlce_yednn_estimate_from_ls()`로 바로 넘길 경우에도 **반드시 위 144개 순서**를 맞춰야 합니다.

### 3.2 DM-RS 기준 시퀀스 및 LS 추정 (`dlce_pbch_dmrs_ref`, `dlce_extract_ls_pilots`)

* **TS 38.211 7.4.1.4.1 (`Lmax = 8`) 기준 시퀀스:**
  $$c_{\text{init}} = 2^{11}(\bar{i}_{\text{SSB}} + 1)\left(\left\lfloor \frac{\text{PCI}}{4} \right\rfloor + 1\right) + 2^6(\bar{i}_{\text{SSB}} + 1) + (\text{PCI} \bmod 4)$$
  $N_c = 1600$ 이후 288비트 Gold 시퀀스 $c(n)$으로 144개 QPSK 심볼 생성:
  $$\text{ref}[p] = \frac{(1 - 2c(2p)) + j(1 - 2c(2p+1))}{\sqrt{2}}$$
* **LS 추정:** $\text{ls}[p] = \text{rx}[4m + v,\; t+1] / \text{ref}[p]$

### 3.3 블라인드 상태 추정 및 위상·스케일 정렬 (`dlce_estimate_state`, `dlce_align_pilots`)

USRP 실측 환경에서 발생하는 AGC/수신 이득 편차, 잔여 CFO/심볼 간 위상 회전, 샘플링/타이밍 오프셋(STO)을 네트워크가 직접 외삽하지 않도록 입력 전에 정규화·정렬합니다.

1. **파일럿 RMS 스케일 (`s`):**
   $$s = \sqrt{\frac{1}{144}\sum_{p=0}^{143} |\text{ls}[p]|^2 + 10^{-12}}$$
2. **심볼 간 위상 회전 (`dphi`, rad/symbol):** (`enable_align == 1`일 때)
   * 동일 $m$에서 인접 파일럿 심볼 쌍 $(t=0 \to 1)$, $(t=1 \to 2)$의 공액 곱 합 계산:
     $$c_t = \sum \text{lat}[m, 1]\cdot\text{lat}[m, 0]^* + \sum \text{lat}[m, 2]\cdot\text{lat}[m, 1]^*$$
   * Coherence $\rho_t = |c_t| / (\sum |\text{pt}_1| + \sum |\text{pt}_2| + 10^{-12})$
   * $\rho_t \ge 0.15$이면 $\Delta\phi = \text{atan2}(\Im(c_t), \Re(c_t))$, 아니면 $0$
3. **주파수 위상 기울기 (`omega`, rad/subcarrier):** (`enable_align == 1`일 때)
   * 동일 심볼 내 인접 파일럿 부반송파 쌍($m \to m+1$, 실제 간격 4 RE)의 공액 곱 합:
     $$c_f = \sum \text{lat}[m+1, t]\cdot\text{lat}[m, t]^*$$
   * Coherence $\rho_f = |c_f| / (\sum |\text{pf}| + 10^{-12})$
   * $\rho_f \ge 0.15$이면 $\omega = \text{clamp}\!\left(\frac{\text{atan2}(\Im(c_f), \Re(c_f))}{4},\; -\frac{2\pi\cdot 72}{1024},\; +\frac{2\pi\cdot 72}{1024}\right)$, 아니면 $0$
4. **파일럿 정렬:**
   * 중심화 부반송파 인덱스: $k' = (4m + v) - 120.5$
   * 정렬 위상: $\psi = \omega \cdot k' + \Delta\phi \cdot t$
   * $\text{pil\_al}[p] = \frac{\text{ls}[p]\cdot e^{-j\psi}}{s}$

---

## 4. YeDNN 추론 구조 (`dlce_yednn_forward_aligned`)

1. **입력 벡터 구성 (`x[288]`):**
   * `x[0..143] = Re(pil_al[0..143])`
   * `x[144..287] = Im(pil_al[0..143])`
2. **4-Layer MLP (`float32` GEMV + ReLU):**
   * `h1[500] = ReLU(W0 * x + b0)` (`500 x 288`)
   * `h2[250] = ReLU(W1 * h1 + b1)` (`250 x 500`)
   * `h3[120] = ReLU(W2 * h2 + b2)` (`120 x 250`)
   * `y[1944] = W3 * h3 + b3` (`1944 x 120`, 활성화 함수 없음)
3. **Equivariant Slicing (`[2, 243, 4]` → `[240, 4]`):**
   * 출력 `y`는 `[2 (re/im), 243 (subcarrier), 4 (sym)]` row-major 배치 (`plane = 972`, offset = `r * 4 + sym`)
   * `v = PCI mod 4`에 대해 시작 행 `start_r = 3 - v`부터 `240`개 부반송파를 크롭:
     `h_al[k, sym] = y[:, (3 - v) + k, sym]` (`k = 0..239`, `sym = 0..3`)

---

## 5. 후처리 파이프라인 상세 규격 (Post-processing)

### 5.1 물리 스케일 및 위상 램프 복원 (`dlce_restore_channel`)

전처리에서 제거했던 스케일 $s$와 2D 선형 위상 램프를 `[240, 4]` 전체 출력 그리드에 다시 곱해 수신 신호 `rx`와 동일한 물리 단위로 되돌립니다.

* $k' = k - 120.5$ (`k = 0..239`)
* $l = \text{sym} - 1$ (`sym = 0..3` $\Rightarrow l \in \{-1, 0, 1, 2\}$; 파일럿 심볼 `sym = 1, 2, 3`의 $t = 0, 1, 2$와 정확히 일치하며, 첫 번째 심볼 `sym = 0`은 $l = -1$로 외삽)
* $\text{ramp}(k, \text{sym}) = \omega \cdot k' + \Delta\phi \cdot l$
* **최종 복원:**
  $$H_{\text{out}}[k, \text{sym}] = s \cdot H_{\text{al}}[k, \text{sym}] \cdot e^{+j\,\text{ramp}(k, \text{sym})}$$

---

## 6. OAI 통합 시 필수 체크리스트 (주의사항)

1. **배열 축 및 고정소수점(`c16_t`) 변환**
   * OAI의 주파수 영역 수신 버퍼 `rxdataF`는 일반적으로 `[sym][sc]` 순서의 `int16_t` 복소수(`c16_t`: `{int16_t r, i;}`)입니다.
   * `dlce_yednn_estimate_from_grid()`를 호출할 때는 SSB 영역(연속 240 부반송파 × 4 심볼)을 `[k * 4 + sym]` 순서의 `float` 배열 `rx_re[960]`, `rx_im[960]`으로 변환해 넘겨야 합니다.
   * **스케일 일관성:** 본 파이프라인은 내부에서 $s$로 나누고 마지막에 다시 $s$를 곱하므로 **스케일 불변(scale-equivariant)**입니다. 즉, `c16_t` 정수값을 그대로 `(float)` 캐스팅해 넣어도 동작하며, 출력 `h_out` 역시 `rx`와 같은 단위로 나옵니다. 단, OAI 등화기(MMSE/MRC)에 넣는 **잡음 분산(`nv` / `n0`)도 반드시 `rx`, `h_out`과 동일한 스케일 제곱 단위**여야 합니다.
2. **OAI DM-RS / PBCH 추출 함수와의 정합성 (`dlce_yednn_estimate_from_ls` 사용 시)**
   * OAI 기존 코드(`nr_pbch_channel_estimation` 등)에서 이미 `rx_dmrs * conj(dmrs_ref)`로 LS 파일럿을 계산하고 있다면, `dlce_yednn_estimate_from_ls(ls_re, ls_im, pci % 4, 1, h_out_re, h_out_im)`를 직접 호출하면 DM-RS 시퀀스 재계산을 생략할 수 있습니다.
   * 단, 이때 **OAI의 `ibar` ($\bar{i}_{\text{SSB}}$) 가설(hypothesis) 탐색 루프**와 파일럿 순서(`pilot_order`: `t` outer, `m` inner)가 일치하는지 반드시 확인하십시오. (`ibar` 후보마다 DM-RS 시퀀스가 달라지므로, OAI가 여러 `ibar` 후보에 대해 PBCH 복호를 시도하는 구조라면 각 `ibar`별 LS 입력에 대해 본 함수를 호출해야 합니다.)
3. **PBCH 데이터 RE 매핑 (432 REs)**
   * 출력 `h_out[k * 4 + sym]`에서 PBCH 등화에 사용하는 RE는 `sym ∈ {1, 2, 3}` 중 DM-RS(`k = 4*m + v`)와 `sym = 2`의 SSS 구간(`k ∈ [48..191]`)을 제외한 **432개 PBCH 데이터 RE**입니다.
4. **실시간 연산 성능 (`USRP B210` Host PC)**
   * SSB 1회 추정당 연산량은 약 `532,280` MACs(`float32`)이며 `malloc`/동적할당이 전혀 없습니다.
   * OAI `CMakeLists.txt`에서 `dlce_yednn.c`와 `yednn_weights.c`를 컴파일할 때 `-O3 -march=native -ffast-math` (또는 AVX2/FMA) 옵션을 켜면 `linear_relu()` 내적 루프가 자동 벡터화되어 수십 마이크로초(µs) 수준으로 실행됩니다.

---

## 7. OAI 호스트(Linux) 빌드 및 PyTorch 수치 검증 방법

1. **단독 테스트 바이너리 빌드:**
   ```bash
   cd experiments/dl_channel_estimation/c_oai
   make
   ```
2. **PyTorch 출력과의 수치 일치성 검증:**
   * Python 환경에서 아래 명령을 실행하면 `test_in.bin`을 생성하고 `test_yednn`을 실행한 뒤 PyTorch 추론 결과(`infer.py`)와의 최대 절대 오차(`max_abs_err`) 및 상대 L2 오차를 검증합니다.
   ```bash
   python3 verify_c_port.py
   ```
3. **가중치 재추출 (재학습 후 업데이트 시):**
   ```bash
   python3 export_dnn_weights.py --ckpt /path/to/dnn_aware.pt --out-dir .
   ```
