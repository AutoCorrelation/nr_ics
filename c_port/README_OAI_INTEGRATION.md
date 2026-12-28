# 5G NR SSB PBCH DM-RS Neural Mixer — Linux C11 & OpenAirInterface5G (OAI) 포팅 가이드

본 디렉터리(`c_port/`)는 5G NR SSB PBCH DM-RS 채널 추정을 위한 두 가지 최적화된 신경망 아키텍처를 **순수 Linux C11 (`-lm` 외 외부 라이브러리 의존성 없음, 추론 시 `malloc` 0회)** 으로 포팅하고, 실제 OpenAirInterface5G (`openairinterface5g`) UE PHY 코드에 바로 삽입할 수 있도록 구성한 패키지입니다.

---

## 1. 포팅된 2종 아키텍처 (공통 C API · LeakyReLU 0.2 · RMS Scale-Equivariant)

두 모델 모두 **단일 통합 가중치 세트**로 **Multi-SNR (`-8 ~ +20 dB`)** 및 **TDL-B (NLOS) + TDL-D (LOS)** 혼합 환경, **Multi-PCI ($v = \mathrm{PCI}\bmod 4$)**, **USRP n78 잔여 오차 (STO $\pm 4$ samples, CFO $\pm 350$ Hz)** 에서 SNR 추정기 없이 동작하도록 재학습되었습니다.

| 아키텍처 Enum | 파라미터 | FLOPs / SSB | `.bin` 크기 | 특징 및 권장 용도 |
| :--- | :---: | :---: | :---: | :--- |
| `NR_SSB_MIXER_SPECTRAL_DELAY_12X3` | `235,864` | `8.62M` | `~0.94 MB` | **실시간 OAI 최우선**: 20-pt Orthonormal DFT + 동적 Delay 게이팅, 초저지연 |
| `NR_SSB_MIXER_PHASE_EQUIV_HYBRID` | `493,910` | `28.63M` | `~1.98 MB` | **최고 정확도**: 신뢰도 게이팅 STO/CFO $\text{SO}(2)$ 역회전 + RB 경계 중첩 Conv + Complex/Delay 교차 블록 |

### 핵심 실전 설계 (OAI / USRP 배포용)
1. **활성함수 `LeakyReLU(negative_slope = 0.2f)`**: GELU(`erff`) 대비 분기/연산 비용을 대폭 줄이면서 복소 채널의 음수 위상·기울기를 보존.
2. **정확한 RMS 전력 정규화 & 복원 (Scale-Equivariance)**:
   $$\hat{\mathbf{H}} = \mathrm{rms}(\mathbf{r}_p) \cdot f_\theta\!\left(\frac{\mathbf{r}_p}{\mathrm{rms}(\mathbf{r}_p)}\right), \quad \mathrm{rms}(\mathbf{r}_p) = \sqrt{\frac{1}{144}\sum_{i=0}^{143} |r_p[i]|^2 + 10^{-12}}$$
   USRP RX Gain / AGC 변화로 OAI `c16_t` 스케일이 $10\times \sim 4096\times$ 변해도 출력 스케일이 수학적으로 정확히 보존됩니다 (`NRdump` 실측 후처리 규격 준수).
3. **Zero-Malloc Thread-Safe Hot Path**: 추론 중 동적 메모리 할당이 없으며, 호출자(또는 워커 스레드별)가 `nr_ssb_mixer_workspace_t`(~160 KB)를 전달해 멀티스레드 OAI UE 환경에서 안전하게 병렬 실행 가능합니다.
4. **이중 가중치 로딩 지원**:
   - **런타임 `.bin` 로딩**: `oai_nr_pbch_mixer_init_bin(&ctx, "weights/phase_equiv_hybrid_lrelu02.bin")`
   - **컴파일 타임 `.h` 내장**: `weights/spectral_delay_12x3_lrelu02.h` 또는 `weights/phase_equiv_hybrid_lrelu02.h`를 `#include` 하여 파일 I/O 없이 즉시 초기화 (`oai_nr_pbch_mixer_init_static`).

---

## 2. 재학습 모델 성능 요약 (단일 통합 가중치 · Multi-SNR `-8..+20 dB` · TDL-B/D)

단일 가중치 세트(SNR 추정기 미사용, 임의의 USRP AGC 이득 불변)로 4,000 Test 프레임 평가 결과:

### TDL-B (NLOS, USRP n78 Step 1)
| SNR (dB) | OAI `filt8` Q14 (BLER) | `LS2D` (BLER) | `spectral_delay_12x3` (BLER) | `phase_equiv_hybrid` (BLER) |
| :---: | :---: | :---: | :---: | :---: |
| **-8.0** | +5.84 dB (99.95%) | +5.74 dB (99.95%) | **-5.81 dB (30.08%)** | -5.78 dB (30.70%) |
| **-6.0** | +3.83 dB (92.63%) | +3.74 dB (92.40%) | -7.24 dB (1.68%) | **-7.31 dB (1.55%)** |
| **-4.0** | +1.84 dB (23.43%) | +1.74 dB (22.25%) | -8.72 dB (**0.05%**) | **-8.87 dB (0.08%)** |
| **0.0** | -2.15 dB (0.00%) | -2.24 dB (0.00%) | -11.87 dB (0.00%) | **-12.16 dB (0.00%)** |
| **10.0** | -12.14 dB (0.00%) | -12.22 dB (0.00%) | -20.70 dB (0.00%) | **-21.08 dB (0.00%)** |
| **20.0** | -21.91 dB (0.00%) | -21.92 dB (0.00%) | -28.97 dB (0.00%) | **-29.45 dB (0.00%)** |

### TDL-D (LOS, USRP n78 Step 1)
| SNR (dB) | OAI `filt8` Q14 (BLER) | `LS2D` (BLER) | `spectral_delay_12x3` (BLER) | `phase_equiv_hybrid` (BLER) |
| :---: | :---: | :---: | :---: | :---: |
| **-8.0** | +5.83 dB (99.93%) | +5.74 dB (99.90%) | -7.50 dB (10.78%) | **-8.00 dB (9.10%)** |
| **-6.0** | +3.83 dB (89.90%) | +3.73 dB (89.05%) | -9.36 dB (0.05%) | **-9.91 dB (0.00%)** |
| **-4.0** | +1.84 dB (12.35%) | +1.74 dB (11.23%) | -11.12 dB (0.00%) | **-11.65 dB (0.00%)** |
| **0.0** | -2.16 dB (0.00%) | -2.25 dB (0.00%) | -14.31 dB (0.00%) | **-14.87 dB (0.00%)** |
| **10.0** | -12.16 dB (0.00%) | -12.25 dB (0.00%) | -21.65 dB (0.00%) | **-22.23 dB (0.00%)** |
| **20.0** | -22.12 dB (0.00%) | -22.19 dB (0.00%) | -29.25 dB (0.00%) | **-30.31 dB (0.00%)** |

---

## 3. Linux 빌드 및 PyTorch Golden Vector 정밀 검증

Linux 환경(OAI 타겟 머신 또는 Ubuntu/Debian)에서 `c_port/` 디렉터리로 이동 후 아래 명령을 실행합니다:

```bash
cd c_port

# 1. 기본 빌드 및 .bin 가중치 + OAI c16_t FFT wrap-around 검증 + 레이턴시 벤치마크
make test

# 2. 컴파일 타임 .h 헤더 내장 모드까지 함께 검증
make test-static

# 3. CMake 빌드 (OAI 통합과 동일한 방식)
cmake -B build_cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build_cmake -j
./build_cmake/test_nr_ssb_mixer \
    weights/spectral_delay_12x3_lrelu02.bin \
    weights/phase_equiv_hybrid_lrelu02.bin \
    tests/golden_vectors.bin
```

검증 항목 (`tests/test_nr_ssb_mixer.c`):
- PyTorch 출력(`tests/golden_vectors.bin`, TDL-B/D × 전 PCI $v\in\{0..3\}$ × `-8..20 dB`) 대비 `max_abs_err < 5e-4` 및 `rel_diff < -70 dB`
- `4096×` 이득 스케일링 시 Exact Scale-Equivariance 오차 `< 1e-4`
- OAI `N_FFT=512` FFT-wrap 경계(`first_sc_fft=392`) 통과 `c16_t` 3심볼 일괄 추정 검증
- 단일 스레드 CPU 추론 레이턴시 측정 (`us / SSB`)

---

## 3. OpenAirInterface5G (`openairinterface5g`) 코드 통합 방법

### 3.1 파일 배치 및 CMakeLists.txt 등록

1. `c_port/include/*.h` 및 `c_port/src/*.c`를 OAI 트리에 복사합니다 (예: `openair1/PHY/NR_UE_ESTIMATION/nr_ssb_mixer/`).
2. `openair1/PHY/NR_UE_ESTIMATION/CMakeLists.txt` (또는 상위 `CMakeLists.txt`)에 소스와 매크로를 추가합니다:

```cmake
add_subdirectory(nr_ssb_mixer)
# 또는 기존 NR_UE_ESTIMATION 타겟에 직접 추가:
target_sources(PHY_UE PRIVATE
    openair1/PHY/NR_UE_ESTIMATION/nr_ssb_mixer/src/nr_ssb_mixer.c
    openair1/PHY/NR_UE_ESTIMATION/nr_ssb_mixer/src/oai_nr_pbch_mixer_hook.c
)
target_include_directories(PHY_UE PRIVATE
    openair1/PHY/NR_UE_ESTIMATION/nr_ssb_mixer/include
)
target_compile_definitions(PHY_UE PRIVATE OAI_INTEGRATION)
```

### 3.2 UE 초기화 시 모델 1회 로드 (`openair1/PHY/INIT/nr_init_ue.c`)

```c
#include "oai_nr_pbch_mixer_hook.h"

/* 전역 read-only 컨텍스트 (또는 PHY_VARS_NR_UE 멤버로 추가) */
static oai_nr_pbch_mixer_ctx_t g_pbch_mixer_ctx;

void init_nr_pbch_mixer_once(const char *weights_bin_path) {
    /* 옵션 A: .bin 파일 런타임 로드 */
    if (oai_nr_pbch_mixer_init_bin(&g_pbch_mixer_ctx, weights_bin_path) != 0) {
        LOG_E(PHY, "Failed to load NR SSB mixer weights from %s\n", weights_bin_path);
    }

    /* 옵션 B: .h 헤더 컴파일 타임 내장 (I/O 없음)
    #include "phase_equiv_hybrid_lrelu02.h"
    oai_nr_pbch_mixer_init_static(
        &g_pbch_mixer_ctx,
        NR_SSB_MIXER_PHASE_EQUIV_HYBRID,
        PHASE_EQUIV_HYBRID_LRELU02_WEIGHTS,
        PHASE_EQUIV_HYBRID_LRELU02_NUM_FLOATS,
        PHASE_EQUIV_HYBRID_LRELU02_LRELU_SLOPE
    );
    */
}
```

### 3.3 PBCH 채널 추정 호출부 교체 (`openair1/SCHED_NR_UE/phy_procedures_nr_ue.c` / `nr_ue_pbch_procedures`)

기존 OAI는 SSB 심볼 1, 2, 3에 대해 `nr_pbch_channel_estimation(...)`을 심볼별로 3번 호출합니다. 2D 3-심볼 결합 신경망 추정을 적용하려면 해당 3회 호출을 아래 **단일 일괄 호출**로 교체합니다:

```c
#include "oai_nr_pbch_mixer_hook.h"

/* 스레드별 정적 워크스페이스 (zero malloc, ~160 KB) */
static _Thread_local nr_ssb_mixer_workspace_t tls_mixer_ws;

/* 기존 3회 nr_pbch_channel_estimation(...) 루프 대체: */
int rc = oai_nr_pbch_channel_estimation_mixer_ue(
    &g_pbch_mixer_ctx,
    &tls_mixer_ws,
    ue,
    (const c16_t *const *)rxdataF,   /* 슬롯 주파수 도메인 수신 버퍼 */
    estimateSz,                      /* dl_ch_estimates 심볼 스트라이드 */
    dl_ch_estimates,                 /* 출력 채널 추정 버퍼 [nb_antennas_rx][...] */
    ssb_start_symbol,                /* 슬롯 내 SSB symbol 0 (PSS) 인덱스 */
    ssb_start_subcarrier,            /* SSB 시작 부반송파 (k_SSB 포함) */
    ssb_index,                       /* 현재 SSB 인덱스 */
    n_hf,                            /* half-frame index (0 또는 1) */
    fp->Lmax,                        /* 4, 8, 또는 64 */
    1                                /* ch_est_sym0: dl_ch_estimates 내 SSB sym 1..3 오프셋 */
);
AssertFatal(rc == 0, "oai_nr_pbch_channel_estimation_mixer_ue failed (rc=%d)\n", rc);

/* 이후 기존 OAI nr_rx_pbch(...) 를 그대로 호출하면 향상된 dl_ch_estimates 로 등화/Polar 디코딩 수행! */
```

> **주의 (OAI 버전별 `dl_ch_estimates` 인덱스 확인)**:
> 일부 OAI 커밋은 `dl_ch_estimates`를 SSB 심볼 `1, 2, 3` (`ch_est_sym0 = 1`) 대신 PBCH 상대 심볼 `0, 1, 2` (`ch_est_sym0 = 0`) 또는 슬롯 절대 심볼 (`ch_est_sym0 = ssb_start_symbol + 1`)로 인덱싱합니다. 사용 중인 OAI 브랜치의 `nr_rx_pbch`가 읽는 심볼 오프셋에 맞춰 마지막 인자 `ch_est_sym0`만 맞추면 됩니다.

---

## 4. `U1WienerDC-OAI-Lite` (차세대 초경량 지연-부분공간 C11 모델)

기존 `nr_ssb_mixer` 대비 **FLOPs 7×~23× 절감**, **파라미터 26×~54× 절감**하면서 TDL-B/D 전 SNR에서 Oracle LMMSE (`Oracle_TestPop2D`)를 능가하는 `U1WienerDC-OAI-Lite` 모델이 동일 디렉터리에 추가 포팅되었습니다.

### 4.1 아키텍처 & 가중치 사양

| 항목 | 사양 |
| :--- | :--- |
| 모델 체크포인트 | `models/u1_wiener_dc_oai_lite.pt` (`U1WienerDC_OAI_Lite_C16`) |
| 핵심 구조 | `D=36` (`[-8, +28)`), `L=2` layers, `C=16`, `c_gate=16`, `r0=25, r1=18` (`eig_tol=1e-8`), 3-sym 144-pilot Periodogram, Exact Low-Rank Eigen-HQS |
| 파라미터 / FLOPs / 메모리 | **`9,094 params`** / **`1.226M FLOPs / SSB`** (`fe=0.162M, bb=0.850M, syn=0.215M`) / `0.035 MB` FP32 |
| C11 Export 산출물 | `weights/u1_wiener_dc_oai_lite.bin` (`87,461 floats`, **`341.7 KB`**, 사전계산 기저 포함), `weights/u1_wiener_dc_oai_lite.h` (`1,547.7 KB`), `tests/golden_delay_ce_vectors.bin` (`16 cases`, `198.2 KB`) |
| Pure-NumPy C11 Mirror 검증 | `max_abs_err = 9.537e-07`, `rel_diff = -131.27 dB`, `4096× scale_err = 0.000e+00`, `U(1) u1_err = 6.336e-07` (**ALL PASS**) |
| Stage-2 9-SNR 평균 PBCH NMSE | TDL-B `-14.25 dB`, TDL-D `-16.70 dB`, 통합 **`-15.473 dB`** |

> 참고: 본 Windows 빌드 호스트에는 로컬 `gcc`/`clang`/`cl` 컴파일러가 설치되어 있지 않으므로, 수식·비트 수준 정합성은 `scripts/export_oai_c_delay_ce.py`의 순수 NumPy C11 미러로 검증 완료되었으며, Linux OAI 타겟 머신에서 아래 명령으로 네이티브 컴파일 및 golden vector 테스트를 수행할 수 있습니다.

### 4.2 Linux 빌드 및 검증 명령

```bash
cd c_port

# 1. 런타임 .bin 로딩 + golden vector + 4096x 스케일/U(1) 검증
make test-delay-ce

# 2. 컴파일 타임 .h 헤더 내장 모드 검증
make test-delay-ce-static

# 3. 정적 라이브러리만 빌드 (OAI 링크용)
make build/libnr_ssb_delay_ce.a
```

### 4.3 OpenAirInterface5G 통합 스니펫 (`oai_nr_pbch_delay_ce_hook.h`)

```c
#include "oai_nr_pbch_delay_ce_hook.h"

/* 1. 초기화 (UE 부팅 시 1회) */
static oai_nr_pbch_delay_ce_ctx_t g_dce_ctx;
oai_nr_pbch_delay_ce_init_bin(&g_dce_ctx, "weights/u1_wiener_dc_oai_lite.bin");
/* 정적 헤더 사용 시:
#include "u1_wiener_dc_oai_lite.h"
oai_nr_pbch_delay_ce_init_static(
    &g_dce_ctx,
    &U1_WIENER_DC_OAI_LITE_HDR,
    U1_WIENER_DC_OAI_LITE_WEIGHTS,
    U1_WIENER_DC_OAI_LITE_NUM_FLOATS
);
*/

/* 2. 추론 (스레드별 정적 워크스페이스, 추론 중 malloc 0회) */
static _Thread_local nr_ssb_delay_ce_workspace_t tls_dce_ws;

int rc = oai_nr_pbch_channel_estimation_delay_ce_ue(
    &g_dce_ctx,
    &tls_dce_ws,
    ue,
    (const c16_t *const *)rxdataF,
    estimateSz,
    dl_ch_estimates,
    ssb_sym0_in_slot,
    ssb_start_subcarrier,
    ssb_index,
    n_hf,
    fp->Lmax,
    1 /* ch_est_sym0 */
);
AssertFatal(rc == 0, "oai_nr_pbch_channel_estimation_delay_ce_ue failed (rc=%d)\n", rc);
```
