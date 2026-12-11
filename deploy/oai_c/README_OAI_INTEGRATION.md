# OAI 5G NR UE PBCH/SSB Channel Estimation C99 Port (`nr_ssb_ce_oai`)

순수 ISO C99 (AVX2+FMA 및 Scalar 폴백 지원, 추론 경로 동적 메모리 할당 zero-malloc) 기반의 5G NR SSB/PBCH AI 채널 추정 라이브러리입니다. PyTorch 학습 체크포인트(`SP-SepMixer v2-L1`, `SP-SepMixer v2-L2`, `MLP-Mixer`)와 부동소수점 정합성을 유지하며 OpenAirInterface (OAI) `nr_pbch_channel_estimation.c`에 드롭인(drop-in) 통합할 수 있습니다.

---

## 1. 아키텍처 개요 및 모델 성능 비교

- **외부 의존성 없음**: 표준 C99 라이브러리(`<math.h>`, `<stdint.h>`, `<stdlib.h>`, `<stdio.h>`, `<string.h>`)와 선택적 `<immintrin.h>`(AVX2+FMA)만 사용합니다.
- **Zero-Malloc 추론**: `nr_ssb_ce_init_builtin()`으로 컴파일 타임 내장 가중치를 사용하고, 호출자가 스택 또는 스레드 로컬에 `nr_ssb_ce_workspace_t`를 할당하면 추론 경로(`nr_ssb_ce_estimate_oai_c16`, `nr_ssb_ce_estimate_f32`)에서 `malloc`/`free`가 전혀 발생하지 않습니다.
- **OAI `c16_t` 네이티브 호환**: `nr_c16_t`는 OAI의 `c16_t` (`{ int16_t r, i; }`)와 메모리 레이아웃이 100% 동일하며, `N_FFT` 모듈러 래핑(`ssb_first_sc + k mod N_FFT`)을 내장합니다.

| 모델 키 (`export_oai_c_weights.py`) | C Enum (`nr_ssb_ce_model_t`) | Params | Total MFLOPs / SSB | Test NMSE (576 RE) | Front-end |
|---|---|---:|---:|---:|---|
| `sp_sepmixer_v2_l1` | `NR_SSB_CE_SP_SEPMIXER_V2_L1` | 22,452 | 1.5909 | -11.61 dB | Stage A Blind SP (60-IFFT / 240-FFT) |
| `sp_sepmixer_v2_l2` | `NR_SSB_CE_SP_SEPMIXER_V2_L2` | 29,060 | 2.0485 | -12.11 dB | Stage A Blind SP (60-IFFT / 240-FFT) |
| `mlp_mixer_l1_s48` | `NR_SSB_CE_MLP_MIXER_L1` | 49,096 | 5.0170 | -12.51 dB | 144-RE Comb-4 LS + 1D Linear Interp |

---

## 2. Linux 빌드 및 검증 명령어

### C 라이브러리 및 단위/벤치마크 테스트 (AVX2 + Scalar)
```bash
make -C deploy/oai_c test
```
생성 산출물 (`deploy/oai_c/build/`):
- `libnr_ssb_ce_oai_avx2.a`, `libnr_ssb_ce_oai_avx2.so`, `test_c_equivalence_avx2`
- `libnr_ssb_ce_oai_scalar.a`, `libnr_ssb_ce_oai_scalar.so`, `test_c_equivalence_scalar`

### CMake 빌드
```bash
cmake -S deploy/oai_c -B deploy/oai_c/build_cmake -DNR_SSB_CE_ENABLE_AVX2=ON
cmake --build deploy/oai_c/build_cmake -j
ctest --test-dir deploy/oai_c/build_cmake --output-on-failure
```

### PyTorch vs C 정합성 E2E 검증
```bash
python3 scripts/verify_oai_c_port.py --require-compiler --n-samples 50
pytest tests/test_oai_c_port.py -v
```

---

## 3. OAI 드롭인(Drop-in) 통합 가이드

### 3.1 `openair1/PHY/CMakeLists.txt` 수정
`deploy/oai_c` 디렉토리를 OAI 소스 트리(예: `openair1/PHY/NR_UE_ESTIMATION/nr_ssb_ce_oai`)로 복사한 뒤 `openair1/PHY/CMakeLists.txt`에 추가합니다:

```cmake
# OAI 상위 CMakeLists.txt에서 add_subdirectory로 포함 시 테스트는 자동 비활성화됨
add_subdirectory(NR_UE_ESTIMATION/nr_ssb_ce_oai)

# NR UE PHY 타겟(예: PHY_UE / nr-uesoftmodem)에 링크
target_link_libraries(PHY_UE PRIVATE nr_ssb_ce_oai)
```

### 3.2 `openair1/PHY/NR_UE_ESTIMATION/nr_pbch_channel_estimation.c` 통합 예시

#### (1) 헤더 포함 및 컨텍스트 초기화
프로그램 초기화 시점(또는 정적 1회 초기화)에서 내장 가중치 또는 외부 `.bin` 파일을 로드합니다.

```c
#include "nr_ssb_ce_oai.h"

static nr_ssb_ce_ctx_t g_ssb_ce_ctx;
static int g_ssb_ce_initialized = 0;

void init_oai_ssb_ce(void) {
    if (!g_ssb_ce_initialized) {
        /* Zero-malloc 내장 가중치 초기화 (또는 nr_ssb_ce_load_bin(&g_ssb_ce_ctx, path)) */
        int rc = nr_ssb_ce_init_builtin(&g_ssb_ce_ctx, NR_SSB_CE_SP_SEPMIXER_V2_L2);
        if (rc == NR_SSB_CE_OK) {
            g_ssb_ce_initialized = 1;
        }
    }
}
```

#### (2) 다중 수신 안테나(`nb_antennas_rx`) 채널 추정 루프
OAI `nr_pbch_channel_estimation()` 내부에서 `l = 1, 2, 3` 심볼의 주파수 영역 버퍼(`rxdataF`)를 전달합니다.

```c
/* Thread-safe: 각 워커 스레드 스택 또는 UE 컨텍스트 내부에 workspace 할당 */
nr_ssb_ce_workspace_t ws;

/* i_bar_ssb 계산: Lmax == 4일 때 i_ssb + 4 * n_hf, 그 외 i_ssb */
const uint8_t i_bar_ssb = (uint8_t)(i_ssb + ((Lmax == 4) ? (4 * n_hf) : 0));

for (int aarx = 0; aarx < frame_parms->nb_antennas_rx; ++aarx) {
    /* rxdataF[aarx]에서 PBCH 심볼 l=1, 2, 3 시작 포인터 구성 */
    const nr_c16_t *rxdataF_pbch_syms[NR_SSB_PBCH_SYMS] = {
        (const nr_c16_t *)&rxdataF[aarx][symbol_offset_l1],
        (const nr_c16_t *)&rxdataF[aarx][symbol_offset_l2],
        (const nr_c16_t *)&rxdataF[aarx][symbol_offset_l3]
    };

    /* 출력 버퍼:
     * - h_est_576_out    : 576개 PBCH+DMRS RE (필요 시 NULL 전달 가능)
     * - h_est_3x240_out  : [3 * 240] 그리드 (중앙 SSS gap l=2, k=48..191 은 자동 0 채움)
     */
    nr_c16_t h_est_3x240[NR_SSB_PBCH_SYMS * NR_SSB_SC];

    int rc = nr_ssb_ce_estimate_oai_c16(
        &g_ssb_ce_ctx,
        rxdataF_pbch_syms,
        ssb_first_sc,
        frame_parms->ofdm_symbol_size, /* N_FFT (모듈러 래핑 자동 처리; 0 전달 시 선형) */
        (uint16_t)frame_parms->Nid_cell,
        i_bar_ssb,
        1.0f,                          /* out_scale: 입력 c16 스케일 그대로 유지 */
        NULL,                          /* h_est_576_out (선택) */
        h_est_3x240,                   /* h_est_ssb_3x240_out (선택) */
        &ws);
    if (rc != NR_SSB_CE_OK) {
        /* fallback or error handling */
    }

    /* h_est_3x240[0..239]   -> l=1 채널 추정치 (dl_ch_estimates[aarx])
     * h_est_3x240[240..479] -> l=2 채널 추정치 (k=48..191 은 0)
     * h_est_3x240[480..719] -> l=3 채널 추정치
     */
}
```

---

## 4. 스레드 안전성 및 실시간성 (Thread-Safety & Real-Time Guarantees)

1. **Read-Only 공유 컨텍스트 (`const nr_ssb_ce_ctx_t *ctx`)**:
   초기화(`nr_ssb_ce_init_builtin` 또는 `nr_ssb_ce_load_bin`) 이후 `ctx`는 불변(read-only)이므로 다수의 RX 스레드에서 락(lock) 없이 동시에 공유할 수 있습니다.
2. **스레드별 Workspace (`nr_ssb_ce_workspace_t`)**:
   모든 중간 버퍼(약 135 KB, 32바이트 정렬)가 `nr_ssb_ce_workspace_t` 구조체 내부에 정적으로 포함되어 있습니다. 스레드당 1개 또는 함수 스택(또는 스레드 로컬 `_Thread_local` / UE struct)에 배치하면 동적 메모리 할당(`malloc`/`free`) 및 힙 경합이 전혀 발생하지 않습니다.
3. **종료 시 정리**:
   `nr_ssb_ce_init_builtin()`을 사용한 경우 `nr_ssb_ce_free()`는 no-op이며, `nr_ssb_ce_load_bin()`을 사용한 경우 프로세스 종료 시 `nr_ssb_ce_free(&g_ssb_ce_ctx)`를 호출하여 가중치 버퍼를 해제합니다.
