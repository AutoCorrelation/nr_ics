# Walkthrough: Pure C (AVX2 SIMD) OAI Port & Weight Exporter (`SP-SepMixer v2-L1/L2` & `MLP-Mixer`)

## 1. Summary of Changes

Ported **SP-SepMixer v2-L1** (`d=48, L=1`), **SP-SepMixer v2-L2** (`d=40, L=2`), and **MLP-Mixer** (`mlp_mixer_l1_s48`, `d=64, L=1`) from PyTorch checkpoints to a **zero-dependency, zero-malloc (in hot path), strict ISO C99 + AVX2/FMA** library ready for drop-in insertion into Linux OpenAirInterface (OAI), and verified end-to-end on the target Linux x86_64 OAI host (`i2coinslab`).

### Created Files
- **Public Headers (`deploy/oai_c/include/`)**
  - [nr_ssb_ce_types.h](file:///C:/workspace/nr_ics/deploy/oai_c/include/nr_ssb_ce_types.h) — 3GPP SSB geometry constants, OAI-identical `nr_c16_t` (`{int16_t r; int16_t i;}`), `nr_cf32_t`, fixed-size 32-byte aligned `nr_ssb_ce_workspace_t` (`~135 KB`, zero dynamic allocation).
  - [nr_ssb_ce_weights.h](file:///C:/workspace/nr_ics/deploy/oai_c/include/nr_ssb_ce_weights.h) — AVX2-friendly weight descriptors (`dwconv_tf_w` in `[5][3][d]` and `dwconv_dil_w` in `[5][d]` channel-last layout) and portable `.bin` header/CRC32 schema.
  - [nr_ssb_ce_oai.h](file:///C:/workspace/nr_ics/deploy/oai_c/include/nr_ssb_ce_oai.h) — OAI `c16_t` (`nr_ssb_ce_estimate_oai_c16`) and `float32` (`nr_ssb_ce_estimate_f32`) E2E APIs, built-in `.h` / runtime `.bin` loaders, and unit-testable primitives.
- **Core C99 + AVX2/FMA Sources (`deploy/oai_c/src/`)**
  - [nr_ssb_avx2_kernels.h](file:///C:/workspace/nr_ics/deploy/oai_c/src/nr_ssb_avx2_kernels.h) — Dual `#if defined(__AVX2__) && defined(__FMA__)` and C99 scalar fallback kernels: zero-transpose token-axis GEMM (`5×8` for `d=40`, `6×8` for `d=48`, `8×8` for `d=64`), channel-axis linear/LayerNorm/SE/FiLM, exact `erff` GELU, and sigmoid.
  - [nr_ssb_ce_common.c](file:///C:/workspace/nr_ics/deploy/oai_c/src/nr_ssb_ce_common.c) — 3GPP TS 38.211 PBCH DM-RS Gold sequence & `(k, l)` indices, pure-C mixed-radix 60-pt IFFT (`4×3×5`) & 240-pt FFT (`16×3×5`) with zero FFTW dependency, and IEEE 802.3 CRC32.
  - [nr_ssb_sp_frontend.c](file:///C:/workspace/nr_ics/deploy/oai_c/src/nr_ssb_sp_frontend.c) — Stage A (`sp_frontend`) blind phase-slope alignment + 25-tap balanced DFT + 5-ch `x_sp` / 4D `z_sp` + Z-score, MLP-Mixer LS + 1D frequency linear interpolation, and phase/scale restoration.
  - [nr_ssb_sp_sepmixer_v2.c](file:///C:/workspace/nr_ics/deploy/oai_c/src/nr_ssb_sp_sepmixer_v2.c) — AVX2/Scalar `SP-SepMixer v2-L1` & `v2-L2` inference (Bridge-Gap 2D depthwise convs + Low-rank Global Token Mixer + SE + Blind SP-FiLM + Channel MLP + real shrinkage gate `g_576`).
  - [nr_ssb_mlp_mixer.c](file:///C:/workspace/nr_ics/deploy/oai_c/src/nr_ssb_mlp_mixer.c) — AVX2/Scalar `MLP-Mixer (L=1, C=64)` inference.
  - [nr_ssb_ce_oai_api.c](file:///C:/workspace/nr_ics/deploy/oai_c/src/nr_ssb_ce_oai_api.c) — Built-in weight registration, CRC32-verified `.bin` loader, OAI `c16_t` modular FFT-wrap extractor + `NaN`/overflow-safe `int16_t` saturation output.
- **Weight Exporter & Generated Artifacts**
  - [export_oai_c_weights.py](file:///C:/workspace/nr_ics/scripts/export_oai_c_weights.py)
  - `deploy/oai_c/weights/`: `sp_sepmixer_v2_l1_weights.{h,bin}` (22,460 floats), `sp_sepmixer_v2_l2_weights.{h,bin}` (29,068 floats), `mlp_mixer_l1_s48_weights.{h,bin}` (49,096 floats).
- **Build System, OAI Guide & Verification Suite**
  - [Makefile](file:///C:/workspace/nr_ics/deploy/oai_c/Makefile), [CMakeLists.txt](file:///C:/workspace/nr_ics/deploy/oai_c/CMakeLists.txt), [README_OAI_INTEGRATION.md](file:///C:/workspace/nr_ics/deploy/oai_c/README_OAI_INTEGRATION.md)
  - [test_c_equivalence.c](file:///C:/workspace/nr_ics/deploy/oai_c/tests/test_c_equivalence.c), [test_pytorch_ref.c](file:///C:/workspace/nr_ics/deploy/oai_c/tests/test_pytorch_ref.c), `deploy/oai_c/tests/pytorch_ref_vectors.bin` (`N=50` test-split samples from `dataset_3gpp_3p5g.h5`)
  - [verify_oai_c_port.py](file:///C:/workspace/nr_ics/scripts/verify_oai_c_port.py), [test_oai_c_port.py](file:///C:/workspace/nr_ics/tests/test_oai_c_port.py)
- **Target Linux OAI Placement**
  - Deployed & verified in `i2coinslab:/home/i2coinslab/workspace/oai5g/openair1/PHY/NR_UE_ESTIMATION/nr_ssb_ce_oai/` (zero tracked OAI files modified).

---

## 2. Orca Orchestration Execution Summary (`run_6a6614604056`)

| Task | Model | Host / Workspace | Outcome | Key Evidence |
| :--- | :--- | :--- | :--- | :--- |
| **W1** (`ctx_af2c103229e8`) | `Hydrogen(Medium)` | Local (`nr_ics`) | Succeeded | Exported 3 models `.h`/`.bin` (`22460`, `29068`, `49096` floats), CRC32 & bit-exact round-trip PASS |
| **W2** (`ctx_9079270d8ca8`) | `Hydrogen(Medium)` | Local (`nr_ics`) | Succeeded | Pure C 3GPP DM-RS, mixed-radix 60/240 FFT, Stage A & LS+1D interp implemented |
| **W3** (`ctx_5e0e0b290d87`) | `Hydrogen(Medium)` | Local (`nr_ics`) | Succeeded | AVX2+FMA/Scalar kernels, SP-SepMixer v2, MLP-Mixer, OAI `c16_t`/`f32` APIs implemented |
| **W4** (`ctx_a5bbcec68fcd`) | `Hydrogen(Medium)` | Local (`nr_ics`) | Succeeded | `Makefile`, `CMakeLists.txt`, OAI guide, `test_c_equivalence.c`, `verify_oai_c_port.py`, `test_oai_c_port.py` |
| **W5** (`ctx_3ad0dd7ba8a8`) | `Neon(Medium)` | Local (`nr_ics`) | Succeeded | Caught & fixed 5 C99/pedantic/safety issues (`_POSIX_C_SOURCE`, NaN clamp before `lrintf`, explicit NULL initializers, `1e-6` std clamp, shrink-gate guards) |
| **W6** (`ctx_25e983c76b7e`) | `Hydrogen(Medium)` | `i2coinslab` (`oai5g`) | Succeeded | Zero-warning GCC 13.3.0 AVX2+FMA / Scalar / CMake build, all C unit tests & N=50 PyTorch parity PASS |

---

## 3. Linux x86_64 Verification & Latency Results (`i2coinslab`)

- **Toolchain & CPU**: `gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0`, CPU flags: `avx2, fma`
- **Compiler Flags**: `-std=c99 -O3 -Wall -Wextra -Werror -Wpedantic` (**0 warnings, 0 errors** on both AVX2+FMA and Scalar builds; standalone CMake build also passed)
- **C Unit Tests (`make test`)**:
  - `test_dmrs_gold`: **PASS**
  - `test_fft_60_240`: **PASS** (`max_err_60 = 0.00e+00`, `max_err_240 = 0.00e+00`)
  - `test_builtin_vs_bin_parity`: **PASS** (`max_diff = 0.00e+00` across all 3 models)
  - `test_oai_c16_wrapper`: **PASS** (including `n_fft = 1024` wrap-around & zeroed SSS gap)
- **OAI Source Compatibility**: Confirmed `common/platform_types.h:29-32` (`typedef struct complex16 { int16_t r; int16_t i; } c16_t;`) matches `nr_c16_t` identically and aligns with `nr_pbch_channel_estimation` (`openair1/PHY/NR_UE_ESTIMATION/nr_dl_channel_estimation.c:529-539`, `nr_estimation.h:61-67`).

### PyTorch vs Pure C Parity (`N = 50` real test samples) & Single-Core Latency

| Model | AVX2 `max \|H_c - H_py\|` | Scalar `max \|H_c - H_py\|` | `NMSE_py` [dB] | `NMSE_c` (AVX2) [dB] | `\|ΔNMSE_mean\|` [dB] | AVX2+FMA Latency | Scalar Latency | AVX2 Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SP-SepMixer v2-L1 (`d=48, L=1`)** | `2.573e-06` | `2.607e-06` | `-10.8898` | `-10.8898` | `2.111e-07` | **106.20 µs/SSB** | 211.15 µs/SSB | **1.99×** |
| **SP-SepMixer v2-L2 (`d=40, L=2`)** | `2.563e-06` | `3.128e-06` | `-11.3078` | `-11.3078` | `6.939e-07` | **153.90 µs/SSB** | 269.03 µs/SSB | **1.75×** |
| **MLP-Mixer (`L=1, C=64`)** | `3.761e-06` | `3.482e-06` | `-11.6518` | `-11.6518` | `4.422e-07` | **209.56 µs/SSB** | 523.79 µs/SSB | **2.50×** |

> On real x86_64 AVX2 CPU execution, **SP-SepMixer v2-L1 (`106.20 µs/SSB`)** runs **1.97× faster** and **SP-SepMixer v2-L2 (`153.90 µs/SSB`)** runs **1.36× faster** than **MLP-Mixer (`209.56 µs/SSB`)**, while matching PyTorch outputs to `< 3.8e-6` (`< 7e-7 dB` NMSE difference).

### Local Windows Verification
- `.\.venv\Scripts\python.exe scripts/export_oai_c_weights.py --verify`: **PASS**
- `.\.venv\Scripts\pytest.exe tests/test_oai_c_port.py -v`: **2 passed, 1 skipped** (native compile test skipped on Windows due to no local `gcc`/`clang`, fully executed via W6 on Linux `i2coinslab`).
- `git status`: Confirmed `NRdump/` and `archive/` untouched.
