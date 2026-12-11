#include "nr_ssb_ce_oai.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define NR_TEST_TWO_PI 6.28318530717958647692
#define NR_TEST_INV_SQRT2 0.70710678118654752440f

static nr_ssb_ce_workspace_t g_ws;

static int g_failures = 0;

#define CHECK_TRUE(cond, msg)                                                 \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
            ++g_failures;                                                     \
            return 1;                                                         \
        }                                                                     \
    } while (0)

static float deterministic_uniform(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return ((float)(x & 0x00FFFFFFU) / 8388608.0f) - 1.0f;
}

static void fill_synthetic_rx_f32(nr_cf32_t *rx_3x240, uint32_t seed) {
    uint32_t st = seed;
    for (int s = 0; s < NR_SSB_PBCH_SYMS; ++s) {
        for (int k = 0; k < NR_SSB_SC; ++k) {
            float re = 0.8f * deterministic_uniform(&st);
            float im = 0.8f * deterministic_uniform(&st);
            rx_3x240[s * NR_SSB_SC + k].r = re;
            rx_3x240[s * NR_SSB_SC + k].i = im;
        }
    }
}

static int test_dmrs_gold(void) {
    static const uint16_t pcis[] = {0U, 1U, 2U, 3U, 503U, 1007U};
    static const uint8_t ibars[] = {0U, 7U};

    nr_cf32_t dmrs_conj[NR_SSB_DMRS_RE];
    uint8_t k_p[NR_SSB_DMRS_RE];
    uint8_t l_p[NR_SSB_DMRS_RE];

    for (size_t ip = 0; ip < sizeof(pcis) / sizeof(pcis[0]); ++ip) {
        uint16_t pci = pcis[ip];
        uint8_t v = (uint8_t)(pci % 4U);
        for (size_t ii = 0; ii < sizeof(ibars) / sizeof(ibars[0]); ++ii) {
            uint8_t ibar = ibars[ii];
            int rc = nr_ssb_gen_pbch_dmrs(pci, ibar, dmrs_conj, k_p, l_p);
            CHECK_TRUE(rc == NR_SSB_CE_OK, "nr_ssb_gen_pbch_dmrs failed");

            int c_l1 = 0;
            int c_l2_lo = 0;
            int c_l2_hi = 0;
            int c_l3 = 0;

            for (int idx = 0; idx < NR_SSB_DMRS_RE; ++idx) {
                uint8_t k = k_p[idx];
                uint8_t l = l_p[idx];
                CHECK_TRUE((k % 4U) == v, "DM-RS k mod 4 != pci % 4");

                if (l == 1U) {
                    ++c_l1;
                } else if (l == 2U && k < NR_SSB_L2_LO_END) {
                    ++c_l2_lo;
                } else if (l == 2U && k >= NR_SSB_L2_HI_START) {
                    ++c_l2_hi;
                } else if (l == 3U) {
                    ++c_l3;
                } else {
                    CHECK_TRUE(0, "Invalid (k, l) in PBCH DM-RS");
                }

                float mag2 = dmrs_conj[idx].r * dmrs_conj[idx].r +
                             dmrs_conj[idx].i * dmrs_conj[idx].i;
                CHECK_TRUE(fabsf(mag2 - 1.0f) < 1e-5f, "DM-RS magnitude != 1");
            }

            CHECK_TRUE(c_l1 == 60, "Expected 60 DM-RS REs on l=1");
            CHECK_TRUE(c_l2_lo == 12, "Expected 12 DM-RS REs on l=2 lo");
            CHECK_TRUE(c_l2_hi == 12, "Expected 12 DM-RS REs on l=2 hi");
            CHECK_TRUE(c_l3 == 60, "Expected 60 DM-RS REs on l=3");
        }
    }

    /* Known reference values for pci=0, i_bar_ssb=0 */
    CHECK_TRUE(nr_ssb_gen_pbch_dmrs(0U, 0U, dmrs_conj, k_p, l_p) == NR_SSB_CE_OK, "gen pci=0");
    CHECK_TRUE(fabsf(dmrs_conj[0].r - NR_TEST_INV_SQRT2) < 1e-6f, "ref pci=0 idx 0 r");
    CHECK_TRUE(fabsf(dmrs_conj[0].i + NR_TEST_INV_SQRT2) < 1e-6f, "ref pci=0 idx 0 i");
    CHECK_TRUE(fabsf(dmrs_conj[2].r + NR_TEST_INV_SQRT2) < 1e-6f, "ref pci=0 idx 2 r");
    CHECK_TRUE(fabsf(dmrs_conj[2].i - NR_TEST_INV_SQRT2) < 1e-6f, "ref pci=0 idx 2 i");

    /* Known reference values for pci=1007, i_bar_ssb=7 */
    CHECK_TRUE(nr_ssb_gen_pbch_dmrs(1007U, 7U, dmrs_conj, k_p, l_p) == NR_SSB_CE_OK, "gen pci=1007");
    CHECK_TRUE(fabsf(dmrs_conj[0].r - NR_TEST_INV_SQRT2) < 1e-6f, "ref pci=1007 idx 0 r");
    CHECK_TRUE(fabsf(dmrs_conj[0].i + NR_TEST_INV_SQRT2) < 1e-6f, "ref pci=1007 idx 0 i");
    CHECK_TRUE(fabsf(dmrs_conj[1].r - NR_TEST_INV_SQRT2) < 1e-6f, "ref pci=1007 idx 1 r");
    CHECK_TRUE(fabsf(dmrs_conj[1].i - NR_TEST_INV_SQRT2) < 1e-6f, "ref pci=1007 idx 1 i");

    printf("[PASS] test_dmrs_gold\n");
    return 0;
}

static void ref_dft_c32(const nr_cf32_t *in, nr_cf32_t *out, int n, int inverse) {
    const double sign = inverse ? 1.0 : -1.0;
    const double scale = inverse ? (1.0 / (double)n) : 1.0;
    for (int k = 0; k < n; ++k) {
        double sr = 0.0;
        double si = 0.0;
        for (int j = 0; j < n; ++j) {
            double ang = sign * NR_TEST_TWO_PI * (double)(k * j) / (double)n;
            double c = cos(ang);
            double s = sin(ang);
            double xr = (double)in[j].r;
            double xi = (double)in[j].i;
            sr += xr * c - xi * s;
            si += xr * s + xi * c;
        }
        out[k].r = (float)(sr * scale);
        out[k].i = (float)(si * scale);
    }
}

static int test_fft_60_240(void) {
    uint32_t st = 0x13572468U;

    nr_cf32_t in60[60], out60[60], ref60[60], inplace60[60];
    for (int i = 0; i < 60; ++i) {
        in60[i].r = deterministic_uniform(&st);
        in60[i].i = deterministic_uniform(&st);
        inplace60[i] = in60[i];
    }
    ref_dft_c32(in60, ref60, 60, 1);
    nr_ssb_ifft60_c32(in60, out60);
    nr_ssb_ifft60_c32(inplace60, inplace60);

    float max_err_60 = 0.0f;
    for (int i = 0; i < 60; ++i) {
        float er = fabsf(out60[i].r - ref60[i].r);
        float ei = fabsf(out60[i].i - ref60[i].i);
        if (er > max_err_60) max_err_60 = er;
        if (ei > max_err_60) max_err_60 = ei;
        CHECK_TRUE(out60[i].r == inplace60[i].r && out60[i].i == inplace60[i].i,
                   "ifft60 in-place mismatch");
    }
    CHECK_TRUE(max_err_60 < 1e-5f, "ifft60 max_err >= 1e-5");

    nr_cf32_t in240[240], out240[240], ref240[240], inplace240[240];
    for (int i = 0; i < 240; ++i) {
        in240[i].r = deterministic_uniform(&st);
        in240[i].i = deterministic_uniform(&st);
        inplace240[i] = in240[i];
    }
    ref_dft_c32(in240, ref240, 240, 0);
    nr_ssb_fft240_c32(in240, out240);
    nr_ssb_fft240_c32(inplace240, inplace240);

    float max_err_240 = 0.0f;
    for (int i = 0; i < 240; ++i) {
        float er = fabsf(out240[i].r - ref240[i].r);
        float ei = fabsf(out240[i].i - ref240[i].i);
        if (er > max_err_240) max_err_240 = er;
        if (ei > max_err_240) max_err_240 = ei;
        CHECK_TRUE(out240[i].r == inplace240[i].r && out240[i].i == inplace240[i].i,
                   "fft240 in-place mismatch");
    }
    CHECK_TRUE(max_err_240 < 1e-5f, "fft240 max_err >= 1e-5");

    printf("[PASS] test_fft_60_240 (max_err_60=%.2e, max_err_240=%.2e)\n",
           (double)max_err_60, (double)max_err_240);
    return 0;
}

static int load_bin_with_fallback(nr_ssb_ce_ctx_t *ctx, const char *rel_path) {
    int rc = nr_ssb_ce_load_bin(ctx, rel_path);
    if (rc == NR_SSB_CE_OK) {
        return rc;
    }
    char alt[256];
    snprintf(alt, sizeof(alt), "deploy/oai_c/%s", rel_path);
    return nr_ssb_ce_load_bin(ctx, alt);
}

static int test_builtin_vs_bin_parity(void) {
    struct {
        nr_ssb_ce_model_t model;
        const char       *name;
        const char       *bin_path;
    } cases[3] = {
        {NR_SSB_CE_SP_SEPMIXER_V2_L1, "sp_sepmixer_v2_l1", "weights/sp_sepmixer_v2_l1_weights.bin"},
        {NR_SSB_CE_SP_SEPMIXER_V2_L2, "sp_sepmixer_v2_l2", "weights/sp_sepmixer_v2_l2_weights.bin"},
        {NR_SSB_CE_MLP_MIXER_L1,      "mlp_mixer_l1_s48",  "weights/mlp_mixer_l1_s48_weights.bin"},
    };

    nr_cf32_t rx[NR_SSB_PBCH_SYMS * NR_SSB_SC];
    fill_synthetic_rx_f32(rx, 42U);

    for (int m = 0; m < 3; ++m) {
        nr_ssb_ce_ctx_t ctx_builtin;
        nr_ssb_ce_ctx_t ctx_bin;
        nr_cf32_t out_builtin[NR_SSB_PBCH_RE];
        nr_cf32_t out_bin[NR_SSB_PBCH_RE];

        CHECK_TRUE(nr_ssb_ce_init_builtin(&ctx_builtin, cases[m].model) == NR_SSB_CE_OK,
                   "init_builtin failed");
        CHECK_TRUE(load_bin_with_fallback(&ctx_bin, cases[m].bin_path) == NR_SSB_CE_OK,
                   "load_bin failed");

        CHECK_TRUE(nr_ssb_ce_estimate_f32(&ctx_builtin, rx, 123U, 3U, out_builtin, &g_ws) == NR_SSB_CE_OK,
                   "estimate_f32 builtin failed");
        CHECK_TRUE(nr_ssb_ce_estimate_f32(&ctx_bin, rx, 123U, 3U, out_bin, &g_ws) == NR_SSB_CE_OK,
                   "estimate_f32 bin failed");

        float max_diff = 0.0f;
        double sum_sq = 0.0;
        for (int i = 0; i < NR_SSB_PBCH_RE; ++i) {
            CHECK_TRUE(isfinite(out_builtin[i].r) && isfinite(out_builtin[i].i),
                       "non-finite output");
            float dr = fabsf(out_builtin[i].r - out_bin[i].r);
            float di = fabsf(out_builtin[i].i - out_bin[i].i);
            if (dr > max_diff) max_diff = dr;
            if (di > max_diff) max_diff = di;
            sum_sq += (double)out_builtin[i].r * out_builtin[i].r +
                      (double)out_builtin[i].i * out_builtin[i].i;
        }
        CHECK_TRUE(sum_sq > 0.0, "all-zero output");
        CHECK_TRUE(max_diff == 0.0f, "builtin vs bin max_abs_diff != 0.0f");

        nr_ssb_ce_free(&ctx_bin);
        nr_ssb_ce_free(&ctx_builtin);
    }

    printf("[PASS] test_builtin_vs_bin_parity (all 3 models max_diff=0.0)\n");
    return 0;
}

static int test_oai_c16_wrapper(void) {
    nr_ssb_ce_ctx_t ctx;
    CHECK_TRUE(nr_ssb_ce_init_builtin(&ctx, NR_SSB_CE_SP_SEPMIXER_V2_L2) == NR_SSB_CE_OK,
               "init_builtin failed");

    nr_c16_t lin_syms[NR_SSB_PBCH_SYMS][NR_SSB_SC];
    nr_c16_t fft_syms[NR_SSB_PBCH_SYMS][1024];
    memset(fft_syms, 0, sizeof(fft_syms));

    uint32_t st = 2026U;
    const int ssb_first_sc = 900;
    const int n_fft = 1024;
    for (int s = 0; s < NR_SSB_PBCH_SYMS; ++s) {
        for (int k = 0; k < NR_SSB_SC; ++k) {
            int16_t r = (int16_t)(deterministic_uniform(&st) * 512.0f);
            int16_t im = (int16_t)(deterministic_uniform(&st) * 512.0f);
            lin_syms[s][k].r = r;
            lin_syms[s][k].i = im;
            fft_syms[s][(ssb_first_sc + k) % n_fft].r = r;
            fft_syms[s][(ssb_first_sc + k) % n_fft].i = im;
        }
    }

    const nr_c16_t *lin_ptrs[NR_SSB_PBCH_SYMS] = {lin_syms[0], lin_syms[1], lin_syms[2]};
    const nr_c16_t *fft_ptrs[NR_SSB_PBCH_SYMS] = {fft_syms[0], fft_syms[1], fft_syms[2]};

    nr_c16_t h576_lin[NR_SSB_PBCH_RE];
    nr_c16_t h3x240_lin[NR_SSB_PBCH_SYMS * NR_SSB_SC];
    nr_c16_t h576_fft[NR_SSB_PBCH_RE];
    nr_c16_t h3x240_fft[NR_SSB_PBCH_SYMS * NR_SSB_SC];

    CHECK_TRUE(nr_ssb_ce_estimate_oai_c16(&ctx, lin_ptrs, 0, 0, 42U, 1U, 1.0f,
                                          h576_lin, h3x240_lin, &g_ws) == NR_SSB_CE_OK,
               "c16 n_fft=0 failed");
    CHECK_TRUE(nr_ssb_ce_estimate_oai_c16(&ctx, fft_ptrs, ssb_first_sc, n_fft, 42U, 1U, 1.0f,
                                          h576_fft, h3x240_fft, &g_ws) == NR_SSB_CE_OK,
               "c16 n_fft=1024 wrap failed");

    for (int i = 0; i < NR_SSB_PBCH_RE; ++i) {
        CHECK_TRUE(h576_lin[i].r == h576_fft[i].r && h576_lin[i].i == h576_fft[i].i,
                   "wrap-around h576 mismatch");
    }
    for (int i = 0; i < NR_SSB_PBCH_SYMS * NR_SSB_SC; ++i) {
        CHECK_TRUE(h3x240_lin[i].r == h3x240_fft[i].r && h3x240_lin[i].i == h3x240_fft[i].i,
                   "wrap-around h3x240 mismatch");
    }

    /* Check central SSS gap on l=2 (s=1, k=48..191) is exact zero */
    for (int k = NR_SSB_L2_LO_END; k < NR_SSB_L2_HI_START; ++k) {
        nr_c16_t v = h3x240_fft[1 * NR_SSB_SC + k];
        CHECK_TRUE(v.r == 0 && v.i == 0, "SSS gap not zeroed");
    }

    /* Check 576 active REs match h576_fft */
    for (int k = 0; k < NR_SSB_SC; ++k) {
        CHECK_TRUE(h3x240_fft[0 * NR_SSB_SC + k].r == h576_fft[k].r &&
                   h3x240_fft[0 * NR_SSB_SC + k].i == h576_fft[k].i,
                   "l=1 scatter mismatch");
        CHECK_TRUE(h3x240_fft[2 * NR_SSB_SC + k].r == h576_fft[336 + k].r &&
                   h3x240_fft[2 * NR_SSB_SC + k].i == h576_fft[336 + k].i,
                   "l=3 scatter mismatch");
    }
    for (int k = 0; k < 48; ++k) {
        CHECK_TRUE(h3x240_fft[1 * NR_SSB_SC + k].r == h576_fft[240 + k].r &&
                   h3x240_fft[1 * NR_SSB_SC + k].i == h576_fft[240 + k].i,
                   "l=2 lo scatter mismatch");
        CHECK_TRUE(h3x240_fft[1 * NR_SSB_SC + 192 + k].r == h576_fft[288 + k].r &&
                   h3x240_fft[1 * NR_SSB_SC + 192 + k].i == h576_fft[288 + k].i,
                   "l=2 hi scatter mismatch");
    }

    nr_ssb_ce_free(&ctx);
    printf("[PASS] test_oai_c16_wrapper\n");
    return 0;
}

static int benchmark_models(void) {
    struct {
        nr_ssb_ce_model_t model;
        const char       *name;
    } models[3] = {
        {NR_SSB_CE_SP_SEPMIXER_V2_L1, "sp_sepmixer_v2_l1"},
        {NR_SSB_CE_SP_SEPMIXER_V2_L2, "sp_sepmixer_v2_l2"},
        {NR_SSB_CE_MLP_MIXER_L1,      "mlp_mixer_l1_s48"},
    };

    nr_cf32_t rx[NR_SSB_PBCH_SYMS * NR_SSB_SC];
    nr_cf32_t out[NR_SSB_PBCH_RE];
    fill_synthetic_rx_f32(rx, 999U);

    const int warmup = 200;
    const int iters = 2000;
    const int avx2 = nr_ssb_ce_has_avx2();

    printf("[BENCH] AVX2=%d (warmup=%d, iters=%d)\n", avx2, warmup, iters);
    for (int m = 0; m < 3; ++m) {
        nr_ssb_ce_ctx_t ctx;
        CHECK_TRUE(nr_ssb_ce_init_builtin(&ctx, models[m].model) == NR_SSB_CE_OK,
                   "bench init failed");

        for (int i = 0; i < warmup; ++i) {
            nr_ssb_ce_estimate_f32(&ctx, rx, 0U, 0U, out, &g_ws);
        }

        clock_t t0 = clock();
        for (int i = 0; i < iters; ++i) {
            nr_ssb_ce_estimate_f32(&ctx, rx, (uint16_t)(i % 1008), (uint8_t)(i & 7), out, &g_ws);
        }
        clock_t t1 = clock();

        double elapsed_us = ((double)(t1 - t0) / (double)CLOCKS_PER_SEC) * 1e6;
        double us_per_ssb = elapsed_us / (double)iters;
        printf("  %-20s AVX2=%d  %.2f us/SSB\n", models[m].name, avx2, us_per_ssb);

        nr_ssb_ce_free(&ctx);
    }

    return 0;
}

int main(void) {
    if (test_dmrs_gold() != 0) return 1;
    if (test_fft_60_240() != 0) return 1;
    if (test_builtin_vs_bin_parity() != 0) return 1;
    if (test_oai_c16_wrapper() != 0) return 1;
    if (benchmark_models() != 0) return 1;

    if (g_failures != 0) {
        fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return 1;
    }
    printf("ALL C EQUIVALENCE TESTS PASSED (AVX2=%d)\n", nr_ssb_ce_has_avx2());
    return 0;
}
