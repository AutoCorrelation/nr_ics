/*
 * test_nr_ssb_delay_ce.c
 *
 * Standalone Linux verification & latency benchmark suite for U1WienerDC-OAI-Lite:
 *   1. Validates both .bin weight loading AND compile-time .h static header init
 *   2. Verifies numerical parity vs PyTorch golden vectors (max_abs_err < 5e-4, rel < -70 dB)
 *   3. Verifies exact RMS scale-equivariance (4096x) and U(1) global phase equivariance (1.2345 rad)
 *   4. Verifies OAI c16_t 3-symbol wrapper with FFT wrap-around (first_sc_fft = 392 @ N_FFT=512)
 *   5. Benchmarks single-thread Linux CPU inference latency (us / SSB)
 */

#define _POSIX_C_SOURCE 200809L

#include "nr_ssb_delay_ce.h"
#include "oai_nr_pbch_delay_ce_hook.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef USE_STATIC_DCE_HEADER
#include "u1_wiener_dc_oai_lite.h"
#endif

typedef struct {
    uint32_t magic; /* 0x4744434E "NCDG" */
    uint32_t num_cases;
} dce_golden_header_t;

typedef struct {
    uint32_t pci;
    uint32_t ibar_ssb;
    float    snr_db;
    float    rp_re[NR_SSB_DCE_NPILOTS];
    float    rp_im[NR_SSB_DCE_NPILOTS];
    float    h_ref_re[NR_SSB_DCE_GRID_SIZE];
    float    h_ref_im[NR_SSB_DCE_GRID_SIZE];
    float    h_true_re[NR_SSB_DCE_GRID_SIZE];
    float    h_true_im[NR_SSB_DCE_GRID_SIZE];
} dce_golden_case_t;

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int run_verification(
    const char *label,
    const oai_nr_pbch_delay_ce_ctx_t *ctx,
    nr_ssb_delay_ce_workspace_t *ws,
    const dce_golden_case_t *cases,
    uint32_t n_cases
) {
    float out_re[NR_SSB_DCE_GRID_SIZE], out_im[NR_SSB_DCE_GRID_SIZE];
    float max_abs_err = 0.0f;
    double sum_sq_err = 0.0, sum_sq_ref = 0.0;

    for (uint32_t c = 0; c < n_cases; ++c) {
        const dce_golden_case_t *gc = &cases[c];
        int rc = nr_ssb_delay_ce_estimate_from_pilots(
            &ctx->model, ws, gc->rp_re, gc->rp_im, (uint16_t)gc->pci, out_re, out_im
        );
        if (rc != 0) {
            fprintf(stderr, "[FAIL] %s case %u returned rc=%d\n", label, c, rc);
            return -1;
        }
        for (int i = 0; i < NR_SSB_DCE_GRID_SIZE; ++i) {
            float dr = out_re[i] - gc->h_ref_re[i];
            float di = out_im[i] - gc->h_ref_im[i];
            float ar = fabsf(dr), ai = fabsf(di);
            if (ar > max_abs_err) max_abs_err = ar;
            if (ai > max_abs_err) max_abs_err = ai;
            sum_sq_err += (double)(dr * dr + di * di);
            sum_sq_ref += (double)(gc->h_ref_re[i] * gc->h_ref_re[i] + gc->h_ref_im[i] * gc->h_ref_im[i]);
        }
    }

    double rel_db = 10.0 * log10((sum_sq_err + 1e-24) / (sum_sq_ref + 1e-24));
    printf("[Golden] %-28s | cases=%u | max_abs_err=%.3e | rel_diff=%.2f dB\n",
           label, n_cases, max_abs_err, rel_db);
    if (max_abs_err > 5e-4f || rel_db > -70.0) {
        fprintf(stderr, "[FAIL] %s exceeded golden tolerance!\n", label);
        return -2;
    }

    /* Scale equivariance (4096x) */
    const float gain = 4096.0f;
    float base_re[NR_SSB_DCE_GRID_SIZE], base_im[NR_SSB_DCE_GRID_SIZE];
    float rp_s_re[NR_SSB_DCE_NPILOTS], rp_s_im[NR_SSB_DCE_NPILOTS];
    nr_ssb_delay_ce_estimate_from_pilots(&ctx->model, ws, cases[0].rp_re, cases[0].rp_im,
                                         (uint16_t)cases[0].pci, base_re, base_im);
    for (int i = 0; i < NR_SSB_DCE_NPILOTS; ++i) {
        rp_s_re[i] = cases[0].rp_re[i] * gain;
        rp_s_im[i] = cases[0].rp_im[i] * gain;
    }
    nr_ssb_delay_ce_estimate_from_pilots(&ctx->model, ws, rp_s_re, rp_s_im,
                                         (uint16_t)cases[0].pci, out_re, out_im);
    float max_scale_err = 0.0f;
    for (int i = 0; i < NR_SSB_DCE_GRID_SIZE; ++i) {
        float er = fabsf(out_re[i] / gain - base_re[i]);
        float ei = fabsf(out_im[i] / gain - base_im[i]);
        if (er > max_scale_err) max_scale_err = er;
        if (ei > max_scale_err) max_scale_err = ei;
    }
    printf("[Scale ] %-28s | gain=4096x | max_equiv_err=%.3e\n", label, max_scale_err);
    if (max_scale_err > 1e-4f) return -3;

    /* U(1) global phase equivariance (phi = 1.2345 rad) */
    const float cp = cosf(1.2345f), sp = sinf(1.2345f);
    for (int i = 0; i < NR_SSB_DCE_NPILOTS; ++i) {
        rp_s_re[i] = cases[0].rp_re[i] * cp - cases[0].rp_im[i] * sp;
        rp_s_im[i] = cases[0].rp_re[i] * sp + cases[0].rp_im[i] * cp;
    }
    nr_ssb_delay_ce_estimate_from_pilots(&ctx->model, ws, rp_s_re, rp_s_im,
                                         (uint16_t)cases[0].pci, out_re, out_im);
    float max_u1_err = 0.0f;
    for (int i = 0; i < NR_SSB_DCE_GRID_SIZE; ++i) {
        float rr = base_re[i] * cp - base_im[i] * sp;
        float ri = base_re[i] * sp + base_im[i] * cp;
        float er = fabsf(out_re[i] - rr);
        float ei = fabsf(out_im[i] - ri);
        if (er > max_u1_err) max_u1_err = er;
        if (ei > max_u1_err) max_u1_err = ei;
    }
    printf("[U(1)  ] %-28s | phi=1.2345 | max_equiv_err=%.3e\n", label, max_u1_err);
    if (max_u1_err > 1e-4f) return -4;

    /* OAI c16_t FFT wrap-around verification (first_sc_fft=392 @ N_FFT=512) */
    const int n_fft = 512, n_sym_slot = 14, ssb_sym0 = 2, first_sc_fft = 392;
    const float q_gain = 4096.0f;
    nr_ssb_dce_c16_t *rx_buf = (nr_ssb_dce_c16_t *)calloc((size_t)(n_sym_slot * n_fft), sizeof(nr_ssb_dce_c16_t));
    nr_ssb_dce_c16_t *est_buf = (nr_ssb_dce_c16_t *)calloc((size_t)(4 * n_fft), sizeof(nr_ssb_dce_c16_t));
    if (!rx_buf || !est_buf) { free(rx_buf); free(est_buf); return -5; }

    float dmrs_re[NR_SSB_DCE_NPILOTS], dmrs_im[NR_SSB_DCE_NPILOTS];
    nr_ssb_dce_generate_pbch_dmrs((uint16_t)cases[0].pci, (uint8_t)cases[0].ibar_ssb, dmrs_re, dmrs_im);
    const int v = (int)(cases[0].pci % 4u);
    int p_idx = 0;
    for (int m = 0; m < 3; ++m) {
        int slot_sym = ssb_sym0 + 1 + m;
        int n_p = (m == 1) ? 24 : 60;
        for (int i = 0; i < n_p; ++i, ++p_idx) {
            int k_sc = (m == 1 && i >= 12) ? (192 + 4 * (i - 12) + v) : (4 * i + v);
            int k_fft = (first_sc_fft + k_sc) % n_fft;
            float yr = cases[0].rp_re[p_idx] * dmrs_re[p_idx] - cases[0].rp_im[p_idx] * dmrs_im[p_idx];
            float yi = cases[0].rp_re[p_idx] * dmrs_im[p_idx] + cases[0].rp_im[p_idx] * dmrs_re[p_idx];
            rx_buf[slot_sym * n_fft + k_fft].r = (int16_t)roundf(yr * q_gain);
            rx_buf[slot_sym * n_fft + k_fft].i = (int16_t)roundf(yi * q_gain);
        }
    }
    const nr_ssb_dce_c16_t *rx_arr[1] = { rx_buf };
    nr_ssb_dce_c16_t *est_arr[1] = { est_buf };
    int rc = oai_nr_pbch_delay_ce_run_3sym(
        ctx, ws, 1, rx_arr, n_fft, first_sc_fft, ssb_sym0, n_fft, est_arr, 1,
        (uint16_t)cases[0].pci, (uint8_t)cases[0].ibar_ssb, 1.0f
    );
    float max_c16_err = 0.0f;
    for (int m = 0; m < 3; ++m) {
        for (int k = 0; k < NR_SSB_DCE_NSC; ++k) {
            nr_ssb_dce_c16_t g = est_buf[(1 + m) * n_fft + k];
            float er = fabsf((float)g.r / q_gain - cases[0].h_ref_re[m * NR_SSB_DCE_NSC + k]);
            float ei = fabsf((float)g.i / q_gain - cases[0].h_ref_im[m * NR_SSB_DCE_NSC + k]);
            if (er > max_c16_err) max_c16_err = er;
            if (ei > max_c16_err) max_c16_err = ei;
        }
    }
    free(rx_buf);
    free(est_buf);
    printf("[OAI16 ] %-28s | wrap=392 | rc=%d | max_c16_err=%.3e\n", label, rc, max_c16_err);
    if (rc != 0 || max_c16_err > 5e-3f) return -6;

    /* Latency benchmark */
    const int iters = 500;
    double t0 = now_us();
    for (int it = 0; it < iters; ++it) {
        nr_ssb_delay_ce_estimate_from_pilots(&ctx->model, ws, cases[0].rp_re, cases[0].rp_im,
                                             (uint16_t)cases[0].pci, out_re, out_im);
    }
    double avg_us = (now_us() - t0) / (double)iters;
    printf("[Bench ] %-28s | avg_latency=%.1f us / SSB (%.1f kSSB/s)\n", label, avg_us, 1000.0 / avg_us);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <weights.bin> <golden_delay_ce_vectors.bin>\n", argv[0]);
        return 1;
    }
    FILE *fg = fopen(argv[2], "rb");
    if (!fg) { fprintf(stderr, "Failed to open golden vectors: %s\n", argv[2]); return 2; }
    dce_golden_header_t gh;
    if (fread(&gh, sizeof(gh), 1, fg) != 1 || gh.magic != 0x4744434Eu) {
        fclose(fg);
        fprintf(stderr, "Invalid golden vector header!\n");
        return 3;
    }
    dce_golden_case_t *cases = (dce_golden_case_t *)malloc(gh.num_cases * sizeof(dce_golden_case_t));
    if (!cases || fread(cases, sizeof(dce_golden_case_t), gh.num_cases, fg) != gh.num_cases) {
        free(cases);
        fclose(fg);
        return 4;
    }
    fclose(fg);

    nr_ssb_delay_ce_workspace_t ws;
    printf("[Info  ] nr_ssb_delay_ce_workspace_t size = %.2f KB\n", (double)sizeof(ws) / 1024.0);

    oai_nr_pbch_delay_ce_ctx_t ctx;
    if (oai_nr_pbch_delay_ce_init_bin(&ctx, argv[1]) != 0) {
        fprintf(stderr, "Failed to load %s\n", argv[1]);
        free(cases);
        return 5;
    }
    int rc = run_verification("U1WienerDC-OAI-Lite (.bin)", &ctx, &ws, cases, gh.num_cases);
    oai_nr_pbch_delay_ce_destroy(&ctx);

#ifdef USE_STATIC_DCE_HEADER
    if (rc == 0) {
        oai_nr_pbch_delay_ce_ctx_t ctx_s;
        if (oai_nr_pbch_delay_ce_init_static(&ctx_s, &U1_WIENER_DC_OAI_LITE_HDR,
                                            U1_WIENER_DC_OAI_LITE_WEIGHTS,
                                            U1_WIENER_DC_OAI_LITE_NUM_FLOATS) != 0) {
            fprintf(stderr, "Failed static header init!\n");
            free(cases);
            return 6;
        }
        rc = run_verification("U1WienerDC-OAI-Lite (.h)", &ctx_s, &ws, cases, gh.num_cases);
        oai_nr_pbch_delay_ce_destroy(&ctx_s);
    }
#endif

    free(cases);
    if (rc == 0) {
        printf("\n[PASS] ALL C11 DELAY-CE GOLDEN, EQUIVARIANCE, AND OAI WRAP-AROUND CHECKS PASSED!\n");
    }
    return rc == 0 ? 0 : 1;
}
