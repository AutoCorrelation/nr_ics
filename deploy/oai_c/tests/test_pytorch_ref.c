#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nr_ssb_ce_oai.h"

#define NR_REF_MAGIC 0x52454656U /* 'V','F','E','R' */

typedef struct {
    uint32_t magic;
    uint32_t n_samples;
} nr_ref_header_t;

typedef struct {
    uint16_t pci;
    uint16_t i_bar_ssb;
} nr_ref_meta_t;

static double compute_nmse_db(const nr_cf32_t *h_est, const nr_cf32_t *h_true, int n) {
    double err_pow = 0.0;
    double sig_pow = 0.0;
    int i;
    for (i = 0; i < n; ++i) {
        double dr = (double)h_est[i].r - (double)h_true[i].r;
        double di = (double)h_est[i].i - (double)h_true[i].i;
        err_pow += dr * dr + di * di;
        sig_pow += (double)h_true[i].r * (double)h_true[i].r
                 + (double)h_true[i].i * (double)h_true[i].i;
    }
    if (sig_pow < 1e-18) {
        sig_pow = 1e-18;
    }
    if (err_pow < 1e-18) {
        err_pow = 1e-18;
    }
    return 10.0 * log10(err_pow / sig_pow);
}

int main(int argc, char **argv) {
    const char *ref_path = (argc > 1) ? argv[1] : "tests/pytorch_ref_vectors.bin";
    FILE *fp = fopen(ref_path, "rb");
    nr_ref_header_t hdr;
    nr_ssb_ce_ctx_t ctxs[3];
    const nr_ssb_ce_model_t models[3] = {
        NR_SSB_CE_SP_SEPMIXER_V2_L1,
        NR_SSB_CE_SP_SEPMIXER_V2_L2,
        NR_SSB_CE_MLP_MIXER_L1
    };
    const char *names[3] = {
        "sp_sepmixer_v2_l1",
        "sp_sepmixer_v2_l2",
        "mlp_mixer_l1_s48"
    };
    double max_abs_err[3] = { 0.0, 0.0, 0.0 };
    double sum_nmse_py[3] = { 0.0, 0.0, 0.0 };
    double sum_nmse_c[3]  = { 0.0, 0.0, 0.0 };
    double max_nmse_diff[3] = { 0.0, 0.0, 0.0 };
    nr_ssb_ce_workspace_t ws;
    nr_cf32_t rx_pbch[NR_SSB_PBCH_SYMS * NR_SSB_SC];
    nr_cf32_t h_true[NR_SSB_PBCH_RE];
    nr_cf32_t h_py[3][NR_SSB_PBCH_RE];
    nr_cf32_t h_c[NR_SSB_PBCH_RE];
    uint32_t s;
    int m;
    int failed = 0;

    if (fp == NULL) {
        fprintf(stderr, "ERROR: cannot open reference file '%s'\n", ref_path);
        return 1;
    }
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1 || hdr.magic != NR_REF_MAGIC || hdr.n_samples == 0) {
        fprintf(stderr, "ERROR: invalid reference header in '%s'\n", ref_path);
        fclose(fp);
        return 1;
    }

    for (m = 0; m < 3; ++m) {
        if (nr_ssb_ce_init_builtin(&ctxs[m], models[m]) != NR_SSB_CE_OK) {
            fprintf(stderr, "ERROR: failed to init builtin model %s\n", names[m]);
            fclose(fp);
            return 1;
        }
    }

    printf("PyTorch-vs-C Offline Parity Test (AVX2=%d, N=%u, file=%s)\n",
           nr_ssb_ce_has_avx2(), hdr.n_samples, ref_path);

    for (s = 0; s < hdr.n_samples; ++s) {
        nr_ref_meta_t meta;
        if (fread(&meta, sizeof(meta), 1, fp) != 1 ||
            fread(rx_pbch, sizeof(nr_cf32_t), NR_SSB_PBCH_SYMS * NR_SSB_SC, fp) != NR_SSB_PBCH_SYMS * NR_SSB_SC ||
            fread(h_true, sizeof(nr_cf32_t), NR_SSB_PBCH_RE, fp) != NR_SSB_PBCH_RE ||
            fread(h_py[0], sizeof(nr_cf32_t), NR_SSB_PBCH_RE, fp) != NR_SSB_PBCH_RE ||
            fread(h_py[1], sizeof(nr_cf32_t), NR_SSB_PBCH_RE, fp) != NR_SSB_PBCH_RE ||
            fread(h_py[2], sizeof(nr_cf32_t), NR_SSB_PBCH_RE, fp) != NR_SSB_PBCH_RE) {
            fprintf(stderr, "ERROR: truncated sample %u in '%s'\n", s, ref_path);
            fclose(fp);
            return 1;
        }

        for (m = 0; m < 3; ++m) {
            int k;
            double nmse_py, nmse_c, d_nmse;
            int rc = nr_ssb_ce_estimate_f32(
                &ctxs[m], rx_pbch, meta.pci, (uint8_t)meta.i_bar_ssb, h_c, &ws);
            if (rc != NR_SSB_CE_OK) {
                fprintf(stderr, "ERROR: %s failed on sample %u (rc=%d)\n", names[m], s, rc);
                fclose(fp);
                return 1;
            }
            for (k = 0; k < NR_SSB_PBCH_RE; ++k) {
                double dr = (double)h_c[k].r - (double)h_py[m][k].r;
                double di = (double)h_c[k].i - (double)h_py[m][k].i;
                double mag = sqrt(dr * dr + di * di);
                if (mag > max_abs_err[m]) {
                    max_abs_err[m] = mag;
                }
            }
            nmse_py = compute_nmse_db(h_py[m], h_true, NR_SSB_PBCH_RE);
            nmse_c  = compute_nmse_db(h_c, h_true, NR_SSB_PBCH_RE);
            d_nmse  = fabs(nmse_c - nmse_py);
            sum_nmse_py[m] += nmse_py;
            sum_nmse_c[m]  += nmse_c;
            if (d_nmse > max_nmse_diff[m]) {
                max_nmse_diff[m] = d_nmse;
            }
        }
    }

    fclose(fp);

    for (m = 0; m < 3; ++m) {
        double mean_py = sum_nmse_py[m] / (double)hdr.n_samples;
        double mean_c  = sum_nmse_c[m]  / (double)hdr.n_samples;
        double mean_diff = fabs(mean_c - mean_py);
        int ok = (max_abs_err[m] < 1e-4) && (mean_diff < 1e-3);
        printf("  %-20s | max|H_c - H_py| = %.3e | NMSE_py = %+8.4f dB | NMSE_c = %+8.4f dB | |dNMSE_mean| = %.3e dB (max_sample=%.3e dB) | %s\n",
               names[m], max_abs_err[m], mean_py, mean_c, mean_diff, max_nmse_diff[m],
               ok ? "PASS" : "FAIL");
        if (!ok) {
            failed = 1;
        }
        nr_ssb_ce_free(&ctxs[m]);
    }

    return failed ? 1 : 0;
}
