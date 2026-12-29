/*
 * nr_ssb_delay_ce.c
 *
 * Pure Linux C11 implementation of U1WienerDC-OAI-Lite 5G NR SSB PBCH DM-RS
 * Delay-Subspace channel estimator (zero external deps beyond -lm, zero malloc in hot path).
 */

#include "nr_ssb_delay_ce.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* =========================================================================
 * Scalar math helpers (numerically safe across full float32 range)
 * ========================================================================= */

static inline float dce_lrelu(float x) {
    return (x >= 0.0f) ? x : (NR_SSB_DCE_LRELU_SLOPE * x);
}

static inline float dce_sigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + expf(-x));
    }
    float e = expf(x);
    return e / (1.0f + e);
}

static inline float dce_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

static inline float dce_clamp(float x, float lo, float hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline int16_t dce_float_to_s16_sat(float x) {
    float r = roundf(x);
    if (r > 32767.0f) return 32767;
    if (r < -32768.0f) return -32768;
    return (int16_t)r;
}

/* =========================================================================
 * Iterative radix-2 Cooley-Tukey unnormalized IFFT (matches torch.fft.ifft * N)
 *   X[k] = sum_{n=0}^{N-1} x[n] * exp(+j * 2*pi*k*n / N)
 * ========================================================================= */

static void dce_ifft_unnorm_pow2(float *re, float *im, int n) {
    /* Bit-reversal permutation */
    int j = 0;
    for (int i = 1; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }

    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1;
        double ang = 2.0 * M_PI / (double)len;
        float wlen_r = (float)cos(ang);
        float wlen_i = (float)sin(ang);
        for (int i = 0; i < n; i += len) {
            float wr = 1.0f, wi = 0.0f;
            for (int k = 0; k < half; ++k) {
                int i1 = i + k;
                int i2 = i1 + half;
                float ur = re[i1], ui = im[i1];
                float vr = re[i2] * wr - im[i2] * wi;
                float vi = re[i2] * wi + im[i2] * wr;
                re[i1] = ur + vr;
                im[i1] = ui + vi;
                re[i2] = ur - vr;
                im[i2] = ui - vi;
                float nwr = wr * wlen_r - wi * wlen_i;
                float nwi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
                wi = nwi;
            }
        }
    }
}

/* =========================================================================
 * Weight sizing, binding, loading, and cleanup
 * ========================================================================= */

static size_t dce_operator_floats(uint32_t D, uint32_t r0, uint32_t r1) {
    return (size_t)(
        2u * D * 60u +        /* F0_adj */
        2u * D * 24u +        /* F1_adj */
        2u * D * r0 + r0 +    /* Q0_r, lam0_r */
        2u * D * r1 + r1 +    /* Q1_r, lam1_r */
        2u * 4u * 240u * D +  /* F_syn[4] */
        60u                   /* hann_win */
    );
}

static size_t dce_block_floats(uint32_t C, uint32_t G) {
    uint32_t inv = 38u + C;
    return (size_t)(
        24u * 12u + 24u + 3u * 24u + 3u +  /* dc.mu_net */
        2u * C * 9u +                      /* in_proj */
        2u * C * 5u +                      /* dw_d1 */
        2u * C * 5u +                      /* dw_d2 */
        2u * C * C +                       /* pw */
        G * inv + G +                      /* gate.in_proj */
        G * 5u + G +                       /* gate.dw1 */
        G * G + G +                        /* gate.pw1 */
        G * 3u + G +                       /* gate.dw2 */
        G * (2u * G) + G +                 /* gate.pw2 */
        (2u * C + 6u) * G + (2u * C + 6u) +/* gate.out_proj */
        2u * 3u * C                        /* out_proj */
    );
}

size_t nr_ssb_delay_ce_expected_floats(
    uint32_t D,
    uint32_t r0,
    uint32_t r1,
    uint32_t num_layers,
    uint32_t d_latent,
    uint32_t c_gate
) {
    size_t ops = dce_operator_floats(D, r0, r1);
    size_t glob = (size_t)(
        24u * 12u + 24u + 2u * 24u + 2u +  /* align_gate_net */
        24u * 12u + 24u + 2u * 24u + 2u +  /* init_mu_net */
        2u * d_latent * 6u                 /* stem_z */
    );
    return ops + glob + (size_t)num_layers * dce_block_floats(d_latent, c_gate);
}

static const float *bind_block(
    nr_ssb_delay_ce_block_w_t *blk,
    const float *p,
    uint32_t C,
    uint32_t G
) {
    uint32_t inv = 38u + C;
    blk->dc_mu0_w   = p; p += 24u * 12u;
    blk->dc_mu0_b   = p; p += 24u;
    blk->dc_mu2_w   = p; p += 3u * 24u;
    blk->dc_mu2_b   = p; p += 3u;

    blk->in_wr      = p; p += C * 9u;
    blk->in_wi      = p; p += C * 9u;
    blk->dw1_wr     = p; p += C * 5u;
    blk->dw1_wi     = p; p += C * 5u;
    blk->dw2_wr     = p; p += C * 5u;
    blk->dw2_wi     = p; p += C * 5u;
    blk->pw_wr      = p; p += C * C;
    blk->pw_wi      = p; p += C * C;

    blk->gate_in_w  = p; p += G * inv;
    blk->gate_in_b  = p; p += G;
    blk->gate_dw1_w = p; p += G * 5u;
    blk->gate_dw1_b = p; p += G;
    blk->gate_pw1_w = p; p += G * G;
    blk->gate_pw1_b = p; p += G;
    blk->gate_dw2_w = p; p += G * 3u;
    blk->gate_dw2_b = p; p += G;
    blk->gate_pw2_w = p; p += G * (2u * G);
    blk->gate_pw2_b = p; p += G;
    blk->gate_out_w = p; p += (2u * C + 6u) * G;
    blk->gate_out_b = p; p += (2u * C + 6u);

    blk->out_wr     = p; p += 3u * C;
    blk->out_wi     = p; p += 3u * C;
    return p;
}

int nr_ssb_delay_ce_init_from_buffer(
    nr_ssb_delay_ce_model_t *model,
    const nr_ssb_delay_ce_bin_header_t *hdr,
    const float *weights_buf,
    size_t num_floats
) {
    if (!model || !hdr || !weights_buf) return -1;
    if (hdr->magic != NR_SSB_DCE_BIN_MAGIC || hdr->version != NR_SSB_DCE_BIN_VERSION) return -2;
    if (hdr->num_delays == 0 || hdr->num_delays > NR_SSB_DCE_MAX_D) return -3;
    if (hdr->r0 == 0 || hdr->r0 > NR_SSB_DCE_MAX_R || hdr->r1 == 0 || hdr->r1 > NR_SSB_DCE_MAX_R) return -4;
    if (hdr->num_layers == 0 || hdr->num_layers > NR_SSB_DCE_MAX_LAYERS) return -5;
    if (hdr->d_latent == 0 || hdr->d_latent > NR_SSB_DCE_MAX_C) return -6;
    if (hdr->c_gate == 0 || hdr->c_gate > NR_SSB_DCE_MAX_G) return -7;
    if ((uint32_t)(hdr->d_max - hdr->d_min) != hdr->num_delays) return -8;

    size_t expected = nr_ssb_delay_ce_expected_floats(
        hdr->num_delays, hdr->r0, hdr->r1, hdr->num_layers, hdr->d_latent, hdr->c_gate
    );
    if (num_floats != expected || (size_t)hdr->num_floats != expected) return -9;

    memset(model, 0, sizeof(*model));
    model->d_min = hdr->d_min;
    model->d_max = hdr->d_max;
    model->D = hdr->num_delays;
    model->r0 = hdr->r0;
    model->r1 = hdr->r1;
    model->num_layers = hdr->num_layers;
    model->d_latent = hdr->d_latent;
    model->c_gate = hdr->c_gate;
    model->n_fft = hdr->n_fft;
    model->blob = weights_buf;
    model->num_floats = num_floats;

    uint32_t D = model->D, r0 = model->r0, r1 = model->r1;
    const float *p = weights_buf;

    model->F0_adj_r = p; p += (size_t)D * 60u;
    model->F0_adj_i = p; p += (size_t)D * 60u;
    model->F1_adj_r = p; p += (size_t)D * 24u;
    model->F1_adj_i = p; p += (size_t)D * 24u;
    model->Q0_r_re  = p; p += (size_t)D * r0;
    model->Q0_r_im  = p; p += (size_t)D * r0;
    model->lam0_r   = p; p += r0;
    model->Q1_r_re  = p; p += (size_t)D * r1;
    model->Q1_r_im  = p; p += (size_t)D * r1;
    model->lam1_r   = p; p += r1;
    model->F_syn_re = p; p += (size_t)4u * 240u * D;
    model->F_syn_im = p; p += (size_t)4u * 240u * D;
    model->hann_win = p; p += 60u;

    model->align0_w   = p; p += 24u * 12u;
    model->align0_b   = p; p += 24u;
    model->align2_w   = p; p += 2u * 24u;
    model->align2_b   = p; p += 2u;
    model->init_mu0_w = p; p += 24u * 12u;
    model->init_mu0_b = p; p += 24u;
    model->init_mu2_w = p; p += 2u * 24u;
    model->init_mu2_b = p; p += 2u;
    model->stem_wr    = p; p += (size_t)model->d_latent * 6u;
    model->stem_wi    = p; p += (size_t)model->d_latent * 6u;

    for (uint32_t l = 0; l < model->num_layers; ++l) {
        p = bind_block(&model->blocks[l], p, model->d_latent, model->c_gate);
    }
    if ((size_t)(p - weights_buf) != expected) return -10;
    return 0;
}

int nr_ssb_delay_ce_load_bin(nr_ssb_delay_ce_model_t *model, const char *filepath) {
    if (!model || !filepath) return -1;
    FILE *fp = fopen(filepath, "rb");
    if (!fp) return -2;

    nr_ssb_delay_ce_bin_header_t hdr;
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1) {
        fclose(fp);
        return -3;
    }
    if (hdr.magic != NR_SSB_DCE_BIN_MAGIC || hdr.version != NR_SSB_DCE_BIN_VERSION) {
        fclose(fp);
        return -4;
    }
    size_t expected = nr_ssb_delay_ce_expected_floats(
        hdr.num_delays, hdr.r0, hdr.r1, hdr.num_layers, hdr.d_latent, hdr.c_gate
    );
    if ((size_t)hdr.num_floats != expected) {
        fclose(fp);
        return -5;
    }
    float *buf = (float *)malloc(expected * sizeof(float));
    if (!buf) {
        fclose(fp);
        return -6;
    }
    if (fread(buf, sizeof(float), expected, fp) != expected) {
        free(buf);
        fclose(fp);
        return -7;
    }
    fclose(fp);

    int rc = nr_ssb_delay_ce_init_from_buffer(model, &hdr, buf, expected);
    if (rc != 0) {
        free(buf);
        return rc;
    }
    model->owned_blob = buf;
    return 0;
}

void nr_ssb_delay_ce_free(nr_ssb_delay_ce_model_t *model) {
    if (!model) return;
    if (model->owned_blob) {
        free(model->owned_blob);
    }
    memset(model, 0, sizeof(*model));
}

/* =========================================================================
 * Self-contained 3GPP TS 38.211 §7.4.1.4.1 PBCH DM-RS generator
 * ========================================================================= */

void nr_ssb_dce_generate_pbch_dmrs(
    uint16_t pci,
    uint8_t ibar_ssb,
    float dmrs_re[NR_SSB_DCE_NPILOTS],
    float dmrs_im[NR_SSB_DCE_NPILOTS]
) {
    const uint32_t Nc = 1600u;
    const uint32_t len = 2u * NR_SSB_DCE_NPILOTS;
    const uint32_t total = Nc + len;
    const uint32_t c_init =
        ((uint32_t)1u << 11) * (uint32_t)(ibar_ssb + 1u) * (uint32_t)(pci / 4u + 1u)
        + ((uint32_t)1u << 6) * (uint32_t)(ibar_ssb + 1u)
        + (uint32_t)(pci % 4u);

    uint32_t x1 = 1u;
    uint32_t x2 = c_init & 0x7FFFFFFFu;
    const float inv_sqrt2 = 0.7071067811865475244f;

    uint8_t c_bits[2 * NR_SSB_DCE_NPILOTS];
    for (uint32_t n = 0; n < total; ++n) {
        uint32_t b1 = x1 & 1u;
        uint32_t b2 = x2 & 1u;
        if (n >= Nc) {
            c_bits[n - Nc] = (uint8_t)(b1 ^ b2);
        }
        uint32_t new1 = (x1 ^ (x1 >> 3)) & 1u;
        uint32_t new2 = (x2 ^ (x2 >> 1) ^ (x2 >> 2) ^ (x2 >> 3)) & 1u;
        x1 = (x1 >> 1) | (new1 << 30);
        x2 = (x2 >> 1) | (new2 << 30);
    }
    for (int i = 0; i < NR_SSB_DCE_NPILOTS; ++i) {
        dmrs_re[i] = inv_sqrt2 * (1.0f - 2.0f * (float)c_bits[2 * i]);
        dmrs_im[i] = inv_sqrt2 * (1.0f - 2.0f * (float)c_bits[2 * i + 1]);
    }
}

/* =========================================================================
 * Small dense / MLP helpers
 * ========================================================================= */

static void mlp_12_24_out(
    const float x[12],
    const float *w0, const float *b0,
    const float *w2, const float *b2,
    float *out, int out_dim
) {
    float h[24];
    for (int o = 0; o < 24; ++o) {
        float acc = b0[o];
        const float *row = w0 + o * 12;
        for (int i = 0; i < 12; ++i) acc += row[i] * x[i];
        h[o] = dce_lrelu(acc);
    }
    for (int o = 0; o < out_dim; ++o) {
        float acc = b2[o];
        const float *row = w2 + o * 24;
        for (int i = 0; i < 24; ++i) acc += row[i] * h[i];
        out[o] = acc;
    }
}

/* =========================================================================
 * Low-rank eigen-HQS & residual helpers
 * ========================================================================= */

/* g_eig[r] = sum_d Q_r[d, r]^* * g[d]  (matches g @ Q_rh.T) */
static void proj_to_eig(
    const float *gr, const float *gi,
    const float *Qr, const float *Qi,
    int D, int R,
    float *er, float *ei
) {
    for (int r = 0; r < R; ++r) {
        float ar = 0.0f, ai = 0.0f;
        for (int d = 0; d < D; ++d) {
            float qr = Qr[d * R + r];
            float qi = -Qi[d * R + r]; /* conj(Q_r[d, r]) */
            float xr = gr[d], xi = gi[d];
            ar += xr * qr - xi * qi;
            ai += xr * qi + xi * qr;
        }
        er[r] = ar;
        ei[r] = ai;
    }
}

/* out[d] = sum_r Q_r[d, r] * e[r]  (matches e @ Q_r.T) */
static void proj_from_eig(
    const float *er, const float *ei,
    const float *Qr, const float *Qi,
    int D, int R,
    float *outr, float *outi
) {
    for (int d = 0; d < D; ++d) {
        float ar = 0.0f, ai = 0.0f;
        const float *qr_row = Qr + d * R;
        const float *qi_row = Qi + d * R;
        for (int r = 0; r < R; ++r) {
            float qr = qr_row[r], qi = qi_row[r];
            float xr = er[r], xi = ei[r];
            ar += xr * qr - xi * qi;
            ai += xr * qi + xi * qr;
        }
        outr[d] = ar;
        outi[d] = ai;
    }
}

static void fast_init_hqs(
    const nr_ssb_delay_ce_model_t *m,
    nr_ssb_delay_ce_workspace_t *ws,
    float mu0,
    float mu1
) {
    int D = (int)m->D, r0 = (int)m->r0, r1 = (int)m->r1;
    float tmp_r[NR_SSB_DCE_MAX_R], tmp_i[NR_SSB_DCE_MAX_R];
    float g0r[NR_SSB_DCE_MAX_D], g0i[NR_SSB_DCE_MAX_D];
    float g2r[NR_SSB_DCE_MAX_D], g2i[NR_SSB_DCE_MAX_D];
    float pr[NR_SSB_DCE_MAX_D], pi[NR_SSB_DCE_MAX_D];
    float g1r[NR_SSB_DCE_MAX_D], g1i[NR_SSB_DCE_MAX_D];

    for (int r = 0; r < r0; ++r) {
        float d0 = m->lam0_r[r] + mu0;
        if (d0 < 1e-6f) d0 = 1e-6f;
        tmp_r[r] = ws->eig_mf0_r[r] / d0;
        tmp_i[r] = ws->eig_mf0_i[r] / d0;
    }
    proj_from_eig(tmp_r, tmp_i, m->Q0_r_re, m->Q0_r_im, D, r0, g0r, g0i);

    for (int r = 0; r < r0; ++r) {
        float d0 = m->lam0_r[r] + mu0;
        if (d0 < 1e-6f) d0 = 1e-6f;
        tmp_r[r] = ws->eig_mf2_r[r] / d0;
        tmp_i[r] = ws->eig_mf2_i[r] / d0;
    }
    proj_from_eig(tmp_r, tmp_i, m->Q0_r_re, m->Q0_r_im, D, r0, g2r, g2i);

    for (int d = 0; d < D; ++d) {
        pr[d] = 0.5f * (g0r[d] + g2r[d]);
        pi[d] = 0.5f * (g0i[d] + g2i[d]);
    }
    float pe1r[NR_SSB_DCE_MAX_R], pe1i[NR_SSB_DCE_MAX_R];
    proj_to_eig(pr, pi, m->Q1_r_re, m->Q1_r_im, D, r1, pe1r, pe1i);
    for (int r = 0; r < r1; ++r) {
        float d1 = m->lam1_r[r] + mu1;
        if (d1 < 1e-6f) d1 = 1e-6f;
        tmp_r[r] = (ws->eig_mf1_r[r] - m->lam1_r[r] * pe1r[r]) / d1;
        tmp_i[r] = (ws->eig_mf1_i[r] - m->lam1_r[r] * pe1i[r]) / d1;
    }
    proj_from_eig(tmp_r, tmp_i, m->Q1_r_re, m->Q1_r_im, D, r1, g1r, g1i);

    for (int d = 0; d < D; ++d) {
        ws->g_cur_r[d * 3 + 0] = g0r[d];
        ws->g_cur_i[d * 3 + 0] = g0i[d];
        ws->g_cur_r[d * 3 + 1] = pr[d] + g1r[d];
        ws->g_cur_i[d * 3 + 1] = pi[d] + g1i[d];
        ws->g_cur_r[d * 3 + 2] = g2r[d];
        ws->g_cur_i[d * 3 + 2] = g2i[d];
    }
}

static void fast_hqs_dc_step(
    const nr_ssb_delay_ce_model_t *m,
    nr_ssb_delay_ce_workspace_t *ws,
    float mu0, float mu1, float blend
) {
    int D = (int)m->D, r0 = (int)m->r0, r1 = (int)m->r1;
    float gc_sym_r[NR_SSB_DCE_MAX_D], gc_sym_i[NR_SSB_DCE_MAX_D];
    float eg_r[NR_SSB_DCE_MAX_R], eg_i[NR_SSB_DCE_MAX_R];
    float res_r[NR_SSB_DCE_MAX_R], res_i[NR_SSB_DCE_MAX_R];
    float step_r[NR_SSB_DCE_MAX_R], step_i[NR_SSB_DCE_MAX_R];
    float tmp_r[NR_SSB_DCE_MAX_D], tmp_i[NR_SSB_DCE_MAX_D];
    float g0d_r[NR_SSB_DCE_MAX_D], g0d_i[NR_SSB_DCE_MAX_D];
    float g2d_r[NR_SSB_DCE_MAX_D], g2d_i[NR_SSB_DCE_MAX_D];

    /* Sym 0 */
    for (int d = 0; d < D; ++d) { gc_sym_r[d] = ws->g_cur_r[d * 3 + 0]; gc_sym_i[d] = ws->g_cur_i[d * 3 + 0]; }
    proj_to_eig(gc_sym_r, gc_sym_i, m->Q0_r_re, m->Q0_r_im, D, r0, eg_r, eg_i);
    for (int r = 0; r < r0; ++r) {
        float lam = m->lam0_r[r];
        float d0 = lam + mu0; if (d0 < 1e-6f) d0 = 1e-6f;
        res_r[r] = ws->eig_mf0_r[r] - lam * eg_r[r];
        res_i[r] = ws->eig_mf0_i[r] - lam * eg_i[r];
        step_r[r] = res_r[r] / d0;
        step_i[r] = res_i[r] / d0;
    }
    proj_from_eig(res_r, res_i, m->Q0_r_re, m->Q0_r_im, D, r0, tmp_r, tmp_i);
    for (int d = 0; d < D; ++d) { ws->u_r[d * 3 + 0] = tmp_r[d]; ws->u_i[d * 3 + 0] = tmp_i[d]; }
    proj_from_eig(step_r, step_i, m->Q0_r_re, m->Q0_r_im, D, r0, tmp_r, tmp_i);
    for (int d = 0; d < D; ++d) {
        g0d_r[d] = gc_sym_r[d] + tmp_r[d];
        g0d_i[d] = gc_sym_i[d] + tmp_i[d];
        ws->g_dc_r[d * 3 + 0] = g0d_r[d];
        ws->g_dc_i[d * 3 + 0] = g0d_i[d];
    }

    /* Sym 2 */
    for (int d = 0; d < D; ++d) { gc_sym_r[d] = ws->g_cur_r[d * 3 + 2]; gc_sym_i[d] = ws->g_cur_i[d * 3 + 2]; }
    proj_to_eig(gc_sym_r, gc_sym_i, m->Q0_r_re, m->Q0_r_im, D, r0, eg_r, eg_i);
    for (int r = 0; r < r0; ++r) {
        float lam = m->lam0_r[r];
        float d0 = lam + mu0; if (d0 < 1e-6f) d0 = 1e-6f;
        res_r[r] = ws->eig_mf2_r[r] - lam * eg_r[r];
        res_i[r] = ws->eig_mf2_i[r] - lam * eg_i[r];
        step_r[r] = res_r[r] / d0;
        step_i[r] = res_i[r] / d0;
    }
    proj_from_eig(res_r, res_i, m->Q0_r_re, m->Q0_r_im, D, r0, tmp_r, tmp_i);
    for (int d = 0; d < D; ++d) { ws->u_r[d * 3 + 2] = tmp_r[d]; ws->u_i[d * 3 + 2] = tmp_i[d]; }
    proj_from_eig(step_r, step_i, m->Q0_r_re, m->Q0_r_im, D, r0, tmp_r, tmp_i);
    for (int d = 0; d < D; ++d) {
        g2d_r[d] = gc_sym_r[d] + tmp_r[d];
        g2d_i[d] = gc_sym_i[d] + tmp_i[d];
        ws->g_dc_r[d * 3 + 2] = g2d_r[d];
        ws->g_dc_i[d * 3 + 2] = g2d_i[d];
    }

    /* Sym 1: residual uses g_cur[1]; DC uses blended prior */
    for (int d = 0; d < D; ++d) { gc_sym_r[d] = ws->g_cur_r[d * 3 + 1]; gc_sym_i[d] = ws->g_cur_i[d * 3 + 1]; }
    proj_to_eig(gc_sym_r, gc_sym_i, m->Q1_r_re, m->Q1_r_im, D, r1, eg_r, eg_i);
    for (int r = 0; r < r1; ++r) {
        float lam = m->lam1_r[r];
        res_r[r] = ws->eig_mf1_r[r] - lam * eg_r[r];
        res_i[r] = ws->eig_mf1_i[r] - lam * eg_i[r];
    }
    proj_from_eig(res_r, res_i, m->Q1_r_re, m->Q1_r_im, D, r1, tmp_r, tmp_i);
    for (int d = 0; d < D; ++d) { ws->u_r[d * 3 + 1] = tmp_r[d]; ws->u_i[d * 3 + 1] = tmp_i[d]; }

    float pr[NR_SSB_DCE_MAX_D], pi[NR_SSB_DCE_MAX_D];
    for (int d = 0; d < D; ++d) {
        pr[d] = (1.0f - blend) * gc_sym_r[d] + blend * (0.5f * (g0d_r[d] + g2d_r[d]));
        pi[d] = (1.0f - blend) * gc_sym_i[d] + blend * (0.5f * (g0d_i[d] + g2d_i[d]));
    }
    proj_to_eig(pr, pi, m->Q1_r_re, m->Q1_r_im, D, r1, eg_r, eg_i);
    for (int r = 0; r < r1; ++r) {
        float lam = m->lam1_r[r];
        float d1 = lam + mu1; if (d1 < 1e-6f) d1 = 1e-6f;
        step_r[r] = (ws->eig_mf1_r[r] - lam * eg_r[r]) / d1;
        step_i[r] = (ws->eig_mf1_i[r] - lam * eg_i[r]) / d1;
    }
    proj_from_eig(step_r, step_i, m->Q1_r_re, m->Q1_r_im, D, r1, tmp_r, tmp_i);
    for (int d = 0; d < D; ++d) {
        ws->g_dc_r[d * 3 + 1] = pr[d] + tmp_r[d];
        ws->g_dc_i[d * 3 + 1] = pi[d] + tmp_i[d];
    }
}

/* =========================================================================
 * Real 1D conv helpers on [C][D]
 * ========================================================================= */

static void real_pw_conv1d(
    const float *x, float *y,
    const float *w, const float *b,
    int in_ch, int out_ch, int D, int apply_lrelu
) {
    for (int o = 0; o < out_ch; ++o) {
        const float *w_row = w + o * in_ch;
        float bias = b[o];
        float *y_row = y + o * D;
        for (int d = 0; d < D; ++d) {
            float acc = bias;
            for (int c = 0; c < in_ch; ++c) {
                acc += w_row[c] * x[c * D + d];
            }
            y_row[d] = apply_lrelu ? dce_lrelu(acc) : acc;
        }
    }
}

static void real_dw_conv1d(
    const float *x, float *y,
    const float *w, const float *b,
    int ch, int D, int ksize, int dilation
) {
    int pad = dilation * (ksize - 1) / 2;
    for (int c = 0; c < ch; ++c) {
        const float *x_row = x + c * D;
        const float *w_row = w + c * ksize;
        float bias = b[c];
        float *y_row = y + c * D;
        for (int d = 0; d < D; ++d) {
            float acc = bias;
            for (int k = 0; k < ksize; ++k) {
                int src = d + k * dilation - pad;
                if (src >= 0 && src < D) {
                    acc += w_row[k] * x_row[src];
                }
            }
            y_row[d] = acc;
        }
    }
}

/* =========================================================================
 * One U1WienerDC Block
 * ========================================================================= */

static void run_u1_wiener_dc_block(
    const nr_ssb_delay_ce_model_t *m,
    const nr_ssb_delay_ce_block_w_t *blk,
    nr_ssb_delay_ce_workspace_t *ws,
    const float ctx[NR_SSB_DCE_CTX_DIM],
    float noise_hat
) {
    int D = (int)m->D;
    int C = (int)m->d_latent;
    int G = (int)m->c_gate;
    int inv_ch = 38 + C;

    /* 1. Analytic low-rank HQS Data-Consistency */
    float mu_raw[3];
    mlp_12_24_out(ctx, blk->dc_mu0_w, blk->dc_mu0_b, blk->dc_mu2_w, blk->dc_mu2_b, mu_raw, 3);
    float n_clamped = (noise_hat > 1e-4f) ? noise_hat : 1e-4f;
    float mu0 = dce_softplus(mu_raw[0]) * n_clamped + 1e-4f;
    float mu1 = dce_softplus(mu_raw[1]) * n_clamped + 1e-4f;
    float blend = dce_sigmoid(mu_raw[2]);
    fast_hqs_dc_step(m, ws, mu0, mu1, blend);

    /* 2. Complex in_proj(9 -> C) on [g_cur, g_dc, u] + residual into Z_in */
    for (int c = 0; c < C; ++c) {
        const float *wr = blk->in_wr + c * 9;
        const float *wi = blk->in_wi + c * 9;
        for (int d = 0; d < D; ++d) {
            float xr[9] = {
                ws->g_cur_r[d * 3 + 0], ws->g_cur_r[d * 3 + 1], ws->g_cur_r[d * 3 + 2],
                ws->g_dc_r[d * 3 + 0],  ws->g_dc_r[d * 3 + 1],  ws->g_dc_r[d * 3 + 2],
                ws->u_r[d * 3 + 0],     ws->u_r[d * 3 + 1],     ws->u_r[d * 3 + 2]
            };
            float xi[9] = {
                ws->g_cur_i[d * 3 + 0], ws->g_cur_i[d * 3 + 1], ws->g_cur_i[d * 3 + 2],
                ws->g_dc_i[d * 3 + 0],  ws->g_dc_i[d * 3 + 1],  ws->g_dc_i[d * 3 + 2],
                ws->u_i[d * 3 + 0],     ws->u_i[d * 3 + 1],     ws->u_i[d * 3 + 2]
            };
            float yr = 0.0f, yi = 0.0f;
            for (int k = 0; k < 9; ++k) {
                yr += wr[k] * xr[k] - wi[k] * xi[k];
                yi += wi[k] * xr[k] + wr[k] * xi[k];
            }
            int idx = c * D + d;
            ws->z_in_r[idx] = ws->z_r[idx] + yr;
            ws->z_in_i[idx] = ws->z_i[idx] + yi;
        }
    }

    /* 3. Complex RMS norm along C */
    for (int d = 0; d < D; ++d) {
        float psum = 0.0f;
        for (int c = 0; c < C; ++c) {
            float zr = ws->z_in_r[c * D + d];
            float zi = ws->z_in_i[c * D + d];
            psum += zr * zr + zi * zi;
        }
        float inv_rms = 1.0f / sqrtf(psum / (float)C + 1e-6f);
        for (int c = 0; c < C; ++c) {
            ws->z_n_r[c * D + d] = ws->z_in_r[c * D + d] * inv_rms;
            ws->z_n_i[c * D + d] = ws->z_in_i[c * D + d] * inv_rms;
        }
    }

    /* 4. Multi-scale complex DW convs (k=5, dil=1 + dil=2) */
    for (int c = 0; c < C; ++c) {
        const float *xr = ws->z_n_r + c * D;
        const float *xi = ws->z_n_i + c * D;
        const float *w1r = blk->dw1_wr + c * 5, *w1i = blk->dw1_wi + c * 5;
        const float *w2r = blk->dw2_wr + c * 5, *w2i = blk->dw2_wi + c * 5;
        for (int d = 0; d < D; ++d) {
            float ar = 0.0f, ai = 0.0f;
            for (int k = 0; k < 5; ++k) {
                int s1 = d + k - 2;
                if (s1 >= 0 && s1 < D) {
                    ar += w1r[k] * xr[s1] - w1i[k] * xi[s1];
                    ai += w1i[k] * xr[s1] + w1r[k] * xi[s1];
                }
                int s2 = d + k * 2 - 4;
                if (s2 >= 0 && s2 < D) {
                    ar += w2r[k] * xr[s2] - w2i[k] * xi[s2];
                    ai += w2i[k] * xr[s2] + w2r[k] * xi[s2];
                }
            }
            ws->z_conv_r[c * D + d] = ar;
            ws->z_conv_i[c * D + d] = ai;
        }
    }

    /* 5. Extract strictly U(1)-invariant real delay features [38+C][D] */
    for (int d = 0; d < D; ++d) {
        for (int s = 0; s < 3; ++s) {
            float gr = ws->g_cur_r[d * 3 + s], gi = ws->g_cur_i[d * 3 + s];
            float dr = ws->g_dc_r[d * 3 + s],  di = ws->g_dc_i[d * 3 + s];
            float ur = ws->u_r[d * 3 + s],     ui = ws->u_i[d * 3 + s];
            float md = sqrtf(dr * dr + di * di);
            ws->inv_feat[(0 + s) * D + d] = sqrtf(gr * gr + gi * gi);
            ws->inv_feat[(3 + s) * D + d] = md;
            ws->inv_feat[(6 + s) * D + d] = sqrtf(ur * ur + ui * ui);
            ws->inv_feat[(9 + s) * D + d] = logf(md + 1e-4f);
        }
        float d0r = ws->g_dc_r[d * 3 + 0], d0i = ws->g_dc_i[d * 3 + 0];
        float d1r = ws->g_dc_r[d * 3 + 1], d1i = ws->g_dc_i[d * 3 + 1];
        float d2r = ws->g_dc_r[d * 3 + 2], d2i = ws->g_dc_i[d * 3 + 2];
        float p0 = d0r * d0r + d0i * d0i;
        float p1 = d1r * d1r + d1i * d1i;
        float p2 = d2r * d2r + d2i * d2i;
        float c20r = d2r * d0r + d2i * d0i, c20i = d2i * d0r - d2r * d0i;
        float c10r = d1r * d0r + d1i * d0i, c10i = d1i * d0r - d1r * d0i;
        float c21r = d2r * d1r + d2i * d1i, c21i = d2i * d1r - d2r * d1i;
        float pw02 = 0.5f * (p0 + p2) + 1e-4f;
        float pw01 = 0.5f * (p0 + p1) + 1e-4f;
        float pw12 = 0.5f * (p1 + p2) + 1e-4f;
        ws->inv_feat[12 * D + d] = c20r; ws->inv_feat[13 * D + d] = c20i;
        ws->inv_feat[14 * D + d] = c10r; ws->inv_feat[15 * D + d] = c10i;
        ws->inv_feat[16 * D + d] = c21r; ws->inv_feat[17 * D + d] = c21i;
        ws->inv_feat[18 * D + d] = c20r / pw02; ws->inv_feat[19 * D + d] = c20i / pw02;
        ws->inv_feat[20 * D + d] = c10r / pw01; ws->inv_feat[21 * D + d] = c10i / pw01;
        ws->inv_feat[22 * D + d] = c21r / pw12; ws->inv_feat[23 * D + d] = c21i / pw12;

        if (d < D - 1) {
            float n0r = ws->g_dc_r[(d + 1) * 3 + 0], n0i = ws->g_dc_i[(d + 1) * 3 + 0];
            float n2r = ws->g_dc_r[(d + 1) * 3 + 2], n2i = ws->g_dc_i[(d + 1) * 3 + 2];
            ws->inv_feat[24 * D + d] = 0.5f * ((n0r * d0r + n0i * d0i) + (n2r * d2r + n2i * d2i));
            ws->inv_feat[25 * D + d] = 0.5f * ((n0i * d0r - n0r * d0i) + (n2i * d2r - n2r * d2i));
        } else {
            ws->inv_feat[24 * D + d] = 0.0f;
            ws->inv_feat[25 * D + d] = 0.0f;
        }
        for (int c = 0; c < C; ++c) {
            float zr = ws->z_in_r[c * D + d], zi = ws->z_in_i[c * D + d];
            ws->inv_feat[(26 + c) * D + d] = sqrtf(zr * zr + zi * zi);
        }
        for (int k = 0; k < NR_SSB_DCE_CTX_DIM; ++k) {
            ws->inv_feat[(26 + C + k) * D + d] = ctx[k];
        }
    }

    /* 6. DelayInvariantConvNet -> ws->gate_out [2*C + 6][D] */
    real_pw_conv1d(ws->inv_feat, ws->gate_h, blk->gate_in_w, blk->gate_in_b, inv_ch, G, D, 1);
    real_dw_conv1d(ws->gate_h, ws->gate_tmp, blk->gate_dw1_w, blk->gate_dw1_b, G, D, 5, 1);
    real_pw_conv1d(ws->gate_tmp, ws->gate_h2, blk->gate_pw1_w, blk->gate_pw1_b, G, G, D, 1);
    for (int i = 0; i < G * D; ++i) ws->gate_h[i] += ws->gate_h2[i];

    real_dw_conv1d(ws->gate_h, ws->gate_h2, blk->gate_dw2_w, blk->gate_dw2_b, G, D, 3, 2);
    /* Concatenate [h2, mean_pool(h2)] into gate_tmp? Use pw2 split sum to avoid 2*G buffer! */
    float pool[NR_SSB_DCE_MAX_G];
    for (int g = 0; g < G; ++g) {
        float acc = 0.0f;
        for (int d = 0; d < D; ++d) acc += ws->gate_h2[g * D + d];
        pool[g] = acc / (float)D;
    }
    for (int o = 0; o < G; ++o) {
        const float *w_row = blk->gate_pw2_w + o * (2 * G);
        float p_bias = blk->gate_pw2_b[o];
        for (int g = 0; g < G; ++g) p_bias += w_row[G + g] * pool[g];
        for (int d = 0; d < D; ++d) {
            float acc = p_bias;
            for (int g = 0; g < G; ++g) acc += w_row[g] * ws->gate_h2[g * D + d];
            ws->gate_tmp[o * D + d] = dce_lrelu(acc);
        }
    }
    for (int i = 0; i < G * D; ++i) ws->gate_h[i] += ws->gate_tmp[i];
    real_pw_conv1d(ws->gate_h, ws->gate_out, blk->gate_out_w, blk->gate_out_b, G, 2 * C + 6, D, 0);

    /* 7. Complex pointwise mixing (C -> C) * U(1) Wiener gate -> Z_next */
    for (int c = 0; c < C; ++c) {
        const float *wr = blk->pw_wr + c * C;
        const float *wi = blk->pw_wi + c * C;
        for (int d = 0; d < D; ++d) {
            float mr = 0.0f, mi = 0.0f;
            for (int k = 0; k < C; ++k) {
                float xr = ws->z_conv_r[k * D + d];
                float xi = ws->z_conv_i[k * D + d];
                mr += wr[k] * xr - wi[k] * xi;
                mi += wi[k] * xr + wr[k] * xi;
            }
            float gr = 1.0f + tanhf(ws->gate_out[c * D + d]);
            float gi = 0.5f * tanhf(ws->gate_out[(C + c) * D + d]);
            int idx = c * D + d;
            ws->z_r[idx] = ws->z_in_r[idx] + (gr * mr - gi * mi);
            ws->z_i[idx] = ws->z_in_i[idx] + (gr * mi + gi * mr);
        }
    }

    /* 8. Direct shrinkage gate on g_dc + out_proj(Z_next) -> g_cur */
    for (int d = 0; d < D; ++d) {
        for (int s = 0; s < 3; ++s) {
            float sr = 1.0f + 0.5f * tanhf(ws->gate_out[(2 * C + s) * D + d]);
            float si = 0.25f * tanhf(ws->gate_out[(2 * C + 3 + s) * D + d]);
            float dr = ws->g_dc_r[d * 3 + s], di = ws->g_dc_i[d * 3 + s];
            float gdr = sr * dr - si * di;
            float gdi = sr * di + si * dr;

            const float *wr = blk->out_wr + s * C;
            const float *wi = blk->out_wi + s * C;
            float or_v = 0.0f, oi_v = 0.0f;
            for (int c = 0; c < C; ++c) {
                float zr = ws->z_r[c * D + d], zi = ws->z_i[c * D + d];
                or_v += wr[c] * zr - wi[c] * zi;
                oi_v += wi[c] * zr + wr[c] * zi;
            }
            ws->g_cur_r[d * 3 + s] = gdr + or_v;
            ws->g_cur_i[d * 3 + s] = gdi + oi_v;
        }
    }
}

/* =========================================================================
 * Core Float32 Inference Entry Point
 * ========================================================================= */

int nr_ssb_delay_ce_estimate_from_pilots(
    const nr_ssb_delay_ce_model_t *model,
    nr_ssb_delay_ce_workspace_t *ws,
    const float rp_re[NR_SSB_DCE_NPILOTS],
    const float rp_im[NR_SSB_DCE_NPILOTS],
    uint16_t pci,
    float h_out_re[NR_SSB_DCE_GRID_SIZE],
    float h_out_im[NR_SSB_DCE_GRID_SIZE]
) {
    if (!model || !model->blob || !ws || !rp_re || !rp_im || !h_out_re || !h_out_im) {
        return -1;
    }

    const int D = (int)model->D;
    const int r0 = (int)model->r0;
    const int r1 = (int)model->r1;
    const int C = (int)model->d_latent;
    const float n_fft_f = (float)model->n_fft;

    /* 1. Exact RMS pilot power normalization */
    float p_sum = 0.0f;
    for (int i = 0; i < NR_SSB_DCE_NPILOTS; ++i) {
        p_sum += rp_re[i] * rp_re[i] + rp_im[i] * rp_im[i];
    }
    const float rms = sqrtf(p_sum / (float)NR_SSB_DCE_NPILOTS + 1e-12f);
    const float inv_rms = 1.0f / rms;
    for (int i = 0; i < NR_SSB_DCE_NPILOTS; ++i) {
        ws->rp_norm_r[i] = rp_re[i] * inv_rms;
        ws->rp_norm_i[i] = rp_im[i] * inv_rms;
    }

    /* 2. Hann-windowed 128-pt IFFT noise-tail variance */
    memset(ws->fft128_r, 0, sizeof(ws->fft128_r));
    memset(ws->fft128_i, 0, sizeof(ws->fft128_i));
    for (int i = 0; i < 60; ++i) {
        ws->fft128_r[i] = ws->rp_norm_r[i] * model->hann_win[i];
        ws->fft128_i[i] = ws->rp_norm_i[i] * model->hann_win[i];
    }
    dce_ifft_unnorm_pow2(ws->fft128_r, ws->fft128_i, 128);
    float n0 = 0.0f;
    for (int k = 45; k < 110; ++k) {
        n0 += ws->fft128_r[k] * ws->fft128_r[k] + ws->fft128_i[k] * ws->fft128_i[k];
    }
    n0 /= 65.0f;

    memset(ws->fft128_r, 0, sizeof(ws->fft128_r));
    memset(ws->fft128_i, 0, sizeof(ws->fft128_i));
    for (int i = 0; i < 60; ++i) {
        ws->fft128_r[i] = ws->rp_norm_r[84 + i] * model->hann_win[i];
        ws->fft128_i[i] = ws->rp_norm_i[84 + i] * model->hann_win[i];
    }
    dce_ifft_unnorm_pow2(ws->fft128_r, ws->fft128_i, 128);
    float n2 = 0.0f;
    for (int k = 45; k < 110; ++k) {
        n2 += ws->fft128_r[k] * ws->fft128_r[k] + ws->fft128_i[k] * ws->fft128_i[k];
    }
    n2 /= 65.0f;
    float noise_hat = 0.5f * (n0 + n2);
    if (noise_hat < 1e-6f) noise_hat = 1e-6f;

    /* 3. 3-symbol 144-pilot 256-pt bounded-CFO coherent periodogram */
    memset(ws->z0_r, 0, sizeof(ws->z0_r)); memset(ws->z0_i, 0, sizeof(ws->z0_i));
    memset(ws->z1_r, 0, sizeof(ws->z1_r)); memset(ws->z1_i, 0, sizeof(ws->z1_i));
    memset(ws->z2_r, 0, sizeof(ws->z2_r)); memset(ws->z2_i, 0, sizeof(ws->z2_i));
    for (int i = 0; i < 60; ++i) {
        ws->z0_r[i] = ws->rp_norm_r[i];      ws->z0_i[i] = ws->rp_norm_i[i];
        ws->z2_r[i] = ws->rp_norm_r[84 + i]; ws->z2_i[i] = ws->rp_norm_i[84 + i];
    }
    for (int i = 0; i < 12; ++i) {
        ws->z1_r[i]      = ws->rp_norm_r[60 + i]; ws->z1_i[i]      = ws->rp_norm_i[60 + i];
        ws->z1_r[48 + i] = ws->rp_norm_r[72 + i]; ws->z1_i[48 + i] = ws->rp_norm_i[72 + i];
    }
    dce_ifft_unnorm_pow2(ws->z0_r, ws->z0_i, 256);
    dce_ifft_unnorm_pow2(ws->z1_r, ws->z1_i, 256);
    dce_ifft_unnorm_pow2(ws->z2_r, ws->z2_i, 256);

    static const float om_deg[5] = {-16.0f, -8.0f, 0.0f, 8.0f, 16.0f};
    float ph_r[5], ph_i[5];
    for (int h = 0; h < 5; ++h) {
        float ang = om_deg[h] * ((float)M_PI / 180.0f);
        ph_r[h] = cosf(ang);
        ph_i[h] = sinf(ang);
    }

    float p_sub[NR_SSB_DCE_SEARCH_BINS];
    int best_om[NR_SSB_DCE_SEARCH_BINS];
    for (int bi = 0; bi < NR_SSB_DCE_SEARCH_BINS; ++bi) {
        int idx = (bi < 17) ? (239 + bi) : (bi - 17);
        float z0r = ws->z0_r[idx], z0i = ws->z0_i[idx];
        float z1r = ws->z1_r[idx], z1i = ws->z1_i[idx];
        float z2r = ws->z2_r[idx], z2i = ws->z2_i[idx];
        float bp = -1.0f;
        int bom = 0;
        for (int h = 0; h < 5; ++h) {
            float pr = ph_r[h], pi = ph_i[h];
            /* z0*ph + z1 + z2*conj(ph) */
            float sr = (z0r * pr - z0i * pi) + z1r + (z2r * pr + z2i * pi);
            float si = (z0r * pi + z0i * pr) + z1i + (z2i * pr - z2r * pi);
            float pw = sr * sr + si * si;
            if (pw > bp) {
                bp = pw;
                bom = h;
            }
        }
        p_sub[bi] = bp;
        best_om[bi] = bom;
    }

    int best = 0;
    float peak_val = p_sub[0];
    float p_tot_sub = 0.0f;
    for (int bi = 0; bi < NR_SSB_DCE_SEARCH_BINS; ++bi) {
        p_tot_sub += p_sub[bi];
        if (p_sub[bi] > peak_val) {
            peak_val = p_sub[bi];
            best = bi;
        }
    }
    int idx_b = (best < 17) ? (239 + best) : (best - 17);
    int idx_m = (idx_b - 1) & 255;
    int idx_p = (idx_b + 1) & 255;
    float wpr = ph_r[best_om[best]], wpi = ph_i[best_om[best]];

    int n3[3] = {idx_m, idx_b, idx_p};
    float y3[3];
    for (int t = 0; t < 3; ++t) {
        int ii = n3[t];
        float sr = (ws->z0_r[ii] * wpr - ws->z0_i[ii] * wpi) + ws->z1_r[ii] + (ws->z2_r[ii] * wpr + ws->z2_i[ii] * wpi);
        float si = (ws->z0_r[ii] * wpi + ws->z0_i[ii] * wpr) + ws->z1_i[ii] + (ws->z2_i[ii] * wpr - ws->z2_r[ii] * wpi);
        float pw = sr * sr + si * si;
        y3[t] = logf((pw > 1e-12f) ? pw : 1e-12f);
    }
    float denom = y3[0] - 2.0f * y3[1] + y3[2];
    if (denom >= -1e-6f) denom = -1e-6f;
    float delta = dce_clamp(0.5f * (y3[0] - y3[2]) / denom, -0.5f, 0.5f);
    float tau_peak = ((float)best - 17.0f + delta) * 0.5f;

    float z0br = ws->z0_r[idx_b], z0bi = ws->z0_i[idx_b];
    float z2br = ws->z2_r[idx_b], z2bi = ws->z2_i[idx_b];
    float cx_r = z2br * z0br + z2bi * z0bi;
    float cx_i = z2bi * z0br - z2br * z0bi;
    float omega_t_peak = 0.5f * atan2f(cx_i, cx_r + 1e-12f);

    /* 4. 12-dim strictly U(1)- & R_+-invariant global context */
    float p_sum_s = p_tot_sub + 1e-6f;
    float p_mean_s = p_tot_sub / (float)NR_SSB_DCE_SEARCH_BINS + 1e-6f;
    float pk_pow = 0.5f * ((z0br * z0br + z0bi * z0bi) + (z2br * z2br + z2bi * z2bi)) + 1e-6f;
    float peak_coh = dce_clamp(sqrtf(cx_r * cx_r + cx_i * cx_i) / pk_pow, 0.0f, 1.0f);

    float top3_e = 0.0f, neg_e = 0.0f, mean_pos = 0.0f;
    for (int bi = 0; bi < NR_SSB_DCE_SEARCH_BINS; ++bi) {
        if (abs(bi - best) <= 1) top3_e += p_sub[bi];
        if (bi < 17) neg_e += p_sub[bi];
        mean_pos += (p_sub[bi] / p_sum_s) * (float)bi;
    }
    float dvar = 0.0f;
    for (int bi = 0; bi < NR_SSB_DCE_SEARCH_BINS; ++bi) {
        float df = (float)bi - mean_pos;
        dvar += (p_sub[bi] / p_sum_s) * (df * df);
    }
    float delay_spread_proxy = sqrtf((dvar > 0.0f) ? dvar : 0.0f) / 10.0f;

    /* Lag-4 frequency & lag-2 temporal correlations */
    static const int seg_s[4] = {0, 60, 72, 84};
    static const int seg_n[4] = {60, 12, 12, 60};
    float cf_r = 0.0f, cf_i = 0.0f, pf = 0.0f;
    for (int g = 0; g < 4; ++g) {
        int bs = seg_s[g], nn = seg_n[g];
        for (int i = 0; i < nn - 1; ++i) {
            float ar = ws->rp_norm_r[bs + i + 1], ai = ws->rp_norm_i[bs + i + 1];
            float br = ws->rp_norm_r[bs + i],     bi = ws->rp_norm_i[bs + i];
            cf_r += ar * br + ai * bi;
            cf_i += ai * br - ar * bi;
            pf += (ar * ar + ai * ai) + (br * br + bi * bi);
        }
    }
    float lag4_cf = dce_clamp(sqrtf(cf_r * cf_r + cf_i * cf_i) / (0.5f * pf + 1e-8f), 0.0f, 1.0f);

    float ct_r = 0.0f, ct_i = 0.0f, pt = 0.0f;
    for (int i = 0; i < 60; ++i) {
        float ar = ws->rp_norm_r[84 + i], ai = ws->rp_norm_i[84 + i];
        float br = ws->rp_norm_r[i],      bi = ws->rp_norm_i[i];
        ct_r += ar * br + ai * bi;
        ct_i += ai * br - ar * bi;
        pt += (ar * ar + ai * ai) + (br * br + bi * bi);
    }
    float lag2_ct = dce_clamp(sqrtf(ct_r * ct_r + ct_i * ct_i) / (0.5f * pt + 1e-8f), 0.0f, 1.0f);

    float sig_proxy = 1.0f - noise_hat;
    if (sig_proxy < 1e-4f) sig_proxy = 1e-4f;
    float ctx[NR_SSB_DCE_CTX_DIM];
    ctx[0]  = logf(noise_hat + 1e-6f);
    ctx[1]  = logf(sig_proxy / (noise_hat + 1e-6f));
    ctx[2]  = logf(peak_val / p_mean_s + 1e-6f);
    ctx[3]  = logf(peak_val / (144.0f * noise_hat + 1e-6f) + 1e-6f);
    ctx[4]  = peak_coh;
    ctx[5]  = tau_peak / 8.0f;
    ctx[6]  = omega_t_peak / 0.3f;
    ctx[7]  = top3_e / p_sum_s;
    ctx[8]  = delay_spread_proxy;
    ctx[9]  = neg_e / p_sum_s;
    ctx[10] = lag4_cf;
    ctx[11] = lag2_ct;

    /* 5. Soft-gated coherent pilot derotation */
    float align_raw[2];
    mlp_12_24_out(ctx, model->align0_w, model->align0_b, model->align2_w, model->align2_b, align_raw, 2);
    float tau_eff = dce_sigmoid(align_raw[0]) * tau_peak;
    float omega_eff = dce_sigmoid(align_raw[1]) * omega_t_peak;

    const float two_pi_tau = (2.0f * (float)M_PI / n_fft_f) * tau_eff;
    for (int i = 0; i < 60; ++i) {
        float k_rel = 4.0f * (float)i;
        float ph0 = two_pi_tau * k_rel + omega_eff;
        float c0 = cosf(ph0), s0 = sinf(ph0);
        ws->rp_al_r[i] = ws->rp_norm_r[i] * c0 - ws->rp_norm_i[i] * s0;
        ws->rp_al_i[i] = ws->rp_norm_r[i] * s0 + ws->rp_norm_i[i] * c0;

        float ph2 = two_pi_tau * k_rel - omega_eff;
        float c2 = cosf(ph2), s2 = sinf(ph2);
        ws->rp_al_r[84 + i] = ws->rp_norm_r[84 + i] * c2 - ws->rp_norm_i[84 + i] * s2;
        ws->rp_al_i[84 + i] = ws->rp_norm_r[84 + i] * s2 + ws->rp_norm_i[84 + i] * c2;
    }
    for (int i = 0; i < 24; ++i) {
        float k_rel = (i < 12) ? (4.0f * (float)i) : (4.0f * (float)(48 + i - 12));
        float ph1 = two_pi_tau * k_rel;
        float c1 = cosf(ph1), s1 = sinf(ph1);
        ws->rp_al_r[60 + i] = ws->rp_norm_r[60 + i] * c1 - ws->rp_norm_i[60 + i] * s1;
        ws->rp_al_i[60 + i] = ws->rp_norm_r[60 + i] * s1 + ws->rp_norm_i[60 + i] * c1;
    }

    /* 6. Exact v-invariant matched-filter projection & precomputed eigen coefficients */
    for (int d = 0; d < D; ++d) {
        const float *f0r = model->F0_adj_r + d * 60;
        const float *f0i = model->F0_adj_i + d * 60;
        float a0r = 0.0f, a0i = 0.0f, a2r = 0.0f, a2i = 0.0f;
        for (int i = 0; i < 60; ++i) {
            float fr = f0r[i], fi = f0i[i];
            a0r += fr * ws->rp_al_r[i]      - fi * ws->rp_al_i[i];
            a0i += fi * ws->rp_al_r[i]      + fr * ws->rp_al_i[i];
            a2r += fr * ws->rp_al_r[84 + i] - fi * ws->rp_al_i[84 + i];
            a2i += fi * ws->rp_al_r[84 + i] + fr * ws->rp_al_i[84 + i];
        }
        ws->g_mf_r[d * 3 + 0] = a0r; ws->g_mf_i[d * 3 + 0] = a0i;
        ws->g_mf_r[d * 3 + 2] = a2r; ws->g_mf_i[d * 3 + 2] = a2i;

        const float *f1r = model->F1_adj_r + d * 24;
        const float *f1i = model->F1_adj_i + d * 24;
        float a1r = 0.0f, a1i = 0.0f;
        for (int i = 0; i < 24; ++i) {
            float fr = f1r[i], fi = f1i[i];
            a1r += fr * ws->rp_al_r[60 + i] - fi * ws->rp_al_i[60 + i];
            a1i += fi * ws->rp_al_r[60 + i] + fr * ws->rp_al_i[60 + i];
        }
        ws->g_mf_r[d * 3 + 1] = a1r; ws->g_mf_i[d * 3 + 1] = a1i;
    }

    float tmp_sr[NR_SSB_DCE_MAX_D], tmp_si[NR_SSB_DCE_MAX_D];
    for (int d = 0; d < D; ++d) { tmp_sr[d] = ws->g_mf_r[d * 3 + 0]; tmp_si[d] = ws->g_mf_i[d * 3 + 0]; }
    proj_to_eig(tmp_sr, tmp_si, model->Q0_r_re, model->Q0_r_im, D, r0, ws->eig_mf0_r, ws->eig_mf0_i);
    for (int d = 0; d < D; ++d) { tmp_sr[d] = ws->g_mf_r[d * 3 + 1]; tmp_si[d] = ws->g_mf_i[d * 3 + 1]; }
    proj_to_eig(tmp_sr, tmp_si, model->Q1_r_re, model->Q1_r_im, D, r1, ws->eig_mf1_r, ws->eig_mf1_i);
    for (int d = 0; d < D; ++d) { tmp_sr[d] = ws->g_mf_r[d * 3 + 2]; tmp_si[d] = ws->g_mf_i[d * 3 + 2]; }
    proj_to_eig(tmp_sr, tmp_si, model->Q0_r_re, model->Q0_r_im, D, r0, ws->eig_mf2_r, ws->eig_mf2_i);

    /* 7. Initial closed-form SNR-adaptive low-rank HQS solve & latent stem */
    float init_raw[2];
    mlp_12_24_out(ctx, model->init_mu0_w, model->init_mu0_b, model->init_mu2_w, model->init_mu2_b, init_raw, 2);
    float n_clamped = (noise_hat > 1e-4f) ? noise_hat : 1e-4f;
    float mu0_init = dce_softplus(init_raw[0]) * n_clamped + 1e-4f;
    float mu1_init = dce_softplus(init_raw[1]) * n_clamped + 1e-4f;
    fast_init_hqs(model, ws, mu0_init, mu1_init);

    for (int c = 0; c < C; ++c) {
        const float *wr = model->stem_wr + c * 6;
        const float *wi = model->stem_wi + c * 6;
        for (int d = 0; d < D; ++d) {
            float xr[6] = {
                ws->g_mf_r[d * 3 + 0], ws->g_mf_r[d * 3 + 1], ws->g_mf_r[d * 3 + 2],
                ws->g_cur_r[d * 3 + 0], ws->g_cur_r[d * 3 + 1], ws->g_cur_r[d * 3 + 2]
            };
            float xi[6] = {
                ws->g_mf_i[d * 3 + 0], ws->g_mf_i[d * 3 + 1], ws->g_mf_i[d * 3 + 2],
                ws->g_cur_i[d * 3 + 0], ws->g_cur_i[d * 3 + 1], ws->g_cur_i[d * 3 + 2]
            };
            float yr = 0.0f, yi = 0.0f;
            for (int k = 0; k < 6; ++k) {
                yr += wr[k] * xr[k] - wi[k] * xi[k];
                yi += wi[k] * xr[k] + wr[k] * xi[k];
            }
            ws->z_r[c * D + d] = yr;
            ws->z_i[c * D + d] = yi;
        }
    }

    /* 8. Iterative U1WienerDC refinement blocks */
    for (uint32_t l = 0; l < model->num_layers; ++l) {
        run_u1_wiener_dc_block(model, &model->blocks[l], ws, ctx, noise_hat);
    }

    /* 9. Exact v-dependent synthesis, phase re-rotation, and RMS rescaling (symbol-major out) */
    const int v = (int)(pci % 4u);
    const float *fs_r = model->F_syn_re + (size_t)v * 240u * (size_t)D;
    const float *fs_i = model->F_syn_im + (size_t)v * 240u * (size_t)D;
    const float neg_two_pi_tau = (-2.0f * (float)M_PI / n_fft_f) * tau_eff;

    for (int k = 0; k < NR_SSB_DCE_NSC; ++k) {
        const float *fr_row = fs_r + k * D;
        const float *fi_row = fs_i + k * D;
        float k_rel = (float)k - (float)v;
        float ph_k = neg_two_pi_tau * k_rel;
        for (int m = 0; m < NR_SSB_DCE_NSYM; ++m) {
            float hr = 0.0f, hi = 0.0f;
            for (int d = 0; d < D; ++d) {
                float fr = fr_row[d], fi = fi_row[d];
                float gr = ws->g_cur_r[d * 3 + m], gi = ws->g_cur_i[d * 3 + m];
                hr += fr * gr - fi * gi;
                hi += fr * gi + fi * gr;
            }
            float ph = ph_k + omega_eff * ((float)m - 1.0f);
            float cp = cosf(ph), sp = sinf(ph);
            int dst = m * NR_SSB_DCE_NSC + k;
            h_out_re[dst] = (hr * cp - hi * sp) * rms;
            h_out_im[dst] = (hr * sp + hi * cp) * rms;
        }
    }
    return 0;
}

/* =========================================================================
 * OAI c16_t 3-Symbol SSB Wrapper
 * ========================================================================= */

int nr_ssb_delay_ce_estimate_ssb_c16(
    const nr_ssb_delay_ce_model_t *model,
    nr_ssb_delay_ce_workspace_t *ws,
    const nr_ssb_dce_c16_t *const rx_ssb_sym[3],
    uint16_t pci,
    uint8_t ibar_ssb,
    float out_scale,
    nr_ssb_dce_c16_t *const dl_ch_est[3]
) {
    if (!model || !ws || !rx_ssb_sym || !dl_ch_est) return -1;
    for (int m = 0; m < 3; ++m) {
        if (!rx_ssb_sym[m] || !dl_ch_est[m]) return -2;
    }

    float dmrs_re[NR_SSB_DCE_NPILOTS], dmrs_im[NR_SSB_DCE_NPILOTS];
    nr_ssb_dce_generate_pbch_dmrs(pci, ibar_ssb, dmrs_re, dmrs_im);

    const int v = (int)(pci % 4u);
    float rp_re[NR_SSB_DCE_NPILOTS], rp_im[NR_SSB_DCE_NPILOTS];
    int p_idx = 0;

    for (int i = 0; i < 60; ++i, ++p_idx) {
        nr_ssb_dce_c16_t y = rx_ssb_sym[0][4 * i + v];
        float yr = (float)y.r, yi = (float)y.i;
        rp_re[p_idx] = yr * dmrs_re[p_idx] + yi * dmrs_im[p_idx];
        rp_im[p_idx] = yi * dmrs_re[p_idx] - yr * dmrs_im[p_idx];
    }
    for (int i = 0; i < 12; ++i, ++p_idx) {
        nr_ssb_dce_c16_t y = rx_ssb_sym[1][4 * i + v];
        float yr = (float)y.r, yi = (float)y.i;
        rp_re[p_idx] = yr * dmrs_re[p_idx] + yi * dmrs_im[p_idx];
        rp_im[p_idx] = yi * dmrs_re[p_idx] - yr * dmrs_im[p_idx];
    }
    for (int i = 0; i < 12; ++i, ++p_idx) {
        nr_ssb_dce_c16_t y = rx_ssb_sym[1][192 + 4 * i + v];
        float yr = (float)y.r, yi = (float)y.i;
        rp_re[p_idx] = yr * dmrs_re[p_idx] + yi * dmrs_im[p_idx];
        rp_im[p_idx] = yi * dmrs_re[p_idx] - yr * dmrs_im[p_idx];
    }
    for (int i = 0; i < 60; ++i, ++p_idx) {
        nr_ssb_dce_c16_t y = rx_ssb_sym[2][4 * i + v];
        float yr = (float)y.r, yi = (float)y.i;
        rp_re[p_idx] = yr * dmrs_re[p_idx] + yi * dmrs_im[p_idx];
        rp_im[p_idx] = yi * dmrs_re[p_idx] - yr * dmrs_im[p_idx];
    }

    float h_re[NR_SSB_DCE_GRID_SIZE], h_im[NR_SSB_DCE_GRID_SIZE];
    int rc = nr_ssb_delay_ce_estimate_from_pilots(model, ws, rp_re, rp_im, pci, h_re, h_im);
    if (rc != 0) return rc;

    for (int m = 0; m < 3; ++m) {
        for (int k = 0; k < NR_SSB_DCE_NSC; ++k) {
            int idx = m * NR_SSB_DCE_NSC + k;
            dl_ch_est[m][k].r = dce_float_to_s16_sat(h_re[idx] * out_scale);
            dl_ch_est[m][k].i = dce_float_to_s16_sat(h_im[idx] * out_scale);
        }
    }
    return 0;
}
