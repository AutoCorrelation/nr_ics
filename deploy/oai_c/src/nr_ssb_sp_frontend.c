#include "nr_ssb_ce_oai.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define NR_TWO_PI 6.28318530717958647692

/* --------------------------------------------------------------------------
 * Internal helpers
 * -------------------------------------------------------------------------- */

static double clamp_d(double x, double lo, double hi)
{
    if (x < lo) {
        return lo;
    }
    if (x > hi) {
        return hi;
    }
    return x;
}

static size_t kl_to_canonical_576(uint8_t k, uint8_t l)
{
    if (l == 1U) {
        return (size_t)k;
    }
    if (l == 2U) {
        if (k < NR_SSB_L2_LO_END) {
            return 240U + (size_t)k;
        }
        return 288U + (size_t)(k - NR_SSB_L2_HI_START);
    }
    /* l == 3 */
    return 336U + (size_t)k;
}

static int16_t sat_f32_to_i16(float val)
{
    long rounded;
    if (isnan(val)) {
        return 0;
    }
    if (val >= 32767.0f) {
        return 32767;
    }
    if (val <= -32768.0f) {
        return -32768;
    }
    rounded = lrintf(val);
    if (rounded > 32767L) {
        return 32767;
    }
    if (rounded < -32768L) {
        return -32768;
    }
    return (int16_t)rounded;
}

static void dft_smooth_symbol(
    const nr_cf32_t *z_60,
    int              l_pos,
    int              l_neg,
    uint8_t          v,
    nr_cf32_t       *h_dft_240_out)
{
    nr_cf32_t g_60[NR_SSB_COMB4_LEN];
    nr_cf32_t g_240[NR_SSB_SC];
    int n;

    nr_ssb_ifft60_c32(z_60, g_60);
    memset(g_240, 0, sizeof(g_240));

    for (n = -l_neg; n < l_pos; ++n) {
        int n_mod_60 = ((n % NR_SSB_COMB4_LEN) + NR_SSB_COMB4_LEN) % NR_SSB_COMB4_LEN;
        int n_mod_240 = ((n % NR_SSB_SC) + NR_SSB_SC) % NR_SSB_SC;
        double phi = (NR_TWO_PI * (double)v / (double)NR_SSB_SC) * (double)n;
        double vr = cos(phi);
        double vi = sin(phi);
        double gr = (double)g_60[n_mod_60].r;
        double gi = (double)g_60[n_mod_60].i;

        g_240[n_mod_240].r = (float)(gr * vr - gi * vi);
        g_240[n_mod_240].i = (float)(gr * vi + gi * vr);
    }

    nr_ssb_fft240_c32(g_240, h_dft_240_out);
}

static void interp_comb4_segment_1d(
    const uint8_t *k_pilots,
    const double  *h_pilots_r,
    const double  *h_pilots_i,
    size_t         n_pilots,
    uint16_t       k_start,
    uint16_t       k_end,
    double         inv_scale,
    float         *out_re,
    float         *out_im)
{
    uint16_t k;
    uint16_t k0 = (uint16_t)k_pilots[0];
    uint16_t k_last = (uint16_t)k_pilots[n_pilots - 1U];

    for (k = k_start; k < k_end; ++k) {
        double vr;
        double vi;
        size_t out_idx = (size_t)(k - k_start);

        if (k <= k0) {
            vr = h_pilots_r[0];
            vi = h_pilots_i[0];
        } else if (k >= k_last) {
            vr = h_pilots_r[n_pilots - 1U];
            vi = h_pilots_i[n_pilots - 1U];
        } else {
            size_t j = (size_t)((k - k0) / 4U);
            double t = (double)(k - (uint16_t)k_pilots[j]) / 4.0;
            vr = h_pilots_r[j] + t * (h_pilots_r[j + 1U] - h_pilots_r[j]);
            vi = h_pilots_i[j] + t * (h_pilots_i[j + 1U] - h_pilots_i[j]);
        }

        out_re[out_idx] = (float)(vr * inv_scale);
        out_im[out_idx] = (float)(vi * inv_scale);
    }
}

/* --------------------------------------------------------------------------
 * Public API
 * -------------------------------------------------------------------------- */

nr_ssb_sp_frontend_cfg_t nr_ssb_sp_frontend_default_cfg(void)
{
    nr_ssb_sp_frontend_cfg_t cfg = {
        13,    /* l_pos */
        12,    /* l_neg */
        0.90f, /* tau_low */
        0.25f, /* tau_gate */
        0.15f, /* omega_f_max */
        0.25f, /* dphi_t_max */
        1e-8f  /* eps */
    };
    return cfg;
}

int nr_ssb_sp_frontend_run(
    const nr_cf32_t               *rx_pbch_3x240,
    uint16_t                       pci,
    uint8_t                        i_bar_ssb,
    const nr_ssb_sp_frontend_cfg_t *cfg,
    const float                   *mu_sp_4,
    const float                   *inv_std_sp_4,
    nr_ssb_sp_frontend_out_t      *out,
    nr_ssb_ce_workspace_t         *ws)
{
    nr_ssb_sp_frontend_cfg_t conf;
    int rc;
    uint8_t v;
    double eps_d;

    double h_tilde_ls_r[NR_SSB_DMRS_RE];
    double h_tilde_ls_i[NR_SSB_DMRS_RE];
    double h_ls_sym1_r[NR_SSB_COMB4_LEN];
    double h_ls_sym1_i[NR_SSB_COMB4_LEN];
    double h_ls_sym3_r[NR_SSB_COMB4_LEN];
    double h_ls_sym3_i[NR_SSB_COMB4_LEN];
    double h_ls_l2_lo_r[12];
    double h_ls_l2_lo_i[12];
    double h_ls_l2_hi_r[12];
    double h_ls_l2_hi_i[12];

    double h_tilde_a_r[NR_SSB_DMRS_RE];
    double h_tilde_a_i[NR_SSB_DMRS_RE];

    nr_cf32_t z_1[NR_SSB_COMB4_LEN];
    nr_cf32_t z_2[NR_SSB_COMB4_LEN];
    nr_cf32_t z_3[NR_SSB_COMB4_LEN];
    nr_cf32_t h_dft_sym1[NR_SSB_SC];
    nr_cf32_t h_dft_sym2[NR_SSB_SC];
    nr_cf32_t h_dft_sym3[NR_SSB_SC];

    double sum_sq;
    double rms;
    double s;
    double inv_s;
    double sum_d123_raw;
    double sigma_n_pre;
    double r_f_r;
    double r_f_i;
    double r_t13_r;
    double r_t13_i;
    double omega_f_raw;
    double dphi_t_raw;
    double alpha_conf;
    double omega_f;
    double dphi_t;

    double sum_est13;
    double sum_est123;
    double mean_est13;
    double mean_est123;
    double sigma_n;
    double r_f32_r;
    double r_f32_i;
    double e_pair32;
    double z0;
    double z1;
    double z2;
    double z3;
    double denom_32;
    double rho_f32;
    double num_z0;

    size_t p;
    size_t m;
    size_t i;

    if (rx_pbch_3x240 == NULL || out == NULL || ws == NULL) {
        return NR_SSB_CE_ERR_NULL_PTR;
    }
    if (pci > 1007U || i_bar_ssb > 7U) {
        return NR_SSB_CE_ERR_BAD_ARG;
    }

    conf = (cfg != NULL) ? *cfg : nr_ssb_sp_frontend_default_cfg();
    if (conf.l_pos <= 0 || conf.l_neg < 0 || (conf.l_pos + conf.l_neg) > NR_SSB_COMB4_LEN) {
        return NR_SSB_CE_ERR_BAD_ARG;
    }
    if (!isfinite(conf.tau_low) || conf.tau_low <= 0.0f ||
        !isfinite(conf.tau_gate) || conf.tau_gate <= 0.0f ||
        !isfinite(conf.omega_f_max) || conf.omega_f_max < 0.0f ||
        !isfinite(conf.dphi_t_max) || conf.dphi_t_max < 0.0f ||
        !isfinite(conf.eps) || conf.eps <= 0.0f) {
        return NR_SSB_CE_ERR_BAD_ARG;
    }

    rc = nr_ssb_gen_pbch_dmrs(pci, i_bar_ssb, ws->dmrs_conj, ws->k_p, ws->l_p);
    if (rc != NR_SSB_CE_OK) {
        return rc;
    }

    v = (uint8_t)(pci % 4U);
    eps_d = (double)conf.eps;

    /* Step 1: Comb-4 LS extraction & rms_only normalization (strictly 144 REs) */
    sum_sq = 0.0;
    for (p = 0U; p < NR_SSB_DMRS_RE; ++p) {
        size_t sym_offset = (size_t)(ws->l_p[p] - 1U) * NR_SSB_SC + (size_t)ws->k_p[p];
        double rxr = (double)rx_pbch_3x240[sym_offset].r;
        double rxi = (double)rx_pbch_3x240[sym_offset].i;
        double dcr = (double)ws->dmrs_conj[p].r;
        double dci = (double)ws->dmrs_conj[p].i;
        double hr = rxr * dcr - rxi * dci;
        double hi = rxr * dci + rxi * dcr;
        h_tilde_ls_r[p] = hr;
        h_tilde_ls_i[p] = hi;
        sum_sq += hr * hr + hi * hi;
    }

    rms = sqrt(sum_sq / (double)NR_SSB_DMRS_RE);
    s = (rms > eps_d) ? rms : eps_d;
    inv_s = 1.0 / s;

    for (p = 0U; p < NR_SSB_DMRS_RE; ++p) {
        uint8_t kp = ws->k_p[p];
        uint8_t lp = ws->l_p[p];
        size_t mp = (size_t)((kp - v) / 4U);
        double hr = h_tilde_ls_r[p] * inv_s;
        double hi = h_tilde_ls_i[p] * inv_s;
        h_tilde_ls_r[p] = hr;
        h_tilde_ls_i[p] = hi;

        if (lp == 1U) {
            h_ls_sym1_r[mp] = hr;
            h_ls_sym1_i[mp] = hi;
        } else if (lp == 2U) {
            if (kp < NR_SSB_L2_LO_END) {
                h_ls_l2_lo_r[mp] = hr;
                h_ls_l2_lo_i[mp] = hi;
            } else {
                h_ls_l2_hi_r[mp - NR_SSB_L2_GAP_M_END] = hr;
                h_ls_l2_hi_i[mp - NR_SSB_L2_GAP_M_END] = hi;
            }
        } else {
            h_ls_sym3_r[mp] = hr;
            h_ls_sym3_i[mp] = hi;
        }
    }

    /* Step 2a: Acyclic pre-alignment noise variance on l=2 outer 24 subcarriers */
    sum_d123_raw = 0.0;
    for (p = 0U; p < NR_SSB_DMRS_RE; ++p) {
        if (ws->l_p[p] == 2U) {
            size_t mp = (size_t)((ws->k_p[p] - v) / 4U);
            double dr = h_tilde_ls_r[p] - 0.5 * (h_ls_sym1_r[mp] + h_ls_sym3_r[mp]);
            double di = h_tilde_ls_i[p] - 0.5 * (h_ls_sym1_i[mp] + h_ls_sym3_i[mp]);
            sum_d123_raw += (dr * dr + di * di) / 1.5;
        }
    }
    sigma_n_pre = sum_d123_raw / 24.0;
    if (sigma_n_pre < eps_d) {
        sigma_n_pre = eps_d;
    }

    /* Step 2b: Blind phase slopes & confidence gating (140 non-gap-crossing pairs) */
    r_f_r = 0.0;
    r_f_i = 0.0;
    for (m = 0U; m < 59U; ++m) {
        r_f_r += h_ls_sym1_r[m + 1U] * h_ls_sym1_r[m] + h_ls_sym1_i[m + 1U] * h_ls_sym1_i[m];
        r_f_i += h_ls_sym1_i[m + 1U] * h_ls_sym1_r[m] - h_ls_sym1_r[m + 1U] * h_ls_sym1_i[m];

        r_f_r += h_ls_sym3_r[m + 1U] * h_ls_sym3_r[m] + h_ls_sym3_i[m + 1U] * h_ls_sym3_i[m];
        r_f_i += h_ls_sym3_i[m + 1U] * h_ls_sym3_r[m] - h_ls_sym3_r[m + 1U] * h_ls_sym3_i[m];
    }
    for (m = 0U; m < 11U; ++m) {
        r_f_r += h_ls_l2_lo_r[m + 1U] * h_ls_l2_lo_r[m] + h_ls_l2_lo_i[m + 1U] * h_ls_l2_lo_i[m];
        r_f_i += h_ls_l2_lo_i[m + 1U] * h_ls_l2_lo_r[m] - h_ls_l2_lo_r[m + 1U] * h_ls_l2_lo_i[m];

        r_f_r += h_ls_l2_hi_r[m + 1U] * h_ls_l2_hi_r[m] + h_ls_l2_hi_i[m + 1U] * h_ls_l2_hi_i[m];
        r_f_i += h_ls_l2_hi_i[m + 1U] * h_ls_l2_hi_r[m] - h_ls_l2_hi_r[m + 1U] * h_ls_l2_hi_i[m];
    }
    omega_f_raw = (hypot(r_f_r, r_f_i) > eps_d) ? (0.25 * atan2(r_f_i, r_f_r)) : 0.0;

    r_t13_r = 0.0;
    r_t13_i = 0.0;
    for (m = 0U; m < NR_SSB_COMB4_LEN; ++m) {
        r_t13_r += h_ls_sym3_r[m] * h_ls_sym1_r[m] + h_ls_sym3_i[m] * h_ls_sym1_i[m];
        r_t13_i += h_ls_sym3_i[m] * h_ls_sym1_r[m] - h_ls_sym3_r[m] * h_ls_sym1_i[m];
    }
    dphi_t_raw = (hypot(r_t13_r, r_t13_i) > eps_d) ? (0.5 * atan2(r_t13_i, r_t13_r)) : 0.0;

    if (sigma_n_pre >= (double)conf.tau_low) {
        alpha_conf = 0.0;
    } else {
        double num = (1.0 - sigma_n_pre > 0.0) ? (1.0 - sigma_n_pre) : 0.0;
        alpha_conf = clamp_d(num / (double)conf.tau_gate, 0.0, 1.0);
    }

    omega_f = alpha_conf * clamp_d(omega_f_raw, -(double)conf.omega_f_max, (double)conf.omega_f_max);
    dphi_t = alpha_conf * clamp_d(dphi_t_raw, -(double)conf.dphi_t_max, (double)conf.dphi_t_max);

    /* 576-RE phase table p_576 using actual 3GPP symbol indices l in {1, 2, 3} */
    for (i = 0U; i < NR_SSB_SC; ++i) {
        double th1 = omega_f * (double)i + dphi_t * 1.0;
        double th3 = omega_f * (double)i + dphi_t * 3.0;
        out->p_576[i].r = (float)cos(th1);
        out->p_576[i].i = (float)(-sin(th1));
        out->p_576[336U + i].r = (float)cos(th3);
        out->p_576[336U + i].i = (float)(-sin(th3));
    }
    for (i = 0U; i < NR_SSB_L2_LO_END; ++i) {
        double th2_lo = omega_f * (double)i + dphi_t * 2.0;
        double th2_hi = omega_f * (double)(NR_SSB_L2_HI_START + i) + dphi_t * 2.0;
        out->p_576[240U + i].r = (float)cos(th2_lo);
        out->p_576[240U + i].i = (float)(-sin(th2_lo));
        out->p_576[288U + i].r = (float)cos(th2_hi);
        out->p_576[288U + i].i = (float)(-sin(th2_hi));
    }

    /* Pilot derotation h_tilde_a = h_tilde_ls * exp(-j*(omega_f*k_p + dphi_t*l_p)) */
    memset(z_1, 0, sizeof(z_1));
    memset(z_2, 0, sizeof(z_2));
    memset(z_3, 0, sizeof(z_3));

    for (p = 0U; p < NR_SSB_DMRS_RE; ++p) {
        uint8_t kp = ws->k_p[p];
        uint8_t lp = ws->l_p[p];
        size_t mp = (size_t)((kp - v) / 4U);
        double th = omega_f * (double)kp + dphi_t * (double)lp;
        double pr = cos(th);
        double pi = -sin(th);
        double ar = h_tilde_ls_r[p] * pr - h_tilde_ls_i[p] * pi;
        double ai = h_tilde_ls_r[p] * pi + h_tilde_ls_i[p] * pr;

        h_tilde_a_r[p] = ar;
        h_tilde_a_i[p] = ai;

        if (lp == 1U) {
            z_1[mp].r = (float)ar;
            z_1[mp].i = (float)ai;
        } else if (lp == 2U) {
            z_2[mp].r = (float)ar;
            z_2[mp].i = (float)ai;
        } else {
            z_3[mp].r = (float)ar;
            z_3[mp].i = (float)ai;
        }
    }

    for (m = NR_SSB_L2_GAP_M_START; m < NR_SSB_L2_GAP_M_END; ++m) {
        z_2[m].r = 0.5f * (z_1[m].r + z_3[m].r);
        z_2[m].i = 0.5f * (z_1[m].i + z_3[m].i);
    }

    /* Step 3: Gap-aware Comb-4 60/240 balanced 2-sided DFT */
    dft_smooth_symbol(z_1, conf.l_pos, conf.l_neg, v, h_dft_sym1);
    dft_smooth_symbol(z_2, conf.l_pos, conf.l_neg, v, h_dft_sym2);
    dft_smooth_symbol(z_3, conf.l_pos, conf.l_neg, v, h_dft_sym3);

    /* Step 4: Pack 5-channel x_sp [5][576] */
    for (i = 0U; i < NR_SSB_SC; ++i) {
        out->x_sp[0 * NR_SSB_PBCH_RE + i] = h_dft_sym1[i].r;
        out->x_sp[1 * NR_SSB_PBCH_RE + i] = h_dft_sym1[i].i;
        out->x_sp[0 * NR_SSB_PBCH_RE + 336U + i] = h_dft_sym3[i].r;
        out->x_sp[1 * NR_SSB_PBCH_RE + 336U + i] = h_dft_sym3[i].i;
    }
    for (i = 0U; i < NR_SSB_L2_LO_END; ++i) {
        out->x_sp[0 * NR_SSB_PBCH_RE + 240U + i] = h_dft_sym2[i].r;
        out->x_sp[1 * NR_SSB_PBCH_RE + 240U + i] = h_dft_sym2[i].i;
        out->x_sp[0 * NR_SSB_PBCH_RE + 288U + i] = h_dft_sym2[NR_SSB_L2_HI_START + i].r;
        out->x_sp[1 * NR_SSB_PBCH_RE + 288U + i] = h_dft_sym2[NR_SSB_L2_HI_START + i].i;
    }

    memset(&out->x_sp[2 * NR_SSB_PBCH_RE], 0, 3U * NR_SSB_PBCH_RE * sizeof(float));
    for (p = 0U; p < NR_SSB_DMRS_RE; ++p) {
        uint8_t kp = ws->k_p[p];
        uint8_t lp = ws->l_p[p];
        size_t idx576 = kl_to_canonical_576(kp, lp);
        const nr_cf32_t *h_dft_sym = (lp == 1U) ? h_dft_sym1 : ((lp == 2U) ? h_dft_sym2 : h_dft_sym3);

        out->x_sp[2 * NR_SSB_PBCH_RE + idx576] = (float)(h_tilde_a_r[p] - (double)h_dft_sym[kp].r);
        out->x_sp[3 * NR_SSB_PBCH_RE + idx576] = (float)(h_tilde_a_i[p] - (double)h_dft_sym[kp].i);
        out->x_sp[4 * NR_SSB_PBCH_RE + idx576] = 1.0f;
    }

    /* Post-alignment orthogonal time differences on h_tilde_a (60 + 24 = 84 subcarriers) */
    sum_est13 = 0.0;
    for (m = 0U; m < NR_SSB_COMB4_LEN; ++m) {
        double dr = (double)z_3[m].r - (double)z_1[m].r;
        double di = (double)z_3[m].i - (double)z_1[m].i;
        sum_est13 += (dr * dr + di * di) / 2.0;
    }
    sum_est123 = 0.0;
    for (p = 0U; p < NR_SSB_DMRS_RE; ++p) {
        if (ws->l_p[p] == 2U) {
            size_t mp = (size_t)((ws->k_p[p] - v) / 4U);
            double dr = h_tilde_a_r[p] - 0.5 * ((double)z_1[mp].r + (double)z_3[mp].r);
            double di = h_tilde_a_i[p] - 0.5 * ((double)z_1[mp].i + (double)z_3[mp].i);
            sum_est123 += (dr * dr + di * di) / 1.5;
        }
    }
    mean_est13 = sum_est13 / 60.0;
    mean_est123 = sum_est123 / 24.0;
    sigma_n = (sum_est13 + sum_est123) / 84.0;
    if (sigma_n < eps_d) {
        sigma_n = eps_d;
    }

    /* Delta k = 32 (m -> m+8) across 112 non-gap-crossing pairs on h_tilde_ls */
    r_f32_r = 0.0;
    r_f32_i = 0.0;
    e_pair32 = 0.0;
    for (m = 0U; m < 52U; ++m) {
        double n1r = h_ls_sym1_r[m + 8U], n1i = h_ls_sym1_i[m + 8U];
        double p1r = h_ls_sym1_r[m],      p1i = h_ls_sym1_i[m];
        double n3r = h_ls_sym3_r[m + 8U], n3i = h_ls_sym3_i[m + 8U];
        double p3r = h_ls_sym3_r[m],      p3i = h_ls_sym3_i[m];

        r_f32_r += n1r * p1r + n1i * p1i + n3r * p3r + n3i * p3i;
        r_f32_i += n1i * p1r - n1r * p1i + n3i * p3r - n3r * p3i;
        e_pair32 += 0.5 * (n1r * n1r + n1i * n1i + p1r * p1r + p1i * p1i
                         + n3r * n3r + n3i * n3i + p3r * p3r + p3i * p3i);
    }
    for (m = 0U; m < 4U; ++m) {
        double nlor = h_ls_l2_lo_r[m + 8U], nloi = h_ls_l2_lo_i[m + 8U];
        double plor = h_ls_l2_lo_r[m],      ploi = h_ls_l2_lo_i[m];
        double nhir = h_ls_l2_hi_r[m + 8U], nhii = h_ls_l2_hi_i[m + 8U];
        double phir = h_ls_l2_hi_r[m],      phii = h_ls_l2_hi_i[m];

        r_f32_r += nlor * plor + nloi * ploi + nhir * phir + nhii * phii;
        r_f32_i += nloi * plor - nlor * ploi + nhii * phir - nhir * phii;
        e_pair32 += 0.5 * (nlor * nlor + nloi * nloi + plor * plor + ploi * ploi
                         + nhir * nhir + nhii * nhii + phir * phir + phii * phii);
    }

    num_z0 = (1.0 - sigma_n > eps_d) ? (1.0 - sigma_n) : eps_d;
    z0 = clamp_d(log10(num_z0 / sigma_n), -2.5, 2.5);

    denom_32 = e_pair32 - 112.0 * sigma_n;
    if (0.05 * e_pair32 > denom_32) {
        denom_32 = 0.05 * e_pair32;
    }
    if (eps_d > denom_32) {
        denom_32 = eps_d;
    }
    rho_f32 = clamp_d(hypot(r_f32_r, r_f32_i) / denom_32, 0.0, 1.0);
    z1 = 1.0 - rho_f32;
    z2 = sqrt((mean_est13 - mean_est123 > 0.0) ? (mean_est13 - mean_est123) : 0.0);
    z3 = fabs(omega_f);

    out->z_sp_raw[0] = (float)z0;
    out->z_sp_raw[1] = (float)z1;
    out->z_sp_raw[2] = (float)z2;
    out->z_sp_raw[3] = (float)z3;

    if (mu_sp_4 != NULL && inv_std_sp_4 != NULL) {
        for (i = 0U; i < NR_SSB_SP_DIM; ++i) {
            out->z_sp_norm[i] = (out->z_sp_raw[i] - mu_sp_4[i]) * inv_std_sp_4[i];
        }
    } else {
        for (i = 0U; i < NR_SSB_SP_DIM; ++i) {
            out->z_sp_norm[i] = out->z_sp_raw[i];
        }
    }

    out->scale = (float)s;
    out->omega_f = (float)omega_f;
    out->dphi_t = (float)dphi_t;
    out->alpha_conf = (float)alpha_conf;
    out->sigma_n_pre = (float)sigma_n_pre;
    out->sigma_n = (float)sigma_n;

    return NR_SSB_CE_OK;
}

int nr_ssb_ls_1d_interp_run(
    const nr_cf32_t       *rx_pbch_3x240,
    uint16_t               pci,
    uint8_t                i_bar_ssb,
    float                  eps,
    float                 *x_2x576_out,
    float                 *scale_out,
    nr_ssb_ce_workspace_t *ws)
{
    int rc;
    double h_ls_r[NR_SSB_DMRS_RE];
    double h_ls_i[NR_SSB_DMRS_RE];
    double sum_sq;
    double rms;
    double scale;
    double inv_scale;
    size_t p;

    if (rx_pbch_3x240 == NULL || x_2x576_out == NULL || scale_out == NULL || ws == NULL) {
        return NR_SSB_CE_ERR_NULL_PTR;
    }
    if (pci > 1007U || i_bar_ssb > 7U || !isfinite(eps) || eps <= 0.0f) {
        return NR_SSB_CE_ERR_BAD_ARG;
    }

    rc = nr_ssb_gen_pbch_dmrs(pci, i_bar_ssb, ws->dmrs_conj, ws->k_p, ws->l_p);
    if (rc != NR_SSB_CE_OK) {
        return rc;
    }

    sum_sq = 0.0;
    for (p = 0U; p < NR_SSB_DMRS_RE; ++p) {
        size_t sym_offset = (size_t)(ws->l_p[p] - 1U) * NR_SSB_SC + (size_t)ws->k_p[p];
        double rxr = (double)rx_pbch_3x240[sym_offset].r;
        double rxi = (double)rx_pbch_3x240[sym_offset].i;
        double dcr = (double)ws->dmrs_conj[p].r;
        double dci = (double)ws->dmrs_conj[p].i;
        double hr = rxr * dcr - rxi * dci;
        double hi = rxr * dci + rxi * dcr;
        h_ls_r[p] = hr;
        h_ls_i[p] = hi;
        sum_sq += hr * hr + hi * hi;
    }

    rms = sqrt(sum_sq / (double)NR_SSB_DMRS_RE);
    scale = (rms > (double)eps) ? rms : (double)eps;
    inv_scale = 1.0 / scale;
    *scale_out = (float)scale;

    /* l = 1: pilots [0..59] -> k = 0..239 -> canonical [0..239] */
    interp_comb4_segment_1d(
        &ws->k_p[0], &h_ls_r[0], &h_ls_i[0], 60U,
        0U, NR_SSB_SC, inv_scale,
        &x_2x576_out[0], &x_2x576_out[NR_SSB_PBCH_RE]);

    /* l = 2_lo: pilots [60..71] -> k = 0..47 -> canonical [240..287] */
    interp_comb4_segment_1d(
        &ws->k_p[60], &h_ls_r[60], &h_ls_i[60], 12U,
        0U, NR_SSB_L2_LO_END, inv_scale,
        &x_2x576_out[240], &x_2x576_out[NR_SSB_PBCH_RE + 240U]);

    /* l = 2_hi: pilots [72..83] -> k = 192..239 -> canonical [288..335] */
    interp_comb4_segment_1d(
        &ws->k_p[72], &h_ls_r[72], &h_ls_i[72], 12U,
        NR_SSB_L2_HI_START, NR_SSB_SC, inv_scale,
        &x_2x576_out[288], &x_2x576_out[NR_SSB_PBCH_RE + 288U]);

    /* l = 3: pilots [84..143] -> k = 0..239 -> canonical [336..575] */
    interp_comb4_segment_1d(
        &ws->k_p[84], &h_ls_r[84], &h_ls_i[84], 60U,
        0U, NR_SSB_SC, inv_scale,
        &x_2x576_out[336], &x_2x576_out[NR_SSB_PBCH_RE + 336U]);

    return NR_SSB_CE_OK;
}

void nr_ssb_sp_restore_576(
    const float     *h_aligned_2x576,
    const nr_cf32_t *p_576,
    float            scale,
    nr_cf32_t       *h_est_576_out)
{
    size_t i;

    if (h_aligned_2x576 == NULL || p_576 == NULL || h_est_576_out == NULL) {
        return;
    }

    for (i = 0U; i < NR_SSB_PBCH_RE; ++i) {
        float hr = h_aligned_2x576[i];
        float hi = h_aligned_2x576[NR_SSB_PBCH_RE + i];
        float pr = p_576[i].r;
        float pi = p_576[i].i;

        h_est_576_out[i].r = (hr * pr + hi * pi) * scale;
        h_est_576_out[i].i = (hi * pr - hr * pi) * scale;
    }
}

void nr_ssb_scatter_576_to_3x240_c16(
    const nr_cf32_t *h_est_576,
    float            out_scale,
    nr_c16_t        *h_est_ssb_3x240_out)
{
    size_t i;

    if (h_est_576 == NULL || h_est_ssb_3x240_out == NULL) {
        return;
    }

    memset(h_est_ssb_3x240_out, 0, NR_SSB_PBCH_SYMS * NR_SSB_SC * sizeof(nr_c16_t));

    /* 0..239 -> l = 1 (grid [0..239]) */
    for (i = 0U; i < NR_SSB_SC; ++i) {
        h_est_ssb_3x240_out[i].r = sat_f32_to_i16(h_est_576[i].r * out_scale);
        h_est_ssb_3x240_out[i].i = sat_f32_to_i16(h_est_576[i].i * out_scale);
    }

    /* 240..287 -> l = 2 k=0..47 (grid [240..287]) */
    for (i = 0U; i < NR_SSB_L2_LO_END; ++i) {
        h_est_ssb_3x240_out[NR_SSB_SC + i].r = sat_f32_to_i16(h_est_576[240U + i].r * out_scale);
        h_est_ssb_3x240_out[NR_SSB_SC + i].i = sat_f32_to_i16(h_est_576[240U + i].i * out_scale);
    }

    /* 288..335 -> l = 2 k=192..239 (grid [432..479]) */
    for (i = 0U; i < NR_SSB_L2_LO_END; ++i) {
        size_t dst = NR_SSB_SC + NR_SSB_L2_HI_START + i;
        h_est_ssb_3x240_out[dst].r = sat_f32_to_i16(h_est_576[288U + i].r * out_scale);
        h_est_ssb_3x240_out[dst].i = sat_f32_to_i16(h_est_576[288U + i].i * out_scale);
    }

    /* 336..575 -> l = 3 (grid [480..719]) */
    for (i = 0U; i < NR_SSB_SC; ++i) {
        size_t dst = 2U * NR_SSB_SC + i;
        h_est_ssb_3x240_out[dst].r = sat_f32_to_i16(h_est_576[336U + i].r * out_scale);
        h_est_ssb_3x240_out[dst].i = sat_f32_to_i16(h_est_576[336U + i].i * out_scale);
    }
}
