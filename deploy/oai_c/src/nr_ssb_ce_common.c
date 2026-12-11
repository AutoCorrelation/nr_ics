#include "nr_ssb_ce_oai.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define NR_GOLD_NC 1600U
#define NR_TWO_PI  6.28318530717958647692
#define NR_INV_SQRT2 0.70710678118654752440

/* --------------------------------------------------------------------------
 * 3GPP TS 38.211 PBCH DM-RS Gold sequence & (k, l) index generation
 * -------------------------------------------------------------------------- */

int nr_ssb_gen_pbch_dmrs(
    uint16_t   pci,
    uint8_t    i_bar_ssb,
    nr_cf32_t *dmrs_conj_144,
    uint8_t   *k_p_144,
    uint8_t   *l_p_144)
{
    uint8_t x1[NR_GOLD_NC + 2U * NR_SSB_DMRS_RE + 31U];
    uint8_t x2[NR_GOLD_NC + 2U * NR_SSB_DMRS_RE + 31U];
    uint32_t ibar;
    uint32_t pci_u;
    uint32_t c_init;
    uint32_t i;
    size_t p;
    uint8_t v;
    size_t idx;
    uint16_t k;

    if (dmrs_conj_144 == NULL || k_p_144 == NULL || l_p_144 == NULL) {
        return NR_SSB_CE_ERR_NULL_PTR;
    }
    if (pci > 1007U || i_bar_ssb > 7U) {
        return NR_SSB_CE_ERR_BAD_ARG;
    }

    ibar = (uint32_t)i_bar_ssb;
    pci_u = (uint32_t)pci;
    c_init = (1U << 11) * (ibar + 1U) * ((pci_u / 4U) + 1U)
           + (1U << 6) * (ibar + 1U)
           + (pci_u % 4U);

    x1[0] = 1U;
    for (i = 1U; i < 31U; ++i) {
        x1[i] = 0U;
    }
    for (i = 0U; i < 31U; ++i) {
        x2[i] = (uint8_t)((c_init >> i) & 1U);
    }

    for (i = 0U; i < NR_GOLD_NC + 2U * NR_SSB_DMRS_RE; ++i) {
        x1[i + 31U] = (uint8_t)(x1[i + 3U] ^ x1[i]);
        x2[i + 31U] = (uint8_t)(x2[i + 3U] ^ x2[i + 2U] ^ x2[i + 1U] ^ x2[i]);
    }

    for (p = 0U; p < NR_SSB_DMRS_RE; ++p) {
        size_t base = NR_GOLD_NC + 2U * p;
        uint8_t c0 = (uint8_t)(x1[base] ^ x2[base]);
        uint8_t c1 = (uint8_t)(x1[base + 1U] ^ x2[base + 1U]);
        double re = c0 ? -NR_INV_SQRT2 : NR_INV_SQRT2;
        double im = c1 ? -NR_INV_SQRT2 : NR_INV_SQRT2;
        dmrs_conj_144[p].r = (float)re;
        dmrs_conj_144[p].i = (float)(-im);
    }

    v = (uint8_t)(pci % 4U);
    idx = 0U;

    for (k = v; k < NR_SSB_SC; k = (uint16_t)(k + 4U)) {
        k_p_144[idx] = (uint8_t)k;
        l_p_144[idx] = 1U;
        ++idx;
    }
    for (k = v; k < NR_SSB_L2_LO_END; k = (uint16_t)(k + 4U)) {
        k_p_144[idx] = (uint8_t)k;
        l_p_144[idx] = 2U;
        ++idx;
    }
    for (k = (uint16_t)(NR_SSB_L2_HI_START + v); k < NR_SSB_SC; k = (uint16_t)(k + 4U)) {
        k_p_144[idx] = (uint8_t)k;
        l_p_144[idx] = 2U;
        ++idx;
    }
    for (k = v; k < NR_SSB_SC; k = (uint16_t)(k + 4U)) {
        k_p_144[idx] = (uint8_t)k;
        l_p_144[idx] = 3U;
        ++idx;
    }

    return NR_SSB_CE_OK;
}

/* --------------------------------------------------------------------------
 * Pure C Mixed-Radix Cooley-Tukey 60-pt (4 x 3 x 5) and 240-pt (4 x 60) FFT
 * -------------------------------------------------------------------------- */

static void fft60_mixed_radix_d(
    const double *in_r,
    const double *in_i,
    double       *out_r,
    double       *out_i,
    double        sign,
    double        scale)
{
    static const double cos_2pi_3 = -0.5;
    static const double sin_2pi_3 = 0.86602540378443864676;
    static const double cos_2pi_5 = 0.30901699437494742410;
    static const double cos_4pi_5 = -0.80901699437494742410;
    static const double sin_2pi_5 = 0.95105651629515357212;
    static const double sin_4pi_5 = 0.58778525229247312917;

    double stage1_r[60];
    double stage1_i[60];
    double stage2_r[60];
    double stage2_i[60];

    int r;
    int k1;
    int k2;
    int n3;

    /* Stage 1: 15 radix-4 butterflies (n = 15*n1 + r, r = 5*n2 + n3) */
    for (r = 0; r < 15; ++r) {
        double a0r = in_r[r];
        double a0i = in_i[r];
        double a1r = in_r[15 + r];
        double a1i = in_i[15 + r];
        double a2r = in_r[30 + r];
        double a2i = in_i[30 + r];
        double a3r = in_r[45 + r];
        double a3i = in_i[45 + r];

        double t0r = a0r + a2r;
        double t0i = a0i + a2i;
        double t1r = a0r - a2r;
        double t1i = a0i - a2i;
        double t2r = a1r + a3r;
        double t2i = a1i + a3i;
        double t3r = a1r - a3r;
        double t3i = a1i - a3i;

        /* j_eff = sign * j: (sign * j) * (t3r + j*t3i) = (-sign * t3i) + j*(sign * t3r) */
        double jt3r = -sign * t3i;
        double jt3i = sign * t3r;

        stage1_r[0 * 15 + r] = t0r + t2r;
        stage1_i[0 * 15 + r] = t0i + t2i;
        stage1_r[1 * 15 + r] = t1r + jt3r;
        stage1_i[1 * 15 + r] = t1i + jt3i;
        stage1_r[2 * 15 + r] = t0r - t2r;
        stage1_i[2 * 15 + r] = t0i - t2i;
        stage1_r[3 * 15 + r] = t1r - jt3r;
        stage1_i[3 * 15 + r] = t1i - jt3i;
    }

    /* Stage 2: 20 radix-3 butterflies with twiddle exp(sign*j*2*pi*k1*n2/12) */
    for (k1 = 0; k1 < 4; ++k1) {
        double ang1 = sign * (NR_TWO_PI / 12.0) * (double)k1;
        double ang2 = 2.0 * ang1;
        double w1r = cos(ang1);
        double w1i = sin(ang1);
        double w2r = cos(ang2);
        double w2i = sin(ang2);

        for (n3 = 0; n3 < 5; ++n3) {
            int idx0 = k1 * 15 + n3;
            int idx1 = k1 * 15 + 5 + n3;
            int idx2 = k1 * 15 + 10 + n3;

            double b0r = stage1_r[idx0];
            double b0i = stage1_i[idx0];
            double b1r = stage1_r[idx1] * w1r - stage1_i[idx1] * w1i;
            double b1i = stage1_r[idx1] * w1i + stage1_i[idx1] * w1r;
            double b2r = stage1_r[idx2] * w2r - stage1_i[idx2] * w2i;
            double b2i = stage1_r[idx2] * w2i + stage1_i[idx2] * w2r;

            double sr = b1r + b2r;
            double si = b1i + b2i;
            double dr = b1r - b2r;
            double di = b1i - b2i;

            double midr = b0r + cos_2pi_3 * sr;
            double midi = b0i + cos_2pi_3 * si;
            double jdr = -sign * sin_2pi_3 * di;
            double jdi = sign * sin_2pi_3 * dr;

            stage2_r[(k1 + 0) * 5 + n3] = b0r + sr;
            stage2_i[(k1 + 0) * 5 + n3] = b0i + si;
            stage2_r[(k1 + 4) * 5 + n3] = midr + jdr;
            stage2_i[(k1 + 4) * 5 + n3] = midi + jdi;
            stage2_r[(k1 + 8) * 5 + n3] = midr - jdr;
            stage2_i[(k1 + 8) * 5 + n3] = midi - jdi;
        }
    }

    /* Stage 3: 12 radix-5 butterflies with twiddle exp(sign*j*2*pi*(k1+4*k2)*n3/60) */
    for (k2 = 0; k2 < 3; ++k2) {
        for (k1 = 0; k1 < 4; ++k1) {
            int m = k1 + 4 * k2;
            int base = m * 5;
            double c0r = stage2_r[base];
            double c0i = stage2_i[base];
            double c_r[4];
            double c_i[4];

            for (n3 = 1; n3 < 5; ++n3) {
                double ang = sign * (NR_TWO_PI / 60.0) * (double)(m * n3);
                double wr = cos(ang);
                double wi = sin(ang);
                double xr = stage2_r[base + n3];
                double xi = stage2_i[base + n3];
                c_r[n3 - 1] = xr * wr - xi * wi;
                c_i[n3 - 1] = xr * wi + xi * wr;
            }

            {
                double t1r = c_r[0] + c_r[3];
                double t1i = c_i[0] + c_i[3];
                double t2r = c_r[1] + c_r[2];
                double t2i = c_i[1] + c_i[2];
                double d1r = c_r[0] - c_r[3];
                double d1i = c_i[0] - c_i[3];
                double d2r = c_r[1] - c_r[2];
                double d2i = c_i[1] - c_i[2];

                double r1r = c0r + cos_2pi_5 * t1r + cos_4pi_5 * t2r;
                double r1i = c0i + cos_2pi_5 * t1i + cos_4pi_5 * t2i;
                double r2r = c0r + cos_4pi_5 * t1r + cos_2pi_5 * t2r;
                double r2i = c0i + cos_4pi_5 * t1i + cos_2pi_5 * t2i;

                double s1d_r = sin_2pi_5 * d1r + sin_4pi_5 * d2r;
                double s1d_i = sin_2pi_5 * d1i + sin_4pi_5 * d2i;
                double s2d_r = sin_4pi_5 * d1r - sin_2pi_5 * d2r;
                double s2d_i = sin_4pi_5 * d1i - sin_2pi_5 * d2i;

                double i1r = -sign * s1d_i;
                double i1i = sign * s1d_r;
                double i2r = -sign * s2d_i;
                double i2i = sign * s2d_r;

                out_r[m + 0]  = scale * (c0r + t1r + t2r);
                out_i[m + 0]  = scale * (c0i + t1i + t2i);
                out_r[m + 12] = scale * (r1r + i1r);
                out_i[m + 12] = scale * (r1i + i1i);
                out_r[m + 24] = scale * (r2r + i2r);
                out_i[m + 24] = scale * (r2i + i2i);
                out_r[m + 36] = scale * (r2r - i2r);
                out_i[m + 36] = scale * (r2i - i2i);
                out_r[m + 48] = scale * (r1r - i1r);
                out_i[m + 48] = scale * (r1i - i1i);
            }
        }
    }
}

void nr_ssb_ifft60_c32(const nr_cf32_t *in_60, nr_cf32_t *out_60)
{
    double in_r[60];
    double in_i[60];
    double out_r[60];
    double out_i[60];
    int i;

    if (in_60 == NULL || out_60 == NULL) {
        return;
    }

    for (i = 0; i < 60; ++i) {
        in_r[i] = (double)in_60[i].r;
        in_i[i] = (double)in_60[i].i;
    }

    fft60_mixed_radix_d(in_r, in_i, out_r, out_i, 1.0, 1.0 / 60.0);

    for (i = 0; i < 60; ++i) {
        out_60[i].r = (float)out_r[i];
        out_60[i].i = (float)out_i[i];
    }
}

void nr_ssb_fft240_c32(const nr_cf32_t *in_240, nr_cf32_t *out_240)
{
    double in_r[60];
    double in_i[60];
    double f_r[4][60];
    double f_i[4][60];
    int n0;
    int n1;
    int k0;

    if (in_240 == NULL || out_240 == NULL) {
        return;
    }

    for (n0 = 0; n0 < 4; ++n0) {
        for (n1 = 0; n1 < 60; ++n1) {
            int idx = 4 * n1 + n0;
            in_r[n1] = (double)in_240[idx].r;
            in_i[n1] = (double)in_240[idx].i;
        }
        fft60_mixed_radix_d(in_r, in_i, f_r[n0], f_i[n0], -1.0, 1.0);
    }

    for (k0 = 0; k0 < 60; ++k0) {
        double ang1 = -(NR_TWO_PI / 240.0) * (double)k0;
        double ang2 = 2.0 * ang1;
        double ang3 = 3.0 * ang1;
        double w1r = cos(ang1), w1i = sin(ang1);
        double w2r = cos(ang2), w2i = sin(ang2);
        double w3r = cos(ang3), w3i = sin(ang3);

        double a0r = f_r[0][k0];
        double a0i = f_i[0][k0];
        double a1r = f_r[1][k0] * w1r - f_i[1][k0] * w1i;
        double a1i = f_r[1][k0] * w1i + f_i[1][k0] * w1r;
        double a2r = f_r[2][k0] * w2r - f_i[2][k0] * w2i;
        double a2i = f_r[2][k0] * w2i + f_i[2][k0] * w2r;
        double a3r = f_r[3][k0] * w3r - f_i[3][k0] * w3i;
        double a3i = f_r[3][k0] * w3i + f_i[3][k0] * w3r;

        double t0r = a0r + a2r;
        double t0i = a0i + a2i;
        double t1r = a0r - a2r;
        double t1i = a0i - a2i;
        double t2r = a1r + a3r;
        double t2i = a1i + a3i;
        double t3r = a1r - a3r;
        double t3i = a1i - a3i;

        /* Forward radix-4 butterfly: -j * t3 = t3i - j*t3r */
        out_240[k0 + 0].r   = (float)(t0r + t2r);
        out_240[k0 + 0].i   = (float)(t0i + t2i);
        out_240[k0 + 60].r  = (float)(t1r + t3i);
        out_240[k0 + 60].i  = (float)(t1i - t3r);
        out_240[k0 + 120].r = (float)(t0r - t2r);
        out_240[k0 + 120].i = (float)(t0i - t2i);
        out_240[k0 + 180].r = (float)(t1r - t3i);
        out_240[k0 + 180].i = (float)(t1i + t3r);
    }
}

/* --------------------------------------------------------------------------
 * IEEE 802.3 CRC32 (polynomial 0xEDB88320, matching Python zlib.crc32)
 * -------------------------------------------------------------------------- */

uint32_t nr_ssb_crc32(const uint8_t *data, size_t len)
{
    uint32_t crc = 0xFFFFFFFFU;
    size_t i;

    if (data == NULL) {
        return 0U;
    }

    for (i = 0U; i < len; ++i) {
        uint32_t bit;
        crc ^= (uint32_t)data[i];
        for (bit = 0U; bit < 8U; ++bit) {
            if (crc & 1U) {
                crc = (crc >> 1) ^ 0xEDB88320U;
            } else {
                crc >>= 1;
            }
        }
    }

    return ~crc;
}
