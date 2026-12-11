#include "dlce_yednn.h"
#include "yednn_weights.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define DLCE_COHERENCE_GATE 0.15f
#define DLCE_MAX_SLOPE      ((float)(2.0 * M_PI * 72.0 / 1024.0))
#define DLCE_EPS            1e-12f
#define DLCE_INV_SQRT2      0.70710678118654752440f

/* Map pilot index p in [0..143] -> (m in 0..59, t in 0..2).
 * Matches ssb_geometry.py::pilot_order() (t outer loop, m inner loop, skipping SSS gap).
 */
static void pilot_mt_from_index(int p, int *m_out, int *t_out)
{
    if (p < 60) {
        *t_out = 0;
        *m_out = p;
    } else if (p < 72) {
        *t_out = 1;
        *m_out = p - 60;
    } else if (p < 84) {
        *t_out = 1;
        *m_out = p - 72 + 48;
    } else {
        *t_out = 2;
        *m_out = p - 84;
    }
}

void dlce_pbch_dmrs_ref(int pci, int ibar, float *ref_re, float *ref_im)
{
    const int nc = 1600;
    const int len = 2 * DLCE_NPILOTS; /* 288 bits */
    const int total = nc + len + 31;
    uint8_t x1[1600 + 288 + 31];
    uint8_t x2[1600 + 288 + 31];

    uint32_t c_init = ((uint32_t)1 << 11) * (uint32_t)(ibar + 1) * (uint32_t)(pci / 4 + 1)
                    + ((uint32_t)1 << 6) * (uint32_t)(ibar + 1)
                    + (uint32_t)(pci % 4);

    memset(x1, 0, sizeof(x1));
    memset(x2, 0, sizeof(x2));
    x1[0] = 1;
    for (int i = 0; i < 31; ++i) {
        x2[i] = (uint8_t)((c_init >> i) & 1u);
    }
    for (int i = 0; i < total - 31; ++i) {
        x1[i + 31] = (uint8_t)((x1[i + 3] + x1[i]) & 1u);
        x2[i + 31] = (uint8_t)((x2[i + 3] + x2[i + 2] + x2[i + 1] + x2[i]) & 1u);
    }
    for (int p = 0; p < DLCE_NPILOTS; ++p) {
        uint8_t b0 = (uint8_t)((x1[nc + 2 * p] + x2[nc + 2 * p]) & 1u);
        uint8_t b1 = (uint8_t)((x1[nc + 2 * p + 1] + x2[nc + 2 * p + 1]) & 1u);
        ref_re[p] = (1.0f - 2.0f * (float)b0) * DLCE_INV_SQRT2;
        ref_im[p] = (1.0f - 2.0f * (float)b1) * DLCE_INV_SQRT2;
    }
}

void dlce_extract_ls_pilots(const float *rx_re, const float *rx_im,
                            int pci, int ibar,
                            float *ls_re, float *ls_im)
{
    float ref_re[DLCE_NPILOTS];
    float ref_im[DLCE_NPILOTS];
    const int v = ((pci % 4) + 4) % 4;

    dlce_pbch_dmrs_ref(pci, ibar, ref_re, ref_im);

    /* QPSK ref has unit magnitude (|ref|^2 == 1), so rx / ref == rx * conj(ref).
     * Divide by (rr*rr + ri*ri) defensively for exact equivalence.
     */
    for (int p = 0; p < DLCE_NPILOTS; ++p) {
        int m, t;
        pilot_mt_from_index(p, &m, &t);
        int k = 4 * m + v;
        int sym = t + 1;
        int gidx = k * DLCE_NSYM + sym;

        float xr = rx_re[gidx];
        float xi = rx_im[gidx];
        float rr = ref_re[p];
        float ri = ref_im[p];
        float denom = rr * rr + ri * ri;

        ls_re[p] = (xr * rr + xi * ri) / denom;
        ls_im[p] = (xi * rr - xr * ri) / denom;
    }
}

dlce_align_state_t dlce_estimate_state(const float *ls_re, const float *ls_im,
                                       int enable_align)
{
    dlce_align_state_t st;
    float lat_re[DLCE_NM][DLCE_NT];
    float lat_im[DLCE_NM][DLCE_NT];
    uint8_t mask[DLCE_NM][DLCE_NT];

    memset(lat_re, 0, sizeof(lat_re));
    memset(lat_im, 0, sizeof(lat_im));
    memset(mask, 0, sizeof(mask));

    float power_sum = 0.0f;
    for (int p = 0; p < DLCE_NPILOTS; ++p) {
        int m, t;
        pilot_mt_from_index(p, &m, &t);
        float re = ls_re[p];
        float im = ls_im[p];
        lat_re[m][t] = re;
        lat_im[m][t] = im;
        mask[m][t] = 1;
        power_sum += re * re + im * im;
    }

    st.s = sqrtf(power_sum / (float)DLCE_NPILOTS + DLCE_EPS);
    st.dphi = 0.0f;
    st.omega = 0.0f;
    if (!enable_align) {
        return st;
    }

    /* Inter-symbol phase step dphi across (t=0->1) and (t=1->2). */
    float ct_re = 0.0f, ct_im = 0.0f, denom_t = 0.0f;
    for (int m = 0; m < DLCE_NM; ++m) {
        if (mask[m][0] && mask[m][1]) {
            float pr = lat_re[m][1] * lat_re[m][0] + lat_im[m][1] * lat_im[m][0];
            float pi = lat_im[m][1] * lat_re[m][0] - lat_re[m][1] * lat_im[m][0];
            ct_re += pr;
            ct_im += pi;
            denom_t += hypotf(pr, pi);
        }
        if (mask[m][1] && mask[m][2]) {
            float pr = lat_re[m][2] * lat_re[m][1] + lat_im[m][2] * lat_im[m][1];
            float pi = lat_im[m][2] * lat_re[m][1] - lat_re[m][2] * lat_im[m][1];
            ct_re += pr;
            ct_im += pi;
            denom_t += hypotf(pr, pi);
        }
    }
    float rho_t = hypotf(ct_re, ct_im) / (denom_t + DLCE_EPS);
    if (rho_t >= DLCE_COHERENCE_GATE) {
        st.dphi = atan2f(ct_im, ct_re);
    }

    /* Frequency phase slope omega across adjacent pilot subcarriers (step = 4 REs). */
    float cf_re = 0.0f, cf_im = 0.0f, denom_f = 0.0f;
    for (int m = 0; m < DLCE_NM - 1; ++m) {
        for (int t = 0; t < DLCE_NT; ++t) {
            if (mask[m + 1][t] && mask[m][t]) {
                float pr = lat_re[m + 1][t] * lat_re[m][t] + lat_im[m + 1][t] * lat_im[m][t];
                float pi = lat_im[m + 1][t] * lat_re[m][t] - lat_re[m + 1][t] * lat_im[m][t];
                cf_re += pr;
                cf_im += pi;
                denom_f += hypotf(pr, pi);
            }
        }
    }
    float rho_f = hypotf(cf_re, cf_im) / (denom_f + DLCE_EPS);
    if (rho_f >= DLCE_COHERENCE_GATE) {
        float w = atan2f(cf_im, cf_re) / 4.0f;
        if (w > DLCE_MAX_SLOPE) {
            w = DLCE_MAX_SLOPE;
        } else if (w < -DLCE_MAX_SLOPE) {
            w = -DLCE_MAX_SLOPE;
        }
        st.omega = w;
    }

    return st;
}

void dlce_align_pilots(const float *ls_re, const float *ls_im,
                       int v, const dlce_align_state_t *state,
                       float *al_re, float *al_im)
{
    const float inv_s = 1.0f / state->s;
    for (int p = 0; p < DLCE_NPILOTS; ++p) {
        int m, t;
        pilot_mt_from_index(p, &m, &t);
        float k_centered = (float)(4 * m + v) - 120.5f;
        float phase = state->omega * k_centered + state->dphi * (float)t;
        float c = cosf(phase);
        float sn = sinf(phase);
        /* Multiply by exp(-j * phase) = c - j*sn, then divide by s. */
        float re = ls_re[p];
        float im = ls_im[p];
        al_re[p] = (re * c + im * sn) * inv_s;
        al_im[p] = (im * c - re * sn) * inv_s;
    }
}

static void linear_relu(const float *in, int in_dim,
                        const float *w, const float *b,
                        float *out, int out_dim, int apply_relu)
{
    for (int i = 0; i < out_dim; ++i) {
        const float *row = w + (size_t)i * (size_t)in_dim;
        float acc = b[i];
        for (int j = 0; j < in_dim; ++j) {
            acc += row[j] * in[j];
        }
        if (apply_relu && acc < 0.0f) {
            acc = 0.0f;
        }
        out[i] = acc;
    }
}

void dlce_yednn_forward_aligned(const float *pilots_al_re, const float *pilots_al_im,
                                int v, float *h_al_re, float *h_al_im)
{
    float x[YEDNN_IN_DIM];
    float h1[YEDNN_H1_DIM];
    float h2[YEDNN_H2_DIM];
    float h3[YEDNN_H3_DIM];
    float y[YEDNN_OUT_DIM];

    for (int p = 0; p < DLCE_NPILOTS; ++p) {
        x[p] = pilots_al_re[p];
        x[DLCE_NPILOTS + p] = pilots_al_im[p];
    }

    linear_relu(x,  YEDNN_IN_DIM, yednn_w0, yednn_b0, h1, YEDNN_H1_DIM, 1);
    linear_relu(h1, YEDNN_H1_DIM, yednn_w1, yednn_b1, h2, YEDNN_H2_DIM, 1);
    linear_relu(h2, YEDNN_H2_DIM, yednn_w2, yednn_b2, h3, YEDNN_H3_DIM, 1);
    linear_relu(h3, YEDNN_H3_DIM, yednn_w3, yednn_b3, y,  YEDNN_OUT_DIM, 0);

    /* Output y has shape [2, 243, 4] row-major. Slice [3-v : 3-v+240] along axis 1. */
    const int start_r = 3 - v;
    const int plane = 243 * DLCE_NSYM; /* 972 */
    for (int k = 0; k < DLCE_NSC; ++k) {
        int r = start_r + k;
        for (int sym = 0; sym < DLCE_NSYM; ++sym) {
            int out_idx = k * DLCE_NSYM + sym;
            int y_off = r * DLCE_NSYM + sym;
            h_al_re[out_idx] = y[y_off];
            h_al_im[out_idx] = y[plane + y_off];
        }
    }
}

void dlce_restore_channel(const float *h_al_re, const float *h_al_im,
                          const dlce_align_state_t *state,
                          float *h_out_re, float *h_out_im)
{
    const float s = state->s;
    for (int k = 0; k < DLCE_NSC; ++k) {
        float k_centered = (float)k - 120.5f;
        for (int sym = 0; sym < DLCE_NSYM; ++sym) {
            float l = (float)sym - 1.0f;
            float ramp = state->omega * k_centered + state->dphi * l;
            float c = cosf(ramp);
            float sn = sinf(ramp);
            int idx = k * DLCE_NSYM + sym;
            float re = h_al_re[idx];
            float im = h_al_im[idx];
            /* Multiply by exp(+j * ramp) * s. */
            h_out_re[idx] = (re * c - im * sn) * s;
            h_out_im[idx] = (re * sn + im * c) * s;
        }
    }
}

void dlce_yednn_estimate_from_ls(const float *ls_re, const float *ls_im,
                                 int v, int enable_align,
                                 float *h_out_re, float *h_out_im)
{
    float al_re[DLCE_NPILOTS];
    float al_im[DLCE_NPILOTS];
    float h_al_re[DLCE_GRID_SIZE];
    float h_al_im[DLCE_GRID_SIZE];

    v = ((v % 4) + 4) % 4;
    dlce_align_state_t state = dlce_estimate_state(ls_re, ls_im, enable_align);
    dlce_align_pilots(ls_re, ls_im, v, &state, al_re, al_im);
    dlce_yednn_forward_aligned(al_re, al_im, v, h_al_re, h_al_im);
    dlce_restore_channel(h_al_re, h_al_im, &state, h_out_re, h_out_im);
}

void dlce_yednn_estimate_from_grid(const float *rx_re, const float *rx_im,
                                   int pci, int ibar, int enable_align,
                                   float *h_out_re, float *h_out_im)
{
    float ls_re[DLCE_NPILOTS];
    float ls_im[DLCE_NPILOTS];
    const int v = ((pci % 4) + 4) % 4;

    dlce_extract_ls_pilots(rx_re, rx_im, pci, ibar, ls_re, ls_im);
    dlce_yednn_estimate_from_ls(ls_re, ls_im, v, enable_align, h_out_re, h_out_im);
}
