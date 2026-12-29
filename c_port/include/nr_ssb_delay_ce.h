/*
 * nr_ssb_delay_ce.h
 *
 * Pure Linux C11 (zero external dependencies beyond -lm) 5G NR SSB PBCH DM-RS
 * Delay-Subspace U1WienerDC channel estimator (U1WienerDC-OAI-Lite).
 *
 * Features:
 *   - Exact v-invariant delay-subspace formulation via k_rel = k - v (v = PCI % 4)
 *   - 3-symbol 144-pilot bounded-CFO coherent periodogram + Hann noise-tail variance
 *   - Exact truncated eigen-subspace HQS Data-Consistency (eliminates SSS-hole error)
 *   - Strictly U(1) global-phase equivariant & R_+ RMS scale-equivariant
 *   - Zero dynamic allocation inside inference hot path (caller-supplied workspace < 48 KB)
 *   - Supports both runtime .bin loading and compile-time static .h weight embedding
 *   - Standalone self-contained compilation (no dependency on nr_ssb_mixer.c)
 */

#ifndef NR_SSB_DELAY_CE_H
#define NR_SSB_DELAY_CE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fixed 3GPP TS 38.211 SSB / PBCH geometry constants */
#define NR_SSB_DCE_NSC            240
#define NR_SSB_DCE_NSYM           3
#define NR_SSB_DCE_GRID_SIZE      (NR_SSB_DCE_NSC * NR_SSB_DCE_NSYM) /* 720 */
#define NR_SSB_DCE_NPILOTS        144
#define NR_SSB_DCE_CTX_DIM        12
#define NR_SSB_DCE_SEARCH_BINS    42
#define NR_SSB_DCE_NUM_OMEGA      5
#define NR_SSB_DCE_LRELU_SLOPE    0.2f

/* Static workspace upper bounds (supports C16/C20/C24/C32 and D<=48) */
#define NR_SSB_DCE_MAX_D          48
#define NR_SSB_DCE_MAX_R          40
#define NR_SSB_DCE_MAX_C          32
#define NR_SSB_DCE_MAX_G          32
#define NR_SSB_DCE_MAX_INV        (38 + NR_SSB_DCE_MAX_C) /* 70 */
#define NR_SSB_DCE_MAX_LAYERS     4

/* Binary weight file header magic & version */
#define NR_SSB_DCE_BIN_MAGIC      0x4543444Eu /* "NDCE" little-endian */
#define NR_SSB_DCE_BIN_VERSION    1u

/* OAI-compatible 16-bit complex sample (ABI-identical to OAI c16_t) */
typedef struct {
    int16_t r;
    int16_t i;
} nr_ssb_dce_c16_t;

/* Binary file header (48 bytes, little-endian) */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t num_floats;
    int32_t  d_min;
    int32_t  d_max;
    uint32_t num_delays;
    uint32_t r0;
    uint32_t r1;
    uint32_t num_layers;
    uint32_t d_latent;
    uint32_t c_gate;
    uint32_t n_fft;
} nr_ssb_delay_ce_bin_header_t;

typedef struct {
    const float *dc_mu0_w;      /* [24 * 12] */
    const float *dc_mu0_b;      /* [24] */
    const float *dc_mu2_w;      /* [3 * 24] */
    const float *dc_mu2_b;      /* [3] */

    const float *in_wr;         /* [C * 9] */
    const float *in_wi;         /* [C * 9] */
    const float *dw1_wr;        /* [C * 5] */
    const float *dw1_wi;        /* [C * 5] */
    const float *dw2_wr;        /* [C * 5] */
    const float *dw2_wi;        /* [C * 5] */
    const float *pw_wr;         /* [C * C] */
    const float *pw_wi;         /* [C * C] */

    const float *gate_in_w;     /* [G * (38 + C)] */
    const float *gate_in_b;     /* [G] */
    const float *gate_dw1_w;    /* [G * 5] */
    const float *gate_dw1_b;    /* [G] */
    const float *gate_pw1_w;    /* [G * G] */
    const float *gate_pw1_b;    /* [G] */
    const float *gate_dw2_w;    /* [G * 3] */
    const float *gate_dw2_b;    /* [G] */
    const float *gate_pw2_w;    /* [G * 2*G] */
    const float *gate_pw2_b;    /* [G] */
    const float *gate_out_w;    /* [(2*C + 6) * G] */
    const float *gate_out_b;    /* [2*C + 6] */

    const float *out_wr;        /* [3 * C] */
    const float *out_wi;        /* [3 * C] */
} nr_ssb_delay_ce_block_w_t;

typedef struct {
    int32_t  d_min;
    int32_t  d_max;
    uint32_t D;
    uint32_t r0;
    uint32_t r1;
    uint32_t num_layers;
    uint32_t d_latent;
    uint32_t c_gate;
    uint32_t n_fft;

    float       *owned_blob;
    const float *blob;
    size_t       num_floats;

    /* Embedded exact physical delay-subspace operators */
    const float *F0_adj_r;      /* [D * 60] */
    const float *F0_adj_i;      /* [D * 60] */
    const float *F1_adj_r;      /* [D * 24] */
    const float *F1_adj_i;      /* [D * 24] */
    const float *Q0_r_re;       /* [D * r0] */
    const float *Q0_r_im;       /* [D * r0] */
    const float *lam0_r;        /* [r0] */
    const float *Q1_r_re;       /* [D * r1] */
    const float *Q1_r_im;       /* [D * r1] */
    const float *lam1_r;        /* [r1] */
    const float *F_syn_re;      /* [4 * 240 * D] */
    const float *F_syn_im;      /* [4 * 240 * D] */
    const float *hann_win;      /* [60] */

    /* Global learned MLPs & latent stem */
    const float *align0_w;      /* [24 * 12] */
    const float *align0_b;      /* [24] */
    const float *align2_w;      /* [2 * 24] */
    const float *align2_b;      /* [2] */
    const float *init_mu0_w;    /* [24 * 12] */
    const float *init_mu0_b;    /* [24] */
    const float *init_mu2_w;    /* [2 * 24] */
    const float *init_mu2_b;    /* [2] */
    const float *stem_wr;       /* [C * 6] */
    const float *stem_wi;       /* [C * 6] */

    nr_ssb_delay_ce_block_w_t blocks[NR_SSB_DCE_MAX_LAYERS];
} nr_ssb_delay_ce_model_t;

/* Caller-allocated zero-malloc thread-local scratchpad (~48 KB) */
typedef struct {
    float rp_norm_r[NR_SSB_DCE_NPILOTS];
    float rp_norm_i[NR_SSB_DCE_NPILOTS];
    float rp_al_r[NR_SSB_DCE_NPILOTS];
    float rp_al_i[NR_SSB_DCE_NPILOTS];

    /* Radix-2 FFT buffers */
    float fft128_r[128], fft128_i[128];
    float z0_r[256], z0_i[256];
    float z1_r[256], z1_i[256];
    float z2_r[256], z2_i[256];

    /* Delay states [D][3] */
    float g_mf_r[NR_SSB_DCE_MAX_D * 3];
    float g_mf_i[NR_SSB_DCE_MAX_D * 3];
    float g_cur_r[NR_SSB_DCE_MAX_D * 3];
    float g_cur_i[NR_SSB_DCE_MAX_D * 3];
    float g_dc_r[NR_SSB_DCE_MAX_D * 3];
    float g_dc_i[NR_SSB_DCE_MAX_D * 3];
    float u_r[NR_SSB_DCE_MAX_D * 3];
    float u_i[NR_SSB_DCE_MAX_D * 3];

    /* Precomputed eigen-projected MF coefficients */
    float eig_mf0_r[NR_SSB_DCE_MAX_R], eig_mf0_i[NR_SSB_DCE_MAX_R];
    float eig_mf1_r[NR_SSB_DCE_MAX_R], eig_mf1_i[NR_SSB_DCE_MAX_R];
    float eig_mf2_r[NR_SSB_DCE_MAX_R], eig_mf2_i[NR_SSB_DCE_MAX_R];

    /* Latent complex states [C][D] */
    float z_r[NR_SSB_DCE_MAX_C * NR_SSB_DCE_MAX_D];
    float z_i[NR_SSB_DCE_MAX_C * NR_SSB_DCE_MAX_D];
    float z_in_r[NR_SSB_DCE_MAX_C * NR_SSB_DCE_MAX_D];
    float z_in_i[NR_SSB_DCE_MAX_C * NR_SSB_DCE_MAX_D];
    float z_n_r[NR_SSB_DCE_MAX_C * NR_SSB_DCE_MAX_D];
    float z_n_i[NR_SSB_DCE_MAX_C * NR_SSB_DCE_MAX_D];
    float z_conv_r[NR_SSB_DCE_MAX_C * NR_SSB_DCE_MAX_D];
    float z_conv_i[NR_SSB_DCE_MAX_C * NR_SSB_DCE_MAX_D];

    /* U(1)-invariant real gate features & activations */
    float inv_feat[NR_SSB_DCE_MAX_INV * NR_SSB_DCE_MAX_D];
    float gate_h[NR_SSB_DCE_MAX_G * NR_SSB_DCE_MAX_D];
    float gate_h2[NR_SSB_DCE_MAX_G * NR_SSB_DCE_MAX_D];
    float gate_tmp[NR_SSB_DCE_MAX_G * NR_SSB_DCE_MAX_D];
    float gate_out[(2 * NR_SSB_DCE_MAX_C + 6) * NR_SSB_DCE_MAX_D];
} nr_ssb_delay_ce_workspace_t;

/* -------------------------------------------------------------------------
 * Lifecycle API
 * ------------------------------------------------------------------------- */

size_t nr_ssb_delay_ce_expected_floats(
    uint32_t D,
    uint32_t r0,
    uint32_t r1,
    uint32_t num_layers,
    uint32_t d_latent,
    uint32_t c_gate
);

int nr_ssb_delay_ce_init_from_buffer(
    nr_ssb_delay_ce_model_t *model,
    const nr_ssb_delay_ce_bin_header_t *hdr,
    const float *weights_buf,
    size_t num_floats
);

int nr_ssb_delay_ce_load_bin(nr_ssb_delay_ce_model_t *model, const char *filepath);

void nr_ssb_delay_ce_free(nr_ssb_delay_ce_model_t *model);

/* -------------------------------------------------------------------------
 * 3GPP TS 38.211 PBCH DM-RS generator (self-contained)
 * ------------------------------------------------------------------------- */

void nr_ssb_dce_generate_pbch_dmrs(
    uint16_t pci,
    uint8_t ibar_ssb,
    float dmrs_re[NR_SSB_DCE_NPILOTS],
    float dmrs_im[NR_SSB_DCE_NPILOTS]
);

/* -------------------------------------------------------------------------
 * Core Inference API (zero malloc, thread-safe with per-thread workspace)
 * ------------------------------------------------------------------------- */

/* Output layout is symbol-major (matching PyTorch vec_grid and OAI symbol buffers):
 *   h_out_re[m * 240 + k], h_out_im[m * 240 + k] for m in {0,1,2} (SSB sym 1,2,3), k in [0..239].
 */
int nr_ssb_delay_ce_estimate_from_pilots(
    const nr_ssb_delay_ce_model_t *model,
    nr_ssb_delay_ce_workspace_t *ws,
    const float rp_re[NR_SSB_DCE_NPILOTS],
    const float rp_im[NR_SSB_DCE_NPILOTS],
    uint16_t pci,
    float h_out_re[NR_SSB_DCE_GRID_SIZE],
    float h_out_im[NR_SSB_DCE_GRID_SIZE]
);

int nr_ssb_delay_ce_estimate_ssb_c16(
    const nr_ssb_delay_ce_model_t *model,
    nr_ssb_delay_ce_workspace_t *ws,
    const nr_ssb_dce_c16_t *const rx_ssb_sym[3],
    uint16_t pci,
    uint8_t ibar_ssb,
    float out_scale,
    nr_ssb_dce_c16_t *const dl_ch_est[3]
);

#ifdef __cplusplus
}
#endif

#endif /* NR_SSB_DELAY_CE_H */
