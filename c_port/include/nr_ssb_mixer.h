/*
 * nr_ssb_mixer.h
 *
 * Pure Linux C11 (zero external dependencies beyond -lm) 5G NR SSB PBCH DM-RS
 * neural channel estimator supporting both:
 *   1. NR_SSB_MIXER_SPECTRAL_DELAY_12X3 (236k params,  8.6M FLOPs — ultra-lightweight)
 *   2. NR_SSB_MIXER_PHASE_EQUIV_HYBRID  (494k params, 28.6M FLOPs — highest accuracy)
 *
 * Features:
 *   - LeakyReLU(negative_slope = 0.2) activation throughout
 *   - Exact RMS pilot-power scale-equivariance (invariant to arbitrary USRP/OAI AGC gain)
 *   - Multi-SNR (-8..+20 dB) & Multi-channel (TDL-B + TDL-D) unified weights
 *   - Zero dynamic allocation inside inference hot path (caller-supplied workspace)
 *   - Supports both runtime .bin weight loading and compile-time .h weight embedding
 *   - Provides both float32 core API and OAI-compatible c16_t 3-symbol SSB wrapper API
 */

#ifndef NR_SSB_MIXER_H
#define NR_SSB_MIXER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fixed 3GPP TS 38.211 SSB / PBCH geometry constants */
#define NR_SSB_NSC           240
#define NR_SSB_NSYM          3
#define NR_SSB_GRID_SIZE     (NR_SSB_NSC * NR_SSB_NSYM) /* 720 */
#define NR_SSB_NPILOTS       144
#define NR_SSB_NRB           20
#define NR_SSB_SC_PER_RB     12

/* Fixed model architectural dimensions */
#define NR_SSB_MIXER_D_MODEL      128
#define NR_SSB_MIXER_D_HALF       64
#define NR_SSB_MIXER_D_TOK_MIX    64
#define NR_SSB_MIXER_D_CH_MIX     256
#define NR_SSB_MIXER_NUM_LAYERS   3
#define NR_SSB_MIXER_STEM_CH      32
#define NR_SSB_MIXER_HEAD_CH      16
#define NR_SSB_MIXER_LRELU_SLOPE  0.2f
#define NR_SSB_MIXER_LN_EPS       1e-6f

/* Binary weight file header magic & version */
#define NR_SSB_MIXER_BIN_MAGIC    0x4D58534Eu /* "NSXM" little-endian */
#define NR_SSB_MIXER_BIN_VERSION  1u

typedef enum {
    NR_SSB_MIXER_SPECTRAL_DELAY_12X3 = 1,
    NR_SSB_MIXER_PHASE_EQUIV_HYBRID  = 2
} nr_ssb_mixer_arch_t;

/* OAI-compatible 16-bit complex sample (matches OAI complex16 / c16_t layout) */
typedef struct {
    int16_t r;
    int16_t i;
} nr_ssb_c16_t;

/* Binary file header (32 bytes, little-endian) */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t arch;
    uint32_t num_floats;
    uint32_t d_model;
    uint32_t num_layers;
    float    lrelu_slope;
    uint32_t reserved;
} nr_ssb_mixer_bin_header_t;

/* -------------------------------------------------------------------------
 * Weight views (point into contiguous float buffer — .bin or const .h array)
 * ------------------------------------------------------------------------- */

typedef struct {
    const float *ln1_w;       /* [128] */
    const float *ln1_b;       /* [128] */
    const float *delay_w_r;   /* [20 * 64] */
    const float *delay_w_i;   /* [20 * 64] */
    const float *gate_fc1_w;  /* [40 * 20] */
    const float *gate_fc1_b;  /* [40] */
    const float *gate_fc2_w;  /* [40 * 40] */
    const float *gate_fc2_b;  /* [40] */
    const float *ln2_w;       /* [128] */
    const float *ln2_b;       /* [128] */
    const float *ch_fc1_w;    /* [256 * 128] */
    const float *ch_fc1_b;    /* [256] */
    const float *ch_fc2_w;    /* [128 * 256] */
    const float *ch_fc2_b;    /* [128] */
} nr_ssb_spectral_block_w_t;

typedef struct {
    const float *ln1_w;       /* [128] */
    const float *ln1_b;       /* [128] */
    const float *c1_wr;       /* [64 * 20] */
    const float *c1_br;       /* [64] */
    const float *c1_wi;       /* [64 * 20] */
    const float *c1_bi;       /* [64] */
    const float *c2_wr;       /* [20 * 64] */
    const float *c2_br;       /* [20] */
    const float *c2_wi;       /* [20 * 64] */
    const float *c2_bi;       /* [20] */
    const float *ln2_w;       /* [128] */
    const float *ln2_b;       /* [128] */
    const float *ch_fc1_w;    /* [256 * 128] */
    const float *ch_fc1_b;    /* [256] */
    const float *ch_fc2_w;    /* [128 * 256] */
    const float *ch_fc2_b;    /* [128] */
} nr_ssb_complex_block_w_t;

typedef struct {
    nr_ssb_mixer_arch_t arch;
    float lrelu_slope;

    /* Owned heap buffer when loaded via .bin; NULL when initialized from static .h array */
    float *owned_blob;
    const float *blob;
    size_t num_floats;

    /* Phase derotation gate params (phase_equiv_hybrid only) */
    float gate_alpha_f;
    float gate_beta_f;
    float gate_alpha_t;
    float gate_beta_t;

    /* Stem weights */
    const float *stem_conv0_w;  /* spectral: [128,2,12,3]; hybrid: [32,2,5,3] */
    const float *stem_conv0_b;  /* spectral: [128];        hybrid: [32] */
    const float *stem_conv1_w;  /* hybrid only: [128,32,16,3] */
    const float *stem_conv1_b;  /* hybrid only: [128] */

    /* Positional embedding [20 * 128] */
    const float *pos_emb;

    /* Mixer blocks:
     *   spectral_delay_12x3: spec_blk[0..2]
     *   phase_equiv_hybrid:  comp_blk[0] (layer 0), spec_blk[0] (layer 1), comp_blk[1] (layer 2)
     */
    nr_ssb_spectral_block_w_t spec_blk[3];
    nr_ssb_complex_block_w_t  comp_blk[2];

    /* Final norm [128] */
    const float *final_ln_w;
    const float *final_ln_b;

    /* Head weights */
    const float *head_w;        /* spectral: [72 * 128]; hybrid head_proj: [576 * 128] */
    const float *head_b;        /* spectral: [72];       hybrid head_proj: [576] */
    const float *ref_conv0_w;   /* hybrid only: [16,16,5,3] */
    const float *ref_conv0_b;   /* hybrid only: [16] */
    const float *ref_conv1_w;   /* hybrid only: [2,16,3,3] */
    const float *ref_conv1_b;   /* hybrid only: [2] */
} nr_ssb_mixer_model_t;

/* Caller-allocated scratchpad (~160 KB) for zero-malloc real-time inference */
typedef struct {
    float rp_norm_re[NR_SSB_NPILOTS];
    float rp_norm_im[NR_SSB_NPILOTS];

    /* [2][240][3] grids */
    float grid_in[2 * NR_SSB_GRID_SIZE];
    float grid_base[2 * NR_SSB_GRID_SIZE];
    float grid_delta[2 * NR_SSB_GRID_SIZE];

    /* Hybrid stem & refinement intermediates */
    float stem_mid[NR_SSB_MIXER_STEM_CH * NR_SSB_GRID_SIZE]; /* [32][240][3] = 23040 floats */
    float head_mid[NR_SSB_MIXER_HEAD_CH * NR_SSB_GRID_SIZE]; /* [16][240][3] = 11520 floats */
    float ref_mid[NR_SSB_MIXER_HEAD_CH * NR_SSB_GRID_SIZE];  /* [16][240][3] = 11520 floats */

    /* Token buffers [20][128] */
    float tok[NR_SSB_NRB * NR_SSB_MIXER_D_MODEL];
    float tok_ln[NR_SSB_NRB * NR_SSB_MIXER_D_MODEL];

    /* Spectral delay DFT buffers [20][64] */
    float dft_r[NR_SSB_NRB * NR_SSB_MIXER_D_HALF];
    float dft_i[NR_SSB_NRB * NR_SSB_MIXER_D_HALF];
    float dft_fr[NR_SSB_NRB * NR_SSB_MIXER_D_HALF];
    float dft_fi[NR_SSB_NRB * NR_SSB_MIXER_D_HALF];

    /* Complex token mixer hidden buffers [64][64] */
    float ctok_ur[NR_SSB_MIXER_D_HALF * NR_SSB_MIXER_D_TOK_MIX];
    float ctok_ui[NR_SSB_MIXER_D_HALF * NR_SSB_MIXER_D_TOK_MIX];

    /* Channel MLP hidden buffer [256] */
    float ch_hid[NR_SSB_MIXER_D_CH_MIX];
} nr_ssb_mixer_workspace_t;

/* -------------------------------------------------------------------------
 * Lifecycle API (.bin file loader & static .h header initializer)
 * ------------------------------------------------------------------------- */

/* Return expected number of float32 weights for a given architecture. */
size_t nr_ssb_mixer_expected_floats(nr_ssb_mixer_arch_t arch);

/* Initialize model from a static float array (e.g. exported C header). Returns 0 on success. */
int nr_ssb_mixer_init_from_buffer(
    nr_ssb_mixer_model_t *model,
    nr_ssb_mixer_arch_t arch,
    const float *weights_buf,
    size_t num_floats,
    float lrelu_slope
);

/* Load model weights from exported .bin file. Caller must call nr_ssb_mixer_free(). Returns 0 on success. */
int nr_ssb_mixer_load_bin(nr_ssb_mixer_model_t *model, const char *filepath);

/* Release heap memory if loaded via nr_ssb_mixer_load_bin(). Safe to call on header-initialized models. */
void nr_ssb_mixer_free(nr_ssb_mixer_model_t *model);

/* -------------------------------------------------------------------------
 * 3GPP TS 38.211 PBCH DM-RS & LS-2D helpers
 * ------------------------------------------------------------------------- */

/* Generate 144 unit-modulus QPSK PBCH DM-RS reference symbols per TS 38.211 §7.4.1.4.1.
 *   pci:      Physical Cell ID in [0, 1007]
 *   ibar_ssb: i_bar_SSB = i_ssb + 4 * n_hf (for L_max=4) or i_ssb & 7 (for L_max=8,64)
 */
void nr_ssb_generate_pbch_dmrs(
    uint16_t pci,
    uint8_t ibar_ssb,
    float dmrs_re[NR_SSB_NPILOTS],
    float dmrs_im[NR_SSB_NPILOTS]
);

/* Exact 2D linear interpolation (boundary_mode="hold") on 144 de-rotated pilots -> [2][240][3] grid. */
void nr_ssb_ls2d_interpolate(
    const float rp_re[NR_SSB_NPILOTS],
    const float rp_im[NR_SSB_NPILOTS],
    uint16_t pci,
    float grid_out[2 * NR_SSB_GRID_SIZE]
);

/* -------------------------------------------------------------------------
 * Core Inference API (zero malloc, thread-safe with per-thread workspace)
 * ------------------------------------------------------------------------- */

/* Estimate 240x3 SSB PBCH channel from 144 de-rotated float32 pilots r_p = y_p * conj(x_p).
 *
 * Output layout is symbol-major (matching PyTorch vec_grid and OAI symbol buffers):
 *   h_out_re[m * 240 + k], h_out_im[m * 240 + k]  for m in {0,1,2} (SSB sym 1,2,3), k in [0..239].
 * Returns 0 on success.
 */
int nr_ssb_mixer_estimate_from_pilots(
    const nr_ssb_mixer_model_t *model,
    nr_ssb_mixer_workspace_t *ws,
    const float rp_re[NR_SSB_NPILOTS],
    const float rp_im[NR_SSB_NPILOTS],
    uint16_t pci,
    float h_out_re[NR_SSB_GRID_SIZE],
    float h_out_im[NR_SSB_GRID_SIZE]
);

/* OAI-compatible 3-symbol c16_t SSB wrapper:
 *   - Extracts 144 PBCH DM-RS REs from 3 received SSB OFDM symbols (SSB sym 1, 2, 3)
 *   - Generates 3GPP TS 38.211 PBCH DM-RS QPSK sequence and de-rotates (r_p = y_p * conj(x_p))
 *   - Applies RMS scale-equivariant neural mixing in float32
 *   - Saturates and writes 3x240 complex16 estimates into dl_ch_est_ssb[m][k]
 *
 *   rx_ssb_sym[3]: pointers to the 240 SSB subcarriers for SSB symbols 1, 2, 3 (each length >= 240)
 *   dl_ch_est[3]:  output pointers for estimated channel of SSB symbols 1, 2, 3 (each length >= 240)
 *   dmrs_scale:    optional scaling factor applied to output to match OAI's Q-format (use 1.0f for unity)
 */
int nr_ssb_mixer_estimate_ssb_c16(
    const nr_ssb_mixer_model_t *model,
    nr_ssb_mixer_workspace_t *ws,
    const nr_ssb_c16_t *const rx_ssb_sym[3],
    uint16_t pci,
    uint8_t ibar_ssb,
    float out_scale,
    nr_ssb_c16_t *const dl_ch_est[3]
);

#ifdef __cplusplus
}
#endif

#endif /* NR_SSB_MIXER_H */
