#ifndef NR_SSB_CE_TYPES_H
#define NR_SSB_CE_TYPES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 3GPP TS 38.211 SS/PBCH Block geometry constants */
#define NR_SSB_SC              240
#define NR_SSB_SYMS            4
#define NR_SSB_PBCH_SYMS       3
#define NR_SSB_RBS             20
#define NR_SSB_RB_SC           12
#define NR_SSB_PBCH_RBS        48
#define NR_SSB_PBCH_RE         576
#define NR_SSB_DMRS_RE         144
#define NR_SSB_COMB4_LEN       60
#define NR_SSB_GAP_RB_START    4
#define NR_SSB_GAP_RB_END      16
#define NR_SSB_L2_LO_END       48
#define NR_SSB_L2_HI_START     192
#define NR_SSB_L2_GAP_M_START  12
#define NR_SSB_L2_GAP_M_END    48

/* Model dimension upper bounds for static zero-malloc workspace */
#define NR_SSB_SP_IN_CH        5
#define NR_SSB_SP_DIM          4
#define NR_SSB_SP_HIDDEN       16
#define NR_SSB_SP_PATCH_IN     (NR_SSB_RB_SC * NR_SSB_SP_IN_CH) /* 60 */
#define NR_SSB_PATCH_OUT       (2 * NR_SSB_RB_SC)               /* 24 */
#define NR_SSB_MAX_D           64
#define NR_SSB_MAX_LAYERS      2
#define NR_SSB_MAX_GLOBAL_RANK 16
#define NR_SSB_MAX_TOKEN_MLP   128
#define NR_SSB_MAX_CHAN_MLP    256

#if defined(__GNUC__) || defined(__clang__)
#define NR_SSB_ALIGN32 __attribute__((aligned(32)))
#elif defined(_MSC_VER)
#define NR_SSB_ALIGN32 __declspec(align(32))
#else
#define NR_SSB_ALIGN32
#endif

/* OAI-compatible complex int16 (identical layout to OAI c16_t: { int16_t r, i; }) */
typedef struct {
    int16_t r;
    int16_t i;
} nr_c16_t;

/* Interleaved complex float32 */
typedef struct {
    float r;
    float i;
} nr_cf32_t;

/* Supported channel estimation models */
typedef enum {
    NR_SSB_CE_SP_SEPMIXER_V2_L1 = 1,
    NR_SSB_CE_SP_SEPMIXER_V2_L2 = 2,
    NR_SSB_CE_MLP_MIXER_L1      = 3
} nr_ssb_ce_model_t;

/* Error codes */
typedef enum {
    NR_SSB_CE_OK             = 0,
    NR_SSB_CE_ERR_NULL_PTR   = -1,
    NR_SSB_CE_ERR_BAD_ARG    = -2,
    NR_SSB_CE_ERR_BAD_MODEL  = -3,
    NR_SSB_CE_ERR_IO         = -4,
    NR_SSB_CE_ERR_FORMAT     = -5,
    NR_SSB_CE_ERR_CRC        = -6,
    NR_SSB_CE_ERR_ALLOC      = -7
} nr_ssb_ce_status_t;

/* Stage A deterministic SP front-end configuration (matches src/features/sp_frontend.py) */
typedef struct {
    int   l_pos;        /* default 13 */
    int   l_neg;        /* default 12 */
    float tau_low;      /* default 0.90f */
    float tau_gate;     /* default 0.25f */
    float omega_f_max;  /* default 0.15f */
    float dphi_t_max;   /* default 0.25f */
    float eps;          /* default 1e-8f */
} nr_ssb_sp_frontend_cfg_t;

/* Stage A outputs for a single SSB */
typedef struct {
    NR_SSB_ALIGN32 float     x_sp[NR_SSB_SP_IN_CH * NR_SSB_PBCH_RE]; /* [5][576] contiguous */
    NR_SSB_ALIGN32 float     z_sp_raw[NR_SSB_SP_DIM];
    NR_SSB_ALIGN32 float     z_sp_norm[NR_SSB_SP_DIM];
    NR_SSB_ALIGN32 nr_cf32_t p_576[NR_SSB_PBCH_RE];
    float                    scale;
    float                    omega_f;
    float                    dphi_t;
    float                    alpha_conf;
    float                    sigma_n_pre;
    float                    sigma_n;
} nr_ssb_sp_frontend_out_t;

/* Fixed-size zero-malloc scratch workspace (caller allocates on stack or per-thread struct) */
typedef struct {
    NR_SSB_ALIGN32 nr_cf32_t rx_pbch_3x240[NR_SSB_PBCH_SYMS * NR_SSB_SC];
    NR_SSB_ALIGN32 nr_cf32_t dmrs_conj[NR_SSB_DMRS_RE];
    uint8_t                  k_p[NR_SSB_DMRS_RE];
    uint8_t                  l_p[NR_SSB_DMRS_RE];

    /* Front-end buffers */
    nr_ssb_sp_frontend_out_t sp_out;
    NR_SSB_ALIGN32 float     ls_x_2x576[2 * NR_SSB_PBCH_RE];

    /* Token & block scratch buffers (32-byte aligned for AVX2) */
    NR_SSB_ALIGN32 float     tokens_a[NR_SSB_PBCH_RBS * NR_SSB_MAX_D];
    NR_SSB_ALIGN32 float     tokens_b[NR_SSB_PBCH_RBS * NR_SSB_MAX_D];
    NR_SSB_ALIGN32 float     tokens_c[NR_SSB_PBCH_RBS * NR_SSB_MAX_D];
    NR_SSB_ALIGN32 float     grid_a[NR_SSB_RBS * NR_SSB_PBCH_SYMS * NR_SSB_MAX_D];
    NR_SSB_ALIGN32 float     grid_b[NR_SSB_RBS * NR_SSB_PBCH_SYMS * NR_SSB_MAX_D];
    NR_SSB_ALIGN32 float     token_mlp_hid[NR_SSB_MAX_TOKEN_MLP * NR_SSB_MAX_D];
    NR_SSB_ALIGN32 float     chan_mlp_hid[NR_SSB_MAX_CHAN_MLP];
    NR_SSB_ALIGN32 float     film_params[NR_SSB_MAX_LAYERS * 2 * NR_SSB_MAX_D];
    NR_SSB_ALIGN32 float     g_rb[NR_SSB_PBCH_RBS];
    NR_SSB_ALIGN32 float     out_2x576[2 * NR_SSB_PBCH_RE];
} nr_ssb_ce_workspace_t;

#ifdef __cplusplus
}
#endif

#endif /* NR_SSB_CE_TYPES_H */
