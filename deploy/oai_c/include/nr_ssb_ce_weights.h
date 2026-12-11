#ifndef NR_SSB_CE_WEIGHTS_H
#define NR_SSB_CE_WEIGHTS_H

#include "nr_ssb_ce_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Binary weight file header ("NRCE", version 1) */
#define NR_SSB_CE_BIN_MAGIC    0x4543524EU /* 'N','R','C','E' little-endian */
#define NR_SSB_CE_BIN_VERSION  1U

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t model_type;        /* nr_ssb_ce_model_t */
    uint32_t num_layers;
    uint32_t d_model;
    uint32_t in_channels;
    uint32_t aux_dim1;          /* SP-SepMixer: global_token_rank (16); MLP-Mixer: token_mlp_dim (128) */
    uint32_t aux_dim2;          /* SP-SepMixer: se_reduction (4);       MLP-Mixer: channel_mlp_dim (256) */
    uint32_t aux_dim3;          /* SP-SepMixer: channel_mlp_dim (2*d);  MLP-Mixer: 0 */
    uint32_t flags;             /* bit 0: bridge_gap, bit 1: use_sp_film, bit 2: use_shrink_gate, bit 3: residual_skip */
    uint32_t num_floats;        /* total float32 count in payload following header */
    uint32_t payload_crc32;     /* IEEE 802.3 CRC32 over payload bytes */
} nr_ssb_ce_bin_header_t;

/* Per-layer weight pointers for SP-SepMixer v2 ConvSepSSBBlock.
 * Layout conventions (AVX2-friendly):
 *   - All Linear(in_f, out_f) weights are row-major [out_f][in_f].
 *   - dwconv_tf_w  is channel-last [5][3][d_model] (transposed from PyTorch [d, 1, 5, 3]).
 *   - dwconv_dil_w is channel-last [5][d_model]    (transposed from PyTorch [d, 1, 5, 1]).
 */
typedef struct {
    const float *norm1_w;        /* [d] */
    const float *norm1_b;        /* [d] */
    const float *dwconv_tf_w;    /* [5 * 3 * d] */
    const float *dwconv_tf_b;    /* [d] */
    const float *dwconv_dil_w;   /* [5 * d] */
    const float *dwconv_dil_b;   /* [d] */
    const float *global_fc1_w;   /* [global_rank * 48] */
    const float *global_fc1_b;   /* [global_rank] */
    const float *global_fc2_w;   /* [48 * global_rank] */
    const float *global_fc2_b;   /* [48] */
    const float *norm2_w;        /* [d] */
    const float *norm2_b;        /* [d] */
    const float *se_fc1_w;       /* [d_se * d] */
    const float *se_fc1_b;       /* [d_se] */
    const float *se_fc2_w;       /* [d * d_se] */
    const float *se_fc2_b;       /* [d] */
    const float *channel_fc1_w;  /* [d_mlp * d] */
    const float *channel_fc1_b;  /* [d_mlp] */
    const float *channel_fc2_w;  /* [d * d_mlp] */
    const float *channel_fc2_b;  /* [d] */
} nr_ssb_sp_sepmixer_block_weights_t;

typedef struct {
    int   num_layers;            /* 1 or 2 */
    int   d_model;               /* 48 or 40 */
    int   d_se;                  /* d_model / se_reduction */
    int   d_mlp;                 /* 2 * d_model */
    int   global_token_rank;     /* 16 (0 disables global branch) */
    int   bridge_gap;            /* 1 = bridge_gap, 0 = zero_gap */
    int   use_sp_film;           /* 1 */
    int   use_shrink_gate;       /* 1 */
    int   residual_skip;         /* 1 */

    const float *mu_sp;          /* [4] */
    const float *inv_std_sp;     /* [4] = 1.0f / max(std_sp, 1e-8f) */

    const float *input_proj_w;   /* [d * 60] */
    const float *input_proj_b;   /* [d] */
    const float *pos_embed;      /* [48 * d] */

    const float *sp_mlp_fc1_w;   /* [16 * 4] */
    const float *sp_mlp_fc1_b;   /* [16] */
    const float *sp_mlp_fc2_w;   /* [(2 * d * L) * 16] */
    const float *sp_mlp_fc2_b;   /* [2 * d * L] */
    const float *shrink_gate_w;  /* [48 * 16] */
    const float *shrink_gate_b;  /* [48] */

    nr_ssb_sp_sepmixer_block_weights_t blocks[NR_SSB_MAX_LAYERS];

    const float *pre_head_norm_w; /* [d] */
    const float *pre_head_norm_b; /* [d] */
    const float *output_proj_w;   /* [24 * d] */
    const float *output_proj_b;   /* [24] */
} nr_ssb_sp_sepmixer_v2_weights_t;

/* Per-layer weight pointers for MLP-Mixer MixerBlock */
typedef struct {
    const float *norm1_w;        /* [d] */
    const float *norm1_b;        /* [d] */
    const float *token_fc1_w;    /* [token_mlp_dim * 48] */
    const float *token_fc1_b;    /* [token_mlp_dim] */
    const float *token_fc2_w;    /* [48 * token_mlp_dim] */
    const float *token_fc2_b;    /* [48] */
    const float *norm2_w;        /* [d] */
    const float *norm2_b;        /* [d] */
    const float *channel_fc1_w;  /* [channel_mlp_dim * d] */
    const float *channel_fc1_b;  /* [channel_mlp_dim] */
    const float *channel_fc2_w;  /* [d * channel_mlp_dim] */
    const float *channel_fc2_b;  /* [d] */
} nr_ssb_mlp_mixer_block_weights_t;

typedef struct {
    int   num_layers;            /* 1 */
    int   d_model;               /* 64 */
    int   token_mlp_dim;         /* 128 */
    int   channel_mlp_dim;       /* 256 */

    const float *input_proj_w;   /* [d * 24] */
    const float *input_proj_b;   /* [d] */

    nr_ssb_mlp_mixer_block_weights_t blocks[NR_SSB_MAX_LAYERS];

    const float *pre_head_norm_w; /* [d] */
    const float *pre_head_norm_b; /* [d] */
    const float *output_proj_w;   /* [24 * d] */
    const float *output_proj_b;   /* [24] */
} nr_ssb_mlp_mixer_weights_t;

/* Built-in weight descriptors (defined in nr_ssb_ce_oai_api.c via generated headers) */
extern const nr_ssb_sp_sepmixer_v2_weights_t g_nr_sp_sepmixer_v2_l1_weights;
extern const nr_ssb_sp_sepmixer_v2_weights_t g_nr_sp_sepmixer_v2_l2_weights;
extern const nr_ssb_mlp_mixer_weights_t      g_nr_mlp_mixer_l1_s48_weights;

#ifdef __cplusplus
}
#endif

#endif /* NR_SSB_CE_WEIGHTS_H */
