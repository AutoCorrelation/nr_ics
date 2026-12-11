#if !defined(_POSIX_C_SOURCE) && !defined(_WIN32)
#define _POSIX_C_SOURCE 200112L
#endif

#include "../include/nr_ssb_ce_oai.h"

#include "../weights/sp_sepmixer_v2_l1_weights.h"
#include "../weights/sp_sepmixer_v2_l2_weights.h"
#include "../weights/mlp_mixer_l1_s48_weights.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32) || defined(_MSC_VER)
#include <malloc.h>
#endif

const nr_ssb_sp_sepmixer_v2_weights_t g_nr_sp_sepmixer_v2_l1_weights = NR_W_SP_V2_L1_INIT;
const nr_ssb_sp_sepmixer_v2_weights_t g_nr_sp_sepmixer_v2_l2_weights = NR_W_SP_V2_L2_INIT;
const nr_ssb_mlp_mixer_weights_t      g_nr_mlp_mixer_l1_s48_weights = NR_W_MLP_MIXER_L1_INIT;

static float *nr_alloc_aligned32(size_t bytes) {
#if defined(_WIN32) || defined(_MSC_VER)
    return (float *)_aligned_malloc(bytes, 32);
#elif defined(_POSIX_C_SOURCE) && (_POSIX_C_SOURCE >= 200112L)
    void *ptr = NULL;
    if (posix_memalign(&ptr, 32, bytes) != 0) {
        return NULL;
    }
    return (float *)ptr;
#else
    return (float *)malloc(bytes);
#endif
}

static void nr_free_aligned32(void *ptr) {
    if (!ptr) {
        return;
    }
#if defined(_WIN32) || defined(_MSC_VER)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

static int16_t nr_sat_f32_to_i16(float val) {
    long rounded;
    if (isnan(val)) {
        return 0;
    }
    if (val >= 32767.0f) {
        return INT16_MAX;
    }
    if (val <= -32768.0f) {
        return INT16_MIN;
    }
    rounded = lrintf(val);
    if (rounded > (long)INT16_MAX) {
        return INT16_MAX;
    }
    if (rounded < (long)INT16_MIN) {
        return INT16_MIN;
    }
    return (int16_t)rounded;
}

int nr_ssb_ce_init_builtin(nr_ssb_ce_ctx_t *ctx, nr_ssb_ce_model_t model) {
    if (!ctx) {
        return NR_SSB_CE_ERR_NULL_PTR;
    }
    memset(ctx, 0, sizeof(*ctx));
    ctx->sp_cfg = nr_ssb_sp_frontend_default_cfg();
    ctx->owned_payload = NULL;

    switch (model) {
    case NR_SSB_CE_SP_SEPMIXER_V2_L1:
        ctx->model_type = model;
        ctx->sp_sepmixer_w = g_nr_sp_sepmixer_v2_l1_weights;
        return NR_SSB_CE_OK;
    case NR_SSB_CE_SP_SEPMIXER_V2_L2:
        ctx->model_type = model;
        ctx->sp_sepmixer_w = g_nr_sp_sepmixer_v2_l2_weights;
        return NR_SSB_CE_OK;
    case NR_SSB_CE_MLP_MIXER_L1:
        ctx->model_type = model;
        ctx->mlp_mixer_w = g_nr_mlp_mixer_l1_s48_weights;
        return NR_SSB_CE_OK;
    default:
        return NR_SSB_CE_ERR_BAD_MODEL;
    }
}

static size_t nr_expected_sp_v2_floats(
    int L,
    int d,
    int rank,
    int d_se,
    int d_mlp)
{
    size_t n = 0;
    n += 4;                             /* mu_sp */
    n += 4;                             /* inv_std_sp */
    n += (size_t)d * 60;                /* input_proj_w */
    n += (size_t)d;                     /* input_proj_b */
    n += 48U * (size_t)d;               /* pos_embed */
    n += 64;                            /* sp_mlp_fc1_w (16 * 4) */
    n += 16;                            /* sp_mlp_fc1_b */
    n += 2U * (size_t)d * (size_t)L * 16U; /* sp_mlp_fc2_w */
    n += 2U * (size_t)d * (size_t)L;       /* sp_mlp_fc2_b */
    n += 48U * 16U;                     /* shrink_gate_w */
    n += 48U;                           /* shrink_gate_b */

    size_t per_layer = 0;
    per_layer += (size_t)d + (size_t)d;               /* norm1 */
    per_layer += 15U * (size_t)d + (size_t)d;         /* dwconv_tf */
    per_layer += 5U * (size_t)d + (size_t)d;          /* dwconv_dil */
    per_layer += (size_t)rank * 48U + (size_t)rank;   /* global_fc1 */
    per_layer += 48U * (size_t)rank + 48U;            /* global_fc2 */
    per_layer += (size_t)d + (size_t)d;               /* norm2 */
    per_layer += (size_t)d_se * (size_t)d + (size_t)d_se; /* se_fc1 */
    per_layer += (size_t)d * (size_t)d_se + (size_t)d;    /* se_fc2 */
    per_layer += (size_t)d_mlp * (size_t)d + (size_t)d_mlp; /* channel_fc1 */
    per_layer += (size_t)d * (size_t)d_mlp + (size_t)d;     /* channel_fc2 */
    n += (size_t)L * per_layer;

    n += (size_t)d + (size_t)d;         /* pre_head_norm */
    n += 24U * (size_t)d + 24U;         /* output_proj */
    return n;
}

static size_t nr_expected_mlp_mixer_floats(int L, int d, int tm, int cm) {
    size_t n = 0;
    n += (size_t)d * 24U + (size_t)d; /* input_proj */

    size_t per_layer = 0;
    per_layer += (size_t)d + (size_t)d;               /* norm1 */
    per_layer += (size_t)tm * 48U + (size_t)tm;       /* token_fc1 */
    per_layer += 48U * (size_t)tm + 48U;              /* token_fc2 */
    per_layer += (size_t)d + (size_t)d;               /* norm2 */
    per_layer += (size_t)cm * (size_t)d + (size_t)cm; /* channel_fc1 */
    per_layer += (size_t)d * (size_t)cm + (size_t)d;  /* channel_fc2 */
    n += (size_t)L * per_layer;

    n += (size_t)d + (size_t)d;         /* pre_head_norm */
    n += 24U * (size_t)d + 24U;         /* output_proj */
    return n;
}

static void nr_bind_sp_v2_ptrs(
    nr_ssb_sp_sepmixer_v2_weights_t *w,
    const float                     *buf)
{
    const float *p = buf;
    const int L    = w->num_layers;
    const int d    = w->d_model;
    const int rank = w->global_token_rank;
    const int d_se = w->d_se;
    const int d_mlp = w->d_mlp;

    w->mu_sp         = p; p += 4;
    w->inv_std_sp    = p; p += 4;
    w->input_proj_w  = p; p += (size_t)d * 60U;
    w->input_proj_b  = p; p += (size_t)d;
    w->pos_embed     = p; p += 48U * (size_t)d;
    w->sp_mlp_fc1_w  = p; p += 64;
    w->sp_mlp_fc1_b  = p; p += 16;
    w->sp_mlp_fc2_w  = p; p += 2U * (size_t)d * (size_t)L * 16U;
    w->sp_mlp_fc2_b  = p; p += 2U * (size_t)d * (size_t)L;
    w->shrink_gate_w = p; p += 48U * 16U;
    w->shrink_gate_b = p; p += 48U;

    for (int l = 0; l < L; ++l) {
        nr_ssb_sp_sepmixer_block_weights_t *blk = &w->blocks[l];
        blk->norm1_w       = p; p += (size_t)d;
        blk->norm1_b       = p; p += (size_t)d;
        blk->dwconv_tf_w   = p; p += 15U * (size_t)d;
        blk->dwconv_tf_b   = p; p += (size_t)d;
        blk->dwconv_dil_w  = p; p += 5U * (size_t)d;
        blk->dwconv_dil_b  = p; p += (size_t)d;
        blk->global_fc1_w  = p; p += (size_t)rank * 48U;
        blk->global_fc1_b  = p; p += (size_t)rank;
        blk->global_fc2_w  = p; p += 48U * (size_t)rank;
        blk->global_fc2_b  = p; p += 48U;
        blk->norm2_w       = p; p += (size_t)d;
        blk->norm2_b       = p; p += (size_t)d;
        blk->se_fc1_w      = p; p += (size_t)d_se * (size_t)d;
        blk->se_fc1_b      = p; p += (size_t)d_se;
        blk->se_fc2_w      = p; p += (size_t)d * (size_t)d_se;
        blk->se_fc2_b      = p; p += (size_t)d;
        blk->channel_fc1_w = p; p += (size_t)d_mlp * (size_t)d;
        blk->channel_fc1_b = p; p += (size_t)d_mlp;
        blk->channel_fc2_w = p; p += (size_t)d * (size_t)d_mlp;
        blk->channel_fc2_b = p; p += (size_t)d;
    }

    w->pre_head_norm_w = p; p += (size_t)d;
    w->pre_head_norm_b = p; p += (size_t)d;
    w->output_proj_w   = p; p += 24U * (size_t)d;
    w->output_proj_b   = p;
}

static void nr_bind_mlp_mixer_ptrs(
    nr_ssb_mlp_mixer_weights_t *w,
    const float                *buf)
{
    const float *p = buf;
    const int L  = w->num_layers;
    const int d  = w->d_model;
    const int tm = w->token_mlp_dim;
    const int cm = w->channel_mlp_dim;

    w->input_proj_w = p; p += (size_t)d * 24U;
    w->input_proj_b = p; p += (size_t)d;

    for (int l = 0; l < L; ++l) {
        nr_ssb_mlp_mixer_block_weights_t *blk = &w->blocks[l];
        blk->norm1_w       = p; p += (size_t)d;
        blk->norm1_b       = p; p += (size_t)d;
        blk->token_fc1_w   = p; p += (size_t)tm * 48U;
        blk->token_fc1_b   = p; p += (size_t)tm;
        blk->token_fc2_w   = p; p += 48U * (size_t)tm;
        blk->token_fc2_b   = p; p += 48U;
        blk->norm2_w       = p; p += (size_t)d;
        blk->norm2_b       = p; p += (size_t)d;
        blk->channel_fc1_w = p; p += (size_t)cm * (size_t)d;
        blk->channel_fc1_b = p; p += (size_t)cm;
        blk->channel_fc2_w = p; p += (size_t)d * (size_t)cm;
        blk->channel_fc2_b = p; p += (size_t)d;
    }

    w->pre_head_norm_w = p; p += (size_t)d;
    w->pre_head_norm_b = p; p += (size_t)d;
    w->output_proj_w   = p; p += 24U * (size_t)d;
    w->output_proj_b   = p;
}

int nr_ssb_ce_load_bin(nr_ssb_ce_ctx_t *ctx, const char *bin_path) {
    if (!ctx || !bin_path) {
        return NR_SSB_CE_ERR_NULL_PTR;
    }
    memset(ctx, 0, sizeof(*ctx));
    ctx->sp_cfg = nr_ssb_sp_frontend_default_cfg();

    FILE *fp = fopen(bin_path, "rb");
    if (!fp) {
        return NR_SSB_CE_ERR_IO;
    }

    nr_ssb_ce_bin_header_t hdr;
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1) {
        fclose(fp);
        return NR_SSB_CE_ERR_FORMAT;
    }

    if (hdr.magic != NR_SSB_CE_BIN_MAGIC || hdr.version != NR_SSB_CE_BIN_VERSION) {
        fclose(fp);
        return NR_SSB_CE_ERR_FORMAT;
    }
    if (hdr.num_layers == 0 || hdr.num_layers > NR_SSB_MAX_LAYERS ||
        hdr.d_model == 0 || hdr.d_model > NR_SSB_MAX_D) {
        fclose(fp);
        return NR_SSB_CE_ERR_FORMAT;
    }

    size_t expected_floats = 0;
    const int L = (int)hdr.num_layers;
    const int d = (int)hdr.d_model;

    if (hdr.model_type == NR_SSB_CE_SP_SEPMIXER_V2_L1 ||
        hdr.model_type == NR_SSB_CE_SP_SEPMIXER_V2_L2) {
        const int rank   = (int)hdr.aux_dim1;
        const int se_red = (int)hdr.aux_dim2;
        const int d_mlp  = (int)hdr.aux_dim3;
        if (hdr.in_channels != NR_SSB_SP_IN_CH ||
            rank < 0 || rank > NR_SSB_MAX_GLOBAL_RANK ||
            se_red <= 0 ||
            d_mlp <= 0 || d_mlp > NR_SSB_MAX_CHAN_MLP) {
            fclose(fp);
            return NR_SSB_CE_ERR_FORMAT;
        }
        const int d_se = (d / se_red > 1) ? (d / se_red) : 1;
        expected_floats = nr_expected_sp_v2_floats(L, d, rank, d_se, d_mlp);

        ctx->sp_sepmixer_w.num_layers        = L;
        ctx->sp_sepmixer_w.d_model           = d;
        ctx->sp_sepmixer_w.d_se              = d_se;
        ctx->sp_sepmixer_w.d_mlp             = d_mlp;
        ctx->sp_sepmixer_w.global_token_rank = rank;
        ctx->sp_sepmixer_w.bridge_gap        = (hdr.flags & 1U) ? 1 : 0;
        ctx->sp_sepmixer_w.use_sp_film       = (hdr.flags & 2U) ? 1 : 0;
        ctx->sp_sepmixer_w.use_shrink_gate   = (hdr.flags & 4U) ? 1 : 0;
        ctx->sp_sepmixer_w.residual_skip     = (hdr.flags & 8U) ? 1 : 0;
        if (ctx->sp_sepmixer_w.use_shrink_gate &&
            (!ctx->sp_sepmixer_w.use_sp_film || !ctx->sp_sepmixer_w.residual_skip)) {
            fclose(fp);
            return NR_SSB_CE_ERR_FORMAT;
        }
    } else if (hdr.model_type == NR_SSB_CE_MLP_MIXER_L1) {
        const int tm = (int)hdr.aux_dim1;
        const int cm = (int)hdr.aux_dim2;
        if (hdr.in_channels != 2U ||
            tm <= 0 || tm > NR_SSB_MAX_TOKEN_MLP ||
            cm <= 0 || cm > NR_SSB_MAX_CHAN_MLP) {
            fclose(fp);
            return NR_SSB_CE_ERR_FORMAT;
        }
        expected_floats = nr_expected_mlp_mixer_floats(L, d, tm, cm);

        ctx->mlp_mixer_w.num_layers      = L;
        ctx->mlp_mixer_w.d_model         = d;
        ctx->mlp_mixer_w.token_mlp_dim   = tm;
        ctx->mlp_mixer_w.channel_mlp_dim = cm;
    } else {
        fclose(fp);
        return NR_SSB_CE_ERR_BAD_MODEL;
    }

    if ((size_t)hdr.num_floats != expected_floats || expected_floats == 0) {
        fclose(fp);
        return NR_SSB_CE_ERR_FORMAT;
    }

    const size_t payload_bytes = expected_floats * sizeof(float);
    float *buf = nr_alloc_aligned32(payload_bytes);
    if (!buf) {
        fclose(fp);
        return NR_SSB_CE_ERR_ALLOC;
    }

    if (fread(buf, sizeof(float), expected_floats, fp) != expected_floats) {
        nr_free_aligned32(buf);
        fclose(fp);
        return NR_SSB_CE_ERR_IO;
    }
    fclose(fp);

    if (nr_ssb_crc32((const uint8_t *)buf, payload_bytes) != hdr.payload_crc32) {
        nr_free_aligned32(buf);
        return NR_SSB_CE_ERR_CRC;
    }

    ctx->model_type    = (nr_ssb_ce_model_t)hdr.model_type;
    ctx->owned_payload = buf;

    if (hdr.model_type == NR_SSB_CE_MLP_MIXER_L1) {
        nr_bind_mlp_mixer_ptrs(&ctx->mlp_mixer_w, buf);
    } else {
        nr_bind_sp_v2_ptrs(&ctx->sp_sepmixer_w, buf);
    }

    return NR_SSB_CE_OK;
}

void nr_ssb_ce_free(nr_ssb_ce_ctx_t *ctx) {
    if (!ctx) {
        return;
    }
    if (ctx->owned_payload) {
        nr_free_aligned32(ctx->owned_payload);
    }
    memset(ctx, 0, sizeof(*ctx));
}

int nr_ssb_ce_estimate_f32(
    const nr_ssb_ce_ctx_t *ctx,
    const nr_cf32_t       *rx_pbch_3x240,
    uint16_t               pci,
    uint8_t                i_bar_ssb,
    nr_cf32_t             *h_est_576_out,
    nr_ssb_ce_workspace_t *ws)
{
    if (!ctx || !rx_pbch_3x240 || !h_est_576_out || !ws) {
        return NR_SSB_CE_ERR_NULL_PTR;
    }

    if (ctx->model_type == NR_SSB_CE_SP_SEPMIXER_V2_L1 ||
        ctx->model_type == NR_SSB_CE_SP_SEPMIXER_V2_L2) {
        int rc = nr_ssb_sp_frontend_run(
            rx_pbch_3x240,
            pci,
            i_bar_ssb,
            &ctx->sp_cfg,
            ctx->sp_sepmixer_w.mu_sp,
            ctx->sp_sepmixer_w.inv_std_sp,
            &ws->sp_out,
            ws);
        if (rc != NR_SSB_CE_OK) {
            return rc;
        }
        rc = nr_ssb_sp_sepmixer_v2_forward(
            &ctx->sp_sepmixer_w,
            ws->sp_out.x_sp,
            ws->sp_out.z_sp_norm,
            ws->out_2x576,
            ws);
        if (rc != NR_SSB_CE_OK) {
            return rc;
        }
        nr_ssb_sp_restore_576(ws->out_2x576, ws->sp_out.p_576, ws->sp_out.scale, h_est_576_out);
        return NR_SSB_CE_OK;
    }

    if (ctx->model_type == NR_SSB_CE_MLP_MIXER_L1) {
        float scale = 0.0f;
        int rc = nr_ssb_ls_1d_interp_run(
            rx_pbch_3x240,
            pci,
            i_bar_ssb,
            ctx->sp_cfg.eps,
            ws->ls_x_2x576,
            &scale,
            ws);
        if (rc != NR_SSB_CE_OK) {
            return rc;
        }
        rc = nr_ssb_mlp_mixer_forward(
            &ctx->mlp_mixer_w,
            ws->ls_x_2x576,
            ws->out_2x576,
            ws);
        if (rc != NR_SSB_CE_OK) {
            return rc;
        }
        for (int i = 0; i < NR_SSB_PBCH_RE; ++i) {
            h_est_576_out[i].r = ws->out_2x576[i] * scale;
            h_est_576_out[i].i = ws->out_2x576[NR_SSB_PBCH_RE + i] * scale;
        }
        return NR_SSB_CE_OK;
    }

    return NR_SSB_CE_ERR_BAD_MODEL;
}

int nr_ssb_ce_estimate_oai_c16(
    const nr_ssb_ce_ctx_t *ctx,
    const nr_c16_t *const  rxdataF_pbch_syms[NR_SSB_PBCH_SYMS],
    int                    ssb_first_sc,
    int                    n_fft,
    uint16_t               pci,
    uint8_t                i_bar_ssb,
    float                  out_scale,
    nr_c16_t              *h_est_576_out,
    nr_c16_t              *h_est_ssb_3x240_out,
    nr_ssb_ce_workspace_t *ws)
{
    if (!ctx || !rxdataF_pbch_syms || !ws) {
        return NR_SSB_CE_ERR_NULL_PTR;
    }
    if (!rxdataF_pbch_syms[0] || !rxdataF_pbch_syms[1] || !rxdataF_pbch_syms[2]) {
        return NR_SSB_CE_ERR_NULL_PTR;
    }
    if (n_fft < 0 || (n_fft == 0 && ssb_first_sc < 0) || !isfinite(out_scale)) {
        return NR_SSB_CE_ERR_BAD_ARG;
    }

    for (int s = 0; s < NR_SSB_PBCH_SYMS; ++s) {
        const nr_c16_t *sym = rxdataF_pbch_syms[s];
        nr_cf32_t      *dst = ws->rx_pbch_3x240 + (size_t)s * NR_SSB_SC;
        for (int k = 0; k < NR_SSB_SC; ++k) {
            int sc = ssb_first_sc + k;
            if (n_fft > 0) {
                sc %= n_fft;
                if (sc < 0) {
                    sc += n_fft;
                }
            }
            dst[k].r = (float)sym[sc].r;
            dst[k].i = (float)sym[sc].i;
        }
    }

    NR_SSB_ALIGN32 nr_cf32_t h_est_576_f32[NR_SSB_PBCH_RE];
    int rc = nr_ssb_ce_estimate_f32(ctx, ws->rx_pbch_3x240, pci, i_bar_ssb, h_est_576_f32, ws);
    if (rc != NR_SSB_CE_OK) {
        return rc;
    }

    if (h_est_576_out != NULL) {
        for (int i = 0; i < NR_SSB_PBCH_RE; ++i) {
            h_est_576_out[i].r = nr_sat_f32_to_i16(h_est_576_f32[i].r * out_scale);
            h_est_576_out[i].i = nr_sat_f32_to_i16(h_est_576_f32[i].i * out_scale);
        }
    }

    if (h_est_ssb_3x240_out != NULL) {
        nr_ssb_scatter_576_to_3x240_c16(h_est_576_f32, out_scale, h_est_ssb_3x240_out);
    }

    return NR_SSB_CE_OK;
}

int nr_ssb_ce_has_avx2(void) {
#if defined(__AVX2__) && defined(__FMA__)
    return 1;
#else
    return 0;
#endif
}
