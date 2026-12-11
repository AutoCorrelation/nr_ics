#include "../include/nr_ssb_ce_oai.h"
#include "nr_ssb_avx2_kernels.h"

int nr_ssb_mlp_mixer_forward(
    const nr_ssb_mlp_mixer_weights_t *w,
    const float                      *x_2x576,
    float                            *h_norm_2x576_out,
    nr_ssb_ce_workspace_t            *ws)
{
    if (!w || !x_2x576 || !h_norm_2x576_out || !ws) {
        return NR_SSB_CE_ERR_NULL_PTR;
    }
    if (w->num_layers <= 0 || w->num_layers > NR_SSB_MAX_LAYERS ||
        w->d_model <= 0 || w->d_model > NR_SSB_MAX_D ||
        w->token_mlp_dim <= 0 || w->token_mlp_dim > NR_SSB_MAX_TOKEN_MLP ||
        w->channel_mlp_dim <= 0 || w->channel_mlp_dim > NR_SSB_MAX_CHAN_MLP) {
        return NR_SSB_CE_ERR_BAD_ARG;
    }

    const int d = w->d_model;
    float *x_tok    = ws->tokens_a;
    float *h_norm   = ws->tokens_b;
    float *tokens_c = ws->tokens_c;

    /* 1. _patchify([2][576] -> [48][24]) -> input_proj (24 -> d) */
    for (int rb = 0; rb < NR_SSB_PBCH_RBS; ++rb) {
        NR_SSB_ALIGN32 float patch[NR_SSB_PATCH_OUT];
        for (int c = 0; c < 2; ++c) {
            const float *src = x_2x576 + (size_t)c * NR_SSB_PBCH_RE + (size_t)rb * NR_SSB_RB_SC;
            float       *dst = patch + (size_t)c * NR_SSB_RB_SC;
            for (int s = 0; s < NR_SSB_RB_SC; ++s) {
                dst[s] = src[s];
            }
        }
        nr_linear_vec_f32(
            patch,
            w->input_proj_w,
            w->input_proj_b,
            x_tok + (size_t)rb * (size_t)d,
            NR_SSB_PATCH_OUT,
            d);
    }

    /* 2. MixerBlock layers */
    for (int l = 0; l < w->num_layers; ++l) {
        const nr_ssb_mlp_mixer_block_weights_t *blk = &w->blocks[l];

        /* Token-mixing MLP */
        for (int t = 0; t < NR_SSB_PBCH_RBS; ++t) {
            nr_layernorm_f32(
                x_tok + (size_t)t * (size_t)d,
                blk->norm1_w,
                blk->norm1_b,
                h_norm + (size_t)t * (size_t)d,
                d,
                1e-5f);
        }
        nr_token_axis_linear_f32(
            h_norm,
            blk->token_fc1_w,
            blk->token_fc1_b,
            ws->token_mlp_hid,
            NR_SSB_PBCH_RBS,
            w->token_mlp_dim,
            d);
        nr_gelu_exact_inplace_f32(ws->token_mlp_hid, w->token_mlp_dim * d);
        nr_token_axis_linear_f32(
            ws->token_mlp_hid,
            blk->token_fc2_w,
            blk->token_fc2_b,
            tokens_c,
            w->token_mlp_dim,
            NR_SSB_PBCH_RBS,
            d);
        nr_vec_add_f32(x_tok, tokens_c, x_tok, NR_SSB_PBCH_RBS * d);

        /* Channel-mixing MLP */
        for (int t = 0; t < NR_SSB_PBCH_RBS; ++t) {
            nr_layernorm_f32(
                x_tok + (size_t)t * (size_t)d,
                blk->norm2_w,
                blk->norm2_b,
                h_norm + (size_t)t * (size_t)d,
                d,
                1e-5f);
            nr_linear_vec_f32(
                h_norm + (size_t)t * (size_t)d,
                blk->channel_fc1_w,
                blk->channel_fc1_b,
                ws->chan_mlp_hid,
                d,
                w->channel_mlp_dim);
            nr_gelu_exact_inplace_f32(ws->chan_mlp_hid, w->channel_mlp_dim);
            nr_linear_vec_f32(
                ws->chan_mlp_hid,
                blk->channel_fc2_w,
                blk->channel_fc2_b,
                tokens_c + (size_t)t * (size_t)d,
                w->channel_mlp_dim,
                d);
        }
        nr_vec_add_f32(x_tok, tokens_c, x_tok, NR_SSB_PBCH_RBS * d);
    }

    /* 3. pre_head_norm -> output_proj (d -> 24) -> _unpatchify to [2][576] */
    for (int rb = 0; rb < NR_SSB_PBCH_RBS; ++rb) {
        NR_SSB_ALIGN32 float norm_tok[NR_SSB_MAX_D];
        NR_SSB_ALIGN32 float out_tok[NR_SSB_PATCH_OUT];
        nr_layernorm_f32(
            x_tok + (size_t)rb * (size_t)d,
            w->pre_head_norm_w,
            w->pre_head_norm_b,
            norm_tok,
            d,
            1e-5f);
        nr_linear_vec_f32(norm_tok, w->output_proj_w, w->output_proj_b, out_tok, d, NR_SSB_PATCH_OUT);

        for (int ri = 0; ri < 2; ++ri) {
            const float *src = out_tok + (size_t)ri * NR_SSB_RB_SC;
            float       *dst = h_norm_2x576_out + (size_t)ri * NR_SSB_PBCH_RE + (size_t)rb * NR_SSB_RB_SC;
            for (int s = 0; s < NR_SSB_RB_SC; ++s) {
                dst[s] = src[s];
            }
        }
    }

    return NR_SSB_CE_OK;
}
