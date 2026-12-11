#include "../include/nr_ssb_ce_oai.h"
#include "nr_ssb_avx2_kernels.h"

#include <string.h>

static void nr_ssb_scatter_to_grid(
    const float *tokens_48xd,
    float       *grid_20x3xd,
    int          d,
    int          bridge_gap)
{
    for (int r = 0; r < NR_SSB_RBS; ++r) {
        memcpy(
            grid_20x3xd + (size_t)(r * NR_SSB_PBCH_SYMS + 0) * (size_t)d,
            tokens_48xd + (size_t)r * (size_t)d,
            (size_t)d * sizeof(float));
        memcpy(
            grid_20x3xd + (size_t)(r * NR_SSB_PBCH_SYMS + 2) * (size_t)d,
            tokens_48xd + (size_t)(28 + r) * (size_t)d,
            (size_t)d * sizeof(float));
    }

    for (int r = 0; r < NR_SSB_GAP_RB_START; ++r) {
        memcpy(
            grid_20x3xd + (size_t)(r * NR_SSB_PBCH_SYMS + 1) * (size_t)d,
            tokens_48xd + (size_t)(20 + r) * (size_t)d,
            (size_t)d * sizeof(float));
    }

    for (int r = NR_SSB_GAP_RB_START; r < NR_SSB_GAP_RB_END; ++r) {
        float *dst = grid_20x3xd + (size_t)(r * NR_SSB_PBCH_SYMS + 1) * (size_t)d;
        if (bridge_gap) {
            const float *c0 = tokens_48xd + (size_t)r * (size_t)d;
            const float *c2 = tokens_48xd + (size_t)(28 + r) * (size_t)d;
            for (int c = 0; c < d; ++c) {
                dst[c] = 0.5f * (c0[c] + c2[c]);
            }
        } else {
            memset(dst, 0, (size_t)d * sizeof(float));
        }
    }

    for (int r = NR_SSB_GAP_RB_END; r < NR_SSB_RBS; ++r) {
        memcpy(
            grid_20x3xd + (size_t)(r * NR_SSB_PBCH_SYMS + 1) * (size_t)d,
            tokens_48xd + (size_t)(24 + (r - NR_SSB_GAP_RB_END)) * (size_t)d,
            (size_t)d * sizeof(float));
    }
}

static void nr_ssb_gather_from_grid(
    const float *grid_20x3xd,
    float       *tokens_48xd,
    int          d)
{
    for (int r = 0; r < NR_SSB_RBS; ++r) {
        memcpy(
            tokens_48xd + (size_t)r * (size_t)d,
            grid_20x3xd + (size_t)(r * NR_SSB_PBCH_SYMS + 0) * (size_t)d,
            (size_t)d * sizeof(float));
        memcpy(
            tokens_48xd + (size_t)(28 + r) * (size_t)d,
            grid_20x3xd + (size_t)(r * NR_SSB_PBCH_SYMS + 2) * (size_t)d,
            (size_t)d * sizeof(float));
    }

    for (int r = 0; r < NR_SSB_GAP_RB_START; ++r) {
        memcpy(
            tokens_48xd + (size_t)(20 + r) * (size_t)d,
            grid_20x3xd + (size_t)(r * NR_SSB_PBCH_SYMS + 1) * (size_t)d,
            (size_t)d * sizeof(float));
    }

    for (int r = NR_SSB_GAP_RB_END; r < NR_SSB_RBS; ++r) {
        memcpy(
            tokens_48xd + (size_t)(24 + (r - NR_SSB_GAP_RB_END)) * (size_t)d,
            grid_20x3xd + (size_t)(r * NR_SSB_PBCH_SYMS + 1) * (size_t)d,
            (size_t)d * sizeof(float));
    }
}

static void nr_ssb_dwconv_tf_5x3(
    const float *grid_in,
    const float *w_5x3xd,
    const float *b_d,
    float       *grid_out,
    int          d)
{
    for (int r = 0; r < NR_SSB_RBS; ++r) {
        for (int col = 0; col < NR_SSB_PBCH_SYMS; ++col) {
            float *out_pix = grid_out + (size_t)(r * NR_SSB_PBCH_SYMS + col) * (size_t)d;

#if defined(__AVX2__) && defined(__FMA__)
            int c = 0;
            for (; c + 8 <= d; c += 8) {
                __m256 acc = _mm256_loadu_ps(b_d + c);
                for (int kf = 0; kf < 5; ++kf) {
                    const int ir = r + kf - 2;
                    if (ir < 0 || ir >= NR_SSB_RBS) {
                        continue;
                    }
                    for (int kt = 0; kt < 3; ++kt) {
                        const int ic = col + kt - 1;
                        if (ic < 0 || ic >= NR_SSB_PBCH_SYMS) {
                            continue;
                        }
                        const float *in_pix = grid_in + (size_t)(ir * NR_SSB_PBCH_SYMS + ic) * (size_t)d;
                        const float *w_pix  = w_5x3xd + (size_t)(kf * 3 + kt) * (size_t)d;
                        __m256 vin = _mm256_loadu_ps(in_pix + c);
                        __m256 vw  = _mm256_loadu_ps(w_pix + c);
                        acc = _mm256_fmadd_ps(vin, vw, acc);
                    }
                }
                _mm256_storeu_ps(out_pix + c, acc);
            }
            for (; c < d; ++c) {
                float acc = b_d[c];
                for (int kf = 0; kf < 5; ++kf) {
                    const int ir = r + kf - 2;
                    if (ir < 0 || ir >= NR_SSB_RBS) {
                        continue;
                    }
                    for (int kt = 0; kt < 3; ++kt) {
                        const int ic = col + kt - 1;
                        if (ic < 0 || ic >= NR_SSB_PBCH_SYMS) {
                            continue;
                        }
                        const float *in_pix = grid_in + (size_t)(ir * NR_SSB_PBCH_SYMS + ic) * (size_t)d;
                        const float *w_pix  = w_5x3xd + (size_t)(kf * 3 + kt) * (size_t)d;
                        acc += in_pix[c] * w_pix[c];
                    }
                }
                out_pix[c] = acc;
            }
#else
            for (int c = 0; c < d; ++c) {
                out_pix[c] = b_d[c];
            }
            for (int kf = 0; kf < 5; ++kf) {
                const int ir = r + kf - 2;
                if (ir < 0 || ir >= NR_SSB_RBS) {
                    continue;
                }
                for (int kt = 0; kt < 3; ++kt) {
                    const int ic = col + kt - 1;
                    if (ic < 0 || ic >= NR_SSB_PBCH_SYMS) {
                        continue;
                    }
                    const float *in_pix = grid_in + (size_t)(ir * NR_SSB_PBCH_SYMS + ic) * (size_t)d;
                    const float *w_pix  = w_5x3xd + (size_t)(kf * 3 + kt) * (size_t)d;
                    for (int c = 0; c < d; ++c) {
                        out_pix[c] += in_pix[c] * w_pix[c];
                    }
                }
            }
#endif
        }
    }
}

static void nr_ssb_dwconv_dil_5x1(
    const float *grid_in,
    const float *w_5xd,
    const float *b_d,
    float       *grid_out,
    int          d)
{
    for (int r = 0; r < NR_SSB_RBS; ++r) {
        for (int col = 0; col < NR_SSB_PBCH_SYMS; ++col) {
            float *out_pix = grid_out + (size_t)(r * NR_SSB_PBCH_SYMS + col) * (size_t)d;

#if defined(__AVX2__) && defined(__FMA__)
            int c = 0;
            for (; c + 8 <= d; c += 8) {
                __m256 acc = _mm256_loadu_ps(b_d + c);
                for (int kf = 0; kf < 5; ++kf) {
                    const int ir = r + kf * 3 - 6;
                    if (ir < 0 || ir >= NR_SSB_RBS) {
                        continue;
                    }
                    const float *in_pix = grid_in + (size_t)(ir * NR_SSB_PBCH_SYMS + col) * (size_t)d;
                    const float *w_pix  = w_5xd + (size_t)kf * (size_t)d;
                    __m256 vin = _mm256_loadu_ps(in_pix + c);
                    __m256 vw  = _mm256_loadu_ps(w_pix + c);
                    acc = _mm256_fmadd_ps(vin, vw, acc);
                }
                _mm256_storeu_ps(out_pix + c, acc);
            }
            for (; c < d; ++c) {
                float acc = b_d[c];
                for (int kf = 0; kf < 5; ++kf) {
                    const int ir = r + kf * 3 - 6;
                    if (ir < 0 || ir >= NR_SSB_RBS) {
                        continue;
                    }
                    const float *in_pix = grid_in + (size_t)(ir * NR_SSB_PBCH_SYMS + col) * (size_t)d;
                    const float *w_pix  = w_5xd + (size_t)kf * (size_t)d;
                    acc += in_pix[c] * w_pix[c];
                }
                out_pix[c] = acc;
            }
#else
            for (int c = 0; c < d; ++c) {
                out_pix[c] = b_d[c];
            }
            for (int kf = 0; kf < 5; ++kf) {
                const int ir = r + kf * 3 - 6;
                if (ir < 0 || ir >= NR_SSB_RBS) {
                    continue;
                }
                const float *in_pix = grid_in + (size_t)(ir * NR_SSB_PBCH_SYMS + col) * (size_t)d;
                const float *w_pix  = w_5xd + (size_t)kf * (size_t)d;
                for (int c = 0; c < d; ++c) {
                    out_pix[c] += in_pix[c] * w_pix[c];
                }
            }
#endif
        }
    }
}

int nr_ssb_sp_sepmixer_v2_forward(
    const nr_ssb_sp_sepmixer_v2_weights_t *w,
    const float                           *x_sp_5x576,
    const float                           *z_sp_norm_4,
    float                                 *h_aligned_2x576_out,
    nr_ssb_ce_workspace_t                 *ws)
{
    if (!w || !x_sp_5x576 || !h_aligned_2x576_out || !ws) {
        return NR_SSB_CE_ERR_NULL_PTR;
    }
    if (w->use_sp_film && !z_sp_norm_4) {
        return NR_SSB_CE_ERR_NULL_PTR;
    }
    if (w->use_shrink_gate && (!w->use_sp_film || !w->residual_skip)) {
        return NR_SSB_CE_ERR_BAD_ARG;
    }
    if (w->num_layers <= 0 || w->num_layers > NR_SSB_MAX_LAYERS ||
        w->d_model <= 0 || w->d_model > NR_SSB_MAX_D ||
        w->d_se <= 0 || w->d_se > NR_SSB_MAX_D ||
        w->d_mlp <= 0 || w->d_mlp > NR_SSB_MAX_CHAN_MLP ||
        w->global_token_rank < 0 || w->global_token_rank > NR_SSB_MAX_GLOBAL_RANK) {
        return NR_SSB_CE_ERR_BAD_ARG;
    }

    const int d = w->d_model;
    float *x_tok    = ws->tokens_a;
    float *h_norm   = ws->tokens_b;
    float *tokens_c = ws->tokens_c;

    /* 1. _patchify([5][576] -> [48][60]) -> input_proj -> + pos_embed */
    for (int rb = 0; rb < NR_SSB_PBCH_RBS; ++rb) {
        NR_SSB_ALIGN32 float patch[NR_SSB_SP_PATCH_IN];
        for (int c = 0; c < NR_SSB_SP_IN_CH; ++c) {
            const float *src = x_sp_5x576 + (size_t)c * NR_SSB_PBCH_RE + (size_t)rb * NR_SSB_RB_SC;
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
            NR_SSB_SP_PATCH_IN,
            d);
    }
    nr_vec_add_f32(x_tok, w->pos_embed, x_tok, NR_SSB_PBCH_RBS * d);

    /* 2. Shared SP-MLP (FiLM + optional Shrinkage Gate) */
    if (w->use_sp_film) {
        NR_SSB_ALIGN32 float sp_h[NR_SSB_SP_HIDDEN];
        nr_linear_vec_f32(
            z_sp_norm_4,
            w->sp_mlp_fc1_w,
            w->sp_mlp_fc1_b,
            sp_h,
            NR_SSB_SP_DIM,
            NR_SSB_SP_HIDDEN);
        nr_gelu_exact_inplace_f32(sp_h, NR_SSB_SP_HIDDEN);
        nr_linear_vec_f32(
            sp_h,
            w->sp_mlp_fc2_w,
            w->sp_mlp_fc2_b,
            ws->film_params,
            NR_SSB_SP_HIDDEN,
            2 * d * w->num_layers);

        if (w->use_shrink_gate) {
            nr_linear_vec_f32(
                sp_h,
                w->shrink_gate_w,
                w->shrink_gate_b,
                ws->g_rb,
                NR_SSB_SP_HIDDEN,
                NR_SSB_PBCH_RBS);
            nr_sigmoid_inplace_f32(ws->g_rb, NR_SSB_PBCH_RBS);
        }
    }

    /* 3. ConvSepSSBBlock layers */
    for (int l = 0; l < w->num_layers; ++l) {
        const nr_ssb_sp_sepmixer_block_weights_t *blk = &w->blocks[l];

        for (int t = 0; t < NR_SSB_PBCH_RBS; ++t) {
            nr_layernorm_f32(
                x_tok + (size_t)t * (size_t)d,
                blk->norm1_w,
                blk->norm1_b,
                h_norm + (size_t)t * (size_t)d,
                d,
                1e-5f);
        }

        /* Local spatial branch on [20][3][d] */
        nr_ssb_scatter_to_grid(h_norm, ws->grid_a, d, w->bridge_gap);
        nr_ssb_dwconv_tf_5x3(ws->grid_a, blk->dwconv_tf_w, blk->dwconv_tf_b, ws->grid_b, d);
        nr_gelu_exact_inplace_f32(ws->grid_b, NR_SSB_RBS * NR_SSB_PBCH_SYMS * d);

        if (!w->bridge_gap) {
            for (int r = NR_SSB_GAP_RB_START; r < NR_SSB_GAP_RB_END; ++r) {
                memset(
                    ws->grid_b + (size_t)(r * NR_SSB_PBCH_SYMS + 1) * (size_t)d,
                    0,
                    (size_t)d * sizeof(float));
            }
        }

        nr_ssb_dwconv_dil_5x1(ws->grid_b, blk->dwconv_dil_w, blk->dwconv_dil_b, ws->grid_a, d);
        nr_ssb_gather_from_grid(ws->grid_a, tokens_c, d);

        /* Optional low-rank global token-MLP branch */
        if (w->global_token_rank > 0) {
            float *global_out = h_norm; /* h_norm is no longer needed after this */
            nr_token_axis_linear_f32(
                h_norm,
                blk->global_fc1_w,
                blk->global_fc1_b,
                ws->token_mlp_hid,
                NR_SSB_PBCH_RBS,
                w->global_token_rank,
                d);
            nr_gelu_exact_inplace_f32(ws->token_mlp_hid, w->global_token_rank * d);
            nr_token_axis_linear_f32(
                ws->token_mlp_hid,
                blk->global_fc2_w,
                blk->global_fc2_b,
                global_out,
                w->global_token_rank,
                NR_SSB_PBCH_RBS,
                d);
            nr_vec_add3_f32(x_tok, tokens_c, global_out, x_tok, NR_SSB_PBCH_RBS * d);
        } else {
            nr_vec_add_f32(x_tok, tokens_c, x_tok, NR_SSB_PBCH_RBS * d);
        }

        /* SE + FiLM + Channel-MLP */
        float *u = ws->tokens_b;
        for (int t = 0; t < NR_SSB_PBCH_RBS; ++t) {
            nr_layernorm_f32(
                x_tok + (size_t)t * (size_t)d,
                blk->norm2_w,
                blk->norm2_b,
                u + (size_t)t * (size_t)d,
                d,
                1e-5f);
        }

        NR_SSB_ALIGN32 float u_bar[NR_SSB_MAX_D];
        NR_SSB_ALIGN32 float se_hid[NR_SSB_MAX_D];
        NR_SSB_ALIGN32 float se_w[NR_SSB_MAX_D];
        for (int c = 0; c < d; ++c) {
            u_bar[c] = 0.0f;
        }
        for (int t = 0; t < NR_SSB_PBCH_RBS; ++t) {
            nr_vec_add_f32(u_bar, u + (size_t)t * (size_t)d, u_bar, d);
        }
        const float inv_rbs = 1.0f / (float)NR_SSB_PBCH_RBS;
        for (int c = 0; c < d; ++c) {
            u_bar[c] *= inv_rbs;
        }

        nr_linear_vec_f32(u_bar, blk->se_fc1_w, blk->se_fc1_b, se_hid, d, w->d_se);
        nr_gelu_exact_inplace_f32(se_hid, w->d_se);
        nr_linear_vec_f32(se_hid, blk->se_fc2_w, blk->se_fc2_b, se_w, w->d_se, d);
        nr_sigmoid_inplace_f32(se_w, d);

        const float *gamma_l = w->use_sp_film ? (ws->film_params + (size_t)(l * 2 + 0) * (size_t)d) : NULL;
        const float *beta_l  = w->use_sp_film ? (ws->film_params + (size_t)(l * 2 + 1) * (size_t)d) : NULL;

        for (int t = 0; t < NR_SSB_PBCH_RBS; ++t) {
            float *ut = u + (size_t)t * (size_t)d;
            if (w->use_sp_film) {
                nr_vec_mul_film_f32(ut, se_w, gamma_l, beta_l, ut, d);
            } else {
                nr_vec_mul_f32(ut, se_w, ut, d);
            }
            nr_linear_vec_f32(ut, blk->channel_fc1_w, blk->channel_fc1_b, ws->chan_mlp_hid, d, w->d_mlp);
            nr_gelu_exact_inplace_f32(ws->chan_mlp_hid, w->d_mlp);
            nr_linear_vec_f32(
                ws->chan_mlp_hid,
                blk->channel_fc2_w,
                blk->channel_fc2_b,
                tokens_c + (size_t)t * (size_t)d,
                w->d_mlp,
                d);
        }
        nr_vec_add_f32(x_tok, tokens_c, x_tok, NR_SSB_PBCH_RBS * d);
    }

    /* 4. pre_head_norm -> output_proj -> _unpatchify + 5. residual skip */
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

        const float g_rb =
            (w->residual_skip && w->use_sp_film && w->use_shrink_gate) ? ws->g_rb[rb] : 1.0f;
        for (int ri = 0; ri < 2; ++ri) {
            const float *dh_src = out_tok + (size_t)ri * NR_SSB_RB_SC;
            const int    base   = ri * NR_SSB_PBCH_RE + rb * NR_SSB_RB_SC;
            if (w->residual_skip) {
                for (int s = 0; s < NR_SSB_RB_SC; ++s) {
                    h_aligned_2x576_out[base + s] = g_rb * x_sp_5x576[base + s] + dh_src[s];
                }
            } else {
                for (int s = 0; s < NR_SSB_RB_SC; ++s) {
                    h_aligned_2x576_out[base + s] = dh_src[s];
                }
            }
        }
    }

    return NR_SSB_CE_OK;
}
