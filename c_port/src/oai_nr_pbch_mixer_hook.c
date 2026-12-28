/*
 * oai_nr_pbch_mixer_hook.c
 *
 * OpenAirInterface5G (OAI) 3-symbol PBCH channel estimation bridge.
 */

#include "oai_nr_pbch_mixer_hook.h"

#include <string.h>

int oai_nr_pbch_mixer_init_bin(oai_nr_pbch_mixer_ctx_t *ctx, const char *bin_path) {
    if (!ctx || !bin_path) {
        return -1;
    }
    memset(ctx, 0, sizeof(*ctx));
    int rc = nr_ssb_mixer_load_bin(&ctx->model, bin_path);
    if (rc == 0) {
        ctx->initialized = 1;
    }
    return rc;
}

int oai_nr_pbch_mixer_init_static(
    oai_nr_pbch_mixer_ctx_t *ctx,
    nr_ssb_mixer_arch_t arch,
    const float *weights_buf,
    size_t num_floats,
    float lrelu_slope
) {
    if (!ctx || !weights_buf) {
        return -1;
    }
    memset(ctx, 0, sizeof(*ctx));
    int rc = nr_ssb_mixer_init_from_buffer(&ctx->model, arch, weights_buf, num_floats, lrelu_slope);
    if (rc == 0) {
        ctx->initialized = 1;
    }
    return rc;
}

void oai_nr_pbch_mixer_destroy(oai_nr_pbch_mixer_ctx_t *ctx) {
    if (!ctx) {
        return;
    }
    nr_ssb_mixer_free(&ctx->model);
    ctx->initialized = 0;
}

uint8_t oai_nr_pbch_compute_ibar_ssb(uint8_t ssb_index, uint8_t n_hf, uint8_t Lmax) {
    /* 3GPP TS 38.211 §7.4.1.4.1 */
    if (Lmax == 4u) {
        return (uint8_t)((ssb_index & 0x03u) + 4u * (n_hf & 0x01u));
    }
    return (uint8_t)(ssb_index & 0x07u);
}

int oai_nr_pbch_mixer_run_3sym(
    const oai_nr_pbch_mixer_ctx_t *ctx,
    nr_ssb_mixer_workspace_t *ws,
    int nb_antennas_rx,
    const nr_ssb_c16_t *const *rxdataF,
    int ofdm_symbol_size,
    int ssb_first_sc_fft_idx,
    int ssb_sym0_in_slot,
    int estimate_sz,
    nr_ssb_c16_t *const *dl_ch_estimates,
    int ch_est_sym0,
    uint16_t pci,
    uint8_t ibar_ssb,
    float out_scale
) {
    if (!ctx || !ctx->initialized || !ws || !rxdataF || !dl_ch_estimates) {
        return -1;
    }
    if (nb_antennas_rx <= 0 || ofdm_symbol_size < NR_SSB_NSC || estimate_sz < NR_SSB_NSC) {
        return -2;
    }

    int k0 = ssb_first_sc_fft_idx % ofdm_symbol_size;
    if (k0 < 0) {
        k0 += ofdm_symbol_size;
    }

    /* Stack buffers for 3 unwrapped SSB symbols (3 * 240 * 4 bytes = 2.88 KB) */
    nr_ssb_c16_t rx_unwrap[3][NR_SSB_NSC];
    const nr_ssb_c16_t *rx_ptrs[3] = { rx_unwrap[0], rx_unwrap[1], rx_unwrap[2] };

    for (int aarx = 0; aarx < nb_antennas_rx; ++aarx) {
        if (!rxdataF[aarx] || !dl_ch_estimates[aarx]) {
            return -3;
        }

        /* Unwrap OAI FFT-shifted frequency buffer across DC/wrap boundary for SSB sym 1, 2, 3 */
        for (int m = 0; m < 3; ++m) {
            const int slot_sym = ssb_sym0_in_slot + 1 + m;
            const nr_ssb_c16_t *src = rxdataF[aarx] + (size_t)slot_sym * (size_t)ofdm_symbol_size;
            int k = k0;
            for (int sc = 0; sc < NR_SSB_NSC; ++sc) {
                rx_unwrap[m][sc] = src[k];
                if (++k >= ofdm_symbol_size) {
                    k = 0;
                }
            }
        }

        nr_ssb_c16_t *est_ptrs[3] = {
            dl_ch_estimates[aarx] + (size_t)(ch_est_sym0 + 0) * (size_t)estimate_sz,
            dl_ch_estimates[aarx] + (size_t)(ch_est_sym0 + 1) * (size_t)estimate_sz,
            dl_ch_estimates[aarx] + (size_t)(ch_est_sym0 + 2) * (size_t)estimate_sz
        };

        int rc = nr_ssb_mixer_estimate_ssb_c16(
            &ctx->model, ws, rx_ptrs, pci, ibar_ssb, out_scale, est_ptrs
        );
        if (rc != 0) {
            return rc;
        }
    }
    return 0;
}

#ifdef OAI_INTEGRATION
/* Compile-time ABI check ensuring nr_ssb_c16_t matches OAI c16_t exactly */
_Static_assert(sizeof(nr_ssb_c16_t) == sizeof(c16_t), "nr_ssb_c16_t size must match OAI c16_t");

int oai_nr_pbch_channel_estimation_mixer_ue(
    const oai_nr_pbch_mixer_ctx_t *ctx,
    nr_ssb_mixer_workspace_t *ws,
    const PHY_VARS_NR_UE *ue,
    const c16_t *const *rxdataF,
    int estimateSz,
    c16_t dl_ch_estimates[][estimateSz],
    int ssb_sym0_in_slot,
    int ssb_start_subcarrier,
    uint8_t ssb_index,
    uint8_t n_hf,
    uint8_t Lmax,
    int ch_est_sym0
) {
    if (!ue || !rxdataF || !dl_ch_estimates) {
        return -1;
    }
    const NR_DL_FRAME_PARMS *fp = &ue->frame_parms;
    const int nb_rx = fp->nb_antennas_rx;
    if (nb_rx <= 0 || nb_rx > 8) {
        return -2;
    }

    const nr_ssb_c16_t *rx_arr[8];
    nr_ssb_c16_t *est_arr[8];
    for (int a = 0; a < nb_rx; ++a) {
        rx_arr[a]  = (const nr_ssb_c16_t *)rxdataF[a];
        est_arr[a] = (nr_ssb_c16_t *)dl_ch_estimates[a];
    }

    const int first_sc_fft = (fp->first_carrier_offset + ssb_start_subcarrier) % fp->ofdm_symbol_size;
    const uint8_t ibar_ssb = oai_nr_pbch_compute_ibar_ssb(ssb_index, n_hf, Lmax);

    return oai_nr_pbch_mixer_run_3sym(
        ctx,
        ws,
        nb_rx,
        rx_arr,
        fp->ofdm_symbol_size,
        first_sc_fft,
        ssb_sym0_in_slot,
        estimateSz,
        est_arr,
        ch_est_sym0,
        (uint16_t)fp->Nid_cell,
        ibar_ssb,
        1.0f
    );
}
#endif /* OAI_INTEGRATION */
