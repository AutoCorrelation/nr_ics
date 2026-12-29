/*
 * oai_nr_pbch_delay_ce_hook.h
 *
 * Drop-in OpenAirInterface5G (OAI) integration wrapper for U1WienerDC-OAI-Lite
 * 5G NR PBCH delay-subspace channel estimation.
 */

#ifndef OAI_NR_PBCH_DELAY_CE_HOOK_H
#define OAI_NR_PBCH_DELAY_CE_HOOK_H

#include "nr_ssb_delay_ce.h"

#ifdef OAI_INTEGRATION
#include "PHY/defs_nr_UE.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    nr_ssb_delay_ce_model_t model;
    int initialized;
} oai_nr_pbch_delay_ce_ctx_t;

int oai_nr_pbch_delay_ce_init_bin(oai_nr_pbch_delay_ce_ctx_t *ctx, const char *bin_path);

int oai_nr_pbch_delay_ce_init_static(
    oai_nr_pbch_delay_ce_ctx_t *ctx,
    const nr_ssb_delay_ce_bin_header_t *hdr,
    const float *weights_buf,
    size_t num_floats
);

void oai_nr_pbch_delay_ce_destroy(oai_nr_pbch_delay_ce_ctx_t *ctx);

uint8_t oai_nr_pbch_delay_ce_compute_ibar_ssb(uint8_t ssb_index, uint8_t n_hf, uint8_t Lmax);

int oai_nr_pbch_delay_ce_run_3sym(
    const oai_nr_pbch_delay_ce_ctx_t *ctx,
    nr_ssb_delay_ce_workspace_t *ws,
    int nb_antennas_rx,
    const nr_ssb_dce_c16_t *const *rxdataF,
    int ofdm_symbol_size,
    int ssb_first_sc_fft_idx,
    int ssb_sym0_in_slot,
    int estimate_sz,
    nr_ssb_dce_c16_t *const *dl_ch_estimates,
    int ch_est_sym0,
    uint16_t pci,
    uint8_t ibar_ssb,
    float out_scale
);

#ifdef OAI_INTEGRATION
int oai_nr_pbch_channel_estimation_delay_ce_ue(
    const oai_nr_pbch_delay_ce_ctx_t *ctx,
    nr_ssb_delay_ce_workspace_t *ws,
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
);
#endif /* OAI_INTEGRATION */

#ifdef __cplusplus
}
#endif

#endif /* OAI_NR_PBCH_DELAY_CE_HOOK_H */
