/*
 * oai_nr_pbch_mixer_hook.h
 *
 * Drop-in OpenAirInterface5G (OAI) integration wrapper for 5G NR PBCH channel estimation.
 *
 * Bridges OAI's FFT-wrapped rxdataF[aarx][sym * ofdm_symbol_size + k] buffers and
 * contiguous dl_ch_estimates[aarx][sym * estimateSz + k] buffers to the pure C11
 * neural SSB mixer (spectral_delay_12x3 or phase_equiv_hybrid).
 *
 * Compilation modes:
 *   1. Inside OAI (define -DOAI_INTEGRATION): includes OAI headers and exposes
 *      `oai_nr_pbch_channel_estimation_mixer_ue(PHY_VARS_NR_UE *ue, ...)`.
 *   2. Standalone (default): uses `nr_ssb_c16_t` (ABI-identical to OAI `c16_t`)
 *      so the exact FFT wrap-around and multi-antenna loop can be unit-tested
 *      independently of the OAI build tree.
 */

#ifndef OAI_NR_PBCH_MIXER_HOOK_H
#define OAI_NR_PBCH_MIXER_HOOK_H

#include "nr_ssb_mixer.h"

#ifdef OAI_INTEGRATION
#include "PHY/defs_nr_UE.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Persistent per-UE (or global read-only) context holding model weights + workspace.
 * Note: For multi-threaded OAI UE workers, give each worker thread its own workspace
 * (or use the thread-safe `oai_nr_pbch_mixer_run_3sym` with a stack/TLS workspace).
 */
typedef struct {
    nr_ssb_mixer_model_t model;
    int initialized;
} oai_nr_pbch_mixer_ctx_t;

/* Initialize OAI context from runtime .bin file. Returns 0 on success. */
int oai_nr_pbch_mixer_init_bin(oai_nr_pbch_mixer_ctx_t *ctx, const char *bin_path);

/* Initialize OAI context from compile-time static header array. Returns 0 on success. */
int oai_nr_pbch_mixer_init_static(
    oai_nr_pbch_mixer_ctx_t *ctx,
    nr_ssb_mixer_arch_t arch,
    const float *weights_buf,
    size_t num_floats,
    float lrelu_slope
);

/* Free resources associated with OAI context. */
void oai_nr_pbch_mixer_destroy(oai_nr_pbch_mixer_ctx_t *ctx);

/* Compute 3GPP TS 38.211 §7.4.1.4.1 i_bar_SSB from ssb_index, n_hf, and Lmax (4, 8, or 64). */
uint8_t oai_nr_pbch_compute_ibar_ssb(uint8_t ssb_index, uint8_t n_hf, uint8_t Lmax);

/* Core OAI-layout 3-symbol PBCH channel estimator (handles FFT wrap-around & multi-RX antennas).
 *
 * Parameters:
 *   ctx:                  Initialized neural mixer context (read-only during call)
 *   ws:                   Caller-provided workspace (zero malloc; use 1 per worker thread)
 *   nb_antennas_rx:       Number of RX antennas (e.g., 1 for USRP B210 SISO, 2 or 4 for SIMO)
 *   rxdataF:              Array of [nb_antennas_rx] pointers to slot frequency-domain buffer
 *                         (indexed as rxdataF[aarx][sym * ofdm_symbol_size + k_fft])
 *   ofdm_symbol_size:     FFT size (e.g., 512 for n78 USRP 15.36 MS/s, 2048/4096 for wide BW)
 *   ssb_first_sc_fft_idx: FFT bin index of SSB subcarrier k=0, i.e.,
 *                         (first_carrier_offset + ssb_start_subcarrier) % ofdm_symbol_size
 *   ssb_sym0_in_slot:     OFDM symbol index of SSB symbol 0 (PSS) within the slot;
 *                         PBCH symbols are read from (ssb_sym0_in_slot + 1, +2, +3).
 *   estimate_sz:          Stride between consecutive symbols in dl_ch_estimates[aarx]
 *   dl_ch_estimates:      Array of [nb_antennas_rx] output buffers.
 *                         Writes 240 subcarriers for m in {0,1,2} at:
 *                           dl_ch_estimates[aarx][(ch_est_sym0 + m) * estimate_sz + k]
 *   ch_est_sym0:          Starting symbol index inside dl_ch_estimates (e.g., 1 for SSB sym 1..3,
 *                         or 0 if dl_ch_estimates is indexed relative to PBCH symbols 0..2)
 *   pci:                  Physical Cell ID N_ID^cell in [0, 1007]
 *   ibar_ssb:             i_bar_SSB (from oai_nr_pbch_compute_ibar_ssb)
 *   out_scale:            Output gain multiplier (1.0f preserves exact rxdataF c16_t scale)
 *
 * Returns 0 on success.
 */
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
);

#ifdef OAI_INTEGRATION
/* Direct drop-in wrapper for OAI's PHY_VARS_NR_UE inside openair1/SCHED_NR_UE/phy_procedures_nr_ue.c
 * or openair1/PHY/NR_UE_ESTIMATION/nr_dl_channel_estimation.c.
 *
 * Replaces the 3 per-symbol calls to nr_pbch_channel_estimation(..., symbol=ssb_start+1..3)
 * with a single joint 3-symbol 2D neural estimation pass.
 */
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
);
#endif /* OAI_INTEGRATION */

#ifdef __cplusplus
}
#endif

#endif /* OAI_NR_PBCH_MIXER_HOOK_H */
