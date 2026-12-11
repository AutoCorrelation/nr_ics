#ifndef DLCE_YEDNN_H
#define DLCE_YEDNN_H

/* Pure C99 inference + pre/post-processing pipeline for Dump-Aware YeDNN
 * 5G NR SSB/PBCH DM-RS channel estimation (30 kHz Case C, 240x4 SSB grid).
 *
 * Grid layout convention (matches PyTorch [240, 4] row-major):
 *   index(k, sym) = k * DLCE_NSYM + sym, where k in [0..239], sym in [0..3].
 *   Note: In OAI, resource grids are typically stored as [sym][sc] with int16_t
 *   c16_t (Q15 or scaled fixed-point). Convert/transpose to float32 [k*4+sym]
 *   at the OAI adapter boundary, or call dlce_yednn_estimate_from_ls() directly
 *   with the 144 extracted LS pilot estimates.
 */

#ifdef __cplusplus
extern "C" {
#endif

#define DLCE_NSC       240
#define DLCE_NSYM      4
#define DLCE_NM        60
#define DLCE_NT        3
#define DLCE_NPILOTS   144
#define DLCE_GRID_SIZE (DLCE_NSC * DLCE_NSYM) /* 960 REs */

typedef struct {
    float s;      /* Per-SSB pilot RMS scale factor */
    float dphi;   /* Estimated inter-symbol phase step (rad/symbol) */
    float omega;  /* Estimated frequency phase slope (rad/subcarrier), clamped */
} dlce_align_state_t;

/* Generate 144 QPSK PBCH DM-RS reference symbols (TS 38.211 7.4.1.4.1, Lmax=8)
 * in canonical pilot_order (column-major over 60x3 lattice skipping SSS gap).
 */
void dlce_pbch_dmrs_ref(int pci, int ibar, float *ref_re, float *ref_im);

/* Extract 144 LS pilot estimates from rx grid [240*4] using ref [144].
 * ls[p] = rx[k(p), sym(p)] / ref[p], where k = 4*m + (pci % 4), sym = t + 1.
 */
void dlce_extract_ls_pilots(const float *rx_re, const float *rx_im,
                            int pci, int ibar,
                            float *ls_re, float *ls_im);

/* Estimate blind alignment state (s, dphi, omega) from 144 LS pilots.
 * Set enable_align = 1 for Dump-Aware mode (recommended), 0 for scale-only.
 */
dlce_align_state_t dlce_estimate_state(const float *ls_re, const float *ls_im,
                                       int enable_align);

/* Normalize & de-rotate 144 LS pilots into aligned DNN input space. */
void dlce_align_pilots(const float *ls_re, const float *ls_im,
                       int v, const dlce_align_state_t *state,
                       float *al_re, float *al_im);

/* YeDNN forward pass on aligned 144 pilots -> aligned [240*4] channel map.
 * Uses stack-only buffers (~13 KB); thread-safe and zero dynamic allocation.
 */
void dlce_yednn_forward_aligned(const float *pilots_al_re, const float *pilots_al_im,
                                int v, float *h_al_re, float *h_al_im);

/* Restore physical scale and phase ramps onto aligned [240*4] estimate. */
void dlce_restore_channel(const float *h_al_re, const float *h_al_im,
                          const dlce_align_state_t *state,
                          float *h_out_re, float *h_out_im);

/* End-to-end estimator from raw 144 LS pilot estimates (useful when OAI
 * already extracted PBCH DM-RS LS pilots in pilot_order).
 */
void dlce_yednn_estimate_from_ls(const float *ls_re, const float *ls_im,
                                 int v, int enable_align,
                                 float *h_out_re, float *h_out_im);

/* End-to-end estimator from full SSB grid rx_re/rx_im [240*4]. */
void dlce_yednn_estimate_from_grid(const float *rx_re, const float *rx_im,
                                   int pci, int ibar, int enable_align,
                                   float *h_out_re, float *h_out_im);

#ifdef __cplusplus
}
#endif

#endif /* DLCE_YEDNN_H */
