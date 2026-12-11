#ifndef YEDNN_WEIGHTS_H
#define YEDNN_WEIGHTS_H

/* Auto-generated from dnn_aware.pt by export_dnn_weights.py.
 * Architecture: YeDNN MLP (288 -> 500 -> 250 -> 120 -> 1944), float32.
 * Total parameters: 535,094 (~2.04 MB in .rodata).
 */

#ifdef __cplusplus
extern "C" {
#endif

#define YEDNN_IN_DIM   288
#define YEDNN_H1_DIM   500
#define YEDNN_H2_DIM   250
#define YEDNN_H3_DIM   120
#define YEDNN_OUT_DIM  1944
#define YEDNN_TOTAL_PARAMS 535094

extern const float yednn_w0[YEDNN_H1_DIM * YEDNN_IN_DIM];
extern const float yednn_b0[YEDNN_H1_DIM];

extern const float yednn_w1[YEDNN_H2_DIM * YEDNN_H1_DIM];
extern const float yednn_b1[YEDNN_H2_DIM];

extern const float yednn_w2[YEDNN_H3_DIM * YEDNN_H2_DIM];
extern const float yednn_b2[YEDNN_H3_DIM];

extern const float yednn_w3[YEDNN_OUT_DIM * YEDNN_H3_DIM];
extern const float yednn_b3[YEDNN_OUT_DIM];

#ifdef __cplusplus
}
#endif

#endif /* YEDNN_WEIGHTS_H */
