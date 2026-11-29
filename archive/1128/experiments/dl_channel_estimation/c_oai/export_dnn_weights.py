"""Export YeDNN PyTorch checkpoint (dnn_aware.pt) to pure C99 arrays (yednn_weights.h/.c).

Usage:
    .\.venv\Scripts\python.exe experiments/dl_channel_estimation/c_oai/export_dnn_weights.py
"""
import argparse
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CKPT = ROOT / "results" / "dl_channel_estimation" / "run_01" / "models" / "dnn_aware.pt"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent

LAYERS = [
    ("net.0.weight", "yednn_w0", (500, 288)),
    ("net.0.bias", "yednn_b0", (500,)),
    ("net.2.weight", "yednn_w1", (250, 500)),
    ("net.2.bias", "yednn_b1", (250,)),
    ("net.4.weight", "yednn_w2", (120, 250)),
    ("net.4.bias", "yednn_b2", (120,)),
    ("net.6.weight", "yednn_w3", (1944, 120)),
    ("net.6.bias", "yednn_b3", (1944,)),
]


def _format_float_array(arr: np.ndarray, per_line: int = 8) -> str:
    flat = np.asarray(arr, dtype=np.float32).ravel()
    lines = []
    for i in range(0, len(flat), per_line):
        chunk = flat[i : i + per_line]
        # %.9g preserves exact IEEE-754 float32 round-trip in C99/C11.
        lines.append("    " + ", ".join(f"{float(v):.9g}f" for v in chunk))
    return ",\n".join(lines)


def export_weights(ckpt_path: Path, out_dir: Path) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"]
    out_dir.mkdir(parents=True, exist_ok=True)

    total_params = 0
    for key, _, shape in LAYERS:
        tensor = state[key].detach().cpu().numpy().astype(np.float32)
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{key}: expected shape {shape}, got {tuple(tensor.shape)}")
        total_params += tensor.size

    header = """#ifndef YEDNN_WEIGHTS_H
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
"""
    (out_dir / "yednn_weights.h").write_text(header, encoding="utf-8")

    c_parts = [
        '/* Auto-generated from dnn_aware.pt by export_dnn_weights.py. */\n',
        '#include "yednn_weights.h"\n\n',
    ]
    for key, cname, _ in LAYERS:
        arr = state[key].detach().cpu().numpy().astype(np.float32)
        c_parts.append(f"/* {key}: shape={tuple(arr.shape)}, numel={arr.size} */\n")
        c_parts.append(f"const float {cname}[{arr.size}] = {{\n")
        c_parts.append(_format_float_array(arr))
        c_parts.append("\n};\n\n")

    (out_dir / "yednn_weights.c").write_text("".join(c_parts), encoding="utf-8")
    print(f"Exported {total_params} float32 weights from {ckpt_path} to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()
    export_weights(args.ckpt, args.out_dir)
