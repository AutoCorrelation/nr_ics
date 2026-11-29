"""GPU batch inference: write H_hat predictions for MATLAB 5G Toolbox decoding."""
import argparse
from pathlib import Path

import h5py
import numpy as np
import torch

from . import dataset as ds
from . import models as M
from . import preprocessing as pre


def load_model(run_dir: Path, key: str, device="cuda"):
    ck = torch.load(run_dir / "models" / f"{key}.pt", map_location=device)
    model = M.build(M.CONFIGS[key][1]).to(device)
    model.load_state_dict(ck["state_dict"])
    return model.eval()


@torch.no_grad()
def predict(model, aware: bool, rx: np.ndarray, pci, ibar, device="cuda", bs=1024) -> np.ndarray:
    outs = []
    for i in range(0, len(rx), bs):
        x = torch.as_tensor(rx[i:i + bs], device=device)
        lat, v, state = pre.prepare(x, pci[i:i + bs], ibar[i:i + bs], aware)
        h_al = model(lat, v)
        outs.append(pre.restore_channel(h_al, state).cpu().numpy())
    h = np.concatenate(outs).astype(np.complex64)
    if not np.isfinite(h).all():
        raise FloatingPointError("non-finite DL channel estimate")
    return h


def infer_dataset(run_dir: Path, dataset_h5: Path, out_h5: Path, keys=None, device="cuda"):
    with h5py.File(dataset_h5, "r") as f:
        rx = ds.read_complex(f, "/rx")
        pci = ds.read_vec(f, "/pci").astype(int)
        ibar = ds.read_vec(f, "/ibar").astype(int)
    if out_h5.exists():
        out_h5.unlink()
    with h5py.File(out_h5, "w") as g:
        for key in keys or M.CONFIGS:
            model = load_model(run_dir, key, device)
            h = predict(model, M.CONFIGS[key][2], rx, pci, ibar, device)
            assert h.shape == rx.shape
            ds.write_complex(g, key, h)
    print(f"wrote {out_h5} ({len(rx)} samples)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    rd = Path(args.run_dir)
    for src, dst in [("offline_test_dataset.h5", "offline_dl_preds.h5"),
                     ("real_dump_raw_dataset.h5", "real_dump_raw_dl_preds.h5"),
                     ("real_dump_noise_sweep.h5", "real_dump_noise_sweep_dl_preds.h5")]:
        infer_dataset(rd, rd / src, rd / dst)
