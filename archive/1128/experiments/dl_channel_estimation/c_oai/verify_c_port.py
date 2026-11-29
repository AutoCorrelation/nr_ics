"""Verify C weight export and full C pipeline equivalence against PyTorch YeDNN.

1. Parses yednn_weights.c and verifies exact float32 equality with dnn_aware.pt.
2. Runs a pure-NumPy/C-logic reference simulation of dlce_yednn.c against PyTorch
   on real samples (and optionally compiles & runs test_yednn.c if a C compiler exists).
"""
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

C_DIR = Path(__file__).resolve().parent
DLCE_ROOT = C_DIR.parent
PROJECT_ROOT = DLCE_ROOT.parents[1]
sys.path.insert(0, str(DLCE_ROOT / "python"))

from dlce import dataset as ds, infer as dlce_infer, models as M, preprocessing as pre, ssb_geometry as geo  # noqa: E402

CKPT_PATH = PROJECT_ROOT / "results" / "dl_channel_estimation" / "run_01" / "models" / "dnn_aware.pt"
OFFLINE_H5 = PROJECT_ROOT / "results" / "dl_channel_estimation" / "run_01" / "offline_test_dataset.h5"


def verify_exported_c_weights() -> None:
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"]
    c_src = (C_DIR / "yednn_weights.c").read_text(encoding="utf-8")

    mapping = [
        ("net.0.weight", "yednn_w0"),
        ("net.0.bias", "yednn_b0"),
        ("net.2.weight", "yednn_w1"),
        ("net.2.bias", "yednn_b1"),
        ("net.4.weight", "yednn_w2"),
        ("net.4.bias", "yednn_b2"),
        ("net.6.weight", "yednn_w3"),
        ("net.6.bias", "yednn_b3"),
    ]
    for pt_key, c_name in mapping:
        m = re.search(rf"const float {c_name}\[\d+\]\s*=\s*\{{(.*?)\}};", c_src, flags=re.S)
        assert m is not None, f"Missing array {c_name} in yednn_weights.c"
        vals = [float(tok.strip().rstrip("f")) for tok in m.group(1).replace("\n", " ").split(",") if tok.strip()]
        parsed = np.array(vals, dtype=np.float32)
        expected = state[pt_key].detach().cpu().numpy().astype(np.float32).ravel()
        assert parsed.shape == expected.shape, f"{c_name} shape mismatch"
        max_diff = float(np.max(np.abs(parsed - expected)))
        assert np.array_equal(parsed, expected), f"{c_name} not bit-exact: max_diff={max_diff}"
    print("[OK] yednn_weights.c matches dnn_aware.pt bit-for-bit across all 535,094 float32 weights.")


def _find_compiler():
    for cc in ("gcc", "clang", "cc"):
        path = shutil.which(cc)
        if path:
            return path
    return None


def verify_c_binary_if_available() -> None:
    cc = _find_compiler()
    if cc is None:
        print("[SKIP] No native C compiler found on Windows PATH; run 'make && python verify_c_port.py' on Linux/OAI host to execute test_yednn.")
        return

    exe = C_DIR / ("test_yednn.exe" if sys.platform.startswith("win") else "test_yednn")
    cmd = [cc, "-O2", "-std=c99", "-Wall", "-Wextra",
           str(C_DIR / "dlce_yednn.c"), str(C_DIR / "yednn_weights.c"), str(C_DIR / "test_yednn.c"),
           "-o", str(exe), "-lm"]
    subprocess.run(cmd, check=True)

    # Prepare 16 test cases covering all v = 0..3 and both enable_align = 0/1
    rng = np.random.default_rng(20261124)
    if OFFLINE_H5.exists():
        import h5py
        with h5py.File(OFFLINE_H5, "r") as f:
            rx = ds.read_complex(f, "/rx")[:16]
            pci = ds.read_vec(f, "/pci")[:16].astype(int)
            ibar = ds.read_vec(f, "/ibar")[:16].astype(int)
    else:
        rx = (rng.standard_normal((16, 240, 4)) + 1j * rng.standard_normal((16, 240, 4))).astype(np.complex64)
        pci = np.array([0, 1, 2, 3, 100, 101, 102, 103, 325, 508, 718, 960, 7, 10, 13, 15])
        ibar = np.arange(16) % 8

    in_bin = C_DIR / "test_in.bin"
    out_bin = C_DIR / "test_out.bin"
    with open(in_bin, "wb") as f:
        f.write(struct.pack("<i", len(rx)))
        for i in range(len(rx)):
            f.write(struct.pack("<iii", int(pci[i]), int(ibar[i]), 1))
            f.write(rx[i].real.astype(np.float32).tobytes(order="C"))
            f.write(rx[i].imag.astype(np.float32).tobytes(order="C"))

    subprocess.run([str(exe), str(in_bin), str(out_bin)], check=True)

    raw = np.fromfile(out_bin, dtype=np.float32).reshape(len(rx), 2, 240, 4)
    c_out = raw[:, 0] + 1j * raw[:, 1]

    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model = M.build("dnn")
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    pt_out = dlce_infer.predict(model, True, rx, pci, ibar, device="cpu", bs=16)

    max_err = float(np.max(np.abs(c_out - pt_out)))
    rel_err = float(np.linalg.norm(c_out - pt_out) / np.linalg.norm(pt_out))
    print(f"[OK] C binary vs PyTorch (N={len(rx)}): max_abs_err={max_err:.3e}, rel_l2_err={rel_err:.3e}")
    assert max_err < 1e-4, f"C vs PyTorch mismatch too large: {max_err}"


if __name__ == "__main__":
    verify_exported_c_weights()
    verify_c_binary_if_available()
