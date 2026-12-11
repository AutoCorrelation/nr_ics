#!/usr/bin/env python3
"""Verify OAI C99 port weights, Python reference inference, and native C equivalence."""

from __future__ import annotations

import argparse
import ctypes
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.export_oai_c_weights import (  # noqa: E402
    NR_SSB_CE_BIN_MAGIC,
    NR_SSB_CE_BIN_VERSION,
    SPECS,
    ModelExportSpec,
    _extract_mlp_mixer,
    _extract_sp_sepmixer_v2,
    verify_one,
)
from src.features.pilots import (  # noqa: E402
    build_pbch_576_ls_1d_interp_features,
    extract_pbch_576_from_grid,
)
from src.features.sp_frontend import (  # noqa: E402
    apply_sp_inverse_phase_torch,
    apply_sp_zscore,
    extract_sp_frontend_sample,
)
from src.models.mlp_mixer import MLPMixer  # noqa: E402
from src.models.sp_sepmixer import ConvSepSSBNet  # noqa: E402

WEIGHTS_DIR = REPO_ROOT / "deploy/oai_c/weights"
OAI_C_DIR = REPO_ROOT / "deploy/oai_c"
C_SOURCES = [
    OAI_C_DIR / "src/nr_ssb_ce_common.c",
    OAI_C_DIR / "src/nr_ssb_sp_frontend.c",
    OAI_C_DIR / "src/nr_ssb_sp_sepmixer_v2.c",
    OAI_C_DIR / "src/nr_ssb_mlp_mixer.c",
    OAI_C_DIR / "src/nr_ssb_ce_oai_api.c",
]


def verify_exported_weights() -> Dict[str, Tuple[int, int]]:
    """Verify .bin and .h files for all 3 models against PyTorch checkpoints."""
    results: Dict[str, Tuple[int, int]] = {}
    for spec in SPECS:
        if spec.model_type in (1, 2):
            header_meta, tensors, _ = _extract_sp_sepmixer_v2(spec)
        else:
            header_meta, tensors, _ = _extract_mlp_mixer(spec)

        expected_payload = np.concatenate([arr for _, arr in tensors]).astype("<f4", copy=False)
        num_floats, crc32 = verify_one(spec, WEIGHTS_DIR, expected_payload)

        bin_path = WEIGHTS_DIR / f"{spec.out_stem}.bin"
        raw_hdr = struct.unpack("<12I", bin_path.read_bytes()[:48])
        expected_hdr = (
            NR_SSB_CE_BIN_MAGIC,
            NR_SSB_CE_BIN_VERSION,
            *header_meta,
            num_floats,
            crc32,
        )
        if raw_hdr != expected_hdr:
            raise AssertionError(
                f"{bin_path}: header mismatch {raw_hdr} != {expected_hdr}"
            )
        results[spec.name] = (num_floats, crc32)
        print(
            f"[WEIGHTS] {spec.name}: PASS "
            f"(floats={num_floats}, crc32=0x{crc32:08X}, bin+h bit-exact)"
        )
    return results


def load_samples(
    dataset_path: Path,
    n_samples: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Load N test samples from HDF5 dataset if present, else generate synthetic SSB samples."""
    rng = np.random.default_rng(seed)
    if dataset_path.exists():
        with h5py.File(dataset_path, "r") as f:
            splits = f["split"][:]
            test_indices = np.where(splits == b"test")[0]
            if len(test_indices) == 0:
                test_indices = np.arange(len(splits))
            count = min(n_samples, len(test_indices))
            chosen = np.sort(rng.choice(test_indices, size=count, replace=False))
            rx = f["rx"][chosen, 0, :, :].astype(np.complex64)
            h_true = f["h_true"][chosen, 0, :, :].astype(np.complex64)
            pci = f["pci"][chosen].astype(np.int64)
            ssb_index = f["ssb_index"][chosen].astype(np.int64)
        return rx, h_true, pci, ssb_index, f"h5:{dataset_path.name}"

    rx_list: List[np.ndarray] = []
    h_list: List[np.ndarray] = []
    pci_arr = rng.integers(0, 1008, size=n_samples, dtype=np.int64)
    ssb_arr = rng.integers(0, 8, size=n_samples, dtype=np.int64)
    for _ in range(n_samples):
        h = (
            rng.standard_normal((240, 4)) + 1j * rng.standard_normal((240, 4))
        ).astype(np.complex64) * np.float32(0.5)
        noise = (
            rng.standard_normal((240, 4)) + 1j * rng.standard_normal((240, 4))
        ).astype(np.complex64) * np.float32(0.1)
        rx_list.append(h + noise)
        h_list.append(h)
    return (
        np.stack(rx_list, axis=0),
        np.stack(h_list, axis=0),
        pci_arr,
        ssb_arr,
        "synthetic",
    )


def load_pytorch_model(spec: ModelExportSpec):
    """Load PyTorch model and optional SP z-score stats from checkpoint."""
    ckpt = torch.load(spec.ckpt_path, map_location="cpu", weights_only=False)
    kwargs = dict(ckpt["model_kwargs"])
    if spec.model_type in (1, 2):
        model = ConvSepSSBNet(**kwargs)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        if spec.meta_path is not None and spec.meta_path.exists():
            import json

            meta = json.loads(spec.meta_path.read_text(encoding="utf-8"))
            mu_sp = np.array(meta["mu_sp"], dtype=np.float32)
            std_sp = np.array(meta["std_sp"], dtype=np.float32)
        else:
            mu_sp = np.array(ckpt["mu_sp"], dtype=np.float32)
            std_sp = np.array(ckpt["std_sp"], dtype=np.float32)
        return model, (mu_sp, std_sp)

    model = MLPMixer(**kwargs)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, None


@torch.no_grad()
def run_python_inference(
    spec: ModelExportSpec,
    model: torch.nn.Module,
    sp_stats: Tuple[np.ndarray, np.ndarray] | None,
    rx_samples: np.ndarray,
    pci_arr: np.ndarray,
    ssb_arr: np.ndarray,
) -> np.ndarray:
    """Run Python reference inference on [N, 240, 4] complex64 grids -> [N, 576] complex64."""
    n = rx_samples.shape[0]
    preds = np.empty((n, 576), dtype=np.complex64)
    for i in range(n):
        rx_grid = rx_samples[i]
        pci = int(pci_arr[i])
        ssb_idx = int(ssb_arr[i])
        if spec.model_type in (1, 2):
            assert sp_stats is not None
            mu_sp, std_sp = sp_stats
            sp = extract_sp_frontend_sample(rx_grid, pci=pci, ssb_index=ssb_idx)
            z_norm = apply_sp_zscore(sp["z_sp"], mu_sp, std_sp)
            x_t = torch.from_numpy(sp["x_sp"]).unsqueeze(0)
            z_t = torch.from_numpy(z_norm).unsqueeze(0)
            p_t = torch.from_numpy(sp["p_576_ri"]).unsqueeze(0)
            h_aligned = model(x_t, z_t)
            h_restored = apply_sp_inverse_phase_torch(h_aligned, p_t) * float(sp["scale"])
            arr = h_restored[0, :, :, 0].numpy()
            preds[i] = arr[0] + 1j * arr[1]
        else:
            feat = build_pbch_576_ls_1d_interp_features(rx_grid, pci=pci, ssb_index=ssb_idx)
            x_t = torch.from_numpy(feat["x"]).unsqueeze(0)
            out = model(x_t) * float(feat["scale"])
            arr = out[0, :, :, 0].numpy()
            preds[i] = arr[0] + 1j * arr[1]
    return preds


def compute_nmse_db(h_pred_576: np.ndarray, h_true_576: np.ndarray) -> float:
    """Compute mean per-sample NMSE in dB over 576 PBCH REs."""
    err = np.sum(np.abs(h_pred_576 - h_true_576) ** 2, axis=-1)
    ref = np.maximum(np.sum(np.abs(h_true_576) ** 2, axis=-1), 1e-12)
    return float(np.mean(10.0 * np.log10(np.maximum(err / ref, 1e-12))))


def find_c_compiler() -> str | None:
    """Locate gcc or clang in PATH."""
    for cc in ("gcc", "clang"):
        found = shutil.which(cc)
        if found:
            return found
    return None


def _aligned_buffer(size_bytes: int) -> Tuple[ctypes.Array[ctypes.c_char], int]:
    buf = ctypes.create_string_buffer(size_bytes + 64)
    addr = ctypes.addressof(buf)
    aligned = (addr + 31) & ~31
    return buf, aligned


def _bind_lib_functions(lib: ctypes.CDLL) -> None:
    lib.nr_ssb_ce_init_builtin.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.nr_ssb_ce_init_builtin.restype = ctypes.c_int

    lib.nr_ssb_ce_load_bin.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nr_ssb_ce_load_bin.restype = ctypes.c_int

    lib.nr_ssb_ce_free.argtypes = [ctypes.c_void_p]
    lib.nr_ssb_ce_free.restype = None

    lib.nr_ssb_ce_estimate_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint16,
        ctypes.c_uint8,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.nr_ssb_ce_estimate_f32.restype = ctypes.c_int

    lib.nr_ssb_ce_estimate_oai_c16.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint16,
        ctypes.c_uint8,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.nr_ssb_ce_estimate_oai_c16.restype = ctypes.c_int

    lib.nr_ssb_ce_has_avx2.argtypes = []
    lib.nr_ssb_ce_has_avx2.restype = ctypes.c_int


def _run_c_f32_batch(
    lib: ctypes.CDLL,
    model_type: int,
    bin_path: Path | None,
    rx_samples: np.ndarray,
    pci_arr: np.ndarray,
    ssb_arr: np.ndarray,
) -> np.ndarray:
    ctx_buf, ctx_ptr = _aligned_buffer(4096)
    ws_buf, ws_ptr = _aligned_buffer(512 * 1024)
    _ = (ctx_buf, ws_buf)

    if bin_path is not None:
        rc = lib.nr_ssb_ce_load_bin(ctx_ptr, str(bin_path).encode("utf-8"))
    else:
        rc = lib.nr_ssb_ce_init_builtin(ctx_ptr, model_type)
    if rc != 0:
        raise RuntimeError(f"C context init failed with rc={rc}")

    n = rx_samples.shape[0]
    preds = np.empty((n, 576), dtype=np.complex64)
    out_buf = np.empty(576, dtype=np.complex64)
    try:
        for i in range(n):
            rx_3x240 = np.ascontiguousarray(rx_samples[i, :, 1:4].T, dtype=np.complex64)
            rc = lib.nr_ssb_ce_estimate_f32(
                ctx_ptr,
                rx_3x240.ctypes.data,
                int(pci_arr[i]),
                int(ssb_arr[i]),
                out_buf.ctypes.data,
                ws_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"nr_ssb_ce_estimate_f32 failed at sample {i}: rc={rc}")
            preds[i] = out_buf
    finally:
        lib.nr_ssb_ce_free(ctx_ptr)
    return preds


def _run_c_oai_c16_sample(
    lib: ctypes.CDLL,
    model_type: int,
    rx_3x240_c16: np.ndarray,
    pci: int,
    ssb_idx: int,
) -> np.ndarray:
    ctx_buf, ctx_ptr = _aligned_buffer(4096)
    ws_buf, ws_ptr = _aligned_buffer(512 * 1024)
    _ = (ctx_buf, ws_buf)

    rc = lib.nr_ssb_ce_init_builtin(ctx_ptr, model_type)
    if rc != 0:
        raise RuntimeError(f"init_builtin failed: rc={rc}")

    sym_ptrs = (ctypes.c_void_p * 3)(
        rx_3x240_c16[0].ctypes.data,
        rx_3x240_c16[1].ctypes.data,
        rx_3x240_c16[2].ctypes.data,
    )
    h576_c16 = np.empty((576, 2), dtype=np.int16)
    try:
        rc = lib.nr_ssb_ce_estimate_oai_c16(
            ctx_ptr,
            sym_ptrs,
            0,
            0,
            pci,
            ssb_idx,
            ctypes.c_float(1.0),
            h576_c16.ctypes.data,
            None,
            ws_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"nr_ssb_ce_estimate_oai_c16 failed: rc={rc}")
    finally:
        lib.nr_ssb_ce_free(ctx_ptr)
    return h576_c16


def run_native_c_verification(
    cc: str,
    rx_samples: np.ndarray,
    h_true_576: np.ndarray,
    pci_arr: np.ndarray,
    ssb_arr: np.ndarray,
    py_preds: Dict[str, np.ndarray],
    py_models: Dict[str, Tuple[torch.nn.Module, Tuple[np.ndarray, np.ndarray] | None]],
) -> None:
    """Compile AVX2 & Scalar shared libraries + C unit test, then verify PyTorch vs C."""
    pic_flags = [] if sys.platform == "win32" else ["-fPIC"]
    base_flags = [
        "-std=c99",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wpedantic",
        f"-I{OAI_C_DIR / 'include'}",
    ]

    with tempfile.TemporaryDirectory(prefix="nr_ssb_ce_verify_") as tmp:
        tmp_dir = Path(tmp)
        so_avx2 = tmp_dir / "libnr_ssb_ce_oai_avx2.so"
        so_scalar = tmp_dir / "libnr_ssb_ce_oai_scalar.so"
        test_bin = tmp_dir / ("test_c_equivalence.exe" if sys.platform == "win32" else "test_c_equivalence")

        src_strs = [str(p) for p in C_SOURCES]
        subprocess.run(
            [cc, *base_flags, *pic_flags, "-mavx2", "-mfma", "-shared", *src_strs, "-o", str(so_avx2), "-lm"],
            check=True,
        )
        subprocess.run(
            [cc, *base_flags, *pic_flags, "-mno-avx2", "-mno-fma", "-shared", *src_strs, "-o", str(so_scalar), "-lm"],
            check=True,
        )
        subprocess.run(
            [
                cc,
                *base_flags,
                "-mavx2",
                "-mfma",
                str(OAI_C_DIR / "tests/test_c_equivalence.c"),
                *src_strs,
                "-o",
                str(test_bin),
                "-lm",
            ],
            check=True,
        )

        print("[C-TEST] Running standalone test_c_equivalence...")
        subprocess.run([str(test_bin)], cwd=str(OAI_C_DIR), check=True)

        lib_avx2 = ctypes.CDLL(str(so_avx2))
        lib_scalar = ctypes.CDLL(str(so_scalar))
        _bind_lib_functions(lib_avx2)
        _bind_lib_functions(lib_scalar)

        if lib_avx2.nr_ssb_ce_has_avx2() != 1:
            raise AssertionError("AVX2 build reported nr_ssb_ce_has_avx2() != 1")
        if lib_scalar.nr_ssb_ce_has_avx2() != 0:
            raise AssertionError("Scalar build reported nr_ssb_ce_has_avx2() != 0")

        for spec in SPECS:
            h_py = py_preds[spec.name]
            nmse_py = compute_nmse_db(h_py, h_true_576)

            h_avx2 = _run_c_f32_batch(lib_avx2, spec.model_type, None, rx_samples, pci_arr, ssb_arr)
            h_scalar = _run_c_f32_batch(lib_scalar, spec.model_type, None, rx_samples, pci_arr, ssb_arr)
            h_bin = _run_c_f32_batch(
                lib_avx2,
                spec.model_type,
                WEIGHTS_DIR / f"{spec.out_stem}.bin",
                rx_samples,
                pci_arr,
                ssb_arr,
            )

            max_err_py_avx2 = float(np.max(np.abs(h_avx2 - h_py)))
            max_err_avx2_scalar = float(np.max(np.abs(h_avx2 - h_scalar)))
            max_err_bin = float(np.max(np.abs(h_avx2 - h_bin)))
            nmse_c = compute_nmse_db(h_avx2, h_true_576)
            nmse_diff = abs(nmse_c - nmse_py)

            assert max_err_py_avx2 < 1e-4, f"{spec.name}: max|C-Py|={max_err_py_avx2}"
            assert nmse_diff < 1e-3, f"{spec.name}: |NMSE_c - NMSE_py|={nmse_diff}"
            assert max_err_avx2_scalar < 1e-5, f"{spec.name}: max|AVX2-Scalar|={max_err_avx2_scalar}"
            assert max_err_bin == 0.0, f"{spec.name}: builtin vs bin diff={max_err_bin}"

            # OAI c16_t wrapper check on sample 0 quantized to int16
            rx0 = rx_samples[0]
            scale_q = 1024.0 / max(float(np.max(np.abs(rx0))), 1e-6)
            rx0_q_grid = np.zeros((240, 4), dtype=np.complex64)
            rx0_3x240_c16 = np.empty((3, 240, 2), dtype=np.int16)
            for s in range(3):
                re_q = np.clip(np.rint(rx0[:, s + 1].real * scale_q), -32767, 32767).astype(np.int16)
                im_q = np.clip(np.rint(rx0[:, s + 1].imag * scale_q), -32767, 32767).astype(np.int16)
                rx0_3x240_c16[s, :, 0] = re_q
                rx0_3x240_c16[s, :, 1] = im_q
                rx0_q_grid[:, s + 1] = re_q.astype(np.float32) + 1j * im_q.astype(np.float32)

            model, sp_stats = py_models[spec.name]
            h_py_q = run_python_inference(
                spec,
                model,
                sp_stats,
                rx0_q_grid[None, ...],
                pci_arr[:1],
                ssb_arr[:1],
            )[0]
            h_c16 = _run_c_oai_c16_sample(
                lib_avx2, spec.model_type, rx0_3x240_c16, int(pci_arr[0]), int(ssb_arr[0])
            )
            lsb_err = max(
                float(np.max(np.abs(h_c16[:, 0].astype(np.float32) - np.rint(h_py_q.real)))),
                float(np.max(np.abs(h_c16[:, 1].astype(np.float32) - np.rint(h_py_q.imag)))),
            )
            assert lsb_err <= 1.0, f"{spec.name}: OAI c16_t LSB error={lsb_err}"

            print(
                f"[C-PARITY] {spec.name}: PASS "
                f"(max|C-Py|={max_err_py_avx2:.2e}, |dNMSE|={nmse_diff:.2e} dB, "
                f"max|AVX2-Scalar|={max_err_avx2_scalar:.2e}, bin_diff={max_err_bin:.1f}, "
                f"c16_lsb={lsb_err:.1f})"
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify OAI C99 weights, PyTorch reference, and native C equivalence."
    )
    parser.add_argument("--n-samples", type=int, default=50, help="Number of SSB samples to verify.")
    parser.add_argument(
        "--require-compiler",
        action="store_true",
        help="Exit non-zero if no C compiler (gcc/clang) is found.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=REPO_ROOT / "results/dataset_3gpp_3p5g/dataset_3gpp_3p5g.h5",
        help="Path to HDF5 dataset for test split sampling.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default 42).")
    args = parser.parse_args()

    verify_exported_weights()

    rx_samples, h_true_grid, pci_arr, ssb_arr, src_label = load_samples(
        args.dataset, args.n_samples, args.seed
    )
    h_true_576 = extract_pbch_576_from_grid(h_true_grid).astype(np.complex64, copy=False)
    print(f"[DATA] Loaded {rx_samples.shape[0]} samples from {src_label} (seed={args.seed})")

    py_preds: Dict[str, np.ndarray] = {}
    py_models: Dict[str, Tuple[torch.nn.Module, Tuple[np.ndarray, np.ndarray] | None]] = {}
    for spec in SPECS:
        model, sp_stats = load_pytorch_model(spec)
        py_models[spec.name] = (model, sp_stats)
        preds = run_python_inference(spec, model, sp_stats, rx_samples, pci_arr, ssb_arr)
        if not np.all(np.isfinite(preds)):
            raise AssertionError(f"{spec.name}: non-finite Python reference output")
        py_preds[spec.name] = preds
        nmse_db = compute_nmse_db(preds, h_true_576)
        print(f"[PY-REF] {spec.name}: NMSE={nmse_db:.3f} dB (n={rx_samples.shape[0]})")

    cc = find_c_compiler()
    if cc is None:
        msg = "[SKIP] No C compiler (gcc/clang) found in PATH; weight and Python reference checks passed."
        if args.require_compiler:
            print(f"[ERROR] {msg}", file=sys.stderr)
            return 1
        print(msg)
        return 0

    print(f"[CC] Using compiler: {cc}")
    run_native_c_verification(
        cc, rx_samples, h_true_576, pci_arr, ssb_arr, py_preds, py_models
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
