"""Tests for the pure C99 OAI SSB/PBCH channel estimation port."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.export_oai_c_weights import SPECS
from scripts.verify_oai_c_port import (
    OAI_C_DIR,
    WEIGHTS_DIR,
    find_c_compiler,
    load_pytorch_model,
    load_samples,
    run_native_c_verification,
    run_python_inference,
    verify_exported_weights,
)
from src.features.pilots import extract_pbch_576_from_grid

_EXPECTED_FLOAT_COUNTS = {
    "sp_sepmixer_v2_l1": 22460,
    "sp_sepmixer_v2_l2": 29068,
    "mlp_mixer_l1_s48": 49096,
}

_C_COMMENT_RE = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)
_DYNAMIC_ALLOC_CALL_RE = re.compile(r"\b(malloc|calloc|realloc|free)\s*\(")


def test_exported_headers_and_bins_match_checkpoints() -> None:
    """Verify all 3 exported .h and .bin files exist, match header/CRC32, and are bit-exact."""
    for spec in SPECS:
        assert (WEIGHTS_DIR / f"{spec.out_stem}.h").is_file()
        assert (WEIGHTS_DIR / f"{spec.out_stem}.bin").is_file()

    results = verify_exported_weights()
    for name, expected_count in _EXPECTED_FLOAT_COUNTS.items():
        num_floats, _ = results[name]
        assert num_floats == expected_count


def test_c_source_files_have_no_dynamic_alloc_in_inference_path() -> None:
    """Ensure inference C sources and AVX2 header contain zero malloc/calloc/realloc/free calls."""
    inference_files = [
        OAI_C_DIR / "src/nr_ssb_ce_common.c",
        OAI_C_DIR / "src/nr_ssb_sp_frontend.c",
        OAI_C_DIR / "src/nr_ssb_sp_sepmixer_v2.c",
        OAI_C_DIR / "src/nr_ssb_mlp_mixer.c",
        OAI_C_DIR / "src/nr_ssb_avx2_kernels.h",
    ]
    for path in inference_files:
        assert path.is_file(), f"Missing inference C file: {path}"
        stripped = _C_COMMENT_RE.sub("", path.read_text(encoding="utf-8"))
        matches = _DYNAMIC_ALLOC_CALL_RE.findall(stripped)
        assert not matches, f"Dynamic allocation calls {matches} found in {path.name}"


def test_c_native_equivalence_avx2_and_scalar() -> None:
    """Compile AVX2 + Scalar C libraries and run PyTorch-vs-C equivalence if compiler exists."""
    cc = find_c_compiler()
    if cc is None:
        pytest.skip("No C compiler (gcc/clang) available on host")

    dataset_path = REPO_ROOT / "results/dataset_3gpp_3p5g/dataset_3gpp_3p5g.h5"
    rx_samples, h_true_grid, pci_arr, ssb_arr, _ = load_samples(
        dataset_path=dataset_path,
        n_samples=20,
        seed=42,
    )
    h_true_576 = extract_pbch_576_from_grid(h_true_grid)

    py_preds = {}
    py_models = {}
    for spec in SPECS:
        model, sp_stats = load_pytorch_model(spec)
        py_models[spec.name] = (model, sp_stats)
        py_preds[spec.name] = run_python_inference(
            spec, model, sp_stats, rx_samples, pci_arr, ssb_arr
        )

    run_native_c_verification(
        cc, rx_samples, h_true_576, pci_arr, ssb_arr, py_preds, py_models
    )
