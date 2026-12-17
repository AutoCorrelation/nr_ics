"""Verification tests for scripts/eval_nrdump_cdl_vs_tdl.py."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from scripts.eval_nrdump_cdl_vs_tdl import (
    DEFAULT_CHECKPOINT_SPECS,
    _compute_paired_dd_comparisons,
    build_nrdump_144_dl_estimator,
)
from scripts.run_3gpp_3p5g_dl_benchmark import predict_dl_576
from scripts.run_fair_398re_tdl_benchmark import (
    predict_from_ckpt as predict_from_ckpt_fair,
)
from scripts.run_one_layer_mlp_benchmark import (
    predict_from_ckpt as predict_from_ckpt_olp,
)
from src.features.pilots import (
    PBCH_DMRS_NUM_RE,
    build_one_layer_input_features,
    build_pbch_576_ls_1d_interp_features,
    extract_pbch_576_from_grid,
)
from src.models.factory import build_model


def test_all_default_checkpoints_match_reference_forward() -> None:
    """Every NRdump wrapper prediction must match the benchmark script forward pass."""
    device = torch.device("cpu")
    rng = np.random.default_rng(42)
    rx_grid = (
        rng.standard_normal((240, 4)) + 1j * rng.standard_normal((240, 4))
    ).astype(np.complex128)
    pci = 173
    ssb_index = 2
    meta = {"pci": pci, "ssb_index": ssb_index}

    for spec in DEFAULT_CHECKPOINT_SPECS:
        if not spec.ckpt_path.is_file():
            pytest.skip(f"Missing checkpoint {spec.ckpt_path}")

        est_fn, norm_meta = build_nrdump_144_dl_estimator(spec.ckpt_path, device=device)
        h_est_grid = est_fn(rx_grid, meta)
        assert h_est_grid.shape == (240, 4)
        assert np.iscomplexobj(h_est_grid)
        h_est_576 = extract_pbch_576_from_grid(h_est_grid)
        assert np.all(np.isfinite(h_est_576))

        ckpt = torch.load(spec.ckpt_path, map_location=device, weights_only=False)
        if spec.key == "mlpmixer_144_ls_cdl":
            feat = build_pbch_576_ls_1d_interp_features(
                rx_grid=rx_grid,
                pci=pci,
                ssb_index=ssb_index,
                h_true=None,
                norm_mode="rms_only",
            )
            mdl = build_model(ckpt["model_name"], **ckpt["model_kwargs"]).to(device)
            mdl.load_state_dict(ckpt["model_state_dict"])
            mdl.eval()
            ref_576 = predict_dl_576(
                mdl,
                ckpt,
                torch.from_numpy(feat["x"]).unsqueeze(0),
                np.array([float(feat["scale"])], dtype=np.float32),
                None,
                device=device,
            )[0]
        else:
            feat = build_one_layer_input_features(
                rx_grid=rx_grid,
                pci=pci,
                ssb_index=ssb_index,
                h_true=None,
                pilot_mode=norm_meta["pilot_mode"],
                input_mode=norm_meta["input_mode"],
                norm_mode=norm_meta["norm_mode"],
            )
            x_t = torch.from_numpy(feat["x"]).unsqueeze(0)
            pci_t = torch.tensor([pci], dtype=torch.long)
            scales = np.array([float(feat["scale"])], dtype=np.float32)
            if spec.key == "mlp1_144_raw_pci_tdl":
                ref_576 = predict_from_ckpt_fair(
                    spec.ckpt_path, x_t, pci_t, scales, device=device
                )[0]
            else:
                p_dummy = torch.zeros((1, 2, PBCH_DMRS_NUM_RE, 1), dtype=torch.float32)
                ref_576 = predict_from_ckpt_olp(
                    spec.ckpt_path, x_t, pci_t, p_dummy, scales, device=device
                )[0]

        max_err = float(np.max(np.abs(h_est_576 - ref_576)))
        assert max_err < 1e-5, f"{spec.key} diverged from reference forward: {max_err}"


def test_paired_dd_comparisons_sign_convention() -> None:
    """Negative tdl_minus_cdl_dd_nmse_db indicates TDL achieved lower NMSE without folder collisions."""
    rows = [
        {
            "estimator": DEFAULT_CHECKPOINT_SPECS[0].label,
            "folder": "dump_00",
            "operator": "KT",
            "window_idx": 0,
            "pci": 718,
            "crc_ok": True,
            "dd_nmse_db": -10.0,
            "evm_pct": 12.0,
        },
        {
            "estimator": DEFAULT_CHECKPOINT_SPECS[1].label,
            "folder": "dump_00",
            "operator": "KT",
            "window_idx": 0,
            "pci": 718,
            "crc_ok": True,
            "dd_nmse_db": -12.5,
            "evm_pct": 9.5,
        },
        {
            "estimator": DEFAULT_CHECKPOINT_SPECS[0].label,
            "folder": "dump_00",
            "operator": "SKT",
            "window_idx": 0,
            "pci": 508,
            "crc_ok": True,
            "dd_nmse_db": -14.0,
            "evm_pct": 25.0,
        },
        {
            "estimator": DEFAULT_CHECKPOINT_SPECS[1].label,
            "folder": "dump_00",
            "operator": "SKT",
            "window_idx": 0,
            "pci": 508,
            "crc_ok": True,
            "dd_nmse_db": -15.5,
            "evm_pct": 23.0,
        },
    ]
    out = _compute_paired_dd_comparisons(rows, DEFAULT_CHECKPOINT_SPECS[:2])
    assert len(out) == 1
    assert out[0]["n_paired_windows"] == 2
    assert out[0]["tdl_minus_cdl_dd_nmse_db"] == pytest.approx(-2.0)
    assert out[0]["tdl_wins_dd_nmse"] == 2
    assert out[0]["cdl_wins_dd_nmse"] == 0
