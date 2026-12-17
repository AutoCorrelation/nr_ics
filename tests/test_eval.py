"""Unit and end-to-end GPU tests for evaluation metrics, evaluator engine, and CLI scripts."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from src.baselines import SionnaSSBEstimatorSuite
from src.data.channel import ChannelConfig, generate_channel_batch
from src.eval import (
    decode_pbch_with_ce,
    evaluate_nrdump_baselines,
    evaluate_synthetic_baselines,
    nmse_dmrs_576,
    nmse_full,
    nmse_pbch,
    pbch_evm_percent,
    summarize_bler_mdr,
)
from src.standard.bch import bch_payload_generate, generate_ssb_tx_grid_batch
from src.standard.sequences import ssb_re_masks
from src.utils.seed import set_global_seed


def test_nmse_metrics_shapes_and_re_masks(compute_device: str) -> None:
    set_global_seed(42)
    dev = torch.device(compute_device)

    # Test [B, 1, 240, 4], [B, 240, 4], [B, 4, 240, 4], and [240, 4]
    for shape in ((3, 1, 240, 4), (3, 240, 4), (3, 4, 240, 4), (240, 4)):
        h_true = torch.complex(
            torch.randn(shape, device=dev),
            torch.randn(shape, device=dev),
        ).to(torch.complex64)
        h_est = h_true.clone()

        pci = 17 if len(shape) == 2 else [12, 13, 14]
        lin_p, db_p = nmse_pbch(h_est, h_true, pci=pci)
        lin_d, db_d = nmse_dmrs_576(h_est, h_true)
        lin_f, db_f = nmse_full(h_est, h_true)

        expected_shape = () if len(shape) == 2 else (3,)
        assert lin_p.shape == expected_shape
        assert db_p.shape == expected_shape
        assert lin_d.shape == expected_shape
        assert lin_f.shape == expected_shape
        assert torch.all(lin_p < 1e-10)
        assert torch.all(db_p <= -119.0)
        assert torch.all(db_d <= -119.0)
        assert torch.all(db_f <= -119.0)

    # Verify nmse_pbch ignores PSS/SSS/DM-RS and nmse_dmrs_576 ignores PSS/SSS
    h_t = torch.ones((1, 1, 240, 4), device=dev, dtype=torch.complex64)
    h_e = h_t.clone()
    masks = ssb_re_masks(pci=5, device=dev)
    h_e[0, 0, masks["pss"]] = 99.0
    h_e[0, 0, masks["sss"]] = -50.0
    h_e[0, 0, masks["dmrs"]] = 10.0

    lin_pbch, _ = nmse_pbch(h_e, h_t, pci=5)
    lin_dmrs, _ = nmse_dmrs_576(h_e, h_t)
    lin_full, _ = nmse_full(h_e, h_t)

    assert float(lin_pbch.item()) == pytest.approx(0.0, abs=1e-9)
    assert float(lin_dmrs.item()) > 1.0  # DM-RS was perturbed
    assert float(lin_full.item()) > float(lin_dmrs.item())


def test_pbch_evm_percent_and_summarize_bler_mdr(compute_device: str) -> None:
    dev = torch.device(compute_device)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    signs = torch.tensor([1.0, -1.0], device=dev)
    re = signs[torch.randint(0, 2, (4, 432), device=dev)] * inv_sqrt2
    im = signs[torch.randint(0, 2, (4, 432), device=dev)] * inv_sqrt2
    clean_qpsk = torch.complex(re, im).to(torch.complex64)

    evm_clean = pbch_evm_percent(clean_qpsk)
    assert evm_clean.shape == (4,)
    assert torch.allclose(evm_clean, torch.zeros(4, device=dev), atol=1e-5)

    evm_1d = pbch_evm_percent(clean_qpsk[0] + 0.1)
    assert evm_1d.ndim == 0
    assert float(evm_1d.item()) > 5.0

    records = [
        {
            "cell_detected": True,
            "pci_correct": True,
            "crc_ok": True,
            "nmse_pbch_db": -20.0,
            "nmse_dmrs_db": -19.0,
            "nmse_full_db": -15.0,
            "evm_pct": 8.0,
        },
        {
            "cell_detected": True,
            "pci_correct": False,
            "crc_ok": False,
            "nmse_pbch_db": -10.0,
            "nmse_dmrs_db": -9.0,
            "nmse_full_db": -5.0,
            "evm_pct": 22.0,
        },
        {
            "cell_detected": False,
            "pci_correct": False,
            "crc_ok": False,
            "evm_pct": float("nan"),
        },
        {
            "cell_detected": True,
            "pci_correct": True,
            "crc_ok": True,
            "nmse_pbch_db": -18.0,
            "evm_pct": 12.0,
        },
    ]
    summary = summarize_bler_mdr(records)
    assert summary["n_trials"] == 4
    assert summary["n_detected"] == 3
    assert summary["n_correct_pci"] == 2
    assert summary["pss_sss_mdr_strict_pct"] == pytest.approx(50.0)
    assert summary["pss_sss_mdr_nodetect_pct"] == pytest.approx(25.0)
    assert summary["conditional_bler_pct"] == pytest.approx(100.0 / 3.0)
    assert summary["overall_bler_pct"] == pytest.approx(50.0)
    assert summary["mean_nmse_pbch_db"] == pytest.approx(-16.0)
    assert summary["mean_evm_pct"] == pytest.approx(14.0)


@pytest.mark.parametrize("num_rx_ant", [1, 4])
@pytest.mark.parametrize("domain", ["ofdm", "time"])
def test_decode_pbch_with_ce_sionna_end_to_end(
    num_rx_ant: int,
    domain: str,
    compute_device: str,
) -> None:
    set_global_seed(42)
    dev = torch.device(compute_device)
    pci_vals = [12, 13]
    ssb_vals = [0, 3]

    mib = torch.randint(0, 2, (2, 24), device=dev, dtype=torch.int64)
    sfn = torch.tensor([10, 27], device=dev, dtype=torch.int64)
    ssb_t = torch.tensor(ssb_vals, device=dev, dtype=torch.int64)
    pci_t = torch.tensor(pci_vals, device=dev, dtype=torch.int64)
    payload = bch_payload_generate(mib, sfn=sfn, n_hf=0, ssb_index=ssb_t, l_max=8)

    def _tx_fn(batch_size: int, num_bursts: int, pci: torch.Tensor, ssb_index: torch.Tensor, device: torch.device):
        grids = torch.stack(
            [
                generate_ssb_tx_grid_batch(
                    payload[i : i + 1],
                    pci=int(pci_vals[i]),
                    ssb_index=int(ssb_vals[i]),
                    l_max=8,
                    n_hf=0,
                    device=device,
                )[0]
                for i in range(batch_size)
            ],
            dim=0,
        )
        return grids.unsqueeze(1).expand(batch_size, num_bursts, 240, 4).contiguous()

    cfg = ChannelConfig(
        domain=domain,
        channel_models=("TDL-C",),
        num_rx_ant=num_rx_ant,
        num_bursts=1,
        snr_db_range=(20.0, 20.0),
        delay_spread_ns_range=(50.0, 50.0),
        ue_speed_kmh_range=(3.0, 3.0),
        pci_range=(12, 12),
        device=compute_device,
        seed=42,
    )
    batch = generate_channel_batch(cfg, batch_size=2, tx_grid_fn=_tx_fn)
    rx_ssb = batch.rx[:, 0]

    suite = SionnaSSBEstimatorSuite(device=compute_device)
    h_est, err_var = suite.estimate_lmmse_practical(rx_ssb, pci=pci_t, ssb_index=ssb_t)
    res = decode_pbch_with_ce(
        rx_ssb,
        h_est,
        pci=pci_t,
        ssb_index=ssb_t,
        noise_var=batch.nv_true,
        err_var=err_var,
        estimator_suite=suite,
    )

    assert res["crc_ok"].shape == (2,)
    assert torch.all(res["crc_ok"])
    assert not torch.any(res["block_error"])
    assert torch.equal(res["mib"], mib)
    assert torch.equal(res["sfn_lsb"], sfn & 0xF)
    assert torch.equal(res["hrf"], torch.zeros(2, device=dev, dtype=torch.int64))
    assert torch.all(res["evm_percent"] < 25.0)


def test_evaluate_synthetic_baselines_smoke(tmp_path: Path, compute_device: str) -> None:
    cfg = ChannelConfig(
        domain="ofdm",
        channel_models=("TDL-A", "TDL-C"),
        num_rx_ant=1,
        num_bursts=1,
        snr_db_range=(10.0, 15.0),
        delay_spread_ns_range=(50.0, 100.0),
        ue_speed_kmh_range=(0.0, 10.0),
        device=compute_device,
        seed=42,
    )
    summary = evaluate_synthetic_baselines(
        cfg,
        num_realizations=4,
        batch_size=2,
        pilot_mode="dmrs_only",
        split="test",
        output_dir=tmp_path,
        device=compute_device,
        seed=42,
    )
    assert summary["num_realizations"] == 4
    assert set(summary["overall"].keys()) == {"ls", "lmmse_practical", "lmmse_oracle"}
    assert Path(summary["artifacts"]["csv"]).is_file()
    assert Path(summary["artifacts"]["json"]).is_file()
    assert Path(summary["artifacts"]["figure"]).is_file()


def test_evaluate_nrdump_baselines_smoke(tmp_path: Path, compute_device: str) -> None:
    summary = evaluate_nrdump_baselines(
        nrdump_root=Path("NRdump"),
        pilot_mode="dmrs_only",
        snr_offsets_db=[None, 10.0],
        output_dir=tmp_path,
        device=compute_device,
        seed=42,
        max_files=1,
    )
    assert summary["num_files"] == 1
    assert summary["num_windows"] == 2
    assert set(summary["overall"].keys()) == {"ls", "lmmse_practical"}
    assert summary["by_snr"]["lmmse_practical"]["raw"]["n_trials"] == 2
    assert summary["by_snr"]["lmmse_practical"]["10"]["n_trials"] == 2
    assert Path(summary["artifacts"]["csv"]).is_file()
    assert Path(summary["artifacts"]["json"]).is_file()
    assert Path(summary["artifacts"]["figure"]).is_file()


def test_cli_entrypoints_help_and_smoke(tmp_path: Path, compute_device: str) -> None:
    py = sys.executable
    for script in (
        "scripts/generate_data.py",
        "scripts/evaluate_baselines.py",
        "scripts/evaluate_nrdump.py",
    ):
        proc = subprocess.run([py, script, "--help"], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr

    # Smoke run generate_data.py -> .pt cache
    pt_out = tmp_path / "smoke.pt"
    proc_gen = subprocess.run(
        [
            py,
            "scripts/generate_data.py",
            "--config",
            "configs/phy_3p5g_1t1r.json",
            "--domain",
            "ofdm",
            "--num-realizations",
            "6",
            "--batch-size",
            "3",
            "--output",
            str(pt_out),
            "--device",
            compute_device,
            "--seed",
            "42",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_gen.returncode == 0, proc_gen.stderr
    assert pt_out.is_file()

    # Smoke run evaluate_baselines.py
    rep_dir = tmp_path / "reports"
    proc_eval = subprocess.run(
        [
            py,
            "scripts/evaluate_baselines.py",
            "--config",
            "configs/phy_3p5g_1t1r.json",
            "--num-realizations",
            "4",
            "--batch-size",
            "2",
            "--output-dir",
            str(rep_dir),
            "--device",
            compute_device,
            "--seed",
            "42",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_eval.returncode == 0, proc_eval.stderr
    summary_json = json.loads((rep_dir / "synthetic_baselines_summary.json").read_text(encoding="utf-8"))
    assert summary_json["num_realizations"] == 4
