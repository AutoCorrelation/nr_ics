"""Unit tests for 271-RE Fixed-SNR 1D Sweep and CDL vs TDL Comparison scripts."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np

from scripts import compare_nrdump_271re_cdl_vs_tdl as cmp_mod
from scripts import eval_fixed_snr_sweep_271re as sweep_mod
from scripts.verify_classical_baselines_3gpp import _build_td_generator
from src.eval.metrics import nmse_pbch_dmrs_576


def test_isolated_operating_params_strict_isolation() -> None:
    gen = _build_td_generator(seed=42, device="cpu")
    p = sweep_mod._sample_isolated_operating_params(
        gen=gen,
        channel_model="CDL-C",
        delay_spread_ns=200.0,
        ue_speed_kmh=60.0,
        snr_db=-6.0,
        cfo_hz=0.0,
        sto_samples=0.0,
        realization_id=123,
    )
    assert p.channel_model == "CDL-C"
    assert p.delay_spread_ns == 200.0
    assert p.ue_speed_kmh == 60.0
    assert p.snr_db == -6.0
    assert p.cfo_bs_hz == 0.0
    assert p.cfo_ue_hz == 0.0
    assert p.cfo_hz == 0.0
    assert p.sto_samples == 0.0
    assert 0 <= p.pci <= 1007
    assert 0 <= p.ssb_index <= 7

    # Single-variable isolation checks across all 4 sweep axes
    ds, spd, cfo, sto = sweep_mod._resolve_point_params("delay_spread_ns", 300.0)
    assert (ds, spd, cfo, sto) == (300.0, 30.0, 0.0, 0.0)

    ds, spd, cfo, sto = sweep_mod._resolve_point_params("ue_speed_kmh", 120.0)
    assert (ds, spd, cfo, sto) == (100.0, 120.0, 0.0, 0.0)

    ds, spd, cfo, sto = sweep_mod._resolve_point_params("cfo_hz", -400.0)
    assert (ds, spd, cfo, sto) == (100.0, 30.0, -400.0, 0.0)

    ds, spd, cfo, sto = sweep_mod._resolve_point_params("sto_samples", 6.0)
    assert (ds, spd, cfo, sto) == (100.0, 30.0, 0.0, 6.0)


def test_sweep_cli_defaults() -> None:
    args = sweep_mod.parse_args([])
    assert args.config == "configs/benchmark_fair_271re_cdl.json"
    assert args.snr_list == "-6,-8"
    assert args.trials_per_model == 100
    assert args.fast_smoke is False


def test_true_channel_excluded_from_nmse_tables_and_plots(tmp_path: Path) -> None:
    method_labels = {
        "ls_interp_271": "LS + 1D Interp (271-RE)",
        "vit_blind_271_pci": "ViT (Blind, L=1, d=128)",
        "ideal_lmmse_271": "Ideal LMMSE (True R_HH, N_0)",
        "true_channel": "True Channel (Perfect CSI)",
    }
    sweep_axes = (("delay_spread_ns", [100.0, 300.0]),)
    rows: List[Dict[str, Any]] = []
    for ds in (100.0, 300.0):
        for mk, label in method_labels.items():
            is_true = mk == "true_channel"
            rows.append(
                {
                    "snr_db": -6.0,
                    "sweep_var": "delay_spread_ns",
                    "sweep_val": ds,
                    "method_key": mk,
                    "method": label,
                    "n_trials": 20,
                    "mean_bler_pct": 5.0 if is_true else 20.0,
                    "mean_nmse_576_db": "" if is_true else -12.0,
                    "mean_evm_pct": 50.0,
                    "cdl_c_bler_pct": 5.0 if is_true else 20.0,
                    "cdl_d_bler_pct": 5.0 if is_true else 20.0,
                    "cdl_c_nmse_db": "" if is_true else -12.0,
                    "cdl_d_nmse_db": "" if is_true else -12.0,
                }
            )

    artifacts = sweep_mod.plot_fixed_snr_sweeps(
        tmp_path,
        rows,
        method_labels=method_labels,
        snr_list=[-6.0],
        sweep_axes=sweep_axes,
        trials_per_model=10,
    )
    assert Path(artifacts["plot_fixed_snr_bler_sweeps_png"]).stat().st_size > 0
    assert Path(artifacts["plot_fixed_snr_nmse_sweeps_png"]).stat().st_size > 0

    report_path = sweep_mod.write_fixed_snr_sweep_report(
        tmp_path,
        rows,
        method_labels=method_labels,
        snr_list=[-6.0],
        sweep_axes=sweep_axes,
        trials_per_model=10,
    )
    md_text = report_path.read_text(encoding="utf-8")
    bler_section, nmse_section = md_text.split("Mean 576-RE NMSE (dB)")
    assert "True Channel (Perfect CSI)" in bler_section
    assert "True Channel" not in nmse_section


def test_fixed_snr_sweep_synthetic_smoke_e2e(tmp_path: Path, monkeypatch: Any) -> None:
    ckpt_dir = tmp_path / "ckpts"
    out_dir = tmp_path / "sweep_out"
    cfg_path = Path("configs/benchmark_fair_271re_cdl.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    class _FakeBundle:
        def __init__(self, device: Any, cfg: Any, ckpt_dir: Path) -> None:
            self.model_cfgs = list(cfg["models"])

        def estimate_all_grids(
            self,
            rx_grids: Any,
            h_true_grids: Any,
            pcis: Any,
            ssb_indices: Any,
            noise_vars: Any,
            **kwargs: Any,
        ) -> Dict[str, List[np.ndarray]]:
            n = len(rx_grids)
            out: Dict[str, List[np.ndarray]] = {
                "ls_interp_271": [np.ones((240, 4), dtype=np.complex64) for _ in range(n)],
                "ideal_lmmse_271": [np.ones((240, 4), dtype=np.complex64) for _ in range(n)],
                "true_channel": [np.asarray(ht, dtype=np.complex64) for ht in h_true_grids],
            }
            for m in self.model_cfgs:
                out[str(m["method_key"])] = [np.ones((240, 4), dtype=np.complex64) for _ in range(n)]
            return out

    class _FakeGen:
        def __init__(self, seed: int, device: str) -> None:
            self.config = SimpleNamespace(
                n_fft=1024, n_cp=72, sampling_frequency_hz=30.72e6, carrier_frequency_hz=3.5e9
            )

        def sample_params(self, realization_id: int, channel_model_override: str) -> Any:
            return SimpleNamespace(pci=42, ssb_index=1)

        def generate_batch(self, params_list: Any, tx_grid_fn: Any, batch_size: int, add_noise: bool) -> List[Any]:
            samples = []
            for p in params_list:
                # Verify strict isolation in generated params
                if p.delay_spread_ns != 100.0 or p.ue_speed_kmh != 30.0:
                    assert p.cfo_hz == 0.0 and p.sto_samples == 0.0
                if p.cfo_hz != 0.0:
                    assert p.sto_samples == 0.0
                if p.sto_samples != 0.0:
                    assert p.cfo_hz == 0.0
                rx = np.ones((1, 240, 4), dtype=np.complex64)
                ht = np.ones((1, 240, 4), dtype=np.complex64)
                samples.append(SimpleNamespace(rx=rx, h_true=ht, params=p, nv_true=0.1))
            return samples

    monkeypatch.setattr(sweep_mod, "EstimatorBundle271", _FakeBundle)
    monkeypatch.setattr(sweep_mod, "_build_td_generator", lambda seed, device: _FakeGen(seed, device))
    monkeypatch.setattr(
        sweep_mod,
        "_get_or_build_oracle_cov",
        lambda cov_cache, ch_model, ds_ns, spd_kmh, *args: cov_cache.setdefault(
            (ch_model, float(ds_ns), float(spd_kmh)), np.eye(4, dtype=np.complex128)
        ),
    )
    monkeypatch.setattr(
        sweep_mod,
        "_parallel_decode_grids",
        lambda rx_grids, est_grids, *args, **kwargs: (
            np.zeros((len(rx_grids),), dtype=np.float64),
            np.full((len(rx_grids),), 45.0, dtype=np.float64),
        ),
    )

    rc = sweep_mod.main(
        [
            "--config",
            str(cfg_path),
            "--ckpt-dir",
            str(ckpt_dir),
            "--out-dir",
            str(out_dir),
            "--fast-smoke",
            "--trials-per-model",
            "2",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    csv_path = out_dir / "fixed_snr_sweep_results.csv"
    assert csv_path.is_file()
    assert (out_dir / "plot_fixed_snr_bler_sweeps.png").is_file()
    assert (out_dir / "plot_fixed_snr_nmse_sweeps.png").is_file()
    assert (out_dir / "fixed_snr_sweep_report.md").is_file()
    assert (out_dir / "summary.json").is_file()

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    # 1 SNR (-6) * 4 axes * 3 pts/axis * 8 methods = 96 rows
    assert len(csv_rows) == 96
    true_rows = [r for r in csv_rows if r["method_key"] == "true_channel"]
    assert len(true_rows) == 12
    assert all(r["mean_nmse_576_db"] == "" for r in true_rows)
    assert nmse_pbch_dmrs_576(np.ones((240, 4), dtype=np.complex64), np.ones((240, 4), dtype=np.complex64))[1] < -100.0


def test_compare_cli_defaults() -> None:
    args = cmp_mod.parse_args([])
    assert args.cdl_dir == "results/run_20_fair_271re_cdl"
    assert args.tdl_dir == "results/run_21_fair_271re_tdl"
    assert args.cdl_nrdump_dir == "results/run_20_nrdump_271re_cdl"
    assert args.tdl_nrdump_dir == "results/run_21_nrdump_271re_tdl"
    assert args.out_dir == "results/run_21_nrdump_271re_tdl"


def test_compare_synthetic_smoke_and_no_forbidden_metrics(tmp_path: Path) -> None:
    cdl_dir = tmp_path / "cdl"
    tdl_dir = tmp_path / "tdl"
    cdl_nr = tmp_path / "cdl_nr"
    tdl_nr = tmp_path / "tdl_nr"
    out_dir = tmp_path / "out"
    for d in (cdl_dir, tdl_dir, cdl_nr, tdl_nr):
        d.mkdir(parents=True, exist_ok=True)

    # Populate synthetic test NMSE CSVs
    synth_keys = [mk for mk, _, _ in cmp_mod.SHARED_DL_ARCHS] + [mk for mk, _ in cmp_mod.SYNTHETIC_BASELINES]
    with (cdl_dir / "test_split_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method_key", "mean_nmse_576_db"])
        w.writeheader()
        for idx, mk in enumerate(synth_keys):
            w.writerow({"method_key": mk, "mean_nmse_576_db": -12.0 - 0.5 * idx})

    for fname, offset in (("test_id_split_summary.csv", -0.3), ("test_ood_split_summary.csv", 0.2)):
        with (tdl_dir / fname).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["method_key", "mean_nmse_576_db"])
            w.writeheader()
            for idx, mk in enumerate(synth_keys):
                w.writerow({"method_key": mk, "mean_nmse_576_db": -12.0 - 0.5 * idx + offset})

    # Populate NRdump sweep & raw summary for CDL & TDL
    all_nr_ests = [est for _, est, _ in cmp_mod.SHARED_DL_ARCHS] + [est for _, est, _ in cmp_mod.NRDUMP_BASELINES]
    for nr_dir, bler_shift, evm_shift in ((cdl_nr, 0.0, 0.0), (tdl_nr, -2.5, -1.2)):
        with (nr_dir / "nrdump_sweep_cond_bler_evm.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=["Estimator", "SNR_dB", "N_Detected", "Conditional_BLER_Pct", "EVM_Pct"]
            )
            w.writeheader()
            for est in all_nr_ests:
                for snr in cmp_mod.AWGN_SNR_GRID_DB:
                    base_bler = max(0.0, min(100.0, 50.0 - 5.0 * snr + bler_shift))
                    base_evm = max(20.0, 60.0 - 2.0 * snr + evm_shift)
                    w.writerow(
                        {
                            "Estimator": est,
                            "SNR_dB": snr,
                            "N_Detected": 45,
                            "Conditional_BLER_Pct": base_bler,
                            "EVM_Pct": base_evm,
                        }
                    )
        raw_summary = {
            est: {
                "n_windows": 26,
                "n_detected": 26,
                "n_crc_pass": 26,
                "crc_pass_pct": 100.0,
                "mean_evm_pct": 39.0 + evm_shift,
            }
            for est in all_nr_ests
        }
        (nr_dir / "summary.json").write_text(json.dumps({"raw_summary": raw_summary}), encoding="utf-8")

    rc = cmp_mod.main(
        [
            "--cdl-dir",
            str(cdl_dir),
            "--tdl-dir",
            str(tdl_dir),
            "--cdl-nrdump-dir",
            str(cdl_nr),
            "--tdl-nrdump-dir",
            str(tdl_nr),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    md_path = out_dir / "cdl_vs_tdl_271re_comparison.md"
    csv_path = out_dir / "cdl_vs_tdl_271re_nrdump_diff.csv"
    png_path = out_dir / "plot_271re_cdl_vs_tdl_nrdump.png"
    json_path = out_dir / "comparison_summary.json"
    for p in (md_path, csv_path, png_path, json_path):
        assert p.is_file() and p.stat().st_size > 0

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        diff_rows = list(csv.DictReader(f))
    # 7 estimators (5 DL + 2 baselines) * 8 SNRs = 56 rows
    assert len(diff_rows) == 56
    assert abs(float(diff_rows[0]["diff_evm_pct"]) - (-1.2)) < 1e-6

    # Strictly forbid DD-NMSE, Overall_BLER, PSS_SSS_MDR, MDR in all text outputs
    forbidden_re = re.compile(r"dd[-_]?nmse|overall[-_]?bler|pss[-_]?sss[-_]?mdr|\bmdr\b", re.IGNORECASE)
    for text_file in (md_path, csv_path, json_path):
        content = text_file.read_text(encoding="utf-8")
        assert not forbidden_re.search(content), f"Forbidden metric found in {text_file.name}"
