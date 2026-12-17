"""PBCH BLER Waterfall Curve Evaluation across 144-RE SSB Channel Estimators.

Simulates 3GPP TS 38.212 Polar SCL (list_size=8) + CRC-24C decoding after MMSE
equalization across all major 144-RE estimators:
  - ``ls_interp`` (LS + 1D Freq Interp)
  - ``simple_mlp_243`` (ExplicitCropMLP 288->1944, Raw LS, drop=0.0)
  - ``simple_mlp_243_drop01`` (ExplicitCropMLP 288->1944, Raw LS, drop=0.1)
  - ``sp_sepmixer_v2_l1`` (SP-SepMixer v2-L1, d=48)
  - ``sp_sepmixer_v2_l2`` (SP-SepMixer v2-L2, d=40)
  - ``mlp_mixer_l1_s48`` (MLP-Mixer L=1, C=64)
  - ``ce_vit_token_l1_s48`` (CE-ViT Token, L=1, d=128)
  - ``empirical_oracle_lmmse`` (Genie-Aligned Empirical Oracle LMMSE)
  - ``true_channel`` (Perfect Channel Upper Bound)

Evaluates both:
  1) ``dataset_3gpp_3p5g.h5`` Test Split (N=2,000, 1 dB & 2 dB SNR bins), and
  2) Controlled 1-dB Waterfall Sweep (SNR = -15..+2 dB across CDL-C/D scenarios).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.generate_data import make_3gpp_tx_grid_fn
from scripts.run_3gpp_3p5g_dl_benchmark import (
    _build_train_oracle_cov_by_profile,
    _write_csv,
    _write_json_strict,
    predict_dl_576,
)
from scripts.run_simple_mlp_243_benchmark import _extract_raw_ls_288, _predict_576
from scripts.run_sp_sepmixer_benchmark import _to_z_tensor
from scripts.verify_classical_baselines_3gpp import (
    _build_td_generator,
    _get_or_build_oracle_cov,
    _sample_fixed_operating_params,
)
from src.baselines.lmmse import estimate_lmmse_empirical_oracle
from src.baselines.ls import estimate_ls_interp
from src.data.dataset import SSBChannelDataset
from src.eval.metrics import decode_pbch_with_ce, nmse_pbch_dmrs_576
from src.features.pilots import (
    PBCH_DMRS_NUM_RE,
    build_pbch_576_ls_1d_interp_features,
    scatter_pbch_576_to_grid,
)
from src.features.sp_frontend import (
    SPFrontendConfig,
    apply_sp_inverse_phase_torch,
    extract_sp_frontend_sample,
)
from src.models.factory import build_model

PILOT_MODE: str = "dmrs_only"

METHOD_LABELS: Dict[str, str] = {
    "ls_interp": "LS + 1D Freq Interp",
    "simple_mlp_243": "ExplicitCropMLP (drop=0.0)",
    "simple_mlp_243_drop01": "ExplicitCropMLP (drop=0.1)",
    "sp_sepmixer_v2_l1": "SP-SepMixer v2-L1 (d=48)",
    "sp_sepmixer_v2_l2": "SP-SepMixer v2-L2 (d=40)",
    "mlp_mixer_l1_s48": "MLP-Mixer (L=1, C=64)",
    "ce_vit_token_l1_s48": "CE-ViT (Token, d=128)",
    "empirical_oracle_lmmse": "Empirical Oracle LMMSE",
    "true_channel": "True Channel (Perfect CSI)",
}

METHOD_STYLE: Dict[str, Dict[str, Any]] = {
    "ls_interp": {"color": "#7f7f7f", "marker": "x", "linestyle": "--", "linewidth": 1.6},
    "simple_mlp_243": {"color": "#000000", "marker": "P", "linestyle": "-", "linewidth": 2.0},
    "simple_mlp_243_drop01": {"color": "#8c564b", "marker": "X", "linestyle": "-", "linewidth": 2.3},
    "sp_sepmixer_v2_l1": {"color": "#17becf", "marker": "p", "linestyle": "-", "linewidth": 1.9},
    "sp_sepmixer_v2_l2": {"color": "#1f77b4", "marker": "*", "linestyle": "-", "linewidth": 2.2},
    "mlp_mixer_l1_s48": {"color": "#d62728", "marker": "o", "linestyle": "--", "linewidth": 1.8},
    "ce_vit_token_l1_s48": {"color": "#ff7f0e", "marker": "s", "linestyle": "--", "linewidth": 1.8},
    "empirical_oracle_lmmse": {"color": "#2ca02c", "marker": "^", "linestyle": "-.", "linewidth": 1.9},
    "true_channel": {"color": "#222222", "marker": "", "linestyle": ":", "linewidth": 2.0},
}


def _decode_chunk_worker(
    tasks: Sequence[Tuple[np.ndarray, np.ndarray, int, int, float, int]],
) -> List[Tuple[int, float, float]]:
    """Worker computing (block_error, evm_pct, nmse_576_db) for a batch of grids."""
    out: List[Tuple[int, float, float]] = []
    for rx_g, h_est_g, pci, ssb_idx, nv, list_size in tasks:
        dec = decode_pbch_with_ce(
            rx_grid=rx_g,
            h_est=h_est_g,
            pci=int(pci),
            ssb_index=int(ssb_idx),
            noise_var=float(nv),
            list_size=int(list_size),
        )
        out.append((int(dec["block_error"]), float(dec["evm_percent"]), float("nan")))
    return out


def _parallel_decode_grids(
    rx_grids: Sequence[np.ndarray],
    h_est_grids: Sequence[np.ndarray],
    pcis: Sequence[int],
    ssb_indices: Sequence[int],
    noise_vars: Sequence[float],
    *,
    list_size: int,
    num_workers: int,
    chunk_size: int = 40,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(rx_grids)
    tasks = [
        (
            np.asarray(rx_grids[i], dtype=np.complex64),
            np.asarray(h_est_grids[i], dtype=np.complex64),
            int(pcis[i]),
            int(ssb_indices[i]),
            float(noise_vars[i]),
            int(list_size),
        )
        for i in range(n)
    ]
    if num_workers <= 1 or n < chunk_size * 2:
        raw = _decode_chunk_worker(tasks)
    else:
        chunks = [tasks[i : i + chunk_size] for i in range(0, n, chunk_size)]
        raw = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as ex:
            for part in ex.map(_decode_chunk_worker, chunks):
                raw.extend(part)
    bler_arr = np.array([r[0] for r in raw], dtype=np.float64)
    evm_arr = np.array([r[1] for r in raw], dtype=np.float64)
    return bler_arr, evm_arr


class EstimatorBundle:
    """Loads checkpoints and estimates full [N, 240, 4] complex SSB channel grids."""

    def __init__(self, device: torch.device, dataset_path: Path) -> None:
        self.device = device
        self.dataset_path = dataset_path
        self.models: Dict[str, Tuple[torch.nn.Module, Dict[str, Any]]] = {}

        ckpt_specs = {
            "simple_mlp_243": _REPO_ROOT / "results/run_14_simple_mlp_243_144re/simple_mlp_243_raw_ls/best.pt",
            "simple_mlp_243_drop01": _REPO_ROOT / "results/run_14_simple_mlp_243_144re/simple_mlp_243_drop01/best.pt",
            "sp_sepmixer_v2_l1": _REPO_ROOT / "results/run_13_sp_sepmixer_v2_144re/sp_sepmixer_v2_l1/best.pt",
            "sp_sepmixer_v2_l2": _REPO_ROOT / "results/run_13_sp_sepmixer_v2_144re/sp_sepmixer_v2_l2/best.pt",
            "mlp_mixer_l1_s48": _REPO_ROOT / "results/run_11_3gpp_3p5g_144re/mlp_mixer_l1_s48/best.pt",
            "ce_vit_token_l1_s48": _REPO_ROOT / "results/run_11_3gpp_3p5g_144re/ce_vit_token_l1_s48/best.pt",
        }
        for mk, path in ckpt_specs.items():
            if not path.is_file():
                raise FileNotFoundError(f"Missing checkpoint for {mk}: {path}")
            ck = torch.load(path, map_location=device, weights_only=False)
            mdl = build_model(ck["model_name"], **ck["model_kwargs"]).to(device)
            mdl.load_state_dict(ck["model_state_dict"])
            mdl.eval()
            self.models[mk] = (mdl, ck)

    def estimate_all_grids(
        self,
        rx_grids: Sequence[np.ndarray],
        h_true_grids: Sequence[np.ndarray],
        pcis: Sequence[int],
        ssb_indices: Sequence[int],
        raw_params: np.ndarray,
        noise_vars: Sequence[float],
        *,
        oracle_covs_by_key: Mapping[Any, np.ndarray],
        oracle_keys: Sequence[Any],
        cfo_hz: Sequence[float],
        sto_samples: Sequence[float],
        n_fft: int,
        n_cp: int,
        fs_hz: float,
    ) -> Dict[str, List[np.ndarray]]:
        n = len(rx_grids)
        out: Dict[str, List[np.ndarray]] = {k: [] for k in METHOD_LABELS}
        out["true_channel"] = [np.asarray(ht, dtype=np.complex64) for ht in h_true_grids]

        # Prepare shared feature buffers
        x_288 = np.empty((n, 288), dtype=np.float32)
        x_ls_576 = np.empty((n, 2, PBCH_DMRS_NUM_RE, 1), dtype=np.float32)
        scales_ls = np.empty((n,), dtype=np.float32)

        _, ck_sp_ref = self.models["sp_sepmixer_v2_l2"]
        sp_cfg = SPFrontendConfig(**ck_sp_ref["sp_frontend_cfg"])
        x_sp = np.empty((n, 5, PBCH_DMRS_NUM_RE, 1), dtype=np.float32)
        z_sp = np.empty((n, 4), dtype=np.float32)
        p_576_ri = np.empty((n, 2, PBCH_DMRS_NUM_RE, 1), dtype=np.float32)
        scales_sp = np.empty((n,), dtype=np.float32)

        for i in range(n):
            rx_g = rx_grids[i]
            pci = int(pcis[i])
            ssb_idx = int(ssb_indices[i])

            out["ls_interp"].append(
                estimate_ls_interp(rx_g, pci=pci, ssb_index=ssb_idx, pilot_mode=PILOT_MODE).astype(np.complex64)
            )
            x_288[i] = _extract_raw_ls_288(rx_g, pci=pci, ssb_index=ssb_idx)

            feat = build_pbch_576_ls_1d_interp_features(
                rx_grid=rx_g, pci=pci, ssb_index=ssb_idx, h_true=None, norm_mode="rms_only"
            )
            x_ls_576[i] = feat["x"]
            scales_ls[i] = float(feat["scale"])

            sp = extract_sp_frontend_sample(rx_g, pci=pci, ssb_index=ssb_idx, cfg=sp_cfg)
            x_sp[i] = sp["x_sp"]
            z_sp[i] = sp["z_sp"]
            p_576_ri[i] = sp["p_576_ri"]
            scales_sp[i] = max(float(sp["scale"]), float(sp_cfg.eps))

            cov = oracle_covs_by_key[oracle_keys[i]]
            h_or = estimate_lmmse_empirical_oracle(
                rx_g,
                pci=pci,
                ssb_index=ssb_idx,
                cov_full=cov,
                noise_var=float(noise_vars[i]),
                pilot_mode=PILOT_MODE,
                cfo_hz=float(cfo_hz[i]),
                sto_samples=float(sto_samples[i]),
                n_fft=int(n_fft),
                n_cp=int(n_cp),
                fs_hz=float(fs_hz),
            )
            out["empirical_oracle_lmmse"].append(h_or.astype(np.complex64))

        # Batched PyTorch inferences
        x_288_t = torch.from_numpy(x_288)
        pci_t = torch.as_tensor(pcis, dtype=torch.long)
        for mk in ("simple_mlp_243", "simple_mlp_243_drop01"):
            mdl, _ = self.models[mk]
            p_576 = _predict_576(mdl, x_288_t, pci_t, device=self.device)
            out[mk] = [scatter_pbch_576_to_grid(p_576[i]).astype(np.complex64) for i in range(n)]

        x_ls_t = torch.from_numpy(x_ls_576)
        for mk in ("mlp_mixer_l1_s48", "ce_vit_token_l1_s48"):
            mdl, ck = self.models[mk]
            p_576 = predict_dl_576(
                mdl, ck, x_ls_t, scales_ls, raw_params, device=self.device
            )
            out[mk] = [scatter_pbch_576_to_grid(p_576[i]).astype(np.complex64) for i in range(n)]

        x_sp_t = torch.from_numpy(x_sp)
        p_ri_t = torch.from_numpy(p_576_ri)
        for mk in ("sp_sepmixer_v2_l1", "sp_sepmixer_v2_l2"):
            mdl, ck = self.models[mk]
            mu_sp = np.asarray(ck["mu_sp"], dtype=np.float32)
            std_sp = np.asarray(ck["std_sp"], dtype=np.float32)
            z_t = _to_z_tensor(z_sp, mu_sp, std_sp)
            preds: List[np.ndarray] = []
            with torch.no_grad():
                for start in range(0, n, 512):
                    xb = x_sp_t[start : start + 512].to(self.device)
                    zb = z_t[start : start + 512].to(self.device)
                    pb = p_ri_t[start : start + 512].to(self.device)
                    h_al = mdl(xb, z_sp=zb)
                    h_un = apply_sp_inverse_phase_torch(h_al, pb)
                    preds.append(h_un.cpu().numpy())
            p_np = np.concatenate(preds, axis=0)
            p_c = (
                p_np[:, 0, :, 0].astype(np.float64) + 1j * p_np[:, 1, :, 0].astype(np.float64)
            ) * scales_sp[:, None].astype(np.float64)
            out[mk] = [scatter_pbch_576_to_grid(p_c[i]).astype(np.complex64) for i in range(n)]

        return out


def eval_test_split_bler(
    bundle: EstimatorBundle,
    dataset_path: Path,
    out_dir: Path,
    *,
    max_samples: Optional[int],
    list_size: int,
    num_workers: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    with SSBChannelDataset(
        hdf5_path=dataset_path,
        split="test",
        mode="single_ssb",
        burst_index=0,
        load_in_memory=True,
        apply_rf_impairment=False,
    ) as ds:
        n = len(ds) if max_samples is None else min(int(max_samples), len(ds))
        rx_grids: List[np.ndarray] = []
        ht_grids: List[np.ndarray] = []
        pcis: List[int] = []
        ssb_indices: List[int] = []
        raw_params = np.empty((n, 3), dtype=np.float32)
        nv_list: List[float] = []
        cfo_list: List[float] = []
        sto_list: List[float] = []
        models_list: List[str] = []
        for i in range(n):
            it = ds[i]
            rx_grids.append(it["rx"].numpy())
            ht_grids.append(it["h_true"].numpy())
            pcis.append(int(it["pci"]))
            ssb_indices.append(int(it["ssb_index"]))
            raw_params[i] = [float(it["snr_db"]), float(it["doppler_hz"]), float(it["delay_spread_ns"])]
            nv_list.append(float(it["nv_true"]))
            cfo_list.append(float(it.get("cfo_hz", 0.0)))
            sto_list.append(float(it.get("sto_samples", 0.0)))
            models_list.append(str(it["channel_model"]))

    cov_by_prof = _build_train_oracle_cov_by_profile(dataset_path)
    grids_by_mk = bundle.estimate_all_grids(
        rx_grids,
        ht_grids,
        pcis,
        ssb_indices,
        raw_params,
        nv_list,
        oracle_covs_by_key=cov_by_prof,
        oracle_keys=models_list,
        cfo_hz=cfo_list,
        sto_samples=sto_list,
        n_fft=1024,
        n_cp=72,
        fs_hz=30.72e6,
    )

    snrs = raw_params[:, 0]
    bins_1db = [(float(s), float(s + 1)) for s in range(-15, 10)]
    bins_2db = [(-15.0, -13.0), (-13.0, -11.0), (-11.0, -9.0), (-9.0, -7.0), (-7.0, -5.0), (-5.0, -3.0), (-3.0, -1.0), (-1.0, 2.0), (2.0, 5.0), (5.0, 10.0)]

    rows_1db: List[Dict[str, Any]] = []
    rows_2db: List[Dict[str, Any]] = []

    for mk, label in METHOD_LABELS.items():
        est_grids = grids_by_mk[mk]
        bler_arr, evm_arr = _parallel_decode_grids(
            rx_grids, est_grids, pcis, ssb_indices, nv_list,
            list_size=list_size, num_workers=num_workers,
        )
        nmse_arr = np.array(
            [nmse_pbch_dmrs_576(est_grids[i], ht_grids[i])[1] for i in range(n)],
            dtype=np.float64,
        )
        for target_rows, bin_list in ((rows_1db, bins_1db), (rows_2db, bins_2db)):
            for lo, hi in bin_list:
                mask = (snrs >= lo) & (snrs <= hi if hi == 10.0 else snrs < hi)
                cnt = int(np.sum(mask))
                if cnt == 0:
                    continue
                target_rows.append(
                    {
                        "snr_bin": f"[{lo:+.0f},{hi:+.0f})",
                        "snr_mid_db": 0.5 * (lo + hi),
                        "method_key": mk,
                        "method": label,
                        "n_samples": cnt,
                        "bler_pct": 100.0 * float(np.mean(bler_arr[mask])),
                        "bler_rate": float(np.mean(bler_arr[mask])),
                        "mean_nmse_576_db": float(np.mean(nmse_arr[mask])),
                        "mean_evm_pct": float(np.mean(evm_arr[mask])),
                    }
                )

    _write_csv(out_dir / "test_split_bler_1db.csv", rows_1db, list(rows_1db[0].keys()))
    _write_csv(out_dir / "test_split_bler_2db.csv", rows_2db, list(rows_2db[0].keys()))
    return rows_1db, rows_2db


def eval_controlled_waterfall_sweep(
    bundle: EstimatorBundle,
    out_dir: Path,
    *,
    sweep_seed: int,
    trials_per_pt: int,
    cal_trials: int,
    batch_size: int,
    list_size: int,
    num_workers: int,
    device_str: str,
    fast_smoke: bool,
) -> List[Dict[str, Any]]:
    gen = _build_td_generator(seed=int(sweep_seed), device=device_str)
    tx_fn = make_3gpp_tx_grid_fn(seed=int(sweep_seed))
    n_fft, n_cp, fs_hz = gen.config.n_fft, gen.config.n_cp, gen.config.sampling_frequency_hz

    snr_grid = [-12.0, -8.0, -4.0, 0.0] if fast_smoke else [float(s) for s in range(-15, 3)]
    scenarios = (
        [("CDL-C_DS100ns_30kmh", "CDL-C", 100.0, 30.0)]
        if fast_smoke
        else [
            ("CDL-C_DS100ns_30kmh", "CDL-C", 100.0, 30.0),
            ("CDL-C_DS300ns_120kmh", "CDL-C", 300.0, 120.0),
            ("CDL-D_DS100ns_30kmh", "CDL-D", 100.0, 30.0),
        ]
    )

    cov_cache: Dict[Tuple[str, float, float], np.ndarray] = {}
    realization_counter = 500_000
    rows: List[Dict[str, Any]] = []

    for sc_name, model_name, ds_ns, spd_kmh in scenarios:
        print(f"  [Waterfall Sweep] Generating {sc_name} ({len(snr_grid)} SNRs x {trials_per_pt} trials)...")
        cov_full = _get_or_build_oracle_cov(
            cov_cache, model_name, ds_ns, spd_kmh, cal_trials, int(sweep_seed), int(batch_size), device_str
        )
        params_all = []
        for snr_db in snr_grid:
            for _ in range(trials_per_pt):
                params_all.append(_sample_fixed_operating_params(gen, model_name, ds_ns, spd_kmh, snr_db, realization_counter))
                realization_counter += 1
        samples_all = gen.generate_batch(
            params_list=params_all, tx_grid_fn=tx_fn, batch_size=int(batch_size), add_noise=True
        )

        n_tot = len(samples_all)
        rx_grids = [s.rx[0] for s in samples_all]
        ht_grids = [s.h_true[0] for s in samples_all]
        pcis = [int(s.params.pci) for s in samples_all]
        ssb_indices = [int(s.params.ssb_index) for s in samples_all]
        raw_params = np.array(
            [[float(s.params.snr_db), float(s.params.doppler_hz), float(s.params.delay_spread_ns)] for s in samples_all],
            dtype=np.float32,
        )
        nv_list = [float(s.nv_true) for s in samples_all]
        cfo_list = [float(s.params.cfo_hz) for s in samples_all]
        sto_list = [float(s.params.sto_samples) for s in samples_all]
        cov_key = (model_name, float(ds_ns), float(spd_kmh))
        oracle_keys = [cov_key] * n_tot

        grids_by_mk = bundle.estimate_all_grids(
            rx_grids,
            ht_grids,
            pcis,
            ssb_indices,
            raw_params,
            nv_list,
            oracle_covs_by_key={cov_key: cov_full},
            oracle_keys=oracle_keys,
            cfo_hz=cfo_list,
            sto_samples=sto_list,
            n_fft=n_fft,
            n_cp=n_cp,
            fs_hz=fs_hz,
        )

        for mk, label in METHOD_LABELS.items():
            est_grids = grids_by_mk[mk]
            bler_arr, evm_arr = _parallel_decode_grids(
                rx_grids, est_grids, pcis, ssb_indices, nv_list,
                list_size=list_size, num_workers=num_workers,
            )
            nmse_arr = np.array(
                [nmse_pbch_dmrs_576(est_grids[i], ht_grids[i])[1] for i in range(n_tot)],
                dtype=np.float64,
            )
            for s_idx, snr_db in enumerate(snr_grid):
                sl = slice(s_idx * trials_per_pt, (s_idx + 1) * trials_per_pt)
                rows.append(
                    {
                        "scenario": sc_name,
                        "channel_model": model_name,
                        "delay_spread_ns": ds_ns,
                        "ue_speed_kmh": spd_kmh,
                        "snr_db": snr_db,
                        "method_key": mk,
                        "method": label,
                        "n_trials": trials_per_pt,
                        "bler_rate": float(np.mean(bler_arr[sl])),
                        "bler_pct": 100.0 * float(np.mean(bler_arr[sl])),
                        "mean_nmse_576_db": float(np.mean(nmse_arr[sl])),
                        "mean_evm_pct": float(np.mean(evm_arr[sl])),
                    }
                )

    _write_csv(out_dir / "bler_waterfall_sweep.csv", rows, list(rows[0].keys()))
    return rows


def plot_bler_waterfalls(
    out_dir: Path,
    rows_2db: Sequence[Mapping[str, Any]],
    sweep_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, str]:
    artifacts: Dict[str, str] = {}

    # 1. Test Split BLER plot
    fig, ax = plt.subplots(figsize=(9.0, 5.2), dpi=200)
    for mk, label in METHOD_LABELS.items():
        pts = sorted((r for r in rows_2db if r["method_key"] == mk), key=lambda z: float(z["snr_mid_db"]))
        xs = [float(p["snr_mid_db"]) for p in pts]
        ys = [max(float(p["bler_rate"]), 1e-3) for p in pts]
        ax.plot(xs, ys, label=label, **METHOD_STYLE[mk], markersize=4.5)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1.15)
    ax.set_xlim(-15.0, 8.0)
    ax.axhline(0.1, color="#999999", linestyle=":", linewidth=0.9, label="BLER = 10% target")
    ax.set_xlabel("SNR [dB] (Bin Midpoint)")
    ax.set_ylabel("PBCH Conditional BLER (log scale, floor=1e-3)")
    ax.set_title("Test Split PBCH BLER Waterfall (CDL-C/D + RF Impairments, N=2,000)", fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.2, loc="lower left", ncol=2)
    fig.tight_layout()
    p1 = out_dir / "plot_bler_test_split.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    artifacts["plot_bler_test_split_png"] = str(p1)

    # 2. Controlled 1-dB Waterfall Sweep panels + combined mean
    scenarios = list(dict.fromkeys(r["scenario"] for r in sweep_rows))
    fig, axes = plt.subplots(1, len(scenarios) + 1, figsize=(5.0 * (len(scenarios) + 1), 4.8), dpi=200, sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, sc in enumerate(scenarios):
        ax = axes_flat[idx]
        sub = [r for r in sweep_rows if r["scenario"] == sc]
        for mk, label in METHOD_LABELS.items():
            pts = sorted((r for r in sub if r["method_key"] == mk), key=lambda z: float(z["snr_db"]))
            xs = [float(p["snr_db"]) for p in pts]
            ys = [max(float(p["bler_rate"]), 1e-3) for p in pts]
            ax.plot(xs, ys, label=label, **METHOD_STYLE[mk], markersize=3.8)
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 1.15)
        ax.axhline(0.1, color="#aaaaaa", linestyle=":", linewidth=0.9)
        ax.set_title(sc, fontsize=10, fontweight="bold")
        ax.set_xlabel("SNR [dB]")
        if idx == 0:
            ax.set_ylabel("PBCH Conditional BLER (log scale)")
        ax.grid(True, which="both", alpha=0.3)

    # Combined average across scenarios
    ax_avg = axes_flat[-1]
    snr_vals = sorted({float(r["snr_db"]) for r in sweep_rows})
    for mk, label in METHOD_LABELS.items():
        ys = []
        for s_val in snr_vals:
            vals = [float(r["bler_rate"]) for r in sweep_rows if r["method_key"] == mk and abs(float(r["snr_db"]) - s_val) < 1e-6]
            ys.append(max(float(np.mean(vals)), 1e-3))
        ax_avg.plot(snr_vals, ys, label=label, **METHOD_STYLE[mk], markersize=3.8)
    ax_avg.set_yscale("log")
    ax_avg.set_ylim(1e-3, 1.15)
    ax_avg.axhline(0.1, color="#aaaaaa", linestyle=":", linewidth=0.9)
    ax_avg.set_title("Combined Mean (All Scenarios)", fontsize=10, fontweight="bold")
    ax_avg.set_xlabel("SNR [dB]")
    ax_avg.grid(True, which="both", alpha=0.3)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8.3, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("3GPP PBCH BLER Waterfall Curves (144-RE DM-RS, Polar SCL L=8)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    p2 = out_dir / "plot_bler_waterfall_curves.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    artifacts["plot_bler_waterfall_curves_png"] = str(p2)
    return artifacts


def write_bler_report(
    out_dir: Path,
    rows_2db: Sequence[Mapping[str, Any]],
    sweep_rows: Sequence[Mapping[str, Any]],
) -> Path:
    lines: List[str] = [
        "# 144-RE PBCH BLER Waterfall Curve Evaluation Report",
        "",
        "## 1. Controlled 1-dB Waterfall Sweep (Combined Average Across Scenarios)",
    ]
    snrs = sorted({float(r["snr_db"]) for r in sweep_rows})
    lines.append("| Method | " + " | ".join(f"{s:+.0f} dB" for s in snrs) + " |")
    lines.append("| :--- | " + " | ".join("---:" for _ in snrs) + " |")
    for mk, label in METHOD_LABELS.items():
        vals = []
        for s_val in snrs:
            sub = [float(r["bler_pct"]) for r in sweep_rows if r["method_key"] == mk and abs(float(r["snr_db"]) - s_val) < 1e-6]
            vals.append(f"{float(np.mean(sub)):.1f}%" if sub else "N/A")
        lines.append(f"| {label} | " + " | ".join(vals) + " |")

    bins = list(dict.fromkeys(r["snr_bin"] for r in rows_2db))
    lines.extend([
        "",
        "## 2. Test Split (`dataset_3gpp_3p5g.h5`, N=2,000) BLER by SNR Bin",
        "| Method | " + " | ".join(bins) + " |",
        "| :--- | " + " | ".join("---:" for _ in bins) + " |",
    ])
    for mk, label in METHOD_LABELS.items():
        vals = []
        for b in bins:
            hit = [r for r in rows_2db if r["method_key"] == mk and r["snr_bin"] == b]
            vals.append(f"{float(hit[0]['bler_pct']):.1f}%" if hit else "N/A")
        lines.append(f"| {label} | " + " | ".join(vals) + " |")

    p = out_dir / "bler_waterfall_report.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate PBCH BLER Waterfall Curves across 144-RE estimators.")
    ap.add_argument("--dataset", type=str, default="results/dataset_3gpp_3p5g/dataset_3gpp_3p5g.h5")
    ap.add_argument("--out-dir", type=str, default="results/bler_waterfall_144re")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--sweep-seed", type=int, default=42)
    ap.add_argument("--trials-per-pt", type=int, default=80)
    ap.add_argument("--cal-trials", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--list-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=min(12, max(1, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--fast-smoke", action="store_true")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = Path(args.dataset)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    workers = 2 if args.fast_smoke else int(args.workers)

    t0 = time.perf_counter()
    print(f"[BLER Waterfall] device={device} | workers={workers} | out_dir={out_dir}")
    bundle = EstimatorBundle(device=device, dataset_path=dataset_path)

    print("[Stage 1] Evaluating Test Split BLER...")
    rows_1db, rows_2db = eval_test_split_bler(
        bundle,
        dataset_path,
        out_dir,
        max_samples=40 if args.fast_smoke else None,
        list_size=int(args.list_size),
        num_workers=workers,
    )

    print("[Stage 2] Evaluating Controlled 1-dB Waterfall Sweep...")
    sweep_rows = eval_controlled_waterfall_sweep(
        bundle,
        out_dir,
        sweep_seed=int(args.sweep_seed),
        trials_per_pt=10 if args.fast_smoke else int(args.trials_per_pt),
        cal_trials=20 if args.fast_smoke else int(args.cal_trials),
        batch_size=int(args.batch_size),
        list_size=int(args.list_size),
        num_workers=workers,
        device_str="cuda:0" if device.type == "cuda" else "cpu",
        fast_smoke=bool(args.fast_smoke),
    )

    artifacts = plot_bler_waterfalls(out_dir, rows_2db, sweep_rows)
    report_path = write_bler_report(out_dir, rows_2db, sweep_rows)
    artifacts["report_md"] = str(report_path)
    _write_json_strict(
        out_dir / "summary.json",
        {
            "elapsed_s": time.perf_counter() - t0,
            "workers": workers,
            "list_size": int(args.list_size),
            "trials_per_pt": 10 if args.fast_smoke else int(args.trials_per_pt),
            "artifacts": artifacts,
        },
    )
    print(f"[Done] Elapsed: {time.perf_counter() - t0:.1f}s | Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
