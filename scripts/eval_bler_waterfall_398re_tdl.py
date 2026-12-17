"""PBCH BLER Waterfall Curve Evaluation across 398-RE TDL SSB Channel Estimators.

Simulates 3GPP TS 38.212 Polar SCL (list_size=8) + CRC-24C decoding after MMSE
equalization across all 398-RE (DM-RS + PSS + SSS) estimators in
``configs/benchmark_fair_398re_tdl.json``:
  - ``ls_interp_398`` (LS + 1D Freq Interp)
  - ``reesnet_398_pci`` (ReEsNet, 398-RE, ls_interp_pci)
  - ``mlpmixer_398_pci`` (MLP-Mixer L=1, C=64, 398-RE, ls_interp_pci)
  - ``vit_blind_398_pci`` (ViT Blind L=1, d=128, 398-RE, ls_interp_pci)
  - ``olp_398_ls_interp_pci_linear`` (Linear, out_576, 398-RE, ls_interp_pci)
  - ``olp_398_ls_interp_pci_mlp1`` (MLP1 H=512, out_576, 398-RE, ls_interp_pci)
  - ``yednn_398_pci_drop00`` / ``yednn_398_pci_drop01`` (YeDNN, 398-RE, ls_interp_pci)
  - ``ideal_lmmse_398`` (Ideal LMMSE with True R_HH, N_0)
  - ``true_channel`` (True Channel / Perfect CSI Upper Bound)

Evaluates both:
  1) Dataset Test Splits: ``Test_ID`` (TDL-BCD) and ``Test_OOD`` (TDL-AE), and
  2) Controlled 1-dB Waterfall Sweep (SNR = -15..+2 dB across TDL-A/C/E scenarios).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.generate_data import make_3gpp_tx_grid_fn
from scripts.run_3gpp_3p5g_dl_benchmark import _write_csv, _write_json_strict
from scripts.run_one_layer_mlp_benchmark import build_oracle_cov_by_profile_from_split
from scripts.verify_classical_baselines_3gpp import (
    _build_td_generator,
    _get_or_build_oracle_cov,
    _sample_fixed_operating_params,
)
from src.baselines.lmmse import estimate_lmmse_empirical_oracle
from src.baselines.ls import estimate_ls_interp
from src.data.dataset import SSBChannelDataset
from src.eval.metrics import decode_pbch_batch_with_ce, nmse_pbch_dmrs_576
from src.features.pilots import (
    build_one_layer_input_features,
    ls_interp_pci_flat_to_grid_6ch,
    scatter_pbch_576_to_grid,
)
from src.models.factory import build_model
from src.models.simple_mlp_243 import extract_pbch_576_torch

PILOT_MODE: str = "dmrs_pss_sss"
INPUT_MODE: str = "ls_interp_pci"
NORM_MODE: str = "rms_only"

METHOD_LABELS: Dict[str, str] = {
    "ls_interp_398": "LS + 1D Interp (398-RE)",
    "reesnet_398_pci": "ReEsNet (398-RE)",
    "mlpmixer_398_pci": "MLP-Mixer (L=1, C=64)",
    "vit_blind_398_pci": "ViT (Blind, L=1, d=128)",
    "olp_398_ls_interp_pci_linear": "Linear (out_576)",
    "olp_398_ls_interp_pci_mlp1": "MLP1 (H=512, out_576)",
    "yednn_398_pci_drop00": "YeDNN (drop=0.0)",
    "yednn_398_pci_drop01": "YeDNN (drop=0.1)",
    "ideal_lmmse_398": "Ideal LMMSE (True R_HH, N_0)",
    "true_channel": "True Channel (Perfect CSI)",
}

METHOD_STYLE: Dict[str, Dict[str, Any]] = {
    "ls_interp_398": {"color": "#7f7f7f", "marker": "x", "linestyle": "--", "linewidth": 1.6},
    "reesnet_398_pci": {"color": "#1f77b4", "marker": "o", "linestyle": "-", "linewidth": 2.0},
    "mlpmixer_398_pci": {"color": "#d62728", "marker": "s", "linestyle": "-", "linewidth": 2.0},
    "vit_blind_398_pci": {"color": "#ff7f0e", "marker": "D", "linestyle": "-", "linewidth": 2.0},
    "olp_398_ls_interp_pci_linear": {"color": "#9467bd", "marker": "v", "linestyle": "--", "linewidth": 1.8},
    "olp_398_ls_interp_pci_mlp1": {"color": "#8c564b", "marker": "P", "linestyle": "-", "linewidth": 2.0},
    "yednn_398_pci_drop00": {"color": "#17becf", "marker": "*", "linestyle": "-", "linewidth": 2.0},
    "yednn_398_pci_drop01": {"color": "#e377c2", "marker": "X", "linestyle": "--", "linewidth": 1.9},
    "ideal_lmmse_398": {"color": "#2ca02c", "marker": "^", "linestyle": "-.", "linewidth": 1.9},
    "true_channel": {"color": "#222222", "marker": "", "linestyle": ":", "linewidth": 2.0},
}


def _resolve_repo_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (_REPO_ROOT / p)


def _build_model_from_cfg(model_cfg: Mapping[str, Any]) -> torch.nn.Module:
    family = str(model_cfg["model_family"])
    if family == "simple_one_layer_mlp":
        return build_model(
            "simple_one_layer_mlp",
            in_features=int(model_cfg["in_features"]),
            arch_mode=str(model_cfg["arch_mode"]),
            out_mode=str(model_cfg["out_mode"]),
            hidden_dim=int(model_cfg.get("hidden_dim", 512)),
            dropout=float(model_cfg.get("dropout", 0.1)),
        )
    if family in ("reesnet", "mlp_mixer", "ce_vit", "yednn"):
        return build_model(family, **model_cfg["model_kwargs"])
    raise ValueError(f"Unsupported model_family: {family!r}")


def _read_best_val_nmse_db(ckpt_dir: Path, run_name: str) -> Optional[float]:
    meta_path = ckpt_dir / run_name / "train_meta.json"
    if meta_path.is_file():
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        if "best_val_mean_nmse_576_db" in meta:
            return float(meta["best_val_mean_nmse_576_db"])
    ckpt_path = ckpt_dir / run_name / "best.pt"
    if ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "best_val_mean_nmse_576_db" in ck:
            return float(ck["best_val_mean_nmse_576_db"])
    return None


def _find_yednn_source_val_winner(
    cfg_models: Sequence[Mapping[str, Any]],
    ckpt_dir: Path,
) -> Optional[str]:
    yednn_models = [m for m in cfg_models if str(m.get("model_family")) == "yednn"]
    if not yednn_models:
        return None
    best_mk: Optional[str] = None
    best_val = float("inf")
    for m in yednn_models:
        val = _read_best_val_nmse_db(ckpt_dir, str(m["run_name"]))
        if val is not None and val < best_val:
            best_val = val
            best_mk = str(m["method_key"])
    if best_mk is None:
        return str(yednn_models[0]["method_key"])
    return best_mk


def _select_plotted_method_keys(
    cfg_models: Sequence[Mapping[str, Any]],
    ckpt_dir: Path,
    plot_all_yednn: bool,
) -> List[str]:
    yednn_models = [m for m in cfg_models if str(m.get("model_family")) == "yednn"]
    winner_mk: Optional[str] = None
    if not plot_all_yednn and len(yednn_models) > 1:
        winner_mk = _find_yednn_source_val_winner(cfg_models, ckpt_dir)

    selected: List[str] = ["ls_interp_398"]
    for m in cfg_models:
        mk = str(m["method_key"])
        if str(m.get("model_family")) == "yednn" and winner_mk is not None and mk != winner_mk:
            continue
        selected.append(mk)
    selected.extend(["ideal_lmmse_398", "true_channel"])
    return selected


def _build_all_method_labels(cfg_models: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
    labels: Dict[str, str] = {"ls_interp_398": METHOD_LABELS["ls_interp_398"]}
    for m in cfg_models:
        mk = str(m["method_key"])
        labels[mk] = METHOD_LABELS.get(mk, str(m.get("display_label", mk)))
    labels["ideal_lmmse_398"] = METHOD_LABELS["ideal_lmmse_398"]
    labels["true_channel"] = METHOD_LABELS["true_channel"]
    return labels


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
    del num_workers, chunk_size
    bler_arr, evm_arr = decode_pbch_batch_with_ce(
        rx_grids,
        h_est_grids,
        pcis,
        ssb_indices,
        noise_vars,
        list_size=int(list_size),
        batch_size=512,
    )
    return bler_arr.astype(np.float64), evm_arr.astype(np.float64)


class EstimatorBundle398:
    """Loads 398-RE checkpoints and estimates full [N, 240, 4] complex SSB channel grids."""

    def __init__(
        self,
        device: torch.device,
        cfg: Mapping[str, Any],
        ckpt_dir: Path,
    ) -> None:
        self.device = device
        self.cfg = cfg
        self.ckpt_dir = ckpt_dir
        self.model_cfgs: List[Mapping[str, Any]] = list(cfg["models"])
        self.models: Dict[str, Tuple[torch.nn.Module, Mapping[str, Any]]] = {}

        for m_cfg in self.model_cfgs:
            mk = str(m_cfg["method_key"])
            run_name = str(m_cfg["run_name"])
            ckpt_path = ckpt_dir / run_name / "best.pt"
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Missing checkpoint for {mk}: {ckpt_path}")
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            mdl = _build_model_from_cfg(m_cfg).to(device)
            mdl.load_state_dict(ck["model_state_dict"])
            mdl.eval()
            self.models[mk] = (mdl, m_cfg)

    def estimate_all_grids(
        self,
        rx_grids: Sequence[np.ndarray],
        h_true_grids: Sequence[np.ndarray],
        pcis: Sequence[int],
        ssb_indices: Sequence[int],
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
        out: Dict[str, List[np.ndarray]] = {"ls_interp_398": []}
        for m_cfg in self.model_cfgs:
            out[str(m_cfg["method_key"])] = []
        out["ideal_lmmse_398"] = []
        out["true_channel"] = [np.asarray(ht, dtype=np.complex64) for ht in h_true_grids]

        x_flat = np.empty((n, 1924), dtype=np.float32)
        scales = np.empty((n,), dtype=np.float32)

        for i in range(n):
            rx_g = rx_grids[i]
            pci = int(pcis[i])
            ssb_idx = int(ssb_indices[i])

            out["ls_interp_398"].append(
                estimate_ls_interp(rx_g, pci=pci, ssb_index=ssb_idx, pilot_mode=PILOT_MODE).astype(np.complex64)
            )

            feat = build_one_layer_input_features(
                rx_grid=rx_g,
                pci=pci,
                ssb_index=ssb_idx,
                h_true=None,
                pilot_mode=PILOT_MODE,
                input_mode=INPUT_MODE,
                norm_mode=NORM_MODE,
            )
            x_flat[i] = feat["x"]
            scales[i] = float(feat["scale"])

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
            out["ideal_lmmse_398"].append(h_or.astype(np.complex64))

        x_t = torch.from_numpy(x_flat)
        pci_t = torch.as_tensor(pcis, dtype=torch.long)

        for m_cfg in self.model_cfgs:
            mk = str(m_cfg["method_key"])
            family = str(m_cfg["model_family"])
            mdl, _ = self.models[mk]

            preds: List[np.ndarray] = []
            with torch.no_grad():
                for start in range(0, n, 512):
                    xb = x_t[start : start + 512].to(self.device)
                    if family == "simple_one_layer_mlp":
                        pci_b = pci_t[start : start + 512].to(self.device)
                        pred_576 = mdl(xb, pci=pci_b)
                    elif family in ("reesnet", "mlp_mixer", "ce_vit"):
                        grid_6ch = ls_interp_pci_flat_to_grid_6ch(xb)
                        raw_out = mdl(grid_6ch)
                        pred_576 = extract_pbch_576_torch(raw_out)
                    elif family == "yednn":
                        in_mode = str(m_cfg.get("model_kwargs", {}).get("input_mode", "grid"))
                        if in_mode == "flat":
                            raw_out = mdl(xb)
                        else:
                            grid_6ch = ls_interp_pci_flat_to_grid_6ch(xb)
                            raw_out = mdl(grid_6ch)
                        pred_576 = extract_pbch_576_torch(raw_out)
                    else:
                        raise ValueError(f"Unsupported model_family: {family!r}")
                    preds.append(pred_576.cpu().numpy())

            p_np = np.concatenate(preds, axis=0)
            p_c = (
                p_np[:, 0, :, 0].astype(np.float64) + 1j * p_np[:, 1, :, 0].astype(np.float64)
            ) * scales[:, None].astype(np.float64)
            out[mk] = [scatter_pbch_576_to_grid(p_c[i]).astype(np.complex64) for i in range(n)]

        return out


def eval_test_split_bler(
    bundle: EstimatorBundle398,
    dataset_path: Path,
    cov_source_dataset_path: Path,
    cov_source_split: str,
    prefix: str,
    out_dir: Path,
    *,
    method_labels: Mapping[str, str],
    max_samples: Optional[int],
    list_size: int,
    num_workers: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    with h5py.File(dataset_path, "r") as f:
        n_fft = int(f.attrs.get("n_fft", 1024))
        n_cp = int(f.attrs.get("n_cp", 72))
        fs_hz = float(f.attrs.get("fs_hz", 30.72e6))

    with SSBChannelDataset(
        hdf5_path=dataset_path,
        split="test",
        mode="single_ssb",
        burst_index=0,
        load_in_memory=True,
        apply_rf_impairment=False,
    ) as ds:
        n = len(ds) if max_samples is None else min(int(max_samples), len(ds))
        test_ids = ds.realization_ids[:n]
        rx_grids: List[np.ndarray] = []
        ht_grids: List[np.ndarray] = []
        pcis: List[int] = []
        ssb_indices: List[int] = []
        snrs = np.empty((n,), dtype=np.float32)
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
            snrs[i] = float(it["snr_db"])
            nv_list.append(float(it["nv_true"]))
            cfo_list.append(float(it.get("cfo_hz", 0.0)))
            sto_list.append(float(it.get("sto_samples", 0.0)))
            models_list.append(str(it["channel_model"]))

    cov_by_prof = build_oracle_cov_by_profile_from_split(
        cov_source_dataset_path,
        cov_source_split,
        disjoint_check_ids=test_ids,
    )
    grids_by_mk = bundle.estimate_all_grids(
        rx_grids,
        ht_grids,
        pcis,
        ssb_indices,
        nv_list,
        oracle_covs_by_key=cov_by_prof,
        oracle_keys=models_list,
        cfo_hz=cfo_list,
        sto_samples=sto_list,
        n_fft=n_fft,
        n_cp=n_cp,
        fs_hz=fs_hz,
    )

    bins_1db = [(float(s), float(s + 1)) for s in range(-15, 10)]
    bins_2db = [
        (-15.0, -13.0),
        (-13.0, -11.0),
        (-11.0, -9.0),
        (-9.0, -7.0),
        (-7.0, -5.0),
        (-5.0, -3.0),
        (-3.0, -1.0),
        (-1.0, 2.0),
        (2.0, 5.0),
        (5.0, 10.0),
    ]

    rows_1db: List[Dict[str, Any]] = []
    rows_2db: List[Dict[str, Any]] = []

    for mk, label in method_labels.items():
        est_grids = grids_by_mk[mk]
        bler_arr, evm_arr = _parallel_decode_grids(
            rx_grids,
            est_grids,
            pcis,
            ssb_indices,
            nv_list,
            list_size=list_size,
            num_workers=num_workers,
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

    fieldnames = [
        "snr_bin",
        "snr_mid_db",
        "method_key",
        "method",
        "n_samples",
        "bler_pct",
        "bler_rate",
        "mean_nmse_576_db",
        "mean_evm_pct",
    ]
    _write_csv(out_dir / f"{prefix}_bler_1db.csv", rows_1db, fieldnames)
    _write_csv(out_dir / f"{prefix}_bler_2db.csv", rows_2db, fieldnames)
    return rows_1db, rows_2db


def eval_controlled_waterfall_sweep(
    bundle: EstimatorBundle398,
    out_dir: Path,
    *,
    method_labels: Mapping[str, str],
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
        [("TDL-C_DS100ns_30kmh", "TDL-C", 100.0, 30.0)]
        if fast_smoke
        else [
            ("TDL-C_DS100ns_30kmh", "TDL-C", 100.0, 30.0),
            ("TDL-A_DS100ns_30kmh", "TDL-A", 100.0, 30.0),
            ("TDL-E_DS300ns_120kmh", "TDL-E", 300.0, 120.0),
            ("TDL-A_DS300ns_120kmh", "TDL-A", 300.0, 120.0),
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
                params_all.append(
                    _sample_fixed_operating_params(gen, model_name, ds_ns, spd_kmh, snr_db, realization_counter)
                )
                realization_counter += 1
        samples_all = gen.generate_batch(
            params_list=params_all, tx_grid_fn=tx_fn, batch_size=int(batch_size), add_noise=True
        )

        n_tot = len(samples_all)
        rx_grids = [s.rx[0] for s in samples_all]
        ht_grids = [s.h_true[0] for s in samples_all]
        pcis = [int(s.params.pci) for s in samples_all]
        ssb_indices = [int(s.params.ssb_index) for s in samples_all]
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
            nv_list,
            oracle_covs_by_key={cov_key: cov_full},
            oracle_keys=oracle_keys,
            cfo_hz=cfo_list,
            sto_samples=sto_list,
            n_fft=n_fft,
            n_cp=n_cp,
            fs_hz=fs_hz,
        )

        for mk, label in method_labels.items():
            est_grids = grids_by_mk[mk]
            bler_arr, evm_arr = _parallel_decode_grids(
                rx_grids,
                est_grids,
                pcis,
                ssb_indices,
                nv_list,
                list_size=list_size,
                num_workers=num_workers,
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
    rows_id_2db: Sequence[Mapping[str, Any]],
    rows_ood_2db: Sequence[Mapping[str, Any]],
    sweep_rows: Sequence[Mapping[str, Any]],
    *,
    plotted_method_labels: Mapping[str, str],
    trials_per_pt: int,
) -> Dict[str, str]:
    artifacts: Dict[str, str] = {}
    default_style = {"color": "#bcbd22", "marker": "o", "linestyle": "-", "linewidth": 1.8}

    # 1. Test_ID vs Test_OOD side-by-side BLER plot
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200, sharey=True)
    panels = [
        (axes[0], rows_id_2db, "Test_ID (TDL-BCD, N=1,500)"),
        (axes[1], rows_ood_2db, "Test_OOD (TDL-AE, N=2,000)"),
    ]
    for idx, (ax, rows, title) in enumerate(panels):
        for mk, label in plotted_method_labels.items():
            pts = sorted((r for r in rows if r["method_key"] == mk), key=lambda z: float(z["snr_mid_db"]))
            xs = [float(p["snr_mid_db"]) for p in pts]
            ys = [max(float(p["bler_rate"]), 1e-3) for p in pts]
            ax.plot(xs, ys, label=label, **METHOD_STYLE.get(mk, default_style), markersize=4.5)
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 1.15)
        ax.set_xlim(-15.0, 8.0)
        ax.axhline(0.1, color="#999999", linestyle="--", linewidth=1.0, label="BLER = 10% target")
        ax.set_xlabel("SNR [dB] (Bin Midpoint)")
        if idx == 0:
            ax.set_ylabel("PBCH Conditional BLER (log scale, floor=1e-3)")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, which="both", alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8.3, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("3GPP PBCH BLER: Test_ID (TDL-BCD) vs Test_OOD (TDL-AE) [398-RE, Polar SCL L=8]", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    p1 = out_dir / "plot_bler_test_id_vs_ood.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    artifacts["plot_bler_test_id_vs_ood_png"] = str(p1)

    # 2. Controlled 1-dB Waterfall Sweep panels + combined mean
    scenarios = list(dict.fromkeys(r["scenario"] for r in sweep_rows))
    fig, axes = plt.subplots(1, len(scenarios) + 1, figsize=(5.0 * (len(scenarios) + 1), 4.8), dpi=200, sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, sc in enumerate(scenarios):
        ax = axes_flat[idx]
        sub = [r for r in sweep_rows if r["scenario"] == sc]
        for mk, label in plotted_method_labels.items():
            pts = sorted((r for r in sub if r["method_key"] == mk), key=lambda z: float(z["snr_db"]))
            xs = [float(p["snr_db"]) for p in pts]
            ys = [max(float(p["bler_rate"]), 1e-3) for p in pts]
            ax.plot(xs, ys, label=label, **METHOD_STYLE.get(mk, default_style), markersize=3.8)
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 1.15)
        ax.axhline(0.1, color="#aaaaaa", linestyle="--", linewidth=0.9)
        ax.set_title(sc, fontsize=10, fontweight="bold")
        ax.set_xlabel("SNR [dB]")
        if idx == 0:
            ax.set_ylabel("PBCH Conditional BLER (log scale)")
        ax.grid(True, which="both", alpha=0.3)

    ax_avg = axes_flat[-1]
    snr_vals = sorted({float(r["snr_db"]) for r in sweep_rows})
    for mk, label in plotted_method_labels.items():
        ys = []
        for s_val in snr_vals:
            vals = [
                float(r["bler_rate"])
                for r in sweep_rows
                if r["method_key"] == mk and abs(float(r["snr_db"]) - s_val) < 1e-6
            ]
            ys.append(max(float(np.mean(vals)), 1e-3))
        ax_avg.plot(snr_vals, ys, label=label, **METHOD_STYLE.get(mk, default_style), markersize=3.8)
    ax_avg.set_yscale("log")
    ax_avg.set_ylim(1e-3, 1.15)
    ax_avg.axhline(0.1, color="#aaaaaa", linestyle="--", linewidth=0.9)
    ax_avg.set_title("Combined Mean (All Scenarios)", fontsize=10, fontweight="bold")
    ax_avg.set_xlabel("SNR [dB]")
    ax_avg.grid(True, which="both", alpha=0.3)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.3, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(
        f"3GPP PBCH BLER Waterfall Curves (398-RE DM-RS+PSS+SSS, TDL, Polar SCL L=8, N={trials_per_pt}/pt)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    p2 = out_dir / "plot_bler_waterfall_curves.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    artifacts["plot_bler_waterfall_curves_png"] = str(p2)
    return artifacts


def _append_bin_table(
    lines: List[str],
    title: str,
    rows: Sequence[Mapping[str, Any]],
    method_labels: Mapping[str, str],
) -> None:
    bins = list(dict.fromkeys(r["snr_bin"] for r in rows))
    lines.extend([
        "",
        title,
        "| Method | " + " | ".join(bins) + " |",
        "| :--- | " + " | ".join("---:" for _ in bins) + " |",
    ])
    for mk, label in method_labels.items():
        vals = []
        for b in bins:
            hit = [r for r in rows if r["method_key"] == mk and r["snr_bin"] == b]
            vals.append(f"{float(hit[0]['bler_pct']):.1f}%" if hit else "N/A")
        lines.append(f"| {label} | " + " | ".join(vals) + " |")


def write_bler_report(
    out_dir: Path,
    rows_id_2db: Sequence[Mapping[str, Any]],
    rows_ood_2db: Sequence[Mapping[str, Any]],
    sweep_rows: Sequence[Mapping[str, Any]],
    *,
    method_labels: Mapping[str, str],
    selected_yednn_winner: Optional[str] = None,
) -> Path:
    report_labels = {
        mk: (f"{lbl} (Source-Val winner)" if mk == selected_yednn_winner else lbl)
        for mk, lbl in method_labels.items()
    }
    lines: List[str] = [
        "# 398-RE TDL PBCH BLER Waterfall Curve Evaluation Report",
        "",
        "## 1. Controlled 1-dB Waterfall Sweep (Combined Average Across Scenarios)",
    ]
    snrs = sorted({float(r["snr_db"]) for r in sweep_rows})
    lines.append("| Method | " + " | ".join(f"{s:+.0f} dB" for s in snrs) + " |")
    lines.append("| :--- | " + " | ".join("---:" for _ in snrs) + " |")
    for mk, label in report_labels.items():
        vals = []
        for s_val in snrs:
            sub = [
                float(r["bler_pct"])
                for r in sweep_rows
                if r["method_key"] == mk and abs(float(r["snr_db"]) - s_val) < 1e-6
            ]
            vals.append(f"{float(np.mean(sub)):.1f}%" if sub else "N/A")
        lines.append(f"| {label} | " + " | ".join(vals) + " |")

    _append_bin_table(lines, "## 2. Test_ID (TDL-BCD) BLER by SNR Bin", rows_id_2db, report_labels)
    _append_bin_table(lines, "## 3. Test_OOD (TDL-AE) BLER by SNR Bin", rows_ood_2db, report_labels)

    p = out_dir / "bler_waterfall_report.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate PBCH BLER Waterfall Curves across 398-RE TDL estimators.")
    ap.add_argument("--config", type=str, default="configs/benchmark_fair_398re_tdl.json")
    ap.add_argument("--ckpt-dir", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--sweep-seed", type=int, default=42)
    ap.add_argument("--trials-per-pt", type=int, default=500)
    ap.add_argument("--cal-trials", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--list-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=min(12, max(1, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--plot-all-yednn", action="store_true")
    ap.add_argument("--fast-smoke", action="store_true")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    config_path = _resolve_repo_path(args.config)
    with config_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    ckpt_dir_raw = args.ckpt_dir if args.ckpt_dir is not None else (
        cfg["smoke_output_dir"] if args.fast_smoke else cfg["output_dir"]
    )
    ckpt_dir = _resolve_repo_path(ckpt_dir_raw)

    out_dir_raw = args.out_dir if args.out_dir is not None else (
        "results/bler_waterfall_398re_tdl_smoke" if args.fast_smoke else "results/bler_waterfall_398re_tdl"
    )
    out_dir = _resolve_repo_path(out_dir_raw)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    workers = 2 if args.fast_smoke else int(args.workers)
    max_samples = 40 if args.fast_smoke else None

    t0 = time.perf_counter()
    print(f"[BLER Waterfall 398-RE] device={device} | workers={workers} | ckpt_dir={ckpt_dir} | out_dir={out_dir}")
    bundle = EstimatorBundle398(device=device, cfg=cfg, ckpt_dir=ckpt_dir)

    all_method_labels = _build_all_method_labels(bundle.model_cfgs)
    selected_yednn_winner = _find_yednn_source_val_winner(bundle.model_cfgs, ckpt_dir)
    plotted_keys = _select_plotted_method_keys(
        bundle.model_cfgs, ckpt_dir, plot_all_yednn=bool(args.plot_all_yednn)
    )
    plotted_method_labels: Dict[str, str] = {}
    for mk in plotted_keys:
        base_lbl = all_method_labels[mk]
        if mk == selected_yednn_winner:
            plotted_method_labels[mk] = f"{base_lbl} (best val)"
        else:
            plotted_method_labels[mk] = base_lbl
    trials_per_pt = 10 if args.fast_smoke else int(args.trials_per_pt)

    id_test_path = _resolve_repo_path(cfg["id_test_dataset_path"])
    ood_test_path = _resolve_repo_path(cfg["dataset_path"])
    ood_cov_cal_path = _resolve_repo_path(cfg["ood_cov_cal_dataset_path"])

    print("[Stage 1a] Evaluating Test_ID (TDL-BCD) BLER...")
    _, rows_id_2db = eval_test_split_bler(
        bundle,
        dataset_path=id_test_path,
        cov_source_dataset_path=ood_test_path,
        cov_source_split="train",
        prefix="test_id",
        out_dir=out_dir,
        method_labels=all_method_labels,
        max_samples=max_samples,
        list_size=int(args.list_size),
        num_workers=workers,
    )

    print("[Stage 1b] Evaluating Test_OOD (TDL-AE) BLER...")
    _, rows_ood_2db = eval_test_split_bler(
        bundle,
        dataset_path=ood_test_path,
        cov_source_dataset_path=ood_cov_cal_path,
        cov_source_split="train",
        prefix="test_ood",
        out_dir=out_dir,
        method_labels=all_method_labels,
        max_samples=max_samples,
        list_size=int(args.list_size),
        num_workers=workers,
    )

    print("[Stage 2] Evaluating Controlled 1-dB Waterfall Sweep...")
    sweep_rows = eval_controlled_waterfall_sweep(
        bundle,
        out_dir,
        method_labels=all_method_labels,
        sweep_seed=int(args.sweep_seed),
        trials_per_pt=trials_per_pt,
        cal_trials=20 if args.fast_smoke else int(args.cal_trials),
        batch_size=int(args.batch_size),
        list_size=int(args.list_size),
        num_workers=workers,
        device_str="cuda:0" if device.type == "cuda" else "cpu",
        fast_smoke=bool(args.fast_smoke),
    )

    artifacts = plot_bler_waterfalls(
        out_dir,
        rows_id_2db,
        rows_ood_2db,
        sweep_rows,
        plotted_method_labels=plotted_method_labels,
        trials_per_pt=trials_per_pt,
    )
    report_path = write_bler_report(
        out_dir,
        rows_id_2db,
        rows_ood_2db,
        sweep_rows,
        method_labels=all_method_labels,
        selected_yednn_winner=selected_yednn_winner,
    )
    artifacts["report_md"] = str(report_path)
    artifacts["test_id_bler_1db_csv"] = str(out_dir / "test_id_bler_1db.csv")
    artifacts["test_id_bler_2db_csv"] = str(out_dir / "test_id_bler_2db.csv")
    artifacts["test_ood_bler_1db_csv"] = str(out_dir / "test_ood_bler_1db.csv")
    artifacts["test_ood_bler_2db_csv"] = str(out_dir / "test_ood_bler_2db.csv")
    artifacts["bler_waterfall_sweep_csv"] = str(out_dir / "bler_waterfall_sweep.csv")

    _write_json_strict(
        out_dir / "summary.json",
        {
            "elapsed_s": time.perf_counter() - t0,
            "config": str(config_path),
            "ckpt_dir": str(ckpt_dir),
            "out_dir": str(out_dir),
            "fast_smoke": bool(args.fast_smoke),
            "workers": workers,
            "list_size": int(args.list_size),
            "trials_per_pt": trials_per_pt,
            "plotted_methods": plotted_keys,
            "selected_yednn_winner": selected_yednn_winner,
            "artifacts": artifacts,
        },
    )
    print(f"[Done] Elapsed: {time.perf_counter() - t0:.1f}s | Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
