"""PBCH BLER Waterfall Curve Evaluation across 271-RE CDL-C/D and TDL SSB Estimators.

Simulates 3GPP TS 38.212 Polar SCL (list_size=8) + CRC-24C decoding after MMSE
equalization across all 271-RE (DM-RS + SSS) estimators in
``configs/benchmark_fair_271re_cdl.json`` or ``configs/benchmark_fair_271re_tdl.json``:
  - ``ls_interp_271`` (LS + 1D Interp (271-RE))
  - ``olp_271_ls_interp_pci_linear`` (Linear, out_576, 271-RE, ls_interp_pci)
  - ``olp_271_ls_interp_pci_mlp1_lrelu`` (MLP1 H=512, LeakyReLU, out_576, 271-RE, ls_interp_pci)
  - ``yednn_271_pci_drop01_lrelu`` (YeDNN, drop=0.1, LeakyReLU, 271-RE, ls_interp_pci)
  - ``mlpmixer_271_pci`` (MLP-Mixer L=1, C=64, 271-RE, ls_interp_pci)
  - ``vit_blind_271_pci`` (ViT Blind L=1, d=128, 271-RE, ls_interp_pci)
  - ``ideal_lmmse_271`` (Ideal LMMSE with True R_HH, N_0)
  - ``true_channel`` (True Channel / Perfect CSI Upper Bound)

Evaluates both:
  1) Dataset test split(s): CDL-C/D ``test`` split or TDL ``Test_ID (TDL-BCD)`` & ``Test_OOD (TDL-AE)``, and
  2) Controlled 1-dB Waterfall Sweep (SNR = -15..+2 dB across 6 CDL-C/D or 6 TDL scenarios).
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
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
from scripts.run_fair_271re_cdl_benchmark import (
    _build_model_from_cfg_271 as build_model_from_cfg_271,
)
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
from src.models.simple_mlp_243 import extract_pbch_576_torch

PILOT_MODE: str = "dmrs_sss"
INPUT_MODE: str = "ls_interp_pci"
NORM_MODE: str = "rms_only"

METHOD_LABELS: Dict[str, str] = {
    "ls_interp_271": "LS + 1D Interp (271-RE)",
    "olp_271_ls_interp_pci_linear": "Linear (out_576)",
    "olp_271_ls_interp_pci_mlp1_lrelu": "MLP1 (H=512, LeakyReLU)",
    "yednn_271_pci_drop01_lrelu": "YeDNN (drop=0.1, LeakyReLU)",
    "mlpmixer_271_pci": "MLP-Mixer (L=1, C=64)",
    "vit_blind_271_pci": "ViT (Blind, L=1, d=128)",
    "ideal_lmmse_271": "Ideal LMMSE (True R_HH, N_0)",
    "true_channel": "True Channel (Perfect CSI)",
}

METHOD_STYLE: Dict[str, Dict[str, Any]] = {
    "ls_interp_271": {"color": "#7f7f7f", "marker": "x", "linestyle": "--", "linewidth": 1.6},
    "olp_271_ls_interp_pci_linear": {"color": "#9467bd", "marker": "v", "linestyle": "--", "linewidth": 1.8},
    "olp_271_ls_interp_pci_mlp1_lrelu": {"color": "#8c564b", "marker": "P", "linestyle": "-", "linewidth": 2.0},
    "yednn_271_pci_drop01_lrelu": {"color": "#17becf", "marker": "*", "linestyle": "-", "linewidth": 2.0},
    "mlpmixer_271_pci": {"color": "#d62728", "marker": "s", "linestyle": "-", "linewidth": 2.0},
    "vit_blind_271_pci": {"color": "#ff7f0e", "marker": "D", "linestyle": "-", "linewidth": 2.0},
    "ideal_lmmse_271": {"color": "#2ca02c", "marker": "^", "linestyle": "-.", "linewidth": 1.9},
    "true_channel": {"color": "#222222", "marker": "", "linestyle": ":", "linewidth": 2.0},
}


def _resolve_repo_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (_REPO_ROOT / p)


def _build_all_method_labels(cfg_models: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
    labels: Dict[str, str] = {"ls_interp_271": METHOD_LABELS["ls_interp_271"]}
    for m in cfg_models:
        mk = str(m["method_key"])
        labels[mk] = METHOD_LABELS.get(mk, str(m.get("display_label", mk)))
    labels["ideal_lmmse_271"] = METHOD_LABELS["ideal_lmmse_271"]
    labels["true_channel"] = METHOD_LABELS["true_channel"]
    return labels


def resolve_channel_family(channel_family: str, cfg: Mapping[str, Any]) -> str:
    """Resolve ``auto`` vs explicit ``cdl``/``tdl`` channel family from config."""
    cf = str(channel_family).lower()
    if cf in ("cdl", "tdl"):
        return cf
    if cf == "auto":
        if "id_test_dataset_path" in cfg or "tdl" in str(cfg.get("experiment_name", "")).lower():
            return "tdl"
        return "cdl"
    raise ValueError(f"Unsupported channel_family: {channel_family!r}")


def get_waterfall_scenarios(
    channel_family: str,
    fast_smoke: bool,
) -> List[Tuple[str, str, float, float]]:
    """Return controlled BLER sweep scenarios for CDL or TDL."""
    cf = str(channel_family).lower()
    if cf == "cdl":
        if fast_smoke:
            return [("CDL-C_DS100ns_30kmh", "CDL-C", 100.0, 30.0)]
        return [
            ("CDL-C_DS100ns_3kmh", "CDL-C", 100.0, 3.0),
            ("CDL-D_DS100ns_3kmh", "CDL-D", 100.0, 3.0),
            ("CDL-C_DS100ns_30kmh", "CDL-C", 100.0, 30.0),
            ("CDL-D_DS100ns_30kmh", "CDL-D", 100.0, 30.0),
            ("CDL-C_DS300ns_120kmh", "CDL-C", 300.0, 120.0),
            ("CDL-D_DS300ns_120kmh", "CDL-D", 300.0, 120.0),
        ]
    if cf == "tdl":
        if fast_smoke:
            return [("TDL-C_DS100ns_30kmh", "TDL-C", 100.0, 30.0)]
        return [
            ("TDL-C_DS100ns_3kmh", "TDL-C", 100.0, 3.0),
            ("TDL-A_DS100ns_3kmh", "TDL-A", 100.0, 3.0),
            ("TDL-C_DS100ns_30kmh", "TDL-C", 100.0, 30.0),
            ("TDL-A_DS100ns_30kmh", "TDL-A", 100.0, 30.0),
            ("TDL-E_DS300ns_120kmh", "TDL-E", 300.0, 120.0),
            ("TDL-A_DS300ns_120kmh", "TDL-A", 300.0, 120.0),
        ]
    raise ValueError(f"Unsupported channel_family: {channel_family!r}")


def _init_decode_worker() -> None:
    torch.set_num_threads(1)


def _decode_chunk_worker(
    args: Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        int,
    ],
) -> Tuple[np.ndarray, np.ndarray]:
    rx_c, he_c, pci_c, ssb_c, nv_c, list_size = args
    return decode_pbch_batch_with_ce(
        rx_c,
        he_c,
        pci_c,
        ssb_c,
        nv_c,
        list_size=int(list_size),
        batch_size=512,
    )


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
    decode_pool: Optional[ProcessPoolExecutor] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    del chunk_size
    n = len(rx_grids)
    if n == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)

    if int(num_workers) <= 1 or n < 512:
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

    rx_arr = np.asarray(rx_grids)
    he_arr = np.asarray(h_est_grids)
    pci_arr = np.asarray(pcis, dtype=np.int64)
    ssb_arr = np.asarray(ssb_indices, dtype=np.int64)
    nv_arr = np.asarray(noise_vars, dtype=np.float64)

    n_chunks = min(int(num_workers), n)
    bounds = np.linspace(0, n, n_chunks + 1, dtype=int)
    tasks = [
        (
            rx_arr[bounds[i] : bounds[i + 1]],
            he_arr[bounds[i] : bounds[i + 1]],
            pci_arr[bounds[i] : bounds[i + 1]],
            ssb_arr[bounds[i] : bounds[i + 1]],
            nv_arr[bounds[i] : bounds[i + 1]],
            int(list_size),
        )
        for i in range(n_chunks)
        if bounds[i + 1] > bounds[i]
    ]

    pool_ctx = (
        nullcontext(decode_pool)
        if decode_pool is not None
        else ProcessPoolExecutor(max_workers=int(num_workers), initializer=_init_decode_worker)
    )
    with pool_ctx as pool:
        results = list(pool.map(_decode_chunk_worker, tasks))

    bler_all = np.concatenate([r[0] for r in results], axis=0).astype(np.float64)
    evm_all = np.concatenate([r[1] for r in results], axis=0).astype(np.float64)
    return bler_all, evm_all


class EstimatorBundle271:
    """Loads 271-RE checkpoints and estimates full [N, 240, 4] complex SSB channel grids."""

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
            mdl = build_model_from_cfg_271(m_cfg).to(device)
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
        out: Dict[str, List[np.ndarray]] = {"ls_interp_271": []}
        for m_cfg in self.model_cfgs:
            out[str(m_cfg["method_key"])] = []
        out["ideal_lmmse_271"] = []
        out["true_channel"] = [np.asarray(ht, dtype=np.complex64) for ht in h_true_grids]

        x_flat = np.empty((n, 1924), dtype=np.float32)
        scales = np.empty((n,), dtype=np.float32)

        for i in range(n):
            rx_g = rx_grids[i]
            pci = int(pcis[i])
            ssb_idx = int(ssb_indices[i])

            out["ls_interp_271"].append(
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
            out["ideal_lmmse_271"].append(h_or.astype(np.complex64))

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


def _read_bler_csv_rows(csv_path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            rows.append(
                {
                    "snr_bin": str(raw["snr_bin"]),
                    "snr_mid_db": float(raw["snr_mid_db"]),
                    "method_key": str(raw["method_key"]),
                    "method": str(raw["method"]),
                    "n_samples": int(raw["n_samples"]),
                    "bler_pct": float(raw["bler_pct"]),
                    "bler_rate": float(raw["bler_rate"]),
                    "mean_nmse_576_db": float(raw["mean_nmse_576_db"]),
                    "mean_evm_pct": float(raw["mean_evm_pct"]),
                }
            )
    return rows


def _try_load_cached_test_split(
    source_dir: Path,
    out_dir: Path,
    method_keys: Sequence[str],
    *,
    out_prefix: str = "test_split_bler",
) -> Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]]:
    src_1db = source_dir / f"{out_prefix}_1db.csv"
    src_2db = source_dir / f"{out_prefix}_2db.csv"
    if not (src_1db.is_file() and src_2db.is_file()):
        return None
    rows_1db = _read_bler_csv_rows(src_1db)
    rows_2db = _read_bler_csv_rows(src_2db)
    required = set(method_keys)
    keys_1db = {r["method_key"] for r in rows_1db}
    keys_2db = {r["method_key"] for r in rows_2db}
    if not (required.issubset(keys_1db) and required.issubset(keys_2db)):
        return None
    first_mk = method_keys[0] if method_keys else next(iter(keys_2db), None)
    n_samples = (
        sum(int(r["n_samples"]) for r in rows_2db if r["method_key"] == first_mk)
        if first_mk is not None
        else 0
    )
    for src, name in ((src_1db, f"{out_prefix}_1db.csv"), (src_2db, f"{out_prefix}_2db.csv")):
        dst = out_dir / name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
    return rows_1db, rows_2db, n_samples


def eval_test_split_bler(
    bundle: EstimatorBundle271,
    dataset_path: Path,
    cov_source_dataset_path: Path,
    cov_source_split: str,
    out_dir: Path,
    *,
    method_labels: Mapping[str, str],
    max_samples: Optional[int],
    list_size: int,
    num_workers: int,
    out_prefix: str = "test_split_bler",
    decode_pool: Optional[ProcessPoolExecutor] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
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
            decode_pool=decode_pool,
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
    _write_csv(out_dir / f"{out_prefix}_1db.csv", rows_1db, fieldnames)
    _write_csv(out_dir / f"{out_prefix}_2db.csv", rows_2db, fieldnames)
    return rows_1db, rows_2db, n


def eval_controlled_waterfall_sweep(
    bundle: EstimatorBundle271,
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
    channel_family: str = "cdl",
    decode_pool: Optional[ProcessPoolExecutor] = None,
) -> List[Dict[str, Any]]:
    gen = _build_td_generator(seed=int(sweep_seed), device=device_str)
    tx_fn = make_3gpp_tx_grid_fn(seed=int(sweep_seed))
    n_fft, n_cp, fs_hz = gen.config.n_fft, gen.config.n_cp, gen.config.sampling_frequency_hz

    snr_grid = [-12.0, -8.0, -4.0, 0.0] if fast_smoke else [float(s) for s in range(-15, 3)]
    scenarios = get_waterfall_scenarios(channel_family, fast_smoke)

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
                decode_pool=decode_pool,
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

    _write_csv(out_dir / "controlled_bler_waterfall.csv", rows, list(rows[0].keys()))
    return rows


def _plot_bler_panel(
    ax: plt.Axes,
    rows: Sequence[Mapping[str, Any]],
    method_labels: Mapping[str, str],
    *,
    x_key: str,
    title: str,
    xlabel: str,
    ylabel: Optional[str],
    markersize: float,
    target_label: Optional[str] = None,
    xlim: Optional[Tuple[float, float]] = None,
) -> None:
    default_style = {"color": "#bcbd22", "marker": "o", "linestyle": "-", "linewidth": 1.8}
    for mk, label in method_labels.items():
        pts = sorted((r for r in rows if r["method_key"] == mk), key=lambda z: float(z[x_key]))
        xs = [float(p[x_key]) for p in pts]
        ys = [max(float(p["bler_rate"]), 1e-3) for p in pts]
        ax.plot(xs, ys, label=label, **METHOD_STYLE.get(mk, default_style), markersize=markersize)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1.15)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.axhline(
        0.1,
        color="#999999" if target_label else "#aaaaaa",
        linestyle="--",
        linewidth=1.0 if target_label else 0.9,
        label=target_label,
    )
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    ax.grid(True, which="both", alpha=0.3)


def plot_bler_waterfalls(
    out_dir: Path,
    rows_test_2db: Optional[Sequence[Mapping[str, Any]]],
    sweep_rows: Sequence[Mapping[str, Any]],
    *,
    method_labels: Mapping[str, str],
    n_test_samples: int = 0,
    trials_per_pt: int,
    channel_family: str = "cdl",
    rows_id_2db: Optional[Sequence[Mapping[str, Any]]] = None,
    rows_ood_2db: Optional[Sequence[Mapping[str, Any]]] = None,
    n_id_samples: int = 0,
    n_ood_samples: int = 0,
) -> Dict[str, str]:
    artifacts: Dict[str, str] = {}
    cf_upper = "TDL" if str(channel_family).lower() == "tdl" else "CDL-C/D"

    # 1. Dataset Test Split BLER plot (CDL single panel OR TDL Test_ID vs Test_OOD)
    if rows_id_2db is not None and rows_ood_2db is not None:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200, sharey=True)
        _plot_bler_panel(
            axes[0],
            rows_id_2db,
            method_labels,
            x_key="snr_mid_db",
            title=f"Test_ID (TDL-BCD, N={n_id_samples:,})",
            xlabel="SNR [dB] (Bin Midpoint)",
            ylabel="PBCH Conditional BLER (log scale, floor=1e-3)",
            markersize=4.5,
            target_label="BLER = 10% target",
            xlim=(-15.0, 8.0),
        )
        _plot_bler_panel(
            axes[1],
            rows_ood_2db,
            method_labels,
            x_key="snr_mid_db",
            title=f"Test_OOD (TDL-AE, N={n_ood_samples:,})",
            xlabel="SNR [dB] (Bin Midpoint)",
            ylabel=None,
            markersize=4.5,
            target_label="BLER = 10% target",
            xlim=(-15.0, 8.0),
        )
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8.3, bbox_to_anchor=(0.5, -0.06))
        fig.suptitle(
            "3GPP PBCH BLER: Test_ID (TDL-BCD) vs Test_OOD (TDL-AE) [271-RE, Polar SCL L=8]",
            fontsize=12.5,
            fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0.08, 1, 0.94])
        p1 = out_dir / "plot_bler_test_id_vs_ood.png"
        fig.savefig(p1, bbox_inches="tight")
        plt.close(fig)
        artifacts["plot_bler_test_id_vs_ood_png"] = str(p1)
    elif rows_test_2db is not None:
        fig, ax = plt.subplots(1, 1, figsize=(8.5, 5.4), dpi=200)
        _plot_bler_panel(
            ax,
            rows_test_2db,
            method_labels,
            x_key="snr_mid_db",
            title=f"3GPP PBCH BLER: {cf_upper} Test Split (N={n_test_samples}) [271-RE, Polar SCL L=8]",
            xlabel="SNR [dB] (Bin Midpoint)",
            ylabel="PBCH Conditional BLER (log scale, floor=1e-3)",
            markersize=4.5,
            target_label="BLER = 10% target",
            xlim=(-15.0, 8.0),
        )
        ax.legend(loc="lower left", fontsize=8.0, ncol=2)
        fig.tight_layout()
        p1 = out_dir / "bler_waterfall_test_split.png"
        fig.savefig(p1, bbox_inches="tight")
        plt.close(fig)
        artifacts["bler_waterfall_test_split_png"] = str(p1)

    # 2. Controlled 1-dB Waterfall Sweep panels + combined mean
    scenarios = list(dict.fromkeys(r["scenario"] for r in sweep_rows))
    n_panels = len(scenarios) + 1
    if n_panels <= 2:
        nrows, ncols = 1, n_panels
        figsize = (5.2 * n_panels, 4.8)
    elif n_panels <= 6:
        nrows, ncols = 2, 3
        figsize = (15.0, 9.0)
    else:
        nrows, ncols = 2, 4
        figsize = (18.5, 9.2)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, dpi=200, sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, sc in enumerate(scenarios):
        ax = axes_flat[idx]
        sub = [r for r in sweep_rows if r["scenario"] == sc]
        _plot_bler_panel(
            ax,
            sub,
            method_labels,
            x_key="snr_db",
            title=sc,
            xlabel="SNR [dB]",
            ylabel="PBCH Conditional BLER (log scale)" if (idx % ncols == 0) else None,
            markersize=3.8,
        )

    ax_avg = axes_flat[len(scenarios)]
    snr_vals = sorted({float(r["snr_db"]) for r in sweep_rows})
    avg_rows: List[Dict[str, Any]] = []
    for mk in method_labels:
        for s_val in snr_vals:
            vals = [
                float(r["bler_rate"])
                for r in sweep_rows
                if r["method_key"] == mk and abs(float(r["snr_db"]) - s_val) < 1e-6
            ]
            if vals:
                avg_rows.append({"method_key": mk, "snr_db": s_val, "bler_rate": float(np.mean(vals))})
    _plot_bler_panel(
        ax_avg,
        avg_rows,
        method_labels,
        x_key="snr_db",
        title="Combined Mean (All Scenarios)",
        xlabel="SNR [dB]",
        ylabel="PBCH Conditional BLER (log scale)" if (len(scenarios) % ncols == 0) else None,
        markersize=3.8,
    )

    handles, labels = axes_flat[0].get_legend_handles_labels()
    for unused_idx in range(n_panels, len(axes_flat)):
        axes_flat[unused_idx].axis("off")

    if len(axes_flat) > n_panels:
        axes_flat[n_panels].legend(handles, labels, loc="center", fontsize=9.2, frameon=True)
        tight_rect = [0, 0.02, 1, 0.94]
    else:
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.3, bbox_to_anchor=(0.5, -0.06))
        tight_rect = [0, 0.08, 1, 0.94]

    fig.suptitle(
        f"3GPP PBCH BLER Waterfall Curves (271-RE DM-RS+SSS, {cf_upper}, Polar SCL L=8, N={trials_per_pt}/pt)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=tight_rect)
    p2 = out_dir / "bler_waterfall_controlled.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    artifacts["bler_waterfall_controlled_png"] = str(p2)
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
    rows_test_2db: Optional[Sequence[Mapping[str, Any]]],
    sweep_rows: Sequence[Mapping[str, Any]],
    *,
    method_labels: Mapping[str, str],
    channel_family: str = "cdl",
    rows_id_2db: Optional[Sequence[Mapping[str, Any]]] = None,
    rows_ood_2db: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Path:
    cf_upper = "TDL" if str(channel_family).lower() == "tdl" else "CDL-C/D"
    lines: List[str] = [
        f"# 271-RE {cf_upper} PBCH BLER Waterfall Curve Evaluation Report",
        "",
        "## 1. Controlled 1-dB Waterfall Sweep (Combined Average Across Scenarios)",
    ]
    snrs = sorted({float(r["snr_db"]) for r in sweep_rows})
    lines.append("| Method | " + " | ".join(f"{s:+.0f} dB" for s in snrs) + " |")
    lines.append("| :--- | " + " | ".join("---:" for _ in snrs) + " |")
    for mk, label in method_labels.items():
        vals = []
        for s_val in snrs:
            sub = [
                float(r["bler_pct"])
                for r in sweep_rows
                if r["method_key"] == mk and abs(float(r["snr_db"]) - s_val) < 1e-6
            ]
            vals.append(f"{float(np.mean(sub)):.1f}%" if sub else "N/A")
        lines.append(f"| {label} | " + " | ".join(vals) + " |")

    key_snrs = [s for s in (-10.0, -9.0, -8.0, -7.0, -6.0, -5.0) if any(abs(float(r["snr_db"]) - s) < 1e-6 for r in sweep_rows)]
    if not key_snrs:
        key_snrs = snrs
    scenarios = list(dict.fromkeys(r["scenario"] for r in sweep_rows))
    lines.extend(["", "## 2. Per-Scenario Controlled BLER Summary at Key SNRs"])
    for sc in scenarios:
        sub_sc = [r for r in sweep_rows if r["scenario"] == sc]
        lines.extend([
            "",
            f"### {sc}",
            "| Method | " + " | ".join(f"{s:+.0f} dB" for s in key_snrs) + " |",
            "| :--- | " + " | ".join("---:" for _ in key_snrs) + " |",
        ])
        for mk, label in method_labels.items():
            vals = []
            for s_val in key_snrs:
                hit = [
                    float(r["bler_pct"])
                    for r in sub_sc
                    if r["method_key"] == mk and abs(float(r["snr_db"]) - s_val) < 1e-6
                ]
                vals.append(f"{hit[0]:.1f}%" if hit else "N/A")
            lines.append(f"| {label} | " + " | ".join(vals) + " |")

    if rows_id_2db is not None and rows_ood_2db is not None:
        _append_bin_table(lines, "## 3. Test_ID (TDL-BCD) BLER by SNR Bin", rows_id_2db, method_labels)
        _append_bin_table(lines, "## 4. Test_OOD (TDL-AE) BLER by SNR Bin", rows_ood_2db, method_labels)
    elif rows_test_2db is not None:
        _append_bin_table(lines, f"## 3. {cf_upper} Test Split BLER by SNR Bin", rows_test_2db, method_labels)

    p = out_dir / "bler_waterfall_report.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate PBCH BLER Waterfall Curves across 271-RE CDL/TDL estimators.")
    ap.add_argument("--config", type=str, default="configs/benchmark_fair_271re_cdl.json")
    ap.add_argument("--ckpt-dir", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--channel-family", type=str, choices=("auto", "cdl", "tdl"), default="auto")
    ap.add_argument("--test-split-from", type=str, default=None)
    ap.add_argument("--max-test-samples", type=int, default=None)
    ap.add_argument("--trials-per-point", type=int, default=50)
    ap.add_argument("--cal-trials", type=int, default=128)
    ap.add_argument("--sweep-seed", type=int, default=42)
    ap.add_argument("--list-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--fast-smoke", action="store_true")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    config_path = _resolve_repo_path(args.config)
    with config_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    channel_family = resolve_channel_family(args.channel_family, cfg)
    cf_upper = "TDL" if channel_family == "tdl" else "CDL"

    ckpt_dir_raw = args.ckpt_dir if args.ckpt_dir is not None else (
        cfg.get("smoke_output_dir", cfg["output_dir"]) if args.fast_smoke else cfg["output_dir"]
    )
    ckpt_dir = _resolve_repo_path(ckpt_dir_raw)

    if args.out_dir is not None:
        out_dir_raw = args.out_dir
    elif channel_family == "tdl":
        out_dir_raw = "results/bler_waterfall_271re_tdl_smoke" if args.fast_smoke else "results/bler_waterfall_271re_tdl"
    else:
        out_dir_raw = "results/bler_waterfall_271re_cdl_smoke" if args.fast_smoke else "results/bler_waterfall_271re_cdl"
    out_dir = _resolve_repo_path(out_dir_raw)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    workers = 2 if args.fast_smoke else int(args.num_workers)
    max_samples = 40 if (args.fast_smoke and args.max_test_samples is None) else args.max_test_samples
    trials_per_pt = min(10, int(args.trials_per_point)) if args.fast_smoke else int(args.trials_per_point)
    cal_trials = min(20, int(args.cal_trials)) if args.fast_smoke else int(args.cal_trials)

    t0 = time.perf_counter()
    print(f"[BLER Waterfall 271-RE {cf_upper}] device={device} | workers={workers} | ckpt_dir={ckpt_dir} | out_dir={out_dir}")
    bundle = EstimatorBundle271(device=device, cfg=cfg, ckpt_dir=ckpt_dir)
    method_labels = _build_all_method_labels(bundle.model_cfgs)

    dataset_path = _resolve_repo_path(cfg["dataset_path"])
    has_tdl_splits = "id_test_dataset_path" in cfg

    rows_test_2db: Optional[List[Dict[str, Any]]] = None
    rows_id_2db: Optional[List[Dict[str, Any]]] = None
    rows_ood_2db: Optional[List[Dict[str, Any]]] = None
    n_test_samples = 0
    n_id_samples = 0
    n_ood_samples = 0

    pool_ctx = (
        ProcessPoolExecutor(max_workers=workers, initializer=_init_decode_worker)
        if workers > 1
        else nullcontext(None)
    )
    with pool_ctx as decode_pool:
        if has_tdl_splits:
            id_test_path = _resolve_repo_path(cfg["id_test_dataset_path"])
            ood_cov_cal_path = _resolve_repo_path(cfg.get("ood_cov_cal_dataset_path", cfg["dataset_path"]))
            print("[Stage 1a] Evaluating Test_ID (TDL-BCD) BLER...")
            _, rows_id_2db, n_id_samples = eval_test_split_bler(
                bundle,
                dataset_path=id_test_path,
                cov_source_dataset_path=dataset_path,
                cov_source_split="train",
                out_dir=out_dir,
                method_labels=method_labels,
                max_samples=max_samples,
                list_size=int(args.list_size),
                num_workers=workers,
                out_prefix="test_id_bler",
                decode_pool=decode_pool,
            )
            print("[Stage 1b] Evaluating Test_OOD (TDL-AE) BLER...")
            _, rows_ood_2db, n_ood_samples = eval_test_split_bler(
                bundle,
                dataset_path=dataset_path,
                cov_source_dataset_path=ood_cov_cal_path,
                cov_source_split="train",
                out_dir=out_dir,
                method_labels=method_labels,
                max_samples=max_samples,
                list_size=int(args.list_size),
                num_workers=workers,
                out_prefix="test_ood_bler",
                decode_pool=decode_pool,
            )
            n_test_samples = n_id_samples + n_ood_samples
        else:
            cached = (
                _try_load_cached_test_split(
                    _resolve_repo_path(args.test_split_from),
                    out_dir,
                    list(method_labels.keys()),
                    out_prefix="test_split_bler",
                )
                if args.test_split_from is not None
                else None
            )
            if cached is not None:
                _, rows_test_2db, n_test_samples = cached
                print(f"[Stage 1] Reused cached Test Split BLER from {args.test_split_from} (N={n_test_samples})")
            else:
                print(f"[Stage 1] Evaluating {cf_upper} Dataset Test Split BLER...")
                _, rows_test_2db, n_test_samples = eval_test_split_bler(
                    bundle,
                    dataset_path=dataset_path,
                    cov_source_dataset_path=dataset_path,
                    cov_source_split="train",
                    out_dir=out_dir,
                    method_labels=method_labels,
                    max_samples=max_samples,
                    list_size=int(args.list_size),
                    num_workers=workers,
                    out_prefix="test_split_bler",
                    decode_pool=decode_pool,
                )

        print(f"[Stage 2] Evaluating Controlled 1-dB Waterfall Sweep ({cf_upper})...")
        sweep_rows = eval_controlled_waterfall_sweep(
            bundle,
            out_dir,
            method_labels=method_labels,
            sweep_seed=int(args.sweep_seed),
            trials_per_pt=trials_per_pt,
            cal_trials=cal_trials,
            batch_size=int(args.batch_size),
            list_size=int(args.list_size),
            num_workers=workers,
            device_str="cuda:0" if device.type == "cuda" else "cpu",
            fast_smoke=bool(args.fast_smoke),
            channel_family=channel_family,
            decode_pool=decode_pool,
        )

    artifacts = plot_bler_waterfalls(
        out_dir,
        rows_test_2db,
        sweep_rows,
        method_labels=method_labels,
        n_test_samples=n_test_samples,
        trials_per_pt=trials_per_pt,
        channel_family=channel_family,
        rows_id_2db=rows_id_2db,
        rows_ood_2db=rows_ood_2db,
        n_id_samples=n_id_samples,
        n_ood_samples=n_ood_samples,
    )
    report_path = write_bler_report(
        out_dir,
        rows_test_2db,
        sweep_rows,
        method_labels=method_labels,
        channel_family=channel_family,
        rows_id_2db=rows_id_2db,
        rows_ood_2db=rows_ood_2db,
    )
    artifacts["report_md"] = str(report_path)
    if has_tdl_splits:
        artifacts["test_id_bler_1db_csv"] = str(out_dir / "test_id_bler_1db.csv")
        artifacts["test_id_bler_2db_csv"] = str(out_dir / "test_id_bler_2db.csv")
        artifacts["test_ood_bler_1db_csv"] = str(out_dir / "test_ood_bler_1db.csv")
        artifacts["test_ood_bler_2db_csv"] = str(out_dir / "test_ood_bler_2db.csv")
    else:
        artifacts["test_split_bler_1db_csv"] = str(out_dir / "test_split_bler_1db.csv")
        artifacts["test_split_bler_2db_csv"] = str(out_dir / "test_split_bler_2db.csv")
    artifacts["controlled_bler_waterfall_csv"] = str(out_dir / "controlled_bler_waterfall.csv")

    _write_json_strict(
        out_dir / "summary.json",
        {
            "elapsed_s": time.perf_counter() - t0,
            "config": str(config_path),
            "channel_family": channel_family,
            "ckpt_dir": str(ckpt_dir),
            "out_dir": str(out_dir),
            "fast_smoke": bool(args.fast_smoke),
            "workers": workers,
            "list_size": int(args.list_size),
            "trials_per_pt": trials_per_pt,
            "n_test_samples": n_test_samples,
            "scenarios": list(dict.fromkeys(r["scenario"] for r in sweep_rows)),
            "methods": list(method_labels.keys()),
            "artifacts": artifacts,
        },
    )
    print(f"[Done] Elapsed: {time.perf_counter() - t0:.1f}s | Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
