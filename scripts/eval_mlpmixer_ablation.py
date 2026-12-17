"""CLI entrypoint for Stage 2 MLP-Mixer GELU vs. LeakyReLU(0.125) evaluation and diagnostics."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
import numpy as np  # noqa: E402
from sionna.phy.ofdm import LMMSEChannelEstimator  # noqa: E402
import torch  # noqa: E402

from src.baselines.sionna_estimators import (  # noqa: E402
    SionnaSSBEstimatorSuite,
    _prepare_noise_var,
    build_tr38901_covariance,
    estimate_noise_variance_blind,
)
from src.data.channel import ChannelConfig  # noqa: E402
from src.data.dataset import SSBCachedDataset  # noqa: E402
from src.data.nrdump import (  # noqa: E402
    NUM_WINDOWS,
    WINDOW_20MS_SAMPLES,
    build_sync_config_from_json,
    discover_nrdump_files,
    read_nrdump_iq,
    read_nrdump_json,
)
from src.eval.diagnostics import (  # noqa: E402
    SNR_REGIMES,
    collect_activation_diagnostics,
    decompose_pbch_estimation_error,
    paired_nmse_statistics,
)
from src.eval.metrics import (  # noqa: E402
    decode_pbch_with_ce,
    nmse_dmrs_576,
    nmse_full,
    summarize_bler_mdr,
)
from src.features.pilots import VALID_PILOT_MODES, build_model_inputs  # noqa: E402
import src.models.mlp_mixer  # noqa: F401, E402
from src.models.base import build_model  # noqa: E402
from src.standard.sync import oai_ssb_pre_ce_sync  # noqa: E402
from src.utils.config import get_nrdump_root, load_json_config, save_json_config  # noqa: E402
from src.utils.device import resolve_device  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.seed import set_global_seed  # noqa: E402

_SYNTHETIC_METHODS: Tuple[str, ...] = (
    "interp_linear",
    "sionna_ls",
    "sionna_lmmse_practical",
    "sionna_lmmse_oracle",
    "mlp_mixer_gelu",
    "mlp_mixer_leaky_relu_0p125",
)
_NRDUMP_METHODS: Tuple[str, ...] = (
    "sionna_ls",
    "sionna_lmmse_practical",
    "mlp_mixer_gelu",
    "mlp_mixer_leaky_relu_0p125",
)


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively convert non-finite floats to None and numpy scalars to Python primitives."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.generic):
        return _sanitize_for_json(obj.item())
    if isinstance(obj, np.ndarray):
        return _sanitize_for_json(obj.tolist())
    return obj


def _to_float(val: Any) -> float:
    if val is None:
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


class _CachedOracleLMMSE:
    """Cached fine-quantized Oracle LMMSE wrapper for fast 4,096-sample GPU evaluation.

    Caches Sionna ``LMMSEChannelEstimator`` objects across batches keyed by
    ``(v, pilot_mode, model_key, ds_log_bin, speed_bin)`` so 4,096 continuous-parameter
    samples do not rebuild 4,096 separate covariance/estimator instances per pilot mode
    (<0.003 dB mean NMSE difference vs. uncached continuous oracle).
    """

    def __init__(
        self,
        suite: SionnaSSBEstimatorSuite,
        *,
        ds_bins_per_decade: float = 8.0,
        speed_bin_mps: float = 15.0,
    ) -> None:
        self.suite = suite
        self.ds_bins_per_decade = float(ds_bins_per_decade)
        self.speed_bin_mps = float(speed_bin_mps)
        self._cache: Dict[Tuple[int, str, str, float, float], LMMSEChannelEstimator] = {}

    def estimate(
        self,
        rx_4d: torch.Tensor,
        *,
        pci: torch.Tensor,
        ssb_index: torch.Tensor,
        nv_true: torch.Tensor,
        channel_model: Sequence[str],
        delay_spread_ns: torch.Tensor,
        speed_mps: torch.Tensor,
        pilot_mode: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        suite = self.suite
        dev = rx_4d.device
        batch_size, num_rx_ant = rx_4d.shape[0], rx_4d.shape[1]
        nv_3d = _prepare_noise_var(nv_true, batch_size, num_rx_ant, dev)
        rx_derot = suite._prepare_derotated_rx(rx_4d, pci, ssb_index, pilot_mode)

        h_out = torch.empty_like(rx_4d, dtype=torch.complex64)
        e_out = torch.empty(rx_4d.shape, device=dev, dtype=torch.float32)

        v_list = (pci % 4).tolist()
        ds_list = delay_spread_ns.reshape(-1).tolist()
        sp_list = speed_mps.reshape(-1).tolist()

        groups: Dict[Tuple[int, str, str, float, float], List[int]] = {}
        for i in range(batch_size):
            m_upper = str(channel_model[i]).strip().upper()
            m_key = m_upper if m_upper.startswith("TDL-") else "EXP_PDP"
            ds_log_bin = round(math.log10(max(float(ds_list[i]), 1.0)) * self.ds_bins_per_decade) / self.ds_bins_per_decade
            sp_bin = round(max(float(sp_list[i]), 0.0) / self.speed_bin_mps) * self.speed_bin_mps
            key = (int(v_list[i]), pilot_mode, m_key, ds_log_bin, sp_bin)
            groups.setdefault(key, []).append(i)

        for key, idxs in groups.items():
            if key not in self._cache:
                v, pm, m_key, ds_log_bin, sp_bin = key
                rg = suite._get_rg(v, pm)
                cov_f, cov_t = build_tr38901_covariance(
                    channel_model=m_key,
                    delay_spread_ns=10.0 ** ds_log_bin,
                    speed_mps=sp_bin,
                    carrier_frequency_hz=suite.carrier_frequency_hz,
                    subcarrier_spacing_hz=suite.subcarrier_spacing_hz,
                    ofdm_symbol_duration_s=suite.ofdm_symbol_duration_s,
                    device=suite.device,
                )
                self._cache[key] = LMMSEChannelEstimator(
                    rg, cov_t, cov_f, order="t-f", precision="single", device=suite.device
                )
            sel = torch.tensor(idxs, device=dev, dtype=torch.int64)
            y_rg = suite._embed_to_sionna_rg(rx_derot[sel])
            h_hat, err_var = self._cache[key](y_rg, nv_3d[sel])
            h_out[sel] = h_hat[:, 0, :, 0, 0, :, :].transpose(-2, -1)
            e_out[sel] = err_var[:, 0, :, 0, 0, :, :].transpose(-2, -1).real

        return h_out, e_out


def _resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute() or p.exists():
        return p
    candidate = REPO_ROOT / p
    return candidate if candidate.exists() else p


def _write_csv(rows: Sequence[Mapping[str, Any]], csv_path: Path) -> Path:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        csv_path.write_text("", encoding="utf-8")
        return csv_path
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return csv_path


def _snr_bin(snr_db: float, width: float = 5.0) -> float:
    return float(round(float(snr_db) / width) * width)


def _snr_regime(snr_db: float) -> str:
    if snr_db <= -2.5:
        return "low_snr"
    if snr_db <= 7.5:
        return "mid_snr"
    return "high_snr"


def _delay_spread_bin(ds_ns: float) -> str:
    if ds_ns < 50.0:
        return "<50ns"
    if ds_ns < 200.0:
        return "50-200ns"
    if ds_ns < 500.0:
        return "200-500ns"
    return ">=500ns"


def _cfo_bin(cfo_hz: float) -> str:
    a = abs(float(cfo_hz))
    if a < 150.0:
        return "|cfo|<150Hz"
    if a < 350.0:
        return "150-350Hz"
    return ">=350Hz"


def _sto_bin(sto_samples: float) -> str:
    a = abs(float(sto_samples))
    if a < 1.0:
        return "|sto|<1.0"
    if a < 2.5:
        return "1.0-2.5"
    return ">=2.5"


def _finite_mean(vals: Sequence[float]) -> float:
    arr = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(sum(arr) / len(arr)) if arr else float("nan")


def _summarize_records(recs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    base = summarize_bler_mdr(recs)
    base["mean_shrinkage_rho"] = _finite_mean([r["shrinkage_rho"] for r in recs])
    base["mean_residual_energy_ratio"] = _finite_mean([r["residual_energy_ratio"] for r in recs])
    base["mean_err_real_power_frac"] = _finite_mean([r["err_real_power_frac"] for r in recs])
    base["mean_pbch_sym1_nmse_db"] = _finite_mean([r["pbch_sym1_nmse_db"] for r in recs])
    base["mean_pbch_sym2_nmse_db"] = _finite_mean([r["pbch_sym2_nmse_db"] for r in recs])
    base["mean_pbch_sym3_nmse_db"] = _finite_mean([r["pbch_sym3_nmse_db"] for r in recs])
    base["mean_pbch_edge_nmse_db"] = _finite_mean([r["pbch_edge_nmse_db"] for r in recs])
    base["mean_pbch_mid_nmse_db"] = _finite_mean([r["pbch_mid_nmse_db"] for r in recs])
    return base


def _load_checkpoint_model(ckpt_path: Path, device: torch.device) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = dict(payload["model_config"])
    model = build_model("mlp_mixer", **model_cfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


def _plot_synthetic_nmse_bler(
    summary_by_pm: Mapping[str, Mapping[str, Any]],
    fig_path: Path,
) -> Path:
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    pms = list(summary_by_pm.keys())
    fig = Figure(figsize=(12, 4.5 * len(pms)), dpi=150)
    FigureCanvasAgg(fig)

    styles = {
        "interp_linear": ("x:", "Linear Interp"),
        "sionna_ls": ("o--", "Sionna LS"),
        "sionna_lmmse_practical": ("s--", "Practical LMMSE"),
        "sionna_lmmse_oracle": ("^-", "Oracle LMMSE"),
        "mlp_mixer_gelu": ("D-", "MLP-Mixer GELU"),
        "mlp_mixer_leaky_relu_0p125": ("v-", "MLP-Mixer LeakyReLU(0.125)"),
    }

    for row_idx, pm in enumerate(pms):
        by_snr = summary_by_pm[pm]["by_snr"]
        ax1 = fig.add_subplot(len(pms), 2, 2 * row_idx + 1)
        ax2 = fig.add_subplot(len(pms), 2, 2 * row_idx + 2)

        for method in _SYNTHETIC_METHODS:
            s_map = by_snr.get(method, {})
            if not s_map:
                continue
            snrs = sorted(float(k) for k in s_map.keys())
            nmse_vals = [_to_float(s_map[str(s)].get("mean_nmse_pbch_db")) for s in snrs]
            bler_vals = [
                max(_to_float(s_map[str(s)].get("overall_bler_pct")) / 100.0, 1e-4)
                for s in snrs
            ]
            fmt, label = styles.get(method, ("o-", method))
            ax1.plot(snrs, nmse_vals, fmt, label=label, linewidth=1.6, markersize=4.5)
            ax2.semilogy(snrs, bler_vals, fmt, label=label, linewidth=1.6, markersize=4.5)

        ax1.set_title(f"[{pm}] PBCH NMSE vs SNR")
        ax1.set_xlabel("SNR (dB)")
        ax1.set_ylabel("NMSE (dB)")
        ax1.grid(True, linestyle=":", alpha=0.6)
        if ax1.get_legend_handles_labels()[0]:
            ax1.legend(fontsize=7.5)

        ax2.set_title(f"[{pm}] PBCH Overall BLER vs SNR")
        ax2.set_xlabel("SNR (dB)")
        ax2.set_ylabel("BLER")
        ax2.set_ylim(5e-5, 1.1)
        ax2.grid(True, which="both", linestyle=":", alpha=0.6)
        if ax2.get_legend_handles_labels()[0]:
            ax2.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    return fig_path


def _plot_nmse_gap_stratified(
    paired_by_pm: Mapping[str, Mapping[str, Any]],
    fig_path: Path,
) -> Path:
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    pms = list(paired_by_pm.keys())
    fig = Figure(figsize=(13, 4.4 * len(pms)), dpi=150)
    FigureCanvasAgg(fig)

    for row_idx, pm in enumerate(pms):
        stats_pm = paired_by_pm[pm]
        ax1 = fig.add_subplot(len(pms), 2, 2 * row_idx + 1)
        ax2 = fig.add_subplot(len(pms), 2, 2 * row_idx + 2)

        snr_map = stats_pm.get("by_snr_bin", {})
        snrs = sorted(float(k) for k in snr_map.keys())
        valid_snr_pts = [
            (
                s,
                _to_float(snr_map[str(s)].get("mean_diff_db")),
                _to_float(snr_map[str(s)].get("ci95_lo")),
                _to_float(snr_map[str(s)].get("ci95_hi")),
            )
            for s in snrs
        ]
        valid_snr_pts = [p for p in valid_snr_pts if math.isfinite(p[1]) and math.isfinite(p[2]) and math.isfinite(p[3])]
        if valid_snr_pts:
            xs = [p[0] for p in valid_snr_pts]
            means = [p[1] for p in valid_snr_pts]
            lo = [max(0.0, p[1] - p[2]) for p in valid_snr_pts]
            hi = [max(0.0, p[3] - p[1]) for p in valid_snr_pts]
            ax1.errorbar(xs, means, yerr=[lo, hi], fmt="o-", capsize=3, linewidth=1.6)
        ax1.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax1.set_title(f"[{pm}] Paired Diff (LeakyReLU - GELU) by SNR")
        ax1.set_xlabel("SNR Bin (dB)")
        ax1.set_ylabel("NMSE Diff (dB, <0 => LeakyReLU better)")
        ax1.grid(True, linestyle=":", alpha=0.6)

        mod_map = stats_pm.get("by_channel_model", {})
        mods = sorted(mod_map.keys())
        valid_mod_pts = [
            (
                m,
                _to_float(mod_map[m].get("mean_diff_db")),
                _to_float(mod_map[m].get("ci95_lo")),
                _to_float(mod_map[m].get("ci95_hi")),
            )
            for m in mods
        ]
        valid_mod_pts = [p for p in valid_mod_pts if math.isfinite(p[1]) and math.isfinite(p[2]) and math.isfinite(p[3])]
        if valid_mod_pts:
            x = np.arange(len(valid_mod_pts))
            labels_m = [p[0] for p in valid_mod_pts]
            means_m = [p[1] for p in valid_mod_pts]
            lo_m = [max(0.0, p[1] - p[2]) for p in valid_mod_pts]
            hi_m = [max(0.0, p[3] - p[1]) for p in valid_mod_pts]
            ax2.bar(x, means_m, yerr=[lo_m, hi_m], capsize=3, alpha=0.8)
            ax2.set_xticks(x)
            ax2.set_xticklabels(labels_m, rotation=25, ha="right", fontsize=8)
        ax2.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax2.set_title(f"[{pm}] Paired Diff by Channel Model")
        ax2.set_ylabel("NMSE Diff (dB)")
        ax2.grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    return fig_path


def _plot_training_convergence(
    ckpt_root: Path,
    pilot_modes: Sequence[str],
    fig_path: Path,
) -> Optional[Path]:
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(12, 4.4 * len(pilot_modes)), dpi=150)
    FigureCanvasAgg(fig)
    plotted = False

    for row_idx, pm in enumerate(pilot_modes):
        ax1 = fig.add_subplot(len(pilot_modes), 2, 2 * row_idx + 1)
        ax2 = fig.add_subplot(len(pilot_modes), 2, 2 * row_idx + 2)

        for tag, label, fmt in (
            ("gelu", "GELU", "-"),
            ("leaky_relu_0p125", "LeakyReLU(0.125)", "--"),
        ):
            hist_path = ckpt_root / f"{pm}_{tag}" / "history.json"
            if not hist_path.is_file():
                continue
            plotted = True
            hist = load_json_config(hist_path)["history"]
            eps = [int(h["epoch"]) for h in hist]
            val_db = [_to_float(h.get("val_nmse_pbch_db")) for h in hist]
            grad_tot = [_to_float(h.get("grad_norms", {}).get("total")) for h in hist]
            ax1.plot(eps, val_db, linestyle=fmt, label=label, linewidth=1.6)
            ax2.plot(eps, grad_tot, linestyle=fmt, label=label, linewidth=1.6)

        ax1.set_title(f"[{pm}] Validation PBCH NMSE Convergence")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Val PBCH NMSE (dB)")
        ax1.grid(True, linestyle=":", alpha=0.6)
        if ax1.get_legend_handles_labels()[0]:
            ax1.legend()

        ax2.set_title(f"[{pm}] Pre-Clip Total Gradient Norm")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("L2 Grad Norm")
        ax2.grid(True, linestyle=":", alpha=0.6)
        if ax2.get_legend_handles_labels()[0]:
            ax2.legend()

    if not plotted:
        return None
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    return fig_path


def _plot_activation_diagnostics(
    act_by_pm: Mapping[str, Mapping[str, Any]],
    fig_path: Path,
) -> Path:
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    pms = list(act_by_pm.keys())
    fig = Figure(figsize=(13, 4.4 * len(pms)), dpi=150)
    FigureCanvasAgg(fig)

    for row_idx, pm in enumerate(pms):
        ax1 = fig.add_subplot(len(pms), 2, 2 * row_idx + 1)
        ax2 = fig.add_subplot(len(pms), 2, 2 * row_idx + 2)

        gelu_d = act_by_pm[pm].get("gelu", {})
        lrelu_d = act_by_pm[pm].get("leaky_relu_0p125", {})
        layers = list(gelu_d.keys())
        if layers:
            x = np.arange(len(layers))
            g_van = [_to_float(gelu_d.get(lk, {}).get("all", {}).get("frac_vanishing_grad")) * 100.0 for lk in layers]
            l_van = [_to_float(lrelu_d.get(lk, {}).get("all", {}).get("frac_vanishing_grad")) * 100.0 for lk in layers]
            g_neg = [_to_float(gelu_d.get(lk, {}).get("all", {}).get("neg_energy_retention")) for lk in layers]
            l_neg = [_to_float(lrelu_d.get(lk, {}).get("all", {}).get("neg_energy_retention")) for lk in layers]

            w = 0.36
            ax1.bar(x - w / 2, g_van, width=w, label="GELU")
            ax1.bar(x + w / 2, l_van, width=w, label="LeakyReLU(0.125)")
            ax1.set_xticks(x)
            ax1.set_xticklabels(layers, rotation=35, ha="right", fontsize=7.5)

            ax2.bar(x - w / 2, g_neg, width=w, label="GELU")
            ax2.bar(x + w / 2, l_neg, width=w, label="LeakyReLU(0.125)")
            ax2.set_xticks(x)
            ax2.set_xticklabels(layers, rotation=35, ha="right", fontsize=7.5)

        ax1.set_title(f"[{pm}] Vanishing Derivative Fraction (|sigma'(z)| < 0.05)")
        ax1.set_ylabel("Percentage (%)")
        ax1.grid(True, linestyle=":", alpha=0.6)
        if ax1.get_legend_handles_labels()[0]:
            ax1.legend()

        ax2.set_title(f"[{pm}] Negative-Input Energy Retention")
        ax2.set_ylabel("Energy Ratio")
        ax2.grid(True, linestyle=":", alpha=0.6)
        if ax2.get_legend_handles_labels()[0]:
            ax2.legend()

    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    return fig_path


def _plot_nrdump_sweep(
    nrdump_by_pm: Mapping[str, Mapping[str, Any]],
    fig_path: Path,
) -> Path:
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    pms = list(nrdump_by_pm.keys())
    fig = Figure(figsize=(12, 4.5 * len(pms)), dpi=150)
    FigureCanvasAgg(fig)

    styles = {
        "sionna_ls": ("o--", "Sionna LS"),
        "sionna_lmmse_practical": ("s--", "Practical LMMSE"),
        "mlp_mixer_gelu": ("D-", "MLP-Mixer GELU"),
        "mlp_mixer_leaky_relu_0p125": ("v-", "MLP-Mixer LeakyReLU(0.125)"),
    }

    for row_idx, pm in enumerate(pms):
        by_snr = nrdump_by_pm[pm]["by_snr"]
        ax1 = fig.add_subplot(len(pms), 2, 2 * row_idx + 1)
        ax2 = fig.add_subplot(len(pms), 2, 2 * row_idx + 2)

        for method in _NRDUMP_METHODS:
            s_map = by_snr.get(method, {})
            if not s_map:
                continue
            num_keys = sorted([k for k in s_map.keys() if k != "raw"], key=float)
            keys = num_keys + (["raw"] if "raw" in s_map else [])
            x_idx = np.arange(len(keys))
            mdr = [_to_float(s_map[k].get("pss_sss_mdr_strict_pct")) for k in keys]
            bler = [_to_float(s_map[k].get("overall_bler_pct")) for k in keys]
            fmt, label = styles.get(method, ("o-", method))
            ax1.plot(x_idx, mdr, fmt, label=label, linewidth=1.6, markersize=4.5)
            ax2.plot(x_idx, bler, fmt, label=label, linewidth=1.6, markersize=4.5)
            ax1.set_xticks(x_idx)
            ax1.set_xticklabels(keys, rotation=30, ha="right", fontsize=8)
            ax2.set_xticks(x_idx)
            ax2.set_xticklabels(keys, rotation=30, ha="right", fontsize=8)

        ax1.set_title(f"[{pm}] NRdump PSS/SSS Strict MDR (%)")
        ax1.set_xlabel("Added AWGN SNR (dB)")
        ax1.set_ylabel("MDR (%)")
        ax1.set_ylim(-2.0, 105.0)
        ax1.grid(True, linestyle=":", alpha=0.6)
        if ax1.get_legend_handles_labels()[0]:
            ax1.legend(fontsize=7.5)

        ax2.set_title(f"[{pm}] NRdump Overall PBCH BLER (%)")
        ax2.set_xlabel("Added AWGN SNR (dB)")
        ax2.set_ylabel("Overall BLER (%)")
        ax2.set_ylim(-2.0, 105.0)
        ax2.grid(True, linestyle=":", alpha=0.6)
        if ax2.get_legend_handles_labels()[0]:
            ax2.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    return fig_path


def _evaluate_nrdump_all_modes(
    *,
    models_by_pm: Mapping[str, Mapping[str, torch.nn.Module]],
    pilot_modes: Sequence[str],
    input_repr: str,
    normalize: str,
    snr_offsets_db: Sequence[Optional[float]],
    device_str: str,
    seed: int,
    max_files: Optional[int],
) -> Dict[str, Any]:
    dev = torch.device(device_str)
    root = get_nrdump_root()
    pairs = discover_nrdump_files(root)
    if max_files is not None:
        pairs = pairs[: int(max_files)]
    if not pairs:
        raise FileNotFoundError(f"No *_40ms.dat captures found under {root}")

    sweep: List[Optional[float]] = [
        None if (v is None or (isinstance(v, float) and math.isinf(v))) else float(v)
        for v in snr_offsets_db
    ]

    records: Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]] = {
        pm: {m: {} for m in _NRDUMP_METHODS} for pm in pilot_modes
    }
    suite_cache: Dict[Tuple[float, float, int, int, float, int, int], SionnaSSBEstimatorSuite] = {}

    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))

    with torch.no_grad():
        for dat_path, json_path in pairs:
            meta = read_nrdump_json(json_path)
            sync_cfg = build_sync_config_from_json(meta, use_target_pci=False, recompensate_sss_fo=False)
            iq_40ms = read_nrdump_iq(dat_path, device=dev)
            target_pci = meta.get("sync_parameters", {}).get("target_pci")
            carrier_hz = float(meta.get("center_freq_hz", 3.5e9))
            if carrier_hz <= 0.0:
                carrier_hz = 3.5e9

            for w_idx in range(NUM_WINDOWS):
                start = w_idx * WINDOW_20MS_SAMPLES
                iq_win = iq_40ms[start : start + WINDOW_20MS_SAMPLES]
                sig_power = max(float((iq_win.real.square() + iq_win.imag.square()).mean().item()), 1e-12)

                for snr_db in sweep:
                    snr_label = "raw" if snr_db is None else f"{snr_db:g}"
                    if snr_db is None:
                        iq_in = iq_win
                    else:
                        noise_power = sig_power * (10.0 ** (-float(snr_db) / 10.0))
                        std_ri = math.sqrt(noise_power * 0.5)
                        n_re = torch.randn(iq_win.shape, device=dev, dtype=torch.float32, generator=gen) * std_ri
                        n_im = torch.randn(iq_win.shape, device=dev, dtype=torch.float32, generator=gen) * std_ri
                        iq_in = iq_win + torch.complex(n_re, n_im)

                    # Run OAI Pre-CE sync ONCE per (file, window, snr_offset)
                    sync_out = oai_ssb_pre_ce_sync(
                        iq_in,
                        cfg=sync_cfg,
                        include_pilots=True,
                        device=dev,
                    )

                    if not sync_out.cell_detected:
                        for pm in pilot_modes:
                            for method in _NRDUMP_METHODS:
                                records[pm][method].setdefault(snr_label, []).append(
                                    {
                                        "file": dat_path.name,
                                        "window": w_idx,
                                        "snr_label": snr_label,
                                        "method": method,
                                        "cell_detected": False,
                                        "target_pci": target_pci,
                                        "detected_pci": None,
                                        "pci_correct": False,
                                        "crc_ok": False,
                                        "block_error": True,
                                        "evm_pct": float("nan"),
                                    }
                                )
                        continue

                    rx_grid = sync_out.extract_ssb_grid(sync_cfg.ssb_start_subcarrier).unsqueeze(0)
                    det_pci = int(sync_out.nid_cell)
                    det_ssb = int(sync_out.ssb_index)
                    det_n_hf = int(sync_out.n_hf)
                    l_max_cfg = int(sync_cfg.Lmax)
                    pci_ok = True if target_pci is None else (det_pci == int(target_pci))

                    suite_key = (
                        carrier_hz,
                        float(sync_cfg.scs),
                        int(sync_cfg.N_FFT),
                        int(sync_cfg.nb_prefix_samples),
                        float(sync_cfg.sampling_rate),
                        l_max_cfg,
                        det_n_hf,
                    )
                    if suite_key not in suite_cache:
                        suite_cache[suite_key] = SionnaSSBEstimatorSuite(
                            fft_size=sync_cfg.N_FFT,
                            subcarrier_spacing_hz=sync_cfg.scs,
                            cyclic_prefix_length=sync_cfg.nb_prefix_samples,
                            carrier_frequency_hz=carrier_hz,
                            sampling_frequency_hz=sync_cfg.sampling_rate,
                            l_max=l_max_cfg,
                            n_hf=det_n_hf,
                            device=device_str,
                        )
                    suite = suite_cache[suite_key]

                    nv_blind = estimate_noise_variance_blind(
                        rx_grid, pci=det_pci, ssb_index=det_ssb, l_max=l_max_cfg, n_hf=det_n_hf
                    )

                    for pm in pilot_modes:
                        feat, scale = build_model_inputs(
                            rx_grid,
                            pci=det_pci,
                            ssb_index=det_ssb,
                            pilot_mode=pm,
                            input_repr=input_repr,
                            normalize=normalize,
                            l_max=sync_cfg.Lmax,
                            n_hf=sync_out.n_hf,
                        )

                        for method in _NRDUMP_METHODS:
                            if method == "sionna_ls":
                                h_est, err_var = suite.estimate_ls(
                                    rx_grid, pci=det_pci, ssb_index=det_ssb, noise_var=nv_blind, pilot_mode=pm
                                )
                            elif method == "sionna_lmmse_practical":
                                h_est, err_var = suite.estimate_lmmse_practical(
                                    rx_grid, pci=det_pci, ssb_index=det_ssb, noise_var=nv_blind, pilot_mode=pm
                                )
                            elif method == "mlp_mixer_gelu":
                                h_est = models_by_pm[pm]["gelu"].predict_complex(feat, scale=scale)
                                err_var = None
                            else:
                                h_est = models_by_pm[pm]["leaky_relu_0p125"].predict_complex(feat, scale=scale)
                                err_var = None

                            dec = decode_pbch_with_ce(
                                rx_grid,
                                h_est,
                                pci=det_pci,
                                ssb_index=det_ssb,
                                noise_var=nv_blind,
                                err_var=err_var,
                                l_max=sync_cfg.Lmax,
                                pilot_mode=pm,
                                estimator_suite=suite,
                            )
                            records[pm][method].setdefault(snr_label, []).append(
                                {
                                    "file": dat_path.name,
                                    "window": w_idx,
                                    "snr_label": snr_label,
                                    "method": method,
                                    "cell_detected": True,
                                    "target_pci": target_pci,
                                    "detected_pci": det_pci,
                                    "pci_correct": pci_ok,
                                    "crc_ok": bool(dec["crc_ok"][0].item()),
                                    "block_error": bool(dec["block_error"][0].item()),
                                    "evm_pct": float(dec["evm_percent"][0].item()),
                                }
                            )

    by_pm: Dict[str, Any] = {}
    csv_rows: List[Dict[str, Any]] = []
    for pm in pilot_modes:
        by_snr: Dict[str, Dict[str, Any]] = {}
        overall: Dict[str, Any] = {}
        for method in _NRDUMP_METHODS:
            by_snr[method] = {}
            all_recs: List[Dict[str, Any]] = []
            for snr_label, rec_list in records[pm][method].items():
                sm = summarize_bler_mdr(rec_list)
                by_snr[method][snr_label] = sm
                all_recs.extend(rec_list)
                csv_rows.append({"pilot_mode": pm, "scope": "snr_sweep", "snr_label": snr_label, "method": method, **sm})
            ov = summarize_bler_mdr(all_recs)
            overall[method] = ov
            csv_rows.append({"pilot_mode": pm, "scope": "overall", "snr_label": "all", "method": method, **ov})
        by_pm[pm] = {"overall": overall, "by_snr": by_snr}

    return {
        "nrdump_root": str(root),
        "num_files": len(pairs),
        "num_windows": len(pairs) * NUM_WINDOWS,
        "snr_offsets_db": ["raw" if v is None else float(v) for v in sweep],
        "by_pilot_mode": by_pm,
        "csv_rows": csv_rows,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Stage 2 MLP-Mixer GELU vs. LeakyReLU(0.125) and run mechanistic diagnostics."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/exp_mlpmixer_gelu_vs_leakyrelu.json",
        help="Path to experiment JSON config.",
    )
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Override checkpoint directory.")
    parser.add_argument("--test-path", type=str, default=None, help="Override test .pt path.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output report directory.")
    parser.add_argument("--eval-batch-size", type=int, default=None, help="Override evaluation batch size.")
    parser.add_argument("--max-test-samples", type=int, default=None, help="Optional cap on test samples.")
    parser.add_argument("--oracle-max-samples", type=int, default=None, help="Optional cap on Oracle LMMSE samples.")
    parser.add_argument(
        "--oracle-exact",
        action="store_true",
        help="Use uncached continuous-parameter Oracle LMMSE (slower on 4,096 samples).",
    )
    parser.add_argument("--skip-nrdump", action="store_true", help="Skip NRdump real-capture evaluation.")
    parser.add_argument("--max-nrdump-files", type=int, default=None, help="Optional cap on NRdump files.")
    parser.add_argument("--pilot-modes", type=str, default=None, help="Comma-separated pilot modes override.")
    parser.add_argument("--device", type=str, default=None, help="Compute device override.")
    parser.add_argument("--seed", type=int, default=None, help="Global RNG seed override.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logger = get_logger("nr_ics.scripts.eval_mlpmixer_ablation")

    cfg = load_json_config(_resolve_path(args.config))
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    dev_str = resolve_device(args.device if args.device is not None else cfg.get("device", "auto"))
    dev = torch.device(dev_str)
    set_global_seed(seed)

    ds_cfg = cfg["dataset"]
    feat_cfg = cfg["features"]
    train_cfg = cfg["training"]
    eval_cfg = cfg["evaluation"]

    test_path = Path(args.test_path or ds_cfg["test_path"])
    ckpt_root = Path(args.checkpoint_dir or train_cfg["checkpoint_dir"])
    out_root = Path(args.output_dir or eval_cfg["output_dir"])
    out_root.mkdir(parents=True, exist_ok=True)
    fig_dir = out_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    eval_batch_size = int(args.eval_batch_size if args.eval_batch_size is not None else eval_cfg.get("eval_batch_size", 64))
    input_repr = str(feat_cfg["input_repr"])
    normalize = str(feat_cfg["normalize"])

    if args.pilot_modes is not None:
        pilot_modes = [m.strip() for m in args.pilot_modes.split(",") if m.strip()]
    else:
        pilot_modes = list(feat_cfg["pilot_modes"])
    for pm in pilot_modes:
        if pm not in VALID_PILOT_MODES:
            raise ValueError(f"Invalid pilot_mode {pm!r}; expected one of {VALID_PILOT_MODES}.")

    ch_cfg = ChannelConfig.from_json(_resolve_path(cfg["channel_config"]))
    test_ds = SSBCachedDataset(test_path, split="test", device=dev_str)
    n_test = len(test_ds) if args.max_test_samples is None else min(len(test_ds), int(args.max_test_samples))

    suite = SionnaSSBEstimatorSuite(
        fft_size=ch_cfg.n_fft,
        subcarrier_spacing_hz=ch_cfg.subcarrier_spacing_hz,
        cyclic_prefix_length=ch_cfg.n_cp,
        carrier_frequency_hz=ch_cfg.carrier_frequency_hz,
        sampling_frequency_hz=ch_cfg.sampling_frequency_hz,
        device=dev_str,
    )
    oracle_helper = _CachedOracleLMMSE(suite)

    synthetic_by_pm: Dict[str, Any] = {}
    synthetic_csv_rows: List[Dict[str, Any]] = []
    paired_by_pm: Dict[str, Any] = {}
    act_by_pm: Dict[str, Any] = {}
    act_csv_rows: List[Dict[str, Any]] = []
    models_by_pm: Dict[str, Dict[str, torch.nn.Module]] = {}

    for pm in pilot_modes:
        gelu_model, _ = _load_checkpoint_model(ckpt_root / f"{pm}_gelu" / "best.pt", dev)
        lrelu_model, _ = _load_checkpoint_model(ckpt_root / f"{pm}_leaky_relu_0p125" / "best.pt", dev)
        models_by_pm[pm] = {"gelu": gelu_model, "leaky_relu_0p125": lrelu_model}

        records_by_method: Dict[str, List[Dict[str, Any]]] = {m: [] for m in _SYNTHETIC_METHODS}
        processed = 0

        with torch.no_grad():
            for batch in test_ds.iter_batches(eval_batch_size, shuffle=False):
                rem = n_test - processed
                if rem <= 0:
                    break
                cur_b = min(batch.batch_size, rem)
                rx_ssb = batch.rx[:cur_b, 0]
                h_true = batch.h_true[:cur_b, 0]
                pci = batch.pci[:cur_b]
                ssb_idx = batch.ssb_index[:cur_b]
                nv_true = batch.nv_true[:cur_b]
                snr_db = batch.snr_db[:cur_b]
                ds_ns = batch.delay_spread_ns[:cur_b]
                speed_mps = batch.ue_speed_mps[:cur_b]
                cfo_hz = batch.cfo_hz[:cur_b]
                sto_samp = batch.sto_samples[:cur_b]
                models = batch.channel_model[:cur_b]

                nv_blind = estimate_noise_variance_blind(rx_ssb, pci=pci, ssb_index=ssb_idx)
                feat, scale = build_model_inputs(
                    rx_ssb,
                    pci=pci,
                    ssb_index=ssb_idx,
                    pilot_mode=pm,
                    input_repr=input_repr,
                    normalize=normalize,
                )
                h_interp = torch.complex(feat[..., 0, :, :], feat[..., 1, :, :]).to(dtype=torch.complex64) * scale

                for method in _SYNTHETIC_METHODS:
                    if method == "interp_linear":
                        h_est = h_interp
                        err_var = None
                        nv_eq = nv_blind
                    elif method == "sionna_ls":
                        h_est, err_var = suite.estimate_ls(
                            rx_ssb, pci=pci, ssb_index=ssb_idx, noise_var=nv_blind, pilot_mode=pm
                        )
                        nv_eq = nv_blind
                    elif method == "sionna_lmmse_practical":
                        h_est, err_var = suite.estimate_lmmse_practical(
                            rx_ssb, pci=pci, ssb_index=ssb_idx, noise_var=nv_blind, pilot_mode=pm
                        )
                        nv_eq = nv_blind
                    elif method == "sionna_lmmse_oracle":
                        if args.oracle_max_samples is not None and processed >= int(args.oracle_max_samples):
                            continue
                        oracle_b = (
                            cur_b
                            if args.oracle_max_samples is None
                            else min(cur_b, int(args.oracle_max_samples) - processed)
                        )
                        if args.oracle_exact:
                            h_est, err_var = suite.estimate_lmmse_oracle(
                                rx_ssb[:oracle_b],
                                pci=pci[:oracle_b],
                                ssb_index=ssb_idx[:oracle_b],
                                nv_true=nv_true[:oracle_b],
                                channel_model=models[:oracle_b],
                                delay_spread_ns=ds_ns[:oracle_b],
                                speed_mps=speed_mps[:oracle_b],
                                pilot_mode=pm,
                            )
                        else:
                            h_est, err_var = oracle_helper.estimate(
                                rx_ssb[:oracle_b],
                                pci=pci[:oracle_b],
                                ssb_index=ssb_idx[:oracle_b],
                                nv_true=nv_true[:oracle_b],
                                channel_model=models[:oracle_b],
                                delay_spread_ns=ds_ns[:oracle_b],
                                speed_mps=speed_mps[:oracle_b],
                                pilot_mode=pm,
                            )
                        nv_eq = nv_true[:oracle_b]
                    elif method == "mlp_mixer_gelu":
                        h_est = gelu_model.predict_complex(feat, scale=scale)
                        err_var = None
                        nv_eq = nv_blind
                    else:
                        h_est = lrelu_model.predict_complex(feat, scale=scale)
                        err_var = None
                        nv_eq = nv_blind

                    n_m = int(h_est.shape[0])
                    _, dmrs_db = nmse_dmrs_576(h_est, h_true[:n_m])
                    _, full_db = nmse_full(h_est, h_true[:n_m])
                    decomp = decompose_pbch_estimation_error(h_est, h_true[:n_m], h_interp[:n_m], pci[:n_m])
                    dec = decode_pbch_with_ce(
                        rx_ssb[:n_m],
                        h_est,
                        pci=pci[:n_m],
                        ssb_index=ssb_idx[:n_m],
                        noise_var=nv_eq,
                        err_var=err_var,
                        pilot_mode=pm,
                        estimator_suite=suite,
                    )

                    for i in range(n_m):
                        s_val = float(snr_db[i].item())
                        ds_val = float(ds_ns[i].item())
                        cfo_val = float(cfo_hz[i].item())
                        sto_val = float(sto_samp[i].item())
                        records_by_method[method].append(
                            {
                                "pilot_mode": pm,
                                "method": method,
                                "snr_db": s_val,
                                "snr_bin": _snr_bin(s_val),
                                "snr_regime": _snr_regime(s_val),
                                "channel_model": str(models[i]),
                                "delay_spread_bin": _delay_spread_bin(ds_val),
                                "cfo_bin": _cfo_bin(cfo_val),
                                "sto_bin": _sto_bin(sto_val),
                                "cell_detected": True,
                                "pci_correct": True,
                                "crc_ok": bool(dec["crc_ok"][i].item()),
                                "block_error": bool(dec["block_error"][i].item()),
                                "evm_pct": float(dec["evm_percent"][i].item()),
                                "nmse_pbch_lin": float(decomp["nmse_pbch_lin"][i].item()),
                                "nmse_pbch_db": float(decomp["nmse_pbch_db"][i].item()),
                                "nmse_dmrs_db": float(dmrs_db[i].item()),
                                "nmse_full_db": float(full_db[i].item()),
                                "shrinkage_rho": float(decomp["shrinkage_rho"][i].item()),
                                "residual_energy_ratio": float(decomp["residual_energy_ratio"][i].item()),
                                "err_real_power_frac": float(decomp["err_real_power_frac"][i].item()),
                                "pbch_sym1_nmse_db": float(decomp["pbch_sym1_nmse_db"][i].item()),
                                "pbch_sym2_nmse_db": float(decomp["pbch_sym2_nmse_db"][i].item()),
                                "pbch_sym3_nmse_db": float(decomp["pbch_sym3_nmse_db"][i].item()),
                                "pbch_edge_nmse_db": float(decomp["pbch_edge_nmse_db"][i].item()),
                                "pbch_mid_nmse_db": float(decomp["pbch_mid_nmse_db"][i].item()),
                            }
                        )

                processed += cur_b
                if processed % max(eval_batch_size * 4, 256) == 0 or processed >= n_test:
                    logger.info("[%s] Evaluated %d/%d synthetic test samples", pm, processed, n_test)

        overall_pm: Dict[str, Any] = {}
        by_snr_pm: Dict[str, Dict[str, Any]] = {}
        by_model_pm: Dict[str, Dict[str, Any]] = {}

        for method in _SYNTHETIC_METHODS:
            recs = records_by_method[method]
            if not recs:
                continue
            ov = _summarize_records(recs)
            overall_pm[method] = ov
            synthetic_csv_rows.append({"pilot_mode": pm, "scope": "overall", "group": "all", "method": method, **ov})

            snr_groups: Dict[float, List[Dict[str, Any]]] = {}
            mod_groups: Dict[str, List[Dict[str, Any]]] = {}
            for r in recs:
                snr_groups.setdefault(float(r["snr_bin"]), []).append(r)
                mod_groups.setdefault(str(r["channel_model"]), []).append(r)

            by_snr_pm[method] = {}
            for s_bin in sorted(snr_groups.keys()):
                sm = _summarize_records(snr_groups[s_bin])
                by_snr_pm[method][str(s_bin)] = sm
                synthetic_csv_rows.append({"pilot_mode": pm, "scope": "snr_bin", "group": f"{s_bin:.0f}", "method": method, **sm})

            by_model_pm[method] = {}
            for m_name in sorted(mod_groups.keys()):
                mm = _summarize_records(mod_groups[m_name])
                by_model_pm[method][m_name] = mm
                synthetic_csv_rows.append({"pilot_mode": pm, "scope": "channel_model", "group": m_name, "method": method, **mm})

        synthetic_by_pm[pm] = {
            "num_samples": processed,
            "overall": overall_pm,
            "by_snr": by_snr_pm,
            "by_model": by_model_pm,
        }

        # Paired GELU vs LeakyReLU(0.125) statistics
        recs_g = records_by_method["mlp_mixer_gelu"]
        recs_l = records_by_method["mlp_mixer_leaky_relu_0p125"]

        def _paired_by_key(key_name: str) -> Dict[str, Dict[str, float]]:
            grp_g: Dict[str, List[float]] = {}
            grp_l: Dict[str, List[float]] = {}
            for rg, rl in zip(recs_g, recs_l):
                k_val = str(rg[key_name])
                grp_g.setdefault(k_val, []).append(float(rg["nmse_pbch_db"]))
                grp_l.setdefault(k_val, []).append(float(rl["nmse_pbch_db"]))
            return {
                k_val: paired_nmse_statistics(grp_g[k_val], grp_l[k_val], seed=seed)
                for k_val in sorted(grp_g.keys())
            }

        paired_by_pm[pm] = {
            "overall": paired_nmse_statistics(
                [r["nmse_pbch_db"] for r in recs_g],
                [r["nmse_pbch_db"] for r in recs_l],
                seed=seed,
            ),
            "by_snr_bin": _paired_by_key("snr_bin"),
            "by_snr_regime": _paired_by_key("snr_regime"),
            "by_channel_model": _paired_by_key("channel_model"),
            "by_delay_spread_bin": _paired_by_key("delay_spread_bin"),
            "by_cfo_bin": _paired_by_key("cfo_bin"),
            "by_sto_bin": _paired_by_key("sto_bin"),
            "by_pbch_symbol": {
                "sym1": paired_nmse_statistics(
                    [r["pbch_sym1_nmse_db"] for r in recs_g],
                    [r["pbch_sym1_nmse_db"] for r in recs_l],
                    seed=seed,
                ),
                "sym2": paired_nmse_statistics(
                    [r["pbch_sym2_nmse_db"] for r in recs_g],
                    [r["pbch_sym2_nmse_db"] for r in recs_l],
                    seed=seed,
                ),
                "sym3": paired_nmse_statistics(
                    [r["pbch_sym3_nmse_db"] for r in recs_g],
                    [r["pbch_sym3_nmse_db"] for r in recs_l],
                    seed=seed,
                ),
            },
        }

        # Mechanistic activation diagnostics
        rx_slice = test_ds.rx[:n_test]
        pci_slice = test_ds.pci[:n_test]
        ssb_slice = test_ds.ssb_index[:n_test]
        snr_slice = test_ds.snr_db[:n_test]

        act_g = collect_activation_diagnostics(
            gelu_model,
            rx_slice,
            pci_slice,
            ssb_slice,
            snr_slice,
            pilot_mode=pm,
            input_repr=input_repr,
            normalize=normalize,
            batch_size=eval_batch_size,
        )
        act_l = collect_activation_diagnostics(
            lrelu_model,
            rx_slice,
            pci_slice,
            ssb_slice,
            snr_slice,
            pilot_mode=pm,
            input_repr=input_repr,
            normalize=normalize,
            batch_size=eval_batch_size,
        )
        act_by_pm[pm] = {"gelu": act_g, "leaky_relu_0p125": act_l}
        for variant_tag, act_dict in (("gelu", act_g), ("leaky_relu_0p125", act_l)):
            for layer_key, scopes in act_dict.items():
                for scope in SNR_REGIMES:
                    act_csv_rows.append(
                        {
                            "pilot_mode": pm,
                            "variant": variant_tag,
                            "layer": layer_key,
                            "scope": scope,
                            **scopes[scope],
                        }
                    )

    _write_csv(synthetic_csv_rows, out_root / "synthetic_summary.csv")
    save_json_config(
        _sanitize_for_json(
            {
                "experiment_name": cfg.get("experiment_name", "mlpmixer_gelu_vs_leakyrelu"),
                "seed": seed,
                "device": dev_str,
                "by_pilot_mode": synthetic_by_pm,
            }
        ),
        out_root / "synthetic_summary.json",
    )
    save_json_config(_sanitize_for_json(paired_by_pm), out_root / "paired_diff_stats.json")
    _write_csv(act_csv_rows, out_root / "activation_diagnostics.csv")
    save_json_config(_sanitize_for_json(act_by_pm), out_root / "activation_diagnostics.json")

    _plot_synthetic_nmse_bler(synthetic_by_pm, fig_dir / "synthetic_nmse_bler_vs_snr.png")
    _plot_nmse_gap_stratified(paired_by_pm, fig_dir / "nmse_gap_stratified.png")
    _plot_training_convergence(ckpt_root, pilot_modes, fig_dir / "training_convergence_and_grads.png")
    _plot_activation_diagnostics(act_by_pm, fig_dir / "activation_mechanistic_diagnostics.png")

    if not args.skip_nrdump:
        nrdump_res = _evaluate_nrdump_all_modes(
            models_by_pm=models_by_pm,
            pilot_modes=pilot_modes,
            input_repr=input_repr,
            normalize=normalize,
            snr_offsets_db=eval_cfg.get("nrdump_snr_offsets_db", [None, 20.0, 15.0, 10.0, 5.0, 0.0, -5.0, -10.0]),
            device_str=dev_str,
            seed=seed,
            max_files=args.max_nrdump_files,
        )
        _write_csv(nrdump_res["csv_rows"], out_root / "nrdump_summary.csv")
        save_json_config(
            _sanitize_for_json({k: v for k, v in nrdump_res.items() if k != "csv_rows"}),
            out_root / "nrdump_summary.json",
        )
        _plot_nrdump_sweep(nrdump_res["by_pilot_mode"], fig_dir / "nrdump_awgn_sweep.png")

    logger.info("Evaluation complete. Reports saved under %s", out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
