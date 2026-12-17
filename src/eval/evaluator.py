"""Unified GPU evaluation & reporting engine for synthetic Sionna channels and NRdump captures."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
import numpy as np
import torch

from src.baselines.sionna_estimators import (
    SionnaSSBEstimatorSuite,
    estimate_noise_variance_blind,
)
from src.data.channel import ChannelConfig
from src.data.dataset import SionnaStreamingDataset
from src.data.nrdump import (
    NUM_WINDOWS,
    WINDOW_20MS_SAMPLES,
    build_sync_config_from_json,
    discover_nrdump_files,
    read_nrdump_iq,
    read_nrdump_json,
)
from src.eval.metrics import (
    decode_pbch_with_ce,
    nmse_dmrs_576,
    nmse_full,
    nmse_pbch,
    summarize_bler_mdr,
)
from src.features.pilots import VALID_PILOT_MODES
from src.standard.bch import bch_payload_generate, generate_ssb_tx_grid_batch
from src.standard.sync import oai_ssb_pre_ce_sync
from src.utils.config import get_nrdump_root, load_json_config, save_json_config
from src.utils.device import resolve_device
from src.utils.logging import get_logger
from src.utils.seed import DEFAULT_SEED, set_global_seed

_SYNTHETIC_METHODS = ("ls", "lmmse_practical", "lmmse_oracle")
_NRDUMP_METHODS = ("ls", "lmmse_practical")


def _load_channel_config(
    config_or_path: Union[str, Path, Mapping[str, Any], ChannelConfig],
    device: Optional[str] = None,
    seed: Optional[int] = None,
) -> ChannelConfig:
    if isinstance(config_or_path, ChannelConfig):
        cfg_dict = config_or_path.to_dict()
    elif isinstance(config_or_path, (str, Path)):
        raw = load_json_config(config_or_path)
        cfg_dict = ChannelConfig.from_dict(raw).to_dict()
    elif isinstance(config_or_path, Mapping):
        cfg_dict = ChannelConfig.from_dict(config_or_path).to_dict()
    else:
        raise TypeError(f"Unsupported config_or_path type: {type(config_or_path).__name__}")

    if device is not None:
        cfg_dict["device"] = device
    if seed is not None:
        cfg_dict["seed"] = int(seed)
    return ChannelConfig.from_dict(cfg_dict)


def _make_3gpp_ssb_tx_grid_fn(
    l_max: int = 8,
    n_hf: int = 0,
    seed: int = DEFAULT_SEED,
):
    """Create a GPU ``tx_grid_fn`` generating real 3GPP BCH/PBCH + PSS/SSS/DM-RS SSB grids."""
    state = {"step": 0}

    def _tx_grid_fn(
        batch_size: int,
        num_bursts: int,
        pci: torch.Tensor,
        ssb_index: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed) + state["step"] * 7919)
        state["step"] += 1

        mib = torch.randint(0, 2, (batch_size, 24), device=device, dtype=torch.int64, generator=gen)
        sfn = torch.randint(0, 1024, (batch_size,), device=device, dtype=torch.int64, generator=gen)
        payload = bch_payload_generate(
            mib_bits=mib,
            sfn=sfn,
            n_hf=n_hf,
            ssb_index=ssb_index,
            l_max=l_max,
        )

        grids = torch.empty((batch_size, 240, 4), device=device, dtype=torch.complex64)
        unique_pcis = torch.unique(pci).tolist()
        for pci_val in unique_pcis:
            sel = torch.nonzero(pci == int(pci_val), as_tuple=True)[0]
            grids[sel] = generate_ssb_tx_grid_batch(
                payload_bits=payload[sel],
                pci=int(pci_val),
                ssb_index=ssb_index[sel],
                l_max=l_max,
                n_hf=n_hf,
                device=device,
            )
        return grids.unsqueeze(1).expand(batch_size, num_bursts, 240, 4).contiguous()

    return _tx_grid_fn


def _snr_bin_value(snr_db: float, bin_width_db: float = 5.0) -> float:
    return float(round(float(snr_db) / bin_width_db) * bin_width_db)


def _write_summary_csv(rows: Sequence[Mapping[str, Any]], csv_path: Path) -> Path:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        csv_path.write_text("", encoding="utf-8")
        return csv_path
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return csv_path


def _plot_synthetic_waterfall(
    by_snr: Mapping[str, Mapping[float, Mapping[str, Any]]],
    fig_path: Path,
    title: str,
) -> Path:
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(11, 4.8), dpi=150)
    FigureCanvasAgg(fig)
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)

    styles = {
        "ls": ("o--", "LS"),
        "lmmse_practical": ("s-", "Practical LMMSE"),
        "lmmse_oracle": ("^-", "Oracle LMMSE"),
    }

    for method, snr_map in by_snr.items():
        if not snr_map:
            continue
        snrs = sorted(snr_map.keys())
        nmse_vals = [float(snr_map[s]["mean_nmse_pbch_db"]) for s in snrs]
        bler_vals = [max(float(snr_map[s]["overall_bler_pct"]) / 100.0, 1e-4) for s in snrs]
        fmt, label = styles.get(method, ("o-", method))
        ax1.plot(snrs, nmse_vals, fmt, label=label, linewidth=1.8, markersize=5)
        ax2.semilogy(snrs, bler_vals, fmt, label=label, linewidth=1.8, markersize=5)

    ax1.set_title("PBCH NMSE vs SNR")
    ax1.set_xlabel("SNR (dB)")
    ax1.set_ylabel("NMSE (dB)")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()

    ax2.set_title("PBCH Overall BLER vs SNR")
    ax2.set_xlabel("SNR (dB)")
    ax2.set_ylabel("BLER")
    ax2.set_ylim(1e-3, 1.1)
    ax2.grid(True, which="both", linestyle=":", alpha=0.6)
    ax2.legend()

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    return fig_path


def _plot_nrdump_waterfall(
    by_snr: Mapping[str, Mapping[str, Mapping[str, Any]]],
    fig_path: Path,
    title: str,
) -> Path:
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(11, 4.8), dpi=150)
    FigureCanvasAgg(fig)
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)

    styles = {
        "ls": ("o--", "LS"),
        "lmmse_practical": ("s-", "Practical LMMSE"),
    }

    for method, snr_map in by_snr.items():
        numeric_keys = [k for k in snr_map.keys() if k != "raw"]
        numeric_keys.sort(key=lambda x: float(x))
        ordered_keys = (["raw"] if "raw" in snr_map else []) + numeric_keys
        if not ordered_keys:
            continue
        x_idx = np.arange(len(ordered_keys))
        mdr_vals = [float(snr_map[k]["pss_sss_mdr_strict_pct"]) for k in ordered_keys]
        bler_vals = [float(snr_map[k]["overall_bler_pct"]) for k in ordered_keys]
        fmt, label = styles.get(method, ("o-", method))
        ax1.plot(x_idx, mdr_vals, fmt, label=label, linewidth=1.8, markersize=5)
        ax2.plot(x_idx, bler_vals, fmt, label=label, linewidth=1.8, markersize=5)
        ax1.set_xticks(x_idx)
        ax1.set_xticklabels(ordered_keys, rotation=30, ha="right", fontsize=8)
        ax2.set_xticks(x_idx)
        ax2.set_xticklabels(ordered_keys, rotation=30, ha="right", fontsize=8)

    ax1.set_title("PSS/SSS Strict MDR (%)")
    ax1.set_xlabel("Added AWGN SNR (dB)")
    ax1.set_ylabel("MDR (%)")
    ax1.set_ylim(-2.0, 105.0)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()

    ax2.set_title("Overall PBCH BLER (%)")
    ax2.set_xlabel("Added AWGN SNR (dB)")
    ax2.set_ylabel("Overall BLER (%)")
    ax2.set_ylim(-2.0, 105.0)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend()

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    return fig_path


def evaluate_synthetic_baselines(
    config_or_path: Union[str, Path, Mapping[str, Any], ChannelConfig],
    *,
    num_realizations: int = 128,
    batch_size: int = 32,
    pilot_mode: str = "dmrs_only",
    split: str = "test",
    output_dir: Union[str, Path] = "reports",
    device: Optional[str] = None,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Evaluate Sionna LS, Practical LMMSE, and Oracle LMMSE on GPU synthetic 3GPP SSB channels."""
    if pilot_mode not in VALID_PILOT_MODES:
        raise ValueError(f"pilot_mode must be one of {VALID_PILOT_MODES}, got {pilot_mode!r}.")
    if num_realizations < 1 or batch_size < 1:
        raise ValueError("num_realizations and batch_size must be >= 1.")

    logger = get_logger("nr_ics.eval.synthetic")
    set_global_seed(int(seed))
    cfg = _load_channel_config(config_or_path, device=device, seed=seed)
    dev_str = resolve_device(cfg.device)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    num_batches = math.ceil(num_realizations / batch_size)
    dataset = SionnaStreamingDataset(
        cfg,
        split=split,
        batch_size=batch_size,
        num_batches=num_batches,
        seed=int(seed),
        tx_grid_fn=_make_3gpp_ssb_tx_grid_fn(l_max=8, n_hf=0, seed=int(seed)),
    )
    suite = SionnaSSBEstimatorSuite(
        fft_size=cfg.n_fft,
        subcarrier_spacing_hz=cfg.subcarrier_spacing_hz,
        cyclic_prefix_length=cfg.n_cp,
        carrier_frequency_hz=cfg.carrier_frequency_hz,
        sampling_frequency_hz=cfg.sampling_frequency_hz,
        device=dev_str,
    )

    records_by_method: Dict[str, List[Dict[str, Any]]] = {m: [] for m in _SYNTHETIC_METHODS}
    processed = 0

    with torch.no_grad():
        for batch in dataset:
            remaining = num_realizations - processed
            if remaining <= 0:
                break
            cur_b = min(batch.batch_size, remaining)
            rx_ssb = batch.rx[:cur_b, 0]  # [B, RxAnt, 240, 4]
            h_true = batch.h_true[:cur_b, 0]  # [B, RxAnt, 240, 4]
            pci = batch.pci[:cur_b]
            ssb_idx = batch.ssb_index[:cur_b]
            nv_true = batch.nv_true[:cur_b]
            snr_db = batch.snr_db[:cur_b]
            ds_ns = batch.delay_spread_ns[:cur_b]
            speed_mps = batch.ue_speed_mps[:cur_b]
            models = batch.channel_model[:cur_b]

            nv_blind = estimate_noise_variance_blind(rx_ssb, pci=pci, ssb_index=ssb_idx)

            for method in _SYNTHETIC_METHODS:
                if method == "ls":
                    h_est, err_var = suite.estimate_ls(
                        rx_ssb, pci=pci, ssb_index=ssb_idx, noise_var=nv_blind, pilot_mode=pilot_mode
                    )
                    nv_for_eq = nv_blind
                elif method == "lmmse_practical":
                    h_est, err_var = suite.estimate_lmmse_practical(
                        rx_ssb, pci=pci, ssb_index=ssb_idx, noise_var=nv_blind, pilot_mode=pilot_mode
                    )
                    nv_for_eq = nv_blind
                else:
                    h_est, err_var = suite.estimate_lmmse_oracle(
                        rx_ssb,
                        pci=pci,
                        ssb_index=ssb_idx,
                        nv_true=nv_true,
                        channel_model=models,
                        delay_spread_ns=ds_ns,
                        speed_mps=speed_mps,
                        pilot_mode=pilot_mode,
                    )
                    nv_for_eq = nv_true

                _, pbch_db = nmse_pbch(h_est, h_true, pci=pci)
                _, dmrs_db = nmse_dmrs_576(h_est, h_true)
                _, full_db = nmse_full(h_est, h_true)
                dec = decode_pbch_with_ce(
                    rx_ssb,
                    h_est,
                    pci=pci,
                    ssb_index=ssb_idx,
                    noise_var=nv_for_eq,
                    err_var=err_var,
                    pilot_mode=pilot_mode,
                    estimator_suite=suite,
                )

                for i in range(cur_b):
                    records_by_method[method].append(
                        {
                            "method": method,
                            "snr_db": float(snr_db[i].item()),
                            "snr_bin": _snr_bin_value(float(snr_db[i].item())),
                            "channel_model": str(models[i]),
                            "cell_detected": True,
                            "pci_correct": True,
                            "crc_ok": bool(dec["crc_ok"][i].item()),
                            "block_error": bool(dec["block_error"][i].item()),
                            "nmse_pbch_db": float(pbch_db[i].item()),
                            "nmse_dmrs_db": float(dmrs_db[i].item()),
                            "nmse_full_db": float(full_db[i].item()),
                            "evm_pct": float(dec["evm_percent"][i].item()),
                        }
                    )

            processed += cur_b

    overall: Dict[str, Dict[str, Any]] = {}
    by_snr: Dict[str, Dict[float, Dict[str, Any]]] = {}
    by_model: Dict[str, Dict[str, Dict[str, Any]]] = {}
    csv_rows: List[Dict[str, Any]] = []

    for method in _SYNTHETIC_METHODS:
        recs = records_by_method[method]
        ov = summarize_bler_mdr(recs)
        overall[method] = ov
        csv_rows.append({"scope": "overall", "group": "all", "method": method, **ov})

        snr_groups: Dict[float, List[Dict[str, Any]]] = {}
        model_groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in recs:
            snr_groups.setdefault(float(r["snr_bin"]), []).append(r)
            model_groups.setdefault(str(r["channel_model"]), []).append(r)

        by_snr[method] = {}
        for s_bin in sorted(snr_groups.keys()):
            sm = summarize_bler_mdr(snr_groups[s_bin])
            by_snr[method][s_bin] = sm
            csv_rows.append({"scope": "snr_bin", "group": f"{s_bin:.0f}", "method": method, **sm})

        by_model[method] = {}
        for m_name in sorted(model_groups.keys()):
            mm = summarize_bler_mdr(model_groups[m_name])
            by_model[method][m_name] = mm
            csv_rows.append({"scope": "channel_model", "group": m_name, "method": method, **mm})

    csv_path = _write_summary_csv(csv_rows, out_root / "synthetic_baselines_summary.csv")
    fig_path = _plot_synthetic_waterfall(
        by_snr,
        out_root / "figures" / "synthetic_baselines_waterfall.png",
        title=(
            f"Synthetic 3GPP SSB Baselines ({cfg.domain.upper()}, "
            f"{cfg.carrier_frequency_hz / 1e9:.1f} GHz, 1T{cfg.num_rx_ant}R, {pilot_mode})"
        ),
    )
    summary_payload = {
        "task": "synthetic_baselines",
        "num_realizations": int(processed),
        "split": split,
        "pilot_mode": pilot_mode,
        "device": dev_str,
        "seed": int(seed),
        "channel_config": cfg.to_dict(),
        "overall": overall,
        "by_snr": {m: {str(k): v for k, v in s_map.items()} for m, s_map in by_snr.items()},
        "by_model": by_model,
        "artifacts": {
            "csv": str(csv_path),
            "figure": str(fig_path),
        },
    }
    json_path = save_json_config(summary_payload, out_root / "synthetic_baselines_summary.json")
    summary_payload["artifacts"]["json"] = str(json_path)

    logger.info(
        "Evaluated %d synthetic realizations (%s, 1T%dR, %s). Saved %s, %s, %s",
        processed,
        cfg.domain,
        cfg.num_rx_ant,
        pilot_mode,
        csv_path,
        json_path,
        fig_path,
    )
    return summary_payload


def evaluate_nrdump_baselines(
    nrdump_root: Optional[Union[str, Path]] = None,
    *,
    pilot_mode: str = "dmrs_only",
    snr_offsets_db: Optional[Sequence[Optional[float]]] = None,
    output_dir: Union[str, Path] = "reports",
    device: str = "auto",
    seed: int = DEFAULT_SEED,
    max_files: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate raw and AWGN-loaded NRdump captures using GPU OAI sync + Sionna LS/Practical LMMSE."""
    if pilot_mode not in VALID_PILOT_MODES:
        raise ValueError(f"pilot_mode must be one of {VALID_PILOT_MODES}, got {pilot_mode!r}.")

    logger = get_logger("nr_ics.eval.nrdump")
    set_global_seed(int(seed))
    dev_str = resolve_device(device)
    dev = torch.device(dev_str)
    root = get_nrdump_root(nrdump_root)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    pairs = discover_nrdump_files(root)
    if max_files is not None:
        pairs = pairs[: int(max_files)]
    if not pairs:
        raise FileNotFoundError(f"No *_40ms.dat captures found under {root}")

    if snr_offsets_db is None:
        sweep: List[Optional[float]] = [None, 20.0, 15.0, 10.0, 5.0, 0.0, -5.0, -10.0]
    else:
        sweep = [None if (v is None or (isinstance(v, float) and math.isinf(v))) else float(v) for v in snr_offsets_db]

    suite_cache: Dict[Tuple[float, float, int, int, float], SionnaSSBEstimatorSuite] = {}
    records: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        m: {} for m in _NRDUMP_METHODS
    }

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

            suite_key = (
                carrier_hz,
                float(sync_cfg.scs),
                int(sync_cfg.N_FFT),
                int(sync_cfg.nb_prefix_samples),
                float(sync_cfg.sampling_rate),
            )
            if suite_key not in suite_cache:
                suite_cache[suite_key] = SionnaSSBEstimatorSuite(
                    fft_size=sync_cfg.N_FFT,
                    subcarrier_spacing_hz=sync_cfg.scs,
                    cyclic_prefix_length=sync_cfg.nb_prefix_samples,
                    carrier_frequency_hz=carrier_hz,
                    sampling_frequency_hz=sync_cfg.sampling_rate,
                    device=dev_str,
                )
            suite = suite_cache[suite_key]

            for w_idx in range(NUM_WINDOWS):
                start = w_idx * WINDOW_20MS_SAMPLES
                end = start + WINDOW_20MS_SAMPLES
                iq_win = iq_40ms[start:end]
                sig_power = float((iq_win.real.square() + iq_win.imag.square()).mean().item())
                sig_power = max(sig_power, 1e-12)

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

                    sync_out = oai_ssb_pre_ce_sync(
                        iq_in,
                        cfg=sync_cfg,
                        include_pilots=True,
                        device=dev,
                    )

                    if not sync_out.cell_detected:
                        for method in _NRDUMP_METHODS:
                            records[method].setdefault(snr_label, []).append(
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

                    rx_grid = sync_out.extract_ssb_grid(sync_cfg.ssb_start_subcarrier).unsqueeze(0)  # [1, 1, 240, 4]
                    det_pci = int(sync_out.nid_cell)
                    det_ssb = int(sync_out.ssb_index)
                    pci_ok = True if target_pci is None else (det_pci == int(target_pci))
                    nv_blind = estimate_noise_variance_blind(
                        rx_grid, pci=det_pci, ssb_index=det_ssb, l_max=sync_cfg.Lmax, n_hf=sync_out.n_hf
                    )

                    for method in _NRDUMP_METHODS:
                        if method == "ls":
                            h_est, err_var = suite.estimate_ls(
                                rx_grid,
                                pci=det_pci,
                                ssb_index=det_ssb,
                                noise_var=nv_blind,
                                pilot_mode=pilot_mode,
                            )
                        else:
                            h_est, err_var = suite.estimate_lmmse_practical(
                                rx_grid,
                                pci=det_pci,
                                ssb_index=det_ssb,
                                noise_var=nv_blind,
                                pilot_mode=pilot_mode,
                            )

                        dec = decode_pbch_with_ce(
                            rx_grid,
                            h_est,
                            pci=det_pci,
                            ssb_index=det_ssb,
                            noise_var=nv_blind,
                            err_var=err_var,
                            l_max=sync_cfg.Lmax,
                            pilot_mode=pilot_mode,
                            estimator_suite=suite,
                        )
                        records[method].setdefault(snr_label, []).append(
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

    by_snr: Dict[str, Dict[str, Dict[str, Any]]] = {}
    overall: Dict[str, Dict[str, Any]] = {}
    csv_rows: List[Dict[str, Any]] = []

    for method in _NRDUMP_METHODS:
        by_snr[method] = {}
        all_recs: List[Dict[str, Any]] = []
        for snr_label, rec_list in records[method].items():
            sm = summarize_bler_mdr(rec_list)
            by_snr[method][snr_label] = sm
            all_recs.extend(rec_list)
            csv_rows.append({"scope": "snr_sweep", "snr_label": snr_label, "method": method, **sm})
        ov = summarize_bler_mdr(all_recs)
        overall[method] = ov
        csv_rows.append({"scope": "overall", "snr_label": "all", "method": method, **ov})

    csv_path = _write_summary_csv(csv_rows, out_root / "nrdump_baselines_summary.csv")
    fig_path = _plot_nrdump_waterfall(
        by_snr,
        out_root / "figures" / "nrdump_baselines_waterfall.png",
        title=f"NRdump Real-Capture & AWGN Sweep ({len(pairs)} captures, {pilot_mode})",
    )
    summary_payload = {
        "task": "nrdump_baselines",
        "nrdump_root": str(root),
        "num_files": len(pairs),
        "num_windows": len(pairs) * NUM_WINDOWS,
        "pilot_mode": pilot_mode,
        "snr_offsets_db": ["raw" if v is None else float(v) for v in sweep],
        "device": dev_str,
        "seed": int(seed),
        "overall": overall,
        "by_snr": by_snr,
        "artifacts": {
            "csv": str(csv_path),
            "figure": str(fig_path),
        },
    }
    json_path = save_json_config(summary_payload, out_root / "nrdump_baselines_summary.json")
    summary_payload["artifacts"]["json"] = str(json_path)

    logger.info(
        "Evaluated %d NRdump captures (%d windows, %s). Saved %s, %s, %s",
        len(pairs),
        len(pairs) * NUM_WINDOWS,
        pilot_mode,
        csv_path,
        json_path,
        fig_path,
    )
    return summary_payload


__all__ = [
    "evaluate_nrdump_baselines",
    "evaluate_synthetic_baselines",
]
