"""Pure PyTorch GPU-native evaluation metrics and PBCH decode helpers for 5G NR SSB."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import torch

from src.baselines.sionna_estimators import SionnaSSBEstimatorSuite
from src.features.pilots import _normalize_batch_meta
from src.standard.bch import pbch_decode_batch
from src.standard.sequences import (
    NUM_PBCH_DATA_RES,
    NUM_SSB_SUBCARRIERS,
    NUM_SSB_SYMBOLS,
    ssb_re_masks,
)
from src.utils.device import resolve_device

_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _normalize_4d_grid(tensor: torch.Tensor, name: str = "tensor") -> Tuple[torch.Tensor, int]:
    """Normalize ``[240, 4]``, ``[B, 240, 4]``, or ``[B, RxAnt, 240, 4]`` to ``[B, RxAnt, 240, 4]``."""
    if tensor.shape[-2:] != (NUM_SSB_SUBCARRIERS, NUM_SSB_SYMBOLS):
        raise ValueError(
            f"{name} must have trailing shape ({NUM_SSB_SUBCARRIERS}, {NUM_SSB_SYMBOLS}), "
            f"got {tuple(tensor.shape)}."
        )
    orig_ndim = tensor.ndim
    if orig_ndim == 2:
        return tensor.unsqueeze(0).unsqueeze(0), orig_ndim
    if orig_ndim == 3:
        return tensor.unsqueeze(1), orig_ndim
    if orig_ndim == 4:
        return tensor, orig_ndim
    raise ValueError(f"Expected 2D..4D {name} tensor, got {orig_ndim}D shape {tuple(tensor.shape)}.")


def _compute_nmse_over_flattened(
    h_est_flat: torch.Tensor,
    h_true_flat: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-sample linear and dB NMSE over ``[B, RxAnt, N_RE]``."""
    err = h_est_flat - h_true_flat
    num = (err.real.square() + err.imag.square()).sum(dim=(-2, -1)).to(dtype=torch.float32)
    den = (
        (h_true_flat.real.square() + h_true_flat.imag.square())
        .sum(dim=(-2, -1))
        .to(dtype=torch.float32)
        .clamp(min=1e-12)
    )
    nmse_lin = num / den
    nmse_db = 10.0 * torch.log10(nmse_lin.clamp(min=1e-12))
    return nmse_lin, nmse_db


def nmse_pbch(
    h_est: torch.Tensor,
    h_true: torch.Tensor,
    pci: Union[int, Sequence[int], torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute linear and dB NMSE over the 432 PBCH data REs across all Rx antennas."""
    he_4d, orig_ndim = _normalize_4d_grid(h_est, "h_est")
    ht_4d, _ = _normalize_4d_grid(h_true, "h_true")
    if he_4d.shape != ht_4d.shape:
        raise ValueError(f"Shape mismatch: h_est {tuple(he_4d.shape)} vs h_true {tuple(ht_4d.shape)}.")

    dev = he_4d.device
    ht_4d = ht_4d.to(device=dev)
    batch_size = he_4d.shape[0]
    pci_t = _normalize_batch_meta(pci, batch_size, dev, "pci")

    nmse_lin = torch.empty((batch_size,), device=dev, dtype=torch.float32)
    nmse_db = torch.empty((batch_size,), device=dev, dtype=torch.float32)

    v_all = pci_t % 4
    for v in (0, 1, 2, 3):
        sel = torch.nonzero(v_all == v, as_tuple=True)[0]
        if sel.numel() == 0:
            continue
        mask = ssb_re_masks(pci=v, device=dev)["pbch"]  # [240, 4], 432 True
        lin_v, db_v = _compute_nmse_over_flattened(he_4d[sel][:, :, mask], ht_4d[sel][:, :, mask])
        nmse_lin[sel] = lin_v
        nmse_db[sel] = db_v

    if orig_ndim == 2:
        return nmse_lin[0], nmse_db[0]
    return nmse_lin, nmse_db


def nmse_dmrs_576(
    h_est: torch.Tensor,
    h_true: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute linear and dB NMSE over the 576 PBCH + PBCH DM-RS REs across all Rx antennas."""
    he_4d, orig_ndim = _normalize_4d_grid(h_est, "h_est")
    ht_4d, _ = _normalize_4d_grid(h_true, "h_true")
    if he_4d.shape != ht_4d.shape:
        raise ValueError(f"Shape mismatch: h_est {tuple(he_4d.shape)} vs h_true {tuple(ht_4d.shape)}.")

    dev = he_4d.device
    ht_4d = ht_4d.to(device=dev)
    masks = ssb_re_masks(pci=0, device=dev)
    mask_576 = masks["pbch"] | masks["dmrs"]

    lin, db = _compute_nmse_over_flattened(he_4d[:, :, mask_576], ht_4d[:, :, mask_576])
    if orig_ndim == 2:
        return lin[0], db[0]
    return lin, db


def nmse_full(
    h_est: torch.Tensor,
    h_true: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute linear and dB NMSE over all 960 SSB REs across all Rx antennas."""
    he_4d, orig_ndim = _normalize_4d_grid(h_est, "h_est")
    ht_4d, _ = _normalize_4d_grid(h_true, "h_true")
    if he_4d.shape != ht_4d.shape:
        raise ValueError(f"Shape mismatch: h_est {tuple(he_4d.shape)} vs h_true {tuple(ht_4d.shape)}.")

    dev = he_4d.device
    ht_4d = ht_4d.to(device=dev)
    b, rx_ant, _, _ = he_4d.shape
    lin, db = _compute_nmse_over_flattened(
        he_4d.reshape(b, rx_ant, -1),
        ht_4d.reshape(b, rx_ant, -1),
    )
    if orig_ndim == 2:
        return lin[0], db[0]
    return lin, db


def pbch_evm_percent(eq_symbols: torch.Tensor) -> torch.Tensor:
    """Compute QPSK EVM (%) against hard-sliced ``(±1 ± j) / sqrt(2)`` constellation."""
    if eq_symbols.ndim not in (1, 2) or eq_symbols.shape[-1] != NUM_PBCH_DATA_RES:
        raise ValueError(
            f"eq_symbols must have shape [{NUM_PBCH_DATA_RES}] or [B, {NUM_PBCH_DATA_RES}], "
            f"got {tuple(eq_symbols.shape)}."
        )
    single = eq_symbols.ndim == 1
    syms = eq_symbols.unsqueeze(0) if single else eq_symbols

    ref_re = torch.where(syms.real >= 0.0, 1.0, -1.0) * _INV_SQRT2
    ref_im = torch.where(syms.imag >= 0.0, 1.0, -1.0) * _INV_SQRT2
    ref = torch.complex(ref_re, ref_im).to(dtype=syms.dtype)

    err = syms - ref
    err_pow = (err.real.square() + err.imag.square()).mean(dim=-1).to(dtype=torch.float32)
    ref_pow = (ref.real.square() + ref.imag.square()).mean(dim=-1).to(dtype=torch.float32).clamp(min=1e-12)
    evm_pct = 100.0 * torch.sqrt(err_pow / ref_pow)
    return evm_pct[0] if single else evm_pct


@lru_cache(maxsize=8)
def _get_cached_equalizer_suite(device: str) -> SionnaSSBEstimatorSuite:
    return SionnaSSBEstimatorSuite(device=device)


def decode_pbch_with_ce(
    rx_grid: torch.Tensor,
    h_est: torch.Tensor,
    pci: Union[int, Sequence[int], torch.Tensor],
    ssb_index: Union[int, Sequence[int], torch.Tensor],
    noise_var: Union[float, torch.Tensor],
    err_var: Optional[torch.Tensor] = None,
    l_max: int = 8,
    list_size: int = 8,
    *,
    pilot_mode: str = "dmrs_only",
    estimator_suite: Optional[SionnaSSBEstimatorSuite] = None,
) -> Dict[str, torch.Tensor]:
    """Equalize 432 PBCH REs via Sionna SIMO LMMSEEqualizer and decode via GPU Polar SCL."""
    rx_4d, _ = _normalize_4d_grid(rx_grid, "rx_grid")
    h_4d, _ = _normalize_4d_grid(h_est, "h_est")
    if rx_4d.shape != h_4d.shape:
        raise ValueError(f"rx_grid {tuple(rx_4d.shape)} and h_est {tuple(h_4d.shape)} shape mismatch.")

    dev = rx_4d.device
    h_4d = h_4d.to(device=dev, dtype=torch.complex64)
    rx_4d = rx_4d.to(dtype=torch.complex64)

    if err_var is None:
        e_4d = torch.zeros(h_4d.shape, device=dev, dtype=torch.float32)
    else:
        e_4d, _ = _normalize_4d_grid(err_var, "err_var")
        e_4d = e_4d.to(device=dev, dtype=torch.float32)

    batch_size = rx_4d.shape[0]
    pci_t = _normalize_batch_meta(pci, batch_size, dev, "pci")
    ssb_t = _normalize_batch_meta(ssb_index, batch_size, dev, "ssb_index")

    suite = estimator_suite if estimator_suite is not None else _get_cached_equalizer_suite(resolve_device(dev))
    eq_syms, no_eff = suite.equalize_pbch(
        rx_4d,
        h_4d,
        e_4d,
        pci_t,
        noise_var=noise_var,
        pilot_mode=pilot_mode,
    )
    evm_pct = pbch_evm_percent(eq_syms)

    payload_out = torch.empty((batch_size, 32), device=dev, dtype=torch.int64)
    crc_out = torch.empty((batch_size,), device=dev, dtype=torch.bool)

    unique_pcis = torch.unique(pci_t).tolist()
    for pci_val in unique_pcis:
        sel = torch.nonzero(pci_t == int(pci_val), as_tuple=True)[0]
        p_hat, c_ok = pbch_decode_batch(
            eq_syms[sel],
            pci=int(pci_val),
            ssb_index=ssb_t[sel],
            l_max=int(l_max),
            noise_var=no_eff[sel],
            list_size=int(list_size),
            device=dev,
        )
        payload_out[sel] = p_hat
        crc_out[sel] = c_ok

    sfn_lsb = (
        (payload_out[:, 24] << 3)
        | (payload_out[:, 25] << 2)
        | (payload_out[:, 26] << 1)
        | payload_out[:, 27]
    )
    return {
        "crc_ok": crc_out,
        "block_error": ~crc_out,
        "evm_percent": evm_pct,
        "mib": payload_out[:, :24],
        "sfn_lsb": sfn_lsb,
        "hrf": payload_out[:, 28],
        "payload_bits": payload_out,
        "eq_symbols": eq_syms,
        "no_eff": no_eff,
    }


def _finite_mean(values: Sequence[float]) -> float:
    arr = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not arr:
        return float("nan")
    return float(sum(arr) / len(arr))


def summarize_bler_mdr(records: Iterable[Mapping[str, Any]]) -> Dict[str, Union[float, int]]:
    """Aggregate per-trial evaluation records into BLER, MDR, NMSE, and EVM summary."""
    rec_list = list(records)
    n_trials = len(rec_list)
    if n_trials == 0:
        return {
            "n_trials": 0,
            "n_detected": 0,
            "n_correct_pci": 0,
            "pss_sss_mdr_strict_pct": float("nan"),
            "pss_sss_mdr_nodetect_pct": float("nan"),
            "conditional_bler_pct": float("nan"),
            "overall_bler_pct": float("nan"),
            "mean_nmse_pbch_db": float("nan"),
            "mean_nmse_dmrs_db": float("nan"),
            "mean_nmse_full_db": float("nan"),
            "mean_evm_pct": float("nan"),
        }

    n_detected = 0
    n_correct_pci = 0
    n_err_detected = 0
    n_crc_ok_detected = 0

    nmse_pbch_vals = []
    nmse_dmrs_vals = []
    nmse_full_vals = []
    evm_vals = []

    for rec in rec_list:
        detected = bool(rec.get("cell_detected", True))
        if "pci_correct" in rec and rec["pci_correct"] is not None:
            pci_ok = bool(rec["pci_correct"]) and detected
        elif "target_pci" in rec and rec["target_pci"] is not None and "detected_pci" in rec and rec["detected_pci"] is not None:
            pci_ok = detected and (int(rec["detected_pci"]) == int(rec["target_pci"]))
        else:
            pci_ok = detected

        if "crc_ok" in rec and rec["crc_ok"] is not None:
            crc_ok = bool(rec["crc_ok"])
        elif "block_error" in rec and rec["block_error"] is not None:
            crc_ok = not bool(rec["block_error"])
        else:
            crc_ok = False

        if detected:
            n_detected += 1
            if crc_ok:
                n_crc_ok_detected += 1
            else:
                n_err_detected += 1
        if pci_ok:
            n_correct_pci += 1

        if "nmse_pbch_db" in rec and rec["nmse_pbch_db"] is not None:
            nmse_pbch_vals.append(float(rec["nmse_pbch_db"]))
        if "nmse_dmrs_db" in rec and rec["nmse_dmrs_db"] is not None:
            nmse_dmrs_vals.append(float(rec["nmse_dmrs_db"]))
        if "nmse_full_db" in rec and rec["nmse_full_db"] is not None:
            nmse_full_vals.append(float(rec["nmse_full_db"]))

        evm_val = rec.get("evm_pct", rec.get("evm_percent"))
        if evm_val is not None:
            evm_vals.append(float(evm_val))

    pss_sss_mdr_strict_pct = 100.0 * (1.0 - (n_correct_pci / n_trials))
    pss_sss_mdr_nodetect_pct = 100.0 * (1.0 - (n_detected / n_trials))
    conditional_bler_pct = (
        100.0 * (n_err_detected / n_detected) if n_detected > 0 else float("nan")
    )
    overall_bler_pct = 100.0 * ((n_trials - n_crc_ok_detected) / n_trials)

    return {
        "n_trials": int(n_trials),
        "n_detected": int(n_detected),
        "n_correct_pci": int(n_correct_pci),
        "pss_sss_mdr_strict_pct": float(pss_sss_mdr_strict_pct),
        "pss_sss_mdr_nodetect_pct": float(pss_sss_mdr_nodetect_pct),
        "conditional_bler_pct": float(conditional_bler_pct),
        "overall_bler_pct": float(overall_bler_pct),
        "mean_nmse_pbch_db": _finite_mean(nmse_pbch_vals),
        "mean_nmse_dmrs_db": _finite_mean(nmse_dmrs_vals),
        "mean_nmse_full_db": _finite_mean(nmse_full_vals),
        "mean_evm_pct": _finite_mean(evm_vals),
    }


__all__ = [
    "decode_pbch_with_ce",
    "nmse_dmrs_576",
    "nmse_full",
    "nmse_pbch",
    "pbch_evm_percent",
    "summarize_bler_mdr",
]
