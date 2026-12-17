"""Unified evaluation metrics and complexity profiling for 5G NR SSB channel estimation.

Provides:
- ``nmse_pbch`` / ``nmse_full``: linear & dB NMSE on 432 PBCH REs and all 960 SSB REs.
- ``pbch_evm_percent``: QPSK EVM (%) against hard-sliced ideal QPSK constellation.
- ``decode_pbch_with_ce``: MMSE equalization + 3GPP TS 38.212 Polar SCL / CRC-24C decoding.
- ``summarize_bler_mdr``: Strict/No-Detect PSS/SSS MDR, Conditional & Overall BLER, NMSE, EVM.
- ``profile_model_complexity``: Exact parameter count, forward MACs/FLOPs, and per-SSB latency.
"""

from __future__ import annotations

import math
import time
from typing import Any, Iterable, Mapping

import numpy as np
import torch
import torch.nn as nn

from src.standard.bch import (
    BCH_E,
    bch_polar_decode_batch,
    pbch_decode,
    pbch_descramble_llr,
    pbch_soft_demap,
)
from src.standard.sequences import (
    SSB_NUM_SUBCARRIERS,
    SSB_NUM_SYMBOLS,
    pbch_indices,
)

_EPS: float = 1e-12
_INV_SQRT2: float = 1.0 / math.sqrt(2.0)


def _validate_ssb_grid(grid: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(grid, dtype=np.complex128)
    expected = (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS)
    if arr.shape != expected:
        raise ValueError(f"{name} must have shape {expected}, got {arr.shape}")
    return arr


def nmse_pbch(
    h_est: np.ndarray,
    h_true: np.ndarray,
    pci: int,
) -> tuple[float, float]:
    """Compute linear and dB NMSE on the 432 3GPP PBCH data REs.

    Parameters
    ----------
    h_est : np.ndarray
        Estimated SSB channel grid of shape ``(240, 4)``.
    h_true : np.ndarray
        Ground-truth SSB channel grid of shape ``(240, 4)``.
    pci : int
        Physical-layer cell identity ``N_ID^cell`` in ``[0, 1007]``.

    Returns
    -------
    tuple[float, float]
        ``(nmse_linear, nmse_db)``.
    """
    he = _validate_ssb_grid(h_est, "h_est")
    ht = _validate_ssb_grid(h_true, "h_true")

    k_pbch, l_pbch = pbch_indices(pci)
    err = he[k_pbch, l_pbch] - ht[k_pbch, l_pbch]
    num = float(np.sum(np.abs(err) ** 2))
    den = float(np.sum(np.abs(ht[k_pbch, l_pbch]) ** 2))

    nmse_lin = num / max(den, _EPS)
    nmse_db = 10.0 * math.log10(max(nmse_lin, _EPS))
    return float(nmse_lin), float(nmse_db)


def nmse_full(
    h_est: np.ndarray,
    h_true: np.ndarray,
) -> tuple[float, float]:
    """Compute linear and dB NMSE across all 960 REs of the ``[240, 4]`` SSB grid.

    Returns
    -------
    tuple[float, float]
        ``(nmse_linear, nmse_db)``.
    """
    he = _validate_ssb_grid(h_est, "h_est")
    ht = _validate_ssb_grid(h_true, "h_true")

    err = he - ht
    num = float(np.sum(np.abs(err) ** 2))
    den = float(np.sum(np.abs(ht) ** 2))

    nmse_lin = num / max(den, _EPS)
    nmse_db = 10.0 * math.log10(max(nmse_lin, _EPS))
    return float(nmse_lin), float(nmse_db)


def nmse_pbch_dmrs_576(
    h_est: np.ndarray,
    h_true: np.ndarray,
) -> tuple[float, float]:
    """Compute linear and dB NMSE across the 576 PBCH+DM-RS REs (symbols 1, 2 outer, 3)."""
    he = _validate_ssb_grid(h_est, "h_est")
    ht = _validate_ssb_grid(h_true, "h_true")

    err_sym1 = he[:, 1] - ht[:, 1]
    err_sym2_lo = he[:48, 2] - ht[:48, 2]
    err_sym2_hi = he[192:, 2] - ht[192:, 2]
    err_sym3 = he[:, 3] - ht[:, 3]

    num = float(
        np.sum(np.abs(err_sym1) ** 2)
        + np.sum(np.abs(err_sym2_lo) ** 2)
        + np.sum(np.abs(err_sym2_hi) ** 2)
        + np.sum(np.abs(err_sym3) ** 2)
    )
    den = float(
        np.sum(np.abs(ht[:, 1]) ** 2)
        + np.sum(np.abs(ht[:48, 2]) ** 2)
        + np.sum(np.abs(ht[192:, 2]) ** 2)
        + np.sum(np.abs(ht[:, 3]) ** 2)
    )
    nmse_lin = num / max(den, _EPS)
    nmse_db = 10.0 * math.log10(max(nmse_lin, _EPS))
    return float(nmse_lin), float(nmse_db)


def pbch_evm_percent(eq_symbols: np.ndarray) -> float:
    """Compute QPSK EVM (%) against hard-sliced ideal QPSK ``(±1 ± j) / sqrt(2)``."""
    sym = np.asarray(eq_symbols, dtype=np.complex128).ravel()
    if sym.size == 0:
        raise ValueError("eq_symbols must not be empty")

    ref_re = np.where(sym.real >= 0.0, 1.0, -1.0)
    ref_im = np.where(sym.imag >= 0.0, 1.0, -1.0)
    ref = _INV_SQRT2 * (ref_re + 1j * ref_im)

    err_power = float(np.mean(np.abs(sym - ref) ** 2))
    ref_power = float(np.mean(np.abs(ref) ** 2))
    return float(100.0 * math.sqrt(err_power / max(ref_power, _EPS)))


def _equalize_pbch_mmse(
    rx_grid: np.ndarray,
    h_est: np.ndarray,
    pci: int,
    noise_var: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Run MMSE equalization on 432 PBCH REs, returning ``(eq_symbols, nv_eff)``."""
    rx = _validate_ssb_grid(rx_grid, "rx_grid")
    he = _validate_ssb_grid(h_est, "h_est")

    k_pbch, l_pbch = pbch_indices(pci)
    y_pbch = rx[k_pbch, l_pbch]
    h_pbch = he[k_pbch, l_pbch]

    nv = max(float(noise_var), _EPS)
    h_pow = np.abs(h_pbch) ** 2

    eq_symbols = (np.conj(h_pbch) * y_pbch) / (h_pow + nv)
    nv_eff = nv / np.maximum(h_pow, _EPS)
    return eq_symbols, nv_eff


def decode_pbch_with_ce(
    rx_grid: np.ndarray,
    h_est: np.ndarray,
    pci: int,
    ssb_index: int,
    noise_var: float,
    l_max: int = 8,
    list_size: int = 8,
) -> dict[str, Any]:
    """Equalize 432 PBCH REs with MMSE and decode via 3GPP Polar SCL + CRC-24C.

    Parameters
    ----------
    rx_grid : np.ndarray
        Received ``(240, 4)`` complex SSB resource grid.
    h_est : np.ndarray
        Estimated ``(240, 4)`` complex SSB channel grid.
    pci : int
        Physical-layer cell identity in ``[0, 1007]``.
    ssb_index : int
        SS/PBCH block index (used to derive PBCH scrambling phase ``v``).
    noise_var : float
        Complex AWGN variance ``sigma_n^2`` per RE.
    l_max : int, default 8
        Maximum candidate SSBs per half-frame (4, 8, or 64).
    list_size : int, default 8
        Polar SCL decoder list size.

    Returns
    -------
    dict[str, Any]
        Dictionary with keys ``crc_ok``, ``block_error``, ``evm_percent``,
        ``mib``, ``sfn_lsb``, and ``hrf``.
    """
    eq_symbols, nv_eff = _equalize_pbch_mmse(rx_grid, h_est, pci, noise_var)

    v = (int(ssb_index) % 4) if int(l_max) == 4 else (int(ssb_index) % 8)
    dec = pbch_decode(
        rx_symbols=eq_symbols,
        pci=int(pci),
        v=v,
        l_max=int(l_max),
        noise_var=nv_eff,
        list_size=int(list_size),
    )

    return {
        "crc_ok": bool(dec.crc_ok),
        "block_error": 0 if dec.crc_ok else 1,
        "evm_percent": pbch_evm_percent(eq_symbols),
        "mib": dec.mib,
        "sfn_lsb": int(dec.sfn_lsb),
        "hrf": int(dec.hrf),
    }


def decode_pbch_batch_with_ce(
    rx_grids: Iterable[np.ndarray] | np.ndarray,
    h_est_grids: Iterable[np.ndarray] | np.ndarray,
    pcis: Iterable[int] | np.ndarray,
    ssb_indices: Iterable[int] | np.ndarray,
    noise_vars: Iterable[float] | np.ndarray,
    *,
    l_max: int = 8,
    list_size: int = 8,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched MMSE equalization and 3GPP Polar SCL + CRC-24C decoding for PBCH.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(block_errors, evm_percents)`` with shapes ``(N,)`` (int64 ``0``/``1``)
        and ``(N,)`` (float64).
    """
    rx_list = list(rx_grids)
    he_list = list(h_est_grids)
    pci_list = list(pcis)
    ssb_list = list(ssb_indices)
    nv_list = list(noise_vars)

    n = len(rx_list)
    if not (len(he_list) == len(pci_list) == len(ssb_list) == len(nv_list) == n):
        raise ValueError(
            "rx_grids, h_est_grids, pcis, ssb_indices, and noise_vars must have equal length; "
            f"got {n}, {len(he_list)}, {len(pci_list)}, {len(ssb_list)}, {len(nv_list)}"
        )
    if n == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float64)

    l_max_int = int(l_max)
    llr_all = np.empty((n, BCH_E), dtype=np.float64)
    evm_percents = np.empty((n,), dtype=np.float64)

    for i in range(n):
        pci = int(pci_list[i])
        ssb_idx = int(ssb_list[i])
        eq_symbols, nv_eff = _equalize_pbch_mmse(rx_list[i], he_list[i], pci, nv_list[i])
        evm_percents[i] = pbch_evm_percent(eq_symbols)
        v = (ssb_idx % 4) if l_max_int == 4 else (ssb_idx % 8)
        llr = pbch_soft_demap(eq_symbols, noise_var=nv_eff)
        llr_all[i] = pbch_descramble_llr(llr, pci=pci, v=v)

    _, crc_oks = bch_polar_decode_batch(
        llr_all,
        list_size=int(list_size),
        batch_size=int(batch_size),
    )
    block_errors = (~crc_oks).astype(np.int64)
    return block_errors, evm_percents


def _finite_mean(values: list[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return float("nan")
    return float(np.mean(finite))


def summarize_bler_mdr(records: Iterable[Mapping[str, Any]]) -> dict[str, float | int]:
    """Aggregate trial records into PSS/SSS MDR, Conditional/Overall BLER, NMSE, and EVM.

    Parameters
    ----------
    records : Iterable[Mapping[str, Any]]
        Per-trial dictionaries containing detection, PCI match, block error / CRC status,
        and optional NMSE / EVM fields.

    Returns
    -------
    dict[str, float | int]
        Summary dictionary with keys:
        ``n_trials``, ``n_detected``, ``n_correct_pci``,
        ``pss_sss_mdr_strict_pct``, ``pss_sss_mdr_nodetect_pct``,
        ``conditional_bler_pct``, ``overall_bler_pct``,
        ``mean_nmse_pbch_db``, ``mean_nmse_full_db``, ``mean_evm_pct``.
    """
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
            "mean_nmse_full_db": float("nan"),
            "mean_evm_pct": float("nan"),
        }

    n_detected = 0
    n_correct_pci = 0
    n_crc_pass = 0
    det_block_errors: list[int] = []
    nmse_pbch_dbs: list[float] = []
    nmse_full_dbs: list[float] = []
    evm_pcts: list[float] = []

    for r in rec_list:
        if "detected" in r:
            detected = bool(r["detected"])
        elif "sync_ok" in r:
            detected = bool(r["sync_ok"])
        else:
            detected = True

        if "pci_match" in r:
            pci_ok = bool(r["pci_match"]) and detected
        elif "correct_pci" in r:
            pci_ok = bool(r["correct_pci"]) and detected
        else:
            pci_ok = detected

        if "block_error" in r:
            blk_err = 1 if int(r["block_error"]) != 0 else 0
        elif "crc_ok" in r:
            blk_err = 0 if bool(r["crc_ok"]) else 1
        else:
            blk_err = 1

        if detected:
            n_detected += 1
            det_block_errors.append(blk_err)
            if blk_err == 0:
                n_crc_pass += 1
        if pci_ok:
            n_correct_pci += 1

        if "nmse_pbch_db" in r and r["nmse_pbch_db"] is not None:
            nmse_pbch_dbs.append(float(r["nmse_pbch_db"]))
        if "nmse_full_db" in r and r["nmse_full_db"] is not None:
            nmse_full_dbs.append(float(r["nmse_full_db"]))

        evm_val = r.get("evm_percent", r.get("evm_pct"))
        if evm_val is not None and detected:
            evm_pcts.append(float(evm_val))

    pss_sss_mdr_strict_pct = 100.0 * (1.0 - n_correct_pci / n_trials)
    pss_sss_mdr_nodetect_pct = 100.0 * (1.0 - n_detected / n_trials)
    conditional_bler_pct = (
        100.0 * float(np.mean(det_block_errors)) if n_detected > 0 else float("nan")
    )
    overall_bler_pct = 100.0 * (1.0 - n_crc_pass / n_trials)

    return {
        "n_trials": n_trials,
        "n_detected": n_detected,
        "n_correct_pci": n_correct_pci,
        "pss_sss_mdr_strict_pct": float(pss_sss_mdr_strict_pct),
        "pss_sss_mdr_nodetect_pct": float(pss_sss_mdr_nodetect_pct),
        "conditional_bler_pct": float(conditional_bler_pct),
        "overall_bler_pct": float(overall_bler_pct),
        "mean_nmse_pbch_db": _finite_mean(nmse_pbch_dbs),
        "mean_nmse_full_db": _finite_mean(nmse_full_dbs),
        "mean_evm_pct": _finite_mean(evm_pcts),
    }


def profile_model_complexity(
    model: nn.Module,
    input_shape: tuple[int, ...],
    device: str = "cpu",
    warmup: int = 3,
    runs: int = 10,
    forward_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, int | float]:
    """Profile exact parameter count, forward MACs/FLOPs, and per-SSB inference latency.

    Counts MACs via forward hooks on ``nn.Conv2d``, ``nn.ConvTranspose2d``,
    ``nn.Linear``, ``nn.MultiheadAttention``, and custom ``MultiHeadSelfAttention``
    (exact ``QK^T`` + ``Attn@V`` matmul MACs without double-counting ``qkv``/``proj``).
    Reports per-SSB MACs, attention MACs, FLOPs (``2 * macs``), and mean latency in ms.

    Parameters
    ----------
    model : torch.nn.Module
        PyTorch model to profile.
    input_shape : tuple[int, ...]
        Input tensor shape including leading batch dimension (e.g. ``(1, 2, 576, 1)``).
    device : str, default "cpu"
        Target execution device (``"cpu"`` or ``"cuda"``).
    warmup : int, default 3
        Number of warmup forward passes before timing.
    runs : int, default 10
        Number of timed forward passes.
    forward_kwargs : Mapping[str, Any] | None, optional
        Optional keyword arguments passed to ``model(dummy, **kw)`` (e.g.,
        ``{"channel_params": torch.zeros(1, 3)}``). Tensor values are moved
        to ``device`` automatically.

    Returns
    -------
    dict[str, int | float]
        Dictionary with keys ``params``, ``macs``, ``attn_macs``, ``flops``,
        ``attn_flops``, and ``latency_ms``.
    """
    if len(input_shape) == 0 or any(int(d) <= 0 for d in input_shape):
        raise ValueError(f"input_shape must have positive dimensions, got {input_shape}")
    if runs < 1:
        raise ValueError(f"runs must be >= 1, got {runs}")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")

    from src.models.ce_vit import MultiHeadSelfAttention

    target_device = torch.device(device)
    was_training = model.training
    model.to(target_device)
    model.eval()

    params = int(sum(p.numel() for p in model.parameters()))
    batch_size = max(int(input_shape[0]), 1)

    kw_device: dict[str, Any] = {}
    if forward_kwargs:
        for k, v in forward_kwargs.items():
            kw_device[k] = v.to(target_device) if isinstance(v, torch.Tensor) else v

    # Identify out_proj Linear children of MultiheadAttention to avoid double counting
    mha_out_projs: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, nn.MultiheadAttention) and hasattr(mod, "out_proj"):
            mha_out_projs.add(id(mod.out_proj))

    total_macs = 0
    attn_macs_total = 0
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def _conv2d_hook(mod: nn.Conv2d, _inp: tuple[Any, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        if not isinstance(out, torch.Tensor):
            return
        b, c_out, h_out, w_out = out.shape
        k_h, k_w = mod.kernel_size
        kernel_ops = (mod.in_channels // mod.groups) * k_h * k_w
        total_macs += int(b * c_out * h_out * w_out * kernel_ops)

    def _conv_transpose2d_hook(
        mod: nn.ConvTranspose2d, inp: tuple[Any, ...], _out: torch.Tensor
    ) -> None:
        nonlocal total_macs
        if not inp or not isinstance(inp[0], torch.Tensor):
            return
        x = inp[0]
        b, c_in, h_in, w_in = x.shape
        k_h, k_w = mod.kernel_size
        kernel_ops = (mod.out_channels // mod.groups) * k_h * k_w
        total_macs += int(b * c_in * h_in * w_in * kernel_ops)

    def _linear_hook(mod: nn.Linear, _inp: tuple[Any, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        if id(mod) in mha_out_projs or not isinstance(out, torch.Tensor):
            return
        num_vectors = out.numel() // mod.out_features
        total_macs += int(num_vectors * mod.in_features * mod.out_features)

    def _mha_hook(
        mod: nn.MultiheadAttention, inp: tuple[Any, ...], _out: Any
    ) -> None:
        nonlocal total_macs, attn_macs_total
        if len(inp) < 3 or not isinstance(inp[0], torch.Tensor):
            return
        q, k, _v = inp[0], inp[1], inp[2]
        if q.ndim != 3 or k.ndim != 3:
            return
        if mod.batch_first:
            b, l_len, e_dim = q.shape
            s_len = k.shape[1]
        else:
            l_len, b, e_dim = q.shape
            s_len = k.shape[0]
        kdim = mod.kdim if mod.kdim is not None else e_dim
        vdim = mod.vdim if mod.vdim is not None else e_dim
        # Q, K, V projections + QK^T + Attn@V + output projection
        proj_macs = b * (l_len * e_dim * e_dim + s_len * kdim * e_dim + s_len * vdim * e_dim)
        attn_macs = b * (2 * l_len * s_len * e_dim)
        out_proj_macs = b * l_len * e_dim * e_dim
        total_macs += int(proj_macs + attn_macs + out_proj_macs)
        attn_macs_total += int(attn_macs)

    def _custom_mhsa_hook(
        _mod: MultiHeadSelfAttention, inp: tuple[Any, ...], _out: Any
    ) -> None:
        nonlocal total_macs, attn_macs_total
        if not inp or not isinstance(inp[0], torch.Tensor):
            return
        x = inp[0]
        if x.ndim != 3:
            return
        b, seq_len, dim = x.shape
        # qkv and proj nn.Linear children are counted by _linear_hook;
        # add exact QK^T + Attn@V matmul MACs: 2 * B * H * S^2 * d_k = 2 * B * S^2 * d_model.
        am = int(2 * b * seq_len * seq_len * dim)
        total_macs += am
        attn_macs_total += am

    try:
        for mod in model.modules():
            if isinstance(mod, nn.Conv2d):
                handles.append(mod.register_forward_hook(_conv2d_hook))
            elif isinstance(mod, nn.ConvTranspose2d):
                handles.append(mod.register_forward_hook(_conv_transpose2d_hook))
            elif isinstance(mod, nn.Linear):
                handles.append(mod.register_forward_hook(_linear_hook))
            elif isinstance(mod, nn.MultiheadAttention):
                handles.append(mod.register_forward_hook(_mha_hook))
            elif isinstance(mod, MultiHeadSelfAttention):
                handles.append(mod.register_forward_hook(_custom_mhsa_hook))

        dummy = torch.zeros(input_shape, dtype=torch.float32, device=target_device)

        with torch.no_grad():
            # Single pass to accumulate MACs
            _ = model(dummy, **kw_device)

        per_ssb_macs = int(round(total_macs / batch_size))
        per_ssb_attn_macs = int(round(attn_macs_total / batch_size))
        per_ssb_flops = int(2 * per_ssb_macs)
        per_ssb_attn_flops = int(2 * per_ssb_attn_macs)

        # Remove hooks before latency measurement so hook overhead is excluded
        for h in handles:
            h.remove()
        handles.clear()

        use_cuda = target_device.type == "cuda"
        with torch.no_grad():
            for _ in range(warmup):
                _ = model(dummy, **kw_device)
            if use_cuda:
                torch.cuda.synchronize(target_device)

            t0 = time.perf_counter()
            for _ in range(runs):
                _ = model(dummy, **kw_device)
            if use_cuda:
                torch.cuda.synchronize(target_device)
            elapsed_s = time.perf_counter() - t0

        latency_ms = float((elapsed_s / runs) * 1000.0 / batch_size)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    return {
        "params": params,
        "macs": per_ssb_macs,
        "attn_macs": per_ssb_attn_macs,
        "flops": per_ssb_flops,
        "attn_flops": per_ssb_attn_flops,
        "latency_ms": latency_ms,
    }


__all__ = [
    "nmse_pbch",
    "nmse_pbch_dmrs_576",
    "nmse_full",
    "pbch_evm_percent",
    "decode_pbch_with_ce",
    "decode_pbch_batch_with_ce",
    "summarize_bler_mdr",
    "profile_model_complexity",
]
