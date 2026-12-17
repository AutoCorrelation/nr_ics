"""100% PyTorch GPU-native pilot feature adapters for 5G NR SSB channel estimation."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple, Union

import torch

from src.standard.sequences import (
    NUM_PBCH_DMRS_RES,
    NUM_SSB_SUBCARRIERS,
    NUM_SSB_SYMBOLS,
    NUM_SSS_RES,
    gold_sequence_batch,
    pbch_dmrs_sequence,
    pss_sequence,
    ssb_re_indices,
    ssb_re_masks,
    sss_sequence,
)
from src.utils.device import resolve_device

VALID_PILOT_MODES: Tuple[str, ...] = ("dmrs_only", "dmrs_sss", "dmrs_pss_sss")
VALID_INPUT_REPRS: Tuple[str, ...] = ("zero_filled", "interp_2ch", "interp_mask_3ch")
VALID_NORMALIZATIONS: Tuple[str, ...] = ("rms_only", "none")

# Cache static (v, pilot_mode, device) index/interpolation buffers to avoid recomputation
_STATIC_PILOT_CACHE: Dict[Tuple[int, str, str], Dict[str, torch.Tensor]] = {}
_SSS_BASIS_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
_PSS_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}


def _validate_pilot_mode(pilot_mode: str) -> str:
    if pilot_mode not in VALID_PILOT_MODES:
        raise ValueError(f"pilot_mode must be one of {VALID_PILOT_MODES}, got {pilot_mode!r}.")
    return pilot_mode


def _validate_input_repr(input_repr: str) -> str:
    if input_repr not in VALID_INPUT_REPRS:
        raise ValueError(f"input_repr must be one of {VALID_INPUT_REPRS}, got {input_repr!r}.")
    return input_repr


def _validate_normalize(normalize: str) -> str:
    if normalize not in VALID_NORMALIZATIONS:
        raise ValueError(f"normalize must be one of {VALID_NORMALIZATIONS}, got {normalize!r}.")
    return normalize


def _get_pss_cached(nid2: int, dev: str) -> torch.Tensor:
    key = (int(nid2), dev)
    if key not in _PSS_CACHE:
        _PSS_CACHE[key] = pss_sequence(nid2=int(nid2), device=dev, dtype=torch.complex64)
    return _PSS_CACHE[key]


def _get_sss_basis(dev: str) -> Tuple[torch.Tensor, torch.Tensor]:
    if dev not in _SSS_BASIS_CACHE:
        x0 = [1, 0, 0, 0, 0, 0, 0] + [0] * 120
        x1 = [1, 0, 0, 0, 0, 0, 0] + [0] * 120
        for i in range(120):
            x0[i + 7] = (x0[i + 4] + x0[i]) & 1
            x1[i + 7] = (x1[i + 1] + x1[i]) & 1
        _SSS_BASIS_CACHE[dev] = (
            torch.tensor(x0, device=dev, dtype=torch.float32),
            torch.tensor(x1, device=dev, dtype=torch.float32),
        )
    return _SSS_BASIS_CACHE[dev]


def _sss_sequence_batch_gpu(pci_t: torch.Tensor) -> torch.Tensor:
    """Generate batched SSS sequences [B, 127] on GPU with zero CPU sync."""
    dev = str(pci_t.device)
    x0_t, x1_t = _get_sss_basis(dev)
    nid1 = torch.div(pci_t, 3, rounding_mode="floor")
    nid2 = pci_t % 3
    m0 = 15 * torch.div(nid1, 112, rounding_mode="floor") + 5 * nid2
    m1 = nid1 % 112
    n = torch.arange(NUM_SSS_RES, device=pci_t.device, dtype=torch.int64).unsqueeze(0)
    idx0 = (n + m0.unsqueeze(1)) % 127
    idx1 = (n + m1.unsqueeze(1)) % 127
    d_sss = (1.0 - 2.0 * x0_t[idx0]) * (1.0 - 2.0 * x1_t[idx1])
    return d_sss.to(dtype=torch.complex64)


def _pbch_dmrs_sequence_batch_gpu(
    pci_t: torch.Tensor,
    ssb_index_t: torch.Tensor,
    l_max: int = 8,
    n_hf: int = 0,
) -> torch.Tensor:
    """Generate batched PBCH DM-RS sequences [B, 144] on GPU with zero CPU sync."""
    if l_max == 4:
        i_ssb_bar = (ssb_index_t & 0x3) + 4 * int(n_hf)
    else:
        i_ssb_bar = ssb_index_t & 0x7

    c_init = (
        (1 << 11) * (i_ssb_bar + 1) * (torch.div(pci_t, 4, rounding_mode="floor") + 1)
        + (1 << 6) * (i_ssb_bar + 1)
        + (pci_t % 4)
    )
    c = gold_sequence_batch(
        2 * NUM_PBCH_DMRS_RES,
        c_init=c_init,
        device=pci_t.device,
        dtype=torch.float32,
    )
    real = (1.0 - 2.0 * c[:, 0::2]) / math.sqrt(2.0)
    imag = (1.0 - 2.0 * c[:, 1::2]) / math.sqrt(2.0)
    return torch.complex(real, imag).to(dtype=torch.complex64)


def _get_static_pilot_data(v: int, pilot_mode: str, device: Union[str, torch.device]) -> Dict[str, torch.Tensor]:
    dev_str = resolve_device(device)
    key = (int(v) % 4, pilot_mode, dev_str)
    if key in _STATIC_PILOT_CACHE:
        return _STATIC_PILOT_CACHE[key]

    masks = ssb_re_masks(pci=int(v) % 4, device=dev_str)
    indices = ssb_re_indices(pci=int(v) % 4, device=dev_str)

    mask_2d = masks["dmrs"].clone()
    if pilot_mode in ("dmrs_sss", "dmrs_pss_sss"):
        mask_2d = mask_2d | masks["sss"]
    if pilot_mode == "dmrs_pss_sss":
        mask_2d = mask_2d | masks["pss"]

    # Frequency-first (l outer, k inner) order
    l_idx, k_idx = torch.nonzero(mask_2d.T, as_tuple=True)
    k_dmrs, l_dmrs = indices["dmrs"]
    k_sss, l_sss = indices["sss"]
    k_pss, l_pss = indices["pss"]

    _STATIC_PILOT_CACHE[key] = {
        "mask_2d": mask_2d,
        "k_idx": k_idx,
        "l_idx": l_idx,
        "k_dmrs": k_dmrs,
        "l_dmrs": l_dmrs,
        "k_sss": k_sss,
        "l_sss": l_sss,
        "k_pss": k_pss,
        "l_pss": l_pss,
    }
    return _STATIC_PILOT_CACHE[key]


def get_pilot_indices(
    pci: Union[int, torch.Tensor],
    pilot_mode: str = "dmrs_only",
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(k_idx, l_idx)`` 1D ``int64`` pilot coordinates in ``(l, k)`` order."""
    _validate_pilot_mode(pilot_mode)
    pci_int = int(pci.item()) if isinstance(pci, torch.Tensor) else int(pci)
    dev = resolve_device(device)
    data = _get_static_pilot_data(pci_int % 4, pilot_mode, dev)
    return data["k_idx"], data["l_idx"]


def get_pilot_indices_and_symbols(
    pci: Union[int, torch.Tensor],
    ssb_index: Union[int, torch.Tensor] = 0,
    pilot_mode: str = "dmrs_only",
    device: Optional[Union[str, torch.device]] = None,
    l_max: int = 8,
    n_hf: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(k_idx, l_idx, pilot_symbols)`` aligned in ``(l, k)`` order on GPU."""
    _validate_pilot_mode(pilot_mode)
    pci_int = int(pci.item()) if isinstance(pci, torch.Tensor) else int(pci)
    ssb_int = int(ssb_index.item()) if isinstance(ssb_index, torch.Tensor) else int(ssb_index)
    dev = resolve_device(device)

    data = _get_static_pilot_data(pci_int % 4, pilot_mode, dev)
    grid = torch.zeros((NUM_SSB_SUBCARRIERS, NUM_SSB_SYMBOLS), device=dev, dtype=torch.complex64)

    dmrs_syms = pbch_dmrs_sequence(
        pci=pci_int, ssb_index=ssb_int, l_max=l_max, n_hf=n_hf, device=dev, dtype=torch.complex64
    )
    grid[data["k_dmrs"], data["l_dmrs"]] = dmrs_syms

    if pilot_mode in ("dmrs_sss", "dmrs_pss_sss"):
        sss_syms = sss_sequence(pci=pci_int, device=dev, dtype=torch.complex64)
        grid[data["k_sss"], data["l_sss"]] = sss_syms

    if pilot_mode == "dmrs_pss_sss":
        pss_syms = _get_pss_cached(pci_int % 3, dev)
        grid[data["k_pss"], data["l_pss"]] = pss_syms

    k_idx = data["k_idx"]
    l_idx = data["l_idx"]
    return k_idx, l_idx, grid[k_idx, l_idx]


def _normalize_batch_meta(
    val: Union[int, Sequence[int], torch.Tensor],
    batch_size: int,
    device: torch.device,
    name: str,
) -> torch.Tensor:
    if isinstance(val, int):
        return torch.full((batch_size,), val, device=device, dtype=torch.int64)
    if isinstance(val, torch.Tensor):
        t = val.to(device=device, dtype=torch.int64).reshape(-1)
    else:
        t = torch.tensor(list(val), device=device, dtype=torch.int64).reshape(-1)
    if t.numel() == 1 and batch_size > 1:
        return t.expand(batch_size)
    if t.numel() != batch_size:
        raise ValueError(f"{name} must have length 1 or {batch_size}, got {t.numel()}.")
    return t


def _reshape_rx_to_5d(rx_grid: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Normalize rx_grid to ``[B, K, RxAnt, 240, 4]`` and return ``(rx_5d, orig_ndim)``."""
    if rx_grid.shape[-2:] != (NUM_SSB_SUBCARRIERS, NUM_SSB_SYMBOLS):
        raise ValueError(
            f"Expected trailing shape ({NUM_SSB_SUBCARRIERS}, {NUM_SSB_SYMBOLS}), got {tuple(rx_grid.shape)}."
        )
    orig_ndim = rx_grid.ndim
    if orig_ndim == 2:
        return rx_grid.unsqueeze(0).unsqueeze(0).unsqueeze(0), orig_ndim
    if orig_ndim == 3:
        return rx_grid.unsqueeze(0).unsqueeze(0), orig_ndim
    if orig_ndim == 4:
        return rx_grid.unsqueeze(1), orig_ndim
    if orig_ndim == 5:
        return rx_grid, orig_ndim
    raise ValueError(f"Expected 2D..5D rx_grid tensor, got {orig_ndim}D shape {tuple(rx_grid.shape)}.")


def _restore_shape(tensor_5d: torch.Tensor, orig_ndim: int) -> torch.Tensor:
    if orig_ndim == 2:
        return tensor_5d[0, 0, 0]
    if orig_ndim == 3:
        return tensor_5d[0, 0]
    if orig_ndim == 4:
        return tensor_5d[:, 0]
    return tensor_5d


def extract_pilot_ls_grid(
    rx_grid: torch.Tensor,
    pci: Union[int, Sequence[int], torch.Tensor],
    ssb_index: Union[int, Sequence[int], torch.Tensor] = 0,
    pilot_mode: str = "dmrs_only",
    l_max: int = 8,
    n_hf: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract sparse pilot LS estimates ``y * conj(p)`` and boolean pilot mask on GPU.

    Supports ``[240, 4]``, ``[RxAnt, 240, 4]``, ``[B, RxAnt, 240, 4]``, and
    ``[B, K, RxAnt, 240, 4]`` completely on ``rx_grid.device``.
    """
    _validate_pilot_mode(pilot_mode)
    rx_5d, orig_ndim = _reshape_rx_to_5d(rx_grid)
    dev = rx_5d.device
    batch_size = rx_5d.shape[0]

    pci_t = _normalize_batch_meta(pci, batch_size, dev, "pci")
    ssb_t = _normalize_batch_meta(ssb_index, batch_size, dev, "ssb_index")

    # Build known pilot grid [B, 240, 4] on GPU
    pilot_tx = torch.zeros(
        (batch_size, NUM_SSB_SUBCARRIERS, NUM_SSB_SYMBOLS),
        device=dev,
        dtype=torch.complex64,
    )
    pilot_mask_3d = torch.zeros(
        (batch_size, NUM_SSB_SUBCARRIERS, NUM_SSB_SYMBOLS),
        device=dev,
        dtype=torch.bool,
    )

    dmrs_all = _pbch_dmrs_sequence_batch_gpu(pci_t, ssb_t, l_max=l_max, n_hf=n_hf)  # [B, 144]
    sss_all = _sss_sequence_batch_gpu(pci_t) if pilot_mode in ("dmrs_sss", "dmrs_pss_sss") else None

    v_all = pci_t % 4
    for v in (0, 1, 2, 3):
        sel = torch.nonzero(v_all == v, as_tuple=True)[0]
        if sel.numel() == 0:
            continue
        static = _get_static_pilot_data(v, pilot_mode, dev)
        pilot_mask_3d[sel] = static["mask_2d"].unsqueeze(0)

        k_d, l_d = static["k_dmrs"], static["l_dmrs"]
        pilot_tx[sel.unsqueeze(1), k_d.unsqueeze(0), l_d.unsqueeze(0)] = dmrs_all[sel]

        if sss_all is not None:
            k_s, l_s = static["k_sss"], static["l_sss"]
            pilot_tx[sel.unsqueeze(1), k_s.unsqueeze(0), l_s.unsqueeze(0)] = sss_all[sel]

        if pilot_mode == "dmrs_pss_sss":
            k_p, l_p = static["k_pss"], static["l_pss"]
            nid2_sel = pci_t[sel] % 3
            for nid2 in (0, 1, 2):
                sub = sel[nid2_sel == nid2]
                if sub.numel() == 0:
                    continue
                pss_seq = _get_pss_cached(nid2, str(dev))
                pilot_tx[sub.unsqueeze(1), k_p.unsqueeze(0), l_p.unsqueeze(0)] = pss_seq.unsqueeze(0)

    # y * conj(p) == y / p for unit-magnitude pilots (zero elsewhere)
    pilot_tx_5d = pilot_tx.unsqueeze(1).unsqueeze(1)  # [B, 1, 1, 240, 4]
    h_ls_sparse_5d = rx_5d.to(dtype=torch.complex64) * torch.conj(pilot_tx_5d)

    pilot_mask_5d = pilot_mask_3d.unsqueeze(1).unsqueeze(1).expand_as(h_ls_sparse_5d)
    return _restore_shape(h_ls_sparse_5d, orig_ndim), _restore_shape(pilot_mask_5d, orig_ndim)


def _interp_1d_sparse_along_k(vals: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Linearly interpolate along subcarrier axis ``-1`` (length 240) from sparse mask ``[240]`` on GPU."""
    # vals: [..., 240], mask: [240] bool with at least 1 True
    k_pilots = torch.nonzero(mask, as_tuple=True)[0]
    n_p = int(k_pilots.numel())
    if n_p == 0:
        return torch.zeros_like(vals)
    if n_p == 1:
        return vals[..., k_pilots[0] : k_pilots[0] + 1].expand_as(vals)

    k_grid = torch.arange(vals.shape[-1], device=vals.device, dtype=torch.int64)
    # Clamp positions outside [k_pilots[0], k_pilots[-1]] to boundary pilots
    idx_right = torch.searchsorted(k_pilots, k_grid, right=False).clamp(0, n_p - 1)
    idx_left = (idx_right - 1).clamp(0, n_p - 1)
    # Where k_grid == k_pilots[idx_right], set idx_left = idx_right so weight is 0
    on_pilot = k_grid == k_pilots[idx_right]
    idx_left = torch.where(on_pilot, idx_right, idx_left)

    k_left = k_pilots[idx_left]
    k_right = k_pilots[idx_right]
    denom = (k_right - k_left).clamp(min=1).to(dtype=torch.float32)
    alpha = ((k_grid - k_left).to(dtype=torch.float32) / denom).to(dtype=vals.dtype)

    v_left = vals[..., k_left]
    v_right = vals[..., k_right]
    return v_left + alpha * (v_right - v_left)


def _interpolate_sparse_grid_5d(
    h_ls_5d: torch.Tensor,
    pilot_mask_5d: torch.Tensor,
    pci_t: torch.Tensor,
    pilot_mode: str,
) -> torch.Tensor:
    """2D (frequency + time) GPU interpolation of sparse pilot LS grid ``[B, K, RxAnt, 240, 4]``."""
    dev = h_ls_5d.device
    out = torch.zeros_like(h_ls_5d)
    v_all = pci_t % 4

    for v in (0, 1, 2, 3):
        sel = torch.nonzero(v_all == v, as_tuple=True)[0]
        if sel.numel() == 0:
            continue
        mask_2d = _get_static_pilot_data(v, pilot_mode, dev)["mask_2d"]  # [240, 4]
        sub_in = h_ls_5d[sel]  # [B_v, K, RxAnt, 240, 4]
        sub_out = torch.empty_like(sub_in)

        # Interpolate symbols 1 and 3 along frequency (both have 60 DM-RS pilots across 0..239)
        sub_out[..., :, 1] = _interp_1d_sparse_along_k(sub_in[..., :, 1], mask_2d[:, 1])
        sub_out[..., :, 3] = _interp_1d_sparse_along_k(sub_in[..., :, 3], mask_2d[:, 3])

        # Symbol 2: edges [0..47, 192..239] always have DM-RS; middle [48..191] has SSS or is time-interpolated
        l2_freq = _interp_1d_sparse_along_k(sub_in[..., :, 2], mask_2d[:, 2])
        if pilot_mode == "dmrs_only":
            # Fill PBCH/zero gap [48..191] by time average of l=1 and l=3
            l2_time = 0.5 * (sub_out[..., :, 1] + sub_out[..., :, 3])
            l2_freq[..., 48:192] = l2_time[..., 48:192]
        sub_out[..., :, 2] = l2_freq

        # Symbol 0: has PSS [56..182] in dmrs_pss_sss, otherwise copy from nearest symbol l=1
        if pilot_mode == "dmrs_pss_sss":
            l0_freq = _interp_1d_sparse_along_k(sub_in[..., :, 0], mask_2d[:, 0])
            # Blend/anchor outer subcarriers to l=1 where symbol 0 has no pilots
            l0_freq[..., :56] = sub_out[..., :56, 1]
            l0_freq[..., 183:] = sub_out[..., 183:, 1]
            sub_out[..., :, 0] = l0_freq
        else:
            sub_out[..., :, 0] = sub_out[..., :, 1]

        # Enforce exact LS values at pilot locations
        sub_mask = pilot_mask_5d[sel]
        sub_out = torch.where(sub_mask, sub_in, sub_out)
        out[sel] = sub_out

    return out


def build_model_inputs(
    rx_grid: torch.Tensor,
    pci: Union[int, Sequence[int], torch.Tensor],
    ssb_index: Union[int, Sequence[int], torch.Tensor] = 0,
    pilot_mode: str = "dmrs_only",
    input_repr: str = "zero_filled",
    normalize: str = "rms_only",
    l_max: int = 8,
    n_hf: int = 0,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build GPU model input features ``[..., C, 240, 4]`` and reversible ``scale`` factor.

    Returns
    -------
    features:
        Real-valued float32 tensor with channel dimension ``C=2`` (``zero_filled``,
        ``interp_2ch``) or ``C=3`` (``interp_mask_3ch``) inserted before ``(240, 4)``.
    scale:
        Float32 scale factor broadcastable to ``features`` and ``h_est`` so that
        multiplying model output by ``scale`` reverses normalization.
    """
    _validate_pilot_mode(pilot_mode)
    _validate_input_repr(input_repr)
    _validate_normalize(normalize)

    rx_5d, orig_ndim = _reshape_rx_to_5d(rx_grid)
    dev = rx_5d.device
    batch_size = rx_5d.shape[0]
    pci_t = _normalize_batch_meta(pci, batch_size, dev, "pci")

    h_ls_5d, mask_5d = extract_pilot_ls_grid(
        rx_5d,
        pci=pci_t,
        ssb_index=ssb_index,
        pilot_mode=pilot_mode,
        l_max=l_max,
        n_hf=n_hf,
    )

    if normalize == "rms_only":
        # Compute RMS over pilot REs per batch sample (preserves multi-antenna & multi-burst relative scale)
        pilot_power = (h_ls_5d.real.square() + h_ls_5d.imag.square()) * mask_5d.to(dtype=torch.float32)
        num_pilots = mask_5d.sum(dim=(1, 2, 3, 4)).clamp(min=1).to(dtype=torch.float32)
        rms = torch.sqrt(pilot_power.sum(dim=(1, 2, 3, 4)) / num_pilots + float(eps))
        scale_5d = rms.view(batch_size, 1, 1, 1, 1)
    else:
        scale_5d = torch.ones((batch_size, 1, 1, 1, 1), device=dev, dtype=torch.float32)

    h_ls_norm = h_ls_5d / scale_5d

    if input_repr == "zero_filled":
        grid_feat = h_ls_norm
        feat_5d = torch.stack((grid_feat.real, grid_feat.imag), dim=-3)
    else:
        grid_feat = _interpolate_sparse_grid_5d(h_ls_norm, mask_5d, pci_t, pilot_mode)
        if input_repr == "interp_2ch":
            feat_5d = torch.stack((grid_feat.real, grid_feat.imag), dim=-3)
        else:  # interp_mask_3ch
            mask_f = mask_5d.to(dtype=torch.float32)
            feat_5d = torch.stack((grid_feat.real, grid_feat.imag, mask_f), dim=-3)

    # Restore leading dimensions:
    # orig_ndim 2 -> [C, 240, 4]
    # orig_ndim 3 -> [RxAnt, C, 240, 4]
    # orig_ndim 4 -> [B, RxAnt, C, 240, 4]
    # orig_ndim 5 -> [B, K, RxAnt, C, 240, 4]
    if orig_ndim == 2:
        return feat_5d[0, 0, 0], scale_5d[0, 0, 0]
    if orig_ndim == 3:
        return feat_5d[0, 0], scale_5d[0, 0]
    if orig_ndim == 4:
        return feat_5d[:, 0], scale_5d[:, 0]
    return feat_5d, scale_5d


__all__ = [
    "VALID_INPUT_REPRS",
    "VALID_NORMALIZATIONS",
    "VALID_PILOT_MODES",
    "build_model_inputs",
    "extract_pilot_ls_grid",
    "get_pilot_indices",
    "get_pilot_indices_and_symbols",
]
