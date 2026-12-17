"""GPU-native training loss, gradient/activation diagnostics, and paired statistics for SSB CE."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats
import torch
import torch.nn as nn

from src.eval.metrics import _normalize_4d_grid
from src.features.pilots import _normalize_batch_meta, build_model_inputs
from src.models.mlp_mixer import MLPMixerSSBEstimator
from src.standard.sequences import NUM_SSB_SUBCARRIERS, NUM_SSB_SYMBOLS, ssb_re_masks

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
SNR_REGIMES: Tuple[str, ...] = ("all", "low_snr", "mid_snr", "high_snr")
_PBCH_MASK_TABLE_CACHE: Dict[str, torch.Tensor] = {}


def _get_pbch_mask_table(device: torch.device) -> torch.Tensor:
    """Return cached ``[4, 240, 4]`` float32 PBCH masks indexed by ``v = pci % 4``."""
    key = str(device)
    if key not in _PBCH_MASK_TABLE_CACHE:
        masks = [ssb_re_masks(pci=v, device=device)["pbch"].to(dtype=torch.float32) for v in (0, 1, 2, 3)]
        _PBCH_MASK_TABLE_CACHE[key] = torch.stack(masks, dim=0)
    return _PBCH_MASK_TABLE_CACHE[key]


def pbch_linear_nmse_loss(
    h_est: torch.Tensor,
    h_true: torch.Tensor,
    pci: torch.Tensor,
) -> torch.Tensor:
    """Differentiable linear NMSE over the 432 PBCH data REs, averaged across the batch."""
    he_4d, _ = _normalize_4d_grid(h_est, "h_est")
    ht_4d, _ = _normalize_4d_grid(h_true, "h_true")
    if he_4d.shape != ht_4d.shape:
        raise ValueError(f"Shape mismatch: h_est {tuple(he_4d.shape)} vs h_true {tuple(ht_4d.shape)}.")

    dev = he_4d.device
    ht_4d = ht_4d.to(device=dev)
    batch_size = he_4d.shape[0]
    pci_t = _normalize_batch_meta(pci, batch_size, dev, "pci")

    mask = _get_pbch_mask_table(dev)[pci_t % 4].unsqueeze(1)  # [B, 1, 240, 4]
    err = he_4d - ht_4d
    num = ((err.real.square() + err.imag.square()) * mask).sum(dim=(-3, -2, -1)).to(dtype=torch.float32)
    den = (
        ((ht_4d.real.square() + ht_4d.imag.square()) * mask)
        .sum(dim=(-3, -2, -1))
        .to(dtype=torch.float32)
        .clamp(min=1e-12)
    )
    return (num / den).mean()


def model_weight_checksum(model: nn.Module) -> str:
    """Compute a deterministic SHA256 digest over all parameter names and values."""
    digest = hashlib.sha256()
    for name, param in model.named_parameters():
        digest.update(name.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(param.detach().cpu().contiguous().numpy().tobytes())
        digest.update(b"\x00")
    return digest.hexdigest()


def _grad_l2_norm_tensor(params: Sequence[nn.Parameter], device: torch.device) -> torch.Tensor:
    grads = [p.grad.detach().float() for p in params if p.grad is not None]
    if not grads:
        return torch.zeros((), device=device, dtype=torch.float32)
    norms = torch._foreach_norm(grads, 2.0)
    return torch.linalg.vector_norm(torch.stack(norms))


def compute_layer_grad_norms_gpu(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Compute global and grouped L2 grad norms as GPU scalar tensors with zero CPU sync."""
    first_p = next(model.parameters(), None)
    dev = first_p.device if first_p is not None else torch.device("cpu")
    norms: Dict[str, torch.Tensor] = {
        "total": _grad_l2_norm_tensor(list(model.parameters()), dev),
    }
    if hasattr(model, "patch_embed") and isinstance(model.patch_embed, nn.Module):
        norms["patch_embed"] = _grad_l2_norm_tensor(list(model.patch_embed.parameters()), dev)
    if hasattr(model, "blocks") and isinstance(model.blocks, nn.ModuleList):
        for i, block in enumerate(model.blocks):
            if hasattr(block, "token_mlp"):
                norms[f"block_{i}.token_mlp"] = _grad_l2_norm_tensor(list(block.token_mlp.parameters()), dev)
            if hasattr(block, "channel_mlp"):
                norms[f"block_{i}.channel_mlp"] = _grad_l2_norm_tensor(list(block.channel_mlp.parameters()), dev)
    if hasattr(model, "head") and isinstance(model.head, nn.Module):
        norms["head"] = _grad_l2_norm_tensor(list(model.head.parameters()), dev)
    return norms


def compute_layer_grad_norms(model: nn.Module) -> Dict[str, float]:
    """Compute global L2 grad norm ('total') and per-module grouped L2 grad norms."""
    gpu_norms = compute_layer_grad_norms_gpu(model)
    return {k: float(v.item()) for k, v in gpu_norms.items()}


def _mask_nmse_db(
    he_4d: torch.Tensor,
    ht_4d: torch.Tensor,
    mask_2d: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    he_m = he_4d[:, :, mask_2d]
    ht_m = ht_4d[:, :, mask_2d]
    err = he_m - ht_m
    num = (err.real.square() + err.imag.square()).sum(dim=(-2, -1)).to(dtype=torch.float32)
    den = (
        (ht_m.real.square() + ht_m.imag.square())
        .sum(dim=(-2, -1))
        .to(dtype=torch.float32)
        .clamp(min=1e-12)
    )
    lin = num / den
    db = 10.0 * torch.log10(lin.clamp(min=1e-12))
    return lin, db


@torch.no_grad()
def decompose_pbch_estimation_error(
    h_est: torch.Tensor,
    h_true: torch.Tensor,
    h_interp: torch.Tensor,
    pci: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Decompose per-sample PBCH channel estimation error into shrinkage, residual, IQ, and TF slices."""
    he_4d, _ = _normalize_4d_grid(h_est, "h_est")
    ht_4d, _ = _normalize_4d_grid(h_true, "h_true")
    hi_4d, _ = _normalize_4d_grid(h_interp, "h_interp")
    if he_4d.shape != ht_4d.shape or he_4d.shape != hi_4d.shape:
        raise ValueError(
            f"Shape mismatch: h_est {tuple(he_4d.shape)}, h_true {tuple(ht_4d.shape)}, "
            f"h_interp {tuple(hi_4d.shape)}."
        )

    dev = he_4d.device
    ht_4d = ht_4d.to(device=dev)
    hi_4d = hi_4d.to(device=dev)
    batch_size = he_4d.shape[0]
    pci_t = _normalize_batch_meta(pci, batch_size, dev, "pci")

    k_idx = torch.arange(NUM_SSB_SUBCARRIERS, device=dev, dtype=torch.int64).unsqueeze(1)
    l_idx = torch.arange(NUM_SSB_SYMBOLS, device=dev, dtype=torch.int64).unsqueeze(0)
    edge_k = (k_idx < 48) | (k_idx >= 192)
    mid_k = (k_idx >= 48) & (k_idx < 192)

    keys = (
        "nmse_pbch_lin",
        "nmse_pbch_db",
        "shrinkage_rho",
        "residual_energy_ratio",
        "err_real_power_frac",
        "pbch_sym1_nmse_db",
        "pbch_sym2_nmse_db",
        "pbch_sym3_nmse_db",
        "pbch_edge_nmse_db",
        "pbch_mid_nmse_db",
    )
    out = {k: torch.empty((batch_size,), device=dev, dtype=torch.float32) for k in keys}

    v_all = pci_t % 4
    for v in (0, 1, 2, 3):
        sel = torch.nonzero(v_all == v, as_tuple=True)[0]
        if sel.numel() == 0:
            continue
        pbch_mask = ssb_re_masks(pci=v, device=dev)["pbch"]  # [240, 4]
        he_s = he_4d[sel]
        ht_s = ht_4d[sel]
        hi_s = hi_4d[sel]

        lin_all, db_all = _mask_nmse_db(he_s, ht_s, pbch_mask)
        out["nmse_pbch_lin"][sel] = lin_all
        out["nmse_pbch_db"][sel] = db_all

        he_p = he_s[:, :, pbch_mask]
        ht_p = ht_s[:, :, pbch_mask]
        hi_p = hi_s[:, :, pbch_mask]

        inner_re = (he_p.real * ht_p.real + he_p.imag * ht_p.imag).sum(dim=(-2, -1)).to(dtype=torch.float32)
        ht_pow = (ht_p.real.square() + ht_p.imag.square()).sum(dim=(-2, -1)).to(dtype=torch.float32).clamp(min=1e-12)
        out["shrinkage_rho"][sel] = inner_re / ht_pow

        res_est = he_p - hi_p
        res_true = ht_p - hi_p
        res_est_pow = (res_est.real.square() + res_est.imag.square()).sum(dim=(-2, -1)).to(dtype=torch.float32)
        res_true_pow = (
            (res_true.real.square() + res_true.imag.square())
            .sum(dim=(-2, -1))
            .to(dtype=torch.float32)
            .clamp(min=1e-12)
        )
        out["residual_energy_ratio"][sel] = res_est_pow / res_true_pow

        err_p = he_p - ht_p
        err_re_pow = err_p.real.square().sum(dim=(-2, -1)).to(dtype=torch.float32)
        err_tot_pow = (err_p.real.square() + err_p.imag.square()).sum(dim=(-2, -1)).to(dtype=torch.float32).clamp(min=1e-12)
        out["err_real_power_frac"][sel] = err_re_pow / err_tot_pow

        out["pbch_sym1_nmse_db"][sel] = _mask_nmse_db(he_s, ht_s, pbch_mask & (l_idx == 1))[1]
        out["pbch_sym2_nmse_db"][sel] = _mask_nmse_db(he_s, ht_s, pbch_mask & (l_idx == 2))[1]
        out["pbch_sym3_nmse_db"][sel] = _mask_nmse_db(he_s, ht_s, pbch_mask & (l_idx == 3))[1]
        out["pbch_edge_nmse_db"][sel] = _mask_nmse_db(he_s, ht_s, pbch_mask & edge_k)[1]
        out["pbch_mid_nmse_db"][sel] = _mask_nmse_db(he_s, ht_s, pbch_mask & mid_k)[1]

    return out


def paired_nmse_statistics(
    nmse_a_db: Sequence[float],
    nmse_b_db: Sequence[float],
    *,
    seed: int = 42,
    n_boot: int = 2000,
) -> Dict[str, float]:
    """Compute paired difference statistics (diff = nmse_b_db - nmse_a_db; negative => B is better)."""
    a = np.asarray(list(nmse_a_db), dtype=np.float64)
    b = np.asarray(list(nmse_b_db), dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Length mismatch: nmse_a_db {a.shape} vs nmse_b_db {b.shape}.")

    valid = np.isfinite(a) & np.isfinite(b)
    a = a[valid]
    b = b[valid]
    n = int(a.size)
    if n == 0:
        return {
            "n": 0,
            "mean_a_db": float("nan"),
            "mean_b_db": float("nan"),
            "mean_diff_db": float("nan"),
            "median_diff_db": float("nan"),
            "std_diff_db": float("nan"),
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
            "t_stat": float("nan"),
            "t_pvalue": float("nan"),
            "wilcoxon_pvalue": float("nan"),
            "pct_b_better": float("nan"),
        }

    diff = b - a
    mean_diff = float(np.mean(diff))
    median_diff = float(np.median(diff))
    std_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0

    rng = np.random.default_rng(int(seed))
    boot_means = np.empty((int(n_boot),), dtype=np.float64)
    chunk = max(1, min(int(n_boot), max(1, 2_000_000 // max(n, 1))))
    pos = 0
    while pos < int(n_boot):
        cur = min(chunk, int(n_boot) - pos)
        idx = rng.integers(0, n, size=(cur, n))
        boot_means[pos : pos + cur] = diff[idx].mean(axis=1)
        pos += cur
    ci95_lo = float(np.percentile(boot_means, 2.5))
    ci95_hi = float(np.percentile(boot_means, 97.5))

    if n >= 2 and std_diff > 0.0:
        t_res = stats.ttest_rel(b, a)
        t_stat = float(t_res.statistic)
        t_pvalue = float(t_res.pvalue)
    else:
        t_stat = 0.0
        t_pvalue = 1.0

    if np.any(diff != 0.0):
        try:
            w_res = stats.wilcoxon(diff)
            wilcoxon_pvalue = float(w_res.pvalue)
        except ValueError:
            wilcoxon_pvalue = 1.0
    else:
        wilcoxon_pvalue = 1.0

    return {
        "n": n,
        "mean_a_db": float(np.mean(a)),
        "mean_b_db": float(np.mean(b)),
        "mean_diff_db": mean_diff,
        "median_diff_db": median_diff,
        "std_diff_db": std_diff,
        "ci95_lo": ci95_lo,
        "ci95_hi": ci95_hi,
        "t_stat": t_stat,
        "t_pvalue": t_pvalue,
        "wilcoxon_pvalue": wilcoxon_pvalue,
        "pct_b_better": float(100.0 * np.mean(diff < 0.0)),
    }


def _exact_activation_derivative(act: nn.Module, z: torch.Tensor) -> torch.Tensor:
    if isinstance(act, nn.GELU):
        phi_cdf = 0.5 * (1.0 + torch.erf(z * _INV_SQRT2))
        phi_pdf = torch.exp(-0.5 * z.square()) * _INV_SQRT2PI
        return phi_cdf + z * phi_pdf
    if isinstance(act, nn.LeakyReLU):
        slope = float(act.negative_slope)
        return torch.where(z >= 0.0, torch.ones_like(z), torch.full_like(z, slope))
    raise TypeError(f"Unsupported activation module for analytical derivative: {type(act).__name__}")


def _new_act_accum() -> Dict[str, float]:
    return {
        "count": 0,
        "neg_count": 0,
        "deep_neg_count": 0,
        "near_zero_count": 0,
        "pre_sum": 0.0,
        "pre_sq_sum": 0.0,
        "post_sum": 0.0,
        "post_sq_sum": 0.0,
        "neg_pre_sq_sum": 0.0,
        "neg_post_sq_sum": 0.0,
        "deriv_abs_sum": 0.0,
        "deriv_neg_sum": 0.0,
        "vanishing_count": 0,
        "neg_deriv_count": 0,
    }


def _finalize_act_accum(acc: Dict[str, float]) -> Dict[str, float]:
    c = int(acc["count"])
    if c == 0:
        return {
            "count": 0,
            "pre_mean": float("nan"),
            "pre_std": float("nan"),
            "pre_frac_neg": float("nan"),
            "pre_frac_deep_neg": float("nan"),
            "pre_frac_near_zero": float("nan"),
            "post_mean": float("nan"),
            "post_std": float("nan"),
            "neg_energy_retention": float("nan"),
            "eff_deriv_abs_mean": float("nan"),
            "eff_deriv_neg_mean": float("nan"),
            "frac_vanishing_grad": float("nan"),
            "frac_negative_deriv": float("nan"),
        }

    pre_mean = acc["pre_sum"] / c
    pre_var = max(0.0, acc["pre_sq_sum"] / c - pre_mean * pre_mean)
    post_mean = acc["post_sum"] / c
    post_var = max(0.0, acc["post_sq_sum"] / c - post_mean * post_mean)
    neg_c = int(acc["neg_count"])

    return {
        "count": c,
        "pre_mean": float(pre_mean),
        "pre_std": float(math.sqrt(pre_var)),
        "pre_frac_neg": float(neg_c / c),
        "pre_frac_deep_neg": float(acc["deep_neg_count"] / c),
        "pre_frac_near_zero": float(acc["near_zero_count"] / c),
        "post_mean": float(post_mean),
        "post_std": float(math.sqrt(post_var)),
        "neg_energy_retention": float(acc["neg_post_sq_sum"] / max(acc["neg_pre_sq_sum"], 1e-12)) if neg_c > 0 else 0.0,
        "eff_deriv_abs_mean": float(acc["deriv_abs_sum"] / c),
        "eff_deriv_neg_mean": float(acc["deriv_neg_sum"] / neg_c) if neg_c > 0 else float("nan"),
        "frac_vanishing_grad": float(acc["vanishing_count"] / c),
        "frac_negative_deriv": float(acc["neg_deriv_count"] / c),
    }


@torch.no_grad()
def collect_activation_diagnostics(
    model: MLPMixerSSBEstimator,
    rx_all: torch.Tensor,
    pci_all: torch.Tensor,
    ssb_index_all: torch.Tensor,
    snr_db_all: torch.Tensor,
    *,
    pilot_mode: str,
    input_repr: str = "interp_mask_3ch",
    normalize: str = "rms_only",
    batch_size: int = 64,
) -> Dict[str, Any]:
    """Collect stratified pre/post-activation and exact derivative stats across all Mixer blocks."""
    model.eval()
    dev = next(model.parameters()).device
    n_total = int(rx_all.shape[0])

    layer_keys: List[str] = []
    for i in range(len(model.blocks)):
        layer_keys.append(f"layer_{i}.token_mlp")
        layer_keys.append(f"layer_{i}.channel_mlp")

    accums: Dict[str, Dict[str, Dict[str, float]]] = {
        lk: {scope: _new_act_accum() for scope in SNR_REGIMES}
        for lk in layer_keys
    }
    current_snr: Dict[str, torch.Tensor] = {}
    handles: List[Any] = []

    def _make_hook(layer_key: str):
        def _hook(module: nn.Module, args: Tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            z = args[0].detach().to(dtype=torch.float32)
            a = output.detach().to(dtype=torch.float32)
            deriv = _exact_activation_derivative(module, z)

            snr_vec = current_snr["snr_db"]
            if z.shape[0] != snr_vec.shape[0]:
                repeat_factor = z.shape[0] // snr_vec.shape[0]
                snr_vec = snr_vec.repeat_interleave(repeat_factor)

            scope_masks = {
                "all": torch.ones((z.shape[0],), device=z.device, dtype=torch.bool),
                "low_snr": snr_vec <= -2.5,
                "mid_snr": (snr_vec > -2.5) & (snr_vec <= 7.5),
                "high_snr": snr_vec > 7.5,
            }

            for scope, s_mask in scope_masks.items():
                if not bool(s_mask.any().item()):
                    continue
                zs = z[s_mask]
                as_ = a[s_mask]
                ds = deriv[s_mask]
                neg = zs < 0.0

                acc = accums[layer_key][scope]
                acc["count"] += int(zs.numel())
                acc["neg_count"] += int(neg.sum().item())
                acc["deep_neg_count"] += int((zs < -1.5).sum().item())
                acc["near_zero_count"] += int((zs.abs() < 0.5).sum().item())
                acc["pre_sum"] += float(zs.sum().item())
                acc["pre_sq_sum"] += float(zs.square().sum().item())
                acc["post_sum"] += float(as_.sum().item())
                acc["post_sq_sum"] += float(as_.square().sum().item())
                if bool(neg.any().item()):
                    acc["neg_pre_sq_sum"] += float(zs[neg].square().sum().item())
                    acc["neg_post_sq_sum"] += float(as_[neg].square().sum().item())
                    acc["deriv_neg_sum"] += float(ds[neg].sum().item())
                acc["deriv_abs_sum"] += float(ds.abs().sum().item())
                acc["vanishing_count"] += int((ds.abs() < 0.05).sum().item())
                acc["neg_deriv_count"] += int((ds < 0.0).sum().item())

        return _hook

    try:
        for i, block in enumerate(model.blocks):
            handles.append(block.token_mlp.act.register_forward_hook(_make_hook(f"layer_{i}.token_mlp")))
            handles.append(block.channel_mlp.act.register_forward_hook(_make_hook(f"layer_{i}.channel_mlp")))

        for start in range(0, n_total, int(batch_size)):
            end = min(start + int(batch_size), n_total)
            rx_b = rx_all[start:end].to(dev)
            if rx_b.ndim == 5:
                rx_b = rx_b[:, 0]
            pci_b = pci_all[start:end].to(dev)
            ssb_b = ssb_index_all[start:end].to(dev)
            current_snr["snr_db"] = snr_db_all[start:end].to(dev, dtype=torch.float32)

            feat, _ = build_model_inputs(
                rx_b,
                pci=pci_b,
                ssb_index=ssb_b,
                pilot_mode=pilot_mode,
                input_repr=input_repr,
                normalize=normalize,
            )
            _ = model(feat)
    finally:
        for h in handles:
            h.remove()

    return {
        lk: {scope: _finalize_act_accum(acc) for scope, acc in scopes.items()}
        for lk, scopes in accums.items()
    }


__all__ = [
    "SNR_REGIMES",
    "collect_activation_diagnostics",
    "compute_layer_grad_norms",
    "compute_layer_grad_norms_gpu",
    "decompose_pbch_estimation_error",
    "model_weight_checksum",
    "paired_nmse_statistics",
    "pbch_linear_nmse_loss",
]
