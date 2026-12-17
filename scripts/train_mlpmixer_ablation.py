"""CLI entrypoint for controlled Stage 2 MLP-Mixer GELU vs. LeakyReLU(0.125) training."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from src.data.channel import ChannelConfig  # noqa: E402
from src.data.dataset import SSBCachedDataset, verify_no_data_leakage  # noqa: E402
from src.data.hybrid_augmentation import (  # noqa: E402
    HybridTimeDomainTrainDataset,
    TimeDomainOnlineAugmenter,
    generate_fixed_eval_split,
    generate_time_domain_base_bank,
)
from src.eval.diagnostics import (  # noqa: E402
    compute_layer_grad_norms_gpu,
    model_weight_checksum,
    pbch_linear_nmse_loss,
)
from src.eval.metrics import nmse_dmrs_576, nmse_full, nmse_pbch  # noqa: E402
from src.features.pilots import (  # noqa: E402
    VALID_PILOT_MODES,
    _get_static_pilot_data,
    build_model_inputs,
    extract_pilot_ls_grid,
)
import src.models.mlp_mixer  # noqa: F401, E402
from src.models.base import build_model, count_parameters  # noqa: E402
from src.utils.config import load_json_config, save_json_config  # noqa: E402
from src.utils.device import resolve_device  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.seed import set_global_seed  # noqa: E402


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
    if hasattr(obj, "item") and callable(obj.item):
        return _sanitize_for_json(obj.item())
    return obj


def _resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute() or p.exists():
        return p
    candidate = REPO_ROOT / p
    return candidate if candidate.exists() else p


def _compute_step_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr: float,
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(base_lr) * float(step + 1) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return float(base_lr)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return float(min_lr) + 0.5 * (float(base_lr) - float(min_lr)) * (1.0 + math.cos(math.pi * progress))


def _build_interp_lut_1d(mask_1d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute ``(k_left, k_right, alpha)`` of length 240 matching ``_interp_1d_sparse_along_k``."""
    dev = mask_1d.device
    n_k = int(mask_1d.shape[0])
    k_pilots = torch.nonzero(mask_1d, as_tuple=True)[0]
    n_p = int(k_pilots.numel())
    k_grid = torch.arange(n_k, device=dev, dtype=torch.int64)
    if n_p == 0:
        zeros_i = torch.zeros((n_k,), device=dev, dtype=torch.int64)
        zeros_f = torch.zeros((n_k,), device=dev, dtype=torch.float32)
        return zeros_i, zeros_i, zeros_f
    if n_p == 1:
        idx_c = torch.full((n_k,), int(k_pilots[0].item()), device=dev, dtype=torch.int64)
        zeros_f = torch.zeros((n_k,), device=dev, dtype=torch.float32)
        return idx_c, idx_c, zeros_f

    idx_right = torch.searchsorted(k_pilots, k_grid, right=False).clamp(0, n_p - 1)
    idx_left = (idx_right - 1).clamp(0, n_p - 1)
    on_pilot = k_grid == k_pilots[idx_right]
    idx_left = torch.where(on_pilot, idx_right, idx_left)

    k_left = k_pilots[idx_left]
    k_right = k_pilots[idx_right]
    denom = (k_right - k_left).clamp(min=1).to(dtype=torch.float32)
    alpha = (k_grid - k_left).to(dtype=torch.float32) / denom
    return k_left, k_right, alpha


class _FastPrecomputedPilotFeatureBuilder:
    """Zero-CPU-sync GPU feature builder bit-equivalent to ``build_model_inputs`` for fixed base banks."""

    @torch.no_grad()
    def __init__(
        self,
        pci: torch.Tensor,
        ssb_index: torch.Tensor,
        *,
        pilot_mode: str,
        input_repr: str,
        normalize: str,
        l_max: int = 8,
        n_hf: int = 0,
        eps: float = 1e-8,
    ) -> None:
        self.pilot_mode = pilot_mode
        self.input_repr = input_repr
        self.normalize = normalize
        self.eps = float(eps)
        dev = pci.device
        n = int(pci.shape[0])

        # Precompute static conj(pilot_tx) and pilot_mask [N, 1, 240, 4] once per pilot_mode
        ones = torch.ones((n, 1, 240, 4), device=dev, dtype=torch.complex64)
        # Chunk to keep peak temporary memory small
        conj_parts: List[torch.Tensor] = []
        mask_parts: List[torch.Tensor] = []
        chunk = 1024
        for s0 in range(0, n, chunk):
            s1 = min(n, s0 + chunk)
            h_conj, m_b = extract_pilot_ls_grid(
                ones[s0:s1],
                pci=pci[s0:s1],
                ssb_index=ssb_index[s0:s1],
                pilot_mode=pilot_mode,
                l_max=l_max,
                n_hf=n_hf,
            )
            conj_parts.append(h_conj)
            mask_parts.append(m_b)
        self.pilot_conj = torch.cat(conj_parts, dim=0)  # [N, 1, 240, 4] complex64
        self.pilot_mask = torch.cat(mask_parts, dim=0)  # [N, 1, 240, 4] bool
        self.pilot_mask_f = self.pilot_mask.to(dtype=torch.float32)
        self.v_all = (pci % 4).to(dtype=torch.int64)

        # Precompute [4, 240] interpolation tables per symbol for v in (0, 1, 2, 3)
        l_l1, r_l1, a_l1 = [], [], []
        l_l2, r_l2, a_l2 = [], [], []
        l_l0, r_l0, a_l0 = [], [], []
        for v in (0, 1, 2, 3):
            mask_2d = _get_static_pilot_data(v, pilot_mode, dev)["mask_2d"]
            kl1, kr1, al1 = _build_interp_lut_1d(mask_2d[:, 1])
            kl2, kr2, al2 = _build_interp_lut_1d(mask_2d[:, 2])
            kl0, kr0, al0 = _build_interp_lut_1d(mask_2d[:, 0])
            l_l1.append(kl1)
            r_l1.append(kr1)
            a_l1.append(al1)
            l_l2.append(kl2)
            r_l2.append(kr2)
            a_l2.append(al2)
            l_l0.append(kl0)
            r_l0.append(kr0)
            a_l0.append(al0)

        self.kl1 = torch.stack(l_l1, dim=0)  # [4, 240]
        self.kr1 = torch.stack(r_l1, dim=0)
        self.al1 = torch.stack(a_l1, dim=0)
        self.kl2 = torch.stack(l_l2, dim=0)
        self.kr2 = torch.stack(r_l2, dim=0)
        self.al2 = torch.stack(a_l2, dim=0)
        self.kl0 = torch.stack(l_l0, dim=0)
        self.kr0 = torch.stack(r_l0, dim=0)
        self.al0 = torch.stack(a_l0, dim=0)

    @staticmethod
    def _gather_interp(vals_1d: torch.Tensor, kl: torch.Tensor, kr: torch.Tensor, al: torch.Tensor) -> torch.Tensor:
        # vals_1d: [B, Rx, 240], kl/kr/al: [B, 1, 240]
        if vals_1d.shape[1] != 1:
            kl = kl.expand(-1, vals_1d.shape[1], -1)
            kr = kr.expand(-1, vals_1d.shape[1], -1)
        vl = torch.gather(vals_1d, dim=-1, index=kl)
        vr = torch.gather(vals_1d, dim=-1, index=kr)
        return vl + al * (vr - vl)

    @torch.no_grad()
    def build(self, rx: torch.Tensor, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Build ``(features [B, Rx, C, 240, 4], scale [B, 1, 1, 1])`` with zero CPU sync."""
        p_conj = self.pilot_conj[indices]  # [B, 1, 240, 4]
        mask = self.pilot_mask[indices]
        mask_f = self.pilot_mask_f[indices]
        if rx.shape[1] != 1:
            mask = mask.expand_as(rx)
            mask_f = mask_f.expand_as(rx)

        h_ls = rx.to(dtype=torch.complex64) * p_conj

        if self.normalize == "rms_only":
            pilot_power = (h_ls.real.square() + h_ls.imag.square()) * mask_f
            num_pilots = mask_f.sum(dim=(1, 2, 3)).clamp(min=1.0)
            rms = torch.sqrt(pilot_power.sum(dim=(1, 2, 3)) / num_pilots + self.eps)
            scale = rms.view(-1, 1, 1, 1)
        else:
            scale = torch.ones((rx.shape[0], 1, 1, 1), device=rx.device, dtype=torch.float32)

        h_ls_norm = h_ls / scale

        if self.input_repr == "zero_filled":
            grid_feat = h_ls_norm
            feat = torch.stack((grid_feat.real, grid_feat.imag), dim=-3)
            return feat, scale

        v_b = self.v_all[indices]
        kl1 = self.kl1[v_b].unsqueeze(1)
        kr1 = self.kr1[v_b].unsqueeze(1)
        al1 = self.al1[v_b].unsqueeze(1)
        kl2 = self.kl2[v_b].unsqueeze(1)
        kr2 = self.kr2[v_b].unsqueeze(1)
        al2 = self.al2[v_b].unsqueeze(1)

        out_l1 = self._gather_interp(h_ls_norm[..., 1], kl1, kr1, al1)
        out_l3 = self._gather_interp(h_ls_norm[..., 3], kl1, kr1, al1)
        out_l2 = self._gather_interp(h_ls_norm[..., 2], kl2, kr2, al2)
        if self.pilot_mode == "dmrs_only":
            out_l2 = out_l2.clone()
            out_l2[..., 48:192] = 0.5 * (out_l1[..., 48:192] + out_l3[..., 48:192])

        if self.pilot_mode == "dmrs_pss_sss":
            kl0 = self.kl0[v_b].unsqueeze(1)
            kr0 = self.kr0[v_b].unsqueeze(1)
            al0 = self.al0[v_b].unsqueeze(1)
            out_l0 = self._gather_interp(h_ls_norm[..., 0], kl0, kr0, al0).clone()
            out_l0[..., :56] = out_l1[..., :56]
            out_l0[..., 183:] = out_l1[..., 183:]
        else:
            out_l0 = out_l1

        grid_feat = torch.stack((out_l0, out_l1, out_l2, out_l3), dim=-1)
        grid_feat = torch.where(mask, h_ls_norm, grid_feat)

        if self.input_repr == "interp_2ch":
            feat = torch.stack((grid_feat.real, grid_feat.imag), dim=-3)
        else:
            feat = torch.stack((grid_feat.real, grid_feat.imag, mask_f), dim=-3)
        return feat, scale


@torch.no_grad()
def _precompute_val_tensors(
    val_ds: SSBCachedDataset,
    *,
    pilot_mode: str,
    input_repr: str,
    normalize: str,
    batch_size: int,
) -> Dict[str, torch.Tensor]:
    """Precompute fixed validation features once per pilot_mode on GPU."""
    feat_parts: List[torch.Tensor] = []
    scale_parts: List[torch.Tensor] = []
    ht_parts: List[torch.Tensor] = []
    pci_parts: List[torch.Tensor] = []
    snr_parts: List[torch.Tensor] = []

    for batch in val_ds.iter_batches(batch_size, shuffle=False):
        rx_ssb = batch.rx[:, 0]
        feat, scale = build_model_inputs(
            rx_ssb,
            pci=batch.pci,
            ssb_index=batch.ssb_index,
            pilot_mode=pilot_mode,
            input_repr=input_repr,
            normalize=normalize,
        )
        feat_parts.append(feat)
        scale_parts.append(scale)
        ht_parts.append(batch.h_true[:, 0])
        pci_parts.append(batch.pci)
        snr_parts.append(batch.snr_db)

    return {
        "feat": torch.cat(feat_parts, dim=0),
        "scale": torch.cat(scale_parts, dim=0),
        "h_true": torch.cat(ht_parts, dim=0),
        "pci": torch.cat(pci_parts, dim=0),
        "snr_db": torch.cat(snr_parts, dim=0),
    }


@torch.no_grad()
def _evaluate_validation_cached(
    model: torch.nn.Module,
    val_cache: Dict[str, torch.Tensor],
    *,
    batch_size: int = 256,
) -> Dict[str, float]:
    model.eval()
    feat_all = val_cache["feat"]
    scale_all = val_cache["scale"]
    ht_all = val_cache["h_true"]
    pci_all = val_cache["pci"]
    snr_t = val_cache["snr_db"]
    n = int(feat_all.shape[0])

    pbch_lin_all: List[torch.Tensor] = []
    pbch_db_all: List[torch.Tensor] = []
    dmrs_db_all: List[torch.Tensor] = []
    full_db_all: List[torch.Tensor] = []

    for s0 in range(0, n, batch_size):
        s1 = min(n, s0 + batch_size)
        h_est = model.predict_complex(feat_all[s0:s1], scale=scale_all[s0:s1])
        ht_b = ht_all[s0:s1]
        pci_b = pci_all[s0:s1]
        p_lin, p_db = nmse_pbch(h_est, ht_b, pci=pci_b)
        _, d_db = nmse_dmrs_576(h_est, ht_b)
        _, f_db = nmse_full(h_est, ht_b)

        pbch_lin_all.append(p_lin)
        pbch_db_all.append(p_db)
        dmrs_db_all.append(d_db)
        full_db_all.append(f_db)

    p_lin_t = torch.cat(pbch_lin_all, dim=0)
    p_db_t = torch.cat(pbch_db_all, dim=0)
    d_db_t = torch.cat(dmrs_db_all, dim=0)
    f_db_t = torch.cat(full_db_all, dim=0)

    low_mask = snr_t <= -2.5
    high_mask = snr_t >= 10.0

    return {
        "val_nmse_pbch_lin": float(p_lin_t.mean().item()),
        "val_nmse_pbch_db": float(p_db_t.mean().item()),
        "val_nmse_dmrs_db": float(d_db_t.mean().item()),
        "val_nmse_full_db": float(f_db_t.mean().item()),
        "val_low_snr_pbch_db": float(p_db_t[low_mask].mean().item()) if bool(low_mask.any().item()) else float("nan"),
        "val_high_snr_pbch_db": float(p_db_t[high_mask].mean().item()) if bool(high_mask.any().item()) else float("nan"),
    }


def _load_realization_ids(path: Path) -> torch.Tensor:
    data = torch.load(path, map_location="cpu", weights_only=False)
    return data["realization_id"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Controlled Stage 2 MLP-Mixer GELU vs. LeakyReLU(0.125) training ablation."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/exp_mlpmixer_gelu_vs_leakyrelu.json",
        help="Path to experiment JSON config.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override training batch size.")
    parser.add_argument("--num-train-base", type=int, default=None, help="Override train base bank size.")
    parser.add_argument("--num-val", type=int, default=None, help="Override validation split size.")
    parser.add_argument("--num-test", type=int, default=None, help="Override test split size.")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Override checkpoint directory.")
    parser.add_argument("--train-base-path", type=str, default=None, help="Override train base .pt path.")
    parser.add_argument("--val-path", type=str, default=None, help="Override val .pt path.")
    parser.add_argument("--test-path", type=str, default=None, help="Override test .pt path.")
    parser.add_argument("--force-generate", action="store_true", help="Regenerate cached datasets even if present.")
    parser.add_argument("--generate-only", action="store_true", help="Only generate/verify datasets and exit.")
    parser.add_argument(
        "--pilot-modes",
        type=str,
        default=None,
        help="Comma-separated pilot modes override (e.g. 'dmrs_only,dmrs_sss').",
    )
    parser.add_argument("--device", type=str, default=None, help="Compute device override ('auto', 'cuda:0', 'cpu').")
    parser.add_argument("--seed", type=int, default=None, help="Global RNG seed override.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logger = get_logger("nr_ics.scripts.train_mlpmixer_ablation")

    cfg = load_json_config(_resolve_path(args.config))
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    dev_str = resolve_device(args.device if args.device is not None else cfg.get("device", "auto"))
    dev = torch.device(dev_str)
    set_global_seed(seed)

    ds_cfg = cfg["dataset"]
    feat_cfg = cfg["features"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    train_base_path = Path(args.train_base_path or ds_cfg["train_base_path"])
    val_path = Path(args.val_path or ds_cfg["val_path"])
    test_path = Path(args.test_path or ds_cfg["test_path"])
    num_train_base = int(args.num_train_base if args.num_train_base is not None else ds_cfg["num_train_base"])
    num_val = int(args.num_val if args.num_val is not None else ds_cfg["num_val"])
    num_test = int(args.num_test if args.num_test is not None else ds_cfg["num_test"])
    gen_batch_size = int(ds_cfg.get("gen_batch_size", 64))
    enable_random_phase = bool(ds_cfg.get("enable_random_phase", True))

    ch_cfg_path = _resolve_path(cfg["channel_config"])
    ch_cfg = ChannelConfig.from_json(ch_cfg_path)

    # Step 1: Dataset preparation + zero-leakage verification
    if args.force_generate or not train_base_path.is_file():
        logger.info("Generating train base bank (%d realizations) -> %s", num_train_base, train_base_path)
        generate_time_domain_base_bank(
            ch_cfg,
            num_realizations=num_train_base,
            batch_size=min(gen_batch_size, num_train_base),
            output_path=train_base_path,
            seed=seed,
            device=dev_str,
        )
    if args.force_generate or not val_path.is_file():
        logger.info("Generating val split (%d realizations) -> %s", num_val, val_path)
        generate_fixed_eval_split(
            ch_cfg,
            split="val",
            num_realizations=num_val,
            batch_size=min(gen_batch_size, num_val),
            output_path=val_path,
            seed=seed,
            device=dev_str,
        )
    if args.force_generate or not test_path.is_file():
        logger.info("Generating test split (%d realizations) -> %s", num_test, test_path)
        generate_fixed_eval_split(
            ch_cfg,
            split="test",
            num_realizations=num_test,
            batch_size=min(gen_batch_size, num_test),
            output_path=test_path,
            seed=seed,
            device=dev_str,
        )

    train_rids = _load_realization_ids(train_base_path)
    val_rids = _load_realization_ids(val_path)
    test_rids = _load_realization_ids(test_path)
    verify_no_data_leakage(train_rids, val_rids, test_rids)
    logger.info(
        "Dataset ready & zero-leakage verified: train_base=%d, val=%d, test=%d",
        int(train_rids.numel()),
        int(val_rids.numel()),
        int(test_rids.numel()),
    )

    if args.generate_only:
        return 0

    pilot_modes: Sequence[str]
    if args.pilot_modes is not None:
        pilot_modes = [m.strip() for m in args.pilot_modes.split(",") if m.strip()]
    else:
        pilot_modes = list(feat_cfg["pilot_modes"])
    for pm in pilot_modes:
        if pm not in VALID_PILOT_MODES:
            raise ValueError(f"Invalid pilot_mode {pm!r}; expected one of {VALID_PILOT_MODES}.")

    input_repr = str(feat_cfg["input_repr"])
    normalize = str(feat_cfg["normalize"])

    epochs = int(args.epochs if args.epochs is not None else train_cfg["epochs"])
    batch_size = int(args.batch_size if args.batch_size is not None else train_cfg["batch_size"])
    lr = float(train_cfg["lr"])
    min_lr = float(train_cfg["min_lr"])
    warmup_epochs = int(train_cfg["warmup_epochs"])
    weight_decay = float(train_cfg["weight_decay"])
    betas = tuple(float(b) for b in train_cfg["betas"])
    grad_clip_norm = float(train_cfg["grad_clip_norm"])
    ckpt_root = Path(args.checkpoint_dir or train_cfg["checkpoint_dir"])
    ckpt_root.mkdir(parents=True, exist_ok=True)

    train_ds = HybridTimeDomainTrainDataset(train_base_path, device=dev_str)
    val_ds = SSBCachedDataset(val_path, split="val", device=dev_str)
    augmenter = TimeDomainOnlineAugmenter.from_channel_config(
        ch_cfg,
        train_ds.meta,
        enable_random_phase=enable_random_phase,
        device=dev_str,
    )

    steps_per_epoch = max(1, len(train_ds) // batch_size)
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = min(total_steps, warmup_epochs * steps_per_epoch)
    drop_last = len(train_ds) >= batch_size

    runs_summary: List[Dict[str, Any]] = []

    for pilot_mode in pilot_modes:
        fast_feat = _FastPrecomputedPilotFeatureBuilder(
            train_ds.pci,
            train_ds.ssb_index,
            pilot_mode=pilot_mode,
            input_repr=input_repr,
            normalize=normalize,
            l_max=int(train_ds.meta.get("l_max_ssb", 8)),
            n_hf=int(train_ds.meta.get("n_hf", 0)),
        )
        val_cache = _precompute_val_tensors(
            val_ds,
            pilot_mode=pilot_mode,
            input_repr=input_repr,
            normalize=normalize,
            batch_size=max(batch_size, 256),
        )
        for variant in model_cfg["variants"]:
            tag = str(variant["tag"])
            run_name = f"{pilot_mode}_{tag}"
            run_dir = ckpt_root / run_name
            run_dir.mkdir(parents=True, exist_ok=True)

            model_kwargs: Dict[str, Any] = {
                "in_channels": int(model_cfg["in_channels"]),
                "out_channels": int(model_cfg["out_channels"]),
                "grid_shape": tuple(int(x) for x in model_cfg["grid_shape"]),
                "patch_size": tuple(int(x) for x in model_cfg["patch_size"]),
                "num_layers": int(model_cfg["num_layers"]),
                "hidden_dim": int(model_cfg["hidden_dim"]),
                "tokens_mlp_dim": int(model_cfg["tokens_mlp_dim"]),
                "channels_mlp_dim": int(model_cfg["channels_mlp_dim"]),
                "activation": str(variant["activation"]),
                "negative_slope": float(variant.get("negative_slope", 0.125)),
                "dropout": float(model_cfg["dropout"]),
                "global_residual": bool(model_cfg["global_residual"]),
            }

            set_global_seed(seed)
            model = build_model(str(model_cfg["name"]), **model_kwargs).to(dev)
            init_checksum = model_weight_checksum(model)
            n_params = count_parameters(model, trainable_only=True)
            logger.info(
                "Starting run=%s | params=%d | init_checksum=%s",
                run_name,
                n_params,
                init_checksum[:16],
            )

            opt_kwargs: Dict[str, Any] = {
                "lr": lr,
                "betas": betas,
                "weight_decay": weight_decay,
            }
            if dev.type == "cuda":
                opt_kwargs["fused"] = True
            optimizer = torch.optim.AdamW(model.parameters(), **opt_kwargs)

            history: List[Dict[str, Any]] = []
            best_val_lin = float("inf")
            best_val_db = float("inf")
            best_epoch = -1
            global_step = 0
            t_start = time.perf_counter()

            for epoch in range(epochs):
                model.train()
                loss_sum_gpu = torch.zeros((), device=dev, dtype=torch.float32)
                n_steps = 0
                n_grad_samples = 0
                grad_sums_gpu: Dict[str, torch.Tensor] = {}

                for batch in train_ds.iter_augmented_batches(
                    batch_size,
                    augmenter,
                    epoch=epoch,
                    seed=seed,
                    shuffle=True,
                    drop_last=drop_last,
                    include_channel_model=False,
                ):
                    cur_lr = _compute_step_lr(global_step, total_steps, warmup_steps, lr, min_lr)
                    for pg in optimizer.param_groups:
                        pg["lr"] = cur_lr

                    optimizer.zero_grad(set_to_none=True)
                    features, scale = fast_feat.build(batch["rx"], batch["indices"])
                    h_est = model.predict_complex(features, scale=scale)
                    loss = pbch_linear_nmse_loss(h_est, batch["h_true"], pci=batch["pci"])
                    loss.backward()

                    if n_steps % 10 == 0:
                        step_grads = compute_layer_grad_norms_gpu(model)
                        for k_g, v_g in step_grads.items():
                            if k_g in grad_sums_gpu:
                                grad_sums_gpu[k_g] = grad_sums_gpu[k_g] + v_g
                            else:
                                grad_sums_gpu[k_g] = v_g.clone()
                        n_grad_samples += 1

                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    optimizer.step()

                    loss_sum_gpu = loss_sum_gpu + loss.detach()
                    n_steps += 1
                    global_step += 1

                train_loss = float(loss_sum_gpu.item()) / max(1, n_steps)
                avg_grads = {k_g: float(v_g.item()) / max(1, n_grad_samples) for k_g, v_g in grad_sums_gpu.items()}

                val_metrics = _evaluate_validation_cached(
                    model,
                    val_cache,
                    batch_size=max(batch_size, 256),
                )

                epoch_rec: Dict[str, Any] = {
                    "epoch": epoch,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "train_loss": train_loss,
                    **val_metrics,
                    "grad_norms": avg_grads,
                }
                history.append(epoch_rec)

                if val_metrics["val_nmse_pbch_lin"] < best_val_lin:
                    best_val_lin = float(val_metrics["val_nmse_pbch_lin"])
                    best_val_db = float(val_metrics["val_nmse_pbch_db"])
                    best_epoch = epoch
                    best_payload = {
                        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "model_config": model_kwargs,
                        "pilot_mode": pilot_mode,
                        "variant": dict(variant),
                        "input_repr": input_repr,
                        "normalize": normalize,
                        "best_epoch": best_epoch,
                        "best_val_nmse_pbch_lin": best_val_lin,
                        "best_val_nmse_pbch_db": best_val_db,
                        "init_checksum": init_checksum,
                        "seed": seed,
                        "channel_config": ch_cfg.to_dict(),
                    }
                    torch.save(best_payload, run_dir / "best.pt")

                if (epoch + 1) == epochs or (epoch + 1) % max(1, epochs // 10) == 0:
                    logger.info(
                        "[%s] epoch %d/%d | train_lin=%.5f | val_pbch=%.3f dB | best=%.3f dB (ep %d)",
                        run_name,
                        epoch + 1,
                        epochs,
                        train_loss,
                        val_metrics["val_nmse_pbch_db"],
                        best_val_db,
                        best_epoch,
                    )

            elapsed_s = time.perf_counter() - t_start
            last_payload = {
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "model_config": model_kwargs,
                "pilot_mode": pilot_mode,
                "variant": dict(variant),
                "input_repr": input_repr,
                "normalize": normalize,
                "best_epoch": best_epoch,
                "best_val_nmse_pbch_lin": best_val_lin,
                "best_val_nmse_pbch_db": best_val_db,
                "init_checksum": init_checksum,
                "seed": seed,
                "channel_config": ch_cfg.to_dict(),
            }
            torch.save(last_payload, run_dir / "last.pt")
            save_json_config(
                _sanitize_for_json({"run_name": run_name, "history": history}),
                run_dir / "history.json",
            )

            runs_summary.append(
                {
                    "run_name": run_name,
                    "pilot_mode": pilot_mode,
                    "tag": tag,
                    "activation": str(variant["activation"]),
                    "negative_slope": float(variant.get("negative_slope", 0.125)),
                    "num_params": n_params,
                    "init_checksum": init_checksum,
                    "best_epoch": best_epoch,
                    "best_val_nmse_pbch_lin": best_val_lin,
                    "best_val_nmse_pbch_db": best_val_db,
                    "final_val_nmse_pbch_db": float(history[-1]["val_nmse_pbch_db"]),
                    "elapsed_sec": elapsed_s,
                    "checkpoint_best": str(run_dir / "best.pt"),
                    "history_path": str(run_dir / "history.json"),
                }
            )

    summary_out = {
        "experiment_name": cfg.get("experiment_name", "mlpmixer_gelu_vs_leakyrelu"),
        "seed": seed,
        "device": dev_str,
        "epochs": epochs,
        "batch_size": batch_size,
        "runs": runs_summary,
    }
    save_json_config(_sanitize_for_json(summary_out), ckpt_root / "training_summary.json")

    logger.info("=== Training Summary ===")
    for r in runs_summary:
        logger.info(
            "%-28s | best_ep=%3d | best_val_pbch=%.3f dB | checksum=%s | %.1fs",
            r["run_name"],
            r["best_epoch"],
            r["best_val_nmse_pbch_db"],
            r["init_checksum"][:12],
            r["elapsed_sec"],
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
