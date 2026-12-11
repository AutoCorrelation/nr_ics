"""run_08_wide_dump_aware_benchmark: CE-ViT v2 Wide Multi-Profile + Dump-Aware Benchmark.

Implements Experiment 08 in ``results/run_08_wide_dump_aware/`` (or ``--out-dir``):

  - **Stage 0 — Zero-Leakage Static Mixed Cache (20% Clean + 80% Dump-Aware)**:
      - Base HDF5: ``results/run_02/dataset_master.h5`` (10-Profile 3GPP TDL+CDL A~E,
        10~1000 ns, 0~400 Hz, -15~25 dB, 16k train / 2k val / 2k test, ``target_burst_idx=-1``).
      - Deterministic split RNG (``seed + {train:101, val:202, test:303}``) ensures all 3
        models observe the exact same per-sample clean/impaired decision (20% clean / 80%
        ``apply_dump_aware_impairments(..., mode="train")``) and exact same impairment draws.
      - ``norm_state`` is estimated strictly from noisy pilots (``rx_eff``) and applied to
        ``h_eff`` (zero data leakage). Cache is built on demand per model and freed after
        training to keep host RAM low.

  - **Stage 1 — Train 3 CE-ViT v2 Models (GPU VRAM-Resident Batching, ``--resume``)**:
      1. ``cevit_v2_zf_blind``: ``input_repr="zero_filled"``, ``norm_mode="blind_align"``
      2. ``cevit_v2_zf_rms``: ``input_repr="zero_filled"``, ``norm_mode="rms_only"``
      3. ``cevit_v2_interp_blind``: ``input_repr="interp_mask_3ch"``, ``norm_mode="blind_align"``
      All share the finalized ``CE-ViT v2`` architecture:
      ``patch_size=(8, 4), num_layers=4, output_mode="pbch_dmrs_576", use_cls_token=False, num_registers=4, cls_aux_dim=0``
      with ``masked_pbch_mse_loss`` (432 PBCH REs), ``AdamW(lr=1e-3, weight_decay=1e-4)``,
      and ``CosineAnnealingLR(T_max=epochs, eta_min=1e-6)``.

  - **Stage 2 — Reused Read-Only Reference Champions & Classical Bounds**:
      - ``run07b_cdlc_L4_reg4`` (``results/run_07_cevit_arch/8x4_L4_reg4/best.pt``)
      - ``run05_pm_posO_aware`` (``results/run_05_dump_aware/patch_mixer_posO_aware/best.pt``)
      - ``LS + 2D Interp (398 RE)`` (Upper Bound)
      - ``Empirical Oracle LMMSE (398 RE)`` (Lower Bound, leak-free per-regime train cov)

  - **Stage 3 — Unified 5-Domain Synthetic + 2 Real NRdump Suites**:
      - 5 Synthetic Regimes: ``Clean_10Prof``, ``Veh_120kmh``, ``Ped_3kmh``, ``Dump_Like``,
        ``CDLC_CFO_STO``.
      - Real ``NRdump`` Suite 1: 26-Window Overall + Per-Operator (``LGU/SKT/KT``) DD-NMSE,
        EVM (%), CRC-24C.
      - Real ``NRdump`` Suite 2: Shared-Sync AWGN Noise-Loading Sweep (``-10,-5,0,5,10`` dB,
        repeats=3).

  - **Stage 4 — 9 Summary Artifacts under ``<out_dir>/ablation_summary/``**.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import _load_test_samples
from scripts.run_06_cdlc_ood_benchmark import (
    CLS_LS,
    CLS_ORACLE,
    DEFAULT_NRDUMP_ROOT,
    DEFAULT_RUN01_H5,
    DEFAULT_RUN02_H5,
    DEFAULT_RUN02_VEH_H5,
    PILOT_MODE,
    _aggregate_nmse_by_estimator,
    _build_dump_like_oracle_lookup,
    _build_train_empirical_cov_bank,
    _fmt,
    _fmt_int,
    _fmt_mflops,
    _fmt_signed,
    _import_nrdump_dd,
    _load_cdlc_cfo_sto_lookup,
    _load_dl_model_and_estimator,
    _make_emp_oracle_estimator,
    _make_ls_estimator,
    _profile_model_both_devices,
)
from scripts.train_kd import _pbch_mask_for_pci, resolve_device, set_seed
from src.data.dataset import SSBChannelDataset
from src.eval.evaluator import EstimatorFn, evaluate_nrdump, evaluate_synthetic
from src.features.dump_aware import apply_dump_aware_impairments, build_dump_like_samples
from src.features.multiburst import (
    build_multiburst_features,
    complex_grid_to_two_channel,
)
from src.features.pilots import validate_input_repr
from src.features.preprocessing import (
    normalize,
    resolve_target_burst_idx,
)
from src.models.factory import build_model, count_parameters
from src.models.kd_loss import masked_pbch_mse_loss
from src.standard.sequences import SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS

RUN08_SEED: int = 20261208
DUMP_LIKE_SEED: int = 20261205
TARGET_BURST_IDX: int = -1
IN_CHANNELS: int = 3
CLEAN_RATIO: float = 0.20
_EPS: float = 1e-12

DEFAULT_OUT_DIR: str = "results/run_08_wide_dump_aware"
DEFAULT_PED_H5: str = "results/run_02/test_slice_ped_3kmh.h5"
DEFAULT_CDLC_H5: str = "results/run_06_cdlc_ood/dataset_cdlc.h5"
DEFAULT_CKPT_RUN07B: str = "results/run_07_cevit_arch/8x4_L4_reg4/best.pt"
DEFAULT_CKPT_RUN05: str = "results/run_05_dump_aware/patch_mixer_posO_aware/best.pt"

REGIME_KEYS: tuple[str, ...] = (
    "Clean_10Prof",
    "Veh_120kmh",
    "Ped_3kmh",
    "Dump_Like",
    "CDLC_CFO_STO",
)
REGIME_LABELS: dict[str, str] = {
    "Clean_10Prof": "Clean 10-Profile",
    "Veh_120kmh": "Veh 120 km/h",
    "Ped_3kmh": "Ped 3 km/h",
    "Dump_Like": "Dump-Like",
    "CDLC_CFO_STO": "CDL-C CFO/STO",
}


@dataclass(frozen=True)
class Run08ModelSpec:
    run_name: str
    display_label: str
    short_label: str
    input_repr: str
    norm_mode: str
    seed_offset: int
    patch_size: tuple[int, int] = (8, 4)
    num_layers: int = 4
    output_mode: str = "pbch_dmrs_576"
    use_cls_token: bool = False
    num_registers: int = 4
    cls_aux_dim: int = 0

    def model_kwargs(self) -> dict[str, Any]:
        return {
            "patch_size": tuple(self.patch_size),
            "num_layers": int(self.num_layers),
            "output_mode": self.output_mode,
            "use_cls_token": bool(self.use_cls_token),
            "num_registers": int(self.num_registers),
            "cls_aux_dim": int(self.cls_aux_dim),
        }


RUN08_SPECS: tuple[Run08ModelSpec, ...] = (
    Run08ModelSpec(
        run_name="cevit_v2_zf_blind",
        display_label="CE-ViT v2 (ZF, Blind)",
        short_label="v2 ZF+Blind",
        input_repr="zero_filled",
        norm_mode="blind_align",
        seed_offset=1,
    ),
    Run08ModelSpec(
        run_name="cevit_v2_zf_rms",
        display_label="CE-ViT v2 (ZF, RMS)",
        short_label="v2 ZF+RMS",
        input_repr="zero_filled",
        norm_mode="rms_only",
        seed_offset=2,
    ),
    Run08ModelSpec(
        run_name="cevit_v2_interp_blind",
        display_label="CE-ViT v2 (Interp, Blind)",
        short_label="v2 Interp+Blind",
        input_repr="interp_mask_3ch",
        norm_mode="blind_align",
        seed_offset=3,
    ),
)

REUSED_NAMES: tuple[tuple[str, str, str], ...] = (
    ("run07b_cdlc_L4_reg4", "run07b L4+Reg4 (CDL-C)", "07b L4+Reg4"),
    ("run05_pm_posO_aware", "run05 PM posO Aware", "05 PM Aware"),
)


# ---------------------------------------------------------------------------
# Stage 0: Zero-Leakage Static Mixed Cache (20% Clean + 80% Dump-Aware)
# ---------------------------------------------------------------------------
def build_mixed_dump_aware_split_tensors(
    h5_path: Path,
    split: str,
    input_repr: str,
    norm_mode: str,
    clean_ratio: float = CLEAN_RATIO,
    seed: int = RUN08_SEED,
    pilot_mode: str = PILOT_MODE,
    target_burst_idx: int = TARGET_BURST_IDX,
) -> dict[str, torch.Tensor]:
    """Build deterministic 20% Clean + 80% Dump-Aware ``single_ssb`` tensors for a split.

    Uses ``rng = np.random.default_rng(int(seed) + split_offset)`` (``train: 101``,
    ``val: 202``, ``test: 303``) so every ``(input_repr, norm_mode)`` configuration
    receives the exact same per-sample clean/impaired decision and exact same
    ``apply_dump_aware_impairments(rx_clean, h_clean, rng, mode="train")`` draws.
    ``norm_state`` is estimated strictly from noisy pilots (``rx_eff``) and applied
    to ``h_eff`` (zero data leakage).
    """
    dataset_path = Path(h5_path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset HDF5 file not found: {dataset_path}")

    repr_mode = validate_input_repr(input_repr)
    with h5py.File(dataset_path, "r") as h5f:
        num_bursts = int(h5f["rx"].shape[1])
    resolved_burst_idx = resolve_target_burst_idx(num_bursts, target_burst_idx)

    split_offset = {"train": 101, "val": 202, "test": 303}.get(split, 404)
    rng = np.random.default_rng(int(seed) + split_offset)

    base = SSBChannelDataset(
        hdf5_path=dataset_path,
        split=split,
        mode="single_ssb",
        burst_index=resolved_burst_idx,
        load_in_memory=True,
    )
    try:
        n_samples = len(base)
        if n_samples == 0:
            raise ValueError(f"Split '{split}' is empty in {dataset_path}")

        x_arr: np.ndarray | None = None
        y_arr: np.ndarray | None = None
        scales = np.empty((n_samples,), dtype=np.float32)
        pbch_masks = np.empty(
            (n_samples, 1, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=np.float32
        )
        mask_cache: dict[int, np.ndarray] = {}

        for idx in range(n_samples):
            sample = base[idx]
            pci = int(sample["pci"])
            ssb_index = int(sample["ssb_index"])
            rx_clean = sample["rx"].numpy()
            h_clean = sample["h_true"].numpy()

            if float(rng.random()) < float(clean_ratio):
                rx_eff_np = np.asarray(rx_clean, dtype=np.complex128)
                h_eff_np = np.asarray(h_clean, dtype=np.complex128)
            else:
                rx_imp, h_imp, _imp_meta = apply_dump_aware_impairments(
                    rx_clean, h_clean, rng, mode="train"
                )
                rx_eff_np = np.asarray(rx_imp, dtype=np.complex128)
                h_eff_np = np.asarray(h_imp, dtype=np.complex128)

            if h_eff_np.ndim == 3:
                h_eff_ref = h_eff_np[
                    resolve_target_burst_idx(h_eff_np.shape[0], target_burst_idx)
                ]
            else:
                h_eff_ref = h_eff_np

            feats = build_multiburst_features(
                rx_grid=rx_eff_np,
                pci=pci,
                ssb_index=ssb_index,
                h_true=None,
                pilot_mode=pilot_mode,
                norm_mode=norm_mode,
                temporal_mode="single_ssb",
                target_burst_idx=target_burst_idx,
                include_conjugate_diff=False,
                input_repr=repr_mode,
            )
            norm_state = feats["norm_state"]
            h_norm, _ = normalize(
                h_eff_ref,
                pci=pci,
                pilot_mode=pilot_mode,
                norm_mode=norm_mode,
                state=norm_state,
            )

            xc = np.ascontiguousarray(feats["concat"], dtype=np.float32)
            yc = np.ascontiguousarray(
                complex_grid_to_two_channel(h_norm), dtype=np.float32
            )
            if x_arr is None:
                x_arr = np.empty((n_samples, *xc.shape), dtype=np.float32)
                y_arr = np.empty((n_samples, *yc.shape), dtype=np.float32)
            x_arr[idx] = xc
            y_arr[idx] = yc
            scales[idx] = float(norm_state.scale)
            pbch_masks[idx] = _pbch_mask_for_pci(pci, mask_cache)

        assert x_arr is not None and y_arr is not None
        return {
            "x": torch.from_numpy(x_arr),
            "y": torch.from_numpy(y_arr),
            "scales": torch.from_numpy(scales),
            "pbch_mask": torch.from_numpy(pbch_masks),
        }
    finally:
        base.close()


# ---------------------------------------------------------------------------
# Stage 1: GPU VRAM-Resident Training for CE-ViT v2
# ---------------------------------------------------------------------------
def _evaluate_val_tensors(
    model: torch.nn.Module,
    va_x: torch.Tensor,
    va_y: torch.Tensor,
    va_pbch_mask: torch.Tensor,
    batch_size: int = 512,
) -> dict[str, float]:
    model.eval()
    n_val = int(va_x.shape[0])
    dev = va_x.device
    loss_sum = torch.zeros((), dtype=torch.float64, device=dev)
    pbch_nmse_db_sum = torch.zeros((), dtype=torch.float64, device=dev)
    full_nmse_db_sum = torch.zeros((), dtype=torch.float64, device=dev)

    with torch.no_grad():
        for start in range(0, n_val, batch_size):
            end = min(start + batch_size, n_val)
            x = va_x[start:end]
            y = va_y[start:end]
            pbch_mask = va_pbch_mask[start:end]

            h_est = model(x)
            ce_loss = masked_pbch_mse_loss(h_est, y, pbch_mask)

            sq_err = (h_est - y) ** 2
            sq_ref = y ** 2
            bs = end - start

            loss_sum += ce_loss.detach().to(torch.float64) * bs

            full_err = torch.sum(sq_err, dim=(1, 2, 3))
            full_ref = torch.sum(sq_ref, dim=(1, 2, 3)).clamp_min(_EPS)
            full_nmse_db_sum += torch.sum(
                10.0 * torch.log10((full_err / full_ref).clamp_min(_EPS))
            ).to(torch.float64)

            pbch_err = torch.sum(sq_err * pbch_mask, dim=(1, 2, 3))
            pbch_ref = torch.sum(sq_ref * pbch_mask, dim=(1, 2, 3)).clamp_min(_EPS)
            pbch_nmse_db_sum += torch.sum(
                10.0 * torch.log10((pbch_err / pbch_ref).clamp_min(_EPS))
            ).to(torch.float64)

    denom = float(max(n_val, 1))
    return {
        "val_gt_mse": float((loss_sum / denom).item()),
        "val_pbch_nmse_db": float((pbch_nmse_db_sum / denom).item()),
        "val_full_nmse_db": float((full_nmse_db_sum / denom).item()),
    }


def _train_single_run08_model(
    spec: Run08ModelSpec,
    run_dir: Path,
    train_h5: Path,
    clean_ratio: float,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    cache_seed: int,
    device: torch.device,
    resume: bool,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = run_dir / "best.pt"
    history_csv_path = run_dir / "train_history.csv"
    meta_json_path = run_dir / "run_meta.json"

    if resume and best_ckpt_path.is_file() and history_csv_path.is_file():
        print(f"[Resume] Skipping {spec.run_name}: found {best_ckpt_path}")
        if meta_json_path.is_file():
            with meta_json_path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        return {
            "run_name": spec.run_name,
            "model_name": "ce_vit",
            "model_kwargs": dict(ckpt.get("model_kwargs", spec.model_kwargs())),
            "input_repr": str(ckpt.get("input_repr", spec.input_repr)),
            "norm_mode": str(ckpt.get("norm_mode", spec.norm_mode)),
            "best_epoch": ckpt.get("best_epoch"),
            "best_val_pbch_nmse_db": ckpt.get("best_val_nmse_db"),
            "best_val_full_nmse_db": ckpt.get("best_val_full_nmse_db"),
            "best_ckpt": str(best_ckpt_path),
            "resumed": True,
        }

    print(
        f"\n[Cache] Building 20% Clean + 80% Dump-Aware tensors for {spec.run_name} "
        f"(input_repr={spec.input_repr}, norm_mode={spec.norm_mode})..."
    )
    t_cache = time.perf_counter()
    tr_sp = build_mixed_dump_aware_split_tensors(
        h5_path=train_h5,
        split="train",
        input_repr=spec.input_repr,
        norm_mode=spec.norm_mode,
        clean_ratio=clean_ratio,
        seed=cache_seed,
        pilot_mode=PILOT_MODE,
        target_burst_idx=TARGET_BURST_IDX,
    )
    va_sp = build_mixed_dump_aware_split_tensors(
        h5_path=train_h5,
        split="val",
        input_repr=spec.input_repr,
        norm_mode=spec.norm_mode,
        clean_ratio=clean_ratio,
        seed=cache_seed,
        pilot_mode=PILOT_MODE,
        target_burst_idx=TARGET_BURST_IDX,
    )
    print(
        f"[Cache] Ready in {time.perf_counter() - t_cache:.1f}s | "
        f"train={tuple(tr_sp['x'].shape)}, val={tuple(va_sp['x'].shape)}"
    )

    train_seed = int(cache_seed) + int(spec.seed_offset)
    set_seed(train_seed)

    tr_x = tr_sp["x"].to(device, non_blocking=True)
    tr_y = tr_sp["y"].to(device, non_blocking=True)
    tr_pbch_mask = tr_sp["pbch_mask"].to(device, non_blocking=True)

    va_x = va_sp["x"].to(device, non_blocking=True)
    va_y = va_sp["y"].to(device, non_blocking=True)
    va_pbch_mask = va_sp["pbch_mask"].to(device, non_blocking=True)

    del tr_sp, va_sp
    gc.collect()

    n_train = int(tr_x.shape[0])
    m_kwargs = spec.model_kwargs()
    model = build_model("ce_vit", in_channels=IN_CHANNELS, **m_kwargs).to(device)
    n_params = count_parameters(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=1e-6
    )

    print(
        f"[Train] {spec.run_name} | kwargs={m_kwargs} input_repr={spec.input_repr} "
        f"norm_mode={spec.norm_mode} (params={n_params:,}) | "
        f"ep={epochs} bs={batch_size} lr={lr} device={device}"
    )

    t_train_start = time.perf_counter()
    best_val_pbch_nmse_db = float("inf")
    best_val_full_nmse_db = float("inf")
    best_val_gt_mse = float("inf")
    best_epoch = 0
    history_rows: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        perm = torch.randperm(n_train, device=device)
        running_loss = torch.zeros((), dtype=torch.float64, device=device)
        seen = 0

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            x = tr_x[idx]
            y = tr_y[idx]
            pbch_mask = tr_pbch_mask[idx]

            optimizer.zero_grad(set_to_none=True)
            h_est = model(x)
            loss = masked_pbch_mse_loss(h_est, y, pbch_mask)
            loss.backward()
            optimizer.step()

            bs = int(idx.shape[0])
            running_loss += loss.detach().to(torch.float64) * bs
            seen += bs

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        train_loss = float((running_loss / max(seen, 1)).item())

        val_metrics = _evaluate_val_tensors(
            model=model,
            va_x=va_x,
            va_y=va_y,
            va_pbch_mask=va_pbch_mask,
            batch_size=max(batch_size * 4, 512),
        )
        val_gt_mse = val_metrics["val_gt_mse"]
        val_pbch_nmse_db = val_metrics["val_pbch_nmse_db"]
        val_full_nmse_db = val_metrics["val_full_nmse_db"]
        elapsed_sec = time.perf_counter() - t_ep

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_gt_mse": val_gt_mse,
                "val_pbch_nmse_db": val_pbch_nmse_db,
                "val_full_nmse_db": val_full_nmse_db,
                "lr": current_lr,
                "elapsed_sec": elapsed_sec,
            }
        )

        if math.isfinite(val_pbch_nmse_db) and val_pbch_nmse_db < best_val_pbch_nmse_db:
            best_val_pbch_nmse_db = val_pbch_nmse_db
            best_val_full_nmse_db = val_full_nmse_db
            best_val_gt_mse = val_gt_mse
            best_epoch = epoch
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "model_name": "ce_vit",
                "model_kwargs": m_kwargs,
                "in_channels": IN_CHANNELS,
                "best_val_nmse_db": best_val_pbch_nmse_db,
                "best_val_full_nmse_db": best_val_full_nmse_db,
                "best_val_gt_mse": best_val_gt_mse,
                "best_epoch": best_epoch,
                "pilot_mode": PILOT_MODE,
                "input_repr": spec.input_repr,
                "temporal_mode": "single_ssb",
                "norm_mode": spec.norm_mode,
                "include_conjugate_diff": False,
                "target_burst_idx": TARGET_BURST_IDX,
                "clean_ratio": float(clean_ratio),
                "seed": int(train_seed),
            }
            torch.save(checkpoint, best_ckpt_path)

        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            print(
                f"  [{spec.run_name}] ep {epoch:03d}/{epochs:03d} | "
                f"tr_loss={train_loss:.5f} | val_pbch={val_pbch_nmse_db:.2f} dB "
                f"(best={best_val_pbch_nmse_db:.2f} @ ep{best_epoch}) | "
                f"lr={current_lr:.2e} | {elapsed_sec:.2f}s"
            )

    total_train_sec = time.perf_counter() - t_train_start
    with history_csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "epoch",
                "train_loss",
                "val_gt_mse",
                "val_pbch_nmse_db",
                "val_full_nmse_db",
                "lr",
                "elapsed_sec",
            ],
        )
        writer.writeheader()
        writer.writerows(history_rows)

    meta = {
        "run_name": spec.run_name,
        "display_label": spec.display_label,
        "model_name": "ce_vit",
        "model_kwargs": m_kwargs,
        "input_repr": spec.input_repr,
        "norm_mode": spec.norm_mode,
        "clean_ratio": float(clean_ratio),
        "params": n_params,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "seed": train_seed,
        "best_epoch": best_epoch,
        "best_val_pbch_nmse_db": best_val_pbch_nmse_db,
        "best_val_full_nmse_db": best_val_full_nmse_db,
        "best_val_gt_mse": best_val_gt_mse,
        "train_time_sec": total_train_sec,
        "best_ckpt": str(best_ckpt_path),
        "resumed": False,
    }
    with meta_json_path.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    del model, optimizer, scheduler, tr_x, tr_y, tr_pbch_mask, va_x, va_y, va_pbch_mask
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return meta


# ---------------------------------------------------------------------------
# Stage 4: CSVs, Markdown Report, and 4 Figures
# ---------------------------------------------------------------------------
def _aggregate_nmse_by_snr(
    trials: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, float], dict[str, float]]:
    grouped: dict[tuple[str, float], list[Mapping[str, Any]]] = defaultdict(list)
    for row in trials:
        est = str(row["estimator"])
        snr = round(float(row["snr_db"]), 1)
        grouped[(est, snr)].append(row)

    out: dict[tuple[str, float], dict[str, float]] = {}
    for key, rows in grouped.items():
        pbch = np.array([float(r["nmse_pbch_db"]) for r in rows], dtype=np.float64)
        full = np.array([float(r["nmse_full_db"]) for r in rows], dtype=np.float64)
        out[key] = {
            "NMSE_PBCH_dB": float(np.mean(pbch[np.isfinite(pbch)])) if np.any(np.isfinite(pbch)) else float("nan"),
            "NMSE_Full_dB": float(np.mean(full[np.isfinite(full)])) if np.any(np.isfinite(full)) else float("nan"),
        }
    return out


def _aggregate_nrdump_sweep(
    sweep_rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, float], dict[str, Any]]:
    out: dict[tuple[str, float], dict[str, Any]] = {}
    for row in sweep_rows:
        est = str(row["Estimator"])
        snr = round(float(row["SNR_dB"]), 1)
        out[(est, snr)] = dict(row)
    return out


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_nrdump_dd_summary_csv(
    dd_res: Mapping[str, Any],
    ordered_keys: Sequence[str],
    out_path: Path,
) -> None:
    summary = dd_res.get("summary", {})
    by_op = dd_res.get("by_operator", {})
    rows: list[dict[str, Any]] = []
    for est in ordered_keys:
        if est in summary:
            rows.append({"estimator": est, "operator": "Overall", **summary[est]})
        for op in ("LGU", "SKT", "KT"):
            op_rec = by_op.get(est, {}).get(op)
            if op_rec:
                rows.append({"estimator": est, "operator": op, **op_rec})

    fieldnames = [
        "estimator",
        "operator",
        "n_windows",
        "n_detected",
        "n_crc_pass",
        "crc_pass_pct",
        "mean_evm_pct",
        "mean_dd_nmse_db",
        "median_dd_nmse_db",
    ]
    _write_csv(out_path, fieldnames, rows)


def _write_nrdump_awgn_sweep_csv(
    sweep_rows: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    rows: list[dict[str, Any]] = []
    for r in sweep_rows:
        n_trials = int(r.get("N_Trials", 0))
        n_det = int(r.get("N_Detected", 0))
        det_rate = 100.0 * n_det / max(n_trials, 1)
        rows.append(
            {
                "Estimator": r["Estimator"],
                "SNR_dB": r["SNR_dB"],
                "N_Trials": n_trials,
                "N_Detected": n_det,
                "Detection_Rate_Pct": round(det_rate, 3),
                "Conditional_BLER_Pct": r["Conditional_BLER_Pct"],
                "Overall_BLER_Pct": r["Overall_BLER_Pct"],
                "PSS_SSS_MDR_Strict_Pct": r["PSS_SSS_MDR_Strict_Pct"],
                "EVM_Pct": r["EVM_Pct"],
            }
        )
    fieldnames = [
        "Estimator",
        "SNR_dB",
        "N_Trials",
        "N_Detected",
        "Detection_Rate_Pct",
        "Conditional_BLER_Pct",
        "Overall_BLER_Pct",
        "PSS_SSS_MDR_Strict_Pct",
        "EVM_Pct",
    ]
    _write_csv(out_path, fieldnames, rows)


def _plot_5domain_bar(
    agg_by_regime: Mapping[str, Mapping[str, Mapping[str, float]]],
    dl_keys: Sequence[str],
    display_labels: Mapping[str, str],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(14.5, 6.2), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    n_regimes = len(REGIME_KEYS)
    n_models = len(dl_keys)
    x_base = np.arange(n_regimes, dtype=np.float64)
    total_width = 0.78
    bar_w = total_width / max(n_models, 1)
    colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e"]

    for m_idx, key in enumerate(dl_keys):
        offsets = x_base - total_width / 2.0 + (m_idx + 0.5) * bar_w
        vals = [
            float(agg_by_regime[rk][key]["NMSE_PBCH_dB"]) for rk in REGIME_KEYS
        ]
        bars = ax.bar(
            offsets,
            vals,
            width=bar_w * 0.92,
            color=colors[m_idx % len(colors)],
            edgecolor="black",
            linewidth=0.5,
            label=display_labels.get(key, key),
            zorder=3,
        )
        for bar, v in zip(bars, vals):
            if math.isfinite(v):
                va = "top" if v < 0 else "bottom"
                y_pos = v - 0.35 if v < 0 else v + 0.35
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    y_pos,
                    f"{v:.1f}",
                    ha="center",
                    va=va,
                    fontsize=7.2,
                    rotation=90 if n_models >= 5 else 0,
                )

    for r_idx, rk in enumerate(REGIME_KEYS):
        ls_val = float(agg_by_regime[rk][CLS_LS]["NMSE_PBCH_dB"])
        or_val = float(agg_by_regime[rk][CLS_ORACLE]["NMSE_PBCH_dB"])
        x0 = r_idx - total_width / 2.0 - 0.04
        x1 = r_idx + total_width / 2.0 + 0.04
        if math.isfinite(ls_val):
            ax.hlines(
                ls_val,
                x0,
                x1,
                colors="#555555",
                linestyles="--",
                linewidth=1.5,
                label=CLS_LS if r_idx == 0 else None,
                zorder=4,
            )
        if math.isfinite(or_val):
            ax.hlines(
                or_val,
                x0,
                x1,
                colors="#000000",
                linestyles=":",
                linewidth=1.8,
                label=CLS_ORACLE if r_idx == 0 else None,
                zorder=4,
            )

    ax.set_xticks(x_base)
    ax.set_xticklabels([REGIME_LABELS[rk] for rk in REGIME_KEYS], fontsize=10)
    ax.set_ylabel("PBCH NMSE (dB) [lower is better]", fontsize=10.5)
    ax.set_title(
        "Run 08: 5-Domain Synthetic PBCH NMSE (432 RE) — Bounded by LS & Empirical Oracle",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.legend(loc="upper right", ncol=2, fontsize=8.5, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)


def _plot_nmse_vs_snr(
    snr_agg_by_regime: Mapping[str, Mapping[tuple[str, float], Mapping[str, float]]],
    dl_keys: Sequence[str],
    display_labels: Mapping[str, str],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel_regimes = ("Clean_10Prof", "Veh_120kmh", "Dump_Like", "CDLC_CFO_STO")
    fig = Figure(figsize=(13.5, 9.5), dpi=150)
    FigureCanvasAgg(fig)
    colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e"]
    markers = ["o", "s", "^", "D", "v"]

    for p_idx, rk in enumerate(panel_regimes, start=1):
        ax = fig.add_subplot(2, 2, p_idx)
        reg_map = snr_agg_by_regime.get(rk, {})
        snrs = sorted({snr for (_est, snr) in reg_map.keys()})
        if not snrs:
            ax.set_title(f"{REGIME_LABELS[rk]} (No Data)")
            continue

        ls_vals = [float(reg_map.get((CLS_LS, s), {}).get("NMSE_PBCH_dB", float("nan"))) for s in snrs]
        or_vals = [float(reg_map.get((CLS_ORACLE, s), {}).get("NMSE_PBCH_dB", float("nan"))) for s in snrs]
        if all(math.isfinite(v) for v in ls_vals) and all(math.isfinite(v) for v in or_vals):
            ax.fill_between(
                snrs,
                or_vals,
                ls_vals,
                color="#cccccc",
                alpha=0.25,
                label="Classical Bound Envelope",
                zorder=1,
            )
        ax.plot(snrs, ls_vals, "--", color="#555555", linewidth=1.6, label=CLS_LS, zorder=2)
        ax.plot(snrs, or_vals, ":", color="#000000", linewidth=1.8, label=CLS_ORACLE, zorder=2)

        for m_idx, key in enumerate(dl_keys):
            vals = [float(reg_map.get((key, s), {}).get("NMSE_PBCH_dB", float("nan"))) for s in snrs]
            ax.plot(
                snrs,
                vals,
                marker=markers[m_idx % len(markers)],
                markersize=4.5,
                linewidth=1.7,
                color=colors[m_idx % len(colors)],
                label=display_labels.get(key, key),
                zorder=3,
            )

        ax.set_title(REGIME_LABELS[rk], fontsize=11, fontweight="bold")
        ax.set_xlabel("SNR (dB)", fontsize=9.5)
        ax.set_ylabel("PBCH NMSE (dB)", fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        if p_idx == 1:
            ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9)

    fig.suptitle(
        "Run 08: PBCH NMSE vs. SNR Across 4 Synthetic Regimes",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=150)


def _plot_nrdump_dd_per_op(
    dd_res: Mapping[str, Any],
    ordered_keys: Sequence[str],
    display_labels: Mapping[str, str],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = dd_res.get("summary", {})
    by_op = dd_res.get("by_operator", {})
    groups = ("Overall", "LGU", "SKT", "KT")
    colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e", "#666666"]

    fig = Figure(figsize=(14.0, 5.8), dpi=150)
    FigureCanvasAgg(fig)
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)

    n_groups = len(groups)
    n_est = len(ordered_keys)
    x_base = np.arange(n_groups, dtype=np.float64)
    total_w = 0.80
    bar_w = total_w / max(n_est, 1)

    for idx, key in enumerate(ordered_keys):
        offsets = x_base - total_w / 2.0 + (idx + 0.5) * bar_w
        dd_vals: list[float] = []
        evm_vals: list[float] = []
        for g in groups:
            rec = summary.get(key, {}) if g == "Overall" else by_op.get(key, {}).get(g, {})
            dd_vals.append(float(rec.get("mean_dd_nmse_db", float("nan"))))
            evm_vals.append(float(rec.get("mean_evm_pct", float("nan"))))

        lbl = display_labels.get(key, key)
        c = colors[idx % len(colors)]
        ax1.bar(offsets, dd_vals, width=bar_w * 0.9, color=c, edgecolor="black", linewidth=0.4, label=lbl, zorder=3)
        ax2.bar(offsets, evm_vals, width=bar_w * 0.9, color=c, edgecolor="black", linewidth=0.4, label=lbl, zorder=3)

    ax1.set_xticks(x_base)
    ax1.set_xticklabels(groups, fontsize=10)
    ax1.set_ylabel("Mean DD-NMSE (dB) [lower is better]", fontsize=10)
    ax1.set_title("Real NRdump: DD-NMSE (432 RE) by Operator", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    ax2.set_xticks(x_base)
    ax2.set_xticklabels(groups, fontsize=10)
    ax2.set_ylabel("Mean PBCH EVM (%) [lower is better]", fontsize=10)
    ax2.set_title("Real NRdump: PBCH EVM (%) by Operator", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)


def _plot_nrdump_awgn_sweep(
    sweep_rows: Sequence[Mapping[str, Any]],
    ordered_keys: Sequence[str],
    display_labels: Mapping[str, str],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sweep_map = _aggregate_nrdump_sweep(sweep_rows)
    snrs = sorted({snr for (_est, snr) in sweep_map.keys()})
    colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e", "#555555"]
    markers = ["o", "s", "^", "D", "v", "x"]

    fig = Figure(figsize=(13.5, 5.5), dpi=150)
    FigureCanvasAgg(fig)
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)

    if snrs:
        for idx, key in enumerate(ordered_keys):
            c = colors[idx % len(colors)]
            m = markers[idx % len(markers)]
            ls = "--" if key == CLS_LS else "-"
            lbl = display_labels.get(key, key)
            bler_vals = [float(sweep_map.get((key, s), {}).get("Conditional_BLER_Pct", float("nan"))) for s in snrs]
            evm_vals = [float(sweep_map.get((key, s), {}).get("EVM_Pct", float("nan"))) for s in snrs]
            ax1.plot(snrs, bler_vals, linestyle=ls, marker=m, color=c, linewidth=1.7, markersize=5, label=lbl)
            ax2.plot(snrs, evm_vals, linestyle=ls, marker=m, color=c, linewidth=1.7, markersize=5, label=lbl)

    ax1.set_title("Real NRdump AWGN Sweep: Conditional BLER (%)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Target SNR (dB)", fontsize=10)
    ax1.set_ylabel("Conditional BLER (%)", fontsize=10)
    ax1.set_ylim(-2.0, 105.0)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.9)

    ax2.set_title("Real NRdump AWGN Sweep: PBCH EVM (%)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Target SNR (dB)", fontsize=10)
    ax2.set_ylabel("Mean EVM (%)", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)


def _write_report_md(
    out_path: Path,
    summary_rows: Sequence[Mapping[str, Any]],
    dd_res: Mapping[str, Any],
    sweep_rows: Sequence[Mapping[str, Any]],
    ordered_all: Sequence[str],
    ordered_nrdump: Sequence[str],
    display_labels: Mapping[str, str],
    args: argparse.Namespace,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dd_summary = dd_res.get("summary", {})
    dd_by_op = dd_res.get("by_operator", {})
    sweep_map = _aggregate_nrdump_sweep(sweep_rows)
    snrs = sorted({snr for (_est, snr) in sweep_map.keys()})

    lines: list[str] = [
        "# Run 08: CE-ViT v2 Wide Multi-Profile + Dump-Aware Benchmark",
        "",
        "## Experimental Setup",
        f"- **Training Dataset**: `{args.train_h5}` (20% Clean + 80% `apply_dump_aware_impairments(..., mode='train')`, deterministic split RNG `seed={args.seed}`)",
        "- **Architecture**: `CE-ViT v2` (`patch_size=(8, 4)`, `num_layers=4`, `output_mode='pbch_dmrs_576'`, `use_cls_token=False`, `num_registers=4`, `cls_aux_dim=0`)",
        f"- **Training Schedule**: `AdamW(lr={args.lr}, wd={args.weight_decay})` + `CosineAnnealingLR(eta_min=1e-6)`, `epochs={args.epochs}`, `batch_size={args.batch_size}`, `masked_pbch_mse_loss` (432 PBCH REs)",
        "",
        "## 1. 5-Domain Synthetic PBCH NMSE (dB, 432 RE) & Mean",
        "",
        "| Estimator | Input Repr | Norm Mode | Clean 10-Profile | Veh 120 km/h | Ped 3 km/h | Dump-Like | CDL-C CFO/STO | Mean 5-Domain |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        lines.append(
            f"| {display_labels.get(r['model'], r['model'])} | `{r['input_repr']}` | `{r['norm_mode']}` | "
            f"{_fmt_signed(r['Clean_10Prof_PBCH_dB'])} | {_fmt_signed(r['Veh_120kmh_PBCH_dB'])} | "
            f"{_fmt_signed(r['Ped_3kmh_PBCH_dB'])} | {_fmt_signed(r['Dump_Like_PBCH_dB'])} | "
            f"{_fmt_signed(r['CDLC_CFO_STO_PBCH_dB'])} | {_fmt_signed(r['Mean_5Domain_PBCH_dB'])} |"
        )

    lines.extend(
        [
            "",
            "## 2. Real NRdump 26-Window Overall & Per-Operator DD-NMSE (432 RE)",
            "",
            "| Estimator | Overall DD-NMSE (dB) | Overall EVM (%) | CRC Pass (%) | LGU DD-NMSE | SKT DD-NMSE | KT DD-NMSE |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key in ordered_nrdump:
        ov = dd_summary.get(key, {})
        ops = dd_by_op.get(key, {})
        lines.append(
            f"| {display_labels.get(key, key)} | {_fmt_signed(ov.get('mean_dd_nmse_db'))} | "
            f"{_fmt(ov.get('mean_evm_pct'))} | {_fmt(ov.get('crc_pass_pct'), 1)} | "
            f"{_fmt_signed(ops.get('LGU', {}).get('mean_dd_nmse_db'))} | "
            f"{_fmt_signed(ops.get('SKT', {}).get('mean_dd_nmse_db'))} | "
            f"{_fmt_signed(ops.get('KT', {}).get('mean_dd_nmse_db'))} |"
        )

    lines.extend(
        [
            "",
            "## 3. Real NRdump Shared-Sync AWGN Noise-Loading Sweep",
            "",
        ]
    )
    if snrs:
        hdr = "| Estimator | " + " | ".join([f"{s:+.0f} dB BLER / EVM" for s in snrs]) + " |"
        sep = "|---|" + "|".join(["---:" for _ in snrs]) + "|"
        lines.extend([hdr, sep])
        for key in ordered_nrdump:
            cells = []
            for s in snrs:
                rec = sweep_map.get((key, s), {})
                cells.append(
                    f"{_fmt(rec.get('Conditional_BLER_Pct'), 1)}% / {_fmt(rec.get('EVM_Pct'), 1)}%"
                )
            lines.append(f"| {display_labels.get(key, key)} | " + " | ".join(cells) + " |")
    else:
        lines.append("_Skipped via `--skip-nrdump-sweep`._")

    lines.extend(
        [
            "",
            "## 4. Model Complexity & Inference Latency",
            "",
            "| Estimator | Params | MFLOPs | CPU (ms) | GPU (ms) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for r in summary_rows:
        if r["model"] in (CLS_LS, CLS_ORACLE):
            continue
        lines.append(
            f"| {display_labels.get(r['model'], r['model'])} | {_fmt_int(r['params'])} | "
            f"{_fmt(r['mflops'], 2)} | {_fmt(r['cpu_ms'], 3)} | {_fmt(r['gpu_ms'], 3)} |"
        )

    with out_path.open("w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# CLI & Main Pipeline
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    normalized_argv: list[str] = []
    idx = 0
    while idx < len(raw_argv):
        tok = raw_argv[idx]
        if tok == "--nrdump-snr-grid" and idx + 1 < len(raw_argv):
            normalized_argv.append(f"{tok}={raw_argv[idx + 1]}")
            idx += 2
        else:
            normalized_argv.append(tok)
            idx += 1

    parser = argparse.ArgumentParser(
        description="Run 08: CE-ViT v2 Wide Multi-Profile + Dump-Aware Benchmark."
    )
    parser.add_argument("--train-h5", type=Path, default=Path(DEFAULT_RUN02_H5))
    parser.add_argument("--run01-h5", type=Path, default=Path(DEFAULT_RUN01_H5))
    parser.add_argument("--veh-h5", type=Path, default=Path(DEFAULT_RUN02_VEH_H5))
    parser.add_argument("--ped-h5", type=Path, default=Path(DEFAULT_PED_H5))
    parser.add_argument("--cdlc-h5", type=Path, default=Path(DEFAULT_CDLC_H5))
    parser.add_argument("--nrdump-root", type=Path, default=Path(DEFAULT_NRDUMP_ROOT))
    parser.add_argument("--ckpt-run07b", type=Path, default=Path(DEFAULT_CKPT_RUN07B))
    parser.add_argument("--ckpt-run05", type=Path, default=Path(DEFAULT_CKPT_RUN05))
    parser.add_argument("--out-dir", type=Path, default=Path(DEFAULT_OUT_DIR))

    parser.add_argument("--clean-ratio", type=float, default=CLEAN_RATIO)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=RUN08_SEED)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", action="store_true")

    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--max-nrdump-captures", type=int, default=None)
    parser.add_argument("--nrdump-snr-grid", type=str, default="-10,-5,0,5,10")
    parser.add_argument("--nrdump-repeats", type=int, default=3)
    parser.add_argument("--skip-nrdump-sweep", action="store_true")
    return parser.parse_args(normalized_argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    dev = resolve_device(args.device)
    out_dir: Path = args.out_dir
    summary_dir = out_dir / "ablation_summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    # Verify reused read-only checkpoints exist upfront
    for label, ckpt_path in [
        ("run07b_cdlc_L4_reg4", args.ckpt_run07b),
        ("run05_pm_posO_aware", args.ckpt_run05),
    ]:
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Required reused checkpoint '{label}' not found: {ckpt_path}")

    print(f"=== Run 08: CE-ViT v2 Wide + Dump-Aware Benchmark | device={dev} | out={out_dir} ===")

    # ------------------------------------------------------------------
    # Stage 1: Train 3 CE-ViT v2 Models (on-demand cache, VRAM-resident)
    # ------------------------------------------------------------------
    new_ckpts: dict[str, Path] = {}
    for spec in RUN08_SPECS:
        run_dir = out_dir / spec.run_name
        _train_single_run08_model(
            spec=spec,
            run_dir=run_dir,
            train_h5=args.train_h5,
            clean_ratio=float(args.clean_ratio),
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            cache_seed=int(args.seed),
            device=dev,
            resume=bool(args.resume),
        )
        new_ckpts[spec.run_name] = run_dir / "best.pt"

    # ------------------------------------------------------------------
    # Stage 2: Load All 5 DL Models + Profile Complexity + Classical Bounds
    # ------------------------------------------------------------------
    print("\n=== Stage 2: Loading 5 DL Models & Profiling Complexity ===")
    all_ckpt_entries: list[tuple[str, str, str, Path]] = [
        (s.run_name, s.display_label, s.short_label, new_ckpts[s.run_name])
        for s in RUN08_SPECS
    ] + [
        (REUSED_NAMES[0][0], REUSED_NAMES[0][1], REUSED_NAMES[0][2], args.ckpt_run07b),
        (REUSED_NAMES[1][0], REUSED_NAMES[1][1], REUSED_NAMES[1][2], args.ckpt_run05),
    ]

    dl_estimators: dict[str, EstimatorFn] = {}
    dl_infos: dict[str, dict[str, Any]] = {}
    dl_profiles: dict[str, dict[str, Any]] = {}
    display_labels: dict[str, str] = {CLS_LS: CLS_LS, CLS_ORACLE: CLS_ORACLE}

    for key, disp_lbl, _short_lbl, ckpt_path in all_ckpt_entries:
        model, est_fn, info = _load_dl_model_and_estimator(ckpt_path, dev)
        dl_estimators[key] = est_fn
        dl_infos[key] = info
        dl_profiles[key] = _profile_model_both_devices(model, int(info["in_channels"]), dev)
        display_labels[key] = disp_lbl
        print(
            f"  Loaded {key}: input_repr={info['input_repr']}, norm_mode={info['norm_mode']}, "
            f"params={dl_profiles[key]['params']:,}, "
            f"MFLOPs={dl_profiles[key]['flops'] / 1e6:.2f}"
        )

    ls_est = _make_ls_estimator(PILOT_MODE)

    # Leak-free train covariance banks for Empirical Oracle LMMSE (398 RE)
    cov_run01 = _build_train_empirical_cov_bank(args.run01_h5, derotate_cfo_sto=False)
    cov_run02 = _build_train_empirical_cov_bank(args.train_h5, derotate_cfo_sto=False)
    cov_cdlc = _build_train_empirical_cov_bank(args.cdlc_h5, derotate_cfo_sto=True)
    cfo_sto_lookup = _load_cdlc_cfo_sto_lookup(args.cdlc_h5)

    # ------------------------------------------------------------------
    # Stage 3A: 5-Domain Synthetic Evaluation
    # ------------------------------------------------------------------
    print("\n=== Stage 3A: 5-Domain Synthetic Evaluation (eval_bler=False) ===")
    agg_by_regime: dict[str, dict[str, dict[str, float]]] = {}
    snr_agg_by_regime: dict[str, dict[tuple[str, float], dict[str, float]]] = {}

    print("[1/5] Clean_10Prof...")
    clean_10prof_test = _load_test_samples(args.run01_h5, max_test_samples=args.max_test_samples)
    t_clean, _ = evaluate_synthetic(
        clean_10prof_test,
        {**dl_estimators, CLS_LS: ls_est, CLS_ORACLE: _make_emp_oracle_estimator(cov_run01)},
        eval_bler=False,
    )
    agg_by_regime["Clean_10Prof"] = _aggregate_nmse_by_estimator(t_clean)
    snr_agg_by_regime["Clean_10Prof"] = _aggregate_nmse_by_snr(t_clean)

    print("[2/5] Veh_120kmh...")
    veh_test = _load_test_samples(args.veh_h5, max_test_samples=args.max_test_samples)
    t_veh, _ = evaluate_synthetic(
        veh_test,
        {**dl_estimators, CLS_LS: ls_est, CLS_ORACLE: _make_emp_oracle_estimator(cov_run02)},
        eval_bler=False,
    )
    agg_by_regime["Veh_120kmh"] = _aggregate_nmse_by_estimator(t_veh)
    snr_agg_by_regime["Veh_120kmh"] = _aggregate_nmse_by_snr(t_veh)

    print("[3/5] Ped_3kmh...")
    ped_test = _load_test_samples(args.ped_h5, max_test_samples=args.max_test_samples)
    t_ped, _ = evaluate_synthetic(
        ped_test,
        {**dl_estimators, CLS_LS: ls_est, CLS_ORACLE: _make_emp_oracle_estimator(cov_run02)},
        eval_bler=False,
    )
    agg_by_regime["Ped_3kmh"] = _aggregate_nmse_by_estimator(t_ped)
    snr_agg_by_regime["Ped_3kmh"] = _aggregate_nmse_by_snr(t_ped)

    print("[4/5] Dump_Like (seed=20261205)...")
    dump_like_test = build_dump_like_samples(clean_10prof_test, seed=DUMP_LIKE_SEED)
    dump_like_lookup = _build_dump_like_oracle_lookup(clean_10prof_test, dump_like_test)
    t_dump, _ = evaluate_synthetic(
        dump_like_test,
        {
            **dl_estimators,
            CLS_LS: ls_est,
            CLS_ORACLE: _make_emp_oracle_estimator(cov_run01, dump_like_lookup=dump_like_lookup),
        },
        eval_bler=False,
    )
    agg_by_regime["Dump_Like"] = _aggregate_nmse_by_estimator(t_dump)
    snr_agg_by_regime["Dump_Like"] = _aggregate_nmse_by_snr(t_dump)

    print("[5/5] CDLC_CFO_STO...")
    cdlc_test = _load_test_samples(args.cdlc_h5, max_test_samples=args.max_test_samples)
    t_cdlc, _ = evaluate_synthetic(
        cdlc_test,
        {
            **dl_estimators,
            CLS_LS: ls_est,
            CLS_ORACLE: _make_emp_oracle_estimator(cov_cdlc, cfo_sto_lookup=cfo_sto_lookup),
        },
        eval_bler=False,
    )
    agg_by_regime["CDLC_CFO_STO"] = _aggregate_nmse_by_estimator(t_cdlc)
    snr_agg_by_regime["CDLC_CFO_STO"] = _aggregate_nmse_by_snr(t_cdlc)

    # ------------------------------------------------------------------
    # Stage 3B: Real NRdump Suite 1 (26-Window DD-NMSE)
    # ------------------------------------------------------------------
    print("\n=== Stage 3B: Real NRdump 26-Window DD-NMSE (Read-Only) ===")
    evaluate_nrdump_dd_nmse = _import_nrdump_dd()
    nrdump_estimators = {**dl_estimators, CLS_LS: ls_est}
    dd_res = evaluate_nrdump_dd_nmse(
        estimators=nrdump_estimators,
        nrdump_root=args.nrdump_root,
        max_captures=args.max_nrdump_captures,
    )
    dd_summary = dd_res.get("summary", {})
    dd_by_op = dd_res.get("by_operator", {})

    # ------------------------------------------------------------------
    # Stage 3C: Real NRdump Suite 2 (Shared-Sync AWGN Noise-Loading Sweep)
    # ------------------------------------------------------------------
    sweep_rows: list[dict[str, Any]] = []
    if not args.skip_nrdump_sweep:
        snr_grid = [float(s.strip()) for s in args.nrdump_snr_grid.split(",") if s.strip()]
        print(
            f"\n=== Stage 3C: Real NRdump Shared-Sync AWGN Sweep "
            f"(snr_grid={snr_grid}, repeats={args.nrdump_repeats}) ==="
        )
        _raw_rows, sweep_rows = evaluate_nrdump(
            nrdump_root=args.nrdump_root,
            estimators=nrdump_estimators,
            snr_grid_db=snr_grid,
            repeats=int(args.nrdump_repeats),
            out_dir=summary_dir / "nrdump_eval",
            seed=int(args.seed),
            max_captures=args.max_nrdump_captures,
        )
    else:
        print("\n=== Stage 3C: Skipped Real NRdump AWGN Sweep (--skip-nrdump-sweep) ===")

    sweep_map = _aggregate_nrdump_sweep(sweep_rows)

    # ------------------------------------------------------------------
    # Stage 4: Write 9 Summary Artifacts
    # ------------------------------------------------------------------
    print("\n=== Stage 4: Writing 9 Summary Artifacts ===")
    dl_keys = [k for k, _, _, _ in all_ckpt_entries]
    ordered_all = dl_keys + [CLS_LS, CLS_ORACLE]
    ordered_nrdump = dl_keys + [CLS_LS]

    summary_rows: list[dict[str, Any]] = []
    long_5domain_rows: list[dict[str, Any]] = []
    for key in ordered_all:
        info = dl_infos.get(key, {})
        prof = dl_profiles.get(key, {})
        ov_dd = dd_summary.get(key, {})
        op_dd = dd_by_op.get(key, {})
        sw_m5 = sweep_map.get((key, -5.0), {})
        sw_0 = sweep_map.get((key, 0.0), {})

        pbch_vals = [float(agg_by_regime[rk][key]["NMSE_PBCH_dB"]) for rk in REGIME_KEYS]
        finite_pbch = [v for v in pbch_vals if math.isfinite(v)]
        mean_5dom = float(np.mean(finite_pbch)) if finite_pbch else float("nan")

        flops = prof.get("flops")
        summary_rows.append(
            {
                "model": key,
                "input_repr": info.get("input_repr", "398_RE"),
                "norm_mode": info.get("norm_mode", "none"),
                "params": prof.get("params", ""),
                "mflops": round(float(flops) / 1e6, 3) if flops is not None else "",
                "cpu_ms": round(float(prof["cpu_latency_ms"]), 4) if "cpu_latency_ms" in prof else "",
                "gpu_ms": round(float(prof["gpu_latency_ms"]), 4) if ("gpu_latency_ms" in prof and math.isfinite(prof["gpu_latency_ms"])) else "",
                "Clean_10Prof_PBCH_dB": round(pbch_vals[0], 4),
                "Veh_120kmh_PBCH_dB": round(pbch_vals[1], 4),
                "Ped_3kmh_PBCH_dB": round(pbch_vals[2], 4),
                "Dump_Like_PBCH_dB": round(pbch_vals[3], 4),
                "CDLC_CFO_STO_PBCH_dB": round(pbch_vals[4], 4),
                "Mean_5Domain_PBCH_dB": round(mean_5dom, 4) if math.isfinite(mean_5dom) else "",
                "NRdump_Overall_DD_NMSE_dB": ov_dd.get("mean_dd_nmse_db", ""),
                "NRdump_Overall_EVM_Pct": ov_dd.get("mean_evm_pct", ""),
                "NRdump_LGU_DD_NMSE_dB": op_dd.get("LGU", {}).get("mean_dd_nmse_db", ""),
                "NRdump_LGU_EVM_Pct": op_dd.get("LGU", {}).get("mean_evm_pct", ""),
                "NRdump_SKT_DD_NMSE_dB": op_dd.get("SKT", {}).get("mean_dd_nmse_db", ""),
                "NRdump_SKT_EVM_Pct": op_dd.get("SKT", {}).get("mean_evm_pct", ""),
                "NRdump_KT_DD_NMSE_dB": op_dd.get("KT", {}).get("mean_dd_nmse_db", ""),
                "NRdump_KT_EVM_Pct": op_dd.get("KT", {}).get("mean_evm_pct", ""),
                "NRdump_m5dB_Cond_BLER_Pct": sw_m5.get("Conditional_BLER_Pct", ""),
                "NRdump_0dB_Cond_BLER_Pct": sw_0.get("Conditional_BLER_Pct", ""),
            }
        )
        for rk in REGIME_KEYS:
            rec = agg_by_regime[rk][key]
            long_5domain_rows.append(
                {
                    "regime": rk,
                    "estimator": key,
                    "NMSE_PBCH_dB": round(float(rec["NMSE_PBCH_dB"]), 4),
                    "NMSE_Full_dB": round(float(rec["NMSE_Full_dB"]), 4),
                }
            )

    _write_csv(
        summary_dir / "run08_summary.csv",
        list(summary_rows[0].keys()),
        summary_rows,
    )
    _write_csv(
        summary_dir / "run08_5domain_nmse.csv",
        ["regime", "estimator", "NMSE_PBCH_dB", "NMSE_Full_dB"],
        long_5domain_rows,
    )
    _write_nrdump_dd_summary_csv(
        dd_res,
        ordered_nrdump,
        summary_dir / "run08_nrdump_dd_summary.csv",
    )
    _write_nrdump_awgn_sweep_csv(
        sweep_rows,
        summary_dir / "run08_nrdump_awgn_sweep.csv",
    )
    _write_report_md(
        out_path=summary_dir / "run08_report.md",
        summary_rows=summary_rows,
        dd_res=dd_res,
        sweep_rows=sweep_rows,
        ordered_all=ordered_all,
        ordered_nrdump=ordered_nrdump,
        display_labels=display_labels,
        args=args,
    )
    _plot_5domain_bar(
        agg_by_regime=agg_by_regime,
        dl_keys=dl_keys,
        display_labels=display_labels,
        out_path=summary_dir / "fig_run08_5domain_bar.png",
    )
    _plot_nmse_vs_snr(
        snr_agg_by_regime=snr_agg_by_regime,
        dl_keys=dl_keys,
        display_labels=display_labels,
        out_path=summary_dir / "fig_run08_nmse_vs_snr.png",
    )
    _plot_nrdump_dd_per_op(
        dd_res=dd_res,
        ordered_keys=ordered_nrdump,
        display_labels=display_labels,
        out_path=summary_dir / "fig_run08_nrdump_dd_per_op.png",
    )
    _plot_nrdump_awgn_sweep(
        sweep_rows=sweep_rows,
        ordered_keys=ordered_nrdump,
        display_labels=display_labels,
        out_path=summary_dir / "fig_run08_nrdump_awgn_sweep.png",
    )

    print(f"=== Run 08 Complete! All 9 artifacts saved to {summary_dir} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
