"""run_09_nrdump_calibrated_benchmark: NRdump-Calibrated Wide Benchmark & Teacher Qualification.

Implements Experiment 09 in ``results/run_09_nrdump_calibrated/`` (or ``--out-dir``):

  - **Stage 0 — Zero-Leakage NRdump-Calibrated Wide 10-Profile Sionna HDF5**:
      - ``<out_dir>/dataset_calibrated.h5`` (``--resume`` supported):
        10 profiles (``TDL-A..E``, ``CDL-A..E``), ``DS = 50~450 ns``,
        ``Doppler = 0~200 Hz``, ``SNR = -10~+25 dB``, ``3.55 GHz``,
        ``num_bursts = 1``, ``num_realizations = 20000`` (16k/2k/2k),
        verified with ``verify_no_data_leakage``.

  - **Stage 1 — Train 3 Models on Deterministic 15% Clean + 85% RF v2 Mixed Cache**:
      - ``bs=256``, ``epochs=300``, ``AdamW(lr=1e-3, wd=1e-4)``,
        ``CosineAnnealingLR(eta_min=1e-6)``, ``masked_pbch_mse_loss`` (432 PBCH REs):
        1. ``cevit_v2_L2_zf_rms``: ``CE-ViT v2`` (``patch_size=(8,4)``, ``num_layers=2``,
           ``output_mode="pbch_dmrs_576"``, ``use_cls_token=False``, ``num_registers=4``),
           ``zero_filled``, ``rms_only``
        2. ``cevit_v2_L2_interp_blind``: same ``CE-ViT v2 L=2``, ``interp_mask_3ch``, ``blind_align``
        3. ``patch_mixer_posO_zf_rms``: ``patch_mixer`` (``use_pos_embed=True``),
           ``zero_filled``, ``rms_only``

  - **Stage 2 — Unified Evaluation (3 New + RO run_08b + LS & Empirical Oracle)**:
      - 2 Calibrated ID Regimes with ``eval_bler=True``:
        ``Calib_ID_Clean``, ``Calib_ID_Impaired`` (via ``build_calibrated_dump_like_samples``)
      - 2 OOD Regimes with ``eval_bler=False``:
        ``OOD_Veh_120kmh``, ``OOD_Clean_10Prof``
      - Real ``NRdump`` 26-Window Overall + Per-Operator (``LGU / SKT / KT``) DD-NMSE / EVM / CRC
      - Real ``NRdump`` Shared-Sync AWGN Noise-Loading Sweep (``-10,-5,0,5,10`` dB, repeats=3)

  - **Stage 3 — 8 Publication Artifacts under ``<out_dir>/ablation_summary/``**.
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
from typing import Any, Callable, Mapping, Sequence

import h5py
import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import _load_test_samples
from scripts.generate_data import make_3gpp_tx_grid_fn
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
    _fmt_signed,
    _import_nrdump_dd,
    _load_dl_model_and_estimator,
    _make_emp_oracle_estimator,
    _make_ls_estimator,
    _profile_model_both_devices,
)
from scripts.run_08_wide_dump_aware_benchmark import (
    _aggregate_nrdump_sweep,
    _evaluate_val_tensors,
    _write_csv,
    _write_nrdump_awgn_sweep_csv,
    _write_nrdump_dd_summary_csv,
)
from scripts.train_kd import _pbch_mask_for_pci, resolve_device, set_seed
from src.data.channel import SUPPORTED_CHANNEL_MODELS, ChannelConfig
from src.data.dataset import (
    SSBChannelDataset,
    build_dataset_hdf5,
    verify_no_data_leakage,
)
from src.eval.evaluator import EstimatorFn, evaluate_nrdump, evaluate_synthetic
from src.eval.metrics import summarize_bler_mdr
from src.features.multiburst import (
    build_multiburst_features,
    complex_grid_to_two_channel,
)
from src.features.pilots import validate_input_repr
from src.features.preprocessing import normalize, resolve_target_burst_idx
from src.models.factory import build_model, count_parameters
from src.models.kd_loss import masked_pbch_mse_loss
from src.standard.sequences import SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS

RUN09_SEED: int = 20261209
TARGET_BURST_IDX: int = 0
IN_CHANNELS: int = 3
CLEAN_RATIO: float = 0.15
_EPS: float = 1e-12

DEFAULT_OUT_DIR: str = "results/run_09_nrdump_calibrated"
DEFAULT_CKPT_RUN08B: str = "results/run_08_wide_dump_aware/cevit_v2_L2_zf_rms/best.pt"

SNR_BINS_5DB: tuple[float, ...] = (-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0)

REGIME_KEYS: tuple[str, ...] = (
    "Calib_ID_Clean",
    "Calib_ID_Impaired",
    "OOD_Veh_120kmh",
    "OOD_Clean_10Prof",
)
REGIME_LABELS: dict[str, str] = {
    "Calib_ID_Clean": "Calib ID Clean",
    "Calib_ID_Impaired": "Calib ID Impaired (v2)",
    "OOD_Veh_120kmh": "OOD Veh 120 km/h",
    "OOD_Clean_10Prof": "OOD Clean 10-Profile",
}


def _import_dump_aware_v2() -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Lazy-import v2 NRdump-calibrated impairment helpers from ``src.features.dump_aware``."""
    from src.features.dump_aware import (
        apply_dump_aware_v2,
        build_calibrated_dump_like_samples,
    )

    return apply_dump_aware_v2, build_calibrated_dump_like_samples


def _decode_str(val: Any) -> str:
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8")
    return str(val)


@dataclass(frozen=True)
class Run09ModelSpec:
    run_name: str
    display_label: str
    short_label: str
    model_name: str
    input_repr: str
    norm_mode: str
    seed_offset: int
    patch_size: tuple[int, int] = (8, 4)
    num_layers: int = 2
    output_mode: str = "pbch_dmrs_576"
    use_cls_token: bool = False
    num_registers: int = 4
    cls_aux_dim: int = 0
    use_pos_embed: bool = True

    def model_kwargs(self) -> dict[str, Any]:
        if self.model_name == "ce_vit":
            return {
                "patch_size": tuple(self.patch_size),
                "num_layers": int(self.num_layers),
                "output_mode": self.output_mode,
                "use_cls_token": bool(self.use_cls_token),
                "num_registers": int(self.num_registers),
                "cls_aux_dim": int(self.cls_aux_dim),
            }
        if self.model_name == "patch_mixer":
            return {
                "use_pos_embed": bool(self.use_pos_embed),
            }
        raise ValueError(f"Unsupported model_name={self.model_name!r}")


RUN09_SPECS: tuple[Run09ModelSpec, ...] = (
    Run09ModelSpec(
        run_name="cevit_v2_L2_zf_rms",
        display_label="CE-ViT v2 L2 (ZF, RMS) [Calib]",
        short_label="v2 L2 ZF+RMS",
        model_name="ce_vit",
        input_repr="zero_filled",
        norm_mode="rms_only",
        seed_offset=1,
    ),
    Run09ModelSpec(
        run_name="cevit_v2_L2_interp_blind",
        display_label="CE-ViT v2 L2 (Interp, Blind) [Calib]",
        short_label="v2 L2 Interp+Blind",
        model_name="ce_vit",
        input_repr="interp_mask_3ch",
        norm_mode="blind_align",
        seed_offset=2,
    ),
    Run09ModelSpec(
        run_name="patch_mixer_posO_zf_rms",
        display_label="PatchMixer posO (ZF, RMS) [Calib]",
        short_label="PatchMixer posO",
        model_name="patch_mixer",
        input_repr="zero_filled",
        norm_mode="rms_only",
        seed_offset=3,
        use_pos_embed=True,
    ),
)

REUSED_RUN08B_KEY: str = "run08b_L2_zf_rms"
REUSED_RUN08B_LABEL: str = "run08b L2 (ZF, RMS) [Before]"


# ---------------------------------------------------------------------------
# Stage 0: Generate Zero-Leakage NRdump-Calibrated Wide 10-Profile HDF5
# ---------------------------------------------------------------------------
def generate_calibrated_dataset(
    out_h5: Path,
    *,
    num_realizations: int,
    seed: int,
    device: str,
    batch_size: int,
    resume: bool,
) -> Path:
    """Generate (or resume & verify) ``dataset_calibrated.h5`` with zero Data Leakage."""
    if resume and out_h5.is_file():
        with h5py.File(out_h5, "r") as h5f:
            n_existing = int(h5f["realization_id"].shape[0])
            if n_existing == int(num_realizations):
                rids = np.asarray(h5f["realization_id"][:], dtype=np.int64)
                splits = np.asarray([_decode_str(s) for s in h5f["split"][:]], dtype=object)
                verify_no_data_leakage(rids, splits)
                print(
                    f"[Stage 0 Resume] Verified existing calibrated HDF5: {out_h5} "
                    f"(N={n_existing}, zero leakage)"
                )
                return out_h5
            print(
                f"[Stage 0] Existing {out_h5} has N={n_existing} != {num_realizations}; regenerating..."
            )

    t0 = time.perf_counter()
    cfg = ChannelConfig(
        carrier_frequency_hz=3.55e9,
        subcarrier_spacing_hz=30e3,
        num_bursts=1,
        models=SUPPORTED_CHANNEL_MODELS,
        snr_db_range=(-10.0, 25.0),
        delay_spread_ns_range=(50.0, 450.0),
        doppler_hz_range=(0.0, 200.0),
        rf_impairments=False,
        device=str(device),
        seed=int(seed),
    )
    tx_grid_fn = make_3gpp_tx_grid_fn(seed=int(seed))
    print(
        f"[Stage 0] Generating {out_h5} | N={num_realizations} | 10 profiles | "
        f"DS=50~450ns | Doppler=0~200Hz | SNR=-10~25dB | fc=3.55GHz | bursts=1"
    )
    out_path = build_dataset_hdf5(
        config=cfg,
        output_path=out_h5,
        num_realizations=int(num_realizations),
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        split_seed=int(seed),
        tx_grid_fn=tx_grid_fn,
        batch_size=int(batch_size),
    )
    with h5py.File(out_path, "r") as h5f:
        rids = np.asarray(h5f["realization_id"][:], dtype=np.int64)
        splits = np.asarray([_decode_str(s) for s in h5f["split"][:]], dtype=object)
    verify_no_data_leakage(rids, splits)
    print(
        f"[Stage 0] Saved & verified {out_path} in {time.perf_counter() - t0:.1f}s "
        f"(train={int(np.sum(splits == 'train'))}, "
        f"val={int(np.sum(splits == 'val'))}, "
        f"test={int(np.sum(splits == 'test'))})"
    )
    return out_path


# ---------------------------------------------------------------------------
# Stage 1: Deterministic 15% Clean + 85% RF v2 Mixed Cache & Training
# ---------------------------------------------------------------------------
def build_calibrated_v2_split_tensors(
    h5_path: Path,
    split: str,
    input_repr: str,
    norm_mode: str,
    clean_ratio: float = CLEAN_RATIO,
    seed: int = RUN09_SEED,
    pilot_mode: str = PILOT_MODE,
    target_burst_idx: int = TARGET_BURST_IDX,
) -> dict[str, torch.Tensor]:
    """Build deterministic 15% Clean + 85% ``apply_dump_aware_v2(..., mode='train_v2')`` tensors.

    Uses ``rng = np.random.default_rng(int(seed) + split_offset)`` (``train: 101``,
    ``val: 202``, ``test: 303``) so all 3 models train on the exact same clean/v2 draws.
    ``norm_state`` is estimated strictly from noisy pilots (``rx_eff``) and applied to
    ``h_eff`` (zero data leakage).
    """
    dataset_path = Path(h5_path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset HDF5 file not found: {dataset_path}")

    apply_dump_aware_v2, _ = _import_dump_aware_v2()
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
                rx_imp, h_imp, _imp_meta = apply_dump_aware_v2(
                    rx_clean, h_clean, rng, mode="train_v2", pci=pci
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


def _train_single_run09_model(
    spec: Run09ModelSpec,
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
            "model_name": str(ckpt.get("model_name", spec.model_name)),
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
        f"\n[Cache] Building 15% Clean + 85% RF v2 tensors for {spec.run_name} "
        f"(model={spec.model_name}, input_repr={spec.input_repr}, norm_mode={spec.norm_mode})..."
    )
    t_cache = time.perf_counter()
    tr_sp = build_calibrated_v2_split_tensors(
        h5_path=train_h5,
        split="train",
        input_repr=spec.input_repr,
        norm_mode=spec.norm_mode,
        clean_ratio=clean_ratio,
        seed=cache_seed,
        pilot_mode=PILOT_MODE,
        target_burst_idx=TARGET_BURST_IDX,
    )
    va_sp = build_calibrated_v2_split_tensors(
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
    model = build_model(spec.model_name, in_channels=IN_CHANNELS, **m_kwargs).to(device)
    n_params = count_parameters(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=1e-6
    )

    print(
        f"[Train] {spec.run_name} | model={spec.model_name} kwargs={m_kwargs} "
        f"input_repr={spec.input_repr} norm_mode={spec.norm_mode} (params={n_params:,}) | "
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
                "model_name": spec.model_name,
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
        "model_name": spec.model_name,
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
# Stage 2 & 3 Helpers: Synthetic Aggregation, 5-dB Binning, CSVs, Plots, Report
# ---------------------------------------------------------------------------
def _aggregate_regime_overall(
    trial_rows: Sequence[Mapping[str, Any]],
    eval_bler: bool,
) -> dict[str, dict[str, float]]:
    """Aggregate overall NMSE (and Conditional/Overall BLER & EVM when ``eval_bler=True``)."""
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in trial_rows:
        grouped[str(row["estimator"])].append(row)

    out: dict[str, dict[str, float]] = {}
    for est, rows in grouped.items():
        if eval_bler:
            agg = summarize_bler_mdr(rows)
            out[est] = {
                "N_Trials": float(agg["n_trials"]),
                "NMSE_PBCH_dB": float(agg["mean_nmse_pbch_db"]),
                "NMSE_Full_dB": float(agg["mean_nmse_full_db"]),
                "Conditional_BLER_Pct": float(agg["conditional_bler_pct"]),
                "Overall_BLER_Pct": float(agg["overall_bler_pct"]),
                "EVM_Pct": float(agg["mean_evm_pct"]),
            }
        else:
            pbch = [float(r["nmse_pbch_db"]) for r in rows if math.isfinite(float(r["nmse_pbch_db"]))]
            full = [float(r["nmse_full_db"]) for r in rows if math.isfinite(float(r["nmse_full_db"]))]
            out[est] = {
                "N_Trials": float(len(rows)),
                "NMSE_PBCH_dB": float(np.mean(pbch)) if pbch else float("nan"),
                "NMSE_Full_dB": float(np.mean(full)) if full else float("nan"),
                "Conditional_BLER_Pct": float("nan"),
                "Overall_BLER_Pct": float("nan"),
                "EVM_Pct": float("nan"),
            }
    return out


def _nearest_5db_bin(snr_db: float) -> float:
    return min(SNR_BINS_5DB, key=lambda b: abs(b - float(snr_db)))


def _aggregate_5db_binned(
    trial_rows: Sequence[Mapping[str, Any]],
    eval_bler: bool,
) -> dict[tuple[str, float], dict[str, float]]:
    """Bin trials to nearest 5-dB grid ``[-10,-5,0,5,10,15,20,25]`` for smooth curves."""
    grouped: dict[tuple[str, float], list[Mapping[str, Any]]] = defaultdict(list)
    for row in trial_rows:
        est = str(row["estimator"])
        bin_snr = _nearest_5db_bin(float(row["snr_db"]))
        grouped[(est, bin_snr)].append(row)

    out: dict[tuple[str, float], dict[str, float]] = {}
    for key, rows in grouped.items():
        if eval_bler:
            agg = summarize_bler_mdr(rows)
            out[key] = {
                "N_Trials": float(agg["n_trials"]),
                "NMSE_PBCH_dB": float(agg["mean_nmse_pbch_db"]),
                "Conditional_BLER_Pct": float(agg["conditional_bler_pct"]),
                "Overall_BLER_Pct": float(agg["overall_bler_pct"]),
                "EVM_Pct": float(agg["mean_evm_pct"]),
            }
        else:
            pbch = [float(r["nmse_pbch_db"]) for r in rows if math.isfinite(float(r["nmse_pbch_db"]))]
            out[key] = {
                "N_Trials": float(len(rows)),
                "NMSE_PBCH_dB": float(np.mean(pbch)) if pbch else float("nan"),
                "Conditional_BLER_Pct": float("nan"),
                "Overall_BLER_Pct": float("nan"),
                "EVM_Pct": float("nan"),
            }
    return out


def _plot_nmse_and_bler_vs_snr(
    binned_by_regime: Mapping[str, Mapping[tuple[str, float], Mapping[str, float]]],
    ordered_all: Sequence[str],
    display_labels: Mapping[str, str],
    out_path: Path,
) -> None:
    """2x2 5-dB binned smooth curves on Calib_ID_Clean & Calib_ID_Impaired (NMSE + Cond BLER)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    regimes = ("Calib_ID_Clean", "Calib_ID_Impaired")
    dl_keys = [k for k in ordered_all if k not in (CLS_LS, CLS_ORACLE)]
    colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd"]
    markers = ["o", "s", "^", "D"]
    snrs = list(SNR_BINS_5DB)

    fig = Figure(figsize=(13.8, 9.6), dpi=150)
    FigureCanvasAgg(fig)

    # Top row: PBCH NMSE (dB) vs SNR; Bottom row: Conditional BLER (%) vs SNR
    for col_idx, rk in enumerate(regimes):
        reg_map = binned_by_regime.get(rk, {})

        # Top subplot (NMSE)
        ax_top = fig.add_subplot(2, 2, col_idx + 1)
        ls_nmse = [float(reg_map.get((CLS_LS, s), {}).get("NMSE_PBCH_dB", float("nan"))) for s in snrs]
        or_nmse = [float(reg_map.get((CLS_ORACLE, s), {}).get("NMSE_PBCH_dB", float("nan"))) for s in snrs]
        if all(math.isfinite(v) for v in ls_nmse) and all(math.isfinite(v) for v in or_nmse):
            ax_top.fill_between(
                snrs,
                or_nmse,
                ls_nmse,
                color="#cccccc",
                alpha=0.25,
                label="Classical Bound Envelope",
                zorder=1,
            )
        ax_top.plot(snrs, ls_nmse, "--", color="#555555", linewidth=1.6, label=CLS_LS, zorder=2)
        ax_top.plot(snrs, or_nmse, ":", color="#000000", linewidth=1.8, label=CLS_ORACLE, zorder=2)
        for m_idx, key in enumerate(dl_keys):
            vals = [float(reg_map.get((key, s), {}).get("NMSE_PBCH_dB", float("nan"))) for s in snrs]
            ax_top.plot(
                snrs,
                vals,
                marker=markers[m_idx % len(markers)],
                markersize=5.0,
                linewidth=1.8,
                color=colors[m_idx % len(colors)],
                label=display_labels.get(key, key),
                zorder=3,
            )
        ax_top.set_title(f"{REGIME_LABELS[rk]} — PBCH NMSE (5-dB Binned)", fontsize=11, fontweight="bold")
        ax_top.set_xlabel("SNR (dB)", fontsize=9.5)
        ax_top.set_ylabel("PBCH NMSE (dB)", fontsize=9.5)
        ax_top.set_xticks(snrs)
        ax_top.grid(True, linestyle="--", alpha=0.35)
        if col_idx == 0:
            ax_top.legend(loc="upper right", fontsize=7.5, framealpha=0.92)

        # Bottom subplot (Conditional BLER %)
        ax_bot = fig.add_subplot(2, 2, col_idx + 3)
        ls_bler = [float(reg_map.get((CLS_LS, s), {}).get("Conditional_BLER_Pct", float("nan"))) for s in snrs]
        or_bler = [float(reg_map.get((CLS_ORACLE, s), {}).get("Conditional_BLER_Pct", float("nan"))) for s in snrs]
        ax_bot.plot(snrs, ls_bler, "--", color="#555555", linewidth=1.6, label=CLS_LS, zorder=2)
        ax_bot.plot(snrs, or_bler, ":", color="#000000", linewidth=1.8, label=CLS_ORACLE, zorder=2)
        for m_idx, key in enumerate(dl_keys):
            vals = [float(reg_map.get((key, s), {}).get("Conditional_BLER_Pct", float("nan"))) for s in snrs]
            ax_bot.plot(
                snrs,
                vals,
                marker=markers[m_idx % len(markers)],
                markersize=5.0,
                linewidth=1.8,
                color=colors[m_idx % len(colors)],
                label=display_labels.get(key, key),
                zorder=3,
            )
        ax_bot.set_title(f"{REGIME_LABELS[rk]} — Conditional BLER (5-dB Binned)", fontsize=11, fontweight="bold")
        ax_bot.set_xlabel("SNR (dB)", fontsize=9.5)
        ax_bot.set_ylabel("Conditional BLER (%)", fontsize=9.5)
        ax_bot.set_xticks(snrs)
        ax_bot.set_ylim(-2.0, 105.0)
        ax_bot.grid(True, linestyle="--", alpha=0.35)
        if col_idx == 1:
            ax_bot.legend(loc="upper right", fontsize=7.5, framealpha=0.92)

    fig.suptitle(
        "Run 09: Calibrated ID PBCH NMSE & Conditional BLER vs. SNR (5-dB Binned)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=150)


def _plot_nrdump_before_after(
    dd_res: Mapping[str, Any],
    ordered_keys: Sequence[str],
    display_labels: Mapping[str, str],
    out_path: Path,
) -> None:
    """2-panel grouped bar: Real NRdump Overall + LGU/SKT/KT DD-NMSE & EVM (Before vs After)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = dd_res.get("summary", {})
    by_op = dd_res.get("by_operator", {})
    groups = ("Overall", "LGU", "SKT", "KT")
    colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#666666"]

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
    ax1.set_title("Real NRdump Before/After Calibration: DD-NMSE (432 RE)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    ax2.set_xticks(x_base)
    ax2.set_xticklabels(groups, fontsize=10)
    ax2.set_ylabel("Mean PBCH EVM (%) [lower is better]", fontsize=10)
    ax2.set_title("Real NRdump Before/After Calibration: PBCH EVM (%)", fontsize=11, fontweight="bold")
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
    """2-panel Real NRdump Shared-Sync AWGN Sweep: Conditional BLER % & EVM % vs SNR."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sweep_map = _aggregate_nrdump_sweep(sweep_rows)
    snrs = sorted({snr for (_est, snr) in sweep_map.keys()})
    colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#555555"]
    markers = ["o", "s", "^", "D", "x"]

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
    by_model = {r["model"]: r for r in summary_rows}
    dd_summary = dd_res.get("summary", {})
    dd_by_op = dd_res.get("by_operator", {})
    sweep_map = _aggregate_nrdump_sweep(sweep_rows)
    snrs = sorted({snr for (_est, snr) in sweep_map.keys()})

    cevit = by_model.get("cevit_v2_L2_zf_rms", {})
    pm = by_model.get("patch_mixer_posO_zf_rms", {})
    r08b = by_model.get(REUSED_RUN08B_KEY, {})

    def _diff(a: Any, b: Any) -> str:
        try:
            fa, fb = float(a), float(b)
            if math.isfinite(fa) and math.isfinite(fb):
                return f"{fa - fb:+.2f}"
        except (TypeError, ValueError):
            pass
        return "N/A"

    lines: list[str] = [
        "# Run 09: NRdump-Calibrated Wide Benchmark & Teacher Qualification Report",
        "",
        "## Experimental Setup",
        f"- **Calibrated HDF5**: `{args.out_dir / 'dataset_calibrated.h5'}` (10 profiles `TDL-A..E` + `CDL-A..E`, `DS=50~450 ns`, `Doppler=0~200 Hz`, `SNR=-10~+25 dB`, `3.55 GHz`, `num_bursts=1`)",
        f"- **Training Mixture**: {int(round(args.clean_ratio * 100))}% Clean + {int(round((1 - args.clean_ratio) * 100))}% `apply_dump_aware_v2(..., mode='train_v2')` (deterministic split RNG `seed={args.seed}`)",
        f"- **Schedule**: `AdamW(lr={args.lr}, wd={args.weight_decay})` + `CosineAnnealingLR(eta_min=1e-6)`, `epochs={args.epochs}`, `batch_size={args.batch_size}`, `masked_pbch_mse_loss` (432 PBCH REs)",
        "",
        "## Section 1: Teacher Qualification Verdict (`CE-ViT v2 L=2` vs `PatchMixer pos_O`)",
        "",
        "100% pure architecture-only 1:1 comparison (`zero_filled`, `rms_only`, identical mixed cache & loss):",
        "",
        "| Model | Calib Clean NMSE (dB) | Calib Clean Cond BLER (%) | Calib Impaired NMSE (dB) | Calib Impaired Cond BLER (%) | OOD Veh 120km/h NMSE (dB) | OOD Clean 10Prof NMSE (dB) | NRdump DD-NMSE (dB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in ("cevit_v2_L2_zf_rms", "cevit_v2_L2_interp_blind", "patch_mixer_posO_zf_rms", CLS_LS, CLS_ORACLE):
        r = by_model.get(key, {})
        lines.append(
            f"| {display_labels.get(key, key)} | "
            f"{_fmt_signed(r.get('Calib_ID_Clean_PBCH_dB'))} | {_fmt(r.get('Calib_ID_Clean_Cond_BLER_Pct'), 2)} | "
            f"{_fmt_signed(r.get('Calib_ID_Impaired_PBCH_dB'))} | {_fmt(r.get('Calib_ID_Impaired_Cond_BLER_Pct'), 2)} | "
            f"{_fmt_signed(r.get('OOD_Veh_120kmh_PBCH_dB'))} | {_fmt_signed(r.get('OOD_Clean_10Prof_PBCH_dB'))} | "
            f"{_fmt_signed(r.get('NRdump_Overall_DD_NMSE_dB'))} |"
        )
    lines.extend(
        [
            "",
            f"- **Delta (`CE-ViT v2 L=2 ZF+RMS` minus `PatchMixer posO ZF+RMS`)**: "
            f"Calib Clean NMSE `{_diff(cevit.get('Calib_ID_Clean_PBCH_dB'), pm.get('Calib_ID_Clean_PBCH_dB'))} dB`, "
            f"Calib Impaired NMSE `{_diff(cevit.get('Calib_ID_Impaired_PBCH_dB'), pm.get('Calib_ID_Impaired_PBCH_dB'))} dB`, "
            f"Calib Impaired Cond BLER `{_diff(cevit.get('Calib_ID_Impaired_Cond_BLER_Pct'), pm.get('Calib_ID_Impaired_Cond_BLER_Pct'))} pp`, "
            f"NRdump DD-NMSE `{_diff(cevit.get('NRdump_Overall_DD_NMSE_dB'), pm.get('NRdump_Overall_DD_NMSE_dB'))} dB`.",
            "",
            "## Section 2: Before/After NRdump Calibration Leap (`run_08b` vs `run_09`)",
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
            f"- **Before/After Calibration Delta (`run_09 cevit_v2_L2_zf_rms` minus `run_08b_L2_zf_rms`)**: "
            f"Overall DD-NMSE `{_diff(cevit.get('NRdump_Overall_DD_NMSE_dB'), r08b.get('NRdump_Overall_DD_NMSE_dB'))} dB`, "
            f"Overall EVM `{_diff(cevit.get('NRdump_Overall_EVM_Pct'), r08b.get('NRdump_Overall_EVM_Pct'))} pp`.",
            "",
            "## Section 3: Real NRdump Shared-Sync AWGN Noise-Loading Sweep",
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
            "## Section 4: Complexity & Inference Latency",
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
        description="Run 09: NRdump-Calibrated Wide Benchmark & Teacher Qualification."
    )
    parser.add_argument("--out-dir", type=Path, default=Path(DEFAULT_OUT_DIR))
    parser.add_argument("--num-realizations", type=int, default=20000)
    parser.add_argument("--data-batch-size", type=int, default=256)
    parser.add_argument("--run01-h5", type=Path, default=Path(DEFAULT_RUN01_H5))
    parser.add_argument("--run02-h5", type=Path, default=Path(DEFAULT_RUN02_H5))
    parser.add_argument("--veh-h5", type=Path, default=Path(DEFAULT_RUN02_VEH_H5))
    parser.add_argument("--nrdump-root", type=Path, default=Path(DEFAULT_NRDUMP_ROOT))
    parser.add_argument("--ckpt-run08b", type=Path, default=Path(DEFAULT_CKPT_RUN08B))

    parser.add_argument("--clean-ratio", type=float, default=CLEAN_RATIO)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=RUN09_SEED)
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

    if not args.ckpt_run08b.is_file():
        raise FileNotFoundError(
            f"Required read-only run_08b baseline checkpoint not found: {args.ckpt_run08b}"
        )

    print(
        f"=== Run 09: NRdump-Calibrated Wide Benchmark | device={dev} | out={out_dir} ==="
    )

    # ------------------------------------------------------------------
    # Stage 0: Generate Zero-Leakage NRdump-Calibrated Wide HDF5
    # ------------------------------------------------------------------
    calib_h5 = generate_calibrated_dataset(
        out_h5=out_dir / "dataset_calibrated.h5",
        num_realizations=int(args.num_realizations),
        seed=int(args.seed),
        device=str(args.device),
        batch_size=int(args.data_batch_size),
        resume=bool(args.resume),
    )

    # ------------------------------------------------------------------
    # Stage 1: Train 3 Models on Deterministic 15% Clean + 85% RF v2
    # ------------------------------------------------------------------
    new_ckpts: dict[str, Path] = {}
    for spec in RUN09_SPECS:
        run_dir = out_dir / spec.run_name
        _train_single_run09_model(
            spec=spec,
            run_dir=run_dir,
            train_h5=calib_h5,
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
    # Stage 2: Load 4 DL Models + Complexity + Classical Bounds + Eval
    # ------------------------------------------------------------------
    print("\n=== Stage 2: Loading 4 DL Models & Profiling Complexity ===")
    all_ckpt_entries: list[tuple[str, str, str, Path]] = [
        (s.run_name, s.display_label, s.short_label, new_ckpts[s.run_name])
        for s in RUN09_SPECS
    ] + [
        (REUSED_RUN08B_KEY, REUSED_RUN08B_LABEL, "08b L2 Before", args.ckpt_run08b),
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
            f"  Loaded {key}: model={info.get('model_name')}, input_repr={info['input_repr']}, "
            f"norm_mode={info['norm_mode']}, params={dl_profiles[key]['params']:,}, "
            f"MFLOPs={dl_profiles[key]['flops'] / 1e6:.2f}"
        )

    ls_est = _make_ls_estimator(PILOT_MODE)

    # Leak-free train covariance banks for Empirical Oracle LMMSE (398 RE)
    cov_calib = _build_train_empirical_cov_bank(calib_h5, derotate_cfo_sto=False)
    cov_veh = (
        _build_train_empirical_cov_bank(args.run02_h5, derotate_cfo_sto=False)
        if args.run02_h5.is_file()
        else cov_calib
    )
    cov_run01 = _build_train_empirical_cov_bank(args.run01_h5, derotate_cfo_sto=False)

    # Stage 2A: 4 Synthetic Regimes
    print("\n=== Stage 2A: 4-Regime Synthetic Evaluation ===")
    agg_by_regime: dict[str, dict[str, dict[str, float]]] = {}
    binned_by_regime: dict[str, dict[tuple[str, float], dict[str, float]]] = {}

    _, build_calibrated_dump_like_samples = _import_dump_aware_v2()

    print("[1/4] Calib_ID_Clean (eval_bler=True)...")
    calib_test = _load_test_samples(calib_h5, max_test_samples=args.max_test_samples)
    t_id_clean, _ = evaluate_synthetic(
        calib_test,
        {**dl_estimators, CLS_LS: ls_est, CLS_ORACLE: _make_emp_oracle_estimator(cov_calib)},
        eval_bler=True,
    )
    agg_by_regime["Calib_ID_Clean"] = _aggregate_regime_overall(t_id_clean, eval_bler=True)
    binned_by_regime["Calib_ID_Clean"] = _aggregate_5db_binned(t_id_clean, eval_bler=True)

    print("[2/4] Calib_ID_Impaired (build_calibrated_dump_like_samples, eval_bler=True)...")
    calib_imp_test, _imp_records = build_calibrated_dump_like_samples(
        calib_test, seed=int(args.seed)
    )
    calib_imp_lookup = _build_dump_like_oracle_lookup(calib_test, calib_imp_test)
    t_id_imp, _ = evaluate_synthetic(
        calib_imp_test,
        {
            **dl_estimators,
            CLS_LS: ls_est,
            CLS_ORACLE: _make_emp_oracle_estimator(cov_calib, dump_like_lookup=calib_imp_lookup),
        },
        eval_bler=True,
    )
    agg_by_regime["Calib_ID_Impaired"] = _aggregate_regime_overall(t_id_imp, eval_bler=True)
    binned_by_regime["Calib_ID_Impaired"] = _aggregate_5db_binned(t_id_imp, eval_bler=True)

    print("[3/4] OOD_Veh_120kmh (eval_bler=False)...")
    veh_test = _load_test_samples(args.veh_h5, max_test_samples=args.max_test_samples)
    t_veh, _ = evaluate_synthetic(
        veh_test,
        {**dl_estimators, CLS_LS: ls_est, CLS_ORACLE: _make_emp_oracle_estimator(cov_veh)},
        eval_bler=False,
    )
    agg_by_regime["OOD_Veh_120kmh"] = _aggregate_regime_overall(t_veh, eval_bler=False)
    binned_by_regime["OOD_Veh_120kmh"] = _aggregate_5db_binned(t_veh, eval_bler=False)

    print("[4/4] OOD_Clean_10Prof (eval_bler=False)...")
    clean_10prof_test = _load_test_samples(args.run01_h5, max_test_samples=args.max_test_samples)
    t_ood_clean, _ = evaluate_synthetic(
        clean_10prof_test,
        {**dl_estimators, CLS_LS: ls_est, CLS_ORACLE: _make_emp_oracle_estimator(cov_run01)},
        eval_bler=False,
    )
    agg_by_regime["OOD_Clean_10Prof"] = _aggregate_regime_overall(t_ood_clean, eval_bler=False)
    binned_by_regime["OOD_Clean_10Prof"] = _aggregate_5db_binned(t_ood_clean, eval_bler=False)

    # Stage 2B: Real NRdump 26-Window DD-NMSE
    print("\n=== Stage 2B: Real NRdump 26-Window DD-NMSE (Read-Only) ===")
    evaluate_nrdump_dd_nmse = _import_nrdump_dd()
    nrdump_estimators = {**dl_estimators, CLS_LS: ls_est}
    dd_res = evaluate_nrdump_dd_nmse(
        estimators=nrdump_estimators,
        nrdump_root=args.nrdump_root,
        max_captures=args.max_nrdump_captures,
    )
    dd_summary = dd_res.get("summary", {})
    dd_by_op = dd_res.get("by_operator", {})

    # Stage 2C: Real NRdump Shared-Sync AWGN Noise-Loading Sweep
    sweep_rows: list[dict[str, Any]] = []
    if not args.skip_nrdump_sweep:
        snr_grid = [float(s.strip()) for s in args.nrdump_snr_grid.split(",") if s.strip()]
        print(
            f"\n=== Stage 2C: Real NRdump Shared-Sync AWGN Sweep "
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
        print("\n=== Stage 2C: Skipped Real NRdump AWGN Sweep (--skip-nrdump-sweep) ===")

    sweep_map = _aggregate_nrdump_sweep(sweep_rows)

    # ------------------------------------------------------------------
    # Stage 3: Save 8 Publication Artifacts under <out_dir>/ablation_summary/
    # ------------------------------------------------------------------
    print("\n=== Stage 3: Saving 8 Publication Artifacts ===")
    dl_keys = [k for k, _, _, _ in all_ckpt_entries]
    ordered_all = dl_keys + [CLS_LS, CLS_ORACLE]
    ordered_nrdump = dl_keys + [CLS_LS]

    summary_rows: list[dict[str, Any]] = []
    long_synth_rows: list[dict[str, Any]] = []
    for key in ordered_all:
        info = dl_infos.get(key, {})
        prof = dl_profiles.get(key, {})
        ov_dd = dd_summary.get(key, {})
        op_dd = dd_by_op.get(key, {})
        sw_m5 = sweep_map.get((key, -5.0), {})
        sw_0 = sweep_map.get((key, 0.0), {})

        c_clean = agg_by_regime["Calib_ID_Clean"][key]
        c_imp = agg_by_regime["Calib_ID_Impaired"][key]
        o_veh = agg_by_regime["OOD_Veh_120kmh"][key]
        o_clean = agg_by_regime["OOD_Clean_10Prof"][key]

        flops = prof.get("flops")
        summary_rows.append(
            {
                "model": key,
                "model_name": info.get("model_name", "classical"),
                "input_repr": info.get("input_repr", "398_RE"),
                "norm_mode": info.get("norm_mode", "none"),
                "params": prof.get("params", ""),
                "mflops": round(float(flops) / 1e6, 3) if flops is not None else "",
                "cpu_ms": round(float(prof["cpu_latency_ms"]), 4) if "cpu_latency_ms" in prof else "",
                "gpu_ms": round(float(prof["gpu_latency_ms"]), 4) if ("gpu_latency_ms" in prof and math.isfinite(prof["gpu_latency_ms"])) else "",
                "Calib_ID_Clean_PBCH_dB": round(float(c_clean["NMSE_PBCH_dB"]), 4),
                "Calib_ID_Clean_Cond_BLER_Pct": round(float(c_clean["Conditional_BLER_Pct"]), 4),
                "Calib_ID_Impaired_PBCH_dB": round(float(c_imp["NMSE_PBCH_dB"]), 4),
                "Calib_ID_Impaired_Cond_BLER_Pct": round(float(c_imp["Conditional_BLER_Pct"]), 4),
                "OOD_Veh_120kmh_PBCH_dB": round(float(o_veh["NMSE_PBCH_dB"]), 4),
                "OOD_Clean_10Prof_PBCH_dB": round(float(o_clean["NMSE_PBCH_dB"]), 4),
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
            long_synth_rows.append(
                {
                    "regime": rk,
                    "estimator": key,
                    "N_Trials": int(rec["N_Trials"]),
                    "NMSE_PBCH_dB": round(float(rec["NMSE_PBCH_dB"]), 4),
                    "NMSE_Full_dB": round(float(rec["NMSE_Full_dB"]), 4),
                    "Conditional_BLER_Pct": (
                        round(float(rec["Conditional_BLER_Pct"]), 4)
                        if math.isfinite(float(rec["Conditional_BLER_Pct"]))
                        else ""
                    ),
                    "Overall_BLER_Pct": (
                        round(float(rec["Overall_BLER_Pct"]), 4)
                        if math.isfinite(float(rec["Overall_BLER_Pct"]))
                        else ""
                    ),
                    "EVM_Pct": (
                        round(float(rec["EVM_Pct"]), 4)
                        if math.isfinite(float(rec["EVM_Pct"]))
                        else ""
                    ),
                }
            )

    _write_csv(
        summary_dir / "run09_summary.csv",
        list(summary_rows[0].keys()),
        summary_rows,
    )
    _write_csv(
        summary_dir / "run09_synthetic_nmse_bler.csv",
        [
            "regime",
            "estimator",
            "N_Trials",
            "NMSE_PBCH_dB",
            "NMSE_Full_dB",
            "Conditional_BLER_Pct",
            "Overall_BLER_Pct",
            "EVM_Pct",
        ],
        long_synth_rows,
    )
    _write_nrdump_dd_summary_csv(
        dd_res,
        ordered_nrdump,
        summary_dir / "run09_nrdump_dd_summary.csv",
    )
    _write_nrdump_awgn_sweep_csv(
        sweep_rows,
        summary_dir / "run09_nrdump_awgn_sweep.csv",
    )
    _write_report_md(
        out_path=summary_dir / "run09_report.md",
        summary_rows=summary_rows,
        dd_res=dd_res,
        sweep_rows=sweep_rows,
        ordered_all=ordered_all,
        ordered_nrdump=ordered_nrdump,
        display_labels=display_labels,
        args=args,
    )
    _plot_nmse_and_bler_vs_snr(
        binned_by_regime=binned_by_regime,
        ordered_all=ordered_all,
        display_labels=display_labels,
        out_path=summary_dir / "fig_run09_nmse_and_bler_vs_snr.png",
    )
    _plot_nrdump_before_after(
        dd_res=dd_res,
        ordered_keys=ordered_nrdump,
        display_labels=display_labels,
        out_path=summary_dir / "fig_run09_nrdump_before_after.png",
    )
    _plot_nrdump_awgn_sweep(
        sweep_rows=sweep_rows,
        ordered_keys=ordered_nrdump,
        display_labels=display_labels,
        out_path=summary_dir / "fig_run09_nrdump_awgn_sweep.png",
    )

    print(f"=== Run 09 Complete! All 8 artifacts saved to {summary_dir} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
