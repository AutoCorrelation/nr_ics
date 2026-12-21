"""End-to-end Phase 1 GPU experiment suite for 3GPP TDL-B and TDL-D SSB channel estimation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.baselines.estimators import (
    LSChannelEstimator,
    NominalMismatchedLMMSE2DEstimator,
    PluginLMMSE1DEstimator,
    PluginLMMSE2DEstimator,
)
from src.data.dataset import load_channel_cache, save_channel_cache, split_chronological, verify_zero_leakage
from src.data.tdl_generator import generate_tdl_ssb_sequence
from src.eval.complexity import (
    benchmark_cuda_latency_ms,
    compute_1d_lmmse_complexity,
    compute_full_filter_complexity,
    compute_ls_complexity,
    compute_ra_filter_complexity,
)
from src.eval.metrics import evaluate_predictions
from src.eval.runner import (
    evaluate_snr_sweep,
    generate_noisy_pilots,
    train_ammse,
    train_ra_ammse,
)
from src.models.ammse import AMMSEModel
from src.models.ra_ammse import RAModule
from src.standard.ssb import SSBGridSpec, vec_grid
from src.utils.config import load_config
from src.utils.device import configure_sionna_device
from src.utils.logging import get_logger
from src.utils.seed import seed_everything


def _write_csv_json(rows: list[dict[str, Any]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    csv_path.with_suffix(".json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def _load_or_generate_split(cfg: dict[str, Any], dev: str, logger: Any):
    tdl = str(cfg["tdl_model"]).lower()
    grid_mode = str(cfg.get("grid_mode", "pbch_symbols"))
    num_train = int(cfg["num_train"])
    num_val = int(cfg["num_val"])
    num_test = int(cfg["num_test"])
    total = num_train + num_val + num_test

    cache_path = Path(f"data/processed/tdl_{tdl}_{grid_mode}_{total}.pt")
    if cache_path.exists():
        logger.info("Loading cached dataset from %s", cache_path)
        data = load_channel_cache(cache_path)
    else:
        logger.info("Generating %d frames for TDL-%s on %s", total, cfg["tdl_model"], dev)
        data = generate_tdl_ssb_sequence(
            tdl_model=str(cfg["tdl_model"]),
            num_frames=total,
            carrier_frequency_hz=float(cfg.get("carrier_frequency_hz", 3.5e9)),
            scs_hz=float(cfg.get("scs_hz", 30000.0)),
            delay_spread_s=float(cfg.get("delay_spread_s", 100e-9)),
            speed_kmh=float(cfg.get("speed_kmh", 30.0)),
            grid_mode=grid_mode,
            nonstationary_drift=bool(cfg.get("nonstationary_drift", True)),
            seed=int(cfg.get("seed", 42)),
            device=dev,
        )
        save_channel_cache(cache_path, data)
    split = split_chronological(data, num_train=num_train, num_val=num_val, num_test=num_test)
    verify_zero_leakage(split)
    return split


def _plot_nmse_vs_snr(rows: list[dict[str, Any]], title: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    methods_order = [
        ("LS", "--", "o"),
        ("1D-LMMSE", "-.", "s"),
        ("Nominal-Mismatched 2D-LMMSE", ":", "^"),
        ("Sample Plug-in 2D-LMMSE", "-", "d"),
        ("A-MMSE", "-", "o"),
        ("RA-A-MMSE (r=72)", "--", "v"),
        ("RA-A-MMSE (r=36)", "--", "<"),
        ("RA-A-MMSE (r=14)", "--", ">"),
        ("Test-Pop Oracle LMMSE [Ref]", ":", "*"),
        ("Per-Frame Oracle LMMSE [Ref]", ":", "P"),
    ]
    plt.figure(figsize=(9, 6))
    for method, ls, marker in methods_order:
        sub = sorted([r for r in rows if r["method"] == method], key=lambda x: x["snr_db"])
        if not sub:
            continue
        snrs = [r["snr_db"] for r in sub]
        vals = [r["nmse_full_db"] for r in sub]
        plt.plot(snrs, vals, linestyle=ls, marker=marker, linewidth=1.8, markersize=5, label=method)
    plt.xlabel("SNR (dB)")
    plt.ylabel("NMSE (dB)")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(fontsize=8, loc="best")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _plot_loss_ablation(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7.5, 5))
    for loss_type, marker in [("mse", "o"), ("huber", "s")]:
        sub = sorted([r for r in rows if r["loss_type"] == loss_type], key=lambda x: x["snr_db"])
        plt.plot(
            [r["snr_db"] for r in sub],
            [r["nmse_full_db"] for r in sub],
            marker=marker,
            linewidth=2.0,
            label=f"A-MMSE ({loss_type.upper()})",
        )
    plt.xlabel("SNR (dB)")
    plt.ylabel("NMSE (dB)")
    plt.title("TDL-D Loss Ablation: MSE vs Huber (delta=1.0)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _plot_snr_mismatch(rows: list[dict[str, Any]], title: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5.5))
    train_snrs = sorted({r["train_snr_db"] for r in rows})
    for t_snr in train_snrs:
        sub = sorted([r for r in rows if r["train_snr_db"] == t_snr], key=lambda x: x["eval_snr_db"])
        plt.plot(
            [r["eval_snr_db"] for r in sub],
            [r["nmse_full_db"] for r in sub],
            marker="o",
            linewidth=1.8,
            label=f"Trained @ {int(t_snr)} dB",
        )
    plt.xlabel("Evaluation SNR (dB)")
    plt.ylabel("NMSE (dB)")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _plot_complexity(comp_rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8.5, 5.5))
    for row in comp_rows:
        plt.scatter(row["flops"] / 1e3, row["avg_nmse_db"], s=90)
        plt.annotate(
            row["method"],
            (row["flops"] / 1e3, row["avg_nmse_db"]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=8,
        )
    plt.xscale("log")
    plt.xlabel("Inference FLOPs per Frame (x10^3 real FLOPs, log scale)")
    plt.ylabel("Average NMSE across SNRs (dB)")
    plt.title("Complexity vs. Estimation Accuracy Trade-off (TDL-B & TDL-D Avg)")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def run_channel_suite(
    cfg_path: str,
    dev: str,
    logger: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[float, torch.Tensor], dict[float, dict[int, tuple[torch.Tensor, torch.Tensor]]], Any]:
    cfg = load_config(cfg_path)
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    tdl = str(cfg["tdl_model"]).lower()

    split = _load_or_generate_split(cfg, dev, logger)
    spec = SSBGridSpec(
        pci=int(cfg.get("pci", 0)),
        grid_mode=str(cfg.get("grid_mode", "pbch_symbols")),
        device=dev,
    )
    snr_list = [float(s) for s in cfg["eval"]["snr_sweep_db"]]
    ranks_list = [list(r) for r in cfg["model"].get("ra_ranks_list", [[72], [72, 36], [72, 36, 14]])]

    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    ammse_filters: dict[float, torch.Tensor] = {}
    ra_factors: dict[float, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}

    for snr_db in snr_list:
        logger.info("[TDL-%s] Training A-MMSE at SNR=%.1f dB", cfg["tdl_model"], snr_db)
        res = train_ammse(
            cfg=cfg,
            H_train=split.train["H"],
            H_val=split.val["H"],
            spec=spec,
            snr_db=snr_db,
            device=dev,
            loss_type="mse",
            seed=seed,
        )
        W_ammse = res["W_ammse"]
        assert W_ammse is not None
        ammse_filters[snr_db] = W_ammse.cpu()
        torch.save(
            {"W_ammse": W_ammse.cpu(), "best_val_loss": res["best_val_loss"], "best_epoch": res["best_epoch"]},
            models_dir / f"ammse_tdl_{tdl}_snr{int(round(snr_db))}_mse.pt",
        )

        ra_factors[snr_db] = {}
        for rank_seq in ranks_list:
            r = int(rank_seq[-1])
            logger.info("[TDL-%s] Training RA-A-MMSE ranks=%s at SNR=%.1f dB", cfg["tdl_model"], rank_seq, snr_db)
            ra_res = train_ra_ammse(
                cfg=cfg,
                W_ammse=W_ammse,
                ranks=rank_seq,
                H_train=split.train["H"],
                H_val=split.val["H"],
                spec=spec,
                snr_db=snr_db,
                device=dev,
                loss_type="mse",
                seed=seed,
            )
            A, B, svd_err = ra_res["A"].cpu(), ra_res["B"].cpu(), ra_res["svd_err"]
            if svd_err >= 1e-4:
                raise RuntimeError(f"SVD error {svd_err:.3e} >= 1e-4 for TDL-{tdl} snr={snr_db} r={r}")
            ra_factors[snr_db][r] = (A, B)
            torch.save(
                {"A": A, "B": B, "svd_err": svd_err, "ranks": rank_seq},
                models_dir / f"ra_tdl_{tdl}_snr{int(round(snr_db))}_r{r}.pt",
            )

    sweep_rows = evaluate_snr_sweep(
        H_train=split.train["H"],
        H_test=split.test["H"],
        spec=spec,
        snr_list=snr_list,
        ammse_filters=ammse_filters,
        ra_factors=ra_factors,
        device=dev,
        seed=seed,
    )
    _write_csv_json(sweep_rows, Path(f"reports/phase1_snr_sweep_tdl_{tdl}.csv"))
    _plot_nmse_vs_snr(
        sweep_rows,
        title=f"SSB PBCH Channel Estimation NMSE vs. SNR (3GPP TDL-{cfg['tdl_model']})",
        out_path=Path(f"reports/figures/nmse_vs_snr_tdl_{tdl}.png"),
    )

    # SNR mismatch evaluation (models trained at 0, 15, 30 dB evaluated across 0..30 dB)
    mismatch_train_snrs = [float(s) for s in cfg["eval"].get("snr_mismatch_train_db", [0, 15, 30])]
    H_test_dev = split.test["H"].to(device=dev, dtype=torch.complex64)
    h_test_vec = vec_grid(H_test_dev)
    mismatch_rows: list[dict[str, Any]] = []
    for eval_snr in snr_list:
        r_p_test, _, _ = generate_noisy_pilots(
            H_test_dev,
            spec,
            snr_db=eval_snr,
            seed=seed + 200000 + int(round(eval_snr * 100)),
            device=dev,
        )
        for train_snr in mismatch_train_snrs:
            W = ammse_filters[train_snr].to(dev)
            with torch.no_grad():
                h_pred = AMMSEModel.apply_linear_filter(W, r_p_test)
                metrics = evaluate_predictions(h_pred, h_test_vec, spec.pbch_flat_indices)
            mismatch_rows.append(
                {
                    "train_snr_db": train_snr,
                    "eval_snr_db": eval_snr,
                    "nmse_full": metrics["nmse_full"],
                    "nmse_full_db": metrics["nmse_full_db"],
                    "nmse_pbch": metrics["nmse_pbch"],
                    "nmse_pbch_db": metrics["nmse_pbch_db"],
                }
            )
    _write_csv_json(mismatch_rows, Path(f"reports/phase1_snr_mismatch_tdl_{tdl}.csv"))
    _plot_snr_mismatch(
        mismatch_rows,
        title=f"A-MMSE SNR Mismatch Robustness (TDL-{cfg['tdl_model']})",
        out_path=Path(f"reports/figures/snr_mismatch_tdl_{tdl}.png"),
    )
    return sweep_rows, mismatch_rows, ammse_filters, ra_factors, split


def main() -> None:
    logger = get_logger("phase1_experiments")
    dev = configure_sionna_device(None)
    logger.info("Running Phase 1 GPU experiments on device: %s", dev)

    # 1. TDL-B suite
    rows_b, _, filters_b, ra_b, split_b = run_channel_suite(
        "configs/tdl_b_3p5g_1t1r.json", dev, logger
    )
    # 2. TDL-D suite
    rows_d, _, filters_d, ra_d, split_d = run_channel_suite(
        "configs/tdl_d_3p5g_1t1r.json", dev, logger
    )

    # 3. Loss ablation (MSE vs Huber delta=1.0) on TDL-D
    cfg_d = load_config("configs/tdl_d_3p5g_1t1r.json")
    seed_d = int(cfg_d.get("seed", 42))
    spec_d = SSBGridSpec(pci=int(cfg_d.get("pci", 0)), grid_mode=str(cfg_d.get("grid_mode", "pbch_symbols")), device=dev)
    snr_list = [float(s) for s in cfg_d["eval"]["snr_sweep_db"]]
    H_test_d = split_d.test["H"].to(device=dev, dtype=torch.complex64)
    h_test_d_vec = vec_grid(H_test_d)

    ablation_rows: list[dict[str, Any]] = []
    for row in rows_d:
        if row["method"] == "A-MMSE":
            ablation_rows.append(
                {
                    "snr_db": row["snr_db"],
                    "loss_type": "mse",
                    "nmse_full": row["nmse_full"],
                    "nmse_full_db": row["nmse_full_db"],
                    "nmse_pbch": row["nmse_pbch"],
                    "nmse_pbch_db": row["nmse_pbch_db"],
                }
            )
    for snr_db in snr_list:
        logger.info("[TDL-D] Training Huber A-MMSE at SNR=%.1f dB", snr_db)
        res_h = train_ammse(
            cfg=cfg_d,
            H_train=split_d.train["H"],
            H_val=split_d.val["H"],
            spec=spec_d,
            snr_db=snr_db,
            device=dev,
            loss_type="huber",
            seed=seed_d,
        )
        W_h = res_h["W_ammse"]
        assert W_h is not None
        r_p_test, _, _ = generate_noisy_pilots(
            H_test_d, spec_d, snr_db=snr_db, seed=seed_d + 200000 + int(round(snr_db * 100)), device=dev
        )
        with torch.no_grad():
            h_pred = AMMSEModel.apply_linear_filter(W_h.to(dev), r_p_test)
            metrics = evaluate_predictions(h_pred, h_test_d_vec, spec_d.pbch_flat_indices)
        ablation_rows.append(
            {
                "snr_db": snr_db,
                "loss_type": "huber",
                "nmse_full": metrics["nmse_full"],
                "nmse_full_db": metrics["nmse_full_db"],
                "nmse_pbch": metrics["nmse_pbch"],
                "nmse_pbch_db": metrics["nmse_pbch_db"],
            }
        )
    _write_csv_json(ablation_rows, Path("reports/phase1_loss_ablation_tdl_d.csv"))
    _plot_loss_ablation(ablation_rows, Path("reports/figures/huber_vs_mse_tdl_d.png"))

    # 4. Complexity & latency table
    nm = spec_d.n_subcarriers * spec_d.n_symbols
    num_pilots = spec_d.num_pilots
    pilot_counts = [len(p) for p in spec_d.pilot_subcarriers_per_symbol]

    r_p_bench = torch.randn(256, num_pilots, dtype=torch.complex64, device=dev)
    ls_est = LSChannelEstimator(spec_d)
    plugin_1d = PluginLMMSE1DEstimator()
    plugin_1d.fit(split_d.train["H"][:512].to(dev), spec_d)
    nom_2d = NominalMismatchedLMMSE2DEstimator(spec=spec_d)
    plug_2d = PluginLMMSE2DEstimator()
    plug_2d.fit(vec_grid(split_d.train["H"][:512].to(dev)), spec_d.pilot_flat_indices)

    W_15 = filters_d[15.0].to(dev)
    W_nom_15 = nom_2d.get_filter(10.0 ** (-15.0 / 10.0)).to(dev)
    W_plug_15 = plug_2d.get_filter(10.0 ** (-15.0 / 10.0)).to(dev)

    def _avg_nmse_db(rows: list[dict[str, Any]], method: str) -> float:
        vals = [r["nmse_full_db"] for r in rows if r["method"] == method]
        return float(sum(vals) / max(len(vals), 1))

    comp_specs = [
        ("LS", compute_ls_complexity(spec_d.n_subcarriers, pilot_counts, num_pilots), lambda: ls_est.estimate(r_p_bench)),
        ("1D-LMMSE", compute_1d_lmmse_complexity(spec_d.n_subcarriers, pilot_counts), lambda: plugin_1d.estimate(r_p_bench, 0.0316)),
        ("Nominal-Mismatched 2D-LMMSE", compute_full_filter_complexity(nm, num_pilots), lambda: r_p_bench @ W_nom_15.T),
        ("Sample Plug-in 2D-LMMSE", compute_full_filter_complexity(nm, num_pilots), lambda: r_p_bench @ W_plug_15.T),
        ("A-MMSE", compute_full_filter_complexity(nm, num_pilots), lambda: AMMSEModel.apply_linear_filter(W_15, r_p_bench)),
    ]
    for rank in [72, 36, 14]:
        A_r, B_r = ra_d[15.0][rank]
        A_dev, B_dev = A_r.to(dev), B_r.to(dev)
        comp_specs.append(
            (
                f"RA-A-MMSE (r={rank})",
                compute_ra_filter_complexity(nm, num_pilots, rank),
                lambda a=A_dev, b=B_dev: RAModule.apply_ra_filter(a, b, r_p_bench),
            )
        )

    comp_rows: list[dict[str, Any]] = []
    for method, c_dict, bench_fn in comp_specs:
        lat_ms = benchmark_cuda_latency_ms(bench_fn, warmup=10, iters=50)
        avg_b = _avg_nmse_db(rows_b, method)
        avg_d = _avg_nmse_db(rows_d, method)
        comp_rows.append(
            {
                "method": method,
                "flops": c_dict["flops"],
                "real_params": c_dict["real_params"],
                "memory_mb": c_dict["memory_mb"],
                "latency_ms": lat_ms,
                "avg_nmse_tdl_b_db": avg_b,
                "avg_nmse_tdl_d_db": avg_d,
                "avg_nmse_db": 0.5 * (avg_b + avg_d),
            }
        )
    _write_csv_json(comp_rows, Path("reports/phase1_complexity.csv"))
    _plot_complexity(comp_rows, Path("reports/figures/complexity_tradeoff.png"))
    logger.info("Phase 1 experiments completed successfully.")


if __name__ == "__main__":
    main()
