"""CLI for USRP n78 Step 1 multi-PCI LS-2D A-MMSE training and PBCH-432 NMSE / BLER evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.data.dataset import split_by_trajectory, verify_zero_leakage
from src.data.scenarios import generate_scenario_dataset
from src.eval.step1_runner import evaluate_step1_nmse_and_bler, train_ammse_ls2d_step1
from src.utils.device import configure_sionna_device
from src.utils.seed import seed_everything


def _load_or_generate_dataset(
    scenario_name: str,
    data_cfg: dict[str, Any],
    seed: int,
    device: str,
    cache_dir: Path,
) -> dict[str, Any]:
    n_traj = int(data_cfg["num_trajectories"])
    cache_path = cache_dir / f"{scenario_name}_{n_traj}t_seed{seed}.pt"
    if cache_path.exists():
        print(f"[Data] Loading cached dataset: {cache_path}")
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    print(f"[Data] Generating {scenario_name} ({n_traj} independent trajectories, seed={seed})...")
    t0 = time.perf_counter()
    ds = generate_scenario_dataset(
        scenario=scenario_name,
        num_trajectories=n_traj,
        frames_per_traj=int(data_cfg.get("frames_per_traj", 1)),
        apply_impairments=bool(data_cfg.get("apply_impairments", True)),
        stratify_pci=bool(data_cfg.get("stratify_pci", True)),
        num_param_buckets=int(data_cfg.get("num_param_buckets", 40)),
        seed=seed,
        device=device,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ds, cache_path)
    print(f"[Data] Saved {cache_path} ({time.perf_counter() - t0:.1f}s)")
    return ds


def _save_reports(
    rows: list[dict[str, Any]],
    scenario_name: str,
    reports_dir: Path,
) -> tuple[Path, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / f"step1_usrp_pbch_bler_{scenario_name}.csv"
    json_path = reports_dir / f"step1_usrp_pbch_bler_{scenario_name}.json"

    fieldnames = [
        "snr_db",
        "method",
        "nmse_pbch_db",
        "nmse_full_db",
        "bler",
        "crc_pass_rate",
        "mib_exact_match",
        "evm_pct",
        "n_errors",
        "n_trials",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    serializable_rows = []
    for r in rows:
        item = dict(r)
        for k in ("nmse_pbch_db", "nmse_full_db"):
            if isinstance(item[k], float) and not math.isfinite(item[k]):
                item[k] = None
        serializable_rows.append(item)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"scenario": scenario_name, "rows": serializable_rows}, f, indent=2)

    return csv_path, json_path


def _plot_nmse_and_bler(
    rows: list[dict[str, Any]],
    scenario_name: str,
    fig_dir: Path,
    bler_target: float = 0.01,
) -> Path:
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / f"step1_nmse_bler_{scenario_name}.png"

    methods_order = [
        "LS + 1D Linear",
        "LS + 2D Linear",
        "LS + FIR (OAI filt8)",
        "1D-LMMSE",
        "Nominal-Mismatched 2D-LMMSE",
        "Sample 2D-LMMSE (on H_init)",
        "Sample 2D-LMMSE (on r_p)",
        "A-MMSE (LS-2D + global_token)",
        "Empirical 2D-LMMSE [Ref]",
        "Perfect CSI [Ref]",
    ]
    present = [m for m in methods_order if any(r["method"] == m for r in rows)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=150)

    for m in present:
        m_rows = sorted((r for r in rows if r["method"] == m), key=lambda x: x["snr_db"])
        snrs = [r["snr_db"] for r in m_rows]
        nmse_pbch = [r["nmse_pbch_db"] for r in m_rows]
        blers = [max(r["bler"], 1e-4) for r in m_rows]

        is_ammse = "A-MMSE" in m
        is_ref = "[Ref]" in m
        lw = 2.6 if is_ammse else (1.8 if is_ref else 1.5)
        ls = "--" if is_ref else "-"
        marker = "o" if is_ammse else ("s" if "Sample" in m else "^")

        if m != "Perfect CSI [Ref]":
            ax1.plot(snrs, nmse_pbch, label=m, linewidth=lw, linestyle=ls, marker=marker, markersize=5)
        ax2.semilogy(snrs, blers, label=m, linewidth=lw, linestyle=ls, marker=marker, markersize=5)

    ax1.set_title(f"{scenario_name} — PBCH-432 NMSE vs SNR")
    ax1.set_xlabel("SNR (dB)")
    ax1.set_ylabel("PBCH-432 NMSE (dB)")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=8, loc="best")

    ax2.axhline(bler_target, color="red", linestyle=":", linewidth=1.4, label=f"Target BLER ({bler_target*100:.0f}%)")
    ax2.set_title(f"{scenario_name} — PBCH BLER (MIB CRC) vs SNR")
    ax2.set_xlabel("SNR (dB)")
    ax2.set_ylabel("BLER (log scale, floor=1e-4)")
    ax2.set_ylim(1e-4, 1.1)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=8, loc="best")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run USRP n78 Step 1 PBCH BLER & A-MMSE benchmark.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/step1_usrp_n78_pbch_bler.json"),
        help="Path to Step 1 JSON configuration.",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Optional override list of scenario presets.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Load existing A-MMSE checkpoints instead of training.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional epoch count override for A-MMSE training.",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    device = configure_sionna_device(cfg.get("device", "cuda:0"))
    print(f"[Setup] Device={device}, seed={seed}")

    scenarios = args.scenarios if args.scenarios else list(cfg["scenarios"])
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    pbch_cfg = cfg["pbch"]
    snr_list = [float(s) for s in cfg["snr_db_list"]]
    grid_mode = str(data_cfg.get("grid_mode", "pbch_symbols"))

    cache_dir = Path("data/processed")
    models_dir = Path("models")
    reports_dir = Path("reports")
    fig_dir = reports_dir / "figures"
    models_dir.mkdir(parents=True, exist_ok=True)

    for scenario_name in scenarios:
        print(f"\n==================== {scenario_name} ====================")
        ds = _load_or_generate_dataset(scenario_name, data_cfg, seed=seed, device=device, cache_dir=cache_dir)
        splits = split_by_trajectory(
            ds,
            num_train_traj=int(data_cfg["train_trajectories"]),
            num_val_traj=int(data_cfg["val_trajectories"]),
            num_test_traj=int(data_cfg["test_trajectories"]),
        )
        verify_zero_leakage(splits)

        H_train, pci_train = splits.train["H"], splits.train["pci"]
        H_val, pci_val = splits.val["H"], splits.val["pci"]
        H_test, pci_test = splits.test["H"], splits.test["pci"]

        ckpt_path = models_dir / f"step1_{scenario_name}_ammse_ls2d.pt"
        ammse_filters: dict[float, torch.Tensor] = {}

        if args.skip_train and ckpt_path.exists():
            print(f"[Train] Loading saved filters from {ckpt_path}")
            saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            ammse_filters = {float(k): v for k, v in saved["filters"].items()}
        else:
            train_meta: dict[str, Any] = {}
            for snr_db in snr_list:
                t0 = time.perf_counter()
                res = train_ammse_ls2d_step1(
                    H_train=H_train,
                    pci_train=pci_train,
                    H_val=H_val,
                    pci_val=pci_val,
                    snr_db=snr_db,
                    model_cfg=model_cfg,
                    grid_mode=grid_mode,
                    device=device,
                    seed=seed,
                    epochs_override=args.epochs,
                )
                ammse_filters[snr_db] = res["W_ammse"]
                train_meta[str(snr_db)] = {
                    "best_epoch": res["best_epoch"],
                    "best_val_nmse_pbch_db": res["best_val_nmse_pbch_db"],
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                }
                print(
                    f"[Train] {scenario_name} SNR={snr_db:5.1f} dB | "
                    f"best_ep={res['best_epoch']:3d} | val_pbch_nmse={res['best_val_nmse_pbch_db']:6.2f} dB | "
                    f"time={train_meta[str(snr_db)]['elapsed_s']:.1f}s"
                )
            torch.save(
                {"scenario": scenario_name, "filters": ammse_filters, "train_meta": train_meta},
                ckpt_path,
            )
            print(f"[Train] Saved filters to {ckpt_path}")

        print(f"[Eval] Running PBCH-432 NMSE & Polar SCL-{pbch_cfg['list_size']} BLER sweep...")
        t_eval = time.perf_counter()
        rows = evaluate_step1_nmse_and_bler(
            H_train=H_train,
            pci_train=pci_train,
            H_test=H_test,
            pci_test=pci_test,
            snr_list=snr_list,
            ammse_filters=ammse_filters,
            grid_mode=grid_mode,
            list_size=int(pbch_cfg.get("list_size", 8)),
            l_max=int(pbch_cfg.get("l_max", 8)),
            decode_batch_size=int(pbch_cfg.get("decode_batch_size", 512)),
            device=device,
            seed=seed,
        )
        print(f"[Eval] Completed in {time.perf_counter() - t_eval:.1f}s")

        csv_path, json_path = _save_reports(rows, scenario_name, reports_dir)
        fig_path = _plot_nmse_and_bler(
            rows, scenario_name, fig_dir, bler_target=float(pbch_cfg.get("bler_target", 0.01))
        )
        print(f"[Report] CSV: {csv_path}")
        print(f"[Report] JSON: {json_path}")
        print(f"[Report] Plot: {fig_path}")

        # Print concise summary table at key SNRs
        print(f"\n--- {scenario_name} Summary (PBCH-432 NMSE dB / BLER %) ---")
        for snr_db in snr_list:
            snr_rows = {r["method"]: r for r in rows if r["snr_db"] == snr_db}
            a_r = snr_rows.get("A-MMSE (LS-2D + global_token)")
            h_r = snr_rows.get("Sample 2D-LMMSE (on H_init)")
            s_r = snr_rows.get("Sample 2D-LMMSE (on r_p)")
            l2_r = snr_rows.get("LS + 2D Linear")
            p_r = snr_rows.get("Perfect CSI [Ref]")
            print(
                f"SNR={snr_db:5.1f} dB | "
                f"LS-2D: {l2_r['nmse_pbch_db']:6.2f} dB ({l2_r['bler']*100:5.2f}%) | "
                f"S2D(H_init): {h_r['nmse_pbch_db']:6.2f} dB ({h_r['bler']*100:5.2f}%) | "
                f"A-MMSE: {a_r['nmse_pbch_db']:6.2f} dB ({a_r['bler']*100:5.2f}%) | "
                f"S2D(r_p): {s_r['nmse_pbch_db']:6.2f} dB ({s_r['bler']*100:5.2f}%) | "
                f"PerfCSI BLER: {p_r['bler']*100:5.2f}%"
            )


if __name__ == "__main__":
    main()
