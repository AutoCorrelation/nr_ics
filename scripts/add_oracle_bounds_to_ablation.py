"""Compute exact theoretical lower-bound references (Oracle bounds) on the exact same CRN
splits as ``run_axis_redesign_ablation.py`` and update tables/plots under
``results/axis_redesign_ablation/``.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts.run_axis_redesign_ablation import (
    N_FFT,
    N_SUBCARRIERS,
    N_SYMBOLS,
    OUT_DIR,
    SCENARIOS,
    SNR_LIST,
    decompose_cfo_nmse,
    decompose_rb_boundary_nmse,
)
from scripts.run_step1_assumption_diagnostics import (
    apply_per_v_filter,
    apply_sto_cfo_conditional_lmmse,
    build_lmmse_bank_for_sigma2,
)
from src.baselines.estimators import Empirical2DLMMSELowerBound, OracleLMMSEEstimator
from src.data.dataset import split_by_trajectory, verify_zero_leakage
from src.data.scenarios import apply_sto_cfo_impairments
from src.eval.runner import evaluate_predictions_multi_pci, generate_noisy_pilots_multi_pci
from src.standard.ssb import SSBGridSpec, vec_grid
from src.utils.device import configure_sionna_device
from src.utils.seed import seed_everything


def apply_empirical_oracle_multi_pci(
    H_ref_vec: torch.Tensor,
    rp_te: torch.Tensor,
    pci_te: torch.Tensor,
    sigma2: float,
    device: torch.device,
) -> torch.Tensor:
    """Empirical population 2D-LMMSE lower bound fitted on true test ensemble R_hh."""
    lb = Empirical2DLMMSELowerBound(grid_mode="pbch_symbols").fit(H_ref_vec.to(device))
    W_by_v = {}
    for v in range(4):
        spec = SSBGridSpec(pci=v, grid_mode="pbch_symbols", device=str(device))
        W_by_v[v] = lb.get_filter(spec.pilot_flat_indices, sigma2)
    return apply_per_v_filter(W_by_v, rp_te, pci_te)


def apply_per_frame_oracle_multi_pci(
    H_te_vec: torch.Tensor,
    rp_te: torch.Tensor,
    pci_te: torch.Tensor,
    sigma2: float,
    device: torch.device,
) -> torch.Tensor:
    """Per-frame rank-1 Oracle LMMSE lower bound (IEEE TWC 2026)."""
    B = rp_te.shape[0]
    out = torch.empty((B, N_SUBCARRIERS * N_SYMBOLS), dtype=torch.complex64, device=device)
    v_all = pci_te % 4
    for v in range(4):
        idx = torch.nonzero(v_all == v, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        spec = SSBGridSpec(pci=v, grid_mode="pbch_symbols", device=str(device))
        out[idx] = OracleLMMSEEstimator.estimate_per_frame_oracle(
            H_te_vec[idx], rp_te[idx], spec.pilot_flat_indices, sigma2
        )
    return out


def apply_cond_oracle_test_truth(
    H_clean_te_vec: torch.Tensor,
    rp_te: torch.Tensor,
    pci_te: torch.Tensor,
    sto_te: torch.Tensor,
    cfo_te: torch.Tensor,
    sigma2: float,
    device: torch.device,
) -> torch.Tensor:
    """STO/CFO-Conditional Oracle LMMSE using true test H_clean covariance R_base + true (sto, cfo)."""
    lb = Empirical2DLMMSELowerBound(grid_mode="pbch_symbols").fit(H_clean_te_vec.to(device))
    W_base_by_v = {}
    for v in range(4):
        spec = SSBGridSpec(pci=v, grid_mode="pbch_symbols", device=str(device))
        W_base_by_v[v] = lb.get_filter(spec.pilot_flat_indices, sigma2)
    return apply_sto_cfo_conditional_lmmse(W_base_by_v, rp_te, pci_te, sto_te, cfo_te)


def regenerate_plots_with_oracles(data: dict[str, Any], out_dir: Path) -> None:
    all_rows = data["rows"]
    exp0_data = data["exp0_rb_boundary"]
    ood_rows = data["ood_stress_0db"]
    flops_map = data["flops_map"]

    # 1) Fig Exp 0: RB boundary profile with Oracle lower bounds instead of In-Domain LMMSE
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=False)
    for ax, sc in zip(axes, SCENARIOS):
        sc_lbl = "TDL-B (NLOS)" if "tdl_b" in sc else "TDL-D (LOS)"
        sub = exp0_data[f"{sc}_snr0.0"]
        x = np.arange(12)
        for mname, style, color in [
            ("STO/CFO-Cond Oracle [Bound]", "k--", "#000000"),
            ("Test-Oracle 2D-LMMSE [Bound]", "k:", "#555555"),
            ("Direct-12x1 (Baseline)", "o-", "#1f77b4"),
            ("Direct-12x3 + Mask/Pos", "s--", "#ff7f0e"),
            ("Complex-12x3-Lite + DWConv", "^-", "#2ca02c"),
            ("Coarse Derot + Complex-12x3-Lite", "D-.", "#9467bd"),
        ]:
            if mname in sub:
                ax.plot(x, sub[mname]["per_mod12_db"], style, color=color, label=mname, linewidth=1.6)
        ax.axvspan(-0.4, 1.4, color="red", alpha=0.07, label="RB Edge {0,1,10,11}")
        ax.axvspan(9.6, 11.4, color="red", alpha=0.07)
        ax.set_title(f"{sc_lbl} — Exp 0: NMSE by (k mod 12) @ 0 dB (vs Oracle Bounds)")
        ax.set_xlabel("Subcarrier Offset within RB (k mod 12)")
        ax.set_ylabel("PBCH NMSE (dB)")
        ax.set_xticks(x)
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.5, loc="lower center")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_exp0_rb_boundary.png", dpi=180)
    plt.close(fig)

    # 2) Fig Pareto: FLOPs vs PBCH-432 NMSE @ 0 dB with horizontal Oracle bound lines
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    for ax, sc in zip(axes, SCENARIOS):
        sc_lbl = "TDL-B (NLOS)" if "tdl_b" in sc else "TDL-D (LOS)"
        sub = [r for r in all_rows if r["scenario"] == sc and r["snr_db"] == 0.0]
        by_m = {r["method"]: r["nmse_pbch_db"] for r in sub}

        # Horizontal theoretical lower-bound reference lines
        if "Test-Oracle 2D-LMMSE [Bound]" in by_m:
            v = by_m["Test-Oracle 2D-LMMSE [Bound]"]
            ax.axhline(v, color="#666666", linestyle=":", linewidth=1.4, label=f"Test-Oracle 2D-LMMSE ({v:.2f} dB)")
        if "STO/CFO-Cond Oracle [Bound]" in by_m:
            v = by_m["STO/CFO-Cond Oracle [Bound]"]
            ax.axhline(v, color="#2ca02c", linestyle="--", linewidth=1.6, label=f"STO/CFO-Cond Oracle ({v:.2f} dB)")
        if "Per-Frame Oracle [Bound]" in by_m:
            v = by_m["Per-Frame Oracle [Bound]"]
            ax.axhline(v, color="#000000", linestyle="-.", linewidth=1.3, label=f"Per-Frame Oracle ({v:.2f} dB)")

        # Plot practical estimators
        practical = [
            "Coarse Derot + 2D-LMMSE",
            "Coarse Derot + AMMSE (W_eff)",
            "Complex-12x3-Lite + DWConv",
            "Coarse Derot + Complex-12x3-Lite",
            "Direct-12x3 + Mask/Pos",
            "Direct-12x1 (Baseline)",
        ]
        for m in practical:
            if m not in by_m or m not in flops_map:
                continue
            fl_m = flops_map[m] / 1e6
            nmse = by_m[m]
            marker = "D" if "Derot" in m else "o"
            color = "#d62728" if "Derot" in m else "#1f77b4"
            ax.scatter(fl_m, nmse, s=75, marker=marker, color=color, zorder=5)
            ax.annotate(m, (fl_m, nmse), textcoords="offset points", xytext=(5, 4), fontsize=7.5)

        ax.set_xscale("log")
        ax.set_xlim(0.5, 45.0)
        ax.set_title(f"{sc_lbl} — FLOPs vs PBCH-432 NMSE @ 0 dB (vs Oracle Bounds)")
        ax.set_xlabel("Inference FLOPs / SSB (Millions, log scale)")
        ax.set_ylabel("PBCH-432 NMSE (dB, lower is better)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_pareto_flops_nmse_0db.png", dpi=180)
    plt.close(fig)

    # 3) Fig OOD Stress Test with Oracle Bound reference lines
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    for ax, sc in zip(axes, SCENARIOS):
        sc_lbl = "TDL-B (NLOS)" if "tdl_b" in sc else "TDL-D (LOS)"
        sub_all = [r for r in ood_rows if r["scenario"] == sc]
        sub = [r for r in sub_all if "[Bound]" not in r["method"] and r["method"] != "In-Domain 2D-LMMSE"]
        bounds = {r["method"]: r for r in sub_all if "[Bound]" in r["method"]}

        names = [r["method"] for r in sub]
        id_vals = [r["id_nmse_db"] for r in sub]
        ood_vals = [r["ood_nmse_db"] for r in sub]
        idx = np.arange(len(names))
        w = 0.36
        ax.bar(idx - w / 2, id_vals, w, label="In-Dist (±4 samp / ±350 Hz)", color="#1f77b4")
        ax.bar(idx + w / 2, ood_vals, w, label="OOD (±8 samp / ±700 Hz)", color="#d62728")

        if "STO/CFO-Cond Oracle [Bound]" in bounds:
            v = bounds["STO/CFO-Cond Oracle [Bound]"]["ood_nmse_db"]
            ax.axhline(v, color="#2ca02c", linestyle="--", linewidth=1.6, label=f"STO/CFO-Cond Oracle ({v:.2f} dB)")
        if "Per-Frame Oracle [Bound]" in bounds:
            v = bounds["Per-Frame Oracle [Bound]"]["ood_nmse_db"]
            ax.axhline(v, color="#000000", linestyle="-.", linewidth=1.3, label=f"Per-Frame Oracle ({v:.2f} dB)")

        ax.set_xticks(idx)
        ax.set_xticklabels(names, rotation=22, ha="right", fontsize=8)
        ax.set_title(f"{sc_lbl} — OOD Sync Stress Test @ 0 dB (vs Oracle Bounds)")
        ax.set_ylabel("PBCH-432 NMSE (dB)")
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_ood_sync_stress_0db.png", dpi=180)
    plt.close(fig)


def main() -> None:
    seed = 42
    seed_everything(seed)
    dev_str = configure_sionna_device("cuda:0")
    dev = torch.device(dev_str)

    json_path = OUT_DIR / "ablation_summary.json"
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Remove any previous Oracle bound rows if re-run
    bound_names = {
        "Test-Oracle 2D-LMMSE [Bound]",
        "STO/CFO-Cond Oracle [Bound]",
        "Per-Frame Oracle [Bound]",
    }
    data["rows"] = [r for r in data["rows"] if r["method"] not in bound_names]
    data["ood_stress_0db"] = [r for r in data["ood_stress_0db"] if r["method"] not in bound_names]

    for sc in SCENARIOS:
        ds = torch.load(f"data/processed/{sc}_20000t_seed42.pt", map_location="cpu", weights_only=False)
        sp = split_by_trajectory(ds, 12000, 4000, 4000)
        verify_zero_leakage(sp)

        H_te = sp.test["H"]
        H_te_clean = sp.test["H_clean"]
        pci_te = sp.test["pci"].to(dev)
        sto_te = sp.test["sto_samples"].to(dev)
        cfo_te = sp.test["cfo_deg_per_sym"].to(dev)
        h_te_vec = vec_grid(H_te.to(device=dev, dtype=torch.complex64))
        h_clean_te_vec = vec_grid(H_te_clean.to(device=dev, dtype=torch.complex64))

        # Exact same OOD test channel as run_axis_redesign_ablation.py
        ood_gen = torch.Generator(device="cpu").manual_seed(seed + 8888)
        n_te = H_te_clean.shape[0]
        sto_ood = (torch.rand(n_te, generator=ood_gen) * 2.0 - 1.0) * 8.0
        cfo_ood = (torch.rand(n_te, generator=ood_gen) * 2.0 - 1.0) * 8.4
        H_te_ood = apply_sto_cfo_impairments(H_te_clean, sto_ood, cfo_ood, symbol_indices=(1, 2, 3), n_fft=N_FFT)
        h_te_ood_vec = vec_grid(H_te_ood.to(device=dev, dtype=torch.complex64))

        print(f"\n=== Theoretical Lower Bounds: {sc} ===")
        for snr_db in SNR_LIST:
            snr_tag = int(round(snr_db * 100))
            rp_te, _, sigma2 = generate_noisy_pilots_multi_pci(
                H_te, pci_te, snr_db, seed=seed + 300000 + snr_tag, device=dev
            )
            with torch.no_grad():
                pred_emp = apply_empirical_oracle_multi_pci(h_te_vec, rp_te, pci_te, sigma2, dev)
                pred_cond = apply_cond_oracle_test_truth(h_clean_te_vec, rp_te, pci_te, sto_te, cfo_te, sigma2, dev)
                pred_pf = apply_per_frame_oracle_multi_pci(h_te_vec, rp_te, pci_te, sigma2, dev)

                bound_preds = {
                    "Test-Oracle 2D-LMMSE [Bound]": pred_emp,
                    "STO/CFO-Cond Oracle [Bound]": pred_cond,
                    "Per-Frame Oracle [Bound]": pred_pf,
                }
                vals = {}
                for bname, pred in bound_preds.items():
                    nmse = float(evaluate_predictions_multi_pci(pred, h_te_vec, pci_te, grid_mode="pbch_symbols")["nmse_pbch_db"])
                    vals[bname] = nmse
                    data["rows"].append(
                        {
                            "scenario": sc,
                            "snr_db": snr_db,
                            "method": bname,
                            "flops_m": 0.0,
                            "params": 0,
                            "nmse_pbch_db": round(nmse, 4),
                        }
                    )
                print(
                    f"SNR={snr_db:5.1f} dB | Test-Oracle 2D:{vals['Test-Oracle 2D-LMMSE [Bound]']:6.2f} dB "
                    f"| STO/CFO-Cond Oracle:{vals['STO/CFO-Cond Oracle [Bound]']:6.2f} dB "
                    f"| Per-Frame Oracle:{vals['Per-Frame Oracle [Bound]']:6.2f} dB"
                )

                if snr_db in (0.0, 20.0):
                    key = f"{sc}_snr{snr_db:.1f}"
                    for bname, pred in bound_preds.items():
                        data["exp0_rb_boundary"][key][bname] = decompose_rb_boundary_nmse(pred, h_te_vec, pci_te)
                        data["exp1_cfo_decomposition"][key][bname] = decompose_cfo_nmse(pred, h_te_vec, pci_te, cfo_te)

                if snr_db == 0.0:
                    rp_ood, _, sigma2_ood = generate_noisy_pilots_multi_pci(
                        H_te_ood, pci_te, snr_db, seed=seed + 700000, device=dev
                    )
                    pred_emp_ood = apply_empirical_oracle_multi_pci(h_te_ood_vec, rp_ood, pci_te, sigma2_ood, dev)
                    pred_cond_ood = apply_cond_oracle_test_truth(
                        h_clean_te_vec, rp_ood, pci_te, sto_ood.to(dev), cfo_ood.to(dev), sigma2_ood, dev
                    )
                    pred_pf_ood = apply_per_frame_oracle_multi_pci(h_te_ood_vec, rp_ood, pci_te, sigma2_ood, dev)

                    for bname, p_id, p_ood in [
                        ("Test-Oracle 2D-LMMSE [Bound]", pred_emp, pred_emp_ood),
                        ("STO/CFO-Cond Oracle [Bound]", pred_cond, pred_cond_ood),
                        ("Per-Frame Oracle [Bound]", pred_pf, pred_pf_ood),
                    ]:
                        v_id = float(evaluate_predictions_multi_pci(p_id, h_te_vec, pci_te, grid_mode="pbch_symbols")["nmse_pbch_db"])
                        v_ood = float(evaluate_predictions_multi_pci(p_ood, h_te_ood_vec, pci_te, grid_mode="pbch_symbols")["nmse_pbch_db"])
                        data["ood_stress_0db"].append(
                            {
                                "scenario": sc,
                                "method": bname,
                                "id_nmse_db": round(v_id, 4),
                                "ood_nmse_db": round(v_ood, 4),
                                "degradation_db": round(v_ood - v_id, 4),
                            }
                        )
                        print(f"  [OOD Bound] {bname:30s}: ID={v_id:6.2f} dB -> OOD={v_ood:6.2f} dB (Δ={v_ood - v_id:+5.2f} dB)")

    # Save updated CSV, JSON, and regenerated plots
    with open(OUT_DIR / "ablation_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["scenario", "snr_db", "method", "flops_m", "params", "nmse_pbch_db"])
        writer.writeheader()
        writer.writerows(data["rows"])

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    regenerate_plots_with_oracles(data, OUT_DIR)
    print("\n[Done] Updated JSON, CSV, and all 3 plots with theoretical Oracle lower bounds.")


if __name__ == "__main__":
    main()
