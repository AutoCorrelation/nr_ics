"""Establish exact mathematical baselines & bounds for Step 1 TDL-B / TDL-D."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch

from src.baselines.estimators import (
    Empirical2DLMMSELowerBound,
    HInitPluginLMMSE2DEstimator,
    MultiShiftEstimatorWrapper,
)
from src.data.dataset import split_by_trajectory, verify_zero_leakage
from src.eval.runner import evaluate_predictions_multi_pci, generate_noisy_pilots_multi_pci
from src.eval.step1_runner import build_ls2d_preinterpolator
from src.standard.ssb import SSBGridSpec, vec_grid, unvec_grid
from src.utils.device import configure_sionna_device
from src.utils.seed import seed_everything


def estimate_coarse_sto_cfo_phase(
    r_p: torch.Tensor,
    pci: torch.Tensor,
    specs: list[SSBGridSpec],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form ML-style coarse frequency-slope (STO+mean delay) and time-slope (CFO) estimator.

    Returns:
        omega_f: (B,) rad/subcarrier phase slope along frequency k
        omega_t: (B,) rad/symbol phase slope along symbol l
    """
    B = r_p.shape[0]
    dev = r_p.device
    omega_f = torch.zeros(B, device=dev, dtype=torch.float32)
    omega_t = torch.zeros(B, device=dev, dtype=torch.float32)

    # r_p layout: sym0 (60 pilots), sym1 (24 pilots: 12 left + 12 right), sym2 (60 pilots)
    # All shifts v in {0,1,2,3} have identical lag-4 spacing within sym0, sym1(left/right), sym2
    # and identical subcarrier alignment between sym0 and sym2 (lag 2 symbols)!
    s0 = r_p[:, :60]          # sym 1 (m_rel=0), spacing 4 SC
    s1_l = r_p[:, 60:72]      # sym 2 left (m_rel=1), spacing 4 SC
    s1_r = r_p[:, 72:84]      # sym 2 right (m_rel=1), spacing 4 SC
    s2 = r_p[:, 84:144]       # sym 3 (m_rel=2), spacing 4 SC

    # Lag-4 subcarrier correlation (all 4 SC apart)
    corr_f = (
        (s0[:, 1:] * s0[:, :-1].conj()).sum(dim=1)
        + (s1_l[:, 1:] * s1_l[:, :-1].conj()).sum(dim=1)
        + (s1_r[:, 1:] * s1_r[:, :-1].conj()).sum(dim=1)
        + (s2[:, 1:] * s2[:, :-1].conj()).sum(dim=1)
    )
    omega_f = torch.angle(corr_f) / 4.0  # rad / subcarrier

    # Lag-2 symbol correlation (sym 3 vs sym 1, 60 aligned pilots)
    corr_t2 = (s2 * s0.conj()).sum(dim=1)
    omega_t = torch.angle(corr_t2) / 2.0  # rad / symbol
    return omega_f, omega_t


def apply_phase_rotation_grid(
    h_vec: torch.Tensor,
    omega_f: torch.Tensor,
    omega_t: torch.Tensor,
    sign: float = -1.0,
    n_sc: int = 240,
    n_sym: int = 3,
) -> torch.Tensor:
    """Multiply vectorized grid (B, N*M) by exp(j * sign * (omega_f*(k-120) + omega_t*(l-1)))."""
    dev = h_vec.device
    k = torch.arange(n_sc, device=dev, dtype=torch.float32) - (n_sc - 1) / 2.0  # centered
    l = torch.arange(n_sym, device=dev, dtype=torch.float32) - (n_sym - 1) / 2.0  # -1, 0, +1
    # phase: (B, N, M)
    phase = sign * (omega_f[:, None, None] * k[None, :, None] + omega_t[:, None, None] * l[None, None, :])
    rot = torch.polar(torch.ones_like(phase), phase).to(torch.complex64)
    H = unvec_grid(h_vec, n_sc, n_sym)
    return vec_grid(H * rot)


def main() -> None:
    seed = 42
    seed_everything(seed)
    dev_str = configure_sionna_device("cuda:0")
    dev = torch.device(dev_str)

    data_root = Path("C:/workspace/nr_ics/data/processed")
    scenarios = ["tdl_b_usrp_n78_step1", "tdl_d_usrp_n78_step1"]
    snr_list = [-8.0, -4.0, 0.0, 5.0, 10.0, 20.0]

    ls2d = build_ls2d_preinterpolator(grid_mode="pbch_symbols", boundary_mode="hold", device=dev)
    specs = [SSBGridSpec(pci=v, grid_mode="pbch_symbols", device=dev) for v in range(4)]

    results = []
    for scenario in scenarios:
        print(f"\n==================== {scenario} ====================")
        ds = torch.load(data_root / f"{scenario}_20000t_seed42.pt", map_location="cpu", weights_only=False)
        sp = split_by_trajectory(ds, 12000, 4000, 4000)
        verify_zero_leakage(sp)

        H_tr, pci_tr = sp.train["H"], sp.train["pci"].to(dev)
        H_te, pci_te = sp.test["H"], sp.test["pci"].to(dev)
        h_te_vec = vec_grid(H_te.to(device=dev, dtype=torch.complex64))

        for snr_db in snr_list:
            snr_tag = int(round(snr_db * 100))
            rp_tr, h_tr, sigma2_tr = generate_noisy_pilots_multi_pci(H_tr, pci_tr, snr_db, seed=seed + snr_tag, device=dev)
            rp_te, _, sigma2_te = generate_noisy_pilots_multi_pci(H_te, pci_te, snr_db, seed=seed + 300000 + snr_tag, device=dev)

            with torch.no_grad():
                hi_tr = ls2d.estimate(rp_tr, pci_tr)
                hi_te = ls2d.estimate(rp_te, pci_te)

                # 1. LS2D
                m_ls2d = evaluate_predictions_multi_pci(hi_te, h_te_vec, pci_te, grid_mode="pbch_symbols")

                # 2. Static linear LMMSE on LS2D (exact bound for global_token PatchMixer)
                lmmse_hi = HInitPluginLMMSE2DEstimator(reg=1e-6)
                lmmse_hi.fit(hi_tr, h_tr)
                pred_hi = lmmse_hi.estimate(hi_te)
                m_lmmse_hi = evaluate_predictions_multi_pci(pred_hi, h_te_vec, pci_te, grid_mode="pbch_symbols")

                # 3. Per-PCI Empirical 2D-LMMSE on raw r_p
                pred_raw = torch.empty_like(h_te_vec)
                for v in range(4):
                    m_tr_v = (pci_tr % 4) == v
                    m_te_v = (pci_te % 4) == v
                    if m_te_v.any():
                        X = rp_tr[m_tr_v].to(torch.complex128)
                        Y = h_tr[m_tr_v].to(torch.complex128)
                        K = float(X.shape[0])
                        R_yx = (Y.T @ X.conj()) / K
                        R_xx = 0.5 * ((X.T @ X.conj()) / K + ((X.T @ X.conj()) / K).conj().T)
                        A = R_xx + 1e-6 * torch.eye(X.shape[1], dtype=torch.complex128, device=dev)
                        W_v = torch.linalg.solve(A.T, R_yx.T).T.to(torch.complex64)
                        pred_raw[m_te_v] = rp_te[m_te_v].to(torch.complex64) @ W_v.T
                m_lmmse_raw = evaluate_predictions_multi_pci(pred_raw, h_te_vec, pci_te, grid_mode="pbch_symbols")

                # 4. Coarse Phase-Derotated LS2D + Static Linear LMMSE
                wf_tr, wt_tr = estimate_coarse_sto_cfo_phase(rp_tr, pci_tr, specs)
                wf_te, wt_te = estimate_coarse_sto_cfo_phase(rp_te, pci_te, specs)
                hi_tr_d = apply_phase_rotation_grid(hi_tr, wf_tr, wt_tr, sign=-1.0)
                h_tr_d = apply_phase_rotation_grid(h_tr, wf_tr, wt_tr, sign=-1.0)
                hi_te_d = apply_phase_rotation_grid(hi_te, wf_te, wt_te, sign=-1.0)

                lmmse_derot = HInitPluginLMMSE2DEstimator(reg=1e-6)
                lmmse_derot.fit(hi_tr_d, h_tr_d)
                pred_derot_d = lmmse_derot.estimate(hi_te_d)
                pred_derot = apply_phase_rotation_grid(pred_derot_d, wf_te, wt_te, sign=+1.0)
                m_derot = evaluate_predictions_multi_pci(pred_derot, h_te_vec, pci_te, grid_mode="pbch_symbols")

            row = {
                "scenario": scenario,
                "snr_db": snr_db,
                "ls2d_db": round(float(m_ls2d["nmse_pbch_db"]), 3),
                "lmmse_ls2d_db": round(float(m_lmmse_hi["nmse_pbch_db"]), 3),
                "lmmse_raw_perpci_db": round(float(m_lmmse_raw["nmse_pbch_db"]), 3),
                "derot_lmmse_ls2d_db": round(float(m_derot["nmse_pbch_db"]), 3),
            }
            results.append(row)
            print(
                f"SNR={snr_db:5.1f} dB | LS2D: {row['ls2d_db']:6.2f} | "
                f"LMMSE(LS2D): {row['lmmse_ls2d_db']:6.2f} | "
                f"LMMSE(raw,per-PCI): {row['lmmse_raw_perpci_db']:6.2f} | "
                f"Derot+LMMSE(LS2D): {row['derot_lmmse_ls2d_db']:6.2f}"
            )

    out_path = Path("reports/mixing_baselines.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Done] Saved {out_path}")


if __name__ == "__main__":
    main()
