"""Evaluate Per-Frame Rank-1 Oracle LMMSE (IEEE TWC 2026 Eq. 44-45) on USRP n78 Step 1.

Uses the exact same datasets, 12k/4k/4k Zero-Leakage trajectory splits, and CRN seeds
as ``compare_patch_mixer_step1.py``, ``compare_direct_vs_ammse_patchmixer.py``, and
``run_step1_assumption_diagnostics.py``.

Outputs:
  - reports/step1_per_frame_oracle_lmmse.csv
  - reports/step1_per_frame_oracle_lmmse.json
"""

from __future__ import annotations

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

import torch

from src.baselines.estimators import OracleLMMSEEstimator
from src.data.dataset import split_by_trajectory, verify_zero_leakage
from src.eval.runner import (
    evaluate_predictions_multi_pci,
    generate_noisy_pilots_multi_pci,
)
from src.standard.pbch import (
    BCH_MIB_BITS,
    NUM_PBCH_DATA_RES,
    bch_payload_generate,
    equalize_pbch_siso,
    extract_pbch_re_multi_pci,
    pbch_decode_multi_pci,
    pbch_encode_multi_pci,
)
from src.standard.ssb import vec_grid
from src.utils.device import configure_sionna_device
from src.utils.seed import seed_everything

SNR_LIST: list[float] = [-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 5.0, 10.0, 20.0]
BLER_SNR_MAX: float = 5.0
SCENARIOS: list[str] = ["tdl_b_usrp_n78_step1", "tdl_d_usrp_n78_step1"]


def main() -> None:
    t0 = time.perf_counter()
    seed = 42
    seed_everything(seed)
    dev_str = configure_sionna_device("cuda:0")
    dev = torch.device(dev_str)

    rows: list[dict[str, Any]] = []

    for sc in SCENARIOS:
        ds_path = Path(f"data/processed/{sc}_20000t_seed42.pt")
        print(f"\n==================== {sc} ====================")
        ds = torch.load(ds_path, map_location="cpu", weights_only=False)
        sp = split_by_trajectory(ds, 12000, 4000, 4000)
        verify_zero_leakage(sp)

        H_te = sp.test["H"]
        pci_te = sp.test["pci"].to(dev)
        n_test = int(H_te.shape[0])

        tx_gen = torch.Generator(device="cpu").manual_seed(seed + 77777)
        mib_bits = torch.randint(0, 2, (n_test, BCH_MIB_BITS), generator=tx_gen, dtype=torch.int64).to(dev)
        payload_bits = bch_payload_generate(mib_bits, sfn=0, n_hf=0, ssb_index=0, l_max=8)
        x_pbch = pbch_encode_multi_pci(payload_bits, pci=pci_te, ssb_index=0, l_max=8, device=dev)

        h_te_vec = vec_grid(H_te.to(device=dev, dtype=torch.complex64))
        h_true_d = extract_pbch_re_multi_pci(h_te_vec, pci=pci_te, grid_mode="pbch_symbols")

        for snr_db in SNR_LIST:
            snr_tag = int(round(snr_db * 100))
            rp_te, _, sigma2 = generate_noisy_pilots_multi_pci(
                H_te, pci_te, snr_db, seed=seed + 300000 + snr_tag, device=dev
            )

            with torch.no_grad():
                h_pred = OracleLMMSEEstimator.estimate_per_frame_oracle_multi_pci(
                    h_te_vec, rp_te, pci=pci_te, sigma2=sigma2, grid_mode="pbch_symbols"
                )
                m = evaluate_predictions_multi_pci(h_pred, h_te_vec, pci=pci_te, grid_mode="pbch_symbols")
                theory = OracleLMMSEEstimator.theoretical_per_frame_oracle_nmse_multi_pci(
                    h_te_vec, pci=pci_te, sigma2=sigma2, grid_mode="pbch_symbols"
                )

                bler: float | None = None
                if snr_db <= BLER_SNR_MAX:
                    data_gen = torch.Generator(device=dev).manual_seed(seed + 500000 + snr_tag)
                    std = math.sqrt(sigma2 / 2.0)
                    z_d = torch.complex(
                        torch.randn((n_test, NUM_PBCH_DATA_RES), device=dev, dtype=torch.float32, generator=data_gen) * std,
                        torch.randn((n_test, NUM_PBCH_DATA_RES), device=dev, dtype=torch.float32, generator=data_gen) * std,
                    )
                    y_d = h_true_d * x_pbch + z_d
                    h_est_d = extract_pbch_re_multi_pci(h_pred, pci=pci_te, grid_mode="pbch_symbols")
                    eq_syms, no_eff = equalize_pbch_siso(y_d, h_est_d, sigma2=sigma2)
                    dec = pbch_decode_multi_pci(eq_syms, no_eff, pci=pci_te, ssb_index=0, l_max=8, list_size=8)
                    bler = float(dec["block_error"].float().mean().item())

            row = {
                "scenario": sc,
                "snr_db": snr_db,
                "method": "Oracle LMMSE (Per-Frame Rank-1)",
                "nmse_pbch_db": round(float(m["nmse_pbch_db"]), 4),
                "nmse_full_db": round(float(m["nmse_full_db"]), 4),
                "theory_nmse_pbch_db": round(float(theory["nmse_pbch_db"]), 4),
                "theory_nmse_full_db": round(float(theory["nmse_full_db"]), 4),
                "bler": round(bler, 6) if bler is not None else None,
            }
            rows.append(row)
            b_str = f"{bler * 100:5.2f}%" if bler is not None else "  N/A "
            print(
                f"SNR={snr_db:5.1f} dB | PBCH NMSE={row['nmse_pbch_db']:7.3f} dB "
                f"(Eq.45 Theory={row['theory_nmse_pbch_db']:7.3f} dB) | "
                f"Full NMSE={row['nmse_full_db']:7.3f} dB | BLER={b_str}"
            )

    csv_path = Path("reports/step1_per_frame_oracle_lmmse.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = Path("reports/step1_per_frame_oracle_lmmse.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "formula": "W*(t) = h(t) h_p(t)^H / (||h_p(t)||_2^2 + sigma^2) [IEEE TWC 2026 Eq. 44]",
                "theory_bound": "J_t(W*(t)) = sigma^2 ||h(t)||_2^2 / (||h_p(t)||_2^2 + sigma^2) [IEEE TWC 2026 Eq. 45]",
                "rows": rows,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
            f,
            indent=2,
        )

    print(f"\n[Done] Saved {csv_path} and {json_path} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
