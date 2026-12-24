"""Controlled GPU benchmark of Input Representations and 2D OFDM Mixing Architectures on 5G NR SSB."""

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

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.flop_counter import FlopCounterMode

from src.data.dataset import split_by_trajectory, verify_zero_leakage
from src.eval.runner import (
    EarlyStopping,
    evaluate_predictions_multi_pci,
    generate_noisy_pilots_multi_pci,
)
from src.eval.step1_runner import build_ls2d_preinterpolator
from src.models.losses import pbch_masked_nmse_loss
from src.models.mixers import PerSamplePatchMixerNet, SSBInputBuilder
from src.standard.pbch import (
    BCH_MIB_BITS,
    NUM_PBCH_DATA_RES,
    bch_payload_generate,
    equalize_pbch_siso,
    extract_pbch_re_multi_pci,
    pbch_decode_multi_pci,
    pbch_encode_multi_pci,
)
from src.standard.ssb import unvec_grid, vec_grid
from src.utils.device import configure_sionna_device
from src.utils.seed import seed_everything


@torch.no_grad()
def compute_region_nmse_db(
    h_pred: torch.Tensor,
    h_true: torch.Tensor,
    n_sc: int = 240,
    n_sym: int = 3,
) -> dict[str, float]:
    """Compute RB-boundary vs interior NMSE and symbol-2 SSS-hole NMSE in dB."""
    Hp = unvec_grid(h_pred, n_sc, n_sym)
    Ht = unvec_grid(h_true, n_sc, n_sym)
    err = (Hp - Ht).abs().square()
    pwr = Ht.abs().square()

    k_mod = torch.arange(n_sc, device=h_pred.device) % 12
    rb_edge_mask = (k_mod == 0) | (k_mod == 11)
    rb_int_mask = ~rb_edge_mask

    def _db(m_err: torch.Tensor, m_pwr: torch.Tensor) -> float:
        val = (m_err.sum() / (m_pwr.sum() + 1e-12)).item()
        return float(10.0 * math.log10(max(val, 1e-12)))

    return {
        "nmse_rb_edge_db": round(_db(err[:, rb_edge_mask, :], pwr[:, rb_edge_mask, :]), 4),
        "nmse_rb_interior_db": round(_db(err[:, rb_int_mask, :], pwr[:, rb_int_mask, :]), 4),
        "nmse_sss_hole_db": round(_db(err[:, 48:192, 1], pwr[:, 48:192, 1]), 4),
        "nmse_sym13_db": round(_db(err[:, :, [0, 2]], pwr[:, :, [0, 2]]), 4),
    }


def measure_flops(model: PerSamplePatchMixerNet, in_ch: int, device: torch.device) -> int:
    model.eval()
    x = torch.zeros((1, in_ch, 240, 3), device=device)
    base = torch.zeros((1, 240, 3), dtype=torch.complex64, device=device)
    rp = torch.ones((1, 144), dtype=torch.complex64, device=device)
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            _ = model(x, base, r_p=rp)
    return int(fc.get_total_flops())


def train_and_eval_one(
    arch: str,
    input_mode: str,
    x_tr: torch.Tensor,
    base_tr: torch.Tensor,
    rp_tr: torch.Tensor,
    h_tr: torch.Tensor,
    pci_tr: torch.Tensor,
    x_va: torch.Tensor,
    base_va: torch.Tensor,
    rp_va: torch.Tensor,
    h_va: torch.Tensor,
    pci_va: torch.Tensor,
    x_te: torch.Tensor,
    base_te: torch.Tensor,
    rp_te: torch.Tensor,
    h_te: torch.Tensor,
    pci_te: torch.Tensor,
    y_d_te: torch.Tensor | None,
    sigma2_te: float,
    epochs: int = 80,
    batch_size: int = 256,
    lr: float = 2e-3,
    d_model: int = 128,
    num_layers: int = 3,
    seed: int = 42,
    device: torch.device = torch.device("cuda:0"),
) -> dict[str, Any]:
    torch.manual_seed(seed)
    in_ch = int(x_tr.shape[1])
    model = PerSamplePatchMixerNet(
        arch=arch,  # type: ignore[arg-type]
        in_ch=in_ch,
        d_model=d_model,
        d_token_mix=64,
        d_channel_mix=d_model * 2,
        num_layers=num_layers,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    flops = measure_flops(model, in_ch=in_ch, device=device)

    opt = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    stopper = EarlyStopping(patience=15)

    n_tr = x_tr.shape[0]
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_hat = model(x_tr[idx], base_tr[idx], r_p=rp_tr[idx])
                loss = pbch_masked_nmse_loss(h_hat, h_tr[idx], pci_tr[idx], grid_mode="pbch_symbols")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            model.eval()
            val_loss_sum = 0.0
            with torch.no_grad():
                for s in range(0, x_va.shape[0], 512):
                    e = min(s + 512, x_va.shape[0])
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        hv = model(x_va[s:e], base_va[s:e], r_p=rp_va[s:e])
                        lv = pbch_masked_nmse_loss(hv, h_va[s:e], pci_va[s:e], grid_mode="pbch_symbols")
                    val_loss_sum += float(lv.item()) * (e - s)
            v_loss = val_loss_sum / x_va.shape[0]
            if stopper.step(v_loss, model, ep):
                break

    elapsed = time.perf_counter() - t0
    stopper.restore_best(model)
    model.eval()

    preds = []
    with torch.no_grad():
        for s in range(0, x_te.shape[0], 512):
            e = min(s + 512, x_te.shape[0])
            preds.append(model(x_te[s:e], base_te[s:e], r_p=rp_te[s:e]))
    h_pred = torch.cat(preds, dim=0)

    m = evaluate_predictions_multi_pci(h_pred, h_te, pci_te, grid_mode="pbch_symbols")
    reg = compute_region_nmse_db(h_pred, h_te)

    bler = None
    if y_d_te is not None:
        with torch.no_grad():
            h_est_d = extract_pbch_re_multi_pci(h_pred, pci_te, grid_mode="pbch_symbols")
            eq_syms, no_eff = equalize_pbch_siso(y_d_te, h_est_d, sigma2=sigma2_te)
            dec = pbch_decode_multi_pci(eq_syms, no_eff, pci=pci_te, ssb_index=0, l_max=8, list_size=8)
            bler = round(float(dec["block_error"].float().mean().item()), 6)

    grid_nmse = ((h_pred - h_te).abs().square().sum() / (h_te.abs().square().sum() + 1e-12)).item()
    nmse_grid_db = float(10.0 * math.log10(max(grid_nmse, 1e-12)))

    return {
        "arch": arch,
        "input_mode": input_mode,
        "n_params": int(n_params),
        "flops_per_sample": int(flops),
        "best_epoch": int(stopper.best_epoch),
        "train_time_s": round(elapsed, 2),
        "nmse_pbch_db": round(float(m["nmse_pbch_db"]), 4),
        "nmse_grid_db": round(nmse_grid_db, 4),
        "bler": bler,
        **reg,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["input_ablation", "arch_sweep"], required=True)
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()

    seed = 42
    seed_everything(seed)
    dev_str = configure_sionna_device("cuda:0")
    dev = torch.device(dev_str)
    data_root = Path("C:/workspace/nr_ics/data/processed")

    ls2d = build_ls2d_preinterpolator(grid_mode="pbch_symbols", boundary_mode="hold", device=dev)
    inp_builder = SSBInputBuilder(device=dev)

    if args.mode == "input_ablation":
        scenarios = ["tdl_d_usrp_n78_step1"]
        snr_list = [-8.0, 0.0, 10.0, 20.0]
        configs = [
            ("patch_12x3_pos", "ls2d"),
            ("patch_12x3_pos", "ls2d_mask"),
            ("patch_12x3_pos", "sparse_mask"),
            ("complex_12x3", "ls2d"),
            ("complex_12x3", "ls2d_mask"),
            ("complex_12x3", "sparse_mask"),
        ]
        out_stem = "reports/ablation_input_representations"
    else:
        scenarios = ["tdl_b_usrp_n78_step1", "tdl_d_usrp_n78_step1"]
        snr_list = [-8.0, 0.0, 5.0, 10.0, 20.0]
        configs = [
            ("patch_12x1", "ls2d"),
            ("patch_12x3_pos", "ls2d"),
            ("axial_3way", "ls2d"),
            ("complex_12x3", "ls2d"),
            ("overlap_complex_12x3", "ls2d"),
            ("spectral_delay_12x3", "ls2d"),
            ("phase_equiv_hybrid", "ls2d"),
        ]
        out_stem = "reports/benchmark_mixing_architectures"

    all_rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        print(f"\n==================== {scenario} ({args.mode}) ====================")
        ds = torch.load(data_root / f"{scenario}_20000t_seed42.pt", map_location="cpu", weights_only=False)
        sp = split_by_trajectory(ds, 12000, 4000, 4000)
        verify_zero_leakage(sp)

        H_tr, pci_tr = sp.train["H"], sp.train["pci"].to(dev)
        H_va, pci_va = sp.val["H"], sp.val["pci"].to(dev)
        H_te, pci_te = sp.test["H"], sp.test["pci"].to(dev)
        n_test = int(H_te.shape[0])
        h_te_vec = vec_grid(H_te.to(device=dev, dtype=torch.complex64))

        # Pre-generate deterministic PBCH TX symbols for BLER at low SNRs
        tx_gen = torch.Generator(device="cpu").manual_seed(seed + 77777)
        mib_bits = torch.randint(0, 2, (n_test, BCH_MIB_BITS), generator=tx_gen, dtype=torch.int64).to(dev)
        payload_bits = bch_payload_generate(mib_bits, sfn=0, n_hf=0, ssb_index=0, l_max=8)
        x_pbch = pbch_encode_multi_pci(payload_bits, pci=pci_te, ssb_index=0, l_max=8, device=dev)
        h_true_d = extract_pbch_re_multi_pci(h_te_vec, pci=pci_te, grid_mode="pbch_symbols")

        for snr_db in snr_list:
            snr_tag = int(round(snr_db * 100))
            rp_tr, h_tr, _ = generate_noisy_pilots_multi_pci(H_tr, pci_tr, snr_db, seed=seed + snr_tag, device=dev)
            rp_va, h_va, _ = generate_noisy_pilots_multi_pci(H_va, pci_va, snr_db, seed=seed + 100000 + snr_tag, device=dev)
            rp_te, _, sigma2_te = generate_noisy_pilots_multi_pci(H_te, pci_te, snr_db, seed=seed + 300000 + snr_tag, device=dev)

            with torch.no_grad():
                hi_tr = ls2d.estimate(rp_tr, pci_tr)
                hi_va = ls2d.estimate(rp_va, pci_va)
                hi_te = ls2d.estimate(rp_te, pci_te)

            y_d_te = None
            if snr_db <= -4.0:
                data_gen = torch.Generator(device=dev).manual_seed(seed + 500000 + snr_tag)
                std = math.sqrt(sigma2_te / 2.0)
                z_d = torch.complex(
                    torch.randn((n_test, NUM_PBCH_DATA_RES), device=dev, dtype=torch.float32, generator=data_gen) * std,
                    torch.randn((n_test, NUM_PBCH_DATA_RES), device=dev, dtype=torch.float32, generator=data_gen) * std,
                )
                y_d_te = h_true_d * x_pbch + z_d

            # Cache inputs per input_mode for this SNR
            in_cache: dict[str, tuple] = {}
            for _, imode in configs:
                if imode not in in_cache:
                    x_tr_i, b_tr_i = inp_builder.build(imode, hi_tr, rp_tr, pci_tr)  # type: ignore[arg-type]
                    x_va_i, b_va_i = inp_builder.build(imode, hi_va, rp_va, pci_va)  # type: ignore[arg-type]
                    x_te_i, b_te_i = inp_builder.build(imode, hi_te, rp_te, pci_te)  # type: ignore[arg-type]
                    in_cache[imode] = (x_tr_i, b_tr_i, x_va_i, b_va_i, x_te_i, b_te_i)

            print(f"\n--- SNR = {snr_db:5.1f} dB ---")
            for arch, imode in configs:
                x_tr_i, b_tr_i, x_va_i, b_va_i, x_te_i, b_te_i = in_cache[imode]
                res = train_and_eval_one(
                    arch=arch,
                    input_mode=imode,
                    x_tr=x_tr_i,
                    base_tr=b_tr_i,
                    rp_tr=rp_tr,
                    h_tr=h_tr,
                    pci_tr=pci_tr,
                    x_va=x_va_i,
                    base_va=b_va_i,
                    rp_va=rp_va,
                    h_va=h_va,
                    pci_va=pci_va,
                    x_te=x_te_i,
                    base_te=b_te_i,
                    rp_te=rp_te,
                    h_te=h_te_vec,
                    pci_te=pci_te,
                    y_d_te=y_d_te,
                    sigma2_te=sigma2_te,
                    epochs=args.epochs,
                    seed=seed,
                    device=dev,
                )
                row = {"scenario": scenario, "snr_db": snr_db, **res}
                all_rows.append(row)
                bler_s = f" | BLER={res['bler']*100:5.2f}%" if res["bler"] is not None else ""
                print(
                    f"  {arch:22s} [{imode:11s}] | PBCH={res['nmse_pbch_db']:6.2f} dB | "
                    f"RB-Edge={res['nmse_rb_edge_db']:6.2f} / Int={res['nmse_rb_interior_db']:6.2f} | "
                    f"SSS-Hole={res['nmse_sss_hole_db']:6.2f} | "
                    f"P={res['n_params']/1e3:5.1f}k | {res['flops_per_sample']/1e6:5.2f}M FLOPs | {res['train_time_s']:4.1f}s{bler_s}",
                    flush=True,
                )

    out_csv = Path(f"{out_stem}.csv")
    out_json = Path(f"{out_stem}.json")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)
    print(f"\n[Done] Saved {out_csv} and {out_json}")


if __name__ == "__main__":
    main()
