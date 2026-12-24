"""Train unified Multi-SNR (-8..20 dB) + TDL-B/D LeakyReLU(0.2) scale-equivariant models for OAI C port.

Trains both:
  1. spectral_delay_12x3 (236k params, 8.6M FLOPs — ultra-lightweight real-time)
  2. phase_equiv_hybrid  (494k params, 28.6M FLOPs — highest accuracy)

Key design features for real OAI deployment:
  - LeakyReLU(negative_slope=0.2) everywhere (fast, branchless-friendly in C, no erf/exp in MLP/Conv)
  - Exact RMS power scale-equivariance: h_hat = rms * f_theta(r_p / rms), invariant to arbitrary USRP/OAI AGC gain
  - Continuous uniform Multi-SNR (-8 to +20 dB) on-the-fly AWGN augmentation across combined TDL-B + TDL-D
  - Per-sample log-NMSE loss so every dB across [-8, +20] dB receives equal gradient weight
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
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.baselines.estimators import MultiShiftEstimatorWrapper, OAIFilt8FIREstimator
from src.data.dataset import split_by_trajectory, verify_zero_leakage
from src.eval.runner import (
    EarlyStopping,
    evaluate_predictions_multi_pci,
    generate_noisy_pilots_multi_pci,
)
from src.eval.step1_runner import build_ls2d_preinterpolator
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
from src.standard.ssb import SSBGridSpec, unvec_grid, vec_grid
from src.utils.device import configure_sionna_device
from src.utils.seed import seed_everything


class MultiPCIPilotExtractor:
    """Fast GPU batched pilot extractor & PBCH-432 mask lookup for on-the-fly Multi-SNR training."""

    def __init__(self, device: torch.device) -> None:
        pilot_idx = []
        pbch_idx = []
        for v in range(4):
            spec = SSBGridSpec(pci=v, grid_mode="pbch_symbols", device=device)
            pilot_idx.append(spec.pilot_flat_indices.to(device))
            pbch_idx.append(spec.pbch_flat_indices.to(device))
        self.pilot_idx = torch.stack(pilot_idx, dim=0)  # (4, 144)
        self.pbch_idx = torch.stack(pbch_idx, dim=0)    # (4, 432)

    def make_noisy_pilots(
        self,
        h_vec: torch.Tensor,
        pci: torch.Tensor,
        snr_db: torch.Tensor,
    ) -> torch.Tensor:
        """Sample complex AWGN at per-sample snr_db (B,) using per-sample channel power normalization."""
        v = (pci % 4).long()
        h_p = torch.gather(h_vec, 1, self.pilot_idx[v])  # (B, 144)
        # Match generate_noisy_pilots_multi_pci convention: noise power relative to unit-avg-power channel
        sig_pwr = h_vec.abs().square().mean(dim=1)  # (B,)
        sigma2 = sig_pwr * torch.pow(10.0, -snr_db / 10.0)  # (B,)
        std = torch.sqrt(sigma2 * 0.5)[:, None]
        z = torch.complex(
            torch.randn(h_p.shape, device=h_vec.device, dtype=torch.float32) * std,
            torch.randn(h_p.shape, device=h_vec.device, dtype=torch.float32) * std,
        )
        return (h_p + z).to(torch.complex64)

    def log_pbch_nmse_loss(
        self,
        h_pred: torch.Tensor,
        h_true: torch.Tensor,
        pci: torch.Tensor,
    ) -> torch.Tensor:
        """Per-sample log(NMSE_pbch + 1e-5) so all SNRs in [-8, +20] dB receive equal dB gradient weight."""
        v = (pci % 4).long()
        idx = self.pbch_idx[v]  # (B, 432)
        hp = torch.gather(h_pred, 1, idx)
        ht = torch.gather(h_true, 1, idx)
        err = (hp - ht).abs().square().sum(dim=1)
        pwr = ht.abs().square().sum(dim=1) + 1e-12
        nmse = err / pwr
        return torch.log(nmse + 1e-5).mean()


@torch.no_grad()
def compute_region_nmse_db(h_pred: torch.Tensor, h_true: torch.Tensor) -> dict[str, float]:
    Hp = unvec_grid(h_pred, 240, 3)
    Ht = unvec_grid(h_true, 240, 3)
    err = (Hp - Ht).abs().square()
    pwr = Ht.abs().square()
    k_mod = torch.arange(240, device=h_pred.device) % 12
    rb_edge = (k_mod == 0) | (k_mod == 11)

    def _db(e: torch.Tensor, p: torch.Tensor) -> float:
        return round(float(10.0 * math.log10(max((e.sum() / (p.sum() + 1e-12)).item(), 1e-12))), 4)

    return {
        "nmse_rb_edge_db": _db(err[:, rb_edge, :], pwr[:, rb_edge, :]),
        "nmse_rb_interior_db": _db(err[:, ~rb_edge, :], pwr[:, ~rb_edge, :]),
        "nmse_sss_hole_db": _db(err[:, 48:192, 1], pwr[:, 48:192, 1]),
    }


def train_unified_model(
    arch: str,
    h_tr_all: torch.Tensor,
    pci_tr_all: torch.Tensor,
    val_sets: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    ls2d: MultiShiftEstimatorWrapper,
    extractor: MultiPCIPilotExtractor,
    epochs: int = 80,
    batch_size: int = 256,
    lr: float = 2e-3,
    seed: int = 42,
    device: torch.device = torch.device("cuda:0"),
) -> tuple[PerSamplePatchMixerNet, dict[str, Any]]:
    torch.manual_seed(seed)
    model = PerSamplePatchMixerNet(
        arch=arch,  # type: ignore[arg-type]
        in_ch=2,
        d_model=128,
        d_token_mix=64,
        d_channel_mix=256,
        num_layers=3,
        act="leaky_relu",
        negative_slope=0.2,
        rms_scale_equivariant=True,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    opt = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)
    stopper = EarlyStopping(patience=20)

    n_tr = h_tr_all.shape[0]
    t0 = time.perf_counter()
    print(f"\n[Train] Starting unified Multi-SNR (-8..20 dB, TDL-B+D) {arch} (LeakyReLU 0.2, params={n_params})", flush=True)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        ep_loss = 0.0
        n_batches = 0
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            hb = h_tr_all[idx]
            pb = pci_tr_all[idx]
            # Continuous uniform Multi-SNR in [-8.0, 20.0] dB
            snr_b = torch.empty(hb.shape[0], device=device).uniform_(-8.0, 20.0)
            with torch.no_grad():
                rpb = extractor.make_noisy_pilots(hb, pb, snr_b)
                hib = ls2d.estimate(rpb, pb)
                base_b = unvec_grid(hib, 240, 3)
                x_b = torch.stack([base_b.real, base_b.imag], dim=1)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_hat = model(x_b, base_b, r_p=rpb)
                loss = extractor.log_pbch_nmse_loss(h_hat, hb, pb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
        sched.step()

        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            model.eval()
            val_db_list = []
            with torch.no_grad():
                for x_v, base_v, rp_v, h_v, pci_v in val_sets:
                    preds = []
                    for s in range(0, x_v.shape[0], 512):
                        e = min(s + 512, x_v.shape[0])
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            preds.append(model(x_v[s:e], base_v[s:e], r_p=rp_v[s:e]))
                    hv_hat = torch.cat(preds, dim=0)
                    m = evaluate_predictions_multi_pci(hv_hat, h_v, pci_v, grid_mode="pbch_symbols")
                    val_db_list.append(float(m["nmse_pbch_db"]))
            mean_val_db = sum(val_db_list) / len(val_db_list)
            # Lower dB is better -> pass mean_val_db directly to EarlyStopping
            improved = stopper.step(mean_val_db, model, ep)
            if (ep + 1) % 10 == 0 or ep == epochs - 1:
                print(
                    f"  ep {ep+1:3d}/{epochs} | train_log_loss={ep_loss/n_batches:+.4f} | "
                    f"val_mean_nmse={mean_val_db:6.2f} dB (best={stopper.best_loss:6.2f} @ ep {stopper.best_epoch+1})",
                    flush=True,
                )
            if improved:
                print(f"  Early stopping at epoch {ep+1}", flush=True)
                break

    elapsed = time.perf_counter() - t0
    stopper.restore_best(model)
    model.eval()
    return model, {
        "arch": arch,
        "act": "leaky_relu",
        "negative_slope": 0.2,
        "rms_scale_equivariant": True,
        "n_params": int(n_params),
        "best_epoch": int(stopper.best_epoch),
        "best_val_mean_nmse_db": round(float(stopper.best_loss), 4),
        "train_time_s": round(elapsed, 2),
    }


def main() -> None:
    seed = 42
    seed_everything(seed)
    dev_str = configure_sionna_device("cuda:0")
    dev = torch.device(dev_str)
    data_root = Path("C:/workspace/nr_ics/data/processed")

    ls2d = build_ls2d_preinterpolator(grid_mode="pbch_symbols", boundary_mode="hold", device=dev)
    oai_filt8 = MultiShiftEstimatorWrapper(
        lambda spec: OAIFilt8FIREstimator(spec, use_q14=True),
        grid_mode="pbch_symbols",
        device=dev_str,
        needs_sigma2=False,
    )
    extractor = MultiPCIPilotExtractor(device=dev)

    scenarios = ["tdl_b_usrp_n78_step1", "tdl_d_usrp_n78_step1"]
    splits = {}
    for sc in scenarios:
        ds = torch.load(data_root / f"{sc}_20000t_seed42.pt", map_location="cpu", weights_only=False)
        sp = split_by_trajectory(ds, 12000, 4000, 4000)
        verify_zero_leakage(sp)
        splits[sc] = sp

    # Combined 24,000-sample training set on GPU
    h_tr_all = torch.cat(
        [vec_grid(splits[sc].train["H"].to(device=dev, dtype=torch.complex64)) for sc in scenarios], dim=0
    )
    pci_tr_all = torch.cat([splits[sc].train["pci"].to(dev) for sc in scenarios], dim=0)

    # Fixed validation sets across 6 SNRs x 2 scenarios (1000 samples each to keep val fast & accurate)
    val_snrs = [-8.0, -4.0, 0.0, 5.0, 10.0, 20.0]
    val_sets = []
    for sc in scenarios:
        H_va = splits[sc].val["H"][:1000]
        pci_va = splits[sc].val["pci"][:1000].to(dev)
        for snr_db in val_snrs:
            snr_tag = int(round(snr_db * 100))
            rp_v, h_v, _ = generate_noisy_pilots_multi_pci(H_va, pci_va, snr_db, seed=seed + 100000 + snr_tag, device=dev)
            with torch.no_grad():
                hi_v = ls2d.estimate(rp_v, pci_va)
                base_v = unvec_grid(hi_v, 240, 3)
                x_v = torch.stack([base_v.real, base_v.imag], dim=1)
            val_sets.append((x_v, base_v, rp_v, h_v, pci_va))

    # Train both architectures
    archs = ["spectral_delay_12x3", "phase_equiv_hybrid"]
    trained_models: dict[str, PerSamplePatchMixerNet] = {}
    train_meta: dict[str, Any] = {}
    Path("models").mkdir(parents=True, exist_ok=True)

    for arch in archs:
        model, meta = train_unified_model(
            arch=arch,
            h_tr_all=h_tr_all,
            pci_tr_all=pci_tr_all,
            val_sets=val_sets,
            ls2d=ls2d,
            extractor=extractor,
            epochs=80,
            batch_size=256,
            lr=2e-3,
            seed=seed,
            device=dev,
        )
        trained_models[arch] = model
        train_meta[arch] = meta
        ckpt_path = Path(f"models/oai_c_{arch}_lrelu02.pt")
        torch.save(
            {
                "arch": arch,
                "config": {
                    "arch": arch,
                    "in_ch": 2,
                    "d_model": 128,
                    "d_token_mix": 64,
                    "d_channel_mix": 256,
                    "num_layers": 3,
                    "n_sc": 240,
                    "n_sym": 3,
                    "act": "leaky_relu",
                    "negative_slope": 0.2,
                    "rms_scale_equivariant": True,
                },
                "meta": meta,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            },
            ckpt_path,
        )
        print(f"[Saved] {ckpt_path}", flush=True)

    # Full 9-SNR evaluation on both TDL-B and TDL-D test sets (4000 samples each), comparing against OAI filt8 & LS2D
    eval_snrs = [-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 5.0, 10.0, 20.0]
    eval_rows: list[dict[str, Any]] = []

    for sc in scenarios:
        print(f"\n==================== TEST EVAL: {sc} ====================", flush=True)
        H_te = splits[sc].test["H"]
        pci_te = splits[sc].test["pci"].to(dev)
        n_test = int(H_te.shape[0])
        h_te_vec = vec_grid(H_te.to(device=dev, dtype=torch.complex64))

        tx_gen = torch.Generator(device="cpu").manual_seed(seed + 77777)
        mib_bits = torch.randint(0, 2, (n_test, BCH_MIB_BITS), generator=tx_gen, dtype=torch.int64).to(dev)
        payload_bits = bch_payload_generate(mib_bits, sfn=0, n_hf=0, ssb_index=0, l_max=8)
        x_pbch = pbch_encode_multi_pci(payload_bits, pci=pci_te, ssb_index=0, l_max=8, device=dev)
        h_true_d = extract_pbch_re_multi_pci(h_te_vec, pci=pci_te, grid_mode="pbch_symbols")

        for snr_db in eval_snrs:
            snr_tag = int(round(snr_db * 100))
            rp_te, _, sigma2_te = generate_noisy_pilots_multi_pci(
                H_te, pci_te, snr_db, seed=seed + 300000 + snr_tag, device=dev
            )
            with torch.no_grad():
                hi_te = ls2d.estimate(rp_te, pci_te)
                hf8_te = oai_filt8.estimate(rp_te, pci_te)
                base_te = unvec_grid(hi_te, 240, 3)
                x_te = torch.stack([base_te.real, base_te.imag], dim=1)

            data_gen = torch.Generator(device=dev).manual_seed(seed + 500000 + snr_tag)
            std = math.sqrt(sigma2_te / 2.0)
            z_d = torch.complex(
                torch.randn((n_test, NUM_PBCH_DATA_RES), device=dev, dtype=torch.float32, generator=data_gen) * std,
                torch.randn((n_test, NUM_PBCH_DATA_RES), device=dev, dtype=torch.float32, generator=data_gen) * std,
            )
            y_d = h_true_d * x_pbch + z_d

            methods: list[tuple[str, torch.Tensor]] = [
                ("OAI_filt8_Q14", hf8_te),
                ("LS2D_Linear", hi_te),
            ]
            for arch in archs:
                model = trained_models[arch]
                preds = []
                with torch.no_grad():
                    for s in range(0, n_test, 512):
                        e = min(s + 512, n_test)
                        preds.append(model(x_te[s:e], base_te[s:e], r_p=rp_te[s:e]))
                methods.append((f"{arch}_lrelu02", torch.cat(preds, dim=0)))

            parts = [f"SNR={snr_db:5.1f} dB"]
            for mname, h_pred in methods:
                with torch.no_grad():
                    m = evaluate_predictions_multi_pci(h_pred, h_te_vec, pci_te, grid_mode="pbch_symbols")
                    reg = compute_region_nmse_db(h_pred, h_te_vec)
                    h_est_d = extract_pbch_re_multi_pci(h_pred, pci_te, grid_mode="pbch_symbols")
                    eq_syms, no_eff = equalize_pbch_siso(y_d, h_est_d, sigma2=sigma2_te)
                    dec = pbch_decode_multi_pci(eq_syms, no_eff, pci=pci_te, ssb_index=0, l_max=8, list_size=8)
                    bler = float(dec["block_error"].float().mean().item())
                eval_rows.append(
                    {
                        "scenario": sc,
                        "snr_db": snr_db,
                        "method": mname,
                        "nmse_pbch_db": round(float(m["nmse_pbch_db"]), 4),
                        "bler": round(bler, 6),
                        **reg,
                    }
                )
                parts.append(f"{mname}: {m['nmse_pbch_db']:6.2f} dB ({bler*100:5.2f}%)")
            print(" | ".join(parts), flush=True)

    out_csv = Path("reports/oai_c_unified_lrelu02_eval.csv")
    out_json = Path("reports/oai_c_unified_lrelu02_eval.json")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(eval_rows[0].keys()))
        writer.writeheader()
        writer.writerows(eval_rows)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"train_meta": train_meta, "eval": eval_rows}, f, indent=2)
    print(f"\n[Done] Saved {out_csv} and {out_json}", flush=True)


if __name__ == "__main__":
    main()
