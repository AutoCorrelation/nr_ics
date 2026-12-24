"""Fair head-to-head comparison: Direct PatchMixer (Neural Estimation) vs PatchMixer-AMMSE (Neural Filtering).

Both models share the exact same PatchMixer-12x1 backbone (no positional encoding):
  - patch_size = (12, 1) -> num_tokens = 60
  - d_model = 128, d_token_mix = 64, d_channel_mix = 256, num_layers = 2
  - Identical input: LS-2D pre-interpolated grid h_init (B, 720) -> (B, 2, 240, 3)
  - Identical loss: pbch_masked_nmse_loss (PBCH-432 REs)
  - Identical data splits & CRN noise (Train 12k / Val 4k / Test 4k, 9 SNRs)

Outputs are saved strictly under ``results/direct_vs_ammse_patchmixer/``.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.data.dataset import split_by_trajectory, verify_zero_leakage
from src.eval.complexity import benchmark_cuda_latency_ms, compute_full_filter_complexity
from src.eval.runner import (
    EarlyStopping,
    evaluate_predictions_multi_pci,
    generate_noisy_pilots_multi_pci,
)
from src.eval.step1_runner import build_ls2d_preinterpolator
from src.models.ammse import AMMSEModel, MixerEncoderBlock, PatchMixerAMMSE, _to_complex_pilots
from src.models.losses import pbch_masked_nmse_loss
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
OUT_DIR = Path("results/direct_vs_ammse_patchmixer")


class DirectPatchMixerEstimator(nn.Module):
    """Direct Neural Estimator sharing the exact PatchMixer-12x1 backbone of PatchMixerAMMSE.

    Predicts channel grid directly from ``h_init`` with a residual skip connection:
        ``h_hat = h_init + delta_h(PatchMixer(h_init))``.
    """

    def __init__(
        self,
        n_subcarriers: int = 240,
        n_symbols: int = 3,
        patch_size: tuple[int, int] = (12, 1),
        d_model: int = 128,
        d_token_mix: int = 64,
        d_channel_mix: int = 256,
        num_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        pf, pt = int(patch_size[0]), int(patch_size[1])
        self.n_subcarriers = n_subcarriers
        self.n_symbols = n_symbols
        self.nm = n_subcarriers * n_symbols
        self.patch_size = (pf, pt)
        self.n_patches_f = n_subcarriers // pf
        self.n_patches_t = n_symbols // pt
        self.num_tokens = self.n_patches_f * self.n_patches_t
        self.patch_re = pf * pt
        self.d_model = int(d_model)
        self.d_token_mix = int(d_token_mix)
        self.d_channel_mix = int(d_channel_mix)
        self.num_layers = int(num_layers)

        # Identical patch embedding (no positional encoding)
        self.patch_embed = nn.Conv2d(2, self.d_model, kernel_size=(pf, pt), stride=(pf, pt))
        self.blocks = nn.ModuleList(
            [
                MixerEncoderBlock(
                    num_tokens=self.num_tokens,
                    d_model=self.d_model,
                    d_token_mix=self.d_token_mix,
                    d_channel_mix=self.d_channel_mix,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(self.d_model, eps=1e-6)
        # Direct output head: each patch token -> (2, pf, pt) residual channel delta
        self.head = nn.Linear(self.d_model, 2 * self.patch_re)
        nn.init.normal_(self.head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.head.bias)

    def _vec_to_2d_grid(self, h_init: torch.Tensor) -> torch.Tensor:
        h_c = _to_complex_pilots(h_init)
        B = h_c.shape[0]
        grid = h_c.reshape(B, self.n_symbols, self.n_subcarriers).transpose(1, 2).contiguous()
        return torch.stack([grid.real.float(), grid.imag.float()], dim=1)

    def forward(self, h_init: torch.Tensor) -> torch.Tensor:
        h_c = _to_complex_pilots(h_init)
        B = h_c.shape[0]
        grid_2d = self._vec_to_2d_grid(h_c)  # (B, 2, N, M)
        x = self.patch_embed(grid_2d)  # (B, d_model, n_pf, n_pt)
        x = x.permute(0, 2, 3, 1).reshape(B, self.num_tokens, self.d_model)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        pf, pt = self.patch_size
        y = self.head(x).reshape(B, self.n_patches_f, self.n_patches_t, 2, pf, pt)
        # Reorder to (B, 2, n_pt, pt, n_pf, pf) -> column-major (B, 2, NM)
        y = y.permute(0, 3, 2, 5, 1, 4).reshape(B, 2, self.nm)
        delta_h = torch.complex(y[:, 0].float(), y[:, 1].float())
        return h_c + delta_h


def compute_direct_patchmixer_flops(
    num_tokens: int = 60,
    patch_re: int = 12,
    d_model: int = 128,
    d_token_mix: int = 64,
    d_channel_mix: int = 256,
    num_layers: int = 2,
) -> dict[str, float | int]:
    """Exact real FLOPs per single SSB sample for DirectPatchMixerEstimator.

    Convention: 1 MAC (mul + add) = 2 real FLOPs; includes Conv2d, Linear, LayerNorm, GELU, Residual Add.
    """
    # Patch embed Conv2d(2 -> d_model, k=patch_re, non-overlapping): num_tokens * (2 * (2*patch_re) * d_model)
    embed_flops = num_tokens * (2 * (2 * patch_re) * d_model)

    # Per MixerEncoderBlock:
    # - Token-mix MLP: d_model * (2 * S * d_tok + 2 * d_tok * S)
    # - Channel-mix MLP: S * (2 * d_model * d_ch + 2 * d_ch * d_model)
    # - 2x LayerNorm (~5 ops/elem), 2x GELU (~8 ops/elem), 2x Residual Add (1 op/elem)
    token_mlp = d_model * (2 * num_tokens * d_token_mix + 2 * d_token_mix * num_tokens)
    channel_mlp = num_tokens * (2 * d_model * d_channel_mix + 2 * d_channel_mix * d_model)
    ln_flops = 2 * (5 * num_tokens * d_model)
    gelu_flops = 8 * (d_model * d_token_mix + num_tokens * d_channel_mix)
    res_flops = 2 * (num_tokens * d_model)
    block_flops = num_layers * (token_mlp + channel_mlp + ln_flops + gelu_flops + res_flops)

    # Final LayerNorm + Head Linear(d_model -> 2*patch_re) + Residual Add (2*NM)
    final_ln = 5 * num_tokens * d_model
    head_flops = num_tokens * (2 * d_model * (2 * patch_re))
    out_res = 2 * num_tokens * patch_re

    total_flops = int(embed_flops + block_flops + final_ln + head_flops + out_res)
    linear_conv_flops = int(embed_flops + num_layers * (token_mlp + channel_mlp) + head_flops)
    return {
        "total_flops": total_flops,
        "linear_conv_flops": linear_conv_flops,
    }


def train_patchmixer_ammse(
    hi_tr: torch.Tensor,
    h_tr: torch.Tensor,
    pci_tr: torch.Tensor,
    hi_va: torch.Tensor,
    h_va: torch.Tensor,
    pci_va: torch.Tensor,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    model = PatchMixerAMMSE(
        n_subcarriers=240,
        n_symbols=3,
        patch_size=(12, 1),
        d_model=128,
        d_token_mix=64,
        d_channel_mix=256,
        num_layers=2,
        dropout=0.0,
        filter_mode="global_token",
    ).to(device)
    opt = Adam(model.parameters(), lr=1e-3)
    epochs = 1000
    eval_every = 10
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    stopper = EarlyStopping(patience=20)

    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            W = model.generate_filter(hi_tr[:1])
        h_hat = hi_tr @ W[0].T
        loss = pbch_masked_nmse_loss(h_hat, h_tr, pci_tr, grid_mode="pbch_symbols")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if (ep + 1) % eval_every == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                W_val = model.generate_filter(hi_va[:1])
                v_loss = pbch_masked_nmse_loss(
                    hi_va @ W_val[0].T, h_va, pci_va, grid_mode="pbch_symbols"
                ).item()
            if stopper.step(v_loss, model, ep):
                break

    elapsed = time.perf_counter() - t0
    stopper.restore_best(model)
    model.eval()
    W_best = model.export_linear_filter().detach().cpu()
    return {
        "W": W_best,
        "best_epoch": int(stopper.best_epoch),
        "elapsed_s": float(elapsed),
        "train_params": int(sum(p.numel() for p in model.parameters())),
    }


def train_direct_patchmixer(
    hi_tr: torch.Tensor,
    h_tr: torch.Tensor,
    pci_tr: torch.Tensor,
    hi_va: torch.Tensor,
    h_va: torch.Tensor,
    pci_va: torch.Tensor,
    seed: int,
    device: torch.device,
    batch_size: int = 512,
    epochs: int = 120,
    patience: int = 25,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    model = DirectPatchMixerEstimator(
        n_subcarriers=240,
        n_symbols=3,
        patch_size=(12, 1),
        d_model=128,
        d_token_mix=64,
        d_channel_mix=256,
        num_layers=2,
        dropout=0.0,
    ).to(device)
    opt = Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    stopper = EarlyStopping(patience=patience)

    n_tr = hi_tr.shape[0]
    perm_gen = torch.Generator(device=device).manual_seed(seed + 999)

    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, generator=perm_gen, device=device)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_hat = model(hi_tr[idx])
            loss = pbch_masked_nmse_loss(h_hat, h_tr[idx], pci_tr[idx], grid_mode="pbch_symbols")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            h_va_hat = model(hi_va)
            v_loss = pbch_masked_nmse_loss(h_va_hat, h_va, pci_va, grid_mode="pbch_symbols").item()
        if stopper.step(v_loss, model, ep):
            break

    elapsed = time.perf_counter() - t0
    stopper.restore_best(model)
    model.eval()
    return {
        "model": model,
        "best_epoch": int(stopper.best_epoch),
        "elapsed_s": float(elapsed),
        "params": int(sum(p.numel() for p in model.parameters())),
    }


def main() -> None:
    t_start = time.perf_counter()
    seed = 42
    seed_everything(seed)
    dev_str = configure_sionna_device("cuda:0")
    dev = torch.device(dev_str)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Compute exact theoretical inference complexity
    ammse_720 = compute_full_filter_complexity(nm=720, num_pilots=720)
    ammse_144_folded = compute_full_filter_complexity(nm=720, num_pilots=144)
    direct_flops = compute_direct_patchmixer_flops()
    dummy_direct = DirectPatchMixerEstimator().to(dev).eval()
    direct_params = int(sum(p.numel() for p in dummy_direct.parameters()))
    direct_mem_mb = (direct_params * 4) / (1024 ** 2)

    # Benchmark GPU inference latency (batch=1 and batch=256)
    dummy_hi_1 = torch.complex(torch.randn(1, 720, device=dev), torch.randn(1, 720, device=dev))
    dummy_hi_256 = torch.complex(torch.randn(256, 720, device=dev), torch.randn(256, 720, device=dev))
    dummy_W = torch.complex(torch.randn(720, 720, device=dev), torch.randn(720, 720, device=dev))
    with torch.no_grad():
        lat_ammse_b1 = benchmark_cuda_latency_ms(lambda: AMMSEModel.apply_linear_filter(dummy_W, dummy_hi_1), warmup=20, iters=200)
        lat_direct_b1 = benchmark_cuda_latency_ms(lambda: dummy_direct(dummy_hi_1), warmup=20, iters=200)
        lat_ammse_b256 = benchmark_cuda_latency_ms(lambda: AMMSEModel.apply_linear_filter(dummy_W, dummy_hi_256), warmup=20, iters=200)
        lat_direct_b256 = benchmark_cuda_latency_ms(lambda: dummy_direct(dummy_hi_256), warmup=20, iters=200)

    complexity_summary = {
        "PatchMixer-AMMSE (W: 720x720)": {
            "inference_flops_per_ssb": ammse_720["flops"],
            "inference_real_params": ammse_720["real_params"],
            "inference_memory_mb": round(float(ammse_720["memory_mb"]), 3),
            "cuda_latency_b1_ms": round(lat_ammse_b1, 4),
            "cuda_latency_b256_ms": round(lat_ammse_b256, 4),
        },
        "PatchMixer-AMMSE (Folded W_eff: 720x144)": {
            "inference_flops_per_ssb": ammse_144_folded["flops"],
            "inference_real_params_per_v": ammse_144_folded["real_params"],
            "inference_memory_mb_4v": round(float(ammse_144_folded["memory_mb"]) * 4.0, 3),
        },
        "Direct PatchMixer (12x1 Residual)": {
            "inference_flops_per_ssb": direct_flops["total_flops"],
            "inference_linear_conv_flops": direct_flops["linear_conv_flops"],
            "inference_real_params": direct_params,
            "inference_memory_mb": round(direct_mem_mb, 3),
            "cuda_latency_b1_ms": round(lat_direct_b1, 4),
            "cuda_latency_b256_ms": round(lat_direct_b256, 4),
        },
    }
    print("[Complexity Summary]")
    print(json.dumps(complexity_summary, indent=2))

    ls2d = build_ls2d_preinterpolator(grid_mode="pbch_symbols", boundary_mode="hold", device=dev)
    all_rows: list[dict[str, Any]] = []

    for sc in SCENARIOS:
        print(f"\n==================== {sc} ====================")
        ds = torch.load(f"data/processed/{sc}_20000t_seed42.pt", map_location="cpu", weights_only=False)
        sp = split_by_trajectory(ds, 12000, 4000, 4000)
        verify_zero_leakage(sp)

        H_tr, pci_tr = sp.train["H"], sp.train["pci"].to(dev)
        H_va, pci_va = sp.val["H"], sp.val["pci"].to(dev)
        H_te, pci_te = sp.test["H"], sp.test["pci"].to(dev)
        n_test = int(H_te.shape[0])

        tx_gen = torch.Generator(device="cpu").manual_seed(seed + 77777)
        mib_bits = torch.randint(0, 2, (n_test, BCH_MIB_BITS), generator=tx_gen, dtype=torch.int64).to(dev)
        payload_bits = bch_payload_generate(mib_bits, sfn=0, n_hf=0, ssb_index=0, l_max=8)
        x_pbch = pbch_encode_multi_pci(payload_bits, pci=pci_te, ssb_index=0, l_max=8, device=dev)
        h_te_vec = vec_grid(H_te.to(device=dev, dtype=torch.complex64))
        h_true_d = extract_pbch_re_multi_pci(h_te_vec, pci=pci_te, grid_mode="pbch_symbols")

        for snr_db in SNR_LIST:
            snr_tag = int(round(snr_db * 100))
            compute_bler = snr_db <= BLER_SNR_MAX

            rp_tr, h_tr, _ = generate_noisy_pilots_multi_pci(H_tr, pci_tr, snr_db, seed=seed + snr_tag, device=dev)
            rp_va, h_va, _ = generate_noisy_pilots_multi_pci(H_va, pci_va, snr_db, seed=seed + 100000 + snr_tag, device=dev)
            rp_te, _, sigma2 = generate_noisy_pilots_multi_pci(H_te, pci_te, snr_db, seed=seed + 300000 + snr_tag, device=dev)

            with torch.no_grad():
                hi_tr = ls2d.estimate(rp_tr, pci_tr)
                hi_va = ls2d.estimate(rp_va, pci_va)
                hi_te = ls2d.estimate(rp_te, pci_te)

            data_gen = torch.Generator(device=dev).manual_seed(seed + 500000 + snr_tag)
            std = math.sqrt(sigma2 / 2.0)
            z_d = torch.complex(
                torch.randn((n_test, NUM_PBCH_DATA_RES), device=dev, dtype=torch.float32, generator=data_gen) * std,
                torch.randn((n_test, NUM_PBCH_DATA_RES), device=dev, dtype=torch.float32, generator=data_gen) * std,
            )
            y_d = h_true_d * x_pbch + z_d

            # 1) PatchMixer-AMMSE (global_token linear filter)
            res_ammse = train_patchmixer_ammse(hi_tr, h_tr, pci_tr, hi_va, h_va, pci_va, seed=seed, device=dev)
            with torch.no_grad():
                h_pred_ammse = AMMSEModel.apply_linear_filter(res_ammse["W"].to(dev), hi_te)

            # 2) Direct PatchMixer (per-sample neural estimation)
            res_direct = train_direct_patchmixer(hi_tr, h_tr, pci_tr, hi_va, h_va, pci_va, seed=seed, device=dev)
            with torch.no_grad():
                h_pred_direct = res_direct["model"](hi_te)

            parts = [f"SNR={snr_db:5.1f} dB"]
            for mname, h_pred, ep_best, t_s in [
                ("PatchMixer-AMMSE (12x1)", h_pred_ammse, res_ammse["best_epoch"], res_ammse["elapsed_s"]),
                ("Direct PatchMixer (12x1)", h_pred_direct, res_direct["best_epoch"], res_direct["elapsed_s"]),
            ]:
                with torch.no_grad():
                    m = evaluate_predictions_multi_pci(h_pred, h_te_vec, pci_te, grid_mode="pbch_symbols")
                    nmse_pbch = float(m["nmse_pbch_db"])
                    bler: float | None = None
                    if compute_bler:
                        h_est_d = extract_pbch_re_multi_pci(h_pred, pci_te, grid_mode="pbch_symbols")
                        eq_syms, no_eff = equalize_pbch_siso(y_d, h_est_d, sigma2=sigma2)
                        dec = pbch_decode_multi_pci(eq_syms, no_eff, pci=pci_te, ssb_index=0, l_max=8, list_size=8)
                        bler = float(dec["block_error"].float().mean().item())

                all_rows.append(
                    {
                        "scenario": sc,
                        "snr_db": snr_db,
                        "method": mname,
                        "nmse_pbch_db": round(nmse_pbch, 4),
                        "bler": round(bler, 6) if bler is not None else None,
                        "best_epoch": ep_best,
                        "train_time_s": round(t_s, 2),
                    }
                )
                b_str = f"{bler*100:5.2f}%" if bler is not None else "  N/A "
                parts.append(f"{mname}: {nmse_pbch:6.2f}dB ({b_str}, ep={ep_best}, {t_s:4.1f}s)")
            print(" | ".join(parts))

    # Save CSV & JSON
    csv_path = OUT_DIR / "comparison_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    json_path = OUT_DIR / "comparison_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "complexity": complexity_summary,
                "rows": all_rows,
                "elapsed_s": round(time.perf_counter() - t_start, 2),
            },
            f,
            indent=2,
        )

    # Plot NMSE comparison
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, sc in zip(axes, SCENARIOS):
        sc_label = "TDL-B (NLOS)" if "tdl_b" in sc else "TDL-D (LOS)"
        for mname, style, color in [
            ("PatchMixer-AMMSE (12x1)", "o-", "#1f77b4"),
            ("Direct PatchMixer (12x1)", "s--", "#d62728"),
        ]:
            sub = [r for r in all_rows if r["scenario"] == sc and r["method"] == mname]
            sub.sort(key=lambda x: x["snr_db"])
            ax.plot([r["snr_db"] for r in sub], [r["nmse_pbch_db"] for r in sub], style, label=mname, color=color)
        ax.set_title(f"{sc_label} — PBCH-432 NMSE (dB)")
        ax.set_xlabel("SNR (dB)")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("PBCH-432 NMSE (dB)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_direct_vs_ammse_nmse.png", dpi=180)
    plt.close(fig)

    print(f"\n[Done] Saved results to {OUT_DIR} ({time.perf_counter() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
