"""Unified Fair Model Comparison Benchmark (144 RE PBCH DM-RS, TDL-B + TDL-D, Step-1 USRP n78).

Fresh from-scratch training under pure float32/complex64, Zero-Leakage 12k/4k/4k trajectory
splits, seed=42, saving all checkpoints under models/fair_benchmark/ (never touching existing
production checkpoints in models/).

Models trained & evaluated (12 neural + classical + 4-Tier Oracle refs):
  Blind neural (11):
    1.  U1WienerDC-OAI-Lite         (Delay-domain, v-invariant, 1.23M FLOPs)
    2.  U1WienerDC-Pareto           (Delay-domain, v-invariant, 3.75M FLOPs)
    3.  ViT-Blind                   (CE-ViT paper ViT without token module, LS2D)
    4.  CE-ViT-Blind                (CE-ViT w/ strictly blind r_p proxy tokens, LS2D)
    5.  PatchMixer-12x3+Pos         (Real MLP-Mixer, LS2D+PilotMask+SSSMask)
    6.  Complex12x3LiteGated        (Lite Complex Mixer + DWConv + Gated SO(2))
    7.  Spectral-Delay-12x3         (Delay-FFT Complex Mixer, LS2D+PilotMask+SSSMask)
    8.  PhaseEquiv-Hybrid           (Gated SO(2) + Overlap + Complex/Delay Hybrid)
    9.  AMMSE-Transformer-Blind     (Single global W in C^{729x144}, v=0 243x3 slice)
    10. PatchMixerAMMSE-Blind       (Single global W_eff = W_patch @ M_ls2d, 243x3 slice)
    11. AMMSE-Transformer-PerSample (Adaptive W(r_p) @ r_p, v=0 243x3 slice, RMS equiv)
  Known-SNR neural reference (1):
    12. AMMSE-Transformer-PerSNR    (Per-SNR W(SNR) in C^{729x144} [Known SNR Ref])
  Classical & Oracle references:
    - LS + FIR (OAI filt8) [Blind], 1D-LMMSE [Known SNR], Sample 2D-LMMSE (on r_p) [Known SNR]
    - Oracle_TestPop2D, Oracle_STO_CFO_Cond, Oracle_Bucket_STO_CFO, Oracle_PerFrame_Rank1
    - Perfect CSI [Ref]

Usage:
  .\\.venv\\Scripts\\python.exe scripts/run_fair_model_benchmark.py --phase all --skip-existing
  .\\.venv\\Scripts\\python.exe scripts/run_fair_model_benchmark.py --phase train --models CE-ViT-Blind ViT-Blind
  .\\.venv\\Scripts\\python.exe scripts/run_fair_model_benchmark.py --phase eval
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from scripts.run_step1_assumption_diagnostics import (
    apply_per_v_filter,
    apply_sto_cfo_conditional_lmmse,
)
from scripts.train_final_oracle_ce_models import bayes_unbiased_snr_norm_loss
from scripts.train_oai_c_models import MultiPCIPilotExtractor
from src.baselines.estimators import Empirical2DLMMSELowerBound, OracleLMMSEEstimator
from src.data.dataset import split_by_trajectory, verify_zero_leakage
from src.data.scenarios import apply_sto_cfo_impairments
from src.eval.complexity import benchmark_cpu_latency_us, compute_ls_complexity
from src.eval.low_snr_sim import (
    _measure_patchmixer_flops,
    _update_lmmse_bank_for_sigma2,
    build_classical_estimators,
)
from src.eval.runner import (
    EarlyStopping,
    evaluate_predictions_multi_pci,
    generate_noisy_pilots_multi_pci,
)
from src.eval.step1_runner import build_ls2d_preinterpolator
from src.models.ammse import (
    AMMSEModel,
    Canonical243AMMSEWrapper,
    PatchMixerAMMSE,
    estimate_ammse_flops,
)
from src.models.ce_vit import CEViTModel, estimate_ce_vit_flops
from src.models.delay_ce import DelayDomainCEModel, estimate_delay_model_flops
from src.models.lightweight_ce import (
    Complex12x3LiteGated,
    estimate_lightweight_model_flops,
)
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

SCENARIOS: list[str] = ["tdl_b_usrp_n78_step1", "tdl_d_usrp_n78_step1"]
VAL_SNRS: list[float] = [-8.0, -4.0, 0.0, 5.0, 10.0, 20.0]
EVAL_SNRS_9: list[float] = [-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 5.0, 10.0, 20.0]
LOW_SNRS_V1: list[float] = [-7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 2.0]
PERSNR_TRAIN_SNRS: list[float] = sorted(set(EVAL_SNRS_9) | set(LOW_SNRS_V1))
OOD_SNRS: list[float] = [0.0, 20.0]
BLER_MAX_SNR: float = 5.0
N_FFT: int = 512

CKPT_DIR = _REPO_ROOT / "models" / "fair_benchmark"
REPORTS_DIR = _REPO_ROOT / "reports"

ALL_MODEL_NAMES: list[str] = [
    "U1WienerDC-OAI-Lite",
    "U1WienerDC-Pareto",
    "ViT-Blind",
    "CE-ViT-Blind",
    "PatchMixer-12x3+Pos",
    "Complex12x3LiteGated",
    "Spectral-Delay-12x3",
    "PhaseEquiv-Hybrid",
    "AMMSE-Transformer-Blind",
    "PatchMixerAMMSE-Blind",
    "AMMSE-Transformer-PerSample",
    "AMMSE-Transformer-PerSNR",
]

MODEL_FILES: dict[str, str] = {
    "U1WienerDC-OAI-Lite": "u1_wiener_dc_oai_lite.pt",
    "U1WienerDC-Pareto": "u1_wiener_dc_pareto.pt",
    "ViT-Blind": "vit_blind.pt",
    "CE-ViT-Blind": "ce_vit_blind.pt",
    "PatchMixer-12x3+Pos": "patch_mixer_12x3_pos.pt",
    "Complex12x3LiteGated": "complex_12x3_lite_gated.pt",
    "Spectral-Delay-12x3": "spectral_delay_12x3.pt",
    "PhaseEquiv-Hybrid": "phase_equiv_hybrid.pt",
    "AMMSE-Transformer-Blind": "ammse_transformer_blind.pt",
    "PatchMixerAMMSE-Blind": "patch_mixer_ammse_blind.pt",
    "AMMSE-Transformer-PerSample": "ammse_transformer_persample.pt",
    "AMMSE-Transformer-PerSNR": "ammse_transformer_persnr.pt",
}

MODEL_CATEGORIES: dict[str, str] = {
    "U1WienerDC-OAI-Lite": "blind_neural",
    "U1WienerDC-Pareto": "blind_neural",
    "ViT-Blind": "blind_neural",
    "CE-ViT-Blind": "blind_neural",
    "PatchMixer-12x3+Pos": "blind_neural",
    "Complex12x3LiteGated": "blind_neural",
    "Spectral-Delay-12x3": "blind_neural",
    "PhaseEquiv-Hybrid": "blind_neural",
    "AMMSE-Transformer-Blind": "blind_neural",
    "PatchMixerAMMSE-Blind": "blind_neural",
    "AMMSE-Transformer-PerSample": "blind_neural",
    "AMMSE-Transformer-PerSNR": "known_snr_ref",
}


def build_model_and_cfg(name: str) -> tuple[torch.nn.Module, dict[str, Any], dict[str, Any]]:
    """Return ``(model, model_cfg, train_cfg)`` for each benchmark model."""
    if name == "U1WienerDC-OAI-Lite":
        cfg = dict(
            block_type="u1_wiener_dc",
            d_min=-8,
            d_max=28,
            num_layers=2,
            d_latent=16,
            c_gate=16,
            use_coherent_align=True,
            use_dc=True,
            use_fast_eigen_hqs=True,
            use_3sym_periodogram=True,
        )
        tcfg = dict(epochs=100, batch_size=256, lr=3e-3, wd=1e-4, patience_ep=26, eval_bs=512)
        return DelayDomainCEModel(**cfg), cfg, tcfg

    if name == "U1WienerDC-Pareto":
        cfg = dict(
            block_type="u1_wiener_dc",
            d_min=-8,
            d_max=32,
            num_layers=4,
            d_latent=24,
            c_gate=24,
            use_coherent_align=True,
            use_dc=True,
            use_fast_eigen_hqs=True,
            use_3sym_periodogram=True,
        )
        tcfg = dict(epochs=100, batch_size=512, lr=3.5e-3, wd=1e-4, patience_ep=26, eval_bs=512)
        return DelayDomainCEModel(**cfg), cfg, tcfg

    if name == "ViT-Blind":
        cfg = dict(
            n_sc=240,
            n_sym=3,
            patch_f=12,
            patch_t=3,
            d_model=128,
            num_heads=4,
            num_layers=1,
            use_token_module=False,
            rms_scale_equivariant=True,
        )
        tcfg = dict(epochs=100, batch_size=256, lr=2e-3, wd=1e-4, patience_ep=26, eval_bs=512)
        return CEViTModel(**cfg), cfg, tcfg

    if name == "CE-ViT-Blind":
        cfg = dict(
            n_sc=240,
            n_sym=3,
            patch_f=12,
            patch_t=3,
            d_model=128,
            num_heads=4,
            num_layers=1,
            use_token_module=True,
            rms_scale_equivariant=True,
        )
        tcfg = dict(epochs=100, batch_size=256, lr=2e-3, wd=1e-4, patience_ep=26, eval_bs=512)
        return CEViTModel(**cfg), cfg, tcfg

    if name == "PatchMixer-12x3+Pos":
        cfg = dict(
            arch="patch_12x3_pos",
            in_ch=4,
            d_model=128,
            d_token_mix=64,
            d_channel_mix=256,
            num_layers=3,
            n_sc=240,
            n_sym=3,
            act="gelu",
            rms_scale_equivariant=True,
        )
        tcfg = dict(epochs=100, batch_size=256, lr=2e-3, wd=1e-4, patience_ep=26, eval_bs=512)
        return PerSamplePatchMixerNet(**cfg), cfg, tcfg

    if name == "Complex12x3LiteGated":
        cfg = dict(
            n_sc=240,
            n_sym=3,
            d_model=64,
            d_token_mix=32,
            d_channel_mix=128,
            num_layers=2,
            use_sss_mask=True,
            use_rb_pos_emb=True,
            use_freq_dwconv=True,
            use_gated_phase_derot=True,
            act="leaky_relu",
            negative_slope=0.2,
            rms_scale_equivariant=True,
        )
        tcfg = dict(epochs=100, batch_size=256, lr=2e-3, wd=1e-4, patience_ep=26, eval_bs=512)
        return Complex12x3LiteGated(**cfg), cfg, tcfg

    if name == "Spectral-Delay-12x3":
        cfg = dict(
            arch="spectral_delay_12x3",
            in_ch=4,
            d_model=128,
            d_token_mix=64,
            d_channel_mix=256,
            num_layers=3,
            n_sc=240,
            n_sym=3,
            act="leaky_relu",
            negative_slope=0.2,
            rms_scale_equivariant=True,
        )
        tcfg = dict(epochs=100, batch_size=256, lr=2e-3, wd=1e-4, patience_ep=26, eval_bs=512)
        return PerSamplePatchMixerNet(**cfg), cfg, tcfg

    if name == "PhaseEquiv-Hybrid":
        cfg = dict(
            arch="phase_equiv_hybrid",
            in_ch=4,
            d_model=128,
            d_token_mix=64,
            d_channel_mix=256,
            num_layers=3,
            n_sc=240,
            n_sym=3,
            act="leaky_relu",
            negative_slope=0.2,
            rms_scale_equivariant=True,
        )
        tcfg = dict(epochs=100, batch_size=256, lr=2e-3, wd=1e-4, patience_ep=26, eval_bs=512)
        return PerSamplePatchMixerNet(**cfg), cfg, tcfg

    if name in ("AMMSE-Transformer-Blind", "AMMSE-Transformer-PerSNR"):
        cfg = dict(
            num_pilots=144,
            n_subcarriers=243,
            n_symbols=3,
            num_heads_1=27,
            num_heads_2=3,
            d_ffn_mult=4,
            num_layers_1=1,
            num_layers_2=1,
            dropout=0.0,
            filter_mode="global_token",
            encoder_type="transformer",
        )
        epochs = 120 if name == "AMMSE-Transformer-Blind" else 80
        pat = 30 if name == "AMMSE-Transformer-Blind" else 20
        tcfg = dict(epochs=epochs, batch_size=256, lr=1.5e-4, wd=1e-5, patience_ep=pat, eval_bs=512)
        return Canonical243AMMSEWrapper(AMMSEModel(**cfg), rms_scale_equivariant=False), cfg, tcfg

    if name == "PatchMixerAMMSE-Blind":
        cfg = dict(
            n_subcarriers=243,
            n_symbols=3,
            patch_size=(9, 3),
            d_model=128,
            d_token_mix=64,
            d_channel_mix=256,
            num_layers=2,
            dropout=0.0,
            filter_mode="global_token",
        )
        tcfg = dict(epochs=100, batch_size=256, lr=1e-3, wd=1e-5, patience_ep=26, eval_bs=512)
        return Canonical243AMMSEWrapper(PatchMixerAMMSE(**cfg), rms_scale_equivariant=False), cfg, tcfg

    if name == "AMMSE-Transformer-PerSample":
        cfg = dict(
            num_pilots=144,
            n_subcarriers=243,
            n_symbols=3,
            num_heads_1=27,
            num_heads_2=3,
            d_ffn_mult=4,
            num_layers_1=1,
            num_layers_2=1,
            dropout=0.0,
            filter_mode="per_sample",
            encoder_type="transformer",
        )
        tcfg = dict(epochs=25, batch_size=64, lr=5e-4, wd=1e-4, patience_ep=10, eval_bs=64, val_max_samples=500)
        return Canonical243AMMSEWrapper(AMMSEModel(**cfg), rms_scale_equivariant=True), cfg, tcfg

    raise ValueError(f"Unknown model name: {name!r}")


def forward_model(
    name: str,
    model: torch.nn.Module,
    r_p: torch.Tensor,
    pci: torch.Tensor,
    ls2d: Any,
    inp_builder: SSBInputBuilder,
) -> torch.Tensor:
    """Unified forward dispatch returning (B, 720) complex64."""
    if name in ("U1WienerDC-OAI-Lite", "U1WienerDC-Pareto"):
        return model(r_p, pci)

    if name in ("AMMSE-Transformer-Blind", "PatchMixerAMMSE-Blind", "AMMSE-Transformer-PerSample", "AMMSE-Transformer-PerSNR"):
        return model(r_p, pci)

    h_init = ls2d.estimate(r_p, pci)
    if name in ("ViT-Blind", "CE-ViT-Blind"):
        return model(h_init, r_p)

    if name == "Complex12x3LiteGated":
        base_grid = unvec_grid(h_init.to(torch.complex64), 240, 3)
        return model(base_grid, r_p)

    if name in ("PatchMixer-12x3+Pos", "Spectral-Delay-12x3", "PhaseEquiv-Hybrid"):
        x_in, base_grid = inp_builder.build("ls2d_mask", h_init, r_p, pci)
        return model(x_in, base_grid, r_p=r_p)

    raise ValueError(f"Unhandled model forward: {name!r}")


@torch.no_grad()
def predict_batched(
    name: str,
    model: torch.nn.Module,
    r_p: torch.Tensor,
    pci: torch.Tensor,
    ls2d: Any,
    inp_builder: SSBInputBuilder,
    batch_size: int = 512,
) -> torch.Tensor:
    n = int(r_p.shape[0])
    if n <= batch_size:
        return forward_model(name, model, r_p, pci, ls2d, inp_builder)
    chunks = []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        chunks.append(forward_model(name, model, r_p[s:e], pci[s:e], ls2d, inp_builder))
    return torch.cat(chunks, dim=0)


def direct_linear_mse_loss(
    extractor: MultiPCIPilotExtractor,
    h_pred: torch.Tensor,
    h_true: torch.Tensor,
    pci: torch.Tensor,
) -> torch.Tensor:
    """Direct linear PBCH-432 + 0.05 * Full-720 NMSE loss for fixed-SNR A-MMSE training."""
    v = (pci % 4).long()
    idx = extractor.pbch_idx[v]
    hp = torch.gather(h_pred, 1, idx)
    ht = torch.gather(h_true, 1, idx)
    pbch_mse = (hp - ht).abs().square().sum(dim=1) / (ht.abs().square().sum(dim=1) + 1e-12)
    full_mse = (h_pred - h_true).abs().square().sum(dim=1) / (h_true.abs().square().sum(dim=1) + 1e-12)
    return (pbch_mse + 0.05 * full_mse).mean()


def compute_model_complexity_stats(name: str, model: torch.nn.Module, cfg: dict[str, Any]) -> dict[str, Any]:
    """Compute exact real-valued FLOPs, inference params, FP32 memory (MB), and notes."""
    ls_flops = int(compute_ls_complexity(240, (60, 24, 60), 144)["flops"])

    if name in ("U1WienerDC-OAI-Lite", "U1WienerDC-Pareto"):
        info = estimate_delay_model_flops(model)  # type: ignore[arg-type]
        params = int(info["n_params"])
        return {
            "flops_per_ssb": int(info["total_flops"]),
            "params": params,
            "train_encoder_params": params,
            "fp32_mem_mb": round(params * 4.0 / (1024.0 ** 2), 4),
            "notes": f"Delay-domain raw r_p (fe={info['frontend_flops']/1e3:.0f}k, bb={info['backbone_flops']/1e3:.0f}k, syn={info['synthesis_flops']/1e3:.0f}k)",
        }

    if name in ("ViT-Blind", "CE-ViT-Blind"):
        info = estimate_ce_vit_flops(model, include_ls2d=False)  # type: ignore[arg-type]
        total_flops = ls_flops + int(info["total_flops"])
        params = int(info["params"])
        return {
            "flops_per_ssb": total_flops,
            "params": params,
            "train_encoder_params": params,
            "fp32_mem_mb": round(params * 4.0 / (1024.0 ** 2), 4),
            "notes": f"Includes LS-2D ({ls_flops} FLOPs) + ViT ({info['total_flops']} FLOPs)",
        }

    if name == "Complex12x3LiteGated":
        nn_flops = int(estimate_lightweight_model_flops(model))  # type: ignore[arg-type]
        params = int(sum(p.numel() for p in model.parameters()))
        return {
            "flops_per_ssb": ls_flops + nn_flops,
            "params": params,
            "train_encoder_params": params,
            "fp32_mem_mb": round(params * 4.0 / (1024.0 ** 2), 4),
            "notes": f"Includes LS-2D ({ls_flops} FLOPs) + Complex12x3Lite ({nn_flops} FLOPs)",
        }

    if name in ("PatchMixer-12x3+Pos", "Spectral-Delay-12x3", "PhaseEquiv-Hybrid"):
        nn_flops = int(_measure_patchmixer_flops(cfg["arch"], cfg))
        params = int(sum(p.numel() for p in model.parameters()))
        return {
            "flops_per_ssb": ls_flops + nn_flops,
            "params": params,
            "train_encoder_params": params,
            "fp32_mem_mb": round(params * 4.0 / (1024.0 ** 2), 4),
            "notes": f"Includes LS-2D ({ls_flops} FLOPs) + Mixer ({nn_flops} FLOPs)",
        }

    if name in ("AMMSE-Transformer-Blind", "PatchMixerAMMSE-Blind", "AMMSE-Transformer-PerSNR"):
        info = estimate_ammse_flops(model)  # type: ignore[arg-type]
        return {
            "flops_per_ssb": int(info["total_flops"]),
            "params": int(info["params"]),
            "train_encoder_params": int(info["train_encoder_params"]),
            "fp32_mem_mb": float(info["fp32_mem_mb"]),
            "notes": f"Exported W_eff (729x144) linear matmul; train_enc_params={info['train_encoder_params']:,}",
        }

    if name == "AMMSE-Transformer-PerSample":
        info = estimate_ammse_flops(model)  # type: ignore[arg-type]
        return {
            "flops_per_ssb": int(info["total_flops"]),
            "params": int(info["params"]),
            "train_encoder_params": int(info["train_encoder_params"]),
            "fp32_mem_mb": float(info["fp32_mem_mb"]),
            "notes": "Per-sample W(r_p)@r_p encoder + residual FC decoder",
        }

    raise ValueError(f"Unknown model for FLOPs: {name!r}")


def train_unified_model(
    name: str,
    h_tr_all: torch.Tensor,
    pci_tr_all: torch.Tensor,
    val_sets: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    extractor: MultiPCIPilotExtractor,
    ls2d: Any,
    inp_builder: SSBInputBuilder,
    device: torch.device,
    seed: int = 42,
    snr_lo: float = -11.0,
    snr_hi: float = 23.0,
) -> Path:
    torch.manual_seed(seed)
    model, cfg, tcfg = build_model_and_cfg(name)
    model = model.to(device)
    stats = compute_model_complexity_stats(name, model, cfg)

    epochs = int(tcfg["epochs"])
    batch_size = int(tcfg["batch_size"])
    lr = float(tcfg["lr"])
    wd = float(tcfg["wd"])
    eval_bs = int(tcfg["eval_bs"])
    val_max_samples = tcfg.get("val_max_samples", None)
    patience_evals = max(1, int(tcfg["patience_ep"]) // 2)

    opt = AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=max(lr * 0.01, 1e-5))
    stopper = EarlyStopping(patience=patience_evals)

    n_tr = int(h_tr_all.shape[0])
    t0 = time.perf_counter()
    print(
        f"\n[Train] {name} | params={stats['params']:,} | FLOPs={stats['flops_per_ssb']/1e6:.3f}M | "
        f"ep={epochs} bs={batch_size} lr={lr:.1e} | SNR=[{snr_lo},{snr_hi}] dB",
        flush=True,
    )

    for ep in range(epochs):
        t_ep = time.perf_counter()
        model.train()
        perm = torch.randperm(n_tr, device=device)
        ep_loss = 0.0
        n_batches = 0
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            hb = h_tr_all[idx]
            pb = pci_tr_all[idx]
            snr_b = torch.empty((hb.shape[0],), device=device, dtype=torch.float32).uniform_(snr_lo, snr_hi)
            with torch.no_grad():
                rpb = extractor.make_noisy_pilots(hb, pb, snr_b)

            opt.zero_grad(set_to_none=True)
            h_hat = forward_model(name, model, rpb, pb, ls2d, inp_builder)
            loss = bayes_unbiased_snr_norm_loss(extractor, h_hat, hb, pb, snr_b)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in {name} at ep {ep+1}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
        sched.step()
        ep_dt = time.perf_counter() - t_ep

        if (ep + 1) % 2 == 0 or ep == 0 or ep == epochs - 1:
            model.eval()
            val_dbs = []
            with torch.no_grad():
                for rp_v, h_v, pci_v in val_sets:
                    if val_max_samples is not None:
                        rp_v = rp_v[: int(val_max_samples)]
                        h_v = h_v[: int(val_max_samples)]
                        pci_v = pci_v[: int(val_max_samples)]
                    hv_hat = predict_batched(name, model, rp_v, pci_v, ls2d, inp_builder, batch_size=eval_bs)
                    m = evaluate_predictions_multi_pci(hv_hat, h_v, pci_v, grid_mode="pbch_symbols")
                    val_dbs.append(float(m["nmse_pbch_db"]))
            mean_val_db = sum(val_dbs) / len(val_dbs)
            stopped = stopper.step(mean_val_db, model, ep) if (ep + 1) % 2 == 0 or ep == epochs - 1 else False
            if ep == 0 or (ep + 1) % 10 == 0 or ep == epochs - 1:
                print(
                    f"  ep {ep+1:3d}/{epochs} ({ep_dt:.2f}s) | loss={ep_loss/n_batches:.4f} | "
                    f"val_mean={mean_val_db:6.2f} dB (best={stopper.best_loss:6.2f} @ ep {stopper.best_epoch+1}) | "
                    f"lr={opt.param_groups[0]['lr']:.2e}",
                    flush=True,
                )
            if stopped:
                print(f"  [EarlyStop] {name} stopped at ep {ep+1} (best={stopper.best_loss:.2f} dB @ ep {stopper.best_epoch+1})", flush=True)
                break

    stopper.restore_best(model)
    model.eval()

    ckpt_payload: dict[str, Any] = {
        "name": name,
        "category": MODEL_CATEGORIES[name],
        "config": cfg,
        "train_cfg": tcfg,
        "snr_range": [snr_lo, snr_hi],
        "seed": seed,
        "best_val_mean_db": float(stopper.best_loss),
        "best_epoch": int(stopper.best_epoch + 1),
        "train_time_s": round(time.perf_counter() - t0, 2),
        "complexity": stats,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }

    if isinstance(model, Canonical243AMMSEWrapper) and model.core.filter_mode == "global_token":
        with torch.no_grad():
            W_eff = model.export_effective_filter().cpu()
        ckpt_payload["W_eff"] = W_eff

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CKPT_DIR / MODEL_FILES[name]
    torch.save(ckpt_payload, out_path)
    print(f"[Saved] {out_path} | best_val={stopper.best_loss:.3f} dB | time={ckpt_payload['train_time_s']:.1f}s", flush=True)

    del model, opt, sched, stopper
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_path


def train_ammse_persnr(
    h_tr_all: torch.Tensor,
    pci_tr_all: torch.Tensor,
    splits: dict[str, Any],
    extractor: MultiPCIPilotExtractor,
    device: torch.device,
    seed: int = 42,
) -> Path:
    """Train per-SNR global_token A-MMSE (243x3 canonical shift) for all 13 eval SNRs [Known SNR Ref]."""
    name = "AMMSE-Transformer-PerSNR"
    _, cfg, tcfg = build_model_and_cfg(name)
    epochs = int(tcfg["epochs"])
    batch_size = int(tcfg["batch_size"])
    lr = float(tcfg["lr"])
    wd = float(tcfg["wd"])
    patience_evals = max(1, int(tcfg["patience_ep"]) // 2)

    filters_by_snr: dict[float, torch.Tensor] = {}
    val_db_by_snr: dict[str, float] = {}
    t_total0 = time.perf_counter()
    print(f"\n[Train] {name} [Known SNR Ref] | {len(PERSNR_TRAIN_SNRS)} SNRs: {PERSNR_TRAIN_SNRS}", flush=True)

    for snr_db in PERSNR_TRAIN_SNRS:
        snr_tag = int(round(snr_db * 100))
        torch.manual_seed(seed + snr_tag)
        model = Canonical243AMMSEWrapper(AMMSEModel(**cfg), rms_scale_equivariant=False).to(device)
        opt = AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        stopper = EarlyStopping(patience=patience_evals)

        # Deterministic fixed-SNR validation set across both scenarios
        val_pair = []
        for sc in SCENARIOS:
            sp = splits[sc]
            rp_v, h_v, _ = generate_noisy_pilots_multi_pci(
                sp.val["H"], sp.val["pci"].to(device), snr_db, seed=seed + 150000 + snr_tag, device=device
            )
            val_pair.append((rp_v, h_v, sp.val["pci"].to(device)))

        n_tr = int(h_tr_all.shape[0])
        # Pre-generate fixed noisy pilots for this SNR? Actually resample on-the-fly each epoch to avoid overfitting!
        t0 = time.perf_counter()
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            snr_t = torch.full((batch_size,), snr_db, device=device, dtype=torch.float32)
            for s in range(0, n_tr, batch_size):
                idx = perm[s : s + batch_size]
                hb = h_tr_all[idx]
                pb = pci_tr_all[idx]
                st = snr_t if hb.shape[0] == batch_size else torch.full((hb.shape[0],), snr_db, device=device, dtype=torch.float32)
                with torch.no_grad():
                    rpb = extractor.make_noisy_pilots(hb, pb, st)
                opt.zero_grad(set_to_none=True)
                h_hat = model(rpb, pb)
                loss = direct_linear_mse_loss(extractor, h_hat, hb, pb)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss in {name}@{snr_db} ep {ep+1}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            if (ep + 1) % 2 == 0 or ep == epochs - 1:
                model.eval()
                vdbs = []
                with torch.no_grad():
                    for rp_v, h_v, pci_v in val_pair:
                        hv_hat = model(rp_v, pci_v)
                        vdbs.append(float(evaluate_predictions_multi_pci(hv_hat, h_v, pci_v, grid_mode="pbch_symbols")["nmse_pbch_db"]))
                if stopper.step(sum(vdbs) / len(vdbs), model, ep):
                    break

        stopper.restore_best(model)
        model.eval()
        with torch.no_grad():
            filters_by_snr[float(snr_db)] = model.export_effective_filter().cpu()
        val_db_by_snr[str(snr_db)] = round(float(stopper.best_loss), 4)
        print(
            f"  SNR={snr_db:5.1f} dB | best_val={stopper.best_loss:6.2f} dB @ ep {stopper.best_epoch+1:2d} | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        del model, opt, sched, stopper
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ref_model, ref_cfg, _ = build_model_and_cfg(name)
    stats = compute_model_complexity_stats(name, ref_model, ref_cfg)
    payload = {
        "name": name,
        "category": MODEL_CATEGORIES[name],
        "config": cfg,
        "train_cfg": tcfg,
        "snrs": PERSNR_TRAIN_SNRS,
        "val_db_by_snr": val_db_by_snr,
        "filters_by_snr": filters_by_snr,
        "train_time_s": round(time.perf_counter() - t_total0, 2),
        "complexity": stats,
    }
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CKPT_DIR / MODEL_FILES[name]
    torch.save(payload, out_path)
    print(f"[Saved] {out_path} | total_time={payload['train_time_s']:.1f}s", flush=True)
    return out_path


@torch.no_grad()
def _region_metrics(h_pred: torch.Tensor, h_true: torch.Tensor) -> dict[str, float]:
    Hp = unvec_grid(h_pred, 240, 3)
    Ht = unvec_grid(h_true, 240, 3)
    err = (Hp - Ht).abs().square()
    pwr = Ht.abs().square()
    k_mod = torch.arange(240, device=h_pred.device) % 12
    rb_edge = (k_mod == 0) | (k_mod == 11)

    def _db(e: torch.Tensor, p: torch.Tensor) -> float:
        return round(float(10.0 * math.log10(max((e.sum() / (p.sum() + 1e-12)).item(), 1e-12))), 4)

    edge_db = _db(err[:, rb_edge, :], pwr[:, rb_edge, :])
    int_db = _db(err[:, ~rb_edge, :], pwr[:, ~rb_edge, :])
    sss_db = _db(err[:, 48:192, 1], pwr[:, 48:192, 1])
    return {
        "nmse_rb_edge_db": edge_db,
        "nmse_rb_interior_db": int_db,
        "rb_edge_gap_db": round(edge_db - int_db, 4),
        "nmse_sss_hole_db": sss_db,
    }


def _save_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_trained_runner(name: str, device: torch.device) -> dict[str, Any]:
    """Load trained checkpoint from models/fair_benchmark/ and return inference + profiling bundle."""
    path = CKPT_DIR / MODEL_FILES[name]
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint missing for {name}: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=False)

    if name == "AMMSE-Transformer-PerSNR":
        filters_gpu = {float(k): v.to(device=device, dtype=torch.complex64) for k, v in ck["filters_by_snr"].items()}
        filters_cpu = {float(k): v.to(device="cpu", dtype=torch.complex64) for k, v in ck["filters_by_snr"].items()}
        return {
            "name": name,
            "category": MODEL_CATEGORIES[name],
            "kind": "persnr_filter",
            "filters_gpu": filters_gpu,
            "filters_cpu": filters_cpu,
            "complexity": dict(ck["complexity"]),
            "eval_bs": 512,
        }

    if "W_eff" in ck:
        W_cpu = ck["W_eff"].to(device="cpu", dtype=torch.complex64)
        W_gpu = W_cpu.to(device)
        return {
            "name": name,
            "category": MODEL_CATEGORIES[name],
            "kind": "fixed_filter",
            "W_gpu": W_gpu,
            "W_cpu": W_cpu,
            "complexity": dict(ck["complexity"]),
            "eval_bs": 512,
        }

    model_cpu, cfg, tcfg = build_model_and_cfg(name)
    model_cpu.load_state_dict(ck["state_dict"])
    model_cpu.eval()
    model_gpu, _, _ = build_model_and_cfg(name)
    model_gpu.load_state_dict(ck["state_dict"])
    model_gpu = model_gpu.to(device).eval()
    return {
        "name": name,
        "category": MODEL_CATEGORIES[name],
        "kind": "nn",
        "model_cpu": model_cpu,
        "model_gpu": model_gpu,
        "cfg": cfg,
        "complexity": dict(ck["complexity"]),
        "eval_bs": int(tcfg["eval_bs"]),
    }


@torch.no_grad()
def run_bundle(
    bundle: dict[str, Any],
    r_p: torch.Tensor,
    pci: torch.Tensor,
    snr_db: float,
    ls2d: Any,
    inp_builder: SSBInputBuilder,
    on_cpu: bool = False,
) -> torch.Tensor:
    kind = bundle["kind"]
    if kind == "fixed_filter":
        W = bundle["W_cpu"] if on_cpu else bundle["W_gpu"]
        return Canonical243AMMSEWrapper.apply_effective_filter(W, r_p, pci)
    if kind == "persnr_filter":
        bank = bundle["filters_cpu"] if on_cpu else bundle["filters_gpu"]
        key = min(bank.keys(), key=lambda k: abs(k - float(snr_db)))
        return Canonical243AMMSEWrapper.apply_effective_filter(bank[key], r_p, pci)
    model = bundle["model_cpu"] if on_cpu else bundle["model_gpu"]
    return predict_batched(bundle["name"], model, r_p, pci, ls2d, inp_builder, batch_size=bundle["eval_bs"])


def run_evaluation(
    model_names: list[str],
    splits: dict[str, Any],
    device: torch.device,
    seed: int = 42,
) -> None:
    dev_str = str(device)
    ls2d_gpu = build_ls2d_preinterpolator(grid_mode="pbch_symbols", boundary_mode="hold", device=device)
    ls2d_cpu = build_ls2d_preinterpolator(grid_mode="pbch_symbols", boundary_mode="hold", device="cpu")
    inp_gpu = SSBInputBuilder(device=device)
    inp_cpu = SSBInputBuilder(device=torch.device("cpu"))

    bundles = [load_trained_runner(n, device) for n in model_names if (CKPT_DIR / MODEL_FILES[n]).exists()]
    print(f"\n[Eval] Loaded {len(bundles)} trained checkpoints from {CKPT_DIR}", flush=True)

    # 1. CPU 1-thread latency & complexity profile
    sample_rp = torch.complex(torch.randn(1, 144), torch.randn(1, 144)).contiguous()
    sample_pci = torch.tensor([0], dtype=torch.long).contiguous()
    complexity_map: dict[str, dict[str, Any]] = {}

    classical_prof, _, _ = build_classical_estimators(splits["tdl_b_usrp_n78_step1"].train["H"], device=device)
    for est in classical_prof:
        if est.name == "LS + 2D Linear":
            continue
        prof = est.profile_complexity(sample_rp, sample_pci, sigma2=1.0, warmup=20, iters=150, slot_duration_us=500.0)
        complexity_map[est.name] = {
            "flops_per_ssb": prof["flops_per_ssb"],
            "flops_m": prof["flops_m"],
            "params": prof["params"],
            "train_encoder_params": prof["params"],
            "fp32_mem_mb": prof["memory_mb"],
            "cpu_median_us": prof["cpu_median_us"],
            "cpu_p95_us": prof["cpu_p95_us"],
            "slot_budget_pct": prof["slot_budget_pct"],
            "notes": prof["notes"],
        }

    for b in bundles:
        st = b["complexity"]
        iters = 30 if b["name"] == "AMMSE-Transformer-PerSample" else 200
        warmup = 5 if b["name"] == "AMMSE-Transformer-PerSample" else 20
        lat = benchmark_cpu_latency_us(
            lambda b=b: run_bundle(b, sample_rp, sample_pci, 0.0, ls2d_cpu, inp_cpu, on_cpu=True),
            warmup=warmup,
            iters=iters,
            num_threads=1,
            slot_duration_us=500.0,
        )
        complexity_map[b["name"]] = {
            "flops_per_ssb": int(st["flops_per_ssb"]),
            "flops_m": round(st["flops_per_ssb"] / 1e6, 4),
            "params": int(st["params"]),
            "train_encoder_params": int(st.get("train_encoder_params", st["params"])),
            "fp32_mem_mb": round(float(st["fp32_mem_mb"]), 4),
            "cpu_median_us": round(float(lat["median_us"]), 2),
            "cpu_p95_us": round(float(lat["p95_us"]), 2),
            "slot_budget_pct": round(float(lat["slot_budget_pct"]), 2),
            "notes": st["notes"],
        }
        print(
            f"  [Prof] {b['name']:28s} | FLOPs={st['flops_per_ssb']/1e6:8.3f}M | "
            f"params={st['params']:9,} | mem={st['fp32_mem_mb']:6.3f} MB | "
            f"CPU-1T={lat['median_us']:8.1f} us ({lat['slot_budget_pct']:5.1f}%)",
            flush=True,
        )

    rows_9: list[dict[str, Any]] = []
    ood_rows: list[dict[str, Any]] = []
    low_rows: list[dict[str, Any]] = []

    for sc in SCENARIOS:
        print(f"\n==================== 9-SNR FAIR EVAL: {sc} ====================", flush=True)
        sp = splits[sc]
        classical_ests, _, _ = build_classical_estimators(sp.train["H"], device=device)
        classical_ests = [e for e in classical_ests if e.name != "LS + 2D Linear"]
        H_te = sp.test["H"]
        H_te_c = sp.test["H_clean"]
        pci_te = sp.test["pci"].to(device)
        sto_te = sp.test["sto_samples"].to(device)
        cfo_te = sp.test["cfo_deg_per_sym"].to(device)
        ds_te = sp.test["delay_spread_s"].to(device)
        n_test = int(H_te.shape[0])

        h_te_vec = vec_grid(H_te.to(device=device, dtype=torch.complex64))
        hc_te_vec = vec_grid(H_te_c.to(device=device, dtype=torch.complex64))

        # Oracle bounds (theoretical lower bounds ONLY)
        lb_pop = Empirical2DLMMSELowerBound("pbch_symbols").fit(h_te_vec)
        lb_base = Empirical2DLMMSELowerBound("pbch_symbols").fit(hc_te_vec)
        uniq_ds = torch.unique(ds_te)
        lb_buckets = {float(u.item()): Empirical2DLMMSELowerBound("pbch_symbols").fit(hc_te_vec[ds_te == u]) for u in uniq_ds}

        # Deterministic TX PBCH bits
        tx_gen = torch.Generator(device="cpu").manual_seed(seed + 77777)
        mib_bits = torch.randint(0, 2, (n_test, BCH_MIB_BITS), generator=tx_gen, dtype=torch.int64).to(device)
        payload_bits = bch_payload_generate(mib_bits, sfn=0, n_hf=0, ssb_index=0, l_max=8)
        x_pbch = pbch_encode_multi_pci(payload_bits, pci=pci_te, ssb_index=0, l_max=8, device=device)
        h_true_d = extract_pbch_re_multi_pci(h_te_vec, pci=pci_te, grid_mode="pbch_symbols")

        # OOD sync stress channel (±8 samp / ±700 Hz ≡ ±8.4 deg/sym)
        ood_gen = torch.Generator(device="cpu").manual_seed(seed + 8888)
        sto_ood = (torch.rand(n_test, generator=ood_gen) * 2.0 - 1.0) * 8.0
        cfo_ood = (torch.rand(n_test, generator=ood_gen) * 2.0 - 1.0) * 8.4
        H_te_ood = apply_sto_cfo_impairments(H_te_c, sto_ood, cfo_ood, symbol_indices=(1, 2, 3), n_fft=N_FFT)
        h_te_ood_vec = vec_grid(H_te_ood.to(device=device, dtype=torch.complex64))
        lb_pop_ood = Empirical2DLMMSELowerBound("pbch_symbols").fit(h_te_ood_vec)
        sto_ood_d, cfo_ood_d = sto_ood.to(device), cfo_ood.to(device)

        id_cache: dict[tuple[str, float], float] = {}

        # Part A: 9-SNR Sweep
        for snr_db in EVAL_SNRS_9:
            snr_tag = int(round(snr_db * 100))
            rp_te, _, sigma2 = generate_noisy_pilots_multi_pci(
                H_te, pci_te, snr_db, seed=seed + 300000 + snr_tag, device=device
            )
            y_d: torch.Tensor | None = None
            if snr_db <= BLER_MAX_SNR:
                data_gen = torch.Generator(device=device).manual_seed(seed + 500000 + snr_tag)
                std = math.sqrt(sigma2 / 2.0)
                z_d = torch.complex(
                    torch.randn((n_test, NUM_PBCH_DATA_RES), device=device, dtype=torch.float32, generator=data_gen) * std,
                    torch.randn((n_test, NUM_PBCH_DATA_RES), device=device, dtype=torch.float32, generator=data_gen) * std,
                )
                y_d = h_true_d * x_pbch + z_d

            with torch.no_grad():
                W_pop = {v: lb_pop.get_filter(SSBGridSpec(v, "pbch_symbols", device=dev_str).pilot_flat_indices, sigma2) for v in range(4)}
                W_base = {v: lb_base.get_filter(SSBGridSpec(v, "pbch_symbols", device=dev_str).pilot_flat_indices, sigma2) for v in range(4)}
                p_pop = apply_per_v_filter(W_pop, rp_te, pci_te)
                p_cond = apply_sto_cfo_conditional_lmmse(W_base, rp_te, pci_te, sto_te, cfo_te)
                p_bkt = torch.empty_like(h_te_vec)
                for u in uniq_ds:
                    mask = ds_te == u
                    W_u = {v: lb_buckets[float(u.item())].get_filter(SSBGridSpec(v, "pbch_symbols", device=dev_str).pilot_flat_indices, sigma2) for v in range(4)}
                    p_bkt[mask] = apply_sto_cfo_conditional_lmmse(W_u, rp_te[mask], pci_te[mask], sto_te[mask], cfo_te[mask])
                p_pf = OracleLMMSEEstimator.estimate_per_frame_oracle_multi_pci(h_te_vec, rp_te, pci_te, sigma2)

                preds: list[tuple[str, str, torch.Tensor]] = []
                for est in classical_ests:
                    _update_lmmse_bank_for_sigma2(est, sigma2)
                    cat = "classical_blind" if "LS" in est.name else "classical_known_snr"
                    preds.append((est.name, cat, est.estimate(rp_te, pci_te, sigma2)))
                for b in bundles:
                    h_hat = run_bundle(b, rp_te, pci_te, snr_db, ls2d_gpu, inp_gpu, on_cpu=False)
                    preds.append((b["name"], b["category"], h_hat))
                preds.extend([
                    ("Oracle_TestPop2D", "oracle_bound", p_pop),
                    ("Oracle_STO_CFO_Cond", "oracle_bound", p_cond),
                    ("Oracle_Bucket_STO_CFO", "oracle_bound", p_bkt),
                    ("Oracle_PerFrame_Rank1", "oracle_bound", p_pf),
                    ("Perfect CSI [Ref]", "reference", h_te_vec),
                ])

                log_parts = [f"SNR={snr_db:5.1f}"]
                for m_name, cat, h_hat in preds:
                    if m_name == "Perfect CSI [Ref]":
                        pbch_db, full_db = None, None
                        reg = {"nmse_rb_edge_db": None, "nmse_rb_interior_db": None, "rb_edge_gap_db": None, "nmse_sss_hole_db": None}
                    else:
                        m = evaluate_predictions_multi_pci(h_hat, h_te_vec, pci_te, grid_mode="pbch_symbols")
                        pbch_db = round(float(m["nmse_pbch_db"]), 4)
                        full_db = round(float(m["nmse_full_db"]), 4)
                        reg = _region_metrics(h_hat, h_te_vec)

                    bler, crc_ok, evm_pct = None, None, None
                    if y_d is not None:
                        h_est_d = extract_pbch_re_multi_pci(h_hat, pci_te, grid_mode="pbch_symbols")
                        eq_syms, no_eff = equalize_pbch_siso(y_d, h_est_d, sigma2=sigma2)
                        dec = pbch_decode_multi_pci(eq_syms, no_eff, pci=pci_te, ssb_index=0, l_max=8, list_size=8, batch_size=512)
                        bler = round(float(dec["block_error"].float().mean().item()), 6)
                        crc_ok = round(float(dec["crc_ok"].float().mean().item()), 6)
                        evm_pct = round(float(dec["evm_percent"].mean().item()), 4)

                    rows_9.append(
                        {
                            "scenario": sc,
                            "snr_db": snr_db,
                            "method": m_name,
                            "category": cat,
                            "nmse_pbch_db": pbch_db,
                            "nmse_full_db": full_db,
                            "crc_pass_rate": crc_ok,
                            "bler": bler,
                            "evm_pct": evm_pct,
                            **reg,
                        }
                    )
                    if snr_db in OOD_SNRS and pbch_db is not None:
                        id_cache[(m_name, snr_db)] = pbch_db
                    if m_name in ("U1WienerDC-Pareto", "CE-ViT-Blind", "PhaseEquiv-Hybrid", "AMMSE-Transformer-Blind"):
                        log_parts.append(f"{m_name.split('-')[0]}:{pbch_db:6.2f}")
                print(" | ".join(log_parts), flush=True)

        # Part A-2: OOD Sync Stress
        for snr_db in OOD_SNRS:
            snr_tag = int(round(snr_db * 100))
            rp_ood, _, sigma2_ood = generate_noisy_pilots_multi_pci(
                H_te_ood, pci_te, snr_db, seed=seed + 700000 + snr_tag, device=device
            )
            with torch.no_grad():
                W_pop_o = {v: lb_pop_ood.get_filter(SSBGridSpec(v, "pbch_symbols", device=dev_str).pilot_flat_indices, sigma2_ood) for v in range(4)}
                W_base_o = {v: lb_base.get_filter(SSBGridSpec(v, "pbch_symbols", device=dev_str).pilot_flat_indices, sigma2_ood) for v in range(4)}
                ood_preds: list[tuple[str, torch.Tensor]] = []
                for est in classical_ests:
                    _update_lmmse_bank_for_sigma2(est, sigma2_ood)
                    ood_preds.append((est.name, est.estimate(rp_ood, pci_te, sigma2_ood)))
                for b in bundles:
                    ood_preds.append((b["name"], run_bundle(b, rp_ood, pci_te, snr_db, ls2d_gpu, inp_gpu, on_cpu=False)))
                ood_preds.extend([
                    ("Oracle_TestPop2D", apply_per_v_filter(W_pop_o, rp_ood, pci_te)),
                    ("Oracle_STO_CFO_Cond", apply_sto_cfo_conditional_lmmse(W_base_o, rp_ood, pci_te, sto_ood_d, cfo_ood_d)),
                    ("Oracle_PerFrame_Rank1", OracleLMMSEEstimator.estimate_per_frame_oracle_multi_pci(h_te_ood_vec, rp_ood, pci_te, sigma2_ood)),
                ])
                for m_name, h_hat_o in ood_preds:
                    ood_db = round(float(evaluate_predictions_multi_pci(h_hat_o, h_te_ood_vec, pci_te, grid_mode="pbch_symbols")["nmse_pbch_db"]), 4)
                    id_db = id_cache[(m_name, snr_db)]
                    ood_rows.append(
                        {
                            "scenario": sc,
                            "snr_db": snr_db,
                            "method": m_name,
                            "id_nmse_db": id_db,
                            "ood_nmse_db": ood_db,
                            "degradation_db": round(ood_db - id_db, 4),
                        }
                    )

        # Part B: Low-SNR v1 dense sweep [-7..2] dB
        print(f"-------------------- LOW-SNR v1 SWEEP: {sc} --------------------", flush=True)
        for snr_db in LOW_SNRS_V1:
            snr_tag = int(round(snr_db * 100))
            rp_te, _, sigma2 = generate_noisy_pilots_multi_pci(
                H_te, pci_te, snr_db, seed=seed + 300000 + snr_tag, device=device
            )
            data_gen = torch.Generator(device=device).manual_seed(seed + 500000 + snr_tag)
            std = math.sqrt(sigma2 / 2.0)
            z_d = torch.complex(
                torch.randn((n_test, NUM_PBCH_DATA_RES), device=device, dtype=torch.float32, generator=data_gen) * std,
                torch.randn((n_test, NUM_PBCH_DATA_RES), device=device, dtype=torch.float32, generator=data_gen) * std,
            )
            y_d = h_true_d * x_pbch + z_d

            with torch.no_grad():
                low_preds: list[tuple[str, str, torch.Tensor]] = []
                for est in classical_ests:
                    _update_lmmse_bank_for_sigma2(est, sigma2)
                    cat = "classical_blind" if "LS" in est.name else "classical_known_snr"
                    low_preds.append((est.name, cat, est.estimate(rp_te, pci_te, sigma2)))
                for b in bundles:
                    low_preds.append((b["name"], b["category"], run_bundle(b, rp_te, pci_te, snr_db, ls2d_gpu, inp_gpu, on_cpu=False)))
                low_preds.append(("Oracle_PerFrame_Rank1", "oracle_bound", OracleLMMSEEstimator.estimate_per_frame_oracle_multi_pci(h_te_vec, rp_te, pci_te, sigma2)))
                low_preds.append(("Perfect CSI [Ref]", "reference", h_te_vec))

                for m_name, cat, h_hat in low_preds:
                    pbch_db = None if m_name == "Perfect CSI [Ref]" else round(float(evaluate_predictions_multi_pci(h_hat, h_te_vec, pci_te, grid_mode="pbch_symbols")["nmse_pbch_db"]), 4)
                    h_est_d = extract_pbch_re_multi_pci(h_hat, pci_te, grid_mode="pbch_symbols")
                    eq_syms, no_eff = equalize_pbch_siso(y_d, h_est_d, sigma2=sigma2)
                    dec = pbch_decode_multi_pci(eq_syms, no_eff, pci=pci_te, ssb_index=0, l_max=8, list_size=8, batch_size=512)
                    low_rows.append(
                        {
                            "scenario": sc,
                            "snr_db": snr_db,
                            "method": m_name,
                            "category": cat,
                            "nmse_pbch_db": pbch_db,
                            "bler": round(float(dec["block_error"].float().mean().item()), 6),
                            "crc_pass_rate": round(float(dec["crc_ok"].float().mean().item()), 6),
                            "evm_pct": round(float(dec["evm_percent"].mean().item()), 4),
                        }
                    )

    # Build summary table
    summary_rows: list[dict[str, Any]] = []
    methods_ordered = list(dict.fromkeys(r["method"] for r in rows_9))
    for sc in SCENARIOS:
        for m_name in methods_ordered:
            sub9 = [r for r in rows_9 if r["scenario"] == sc and r["method"] == m_name]
            if not sub9:
                continue
            cat = sub9[0]["category"]
            by_snr = {r["snr_db"]: r for r in sub9}
            valid_nmse = [r["nmse_pbch_db"] for r in sub9 if r["nmse_pbch_db"] is not None]
            mean_9 = round(sum(valid_nmse) / len(valid_nmse), 4) if valid_nmse else None

            sub_low = sorted((r for r in low_rows if r["scenario"] == sc and r["method"] == m_name), key=lambda x: x["snr_db"])
            passing = [r["snr_db"] for r in sub_low if r["bler"] is not None and r["bler"] <= 0.01]
            min_snr_1pct = passing[0] if passing else None

            ood_20 = [r for r in ood_rows if r["scenario"] == sc and r["method"] == m_name and r["snr_db"] == 20.0]
            ood_0 = [r for r in ood_rows if r["scenario"] == sc and r["method"] == m_name and r["snr_db"] == 0.0]
            r20 = by_snr.get(20.0, {})
            comp = complexity_map.get(m_name, {})

            summary_rows.append(
                {
                    "scenario": sc,
                    "method": m_name,
                    "category": cat,
                    "mean_9snr_nmse_db": mean_9,
                    "nmse_m8_db": by_snr.get(-8.0, {}).get("nmse_pbch_db"),
                    "nmse_m6_db": by_snr.get(-6.0, {}).get("nmse_pbch_db"),
                    "nmse_0_db": by_snr.get(0.0, {}).get("nmse_pbch_db"),
                    "nmse_20_db": r20.get("nmse_pbch_db"),
                    "bler_m8_pct": None if by_snr.get(-8.0, {}).get("bler") is None else round(by_snr[-8.0]["bler"] * 100.0, 2),
                    "bler_m6_pct": None if by_snr.get(-6.0, {}).get("bler") is None else round(by_snr[-6.0]["bler"] * 100.0, 2),
                    "min_snr_bler_1pct_db": min_snr_1pct,
                    "ood_0db_drop_db": ood_0[0]["degradation_db"] if ood_0 else None,
                    "ood_20db_drop_db": ood_20[0]["degradation_db"] if ood_20 else None,
                    "rb_edge_20db_db": r20.get("nmse_rb_edge_db"),
                    "rb_int_20db_db": r20.get("nmse_rb_interior_db"),
                    "rb_gap_20db_db": r20.get("rb_edge_gap_db"),
                    "sss_hole_20db_db": r20.get("nmse_sss_hole_db"),
                    "flops_m": comp.get("flops_m"),
                    "params": comp.get("params"),
                    "train_encoder_params": comp.get("train_encoder_params"),
                    "fp32_mem_mb": comp.get("fp32_mem_mb"),
                    "cpu_1t_median_us": comp.get("cpu_median_us"),
                    "slot_budget_pct": comp.get("slot_budget_pct"),
                }
            )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    _save_csv(rows_9, REPORTS_DIR / "fair_model_benchmark_9snr.csv")
    _save_csv(low_rows, REPORTS_DIR / "fair_model_benchmark_low_snr.csv")
    _save_csv(summary_rows, REPORTS_DIR / "fair_model_benchmark_summary.csv")

    with open(REPORTS_DIR / "fair_model_benchmark_9snr.json", "w", encoding="utf-8") as f:
        json.dump({"rows": rows_9, "ood": ood_rows, "complexity": complexity_map}, f, indent=2)
    with open(REPORTS_DIR / "fair_model_benchmark_low_snr.json", "w", encoding="utf-8") as f:
        json.dump({"rows": low_rows}, f, indent=2)
    with open(REPORTS_DIR / "fair_model_benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump({"rows": summary_rows}, f, indent=2)

    print("\n==================== FAIR BENCHMARK SUMMARY ====================", flush=True)
    for sc in SCENARIOS:
        print(f"\n[{sc}]", flush=True)
        print(f"{'Method':30s} | {'Cat':19s} | {'Mean9':>6s} | {'-8dB':>6s} | {'20dB':>6s} | {'min1%':>5s} | {'OOD20':>6s} | {'FLOPs':>9s} | {'CPU-1T':>8s}", flush=True)
        print("-" * 118, flush=True)
        for r in summary_rows:
            if r["scenario"] != sc:
                continue
            fl = f"{r['flops_m']:.3f}M" if r["flops_m"] is not None else "-"
            cp = f"{r['cpu_1t_median_us']:.0f}us" if r["cpu_1t_median_us"] is not None else "-"
            ms = f"{r['min_snr_bler_1pct_db']:.0f}dB" if r["min_snr_bler_1pct_db"] is not None else ">2dB"
            o2 = f"{r['ood_20db_drop_db']:+5.2f}" if r["ood_20db_drop_db"] is not None else "-"
            m9 = f"{r['mean_9snr_nmse_db']:6.2f}" if r["mean_9snr_nmse_db"] is not None else "   -"
            m8 = f"{r['nmse_m8_db']:6.2f}" if r["nmse_m8_db"] is not None else "   -"
            m20 = f"{r['nmse_20_db']:6.2f}" if r["nmse_20_db"] is not None else "   -"
            print(f"{r['method']:30s} | {r['category']:19s} | {m9} | {m8} | {m20} | {ms:>5s} | {o2:>6s} | {fl:>9s} | {cp:>8s}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["all", "train", "eval"], default="all")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.perf_counter()
    seed = int(args.seed)
    seed_everything(seed)
    dev_str = configure_sionna_device("cuda:0")
    device = torch.device(dev_str)
    print(f"[Init] Device={device} | Seed={seed} | Phase={args.phase}", flush=True)

    selected = ALL_MODEL_NAMES if not args.models else list(args.models)
    for n in selected:
        if n not in ALL_MODEL_NAMES:
            raise ValueError(f"Unknown model {n!r}. Valid: {ALL_MODEL_NAMES}")

    data_root = _REPO_ROOT / "data" / "processed"
    splits: dict[str, Any] = {}
    for sc in SCENARIOS:
        ds = torch.load(data_root / f"{sc}_20000t_seed{seed}.pt", map_location="cpu", weights_only=False)
        sp = split_by_trajectory(ds, 12000, 4000, 4000)
        verify_zero_leakage(sp)
        splits[sc] = sp

    if args.phase in ("all", "train"):
        h_tr_all = torch.cat([vec_grid(splits[sc].train["H"].to(device=device, dtype=torch.complex64)) for sc in SCENARIOS], dim=0)
        pci_tr_all = torch.cat([splits[sc].train["pci"].to(device) for sc in SCENARIOS], dim=0)

        extractor = MultiPCIPilotExtractor(device=device)
        ls2d = build_ls2d_preinterpolator(grid_mode="pbch_symbols", boundary_mode="hold", device=device)
        inp_builder = SSBInputBuilder(device=device)

        val_sets: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for sc in SCENARIOS:
            sp = splits[sc]
            pv = sp.val["pci"].to(device)
            for snr_db in VAL_SNRS:
                snr_tag = int(round(snr_db * 100))
                rp_v, h_v, _ = generate_noisy_pilots_multi_pci(
                    sp.val["H"], pv, snr_db, seed=seed + 100000 + snr_tag, device=device
                )
                val_sets.append((rp_v, h_v, pv))

        for name in selected:
            ckpt_path = CKPT_DIR / MODEL_FILES[name]
            if args.skip_existing and ckpt_path.exists():
                print(f"[Skip] {name} already exists at {ckpt_path}", flush=True)
                continue
            if name == "AMMSE-Transformer-PerSNR":
                train_ammse_persnr(h_tr_all, pci_tr_all, splits, extractor, device, seed=seed)
            else:
                train_unified_model(name, h_tr_all, pci_tr_all, val_sets, extractor, ls2d, inp_builder, device, seed=seed)

        del h_tr_all, pci_tr_all, val_sets
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.phase in ("all", "eval"):
        run_evaluation(selected, splits, device, seed=seed)

    print(f"\n[Done] Total elapsed: {(time.perf_counter() - t_start)/60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
