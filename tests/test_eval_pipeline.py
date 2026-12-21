"""Tests for src.eval metrics, complexity counters, and GPU/CPU training & evaluation pipeline."""

from __future__ import annotations

import math
import torch

from src.eval.complexity import (
    benchmark_cuda_latency_ms,
    compute_1d_lmmse_complexity,
    compute_full_filter_complexity,
    compute_ls_complexity,
    compute_ra_filter_complexity,
)
from src.eval.metrics import compute_nmse, compute_nmse_db, evaluate_predictions
from src.eval.runner import EarlyStopping, evaluate_snr_sweep, train_ammse, train_ra_ammse
from src.standard.ssb import SSBGridSpec


def test_nmse_metrics_exact() -> None:
    h_true = torch.tensor([[1.0 + 0.0j, 0.0 + 1.0j, 1.0 + 1.0j, 2.0 + 0.0j]], dtype=torch.complex64)
    # ||h_true||^2 = 1 + 1 + 2 + 4 = 8
    h_pred = torch.tensor([[1.0 + 0.0j, 0.0 + 0.0j, 1.0 + 1.0j, 1.0 + 0.0j]], dtype=torch.complex64)
    # ||h_true - h_pred||^2 = 0 + 1 + 0 + 1 = 2 -> NMSE = 2/8 = 0.25
    nmse = compute_nmse(h_pred, h_true)
    assert math.isclose(nmse, 0.25, rel_tol=1e-6)
    assert math.isclose(compute_nmse_db(h_pred, h_true), 10.0 * math.log10(0.25), rel_tol=1e-6)

    pbch_idx = torch.tensor([0, 1], dtype=torch.long)
    res = evaluate_predictions(h_pred, h_true, pbch_idx)
    assert math.isclose(res["nmse_full"], 0.25, rel_tol=1e-6)
    # On indices [0, 1]: num = 1, den = 2 -> 0.5
    assert math.isclose(res["nmse_pbch"], 0.5, rel_tol=1e-6)


def test_complexity_counters_exact_and_monotonic() -> None:
    nm, l_pilots = 720, 144
    full = compute_full_filter_complexity(nm, l_pilots)
    assert full["flops"] == 8 * nm * l_pilots - 2 * nm
    assert full["real_params"] == 2 * nm * l_pilots
    assert math.isclose(full["memory_mb"], (2 * nm * l_pilots * 4) / (1024 ** 2), rel_tol=1e-9)

    ra72 = compute_ra_filter_complexity(nm, l_pilots, 72)
    ra36 = compute_ra_filter_complexity(nm, l_pilots, 36)
    ra14 = compute_ra_filter_complexity(nm, l_pilots, 14)
    assert ra14["flops"] < ra36["flops"] < ra72["flops"] < full["flops"]
    assert ra14["real_params"] < ra36["real_params"] < ra72["real_params"] < full["real_params"]

    c1d = compute_1d_lmmse_complexity(240, (60, 24, 60))
    assert c1d["flops"] == 8 * 240 * 144 - 6 * 240

    cls = compute_ls_complexity(240, (60, 24, 60), 144)
    assert cls["flops"] > 0 and cls["flops"] < c1d["flops"]

    lat = benchmark_cuda_latency_ms(lambda: torch.zeros(10), warmup=2, iters=5)
    assert lat >= 0.0


def test_early_stopping_restores_best() -> None:
    lin = torch.nn.Linear(4, 2)
    with torch.no_grad():
        lin.weight.fill_(1.0)
    stopper = EarlyStopping(patience=2)
    assert not stopper.step(0.5, lin, epoch=0)
    with torch.no_grad():
        lin.weight.fill_(9.0)
    assert not stopper.step(0.6, lin, epoch=1)
    assert stopper.step(0.7, lin, epoch=2)
    stopper.restore_best(lin)
    assert torch.allclose(lin.weight, torch.ones_like(lin.weight))


def test_mini_train_and_eval_pipeline() -> None:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    spec = SSBGridSpec(pci=0, grid_mode="pbch_symbols", device=dev)
    torch.manual_seed(42)
    H_train = (torch.randn(32, 240, 3) + 1j * torch.randn(32, 240, 3)).to(torch.complex64) / math.sqrt(2.0)
    H_val = (torch.randn(16, 240, 3) + 1j * torch.randn(16, 240, 3)).to(torch.complex64) / math.sqrt(2.0)
    H_test = (torch.randn(16, 240, 3) + 1j * torch.randn(16, 240, 3)).to(torch.complex64) / math.sqrt(2.0)

    cfg = {
        "seed": 42,
        "pci": 0,
        "grid_mode": "pbch_symbols",
        "model": {
            "num_heads_1": 60,
            "num_heads_2": 3,
            "d_ffn_mult": 2,
            "dropout": 0.0,
            "filter_mode": "global_token",
            "loss_type": "mse",
            "huber_delta": 1.0,
            "lr": 1e-3,
            "batch_size": 16,
            "epochs": 2,
            "patience": 5,
        },
    }

    res = train_ammse(cfg, H_train, H_val, spec, snr_db=15.0, device=dev, epochs_override=2)
    W_ammse = res["W_ammse"]
    assert W_ammse is not None
    assert W_ammse.shape == (720, 144)

    ra_res = train_ra_ammse(cfg, W_ammse, [36, 14], H_train, H_val, spec, snr_db=15.0, device=dev, epochs_override=2)
    assert ra_res["svd_err"] < 1e-4
    assert ra_res["A"].shape == (720, 14)
    assert ra_res["B"].shape == (144, 14)

    rows = evaluate_snr_sweep(
        H_train=H_train,
        H_test=H_test,
        spec=spec,
        snr_list=[15.0],
        ammse_filters={15.0: W_ammse},
        ra_factors={15.0: {14: (ra_res["A"], ra_res["B"])}},
        device=dev,
        seed=42,
    )
    methods = {r["method"] for r in rows}
    assert "A-MMSE" in methods
    assert "RA-A-MMSE (r=14)" in methods
    assert "Per-Frame Oracle LMMSE [Ref]" in methods
