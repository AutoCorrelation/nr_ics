"""Evaluation metrics, complexity accounting, and GPU training/eval runners."""

from src.eval.complexity import (
    benchmark_cuda_latency_ms,
    compute_1d_lmmse_complexity,
    compute_full_filter_complexity,
    compute_ls_complexity,
    compute_ra_filter_complexity,
)
from src.eval.metrics import compute_nmse, compute_nmse_db, evaluate_predictions
from src.eval.runner import (
    EarlyStopping,
    evaluate_predictions_multi_pci,
    evaluate_scenario_estimators,
    evaluate_snr_sweep,
    generate_noisy_pilots,
    generate_noisy_pilots_multi_pci,
    train_ammse,
    train_ra_ammse,
)

__all__ = [
    "compute_nmse",
    "compute_nmse_db",
    "evaluate_predictions",
    "evaluate_predictions_multi_pci",
    "compute_full_filter_complexity",
    "compute_ra_filter_complexity",
    "compute_1d_lmmse_complexity",
    "compute_ls_complexity",
    "benchmark_cuda_latency_ms",
    "EarlyStopping",
    "generate_noisy_pilots",
    "generate_noisy_pilots_multi_pci",
    "train_ammse",
    "train_ra_ammse",
    "evaluate_snr_sweep",
    "evaluate_scenario_estimators",
]
