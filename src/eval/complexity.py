"""Inference FLOPs, parameter count, memory footprint, and CUDA latency counters.

Follows IEEE TWC 2026 Section VI-D conventions:
- 1 complex multiplication = 6 real FLOPs
- 1 complex addition = 2 real FLOPs
- float32 real parameter = 4 bytes
"""

from __future__ import annotations

import time
from typing import Callable, Sequence
import torch


def compute_full_filter_complexity(nm: int, num_pilots: int) -> dict[str, float | int]:
    """Complexity of a dense linear filter W in C^{NM x L}."""
    flops = 8 * nm * num_pilots - 2 * nm
    real_params = 2 * nm * num_pilots
    memory_mb = (real_params * 4) / (1024 ** 2)
    return {
        "flops": int(flops),
        "real_params": int(real_params),
        "memory_mb": float(memory_mb),
    }


def compute_ra_filter_complexity(nm: int, num_pilots: int, rank: int) -> dict[str, float | int]:
    """Complexity of rank-r factorized filter W_RA = A @ B^T (A: NM x r, B: L x r)."""
    flops = (8 * rank * num_pilots - 2 * rank) + (8 * nm * rank - 2 * nm)
    real_params = 2 * (nm + num_pilots) * rank
    memory_mb = (real_params * 4) / (1024 ** 2)
    return {
        "flops": int(flops),
        "real_params": int(real_params),
        "memory_mb": float(memory_mb),
    }


def compute_1d_lmmse_complexity(
    n_subcarriers: int,
    pilot_counts_per_symbol: Sequence[int],
) -> dict[str, float | int]:
    """Complexity of per-symbol 1D-LMMSE: sum_{m in DMRS syms} (8*N*L_m - 2*N)."""
    flops = 0
    real_params = 0
    for l_m in pilot_counts_per_symbol:
        if l_m > 0:
            flops += 8 * n_subcarriers * int(l_m) - 2 * n_subcarriers
            real_params += 2 * n_subcarriers * int(l_m)
    memory_mb = (real_params * 4) / (1024 ** 2)
    return {
        "flops": int(flops),
        "real_params": int(real_params),
        "memory_mb": float(memory_mb),
    }


def compute_ls_complexity(
    n_subcarriers: int = 240,
    pilot_counts_per_symbol: Sequence[int] = (60, 24, 60),
    num_pilots: int = 144,
) -> dict[str, float | int]:
    """Complexity of LS pilot de-rotation + sparse 2-tap linear frequency interpolation."""
    derot_flops = 6 * num_pilots  # 144 complex multiplications
    interp_re_count = sum(
        (n_subcarriers - int(l_m)) for l_m in pilot_counts_per_symbol if l_m > 0
    )
    # 2 real-weight * complex-pilot mults (4 real mults) + 1 complex add (2 real adds) = 6 FLOPs/RE
    interp_flops = 6 * interp_re_count
    flops = derot_flops + interp_flops
    real_params = 2 * num_pilots  # unit-modulus pilot sequence storage (complex64)
    memory_mb = (real_params * 4) / (1024 ** 2)
    return {
        "flops": int(flops),
        "real_params": int(real_params),
        "memory_mb": float(memory_mb),
    }


def benchmark_cuda_latency_ms(
    fn: Callable[[], object],
    warmup: int = 10,
    iters: int = 50,
) -> float:
    """Measure average execution latency in milliseconds with CUDA synchronization."""
    use_cuda = torch.cuda.is_available()
    for _ in range(warmup):
        fn()
    if use_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    if use_cuda:
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    return float(((t1 - t0) / max(iters, 1)) * 1000.0)


def benchmark_cpu_latency_us(
    fn: Callable[[], object],
    warmup: int = 20,
    iters: int = 100,
    num_threads: int = 1,
    slot_duration_us: float = 500.0,
) -> dict[str, float]:
    """Measure single-threaded CPU execution latency in microseconds vs slot budget."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(max(1, int(num_threads)))
    try:
        for _ in range(max(0, int(warmup))):
            fn()
        samples_us: list[float] = []
        n_iters = max(1, int(iters))
        for _ in range(n_iters):
            t0 = time.perf_counter()
            fn()
            t1 = time.perf_counter()
            samples_us.append((t1 - t0) * 1e6)
    finally:
        torch.set_num_threads(prev_threads)

    t_vals = torch.tensor(samples_us, dtype=torch.float64)
    mean_us = float(t_vals.mean().item())
    median_us = float(t_vals.median().item())
    p95_us = float(torch.quantile(t_vals, 0.95).item())
    slot_pct = (mean_us / max(float(slot_duration_us), 1e-9)) * 100.0
    return {
        "mean_us": mean_us,
        "median_us": median_us,
        "p95_us": p95_us,
        "slot_budget_pct": float(slot_pct),
    }
