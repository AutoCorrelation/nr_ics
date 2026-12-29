"""Pluggable Low-SNR (primary -6..-2 dB MIB waterfall) simulation & real-time profiling engine.

v1 Scope:
  - Single-burst (20 ms, 1x SSB) Polar SCL-8 CRC/BLER + PBCH-432 NMSE + QPSK EVM
  - Fair end-to-end FLOPs / FP32 memory / single-thread CPU latency (µs vs 500 µs slot budget)
  - Shared read-only asset fallback for git worktrees (data/processed/, saved models/)

v2 Extension Hooks (explicitly guarded in v1):
  - ``num_bursts_combine`` (default 1; 4 for 80 ms TTI soft combining)
  - ``ce_error_var_mode`` (default "nominal"; "re_calibrated" for sigma2 + sigma2_ce[k,l])
"""

from __future__ import annotations

import math
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal, Sequence

import torch

from src.baselines.estimators import (
    Empirical2DLMMSELowerBound,
    LS2DLinearEstimator,
    MultiShiftEstimatorWrapper,
    OAIFilt8FIREstimator,
    OracleLMMSEEstimator,
    PluginLMMSE1DEstimator,
)
from src.eval.complexity import (
    benchmark_cpu_latency_us,
    compute_1d_lmmse_complexity,
    compute_full_filter_complexity,
    compute_ls_complexity,
)
from src.eval.runner import (
    evaluate_predictions_multi_pci,
    generate_noisy_pilots_multi_pci,
)
from src.models.delay_ce import DelayDomainCEModel, estimate_delay_model_flops
from src.models.lightweight_ce import (
    Complex12x3LiteGated,
    estimate_lightweight_model_flops,
)
from src.models.mixers import PerSamplePatchMixerNet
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

EstimatorCategory = Literal["classical", "neural_saved", "neural_low_snr", "reference"]

_DEFAULT_MAIN_REPO = Path(r"C:\workspace\nr_ics")


def get_worktree_root() -> Path:
    """Return the root directory of the current checkout/worktree."""
    return Path(__file__).resolve().parents[2]


def _get_main_repo_root(repo_root: Path) -> Path:
    """Resolve the parent main git repo root for read-only shared caches."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        common_dir = Path(out)
        if not common_dir.is_absolute():
            common_dir = (repo_root / common_dir).resolve()
        if common_dir.name == ".git":
            return common_dir.parent
    except Exception:
        pass
    return _DEFAULT_MAIN_REPO


def resolve_asset_path(rel_path: str | Path, repo_root: Path | None = None) -> Path:
    """Resolve an asset inside the current worktree, falling back read-only to the main repo."""
    p = Path(rel_path)
    if p.is_absolute():
        if p.exists():
            return p
        raise FileNotFoundError(f"Asset not found at absolute path: {p}")

    local_root = get_worktree_root() if repo_root is None else Path(repo_root)
    local_candidate = local_root / p
    if local_candidate.exists():
        return local_candidate

    main_root = _get_main_repo_root(local_root)
    main_candidate = main_root / p
    if main_candidate.exists():
        return main_candidate

    raise FileNotFoundError(
        f"Asset {str(rel_path)!r} not found. Checked:\n"
        f"  1) {local_candidate}\n"
        f"  2) {main_candidate}"
    )


def _measure_patchmixer_flops(arch: str, cfg: dict[str, Any]) -> int:
    """Measure exact per-SSB FLOPs for PerSamplePatchMixerNet via FlopCounterMode."""
    from torch.utils.flop_counter import FlopCounterMode

    model = PerSamplePatchMixerNet(**cfg).to("cpu").eval()
    in_ch = int(cfg.get("in_ch", 2))
    n_sc = int(cfg.get("n_sc", 240))
    n_sym = int(cfg.get("n_sym", 3))
    x = torch.zeros((1, in_ch, n_sc, n_sym), dtype=torch.float32)
    base = torch.zeros((1, n_sc, n_sym), dtype=torch.complex64)
    rp = torch.ones((1, 144), dtype=torch.complex64)
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            _ = model(x, base, r_p=rp)
    total = int(fc.get_total_flops())
    # Account for lightweight FFT/phase-rotator ops not tracked by FlopCounterMode
    if arch == "phase_equiv_hybrid":
        total += 18_000
    return total


def _sparse_real_filter_flops_and_nnz(W_complex: torch.Tensor, num_pilots: int = 144) -> tuple[int, int]:
    """Compute exact real FLOPs for QPSK de-rotation + sparse real filter matmul."""
    w_real = W_complex.real
    nnz = int((w_real.abs() > 1e-12).sum().item())
    active_rows = int((w_real.abs().sum(dim=1) > 1e-12).sum().item())
    # 1 real*complex mult (2 FLOPs) + 1 complex add (2 FLOPs) per nonzero tap; -2 per active row
    matmul_flops = max(0, 4 * nnz - 2 * active_rows)
    derot_flops = 6 * num_pilots
    return int(derot_flops + matmul_flops), int(nnz)


class BaseChannelEstimator(ABC):
    """Unified estimator interface for low-SNR channel estimation simulation."""

    name: str
    category: EstimatorCategory

    @abstractmethod
    def estimate(
        self,
        r_p: torch.Tensor,
        pci: torch.Tensor,
        sigma2: float,
        h_true_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Estimate vectorized channel grid (B, NM) complex64 from de-rotated pilots r_p (B, L)."""

    @abstractmethod
    def profile_complexity(
        self,
        sample_rp_cpu: torch.Tensor,
        sample_pci_cpu: torch.Tensor,
        sigma2: float,
        warmup: int = 20,
        iters: int = 100,
        slot_duration_us: float = 500.0,
        skip_cpu_bench: bool = False,
    ) -> dict[str, Any]:
        """Return FLOPs, parameter count, FP32 memory (MiB), and single-thread CPU latency (µs)."""


class ClassicalFixedFilterEstimator(BaseChannelEstimator):
    """Wraps any classical estimator with precomputed per-shift fixed filter W_v (CPU & GPU)."""

    def __init__(
        self,
        name: str,
        filters_by_v: dict[int, torch.Tensor],
        flops: int,
        real_params_total: int,
        real_params_per_shift: int,
        notes: str = "",
        device: str | torch.device = "cuda:0",
    ) -> None:
        self.name = name
        self.category: EstimatorCategory = "classical"
        self.flops = int(flops)
        self.real_params_total = int(real_params_total)
        self.real_params_per_shift = int(real_params_per_shift)
        self.notes = notes
        self.device = torch.device(device)
        self._w_cpu = {v: w.detach().to(device="cpu", dtype=torch.complex64).contiguous() for v, w in filters_by_v.items()}
        self._w_gpu = {v: w.to(self.device) for v, w in self._w_cpu.items()}

    def _apply(self, r_p: torch.Tensor, pci: torch.Tensor, bank: dict[int, torch.Tensor]) -> torch.Tensor:
        r_c = r_p.to(torch.complex64)
        pci_v = (pci.to(device=r_c.device, dtype=torch.long).reshape(-1)) % 4
        B = int(r_c.shape[0])
        nm = int(next(iter(bank.values())).shape[0])
        out = torch.empty((B, nm), dtype=torch.complex64, device=r_c.device)
        for v in range(4):
            mask = pci_v == v
            if bool(torch.any(mask)):
                out[mask] = r_c[mask] @ bank[v].T
        return out

    @torch.no_grad()
    def estimate(
        self,
        r_p: torch.Tensor,
        pci: torch.Tensor,
        sigma2: float,
        h_true_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bank = self._w_gpu if r_p.device.type == "cuda" else self._w_cpu
        return self._apply(r_p, pci, bank)

    @torch.no_grad()
    def profile_complexity(
        self,
        sample_rp_cpu: torch.Tensor,
        sample_pci_cpu: torch.Tensor,
        sigma2: float,
        warmup: int = 20,
        iters: int = 100,
        slot_duration_us: float = 500.0,
        skip_cpu_bench: bool = False,
    ) -> dict[str, Any]:
        mem_mb = (self.real_params_total * 4) / (1024 ** 2)
        mem_per_v_mb = (self.real_params_per_shift * 4) / (1024 ** 2)
        if skip_cpu_bench:
            lat = {"mean_us": None, "median_us": None, "p95_us": None, "slot_budget_pct": None}
        else:
            v0 = int(sample_pci_cpu.reshape(-1)[0].item()) % 4
            W0 = self._w_cpu[v0].T.contiguous()
            rp0 = sample_rp_cpu.to(torch.complex64).contiguous()
            lat = benchmark_cpu_latency_us(
                lambda: rp0 @ W0,
                warmup=warmup,
                iters=iters,
                num_threads=1,
                slot_duration_us=slot_duration_us,
            )
        return {
            "method": self.name,
            "category": self.category,
            "flops_per_ssb": self.flops,
            "flops_m": round(self.flops / 1e6, 4),
            "params": self.real_params_total,
            "memory_mb": round(mem_mb, 4),
            "memory_per_v_mb": round(mem_per_v_mb, 4),
            "cpu_mean_us": None if lat["mean_us"] is None else round(lat["mean_us"], 2),
            "cpu_median_us": None if lat["median_us"] is None else round(lat["median_us"], 2),
            "cpu_p95_us": None if lat["p95_us"] is None else round(lat["p95_us"], 2),
            "slot_budget_pct": None if lat["slot_budget_pct"] is None else round(lat["slot_budget_pct"], 2),
            "notes": self.notes,
        }


class PerFrameOracleRefEstimator(BaseChannelEstimator):
    """Theoretical Per-Frame Rank-1 Oracle LMMSE lower bound (IEEE TWC 2026 Eq. 44; NOT practical)."""

    def __init__(self, grid_mode: str = "pbch_symbols") -> None:
        self.name = "Oracle LMMSE (Per-Frame Rank-1) [Lower Bound]"
        self.category: EstimatorCategory = "reference"
        self.grid_mode = grid_mode

    @torch.no_grad()
    def estimate(
        self,
        r_p: torch.Tensor,
        pci: torch.Tensor,
        sigma2: float,
        h_true_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if h_true_vec is None:
            raise ValueError("h_true_vec is required for PerFrameOracleRefEstimator.")
        return OracleLMMSEEstimator.estimate_per_frame_oracle_multi_pci(
            h_true_vec,
            r_p,
            pci=pci,
            sigma2=sigma2,
            grid_mode=self.grid_mode,
        )

    def profile_complexity(
        self,
        sample_rp_cpu: torch.Tensor,
        sample_pci_cpu: torch.Tensor,
        sigma2: float,
        warmup: int = 20,
        iters: int = 100,
        slot_duration_us: float = 500.0,
        skip_cpu_bench: bool = False,
    ) -> dict[str, Any]:
        return {
            "method": self.name,
            "category": self.category,
            "flops_per_ssb": None,
            "flops_m": None,
            "params": None,
            "memory_mb": None,
            "memory_per_v_mb": None,
            "cpu_mean_us": None,
            "cpu_median_us": None,
            "cpu_p95_us": None,
            "slot_budget_pct": None,
            "notes": "Theoretical lower bound using true h(t) per frame (Eq. 44-45)",
        }


class PerfectCSIRefEstimator(BaseChannelEstimator):
    """Ideal Perfect CSI upper/lower-bound reference (NOT practical)."""

    def __init__(self) -> None:
        self.name = "Perfect CSI [Ref]"
        self.category: EstimatorCategory = "reference"

    @torch.no_grad()
    def estimate(
        self,
        r_p: torch.Tensor,
        pci: torch.Tensor,
        sigma2: float,
        h_true_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if h_true_vec is None:
            raise ValueError("h_true_vec is required for PerfectCSIRefEstimator.")
        return h_true_vec.to(torch.complex64)

    def profile_complexity(
        self,
        sample_rp_cpu: torch.Tensor,
        sample_pci_cpu: torch.Tensor,
        sigma2: float,
        warmup: int = 20,
        iters: int = 100,
        slot_duration_us: float = 500.0,
        skip_cpu_bench: bool = False,
    ) -> dict[str, Any]:
        return {
            "method": self.name,
            "category": self.category,
            "flops_per_ssb": None,
            "flops_m": None,
            "params": None,
            "memory_mb": None,
            "memory_per_v_mb": None,
            "cpu_mean_us": None,
            "cpu_median_us": None,
            "cpu_p95_us": None,
            "slot_budget_pct": None,
            "notes": "Ideal channel knowledge reference",
        }


class CheckpointMixerEstimator(BaseChannelEstimator):
    """Wraps a saved Complex12x3LiteGated or PerSamplePatchMixerNet checkpoint + LS-2D front-end."""

    def __init__(
        self,
        name: str,
        checkpoint_path: Path,
        category: EstimatorCategory = "neural_saved",
        grid_mode: str = "pbch_symbols",
        device: str | torch.device = "cuda:0",
        batch_size: int = 512,
    ) -> None:
        self.name = name
        self.category = category
        self.checkpoint_path = Path(checkpoint_path)
        self.grid_mode = grid_mode
        self.device = torch.device(device)
        self.batch_size = int(batch_size)

        ck = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.arch = str(ck["arch"])
        self.model_cfg = dict(ck["config"])

        if self.arch == "complex_12x3_lite_gated":
            ctor_cfg = {k: v for k, v in self.model_cfg.items() if k != "arch"}
            model_cpu: torch.nn.Module = Complex12x3LiteGated(**ctor_cfg)
            nn_flops = estimate_lightweight_model_flops(model_cpu)
        else:
            model_cpu = PerSamplePatchMixerNet(**self.model_cfg)
            nn_flops = _measure_patchmixer_flops(self.arch, self.model_cfg)

        model_cpu.load_state_dict(ck["state_dict"])
        model_cpu.eval()
        self.model_cpu = model_cpu
        self.model_gpu = self._build_model_copy(self.device)
        self.model_gpu.load_state_dict(ck["state_dict"])
        self.model_gpu.eval()

        self.n_params = int(sum(p.numel() for p in self.model_cpu.parameters()))
        self.n_sc = int(self.model_cfg.get("n_sc", 240))
        self.n_sym = int(self.model_cfg.get("n_sym", 3))

        ls_meta = compute_ls_complexity(self.n_sc, (60, 24, 60), 144)
        self.ls2d_flops = int(ls_meta["flops"])
        self.nn_flops = int(nn_flops)
        self.total_flops = self.ls2d_flops + self.nn_flops

        self.ls2d_gpu = MultiShiftEstimatorWrapper(
            lambda spec: LS2DLinearEstimator(spec, boundary_mode="hold", use_q14=False),
            grid_mode=grid_mode,
            device=str(self.device),
            needs_sigma2=False,
        )
        self.ls2d_cpu = MultiShiftEstimatorWrapper(
            lambda spec: LS2DLinearEstimator(spec, boundary_mode="hold", use_q14=False),
            grid_mode=grid_mode,
            device="cpu",
            needs_sigma2=False,
        )

    def _build_model_copy(self, dev: torch.device) -> torch.nn.Module:
        if self.arch == "complex_12x3_lite_gated":
            ctor_cfg = {k: v for k, v in self.model_cfg.items() if k != "arch"}
            return Complex12x3LiteGated(**ctor_cfg).to(dev)
        return PerSamplePatchMixerNet(**self.model_cfg).to(dev)

    def _forward_model(
        self,
        model: torch.nn.Module,
        base_grid: torch.Tensor,
        r_p: torch.Tensor,
    ) -> torch.Tensor:
        if self.arch == "complex_12x3_lite_gated":
            return model(base_grid, r_p)
        x_in = torch.stack([base_grid.real.float(), base_grid.imag.float()], dim=1)
        return model(x_in, base_grid, r_p=r_p)

    @torch.no_grad()
    def estimate(
        self,
        r_p: torch.Tensor,
        pci: torch.Tensor,
        sigma2: float,
        h_true_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        use_gpu = r_p.device.type == "cuda"
        model = self.model_gpu if use_gpu else self.model_cpu
        ls2d = self.ls2d_gpu if use_gpu else self.ls2d_cpu

        hi = ls2d.estimate(r_p, pci)
        base_grid = unvec_grid(hi.to(torch.complex64), self.n_sc, self.n_sym)
        n_total = int(r_p.shape[0])
        if n_total <= self.batch_size:
            return self._forward_model(model, base_grid, r_p)
        chunks = []
        for s in range(0, n_total, self.batch_size):
            e = min(s + self.batch_size, n_total)
            chunks.append(self._forward_model(model, base_grid[s:e], r_p[s:e]))
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def profile_complexity(
        self,
        sample_rp_cpu: torch.Tensor,
        sample_pci_cpu: torch.Tensor,
        sigma2: float,
        warmup: int = 20,
        iters: int = 100,
        slot_duration_us: float = 500.0,
        skip_cpu_bench: bool = False,
    ) -> dict[str, Any]:
        mem_mb = (self.n_params * 4) / (1024 ** 2)
        if skip_cpu_bench:
            lat = {"mean_us": None, "median_us": None, "p95_us": None, "slot_budget_pct": None}
        else:
            rp0 = sample_rp_cpu.to(torch.complex64).contiguous()
            pci0 = sample_pci_cpu.to(torch.long).contiguous()

            def _run_once() -> torch.Tensor:
                hi = self.ls2d_cpu.estimate(rp0, pci0)
                base = unvec_grid(hi, self.n_sc, self.n_sym)
                return self._forward_model(self.model_cpu, base, rp0)

            lat = benchmark_cpu_latency_us(
                _run_once,
                warmup=warmup,
                iters=iters,
                num_threads=1,
                slot_duration_us=slot_duration_us,
            )
        return {
            "method": self.name,
            "category": self.category,
            "flops_per_ssb": self.total_flops,
            "flops_m": round(self.total_flops / 1e6, 4),
            "params": self.n_params,
            "memory_mb": round(mem_mb, 4),
            "memory_per_v_mb": round(mem_mb, 4),
            "cpu_mean_us": None if lat["mean_us"] is None else round(lat["mean_us"], 2),
            "cpu_median_us": None if lat["median_us"] is None else round(lat["median_us"], 2),
            "cpu_p95_us": None if lat["p95_us"] is None else round(lat["p95_us"], 2),
            "slot_budget_pct": None if lat["slot_budget_pct"] is None else round(lat["slot_budget_pct"], 2),
            "notes": f"Includes LS-2D front-end ({self.ls2d_flops} FLOPs) + NN ({self.nn_flops} FLOPs)",
        }


def build_classical_estimators(
    H_train: torch.Tensor,
    grid_mode: str = "pbch_symbols",
    sigma2_profile: float = 10.0 ** (4.0 / 10.0),
    device: str | torch.device = "cuda:0",
) -> tuple[list[ClassicalFixedFilterEstimator], PluginLMMSE1DEstimator, Empirical2DLMMSELowerBound]:
    """Fit and return v1 classical fixed-filter estimators plus SNR-adaptive LMMSE builders."""
    dev = torch.device(device)
    H_tr_dev = H_train.to(device=dev, dtype=torch.complex64)
    h_tr_vec = vec_grid(H_tr_dev)

    # 1. OAI filt8 Q14
    oai_bank = {v: OAIFilt8FIREstimator(SSBGridSpec(pci=v, grid_mode=grid_mode, device="cpu"), use_q14=True).get_filter() for v in range(4)}
    oai_flops, oai_nnz = _sparse_real_filter_flops_and_nnz(oai_bank[0], num_pilots=144)
    est_oai = ClassicalFixedFilterEstimator(
        name="LS + FIR (OAI filt8)",
        filters_by_v=oai_bank,
        flops=oai_flops,
        real_params_total=oai_nnz * 4,
        real_params_per_shift=oai_nnz,
        notes=f"Sparse Q14 real taps (nnz={oai_nnz}/v) + QPSK derot",
        device=dev,
    )

    # 2. LS + 2D Linear
    ls2d_bank = {v: LS2DLinearEstimator(SSBGridSpec(pci=v, grid_mode=grid_mode, device="cpu"), boundary_mode="hold", use_q14=False).get_filter() for v in range(4)}
    ls2d_meta = compute_ls_complexity(240, (60, 24, 60), 144)
    _, ls2d_nnz = _sparse_real_filter_flops_and_nnz(ls2d_bank[0], num_pilots=144)
    est_ls2d = ClassicalFixedFilterEstimator(
        name="LS + 2D Linear",
        filters_by_v=ls2d_bank,
        flops=int(ls2d_meta["flops"]),
        real_params_total=ls2d_nnz * 4,
        real_params_per_shift=ls2d_nnz,
        notes="1D comb-4 linear + SSS-hole sym1/3 average",
        device=dev,
    )

    # 3. 1D-LMMSE (SNR-adaptive filter bank rebuilt per SNR inside benchmark)
    lmmse1d_models = {v: PluginLMMSE1DEstimator().fit(H_tr_dev, SSBGridSpec(pci=v, grid_mode=grid_mode, device=str(dev))) for v in range(4)}
    lmmse1d_bank = {v: lmmse1d_models[v].get_filter(sigma2_profile) for v in range(4)}
    l1d_meta = compute_1d_lmmse_complexity(240, (60, 24, 60))
    est_1d = ClassicalFixedFilterEstimator(
        name="1D-LMMSE",
        filters_by_v=lmmse1d_bank,
        flops=int(l1d_meta["flops"]),
        real_params_total=int(l1d_meta["real_params"]) * 4,
        real_params_per_shift=int(l1d_meta["real_params"]),
        notes="Per-symbol dense complex filter (4 PCI shifts stored)",
        device=dev,
    )

    # 4. Sample 2D-LMMSE (on r_p) (SNR-adaptive filter bank rebuilt per SNR inside benchmark)
    lmmse2d_model = Empirical2DLMMSELowerBound(grid_mode=grid_mode).fit(h_tr_vec)
    lmmse2d_bank = {v: lmmse2d_model.get_filter_for_shift(v, sigma2_profile) for v in range(4)}
    l2d_meta = compute_full_filter_complexity(720, 144)
    est_2d = ClassicalFixedFilterEstimator(
        name="Sample 2D-LMMSE (on r_p)",
        filters_by_v=lmmse2d_bank,
        flops=int(l2d_meta["flops"]),
        real_params_total=int(l2d_meta["real_params"]) * 4,
        real_params_per_shift=int(l2d_meta["real_params"]),
        notes="Train-fitted 720x144 complex filter (4 PCI shifts stored)",
        device=dev,
    )

    # Store SNR-update hooks for dynamic LMMSE evaluation across SNR points
    est_1d._snr_builder = lmmse1d_models  # type: ignore[attr-defined]
    est_2d._snr_builder = lmmse2d_model  # type: ignore[attr-defined]
    return [est_oai, est_ls2d, est_1d, est_2d], lmmse1d_models[0], lmmse2d_model


def _update_lmmse_bank_for_sigma2(est: BaseChannelEstimator, sigma2: float) -> None:
    builder = getattr(est, "_snr_builder", None)
    if builder is None or not isinstance(est, ClassicalFixedFilterEstimator):
        return
    if isinstance(builder, dict):
        bank = {v: builder[v].get_filter(sigma2).to(device=est.device, dtype=torch.complex64) for v in range(4)}
    else:
        bank = {v: builder.get_filter_for_shift(v, sigma2).to(device=est.device, dtype=torch.complex64) for v in range(4)}
    est._w_gpu = bank
    est._w_cpu = {v: w.cpu() for v, w in bank.items()}


def compute_primary_window_summary(
    rows: list[dict[str, Any]],
    primary_snr_range: tuple[float, float] = (-6.0, -2.0),
    bler_target: float = 0.01,
) -> list[dict[str, Any]]:
    """Summarize performance over the primary MIB CRC waterfall window (-6..-2 dB)."""
    lo, hi = float(primary_snr_range[0]), float(primary_snr_range[1])
    methods: list[str] = []
    for r in rows:
        if r["method"] not in methods:
            methods.append(r["method"])

    summaries: list[dict[str, Any]] = []
    for m in methods:
        m_rows = sorted((r for r in rows if r["method"] == m), key=lambda x: x["snr_db"])
        win = [r for r in m_rows if lo - 1e-6 <= r["snr_db"] <= hi + 1e-6]
        finite_nmse = [r["nmse_pbch_db"] for r in win if r["nmse_pbch_db"] is not None and math.isfinite(r["nmse_pbch_db"])]
        mean_nmse = None if not finite_nmse else round(sum(finite_nmse) / len(finite_nmse), 4)

        def _crc_at(target_snr: float) -> float | None:
            for r in m_rows:
                if abs(r["snr_db"] - target_snr) < 1e-6:
                    return round(r["crc_pass_rate"] * 100.0, 2)
            return None

        passing = [r["snr_db"] for r in m_rows if r["bler"] <= bler_target]
        summaries.append(
            {
                "method": m,
                "category": m_rows[0]["category"],
                "mean_nmse_pbch_db_window": mean_nmse,
                "crc_pass_pct_at_neg6": _crc_at(-6.0),
                "crc_pass_pct_at_neg4": _crc_at(-4.0),
                "crc_pass_pct_at_neg2": _crc_at(-2.0),
                "min_snr_db_bler_le_1pct": None if not passing else passing[0],
            }
        )
    return summaries


def run_low_snr_benchmark(
    estimators: Sequence[BaseChannelEstimator],
    H_test: torch.Tensor,
    pci_test: torch.Tensor,
    snr_list: Sequence[float],
    *,
    l_max: int = 8,
    list_size: int = 8,
    decode_batch_size: int = 512,
    num_bursts_combine: int = 1,
    ce_error_var_mode: str = "nominal",
    primary_snr_range: tuple[float, float] = (-6.0, -2.0),
    bler_target: float = 0.01,
    grid_mode: str = "pbch_symbols",
    device: str | torch.device = "cuda:0",
    seed: int = 42,
    scenario_name: str = "",
) -> dict[str, Any]:
    """Run v1 single-burst low-SNR PBCH NMSE/CRC/BLER benchmark across pluggable estimators."""
    if num_bursts_combine != 1:
        raise NotImplementedError(
            "80 ms multi-burst soft combining (num_bursts_combine > 1) is planned for v2."
        )
    if ce_error_var_mode != "nominal":
        raise NotImplementedError(
            "RE-level CE error variance LLR calibration is planned for v2."
        )

    dev = torch.device(device)
    H_test_dev = H_test.to(device=dev, dtype=torch.complex64)
    h_test_vec = vec_grid(H_test_dev)
    pci_test_dev = pci_test.to(device=dev, dtype=torch.long)
    n_test = int(H_test_dev.shape[0])

    # Deterministic TX MIB bits and PBCH QPSK symbols (matches step1_runner convention)
    tx_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 77777)
    mib_bits = torch.randint(0, 2, (n_test, BCH_MIB_BITS), generator=tx_gen, dtype=torch.int64).to(dev)
    payload_bits = bch_payload_generate(mib_bits, sfn=0, n_hf=0, ssb_index=0, l_max=l_max)
    x_pbch = pbch_encode_multi_pci(
        payload_bits, pci=pci_test_dev, ssb_index=0, l_max=l_max, device=dev
    )
    h_true_d = extract_pbch_re_multi_pci(h_test_vec, pci=pci_test_dev, grid_mode=grid_mode)

    rows: list[dict[str, Any]] = []
    for snr_db in snr_list:
        snr_f = float(snr_db)
        snr_tag = int(round(snr_f * 100))

        r_p_test, _, sigma2 = generate_noisy_pilots_multi_pci(
            H_test_dev,
            pci=pci_test_dev,
            snr_db=snr_f,
            seed=int(seed) + 300000 + snr_tag,
            grid_mode=grid_mode,
            device=dev,
        )
        data_gen = torch.Generator(device=dev).manual_seed(int(seed) + 500000 + snr_tag)
        std = math.sqrt(sigma2 / 2.0)
        z_d = torch.complex(
            torch.randn((n_test, NUM_PBCH_DATA_RES), device=dev, dtype=torch.float32, generator=data_gen) * std,
            torch.randn((n_test, NUM_PBCH_DATA_RES), device=dev, dtype=torch.float32, generator=data_gen) * std,
        )
        y_d = h_true_d * x_pbch + z_d

        with torch.no_grad():
            for est in estimators:
                _update_lmmse_bank_for_sigma2(est, sigma2)
                h_pred = est.estimate(
                    r_p_test, pci=pci_test_dev, sigma2=sigma2, h_true_vec=h_test_vec
                )
                if est.name == "Perfect CSI [Ref]":
                    nmse_pbch_db: float | None = None
                    nmse_full_db: float | None = None
                else:
                    nmse_m = evaluate_predictions_multi_pci(
                        h_pred, h_test_vec, pci=pci_test_dev, grid_mode=grid_mode
                    )
                    nmse_pbch_db = round(float(nmse_m["nmse_pbch_db"]), 4)
                    nmse_full_db = round(float(nmse_m["nmse_full_db"]), 4)

                h_est_d = extract_pbch_re_multi_pci(h_pred, pci=pci_test_dev, grid_mode=grid_mode)
                eq_syms, no_eff = equalize_pbch_siso(y_d, h_est_d, sigma2=sigma2)
                dec = pbch_decode_multi_pci(
                    eq_syms,
                    no_eff,
                    pci=pci_test_dev,
                    ssb_index=0,
                    l_max=l_max,
                    list_size=list_size,
                    batch_size=decode_batch_size,
                )
                bler = float(dec["block_error"].float().mean().item())
                crc_pass_rate = float(dec["crc_ok"].float().mean().item())
                mib_exact = float((dec["mib"] == mib_bits).all(dim=-1).float().mean().item())
                evm_pct = float(dec["evm_percent"].mean().item())
                n_errors = int(dec["block_error"].sum().item())

                rows.append(
                    {
                        "scenario": scenario_name,
                        "snr_db": snr_f,
                        "method": est.name,
                        "category": est.category,
                        "nmse_pbch_db": nmse_pbch_db,
                        "nmse_full_db": nmse_full_db,
                        "crc_pass_rate": round(crc_pass_rate, 6),
                        "bler": round(bler, 6),
                        "mib_exact_match": round(mib_exact, 6),
                        "evm_pct": round(evm_pct, 4),
                        "n_errors": n_errors,
                        "n_trials": n_test,
                    }
                )

    summary = compute_primary_window_summary(
        rows, primary_snr_range=primary_snr_range, bler_target=bler_target
    )
    return {
        "scenario": scenario_name,
        "rows": rows,
        "primary_window_summary": summary,
    }


class DelayCECheckpointEstimator(BaseChannelEstimator):
    """Wraps a saved DelayDomainCEModel checkpoint (operates directly on raw de-rotated r_p)."""

    def __init__(
        self,
        name: str,
        checkpoint_path: Path,
        category: EstimatorCategory = "neural_low_snr",
        device: str | torch.device = "cuda:0",
        batch_size: int = 512,
    ) -> None:
        self.name = name
        self.category = category
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)
        self.batch_size = int(batch_size)

        ck = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.model_cfg = dict(ck["cfg"])
        model_cpu = DelayDomainCEModel(**self.model_cfg)
        model_cpu.load_state_dict(ck["state_dict"])
        model_cpu.eval()
        self.model_cpu = model_cpu

        model_gpu = DelayDomainCEModel(**self.model_cfg).to(self.device)
        model_gpu.load_state_dict(ck["state_dict"])
        model_gpu.eval()
        self.model_gpu = model_gpu

        flop_info = estimate_delay_model_flops(self.model_cpu)
        self.flop_info = flop_info
        self.total_flops = int(flop_info["total_flops"])
        self.n_params = int(flop_info["n_params"])

    @torch.no_grad()
    def estimate(
        self,
        r_p: torch.Tensor,
        pci: torch.Tensor,
        sigma2: float,
        h_true_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del sigma2, h_true_vec
        model = self.model_gpu if r_p.device.type == "cuda" else self.model_cpu
        n_total = int(r_p.shape[0])
        if n_total <= self.batch_size:
            return model(r_p, pci)
        chunks = [
            model(r_p[s : min(s + self.batch_size, n_total)], pci[s : min(s + self.batch_size, n_total)])
            for s in range(0, n_total, self.batch_size)
        ]
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def profile_complexity(
        self,
        sample_rp_cpu: torch.Tensor,
        sample_pci_cpu: torch.Tensor,
        sigma2: float,
        warmup: int = 20,
        iters: int = 100,
        slot_duration_us: float = 500.0,
        skip_cpu_bench: bool = False,
    ) -> dict[str, Any]:
        del sigma2
        mem_mb = (self.n_params * 4) / (1024 ** 2)
        if skip_cpu_bench:
            lat = {"mean_us": None, "median_us": None, "p95_us": None, "slot_budget_pct": None}
        else:
            rp0 = sample_rp_cpu.to(torch.complex64).contiguous()
            pci0 = sample_pci_cpu.to(torch.long).contiguous()
            lat = benchmark_cpu_latency_us(
                lambda: self.model_cpu(rp0, pci0),
                warmup=warmup,
                iters=iters,
                num_threads=1,
                slot_duration_us=slot_duration_us,
            )
        return {
            "method": self.name,
            "category": self.category,
            "flops_per_ssb": self.total_flops,
            "flops_m": round(self.total_flops / 1e6, 4),
            "params": self.n_params,
            "memory_mb": round(mem_mb, 4),
            "memory_per_v_mb": round(mem_mb, 4),
            "cpu_mean_us": None if lat["mean_us"] is None else round(lat["mean_us"], 2),
            "cpu_median_us": None if lat["median_us"] is None else round(lat["median_us"], 2),
            "cpu_p95_us": None if lat["p95_us"] is None else round(lat["p95_us"], 2),
            "slot_budget_pct": None if lat["slot_budget_pct"] is None else round(lat["slot_budget_pct"], 2),
            "notes": (
                f"Direct delay-subspace (fe={self.flop_info['frontend_flops']}, "
                f"bb={self.flop_info['backbone_flops']}, syn={self.flop_info['synthesis_flops']})"
            ),
        }


__all__ = [
    "BaseChannelEstimator",
    "CheckpointMixerEstimator",
    "ClassicalFixedFilterEstimator",
    "DelayCECheckpointEstimator",
    "PerFrameOracleRefEstimator",
    "PerfectCSIRefEstimator",
    "build_classical_estimators",
    "compute_primary_window_summary",
    "resolve_asset_path",
    "run_low_snr_benchmark",
]
