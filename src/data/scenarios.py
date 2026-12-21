"""Reusable 3GPP TDL channel scenario presets, STO/CFO impairments, and stratified PCI sampling."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import sionna.phy
import torch
from sionna.phy.channel import cir_to_ofdm_channel, subcarrier_frequencies
from sionna.phy.channel.tr38901 import TDL


@dataclass(frozen=True)
class ChannelScenarioConfig:
    """Configuration for a multi-trajectory 3GPP TDL SSB channel scenario."""

    name: str
    tdl_model: str
    delay_spread_range_s: tuple[float, float]
    speed_range_kmh: tuple[float, float]
    carrier_frequency_hz: float = 3.5e9
    scs_hz: float = 30e3
    grid_mode: str = "pbch_symbols"
    sto_max_samples: float = 6.0
    sto_n_fft: int = 512
    cfo_max_deg_per_sym: float = 25.0
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


SCENARIO_PRESETS: dict[str, ChannelScenarioConfig] = {
    "tdl_b_urban": ChannelScenarioConfig(
        name="tdl_b_urban",
        tdl_model="B",
        delay_spread_range_s=(100e-9, 300e-9),
        speed_range_kmh=(5.0, 40.0),
        carrier_frequency_hz=3.5e9,
        scs_hz=30e3,
        grid_mode="pbch_symbols",
        sto_max_samples=6.0,
        sto_n_fft=512,
        cfo_max_deg_per_sym=25.0,
        description=(
            "Scenario 1: TDL-B NLOS urban commercial network "
            "(DS 100-300 ns, speed 5-40 km/h, STO +-6 samples @ N_fft=512, CFO +-25 deg/sym)."
        ),
    ),
    "tdl_d_highspeed": ChannelScenarioConfig(
        name="tdl_d_highspeed",
        tdl_model="D",
        delay_spread_range_s=(30e-9, 100e-9),
        speed_range_kmh=(120.0, 300.0),
        carrier_frequency_hz=3.5e9,
        scs_hz=30e3,
        grid_mode="pbch_symbols",
        sto_max_samples=6.0,
        sto_n_fft=512,
        cfo_max_deg_per_sym=25.0,
        description=(
            "Scenario 2: TDL-D LOS high-speed time-varying channel "
            "(DS 30-100 ns, speed 120-300 km/h, STO +-6 samples @ N_fft=512, CFO +-25 deg/sym)."
        ),
    ),
    "tdl_b_usrp_n78_step1": ChannelScenarioConfig(
        name="tdl_b_usrp_n78_step1",
        tdl_model="B",
        delay_spread_range_s=(100e-9, 300e-9),
        speed_range_kmh=(5.0, 40.0),
        carrier_frequency_hz=3.5e9,
        scs_hz=30e3,
        grid_mode="pbch_symbols",
        sto_max_samples=4.0,
        sto_n_fft=512,
        cfo_max_deg_per_sym=4.2,
        description=(
            "USRP n78 Step 1 (TDL-B): Residual STO +-4 samples (±260.42 ns @ N_fft=512, 15.36 MS/s), "
            "Residual CFO +-350 Hz (±4.2 deg/sym, TS 38.101-1/38.133)."
        ),
    ),
    "tdl_d_usrp_n78_step1": ChannelScenarioConfig(
        name="tdl_d_usrp_n78_step1",
        tdl_model="D",
        delay_spread_range_s=(30e-9, 100e-9),
        speed_range_kmh=(120.0, 300.0),
        carrier_frequency_hz=3.5e9,
        scs_hz=30e3,
        grid_mode="pbch_symbols",
        sto_max_samples=4.0,
        sto_n_fft=512,
        cfo_max_deg_per_sym=4.2,
        description=(
            "USRP n78 Step 1 (TDL-D): Residual STO +-4 samples (±260.42 ns @ N_fft=512, 15.36 MS/s), "
            "Residual CFO +-350 Hz (±4.2 deg/sym, TS 38.101-1/38.133)."
        ),
    ),
}


def list_scenarios() -> list[str]:
    """Return all registered scenario preset names."""
    return sorted(SCENARIO_PRESETS.keys())


def get_scenario_config(
    scenario: str | ChannelScenarioConfig,
    **overrides: Any,
) -> ChannelScenarioConfig:
    """Resolve a scenario preset by name (or pass through a config) with optional overrides."""
    if isinstance(scenario, ChannelScenarioConfig):
        base = scenario
    elif scenario in SCENARIO_PRESETS:
        base = SCENARIO_PRESETS[scenario]
    else:
        raise ValueError(
            f"Unknown scenario {scenario!r}. Available presets: {list_scenarios()}"
        )

    if not overrides:
        return base

    params = base.to_dict()
    for key, val in overrides.items():
        if key not in params:
            raise ValueError(f"Unknown ChannelScenarioConfig field {key!r}.")
        params[key] = val
    params["delay_spread_range_s"] = tuple(float(x) for x in params["delay_spread_range_s"])
    params["speed_range_kmh"] = tuple(float(x) for x in params["speed_range_kmh"])
    return ChannelScenarioConfig(**params)


def _set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    sionna.phy.config.seed = int(seed)


def _resolve_device(device: str | torch.device | None) -> str:
    if device is None:
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    dev_str = str(device)
    if dev_str == "cuda":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if dev_str.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return dev_str


def sample_stratified_pci(
    num_samples: int,
    seed: int = 42,
) -> torch.Tensor:
    """Sample random PCIs in [0, 1007] strictly stratified across v = PCI % 4 in {0, 1, 2, 3}."""
    if num_samples < 0:
        raise ValueError(f"num_samples must be non-negative, got {num_samples}")
    if num_samples == 0:
        return torch.empty((0,), dtype=torch.long)

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    parts: list[torch.Tensor] = []
    base_count = num_samples // 4
    rem = num_samples % 4
    # 1008 = 4 * 252 -> each v in {0, 1, 2, 3} has exactly 252 valid PCIs in [0, 1007]
    for v in range(4):
        count_v = base_count + (1 if v < rem else 0)
        if count_v == 0:
            continue
        q = torch.randint(0, 252, (count_v,), generator=gen, dtype=torch.long)
        parts.append(4 * q + v)

    pcis = torch.cat(parts, dim=0)
    perm = torch.randperm(num_samples, generator=gen)
    return pcis[perm].contiguous()


def apply_sto_cfo_impairments(
    H_grid: torch.Tensor,
    sto_samples: torch.Tensor | float,
    cfo_deg_per_sym: torch.Tensor | float,
    symbol_indices: Sequence[int] | None = None,
    n_fft: int = 512,
) -> torch.Tensor:
    """Apply unit-modulus frequency-domain STO phase ramp and temporal CFO phase rotation.

    For each sample ``b``, subcarrier ``k in [0, N-1]``, and SSB symbol index ``m``:
        ``H_eff[b, k, m] = H[b, k, m] * exp(-j * 2*pi * k * sto[b] / n_fft) * exp(j * m * cfo_rad[b])``

    Args:
        H_grid: Complex tensor of shape ``(B, N, M)``.
        sto_samples: Sample timing offset in samples, scalar or shape ``(B,)``.
        cfo_deg_per_sym: Residual CFO phase rotation in degrees/symbol, scalar or shape ``(B,)``.
        symbol_indices: Optional SSB symbol indices of length ``M``. Defaults to ``(1, 2, 3)``
            when ``M == 3`` and ``range(M)`` otherwise.
        n_fft: FFT size defining 1 sample of STO (default 512 at FR1 30 kHz SCS).
    """
    if H_grid.ndim != 3:
        raise ValueError(f"Expected H_grid shape (B, N, M), got {tuple(H_grid.shape)}")
    if n_fft <= 0:
        raise ValueError(f"n_fft must be positive, got {n_fft}")

    B, N, M = H_grid.shape
    dev = H_grid.device
    real_dtype = torch.float64 if H_grid.dtype == torch.complex128 else torch.float32

    if symbol_indices is None:
        sym_list = [1, 2, 3] if M == 3 else list(range(M))
    else:
        sym_list = list(symbol_indices)
        if len(sym_list) != M:
            raise ValueError(f"Expected {M} symbol_indices, got {len(sym_list)}")

    if isinstance(sto_samples, torch.Tensor):
        sto_t = sto_samples.to(device=dev, dtype=real_dtype).reshape(-1)
        if sto_t.numel() == 1:
            sto_t = sto_t.expand(B)
    else:
        sto_t = torch.full((B,), float(sto_samples), device=dev, dtype=real_dtype)

    if isinstance(cfo_deg_per_sym, torch.Tensor):
        cfo_deg_t = cfo_deg_per_sym.to(device=dev, dtype=real_dtype).reshape(-1)
        if cfo_deg_t.numel() == 1:
            cfo_deg_t = cfo_deg_t.expand(B)
    else:
        cfo_deg_t = torch.full((B,), float(cfo_deg_per_sym), device=dev, dtype=real_dtype)

    if sto_t.shape[0] != B or cfo_deg_t.shape[0] != B:
        raise ValueError(
            f"sto_samples ({sto_t.shape[0]}) and cfo_deg_per_sym ({cfo_deg_t.shape[0]}) "
            f"must match batch size B={B}."
        )

    k_idx = torch.arange(N, device=dev, dtype=real_dtype)
    m_idx = torch.tensor(sym_list, device=dev, dtype=real_dtype)

    # Phase: (B, N, 1) + (B, 1, M) -> (B, N, M)
    sto_phase = (-2.0 * math.pi / float(n_fft)) * sto_t[:, None, None] * k_idx[None, :, None]
    cfo_rad = cfo_deg_t * (math.pi / 180.0)
    cfo_phase = cfo_rad[:, None, None] * m_idx[None, None, :]
    total_phase = sto_phase + cfo_phase

    rot = torch.complex(torch.cos(total_phase), torch.sin(total_phase)).to(dtype=H_grid.dtype)
    return H_grid * rot


def generate_scenario_dataset(
    scenario: str | ChannelScenarioConfig,
    num_trajectories: int = 2000,
    frames_per_traj: int = 1,
    apply_impairments: bool = True,
    stratify_pci: bool = True,
    fixed_pci: int = 0,
    num_param_buckets: int = 20,
    seed: int = 42,
    device: str = "cuda:0",
    **scenario_overrides: Any,
) -> dict[str, Any]:
    """Generate a multi-trajectory SSB channel dataset for a registered 3GPP TDL scenario.

    Draws independent ``(delay_spread_s, speed_kmh)`` across parameter buckets within the
    scenario's ranges, generates independent Sionna 2.2+ GPU TDL realizations, normalizes
    average RE power to 1.0, and optionally applies independent per-frame STO and CFO
    phase impairments. The returned dictionary is directly compatible with
    :func:`src.data.dataset.split_by_trajectory`, :func:`split_chronological`, and
    :class:`src.data.dataset.SSBChannelDataset`.
    """
    cfg = get_scenario_config(scenario, **scenario_overrides)
    if cfg.grid_mode not in ("pbch_symbols", "full_ssb"):
        raise ValueError(
            f"Unsupported grid_mode={cfg.grid_mode!r}; expected 'pbch_symbols' or 'full_ssb'."
        )
    if num_trajectories <= 0:
        raise ValueError(f"num_trajectories must be positive, got {num_trajectories}")
    if frames_per_traj <= 0:
        raise ValueError(f"frames_per_traj must be positive, got {frames_per_traj}")

    _set_deterministic_seed(seed)
    dev = _resolve_device(device)

    n_subcarriers = 240
    n_ssb_symbols = 4
    symbol_rate_hz = (cfg.scs_hz / 15e3) * 14.0 / 1e-3
    freqs = subcarrier_frequencies(n_subcarriers, cfg.scs_hz, precision="single", device=dev)

    n_buckets = max(1, min(int(num_param_buckets), int(num_trajectories)))
    rng = np.random.default_rng(int(seed))

    ds_lo, ds_hi = cfg.delay_spread_range_s
    sp_lo, sp_hi = cfg.speed_range_kmh

    # Distribute trajectories evenly across buckets
    base_b = num_trajectories // n_buckets
    rem_b = num_trajectories % n_buckets
    bucket_sizes = [base_b + (1 if i < rem_b else 0) for i in range(n_buckets)]

    h_chunks: list[torch.Tensor] = []
    traj_chunks: list[torch.Tensor] = []
    time_chunks: list[torch.Tensor] = []
    ds_chunks: list[torch.Tensor] = []
    speed_chunks: list[torch.Tensor] = []

    num_time_steps = frames_per_traj * n_ssb_symbols
    traj_cursor = 0

    with torch.no_grad():
        for b_size in bucket_sizes:
            if b_size == 0:
                continue
            local_ds = float(rng.uniform(ds_lo, ds_hi)) if ds_hi > ds_lo else float(ds_lo)
            local_speed_kmh = float(rng.uniform(sp_lo, sp_hi)) if sp_hi > sp_lo else float(sp_lo)
            local_speed_mps = local_speed_kmh * (1000.0 / 3600.0)

            tdl = TDL(
                model=cfg.tdl_model,
                delay_spread=local_ds,
                carrier_frequency=cfg.carrier_frequency_hz,
                min_speed=local_speed_mps,
                max_speed=local_speed_mps,
                num_rx_ant=1,
                num_tx_ant=1,
                precision="single",
                device=dev,
            )
            a, tau = tdl(
                batch_size=b_size,
                num_time_steps=num_time_steps,
                sampling_frequency=symbol_rate_hz,
            )
            # [b_size, 1, 1, 1, 1, frames_per_traj * 4, 240] -> [b_size * frames_per_traj, 240, 4]
            h_f = cir_to_ofdm_channel(freqs, a, tau, normalize=True)
            h_f = h_f.reshape(b_size * frames_per_traj, n_ssb_symbols, n_subcarriers)
            h_f = h_f.transpose(1, 2).contiguous()
            if cfg.grid_mode == "pbch_symbols":
                h_f = h_f[:, :, 1:4].contiguous()

            t_ids = torch.arange(
                traj_cursor, traj_cursor + b_size, dtype=torch.long
            ).repeat_interleave(frames_per_traj)
            f_ids = torch.arange(frames_per_traj, dtype=torch.long).repeat(b_size)
            n_frames_bucket = b_size * frames_per_traj

            h_chunks.append(h_f.cpu())
            traj_chunks.append(t_ids)
            time_chunks.append(f_ids)
            ds_chunks.append(torch.full((n_frames_bucket,), local_ds, dtype=torch.float32))
            speed_chunks.append(torch.full((n_frames_bucket,), local_speed_kmh, dtype=torch.float32))
            traj_cursor += b_size

    H_clean = torch.cat(h_chunks, dim=0).to(torch.complex64)
    mean_power = torch.mean(H_clean.real.to(torch.float64) ** 2 + H_clean.imag.to(torch.float64) ** 2)
    if mean_power > 0.0:
        H_clean = (H_clean / math.sqrt(float(mean_power))).to(torch.complex64)

    n_total = H_clean.shape[0]
    imp_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1009)
    if apply_impairments:
        sto_samples = (
            (torch.rand(n_total, generator=imp_gen, dtype=torch.float32) * 2.0 - 1.0)
            * float(cfg.sto_max_samples)
        )
        cfo_deg = (
            (torch.rand(n_total, generator=imp_gen, dtype=torch.float32) * 2.0 - 1.0)
            * float(cfg.cfo_max_deg_per_sym)
        )
        sym_indices = (1, 2, 3) if cfg.grid_mode == "pbch_symbols" else (0, 1, 2, 3)
        H_eff = apply_sto_cfo_impairments(
            H_clean,
            sto_samples=sto_samples,
            cfo_deg_per_sym=cfo_deg,
            symbol_indices=sym_indices,
            n_fft=cfg.sto_n_fft,
        )
    else:
        sto_samples = torch.zeros(n_total, dtype=torch.float32)
        cfo_deg = torch.zeros(n_total, dtype=torch.float32)
        H_eff = H_clean.clone()

    if stratify_pci:
        pci_tensor = sample_stratified_pci(n_total, seed=int(seed) + 2027)
    else:
        if not (0 <= fixed_pci <= 1007):
            raise ValueError(f"fixed_pci must be in [0, 1007], got {fixed_pci}")
        pci_tensor = torch.full((n_total,), int(fixed_pci), dtype=torch.long)

    return {
        "H": H_eff,
        "H_clean": H_clean,
        "time_index": torch.cat(time_chunks, dim=0),
        "trajectory_id": torch.cat(traj_chunks, dim=0),
        "pci": pci_tensor,
        "sto_samples": sto_samples,
        "cfo_deg_per_sym": cfo_deg,
        "delay_spread_s": torch.cat(ds_chunks, dim=0),
        "speed_kmh": torch.cat(speed_chunks, dim=0),
        "meta": {
            "scenario": cfg.to_dict(),
            "num_trajectories": int(num_trajectories),
            "frames_per_traj": int(frames_per_traj),
            "num_frames": int(n_total),
            "apply_impairments": bool(apply_impairments),
            "stratify_pci": bool(stratify_pci),
            "fixed_pci": int(fixed_pci),
            "num_param_buckets": int(n_buckets),
            "seed": int(seed),
            "device": dev,
        },
    }
