"""Classical channel estimation baselines and complexity accounting for 5G NR SSB."""

from __future__ import annotations

from src.baselines.complexity import (
    PILOT_COUNTS,
    SUPPORTED_CLASSICAL_METHODS,
    estimate_classical_flops,
)
from src.baselines.dft import (
    DEFAULT_EXTRA_TAPS,
    DEFAULT_SSB_CP_TAPS,
    estimate_dft_ce,
)
from src.baselines.lmmse import (
    DEFAULT_SCS_HZ,
    DEFAULT_SYMBOL_DURATION_S,
    compute_empirical_covariance,
    compute_td_rf_phase_factor,
    derotate_channel_grids,
    estimate_lmmse_empirical_oracle,
    estimate_lmmse_oracle,
    estimate_lmmse_practical,
)
from src.baselines.ls import (
    VALID_PILOT_MODES,
    PilotMode,
    estimate_ls_interp,
    estimate_noise_variance_blind,
    extract_pilot_ls,
)

__all__ = [
    "DEFAULT_EXTRA_TAPS",
    "DEFAULT_SCS_HZ",
    "DEFAULT_SSB_CP_TAPS",
    "DEFAULT_SYMBOL_DURATION_S",
    "PILOT_COUNTS",
    "PilotMode",
    "SUPPORTED_CLASSICAL_METHODS",
    "VALID_PILOT_MODES",
    "compute_empirical_covariance",
    "compute_td_rf_phase_factor",
    "derotate_channel_grids",
    "estimate_classical_flops",
    "estimate_dft_ce",
    "estimate_lmmse_empirical_oracle",
    "estimate_lmmse_oracle",
    "estimate_lmmse_practical",
    "estimate_ls_interp",
    "estimate_noise_variance_blind",
    "extract_pilot_ls",
]
