from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import sionna.phy
import torch
from sionna.phy.channel import cir_to_ofdm_channel, subcarrier_frequencies
from sionna.phy.channel.tr38901 import TDL


def _set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    sionna.phy.config.seed = seed


def _resolve_sionna_device(device: str | torch.device | None) -> str:
    if device is None:
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    dev_str = str(device)
    if dev_str == "cuda":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if dev_str.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return dev_str


def generate_tdl_ssb_sequence(
    tdl_model: str = "B",
    num_frames: int = 44000,
    carrier_frequency_hz: float = 3.5e9,
    scs_hz: float = 30e3,
    delay_spread_s: float = 100e-9,
    speed_kmh: float = 30.0,
    grid_mode: str = "pbch_symbols",
    nonstationary_drift: bool = True,
    chunk_frames: int = 2000,
    seed: int = 42,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Generate a chronologically ordered 3GPP TDL OFDM channel sequence for SSB grids.

    Uses Sionna 2.2+ GPU-native TDL channel model and ``cir_to_ofdm_channel``.
    When ``nonstationary_drift=True``, delay spread and user velocity smoothly drift
    across consecutive chunks so global WSSUS assumptions break between early training
    frames and the chronological tail test window while preserving per-frame 3GPP TDL
    correlation.
    """
    if grid_mode not in ("pbch_symbols", "full_ssb"):
        raise ValueError(f"Unsupported grid_mode={grid_mode!r}; expected 'pbch_symbols' or 'full_ssb'.")
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}.")
    if chunk_frames <= 0:
        raise ValueError(f"chunk_frames must be positive, got {chunk_frames}.")

    _set_deterministic_seed(seed)
    dev = _resolve_sionna_device(device)

    n_subcarriers = 240
    n_ssb_symbols = 4
    speed_mps = speed_kmh * (1000.0 / 3600.0)
    symbol_rate_hz = (scs_hz / 15e3) * 14.0 / 1e-3

    freqs = subcarrier_frequencies(n_subcarriers, scs_hz, precision="single", device=dev)

    # Determine chunk sizes: if nonstationary_drift is enabled and num_frames fits in
    # a single chunk, subdivide into up to 4 segments so drift is still exercised.
    eff_chunk = chunk_frames
    if nonstationary_drift and num_frames <= chunk_frames and num_frames >= 4:
        eff_chunk = max(1, num_frames // 4)

    n_chunks = math.ceil(num_frames / eff_chunk)
    chunks: list[torch.Tensor] = []

    with torch.no_grad():
        frames_generated = 0
        for chunk_idx in range(n_chunks):
            frames_in_chunk = min(eff_chunk, num_frames - frames_generated)
            if nonstationary_drift and n_chunks > 1:
                frac = chunk_idx / (n_chunks - 1)
                local_ds = delay_spread_s * (0.6 + 1.0 * frac)
                local_speed = speed_mps * (0.7 + 0.7 * frac)
            else:
                local_ds = delay_spread_s
                local_speed = speed_mps

            tdl = TDL(
                model=tdl_model,
                delay_spread=local_ds,
                carrier_frequency=carrier_frequency_hz,
                min_speed=local_speed,
                max_speed=local_speed,
                num_rx_ant=1,
                num_tx_ant=1,
                precision="single",
                device=dev,
            )
            num_time_steps = frames_in_chunk * n_ssb_symbols
            a, tau = tdl(
                batch_size=1,
                num_time_steps=num_time_steps,
                sampling_frequency=symbol_rate_hz,
            )
            # Shape: [1, 1, 1, 1, 1, num_time_steps, 240] -> [frames_in_chunk, 4, 240] -> [frames_in_chunk, 240, 4]
            h_chunk = cir_to_ofdm_channel(freqs, a, tau, normalize=True)
            h_chunk = h_chunk.reshape(frames_in_chunk, n_ssb_symbols, n_subcarriers).transpose(1, 2).contiguous()

            if grid_mode == "pbch_symbols":
                h_chunk = h_chunk[:, :, 1:4].contiguous()

            chunks.append(h_chunk.cpu())
            frames_generated += frames_in_chunk

    H = torch.cat(chunks, dim=0).to(torch.complex64)

    # Normalize so average per-RE power over the generated sequence is 1.0
    mean_power = torch.mean(H.real.to(torch.float64) ** 2 + H.imag.to(torch.float64) ** 2)
    if mean_power > 0.0:
        H = (H / math.sqrt(float(mean_power))).to(torch.complex64)

    return {
        "H": H,
        "time_index": torch.arange(num_frames, dtype=torch.long),
        "trajectory_id": torch.zeros(num_frames, dtype=torch.long),
        "meta": {
            "tdl_model": tdl_model,
            "num_frames": num_frames,
            "carrier_frequency_hz": carrier_frequency_hz,
            "scs_hz": scs_hz,
            "delay_spread_s": delay_spread_s,
            "speed_kmh": speed_kmh,
            "speed_mps": speed_mps,
            "symbol_rate_hz": symbol_rate_hz,
            "grid_mode": grid_mode,
            "nonstationary_drift": nonstationary_drift,
            "chunk_frames": chunk_frames,
            "seed": seed,
            "device": dev,
        },
    }
