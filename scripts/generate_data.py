"""CLI to generate and cache Sionna 3GPP TDL SSB channel sequences."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data.dataset import save_channel_cache, split_chronological, verify_zero_leakage
from src.data.tdl_generator import generate_tdl_ssb_sequence
from src.utils.config import load_config
from src.utils.device import configure_sionna_device
from src.utils.logging import get_logger
from src.utils.seed import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Sionna TDL SSB channel dataset.")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment JSON config.")
    parser.add_argument("--output", type=str, default=None, help="Output cache path (.pt).")
    parser.add_argument("--device", type=str, default=None, help="Target device (e.g. cuda:0).")
    args = parser.parse_args()

    logger = get_logger("generate_data")
    cfg = load_config(args.config)
    seed_everything(int(cfg.get("seed", 42)))
    dev = configure_sionna_device(args.device)

    num_train = int(cfg["num_train"])
    num_val = int(cfg["num_val"])
    num_test = int(cfg["num_test"])
    total_frames = num_train + num_val + num_test

    tdl_model = str(cfg["tdl_model"])
    grid_mode = str(cfg.get("grid_mode", "pbch_symbols"))
    out_path = Path(
        args.output
        or f"data/processed/tdl_{tdl_model.lower()}_{grid_mode}_{total_frames}.pt"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Generating %d frames of TDL-%s (%s, drift=%s) on %s",
        total_frames,
        tdl_model,
        grid_mode,
        cfg.get("nonstationary_drift", True),
        dev,
    )
    data = generate_tdl_ssb_sequence(
        tdl_model=tdl_model,
        num_frames=total_frames,
        carrier_frequency_hz=float(cfg.get("carrier_frequency_hz", 3.5e9)),
        scs_hz=float(cfg.get("scs_hz", 30000.0)),
        delay_spread_s=float(cfg.get("delay_spread_s", 100e-9)),
        speed_kmh=float(cfg.get("speed_kmh", 30.0)),
        grid_mode=grid_mode,
        nonstationary_drift=bool(cfg.get("nonstationary_drift", True)),
        seed=int(cfg.get("seed", 42)),
        device=dev,
    )
    split = split_chronological(data, num_train=num_train, num_val=num_val, num_test=num_test)
    verify_zero_leakage(split)
    save_channel_cache(out_path, data)
    logger.info("Saved verified zero-leakage dataset to %s", out_path)


if __name__ == "__main__":
    main()
