"""Strictly read-only 40ms USRP B210 NRdump loader and GPU OAI Pre-CE SSB extractor."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from src.standard.sync import OAISyncConfig, oai_ssb_pre_ce_sync
from src.utils.device import resolve_device

EXPECTED_40MS_SAMPLES = 1_228_800
WINDOW_20MS_SAMPLES = 614_400
NUM_WINDOWS = 2
INT16_NORM = 32768.0

_SCS_KHZ_TO_MU = {15: 0, 30: 1, 60: 2, 120: 3}


@dataclass
class NRDumpWindowMetadata:
    """Synchronization metadata for a single 20ms NRdump window."""

    window_index: int
    start_sample: int
    end_sample: int
    cell_detected: bool
    nid_cell: int
    nid1: int
    nid2: int
    ssb_index: int
    n_hf: int
    ssb_time_offset: int
    freq_offset_hz: float
    pss_peak_metric: float
    sss_metric: float
    dmrs_metric: float


@dataclass
class NRDumpCapture:
    """Loaded 40ms NRdump capture with 2x20ms synchronized SSB grids ``[2, 1, 240, 4]``."""

    dat_path: Path
    json_path: Path
    operator: str
    metadata: Dict[str, Any]
    sync_config: OAISyncConfig
    ssb_grids: torch.Tensor
    windows: List[NRDumpWindowMetadata]
    file_group_id: str
    folder_group_id: str
    split: str = "holdout_test"

    @property
    def target_pci(self) -> Optional[int]:
        sync_params = self.metadata.get("sync_parameters", {})
        pci = sync_params.get("target_pci")
        return int(pci) if pci is not None else None


def read_nrdump_json(json_path: Union[str, Path]) -> Dict[str, Any]:
    """Read an NRdump ``*_40ms.json`` metadata file strictly read-only."""
    path = Path(json_path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_nrdump_iq(
    dat_path: Union[str, Path],
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Read interleaved little-endian int16 IQ strictly read-only to ``torch.complex64`` on ``device``."""
    path = Path(dat_path)
    dev = resolve_device(device)
    with path.open("rb") as f:
        raw_bytes = f.read()

    iq_i16 = np.frombuffer(raw_bytes, dtype="<i2")
    if iq_i16.size % 2 != 0:
        raise ValueError(f"Odd int16 sample count ({iq_i16.size}) in {path}.")
    if iq_i16.size != 2 * EXPECTED_40MS_SAMPLES:
        raise ValueError(
            f"Expected {2 * EXPECTED_40MS_SAMPLES} int16 values ({EXPECTED_40MS_SAMPLES} complex samples) "
            f"in {path}, got {iq_i16.size}."
        )

    iq_pairs = iq_i16.reshape(-1, 2)
    iq_f32 = torch.from_numpy(np.array(iq_pairs, dtype=np.float32, copy=True)).to(device=dev)
    iq_f32 = iq_f32 / INT16_NORM
    return torch.complex(iq_f32[:, 0], iq_f32[:, 1]).contiguous()


def build_sync_config_from_json(
    meta: Dict[str, Any],
    *,
    use_target_pci: bool = False,
    recompensate_sss_fo: bool = False,
) -> OAISyncConfig:
    """Build an ``OAISyncConfig`` from an NRdump JSON metadata dictionary."""
    scs_khz = int(meta.get("scs_khz", 30))
    if scs_khz not in _SCS_KHZ_TO_MU:
        raise ValueError(f"Unsupported scs_khz={scs_khz}; expected one of {sorted(_SCS_KHZ_TO_MU)}.")
    mu = _SCS_KHZ_TO_MU[scs_khz]

    n_rb_dl = int(meta.get("num_prb", 51))
    center_freq_hz = float(meta.get("center_freq_hz", 0.0))
    sync_params = meta.get("sync_parameters", {})
    ssb_sc_offset = int(sync_params.get("detected_ssb_sc_offset", 210))
    target_pci = int(sync_params["target_pci"]) if (use_target_pci and "target_pci" in sync_params) else -1

    return OAISyncConfig(
        dl_CarrierFreq=center_freq_hz,
        mu=mu,
        N_RB_DL=n_rb_dl,
        ssb_start_subcarrier=ssb_sc_offset,
        Lmax=8,
        target_nid_cell=target_pci,
        recompensate_sss_fo=recompensate_sss_fo,
    )


def discover_nrdump_files(
    nrdump_root: Optional[Union[str, Path]] = None,
) -> List[Tuple[Path, Path]]:
    """Discover all ``(dat_path, json_path)`` pairs under ``NRdump/*/*_40ms.dat``."""
    root = (
        Path(__file__).resolve().parents[2] / "NRdump"
        if nrdump_root is None
        else Path(nrdump_root)
    )
    if not root.is_dir():
        raise FileNotFoundError(f"NRdump root directory does not exist: {root}")

    pairs: List[Tuple[Path, Path]] = []
    for dat_path in sorted(root.glob("*/*_40ms.dat")):
        json_path = dat_path.with_suffix(".json")
        if not json_path.is_file():
            raise FileNotFoundError(f"Missing JSON sidecar for {dat_path}: {json_path}")
        pairs.append((dat_path, json_path))
    return pairs


def load_nrdump_capture(
    dat_path: Union[str, Path],
    json_path: Optional[Union[str, Path]] = None,
    *,
    device: Optional[Union[str, torch.device]] = None,
    use_target_pci: bool = False,
    recompensate_sss_fo: bool = False,
    include_pilots: bool = True,
) -> NRDumpCapture:
    """Load a 40ms NRdump capture, run GPU OAI Pre-CE sync on both 20ms windows, and extract SSB grids."""
    d_path = Path(dat_path)
    j_path = d_path.with_suffix(".json") if json_path is None else Path(json_path)
    dev = resolve_device(device)

    meta = read_nrdump_json(j_path)
    cfg = build_sync_config_from_json(
        meta,
        use_target_pci=use_target_pci,
        recompensate_sss_fo=recompensate_sss_fo,
    )
    iq = read_nrdump_iq(d_path, device=dev)

    grids: List[torch.Tensor] = []
    windows: List[NRDumpWindowMetadata] = []
    for w_idx in range(NUM_WINDOWS):
        start = w_idx * WINDOW_20MS_SAMPLES
        end = start + WINDOW_20MS_SAMPLES
        iq_win = iq[start:end]
        sync_out = oai_ssb_pre_ce_sync(
            iq_win,
            cfg=cfg,
            include_pilots=include_pilots,
            device=dev,
        )
        grid = sync_out.extract_ssb_grid(cfg.ssb_start_subcarrier)  # [1, 240, 4]
        grids.append(grid)
        windows.append(
            NRDumpWindowMetadata(
                window_index=w_idx,
                start_sample=start,
                end_sample=end,
                cell_detected=sync_out.cell_detected,
                nid_cell=sync_out.nid_cell,
                nid1=sync_out.nid1,
                nid2=sync_out.nid2,
                ssb_index=sync_out.ssb_index,
                n_hf=sync_out.n_hf,
                ssb_time_offset=sync_out.ssb_time_offset,
                freq_offset_hz=sync_out.freq_offset_hz,
                pss_peak_metric=sync_out.pss_peak_metric,
                sss_metric=sync_out.sss_metric,
                dmrs_metric=sync_out.dmrs_metric,
            )
        )

    ssb_grids = torch.stack(grids, dim=0)  # [2, 1, 240, 4]
    folder_group_id = d_path.parent.name
    file_group_id = f"{folder_group_id}/{d_path.stem}"
    operator = str(meta.get("operator", "UNKNOWN"))

    return NRDumpCapture(
        dat_path=d_path,
        json_path=j_path,
        operator=operator,
        metadata=meta,
        sync_config=cfg,
        ssb_grids=ssb_grids,
        windows=windows,
        file_group_id=file_group_id,
        folder_group_id=folder_group_id,
        split="holdout_test",
    )


def load_nrdump_dataset(
    nrdump_root: Optional[Union[str, Path]] = None,
    *,
    device: Optional[Union[str, torch.device]] = None,
    use_target_pci: bool = False,
    recompensate_sss_fo: bool = False,
    include_pilots: bool = True,
    max_captures: Optional[int] = None,
) -> List[NRDumpCapture]:
    """Load all (or up to ``max_captures``) 40ms NRdump captures strictly read-only."""
    pairs = discover_nrdump_files(nrdump_root)
    if max_captures is not None:
        pairs = pairs[: int(max_captures)]
    return [
        load_nrdump_capture(
            dat_path,
            json_path,
            device=device,
            use_target_pci=use_target_pci,
            recompensate_sss_fo=recompensate_sss_fo,
            include_pilots=include_pilots,
        )
        for dat_path, json_path in pairs
    ]


__all__ = [
    "EXPECTED_40MS_SAMPLES",
    "INT16_NORM",
    "NRDumpCapture",
    "NRDumpWindowMetadata",
    "NUM_WINDOWS",
    "WINDOW_20MS_SAMPLES",
    "build_sync_config_from_json",
    "discover_nrdump_files",
    "load_nrdump_capture",
    "load_nrdump_dataset",
    "read_nrdump_iq",
    "read_nrdump_json",
]
