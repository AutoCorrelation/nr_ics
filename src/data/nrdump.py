"""Read-only loader for 40 ms USRP B210 NRdump captures (100% Hold-out Test).

Loads `NRdump/*/*_40ms.dat` (int16 interleaved IQ normalized by 32768.0) and
matching `*_40ms.json` metadata strictly in read-only mode, splits each 40 ms
capture (1,228,800 samples at 30.72 MHz) into K=2 consecutive 20 ms windows,
runs OAI Pre-CE SSB synchronization on each window, and returns `[2, 240, 4]`
SSB grids alongside per-window sync metadata and strict 40 ms file/folder
group IDs for hold-out test isolation.

NEVER writes, modifies, overwrites, or deletes any file in NRdump/.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from src.standard.sync import (
    OAISyncConfig,
    SSB_NUM_SUBCARRIERS,
    SSB_NUM_SYMBOLS,
    oai_ssb_pre_ce_sync,
)


EXPECTED_40MS_SAMPLES = 1_228_800
WINDOW_20MS_SAMPLES = 614_400
NUM_WINDOWS = 2
INT16_NORM = 32768.0

_SCS_KHZ_TO_MU = {
    15: 0,
    30: 1,
    60: 2,
    120: 3,
    240: 4,
}


@dataclass(frozen=True)
class NRDumpWindowMetadata:
    """Per-20ms-window synchronization metadata and hold-out group identifiers."""

    window_index: int
    success: bool
    pci: int
    ssb_index: int
    cfo_hz: float
    sync_pos: int
    folder: str
    operator: str
    file_id: str
    file_group_id: str
    folder_group_id: str
    split: str = "holdout_test"
    nid2: int = -1
    nid1: int = -1
    n_hf: int = 0
    freq_offset_pss: float = 0.0
    freq_offset_sss: float = 0.0
    sss_metric_ratio: float = 0.0
    dmrs_metric: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Return a plain dictionary representation."""
        return asdict(self)


@dataclass
class NRDumpCapture:
    """Synchronized K=2 multi-burst SSB representation of one 40 ms NRdump file."""

    ssb_grids: np.ndarray  # shape (2, 240, 4), complex64 or complex128
    windows: List[NRDumpWindowMetadata]
    folder: str
    operator: str
    file_id: str
    file_group_id: str
    folder_group_id: str
    dat_path: str
    json_path: str
    json_metadata: Dict[str, Any]
    split: str = "holdout_test"


def read_nrdump_iq(dat_path: Union[str, Path]) -> np.ndarray:
    """Read int16 interleaved IQ capture strictly read-only and normalize by 32768.0."""
    path = Path(dat_path)
    if not path.is_file():
        raise FileNotFoundError(f"NRdump IQ file not found: {path}")

    with path.open("rb") as f:
        raw = np.fromfile(f, dtype="<i2")

    if raw.size % 2 != 0:
        raise ValueError(
            f"Interleaved int16 IQ file has odd int16 count ({raw.size}): {path}"
        )

    i_comp = raw[0::2].astype(np.float64)
    q_comp = raw[1::2].astype(np.float64)
    return (i_comp + 1j * q_comp) / INT16_NORM


def read_nrdump_json(json_path: Union[str, Path]) -> Dict[str, Any]:
    """Read matching *_40ms.json metadata strictly read-only."""
    path = Path(json_path)
    if not path.is_file():
        raise FileNotFoundError(f"NRdump JSON metadata file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_sync_config_from_json(
    meta: Dict[str, Any],
    *,
    use_target_pci: bool = False,
    recompensate_sss_fo: bool = False,
) -> OAISyncConfig:
    """Construct an OAISyncConfig from a *_40ms.json metadata dictionary."""
    scs_khz = int(meta.get("scs_khz", 30))
    if scs_khz not in _SCS_KHZ_TO_MU:
        raise ValueError(f"Unsupported scs_khz={scs_khz} in NRdump metadata")
    mu = _SCS_KHZ_TO_MU[scs_khz]

    center_freq_hz = float(meta.get("center_freq_hz", 0.0))
    num_prb = int(meta.get("num_prb", 51))
    sync_params = meta.get("sync_parameters", {})
    ssb_sc_offset = int(sync_params["detected_ssb_sc_offset"])

    # 3GPP TS 38.213: FR1 <= 3 GHz uses Lmax=4; FR1 > 3 GHz uses Lmax=8
    lmax = 8 if center_freq_hz > 3.0e9 else 4
    target_nid_cell = (
        int(sync_params["target_pci"])
        if use_target_pci and "target_pci" in sync_params
        else -1
    )

    return OAISyncConfig(
        dl_CarrierFreq=center_freq_hz,
        mu=mu,
        N_RB_DL=num_prb,
        threequarter_fs=0,
        ofdm_offset_divisor=8,
        ssb_start_subcarrier=ssb_sc_offset,
        Lmax=lmax,
        apply_freq_offset=True,
        fo_flag=True,
        target_nid_cell=target_nid_cell,
        initial_fo=0.0,
        recompensate_sss_fo=recompensate_sss_fo,
    )


def load_nrdump_capture(
    dat_path: Union[str, Path],
    json_path: Optional[Union[str, Path]] = None,
    *,
    dtype: Any = np.complex64,
    use_target_pci: bool = False,
    recompensate_sss_fo: bool = False,
) -> NRDumpCapture:
    """Load one 40 ms NRdump capture, split into K=2 20 ms windows, and run OAI sync.

    Args:
        dat_path: Path to `*_40ms.dat` file (read-only).
        json_path: Optional path to matching `*_40ms.json` (inferred from dat_path if None).
        dtype: Output complex dtype for `ssb_grids` (np.complex64 or np.complex128).
        use_target_pci: If False (default), performs blind PCI detection.
        recompensate_sss_fo: Passed through to OAISyncConfig.

    Returns:
        NRDumpCapture with `ssb_grids` of shape `(2, 240, 4)` and per-window metadata.
    """
    dat_file = Path(dat_path)
    json_file = Path(json_path) if json_path is not None else dat_file.with_suffix(".json")

    meta = read_nrdump_json(json_file)
    iq = read_nrdump_iq(dat_file)

    if iq.size < NUM_WINDOWS * WINDOW_20MS_SAMPLES:
        raise ValueError(
            f"Expected at least {NUM_WINDOWS * WINDOW_20MS_SAMPLES} complex samples "
            f"for 40 ms capture, got {iq.size} in {dat_file}"
        )

    cfg = build_sync_config_from_json(
        meta,
        use_target_pci=use_target_pci,
        recompensate_sss_fo=recompensate_sss_fo,
    )

    folder = dat_file.parent.name
    operator = str(meta.get("operator", "unknown"))
    file_id = f"{folder}/{dat_file.stem}"
    file_group_id = file_id
    folder_group_id = folder

    out_dtype = np.dtype(dtype)
    if out_dtype not in (np.dtype(np.complex64), np.dtype(np.complex128)):
        raise ValueError(f"dtype must be complex64 or complex128, got {out_dtype}")

    ssb_grids = np.zeros(
        (NUM_WINDOWS, SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS), dtype=out_dtype
    )
    windows: List[NRDumpWindowMetadata] = []

    for win_idx in range(NUM_WINDOWS):
        start = win_idx * WINDOW_20MS_SAMPLES
        end = start + WINDOW_20MS_SAMPLES
        win_iq = iq[start:end]

        sync_out = oai_ssb_pre_ce_sync(win_iq, cfg, include_pilots=False)

        if sync_out.cell_detected:
            grid = sync_out.extract_ssb_grid(cfg.ssb_start_subcarrier)
            assert grid is not None
            # Single-antenna USRP B210: grid has shape (1, 240, 4) -> (240, 4)
            ssb_grids[win_idx] = grid[0].astype(out_dtype)
            top_hyp = sync_out.best_ssb[0] if sync_out.best_ssb else None
            ssb_index = top_hyp.i_ssb if top_hyp is not None else -1
            n_hf = top_hyp.n_hf if top_hyp is not None else 0
            dmrs_metric = top_hyp.metric if top_hyp is not None else 0.0
        else:
            ssb_index = -1
            n_hf = 0
            dmrs_metric = 0.0

        windows.append(
            NRDumpWindowMetadata(
                window_index=win_idx,
                success=sync_out.cell_detected,
                pci=sync_out.nid_cell,
                ssb_index=ssb_index,
                cfo_hz=sync_out.freq_offset_total,
                sync_pos=sync_out.sync_pos,
                folder=folder,
                operator=operator,
                file_id=file_id,
                file_group_id=file_group_id,
                folder_group_id=folder_group_id,
                split="holdout_test",
                nid2=sync_out.nid2,
                nid1=sync_out.nid1,
                n_hf=n_hf,
                freq_offset_pss=sync_out.freq_offset_pss,
                freq_offset_sss=sync_out.freq_offset_sss,
                sss_metric_ratio=sync_out.sss_metric_ratio,
                dmrs_metric=dmrs_metric,
            )
        )

    return NRDumpCapture(
        ssb_grids=ssb_grids,
        windows=windows,
        folder=folder,
        operator=operator,
        file_id=file_id,
        file_group_id=file_group_id,
        folder_group_id=folder_group_id,
        dat_path=str(dat_file.resolve()),
        json_path=str(json_file.resolve()),
        json_metadata=meta,
        split="holdout_test",
    )


def discover_nrdump_files(
    nrdump_root: Union[str, Path],
) -> List[Tuple[Path, Path]]:
    """Discover all `NRdump/*/*_40ms.dat` files paired with matching `*_40ms.json`."""
    root = Path(nrdump_root)
    if not root.is_dir():
        raise FileNotFoundError(f"NRdump root directory not found: {root}")

    pairs: List[Tuple[Path, Path]] = []
    for dat_path in sorted(root.glob("*/*_40ms.dat")):
        json_path = dat_path.with_suffix(".json")
        if json_path.is_file():
            pairs.append((dat_path, json_path))
    return pairs


def load_nrdump_dataset(
    nrdump_root: Union[str, Path],
    *,
    dtype: Any = np.complex64,
    use_target_pci: bool = False,
    recompensate_sss_fo: bool = False,
) -> List[NRDumpCapture]:
    """Load all 40 ms NRdump captures under `nrdump_root` as Hold-out Test captures."""
    pairs = discover_nrdump_files(nrdump_root)
    return [
        load_nrdump_capture(
            dat_path,
            json_path,
            dtype=dtype,
            use_target_pci=use_target_pci,
            recompensate_sss_fo=recompensate_sss_fo,
        )
        for dat_path, json_path in pairs
    ]
