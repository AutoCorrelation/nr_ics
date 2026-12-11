"""Read-only Real NRdump PBCH Decision-Directed Reference NMSE (DD-NMSE) evaluator.

Provides:
- ``compute_pbch_dd_nmse_db``: Re-encodes exact 3GPP TS 38.212/38.211 PBCH QPSK
  symbols from decoded MIB/SFN/HRF payloads and computes Decision-Directed
  reference NMSE (dB) over the 432 PBCH data REs.
- ``evaluate_nrdump_dd_nmse``: Evaluates channel estimators on read-only USRP B210
  ``NRdump`` 40 ms captures (2 x 20 ms windows per capture) with shared OAI Pre-CE
  synchronization, reporting per-window rows, overall summary, and per-operator
  breakdown (``LGU``, ``SKT``, ``KT``).
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.baselines.ls import estimate_noise_variance_blind
from src.data.nrdump import (
    build_sync_config_from_json,
    discover_nrdump_files,
    load_nrdump_capture,
)
from src.eval.evaluator import EstimatorFn
from src.eval.metrics import decode_pbch_with_ce
from src.standard.bch import bch_encode, pbch_decode, pbch_encode
from src.standard.sequences import (
    SSB_NUM_SUBCARRIERS,
    SSB_NUM_SYMBOLS,
    pbch_indices,
)

_EPS: float = 1e-12


def _validate_ssb_grid(grid: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(grid, dtype=np.complex128)
    expected = (SSB_NUM_SUBCARRIERS, SSB_NUM_SYMBOLS)
    if arr.shape != expected:
        raise ValueError(f"{name} must have shape {expected}, got {arr.shape}")
    return arr


def _normalize_operator(raw_operator: str, file_stem: str) -> str:
    """Normalize operator string to uppercase ``LGU``, ``SKT``, or ``KT``."""
    op = raw_operator.strip().upper()
    if "LGU" in op or "LG U" in op or op == "LG":
        return "LGU"
    if "SKT" in op or "SK TELECOM" in op or "SKTELECOM" in op or op.startswith("SK "):
        return "SKT"
    if op == "KT" or op.startswith("KT "):
        return "KT"

    stem = file_stem.strip().upper()
    if stem.startswith("LGU"):
        return "LGU"
    if stem.startswith("SKT"):
        return "SKT"
    if stem.startswith("KT"):
        return "KT"
    return op if op else "UNKNOWN"


def _extract_idx_offset(
    rx_grid: np.ndarray,
    h_est: np.ndarray,
    pci: int,
    ssb_index: int,
    noise_var: float,
    l_max: int,
    list_size: int = 8,
) -> int:
    """Recover ``idx_offset`` (k_SSB MSB or i_SSB MSBs) from decoded PBCH payload bits."""
    k_pbch, l_pbch = pbch_indices(pci)
    y_pbch = rx_grid[k_pbch, l_pbch]
    h_pbch = h_est[k_pbch, l_pbch]

    nv = max(float(noise_var), _EPS)
    h_pow = np.abs(h_pbch) ** 2
    eq_symbols = (np.conj(h_pbch) * y_pbch) / (h_pow + nv)
    nv_eff = nv / np.maximum(h_pow, _EPS)

    v = (int(ssb_index) % 4) if int(l_max) == 4 else (int(ssb_index) % 8)
    dec = pbch_decode(
        rx_symbols=eq_symbols,
        pci=int(pci),
        v=v,
        l_max=int(l_max),
        noise_var=nv_eff,
        list_size=int(list_size),
    )
    if int(l_max) == 64:
        return (
            (int(dec.idx_bits[0]) << 5)
            | (int(dec.idx_bits[1]) << 4)
            | (int(dec.idx_bits[2]) << 3)
        )
    return int(dec.idx_bits[0]) << 4


def _finite_mean(values: list[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return float("nan")
    return float(np.mean(finite))


def _finite_median(values: list[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return float("nan")
    return float(np.median(finite))


def compute_pbch_dd_nmse_db(
    rx_grid: np.ndarray,
    h_est: np.ndarray,
    pci: int,
    ssb_index: int,
    mib_bits: np.ndarray,
    sfn: int,
    hrf: int,
    l_max: int = 8,
    idx_offset: int = 0,
) -> float:
    """Compute PBCH Decision-Directed Reference NMSE (dB) over the 432 PBCH REs.

    Re-encodes the exact transmitted 432 QPSK PBCH symbols ``x_pbch`` from the
    CRC-verified BCH payload using 3GPP TS 38.212 / TS 38.211, forms the
    unbiased decision-directed channel observation ``h_dd = rx_pbch / x_pbch``,
    and returns ``10 * log10(sum(|h_est - h_dd|^2) / sum(|h_dd|^2))``.
    """
    rx = _validate_ssb_grid(rx_grid, "rx_grid")
    he = _validate_ssb_grid(h_est, "h_est")

    pci_int = int(pci)
    l_max_int = int(l_max)
    v = (int(ssb_index) % 4) if l_max_int == 4 else (int(ssb_index) % 8)

    bch_cw = bch_encode(
        mib=mib_bits,
        sfn=int(sfn),
        hrf=int(hrf),
        l_max=l_max_int,
        idx_offset=int(idx_offset),
        pci=pci_int,
    )
    x_pbch = pbch_encode(bch_cw, pci=pci_int, v=v)

    k_pbch, l_pbch = pbch_indices(pci_int)
    h_dd = rx[k_pbch, l_pbch] / x_pbch
    h_pred = he[k_pbch, l_pbch]

    num = float(np.sum(np.abs(h_pred - h_dd) ** 2))
    den = float(np.sum(np.abs(h_dd) ** 2))
    dd_nmse_lin = num / max(den, _EPS)
    return float(10.0 * math.log10(max(dd_nmse_lin, _EPS)))


def evaluate_nrdump_dd_nmse(
    estimators: Mapping[str, EstimatorFn],
    nrdump_root: str | Path = "NRdump",
    max_captures: int | None = None,
    *,
    list_size: int = 8,
) -> dict[str, Any]:
    """Evaluate channel estimators on read-only NRdump captures using PBCH DD-NMSE.

    Discovers 40 ms captures under ``nrdump_root``, extracts 2 x 20 ms windows per
    capture with shared OAI Pre-CE synchronization, decodes PBCH via MMSE + Polar
    SCL + CRC-24C, and computes ``DD-NMSE`` on CRC-passing windows.

    Returns
    -------
    dict[str, Any]
        Dictionary with keys ``summary``, ``by_operator``, and ``rows``.
    """
    pairs = discover_nrdump_files(nrdump_root)
    if max_captures is not None:
        if max_captures < 0:
            raise ValueError(f"max_captures must be >= 0, got {max_captures}")
        pairs = pairs[:max_captures]

    rows: list[dict[str, Any]] = []

    for dat_path, json_path in pairs:
        cap = load_nrdump_capture(dat_path, json_path, dtype=np.complex128)
        sync_cfg = build_sync_config_from_json(cap.json_metadata, use_target_pci=False)
        l_max = int(sync_cfg.Lmax)
        operator = _normalize_operator(cap.operator, dat_path.stem)
        folder = cap.folder

        for win_idx, win in enumerate(cap.windows):
            rx_grid = cap.ssb_grids[win_idx]
            detected = bool(win.success and win.pci >= 0 and win.ssb_index >= 0)
            nv_est = (
                estimate_noise_variance_blind(rx_grid, win.pci, win.ssb_index)
                if detected
                else float("nan")
            )

            for est_name, est_fn in estimators.items():
                if detected:
                    meta: dict[str, Any] = {
                        "pci": int(win.pci),
                        "ssb_index": int(win.ssb_index),
                        "nv_est": nv_est,
                        "l_max": l_max,
                        "cfo_hz": float(win.cfo_hz),
                        "file_id": cap.file_id,
                        "folder": folder,
                        "operator": operator,
                        "window_index": win_idx,
                        "rx_bursts": cap.ssb_grids,
                    }
                    h_est = np.asarray(est_fn(rx_grid, meta), dtype=np.complex128)
                    dec = decode_pbch_with_ce(
                        rx_grid=rx_grid,
                        h_est=h_est,
                        pci=int(win.pci),
                        ssb_index=int(win.ssb_index),
                        noise_var=nv_est,
                        l_max=l_max,
                        list_size=list_size,
                    )
                    crc_ok = bool(dec["crc_ok"])
                    evm_pct = float(dec["evm_percent"])
                    if crc_ok:
                        idx_offset = _extract_idx_offset(
                            rx_grid=rx_grid,
                            h_est=h_est,
                            pci=int(win.pci),
                            ssb_index=int(win.ssb_index),
                            noise_var=nv_est,
                            l_max=l_max,
                            list_size=list_size,
                        )
                        dd_nmse_db = compute_pbch_dd_nmse_db(
                            rx_grid=rx_grid,
                            h_est=h_est,
                            pci=int(win.pci),
                            ssb_index=int(win.ssb_index),
                            mib_bits=dec["mib"],
                            sfn=int(dec["sfn_lsb"]),
                            hrf=int(dec["hrf"]),
                            l_max=l_max,
                            idx_offset=idx_offset,
                        )
                    else:
                        dd_nmse_db = float("nan")
                else:
                    crc_ok = False
                    evm_pct = float("nan")
                    dd_nmse_db = float("nan")

                rows.append(
                    {
                        "estimator": est_name,
                        "folder": folder,
                        "operator": operator,
                        "window_idx": win_idx,
                        "pci": int(win.pci),
                        "ssb_index": int(win.ssb_index),
                        "detected": detected,
                        "crc_ok": crc_ok,
                        "evm_pct": evm_pct,
                        "dd_nmse_db": dd_nmse_db,
                    }
                )

    rows_by_est: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rows_by_est[str(row["estimator"])].append(row)

    summary: dict[str, dict[str, Any]] = {}
    by_operator: dict[str, dict[str, dict[str, Any]]] = {}

    for est_name in estimators:
        est_rows = rows_by_est.get(est_name, [])
        n_win = len(est_rows)
        n_det = sum(1 for r in est_rows if r["detected"])
        n_crc = sum(1 for r in est_rows if r["crc_ok"])
        summary[est_name] = {
            "n_windows": n_win,
            "n_detected": n_det,
            "n_crc_pass": n_crc,
            "crc_pass_pct": (100.0 * n_crc / n_win) if n_win > 0 else float("nan"),
            "mean_evm_pct": _finite_mean([float(r["evm_pct"]) for r in est_rows]),
            "mean_dd_nmse_db": _finite_mean([float(r["dd_nmse_db"]) for r in est_rows]),
            "median_dd_nmse_db": _finite_median([float(r["dd_nmse_db"]) for r in est_rows]),
        }

        op_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in est_rows:
            op_groups[str(r["operator"])].append(r)

        by_operator[est_name] = {}
        for op_name, op_rows in sorted(op_groups.items()):
            op_n = len(op_rows)
            op_crc = sum(1 for r in op_rows if r["crc_ok"])
            by_operator[est_name][op_name] = {
                "n_windows": op_n,
                "n_crc_pass": op_crc,
                "mean_evm_pct": _finite_mean([float(r["evm_pct"]) for r in op_rows]),
                "mean_dd_nmse_db": _finite_mean([float(r["dd_nmse_db"]) for r in op_rows]),
            }

    return {
        "summary": summary,
        "by_operator": by_operator,
        "rows": rows,
    }


__all__ = [
    "compute_pbch_dd_nmse_db",
    "evaluate_nrdump_dd_nmse",
]
