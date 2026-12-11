"""Scale-equivariant normalization and blind phase/slope alignment of DM-RS LS pilots."""
import math

import numpy as np
import torch

from . import ssb_geometry as geo

COHERENCE_GATE = 0.15
MAX_SLOPE = 2 * math.pi * 72 / 1024  # one normal CP of timing uncertainty, rad / subcarrier
EPS = 1e-12


def extract_pilot_lattice(rx: torch.Tensor, ref: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """LS pilots on the 60x3 lattice. rx complex [B,240,4]; ref complex [B,144]; v long [B]."""
    order = torch.as_tensor(geo.pilot_order(), device=rx.device)
    m, t = order[:, 0], order[:, 1]
    k = 4 * m[None, :] + v[:, None]  # [B, 144]
    bidx = torch.arange(rx.shape[0], device=rx.device)[:, None]
    ls = rx[bidx, k, (t + 1)[None, :]] / ref
    lat = torch.zeros(rx.shape[0], geo.NM, geo.NT, dtype=rx.dtype, device=rx.device)
    lat[:, m, t] = ls
    return lat


def lattice_from_full(h: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Sample a full [B,240,4] grid at the pilot positions of each sample's shift v."""
    order = torch.as_tensor(geo.pilot_order(), device=h.device)
    m, t = order[:, 0], order[:, 1]
    k = 4 * m[None, :] + v[:, None]
    bidx = torch.arange(h.shape[0], device=h.device)[:, None]
    lat = torch.zeros(h.shape[0], geo.NM, geo.NT, dtype=h.dtype, device=h.device)
    lat[:, m, t] = h[bidx, k, (t + 1)[None, :]]
    return lat


def _phase_ramps(omega, dphi, v_unused=None, device=None):
    k = torch.arange(geo.NSC, device=device, dtype=torch.float32) - 120.5
    l = torch.arange(geo.NSYM, device=device, dtype=torch.float32) - 1.0  # l - 2 for l = 1..4
    return omega[:, None, None] * k[None, :, None] + dphi[:, None, None] * l[None, None, :]


def estimate_state(lattice: torch.Tensor, enable_align: bool = True):
    """Blind (scale, inter-symbol phase step, frequency slope) from noisy LS pilots."""
    mask = torch.as_tensor(geo.lattice_mask(), device=lattice.device)
    maskf = mask.float()
    power = (lattice.abs() ** 2 * maskf).sum((1, 2)) / maskf.sum()
    s = torch.sqrt(power + EPS)
    b = lattice.shape[0]
    zeros = torch.zeros(b, device=lattice.device)
    if not enable_align:
        return {"s": s, "dphi": zeros, "omega": zeros}
    pair_t = (mask[:, 0] & mask[:, 1]).float()[None, :]
    pt1 = lattice[:, :, 1] * lattice[:, :, 0].conj() * pair_t
    pair_t2 = (mask[:, 1] & mask[:, 2]).float()[None, :]
    pt2 = lattice[:, :, 2] * lattice[:, :, 1].conj() * pair_t2
    ct = (pt1 + pt2).sum(1)
    rho_t = ct.abs() / ((pt1.abs() + pt2.abs()).sum(1) + EPS)
    dphi = torch.where(rho_t >= COHERENCE_GATE, torch.angle(ct), zeros)
    pair_f = (mask[1:] & mask[:-1]).float()[None, :, :]
    pf = lattice[:, 1:, :] * lattice[:, :-1, :].conj() * pair_f
    cf = pf.sum((1, 2))
    rho_f = cf.abs() / (pf.abs().sum((1, 2)) + EPS)
    omega = torch.where(rho_f >= COHERENCE_GATE, torch.angle(cf) / 4.0, zeros)
    omega = omega.clamp(-MAX_SLOPE, MAX_SLOPE)
    return {"s": s, "dphi": dphi, "omega": omega}


def align_lattice(lattice: torch.Tensor, state, v: torch.Tensor) -> torch.Tensor:
    order = torch.as_tensor(geo.pilot_order(), device=lattice.device)
    m, t = order[:, 0], order[:, 1]
    k = (4 * m[None, :] + v[:, None]).float() - 120.5  # [B,144]
    phase = state["omega"][:, None] * k + state["dphi"][:, None] * t[None, :].float()
    out = torch.zeros_like(lattice)
    out[:, m, t] = lattice[:, m, t] * torch.exp(-1j * phase) / state["s"][:, None]
    return out


def align_full(h: torch.Tensor, state) -> torch.Tensor:
    ramp = _phase_ramps(state["omega"], state["dphi"], device=h.device)
    return h * torch.exp(-1j * ramp) / state["s"][:, None, None]


def restore_channel(h_al: torch.Tensor, state) -> torch.Tensor:
    ramp = _phase_ramps(state["omega"], state["dphi"], device=h_al.device)
    return h_al * torch.exp(1j * ramp) * state["s"][:, None, None]


def prepare(rx: torch.Tensor, pci: np.ndarray, ibar: np.ndarray, enable_align: bool):
    """rx complex [B,240,4] -> (aligned lattice, v, state)."""
    ref = torch.as_tensor(geo.dmrs_reference_batch(pci, ibar), dtype=rx.dtype, device=rx.device)
    v = torch.as_tensor(np.asarray(pci) % 4, dtype=torch.long, device=rx.device)
    lat = extract_pilot_lattice(rx, ref, v)
    state = estimate_state(lat, enable_align)
    return align_lattice(lat, state, v), v, state
