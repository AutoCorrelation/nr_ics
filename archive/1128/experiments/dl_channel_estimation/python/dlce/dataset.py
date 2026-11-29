"""HDF5 I/O (MATLAB axis contract) and GPU augmentation for DL channel estimation.

MATLAB writes [240, 4, N] arrays; h5py reads them as (N, 4, 240). read_complex()
returns complex64 [N, 240, 4]; write_complex() performs the inverse mapping.
"""
import json
import math
from pathlib import Path

import h5py
import numpy as np
import torch

from . import preprocessing as pre
from . import ssb_geometry as geo


def read_complex(f, name: str) -> np.ndarray:
    re, im = f[name + "_real"][()], f[name + "_imag"][()]
    return (re + 1j * im).astype(np.complex64).transpose(0, 2, 1)


def write_complex(f, name: str, h: np.ndarray) -> None:
    h = np.asarray(h).transpose(0, 2, 1)  # [N, 4, 240] <-> MATLAB [240, 4, N]
    f.create_dataset(name + "_real", data=h.real.astype(np.float32))
    f.create_dataset(name + "_imag", data=h.imag.astype(np.float32))


def read_vec(f, name: str) -> np.ndarray:
    return np.asarray(f[name][()]).ravel()


def load_channels(path):
    with h5py.File(path, "r") as f:
        h = read_complex(f, "/h")
        num_train = int(read_vec(f, "/num_train")[0])
    return h[:num_train], h[num_train:]


def load_dump_profile(path) -> dict:
    defaults = {"gain_lo": 1.0, "gain_hi": 65.0}
    try:
        prof = json.loads(Path(path).read_text(encoding="utf-8"))
        return {"gain_lo": 1.0, "gain_hi": max(65.0, 1.2 * float(prof["RMSH"]["max"])),
                "profile": prof}
    except (OSError, KeyError, ValueError):
        return defaults


def adc_clip(y: torch.Tensor, ratio: torch.Tensor) -> torch.Tensor:
    """Clip I/Q of the time-domain version of a [b,240,4] grid to a clipped-sample ratio."""
    b = y.shape[0]
    spec = torch.zeros(b, geo.NSYM, 1024, dtype=y.dtype, device=y.device)
    spec[:, :, 392:632] = y.permute(0, 2, 1)
    x = torch.fft.ifft(spec, dim=2, norm="ortho")
    mag = torch.cat([x.real, x.imag], dim=2).abs().reshape(b, -1)
    k = ((1 - ratio) * mag.shape[1]).long().clamp(1, mag.shape[1]) - 1
    thr = mag.sort(dim=1).values.gather(1, k[:, None])[:, :, None]
    xc = torch.complex(torch.maximum(torch.minimum(x.real, thr), -thr),
                       torch.maximum(torch.minimum(x.imag, thr), -thr))
    return torch.fft.fft(xc, dim=2, norm="ortho")[:, :, 392:632].permute(0, 2, 1)


class Augmenter:
    """Turns clean 240x4 channels into noisy dump-like (or standard) pilot observations."""

    def __init__(self, aware: bool, gain_range=(1.0, 65.0), snr_range=(-15.0, 25.0)):
        self.aware, self.gain_range, self.snr_range = aware, gain_range, snr_range

    def __call__(self, h: torch.Tensor, gen: torch.Generator):
        dev, b = h.device, h.shape[0]
        u = lambda *s: torch.rand(*s, device=dev, generator=gen)
        n = lambda *s: torch.randn(*s, device=dev, generator=gen)
        v = torch.randint(0, 4, (b,), device=dev, generator=gen)
        snr_db = self.snr_range[0] + (self.snr_range[1] - self.snr_range[0]) * u(b)
        zeros = torch.zeros(b, device=dev)
        g, dphi, theta, tau, clip_ratio = torch.ones(b, device=dev), zeros, zeros, zeros, zeros
        if self.aware:
            wrap = (u(b) < 0.75).float()
            dphi = wrap * math.pi * (2 * u(b) - 1) + (1 - wrap) * 0.15 * n(b)
            theta = math.pi * (2 * u(b) - 1)
            wide = (u(b) < 0.30).float()
            tau = (1 - wide) * 5 * (2 * u(b) - 1) + wide * 12 * (2 * u(b) - 1)
            lo, hi = math.log(self.gain_range[0]), math.log(self.gain_range[1])
            g = torch.exp(lo + (hi - lo) * u(b))
            clip_ratio = (u(b) < 0.25).float() * torch.exp(math.log(5e-4) + (math.log(3e-2) - math.log(5e-4)) * u(b))
        k = torch.arange(geo.NSC, device=dev, dtype=torch.float32)
        l = torch.arange(geo.NSYM, device=dev, dtype=torch.float32) - 1.0
        phase = (theta[:, None, None] + dphi[:, None, None] * l[None, None, :]
                 - 2 * math.pi * tau[:, None, None] * k[None, :, None] / 1024.0)
        h_eff = g[:, None, None] * h * torch.exp(1j * phase)
        snr_lin = 10 ** (snr_db / 10)
        sigma = (g / torch.sqrt(snr_lin) / math.sqrt(2))[:, None, None]
        noise = torch.complex(n(b, geo.NSC, geo.NSYM), n(b, geo.NSC, geo.NSYM)) * sigma
        sym = torch.complex(torch.sign(n(b, geo.NSC, geo.NSYM)), torch.sign(n(b, geo.NSC, geo.NSYM))) / math.sqrt(2)
        y = h_eff * sym + noise
        sel = clip_ratio > 0
        if sel.any():
            y[sel] = adc_clip(y[sel], clip_ratio[sel])
        ls_full = y / sym
        lattice = pre.lattice_from_full(ls_full, v)
        return lattice, v, h_eff, snr_db


def make_example(h, aug: Augmenter, gen):
    """Returns (aligned lattice, v, aligned target, state, snr_db)."""
    lattice, v, h_eff, snr_db = aug(h, gen)
    state = pre.estimate_state(lattice, aug.aware)
    lat_al = pre.align_lattice(lattice, state, v)
    tgt_al = pre.align_full(h_eff, state)
    return lat_al, v, tgt_al, state, snr_db
