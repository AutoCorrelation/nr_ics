"""Parameter / FLOP accounting for the DL estimators and the classical baselines."""
import csv
import math

import torch
from torch import nn

from . import models as M


def _flops_conv(m, x, y):
    return int(y.numel() // y.shape[0] * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1])


def _macs_for(module, inp, out):
    if isinstance(module, nn.Conv2d):
        return _flops_conv(module, inp, out)
    if isinstance(module, nn.ConvTranspose2d):
        x = inp[0]
        return int(x.numel() // x.shape[0] * module.out_channels * module.kernel_size[0] * module.kernel_size[1])
    if isinstance(module, nn.Linear):
        return int(module.in_features * module.out_features)
    return 0


def profile_model(model: nn.Module, batch=None):
    """Returns (params, MACs per SSB, FLOPs per SSB = 2*MAC + elementwise ops)."""
    macs, elem = [0], [0]
    hooks = []

    def hook(module, inp, out):
        macs[0] += _macs_for(module, inp, out)
        if isinstance(module, (nn.ReLU, nn.BatchNorm2d)):
            elem[0] += int(out.numel() // out.shape[0]) * (2 if isinstance(module, nn.BatchNorm2d) else 1)

    for m in model.modules():
        hooks.append(m.register_forward_hook(hook))
    model.eval()
    lat = torch.complex(torch.randn(1, 60, 3), torch.randn(1, 60, 3))
    with torch.no_grad():
        model(lat, torch.zeros(1, dtype=torch.long))
    for h in hooks:
        h.remove()
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return params, macs[0], 2 * macs[0] + elem[0]


# Real-valued FLOPs per SSB (complex mult = 6, complex add = 2, FFT ~ 5 N log2 N).
def classical_flops():
    ls = 144 * 6
    interp = 3 * 240 * 6 + 240 * 6
    fir = 144 * (9 * 2 + 2)
    fft240 = 5 * 240 * math.log2(240)
    dft = 6 * fft240
    n_p, n_t = 144, 240 * 4
    cov_pp = n_p * n_p * 20
    cov_tp = n_t * n_p * 20
    solve = (8 / 3) * n_p ** 3
    apply = n_t * n_p * 8
    return {
        "LS + interpolation": ls + interp,
        "LS + FIR": ls + fir + interp,
        "DFT/IDFT": ls + interp + dft,
        "LMMSE (online covariance + solve)": int(ls + cov_pp + cov_tp + solve + n_p * n_p * 8 + apply),
        "LMMSE (precomputed weights)": int(ls + apply),
    }


def preprocessing_flops():
    """Normalization + blind phase/slope alignment + restore, per SSB."""
    return 144 * 8 + 144 * 12 + 960 * 8 + 960 * 6


def write_table(path):
    rows = []
    for key, (disp, mkey, _aware) in M.CONFIGS.items():
        p, macs, fl = profile_model(M.build(mkey))
        rows.append((disp, p, macs, fl + preprocessing_flops(), "model + preprocessing"))
    for name, fl in classical_flops().items():
        rows.append((name, 0, 0, int(fl), "analytical"))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Estimator", "Parameters", "MACs", "FLOPs", "Note"])
        w.writerows(rows)
    return rows
