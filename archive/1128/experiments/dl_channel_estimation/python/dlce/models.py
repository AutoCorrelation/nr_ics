"""Baseline DL channel estimators from the guide (ReEsNet, Ye DNN, light DnCNN).

All models map normalized/aligned DM-RS pilots to a [B, 2, 240, 4] real/imag map.
Frequency cropping of the upsampled maps depends on the DM-RS shift v so the
networks stay equivariant to the PCI mod 4 pilot offset.
"""
import torch
from torch import nn

from . import ssb_geometry as geo


def _to_real(lattice: torch.Tensor) -> torch.Tensor:
    return torch.stack([lattice.real, lattice.imag], dim=1)  # [B, 2, 60, 3]


def _to_complex(x: torch.Tensor) -> torch.Tensor:
    return torch.complex(x[:, 0], x[:, 1])  # [B, 240, 4]


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.ReLU(inplace=True),
                                  nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


class ReEsNet(nn.Module):
    """ResBlock backbone on the 60x3 pilot lattice + transposed-conv upsampling."""

    def __init__(self, channels: int = 24, num_blocks: int = 4):
        super().__init__()
        self.head = nn.Conv2d(2, channels, 3, padding=1)
        self.blocks = nn.Sequential(*[ResBlock(channels) for _ in range(num_blocks)])
        self.tail = nn.Conv2d(channels, channels, 3, padding=1)
        self.up = nn.ConvTranspose2d(channels, channels, kernel_size=(7, 2), stride=(4, 1))
        self.out = nn.Conv2d(channels, 2, 3, padding=1)

    def forward(self, lattice, v):
        x = self.head(_to_real(lattice))
        x = x + self.tail(self.blocks(x))  # global residual connection
        up = self.up(x)  # [B, C, 243, 4]
        y = self.out(up)
        return _to_complex(geo.slice_equivariant(y, v))


class YeDNN(nn.Module):
    """MLP 288-500-250-120-1944 on the 144 valid pilots (Ye et al., 2018)."""

    def __init__(self, hidden=(500, 250, 120)):
        super().__init__()
        dims = [2 * 144, *hidden]
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU(inplace=True)]
        layers.append(nn.Linear(dims[-1], 243 * geo.NSYM * 2))
        self.net = nn.Sequential(*layers)
        order = geo.pilot_order()
        self.register_buffer("m_idx", torch.as_tensor(order[:, 0]), persistent=False)
        self.register_buffer("t_idx", torch.as_tensor(order[:, 1]), persistent=False)

    def forward(self, lattice, v):
        pil = lattice[:, self.m_idx, self.t_idx]  # [B, 144]
        x = torch.cat([pil.real, pil.imag], dim=1)
        y = self.net(x).view(-1, 2, 243, geo.NSYM)
        return _to_complex(geo.slice_equivariant(y, v))


class LightDnCNN(nn.Module):
    """2D linear interpolation followed by a 6-layer residual-noise DnCNN."""

    def __init__(self, channels: int = 32, num_layers: int = 6):
        super().__init__()
        layers = [nn.Conv2d(2, channels, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(num_layers - 2):
            layers += [nn.Conv2d(channels, channels, 3, padding=1), nn.BatchNorm2d(channels),
                       nn.ReLU(inplace=True)]
        layers.append(nn.Conv2d(channels, 2, 3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, lattice, v):
        coarse = geo.ls_linear_interp_2d(lattice, v)  # [B, 240, 4] complex
        x = torch.stack([coarse.real, coarse.imag], dim=1)
        noise = self.net(x)
        return _to_complex(x - noise)


MODELS = {"reesnet": ReEsNet, "dnn": YeDNN, "lightdncnn": LightDnCNN}


def build(name: str) -> nn.Module:
    return MODELS[name]()


# (display name, model key, dump-aware?)
CONFIGS = {
    "reesnet_aware": ("ReEsNet (Dump-Aware)", "reesnet", True),
    "dnn_aware": ("DNN (Dump-Aware)", "dnn", True),
    "lightdncnn_aware": ("LightDnCNN (Dump-Aware)", "lightdncnn", True),
    "reesnet_unaware": ("ReEsNet (Dump-Unaware)", "reesnet", False),
}
