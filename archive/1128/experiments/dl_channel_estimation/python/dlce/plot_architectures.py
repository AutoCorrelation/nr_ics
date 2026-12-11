"""Generate a clean overview diagram of the 3 DL channel estimation architectures.

Saves fig0_model_architectures.png into results/dl_channel_estimation/run_01/figures/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def _box(ax, x, y, w, h, title, subtitle="", fc="#eef4fb", ec="#2b5b84", lw=1.4,
         title_fs=8.5, sub_fs=7.2, bold=True):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold" if bold else "normal", color="#111111", zorder=4)
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                fontsize=sub_fs, color="#333333", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold" if bold else "normal", color="#111111", zorder=4)


def _arrow(ax, x0, y0, x1, y1, color="#444444", lw=1.3, style="-|>", rad=0.0):
    conn = f"arc3,rad={rad}" if rad != 0.0 else "arc3,rad=0"
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=0, shrinkB=0,
                        connectionstyle=conn),
        zorder=2
    )


def make_architecture_figure(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(17.5, 10.5), dpi=200)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title
    ax.text(0.5, 0.968,
            "5G NR SSB Channel Estimation: Pre/Post-Processing & DL Model Architectures",
            ha="center", va="center", fontsize=15, fontweight="bold", color="#111111")
    ax.text(0.5, 0.938,
            "All models take raw DM-RS LS pilots (before interpolation) and directly output the full [240 x 4] SSB channel grid",
            ha="center", va="center", fontsize=10, color="#444444")

    # =========================================================================
    # Top Banner: Shared Pre-processing -> Branch -> Shared Post-processing
    # =========================================================================
    band = FancyBboxPatch((0.02, 0.785), 0.96, 0.132,
                          boxstyle="round,pad=0.0,rounding_size=0.014",
                          facecolor="#f8f9fa", edgecolor="#adb5bd", linewidth=1.2, zorder=1)
    ax.add_patch(band)
    ax.text(0.032, 0.899, "Shared Pre-Processing (Before Models) & Post-Processing (After Models)",
            ha="left", va="center", fontsize=9.5, fontweight="bold", color="#212529")

    y_top, h_top = 0.800, 0.080
    _box(ax, 0.032, y_top, 0.145, h_top, "Received SSB Grid", "rx [B, 240, 4] complex",
         fc="#e9ecef", ec="#495057")
    _box(ax, 0.200, y_top, 0.170, h_top, "1. DM-RS LS Extraction", "144 pilots -> [B, 60, 3]\n(36 SSS slots = 0)",
         fc="#e7f5ff", ec="#1971c2")
    _box(ax, 0.393, y_top, 0.185, h_top, "2. Blind Alignment", "Estimate (s, dphi, omega)\nDerotate & normalize by s",
         fc="#e7f5ff", ec="#1971c2")
    _box(ax, 0.605, y_top, 0.115, h_top, "Model Forward", "Produces aligned\nh_al [B, 240, 4]",
         fc="#fff3bf", ec="#e67700")
    _box(ax, 0.745, y_top, 0.125, h_top, "3. Restore Channel", "* s * exp(+j*ramp)\n-> H_hat [B, 240, 4]",
         fc="#e6fcf5", ec="#099268")
    _box(ax, 0.892, y_top, 0.076, h_top, "PBCH EQ", "432 data REs\n(no post-interp)",
         fc="#e9ecef", ec="#495057")

    _arrow(ax, 0.177, y_top + h_top / 2, 0.200, y_top + h_top / 2)
    _arrow(ax, 0.370, y_top + h_top / 2, 0.393, y_top + h_top / 2)
    _arrow(ax, 0.578, y_top + h_top / 2, 0.605, y_top + h_top / 2)
    _arrow(ax, 0.720, y_top + h_top / 2, 0.745, y_top + h_top / 2)
    _arrow(ax, 0.870, y_top + h_top / 2, 0.892, y_top + h_top / 2)

    # =========================================================================
    # Row 1: YeDNN (MLP)
    # =========================================================================
    r1_y, r1_h = 0.555, 0.210
    p1 = FancyBboxPatch((0.02, r1_y), 0.96, r1_h,
                        boxstyle="round,pad=0.0,rounding_size=0.014",
                        facecolor="#fffaf0", edgecolor="#e8590c", linewidth=1.5, zorder=1)
    ax.add_patch(p1)
    ax.text(0.032, r1_y + r1_h - 0.024,
            "1) YeDNN (MLP, Dump-Aware)   |   535,094 params   |   532,280 MACs   |   1,081,750 FLOPs / SSB   |   OAI C-port Target",
            ha="left", va="center", fontsize=10, fontweight="bold", color="#d9480f")

    by, bh = r1_y + 0.048, 0.105
    _box(ax, 0.035, by, 0.115, bh, "Valid Pilots Only", "144 pilots (no zeros)\nConcat Re/Im -> [B, 288]",
         fc="#ffe8cc", ec="#d9480f")
    _box(ax, 0.172, by, 0.105, bh, "Linear + ReLU", "288 -> 500\n[B, 500]",
         fc="#fff4e6", ec="#e8590c")
    _box(ax, 0.299, by, 0.105, bh, "Linear + ReLU", "500 -> 250\n[B, 250]",
         fc="#fff4e6", ec="#e8590c")
    _box(ax, 0.426, by, 0.105, bh, "Linear + ReLU", "250 -> 120\n[B, 120]",
         fc="#fff4e6", ec="#e8590c")
    _box(ax, 0.553, by, 0.125, bh, "Linear (No Act)", "120 -> 1944\nReshape [B, 2, 243, 4]",
         fc="#fff4e6", ec="#e8590c")
    _box(ax, 0.700, by, 0.135, bh, "Equivariant Slice", "Crop [3-v : 3-v+240]\n(v = PCI mod 4)",
         fc="#f3f0ff", ec="#7048e8")
    _box(ax, 0.857, by, 0.108, bh, "Aligned Full CSI", "h_al [B, 240, 4]\ncomplex",
         fc="#e6fcf5", ec="#099268")

    for x0, x1 in [(0.150, 0.172), (0.277, 0.299), (0.404, 0.426),
                   (0.531, 0.553), (0.678, 0.700), (0.835, 0.857)]:
        _arrow(ax, x0, by + bh / 2, x1, by + bh / 2, color="#d9480f")

    ax.text(0.50, r1_y + 0.020,
            "No interpolation anywhere inside YeDNN; directly regresses all 243x4 REs (including PBCH, PSS, SSS) from 144 pilots.",
            ha="center", va="center", fontsize=8, style="italic", color="#555555")

    # =========================================================================
    # Row 2: ReEsNet (ResBlock CNN)
    # =========================================================================
    r2_y, r2_h = 0.290, 0.245
    p2 = FancyBboxPatch((0.02, r2_y), 0.96, r2_h,
                        boxstyle="round,pad=0.0,rounding_size=0.014",
                        facecolor="#fff5f5", edgecolor="#c92a2a", linewidth=1.5, zorder=1)
    ax.add_patch(p2)
    ax.text(0.032, r2_y + r2_h - 0.022,
            "2) ReEsNet (ResBlock CNN, Aware & Unaware)   |   55,850 params   |   10,347,264 MACs   |   20,728,128 FLOPs / SSB",
            ha="left", va="center", fontsize=10, fontweight="bold", color="#c92a2a")

    by2, bh2 = r2_y + 0.044, 0.100
    _box(ax, 0.035, by2, 0.110, bh2, "Lattice Tensor", "[B, 2, 60, 3]\n(36 SSS slots = 0)",
         fc="#ffe3e3", ec="#c92a2a")
    _box(ax, 0.165, by2, 0.110, bh2, "Head Conv2d", "2->24, k=3x3, p=1\n[B, 24, 60, 3]",
         fc="#fff0f6", ec="#c92a2a")
    _box(ax, 0.295, by2, 0.145, bh2, "4 x ResBlock (24ch)", "Conv3x3->ReLU->Conv3x3\n+ local skip",
         fc="#ffc9c9", ec="#c92a2a")
    _box(ax, 0.460, by2, 0.115, bh2, "Tail Conv2d + Sum", "24->24, k=3x3, p=1\n+ Global Skip",
         fc="#fff0f6", ec="#c92a2a")
    _box(ax, 0.595, by2, 0.130, bh2, "ConvTranspose2d", "k=(7,2), stride=(4,1)\n[B, 24, 243, 4]",
         fc="#ffe8cc", ec="#d9480f")
    _box(ax, 0.745, by2, 0.110, bh2, "Out + Slice(v)", "Conv3x3 (24->2)\nCrop -> [240, 4]",
         fc="#f3f0ff", ec="#7048e8")
    _box(ax, 0.873, by2, 0.092, bh2, "Aligned Full", "h_al [B, 240, 4]\ncomplex",
         fc="#e6fcf5", ec="#099268")

    for x0, x1 in [(0.145, 0.165), (0.275, 0.295), (0.440, 0.460),
                   (0.575, 0.595), (0.725, 0.745), (0.855, 0.873)]:
        _arrow(ax, x0, by2 + bh2 / 2, x1, by2 + bh2 / 2, color="#c92a2a")

    # Orthogonal global residual skip from Head output to Tail+Sum
    sy2 = by2 + bh2 + 0.026
    ax.plot([0.220, 0.220, 0.518, 0.518], [by2 + bh2, sy2, sy2, by2 + bh2 + 0.008],
            color="#a61e4d", lw=1.5, zorder=2)
    _arrow(ax, 0.518, by2 + bh2 + 0.012, 0.518, by2 + bh2, color="#a61e4d", lw=1.5)
    ax.text(0.369, sy2 + 0.013, "Global Residual Skip [B, 24, 60, 3]",
            ha="center", va="center", fontsize=7.8, fontweight="bold", color="#a61e4d")

    ax.text(0.50, r2_y + 0.018,
            "No fixed interpolation; ConvTranspose2d learns 60x3 -> 243x4 upsampling, then slice_equivariant keeps v = PCI mod 4 shift alignment.",
            ha="center", va="center", fontsize=8, style="italic", color="#555555")

    # =========================================================================
    # Row 3: LightDnCNN (Residual Noise Subtraction)
    # =========================================================================
    r3_y, r3_h = 0.025, 0.245
    p3 = FancyBboxPatch((0.02, r3_y), 0.96, r3_h,
                        boxstyle="round,pad=0.0,rounding_size=0.014",
                        facecolor="#f3faf3", edgecolor="#2b8a3e", linewidth=1.5, zorder=1)
    ax.add_patch(p3)
    ax.text(0.032, r3_y + r3_h - 0.022,
            "3) LightDnCNN (2D Linear Interp + Residual Denoiser, Dump-Aware)   |   38,434 params   |   36,495,360 MACs   |   73,406,400 FLOPs / SSB",
            ha="left", va="center", fontsize=10, fontweight="bold", color="#2b8a3e")

    by3, bh3 = r3_y + 0.044, 0.100
    _box(ax, 0.035, by3, 0.105, bh3, "Lattice Input", "[B, 60, 3] complex\n+ shift v",
         fc="#d3f9d8", ec="#2b8a3e")
    _box(ax, 0.160, by3, 0.165, bh3, "ls_linear_interp_2d", "Freq interp + SSS bridge\nTime extrap 2H2-H3 -> [2,240,4]",
         fc="#fff3bf", ec="#e67700")
    _box(ax, 0.348, by3, 0.120, bh3, "Conv2d + ReLU", "2->32, k=3x3, p=1\n[B, 32, 240, 4]",
         fc="#ebfbee", ec="#2b8a3e")
    _box(ax, 0.488, by3, 0.145, bh3, "4 x (Conv + BN + ReLU)", "32->32, k=3x3, p=1\n[B, 32, 240, 4]",
         fc="#d3f9d8", ec="#2b8a3e")
    _box(ax, 0.653, by3, 0.115, bh3, "Out Conv2d", "32->2, k=3x3, p=1\nPredicted Noise",
         fc="#ebfbee", ec="#2b8a3e")
    _box(ax, 0.788, by3, 0.085, bh3, "Subtract", "Coarse - Noise\n[B, 2, 240, 4]",
         fc="#fff3bf", ec="#e67700")
    _box(ax, 0.890, by3, 0.075, bh3, "Aligned Full", "h_al [240, 4]\ncomplex",
         fc="#e6fcf5", ec="#099268")

    for x0, x1 in [(0.140, 0.160), (0.325, 0.348), (0.468, 0.488),
                   (0.633, 0.653), (0.768, 0.788), (0.873, 0.890)]:
        _arrow(ax, x0, by3 + bh3 / 2, x1, by3 + bh3 / 2, color="#2b8a3e")

    # Orthogonal coarse skip connection for residual subtraction
    sy3 = by3 + bh3 + 0.026
    ax.plot([0.242, 0.242, 0.830, 0.830], [by3 + bh3, sy3, sy3, by3 + bh3 + 0.008],
            color="#d9480f", lw=1.5, zorder=2)
    _arrow(ax, 0.830, by3 + bh3 + 0.012, 0.830, by3 + bh3, color="#d9480f", lw=1.5)
    ax.text(0.536, sy3 + 0.013, "Coarse Linear-Interpolated Estimate [B, 2, 240, 4] (+)",
            ha="center", va="center", fontsize=7.8, fontweight="bold", color="#d9480f")

    ax.text(0.50, r3_y + 0.018,
            "Only model with fixed 2D linear interpolation inside forward() BEFORE the CNN; 6-layer DnCNN runs at full 240x4 resolution (highest FLOPs).",
            ha="center", va="center", fontsize=8, style="italic", color="#555555")

    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved architecture diagram to {out_path}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[4]
    out = root / "results" / "dl_channel_estimation" / "run_01" / "figures" / "fig0_model_architectures.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    make_architecture_figure(out)
