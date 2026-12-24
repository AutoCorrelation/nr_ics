"""Draw publication-style architecture diagram for our PatchMixer A-MMSE (Global-Token + MLP-Mixer -> Fixed W)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


def draw_box(ax, x, y, w, h, text="", fc="#E3F2FD", ec="#1E4E79", lw=1.5, fontsize=10,
             bold=False, text_color="#0D253F", radius=0.08, zorder=3, va="center", ha="center"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder
    )
    ax.add_patch(box)
    if text:
        ax.text(
            x + w / 2, y + h / 2, text,
            ha=ha, va=va, fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color=text_color, zorder=zorder + 1,
            family="DejaVu Sans",
        )
    return box


def draw_matrix_grid(ax, x, y, w, h, rows, cols, palette, ec="#1E4E79", lw=1.0, zorder=4):
    cw = w / cols
    ch = h / rows
    rng = np.random.default_rng(42)
    for r in range(rows):
        for c in range(cols):
            color = palette[int(rng.integers(0, len(palette)))]
            rect = patches.Rectangle(
                (x + c * cw, y + (rows - 1 - r) * ch), cw, ch,
                facecolor=color, edgecolor=ec, linewidth=lw, zorder=zorder
            )
            ax.add_patch(rect)


def draw_arrow(ax, x1, y1, x2, y2, color="#2C5D8A", lw=2.2, zorder=5):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=7,head_width=4.5",
        color=color, linewidth=lw, zorder=zorder
    )
    ax.add_patch(arr)


def main() -> None:
    fig, ax = plt.subplots(figsize=(12, 7.2), dpi=200)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    # Outer frame (matching reference paper style)
    outer = patches.Rectangle((0.2, 0.2), 11.6, 6.8, facecolor="#DCEAF7", edgecolor="#5B84B1", linewidth=1.6, zorder=1)
    ax.add_patch(outer)
    header = patches.Rectangle((0.2, 6.45), 11.6, 0.55, facecolor="#BDD7EE", edgecolor="#5B84B1", linewidth=1.6, zorder=2)
    ax.add_patch(header)
    ax.text(6.0, 6.72, "Proposed Method: PatchMixer A-MMSE (Offline Training → Fixed Linear Filter W)",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0D253F", zorder=3)

    # Dashed divider between Offline Training (top) and Online Inference (bottom)
    ax.plot([0.45, 11.55], [2.45, 2.45], linestyle="--", color="#5B84B1", linewidth=1.3, zorder=2)
    ax.text(0.55, 6.18, "OFFLINE TRAINING (Filter Generation)", fontsize=9.5, fontweight="bold", color="#1E4E79", zorder=3)
    ax.text(0.55, 2.22, "ONLINE INFERENCE (Zero-NN Single MatMul)", fontsize=9.5, fontweight="bold", color="#1B5E20", zorder=3)

    # 1. Left-Top: Learnable Global Token (replaces Past Pilot Observation)
    draw_matrix_grid(ax, 1.35, 4.15, 0.55, 1.55, rows=6, cols=2,
                     palette=["#4F81BD", "#6C9BD2", "#8EB4E3", "#385D8A"], zorder=4)
    ax.text(1.62, 3.85, "Learnable\nGlobal Token\n(2×240×3)", ha="center", va="top",
            fontsize=10, fontweight="bold", color="#0D253F", zorder=4)

    draw_arrow(ax, 2.02, 4.92, 2.75, 4.92)

    # 2. Top-Center: MLP-Mixer Encoder Box (replaces Two-Stage Attention Encoder)
    enc_box = FancyBboxPatch(
        (2.8, 3.85), 6.5, 2.25,
        boxstyle="round,pad=0.04,rounding_size=0.18",
        facecolor="#EAF3FB", edgecolor="#1E4E79", linewidth=1.8, zorder=2
    )
    ax.add_patch(enc_box)
    ax.text(9.05, 5.88, "×2", ha="center", va="center", fontsize=13, fontweight="bold", color="#0D253F", zorder=4)
    ax.text(3.9, 3.60, "Neural Network (Offline Only)", ha="center", va="center",
            fontsize=10, fontweight="bold", color="#0D253F", zorder=4)

    # Inside Encoder: Patch Embed -> Token-Mixing MLP -> Channel-Mixing MLP -> Linear Head
    draw_box(ax, 3.05, 4.35, 1.25, 1.15, "Patch Embed\nConv2d\n(12×3 or 12×1)\n→ S Tokens",
             fc="#CFE2F3", ec="#1E4E79", fontsize=8.8, bold=True)
    draw_arrow(ax, 4.34, 4.92, 4.68, 4.92)

    draw_box(ax, 4.72, 4.25, 1.85, 1.35, "Token-Mixing MLP\n\nLN → Transpose\nLinear(S→64)→GELU\nLinear(64→S) + Res",
             fc="#9DC3E6", ec="#1E4E79", fontsize=8.5, bold=True)
    draw_arrow(ax, 6.61, 4.92, 6.95, 4.92)

    draw_box(ax, 6.99, 4.25, 2.05, 1.35, "Channel-Mixing MLP\n\nLN → Linear(128→256)\nGELU → Linear(256→128)\n+ Residual",
             fc="#B4C7E7", ec="#1E4E79", fontsize=8.5, bold=True)

    # Callout badge on right
    draw_box(ax, 7.65, 2.82, 3.45, 0.72,
             "Proposed Patch MLP-Mixer Encoder\n(Replaces O(S²) Self-Attention, No Pos-Emb)",
             fc="#D9E8F7", ec="#1E4E79", lw=1.4, fontsize=9.2, bold=True, radius=0.12)
    ax.plot([8.8, 8.8], [3.56, 3.83], linestyle=":", color="#1E4E79", linewidth=1.4, zorder=3)

    # 3. Center: Pre-learned Fixed Linear Filter Matrix W
    draw_arrow(ax, 6.05, 3.82, 6.05, 3.48)
    draw_matrix_grid(ax, 5.25, 1.95, 1.60, 1.48, rows=5, cols=5,
                     palette=["#D9E8F7", "#BDD7EE", "#9DC3E6", "#6C9BD2", "#A9DFBF"], zorder=4)
    draw_box(ax, 1.30, 2.62, 3.35, 0.68,
             "Pre-learned Fixed Filter W\n(Exported after Training, 720×720 Complex)",
             fc="#D9E8F7", ec="#1E4E79", lw=1.4, fontsize=8.8, bold=True, radius=0.12)
    ax.plot([4.69, 5.22], [2.96, 2.96], linestyle=":", color="#1E4E79", linewidth=1.4, zorder=3)

    # 4. Bottom-Left: Current Pilot Observation (LS-2D H_init from r_p)
    draw_matrix_grid(ax, 2.95, 0.42, 0.45, 1.45, rows=6, cols=1,
                     palette=["#2E75B6", "#4F81BD", "#6C9BD2", "#1F4E79"], zorder=4)
    ax.text(1.70, 1.15, "Current Pilot\nObservation\nH_init = LS-2D(r_p)",
            ha="center", va="center", fontsize=10, fontweight="bold", color="#0D253F", zorder=4)

    draw_arrow(ax, 3.48, 1.15, 4.92, 1.15)
    draw_arrow(ax, 6.05, 1.92, 6.05, 1.54)

    # 5. Bottom-Center: Apply Filter (Single Matrix-Vector Multiplication)
    draw_box(ax, 4.98, 0.80, 2.15, 0.68, "Apply Filter\n(h_hat = W · h_init)",
             fc="#C6E0B4", ec="#2E7D32", lw=1.6, fontsize=10, bold=True, text_color="#1B5E20", radius=0.12)
    draw_box(ax, 4.45, 0.30, 3.20, 0.36, "Single Matrix·Vector Multiplication (No NN)",
             fc="#E2EFDA", ec="#2E7D32", lw=1.2, fontsize=8.8, bold=True, text_color="#1B5E20", radius=0.08)
    ax.plot([6.05, 6.05], [0.68, 0.78], linestyle=":", color="#2E7D32", linewidth=1.3, zorder=3)

    draw_arrow(ax, 7.18, 1.15, 8.20, 1.15)

    # 6. Bottom-Right: Complete Channel Matrix H_hat
    draw_matrix_grid(ax, 8.28, 0.48, 1.45, 1.38, rows=5, cols=5,
                     palette=["#BDD7EE", "#8EB4E3", "#4F81BD", "#2E75B6", "#D9E8F7"], zorder=4)
    ax.text(10.65, 1.15, "Complete\nChannel Matrix\nH_hat (240×3)",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0D253F", zorder=4)

    plt.tight_layout(pad=0.2)
    out1 = Path("reports/figures/proposed_patchmixer_ammse_arch.png")
    out1.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out1, dpi=200, bbox_inches="tight")

    out2 = Path(r"C:\Users\i2coinslab\.gemini\antigravity\brain\e21d99d1-8244-4694-be25-9f449706d96f\proposed_patchmixer_ammse_arch.png")
    plt.savefig(out2, dpi=200, bbox_inches="tight")
    print(f"[Done] Saved {out1} and {out2}")


if __name__ == "__main__":
    main()
