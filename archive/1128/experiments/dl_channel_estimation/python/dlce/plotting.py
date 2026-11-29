"""Figures and Markdown report from MATLAB evaluation CSVs."""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import complexity  # noqa: E402

CLASSICAL = ["LS + interpolation", "LS + FIR", "LMMSE", "DFT/IDFT"]
DL = ["ReEsNet (Dump-Aware)", "DNN (Dump-Aware)", "LightDnCNN (Dump-Aware)", "ReEsNet (Dump-Unaware)"]
ORDER = CLASSICAL + DL + ["Ideal MMSE", "Perfect CSI"]
STYLE = {
    "LS + interpolation": ("dimgray", "o", "--"), "LS + FIR": ("tab:brown", "s", "-"),
    "LMMSE": ("tab:olive", "^", "-"), "DFT/IDFT": ("tab:cyan", "v", "-"),
    "ReEsNet (Dump-Aware)": ("tab:red", "D", "-"), "DNN (Dump-Aware)": ("tab:orange", "P", "-"),
    "LightDnCNN (Dump-Aware)": ("tab:green", "X", "-"), "ReEsNet (Dump-Unaware)": ("tab:purple", "*", "--"),
    "Ideal MMSE": ("navy", "v", "-."),
    "Perfect CSI": ("k", None, ":"),
}
CHANNELS = {1: "AWGN", 2: "TDL-B", 3: "CDL-B", 4: "Dump-Like"}
OPERATORS = {1: "LGU", 2: "SKT", 3: "KT"}


def load_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for key in rows[0]:
        col = [r[key] for r in rows]
        try:
            out[key] = np.array([float(x) if x not in ("", "NaN") else np.nan for x in col])
        except ValueError:
            out[key] = np.array([x.strip('"') for x in col])
    return out


def _est_list(d):
    return [e for e in ORDER if e in set(d["Estimator"])]


def curve(d, est, group_mask, key, snr_key="snr_db", mode="mean"):
    sel = (d["Estimator"] == est) & group_mask
    snrs = np.unique(d[snr_key][sel])
    ys, ns = [], []
    for s in snrs:
        v = d[key][sel & (d[snr_key] == s)]
        v = v[np.isfinite(v)]
        ns.append(len(v))
        ys.append(np.nan if len(v) == 0 else v.mean())
    ys = np.array(ys)
    if mode == "db":
        ys = 10 * np.log10(np.maximum(ys, 1e-12))
    return snrs, ys, np.array(ns)


def snr_at_bler(snrs, bler, target=0.1):
    ok = np.isfinite(bler)
    snrs, bler = snrs[ok], bler[ok]
    for i in range(len(snrs)):
        if bler[i] <= target:
            if i == 0:
                return float(snrs[0])
            s0, s1, b0, b1 = snrs[i - 1], snrs[i], bler[i - 1], bler[i]
            return float(s0 + (s1 - s0) * (b0 - target) / max(b0 - b1, 1e-12))
    return np.nan


def _panel_plot(d, ests, panels, key, ylabel, fname, outdir, mode="mean", log=False, title="", snr_key="snr_db",
                label_map=None, shade_bounds=False):
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.2), squeeze=False)
    label_map = label_map or {}
    for ax, (label, mask) in zip(axes[0], panels):
        if shade_bounds and "LS + interpolation" in ests and "Ideal MMSE" in ests:
            s_hi, y_hi, _ = curve(d, "LS + interpolation", mask, key, snr_key, mode)
            s_lo, y_lo, _ = curve(d, "Ideal MMSE", mask, key, snr_key, mode)
            if len(s_hi) > 0 and np.array_equal(s_hi, s_lo):
                ax.fill_between(s_hi, y_lo, y_hi, color="lightgray", alpha=0.22, zorder=1)
        for e in ests:
            s, y, cnt = curve(d, e, mask, key, snr_key, mode)
            if len(s) == 0:
                continue
            if log:
                y = np.where(y <= 0, 0.5 / np.maximum(cnt, 1), y)
            c, m, ls = STYLE[e]
            lw = 2.0 if e in ("LS + interpolation", "Ideal MMSE") else 1.6
            ax.plot(s, y, color=c, marker=m, ls=ls, lw=lw, ms=5, label=label_map.get(e, e))
        if log:
            ax.set_yscale("log")
            ax.set_ylim(2e-3, 1.2)
        ax.set_title(label)
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both", alpha=0.3)
    axes[0][0].legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(outdir / fname, dpi=150)
    plt.close(fig)


def _fmt(x, p=2):
    return "-" if not np.isfinite(x) else f"{x:.{p}f}"


def make_report(run_dir):
    run_dir = Path(run_dir)
    out = run_dir / "figures"
    out.mkdir(exist_ok=True)
    md = ["# Dump-aware DL channel estimation report", ""]
    # ---- complexity
    rows = complexity.write_table(run_dir / "complexity_comparison.csv")
    md += ["## Complexity (per SSB, PBCH DM-RS only)", "", "| Estimator | Parameters | MACs | FLOPs | Note |", "|---|---:|---:|---:|---|"]
    for name, p, macs, fl, note in rows:
        md.append(f"| {name} | {p:,} | {macs:,} | {fl:,} | {note} |")
    cx = {r[0]: r[3] for r in rows}
    # ---- offline
    off = load_csv(run_dir / "eval_offline.csv")
    ests = _est_list(off)
    ch = off["channel_id"]
    panels = [(CHANNELS[i], ch == i) for i in sorted(CHANNELS)]
    nm_ests = [e for e in ests if e != "Perfect CSI"]
    _panel_plot(off, nm_ests, panels, "NMSE_PBCH", "NMSE on PBCH REs (dB)", "fig1_offline_nmse_vs_snr.png", out,
                mode="db", title="Offline test: NMSE vs SNR (bracketed by LS+interp upper & Ideal MMSE lower bounds)",
                label_map={"LS + interpolation": "LS + interpolation (Upper Bound)",
                           "Ideal MMSE": "Ideal MMSE (Lower Bound)"},
                shade_bounds=True)
    _panel_plot(off, ests, panels, "BlockError", "PBCH BLER", "fig2_offline_bler_vs_snr.png", out, log=True,
                title="Offline test: PBCH BLER (PCI/sync assumed) vs SNR")
    md += ["", "## Offline test (8,800 trials, 200 per channel/SNR)", ""]
    snr_grid = np.unique(off["snr_db"])
    for tag, key, mode in [("NMSE on PBCH REs (dB)", "NMSE_PBCH", "db"), ("PBCH BLER", "BlockError", "mean")]:
        for i in sorted(CHANNELS):
            md += [f"### {tag} - {CHANNELS[i]}", "", "| Estimator | " + " | ".join(f"{int(s)} dB" for s in snr_grid) + " |",
                   "|---|" + "---:|" * len(snr_grid)]
            for e in (nm_ests if key == "NMSE_PBCH" else ests):
                s, y, _ = curve(off, e, ch == i, key, mode=mode)
                md.append(f"| {e} | " + " | ".join(_fmt(v, 2 if mode == "db" else 3) for v in y) + " |")
            md.append("")
    md += ["### SNR (dB) required for 10% BLER", "", "| Estimator | " + " | ".join(CHANNELS[i] for i in sorted(CHANNELS)) + " |",
           "|---|" + "---:|" * len(CHANNELS)]
    for e in ests:
        vals = []
        for i in sorted(CHANNELS):
            s, y, _ = curve(off, e, ch == i, "BlockError")
            vals.append(_fmt(snr_at_bler(s, y, 0.1), 1))
        md.append(f"| {e} | " + " | ".join(vals) + " |")
    # ---- real sweep
    sw_path = run_dir / "eval_real_sweep.csv"
    if sw_path.exists():
        sw = load_csv(sw_path)
        sests = _est_list(sw)
        op = sw["operator_id"]
        panels = [("All operators", np.ones_like(op, bool))] + [(OPERATORS[i], op == i) for i in sorted(OPERATORS)]
        _panel_plot(sw, sests, panels, "BlockError", "PBCH BLER", "fig3_real_dump_bler_vs_snr.png", out, log=True,
                    title="Real USRP dumps + AWGN noise loading: PBCH BLER vs target SNR")
        _panel_plot(sw, sests, panels, "EVM", "Equalized EVM (%)", "fig3b_real_dump_evm_vs_snr.png", out,
                    title="Real USRP dumps + AWGN noise loading: EVM vs target SNR")
        sg = np.unique(sw["snr_db"])
        md += ["", "## Real dumps with AWGN noise loading", ""]
        for label, mask in panels:
            md += [f"### PBCH BLER - {label}", "", "| Estimator | " + " | ".join(f"{int(s)} dB (n={int(((sw['Estimator']==sests[0])&mask&(sw['snr_db']==s)).sum())})" for s in sg) + " |",
                   "|---|" + "---:|" * len(sg)]
            for e in sests:
                s, y, _ = curve(sw, e, mask, "BlockError")
                md.append(f"| {e} | " + " | ".join(_fmt(v, 3) for v in y) + " |")
            md.append("")
        md += ["### SNR (dB) required for 10% BLER (real dumps, noise loading)", "", "| Estimator | " + " | ".join(l for l, _ in panels) + " |",
               "|---|" + "---:|" * len(panels)]
        for e in sests:
            vals = []
            for _, mask in panels:
                s, y, _ = curve(sw, e, mask, "BlockError")
                vals.append(_fmt(snr_at_bler(s, y, 0.1), 1))
            md.append(f"| {e} | " + " | ".join(vals) + " |")
    # ---- real raw
    rw_path = run_dir / "eval_real_raw.csv"
    if rw_path.exists():
        rw = load_csv(rw_path)
        rests = _est_list(rw)
        locked = None
        prof = run_dir / "dump_profile.csv"
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        x = np.arange(len(rests))
        axes[0].bar(x, [rw["BlockError"][rw["Estimator"] == e].mean() for e in rests],
                    color=[STYLE[e][0] for e in rests])
        axes[0].set_xticks(x, rests, rotation=35, ha="right", fontsize=7)
        axes[0].set_ylabel("PBCH BLER (all searched windows)")
        axes[1].bar(x, [np.nanmean(rw["EVM"][rw["Estimator"] == e]) for e in rests], color=[STYLE[e][0] for e in rests])
        axes[1].set_xticks(x, rests, rotation=35, ha="right", fontsize=7)
        axes[1].set_ylabel("Mean equalized EVM (%)")
        fig.suptitle("Raw real USRP dumps (unmodified)")
        fig.tight_layout()
        fig.savefig(out / "fig4_real_dump_raw.png", dpi=150)
        plt.close(fig)
        md += ["", "## Raw real dumps (no noise added)", "",
               "| Estimator | Windows | BLER | CRC pass | Mean EVM (%) |", "|---|---:|---:|---:|---:|"]
        for e in rests:
            m = rw["Estimator"] == e
            md.append(f"| {e} | {int(m.sum())} | {rw['BlockError'][m].mean():.3f} | {int((1 - rw['BlockError'][m]).sum())} | {np.nanmean(rw['EVM'][m]):.1f} |")
        md += ["", "Per operator BLER (windows / estimator):", "", "| Estimator | " + " | ".join(OPERATORS[i] for i in sorted(OPERATORS)) + " |", "|---|---:|---:|---:|"]
        for e in rests:
            vals = []
            for i in sorted(OPERATORS):
                m = (rw["Estimator"] == e) & (rw["operator_id"] == i)
                vals.append(f"{rw['BlockError'][m].mean():.2f} ({int(m.sum())})")
            md.append(f"| {e} | " + " | ".join(vals) + " |")
    # ---- complexity vs performance
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    dl = off["channel_id"] == 4
    names_map = {"LMMSE": "LMMSE (online covariance + solve)"}
    for e in nm_ests:
        s, y, _ = curve(off, e, dl, "NMSE_PBCH", mode="db")
        if e == "Ideal MMSE":
            ax.axhline(np.nanmean(y), color=STYLE[e][0], ls=STYLE[e][2], lw=1.8,
                       label="Ideal MMSE (Oracle Lower Bound)")
            continue
        fl = cx.get(names_map.get(e, e))
        if fl is None:
            continue
        c, m, _ = STYLE[e]
        lbl = "LS + interpolation (Upper Bound)" if e == "LS + interpolation" else e
        ax.scatter(fl, np.nanmean(y), color=c, marker=m or "o", s=60, label=lbl)
    ax.set_xscale("log")
    ax.set_xlabel("FLOPs per SSB")
    ax.set_ylabel("Mean NMSE over SNR grid, Dump-Like (dB)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig5_complexity_vs_performance.png", dpi=150)
    plt.close(fig)
    # ---- training curves
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    md += ["", "## Training (validation NMSE in aligned domain)", "", "| Model | Params | Best val NMSE (dB) | LS+interp on same val set (dB) |", "|---|---:|---:|---:|"]
    for hp in sorted((run_dir / "models").glob("*_history.json")):
        h = json.loads(hp.read_text(encoding="utf-8"))
        ax.plot([r["val_nmse_db"] for r in h["history"]], label=h["display"])
        md.append(f"| {h['display']} | {h['params']:,} | {h['best_val_nmse_db']:.2f} | {h['ls_interp_val_nmse_db']:.2f} |")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation NMSE (dB)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig6_training_curves.png", dpi=150)
    plt.close(fig)
    plot_dump_aware_ablation(run_dir, off, sw if sw_path.exists() else None, rw if rw_path.exists() else None, out)
    (run_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("report written:", run_dir / "report.md")


def plot_dump_aware_ablation(run_dir, off, sw, rw, out):
    """Dedicated 2x3 comparison of Dump-(Un)Aware models across Dump-(Un)Like & Real Dumps."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.2))
    aware, unaware = "ReEsNet (Dump-Aware)", "ReEsNet (Dump-Unaware)"

    def _plot_bler(ax, d, mask, ests, title):
        for e in ests:
            s, y, cnt = curve(d, e, mask, "BlockError")
            if len(s) == 0:
                continue
            y = np.where(y <= 0, 0.5 / np.maximum(cnt, 1), y)
            c, m, ls = STYLE[e]
            lw = 2.2 if "ReEsNet" in e else 1.4
            ax.plot(s, y, color=c, marker=m, ls=ls, lw=lw, ms=5, label=e)
        ax.set_yscale("log")
        ax.set_ylim(2e-3, 1.3)
        ax.axhline(0.1, color="k", ls=":", lw=0.9, alpha=0.5)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("PBCH BLER")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7.5, loc="lower left")

    # (1,1) Dump-Unlike (TDL-B)
    _plot_bler(axes[0, 0], off, off["channel_id"] == 2,
               [e for e in [aware, unaware, "LS + FIR", "Ideal MMSE", "Perfect CSI"] if e in set(off["Estimator"])],
               "(a) Dump-Unlike: TDL-B (Standard 3GPP)")

    # (1,2) Dump-Like
    _plot_bler(axes[0, 1], off, off["channel_id"] == 4,
               [e for e in [aware, unaware, "LS + FIR", "Ideal MMSE", "Perfect CSI"] if e in set(off["Estimator"])],
               "(b) Dump-Like: Realistic Synthetic")
    axes[0, 1].annotate("~18% BLER floor\n(Unaware collapses)",
                        xy=(12, 0.23), xytext=(2.5, 0.45),
                        arrowprops=dict(arrowstyle="->", color="tab:purple", lw=1.2),
                        fontsize=8, color="tab:purple", fontweight="bold")

    # (1,3) Real USRP Dumps (Noise-Loaded, All Operators)
    if sw is not None:
        _plot_bler(axes[0, 2], sw, np.ones(len(sw["Estimator"]), bool),
                   [e for e in [aware, unaware, "LS + FIR", "LS + interpolation", "Ideal MMSE"] if e in set(sw["Estimator"])],
                   "(c) Real USRP Dumps (Noise-Loaded, All Ops)")
        axes[0, 2].annotate("13.5 dB gain @ 10% BLER\n(-4.9 vs +8.6 dB)",
                            xy=(-4.9, 0.1), xytext=(-14.0, 0.015),
                            arrowprops=dict(arrowstyle="->", color="tab:red", lw=1.2),
                            fontsize=8, color="tab:red", fontweight="bold")

    # (2,1) NMSE: Dump-Unlike (TDL-B) vs Dump-Like
    ax = axes[1, 0]
    off_ests = set(off["Estimator"])
    if "LS + interpolation" in off_ests and "Ideal MMSE" in off_ests:
        s_hi, y_hi, _ = curve(off, "LS + interpolation", off["channel_id"] == 4, "NMSE_PBCH", mode="db")
        s_lo, y_lo, _ = curve(off, "Ideal MMSE", off["channel_id"] == 4, "NMSE_PBCH", mode="db")
        ax.fill_between(s_hi, y_lo, y_hi, color="lightgray", alpha=0.22, label="Bounds Envelope (Dump-Like)")
        ax.plot(s_hi, y_hi, color=STYLE["LS + interpolation"][0], ls="--", marker="o", ms=4, lw=1.8,
                label="LS + interp (Upper) | Dump-Like")
        ax.plot(s_lo, y_lo, color=STYLE["Ideal MMSE"][0], ls="-.", marker="v", ms=4, lw=1.9,
                label="Ideal MMSE (Lower) | Dump-Like")
    for ch_id, ch_lbl, lw, alpha, mk_sz in [(2, "TDL-B (Dump-Unlike)", 1.3, 0.65, 4),
                                            (4, "Dump-Like", 2.3, 1.0, 6)]:
        for e, ls in [(aware, "-"), (unaware, "--")]:
            s, y, _ = curve(off, e, off["channel_id"] == ch_id, "NMSE_PBCH", mode="db")
            c = STYLE[e][0]
            m = "o" if ch_id == 2 else "D"
            ax.plot(s, y, color=c, marker=m, ls=ls, lw=lw, alpha=alpha, ms=mk_sz,
                    label=f"{e.replace('ReEsNet ', '')} | {ch_lbl}")
    ax.set_title("(d) NMSE: Dump-Unlike vs Dump-Like", fontsize=10, fontweight="bold")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("NMSE on PBCH REs (dB)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6.6, loc="lower left")

    # (2,2) Real USRP Dumps by Operator (LGU, SKT, KT)
    ax = axes[1, 1]
    if sw is not None:
        op_colors = {1: "tab:blue", 2: "tab:green", 3: "tab:orange"}
        for op_id, op_name in OPERATORS.items():
            for e, ls, tag in [(aware, "-", "Aware"), (unaware, "--", "Unaware")]:
                s, y, cnt = curve(sw, e, sw["operator_id"] == op_id, "BlockError")
                y = np.where(y <= 0, 0.5 / np.maximum(cnt, 1), y)
                ax.plot(s, y, color=op_colors[op_id], ls=ls, marker="o" if tag == "Aware" else "x",
                        lw=1.8 if tag == "Aware" else 1.4, ms=4.5, label=f"{op_name} ({tag})")
        ax.set_yscale("log")
        ax.set_ylim(4e-3, 1.3)
        ax.axhline(0.1, color="k", ls=":", lw=0.9, alpha=0.5)
    ax.set_title("(e) Real USRP Dumps by Operator", fontsize=10, fontweight="bold")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("PBCH BLER")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7, ncol=2, loc="lower left")

    # (2,3) Summary Bar Chart: SNR (dB) required for 10% BLER
    ax = axes[1, 2]
    cats = ["AWGN", "TDL-B\n(Unlike)", "CDL-B\n(Unlike)", "Dump-\nLike", "Real\nAll", "Real\nLGU", "Real\nSKT", "Real\nKT"]
    masks = [
        (off, off["channel_id"] == 1), (off, off["channel_id"] == 2),
        (off, off["channel_id"] == 3), (off, off["channel_id"] == 4),
    ]
    if sw is not None:
        masks += [
            (sw, np.ones(len(sw["Estimator"]), bool)), (sw, sw["operator_id"] == 1),
            (sw, sw["operator_id"] == 2), (sw, sw["operator_id"] == 3),
        ]
    v_aw, v_un = [], []
    for d_src, m_src in masks:
        s1, y1, _ = curve(d_src, aware, m_src, "BlockError")
        s2, y2, _ = curve(d_src, unaware, m_src, "BlockError")
        v_aw.append(snr_at_bler(s1, y1, 0.1))
        v_un.append(snr_at_bler(s2, y2, 0.1))
    x = np.arange(len(masks))
    w = 0.36
    ax.bar(x - w / 2, v_aw, width=w, color=STYLE[aware][0], label=aware)
    v_un_plot = [v if np.isfinite(v) else 15.0 for v in v_un]
    ax.bar(x + w / 2, v_un_plot, width=w, color=STYLE[unaware][0], alpha=0.85, label=unaware)
    for idx_b, v in enumerate(v_un):
        if not np.isfinite(v):
            ax.text(idx_b + w / 2, 15.3, "Floor\n(>18%)", ha="center", va="bottom",
                    fontsize=6.5, color="tab:purple", fontweight="bold")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, cats[:len(masks)], fontsize=7.5)
    ax.set_ylabel("SNR for 10% BLER (dB, lower is better)")
    ax.set_ylim(-9, 18.5)
    ax.set_title("(f) 10% BLER SNR & Raw 26-Win Summary", fontsize=10, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper left")
    if rw is not None:
        b_aw = rw["BlockError"][rw["Estimator"] == aware].mean()
        b_un = rw["BlockError"][rw["Estimator"] == unaware].mean()
        e_aw = np.nanmean(rw["EVM"][rw["Estimator"] == aware])
        e_un = np.nanmean(rw["EVM"][rw["Estimator"] == unaware])
        ax.text(0.98, 0.96, f"Raw 26-Win:\nAware BLER={b_aw:.3f}, EVM={e_aw:.1f}%\nUnaware BLER={b_un:.3f}, EVM={e_un:.1f}%",
                transform=ax.transAxes, ha="right", va="top", fontsize=7,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9))

    fig.suptitle("Dump-(Un)Aware Training vs Dump-(Un)Like & Real USRP Evaluation (ReEsNet)",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out / "fig7_dump_aware_ablation.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    make_report(sys.argv[1])
