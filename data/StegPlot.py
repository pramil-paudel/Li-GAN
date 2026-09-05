"""
Publication-ready ROC plot for DiffHide steganalysis evaluation.
Each CSV must have columns: FPR,TPR
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import auc

# ── File paths (edit these) ───────────────────────────────────────────
SRNET_CSV  = "roc_srnet.csv"
ZHUNET_CSV = "roc_zhunet.csv"
OUTPUT     = "roc_steganalysis.pdf"     # also saves .png

# ── Defaults (sized for IEEE 2-column @ ~3.5 in per column) ──────────
DPI = 600
FONT_SIZE = 13
TICK_SIZE = 11
LEGEND_SIZE = 11

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": FONT_SIZE,
    "axes.labelsize": FONT_SIZE,
    "axes.titlesize": FONT_SIZE + 1,
    "xtick.labelsize": TICK_SIZE,
    "ytick.labelsize": TICK_SIZE,
    "legend.fontsize": LEGEND_SIZE,
    "figure.dpi": 150,
    "savefig.dpi": DPI,
    "axes.linewidth": 1.2,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_roc(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    fpr, tpr = df["FPR"].values, df["TPR"].values
    return fpr, tpr, auc(fpr, tpr)


def plot_single(ax, fpr, tpr, auc_val, label, color):
    # Light shading below the diagonal to visually anchor random-guess zone
    ax.fill_between([0, 1], [0, 1], alpha=0.06, color="gray")

    # Random-guess baseline — bold, labeled
    ax.plot([0, 1], [0, 1], color="0.35", linestyle="--", linewidth=1.4,
            label="Random guess", zorder=1)

    # ROC curve — thick and prominent
    ax.plot(fpr, tpr, color=color, linewidth=2.2, zorder=2,
            label=f"{label} (AUC = {auc_val:.3f})")

    # AUC annotation near center
    ax.annotate(f"AUC = {auc_val:.3f}",
                xy=(0.55, 0.38), fontsize=LEGEND_SIZE + 1, fontweight="bold",
                color=color, ha="center")

    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_aspect("equal")
    ax.legend(loc="lower right", frameon=True, edgecolor="0.5",
              fancybox=False, framealpha=0.95)
    ax.grid(True, linewidth=0.5, alpha=0.5, color="0.75")


def main():
    fpr_sr, tpr_sr, auc_sr = load_roc(SRNET_CSV)
    fpr_zh, tpr_zh, auc_zh = load_roc(ZHUNET_CSV)

    c_srnet  = "#D62728"
    c_zhunet = "#1F77B4"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.2))
    plot_single(ax1, fpr_sr, tpr_sr, auc_sr, "SRNet", c_srnet)
    plot_single(ax2, fpr_zh, tpr_zh, auc_zh, "ZhuNet", c_zhunet)
    ax1.set_title("(A) SRNet", fontweight="normal")
    ax2.set_title("(B) ZhuNet", fontweight="normal")

    fig.tight_layout(pad=1.2)

    for ext in [OUTPUT, OUTPUT.rsplit(".", 1)[0] + ".png"]:
        fig.savefig(ext, bbox_inches="tight")
        print(f"Saved → {ext}")

    print(f"  SRNet  AUC = {auc_sr:.4f}")
    print(f"  ZhuNet AUC = {auc_zh:.4f}")


if __name__ == "__main__":
    main()