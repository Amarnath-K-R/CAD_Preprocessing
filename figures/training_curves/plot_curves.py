"""Supplementary training-curve figure: ResNet50, Raw vs Frangi, 5 folds.

Input : revision_v2/curves/resnet50_raw_frangi_curves.csv (from extract_curves.py)
Output: revision_v2/curves/resnet50_raw_frangi_curves.png (300 dpi) and .pdf
Run from the project root:
  venv/Scripts/python.exe revision_v2/curves/plot_curves.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE / "resnet50_raw_frangi_curves.csv")

# Okabe-Ito subset, validated for CVD separation (dataviz validate_palette.js, all pairs).
FOLD_COLOURS = ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00"]
TEXT = "#000000"
GRID = "#E5E5E5"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
    "axes.edgecolor": TEXT, "axes.linewidth": 0.6, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white", "pdf.fonttype": 42,
})

ROWS = [("raw", "Raw"), ("frangi", "Frangi")]
COLS = [("train_loss", "Training loss (cross entropy)"), ("val_auroc", "Validation AUROC")]

xmax = int(df["epoch"].max())
fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0), sharex=True)

for r, (method, label) in enumerate(ROWS):
    d = df[df.method == method]
    n_common = int(d.groupby("fold")["epoch"].max().min())  # last epoch reached by all folds
    for c, (col, ylab) in enumerate(COLS):
        ax = axes[r, c]
        for fold in range(5):
            g = d[d.fold == fold].sort_values("epoch")
            colour = FOLD_COLOURS[fold]
            ax.plot(g.epoch, g[col], color=colour, lw=1.0, alpha=0.9, zorder=2)
            b = g[g.is_best_epoch]
            ax.plot(b.epoch, b[col], "o", ms=5, mfc=colour, mec="white", mew=1.0, zorder=4)
        mean = d[d.epoch <= n_common].groupby("epoch")[col].mean()
        ax.plot(mean.index, mean.values, color=TEXT, lw=2.2, zorder=3)
        if col == "val_auroc":
            ax.axhline(0.5, color="#7F7F7F", lw=0.8, ls=(0, (4, 3)), zorder=1)
            ax.set_ylim(0.40, 0.78)
        else:
            ax.set_ylim(0, 0.72)
        ax.set_xlim(0.5, xmax + 0.5)
        ax.grid(True, color=GRID, lw=0.5, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel(ylab)
        if r == 1:
            ax.set_xlabel("Epoch (count)")
        ax.text(0.98, 0.97, label, transform=ax.transAxes, ha="right", va="top", fontsize=8,
                bbox=dict(fc="white", ec="none", pad=1.0))
        ax.set_title("ABCD"[r * 2 + c], loc="left", fontsize=11, fontweight="bold", x=-0.16, y=1.0)

handles = [Line2D([], [], color=FOLD_COLOURS[f], lw=1.0, label=f"Fold {f + 1}") for f in range(5)]
handles += [Line2D([], [], color=TEXT, lw=2.2, label="Mean (epochs reached by all folds)"),
            Line2D([], [], ls="none", marker="o", ms=5, mfc="#7F7F7F", mec="white", label="Best epoch (weights kept)"),
            Line2D([], [], color="#7F7F7F", lw=0.8, ls=(0, (4, 3)), label="AUROC 0.5 (chance)")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=2.0, h_pad=1.2)

for ext in ("png", "pdf"):
    fig.savefig(HERE / f"resnet50_raw_frangi_curves.{ext}", dpi=300)
print("saved")
