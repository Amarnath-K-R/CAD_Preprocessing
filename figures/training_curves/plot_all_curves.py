"""One PNG per (model, preprocessing method): training loss and validation AUROC per epoch.

Input : figures/training_curves/all_dl_curves.csv (from extract_all_curves.py)
Output: figures/training_curves/all_runs/{model}__{method}.png (150 dpi)
Usage (from the repository root):
  python figures/training_curves/plot_all_curves.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "all_runs"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(HERE / "all_dl_curves.csv")
summ = pd.read_csv(HERE / "all_dl_fold_summary.csv")

FOLD_COLOURS = ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00"]  # Okabe-Ito subset
TEXT, GRID = "#000000", "#E5E5E5"
MODEL_NAMES = {"resnet50": "ResNet50", "efficientnet_b3": "EfficientNet-B3", "vit_b16": "ViT-B16"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT,
    "ytick.color": TEXT, "axes.edgecolor": TEXT, "axes.linewidth": 0.6,
})

n = 0
for (model, method), d in df.groupby(["model", "method"]):
    folds = sorted(d.fold.unique())
    n_common = int(d.groupby("fold")["epoch"].max().min())
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharex=True)
    for ax, col, ylab in [(axes[0], "train_loss", "Training loss (cross entropy)"),
                          (axes[1], "val_auroc", "Validation AUROC")]:
        for f in folds:
            g = d[d.fold == f].sort_values("epoch").copy()
            if col == "val_auroc":  # 0.0 means "not computed" (NaN predictions); draw as a gap
                g.loc[g.val_auroc_not_computed, "val_auroc"] = float("nan")
            ax.plot(g.epoch, g[col], color=FOLD_COLOURS[f], lw=1.0)
            b = g[g.is_best_epoch]
            ax.plot(b.epoch, b[col], "o", ms=4.5, mfc=FOLD_COLOURS[f], mec="white", mew=0.8, zorder=4)
        if len(folds) > 1:
            dm = d[d.epoch <= n_common].copy()
            if col == "val_auroc":
                dm.loc[dm.val_auroc_not_computed, "val_auroc"] = float("nan")
            mean = dm.groupby("epoch")[col].mean()  # mean of folds with a computed value
            ax.plot(mean.index, mean.values, color=TEXT, lw=2.0, zorder=3)
        if col == "val_auroc":
            ax.axhline(0.5, color="#7F7F7F", lw=0.8, ls=(0, (4, 3)))
        ax.set_ylabel(ylab)
        ax.set_xlabel("Epoch (count)")
        ax.grid(True, color=GRID, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    missing = summ[(summ.model == model) & (summ.method == method)
                   & (summ.curve_status == "failed_in_this_log_retrained_later_log_missing")]
    note = ""
    n_nc = int(d.val_auroc_not_computed.sum())
    if n_nc:
        note += f"\n{n_nc} epoch(s) with validation AUROC not computed (gaps)"
    if len(missing):
        note += ("; " if n_nc else "\n") + "fold(s) " + ", ".join(str(int(x) + 1) for x in missing.fold) + \
               " not shown: epoch log of the reported run is not available"
    fig.text(0.01, 0.98, f"{MODEL_NAMES.get(model, model)}, {method}{note}", ha="left", va="top", fontsize=8)
    handles = [Line2D([], [], color=FOLD_COLOURS[f], lw=1.0, label=f"Fold {f + 1}") for f in range(5)]
    handles += [Line2D([], [], color=TEXT, lw=2.0, label="Mean (epochs reached by all folds)"),
                Line2D([], [], ls="none", marker="o", ms=4.5, mfc="#7F7F7F", mec="white", label="Best epoch")]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.5, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.1, 1, 0.88))
    fig.savefig(OUT / f"{model}__{method}.png", dpi=150, facecolor="white")
    plt.close(fig)
    n += 1
print("saved", n, "figures to", OUT.name)
