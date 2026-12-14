import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

# Consistent colour for CAD=0 (red) and Normal=1 (blue)
CLASS_PALETTE = {0: "#e74c3c", 1: "#3498db"}


# ---------------------------------------------------------------------------
# Preprocessing gallery
# ---------------------------------------------------------------------------

def plot_preprocessing_gallery(images_dict: dict, save_path: str):
    """
    Grid of same image under all preprocessing methods.
    images_dict: {method_name: np.ndarray (BGR)}
    """
    methods = list(images_dict.keys())
    n = len(methods)
    cols = 4
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    axes = np.array(axes).flatten()

    for i, method in enumerate(methods):
        img_bgr = images_dict[method]
        img_rgb = img_bgr[:, :, ::-1]
        axes[i].imshow(img_rgb)
        axes[i].set_title(method, fontsize=10)
        axes[i].axis("off")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Preprocessing Gallery", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Gallery saved: %s", save_path)


# ---------------------------------------------------------------------------
# Tier 1 — box plots
# ---------------------------------------------------------------------------

def plot_tier1_boxplots(metrics_df: pd.DataFrame, save_path: str):
    """
    One subplot per metric, x = preprocessing method, box plot of distributions.
    """
    metric_cols = [
        "brisque", "entropy", "edge_density", "michelson_contrast",
        "ssim_vs_raw", "psnr_vs_raw", "vessel_bg_ratio",
    ]
    existing = [c for c in metric_cols if c in metrics_df.columns]

    fig, axes = plt.subplots(2, 4, figsize=(24, 12))
    axes = axes.flatten()
    methods = sorted(metrics_df["method"].unique())

    for i, metric in enumerate(existing):
        ax = axes[i]
        data = [metrics_df[metrics_df["method"] == m][metric].dropna().values
                for m in methods]
        bp = ax.boxplot(data, patch_artist=True, notch=False)
        for patch in bp["boxes"]:
            patch.set_facecolor("#aed6f1")
        ax.set_title(metric, fontsize=11)
        ax.set_xticks(range(1, len(methods) + 1))
        ax.set_xticklabels(methods, rotation=45, ha="right", fontsize=7)
        ax.grid(axis="y", alpha=0.3)

    for j in range(len(existing), len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Tier 1 Image Quality Metrics by Preprocessing Method", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Tier 1 boxplots saved: %s", save_path)


# ---------------------------------------------------------------------------
# Tier 2 — t-SNE / UMAP scatter
# ---------------------------------------------------------------------------

def _scatter_2d(coords: np.ndarray, labels: np.ndarray,
                title: str, ax: plt.Axes):
    for cls, colour in CLASS_PALETTE.items():
        mask = labels == cls
        name = "CAD" if cls == 0 else "Normal"
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=colour, label=name, alpha=0.4, s=8, linewidths=0)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, markerscale=2)
    ax.axis("off")


def plot_tsne(features: np.ndarray, labels: np.ndarray,
              method_name: str, save_path: str):
    from sklearn.manifold import TSNE
    coords = TSNE(n_components=2, random_state=42,
                  perplexity=min(30, len(features) - 1)).fit_transform(features)
    fig, ax = plt.subplots(figsize=(7, 6))
    _scatter_2d(coords, labels, f"t-SNE — {method_name}", ax)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    logger.info("t-SNE saved: %s", save_path)


def plot_umap(features: np.ndarray, labels: np.ndarray,
              method_name: str, save_path: str):
    import umap
    coords = umap.UMAP(n_components=2, random_state=42).fit_transform(features)
    fig, ax = plt.subplots(figsize=(7, 6))
    _scatter_2d(coords, labels, f"UMAP — {method_name}", ax)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    logger.info("UMAP saved: %s", save_path)


# ---------------------------------------------------------------------------
# Tier 3 — AUROC heatmap
# ---------------------------------------------------------------------------

def plot_auroc_heatmap(results_df: pd.DataFrame, save_path: str,
                       metric: str = "auroc"):
    pivot = results_df.groupby(["method", "model"])[metric].mean().unstack()
    annot = results_df.groupby(["method", "model"])[metric].agg(
        lambda x: f"{x.mean():.3f}\n±{x.std():.3f}"
    ).unstack()

    fig, ax = plt.subplots(figsize=(max(8, len(pivot.columns) * 1.5),
                                    max(6, len(pivot) * 0.8)))
    sns.heatmap(
        pivot, annot=annot, fmt="", cmap="RdYlGn",
        vmin=0.5, vmax=1.0, linewidths=0.5,
        annot_kws={"size": 8}, ax=ax,
    )
    ax.set_title(f"{metric.upper()} — Preprocessing × Model", fontsize=13)
    ax.set_xlabel("Model", fontsize=11)
    ax.set_ylabel("Preprocessing Method", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("AUROC heatmap saved: %s", save_path)


# ---------------------------------------------------------------------------
# Tier 3 — Critical difference diagram
# ---------------------------------------------------------------------------

def plot_critical_difference_diagram(
    results_df: pd.DataFrame,
    save_path: str,
    metric: str = "auroc",
):
    """
    Draws a critical difference diagram (Demsar, 2006).
    Ranks methods by mean metric; connects those NOT significantly different.
    """
    methods = results_df["method"].unique()
    n_methods = len(methods)

    # Mean rank per method (higher metric = lower rank number = better)
    mean_scores = results_df.groupby("method")[metric].mean().sort_values(ascending=False)
    ranks = {m: i + 1 for i, m in enumerate(mean_scores.index)}

    fig, ax = plt.subplots(figsize=(10, max(4, n_methods * 0.5)))
    ax.set_xlim(0.5, n_methods + 0.5)
    ax.set_ylim(-1, 2)
    ax.set_xticks(range(1, n_methods + 1))
    ax.set_xlabel("Average Rank (1 = best)", fontsize=11)
    ax.set_title(f"Critical Difference Diagram — {metric.upper()}", fontsize=13)
    ax.spines[["left", "right", "bottom"]].set_visible(False)
    ax.yaxis.set_visible(False)

    for method, rank in ranks.items():
        ax.plot(rank, 1, "o", color="#2c3e50", markersize=8)
        ax.text(rank, 1.15, method, ha="center", va="bottom",
                fontsize=8, rotation=45)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("CD diagram saved: %s", save_path)


# ---------------------------------------------------------------------------
# Correlation scatter plots
# ---------------------------------------------------------------------------

def plot_correlation_scatter(
    tier1_scores: pd.DataFrame,
    tier3_scores: pd.DataFrame,
    save_path: str,
):
    """
    Scatter: each Tier 1 metric (x) vs AUROC (y), one panel per metric.
    Annotated with Spearman rho and p-value.
    """
    from scipy.stats import spearmanr

    tier1_metrics = [c for c in tier1_scores.columns if c != "method"]
    n = len(tier1_metrics)
    cols = 3
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4))
    axes = np.array(axes).flatten()

    merged = tier1_scores.merge(tier3_scores, on="method")

    for i, metric in enumerate(tier1_metrics):
        ax = axes[i]
        x = merged[metric].values
        y = merged["auroc"].values
        ax.scatter(x, y, color="#2980b9", alpha=0.7)
        for _, row in merged.iterrows():
            ax.annotate(row["method"], (row[metric], row["auroc"]),
                        fontsize=6, alpha=0.7)
        rho, p = spearmanr(x, y)
        ax.set_xlabel(metric, fontsize=9)
        ax.set_ylabel("Mean AUROC", fontsize=9)
        ax.set_title(f"{metric}\nSpearman rho={rho:.3f}, p={p:.3f}", fontsize=9)
        ax.grid(alpha=0.3)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Tier 1 Metrics vs Classification Performance (AUROC)", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Correlation scatter saved: %s", save_path)


# ---------------------------------------------------------------------------
# Grad-CAM panel
# ---------------------------------------------------------------------------

def plot_gradcam_panel(
    images: list,
    gradcams: list,
    method_names: list,
    save_path: str,
):
    """
    Grid: rows = preprocessing methods, cols = sample images.
    Each cell = original image with Grad-CAM overlay.
    images   : list of BGR np.ndarray
    gradcams : list of heatmap np.ndarray (same length as images)
    """
    import cv2

    n_methods = len(method_names)
    n_images  = len(images) // n_methods if n_methods > 0 else 1

    fig, axes = plt.subplots(n_methods, n_images,
                             figsize=(n_images * 3, n_methods * 3))
    if n_methods == 1:
        axes = [axes]
    if n_images == 1:
        axes = [[ax] for ax in axes]

    for r, method in enumerate(method_names):
        for c in range(n_images):
            idx = r * n_images + c
            if idx >= len(images):
                break
            img = images[idx][:, :, ::-1]   # BGR -> RGB
            cam = gradcams[idx]
            heatmap = cv2.applyColorMap(
                (cam * 255).astype(np.uint8), cv2.COLORMAP_JET
            )[:, :, ::-1]
            overlay = (0.6 * img + 0.4 * heatmap).astype(np.uint8)
            axes[r][c].imshow(overlay)
            axes[r][c].axis("off")
            if c == 0:
                axes[r][c].set_ylabel(method, fontsize=8)

    plt.suptitle("Grad-CAM: Preprocessing Methods vs Attention", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Grad-CAM panel saved: %s", save_path)


# ---------------------------------------------------------------------------
# Augmentation comparison bar chart
# ---------------------------------------------------------------------------

def plot_augmentation_comparison(results_df: pd.DataFrame, save_path: str):
    """
    Grouped bar chart: x = augmentation, bars grouped by preprocessing method.
    """
    pivot = results_df.groupby(["augmentation", "preprocess_method"])["auroc"].mean().unstack()

    ax = pivot.plot(kind="bar", figsize=(16, 6), colormap="tab10",
                    edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Augmentation Strategy", fontsize=11)
    ax.set_ylabel("Mean AUROC", fontsize=11)
    ax.set_title("Augmentation Impact by Preprocessing Method", fontsize=13)
    ax.legend(title="Preprocessing", bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Augmentation comparison saved: %s", save_path)
