"""
Phase 4 - Script 03
Quantifies how much preprocessing changes WHERE models look (spatial consistency).
Compares Grad-CAM maps (CNN models) and attention maps (ViT) across preprocessing methods
for the same sample images.

Inputs:
    results/attention/{method}_vit_sample{i}_attn.npy
    results/gradcam/{method}_{model}_sample{i}_cam.npy

Outputs:
    results/consistency_scores.csv      -- per (image, model, method_a, method_b): iou, pearson
    results/consistency_summary.csv     -- mean IoU per method pair per model
    results/consistency_heatmap.png

Usage:
    python scripts/phase4_explainability/03_consistency_scores.py --dry-run
    python scripts/phase4_explainability/03_consistency_scores.py
"""

import argparse
import itertools
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from src.config import PHASE4_RESULTS, PREPROCESSING_METHODS

# ---------------------------------------------------------------------------
RESULTS_DIR  = Path(PHASE4_RESULTS)
GRADCAM_DIR  = RESULTS_DIR / "gradcam"
ATTN_DIR     = RESULTS_DIR / "attention"
LOGS_DIR     = RESULTS_DIR / "logs"

for d in [RESULTS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOGS_DIR / "03_consistency_scores.txt", mode="w"),
    ],
)
logger = logging.getLogger(__name__)

CNN_MODELS  = ["resnet50", "vgg16", "efficientnet_b3"]
BINARIZE_THRESHOLD = 0.80   # maps are scaled to max 1: pixels >= 80% of the map maximum (not the top 20% of values)


# ---------------------------------------------------------------------------

def _iou(map_a: np.ndarray, map_b: np.ndarray, thresh: float) -> float:
    """Binary IoU between two heatmaps binarized at given threshold."""
    bin_a = map_a >= thresh
    bin_b = map_b >= thresh
    intersection = np.logical_and(bin_a, bin_b).sum()
    union        = np.logical_or(bin_a, bin_b).sum()
    return float(intersection) / float(union) if union > 0 else 0.0


def _pearson(map_a: np.ndarray, map_b: np.ndarray) -> float:
    """Pearson correlation between flattened heatmaps."""
    a = map_a.ravel()
    b = map_b.ravel()
    if np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return float("nan")
    r, _ = pearsonr(a, b)
    return float(r)


def _load_cnn_maps(model_name: str, methods: list, n_samples: int) -> dict:
    """
    Returns dict: {(method, sample_idx): cam_array (224x224 float32)}
    Missing files are silently skipped (returns None for that key).
    """
    maps = {}
    for method in methods:
        for i in range(n_samples):
            p = GRADCAM_DIR / f"{method}_{model_name}_sample{i}_cam.npy"
            if p.exists():
                maps[(method, i)] = np.load(str(p)).astype(np.float32)
    return maps


def _load_vit_maps(methods: list, n_samples: int) -> dict:
    """Returns dict: {(method, sample_idx): attn_array (14x14 float32)}"""
    maps = {}
    for method in methods:
        for i in range(n_samples):
            p = ATTN_DIR / f"{method}_vit_sample{i}_attn.npy"
            if p.exists():
                maps[(method, i)] = np.load(str(p)).astype(np.float32)
    return maps


def _compute_consistency(model_label: str, maps: dict, methods: list) -> list:
    """
    For all method pairs and all sample indices in `maps`, compute IoU and Pearson.
    Returns list of dicts.
    """
    records = []
    method_pairs = list(itertools.combinations(methods, 2))
    # Determine how many samples exist
    sample_indices = sorted({k[1] for k in maps})

    for i in sample_indices:
        for mA, mB in method_pairs:
            camA = maps.get((mA, i))
            camB = maps.get((mB, i))
            if camA is None or camB is None:
                continue
            # Resize to same shape if needed (vit maps are 14x14)
            if camA.shape != camB.shape:
                import cv2
                target = (224, 224)
                camA = cv2.resize(camA, target)
                camB = cv2.resize(camB, target)
            records.append({
                "model":    model_label,
                "sample":   i,
                "method_a": mA,
                "method_b": mB,
                "iou":      round(_iou(camA, camB, BINARIZE_THRESHOLD), 4),
                "pearson":  round(_pearson(camA, camB), 4),
            })
    return records


def _plot_heatmap(summary_df: pd.DataFrame, out_path: str):
    models = summary_df["model"].unique()
    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), squeeze=False)

    for ax, model in zip(axes[0], models):
        sub = summary_df[summary_df["model"] == model]
        # Pivot to square matrix (method_a × method_b)
        pivot = sub.pivot(index="method_a", columns="method_b", values="mean_iou")
        # Make symmetric
        all_methods = sorted(set(pivot.index) | set(pivot.columns))
        full = pd.DataFrame(np.nan, index=all_methods, columns=all_methods)
        for mA in pivot.index:
            for mB in pivot.columns:
                full.loc[mA, mB] = pivot.loc[mA, mB]
                full.loc[mB, mA] = pivot.loc[mA, mB]
        np.fill_diagonal(full.values, 1.0)

        im = ax.imshow(full.values, vmin=0, vmax=1, cmap="YlOrRd", aspect="auto")
        ax.set_xticks(range(len(all_methods)))
        ax.set_yticks(range(len(all_methods)))
        ax.set_xticklabels(all_methods, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(all_methods, fontsize=8)
        ax.set_title(f"{model}\nmean IoU", fontsize=10)
        plt.colorbar(im, ax=ax, fraction=0.046)

    plt.suptitle("Preprocessing Consistency (Grad-CAM / Attention IoU)", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Heatmap saved: %s", out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run",  action="store_true",
                        help="2 methods, 1 CNN model")
    parser.add_argument("--methods",  nargs="+", default=PREPROCESSING_METHODS)
    parser.add_argument("--n-samples", type=int, default=4)
    args = parser.parse_args()

    methods   = args.methods[:2] if args.dry_run else args.methods
    cnn_models = ["resnet50"] if args.dry_run else CNN_MODELS
    n_samples  = args.n_samples

    logger.info("=" * 60)
    logger.info("Phase 4 - Script 03: Consistency Scores")
    logger.info("methods=%s | cnn_models=%s | n_samples=%d",
                methods, cnn_models, n_samples)
    logger.info("=" * 60)
    t_start = time.time()

    all_records = []

    # --- CNN models ---
    for model_name in cnn_models:
        maps = _load_cnn_maps(model_name, methods, n_samples)
        if not maps:
            logger.warning("No Grad-CAM .npy files found for %s — skipping", model_name)
            continue
        records = _compute_consistency(model_name, maps, methods)
        all_records.extend(records)
        logger.info("%s: %d pairwise comparisons", model_name, len(records))

    # --- ViT ---
    vit_maps = _load_vit_maps(methods, n_samples)
    if vit_maps:
        records = _compute_consistency("vit_b16", vit_maps, methods)
        all_records.extend(records)
        logger.info("vit_b16: %d pairwise comparisons", len(records))
    else:
        logger.warning("No ViT attention .npy files found — skipping ViT")

    if not all_records:
        logger.error("No data found. Run scripts 01 and 02 first.")
        sys.exit(1)

    scores_df = pd.DataFrame(all_records)
    scores_path = RESULTS_DIR / "consistency_scores.csv"
    scores_df.to_csv(scores_path, index=False)
    logger.info("Saved: %s (%d rows)", scores_path, len(scores_df))

    # --- Summary ---
    summary = (
        scores_df.groupby(["model", "method_a", "method_b"])
        [["iou", "pearson"]]
        .mean()
        .round(4)
        .reset_index()
        .rename(columns={"iou": "mean_iou", "pearson": "mean_pearson"})
    )
    summary_path = RESULTS_DIR / "consistency_summary.csv"
    summary.to_csv(summary_path, index=False)
    logger.info("Saved: %s", summary_path)

    logger.info("Mean IoU per model (across all method pairs):\n%s",
                summary.groupby("model")["mean_iou"].mean().round(4).to_string())

    # --- Plot ---
    _plot_heatmap(summary, str(RESULTS_DIR / "consistency_heatmap.png"))

    logger.info("=" * 60)
    logger.info("Phase 4 Script 03 done in %.1fs", time.time() - t_start)
    logger.info("DONE")


if __name__ == "__main__":
    main()
