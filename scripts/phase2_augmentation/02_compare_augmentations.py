"""
Phase 2 - Script 02
Compare augmentation strategies: statistical tests + visualisations.

Inputs:
    results/aug_dl_metrics.csv   (from script 01)

Outputs:
    results/augmentation_summary.csv          -- mean +/- std per (augmentation, model)
    results/augmentation_statistical_tests.csv -- Friedman + pairwise Wilcoxon
    results/augmentation_comparison.png        -- grouped bar chart (aug x preprocess)
    results/augmentation_heatmap.png           -- mean AUROC heatmap (aug x model)
    results/augmentation_boxplot.png           -- AUROC box plot per augmentation
    results/best_pipeline.json                 -- best (preprocess, augmentation, model) combo

Usage:
    python scripts/phase2_augmentation/02_compare_augmentations.py
    python scripts/phase2_augmentation/02_compare_augmentations.py --dry-run
"""

import argparse
import json
import logging
import sys
import time
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import friedmanchisquare

from src.config import PHASE2_RESULTS
from src.utils.stats import bonferroni_correction, nemenyi_posthoc, wilcoxon_pairwise
from src.utils.visualization import plot_augmentation_comparison

# ---------------------------------------------------------------------------
RESULTS_DIR = Path(PHASE2_RESULTS)
LOGS_DIR    = RESULTS_DIR / "logs"

for d in [RESULTS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOGS_DIR / "02_compare_augmentations.txt", mode="w"),
    ],
)
logger = logging.getLogger(__name__)

METRIC_COLS = ["auroc", "auprc", "sensitivity", "specificity", "f1", "balanced_accuracy"]
INPUT_CSV   = RESULTS_DIR / "aug_dl_metrics.csv"


# ---------------------------------------------------------------------------

def _load_results() -> pd.DataFrame:
    if not INPUT_CSV.exists():
        logger.error("Missing input: %s — run script 01 first.", INPUT_CSV)
        sys.exit(1)
    df = pd.read_csv(INPUT_CSV)
    logger.info("Loaded %s: %d rows, augmentations=%s",
                INPUT_CSV.name, len(df), sorted(df["augmentation"].unique()))
    return df


def _friedman_per_metric(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Friedman test across augmentation methods, stratified by model."""
    rows = []
    for model in sorted(df["model"].unique()):
        sub = df[df["model"] == model]
        pivot = sub.pivot_table(index="fold", columns="augmentation", values=metric)
        pivot = pivot.dropna(axis=1)
        if pivot.shape[1] < 3:
            logger.warning("Skipping Friedman for model=%s metric=%s: too few augmentations",
                           model, metric)
            continue
        stat, p = friedmanchisquare(*[pivot[c].values for c in pivot.columns])
        rows.append({
            "model": model,
            "metric": metric,
            "friedman_stat": round(float(stat), 4),
            "p_value": round(float(p), 4),
            "significant": p < 0.05,
        })
    return pd.DataFrame(rows)


def _wilcoxon_pairwise_all(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """
    Pairwise Wilcoxon signed-rank tests between all augmentation pairs,
    per model. Applies Bonferroni correction within each model.
    """
    rows = []
    for model in sorted(df["model"].unique()):
        sub = df[df["model"] == model]
        augs = sorted(sub["augmentation"].unique())
        pairs = list(combinations(augs, 2))
        p_values = []

        for aug_a, aug_b in pairs:
            scores_a = sub[sub["augmentation"] == aug_a].sort_values("fold")[metric].values
            scores_b = sub[sub["augmentation"] == aug_b].sort_values("fold")[metric].values
            min_len  = min(len(scores_a), len(scores_b))
            if min_len < 2:
                p_values.append(1.0)
                continue
            _, p = wilcoxon_pairwise(scores_a[:min_len], scores_b[:min_len])
            p_values.append(p)

        significant = bonferroni_correction(p_values)

        for (aug_a, aug_b), p, sig in zip(pairs, p_values, significant):
            rows.append({
                "model":         model,
                "metric":        metric,
                "augmentation_a": aug_a,
                "augmentation_b": aug_b,
                "p_value":       round(float(p), 4),
                "significant_bonferroni": sig,
            })

    return pd.DataFrame(rows)


def _plot_heatmap(df: pd.DataFrame, save_path: str):
    """Mean AUROC heatmap: rows = augmentation, cols = model."""
    pivot = df.groupby(["augmentation", "model"])["auroc"].mean().unstack("model").round(3)

    fig, ax = plt.subplots(figsize=(max(6, len(pivot.columns) * 1.8), max(5, len(pivot) * 0.55)))
    sns.heatmap(
        pivot, annot=True, fmt=".3f", cmap="YlOrRd",
        linewidths=0.5, linecolor="white",
        vmin=pivot.values.min() - 0.01,
        ax=ax,
    )
    ax.set_title("Mean AUROC — Augmentation × Model", fontsize=13)
    ax.set_xlabel("Model", fontsize=11)
    ax.set_ylabel("Augmentation", fontsize=11)
    ax.tick_params(axis="x", rotation=30)
    ax.tick_params(axis="y", rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Heatmap saved: %s", save_path)


def _plot_boxplot(df: pd.DataFrame, save_path: str):
    """AUROC box plot per augmentation, coloured by model."""
    aug_order = (
        df.groupby("augmentation")["auroc"].mean()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig, ax = plt.subplots(figsize=(max(10, len(aug_order) * 1.1), 6))
    sns.boxplot(
        data=df, x="augmentation", y="auroc", hue="model",
        order=aug_order, palette="tab10", linewidth=0.8, ax=ax,
    )
    ax.set_title("AUROC Distribution by Augmentation Strategy", fontsize=13)
    ax.set_xlabel("Augmentation", fontsize=11)
    ax.set_ylabel("AUROC", fontsize=11)
    ax.tick_params(axis="x", rotation=45)
    ax.legend(title="Model", bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Boxplot saved: %s", save_path)


def _find_best_pipeline(df: pd.DataFrame) -> dict:
    """Identify (preprocess_method, augmentation, model) with highest mean AUROC."""
    group_cols = ["preprocess_method", "augmentation", "model"]
    existing = [c for c in group_cols if c in df.columns]
    mean_auroc = df.groupby(existing)["auroc"].mean()
    best_idx   = mean_auroc.idxmax()

    if isinstance(best_idx, tuple):
        best = dict(zip(existing, best_idx))
    else:
        best = {existing[0]: best_idx}

    best["mean_auroc"] = round(float(mean_auroc.max()), 4)
    return best


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Skip slow Nemenyi post-hoc and some plots")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Phase 2 - Script 02: Compare Augmentation Strategies")
    logger.info("=" * 60)
    t_start = time.time()

    df = _load_results()

    # --- Summary: mean ± std ---
    existing_metrics = [c for c in METRIC_COLS if c in df.columns]
    group_cols = [c for c in ["augmentation", "preprocess_method", "model"] if c in df.columns]
    summary = df.groupby(group_cols)[existing_metrics].agg(["mean", "std"]).round(4)
    summary_path = RESULTS_DIR / "augmentation_summary.csv"
    summary.to_csv(summary_path)
    logger.info("Summary saved: %s", summary_path)

    auroc_table = (
        df.groupby(["augmentation", "model"])["auroc"].mean().round(4).unstack("model")
        if "model" in df.columns else
        df.groupby("augmentation")["auroc"].mean().round(4)
    )
    logger.info("Mean AUROC (augmentation × model):\n%s", auroc_table.to_string())

    # --- Statistical tests ---
    test_frames = []

    # Friedman test per metric
    friedman_frames = []
    for metric in existing_metrics:
        fdf = _friedman_per_metric(df, metric)
        friedman_frames.append(fdf)
    if friedman_frames:
        friedman_df = pd.concat(friedman_frames, ignore_index=True)
        test_frames.append(friedman_df.assign(test="friedman"))
        logger.info("Friedman results:\n%s", friedman_df.to_string(index=False))

    # Pairwise Wilcoxon (with Bonferroni) for AUROC
    if not args.dry_run:
        logger.info("Running pairwise Wilcoxon tests on AUROC...")
        wdf = _wilcoxon_pairwise_all(df, "auroc")
        if not wdf.empty:
            test_frames.append(wdf.assign(test="wilcoxon_bonferroni"))
            sig_pairs = wdf[wdf["significant_bonferroni"]]
            logger.info(
                "Significant augmentation pairs (Bonferroni-corrected): %d / %d",
                len(sig_pairs), len(wdf),
            )
            if not sig_pairs.empty:
                logger.info("\n%s", sig_pairs[
                    ["model","augmentation_a","augmentation_b","p_value"]
                ].to_string(index=False))

    if test_frames:
        stats_path = RESULTS_DIR / "augmentation_statistical_tests.csv"
        pd.concat(test_frames, ignore_index=True).to_csv(stats_path, index=False)
        logger.info("Statistical tests saved: %s", stats_path)

    # --- Plots ---
    plot_augmentation_comparison(df, str(RESULTS_DIR / "augmentation_comparison.png"))
    _plot_heatmap(df, str(RESULTS_DIR / "augmentation_heatmap.png"))

    if not args.dry_run:
        _plot_boxplot(df, str(RESULTS_DIR / "augmentation_boxplot.png"))

    # --- Best pipeline ---
    best = _find_best_pipeline(df)
    best_path = RESULTS_DIR / "best_pipeline.json"
    with open(best_path, "w") as f:
        json.dump(best, f, indent=2)
    logger.info("Best pipeline: %s", best)
    logger.info("Saved: %s", best_path)

    logger.info("=" * 60)
    logger.info("Script 02 done in %.1fs", time.time() - t_start)
    logger.info("DONE")


if __name__ == "__main__":
    main()
