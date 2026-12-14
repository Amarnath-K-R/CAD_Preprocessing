"""
Phase 1 - Script 07
Aggregate Tier 3 results (ML + DL), run statistical tests, generate plots.

Inputs:
    results/tier3_ml_metrics.csv   (from script 05)
    results/tier3_dl_metrics.csv   (from script 06)

Outputs:
    results/tier3_combined.csv
    results/tier3_summary.csv           -- mean +/- std per (method, model)
    results/tier3_auroc_heatmap.png
    results/tier3_cd_diagram.png
    results/tier3_correlation_scatter.png
    results/tier3_friedman.csv
    results/tier3_posthoc.csv

Usage:
    python scripts/phase1_preprocessing/07_tier3_aggregate_results.py
    python scripts/phase1_preprocessing/07_tier3_aggregate_results.py --dry-run
"""

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare

from src.config import PHASE1_RESULTS
from src.utils.stats import friedman_test, nemenyi_posthoc
from src.utils.visualization import (
    plot_auroc_heatmap,
    plot_correlation_scatter,
    plot_critical_difference_diagram,
)

# ---------------------------------------------------------------------------
RESULTS_DIR = Path(PHASE1_RESULTS)
LOGS_DIR    = RESULTS_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOGS_DIR / "07_tier3_aggregate_results.txt", mode="w"),
    ],
)
logger = logging.getLogger(__name__)

METRIC_COLS = ["auroc", "auprc", "sensitivity", "specificity", "f1", "balanced_accuracy"]


# ---------------------------------------------------------------------------

def _load_results() -> pd.DataFrame:
    frames = []
    for fname, src in [
        ("tier3_ml_metrics.csv", "ml"),
        ("tier3_dl_metrics.csv", "dl"),
    ]:
        p = RESULTS_DIR / fname
        if p.exists():
            df = pd.read_csv(p)
            df["source"] = src
            frames.append(df)
            logger.info("Loaded %s: %d rows", fname, len(df))
        else:
            logger.warning("Missing: %s", p)

    if not frames:
        logger.error("No results CSVs found — run scripts 05 and 06 first.")
        sys.exit(1)

    return pd.concat(frames, ignore_index=True)


def _friedman_per_metric(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """
    Friedman test across preprocessing methods.
    Groups: methods. Blocks: (model, fold) pairs.
    Returns DataFrame with statistic and p-value.
    """
    results = []
    for model in df["model"].unique():
        sub = df[df["model"] == model]
        # Build matrix: rows=folds, cols=methods
        pivot = sub.pivot_table(index="fold", columns="method", values=metric)
        pivot = pivot.dropna(axis=1)
        if pivot.shape[1] < 3:
            continue
        stat, p = friedmanchisquare(*[pivot[c].values for c in pivot.columns])
        results.append({
            "model": model,
            "metric": metric,
            "friedman_stat": round(stat, 4),
            "p_value": round(p, 4),
            "significant": p < 0.05,
        })
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Skip slow plots, just run stats")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Phase 1 - Script 07: Tier 3 Aggregate Results")
    logger.info("=" * 60)
    t_start = time.time()

    df = _load_results()

    # --- Combined CSV ---
    combined_path = RESULTS_DIR / "tier3_combined.csv"
    df.to_csv(combined_path, index=False)
    logger.info("Saved combined: %s (%d rows)", combined_path, len(df))

    # --- Summary: mean +/- std ---
    existing_metrics = [c for c in METRIC_COLS if c in df.columns]
    summary = df.groupby(["method", "model"])[existing_metrics].agg(["mean", "std"]).round(4)
    summary_path = RESULTS_DIR / "tier3_summary.csv"
    summary.to_csv(summary_path)
    logger.info("Saved summary: %s", summary_path)

    # --- AUROC mean per method x model ---
    auroc_mean = df.groupby(["method", "model"])["auroc"].mean().round(4).unstack("model")
    logger.info("Mean AUROC (method x model):\n%s", auroc_mean.to_string())

    # --- Friedman tests ---
    friedman_frames = []
    for metric in existing_metrics:
        fdf = _friedman_per_metric(df, metric)
        friedman_frames.append(fdf)
    if friedman_frames:
        friedman_df = pd.concat(friedman_frames, ignore_index=True)
        friedman_path = RESULTS_DIR / "tier3_friedman.csv"
        friedman_df.to_csv(friedman_path, index=False)
        logger.info("Friedman results:\n%s", friedman_df.to_string())

        # Post-hoc Nemenyi for significant cases
        posthoc_frames = []
        for _, row in friedman_df[friedman_df["significant"]].iterrows():
            sub = df[df["model"] == row["model"]]
            pivot = sub.pivot_table(index="fold", columns="method", values=row["metric"])
            pivot = pivot.dropna(axis=1)
            ph = nemenyi_posthoc(pivot)
            ph["model"]  = row["model"]
            ph["metric"] = row["metric"]
            posthoc_frames.append(ph)
        if posthoc_frames:
            posthoc_df = pd.concat(posthoc_frames, ignore_index=True)
            posthoc_path = RESULTS_DIR / "tier3_posthoc.csv"
            posthoc_df.to_csv(posthoc_path, index=False)
            logger.info("Post-hoc saved: %s", posthoc_path)

    if not args.dry_run:
        # --- AUROC heatmap ---
        logger.info("Generating AUROC heatmap...")
        plot_auroc_heatmap(
            df, str(RESULTS_DIR / "tier3_auroc_heatmap.png"), metric="auroc"
        )

        # --- Critical difference diagram (best model per method) ---
        logger.info("Generating CD diagram...")
        # Use model with highest mean AUROC overall
        best_model = df.groupby("model")["auroc"].mean().idxmax()
        df_best = df[df["model"] == best_model]
        plot_critical_difference_diagram(
            df_best, str(RESULTS_DIR / "tier3_cd_diagram.png"), metric="auroc"
        )

        # --- Correlation scatter: Tier 1 vs AUROC ---
        tier1_path = RESULTS_DIR / "tier1_metrics.csv"
        if tier1_path.exists():
            logger.info("Generating correlation scatter...")
            tier1_df = pd.read_csv(tier1_path)
            metric_cols_t1 = [
                "brisque", "entropy", "edge_density",
                "michelson_contrast", "ssim_vs_raw", "psnr_vs_raw",
            ]
            existing_t1 = [c for c in metric_cols_t1 if c in tier1_df.columns]
            tier1_mean = tier1_df.groupby("method")[existing_t1].mean().reset_index()
            auroc_mean_df = df.groupby("method")["auroc"].mean().reset_index()
            auroc_mean_df.columns = ["method", "auroc"]
            plot_correlation_scatter(
                tier1_mean,
                auroc_mean_df,
                str(RESULTS_DIR / "tier3_correlation_scatter.png"),
            )

    logger.info("=" * 60)
    logger.info("Script 07 done in %.1fs", time.time() - t_start)
    logger.info("DONE")


if __name__ == "__main__":
    main()
