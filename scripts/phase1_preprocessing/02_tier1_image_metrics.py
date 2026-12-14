"""
Phase 1 — Script 02
Compute Tier 1 image quality metrics for every preprocessed image.

Outputs (in scripts/phase1_preprocessing/results/):
    tier1_metrics.csv       — one row per image per method
    tier1_summary.csv       — mean ± std per method per metric
    tier1_boxplots.png      — distribution plots
    tier1_friedman.csv      — Friedman test results per metric

Usage:
    python scripts/phase1_preprocessing/02_tier1_image_metrics.py
    python scripts/phase1_preprocessing/02_tier1_image_metrics.py --dry-run
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import friedmanchisquare
from tqdm import tqdm

from src.config import PHASE1_RESULTS, PREPROCESSED_ROOT, PREPROCESSING_METHODS
from src.data_loader import scan_dataset
from src.utils.metrics import compute_image_quality_metrics, compute_vessel_bg_ratio

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
RESULTS_DIR = Path(PHASE1_RESULTS)
LOGS_DIR    = RESULTS_DIR / "logs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOGS_DIR / "02_tier1_image_metrics.txt", mode="w"),
    ],
)
logger = logging.getLogger(__name__)

METRIC_COLS = [
    "brisque", "entropy", "edge_density",
    "michelson_contrast", "ssim_vs_raw", "psnr_vs_raw", "vessel_bg_ratio",
]


# ---------------------------------------------------------------------------
# Per-image worker
# ---------------------------------------------------------------------------

def _compute_one(row, method: str, preprocessed_root: Path) -> dict | None:
    raw_path = Path(row["image_path"])
    proc_path = (
        preprocessed_root / method
        / row["class_name"] / row["patient_id"] / row["filename"]
    )

    if not proc_path.exists():
        return None

    try:
        raw  = cv2.imread(str(raw_path))
        proc = cv2.imread(str(proc_path))
        if raw is None or proc is None:
            return None

        # Resize raw to match preprocessed size for fair comparison
        raw = cv2.resize(raw, (proc.shape[1], proc.shape[0]))

        metrics = compute_image_quality_metrics(raw, proc)
        metrics["vessel_bg_ratio"] = compute_vessel_bg_ratio(proc)

        metrics["patient_id"]  = row["patient_id"]
        metrics["label"]       = row["label"]
        metrics["class_name"]  = row["class_name"]
        metrics["image_path"]  = str(proc_path)
        metrics["method"]      = method

        return metrics

    except Exception as exc:
        logger.warning("Error on %s / %s: %s", method, row["filename"], exc)
        return None


# ---------------------------------------------------------------------------
# Boxplot
# ---------------------------------------------------------------------------

def _plot_boxplots(df: pd.DataFrame, save_path: Path):
    methods = df["method"].unique()
    n_metrics = len(METRIC_COLS)
    fig, axes = plt.subplots(2, 4, figsize=(24, 12))
    axes = axes.flatten()

    for i, metric in enumerate(METRIC_COLS):
        ax = axes[i]
        data = [df[df["method"] == m][metric].dropna().values for m in methods]
        ax.boxplot(data, labels=methods, patch_artist=True)
        ax.set_title(metric, fontsize=11)
        ax.set_xticklabels(methods, rotation=45, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    # Hide unused subplot
    axes[-1].set_visible(False)

    plt.suptitle("Tier 1 Image Quality Metrics by Preprocessing Method", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Boxplots saved: %s", save_path)


# ---------------------------------------------------------------------------
# Friedman test
# ---------------------------------------------------------------------------

def _run_friedman(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in METRIC_COLS:
        pivot = (
            df.pivot_table(index="image_path", columns="method", values=metric)
            .dropna()
        )
        if pivot.empty or pivot.shape[1] < 3:
            continue
        try:
            stat, p = friedmanchisquare(*[pivot[c].values for c in pivot.columns])
            rows.append({"metric": metric, "friedman_stat": stat, "p_value": p,
                         "significant": p < 0.05})
            logger.info("Friedman [%s]: stat=%.3f, p=%.4f %s",
                        metric, stat, p, "**" if p < 0.05 else "")
        except Exception as exc:
            logger.warning("Friedman failed for %s: %s", metric, exc)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Compute Tier 1 image quality metrics")
    parser.add_argument("--dry-run", action="store_true",
                        help="Process 10 images per method only")
    parser.add_argument("--methods", nargs="+", default=PREPROCESSING_METHODS)
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Phase 1 — Script 02: Tier 1 Image Quality Metrics")
    logger.info("dry_run=%s | methods=%s", args.dry_run, args.methods)
    logger.info("=" * 60)

    df_all = scan_dataset()
    if args.dry_run:
        df_all = df_all.head(10)
        logger.info("DRY RUN: %d images", len(df_all))

    preprocessed_root = Path(PREPROCESSED_ROOT)
    records = []

    for method in args.methods:
        logger.info("Processing method: %s", method)
        rows = [row for _, row in df_all.iterrows()]

        results = Parallel(n_jobs=args.n_jobs, prefer="processes")(
            delayed(_compute_one)(row, method, preprocessed_root)
            for row in tqdm(rows, desc=method)
        )

        valid = [r for r in results if r is not None]
        records.extend(valid)
        logger.info("  %s: %d/%d images computed", method, len(valid), len(rows))

    if not records:
        logger.error("No metrics computed — did script 01 run first?")
        sys.exit(1)

    metrics_df = pd.DataFrame(records)

    # --- Save raw metrics ---
    csv_path = RESULTS_DIR / "tier1_metrics.csv"
    metrics_df.to_csv(csv_path, index=False)
    logger.info("Saved: %s  (%d rows)", csv_path, len(metrics_df))

    # --- Summary (mean ± std per method per metric) ---
    summary = (
        metrics_df.groupby("method")[METRIC_COLS]
        .agg(["mean", "std"])
        .round(4)
    )
    summary.to_csv(RESULTS_DIR / "tier1_summary.csv")
    logger.info("Summary:\n%s", summary.to_string())

    # --- Boxplots ---
    if not args.dry_run:
        _plot_boxplots(metrics_df, RESULTS_DIR / "tier1_boxplots.png")

    # --- Friedman test ---
    friedman_df = _run_friedman(metrics_df)
    if not friedman_df.empty:
        friedman_df.to_csv(RESULTS_DIR / "tier1_friedman.csv", index=False)
        logger.info("Friedman results saved.")

    logger.info("=" * 60)
    logger.info("Script 02 DONE")


if __name__ == "__main__":
    main()
