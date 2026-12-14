"""
Phase 1 — Script 04
Compute Tier 2 feature discriminability metrics on extracted features.
Generates t-SNE and UMAP projections per method.

Inputs:
    results/features/{method}_features.npz  (from script 03)

Outputs:
    results/tier2_metrics.csv
    results/tier2_summary.csv
    results/tier2_tsne_{method}.png  (11 plots)
    results/tier2_umap_{method}.png  (11 plots)

Usage:
    python scripts/phase1_preprocessing/04_tier2_feature_discriminability.py
    python scripts/phase1_preprocessing/04_tier2_feature_discriminability.py --dry-run
"""

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from src.config import PHASE1_RESULTS, PREPROCESSING_METHODS
from src.utils.metrics import compute_feature_discriminability
from src.utils.stats import friedman_test
from src.utils.visualization import plot_tsne, plot_umap

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
RESULTS_DIR  = Path(PHASE1_RESULTS)
FEATURES_DIR = RESULTS_DIR / "features"
LOGS_DIR     = RESULTS_DIR / "logs"

for d in [RESULTS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOGS_DIR / "04_tier2_feature_discriminability.txt", mode="w"),
    ],
)
logger = logging.getLogger(__name__)

SUBSAMPLE = 2000   # max samples for t-SNE/UMAP (speed)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Tier 2 feature discriminability")
    parser.add_argument("--dry-run", action="store_true",
                        help="Skip t-SNE/UMAP plots, compute metrics only")
    parser.add_argument("--methods", nargs="+", default=PREPROCESSING_METHODS)
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Phase 1 — Script 04: Tier 2 Feature Discriminability")
    logger.info("dry_run=%s | methods=%s", args.dry_run, args.methods)
    logger.info("=" * 60)

    records = []
    total_start = time.time()

    for method in args.methods:
        npz_path = FEATURES_DIR / f"{method}_features.npz"

        if not npz_path.exists():
            logger.warning("Missing features for %s — run script 03 first", method)
            continue

        logger.info("-" * 50)
        logger.info("Method: %s", method)
        t0 = time.time()

        data = np.load(npz_path, allow_pickle=True)
        X    = data["X"].astype(np.float32)
        y    = data["y"].astype(np.int32)

        logger.info("  Loaded X=%s, y=%s", X.shape, y.shape)
        logger.info("  Class dist: CAD=%d, Normal=%d",
                    (y == 0).sum(), (y == 1).sum())

        # --- Tier 2 metrics ---
        metrics = compute_feature_discriminability(X, y)
        metrics["method"] = method
        records.append(metrics)

        logger.info(
            "  FDR=%.4f | Silhouette=%.4f | DB=%.4f",
            metrics["fisher_discriminant_ratio"],
            metrics["silhouette_score"],
            metrics["davies_bouldin_index"],
        )

        # --- t-SNE and UMAP (subsample for speed) ---
        if not args.dry_run:
            n = len(X)
            if n > SUBSAMPLE:
                rng = np.random.default_rng(42)
                idx = rng.choice(n, SUBSAMPLE, replace=False)
                X_sub, y_sub = X[idx], y[idx]
            else:
                X_sub, y_sub = X, y

            logger.info("  Generating t-SNE (n=%d)...", len(X_sub))
            plot_tsne(X_sub, y_sub, method,
                      str(RESULTS_DIR / f"tier2_tsne_{method}.png"))

            logger.info("  Generating UMAP (n=%d)...", len(X_sub))
            plot_umap(X_sub, y_sub, method,
                      str(RESULTS_DIR / f"tier2_umap_{method}.png"))

        logger.info("  Done in %.1fs", time.time() - t0)

    if not records:
        logger.error("No results — did script 03 run first?")
        sys.exit(1)

    # --- Save CSVs ---
    df = pd.DataFrame(records)
    tier2_cols = ["fisher_discriminant_ratio", "silhouette_score", "davies_bouldin_index"]

    csv_path = RESULTS_DIR / "tier2_metrics.csv"
    df.to_csv(csv_path, index=False)
    logger.info("Saved: %s", csv_path)

    summary = df.set_index("method")[tier2_cols].round(4)
    summary_path = RESULTS_DIR / "tier2_summary.csv"
    summary.to_csv(summary_path)
    logger.info("Summary:\n%s", summary.to_string())

    # --- Friedman test across methods ---
    if len(records) >= 3:
        for metric in tier2_cols:
            vals = df[metric].dropna().values
            if len(vals) >= 3:
                # Friedman needs (N_subjects x N_methods) — here we have one
                # value per method, so we skip the fold-wise version
                logger.info("Tier 2 %s range: %.4f – %.4f",
                            metric, vals.min(), vals.max())

    logger.info("=" * 60)
    logger.info("Script 04 done in %.1fs", time.time() - total_start)
    logger.info("DONE")


if __name__ == "__main__":
    main()
