"""
Phase 3 - Script 01
Spearman correlation between Tier 1 / Tier 2 metrics and
Tier 3 classification performance (AUROC) across preprocessing methods.

Inputs:
    phase1/results/tier1_metrics.csv
    phase1/results/tier2_metrics.csv
    phase1/results/tier3_combined.csv

Outputs:
    results/correlation_tier1_vs_tier3.csv
    results/correlation_tier2_vs_tier3.csv
    results/correlation_results.csv          (combined, backwards-compatible)
    results/correlation_scatter.png

Usage:
    python scripts/phase3_correlation/01_correlation_analysis.py
    python scripts/phase3_correlation/01_correlation_analysis.py --dry-run
"""

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import PHASE1_RESULTS, PHASE3_RESULTS
from src.utils.visualization import plot_correlation_scatter

# ---------------------------------------------------------------------------
RESULTS_DIR   = Path(PHASE3_RESULTS)
PHASE1_DIR    = Path(PHASE1_RESULTS)
LOGS_DIR      = RESULTS_DIR / "logs"

for d in [RESULTS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOGS_DIR / "01_correlation_analysis.txt", mode="w"),
    ],
)
logger = logging.getLogger(__name__)

TIER1_METRICS = [
    "brisque", "entropy", "edge_density",
    "michelson_contrast", "ssim_vs_raw", "psnr_vs_raw",
]
TIER2_METRICS = [
    "fisher_discriminant_ratio", "silhouette_score", "davies_bouldin_index",
]


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Phase 3 - Script 01: Correlation Analysis")
    logger.info("=" * 60)
    t_start = time.time()

    # --- Load Tier 1 ---
    t1_path = PHASE1_DIR / "tier1_metrics.csv"
    if not t1_path.exists():
        logger.error("Missing tier1_metrics.csv — run Phase 1 script 02 first.")
        sys.exit(1)
    t1_df = pd.read_csv(t1_path)
    existing_t1 = [c for c in TIER1_METRICS if c in t1_df.columns]
    tier1_mean = t1_df.groupby("method")[existing_t1].mean().reset_index()
    logger.info("Tier 1: %d methods, metrics: %s", len(tier1_mean), existing_t1)

    # --- Load Tier 3 ---
    t3_path = PHASE1_DIR / "tier3_combined.csv"
    if not t3_path.exists():
        logger.error("Missing tier3_combined.csv — run Phase 1 script 07 first.")
        sys.exit(1)
    t3_df = pd.read_csv(t3_path)
    auroc_mean = t3_df.groupby("method")["auroc"].mean().reset_index()
    auroc_mean.columns = ["method", "auroc"]
    logger.info("Tier 3: %d methods, mean AUROC range %.4f–%.4f",
                len(auroc_mean),
                auroc_mean["auroc"].min(),
                auroc_mean["auroc"].max())

    # --- Merge ---
    merged = tier1_mean.merge(auroc_mean, on="method")
    logger.info("Merged: %d methods", len(merged))

    # --- Spearman correlations ---
    records = []
    for metric in existing_t1:
        x = merged[metric].values
        y = merged["auroc"].values
        mask = ~(np.isnan(x) | np.isnan(y))
        if mask.sum() < 3:
            continue
        rho, p = spearmanr(x[mask], y[mask])
        records.append({
            "tier1_metric": metric,
            "spearman_rho": round(rho, 4),
            "p_value":      round(p, 4),
            "significant":  p < 0.05,
            "n_methods":    int(mask.sum()),
        })
        logger.info("  %-25s rho=%.4f  p=%.4f  %s",
                    metric, rho, p, "***" if p < 0.05 else "")

    tier1_corr_df = pd.DataFrame(records).sort_values("spearman_rho", ascending=False)
    tier1_corr_df.to_csv(RESULTS_DIR / "correlation_tier1_vs_tier3.csv", index=False)
    logger.info("Tier 1 correlations:\n%s", tier1_corr_df.to_string(index=False))

    # --- Tier 2 vs Tier 3 ---
    tier2_records = []
    t2_path = PHASE1_DIR / "tier2_metrics.csv"
    if t2_path.exists():
        t2_df = pd.read_csv(t2_path)
        existing_t2 = [c for c in TIER2_METRICS if c in t2_df.columns]
        tier2_mean = t2_df[["method"] + existing_t2].copy() if "method" in t2_df.columns else None
        if tier2_mean is not None:
            merged2 = tier2_mean.merge(auroc_mean, on="method")
            logger.info("Tier 2 vs Tier 3 (%d methods):", len(merged2))
            for metric in existing_t2:
                x = merged2[metric].values
                y = merged2["auroc"].values
                mask = ~(np.isnan(x) | np.isnan(y))
                if mask.sum() < 3:
                    continue
                rho, p = spearmanr(x[mask], y[mask])
                tier2_records.append({
                    "tier2_metric": metric,
                    "spearman_rho": round(rho, 4),
                    "p_value":      round(p, 4),
                    "significant":  p < 0.05,
                    "n_methods":    int(mask.sum()),
                })
                logger.info("  %-35s rho=%.4f  p=%.4f  %s",
                            metric, rho, p, "***" if p < 0.05 else "")
    else:
        logger.warning("tier2_metrics.csv not found — skipping Tier 2 correlation")

    tier2_corr_df = pd.DataFrame(tier2_records).sort_values("spearman_rho", ascending=False)
    tier2_corr_df.to_csv(RESULTS_DIR / "correlation_tier2_vs_tier3.csv", index=False)

    # Combined backwards-compatible output
    t1_renamed = tier1_corr_df.rename(columns={"tier1_metric": "metric"}).assign(tier="tier1")
    t2_renamed = tier2_corr_df.rename(columns={"tier2_metric": "metric"}).assign(tier="tier2")
    combined = pd.concat([t1_renamed, t2_renamed], ignore_index=True)
    combined.to_csv(RESULTS_DIR / "correlation_results.csv", index=False)
    logger.info("Saved correlation CSVs to %s", RESULTS_DIR)

    # --- Plot ---
    if not args.dry_run:
        plot_correlation_scatter(
            tier1_mean, auroc_mean,
            str(RESULTS_DIR / "correlation_scatter.png"),
        )

    logger.info("=" * 60)
    logger.info("Phase 3 Script 01 done in %.1fs", time.time() - t_start)
    logger.info("DONE")


if __name__ == "__main__":
    main()
