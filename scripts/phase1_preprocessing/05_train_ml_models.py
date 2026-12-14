"""
Phase 1 - Script 05
Train ML models (SVM, Random Forest, XGBoost) on handcrafted features.
Runs 5-fold patient-level cross-validation per preprocessing method.

Inputs:
    results/features/{method}_features.npz  (from script 03)

Outputs:
    results/tier3_ml_metrics.csv    -- one row per (method, model, fold)
    results/tier3_ml_summary.csv    -- mean +/- std per (method, model)

Usage:
    python scripts/phase1_preprocessing/05_train_ml_models.py --dry-run
    python scripts/phase1_preprocessing/05_train_ml_models.py
    python scripts/phase1_preprocessing/05_train_ml_models.py --methods raw clahe --models random_forest xgboost
"""

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from src.config import (
    ML_MODELS, PHASE1_RESULTS, PREPROCESSING_METHODS, RANDOM_SEED,
)
from src.data_loader import scan_dataset, get_patient_splits
from src.models.ml_models import get_ml_model
from src.utils.metrics import compute_classification_metrics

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
        logging.FileHandler(LOGS_DIR / "05_train_ml_models.txt", mode="w"),
    ],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="1 method, 1 fold, 500-sample subsample")
    parser.add_argument("--methods", nargs="+", default=PREPROCESSING_METHODS)
    parser.add_argument("--models",  nargs="+", default=ML_MODELS)
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Phase 1 - Script 05: Train ML Models")
    logger.info("dry_run=%s | methods=%s | models=%s",
                args.dry_run, args.methods, args.models)
    logger.info("=" * 60)

    # --- Patient splits (shared across methods) ---
    df = scan_dataset()
    splits = get_patient_splits(df)

    methods = args.methods[:1] if args.dry_run else args.methods
    n_folds = 1              if args.dry_run else len(splits)

    records     = []
    total_start = time.time()

    for method in methods:
        npz_path = FEATURES_DIR / f"{method}_features.npz"
        if not npz_path.exists():
            logger.warning("Missing features for %s — run script 03 first", method)
            continue

        logger.info("-" * 50)
        logger.info("Method: %s", method)

        data   = np.load(npz_path, allow_pickle=True)
        X_all  = data["X"].astype(np.float32)
        y_all  = data["y"].astype(np.int32)
        pid_all = data["patient_ids"].astype(str)

        for fold_idx in range(n_folds):
            sp = splits[fold_idx]
            fold = sp["fold"]

            train_pids = set(map(str, sp["train_patients"] + sp["val_patients"]))
            test_pids  = set(map(str, sp["test_patients"]))

            train_mask = np.array([p in train_pids for p in pid_all])
            test_mask  = np.array([p in test_pids  for p in pid_all])

            X_train, y_train = X_all[train_mask], y_all[train_mask]
            X_test,  y_test  = X_all[test_mask],  y_all[test_mask]

            if args.dry_run:
                rng = np.random.default_rng(RANDOM_SEED)
                n_sub = min(500, len(X_train))
                idx   = rng.choice(len(X_train), n_sub, replace=False)
                X_train, y_train = X_train[idx], y_train[idx]
                n_sub_t = min(200, len(X_test))
                idx_t   = rng.choice(len(X_test), n_sub_t, replace=False)
                X_test, y_test = X_test[idx_t], y_test[idx_t]

            logger.info(
                "  Fold %d — train: %d | test: %d | CAD_train: %d | CAD_test: %d",
                fold, len(X_train), len(X_test),
                int((y_train == 0).sum()), int((y_test == 0).sum()),
            )

            for model_name in args.models:
                t0 = time.time()
                logger.info("    Fitting %s...", model_name)

                model = get_ml_model(model_name, y_train=y_train)

                try:
                    model.fit(X_train, y_train)
                    y_proba = model.predict_proba(X_test)[:, 0]  # P(CAD) = class 0
                    metrics = compute_classification_metrics(
                        y_true=(y_test == 0).astype(int),  # CAD=positive
                        y_proba=y_proba,
                    )
                except Exception as exc:
                    logger.error("    %s fold %d FAILED: %s", model_name, fold, exc)
                    metrics = {k: float("nan") for k in
                               ["auroc","auprc","sensitivity","specificity","f1","balanced_accuracy"]}

                elapsed = time.time() - t0
                logger.info(
                    "    %s fold %d — AUROC=%.4f | F1=%.4f | %.1fs",
                    model_name, fold,
                    metrics.get("auroc", float("nan")),
                    metrics.get("f1",    float("nan")),
                    elapsed,
                )

                records.append({
                    "method": method,
                    "model":  model_name,
                    "fold":   fold,
                    **metrics,
                })

    if not records:
        logger.error("No results — did script 03 run first?")
        sys.exit(1)

    df_out = pd.DataFrame(records)
    metric_cols = ["auroc", "auprc", "sensitivity", "specificity", "f1", "balanced_accuracy"]

    csv_path = RESULTS_DIR / "tier3_ml_metrics.csv"
    df_out.to_csv(csv_path, index=False)
    logger.info("Saved: %s", csv_path)

    # --- Summary: mean +/- std across folds ---
    summary = (
        df_out.groupby(["method", "model"])[metric_cols]
        .agg(["mean", "std"])
        .round(4)
    )
    summary_path = RESULTS_DIR / "tier3_ml_summary.csv"
    summary.to_csv(summary_path)

    mean_only = df_out.groupby(["method", "model"])[metric_cols].mean().round(4)
    logger.info("Summary (mean AUROC across folds):\n%s",
                mean_only["auroc"].unstack("model").to_string())

    logger.info("=" * 60)
    logger.info("Script 05 done in %.1fs", time.time() - total_start)
    logger.info("DONE")


if __name__ == "__main__":
    main()
