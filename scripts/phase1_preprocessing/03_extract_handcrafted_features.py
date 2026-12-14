"""
Phase 1 — Script 03
Extract HOG + LBP + GLCM + color histogram features for all images
under all preprocessing methods. Save as .npz per method.

Outputs (in scripts/phase1_preprocessing/results/features/):
    {method}_features.npz  — X (N,D), y (N,), patient_ids (N,), feature_dim

Usage:
    python scripts/phase1_preprocessing/03_extract_handcrafted_features.py
    python scripts/phase1_preprocessing/03_extract_handcrafted_features.py --dry-run
    python scripts/phase1_preprocessing/03_extract_handcrafted_features.py --methods clahe raw
"""

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from src.config import (
    FEATURE_CONFIG, PHASE1_RESULTS, PREPROCESSED_ROOT,
    PREPROCESSING_METHODS,
)
from src.data_loader import scan_dataset
from src.feature_extraction import extract_all_features, get_feature_dim

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
RESULTS_DIR  = Path(PHASE1_RESULTS)
FEATURES_DIR = RESULTS_DIR / "features"
LOGS_DIR     = RESULTS_DIR / "logs"

for d in [RESULTS_DIR, FEATURES_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOGS_DIR / "03_extract_handcrafted_features.txt", mode="w"),
    ],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-image worker
# ---------------------------------------------------------------------------

def _extract_one(row, method: str, preprocessed_root: Path):
    """
    Returns (feature_vector, label, patient_id) or None on failure.
    """
    img_path = (
        preprocessed_root / method
        / row["class_name"] / row["patient_id"] / row["filename"]
    )

    if not img_path.exists():
        return None

    try:
        img = cv2.imread(str(img_path))
        if img is None:
            return None
        features = extract_all_features(img, FEATURE_CONFIG)
        return (features, int(row["label"]), str(row["patient_id"]))
    except Exception as exc:
        logger.warning("Error on %s / %s: %s", method, row["filename"], exc)
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Extract handcrafted features")
    parser.add_argument("--dry-run", action="store_true",
                        help="Process 20 images per method only")
    parser.add_argument("--methods", nargs="+", default=PREPROCESSING_METHODS)
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Phase 1 — Script 03: Extract Handcrafted Features")
    logger.info("dry_run=%s | n_jobs=%s", args.dry_run, args.n_jobs)
    logger.info("=" * 60)

    # Feature vector dimensionality
    feat_dim = get_feature_dim(FEATURE_CONFIG)
    logger.info("Feature vector dimension: %d", feat_dim)
    logger.info("  HOG + LBP + GLCM + ColorHist")

    df_all = scan_dataset()
    if args.dry_run:
        df_all = df_all.head(20)
        logger.info("DRY RUN: %d images", len(df_all))

    preprocessed_root = Path(PREPROCESSED_ROOT)
    total_start = time.time()

    for method in args.methods:
        out_path = FEATURES_DIR / f"{method}_features.npz"

        if out_path.exists() and not args.dry_run:
            logger.info("Skipping %s — already exists: %s", method, out_path)
            continue

        logger.info("-" * 50)
        logger.info("Method: %s", method)
        t0 = time.time()

        rows = [row for _, row in df_all.iterrows()]

        results = Parallel(n_jobs=args.n_jobs, prefer="processes")(
            delayed(_extract_one)(row, method, preprocessed_root)
            for row in tqdm(rows, desc=method)
        )

        valid = [r for r in results if r is not None]
        n_errors = len(rows) - len(valid)

        if not valid:
            logger.warning("No features extracted for method %s — skipping save", method)
            continue

        X           = np.array([v[0] for v in valid], dtype=np.float32)
        y           = np.array([v[1] for v in valid], dtype=np.int32)
        patient_ids = np.array([v[2] for v in valid])

        if not args.dry_run:
            np.savez_compressed(
                out_path,
                X=X,
                y=y,
                patient_ids=patient_ids,
                feature_dim=np.array([feat_dim]),
            )

        elapsed = time.time() - t0
        logger.info(
            "Method %s — %d images | dim=%d | errors=%d | %.1fs | saved=%s",
            method, len(valid), X.shape[1], n_errors, elapsed,
            str(out_path) if not args.dry_run else "DRY RUN (not saved)",
        )

    logger.info("=" * 60)
    logger.info("All methods done in %.1fs", time.time() - total_start)
    logger.info("Features dir: %s", FEATURES_DIR)
    logger.info("DONE")


if __name__ == "__main__":
    main()
