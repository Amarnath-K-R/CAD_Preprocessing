"""
Phase 1 — Script 01
Apply all 11 preprocessing methods to all images and save to disk.

Outputs:
    preprocessed/{method}/CAD/{patient_id}/{filename}
    preprocessed/{method}/Normal/{patient_id}/{filename}
    preprocessed/lab_norm_stats.npz

Usage:
    python scripts/phase1_preprocessing/01_apply_preprocessing.py
    python scripts/phase1_preprocessing/01_apply_preprocessing.py --dry-run
    python scripts/phase1_preprocessing/01_apply_preprocessing.py --methods clahe ben_graham
"""

import argparse
import logging
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from src.config import (
    IMAGE_SIZE, PREPROCESSING_METHODS, PREPROCESSED_ROOT,
    PHASE1_RESULTS, RANDOM_SEED,
)
from src.data_loader import scan_dataset
from src.preprocessing import get_preprocessing_fn, apply_lab_normalization, get_lab_norm_fn

# ---------------------------------------------------------------------------
# Logging setup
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
        logging.FileHandler(LOGS_DIR / "01_apply_preprocessing.txt", mode="w"),
    ],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _out_path(row, method: str) -> Path:
    return (
        Path(PREPROCESSED_ROOT) / method
        / row["class_name"] / row["patient_id"] / row["filename"]
    )


def _process_one(row, fn, method: str, dry_run: bool) -> str | None:
    """Process and save one image. Returns error message or None."""
    dst = _out_path(row, method)
    if dst.exists():
        return None  # already done (resume support)

    try:
        img = cv2.imread(row["image_path"])
        if img is None:
            return f"cv2 returned None: {row['image_path']}"
        result = fn(img)
        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst), result)
    except Exception as exc:
        return f"{row['image_path']}: {exc}"

    return None


def _compute_lab_stats(df) -> tuple[np.ndarray, np.ndarray]:
    """Compute LAB mean/std across the full dataset for lab_norm."""
    logger.info("Computing LAB stats for lab_norm (full dataset)...")
    means, stds = [], []
    errors = 0
    for _, row in tqdm(df.iterrows(), total=len(df), desc="LAB stats"):
        try:
            img = cv2.imread(row["image_path"])
            if img is None:
                errors += 1
                continue
            img = cv2.resize(img, IMAGE_SIZE)
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
            means.append(lab.reshape(-1, 3).mean(axis=0))
            stds.append(lab.reshape(-1, 3).std(axis=0))
        except Exception as exc:
            logger.warning("LAB stats error on %s: %s", row["image_path"], exc)
            errors += 1

    if errors:
        logger.warning("LAB stats: %d images skipped due to errors", errors)

    target_mean = np.mean(means, axis=0)
    target_std  = np.mean(stds,  axis=0)
    logger.info("LAB target mean: %s", target_mean)
    logger.info("LAB target std : %s", target_std)
    return target_mean, target_std


def _save_gallery(df, methods: list[str], n_patients: int = 5):
    """Save a side-by-side gallery of one image per method for N random patients."""
    random.seed(RANDOM_SEED)
    sample_patients = random.sample(df["patient_id"].unique().tolist(), min(n_patients, df["patient_id"].nunique()))

    gallery_dir = RESULTS_DIR / "gallery"
    gallery_dir.mkdir(exist_ok=True)

    for pid in sample_patients:
        rows = df[df["patient_id"] == pid]
        row  = rows.iloc[0]

        panels = []
        for method in methods:
            src = _out_path(row, method)
            if not src.exists():
                continue
            img = cv2.imread(str(src))
            if img is None:
                continue
            # Label the image
            cv2.putText(img, method, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2)
            panels.append(img)

        if not panels:
            continue

        # Stack horizontally; resize all to same height
        h = panels[0].shape[0]
        panels = [cv2.resize(p, (h, h)) for p in panels]
        gallery = np.concatenate(panels, axis=1)
        out = gallery_dir / f"patient_{pid}_gallery.jpg"
        cv2.imwrite(str(out), gallery)
        logger.info("Gallery saved: %s", out)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Apply all preprocessing methods")
    parser.add_argument("--dry-run", action="store_true",
                        help="Process 10 images only, do not save to disk")
    parser.add_argument("--methods", nargs="+", default=PREPROCESSING_METHODS,
                        help="Subset of methods to run")
    parser.add_argument("--n-jobs", type=int, default=8,
                        help="Parallel workers for joblib")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Phase 1 — Script 01: Apply Preprocessing")
    logger.info("dry_run=%s | methods=%s | n_jobs=%s", args.dry_run, args.methods, args.n_jobs)
    logger.info("=" * 60)

    # Scan dataset
    df = scan_dataset()
    if args.dry_run:
        df = df.head(10)
        logger.info("DRY RUN: using %d images", len(df))

    # ---------------------------------------------------------------------------
    # lab_norm stats (two-pass: compute first, apply second)
    # ---------------------------------------------------------------------------
    stats_path = Path(PREPROCESSED_ROOT) / "lab_norm_stats.npz"
    if "lab_norm" in args.methods:
        if stats_path.exists():
            logger.info("Loading existing LAB stats from %s", stats_path)
            d = np.load(stats_path)
            target_mean = d["mean"]
            target_std  = d["std"]
        else:
            target_mean, target_std = _compute_lab_stats(df)
            if not args.dry_run:
                stats_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(stats_path, mean=target_mean, std=target_std)
                logger.info("LAB stats saved to %s", stats_path)

    # ---------------------------------------------------------------------------
    # Process each method
    # ---------------------------------------------------------------------------
    total_start = time.time()

    for method in args.methods:
        logger.info("-" * 50)
        logger.info("Method: %s", method)
        t0 = time.time()

        if method == "lab_norm":
            fn = get_lab_norm_fn(target_mean, target_std)
        else:
            fn = get_preprocessing_fn(method)

        rows = [row for _, row in df.iterrows()]

        errors = Parallel(n_jobs=args.n_jobs, prefer="threads")(
            delayed(_process_one)(row, fn, method, args.dry_run)
            for row in tqdm(rows, desc=method)
        )

        n_errors = sum(1 for e in errors if e is not None)
        for e in errors:
            if e:
                logger.warning("Error: %s", e)

        elapsed = time.time() - t0
        logger.info(
            "Method %s done — %d images | %d errors | %.1fs",
            method, len(rows), n_errors, elapsed,
        )

    logger.info("=" * 60)
    logger.info("All methods done in %.1fs", time.time() - total_start)

    # Save gallery (skip on dry-run)
    if not args.dry_run:
        logger.info("Saving sample gallery...")
        _save_gallery(df, args.methods)

    logger.info("Output root: %s", PREPROCESSED_ROOT)
    logger.info("DONE")


if __name__ == "__main__":
    main()
