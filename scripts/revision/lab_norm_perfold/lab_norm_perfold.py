"""
LAB Norm. with per-fold target statistics (no test or validation leakage)

Phase 1 script 01 computes one set of LAB target statistics from all images
(preprocessed/lab_norm_stats.npz), which includes the test patients of every fold. This
script recomputes the target statistics separately for each of the 5 benchmark
folds, from that fold's TRAINING patients only (not validation, not test), and
applies them to every image of the dataset (train, validation and test of that fold).

The statistics are computed exactly as in scripts/phase1_preprocessing/
01_apply_preprocessing.py (_compute_lab_stats): each image is resized to IMAGE_SIZE,
converted to LAB, and the target mean and SD are the averages over images of the
per-image channel means and SDs, for all three channels L, a and b. The images are
then made with src.preprocessing.get_lab_norm_fn, as in script 01.

Folds: src.data_loader.get_patient_splits(scan_dataset()), StratifiedGroupKFold(5),
seed 42, grouped by patient (the benchmark splits).

Inputs (read only):
    Data/                                        raw images (via scan_dataset)
Outputs (under OUTPUT_ROOT; derived cohort images: keep them local):
    preprocessed/lab_norm_perfold/stats_fold{k}.npz      mean, std, n_train_patients, n_images_used
    preprocessed/lab_norm_perfold/fold_{k}/{class}/{patient}/{file}   every image, once per fold
    results/lab_norm_perfold/logs/lab_norm_perfold.txt   log (appended)

Then train with train_dl_perfold.py and train_ml_perfold.py (fold k reads fold_{k}).

Usage:
    python scripts/revision/lab_norm_perfold/lab_norm_perfold.py                 # all 5 folds (skips existing images)
    python scripts/revision/lab_norm_perfold/lab_norm_perfold.py --folds 0 1
"""

import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

from src.config import IMAGE_SIZE, OUTPUT_ROOT, PREPROCESSED_ROOT
from src.data_loader import get_patient_splits, scan_dataset
from src.preprocessing import get_lab_norm_fn

OUT_ROOT = Path(PREPROCESSED_ROOT) / "lab_norm_perfold"
REV_DIR = Path(OUTPUT_ROOT) / "results" / "lab_norm_perfold"
LOG_DIR = REV_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout),
              logging.FileHandler(LOG_DIR / "lab_norm_perfold.txt", mode="a")],
)
logger = logging.getLogger("lab_norm_perfold")


def _image_stats(path: str):
    """Per-image LAB channel means and SDs, as in script 01 _compute_lab_stats."""
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.resize(img, IMAGE_SIZE)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    return lab.reshape(-1, 3).mean(axis=0), lab.reshape(-1, 3).std(axis=0)


def compute_fold_stats(df_train: pd.DataFrame, n_jobs: int):
    res = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_image_stats)(p) for p in tqdm(df_train["image_path"].tolist(), desc="LAB stats"))
    ok = [r for r in res if r is not None]
    if len(ok) < len(res):
        logger.warning("LAB stats: %d images skipped (unreadable)", len(res) - len(ok))
    mean = np.mean([r[0] for r in ok], axis=0)
    std = np.mean([r[1] for r in ok], axis=0)
    return mean, std, len(ok)


def out_path(fold: int, row) -> Path:
    return OUT_ROOT / f"fold_{fold}" / row["class_name"] / str(row["patient_id"]) / row["filename"]


def _write_one(row, fold: int, fn) -> str | None:
    dst = out_path(fold, row)
    if dst.exists():
        return None
    img = cv2.imread(row["image_path"])
    if img is None:
        return "unreadable"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dst), fn(img)):
        return "write failed"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()

    df = scan_dataset()
    splits = get_patient_splits(df)
    rows = [r for _, r in df.iterrows()]
    logger.info("=" * 60)
    logger.info("LAB Norm. per fold | %d images | folds %s | out %s", len(df), args.folds, OUT_ROOT)

    for k in args.folds:
        sp = splits[k]
        train_pids = set(map(str, sp["train_patients"]))
        df_train = df[df["patient_id"].astype(str).isin(train_pids)]
        stats_path = OUT_ROOT / f"stats_fold{k}.npz"
        t0 = time.time()
        if stats_path.exists():
            d = np.load(stats_path)
            mean, std, n_img = d["mean"], d["std"], int(d["n_images_used"])
            logger.info("Fold %d: loaded existing stats %s", k, stats_path.name)
        else:
            mean, std, n_img = compute_fold_stats(df_train, args.n_jobs)
            OUT_ROOT.mkdir(parents=True, exist_ok=True)
            np.savez(stats_path, mean=mean, std=std,
                     n_train_patients=np.array(len(train_pids)), n_images_used=np.array(n_img))
        logger.info("Fold %d: %d training patients, %d images | target mean %s | target SD %s",
                    k, len(train_pids), n_img, np.round(mean, 4).tolist(), np.round(std, 4).tolist())

        fn = get_lab_norm_fn(mean, std)
        errs = Parallel(n_jobs=args.n_jobs, prefer="threads")(
            delayed(_write_one)(r, k, fn) for r in tqdm(rows, desc=f"fold {k}"))
        n_err = sum(e is not None for e in errs)
        n_files = sum(1 for _ in (OUT_ROOT / f"fold_{k}").rglob("*") if _.is_file())
        logger.info("Fold %d: %d files in fold_%d, %d errors, %.1fs", k, n_files, k, n_err, time.time() - t0)

    logger.info("Done.")


if __name__ == "__main__":
    main()
