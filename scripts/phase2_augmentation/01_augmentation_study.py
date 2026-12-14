"""
Phase 2 - Script 01
Augmentation study: train DL models with each augmentation strategy on the
best preprocessing method from Phase 1.

Inputs:
    scripts/phase1_preprocessing/results/tier3_dl_summary.csv  (best method)
    preprocessed/{best_method}/                                 (images)

Outputs:
    results/aug_dl_metrics.csv       -- one row per (augmentation, model, fold)
    results/aug_dl_summary.csv       -- mean +/- std per (augmentation, model)
    results/aug_comparison.png

Usage:
    python scripts/phase2_augmentation/01_augmentation_study.py --dry-run
    python scripts/phase2_augmentation/01_augmentation_study.py
    python scripts/phase2_augmentation/01_augmentation_study.py --resume
    python scripts/phase2_augmentation/01_augmentation_study.py --method clahe
"""

import argparse
import gc
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader

from src.augmentations import get_augmentation, get_augmentation_kwargs
from src.config import (
    AUGMENTATION_METHODS, DEVICE, DL_MODELS, DL_TRAINING,
    PHASE1_RESULTS, PHASE2_RESULTS, RANDOM_SEED,
)
from src.data_loader import CADDataset, get_patient_splits, scan_dataset
from src.models.dl_models import build_model
from src.models.trainer import DLTrainer
from src.utils.metrics import compute_classification_metrics
from src.utils.visualization import plot_augmentation_comparison

# ---------------------------------------------------------------------------
RESULTS_DIR  = Path(PHASE2_RESULTS)
CKPT_DIR     = RESULTS_DIR / "checkpoints"
LOGS_DIR     = RESULTS_DIR / "logs"

for d in [RESULTS_DIR, CKPT_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOGS_DIR / "01_augmentation_study.txt", mode="w"),
    ],
)
logger = logging.getLogger(__name__)

RESULTS_CSV = RESULTS_DIR / "aug_dl_metrics.csv"


# ---------------------------------------------------------------------------

def _best_method_from_phase1() -> str:
    """Returns preprocessing method with highest mean AUROC from Phase 1 DL results."""
    p = Path(PHASE1_RESULTS) / "tier3_dl_summary.csv"
    if not p.exists():
        logger.warning("Phase 1 DL summary not found — defaulting to 'clahe'")
        return "clahe"
    df = pd.read_csv(p, header=[0, 1], index_col=0)
    # summary has MultiIndex columns (metric, stat) — get mean auroc
    try:
        auroc_mean = df[("auroc", "mean")]
        best = auroc_mean.groupby(level=0).mean().idxmax()
        logger.info("Best Phase 1 method by mean AUROC: %s", best)
        return best
    except Exception:
        return "clahe"


def _load_done(csv_path: Path) -> set:
    if not csv_path.exists():
        return set()
    df = pd.read_csv(csv_path)
    df = df[df["auroc"].notna()]  # blank-AUROC rows are incomplete — don't treat as done
    return {(row.preprocess_method, row.augmentation, row.model, int(row.fold)) for _, row in df.iterrows()}


def _append(csv_path: Path, record: dict):
    pd.DataFrame([record]).to_csv(
        csv_path,
        mode="a" if csv_path.exists() else "w",
        header=not csv_path.exists(),
        index=False,
    )


def _seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run",  action="store_true",
                        help="1 aug, 1 model (resnet50), 1 fold, 2 epochs")
    parser.add_argument("--resume",   action="store_true")
    parser.add_argument("--method",   type=str, default=None,
                        help="Override preprocessing method (default: best from Phase 1)")
    parser.add_argument("--models",   nargs="+", default=DL_MODELS)
    parser.add_argument("--augs",     nargs="+", default=AUGMENTATION_METHODS)
    parser.add_argument("--epochs",   type=int,  default=None)
    args = parser.parse_args()

    _seed(RANDOM_SEED)

    cfg         = DL_TRAINING
    batch_size  = cfg["batch_size"]
    epochs      = args.epochs or (2 if args.dry_run else cfg["epochs"])
    patience    = 2 if args.dry_run else cfg["early_stopping_patience"]
    lr          = cfg["learning_rate"]
    weight_decay = cfg["weight_decay"]
    num_workers = cfg["num_workers"]
    pin_memory  = cfg["pin_memory"] and torch.cuda.is_available()
    mixed_prec  = cfg["mixed_precision"] and torch.cuda.is_available()
    device      = DEVICE

    method    = args.method or _best_method_from_phase1()
    dl_models = ["resnet50"] if args.dry_run else args.models
    augs      = [AUGMENTATION_METHODS[0]] if args.dry_run else args.augs
    n_folds   = 1 if args.dry_run else 5

    done = _load_done(RESULTS_CSV) if args.resume else set()

    logger.info("=" * 60)
    logger.info("Phase 2 - Script 01: Augmentation Study")
    logger.info("method=%s | dry_run=%s | resume=%s", method, args.dry_run, args.resume)
    logger.info("augs=%s | models=%s | folds=%d | epochs=%d",
                augs, dl_models, n_folds, epochs)
    logger.info("=" * 60)

    df_all = scan_dataset()
    splits = get_patient_splits(df_all)
    t_start = time.time()

    for aug_name in augs:
        logger.info("=" * 50)
        logger.info("Augmentation: %s", aug_name)

        transform    = get_augmentation(aug_name)
        fit_kwargs   = get_augmentation_kwargs(aug_name)

        for fold_idx in range(n_folds):
            sp = splits[fold_idx]
            train_pids = set(map(str, sp["train_patients"]))
            val_pids   = set(map(str, sp["val_patients"]))
            test_pids  = set(map(str, sp["test_patients"]))

            df_train = df_all[df_all["patient_id"].isin(train_pids)].copy()
            df_val   = df_all[df_all["patient_id"].isin(val_pids)].copy()
            df_test  = df_all[df_all["patient_id"].isin(test_pids)].copy()

            for model_name in dl_models:
                key = (method, aug_name, model_name, fold_idx)
                if key in done:
                    logger.info("  Skipping %s/%s/fold%d", aug_name, model_name, fold_idx)
                    continue

                logger.info("-" * 40)
                logger.info("  %s | %s | fold %d", aug_name, model_name, fold_idx)
                t0 = time.time()
                _seed(RANDOM_SEED + fold_idx)

                train_ds = CADDataset(df_train, preprocess_method=method, transform=transform)
                val_ds   = CADDataset(df_val,   preprocess_method=method)
                test_ds  = CADDataset(df_test,  preprocess_method=method)

                train_loader = DataLoader(
                    train_ds, batch_size=batch_size, shuffle=True,
                    num_workers=num_workers, pin_memory=pin_memory,
                    persistent_workers=(num_workers > 0),
                )
                val_loader = DataLoader(
                    val_ds, batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, pin_memory=pin_memory,
                    persistent_workers=(num_workers > 0),
                )
                test_loader = DataLoader(
                    test_ds, batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, pin_memory=pin_memory,
                    persistent_workers=(num_workers > 0),
                )

                weights = compute_class_weight(
                    "balanced", classes=np.array([0, 1]),
                    y=df_train["label"].values
                )
                class_weights = torch.FloatTensor(weights)

                model   = build_model(model_name, pretrained=True)
                trainer = DLTrainer(
                    model, device, class_weights,
                    lr=lr, weight_decay=weight_decay,
                    epochs=epochs, patience=patience,
                    grad_clip=1.0, mixed_precision=mixed_prec,
                )

                ckpt = CKPT_DIR / f"{method}_{aug_name}_{model_name}_fold{fold_idx}.pth"
                if ckpt.exists():
                    logger.info("  Checkpoint found — loading weights, skipping training")
                    trainer.load(str(ckpt))
                    saved = torch.load(str(ckpt), map_location=device, weights_only=True)
                    best = {"best_val_auroc": float(saved.get("val_auroc", 0.0)),
                            "best_epoch":     int(saved.get("epoch", 0))}
                else:
                    best = trainer.fit(train_loader, val_loader,
                                       checkpoint_path=str(ckpt), **fit_kwargs)

                y_true_raw, y_proba = trainer.predict(test_loader)
                y_true_bin = (y_true_raw == 0).astype(int)
                try:
                    metrics = compute_classification_metrics(y_true_bin, y_proba)
                except Exception as exc:
                    logger.error("  Metrics failed: %s", exc)
                    metrics = {k: float("nan") for k in
                               ["auroc","auprc","sensitivity","specificity","f1","balanced_accuracy"]}

                elapsed = time.time() - t0
                logger.info("  DONE | AUROC=%.4f | %.1fs",
                            metrics.get("auroc", float("nan")), elapsed)

                _append(RESULTS_CSV, {
                    "augmentation":   aug_name,
                    "preprocess_method": method,
                    "model":          model_name,
                    "fold":           fold_idx,
                    "best_val_auroc": best["best_val_auroc"],
                    "best_epoch":     best["best_epoch"],
                    "elapsed_s":      round(elapsed, 1),
                    **metrics,
                })

                del model, trainer, train_ds, val_ds, test_ds
                del train_loader, val_loader, test_loader
                torch.cuda.empty_cache()
                gc.collect()

    # --- Summary & plot ---
    if RESULTS_CSV.exists():
        df_res = pd.read_csv(RESULTS_CSV)
        metric_cols = ["auroc","auprc","sensitivity","specificity","f1","balanced_accuracy"]
        existing = [c for c in metric_cols if c in df_res.columns]
        summary = df_res.groupby(["augmentation","model"])[existing].agg(["mean","std"]).round(4)
        summary.to_csv(RESULTS_DIR / "aug_dl_summary.csv")

        logger.info("Summary (mean AUROC):\n%s",
                    df_res.groupby(["augmentation","model"])["auroc"].mean().round(4)
                    .unstack("model").to_string())

        plot_augmentation_comparison(
            df_res, str(RESULTS_DIR / "aug_comparison.png")
        )

    logger.info("=" * 60)
    logger.info("Phase 2 Script 01 done in %.1fs", time.time() - t_start)
    logger.info("DONE")


if __name__ == "__main__":
    main()
