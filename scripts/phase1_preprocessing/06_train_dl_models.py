"""
Phase 1 - Script 06
Train DL models (VGG16, ResNet50, EfficientNet-B3, ViT-B/16) with 5-fold
patient-level CV on each preprocessing method. No augmentation (Phase 1 baseline).

Inputs:
    preprocessed/{method}/  (from script 01)

Outputs:
    results/tier3_dl_metrics.csv        -- one row per (method, model, fold)
    results/tier3_dl_summary.csv        -- mean +/- std per (method, model)
    results/checkpoints/{method}_{model}_fold{fold}.pth

Usage:
    python scripts/phase1_preprocessing/06_train_dl_models.py --dry-run
    python scripts/phase1_preprocessing/06_train_dl_models.py
    python scripts/phase1_preprocessing/06_train_dl_models.py --resume
    python scripts/phase1_preprocessing/06_train_dl_models.py --methods raw clahe --models resnet50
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

from src.config import (
    DEVICE, DL_MODELS, DL_TRAINING, PHASE1_RESULTS,
    PREPROCESSING_METHODS, RANDOM_SEED,
)
from src.data_loader import CADDataset, get_patient_splits, scan_dataset
from src.models.dl_models import build_model
from src.models.trainer import DLTrainer
from src.utils.metrics import compute_classification_metrics

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
RESULTS_DIR  = Path(PHASE1_RESULTS)
CKPT_DIR     = RESULTS_DIR / "checkpoints"
LOGS_DIR     = RESULTS_DIR / "logs"

for d in [RESULTS_DIR, CKPT_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOGS_DIR / "06_train_dl_models.txt", mode="w"),
    ],
)
logger = logging.getLogger(__name__)

RESULTS_CSV = RESULTS_DIR / "tier3_dl_metrics.csv"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_done_combos() -> set:
    if not RESULTS_CSV.exists():
        return set()
    df = pd.read_csv(RESULTS_CSV)
    df = df[df["auroc"].notna()]  # blank-AUROC rows are incomplete — don't treat as done
    return {(row.method, row.model, int(row.fold)) for _, row in df.iterrows()}


def _append_result(record: dict):
    df = pd.DataFrame([record])
    df.to_csv(
        RESULTS_CSV,
        mode="a" if RESULTS_CSV.exists() else "w",
        header=not RESULTS_CSV.exists(),
        index=False,
    )


def _seed_everything(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="1 method, 1 fold, 1 model (resnet50), 2 epochs")
    parser.add_argument("--resume",  action="store_true",
                        help="Skip (method, model, fold) combos already in results CSV")
    parser.add_argument("--methods", nargs="+", default=PREPROCESSING_METHODS)
    parser.add_argument("--models",  nargs="+", default=DL_MODELS)
    parser.add_argument("--epochs",  type=int,  default=None,
                        help="Override epoch count from config")
    args = parser.parse_args()

    _seed_everything(RANDOM_SEED)

    cfg           = DL_TRAINING
    batch_size    = cfg["batch_size"]
    epochs        = args.epochs or (2 if args.dry_run else cfg["epochs"])
    patience      = 2 if args.dry_run else cfg["early_stopping_patience"]
    lr            = cfg["learning_rate"]
    weight_decay  = cfg["weight_decay"]
    num_workers   = cfg["num_workers"]
    pin_memory    = cfg["pin_memory"] and torch.cuda.is_available()
    mixed_prec    = cfg["mixed_precision"] and torch.cuda.is_available()
    device        = DEVICE

    methods    = args.methods[:1] if args.dry_run else args.methods
    dl_models  = ["resnet50"]     if args.dry_run else args.models
    n_folds    = 1                if args.dry_run else 5

    done_combos = _load_done_combos() if args.resume else set()

    logger.info("=" * 60)
    logger.info("Phase 1 - Script 06: Train DL Models")
    logger.info("device=%s | dry_run=%s | resume=%s", device, args.dry_run, args.resume)
    logger.info("methods=%s", methods)
    logger.info("models=%s | folds=%d | epochs=%d", dl_models, n_folds, epochs)
    logger.info("=" * 60)

    df_all = scan_dataset()
    splits = get_patient_splits(df_all)

    total_start = time.time()

    for method in methods:
        logger.info("=" * 50)
        logger.info("Preprocessing method: %s", method)

        for fold_idx in range(n_folds):
            sp = splits[fold_idx]

            train_pids = set(map(str, sp["train_patients"]))
            val_pids   = set(map(str, sp["val_patients"]))
            test_pids  = set(map(str, sp["test_patients"]))

            df_train = df_all[df_all["patient_id"].isin(train_pids)].copy()
            df_val   = df_all[df_all["patient_id"].isin(val_pids)].copy()
            df_test  = df_all[df_all["patient_id"].isin(test_pids)].copy()

            for model_name in dl_models:
                combo_key = (method, model_name, fold_idx)
                if combo_key in done_combos:
                    logger.info("  Skipping %s / %s / fold %d (already done)",
                                method, model_name, fold_idx)
                    continue

                logger.info("-" * 40)
                logger.info("  %s | %s | fold %d", method, model_name, fold_idx)
                logger.info("  train=%d | val=%d | test=%d images",
                            len(df_train), len(df_val), len(df_test))

                t0 = time.time()
                _seed_everything(RANDOM_SEED + fold_idx)

                # --- Datasets & loaders ---
                train_ds = CADDataset(df_train, preprocess_method=method)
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

                # --- Class weights ---
                y_train_labels = df_train["label"].values
                weights = compute_class_weight(
                    "balanced", classes=np.array([0, 1]), y=y_train_labels
                )
                class_weights = torch.FloatTensor(weights)
                logger.info("  class_weights: CAD=%.3f Normal=%.3f",
                            weights[0], weights[1])

                # --- Model & trainer ---
                model = build_model(model_name, pretrained=True)
                trainer = DLTrainer(
                    model, device, class_weights,
                    lr=lr, weight_decay=weight_decay,
                    epochs=epochs, patience=patience,
                    grad_clip=1.0, mixed_precision=mixed_prec,
                )

                ckpt_path = CKPT_DIR / f"{method}_{model_name}_fold{fold_idx}.pth"

                # --- Train (or load existing checkpoint and skip training) ---
                if ckpt_path.exists():
                    logger.info("  Checkpoint found — loading weights, skipping training")
                    trainer.load(str(ckpt_path))
                    saved = torch.load(str(ckpt_path), map_location=device, weights_only=True)
                    best = {"best_val_auroc": float(saved.get("val_auroc", 0.0)),
                            "best_epoch":     int(saved.get("epoch", 0))}
                else:
                    best = trainer.fit(train_loader, val_loader, checkpoint_path=str(ckpt_path))

                # --- Evaluate on test set ---
                y_true_raw, y_proba_cad = trainer.predict(test_loader)
                y_true_binary = (y_true_raw == 0).astype(int)  # CAD=positive

                try:
                    metrics = compute_classification_metrics(y_true_binary, y_proba_cad)
                except Exception as exc:
                    logger.error("  Metrics failed: %s", exc)
                    metrics = {k: float("nan") for k in
                               ["auroc","auprc","sensitivity","specificity","f1","balanced_accuracy"]}

                elapsed = time.time() - t0
                logger.info(
                    "  DONE fold %d | AUROC=%.4f | F1=%.4f | best_epoch=%d | %.1fs",
                    fold_idx, metrics.get("auroc", float("nan")),
                    metrics.get("f1", float("nan")),
                    best["best_epoch"], elapsed,
                )

                _append_result({
                    "method":          method,
                    "model":           model_name,
                    "fold":            fold_idx,
                    "best_val_auroc":  best["best_val_auroc"],
                    "best_epoch":      best["best_epoch"],
                    "elapsed_s":       round(elapsed, 1),
                    **metrics,
                })

                # --- Cleanup ---
                del model, trainer, train_ds, val_ds, test_ds
                del train_loader, val_loader, test_loader
                torch.cuda.empty_cache()
                gc.collect()

    # --- Summary ---
    if RESULTS_CSV.exists():
        df_res    = pd.read_csv(RESULTS_CSV)
        metric_cols = ["auroc","auprc","sensitivity","specificity","f1","balanced_accuracy"]
        existing = [c for c in metric_cols if c in df_res.columns]
        summary  = df_res.groupby(["method","model"])[existing].mean().round(4)
        summary_path = RESULTS_DIR / "tier3_dl_summary.csv"
        summary.to_csv(summary_path)
        logger.info("Summary (mean AUROC):\n%s",
                    summary["auroc"].unstack("model").to_string() if "auroc" in summary.columns else summary.to_string())

    logger.info("=" * 60)
    logger.info("Script 06 done in %.1fs", time.time() - total_start)
    logger.info("DONE")


if __name__ == "__main__":
    main()
