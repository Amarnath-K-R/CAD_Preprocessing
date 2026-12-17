"""
Revision - LAB Norm. with per-fold statistics: deep learning (15 runs)

Reruns the Phase 1 deep learning runs for LAB Norm. on the per-fold images made by
scripts/revision/lab_norm_perfold/lab_norm_perfold.py (preprocessed/lab_norm_perfold/fold_{k}/). Everything else
is the Phase 1 configuration of scripts/phase1_preprocessing/06_train_dl_models.py:
same splits (get_patient_splits, seed 42), same models (build_model, ImageNet weights),
same DL_TRAINING settings (batch 32, AdamW lr 1e-4, wd 1e-4, cosine T_max 50, AMP,
grad clip 1.0, up to 50 epochs, early stopping on validation AUROC with patience 7),
same class weights, same seeding (RANDOM_SEED, then RANDOM_SEED + fold per run), same
loop order (fold, then model) and the same DLTrainer and CADDataset code.

Differences from script 06, all on top of the same training:
  - fold k reads the images normalised with fold k's training statistics;
  - stops the whole job if a validation AUROC is ever 0.0 (or cannot be computed);
  - saves validation and test predictions per image and per patient (mean P(CAD));
  - records epochs run and the per-epoch log;
  - writes to <OUTPUT_ROOT>/results/lab_norm_perfold/ only. Script 06 and its outputs are untouched.
Note: src/models/trainer.py predict() runs in fp32 since 11 May. Most published Phase 1
runs computed validation AUROC with fp16 inference. This is the current repository code.

Outputs (<OUTPUT_ROOT>/results/lab_norm_perfold/):
    dl_metrics.csv                       one row per run (test metrics per image, plus per patient)
    dl_epochs.csv                        one row per epoch
    predictions/dl_{model}_fold{k}_{val|test}_{images|patients}.csv   (contain patient IDs: local only)
    checkpoints/lab_norm_perfold_{model}_fold{k}.pth                    (local only)
    logs/train_dl_perfold.txt

Usage:
    python scripts/revision/lab_norm_perfold/train_dl_perfold.py            # 15 runs, resumes
    python scripts/revision/lab_norm_perfold/train_dl_perfold.py --folds 0 --models resnet50 --epochs 1   # smoke
"""

import argparse
import gc
import json
import logging
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader

import src.models.trainer as trainer_mod
from src.config import DEVICE, DL_MODELS, DL_TRAINING, OUTPUT_ROOT, PREPROCESSED_ROOT, RANDOM_SEED

OUT = Path(OUTPUT_ROOT) / "results" / "lab_norm_perfold"
from src.data_loader import CADDataset, get_patient_splits, scan_dataset
from src.models.dl_models import build_model
from src.models.trainer import DLTrainer
from src.utils.metrics import compute_classification_metrics

IMG_ROOT = Path(PREPROCESSED_ROOT) / "lab_norm_perfold"
METHOD = "lab_norm_perfold"
METRICS_CSV = OUT / "dl_metrics.csv"
EPOCHS_CSV = OUT / "dl_epochs.csv"
PRED_DIR = OUT / "predictions"
CKPT_DIR = OUT / "checkpoints"
LOG_DIR = OUT / "logs"
METRIC_KEYS = ["auroc", "auprc", "sensitivity", "specificity", "f1", "balanced_accuracy"]

logger = logging.getLogger("train_dl_perfold")


class ValAurocZero(BaseException):
    """Raised when a validation AUROC would be logged as 0.0. BaseException, so the
    'except Exception' in DLTrainer.fit cannot swallow it."""


_orig_roc = trainer_mod.roc_auc_score


def _guarded_roc(y_true, y_score, *a, **kw):
    y_score = np.asarray(y_score)
    if not np.all(np.isfinite(y_score)):
        raise ValAurocZero(f"{int((~np.isfinite(y_score)).sum())} non-finite validation predictions")
    try:
        v = float(_orig_roc(y_true, y_score, *a, **kw))
    except Exception as exc:
        raise ValAurocZero(f"validation AUROC could not be computed: {exc}")
    if v == 0.0:
        raise ValAurocZero("validation AUROC is exactly 0.0")
    return v


class EpochRecorder(logging.Handler):
    """Collects the per-epoch values DLTrainer.fit logs (no change to its code)."""

    def __init__(self):
        super().__init__()
        self.rows = []

    def emit(self, record):
        if "Epoch %3d/%d" in str(record.msg) and record.args:
            ep, n, loss, vauc, lr, secs, flag = record.args
            self.rows.append({"epoch": ep, "train_loss": loss, "val_auroc": vauc, "lr": lr,
                              "epoch_s": round(secs, 1), "best": bool(flag)})


def _seed_everything(seed: int):
    # Same as scripts/phase1_preprocessing/06_train_dl_models.py
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _append(path: Path, rows):
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a" if path.exists() else "w", header=not path.exists(), index=False)


def _save_preds(df_split, y_true_raw, proba, name):
    img = pd.DataFrame({"patient_id": df_split["patient_id"].astype(str).values,
                        "filename": df_split["filename"].values,
                        "y_true_cad": (y_true_raw == 0).astype(int), "p_cad": proba})
    assert (img.y_true_cad.values == (df_split["label"].values == 0).astype(int)).all()
    img.to_csv(PRED_DIR / f"{name}_images.csv", index=False)
    pat = img.groupby("patient_id").agg(y_true_cad=("y_true_cad", "first"),
                                        p_cad_mean=("p_cad", "mean"),
                                        n_images=("p_cad", "size")).reset_index()
    pat.to_csv(PRED_DIR / f"{name}_patients.csv", index=False)
    return pat


def _done():
    if not METRICS_CSV.exists():
        return set()
    d = pd.read_csv(METRICS_CSV)
    return {(r.model, int(r.fold)) for r in d.itertuples() if pd.notna(r.auroc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--models", nargs="+", default=DL_MODELS)
    ap.add_argument("--epochs", type=int, default=None, help="override (smoke test only)")
    args = ap.parse_args()

    for d in (PRED_DIR, CKPT_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(LOG_DIR / "train_dl_perfold.txt", mode="a")])
    trainer_mod.roc_auc_score = _guarded_roc
    rec = EpochRecorder()
    logging.getLogger("src.models.trainer").addHandler(rec)

    cfg = DL_TRAINING
    epochs = args.epochs or cfg["epochs"]
    pin = cfg["pin_memory"] and torch.cuda.is_available()
    amp = cfg["mixed_precision"] and torch.cuda.is_available()
    nw = cfg["num_workers"]

    _seed_everything(RANDOM_SEED)
    df_all = scan_dataset()
    splits = get_patient_splits(df_all)
    done = _done()
    logger.info("=" * 60)
    logger.info("LAB Norm. per fold, deep learning | device=%s | folds=%s | models=%s | epochs=%d",
                DEVICE, args.folds, args.models, epochs)
    (OUT / "dl_run_config.json").write_text(json.dumps({
        "script": "scripts/revision/lab_norm_perfold/train_dl_perfold.py", "images": "preprocessed/" + IMG_ROOT.name,
        "dl_training": cfg, "epochs": epochs, "seed": RANDOM_SEED, "folds": args.folds, "models": args.models,
        "torch": torch.__version__, "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2, default=str))

    for k in args.folds:
        sp = splits[k]
        parts = {s: df_all[df_all["patient_id"].isin(set(map(str, sp[f"{s}_patients"])))].copy()
                 for s in ("train", "val", "test")}
        for model_name in args.models:
            if (model_name, k) in done:
                logger.info("  Skipping %s fold %d (done)", model_name, k)
                continue
            logger.info("-" * 40)
            logger.info("  %s | %s | fold %d", METHOD, model_name, k)
            logger.info("  train=%d | val=%d | test=%d images",
                        len(parts["train"]), len(parts["val"]), len(parts["test"]))
            t0 = time.time()
            _seed_everything(RANDOM_SEED + k)
            rec.rows.clear()
            ds = {s: CADDataset(parts[s], preprocess_method=f"fold_{k}", preprocessed_root=str(IMG_ROOT))
                  for s in parts}
            # CADDataset replaces an unreadable file by a black image and logs it inside a
            # worker process, so check up front that every image of this fold exists.
            missing = sum(not ds[s]._resolve_path(r).is_file() for s in ds for _, r in ds[s].df.iterrows())
            if missing:
                logger.error("STOP: %d images missing in %s/fold_%d", missing, IMG_ROOT.name, k)
                sys.exit(4)
            loaders = {s: DataLoader(ds[s], batch_size=cfg["batch_size"], shuffle=(s == "train"),
                                     num_workers=nw, pin_memory=pin, persistent_workers=(nw > 0))
                       for s in ("train", "val", "test")}
            w = compute_class_weight("balanced", classes=np.array([0, 1]), y=parts["train"]["label"].values)
            logger.info("  class_weights: CAD=%.3f Normal=%.3f", w[0], w[1])
            model = build_model(model_name, pretrained=True)
            trainer = DLTrainer(model, DEVICE, torch.FloatTensor(w), lr=cfg["learning_rate"],
                                weight_decay=cfg["weight_decay"], epochs=epochs,
                                patience=cfg["early_stopping_patience"], grad_clip=1.0,
                                mixed_precision=amp)
            ckpt = CKPT_DIR / f"{METHOD}_{model_name}_fold{k}.pth"
            try:
                best = trainer.fit(loaders["train"], loaders["val"], checkpoint_path=str(ckpt))
            except ValAurocZero as exc:
                logger.error("STOP: %s | %s fold %d, epoch %d. No result written for this run.",
                             exc, model_name, k, len(rec.rows) + 1)
                _append(EPOCHS_CSV, [{"model": model_name, "fold": k, **r} for r in rec.rows])
                sys.exit(3)
            train_s = time.time() - t0

            tag = f"dl_{model_name}_fold{k}"
            yv, pv = trainer.predict(loaders["val"])
            yt, pt = trainer.predict(loaders["test"])
            vpat = _save_preds(parts["val"], yv, pv, f"{tag}_val")
            tpat = _save_preds(parts["test"], yt, pt, f"{tag}_test")
            m = compute_classification_metrics((yt == 0).astype(int), pt)
            mp = compute_classification_metrics(tpat.y_true_cad.values, tpat.p_cad_mean.values)
            mv = compute_classification_metrics((yv == 0).astype(int), pv)
            elapsed = time.time() - t0
            row = {"method": METHOD, "model": model_name, "fold": k,
                   "best_val_auroc": best["best_val_auroc"], "best_epoch": best["best_epoch"],
                   "epochs_run": len(rec.rows), "train_s": round(train_s, 1), "elapsed_s": round(elapsed, 1),
                   **{kk: m[kk] for kk in METRIC_KEYS},
                   **{f"patient_{kk}": mp[kk] for kk in METRIC_KEYS},
                   "val_image_auroc_check": mv["auroc"],
                   "n_test_images": len(yt), "n_test_patients": len(tpat), "n_val_patients": len(vpat)}
            _append(METRICS_CSV, [row])
            _append(EPOCHS_CSV, [{"model": model_name, "fold": k, **r} for r in rec.rows])
            logger.info("  DONE fold %d | AUROC=%.4f | patient AUROC=%.4f | best_epoch=%d | epochs=%d | %.1fs",
                        k, m["auroc"], mp["auroc"], best["best_epoch"], len(rec.rows), elapsed)

            del model, trainer, ds, loaders
            torch.cuda.empty_cache()
            gc.collect()
    logger.info("All requested runs done.")


if __name__ == "__main__":
    main()
