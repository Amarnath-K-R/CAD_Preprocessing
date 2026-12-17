"""
Resumable deep learning runner of the revision (T10 sensitivity runs, saliency seed runs).

Each run is the Phase 1 / Phase 2 training of scripts/phase1_preprocessing/06_train_dl_models.py
and scripts/phase2_augmentation/01_augmentation_study.py: same splits (get_patient_splits,
seed 42), same build_model, DL_TRAINING, class weights, DLTrainer, CADDataset and
augmentation registry (src/augmentations.py). The training seed of a run is
`seed + fold`, as in those scripts (which use RANDOM_SEED = 42). Seed 42 therefore
reproduces the published seeding.

Extra, on top of the same training:
  - stops the job if a validation AUROC would be 0.0 or cannot be computed;
  - saves validation and test predictions per image and per patient (local only);
  - records epochs run and per-epoch values.

Run spec (one row of the --plan CSV): run_id, method, img_root, img_subdir, aug, model, fold, seed
    img_root   : folder that holds <img_subdir>/<class>/<patient>/<file>; "" = <OUTPUT_ROOT>/preprocessed;
                 a relative path is taken relative to OUTPUT_ROOT
    img_subdir : method folder name; "raw" reads Data/ directly (as CADDataset does)

Outputs in --out: metrics.csv, epochs.csv, predictions/, checkpoints/, logs/runner.txt
predictions/ holds patient ids and image file names and checkpoints/ holds model weights:
keep both local, never publish them. Use an --out folder under results/ (ignored by git).

Plans: make_plans.py writes the T10 plan (110 runs) and the saliency seed plan (66 runs).

Usage:
    python scripts/revision/t10_sensitivity/runner.py --plan results/t10/t10_plan.csv --out results/t10 --no-stop-on-zero
"""

import argparse
import gc
import logging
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
from src.augmentations import get_augmentation, get_augmentation_kwargs
from src.config import DEVICE, DL_TRAINING, OUTPUT_ROOT, PREPROCESSED_ROOT
from src.data_loader import CADDataset, get_patient_splits, scan_dataset
from src.models.dl_models import build_model
from src.models.trainer import DLTrainer
from src.utils.metrics import compute_classification_metrics

METRIC_KEYS = ["auroc", "auprc", "sensitivity", "specificity", "f1", "balanced_accuracy"]
logger = logging.getLogger("overnight_runner")


class ValAurocZero(BaseException):
    pass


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
    def __init__(self):
        super().__init__()
        self.rows = []

    def emit(self, record):
        if "Epoch %3d/%d" in str(record.msg) and record.args:
            ep, n, loss, vauc, lr, secs, flag = record.args
            self.rows.append({"epoch": ep, "train_loss": loss, "val_auroc": vauc, "lr": lr,
                              "epoch_s": round(secs, 1), "best": bool(flag)})


def seed_everything(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def append_csv(path: Path, rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a" if path.exists() else "w", header=not path.exists(), index=False)


def save_preds(pred_dir: Path, df_split, y_true_raw, proba, name):
    img = pd.DataFrame({"patient_id": df_split["patient_id"].astype(str).values,
                        "filename": df_split["filename"].values,
                        "y_true_cad": (y_true_raw == 0).astype(int), "p_cad": proba})
    assert (img.y_true_cad.values == (df_split["label"].values == 0).astype(int)).all()
    img.to_csv(pred_dir / f"{name}_images.csv", index=False)
    pat = img.groupby("patient_id").agg(y_true_cad=("y_true_cad", "first"), p_cad_mean=("p_cad", "mean"),
                                        n_images=("p_cad", "size")).reset_index()
    pat.to_csv(pred_dir / f"{name}_patients.csv", index=False)
    return pat


def run_plan(plan: pd.DataFrame, out: Path, max_hours: float | None = None, stop_on_zero: bool = True):
    pred_dir, ckpt_dir, log_dir = out / "predictions", out / "checkpoints", out / "logs"
    for d in (pred_dir, ckpt_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                            handlers=[logging.StreamHandler(sys.stdout),
                                      logging.FileHandler(log_dir / "runner.txt", mode="a")])
    trainer_mod.roc_auc_score = _guarded_roc
    rec = EpochRecorder()
    logging.getLogger("src.models.trainer").addHandler(rec)

    metrics_csv, epochs_csv = out / "metrics.csv", out / "epochs.csv"
    done = set(pd.read_csv(metrics_csv).run_id) if metrics_csv.exists() else set()
    cfg = DL_TRAINING
    pin = cfg["pin_memory"] and torch.cuda.is_available()
    amp = cfg["mixed_precision"] and torch.cuda.is_available()
    nw = cfg["num_workers"]
    df_all = scan_dataset()
    splits = get_patient_splits(df_all)
    t_job = time.time()
    status = "complete"
    for spec in plan.itertuples():
        if spec.run_id in done:
            continue
        if max_hours is not None and (time.time() - t_job) / 3600 >= max_hours:
            logger.info("Time cap of %.1f h reached; not launching %s", max_hours, spec.run_id)
            status = "time cap"
            break
        k, seed = int(spec.fold), int(spec.seed)
        sp = splits[k]
        parts = {s: df_all[df_all["patient_id"].isin(set(map(str, sp[f"{s}_patients"])))].copy()
                 for s in ("train", "val", "test")}
        img_root = str(spec.img_root) if isinstance(spec.img_root, str) and spec.img_root else PREPROCESSED_ROOT
        if not Path(img_root).is_absolute():
            img_root = str(Path(OUTPUT_ROOT) / img_root)
        logger.info("-" * 40)
        logger.info("  %s | %s | %s | aug=%s | fold %d | seed %d", spec.run_id, spec.method, spec.model, spec.aug, k, seed)
        t0 = time.time()
        seed_everything(seed + k)
        rec.rows.clear()
        transform = get_augmentation(spec.aug) if spec.aug != "none" else None
        fit_kwargs = get_augmentation_kwargs(spec.aug) if spec.aug != "none" else {}
        ds = {"train": CADDataset(parts["train"], preprocess_method=spec.img_subdir, transform=transform,
                                  preprocessed_root=img_root),
              "val": CADDataset(parts["val"], preprocess_method=spec.img_subdir, preprocessed_root=img_root),
              "test": CADDataset(parts["test"], preprocess_method=spec.img_subdir, preprocessed_root=img_root)}
        missing = sum(not ds[s]._resolve_path(r).is_file() for s in ds for _, r in ds[s].df.iterrows())
        if missing:
            logger.error("SKIP %s: %d image files missing", spec.run_id, missing)
            append_csv(out / "failed.csv", [{"run_id": spec.run_id, "reason": f"{missing} images missing"}])
            continue
        loaders = {s: DataLoader(ds[s], batch_size=cfg["batch_size"], shuffle=(s == "train"), num_workers=nw,
                                 pin_memory=pin, persistent_workers=(nw > 0)) for s in ds}
        w = compute_class_weight("balanced", classes=np.array([0, 1]), y=parts["train"]["label"].values)
        model = build_model(spec.model, pretrained=True)
        trainer = DLTrainer(model, DEVICE, torch.FloatTensor(w), lr=cfg["learning_rate"],
                            weight_decay=cfg["weight_decay"], epochs=cfg["epochs"],
                            patience=cfg["early_stopping_patience"], grad_clip=1.0, mixed_precision=amp)
        ckpt = ckpt_dir / f"{spec.run_id}.pth"
        try:
            best = trainer.fit(loaders["train"], loaders["val"], checkpoint_path=str(ckpt), **fit_kwargs)
        except ValAurocZero as exc:
            logger.error("VAL AUROC 0.0: %s | %s epoch %d", exc, spec.run_id, len(rec.rows) + 1)
            append_csv(epochs_csv, [{"run_id": spec.run_id, **r} for r in rec.rows])
            append_csv(out / "failed.csv", [{"run_id": spec.run_id, "reason": f"validation AUROC 0.0: {exc}"}])
            if stop_on_zero:
                status = "stopped: validation AUROC 0.0"
                break
            continue
        train_s = time.time() - t0
        yv, pv = trainer.predict(loaders["val"])
        yt, pt = trainer.predict(loaders["test"])
        save_preds(pred_dir, parts["val"], yv, pv, f"{spec.run_id}_val")
        tpat = save_preds(pred_dir, parts["test"], yt, pt, f"{spec.run_id}_test")
        m = compute_classification_metrics((yt == 0).astype(int), pt)
        mp = compute_classification_metrics(tpat.y_true_cad.values, tpat.p_cad_mean.values)
        row = {"run_id": spec.run_id, "method": spec.method, "aug": spec.aug, "model": spec.model,
               "fold": k, "seed": seed, "best_val_auroc": best["best_val_auroc"],
               "best_epoch": best["best_epoch"], "epochs_run": len(rec.rows),
               "train_s": round(train_s, 1), "elapsed_s": round(time.time() - t0, 1),
               **{kk: m[kk] for kk in METRIC_KEYS}, **{f"patient_{kk}": mp[kk] for kk in METRIC_KEYS}}
        append_csv(metrics_csv, [row])
        append_csv(epochs_csv, [{"run_id": spec.run_id, **r} for r in rec.rows])
        logger.info("  DONE %s | AUROC=%.4f | best_epoch=%d | epochs=%d | %.1fs",
                    spec.run_id, m["auroc"], best["best_epoch"], len(rec.rows), row["elapsed_s"])
        del model, trainer, ds, loaders
        torch.cuda.empty_cache()
        gc.collect()
    logger.info("Plan finished: %s", status)
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--no-stop-on-zero", action="store_true")
    a = ap.parse_args()
    plan = pd.read_csv(a.plan, keep_default_na=False)
    status = run_plan(plan, Path(a.out), a.max_hours, stop_on_zero=not a.no_stop_on_zero)
    sys.exit(0 if status in ("complete", "time cap") else 3)


if __name__ == "__main__":
    main()
