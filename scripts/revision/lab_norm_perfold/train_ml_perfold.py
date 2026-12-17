"""
Revision - LAB Norm. with per-fold statistics: classical models (15 runs)

1. Extracts the Phase 1 handcrafted features (src.feature_extraction.extract_all_features,
   FEATURE_CONFIG: HOG + LBP + GLCM + colour histogram, 6,350 values) from the per-fold
   images preprocessed/lab_norm_perfold/fold_{k}/, as in
   scripts/phase1_preprocessing/03_extract_handcrafted_features.py.
2. Fits SVM, RF and XGBoost (src.models.ml_models.get_ml_model, fixed settings) exactly as
   scripts/phase1_preprocessing/05_train_ml_models.py: trained on the TRAIN + VALIDATION
   patients of fold k, scored on the test patients of fold k.

Validation predictions are saved as requested, but they are IN-SAMPLE: the Phase 1
configuration trains the classical models on the validation patients too. They cannot
be used to choose a threshold. Files are marked "val_insample".

--check-old reruns fold 0 of the published LAB Norm. run from the published global
features (scripts/phase1_preprocessing/results/features/lab_norm_features.npz) and compares
with tier3_ml_metrics.csv, to show this script reproduces script 05.

Outputs (<OUTPUT_ROOT>/results/lab_norm_perfold/):
    features/lab_norm_perfold_fold{k}_features.npz   (contain patient IDs: local only)
    ml_metrics.csv
    predictions/ml_{model}_fold{k}_{test|val_insample}_{images|patients}.csv   (local only)
    logs/train_ml_perfold.txt

Usage:
    python scripts/revision/lab_norm_perfold/train_ml_perfold.py --check-old
    python scripts/revision/lab_norm_perfold/train_ml_perfold.py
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

from src.config import FEATURE_CONFIG, ML_MODELS, OUTPUT_ROOT, PHASE1_RESULTS, PREPROCESSED_ROOT

OUT = Path(OUTPUT_ROOT) / "results" / "lab_norm_perfold"
from src.data_loader import get_patient_splits, scan_dataset
from src.feature_extraction import extract_all_features
from src.models.ml_models import get_ml_model
from src.utils.metrics import compute_classification_metrics

IMG_ROOT = Path(PREPROCESSED_ROOT) / "lab_norm_perfold"
FEAT_DIR = OUT / "features"
PRED_DIR = OUT / "predictions"
LOG_DIR = OUT / "logs"
METRICS_CSV = OUT / "ml_metrics.csv"
METRIC_KEYS = ["auroc", "auprc", "sensitivity", "specificity", "f1", "balanced_accuracy"]
logger = logging.getLogger("train_ml_perfold")


def _extract_one(path: str):
    # Same as script 03 _extract_one: None if missing or unreadable
    p = Path(path)
    if not p.exists():
        return None
    img = cv2.imread(str(p))
    if img is None:
        return None
    return extract_all_features(img, FEATURE_CONFIG)


def features_for_fold(df: pd.DataFrame, k: int, n_jobs: int):
    out = FEAT_DIR / f"lab_norm_perfold_fold{k}_features.npz"
    if out.exists():
        d = np.load(out, allow_pickle=True)
        return d["X"], d["y"], d["patient_ids"].astype(str), d["filenames"].astype(str)
    paths = [str(IMG_ROOT / f"fold_{k}" / r["class_name"] / str(r["patient_id"]) / r["filename"])
             for _, r in df.iterrows()]
    t0 = time.time()
    feats = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_extract_one)(p) for p in tqdm(paths, desc=f"features fold {k}"))
    keep = [i for i, f in enumerate(feats) if f is not None]
    if len(keep) < len(df):
        logger.warning("Fold %d: %d images gave no features (missing or unreadable)", k, len(df) - len(keep))
    X = np.array([feats[i] for i in keep], dtype=np.float32)
    y = df["label"].values[keep].astype(np.int32)
    pids = df["patient_id"].astype(str).values[keep]
    fns = df["filename"].values[keep]
    np.savez_compressed(out, X=X, y=y, patient_ids=pids, filenames=fns,
                        feature_dim=np.array([X.shape[1]]))
    logger.info("Fold %d features: %d images x %d | %.1fs", k, X.shape[0], X.shape[1], time.time() - t0)
    return X, y, pids, fns


def _save(name, pids, fns, y, p):
    img = pd.DataFrame({"patient_id": pids, "filename": fns, "y_true_cad": (y == 0).astype(int), "p_cad": p})
    img.to_csv(PRED_DIR / f"{name}_images.csv", index=False)
    pat = img.groupby("patient_id").agg(y_true_cad=("y_true_cad", "first"), p_cad_mean=("p_cad", "mean"),
                                        n_images=("p_cad", "size")).reset_index()
    pat.to_csv(PRED_DIR / f"{name}_patients.csv", index=False)
    return pat


def fit_fold(X, y, pids, fns, sp, k, models, save=True, tag="lab_norm_perfold"):
    trv = set(map(str, sp["train_patients"] + sp["val_patients"]))   # as script 05
    val = set(map(str, sp["val_patients"]))
    te = set(map(str, sp["test_patients"]))
    m_tr = np.array([p in trv for p in pids])
    m_va = np.array([p in val for p in pids])
    m_te = np.array([p in te for p in pids])
    logger.info("  Fold %d - train: %d | test: %d | CAD_train: %d | CAD_test: %d",
                k, m_tr.sum(), m_te.sum(), int((y[m_tr] == 0).sum()), int((y[m_te] == 0).sum()))
    rows = []
    for name in models:
        t0 = time.time()
        model = get_ml_model(name, y_train=y[m_tr])
        model.fit(X[m_tr], y[m_tr])
        fit_s = time.time() - t0
        pt = model.predict_proba(X[m_te])[:, 0]
        m = compute_classification_metrics(y_true=(y[m_te] == 0).astype(int), y_proba=pt)
        row = {"method": tag, "model": name, "fold": k, **{kk: m[kk] for kk in METRIC_KEYS}}
        if save:
            pv = model.predict_proba(X[m_va])[:, 0]
            tpat = _save(f"ml_{name}_fold{k}_test", pids[m_te], fns[m_te], y[m_te], pt)
            _save(f"ml_{name}_fold{k}_val_insample", pids[m_va], fns[m_va], y[m_va], pv)
            mp = compute_classification_metrics(tpat.y_true_cad.values, tpat.p_cad_mean.values)
            row.update({f"patient_{kk}": mp[kk] for kk in METRIC_KEYS})
            row.update({"n_test_images": int(m_te.sum()), "n_test_patients": len(tpat)})
        row.update({"fit_s": round(fit_s, 1), "elapsed_s": round(time.time() - t0, 1)})
        logger.info("    %s fold %d - AUROC=%.4f | F1=%.4f | %.1fs", name, k, m["auroc"], m["f1"], row["elapsed_s"])
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--models", nargs="+", default=ML_MODELS)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--check-old", action="store_true")
    args = ap.parse_args()
    for d in (FEAT_DIR, PRED_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(LOG_DIR / "train_ml_perfold.txt", mode="a")])
    df = scan_dataset()
    splits = get_patient_splits(df)

    if args.check_old:
        d = np.load(Path(PHASE1_RESULTS) / "features" / "lab_norm_features.npz", allow_pickle=True)
        X, y, pids = d["X"].astype(np.float32), d["y"].astype(np.int32), d["patient_ids"].astype(str)
        logger.info("CHECK: published global LAB Norm. features, fold 0")
        rows = fit_fold(X, y, pids, np.array([""] * len(y)), splits[0], 0, args.models, save=False, tag="lab_norm_old_check")
        pub = pd.read_csv(Path(PHASE1_RESULTS) / "tier3_ml_metrics.csv")
        pub = pub[(pub.method == "lab_norm") & (pub.fold == 0)].set_index("model")
        for r in rows:
            diffs = {kk: abs(r[kk] - pub.loc[r["model"], kk]) for kk in METRIC_KEYS}
            logger.info("CHECK %s: max |rerun - published| over 6 metrics = %.2e", r["model"], max(diffs.values()))
        pd.DataFrame(rows).to_csv(OUT / "ml_check_old_fold0.csv", index=False)
        return

    done = set()
    if METRICS_CSV.exists():
        done = {(r.model, int(r.fold)) for r in pd.read_csv(METRICS_CSV).itertuples()}
    for k in args.folds:
        todo = [m for m in args.models if (m, k) not in done]
        if not todo:
            continue
        X, y, pids, fns = features_for_fold(df, k, args.n_jobs)
        rows = fit_fold(X, y, pids, fns, splits[k], k, todo)
        pd.DataFrame(rows).to_csv(METRICS_CSV, mode="a" if METRICS_CSV.exists() else "w",
                                  header=not METRICS_CSV.exists(), index=False)
    logger.info("Done.")


if __name__ == "__main__":
    main()
