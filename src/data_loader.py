import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch.utils.data import Dataset
from torchvision import transforms as T

from src.config import (
    CLASSES, DATA_ROOT, METADATA_CSV, MODEL_INPUT_SIZE,
    NUM_FOLDS, PREPROCESSED_ROOT, RANDOM_SEED, VAL_SPLIT,
)

logger = logging.getLogger(__name__)

# Filename prefix -> (image_type, eye)
_PREFIX = {
    "DC": ("DC", "unknown"),
    "SC": ("SC", "unknown"),
    "OD": ("OD", "right"),
    "OS": ("OS", "left"),
}


def _parse_filename(filename: str) -> tuple[str, str]:
    prefix = Path(filename).stem[:2].upper()
    return _PREFIX.get(prefix, ("unknown", "unknown"))


# ---------------------------------------------------------------------------
# scan_dataset
# ---------------------------------------------------------------------------

def scan_dataset(data_root: str = DATA_ROOT) -> pd.DataFrame:
    """
    Walk Data/CAD/ and Data/Normal/, return one row per image.

    Columns: patient_id, label, class_name, image_path, filename,
             image_type, eye

    If the METADATA_CSV environment variable is set, the folder scan is
    replaced by load_metadata(METADATA_CSV). See docs/metadata_schema.md.
    """
    if METADATA_CSV:
        return load_metadata(METADATA_CSV)

    records = []
    data_path = Path(data_root)

    for class_name, label in CLASSES.items():
        class_dir = data_path / class_name
        if not class_dir.exists():
            logger.warning("Class directory not found: %s", class_dir)
            continue

        for patient_dir in sorted(class_dir.iterdir()):
            if not patient_dir.is_dir():
                continue

            image_files = sorted(
                f for f in patient_dir.iterdir()
                if f.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )

            if not image_files:
                logger.warning("Empty folder skipped: %s", patient_dir)
                continue

            for img_file in image_files:
                image_type, eye = _parse_filename(img_file.name)
                if image_type == "unknown":
                    logger.warning("Outlier filename: %s", img_file)

                records.append({
                    "patient_id":  patient_dir.name,
                    "label":       label,
                    "class_name":  class_name,
                    "image_path":  str(img_file),
                    "filename":    img_file.name,
                    "image_type":  image_type,
                    "eye":         eye,
                })

    df = pd.DataFrame(records)

    logger.info("Scanned %d images from %d patients", len(df), df["patient_id"].nunique())
    logger.info("Label counts:\n%s", df["label"].value_counts().to_string())
    logger.info("Image type counts:\n%s", df["image_type"].value_counts().to_string())

    return df


# ---------------------------------------------------------------------------
# load_metadata (user-supplied metadata file instead of a folder scan)
# ---------------------------------------------------------------------------

_MODALITY_EYE = {"DC": "unknown", "SC": "unknown", "OD": "right", "OS": "left"}


def load_metadata(csv_path: str) -> pd.DataFrame:
    """
    Read a metadata CSV with columns patient_id, image_path, label, modality
    and return the same DataFrame that scan_dataset() returns.

    label    : "CAD" or "Normal" (or the integer codes 0 and 1 from config.CLASSES)
    modality : DC, SC, OD or OS; any other value becomes "unknown"

    Rows are put in the order that scan_dataset() produces (class in CLASSES
    order, then patient_id, then file name), so that get_patient_splits()
    gives the same folds for the same set of patients.
    """
    meta = pd.read_csv(csv_path, dtype={"patient_id": str, "image_path": str})
    required = {"patient_id", "image_path", "label", "modality"}
    missing = required - set(meta.columns)
    if missing:
        raise ValueError(f"Metadata file {csv_path} is missing columns: {sorted(missing)}")

    code_to_name = {v: k for k, v in CLASSES.items()}
    def _label(v):
        s = str(v).strip()
        if s in CLASSES:
            return CLASSES[s]
        if s.isdigit() and int(s) in code_to_name:
            return int(s)
        raise ValueError(f"Unknown label {v!r}; use one of {list(CLASSES)} or {list(code_to_name)}")

    df = pd.DataFrame({
        "patient_id": meta["patient_id"].astype(str).str.strip(),
        "label":      meta["label"].map(_label).astype(int),
        "image_path": meta["image_path"].astype(str),
    })
    df["class_name"] = df["label"].map(code_to_name)
    df["filename"]   = df["image_path"].map(lambda p: Path(p).name)
    mod = meta["modality"].astype(str).str.strip().str.upper()
    df["image_type"] = mod.where(mod.isin(list(_MODALITY_EYE)), "unknown")
    df["eye"]        = df["image_type"].map(_MODALITY_EYE).fillna("unknown")

    class_order = {name: i for i, name in enumerate(CLASSES)}
    df["_c"] = df["class_name"].map(class_order)
    df["_f"] = df["filename"].str.lower()
    df = (df.sort_values(["_c", "patient_id", "_f"], kind="stable")
            .drop(columns=["_c", "_f"])
            .reset_index(drop=True))
    df = df[["patient_id", "label", "class_name", "image_path", "filename", "image_type", "eye"]]

    logger.info("Loaded %d images from %d patients (metadata file)", len(df), df["patient_id"].nunique())
    logger.info("Label counts:\n%s", df["label"].value_counts().to_string())
    return df


# ---------------------------------------------------------------------------
# get_patient_splits
# ---------------------------------------------------------------------------

def get_patient_splits(
    df: pd.DataFrame,
    n_folds: int = NUM_FOLDS,
    seed: int = RANDOM_SEED,
    val_split: float = VAL_SPLIT,
) -> list[dict]:
    """
    Patient-level stratified k-fold splits.

    Returns list of dicts with keys:
        fold, train_patients, val_patients, test_patients
    """
    # One row per patient
    patient_df = (
        df[["patient_id", "label"]]
        .drop_duplicates("patient_id")
        .reset_index(drop=True)
    )

    X = patient_df["patient_id"].values
    y = patient_df["label"].values

    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits = []

    for fold_idx, (train_val_idx, test_idx) in enumerate(skf.split(X, y, groups=X)):
        test_patients     = X[test_idx].tolist()
        train_val_pts     = X[train_val_idx]
        train_val_labels  = y[train_val_idx]

        train_patients, val_patients = train_test_split(
            train_val_pts,
            test_size=val_split,
            random_state=seed + fold_idx,
            stratify=train_val_labels,
        )

        splits.append({
            "fold":             fold_idx,
            "train_patients":   train_patients.tolist(),
            "val_patients":     val_patients.tolist(),
            "test_patients":    test_patients,
        })

        logger.info(
            "Fold %d — train: %d | val: %d | test: %d patients",
            fold_idx,
            len(train_patients),
            len(val_patients),
            len(test_patients),
        )

    return splits


# ---------------------------------------------------------------------------
# CADDataset
# ---------------------------------------------------------------------------

class CADDataset(Dataset):
    """PyTorch dataset for preprocessed retinal images."""

    _NORMALISE = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])

    def __init__(
        self,
        df: pd.DataFrame,
        preprocess_method: str = "raw",
        transform=None,
        input_size: tuple = MODEL_INPUT_SIZE,
        preprocessed_root: str = PREPROCESSED_ROOT,
    ):
        self.df                 = df.reset_index(drop=True)
        self.preprocess_method  = preprocess_method
        self.input_size         = input_size
        self.preprocessed_root  = Path(preprocessed_root)
        self.transform          = transform  # albumentations Compose or None

    def __len__(self):
        return len(self.df)

    def _resolve_path(self, row) -> Path:
        if self.preprocess_method == "raw":
            return Path(row["image_path"])
        return (
            self.preprocessed_root
            / self.preprocess_method
            / row["class_name"]
            / row["patient_id"]
            / row["filename"]
        )

    def __getitem__(self, idx):
        row      = self.df.iloc[idx]
        img_path = self._resolve_path(row)

        try:
            img = cv2.imread(str(img_path))
            if img is None:
                raise FileNotFoundError(f"cv2 returned None for {img_path}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, self.input_size)
        except Exception as exc:
            logger.error("Failed to load %s: %s — using blank image", img_path, exc)
            img = np.zeros((*self.input_size, 3), dtype=np.uint8)

        if self.transform is not None:
            img = self.transform(image=img)["image"]

        tensor = self._NORMALISE(img)
        return tensor, int(row["label"]), str(row["patient_id"]), str(img_path)


# ---------------------------------------------------------------------------
# CADFeatureDataset
# ---------------------------------------------------------------------------

class CADFeatureDataset:
    """Loads precomputed handcrafted feature vectors for ML models."""

    def __init__(self, features_path: str, patient_ids: list = None):
        data  = np.load(features_path, allow_pickle=True)
        X_all = data["X"]
        y_all = data["y"]
        pids  = data["patient_ids"].astype(str)

        if patient_ids is not None:
            mask            = np.isin(pids, [str(p) for p in patient_ids])
            self.X          = X_all[mask]
            self.y          = y_all[mask]
            self.patient_ids = pids[mask]
        else:
            self.X          = X_all
            self.y          = y_all
            self.patient_ids = pids

    def get(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.X, self.y, self.patient_ids
