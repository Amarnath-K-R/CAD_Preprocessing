import os
from pathlib import Path
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# Set with environment variables; the defaults are relative to the repository root.
#   DATA_ROOT     folder with Data/CAD/<patient_id>/*.jpg and Data/Normal/<patient_id>/*.jpg
#   OUTPUT_ROOT   folder that receives preprocessed images, logs and per-phase results
#   METADATA_CSV  optional metadata file; if set, it replaces the folder scan (docs/metadata_schema.md)
# ---------------------------------------------------------------------------
REPO_ROOT    = Path(__file__).resolve().parents[1]
DATA_ROOT    = os.environ.get("DATA_ROOT",   str(REPO_ROOT / "Data"))
OUTPUT_ROOT  = os.environ.get("OUTPUT_ROOT", str(REPO_ROOT))
METADATA_CSV = os.environ.get("METADATA_CSV") or None

PREPROCESSED_ROOT = str(Path(OUTPUT_ROOT) / "preprocessed")
LOGS_ROOT         = str(Path(OUTPUT_ROOT) / "logs")

SCRIPTS_ROOT      = str(REPO_ROOT / "scripts")

# Convenience: per-phase results dirs (created at script start, not here)
PHASE1_RESULTS = str(Path(OUTPUT_ROOT) / "scripts" / "phase1_preprocessing" / "results")
PHASE2_RESULTS = str(Path(OUTPUT_ROOT) / "scripts" / "phase2_augmentation" / "results")
PHASE3_RESULTS = str(Path(OUTPUT_ROOT) / "scripts" / "phase3_correlation" / "results")
PHASE4_RESULTS = str(Path(OUTPUT_ROOT) / "scripts" / "phase4_explainability" / "results")

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
CLASSES = {"CAD": 0, "Normal": 1}

IMAGE_SIZE       = (512, 512)   # size at which preprocessed images are stored
MODEL_INPUT_SIZE = (224, 224)   # size fed into models

NUM_FOLDS   = 5
VAL_SPLIT   = 0.15
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Preprocessing method registry
# ---------------------------------------------------------------------------
PREPROCESSING_METHODS = [
    "raw",
    "clahe",
    "ben_graham",
    "hist_eq",
    "green_channel",
    "agcwd",
    "homomorphic",
    "lab_norm",
    "unsharp_mask",
    "frangi",
    "circular_crop",
]

# ---------------------------------------------------------------------------
# Preprocessing hyperparameters
# ---------------------------------------------------------------------------
PREPROCESS_PARAMS = {
    "raw": {},
    "clahe": {
        "clip_limit": 2.0,
        "tile_grid_size": (8, 8),
    },
    "ben_graham": {
        "sigma": 10,
        "scale": 128,
    },
    "hist_eq": {},
    "green_channel": {},
    "agcwd": {},
    "homomorphic": {
        "gamma_h": 2.0,
        "gamma_l": 0.5,
        "cutoff": 30,
    },
    "lab_norm": {},   # target_mean/target_std loaded from lab_norm_stats.npz at runtime
    "unsharp_mask": {
        "sigma": 3.0,
        "amount": 1.5,
    },
    "frangi": {
        "scale_range": (1, 10),
        "scale_step": 2,
        "beta1": 0.5,
        "beta2": 15,
    },
    "circular_crop": {},
}

# ---------------------------------------------------------------------------
# Augmentation method registry
# ---------------------------------------------------------------------------
AUGMENTATION_METHODS = [
    "flip",
    "rotation",
    "resized_crop",
    "elastic",
    "color_jitter",
    "gaussian_noise",
    "brightness_contrast",
    "cutout",
    "mixup",
    "cutmix",
]

# ---------------------------------------------------------------------------
# Model registries
# ---------------------------------------------------------------------------
ML_MODELS = ["svm", "random_forest", "xgboost"]
DL_MODELS = ["resnet50", "efficientnet_b3", "vit_b16"]

# ---------------------------------------------------------------------------
# DL training hyperparameters
# ---------------------------------------------------------------------------
DL_TRAINING = {
    "batch_size": 32,
    "epochs": 50,
    "early_stopping_patience": 7,
    "learning_rate": 1e-4,
    "weight_decay": 1e-4,
    "scheduler": "cosine",
    "num_workers": 4,
    "pin_memory": True,
    "mixed_precision": True,
}

# ---------------------------------------------------------------------------
# Handcrafted feature extraction
# ---------------------------------------------------------------------------
FEATURE_CONFIG = {
    "hog": {
        "orientations": 9,
        "pixels_per_cell": (16, 16),
        "cells_per_block": (2, 2),
    },
    "lbp": {
        "n_points": 24,
        "radius": 3,
    },
    "glcm": {
        "distances": [1, 3],
        "angles": [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
    },
    "color_hist": {
        "bins": 64,
        "channels": "rgb",
    },
}

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
