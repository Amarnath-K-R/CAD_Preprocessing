"""Shared code of the reviewer demo (app/app.py and app/make_static_grid.py).

Every processed image comes from src/preprocessing.py and every metric from
src/utils/metrics.py. Nothing is reimplemented here. The only image used is the
public demo image app/demo_image.jpg (credit in app/IMAGE_CREDIT.md).
"""

import sys
from pathlib import Path

import cv2
import numpy as np

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# src/config.py imports torch to choose the training device, so torch (CPU
# build) is installed for this app. No model is loaded.
from src import preprocessing as prep  # noqa: E402
from src.config import IMAGE_SIZE, PREPROCESS_PARAMS  # noqa: E402
from src.utils.metrics import compute_image_quality_metrics  # noqa: E402

DEMO_IMAGE_PATH = APP_DIR / "demo_image.jpg"
CREDIT_PATH = APP_DIR / "IMAGE_CREDIT.md"

# The demo image is reduced to at most this many pixels on its long side
# before any method runs. Every method then resizes to IMAGE_SIZE (512 x 512).
MAX_SIDE = 1024

# Same order and labels as Table 1 of the paper.
METHODS = [
    ("raw", "Raw"),
    ("clahe", "CLAHE"),
    ("hist_eq", "Hist. Eq."),
    ("unsharp_mask", "Unsharp Mask"),
    ("agcwd", "AGCWD"),
    ("green_channel", "Green Channel"),
    ("lab_norm", "LAB Norm."),
    ("ben_graham", "Ben Graham"),
    ("circular_crop", "Circular Crop"),
    ("frangi", "Frangi"),
    ("homomorphic", "Homomorphic"),
]
LABEL = dict(METHODS)
KEYS = [k for k, _ in METHODS]

# The function in src/preprocessing.py that does the work for each method.
SOURCE_FN = {
    "raw": prep.apply_raw,
    "clahe": prep.apply_clahe,
    "hist_eq": prep.apply_histogram_equalization,
    "unsharp_mask": prep.apply_unsharp_mask,
    "agcwd": prep.apply_agcwd,
    "green_channel": prep.apply_green_channel,
    "lab_norm": prep.apply_lab_normalization,
    "ben_graham": prep.apply_ben_graham,
    "circular_crop": prep.apply_circular_crop,
    "frangi": prep.apply_frangi,
    "homomorphic": prep.apply_homomorphic_filter,
}

# Constants written inside the function body rather than in PREPROCESS_PARAMS.
# Each line restates src/preprocessing.py; the app also shows the full source.
FIXED_IN_CODE = {
    "raw": "Resize to 512 x 512 px only.",
    "clahe": "Applied to the L channel of LAB.",
    "hist_eq": "Global equalisation of the Y channel of YCrCb.",
    "unsharp_mask": "Output = (1 + amount) x image - amount x Gaussian blur(sigma).",
    "agcwd": "Weighting exponent 0.5. Output is greyscale.",
    "green_channel": "Green channel copied to all three channels.",
    "lab_norm": "Each of L, a and b is scaled to the target mean and SD.",
    "ben_graham": "Output = image - Gaussian blur(sigma) + scale.",
    "circular_crop": ("Grey threshold 15, closing with a 20 x 20 kernel, "
                      "largest contour as mask, crop to its bounding box, resize to 512 x 512."),
    "frangi": ("Run on the grey image. Sigmas = range(1, 11, 2) = 1, 3, 5, 7, 9. "
               "beta = beta1, gamma = beta2 in skimage.filters.frangi. Min-max scaled to 0 to 255."),
    "homomorphic": ("Gaussian high-pass on the log image in the Fourier domain. "
                    "Cutoff in frequency samples of the 512 x 512 grid. Output is greyscale."),
}


def load_demo_image(path: Path = DEMO_IMAGE_PATH):
    """Return (bgr image reduced to MAX_SIDE, original (w, h)). Raises ValueError."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("The demo image could not be read as an image.")
    h0, w0 = bgr.shape[:2]
    factor = min(1.0, MAX_SIDE / max(h0, w0))
    if factor < 1.0:
        bgr = cv2.resize(bgr, (round(w0 * factor), round(h0 * factor)),
                         interpolation=cv2.INTER_AREA)
    return bgr, (w0, h0)


def lab_stats_from_image(image_512: np.ndarray):
    """Per channel LAB mean and SD of the demo image itself.

    The study used target statistics computed from the cohort images
    (preprocessed/lab_norm_stats.npz). They are not released and are not used
    here. With the image's own statistics the output is close to Raw.
    """
    lab = cv2.cvtColor(image_512, cv2.COLOR_BGR2LAB).astype(np.float32)
    flat = lab.reshape(-1, 3)
    return flat.mean(axis=0), flat.std(axis=0)


def method_fn(key: str, lab_mean, lab_std):
    if key == "lab_norm":
        # get_preprocessing_fn("lab_norm") is a placeholder that needs injected
        # statistics, so the repository's get_lab_norm_fn is used.
        return prep.get_lab_norm_fn(lab_mean, lab_std)
    return prep.get_preprocessing_fn(key)


def run_all(bgr: np.ndarray, with_metrics: bool = True) -> dict:
    """Run all 11 methods on the demo image; optionally compute the metrics.

    Raw (the image resized to 512 x 512) is the reference for PSNR and SSIM,
    as in scripts/phase1_preprocessing/02_tier1_image_metrics.py.
    """
    raw = prep.get_preprocessing_fn("raw")(bgr)
    lab_mean, lab_std = lab_stats_from_image(raw)
    outputs, metrics = {}, {}
    for key in KEYS:
        out = method_fn(key, lab_mean, lab_std)(bgr)
        outputs[key] = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        if with_metrics:
            metrics[key] = compute_image_quality_metrics(raw, out)
    return {"outputs": outputs, "metrics": metrics,
            "lab_stats": (lab_mean.tolist(), lab_std.tolist())}


def params_text(key: str, lab_stats) -> str:
    if key == "lab_norm":
        mean, std = lab_stats
        return ("target mean (L, a, b) = " + ", ".join(f"{x:.1f}" for x in mean)
                + "; target SD = " + ", ".join(f"{x:.1f}" for x in std)
                + " (computed from the demo image)")
    p = PREPROCESS_PARAMS.get(key, {})
    if not p:
        return "none in src/config.py"
    return ", ".join(f"{k} = {v}" for k, v in p.items())


def brisque_available() -> bool:
    try:
        import brisque  # noqa: F401
        return True
    except Exception:
        return False
