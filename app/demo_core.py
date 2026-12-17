"""Shared code of the reviewer demo (app/app.py, app/make_static_grid.py and
scripts/demo_public_image.py).

Every processed image comes from src/preprocessing.py, every augmentation from
src/augmentations.py (settings in src/augmentation_config.py) and every metric from
src/utils/metrics.py. Mixup and CutMix use the formulas and alphas of
src/models/trainer.py. The only image used is the public demo image
app/demo_image.jpg (credit in app/IMAGE_CREDIT.md).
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
from src.augmentation_config import AUGMENTATION_PARAMS  # noqa: E402
from src.augmentations import get_augmentation  # noqa: E402
from src.config import IMAGE_SIZE, MODEL_INPUT_SIZE, PREPROCESS_PARAMS  # noqa: E402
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
    "lab_norm": ("Each of L, a and b is scaled to the target mean and SD. In the revised "
                 "analysis the target is the mean of the per image means and SDs of the training "
                 "patients of each fold."),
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


# ---------------------------------------------------------------------------
# Settings table of the 11 methods (same as the README table)
# ---------------------------------------------------------------------------

PREPROCESSING_SETTINGS = [
    ("Raw", "BGR", "resize only"),
    ("CLAHE", "L channel of LAB", "clip limit 2.0, tiles 8 x 8"),
    ("Hist. Eq.", "Y channel of YCrCb", "global histogram equalisation"),
    ("Unsharp Mask", "BGR, each channel", "Gaussian sigma 3.0, amount 1.5"),
    ("AGCWD", "grey", "adaptive gamma, weighting exponent 0.5"),
    ("Green Channel", "G of BGR", "green channel copied to 3 channels"),
    ("LAB Norm.", "LAB, all 3 channels",
     "each channel scaled to the training mean and SD of each fold (revised analysis)"),
    ("Ben Graham", "BGR, each channel", "image - Gaussian blur (sigma 10) + 128"),
    ("Circular Crop", "grey mask, BGR output",
     "threshold 15, closing 20 x 20, largest contour, crop to bounding box"),
    ("Frangi", "grey", "sigmas 1, 3, 5, 7, 9, beta 0.5, gamma 15"),
    ("Homomorphic", "grey", "Gaussian high-pass, cutoff 30, gammaH 2.0, gammaL 0.5"),
]


# ---------------------------------------------------------------------------
# Augmentations (Phase 2)
# ---------------------------------------------------------------------------

AUGMENTATIONS = [
    ("flip", "Flip"),
    ("rotation", "Rotation"),
    ("resized_crop", "Resized crop"),
    ("elastic", "Elastic"),
    ("color_jitter", "Colour jitter"),
    ("gaussian_noise", "Gaussian noise"),
    ("brightness_contrast", "Brightness and contrast"),
    ("cutout", "Cutout"),
    ("mixup", "Mixup"),
    ("cutmix", "CutMix"),
]
AUG_LABEL = dict(AUGMENTATIONS)
AUG_KEYS = [k for k, _ in AUGMENTATIONS]

AUGMENTATION_SETTINGS = [
    ("Flip", "horizontal and vertical flip, each independent", "0.5 each"),
    ("Rotation", "angle uniform in -30 to 30 degrees", "0.8"),
    ("Resized crop", "area scale 0.8 to 1.0, aspect ratio 0.75 to 1.33, output 224 x 224", "0.8"),
    ("Elastic", "alpha 120, sigma 6", "0.5"),
    ("Colour jitter", "brightness 0.2, contrast 0.2, saturation 0.2, hue 0.1", "0.8"),
    ("Gaussian noise", "SD 0.2 to 0.44 of 255 (51 to 112 grey levels before clipping), per channel", "0.5"),
    ("Brightness and contrast", "brightness limit 0.2, contrast limit 0.2", "0.8"),
    ("Cutout", "1 to 2 holes, each side 10% to 20% of the image side, fill 0", "0.5"),
    ("Mixup", "lambda ~ Beta(0.4, 0.4), mixed with another image of the batch", "every batch"),
    ("CutMix", "lambda ~ Beta(1.0, 1.0), box pasted from another image of the batch", "every batch"),
]


def model_input(bgr: np.ndarray, key: str = "raw", lab_stats=None) -> np.ndarray:
    """The 224 x 224 RGB uint8 image that the augmentations receive (as CADDataset).

    CADDataset reads the stored image (the original file for Raw, the 512 x 512 output
    of the method otherwise), converts BGR to RGB and resizes to 224 x 224.
    """
    if key == "raw":
        img = bgr
    else:
        if lab_stats is None:
            lab_stats = lab_stats_from_image(prep.get_preprocessing_fn("raw")(bgr))
        img = method_fn(key, *lab_stats)(bgr)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, MODEL_INPUT_SIZE)


def _mix(rgb: np.ndarray, partner: np.ndarray, kind: str, rng: np.random.RandomState):
    """Mixup or CutMix of one image with a partner, as _mixup and _cutmix in trainer.py.

    The trainer mixes the normalised tensors. ImageNet normalisation is affine, so mixing
    the uint8 images and normalising afterwards gives the same result.
    """
    a = rgb.astype(np.float32)
    b = partner.astype(np.float32)
    alpha = AUGMENTATION_PARAMS[kind]["alpha"]
    lam = float(rng.beta(alpha, alpha))
    if kind == "mixup":
        out = lam * a + (1 - lam) * b
        info = f"lambda = {lam:.2f}"
    else:
        h, w = a.shape[:2]
        cut_rat = np.sqrt(1.0 - lam)
        cut_w, cut_h = int(w * cut_rat), int(h * cut_rat)
        cx, cy = rng.randint(w), rng.randint(h)
        x1, x2 = np.clip(cx - cut_w // 2, 0, w), np.clip(cx + cut_w // 2, 0, w)
        y1, y2 = np.clip(cy - cut_h // 2, 0, h), np.clip(cy + cut_h // 2, 0, h)
        out = a.copy()
        out[y1:y2, x1:x2] = b[y1:y2, x1:x2]
        lam_actual = 1.0 - (x2 - x1) * (y2 - y1) / (w * h)
        info = f"lambda = {lam_actual:.2f} (share of the original)"
    return np.clip(out, 0, 255).astype(np.uint8), info


def augment_all(rgb: np.ndarray, seed: int) -> dict:
    """Apply the 10 augmentations to one 224 x 224 RGB image with a fixed seed.

    Returns {key: (image, note)}. The note says whether a transform with p < 1 was
    applied in this draw. Mixup and CutMix need a second image of the batch; the demo
    uses the horizontally flipped demo image as that second image.
    """
    out = {}
    for i, key in enumerate(AUG_KEYS):
        if key in ("mixup", "cutmix"):
            partner = rgb[:, ::-1].copy()
            img, note = _mix(rgb, partner, key, np.random.RandomState(seed + i))
        else:
            t = get_augmentation(key)
            t.set_random_seed(seed + i)
            img = t(image=rgb)["image"]
            note = "applied" if not np.array_equal(img, rgb) else "not applied in this draw"
        out[key] = (img, note)
    return out
