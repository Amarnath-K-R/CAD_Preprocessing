import logging

import cv2
import numpy as np
from skimage.measure import shannon_entropy
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tier 3 — Classification metrics
# ---------------------------------------------------------------------------

def compute_classification_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """
    y_true  : binary labels (0/1)
    y_proba : probability of class 1
    """
    y_pred = (y_proba >= threshold).astype(int)

    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tp = np.sum((y_true == 1) & (y_pred == 1))

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "auroc":             float(roc_auc_score(y_true, y_proba)),
        "auprc":             float(average_precision_score(y_true, y_proba)),
        "sensitivity":       float(sensitivity),
        "specificity":       float(specificity),
        "f1":                float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


# ---------------------------------------------------------------------------
# Tier 1 — Image quality metrics
# ---------------------------------------------------------------------------

_BRISQUE_OBJ = None

def _get_brisque():
    """Singleton — load once, reuse across threads."""
    global _BRISQUE_OBJ
    if _BRISQUE_OBJ is None:
        try:
            from brisque import BRISQUE
            _BRISQUE_OBJ = BRISQUE(url=False)
        except BaseException as exc:
            logger.warning("BRISQUE init failed: %s — scores will be NaN", exc)
    return _BRISQUE_OBJ


def _brisque_score(image_rgb: np.ndarray) -> float:
    """No-reference perceptual quality. Lower = better quality."""
    try:
        obj = _get_brisque()
        if obj is None:
            return float("nan")
        return float(obj.score(image_rgb))
    except BaseException as exc:
        logger.warning("BRISQUE score failed: %s", exc)
        return float("nan")


def compute_image_quality_metrics(
    original: np.ndarray,
    processed: np.ndarray,
) -> dict:
    """
    Both inputs are BGR numpy arrays at the same size.
    Returns Tier 1 metrics dict.
    """
    # Convert to grayscale for scalar metrics
    orig_gray = cv2.cvtColor(original,  cv2.COLOR_BGR2GRAY).astype(np.float32)
    proc_gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # --- Entropy ---
    entropy = float(shannon_entropy(proc_gray))

    # --- Edge density (Canny) ---
    edges = cv2.Canny(processed, 50, 150)
    edge_density = float(np.count_nonzero(edges) / edges.size)

    # --- Michelson contrast ---
    p_min = proc_gray.min()
    p_max = proc_gray.max()
    denom = p_max + p_min
    michelson = float((p_max - p_min) / denom) if denom > 0 else 0.0

    # --- SSIM vs raw ---
    data_range = max(orig_gray.max() - orig_gray.min(), 1.0)
    ssim_score = float(ssim(orig_gray, proc_gray, data_range=data_range))

    # --- PSNR vs raw ---
    try:
        psnr_score = float(psnr(orig_gray, proc_gray, data_range=255.0))
    except Exception:
        psnr_score = float("nan")

    # --- BRISQUE (on RGB) ---
    proc_rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
    brisque   = _brisque_score(proc_rgb)

    return {
        "brisque":            brisque,
        "entropy":            entropy,
        "edge_density":       edge_density,
        "michelson_contrast": michelson,
        "ssim_vs_raw":        ssim_score,
        "psnr_vs_raw":        psnr_score,
    }


def compute_vessel_bg_ratio(image: np.ndarray) -> float:
    """
    Simple vessel segmentation on green channel.
    Returns mean vessel intensity / mean background intensity.
    """
    green = image[:, :, 1].astype(np.float32)

    # Threshold: top 20% of pixels = vessels
    thresh = np.percentile(green, 80)
    vessel_mask = green >= thresh
    bg_mask     = ~vessel_mask

    if vessel_mask.sum() == 0 or bg_mask.sum() == 0:
        return float("nan")

    vessel_mean = green[vessel_mask].mean()
    bg_mean     = green[bg_mask].mean()

    return float(vessel_mean / bg_mean) if bg_mean > 0 else float("nan")


# ---------------------------------------------------------------------------
# Tier 2 — Feature discriminability
# ---------------------------------------------------------------------------

def compute_feature_discriminability(
    features: np.ndarray,
    labels: np.ndarray,
) -> dict:
    """
    features : (N, D) array
    labels   : (N,) binary array

    Returns Fisher Discriminant Ratio, Silhouette Score, Davies-Bouldin Index.
    """
    from sklearn.metrics import davies_bouldin_score, silhouette_score

    class0 = features[labels == 0]
    class1 = features[labels == 1]

    if len(class0) == 0 or len(class1) == 0:
        return {"fisher_discriminant_ratio": float("nan"),
                "silhouette_score": float("nan"),
                "davies_bouldin_index": float("nan")}

    # Fisher Discriminant Ratio (mean across dimensions)
    mu0, mu1   = class0.mean(axis=0), class1.mean(axis=0)
    var0, var1 = class0.var(axis=0),  class1.var(axis=0)
    denom = var0 + var1
    with np.errstate(invalid="ignore", divide="ignore"):
        fdr_per_dim = np.where(denom > 0, (mu1 - mu0) ** 2 / denom, 0.0)
    fdr = float(fdr_per_dim.mean())

    # Silhouette & Davies-Bouldin (subsample for speed if large)
    n = len(features)
    if n > 5000:
        rng = np.random.default_rng(42)
        idx = rng.choice(n, 5000, replace=False)
        feat_sub, lab_sub = features[idx], labels[idx]
    else:
        feat_sub, lab_sub = features, labels

    try:
        sil = float(silhouette_score(feat_sub, lab_sub))
    except Exception:
        sil = float("nan")

    try:
        db = float(davies_bouldin_score(feat_sub, lab_sub))
    except Exception:
        db = float("nan")

    return {
        "fisher_discriminant_ratio": fdr,
        "silhouette_score":          sil,
        "davies_bouldin_index":      db,
    }
