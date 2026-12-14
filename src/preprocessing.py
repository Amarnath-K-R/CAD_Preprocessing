import logging

import cv2
import numpy as np
from skimage.filters import frangi

from src.config import IMAGE_SIZE, PREPROCESS_PARAMS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Individual preprocessing functions
# All accept BGR np.ndarray, return BGR np.ndarray at IMAGE_SIZE
# ---------------------------------------------------------------------------

def apply_raw(image: np.ndarray) -> np.ndarray:
    return cv2.resize(image, IMAGE_SIZE)


def apply_clahe(image: np.ndarray, clip_limit: float, tile_grid_size: tuple) -> np.ndarray:
    img = cv2.resize(image, IMAGE_SIZE)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def apply_ben_graham(image: np.ndarray, sigma: int, scale: int) -> np.ndarray:
    img = cv2.resize(image, IMAGE_SIZE)
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    result = cv2.addWeighted(img, 1, blurred, -1, scale)
    return np.clip(result, 0, 255).astype(np.uint8)


def apply_histogram_equalization(image: np.ndarray) -> np.ndarray:
    img = cv2.resize(image, IMAGE_SIZE)
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y = cv2.equalizeHist(y)
    ycrcb = cv2.merge([y, cr, cb])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def apply_green_channel(image: np.ndarray) -> np.ndarray:
    img = cv2.resize(image, IMAGE_SIZE)
    green = img[:, :, 1]
    return cv2.merge([green, green, green])


def apply_agcwd(image: np.ndarray) -> np.ndarray:
    img = cv2.resize(image, IMAGE_SIZE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    # Weighted probability density
    hist, _ = np.histogram(gray.flatten(), bins=256, range=(0, 1))
    prob = hist / hist.sum()
    prob_min = prob.min()
    prob_max = prob.max()

    # Weighted PDF
    if prob_max == prob_min:
        weighted_pdf = prob
    else:
        weighted_pdf = prob_max * ((prob - prob_min) / (prob_max - prob_min)) ** 0.5

    # Weighted CDF
    cdf = np.cumsum(weighted_pdf)
    cdf = cdf / cdf[-1]

    # Adaptive gamma per pixel
    gamma = 1 - cdf
    lut_idx = (gray * 255).astype(np.uint8)
    gamma_map = gamma[lut_idx]
    result = np.power(gray, gamma_map)
    result = (np.clip(result, 0, 1) * 255).astype(np.uint8)

    bgr = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
    return bgr


def apply_homomorphic_filter(
    image: np.ndarray,
    gamma_h: float,
    gamma_l: float,
    cutoff: float,
) -> np.ndarray:
    img = cv2.resize(image, IMAGE_SIZE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = np.where(gray == 0, 1e-6, gray)

    log_img = np.log(gray)

    rows, cols = log_img.shape
    fft = np.fft.fft2(log_img)
    fft_shift = np.fft.fftshift(fft)

    # Gaussian high-pass filter
    u = np.arange(rows) - rows // 2
    v = np.arange(cols) - cols // 2
    V, U = np.meshgrid(v, u)
    D = np.sqrt(U ** 2 + V ** 2)
    H = (gamma_h - gamma_l) * (1 - np.exp(-(D ** 2) / (2 * cutoff ** 2))) + gamma_l

    filtered = np.fft.ifftshift(fft_shift * H)
    result = np.real(np.fft.ifft2(filtered))
    result = np.exp(result)
    result = cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    return cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)


def apply_lab_normalization(
    image: np.ndarray,
    target_mean: np.ndarray,
    target_std: np.ndarray,
) -> np.ndarray:
    img = cv2.resize(image, IMAGE_SIZE)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)

    for c in range(3):
        channel = lab[:, :, c]
        m, s = channel.mean(), channel.std()
        if s > 0:
            lab[:, :, c] = (channel - m) / s * target_std[c] + target_mean[c]

    lab = np.clip(lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def apply_unsharp_mask(image: np.ndarray, sigma: float, amount: float) -> np.ndarray:
    img = cv2.resize(image, IMAGE_SIZE)
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    sharpened = cv2.addWeighted(img, 1 + amount, blurred, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def apply_frangi(
    image: np.ndarray,
    scale_range: tuple,
    scale_step: int,
    beta1: float,
    beta2: float,
) -> np.ndarray:
    img = cv2.resize(image, IMAGE_SIZE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    scales = range(scale_range[0], scale_range[1] + 1, scale_step)
    vessel = frangi(gray, sigmas=scales, beta=beta1, gamma=beta2)

    vessel = (cv2.normalize(vessel, None, 0, 255, cv2.NORM_MINMAX)).astype(np.uint8)
    return cv2.merge([vessel, vessel, vessel])


def apply_circular_crop(image: np.ndarray) -> np.ndarray:
    img = cv2.resize(image, IMAGE_SIZE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Threshold to find retinal disc
    _, thresh = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE,
                               np.ones((20, 20), np.uint8))

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return img

    # Largest contour = retinal boundary
    largest = max(contours, key=cv2.contourArea)
    mask = np.zeros_like(gray)
    cv2.drawContours(mask, [largest], -1, 255, thickness=cv2.FILLED)

    # Apply mask
    result = cv2.bitwise_and(img, img, mask=mask)

    # Crop to bounding box
    x, y, w, h = cv2.boundingRect(largest)
    cropped = result[y:y + h, x:x + w]

    return cv2.resize(cropped, IMAGE_SIZE)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def get_preprocessing_fn(method: str):
    """
    Returns a callable f(image) -> image with params bound from config.
    """
    params = PREPROCESS_PARAMS.get(method, {})

    if method == "raw":
        return apply_raw

    if method == "clahe":
        return lambda img: apply_clahe(img, **params)

    if method == "ben_graham":
        return lambda img: apply_ben_graham(img, **params)

    if method == "hist_eq":
        return apply_histogram_equalization

    if method == "green_channel":
        return apply_green_channel

    if method == "agcwd":
        return apply_agcwd

    if method == "homomorphic":
        return lambda img: apply_homomorphic_filter(img, **params)

    if method == "lab_norm":
        # target_mean and target_std must be injected at runtime
        # get_preprocessing_fn("lab_norm") returns a placeholder;
        # caller must use apply_lab_normalization directly with stats
        def _lab_norm_placeholder(img):
            logger.warning("lab_norm called without stats — returning raw resize")
            return cv2.resize(img, IMAGE_SIZE)
        return _lab_norm_placeholder

    if method == "unsharp_mask":
        return lambda img: apply_unsharp_mask(img, **params)

    if method == "frangi":
        return lambda img: apply_frangi(img, **params)

    if method == "circular_crop":
        return apply_circular_crop

    raise ValueError(f"Unknown preprocessing method: {method!r}")


def get_lab_norm_fn(target_mean: np.ndarray, target_std: np.ndarray):
    """Returns lab_norm function with stats bound. Use this instead of get_preprocessing_fn for lab_norm."""
    return lambda img: apply_lab_normalization(img, target_mean, target_std)
