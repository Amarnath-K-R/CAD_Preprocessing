import logging

import cv2
import numpy as np
import torch
import torch.nn as nn
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from torch.utils.data import DataLoader

from src.config import FEATURE_CONFIG, MODEL_INPUT_SIZE

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Handcrafted feature extractors
# ---------------------------------------------------------------------------

def extract_hog_features(image: np.ndarray, config: dict) -> np.ndarray:
    """HOG descriptor on grayscale image. Returns 1D float32 vector."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    features = hog(
        gray,
        orientations=config["orientations"],
        pixels_per_cell=config["pixels_per_cell"],
        cells_per_block=config["cells_per_block"],
        feature_vector=True,
    )
    return features.astype(np.float32)


def extract_lbp_features(image: np.ndarray, config: dict) -> np.ndarray:
    """LBP histogram on grayscale image. Returns 1D float32 vector."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(
        gray,
        P=config["n_points"],
        R=config["radius"],
        method="uniform",
    )
    n_bins = config["n_points"] + 2  # uniform LBP
    hist, _ = np.histogram(lbp.flatten(), bins=n_bins,
                           range=(0, n_bins), density=True)
    return hist.astype(np.float32)


def extract_glcm_features(image: np.ndarray, config: dict) -> np.ndarray:
    """
    GLCM texture features: contrast, dissimilarity, homogeneity,
    energy, correlation, ASM for multiple distances and angles.
    Returns 1D float32 vector.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    glcm = graycomatrix(
        gray,
        distances=config["distances"],
        angles=config["angles"],
        levels=256,
        symmetric=True,
        normed=True,
    )
    props = ["contrast", "dissimilarity", "homogeneity",
             "energy", "correlation", "ASM"]
    features = []
    for prop in props:
        feat = graycoprops(glcm, prop)   # shape: (n_distances, n_angles)
        features.extend(feat.flatten())
    return np.array(features, dtype=np.float32)


def extract_color_histogram(image: np.ndarray, config: dict) -> np.ndarray:
    """Per-channel color histogram (RGB order). Returns 1D float32 vector."""
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    bins    = config["bins"]
    features = []
    for c in range(3):
        hist, _ = np.histogram(img_rgb[:, :, c], bins=bins,
                               range=(0, 256), density=True)
        features.extend(hist)
    return np.array(features, dtype=np.float32)


def extract_all_features(image: np.ndarray, config: dict = FEATURE_CONFIG) -> np.ndarray:
    """
    Concatenate HOG + LBP + GLCM + color histogram into a single 1D vector.
    Input image is BGR uint8, resized to MODEL_INPUT_SIZE before extraction.
    """
    img = cv2.resize(image, MODEL_INPUT_SIZE)

    hog_feat   = extract_hog_features(img,   config["hog"])
    lbp_feat   = extract_lbp_features(img,   config["lbp"])
    glcm_feat  = extract_glcm_features(img,  config["glcm"])
    color_feat = extract_color_histogram(img, config["color_hist"])

    return np.concatenate([hog_feat, lbp_feat, glcm_feat, color_feat])


def get_feature_dim(config: dict = FEATURE_CONFIG) -> int:
    """Returns total feature vector length for logging purposes."""
    dummy = np.zeros((*MODEL_INPUT_SIZE, 3), dtype=np.uint8)
    return len(extract_all_features(dummy, config))


# ---------------------------------------------------------------------------
# DL feature extractor (penultimate layer via forward hook)
# ---------------------------------------------------------------------------

def extract_dl_features(
    model: nn.Module,
    dataloader: DataLoader,
    layer_name: str,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract penultimate layer activations from a trained DL model.

    Uses a named forward hook on `layer_name`.
    For spatial outputs (4D tensors), applies global average pooling.

    Returns:
        features : (N, D) float32 array
        labels   : (N,) int array
    """
    activations = []
    all_labels  = []

    def _hook(module, inp, output):
        out = output.detach()
        if out.dim() == 4:
            out = out.mean(dim=[2, 3])   # global average pool
        activations.append(out.cpu().numpy())

    # Register hook on named layer
    target = None
    for name, module in model.named_modules():
        if name == layer_name:
            target = module
            break

    if target is None:
        raise ValueError(f"Layer '{layer_name}' not found in model. "
                         f"Available: {[n for n, _ in model.named_modules()]}")

    handle = target.register_forward_hook(_hook)
    model.eval()
    model.to(device)

    with torch.no_grad():
        for batch in dataloader:
            images, labels, _, _ = batch
            model(images.to(device))
            all_labels.extend(labels.numpy().tolist())

    handle.remove()

    features = np.concatenate(activations, axis=0).astype(np.float32)
    labels   = np.array(all_labels, dtype=np.int32)

    logger.info("Extracted DL features: shape=%s from layer=%s",
                features.shape, layer_name)
    return features, labels
