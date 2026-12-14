"""
Phase 4 - Script 01
Grad-CAM visualisation for CNN models (VGG16, ResNet50, EfficientNet-B3).
Generates per-method attention overlays on sample images.

Inputs:
    phase1/results/checkpoints/{method}_{model}_fold0.pth
    preprocessed/{method}/  (images)

Outputs:
    results/gradcam/{method}_{model}_sample{i}.png
    results/gradcam_panel.png

Usage:
    python scripts/phase4_explainability/01_gradcam.py --dry-run
    python scripts/phase4_explainability/01_gradcam.py
    python scripts/phase4_explainability/01_gradcam.py --methods raw clahe
"""

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import (
    DEVICE, PHASE1_RESULTS, PHASE4_RESULTS,
    PREPROCESSING_METHODS, RANDOM_SEED,
)
from src.data_loader import CADDataset, get_patient_splits, scan_dataset
from src.models.dl_models import build_model
from src.models.trainer import DLTrainer
from src.utils.visualization import plot_gradcam_panel

# ---------------------------------------------------------------------------
RESULTS_DIR  = Path(PHASE4_RESULTS)
GRADCAM_DIR  = RESULTS_DIR / "gradcam"
LOGS_DIR     = RESULTS_DIR / "logs"
PHASE1_CKPT  = Path(PHASE1_RESULTS) / "checkpoints"

for d in [RESULTS_DIR, GRADCAM_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOGS_DIR / "01_gradcam.txt", mode="w"),
    ],
)
logger = logging.getLogger(__name__)

CNN_MODELS = ["resnet50", "efficientnet_b3"]
N_SAMPLES  = 4   # images per method


# ---------------------------------------------------------------------------
# Grad-CAM implementation
# ---------------------------------------------------------------------------

class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model        = model
        self.activations  = None
        self.gradients    = None
        self._hooks = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, x: torch.Tensor, class_idx: int = 0) -> np.ndarray:
        self.model.eval()
        logits = self.model(x)
        self.model.zero_grad()
        logits[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam     = (weights * self.activations).sum(dim=1, keepdim=True)
        cam     = torch.relu(cam).squeeze().cpu().numpy()

        if cam.ndim == 0:
            return np.zeros((7, 7), dtype=np.float32)

        cam = cv2.resize(cam, (224, 224))
        cam = cam - cam.min()
        denom = cam.max()
        if denom > 0:
            cam /= denom
        return cam.astype(np.float32)

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()


def _get_target_layer(model: torch.nn.Module, model_name: str) -> torch.nn.Module:
    if model_name == "resnet50":
        return model.layer4[-1]
    if model_name == "efficientnet_b3":
        return model.conv_head
    raise ValueError(f"No target layer defined for {model_name}")


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run",  action="store_true",
                        help="1 method, 1 model, 2 samples")
    parser.add_argument("--methods",  nargs="+", default=PREPROCESSING_METHODS)
    parser.add_argument("--models",   nargs="+", default=CNN_MODELS)
    parser.add_argument("--fold",     type=int,  default=0,
                        help="Which fold checkpoint to load (default: 0)")
    args = parser.parse_args()

    methods    = args.methods[:1] if args.dry_run else args.methods
    models     = args.models[:1]  if args.dry_run else args.models
    n_samples  = 2 if args.dry_run else N_SAMPLES

    logger.info("=" * 60)
    logger.info("Phase 4 - Script 01: Grad-CAM")
    logger.info("methods=%s | models=%s | fold=%d | n_samples=%d",
                methods, models, args.fold, n_samples)
    logger.info("=" * 60)
    t_start = time.time()

    df_all = scan_dataset()
    splits = get_patient_splits(df_all)
    sp     = splits[args.fold]

    # Sample equal CAD and Normal from test set
    test_pids = set(map(str, sp["test_patients"]))
    df_test   = df_all[df_all["patient_id"].isin(test_pids)].copy()
    cad_imgs  = df_test[df_test["label"] == 0].head(n_samples // 2)
    norm_imgs = df_test[df_test["label"] == 1].head(n_samples // 2)
    df_sample = pd.concat([cad_imgs, norm_imgs]).reset_index(drop=True)

    all_images  = []
    all_cams    = []
    all_methods = []

    for method in methods:
        logger.info("-" * 40)
        logger.info("Method: %s", method)

        for model_name in models:
            ckpt_path = PHASE1_CKPT / f"{method}_{model_name}_fold{args.fold}.pth"
            if not ckpt_path.exists():
                logger.warning("Checkpoint not found: %s — skipping", ckpt_path)
                continue

            model = build_model(model_name, pretrained=False)
            trainer = DLTrainer(model, DEVICE, mixed_precision=False)
            trainer.load(str(ckpt_path))
            model = trainer.model.eval()

            try:
                target_layer = _get_target_layer(model, model_name)
            except ValueError as e:
                logger.warning("%s", e)
                continue

            gradcam = GradCAM(model, target_layer)

            sample_ds = CADDataset(df_sample, preprocess_method=method)

            method_images = []
            method_cams   = []

            for i in range(len(df_sample)):
                tensor, label, pid, img_path = sample_ds[i]
                x = tensor.unsqueeze(0).to(DEVICE)

                # Raw BGR image for overlay
                bgr = cv2.imread(img_path)
                if bgr is None:
                    bgr = np.zeros((224, 224, 3), dtype=np.uint8)
                bgr = cv2.resize(bgr, (224, 224))

                cam = gradcam(x, class_idx=0)  # CAD class

                # Save individual overlay
                heatmap = cv2.applyColorMap(
                    (cam * 255).astype(np.uint8), cv2.COLORMAP_JET
                )
                overlay = cv2.addWeighted(bgr, 0.6, heatmap, 0.4, 0)
                save_path = GRADCAM_DIR / f"{method}_{model_name}_sample{i}.png"
                cv2.imwrite(str(save_path), overlay)
                # Save raw cam for consistency analysis
                np.save(str(GRADCAM_DIR / f"{method}_{model_name}_sample{i}_cam.npy"), cam)

                method_images.append(bgr)
                method_cams.append(cam)

            gradcam.remove_hooks()

            all_images.extend(method_images)
            all_cams.extend(method_cams)
            all_methods.append(f"{method}\n({model_name})")

            del model, trainer, gradcam
            torch.cuda.empty_cache()

            logger.info("  %s/%s — %d samples saved", method, model_name, len(method_images))

    # --- Panel ---
    if all_images:
        panel_path = str(RESULTS_DIR / "gradcam_panel.png")
        plot_gradcam_panel(all_images, all_cams, all_methods, panel_path)

    logger.info("=" * 60)
    logger.info("Phase 4 Script 01 done in %.1fs", time.time() - t_start)
    logger.info("DONE")


if __name__ == "__main__":
    main()
