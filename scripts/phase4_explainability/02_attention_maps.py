"""
Phase 4 - Script 02
Attention map visualisation for ViT-B/16.
Extracts CLS token attention from the last transformer block.

Inputs:
    phase1/results/checkpoints/{method}_vit_b16_fold0.pth
    preprocessed/{method}/  (images)

Outputs:
    results/attention/{method}_vit_sample{i}.png
    results/attention_panel.png

Usage:
    python scripts/phase4_explainability/02_attention_maps.py --dry-run
    python scripts/phase4_explainability/02_attention_maps.py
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

from src.config import (
    DEVICE, PHASE1_RESULTS, PHASE4_RESULTS,
    PREPROCESSING_METHODS,
)
from src.data_loader import CADDataset, get_patient_splits, scan_dataset
from src.models.dl_models import build_model
from src.models.trainer import DLTrainer

# ---------------------------------------------------------------------------
RESULTS_DIR  = Path(PHASE4_RESULTS)
ATTN_DIR     = RESULTS_DIR / "attention"
LOGS_DIR     = RESULTS_DIR / "logs"
PHASE1_CKPT  = Path(PHASE1_RESULTS) / "checkpoints"

for d in [RESULTS_DIR, ATTN_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOGS_DIR / "02_attention_maps.txt", mode="w"),
    ],
)
logger = logging.getLogger(__name__)

N_SAMPLES = 4


# ---------------------------------------------------------------------------

def _extract_vit_attention(model: torch.nn.Module, x: torch.Tensor) -> np.ndarray:
    """
    Extracts mean CLS-token attention across heads from the last ViT block.
    Returns a (14, 14) attention map (for 224x224 input with 16x16 patches).

    Hooks on attn_drop whose *input* is the softmax attention matrix (B, heads, N, N),
    since block.attn's forward() returns the projected output (B, N, C), not the weights.
    """
    attentions = []

    def _hook(module, input, output):
        # input[0] is the attention weight matrix: (B, heads, N, N)
        if input and isinstance(input[0], torch.Tensor) and input[0].ndim == 4:
            attentions.append(input[0].detach())

    last_block = model.blocks[-1]
    # fused_attn uses F.scaled_dot_product_attention and never calls attn_drop,
    # so we force the non-fused path for this forward pass only.
    orig_fused = last_block.attn.fused_attn
    last_block.attn.fused_attn = False
    hook = last_block.attn.attn_drop.register_forward_hook(_hook)

    with torch.no_grad():
        model(x)

    hook.remove()
    last_block.attn.fused_attn = orig_fused

    if not attentions:
        return np.zeros((14, 14), dtype=np.float32)

    attn = attentions[0]        # (1, heads, N+1, N+1)
    attn = attn[0].mean(dim=0)  # (N+1, N+1) — mean over heads
    cls_attn = attn[0, 1:]      # CLS token attention to patches: (N,)
    n = int(cls_attn.shape[0] ** 0.5)
    attn_map = cls_attn.reshape(n, n).cpu().numpy()

    attn_map -= attn_map.min()
    denom = attn_map.max()
    if denom > 0:
        attn_map /= denom

    return attn_map.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run",  action="store_true",
                        help="1 method, 2 samples")
    parser.add_argument("--methods",  nargs="+", default=PREPROCESSING_METHODS)
    parser.add_argument("--fold",     type=int, default=0)
    args = parser.parse_args()

    methods   = args.methods[:1] if args.dry_run else args.methods
    n_samples = 2 if args.dry_run else N_SAMPLES

    logger.info("=" * 60)
    logger.info("Phase 4 - Script 02: ViT Attention Maps")
    logger.info("methods=%s | fold=%d | n_samples=%d", methods, args.fold, n_samples)
    logger.info("=" * 60)
    t_start = time.time()

    df_all = scan_dataset()
    splits = get_patient_splits(df_all)
    sp     = splits[args.fold]

    test_pids = set(map(str, sp["test_patients"]))
    df_test   = df_all[df_all["patient_id"].isin(test_pids)].copy()
    df_sample = pd.concat([
        df_test[df_test["label"] == 0].head(n_samples // 2),
        df_test[df_test["label"] == 1].head(n_samples // 2),
    ]).reset_index(drop=True)

    for method in methods:
        ckpt_path = PHASE1_CKPT / f"{method}_vit_b16_fold{args.fold}.pth"
        if not ckpt_path.exists():
            logger.warning("Checkpoint not found: %s — skipping", ckpt_path)
            continue

        logger.info("Method: %s", method)

        model = build_model("vit_b16", pretrained=False)
        trainer = DLTrainer(model, DEVICE, mixed_precision=False)
        trainer.load(str(ckpt_path))
        model = trainer.model.eval().to(DEVICE)

        sample_ds = CADDataset(df_sample, preprocess_method=method)

        for i in range(len(df_sample)):
            tensor, label, pid, img_path = sample_ds[i]
            x = tensor.unsqueeze(0).to(DEVICE)

            bgr = cv2.imread(img_path)
            if bgr is None:
                bgr = np.zeros((224, 224, 3), dtype=np.uint8)
            bgr = cv2.resize(bgr, (224, 224))

            attn_map = _extract_vit_attention(model, x)
            attn_resized = cv2.resize(attn_map, (224, 224))

            heatmap = cv2.applyColorMap(
                (attn_resized * 255).astype(np.uint8), cv2.COLORMAP_HOT
            )
            overlay = cv2.addWeighted(bgr, 0.5, heatmap, 0.5, 0)

            cls_name = "CAD" if label == 0 else "Normal"
            save_path = ATTN_DIR / f"{method}_vit_sample{i}_{cls_name}.png"
            cv2.imwrite(str(save_path), overlay)
            # Save raw attention map for consistency analysis
            np.save(str(ATTN_DIR / f"{method}_vit_sample{i}_attn.npy"), attn_map)

        del model, trainer
        torch.cuda.empty_cache()
        logger.info("  Saved %d attention maps for %s", len(df_sample), method)

    logger.info("=" * 60)
    logger.info("Phase 4 Script 02 done in %.1fs", time.time() - t_start)
    logger.info("DONE")


if __name__ == "__main__":
    main()
