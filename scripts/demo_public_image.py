"""
Run the 11 preprocessing methods and the 10 augmentations on one public fundus image.

No cohort data and no GPU are needed. Uses src/preprocessing.py, src/augmentations.py
(settings in src/augmentation_config.py) and the Mixup and CutMix formulas of
src/models/trainer.py, through app/demo_core.py (the code of the web demo).

LAB Norm.: the study used target statistics from the training images of each fold. They
are not released, so the demo uses the image's own LAB mean and SD (the output is close
to Raw).

Outputs (in --out, default <OUTPUT_ROOT>/results/demo/, ignored by git):
    preprocessing/<method>.png      11 images, 512 x 512
    augmentation/<augmentation>.png 10 images, 224 x 224 (input: --method, default raw)
    preprocessing_grid.png, augmentation_grid.png

Usage:
    python scripts/demo_public_image.py --image app/demo_image.jpg
    python scripts/demo_public_image.py --image my_fundus.jpg --seed 7 --method clahe
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import demo_core as core  # noqa: E402
from src.config import OUTPUT_ROOT  # noqa: E402


def grid(images, labels, n_cols, size):
    tiles = []
    for img, lab in zip(images, labels):
        t = cv2.resize(img, (size, size))
        t = cv2.copyMakeBorder(t, 0, 28, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(t, lab, (6, size + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(t)
    blank = np.full_like(tiles[0], 255)
    while len(tiles) % n_cols:
        tiles.append(blank)
    rows = [np.hstack(tiles[i:i + n_cols]) for i in range(0, len(tiles), n_cols)]
    return np.vstack(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", type=Path, default=core.DEMO_IMAGE_PATH)
    ap.add_argument("--out", type=Path, default=Path(OUTPUT_ROOT) / "results" / "demo")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--method", default="raw", choices=core.KEYS,
                    help="preprocessing method of the augmentation input")
    a = ap.parse_args()

    bgr, size = core.load_demo_image(a.image)
    res = core.run_all(bgr, with_metrics=False)
    (a.out / "preprocessing").mkdir(parents=True, exist_ok=True)
    (a.out / "augmentation").mkdir(parents=True, exist_ok=True)
    for key in core.KEYS:
        cv2.imwrite(str(a.out / "preprocessing" / f"{key}.png"), cv2.cvtColor(res["outputs"][key], cv2.COLOR_RGB2BGR))
    rgb = core.model_input(bgr, a.method, res["lab_stats"])
    aug = core.augment_all(rgb, a.seed)
    for key, (img, note) in aug.items():
        cv2.imwrite(str(a.out / "augmentation" / f"{key}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print(f"{core.AUG_LABEL[key]:24s} {note}")
    pg = grid([cv2.cvtColor(res["outputs"][k], cv2.COLOR_RGB2BGR) for k in core.KEYS],
              [core.LABEL[k] for k in core.KEYS], 4, 256)
    ag = grid([cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)] + [cv2.cvtColor(aug[k][0], cv2.COLOR_RGB2BGR) for k in core.AUG_KEYS],
              ["Input"] + [core.AUG_LABEL[k] for k in core.AUG_KEYS], 4, 224)
    cv2.imwrite(str(a.out / "preprocessing_grid.png"), pg)
    cv2.imwrite(str(a.out / "augmentation_grid.png"), ag)
    print(f"Wrote 11 preprocessed images, 10 augmented images and 2 grids to {a.out}")


if __name__ == "__main__":
    main()
