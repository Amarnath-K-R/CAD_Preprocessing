"""
T10: make the preprocessing variants (CPU). Images go to <OUTPUT_ROOT>/preprocessed_variants/<variant>/
<class>/<patient>/<file>, written as script 01 writes them (cv2.imwrite, same file name, from the raw
image in DATA_ROOT). Derived images of a cohort: keep them local, never publish them.

Variants (one setting changed at a time against the published setting; repository functions only):
  clahe_clip4        CLAHE clip limit 4.0 (published 2.0), tiles 8 x 8
  clahe_tile16       CLAHE tiles 16 x 16 (published 8 x 8), clip 2.0
  green_then_clahe   Green channel, then CLAHE (clip 2.0, tiles 8 x 8)
  bengraham_then_clahe  Ben Graham (sigma 10, scale 128), then CLAHE (clip 2.0, tiles 8 x 8)
  unsharp_sigma1     unsharp mask sigma 1.0 (published 3.0), amount 1.5
  unsharp_amount05   unsharp mask amount 0.5 (published 1.5), sigma 3.0
  frangi_scales1to5  Frangi sigmas 1, 2, 3, 4, 5 (published 1, 3, 5, 7, 9), beta 0.5, gamma 15
  frangi_gamma_auto  Frangi gamma (c) = skimage default, half the maximum Hessian norm
                     (published 15), sigmas 1, 3, 5, 7, 9, beta 0.5

Usage: python scripts/revision/t10_sensitivity/make_variants.py [--variants ...] [--n-jobs 6]     (resumable: existing files are kept)
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from skimage.filters import frangi  # noqa: E402

from src.config import IMAGE_SIZE, OUTPUT_ROOT  # noqa: E402

OUT = Path(OUTPUT_ROOT) / "preprocessed_variants"
from src.preprocessing import (apply_ben_graham, apply_clahe, apply_frangi,  # noqa: E402
                               apply_green_channel, apply_unsharp_mask)


def frangi_gamma_auto(image):
    """apply_frangi with gamma left to the skimage default (gamma=None). Same steps otherwise."""
    img = cv2.resize(image, IMAGE_SIZE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    vessel = frangi(gray, sigmas=range(1, 11, 2), beta=0.5, gamma=None)
    vessel = (cv2.normalize(vessel, None, 0, 255, cv2.NORM_MINMAX)).astype(np.uint8)
    return cv2.merge([vessel, vessel, vessel])


VARIANTS = {
    "clahe_clip4": lambda im: apply_clahe(im, 4.0, (8, 8)),
    "clahe_tile16": lambda im: apply_clahe(im, 2.0, (16, 16)),
    "green_then_clahe": lambda im: apply_clahe(apply_green_channel(im), 2.0, (8, 8)),
    "bengraham_then_clahe": lambda im: apply_clahe(apply_ben_graham(im, 10, 128), 2.0, (8, 8)),
    "unsharp_sigma1": lambda im: apply_unsharp_mask(im, 1.0, 1.5),
    "unsharp_amount05": lambda im: apply_unsharp_mask(im, 3.0, 0.5),
    "frangi_scales1to5": lambda im: apply_frangi(im, (1, 5), 1, 0.5, 15),
    "frangi_gamma_auto": frangi_gamma_auto,
}


def one(variant, src, dst):
    dst = Path(dst)
    if dst.exists():
        return 0
    img = cv2.imread(src)
    if img is None:
        return 1
    dst.parent.mkdir(parents=True, exist_ok=True)
    return 0 if cv2.imwrite(str(dst), VARIANTS[variant](img)) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--n-jobs", type=int, default=6)
    a = ap.parse_args()
    import logging
    logging.disable(logging.WARNING)
    from src.data_loader import scan_dataset
    df = scan_dataset()
    for v in a.variants:
        t0 = time.time()
        jobs = [(r.image_path, OUT / v / r.class_name / r.patient_id / r.filename) for r in df.itertuples()]
        errs = Parallel(n_jobs=a.n_jobs, batch_size=32)(delayed(one)(v, s, str(d)) for s, d in jobs)
        n = sum(1 for _ in (OUT / v).rglob("*") if _.is_file())
        print(f"{time.strftime('%H:%M:%S')} {v}: {n} files, {sum(errs)} errors, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
