"""
Saliency maps on 20 fold 0 test images, both binarisation rules, and the null baselines.
Step 1 of the revision saliency analysis (step 2: saliency_phase4.py). Loads existing
checkpoints; writes only to --out.

Checkpoints (fold 0): seed 42 = published Phase 1 checkpoints (--phase1-checkpoints); seeds 43
and 44 = retraining with ../t10_sensitivity/runner.py and saliency_seeds_plan.csv (--seed-run-dir).
Maps: Phase 4 protocol (saliency_common.py, a copy of the Phase 4 code): Grad-CAM for the CAD class
(ResNet50 layer4[-1], EfficientNet-B3 conv_head) at 224 x 224; ViT-B16 last-block CLS attention at
its native 14 x 14 grid (as Phase 4 compared ViT maps). LAB Norm. uses the images the published
checkpoints were trained on (--lab-subdir, default lab_norm: script 01, global statistics).

Images: 20 images are drawn (seed 42) from the fold 0 test set: 10 CAD and 10 Normal, one image
per patient, stratified by acquisition modality (CAD: DC 3, SC 3, OS 2, OD 2; Normal: SC 3, DC 3,
OD 2, OS 2; proportional to each class's mix). Every output names the images by number (0 to 19)
only. The list with patient ids (images_LOCAL_ONLY.csv) and the maps (maps_LOCAL_ONLY/) stay
local: never publish them.

Rules:
  (a) max80: pixel >= 0.80 x map maximum (the Phase 4 code: threshold 0.80 on maps scaled to max 1)
  (b) top20: pixel >= 80th percentile of the map's values and > 0 (zeros are excluded so that a map
      with many zero pixels does not give a 100% mask; the number of such maps is reported)

Comparisons per architecture and rule:
  between_method: seed 42, same image, the 55 method pairs
  between_seed:   same method, same image, seed pairs 42-43, 42-44, 43-44 (where available)
  different_image: seed 42, same method, two different images (190 image pairs x 11 methods)
  random_analytic: exact expected IoU of two uniform random masks inside the field of view (FOV) with
                   the sizes of each between-method pair (hypergeometric intersection)
  random_mc:      1,000 Monte Carlo draws: pick a between-method pair at random, draw two random pixel
                  masks of the same sizes inside that image's FOV, compute IoU
FOV: grey value > 15 on the raw image at 224 x 224; a 14 x 14 patch is in the FOV if more
than half its pixels are. Random masks keep the observed size, capped at the FOV size.
CI: bootstrap over images (10,000 resamples of the 20 per-image means; for different_image the
per-image mean is over all pairs that include the image). For random_mc the CI is over draws.

Outputs (in --out, default <OUTPUT_ROOT>/results/saliency/): summary.csv, pairs.csv,
mask_coverage.csv, coverage_summary.csv, checkpoints_available.csv, images_strata.csv
(image number, label, modality); local only: images_LOCAL_ONLY.csv, maps_LOCAL_ONLY/.

Usage (GPU):
    python scripts/revision/saliency/saliency_maps_and_baselines.py
"""

import argparse
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from saliency_common import ROOT, maps_for_checkpoint  # noqa: E402

import cv2
import numpy as np
import pandas as pd
from scipy.special import gammaln

from src.config import OUTPUT_ROOT, PHASE1_RESULTS  # noqa: E402

METHODS = ['raw', 'clahe', 'hist_eq', 'unsharp_mask', 'agcwd', 'green_channel', 'lab_norm', 'ben_graham',
           'circular_crop', 'frangi', 'homomorphic']
MODELS = ["resnet50", "efficientnet_b3", "vit_b16"]
SEEDS = [42, 43, 44]
ALLOC = {0: {"DC": 3, "SC": 3, "OS": 2, "OD": 2}, 1: {"SC": 3, "DC": 3, "OD": 2, "OS": 2}}
MANUSCRIPT = {"resnet50": 0.034, "efficientnet_b3": 0.066, "vit_b16": 0.037}


def pick_images(df, splits):
    rng = np.random.default_rng(42)
    test = df[df.patient_id.isin(set(map(str, splits[0]["test_patients"])))]
    chosen, used = [], set()
    for label, alloc in ALLOC.items():
        for mod, k in alloc.items():
            pool = test[(test.label == label) & (test.image_type == mod) & (~test.patient_id.isin(used))]
            pids = sorted(pool.patient_id.unique())
            for pid in rng.choice(pids, size=k, replace=False):
                rows = pool[pool.patient_id == pid].sort_values("image_path")
                chosen.append(rows.iloc[int(rng.integers(len(rows)))])
                used.add(pid)
    return pd.DataFrame(chosen).reset_index(drop=True)


def mask(m, rule):
    if rule == "max80":
        return m >= 0.80 * m.max()
    q = np.quantile(m, 0.80)
    return (m >= q) & (m > 0)


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum()) / float(u) if u else 0.0


def exp_iou(N, k1, k2):
    """Exact E[IoU] of two uniform random subsets of sizes k1, k2 of N pixels."""
    k1, k2 = min(k1, N), min(k2, N)
    if k1 == 0 and k2 == 0:
        return 0.0
    i = np.arange(max(0, k1 + k2 - N), min(k1, k2) + 1)
    lc = lambda n, k: gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)  # noqa: E731
    p = np.exp(lc(k1, i) + lc(N - k1, k2 - i) - lc(N, k2))  # hypergeometric pmf
    return float((p * i / (k1 + k2 - i)).sum())


def boot_mean(per_image, rng, n=10000):
    x = np.asarray(per_image, float)
    x = x[np.isfinite(x)]
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(OUTPUT_ROOT) / "results" / "saliency")
    ap.add_argument("--phase1-checkpoints", type=Path, default=Path(PHASE1_RESULTS) / "checkpoints")
    ap.add_argument("--seed-run-dir", type=Path, default=Path(OUTPUT_ROOT) / "results" / "saliency_seeds",
                    help="runner.py output folder of saliency_seeds_plan.csv (metrics.csv, checkpoints/)")
    ap.add_argument("--lab-subdir", default="lab_norm")
    a = ap.parse_args()
    HERE = a.out
    HERE.mkdir(parents=True, exist_ok=True)
    P1C, T05 = a.phase1_checkpoints, a.seed_run_dir
    from src.data_loader import get_patient_splits, scan_dataset
    import logging
    logging.getLogger().setLevel(logging.WARNING)  # scan_dataset logs file names; keep them off the console
    df = scan_dataset()
    imgs = pick_images(df, get_patient_splits(df))
    imgs[["patient_id", "label", "image_type", "image_path"]].to_csv(HERE / "images_LOCAL_ONLY.csv", index=False)
    meta = imgs[["label", "image_type"]].copy()
    meta["image"] = range(len(imgs))
    meta.to_csv(HERE / "images_strata.csv", index=False)  # index, label, modality only

    # FOV from the raw image at 224 x 224 (as T06)
    fov = {}
    for i, p in enumerate(imgs.image_path):  # raw image from DATA_ROOT
        g = cv2.cvtColor(cv2.resize(cv2.imread(str(p)), (224, 224)), cv2.COLOR_BGR2GRAY)
        f224 = g > 15
        fov[("cnn", i)] = f224
        fov[("vit", i)] = f224.reshape(14, 16, 14, 16).mean(axis=(1, 3)) > 0.5

    done = set(pd.read_csv(T05 / "metrics.csv").run_id) if (T05 / "metrics.csv").exists() else set()
    maps, avail = {}, []
    mapdir = HERE / "maps_LOCAL_ONLY"
    mapdir.mkdir(exist_ok=True)
    for method in METHODS:
        sub = a.lab_subdir if method == "lab_norm" else method
        for model in MODELS:
            for s in SEEDS:
                p = P1C / f"{method}_{model}_fold0.pth" if s == 42 else T05 / "checkpoints" / f"t05_{method}_{model}_s{s}_f0.pth"
                ok = p.exists() and (s == 42 or f"t05_{method}_{model}_s{s}_f0" in done)
                avail.append({"method": method, "model": model, "seed": s, "checkpoint_found": ok})
                if not ok:
                    continue
                f = mapdir / f"{method}_{model}_s{s}.npy"
                if f.exists():
                    arr = np.load(f)
                else:
                    arr = np.stack(maps_for_checkpoint(p, model, imgs, sub))
                    np.save(f, arr)
                maps[(method, model, s)] = arr
                print(f"maps {method} {model} s{s} {arr.shape}", flush=True)
    pd.DataFrame(avail).to_csv(HERE / "checkpoints_available.csv", index=False)

    n = len(imgs)
    rng = np.random.default_rng(42)
    pairs, cover = [], []
    for rule in ("max80", "top20"):
        for model in MODELS:
            fk = "vit" if model == "vit_b16" else "cnn"
            M = {k: np.stack([mask(m, rule) for m in v]) for k, v in maps.items() if k[1] == model}
            raw_zero_ties = {k: [bool(np.quantile(m, 0.8) <= 0) for m in v] for k, v in maps.items() if k[1] == model}
            for k, b in M.items():
                for i in range(n):
                    cover.append({"rule": rule, "model": model, "method": k[0], "seed": k[2], "image": i,
                                  "coverage_grid": b[i].mean(), "q80_is_zero": raw_zero_ties[k][i]})
            for m1, m2 in combinations(METHODS, 2):
                if (m1, model, 42) in M and (m2, model, 42) in M:
                    for i in range(n):
                        a, b = M[(m1, model, 42)][i], M[(m2, model, 42)][i]
                        f = fov[(fk, i)]
                        pairs.append({"rule": rule, "model": model, "kind": "between_method", "image": i, "image_b": i,
                                      "a": m1, "b": m2, "iou": iou(a, b),
                                      "random_analytic": exp_iou(int(f.sum()), int(a.sum()), int(b.sum())),
                                      "k_a": int(a.sum()), "k_b": int(b.sum())})
            for method in METHODS:
                ss = [s for s in SEEDS if (method, model, s) in M]
                for s1, s2 in combinations(ss, 2):
                    for i in range(n):
                        pairs.append({"rule": rule, "model": model, "kind": "between_seed", "image": i, "image_b": i,
                                      "a": f"{method}_s{s1}", "b": f"{method}_s{s2}",
                                      "iou": iou(M[(method, model, s1)][i], M[(method, model, s2)][i])})
                if (method, model, 42) in M:
                    for i, j in combinations(range(n), 2):
                        pairs.append({"rule": rule, "model": model, "kind": "different_image", "image": i, "image_b": j,
                                      "a": method, "b": method, "iou": iou(M[(method, model, 42)][i], M[(method, model, 42)][j])})
    P = pd.DataFrame(pairs)
    P.to_csv(HERE / "pairs.csv", index=False)
    C = pd.DataFrame(cover)
    C.to_csv(HERE / "mask_coverage.csv", index=False)

    rows = []
    for rule in ("max80", "top20"):
        for model in MODELS:
            fk = "vit" if model == "vit_b16" else "cnn"
            g = P[(P.rule == rule) & (P.model == model)]
            for kind in ("between_method", "between_seed", "different_image"):
                h = g[g.kind == kind]
                if kind == "different_image":
                    long = pd.concat([h[["image", "iou"]], h[["image_b", "iou"]].rename(columns={"image_b": "image"})])
                    per = long.groupby("image").iou.mean()
                else:
                    per = h.groupby("image").iou.mean()
                mean, lo, hi, k = boot_mean(per, rng)
                rows.append({"rule": rule, "model": model, "comparison": kind, "mean_iou": mean, "ci_low": lo, "ci_high": hi,
                             "n_images": k, "n_pairs": len(h), "pooled_pair_mean": h.iou.mean()})
            bm = g[g.kind == "between_method"]
            per = bm.groupby("image").random_analytic.mean()
            mean, lo, hi, k = boot_mean(per, rng)
            rows.append({"rule": rule, "model": model, "comparison": "random_analytic", "mean_iou": mean, "ci_low": lo,
                         "ci_high": hi, "n_images": k, "n_pairs": len(bm), "pooled_pair_mean": bm.random_analytic.mean()})
            draws = []
            idx = rng.integers(0, len(bm), 1000)
            for r in bm.iloc[idx].itertuples():
                pool = np.flatnonzero(fov[(fk, r.image)].ravel())
                k1, k2 = min(int(r.k_a), len(pool)), min(int(r.k_b), len(pool))
                A = rng.choice(pool, k1, replace=False)
                B = rng.choice(pool, k2, replace=False)
                inter = np.intersect1d(A, B).size
                draws.append(inter / (k1 + k2 - inter) if (k1 + k2) else 0.0)
            draws = np.array(draws)
            bmc = draws[rng.integers(0, 1000, (10000, 1000))].mean(1)
            rows.append({"rule": rule, "model": model, "comparison": "random_mc_1000", "mean_iou": draws.mean(),
                         "ci_low": np.percentile(bmc, 2.5), "ci_high": np.percentile(bmc, 97.5), "n_images": n,
                         "n_pairs": 1000, "pooled_pair_mean": draws.mean()})
    S = pd.DataFrame(rows)
    S["manuscript_between_method"] = S.apply(lambda r: MANUSCRIPT[r.model] if r.comparison == "between_method" else np.nan, axis=1)
    S.to_csv(HERE / "summary.csv", index=False)
    cv = C.groupby(["rule", "model"]).agg(median_coverage=("coverage_grid", "median"), mean_coverage=("coverage_grid", "mean"),
                                          maps=("coverage_grid", "size"), q80_zero=("q80_is_zero", "sum")).reset_index()
    cv.to_csv(HERE / "coverage_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(S.round(4).to_string())
    print(cv.round(4).to_string())


if __name__ == "__main__":
    main()
