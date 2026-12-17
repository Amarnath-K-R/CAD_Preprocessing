"""
Write the run plans of the revision for runner.py.

  t10_plan.csv            T10 preprocessing sensitivity: 11 settings x 2 models x 5 folds = 110 runs.
                          Reference runs (published setting) and variants (one setting changed
                          at a time; images from make_variants.py). Seed 42 (+ fold in the runner).
  saliency_seeds_plan.csv Saliency seed runs: 11 methods x 3 models, fold 0, seeds 43 and 44 = 66
                          runs. Seed 42 is the published Phase 1 checkpoint.

Columns: run_id, method, img_root, img_subdir, aug, model, fold, seed (see runner.py).
img_root "" = <OUTPUT_ROOT>/preprocessed (script 01 output); "preprocessed_variants" = the
output of make_variants.py (relative to OUTPUT_ROOT).

Usage:
    python scripts/revision/t10_sensitivity/make_plans.py --out results/t10
"""

import argparse
from pathlib import Path

import pandas as pd

T10 = [  # (setting, image folder, image root)
    ("clahe_ref", "clahe", ""),
    ("clahe_clip4", "clahe_clip4", "preprocessed_variants"),
    ("clahe_tile16", "clahe_tile16", "preprocessed_variants"),
    ("green_then_clahe", "green_then_clahe", "preprocessed_variants"),
    ("bengraham_then_clahe", "bengraham_then_clahe", "preprocessed_variants"),
    ("unsharp_ref", "unsharp_mask", ""),
    ("unsharp_sigma1", "unsharp_sigma1", "preprocessed_variants"),
    ("unsharp_amount05", "unsharp_amount05", "preprocessed_variants"),
    ("frangi_ref", "frangi", ""),
    ("frangi_scales1to5", "frangi_scales1to5", "preprocessed_variants"),
    ("frangi_gamma_auto", "frangi_gamma_auto", "preprocessed_variants"),
]
T10_MODELS = ["resnet50", "efficientnet_b3"]
SAL_METHODS = ["raw", "clahe", "hist_eq", "unsharp_mask", "agcwd", "green_channel", "lab_norm",
               "ben_graham", "circular_crop", "frangi", "homomorphic"]
SAL_MODELS = ["resnet50", "efficientnet_b3", "vit_b16"]


def t10_plan():
    rows = []
    for setting, sub, root in T10:
        for model in T10_MODELS:
            for k in range(5):
                rows.append({"run_id": f"t10_{setting}_{model}_f{k}", "method": setting, "img_root": root,
                             "img_subdir": sub, "aug": "none", "model": model, "fold": k, "seed": 42})
    return pd.DataFrame(rows)


def saliency_seeds_plan():
    rows = []
    for method in SAL_METHODS:
        for model in SAL_MODELS:
            for s in (43, 44):
                # lab_norm: the images the published checkpoints were trained on (script 01,
                # global statistics), so that seeds 42, 43 and 44 are comparable.
                rows.append({"run_id": f"t05_{method}_{model}_s{s}_f0", "method": method, "img_root": "",
                             "img_subdir": method, "aug": "none", "model": model, "fold": 0, "seed": s})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    t10_plan().to_csv(out / "t10_plan.csv", index=False)
    saliency_seeds_plan().to_csv(out / "saliency_seeds_plan.csv", index=False)
    print(f"wrote {out / 't10_plan.csv'} and {out / 'saliency_seeds_plan.csv'}")


if __name__ == "__main__":
    main()
