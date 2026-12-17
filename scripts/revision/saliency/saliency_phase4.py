"""
Phase 4 saliency statistics on the 20 fold 0 test images (step 2; run
saliency_maps_and_baselines.py first: seed 42, 10 CAD and 10 Normal), rule 0.80 of map maximum
(the Phase 4 code), seed 42 checkpoints. Uses the saved maps in <--maps-dir>/maps_LOCAL_ONLY and,
for part 5, the published ResNet50 Raw fold 0 checkpoint. Writes only to --out. Every output
names the images by number (0 to 19) only.

Parts 1 to 4: all 55 method pairs per model; ViT-B16 on its native 14 x 14 grid.
  IoU and Pearson r per (pair, image) as in Phase 4 (Pearson undefined when a map is constant).
  CI: 10,000 bootstrap resamples of the 20 images; the statistic is the mean over images of the
  per-image mean over the pairs in the group.
  Outlier-involved pairs: Frangi or homomorphic in the pair (19); non-outlier pairs: the other 36.
Part 5 (ResNet50, Raw, fold 0, seed 42 checkpoint, Grad-CAM for the CAD class, as Phase 4):
  10 images = 5 CAD and 5 Normal from the 20: in each class the first image of each modality in the
  drawn order (DC, SC, OS or OD), plus the next image in the drawn order.
  Deletion: pixels set to black in the most-salient-first order, 2% per step (50 steps).
  Insertion: from a blurred copy (Gaussian, sigma 10 px), the original pixels are put back in the same
  order. Score: softmax P(CAD). AUC: trapezoid over the fraction of pixels (0 to 1).
  Reference: the same curves for 10 random pixel orders per image (seed 42).
  Ties in the map (zeros after ReLU) are broken at random.
  Sanity check (cascading randomisation, Adebayo et al. 2018): re-initialise fc, then layer4, layer3,
  layer2, layer1, then the stem (cumulative, torch seed 42), recompute Grad-CAM, and compare with the
  trained map: Spearman rank correlation and IoU under the 0.80-of-max rule.

Outputs (in --out, default <OUTPUT_ROOT>/results/saliency_phase4/): pairs_image_level.csv,
pairs_55_means.csv, summary_by_model.csv, fig4_bar_data.csv, faithfulness_per_image.csv,
faithfulness_curves.csv, faithfulness_summary.csv, sanity_per_image.csv, sanity_summary.csv,
part5_images.csv (image number, label, modality).

Usage (GPU for part 5):
    python scripts/revision/saliency/saliency_phase4.py
"""

import argparse
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from saliency_common import ROOT, GradCAM, target_layer  # noqa: E402

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

from src.config import OUTPUT_ROOT, PHASE1_RESULTS  # noqa: E402

AP = argparse.ArgumentParser()
AP.add_argument("--maps-dir", type=Path, default=Path(OUTPUT_ROOT) / "results" / "saliency",
                help="--out folder of saliency_maps_and_baselines.py")
AP.add_argument("--out", type=Path, default=Path(OUTPUT_ROOT) / "results" / "saliency_phase4")
ARGS = AP.parse_args() if __name__ == "__main__" else AP.parse_args([])
HERE = ARGS.out
MAPS = ARGS.maps_dir / "maps_LOCAL_ONLY"
METHODS = ['raw', 'clahe', 'hist_eq', 'unsharp_mask', 'agcwd', 'green_channel', 'lab_norm', 'ben_graham',
           'circular_crop', 'frangi', 'homomorphic']
MODELS = ["resnet50", "efficientnet_b3", "vit_b16"]
OUTL = {"frangi", "homomorphic"}
rng = np.random.default_rng(42)
trapz = getattr(np, "trapezoid", None) or np.trapz


def iou80(a, b):
    ba, bb = a >= 0.80 * a.max(), b >= 0.80 * b.max()
    u = np.logical_or(ba, bb).sum()
    return float(np.logical_and(ba, bb).sum()) / float(u) if u else 0.0


def pear(a, b):
    a, b = a.ravel(), b.ravel()
    if np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return np.nan
    return float(pearsonr(a, b)[0])


def boot(per_image, n=10000):
    x = np.asarray(per_image, float)
    x = x[np.isfinite(x)]
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), len(x)


def parts_1_to_4():
    rows = []
    for model in MODELS:
        M = {m: np.load(MAPS / f"{m}_{model}_s42.npy") for m in METHODS}
        for a, b in combinations(METHODS, 2):
            for i in range(M[a].shape[0]):
                rows.append({"model": model, "method_a": a, "method_b": b, "image": i,
                             "pair_group": "outlier" if ({a, b} & OUTL) else "non_outlier",
                             "iou": iou80(M[a][i], M[b][i]), "pearson": pear(M[a][i], M[b][i])})
    P = pd.DataFrame(rows)
    P.to_csv(HERE / "pairs_image_level.csv", index=False)
    pair = P.groupby(["model", "method_a", "method_b", "pair_group"], sort=False)[["iou", "pearson"]].mean().reset_index()
    pair.to_csv(HERE / "pairs_55_means.csv", index=False)

    out = []
    for model in MODELS:
        for grp in ("all", "non_outlier", "outlier"):
            g = P[P.model == model] if grp == "all" else P[(P.model == model) & (P.pair_group == grp)]
            pm = pair[pair.model == model] if grp == "all" else pair[(pair.model == model) & (pair.pair_group == grp)]
            mi, li, hi, ni = boot(g.groupby("image").iou.mean())
            mr, lr, hr, nr = boot(g.groupby("image").pearson.mean())
            out.append({"model": model, "pair_group": grp, "n_pairs": int(len(pm)), "n_images": ni,
                        "mean_iou": mi, "iou_ci_low": li, "iou_ci_high": hi,
                        "pairs_with_nonzero_mean_iou": int((pm.iou > 0).sum()),
                        "mean_pearson": mr, "pearson_ci_low": lr, "pearson_ci_high": hr,
                        "pearson_pair_min": pm.pearson.min(), "pearson_pair_max": pm.pearson.max(),
                        "pearson_single_min": g.pearson.min(), "pearson_single_max": g.pearson.max(),
                        "pearson_undefined": int(g.pearson.isna().sum())})
    S = pd.DataFrame(out)
    S.to_csv(HERE / "summary_by_model.csv", index=False)
    S[S.pair_group != "all"][["model", "pair_group", "n_pairs", "n_images", "mean_iou", "iou_ci_low", "iou_ci_high",
                               "mean_pearson", "pearson_ci_low", "pearson_ci_high"]].to_csv(HERE / "fig4_bar_data.csv", index=False)
    return S


def pick10(imgs):
    keep = []
    for label in (0, 1):
        idx = [i for i in range(len(imgs)) if imgs.label[i] == label]
        firsts = []
        for i in idx:
            if imgs.image_type[i] not in [imgs.image_type[j] for j in firsts]:
                firsts.append(i)
        extra = [i for i in idx if i not in firsts][:5 - len(firsts)]
        keep += sorted(firsts + extra)
    return keep


def part_5():
    from src.data_loader import CADDataset
    from src.models.dl_models import build_model
    dev = "cuda"
    imgs = pd.read_csv(ARGS.maps_dir / "images_LOCAL_ONLY.csv")
    sel = pick10(imgs)
    sub = imgs.iloc[sel].reset_index(drop=True)
    ds = CADDataset(sub, preprocess_method="raw")
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def load():
        m = build_model("resnet50", pretrained=False)
        st = torch.load(str(Path(PHASE1_RESULTS) / "checkpoints" / "raw_resnet50_fold0.pth"), map_location=dev, weights_only=True)
        m.load_state_dict(st["model_state"])
        return m.to(dev).eval()

    model = load()
    saved = np.load(MAPS / "raw_resnet50_s42.npy")
    faith, curves, sanity = [], [], []
    steps = np.linspace(0, 1, 51)
    for k in range(len(sub)):
        x = ds[k][0]
        gc = GradCAM(model, target_layer(model, "resnet50"))
        cam = gc(x.unsqueeze(0).to(dev), class_idx=0)
        gc.remove_hooks()
        img = (x * std + mean).clamp(0, 1)  # RGB in [0,1]
        blur = torch.from_numpy(cv2.GaussianBlur(img.permute(1, 2, 0).numpy(), (0, 0), 10)).permute(2, 0, 1)
        black = torch.zeros_like(img)
        npx = 224 * 224

        def curve(order, start, end):
            batch = []
            for f in steps:
                msk = torch.zeros(npx)
                msk[torch.from_numpy(order[:int(round(f * npx))])] = 1
                msk = msk.view(1, 224, 224)
                batch.append(((start * (1 - msk) + end * msk) - mean) / std)
            with torch.no_grad():
                p = torch.softmax(model(torch.stack(batch).to(dev)), 1)[:, 0].cpu().numpy()
            return p

        tie = rng.random(npx)
        order = np.lexsort((tie, -cam.ravel()))  # most salient first, ties at random
        d = curve(order, img, black)
        ins = curve(order, blur, img)
        rd, ri = [], []
        for _ in range(10):
            ro = rng.permutation(npx)
            rd.append(trapz(curve(ro, img, black), steps))
            ri.append(trapz(curve(ro, blur, img), steps))
        faith.append({"image": sel[k], "label": "CAD" if sub.label[k] == 0 else "Normal", "modality": sub.image_type[k],
                      "p_cad_original": float(d[0]), "p_cad_blurred": float(ins[0]),
                      "deletion_auc": float(trapz(d, steps)), "deletion_auc_random": float(np.mean(rd)),
                      "insertion_auc": float(trapz(ins, steps)), "insertion_auc_random": float(np.mean(ri)),
                      "map_equals_saved": float(np.abs(cam - saved[sel[k]]).max())})
        for f, a, b in zip(steps, d, ins):
            curves.append({"image": sel[k], "fraction": f, "p_cad_deletion": a, "p_cad_insertion": b})

    # cascading randomisation
    stages = [("fc", ["fc"]), ("layer4", ["layer4"]), ("layer3", ["layer3"]), ("layer2", ["layer2"]),
              ("layer1", ["layer1"]), ("stem", ["conv1", "bn1"])]
    trained = []
    for k in range(len(sub)):
        gc = GradCAM(model, target_layer(model, "resnet50"))
        trained.append(gc(ds[k][0].unsqueeze(0).to(dev), class_idx=0))
        gc.remove_hooks()
    torch.manual_seed(42)
    rmodel = load()
    done = []
    for name, mods in stages:
        for mname in mods:
            for mod in getattr(rmodel, mname).modules():
                if hasattr(mod, "reset_parameters"):
                    mod.reset_parameters()
                if hasattr(mod, "reset_running_stats"):
                    mod.reset_running_stats()
        done.append(name)
        rmodel.eval()
        for k in range(len(sub)):
            gc = GradCAM(rmodel, target_layer(rmodel, "resnet50"))
            rc = gc(ds[k][0].unsqueeze(0).to(dev), class_idx=0)
            gc.remove_hooks()
            const = np.std(rc) < 1e-8
            sanity.append({"randomised_up_to": name, "layers_randomised": "+".join(done), "image": sel[k],
                           "spearman": np.nan if const else float(spearmanr(trained[k].ravel(), rc.ravel())[0]),
                           "iou80": iou80(trained[k], rc) if not const else 0.0, "random_map_constant": bool(const)})
    F, C, Sn = pd.DataFrame(faith), pd.DataFrame(curves), pd.DataFrame(sanity)
    F.to_csv(HERE / "faithfulness_per_image.csv", index=False)
    C.to_csv(HERE / "faithfulness_curves.csv", index=False)
    Sn.to_csv(HERE / "sanity_per_image.csv", index=False)
    pd.DataFrame({"image": sel, "label": sub.label.map({0: "CAD", 1: "Normal"}), "modality": sub.image_type}).to_csv(HERE / "part5_images.csv", index=False)

    rows = []
    for col in ("deletion_auc", "deletion_auc_random", "insertion_auc", "insertion_auc_random"):
        m, lo, hi, n = boot(F[col])
        rows.append({"measure": col, "mean": m, "ci_low": lo, "ci_high": hi, "n_images": n})
    for nm, diff in (("deletion_minus_random", F.deletion_auc - F.deletion_auc_random),
                     ("insertion_minus_random", F.insertion_auc - F.insertion_auc_random)):
        m, lo, hi, n = boot(diff)
        rows.append({"measure": nm, "mean": m, "ci_low": lo, "ci_high": hi, "n_images": n,
                     "images_better_than_random": int((diff < 0).sum() if nm.startswith("del") else (diff > 0).sum())})
    FS = pd.DataFrame(rows)
    FS.to_csv(HERE / "faithfulness_summary.csv", index=False)
    srows = []
    for name, g in Sn.groupby("randomised_up_to", sort=False):
        ms, ls, hs, ns = boot(g.spearman)
        mi, li, hi, ni = boot(g.iou80)
        srows.append({"randomised_up_to": name, "mean_spearman": ms, "spearman_ci_low": ls, "spearman_ci_high": hs,
                      "n_defined": ns, "mean_iou80": mi, "iou_ci_low": li, "iou_ci_high": hi,
                      "constant_maps": int(g.random_map_constant.sum())})
    SS = pd.DataFrame(srows)
    SS.to_csv(HERE / "sanity_summary.csv", index=False)
    return F, FS, SS


if __name__ == "__main__":
    HERE.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    S = parts_1_to_4()
    print(S.round(4).to_string())
    F, FS, SS = part_5()
    print(F.round(4).to_string())
    print(FS.round(4).to_string())
    print(SS.round(4).to_string())
