"""
Validation-selected thresholds and decision curves (revision).

For every run with validation and test predictions:
  level "patient": mean P(CAD) over the images of each patient; level "image": per image.
  Rules, chosen on the VALIDATION patients of the fold only (never on test):
    sens70 : the highest threshold t with validation sensitivity >= 0.70 (P(CAD) >= t is
             positive). Among thresholds meeting the constraint it gives the highest specificity.
    youden : the threshold maximising sensitivity + specificity - 1 on validation
             (candidates: the validation scores; ties -> highest threshold).
    fixed05: 0.5, the published rule, for reference.
  The threshold is then applied to the TEST patients of the same fold.
  Test metrics: sensitivity, specificity, PPV, NPV, F1 (CAD positive). PPV is NaN if nothing is
  called positive.
Summary per source, method, augmentation, model, level and rule:
  mean and SD over the 5 folds, and "pooled" = metrics of the summed confusion matrix of 5 folds.

Decision curves (test predictions of all 5 folds pooled, patient and image level):
  net benefit NB(t) = TP/n - FP/n * t/(1-t), t = 0.01..0.99; treat-all and treat-none.
  Pipelines: Phase 2 CutMix + Raw + ResNet50 (best pipeline), Phase 1 Raw with ResNet50,
  EfficientNet-B3 and ViT-B16, and RETFound Raw.
  The models were trained with class-weighted loss and are not calibrated; net benefit uses the
  predicted probability as the risk threshold as it is.

Inputs
  --manifest: a CSV with one row per run and fold:
      source, method, aug, model, fold, val_csv, test_csv
  source is a free label (the released tables use phase1_dl, phase2_dl,
  phase1_ml_refit_train_only and retfound_rerun). val_csv and test_csv are prediction files
  with the columns patient_id, y_true_cad (1 = CAD), p_cad (predicted probability of CAD),
  one row per image. scripts/revision/t10_sensitivity/runner.py and
  scripts/revision/retfound/finetune_retfound.py write files in this format.
  Prediction files hold patient ids: keep them local.

Outputs (in --out, default <OUTPUT_ROOT>/results/thresholds/; no patient IDs):
    thresholds_per_fold.csv, thresholds_summary.csv, thresholds_summary.md, decision_curves.csv

Usage:
    python scripts/revision/thresholds/thresholds.py --manifest my_manifest.csv
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from src.config import OUTPUT_ROOT


def sources(manifest: Path):
    m = pd.read_csv(manifest)
    need = ["source", "method", "aug", "model", "fold", "val_csv", "test_csv"]
    missing = [c for c in need if c not in m.columns]
    if missing:
        sys.exit(f"manifest is missing columns: {missing}")
    base = manifest.resolve().parent
    items = []
    for r in m.itertuples():
        v, t = Path(r.val_csv), Path(r.test_csv)
        v = v if v.is_absolute() else base / v
        t = t if t.is_absolute() else base / t
        items.append(({"source": r.source, "method": r.method, "aug": r.aug, "model": r.model,
                       "fold": int(r.fold)}, v, t))
    return items


def level_df(path, level):
    d = pd.read_csv(path, dtype={"patient_id": str})
    if level == "patient":
        d = d.groupby("patient_id").agg(y_true_cad=("y_true_cad", "first"), p_cad=("p_cad", "mean")).reset_index()
    return d.y_true_cad.values.astype(int), d.p_cad.values.astype(float)


def thr_sens70(y, p, target=0.70):
    pos = np.sort(p[y == 1])[::-1]
    n = int(np.ceil(target * len(pos)))
    return float(pos[n - 1])


def thr_youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    i = int(np.flatnonzero(j == j.max())[0])          # roc_curve thresholds are decreasing
    return float(min(thr[i], 1.0))


def confusion(y, p, t):
    pred = p >= t
    return dict(tp=int((pred & (y == 1)).sum()), fp=int((pred & (y == 0)).sum()),
                fn=int((~pred & (y == 1)).sum()), tn=int((~pred & (y == 0)).sum()))


def rates(c):
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    div = lambda a, b: a / b if b else np.nan
    sens, spec, ppv, npv = div(tp, tp + fn), div(tn, tn + fp), div(tp, tp + fp), div(tn, tn + fn)
    f1 = div(2 * tp, 2 * tp + fp + fn)
    return dict(sensitivity=sens, specificity=spec, ppv=ppv, npv=npv, f1=f1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True,
                    help="CSV with columns source, method, aug, model, fold, val_csv, test_csv")
    ap.add_argument("--out", type=Path, default=Path(OUTPUT_ROOT) / "results" / "thresholds")
    args = ap.parse_args()
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    src = sources(args.manifest)
    rows = []
    for meta, vpath, tpath in src:
        if not (vpath.exists() and tpath.exists()):
            continue
        for level in ("patient", "image"):
            yv, pv = level_df(vpath, level)
            yt, pt = level_df(tpath, level)
            if not (np.isfinite(pv).all() and np.isfinite(pt).all()):
                rows.append({**meta, "level": level, "rule": "all", "note": "non-finite predictions"})
                continue
            for rule, t in (("sens70", thr_sens70(yv, pv)), ("youden", thr_youden(yv, pv)), ("fixed05", 0.5)):
                cv, ct = confusion(yv, pv, t), confusion(yt, pt, t)
                rows.append({**meta, "level": level, "rule": rule, "threshold": t,
                             "val_sensitivity": rates(cv)["sensitivity"], "val_specificity": rates(cv)["specificity"],
                             **{f"test_{k}": v for k, v in ct.items()}, **rates(ct)})
    pf = pd.DataFrame(rows)
    pf.to_csv(OUT / "thresholds_per_fold.csv", index=False)

    keys = ["source", "method", "aug", "model", "level", "rule"]
    mets = ["sensitivity", "specificity", "ppv", "npv", "f1"]
    ok = pf.dropna(subset=["threshold"])
    g = ok.groupby(keys)
    summ = g[mets + ["threshold"]].agg(["mean", "std"])
    summ.columns = [f"{a}_{'mean' if b == 'mean' else 'sd'}_over_folds" for a, b in summ.columns]
    summ["n_folds"] = g.size()
    summ["n_folds_ppv_undefined"] = g["ppv"].apply(lambda s: int(s.isna().sum()))
    pooled = g[["test_tp", "test_fp", "test_fn", "test_tn"]].sum()
    pr = pooled.apply(lambda r: pd.Series(rates({"tp": r.test_tp, "fp": r.test_fp, "fn": r.test_fn, "tn": r.test_tn})), axis=1)
    pr.columns = [f"{c}_pooled" for c in pr.columns]
    summ = summ.join(pr).reset_index()
    summ.to_csv(OUT / "thresholds_summary.csv", index=False)

    # Markdown: patient level, sens70 and youden, Phase 1 + RETFound + best pipeline
    sel = summ[(summ.level == "patient") & (summ.rule != "fixed05") &
               ((summ.aug == "none") | ((summ.method == "raw") & (summ.aug == "cutmix")))]
    lines = ["# Validation-selected thresholds, applied to test (patient level, mean over 5 folds)", "",
             "Rules chosen on validation patients only. Mean over folds; pooled = summed confusion matrix.", "",
             "| Source | Method | Aug | Model | Rule | Sens | Spec | PPV | NPV | F1 | Sens pooled | Spec pooled |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sel.itertuples():
        lines.append(f"| {r.source} | {r.method} | {r.aug} | {r.model} | {r.rule} | {r.sensitivity_mean_over_folds:.3f} | "
                     f"{r.specificity_mean_over_folds:.3f} | {r.ppv_mean_over_folds:.3f} | {r.npv_mean_over_folds:.3f} | "
                     f"{r.f1_mean_over_folds:.3f} | {r.sensitivity_pooled:.3f} | {r.specificity_pooled:.3f} |")
    (OUT / "thresholds_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Decision curves
    pipes = {"P2 CutMix+Raw+ResNet50": ("phase2_dl", "raw", "cutmix", "resnet50"),
             "P1 Raw+ResNet50": ("phase1_dl", "raw", "none", "resnet50"),
             "P1 Raw+EfficientNet-B3": ("phase1_dl", "raw", "none", "efficientnet_b3"),
             "P1 Raw+ViT-B16": ("phase1_dl", "raw", "none", "vit_b16"),
             "RETFound Raw (rerun)": ("retfound_rerun", "raw", "none", "retfound_vit_l")}
    dc = []
    ts = np.round(np.arange(0.01, 1.0, 0.01), 2)
    for name, (s, m, a, mod) in pipes.items():
        files = [t for meta, v, t in src if (meta["source"], meta["method"], meta["aug"], meta["model"]) == (s, m, a, mod) and t.exists()]
        if len(files) != 5:
            continue
        for level in ("patient", "image"):
            ys, ps = zip(*[level_df(f, level) for f in files])
            y, p = np.concatenate(ys), np.concatenate(ps)
            n, prev = len(y), y.mean()
            for t in ts:
                c = confusion(y, p, t)
                dc.append({"pipeline": name, "level": level, "threshold": t,
                           "net_benefit": c["tp"] / n - c["fp"] / n * t / (1 - t),
                           "treat_all": prev - (1 - prev) * t / (1 - t), "treat_none": 0.0, "n": n, "prevalence": prev})
    pd.DataFrame(dc).to_csv(OUT / "decision_curves.csv", index=False)
    print(f"{len(pf)} per-fold rows, {len(summ)} summary rows, {len(dc)} decision-curve rows")


if __name__ == "__main__":
    main()
