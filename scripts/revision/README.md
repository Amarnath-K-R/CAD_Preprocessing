# Revision analyses

Scripts added in the revision. Run them from the repository root, after Phase 1 (and Phase 2 where stated). They use the same `src/` code, the same patient level splits (`get_patient_splits()`, seed 42) and the same training settings as the original study, unless a section says otherwise.

Paths come from `DATA_ROOT` and `OUTPUT_ROOT` (see the main README). Every script writes to a folder under `<OUTPUT_ROOT>/results/`, which git ignores. Some outputs hold patient identifiers or image file names (prediction files, image lists, checkpoints, saliency maps). Each script names them in its docstring. Keep them local and never publish them. The released tables in `tables/revision/` hold aggregate values only.

| Folder | Analysis | Released tables | GPU |
|---|---|---|---|
| `lab_norm_perfold/` | LAB Norm. with targets from the training patients of each fold | (in the paper) | yes |
| `retfound/` | RETFound fine tuning, Raw, CLAHE, Ben Graham, 5 folds | `tables/revision/retfound/` | yes |
| `thresholds/` | validation selected thresholds and decision curves | `tables/revision/thresholds/`, `tables/revision/decision_curves/` | no |
| `t10_sensitivity/` | T10: preprocessing parameter sensitivity; also trains the saliency seed runs | `tables/revision/t10_sensitivity/` | yes |
| `saliency/` | saliency on 20 fold 0 test images, 80% of max rule, null baselines, faithfulness and sanity checks | `tables/revision/saliency_phase4/` | yes |
| `augmentation_paired/` | each augmentation against no augmentation, paired by fold | `tables/revision/augmentation_paired/` | no |
| `variance/` | variance decomposition (ANOVA) of AUROC and saliency agreement | `tables/revision/variance/` | no |

Convergence tables (`tables/revision/convergence/`) were extracted from the Phase 1 training log and the Phase 2 results table. The raw training logs are not released.

## LAB Norm. per fold (`lab_norm_perfold/`)

```bash
python scripts/revision/lab_norm_perfold/lab_norm_perfold.py      # images, 5 folds
python scripts/revision/lab_norm_perfold/train_dl_perfold.py      # ResNet50, EfficientNet-B3, ViT-B16
python scripts/revision/lab_norm_perfold/train_ml_perfold.py      # SVM, random forest, XGBoost
```

The target mean and SD of each LAB channel are the means of the per image means and SDs of the training patients of fold k (not validation, not test). Fold k trains and tests on the images made with the fold k targets. Everything else is as in Phase 1.

## RETFound (`retfound/`)

```bash
python scripts/revision/retfound/finetune_retfound.py --weights /path/to/RETFound_mae_natureCFP.pth
```

RETFound: https://github.com/rmaphoh/RETFound_MAE. Download the colour fundus weights there. The weights keep their own licence (CC BY-NC 4.0) and are not part of this repository.

Settings of the run (`retfound/retfound_settings.json`):

| Setting | Value |
|---|---|
| Model | timm `vit_large_patch16_224`, RETFound colour fundus MAE weights, global average pooling with fc_norm, new linear head (trunc normal, SD 2e-5) |
| Input | 224 x 224, ImageNet normalisation, no augmentation (as Phase 1) |
| Batch | effective 32 (micro batch 16, gradient accumulation 2); evaluation batch 64 |
| Learning rate | base 5e-3, peak = base x 32 / 256 = 6.25e-4; layer wise decay 0.65; 10 warmup epochs, then half cycle cosine to 1e-6 |
| Optimiser | AdamW, weight decay 0.05 (none on biases, norms, cls token and position embedding); gradient clipping 1.0 |
| Regularisation | drop path 0.2 |
| Loss | cross entropy with balanced class weights from the training images |
| Epochs and early stopping | at most 50 epochs; stop after 7 epochs without a gain in validation AUROC, not before epoch 10; best validation AUROC weights restored |
| Precision | bfloat16 training with gradient checkpointing; fp32 evaluation |
| Seed | 42 + fold |

The script writes validation and test predictions of the best epoch model for the threshold analysis.

## Thresholds and decision curves (`thresholds/`)

```bash
python scripts/revision/thresholds/thresholds.py --manifest my_manifest.csv
```

The manifest lists one row per run and fold: `source, method, aug, model, fold, val_csv, test_csv`. Each prediction file has one row per image with `patient_id`, `y_true_cad` (1 = CAD) and `p_cad`. `t10_sensitivity/runner.py`, `lab_norm_perfold/train_dl_perfold.py` and `retfound/finetune_retfound.py` write such files. For the published Phase 1 and Phase 2 checkpoints, the predictions were made by scoring each checkpoint again on the validation and test patients of its fold, in fp32. The classical models were refitted on the training patients only, because the published fits also used the validation patients.

Rules, chosen on the validation patients of each fold only, then applied to the test patients of that fold:

- `sens70`: the highest threshold with validation sensitivity of at least 0.70;
- `youden`: the threshold with the highest validation Youden index;
- `fixed05`: 0.5, the original rule.

Both the patient level (mean P(CAD) of the patient's images) and the image level are reported. Decision curves pool the test predictions of the 5 folds (net benefit at thresholds 0.01 to 0.99).

## T10 parameter sensitivity (`t10_sensitivity/`)

```bash
python scripts/revision/t10_sensitivity/make_variants.py           # CPU, variant images
python scripts/revision/t10_sensitivity/make_plans.py --out results/t10
python scripts/revision/t10_sensitivity/runner.py --plan results/t10/t10_plan.csv --out results/t10 --no-stop-on-zero
python scripts/revision/t10_sensitivity/t10_analysis.py --run-dir results/t10 --plan results/t10/t10_plan.csv
```

One setting is changed at a time against the published setting, for ResNet50 and EfficientNet-B3, 5 folds each:

| Setting | Change |
|---|---|
| `clahe_clip4` | CLAHE clip limit 4.0 (published 2.0) |
| `clahe_tile16` | CLAHE tiles 16 x 16 (published 8 x 8) |
| `green_then_clahe` | green channel, then CLAHE |
| `bengraham_then_clahe` | Ben Graham, then CLAHE |
| `unsharp_sigma1` | unsharp mask sigma 1.0 (published 3.0) |
| `unsharp_amount05` | unsharp mask amount 0.5 (published 1.5) |
| `frangi_scales1to5` | Frangi sigmas 1, 2, 3, 4, 5 (published 1, 3, 5, 7, 9) |
| `frangi_gamma_auto` | Frangi gamma left to the skimage default (published 15) |

Each variant is compared with a reference run of the published setting (`clahe_ref`, `unsharp_ref`, `frangi_ref`) trained by the same runner, paired by fold. The 95% CI of the mean difference comes from 10,000 bootstrap resamples of the 5 fold differences.

`runner.py` is the general training driver of the revision. It runs the Phase 1 and Phase 2 training (same splits, models, class weights, `DLTrainer` and augmentations) for every row of a plan, resumes after an interruption, stops a job if a validation AUROC would be 0.0, and saves validation and test predictions.

## Saliency (`saliency/`)

```bash
python scripts/revision/t10_sensitivity/make_plans.py --out results/saliency_seeds
python scripts/revision/t10_sensitivity/runner.py --plan results/saliency_seeds/saliency_seeds_plan.csv --out results/saliency_seeds --no-stop-on-zero
python scripts/revision/saliency/saliency_maps_and_baselines.py
python scripts/revision/saliency/saliency_phase4.py
```

- Images: 20 fold 0 test images (seed 42), 10 CAD and 10 Normal, one per patient, stratified by image type. Outputs name them 0 to 19.
- Maps: Phase 4 protocol. Grad-CAM for the CAD class (ResNet50 `layer4[-1]`, EfficientNet-B3 `conv_head`) at 224 x 224; ViT-B16 last block CLS attention on its native 14 x 14 grid. Maps are scaled to a maximum of 1.
- Rule: a pixel is salient if it is at least 80% of the map maximum (the Phase 4 code). The top 20% rule is also computed, for comparison.
- Comparisons: between methods (55 pairs, seed 42 checkpoints), between seeds (42, 43, 44), between different images, and random masks inside the field of view (exact expected IoU and 1,000 Monte Carlo draws). CIs: 10,000 bootstrap resamples of the 20 images.
- `saliency_phase4.py`: mean IoU and Pearson r per model for all 55 pairs, outlier pairs (Frangi or homomorphic, 19) and the other 36; deletion and insertion faithfulness and the cascading weight randomisation check on 10 of the 20 images (ResNet50, Raw).

## Paired augmentation (`augmentation_paired/`) and variance (`variance/`)

```bash
python scripts/revision/augmentation_paired/augmentation_paired.py
python scripts/revision/variance/variance_decomposition.py
```

Both read only the released tables in `tables/`, so they run without any data. Their outputs equal `tables/revision/augmentation_paired/` and `tables/revision/variance/`.

- Paired augmentation: for each preprocessing method, model and augmentation (90 cells), the fold level difference AUROC(augmentation) - AUROC(no augmentation), with a bootstrap 95% CI, an exact Wilcoxon signed rank p and Benjamini-Hochberg adjustment over the 90 tests.
- Variance: ordinary least squares ANOVA with fold as a block; type II sums of squares; the variance share of a term is its eta squared.
