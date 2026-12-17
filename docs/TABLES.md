# Released tables and figures

Every file in `tables/` is a copy of an output of the published run. None of them holds patient level data. The scripts never read these copies. They write fresh files to `OUTPUT_ROOT/scripts/<phase>/results/` (see [`REPRODUCING.md`](REPRODUCING.md)).

## Shared conventions

| Item | Meaning |
|---|---|
| `method` | preprocessing method key: `raw`, `clahe`, `ben_graham`, `hist_eq`, `green_channel`, `agcwd`, `homomorphic`, `lab_norm`, `unsharp_mask`, `frangi`, `circular_crop` |
| `model` | `svm`, `random_forest`, `xgboost`, `resnet50`, `efficientnet_b3`, `vit_b16` |
| `augmentation` | `flip`, `rotation`, `resized_crop`, `elastic`, `color_jitter`, `gaussian_noise`, `brightness_contrast`, `cutout`, `mixup`, `cutmix` |
| `fold` | test fold 0 to 4 of the patient level 5 fold split |
| classification metrics | `auroc`, `auprc`, `sensitivity`, `specificity`, `f1`, `balanced_accuracy`. Computed per image on the test fold, with CAD as the positive class. Threshold 0.5 for the threshold based metrics. |
| summary files with two header rows | written by `pandas` from a `groupby(...).agg(["mean", "std"])`. The first row names the metric and the second row names the statistic (`mean` or `std`). Read with `pd.read_csv(path, header=[0, 1], index_col=k)`, where `k` lists the key columns: `0` for `tier1_summary.csv`; `[0, 1]` for `tier3_ml_summary.csv`, `tier3_summary.csv` and `aug_dl_summary.csv`; `[0, 1, 2]` for `augmentation_summary.csv`. |

## Phase 1: `tables/phase1_preprocessing/`

| File | Rows | One row per | Columns |
|---|---|---|---|
| `tier1_summary.csv` | 11 methods | method | mean and SD of `brisque`, `entropy`, `edge_density`, `michelson_contrast`, `ssim_vs_raw`, `psnr_vs_raw`, `vessel_bg_ratio` over all images. Two header rows. |
| `tier2_metrics.csv` | 11 | method | `fisher_discriminant_ratio`, `silhouette_score`, `davies_bouldin_index`, `method` |
| `tier2_summary.csv` | 11 | method | the same values, `method` first |
| `tier3_ml_metrics.csv` | 165 | method, model, fold (classical models) | `method`, `model`, `fold`, the six classification metrics |
| `tier3_ml_summary.csv` | 33 | method, model | mean and SD of the six metrics over folds. Two header rows. |
| `tier3_dl_metrics.csv` | 165 | method, model, fold (deep models) | `best_val_auroc` (validation AUROC of the restored weights), `best_epoch` (1 based), `elapsed_s` (seconds), the six metrics |
| `tier3_dl_summary.csv` | 33 | method, model | mean of the six metrics over folds |
| `tier3_combined.csv` | 330 | method, model, fold (all six models) | ML and DL rows together. `source` is `ml` or `dl`. `best_val_auroc`, `best_epoch` and `elapsed_s` are empty for ML rows. |
| `tier3_summary.csv` | 66 | method, model | mean and SD of the six metrics. Two header rows. |
| `tier3_friedman.csv` | 36 | model, metric | Friedman test across the 11 methods with folds as blocks: `friedman_stat`, `p_value`, `significant` (p < 0.05) |
| `tier3_posthoc.csv` | 297 | (model, metric, method) | Nemenyi post hoc p values, written only for the 27 model and metric pairs with a significant Friedman test. Each block is an 11 x 11 matrix. Columns `0` to `10` and the row order within a block are the methods in alphabetical order: agcwd, ben_graham, circular_crop, clahe, frangi, green_channel, hist_eq, homomorphic, lab_norm, raw, unsharp_mask. |

## Phase 2: `tables/phase2_augmentation/`

| File | Rows | One row per | Columns |
|---|---|---|---|
| `aug_dl_metrics.csv` | 450 | augmentation, preprocessing method, model, fold | `augmentation`, `preprocess_method` (`raw`, `clahe` or `ben_graham`), `model`, `fold`, `best_val_auroc`, `best_epoch`, `elapsed_s`, the six metrics |
| `aug_dl_summary.csv` | 30 | augmentation, model | mean and SD over folds **and over the three preprocessing methods**. Two header rows. |
| `augmentation_summary.csv` | 90 | augmentation, preprocessing method, model | mean and SD over folds, preprocessing methods kept apart. Two header rows. |
| `augmentation_statistical_tests.csv` | 153 | test | 18 Friedman rows (`test` = `friedman`: `model`, `metric`, `friedman_stat`, `p_value`, `significant`) and 135 pairwise Wilcoxon rows (`test` = `wilcoxon_bonferroni`: `augmentation_a`, `augmentation_b`, `p_value`, `significant_bonferroni`) |
| `best_pipeline.json` | 1 | | the (preprocessing, augmentation, model) with the highest mean AUROC over folds: `raw`, `cutmix`, `resnet50`, 0.6704 |

## Phase 3: `tables/phase3_correlation/`

| File | Rows | Columns |
|---|---|---|
| `correlation_tier1_vs_tier3.csv` | 6 | `tier1_metric`, `spearman_rho`, `p_value`, `significant`, `n_methods` (11) |
| `correlation_tier2_vs_tier3.csv` | 3 | `tier2_metric`, `spearman_rho`, `p_value`, `significant`, `n_methods` |
| `correlation_results.csv` | 9 | both tables together, with `tier` (1 or 2) |

Each row correlates one image metric with AUROC across the 11 methods. The image metric is its mean over all images of a method. AUROC is its mean over all six models and all five folds of a method (from `tier3_combined.csv`). The p values are not corrected for multiple tests.

## Phase 4: `tables/phase4_explainability/`

| File | Rows | One row per | Columns |
|---|---|---|---|
| `consistency_scores.csv` | 660 | model, sample image, method pair | `model`, `sample` (0 to 3), `method_a`, `method_b`, `iou`, `pearson` |
| `consistency_summary.csv` | 165 | model, method pair | `mean_iou`, `mean_pearson` over the 4 sample images |

The 4 sample images are the first 2 CAD and the first 2 Normal test images of fold 0. IoU uses saliency maps binarised at 0.80 after min-max scaling. `pearson` is the Pearson correlation of the two maps.

## Revision: `tables/revision/`

Aggregated outputs of the revision analyses (`scripts/revision/`, see [`../scripts/revision/README.md`](../scripts/revision/README.md)). No file holds a patient identifier, an image file name or a per patient or per image value. Patient level metrics use the mean predicted CAD probability of each patient's images.

| File | Rows | One row per | Columns |
|---|---|---|---|
| `convergence/convergence_summary_phase1.csv` | 44 | method and model (and one pooled row per method over the 3 models) | `n_runs`, mean and SD of `best_epoch`, `epochs_run`, `run_time_s` (seconds) and `mean_epoch_s_after_first`; `n_best_epoch` (runs with a valid best epoch) |
| `convergence/convergence_summary_phase2.csv` | 120 | method, augmentation and model (and pooled rows) | `n_runs`, mean and SD of `best_epoch`, `epochs_run_rule` (best epoch + 7, at most 50) and `run_time_s`; `n_training_time`, `n_with_epoch_log` |
| `thresholds/thresholds_summary.csv` | 990 | source, method, augmentation, model, level, rule | mean and SD over the 5 folds of `sensitivity`, `specificity`, `ppv`, `npv`, `f1` and `threshold`; `n_folds`, `n_folds_ppv_undefined`; `*_pooled` from the summed confusion matrix |
| `thresholds/thresholds_per_fold.csv` | 4,950 | the same, per fold | `threshold`, validation sensitivity and specificity at that threshold, test confusion counts (`test_tp`, `test_fp`, `test_fn`, `test_tn`) and test metrics |
| `thresholds/thresholds_key_pipelines.csv` | 66 | key pipeline, level, rule | mean (SD) over folds as text, and pooled sensitivity and specificity |
| `decision_curves/decision_curves.csv` | 990 | pipeline, level, threshold (0.01 to 0.99) | `net_benefit`, `treat_all`, `treat_none`, `n`, `prevalence` (5 folds pooled) |
| `decision_curves/decision_curves_summary.csv` | 10 | pipeline and level | thresholds where the model beats both references, largest gain, net benefit at 0.1, 0.2 and 0.3 |
| `retfound/retfound_auroc_per_fold.csv` | 15 | method and fold | best validation AUROC, best epoch, epochs run, test set size, image level and patient level metrics at 0.5 |
| `retfound/retfound_auroc_summary.csv` | 3 | method | mean and SD over folds of image and patient level AUROC and AUPRC; the largest difference from an earlier identical run (0.0) |
| `t10_sensitivity/t10_summary.csv` | 22 | setting and model | `n_folds`, mean and SD of AUROC and patient AUROC, sensitivity, specificity, best epoch, epochs run; `published_phase1_auroc` for the reference settings |
| `t10_sensitivity/t10_paired.csv` | 16 | variant and model | reference setting, `n_folds`, mean paired AUROC difference (variant minus reference) with bootstrap 95% CI, folds where the variant is better |
| `augmentation_paired/augmentation_paired_cells.csv` | 90 | method, model, augmentation | Phase 1 and Phase 2 mean AUROC, mean fold difference with bootstrap 95% CI, folds better, exact Wilcoxon p and Benjamini-Hochberg p over the 90 tests |
| `augmentation_paired/augmentation_paired_pooled_by_aug.csv` | 10 | augmentation | the same, pooled over the 9 cells (45 pairs that share folds; secondary) |
| `variance/variance_anova.csv` | 33 | analysis and term | `df`, `SS`, `F`, `p`, `partial_eta_sq`, `eta_sq` (the variance share of the term) |
| `saliency_phase4/fig4_bar_data.csv` | 6 | model and pair group | mean IoU and mean Pearson r with bootstrap 95% CIs over the 20 images (80% of max rule) |
| `saliency_phase4/pairs_55_means.csv` | 165 | model and method pair | `pair_group` (outlier = Frangi or homomorphic in the pair), mean `iou` and `pearson` over the 20 images |
| `saliency_phase4/summary.csv` | 30 | rule, model, comparison | mean IoU with bootstrap 95% CI for between methods, between seeds, different images and random masks (exact and 1,000 Monte Carlo draws); rule `max80` (80% of the map maximum, used in the paper) and `top20` (for comparison). `manuscript_between_method` holds the values of the first submission, for reference |

Levels: `patient` and `image`. Rules: `fixed05` (0.5), `sens70` (highest threshold with validation sensitivity of at least 0.70), `youden` (highest validation Youden index). Sources: `phase1_dl`, `phase2_dl`, `phase1_ml_refit_train_only` (classical models refitted on training patients only) and `retfound_rerun`.

## Figures

| Folder | Content |
|---|---|
| `figures/paper_figures/` | Figure 2, Figure 3 and Figure 6 of the paper. Plots only, no patient images. |
| `figures/training_curves/resnet50_raw_frangi_curves.*` | Supplementary figure: training loss, validation AUROC and learning rate per epoch for ResNet50 with Raw and Frangi, all 5 folds. Data in `resnet50_raw_frangi_curves.csv`, per fold summary in `fold_summary.csv`. |
| `figures/training_curves/all_dl_curves.csv` | Per epoch curves of every Phase 1 deep learning run (2,097 rows). `val_auroc_not_computed` marks EfficientNet-B3 epochs where the validation AUROC could not be computed (see [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md)). |
| `figures/training_curves/all_dl_fold_summary.csv` | One row per run: best epoch, epochs run, and a check against `tier3_dl_metrics.csv` (`matches_tier3`, `curve_status`). |
| `figures/training_curves/all_runs/` | One plot per (model, method), 33 in total. |
