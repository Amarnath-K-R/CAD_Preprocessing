# Manifest

Every file in this repository (151 files) and its purpose.

## (root)

| File | Purpose |
|---|---|
| `.gitignore` | Keeps data, images, checkpoints, features, results, logs and caches out of git. |
| `LICENSE` | MIT licence for the code. The demo image keeps its own licence (`app/IMAGE_CREDIT.md`). |
| `MANIFEST.md` | This file: every file in the repository with its purpose. |
| `README.md` | Overview, study design, folder map, how to run, data layout, what is not released. |
| `RELEASE_CHECK.md` | Privacy scan results, exclusions, code changes and open issues for this release. |
| `requirements.txt` | Exact package versions of the published run (Python 3.10.9, CUDA 12.4). |

## docs

| File | Purpose |
|---|---|
| `README.md` | Index of the documentation. |
| `REPRODUCING.md` | Step by step guide to run the pipeline: inputs, outputs, options, run times. |
| `CODE_REFERENCE.md` | Functions and settings in `src/`. |
| `TABLES.md` | Column by column description of every released table and figure. |
| `KNOWN_ISSUES.md` | Limitations of the code and of the published run. |
| `metadata_schema.md` | Column schema for a user supplied metadata file, with a fake example. |
| `METHODOLOGY.md` | Technical methodology, checked line by line against the code. |

## app

| File | Purpose |
|---|---|
| `app.py` | Streamlit reviewer demo with four pages: preprocessing viewer, augmentation, image quality, results (convergence, thresholds, decision curves). |
| `demo_core.py` | Shared code of the demo and of `scripts/demo_public_image.py`. Calls `src/preprocessing.py`, `src/augmentations.py` and `src/utils/metrics.py`; Mixup and CutMix follow `src/models/trainer.py`. |
| `make_static_grid.py` | Writes `static_grid.png` with the same code as the app. |
| `static_grid.png` | Static grid of all 11 methods on the demo image, for when the online app is asleep. |
| `demo_image.jpg` | Public fundus image (Mikael Häggström, Wikimedia Commons, CC0 1.0). Not from the study cohort. |
| `IMAGE_CREDIT.md` | Source, author and licence of the demo image. |
| `requirements.txt` | Pinned packages for the demo only (CPU torch, headless OpenCV, albumentations 2.0.8, BRISQUE). |
| `packages.txt` | System package for Streamlit Community Cloud (C compiler for `libsvm-official`). |
| `README.md` | What the demo shows, how to run it, and the image credit. |

## src

| File | Purpose |
|---|---|
| `__init__.py` | Package marker. |
| `augmentation_config.py` | Every augmentation setting of Phase 2: the values albumentations 2.0.8 applied. |
| `augmentations.py` | Builds the Phase 2 albumentations strategies from `augmentation_config.py`. |
| `config.py` | All paths (from environment variables), hyperparameters and method registries. |
| `data_loader.py` | Folder scan or metadata loading, patient level splits, PyTorch dataset, feature dataset. |
| `feature_extraction.py` | HOG, LBP, GLCM and colour histogram features (6,350 values per image). |
| `preprocessing.py` | The 11 preprocessing functions and the registry get_preprocessing_fn(). |

## src/models

| File | Purpose |
|---|---|
| `__init__.py` | Package marker. |
| `dl_models.py` | timm model builder for ResNet50, EfficientNet-B3 and ViT-B16. |
| `ml_models.py` | SVM, random forest and XGBoost pipelines with fixed settings. |
| `trainer.py` | DLTrainer: AMP, cosine schedule, early stopping on validation AUROC, mixup and CutMix (alphas from `augmentation_config.py`), inference. |

## src/utils

| File | Purpose |
|---|---|
| `__init__.py` | Package marker. |
| `metrics.py` | Classification metrics, Tier 1 image quality metrics, Tier 2 discriminability. |
| `stats.py` | Friedman, Nemenyi style post hoc, Wilcoxon, Bonferroni and Spearman helpers. |
| `visualization.py` | Plotting helpers used by the scripts. |

## scripts

| File | Purpose |
|---|---|
| `demo_public_image.py` | Runs the 11 methods and 10 augmentations on one public image (CPU, no cohort data). |

## scripts/revision

| File | Purpose |
|---|---|
| `README.md` | The revision analyses: what each script does, how to run it, RETFound settings. |
| `lab_norm_perfold/lab_norm_perfold.py` | LAB Norm. images with target statistics from the training patients of each fold. |
| `lab_norm_perfold/train_dl_perfold.py` | Trains the three deep models on the per fold LAB Norm. images. |
| `lab_norm_perfold/train_ml_perfold.py` | Features and classical models on the per fold LAB Norm. images. |
| `retfound/finetune_retfound.py` | RETFound (ViT-L/16) fine tuning on the benchmark folds; weights not included. |
| `retfound/retfound_settings.json` | Settings, package versions and weights checksum of the revision RETFound run (no paths). |
| `thresholds/thresholds.py` | Validation selected thresholds (0.5, sens 0.70, Youden) and decision curves from prediction files. |
| `t10_sensitivity/make_variants.py` | Images of the T10 preprocessing variants. |
| `t10_sensitivity/make_plans.py` | Writes the T10 plan (110 runs) and the saliency seed plan (66 runs). |
| `t10_sensitivity/runner.py` | Resumable deep learning runner of the revision (Phase 1 and 2 training, predictions saved). |
| `t10_sensitivity/t10_analysis.py` | T10 summary and paired differences with bootstrap CIs. |
| `saliency/saliency_common.py` | Grad-CAM, ViT attention and IoU helpers copied from the Phase 4 scripts. |
| `saliency/saliency_maps_and_baselines.py` | Saliency maps on 20 fold 0 test images, both binarisation rules, null baselines. |
| `saliency/saliency_phase4.py` | 55 pair IoU and Pearson statistics, Fig. 4 data, faithfulness and sanity checks. |
| `augmentation_paired/augmentation_paired.py` | Each augmentation against no augmentation, paired by fold (90 cells). |
| `variance/variance_decomposition.py` | ANOVA variance shares of AUROC and saliency agreement. |

## scripts/phase1_preprocessing

| File | Purpose |
|---|---|
| `01_apply_preprocessing.py` | Applies the 11 methods and saves 512 x 512 images; computes LAB statistics. |
| `02_tier1_image_metrics.py` | Tier 1 image quality metrics per image and per method. |
| `03_extract_handcrafted_features.py` | Extracts handcrafted features per method (.npz). |
| `04_tier2_feature_discriminability.py` | Tier 2 discriminability metrics, t-SNE and UMAP plots. |
| `05_train_ml_models.py` | Trains and tests SVM, random forest and XGBoost on all methods and folds. |
| `06_train_dl_models.py` | Trains and tests the three deep learning models on all methods and folds (--resume). |
| `07_tier3_aggregate_results.py` | Aggregates Tier 3 results, Friedman and post hoc tests, heatmap and CD diagram. |

## scripts/phase2_augmentation

| File | Purpose |
|---|---|
| `01_augmentation_study.py` | Trains the deep learning models with each augmentation for one preprocessing method (--method, --resume). |
| `02_compare_augmentations.py` | Summaries, Friedman and Wilcoxon tests, best pipeline for Phase 2. |

## scripts/phase3_correlation

| File | Purpose |
|---|---|
| `01_correlation_analysis.py` | Spearman correlation of Tier 1 and Tier 2 metrics with mean AUROC. |

## scripts/phase4_explainability

| File | Purpose |
|---|---|
| `01_gradcam.py` | Grad-CAM maps for ResNet50 and EfficientNet-B3. |
| `02_attention_maps.py` | CLS attention maps for ViT-B16. |
| `03_consistency_scores.py` | Pairwise IoU and Pearson consistency of saliency maps across methods (pixels at least 80% of the map maximum). |

## tables/phase1_preprocessing

| File | Purpose |
|---|---|
| `tier1_summary.csv` | Tier 1 metrics, mean and SD per method. |
| `tier2_metrics.csv` | Tier 2 metrics per method. |
| `tier2_summary.csv` | Tier 2 metrics per method (summary layout). |
| `tier3_combined.csv` | ML and DL test results per method, model and fold. |
| `tier3_dl_metrics.csv` | DL test results per method, model and fold, with best epoch. |
| `tier3_dl_summary.csv` | DL results, mean per method and model. |
| `tier3_friedman.csv` | Friedman tests per model and metric. |
| `tier3_ml_metrics.csv` | ML test results per method, model and fold. |
| `tier3_ml_summary.csv` | ML results, mean and SD per method and model. |
| `tier3_posthoc.csv` | Post hoc p value matrices per model and metric. |
| `tier3_summary.csv` | All Tier 3 results, mean and SD per method and model. |

## tables/phase2_augmentation

| File | Purpose |
|---|---|
| `aug_dl_metrics.csv` | Phase 2 test results per augmentation, method, model and fold. |
| `aug_dl_summary.csv` | Phase 2 means per augmentation and model, pooled over the three preprocessing methods. |
| `augmentation_statistical_tests.csv` | Phase 2 Friedman and pairwise Wilcoxon tests. |
| `augmentation_summary.csv` | Phase 2 mean and SD per augmentation, method and model. |
| `best_pipeline.json` | Best Phase 2 combination by mean AUROC. |

## tables/phase3_correlation

| File | Purpose |
|---|---|
| `correlation_results.csv` | All Spearman correlations (Tier 1 and Tier 2). |
| `correlation_tier1_vs_tier3.csv` | Spearman correlations, Tier 1 metrics against mean AUROC. |
| `correlation_tier2_vs_tier3.csv` | Spearman correlations, Tier 2 metrics against mean AUROC. |

## tables/phase4_explainability

| File | Purpose |
|---|---|
| `consistency_scores.csv` | IoU and Pearson per model, image index (0 to 3) and method pair. |
| `consistency_summary.csv` | Mean IoU and Pearson per model and method pair. |

## tables/revision

Column descriptions in `docs/TABLES.md`.

| File | Purpose |
|---|---|
| `convergence/convergence_summary_phase1.csv` | Phase 1 convergence: best epoch, epochs run and run time per method and model. |
| `convergence/convergence_summary_phase2.csv` | Phase 2 convergence: best epoch, epochs run and run time per method, augmentation and model. |
| `thresholds/thresholds_summary.csv` | Validation selected thresholds, mean and SD over folds, every run, image and patient level. |
| `thresholds/thresholds_per_fold.csv` | The same per fold, with test confusion counts. |
| `thresholds/thresholds_key_pipelines.csv` | Thresholds of the key pipelines and RETFound. |
| `decision_curves/decision_curves.csv` | Net benefit, treat all and treat none at thresholds 0.01 to 0.99. |
| `decision_curves/decision_curves_summary.csv` | Decision curve summary per pipeline and level. |
| `retfound/retfound_auroc_per_fold.csv` | RETFound test metrics per method and fold, image and patient level. |
| `retfound/retfound_auroc_summary.csv` | RETFound AUROC and AUPRC, mean and SD per method. |
| `t10_sensitivity/t10_summary.csv` | T10 AUROC per setting and model. |
| `t10_sensitivity/t10_paired.csv` | T10 paired differences against the published setting, bootstrap 95% CI. |
| `augmentation_paired/augmentation_paired_cells.csv` | Each augmentation against no augmentation, 90 cells. |
| `augmentation_paired/augmentation_paired_pooled_by_aug.csv` | The same pooled per augmentation. |
| `variance/variance_anova.csv` | ANOVA terms and variance shares (eta squared). |
| `saliency_phase4/summary.csv` | Saliency IoU between methods, seeds, images and random masks, both rules, with CIs. |
| `saliency_phase4/pairs_55_means.csv` | Mean IoU and Pearson r per model and method pair (20 images). |
| `saliency_phase4/fig4_bar_data.csv` | Fig. 4 bar data: mean IoU and Pearson r with CIs per model and pair group. |

## figures/paper_figures

| File | Purpose |
|---|---|
| `Figure2_final.png` | Paper figure 2: Tier 2 discriminability and mean AUROC per method (plot only). |
| `Figure3_combined.png` | Paper figure 3: AUROC per method and model, operating points, Friedman tests (plot only). |
| `Figure6_saliency.png` | Paper figure 6: saliency consistency IoU and Pearson (plot only). |

## figures/training_curves

| File | Purpose |
|---|---|
| `all_dl_curves.csv` | Epoch curves of all Phase 1 DL runs with a valid log (160 of 165 runs). |
| `all_dl_fold_summary.csv` | Per run summary, cross-check against the results table, curve status. |
| `extract_all_curves.py` | Extracts epoch curves of all 165 Phase 1 DL runs from the training log (log not released). |
| `extract_curves.py` | Extracts ResNet50 Raw and Frangi epoch curves from the training log (log not released). |
| `fold_summary.csv` | Per fold stop epoch and best epoch for that figure, checked against the results table. |
| `plot_all_curves.py` | Plots one curve figure per model and method. |
| `plot_curves.py` | Plots the ResNet50 Raw and Frangi training curve figure. |
| `resnet50_raw_frangi_curves.csv` | Epoch curves, ResNet50, Raw and Frangi, 5 folds. |
| `resnet50_raw_frangi_curves.pdf` | Same figure as PDF. |
| `resnet50_raw_frangi_curves.png` | Training curve figure, ResNet50, Raw and Frangi (300 dpi). |

## figures/training_curves/all_runs

| File | Purpose |
|---|---|
| `efficientnet_b3__agcwd.png` | Epoch curves, efficientnet_b3, agcwd (plot only, 150 dpi). |
| `efficientnet_b3__ben_graham.png` | Epoch curves, efficientnet_b3, ben_graham (plot only, 150 dpi). |
| `efficientnet_b3__circular_crop.png` | Epoch curves, efficientnet_b3, circular_crop (plot only, 150 dpi). |
| `efficientnet_b3__clahe.png` | Epoch curves, efficientnet_b3, clahe (plot only, 150 dpi). |
| `efficientnet_b3__frangi.png` | Epoch curves, efficientnet_b3, frangi (plot only, 150 dpi). |
| `efficientnet_b3__green_channel.png` | Epoch curves, efficientnet_b3, green_channel (plot only, 150 dpi). |
| `efficientnet_b3__hist_eq.png` | Epoch curves, efficientnet_b3, hist_eq (plot only, 150 dpi). |
| `efficientnet_b3__homomorphic.png` | Epoch curves, efficientnet_b3, homomorphic (plot only, 150 dpi). |
| `efficientnet_b3__lab_norm.png` | Epoch curves, efficientnet_b3, lab_norm (plot only, 150 dpi). |
| `efficientnet_b3__raw.png` | Epoch curves, efficientnet_b3, raw (plot only, 150 dpi). |
| `efficientnet_b3__unsharp_mask.png` | Epoch curves, efficientnet_b3, unsharp_mask (plot only, 150 dpi). |
| `resnet50__agcwd.png` | Epoch curves, resnet50, agcwd (plot only, 150 dpi). |
| `resnet50__ben_graham.png` | Epoch curves, resnet50, ben_graham (plot only, 150 dpi). |
| `resnet50__circular_crop.png` | Epoch curves, resnet50, circular_crop (plot only, 150 dpi). |
| `resnet50__clahe.png` | Epoch curves, resnet50, clahe (plot only, 150 dpi). |
| `resnet50__frangi.png` | Epoch curves, resnet50, frangi (plot only, 150 dpi). |
| `resnet50__green_channel.png` | Epoch curves, resnet50, green_channel (plot only, 150 dpi). |
| `resnet50__hist_eq.png` | Epoch curves, resnet50, hist_eq (plot only, 150 dpi). |
| `resnet50__homomorphic.png` | Epoch curves, resnet50, homomorphic (plot only, 150 dpi). |
| `resnet50__lab_norm.png` | Epoch curves, resnet50, lab_norm (plot only, 150 dpi). |
| `resnet50__raw.png` | Epoch curves, resnet50, raw (plot only, 150 dpi). |
| `resnet50__unsharp_mask.png` | Epoch curves, resnet50, unsharp_mask (plot only, 150 dpi). |
| `vit_b16__agcwd.png` | Epoch curves, vit_b16, agcwd (plot only, 150 dpi). |
| `vit_b16__ben_graham.png` | Epoch curves, vit_b16, ben_graham (plot only, 150 dpi). |
| `vit_b16__circular_crop.png` | Epoch curves, vit_b16, circular_crop (plot only, 150 dpi). |
| `vit_b16__clahe.png` | Epoch curves, vit_b16, clahe (plot only, 150 dpi). |
| `vit_b16__frangi.png` | Epoch curves, vit_b16, frangi (plot only, 150 dpi). |
| `vit_b16__green_channel.png` | Epoch curves, vit_b16, green_channel (plot only, 150 dpi). |
| `vit_b16__hist_eq.png` | Epoch curves, vit_b16, hist_eq (plot only, 150 dpi). |
| `vit_b16__homomorphic.png` | Epoch curves, vit_b16, homomorphic (plot only, 150 dpi). |
| `vit_b16__lab_norm.png` | Epoch curves, vit_b16, lab_norm (plot only, 150 dpi). |
| `vit_b16__raw.png` | Epoch curves, vit_b16, raw (plot only, 150 dpi). |
| `vit_b16__unsharp_mask.png` | Epoch curves, vit_b16, unsharp_mask (plot only, 150 dpi). |
