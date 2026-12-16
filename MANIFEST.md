# Manifest

Every file in this repository (118 files) and its purpose.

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
| `app.py` | Streamlit reviewer demo with three pages: preprocessing viewer, image quality, convergence. |
| `demo_core.py` | Shared code of the demo. Calls `src/preprocessing.py` and `src/utils/metrics.py`; reimplements nothing. |
| `make_static_grid.py` | Writes `static_grid.png` with the same code as the app. |
| `static_grid.png` | Static grid of all 11 methods on the demo image, for when the online app is asleep. |
| `demo_image.jpg` | Public fundus image (Mikael Häggström, Wikimedia Commons, CC0 1.0). Not from the study cohort. |
| `IMAGE_CREDIT.md` | Source, author and licence of the demo image. |
| `tables/convergence_summary_phase1.csv` | Phase 1 convergence: best epoch, epochs run and run time per method and model. |
| `tables/convergence_summary_phase2.csv` | Phase 2 convergence: best epoch, epochs run and run time per method, augmentation and model. |
| `requirements.txt` | Pinned packages for the demo only (CPU torch, headless OpenCV, BRISQUE). |
| `packages.txt` | System package for Streamlit Community Cloud (C compiler for `libsvm-official`). |
| `README.md` | What the demo shows, how to run it, and the image credit. |

## src

| File | Purpose |
|---|---|
| `__init__.py` | Package marker. |
| `augmentations.py` | Albumentations recipes for the Phase 2 strategies. |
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
| `trainer.py` | DLTrainer: AMP, cosine schedule, early stopping on validation AUROC, mixup and CutMix, inference. |

## src/utils

| File | Purpose |
|---|---|
| `__init__.py` | Package marker. |
| `metrics.py` | Classification metrics, Tier 1 image quality metrics, Tier 2 discriminability. |
| `stats.py` | Friedman, Nemenyi style post hoc, Wilcoxon, Bonferroni and Spearman helpers. |
| `visualization.py` | Plotting helpers used by the scripts. |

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
| `03_consistency_scores.py` | Pairwise IoU and Pearson consistency of saliency maps across methods. |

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
