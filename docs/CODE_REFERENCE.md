# Code reference

The library code is in `src/`. The scripts in `scripts/` import it, and nothing in `src/` imports from `scripts/`. Settings live in `src/config.py`. Parameter values and the reasons behind them are in [`METHODOLOGY.md`](METHODOLOGY.md).

Images are BGR `numpy` arrays (OpenCV convention) everywhere except inside `CADDataset`, which converts them to RGB tensors for the models.

## `src/config.py`

| Name | Content |
|---|---|
| `REPO_ROOT` | the repository folder |
| `DATA_ROOT`, `OUTPUT_ROOT`, `METADATA_CSV` | read from the environment variables of the same name. Defaults: `REPO_ROOT/Data`, `REPO_ROOT`, none. |
| `PREPROCESSED_ROOT`, `LOGS_ROOT`, `SCRIPTS_ROOT`, `PHASE1_RESULTS` to `PHASE4_RESULTS` | paths derived from the above |
| `CLASSES` | `{"CAD": 0, "Normal": 1}` |
| `IMAGE_SIZE`, `MODEL_INPUT_SIZE` | `(512, 512)` for stored images, `(224, 224)` for model input |
| `NUM_FOLDS`, `VAL_SPLIT`, `RANDOM_SEED` | `5`, `0.15`, `42` |
| `PREPROCESSING_METHODS`, `PREPROCESS_PARAMS` | the 11 method keys and their parameters |
| `AUGMENTATION_METHODS` | the 10 augmentation keys |
| `ML_MODELS`, `DL_MODELS` | `svm`, `random_forest`, `xgboost`; `resnet50`, `efficientnet_b3`, `vit_b16` |
| `DL_TRAINING` | batch size 32, up to 50 epochs, patience 7, learning rate 1e-4, weight decay 1e-4, cosine schedule, mixed precision |
| `FEATURE_CONFIG` | HOG, LBP, GLCM and colour histogram settings |
| `DEVICE` | `"cuda"` if a GPU is available, else `"cpu"` (this is why `torch` is imported here) |

## `src/data_loader.py`

| Function or class | Purpose |
|---|---|
| `scan_dataset(data_root=DATA_ROOT) -> DataFrame` | One row per image from the folder layout: `patient_id`, `label`, `class_name`, `image_path`, `filename`, `image_type`, `eye`. If `METADATA_CSV` is set it calls `load_metadata()` instead. Patients are ordered CAD first, then Normal, each sorted. |
| `load_metadata(csv_path) -> DataFrame` | The same table built from a metadata CSV (see [`metadata_schema.md`](metadata_schema.md)). |
| `get_patient_splits(df, n_folds=5, seed=42, val_split=0.15) -> list[dict]` | Patient level folds. Each dict has `fold`, `train_patients`, `val_patients`, `test_patients`. |
| `CADDataset(df, preprocess_method="raw", transform=None, input_size=(224, 224), preprocessed_root=PREPROCESSED_ROOT)` | PyTorch dataset. Reads the preprocessed image, converts it to RGB, resizes it to the model input size, applies the optional albumentations transform and normalises with ImageNet statistics. Returns `(tensor, label, patient_id, image_path)`. An image that cannot be read is replaced by a black image and an error is logged. |
| `CADFeatureDataset(features_path, patient_ids=None)` | Loads a `<method>_features.npz` file, optionally only some patients. `get()` returns `X`, `y`, `patient_ids`. |

## `src/preprocessing.py`

Every method takes a BGR image of any size and returns a BGR image of `IMAGE_SIZE`.

| Function | Method key |
|---|---|
| `apply_raw(image)` | `raw` |
| `apply_clahe(image, clip_limit, tile_grid_size)` | `clahe` |
| `apply_histogram_equalization(image)` | `hist_eq` |
| `apply_unsharp_mask(image, sigma, amount)` | `unsharp_mask` |
| `apply_agcwd(image)` | `agcwd` |
| `apply_green_channel(image)` | `green_channel` |
| `apply_lab_normalization(image, target_mean, target_std)` | `lab_norm` |
| `apply_ben_graham(image, sigma, scale)` | `ben_graham` |
| `apply_circular_crop(image)` | `circular_crop` |
| `apply_frangi(image, scale_range, scale_step, beta1, beta2)` | `frangi` |
| `apply_homomorphic_filter(image, gamma_h, gamma_l, cutoff)` | `homomorphic` |
| `get_preprocessing_fn(method)` | returns a one argument function with the parameters from `PREPROCESS_PARAMS` bound. For `lab_norm` it returns a placeholder; use `get_lab_norm_fn`. |
| `get_lab_norm_fn(target_mean, target_std)` | returns the LAB normalisation function with the target statistics bound |

## `src/augmentations.py`

| Function | Purpose |
|---|---|
| `get_augmentation(name) -> A.Compose or None` | The albumentations pipeline of an augmentation. `None` for `mixup` and `cutmix`, which work on batches. |
| `get_augmentation_kwargs(name) -> dict` | `{"use_mixup": ..., "use_cutmix": ...}` to pass to `DLTrainer.fit()` |

## `src/feature_extraction.py`

| Function | Purpose |
|---|---|
| `extract_hog_features`, `extract_lbp_features`, `extract_glcm_features`, `extract_color_histogram` | one feature group each, from a BGR image and its part of `FEATURE_CONFIG` |
| `extract_all_features(image, config=FEATURE_CONFIG)` | all four groups joined into one vector |
| `get_feature_dim(config=FEATURE_CONFIG)` | the length of that vector |
| `extract_dl_features(model, dataloader, layer_name, device)` | activations of a named layer of a trained network, pooled to a vector. Not used by the published scripts. |

## `src/models/`

| Function or class | Purpose |
|---|---|
| `ml_models.build_svm()`, `build_random_forest()`, `build_xgboost(scale_pos_weight=1.0)` | scikit-learn pipelines with fixed settings |
| `ml_models.get_ml_model(name, y_train=None)` | builds a classical model by name. For XGBoost it sets `scale_pos_weight` from `y_train`. |
| `dl_models.build_model(name, num_classes=2, pretrained=True)` | a `timm` model with a new two class head |
| `trainer.DLTrainer(model, device, class_weights=None, lr=1e-4, weight_decay=1e-4, epochs=50, patience=7, grad_clip=1.0, mixed_precision=True)` | training loop with AdamW, a cosine learning rate schedule, mixed precision and early stopping on validation AUROC |
| `DLTrainer.fit(train_loader, val_loader, checkpoint_path=None, use_mixup=False, use_cutmix=False) -> dict` | trains, restores the weights of the best validation AUROC, and returns `best_val_auroc` and `best_epoch` |
| `DLTrainer.predict(loader) -> (y_true, p_cad)` | the true labels and the predicted probability of CAD (class 0), computed in fp32 |
| `DLTrainer.save(path)`, `DLTrainer.load(path)` | save or load a checkpoint |

## `src/utils/`

| Function | Purpose |
|---|---|
| `metrics.compute_classification_metrics(y_true, y_proba, threshold=0.5)` | AUROC, AUPRC, sensitivity, specificity, F1 and balanced accuracy |
| `metrics.compute_image_quality_metrics(original, processed)` | BRISQUE, entropy, edge density, Michelson contrast, SSIM and PSNR against the original (Tier 1) |
| `metrics.compute_vessel_bg_ratio(image)` | ratio of the mean of the brightest 20% of green channel pixels to the mean of the rest |
| `metrics.compute_feature_discriminability(features, labels)` | Fisher discriminant ratio, silhouette score and Davies Bouldin index (Tier 2) |
| `stats.friedman_test(results_matrix)` | Friedman test, rows are folds and columns are methods |
| `stats.nemenyi_posthoc(results_matrix, alpha=0.05)` | pairwise p values from mean rank differences (normal approximation) |
| `stats.wilcoxon_pairwise(scores_a, scores_b)` | two sided Wilcoxon signed rank test |
| `stats.bonferroni_correction(p_values, alpha=0.05)` | significance after Bonferroni correction |
| `stats.spearman_correlation(x, y)` | Spearman rho and p value |
| `visualization.*` | plotting helpers used by the scripts (galleries, box plots, t-SNE, UMAP, heat maps, critical difference diagram, scatter plots, saliency panels, augmentation comparison) |

## Adding a preprocessing method

1. Write `apply_<name>(image, ...)` in `src/preprocessing.py`. It must take a BGR image and return a BGR image of `IMAGE_SIZE`.
2. Add a branch to `get_preprocessing_fn()`.
3. Add the key to `PREPROCESSING_METHODS` and its parameters to `PREPROCESS_PARAMS` in `src/config.py`.
4. Run the pipeline with `--methods <name>` where the scripts accept it.
