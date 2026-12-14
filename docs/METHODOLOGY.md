# Methodology

This document describes what the code in this repository does. Every value below was checked against `src/` and `scripts/`. File and function names are given so that each statement can be traced to the code.

## 1. Data

- Two classes: CAD and Normal. Label codes are `CAD = 0` and `Normal = 1` (`src/config.py`, `CLASSES`). CAD is the positive class for all metrics.
- Expected cohort for the published results: 1,168 patients (236 CAD, 932 Normal) and 8,020 images.
- Image types are read from the first two letters of the file name: `DC`, `SC`, `OD` (right eye) and `OS` (left eye). Any other file name is labelled `unknown` and is kept (`src/data_loader.py`, `_parse_filename`).
- The dataset table comes from one of two sources (`src/data_loader.py`):
  - `scan_dataset()` walks `DATA_ROOT/CAD/<patient_id>/` and `DATA_ROOT/Normal/<patient_id>/`.
  - `load_metadata()` reads a CSV file named by the `METADATA_CSV` environment variable. See `docs/metadata_schema.md`.
  Both return the same columns in the same row order.

## 2. Patient level cross validation

Implemented in `get_patient_splits()` (`src/data_loader.py`).

- Outer split: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`. Patients are the unit; the label is the stratification variable. Every image of a patient falls in the same fold.
- Inner validation split: 15% of the training patients of each fold, drawn with `train_test_split(test_size=0.15, stratify=label, random_state=42 + fold_index)`. The validation patients are used only for early stopping.
- Approximate fold sizes for the published cohort: 793 training, 141 validation and 234 test patients.
- All machine learning and deep learning scripts call the same function with the same seed, so all models share the same folds.
- The splits are computed from the data each time. No split lists are stored.

## 3. Preprocessing (`src/preprocessing.py`)

Every method takes a BGR image and returns a BGR image of 512 × 512 pixels (`IMAGE_SIZE`). Each method first resizes the input to 512 × 512.

| Method | Operation in code | Parameters (`PREPROCESS_PARAMS`) |
|---|---|---|
| raw | Resize only | none |
| clahe | CLAHE on the L channel of LAB | clip limit 2.0, tile grid 8 × 8 |
| ben_graham | `addWeighted(img, 1, GaussianBlur(img, sigma), -1, scale)`, then clip to [0, 255] | sigma 10, scale 128 |
| hist_eq | `equalizeHist` on the Y channel of YCrCb | none |
| green_channel | Green channel copied to all three channels | none |
| agcwd | Adaptive gamma correction with weighting distribution on the grey image (weighted PDF with exponent 0.5, gamma = 1 − weighted CDF), copied to three channels | none |
| homomorphic | Log of the grey image, FFT, Gaussian high emphasis filter, inverse FFT, exp, min-max to [0, 255], copied to three channels | gamma_h 2.0, gamma_l 0.5, cutoff 30 |
| lab_norm | Each LAB channel of the image is standardised and rescaled to a target mean and standard deviation | target statistics from `preprocessed/lab_norm_stats.npz` |
| unsharp_mask | `addWeighted(img, 1 + amount, GaussianBlur(img, sigma), -amount, 0)` on the colour image | sigma 3.0, amount 1.5 |
| frangi | `skimage.filters.frangi` on the grey image (scaled to [0, 1]) with sigmas 1, 3, 5, 7, 9, min-max to [0, 255], copied to three channels | scale range (1, 10), step 2, beta 0.5, gamma 15 |
| circular_crop | Threshold the grey image at 15, morphological closing with a 20 × 20 kernel, keep the largest contour, mask, crop to its bounding box, resize to 512 × 512 | none |

LAB normalisation target statistics. `scripts/phase1_preprocessing/01_apply_preprocessing.py` computes one set of LAB channel means and standard deviations over the whole dataset (function documented as "full dataset") and saves it to `preprocessed/lab_norm_stats.npz`. The code in this repository has no per fold computation of these statistics.

Preprocessed images are written once to `OUTPUT_ROOT/preprocessed/<method>/<class>/<patient_id>/`. Images are resized to 224 × 224 (`MODEL_INPUT_SIZE`) only when they are read for feature extraction or model input.

## 4. Tier 1: image quality metrics (`src/utils/metrics.py`)

Computed per image, comparing the preprocessed image with the raw image at the same size.

| Metric | Implementation |
|---|---|
| BRISQUE | `brisque` package, on the RGB image (lower is better) |
| Entropy | `skimage.measure.shannon_entropy` on the grey image |
| Edge density | Fraction of `cv2.Canny(image, 50, 150)` edge pixels |
| Michelson contrast | (max − min) / (max + min) of the grey image |
| SSIM versus raw | `skimage.metrics.structural_similarity`, data range = max − min of the raw grey image |
| PSNR versus raw | `skimage.metrics.peak_signal_noise_ratio`, data range 255 |
| Vessel to background ratio | `compute_vessel_bg_ratio`, green channel based |

Values are averaged per method in `tier1_summary.csv`.

## 5. Tier 2: handcrafted features and discriminability

Features (`src/feature_extraction.py`) are computed on the image resized to 224 × 224 and concatenated into one vector of 6,350 values.

| Descriptor | Settings | Length |
|---|---|---|
| HOG on the grey image | 9 orientations, 16 × 16 pixels per cell, 2 × 2 cells per block | 6,084 |
| Uniform LBP histogram on the grey image | 24 points, radius 3 | 26 |
| GLCM properties | distances 1 and 3, angles 0, 45, 90 and 135 degrees, 6 properties | 48 |
| Colour histogram | 64 bins per channel, RGB, density normalised | 192 |

Discriminability (`compute_feature_discriminability`): Fisher discriminant ratio over all dimensions, silhouette score and Davies Bouldin index. The last two use a random subsample of 5,000 images when more are available.

## 6. Tier 3: classifiers

### 6.1 Machine learning (`src/models/ml_models.py`)

Each model is a scikit-learn `Pipeline` of `StandardScaler` and the classifier. The settings are fixed. There is no hyperparameter search in this code. The same settings are used for all 11 preprocessing methods.

| Model | Settings |
|---|---|
| SVM | RBF kernel, C 1.0, gamma "scale", `probability=True`, `class_weight="balanced"`, random state 42 |
| Random forest | 300 trees, no depth limit, `min_samples_leaf=2`, `class_weight="balanced"`, random state 42 |
| XGBoost | 300 trees, max depth 6, learning rate 0.05, subsample 0.8, column subsample 0.8, `scale_pos_weight` = Normal count / CAD count in the training fold, random state 42 |

No oversampling (for example SMOTE) is used. The test fold score is `predict_proba[:, 0]`, the probability of CAD.

### 6.2 Deep learning (`src/models/dl_models.py`, `src/models/trainer.py`)

| Model | timm name |
|---|---|
| ResNet50 | `resnet50` (pretrained weights `resnet50.a1_in1k`) |
| EfficientNet-B3 | `efficientnet_b3` (pretrained weights `efficientnet_b3.ra2_in1k`) |
| ViT-B16 | `vit_base_patch16_224` (pretrained weights `vit_base_patch16_224.augreg2_in21k_ft_in1k`) |

All models are created with `timm.create_model(name, pretrained=True, num_classes=2)`. The pretrained weight tags above are the timm defaults that were downloaded in the published run (timm 1.0.26). Inputs are RGB, 224 × 224, normalised with ImageNet mean (0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225).

Training settings (`DL_TRAINING` in `src/config.py`, `DLTrainer`):

| Setting | Value |
|---|---|
| Optimiser | AdamW, learning rate 1e-4, weight decay 1e-4 |
| Schedule | `CosineAnnealingLR`, T_max 50, stepped once per epoch |
| Batch size | 32 |
| Loss | Cross entropy with class weights computed on the training fold |
| Mixed precision | Automatic mixed precision for training; inference in fp32 |
| Gradient clipping | Norm 1.0 |
| Maximum epochs | 50 |
| Early stopping | Monitors validation AUROC on the inner validation patients. Any increase counts as an improvement. Training stops after 7 epochs without improvement. The weights of the epoch with the highest validation AUROC are restored and used on the test fold. |
| Seeds | 42 at script start, then 42 + fold index before each fold; `cudnn.deterministic = True`, `cudnn.benchmark = False` |

Phase 1 training uses no data augmentation.

### 6.3 Metrics (`compute_classification_metrics`)

AUROC, AUPRC (average precision), sensitivity, specificity, F1 and balanced accuracy on the test fold, with CAD as the positive class. Threshold dependent metrics use a fixed threshold of 0.5 on the CAD probability. Results are reported as the mean and standard deviation over the five folds.

## 7. Phase 2: augmentation (`src/augmentations.py`, `scripts/phase2_augmentation/`)

- Each strategy is applied alone, to training images only. Validation and test images are not augmented. Training settings, splits and seeds are the same as in Phase 1. The Phase 1 result for the same method and model is therefore the matching no augmentation reference.
- The preprocessing method is given with `--method`. Without it, the script uses the method with the highest mean deep learning AUROC in Phase 1. The released results cover raw, clahe and ben_graham with all three deep learning models.

| Strategy | Code |
|---|---|
| flip | `HorizontalFlip(p=0.5)`, `VerticalFlip(p=0.5)` |
| rotation | `Rotate(limit=30, p=0.8)` |
| resized_crop | `RandomResizedCrop(size=(224, 224), scale=(0.8, 1.0), p=0.8)` |
| elastic | `ElasticTransform(alpha=120, sigma=6, p=0.5)` |
| color_jitter | `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.8)` |
| gaussian_noise | `GaussNoise(var_limit=(10, 50), p=0.5)`; see the note below |
| brightness_contrast | `RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.8)` |
| cutout | `CoarseDropout(max_holes=8, max_height=32, max_width=32, min_holes=1, fill_value=0, p=0.5)`; see the note below |
| mixup | Batch level in `DLTrainer`, lambda from Beta(0.4, 0.4) |
| cutmix | Batch level in `DLTrainer`, lambda from Beta(1.0, 1.0), corrected to the actual pasted area |

Note on albumentations 2.x. With albumentations 2.0.8 (the version in `requirements.txt`) the arguments `var_limit` of `GaussNoise` and `max_holes`, `max_height`, `max_width`, `min_holes` and `fill_value` of `CoarseDropout` are not accepted. The library prints a warning and uses its defaults: `GaussNoise` std_range (0.2, 0.44); `CoarseDropout` 1 to 2 holes, each 10% to 20% of the image height and width, fill 0.

Phase 2 statistics: Friedman test across augmentations per model, then pairwise Wilcoxon signed rank tests with Bonferroni correction (`scripts/phase2_augmentation/02_compare_augmentations.py`).

## 8. Phase 1 statistics (`src/utils/stats.py`, script 07)

- Friedman test (`scipy.stats.friedmanchisquare`) per model and metric. Rows are folds; columns are preprocessing methods.
- Nemenyi style post hoc test when the Friedman p value is below 0.05. Average ranks are compared with SE = sqrt(k(k + 1) / (6n)) and a two sided normal p value.

## 9. Phase 3: correlation (`scripts/phase3_correlation/01_correlation_analysis.py`)

For each preprocessing method, the Tier 1 metrics are averaged over all images, and the AUROC is averaged over all models and folds in `tier3_combined.csv`. Spearman correlation (`scipy.stats.spearmanr`) is computed across the 11 methods for each Tier 1 metric and each Tier 2 metric. The script reports uncorrected p values.

## 10. Phase 4: saliency (`scripts/phase4_explainability/`)

- Models: the fold 0 checkpoint of each method and model (`--fold`, default 0).
- Images: the first 2 CAD and the first 2 Normal test images of that fold (`N_SAMPLES = 4`).
- Grad-CAM for ResNet50 (`layer4[-1]`) and EfficientNet-B3 (`conv_head`), implemented with forward and backward hooks, for the CAD class.
- ViT-B16: attention of the CLS token to the patch tokens in the last block, averaged over heads, giving a 14 × 14 map, min-max normalised. Fused attention is switched off during the forward pass so that the attention weights can be read.
- Consistency (`03_consistency_scores.py`): for every pair of the 11 methods, maps of the same image are resized to a common size and compared with IoU and Pearson correlation. For IoU, each map is binarised at a fixed value of 0.80 (`BINARIZE_THRESHOLD`), that is, pixels with at least 80% of the normalised maximum. IoU is 0 when both masks are empty.

## 11. Output files

Each script writes to `OUTPUT_ROOT/scripts/<phase>/results/` and logs to `results/logs/`. The aggregated tables from the published run are in `tables/` of this repository.
