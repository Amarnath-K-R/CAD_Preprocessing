# Known issues and limitations

These points describe how the released code behaves and how the published run was made. Read them before you reuse the code or compare results.

## 1. LAB normalisation uses statistics from the full dataset

`01_apply_preprocessing.py` computes one LAB mean and SD per channel from all images and saves them to `lab_norm_stats.npz`. Every image is then normalised to these targets, including the images of the test folds. The original Phase 1 run used these global targets.

The revision adds a per fold version: `scripts/revision/lab_norm_perfold/lab_norm_perfold.py` computes the targets from the training patients of each fold only, and `train_dl_perfold.py` and `train_ml_perfold.py` train on these images. The revised paper reports LAB Norm. with the per fold targets.

`get_preprocessing_fn("lab_norm")` is only a placeholder. It returns the resized image unchanged and logs a warning. Always use `get_lab_norm_fn()` for LAB normalisation.

## 2. Two augmentations ran with library defaults

With albumentations 2.0.8 (the version in `requirements.txt`), two transforms of the published code ignored the arguments written in `src/augmentations.py`. The library printed a warning and used its defaults:

| Augmentation | Coded arguments (ignored) | What ran |
|---|---|---|
| `gaussian_noise` (`GaussNoise`) | `var_limit=(10, 50)` | default `std_range=(0.2, 0.44)` |
| `cutout` (`CoarseDropout`) | `max_holes=8`, `max_height=32`, `max_width=32`, `min_holes`, `fill_value` | default: 1 to 2 holes, each 10% to 20% of the image side, filled with 0 |

The published Phase 2 results for these two augmentations therefore reflect the defaults. Since v1.1 every augmentation setting is in `src/augmentation_config.py`, written with the argument names of albumentations 2.x and set to the values that actually ran. For the same seed the output is pixel identical to the published code. The Gaussian noise SD is 0.2 to 0.44 of 255 (51 to 112 grey levels before clipping), which is about 10 to 20 times stronger than the coded `var_limit` intended.

## 3. EfficientNet-B3 in Phase 1: half precision predictions

In the published Phase 1 run, validation and test predictions were computed in half precision (fp16). For EfficientNet-B3 these predictions were sometimes NaN:

- 160 epochs in 33 runs logged a validation AUROC of 0.0 because it could not be computed. These epochs still counted toward the early stopping patience of 7.
- 26 runs had a NaN test AUROC. 21 were scored again from the saved weights. 5 were trained again, and the epoch logs of these 5 runs are missing.

`DLTrainer.predict()` in this repository computes predictions in full precision (fp32). The fix was added after the published Phase 1 run. `figures/training_curves/all_dl_fold_summary.csv` marks every affected run.

## 4. Metrics are per image

The Phase 1 and Phase 2 scripts compute classification metrics per image on the test fold. The revision scripts (`scripts/revision/`) also report patient level metrics, from the mean predicted CAD probability of each patient's images. Each patient has about 7 images, so the images of a patient are not independent. The folds are still split by patient, so no patient is in both training and test data.

## 5. Fixed decision threshold

In the Phase 1 and Phase 2 scripts, sensitivity, specificity, F1 and balanced accuracy use a fixed threshold of 0.5 on the predicted CAD probability. The revision adds thresholds chosen on the validation patients of each fold (sensitivity 0.70 rule and Youden index) and decision curves: `scripts/revision/thresholds/thresholds.py`, results in `tables/revision/thresholds/` and `tables/revision/decision_curves/`. The models are not calibrated.

## 6. Classical models use fixed settings

SVM, Random Forest and XGBoost use the same fixed hyperparameters for all 11 methods (see `src/models/ml_models.py`). There is no hyperparameter search and no oversampling. Class imbalance is handled with class weights (SVM, Random Forest) and `scale_pos_weight` (XGBoost).

## 7. Saliency uses four images

Phase 4 compares saliency maps on 4 test images of fold 0 (`--n-samples`, default 4): the first 2 CAD and the first 2 Normal images. IoU binarises each min-max scaled map at the fixed value 0.80, which is 80% of the map maximum. Version 1.0 had a code comment that called this "top 20%". That was wrong, and v1.1 corrects the comment; the code is unchanged.

The revision repeats the analysis on 20 fold 0 test images (10 CAD, 10 Normal, stratified by image type) with null baselines: `scripts/revision/saliency/`, results in `tables/revision/saliency_phase4/`.

## 8. Image type codes

`scan_dataset()` reads the first two letters of each file name as the image type (`DC`, `SC`, `OD`, `OS`). It also fills an `eye` column that reads `OD` as the right eye and `OS` as the left eye. No result in the paper uses the `eye` column.

## 9. Scripts that need data which is not released

| Script | Needs |
|---|---|
| Phase 1 `01` to `03`, `05`, `06` | the raw images (`DATA_ROOT` or `METADATA_CSV`) |
| Phase 1 `04` | the feature files from `03` |
| Phase 1 `07` | `tier3_ml_metrics.csv` and `tier3_dl_metrics.csv` in the results folder; optionally the per image `tier1_metrics.csv` |
| Phase 2 `01` | the preprocessed images |
| Phase 2 `02` | `aug_dl_metrics.csv` in the results folder (a copy is in `tables/`) |
| Phase 3 `01` | the per image `tier1_metrics.csv`, which is not released because it lists patient identifiers. The script only uses the per method means, which are in the released `tier1_summary.csv`, but it does not read that file. |
| Phase 4 `01`, `02` | the Phase 1 checkpoints and the preprocessed images |
| `figures/training_curves/extract_*.py` | the raw training log of script 06 |

## 10. Non deterministic GPU training

The training scripts fix all seeds and set `torch.backends.cudnn.deterministic = True`. Some GPU operations are still not deterministic, so a new run gives slightly different deep learning results.

## 11. Docstrings

Some script docstrings mention VGG16 or four deep models. The study used three: ResNet50, EfficientNet-B3 and ViT-B16 (`DL_MODELS` in `src/config.py`). The code, not the docstrings, defines what runs.

## 12. Unreadable images become black images

If `CADDataset` cannot read an image file, it logs an error and uses a black image in its place. Training does not stop. Check the logs for "Failed to load" after every training run.

## 13. Outputs that show patient images

Some outputs show patient images: the patient galleries of Phase 1 script 01 and the overlays of Phase 4 scripts 01 and 02. They are written to `results/`, which `.gitignore` excludes. Do not publish them.
