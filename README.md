# Impact of Preprocessing and Augmentation on AI-Based Coronary Artery Disease Detection from Retinal Fundus Images: A Systematic Benchmark

This repository contains the code for a systematic benchmark of image preprocessing and data augmentation for detecting coronary artery disease (CAD) from retinal fundus photographs. It applies 11 preprocessing methods to the images and measures their effect at three levels: image quality metrics, handcrafted feature discriminability and classification performance of six classifiers. It then tests 10 augmentation strategies, checks whether cheap image quality metrics predict classification performance, and compares saliency maps across preprocessing methods. The repository also holds the aggregated result tables and figures of the published run and of the revision analyses. Patient data are not included.

## Study design

- Cohort: 1,168 patients (236 CAD, 932 controls), 8,020 fundus images, one centre, one handheld camera.
- Preprocessing: 11 methods (raw, CLAHE, Ben Graham, histogram equalisation, green channel, AGCWD, homomorphic filter, LAB normalisation, unsharp mask, Frangi filter, circular crop).
- Augmentation: 10 strategies (flip, rotation, resized crop, elastic, colour jitter, Gaussian noise, brightness and contrast, cutout, mixup, CutMix).
- Classifiers: 6 (SVM, random forest and XGBoost on handcrafted features; ResNet50, EfficientNet-B3 and ViT-B16). The revision adds RETFound (ViT-L/16) as a fundus pretrained comparison.
- Validation: patient level 5 fold `StratifiedGroupKFold`, seed 42, with 15% of training patients held out for early stopping.
- Primary metric: AUROC, with AUPRC, sensitivity, specificity, F1 and balanced accuracy.

Details of every step are in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Preprocessing settings

Every method first resizes the image to 512 x 512 px (`IMAGE_SIZE`). The settings below are the ones in `src/preprocessing.py` and `src/config.py`, which made the saved images of the study. A check of 10 images per method found the current code pixel identical to the saved images for all 11 methods (`RELEASE_CHECK.md`).

| Method | Colour space and channels | Settings | Output |
|---|---|---|---|
| Raw | BGR | resize only | colour |
| CLAHE | L channel of LAB | clip limit 2.0, tiles 8 x 8 | colour |
| Hist. Eq. | Y channel of YCrCb | global histogram equalisation | colour |
| Unsharp mask | BGR, each channel | Gaussian sigma 3.0, amount 1.5: (1 + amount) x image - amount x blur | colour |
| AGCWD | grey | adaptive gamma with weighted distribution, weighting exponent 0.5 | grey x 3 |
| Green channel | G of BGR | green channel copied to 3 channels | grey x 3 |
| LAB Norm. | LAB, all 3 channels | each channel scaled to a target mean and SD. Revised analysis: target = mean of the per image means and SDs of the training patients of each fold (`scripts/revision/lab_norm_perfold/`). Original Phase 1 run: target from all images (`lab_norm_stats.npz`) | colour |
| Ben Graham | BGR, each channel | image - Gaussian blur (sigma 10) + 128, clipped to 0 to 255 | colour |
| Circular crop | grey mask, BGR output | threshold grey > 15, closing 20 x 20, largest contour as mask, crop to its bounding box, resize to 512 x 512 | colour |
| Frangi | grey / 255 | `skimage.filters.frangi`, sigmas 1, 3, 5, 7, 9, beta 0.5, gamma 15, dark ridges; min-max to 0 to 255 | grey x 3 |
| Homomorphic | grey | log, Gaussian high-pass in the Fourier domain: H = (gammaH - gammaL)(1 - exp(-D^2 / (2 x cutoff^2))) + gammaL, cutoff 30, gammaH 2.0, gammaL 0.5; exp, min-max to 0 to 255 | grey x 3 |

The networks always receive 3 channels: CADDataset converts BGR to RGB, resizes to 224 x 224 and applies ImageNet normalisation.

## Augmentation settings

All settings are in one file, [`src/augmentation_config.py`](src/augmentation_config.py). They are the settings that albumentations 2.0.8 actually applied in Phase 2. Two transforms of the published code used argument names that albumentations 2.x ignores (Gaussian noise and Cutout, see [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md)). The config states the values that ran. For the same seed, `src/augmentations.py` gives pixel identical output to the published code (200 seeded draws per strategy, `RELEASE_CHECK.md`).

Transforms run on the 224 x 224 RGB uint8 image before ImageNet normalisation. Mixup and CutMix run on the normalised batch in `src/models/trainer.py`.

| Augmentation | Transform | Settings applied | Probability |
|---|---|---|---|
| Flip | HorizontalFlip, VerticalFlip | horizontal and vertical flip, each independent | 0.5 each |
| Rotation | Rotate | angle uniform in -30 to 30 degrees | 0.8 |
| Resized crop | RandomResizedCrop | area scale 0.8 to 1.0, aspect ratio 0.75 to 1.33, output 224 x 224 | 0.8 |
| Elastic | ElasticTransform | alpha 120, sigma 6 | 0.5 |
| Colour jitter | ColorJitter | brightness 0.2, contrast 0.2, saturation 0.2, hue 0.1 | 0.8 |
| Gaussian noise | GaussNoise | noise SD 0.2 to 0.44 of the maximum value (51 to 112 grey levels before clipping), per channel, mean 0. The coded `var_limit=(10, 50)` was ignored | 0.5 |
| Brightness and contrast | RandomBrightnessContrast | brightness limit 0.2, contrast limit 0.2 | 0.8 |
| Cutout | CoarseDropout | 1 to 2 holes, each side 10% to 20% of the image side (22 to 45 px), fill 0. The coded 8 holes of 32 px were ignored | 0.5 |
| Mixup | batch level | lambda ~ Beta(0.4, 0.4), mixed with a random image of the same batch | every batch |
| CutMix | batch level | lambda ~ Beta(1.0, 1.0), box of side sqrt(1 - lambda) pasted from a random image of the same batch | every batch |

## Folder map

```
src/                      library code (imported by the scripts)
  config.py               paths, hyperparameters and registries
  augmentation_config.py  every augmentation setting (the values that ran)
  data_loader.py          dataset table, patient level splits, PyTorch dataset
  preprocessing.py        the 11 preprocessing methods
  augmentations.py        builds the albumentations strategies from augmentation_config.py
  feature_extraction.py   HOG, LBP, GLCM and colour histogram features
  models/                 ML pipelines, DL model builder, training loop (DLTrainer, mixup, CutMix)
  utils/                  metrics, statistical tests, plotting
scripts/
  phase1_preprocessing/   01 to 07: preprocessing, Tier 1 and Tier 2 metrics, ML and DL training, aggregation
  phase2_augmentation/    01 to 02: augmentation study and comparison
  phase3_correlation/     01: Spearman correlation of image metrics with AUROC
  phase4_explainability/  01 to 03: Grad-CAM, ViT attention, saliency consistency
  revision/               analyses added in the revision (see scripts/revision/README.md)
  demo_public_image.py    runs the 11 methods and 10 augmentations on one public image
tables/                   aggregated result tables (no patient level data)
  revision/               tables of the revision analyses
figures/
  paper_figures/          final figures (plots only)
  training_curves/        per epoch training curves extracted from the training log
docs/                     documentation (start with docs/README.md)
app/                      Streamlit demo on a public image
```

`MANIFEST.md` lists every file.

## Documentation

| Document | Content |
|---|---|
| [`docs/REPRODUCING.md`](docs/REPRODUCING.md) | step by step guide to run the full pipeline |
| [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) | what each step does, with the parameter values in the code |
| [`docs/CODE_REFERENCE.md`](docs/CODE_REFERENCE.md) | functions and settings in `src/` |
| [`docs/TABLES.md`](docs/TABLES.md) | every released table and figure, column by column |
| [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md) | limitations of the code and of the published run |
| [`docs/metadata_schema.md`](docs/metadata_schema.md) | metadata file format for your own images |
| [`scripts/revision/README.md`](scripts/revision/README.md) | the revision analyses: what each script does and how to run it |

## Setup

Python 3.10 and a CUDA capable GPU for the deep learning scripts. The published run used PyTorch 2.5.1 with CUDA 12.4.

```bash
python -m venv venv
venv/Scripts/activate            # Windows; on Linux or macOS: source venv/bin/activate
pip install -r requirements.txt
```

## Run on a public image

No cohort data is needed for this. It runs on the CPU.

```bash
python scripts/demo_public_image.py --image app/demo_image.jpg
```

It writes the 11 preprocessed images, one image per augmentation and two grids to `results/demo/` (ignored by git). Use `--seed` to draw other augmentations and `--image` for any fundus photograph of your own. The interactive app (below) shows the same on the demo image.

## Data layout

The code expects the raw images in one of two forms.

Folder layout (default). Set `DATA_ROOT` to this folder:

```
DATA_ROOT/
  CAD/<patient_id>/<image files>
  Normal/<patient_id>/<image files>
```

Image file names should start with the image type (`DC`, `SC`, `OD` or `OS`). Other names are kept and labelled `unknown`.

Metadata file (alternative). Set `METADATA_CSV` to a CSV with the columns `patient_id`, `image_path`, `label` and `modality`. See [`docs/metadata_schema.md`](docs/metadata_schema.md).

Outputs (preprocessed images, features, checkpoints, logs and results) go to `OUTPUT_ROOT`, which defaults to the repository folder.

```bash
# Linux or macOS
export DATA_ROOT=/path/to/Data
export OUTPUT_ROOT=/path/to/outputs
# Windows PowerShell
$env:DATA_ROOT = "path\to\Data"
$env:OUTPUT_ROOT = "path\to\outputs"
```

## How to run

Run every script from the repository root, in this order. Most scripts accept `--dry-run` for a quick test on a few images. The GPU training scripts accept `--resume` to skip runs that are already in the results file.

```bash
# Phase 1: preprocessing benchmark
python scripts/phase1_preprocessing/01_apply_preprocessing.py
python scripts/phase1_preprocessing/02_tier1_image_metrics.py
python scripts/phase1_preprocessing/03_extract_handcrafted_features.py
python scripts/phase1_preprocessing/04_tier2_feature_discriminability.py
python scripts/phase1_preprocessing/05_train_ml_models.py
python scripts/phase1_preprocessing/06_train_dl_models.py            # add --resume after an interruption
python scripts/phase1_preprocessing/07_tier3_aggregate_results.py

# Phase 2: augmentation (one run per preprocessing method)
python scripts/phase2_augmentation/01_augmentation_study.py --method raw
python scripts/phase2_augmentation/01_augmentation_study.py --method clahe
python scripts/phase2_augmentation/01_augmentation_study.py --method ben_graham
python scripts/phase2_augmentation/02_compare_augmentations.py

# Phase 3: correlation of image metrics with AUROC
python scripts/phase3_correlation/01_correlation_analysis.py

# Phase 4: saliency
python scripts/phase4_explainability/01_gradcam.py
python scripts/phase4_explainability/02_attention_maps.py
python scripts/phase4_explainability/03_consistency_scores.py
```

Phases 2 to 4 need the outputs of Phase 1. Phase 4 needs the Phase 1 checkpoints. The revision analyses (per fold LAB Norm., RETFound, thresholds and decision curves, T10 parameter sensitivity, saliency on 20 images with null baselines, paired augmentation tests, variance decomposition) are described in [`scripts/revision/README.md`](scripts/revision/README.md).

## Compute

All training and scoring together took about 91 GPU hours on one NVIDIA RTX 4000 Ada (20 GB): about 62 hours for the original study (Phase 1 and Phase 2) and about 29 hours for the revision analyses (RETFound, per fold LAB Norm., seed runs, T10, re-scoring for thresholds).

## Interactive demo

A small web app for reviewers runs the code in `src/` on one public fundus image. It has four pages:

- Preprocessing viewer: each of the 11 methods next to the original, with its settings, and a grid of all 11.
- Augmentation: a grid of the 10 augmentations on the demo image, with the settings above and a seed control.
- Image quality: BRISQUE, PSNR, SSIM and entropy of each method on the demo image.
- Results: the aggregated tables of convergence, validation selected thresholds and decision curves.

No data from the study cohort is shown. The app runs on the CPU and loads no model weights.

A static grid of all 11 methods is in `app/static_grid.png`, for when the online app is asleep.

Live app: https://aimscadpreprocessing.streamlit.app/

To run it locally, see `app/README.md`.

## Data availability

The fundus images and patient data were collected at one hospital under approval of the institutional ethics committee. They are not released. De-identified data may be requested from the corresponding author, subject to ethics review.

For the same reason this repository does not contain:

- raw or preprocessed images, or any figure that shows a patient image;
- patient identifiers, image file names, split lists, or any per patient or per image table or prediction file (`tier1_metrics.csv` is not released because it lists patient identifiers and image paths);
- extracted feature files (`.npz`), model checkpoints (`.pth`) and raw training logs.

Splits are recomputed by `get_patient_splits()`. The saliency tables name images by number (0 to 19) only.

## Citation

```
[CITATION TO BE ADDED ON PUBLICATION]
```

## Licence

The code in this repository is released under the MIT licence. See [`LICENSE`](LICENSE).

The demo image `app/demo_image.jpg` is not covered by the MIT licence. It keeps its own licence and credit, which are given in [`app/IMAGE_CREDIT.md`](app/IMAGE_CREDIT.md). It is a public domain image (CC0 1.0) by Mikael Häggström, from Wikimedia Commons.

RETFound: https://github.com/rmaphoh/RETFound_MAE. RETFound and its weights keep their own licence (CC BY-NC 4.0) and are not covered by the MIT licence of this repository. No RETFound weights are included. `scripts/revision/retfound/finetune_retfound.py` loads the weights from a path you give. It follows the RETFound fine tuning recipe: its layer wise learning rate decay and learning rate schedule are short reimplementations after RETFound `util/lr_decay.py` and `util/lr_sched.py`. No RETFound file is copied into this repository.
