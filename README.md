# Impact of Preprocessing and Augmentation on AI-Based Coronary Artery Disease Detection from Retinal Fundus Images: A Systematic Benchmark

This repository contains the code for a systematic benchmark of image preprocessing and data augmentation for detecting coronary artery disease (CAD) from retinal fundus photographs. It applies 11 preprocessing methods to the images and measures their effect at three levels: image quality metrics, handcrafted feature discriminability and classification performance of six classifiers. It then tests 10 augmentation strategies, checks whether cheap image quality metrics predict classification performance, and compares saliency maps across preprocessing methods. The repository also holds the aggregated result tables and figures of the published run. Patient data are not included.

## Study design

- Cohort: 1,168 patients (236 CAD, 932 controls), 8,020 fundus images, one centre, one handheld camera.
- Preprocessing: 11 methods (raw, CLAHE, Ben Graham, histogram equalisation, green channel, AGCWD, homomorphic filter, LAB normalisation, unsharp mask, Frangi filter, circular crop).
- Augmentation: 10 strategies (flip, rotation, resized crop, elastic, colour jitter, Gaussian noise, brightness and contrast, cutout, mixup, CutMix).
- Classifiers: 6 (SVM, random forest and XGBoost on handcrafted features; ResNet50, EfficientNet-B3 and ViT-B16).
- Validation: patient level 5 fold `StratifiedGroupKFold`, seed 42, with 15% of training patients held out for early stopping.
- Primary metric: AUROC, with AUPRC, sensitivity, specificity, F1 and balanced accuracy.

Details of every step are in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Folder map

```
src/                      library code (imported by the scripts)
  config.py               paths, hyperparameters and registries
  data_loader.py          dataset table, patient level splits, PyTorch dataset
  preprocessing.py        the 11 preprocessing methods
  augmentations.py        the albumentations strategies (mixup and CutMix are in trainer.py)
  feature_extraction.py   HOG, LBP, GLCM and colour histogram features
  models/                 ML pipelines, DL model builder, training loop (DLTrainer)
  utils/                  metrics, statistical tests, plotting
scripts/
  phase1_preprocessing/   01 to 07: preprocessing, Tier 1 and Tier 2 metrics, ML and DL training, aggregation
  phase2_augmentation/    01 to 02: augmentation study and comparison
  phase3_correlation/     01: Spearman correlation of image metrics with AUROC
  phase4_explainability/  01 to 03: Grad-CAM, ViT attention, saliency consistency
tables/                   aggregated result tables of the published run (no patient level data)
figures/
  paper_figures/          final figures (plots only)
  training_curves/        per epoch training curves extracted from the training log
docs/                     documentation (start with docs/README.md)
app/                      Streamlit demo of the 11 preprocessing methods on a public image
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

## Requirements

Python 3.10 and a CUDA capable GPU for the deep learning scripts. The published run used PyTorch 2.5.1 with CUDA 12.4.

```bash
python -m venv venv
venv/Scripts/activate            # Windows; on Linux or macOS: source venv/bin/activate
pip install -r requirements.txt
```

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

Phases 2 to 4 need the outputs of Phase 1. Phase 4 needs the Phase 1 checkpoints.

## Interactive demo

A small web app for reviewers runs the code in `src/` on one public fundus image. It has three pages. The preprocessing viewer shows each of the 11 methods next to the original, with its parameters, and a grid of all 11. The image quality page computes BRISQUE, PSNR, SSIM and entropy for each method. The convergence page shows the training convergence tables of Phase 1 and Phase 2, with a download button. No data from the study cohort is shown.

A static grid of all 11 methods is in `app/static_grid.png`, for when the online app is asleep.

Live app: https://aimscadpreprocessing.streamlit.app/

To run it locally, see `app/README.md`.

## What is not included, and why

Patient data and images are hospital records under ethics approval and are not released. De-identified data may be requested from the corresponding author subject to ethics review.

For the same reason this repository does not contain:

- raw or preprocessed images, or any figure that shows a patient image;
- the per image metric table (`tier1_metrics.csv`), because it lists patient identifiers and image paths;
- patient identifier lists or split lists (splits are recomputed by `get_patient_splits()`);
- extracted feature files (`.npz`), model checkpoints (`.pth`) and raw training logs.

## Citation

```
[CITATION TO BE ADDED ON PUBLICATION]
```

## Licence

The code in this repository is released under the MIT licence. See [`LICENSE`](LICENSE).

The demo image `app/demo_image.jpg` is not covered by the MIT licence. It keeps its own licence and credit, which are given in [`app/IMAGE_CREDIT.md`](app/IMAGE_CREDIT.md). It is a public domain image (CC0 1.0) by Mikael Häggström, from Wikimedia Commons.

No RETFound weights are included in this repository. RETFound and its weights keep their own licence (CC BY-NC 4.0). No RETFound code was copied into this repository.
