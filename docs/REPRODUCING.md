# Reproducing the benchmark

This guide runs the full pipeline on your own fundus images, step by step. It lists what each script reads and writes, its options, and which released table it corresponds to. Method details are in [`METHODOLOGY.md`](METHODOLOGY.md). Known limitations are in [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md).

The study images are not released (see the main `README.md`). To reproduce the published numbers exactly you need the original images. With other images the pipeline runs the same way, but the numbers will differ.

## 1. Environment

| Item | Published run |
|---|---|
| Python | 3.10.9 (64 bit) |
| Operating system | Windows 11 |
| PyTorch | 2.5.1 with CUDA 12.4 and cuDNN 9.1 |
| Other packages | exact versions in `requirements.txt` |
| GPU | one CUDA GPU (the logs record only `device=cuda`) |

```bash
python -m venv venv
venv/Scripts/activate              # Windows
source venv/bin/activate           # Linux or macOS
pip install -r requirements.txt
```

`requirements.txt` installs the CUDA 12.4 build of PyTorch. For another CUDA version, install PyTorch first from https://pytorch.org and then the rest of the file.

Only the deep learning scripts need a GPU (Phase 1 script 06, Phase 2 script 01 and Phase 4 scripts 01 and 02). The others run on a CPU.

## 2. Input data

Use one of the two layouts described in the main `README.md`:

- a folder `DATA_ROOT/CAD/<patient_id>/...` and `DATA_ROOT/Normal/<patient_id>/...`, or
- a CSV file named by `METADATA_CSV` (schema in [`metadata_schema.md`](metadata_schema.md)).

Both give the same table of images. On the study data the two routes give identical rows, identical order and identical folds.

Labels: CAD = 0, Normal = 1 (`CLASSES` in `src/config.py`). CAD is the positive class in every metric.

## 3. Where outputs go

| Setting | Default | Holds |
|---|---|---|
| `OUTPUT_ROOT` | the repository folder | everything below |
| `OUTPUT_ROOT/preprocessed/<method>/` | | the 11 preprocessed copies of every image (512 x 512) |
| `OUTPUT_ROOT/scripts/<phase>/results/` | | tables, plots, features and checkpoints of each phase |
| `results/logs/<script>.txt` | | one log per script |

`.gitignore` excludes all of these. They contain patient images or patient level rows. Do not commit them.

## 4. Splits

Every script that trains or evaluates calls `get_patient_splits()` in `src/data_loader.py`:

- `StratifiedGroupKFold` with 5 folds, `shuffle=True`, `random_state=42`, grouped by patient and stratified by label;
- a validation set of 15% of the training patients, from `train_test_split(stratify=label, random_state=42 + fold)`.

No patient appears in more than one of train, validation and test in a fold. The folds depend on the order of patients, so keep the image table order produced by `scan_dataset()` or `load_metadata()`.

## 5. Pipeline

Run every command from the repository root. All scripts accept `--dry-run`, which runs on a small subset for a quick check.

### Phase 1: preprocessing benchmark

| Step | Script | Reads | Writes (in `scripts/phase1_preprocessing/results/` unless stated) | Options | Released copy |
|---|---|---|---|---|---|
| 1 | `01_apply_preprocessing.py` | raw images | `preprocessed/<method>/...`, `preprocessed/lab_norm_stats.npz` | `--methods`, `--n-jobs` (default 8) | none (images) |
| 2 | `02_tier1_image_metrics.py` | raw and preprocessed images | `tier1_metrics.csv` (per image), `tier1_summary.csv`, `tier1_friedman.csv`, `tier1_boxplots.png` | `--methods`, `--n-jobs` | `tier1_summary.csv` |
| 3 | `03_extract_handcrafted_features.py` | preprocessed images | `features/<method>_features.npz` | `--methods`, `--n-jobs` | none (features) |
| 4 | `04_tier2_feature_discriminability.py` | feature files | `tier2_metrics.csv`, `tier2_summary.csv`, t-SNE and UMAP plots | `--methods` | `tier2_metrics.csv`, `tier2_summary.csv` |
| 5 | `05_train_ml_models.py` | feature files | `tier3_ml_metrics.csv`, `tier3_ml_summary.csv` | `--methods`, `--models` | both |
| 6 | `06_train_dl_models.py` (GPU) | preprocessed images | `tier3_dl_metrics.csv`, `tier3_dl_summary.csv`, `checkpoints/<method>_<model>_fold<k>.pth` | `--methods`, `--models`, `--epochs`, `--resume` | both CSV files |
| 7 | `07_tier3_aggregate_results.py` | `tier3_ml_metrics.csv`, `tier3_dl_metrics.csv`, optionally `tier1_metrics.csv` | `tier3_combined.csv`, `tier3_summary.csv`, `tier3_friedman.csv`, `tier3_posthoc.csv`, plots | none | all four CSV files |

Notes:

- Script 01 computes one set of LAB target statistics from all images and saves it to `lab_norm_stats.npz`. See [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md).
- Script 01 also saves image galleries of single patients to the results folder. These show patient images. Do not publish them.
- Script 06 trains 3 models x 11 methods x 5 folds = 165 runs. With `--resume` it skips every (method, model, fold) already in `tier3_dl_metrics.csv`.

### Phase 2: augmentation

| Step | Script | Reads | Writes (in `scripts/phase2_augmentation/results/`) | Options | Released copy |
|---|---|---|---|---|---|
| 1 | `01_augmentation_study.py` (GPU) | preprocessed images; Phase 1 `tier3_dl_summary.csv` if `--method` is omitted | `aug_dl_metrics.csv`, `aug_dl_summary.csv`, `aug_comparison.png` | `--method`, `--models`, `--augs`, `--epochs`, `--resume` | both CSV files |
| 2 | `02_compare_augmentations.py` | `aug_dl_metrics.csv` | `augmentation_summary.csv`, `augmentation_statistical_tests.csv`, `best_pipeline.json`, plots | none | all three |

The published run used three preprocessing methods, one call each:

```bash
python scripts/phase2_augmentation/01_augmentation_study.py --method raw
python scripts/phase2_augmentation/01_augmentation_study.py --method clahe
python scripts/phase2_augmentation/01_augmentation_study.py --method ben_graham
python scripts/phase2_augmentation/02_compare_augmentations.py
```

Each call trains 10 augmentations x 3 models x 5 folds = 150 runs.

### Phase 3: correlation

| Script | Reads | Writes (in `scripts/phase3_correlation/results/`) | Released copy |
|---|---|---|---|
| `01_correlation_analysis.py` | Phase 1 `tier1_metrics.csv`, `tier2_metrics.csv`, `tier3_combined.csv` | `correlation_tier1_vs_tier3.csv`, `correlation_tier2_vs_tier3.csv`, `correlation_results.csv`, `correlation_scatter.png` | all three CSV files |

Spearman correlation across the 11 methods (n = 11) between each image metric and the mean AUROC. The p values are not corrected for multiple tests.

### Phase 4: saliency

| Step | Script | Reads | Writes (in `scripts/phase4_explainability/results/`) | Options | Released copy |
|---|---|---|---|---|---|
| 1 | `01_gradcam.py` (GPU) | Phase 1 checkpoints of fold 0, preprocessed images | `gradcam/<method>_<model>_sample<i>_cam.npy`, overlays, `gradcam_panel.png` | `--methods`, `--models`, `--fold` (default 0) | none (patient images) |
| 2 | `02_attention_maps.py` (GPU) | Phase 1 ViT checkpoints of fold 0, preprocessed images | `attention/<method>_vit_sample<i>_attn.npy`, overlays, `attention_panel.png` | `--methods`, `--fold` | none (patient images) |
| 3 | `03_consistency_scores.py` | the `.npy` maps from steps 1 and 2 | `consistency_scores.csv`, `consistency_summary.csv`, `consistency_heatmap.png` | `--methods`, `--n-samples` (default 4) | both CSV files |

The overlays in steps 1 and 2 show patient images. Do not publish them.

## 6. Recorded run times

From the `elapsed_s` column of the released tables (training and testing time per run, summed):

| Part | Runs | Hours |
|---|---|---|
| Phase 1 deep learning, ResNet50 | 55 | 2.9 |
| Phase 1 deep learning, EfficientNet-B3 | 55 | 2.1 |
| Phase 1 deep learning, ViT-B16 | 55 | 4.6 |
| Phase 2, Raw | 150 | 16.2 |
| Phase 2, CLAHE | 150 | 16.2 |
| Phase 2, Ben Graham | 150 | 16.3 |

25 of the 165 Phase 1 entries are reloads of saved weights, so their time is only the test time. The time for preprocessing, feature extraction, the classical models and Phase 4 was not recorded.

## 7. Checking your run against the released tables

The released tables are copies of the published outputs. The scripts never read them. To compare a new run of the study data, for example:

```python
import pandas as pd
new = pd.read_csv("scripts/phase1_preprocessing/results/tier3_dl_metrics.csv")
old = pd.read_csv("tables/phase1_preprocessing/tier3_dl_metrics.csv")
key = ["method", "model", "fold"]
m = old.merge(new, on=key, suffixes=("_published", "_new"))
print((m["auroc_published"] - m["auroc_new"]).abs().describe())
```

Small differences are expected for the deep learning models. GPU kernels are not fully deterministic, even with `cudnn.deterministic = True` and fixed seeds.

## 8. Training curves

`figures/training_curves/` holds per epoch training loss, validation AUROC and learning rate for every Phase 1 deep learning run. They were extracted from the raw training log, which is not released. To extract them from a log of your own run:

```bash
python figures/training_curves/extract_all_curves.py --log <path to the script 06 log> --tier3 <path to tier3_dl_metrics.csv>
python figures/training_curves/plot_all_curves.py
```

Both scripts write next to themselves. They replace the released `all_dl_curves.csv`, `all_dl_fold_summary.csv` and `all_runs/*.png`, so work on a copy of the folder.

## 9. Interactive demo

`app/` holds a Streamlit app that shows the 11 methods on one public image. The live app is at https://aimscadpreprocessing.streamlit.app/. See [`../app/README.md`](../app/README.md).
