# Release check

Checks made before the first commit of this repository. The repository was built by copying from the private working folder, using a whitelist. Nothing in the working folder was changed.

## 1. Privacy and safety scan

Scope: every file in the repository, including file names (100 files at scan time, before this file and the manifest row for it were added).

| Check | Pattern | Result |
|---|---|---|
| Patient IDs in file names | every number in every path, matched against the full list of patient folder IDs (local check; the list is not stored here) | 0 hits |
| Patient IDs in tables | every integer token in every CSV, matched against the same list | 0 hits |
| Patient IDs in code and text | same check on all other text files | 6 hits, all false positives: GLCM length `48`, `SUBSAMPLE = 2000`, `cache_size=2000`, the year `2006` (Demsar citation, twice), a hex colour `#3498db` |
| Patient ID patterns | `patient` + digits, `P` + 3 to 5 digits | 0 hits (the code builds the string `patient_{pid}` at run time only; see open issue 6) |
| Image file names | `DC`/`SC`/`OD`/`OS` + digits, `[000nnn].jpg` | 0 hits |
| Person, site or hospital names | author names, institution names, city | 1 hit: the word "hospital" in the README data statement. Intended. |
| User name | the Windows user name of the working machine | 0 hits |
| Absolute paths | drive letters, `/home/`, `/Users/` | 0 hits after fixes (see below) |
| Email addresses | `name@domain` | 0 hits |
| Image files | `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.dcm` | 0 files |
| PNG and PDF files | 37 PNG, 1 PDF | All are plots made by matplotlib. The 3 paper figures were viewed: they show charts only, no fundus image and no patient ID. The training curve figures are drawn from the released CSV files. |
| Image metadata | PNG text chunks, PDF info dictionary | Only the matplotlib version. No paths, user names or emails. |

Fixed during the scan:

1. `src/config.py`: 8 absolute paths containing the working folder were replaced (section 3).
2. `README.md`: a Windows example path with a drive letter was replaced by a relative placeholder.
3. `src/__pycache__/`: created by an import test, deleted. Caches are ignored by `.gitignore`.

Git metadata: the commit uses a neutral local author identity (`CAD benchmark authors`, no email address). The global git identity of the working machine was not used. Change it before publishing if a named author is wanted.

## 2. Excluded items and reasons

| Item | Reason |
|---|---|
| `Data/` (all images, `Data/CAD/Metadata.csv`, two public demo fundus images) | Patient data under ethics approval. The demo images have no confirmed licence. |
| `preprocessed/` (all 17 folders, including `lab_norm_OLD_GLOBAL_LEAKED/` and `lab_norm_fold0` to `lab_norm_fold4/`) and all `lab_norm_stats*.npz` | Derived patient images. LEAKED and per fold material is excluded by rule. |
| `scripts/*/results/checkpoints/` (615 `.pth` files) | Model weights trained on patient data. |
| `scripts/phase1_preprocessing/results/features/*.npz` | Per image feature vectors keyed by patient ID. |
| `scripts/phase1_preprocessing/results/tier1_metrics.csv` | Has `patient_id` and `image_path` for all 88,220 rows. |
| `scripts/phase1_preprocessing/results/gallery/` | Patient image galleries named by patient ID. |
| `scripts/phase4_explainability/results/gradcam/`, `attention/` | Saliency overlays on patient images, and the raw maps. |
| t-SNE, UMAP, heatmap and other result PNGs in `scripts/*/results/` | Not on the whitelist. They are plots, not paper figures. |
| `reviewer2_figures/` | File names contain patient IDs. By their names, the dataset, saliency and misclassified sets show patient fundus photographs. |
| `Supplementary/` | Not on the whitelist. Figure S1 uses a demo image with an unverified licence. |
| `logs/` and `scripts/*/results/logs/` | Raw logs contain image paths with patient IDs. The epoch curves were extracted to CSV instead. |
| `Documentation/` (`Main_Paper.docx`, discrepancy notes, document scripts), `RESULTS.md`, root `METHODOLOGY.md`, `STUDY_DESIGN.md`, `IMPLEMENTATION_PLAN.md`, `CLAUDE.md` and other notes | Internal documents. The technical content is in `docs/METHODOLOGY.md`, rewritten from the code. |
| `Paper Figures/make_figure2_final.py`, `make_figure3_combined.py` | They contain hard coded numbers instead of reading the result tables, and an absolute output path. |
| `revision_v2/` other than the training curve files | Working notes for the revision. |
| `run_remaining.ps1`, `.claude/`, `venv/`, `checks/` | Local tooling. |

No patient ID split lists exist in the working folder; splits are always recomputed by `get_patient_splits()`.

## 3. Code lines changed

Only two files differ from the working copy. All other `.py` files in `src/` and `scripts/` are byte for byte identical (checked with `cmp`). Removed lines that held the private working folder are shown as `<original absolute path>`.

`src/config.py`:

```diff
 import os
+from pathlib import Path
 import numpy as np
 
 # Paths
+# Set with environment variables; the defaults are relative to the repository root.
+#   DATA_ROOT     folder with Data/CAD/<patient_id>/*.jpg and Data/Normal/<patient_id>/*.jpg
+#   OUTPUT_ROOT   folder that receives preprocessed images, logs and per-phase results
+#   METADATA_CSV  optional metadata file; if set, it replaces the folder scan (docs/metadata_schema.md)
-DATA_ROOT         = "<original absolute path>/Data"
-PREPROCESSED_ROOT = "<original absolute path>/preprocessed"
-LOGS_ROOT         = "<original absolute path>/logs"
+REPO_ROOT    = Path(__file__).resolve().parents[1]
+DATA_ROOT    = os.environ.get("DATA_ROOT",   str(REPO_ROOT / "Data"))
+OUTPUT_ROOT  = os.environ.get("OUTPUT_ROOT", str(REPO_ROOT))
+METADATA_CSV = os.environ.get("METADATA_CSV") or None
 
-SCRIPTS_ROOT      = "<original absolute path>/scripts"
+PREPROCESSED_ROOT = str(Path(OUTPUT_ROOT) / "preprocessed")
+LOGS_ROOT         = str(Path(OUTPUT_ROOT) / "logs")
+
+SCRIPTS_ROOT      = str(REPO_ROOT / "scripts")
 
-PHASE1_RESULTS = "<original absolute path>/scripts/phase1_preprocessing/results"
-PHASE2_RESULTS = "<original absolute path>/scripts/phase2_augmentation/results"
-PHASE3_RESULTS = "<original absolute path>/scripts/phase3_correlation/results"
-PHASE4_RESULTS = "<original absolute path>/scripts/phase4_explainability/results"
+PHASE1_RESULTS = str(Path(OUTPUT_ROOT) / "scripts" / "phase1_preprocessing" / "results")
+PHASE2_RESULTS = str(Path(OUTPUT_ROOT) / "scripts" / "phase2_augmentation" / "results")
+PHASE3_RESULTS = str(Path(OUTPUT_ROOT) / "scripts" / "phase3_correlation" / "results")
+PHASE4_RESULTS = str(Path(OUTPUT_ROOT) / "scripts" / "phase4_explainability" / "results")
```

With `OUTPUT_ROOT` unset, every path keeps its original layout relative to the repository root.

`src/data_loader.py`:

```diff
 from src.config import (
-    CLASSES, DATA_ROOT, MODEL_INPUT_SIZE,
+    CLASSES, DATA_ROOT, METADATA_CSV, MODEL_INPUT_SIZE,
     NUM_FOLDS, PREPROCESSED_ROOT, RANDOM_SEED, VAL_SPLIT,
 )

 def scan_dataset(data_root: str = DATA_ROOT) -> pd.DataFrame:
     ...
+    If the METADATA_CSV environment variable is set, the folder scan is
+    replaced by load_metadata(METADATA_CSV). See docs/metadata_schema.md.
     """
+    if METADATA_CSV:
+        return load_metadata(METADATA_CSV)
+
     records = []

+def load_metadata(csv_path: str) -> pd.DataFrame:   # new function, 55 lines
+    reads patient_id, image_path, label, modality; returns the same columns as
+    scan_dataset() in the same row order (class, patient_id, file name)
```

`get_patient_splits()` itself is unchanged. Verification on the private data (not stored): a metadata file built from the folder scan and then shuffled gave identical rows, identical order and identical splits in all 5 folds (1,168 patients, 8,020 images).

## 4. Open issues

### 4.1 Scripts that cannot run without unreleased data

| Script | Needs |
|---|---|
| Phase 1 `01` to `03`, `05`, `06` | The raw images (`DATA_ROOT` or `METADATA_CSV`). |
| Phase 1 `04` | Feature files from `03`. |
| Phase 1 `07` | `tier3_ml_metrics.csv` and `tier3_dl_metrics.csv` in `OUTPUT_ROOT/scripts/phase1_preprocessing/results/`; optionally `tier1_metrics.csv` (per image, not released). The copies in `tables/` are not read by the scripts. |
| Phase 2 `01` | Preprocessed images and Phase 1 `tier3_dl_summary.csv` (only when `--method` is omitted). |
| Phase 2 `02` | `aug_dl_metrics.csv` in the results folder (a copy is in `tables/`). |
| Phase 3 `01` | The per image `tier1_metrics.csv` (not released). It only uses the per method means, which are in `tier1_summary.csv`, but the script does not read that file. |
| Phase 4 `01`, `02` | Phase 1 checkpoints and the images. |
| `figures/training_curves/extract_curves.py`, `extract_all_curves.py` | The raw training log `p1_06_full.txt` (not released). The extracted CSV files are released. |

### 4.2 Code and run facts that need a decision or a note

1. Per fold LAB normalisation: no implementation exists in `src/` or `scripts/`. `01_apply_preprocessing.py` computes the LAB statistics on the full dataset and writes one `lab_norm_stats.npz`. Per fold image folders exist in the private working folder (dated after the reported runs), but the code that made them was not found, and no reported result uses them.
2. albumentations 2.0.8 rejects the coded arguments of `GaussNoise` (`var_limit`) and `CoarseDropout` (`max_holes`, `max_height`, `max_width`, `min_holes`, `fill_value`). The Phase 2 log shows the warning. The published Gaussian noise and Cutout runs used the library defaults (see `docs/METHODOLOGY.md`, section 7).
3. EfficientNet-B3, Phase 1: the original run computed validation and test predictions in fp16. 160 epochs in 33 runs logged validation AUROC as 0.0 because predictions were NaN. These epochs counted toward the early stopping patience. The fix (fp32 inference in `DLTrainer.predict`) was added afterwards, and the released `trainer.py` contains it. 26 runs had a NaN test AUROC in the log: 21 were re-scored later from the saved weights; 5 were retrained, and their epoch logs are missing (marked in `all_dl_fold_summary.csv`).
4. `trainer.py` and `06_train_dl_models.py` were last modified after the main Phase 1 run. The epoch log format and all best epochs match the released code, but there is no version history to prove that nothing else changed.
5. `aug_dl_summary.csv` averages over the three preprocessing methods. `augmentation_summary.csv` keeps them apart.
6. `01_apply_preprocessing.py` saves patient image galleries named `patient_<id>_gallery.jpg`, and the Phase 4 scripts save overlays on patient images. These outputs go to `results/`, which `.gitignore` excludes. Users must not publish them.
7. Paper figures 1, 4 and 5 are not in the source folder and are not included. The scripts for figures 2 and 3 are not included (see section 2).
8. The code licence is MIT (`LICENSE`). The citation is still a placeholder.
9. `requirements.txt` lists `opencv-python`. The working environment also had `opencv-python-headless` of the same version.

### 4.3 Code compared with the manuscript (listed, not fixed)

Manuscript text was taken from the original submission (`main.tex`, June) and from the round 1 statements given by the authors.

| Topic | Manuscript | Code and logs |
|---|---|---|
| GPU and compute | One NVIDIA A100 40 GB; about 310 GPU hours | The logs record only `device=cuda`. The working machine has an RTX 4000 Ada 20 GB. The results tables record 9.7 h for Phase 1 deep learning (25 of 165 entries are weight reloads only) and 48.8 h for Phase 2. |
| Early stopping | Monitored on validation fold loss | Monitors validation AUROC, patience 7, maximum 50 epochs, best AUROC weights restored. Validation loss is not computed. |
| LAB normalisation | L channel, zero mean, unit SD; stats from training data per fold (round 1) | All three LAB channels, standardised then rescaled to target mean and SD; one set of target stats from the full dataset. |
| Saliency images | Four test images per pair (June); 20 per pair (round 1) | `N_SAMPLES = 4` (first 2 CAD and first 2 Normal test images of fold 0). `consistency_scores.csv` has 4 images per pair. |
| IoU binarisation | Top 20% of activation values | Fixed value 0.80 on the min-max normalised map. |
| ML hyperparameters | Grid search inside the training fold | Fixed settings, the same for all 11 methods. No search code. |
| ML class imbalance | SMOTE on the training fold | No SMOTE. Class weights (SVM, RF) and `scale_pos_weight` (XGBoost). |
| Metric level | Patient level aggregation | All metrics are per image. No patient level aggregation in any script. |
| Frangi scales | sigma in {1, 2, 4, 8} | sigmas 1, 3, 5, 7, 9. |
| Gaussian noise | sigma from U(0, 0.05) | Coded `var_limit=(10, 50)`, ignored; library default std_range (0.2, 0.44) was used. |
| Cutout | 2 × 2 patches, 8 holes | Coded 8 holes of up to 32 × 32, ignored; default 1 to 2 holes of 10% to 20% size was used. |
| Image types | DC disc centred, SC superior centred, OD optic disc, OS optic nerve area | The code reads OD as right eye and OS as left eye. |
| Decision threshold | 0.5 (June); calibrated threshold 0.354 (round 1) | Fixed 0.5. No calibration code. |
| Nested CV, seeds 43 to 45, BH q values, bootstrap IoU CIs (round 1) | Reported | No code for any of these in the working folder. Phase 3 reports uncorrected Spearman p values. |

## 5. Update: demo app and documentation

Added `app/` (Streamlit demo of the 11 methods on a public image; the image itself is not yet added) and five documents in `docs/` (`README.md`, `REPRODUCING.md`, `CODE_REFERENCE.md`, `TABLES.md`, `KNOWN_ISSUES.md`). `src/` and `scripts/` are unchanged.

The scan in section 1 was repeated on all 111 files. Results are the same as in section 1: no patient identifiers, image file names, images, emails, user names, site names or real absolute paths. In the new files the patient identifier check found no match.

Supplementary Table S1 (Nemenyi post hoc tests) was not added. Its p values cannot be reproduced from the released `tier3_combined.csv`, which does reproduce the released `tier3_posthoc.csv` exactly.

## 6. Update v1.1-revision: revision code, tables and demo pages

Added: `src/augmentation_config.py`, `scripts/revision/` (16 files), `scripts/demo_public_image.py`, `tables/revision/` (19 CSV files; the two convergence tables moved here from `app/tables/`). Changed: `src/augmentations.py`, `src/models/trainer.py`, the comment on the saliency threshold in `scripts/phase4_explainability/03_consistency_scores.py`, the app (new Augmentation and Results pages, data notice and image credit on every page) and the documents.

### 6.1 Checks that the released code gives the same output

| Item | Check | Result |
|---|---|---|
| `src/preprocessing.py`, `src/config.py` | compared with the code that made the saved images; every method rerun on saved inputs | identical code (config differs in paths only); outputs pixel identical for all 11 methods |
| `src/augmentations.py` with `src/augmentation_config.py` | old and new pipelines, 100 seeds, 2 inputs, 8 strategies | 200 of 200 draws identical for every strategy; Mixup alpha 0.4 and CutMix alpha 1.0 unchanged |
| `scripts/revision/thresholds/thresholds.py` | rerun on the 825 prediction files of the revision | per fold, summary and decision curve tables byte identical |
| `augmentation_paired.py`, `variance_decomposition.py` | rerun from the released `tables/` | byte identical |
| `saliency_phase4.py` (parts 1 to 4), `saliency_maps_and_baselines.py` (cached maps) | rerun | byte identical |
| `t10_sensitivity/make_plans.py` | plans compared with the plans that ran | 110 of 110 and 66 of 66 rows identical |
| `t10_sensitivity/t10_analysis.py` | rerun on the T10 metrics (110 runs) | summary, paired and report byte identical |
| `retfound/finetune_retfound.py`, `lab_norm_perfold/*.py`, `saliency_phase4.py` part 5 | need the GPU, the images and the checkpoints | syntax checked only |

Not released: the scripts that re-scored the Phase 1 and Phase 2 checkpoints and refitted the classical models to save prediction files. They read local checkpoints and write per image predictions. `scripts/revision/README.md` describes the prediction file format they produced.

### 6.2 Privacy scan of the 48 files added, changed or moved

| Check | Result |
|---|---|
| Image files (other than `app/demo_image.jpg`), checkpoints, arrays, logs | 0 files |
| Patient ID or image file name in a file path | 0 |
| Image file name patterns (`DC`/`SC`/`OD`/`OS` + digits, `[000nnn].jpg`), `patient` + digits | 0 hits |
| Absolute paths, user name, email addresses, site or person names | 0 hits (one match is the pattern `/Users/` named in section 1 of this file) |
| Patient IDs as whole integer tokens in text and code | 10 hits, all numbers with another meaning: GPU model 4000 (2), seed 43 (7), seconds per hour 3600 (1). This file also repeats the false positives of section 1 |
| Patient IDs in table cells | hits only in count columns (`test_tp`, `test_fp`, `test_fn`, `test_tn`, `n_pairs`); no table has an identifier column |
| Exact image file names (12 cohort images have numeric names) | hits only on parameter values (epochs 50, ViT grid 14, var_limit 50, section number) and count columns |
| Image extensions and checkpoint names in text | the demo image path, and checkpoint file name patterns built at run time; no real file name |
| Saliency tables | aggregates over image numbers 0 to 19 only; no image number, file name or patient ID |

The patient ID and image name lists were read from the local data folder during the scan and were not stored or printed.
