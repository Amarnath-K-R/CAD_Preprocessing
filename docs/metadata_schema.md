# Metadata file schema

The patient images are not part of this repository. To run the pipeline on your own copy of the data, either arrange the images in folders (see the README) or supply a metadata CSV file and set the environment variable `METADATA_CSV` to its path. `src/data_loader.py` then calls `load_metadata()` instead of scanning folders.

## Columns

| Column | Type | Required | Meaning |
|---|---|---|---|
| `patient_id` | text | yes | Identifier of the patient. All images of one patient share it. Splits are made at this level. |
| `image_path` | text | yes | Path to the original (raw) image file. Absolute, or relative to the folder you run the scripts from. |
| `label` | text or integer | yes | `CAD` or `Normal`, or the codes `0` (CAD) and `1` (Normal). |
| `modality` | text | yes | Image type: `DC`, `SC`, `OD` or `OS`. Any other value is stored as `unknown` and the image is kept. |

Notes:

- One row per image. Extra columns are ignored.
- The file name part of `image_path` must be unique within a patient. Preprocessed images are stored as `OUTPUT_ROOT/preprocessed/<method>/<class>/<patient_id>/<file name>`.
- Rows are sorted internally by class, patient and file name, so the order of rows in the file does not matter. For the same set of patients, the folds are the same as with the folder scan.

## Example

**The three rows below are FAKE. They are invented to show the format. They do not describe any real patient or image.**

```csv
patient_id,image_path,label,modality
FAKE0001,data/FAKE0001/FAKE_IMAGE_A.jpg,CAD,OD
FAKE0001,data/FAKE0001/FAKE_IMAGE_B.jpg,CAD,OS
FAKE0002,data/FAKE0002/FAKE_IMAGE_C.jpg,Normal,DC
```
