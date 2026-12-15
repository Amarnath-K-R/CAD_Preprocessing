# Interactive preprocessing demo

A small Streamlit app for reviewers. It shows one public fundus image processed by each of the 11 preprocessing methods of the benchmark. Each method is labelled in the order of Table 1 of the paper. The app shows the parameters of each method and three image metrics against Raw. Any two methods can be compared side by side, blended or wiped.

The app runs the repository's own code. Images come from `get_preprocessing_fn()` in `src/preprocessing.py`. LAB Norm. uses `get_lab_norm_fn()` from the same file. Metrics come from `compute_image_quality_metrics()` in `src/utils/metrics.py`. Nothing is reimplemented in the app.

No data from the study cohort is used or shown. The only image is `app/demo_image.jpg`, a public fundus image. Its source and licence are given in `app/IMAGE_CREDIT.md` and in the app footer. There is no file upload.

## What is shown

| Item | How it is computed |
|---|---|
| Processed images | `get_preprocessing_fn(method)` applied to the demo image. Every method resizes to 512 x 512 px, as in the benchmark. |
| Parameters | Read from `PREPROCESS_PARAMS` in `src/config.py`. Constants written inside a function are described in one line, and the full function source is shown. |
| PSNR vs Raw | `compute_image_quality_metrics(raw, processed)["psnr_vs_raw"]`. Greyscale, data range 255. Infinite for Raw itself. |
| SSIM vs Raw | `compute_image_quality_metrics(raw, processed)["ssim_vs_raw"]`. Greyscale, data range of the Raw image. |
| Shannon entropy | `compute_image_quality_metrics(raw, processed)["entropy"]`. Greyscale processed image, in bits. |

Raw is the demo image resized to 512 x 512 px, as in `scripts/phase1_preprocessing/02_tier1_image_metrics.py`.

BRISQUE is not shown. The `brisque` package needs libsvm and the full `opencv-python` build, which conflicts with `opencv-python-headless` on Streamlit Community Cloud.

LAB Norm. needs target statistics. In the study they were computed from the cohort images, and they are not released. The app uses the LAB mean and SD of the demo image itself. With these statistics the transform maps each channel onto itself. The output is therefore close to Raw.

The demo image is first resized to at most 1024 px on its long side. This keeps the app fast. Each method then resizes to 512 x 512 px.

## Run locally

From the repository root:

```
python -m venv .venv
.venv\Scripts\activate            (Windows)
source .venv/bin/activate         (Linux or macOS)
pip install -r app/requirements.txt
streamlit run app/app.py --server.address localhost
```

Then open http://localhost:8501. The option `--server.address localhost` keeps the app on your own computer.

`torch` is installed only because `src/config.py` imports it. The CPU build is used. No model is loaded.

## Deploy on Streamlit Community Cloud

1. Put `app/demo_image.jpg` and a completed `app/IMAGE_CREDIT.md` in the repository, and push to GitHub. The `.gitignore` has an exception for this one image.
2. Sign in at https://share.streamlit.io with the GitHub account that owns the repository.
3. Choose "Create app", then "Deploy a public app from GitHub".
4. Select the repository and the branch `main`. Set the main file path to `app/app.py`.
5. Under "Advanced settings", choose Python 3.10 to match the study environment.
6. Choose "Deploy". Streamlit reads `app/requirements.txt` because it sits next to `app/app.py`.
7. Copy the app link into the "Interactive demo" section of the main `README.md`.

The first start takes a few minutes while the packages install.
