# Reviewer demo

A small Streamlit app for reviewers. It shows what each preprocessing method of the benchmark does to a fundus image. It has three pages.

1. **Preprocessing viewer.** Choose one of the 11 methods (Raw included). The original image and the processed image are shown side by side, with the parameters used and the source code of the method. A second tab shows all 11 methods in a grid.
2. **Image quality.** BRISQUE, PSNR, SSIM and entropy for each method on the demo image. The values are computed live by `compute_image_quality_metrics()` in `src/utils/metrics.py`. They describe this one image only. They are not the study results.
3. **Convergence.** Best epoch, epochs trained and run time of the deep learning models in Phase 1 and Phase 2. Each table can be downloaded as CSV. The tables are in `app/tables/`.

The app runs the repository's own code. Images come from `src/preprocessing.py` (`get_preprocessing_fn()`, and `get_lab_norm_fn()` for LAB Norm.). Nothing is reimplemented. The shared code is in `app/demo_core.py`.

No data from the study cohort is used. The only image is `app/demo_image.jpg`. There is no file upload.

LAB Norm. needs target statistics. In the study they came from the cohort images and are not released. The app uses the statistics of the demo image itself, so this output is close to Raw.

`app/static_grid.png` is a static copy of the grid, for when the online app is asleep. It is made by `python app/make_static_grid.py`.

## Live app

https://aimscadpreprocessing.streamlit.app/

The app sleeps when nobody has used it for a while. Choose the button on the page to wake it. The static grid `app/static_grid.png` shows the same images.

## Run locally

From the repository root:

```
pip install -r app/requirements.txt
streamlit run app/app.py
```

Then open http://localhost:8501.

`torch` (CPU build) is installed only because `src/config.py` imports it. No model is loaded. The BRISQUE package needs `libsvm-official`, which is compiled at install time. This needs a C compiler. On Windows that is Microsoft C++ Build Tools. If the build fails, delete the `brisque` and `libsvm-official` lines from `app/requirements.txt` and install again. The app then runs and shows BRISQUE as n/a.

## Image credit

"Fundus photograph of normal left eye" by Mikael Häggström, Wikimedia Commons, released under CC0 1.0 (public domain dedication). https://commons.wikimedia.org/wiki/File:Fundus_photograph_of_normal_left_eye.jpg. Details are in `app/IMAGE_CREDIT.md`.
