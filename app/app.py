"""Reviewer demo of the CAD fundus benchmark.

Pages:
    1. Preprocessing viewer: one method next to the original, and a grid of all 11.
    2. Image quality: BRISQUE, PSNR, SSIM and entropy of each method, computed live.
    3. Convergence: training convergence tables of Phase 1 and Phase 2.

Images come from src/preprocessing.py and metrics from src/utils/metrics.py
(through app/demo_core.py). The only image is the public demo image
app/demo_image.jpg. There is no upload and no data from the study cohort.

Run from the repository root:
    streamlit run app/app.py
"""

import inspect
import math
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import demo_core as core

TABLE_DIR = core.APP_DIR / "tables"
CONVERGENCE_FILES = {
    "Phase 1": TABLE_DIR / "convergence_summary_phase1.csv",
    "Phase 2": TABLE_DIR / "convergence_summary_phase2.csv",
}

st.set_page_config(page_title="CAD fundus benchmark: reviewer demo", layout="wide")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def credit_text() -> str:
    if core.CREDIT_PATH.exists():
        return core.CREDIT_PATH.read_text(encoding="utf-8")
    return "Image credit file app/IMAGE_CREDIT.md is missing."


def footer() -> None:
    st.divider()
    st.markdown("**Demo image credit**")
    st.markdown(credit_text())


def fmt(v, digits: int) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    if isinstance(v, float) and math.isinf(v):
        return "inf"
    return f"{v:.{digits}f}"


@st.cache_data(show_spinner="Loading the demo image ...")
def load_image(path: str, mtime: float):
    bgr, size = core.load_demo_image(Path(path))
    return bgr, size


@st.cache_data(show_spinner="Running the 11 methods from src/preprocessing.py ...")
def processed(path: str, mtime: float):
    bgr, _ = core.load_demo_image(Path(path))
    return core.run_all(bgr, with_metrics=False)


@st.cache_data(show_spinner="Computing BRISQUE, PSNR, SSIM and entropy for 11 methods ...")
def quality(path: str, mtime: float):
    bgr, _ = core.load_demo_image(Path(path))
    return core.run_all(bgr, with_metrics=True)


# ---------------------------------------------------------------------------
# Demo image check (all pages)
# ---------------------------------------------------------------------------

if not core.DEMO_IMAGE_PATH.is_file():
    st.title("CAD fundus benchmark: reviewer demo")
    # Repository relative path only, never a local absolute path.
    st.error("The demo image is missing. Expected file: app/demo_image.jpg.")
    footer()
    st.stop()

IMG = str(core.DEMO_IMAGE_PATH)
MTIME = core.DEMO_IMAGE_PATH.stat().st_mtime
try:
    BGR, ORIG_SIZE = load_image(IMG, MTIME)
except ValueError as exc:
    st.error(f"app/demo_image.jpg could not be processed: {exc}")
    st.stop()


# ---------------------------------------------------------------------------
# Page 1: preprocessing viewer
# ---------------------------------------------------------------------------

def page_viewer() -> None:
    st.title("Preprocessing viewer")
    st.markdown("What each of the 11 preprocessing methods does to one public fundus image. "
                "No data from the study cohort is shown.")
    res = processed(IMG, MTIME)
    w0, h0 = ORIG_SIZE
    h1, w1 = BGR.shape[:2]

    tab_one, tab_grid = st.tabs(["Single method", "Grid of all 11"])

    with tab_one:
        key = st.selectbox("Method", core.KEYS, index=core.KEYS.index("clahe"),
                           format_func=core.LABEL.get)
        c1, c2 = st.columns(2)
        c1.image(BGR[:, :, ::-1], caption=f"Original demo image ({w0} x {h0} px)",
                 width="stretch")
        c2.image(res["outputs"][key],
                 caption=f"{core.LABEL[key]} ({core.IMAGE_SIZE[0]} x {core.IMAGE_SIZE[1]} px)",
                 width="stretch")
        st.subheader("Parameters used")
        st.markdown(f"**From src/config.py:** {core.params_text(key, res['lab_stats'])}")
        st.markdown(f"**Fixed in the code:** {core.FIXED_IN_CODE[key]}")
        fn = core.SOURCE_FN[key]
        with st.expander(f"Source code: src/preprocessing.py, {fn.__name__}()"):
            st.code(inspect.getsource(fn), language="python")
        if key == "lab_norm":
            st.info("LAB Norm.: the target statistics used in the study came from the cohort "
                    "and are not released. The demo uses the image's own statistics, so the "
                    "output is close to Raw.")
        if key in ("frangi", "homomorphic"):
            st.info("The output is almost black. This is what the code produces. The result is "
                    "scaled by its minimum and maximum, and a few extreme pixels set that range. "
                    "Images processed for the study look the same.")

    with tab_grid:
        n_cols = 4
        for start in range(0, len(core.KEYS), n_cols):
            cols = st.columns(n_cols)
            for col, key in zip(cols, core.KEYS[start:start + n_cols]):
                col.image(res["outputs"][key], caption=core.LABEL[key], width="stretch")
        st.caption("A static copy of this grid is in app/static_grid.png.")

    st.caption(
        f"The demo image is first reduced to at most {core.MAX_SIDE} px on its long side "
        f"(here {w1} x {h1} px). Each method then resizes it to "
        f"{core.IMAGE_SIZE[0]} x {core.IMAGE_SIZE[1]} px, as in the benchmark "
        "(IMAGE_SIZE in src/config.py).")
    footer()


# ---------------------------------------------------------------------------
# Page 2: image quality
# ---------------------------------------------------------------------------

def page_quality() -> None:
    st.title("Image quality of each method")
    st.markdown("Computed live on the demo image with compute_image_quality_metrics() from "
                "src/utils/metrics.py, the function used for the image quality analysis of "
                "the study. Values are for this one image. They are not the study results.")
    if not core.brisque_available():
        st.warning("The brisque package is not installed, so BRISQUE is shown as n/a.")
    res = quality(IMG, MTIME)
    rows = []
    for key in core.KEYS:
        m = res["metrics"][key]
        rows.append({
            "Method": core.LABEL[key],
            "BRISQUE": fmt(m["brisque"], 2),
            "PSNR vs Raw (dB)": fmt(m["psnr_vs_raw"], 2),
            "SSIM vs Raw": fmt(m["ssim_vs_raw"], 3),
            "Entropy (bits)": fmt(m["entropy"], 2),
        })
    df = pd.DataFrame(rows).set_index("Method")
    st.table(df)
    st.download_button("Download this table (CSV)", df.to_csv().encode("utf-8"),
                       file_name="demo_image_quality.csv", mime="text/csv")
    st.markdown(
        "- **BRISQUE**: no-reference quality score of the processed colour image "
        "(brisque package). Lower means fewer natural image distortions.\n"
        "- **PSNR vs Raw**: greyscale, data range 255. Infinite for Raw, which is the reference.\n"
        "- **SSIM vs Raw**: greyscale, data range of the Raw image.\n"
        "- **Entropy**: Shannon entropy of the greyscale processed image, in bits.\n\n"
        "Raw is the demo image resized to 512 x 512 px, as in "
        "scripts/phase1_preprocessing/02_tier1_image_metrics.py.")
    footer()


# ---------------------------------------------------------------------------
# Page 3: convergence
# ---------------------------------------------------------------------------

PHASE_NOTES = {
    "Phase 1": (
        "One row per preprocessing method and model (5 folds), and one pooled row per "
        "method over the three models (15 runs). Source: the Phase 1 training log, which "
        "covers all 165 deep learning runs.\n\n"
        "- **best_epoch**: epoch with the highest validation AUROC. n_best_epoch counts the "
        "runs with a valid best epoch. In 5 EfficientNet-B3 runs the validation AUROC never "
        "rose above 0, and these runs are left out of best_epoch only.\n"
        "- **epochs_run**: epochs trained before early stopping (patience 7, at most 50).\n"
        "- **run_time_s**: training and test time of the run, in seconds, from the log.\n"
        "- **mean_epoch_s_after_first**: mean seconds per epoch, first epoch left out.\n"
        "- **_mean** and **_sd**: mean and standard deviation (n - 1) over the runs."),
    "Phase 2": (
        "One row per preprocessing method, augmentation and model (5 folds), and one pooled "
        "row per method and augmentation over the three models (15 runs). Source: the Phase 2 "
        "results table (all 450 runs). Epoch logs survive only for 88 CLAHE runs "
        "(n_with_epoch_log).\n\n"
        "- **best_epoch**: epoch with the highest validation AUROC, from the results table.\n"
        "- **epochs_run_rule**: best_epoch + 7, at most 50. This is the early stopping rule. It "
        "matches the logged epoch count in every run that has a log.\n"
        "- **run_time_s**: run time from the results table. Rows under 60 s only reloaded saved "
        "weights and scored the test set, so they are left out. n_training_time counts the "
        "runs that remain.\n"
        "- **_mean** and **_sd**: mean and standard deviation (n - 1) over the runs."),
}


def page_convergence() -> None:
    st.title("Training convergence")
    st.markdown("How many epochs the deep learning models trained, and when they reached "
                "their best validation AUROC. ResNet50, EfficientNet-B3 and ViT-B16, "
                "patient level 5-fold cross validation.")
    for phase, path in CONVERGENCE_FILES.items():
        st.header(phase)
        if not path.is_file():
            st.error(f"Table missing: app/tables/{path.name}")
            continue
        df = pd.read_csv(path)
        view = df
        if phase == "Phase 2":
            c1, c2 = st.columns(2)
            methods = sorted(df.preprocess_method.unique())
            augs = sorted(df.augmentation.unique())
            pick_m = c1.multiselect("Preprocessing method", methods, default=methods)
            pick_a = c2.multiselect("Augmentation", augs, default=augs)
            view = df[df.preprocess_method.isin(pick_m) & df.augmentation.isin(pick_a)]
        st.dataframe(view, hide_index=True, width="stretch")
        st.download_button(f"Download {phase} table (CSV)", path.read_bytes(),
                           file_name=path.name, mime="text/csv", key=f"dl_{phase}")
        st.markdown(PHASE_NOTES[phase])


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------

nav = st.navigation([
    st.Page(page_viewer, title="Preprocessing viewer", url_path="viewer", default=True),
    st.Page(page_quality, title="Image quality", url_path="quality"),
    st.Page(page_convergence, title="Convergence", url_path="convergence"),
])
nav.run()
