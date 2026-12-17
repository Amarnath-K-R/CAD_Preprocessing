"""Reviewer demo of the CAD fundus benchmark.

Pages:
    1. Preprocessing viewer: one method next to the original, a grid of all 11, and the settings.
    2. Augmentation: the 10 Phase 2 augmentations on the demo image, with a seed control.
    3. Image quality: BRISQUE, PSNR, SSIM and entropy of each method, computed live.
    4. Results: aggregated tables of convergence, validation selected thresholds and
       decision curves (tables/revision/).

Images come from src/preprocessing.py and src/augmentations.py, metrics from
src/utils/metrics.py (through app/demo_core.py). The only image is the public demo
image app/demo_image.jpg. There is no upload, no model and no data from the study cohort.

Run from the repository root:
    streamlit run app/app.py
"""

import inspect
import math
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import demo_core as core
from src.models import trainer as trainer_mod

TABLE_DIR = core.REPO_ROOT / "tables" / "revision"
CONVERGENCE_FILES = {
    "Phase 1": TABLE_DIR / "convergence" / "convergence_summary_phase1.csv",
    "Phase 2": TABLE_DIR / "convergence" / "convergence_summary_phase2.csv",
}
THRESHOLD_KEY = TABLE_DIR / "thresholds" / "thresholds_key_pipelines.csv"
THRESHOLD_ALL = TABLE_DIR / "thresholds" / "thresholds_summary.csv"
DECISION_CURVES = TABLE_DIR / "decision_curves" / "decision_curves.csv"
DECISION_SUMMARY = TABLE_DIR / "decision_curves" / "decision_curves_summary.csv"

# Categorical palette, fixed order (validated: lightness, chroma, CVD and normal vision
# separation pass; contrast below 3:1 for slots 2 to 5, so the chart has a legend,
# hover values and a table view).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
REFERENCE_GREY = "#8a8a8a"
TREAT_ALL = "Treat all (grey, dashed)"
TREAT_NONE = "Treat none (grey, at 0)"

st.set_page_config(page_title="CAD fundus benchmark: reviewer demo", layout="wide")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def credit_text() -> str:
    if core.CREDIT_PATH.exists():
        return core.CREDIT_PATH.read_text(encoding="utf-8")
    return "Image credit file app/IMAGE_CREDIT.md is missing."


def notice() -> None:
    st.info("**Data notice.** This demo uses one public fundus image (CC0 1.0, credit at the "
            "bottom of the page) and aggregated result tables only. No patient image, patient "
            "data, identifier or model weight from the study is shown or used. The study images "
            "are not released (ethics approval).")


def footer() -> None:
    st.divider()
    st.markdown("**Demo image credit and licence**")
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


@st.cache_data(show_spinner="Applying the 10 augmentations ...")
def augmented(path: str, mtime: float, method: str, seed: int):
    bgr, _ = core.load_demo_image(Path(path))
    res = core.run_all(bgr, with_metrics=False)
    rgb = core.model_input(bgr, method, res["lab_stats"])
    return rgb, core.augment_all(rgb, seed)


@st.cache_data
def read_csv(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


def table(path: Path):
    if not path.is_file():
        st.error(f"Table missing: {path.relative_to(core.REPO_ROOT).as_posix()}")
        return None
    return read_csv(str(path), path.stat().st_mtime)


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
    notice()
    st.markdown("What each of the 11 preprocessing methods does to one public fundus image.")
    res = processed(IMG, MTIME)
    w0, h0 = ORIG_SIZE
    h1, w1 = BGR.shape[:2]

    tab_one, tab_grid, tab_settings = st.tabs(["Single method", "Grid of all 11", "Settings of all 11"])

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
            st.info("LAB Norm.: in the study the target mean and SD came from the training "
                    "patients of each fold. These cohort statistics are not released. The demo "
                    "uses the image's own statistics, so the output is close to Raw.")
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

    with tab_settings:
        st.markdown("Settings in src/preprocessing.py and src/config.py, the code that made the "
                    "saved images of the study. Every method first resizes to 512 x 512 px.")
        st.table(pd.DataFrame(core.PREPROCESSING_SETTINGS,
                              columns=["Method", "Colour space and channels", "Settings"]).set_index("Method"))

    st.caption(
        f"The demo image is first reduced to at most {core.MAX_SIDE} px on its long side "
        f"(here {w1} x {h1} px). Each method then resizes it to "
        f"{core.IMAGE_SIZE[0]} x {core.IMAGE_SIZE[1]} px, as in the benchmark "
        "(IMAGE_SIZE in src/config.py).")
    footer()


# ---------------------------------------------------------------------------
# Page 2: augmentation
# ---------------------------------------------------------------------------

def page_augmentation() -> None:
    st.title("Augmentation")
    notice()
    st.markdown("The 10 augmentation strategies of Phase 2 on the demo image, with the settings "
                "that ran (src/augmentation_config.py). Each strategy is drawn once with the seed "
                "below. Transforms with a probability below 1 are sometimes not applied; the "
                "caption says so.")
    c1, c2 = st.columns(2)
    seed = int(c1.number_input("Seed", min_value=0, max_value=1_000_000, value=42, step=1))
    method = c2.selectbox("Input preprocessing", ["raw", "clahe", "ben_graham"],
                          format_func=core.LABEL.get,
                          help="Phase 2 crossed the augmentations with Raw, CLAHE and Ben Graham.")
    rgb, aug = augmented(IMG, MTIME, method, seed)

    st.image(rgb, caption=f"Input: {core.LABEL[method]}, 224 x 224 px, as the network receives it "
                          "before normalisation", width=224)
    n_cols = 5
    for start in range(0, len(core.AUG_KEYS), n_cols):
        cols = st.columns(n_cols)
        for col, key in zip(cols, core.AUG_KEYS[start:start + n_cols]):
            img, note = aug[key]
            col.image(img, caption=f"{core.AUG_LABEL[key]}: {note}", width="stretch")
    st.caption("Mixup and CutMix mix each image with another image of the same training batch. "
               "Here the second image is the horizontally flipped demo image. The formulas and "
               "alphas are those of src/models/trainer.py.")

    st.subheader("Settings applied")
    st.table(pd.DataFrame(core.AUGMENTATION_SETTINGS,
                          columns=["Augmentation", "Settings", "Probability"]).set_index("Augmentation"))
    st.markdown("Gaussian noise and Cutout: the published code used argument names that "
                "albumentations 2.0.8 ignores (`var_limit=(10, 50)`; 8 holes of 32 px). The "
                "library defaults above are what ran, and the config states them.")
    with st.expander("Source code: src/augmentation_config.py"):
        st.code((core.REPO_ROOT / "src" / "augmentation_config.py").read_text(encoding="utf-8"),
                language="python")
    with st.expander("Source code: Mixup and CutMix in src/models/trainer.py"):
        st.code(inspect.getsource(trainer_mod._mixup) + "\n\n" + inspect.getsource(trainer_mod._cutmix),
                language="python")
    footer()


# ---------------------------------------------------------------------------
# Page 3: image quality
# ---------------------------------------------------------------------------

def page_quality() -> None:
    st.title("Image quality of each method")
    notice()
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
# Page 4: results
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

RULES = {"fixed05": "0.5 (original)", "sens70": "sensitivity 0.70 on validation",
         "youden": "Youden index on validation"}


def results_convergence() -> None:
    st.markdown("How many epochs the deep learning models trained, and when they reached "
                "their best validation AUROC. ResNet50, EfficientNet-B3 and ViT-B16, "
                "patient level 5-fold cross validation.")
    for phase, path in CONVERGENCE_FILES.items():
        st.subheader(phase)
        df = table(path)
        if df is None:
            continue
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


def results_thresholds() -> None:
    st.markdown(
        "Thresholds chosen on the **validation** patients of each fold only, then applied to "
        "the test patients of the same fold. Rules: 0.5 (the original rule); the highest "
        "threshold with validation sensitivity of at least 0.70 (sens70); the threshold with "
        "the highest validation Youden index. Patient level uses the mean predicted CAD "
        "probability of the patient's images. Values are mean (SD) over 5 folds; pooled = "
        "from the summed confusion matrix of the 5 folds.")
    key = table(THRESHOLD_KEY)
    if key is not None:
        st.subheader("Key pipelines")
        c1, c2 = st.columns(2)
        level = c1.radio("Level", ["patient", "image"], horizontal=True, key="thr_level")
        rules = c2.multiselect("Rule", list(RULES), default=list(RULES), format_func=RULES.get)
        view = key[(key.level == level) & key.rule.isin(rules)]
        st.dataframe(view, hide_index=True, width="stretch")
        st.download_button("Download key pipelines (CSV)", THRESHOLD_KEY.read_bytes(),
                           file_name=THRESHOLD_KEY.name, mime="text/csv", key="dl_thr_key")
    full = table(THRESHOLD_ALL)
    if full is not None:
        with st.expander("All runs (every method, augmentation and model)"):
            c1, c2, c3 = st.columns(3)
            src = c1.multiselect("Source", sorted(full.source.unique()), default=sorted(full.source.unique()))
            models = c2.multiselect("Model", sorted(full.model.unique()), default=sorted(full.model.unique()))
            lvl = c3.multiselect("Level", ["patient", "image"], default=["patient"])
            v = full[full.source.isin(src) & full.model.isin(models) & full.level.isin(lvl)]
            st.dataframe(v, hide_index=True, width="stretch")
            st.download_button("Download all runs (CSV)", THRESHOLD_ALL.read_bytes(),
                               file_name=THRESHOLD_ALL.name, mime="text/csv", key="dl_thr_all")


def results_decision_curves() -> None:
    st.markdown(
        "Net benefit on the test predictions of all 5 folds pooled: NB(t) = TP/n - FP/n x t/(1 - t). "
        "Treat all and treat none are the references. The models were trained with a class "
        "weighted loss and are not calibrated, so the predicted probability is used as it is.")
    dc = table(DECISION_CURVES)
    if dc is None:
        return
    c1, c2 = st.columns(2)
    level = c1.radio("Level", ["patient", "image"], horizontal=True, key="dc_level")
    pipes = list(dict.fromkeys(dc.pipeline))
    pick = c2.multiselect("Pipelines", pipes, default=pipes)
    tmax = st.slider("Threshold range shown", 0.01, 0.99, (0.01, 0.60), step=0.01)
    d = dc[(dc.level == level) & dc.pipeline.isin(pick) & dc.threshold.between(*tmax)]
    if d.empty:
        st.warning("Pick at least one pipeline.")
        return
    lines = d[["pipeline", "threshold", "net_benefit"]].rename(columns={"pipeline": "curve"})
    ref = d.drop_duplicates("threshold")[["threshold", "treat_all", "treat_none"]]
    refs = pd.concat([
        ref.assign(curve=TREAT_ALL, net_benefit=ref.treat_all)[["curve", "threshold", "net_benefit"]],
        ref.assign(curve=TREAT_NONE, net_benefit=ref.treat_none)[["curve", "threshold", "net_benefit"]],
    ])
    # One colour legend for all curves; colour follows the pipeline, never its rank.
    scale = alt.Scale(domain=pipes + [TREAT_ALL, TREAT_NONE],
                      range=SERIES[:len(pipes)] + [REFERENCE_GREY, REFERENCE_GREY])
    color = alt.Color("curve:N", title=None, scale=scale,
                      legend=alt.Legend(orient="bottom", columns=3, symbolType="stroke",
                                        symbolStrokeWidth=2))
    tip = [alt.Tooltip("curve:N", title="Curve"), alt.Tooltip("threshold:Q", title="Threshold", format=".2f"),
           alt.Tooltip("net_benefit:Q", title="Net benefit", format=".4f")]
    # Net benefit below FLOOR is not drawn (the lines end there), so that small
    # differences above zero stay readable. The table view below has every value.
    floor = -0.05

    def visible_segments(df):
        # Each run of consecutive visible points becomes its own segment, so that a line
        # is broken (not bridged) where it leaves the plotted range.
        df = df.sort_values(["curve", "threshold"]).copy()
        vis = df.net_benefit >= floor
        df["segment"] = (~vis).groupby(df.curve).cumsum()
        return df[vis]

    lines = visible_segments(lines)
    refs = visible_segments(refs)
    ymax = float(max(lines.net_benefit.max(), refs.net_benefit.max()) * 1.05)
    y = alt.Y("net_benefit:Q", title="Net benefit", scale=alt.Scale(domain=[floor, ymax]))
    x = alt.X("threshold:Q", title="Threshold probability", scale=alt.Scale(domain=list(tmax)))
    base_lines = alt.Chart(lines).mark_line(strokeWidth=2).encode(
        x=x, y=y, color=color, detail="segment:N", tooltip=tip)
    points = alt.Chart(lines).mark_point(size=60, opacity=0, filled=True).encode(
        x=x, y=y, color=alt.Color("curve:N", scale=scale, legend=None), tooltip=tip)
    ref_lines = alt.Chart(refs).mark_line(strokeWidth=1.5).encode(
        x=x, y=y, color=color, detail="segment:N",
        strokeDash=alt.StrokeDash("curve:N", scale=alt.Scale(domain=[TREAT_ALL, TREAT_NONE],
                                                             range=[[6, 4], [1, 0]]), legend=None),
        tooltip=tip)
    st.altair_chart((ref_lines + base_lines + points).properties(height=420), width="stretch")
    st.caption(f"Net benefit below {floor} is not drawn: a line that stops has fallen below "
               "that value. Hover a line for exact values. Every value is in the table view below.")
    with st.expander("Table view of the plotted values"):
        wide = d.pivot_table(index="threshold", columns="pipeline", values="net_benefit").reset_index()
        wide = wide.merge(ref.rename(columns={"treat_all": "Treat all", "treat_none": "Treat none"}),
                          on="threshold")
        st.dataframe(wide.round(4), hide_index=True, width="stretch")
    st.download_button("Download decision curves (CSV)", DECISION_CURVES.read_bytes(),
                       file_name=DECISION_CURVES.name, mime="text/csv", key="dl_dc")
    summ = table(DECISION_SUMMARY)
    if summ is not None:
        st.subheader("Summary")
        st.markdown("Thresholds where the pipeline beats both treat all and treat none, and net "
                    "benefit at 0.1, 0.2 and 0.3.")
        st.dataframe(summ, hide_index=True, width="stretch")


def page_results() -> None:
    st.title("Results")
    notice()
    st.markdown("Aggregated tables from tables/revision/ in the repository. They hold no patient "
                "level data.")
    t1, t2, t3 = st.tabs(["Convergence", "Thresholds", "Decision curves"])
    with t1:
        results_convergence()
    with t2:
        results_thresholds()
    with t3:
        results_decision_curves()
    footer()


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------

nav = st.navigation([
    st.Page(page_viewer, title="Preprocessing viewer", url_path="viewer", default=True),
    st.Page(page_augmentation, title="Augmentation", url_path="augmentation"),
    st.Page(page_quality, title="Image quality", url_path="quality"),
    st.Page(page_results, title="Results", url_path="results"),
])
nav.run()
