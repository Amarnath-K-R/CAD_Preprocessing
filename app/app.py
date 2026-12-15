"""Streamlit demo of the 11 preprocessing methods of the CAD fundus benchmark.

The app runs the repository's own code: every output image comes from
src/preprocessing.py (get_preprocessing_fn, and get_lab_norm_fn for LAB Norm.)
and every metric comes from src/utils/metrics.py (compute_image_quality_metrics).
Nothing is reimplemented here. The only image shown is a fixed public demo
image (app/demo_image.jpg). There is no upload and no cohort data.

Run locally from the repository root:
    streamlit run app/app.py
"""

import inspect
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Repository code. Note: src/config.py imports torch (to choose the device for
# training), so torch is a dependency of this app even though no model is used.
from src import preprocessing as prep  # noqa: E402
from src.config import IMAGE_SIZE, PREPROCESS_PARAMS  # noqa: E402

# compute_image_quality_metrics also computes BRISQUE, edge density and
# Michelson contrast. The app shows only PSNR vs Raw, SSIM vs Raw and Shannon
# entropy. BRISQUE is skipped on purpose: the "brisque" package needs
# libsvm and the full opencv-python build, which conflicts with
# opencv-python-headless on Streamlit Community Cloud. It is therefore not in
# app/requirements.txt. When it is missing, src/utils/metrics.py catches the
# import error and returns NaN for BRISQUE, and the other metrics are unaffected.
from src.utils.metrics import compute_image_quality_metrics  # noqa: E402

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# The fixed demo image. Replace the file, not this path. See app/IMAGE_CREDIT.md.
DEMO_IMAGE_PATH = APP_DIR / "demo_image.jpg"
CREDIT_PATH = APP_DIR / "IMAGE_CREDIT.md"

# The demo image is reduced to at most this many pixels on its long side
# before any method runs. Every method then resizes to IMAGE_SIZE (512 x 512).
MAX_SIDE = 1024

# Same order and labels as Table 1 of the paper.
METHODS = [
    ("raw", "Raw"),
    ("clahe", "CLAHE"),
    ("hist_eq", "Hist. Eq."),
    ("unsharp_mask", "Unsharp Mask"),
    ("agcwd", "AGCWD"),
    ("green_channel", "Green Channel"),
    ("lab_norm", "LAB Norm."),
    ("ben_graham", "Ben Graham"),
    ("circular_crop", "Circular Crop"),
    ("frangi", "Frangi"),
    ("homomorphic", "Homomorphic"),
]
LABEL = dict(METHODS)
KEYS = [k for k, _ in METHODS]

# The function in src/preprocessing.py that does the work for each method.
# Used only to show its source code.
SOURCE_FN = {
    "raw": prep.apply_raw,
    "clahe": prep.apply_clahe,
    "hist_eq": prep.apply_histogram_equalization,
    "unsharp_mask": prep.apply_unsharp_mask,
    "agcwd": prep.apply_agcwd,
    "green_channel": prep.apply_green_channel,
    "lab_norm": prep.apply_lab_normalization,
    "ben_graham": prep.apply_ben_graham,
    "circular_crop": prep.apply_circular_crop,
    "frangi": prep.apply_frangi,
    "homomorphic": prep.apply_homomorphic_filter,
}

# Constants that are written inside the function body rather than in
# PREPROCESS_PARAMS. Each line restates src/preprocessing.py; the full source
# is shown under each method.
FIXED_IN_CODE = {
    "raw": "Resize to 512 x 512 px only.",
    "clahe": "Applied to the L channel of LAB.",
    "hist_eq": "Global equalisation of the Y channel of YCrCb.",
    "unsharp_mask": "Output = (1 + amount) x image - amount x Gaussian blur(sigma).",
    "agcwd": "Weighting exponent 0.5. Output is greyscale.",
    "green_channel": "Green channel copied to all three channels.",
    "lab_norm": "Each of L, a and b is scaled to the target mean and SD.",
    "ben_graham": "Output = image - Gaussian blur(sigma) + scale.",
    "circular_crop": ("Grey threshold 15, closing with a 20 x 20 kernel, "
                      "largest contour as mask, crop to its bounding box, resize to 512 x 512."),
    "frangi": ("Run on the grey image. Sigmas = range(1, 11, 2) = 1, 3, 5, 7, 9. "
               "beta = beta1, gamma = beta2 in skimage.filters.frangi. Min-max scaled to 0 to 255."),
    "homomorphic": ("Gaussian high-pass on the log image in the Fourier domain. "
                    "Cutoff in frequency samples of the 512 x 512 grid. Output is greyscale."),
}

INTRO = ("Preprocessing methods used in the CAD fundus benchmark. "
         "Demonstration on a public fundus image. "
         "No data from the study cohort is shown.")

# ---------------------------------------------------------------------------
# Processing (cached)
# ---------------------------------------------------------------------------


def _lab_stats_from_image(image_512: np.ndarray):
    """Per channel LAB mean and SD of the demo image itself.

    The study used target statistics from preprocessed/lab_norm_stats.npz,
    which was computed from the cohort images. Those values are not part of
    this repository and are not used here. With the image's own statistics the
    transform maps each channel onto itself, so the output is close to Raw.
    """
    lab = cv2.cvtColor(image_512, cv2.COLOR_BGR2LAB).astype(np.float32)
    flat = lab.reshape(-1, 3)
    return flat.mean(axis=0), flat.std(axis=0)


@st.cache_data(show_spinner="Running the 11 preprocessing methods from src/preprocessing.py ...")
def run_all_methods(image_path: str, mtime: float):
    """Load the demo image, run every method and compute the metrics.

    mtime is part of the cache key, so replacing the image refreshes the cache.
    """
    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("The demo image could not be read as an image.")
    h0, w0 = bgr.shape[:2]
    factor = min(1.0, MAX_SIDE / max(h0, w0))
    if factor < 1.0:
        bgr = cv2.resize(bgr, (round(w0 * factor), round(h0 * factor)),
                         interpolation=cv2.INTER_AREA)
    h1, w1 = bgr.shape[:2]

    # Reference for PSNR and SSIM. As in scripts/phase1_preprocessing/
    # 02_tier1_image_metrics.py, the raw image is resized to the processed size.
    raw = prep.get_preprocessing_fn("raw")(bgr)

    lab_mean, lab_std = _lab_stats_from_image(raw)

    outputs, metrics = {}, {}
    for key in KEYS:
        if key == "lab_norm":
            # get_preprocessing_fn("lab_norm") is only a placeholder that needs
            # injected statistics, so the repository's get_lab_norm_fn is used.
            fn = prep.get_lab_norm_fn(lab_mean, lab_std)
        else:
            fn = prep.get_preprocessing_fn(key)
        out = fn(bgr)
        m = compute_image_quality_metrics(raw, out)
        outputs[key] = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        metrics[key] = {"psnr": m["psnr_vs_raw"], "ssim": m["ssim_vs_raw"],
                        "entropy": m["entropy"]}

    return {
        "original_size": (w0, h0),
        "demo_size": (w1, h1),
        "outputs": outputs,
        "metrics": metrics,
        "lab_stats": (lab_mean.tolist(), lab_std.tolist()),
    }


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------


def fmt_psnr(v: float, unit: bool = True) -> str:
    # Raw against itself has zero error, so PSNR is infinite (Raw is the reference).
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    if math.isinf(v):
        return "inf"
    return f"{v:.2f} dB" if unit else f"{v:.2f}"


def params_text(key: str, lab_stats) -> str:
    if key == "lab_norm":
        mean, std = lab_stats
        return ("target mean (L, a, b) = " + ", ".join(f"{x:.1f}" for x in mean)
                + "; target SD = " + ", ".join(f"{x:.1f}" for x in std)
                + " (statistics computed from the demo image)")
    p = PREPROCESS_PARAMS.get(key, {})
    if not p:
        return "none in src/config.py"
    return ", ".join(f"{k} = {v}" for k, v in p.items())


def method_panel(key: str, result: dict) -> None:
    m = result["metrics"][key]
    st.markdown(f"**{LABEL[key]}** (`{key}`)")
    st.markdown(f"Parameters: {params_text(key, result['lab_stats'])}")
    st.caption(FIXED_IN_CODE[key])
    c1, c2, c3 = st.columns(3)
    c1.metric("PSNR vs Raw", fmt_psnr(m["psnr"]),
              help="Infinite for Raw, which is the reference." if math.isinf(m["psnr"]) else None)
    c2.metric("SSIM vs Raw", f"{m['ssim']:.3f}")
    c3.metric("Shannon entropy", f"{m['entropy']:.2f} bits")
    with st.expander(f"Source code: src/preprocessing.py, {SOURCE_FN[key].__name__}()"):
        st.code(inspect.getsource(SOURCE_FN[key]), language="python")


def read_credit() -> str:
    if CREDIT_PATH.exists():
        return CREDIT_PATH.read_text(encoding="utf-8")
    return "Image credit file app/IMAGE_CREDIT.md is missing."


def footer() -> None:
    st.divider()
    st.markdown("**Demo image credit**")
    st.markdown(read_credit())


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.set_page_config(page_title="CAD fundus benchmark: preprocessing demo", layout="wide")
st.title("Preprocessing methods: interactive demo")
st.markdown(INTRO)

if not DEMO_IMAGE_PATH.is_file():
    # Show a repository relative path only, never a local absolute path.
    st.error(
        "The demo image is missing. Expected file: app/demo_image.jpg. "
        "Add a public fundus image with a known licence under that name, "
        "and fill in app/IMAGE_CREDIT.md."
    )
    footer()
    st.stop()

try:
    result = run_all_methods(str(DEMO_IMAGE_PATH), DEMO_IMAGE_PATH.stat().st_mtime)
except ValueError as exc:
    st.error(f"app/demo_image.jpg could not be processed: {exc}")
    footer()
    st.stop()

w0, h0 = result["original_size"]
w1, h1 = result["demo_size"]
resize_note = (f"reduced from {w0} x {h0} px to {w1} x {h1} px"
               if (w0, h0) != (w1, h1) else f"kept at {w0} x {h0} px")
st.caption(
    f"The demo image is first resized to at most {MAX_SIDE} px on its long side "
    f"(here {resize_note}). Each method then resizes it to "
    f"{IMAGE_SIZE[0]} x {IMAGE_SIZE[1]} px, the size used in the benchmark "
    "(IMAGE_SIZE in src/config.py). As in the benchmark, this resize does not "
    "keep the aspect ratio. PSNR and SSIM are computed on greyscale "
    "images against Raw, with compute_image_quality_metrics() from src/utils/metrics.py."
)

# 1. Grid of all methods ----------------------------------------------------
st.header("All 11 methods")
N_COLS = 4
for row_start in range(0, len(KEYS), N_COLS):
    cols = st.columns(N_COLS)
    for col, key in zip(cols, KEYS[row_start:row_start + N_COLS]):
        with col:
            st.image(result["outputs"][key], caption=LABEL[key], width="stretch")
st.info("LAB Norm.: statistics computed from the demo image. In the study the "
        "target statistics came from the cohort and are not released. With the "
        "image's own statistics the output is close to Raw.")
st.info("Frangi and Homomorphic: the output is almost black. This is what the code "
        "produces. Both methods scale the result by its minimum and maximum, and a "
        "few extreme pixels set that range. Images processed for the study look the same.")

# 2. Compare two methods -----------------------------------------------------
st.header("Compare two methods")
c_left, c_right, c_mode = st.columns([1, 1, 1])
left = c_left.selectbox("Left (A)", KEYS, index=KEYS.index("raw"),
                        format_func=LABEL.get)
right = c_right.selectbox("Right (B)", KEYS, index=KEYS.index("clahe"),
                          format_func=LABEL.get)
mode = c_mode.radio("View", ["Side by side", "Blend", "Wipe"], horizontal=True)
if st.checkbox("Swap A and B"):
    left, right = right, left

img_a = result["outputs"][left]
img_b = result["outputs"][right]

if mode == "Side by side":
    ca, cb = st.columns(2)
    ca.image(img_a, caption=f"A: {LABEL[left]}", width="stretch")
    cb.image(img_b, caption=f"B: {LABEL[right]}", width="stretch")
elif mode == "Blend":
    alpha = st.slider("Weight of B (0 = only A, 100 = only B)", 0, 100, 50)
    a = alpha / 100.0
    blend = (img_a.astype(np.float32) * (1 - a) + img_b.astype(np.float32) * a)
    st.image(np.clip(blend, 0, 255).astype(np.uint8),
             caption=f"{100 - alpha}% {LABEL[left]} + {alpha}% {LABEL[right]}",
             width=IMAGE_SIZE[0])
else:
    pos = st.slider("Wipe position (% of width showing A from the left)", 0, 100, 50)
    x = int(round(img_a.shape[1] * pos / 100))
    wipe = img_b.copy()
    wipe[:, :x] = img_a[:, :x]
    if 0 < x < wipe.shape[1]:
        wipe[:, max(x - 1, 0):x + 1] = (255, 255, 255)
    st.image(wipe, caption=f"Left of the line: {LABEL[left]}. Right of the line: {LABEL[right]}.",
             width=IMAGE_SIZE[0])

pa, pb = st.columns(2)
with pa:
    method_panel(left, result)
with pb:
    method_panel(right, result)

# 3. Table of parameters and metrics -----------------------------------------
st.header("Parameters and metrics for all methods")
rows = []
for key in KEYS:
    m = result["metrics"][key]
    rows.append({
        "Method": LABEL[key],
        "Parameters (src/config.py)": params_text(key, result["lab_stats"]),
        "PSNR vs Raw (dB)": fmt_psnr(m["psnr"], unit=False),
        "SSIM vs Raw": f"{m['ssim']:.3f}",
        "Entropy (bits)": f"{m['entropy']:.2f}",
    })
# st.table shows every row and the full parameter text, with no scrolling.
st.table(pd.DataFrame(rows).set_index("Method"))
st.caption("Values are for this demo image only. They are not the study results. "
           "PSNR is infinite for Raw because Raw is the reference.")

with st.expander("Source code of each method (src/preprocessing.py)"):
    for key in KEYS:
        st.markdown(f"**{LABEL[key]}**: {FIXED_IN_CODE[key]}")
        st.code(inspect.getsource(SOURCE_FN[key]), language="python")

footer()
