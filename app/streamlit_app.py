"""Streamlit demo: upload a concrete photo, see every stage and the measurement."""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import discover_pairs, recommended_split  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402

PIPELINE_NAMES = {"C": "C (final)", "B": "B", "A": "A", "T": "T (first version, threshold)"}
STAGES = {"smoothed": "Gamma and smoothing", "darkness": "Background minus gray",
          "response": "Line response", "binary": "Edge linking",
          "selected": "Object selection", "widened": "Width recovery",
          "refined": "Closing and hole filling"}


def viewable(image):
    """Scale any stage image to uint8 for display."""
    x = np.clip(np.asarray(image, np.float32), 0, None)
    top = float(np.percentile(x, 99.7)) or float(x.max())
    if image.dtype == np.uint8 and image.max() > 1:
        return image
    return np.clip(255 * x / max(top, 1e-6), 0, 255).astype(np.uint8)


def test_images():
    """Return {id: path} of the held-out images if the dataset is present."""
    try:
        return {key: path for key, path, _ in recommended_split(discover_pairs())[1]}
    except (FileNotFoundError, ValueError):
        return {}


st.set_page_config(page_title="Concrete Crack Segmentation", layout="wide")
st.title("Concrete Crack Segmentation")
st.caption("Classical image processing only | CSE281")
uploaded = st.file_uploader("Upload a concrete surface image", type=["jpg", "jpeg", "png"])
available = test_images()
choice = st.selectbox("Or pick a held-out test image (image_362 is a failure case)",
                      ["none", *available])
method = st.selectbox("Pipeline", list(PIPELINE_NAMES), format_func=PIPELINE_NAMES.get)
path = available.get(choice)
if uploaded:
    with tempfile.NamedTemporaryFile(suffix=Path(uploaded.name).suffix, delete=False) as f:
        f.write(uploaded.getvalue())
        path = f.name
if path is None:
    st.info("Upload an image or pick a test image to run the pipeline.")
    st.stop()

result = run_pipeline(path, pipeline=method)
if uploaded:
    Path(path).unlink(missing_ok=True)
found = result["measurement"]
overlay = result["input"].copy()
edges, _ = cv2.findContours(result["mask"], cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
cv2.drawContours(overlay, edges, -1, (244, 114, 48), max(2, overlay.shape[1] // 300))
left, right = st.columns(2)
left.image(overlay, caption="Input with the detected crack outlined",
           use_container_width=True)
right.image(result["mask"] * 255, caption="Crack mask", use_container_width=True)
cells = st.columns(5)
cells[0].metric("Severity", found["decision"])
cells[1].metric("Crack area", f"{100 * found['crack_area_fraction']:.2f}%")
cells[2].metric("Length", f"{found['crack_length_px']:,} px")
cells[3].metric("Mean width", f"{found['mean_width_px']:.1f} px")
cells[4].metric("Objects", found["component_count"])
shown = [name for name in STAGES if name in result]
if shown:
    st.subheader("Image after every stage")
    for start in range(0, len(shown), 4):
        for column, name in zip(st.columns(4), shown[start:start + 4]):
            column.image(viewable(result[name]), caption=STAGES[name],
                         use_container_width=True)
if "seconds" in result:
    st.subheader("Time per stage")
    st.dataframe(pd.DataFrame({"stage": list(result["seconds"]), "milliseconds": [
        round(1000 * v, 1) for v in result["seconds"].values()]}), hide_index=True)
st.info("Educational image-processing output, not a structural safety assessment.")
