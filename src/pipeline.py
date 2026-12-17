"""Baseline-to-final segmentation pipelines, all driven by the files in configs/.

Stage order and data passed between stages:
  RGB uint8 0-255 -> gray uint8 0-255 -> enhanced uint8 0-255 -> smoothed uint8 0-255
  -> darkness float32 (background - gray) -> response float32 (texture-noise units)
  -> binary uint8 0/1 -> selected, widened and closed binary uint8 0/1 -> measurement dict
"""
import json
import time

import cv2
import numpy as np

from .data import PROJECT_ROOT, load_image, to_gray
from .enhancement import (BORDER, contrast_stretch, flatten_background, gamma_transform,
                          histogram_equalize, log_transform, median_filter)
from .frequency import frequency_filter
from .morphology import (closing, fill_holes, measure_mask, opening, recover_width,
                         refine_mask, select_objects)
from .segmentation import (edge_magnitude, line_response, robust_normalize,
                           threshold_response, threshold_segment)

CONFIG_DIR = PROJECT_ROOT / "configs"
CONFIG_FILES = {"A": "pipeline_a.json", "B": "pipeline_b.json", "C": "final_pipeline.json"}
WORKING_SIZE = 512


def load_config(name_or_path="C"):
    """Load a pipeline configuration by letter (A, B, C) or by file path."""
    path = CONFIG_DIR / CONFIG_FILES.get(str(name_or_path), str(name_or_path))
    return json.loads(path.read_text(encoding="utf-8"))


def enhance_stage(gray, method="none", **params):
    """Apply one point operation (uint8 in, uint8 out)."""
    functions = {"none": lambda x: x, "contrast_stretch": contrast_stretch,
                 "gamma": gamma_transform, "log": log_transform,
                 "histogram_equalize": histogram_equalize}
    return functions[method](gray, **params)


def smooth_stage(gray, method="none", ksize=5, **params):
    """Apply one noise-removal filter (uint8 in, uint8 out)."""
    if method == "none":
        return gray
    if method == "mean":
        return cv2.blur(gray, (ksize, ksize), borderType=BORDER)
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (ksize, ksize), 0, borderType=BORDER)
    if method == "median":
        return cv2.medianBlur(gray, ksize)
    if method == "frequency":
        return frequency_filter(gray, pass_type="low", **params)
    raise ValueError(f"Unknown smoothing method: {method}")


def detect_stage(darkness, method="line", **params):
    """Return a crack response; float responses are in texture-noise units."""
    if method == "intensity":
        return darkness
    if method == "line":
        return robust_normalize(line_response(darkness, **params))
    if method == "darkness":
        return robust_normalize(darkness)
    return robust_normalize(edge_magnitude(darkness, method))


def morphology_stage(mask, shape="ellipse", size=5, order="close", hole_area=None):
    """Closing and/or opening in the given order, then filling of small holes."""
    steps = {"close": (closing,), "open": (opening,), "none": (),
             "close_open": (closing, opening), "open_close": (opening, closing)}
    for step in steps[order]:
        mask = step(mask, shape, size)
    return fill_holes(mask, hole_area) if hole_area else mask


def run_config(rgb, config):
    """Run one configuration on an RGB image.

    Returns every intermediate image, the mask, the measurement and the seconds per stage.
    """
    out, seconds = {}, {}

    def stage(name, function, *args, **params):
        """Run one stage, keep its output and its time."""
        start = time.perf_counter()
        out[name] = function(*args, **params)
        seconds[name] = time.perf_counter() - start
        return out[name]

    gray = stage("gray", to_gray, rgb)
    enhanced = stage("enhanced", enhance_stage, gray, **config.get("enhance", {}))
    smoothed = stage("smoothed", smooth_stage, enhanced, **config.get("smooth", {}))
    if config.get("flatten"):
        darkness = stage("darkness", flatten_background, smoothed, **config["flatten"])
    else:
        darkness = stage("darkness", lambda x: 255 - x, smoothed)
    response = stage("response", detect_stage, darkness, **config["detect"])
    mask = stage("binary", threshold_response, response, **config["threshold"])
    if config.get("objects"):
        mask = stage("selected", select_objects, mask, response, **config["objects"])
    if config.get("width"):
        mask = stage("widened", recover_width, mask, darkness, **config["width"])
    if config.get("morphology"):
        mask = stage("refined", morphology_stage, mask, **config["morphology"])
    out["mask"] = mask
    limits = config.get("decision", {}).get("area_fraction_limits", (0.018, 0.033))
    stage("measurement", measure_mask, mask, tuple(limits))
    out["seconds"] = seconds
    return out


def pipeline_a(rgb):
    """Pipeline A: contrast stretching and Otsu threshold."""
    return run_config(rgb, load_config("A"))


def pipeline_b(rgb):
    """Pipeline B: adds smoothing, background flattening, line masks and edge linking."""
    return run_config(rgb, load_config("B"))


def pipeline_c(rgb):
    """Pipeline C (final): adds object selection, width recovery, morphology, holes."""
    return run_config(rgb, load_config("C"))


# ---- First-version pipelines, kept for comparison only -----------------------------------
def pipeline_b_v1(rgb):
    """First version of B: stretch, gamma, median, adaptive threshold."""
    gray = to_gray(rgb)
    denoised = median_filter(gamma_transform(contrast_stretch(gray), 0.85), 3)
    mask = threshold_segment(denoised, "adaptive", block_size=35, offset=5)
    return {"gray": gray, "denoised": denoised, "mask": mask,
            "measurement": measure_mask(mask)}


def pipeline_c_v1(rgb):
    """First version of C: B v1 combined with a Sobel edge mask, then refine_mask."""
    first = pipeline_b_v1(rgb)
    edge = edge_magnitude(first["denoised"], "sobel")
    edge_mask = edge > np.percentile(edge, 88)
    combined = np.logical_or(first["mask"], edge_mask).astype(np.uint8)
    mask = refine_mask(combined, shape="ellipse", size=3, close_first=True, min_area=8)
    return {"gray": first["gray"], "edge": edge, "combined": combined, "mask": mask,
            "measurement": measure_mask(mask)}


def pipeline_tuned(rgb, threshold=100):
    """First final choice (Pipeline T): one tuned global threshold."""
    gray = to_gray(rgb)
    mask = (gray < threshold).astype(np.uint8)
    return {"gray": gray, "mask": mask, "measurement": measure_mask(mask)}


PIPELINES = {"A": pipeline_a, "B": pipeline_b, "C": pipeline_c, "T": pipeline_tuned,
             "B_v1": pipeline_b_v1, "C_v1": pipeline_c_v1}


def run_pipeline(image_path, pipeline="C"):
    """Single entry point: raw image file in; mask, stages and measurement out.

    Larger images are processed at 512 pixels on the long side, the size the parameters
    were tuned for. The mask is then enlarged to the original size and measured there.
    """
    if pipeline not in PIPELINES:
        raise ValueError(f"pipeline must be one of {sorted(PIPELINES)}")
    rgb = load_image(image_path)
    height, width = rgb.shape[:2]
    scale = WORKING_SIZE / max(height, width)
    if scale >= 1:
        result = PIPELINES[pipeline](rgb)
    else:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        result = PIPELINES[pipeline](small)
        result["mask"] = cv2.resize(result["mask"], (width, height),
                                    interpolation=cv2.INTER_NEAREST)
        result["measurement"] = measure_mask(result["mask"])
    result["input"] = rgb
    return result
