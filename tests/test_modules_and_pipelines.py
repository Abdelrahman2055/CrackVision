"""Module behaviour, configuration loading and end-to-end runs on a drawn crack."""
import subprocess
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.baselines import simple_baseline, trivial_baseline  # noqa: E402
from src.data import (IMAGE_DIR, NOISE_TYPES, degrade_image, discover_pairs,  # noqa: E402
                      recommended_split, to_gray)
from src.enhancement import log_transform  # noqa: E402
from src.experiments import study_plan, with_changes  # noqa: E402
from src.frequency import equivalent_sigma, frequency_filter  # noqa: E402
from src.metrics import iou  # noqa: E402
from src.morphology import fill_holes, severity  # noqa: E402
from src.pipeline import PIPELINES, load_config, run_config, run_pipeline  # noqa: E402
from src.restoration import order_statistic_filter, restoration_bank  # noqa: E402
from src.segmentation import edge_magnitude, line_response  # noqa: E402


@pytest.fixture(scope="module")
def crack():
    """A drawn dark crack on noisy, unevenly lit gray (a test input, not project data)."""
    truth = np.zeros((256, 256), np.uint8)
    points = np.array([[0, 60], [70, 90], [140, 80], [255, 170]], np.int32)
    cv2.polylines(truth, [points], False, 1, 5)
    shade = np.linspace(110, 190, 256)[None, :] * np.ones((256, 1))
    noise = np.random.default_rng(0).normal(0, 8, truth.shape)
    gray = np.clip(shade + noise - 60 * truth, 0, 255).astype(np.uint8)
    return np.dstack([gray] * 3), truth


def test_frequency_all_pass_is_exact():
    """A huge cutoff returns the input unchanged, for even and odd sizes."""
    x = np.random.default_rng(1).integers(0, 256, (63, 64), np.uint8)
    assert np.array_equal(frequency_filter(x, 1e7), x)


def test_frequency_gaussian_equals_spatial_gaussian():
    """The frequency Gaussian matches a spatial one with sigma = N / (2 pi D0)."""
    x = np.random.default_rng(2).integers(0, 256, (128, 128)).astype(float)
    ours = frequency_filter(x, 15, as_uint8=False)
    spatial = ndi.gaussian_filter(x, equivalent_sigma(128, 15), mode="wrap", truncate=8)
    assert np.abs(ours - spatial).max() < 0.01


def test_low_plus_high_pass_is_the_image():
    """Low-pass and high-pass outputs add up to the input."""
    x = np.random.default_rng(3).integers(0, 256, (64, 64), np.uint8)
    for kind in ("ideal", "butterworth", "gaussian"):
        total = sum(frequency_filter(x, 10, kind, band, as_uint8=False)
                    for band in ("low", "high"))
        assert np.allclose(total, x, atol=1e-3)


def test_degradation_is_seeded():
    """Same seed, same noise; another seed, other noise."""
    x = np.full((32, 32), 128, np.uint8)
    for noise in NOISE_TYPES:
        assert np.array_equal(degrade_image(x, noise, 0.05, 1),
                              degrade_image(x, noise, 0.05, 1))
        assert not np.array_equal(degrade_image(x, noise, 0.05, 1),
                                  degrade_image(x, noise, 0.05, 2))


def test_restoration_filters():
    """Every filter keeps a constant image; midpoint and trimming give known values."""
    flat = np.full((9, 9), 77, np.uint8)
    for name, function in restoration_bank().items():
        assert np.array_equal(function(flat), flat), name
    spot = np.full((5, 5), 100, np.uint8)
    spot[2, 2] = 200
    assert order_statistic_filter(spot, 3, "midpoint")[2, 2] == 150
    assert order_statistic_filter(spot, 3, "alpha_trimmed")[2, 2] == 100
    assert order_statistic_filter(spot, 3, "max")[1, 1] == 200


def test_black_image_has_no_warnings():
    """Blank input runs through every pipeline without a warning or a detection."""
    black = np.zeros((64, 64, 3), np.uint8)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert log_transform(black[..., 0]).max() == 0
        result = run_config(black, load_config("C"))
    assert result["measurement"]["decision"] == "none"


def test_line_masks_prefer_lines_over_blobs():
    """A line scores higher than a disc of the same brightness."""
    image = np.zeros((101, 101), np.float32)
    image[20, 10:90] = 1
    image[19:22, 10:90] = 1
    cv2.circle(image, (50, 70), 12, 1, -1)
    response = line_response(image)
    assert response[20, 50] > 1.5 * response[70, 50]


def test_edge_detectors_find_a_step():
    """Every derivative detector is strongest near a vertical step."""
    step = np.zeros((20, 20), np.uint8)
    step[:, 10:] = 200
    for name in ("roberts", "prewitt", "sobel", "laplacian", "log"):
        assert abs(int(edge_magnitude(step, name)[10].argmax()) - 9.5) <= 1.5, name


def test_hole_area_limit():
    """Small holes are filled and large ones are left open."""
    mask = np.ones((30, 30), np.uint8)
    mask[3:5, 3:5] = 0
    mask[10:25, 10:25] = 0
    filled = fill_holes(mask, max_area=10)
    assert filled[3:5, 3:5].all() and not filled[10:25, 10:25].any()


def test_decision_rule():
    """The severity limits are applied in order."""
    assert [severity(v) for v in (0, 0.01, 0.02, 0.05)] == [
        "none", "minor", "moderate", "severe"]


def test_pipelines_on_drawn_crack(crack):
    """All pipelines return valid masks and the final one beats both baselines."""
    rgb, truth = crack
    for name, function in PIPELINES.items():
        mask = function(rgb)["mask"]
        assert mask.shape == truth.shape and mask.dtype == np.uint8, name
        assert set(np.unique(mask)) <= {0, 1}, name
    final = iou(truth, PIPELINES["C"](rgb)["mask"])
    assert final > 0.6
    assert final > max(iou(truth, trivial_baseline(rgb)), iou(truth, simple_baseline(rgb)))


def test_stage_types(crack):
    """Types and ranges between stages are the documented ones."""
    result = run_config(crack[0], load_config("C"))
    for name in ("gray", "enhanced", "smoothed"):
        assert result[name].dtype == np.uint8, name
    for name in ("darkness", "response"):
        assert result[name].dtype == np.float32, name
    assert set(result["seconds"]) >= {"gray", "response", "selected", "refined",
                                      "measurement"}


def test_config_controls_the_pipeline(crack):
    """Changing the configuration changes the result, so the file is really used."""
    config = load_config("C")
    strict = with_changes(config, {"threshold.high": 1e6})
    assert run_config(crack[0], strict)["mask"].sum() == 0
    assert config["threshold"]["high"] != 1e6


def test_every_experiment_runs(crack):
    """Every planned configuration executes."""
    for _, _, label, changes in study_plan():
        run_config(crack[0], with_changes(load_config("C"), changes))


def test_command_line_on_a_large_image(crack, tmp_path):
    """The entry point accepts a large raw file and writes a full-size mask."""
    big = cv2.resize(crack[0], (900, 700))
    cv2.imwrite(str(tmp_path / "raw.png"), big)
    run = subprocess.run([sys.executable, str(ROOT / "run_pipeline.py"),
                          str(tmp_path / "raw.png"), "--output", str(tmp_path / "m.png"),
                          "--stages", str(tmp_path / "stages")],
                         capture_output=True, text=True, cwd=tmp_path)
    assert run.returncode == 0, run.stderr
    assert "Decision" in run.stdout
    assert cv2.imread(str(tmp_path / "m.png"), 0).shape == (700, 900)
    assert (tmp_path / "stages" / "response.png").exists()


def test_missing_file_raises():
    """A missing image gives a clear error."""
    with pytest.raises(FileNotFoundError):
        run_pipeline("no_such_file.jpg")


@pytest.mark.skipif(not IMAGE_DIR.exists(), reason="dataset not downloaded")
def test_dataset_split():
    """303 development and 76 test pairs with no overlap."""
    development, test = recommended_split(discover_pairs())
    assert len(development) == 303 and len(test) == 76
    assert not {p[0] for p in development} & {p[0] for p in test}
    assert to_gray(np.zeros((2, 2, 3), np.uint8)).shape == (2, 2)
