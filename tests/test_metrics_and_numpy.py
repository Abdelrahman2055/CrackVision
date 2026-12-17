"""Hand-worked metric checks and NumPy-versus-OpenCV checks (no dataset needed)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import numpy_ops as ops  # noqa: E402
from src.metrics import absolute_count_error, dice, iou, mse, precision_recall, psnr  # noqa
from src.verify_numpy import hand_examples, library_comparisons  # noqa: E402

RNG = np.random.default_rng(0)
BLOCKS = cv2.resize(RNG.integers(0, 256, (12, 12), np.uint8), (96, 96),
                    interpolation=cv2.INTER_CUBIC)
COLOR = np.dstack([BLOCKS, np.roll(BLOCKS, 7, 0), np.roll(BLOCKS, 11, 1)])


def test_metrics_hand_calculation():
    """MSE, PSNR and IoU on 2x2 arrays."""
    a = np.array([[0, 0], [255, 255]], np.uint8)
    b = np.array([[0, 255], [255, 255]], np.uint8)
    assert mse(a, b) == 255 ** 2 / 4
    assert round(psnr(a, b), 4) == 6.0206
    assert psnr(a, a) == float("inf")
    x, y = np.array([[1, 0], [0, 1]]), np.array([[1, 1], [0, 1]])
    assert abs(iou(x, y) - 2 / 3) < 1e-12
    assert abs(dice(x, y) - 4 / 5) < 1e-12
    assert precision_recall(x, y) == (2 / 3, 1.0)


def test_metric_edge_cases():
    """Empty masks agree perfectly; shape mismatches raise."""
    empty = np.zeros((4, 4), np.uint8)
    assert iou(empty, empty) == 1.0
    assert iou(empty, 1 - empty) == 0.0
    assert absolute_count_error(np.eye(4), np.array([[1, 0, 0, 1]] * 4)) == 1
    with pytest.raises(ValueError):
        iou(empty, np.zeros((3, 3)))


def test_numpy_mean_matches_opencv_constant_border():
    """Mean filter: exact match with a zero border."""
    patch = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]], np.uint8)
    reference = cv2.blur(patch, (3, 3), borderType=cv2.BORDER_CONSTANT)
    assert np.array_equal(ops.mean_filter_numpy(patch, 3), reference)


def test_numpy_otsu_matches_opencv_mask():
    """Otsu: same mask as OpenCV on a 3x4 patch."""
    patch = np.array([[0, 0, 10, 10], [0, 10, 200, 200], [10, 200, 220, 255]], np.uint8)
    threshold, mask = ops.otsu_threshold_numpy(patch)
    reference, inverse = cv2.threshold(patch, 0, 255,
                                       cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    assert threshold == reference
    assert np.array_equal(mask, (inverse > 0).astype(np.uint8))


@pytest.mark.parametrize("case", hand_examples(), ids=lambda c: c[0])
def test_hand_worked_example(case):
    """Every operation prints the value worked out by hand."""
    _, _, from_code, by_hand = case
    assert float(from_code) == pytest.approx(float(by_hand))


@pytest.mark.parametrize("case", library_comparisons(BLOCKS, COLOR), ids=lambda c: c[0])
def test_matches_library(case):
    """Every NumPy operation matches its library function within its tolerance."""
    _, _, _, ours, theirs, tolerance = case
    assert np.abs(np.asarray(ours, complex) - np.asarray(theirs, complex)).max() <= tolerance
