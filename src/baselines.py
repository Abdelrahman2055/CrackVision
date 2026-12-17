"""Required trivial and simple segmentation baselines."""
import numpy as np

from .data import to_gray
from .morphology import opening
from .segmentation import threshold_segment


def trivial_baseline(rgb):
    """Fixed global threshold of 127 on the raw grayscale image (dark = crack)."""
    return (to_gray(rgb) < 127).astype(np.uint8)


def simple_baseline(rgb):
    """Otsu threshold followed by one 3x3 opening."""
    return opening(threshold_segment(to_gray(rgb), "otsu"), "ellipse", 3)
