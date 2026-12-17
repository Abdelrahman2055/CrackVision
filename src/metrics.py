"""Shared image-quality and segmentation metrics. Every module uses these functions."""
import cv2
import numpy as np


def mse(reference, estimate):
    """Mean squared error between two images of identical shape."""
    a, b = np.asarray(reference, np.float64), np.asarray(estimate, np.float64)
    if a.shape != b.shape:
        raise ValueError("MSE inputs must have identical shapes.")
    return float(np.mean((a - b) ** 2))


def psnr(reference, estimate, data_range=255.0):
    """PSNR = 10 log10(255^2 / MSE) in dB; infinite for identical images."""
    error = mse(reference, estimate)
    return float("inf") if error == 0 else float(10 * np.log10(data_range ** 2 / error))


def _binary_pair(reference, prediction):
    """Return both masks as boolean arrays after checking that their shapes match."""
    a, b = np.asarray(reference).astype(bool), np.asarray(prediction).astype(bool)
    if a.shape != b.shape:
        raise ValueError("Mask inputs must have identical shapes.")
    return a, b


def iou(reference, prediction):
    """IoU = |A and B| / |A or B|; defined as 1 when both masks are empty."""
    a, b = _binary_pair(reference, prediction)
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)


def dice(reference, prediction):
    """Dice = 2 |A and B| / (|A| + |B|); defined as 1 when both masks are empty."""
    a, b = _binary_pair(reference, prediction)
    total = a.sum() + b.sum()
    return 1.0 if total == 0 else float(2 * np.logical_and(a, b).sum() / total)


def precision_recall(reference, prediction):
    """Return (precision, recall) of the crack class; 0 where the ratio is undefined."""
    a, b = _binary_pair(reference, prediction)
    hit = np.logical_and(a, b).sum()
    return (float(hit / b.sum()) if b.any() else 0.0,
            float(hit / a.sum()) if a.any() else 0.0)


def absolute_count_error(reference, prediction, connectivity=8):
    """Absolute difference between the numbers of connected objects in two masks."""
    counts = [cv2.connectedComponents(np.asarray(m, np.uint8), connectivity=connectivity)[0]
              for m in (reference, prediction)]
    return abs(int(counts[0]) - int(counts[1]))
