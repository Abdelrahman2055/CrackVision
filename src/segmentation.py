"""Edge, line and threshold-based crack segmentation (classical methods only).

Derivative and line masks use BORDER_REFLECT_101. Every detector returns a response that is
large on crack pixels.
"""
from functools import lru_cache

import cv2
import numpy as np

from .enhancement import BORDER
from .numpy_ops import otsu_threshold_numpy

numpy_otsu = otsu_threshold_numpy  # kept: earlier public name


def threshold_segment(gray, method="otsu", block_size=35, offset=5):
    """Threshold a grayscale image; dark pixels become 1 (crack)."""
    x = np.asarray(gray, np.uint8)
    if method == "fixed":
        return (x < 127).astype(np.uint8)
    if method == "otsu":
        _, binary = cv2.threshold(x, 0, 255,
                                  cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return (binary > 0).astype(np.uint8)
    if method == "adaptive":
        binary = cv2.adaptiveThreshold(
            x, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, block_size, offset)
        return (binary > 0).astype(np.uint8)
    raise ValueError(f"Unknown threshold method: {method}")


def edge_magnitude(gray, method="sobel"):
    """Roberts, Prewitt or Sobel gradient magnitude, or absolute Laplacian / LoG."""
    x = np.asarray(gray, np.float32)
    masks = {
        "roberts": ([[1, 0], [0, -1]], [[0, 1], [-1, 0]]),
        "prewitt": ([[-1, 0, 1]] * 3, [[-1] * 3, [0] * 3, [1] * 3]),
        "sobel": ([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                  [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]),
    }
    if method in masks:
        gx, gy = (cv2.filter2D(x, cv2.CV_32F, np.array(k, np.float32), borderType=BORDER)
                  for k in masks[method])
        return cv2.magnitude(gx, gy)
    if method == "laplacian":
        return np.abs(cv2.Laplacian(x, cv2.CV_32F, ksize=3, borderType=BORDER))
    if method == "log":
        smooth = cv2.GaussianBlur(x, (0, 0), 1.4, borderType=BORDER)
        return np.abs(cv2.Laplacian(smooth, cv2.CV_32F, ksize=3, borderType=BORDER))
    raise ValueError(f"Unknown edge method: {method}")


@lru_cache(maxsize=32)
def line_masks(sigma, length, orientations=12):
    """Return zero-sum oriented line masks, one per angle over 180 degrees.

    Across the line each mask is a negated second derivative of a Gaussian (width sigma);
    along the line it is a Gaussian of standard deviation length.
    """
    half = int(np.ceil(max(3 * sigma, 1.5 * length)))
    y, x = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float32)
    masks = []
    for k in range(orientations):
        angle = np.pi * k / orientations
        along = x * np.cos(angle) + y * np.sin(angle)
        across = -x * np.sin(angle) + y * np.cos(angle)
        mask = (1 - across ** 2 / sigma ** 2) * np.exp(
            -across ** 2 / (2 * sigma ** 2) - along ** 2 / (2 * length ** 2))
        mask -= mask.mean()
        masks.append((2 * mask / np.abs(mask).sum()).astype(np.float32))
    return tuple(masks)


def line_response(image, sigmas=(2, 4), length=6, orientations=12):
    """Largest response over all scales and orientations; bright lines score high."""
    x = np.asarray(image, np.float32)
    best = np.full(x.shape, -np.inf, np.float32)
    for sigma in sigmas:
        for mask in line_masks(sigma, length, orientations):
            np.maximum(best, cv2.filter2D(x, cv2.CV_32F, mask, borderType=BORDER), out=best)
    return best


def robust_normalize(response, floor=0.15):
    """Divide by 1.4826 MAD, so thresholds are in units of the texture noise."""
    r = np.asarray(response, np.float32)
    return r / (1.4826 * float(np.median(np.abs(r - np.median(r)))) + floor)


def hysteresis_threshold(response, low, high):
    """Edge linking: keep weak pixels that are 8-connected to a strong pixel."""
    weak = (np.asarray(response) > low).astype(np.uint8)
    count, labels = cv2.connectedComponents(weak, connectivity=8)
    keep = np.zeros(count, np.uint8)
    keep[np.unique(labels[np.asarray(response) > high])] = 1
    keep[0] = 0
    return keep[labels]


def threshold_response(response, method="hysteresis", low=4.0, high=5.0, block_size=51,
                       offset=10):
    """Binarize a crack response (bright = crack) with one of four methods."""
    if method == "hysteresis":
        return hysteresis_threshold(response, low, high)
    if method == "global":
        return (np.asarray(response) > low).astype(np.uint8)
    x = np.clip(np.asarray(response, np.float32), 0, None)
    if response.dtype != np.uint8:
        x = np.rint(255 * x / max(float(x.max()), 1e-6))
    dark = 255 - x.astype(np.uint8)
    return threshold_segment(dark, method, block_size, offset)
