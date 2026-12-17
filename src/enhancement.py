"""Point transforms, histogram tools, smoothing, sharpening and background flattening.

Linear filters use BORDER_REFLECT_101. cv2.medianBlur always replicates the border.
"""
import cv2
import numpy as np

from .numpy_ops import mean_filter_numpy  # noqa: F401  (kept: public name of this module)

BORDER = cv2.BORDER_REFLECT_101


def _to_uint8(x):
    """Clip to [0, 255], round to nearest and convert to uint8."""
    return np.rint(np.clip(x, 0, 255)).astype(np.uint8)


def negative(image):
    """s = 255 - r: turns dark cracks bright."""
    return 255 - np.asarray(image, np.uint8)


def log_transform(image, c=None):
    """s = c log(1 + r): expands dark levels. c defaults to filling [0, 255]."""
    x = np.asarray(image, np.float32)
    if c is None:
        c = 255 / np.log1p(max(float(x.max()), 1.0))
    return _to_uint8(c * np.log1p(x))


def gamma_transform(image, gamma=0.8):
    """s = 255 (r / 255)^gamma: gamma < 1 brightens, gamma > 1 darkens."""
    x = np.asarray(image, np.float32) / 255.0
    return _to_uint8((x ** gamma) * 255)


def contrast_stretch(image, low=2, high=98):
    """Map the low and high percentiles linearly to 0 and 255."""
    x = np.asarray(image, np.float32)
    lo, hi = np.percentile(x, [low, high])
    if hi <= lo:
        return np.asarray(image, np.uint8).copy()
    return _to_uint8((x - lo) * 255 / (hi - lo))


def histogram_equalize(image):
    """Global histogram equalization."""
    return cv2.equalizeHist(np.asarray(image, np.uint8))


def mean_filter_cv(image, ksize=3, border=cv2.BORDER_CONSTANT):
    """OpenCV box filter; zero border by default to match mean_filter_numpy."""
    return cv2.blur(np.asarray(image, np.uint8), (ksize, ksize), borderType=border)


def gaussian_filter(image, ksize=5, sigma=1.0):
    """Gaussian smoothing; sigma = 0 lets OpenCV derive it from the kernel size."""
    return cv2.GaussianBlur(np.asarray(image, np.uint8), (ksize, ksize),
                            sigmaX=sigma, borderType=BORDER)


def median_filter(image, ksize=3):
    """Median filter: removes impulses and keeps edges."""
    return cv2.medianBlur(np.asarray(image, np.uint8), ksize)


def laplacian_sharpen(image, alpha=0.5):
    """Subtract alpha times the Laplacian to sharpen fine detail."""
    x = np.asarray(image, np.uint8)
    lap = cv2.Laplacian(x, cv2.CV_32F, ksize=3, borderType=BORDER)
    return _to_uint8(x.astype(np.float32) - alpha * lap)


def gradient_sharpen(image, alpha=0.5):
    """Add alpha times the Sobel gradient magnitude to strengthen edges."""
    x = np.asarray(image, np.uint8)
    gx = cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3, borderType=BORDER)
    gy = cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3, borderType=BORDER)
    return _to_uint8(x.astype(np.float32) + alpha * cv2.magnitude(gx, gy))


def estimate_background(gray, ksize=151):
    """Estimate slow illumination: a large median, then a Gaussian of sigma ksize / 6."""
    limit = min(np.asarray(gray).shape[:2])
    ksize = min(ksize, limit if limit % 2 else limit - 1)
    coarse = cv2.medianBlur(np.asarray(gray, np.uint8), ksize)
    return cv2.GaussianBlur(coarse.astype(np.float32), (0, 0), ksize / 6, borderType=BORDER)


def flatten_background(gray, ksize=151):
    """Return background - gray as float32: cracks become positive, shading goes to 0."""
    return estimate_background(gray, ksize) - np.asarray(gray, np.float32)
