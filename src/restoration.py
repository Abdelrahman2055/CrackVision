"""Spatial restoration filters and controlled restoration comparisons."""
import cv2
import numpy as np
from scipy import ndimage as ndi

from .enhancement import BORDER
from .metrics import mse, psnr


def mean_type_filter(image, ksize=3, operation="arithmetic", q=1.5):
    """Arithmetic, geometric, harmonic or contraharmonic mean; replicated border."""
    x = np.asarray(image, np.float64)

    def box(values):
        """Mean over the window."""
        return ndi.uniform_filter(values, ksize, mode="nearest")

    if operation == "arithmetic":
        out = box(x)
    elif operation == "geometric":
        out = np.exp(box(np.log(x + 1))) - 1
    elif operation == "harmonic":
        out = 1 / box(1 / (x + 1)) - 1
    elif operation == "contraharmonic":
        out = box((x + 1) ** (q + 1)) / box((x + 1) ** q) - 1
    else:
        raise ValueError(f"Unknown operation: {operation}")
    return np.rint(np.clip(out, 0, 255)).astype(np.uint8)


def order_statistic_filter(image, ksize=3, operation="median", trim=2):
    """Median, min, max, midpoint or alpha-trimmed filter; replicated border."""
    x = np.asarray(image, np.uint8)
    if operation == "median":
        return cv2.medianBlur(x, ksize)
    if operation == "min":
        return ndi.minimum_filter(x, ksize, mode="nearest")
    if operation == "max":
        return ndi.maximum_filter(x, ksize, mode="nearest")
    if operation == "midpoint":
        low = ndi.minimum_filter(x, ksize, mode="nearest").astype(np.float64)
        high = ndi.maximum_filter(x, ksize, mode="nearest").astype(np.float64)
        return np.rint((low + high) / 2).astype(np.uint8)
    if operation == "alpha_trimmed":
        if ksize == 3 and trim == 2:
            # sum minus the extremes equals the trimmed sum, without sorting
            total = ndi.uniform_filter(x.astype(np.float64), 3, mode="nearest") * 9
            low = ndi.minimum_filter(x, 3, mode="nearest")
            high = ndi.maximum_filter(x, 3, mode="nearest")
            return np.rint((total - low - high) / 7).astype(np.uint8)
        from .numpy_ops import alpha_trimmed_numpy
        return np.rint(alpha_trimmed_numpy(x, ksize, trim)).astype(np.uint8)
    raise ValueError(f"Unknown operation: {operation}")


def restoration_bank():
    """Return {name: filter function} for every compared restoration filter."""
    bank = {
        "mean": lambda x: cv2.blur(x, (3, 3), borderType=BORDER),
        "gaussian": lambda x: cv2.GaussianBlur(x, (5, 5), 1.0, borderType=BORDER),
        "median": lambda x: cv2.medianBlur(x, 3),
    }
    for name in ("geometric", "harmonic", "contraharmonic"):
        bank[name] = lambda x, name=name: mean_type_filter(x, 3, name)
    for name in ("min", "max", "midpoint", "alpha_trimmed"):
        bank[name] = lambda x, name=name: order_statistic_filter(x, 3, name)
    return bank


def compare_filters(noisy, clean, names=None):
    """Return image, MSE and PSNR of each restoration filter against the clean image."""
    out = {}
    for name, function in restoration_bank().items():
        if names is None or name in names:
            result = function(np.asarray(noisy, np.uint8))
            out[name] = {"image": result, "mse": mse(clean, result),
                         "psnr": psnr(clean, result)}
    return out
