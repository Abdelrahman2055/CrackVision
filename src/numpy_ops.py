"""Transparent NumPy implementations required for the CSE281 defense.

Each function is compared with OpenCV, SciPy or scikit-image in src/verify_numpy.py.
Border rules follow the library function it is compared with:
  reflect -> np.pad "reflect"  = cv2.BORDER_REFLECT_101  (dcb|abcd|cba)
  edge    -> np.pad "edge"     = cv2.BORDER_REPLICATE    (aaa|abcd|ddd)
  zero    -> np.pad "constant" = cv2.BORDER_CONSTANT     (000|abcd|000)
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

PAD_MODES = {"reflect": "reflect", "edge": "edge", "zero": "constant"}


def output_size(n, f, p=0, s=1):
    """Return the filter output size (N - F + 2P) / S + 1."""
    return (n - f + 2 * p) // s + 1


def _windows(image, height, width, padding):
    """Return every height x width neighbourhood of a padded 2-D image."""
    if padding not in PAD_MODES:
        raise ValueError(f"padding must be one of {sorted(PAD_MODES)}")
    ph, pw = height // 2, width // 2
    padded = np.pad(image, ((ph, ph), (pw, pw)), mode=PAD_MODES[padding])
    return sliding_window_view(padded, (height, width))


# ---- Work package 1: loading and metrics ------------------------------------------------
def rgb_to_gray_numpy(rgb):
    """Weighted RGB sum, rounded to uint8."""
    weights = np.array([0.299, 0.587, 0.114])
    return np.rint(np.asarray(rgb, np.float64) @ weights).astype(np.uint8)


def fixed_threshold_numpy(gray, threshold=127):
    """Return 1 where the pixel is at or below the threshold (dark = crack)."""
    return (np.asarray(gray) <= threshold).astype(np.uint8)


# ---- Work package 2: enhancement --------------------------------------------------------
def convolution_2d_numpy(image, kernel, padding="reflect"):
    """2-D single-channel convolution (kernel flipped) with explicit padding."""
    x, k = np.asarray(image, np.float32), np.asarray(kernel, np.float32)
    if x.ndim != 2 or k.ndim != 2:
        raise ValueError("2-D arrays are required.")
    return np.einsum("ijkl,kl->ij", _windows(x, *k.shape, padding), np.flip(k))


def mean_filter_numpy(image, ksize=3, padding="zero"):
    """Box filter; output is uint8."""
    kernel = np.ones((ksize, ksize), np.float32) / (ksize * ksize)
    out = convolution_2d_numpy(image, kernel, padding)
    return np.rint(np.clip(out, 0, 255)).astype(np.uint8)


def histogram_equalize_numpy(gray):
    """Map each level through the normalized cumulative histogram."""
    x = np.asarray(gray, np.uint8)
    hist = np.bincount(x.ravel(), minlength=256)
    cdf = np.cumsum(hist)
    first = hist[np.flatnonzero(hist)[0]]
    if x.size == first:
        return x.copy()
    table = (cdf - first) * (255.0 / (x.size - first))
    return np.rint(np.clip(table, 0, 255)).astype(np.uint8)[x]


# ---- Work package 3: restoration and frequency ------------------------------------------
def median_filter_numpy(image, ksize=3):
    """Median of each neighbourhood; replicated border like cv2.medianBlur."""
    x = np.asarray(image, np.uint8)
    return np.median(_windows(x, ksize, ksize, "edge"), axis=(2, 3)).astype(np.uint8)


def alpha_trimmed_numpy(image, ksize=3, trim=2):
    """Mean after dropping the trim/2 lowest and highest values of each window."""
    x = np.asarray(image, np.float64)
    flat = np.sort(_windows(x, ksize, ksize, "edge").reshape(*x.shape, -1), axis=-1)
    half = trim // 2
    return flat[..., half:ksize * ksize - half].mean(axis=-1)


def dft2_numpy(image):
    """2-D DFT as two matrix products, F = W_M f W_N (no FFT)."""
    x = np.asarray(image, np.complex128)

    def basis(n):
        """DFT matrix of size n x n."""
        k = np.arange(n)
        return np.exp(-2j * np.pi * np.outer(k, k) / n)

    return basis(x.shape[0]) @ x @ basis(x.shape[1])


def butterworth_lowpass_numpy(image, cutoff=30, order=2):
    """Butterworth low-pass H = 1 / (1 + (D / D0)^(2n)) applied to the DFT."""
    x = np.asarray(image, np.float64)
    u = np.fft.fftfreq(x.shape[0]) * x.shape[0]
    v = np.fft.fftfreq(x.shape[1]) * x.shape[1]
    distance = np.hypot(u[:, None], v[None, :])
    transfer = 1.0 / (1.0 + (distance / cutoff) ** (2 * order))
    return np.fft.ifft2(np.fft.fft2(x) * transfer).real


# ---- Work package 4: segmentation -------------------------------------------------------
def sobel_magnitude_numpy(gray):
    """Gradient magnitude sqrt(gx^2 + gy^2) with 3x3 Sobel masks, reflected border."""
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
    # convolution flips the mask, which only changes the sign of gx and gy
    gx = convolution_2d_numpy(gray, kx)
    gy = convolution_2d_numpy(gray, kx.T)
    return np.sqrt(gx ** 2 + gy ** 2)


def otsu_threshold_numpy(gray):
    """Return the Otsu threshold and the dark-pixel mask (x <= threshold)."""
    x = np.asarray(gray, np.uint8)
    prob = np.bincount(x.ravel(), minlength=256) / x.size
    omega, mu = np.cumsum(prob), np.cumsum(prob * np.arange(256))
    denom = omega * (1 - omega)
    valid = denom > 1e-12
    score = np.zeros(256)
    score[valid] = (mu[-1] * omega[valid] - mu[valid]) ** 2 / denom[valid]
    threshold = int(np.argmax(score))
    return threshold, (x <= threshold).astype(np.uint8)


def hysteresis_numpy(response, low, high):
    """Keep weak pixels (> low) that connect through 8-neighbours to strong ones (> high)."""
    weak = np.asarray(response) > low
    current = np.asarray(response) > high
    while True:
        grown = dilate_numpy(current, np.ones((3, 3), np.uint8)).astype(bool) & weak
        if np.array_equal(grown, current):
            return current.astype(np.uint8)
        current = grown


# ---- Work package 5: morphology and measurement -----------------------------------------
def dilate_numpy(mask, element):
    """Binary dilation: 1 if any element pixel hits the object (outside counts as 0)."""
    x, b = np.asarray(mask).astype(bool), np.asarray(element).astype(bool)
    return (_windows(x, *b.shape, "zero") & b).any(axis=(2, 3)).astype(np.uint8)


def erode_numpy(mask, element):
    """Binary erosion: 1 if every element pixel is inside (outside counts as 1)."""
    return 1 - dilate_numpy(1 - np.asarray(mask).astype(np.uint8), element)


def fill_holes_numpy(mask):
    """Flood the background from the image border; unreached background is a hole."""
    background = ~np.asarray(mask).astype(bool)
    reached = np.zeros_like(background)
    reached[[0, -1], :] = background[[0, -1], :]
    reached[:, [0, -1]] |= background[:, [0, -1]]
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
    while True:
        grown = dilate_numpy(reached, cross).astype(bool) & background
        if np.array_equal(grown, reached):
            return (~reached).astype(np.uint8)
        reached = grown


def label_components_numpy(mask):
    """Label 8-connected objects by flood fill; return (count, label image)."""
    x = np.asarray(mask).astype(bool)
    labels, count = np.zeros(x.shape, np.int32), 0
    for start in zip(*np.nonzero(x)):
        if labels[start]:
            continue
        count += 1
        labels[start], stack = count, [start]
        while stack:
            row, col = stack.pop()
            for r in range(max(row - 1, 0), min(row + 2, x.shape[0])):
                for c in range(max(col - 1, 0), min(col + 2, x.shape[1])):
                    if x[r, c] and not labels[r, c]:
                        labels[r, c] = count
                        stack.append((r, c))
    return count, labels
