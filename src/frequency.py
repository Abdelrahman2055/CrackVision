"""DFT visualization and low/high-pass frequency-domain filters.

The DFT treats the image as periodic, so the border handling of every filter here is wrap.
"""
import numpy as np


def centered_spectrum(gray):
    """Return the centred log-magnitude spectrum 20 log(|F| + 1)."""
    f = np.fft.fftshift(np.fft.fft2(np.asarray(gray, np.float32)))
    return 20 * np.log(np.abs(f) + 1)


def transfer_function(shape, cutoff=30, kind="gaussian", pass_type="low", order=2):
    """Return the centred transfer function H(u, v) with cutoff D0 in DFT samples."""
    u, v = (np.fft.fftshift(np.fft.fftfreq(n)) * n for n in shape)
    distance = np.hypot(u[:, None], v[None, :])
    if kind == "ideal":
        low = (distance <= cutoff).astype(np.float64)
    elif kind == "butterworth":
        low = 1 / (1 + (distance / max(cutoff, 1e-6)) ** (2 * order))
    elif kind == "gaussian":
        low = np.exp(-(distance ** 2) / (2 * cutoff ** 2))
    else:
        raise ValueError("kind must be ideal, butterworth, or gaussian")
    if pass_type not in ("low", "high"):
        raise ValueError("pass_type must be low or high")
    return low if pass_type == "low" else 1 - low


def frequency_filter(gray, cutoff=30, kind="gaussian", pass_type="low", order=2,
                     as_uint8=True):
    """Filter in the frequency domain: DFT, multiply by H, inverse DFT.

    A high-pass result has negative values; use as_uint8=False to keep them.
    """
    x = np.asarray(gray, np.float64)
    transfer = transfer_function(x.shape, cutoff, kind, pass_type, order)
    spectrum = np.fft.fftshift(np.fft.fft2(x))
    restored = np.fft.ifft2(np.fft.ifftshift(spectrum * transfer)).real
    if not as_uint8:
        return restored.astype(np.float32)
    return np.rint(np.clip(restored, 0, 255)).astype(np.uint8)


def equivalent_sigma(size, cutoff):
    """Spatial sigma of a Gaussian low-pass with cutoff D0: size / (2 pi D0)."""
    return size / (2 * np.pi * cutoff)
