"""Compare every NumPy implementation with its library function and a hand-worked example.

Run: python -m src.verify_numpy
"""
import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.filters import butterworth

from . import numpy_ops as ops
from .data import PROJECT_ROOT, discover_pairs, load_image, to_gray
from .metrics import iou, mse, psnr
from .segmentation import hysteresis_threshold

PATCH = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]], np.uint8)
BITS = np.array([[0, 0, 0, 0, 0], [0, 1, 1, 1, 0], [0, 1, 0, 1, 0],
                 [0, 1, 1, 1, 0], [0, 0, 0, 0, 0]], np.uint8)
CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)


def hand_examples():
    """Return (name, working, value from the code, value worked by hand) tuples."""
    impulse = PATCH.copy()
    impulse[1, 1] = 255
    levels = np.array([[0, 0, 1], [1, 1, 2], [2, 3, 3]], np.uint8)
    two = np.array([[10, 10, 10], [10, 200, 200], [200, 200, 200]], np.uint8)
    weak = np.array([[9, 5, 5, 0, 5]], np.float32)
    ones = np.ones((3, 3), np.uint8)
    a = np.array([[0, 0], [255, 255]], np.uint8)
    b = np.array([[0, 255], [255, 255]], np.uint8)
    ident = np.zeros((3, 3), np.float32)
    ident[0, 1], ident[2, 1] = 1, -1
    wave = np.array([[1, 2], [3, 4]], float)
    return [
        ("output size", "(5 - 3 + 2*1)/1 + 1 = 5", ops.output_size(5, 3, 1, 1), 5),
        ("rgb_to_gray", "0.299*100 + 0.587*200 + 0.114*50 = 153.0",
         ops.rgb_to_gray_numpy(np.array([[[100, 200, 50]]]))[0, 0], 153),
        ("fixed_threshold", "levels 10..90, T = 45: four pixels are at or below 45",
         ops.fixed_threshold_numpy(PATCH, 45).sum(), 4),
        ("convolution_2d", "flipped mask: centre = -20 + 80 = 60",
         ops.convolution_2d_numpy(PATCH, ident, "zero")[1, 1], 60),
        ("mean_filter", "(10+20+...+90)/9 = 450/9 = 50",
         ops.mean_filter_numpy(PATCH)[1, 1], 50),
        ("histogram_equalize", "counts 2,3,2,2; level 1 -> (5-2)*255/(9-2) = 109.3",
         ops.histogram_equalize_numpy(levels)[0, 2], 109),
        ("median_filter", "sorted 10,20,30,40,[60],70,80,90,255",
         ops.median_filter_numpy(impulse)[1, 1], 60),
        ("alpha_trimmed", "drop 10 and 255: (20+30+40+60+70+80+90)/7 = 55.714",
         round(float(ops.alpha_trimmed_numpy(impulse)[1, 1]), 3), 55.714),
        ("dft2", "F(0,0) = 1+2+3+4 = 10", ops.dft2_numpy(wave)[0, 0].real, 10),
        ("butterworth_lowpass", "constant image: only D = 0, H(0) = 1, value stays 50",
         round(float(ops.butterworth_lowpass_numpy(np.full((5, 5), 50))[2, 2]), 6), 50),
        ("sobel_magnitude", "gx = 80, gy = 240: sqrt(80^2 + 240^2) = 252.98",
         round(float(ops.sobel_magnitude_numpy(PATCH)[1, 1]), 2), 252.98),
        ("otsu_threshold", "levels 10 (x4) and 200 (x5): first best split is T = 10",
         ops.otsu_threshold_numpy(two)[0], 10),
        ("hysteresis", "low 4, high 8: 9,5,5 linked to 9; last 5 is isolated",
         ops.hysteresis_numpy(weak, 4, 8).sum(), 3),
        ("dilation", "3x3 ring dilated by a 3x3 square covers all 25 pixels",
         ops.dilate_numpy(BITS, ones).sum(), 25),
        ("erosion", "filled 3x3 square eroded by a 3x3 square leaves its centre",
         ops.erode_numpy(ops.fill_holes_numpy(BITS), ones).sum(), 1),
        ("fill_holes", "ring of 8 pixels plus its 1-pixel hole = 9",
         ops.fill_holes_numpy(BITS).sum(), 9),
        ("label_components", "two pixels that do not touch = 2 objects",
         ops.label_components_numpy(np.array([[1, 0, 0], [0, 0, 0], [0, 0, 1]]))[0], 2),
        ("mse", "one of four pixels differs by 255: 255^2/4 = 16256.25", mse(a, b), 16256.25),
        ("psnr", "10 log10(255^2 / (255^2/4)) = 10 log10 4 = 6.0206",
         round(psnr(a, b), 4), 6.0206),
        ("iou", "intersection 2, union 3: 2/3 = 0.6667",
         round(iou([[1, 0], [0, 1]], [[1, 1], [0, 1]]), 4), 0.6667),
    ]


def library_comparisons(gray, rgb):
    """Return (name, library, border, NumPy result, library result, tolerance) tuples."""
    g, f32 = gray, gray.astype(np.float32)
    kernel = np.array([[1, 2, 0], [0, 3, 1], [2, 0, 1]], np.float32) / 10
    mask = (g < np.percentile(g, 30)).astype(np.uint8)
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    gx = cv2.Sobel(f32, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.Sobel(f32, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    sort = np.sort(np.stack([np.roll(np.pad(f32, 1, mode="edge"), s, (0, 1))[1:-1, 1:-1]
                             for s in [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]]), 0)
    otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    n_cv, lab_cv = cv2.connectedComponents(mask, connectivity=8)
    n_np, lab_np = ops.label_components_numpy(mask)
    pairs = len(np.unique(lab_cv.astype(np.int64) * (n_np + 1) + lab_np))
    size = g.shape[0]
    return [
        ("rgb_to_gray", "cv2.cvtColor", "none", ops.rgb_to_gray_numpy(rgb), to_gray(rgb), 1),
        ("fixed_threshold", "cv2.threshold", "none", ops.fixed_threshold_numpy(g),
         cv2.threshold(g, 127, 1, cv2.THRESH_BINARY_INV)[1], 0),
        ("convolution_2d", "cv2.filter2D", "reflect 101", ops.convolution_2d_numpy(g, kernel),
         cv2.filter2D(f32, -1, np.flip(kernel), borderType=cv2.BORDER_REFLECT_101), 1e-3),
        ("mean_filter", "cv2.blur", "zero", ops.mean_filter_numpy(g),
         cv2.blur(g, (3, 3), borderType=cv2.BORDER_CONSTANT), 0),
        ("histogram_equalize", "cv2.equalizeHist", "none", ops.histogram_equalize_numpy(g),
         cv2.equalizeHist(g), 0),
        ("median_filter", "cv2.medianBlur", "replicate", ops.median_filter_numpy(g, 5),
         cv2.medianBlur(g, 5), 0),
        ("alpha_trimmed", "np.sort of shifted copies", "replicate",
         ops.alpha_trimmed_numpy(g), sort[1:-1].mean(0), 1e-3),
        ("dft2", "np.fft.fft2", "periodic", ops.dft2_numpy(g), np.fft.fft2(g), 1e-4),
        ("butterworth_lowpass", "skimage.filters.butterworth", "periodic",
         ops.butterworth_lowpass_numpy(g, 20, 2),
         butterworth(g.astype(float), 20 / size, False, 2, squared_butterworth=True), 1e-6),
        ("sobel_magnitude", "cv2.Sobel", "reflect 101", ops.sobel_magnitude_numpy(g),
         cv2.magnitude(gx, gy), 1e-2),
        ("otsu_threshold", "cv2.threshold OTSU", "none", ops.otsu_threshold_numpy(g)[0],
         otsu, 0),
        ("hysteresis", "cv2.connectedComponents (8)", "none",
         ops.hysteresis_numpy(255 - f32, 140, 170),
         hysteresis_threshold(255 - f32, 140, 170), 0),
        ("dilation", "cv2.dilate", "outside = 0", ops.dilate_numpy(mask, ellipse),
         cv2.dilate(mask, ellipse), 0),
        ("erosion", "cv2.erode", "outside = 1", ops.erode_numpy(mask, ellipse),
         cv2.erode(mask, ellipse), 0),
        ("fill_holes", "scipy binary_fill_holes", "outside = 0", ops.fill_holes_numpy(mask),
         ndi.binary_fill_holes(mask), 0),
        ("label_components", "cv2.connectedComponents", "none",
         np.array([n_np + 1, pairs]), np.array([n_cv, n_cv]), 0),
    ]


def run_verification(verbose=True):
    """Run all checks and return one table; max_abs_diff is on a real 128x128 crop."""
    rgb = load_image(discover_pairs()[20][1])[200:328, 200:328]
    hand = {name: (working, code, value) for name, working, code, value in hand_examples()}
    rows = []
    for name, library, border, ours, theirs, tolerance in library_comparisons(
            to_gray(rgb), rgb):
        a, b = np.asarray(ours), np.asarray(theirs)
        wide = np.complex128 if np.iscomplexobj(a) else np.float64
        difference = float(np.abs(a.astype(wide) - b.astype(wide)).max())
        rows.append({"operation": name, "library": library, "border": border,
                     "max_abs_diff": difference, "tolerance": tolerance,
                     "exact": bool(np.array_equal(a, b)), "library_ok":
                     difference <= tolerance})
    table = pd.DataFrame(rows).set_index("operation")
    for name, (working, code, value) in hand.items():
        table.loc[name, ["hand_working", "hand_value", "code_value"]] = [
            working, float(value), float(code)]
    table["hand_ok"] = np.isclose(table.hand_value.astype(float),
                                  table.code_value.astype(float))
    table = table.reset_index()
    if verbose:
        print(table[["operation", "library", "border", "max_abs_diff", "exact",
                     "hand_value", "code_value", "hand_ok"]].to_string(index=False))
    return table


def main():
    """Save the verification table and fail loudly if anything does not match."""
    table = run_verification()
    path = PROJECT_ROOT / "experiments" / "logs" / "numpy_verification.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    passed = table.library_ok.ne(False) & table.hand_ok
    print(f"{int(passed.sum())} of {len(table)} operations verified")
    if not passed.all():
        raise SystemExit("NumPy verification failed")


if __name__ == "__main__":
    main()
