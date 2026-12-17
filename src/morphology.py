"""Binary morphology, cleanup, object selection, measurement and the decision rule.

OpenCV erosion and dilation ignore pixels outside the image (its default border).
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize


def structuring_element(shape="ellipse", size=3):
    """Return a rect, ellipse or cross structuring element of the given odd size."""
    shapes = {"rect": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE,
              "cross": cv2.MORPH_CROSS}
    if shape not in shapes:
        raise ValueError(f"Unknown structuring element: {shape}")
    return cv2.getStructuringElement(shapes[shape], (size, size))


def erode_mask(mask, shape="ellipse", size=3):
    """Shrink objects by the structuring element."""
    return cv2.erode(np.asarray(mask, np.uint8), structuring_element(shape, size))


def dilate_mask(mask, shape="ellipse", size=3):
    """Grow objects by the structuring element."""
    return cv2.dilate(np.asarray(mask, np.uint8), structuring_element(shape, size))


def opening(mask, shape="ellipse", size=3):
    """Erosion then dilation: removes specks smaller than the element."""
    return cv2.morphologyEx(np.asarray(mask, np.uint8), cv2.MORPH_OPEN,
                            structuring_element(shape, size))


def closing(mask, shape="ellipse", size=3):
    """Dilation then erosion: bridges gaps smaller than the element."""
    return cv2.morphologyEx(np.asarray(mask, np.uint8), cv2.MORPH_CLOSE,
                            structuring_element(shape, size))


def fill_holes(mask, max_area=None):
    """Fill enclosed background regions, optionally only those up to max_area pixels."""
    x = np.asarray(mask, np.uint8)
    holes = ndi.binary_fill_holes(x > 0).astype(np.uint8) - (x > 0)
    if max_area is not None:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
        small = stats[:, cv2.CC_STAT_AREA] <= max_area
        small[0] = False
        holes = small[labels].astype(np.uint8)
    return ((x > 0) | (holes > 0)).astype(np.uint8)


def remove_small_objects(mask, min_area=8):
    """Delete 8-connected objects with fewer than min_area pixels."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.asarray(mask, np.uint8), 8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return keep[labels].astype(np.uint8)


def refine_mask(mask, shape="ellipse", size=3, close_first=True,
                min_area=8, fill_holes=True):
    """Closing and opening (either order), hole filling and small-object removal."""
    x = np.asarray(mask, np.uint8)
    steps = (closing, opening) if close_first else (opening, closing)
    for step in steps:
        x = step(x, shape, size)
    if fill_holes:
        x = ndi.binary_fill_holes(x > 0).astype(np.uint8)
    return remove_small_objects(x, min_area)


def select_objects(mask, response, min_extent=30, score_ratio=0.3):
    """Keep long, strong objects and drop texture blobs.

    extent is the bounding-box diagonal and score = extent x mean response. An object stays
    if extent >= min_extent and its score is at least score_ratio of the best score.
    """
    x = np.asarray(mask, np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(x, connectivity=8)
    if count < 2:
        return np.zeros_like(x)
    extent = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    total = np.bincount(labels.ravel(), np.clip(response, 0, None).ravel(), count)
    score = extent * total / stats[:, cv2.CC_STAT_AREA]
    score[0] = 0
    keep = (extent >= min_extent) & (score >= score_ratio * score.max())
    keep[0] = False
    return keep[labels].astype(np.uint8)


def recover_width(mask, darkness, window=21, ratio=0.5):
    """Grow detected lines to the full crack width.

    Inside a window around each line, add pixels whose darkness (background - gray) exceeds
    ratio x the median darkness of the detected line.
    """
    x = np.asarray(mask, np.uint8)
    if not x.any() or window <= 1:
        return x
    core = float(np.median(darkness[x > 0]))
    near = dilate_mask(x, "ellipse", window) > 0
    return ((near & (darkness > ratio * core)) | (x > 0)).astype(np.uint8)


def severity(area_fraction, thresholds=(0.018, 0.033)):
    """Decision rule: none, minor, moderate or severe, from the crack-area fraction."""
    if area_fraction <= 0:
        return "none"
    if area_fraction < thresholds[0]:
        return "minor"
    return "moderate" if area_fraction < thresholds[1] else "severe"


def measure_mask(mask, thresholds=(0.018, 0.033)):
    """Label objects; return area, count, boxes, length, mean width and the decision."""
    x = (np.asarray(mask) > 0).astype(np.uint8)
    count, _, stats, centroids = cv2.connectedComponentsWithStats(x, connectivity=8)
    objects = []
    for label in range(1, count):
        left, top, width, height, area = (int(v) for v in stats[label])
        objects.append({"label": label, "area_px": area,
                        "bbox_xywh": [left, top, width, height],
                        "centroid_xy": [float(v) for v in centroids[label]]})
    area = int(x.sum())
    length = int(skeletonize(x > 0).sum())
    return {"crack_area_px": area, "crack_area_fraction": float(x.mean()),
            "component_count": len(objects), "crack_length_px": length,
            "mean_width_px": area / length if length else 0.0,
            "decision": severity(float(x.mean()), thresholds), "components": objects}
