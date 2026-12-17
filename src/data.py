"""Dataset discovery, the single image loader, splitting and controlled degradation."""
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = PROJECT_ROOT / "data" / "raw" / "Segmentation" / "Image"
MASK_DIR = PROJECT_ROOT / "data" / "raw" / "Segmentation" / "Masks"
NOISE_TYPES = ("gaussian", "salt_pepper", "speckle", "poisson")


def discover_pairs(image_dir=IMAGE_DIR, mask_dir=MASK_DIR):
    """Return sorted (id, image path, mask path) tuples; fail on any unpaired file."""
    image_dir, mask_dir = Path(image_dir), Path(mask_dir)
    images = {p.stem: p for p in image_dir.glob("*.jpg")}
    masks = {p.stem: p for p in mask_dir.glob("*.jpg")}
    if not images:
        raise FileNotFoundError(
            f"No images in {image_dir}. Run: python data/download_dataset.py")
    missing_masks = sorted(set(images) - set(masks))
    missing_images = sorted(set(masks) - set(images))
    if missing_masks or missing_images:
        raise ValueError(f"Unpaired files: missing masks={missing_masks[:5]}, "
                         f"missing images={missing_images[:5]}")
    return [(key, images[key], masks[key]) for key in sorted(images)]


def load_image(image_path):
    """Read any image file as RGB uint8 in [0, 255]. The only image reader in the project."""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read {image_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def to_gray(rgb):
    """Convert RGB uint8 to grayscale uint8 (0.299 R + 0.587 G + 0.114 B)."""
    return cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2GRAY)


def load_pair(image_path, mask_path, mask_threshold=127):
    """Return an RGB uint8 image and its binary uint8 mask (0/1)."""
    rgb = load_image(image_path)
    raw_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if raw_mask is None:
        raise FileNotFoundError(f"Could not read {mask_path}")
    if rgb.shape[:2] != raw_mask.shape:
        raise ValueError("Image and mask dimensions do not match.")
    return rgb, (raw_mask > mask_threshold).astype(np.uint8)


def recommended_split(pairs):
    """Split by the dataset README identifiers: 001-303 development, 304-379 test."""
    development, test = [], []
    for pair in pairs:
        number = int(pair[0].split("_")[-1])
        (development if number <= 303 else test).append(pair)
    if len(development) != 303 or len(test) != 76:
        raise ValueError("Expected Concrete400 IDs image_001..image_379.")
    return development, test


def degrade_image(image, noise_type="gaussian", level=0.02, seed=42):
    """Add noise of a known type and level to a uint8 image with a fixed seed.

    level is the standard deviation on a 0-1 scale for gaussian and speckle, the fraction
    of corrupted pixels for salt_pepper, and 1 / (photons at white) for poisson.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(image, np.float32) / 255.0
    if noise_type == "gaussian":
        y = x + rng.normal(0, level, x.shape)
    elif noise_type == "salt_pepper":
        y = x.copy()
        rnd = rng.random(x.shape[:2])
        y[rnd < level / 2] = 0
        y[rnd > 1 - level / 2] = 1
    elif noise_type == "speckle":
        y = x + x * rng.normal(0, level, x.shape)
    elif noise_type == "poisson":
        scale = max(1, int(1 / max(level, 1e-4)))
        y = rng.poisson(x * scale) / scale
    else:
        raise ValueError(f"Unsupported noise type: {noise_type}")
    return np.rint(np.clip(y * 255, 0, 255)).astype(np.uint8)
