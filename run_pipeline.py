"""Command-line entry point: raw image in, crack mask and measurement out."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from src.pipeline import PIPELINES, run_pipeline


def save_stages(result, folder):
    """Save every intermediate image as an 8-bit PNG."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, image in result.items():
        if not isinstance(image, np.ndarray) or name == "input":
            continue
        x = np.clip(image.astype(np.float32), 0, None)
        if image.dtype != np.uint8 or x.max() <= 1:
            x = 255 * x / max(float(x.max()), 1e-6)
        cv2.imwrite(str(folder / f"{name}.png"), np.rint(x).astype(np.uint8))


def main():
    """Parse the arguments, run the pipeline, save the mask and print the measurement."""
    parser = argparse.ArgumentParser(description="Classical concrete crack segmentation")
    parser.add_argument("image", type=Path)
    parser.add_argument("--pipeline", choices=sorted(PIPELINES), default="C")
    parser.add_argument("--output", type=Path, default=Path("output_mask.png"))
    parser.add_argument("--stages", type=Path, help="folder for every intermediate image")
    args = parser.parse_args()
    result = run_pipeline(args.image, args.pipeline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), result["mask"] * 255):
        raise SystemExit(f"Could not write {args.output}")
    if args.stages:
        save_stages(result, args.stages)
    found = result["measurement"]
    print("Saved:", args.output)
    print("Crack pixels:", found["crack_area_px"])
    print(f"Area fraction: {found['crack_area_fraction']:.5f}")
    print("Components:", found["component_count"])
    print(f"Crack length: {found['crack_length_px']} px, "
          f"mean width: {found['mean_width_px']:.1f} px")
    print("Decision:", found["decision"])
    if "seconds" in result:
        print("Time per stage (ms):", {k: round(1000 * v, 1)
                                       for k, v in result["seconds"].items()})


if __name__ == "__main__":
    main()
