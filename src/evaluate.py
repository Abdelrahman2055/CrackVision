"""Held-out evaluation, per-image results, stage timing and failure analysis.

Run: python -m src.evaluate      (reproduces the final pipeline's test metrics)
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import simple_baseline, trivial_baseline
from .data import PROJECT_ROOT, discover_pairs, load_pair, recommended_split
from .metrics import absolute_count_error, dice, iou, precision_recall
from .morphology import measure_mask
from .pipeline import PIPELINES, load_config

LOG_DIR = PROJECT_ROOT / "experiments" / "logs"
METHODS = {"Trivial (127)": "trivial", "Simple (Otsu + opening)": "simple",
           "Pipeline A": "A", "Pipeline B": "B", "Pipeline C (final)": "C",
           "Pipeline T (v1 threshold 100)": "T"}


def predict(name, rgb):
    """Run a baseline or pipeline by name; return its result dictionary."""
    if name == "trivial":
        return {"mask": trivial_baseline(rgb)}
    if name == "simple":
        return {"mask": simple_baseline(rgb)}
    if name not in PIPELINES:
        raise ValueError("Unknown pipeline.")
    return PIPELINES[name](rgb)


def evaluate_pairs(pairs, pipeline_name="C", limit=None):
    """Score one method on image/mask pairs; return one dictionary per image."""
    rows = []
    for sample_id, image_path, mask_path in pairs[:limit]:
        image, truth = load_pair(image_path, mask_path)
        start = time.perf_counter()
        result = predict(pipeline_name, image)
        elapsed = time.perf_counter() - start
        pred = result["mask"]
        precision, recall = precision_recall(truth, pred)
        rows.append({"image_id": sample_id, "iou": iou(truth, pred),
                     "dice": dice(truth, pred), "precision": precision, "recall": recall,
                     "crack_area_px": int(pred.sum()), "true_area_px": int(truth.sum()),
                     "count_error": absolute_count_error(truth, pred),
                     "processing_seconds": elapsed})
    return rows


def summarize(rows):
    """Return mean, standard deviation, best and worst IoU with their image names."""
    values = np.array([r["iou"] for r in rows], dtype=float)
    if not len(values):
        return {}
    return {"n": len(values), "mean_iou": float(values.mean()),
            "std_iou": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "median_iou": float(np.median(values)),
            "best_iou": float(values.max()), "worst_iou": float(values.min()),
            "best_image": rows[int(values.argmax())]["image_id"],
            "worst_image": rows[int(values.argmin())]["image_id"],
            "mean_precision": float(np.mean([r["precision"] for r in rows])),
            "mean_recall": float(np.mean([r["recall"] for r in rows])),
            "mean_count_error": float(np.mean([r["count_error"] for r in rows])),
            "mean_seconds": float(np.mean([r["processing_seconds"] for r in rows]))}


def write_csv(rows, path):
    """Write a list of dictionaries to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def failure_category(truth, result):
    """Name the failure and the stage responsible for it.

    Recall is measured after edge linking and at the end: if the crack was never found the
    detector failed, and if it was found and then lost the object selection failed.
    """
    precision, recall = precision_recall(truth, result["mask"])
    found = precision_recall(truth, result["binary"])[1]
    kept = precision_recall(truth, result["selected"])[1]
    if recall < 0.5:
        if found - kept > 0.15:
            return "crack found but discarded", "object selection"
        if precision < 0.5:
            return "texture or joint chosen instead of crack", "line detection"
        return "faint or wide crack only partly detected", "line detection"
    if precision < 0.5:
        if precision_recall(truth, result["selected"])[0] >= 0.5:
            return "crack found but drawn too wide", "width recovery"
        return "extra dark lines, joints or stains kept", "object selection"
    return "crack found, width or ends inexact", "width recovery"


def measurement_table(pairs):
    """Run the final pipeline; return measurements, stage seconds and failure rows."""
    limits = tuple(load_config("C")["decision"]["area_fraction_limits"])
    table, seconds, failures = [], [], []
    for sample_id, image_path, mask_path in pairs:
        image, truth = load_pair(image_path, mask_path)
        result = PIPELINES["C"](image)
        found, actual = result["measurement"], measure_mask(truth, limits)
        largest = max(found["components"], key=lambda o: o["area_px"], default=None)
        table.append({
            "image_id": sample_id, "iou": iou(truth, result["mask"]),
            "component_count": found["component_count"],
            "crack_area_px": found["crack_area_px"],
            "true_area_px": actual["crack_area_px"],
            "crack_area_percent": 100 * found["crack_area_fraction"],
            "true_area_percent": 100 * actual["crack_area_fraction"],
            "crack_length_px": found["crack_length_px"],
            "mean_width_px": found["mean_width_px"],
            "largest_bbox_xywh": json.dumps(largest["bbox_xywh"]) if largest else "",
            "decision": found["decision"], "true_decision": actual["decision"]})
        seconds.append(result["seconds"])
        category, stage = failure_category(truth, result)
        precision, recall = precision_recall(truth, result["mask"])
        failures.append({"image_id": sample_id, "iou": table[-1]["iou"],
                         "precision": precision, "recall": recall,
                         "recall_after_linking": precision_recall(truth, result["binary"])[1],
                         "category": category, "stage": stage})
    return pd.DataFrame(table), pd.DataFrame(seconds), pd.DataFrame(failures)


def main():
    """Evaluate every method on the 76 test images and write the result tables."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    _, test = recommended_split(discover_pairs())
    per_image, summary = [], []
    for label, name in METHODS.items():
        start = time.perf_counter()
        rows = evaluate_pairs(test, name)
        total = time.perf_counter() - start
        summary.append({"method": label, **summarize(rows), "test_set_seconds": total})
        per_image += [{"method": label, **row} for row in rows]
        print(f"{label}: mean IoU {summary[-1]['mean_iou']:.4f}, {total:.1f} s", flush=True)
    write_csv(per_image, LOG_DIR / "test_per_image.csv")
    write_csv(summary, LOG_DIR / "test_summary.csv")
    table, seconds, failures = measurement_table(test)
    table.round(4).to_csv(LOG_DIR / "test_measurements.csv", index=False)
    milliseconds = (1000 * seconds).agg(["mean", "std", "max"]).T.round(2)
    milliseconds.rename_axis("stage").to_csv(LOG_DIR / "stage_timing_ms.csv")
    worst = failures.sort_values("iou").head(20).round(4)
    notes = PROJECT_ROOT / "experiments" / "failure_review_notes.csv"
    if notes.exists():
        worst = worst.merge(pd.read_csv(notes), on="image_id", how="left")
    worst.to_csv(LOG_DIR / "test_worst20_failures.csv", index=False)
    print(pd.DataFrame(summary).round(4).T.to_string(header=False))
    print(milliseconds.to_string())
    print(worst.iloc[:, :7].to_string(index=False))
    agreement = (table.decision == table.true_decision).mean()
    error = (table.crack_area_percent - table.true_area_percent).abs().mean()
    print(f"Severity decision agrees with the reference on {agreement:.1%} of images; "
          f"mean absolute area error {error:.2f} percentage points")


if __name__ == "__main__":
    main()
