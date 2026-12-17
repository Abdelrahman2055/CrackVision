"""Development-only parameter sweeps, ablations and reproducible experiment records.

Run: python -m src.experiments --author "Your Name"
Every number comes from development images. The test set is never loaded here.
"""
import argparse
import copy
import csv
import json
import os
import time
from datetime import date
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .baselines import simple_baseline, trivial_baseline
from .data import (NOISE_TYPES, PROJECT_ROOT, degrade_image, discover_pairs, load_pair,
                   recommended_split, to_gray)
from .enhancement import BORDER
from .frequency import frequency_filter
from .metrics import iou, psnr
from .morphology import measure_mask, refine_mask
from .pipeline import load_config, pipeline_b_v1, pipeline_c_v1, pipeline_tuned, run_config
from .restoration import compare_filters
from .segmentation import threshold_segment

LOG_DIR = PROJECT_ROOT / "experiments" / "logs"
SEEDS = (11, 22, 33)
ROBUST_LEVELS = {"gaussian": (0.02, 0.05, 0.10), "salt_pepper": (0.01, 0.03, 0.06)}
RESTORE_LEVELS = {"gaussian": (0.02, 0.05, 0.10), "salt_pepper": (0.01, 0.03, 0.06),
                  "speckle": (0.05, 0.10, 0.20), "poisson": (0.005, 0.02, 0.05)}


def threshold_study(gray, truth):
    """Score the three raw-image thresholds on one image."""
    rows = []
    for method in ["fixed", "otsu", "adaptive"]:
        start = time.perf_counter()
        pred = threshold_segment(gray, method)
        rows.append({"method": method, "iou": iou(truth, pred),
                     "seconds": time.perf_counter() - start})
    return rows


def morphology_study(mask, truth):
    """Score refine_mask on one mask for two shapes and three sizes."""
    rows = []
    for shape in ["rect", "ellipse"]:
        for size in [3, 5, 7]:
            pred = refine_mask(mask, shape=shape, size=size)
            rows.append({"shape": shape, "size": size, "iou": iou(truth, pred)})
    return rows


def save_experiment_log(rows, path=LOG_DIR / "experiment_log.csv"):
    """Write experiment rows to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def with_changes(config, changes):
    """Return a copy of config; changes maps "stage.key" or "stage" to a new value."""
    out = copy.deepcopy(config)
    for path, value in changes.items():
        stage, _, key = path.partition(".")
        if not key:
            out[stage] = value
        else:
            out[stage][key] = value
    return out


def study_plan():
    """Return (study, stage, label, changes) for every one-factor change of Pipeline C."""
    def gaussian(k):
        """Spatial Gaussian smoothing settings for kernel size k."""
        return {"method": "gaussian", "ksize": k}

    def freq(kind, cutoff, **extra):
        """Frequency-domain smoothing settings."""
        return {"method": "frequency", "kind": kind, "cutoff": cutoff, **extra}

    plan = [("reference", "all", "Pipeline C", {})]
    for k in (3, 7, 9):
        plan.append(("smoothing_kernel", "smooth", f"gaussian {k}x{k}",
                     {"smooth": gaussian(k)}))
    for name, value in (("none", {"method": "none"}), ("mean 5x5", {"method": "mean"}),
                        ("median 5x5", {"method": "median"})):
        plan.append(("smoothing_method", "smooth", name, {"smooth": value}))
    for d0 in (30, 60, 90, 120):
        plan.append(("cutoff_D0", "smooth", f"gaussian D0={d0}",
                     {"smooth": freq("gaussian", d0)}))
    for kind in ("ideal", "butterworth"):
        plan.append(("frequency_kind", "smooth", f"{kind} D0=60",
                     {"smooth": freq(kind, 60)}))
    for method in ("none", "contrast_stretch", "log", "histogram_equalize"):
        plan.append(("enhancement", "enhance", method, {"enhance": {"method": method}}))
    for gamma in (0.4, 0.8):
        plan.append(("enhancement", "enhance", f"gamma {gamma}",
                     {"enhance": {"method": "gamma", "gamma": gamma}}))
    for k in (61, 101, 201):
        plan.append(("background_window", "flatten", f"median {k}", {"flatten.ksize": k}))
    for method in ("darkness", "roberts", "prewitt", "sobel", "laplacian", "log"):
        plan.append(("detector", "detect", method, {"detect": {"method": method}}))
    for sigmas in ([2], [4], [3, 5], [2, 4, 6]):
        plan.append(("line_width", "detect", f"sigma {sigmas}", {"detect.sigmas": sigmas}))
    for length in (4, 9, 12):
        plan.append(("line_length", "detect", f"length {length}",
                     {"detect.length": length}))
    for name, value in (("global 5.0", {"method": "global", "low": 5.0}),
                        ("otsu", {"method": "otsu"}), ("adaptive", {"method": "adaptive"})):
        plan.append(("threshold_method", "threshold", name, {"threshold": value}))
    for low in (3.0, 3.5, 4.5):
        plan.append(("hysteresis_low", "threshold", f"low {low}", {"threshold.low": low}))
    for high in (6.0, 7.0, 9.0):
        plan.append(("hysteresis_high", "threshold", f"high {high}",
                     {"threshold.high": high}))
    for value in (0, 60, 100):
        plan.append(("min_extent", "objects", f"extent {value}",
                     {"objects.min_extent": value}))
    for value in (0.0, 0.15, 0.5):
        plan.append(("score_ratio", "objects", f"ratio {value}",
                     {"objects.score_ratio": value}))
    for value in (11, 15, 31):
        plan.append(("width_window", "width", f"window {value}", {"width.window": value}))
    for value in (0.4, 0.6, 0.75):
        plan.append(("width_ratio", "width", f"ratio {value}", {"width.ratio": value}))
    for size in (3, 7, 9, 13):
        plan.append(("element_size", "morphology", f"ellipse {size}x{size}",
                     {"morphology.size": size}))
    for shape in ("rect", "cross"):
        plan.append(("element_shape", "morphology", f"{shape} 5x5",
                     {"morphology.shape": shape}))
    for order in ("open", "close_open", "open_close"):
        plan.append(("morphology_order", "morphology", order, {"morphology.order": order}))
    for area in (None, 1000, 10 ** 6):
        plan.append(("hole_area", "morphology", f"fill up to {area}",
                     {"morphology.hole_area": area}))
    plan += [
        ("ablation", "enhance", "without gamma", {"enhance": {"method": "none"}}),
        ("ablation", "flatten", "without background flattening", {"flatten": None}),
        ("ablation", "smooth", "without smoothing", {"smooth": {"method": "none"}}),
        ("ablation", "smooth", "frequency instead of spatial smoothing",
         {"smooth": freq("gaussian", 74)}),
        ("ablation", "detect", "Sobel instead of line masks", {"detect": {"method": "sobel"}}),
        ("ablation", "detect", "LoG instead of line masks", {"detect": {"method": "log"}}),
        ("ablation", "objects", "without object selection", {"objects": None}),
        ("ablation", "width", "without width recovery", {"width": None}),
        ("ablation", "morphology", "without morphology", {"morphology": None}),
    ]
    return plan


def _score_image(task):
    """Worker: score many configurations (or named functions) on one development image."""
    image_path, mask_path, configs, noise = task
    cv2.setNumThreads(1)
    rgb, truth = load_pair(image_path, mask_path)
    if noise:
        rgb = degrade_image(rgb, *noise)
    functions = {"trivial": trivial_baseline, "simple": simple_baseline,
                 "T_v1": lambda x: pipeline_tuned(x)["mask"],
                 "B_v1": lambda x: pipeline_b_v1(x)["mask"],
                 "C_v1": lambda x: pipeline_c_v1(x)["mask"]}
    scores = []
    for config in configs:
        start = time.perf_counter()
        mask = (functions[config](rgb) if isinstance(config, str)
                else run_config(rgb, config)["mask"])
        scores.append((iou(truth, mask), time.perf_counter() - start))
    return scores


def score(pool, pairs, configs, noise=None):
    """Return (IoU, seconds) arrays of shape images x configurations."""
    tasks = [(str(i), str(m), configs, noise) for _, i, m in pairs]
    result = []
    for part in pool.imap(_score_image, tasks, chunksize=2):
        result.append(part)
        if len(configs) > 1 and len(result) % 25 == 0:
            print(f"  {len(result)} of {len(tasks)} images, {len(configs)} settings each",
                  flush=True)
    result = np.array(result)
    return result[..., 0], result[..., 1]


class ExperimentLog:
    """Collect experiment rows with the columns required by the specification."""

    def __init__(self, author):
        """Store the author name written on every row."""
        self.author, self.rows = author, []

    def add(self, pipeline, study, stage, method, parameters, seed, values, seconds):
        """Append one run; values are the per-image development IoUs."""
        self.rows.append({
            "run_id": f"R{len(self.rows) + 1:03d}", "date": date.today().isoformat(),
            "author": self.author, "pipeline": pipeline, "study": study, "stage": stage,
            "method": method, "parameters": json.dumps(parameters, sort_keys=True),
            "random_seed": seed, "n_images": len(values),
            "processing_time_seconds": round(float(np.mean(seconds)), 5),
            "development_iou": round(float(np.mean(values)), 4),
            "development_iou_std": round(float(np.std(values, ddof=1)), 4)})


def _restore_image(task):
    """Worker: PSNR of every restoration filter for one image, all noises and levels."""
    image_path, mask_path, index = task
    gray = to_gray(load_pair(image_path, mask_path)[0])
    rows = []
    for noise in NOISE_TYPES:
        for level in RESTORE_LEVELS[noise]:
            noisy = degrade_image(gray, noise, level, seed=1000 + index)
            base = {"image": index, "noise": noise, "level": level}

            def add(name, image, base=base):
                """Record MSE and PSNR of one filtered image."""
                rows.append({**base, "filter": name, "mse": np.mean(
                    (gray.astype(float) - image) ** 2), "psnr": psnr(gray, image)})

            add("unprocessed", noisy)
            for name, value in compare_filters(noisy, gray).items():
                add(name, value["image"])
            for k in (5, 7):
                add(f"mean {k}x{k}", cv2.blur(noisy, (k, k), borderType=BORDER))
                add(f"gaussian k={k}", cv2.GaussianBlur(noisy, (k, k), 0, borderType=BORDER))
                add(f"median {k}x{k}", cv2.medianBlur(noisy, k))
            for d0 in (60, 90, 120):
                add(f"DFT gaussian D0={d0}", frequency_filter(noisy, d0))
            add("DFT ideal D0=90", frequency_filter(noisy, 90, "ideal"))
            add("DFT butterworth D0=90", frequency_filter(noisy, 90, "butterworth"))
    return rows


def restoration_study(pool, pairs):
    """Return mean MSE and PSNR per noise type, level and filter."""
    tasks = [(str(i), str(m), n) for n, (_, i, m) in enumerate(pairs)]
    rows = [row for part in pool.map(_restore_image, tasks) for row in part]
    table = pd.DataFrame(rows).groupby(["noise", "level", "filter"], sort=False)
    return table[["mse", "psnr"]].agg(["mean", "std"]).round(3).reset_index()


def reduce_image(rgb, scale=1, levels=256):
    """Subsample by scale (then enlarge back) and quantize to the given gray levels."""
    out = rgb
    if scale > 1:
        size = (rgb.shape[1] // scale, rgb.shape[0] // scale)
        out = cv2.resize(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA),
                         rgb.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    if levels < 256:
        step = 256 / levels
        out = np.clip((np.floor(out / step) + 0.5) * step, 0, 255).astype(np.uint8)
    return out


def _reduction_image(task):
    """Worker: IoU of the final pipeline at reduced resolution and gray levels."""
    image_path, mask_path = task
    cv2.setNumThreads(1)
    rgb, truth = load_pair(image_path, mask_path)
    config = load_config("C")
    settings = [(s, 256) for s in (1, 2, 4, 8, 16)]
    settings += [(1, q) for q in (64, 32, 16, 8, 4, 2)]
    return [(s, q, iou(truth, run_config(reduce_image(rgb, s, q), config)["mask"]))
            for s, q in settings]


def width_table(pairs, final, wide):
    """Compare the final pipeline with the wide-mask fix, grouped by true crack width."""
    widths = np.array([measure_mask(load_pair(i, m)[1])["mean_width_px"]
                       for _, i, m in pairs])
    rows = []
    for low, high in ((0, 8), (8, 15), (15, 100)):
        group = (widths >= low) & (widths < high)
        rows.append({"true_width_px": f"{low} to {high}", "n_images": int(group.sum()),
                     "final_iou": final[group].mean(), "wide_mask_iou": wide[group].mean()})
    return pd.DataFrame(rows).round(4)


def main():
    """Run every development study and write the tables in experiments/logs/."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", default=os.environ.get("CSE281_AUTHOR", "unassigned"))
    parser.add_argument("--stride", type=int, default=3,
                        help="use every n-th development image for the sweeps")
    parser.add_argument("--workers", type=int,
                        default=min(os.cpu_count() or 1, 8))
    args = parser.parse_args()
    start = time.time()
    development, _ = recommended_split(discover_pairs())
    subset, few = development[::args.stride], development[::10]
    log, reference = ExperimentLog(args.author), load_config("C")
    with Pool(args.workers) as pool:
        names = ["trivial", "simple", "T_v1", "B_v1", "C_v1"]
        configs = names + [load_config(p) for p in "ABC"]
        values, seconds = score(pool, development, configs)
        for k, name in enumerate(names + ["A", "B", "C"]):
            parameters = {} if k < len(names) else configs[k]
            log.add(name, "all_development_images", "all", name, parameters, "none",
                    values[:, k], seconds[:, k])
        final = values[:, -1]
        fixes = [("add a wide line mask (sigma 8)", {"detect.sigmas": [2, 4, 8]}),
                 ("opening after closing", {"morphology.order": "close_open"}),
                 ("stricter width ratio 0.6", {"width.ratio": 0.6})]
        values, seconds = score(pool, development,
                                [with_changes(reference, change) for _, change in fixes])
        for k, (label, change) in enumerate(fixes):
            log.add("C", "failure_fix_all_development", next(iter(change)).split(".")[0],
                    label, change, "none", values[:, k], seconds[:, k])
        by_width = width_table(development, final, values[:, 0])
        plan = study_plan()
        configs = [with_changes(reference, changes) for *_, changes in plan]
        values, seconds = score(pool, subset, configs)
        for k, (study, stage, label, changes) in enumerate(plan):
            log.add("C", study, stage, label, changes, "none", values[:, k], seconds[:, k])
        print(f"{len(plan)} one-factor runs on {len(subset)} images, "
              f"{time.time() - start:.0f} s")
        robust = []
        for noise, levels in ROBUST_LEVELS.items():
            for level in levels:
                per_seed = []
                for seed in SEEDS:
                    values, seconds = score(pool, few, [reference], (noise, level, seed))
                    log.add("C", "noise_robustness", "input", noise, {"level": level}, seed,
                            values[:, 0], seconds[:, 0])
                    per_seed.append(values.mean())
                robust.append({"noise": noise, "level": level, "seeds": len(SEEDS),
                               "n_images": len(few), "mean_iou": np.mean(per_seed),
                               "std_over_seeds": np.std(per_seed, ddof=1)})
        clean = score(pool, few, [reference])[0].mean()
        robust.insert(0, {"noise": "none", "level": 0.0, "seeds": 1, "n_images": len(few),
                          "mean_iou": clean, "std_over_seeds": 0.0})
        restoration = restoration_study(pool, development[::15])
        rows = pool.map(_reduction_image, [(str(i), str(m)) for _, i, m in few])
    reduction = pd.DataFrame([r for part in rows for r in part],
                             columns=["scale", "gray_levels", "iou"])
    reduction = reduction.groupby(["scale", "gray_levels"], sort=False).iou.agg(
        ["mean", "std", "count"]).reset_index()
    save_experiment_log(log.rows)
    by_width.to_csv(LOG_DIR / "wide_mask_by_crack_width.csv", index=False)
    pd.DataFrame(robust).round(4).to_csv(LOG_DIR / "noise_robustness.csv", index=False)
    restoration.columns = ["_".join(c).strip("_") for c in restoration.columns]
    restoration.to_csv(LOG_DIR / "restoration_psnr.csv", index=False)
    reduction.round(4).to_csv(LOG_DIR / "resolution_graylevels.csv", index=False)
    table = pd.DataFrame(log.rows)
    print(table[["run_id", "pipeline", "study", "method", "n_images", "development_iou",
                 "development_iou_std", "processing_time_seconds"]].to_string(index=False))
    print(pd.DataFrame(robust).round(4).to_string(index=False))
    print(reduction.round(4).to_string(index=False))
    print(f"Development workload finished in {time.time() - start:.0f} s "
          f"with {args.workers} workers")


if __name__ == "__main__":
    main()
