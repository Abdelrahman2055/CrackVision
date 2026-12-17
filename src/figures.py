"""Create every report figure from the dataset and the CSV logs.

Run after src.experiments and src.evaluate: python -m src.figures
"""
import cv2
import matplotlib
import numpy as np
import pandas as pd

from .data import (NOISE_TYPES, PROJECT_ROOT, degrade_image, discover_pairs, load_pair,
                   recommended_split, to_gray)
from .enhancement import (contrast_stretch, estimate_background, gamma_transform,
                          gaussian_filter, gradient_sharpen, histogram_equalize,
                          laplacian_sharpen, log_transform, median_filter, negative)
from .experiments import reduce_image
from .frequency import centered_spectrum, frequency_filter, transfer_function
from .metrics import iou
from .pipeline import load_config, pipeline_c, run_config
from .segmentation import edge_magnitude, line_response

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG_DIR = PROJECT_ROOT / "experiments" / "figures"
LOG_DIR = PROJECT_ROOT / "experiments" / "logs"
BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
TYPICAL, DIFFICULT = "image_139", "image_120"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.grid.axis": "x",
    "grid.color": "#e6e6e6", "axes.axisbelow": True})


def save(fig, name):
    """Save a figure in experiments/figures/ and return it."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=130, bbox_inches="tight", facecolor="white")
    return fig


def show(ax, image, title, cmap="gray", **kw):
    """Draw an image without axes."""
    ax.imshow(image, cmap=cmap, **kw)
    ax.set_title(title)
    ax.axis("off")


def histogram(ax, gray, title):
    """Draw a 256-bin gray-level histogram."""
    ax.fill_between(range(256), np.bincount(gray.ravel(), minlength=256) / gray.size,
                    color=BLUE, lw=0)
    ax.set(title=title, xlabel="gray level", yticks=[], xlim=(0, 255), ylim=(0, None))


def sample(image_id):
    """Load one image/mask pair by its identifier."""
    return next(load_pair(i, m) for key, i, m in discover_pairs() if key == image_id)


def outline(rgb, mask, color=(244, 114, 48)):
    """Draw the mask boundary on the image."""
    edges, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(rgb.copy(), edges, -1, color, 2)


def block_diagram():
    """Figure: stages of Pipelines A, B and C with the type passed between them."""
    stages = [("RGB image", "uint8 0-255"), ("Grayscale", "uint8 0-255"),
              ("Gamma 0.6", "uint8 0-255"), ("Gaussian 5x5", "uint8 0-255"),
              ("Background\nminus gray", "float32, signed"),
              ("Line masks:\n12 angles,\n2 widths", "float32, noise units"),
              ("Hysteresis\nedge linking", "uint8 0/1"), ("Object\nselection", "uint8 0/1"),
              ("Width\nrecovery", "uint8 0/1"), ("Closing 5x5,\nhole filling", "uint8 0/1"),
              ("Labelling,\nmeasurement", "dict"), ("Severity\ndecision", "text")]
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    for k, (name, kind) in enumerate(stages):
        row, col = divmod(k, 3)
        x, y = col * 2.0, -row * 1.35
        added = 7 <= k <= 9
        ax.add_patch(plt.Rectangle((x, y), 1.6, 0.75, fc="#fdebe2" if added else "#e8f1fc",
                                   ec=ORANGE if added else BLUE))
        ax.text(x + 0.8, y + 0.375, name, ha="center", va="center", fontsize=9)
        ax.text(x + 0.8, y - 0.2, kind, ha="center", fontsize=8, color=MUTED)
        if col < 2:
            ax.annotate("", (x + 2.0, y + 0.375), (x + 1.6, y + 0.375),
                        arrowprops={"arrowstyle": "->", "color": MUTED})
        elif row < 3:
            ax.plot([x + 1.6, x + 1.75, x + 1.75, -0.15, -0.15],
                    [y + 0.375, y + 0.375, y - 0.36, y - 0.36, y - 0.975],
                    color=MUTED, lw=1)
            ax.annotate("", (0, y - 0.975), (-0.16, y - 0.975),
                        arrowprops={"arrowstyle": "->", "color": MUTED})
    ax.text(-0.15, 1.1, "Blue: Pipelines B and C.  Orange: only Pipeline C.\n"
            "Pipeline A: grayscale, contrast stretch, Otsu, labelling.", fontsize=9)
    ax.set(xlim=(-0.25, 5.85), ylim=(-4.4, 1.65))
    ax.axis("off")
    return save(fig, "fig_block_diagram")


def image_analysis():
    """Figure: a typical and a difficult image with histogram, background and spectrum."""
    fig, axes = plt.subplots(4, 3, figsize=(5.6, 7.2))
    for rows, (image_id, kind) in zip((axes[:2], axes[2:]),
                                      ((TYPICAL, "typical"), (DIFFICULT, "difficult"))):
        rgb, truth = sample(image_id)
        gray = to_gray(rgb)
        low = estimate_background(gray)
        show(rows[0, 0], rgb, f"{image_id} ({kind})")
        show(rows[0, 1], truth, "reference mask")
        histogram(rows[0, 2], gray, "gray-level histogram")
        show(rows[1, 0], low, f"background {low.min():.0f} to {low.max():.0f}",
             vmin=60, vmax=200)
        show(rows[1, 1], centered_spectrum(gray), "centred log spectrum")
        rows[1, 2].plot(low[256], color=ORANGE, lw=2, label="background")
        rows[1, 2].plot(gray[256], color=BLUE, lw=0.6, label="gray", zorder=1)
        rows[1, 2].set(title="middle row", xlabel="column", ylim=(0, 255), xlim=(0, 511))
        rows[1, 2].legend(fontsize=7, frameon=False, loc="lower right", handlelength=1)
    fig.tight_layout()
    return save(fig, "fig_image_analysis")


def image_statistics():
    """Return size, intensity, illumination and noise statistics of the development set."""
    rows = []
    for key, i, m in recommended_split(discover_pairs())[0]:
        rgb, truth = load_pair(i, m)
        gray = to_gray(rgb)
        low = estimate_background(gray)
        residual = gray - cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
        crack = truth > 0
        rows.append({"image_id": key, "height": rgb.shape[0], "width": rgb.shape[1],
                     "dtype": str(rgb.dtype), "min": gray.min(), "max": gray.max(),
                     "mean": gray.mean(), "std": gray.std(),
                     "illumination_range": low.max() - low.min(),
                     "noise_sigma": 1.4826 * np.median(np.abs(residual)),
                     "crack_contrast": gray[~crack].mean() - gray[crack].mean(),
                     "crack_percent": 100 * truth.mean()})
    table = pd.DataFrame(rows).round(2)
    table.to_csv(LOG_DIR / "development_image_statistics.csv", index=False)
    return table


def reductions(image_id=TYPICAL):
    """Figure: the final pipeline at reduced resolution and reduced gray levels."""
    rgb, truth = sample(image_id)
    fig, axes = plt.subplots(4, 4, figsize=(5.8, 6.3))
    settings = [(scale, 256) for scale in (2, 4, 8, 16)] + [(1, q) for q in (16, 8, 4, 2)]
    for pair, (scale, levels) in zip(axes.reshape(8, 2), settings):
        reduced = reduce_image(rgb, scale, levels)
        mask = pipeline_c(reduced)["mask"]
        name = f"{512 // scale} x {512 // scale}" if levels == 256 else f"{levels} levels"
        show(pair[0], reduced if levels == 256 else to_gray(reduced), name)
        show(pair[1], mask, f"IoU {iou(truth, mask):.2f}")
    fig.tight_layout()
    return save(fig, "fig_reductions")


def enhancement():
    """Figure: point operations and sharpening with their histograms."""
    gray = to_gray(sample("image_044")[0])
    items = [("original", gray), ("negative", negative(gray)), ("log", log_transform(gray)),
             ("gamma 0.6", gamma_transform(gray, 0.6)),
             ("contrast stretch", contrast_stretch(gray)),
             ("equalized", histogram_equalize(gray)),
             ("Laplacian sharp.", laplacian_sharpen(gray)),
             ("gradient sharp.", gradient_sharpen(gray))]
    fig, axes = plt.subplots(4, 4, figsize=(5.8, 5.6), height_ratios=(2, 1, 2, 1))
    columns = [axes[2 * (k // 4):2 * (k // 4) + 2, k % 4] for k in range(8)]
    for column, (name, image) in zip(columns, items):
        show(column[0], image, name, vmin=0, vmax=255)
        histogram(column[1], image, "")
    fig.tight_layout()
    return save(fig, "fig_enhancement")


def restoration():
    """Figure: PSNR of the main filters for each noise type at the middle level."""
    table = pd.read_csv(LOG_DIR / "restoration_psnr.csv")
    names = ["unprocessed", "mean", "gaussian", "median", "alpha_trimmed", "midpoint",
             "DFT gaussian D0=90"]
    fig, axes = plt.subplots(2, 2, figsize=(5.8, 4.8), sharey=True)
    for ax, noise in zip(axes.ravel(), NOISE_TYPES):
        part = table[table.noise == noise]
        level = sorted(part.level.unique())[1]
        values = part[part.level == level].set_index("filter").psnr_mean[names][::-1]
        colors = [BLUE if v == values.max() else "#b6d5f8" for v in values]
        ax.barh(values.index, values, color=colors, height=0.65)
        for y, v in enumerate(values):
            ax.text(v + 0.3, y, f"{v:.1f}", va="center", fontsize=8)
        ax.set(title=f"{noise.replace('_', ' ')}, level {level}", xlabel="PSNR (dB)",
               xlim=(0, values.max() * 1.25))
    fig.tight_layout()
    return save(fig, "fig_restoration")


def noise_examples():
    """Figure: the four noise types on one crop and the best filter of three for each."""
    gray = to_gray(sample(TYPICAL)[0])[250:400, 50:200]
    fig, axes = plt.subplots(2, 4, figsize=(6, 3.4))
    for column, noise, level in zip(axes.T, NOISE_TYPES, (0.05, 0.03, 0.10, 0.02)):
        noisy = degrade_image(gray, noise, level, seed=42)
        show(column[0], noisy, f"{noise.replace('_', ' ')} {level}", vmin=0, vmax=255)
        fixed = median_filter(noisy) if noise == "salt_pepper" else gaussian_filter(noisy)
        show(column[1], fixed, "median 3x3" if noise == "salt_pepper" else "Gaussian 5x5",
             vmin=0, vmax=255)
    fig.tight_layout()
    return save(fig, "fig_noise")


def frequency():
    """Figure: spectrum before and after filtering, ringing, and the removed detail."""
    gray = to_gray(sample("image_044")[0])
    fig, axes = plt.subplots(2, 4, figsize=(6.2, 3.6))
    show(axes[0, 0], gray, "input")
    show(axes[1, 0], centered_spectrum(gray), "spectrum", vmin=0, vmax=280)
    for k, kind in enumerate(("ideal", "butterworth", "gaussian"), start=1):
        out = frequency_filter(gray, 30, kind)
        spectrum = np.fft.fftshift(np.fft.fft2(gray.astype(float)))
        spectrum = 20 * np.log(np.abs(spectrum * transfer_function(gray.shape, 30, kind)) + 1)
        show(axes[0, k], out, f"{kind}, D0 = 30")
        show(axes[1, k], spectrum, "after filtering", vmin=0, vmax=280)
    fig.tight_layout()
    return save(fig, "fig_frequency")


def detectors():
    """Figure: response of every detector on one development image."""
    rgb, _ = sample("image_063")
    gray = cv2.GaussianBlur(to_gray(rgb), (5, 5), 0)
    darkness = estimate_background(gray) - gray
    fig, axes = plt.subplots(2, 4, figsize=(6, 3.4))
    axes = axes.ravel()
    show(axes[0], rgb, "input")
    for ax, name in zip(axes[1:], ("roberts", "prewitt", "sobel", "laplacian", "log")):
        response = edge_magnitude(darkness, name)
        show(ax, response, name, vmax=np.percentile(response, 99.7))
    show(axes[6], darkness, "darkness", vmin=0, vmax=np.percentile(darkness, 99.7))
    response = line_response(darkness)
    show(axes[7], response, "line masks", vmin=0, vmax=np.percentile(response, 99.7))
    fig.tight_layout()
    return save(fig, "fig_detectors")


STAGES = (("smoothed", "smoothed"), ("darkness", "darkness"), ("response", "line response"),
          ("binary", "edge linking"), ("selected", "object selection"),
          ("refined", "final mask"))


def stage_rows(image_ids, name):
    """Figure: every stage of the final pipeline, two rows of four panels per image."""
    count = len(image_ids)
    fig, axes = plt.subplots(2 * count, 4, figsize=(6, 3.35 * count), squeeze=False)
    for k, image_id in enumerate(image_ids):
        cells = axes[2 * k:2 * k + 2].ravel()
        rgb, truth = sample(image_id)
        result = pipeline_c(rgb)
        show(cells[0], rgb, image_id)
        for ax, (key, title) in zip(cells[1:7], STAGES):
            limits = {"vmin": 0, "vmax": max(float(np.percentile(result[key], 99.7)), 1)} \
                if key in ("darkness", "response") else {}
            show(ax, result[key], title, **limits)
        cells[6].set_title(f"final, IoU {iou(truth, result['mask']):.2f}")
        show(cells[7], truth, "reference")
    fig.tight_layout()
    return save(fig, name)


def ablation_chart():
    """Figure: development IoU of the ablations against the full pipeline."""
    log = pd.read_csv(LOG_DIR / "experiment_log.csv")
    full = log[log.study == "reference"].development_iou.iloc[0]
    part = log[log.study == "ablation"].set_index("method").development_iou.sort_values()
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.barh(part.index, part, color=BLUE, height=0.62)
    ax.axvline(full, color=ORANGE, lw=2)
    ax.set_title(f"full pipeline: {full:.3f} (orange line)")
    for y, v in enumerate(part):
        ax.text(v - 0.006, y, f"{v:.3f}", va="center", ha="right", color="white", fontsize=8)
    ax.set(xlabel="mean development IoU", xlim=(0, full + 0.02))
    return save(fig, "fig_ablation")


def tuning_chart():
    """Figure: one-factor studies required by the specification."""
    log = pd.read_csv(LOG_DIR / "experiment_log.csv")
    full = log[log.study == "reference"].development_iou.iloc[0]
    studies = {"Gaussian kernel": ("smoothing_kernel", [3, 7, 9], 5, "size"),
               "cutoff D0 (DFT smoothing)": ("cutoff_D0", [30, 60, 90, 120], None, "D0"),
               "closing element (ellipse)": ("element_size", [3, 7, 9, 13], 5, "size"),
               "background window": ("background_window", [61, 101, 201], 151, "size")}
    fig, axes = plt.subplots(2, 2, figsize=(5.8, 4.4), sharey=True)
    for ax, (title, (study, xs, chosen, label)) in zip(axes.ravel(), studies.items()):
        ys = list(log[log.study == study].development_iou)
        points = sorted(zip(xs, ys)) if chosen is None else sorted(
            [*zip(xs, ys), (chosen, full)])
        ax.plot(*zip(*points), color=BLUE, lw=2, marker="o", ms=6)
        if chosen is not None:
            ax.plot(chosen, full, "o", ms=10, mfc=ORANGE, mec="white", mew=2)
            ax.annotate("chosen", (chosen, full), (0, 9), textcoords="offset points",
                        ha="center", fontsize=8)
        ax.set(title=title, xlabel=label, xticks=[p[0] for p in points], ylim=(0.45, 0.6))
    for ax in axes[:, 0]:
        ax.set_ylabel("mean development IoU")
    fig.tight_layout()
    return save(fig, "fig_tuning")


def test_chart():
    """Figure: per-image test IoU of every method, with means."""
    table = pd.read_csv(LOG_DIR / "test_per_image.csv")
    names = list(dict.fromkeys(table.method))[::-1]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    rng = np.random.default_rng(0)
    for y, name in enumerate(names):
        values = table[table.method == name].iou
        color = BLUE if "final" in name else "#9dc8f7"
        ax.scatter(values, y + rng.uniform(-0.2, 0.2, len(values)), s=10, color=color, lw=0)
        ax.plot([values.mean()] * 2, [y - 0.33, y + 0.33], color=INK, lw=2)
        ax.text(1.02, y, f"{values.mean():.3f}", va="center", fontsize=9)
    ax.set(yticks=range(len(names)), yticklabels=names, xlim=(0, 1), xlabel="test IoU")
    ax.text(1.02, len(names) - 0.4, "mean", fontsize=8, color=MUTED)
    return save(fig, "fig_test_iou")


def worst_sheet():
    """Figure: the 20 worst test images with the predicted and the reference outline."""
    worst = pd.read_csv(LOG_DIR / "test_worst20_failures.csv")
    fig, axes = plt.subplots(5, 4, figsize=(6, 8))
    for ax, row in zip(axes.ravel(), worst.itertuples()):
        rgb, truth = sample(row.image_id)
        drawn = outline(outline(rgb, truth, (0, 220, 120)), pipeline_c(rgb)["mask"])
        show(ax, drawn, f"{row.image_id[-3:]}: IoU {row.iou:.2f}")
    fig.tight_layout()
    return save(fig, "fig_worst20")


def best_examples():
    """Figure: input, output and reference for the best, median and worst test image."""
    table = pd.read_csv(LOG_DIR / "test_measurements.csv").sort_values("iou")
    picks = [table.iloc[-1], table.iloc[len(table) // 2], table.iloc[0]]
    fig, axes = plt.subplots(3, 3, figsize=(5.4, 5.9))
    for row, item, kind in zip(axes, picks, ("best", "median", "worst")):
        rgb, truth = sample(item.image_id)
        show(row[0], rgb, f"{item.image_id} ({kind})")
        show(row[1], run_config(rgb, load_config("C"))["mask"], f"output, IoU {item.iou:.2f}")
        show(row[2], truth, "reference")
    fig.tight_layout()
    return save(fig, "fig_examples")


def main():
    """Create all figures."""
    statistics = image_statistics()
    print(statistics.describe().loc[["mean", "min", "max"]].round(2).to_string())
    worst = pd.read_csv(LOG_DIR / "test_worst20_failures.csv")
    one_each = worst.drop_duplicates("category").image_id.head(4)
    for function in (block_diagram, image_analysis, reductions, enhancement, restoration,
                     noise_examples, frequency, detectors, ablation_chart, tuning_chart,
                     test_chart, worst_sheet, best_examples):
        plt.close(function())
    plt.close(stage_rows(["image_044", "image_139"], "fig_stages"))
    plt.close(stage_rows(list(one_each), "fig_failures"))
    print("Figures written to experiments/figures/")


if __name__ == "__main__":
    main()
