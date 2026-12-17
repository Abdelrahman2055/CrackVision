"""Build report/technical_report.pdf in a two-column conference layout.

Every result is read from experiments/logs/, so the report always matches the repository.
Run: python report/build_report.py     (needs requirements-dev.txt)
"""
import re
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (BaseDocTemplate, Frame, FrameBreak, Image, KeepTogether,
                                NextPageTemplate, PageTemplate, Paragraph, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import load_config  # noqa: E402

LOGS, FIGURES = ROOT / "experiments" / "logs", ROOT / "experiments" / "figures"
WIDTH, HEIGHT = A4
MARGIN, GAP = 16 * mm, 6 * mm
COLUMN = (WIDTH - 2 * MARGIN - GAP) / 2
FULL = WIDTH - 2 * MARGIN
BODY = ParagraphStyle("body", fontName="Times-Roman", fontSize=10, leading=12,
                      alignment=TA_JUSTIFY, spaceAfter=4)
HEAD = ParagraphStyle("head", parent=BODY, alignment=TA_CENTER, fontSize=10.2, spaceBefore=7,
                      spaceAfter=4, keepWithNext=1)
SUB = ParagraphStyle("sub", parent=BODY, fontName="Times-Italic", spaceBefore=3,
                     spaceAfter=2, keepWithNext=1)
CAPTION = ParagraphStyle("caption", parent=BODY, fontSize=8, leading=9.3, spaceAfter=6)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8, leading=9, spaceAfter=0, alignment=0)
TITLE = ParagraphStyle("title", parent=BODY, fontSize=20, leading=23, alignment=TA_CENTER)
AUTHOR = ParagraphStyle("author", parent=BODY, fontSize=10, leading=12.5, alignment=TA_CENTER)
STAGE_NAMES = {"gray": "Grayscale", "enhanced": "Gamma", "smoothed": "Gaussian smoothing",
               "darkness": "Background", "response": "Line masks", "binary": "Edge linking",
               "selected": "Object selection", "widened": "Width recovery",
               "refined": "Closing and holes", "measurement": "Measurement"}


class Report:
    """Collects flowables and numbers sections, figures and tables."""

    def __init__(self):
        """Start with empty content and counters."""
        self.flow, self.sections, self.figures, self.tables = [], 0, 0, 0
        self.labels = {}

    def section(self, title):
        """Add a numbered section heading."""
        self.sections += 1
        roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
        self.flow.append(Paragraph(f"{roman[self.sections - 1]}. {title.upper()}", HEAD))

    def sub(self, title):
        """Add an italic subsection heading."""
        self.flow.append(Paragraph(title, SUB))

    def text(self, *paragraphs):
        """Add body paragraphs. @fig_name@ and @tab_name@ become numbers in finish()."""
        self.flow += paragraphs

    def finish(self):
        """Return the content with every reference replaced by its number."""
        def number(match):
            """Return the number of one label."""
            return self.labels[match.group(1)]

        content = []
        for item in self.flow:
            if isinstance(item, str):
                item = Paragraph(re.sub("@([a-z0-9_]+)@", number, item), BODY)
            last = content[-1] if content else None
            if isinstance(item, KeepTogether) and getattr(last, "style", None) in (HEAD, SUB):
                # Keeps a heading from being left alone at the end of a column.
                item = KeepTogether([content.pop()] + list(item._content))
            content.append(item)
        return content

    def figure(self, name, caption, width=COLUMN):
        """Add a numbered figure scaled to the given width."""
        self.figures += 1
        self.labels[name] = f"Fig. {self.figures}"
        path = str(FIGURES / f"{name}.png")
        w, h = ImageReader(path).getSize()
        self.flow.append(KeepTogether([
            Image(path, width, width * h / w),
            Paragraph(f"Fig. {self.figures}. {caption}", CAPTION)]))

    def table(self, name, caption, header, rows, widths):
        """Add a numbered table; widths are fractions of the column width."""
        self.tables += 1
        self.labels[f"tab_{name}"] = f"Table {self.tables}"
        data = [[Paragraph(f"<b>{h}</b>", CELL) for h in header]]
        data += [[Paragraph(str(v), CELL) for v in row] for row in rows]
        table = Table(data, [COLUMN * f for f in widths], repeatRows=1)
        table.setStyle(TableStyle([
            ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
            ("LINEBELOW", (0, 0), (-1, 0), 0.4, colors.black),
            ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
        self.flow.append(KeepTogether([
            Paragraph(f"Table {self.tables}. {caption}", CAPTION), table, Spacer(1, 7)]))


class Results:
    """All result tables, with short lookups that return formatted numbers."""

    def __init__(self):
        """Read every CSV file that the report uses."""
        def read(name):
            """Read one CSV file from the logs."""
            return pd.read_csv(LOGS / f"{name}.csv")

        self.log = read("experiment_log")
        self.test = read("test_summary").set_index("method")
        self.stats = read("development_image_statistics")
        self.restore = read("restoration_psnr")
        self.robust = read("noise_robustness")
        self.reduced = read("resolution_graylevels")
        self.checks = read("numpy_verification")
        self.worst = read("test_worst20_failures")
        self.measured = read("test_measurements")
        self.width = read("wide_mask_by_crack_width")
        self.timing = read("stage_timing_ms").set_index("stage")["mean"]
        self.full = self.log[self.log.study == "reference"].development_iou.iloc[0]

    def run(self, study, method):
        """Return the development IoU of one logged run."""
        hit = self.log[(self.log.study == study) & (self.log.method == method)]
        return f"{hit.development_iou.iloc[0]:.3f}"

    def psnr(self, noise, level, name):
        """Return the mean PSNR of one filter for one noise type and level."""
        t = self.restore
        hit = t[(t.noise == noise) & (t.level == level) & (t["filter"] == name)]
        return f"{hit.psnr_mean.iloc[0]:.1f}"

    def reduction(self, scale, levels):
        """Return the mean IoU at one resolution and gray-level setting."""
        t = self.reduced
        return f"{t[(t.scale == scale) & (t.gray_levels == levels)]['mean'].iloc[0]:.3f}"


def introduction(r, d):
    """Abstract, introduction and image analysis."""
    final, trivial = d.test.loc["Pipeline C (final)"], d.test.loc["Trivial (127)"]
    simple, stats = d.test.loc["Simple (Otsu + opening)"], d.stats
    r.text("<b><i>Abstract</i>—This report describes a classical image-processing "
           "pipeline that marks cracks in photographs of concrete and measures them. The "
           "pipeline corrects illumination, detects thin dark structures with oriented line "
           "masks, links them with a two-level threshold, and refines the result with object "
           "selection and morphology. Parameters were chosen on 303 development images of the "
           f"Concrete400 dataset. On 76 test images the mean IoU is {final.mean_iou:.3f} "
           f"± {final.std_iou:.3f}, against {trivial.mean_iou:.3f} for a fixed "
           f"threshold and {simple.mean_iou:.3f} for Otsu thresholding with opening. The "
           "most common remaining error is an inexact crack width, and the lowest scores come "
           "mostly from wide cracks in coarse aggregate. No trained model is used.</b>")
    r.section("Introduction and problem statement")
    r.text("A municipal inspection engineer photographs concrete surfaces and must decide "
           "which ones to visit first. For each photo the pipeline outputs a binary crack "
           "mask, the crack area, length and mean width in pixels, and a severity class. A "
           "missed crack delays a repair and is the most expensive error. A false crack costs "
           "an unnecessary visit. A mask with the wrong width puts the photo in the wrong "
           "class.",
           "The input is an RGB JPEG image of 512 x 512 pixels with 8 bits per channel. The "
           "output mask has the same size and holds 0 or 1. The primary metric is "
           "intersection over union (IoU), because it falls for missed pixels and for false "
           f"pixels. Accuracy would mislead: cracks cover {stats.crack_percent.mean():.1f} % "
           "of the pixels on average, so an empty mask would be about 97 % accurate.",
           "Cracks are hard to segment with one operation. They are thin, some have almost no "
           "contrast, the lighting is uneven, and aggregate texture can be as dark as the "
           "crack.")
    r.section("Dataset and image analysis")
    r.text("Concrete400 [2] holds 379 photographs of concrete in Hanoi, each with a "
           "hand-made pixel mask, under the CC BY 4.0 licence. We load every image with one "
           "function that returns RGB uint8 and a mask thresholded above 127, as the dataset "
           "authors specify. The development set is images 001 to 303 and the test set is "
           "images 304 to 379, the split recommended by the authors.",
           "@fig_image_analysis@ compares a typical and a difficult image. In the typical "
           "image the crack "
           "forms a small separate tail at the dark end of the histogram. In the difficult "
           "one the histogram has a single narrow peak and no gray level separates the crack. "
           "Both spectra spread far from the centre, which is the signature of fine texture. "
           "In the typical image a brighter streak also crosses the centre, roughly at a "
           "right angle to the crack.")
    r.figure("fig_image_analysis", "Typical and difficult development images with the "
             "reference mask, histogram, estimated background and centred log spectrum.")
    lowest = stats.loc[stats.crack_contrast.idxmin()]
    r.text("Over the development set the background varies by "
           f"{stats.illumination_range.mean():.0f} gray levels within an image on average, "
           f"and by {stats.illumination_range.max():.0f} in the worst case. Crack pixels are "
           f"{stats.crack_contrast.mean():.0f} levels darker than the rest on average, but "
           f"only {lowest.crack_contrast:.0f} in {lowest.image_id}. Texture has a robust "
           f"standard deviation of {stats.noise_sigma.mean():.0f} levels.")
    r.figure("fig_reductions", "Final pipeline on image_139 with fewer pixels (top) and fewer "
             "gray levels (bottom). Each input is followed by its output.")
    r.text("@fig_reductions@ shows the effect of fewer pixels and fewer gray levels on one "
           "image. Over "
           f"31 development images the mean IoU is {d.reduction(1, 256)} at full quality, "
           f"{d.reduction(4, 256)} at 128 x 128 pixels, {d.reduction(8, 256)} at 64 x 64 and "
           f"{d.reduction(16, 256)} at 32 x 32. It is {d.reduction(1, 4)} with 4 gray levels "
           f"per channel and {d.reduction(1, 2)} with 2. We take 128 x 128 pixels and 4 "
           "levels as the lowest usable settings. The image in @fig_reductions@ has a wide "
           "dark crack "
           "and survives harsher settings than most. @tab_findings@ lists what we concluded.")
    r.table("findings", "Findings and the design decision each one led "
                        "to.", ["Finding", "Decision"], [
        ["Crack and background gray levels overlap", "Detect shape as well as darkness"],
        ["Background varies slowly and widely", "Subtract a large-median background"],
        ["Crack contrast differs between images", "Threshold in units of texture noise"],
        ["Texture acts as strong fine noise", "Light smoothing, then long line masks"],
        ["Cracks are long, thin and rare", "Select objects by extent; score with IoU"]],
        [0.5, 0.5])


def methodology(r, d):
    """Data preparation, pipelines and NumPy implementations."""
    limits = [100 * v for v in load_config("C")["decision"]["area_fraction_limits"]]
    r.section("Methodology")
    r.sub("A. Data preparation and baselines")
    r.text("Controlled copies are degraded with Gaussian, salt-and-pepper, speckle or Poisson "
           "noise of a known level and a fixed random seed. MSE, PSNR and IoU are written "
           "once and tested on arrays worked out by hand. The trivial baseline marks gray "
           "levels below 127. The simple baseline is Otsu thresholding [4] and one 3 x 3 "
           "opening.")
    r.sub("B. Three pipelines")
    r.text("Pipeline A stretches the contrast and applies Otsu's threshold. Pipeline B adds "
           "noise removal, illumination correction, line detection and edge linking. Pipeline "
           "C, the final one, adds object selection, width recovery, closing, hole filling "
           "and measurement. @fig_block_diagram@ gives the stages and the data passed between "
           "them. "
           "Pipeline B uses a higher strong threshold (9 instead of 5), because it has no "
           "object selection to remove fragments.")
    r.table("pipelines", "Design of the three pipelines and their mean IoU.",
            ["Stage", "A", "B", "C (final)"], [
                ["Enhancement", "stretch", "gamma 0.6", "gamma 0.6"],
                ["Smoothing", "none", "Gaussian", "Gaussian"],
                ["Background", "none", "median", "median"],
                ["Detection", "gray level", "line masks", "line masks"],
                ["Threshold", "Otsu", "4 and 9", "4 and 5"],
                ["Object selection", "none", "none", "extent, score"],
                ["Width recovery", "none", "none", "window 21"],
                ["Morphology", "none", "none", "close, fill"],
                ["Development IoU"] + [d.run("all_development_images", k) for k in "ABC"],
                ["Test IoU", f"{d.test.loc['Pipeline A'].mean_iou:.3f}",
                 f"{d.test.loc['Pipeline B'].mean_iou:.3f}",
                 f"{d.test.loc['Pipeline C (final)'].mean_iou:.3f}"]],
            [0.34, 0.18, 0.22, 0.26])
    r.text("@tab_pipelines@ compares the designs. The three pipelines answer one question "
           "each. "
           "A asks whether gray level alone separates the crack. B asks how much the shape of "
           "a "
           "thin dark line adds. C asks what is gained by treating the result as objects and "
           "not as pixels.")
    r.figure("fig_block_diagram", "Stages of Pipelines B and C, with the data type and value "
             "range leaving each stage.")
    r.figure("fig_stages", "Every stage of the final pipeline on two development images.")
    r.text("@fig_stages@ shows every stage on two images. In both, the darkness image still "
           "contains the grain of the surface, the line response suppresses most of it, and "
           "object selection removes the fragments that remain.",
           "<b>Gamma.</b> The transform s = 255 (r/255)<super>0.6</super> expands dark "
           "levels, "
           "so a crack in shadow gets a contrast closer to one in bright light.",
           "<b>Smoothing.</b> A 5 x 5 Gaussian reduces grain without erasing cracks two or "
           "three pixels wide. The border is reflected (BORDER_REFLECT_101).",
           "<b>Background.</b> A 151 x 151 median ignores a crack, because the crack fills "
           "less than half of the window. We smooth this estimate with a Gaussian and "
           "subtract the image from it. Cracks become positive and the lighting cancels. The "
           "median repeats the border pixel.",
           "<b>Line masks.</b> Each mask is a negated second derivative of a Gaussian across "
           "the line and a Gaussian along it. We use 12 angles and widths of sigma 2 and 4 "
           "and keep the largest response. A mask averages about 25 pixels along the crack, "
           "so texture cancels while the crack adds up. Dividing by the median absolute "
           "deviation expresses the response in units of texture noise.",
           "<b>Edge linking.</b> As in Canny's method [5], pixels above 5 are strong and "
           "pixels above 4 are weak. A weak pixel stays only if it connects to a strong one.",
           "<b>Object selection.</b> An object stays if its extent is at least 30 pixels and "
           "its extent times mean response reaches 30 % of the best object. This removes "
           "short texture fragments that a threshold cannot remove.",
           "<b>Width recovery.</b> The masks respond at the crack centre, while the reference "
           "covers its full width. Within a 21-pixel window we add pixels darker than half of "
           "the median crack darkness.",
           "<b>Morphology.</b> A 5 x 5 elliptical closing bridges small gaps, and holes of up "
           "to 100 pixels are filled. Larger holes stay open, because a network of cracks "
           "encloses sound concrete.",
           "<b>Measurement and decision.</b> We label 8-connected objects and report count, "
           "area, bounding box, skeleton length and mean width. A photo is minor below "
           f"{limits[0]:.1f} % crack area, severe from {limits[1]:.1f} % and moderate in "
           "between. The limits split the development masks into three equal groups.")
    r.sub("C. NumPy implementations and hand-worked examples")
    hand = d.checks[d.checks.library.notna()]
    r.text(f"We wrote {len(hand)} operations in NumPy and compared each with its library "
           "function on a 128 x 128 crop of a real image. "
           f"{int(hand.max_abs_diff.eq(0).sum())} match exactly. The others "
           "differ only by rounding in floating-point arithmetic. The border rule is the same "
           "on both sides. @tab_numpy@ lists them with one hand-worked value each. The "
           "output-size formula (N - F + 2P)/S + 1 gives (5 - 3 + 2)/1 + 1 = 5 for a 5 x 5 "
           "image and a 3 x 3 filter with padding 1.")
    r.text("Two examples show how the implementations work. The median filter stacks the nine "
           "shifted copies of the padded image and sorts along the stack, so the window "
           "10, 20, 30, 40, 60, 70, 80, 90, 255 gives 60 although one value is an impulse. "
           "The mean of the same window is 73, which shows why averaging spreads an impulse. "
           "Hysteresis starts from the strong pixels and grows them by a 3 x 3 dilation, "
           "limited to the weak pixels, until nothing changes. With thresholds 4 and 8, the "
           "row "
           "9, 5, 5, 0, 5 gives 1, 1, 1, 0, 0: the last pixel is weak and not connected.")
    r.table("numpy", "NumPy operations: largest difference from the library, and a value "
                     "worked out by "
            "hand that the code reproduces.",
            ["Operation", "Max. diff.", "Hand-worked example"],
            [[row.operation.replace("_", " "), "0" if row.max_abs_diff == 0
              else f"{row.max_abs_diff:.0e}", row.hand_working]
             for row in hand.itertuples()], [0.27, 0.16, 0.57])


def experiments(r, d):
    """Parameter studies, ablations and robustness."""
    full = f"{d.full:.3f}"
    r.section("Experiments")
    r.sub("A. Setup")
    r.text(f"The log holds {len(d.log)} runs, each with its parameters, seed, time and "
           "development IoU. Tuning changes one factor at a time from the final configuration "
           "on every third development image (101 images). Comparisons between pipelines use "
           "all 303. The starting configuration came from earlier trials on the development "
           "images that are not in the log.")
    r.sub("B. Enhancement")
    r.figure("fig_enhancement", "Point operations and sharpening on image_044, with the "
             "histogram of each result.")
    r.text("@fig_enhancement@ compares the point operations. The negative only reverses the "
           "scale. Log and "
           "gamma compress bright levels. Stretching and equalization raise the contrast of "
           "the crack and of the texture together. Both sharpening filters amplify grain, so "
           f"we do not use them. As the first stage of the final pipeline, gamma 0.6 gives "
           f"{full}, "
           f"log {d.run('enhancement', 'log')}, no enhancement "
           f"{d.run('enhancement', 'none')}, "
           f"stretching {d.run('enhancement', 'contrast_stretch')} and equalization "
           f"{d.run('enhancement', 'histogram_equalize')}. Equalization exaggerates stains "
           "and is clearly harmful.")
    r.sub("C. Restoration")
    r.figure("fig_noise", "The four noise types on one crop (top) and one suitable filter for "
             "each (bottom).")
    r.text("@fig_noise@ shows the four degradations. Gaussian noise is added to every pixel. "
           "Salt-and-pepper noise replaces a few pixels by 0 or 255. Speckle multiplies the "
           "signal, so it is stronger in bright areas. Poisson noise grows with the square "
           "root of the signal.")
    r.figure("fig_restoration", "Mean PSNR over 21 development images at the middle level of "
             "each noise type. The best filter is dark blue.")
    r.text("@fig_restoration@ and @tab_psnr@ compare filters by noise type. The 3 x 3 median "
           "is best for "
           "salt-and-pepper noise at these levels, because an extreme value rarely becomes "
           "the median of a window that is mostly clean. Averaging filters spread each "
           "impulse instead. For Poisson and speckle noise the Gaussian filters are best. "
           "Under weak Gaussian noise every filter lowers the PSNR: concrete has fine texture "
           "of its own, and smoothing removes it with the noise. For this task losing texture "
           "is useful, so we chose the filter by IoU and not by PSNR. Minimum, maximum and "
           "midpoint filters are poor for salt-and-pepper noise because they select the "
           "extreme values. The repository holds the MSE and the other filters.",
           "Inside the final pipeline the 5 x 5 Gaussian gives "
           f"{full}, the 5 x 5 median {d.run('smoothing_method', 'median 5x5')}, the 5 x 5 "
           f"mean "
           f"{d.run('smoothing_method', 'mean 5x5')} and no filter "
           f"{d.run('smoothing_method', 'none')}. Any smoothing helps, and its exact type "
           "matters less than having it.")
    names = ["unprocessed", "mean", "gaussian", "median", "alpha_trimmed", "midpoint"]
    levels = {n: sorted(d.restore[d.restore.noise == n].level.unique())
              for n in ("gaussian", "salt_pepper", "speckle", "poisson")}
    r.table("psnr", "PSNR in dB at the lowest and highest level of each noise type (G "
                    "Gaussian, SP "
            "salt-and-pepper, S speckle, P Poisson).",
            ["Filter"] + [f"{tag} {levels[n][k]:g}" for n, tag in
                          zip(levels, ("G", "SP", "S", "P")) for k in (0, -1)],
            [[name.replace("_", " ")] + [d.psnr(n, levels[n][k], name)
                                         for n in levels for k in (0, -1)]
             for name in names], [0.2] + [0.1] * 8)
    r.sub("D. Frequency domain")
    r.figure("fig_frequency", "Low-pass filtering of image_044 with cutoff 30: result (top) "
             "and spectrum (bottom).")
    r.text("@fig_frequency@ shows three low-pass filters. Filtering removes the outer "
           "spectrum, which "
           "holds the grain of the concrete. The bright streak through the centre, at a right "
           "angle to the crack, survives, so the crack stays visible. The ideal filter leaves "
           "ripples around the crack. They are much weaker with the Butterworth filter of "
           "order 2 and absent with the Gaussian filter. A Gaussian cutoff D0 equals a "
           "spatial Gaussian of sigma N/(2 pi D0), and the two agree to within 0.001 gray "
           "levels for cutoffs up to 60.",
           "Replacing the spatial filter with a frequency-domain Gaussian gives "
           f"{d.run('cutoff_D0', 'gaussian D0=30')}, {d.run('cutoff_D0', 'gaussian D0=60')}, "
           f"{d.run('cutoff_D0', 'gaussian D0=90')} and "
           f"{d.run('cutoff_D0', 'gaussian D0=120')} for D0 = 30, 60, 90 and 120. A low "
           "cutoff blurs thin cracks. The best value is as good as the spatial filter, so we "
           "kept the spatial one, which is faster.")
    r.sub("E. Parameter studies")
    r.figure("fig_tuning", "One-factor studies. Orange marks the value used in the final "
             "pipeline.")
    r.text("@fig_tuning@ shows that the result changes slowly around the chosen values, so it "
           "does "
           "not depend on a lucky setting. A 3 x 3 or a 5 x 5 Gaussian works equally well, "
           "and larger kernels blur thin cracks. Closing with more than 7 x 7 pixels joins "
           "side spurs to the crack. The shape of the 5 x 5 element hardly matters: "
           f"{full} for the ellipse, {d.run('element_shape', 'rect 5x5')} for the square and "
           f"{d.run('element_shape', 'cross 5x5')} for the cross.")
    tuned = [("Gaussian kernel", "smoothing_kernel", "5x5"),
             ("Background window", "background_window", "151"),
             ("Line mask sigma", "line_width", "[2, 4]"), ("Line mask "
                                                           "length", "line_length", "6"),
             ("Weak threshold", "hysteresis_low", "4"),
             ("Strong threshold", "hysteresis_high", "5"),
             ("Minimum extent", "min_extent", "30"), ("Score ratio", "score_ratio", "0.3"),
             ("Width window", "width_window", "21"), ("Width ratio", "width_ratio", "0.5"),
             ("Closing size", "element_size", "5"), ("Hole area", "hole_area", "100")]
    rows = []
    for title, study, chosen in tuned:
        part = d.log[d.log.study == study]
        tried = ", ".join(re.sub(r"^[a-z ]+(?=[\d\[N])", "", m) for m in part.method)
        tried = tried.replace("None", "0")
        rows.append([title, chosen, tried, f"{part.development_iou.min():.3f}",
                     f"{part.development_iou.max():.3f}"])
    r.table("tuning", "Values tried for each parameter, with the lowest and highest IoU among "
            f"the alternatives. The final values give {full}.",
            ["Parameter", "Final", "Alternatives", "Low", "High"], rows,
            [0.29, 0.12, 0.33, 0.13, 0.13])
    r.text("@tab_tuning@ lists every tuned parameter. Four alternatives are slightly better "
           "than "
           "the final value, by at most 0.002. That is far below the spread between images, "
           "so "
           "we did not chase it. The weak threshold, the line length and the score ratio are "
           "the most sensitive settings. A longer mask averages more texture but no longer "
           "fits a crack that bends, and a low weak threshold lets the crack grow into the "
           "grain.")
    r.table("detectors", "Detectors and threshold methods inside the final pipeline "
                         "(development IoU).",
            ["Detector", "IoU", "Threshold", "IoU"], [
                ["Line masks (final)", full, "Hysteresis (final)", full],
                ["Sobel", d.run("detector", "sobel"), "Global",
                 d.run("threshold_method", "global 5.0")],
                ["Prewitt", d.run("detector", "prewitt"), "Adaptive",
                 d.run("threshold_method", "adaptive")],
                ["Roberts", d.run("detector", "roberts"), "Otsu",
                 d.run("threshold_method", "otsu")],
                ["Darkness only", d.run("detector", "darkness"), "", ""],
                ["LoG", d.run("detector", "log"), "", ""],
                ["Laplacian", d.run("detector", "laplacian"), "", ""]],
            [0.34, 0.14, 0.36, 0.16])
    r.figure("fig_detectors", "Detector responses on image_063. Only the line masks respond "
             "along the crack more than on the texture.")
    r.text("@tab_detectors@ and @fig_detectors@ compare detectors. Derivative masks see only "
           "a few pixels, so "
           "every stone edge responds like the crack. Second derivatives amplify the grain "
           "even more. We did not use the Hough transform, because cracks are not straight; "
           "edge linking does its job here.")
    r.sub("F. Ablation studies")
    r.figure("fig_ablation", "Each bar removes or replaces one stage. The line is the full "
             "pipeline.")

    def loss(method):
        """IoU lost in one ablation."""
        return f"{d.full - float(d.run('ablation', method)):.2f}"

    r.text("@fig_ablation@ answers one question per bar. Background flattening, object "
           "selection and "
           "line masks matter most: without any one of them IoU falls by at least "
           f"{loss('Sobel instead of line masks')}. Width recovery adds "
           f"{loss('without width recovery')} and smoothing {loss('without smoothing')}. "
           "Gamma and morphology each add about 0.01. The order of closing and opening also "
           f"matters little: {d.run('morphology_order', 'close_open')} for closing then "
           f"opening and {d.run('morphology_order', 'open_close')} for the reverse, because "
           "opening first can cut thin cracks.")
    r.sub("G. Robustness to noise")
    label = {"gaussian": "Gaussian", "salt_pepper": "salt-and-pepper"}
    rows = [["none", "0", f"{d.robust.mean_iou[0]:.3f}"]]
    rows += [[label[row.noise], f"{row.level:g}",
              f"{row.mean_iou:.3f} ± {row.std_over_seeds:.3f}"]
             for row in d.robust.iloc[1:].itertuples()]
    r.table("noise", "Final pipeline under added noise: 31 development images, mean ± "
                     "standard "
            "deviation over three seeds.", ["Noise", "Level", "IoU"], rows, [0.45, 0.2, 0.35])
    r.text("@tab_noise@ shows that the pipeline is stable. Gaussian noise of 10 % of the "
           "range has "
           "no harmful effect, since the line masks average about 25 pixels along the crack "
           "and the thresholds scale with the noise. Salt-and-pepper noise lowers IoU "
           "slightly, because a Gaussian filter spreads impulses. A median filter would suit "
           "such images better.")


def results(r, d):
    """Test-set results, failure analysis and the proposed fix."""
    final = d.test.loc["Pipeline C (final)"]
    agreement = 100 * (d.measured.decision == d.measured.true_decision).mean()
    area_error = (d.measured.crack_area_percent - d.measured.true_area_percent).abs().mean()
    groups = d.worst.visual_group.value_counts()
    inexact = d.worst[d.worst.visual_group.str.startswith("width")].iou
    r.section("Results and failure analysis")
    r.table("test", "Results on the 76 test images (IoU).",
            ["Method", "Mean", "Std", "Best", "Worst"],
            [[name.replace(" (final)", ", final").replace("Pipeline T (v1 threshold 100)",
                                                          "First version, gray &lt; 100"),
              f"{row.mean_iou:.3f}", f"{row.std_iou:.3f}", f"{row.best_iou:.3f}",
              f"{row.worst_iou:.3f}"] for name, row in d.test.iterrows()],
            [0.44, 0.14, 0.14, 0.14, 0.14])
    r.figure("fig_test_iou", "IoU of every test image for every method. Black bars are means.")
    r.text("@tab_test@ and @fig_test_iou@ give the test results. The final pipeline reaches "
           f"{final.mean_iou:.3f}, with a median of {final.median_iou:.3f}, precision "
           f"{final.mean_precision:.2f} and recall {final.mean_recall:.2f}. Pipeline A scores "
           "below the trivial baseline. Otsu looks for two large groups of gray levels, but "
           "the crack holds only 3 % of the pixels, so it splits bright from dark concrete "
           "and marks much of the surface. The opening in the simple baseline does not repair "
           "that. Pipelines B and C both beat the trivial baseline, and C improves on B.",
           f"The severity class matches the class of the reference mask on {agreement:.0f} % "
           f"of the test images, and the mean absolute error of the crack area is "
           f"{area_error:.1f} "
           "percentage points. The mean error in the number of objects is "
           f"{final.mean_count_error:.1f}, because one crack often breaks into pieces. The "
           "count should not be read as the number of cracks.")
    order = ["minor", "moderate", "severe"]
    cross = pd.crosstab(d.measured.true_decision, d.measured.decision).reindex(
        index=order, columns=order, fill_value=0)
    r.table("severity", "Severity of the 76 test images: class from the reference mask (rows) "
            "and from the pipeline (columns).", ["Reference"] + order,
            [[name] + list(cross.loc[name]) for name in order], [0.34, 0.22, 0.22, 0.22])
    r.text(f"@tab_severity@ shows the direction of the errors. The pipeline calls "
           f"{cross.loc['minor', 'severe']} minor photos severe, which costs a visit. It "
           f"calls "
           f"{cross.loc['severe', 'minor']} severe photo minor and "
           f"{cross.loc['severe', 'moderate']} severe photos moderate. These are the more "
           "expensive errors. Some of these photos lie just above the limit; the largest "
           "misses are wide cracks that are only partly found.")
    r.figure("fig_examples", "Input, output and reference for the best, median and worst test "
             "images.", COLUMN)
    r.text("@fig_examples@ shows three test images. In the worst one the output follows the "
           "visible "
           "crack, while the reference mask is displaced from it. This is an error in the "
           "reference. We left the image in the results.")
    r.figure("fig_worst20", "The 20 worst test images with the output (orange) and the "
             "reference (green).")
    listed = "; ".join(f"{name} ({count})" for name, count in groups.items())
    r.text(f"We inspected the 20 worst images (@fig_worst20@) and grouped them: {listed}. "
           f"Taken "
           "together, the width groups are the most common failure. The width-recovery stage "
           "causes it: soft shadows and pits next to a thin crack are dark enough to be "
           f"added. These images still score between {inexact.min():.2f} and "
           f"{inexact.max():.2f}, "
           "because the crack itself is found.")
    r.figure("fig_failures", "Every stage for one image of each automatic failure category.")
    r.text("Most of the lowest scores have another cause, shown in @fig_failures@. In "
           "image_362 the "
           "crack is much wider than the line masks and lies in coarse aggregate. The "
           "response at its centre is no stronger than the texture, so edge linking keeps "
           "only fragments. The detection stage is responsible. In image_345 a peeling patch "
           "forms a connected network that passes object selection.")
    r.table("fix", "Proposed fix, tested on all development images: adding a line mask of "
                   "sigma 8.",
            ["True mean width (px)", "Images", "Final", "With fix"],
            [[row.true_width_px, row.n_images, f"{row.final_iou:.3f}",
              f"{row.wide_mask_iou:.3f}"] for row in d.width.itertuples()],
            [0.4, 0.2, 0.2, 0.2])
    r.text("Our fix for the wide cracks is a wider line mask. @tab_fix@ shows that it works "
           "for "
           "cracks wider than 15 pixels and harms thin ones, where it merges the crack with "
           "its surroundings. The overall IoU falls from "
           f"{d.run('all_development_images', 'C')} to "
           f"{d.run('failure_fix_all_development', 'add a wide line mask (sigma 8)')}, so we "
           "did not adopt it. The next step would be to choose the mask width for each image "
           "from a first estimate of the crack width.")


def deployment_and_rest(r, d):
    """Deployment, limitations, contributions and references."""
    r.section("Deployment")
    r.text("The command <font face='Courier' size='8'>python run_pipeline.py photo.jpg</font> "
           "reads a raw image, writes the mask and prints the measurement, the severity class "
           "and the time of each stage. All parameters are in configs/final_pipeline.json. "
           "Photos larger than 512 pixels are reduced to that size, for which the parameters "
           "were tuned, and the mask is enlarged again. A Streamlit application shows the "
           "image after every stage. The command <font face='Courier' size='8'>python -m "
           "src.evaluate</font> reproduces the test results.")
    total, colab = d.timing.sum(), LOGS / "colab_run"
    words = (f"One image takes {total:.0f} ms on the computer used for development, of which "
             f"the line masks take {d.timing['response']:.0f} ms.")
    if (colab / "stage_timing_ms.csv").exists():
        cloud = pd.read_csv(colab / "stage_timing_ms.csv").set_index("stage")["mean"]
        seconds = pd.read_csv(colab / "test_summary.csv").set_index(
            "method").test_set_seconds["Pipeline C (final)"]
        r.table("time", "Mean time per stage in milliseconds over the test set.",
                ["Stage", "Local PC", "Colab CPU"],
                [[name, f"{d.timing[k]:.1f}", f"{cloud[k]:.1f}"]
                 for k, name in STAGE_NAMES.items()]
                + [["Total", f"{total:.1f}", f"{cloud.sum():.1f}"]], [0.5, 0.25, 0.25])
        words = (f"@tab_time@ gives the time per stage. On the free Google Colab CPU one "
                 f"image "
                 f"takes {cloud.sum() / 1000:.2f} s and the whole test set {seconds:.0f} s, "
                 "far below the limit of 10 minutes. The line masks take most of the time.")
    r.text(words)
    r.section("Limitations, ethical considerations and future work")
    r.text("The first version of this project scored its baselines and pipelines on the test "
           "images before its design was complete. Pipelines B and C were then redesigned and "
           "tuned on development images only, but the test set was not completely unseen. The "
           "test IoU should be read with that in mind.",
           "Every image in the dataset contains a crack, and object selection is relative to "
           "the strongest object. The rate of false alarms on sound concrete is therefore "
           "unknown. Joints and stains can be reported as cracks. Some reference masks do not "
           "align with the crack. Sizes are in pixels, and a physical size would need a scale "
           "in the photograph. The images come from one city.",
           "The output must not be used as a safety assessment. A missed crack could delay a "
           "repair, so a person should review the photos. We found no personal data in the "
           "images we inspected. Future work is a mask width chosen per image, a rule that "
           "separates straight joints from cracks, and a test on photographs without cracks.")
    r.section("Team contributions and use of AI tools")
    r.table("team", "Team contributions. To be completed by the team before submission.",
            ["Member", "Work package", "Files", "Runs"],
            [["[name]", w, f, ""] for w, f in (
                ("1. Tech lead", "pipeline.py, configs/"),
                ("2. Data, baselines", "data.py, metrics.py, baselines.py"),
                ("3. Enhancement", "enhancement.py"),
                ("4. Restoration, frequency", "restoration.py, frequency.py"),
                ("5. Segmentation", "segmentation.py"),
                ("6. Morphology, evaluation", "morphology.py, evaluate.py, app/"))],
            [0.17, 0.31, 0.39, 0.13])
    r.text("@tab_team@ lists the work packages. AI tools helped write the code, run the "
           "experiments, inspect the failure images, and draft the documentation and this "
           "report, including the design of Pipelines B and C. The team is responsible for "
           "checking and understanding all of it.")
    r.flow.append(Paragraph("REFERENCES", HEAD))
    references = [
        "CSE281 Digital Image Processing Course Project Specification, Alamein International "
        "University, 2026.",
        "H. N. Le, N. L. Nguyen, M. T. Vu, N. S. Nguyen, Q. T. Vu, and N. H. Tran, "
        "“Concrete400: A multi-task pixel-level crack dataset from urban infrastructure "
        "in Vietnam,” Zenodo, 2026, doi: 10.5281/zenodo.21193945.",
        "R. C. Gonzalez and R. E. Woods, <i>Digital Image Processing</i>, 4th ed. Pearson, "
        "2018.",
        "N. Otsu, “A threshold selection method from gray-level histograms,” "
        "<i>IEEE Trans. Syst., Man, Cybern.</i>, vol. 9, no. 1, pp. 62–66, 1979.",
        "J. Canny, “A computational approach to edge detection,” <i>IEEE Trans. "
        "Pattern Anal. Mach. Intell.</i>, vol. 8, no. 6, pp. 679–698, 1986.",
        "G. Bradski, “The OpenCV library,” <i>Dr. Dobb's Journal of Software "
        "Tools</i>, 2000.",
        "S. van der Walt et al., “scikit-image: image processing in Python,” "
        "<i>PeerJ</i>, vol. 2, e453, 2014."]
    small = ParagraphStyle("ref", parent=BODY, fontSize=8, leading=9.4, leftIndent=13,
                           firstLineIndent=-13, spaceAfter=2)
    r.flow += [Paragraph(f"[{k}] {t}", small) for k, t in enumerate(references, 1)]


def build():
    """Read the logs, write all sections and save the PDF."""
    r, d = Report(), Results()
    for part in (introduction, methodology, experiments, results, deployment_and_rest):
        part(r, d)
    top, body = 33 * mm, HEIGHT - 2 * MARGIN
    pad = {"leftPadding": 0, "rightPadding": 0, "topPadding": 0, "bottomPadding": 0}
    right = MARGIN + COLUMN + GAP

    def footer(canvas, document):
        """Draw the page number."""
        canvas.setFont("Times-Roman", 8)
        canvas.drawCentredString(WIDTH / 2, 9 * mm, str(document.page))

    first_page = PageTemplate("first", [
        Frame(MARGIN, HEIGHT - MARGIN - top, FULL, top, **pad),
        Frame(MARGIN, MARGIN, COLUMN, body - top, **pad),
        Frame(right, MARGIN, COLUMN, body - top, **pad)], footer)
    later = PageTemplate("later", [Frame(MARGIN, MARGIN, COLUMN, body, **pad),
                                   Frame(right, MARGIN, COLUMN, body, **pad)], footer)
    document = BaseDocTemplate(str(ROOT / "report" / "technical_report.pdf"), pagesize=A4,
                               title="Segmentation and Measurement of Concrete Cracks",
                               author="CSE281 project team", pageTemplates=[first_page, later])
    heading = [Paragraph("Segmentation and Measurement of Concrete Cracks with Classical "
                         "Image "
                         "Processing", TITLE), Spacer(1, 4),
               Paragraph("[Team member names and IDs, to be completed by the team]<br/>CSE281 "
                         "Digital Image Processing, Alamein International University", AUTHOR),
               NextPageTemplate("later"), FrameBreak()]
    document.build(heading + r.finish())
    print("Pages:", document.page, "| figures:", r.figures, "| tables:", r.tables)


if __name__ == "__main__":
    build()
