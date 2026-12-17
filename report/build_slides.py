"""Build report/final_presentation.pptx and report/animated_presentation.html.

Both files come from the same slide list, and every result is read from experiments/logs/.
Run: python report/build_slides.py     (needs requirements-dev.txt)
"""
import json
import base64
import html
import re
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Pt

ROOT = Path(__file__).resolve().parents[1]
TEAM = json.loads((ROOT / "report" / "team.json").read_text(encoding="utf-8"))
LOGS, FIGURES = ROOT / "experiments" / "logs", ROOT / "experiments" / "figures"
NAVY, PANEL, TEAL, WHITE, MUTED, ORANGE = ("0C1D30", "143048", "24BEB1", "F4F8FA", "A0B4C2",
                                           "FFA753")
FOOTER = "CSE281  /  CONCRETE CRACK SEGMENTATION"


def crop(name, box, target):
    """Save a part of a figure, given as fractions (left, top, right, bottom)."""
    image = Image.open(FIGURES / f"{name}.png")
    w, h = image.size
    image.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h))).save(
        FIGURES / f"{target}.png")
    return target


def slide_list():
    """Return the slides as dictionaries filled with the logged results."""
    test = pd.read_csv(LOGS / "test_summary.csv").set_index("method")
    log = pd.read_csv(LOGS / "experiment_log.csv")
    stats = pd.read_csv(LOGS / "development_image_statistics.csv")
    checks = pd.read_csv(LOGS / "numpy_verification.csv")
    worst = pd.read_csv(LOGS / "test_worst20_failures.csv").visual_group.value_counts()
    operations = checks[checks.library.notna()]
    final = test.loc["Pipeline C (final)"]
    every = log[log.study == "all_development_images"].set_index("method").development_iou
    ablation = log[log.study == "ablation"].set_index("method").development_iou
    full = log[log.study == "reference"].development_iou.iloc[0]
    colab = LOGS / "colab_run"
    source = colab if (colab / "stage_timing_ms.csv").exists() else LOGS
    stage = pd.read_csv(source / "stage_timing_ms.csv").set_index("stage")["mean"]
    seconds = pd.read_csv(source / "test_summary.csv").set_index(
        "method").test_set_seconds["Pipeline C (final)"]
    machine = "free Colab CPU" if source == colab else "local computer"

    def pipeline(letter, name):
        """Development and test IoU of one pipeline as text."""
        return (f"Development IoU {every[letter]:.3f}  |  test IoU "
                f"{test.loc[name].mean_iou:.3f}")

    width = sum(count for name, count in worst.items() if name.startswith("width"))
    return [
        {"kicker": "CSE281 / Digital Image Processing",
         "title": "Concrete crack segmentation",
         "lead": "Finding and measuring cracks in photographs of concrete with classical "
                 "image processing",
         "picture": crop("fig_examples", (0, 0, 1, 0.335), "slide_best"),
         "note": "Introduce the team. Each member says which part they built."},
        {"kicker": "01 / Problem",
         "title": "Which concrete surface needs a visit first?",
         "lead": "User: a municipal inspection engineer with many photographs.",
         "cards": [("Input", "512 x 512 RGB photo"), ("Output", "Binary crack mask"),
                   ("Measure", "Area, length, width"), ("Decide", "Minor, moderate, severe")],
         "end": "A missed crack delays a repair. A false crack costs a visit. We score masks "
                "with intersection over union (IoU).",
         "note": "State the cost of each error and why accuracy would mislead: an empty mask "
                 "is about 97 % accurate."},
        {"kicker": "02 / Images",
         "title": "Cracks are thin, rare and hard to separate by gray level",
         "lead": "Concrete400: 303 development images for all tuning, 76 test images.",
         "cards": [(f"{stats.crack_percent.mean():.1f} %", "of the pixels are crack"),
                   (f"{stats.illumination_range.mean():.0f} levels",
                    "lighting change per image"),
                   (f"{stats.crack_contrast.mean():.0f} levels", "mean crack contrast"),
                   (f"{stats.crack_contrast.min():.0f} levels",
                    "contrast in the worst image")],
         "end": "Decision: remove the lighting first, then look for the shape of a thin dark "
                "line.",
         "note": "Show the histogram of a typical and a difficult image (report, Fig. 1)."},
        {"kicker": "03 / Approach",
         "title": "Three pipelines, one question each",
         "lead": "Each one adds an idea, so the gain of the idea can be measured.",
         "cards": [("Pipeline A", "Is gray level enough? Contrast stretch and Otsu. "
                    + pipeline("A", "Pipeline A")),
                   ("Pipeline B", "Does line shape help? Background removal, line masks, edge "
                    "linking. " + pipeline("B", "Pipeline B")),
                   ("Pipeline C", "Do objects help? Selection, width recovery and morphology. "
                    + pipeline("C", "Pipeline C (final)"))],
         "end": "Otsu fails because it looks for two large groups, and the crack is tiny.",
         "note": "Explain why Pipeline A scores below the fixed threshold."},
        {"kicker": "04 / Final pipeline",
         "title": "Every stage removes one kind of error",
         "picture": crop("fig_stages", (0, 0.5, 1, 1), "slide_stages"),
         "points": ["Background median 151 cancels the lighting",
                    "Line masks at 12 angles and 2 widths average out the grain",
                    "Two thresholds (4 and 5) link weak parts to strong ones",
                    "Object selection drops short fragments",
                    "Width recovery and closing restore the full crack"],
         "note": "Walk through the images from left to right, top row first."},
        {"kicker": "05 / NumPy",
         "title": "We checked our own implementations against the library",
         "lead": "Same input, same border rule, one value worked out by hand for each.",
         "cards": [(f"{len(operations)}", "operations written in NumPy"),
                   (f"{int(operations.max_abs_diff.eq(0).sum())}",
                    "match the library exactly"),
                   ("< 0.0001", "largest difference in the others")],
         "end": "Example: the window 10, 20, 30, 40, 60, 70, 80, 90, 255 has median 60 and "
                "mean 73. The impulse moves the mean, not the median.",
         "note": "Each member should be ready to work out one operation on paper."},
        {"kicker": "06 / Experiments",
         "title": "Background, line masks and object selection matter most",
         "picture": "fig_ablation",
         "points": [f"{len(log)} logged runs, all on development images",
                    f"Without flattening: {ablation['without background flattening']:.2f} "
                    f"instead of {full:.2f}",
                    f"Sobel instead of line masks: "
                    f"{ablation['Sobel instead of line masks']:.2f}",
                    "Gamma and morphology add only about 0.01 each"],
         "note": "Each bar removes or replaces exactly one stage."},
        {"kicker": "07 / Results",
         "title": f"Test IoU {final.mean_iou:.3f}, against "
         f"{test.loc['Trivial (127)'].mean_iou:.3f} for the best baseline",
         "picture": "fig_test_iou",
         "points": [f"Standard deviation {final.std_iou:.2f}, median {final.median_iou:.2f}",
                    f"Precision {final.mean_precision:.2f}, recall {final.mean_recall:.2f}",
                    f"Best {final.best_iou:.2f}, worst {final.worst_iou:.2f}",
                    "The first version of the project had already scored this test set"],
         "note": "Say openly that the test set was not completely unseen."},
        {"kicker": "08 / Failures",
         "title": "Wide cracks in coarse stone are the worst cases",
         "picture": crop("fig_worst20", (0, 0, 1, 0.408), "slide_worst"),
         "points": ["Orange is our output and green is the reference",
                    f"{width} of the 20 worst: crack found, width wrong",
                    f"{worst['wide crack in coarse texture']} of 20: wide crack lost in the "
                    "texture",
                    f"{worst['reference mask misaligned']} of 20: the reference is displaced",
                    "A wider mask helps wide cracks but hurts thin ones, so it is not used"],
         "note": "Image 332 has the lowest score, but the output follows the visible crack."},
        {"kicker": "09 / Deployment",
         "title": "One command from photo to decision",
         "lead": "python run_pipeline.py photo.jpg   or   streamlit run app/streamlit_app.py",
         "cards": [(f"{stage.sum() / 1000:.2f} s", f"per image on the {machine}"),
                   (f"{seconds:.0f} s", "for the test set, limit 600 s"),
                   (f"{100 * stage['response'] / stage.sum():.0f} %",
                    "of the time is the line masks")],
         "end": "Live demo: upload a photo and see the image after every stage.",
         "note": "Have one prepared photo ready in case the upload is slow."},
        {"kicker": "10 / Lessons",
         "title": "Look at the images first, then measure every idea",
         "points": ["Simple local shape beat every global threshold",
                    "More stages helped only when an ablation showed it",
                    "Not tested: photographs without any crack, and cities other than Hanoi",
                    "Sizes are in pixels, and the output is no safety assessment",
                    "Next: choose the mask width for each image"],
         "note": "Close with one lesson from each member."}]


def text(slide, x, y, w, h, content, size, color=WHITE, bold=False):
    """Add a wrapped text box; a list becomes one paragraph per item."""
    frame = slide.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h)).text_frame
    frame.word_wrap = True
    for k, line in enumerate(content if isinstance(content, list) else [content]):
        paragraph = frame.paragraphs[0] if k == 0 else frame.add_paragraph()
        paragraph.space_after = Pt(9 if isinstance(content, list) else 0)
        run = paragraph.add_run()
        run.text = line
        run.font.size, run.font.bold, run.font.name = Pt(size), bold, "Aptos"
        run.font.color.rgb = RGBColor.from_string(color)


def picture(slide, name, x, y, w, h):
    """Place a figure on a white panel, scaled to fit inside the given box."""
    path = FIGURES / f"{name}.png"
    iw, ih = Image.open(path).size
    scale = min((w - 12) / iw, (h - 12) / ih)
    pw, ph = iw * scale, ih * scale
    panel = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Pt(x), Pt(y), Pt(pw + 12), Pt(ph + 12))
    panel.fill.solid()
    panel.fill.fore_color.rgb = RGBColor(255, 255, 255)
    panel.line.fill.background()
    slide.shapes.add_picture(str(path), Pt(x + 6), Pt(y + 6), Pt(pw), Pt(ph))


def build_pptx(slides):
    """Write the PowerPoint file in the style of the first version."""
    deck = Presentation()
    deck.slide_width, deck.slide_height = Pt(960), Pt(540)
    for number, item in enumerate(slides, 1):
        slide = deck.slides.add_slide(deck.slide_layouts[5])
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = RGBColor.from_string(NAVY)
        first = number == 1
        title = slide.shapes.title
        title.left, title.top = Pt(40), Pt(150 if first else 48)
        title.width, title.height = Pt(400 if first else 880), Pt(120 if first else 56)
        title.text = item["title"]
        run = title.text_frame.paragraphs[0].runs[0]
        title.text_frame.paragraphs[0].alignment = 1
        run.font.size, run.font.bold, run.font.name = Pt(42 if first else 28), True, "Aptos"
        run.font.color.rgb = RGBColor.from_string(WHITE)
        text(slide, 40, 24, 800, 22, item["kicker"].upper(), 12, TEAL, True)
        if first:
            text(slide, 40, 290, 380, 80, item["lead"], 18, MUTED)
            for k, member in enumerate(TEAM):
                text(slide, 40 + 440 * (k // 3), 446 + 22 * (k % 3), 430, 22,
                     f"{member['name']}  |  {member['role']}", 13, ORANGE)
            picture(slide, item["picture"], 455, 175, 470, 260)
        elif "lead" in item:
            text(slide, 40, 106, 880, 30, item["lead"], 16, MUTED)
        if "cards" in item:
            count = len(item["cards"])
            tall = max(len(body) for _, body in item["cards"]) > 60
            w = (880 - 20 * (count - 1)) / count
            for k, (head, body) in enumerate(item["cards"]):
                x = 40 + k * (w + 20)
                card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Pt(x), Pt(165),
                                              Pt(w), Pt(200 if tall else 130))
                card.adjustments[0] = 0.08
                card.fill.solid()
                card.fill.fore_color.rgb = RGBColor.from_string(PANEL)
                card.line.fill.background()
                text(slide, x + 12, 182, w - 24, 44, head, 26, TEAL, True)
                sentences = re.split(r"(?<=[.?]) (?=[A-Z])", body)
                text(slide, x + 12, 232, w - 24, 125, sentences, 16)
        if "points" in item:
            wide = "picture" not in item
            if not wide:
                picture(slide, item["picture"], 40, 125, 560, 370)
            text(slide, 40 if wide else 620, 125, 880 if wide else 305, 370, item["points"],
                 22 if wide else 17)
        if "end" in item:
            text(slide, 40, 395 if tall else 335, 880, 80, item["end"], 18, ORANGE, True)
        if not first:
            text(slide, 40, 508, 600, 20, FOOTER, 10, MUTED)
            text(slide, 880, 508, 45, 20, f"{number:02d}", 10, TEAL, True)
        slide.notes_slide.notes_text_frame.text = item["note"]
    deck.save(ROOT / "report" / "final_presentation.pptx")


def build_html(slides):
    """Write the same slides into the animated page, keeping its style and script."""
    path = ROOT / "report" / "animated_presentation.html"
    page = path.read_text(encoding="utf-8")
    sections = []
    for number, item in enumerate(slides, 1):
        e = html.escape
        tag = "h1" if number == 1 else "h2"
        parts = [f'<div class="kicker">{e(item["kicker"])}</div>',
                 f'<{tag}>{e(item["title"])}</{tag}>']
        if "lead" in item:
            parts.append(f"<p>{e(item['lead'])}</p>")
        if number == 1:
            parts.append('<p class="orange" style="font-size:clamp(12px,1.2vw,17px)">'
                         + "<br>".join(e(f"{m['name']} | {m['role']}") for m in TEAM)
                         + "</p>")
        if "cards" in item:
            cards = "".join(f'<div class="card"><strong>{e(a)}</strong>'
                            f"<span>{e(b)}</span></div>"
                            for a, b in item["cards"])
            parts.append(f'<div class="grid">{cards}</div>')
        points = "".join(f"<li>{e(p)}</li>" for p in item.get("points", []))
        if "picture" in item:
            data = base64.b64encode((FIGURES / f"{item['picture']}.png").read_bytes()).decode()
            image = (f'<img class="chart" src="data:image/png;base64,{data}" '
                     f'alt="{e(item["title"])}">')
            parts.append(f'<div class="two">{image}<ul>{points}</ul></div>')
        elif points:
            parts.append(f"<ul>{points}</ul>")
        if "end" in item:
            parts.append(f'<p class="orange">{e(item["end"])}</p>')
        parts.append(f'<div class="footer"><span>{FOOTER}</span>'
                     f"<span>{number:02d} / {len(slides)}</span></div>")
        active = " active" if number == 1 else ""
        sections.append(f'<section class="slide{active}">{"".join(parts)}</section>')
    start, stop = page.index('<section class="slide'), page.index('<div class="controls">')
    page = page[:start] + "\n".join(sections) + "\n" + page[stop:]
    style = ("ul{font-size:clamp(16px,1.6vw,23px);line-height:1.5;padding-left:1.2em}"
             "li{margin-bottom:1vh}.chart{max-height:56vh;width:auto;max-width:100%;"
             "background:#fff}")
    if style not in page:
        page = page.replace("</style>", style + "\n</style>")
    path.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    content = slide_list()
    build_pptx(content)
    build_html(content)
    print("Slides:", len(content))
