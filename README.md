# Concrete Crack Segmentation

CSE281 Digital Image Processing, Alamein International University.
Classical image processing only: no trained model of any kind.

## Problem

A municipal inspection engineer photographs concrete surfaces and must decide which ones to
visit first. The pipeline takes one photo and returns a binary crack mask, the crack area,
length and mean width in pixels, and a severity class (none, minor, moderate, severe).

A missed crack delays a repair, which is the expensive error. A false crack costs an
unnecessary visit. The primary metric is **IoU**, because it falls for both. Cracks cover only
3 % of the pixels, so plain accuracy would reward an empty mask.

## Results

Mean IoU. Parameters were chosen on the development images only.

| Method | Development (303) | Test (76) | Test std | Best | Worst |
|---|---:|---:|---:|---:|---:|
| Trivial baseline: gray < 127 | 0.155 | 0.183 | 0.133 | 0.621 | 0.011 |
| Simple baseline: Otsu + 3x3 opening | 0.086 | 0.086 | 0.068 | 0.393 | 0.016 |
| Pipeline A: contrast stretch, Otsu | 0.060 | 0.063 | 0.041 | 0.233 | 0.015 |
| Pipeline B: adds smoothing, flattening, line masks, edge linking | 0.449 | 0.453 | 0.177 | 0.770 | 0.000 |
| **Pipeline C (final): adds object selection, width recovery, morphology** | **0.561** | **0.615** | 0.188 | 0.893 | 0.056 |
| Pipeline T: first version, gray < 100 | 0.281 | 0.314 | 0.167 | 0.787 | 0.013 |

Pipeline A does worse than the trivial baseline. Cracks cover so few pixels that Otsu splits
the concrete texture instead of separating crack from background, and stretching the contrast
does not change that split.

**Test-set disclosure.** The first version of this project scored its baselines and pipelines
on the test images before its design was finished. The current Pipelines B and C were designed
and tuned on development images only, but the test set was not completely unseen by the team.

## Final pipeline

```text
RGB -> grayscale -> gamma 0.6 -> Gaussian 5x5 -> background (median 151) minus gray
    -> oriented line masks (12 angles, sigma 2 and 4) -> hysteresis edge linking (4, 5)
    -> object selection by extent and strength -> width recovery -> closing 5x5
    -> hole filling (up to 100 px) -> labelling and measurement -> severity class
```

Every parameter is in `configs/final_pipeline.json`, and the code reads it from there.

## Install

Python 3.10 to 3.13.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS or Linux
pip install -r requirements.txt
python data/download_dataset.py   # 332 MB from Zenodo, checksum verified
```

## Run

```bash
# One image: mask, measurement, severity and time per stage
python run_pipeline.py data/raw/Segmentation/Image/image_307.jpg --output mask.png

# Reproduce the final test metrics (one command)
python -m src.evaluate

# Development studies: tuning, ablations, robustness, restoration
python -m src.experiments --author "Your Name"

# All figures, NumPy verification, tests, demo
python -m src.figures
python -m src.verify_numpy
python -m pytest -q
streamlit run app/streamlit_app.py
```

## Google Colab

[Open the run-all notebook in Colab](https://colab.research.google.com/github/Abdelrahman2055/CrackVision/blob/main/notebooks/00_colab_run_all.ipynb)
with the free CPU runtime and choose *Run all*. The notebook gets this repository from GitHub,
installs the pinned packages, downloads the dataset, then runs the tests, the final evaluation,
the figures and the demo. The development studies take 46 minutes on the free CPU, so they are
off by default; set `FULL_EXPERIMENTS = True` to repeat them.
`notebooks/00_colab_run_all_executed.ipynb` holds the output of a full run.

## Repository

```text
run_pipeline.py          entry point: raw image in, mask and measurement out
configs/                 pipeline_a.json, pipeline_b.json, final_pipeline.json (Pipeline C)
data/                    download script; images are not stored in git
src/data.py              the only image loader, split, controlled degradation
src/metrics.py           MSE, PSNR, IoU, Dice, count error
src/numpy_ops.py         NumPy implementations; src/verify_numpy.py checks them
src/enhancement.py       point operations, smoothing, sharpening, background
src/restoration.py       mean-type and order-statistic filters
src/frequency.py         DFT spectrum, ideal, Butterworth and Gaussian filters
src/segmentation.py      edge, LoG and line masks, thresholds, edge linking
src/morphology.py        morphology, hole filling, object selection, measurement, decision
src/baselines.py         both baselines
src/pipeline.py          Pipelines A, B, C and the first-version pipelines
src/experiments.py       development studies; src/evaluate.py test metrics and failures
src/figures.py           every figure
notebooks/               Colab run-all notebook, its executed copy and six weekly notebooks;
                         the team's first notebooks (01, 02 and WEEK 11/) are kept as they were
experiments/             logs, figures; v1/ holds the first version's results
tests/                   unit and end-to-end tests
app/                     Streamlit demo
report/                  report, slides and the scripts that build them
docs/                    defense guide, contribution table
dataset/, results/       dataset note and baseline results from weeks 9 to 11
```

## Limitations

- Cracks wider than about 25 pixels in coarse aggregate are found only in part.
- Joints, stains and peeling patches can be kept as cracks.
- Some reference masks do not line up with the visible crack (clearest case: image_332).
- Every dataset image contains a crack, so the false-alarm rate on sound concrete is unknown.
- Area, length and width are in pixels. Millimetres would need a scale in the photo.
- All images come from one city. This is a course project, not a structural safety assessment.

## Dataset

Le, H. N., Nguyen, N. L., Vu, M. T., Nguyen, N. S., Vu, Q. T., and Tran, N. H., *Concrete400:
A Multi-Task Pixel-Level Crack Dataset from Urban Infrastructure in Vietnam*, Zenodo, 2026.
<https://doi.org/10.5281/zenodo.21193945>. Licence: CC BY 4.0. 379 photos of 512 x 512 pixels,
each with a pixel mask. Development: image_001 to image_303. Test: image_304 to image_379.

## AI assistance

AI tools helped write the code, the experiments, the documentation and the report, including
the design of Pipelines B and C. The team is responsible for understanding, running and
checking every line before the defense.
