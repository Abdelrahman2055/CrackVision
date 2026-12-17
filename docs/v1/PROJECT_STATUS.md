# Project Status

## Completed in this package
- Audited the supplied Concrete400 archive and verified 379/379 image-mask pairs.
- Confirmed 512×512 RGB images, JPEG masks, and the documented `mask > 127` crack rule.
- Implemented modular data, metrics, enhancement, restoration, frequency, segmentation, morphology, baseline, pipeline and evaluation modules.
- Implemented three comparative classical pipelines (A/B/C) and selected a development-tuned threshold configuration (T).
- Created six weekly Colab notebooks (Weeks 09–14), with English Markdown explanations and Arabic translations immediately before each code cell.
- Added NumPy convolution/mean-filter/Otsu implementations and automated tests (3 passing in the build environment).
- Ran an initial 76-image comparison and a development-only threshold sweep on all 303 development images.
- Selected threshold 100 using development IoU and evaluated it on the 76-image held-out set.
- Exported per-image metrics, CSV experiment logs, figures, a 10-page report, a 11-slide PowerPoint and an animated HTML deck.
- Added a Streamlit demonstration and a CLI entry point.

## Measured selected result
- Development mean IoU, threshold 100: 0.2812 (303 images).
- Held-out mean IoU, threshold 100: 0.3139 (76 images).
- Initial held-out threshold-127 mean IoU: 0.1831 (76 images).

## Important caveats
- The final IoU remains modest; the output is an educational prototype and must not be represented as structural safety certification.
- The 20 lowest-IoU Pipeline C cases have been exported for visual failure review. The dominant visible issue is texture-driven false positives and incomplete detection of thin cracks.
- Week 13 includes reproducible kernel-size, frequency-cutoff, threshold-method, morphology, ablation and noise-robustness cells. Run the full notebook sequence in the target free Colab CPU runtime and retain the resulting logs before submission.
- The report's main body records the initial benchmark; Appendix A records the subsequently selected threshold-100 result and supersedes the provisional statement in the main text.
- AI assistance disclosure is included in the report and README. Every team member must understand and verify the submitted code.
