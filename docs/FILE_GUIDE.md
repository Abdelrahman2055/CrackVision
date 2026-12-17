# Defense guide

## Notebooks

| Notebook | What it shows |
|---|---|
| `00_colab_run_all` | Every step on Colab, with the time of each. `_executed` is the saved full run |
| `01_week09` | Problem statement, dataset download, check of all 379 pairs |
| `02_week10` | Image analysis, findings and decisions, baselines, NumPy checks |
| `03_week11` | Point operations, sharpening, restoration, frequency domain |
| `04_week12` | Edge detectors, thresholds, morphology, pipelines stage by stage |
| `05_week13` | Tuning, ablations, robustness, test results, failures, proposed fix |
| `06_week14` | Final configuration, one unseen image, a failure case, stage times |

## Questions to be ready for

1. **Why does Pipeline A lose to a fixed threshold?** Otsu maximizes the separation between two
   large groups. Cracks are 3 % of the pixels, so it splits bright from dark concrete.
2. **Why subtract a median background?** A 151-pixel median ignores a crack, which covers less
   than half of the window, so only the slow lighting is removed.
3. **Why gamma 0.6?** It expands dark levels, so a crack in shadow gets a contrast closer to one
   in bright light. It raises development IoU from 0.547 to 0.560.
4. **What is a line mask?** A second derivative of a Gaussian across the line and a Gaussian
   along it. It averages about 25 pixels along the crack, so texture cancels out and the crack
   adds up. Sobel only sees 3 x 3 pixels.
5. **Why divide by the MAD?** The median absolute deviation measures texture strength. The same
   thresholds (4 and 5) then work on smooth and rough concrete, and under added noise.
6. **What does hysteresis do?** A weak pixel (above 4) stays only if it connects to a strong one
   (above 5). This is edge linking.
7. **Why is there a width-recovery stage?** The line mask marks the centre of the crack, while
   the reference marks its full width. Without this stage IoU falls from 0.560 to 0.486.
8. **What is the most common failure?** The crack is found but its width is wrong. The lowest
   scores come from cracks wider than the masks in coarse aggregate.
9. **Did the proposed fix work?** Only in part: a sigma 8 mask helps cracks wider than 15 pixels
   and hurts thin ones, so it was not adopted.
10. **Was the test set used for tuning?** Read the disclosure in the README and answer openly.

## Who should study which module

| Member | Role | Files | NumPy implementations to explain |
|---|---|---|---|
| Sohaib Ahmed Yahya | Team leader and coordination | pipeline.py, run_pipeline.py, configs/ | convolution_2d, output_size |
| Abdelrahman Mohamed Ibrahim | Dataset and image enhancement | data.py, baselines.py, enhancement.py | rgb_to_gray, fixed_threshold, histogram_equalize, mean_filter |
| Abdelrahman Ibrahim Abdelbary | Restoration and frequency domain | restoration.py, frequency.py | median_filter, alpha_trimmed, dft2, butterworth_lowpass |
| Youssef Medhat | Image segmentation | segmentation.py | sobel_magnitude, otsu_threshold, hysteresis |
| Abdelrahman Mohamed Mostafa | Morphology and measurement | morphology.py | erode, dilate |
| Esraa Gamal | Evaluation and documentation | metrics.py, evaluate.py, figures.py, app/ | fill_holes, label_components |
