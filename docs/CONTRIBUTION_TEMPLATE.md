# Team and work packages

Each member is responsible for the files, runs and NumPy operations in their row and explains them
in the defense. The table shows responsibility; the commit history shows who committed what. Run
numbers refer to `experiments/logs/experiment_log.csv`. The report reads the names from
`report/team.json`.

| Member | Student ID | Work package | Files | Runs | NumPy implementations |
|---|---|---|---|---|---|
| Sohaib Ahmed Yahya | 23101408 | Team leader and coordination | pipeline.py, run_pipeline.py, configs/ | R012, R089-R106 | convolution_2d, output_size |
| Abdelrahman Mohamed Ibrahim | 23101417 | Dataset and image enhancement | data.py, baselines.py, enhancement.py | R001-R008, R013-R018, R025-R033 | rgb_to_gray, fixed_threshold, histogram_equalize, mean_filter |
| Abdelrahman Ibrahim Abdelbary | 23101411 | Restoration and frequency domain | restoration.py, frequency.py | R019-R024 | median_filter, alpha_trimmed, dft2, butterworth_lowpass |
| Youssef Medhat | 22101129 | Image segmentation | segmentation.py | R034-R055 | sobel_magnitude, otsu_threshold, hysteresis |
| Abdelrahman Mohamed Mostafa | 24100419 | Morphology and measurement | morphology.py | R056-R079 | erode, dilate |
| Esraa Gamal | 24100502 | Evaluation and documentation | metrics.py, evaluate.py, figures.py, app/ | R009-R011, R080-R088 | fill_holes, label_components |
