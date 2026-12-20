# Crack-Detection
This project involves the detection of cracks on structural images by way of the use of OpenCV pre-processing, bottom-hat morphology, thresholding, contouring and feature extraction. Random forest is used for classification of cracks while linear regression is applied for the estimation of future crack growth.
# Wall crack detection and failure-time estimation

A Jupyter notebook that finds cracks in concrete surface photos with classical image processing, classifies them with a random forest, and projects crack growth to estimate when a wall may fail.

**Try the detector**

A synthetic wall patch runs through the same idea as the notebook: find pixels darker than their 15×15 neighbourhood (bottom-hat), then threshold.

Threshold: 30 Noise on the wall: 12

**2.4%** crack pixels

**6** segments (area > 20)

## What it does

Given a 227×227 photo of a concrete surface, the notebook answers three questions: is there a crack, how big is it, and how long until it becomes a problem.

| Stage | Method | Output |
| --- | --- | --- |
| Explore data | Pixel statistics, class histograms, box plots, correlation maps | Class balance and feature separation |
| Segment cracks | Grayscale, blur, bottom-hat, threshold, closing, skeleton, contours | Mask, numbered cracks, length in pixels |
| Classify | Random forest on 3 crack features | Crack / no crack |
| Forecast | Linear regression on smoothed crack area | Risk level and time to failure |

### Dataset

Two folders, `Positive` (cracked) and `Negative` (intact), with 20,000 images each, loaded from `archive.zip` into `dataset/`. The notebook samples 1,000 per class for feature analysis.

### Stack

Python, OpenCV, scikit-image, scikit-learn, NumPy, pandas, Matplotlib, Seaborn, Pillow.

## Crack segmentation pipeline

Select a step to see what it does and the code behind it.

1. 1\. Grayscale
2. 2\. Gaussian blur
3. 3\. Bottom-hat transform
4. 4\. Threshold
5. 5\. Morphological closing
6. 6\. Skeletonize
7. 7\. Contours
8. 8\. Features for the classifier
9. 9\. Classify and report

### 1. Grayscale

Colour is not needed to find dark cracks on a pale surface, so the image becomes one channel (227×227).

```
gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
```

## Results from the notebook run

**95.75%** random forest test accuracy (80/20 split, 2,000 images)

**4.45%** mean crack area, Positive

**1.11%** mean crack area, Negative

| Per-class average (100 images each) | Negative | Positive |
| --- | --- | --- |
| Crack segments | 3.08 | 3.18 |
| Crack pixels | 574.5 | 2,295.3 |
| Crack area % | 1.11 | 4.45 |
| Skeleton length (px) | 115.9 | 551.1 |

Area and length separate the classes clearly. Segment count barely differs (3.08 vs 3.18), so it adds little on its own.

### Growth forecast

The first run flagged High Risk with a predicted area of about 3,784 px² and a time-to-failure of 0. The second, faster run (300 images, 256×256 resize) reported about 1 day. See Limitations for why these numbers should not be read literally.

## Growth and failure simulator

This reproduces the notebook’s forecasting logic on made-up data so you can see how it behaves. It is illustrative only.

Failure threshold percentile: 85% Smoothing window: 30 steps

**–** risk level

**–** estimated time to failure

## Run it

```
pip install numpy pandas matplotlib seaborn pillow opencv-python scikit-image scikit-learn jupyter
```

```
project/
├── code2_project.ipynb
├── archive.zip        # dataset with Positive/ and Negative/ folders
├── dataset/           # created on first run
└── test.png           # any image for predict_crack()
```

1. Put `archive.zip` next to the notebook.
2. Run the cells top to bottom. The first cell extracts the zip and builds `feature_df`.
3. Predict on your own photo:

```
predict_crack("test.png")
# ✅ Crack Detected
# Total cracks detected: 9
# Crack 6 length: 810 pixels
```

The last cell is a self-contained fast version: it samples 300 images, resizes to 256×256, and runs the growth model end to end.

## Limitations to know about

**The time axis is simulated.** The images are independent photos, not one wall over time. The notebook sorts them by crack area and calls the rank “time”, so the growth curve rises by construction.

**The failure threshold comes from the same data.** It is a quantile (85th or 90th) of the smoothed area, and the line is fitted to that same series, so the crossing lands almost immediately. That is why the output is “0” or “1 day”. Try the simulator to see it.

**The classifier’s labels overlap its features.** The random forest uses area from the same threshold pipeline that makes cracks look dark, so 95.75% shows the features separate these two folders, not that it generalises to other walls or lighting.

### Small cleanups worth making

- A stray `cats_dogs_light` folder in the dataset adds 2 rows to the class counts. Filter to `Positive` and `Negative`.
- Time units drift between cells (weeks, days, “1 step = 1 month” comment). Pick one.
- `fillna(method='bfill')` is deprecated; use `.bfill()`, as the last cell does.
- Bare `except:` blocks hide failed images. Catch specific errors and count skips.
- For real forecasting, use repeated photos of the same wall with timestamps.

Generated from the notebook’s code and recorded outputs.
