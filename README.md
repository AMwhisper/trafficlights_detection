# Traffic Light State Recognition with Classical Machine Learning

EECE 5644 (Machine Learning and Pattern Recognition), Fall 2026 — Term Project
**Team:** Jingqi Mei, Andrew Chen

## Overview

This project classifies cropped traffic lights from the [LISA Traffic Light Dataset](https://www.kaggle.com/datasets/mbornoe/lisa-traffic-light-dataset) into six classes: `go`, `goLeft`, `stop`, `stopLeft`, `warning`, `warningLeft`. Instead of deep learning, we use hand-crafted features (color histograms, position, red dominance, HOG) with classical classifiers (Gaussian Bayes, GMM, logistic regression, k-NN, SVM, random forest).

Two aspects set the project apart from typical approaches on this dataset:

- **Leakage-free evaluation.** The data are continuous video, so consecutive frames are nearly identical. All splits are made at the clip level, never at the frame level.
- **Error decomposition and risk.** Errors are split into *color-state errors* (e.g., stop predicted as go) and *shape errors* (e.g., goLeft predicted as go), and a Bayes minimum-risk rule is used to penalize the most dangerous mistakes.

## Repository Structure

```
trafficlights_detection/
├── data/                          # LISA dataset (NOT tracked by git, download manually)
├── cache/                         # cached patches and features (NOT tracked by git)
├── splits/
│   ├── annotations_clean.csv      # cleaned training labels + fixed CV folds (tracked by git)
│   └── annotations_test.csv       # cleaned test labels, no folds (tracked by git)
├── results/                       # result tables and out-of-fold posteriors (oof_*.npz);
│                                  #   cv_cache/ is a local run cache (NOT tracked by git)
├── src/
│   ├── evaluation/                # shared scoring code (Python package)
│   │   ├── evaluate.py            # metrics, error decomposition, loss matrix, minimum-risk rule
│   │   └── cv_runner.py           # load_data, build_pipeline, run_cv, pooled_metrics, save_oof
│   ├── models/                    # classifiers (Python package)
│   │   ├── gaussian_model.py      # Gaussian class-conditional classifier (full/diag/shrinkage/RDA, ...)
│   │   └── gmm_model.py           # per-class GMM classifier
│   ├── exploration/
│   │   └── data_exploration.ipynb # exploratory data analysis
│   ├── features/
│   │   ├── hog.ipynb              # main feature pipeline: all features, fixed folds, ablation, export
│   │   └── test_features.ipynb    # test package built with the frozen pipeline
│   ├── experiments/
│   │   ├── 01_pca_study.ipynb     # PCA study
│   │   ├── 02_generative_models.ipynb  # Gaussian / RDA / GMM, minimum-risk, error analysis
│   │   └── discriminative_models.ipynb # tuned LR / k-NN / SVM / RF, comparison, minimum-risk
│   └── archive/                   # superseded early experiments, kept for the record
│       ├── baseline.ipynb         # color histogram + logistic regression baseline
│       └── color_position.ipynb   # feature experiment: color + position
├── FEATURES.md                    # description of the shared features and folds
├── .gitignore
└── README.md
```

The notebooks under `src/archive/` are superseded by `src/features/hog.ipynb`, which reproduces all feature sets from one cache.

**Paths and imports.** Every notebook starts by switching its working directory to the repository root, wherever it is opened from, so `data/`, `cache/`, `splits/` and `results/` are always relative to the root. The shared code is imported as a package, e.g. `from src.evaluation.cv_runner import load_data` and `from src.models.gaussian_model import GaussianBayesClassifier`.

## Getting the Data

The dataset is several GB and contains ~44,000 files, so it is **not included in this repository**. Each team member must download it manually.

1. Download the dataset from Kaggle: <https://www.kaggle.com/datasets/mbornoe/lisa-traffic-light-dataset>
   - **Option A (browser):** click *Download*, then unzip the archive.
   - **Option B (Kaggle CLI):** after setting up your Kaggle API credentials, run
     ```bash
     kaggle datasets download -d mbornoe/lisa-traffic-light-dataset -p data --unzip
     ```
2. Place the contents in `data/` at the project root so that the layout looks like this:

```
data/
├── Annotations/
│   └── Annotations/             # frameAnnotationsBOX.csv files for every clip
├── daySequence1/
├── daySequence2/
├── dayTrain/
├── nightSequence1/
├── nightSequence2/
├── nightTrain/
├── sample-dayClip6/             # duplicate of dayTrain/dayClip6, not used
└── sample-nightClip1/           # duplicate of nightTrain/nightClip1, not used
```

The folder name and nesting matter: the notebooks look for annotations in `data/Annotations/Annotations/`. The `sample-*` folders are duplicates shipped with the dataset and are excluded by the code; you may delete them.

`data/` and `cache/` are listed in `.gitignore`. Please do not commit any data or cached files. Cached files that need to be shared are exchanged via a shared drive (see `FEATURES.md`).

**If you only work on models**, you do not need the raw dataset: the shared feature file plus `splits/annotations_clean.csv` are enough.

## Environment Setup

We use a conda environment named `LISA` with Python 3.10.

```bash
conda create -n LISA python=3.10
conda activate LISA
python -m pip install numpy pandas matplotlib opencv-python-headless scikit-learn scikit-image ipykernel
```

Notes:

- Install OpenCV with **pip** as `opencv-python-headless`. This name does not exist on the default conda channel. Do not install `opencv-python` and `opencv-python-headless` at the same time, since they conflict.
- In VS Code or Jupyter, select the `LISA` environment as the notebook kernel.
- The first `import matplotlib.pyplot` may take a minute while matplotlib builds its font cache. This happens only once.

## Frozen Pipeline Parameters

All shared results use the following settings. Changing any of them invalidates the shared features, folds, and results.

| Parameter | Value | Meaning |
|---|---|---|
| `K_SUBSAMPLE` | 5 | Keep every 5th frame of each clip |
| `MIN_H` | 5 | Drop boxes shorter than 5 px |
| `PATCH_WH` | (16, 32) | Resized patch size (width × height) |
| `N_FOLDS` | 5 | Clip-level folds, one night clip per fold |
| HOG | 9 orientations, 4 × 4 cells, 2 × 2 blocks | Computed on the V channel |

## Notebooks

### `src/exploration/data_exploration.ipynb`

Exploratory data analysis. Each section ends with a **Decision** cell recording the pipeline parameter it determines, and the notebook ends with a summary table to fill in. Run the cells in order, since later cells depend on variables defined earlier (`ann`, `crop`, ...).

Sections 1–5 only read the annotation CSVs and run in seconds. Sections 6–7 read image files and take longer.

| Section | What it does | What it decides |
|---|---|---|
| 1. Load annotations | Reads every `frameAnnotationsBOX.csv` into one table `ann`, adding the clip name, train/test split, and day/night flag. | — |
| 2. Integrity checks | Counts invalid boxes, boxes touching the frame border, duplicate rows, and tags outside the six classes (e.g., `goForward`). | Which rows/tags to drop or merge |
| 3. Class distribution | Class counts per clip, per day/night, and per train/test; number of training clips containing each class. | Number of CV folds and fold assignment |
| 4. Box size and shape | Histograms of box height, width, and aspect ratio; per-class size percentiles. | Patch size and minimum box height |
| 5. Temporal redundancy | Frames and boxes per clip; number of physical lights (tracks) and boxes per track. | Frame subsampling step |
| 6. Visual inspection | Indexes all frames, crops lights with a 15% margin, and shows random samples per class (day, night, and the smallest 10% of boxes). | Label-noise estimate; size at which arrows become unreadable |
| 7. Color feature preview | Hue histograms of lit pixels (high saturation and brightness) for go/stop/warning, day vs. night. | Hue encoding (red wraps around 0/179); evidence for GMMs |

### `src/archive/baseline.ipynb`

The first reference result: a 35-dimensional color-only feature (18-bin hue histogram of lit pixels, saturation and value histograms, lit-pixel fraction) with class-weighted logistic regression. It uses only the 18 training clips and grouped cross-validation by clip, and reports pooled out-of-fold metrics and the error decomposition.

This notebook uses the earlier 6-fold `StratifiedGroupKFold` split. Its numbers are kept for the record, but **the official results use the fixed 5-fold split in `hog.ipynb`**, where the baseline is reproduced as the "color" feature set.

### `src/archive/color_position.ipynb`

Feature experiment that adds 4 position features (brightness share of the top/middle/bottom thirds, height of the brightest pixels) to the color features. It showed that position resolves most red/yellow confusion. Superseded by `hog.ipynb`.

### `src/features/hog.ipynb`

The main feature pipeline, producing all shared data for the modeling stage.

1. **Load and filter** the training annotations with the frozen parameters.
2. **Crop and cache patches**: each frame is read once, every box is cropped and resized to 16 × 32, and all patches are saved to `cache/patches_*.npz`. Later feature changes take seconds instead of re-reading frames.
3. **Feature functions**: color (35), position (4), red dominance (2), and HOG (756), for 797 features in total.
4. **Fixed 5-fold assignment**: one night clip per fold, day clips assigned by a random search that balances fold sizes and class presence (using labels only, never model results). Stored in `ann["fold"]`.
5. **Ablation**: logistic regression on five feature sets (color, + position, + red, HOG only, all), with pooled OOF metrics, per-fold macro-F1, and the error decomposition.
6. **Analysis**: confusion matrix, day/night breakdown, per-clip error table, and visualization of misclassified patches.
7. **Export**: writes `splits/annotations_clean.csv` and `cache/features_color_pos_red_hog.npz` for the teammate. See `FEATURES.md` for the file formats.

### `src/features/test_features.ipynb`

Builds the held-out test package (`daySequence1/2`, `nightSequence1/2`) with the frozen pipeline: same filters, subsampling, patches and feature functions as `hog.ipynb`. It recomputes the training features with its own code and asserts they match the shared file exactly, then writes `splits/annotations_test.csv` (11,502 rows, no folds) and the test patches and features to `cache/`. It reports train vs. test label distributions and feature shifts but trains no model.

### `src/experiments/01_pca_study.ipynb` and `src/experiments/02_generative_models.ipynb`

PCA study (dimension, global vs. HOG-only PCA) and the generative models: Gaussian class-conditional models with full / diagonal / shrinkage / tied / RDA covariances and per-class GMMs, minimum-risk decisions and error analysis. The frozen generative configuration is documented in notebook 02.

### `src/experiments/discriminative_models.ipynb`

Logistic regression, k-NN, SVM and random forest, each tuned over a small grid through the shared `run_cv`, then compared with the frozen generative model on the same folds:

1. Grids per family; complete CV outputs are cached in `results/cv_cache/` (keyed by label and a hash of all parameters), out-of-fold posteriors are saved as `results/oof_*.npz`.
2. Best configuration per family vs. Gaussian RDA (`results/comparison_all_models.csv`), with per-fold macro-F1.
3. Probability quality (log loss, Brier, reliability). Only logistic regression's posteriors are corrected from balanced to empirical priors: SVC's Platt scaling is already fit to the empirical class frequencies and random forest keeps only part of the class weighting, and the notebook checks this choice against the log loss.
4. Minimum-risk sweep over the red → green cost (`results/minrisk_sweep_all_models.csv`) and error analysis of the best discriminative model (day/night, box height, agreement with the generative model).

## Results So Far

Logistic regression (`StandardScaler`, `class_weight="balanced"`), pooled out-of-fold over the fixed 5 folds of the 18 training clips:

| Features | Macro-F1 | Balanced acc. | Color error | Shape error | Red → green |
|---|---|---|---|---|---|
| Color | 0.390 | 0.463 | 12.4% | 26.6% | 6.2% |
| + Position | 0.468 | 0.511 | 4.7% | 28.2% | 3.6% |
| + Red dominance | 0.487 | 0.534 | 3.2% | 28.0% | 2.0% |
| HOG only | **0.611** | **0.640** | 2.8% | 14.2% | 1.8% |
| All features | 0.604 | 0.599 | **1.2%** | **14.1%** | **0.5%** |

Key findings so far:

- **Position resolves red/yellow confusion.** Red and amber have adjacent hues and are often confused in daylight; the vertical position of the lit lamp separates them.
- **Background causes shortcut learning.** In some daytime clips, saturated blue sky passes the lit-pixel threshold and is confused with blue-green lamps, pulling red arrows toward `goLeft`. The red-dominance feature is immune to this, because sky is never red-dominant. Cropping the box center instead was a negative result: it removed sky but also damaged arrow-shape cues.
- **HOG fixes most shape errors** and also infers color implicitly from lamp position. It also makes results more stable across folds.
- **Some errors are not recoverable from pixels**, e.g. LED lights captured while off (flicker) and heavily overexposed or color-shifted frames in `dayClip13`.

### Model comparison

Best configuration of each family, pooled out-of-fold over the fixed 5 folds (`results/comparison_all_models.csv`, `results/minrisk_sweep_all_models.csv`):

| Model | Configuration | Macro-F1 | Fold mean ± std | Color error | Shape error | Red → green | Red → green, min-risk (cost 20) |
|---|---|---|---|---|---|---|---|
| Logistic regression | C = 0.01, balanced, global PCA 64 | 0.639 | 0.609 ± 0.099 | 2.0% | 13.0% | 0.77% | 0.06% |
| k-NN | k = 15, distance-weighted, global PCA 64 | 0.617 | 0.574 ± 0.073 | 1.0% | 10.7% | 0.11% | 0.02% |
| SVM | RBF, C = 10, balanced, global PCA 64 | 0.662 | **0.632 ± 0.054** | 0.8% | 10.5% | 0.15% | 0.04% |
| Random forest | 300 trees, min leaf 5, √p features, no PCA | 0.605 | 0.569 ± 0.098 | **0.7%** | 10.2% | 0.34% | 0.00% |
| Gaussian RDA (generative) | λ = 0.9, global PCA 32, empirical priors | **0.700** | 0.625 ± 0.148 | 1.2% | **8.1%** | **0.11%** | 0.08% |

- Each row is the best of its own grid on the same folds, which is slightly optimistic for every family; the unbiased comparison is the one-time test evaluation.
- Gaussian RDA has the best pooled macro-F1 and the lowest shape error, but its per-fold macro-F1 varies much more. By fold mean, RDA and the RBF SVM are tied; the gaps between families are smaller than the fold-to-fold spread.
- The minimum-risk rule with red → green cost 20 lowers the red → green rate of every model at almost no cost in accuracy, except random forest, whose less confident posteriors lose 1.5 points of accuracy at cost 20 and much more at higher costs.

The test features have been extracted (`test_features.ipynb`), but no model has been evaluated on the test sequences yet.

## Project Timeline

| Dates | Milestone | Status |
|---|---|---|
| Oct 17 | Proposal submitted | Done |
| Oct 18 – Oct 25 | Data exploration, literature review, quick baseline | Done |
| Oct 26 – Nov 8 | Crop pipeline, clip-level splits, feature extraction, evaluation framework | Done |
| Nov 9 – Nov 22 | Generative and discriminative models | Done |
| Nov 23 – Dec 4 | PCA, minimum-risk analysis, error decomposition, day/night analysis, final test evaluation | Analysis done; test features extracted; final test evaluation next |
| Dec 5 – Dec 12 | Final report and code release | |

## References

- M. B. Jensen et al., "Vision for looking at traffic lights: Issues, survey, and perspectives," *IEEE Trans. Intelligent Transportation Systems*, vol. 17, no. 7, pp. 1800–1815, 2016.
- M. P. Philipsen et al., "Traffic light detection: A learning algorithm and evaluations on challenging dataset," *Proc. IEEE ITSC*, 2015, pp. 2341–2345.
- N. Dalal and B. Triggs, "Histograms of oriented gradients for human detection," *Proc. IEEE CVPR*, 2005, pp. 886–893.