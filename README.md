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
│   │                              #   cv_cache/ is a local run cache (NOT tracked by git)
│   ├── frozen_configs.json        # the five frozen configurations (single source of truth for the test run)
│   └── final_test/                # one-time test evaluation: metrics, predictions, figures, run_info.json
├── src/
│   ├── evaluation/                # shared scoring code (Python package)
│   │   ├── evaluate.py            # metrics, error decomposition, loss matrix, minimum-risk rule
│   │   ├── cv_runner.py           # load_data, build_pipeline, run_cv, pooled_metrics, save_oof
│   │   └── holdout.py             # test evaluation: frozen models, metrics, McNemar, Holm, bootstraps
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
│   │   ├── discriminative_models.ipynb # tuned LR / k-NN / SVM / RF, comparison, minimum-risk
│   │   ├── final_test.ipynb       # one-time evaluation of the frozen models on the test sequences
│   │   ├── test_diagnostics.ipynb # descriptive analyses of the saved test predictions
│   │   └── svm_large_box_analysis.ipynb  # SVM errors on the largest boxes (training OOF only)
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

Logistic regression, k-NN, SVM and random forest, each tuned through the shared `run_cv`, then compared with the frozen generative model on the same folds:

1. **Grids** per family, extended at the grid edges by a rule fixed before running (section 2.5: an optimum on the edge gets one more value at the grid's own spacing, at most twice). Complete CV outputs are cached in `results/cv_cache/` (keyed by label and a hash of all parameters); out-of-fold posteriors are saved as `results/oof_*.npz`, the extension log as `results/grid_extension_log.csv`.
2. **Decision rule.** Every configuration is scored, selected and compared by pooled out-of-fold macro-F1 of its **empirical-prior MAP decision**, the decision rule of the generative model and of the minimum-risk analysis. The prior correction is fixed per family: logistic regression's balanced posterior is corrected (p ∝ p_balanced × empirical prior); SVM (Platt scaling is fit to the unweighted labels), k-NN and Gaussian RDA are used as they are; the random-forest family consists of unweighted forests (`class_weight=None`), because how much class weighting reaches a weighted forest's posterior depends on its leaf size.
3. **Comparison** of the best configuration per family with Gaussian RDA (`results/comparison_all_models.csv`), per-fold macro-F1, and the same posteriors under uniform- vs. empirical-prior MAP (`results/decision_threshold_effect.csv`).
4. **Probability quality** (log loss, Brier, reliability), with the log-loss evidence for the per-family correction rule.
5. **Minimum-risk** sweep over the red → green cost (`results/minrisk_sweep_all_models.csv`) and error analysis of the best discriminative model (day/night, box height, agreement with the generative model).

### `src/experiments/final_test.ipynb`

The one-time evaluation of the five frozen configurations on the test sequences. Its protocol was committed before the run (pre-registration, commit `542a2f7`):

1. Models are built only from `results/frozen_configs.json` and fitted once on all 10,392 training samples. Logistic regression's posterior is prior-corrected with the training prior, never the test prior.
2. **Run-once guard**: the notebook stops if `results/final_test/` exists, unless `FORCE_RERUN = True` is set with a reason (allowed only to fix a bug; the old run is kept and the rerun is recorded in `run_info.json`). It also refuses to run while the pre-registered files have uncommitted changes.
3. Data checks (same feature names and pipeline parameters as the training package, 797 columns, row counts, class order).
4. Decisions: empirical-prior MAP (primary) and minimum-risk with red → green cost 20. Metrics with the same code as in cross-validation, overall, day vs. night and per sequence, plus a table of cross-validation vs. test.
5. Significance: primary pair Gaussian RDA vs. SVM, the other nine pairs Holm-corrected; exact McNemar (assumes independent samples), 95% intervals from a moving-block bootstrap within each sequence (25 consecutive frames, 2,000 resamples), and a clip-level bootstrap on the training out-of-fold predictions for the primary pair.

### `src/experiments/test_diagnostics.ipynb`

Descriptive analyses of the **saved** test predictions of the one-time run; nothing is refitted and no configuration or decision rule is changed.

1. Per-sequence errors of the five models (total, color, shape, red → green; MAP and minimum-risk) → `results/final_test/per_sequence_errors.csv`.
2. **Oracle-prior diagnostic**: the posteriors are rescaled from the training class prior to the test class proportions (p ∝ p × test prior / training prior). It uses the test labels, so it is *not* a test result; it only measures how much of the test error the class-prior shift explains → `results/final_test/prior_shift_diagnostic.csv`.

### `src/experiments/svm_large_box_analysis.ipynb`

Uses only the out-of-fold predictions on the 18 training clips. It breaks down the SVM's errors in the largest box-height bin (76–190 px) by clip, class and true → predicted pair, compares them with Gaussian RDA, and shows the misclassified patches.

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

### Frozen configurations for the test evaluation

Selected on the training clips only (pooled out-of-fold macro-F1 of the empirical-prior MAP decision, see `discriminative_models.ipynb`), before any model has seen the test sequences. They are not changed after the test run.

| Model | Frozen configuration | Posterior used for decisions |
|---|---|---|
| Logistic regression | `C=0.1`, `class_weight="balanced"`, `max_iter=5000`; global PCA 64 | prior-corrected: p ∝ p_balanced × empirical prior |
| k-NN | `k=15`, `weights="distance"`; global PCA 64 | as is |
| SVM | RBF, `C=10`, `gamma="scale"`, `class_weight="balanced"`, `probability=True`; global PCA 64 | as is (Platt scaling) |
| Random forest | 300 trees, `min_samples_leaf=1`, `max_features="sqrt"`, `class_weight=None`; no PCA | as is |
| Gaussian RDA | `covariance_type="rda"`, `rda_lambda=0.9`, empirical priors; global PCA 32 | as is |

All use `StandardScaler` (and PCA where listed) fit inside the training data, `seed=0`, and the 797 features of the data package. Decisions: MAP under the empirical priors; minimum-risk decisions use `make_lisa_loss_matrix()` (red → green cost 20).

### Model comparison

Pooled out-of-fold over the fixed 5 folds, empirical-prior MAP decisions (`results/comparison_all_models.csv`, `results/minrisk_sweep_all_models.csv`):

| Model | Macro-F1 | Fold mean ± std | Color error | Shape error | Red → green | Red → green, min-risk (cost 20) |
|---|---|---|---|---|---|---|
| Logistic regression | 0.639 | 0.603 ± 0.062 | 1.3% | 11.8% | 0.65% | 0.34% |
| k-NN | 0.617 | 0.574 ± 0.073 | 1.0% | 10.7% | 0.11% | 0.02% |
| SVM | 0.662 | **0.632 ± 0.054** | 0.8% | 10.5% | 0.15% | 0.04% |
| Random forest | 0.594 | 0.560 ± 0.091 | **0.6%** | 10.0% | 0.25% | 0.00% |
| Gaussian RDA (generative) | **0.700** | 0.625 ± 0.148 | 1.2% | **8.1%** | 0.11% | 0.08% |

- Each row is the best of its own grid on the same folds, which is slightly optimistic for every family; the unbiased comparison is the one-time test evaluation.
- Gaussian RDA has the best pooled macro-F1 and the lowest shape error, but its per-fold macro-F1 varies much more. By fold mean, RDA and the RBF SVM are tied; the gaps between families are smaller than the fold-to-fold spread.
- The minimum-risk rule with red → green cost 20 lowers the red → green rate of every model at a cost of at most 0.8 points of accuracy (random forest; it loses 5 points at cost 50).
- Under the empirical-prior decision, the grid extension left every optimum inside its grid. An earlier run of the same extension that used each model's *native* decision (argmax of the balanced posterior for LR and weighted RF) drifted to configurations that shift decisions towards the rare classes (LR `C=0.0001`, weighted RF with leaf 25); that record is kept in `results/grid_extension_log_native_decision.csv` and is the reason all models are compared under one decision rule.
- By box height, the SVM has 31.5% error on the largest boxes (76–190 px) vs. 5.4% for RDA. This is one physical light, not a size effect (`svm_large_box_analysis.ipynb`): 469 of the 1,700 boxes in that bin are a single stationary red-arrow light in `dayClip5` (one box per frame, the vehicle waiting at the intersection), which the SVM labels `stop` in 468 frames while RDA gets 466 right. Without it, the bin's error is 5.4% for the SVM and 7.2% for RDA. Because consecutive frames are near-duplicates, one light can dominate a per-bin or per-class error rate.

### Decision-threshold effect

The same posteriors decided under uniform priors instead of the empirical priors (`results/decision_threshold_effect.csv`). This changes only the decision thresholds, not the models:

| Model | Macro-F1 (empirical → uniform) | Accuracy | goLeft recall | warningLeft recall |
|---|---|---|---|---|
| Logistic regression | 0.639 → 0.631 | 0.869 → 0.848 | 0.28 → 0.53 | 0.25 → 0.32 |
| k-NN | 0.617 → 0.551 | 0.883 → 0.777 | 0.21 → 0.65 | 0.07 → 0.35 |
| SVM | 0.662 → 0.647 | 0.888 → 0.857 | 0.31 → 0.64 | 0.20 → 0.47 |
| Random forest | 0.594 → 0.511 | 0.894 → 0.629 | 0.07 → 0.63 | 0.00 → 0.52 |
| Gaussian RDA | 0.700 → 0.674 | 0.907 → 0.871 | 0.54 → 0.71 | 0.32 → 0.45 |

Uniform priors raise the recall of the rare arrow classes for every model, but for these five configurations they lower macro-F1 and accuracy, by an amount that depends on the model. It is a decision-threshold effect, reported separately and not used for model selection.

### Test results (one-time evaluation)

Run once on Dec 4, 2026 from commit `542a2f7` with `frozen_configs.json` sha256 `e22e646c…`, not forced (`results/final_test/run_info.json`). The analysis is descriptive only: no configuration, threshold or model choice was changed after the run.

Overall, 11,502 test crops (`results/final_test/metrics_overall.csv`):

| Model | Macro-F1 | Macro-F1 w/o warningLeft | Balanced acc. | Accuracy | Color error | Shape error | Red → green | Red → green, min-risk (cost 20) |
|---|---|---|---|---|---|---|---|---|
| Logistic regression | 0.537 | 0.644 | 0.556 | 0.843 | 3.7% | 12.0% | 2.16% | 1.53% |
| k-NN | 0.616 | 0.675 | 0.605 | 0.882 | 1.8% | 10.0% | **0.94%** | 0.13% |
| SVM | **0.658** | **0.695** | **0.716** | 0.879 | 1.8% | 10.3% | 1.55% | 0.53% |
| Random forest | 0.629 | 0.688 | 0.578 | **0.901** | **1.5%** | **8.4%** | 1.79% | **0.00%** |
| Gaussian RDA | 0.524 | 0.619 | 0.622 | 0.830 | 4.0% | 13.0% | 2.43% | 1.56% |

Cross-validation vs. test, macro-F1 (rank): Gaussian RDA 0.700 (1) → 0.524 (5); SVM 0.662 (2) → 0.658 (1); logistic regression 0.639 (3) → 0.537 (4); k-NN 0.617 (4) → 0.616 (3); random forest 0.594 (5) → 0.629 (2).

Total error by condition and sequence (MAP; `results/final_test/metrics_by_subset_map.csv`):

| Subset | n | LR | k-NN | SVM | RF | RDA |
|---|---|---|---|---|---|---|
| Day | 3,577 | 27.7% | 19.0% | 18.4% | 17.0% | 28.8% |
| Night | 7,925 | 10.3% | 8.6% | 9.2% | 6.7% | 11.6% |
| daySequence1 | 1,595 | 23.1% | 8.5% | 10.3% | 7.1% | 28.7% |
| daySequence2 | 1,982 | 31.4% | 27.4% | 24.8% | 25.0% | 28.9% |
| nightSequence1 | 3,709 | 8.7% | 8.4% | 7.3% | 5.2% | 9.7% |
| nightSequence2 | 4,216 | 11.7% | 8.8% | 11.0% | 8.0% | 13.3% |

Significance (MAP; `results/final_test/significance.csv`, `bootstrap_ci.csv`):

- **Primary pair, SVM vs. Gaussian RDA.** On the test set the SVM is right where RDA is wrong on 963 crops, the reverse on 401 (exact McNemar p ≈ 1e-53). Moving-block bootstrap, SVM − RDA: macro-F1 +0.134 (95% CI 0.054 to 0.177), accuracy +0.049 (0.034 to 0.063). In cross-validation the same pair was not distinguishable: RDA − SVM macro-F1 +0.038 (clip-level bootstrap, 95% CI −0.061 to 0.114).
- **Secondary pairs** (Holm): McNemar rejects for every pair except k-NN vs. SVM (p = 0.30), but McNemar ignores the dependence between consecutive frames. By the block bootstrap the macro-F1 difference is clearly non-zero only for the pairs that involve the two weakest test models: LR vs. k-NN, SVM and RF, and RDA vs. k-NN, RF (and SVM). For LR vs. RDA, k-NN vs. SVM, k-NN vs. RF and SVM vs. RF the macro-F1 interval contains 0.

Observations (descriptive):

- The ranking changed. Gaussian RDA, first in cross-validation, is last on the test set; the SVM is the most stable model (0.662 → 0.658). The test set is 69% night (training 27%), but RDA's drop is concentrated in the **day** sequences (28.8% error vs. 9.0% on the training day clips), not in the night.
- Every model's red → green rate is higher on the test set than in cross-validation (0.9–2.4% vs. 0.1–0.7%), and color errors rise from ≤1.3% to 1.5–4.0%. Minimum-risk decisions (cost 20) lower red → green for every model, to 0.00% for the random forest, at a cost in macro-F1 that is largest for the random forest (0.629 → 0.571; SVM 0.658 → 0.638, k-NN 0.616 → 0.597).
- `daySequence2` is the hardest sequence for every model (25–31% error).
- warningLeft has 10 test samples, all in `daySequence1`; recall SVM 9/10, RDA 6/10, k-NN 4/10, RF 2/10, LR 0/10. Six-class macro-F1 depends strongly on these 10 crops; without warningLeft the order is SVM, RF, k-NN, LR, RDA.

### Test diagnostics (descriptive, after the run)

From `test_diagnostics.ipynb`; no model or rule was changed.

- The day errors are mostly **shape** errors: on `daySequence2` every model has 23–29% shape error; on `daySequence1` Gaussian RDA has 22.3% shape error against 0.6–5.1% for RF, SVM and k-NN. RDA's most frequent day errors are stopLeft → stop (335), go → goLeft (309) and stop → stopLeft (135).
- **Oracle-prior diagnostic** (uses test labels, not a test result). The class proportions differ between training and test (warningLeft 0.58% vs. 0.09%, stopLeft 14.9% vs. 8.8%, stop 35.4% vs. 45.1%). Rescaling the posteriors to the test proportions barely changes Gaussian RDA (macro-F1 0.524 → 0.528, day error 28.8% → 28.2%), so the class-prior shift does not explain its drop on the test set. For the other models the effect goes both ways (SVM 0.658 → 0.677, RF 0.629 → 0.533, k-NN 0.616 → 0.548).

## Project Timeline

| Dates | Milestone | Status |
|---|---|---|
| Oct 17 | Proposal submitted | Done |
| Oct 18 – Oct 25 | Data exploration, literature review, quick baseline | Done |
| Oct 26 – Nov 8 | Crop pipeline, clip-level splits, feature extraction, evaluation framework | Done |
| Nov 9 – Nov 22 | Generative and discriminative models | Done |
| Nov 23 – Dec 4 | PCA, minimum-risk analysis, error decomposition, day/night analysis, final test evaluation | Done (test run on Dec 4) |
| Dec 5 – Dec 12 | Final report and code release | |

## References

- M. B. Jensen et al., "Vision for looking at traffic lights: Issues, survey, and perspectives," *IEEE Trans. Intelligent Transportation Systems*, vol. 17, no. 7, pp. 1800–1815, 2016.
- M. P. Philipsen et al., "Traffic light detection: A learning algorithm and evaluations on challenging dataset," *Proc. IEEE ITSC*, 2015, pp. 2341–2345.
- N. Dalal and B. Triggs, "Histograms of oriented gradients for human detection," *Proc. IEEE CVPR*, 2005, pp. 886–893.