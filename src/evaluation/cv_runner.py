"""
Cross-validation machinery for the LISA traffic-light term project.

Shared by the modeling notebooks. The project metrics (color/shape error
decomposition, red->green rate, loss matrix and the minimum-risk rule) live
in evaluate.py, so that both team members score with exactly the same
implementation; they are imported from there.

Enforces the team protocol:
  * the `fold` column from annotations_clean.csv is used verbatim
  * all preprocessing (scaling, PCA) is fit inside each training fold
  * out-of-fold posteriors are kept, not just labels

Reads the data package produced by hog.ipynb:
    splits/annotations_clean.csv          10,392 rows: tag, clip, isNight, fold, ...
    cache/features_color_pos_red_hog.npz  X (10392 x 797, float32), feature_names
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .evaluate import (
    LISA_CLASSES,
    LISA_COLORS,
    color_and_shape_error_rates,
    empirical_risk,
    make_lisa_loss_matrix,
    min_risk_predict,
    red_to_green_rate,
    stop_to_go_rate,
)


# Frozen feature layout from the data package; verified against X.shape[1].
N_NONHOG = 41          # 0-34 color, 35-38 position, 39-40 red dominance
N_FEATURES_EXPECTED = 797
NONHOG_SLICE = slice(0, N_NONHOG)
HOG_SLICE = slice(N_NONHOG, N_FEATURES_EXPECTED)

# Reference numbers from the data package (logistic regression, pooled OOF).
BASELINES = pd.DataFrame(
    [
        ("color", 0.390, 0.463, 0.124, 0.266, 0.062),
        ("color+position", 0.468, 0.511, 0.047, 0.282, 0.036),
        ("color+position+red", 0.487, 0.534, 0.032, 0.280, 0.020),
        ("HOG only", 0.611, 0.640, 0.028, 0.142, 0.018),
        ("all features", 0.604, 0.599, 0.012, 0.141, 0.005),
    ],
    columns=[
        "config",
        "macro_f1",
        "balanced_accuracy",
        "color_error_rate",
        "shape_error_rate",
        "red_to_green",
    ],
)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_data(root="."):
    """Load the shared package. Fails loudly if row order has been disturbed."""
    root = Path(root)
    ann = pd.read_csv(root / "splits" / "annotations_clean.csv")
    blob = np.load(root / "cache" / "features_color_pos_red_hog.npz", allow_pickle=True)
    X = np.asarray(blob["X"], dtype=np.float64)  # float32 -> float64 for covariances

    if X.shape[0] != len(ann):
        raise ValueError(
            f"row mismatch: X has {X.shape[0]} rows, annotations have {len(ann)}. "
            "The package requires identical row order; do not sort or filter one alone."
        )
    if X.shape[1] != N_FEATURES_EXPECTED:
        raise ValueError(
            f"expected {N_FEATURES_EXPECTED} features, got {X.shape[1]}; "
            "the feature layout constants in cv_runner.py are stale."
        )

    return {
        "X": X,
        "y": ann["tag"].to_numpy().astype(str),
        "fold": ann["fold"].to_numpy(),
        "clip": ann["clip"].to_numpy().astype(str),
        "condition": np.where(ann["isNight"].to_numpy().astype(bool), "night", "day"),
        "height": ann["h"].to_numpy() if "h" in ann.columns else None,
        "feature_names": np.asarray(blob["feature_names"]).astype(str)
        if "feature_names" in blob
        else None,
        "annotations": ann,
    }


def assert_no_clip_leakage(clip, fold):
    """Every clip must live entirely inside one fold."""
    spread = pd.DataFrame({"clip": clip, "fold": fold}).groupby("clip")["fold"].nunique()
    bad = spread[spread > 1]
    if len(bad):
        raise AssertionError(
            f"clip(s) {list(bad.index)} are split across folds -- temporal leakage"
        )
    return True


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
def build_pipeline(classifier, n_pca=64, pca_mode="hog", whiten=False, seed=0):
    """Scale, compress, classify. Every step is fit inside the training fold.

    pca_mode:
        'hog'    PCA on columns 41:797 only; the 41 color/position/red features
                 pass through standardized but uncompressed. They carry the
                 color-error and red->green signal in a compact form that a
                 global PCA would dilute against 756 HOG dimensions.
        'global' PCA on all 797 standardized columns.
        'none'   no PCA (expect rank-deficient class covariances).
    """
    if pca_mode == "none":
        return Pipeline([("scale", StandardScaler()), ("clf", classifier)])

    if pca_mode == "global":
        steps = [
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=n_pca, whiten=whiten, random_state=seed)),
        ]
    elif pca_mode == "hog":
        hog_branch = Pipeline(
            [
                ("scale", StandardScaler()),
                ("pca", PCA(n_components=n_pca, whiten=whiten, random_state=seed)),
            ]
        )
        steps = [
            (
                "split",
                ColumnTransformer(
                    [
                        ("nonhog", StandardScaler(), NONHOG_SLICE),
                        ("hog", hog_branch, HOG_SLICE),
                    ]
                ),
            ),
            # PCA components have decreasing variance, which matters for
            # diagonal and shrinkage covariances (not rotation invariant) and
            # puts the 41 raw features on a comparable scale.
            ("rescale", StandardScaler()),
        ]
    else:
        raise ValueError(f"unknown pca_mode {pca_mode!r}")

    steps.append(("clf", classifier))
    return Pipeline(steps)


def get_pca(pipe):
    """Return the fitted PCA object from either pipeline layout, or None."""
    if "pca" in pipe.named_steps:
        return pipe.named_steps["pca"]
    if "split" in pipe.named_steps:
        return pipe.named_steps["split"].named_transformers_["hog"].named_steps["pca"]
    return None


def explained_variance_of(pipe):
    pca = get_pca(pipe)
    return float(np.sum(pca.explained_variance_ratio_)) if pca is not None else float("nan")


# --------------------------------------------------------------------------
# Cross-validation producing out-of-fold posteriors
# --------------------------------------------------------------------------
def run_cv(pipe_factory, data, label, verbose=False, pass_groups=False):
    """Train on fold != k, predict fold == k, for every k.

    pipe_factory is a zero-argument callable returning a *fresh* unfitted
    pipeline, so no state survives between folds.
    """
    X, y, fold = data["X"], data["y"], data["fold"]
    classes = np.array(sorted(set(y)))
    n = len(y)

    oof_pred = np.empty(n, dtype=object)
    oof_proba = np.full((n, len(classes)), np.nan)
    per_fold = []

    for k in np.unique(fold):
        te = np.flatnonzero(fold == k)
        tr = np.flatnonzero(fold != k)
        pipe = pipe_factory()

        t0 = time.perf_counter()
        fit_kw = {"clf__groups": data["clip"][tr]} if pass_groups else {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(X[tr], y[tr], **fit_kw)
        fit_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        proba = pipe.predict_proba(X[te])
        pred_s = time.perf_counter() - t0

        clf_classes = list(pipe[-1].classes_)
        col = [clf_classes.index(c) for c in classes]
        oof_proba[te] = proba[:, col]
        oof_pred[te] = classes[np.argmax(proba[:, col], axis=1)]

        present = sorted(set(y[te]))  # team convention: only classes in this fold
        row = {
            "fold": int(k),
            "config": label,
            "macro_f1_fold": f1_score(
                y[te], oof_pred[te], average="macro", labels=present, zero_division=0
            ),
            "n_classes_present": len(present),
            "n_train": len(tr),
            "n_val": len(te),
            "fit_seconds": fit_s,
            "predict_us_per_crop": 1e6 * pred_s / max(len(te), 1),
            "explained_variance": explained_variance_of(pipe),
        }
        clf = pipe[-1]
        if hasattr(clf, "condition_numbers_"):
            row["max_cov_condition"] = float(np.max(clf.condition_numbers_))
        if hasattr(clf, "best_n_components_"):
            for cls, kk in clf.best_n_components_.items():
                row[f"k_{cls}"] = kk
        per_fold.append(row)
        if verbose:
            print(f"    fold {k}: macro-F1 {row['macro_f1_fold']:.3f}  ({fit_s:.1f}s)")

    return {
        "label": label,
        "classes": classes,
        "oof_pred": oof_pred.astype(str),
        "oof_proba": oof_proba,
        "per_fold": pd.DataFrame(per_fold),
    }


def pooled_metrics(data, cv, loss_matrix=None):
    """Pooled out-of-fold metrics: every sample scored by a model that never saw its clip."""
    y, classes = data["y"], cv["classes"]
    pred, proba = cv["oof_pred"], cv["oof_proba"]
    labels = list(classes)

    row = {
        "config": cv["label"],
        "macro_f1": f1_score(y, pred, average="macro", labels=labels, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "accuracy": float((y == pred).mean()),
    }
    row.update(color_and_shape_error_rates(y, pred))
    row["red_to_green"] = red_to_green_rate(y, pred)

    for cls, rec in zip(labels, recall_score(y, pred, average=None, labels=labels, zero_division=0)):
        row[f"recall_{cls}"] = rec
    for cls, f1 in zip(labels, f1_score(y, pred, average=None, labels=labels, zero_division=0)):
        row[f"f1_{cls}"] = f1

    cond = data["condition"]
    for c in ["day", "night"]:
        m = cond == c
        if m.sum() == 0:
            continue
        present = sorted(set(y[m]))
        row[f"macro_f1_{c}"] = f1_score(
            y[m], pred[m], average="macro", labels=present, zero_division=0
        )
        row[f"red_to_green_{c}"] = red_to_green_rate(y[m], pred[m])

    if loss_matrix is not None:
        y_risk, _ = min_risk_predict(proba, loss_matrix, classes)
        row["macro_f1_minrisk"] = f1_score(
            y, y_risk, average="macro", labels=labels, zero_division=0
        )
        row["accuracy_minrisk"] = float((y == y_risk).mean())
        row["red_to_green_minrisk"] = red_to_green_rate(y, y_risk)
        row["risk_map"] = empirical_risk(y, pred, loss_matrix, classes)
        row["risk_minrisk"] = empirical_risk(y, y_risk, loss_matrix, classes)

    pf = cv["per_fold"]
    row["macro_f1_fold_mean"] = pf["macro_f1_fold"].mean()
    row["macro_f1_fold_std"] = pf["macro_f1_fold"].std(ddof=1)
    row["predict_us_per_crop"] = pf["predict_us_per_crop"].mean()
    row["fit_seconds_mean"] = pf["fit_seconds"].mean()
    row["explained_variance"] = pf["explained_variance"].mean()
    if "max_cov_condition" in pf.columns:
        row["max_cov_condition"] = pf["max_cov_condition"].max()
    return row


def save_oof(cv, out_dir="results"):
    """Posteriors are needed for the minimum-risk analysis; keep them."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = cv["label"].replace("|", "__").replace("=", "").replace("/", "_")
    path = out_dir / f"oof_{safe}.npz"
    np.savez_compressed(path, proba=cv["oof_proba"], pred=cv["oof_pred"], classes=cv["classes"])
    return path


def summarize(data, runs, loss_matrix=None, columns=None):
    """Pooled metrics for a list of run_cv results, as one table."""
    df = pd.DataFrame([pooled_metrics(data, cv, loss_matrix) for cv in runs])
    if columns is None:
        columns = [
            "config", "macro_f1", "macro_f1_fold_mean", "macro_f1_fold_std",
            "macro_f1_day", "macro_f1_night", "color_error_rate",
            "shape_error_rate", "red_to_green", "recall_warningLeft",
            "predict_us_per_crop",
        ]
    keep = [c for c in columns if c in df.columns]
    return df, df[keep]
