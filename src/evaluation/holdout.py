"""
One-time evaluation of the frozen configurations on the held-out test sequences.

Used by src/experiments/final_test.ipynb. Everything computed on the test set is defined here and in that
notebook and is committed before the run (pre-registration). Metrics reuse evaluate.py, so the test numbers
come from the same code as the cross-validation numbers.

Contents
  * frozen configurations: load results/frozen_configs.json, build the pipelines, apply the posterior rule
  * metrics: one row of the pre-registered metrics for any subset (overall, day/night, sequence)
  * significance: exact McNemar, Holm correction, moving-block bootstrap (test), clip-level bootstrap (OOF)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from ..models.gaussian_model import GaussianBayesClassifier
from .cv_runner import build_pipeline
from .evaluate import LISA_CLASSES, color_and_shape_error_rates, red_to_green_rate

ESTIMATORS = {
    "LogisticRegression": LogisticRegression,
    "KNeighborsClassifier": KNeighborsClassifier,
    "SVC": SVC,
    "RandomForestClassifier": RandomForestClassifier,
    "GaussianBayesClassifier": GaussianBayesClassifier,
}
POSTERIOR_RULES = ("prior_corrected", "as_is")


# --------------------------------------------------------------------------
# Frozen configurations
# --------------------------------------------------------------------------
def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_frozen_configs(path):
    """Read and validate results/frozen_configs.json."""
    cfg = json.loads(Path(path).read_text())
    for fam, m in cfg["models"].items():
        if m["estimator"] not in ESTIMATORS:
            raise ValueError(f"{fam}: unknown estimator {m['estimator']!r}")
        if m["posterior"] not in POSTERIOR_RULES:
            raise ValueError(f"{fam}: unknown posterior rule {m['posterior']!r}")
        if m["pca_mode"] not in ("global", "none"):
            raise ValueError(f"{fam}: unexpected pca_mode {m['pca_mode']!r}")
    return cfg


def build_model(model_cfg, seed):
    """Fresh, unfitted pipeline for one frozen configuration (same build_pipeline as in CV)."""
    est = ESTIMATORS[model_cfg["estimator"]](**model_cfg["params"])
    n_pca = model_cfg["n_pca"] if model_cfg["n_pca"] is not None else 64   # ignored when pca_mode == "none"
    return build_pipeline(est, n_pca=n_pca, pca_mode=model_cfg["pca_mode"], seed=seed)


def class_prior(y, classes=LISA_CLASSES):
    """Empirical class frequencies of y, in the order of `classes`."""
    return pd.Series(y).value_counts(normalize=True).reindex(classes).fillna(0.0).to_numpy()


def ordered_proba(pipe, X, classes=LISA_CLASSES):
    """predict_proba with columns in the order of `classes`."""
    proba = pipe.predict_proba(X)
    col = [list(pipe[-1].classes_).index(c) for c in classes]
    return proba[:, col]


def apply_posterior_rule(proba, rule, prior):
    """'prior_corrected': p ∝ p_balanced × prior (the training prior); 'as_is': unchanged."""
    if rule == "as_is":
        return proba.copy()
    if rule == "prior_corrected":
        p = proba * prior
        return p / p.sum(axis=1, keepdims=True)
    raise ValueError(rule)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def macro_f1_present(y, pred, exclude=()):
    """Macro-F1 over the classes present in y (team convention), optionally without some classes."""
    labels = [c for c in LISA_CLASSES if c in set(y) and c not in exclude]
    return f1_score(y, pred, average="macro", labels=labels, zero_division=0)


def metric_row(y, pred):
    """The pre-registered metrics for one subset of samples."""
    y, pred = np.asarray(y), np.asarray(pred)
    row = {
        "n": len(y),
        "n_classes_present": len(set(y)),
        "macro_f1": macro_f1_present(y, pred),
        "macro_f1_excl_warningLeft": macro_f1_present(y, pred, exclude=("warningLeft",)),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "accuracy": float(np.mean(y == pred)),
    }
    row.update(color_and_shape_error_rates(y, pred))
    row["red_to_green"] = red_to_green_rate(y, pred)
    for c in LISA_CLASSES:
        m = y == c
        row[f"recall_{c}"] = float(np.mean(pred[m] == c)) if m.any() else np.nan
        row[f"n_{c}"] = int(m.sum())
    return row


def subsets(meta):
    """(group, name, mask) for overall, day/night and every sequence."""
    yield "overall", "all", np.ones(len(meta), bool)
    for c in ["day", "night"]:
        yield "condition", c, (meta["condition"] == c).to_numpy()
    for s in sorted(meta["sequence"].unique()):
        yield "sequence", s, (meta["sequence"] == s).to_numpy()


# --------------------------------------------------------------------------
# Significance
# --------------------------------------------------------------------------
def mcnemar_exact(correct_a, correct_b):
    """Exact (binomial) McNemar test on paired correctness. Returns (b, c, p):
    b = A right and B wrong, c = A wrong and B right. Assumes independent samples."""
    a, b_ = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    b = int(np.sum(a & ~b_))
    c = int(np.sum(~a & b_))
    p = 1.0 if b + c == 0 else binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue
    return b, c, float(p)


def holm(pvalues):
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def _codes(y, pred, classes=LISA_CLASSES):
    idx = {c: i for i, c in enumerate(classes)}
    return np.array([idx[t] for t in y]) * len(classes) + np.array([idx[p] for p in pred])


def _stats_from_codes(codes, k):
    """Macro-F1 over present classes and accuracy from (true*k + pred) codes."""
    cm = np.bincount(codes, minlength=k * k).reshape(k, k)
    tp, support, predicted = np.diag(cm), cm.sum(axis=1), cm.sum(axis=0)
    denom = support + predicted
    f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)
    present = support > 0
    return f1[present].mean(), tp.sum() / cm.sum()


def block_layout(meta):
    """Per sequence: sample indices sorted by frame number, and per-frame offsets into that order."""
    layout = []
    for _, g in meta.groupby("sequence", sort=True):
        g = g.sort_values(["frame_no"], kind="stable")
        order = g.index.to_numpy()
        _, counts = np.unique(g["frame_no"].to_numpy(), return_counts=True)
        offsets = np.concatenate([[0], np.cumsum(counts)])
        layout.append((order, offsets))
    return layout


def moving_block_indices(layout, block_len, rng):
    """One moving-block bootstrap resample, drawn independently within every sequence.

    Each sequence's frames (consecutive subsampled frames that contain lights) are resampled as
    blocks of `block_len` consecutive frames with uniformly drawn starts, until the sequence has its
    original number of frames again; every resampled frame contributes all of its boxes.
    """
    out = []
    for order, offsets in layout:
        n_frames = len(offsets) - 1
        L = min(block_len, n_frames)
        n_blocks = int(np.ceil(n_frames / L))
        starts = rng.integers(0, n_frames - L + 1, size=n_blocks)
        frames = (starts[:, None] + np.arange(L)[None, :]).ravel()[:n_frames]
        first, counts = offsets[frames], offsets[frames + 1] - offsets[frames]
        within = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        out.append(order[np.repeat(first, counts) + within])
    return np.concatenate(out)


def bootstrap_differences(y, preds, pairs, resample, n_boot, seed):
    """Bootstrap distribution of macro-F1 and accuracy differences (A - B) for every pair.

    preds: {model: predicted labels}; resample(rng) -> index array of one resample.
    Returns a long DataFrame with one row per (pair, metric): estimate, CI, share of resamples > 0.
    """
    k = len(LISA_CLASSES)
    codes = {m: _codes(y, p) for m, p in preds.items()}
    full = {m: _stats_from_codes(c, k) for m, c in codes.items()}
    rng = np.random.default_rng(seed)
    draws = {m: np.empty((n_boot, 2)) for m in preds}
    for b in range(n_boot):
        idx = resample(rng)
        for m, c in codes.items():
            draws[m][b] = _stats_from_codes(c[idx], k)
    rows = []
    for a, b in pairs:
        for j, metric in enumerate(["macro_f1", "accuracy"]):
            d = draws[a][:, j] - draws[b][:, j]
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append({"model_a": a, "model_b": b, "metric": metric,
                         "estimate": full[a][j] - full[b][j], "ci95_low": lo, "ci95_high": hi,
                         "share_resamples_a_better": float(np.mean(d > 0)), "n_boot": n_boot})
    return pd.DataFrame(rows)


def clip_resampler(clips, strata):
    """Clip-level bootstrap (resample whole clips with replacement within each stratum, e.g. day/night)."""
    clips, strata = np.asarray(clips), np.asarray(strata)
    groups = {}
    for s in np.unique(strata):
        members = np.unique(clips[strata == s])
        groups[s] = [np.flatnonzero(clips == c) for c in members]

    def resample(rng):
        out = []
        for members in groups.values():
            pick = rng.integers(0, len(members), size=len(members))
            out.extend(members[i] for i in pick)
        return np.concatenate(out)

    return resample
