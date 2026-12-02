"""
Shared metric implementation for the LISA traffic-light term project.

Both team members (generative and discriminative models) score with this
module, so every reported number comes from identical code:

  * LISA_CLASSES / LISA_COLORS -- the six classes and their color state
  * color_and_shape_error_rates -- splits six-class errors into color-state
    errors and shape errors (same color, wrong arrow/no-arrow). The two are
    mutually exclusive, so color error + shape error = total six-class error
    by construction.
  * red_to_green_rate / stop_to_go_rate -- the headline safety number
  * make_lisa_loss_matrix, min_risk_predict, empirical_risk -- the loss
    matrix and the minimum-risk decision rule
"""

from __future__ import annotations

import numpy as np


LISA_CLASSES = ["go", "goLeft", "stop", "stopLeft", "warning", "warningLeft"]
LISA_COLORS = {
    "go": "green",
    "goLeft": "green",
    "stop": "red",
    "stopLeft": "red",
    "warning": "yellow",
    "warningLeft": "yellow",
}


# --------------------------------------------------------------------------
# Minimum-risk decisions
# --------------------------------------------------------------------------
def make_lisa_loss_matrix(
    classes=LISA_CLASSES,
    shape_error=1.0,
    color_error=5.0,
    red_to_green=20.0,
    yellow_to_green=8.0,
):
    """Loss matrix L[true, predicted] for the six LISA classes.

    Shape errors (goLeft read as go) keep the correct color and are the least
    dangerous. Color errors cost more. Reading a red as a green is the error
    that drives a vehicle into an intersection against the signal, so it gets
    the largest cost; yellow read as green sits between.

    The absolute scale is arbitrary -- only ratios affect the decision rule.
    Report results as a sweep over red_to_green rather than for one value, so
    the conclusion does not rest on a number you chose by hand.
    """
    n = len(classes)
    L = np.zeros((n, n))
    for i, true_cls in enumerate(classes):
        for j, pred_cls in enumerate(classes):
            if i == j:
                continue
            tc, pc = LISA_COLORS[true_cls], LISA_COLORS[pred_cls]
            if tc == pc:
                L[i, j] = shape_error
            elif tc == "red" and pc == "green":
                L[i, j] = red_to_green
            elif tc == "yellow" and pc == "green":
                L[i, j] = yellow_to_green
            else:
                L[i, j] = color_error
    return L


def min_risk_predict(proba, loss_matrix, classes):
    """Choose the action minimizing expected loss under the posteriors.

    proba : (n_samples, n_classes), columns ordered as `classes`
    loss_matrix : (n_classes, n_classes), indexed [true, predicted]
    """
    proba = np.asarray(proba, dtype=np.float64)
    L = np.asarray(loss_matrix, dtype=np.float64)
    if L.shape != (proba.shape[1], proba.shape[1]):
        raise ValueError("loss matrix shape does not match number of classes")
    expected_risk = proba @ L  # (n_samples, n_actions)
    return np.asarray(classes)[np.argmin(expected_risk, axis=1)], expected_risk


def empirical_risk(y_true, y_pred, loss_matrix, classes):
    """Average incurred loss on a labeled set."""
    index = {c: i for i, c in enumerate(classes)}
    L = np.asarray(loss_matrix, dtype=np.float64)
    losses = [L[index[t], index[p]] for t, p in zip(y_true, y_pred)]
    return float(np.mean(losses))


def color_and_shape_error_rates(y_true, y_pred, color_map=LISA_COLORS):
    """Decompose six-class errors into color-state and shape errors.

    The two are mutually exclusive and together account for every error, so
    color_rate + shape_rate equals the overall error rate.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    true_color = np.array([color_map[c] for c in y_true])
    pred_color = np.array([color_map[c] for c in y_pred])
    color_err = true_color != pred_color
    shape_err = (~color_err) & (y_true != y_pred)
    return {
        "color_error_rate": float(color_err.mean()),
        "shape_error_rate": float(shape_err.mean()),
        "total_error_rate": float((y_true != y_pred).mean()),
    }


def red_to_green_rate(y_true, y_pred):
    """Among true red lights, the fraction predicted as any green class.

    Matches the team's "Red -> green rate" definition in the data package.
    """
    return stop_to_go_rate(y_true, y_pred)


def stop_to_go_rate(y_true, y_pred):
    """Fraction of true red lights predicted as green -- the headline safety number."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    is_red = np.array([LISA_COLORS[c] == "red" for c in y_true])
    if not is_red.any():
        return float("nan")
    pred_green = np.array([LISA_COLORS[c] == "green" for c in y_pred])
    return float((is_red & pred_green).sum() / is_red.sum())
