"""
Independent re-computation of the frozen Gaussian RDA test numbers.

Adapted from test_evaluation_cell.py (written before any test numbers were
seen) to the src/ package layout. Separate code path from
src/evaluation/holdout.py / final_test.ipynb: only the shared metric module
and pipeline builder are reused, as the team rules require.

Writes ONLY to scripts/_verify_out/. Never writes to results/ or
results/final_test/. Changes no configuration.

Run from anywhere:  python scripts/verify_rda_test.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

# ---- repository root, same rule as the notebooks' first cell --------------
_here = Path(__file__).resolve().parent
PROJECT_ROOT = next(p for p in [_here, *_here.parents] if (p / "src" / "__init__.py").is_file())
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.cv_runner import build_pipeline, load_data  # noqa: E402
from src.evaluation.evaluate import (  # noqa: E402
    color_and_shape_error_rates, make_lisa_loss_matrix, min_risk_predict, red_to_green_rate,
)
from src.models.gaussian_model import GaussianBayesClassifier  # noqa: E402

SEED = 0
RESULTS = PROJECT_ROOT / "scripts" / "_verify_out"   # scratch, never results/
assert "final_test" not in RESULTS.parts and RESULTS != PROJECT_ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 60)

FROZEN = dict(n_pca=32, pca_mode="global", rda_lambda=0.9, priors="empirical",
              red_to_green_cost=20)
print("frozen configuration:", FROZEN)

# ---- step 0: the committed frozen config must match this cell's FROZEN -----
cfg = json.loads((PROJECT_ROOT / "results" / "frozen_configs.json").read_text())
rda = cfg["models"]["gauss_rda"]
mismatches = {
    "estimator": (rda["estimator"], "GaussianBayesClassifier"),
    "covariance_type": (rda["params"]["covariance_type"], "rda"),
    "rda_lambda": (rda["params"]["rda_lambda"], FROZEN["rda_lambda"]),
    "priors": (rda["params"]["priors"], FROZEN["priors"]),
    "pca_mode": (rda["pca_mode"], FROZEN["pca_mode"]),
    "n_pca": (rda["n_pca"], FROZEN["n_pca"]),
    "seed": (cfg["seed"], SEED),
    "red_to_green": (cfg["min_risk"]["red_to_green"], FROZEN["red_to_green_cost"]),
}
mismatches = {k: v for k, v in mismatches.items() if v[0] != v[1]}
if mismatches:
    sys.exit(f"STOP: frozen_configs.json differs from FROZEN: {mismatches}")
# Parameters FROZEN leaves implicit must equal the classifier defaults used below.
_defaults = GaussianBayesClassifier().get_params()
for k in ("rda_gamma", "reg_covar", "shrinkage"):
    if rda["params"][k] != _defaults[k]:
        sys.exit(f"STOP: frozen {k}={rda['params'][k]} but classifier default is {_defaults[k]}")
print("frozen_configs.json gauss_rda entry matches FROZEN (and implicit defaults)")

# ---- load training and test packages, with alignment guards ---------------
data = load_data(PROJECT_ROOT)

test_ann = pd.read_csv(PROJECT_ROOT / "splits" / "annotations_test.csv")
test_feat = PROJECT_ROOT / "cache" / "features_test_color_pos_red_hog.npz"
if not test_feat.is_file():
    sys.exit(f"STOP: test feature cache not found: {test_feat.relative_to(PROJECT_ROOT)}")
test_blob = np.load(test_feat, allow_pickle=True)
X_test = np.asarray(test_blob["X"], dtype=np.float64)
# Caches are keyed by file name; a stale file would silently reproduce old results.
EXPECTED_TEST_SHAPE = (11502, 797)
if X_test.shape != EXPECTED_TEST_SHAPE:
    sys.exit(f"STOP: test features have shape {X_test.shape}, expected {EXPECTED_TEST_SHAPE}")
if len(test_ann) != EXPECTED_TEST_SHAPE[0]:
    sys.exit(f"STOP: annotations_test.csv has {len(test_ann)} rows, expected {EXPECTED_TEST_SHAPE[0]}")
print(f"test features {X_test.shape} == expected; rows match annotations_test.csv ({len(test_ann)})")
if X_test.shape[0] != len(test_ann):
    raise ValueError(f"row mismatch: X_test {X_test.shape[0]}, annotations {len(test_ann)}")
if X_test.shape[1] != data["X"].shape[1]:
    raise ValueError(f"feature mismatch: test {X_test.shape[1]}, train {data['X'].shape[1]}")

y_test = test_ann["tag"].to_numpy().astype(str)
cond_test = np.where(test_ann["isNight"].to_numpy().astype(bool), "night", "day")
seq_test = test_ann["clip"].to_numpy().astype(str)

print(f"\n{len(y_test):,} test samples across {len(np.unique(seq_test))} sequences")
print(pd.crosstab(y_test, cond_test, margins=True))

train_classes = sorted(set(data["y"]))
test_classes = sorted(set(y_test))
missing = [c for c in train_classes if c not in test_classes]
if missing:
    print(f"\nNOTE: absent from the test sequences: {missing}; macro-F1 averages over present classes.")

# ---- fit once on all training data, predict once --------------------------
final_model = build_pipeline(
    GaussianBayesClassifier(covariance_type="rda", rda_lambda=FROZEN["rda_lambda"],
                            priors=FROZEN["priors"]),
    n_pca=FROZEN["n_pca"], pca_mode=FROZEN["pca_mode"], seed=SEED)
final_model.fit(data["X"], data["y"])

proba_test = final_model.predict_proba(X_test)
clf_classes = list(final_model[-1].classes_)
pred_map = np.array(clf_classes)[np.argmax(proba_test, axis=1)]

LOSS_FINAL = make_lisa_loss_matrix(red_to_green=FROZEN["red_to_green_cost"])
pred_risk, _ = min_risk_predict(proba_test, LOSS_FINAL, clf_classes)


# ---- metrics ---------------------------------------------------------------
def test_metrics(y_true, y_pred, label):
    row = {"rule": label,
           "macro_f1": f1_score(y_true, y_pred, average="macro",
                                labels=test_classes, zero_division=0),
           "macro_f1_no_warningLeft": f1_score(
               y_true, y_pred, average="macro",
               labels=[c for c in test_classes if c != "warningLeft"], zero_division=0),
           "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
           "accuracy": float((y_true == y_pred).mean())}
    row.update(color_and_shape_error_rates(y_true, y_pred))
    row["red_to_green"] = red_to_green_rate(y_true, y_pred)
    for c in ["day", "night"]:
        m = cond_test == c
        if m.sum() == 0:
            continue
        present = sorted(set(y_true[m]))
        row[f"macro_f1_{c}"] = f1_score(y_true[m], y_pred[m], average="macro",
                                        labels=present, zero_division=0)
        row[f"total_error_{c}"] = float((y_true[m] != y_pred[m]).mean())
        row[f"red_to_green_{c}"] = red_to_green_rate(y_true[m], y_pred[m])
    return row


results_test = pd.DataFrame([test_metrics(y_test, pred_map, "MAP"),
                             test_metrics(y_test, pred_risk, "minimum-risk")])
print("\n=== HELD-OUT TEST RESULTS (independent re-computation) ===")
print(results_test.round(4).T)

per_class = pd.DataFrame({
    "n": [int((y_test == c).sum()) for c in test_classes],
    "recall": recall_score(y_test, pred_map, average=None, labels=test_classes, zero_division=0),
    "f1": f1_score(y_test, pred_map, average=None, labels=test_classes, zero_division=0),
}, index=test_classes)
print("\nper-class (MAP rule):")
print(per_class.round(3))

# ---- per-sequence error rates (MAP and min-risk), grouped by clip ----------
per_seq = (pd.DataFrame({"clip": seq_test, "condition": cond_test,
                         "err_map": y_test != pred_map, "err_minrisk": y_test != pred_risk})
           .groupby(["clip", "condition"])
           .agg(n=("err_map", "size"), error_map=("err_map", "mean"),
                error_minrisk=("err_minrisk", "mean"))
           .reset_index())
print("\nper-sequence total error rate:")
print(per_seq.round(4).to_string(index=False))

# ---- honest comparison against the cross-validated estimate ----------------
cv_macro = 0.6996
if abs(rda["cv_macro_f1_empirical_map"] - cv_macro) > 1e-4:
    sys.exit(f"STOP: frozen_configs.json CV macro-F1 {rda['cv_macro_f1_empirical_map']} != {cv_macro}")
test_macro = results_test.loc[0, "macro_f1"]
print(f"\nCV estimate (6 classes, pooled OOF): {cv_macro:.4f}")
print(f"Held-out test ({len(test_classes)} classes present):      {test_macro:.4f}")
print(f"difference: {test_macro - cv_macro:+.4f}")
print("Selection used the training folds, so the CV figure is mildly optimistic;"
      "\nthe test figure is the unbiased estimate. If the classes present differ,"
      "\nrecompute the CV figure over the same class subset before comparing.")

# ---- persist to scratch only ----------------------------------------------
results_test.to_csv(RESULTS / "test_results.csv", index=False)
per_class.to_csv(RESULTS / "test_per_class.csv")
per_seq.to_csv(RESULTS / "test_per_sequence.csv", index=False)
# Predictions allow a crop-by-crop comparison against results/final_test/predictions_gauss_rda.npz.
np.savez_compressed(RESULTS / "test_predictions.npz", proba=proba_test,
                    pred_map=pred_map, pred_risk=pred_risk,
                    classes=np.array(clf_classes), y_true=y_test)
print(f"\nwrote test_results.csv, test_per_class.csv, test_per_sequence.csv, "
      f"test_predictions.npz to {RESULTS}")
