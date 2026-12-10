"""
Regression check for the restructure-src branch.

This is a shared-scoring-code refactor, so the only question is whether it is
behavior-neutral. Two anchor numbers from main, both on the five training
folds, settle it without reading the diff:
    gauss_rda_lam=0.9  -> pooled OOF macro-F1 0.6996
    logreg HOG-only    -> pooled OOF macro-F1 0.6110
If both reproduce, the restructure is safe to merge.

Training folds only; never touches the test sequences. Writes nothing.
Run from anywhere:  python scripts/regression_check.py   (exit code 1 on FAIL)
"""
import os
import sys
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---- repository root, same rule as the notebooks' first cell --------------
_here = Path(__file__).resolve().parent
PROJECT_ROOT = next(p for p in [_here, *_here.parents] if (p / "src" / "__init__.py").is_file())
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.cv_runner import (  # noqa: E402
    assert_no_clip_leakage, build_pipeline, load_data, pooled_metrics, run_cv,
)
from src.evaluation.evaluate import make_lisa_loss_matrix  # noqa: E402
from src.models.gaussian_model import GaussianBayesClassifier  # noqa: E402

SEED = 0
LOSS = make_lisa_loss_matrix()
data = load_data(PROJECT_ROOT)

pd.set_option("display.width", 160)

ANCHORS = {
    "gauss_rda_lam=0.9": {"macro_f1": 0.6996, "color_error_rate": 0.0124,
                          "shape_error_rate": 0.0807, "red_to_green": 0.00115},
    "logreg_hog":        {"macro_f1": 0.6110, "balanced_accuracy": 0.6400,
                          "color_error_rate": 0.0290, "red_to_green": 0.0180},
}
TOL = 0.002          # looser than rounding, tighter than any real change

checks = []

gauss = run_cv(lambda: build_pipeline(
    GaussianBayesClassifier(covariance_type="rda", rda_lambda=0.9),
    n_pca=32, pca_mode="global", seed=SEED), data, "gauss_rda_lam=0.9")
checks.append(("gauss_rda_lam=0.9", pooled_metrics(data, gauss, LOSS)))

data_hog = {**data, "X": data["X"][:, 41:]}
logreg = run_cv(lambda: Pipeline([
    ("scale", StandardScaler()),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
]), data_hog, "logreg_hog")
checks.append(("logreg_hog", pooled_metrics(data, logreg, LOSS)))

rows, ok = [], True
for name, got in checks:
    for metric, expected in ANCHORS[name].items():
        delta = got[metric] - expected
        passed = abs(delta) <= TOL
        ok &= passed
        rows.append({"config": name, "metric": metric, "expected": expected,
                     "now": round(got[metric], 4), "delta": round(delta, 4),
                     "ok": "PASS" if passed else "FAIL"})
print(pd.DataFrame(rows).to_string(index=False))

# Protocol guards that must survive any restructure.
assert_no_clip_leakage(data["clip"], data["fold"])
print("clip-leakage guard present and passing")

print("\nREGRESSION CHECK:", "PASS — safe to merge" if ok else
      "FAIL — do not merge; numbers moved, discuss with Jingqi")
sys.exit(0 if ok else 1)
