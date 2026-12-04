"""
Gaussian mixture class-conditional Bayes classifier.

Same generative structure as gaussian_model.py, but each class density is a
mixture rather than a single Gaussian. The motivation is specific to this
dataset: every signal state looks substantially different by day and by night
(blooming, glare, reflections), so one Gaussian has to straddle both appearance
modes while a two-component mixture can place one component on each.

Component selection is the interesting part. BIC is cheap but assumes
independent samples; crops drawn from 5x-subsampled video are still temporally
correlated, so the effective sample size is below n and BIC under-penalizes
complexity. selection="cv" scores held-out log-likelihood over clip-grouped
folds instead. Running both and reporting the disagreement says something real
about the data.

See gaussian_model.py for the single-Gaussian version, and cv_runner.py for the
metrics and the minimum-risk decision rule.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import LinAlgError
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.mixture import GaussianMixture
from sklearn.utils.validation import check_is_fitted


# --------------------------------------------------------------------------
# Per-class Gaussian mixture classifier
# --------------------------------------------------------------------------
class GMMBayesClassifier(BaseEstimator, ClassifierMixin):
    """Bayes classifier with a Gaussian mixture per class.

    Motivated by the day/night bimodality of each signal state: a single
    Gaussian has to straddle both appearance modes, while a two-component
    mixture can place one component on each.

    Parameters
    ----------
    n_components : int or sequence of int
        A sequence triggers model selection per class. The grid is capped at
        n_k // min_samples_per_component so rare classes cannot request more
        components than their sample count supports.
    covariance_type : {'diag', 'full', 'tied', 'spherical'}
        'diag' is the right default after PCA: components are then axis-aligned
        in the PCA basis, which costs little since PCA already decorrelates
        globally, and it keeps the parameter count low enough for warningLeft.
    selection : {'bic', 'aic', 'cv'}
        'bic' is cheap but assumes independent samples. Subsampled video frames
        are still correlated, so the effective sample size is below n and BIC
        under-penalizes complexity. 'cv' scores held-out log-likelihood over
        grouped folds (pass `groups` to fit) and is the honest version.
    min_samples_per_component : int
        Lower bound on samples per component when capping the grid.

    Attributes
    ----------
    best_n_components_ : dict mapping class label -> selected component count
    selection_scores_ : dict mapping class label -> {n_components: score}
    """

    def __init__(
        self,
        n_components=(1, 2, 3, 4, 6),
        covariance_type="diag",
        reg_covar=1e-4,
        selection="bic",
        min_samples_per_component=50,
        n_init=3,
        max_iter=200,
        cv_folds=3,
        priors="empirical",
        random_state=0,
    ):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.reg_covar = reg_covar
        self.selection = selection
        self.min_samples_per_component = min_samples_per_component
        self.n_init = n_init
        self.max_iter = max_iter
        self.cv_folds = cv_folds
        self.priors = priors
        self.random_state = random_state

    def _make_gmm(self, n_components):
        return GaussianMixture(
            n_components=n_components,
            covariance_type=self.covariance_type,
            reg_covar=self.reg_covar,
            n_init=self.n_init,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )

    def _candidate_grid(self, n_samples):
        grid = (
            [self.n_components]
            if np.isscalar(self.n_components)
            else list(self.n_components)
        )
        cap = max(1, n_samples // self.min_samples_per_component)
        feasible = sorted({c for c in grid if c <= cap})
        return feasible or [1]

    def _cv_score(self, Xk, groups_k, n_components):
        """Mean held-out log-likelihood per sample over grouped folds."""
        from sklearn.model_selection import GroupKFold, KFold

        if groups_k is not None and len(np.unique(groups_k)) >= 2:
            n_splits = min(self.cv_folds, len(np.unique(groups_k)))
            splitter = GroupKFold(n_splits=n_splits).split(Xk, groups=groups_k)
        else:
            n_splits = min(self.cv_folds, Xk.shape[0])
            splitter = KFold(
                n_splits=n_splits, shuffle=True, random_state=self.random_state
            ).split(Xk)
        scores = []
        for tr, te in splitter:
            if tr.size < n_components * 2 or te.size == 0:
                continue
            try:
                gmm = self._make_gmm(n_components).fit(Xk[tr])
                scores.append(float(np.mean(gmm.score_samples(Xk[te]))))
            except (ValueError, LinAlgError):
                scores.append(-np.inf)
        return float(np.mean(scores)) if scores else -np.inf

    def _select_for_class(self, Xk, groups_k):
        grid = self._candidate_grid(Xk.shape[0])
        scores = {}
        for c in grid:
            if self.selection == "cv":
                scores[c] = self._cv_score(Xk, groups_k, c)  # higher is better
            else:
                gmm = self._make_gmm(c).fit(Xk)
                crit = gmm.bic(Xk) if self.selection == "bic" else gmm.aic(Xk)
                scores[c] = -float(crit)  # negate so higher is better
        best = max(scores, key=scores.get)
        return best, scores

    def fit(self, X, y, groups=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        groups = None if groups is None else np.asarray(groups)
        self.classes_, counts = np.unique(y, return_counts=True)
        self.class_counts_ = counts
        self.n_features_in_ = X.shape[1]

        if isinstance(self.priors, str):
            if self.priors == "empirical":
                p = counts / counts.sum()
            elif self.priors == "uniform":
                p = np.full(len(self.classes_), 1.0 / len(self.classes_))
            else:
                raise ValueError(f"unknown priors {self.priors!r}")
        else:
            p = np.asarray(self.priors, dtype=np.float64)
            p = p / p.sum()
        self.priors_ = p
        self.log_priors_ = np.log(p)

        self.models_ = {}
        self.best_n_components_ = {}
        self.selection_scores_ = {}
        for cls in self.classes_:
            mask = y == cls
            Xk = X[mask]
            gk = None if groups is None else groups[mask]
            best, scores = self._select_for_class(Xk, gk)
            self.best_n_components_[cls] = best
            self.selection_scores_[cls] = scores
            self.models_[cls] = self._make_gmm(best).fit(Xk)
        return self

    def class_log_likelihood(self, X):
        check_is_fitted(self, "models_")
        X = np.asarray(X, dtype=np.float64)
        return np.column_stack(
            [self.models_[cls].score_samples(X) for cls in self.classes_]
        )

    def predict_log_proba(self, X):
        joint = self.class_log_likelihood(X) + self.log_priors_
        return joint - logsumexp(joint, axis=1, keepdims=True)

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        joint = self.class_log_likelihood(X) + self.log_priors_
        return self.classes_[np.argmax(joint, axis=1)]
