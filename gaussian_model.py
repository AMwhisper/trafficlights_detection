"""
Gaussian class-conditional Bayes classifier.

A generative classifier: fit p(x | class) as a multivariate normal per class by
maximum likelihood, combine with class priors, classify by the posterior.

The whole file is really about one problem. With 10,392 samples spread across
six classes, `warningLeft` contributes ~48 samples per training fold, while a
full covariance in d dimensions needs d(d+1)/2 free parameters. The ML estimate
for that class is rank-deficient, its density is noise, and the posterior never
selects it. Every covariance_type below is a different answer to that problem.

See gmm_model.py for the mixture version, and cv_runner.py for the metrics and
the minimum-risk decision rule.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.covariance import ledoit_wolf, oas
from sklearn.utils.validation import check_is_fitted


# --------------------------------------------------------------------------
# Gaussian density helper
# --------------------------------------------------------------------------
class _GaussianDensity:
    """Multivariate normal log-density via Cholesky, with jitter fallback."""

    def __init__(self, mean, cov, max_jitter_tries=6):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.d = self.mean.shape[0]
        cov = np.asarray(cov, dtype=np.float64)
        jitter = 0.0
        scale = max(np.trace(cov) / self.d, 1e-12)
        for attempt in range(max_jitter_tries):
            try:
                self._chol = cho_factor(cov + jitter * np.eye(self.d), lower=True)
                break
            except LinAlgError:
                jitter = scale * (10.0 ** (attempt - 8))
        else:
            raise LinAlgError(
                "covariance is not positive definite even after jitter; "
                "reduce PCA dimension or increase shrinkage"
            )
        self.jitter_used = jitter
        self.log_det = 2.0 * np.sum(np.log(np.abs(np.diag(self._chol[0]))))

    def log_pdf(self, X):
        diff = np.asarray(X, dtype=np.float64) - self.mean
        sol = cho_solve(self._chol, diff.T).T
        maha = np.einsum("ij,ij->i", diff, sol)
        return -0.5 * (self.d * np.log(2.0 * np.pi) + self.log_det + maha)


def _regularize_covariance(X_k, covariance_type, shrinkage, reg_covar):
    """Return a regularized ML covariance estimate for one class."""
    n, d = X_k.shape
    if covariance_type in ("full", "diag", "shrinkage"):
        cov = np.cov(X_k, rowvar=False, bias=False) if n > 1 else np.zeros((d, d))
        cov = np.atleast_2d(cov)
        if covariance_type == "diag":
            cov = np.diag(np.diag(cov))
        elif covariance_type == "shrinkage":
            target = np.trace(cov) / d
            cov = (1.0 - shrinkage) * cov + shrinkage * target * np.eye(d)
    elif covariance_type == "ledoit_wolf":
        cov, _ = ledoit_wolf(X_k, assume_centered=False)
    elif covariance_type == "oas":
        cov, _ = oas(X_k, assume_centered=False)
    else:
        raise ValueError(f"unknown covariance_type {covariance_type!r}")
    return cov + reg_covar * np.eye(d)


# --------------------------------------------------------------------------
# Gaussian class-conditional Bayes classifier
# --------------------------------------------------------------------------
class GaussianBayesClassifier(BaseEstimator, ClassifierMixin):
    """Bayes classifier with Gaussian class-conditional densities fit by ML.

    Parameters
    ----------
    covariance_type : {'full', 'diag', 'shrinkage', 'ledoit_wolf', 'oas',
                       'tied', 'rda'}
        'full' is the textbook ML estimate and needs n_k >> d per class, which
        warningLeft (60 samples total) will not satisfy at any useful
        dimension. 'shrinkage' interpolates toward a scaled identity with a
        fixed intensity; 'ledoit_wolf' and 'oas' choose the intensity
        analytically. 'tied' pools a single covariance across classes
        (equivalent to LDA): maximally sample-efficient, but every class is
        forced to share one shape.

        'rda' is the recommended default when class counts are this uneven.
        It shrinks each class covariance toward the POOLED covariance rather
        than toward the identity:

            S_k(l, g) = (1-g) * [(1-l) * S_k + l * S_pooled]
                        + g * (tr(.)/d) * I

        so warningLeft borrows its orientation from the ~10,000 samples in the
        other classes while keeping its own mean, instead of collapsing to a
        sphere. l=0 recovers per-class covariances, l=1 recovers 'tied'.
        Sweep rda_lambda over the folds; the selected value is itself a
        reportable result about how much class-specific shape the data supports.
    shrinkage : float in [0, 1]
        Used only when covariance_type='shrinkage'.
    rda_lambda : float in [0, 1]
        Interpolation toward the pooled covariance. Used only for 'rda'.
    rda_gamma : float in [0, 1]
        Additional shrinkage toward a scaled identity. Used only for 'rda'.
    reg_covar : float
        Ridge added to every covariance diagonal for numerical safety.
    priors : {'empirical', 'uniform'} or array-like
        Keep 'empirical'. Balancing priors here and then applying a loss matrix
        would count the same asymmetry twice.

    Attributes
    ----------
    classes_, class_counts_, priors_, means_, covariances_
    condition_numbers_ : per-class covariance condition number, a direct check
        on whether the estimate is usable at the current dimension.
    """

    def __init__(
        self,
        covariance_type="rda",
        shrinkage=0.2,
        rda_lambda=0.5,
        rda_gamma=0.0,
        reg_covar=1e-6,
        priors="empirical",
    ):
        self.covariance_type = covariance_type
        self.shrinkage = shrinkage
        self.rda_lambda = rda_lambda
        self.rda_gamma = rda_gamma
        self.reg_covar = reg_covar
        self.priors = priors

    def _resolve_priors(self, counts):
        n_classes = len(counts)
        if isinstance(self.priors, str):
            if self.priors == "empirical":
                return counts / counts.sum()
            if self.priors == "uniform":
                return np.full(n_classes, 1.0 / n_classes)
            raise ValueError(f"unknown priors {self.priors!r}")
        p = np.asarray(self.priors, dtype=np.float64)
        if p.shape != (n_classes,):
            raise ValueError("priors length does not match number of classes")
        return p / p.sum()

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError("X must be 2-D")
        self.classes_, counts = np.unique(y, return_counts=True)
        self.class_counts_ = counts
        self.n_features_in_ = X.shape[1]
        self.priors_ = self._resolve_priors(counts.astype(np.float64))
        self.log_priors_ = np.log(self.priors_)

        d = self.n_features_in_
        self.means_, self.covariances_ = [], []

        if self.covariance_type == "rda":
            # Per-class scatter and the pooled within-class covariance.
            scatters, class_covs = [], []
            for cls in self.classes_:
                Xk = X[y == cls]
                if Xk.shape[0] < 2:
                    raise ValueError(
                        f"class {cls!r} has {Xk.shape[0]} sample(s); cannot fit"
                    )
                mu = Xk.mean(axis=0)
                centered = Xk - mu
                S = centered.T @ centered
                scatters.append(S)
                class_covs.append(S / max(Xk.shape[0] - 1, 1))
                self.means_.append(mu)
            pooled = np.sum(scatters, axis=0) / max(
                X.shape[0] - len(self.classes_), 1
            )
            lam = float(np.clip(self.rda_lambda, 0.0, 1.0))
            gam = float(np.clip(self.rda_gamma, 0.0, 1.0))
            for cov_k in class_covs:
                cov = (1.0 - lam) * cov_k + lam * pooled
                if gam > 0.0:
                    target = np.trace(cov) / d
                    cov = (1.0 - gam) * cov + gam * target * np.eye(d)
                self.covariances_.append(cov + self.reg_covar * np.eye(d))
        elif self.covariance_type == "tied":
            pooled = np.zeros((d, d))
            for k, cls in enumerate(self.classes_):
                Xk = X[y == cls]
                mu = Xk.mean(axis=0)
                centered = Xk - mu
                pooled += centered.T @ centered
                self.means_.append(mu)
            dof = max(X.shape[0] - len(self.classes_), 1)
            pooled = pooled / dof + self.reg_covar * np.eye(d)
            self.covariances_ = [pooled for _ in self.classes_]
        else:
            for cls in self.classes_:
                Xk = X[y == cls]
                if Xk.shape[0] < 2:
                    raise ValueError(
                        f"class {cls!r} has {Xk.shape[0]} sample(s); cannot fit"
                    )
                self.means_.append(Xk.mean(axis=0))
                self.covariances_.append(
                    _regularize_covariance(
                        Xk, self.covariance_type, self.shrinkage, self.reg_covar
                    )
                )

        self.means_ = np.asarray(self.means_)
        self._densities = [
            _GaussianDensity(m, c) for m, c in zip(self.means_, self.covariances_)
        ]
        self.condition_numbers_ = np.array(
            [np.linalg.cond(c) for c in self.covariances_]
        )
        return self

    def class_log_likelihood(self, X):
        """log p(x | class) for each class, shape (n_samples, n_classes)."""
        check_is_fitted(self, "_densities")
        X = np.asarray(X, dtype=np.float64)
        return np.column_stack([dens.log_pdf(X) for dens in self._densities])

    def predict_log_proba(self, X):
        joint = self.class_log_likelihood(X) + self.log_priors_
        return joint - logsumexp(joint, axis=1, keepdims=True)

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        joint = self.class_log_likelihood(X) + self.log_priors_
        return self.classes_[np.argmax(joint, axis=1)]
