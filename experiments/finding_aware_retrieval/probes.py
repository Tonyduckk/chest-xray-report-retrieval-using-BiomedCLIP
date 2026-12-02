"""Estimate report-label distributions from frozen paired BiomedCLIP features.

Each fit uses only the feature and label arrays passed by the caller. Labels
retain the CheXbert codes blank=0, positive=1, negative=2 and uncertain=3.
Predictions are probability estimates for these report labels.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


N_CLASSES = 4
N_FINDINGS = 13


def _unit_rows(vectors):
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(lengths, 1e-12)


def _features(views, feature):
    views = np.asarray(views, dtype=np.float64)
    if views.ndim != 3 or views.shape[1] != 2 or views.shape[2] == 0:
        raise ValueError("Expected [studies, 2, dimensions] frontal/lateral features")
    if not np.isfinite(views).all():
        raise ValueError("Non-finite BiomedCLIP feature")
    if feature == "frontal":
        return _unit_rows(views[:, 0])
    if feature == "lateral":
        return _unit_rows(views[:, 1])
    if feature == "mean":
        return _unit_rows(views[:, 0] + views[:, 1])
    if feature == "concat":
        return np.concatenate((_unit_rows(views[:, 0]), _unit_rows(views[:, 1])), axis=1) / np.sqrt(2)
    raise ValueError(f"Unknown feature representation: {feature}")


@dataclass(frozen=True)
class FindingProbe:
    """All fitted parameters and class priors for one image-side probe."""

    feature: str
    method: str
    class_prior: np.ndarray
    mean: np.ndarray
    weights: np.ndarray
    bias: np.ndarray
    smoothing: float

    def predict_proba(self, views):
        """Return [studies, 13, 4] rows that sum to one along the last axis."""
        with threadpool_limits(limits=2):
            X = _features(views, self.feature)
            out = ((X - self.mean) @ self.weights + self.bias).reshape(-1, N_FINDINGS, N_CLASSES)
            if self.method == "ridge":
                out = out.clip(0.0, 1.0)
                total = out.sum(axis=-1, keepdims=True)
                out = np.divide(out, total, out=np.broadcast_to(self.class_prior, out.shape).copy(), where=total > 0)
            else:
                out = softmax(out, axis=-1)
            return ((1 - self.smoothing) * out + self.smoothing * self.class_prior).astype(np.float32)


def _fit_ridge(centered, labels, penalty):
    one_hot = np.eye(N_CLASSES)[labels].reshape(len(labels), -1)
    intercept = one_hot.mean(axis=0)
    gram = centered.T @ centered
    gram.flat[:: len(gram) + 1] += penalty
    factor = cho_factor(gram, overwrite_a=True, check_finite=False)
    weights = cho_solve(factor, centered.T @ (one_hot - intercept), check_finite=False)
    return weights, intercept


def _fit_logistic(centered, labels, penalty):
    dimension = centered.shape[1]
    weights = np.zeros((dimension, N_FINDINGS, N_CLASSES))
    intercept = np.full((N_FINDINGS, N_CLASSES), -np.inf)
    for finding, finding_labels in enumerate(labels.T):
        classes = np.unique(finding_labels)
        if len(classes) == 1:
            intercept[finding, classes[0]] = 0.0
            continue
        estimator = LogisticRegression(C=1.0 / penalty, solver="lbfgs", max_iter=400, tol=1e-5)
        estimator.fit(centered, finding_labels)
        if len(classes) == 2:
            intercept[finding, classes[0]] = 0.0
            intercept[finding, classes[1]] = estimator.intercept_[0]
            weights[:, finding, classes[1]] = estimator.coef_[0]
        else:
            intercept[finding, classes] = estimator.intercept_
            weights[:, finding, classes] = estimator.coef_.T
    return weights.reshape(dimension, -1), intercept.ravel()


def fit_probe(views, labels, *, feature="concat", method="ridge", regularization=1.0, smoothing=0.02):
    """Fit a regularized linear probe using TRAIN-only labels.

    Regularization multiplies the average diagonal of the centered feature
    covariance sum. Lower values permit larger weights. The fractional blend
    with the smoothed TRAIN prior keeps every prediction defined when a class
    is absent or extremely rare in a fold.
    """
    if method not in {"ridge", "logistic"}:
        raise ValueError(f"Unknown probe method: {method}")
    if not np.isfinite(regularization) or regularization <= 0 or not 0 <= smoothing <= 1:
        raise ValueError("Expected positive regularization and smoothing in [0, 1]")
    with threadpool_limits(limits=2):
        X = _features(views, feature)
        labels = np.asarray(labels)
        if len(X) == 0 or labels.shape != (len(X), N_FINDINGS) or not np.isin(labels, range(N_CLASSES)).all():
            raise ValueError("Expected nonempty [studies, 13] labels with codes 0 through 3")
        labels = labels.astype(np.int64)
        prior = (np.eye(N_CLASSES)[labels].sum(axis=0) + 0.5) / (len(labels) + 0.5 * N_CLASSES)
        mean = X.mean(axis=0)
        centered = X - mean
        variance_sum = (centered ** 2).sum() / centered.shape[1]
        penalty = regularization * max(variance_sum, 1e-8)
        fitter = _fit_ridge if method == "ridge" else _fit_logistic
        weights, intercept = fitter(centered, labels, penalty)
        return FindingProbe(feature, method, prior, mean, weights, intercept, smoothing)

