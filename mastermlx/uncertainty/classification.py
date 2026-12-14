"""Split conformal prediction sets from class probabilities."""

import numpy as np

from ..base import BaseReport
from ..utils.estimator import clone
from ..utils.validation import check_X, check_same_rows, check_y
from .conformal import _ConformalBase, _rank


class ConformalClassifier(_ConformalBase):
    """Calibrate a probability cutoff using a separate labeled sample.

    Probability columns follow the fitted classifier's classes_ order.
    Ties at the cutoff are included. Prediction sets can be empty.
    """

    def __init__(self, estimator, coverage=0.95):
        super().__init__(estimator, coverage)
        self.threshold_: float | None = None

    def fit(self, X, y=None):
        self._target()
        X = check_X(X, dtype=float, ensure_all_finite=True)
        y = check_y(y)
        check_same_rows(X, y)
        estimator = clone(self.estimator)
        estimator.fit(X, y)
        if not callable(getattr(estimator, "predict_proba", None)):
            raise TypeError("classifier must implement predict_proba")
        final = estimator.steps_[-1][1] if getattr(estimator, "steps_", None) else estimator
        classes = np.asarray(getattr(final, "classes_", None))
        if classes.ndim != 1 or not np.array_equal(np.unique(y), np.sort(classes)):
            raise ValueError("classes_ must contain each training class exactly once")
        self.estimator_ = estimator
        self.classes_ = classes.copy()
        self._set_n_features(X)
        self.threshold_ = self.coverage_ = self.n_calibration_ = None
        return self

    def predict_proba(self, X):
        self._check_fitted("estimator_")
        X = self._check_X(X, dtype=float, ensure_all_finite=True)
        p = np.asarray(self.estimator_.predict_proba(X), dtype=float)
        if (p.shape != (X.shape[0], len(self.classes_)) or not np.isfinite(p).all()
                or np.any((p < 0) | (p > 1)) or not np.allclose(p.sum(axis=1), 1)):
            raise ValueError("invalid class probabilities")
        return p

    def predict(self, X):
        """Return the most probable label for each row."""
        p = self.predict_proba(X)
        return self.classes_[p.argmax(axis=1)]

    def score(self, X, y):
        pred = self.predict(X)
        y = check_y(y)
        check_same_rows(pred, y)
        return float(np.mean(pred == y))

    def calibrate(self, X, y):
        """Use the corrected lower order statistic of true-class probabilities."""
        target = self._target()
        p = self.predict_proba(X)
        y = check_y(y)
        check_same_rows(p, y)
        matches = y[:, None] == self.classes_
        if not matches.any(axis=1).all():
            raise ValueError("unknown calibration class")
        # Equivalent to ranking 1 - p, without subtracting small probabilities.
        index = len(y) - _rank(len(y), target)
        self.threshold_ = float(np.partition(p[matches], index)[index])
        self.coverage_ = target
        self.n_calibration_ = len(y)
        return self

    def predict_set(self, X):
        """Return one array of accepted labels per sample in classes_ order."""
        if self.threshold_ is None or self.coverage_ != self._target():
            raise RuntimeError("call calibrate after fitting or changing coverage")
        return [self.classes_[mask] for mask in self.predict_proba(X) >= self.threshold_]

    def set_report(self, X, y):
        """Report coverage, average cardinality and fraction of empty sets."""
        sets = self.predict_set(X)
        y = check_y(y)
        if len(y) != len(sets):
            raise ValueError("X and y must contain the same number of samples")
        sizes = np.asarray([len(labels) for labels in sets])
        return BaseReport({
            "target_coverage": self.coverage_,
            "empirical_coverage": float(np.mean([v in labels for v, labels in zip(y, sets)])),
            "mean_size": float(sizes.mean()),
            "empty_rate": float(np.mean(sizes == 0)),
            "n_samples": len(y),
            "n_calibration": self.n_calibration_,
        })
