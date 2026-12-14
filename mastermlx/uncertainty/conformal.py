"""Conformal prediction utilities and split regression."""

from __future__ import annotations

from abc import abstractmethod
from decimal import Decimal
from math import ceil
from numbers import Real
from typing import Any

import numpy as np

from ..base import BaseEstimator, BaseReport
from ..utils.estimator import clone
from ..utils.metrics import r2_score
from ..utils.validation import check_X_y, check_same_rows, check_y


def _rank(n, target):
    # Avoid rounding an exact integer rank upward (e.g. 0.56 * 100).
    rank = ceil(Decimal(str(target)) * (n + 1))
    if rank > n:
        raise ValueError(
            f"Too few calibration rows for coverage={target}. "
            f"With {n} rows the largest finite rank gives coverage {n}/{n + 1}."
        )
    return rank


def _predict(estimator, X):
    pred = np.asarray(estimator.predict(X), dtype=float)
    if pred.shape != (X.shape[0],) or not np.isfinite(pred).all():
        raise ValueError("estimator must return one finite prediction per row")
    return pred


class _ConformalBase(BaseEstimator):
    def __init__(self, estimator, coverage=0.95):
        self.estimator = estimator
        self.coverage = coverage
        self.estimator_: Any = None
        self.n_calibration_: int | None = None
        self.coverage_: float | None = None

    def _target(self):
        if not isinstance(self.coverage, Real) or not 0 < float(self.coverage) < 1:
            raise ValueError("coverage must be strictly between 0 and 1")
        return float(self.coverage)


class _IntervalRegressor(_ConformalBase):
    @abstractmethod
    def predict_interval(self, X):
        """Return point predictions, lower bounds and upper bounds."""

    def predict(self, X):
        """Return finite point predictions, including before calibration."""
        self._check_fitted("estimator_")
        X = self._check_X(X, dtype=float, ensure_all_finite=True)
        return _predict(self.estimator_, X)

    def interval_report(self, X, y):
        """Measure empirical coverage and mean width on an independent test set."""
        _, lower, upper = self.predict_interval(X)
        y = check_y(y, dtype=float, ensure_all_finite=True)
        check_same_rows(lower, y)
        covered = (lower <= y) & (y <= upper)
        return BaseReport({
            "target_coverage": self.coverage_,
            "empirical_coverage": float(covered.mean()),
            "mean_width": float(np.mean(upper - lower)),
            "n_samples": len(y),
            "n_calibration": self.n_calibration_,
        })

    def score(self, X, y):
        """Return R² for point predictions."""
        pred = self.predict(X)
        y = check_y(y, dtype=float, ensure_all_finite=True)
        check_same_rows(pred, y)
        return r2_score(y, pred)


class ConformalRegressor(_IntervalRegressor):
    """Add symmetric split conformal intervals to a point regressor.

    Fit on training rows, then call calibrate on a separate labeled sample.
    Exchangeability of calibration and future observations conditional on the
    fitted model gives marginal coverage, not a guarantee for each input.
    """

    def __init__(self, estimator, coverage=0.95):
        super().__init__(estimator, coverage)
        self.radius_: float | None = None

    def fit(self, X, y=None):
        """Train a fresh estimator and discard any previous calibration."""
        self._target()
        X, y = check_X_y(X, y, dtype=float, y_dtype=float, ensure_all_finite=True)
        estimator = clone(self.estimator)
        estimator.fit(X, y)
        self.estimator_ = estimator
        self._set_n_features(X)
        self.radius_ = self.n_calibration_ = self.coverage_ = None
        return self

    def calibrate(self, X, y):
        """Replace the radius using the corrected absolute-residual order statistic."""
        self._check_fitted("estimator_")
        target = self._target()
        X, y = self._check_X_y(X, y, dtype=float, y_dtype=float, ensure_all_finite=True)
        n = len(y)
        rank = _rank(n, target)
        residuals = np.abs(y - self.predict(X))
        if not np.isfinite(residuals).all():
            raise ValueError("calibration residuals must be finite")
        self.radius_ = float(np.partition(residuals, rank - 1)[rank - 1])
        self.n_calibration_ = n
        self.coverage_ = target
        return self

    def predict_interval(self, X):
        """Return (point predictions, inclusive lower bounds, inclusive upper bounds)."""
        if self.radius_ is None or self.coverage_ != self._target():
            raise RuntimeError("call calibrate after fitting or changing coverage")
        pred = self.predict(X)
        return pred, pred - self.radius_, pred + self.radius_
