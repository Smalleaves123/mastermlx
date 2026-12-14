"""Cross-fitted conformal regression intervals."""

from numbers import Integral

import numpy as np

from ..data.cv import KFold, LeaveOneOut
from ..utils.estimator import clone
from ..utils.validation import check_X_y
from .conformal import _IntervalRegressor, _predict, _rank


class CVPlusRegressor(_IntervalRegressor):
    """CV+ with shuffled folds and a full-data model for point predictions.

    Coverage is nominal. Each training residual is paired with predictions
    from the model that excluded its fold. No separate calibration is needed.
    """

    def __init__(self, estimator, coverage=0.95, cv=5, random_state=0):
        super().__init__(estimator, coverage)
        self.cv = cv
        self.random_state = random_state

    def _splitter(self):
        if not isinstance(self.cv, Integral) or self.cv < 2:
            raise ValueError("cv must be an integer of at least two")
        return KFold(self.cv, shuffle=True, random_state=self.random_state)

    def fit(self, X, y=None):
        X, y = check_X_y(X, y, dtype=float, y_dtype=float, ensure_all_finite=True)
        target = self._target()
        if target < 0.5:
            raise ValueError("plus intervals require coverage >= 0.5")
        rank = _rank(len(y), target)
        folds = []
        for train, test in self._splitter().split(X, y):
            estimator = clone(self.estimator)
            estimator.fit(X[train], y[train])
            errors = np.abs(y[test] - _predict(estimator, X[test]))
            if not np.isfinite(errors).all():
                raise ValueError("fold residuals must be finite")
            folds.append((estimator, errors))
        full = clone(self.estimator)
        full.fit(X, y)
        self.estimator_ = full
        self.folds_ = folds
        self.rank_ = rank
        self.n_calibration_ = len(y)
        self.coverage_ = target
        self._set_n_features(X)
        return self

    def predict_interval(self, X, *, batch_size=128):
        """Return point predictions and paired lower and upper order statistics."""
        self._check_fitted("estimator_")
        if self.coverage_ != self._target():
            raise RuntimeError("refit after changing coverage")
        if not isinstance(batch_size, Integral) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        X = self._check_X(X, dtype=float, ensure_all_finite=True)
        point = _predict(self.estimator_, X)
        lower, upper = np.empty_like(point), np.empty_like(point)
        n = sum(len(errors) for _, errors in self.folds_)
        lo, hi = n - self.rank_, self.rank_ - 1
        for start in range(0, len(point), int(batch_size)):
            rows = slice(start, start + int(batch_size))
            low = np.empty((len(point[rows]), n))
            high = np.empty_like(low)
            offset = 0
            for model, errors in self.folds_:
                pred = _predict(model, X[rows])[:, None]
                cols = slice(offset, offset + len(errors))
                low[:, cols] = pred - errors
                high[:, cols] = pred + errors
                offset += len(errors)
            low.partition(lo, axis=1)
            high.partition(hi, axis=1)
            lower[rows], upper[rows] = low[:, lo], high[:, hi]
        return point, lower, upper


class JackknifePlusRegressor(CVPlusRegressor):
    """Leave-one-out CV+. Stores one fitted model per row plus the full fit."""

    def __init__(self, estimator, coverage=0.95):
        super().__init__(estimator, coverage)

    def _splitter(self):
        return LeaveOneOut()
