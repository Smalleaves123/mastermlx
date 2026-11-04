from __future__ import annotations

import numpy as np
from typing import cast

from ..base import BaseEstimator
from ..config import get_backend
from ..utils import accuracy, check_1d_array, check_2d_array, r2_score

try:
    from ._hist_cpp import fit_hist_tree as _fit_hist_cpp
    from ._hist_cpp import predict_hist_tree as _predict_hist_cpp
except ImportError:  # pragma: no cover - optional compiled extension
    _fit_hist_cpp = None
    _predict_hist_cpp = None


def _bin_data(X, n_bins=256, *, edges=None):
    """Bin feature columns, optionally reusing fitted training edges."""
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    if edges is not None:
        if len(edges) != d:
            raise ValueError("bin edges must contain one array per feature")
        binned = np.zeros((n, d), dtype=np.int32)
        for j, fitted_edges in enumerate(edges):
            fitted_edges = np.asarray(fitted_edges, dtype=float)
            if fitted_edges.ndim != 1 or fitted_edges.size == 0:
                raise ValueError("each fitted bin edge array must be non-empty and 1D")
            if np.isneginf(fitted_edges[0]) and np.isposinf(fitted_edges[-1]):
                values = np.digitize(X[:, j], fitted_edges[:-1]) - 1
                max_bin = fitted_edges.size - 2
            else:
                # Low-cardinality training columns store their sorted unique
                # values.  searchsorted maps unseen validation/prediction
                # values to the same ordered bin coordinate system.
                values = np.searchsorted(fitted_edges, X[:, j], side="left")
                max_bin = fitted_edges.size - 1
            binned[:, j] = np.clip(values, 0, max_bin)
        return binned, list(edges)

    n_bins = min(n_bins, n)
    binned = np.zeros((n, d), dtype=np.int32)
    edges = []
    for j in range(d):
        col = X[:, j]
        uniq = np.unique(col)
        if uniq.size <= n_bins:
            # Use unique values directly
            mapping = {v: i for i, v in enumerate(uniq)}
            binned[:, j] = np.array([mapping[v] for v in col], dtype=np.int32)
            edges.append(uniq)
        else:
            percentiles = np.linspace(0, 100, n_bins + 1)
            bin_edges = np.percentile(col, percentiles)
            bin_edges[0] = -np.inf
            bin_edges[-1] = np.inf
            binned[:, j] = np.digitize(col, bin_edges[:-1]) - 1
            binned[:, j] = np.clip(binned[:, j], 0, n_bins - 1)
            edges.append(bin_edges)
    return binned, edges


def _missing_value_fills(X):
    """Return finite per-column medians used to make histogram input dense."""
    X = np.asarray(X, dtype=float)
    if np.any(np.isinf(X)):
        raise ValueError("X must not contain infinite values")
    fills = np.zeros(X.shape[1], dtype=float)
    for column in range(X.shape[1]):
        values = X[~np.isnan(X[:, column]), column]
        if values.size:
            fills[column] = float(np.median(values))
    return fills


def _fill_missing_values(X, fills):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or fills.shape != (X.shape[1],):
        raise ValueError("X and missing-value fills have incompatible shapes")
    if np.any(np.isinf(X)):
        raise ValueError("X must not contain infinite values")
    return np.where(np.isnan(X), fills[None, :], X)


class _HistNode:
    def __init__(self):
        self.left = self.right = None
        self.feat = -1
        self.bin_idx = -1
        self.value = 0.0


class _HistTree:
    def __init__(self, max_depth=6, min_samples_leaf=20, l2_reg=0.0, n_bins=256):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_reg = l2_reg
        self.n_bins = n_bins
        self.root = None
        self._compiled = False
        self._nodes = None
        self.feature_indices_ = None

    def fit(self, X, g, h, feature_indices=None):
        """X: binned int32 (n, d). g, h: gradients and hessians (n,)."""
        X = np.asarray(X, dtype=np.int32)
        g = np.asarray(g, dtype=float)
        h = np.asarray(h, dtype=float)
        if X.ndim != 2 or g.ndim != 1 or h.ndim != 1:
            raise ValueError("X must be 2D and g/h must be 1D")
        if X.shape[0] != g.size or g.size != h.size:
            raise ValueError("X, g, and h must have the same number of rows")
        if feature_indices is not None:
            feature_indices = np.asarray(feature_indices, dtype=int).reshape(-1)
            if feature_indices.size != X.shape[1] or np.any(feature_indices < 0):
                raise ValueError("feature_indices must match the selected X columns")
            self.feature_indices_ = feature_indices.copy()
        else:
            self.feature_indices_ = None
        n, d = X.shape
        self.n_bins = min(self.n_bins, n)
        self._compiled = False
        self._nodes = None
        if _fit_hist_cpp is not None and get_backend() in {"auto", "cpp"}:
            self._nodes = tuple(
                np.asarray(values)
                for values in _fit_hist_cpp(
                    X, g, h, self.min_samples_leaf, self.max_depth, self.l2_reg
                )
            )
            self._compiled = True
            self.root = None
            return self
        self.root = self._grow(X, g, h, np.arange(n), 0)
        return self

    def _grow(self, X, g, h, indices, depth):
        n = len(indices)
        if n == 0:
            leaf = _HistNode()
            leaf.value = 0.0
            return leaf
        g_sum = np.sum(g[indices])
        h_sum = np.sum(h[indices])
        h_sum = max(h_sum, 1e-12)

        if depth >= self.max_depth or n < self.min_samples_leaf * 2:
            leaf = _HistNode()
            leaf.value = -g_sum / (h_sum + self.l2_reg)
            return leaf

        best_gain = -1e308
        best_feat = -1
        best_bin = -1

        for feat in range(X.shape[1]):
            col = X[indices, feat].astype(np.int32)
            max_bin = np.max(col) + 1
            if max_bin <= 1:
                continue
            # Build histogram of gradient sums per bin
            hist_g = np.zeros(max_bin, dtype=float)
            hist_h = np.zeros(max_bin, dtype=float)
            hist_count = np.zeros(max_bin, dtype=np.int64)
            for k, idx in enumerate(indices):
                b = col[k]
                hist_g[b] += g[idx]
                hist_h[b] += h[idx]
                hist_count[b] += 1

            left_g, left_h = 0.0, 0.0
            left_count = 0
            for b in range(max_bin - 1):
                left_g += hist_g[b]
                left_h += hist_h[b]
                left_count += hist_count[b]
                right_g = g_sum - left_g
                right_h = h_sum - left_h
                if left_count < self.min_samples_leaf or n - left_count < self.min_samples_leaf:
                    continue
                # Newton denominators need a separate numerical safeguard;
                # Hessian sums are not sample counts (e.g. binary h <= 0.25).
                if left_h < 1e-12 or right_h < 1e-12:
                    continue
                gain = (left_g * left_g) / (left_h + self.l2_reg) + \
                       (right_g * right_g) / (right_h + self.l2_reg) - \
                       (g_sum * g_sum) / (h_sum + self.l2_reg)
                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_bin = b

        if best_feat == -1:
            leaf = _HistNode()
            leaf.value = -g_sum / (h_sum + self.l2_reg)
            return leaf

        col = X[indices, best_feat].astype(np.int32)
        left_mask = col <= best_bin
        left_idx = indices[left_mask]
        right_idx = indices[~left_mask]

        if len(left_idx) == 0 or len(right_idx) == 0:
            leaf = _HistNode()
            leaf.value = -g_sum / (h_sum + self.l2_reg)
            return leaf

        node = _HistNode()
        node.feat = best_feat
        node.bin_idx = best_bin
        node.left = self._grow(X, g, h, left_idx, depth + 1)
        node.right = self._grow(X, g, h, right_idx, depth + 1)
        return node

    def predict(self, X):
        """X: binned int32 (n, d). Returns predictions (n,)."""
        X = np.asarray(X, dtype=np.int32)
        if X.ndim != 2:
            raise ValueError("X must be a 2D binned matrix")
        if self.feature_indices_ is not None and X.shape[1] != self.feature_indices_.size:
            if np.any(self.feature_indices_ >= X.shape[1]):
                raise ValueError("X does not contain all features used by this tree")
            X = X[:, self.feature_indices_]
        if self._compiled and _predict_hist_cpp is not None and get_backend() in {"auto", "cpp"}:
            return _predict_hist_cpp(X, *self._nodes)
        if self._compiled:
            features, bins, left, right, values = cast(tuple[np.ndarray, ...], self._nodes)
            pred = np.empty(X.shape[0], dtype=float)
            for i, row in enumerate(X):
                node_idx = 0
                while features[node_idx] >= 0:
                    node_idx = left[node_idx] if row[features[node_idx]] <= bins[node_idx] else right[node_idx]
                pred[i] = values[node_idx]
            return pred
        n = X.shape[0]
        pred = np.zeros(n, dtype=float)
        for i in range(n):
            node = cast(_HistNode, self.root)
            while node.left is not None and node.right is not None:
                if X[i, node.feat] <= node.bin_idx:
                    node = cast(_HistNode, node.left)
                else:
                    node = cast(_HistNode, node.right)
            pred[i] = node.value
        return pred

    def split_features(self):
        """Return local feature indices used by non-leaf nodes."""
        if self._compiled:
            features = cast(tuple[np.ndarray, ...], self._nodes)[0]
            return np.asarray(features, dtype=int)[np.asarray(features) >= 0]
        result = []

        def visit(node):
            if node is None or node.left is None or node.right is None:
                return
            result.append(node.feat)
            visit(node.left)
            visit(node.right)

        visit(self.root)
        return np.asarray(result, dtype=int)


class _HistGBBase(BaseEstimator):
    def __init__(self, loss, n_estimators=100, learning_rate=0.1, max_depth=6,
                 min_samples_leaf=20, l2_reg=0.0, max_bins=256, random_state=None,
                 max_features=None, early_stopping=False, validation_fraction=0.1,
                 n_iter_no_change=10, tol=1e-7):
        self.loss = loss
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.l2_reg = float(l2_reg)
        self.max_bins = int(max_bins)
        self.random_state = random_state
        self.max_features = max_features
        self.early_stopping = bool(early_stopping)
        self.validation_fraction = float(validation_fraction)
        self.n_iter_no_change = int(n_iter_no_change)
        self.tol = float(tol)
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be between 0 and 1")
        if self.n_iter_no_change < 1:
            raise ValueError("n_iter_no_change must be positive")
        if not np.isfinite(self.tol) or self.tol < 0.0:
            raise ValueError("tol must be finite and non-negative")
        self.init_ = 0.0
        self.trees_ = []
        self._edges = None
        self._missing_values_ = None
        self.n_iter_ = 0
        self.train_scores_ = []
        self.validation_scores_ = []
        self.feature_importances_ = None

    def _feature_count(self, n_features):
        value = self.max_features
        if value is None:
            return n_features
        if isinstance(value, str):
            if value == "sqrt":
                return max(1, int(np.sqrt(n_features)))
            if value == "log2":
                return max(1, int(np.log2(n_features)))
            raise ValueError("max_features must be None, an int, a float, 'sqrt', or 'log2'")
        if isinstance(value, (int, np.integer)):
            if value < 1 or value > n_features:
                raise ValueError("integer max_features must be in [1, n_features]")
            return int(value)
        value = float(value)
        if not np.isfinite(value) or value <= 0.0 or value > 1.0:
            raise ValueError("float max_features must be in (0, 1]")
        return max(1, int(np.ceil(value * n_features)))

    def _grad_hess(self, y_true, raw_pred):
        raise NotImplementedError

    def _loss_value(self, y_true, raw_pred):
        if self.loss == "log_loss":
            return float(np.mean(np.logaddexp(0.0, raw_pred) - y_true * raw_pred))
        return float(np.mean((raw_pred - y_true) ** 2))

    def _compute_feature_importances(self):
        counts = np.zeros(self.n_features_in_, dtype=float)
        for tree in self.trees_:
            local_features = tree.split_features()
            if tree.feature_indices_ is None:
                original_features = local_features
            else:
                original_features = tree.feature_indices_[local_features]
            for feature in original_features:
                counts[feature] += 1.0
        total = float(np.sum(counts))
        return counts / total if total > 0.0 else counts

    def fit(self, X, y=None):
        X = check_2d_array(X)
        y = check_1d_array(y)
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have same number of rows")

        X = np.asarray(X, dtype=float)
        self.n_features_in_ = int(X.shape[1])
        rng = np.random.default_rng(self.random_state)
        validation_X = None
        validation_y = None
        if self.early_stopping:
            n_validation = max(1, int(np.ceil(X.shape[0] * self.validation_fraction)))
            if n_validation >= X.shape[0]:
                raise ValueError("early stopping requires at least two training samples")
            permutation = rng.permutation(X.shape[0])
            validation_indices = permutation[:n_validation]
            training_indices = permutation[n_validation:]
            validation_X = X[validation_indices]
            validation_y = y[validation_indices]
            X = X[training_indices]
            y = y[training_indices]

        self._missing_values_ = _missing_value_fills(X)
        X = _fill_missing_values(X, self._missing_values_)
        X_binned, self._edges = _bin_data(X, self.max_bins)
        validation_binned = None
        if validation_X is not None:
            validation_X = _fill_missing_values(validation_X, self._missing_values_)
            validation_binned, _ = _bin_data(validation_X, edges=self._edges)
        raw_pred = np.full(y.shape[0], self.init_, dtype=float)
        validation_raw = (
            None
            if validation_y is None
            else np.full(validation_y.shape[0], self.init_, dtype=float)
        )
        self.trees_ = []
        self.train_scores_ = []
        self.validation_scores_ = []
        feature_count = self._feature_count(X.shape[1])
        best_validation_loss = np.inf
        best_iteration = 0
        stale_iterations = 0

        for _ in range(self.n_estimators):
            g, h = self._grad_hess(y, raw_pred)
            if feature_count == X.shape[1]:
                feature_indices = np.arange(X.shape[1], dtype=int)
            else:
                feature_indices = np.sort(
                    rng.choice(X.shape[1], size=feature_count, replace=False).astype(int)
                )
            tree = _HistTree(self.max_depth, self.min_samples_leaf, self.l2_reg, self.max_bins)
            tree.fit(X_binned[:, feature_indices], g, h, feature_indices=feature_indices)
            update = tree.predict(X_binned[:, feature_indices])
            raw_pred += self.learning_rate * update
            self.trees_.append(tree)
            self.train_scores_.append(self._loss_value(y, raw_pred))
            if validation_binned is not None and validation_y is not None:
                validation_raw = validation_raw + self.learning_rate * tree.predict(validation_binned)
                validation_loss = self._loss_value(validation_y, validation_raw)
                self.validation_scores_.append(validation_loss)
                if validation_loss < best_validation_loss - self.tol:
                    best_validation_loss = validation_loss
                    best_iteration = len(self.trees_)
                    stale_iterations = 0
                else:
                    stale_iterations += 1
                    if stale_iterations >= self.n_iter_no_change:
                        break

        if validation_binned is not None and best_iteration < len(self.trees_):
            self.trees_ = self.trees_[:best_iteration]
            self.train_scores_ = self.train_scores_[:best_iteration]
            self.validation_scores_ = self.validation_scores_[:best_iteration]
        self.n_iter_ = len(self.trees_)
        self.feature_importances_ = self._compute_feature_importances()
        return self

    def predict_raw(self, X):
        X = np.asarray(check_2d_array(X), dtype=float)
        if self._edges is None or self._missing_values_ is None:
            raise ValueError("HistGradientBoosting estimator is not fitted")
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than the fitted data")
        X = _fill_missing_values(X, cast(np.ndarray, self._missing_values_))
        X_binned, _ = _bin_data(X, edges=cast(list[np.ndarray], self._edges))
        raw = np.full(X.shape[0], self.init_, dtype=float)
        for tree in self.trees_:
            raw += self.learning_rate * tree.predict(X_binned)
        return raw


class HistGradientBoostingClassifier(_HistGBBase):
    """Histogram-based gradient boosting for classification (binary log-loss)."""

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=6,
                 min_samples_leaf=20, l2_reg=0.0, max_bins=256, random_state=None,
                 max_features=None, early_stopping=False, validation_fraction=0.1,
                 n_iter_no_change=10, tol=1e-7):
        super().__init__(loss="log_loss", n_estimators=n_estimators,
                         learning_rate=learning_rate, max_depth=max_depth,
                         min_samples_leaf=min_samples_leaf, l2_reg=l2_reg,
                         max_bins=max_bins, random_state=random_state,
                         max_features=max_features, early_stopping=early_stopping,
                         validation_fraction=validation_fraction,
                         n_iter_no_change=n_iter_no_change, tol=tol)
        self.classes_ = None

    def _grad_hess(self, y_true, raw_pred):
        y_true = np.asarray(y_true, dtype=float)
        p = 1.0 / (1.0 + np.exp(-raw_pred))
        g = p - y_true
        h = p * (1.0 - p)
        h = np.maximum(h, 1e-12)
        return g, h

    def fit(self, X, y=None):
        X = check_2d_array(X)
        y = check_1d_array(y)
        self.classes_ = np.unique(y)
        if self.classes_.size != 2:
            raise ValueError("HistGradientBoostingClassifier only supports binary classification")
        y_bin = (y == self.classes_[1]).astype(float)
        return super().fit(X, y_bin)

    def predict_proba(self, X):
        raw = self.predict_raw(X)
        p1 = 1.0 / (1.0 + np.exp(-raw))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        proba = self.predict_proba(X)
        idx = np.argmax(proba, axis=1)
        return cast(np.ndarray, self.classes_)[idx]

    def score(self, X, y):
        return accuracy(y, self.predict(X))


class HistGradientBoostingRegressor(_HistGBBase):
    """Histogram-based gradient boosting for regression (squared error)."""

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=6,
                 min_samples_leaf=20, l2_reg=0.0, max_bins=256, random_state=None,
                 max_features=None, early_stopping=False, validation_fraction=0.1,
                 n_iter_no_change=10, tol=1e-7):
        super().__init__(loss="squared_error", n_estimators=n_estimators,
                         learning_rate=learning_rate, max_depth=max_depth,
                         min_samples_leaf=min_samples_leaf, l2_reg=l2_reg,
                         max_bins=max_bins, random_state=random_state,
                         max_features=max_features, early_stopping=early_stopping,
                         validation_fraction=validation_fraction,
                         n_iter_no_change=n_iter_no_change, tol=tol)

    def _grad_hess(self, y_true, raw_pred):
        y_true = np.asarray(y_true, dtype=float)
        g = raw_pred - y_true
        h = np.ones_like(y_true)
        return g, h

    def fit(self, X, y=None):
        X = check_2d_array(X)
        y = check_1d_array(y).astype(float)
        self.init_ = float(np.mean(y))
        return super().fit(X, y)

    def predict(self, X):
        return self.predict_raw(X)

    def score(self, X, y):
        return r2_score(y, self.predict(X))
