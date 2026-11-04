from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ..accel import pairwise_squared_euclidean
from ..accel.ml_kernels import kmeans_assign, kmeans_update
from ..base import BaseEstimator
from ..utils import check_2d_array
from ..utils.random import resolve_rng


def _squared_euclidean_distances(X, centers):
    return pairwise_squared_euclidean(X, centers)


class KMeans(BaseEstimator):
    """K-means clustering with k-means++ initialization.

    When fewer distinct sample positions exist than requested clusters,
    centers may repeat and fewer non-empty clusters may be returned.
    """

    def __init__(self, n_clusters=8, init="kmeans++", n_init=10, max_iter=300, tol=1e-4, random_state=None):
        self.n_clusters = int(n_clusters)
        self.init = init
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.random_state = random_state
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = 0

    def _init_centers(self, X, rng):
        n_samples = X.shape[0]
        if self.n_clusters < 1 or self.n_clusters > n_samples:
            raise ValueError("n_clusters must be between 1 and the number of samples")
        if self.init not in {"kmeans++", "random"}:
            raise ValueError("init must be 'kmeans++' or 'random'")

        if self.init == "random":
            indices = rng.choice(n_samples, size=self.n_clusters, replace=False)
            return X[indices].copy()

        centers = np.empty((self.n_clusters, X.shape[1]), dtype=float)
        first = int(rng.integers(0, n_samples))
        centers[0] = X[first]
        closest_dist_sq = _squared_euclidean_distances(X, centers[:1]).ravel()

        for i in range(1, self.n_clusters):
            total_distance = np.sum(closest_dist_sq)
            if total_distance == 0.0:
                # Every distinct position is already covered. Repeated centers
                # are unavoidable when n_clusters exceeds the unique row count.
                centers[i:] = X[rng.integers(0, n_samples, size=self.n_clusters - i)]
                break
            probs = closest_dist_sq / total_distance
            idx = int(rng.choice(n_samples, p=probs))
            centers[i] = X[idx]
            dist_sq = _squared_euclidean_distances(X, centers[i : i + 1]).ravel()
            closest_dist_sq = np.minimum(closest_dist_sq, dist_sq)

        return centers

    def _assign_labels(self, X, centers):
        return kmeans_assign(X, centers)

    def _update_centers(self, X, labels, old_centers, rng):
        sums, counts = kmeans_update(X, labels, self.n_clusters)
        centers = np.empty_like(old_centers)
        for j in range(self.n_clusters):
            if counts[j] > 0:
                centers[j] = sums[j] / counts[j]
            else:
                centers[j] = X[int(rng.integers(0, X.shape[0]))]
        return centers

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> "KMeans":
        X = check_2d_array(X)
        if self.n_init < 1:
            raise ValueError("n_init must be at least 1")
        if self.max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        if self.tol < 0.0 or not np.isfinite(self.tol):
            raise ValueError("tol must be non-negative and finite")

        self._set_n_features(X)
        best_inertia = np.inf
        best_centers = None
        best_labels = None
        best_iter = 0

        n_runs = self.n_init
        rng = resolve_rng(self.random_state)
        for _ in range(n_runs):
            run_rng = np.random.default_rng(
                int(rng.integers(0, np.iinfo(np.uint32).max))
            )
            centers = self._init_centers(X, run_rng)
            prev_centers = centers.copy()
            prev_inertia = None

            for it in range(1, self.max_iter + 1):
                labels, min_dist_sq = self._assign_labels(X, centers)
                inertia = float(np.sum(min_dist_sq))
                centers = self._update_centers(X, labels, centers, run_rng)
                shift = np.linalg.norm(centers - prev_centers)

                if prev_inertia is not None and (abs(prev_inertia - inertia) < self.tol or shift < self.tol):
                    break
                prev_inertia = inertia
                prev_centers = centers.copy()

            labels, min_dist_sq = self._assign_labels(X, centers)
            inertia = float(np.sum(min_dist_sq))
            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers.copy()
                best_labels = labels.copy()
                best_iter = it

        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        self.n_iter_ = best_iter
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        if self.cluster_centers_ is None:
            raise RuntimeError("Model has not been fit yet")
        X = self._check_X(X, allow_1d=True)
        labels, _ = self._assign_labels(X, self.cluster_centers_)
        return labels

    def transform(self, X: ArrayLike) -> np.ndarray:
        if self.cluster_centers_ is None:
            raise RuntimeError("Model has not been fit yet")
        X = self._check_X(X, allow_1d=True)
        return np.sqrt(_squared_euclidean_distances(X, self.cluster_centers_))

    def fit_predict(self, X: ArrayLike, y: ArrayLike | None = None) -> np.ndarray:
        labels = self.fit(X, y).labels_
        if labels is None:
            raise RuntimeError("Model did not produce cluster labels")
        return labels
