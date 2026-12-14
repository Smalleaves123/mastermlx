import numpy as np
import pytest

import mastermlx as mlx
from mastermlx.data.cv import KFold
from mastermlx.utils.estimator import clone


class Probabilities:
    """Expose supplied probabilities in intentionally unsorted class order."""

    def fit(self, X, y):
        self.classes_ = np.array(["z", "a", "m"])
        return self

    def predict_proba(self, X):
        return X


def classifier():
    return mlx.ConformalClassifier(Probabilities(), coverage=0.6).fit(np.eye(3), ["z", "a", "m"])


def test_true_class_cutoff_ties_and_empty_sets():
    model = classifier()
    # True probabilities .9, .7, .4, .1. Rank ceil(5 * .6) = 3 from the top.
    model.calibrate([[.9, .1, 0], [.2, .7, .1], [.4, .2, .4], [.1, .8, .1]], ["z", "a", "m", "z"])
    assert model.threshold_ == .4
    X = [[.4, .4, .2], [.33, .33, .34], [.1, .15, .75]]
    assert [row.tolist() for row in model.predict_set(X)] == [["z", "a"], [], ["m"]]
    report = model.set_report(X, ["a", "m", "m"])
    assert report.empirical_coverage == pytest.approx(2 / 3)
    assert report.empty_rate == pytest.approx(1 / 3)
    assert report.mean_size == 1
    assert model.score(X, ["z", "m", "m"]) == 1


@pytest.mark.parametrize("row", [[-.1, .6, .5], [.4, .3, .2], [.2, .8, np.nan]])
def test_invalid_probabilities(row):
    with pytest.raises(ValueError):
        classifier().predict_proba([row])


def test_classifier_invalid_state_and_labels():
    model = classifier()
    with pytest.raises(RuntimeError, match="calibrate"):
        model.predict_set(np.eye(3))
    with pytest.raises(ValueError, match="unknown"):
        model.calibrate(np.eye(3), ["z", "a", "unknown"])
    model.calibrate(np.eye(3), ["z", "a", "m"])
    model.fit(np.eye(3), ["z", "a", "m"])
    with pytest.raises(RuntimeError, match="calibrate"):
        model.predict_set(np.eye(3))


def test_classifier_pipeline_roundtrip(tmp_path):
    X = np.linspace(-2, 2, 100)[:, None]
    y = np.where(X[:, 0] > 0, "right", "left")
    pipeline = mlx.Pipeline([("scale", mlx.StandardScaler()), ("clf", mlx.LogisticRegression(random_state=1))])
    model = mlx.ConformalClassifier(pipeline, coverage=.9)
    model.fit(X[::2], y[::2]).calibrate(X[1::2], y[1::2])
    assert pipeline.steps_ is None
    path = tmp_path / "classifier.mlx"
    model.save(path)
    restored = mlx.ConformalClassifier.load(path)
    assert restored.set_report(X, y) == model.set_report(X, y)
    assert restored.score(X, y) > .95


@pytest.mark.parametrize("loo", [False, True])
def test_plus_matches_independent_refits_and_order_statistics(loo, tmp_path):
    X = np.arange(11, dtype=float)[:, None]
    y = np.sin(X[:, 0]) + X[:, 0] ** 2
    query = np.array([[-1.], [1.5], [6.], [12.]])
    if loo:
        model = mlx.JackknifePlusRegressor(mlx.LinearRegression(), .75)
        blocks = [[i] for i in range(len(y))]
    else:
        model = mlx.CVPlusRegressor(mlx.LinearRegression(), .75, cv=3, random_state=7)
        blocks = [test for _, test in KFold(3, shuffle=True, random_state=7).split(X)]
    model.fit(X, y)
    lows, highs = [], []
    for block in blocks:
        train = np.delete(np.arange(len(y)), block)
        f = np.poly1d(np.polyfit(X[train, 0], y[train], 1))
        for i in block:
            residual = abs(y[i] - f(X[i, 0]))
            lows.append(f(query[:, 0]) - residual)
            highs.append(f(query[:, 0]) + residual)
    point, lower, upper = model.predict_interval(query, batch_size=3)
    # 11 rows, upper rank 9 and lower rank 3, both one-based.
    np.testing.assert_allclose(lower, np.sort(lows, axis=0)[2])
    np.testing.assert_allclose(upper, np.sort(highs, axis=0)[8])
    np.testing.assert_allclose(point, np.polyval(np.polyfit(X[:, 0], y, 1), query[:, 0]))
    assert clone(model).estimator_ is None
    path = tmp_path / "plus.mlx"
    model.save(path)
    restored = type(model).load(path)
    np.testing.assert_allclose(restored.predict_interval(query), (point, lower, upper))
    assert restored.interval_report(query, point).mean_width == pytest.approx(np.mean(upper - lower))


def test_plus_validation():
    X = np.arange(20)[:, None]
    y = X[:, 0]
    for kwargs in ({"cv": 1}, {"cv": 2.5}, {"coverage": .4}, {"coverage": .999}):
        with pytest.raises(ValueError):
            mlx.CVPlusRegressor(mlx.LinearRegression(), **kwargs).fit(X, y)
    model = mlx.CVPlusRegressor(mlx.LinearRegression()).fit(X, y)
    with pytest.raises(ValueError, match="batch_size"):
        model.predict_interval(X, batch_size=0)
    model.coverage = .8
    with pytest.raises(RuntimeError, match="refit"):
        model.predict_interval(X)
