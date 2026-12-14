import numpy as np
import pytest

from mastermlx import LinearRegression, LogisticRegression, StandardScaler
from mastermlx.data.cv import GroupKFold
from mastermlx.tabular import TabularExperiment, compare_tabular_models


def regression_data():
    X = np.arange(36, dtype=float).reshape(-1, 1)
    return X, X[:, 0] * 2 + 20, np.repeat(np.arange(6), 6)


def test_cv_refits_selected_parameters():
    X, y, _ = regression_data()
    experiment = TabularExperiment(
        LinearRegression(fit_intercept=False), task="regression", cv=3,
        param_grid={"model__fit_intercept": [True]},
    ).fit(X, y)
    np.testing.assert_allclose(experiment.cv_score(X, y), 1)
    assert not experiment.model.fit_intercept


@pytest.mark.parametrize("metric", ["mae", "mse", "rmse", "neg_root_mean_squared_error"])
def test_leaderboard_uses_metric_direction(metric):
    X, y, groups = regression_data()
    result = compare_tabular_models(
        [("origin", LinearRegression(fit_intercept=False)), ("affine", LinearRegression())],
        X, y, scoring=metric, task="regression", cv=GroupKFold(3), groups=groups,
    )
    assert result.best_name == result.leaderboard[0][0] == "affine"
    assert result.best_score == pytest.approx(0, abs=1e-9)
    assert (result.leaderboard[1][1] < 0) == metric.startswith("neg_")


def test_callable_loss_direction():
    X, y, _ = regression_data()
    result = compare_tabular_models(
        [("origin", LinearRegression(fit_intercept=False)), ("affine", LinearRegression())],
        X, y, scoring=lambda a, b: np.mean(abs(a - b)), greater_is_better=False,
        task="regression", cv=3,
    )
    assert result.best_name == "affine"


def test_nested_group_splits_refit_only_on_training_rows(monkeypatch):
    X, y, groups = regression_data()
    experiment = TabularExperiment(
        LinearRegression(), preprocessing=StandardScaler(), task="regression",
        param_grid={"model__fit_intercept": [False, True]}, cv=2,
    ).fit(X, y, groups=groups)
    original = experiment.best_estimator_
    assert isinstance(experiment.searcher_.cv, GroupKFold)
    seen = []
    fit = StandardScaler.fit

    def record(self, X, *args, **kwargs):
        seen.append(set(X[:, 0]))
        return fit(self, X, *args, **kwargs)

    monkeypatch.setattr(StandardScaler, "fit", record)
    report = experiment.nested_cv_report(X, y, outer_cv=3, groups=groups)
    assert experiment.best_estimator_ is original
    assert len(seen) == 15  # 3 outer folds times (2 candidates x 2 folds + refit)
    for i, (train, _) in enumerate(GroupKFold(3).split(X, y, groups)):
        inner = seen[i * 5:i * 5 + 4]
        assert seen[i * 5 + 4] == set(X[train, 0])
        for rows in inner:
            assert rows < set(X[train, 0])
            assert len(rows) == 12
            assert len({int(row // 6) for row in rows}) == 2
    assert report.mean_score == pytest.approx(1)
    assert all(f["best_params"]["model__fit_intercept"] for f in report.folds)
    assert len(report.as_dict(json_safe=True)["scores"]) == 3


def test_nested_random_search_probability_scoring_before_fit():
    X = np.linspace(-1, 1, 60)[:, None]
    y = (X[:, 0] > 0).astype(int)
    experiment = TabularExperiment(
        LogisticRegression(random_state=1), search="random", cv=2, n_iter=2,
        param_distributions={"model__lr": [0.1, 0.2]}, scoring="roc_auc", random_state=1,
    )
    report = experiment.nested_cv_report(X, y, outer_cv=3)
    np.testing.assert_allclose(report.scores, 1)
    assert experiment.best_estimator_ is None


def test_nested_requires_search_and_refit():
    X, y, _ = regression_data()
    for kwargs in ({"search": None}, {"refit": False, "param_grid": {"model__fit_intercept": [True]}}):
        with pytest.raises(ValueError, match="refit"):
            TabularExperiment(LinearRegression(), **kwargs).nested_cv_report(X, y)


def test_leaderboard_replays_a_stateful_splitter():
    X, y, groups = regression_data()

    class Once(GroupKFold):
        calls = 0

        def split(self, X, y=None, groups=None):
            self.calls += 1
            return super().split(X, y, groups)

    cv = Once(3)
    result = compare_tabular_models(
        [("a", LinearRegression()), ("b", LinearRegression())], X, y,
        cv=cv, groups=groups, task="regression",
    )
    assert cv.calls == 1
    assert result.best_experiment.cv is cv
    assert result.leaderboard[0][1] == result.leaderboard[1][1]


def test_nested_rejects_overlapping_outer_rows():
    X, y, _ = regression_data()

    class Overlap:
        def split(self, X, y):
            yield np.arange(20), np.arange(19, 36)

    experiment = TabularExperiment(
        LinearRegression(), task="regression", param_grid={"model__fit_intercept": [True]},
    )
    with pytest.raises(ValueError, match="overlap"):
        experiment.nested_cv_report(X, y, outer_cv=Overlap())
