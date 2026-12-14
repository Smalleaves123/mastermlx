import numpy as np
import pytest

import mastermlx as mlx
from mastermlx.uncertainty import ConformalRegressor


def zero_model(coverage=0.8):
    return ConformalRegressor(mlx.LinearRegression(), coverage).fit([[0], [1]], [0, 0])


def test_exact_rank_and_inclusive_endpoints():
    model = zero_model().calibrate(np.ones((5, 1)), [1, -2, 5, 4, 3])
    assert model.radius_ == 5  # ceil((5 + 1) * 0.8), no interpolation
    report = model.interval_report(np.ones((4, 1)), [-5, 5, 0, 6])
    assert report.empirical_coverage == 0.75
    assert report.mean_width == 10
    assert report.target_coverage == 0.8
    assert report.n_calibration == 5


def test_decimal_rank_on_integer_boundary():
    model = zero_model(0.56).calibrate(np.ones((99, 1)), np.arange(1, 100))
    assert model.radius_ == 56


def test_too_few_rows_never_clips_rank():
    model = zero_model(0.95)
    with pytest.raises(ValueError, match="Too few"):
        model.calibrate(np.ones((18, 1)), np.zeros(18))
    model.calibrate(np.ones((19, 1)), np.zeros(19))
    assert model.radius_ == 0


@pytest.mark.parametrize("coverage", [0, 1, -0.5, np.nan, np.inf, "0.9"])
def test_invalid_coverage(coverage):
    with pytest.raises(ValueError, match="coverage"):
        zero_model(coverage)


def test_refit_and_changed_target_require_calibration():
    model = zero_model()
    X = np.ones((10, 1))
    model.calibrate(X, np.ones(10))
    model.set_params(coverage=0.5)
    with pytest.raises(RuntimeError, match="calibrate"):
        model.predict_interval(X)
    model.calibrate(X, np.zeros(10))
    assert model.radius_ == 0
    model.fit(X, np.ones(10))
    with pytest.raises(RuntimeError, match="calibrate"):
        model.predict_interval(X)
    np.testing.assert_allclose(model.predict(X), 1)


def test_invalid_shapes_and_nonfinite_values():
    model = zero_model()
    X = np.ones((5, 1))
    for y in [np.ones((5, 1)), np.ones(4), [1, 2, 3, 4, np.nan]]:
        with pytest.raises(ValueError):
            model.calibrate(X, y)
    with pytest.raises(ValueError):
        model.predict(np.ones((5, 2)))
    model.calibrate(X, np.ones(5))
    with pytest.raises(ValueError):
        model.interval_report(X, [1])


def test_pipeline_roundtrip_and_estimator_isolation(tmp_path):
    assert mlx.ConformalRegressor is ConformalRegressor
    pipeline = mlx.Pipeline([("scale", mlx.StandardScaler()), ("model", mlx.LinearRegression())])
    rng = np.random.default_rng(42)
    X = rng.normal(size=(2500, 2))
    y = 3 * X[:, 0] + rng.normal(size=len(X))
    model = ConformalRegressor(pipeline, 0.9).fit(X[:500], y[:500])
    assert pipeline.steps_ is None
    model.calibrate(X[500:1500], y[500:1500])
    path = tmp_path / "intervals.mlx"
    model.save(path)
    restored = ConformalRegressor.load(path)
    test = X[1500:]
    np.testing.assert_allclose(restored.predict_interval(test), model.predict_interval(test))
    assert restored.score(test, y[1500:]) > 0.8
    assert restored.interval_report(test, y[1500:]).empirical_coverage == pytest.approx(0.9, abs=0.05)
