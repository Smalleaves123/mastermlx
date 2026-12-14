# Regression Tutorial

[`regression_pipeline.py`](regression_pipeline.py) is an end-to-end
workflow: generate data, split it, scale features, fit ridge regression, and
evaluate held-out predictions.

## Run

```bash
python -m pip install "mastermlx"
python examples/regression/regression_pipeline.py
```

## Interface

```python
from mastermlx.linear_models import RidgeRegression
from mastermlx.preprocessing import Pipeline, StandardScaler

model = Pipeline([
    ("scale", StandardScaler()),
    ("regressor", RidgeRegression(alpha=1.0)),
])
model.fit(X_train, y_train)
predictions = model.predict(X_test)
r2 = model.score(X_test, y_test)
```

Regressor `score` is R². Use `mean_absolute_error` or
`root_mean_squared_error` from `mastermlx.utils` when the error scale is more
useful. Pipeline parameters use `step__parameter`:

```python
model.set_params(regressor__alpha=0.5)
```

See the [`regression API index`](../API_REFERENCE.md#regression) for linear,
tree, neighbor, SVM, probabilistic, and neural regressors.

## Split conformal prediction intervals

Run [conformal_intervals.py](conformal_intervals.py) from a checkout with
the current source installed using `python -m pip install -e .`.

```bash
python examples/regression/conformal_intervals.py
```

The example trains on 600 rows, calibrates on 400 separate rows, and measures
coverage and mean width on 1,000 further rows. For your own numeric features
and single continuous target, use three disjoint samples.

```python
from mastermlx import ConformalRegressor, LinearRegression

model = ConformalRegressor(LinearRegression(), coverage=0.90)
model.fit(X_train, y_train)
model.calibrate(X_cal, y_cal)
point, lower, upper = model.predict_interval(X_test)
report = model.interval_report(X_test, y_test)
print(report.empirical_coverage, report.mean_width)
```

Finish tuning on the training data before calibration. The wrapper fits a
fresh copy of the estimator. You can supply a pipeline to fit preprocessing
on the training set. Calling `fit` again or changing the target coverage
requires recalibration. The caller is responsible for keeping splits disjoint.

For n calibration rows, the radius is the absolute residual at one-based
rank `ceil((n + 1) * coverage)` in ascending order. This gives every prediction
the same interval width. When this rank exceeds n, calibration raises an
error. A 95% target requires at least 19 calibration rows.

Under exchangeability of calibration and future examples given the fitted
model, the target applies to marginal coverage of future outcomes. Coverage
on a particular test set or subgroup can be lower. Distribution drift and
time dependence can invalidate the assumption. Use `score` for point
prediction R² and `interval_report` for interval quality.
