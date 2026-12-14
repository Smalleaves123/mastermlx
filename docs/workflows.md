# Workflow Interfaces

Business workflows should expose dictionary-compatible reports while sharing a
small maintenance contract.

## Result Objects

Use `BaseResult` or `BaseReport` for public workflow outputs. They preserve
normal mapping access while adding:

- attribute access such as `report.status`
- `as_dict(json_safe=True)` for NumPy-safe serialization
- `to_json(path)` and compact `to_csv(path)` exports

Domain aliases such as `RobotResult` should remain available when they are
already public.

## Experiment Objects

Use `BaseExperiment` for high-level workflows that produce reports or
artifacts. The shared fields are:

- `report_` for the latest report
- `artifacts_` for exported or generated assets
- `export_report(path)` for JSON output

Use `export_reports({...}, directory)` when a script or CI job needs to export
several workflow reports with one manifest.

Existing `fit`, `run`, `predict`, and `score` semantics should remain
domain-specific. The base class is intentionally small so workflows do not
inherit unnecessary behavior.

## Current Business Workflows

- `mastermlx.tabular.DataReadinessReport`
- `mastermlx.tabular.TabularExperiment`
- `mastermlx.signal.SignalHealthExperiment`
- `mastermlx.signal.SignalExperiment`
- `mastermlx.robotics.RobotWorkcell`

## Evaluating tabular model selection

After fitting, `cv_score()` and `evaluation_report()` refit the selected
pipeline in each fold with its hyperparameters fixed. When the search used
the same rows, these results can be optimistic. Use `nested_cv_report()`
to estimate how the whole tuning procedure performs on unseen samples.

```python
import numpy as np
from mastermlx import LinearRegression, StandardScaler
from mastermlx.tabular import TabularExperiment, compare_tabular_models

rng = np.random.default_rng(42)
X = rng.normal(size=(120, 2))
groups = np.repeat(np.arange(12), 10)
y = 3 + X[:, 0] + rng.normal(scale=0.1, size=len(X))

experiment = TabularExperiment(
    LinearRegression(), preprocessing=StandardScaler(), task="regression",
    param_grid={"model__fit_intercept": [True, False]},
    cv=3, scoring="neg_root_mean_squared_error",
)
report = experiment.nested_cv_report(X, y, outer_cv=4, groups=groups)
print("Outer mean RMSE:", -report.mean_score)
print("First fold:", report.folds[0])

ranking = compare_tabular_models(
    [("affine", LinearRegression()), ("origin", LinearRegression(fit_intercept=False))],
    X, y, task="regression", cv=4, groups=groups, scoring="rmse",
)
print(ranking.leaderboard)
```

Each outer fold runs the configured inner search on its training rows, refits
the winner there, and scores it on the outer test rows. The report includes
each fold's selected parameters, inner score, outer score and sample counts.
The mean and standard deviation weight each outer fold equally. Nested
evaluation requires one metric and refitting enabled. It leaves the original
experiment untouched. Call `experiment.fit(X, y, groups=groups)` separately
to train a model for inference.

With groups, integer or default split counts select GroupKFold in the tabular
workflow. Supply group labels at each call. Explicit splitter objects override
this choice, so choose group-aware splitters at both levels for repeated
measurements, or time-aware splitters at both levels for forecasting.

The leaderboard minimizes raw `mae`, `mse` and `rmse`. It maximizes negative
losses and other scores by default. Pass `greater_is_better=False` for a
custom loss callable. The raw aliases apply only to `compare_tabular_models`.
For grid or random search, use negative loss names as shown above.
