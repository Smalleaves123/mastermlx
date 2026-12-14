# Classification Tutorial

[`compare_models.py`](compare_models.py) trains four binary classifiers on the
same reproducible dataset and draws their confusion matrices.

## Run

```bash
python -m pip install "mastermlx[viz]==0.1.15"
python examples/classification/compare_models.py
```

From the source checkout's development environment:

```bash
MPLBACKEND=Agg conda run -n CV python examples/classification/compare_models.py
```

The figure is saved as `examples/outputs/compare_models.png`.

## Interface

```python
from mastermlx.linear_models import LogisticRegression

classifier = LogisticRegression(lr=0.1, n_iter=200)
classifier.fit(X_train, y_train)
labels = classifier.predict(X_test)          # (n_samples,)
probabilities = classifier.predict_proba(X_test)  # when supported
accuracy = classifier.score(X_test, y_test)
```

`score` is accuracy for classifiers. Use a two-dimensional slice such as
`X_test[:1]` for one sample; `predict` still returns shape `(1,)`.

The demo also shows `SGDClassifier`, `RandomForestClassifier`, `SVC`, and
`mastermlx.viz.plot_cm`. See the
[`classification API index`](../API_REFERENCE.md#classification) for other
model families.

## Conformal prediction sets

Run `python -m examples.classification.conformal_sets` from the repository
root to try [the classification example](conformal_sets.py). Use separate
training, calibration and test rows. Finish feature selection and tuning
before calibration.

```python
from mastermlx import ConformalClassifier, LogisticRegression

model = ConformalClassifier(LogisticRegression(random_state=42), coverage=0.9)
model.fit(X_train, y_train)
model.calibrate(X_cal, y_cal)
sets = model.predict_set(X_test)
report = model.set_report(X_test, y_test)
print(report.empirical_coverage, report.mean_size, report.empty_rate)
```

Use a classifier with probability columns ordered according to `classes_`.
For n calibration rows, the cutoff is the k-th largest probability assigned
to a true label, where k is `ceil((n + 1) * coverage)`. If k exceeds n, use
more calibration data. Every label whose probability meets or exceeds the
cutoff is returned in class order. Keep empty sets when measuring coverage.
An empty set can trigger manual review, while multiple labels indicate
ambiguity. The separate `predict` method always picks a most probable class.

Under exchangeability of calibration and future samples given the fitted
model, the target applies to marginal coverage. Individual classes and
subgroups can have lower coverage. Evaluate those groups separately.
