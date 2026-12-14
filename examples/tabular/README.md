# Tabular Readiness Tutorial

[`readiness_demo.py`](readiness_demo.py) shows the business-facing readiness
workflow:

```bash
python examples/tabular/readiness_demo.py
```

It fits a reference profile, validates incoming data against a data contract,
and prints readiness status plus concrete issue labels.

The high-level workflow returns dictionary-compatible report objects. They
support field access, `as_dict(json_safe=True)`, `to_json(path)`, and
`to_csv(path)`:

```python
from mastermlx.tabular import DataReadinessReport

readiness = DataReadinessReport(data_contract=contract)
report = readiness.fit(reference).run(candidate)
print(report.status)
report.to_json("readiness.json")
```

See [`docs/workflows.md`](../../docs/workflows.md) for the shared experiment
and report contract, and the [`0.1.15 API guide`](../API_REFERENCE.md) for
lower-level preprocessing and evaluation tools.

## End-to-end classification

[`end_to_end.py`](end_to_end.py) checks incoming data, trains a scaled
classifier, evaluates cross-validation and held-out accuracy, inspects
permutation importance, and saves and reloads a model bundle for inference.

```bash
python examples/tabular/end_to_end.py
```

The example draws 800 training rows and 200 independent test rows from the
same synthetic distribution with a fixed seed. Only the training rows are used
for cross-validation and fitting. The reported accuracy describes this simple
synthetic task. The bundle is written to a temporary directory.

For hyperparameter selection, see the [nested evaluation guide](../../docs/workflows.md#evaluating-tabular-model-selection).
