# Tabular Readiness Tutorial

[`readiness_demo.py`](readiness_demo.py) shows the business-facing readiness
workflow in 0.1.15:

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

The example repeats a small synthetic population so the incoming data stays
within the readiness check's reference distribution. Its held-out rows therefore
repeat training inputs: the reported accuracy illustrates the API and is not
an estimate of real-world generalization. Use an independent test set and
review any readiness warnings in a real project. The bundle is stored in a
temporary directory; change the destination if you want to keep it.
