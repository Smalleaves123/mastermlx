"""Train, evaluate, inspect, and restore a small tabular model."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mastermlx import DataContract, LogisticRegression, ModelBundle, StandardScaler
from mastermlx.tabular import DataReadinessReport, TabularExperiment


def main():
    rng = np.random.default_rng(42)
    # Repeat a small synthetic population to keep this demonstration drift-free.
    X = np.tile(rng.uniform(0.0, 1.0, size=(30, 2)), (4, 1))
    y = (X[:, 0] + 0.3 * X[:, 1] > 0.65).astype(int)
    X_train, X_test = X[:90], X[90:]
    y_train, y_test = y[:90], y[90:]
    contract = DataContract(rules={
        "x0": {"kind": "numeric", "min": 0.0, "max": 1.0},
        "x1": {"kind": "numeric", "min": 0.0, "max": 1.0},
    })

    readiness = DataReadinessReport(data_contract=contract).fit(X_train).run(X_test)
    print("incoming readiness:", readiness.status, readiness.issues)
    if not readiness.ready:
        raise ValueError("Incoming data failed readiness checks")

    experiment = TabularExperiment(
        LogisticRegression(lr=0.5, n_iter=500, random_state=0),
        preprocessing=StandardScaler(), search=None, cv=3,
        data_contract=contract, random_state=0,
    ).fit(X_train, y_train)
    print("cross-validation accuracy:", experiment.cv_score(X_train, y_train))
    report = experiment.report(
        X_test, y_test, include_permutation_importance=True, permutation_repeats=5,
    )
    print("held-out accuracy:", report.performance["accuracy"])
    print("feature importance:", report["permutation_importance"]["items"])

    bundle = experiment.to_bundle(metadata={"owner": "example", "task": "classification"})
    with TemporaryDirectory() as directory:
        path = Path(directory) / "model.mlx"
        bundle.save(path)
        restored = ModelBundle.load(path)
        prediction = restored.predict(X_test)
        np.testing.assert_array_equal(prediction, experiment.predict(X_test))
        print("restored predictions:", prediction[:5])


if __name__ == "__main__":
    main()
