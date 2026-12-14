"""Evaluate split conformal prediction sets on independent synthetic samples."""

import numpy as np

from mastermlx import ConformalClassifier, LogisticRegression


def main():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(1500, 2))
    y = np.where(X[:, 0] + rng.normal(size=len(X)) > 0, "high", "low")
    model = ConformalClassifier(LogisticRegression(random_state=42), coverage=0.9)
    model.fit(X[:500], y[:500])
    model.calibrate(X[500:900], y[500:900])
    print("First five sets:", [labels.tolist() for labels in model.predict_set(X[900:905])])
    print(model.set_report(X[900:], y[900:]).as_dict(json_safe=True))


if __name__ == "__main__":
    main()
