"""Compare paired intervals on the same held-out synthetic observations."""

import numpy as np

from mastermlx import CVPlusRegressor, JackknifePlusRegressor, LinearRegression


def main():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(1080, 2))
    y = X @ [2.0, -0.5] + rng.normal(scale=0.5, size=len(X))
    for model in (
        CVPlusRegressor(LinearRegression(), coverage=0.9, cv=5, random_state=42),
        JackknifePlusRegressor(LinearRegression(), coverage=0.9),
    ):
        model.fit(X[:80], y[:80])
        report = model.interval_report(X[80:], y[80:])
        print(type(model).__name__, report.as_dict(json_safe=True))


if __name__ == "__main__":
    main()
