"""Train, calibrate and evaluate split conformal intervals on disjoint samples."""

import numpy as np

from mastermlx import ConformalRegressor, LinearRegression


def main():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(2000, 2))
    y = X @ [2.0, -0.5] + rng.normal(scale=0.5, size=len(X))
    model = ConformalRegressor(LinearRegression(), coverage=0.90)
    model.fit(X[:600], y[:600])
    model.calibrate(X[600:1000], y[600:1000])
    point, lower, upper = model.predict_interval(X[1000:1001])
    print(f"First prediction: {point[0]:.3f}  interval: [{lower[0]:.3f}, {upper[0]:.3f}]")
    print(model.interval_report(X[1000:], y[1000:]).as_dict(json_safe=True))


if __name__ == "__main__":
    main()
