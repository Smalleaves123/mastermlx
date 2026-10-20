"""Run a minimal installed-package smoke test for the robotics stack."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from mastermlx.robotics import (
    RobotModel,
    SphereObstacle,
    chain_collision_summary_batch,
    robotics_health_report,
)


def run(*, require_cpp: bool = False) -> dict:
    health = robotics_health_report(require_cpp=require_cpp)
    if health["status"] != "ready":
        raise RuntimeError("; ".join(health["warnings"]) or "robotics runtime is not ready")

    robot = RobotModel.from_dh(
        [
            {"a": 0.4, "alpha": 0.0, "d": 0.0, "theta": 0.0},
            {"a": 0.3, "alpha": 0.0, "d": 0.0, "theta": 0.0},
        ],
        name="smoke_robot",
    )
    q = np.asarray([[0.0, 0.0], [0.2, -0.1]], dtype=float)
    transforms = robot.fk_batch(q)
    points = robot.frame_positions_batch(q)
    if transforms.shape != (2, 4, 4) or points.shape != (2, 3, 3):
        raise RuntimeError("unexpected robot batch output shape")
    if not np.all(np.isfinite(transforms)) or not np.all(np.isfinite(points)):
        raise RuntimeError("robot batch output contains non-finite values")
    summary = chain_collision_summary_batch(
        points,
        [SphereObstacle((2.0, 2.0, 2.0), 0.1)],
    )
    if summary["collision"].shape != (2,):
        raise RuntimeError("unexpected collision summary shape")
    return {
        "status": "ok",
        "backend": health["backend"],
        "contract_version": health["contract"]["version"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cpp", action="store_true")
    args = parser.parse_args()
    try:
        print(json.dumps(run(require_cpp=args.require_cpp), sort_keys=True))
    except Exception as exc:  # pragma: no cover - command-line failure path
        print(f"robotics smoke test failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
