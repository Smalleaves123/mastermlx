"""Run reproducible task episodes and optionally export experiment artifacts."""

from __future__ import annotations

import argparse

import numpy as np

from mastermlx.sim import RobotSimulationBatch, Scenario


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="New artifact directory (existing files are protected)")
    args = parser.parse_args()
    scenario = Scenario.from_config({
        "robot": {
            "name": "planar2r",
            "links": [
                {"a": 1.0, "alpha": 0.0, "d": 0.0, "theta": 0.0},
                {"a": 1.0, "alpha": 0.0, "d": 0.0, "theta": 0.0},
            ],
        },
        "sim": {"dt": 0.1, "max_steps": 20, "target_position": [2.0, 0.0, 0.0],
                "target_tolerance": 0.002},
    })
    batch = RobotSimulationBatch(scenario, n_envs=8)
    actions = np.broadcast_to(np.linspace(0.0, 1.0, 8)[:, None, None], (8, 30, 2)).copy()
    result = batch.rollout(actions, seed=42)
    repeated = batch.rollout(actions, seed=42)
    assert [trace.digest() for trace in result.traces] == [trace.digest() for trace in repeated.traces]
    metrics = result.metrics()
    print("episodes:", metrics.n_episodes)
    print("success_rate:", metrics.success_rate)
    print("mean_return:", metrics.mean_return)
    print("mean_control_effort:", metrics.mean_control_effort)
    print("termination_reasons:", metrics.termination_reason_counts)
    if args.output:
        print("artifacts:", result.export(args.output))


if __name__ == "__main__":
    main()
