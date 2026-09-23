"""Benchmark deterministic Kalman, EKF, and particle-filter workloads."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from mastermlx import get_backend
from mastermlx.estimation import ExtendedKalmanFilter, KalmanFilter, ParticleFilter


BENCHMARK_SCHEMA = "mastermlx.estimation-benchmark.v1"
DEFAULT_SEED = 7
DEFAULT_RUNS = 5
DEFAULT_STEPS = 64
DEFAULT_PARTICLES = 2048
DEFAULT_KALMAN_STATES = 8
DEFAULT_KALMAN_MEASUREMENTS = 4
DEFAULT_PARTICLE_STATES = 4


def _measure(function, runs):
    function()
    timings = []
    value = None
    for _ in range(runs):
        start = time.perf_counter()
        value = function()
        timings.append(time.perf_counter() - start)
    return float(np.median(timings)), value


def _linear_workload(rng, steps):
    state_dim = DEFAULT_KALMAN_STATES
    measurement_dim = DEFAULT_KALMAN_MEASUREMENTS
    transition = np.eye(state_dim) + 0.01 * np.diag(np.ones(state_dim - 1), 1)
    observation = np.zeros((measurement_dim, state_dim))
    observation[:, :measurement_dim] = np.eye(measurement_dim)
    observations = rng.normal(0.0, 0.2, size=(steps, measurement_dim))
    return {
        "x0": np.zeros(state_dim),
        "P0": np.eye(state_dim),
        "F": transition,
        "H": observation,
        "Q": 1e-3 * np.eye(state_dim),
        "R": 5e-2 * np.eye(measurement_dim),
        "observations": observations,
    }


def _run_kalman(workload):
    estimator = KalmanFilter(
        workload["x0"],
        workload["P0"],
        workload["F"],
        workload["H"],
        workload["Q"],
        workload["R"],
    )
    for observation in workload["observations"]:
        estimator.step(observation)
    return estimator.state, estimator.P_.copy()


def _ekf_workload(rng, steps):
    observations = rng.normal(0.0, 0.2, size=(steps, 2))

    def transition(state, _control):
        return np.array(
            [
                state[0] + 0.05 * state[1],
                state[1] + 0.05 * np.sin(state[0]),
                state[2] + 0.05 * state[3],
                state[3] - 0.05 * np.sin(state[2]),
            ]
        )

    def observation(state, _control):
        return state[[0, 2]]

    def transition_jacobian(state, _control):
        return np.array(
            [
                [1.0, 0.05, 0.0, 0.0],
                [0.05 * np.cos(state[0]), 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.05],
                [0.0, 0.0, -0.05 * np.cos(state[2]), 1.0],
            ]
        )

    observation_jacobian = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    return {
        "x0": np.zeros(4),
        "P0": np.eye(4),
        "f": transition,
        "h": observation,
        "F_jac": transition_jacobian,
        "H_jac": lambda _state, _control: observation_jacobian,
        "Q": 1e-3 * np.eye(4),
        "R": 5e-2 * np.eye(2),
        "observations": observations,
    }


def _run_ekf(workload):
    estimator = ExtendedKalmanFilter(
        workload["x0"],
        workload["P0"],
        workload["f"],
        workload["h"],
        workload["F_jac"],
        workload["H_jac"],
        workload["Q"],
        workload["R"],
    )
    for observation in workload["observations"]:
        estimator.step(observation)
    return estimator.state, estimator.P_.copy()


def _particle_workload(rng, steps):
    measurements = rng.normal(0.0, 0.2, size=(steps, DEFAULT_PARTICLE_STATES))
    particles = rng.normal(0.0, 0.3, size=(DEFAULT_PARTICLES, DEFAULT_PARTICLE_STATES))

    def transition_batch(states, control):
        return states + control + 0.01 * np.tanh(states)

    def likelihood_batch(states, measurement):
        error = states - measurement
        return np.exp(-0.5 * np.sum(error * error, axis=1) / 0.25)

    return {
        "particles": particles,
        "measurements": measurements,
        "transition_batch": transition_batch,
        "likelihood_batch": likelihood_batch,
        "control": np.array([0.005, -0.003, 0.002, -0.001]),
    }


def _run_particle_filter(workload, seed):
    estimator = ParticleFilter(
        workload["particles"].copy(),
        transition_batch=workload["transition_batch"],
        likelihood_batch=workload["likelihood_batch"],
        rng=np.random.default_rng(seed),
    )
    for measurement in workload["measurements"]:
        estimator.step(
            measurement,
            control=workload["control"],
            noise=lambda random: random.normal(
                0.0, 0.01, size=(DEFAULT_PARTICLES, DEFAULT_PARTICLE_STATES)
            ),
            resample_threshold=DEFAULT_PARTICLES * 0.5,
        )
    return estimator.estimate, estimator.ess


def run_estimation_benchmark(*, seed=DEFAULT_SEED, runs=DEFAULT_RUNS):
    """Run fixed state-estimation workloads and return a JSON-ready record."""

    seed = int(seed)
    runs = int(runs)
    if runs < 1:
        raise ValueError("runs must be at least 1")

    rng = np.random.default_rng(seed)
    steps = DEFAULT_STEPS
    kalman = _linear_workload(rng, steps)
    ekf = _ekf_workload(rng, steps)
    particle = _particle_workload(rng, steps)

    kalman_seconds, kalman_value = _measure(lambda: _run_kalman(kalman), runs)
    ekf_seconds, ekf_value = _measure(lambda: _run_ekf(ekf), runs)
    particle_seconds, particle_value = _measure(
        lambda: _run_particle_filter(particle, seed + 1), runs
    )
    return {
        "schema": BENCHMARK_SCHEMA,
        "seed": seed,
        "runs": runs,
        "backend": get_backend(),
        "workload": {
            "steps": steps,
            "kalman_states": DEFAULT_KALMAN_STATES,
            "kalman_measurements": DEFAULT_KALMAN_MEASUREMENTS,
            "ekf_states": 4,
            "ekf_measurements": 2,
            "particle_count": DEFAULT_PARTICLES,
            "particle_states": DEFAULT_PARTICLE_STATES,
        },
        "results": {
            "kalman_seconds": kalman_seconds,
            "kalman_seconds_per_step": kalman_seconds / steps,
            "kalman_state_norm": float(np.linalg.norm(kalman_value[0])),
            "ekf_seconds": ekf_seconds,
            "ekf_seconds_per_step": ekf_seconds / steps,
            "ekf_state_norm": float(np.linalg.norm(ekf_value[0])),
            "particle_seconds": particle_seconds,
            "particle_seconds_per_step": particle_seconds / steps,
            "particle_estimate_norm": float(np.linalg.norm(particle_value[0])),
            "particle_ess": float(particle_value[1]),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    record = run_estimation_benchmark(seed=args.seed, runs=args.runs)
    print(json.dumps(record, indent=2))
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
