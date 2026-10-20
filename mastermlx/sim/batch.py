"""Batch episode utilities for deterministic robot simulation experiments."""

from __future__ import annotations

import operator
from pathlib import Path

import numpy as np

from ..base import BaseResult
from .metrics import SimulationMetrics
from .scenario import Scenario


class BatchSimulationResult(BaseResult):
    """Mapping-compatible collection of traces and aggregate episode metrics."""

    @property
    def n_episodes(self):
        return int(len(self["traces"]))

    @property
    def mean_return(self):
        return float(np.mean(self["returns"])) if self["returns"].size else 0.0

    @property
    def success_rate(self):
        return float(np.mean(self["success"])) if self["success"].size else 0.0

    def metrics(self, *, dt=None, worlds=None):
        """Evaluate aggregate metrics; optional worlds enable clearance queries."""

        return SimulationMetrics.from_traces(self["traces"], dt=dt, worlds=worlds)

    def summary(self):
        """Return episode summaries without embedding the full traces."""

        return BaseResult({
            "schema_version": "1",
            "seed": self["seed"],
            "episode_seeds": self.get("episode_seeds"),
            "metrics": self.metrics(),
            "returns": self["returns"],
            "lengths": self["lengths"],
            "success": self["success"],
            "termination_reasons": self["termination_reasons"],
            "trace_digests": [trace.digest() for trace in self["traces"]],
        })

    def save_summary_json(self, path):
        """Save a compact, JSON-safe experiment summary."""

        output = Path(path)
        self.summary().to_json(output)
        return output

    def save_npz(self, path):
        """Save packed numeric trajectories without object arrays or pickle.

        ``step_offsets`` index executed actions, rewards and done flags;
        ``observation_offsets`` index states, including each initial state.
        Episodes may stop at different lengths. Unexecuted actions are omitted.
        """

        traces = self["traces"]
        step_offsets = np.concatenate(([0], np.cumsum(self["lengths"])))
        observation_offsets = np.concatenate(([0], np.cumsum(self["lengths"] + 1)))
        output = Path(path)
        # A file handle prevents NumPy from silently appending an extension.
        with output.open("wb") as handle:
            np.savez_compressed(
                handle,
                schema_version=np.asarray("1"),
                step_offsets=step_offsets,
                observation_offsets=observation_offsets,
                states=np.concatenate([trace.state_history for trace in traces]),
                actions=np.concatenate([trace["actions"][:trace.n_steps] for trace in traces]),
                rewards=np.concatenate([trace["rewards"] for trace in traces]),
                terminated=np.concatenate([trace["terminated"] for trace in traces]),
                truncated=np.concatenate([trace["truncated"] for trace in traces]),
                returns=self["returns"],
                lengths=self["lengths"],
                success=self["success"],
            )
        return output

    def export(self, directory, *, overwrite=False):
        """Export summary, packed arrays and per-episode replayable JSON traces.

        Existing artifact files are rejected unless ``overwrite=True``.
        """

        output = Path(directory)
        paths = [output / "summary.json", output / "trajectories.npz"]
        trace_paths = [output / f"episode_{index:05d}.json" for index in range(self.n_episodes)]
        for path in paths + trace_paths:
            if path.exists() and not overwrite:
                raise FileExistsError(f"simulation artifact already exists: {path}")
        output.mkdir(parents=True, exist_ok=True)
        self.save_summary_json(paths[0])
        self.save_npz(paths[1])
        for trace, path in zip(self["traces"], trace_paths):
            trace.save_json(path)
        return BaseResult({"summary": paths[0], "trajectories": paths[1], "traces": trace_paths})


class RobotSimulationBatch:
    """Run independent scenario environments with one batch action tensor.

    This class intentionally keeps each environment isolated. It provides a
    stable experiment API first; the internal stepping can later be replaced
    by a vectorized or C++ implementation without changing callers.
    """

    def __init__(self, scenario, n_envs, **environment_overrides):
        if not isinstance(scenario, Scenario):
            scenario = Scenario.from_config(scenario)
        self.scenario = scenario
        try:
            self.n_envs = operator.index(n_envs)
        except TypeError as exc:
            raise ValueError("n_envs must be a positive integer") from exc
        if isinstance(n_envs, (bool, np.bool_)):
            raise ValueError("n_envs must be a positive integer")
        if self.n_envs < 1:
            raise ValueError("n_envs must be positive")
        self.environment_overrides = dict(environment_overrides)
        self.environments = [
            self.scenario.make_environment(**self.environment_overrides)
            for _ in range(self.n_envs)
        ]
        self._initial_states = [environment.sim.state.copy() for environment in self.environments]

    def _seeds(self, seed):
        if seed is None:
            return [None] * self.n_envs
        try:
            value = operator.index(seed)
        except TypeError as exc:
            raise ValueError("seed must be a non-negative integer or None") from exc
        if value < 0 or isinstance(seed, (bool, np.bool_)):
            raise ValueError("seed must be a non-negative integer or None")
        return [value + index for index in range(self.n_envs)]

    def reset(self, *, seed=None):
        """Reset all environments and return observations and reset metadata."""

        seeds = self._seeds(seed)
        outputs = [
            environment.reset(state=state.copy(), seed=value)
            for environment, state, value in zip(self.environments, self._initial_states, seeds)
        ]
        return [item[0] for item in outputs], [item[1] for item in outputs]

    def rollout(self, actions, *, seed=None):
        """Run one action sequence per environment and aggregate the traces."""

        values = np.asarray(actions, dtype=float)
        if (
            values.ndim != 3
            or values.shape[0] != self.n_envs
            or values.shape[2] not in {self.environments[0].robot.n_joints, self.environments[0].robot.n_joints + 1}
        ):
            raise ValueError("actions must have shape (n_envs, time, n_joints [+ gripper])")
        if values.shape[1] < 1 or not np.all(np.isfinite(values)):
            raise ValueError("actions must contain at least one finite time step")
        seeds = self._seeds(seed)
        _, reset_infos = self.reset(seed=seed)
        traces = [
            environment.rollout(sequence, reset=False)
            for environment, sequence in zip(self.environments, values)
        ]
        for trace, reset_info in zip(traces, reset_infos):
            trace["reset_info"] = reset_info
        returns = np.asarray([trace.total_reward for trace in traces], dtype=float)
        lengths = np.asarray([trace.n_steps for trace in traces], dtype=np.int64)
        termination_reasons = tuple(trace.termination_reason for trace in traces)
        success = np.asarray(
            [reason in {"target_reached", "success"} for reason in termination_reasons],
            dtype=bool,
        )
        return BatchSimulationResult({
            "traces": traces,
            "returns": returns,
            "lengths": lengths,
            "success": success,
            "termination_reasons": termination_reasons,
            "seed": seed,
            "episode_seeds": tuple(seeds),
        })


__all__ = ["BatchSimulationResult", "RobotSimulationBatch"]
