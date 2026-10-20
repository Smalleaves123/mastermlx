"""Offline, dependency-free metrics for recorded robot simulation episodes."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping

import numpy as np

from ..base import BaseResult


class SimulationMetrics(BaseResult):
    """Mapping-compatible metrics; unavailable measurements are ``None``.

    Control effort is the time integral of squared joint accelerations, not
    mechanical energy. Clearance is sampled at recorded states, not a
    continuous collision certificate between steps.
    """

    @classmethod
    def from_trace(cls, trace, *, dt=None, joint_targets=None, world=None):
        """Evaluate one trace, optionally against joint targets and a world.

        Joint targets correspond to post-step positions and may include an
        unexecuted suffix after early termination. A supplied world is queried
        without resetting or stepping it. Without a world, recorded clearance
        fields in ``infos`` are used when available.
        """

        if not isinstance(trace, Mapping):
            raise TypeError("trace must be a SimulationTrace-compatible mapping")
        rewards = np.asarray(trace["rewards"], dtype=float)
        actions = np.asarray(trace["actions"], dtype=float)
        states = np.asarray([item["state"] for item in trace["observations"]], dtype=float)
        n_steps = rewards.size
        if (
            rewards.ndim != 1 or actions.ndim != 2
            or actions.shape[0] < n_steps or states.ndim != 2
            or states.shape[0] != n_steps + 1 or states.shape[1] % 2
            or not np.all(np.isfinite(rewards))
            or not np.all(np.isfinite(actions)) or not np.all(np.isfinite(states))
        ):
            raise ValueError("trace must contain finite, consistently shaped actions, states and rewards")
        n_joints = states.shape[1] // 2
        if actions.shape[1] not in {n_joints, n_joints + 1}:
            raise ValueError("trace action dimension must match its joint count [+ gripper]")
        infos = list(trace.get("infos", ()))
        if len(infos) != n_steps:
            raise ValueError("trace must contain one info mapping per executed step")
        if dt is None and infos and "time" in infos[0] and infos[0].get("step", 0) > 0:
            dt = infos[0]["time"] / infos[0]["step"]
        if dt is not None:
            dt = float(dt)
            if dt <= 0.0 or not np.isfinite(dt):
                raise ValueError("dt must be positive and finite")
        control_effort = None if dt is None else float(np.sum(actions[:n_steps, :n_joints] ** 2) * dt)

        joint_tracking_rmse = None
        if joint_targets is not None:
            targets = np.asarray(joint_targets, dtype=float)
            if (
                targets.ndim != 2 or targets.shape[1] != n_joints
                or targets.shape[0] < n_steps or not np.all(np.isfinite(targets))
            ):
                raise ValueError("joint_targets must have shape (time >= n_steps, n_joints) and be finite")
            if n_steps:
                joint_tracking_rmse = float(np.sqrt(np.mean((states[1:, :n_joints] - targets[:n_steps]) ** 2)))

        distances = [info["distance_to_target"] for info in infos if "distance_to_target" in info]
        if distances and not np.all(np.isfinite(distances)):
            raise ValueError("recorded target distances must be finite")
        clearances = [info["minimum_clearance"] for info in infos if "minimum_clearance" in info]
        if world is not None:
            if not callable(getattr(world, "clearance", None)):
                raise TypeError("world must expose clearance(joint_values)")
            clearances = [float(world.clearance(state[:n_joints])) for state in states]
        if clearances and np.any(np.isnan(clearances)):
            raise ValueError("clearance measurements must not contain NaN")
        collisions = sum(bool(info.get("collision", False)) for info in infos)
        joint_limit_steps = sum(
            info.get("joint_limit_violation") is not None and info["joint_limit_violation"] > 0.0
            for info in infos
        )
        reason = infos[-1].get("termination_reason") if infos else None
        terminated = np.asarray(trace["terminated"], dtype=bool)
        truncated = np.asarray(trace["truncated"], dtype=bool)
        if terminated.shape != rewards.shape or truncated.shape != rewards.shape:
            raise ValueError("trace termination flags must match rewards")
        return cls({
            "n_steps": int(n_steps),
            "return": float(np.sum(rewards)),
            "success": reason in {"target_reached", "success"},
            "terminated": bool(terminated[-1]) if n_steps else False,
            "truncated": bool(truncated[-1]) if n_steps else False,
            "termination_reason": reason,
            "collision": bool(collisions),
            "collision_steps": int(collisions),
            "collision_step_rate": float(collisions / n_steps) if n_steps else 0.0,
            "joint_limit_violation_steps": int(joint_limit_steps),
            "control_effort": control_effort,
            "joint_tracking_rmse": joint_tracking_rmse,
            "target_distance_rmse": float(np.sqrt(np.mean(np.square(distances)))) if distances else None,
            "final_target_distance": float(distances[-1]) if distances else None,
            "minimum_clearance": float(min(clearances)) if clearances else None,
        })

    @classmethod
    def from_traces(cls, traces, *, dt=None, worlds=None):
        """Aggregate episodes; collision rate is the fraction with any collision."""

        traces = list(traces)
        worlds = [None] * len(traces) if worlds is None else list(worlds)
        if len(worlds) != len(traces):
            raise ValueError("worlds must contain one world per trace")
        if dt is not None and (float(dt) <= 0.0 or not np.isfinite(float(dt))):
            raise ValueError("dt must be positive and finite")
        episodes = [cls.from_trace(trace, dt=dt, world=world) for trace, world in zip(traces, worlds)]
        n_episodes = len(episodes)

        def mean(key, *, default=0.0):
            values = [episode[key] for episode in episodes if episode[key] is not None]
            return float(np.mean(values)) if values else default

        clearances = [episode["minimum_clearance"] for episode in episodes if episode["minimum_clearance"] is not None]
        total_steps = sum(episode["n_steps"] for episode in episodes)
        collision_steps = sum(episode["collision_steps"] for episode in episodes)
        joint_limit_steps = sum(episode["joint_limit_violation_steps"] for episode in episodes)
        return cls({
            "n_episodes": n_episodes,
            "total_steps": total_steps,
            "mean_return": mean("return"),
            "std_return": float(np.std([episode["return"] for episode in episodes])) if episodes else 0.0,
            "mean_length": mean("n_steps"),
            "success_rate": mean("success"),
            "collision_rate": mean("collision"),
            "collision_steps": collision_steps,
            "collision_step_rate": float(collision_steps / total_steps) if total_steps else 0.0,
            "joint_limit_violation_rate": float(joint_limit_steps / total_steps) if total_steps else 0.0,
            "truncation_rate": mean("truncated"),
            "mean_control_effort": mean("control_effort", default=None),
            "mean_target_distance_rmse": mean("target_distance_rmse", default=None),
            "minimum_clearance": float(min(clearances)) if clearances else None,
            "termination_reason_counts": dict(Counter(
                episode["termination_reason"] or "action_sequence_exhausted" for episode in episodes
            )),
            "episodes": episodes,
        })


__all__ = ["SimulationMetrics"]
