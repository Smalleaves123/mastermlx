"""Stable result containers for the public robotics API."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..base import BaseResult


@dataclass
class RobotState:
    """Validated, transport-neutral robot state snapshot."""

    q: np.ndarray
    qd: np.ndarray
    qdd: np.ndarray | None = None
    torque: np.ndarray | None = None
    pose: np.ndarray | None = None
    timestamp: float | None = None
    covariance: np.ndarray | None = None

    def __post_init__(self):
        self.q = self._vector(self.q, "q")
        self.qd = self._vector(self.qd, "qd", size=self.q.size)
        for name in ("qdd", "torque"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, self._vector(value, name, size=self.q.size))
        if self.pose is not None:
            self.pose = np.asarray(self.pose, dtype=float)
            if self.pose.shape != (4, 4) or not np.all(np.isfinite(self.pose)):
                raise ValueError("pose must be a finite (4, 4) matrix")
            self.pose = self.pose.copy()
        if self.timestamp is not None:
            self.timestamp = float(self.timestamp)
            if not np.isfinite(self.timestamp):
                raise ValueError("timestamp must be finite")
        if self.covariance is not None:
            self.covariance = np.asarray(self.covariance, dtype=float)
            expected = (2 * self.q.size, 2 * self.q.size)
            if self.covariance.shape != expected or not np.all(np.isfinite(self.covariance)):
                raise ValueError(f"covariance must be finite and have shape {expected}")
            self.covariance = self.covariance.copy()

    @staticmethod
    def _vector(value, name, size=None):
        array = np.asarray(value, dtype=float).reshape(-1)
        if (size is not None and array.shape != (size,)) or array.size < 1 or not np.all(np.isfinite(array)):
            expected = "a finite vector" if size is None else f"a finite vector with shape ({size},)"
            raise ValueError(f"{name} must be {expected}")
        return array.copy()

    @property
    def n_joints(self):
        return int(self.q.size)

    @property
    def vector(self):
        return np.concatenate([self.q, self.qd])

    def copy(self, **updates):
        values = {
            "q": self.q.copy(), "qd": self.qd.copy(),
            "qdd": None if self.qdd is None else self.qdd.copy(),
            "torque": None if self.torque is None else self.torque.copy(),
            "pose": None if self.pose is None else self.pose.copy(),
            "timestamp": self.timestamp,
            "covariance": None if self.covariance is None else self.covariance.copy(),
        }
        values.update(updates)
        return RobotState(**values)


class RobotResult(BaseResult):
    """Robotics result alias kept for public API compatibility.

    Mapping access remains available for compatibility with earlier releases,
    while attribute access makes nested robotics workflows easier to read::

        result["joint_path"]
        result.joint_path
    """


class JointTrajectory(RobotResult):
    """Validated joint trajectory returned by workcell retiming.

    The object is still a ``dict`` subclass, so existing indexing and JSON
    export code continues to work.  Required arrays are exposed as named
    attributes and basic dimensions are checked at construction time.
    """

    def __init__(
        self,
        *,
        time,
        position,
        velocity,
        acceleration,
        jerk,
        durations,
        path,
        velocity_limits=None,
        acceleration_limits=None,
        jerk_limits=None,
    ):
        values = {
            "time": np.asarray(time, dtype=float),
            "position": np.asarray(position, dtype=float),
            "velocity": np.asarray(velocity, dtype=float),
            "acceleration": np.asarray(acceleration, dtype=float),
            "jerk": np.asarray(jerk, dtype=float),
            "durations": np.asarray(durations, dtype=float).reshape(-1),
            "path": np.asarray(path, dtype=float),
            "velocity_limits": None if velocity_limits is None else np.asarray(velocity_limits, dtype=float),
            "acceleration_limits": None
            if acceleration_limits is None
            else np.asarray(acceleration_limits, dtype=float),
            "jerk_limits": None if jerk_limits is None else np.asarray(jerk_limits, dtype=float),
        }
        self._validate(values)
        super().__init__(values)

    @staticmethod
    def _validate(values):
        position = values["position"]
        if position.ndim != 2 or position.shape[0] < 2:
            raise ValueError("position must have shape (n_samples, n_joints) with at least two samples")
        n_samples, n_joints = position.shape
        if values["time"].shape != (n_samples,):
            raise ValueError("time must have one value per position sample")
        for name in ("velocity", "acceleration", "jerk"):
            if values[name].shape != position.shape:
                raise ValueError(f"{name} must have the same shape as position")
        if values["path"].ndim != 2 or values["path"].shape[1] != n_joints:
            raise ValueError("path must have shape (n_waypoints, n_joints)")
        if values["durations"].size != values["path"].shape[0] - 1:
            raise ValueError("durations must have one value per path segment")
        for name in ("velocity_limits", "acceleration_limits", "jerk_limits"):
            limits = values[name]
            if limits is not None and limits.shape != (n_joints,):
                raise ValueError(f"{name} must have one value per joint")
        if np.any(np.diff(values["time"]) <= 0.0):
            raise ValueError("time must be strictly increasing")
        if np.any(values["durations"] <= 0.0):
            raise ValueError("durations must be positive")
        finite_arrays = [values[name] for name in ("time", "position", "velocity", "acceleration", "jerk", "durations", "path")]
        finite_arrays.extend(values[name] for name in ("velocity_limits", "acceleration_limits", "jerk_limits") if values[name] is not None)
        if not all(np.all(np.isfinite(array)) for array in finite_arrays):
            raise ValueError("trajectory arrays must contain only finite values")

    @property
    def n_samples(self) -> int:
        return int(self["position"].shape[0])

    @property
    def n_joints(self) -> int:
        return int(self["position"].shape[1])

    @property
    def duration(self) -> float:
        return float(self["time"][-1] - self["time"][0])


__all__ = ["JointTrajectory", "RobotResult", "RobotState"]
