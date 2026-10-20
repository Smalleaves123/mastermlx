"""Hardware-neutral safety checks for joint controllers.

The safety layer deliberately has no transport or simulator dependency.  It
validates the state and command produced by any object implementing the
controller contract, making it suitable for simulation, replay, and hardware
adapters alike.
"""

from __future__ import annotations

import numpy as np

from ..base import BaseReport


def _limits(value, size, name):
    if value is None:
        return None
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        array = np.full(size, float(array), dtype=float)
    else:
        array = array.reshape(-1)
    if array.shape != (size,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite scalar or shape ({size},)")
    if np.any(array < 0.0):
        raise ValueError(f"{name} must be non-negative")
    return array


def _box(value, size, name):
    if value is None:
        return None
    if len(value) != 2:
        raise ValueError(f"{name} must be a (lower, upper) pair")
    lower = None if value[0] is None else np.asarray(value[0], dtype=float)
    upper = None if value[1] is None else np.asarray(value[1], dtype=float)
    lower = None if lower is None else (np.full(size, float(lower)) if lower.ndim == 0 else lower.reshape(-1))
    upper = None if upper is None else (np.full(size, float(upper)) if upper.ndim == 0 else upper.reshape(-1))
    if lower is not None and (lower.shape != (size,) or not np.all(np.isfinite(lower))):
        raise ValueError(f"{name} lower must be finite and shape ({size},)")
    if upper is not None and (upper.shape != (size,) or not np.all(np.isfinite(upper))):
        raise ValueError(f"{name} upper must be finite and shape ({size},)")
    if lower is not None and upper is not None and np.any(lower > upper):
        raise ValueError(f"{name} lower values must not exceed upper values")
    return lower, upper


class SafetyReport(BaseReport):
    """Serializable result returned by :class:`SafetyMonitor.check`."""


class SafetyMonitor:
    """Validate joint state and commands before they reach an actuator.

    ``joint_limits`` is an ``(n_joints, 2)`` position box.  Velocity and
    command limits are symmetric magnitudes and may be scalars or vectors.
    The monitor never mutates inputs; ``safe_command`` can explicitly clip a
    command for a controlled degradation path.
    """

    def __init__(self, n_joints, *, joint_limits=None, velocity_limits=None, command_limits=None):
        self.n_joints = int(n_joints)
        if self.n_joints < 1:
            raise ValueError("n_joints must be positive")
        self.joint_limits = None
        if joint_limits is not None:
            limits = np.asarray(joint_limits, dtype=float)
            if limits.shape != (self.n_joints, 2) or not np.all(np.isfinite(limits)):
                raise ValueError(f"joint_limits must have shape ({self.n_joints}, 2)")
            if np.any(limits[:, 0] > limits[:, 1]):
                raise ValueError("joint_limits lower values must not exceed upper values")
            self.joint_limits = limits.copy()
        self.velocity_limits = _limits(velocity_limits, self.n_joints, "velocity_limits")
        self.command_limits = _box(command_limits, self.n_joints, "command_limits")

    def _state(self, state):
        if hasattr(state, "q") and hasattr(state, "qd"):
            state = np.concatenate([np.asarray(state.q), np.asarray(state.qd)])
        value = np.asarray(state, dtype=float).reshape(-1)
        if value.shape != (2 * self.n_joints,):
            raise ValueError(f"state must have shape ({2 * self.n_joints},)")
        return value[: self.n_joints], value[self.n_joints :]

    def _command(self, command):
        value = np.asarray(command, dtype=float).reshape(-1)
        if value.shape != (self.n_joints,):
            raise ValueError(f"command must have shape ({self.n_joints},)")
        return value

    def check(self, state, command):
        """Return a report without changing state or command values."""

        q, qd = self._state(state)
        u = self._command(command)
        reasons = []
        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(qd)) or not np.all(np.isfinite(u)):
            reasons.append("non_finite")
        position_violation = 0.0
        velocity_violation = 0.0
        command_violation = 0.0
        if self.joint_limits is not None and np.all(np.isfinite(q)):
            position_violation = float(np.max(np.maximum(self.joint_limits[:, 0] - q, q - self.joint_limits[:, 1])))
            if position_violation > 0.0:
                reasons.append("joint_position")
        if self.velocity_limits is not None and np.all(np.isfinite(qd)):
            velocity_violation = float(np.max(np.abs(qd) - self.velocity_limits))
            if velocity_violation > 0.0:
                reasons.append("joint_velocity")
        if self.command_limits is not None and np.all(np.isfinite(u)):
            lower, upper = self.command_limits
            deltas = []
            if lower is not None:
                deltas.append(lower - u)
            if upper is not None:
                deltas.append(u - upper)
            if deltas:
                command_violation = float(np.max(np.maximum.reduce(deltas)))
                if command_violation > 0.0:
                    reasons.append("command")
        return SafetyReport({
            "safe": not reasons,
            "reasons": tuple(reasons),
            "position_violation": max(0.0, position_violation),
            "velocity_violation": max(0.0, velocity_violation),
            "command_violation": max(0.0, command_violation),
            "n_joints": self.n_joints,
        })

    def safe_command(self, state, command, *, mode="clip"):
        """Validate and optionally clip a command.

        ``mode='reject'`` raises ``ValueError`` on any violation.  ``mode``
        ``'clip'`` only clips configured command limits; invalid state and
        non-finite commands always raise because clipping cannot make them safe.
        """

        report = self.check(state, command)
        if mode not in {"clip", "reject"}:
            raise ValueError("mode must be 'clip' or 'reject'")
        value = self._command(command).copy()
        if "non_finite" in report.reasons:
            raise ValueError("state and command must contain only finite values")
        if mode == "reject" and not report.safe:
            raise ValueError("unsafe command: " + ", ".join(report.reasons))
        if mode == "clip" and self.command_limits is not None:
            lower, upper = self.command_limits
            if lower is not None:
                value = np.maximum(value, lower)
            if upper is not None:
                value = np.minimum(value, upper)
        return value


__all__ = ["SafetyMonitor", "SafetyReport"]
