"""Jacobian diagnostics and resolved-rate motion for DH and URDF models."""

import numpy as np

from .results import RobotResult


def _task_jacobian(jacobian, translational):
    return jacobian[..., :3, :] if translational else jacobian


def _metrics(jacobian, values, translational, threshold):
    """Reduce a batch of singular spectra, preserving the scalar result contract."""
    count, rows, cols = jacobian.shape
    largest = values[:, 0] if values.shape[1] else np.zeros(count)
    smallest = values[:, -1] if values.shape[1] else np.zeros(count)
    cutoff = threshold * np.maximum(1.0, largest)
    rank = np.count_nonzero(values > cutoff[:, None], axis=1)
    full_rank = min(rows, cols)
    return RobotResult({
        "singular_values": values,
        "rank": rank,
        "full_rank": full_rank,
        "singular": rank < full_rank,
        "condition_number": np.divide(
            largest, smallest, out=np.full(count, np.inf), where=smallest > cutoff
        ),
        "manipulability": np.prod(values, axis=1) if full_rank else np.zeros(count),
        "translational": bool(translational),
    })


def _single(result):
    def first(value):
        if not isinstance(value, np.ndarray):
            return value
        return value[0].item() if value.ndim == 1 else value[0]

    return RobotResult({key: first(value) for key, value in result.items()})


def kinematic_metrics(jacobian, translational, threshold):
    threshold = float(threshold)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be a positive finite value")
    single = jacobian.ndim == 2
    j = _task_jacobian(jacobian[None] if single else jacobian, translational)
    result = _metrics(j, np.linalg.svd(j, compute_uv=False), translational, threshold)
    return _single(result) if single else result


def differential_ik(jacobian, task_velocity, damping, translational, velocity_limits, return_report):
    """Solve a stack of damped least-squares systems without forming J Jᵀ."""
    single = jacobian.ndim == 2
    j = _task_jacobian(jacobian[None] if single else jacobian, translational)
    count, rows, cols = j.shape
    velocity = np.asarray(task_velocity, dtype=float)
    if single:
        velocity = velocity.reshape(1, -1)
    if velocity.shape != (count, rows) or not np.isfinite(velocity).all():
        expected = (rows,) if single else (count, rows)
        raise ValueError(f"task_velocity must have finite values with shape {expected}")
    damping = float(damping)
    if not np.isfinite(damping) or damping < 0:
        raise ValueError("damping must be finite and non-negative")

    u, s, vt = np.linalg.svd(j, full_matrices=False)
    if damping == 0:
        cutoff = np.finfo(float).eps * max(rows, cols) * s[:, :1]
        gain = np.divide(1.0, s, out=np.zeros_like(s), where=s > cutoff)
    else:
        # Two divisions avoid squaring very small or large damping values.
        norm = np.hypot(s, damping)
        gain = (s / norm) / norm
    components = np.einsum("bij,bi->bj", u, velocity)
    qd = np.einsum("bij,bi->bj", vt, gain * components)
    scale = np.ones(count)
    if velocity_limits is not None:
        limits = np.asarray(velocity_limits, dtype=float)
        if limits.ndim == 0:
            limits = np.full(cols, limits)
        if limits.shape != (cols,) or not np.isfinite(limits).all() or np.any(limits <= 0):
            raise ValueError("velocity_limits must be a positive finite scalar or one value per joint")
        # Uniform scaling preserves the direction of the achieved twist.
        scale = 1.0 / np.maximum(1.0, np.max(np.abs(qd) / limits, axis=1, initial=0.0))
        qd *= scale[:, None]
    if not return_report:
        return qd[0] if single else qd

    achieved = np.einsum("bij,bj->bi", j, qd)
    result = _metrics(j, s, translational, 1e-8)
    result.update({
        "joint_velocity": qd,
        "achieved_velocity": achieved,
        "residual_norm": np.linalg.norm(velocity - achieved, axis=1),
        "velocity_scale": scale,
        "limited": scale < 1.0,
    })
    return _single(result) if single else result
