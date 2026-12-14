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


def _available_scale(current, direction, lower, upper):
    """Largest factor in [0, 1] that keeps each joint inside its rate bounds."""
    room = np.where(direction > 0, upper - current, current - lower)
    fraction = np.divide(np.maximum(room, 0), np.abs(direction),
                         out=np.ones_like(direction), where=direction != 0)
    return np.min(fraction, axis=1, initial=1.0)


def _step_rate(q, bound, dt, *, upper):
    """Round the admissible rate inward when the actual Euler step overshoots."""
    rate = (bound - q) / dt
    compare = np.greater if upper else np.less
    if not np.isfinite(rate).all():
        raise ValueError("time_step and joint_limits must yield finite velocity bounds")
    for _ in range(4):
        outside = compare(q + dt * rate, bound)
        if not np.any(outside):
            return rate
        rate[outside] = np.nextafter(rate[outside], 0.0)
    rate[compare(q + dt * rate, bound)] = 0.0
    return rate


def _posture_velocity(q, joint_limits, target, gain, vt, active):
    if target is None:
        if joint_limits is None:
            raise ValueError("posture_gain requires posture_target or configured joint_limits")
        target = joint_limits.mean(axis=1)
    target = np.asarray(target, dtype=float)
    if target.shape not in {(q.shape[1],), q.shape} or not np.isfinite(target).all():
        raise ValueError("posture_target must contain one finite position per joint, shared or per row")
    if joint_limits is not None and (np.any(target < joint_limits[:, 0]) or np.any(target > joint_limits[:, 1])):
        raise ValueError("posture_target exceeds configured joint_limits")
    desired = gain * (target - q)
    # Remove only the numerical row space. A damped inverse here would
    # leak secondary motion into the primary task even at full column rank.
    coeff = np.einsum("bij,bj->bi", vt, desired) * active
    projected = desired - np.einsum("bij,bi->bj", vt, coeff)
    projected[np.sum(active, axis=1) == q.shape[1]] = 0
    return projected


def differential_ik(
    jacobian, task_velocity, damping, translational, velocity_limits, return_report,
    *, joint_values, joint_limits, posture_gain, posture_target, time_step,
):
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
    cutoff = np.finfo(float).eps * max(rows, cols) * s[:, :1]
    if damping == 0:
        gain = np.divide(1.0, s, out=np.zeros_like(s), where=s > cutoff)
    else:
        # Two divisions avoid squaring very small or large damping values.
        norm = np.hypot(s, damping)
        gain = (s / norm) / norm
    components = np.einsum("bij,bi->bj", u, velocity)
    qd = np.einsum("bij,bi->bj", vt, gain * components)
    posture_gain = float(posture_gain)
    if not np.isfinite(posture_gain) or posture_gain < 0:
        raise ValueError("posture_gain must be finite and non-negative")
    if posture_target is not None and not posture_gain:
        raise ValueError("posture_target requires a positive posture_gain")
    if time_step is not None or posture_gain:
        q = np.asarray(joint_values, dtype=float).reshape(count, cols)
    scale = np.ones(count)
    bounded = velocity_limits is not None or time_step is not None
    if bounded:
        limits = np.full(cols, np.inf)
        if velocity_limits is not None:
            limits = np.asarray(velocity_limits, dtype=float)
            if limits.ndim == 0:
                limits = np.full(cols, limits)
            if limits.shape != (cols,) or not np.isfinite(limits).all() or np.any(limits <= 0):
                raise ValueError("velocity_limits must be a positive finite scalar or one value per joint")
        lower, upper = -limits, limits
        if time_step is not None:
            dt = float(time_step)
            if not np.isfinite(dt) or dt <= 0 or joint_limits is None:
                raise ValueError("time_step must be positive and finite and requires joint_limits")
            lower = np.maximum(lower, _step_rate(q, joint_limits[:, 0], dt, upper=False))
            upper = np.minimum(upper, _step_rate(q, joint_limits[:, 1], dt, upper=True))
        scale = _available_scale(0, qd, lower, upper)
        qd *= scale[:, None]

    if posture_gain:
        secondary = _posture_velocity(q, joint_limits, posture_target, posture_gain, vt, s > cutoff)
        secondary_scale = _available_scale(qd, secondary, lower, upper) if bounded else np.ones(count)
        secondary *= secondary_scale[:, None]
        qd += secondary
    if bounded:
        # Products and sums can cross a saturated bound by one ULP.
        np.clip(qd, lower, upper, out=qd)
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
    if posture_gain:
        result.update({
            "nullspace_velocity": secondary,
            "nullspace_scale": secondary_scale,
            "nullity": cols - np.sum(s > cutoff, axis=1),
        })
    return _single(result) if single else result
