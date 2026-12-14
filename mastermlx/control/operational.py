"""Inertia-weighted Cartesian position tracking for fixed-base serial arms."""

import numpy as np

from .controller import Controller, _output_limits, _vector


def _linear_bias(jacobian, qd):
    """Return Jdot(q) qd for the world-frame tip position without perturbing q."""
    linear = jacobian[:3].T * qd[:, None]
    angular = jacobian[3:].T * qd[:, None]
    # Each upstream axis rotates its own linear column once and contributes
    # twice to mixed derivatives with downstream joints by Hessian symmetry.
    suffix = np.cumsum(linear[::-1], axis=0)[::-1]
    return np.cross(angular, 2 * suffix - linear).sum(axis=0)


def _xyz(value, name):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite three-vector")
    return vector


class OperationalSpaceController(Controller):
    """Compute joint torques to track a world-frame XYZ position.

    Accept an XYZ target or the translation of a 4x4 pose. Orientation is
    unconstrained. The robot must provide a positive definite mass matrix.
    """

    name = "operational_space"
    command_type = "torque"
    task_space = True

    def __init__(self, robot, kp=36., kd=12., *, damping=1e-4, gravity=(0., 0., -9.81),
                 output_limits=None):
        super().__init__(robot.n_joints)
        self.robot = robot
        self.kp = _vector(kp, 3, "kp")
        self.kd = _vector(kd, 3, "kd")
        if np.any(self.kp < 0) or np.any(self.kd < 0):
            raise ValueError("kp and kd must be non-negative")
        self.damping = float(damping)
        if not np.isfinite(self.damping) or self.damping < 0:
            raise ValueError("damping must be finite and non-negative")
        self.gravity = _xyz(gravity, "gravity")
        self.output_limits = _output_limits(output_limits, self.n_joints)

    def reset(self, state=None):
        super().reset(state)
        self.position_error_ = None
        self.task_rank_ = None

    def status(self):
        result = super().status()
        result.update(position_error_norm=self.position_error_, task_rank=self.task_rank_)
        return result

    def update(self, reference, state, dt, *, velocity=None, acceleration=None):
        """Track a position with optional XYZ velocity and acceleration feedforward."""
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        q, qd = self._state(state)
        target = np.asarray(reference, dtype=float)
        if target.shape == (4, 4):
            if not np.isfinite(target).all():
                raise ValueError("reference pose must be finite")
            target = target[:3, 3]
        error = _xyz(target, "reference") - self.robot.fk(q)[:3, 3]
        jacobian = self.robot.jacobian(q)
        j = jacobian[:3]
        desired = self.kp * error - self.kd * (j @ qd)
        if velocity is not None:
            desired += self.kd * _xyz(velocity, "velocity")
        if acceleration is not None:
            desired += _xyz(acceleration, "acceleration")
        rhs = desired - _linear_bias(jacobian, qd)

        # M = L L.T. Solve for z = L.T qdd using the SVD of J L^-T.
        # This minimizes qdd.T M qdd among equivalent undamped solutions.
        factor = np.linalg.cholesky(self.robot.mass_matrix(q))
        weighted = np.linalg.solve(factor, j.T).T
        u, s, vt = np.linalg.svd(weighted, full_matrices=False)
        active = s > np.finfo(float).eps * max(weighted.shape) * s[0]
        if self.damping:
            norm = np.hypot(s, self.damping)
            gain = (s / norm) / norm
        else:
            gain = np.divide(1., s, out=np.zeros_like(s), where=active)
        z = vt.T @ (gain * (u.T @ rhs))
        bias = self.robot.inverse_dynamics_batch(
            q[None], qd[None], np.zeros_like(q)[None], gravity=self.gravity, include_coriolis=True,
        )[0]
        raw = factor @ z + bias
        output = raw.copy()
        if self.output_limits is not None:
            lower, upper = self.output_limits
            if lower is not None:
                output = np.maximum(output, lower)
            if upper is not None:
                output = np.minimum(output, upper)
        self.position_error_ = float(np.linalg.norm(error))
        self.task_rank_ = int(active.sum())
        return self._record(output, saturated=not np.array_equal(output, raw))
