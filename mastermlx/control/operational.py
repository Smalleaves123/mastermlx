"""Inertia-weighted Cartesian position and pose tracking for fixed-base serial arms."""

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


def _angular_bias(jacobian, qd):
    """World-frame angular Jdot qd from the rotation of each downstream axis."""
    angular = jacobian[3:].T * qd[:, None]
    return np.cross(np.cumsum(angular, axis=0), angular).sum(axis=0)


def _check_pose(target):
    if target.shape != (4, 4) or not np.isfinite(target).all():
        raise ValueError("reference must be a finite 4x4 pose")
    rotation = target[:3, :3]
    if (not np.allclose(target[3], [0, 0, 0, 1], rtol=0., atol=1e-8)
            or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0., atol=1e-6)
            or np.linalg.det(rotation) <= 0):
        raise ValueError("reference must be a rigid pose with a proper rotation")


def _rotation_error(target, current):
    """Shortest world-frame rotation vector, including at a half turn."""
    from ..robotics.transforms import matrix_to_quaternion

    quat = matrix_to_quaternion(target @ current.T)
    if quat[0] < 0:
        quat = -quat
    size = np.linalg.norm(quat[1:])
    if size < 1e-12:
        return 2 * quat[1:]
    return quat[1:] * (2 * np.arctan2(size, quat[0]) / size)


def _task_vector(value, size, name):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must have finite values with shape ({size},)")
    return vector


class OperationalSpaceController(Controller):
    """Compute joint torques to track a world-frame position or pose.

    The default position task ignores orientation. With task="pose", use
    a rigid 4x4 reference and linear-first world-frame twists. The robot
    must provide a positive definite mass matrix.
    """

    name = "operational_space"
    command_type = "torque"
    task_space = True

    def __init__(self, robot, kp=36., kd=12., *, damping=1e-4, gravity=(0., 0., -9.81),
                 output_limits=None, task="position", orientation_scale=1.):
        super().__init__(robot.n_joints)
        self.robot = robot
        if task not in ("position", "pose"):
            raise ValueError("task must be 'position' or 'pose'")
        self.task = task
        self.orientation_scale = float(orientation_scale)
        if not np.isfinite(self.orientation_scale) or self.orientation_scale <= 0:
            raise ValueError("orientation_scale must be positive and finite")
        size = 6 if task == "pose" else 3
        self.kp = _vector(kp, size, "kp")
        self.kd = _vector(kd, size, "kd")
        if np.any(self.kp < 0) or np.any(self.kd < 0):
            raise ValueError("kp and kd must be non-negative")
        self.damping = float(damping)
        if not np.isfinite(self.damping) or self.damping < 0:
            raise ValueError("damping must be finite and non-negative")
        self.gravity = _task_vector(gravity, 3, "gravity")
        self.output_limits = _output_limits(output_limits, self.n_joints)

    def reset(self, state=None):
        super().reset(state)
        self.position_error_ = None
        self.orientation_error_ = None
        self.task_rank_ = None

    def status(self):
        result = super().status()
        result.update(position_error_norm=self.position_error_, task_rank=self.task_rank_)
        if self.task == "pose":
            result["orientation_error_rad"] = self.orientation_error_
        return result

    def _sample_references(self, times, poses, sample_times):
        """Resample ordered trajectory poses for workcell tracking."""
        from ..robotics.transforms import interpolate_pose_batch

        if self.task == "position":
            sampled = np.broadcast_to(np.eye(4), (len(sample_times), 4, 4)).copy()
            for axis in range(3):
                sampled[:, axis, 3] = np.interp(sample_times, times, poses[:, axis, 3])
            return sampled
        for pose in poses:
            _check_pose(pose)
        if len(times) == 1:
            return np.repeat(poses[:1], len(sample_times), axis=0)
        sampled = np.empty((len(sample_times), 4, 4))
        boundaries = np.searchsorted(sample_times, times)
        boundaries[0], boundaries[-1] = 0, len(sample_times)
        for i, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
            if start < end:
                fractions = (sample_times[start:end] - times[i]) / (times[i+1] - times[i])
                sampled[start:end] = interpolate_pose_batch(poses[i], poses[i+1], np.clip(fractions, 0, 1))
        return sampled

    def update(self, reference, state, dt, *, velocity=None, acceleration=None):
        """Track a target with optional world-frame velocity and acceleration feedforward."""
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        q, qd = self._state(state)
        target = np.asarray(reference, dtype=float)
        current = self.robot.fk(q)
        jacobian = self.robot.jacobian(q)
        drift = _linear_bias(jacobian, qd)
        if self.task == "pose":
            _check_pose(target)
            rotation_error = _rotation_error(target[:3, :3], current[:3, :3])
            error = np.r_[target[:3, 3] - current[:3, 3], rotation_error]
            drift = np.r_[drift, _angular_bias(jacobian, qd)]
            j = jacobian
        else:
            if target.shape == (4, 4):
                if not np.isfinite(target).all():
                    raise ValueError("reference pose must be finite")
                target = target[:3, 3]
            error = _task_vector(target, 3, "reference") - current[:3, 3]
            j = jacobian[:3]
        rhs = self.kp * error - self.kd * (j @ qd) - drift
        if velocity is not None:
            rhs += self.kd * _task_vector(velocity, len(error), "velocity")
        if acceleration is not None:
            rhs += _task_vector(acceleration, len(error), "acceleration")
        if self.task == "pose":
            j = j.copy()
            j[3:] *= self.orientation_scale
            rhs[3:] *= self.orientation_scale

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
        self.position_error_ = float(np.linalg.norm(error[:3]))
        if self.task == "pose":
            self.orientation_error_ = float(np.linalg.norm(error[3:]))
        self.task_rank_ = int(active.sum())
        return self._record(output, saturated=not np.array_equal(output, raw))


class HybridForcePositionController(Controller):
    """Track tool position tangent to a plane while regulating normal contact force.

    The plane normal points toward free space. Positive target force is a
    compressive load in newtons. Position feedback controls the tangent plane
    during contact; force feedback adjusts the inward normal wrench.
    """

    name = "hybrid_force_position"
    command_type = "torque"
    task_space = True

    def __init__(
        self, robot, normal, desired_force=5., kp=100., kd=20., *,
        force_gain=.5,
        damping=1e-4, gravity=(0., 0., -9.81), output_limits=None,
    ):
        self.robot = robot
        axis = _task_vector(normal, 3, "normal")
        norm = np.linalg.norm(axis)
        if norm == 0:
            raise ValueError("normal must be nonzero")
        self.normal = axis / norm
        self.desired_force = float(desired_force)
        self.force_gain = float(force_gain)
        self.damping = float(damping)
        if (not np.isfinite([self.desired_force, self.force_gain, self.damping]).all()
                or self.desired_force < 0 or self.force_gain < 0 or self.damping < 0):
            raise ValueError("force and damping options must be finite and non-negative")
        self.output_limits = _output_limits(output_limits, robot.n_joints)
        self._position = OperationalSpaceController(
            robot, kp=kp, kd=kd, damping=damping, gravity=gravity,
        )
        self.gravity = self._position.gravity.copy()
        super().__init__(robot.n_joints)
        self.position_error_ = self.force_error_ = None
        self.force_command_ = None
        self.task_rank_ = None
        self.force_offset_ = None

    def reset(self, state=None):
        super().reset(state)
        self._position.reset(state)
        self.position_error_ = self.force_error_ = None
        self.force_command_ = None
        self.task_rank_ = None
        self.force_offset_ = None

    def status(self):
        status = super().status()
        status.update(position_error_norm=self.position_error_, force_error=self.force_error_,
                      desired_force=self.desired_force, task_rank=self.task_rank_,
                      force_offset=self.force_offset_, force_command=self.force_command_)
        return status

    def update(self, reference, state, dt, *, normal_force=None):
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        if normal_force is None or not np.isfinite(normal_force) or normal_force < 0:
            raise ValueError("normal_force must be finite and non-negative")
        q, qd = self._state(state)
        target = np.asarray(reference, dtype=float)
        if target.shape == (4, 4):
            target = target[:3, 3]
        target = _task_vector(target, 3, "reference")
        current = self.robot.fk(q)[:3, 3]
        self.force_error_ = float(self.desired_force - normal_force)
        # Approach and retreat with Cartesian position control. Once contact is
        # present, constrain position feedback to the tangent plane and use a
        # normal wrench to regulate load. Applying the force command in free
        # space would accelerate the tool into the plane before first contact.
        contact_active = normal_force > 0.0
        if contact_active:
            target = target - self.normal * (self.normal @ (target - current))
            self.force_command_ = max(0., self.desired_force + self.force_gain * self.force_error_)
        else:
            self.force_command_ = 0.
        self.force_offset_ = 0.
        self.position_error_ = float(np.linalg.norm(target - current))
        output = self._position.update(target, np.r_[q, qd], dt)
        raw = output.copy()
        if contact_active:
            raw -= self.robot.jacobian(q)[:3].T @ self.normal * self.force_command_
        output = raw.copy()
        if self.output_limits is not None:
            lower, upper = self.output_limits
            if lower is not None:
                output = np.maximum(output, lower)
            if upper is not None:
                output = np.minimum(output, upper)
        self.task_rank_ = self._position.task_rank_
        return self._record(output, saturated=not np.array_equal(output, raw))
