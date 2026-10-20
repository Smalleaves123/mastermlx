from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from ..estimation import ExtendedKalmanFilter


def wrap_angle(angle):
    angle = np.asarray(angle, dtype=float)
    return np.arctan2(np.sin(angle), np.cos(angle))


@runtime_checkable
class StateEstimator(Protocol):
    """Small estimator protocol for control-loop adapters."""

    @property
    def state(self): ...

    @property
    def covariance(self): ...

    def predict(self, control, dt): ...

    def update(self, measurement, R=None): ...

    def reset(self, state=None, covariance=None): ...


class JointStateEKF:
    """Constant-acceleration EKF for joint position and velocity.

    The state is ``[q, qd]`` and the control is joint acceleration.  Position,
    velocity, or full-state measurements can be supplied to ``update``.
    """

    def __init__(self, n_joints, *, x0=None, P0=None, Q=None, R=None):
        self.n_joints = int(n_joints)
        if self.n_joints < 1:
            raise ValueError("n_joints must be positive")
        size = 2 * self.n_joints
        x0 = np.zeros(size, dtype=float) if x0 is None else np.asarray(x0, dtype=float).reshape(-1)
        if x0.shape != (size,) or not np.all(np.isfinite(x0)):
            raise ValueError(f"x0 must have shape ({size},)")
        P0 = np.eye(size) if P0 is None else np.asarray(P0, dtype=float)
        Q = 1e-4 * np.eye(size) if Q is None else np.asarray(Q, dtype=float)
        if R is None:
            R = np.eye(self.n_joints)
        self._last_acceleration = np.zeros(self.n_joints, dtype=float)

        def motion(x, u, dt):
            acceleration = np.zeros(self.n_joints) if u is None else np.asarray(u, dtype=float).reshape(-1)
            if acceleration.shape != (self.n_joints,) or not np.all(np.isfinite(acceleration)):
                raise ValueError(f"acceleration must have shape ({self.n_joints},)")
            return np.concatenate([
                x[: self.n_joints] + dt * x[self.n_joints :] + 0.5 * dt * dt * acceleration,
                x[self.n_joints :] + dt * acceleration,
            ])

        def jacobian(x, u, dt):
            del x, u
            identity = np.eye(self.n_joints)
            return np.block([[identity, dt * identity], [np.zeros_like(identity), identity]])

        self.filter_ = ExtendedKalmanFilter(
            x0=x0,
            P0=P0,
            f=motion,
            h=lambda x, u=None: np.asarray(x[: self.n_joints], dtype=float),
            F_jac=jacobian,
            H_jac=lambda x, u=None: np.hstack([np.eye(self.n_joints), np.zeros((self.n_joints, self.n_joints))]),
            Q=Q,
            R=R,
        )

    @property
    def state(self):
        return self.filter_.state

    @property
    def covariance(self):
        return self.filter_.P_.copy()

    @property
    def position(self):
        return self.state[: self.n_joints].copy()

    @property
    def velocity(self):
        return self.state[self.n_joints :].copy()

    def snapshot(self, *, timestamp=None):
        from .results import RobotState

        return RobotState(
            q=self.position,
            qd=self.velocity,
            qdd=self._last_acceleration.copy(),
            timestamp=timestamp,
            covariance=self.covariance,
        )

    def predict(self, control=None, dt=0.01):
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be positive and finite")
        acceleration = np.zeros(self.n_joints) if control is None else np.asarray(control, dtype=float).reshape(-1)
        if acceleration.shape != (self.n_joints,) or not np.all(np.isfinite(acceleration)):
            raise ValueError(f"control must have shape ({self.n_joints},)")
        self._last_acceleration = acceleration.copy()
        return self.filter_.predict(u=acceleration, dt=dt)

    def update(self, measurement, R=None, *, measurement_type="position"):
        measurement = np.asarray(measurement, dtype=float).reshape(-1)
        kind = str(measurement_type).lower()
        n = self.n_joints
        if kind == "position" and measurement.size == n:
            def h(x, u=None):
                del u
                return x[:n]

            def H(x, u=None):
                del x, u
                return np.hstack([np.eye(n), np.zeros((n, n))])
        elif kind == "velocity" and measurement.size == n:
            def h(x, u=None):
                del u
                return x[n:]

            def H(x, u=None):
                del x, u
                return np.hstack([np.zeros((n, n)), np.eye(n)])
        elif kind in {"state", "full"} and measurement.size == 2 * n:
            def h(x, u=None):
                del u
                return x

            def H(x, u=None):
                del x, u
                return np.eye(2 * n)
        else:
            raise ValueError("measurement shape does not match measurement_type")
        if R is None and kind in {"state", "full"}:
            R = np.eye(2 * n)
        return self.filter_.update(measurement, h=h, H_jac=H, R=R)

    def reset(self, state=None, covariance=None):
        self.filter_.reset(x0=state, P0=covariance)
        self._last_acceleration.fill(0.0)
        return self


class PlanarPoseEKF:
    """Planar robot pose estimator with odometry and partial sensor updates.

    State: [x, y, yaw]
    Control input: [v, w]
    """

    def __init__(self, x0, P0, Q, R_heading, R_position=None, R_pose=None):
        x0 = np.asarray(x0, dtype=float).reshape(-1)
        if x0.size != 3:
            raise ValueError("x0 must have shape (3,)")

        def motion_model(x, u, dt):
            x = np.asarray(x, dtype=float).reshape(-1)
            u = np.zeros(2, dtype=float) if u is None else np.asarray(u, dtype=float).reshape(-1)
            if u.size != 2:
                raise ValueError("odometry must have shape (2,) for [v, w]")
            v, w = u
            yaw = float(x[2])
            return np.array(
                [
                    x[0] + v * np.cos(yaw) * dt,
                    x[1] + v * np.sin(yaw) * dt,
                    wrap_angle(yaw + w * dt),
                ],
                dtype=float,
            )

        def motion_jacobian(x, u, dt):
            x = np.asarray(x, dtype=float).reshape(-1)
            u = np.zeros(2, dtype=float) if u is None else np.asarray(u, dtype=float).reshape(-1)
            if u.size != 2:
                raise ValueError("odometry must have shape (2,) for [v, w]")
            v, _ = u
            yaw = float(x[2])
            return np.array(
                [
                    [1.0, 0.0, -v * np.sin(yaw) * dt],
                    [0.0, 1.0, v * np.cos(yaw) * dt],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            )

        self.filter_ = ExtendedKalmanFilter(
            x0=x0,
            P0=P0,
            f=motion_model,
            h=lambda x, u=None: np.asarray(x, dtype=float).reshape(-1, 1),
            F_jac=motion_jacobian,
            H_jac=lambda x, u=None: np.eye(3, dtype=float),
            Q=Q,
            R=np.eye(3, dtype=float),
        )
        self.R_heading_ = np.asarray(R_heading, dtype=float).reshape(1, 1)
        self.R_position_ = None if R_position is None else np.asarray(R_position, dtype=float).reshape(2, 2)
        self.R_pose_ = None if R_pose is None else np.asarray(R_pose, dtype=float).reshape(3, 3)

    @property
    def state(self):
        return self.filter_.state

    @property
    def covariance(self):
        return self.filter_.P_.copy()

    @property
    def pose(self):
        return self.filter_.state.copy()

    @property
    def position(self):
        return self.filter_.state[:2].copy()

    @property
    def yaw(self):
        return float(self.filter_.state[2])

    def predict(self, odometry, dt):
        return self.filter_.predict(u=odometry, dt=dt)

    def update_heading(self, yaw, R=None):
        R = self.R_heading_ if R is None else np.asarray(R, dtype=float).reshape(1, 1)

        def h(x, u=None, dt=None):
            return np.array([x[2]], dtype=float)

        def H_jac(x, u=None, dt=None):
            return np.array([[0.0, 0.0, 1.0]], dtype=float)

        return self.filter_.update(np.array([yaw], dtype=float), h=h, H_jac=H_jac, R=R)

    def update_position(self, position, R=None):
        position = np.asarray(position, dtype=float).reshape(-1)
        if position.size != 2:
            raise ValueError("position must have shape (2,)")
        if R is None:
            if self.R_position_ is None:
                raise ValueError("R_position is required for position updates")
            R = self.R_position_
        R = np.asarray(R, dtype=float).reshape(2, 2)

        def h(x, u=None, dt=None):
            return np.array([x[0], x[1]], dtype=float)

        def H_jac(x, u=None, dt=None):
            return np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                ],
                dtype=float,
            )

        return self.filter_.update(position, h=h, H_jac=H_jac, R=R)

    def update_pose(self, pose, R=None):
        pose = np.asarray(pose, dtype=float).reshape(-1)
        if pose.size == 2:
            return self.update_position(pose, R=R)
        if pose.size != 3:
            raise ValueError("pose must have shape (2,) or (3,)")
        if R is None:
            if self.R_pose_ is None:
                R = np.eye(3, dtype=float)
            else:
                R = self.R_pose_
        R = np.asarray(R, dtype=float).reshape(3, 3)

        def h(x, u=None, dt=None):
            return np.asarray(x, dtype=float).reshape(3)

        def H_jac(x, u=None, dt=None):
            return np.eye(3, dtype=float)

        return self.filter_.update(pose, h=h, H_jac=H_jac, R=R)

    def update(self, measurement, R=None):
        """Generic estimator-protocol alias for a pose measurement."""

        return self.update_pose(measurement, R=R)

    def step(self, odometry, dt, heading=None, position=None, pose=None):
        result = self.predict(odometry, dt)
        if heading is not None:
            result = self.update_heading(heading)
        if position is not None:
            result = self.update_position(position)
        if pose is not None:
            result = self.update_pose(pose)
        return result

    def reset(self, x0=None, P0=None):
        return self.filter_.reset(x0=x0, P0=P0)


__all__ = ["JointStateEKF", "PlanarPoseEKF", "StateEstimator", "wrap_angle"]
