"""Unilateral point contact in world coordinates."""

import numpy as np

from ..base import BaseResult


def _xyz(value, name):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a finite XYZ vector")
    return vector


class PlaneContact:
    """Spring-damper contact with an infinite plane and regularized sliding friction.

    The normal points into free space. The contact point is the tool origin.
    Forces act on the tool. All inputs use SI units.
    """

    def __init__(self, point, normal, *, stiffness, damping=0., friction=0., slip_speed=.001):
        self.point = _xyz(point, "point").copy()
        axis = _xyz(normal, "normal")
        norm = np.linalg.norm(axis)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("normal must have a finite nonzero length")
        self.normal = axis / norm
        self.stiffness = float(stiffness)
        self.damping = float(damping)
        self.friction = float(friction)
        self.slip_speed = float(slip_speed)
        if not np.isfinite([self.stiffness, self.damping, self.friction, self.slip_speed]).all():
            raise ValueError("contact parameters must be finite")
        if self.stiffness <= 0 or self.slip_speed <= 0:
            raise ValueError("stiffness and slip_speed must be positive")
        if self.damping < 0 or self.friction < 0:
            raise ValueError("damping and friction must be non-negative")

    def evaluate(self, position, velocity):
        """Return contact depth, normal load and total XYZ force on the tool."""
        position = _xyz(position, "position")
        velocity = _xyz(velocity, "velocity")
        gap = float(self.normal @ (position - self.point))
        normal_speed = float(self.normal @ velocity)
        load = 0.
        if gap <= 0:
            load = max(0., -self.stiffness * gap - self.damping * normal_speed)
        tangent = velocity - normal_speed * self.normal
        resistance = -self.friction * load * tangent / max(self.slip_speed, np.linalg.norm(tangent))
        return BaseResult(
            penetration=max(0., -gap), normal_force=load, force=load * self.normal + resistance,
        )
