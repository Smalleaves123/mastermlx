"""Translational Cartesian admittance for force-responsive references."""

import numpy as np

from ..base import BaseResult
from .controller import _vector


class CartesianAdmittance:
    """Convert a world-frame force into a compliant XYZ position offset.

    Each axis obeys M x'' + D x' + K x = F, integrated by backward Euler.
    Mass, damping and stiffness are scalar or per-axis values in SI units.
    """

    def __init__(self, mass=1., damping=20., stiffness=100., *, max_offset=None):
        self.mass = _vector(mass, 3, "mass").copy()
        self.damping = _vector(damping, 3, "damping").copy()
        self.stiffness = _vector(stiffness, 3, "stiffness").copy()
        if np.any(self.mass <= 0):
            raise ValueError("mass must be positive")
        if np.any(self.damping < 0) or np.any(self.stiffness < 0):
            raise ValueError("damping and stiffness must be non-negative")
        self.max_offset = None if max_offset is None else _vector(max_offset, 3, "max_offset").copy()
        if self.max_offset is not None and np.any(self.max_offset < 0):
            raise ValueError("max_offset must be non-negative")
        self.reset()

    def reset(self):
        """Start at the nominal reference with no relative velocity."""
        self.offset = np.zeros(3)
        self.velocity = np.zeros(3)

    def update(self, force, dt):
        """Advance one step using the external force on the tool in newtons."""
        force = np.asarray(force, dtype=float)
        if force.shape != (3,) or not np.isfinite(force).all():
            raise ValueError("force must be a finite XYZ vector")
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        velocity = (self.mass * self.velocity + dt * (force - self.stiffness * self.offset)) / (
            self.mass + dt * self.damping + dt**2 * self.stiffness
        )
        offset = self.offset + dt * velocity
        limited = np.zeros(3, dtype=bool)
        if self.max_offset is not None:
            limited = np.abs(offset) > self.max_offset
            offset = np.clip(offset, -self.max_offset, self.max_offset)
            # Remove outward velocity so the offset can recover on unloading.
            velocity[limited] = 0.
        self.offset, self.velocity = offset, velocity
        return BaseResult(offset=offset.copy(), velocity=velocity.copy(), limited=limited)
