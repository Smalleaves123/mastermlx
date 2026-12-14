"""Fixed-base serial dynamics in child-link coordinates.

Internal spatial vectors are angular first, then linear. Public geometric
Jacobians retain their linear-first convention. Each body has one parent
(the previous body), including fixed links with no generalized coordinate.
"""

from dataclasses import dataclass

import numpy as np

from .transforms import rpy_to_matrix, skew
from .urdf_parser import _axis_angle_matrix, _normalize_joint_axis


@dataclass(frozen=True)
class _Body:
    index: int | None
    transform: np.ndarray
    axis: np.ndarray
    inertia: np.ndarray


def _spatial_inertia(link):
    c = skew(link.center_of_mass)
    matrix = np.empty((6, 6))
    matrix[:3, :3] = link.inertia + link.mass * (c @ c.T)
    matrix[:3, 3:] = link.mass * c
    matrix[3:, :3] = matrix[:3, 3:].T
    matrix[3:, 3:] = link.mass * np.eye(3)
    return matrix


def _motion_cross(v):
    matrix = np.zeros((6, 6))
    matrix[:3, :3] = matrix[3:, 3:] = skew(v[:3])
    matrix[3:, :3] = skew(v[3:])
    return matrix


def bodies(robot, q, inertias):
    """Build parent-to-child motion transforms and local motion axes."""
    chain = []
    active = 0
    for joint, link in zip(robot.chain.joints, inertias):
        rotation = rpy_to_matrix(*joint.origin_rpy)
        offset = np.asarray(joint.origin_xyz)
        axis = np.zeros(6)
        index = None
        if joint.joint_type != "fixed":
            index = active
            active += 1
            direction = _normalize_joint_axis(joint.axis)
            if joint.joint_type == "prismatic":
                axis[3:] = direction
                offset = offset + rotation @ (direction * q[index])
            else:
                axis[:3] = direction
                rotation = rotation @ _axis_angle_matrix(direction, q[index])
        transform = np.zeros((6, 6))
        transform[:3, :3] = transform[3:, 3:] = rotation.T
        transform[3:, :3] = -rotation.T @ skew(offset)
        chain.append(_Body(index, transform, axis, _spatial_inertia(link)))
    return chain


def _base_acceleration(base, gravity):
    acceleration = np.zeros(6)
    acceleration[3:] = -gravity if base is None else -base[:3, :3].T @ gravity
    return acceleration


def _bias_terms(chain, qd):
    """Propagate velocity and return acceleration and force bias per body."""
    velocity = np.zeros(6)
    for body in chain:
        relative = body.axis * qd[body.index] if body.index is not None else np.zeros(6)
        velocity = body.transform @ velocity + relative
        cross = _motion_cross(velocity)
        yield cross @ relative, -cross.T @ (body.inertia @ velocity)


def rnea(chain, qd, qdd, base, gravity):
    """Recursive Newton-Euler inverse dynamics."""
    acceleration = _base_acceleration(base, gravity)
    forces = []
    for body, (bias, force) in zip(chain, _bias_terms(chain, qd)):
        acceleration = body.transform @ acceleration + bias
        if body.index is not None:
            acceleration += body.axis * qdd[body.index]
        forces.append(body.inertia @ acceleration + force)

    torque = np.zeros_like(qd)
    for i in reversed(range(len(chain))):
        body = chain[i]
        if body.index is not None:
            torque[body.index] = body.axis @ forces[i]
        if i:
            forces[i - 1] += body.transform.T @ forces[i]
    return torque


def crba(chain):
    """Composite rigid body algorithm for the joint-space inertia matrix."""
    n = sum(body.index is not None for body in chain)
    mass = np.zeros((n, n))
    composite = [body.inertia.copy() for body in chain]
    for i in reversed(range(len(chain))):
        body = chain[i]
        if i:
            composite[i - 1] += body.transform.T @ composite[i] @ body.transform
        k = body.index
        if k is None:
            continue
        force = composite[i] @ body.axis
        mass[k, k] = body.axis @ force
        for j in reversed(range(i)):
            force = chain[j + 1].transform.T @ force
            parent = chain[j]
            if parent.index is not None:
                mass[parent.index, k] = mass[k, parent.index] = parent.axis @ force
    return mass


def aba(chain, qd, torque, base, gravity):
    """Articulated-body forward dynamics without forming a joint-space matrix."""
    inertia = [body.inertia.copy() for body in chain]
    bias = list(_bias_terms(chain, qd))
    terms = {}
    for i in reversed(range(len(chain))):
        body = chain[i]
        c, force = bias[i]
        reduced = inertia[i]
        if body.index is not None:
            column = reduced @ body.axis
            pivot = body.axis @ column
            if not np.isfinite(pivot) or pivot <= 0:
                raise np.linalg.LinAlgError("non-positive articulated joint inertia")
            effort = torque[body.index] - body.axis @ force
            terms[body.index] = column, pivot, effort
            reduced = reduced - np.outer(column, column) / pivot
            force = force + column * (effort / pivot)
        if i:
            inertia[i - 1] += body.transform.T @ reduced @ body.transform
            parent_force = bias[i - 1][1]
            parent_force += body.transform.T @ (force + reduced @ c)

    acceleration = _base_acceleration(base, gravity)
    qdd = np.zeros_like(qd)
    for body, (c, _) in zip(chain, bias):
        acceleration = body.transform @ acceleration + c
        if body.index is not None:
            column, pivot, effort = terms[body.index]
            qdd[body.index] = (effort - column @ acceleration) / pivot
            acceleration += body.axis * qdd[body.index]
    return qdd
