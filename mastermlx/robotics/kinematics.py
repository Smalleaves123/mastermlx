from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import importlib
from typing import Any

import numpy as np

from ..config import get_backend
from .constraints import clip_joint_values, validate_joint_limits
from .results import RobotResult

try:
    from ._robotics_ops import (
        forward_kinematics_dh as _cy_forward_kinematics_dh,
        forward_kinematics_batch_dh as _cy_forward_kinematics_batch_dh,
        geometric_jacobian_dh as _cy_geometric_jacobian_dh,
        geometric_jacobian_batch_dh as _cy_geometric_jacobian_batch_dh,
    )
except ImportError:  # pragma: no cover - fallback when Cython extensions are unavailable
    _cy_forward_kinematics_dh = None
    _cy_forward_kinematics_batch_dh = None
    _cy_geometric_jacobian_dh = None
    _cy_geometric_jacobian_batch_dh = None


_PACKED_LINKS_CACHE: dict[tuple[Any, ...], Any] = {}


@lru_cache(maxsize=3)
def _load_cpp_kinematics(backend=None):
    """Load the optional C++ batch kernels for the auto backend."""

    if backend is None:
        backend = get_backend()
    if backend not in {"auto", "cpp"}:
        return None
    try:
        return importlib.import_module("mastermlx.robotics._kinematics_cpp")
    except ImportError:
        return None


@lru_cache(maxsize=3)
def _load_cpp_ik(backend=None):
    """Load the optional C++ batch position-IK kernel for the auto backend."""

    if backend is None:
        backend = get_backend()
    if backend not in {"auto", "cpp"}:
        return None
    try:
        return importlib.import_module("mastermlx.robotics._ik_cpp")
    except ImportError:
        return None


def robotics_backend_report() -> dict[str, Any]:
    """Report robotics backend availability and per-kernel capabilities.

    The report is intentionally JSON-serializable so it can be attached to
    support tickets, experiment metadata, and wheel smoke-test logs.  The
    legacy top-level boolean keys remain stable for compatibility.
    """

    requested = get_backend()
    cpp = _load_cpp_kinematics(requested)
    from .collision import _load_cpp_collision
    from .dynamics import _load_cpp_dynamics
    from .trajectory import _load_cpp_retiming
    from .transforms import _load_cpp_transforms
    from .urdf_parser import _load_cpp_spatial
    from .occupancy import _load_cpp_occupancy

    cpp_collision = _load_cpp_collision(requested)
    cpp_dynamics = _load_cpp_dynamics(requested)
    cpp_retiming = _load_cpp_retiming(requested)
    cpp_ik = _load_cpp_ik(requested)
    cpp_transforms = _load_cpp_transforms(requested)
    cpp_spatial = _load_cpp_spatial(requested)
    cpp_occupancy = _load_cpp_occupancy(requested)
    cython = _cy_forward_kinematics_batch_dh is not None
    if requested == "numpy":
        active = "numpy"
    elif requested in {"auto", "cpp"} and cpp is not None:
        active = "cpp"
    elif cython:
        active = "cython"
    else:
        active = "numpy"
    capabilities = {
        "kinematics": cpp is not None,
        "kinematics_combined": cpp is not None
        and callable(getattr(cpp, "forward_kinematics_and_jacobian_batch_dh", None)),
        "ik": cpp_ik is not None,
        "collision": cpp_collision is not None,
        "collision_broadphase": cpp_collision is not None
        and callable(getattr(cpp_collision, "chain_collision_free_batch", None)),
        "collision_details": cpp_collision is not None
        and callable(getattr(cpp_collision, "chain_collision_details_batch", None)),
        "self_collision": cpp_collision is not None
        and callable(getattr(cpp_collision, "chain_self_collision_summary_batch", None)),
        "dynamics": cpp_dynamics is not None,
        "retiming": cpp_retiming is not None,
        "transforms": cpp_transforms is not None,
        "spatial": cpp_spatial is not None,
        "occupancy": cpp_occupancy is not None,
        "occupancy_polyline": cpp_occupancy is not None
        and callable(getattr(cpp_occupancy, "polyline_samples", None)),
    }
    return {
        "requested": requested,
        "active": active,
        "selection_policy": "cpp > cython > numpy (per operation)",
        "fallback_available": True,
        "capabilities": capabilities,
        "compiled_capabilities": tuple(name for name, available in capabilities.items() if available),
        "cpp_kinematics": cpp is not None,
        "cpp_kinematics_combined": capabilities["kinematics_combined"],
        "cpp_collision": cpp_collision is not None,
        "cpp_dynamics": cpp_dynamics is not None,
        "cpp_collision_broadphase": capabilities["collision_broadphase"],
        "cpp_retiming": cpp_retiming is not None,
        "cpp_ik": cpp_ik is not None,
        "cpp_transforms": cpp_transforms is not None,
        "cpp_spatial": cpp_spatial is not None,
        "cpp_occupancy": cpp_occupancy is not None,
        "cpp_occupancy_polyline": capabilities["occupancy_polyline"],
        "cython_kinematics": cython,
    }


@dataclass(frozen=True)
class DHLink:
    """Denavit-Hartenberg link parameters.

    Parameters are interpreted using the standard DH convention.
    """

    a: float
    alpha: float
    d: float
    theta: float
    joint_type: str = "revolute"
    offset: float = 0.0


def dh_transform(a, alpha, d, theta):
    ct = np.cos(theta)
    st = np.sin(theta)
    ca = np.cos(alpha)
    sa = np.sin(alpha)
    return np.array(
        [
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def _coerce_link(link):
    if isinstance(link, DHLink):
        return link
    if isinstance(link, dict):
        return DHLink(**link)
    if isinstance(link, (tuple, list)):
        if len(link) == 4:
            return DHLink(*link)
        if len(link) == 5:
            a, alpha, d, theta, joint_type = link
            return DHLink(a, alpha, d, theta, joint_type=joint_type)
    raise TypeError("Each link must be a DHLink, dict, or tuple/list of length 4 or 5")


def _pack_links(links):
    links = [_coerce_link(link) for link in links]
    n = len(links)
    a = np.empty(n, dtype=float)
    alpha = np.empty(n, dtype=float)
    d = np.empty(n, dtype=float)
    theta = np.empty(n, dtype=float)
    offset = np.empty(n, dtype=float)
    joint_type = np.empty(n, dtype=np.int8)
    for i, link in enumerate(links):
        a[i] = link.a
        alpha[i] = link.alpha
        d[i] = link.d
        theta[i] = link.theta
        offset[i] = link.offset
        joint_type[i] = 1 if link.joint_type.lower() == "revolute" else 0
    return links, a, alpha, d, theta, joint_type, offset


def _pack_links_cached(links):
    normalized = tuple(
        (link.a, link.alpha, link.d, link.theta, link.joint_type.lower(), link.offset)
        if isinstance(link, DHLink)
        else (
            _coerce_link(link).a,
            _coerce_link(link).alpha,
            _coerce_link(link).d,
            _coerce_link(link).theta,
            _coerce_link(link).joint_type.lower(),
            _coerce_link(link).offset,
        )
        for link in links
    )
    cached = _PACKED_LINKS_CACHE.get(normalized)
    if cached is not None:
        return cached
    packed = _pack_links(links)
    _PACKED_LINKS_CACHE[normalized] = packed
    if len(_PACKED_LINKS_CACHE) > 16:
        _PACKED_LINKS_CACHE.pop(next(iter(_PACKED_LINKS_CACHE)))
    return packed


def _link_transform(link, q):
    joint_type = link.joint_type.lower()
    if joint_type == "revolute":
        return dh_transform(link.a, link.alpha, link.d, link.theta + q + link.offset)
    if joint_type == "prismatic":
        return dh_transform(link.a, link.alpha, link.d + q + link.offset, link.theta)
    raise ValueError("joint_type must be 'revolute' or 'prismatic'")


def _chain_transforms(links, joint_values=None, base=None, tool=None):
    links, a, alpha, d, theta, joint_type, offset = _pack_links_cached(links)
    n = len(links)
    if joint_values is None:
        q = np.zeros(n, dtype=float)
    else:
        q = np.asarray(joint_values, dtype=float).reshape(-1)
        if q.size != n:
            raise ValueError(f"Expected {n} joint values, got {q.size}")

    if get_backend() != "numpy" and _cy_forward_kinematics_dh is not None:
        T, frames = _cy_forward_kinematics_dh(a, alpha, d, theta, joint_type, offset, q, base=base, tool=tool, return_frames=True)
        frames = [np.asarray(frame, dtype=float).copy() for frame in frames]
        return np.asarray(T, dtype=float), frames, links

    T = np.eye(4, dtype=float) if base is None else np.asarray(base, dtype=float)
    if T.shape != (4, 4):
        raise ValueError(f"Expected a 4x4 base transform, got {T.shape}")

    frames = [T.copy()]
    for link, qi in zip(links, q):
        T = T @ _link_transform(link, qi)
        frames.append(T.copy())
    if tool is not None:
        tool = np.asarray(tool, dtype=float)
        if tool.shape != (4, 4):
            raise ValueError(f"Expected a 4x4 tool transform, got {tool.shape}")
        T = T @ tool
        frames.append(T.copy())
    return T, frames, links


def forward_kinematics(links, joint_values=None, base=None, tool=None, return_all=False):
    """Compute the forward kinematics of a serial chain."""

    if not return_all:
        normalized, a, alpha, d, theta, joint_type, offset = _pack_links_cached(links)
        q = np.zeros(len(normalized), dtype=float) if joint_values is None else np.asarray(joint_values, dtype=float).reshape(-1)
        if q.size != len(normalized):
            raise ValueError(f"Expected {len(normalized)} joint values, got {q.size}")
        cpp = _load_cpp_kinematics(get_backend())
        if cpp is not None and callable(getattr(cpp, "forward_kinematics_batch_dh", None)):
            return np.asarray(
                cpp.forward_kinematics_batch_dh(
                    a, alpha, d, theta, joint_type, offset, np.ascontiguousarray(q)[None, :],
                    base=base, tool=tool
                ),
                dtype=float,
            )[0]
    T, frames, _ = _chain_transforms(links, joint_values=joint_values, base=base, tool=tool)
    if return_all:
        return T, frames
    return T


def forward_kinematics_batch(links, joint_values, base=None, tool=None):
    """Compute end-effector transforms for a batch of joint configurations."""

    links, a, alpha, d, theta, joint_type, offset = _pack_links_cached(links)
    q = np.asarray(joint_values, dtype=float)
    if q.ndim != 2 or q.shape[1] != len(links):
        raise ValueError(f"joint_values must have shape (n_samples, {len(links)})")
    if not np.all(np.isfinite(q)):
        raise ValueError("joint_values must contain only finite values")
    q = np.ascontiguousarray(q)
    cpp = _load_cpp_kinematics(get_backend())
    if cpp is not None and callable(getattr(cpp, "forward_kinematics_batch_dh", None)):
        return np.asarray(
            cpp.forward_kinematics_batch_dh(
                a, alpha, d, theta, joint_type, offset, q, base=base, tool=tool
            ),
            dtype=float,
        )
    if get_backend() != "numpy" and _cy_forward_kinematics_batch_dh is not None:
        return np.asarray(
            _cy_forward_kinematics_batch_dh(
                a,
                alpha,
                d,
                theta,
                joint_type,
                offset,
                q,
                base=base,
                tool=tool,
            ),
            dtype=float,
        )
    return np.asarray(
        [forward_kinematics(links, values, base=base, tool=tool) for values in q],
        dtype=float,
    )


def forward_kinematics_and_jacobian_batch(links, joint_values, base=None, tool=None):
    """Compute batched end-effector transforms and Jacobians in one traversal.

    The ``auto`` backend uses one C++ chain traversal per sample, avoiding the
    duplicate FK work incurred when the two batch functions are called
    separately.  The fallback preserves the same ``(transforms, jacobians)``
    return contract.
    """

    links, a, alpha, d, theta, joint_type, offset = _pack_links_cached(links)
    q = np.asarray(joint_values, dtype=float)
    if q.ndim != 2 or q.shape[1] != len(links):
        raise ValueError(f"joint_values must have shape (n_samples, {len(links)})")
    if not np.all(np.isfinite(q)):
        raise ValueError("joint_values must contain only finite values")
    q = np.ascontiguousarray(q)
    cpp = _load_cpp_kinematics(get_backend())
    if cpp is not None and callable(getattr(cpp, "forward_kinematics_and_jacobian_batch_dh", None)):
        transforms, jacobians = cpp.forward_kinematics_and_jacobian_batch_dh(
            a, alpha, d, theta, joint_type, offset, q, base=base, tool=tool
        )
        return np.asarray(transforms, dtype=float), np.asarray(jacobians, dtype=float)
    return forward_kinematics_batch(links, q, base=base, tool=tool), _geometric_jacobian_batch_packed(
        a, alpha, d, theta, joint_type, offset, q, base=base, tool=tool
    )


def chain_positions_batch(links, joint_values, base=None, tool=None):
    """Return frame-origin positions for a batch of joint configurations."""

    links, a, alpha, d, theta, joint_type, offset = _pack_links_cached(links)
    q = np.asarray(joint_values, dtype=float)
    if q.ndim != 2 or q.shape[1] != len(links):
        raise ValueError(f"joint_values must have shape (n_samples, {len(links)})")
    if q.shape[0] < 1 or not np.all(np.isfinite(q)):
        raise ValueError("joint_values must be non-empty and finite")
    q = np.ascontiguousarray(q)
    cpp = _load_cpp_kinematics(get_backend())
    if cpp is not None and callable(getattr(cpp, "chain_positions_batch_dh", None)):
        return np.asarray(
            cpp.chain_positions_batch_dh(
                a, alpha, d, theta, joint_type, offset, q, base=base, tool=tool
            ),
            dtype=float,
        )
    return np.asarray(
        [chain_positions(links, values, base=base, tool=tool) for values in q],
        dtype=float,
    )


def chain_positions(links, joint_values=None, base=None, tool=None):
    """Return the position of each chain frame origin, including the base."""

    normalized, a, alpha, d, theta, joint_type, offset = _pack_links_cached(links)
    q = np.zeros(len(normalized), dtype=float) if joint_values is None else np.asarray(joint_values, dtype=float).reshape(-1)
    if q.size != len(normalized):
        raise ValueError(f"Expected {len(normalized)} joint values, got {q.size}")
    cpp = _load_cpp_kinematics(get_backend())
    if cpp is not None and callable(getattr(cpp, "chain_positions_batch_dh", None)):
        return np.asarray(
            cpp.chain_positions_batch_dh(
                a, alpha, d, theta, joint_type, offset, np.ascontiguousarray(q)[None, :],
                base=base, tool=tool
            ),
            dtype=float,
        )[0]
    _, frames, _ = _chain_transforms(links, joint_values=joint_values, base=base, tool=tool)
    return np.stack([frame[:3, 3] for frame in frames], axis=0)


def _forward_kinematics_packed(a, alpha, d, theta, joint_type, offset, q, base=None, tool=None, return_all=False):
    if get_backend() != "numpy" and _cy_forward_kinematics_dh is not None:
        result = _cy_forward_kinematics_dh(a, alpha, d, theta, joint_type, offset, q, base=base, tool=tool, return_frames=return_all)
        if return_all:
            T, frames = result
            frames = [np.asarray(frame, dtype=float).copy() for frame in frames]
            return np.asarray(T, dtype=float), frames
        return np.asarray(result, dtype=float)

    n = a.size
    links = [
        DHLink(a=float(a[i]), alpha=float(alpha[i]), d=float(d[i]), theta=float(theta[i]), joint_type="revolute" if int(joint_type[i]) != 0 else "prismatic", offset=float(offset[i]))
        for i in range(n)
    ]
    T, frames, _ = _chain_transforms(links, joint_values=q, base=base, tool=tool)
    if return_all:
        return T, frames
    return T


def _geometric_jacobian_packed(a, alpha, d, theta, joint_type, offset, q, base=None, tool=None):
    cpp = _load_cpp_kinematics(get_backend())
    if cpp is not None and callable(getattr(cpp, "geometric_jacobian_batch_dh", None)):
        return np.asarray(
            cpp.geometric_jacobian_batch_dh(
                a, alpha, d, theta, joint_type, offset,
                np.ascontiguousarray(q)[None, :], base=base, tool=tool
            ),
            dtype=float,
        )[0]
    if get_backend() != "numpy" and _cy_geometric_jacobian_dh is not None:
        return _cy_geometric_jacobian_dh(a, alpha, d, theta, joint_type, offset, q, base=base, tool=tool)

    links = [
        DHLink(a=float(a[i]), alpha=float(alpha[i]), d=float(d[i]), theta=float(theta[i]), joint_type="revolute" if int(joint_type[i]) != 0 else "prismatic", offset=float(offset[i]))
        for i in range(a.size)
    ]
    T_end, frames, links = _chain_transforms(links, joint_values=q, base=base, tool=tool)
    n = len(links)
    J = np.zeros((6, n), dtype=float)
    p_end = T_end[:3, 3]

    for i, link in enumerate(links):
        frame = frames[i]
        axis = frame[:3, 2]
        origin = frame[:3, 3]
        if link.joint_type.lower() == "revolute":
            J[:3, i] = np.cross(axis, p_end - origin)
            J[3:, i] = axis
        elif link.joint_type.lower() == "prismatic":
            J[:3, i] = axis
            J[3:, i] = 0.0
        else:
            raise ValueError("joint_type must be 'revolute' or 'prismatic'")
    return J


def _geometric_jacobian_batch_packed(a, alpha, d, theta, joint_type, offset, q, base=None, tool=None):
    cpp = _load_cpp_kinematics(get_backend())
    if cpp is not None and callable(getattr(cpp, "geometric_jacobian_batch_dh", None)):
        return np.asarray(
            cpp.geometric_jacobian_batch_dh(
                a, alpha, d, theta, joint_type, offset, q, base=base, tool=tool
            ),
            dtype=float,
        )
    if get_backend() != "numpy" and _cy_geometric_jacobian_batch_dh is not None:
        return np.asarray(
            _cy_geometric_jacobian_batch_dh(
                a,
                alpha,
                d,
                theta,
                joint_type,
                offset,
                q,
                base=base,
                tool=tool,
            ),
            dtype=float,
        )
    return np.asarray(
        [
            _geometric_jacobian_packed(
                a, alpha, d, theta, joint_type, offset, values, base=base, tool=tool
            )
            for values in q
        ],
        dtype=float,
    )


def inverse_kinematics(
    target,
    links,
    joint_values=None,
    base=None,
    tool=None,
    max_iter=100,
    tol=1e-6,
    damping=1e-4,
    step_size=1.0,
    joint_limits=None,
    strict=False,
    return_info=False,
):
    """Solve inverse kinematics with damped least squares.

    If `target` is a 3-vector, only position is matched. If it is a 4x4
    homogeneous transform, both position and an approximate orientation
    error are matched.
    """

    links, a, alpha, d, theta, joint_type, offset = _pack_links_cached(links)
    n = len(links)
    max_iter = int(max_iter)
    tol = float(tol)
    damping = float(damping)
    step_size = float(step_size)
    if max_iter < 1 or tol <= 0.0 or damping < 0.0 or step_size <= 0.0:
        raise ValueError("max_iter, tol, damping, and step_size must be valid positive values")
    joint_limits = validate_joint_limits(joint_limits, n)
    if joint_values is None:
        q = np.zeros(n, dtype=float)
        if joint_limits is not None:
            q = np.mean(joint_limits, axis=1)
    else:
        q = np.asarray(joint_values, dtype=float).reshape(-1)
        if q.size != n:
            raise ValueError(f"Expected {n} joint values, got {q.size}")
        if not np.all(np.isfinite(q)):
            raise ValueError("joint_values must contain only finite values")
    q = clip_joint_values(q, joint_limits)

    target = np.asarray(target, dtype=float)
    if target.shape == (3,):
        target_pos = target
        pose_target = None
    elif target.shape == (4, 4):
        target_pos = target[:3, 3]
        pose_target = target
    else:
        raise ValueError("target must be a 3-vector or 4x4 transform")

    converged = False
    error_norm = np.inf
    iterations = 0
    for iterations in range(1, max_iter + 1):
        T = _forward_kinematics_packed(a, alpha, d, theta, joint_type, offset, q, base=base, tool=tool, return_all=False)
        pos_err = target_pos - T[:3, 3]

        if pose_target is None:
            error = pos_err
            J = _geometric_jacobian_packed(a, alpha, d, theta, joint_type, offset, q, base=base, tool=tool)[:3]
        else:
            R_err = pose_target[:3, :3] @ T[:3, :3].T
            rot_err = 0.5 * np.array(
                [
                    R_err[2, 1] - R_err[1, 2],
                    R_err[0, 2] - R_err[2, 0],
                    R_err[1, 0] - R_err[0, 1],
                ],
                dtype=float,
            )
            error = np.concatenate([pos_err, rot_err])
            J = _geometric_jacobian_packed(a, alpha, d, theta, joint_type, offset, q, base=base, tool=tool)

        error_norm = float(np.linalg.norm(error))
        if error_norm <= tol:
            converged = True
            break

        JJt = J @ J.T
        dq = J.T @ np.linalg.solve(JJt + (damping**2) * np.eye(JJt.shape[0], dtype=float), error)
        q = clip_joint_values(q + step_size * dq, joint_limits)

    if not converged:
        final_transform = _forward_kinematics_packed(
            a,
            alpha,
            d,
            theta,
            joint_type,
            offset,
            q,
            base=base,
            tool=tool,
            return_all=False,
        )
        final_error = target_pos - final_transform[:3, 3]
        if pose_target is not None:
            rotation_error = pose_target[:3, :3] @ final_transform[:3, :3].T
            final_error = np.concatenate([
                final_error,
                0.5 * np.array([
                    rotation_error[2, 1] - rotation_error[1, 2],
                    rotation_error[0, 2] - rotation_error[2, 0],
                    rotation_error[1, 0] - rotation_error[0, 1],
                ]),
            ])
        error_norm = float(np.linalg.norm(final_error))

    if strict and not converged:
        raise RuntimeError(
            f"inverse kinematics did not converge within {max_iter} iterations "
            f"(error_norm={error_norm:.3e})"
        )
    if return_info:
        return RobotResult({
            "joint_values": q,
            "converged": converged,
            "iterations": iterations,
            "error_norm": error_norm,
            "position_only": pose_target is None,
        })
    return q


def inverse_kinematics_batch(
    targets,
    links,
    joint_values=None,
    base=None,
    tool=None,
    max_iter=100,
    tol=1e-6,
    damping=1e-4,
    step_size=1.0,
    joint_limits=None,
    warm_start=True,
):
    """Solve IK for multiple position vectors or homogeneous targets.

    With ``warm_start=True``, each solution seeds the next target.  A single
    initial configuration can be supplied through ``joint_values``; a matrix
    of per-target seeds is also accepted when warm starts are disabled.
    """

    links, _, _, _, _, _, _ = _pack_links_cached(links)
    targets = np.asarray(targets, dtype=float)
    if targets.ndim == 2 and targets.shape[1] == 3:
        normalized_targets = targets
    elif targets.ndim == 3 and targets.shape[1:] == (4, 4):
        normalized_targets = targets
    else:
        raise ValueError("targets must have shape (n_targets, 3) or (n_targets, 4, 4)")
    if normalized_targets.shape[0] < 1 or not np.all(np.isfinite(normalized_targets)):
        raise ValueError("targets must contain at least one finite target")

    n_targets = normalized_targets.shape[0]
    n_joints = len(links)
    joint_limits = validate_joint_limits(joint_limits, n_joints)
    seeds = None
    if joint_values is not None:
        seeds = np.asarray(joint_values, dtype=float)
        if seeds.ndim == 1:
            if seeds.size != n_joints:
                raise ValueError(f"joint_values must contain {n_joints} values")
        elif seeds.ndim == 2:
            if seeds.shape != (n_targets, n_joints):
                raise ValueError(f"joint_values must have shape ({n_targets}, {n_joints})")
            if warm_start:
                raise ValueError("per-target joint_values require warm_start=False")
        else:
            raise ValueError("joint_values must be a vector or a per-target matrix")
        if not np.all(np.isfinite(seeds)):
            raise ValueError("joint_values must contain only finite values")
        seeds = clip_joint_values(seeds, joint_limits)

    cpp = _load_cpp_ik(get_backend())
    if normalized_targets.ndim == 2 and cpp is not None and callable(
        getattr(cpp, "inverse_kinematics_position_batch_dh", None)
    ):
        links, a, alpha, d, theta, joint_type, offset = _pack_links_cached(links)
        return np.asarray(
            cpp.inverse_kinematics_position_batch_dh(
                a,
                alpha,
                d,
                theta,
                joint_type,
                offset,
                np.ascontiguousarray(normalized_targets, dtype=float),
                None if seeds is None else np.ascontiguousarray(seeds, dtype=float),
                base=base,
                tool=tool,
                joint_limits=joint_limits,
                max_iter=int(max_iter),
                tol=float(tol),
                damping=float(damping),
                step_size=float(step_size),
                warm_start=bool(warm_start),
            ),
            dtype=float,
        )

    solutions = np.empty((n_targets, n_joints), dtype=float)
    previous = None if seeds is None or seeds.ndim == 2 else seeds
    for index, target in enumerate(normalized_targets):
        if seeds is not None and seeds.ndim == 2:
            seed = seeds[index]
        elif warm_start:
            seed = previous
        else:
            seed = seeds
        solution = inverse_kinematics(
            target,
            links,
            joint_values=seed,
            base=base,
            tool=tool,
            max_iter=max_iter,
            tol=tol,
            damping=damping,
            step_size=step_size,
            joint_limits=joint_limits,
        )
        solutions[index] = solution
        previous = solution
    return solutions
