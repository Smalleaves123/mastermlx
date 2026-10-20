from __future__ import annotations

from functools import lru_cache
import importlib

import numpy as np

from ..config import get_backend

try:
    from ._robotics_ops import invert_transform as _cy_invert_transform
    from ._robotics_ops import matrix_to_euler as _cy_matrix_to_euler
    from ._robotics_ops import matrix_to_quaternion as _cy_matrix_to_quaternion
    from ._robotics_ops import quaternion_to_matrix as _cy_quaternion_to_matrix
    from ._robotics_ops import transform_points as _cy_transform_points
except ImportError:  # pragma: no cover - fallback when Cython extensions are unavailable
    _cy_invert_transform = None
    _cy_matrix_to_euler = None
    _cy_matrix_to_quaternion = None
    _cy_quaternion_to_matrix = None
    _cy_transform_points = None


@lru_cache(maxsize=3)
def _load_cpp_transforms(backend=None):
    """Load optional C++ batch transform helpers for the auto backend."""

    if backend is None:
        backend = get_backend()
    if backend not in {"auto", "cpp"}:
        return None
    try:
        return importlib.import_module("mastermlx.robotics._transforms_cpp")
    except ImportError:
        return None


def _as_vector3(v):
    arr = np.asarray(v, dtype=float).reshape(-1)
    if arr.size != 3:
        raise ValueError(f"Expected a 3-vector, got shape {np.shape(v)}")
    return arr


def skew(v):
    x, y, z = _as_vector3(v)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=float)


def unskew(M):
    M = np.asarray(M, dtype=float)
    if M.shape != (3, 3):
        raise ValueError(f"Expected a 3x3 matrix, got {M.shape}")
    return np.array([M[2, 1], M[0, 2], M[1, 0]], dtype=float)


def rot_x(theta):
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def rot_y(theta):
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def rot_z(theta):
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def rpy_to_matrix(roll, pitch, yaw):
    """Convert roll-pitch-yaw angles to a rotation matrix.

    The convention is ZYX composition: R = Rz(yaw) @ Ry(pitch) @ Rx(roll).
    """

    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def euler_to_matrix(roll, pitch, yaw):
    return rpy_to_matrix(roll, pitch, yaw)


def matrix_to_euler(R):
    if get_backend() != "numpy" and _cy_matrix_to_euler is not None:
        return _cy_matrix_to_euler(R)
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3):
        raise ValueError(f"Expected a 3x3 matrix, got {R.shape}")

    sy = -np.clip(R[2, 0], -1.0, 1.0)
    pitch = np.arcsin(sy)
    cy = np.cos(pitch)
    if abs(cy) > 1e-12:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        yaw = 0.0
    return np.array([roll, pitch, yaw], dtype=float)


def quaternion_to_matrix(q):
    if get_backend() != "numpy" and _cy_quaternion_to_matrix is not None:
        return _cy_quaternion_to_matrix(q)
    q = np.asarray(q, dtype=float).reshape(-1)
    if q.size != 4:
        raise ValueError(f"Expected a 4-vector (w, x, y, z), got shape {np.shape(q)}")
    norm = np.linalg.norm(q)
    if norm == 0:
        raise ValueError("Quaternion must be non-zero")
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def matrix_to_quaternion(R):
    if get_backend() != "numpy" and _cy_matrix_to_quaternion is not None:
        return _cy_matrix_to_quaternion(R)
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3):
        raise ValueError(f"Expected a 3x3 matrix, got {R.shape}")
    trace = float(np.trace(R))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=float)
    return q / np.linalg.norm(q)


def homogeneous_transform(rotation, translation):
    R = np.asarray(rotation, dtype=float)
    t = _as_vector3(translation)
    if R.shape != (3, 3):
        raise ValueError(f"Expected a 3x3 rotation matrix, got {R.shape}")
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def invert_transform(T):
    if get_backend() != "numpy" and _cy_invert_transform is not None:
        return _cy_invert_transform(T)
    T = np.asarray(T, dtype=float)
    if T.shape != (4, 4):
        raise ValueError(f"Expected a 4x4 transform, got {T.shape}")
    R = T[:3, :3]
    t = T[:3, 3]
    inv = np.eye(4, dtype=float)
    inv[:3, :3] = R.T
    inv[:3, 3] = -R.T @ t
    return inv


def compose_transform(*transforms):
    if not transforms:
        return np.eye(4, dtype=float)
    values = np.asarray(transforms, dtype=float)
    if values.ndim != 3 or values.shape[1:] != (4, 4) or not np.all(np.isfinite(values)):
        raise ValueError("Expected one or more finite transforms with shape (4, 4)")
    cpp = _load_cpp_transforms(get_backend())
    if cpp is not None and callable(getattr(cpp, "compose_transform_batch", None)):
        return np.asarray(
            cpp.compose_transform_batch(np.ascontiguousarray(values[None, ...]))[0], dtype=float
        )
    T = np.eye(4, dtype=float)
    for Ti in values:
        if Ti.shape != (4, 4):
            raise ValueError(f"Expected a 4x4 transform, got {Ti.shape}")
        T = T @ Ti
    return T


def _output_buffer(output, shape):
    if output is None:
        return np.empty(shape, dtype=float)
    if not isinstance(output, np.ndarray) or output.dtype != np.dtype(float) or not output.flags.c_contiguous:
        raise ValueError("output must be a contiguous float64 NumPy array")
    if output.shape != shape:
        raise ValueError(f"output must have shape {shape}")
    return output


def compose_transform_batch(transforms, *, output=None):
    """Compose a stack of transform chains, optionally reusing ``output``.

    ``transforms`` has shape ``(n_samples, n_transforms, 4, 4)`` and each
    sample is multiplied from left to right, matching :func:`compose_transform`.
    """

    transforms = np.asarray(transforms, dtype=float)
    if transforms.ndim != 4 or transforms.shape[1] < 1 or transforms.shape[2:] != (4, 4):
        raise ValueError("transforms must have shape (n_samples, n_transforms, 4, 4)")
    if transforms.shape[0] < 1 or not np.all(np.isfinite(transforms)):
        raise ValueError("transforms must be non-empty and finite")
    result = _output_buffer(output, (transforms.shape[0], 4, 4))
    cpp = _load_cpp_transforms(get_backend())
    if cpp is not None and callable(getattr(cpp, "compose_transform_batch", None)):
        return np.asarray(
            cpp.compose_transform_batch(np.ascontiguousarray(transforms), result), dtype=float
        )
    result[...] = np.eye(4, dtype=float)
    for index, chain in enumerate(transforms):
        for transform in chain:
            result[index] = result[index] @ transform
    return result


def _slerp(first, second, alpha):
    first = np.asarray(first, dtype=float).reshape(4)
    second = np.asarray(second, dtype=float).reshape(4)
    dot = float(np.dot(first, second))
    if dot < 0.0:
        second = -second
        dot = -dot
    if dot > 0.9995:
        value = first + float(alpha) * (second - first)
        return value / np.linalg.norm(value)
    angle = np.arccos(np.clip(dot, -1.0, 1.0))
    weights = np.sin((1.0 - float(alpha)) * angle), np.sin(float(alpha) * angle)
    return (weights[0] * first + weights[1] * second) / np.sin(angle)


def interpolate_pose_batch(start, end, alphas, *, output=None):
    """Interpolate one pair of poses at multiple fractions.

    Translation is linear and orientation uses quaternion SLERP.  The result
    has shape ``(n_alphas, 4, 4)`` and can be written into ``output``.
    """

    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    alphas = np.asarray(alphas, dtype=float).reshape(-1)
    if start.shape != (4, 4) or end.shape != (4, 4):
        raise ValueError("start and end must have shape (4, 4)")
    if alphas.size < 1 or not np.all(np.isfinite(np.concatenate((start.ravel(), end.ravel(), alphas)))):
        raise ValueError("start, end, and alphas must be non-empty and finite")
    result = _output_buffer(output, (alphas.size, 4, 4))
    cpp = _load_cpp_transforms(get_backend())
    if cpp is not None and callable(getattr(cpp, "interpolate_pose_batch", None)):
        return np.asarray(
            cpp.interpolate_pose_batch(
                np.ascontiguousarray(start),
                np.ascontiguousarray(end),
                np.ascontiguousarray(alphas),
                result,
            ),
            dtype=float,
        )
    first = matrix_to_quaternion(start[:3, :3])
    second = matrix_to_quaternion(end[:3, :3])
    for index, alpha in enumerate(alphas):
        result[index] = homogeneous_transform(
            quaternion_to_matrix(_slerp(first, second, alpha)),
            start[:3, 3] + alpha * (end[:3, 3] - start[:3, 3]),
        )
    return result


def transform_points(T, points):
    if get_backend() != "numpy" and _cy_transform_points is not None:
        return _cy_transform_points(T, points)
    T = np.asarray(T, dtype=float)
    if T.shape != (4, 4):
        raise ValueError(f"Expected a 4x4 transform, got {T.shape}")
    pts = np.asarray(points, dtype=float)
    if pts.shape[-1] != 3:
        raise ValueError("Points must have shape (..., 3)")
    pts_flat = pts.reshape(-1, 3)
    hom = np.concatenate([pts_flat, np.ones((pts_flat.shape[0], 1), dtype=float)], axis=1)
    out = (T @ hom.T).T[:, :3]
    return out.reshape(pts.shape)
