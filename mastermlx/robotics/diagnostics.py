"""Diagnostics and stable capability contracts for robotics deployments."""

from __future__ import annotations

from typing import Any

import numpy as np


ROBOTICS_API_CONTRACT_VERSION = "1"


def robotics_api_contract() -> dict[str, Any]:
    """Return the public numerical conventions used by robotics APIs.

    Keeping these conventions discoverable makes integrations safer than
    relying on prose documentation alone.  The returned mapping contains only
    JSON-compatible values and can be stored with a planning or control run.
    """

    return {
        "version": ROBOTICS_API_CONTRACT_VERSION,
        "units": {
            "length": "m",
            "angle": "rad",
            "time": "s",
            "velocity": "m/s or rad/s",
            "acceleration": "m/s^2 or rad/s^2",
            "force": "N",
            "torque": "N*m",
        },
        "coordinates": {
            "transform": "4x4 homogeneous matrix",
            "rotation": "right-handed Cartesian frame",
            "jacobian": "[linear; angular] rows",
        },
        "array_conventions": {
            "batch_first": True,
            "default_dtype": "float64",
            "finite_inputs": True,
        },
        "collision": {
            "self_collision_tolerance": 1e-12,
            "touching_is_collision": True,
            "supported_geometry_dimensions": [2, 3],
        },
        "backend_policy": "cpp > cython > numpy per operation",
    }


def robotics_health_report(*, require_cpp: bool = False) -> dict[str, Any]:
    """Return an installation and runtime readiness report.

    ``require_cpp`` is useful for production deployment checks.  It does not
    change backend selection; it only marks the report as degraded when the
    optional native kernels are unavailable.  NumPy fallback remains a valid
    development and portability mode.
    """

    from .kinematics import robotics_backend_report

    backend = robotics_backend_report()
    capabilities = backend["capabilities"]
    warnings: list[str] = []
    if not capabilities["kinematics"]:
        warnings.append("compiled kinematics kernels are unavailable")
    if not capabilities["collision"]:
        warnings.append("compiled collision kernels are unavailable")
    if require_cpp and not backend["compiled_capabilities"]:
        warnings.append("native C++ kernels are required but unavailable")
    status = "ready" if not (require_cpp and not backend["compiled_capabilities"]) else "degraded"
    return {
        "status": status,
        "numpy_version": np.__version__,
        "backend": backend,
        "contract": robotics_api_contract(),
        "fallback_available": bool(backend["fallback_available"]),
        "warnings": warnings,
    }


def assert_robotics_ready(*, require_cpp: bool = False) -> dict[str, Any]:
    """Validate runtime readiness and return the diagnostic report."""

    report = robotics_health_report(require_cpp=require_cpp)
    if report["status"] != "ready":
        details = "; ".join(report["warnings"]) or "robotics runtime is not ready"
        raise RuntimeError(details)
    return report


__all__ = [
    "ROBOTICS_API_CONTRACT_VERSION",
    "assert_robotics_ready",
    "robotics_api_contract",
    "robotics_health_report",
]
