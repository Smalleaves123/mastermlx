"""Stable result containers for path-planning workflows."""

from __future__ import annotations

import numpy as np

from ..base import BaseResult


class PlanningResult(BaseResult):
    """Structured planning diagnostics with a legacy-compatible mapping API."""

    def __init__(
        self,
        *,
        path=None,
        success,
        reason,
        planner,
        iterations,
        n_nodes,
        cost=float("inf"),
        elapsed_seconds=0.0,
    ):
        normalized_path = None if path is None else np.asarray(path, dtype=float)
        if normalized_path is not None and (
            normalized_path.ndim != 2 or normalized_path.shape[0] < 1 or normalized_path.shape[1] < 1
        ):
            raise ValueError("path must have shape (n_points, n_dims)")
        values = {
            "path": normalized_path,
            "success": bool(success),
            "reason": str(reason),
            "planner": str(planner),
            "iterations": int(iterations),
            "n_nodes": int(n_nodes),
            "cost": float(cost),
            "elapsed_seconds": float(elapsed_seconds),
        }
        if values["iterations"] < 0 or values["n_nodes"] < 0:
            raise ValueError("iterations and n_nodes must be non-negative")
        if values["elapsed_seconds"] < 0.0 or not np.isfinite(values["elapsed_seconds"]):
            raise ValueError("elapsed_seconds must be a non-negative finite value")
        if values["success"] and normalized_path is None:
            raise ValueError("successful planning results must contain a path")
        super().__init__(values)

    @property
    def path(self):
        return self["path"]

    @property
    def success(self):
        return self["success"]

    @property
    def failure_reason(self):
        return None if self.success else self["reason"]


__all__ = ["PlanningResult"]
