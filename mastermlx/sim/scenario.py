"""Serializable, validated scenarios for deterministic robot simulation."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ..base import BaseResult
from .core import RobotSimulation
from .world import load_world_config


SCENARIO_SCHEMA_VERSION = "1"


def _json_config(config):
    try:
        return json.loads(json.dumps(config))
    except (TypeError, ValueError) as exc:
        raise ValueError("scenario configuration must be JSON serializable") from exc


@dataclass(frozen=True)
class Scenario:
    """Immutable simulation scenario definition.

    A scenario stores configuration rather than mutable world state. Calling
    :meth:`make_environment` therefore creates a fresh world and episode,
    which makes repeated experiments and seeded comparisons predictable.
    """

    config: Mapping[str, Any]
    schema_version: str = SCENARIO_SCHEMA_VERSION

    def __post_init__(self):
        version = str(self.schema_version)
        if version != SCENARIO_SCHEMA_VERSION:
            raise ValueError(f"unsupported scenario schema version: {version}")
        normalized = _json_config(self.config)
        if not isinstance(normalized, dict):
            raise ValueError("scenario configuration must be a mapping")
        object.__setattr__(self, "config", normalized)

    @classmethod
    def from_config(cls, config):
        """Validate and construct a scenario from a mapping or JSON file."""

        if isinstance(config, (str, Path)):
            text = str(config).strip()
            if text.startswith("{"):
                try:
                    config = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ValueError("invalid scenario JSON") from exc
            else:
                path = Path(config)
                try:
                    config = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise ValueError(f"invalid scenario file: {path}") from exc
        scenario = cls(config)
        scenario.validate()
        return scenario

    def validate(self):
        """Return a compact validation report and raise on invalid geometry."""

        world, state, sim_config = load_world_config(self.config)
        report = BaseResult({
            "valid": True,
            "schema_version": self.schema_version,
            "robot": world.robot.name,
            "n_joints": world.robot.n_joints,
            "n_obstacles": len(world.obstacles),
            "n_objects": len(world.objects),
            "has_initial_state": state is not None,
            "simulation_config": dict(sim_config),
        })
        return report

    def to_config(self):
        """Return a detached configuration mapping."""

        return copy.deepcopy(self.config)

    def save_json(self, path):
        """Save the scenario definition and return the output path."""

        output = Path(path)
        payload = {"schema_version": self.schema_version, **self.to_config()}
        output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return output

    def make_environment(self, **overrides):
        """Build a fresh :class:`RobotSimulation` from this scenario."""

        world, state, simulation_config = load_world_config(self.config)
        options = dict(simulation_config)
        options.update(overrides)
        options.pop("state", None)
        environment = RobotSimulation(world, **options)
        environment.reset(state=state)
        return environment


__all__ = ["SCENARIO_SCHEMA_VERSION", "Scenario"]
