from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

import numpy as np

from ..base import BaseResult
from ..robotics.visualizer import plot_chain


class SimulationTrace(BaseResult):
    """Mapping-compatible, reproducible record returned by environment rollouts."""

    @property
    def n_steps(self):
        return int(np.asarray(self["rewards"]).size)

    @property
    def total_reward(self):
        return float(np.sum(np.asarray(self["rewards"], dtype=float)))

    @property
    def terminated(self):
        values = np.asarray(self["terminated"], dtype=bool)
        return bool(values[-1]) if values.size else False

    @property
    def truncated(self):
        values = np.asarray(self["truncated"], dtype=bool)
        return bool(values[-1]) if values.size else False

    @property
    def termination_reason(self):
        infos = self.get("infos", ())
        return None if not infos else infos[-1].get("termination_reason")

    @property
    def state_history(self):
        """Return the recorded joint-state history as a dense array."""

        return np.asarray([observation["state"] for observation in self["observations"]], dtype=float)

    def digest(self):
        """Return a stable digest for deterministic rollout comparisons."""

        digest = hashlib.sha256()
        digest.update(np.ascontiguousarray(self["actions"], dtype=np.float64).tobytes())
        digest.update(np.ascontiguousarray(self["rewards"], dtype=np.float64).tobytes())
        digest.update(np.ascontiguousarray(self["terminated"], dtype=np.uint8).tobytes())
        digest.update(np.ascontiguousarray(self["truncated"], dtype=np.uint8).tobytes())
        for observation in self["observations"]:
            if isinstance(observation, Mapping):
                for name in sorted(observation):
                    value = observation[name]
                    if isinstance(value, np.ndarray):
                        digest.update(str(name).encode("utf-8"))
                        digest.update(np.ascontiguousarray(value).tobytes())
        return digest.hexdigest()

    def save_json(self, path):
        """Save the trace as a portable JSON artifact and return its path."""

        output = Path(path)
        self.to_json(output)
        return output

    @classmethod
    def load_json(cls, path):
        """Load a trace previously written by :meth:`save_json`."""

        values = json.loads(Path(path).read_text(encoding="utf-8"))
        values["actions"] = np.asarray(values["actions"], dtype=float)
        values["rewards"] = np.asarray(values["rewards"], dtype=float)
        values["terminated"] = np.asarray(values["terminated"], dtype=bool)
        values["truncated"] = np.asarray(values["truncated"], dtype=bool)
        for observation in values.get("observations", []):
            if isinstance(observation, Mapping):
                for name, value in list(observation.items()):
                    if isinstance(value, list):
                        observation[name] = np.asarray(value)
        return cls(values)

    def replay(self, environment, *, seed=None, strict=True):
        """Replay the recorded actions and optionally enforce digest equality."""

        reset_info = self.get("reset_info") or {}
        if seed is None:
            seed = reset_info.get("seed")
        _, replay_reset_info = environment.reset(state=self.state_history[0].copy(), seed=seed)
        replayed = environment.rollout(self["actions"], reset=False)
        replayed["reset_info"] = replay_reset_info
        if strict and replayed.digest() != self.digest():
            raise RuntimeError(
                "simulation replay diverged: "
                f"expected {self.digest()}, got {replayed.digest()}"
            )
        return replayed

    def compare(self, other, *, atol=1e-9, rtol=1e-7):
        """Compare this trace with another trace using numerical tolerances."""

        return compare_simulation_traces(self, other, atol=atol, rtol=rtol)

    def metrics(self, *, dt=None, joint_targets=None, world=None):
        """Evaluate tracking, control effort and collision metrics offline."""

        from .metrics import SimulationMetrics

        return SimulationMetrics.from_trace(self, dt=dt, joint_targets=joint_targets, world=world)

    def plot(self, *, axes=None, state_labels=None, title=None):
        """Plot state history and rewards for interactive simulation analysis."""

        import matplotlib.pyplot as plt

        states = self.state_history
        rewards = np.asarray(self["rewards"], dtype=float)
        if axes is None:
            _, axes = plt.subplots(2, 1, sharex=False, figsize=(9, 6))
        axes = np.asarray(axes, dtype=object).reshape(-1)
        if axes.size != 2:
            raise ValueError("axes must contain exactly two Matplotlib axes")
        state_axis, reward_axis = axes
        state_axis.plot(np.arange(states.shape[0]), states)
        state_axis.set_ylabel("state")
        state_axis.grid(True, alpha=0.25)
        if state_labels is not None:
            labels = tuple(state_labels)
            if len(labels) != states.shape[1]:
                raise ValueError("state_labels must contain one label per state dimension")
            state_axis.legend(labels)
        reward_axis.plot(np.arange(rewards.size), rewards)
        reward_axis.set_xlabel("step")
        reward_axis.set_ylabel("reward")
        reward_axis.grid(True, alpha=0.25)
        if title is not None:
            state_axis.set_title(str(title))
        return axes

    def plot_comparison(self, other, *, axes=None, title=None):
        """Plot per-step state error against another simulation trace."""

        import matplotlib.pyplot as plt

        report = self.compare(other)
        first = self.state_history
        second = other.state_history
        common = min(first.shape[0], second.shape[0])
        errors = np.linalg.norm(first[:common] - second[:common], axis=1)
        if axes is None:
            _, axes = plt.subplots(figsize=(9, 3))
        axis = np.asarray(axes, dtype=object).reshape(-1)
        if axis.size != 1:
            raise ValueError("axes must contain exactly one Matplotlib axis")
        axis = axis[0]
        axis.plot(np.arange(common), errors)
        axis.set_xlabel("step")
        axis.set_ylabel("state error")
        axis.grid(True, alpha=0.25)
        if title is not None:
            axis.set_title(str(title))
        axis.text(
            0.99,
            0.95,
            f"equal={report['equal']}  max={report['max_state_error']:.3g}",
            transform=axis.transAxes,
            ha="right",
            va="top",
        )
        return axis


def compare_simulation_traces(first, second, *, atol=1e-9, rtol=1e-7):
    """Return structured numerical and termination differences between traces."""

    if not isinstance(first, Mapping) or not isinstance(second, Mapping):
        raise TypeError("first and second must be SimulationTrace-compatible mappings")
    atol = float(atol)
    rtol = float(rtol)
    if atol < 0.0 or rtol < 0.0 or not np.isfinite(atol + rtol):
        raise ValueError("atol and rtol must be non-negative finite values")
    first_states = np.asarray([item["state"] for item in first["observations"]], dtype=float)
    second_states = np.asarray([item["state"] for item in second["observations"]], dtype=float)
    first_rewards = np.asarray(first["rewards"], dtype=float)
    second_rewards = np.asarray(second["rewards"], dtype=float)
    if first_states.shape[1:] != second_states.shape[1:]:
        raise ValueError("trace state dimensions must match")
    common = min(first_states.shape[0], second_states.shape[0])
    if common:
        state_delta = np.abs(first_states[:common] - second_states[:common])
        tolerance = atol + rtol * np.abs(first_states[:common])
        axes = tuple(range(1, state_delta.ndim))
        violations = np.any(state_delta > tolerance, axis=axes)
        max_state_error = float(np.max(state_delta))
        first_divergence = int(np.flatnonzero(violations)[0]) if np.any(violations) else None
    else:
        max_state_error = 0.0
        first_divergence = None
    reward_common = min(first_rewards.size, second_rewards.size)
    max_reward_error = 0.0
    if reward_common:
        max_reward_error = float(np.max(np.abs(first_rewards[:reward_common] - second_rewards[:reward_common])))
    length_match = first_states.shape[0] == second_states.shape[0] and first_rewards.size == second_rewards.size
    termination_match = (
        np.array_equal(np.asarray(first["terminated"], dtype=bool), np.asarray(second["terminated"], dtype=bool))
        and np.array_equal(np.asarray(first["truncated"], dtype=bool), np.asarray(second["truncated"], dtype=bool))
    )
    return BaseResult({
        "equal": bool(length_match and termination_match and first_divergence is None and max_reward_error <= atol),
        "length_match": bool(length_match),
        "termination_match": bool(termination_match),
        "max_state_error": max_state_error,
        "max_reward_error": max_reward_error,
        "first_divergence_index": first_divergence,
        "n_steps_first": int(first_rewards.size),
        "n_steps_second": int(second_rewards.size),
        "digest_first": first.digest() if hasattr(first, "digest") else None,
        "digest_second": second.digest() if hasattr(second, "digest") else None,
    })


def step_state(state, action, dt=0.1, damping=0.0):
    """Advance a simple second-order joint state with optional damping."""

    state = np.asarray(state, dtype=float).reshape(-1)
    action = np.asarray(action, dtype=float).reshape(-1)
    if state.size % 2 != 0:
        raise ValueError("state must contain position and velocity blocks")
    n = state.size // 2
    if action.size != n:
        raise ValueError("action dimension must match the number of joints")
    q = state[:n]
    qd = state[n:]
    qdd = action - damping * qd
    qd_next = qd + float(dt) * qdd
    q_next = q + float(dt) * qd_next
    return np.concatenate([q_next, qd_next])


def step_state_batch(states, actions, dt=0.1, damping=0.0):
    """Advance a batch of second-order joint states."""

    states = np.asarray(states, dtype=float)
    actions = np.asarray(actions, dtype=float)
    if states.ndim != 2 or actions.ndim != 2:
        raise ValueError("states and actions must be two-dimensional")
    if states.shape[0] != actions.shape[0] or states.shape[1] % 2 != 0:
        raise ValueError("states and actions must have matching batch dimensions")
    n_joints = states.shape[1] // 2
    if actions.shape[1] != n_joints:
        raise ValueError("action dimension must match the number of joints")
    if not np.all(np.isfinite(states)) or not np.all(np.isfinite(actions)):
        raise ValueError("states and actions must contain only finite values")
    q = states[:, :n_joints]
    qd = states[:, n_joints:]
    qdd = actions - float(damping) * qd
    qd_next = qd + float(dt) * qdd
    q_next = q + float(dt) * qd_next
    return np.concatenate([q_next, qd_next], axis=1)


class SimpleRobotSim:
    """Tiny deterministic simulator for serial robots."""

    def __init__(self, robot, state=None, dt=0.1, damping=0.0):
        self.robot = robot
        self.dt = float(dt)
        self.damping = float(damping)
        n = robot.n_joints
        if state is None:
            self.state = np.zeros(2 * n, dtype=float)
        else:
            self.state = np.asarray(state, dtype=float).reshape(-1)
        if self.state.size != 2 * n:
            raise ValueError("state must have shape (2 * n_joints,)")

    @property
    def q(self):
        n = self.robot.n_joints
        return self.state[:n]

    @property
    def qd(self):
        n = self.robot.n_joints
        return self.state[n:]

    def pose(self):
        return self.robot.fk(self.q)

    def step(self, action):
        self.state = step_state(self.state, action, dt=self.dt, damping=self.damping)
        return self.state

    def rollout(self, actions):
        actions = np.asarray(actions, dtype=float)
        if actions.ndim != 2 or actions.shape[1] != self.robot.n_joints:
            raise ValueError("actions must have shape (T, n_joints)")
        states = [self.state.copy()]
        poses = [self.pose()]
        for action in actions:
            self.step(action)
            states.append(self.state.copy())
            poses.append(self.pose())
        return np.asarray(states), poses

    def rollout_batch(self, actions, initial_states=None):
        """Roll out independent second-order episodes without Python loops."""

        actions = np.asarray(actions, dtype=float)
        if actions.ndim != 3 or actions.shape[2] != self.robot.n_joints:
            raise ValueError("actions must have shape (batch, time, n_joints)")
        if initial_states is None:
            states = np.zeros((actions.shape[0], 2 * self.robot.n_joints), dtype=float)
        else:
            states = np.asarray(initial_states, dtype=float).copy()
            expected = (actions.shape[0], 2 * self.robot.n_joints)
            if states.shape != expected:
                raise ValueError(f"initial_states must have shape {expected}")
        if not np.all(np.isfinite(actions)) or not np.all(np.isfinite(states)):
            raise ValueError("actions and initial_states must contain only finite values")
        history = [states.copy()]
        for action in np.moveaxis(actions, 1, 0):
            states = step_state_batch(states, action, dt=self.dt, damping=self.damping)
            history.append(states.copy())
        return np.stack(history, axis=1)

    def render(self, joint_values=None, ax=None, annotate=False):
        q = self.q if joint_values is None else np.asarray(joint_values, dtype=float).reshape(-1)
        points = self.robot.positions(q)
        return plot_chain(points[:, :2] if points.shape[1] >= 2 else points, ax=ax, annotate=annotate)

    def reset(self, state=None):
        n = self.robot.n_joints
        if state is None:
            self.state = np.zeros(2 * n, dtype=float)
        else:
            self.state = np.asarray(state, dtype=float).reshape(-1)
            if self.state.size != 2 * n:
                raise ValueError("state must have shape (2 * n_joints,)")
        return self.state


def track_joint_trajectory(
    robot,
    trajectory,
    *,
    gains=(4.0, 0.4),
    dt=0.1,
    damping=0.0,
    state=None,
):
    """Track joint targets with the shared deterministic PD controller."""

    trajectory = np.asarray(trajectory, dtype=float)
    if trajectory.ndim != 2 or trajectory.shape[1] != robot.n_joints:
        raise ValueError("trajectory must have shape (T, n_joints)")
    if not np.all(np.isfinite(trajectory)):
        raise ValueError("trajectory must contain only finite values")
    gains = np.asarray(gains, dtype=float).reshape(-1)
    if gains.shape != (2,) or not np.all(np.isfinite(gains)):
        raise ValueError("gains must contain finite proportional and derivative values")
    kp, kd = gains
    simulation = SimpleRobotSim(robot, state=state, dt=dt, damping=damping)
    states = [simulation.state.copy()]
    poses = [simulation.pose()]
    controls = []
    for target in trajectory:
        action = kp * (target - simulation.q) - kd * simulation.qd
        controls.append(action)
        simulation.step(action)
        states.append(simulation.state.copy())
        poses.append(simulation.pose())
    return np.asarray(states), poses, np.asarray(controls)


class RobotSimulation:
    """Small Gym-like environment for deterministic robot task simulation.

    The environment deliberately has no Gym dependency. ``reset`` returns
    ``(observation, info)`` and ``step`` returns
    ``(observation, reward, terminated, truncated, info)``.
    """

    def __init__(
        self,
        world,
        *,
        dt=0.05,
        damping=0.0,
        max_steps=1000,
        target_position=None,
        target_tolerance=0.05,
        grasp_distance=0.1,
        joint_limits=None,
        terminate_on_collision=True,
    ):
        if not hasattr(world, "robot") or not hasattr(world, "hit"):
            raise TypeError("world must expose robot and hit()")
        self.world = world
        self.robot = world.robot
        self.dt = float(dt)
        self.damping = float(damping)
        self.max_steps = int(max_steps)
        self.target_position = None if target_position is None else self._position(target_position, "target_position")
        self.target_tolerance = float(target_tolerance)
        self.grasp_distance = float(grasp_distance)
        configured_limits = self.robot.joint_limits if joint_limits is None else joint_limits
        from ..robotics.constraints import validate_joint_limits

        self.joint_limits = validate_joint_limits(configured_limits, self.robot.n_joints)
        self.terminate_on_collision = bool(terminate_on_collision)
        if self.dt <= 0.0 or not np.isfinite(self.dt):
            raise ValueError("dt must be positive and finite")
        if self.damping < 0.0 or not np.isfinite(self.damping):
            raise ValueError("damping must be non-negative and finite")
        if self.max_steps < 1:
            raise ValueError("max_steps must be positive")
        if self.target_tolerance <= 0.0 or not np.isfinite(self.target_tolerance):
            raise ValueError("target_tolerance must be positive and finite")
        if self.grasp_distance <= 0.0 or not np.isfinite(self.grasp_distance):
            raise ValueError("grasp_distance must be positive and finite")
        self.sim = SimpleRobotSim(self.robot, dt=self.dt, damping=self.damping)
        self.n_steps = 0
        self.time = 0.0
        self.gripper = 1.0
        self.rng = np.random.default_rng()

    @staticmethod
    def _position(value, name):
        position = np.asarray(value, dtype=float).reshape(-1)
        if position.size == 2:
            position = np.concatenate([position, [0.0]])
        if position.size != 3 or not np.all(np.isfinite(position)):
            raise ValueError(f"{name} must be a finite 2D or 3D position")
        return position

    def _parse_action(self, action):
        gripper = None
        if isinstance(action, Mapping):
            joint_action = action.get("joint", action.get("joints", action.get("action")))
            if joint_action is None:
                raise ValueError("action mapping must contain 'joint' or 'action'")
            gripper = action.get("gripper")
        else:
            values = np.asarray(action, dtype=float).reshape(-1)
            if values.size == self.robot.n_joints + 1:
                joint_action, gripper = values[:-1], values[-1]
            else:
                joint_action = values
        joint_action = np.asarray(joint_action, dtype=float).reshape(-1)
        if joint_action.size != self.robot.n_joints or not np.all(np.isfinite(joint_action)):
            raise ValueError(f"joint action must contain {self.robot.n_joints} finite values")
        if gripper is not None:
            gripper = float(gripper)
            if not np.isfinite(gripper):
                raise ValueError("gripper action must be finite")
        return joint_action, gripper

    def _tcp_position(self):
        return np.asarray(self.robot.fk(self.sim.q)[:3, 3], dtype=float)

    def _object_positions(self):
        objects = getattr(self.world, "objects", ())
        if not objects:
            return np.empty((0, 3), dtype=float)
        return np.stack([np.asarray(item.position, dtype=float) for item in objects])

    def observation(self):
        objects = getattr(self.world, "objects", ())
        return {
            "state": self.sim.state.copy(),
            "q": self.sim.q.copy(),
            "qd": self.sim.qd.copy(),
            "tcp_position": self._tcp_position(),
            "tcp_pose": self.robot.fk(self.sim.q),
            "gripper": float(self.gripper),
            "object_positions": self._object_positions(),
            "object_attached": np.asarray([item.attached for item in objects], dtype=bool),
        }

    def _info(self, *, event=None, collision=False, truncated=False):
        info = {
            "step": int(self.n_steps),
            "time": float(self.time),
            "collision": bool(collision),
            "joint_limit_violation": None,
            "attached_object": getattr(self.world, "attached_object_name", lambda: None)(),
        }
        if self.joint_limits is not None:
            from ..robotics.constraints import joint_limit_violation

            info["joint_limit_violation"] = float(joint_limit_violation(self.sim.q, self.joint_limits))
        if self.target_position is not None:
            distance = float(np.linalg.norm(self._tcp_position() - self.target_position))
            info["distance_to_target"] = distance
            info["success"] = bool(distance <= self.target_tolerance)
        else:
            info["success"] = False
        if event is not None:
            info["event"] = event
        if truncated:
            info["termination_reason"] = "max_steps"
        elif collision and self.terminate_on_collision:
            info["termination_reason"] = "collision"
        elif info["success"]:
            info["termination_reason"] = "target_reached"
        return info

    def reset(self, state=None, *, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.sim.reset(state)
        if hasattr(self.world, "reset_objects"):
            self.world.reset_objects()
        self.n_steps = 0
        self.time = 0.0
        self.gripper = 1.0
        return self.observation(), {"seed": seed, "step": 0, "time": 0.0}

    def snapshot(self):
        """Capture a portable episode snapshot for branching and replay."""

        objects = []
        for item in getattr(self.world, "objects", ()):
            objects.append({
                "name": item.name,
                "position": np.asarray(item.position, dtype=float).copy(),
                "attached": bool(item.attached),
                "attachment_offset": np.asarray(item._attachment_offset, dtype=float).copy(),
            })
        return {
            "state": self.sim.state.copy(),
            "n_steps": int(self.n_steps),
            "time": float(self.time),
            "gripper": float(self.gripper),
            "objects": objects,
        }

    def restore(self, snapshot):
        """Restore a snapshot produced by :meth:`snapshot`."""

        if not isinstance(snapshot, Mapping):
            raise TypeError("snapshot must be a mapping returned by snapshot()")
        state = np.asarray(snapshot.get("state"), dtype=float).reshape(-1)
        if state.shape != self.sim.state.shape or not np.all(np.isfinite(state)):
            raise ValueError("snapshot state has an invalid shape or non-finite values")
        n_steps = int(snapshot.get("n_steps", 0))
        time_value = float(snapshot.get("time", 0.0))
        gripper = float(snapshot.get("gripper", 1.0))
        if n_steps < 0 or time_value < 0.0 or not np.isfinite(time_value) or not np.isfinite(gripper):
            raise ValueError("snapshot timing and gripper values must be finite and non-negative")
        by_name = {item.name: item for item in getattr(self.world, "objects", ())}
        for record in snapshot.get("objects", ()):
            if record.get("name") not in by_name:
                raise ValueError(f"snapshot references unknown object {record.get('name')!r}")
            item = by_name[record["name"]]
            position = np.asarray(record.get("position"), dtype=float).reshape(-1)
            offset = np.asarray(record.get("attachment_offset", np.zeros(3)), dtype=float).reshape(-1)
            if position.shape != (3,) or offset.shape != (3,) or not np.all(np.isfinite(position)) or not np.all(np.isfinite(offset)):
                raise ValueError("snapshot object positions must be finite 3-vectors")
            item.position = position.copy()
            item.attached = bool(record.get("attached", False))
            item._attachment_offset = offset.copy()
        self.sim.reset(state)
        self.n_steps = n_steps
        self.time = time_value
        self.gripper = gripper
        return self.observation()

    def step(self, action):
        joint_action, gripper = self._parse_action(action)
        previous_distance = None
        if self.target_position is not None:
            previous_distance = float(np.linalg.norm(self._tcp_position() - self.target_position))
        previous_gripper = self.gripper
        if gripper is not None:
            self.gripper = gripper
        self.sim.step(joint_action)
        tcp_position = self._tcp_position()
        event = None
        if gripper is not None and previous_gripper > 0.5 >= self.gripper:
            if hasattr(self.world, "grasp_object"):
                event = self.world.grasp_object(tcp_position, self.grasp_distance)
        elif gripper is not None and previous_gripper <= 0.5 < self.gripper:
            if hasattr(self.world, "release_object"):
                event = self.world.release_object()
        if hasattr(self.world, "sync_attached_objects"):
            self.world.sync_attached_objects(tcp_position)
        collision = bool(self.world.hit(self.sim.q))
        self.n_steps += 1
        self.time += self.dt
        info = self._info(event=event, collision=collision)
        current_distance = info.get("distance_to_target")
        reward = -0.001 * float(np.dot(joint_action, joint_action))
        if previous_distance is not None and current_distance is not None:
            reward += previous_distance - current_distance
        terminated = bool(info["success"] or (collision and self.terminate_on_collision))
        truncated = bool(self.n_steps >= self.max_steps and not terminated)
        if truncated:
            info["termination_reason"] = "max_steps"
        return self.observation(), float(reward), terminated, truncated, info

    def rollout(self, actions, *, reset=True, seed=None):
        """Run one episode and return arrays suitable for analysis."""

        actions = np.asarray(actions, dtype=float)
        if actions.ndim != 2:
            raise ValueError("actions must have shape (time, action_dim)")
        if reset:
            observation, reset_info = self.reset(seed=seed)
        else:
            observation, reset_info = self.observation(), None
        observations = [observation]
        rewards = []
        terminated = []
        truncated = []
        infos = []
        for action in actions:
            observation, reward, done, cutoff, info = self.step(action)
            observations.append(observation)
            rewards.append(reward)
            terminated.append(done)
            truncated.append(cutoff)
            infos.append(info)
            if done or cutoff:
                break
        return SimulationTrace({
            "actions": actions.copy(),
            "observations": observations,
            "rewards": np.asarray(rewards, dtype=float),
            "terminated": np.asarray(terminated, dtype=bool),
            "truncated": np.asarray(truncated, dtype=bool),
            "infos": infos,
            "reset_info": reset_info,
        })
