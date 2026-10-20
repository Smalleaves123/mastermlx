# Robot Simulation

`mastermlx.sim` provides a dependency-free simulation layer for controller,
planning, and reinforcement-learning experiments. It intentionally keeps the
core deterministic and NumPy-first; external physics engines can be added as
adapters without changing the robot model or workcell APIs.

## Standard environment loop

`RobotSimulation` follows a small Gym-like contract without requiring Gym:

The runnable examples are:

- `examples/robotics/simulation_loop_demo.py` for target tracking
- `examples/robotics/pick_place_simulation.py` for attachment state
- `examples/robotics/batch_rollout_demo.py` for vectorized dynamics
- `examples/robotics/inspection_simulation.py` for coverage and scan timing

```python
from mastermlx.sim import RobotSimulation, SimpleWorld

world = SimpleWorld(robot)
world.add_object("part", [2.0, 0.0, 0.0])
env = RobotSimulation(world, max_steps=500)

observation, info = env.reset(seed=0)
for _ in range(500):
    observation, reward, terminated, truncated, info = env.step(
        {"joint": [0.0, 0.0], "gripper": 1.0}
    )
    if terminated or truncated:
        break
```

The observation mapping contains joint state, TCP pose, gripper value, object
positions, and attachment flags. Joint actions are accelerations. A mapping
may include a scalar `gripper` command; values at or below `0.5` close the
gripper and values above `0.5` open it.

`rollout()` returns a `SimulationTrace`, which is still mapping-compatible but
also records the actions and exposes `n_steps`, `total_reward`,
`termination_reason`, and `digest()`. The digest is useful for deterministic
algorithm regression tests:

```python
trace = env.rollout(actions, seed=0)
assert trace.digest() == env.rollout(actions, seed=0).digest()
```

Traces can be persisted and replayed without a physics-engine dependency:

```python
trace.save_json("episode.json")
loaded = type(trace).load_json("episode.json")
loaded.replay(env, seed=0, strict=True)
```

Replay resets to the trace's recorded initial joint state. When no seed is
supplied, it uses the recorded reset seed. The environment must have matching
scenario geometry and resettable object configuration; traces of a resumed
episode with custom attachment state should instead restore a saved snapshot
and run `env.rollout(trace.actions, reset=False)`.

For branching experiments, capture and restore the complete episode state:

```python
snapshot = env.snapshot()
env.step(action_a)
env.restore(snapshot)
env.step(action_b)
```

Two traces can be compared without manually aligning their observations:

```python
from mastermlx.sim import compare_simulation_traces

report = compare_simulation_traces(reference, candidate)
print(report.max_state_error, report.first_divergence_index)
```

For quick local inspection, plotting is available without making Matplotlib a
core import dependency:

```python
trace.plot(state_labels=["q1", "q2", "qd1", "qd2"])
trace.plot_comparison(candidate)
```

## Movable objects

`SimpleWorld.add_object()` creates a small task-level object. Closing near a
graspable object attaches it to the TCP, and opening releases it. The object
state is intentionally lightweight: it models attachment and TCP-relative
motion, not rigid-body contact dynamics.

## Batched dynamics

`SimpleRobotSim.rollout_batch()` and `step_state_batch()` evaluate independent
second-order episodes with NumPy batch operations. Run
`python benchmarks/bench_sim.py` to measure the local batch speedup and parity
against the existing single-episode rollout.

## Batched task episodes

For parameter sweeps and controller evaluation, `RobotSimulationBatch` builds
one isolated environment per episode from a reusable `Scenario`. The action
tensor has shape `(n_envs, time, n_joints)` and each episode receives a
deterministic seed (`seed + episode_index`). An optional last action component
commands the gripper. Configured initial states are preserved on every reset:

```python
import numpy as np

from mastermlx.sim import RobotSimulationBatch, Scenario

scenario = Scenario.from_config({
    "robot": {"links": [
        {"a": 1.0, "alpha": 0.0, "d": 0.0, "theta": 0.0},
        {"a": 1.0, "alpha": 0.0, "d": 0.0, "theta": 0.0},
    ]},
    "sim": {"dt": 0.1, "max_steps": 100},
})
batch = RobotSimulationBatch(scenario, n_envs=32)
result = batch.rollout(np.zeros((32, 20, 2)), seed=123)
print(result.n_episodes, result.mean_return, result.success_rate)
```

`BatchSimulationResult` keeps the individual `SimulationTrace` objects in
`result.traces` and also exposes vector-shaped `returns`, `lengths`,
`success`, and `termination_reasons` fields. The current implementation
prioritizes deterministic experiment semantics and independent environments;
the same interface can later be backed by a vectorized or compiled stepping
kernel.

## Experiment metrics and artifacts

`SimulationMetrics` can evaluate individual or multiple traces. Convenience
methods are available directly on trace and batch results:

```python
episode_metrics = result.traces[0].metrics()
batch_metrics = result.metrics(worlds=[env.world for env in batch.environments])
print(batch_metrics.success_rate, batch_metrics.collision_rate)
print(batch_metrics.mean_control_effort, batch_metrics.minimum_clearance)

# Compare each post-step joint position against a requested joint target.
tracking = result.traces[0].metrics(joint_targets=np.zeros((20, 2)))
print(tracking.joint_tracking_rmse)

artifacts = result.export("simulation_run")
print(artifacts.summary, artifacts.trajectories, artifacts.traces)
```

The metrics include return statistics, episode lengths, success/collision/
truncation rates, joint-limit violation frequency, target distance RMSE,
control effort, and termination-reason counts. `collision_rate` counts episodes
with any collision; `collision_step_rate` counts collision steps. Control
effort is `sum(joint_acceleration ** 2) * dt`, excluding the gripper and any
unexecuted actions. It is a control-cost proxy, not mechanical energy.
`dt` is inferred from standard trace timing or can be supplied explicitly.
Missing target, timing, or clearance measurements are `None`, not zero.

Clearance queries are optional and offline, so they do not add geometry work
to each simulation step. A supplied world must match the trace geometry;
clearance includes the initial state but is sampled only at recorded states,
not continuously along the motion. Empty-obstacle worlds have infinite
clearance (serialized as JSON `null`).

`export()` creates a compact `summary.json`, a compressed `trajectories.npz`,
and one replayable JSON trace per episode. Existing target files are rejected
unless `overwrite=True` is explicit. `save_summary_json()` and `save_npz()`
are available separately. NPZ uses numeric arrays only and supports
`np.load(path, allow_pickle=False)`. Variable-length episodes are packed
without padding: `step_offsets` index executed actions/rewards/termination
flags, and `observation_offsets` index states including initial observations.
Per-episode JSON retains the complete trace and requested action sequence.

Run `python examples/robotics/batch_experiment_demo.py` for a complete seeded
experiment, or add `--output simulation_run` to export its artifacts.
