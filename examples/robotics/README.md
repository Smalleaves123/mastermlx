# Robotics Examples

This folder contains copy-and-run robotics and simulation demos for
`mastermlx.robotics` and `mastermlx.sim`.

Run the examples from the repository root so
relative URDF and output paths resolve consistently.

The core pattern is model/state input, an explicit planner or controller call,
and a structured result/report. Kinematics use joint vectors with shape
`(n_joints,)`; trajectories use `(n_steps, n_joints)`. Spatial APIs use 4x4
homogeneous poses unless their docstring states otherwise.

## Differential IK near full extension

Run `python -m examples.robotics.differential_ik_demo` from the repository
root with Matplotlib installed. The [demo](differential_ik_demo.py) writes
`examples/outputs/robotics/differential_ik.png`. It evaluates independent
configurations of two 1 m links with shoulder angle −θ/2 and elbow angle θ.
The tip lies at x = 2 cos(θ/2), so the magnitude of its outward speed is
sin(θ/2) times the absolute elbow rate for 0° ≤ θ ≤ 90°. A 0.50 rad/s joint
limit permits 0.10 m/s only at angles of about 23.1° and above. At full
extension, the velocity Jacobian has no outward direction.

See [solver options and report fields](../../docs/robotics_3d.md#differential-inverse-kinematics).

## Redundant posture control

Run `python -m examples.robotics.nullspace_demo` from the repository root
with Matplotlib installed. The [demo](nullspace_demo.py) holds the tip of
a three-link arm at a fixed position and moves the joints toward midrange.
The plot at `examples/outputs/robotics/nullspace.png` shows the nearest
joint limit and tip error over four seconds. Only tip position is controlled.
Orientation is free to change. See [task priorities](../../docs/robotics_3d.md#redundant-posture-control).

## Inverse and forward dynamics

Run `python -m examples.robotics.recursive_dynamics_demo` with Matplotlib
installed. The [example](recursive_dynamics_demo.py) moves a two-link
URDF arm along the same quintic joint path in two seconds and one second.
It recovers the commanded accelerations from the torques and saves
`examples/outputs/robotics/recursive_dynamics.png`. At equal fractional
times the gravity term is unchanged. Joint rates double, so both the
quadratic velocity term and the acceleration term quadruple. The model
assumes rigid links without friction, actuator saturation or external loads.

## Cartesian tracking under gravity

Run `python -m examples.robotics.operational_space_demo` with Matplotlib
installed. The [demo](operational_space_demo.py) compares identical feedback
gains with and without reference velocity and acceleration. The two-link
arm follows a 0.20 m radius circle in four seconds with 5 ms integration
steps. The output at `examples/outputs/robotics/operational_space.png`
marks both tip positions halfway through the motion to show timing error.
The simulation uses exact state feedback and matching rigid-body models.
No friction, sensor noise or torque saturation is simulated.

## Intended demos

- forward and inverse kinematics on a small serial arm
- joint-space trajectory planning and tracking
- URDF-based model construction
- spatial URDF kinematics with arbitrary joint axes and full-pose IK
- spatial collision checks against analytic obstacles and point-cloud voxels
- URDF collision geometry and spatial RRT/RRT* planning
- planar pose estimation with `PlanarPoseEKF`
- the higher-level `RobotExperiment` workflow
- the standard `RobotSimulation` environment loop
- lightweight object grasp, transport, and release
- batch rollout speed and parity comparison
- reproducible batch task experiments, offline metrics, and JSON/NPZ artifacts

## Good example stories

- a minimal serial-arm planning loop
- a trajectory report that summarizes joint motion and end-effector travel
- a small pose-estimation update loop for planar navigation
- a workcell motion-planning loop with obstacle clearance, retiming, tracking, and safety reports
- a closed-loop controller moving a TCP to a target inside a simulated world
- a pick-and-place task with object attachment state

## Demo link

## Run order

```bash
python examples/robotics/00_quickstart.py
python examples/robotics/workcell_planning_demo.py
python examples/robotics/simulation_loop_demo.py
python examples/robotics/pick_place_simulation.py
python examples/robotics/batch_rollout_demo.py
python examples/robotics/batch_experiment_demo.py
python examples/robotics/inspection_simulation.py
python examples/robotics/active_inspection_planning.py
```

The high-level workflow demo lives in [`experiment_demo.py`](experiment_demo.py).
The workcell planning workflow lives in [`workcell_planning_demo.py`](workcell_planning_demo.py).
The standard simulation loop lives in [`simulation_loop_demo.py`](simulation_loop_demo.py).
The seeded batch experiment lives in [`batch_experiment_demo.py`](batch_experiment_demo.py)
and uses the current checkout's unreleased simulation APIs. Add `--output simulation_run`
to save metrics, packed numerical trajectories, and replayable episode traces.
The inspection workflow lives in [`inspection_simulation.py`](inspection_simulation.py).
The active view-selection workflow lives in [`active_inspection_planning.py`](active_inspection_planning.py).
Plots are written to `examples/outputs/robotics/`.
The general spatial URDF API is documented in
[`docs/robotics_3d.md`](../../docs/robotics_3d.md).
The simulation contract is documented in
[`docs/robotics_simulation.md`](../../docs/robotics_simulation.md).
The task-oriented [`0.1.15 API guide`](../API_REFERENCE.md#robotics-planning-control-and-simulation)
links the robotics, planning, control, and simulation surfaces.

## Six-axis pose tracking

Run `python -m examples.robotics.pose_tracking_demo` with Matplotlib installed.
The [example](pose_tracking_demo.py) builds a six-revolute-joint URDF arm
and tracks a fixed tool pose for two seconds with gravity enabled. The
plot at `examples/outputs/robotics/pose_tracking.png` shows the arm in its
initial and final configurations, tool coordinate axes, and separate
position and angular errors. The simulation assumes exact state feedback,
matching inertias and unrestricted torque. It omits sensor noise, friction,
joint stops and collisions. Its numerical error describes this ideal model.

## Compliant surface contact

Run `python -m examples.robotics.contact_demo` with Matplotlib installed.
The [example](contact_demo.py) uses the same two-link arm and nominal approach
to compare fixed position tracking, Cartesian admittance and hybrid
force/position control against a horizontal surface at Y = 0. Admittance
lets the target move up by at most 40 mm in response to load; the hybrid
controller tracks tangent position and holds a 5 N normal load after contact.
The reported steady force is averaged from 2 to 3 seconds. Inspect
`examples/outputs/robotics/contact.png` for the force and tool-height traces. See the
[model assumptions](../../docs/control.md#contact-and-cartesian-admittance).
