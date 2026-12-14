# Spatial URDF robotics

`URDFRobotModel` provides a general serial-chain kinematics path for spatial
robots. It preserves URDF joint origins and arbitrary joint axes instead of
reducing the model to the legacy axis-aligned DH conversion.

Use this class for native URDF work. `RobotModel.from_urdf()` is the legacy
URDF-to-DH compatibility path and may not represent arbitrary axes or joint
origins identically; the two constructors are therefore not interchangeable.
Unsupported URDF elements such as `<mimic>`, `<safety_controller>`, and
`<visual>` are ignored rather than used for kinematics or collision geometry;
the parser emits a `UserWarning` when these elements are present.

```python
from mastermlx.robotics import URDFRobotModel

robot = URDFRobotModel.from_urdf(
    xml_text,
    base_link="base_link",
    tip_link="tool0",
)

q = robot.default_joint_values()
pose = robot.fk(q)
jacobian = robot.jacobian(q)
q_target = robot.inverse_kinematics(target_pose, joint_values=q)
```

Supported serial-chain joints are:

- `fixed`
- `revolute`
- `continuous`
- `prismatic`

The model supports non-zero joint-origin RPY, arbitrary joint axes, batches of
FK/Jacobian evaluations, differential IK, position IK, and full-pose IK. It
also exposes the same core collision, dynamics, planning, and workcell
contracts as `RobotModel`.

## Spatial collision and occupancy maps

The same spatial chain can be checked against 3D analytic obstacles or a
voxelized point cloud. `VoxelOccupancyGrid` is NumPy-only and uses `(x, y, z)`
voxel indices:

```python
from mastermlx.robotics import VoxelOccupancyGrid

occupancy = VoxelOccupancyGrid.from_point_cloud(
    point_cloud,
    bounds=([-1, -1, -0.2], [1, 1, 1.5]),
    resolution=0.05,
)
safe = robot.path_collision_free(
    joint_path,
    obstacles,
    occupancy_grid=occupancy,
    interpolation_step=0.05,
)
report = robot.path_collision_summary(
    joint_path, obstacles, occupancy_grid=occupancy
)
```

The map supports world/grid coordinate conversion, marking and clearing
occupied voxels, point queries, conservative radius checks, and polyline
checks. Points outside the map are treated as free for collision queries and
ignored when voxelizing a point cloud.

## URDF collision geometry and sampling planners

URDF links may contain collision boxes, spheres, cylinders, or OBJ/STL meshes.
Pass `resource_dir` when mesh filenames are relative:

```python
robot = URDFRobotModel.from_urdf(
    xml_text,
    resource_dir="path/to/meshes",
)
meshes = robot.collision_meshes(q)
report = robot.collision_report(q, obstacles)
```

Spatial models also expose the existing NumPy RRT and RRT* planners:

```python
path = robot.plan_joint_path(
    q_start,
    q_goal,
    bounds=joint_bounds,
    planner="rrt_star",
    obstacles=obstacles,
    random_state=0,
)
```

The planner checks every interpolated edge against analytic obstacles and the
optional occupancy grid, then performs a final safety check before returning.

Self-collision checking is available as an explicit workcell policy. Adjacent
links are excluded automatically; robot-specific overlapping pairs can be
listed in `self_collision_exclusions`:

```python
workcell = RobotWorkcell(
    robot,
    self_collision_exclusions=((0, 3),),
)
report = workcell.validate_trajectory(
    trajectory,
    check_self_collision=True,
    raise_on_failure=True,
)
```

The same policy can be passed to `plan_joint_path()`, `plan_motion()`, and
Cartesian task planning so sampled planner edges and the final execution gate
use the same self-collision rule.

## Spatial dynamics and constrained trajectories

URDF `<inertial>` blocks are parsed into `LinkInertia` values. Once every child
link has mass properties, the model exposes:

```python
mass = robot.mass_matrix(q)
gravity = robot.gravity_forces(q)
torque = robot.inverse_dynamics(q, qd, qdd)
acceleration = robot.forward_dynamics(q, qd, torque)
command = robot.computed_torque_control(q, qd, q_target, torque_limits=limits)
```

For fixed-base serial URDF chains, the NumPy backend builds spatial
inertias in each child link frame, including fixed links. Revolute and
continuous joints contribute torques in N·m and prismatic joints contribute
forces in N. Supply gravity in world coordinates. The dynamics use the
inertial properties of the links. A tool transform alone adds no mass.

| Method | NumPy algorithm | Cost for n links |
| --- | --- | --- |
| `inverse_dynamics` | Recursive Newton–Euler (RNEA) | O(n) |
| `mass_matrix` | Composite rigid body (CRBA) | O(n²) |
| `forward_dynamics` | Articulated body (ABA) | O(n) |

Both single and batched forward dynamics use ABA on NumPy. An articulated
joint with a non-positive effective inertia raises `numpy.linalg.LinAlgError`.
The compiled backend retains its mass matrix and dense forward solve.
Both backends evaluate Coriolis and centrifugal terms with zero gravity and
zero acceleration in RNEA. No position perturbations are needed, even at
a joint limit. The existing `epsilon` argument is still checked for a
positive finite value for API compatibility. It no longer sets a difference
step. Rebuild any older local extension to pick up the C++ change.

See the [two-link torque comparison](../examples/robotics/recursive_dynamics_demo.py)
for inverse dynamics and acceleration recovery at two motion durations.

Path optimization can also return a directly sampled, limit-aware trajectory:

```python
result = optimize_joint_path(
    path,
    velocity_limits=velocity_limits,
    acceleration_limits=acceleration_limits,
    jerk_limits=jerk_limits,
)
trajectory = result["trajectory"]
```

The trajectory is quintic-retimed and stores position, velocity,
acceleration, jerk, durations, and the configured limits.

## Design boundary

The current implementation intentionally rejects branching chains (even when
`tip_link` is supplied) and URDF `floating`, `planar`, and `spherical` joints.
Visual materials, transmissions, and hardware-specific execution adapters
remain outside the current scope.

## Joint-path optimization

For an existing collision-free joint path, the robotics package also provides
`optimize_joint_path()`. It keeps the endpoints fixed, reduces path curvature,
projects intermediate waypoints into joint limits, and accepts an optional
cost for the complete path:

```python
from mastermlx.robotics import optimize_joint_path

result = optimize_joint_path(
    path,
    smoothness=1.0,
    reference_weight=0.2,
    joint_limits=limits,
)
optimized_path = result["path"]
```

`RobotWorkcell.optimize_joint_path()` supplies a clearance barrier based on
the workcell obstacles and returns `collision_free`, `minimum_clearance`, and
the detailed collision summary. `RobotWorkcell.plan_motion()` can run this
step with `optimize_path=True`; it refuses to execute an optimized path that
does not pass the final collision check.

`RobotWorkcell` accepts both `RobotModel` and `URDFRobotModel`. A spatial URDF
without an explicit world gets a three-dimensional obstacle world automatically:

```python
from mastermlx.robotics import RobotWorkcell

workcell = RobotWorkcell(robot, occupancy_grid=occupancy)
workcell.world.add_sphere((0.5, 0.0, 0.2), 0.1)
result = workcell.plan_motion(q_start, q_goal, bounds=joint_bounds)
gate = workcell.validate_trajectory(result["trajectory"])
assert gate["execution_ready"]
```

The validation gate checks joint limits, interpolated collision clearance,
trajectory motion limits, timestamps, and optional singularity policy. Planning
workflows call the gate before returning an execution-ready result.

## Closed-loop tracking

`RobotWorkcell.simulate_tracking()` keeps PD tracking as the default and can
run the same virtual second-order joint simulator with the existing linear MPC
controller:

```python
tracking = workcell.simulate_tracking(
    trajectory,
    controller="mpc",
    control_limits=5.0,
)
```

The result contains the controller name, simulated states, controls, poses,
and per-step joint error. MPC control limits are expanded across the complete
prediction horizon before solving the box-constrained quadratic problem.

## Differential inverse kinematics

Both `RobotModel` and `URDFRobotModel` map desired end-effector velocities
to joint rates. The default result remains a NumPy array. For a 3D linear
task use `translational=True`. Otherwise supply six world-frame components
in linear XYZ (m/s), angular XYZ (rad/s) order.

```python
from mastermlx.robotics import DHLink, RobotModel

robot = RobotModel.from_dh([DHLink(a=1, alpha=0, d=0, theta=0) for _ in range(2)])
report = robot.differential_ik(
    [0, 0], [0.2, 0.1, 0], translational=True, damping=0,
    velocity_limits=[0.5, 0.5], return_report=True,
)
print(report.joint_velocity)     # [0.04, 0.02] rad/s
print(report.achieved_velocity)  # [0, 0.1, 0] m/s
print(report.residual_norm)      # 0.2 m/s
```

The straight arm can move tangentially but cannot generate the requested
outward velocity. At zero damping the solver returns the minimum-norm
least-squares solution via a numerical pseudoinverse. Positive damping
(default 1e-4) attenuates small singular directions using the gain
σ / (σ² + damping²). The zero-damping cutoff uses machine precision.
The diagnostic `singular` flag uses the more conservative rank threshold
of `kinematic_metrics` (1e-8 times the larger of 1 and the largest singular
value). Rank is relative to the smaller Jacobian dimension. Check
`residual_norm` for unreachable requests even if the rank is full.
For six-component tasks the residual is an unweighted Euclidean norm
combining linear and angular components.

An optional positive scalar or vector of joint speed limits (rad/s for
revolute joints and m/s for prismatic joints) uniformly scales joint rates
to preserve the achieved twist direction. The report includes
`velocity_scale`, `limited`, and the singularity metrics. By default the solver
only limits rates. Supply `time_step` to enforce one-step position bounds.

For `differential_ik_batch`, pass joint positions of shape (N, joints) and
velocities of shape (N, 3) or (N, 6). Each row is solved and scaled
independently with the same limits. See the
[two-link sweep](../examples/robotics/differential_ik_demo.py).

## Redundant posture control

A redundant arm can change its joint configuration while maintaining the
requested tip velocity. Use a positive `posture_gain` in inverse seconds
to bias the posture toward the midpoint of each configured joint range.
To select another posture, pass a finite `posture_target` of shape (joints,)
or, for a batch, (N, joints). A model without complete position limits
requires an explicit target. The default gain of zero disables this feature.

```python
import numpy as np
from mastermlx.robotics import DHLink, RobotModel

arm = RobotModel.from_dh(
    [DHLink(a=1, alpha=0, d=0, theta=0) for _ in range(3)],
    joint_limits=[[-2, 2]] * 3,
)
q = np.array([1.9, -1.2, 0.8])
dt = 0.005
report = arm.differential_ik(
    q, [0, 0, 0], translational=True, posture_gain=1.0,
    velocity_limits=1.0, time_step=dt, return_report=True,
)
q_next = q + dt * report.joint_velocity
print(report.nullity, report.nullspace_velocity, report.achieved_velocity)
```

The solver scales the primary velocity first. It then projects the posture
command onto the numerical null space of the task Jacobian, independently
of primary damping, and scales this additional motion to fit the remaining
rate budget. A full-column-rank task has no secondary motion. The report
fields `velocity_scale` and `limited` refer to the primary motion. With
posture control enabled, `nullspace_scale` and `nullspace_velocity` describe
the secondary motion after scaling. `nullity` uses the pseudoinverse cutoff,
so it may differ from the joint count minus the diagnostic rank near a
singularity.

Centering is a preference and can bring individual joints closer to a bound.
With finite joint limits, `time_step` restricts the next explicit Euler step
to those limits. Recompute at each step using the same time interval.
This scaling strategy can stop the primary motion at a bound even if another
joint allocation could achieve it. It does not account for acceleration,
collisions, dynamics or tracking lag. Finite integration also introduces tip
drift. The [closed-loop demo](../examples/robotics/nullspace_demo.py) applies
position feedback to correct that drift.
