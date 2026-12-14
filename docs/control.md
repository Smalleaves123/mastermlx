# Control module

`mastermlx.control` keeps Python APIs and NumPy fallbacks while using compiled
kernels for workloads that do not require Python callbacks.

## Linear rollout

```python
from mastermlx.control import rollout_linear_dynamics

states = rollout_linear_dynamics(A, B, x0, controls)
```

This path uses `mastermlx.control._control_cpp` when the backend is `auto` and
falls back to the same recurrence in NumPy when the extension is unavailable.
Use `control_backend_report()` to inspect the active capability.

## Linear MPC constraints

`LinearMPC(..., u_bounds=(lower, upper))` solves the finite-horizon condensed
quadratic problem with projected-gradient iterations. Bounds can be scalars or
vectors with one value per control channel. A state reference can be a single
vector or a full `(horizon + 1, state_dim)` trajectory.

The controller exposes `qp_converged_` and `last_qp_iterations_` for runtime
diagnostics. Call `reset()` when starting a new episode to clear the warm-start
sequence.

With the `auto` backend, condensed prediction matrices use the C++ control
kernel. Projected-gradient iterations use C++ for decision vectors up to 128
elements; larger problems stay on the NumPy path so matrix-vector products can
use the installed BLAS implementation. Both routes preserve convergence and
iteration diagnostics.

The unconstrained case continues to use finite-horizon LQR feedback. Clipping
is not used as a substitute for constrained optimization when `u_bounds` are
provided.

## Hardware-neutral joint controllers

`Controller` defines the small execution contract used by offline workflows:

```python
from mastermlx.control import JointPDController

controller = JointPDController(
    n_joints=2,
    kp=2.0,
    kd=0.1,
    output_limits=(-1.0, 1.0),
)
controller.reset()
command = controller.update(reference, state, dt=0.05)
status = controller.status()
```

`reference` is a joint-position vector and `state` is the concatenation of
joint positions and velocities. The status mapping contains step count,
command saturation, and the last command, so an application can decide how to
handle faults or limits without depending on a transport layer.

`JointMPCController` provides the same interface and reports QP convergence
diagnostics. `ComputedTorqueController` produces torque commands using the
robot's DH or URDF dynamics. These classes have no ROS2, message-bus, or
hardware-driver dependency; a device adapter can consume the returned NumPy
command while NumPy remains the fallback implementation for the library's
accelerated paths.

`RobotWorkcell.simulate_tracking()` accepts the legacy strings `"pd"`,
`"mpc"`, and `"computed_torque"`, or an object implementing the controller
contract. Tracking results include `controller_status`. Computed-torque
commands are passed through the robot's forward dynamics in the simulator;
PD and MPC commands use the virtual second-order acceleration model.

## Operational-space position control

By default, `OperationalSpaceController` accepts a world-frame XYZ target or the translation
of a 4×4 pose. The controller leaves orientation free. Both DH and fixed-base
serial URDF models need link inertias and a positive definite joint mass
matrix. State can be a `RobotState` or the concatenation of q and qd.

```python
from mastermlx.control import OperationalSpaceController

controller = OperationalSpaceController(
    robot, kp=36, kd=12, damping=1e-4, gravity=(0, 0, -9.81),
)
torque = controller.update(
    target_xyz, state, dt=0.005, velocity=target_velocity, acceleration=target_acceleration,
)
print(controller.status())
```

Velocity in m/s and acceleration in m/s² default to zero. The controller
adds proportional position and derivative velocity feedback to the desired
linear acceleration, then subtracts the analytic J̇ q̇ term. It solves the
remaining acceleration task by SVD in inertia-weighted coordinates. With
zero damping, this gives the minimum mass-weighted joint acceleration among
least-squares solutions. The final torque also compensates gravity and
Coriolis and centrifugal forces. Positive damping attenuates small singular
directions. Unreachable targets and output clipping can cause tracking error.

Optional `output_limits=(lower, upper)` bounds the final joint command in
N·m or N. Check `status().saturated`, `status().task_rank` and
`status().position_error_norm` for clipping, numerical rank and the last
pre-command position error in metres.

For position-only references, use
`workcell.simulate_tracking(trajectory, controller="operational_space", gains=(36, 12))`.
The workcell uses its own gains for string selectors. Pass a configured
controller instance to customize gravity or damping. Explicit pose translations
are linearly sampled at simulation times. Without poses the workcell evaluates
forward kinematics on the resampled joint path. The returned `position_error`
contains actual minus target XYZ after each simulation step. For moving
references with feedforward, call `update` directly as in the
[circle tracking example](../examples/robotics/operational_space_demo.py).

## Six-axis pose control

Set `task="pose"` to track both the translation and the orientation of a
rigid 4×4 tool transform. The default `task="position"` leaves orientation
free. A pose target must have a proper rotation and bottom row [0, 0, 0, 1].

```python
from mastermlx import OperationalSpaceController, RobotWorkcell

controller = OperationalSpaceController(
    robot, task="pose", kp=100, kd=20, orientation_scale=0.3, damping=0.001,
)
result = RobotWorkcell(robot).simulate_tracking(
    trajectory, controller=controller, state=initial_state, dt=0.005,
)
print(result.position_error[-1], result.orientation_error_rad[-1])
```

The workcell also accepts `controller="operational_pose"` with its own
`gains`. For timestamped pose waypoints, translation is linearly interpolated
and orientation follows quaternion SLERP. To request a rotation longer than
a half turn, insert intermediate waypoints. At exactly π the rotation axis
has two equivalent signs.

When calling `update` directly, supply optional world-frame velocity and
acceleration as six components ordered linear XYZ then angular XYZ. Angular
rates are in rad/s and angular accelerations in rad/s². These are physical
angular velocities and accelerations, not derivatives of Euler angles.
Gains are scalar or six-component. The controller uses the shortest rotation
vector of the target rotation times the current rotation transpose and
compensates both linear and angular Jacobian velocity bias.

The positive `orientation_scale` in metres per radian weights angular rows
of the least-squares problem. Larger values prioritize orientation when
damping or insufficient degrees of freedom prevent exact tracking.
Controller status reports pre-command error magnitudes. Workcell results
report the post-step position difference in metres and rotation angle in
radians. See the [six-axis URDF example](../examples/robotics/pose_tracking_demo.py).
