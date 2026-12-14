import numpy as np
import pytest

from mastermlx import OperationalSpaceController
from mastermlx.control import ComputedTorqueController
from mastermlx.robotics import LinkInertia, RobotModel, RobotWorkcell, URDFRobotModel


def arm(n=2):
    return RobotModel.from_dh(
        [dict(a=1., alpha=0., d=0., theta=0.) for _ in range(n)],
        link_inertias=[LinkInertia(mass=1, center_of_mass=(-.5, 0, 0), inertia=(.01, .1, .1))] * n,
    )


def test_tracking_acceleration_and_dynamic_minimum_norm():
    robot = arm(3)
    q = np.array([.7, -.45, .35])
    qd = np.array([.5, -.7, .4])
    ctrl = OperationalSpaceController(robot, kp=5, kd=2, gravity=(0, -9.81, 0), damping=0)
    target = robot.fk(q)[:3, 3] + [.04, .02, 0]
    velocity, acceleration = np.array([.3, -.2, 0]), np.array([.1, .2, 0])
    effort = ctrl.update(target, np.r_[q, qd], .01, velocity=velocity, acceleration=acceleration)
    qdd = robot.forward_dynamics_batch(q[None], qd[None], effort[None], gravity=ctrl.gravity, include_coriolis=True)[0]
    j = robot.jacobian(q)[:3]
    eps = 1e-5
    dj = (robot.jacobian(q + eps * qd) - robot.jacobian(q - eps * qd))[:3] / (2 * eps)
    expected = 5 * (target - robot.fk(q)[:3, 3]) + 2 * (velocity - j @ qd) + acceleration
    np.testing.assert_allclose(j @ qdd + dj @ qd, expected, atol=1e-9)
    # Inertia-weighted acceleration is orthogonal to the redundant joint direction.
    null = np.linalg.svd(j)[2][-1]
    assert null @ robot.mass_matrix(q) @ qdd == pytest.approx(0, abs=1e-10)
    assert ctrl.status().task_rank == 2


def test_unreachable_direction_and_clipping():
    robot = arm()
    ctrl = OperationalSpaceController(robot, damping=0, output_limits=(-.1, .1))
    np.testing.assert_allclose(ctrl.update([3, 0, 0], np.zeros(4), .01), 0, atol=1e-12)
    assert ctrl.status().task_rank == 1
    torque = ctrl.update([2, 1, 0], np.zeros(4), .01)
    assert np.max(abs(torque)) == pytest.approx(.1)
    assert ctrl.status().saturated
    ctrl.reset()
    assert ctrl.status().steps == 0 and ctrl.status().task_rank is None


def test_workcell_tracks_pose_with_different_sample_period():
    robot = arm()
    q = [.45, -.9]
    target = robot.fk([.55, -.8])
    trajectory = {"position": [q, q], "time": [0, 2], "poses": [target, target]}
    result = RobotWorkcell(robot).simulate_tracking(
        trajectory, controller="operational_space", state=[*q, 0, 0], gains=(36, 12), dt=.01,
    )
    assert result.controller_status.command_type == "torque"
    assert result.position_error.shape == (201, 3)
    assert np.linalg.norm(result.position_error[-1]) < 1e-4
    np.testing.assert_allclose(result.position_error[-1], robot.fk(result.actual[-1])[:3, 3] - target[:3, 3])


def test_workcell_samples_generated_poses_exactly_once():
    robot = arm()
    result = RobotWorkcell(robot).simulate_tracking(
        {"time": [0, .2], "position": [[0, 0], [.1, .2]]},
        controller=OperationalSpaceController(robot), dt=.05,
    )
    expected = robot.positions_batch(result.actual) - robot.positions_batch(result.reference)
    np.testing.assert_allclose(result.position_error, expected, atol=1e-12)


def test_urdf_tracking_and_joint_pd_compensation_once():
    robot = URDFRobotModel.from_urdf("""
    <robot name="lift">
      <link name="base"/><link name="cart"/>
      <joint name="lift" type="prismatic">
        <parent link="base"/><child link="cart"/><axis xyz="0 0 1"/>
        <limit lower="0" upper="1"/>
      </joint>
    </robot>""", link_inertias=[LinkInertia(mass=2.)])
    for cls, target in [(ComputedTorqueController, [.5]), (OperationalSpaceController, [0, 0, .5])]:
        ctrl = cls(robot, kp=10., kd=2.)
        torque = ctrl.update(target, [.2, .4], .01)
        np.testing.assert_allclose(robot.forward_dynamics([.2], [.4], torque), [10*.3 - 2*.4], atol=1e-12)


@pytest.mark.parametrize("invalid", [{"damping": -1}, {"kp": -2}, {"gravity": [0, 1]}, {"kd": np.nan}])
def test_invalid_options(invalid):
    with pytest.raises(ValueError):
        OperationalSpaceController(arm(), **invalid)


def test_invalid_target_or_state():
    ctrl = OperationalSpaceController(arm())
    with pytest.raises(ValueError, match="reference"):
        ctrl.update([0, 1], np.zeros(4), .01)
    with pytest.raises(ValueError, match="dt"):
        ctrl.update(np.eye(4), np.zeros(4), 0)
    with pytest.raises(ValueError, match="velocity"):
        ctrl.update(np.eye(4), np.zeros(4), .01, velocity=[0, np.nan, 1])


def test_explicit_xyz_pose_interpolation_and_time_validation():
    robot = arm()
    poses = robot.fk_batch([[.1, .2], [.3, .4]])
    path = {"time": [0, .2], "position": np.zeros((2, 2)), "poses": poses}
    cell = RobotWorkcell(robot)
    result = cell.simulate_tracking(path, controller="operational_space", dt=.1)
    expected = robot.fk(result.actual[1])[:3, 3] - poses[:, :3, 3].mean(axis=0)
    np.testing.assert_allclose(result.position_error[1], expected, atol=1e-12)
    with pytest.raises(ValueError, match="strictly increasing"):
        cell.simulate_tracking(dict(path, time=[0, 0]), controller="operational_space", dt=.1)
