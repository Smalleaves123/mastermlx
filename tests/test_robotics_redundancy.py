"""Independent checks for task priority, step bounds and redundant joint motion."""

import numpy as np
import pytest

from mastermlx.robotics import DHLink, RobotModel, URDFRobotModel


def planar(n=3, limits=True):
    return RobotModel.from_dh(
        [DHLink(a=1, alpha=0, d=0, theta=0) for _ in range(n)],
        joint_limits=[[-2, 2]] * n if limits else None,
    )


@pytest.mark.parametrize("n", [3, 7])
@pytest.mark.parametrize("damping", [0, .2])
def test_posture_preserves_damped_primary_and_matches_null_projector(n, damping):
    robot = planar(n)
    q = np.linspace(1.9, -.6, n)
    desired = [.1, -.2, .3]
    primary = robot.differential_ik(q, desired, translational=True, damping=damping)
    report = robot.differential_ik(
        q, desired, translational=True, damping=damping, posture_gain=2, return_report=True,
    )
    j = robot.jacobian(q)[:3]
    reference = (np.eye(n) - np.linalg.pinv(j) @ j) @ (-2 * q)
    assert report.nullity == n - 2
    assert np.linalg.norm(report.nullspace_velocity) > .1
    np.testing.assert_allclose(report.nullspace_velocity, reference, atol=1e-12)
    np.testing.assert_allclose(report.joint_velocity, primary + reference, atol=1e-12)
    np.testing.assert_allclose(report.achieved_velocity, j @ primary, atol=1e-12)


def test_secondary_uses_only_remaining_velocity_budget():
    robot = planar()
    q = np.array([1.9, -1.2, .8])
    kwargs = dict(translational=True, return_report=True, velocity_limits=[.25, .4, .3], time_step=.1)
    primary = robot.differential_ik(q, [.05, .02, 0], **kwargs)
    result = robot.differential_ik(q, [.05, .02, 0], **kwargs, posture_gain=10)
    assert 0 < result.nullspace_scale < 1
    assert result.velocity_scale == 1
    np.testing.assert_allclose(result.achieved_velocity, primary.achieved_velocity, atol=1e-12)
    assert np.all(abs(result.joint_velocity) <= np.array(kwargs["velocity_limits"]) + 1e-14)
    assert np.linalg.norm(q + .1 * result.joint_velocity) < np.linalg.norm(q)


def test_position_limit_applies_to_primary_and_allows_inward_recovery():
    robot = planar(2)
    for start, sign in [(1.99, 1), (-1.99, -1)]:
        q = np.array([start, .4])
        v = robot.jacobian(q) @ [sign, .5]
        result = robot.differential_ik(q, v, damping=0, time_step=.1, return_report=True)
        assert result.velocity_scale == pytest.approx(.1)
        assert result.limited
        assert (q + .1 * result.joint_velocity)[0] == pytest.approx(2 * sign)
        q[0] = 2 * sign
        v = robot.jacobian(q) @ [sign, .5]
        np.testing.assert_allclose(robot.differential_ik(q, v, damping=0, time_step=.1), 0)
        np.testing.assert_allclose(robot.differential_ik(q, -v, damping=0, time_step=.1), [-sign, -.5])


def test_batch_targets_and_step_limits_match_independent_calls():
    robot = planar()
    q = np.array([[1.9, -1.2, .8], [0, 0, 0], [-1.99, .7, .5]])
    target = np.array([[0., 0., 0.], [1., -.3, 0.], [-2., 2., -2.]])
    v = np.array([[.1, .2, 0], [0, .5, 0], [-.5, .3, 0]])
    kwargs = dict(translational=True, posture_gain=4, velocity_limits=2., time_step=.2, return_report=True)
    batch = robot.differential_ik_batch(q, v, posture_target=target, **kwargs)
    for i, row in enumerate(q):
        single = robot.differential_ik(row, v[i], posture_target=target[i], **kwargs)
        for name in ["joint_velocity", "nullity", "nullspace_velocity", "velocity_scale", "nullspace_scale"]:
            np.testing.assert_allclose(batch[name][i], single[name], atol=1e-12)
    assert np.all(abs(q + .2 * batch.joint_velocity) <= 2 + 1e-14)
    np.testing.assert_array_equal(batch.nullity, [1, 2, 1])


def test_urdf_prismatic_redundancy_stays_inside_next_step_bounds():
    robot = URDFRobotModel.from_urdf("""
    <robot name="slides">
      <link name="base"/><link name="a"/><link name="b"/>
      <joint name="first" type="prismatic">
        <parent link="base"/><child link="a"/><axis xyz="1 0 0"/><limit lower="0" upper="1"/>
      </joint>
      <joint name="second" type="prismatic">
        <parent link="a"/><child link="b"/><axis xyz="1 0 0"/><limit lower="0" upper="1"/>
      </joint>
    </robot>""")
    q = np.array([.95, .05])
    report = robot.differential_ik(q, [0., 0., 0.], translational=True, posture_gain=10,
                                   time_step=.5, return_report=True)
    assert report.nullity == 1
    assert 0 < report.nullspace_scale < 1
    np.testing.assert_allclose(report.joint_velocity, [-1.9, 1.9])
    np.testing.assert_allclose(report.achieved_velocity, 0, atol=1e-12)
    batch = robot.differential_ik_batch([q], np.zeros((1, 3)), translational=True,
                                        posture_gain=10, time_step=.5)
    np.testing.assert_allclose(batch[0], report.joint_velocity)


def test_nonredundant_task_has_no_secondary_motion():
    report = planar(2).differential_ik([1., .4], np.zeros(6), posture_gain=2, return_report=True)
    assert report.nullity == 0
    np.testing.assert_array_equal(report.joint_velocity, [0, 0])


@pytest.mark.parametrize("options", [
    {"posture_gain": -1}, {"posture_gain": np.nan}, {"time_step": 0}, {"time_step": np.inf},
    {"posture_target": [0, 1, 0]}, {"posture_gain": 1, "posture_target": [1, 0]},
    {"posture_gain": 1, "posture_target": [0, 0, 3]},
])
def test_invalid_posture_settings(options):
    with pytest.raises(ValueError):
        planar().differential_ik([0, 0, 0], np.zeros(6), **options)


def test_unbounded_model_requires_explicit_posture_target():
    robot = planar(limits=False)
    args = ([1., -.5, .1], np.zeros(3))
    with pytest.raises(ValueError, match="joint_limits"):
        robot.differential_ik(*args, translational=True, posture_gain=1)
    with pytest.raises(ValueError, match="joint_limits"):
        robot.differential_ik(*args, translational=True, time_step=.1)
    qd = robot.differential_ik(*args, translational=True, posture_gain=1, posture_target=np.zeros(3))
    assert np.linalg.norm(qd) > 0


def test_saturated_euler_steps_can_be_reused_without_clipping():
    robot = planar()
    rng = np.random.default_rng(45)
    q = rng.uniform(-2, 2, (1024, 3))
    for _ in range(3):
        v = rng.normal(size=q.shape) * 25
        rates = robot.differential_ik_batch(
            q, v, translational=True, time_step=.1, velocity_limits=40, posture_gain=5,
        )
        assert np.all(abs(rates) <= 40)
        q += .1 * rates
        robot.validate_joint_values(q, batch=True, check_limits=True)
