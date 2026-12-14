import numpy as np
import pytest

from mastermlx.robotics import RobotExperiment, RobotModel, RobotWorkcell
from mastermlx.sim import SimpleWorld


def _robot():
    return RobotModel.from_dh(
        [
            {"a": 1.0, "alpha": 0.0, "d": 0.0, "theta": 0.0},
            {"a": 1.0, "alpha": 0.0, "d": 0.0, "theta": 0.0},
        ],
        name="api-planar2r",
    )


def test_robot_model_exposes_canonical_aliases_and_batch_methods():
    robot = _robot()
    configurations = np.array([[0.0, 0.0], [0.2, -0.1]])

    assert robot.n_joints == 2
    assert np.allclose(robot.forward_kinematics(configurations[0]), robot.fk(configurations[0]))
    assert np.allclose(robot.inverse_kinematics([2.0, 0.0, 0.0], joint_values=[0.1, -0.1], max_iter=200), robot.ik([2.0, 0.0, 0.0], joint_values=[0.1, -0.1], max_iter=200))
    assert robot.fk_batch(configurations).shape == (2, 4, 4)
    assert robot.positions_batch(configurations).shape == (2, 3)
    assert robot.jacobian_batch(configurations).shape == (2, 6, 2)
    assert np.allclose(
        robot.jacobian_batch(configurations),
        np.asarray([robot.jacobian(q) for q in configurations]),
    )
    with pytest.raises(ValueError, match="finite"):
        robot.fk([0.0, np.nan])


def test_robot_model_joint_limits_and_constrained_ik():
    limits = np.array([[-0.8, 0.8], [-0.8, 0.8]])
    robot = _robot()
    robot = RobotModel.from_dh(robot.links, name="limited", joint_limits=limits)
    assert np.allclose(robot.joint_limits, limits)
    assert np.allclose(robot.default_joint_values(), [0.0, 0.0])
    assert np.allclose(robot.clip_joint_values([2.0, -2.0]), [0.8, -0.8])
    assert np.allclose(robot.joint_limit_violation([2.0, -2.0]), 1.2)

    target = robot.fk([0.45, -0.35])[:3, 3]
    solution = robot.ik(target, joint_values=[0.0, 0.0], max_iter=300, damping=1e-5)
    assert robot.joint_limit_violation(solution) == 0.0
    assert np.allclose(robot.fk(solution)[:3, 3], target, atol=1e-5)
    clipped_seed_solution = robot.ik(
        target,
        joint_values=[2.0, -2.0],
        max_iter=300,
        damping=1e-5,
    )
    assert robot.joint_limit_violation(clipped_seed_solution) == 0.0
    with pytest.raises(ValueError, match="joint_limits"):
        robot.fk([1.0, 0.0])

    offset_robot = RobotModel.from_dh(robot.links, joint_limits=[[1.0, 2.0], [1.0, 2.0]])
    assert np.allclose(offset_robot.default_joint_values(), [1.5, 1.5])
    assert np.allclose(offset_robot.fk(), offset_robot.fk([1.5, 1.5]))


def test_robot_model_batch_ik_supports_warm_start_and_limits():
    robot = RobotModel.from_dh(
        _robot().links,
        joint_limits=[[-1.0, 1.0], [-1.0, 1.0]],
    )
    configurations = np.array([[0.15, -0.1], [0.2, -0.05], [0.25, 0.0]])
    targets = robot.positions_batch(configurations)
    solutions = robot.ik_batch(targets, joint_values=[0.0, 0.0], max_iter=200, damping=1e-5)

    assert solutions.shape == configurations.shape
    assert np.all(robot.joint_limit_violation(solutions) == 0.0)
    assert np.allclose(robot.positions_batch(solutions), targets, atol=1e-5)

    per_target = robot.ik_batch(
        targets[:2],
        joint_values=np.zeros((2, robot.n_joints)),
        warm_start=False,
        max_iter=200,
    )
    assert per_target.shape == (2, robot.n_joints)
    with pytest.raises(ValueError, match="per-target"):
        robot.ik_batch(targets[:2], joint_values=np.zeros((2, robot.n_joints)))


def test_robot_model_velocity_mapping_and_differential_ik():
    robot = _robot()
    q = np.array([0.2, -0.1])
    qd = np.array([0.3, -0.2])

    desired = robot.end_effector_velocity(q, qd, translational=True)
    recovered = robot.differential_ik(
        q,
        desired,
        damping=1e-8,
        translational=True,
    )

    assert desired.shape == (3,)
    assert recovered.shape == q.shape
    assert np.allclose(
        robot.end_effector_velocity(q, recovered, translational=True),
        desired,
        atol=1e-7,
    )
    with pytest.raises(ValueError, match="task_velocity"):
        robot.differential_ik(q, [1.0, 2.0], translational=True)
    with pytest.raises(ValueError, match="damping"):
        robot.differential_ik(q, desired, damping=-1.0, translational=True)


def test_robot_model_batch_velocity_mapping():
    robot = _robot()
    configurations = np.array([[0.2, -0.1], [0.1, 0.3]])
    velocities = np.array([[0.3, -0.2], [-0.1, 0.4]])

    batch = robot.end_effector_velocity_batch(configurations, velocities, translational=True)
    expected = np.asarray(
        [robot.end_effector_velocity(q, qd, translational=True) for q, qd in zip(configurations, velocities)]
    )
    assert batch.shape == (2, 3)
    assert np.allclose(batch, expected)
    with pytest.raises(ValueError, match="same shape"):
        robot.end_effector_velocity_batch(configurations, velocities[:1])


def test_robot_model_batch_kinematic_metrics_match_single_configuration_metrics():
    robot = _robot()
    configurations = np.array([[0.1, -0.2], [0.4, 0.2], [-0.3, 0.5]])
    batch = robot.kinematic_metrics_batch(configurations, translational=True)
    singles = [robot.kinematic_metrics(q, translational=True) for q in configurations]
    assert np.allclose(batch["singular_values"], [item["singular_values"] for item in singles])
    assert np.array_equal(batch["rank"], [item["rank"] for item in singles])
    assert np.allclose(batch["condition_number"], [item["condition_number"] for item in singles])
    assert np.allclose(batch["manipulability"], [item["manipulability"] for item in singles])


def test_robot_results_support_mapping_and_attribute_access(tmp_path):
    robot = _robot()
    world = SimpleWorld(robot)
    experiment = RobotExperiment(robot)
    trajectory = experiment.plan_trajectory([0.0, 0.0], [0.2, 0.1], duration=1.0, num_waypoints=3, num_samples_per_segment=4)
    workcell = RobotWorkcell(robot, world)
    result = workcell.retime_joint_path(trajectory[1], velocity_limits=1.0)
    report = workcell.safety_report(result)

    assert result["position"] is result.position
    assert result.n_samples == result["position"].shape[0]
    assert result.n_joints == 2
    assert result.duration > 0.0
    assert report["workcell"] == report.workcell
    assert workcell.export_artifacts(tmp_path, result)["trajectory_csv"].is_file()


def test_zero_damping_at_full_extension_returns_minimum_norm_and_residual():
    robot = _robot()
    # J maps qd to [0, 2*qd[0]+qd[1], 0]. The requested x component is unreachable.
    report = robot.differential_ik(
        [0, 0], [0.2, 0.1, 0], translational=True, damping=0, return_report=True,
    )
    np.testing.assert_allclose(report.joint_velocity, [0.04, 0.02], atol=1e-14)
    np.testing.assert_allclose(report.achieved_velocity, [0, 0.1, 0], atol=1e-14)
    assert report.singular is True and report.rank == 1
    assert report.residual_norm == pytest.approx(0.2)
    assert report.limited is False and report.velocity_scale == 1
    assert np.isinf(report.condition_number)


@pytest.mark.parametrize("damping", [0, 1e-12, 0.05])
@pytest.mark.parametrize("translational", [True, False])
def test_batch_ik_matches_augmented_least_squares(damping, translational):
    robot = _robot()
    q = np.array([[.2, -.4], [0, 0], [.3, .6]])
    n = 3 if translational else 6
    v = np.random.default_rng(1).normal(size=(3, n))
    actual = robot.differential_ik_batch(q, v, damping=damping, translational=translational)
    for i, (row, task) in enumerate(zip(q, v)):
        j = robot.jacobian(row)[:n]
        if damping:
            # A direct augmented solve can lose accuracy at almost zero damping
            # when a task is rank deficient. Use the known null space there.
            if i == 1 and translational:
                expected = task[1] * np.array([2., 1.]) / (5 + damping**2)
            else:
                a = np.vstack((j, damping * np.eye(2)))
                expected = np.linalg.lstsq(a, np.r_[task, 0., 0.], rcond=None)[0]
        else:
            expected = np.linalg.lstsq(j, task, rcond=None)[0]
        np.testing.assert_allclose(actual[i], expected, atol=1e-10)


def test_batch_ik_limits_preserve_twist_direction_and_scale_per_row():
    robot = _robot()
    q = np.array([[.2, -.4], [.2, -.4]])
    original = np.array([[1., -2.], [.1, -.2]])
    v = robot.end_effector_velocity_batch(q, original)
    report = robot.differential_ik_batch(q, v, damping=0, velocity_limits=[.8, .5], return_report=True)
    np.testing.assert_allclose(report.velocity_scale, [.25, 1])
    np.testing.assert_array_equal(report.limited, [True, False])
    np.testing.assert_allclose(report.joint_velocity, original * [[.25], [1.]])
    np.testing.assert_allclose(report.achieved_velocity, v * [[.25], [1.]], atol=1e-14)
    np.testing.assert_allclose(report.residual_norm, [np.linalg.norm(v[0]) * .75, 0], atol=1e-14)
    single = robot.differential_ik(q[0], v[0], damping=0, velocity_limits=.5, return_report=True)
    np.testing.assert_allclose(single.joint_velocity, report.joint_velocity[0])
    assert single.limited is True


@pytest.mark.parametrize("invalid", [0, -1, np.nan, np.inf, [1], [1, 0], [[1, 1]]])
def test_ik_rejects_invalid_limits(invalid):
    with pytest.raises(ValueError, match="velocity_limits"):
        _robot().differential_ik([0, 0], [0, 0, 0], translational=True, velocity_limits=invalid)


def test_batch_ik_never_broadcasts_one_task_over_multiple_rows():
    with pytest.raises(ValueError, match="task_velocity"):
        _robot().differential_ik_batch([[0, 0], [0, 0]], [0, 1, 0], translational=True)
