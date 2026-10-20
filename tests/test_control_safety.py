import numpy as np
import pytest

from mastermlx.control import SafetyMonitor, TaskSpaceImpedanceController, TaskSpacePDController
from mastermlx.robotics import JointStateEKF, RobotState


def test_safety_monitor_reports_joint_and_command_violations():
    monitor = SafetyMonitor(
        2,
        joint_limits=[[-1.0, 1.0], [-2.0, 2.0]],
        velocity_limits=[1.0, 2.0],
        command_limits=(-3.0, 3.0),
    )
    report = monitor.check([1.5, 0.0, 1.2, 0.0], [4.0, 0.0])
    assert not report.safe
    assert set(report.reasons) == {"joint_position", "joint_velocity", "command"}
    assert report.position_violation == pytest.approx(0.5)
    assert report.velocity_violation == pytest.approx(0.2)
    assert report.command_violation == pytest.approx(1.0)


def test_safe_command_clip_and_reject():
    monitor = SafetyMonitor(2, command_limits=([-1.0, -2.0], [1.0, 2.0]))
    np.testing.assert_allclose(monitor.safe_command([0, 0, 0, 0], [2, -3]), [1, -2])
    with pytest.raises(ValueError, match="unsafe command"):
        monitor.safe_command([0, 0, 0, 0], [2, -3], mode="reject")


def test_safety_monitor_rejects_non_finite_values():
    monitor = SafetyMonitor(1)
    with pytest.raises(ValueError, match="finite"):
        monitor.safe_command([np.nan, 0.0], [0.0])


def test_robot_state_is_controller_and_safety_compatible():
    snapshot = RobotState(q=[0.1, 0.2], qd=[0.0, 0.1], timestamp=1.5)
    assert snapshot.n_joints == 2
    np.testing.assert_allclose(snapshot.vector, [0.1, 0.2, 0.0, 0.1])
    monitor = SafetyMonitor(2, joint_limits=[[-1, 1], [-1, 1]])
    assert monitor.check(snapshot, [0.0, 0.0]).safe


def test_joint_state_ekf_predict_update_and_snapshot():
    estimator = JointStateEKF(1, x0=[0.0, 0.0], Q=1e-8 * np.eye(2), R=1e-4 * np.eye(1))
    estimator.predict([1.0], dt=0.1)
    assert estimator.position[0] == pytest.approx(0.005, abs=1e-5)
    estimator.update([0.02], measurement_type="position")
    assert estimator.position[0] > 0.005
    snapshot = estimator.snapshot(timestamp=0.1)
    assert isinstance(snapshot, RobotState)
    assert snapshot.covariance.shape == (2, 2)


class _MockRobot:
    n_joints = 2

    def fk(self, q):
        del q
        return np.eye(4)

    def geometric_jacobian(self, q):
        del q
        return np.vstack([np.eye(2), np.zeros((4, 2))])


def test_task_space_pd_tracks_translation_and_limits_output():
    controller = TaskSpacePDController(_MockRobot(), kp=2.0, kd=0.0, output_limits=(-0.5, 0.5))
    target = np.eye(4)
    target[0, 3] = 1.0
    output = controller.update(target, [0.0, 0.0, 0.0, 0.0], 0.01)
    np.testing.assert_allclose(output, [0.5, 0.0])
    assert controller.status().saturated


def test_task_space_impedance_adds_desired_wrench():
    controller = TaskSpaceImpedanceController(
        _MockRobot(), kp=0.0, kd=0.0, desired_wrench=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    )
    output = controller.update(np.eye(4), [0.0, 0.0, 0.0, 0.0], 0.01)
    np.testing.assert_allclose(output, [1.0, 0.0])
