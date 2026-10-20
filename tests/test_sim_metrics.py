import numpy as np
import pytest

from mastermlx.robotics import RobotModel
from mastermlx.sim import RobotSimulation, SimpleWorld, SimulationMetrics, SimulationTrace


def _trace():
    return SimulationTrace({
        "observations": [{"state": np.array(state)} for state in [[0.0, 0.0], [0.01, 0.1], [0.03, 0.2]]],
        "actions": np.array([[1.0, 0.0], [1.0, 1.0], [50.0, 0.0]]),
        "rewards": np.array([-1.0, 2.0]),
        "terminated": np.array([False, True]),
        "truncated": np.array([False, False]),
        "infos": [
            {"step": 1, "time": 0.1, "distance_to_target": 3.0, "collision": True,
             "minimum_clearance": -0.1, "joint_limit_violation": 0.2},
            {"step": 2, "time": 0.2, "distance_to_target": 0.0, "collision": False,
             "minimum_clearance": 0.5, "termination_reason": "target_reached"},
        ],
    })


def test_trace_metrics_compute_only_executed_joint_actions():
    report = _trace().metrics(joint_targets=[[0.0], [0.0], [100.0]])
    assert report.n_steps == 2
    assert report["return"] == 1.0
    assert report.success
    assert report.terminated
    assert not report.truncated
    assert report.control_effort == pytest.approx(0.2)
    assert report.joint_tracking_rmse == pytest.approx(np.sqrt((0.01 ** 2 + 0.03 ** 2) / 2))
    assert report.target_distance_rmse == pytest.approx(np.sqrt(4.5))
    assert report.final_target_distance == 0.0
    assert report.collision_steps == 1
    assert report.collision_step_rate == 0.5
    assert report.joint_limit_violation_steps == 1
    assert report.minimum_clearance == -0.1


def test_aggregate_metrics_report_episode_rates_and_reason_counts():
    second = _trace()
    second["terminated"][:] = False
    second["truncated"][-1] = True
    second["infos"][-1]["termination_reason"] = "max_steps"
    second["infos"][0]["collision"] = False
    report = SimulationMetrics.from_traces([_trace(), second])
    assert report.n_episodes == 2
    assert report.total_steps == 4
    assert report.success_rate == 0.5
    assert report.collision_rate == 0.5
    assert report.collision_steps == 1
    assert report.collision_step_rate == 0.25
    assert report.joint_limit_violation_rate == 0.5
    assert report.truncation_rate == 0.5
    assert report.mean_return == 1.0
    assert report.std_return == 0.0
    assert report.mean_control_effort == pytest.approx(0.2)
    assert report.termination_reason_counts == {"target_reached": 1, "max_steps": 1}


def test_metrics_can_query_world_clearance_offline_without_mutating_it():
    robot = RobotModel.from_dh([{"a": 1.0, "alpha": 0.0, "d": 0.0, "theta": 0.0}])
    world = SimpleWorld(robot)
    world.add_obstacle([0.5, 0.5], 0.1)
    environment = RobotSimulation(world)
    trace = environment.rollout(np.zeros((2, 1)))
    before = environment.snapshot()
    report = SimulationMetrics.from_trace(trace, world=world)
    assert report.minimum_clearance == pytest.approx(0.4)
    np.testing.assert_array_equal(environment.sim.state, before["state"])
    assert environment.n_steps == before["n_steps"]
    assert SimulationMetrics.from_trace(trace).minimum_clearance is None
    assert report.target_distance_rmse is None


@pytest.mark.parametrize("dt", [0.0, -1.0, np.nan, np.inf])
def test_metrics_reject_invalid_time_steps(dt):
    with pytest.raises(ValueError, match="dt"):
        SimulationMetrics.from_trace(_trace(), dt=dt)
    with pytest.raises(ValueError, match="dt"):
        SimulationMetrics.from_traces([], dt=dt)


def test_metrics_reject_invalid_targets_world_counts_and_trace_shapes():
    for targets in [[[0.0]], [[0.0, 0.0], [0.0, 0.0]], [[np.nan], [0.0]]]:
        with pytest.raises(ValueError, match="joint_targets"):
            SimulationMetrics.from_trace(_trace(), joint_targets=targets)
    with pytest.raises(ValueError, match="worlds"):
        SimulationMetrics.from_traces([_trace()], worlds=[])
    malformed = _trace()
    malformed["observations"].pop()
    with pytest.raises(ValueError, match="shaped"):
        SimulationMetrics.from_trace(malformed)


def test_empty_collection_metrics_have_explicit_missing_measurements():
    report = SimulationMetrics.from_traces([])
    assert report.n_episodes == 0
    assert report.total_steps == 0
    assert report.success_rate == 0.0
    assert report.mean_control_effort is None
    assert report.minimum_clearance is None
    assert report.termination_reason_counts == {}
