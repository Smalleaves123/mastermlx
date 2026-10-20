import json

import numpy as np
import pytest

from mastermlx.sim import BatchSimulationResult, RobotSimulationBatch, Scenario, SimulationTrace


def _scenario():
    return Scenario.from_config(
        {
            "robot": {
                "name": "batch_robot",
                "links": [
                    {"a": 1.0, "alpha": 0.0, "d": 0.0, "theta": 0.0},
                    {"a": 1.0, "alpha": 0.0, "d": 0.0, "theta": 0.0},
                ],
            },
            "sim": {"dt": 0.1, "max_steps": 10},
        }
    )


def test_batch_rollout_returns_aggregate_result_and_replays_deterministically():
    batch = RobotSimulationBatch(_scenario(), 3)
    actions = np.zeros((3, 4, 2))

    first = batch.rollout(actions, seed=10)
    second = batch.rollout(actions, seed=10)

    assert isinstance(first, BatchSimulationResult)
    assert first.n_episodes == 3
    assert first.returns.shape == (3,)
    assert first.lengths.shape == (3,)
    assert first.success.shape == (3,)
    assert first.termination_reasons == (None, None, None)
    assert [trace.digest() for trace in first.traces] == [trace.digest() for trace in second.traces]


def test_batch_rollout_accepts_config_and_preserves_episode_seeds():
    batch = RobotSimulationBatch(_scenario().to_config(), 2)
    observations, infos = batch.reset(seed=21)

    assert len(observations) == 2
    assert [item["seed"] for item in infos] == [21, 22]

    result = batch.rollout(np.zeros((2, 1, 2)), seed=21)
    assert result.seed == 21
    assert [trace["reset_info"]["seed"] for trace in result.traces] == [21, 22]


def test_batch_rollout_rejects_invalid_action_tensor():
    batch = RobotSimulationBatch(_scenario(), 2)

    with np.testing.assert_raises(ValueError):
        batch.rollout(np.zeros((2, 3, 1)))
    with np.testing.assert_raises(ValueError):
        batch.rollout(np.zeros((2, 0, 2)))
    with np.testing.assert_raises(ValueError):
        batch.rollout(np.full((2, 1, 2), np.nan))


@pytest.mark.parametrize("n_envs", [0, -1, 1.5, True, "2"])
def test_batch_rejects_invalid_environment_count(n_envs):
    with pytest.raises(ValueError):
        RobotSimulationBatch(_scenario(), n_envs)


@pytest.mark.parametrize("seed", [-1, 1.5, True, "2"])
def test_batch_rejects_invalid_seeds_without_mutation(seed):
    batch = RobotSimulationBatch(_scenario(), 2)
    batch.environments[0].step([1.0, 0.0])
    before = batch.environments[0].sim.state.copy()
    with pytest.raises(ValueError, match="seed"):
        batch.rollout(np.zeros((2, 1, 2)), seed=seed)
    np.testing.assert_array_equal(batch.environments[0].sim.state, before)


def test_batch_preserves_configured_initial_states_and_isolates_worlds():
    config = _scenario().to_config()
    config["state"] = [0.3, -0.4, 0.0, 0.0]
    config["objects"] = [{"name": "part", "position": [2.0, 0.0]}]
    batch = RobotSimulationBatch(config, 2)
    observations, _ = batch.reset(seed=0)
    for observation in observations:
        np.testing.assert_array_equal(observation["state"], config["state"])
    batch.environments[0].world.objects[0].position[0] = 8.0
    assert batch.environments[1].world.objects[0].position[0] == 2.0
    result = batch.rollout(np.zeros((2, 2, 2)), seed=0)
    for trace in result.traces:
        np.testing.assert_array_equal(trace.state_history[0], config["state"])
    assert result.episode_seeds == (0, 1)


def test_batch_validates_all_actions_before_reset_or_step():
    batch = RobotSimulationBatch(_scenario(), 2)
    batch.environments[0].step([1.0, 0.0])
    before = batch.environments[0].sim.state.copy()
    for actions in [np.zeros((2, 2, 1)), np.full((2, 2, 2), np.inf)]:
        with pytest.raises(ValueError):
            batch.rollout(actions)
        np.testing.assert_array_equal(batch.environments[0].sim.state, before)


def test_batch_handles_independent_early_termination_and_gripper_commands():
    batch = RobotSimulationBatch(_scenario(), 2, target_position=[2.0, 0.0, 0.0], target_tolerance=0.001)
    actions = np.zeros((2, 4, 3))
    actions[1, :, :2] = 1.0
    result = batch.rollout(actions)
    assert result.lengths.tolist() == [1, 4]
    assert result.success.tolist() == [True, False]
    assert result.success_rate == 0.5
    assert result.termination_reasons == ("target_reached", None)


def test_batch_exports_ragged_episodes_without_pickle_and_replayable_traces(tmp_path):
    batch = RobotSimulationBatch(_scenario(), 2, target_position=[2.0, 0.0, 0.0], target_tolerance=0.001)
    actions = np.zeros((2, 4, 2))
    actions[1] = 1.0
    result = batch.rollout(actions, seed=3)
    artifacts = result.export(tmp_path / "experiment")
    summary = json.loads(artifacts.summary.read_text())
    assert summary["lengths"] == [1, 4]
    assert summary["metrics"]["success_rate"] == 0.5
    assert summary["trace_digests"] == [trace.digest() for trace in result.traces]
    with np.load(artifacts.trajectories, allow_pickle=False) as arrays:
        assert arrays["schema_version"].item() == "1"
        assert arrays["step_offsets"].tolist() == [0, 1, 5]
        assert arrays["observation_offsets"].tolist() == [0, 2, 7]
        np.testing.assert_array_equal(arrays["actions"], np.concatenate([actions[0, :1], actions[1]]))
        for index, trace in enumerate(result.traces):
            start, stop = arrays["observation_offsets"][index:index + 2]
            np.testing.assert_array_equal(arrays["states"][start:stop], trace.state_history)
        assert all(arrays[name].dtype != object for name in arrays.files)
    for trace, path in zip(result.traces, artifacts.traces):
        assert SimulationTrace.load_json(path).digest() == trace.digest()
    before = artifacts.summary.read_bytes()
    with pytest.raises(FileExistsError):
        result.export(artifacts.summary.parent)
    assert artifacts.summary.read_bytes() == before
    result.export(artifacts.summary.parent, overwrite=True)


def test_npz_saves_to_the_exact_requested_filename(tmp_path):
    result = RobotSimulationBatch(_scenario(), 1).rollout(np.zeros((1, 1, 2)))
    path = result.save_npz(tmp_path / "numeric_data")
    assert path.is_file()
    assert not (tmp_path / "numeric_data.npz").exists()


def test_exported_trace_replays_configured_initial_state_and_recorded_seed(tmp_path):
    config = _scenario().to_config()
    config["state"] = [0.2, -0.3, 0.1, 0.0]
    batch = RobotSimulationBatch(config, 1)
    result = batch.rollout(np.ones((1, 3, 2)), seed=17)
    path = result.traces[0].save_json(tmp_path / "episode.json")
    loaded = SimulationTrace.load_json(path)
    replayed = loaded.replay(Scenario.from_config(config).make_environment())
    assert replayed.digest() == loaded.digest()
    assert replayed["reset_info"]["seed"] == 17
