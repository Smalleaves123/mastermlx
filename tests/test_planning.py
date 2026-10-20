import numpy as np

from mastermlx import rrt, rrt_star, smooth
from mastermlx.planning import PlanningResult
from mastermlx.planning.core import (
    _EdgeQueryPool,
    _clear,
    _grow_node_storage,
    _load_cpp_planning,
    _nearest_and_steer,
    _reparent,
)


def test_rrt_finds_a_free_path():
    path = rrt(
        [0.1, 0.1],
        [0.9, 0.9],
        bounds=[[0.0, 1.0], [0.0, 1.0]],
        step=0.1,
        goal_rate=0.2,
        max_iter=2000,
        random_state=0,
    )

    assert path is not None
    assert np.allclose(path[0], [0.1, 0.1])
    assert np.allclose(path[-1], [0.9, 0.9])
    assert np.all(np.linalg.norm(np.diff(path, axis=0), axis=1) <= 0.1 + 1e-12)


def test_rrt_report_explains_success_and_failure_without_breaking_path_api():
    success = rrt(
        [0.1, 0.1],
        [0.9, 0.9],
        bounds=[[0.0, 1.0], [0.0, 1.0]],
        step=0.1,
        max_iter=2000,
        random_state=0,
        return_report=True,
    )
    assert isinstance(success, PlanningResult)
    assert success.success
    assert success.reason == "goal_reached"
    assert success.path is success["path"]
    assert success.iterations > 0
    assert success.elapsed_seconds >= 0.0

    start = np.array([0.1, 0.1])
    goal = np.array([0.9, 0.9])
    failure = rrt(
        start,
        goal,
        bounds=[[0.0, 1.0], [0.0, 1.0]],
        hit=lambda point: not (np.array_equal(point, start) or np.array_equal(point, goal)),
        max_iter=5,
        return_report=True,
    )
    assert isinstance(failure, PlanningResult)
    assert not failure.success
    assert failure.reason == "max_iterations_reached"
    assert failure.path is None


def test_cpp_nearest_and_steer_matches_numpy_geometry():
    cpp = _load_cpp_planning("auto")
    if cpp is None:
        return
    nodes = np.array([[0.0, 0.0], [0.4, 0.1], [0.8, 0.8], [0.2, 0.7]])
    sample = np.array([0.55, 0.2])
    expected = _nearest_and_steer(nodes, sample, 0.15, 0.35, cpp=None)
    actual = _nearest_and_steer(nodes, sample, 0.15, 0.35, cpp=cpp)
    assert actual[0] == expected[0]
    np.testing.assert_allclose(actual[1], expected[1], atol=1e-14)
    np.testing.assert_array_equal(actual[2], expected[2])
    np.testing.assert_allclose(actual[3], expected[3], atol=1e-14)


def test_planner_node_storage_grows_geometrically_and_preserves_nodes():
    nodes = np.array([[0.0, 1.0], [2.0, 3.0]])

    expanded = _grow_node_storage(nodes, count=2, maximum=5)
    capped = _grow_node_storage(expanded, count=4, maximum=5)

    assert expanded.shape == (4, 2)
    assert capped.shape == (5, 2)
    assert np.array_equal(expanded[:2], nodes)


def test_clear_without_collision_callback_skips_edge_sampling(monkeypatch):
    def fail_sampling(*args, **kwargs):
        raise AssertionError("collision-free edges should not be sampled")

    monkeypatch.setattr(np, "linspace", fail_sampling)

    assert _clear(np.array([0.0]), np.array([1.0]), None, 0.01)


def test_reparent_propagates_cost_change_to_descendants():
    parents = [-1, 0, 1, 0]
    costs = [0.0, 5.0, 9.0, 1.0]
    children = [{1, 3}, {2}, set(), set()]

    _reparent(1, 3, 3.0, parents, costs, children)

    assert parents == [-1, 3, 1, 0]
    assert costs == [0.0, 3.0, 7.0, 1.0]
    assert children == [{3}, {2}, set(), {1}]


def test_rrt_avoids_obstacle():
    def hit(p):
        return 0.4 < p[0] < 0.6 and p[1] < 0.8

    path = rrt(
        [0.1, 0.1],
        [0.9, 0.1],
        bounds=[[0.0, 1.0], [0.0, 1.0]],
        hit=hit,
        step=0.08,
        goal_rate=0.2,
        max_iter=10000,
        random_state=0,
    )

    assert path is not None
    assert np.all([not hit(point) for point in path])
    assert np.max(path[:, 1]) > 0.8
    assert np.all(np.linalg.norm(np.diff(path, axis=0), axis=1) <= 0.08 + 1e-12)


def test_rrt_star_finds_and_rewires_a_free_path():
    def hit(p):
        return 0.4 < p[0] < 0.6 and p[1] < 0.8

    path = rrt_star(
        [0.1, 0.1],
        [0.9, 0.1],
        bounds=[[0.0, 1.0], [0.0, 1.0]],
        hit=hit,
        step=0.08,
        goal_rate=0.25,
        search_radius=0.25,
        max_iter=1200,
        random_state=2,
        stop_on_first_path=True,
    )

    assert path is not None
    assert np.allclose(path[0], [0.1, 0.1])
    assert np.allclose(path[-1], [0.9, 0.1])
    assert np.all([not hit(point) for point in path])
    assert path.shape[0] < 60


def test_rrt_star_worker_pool_preserves_seeded_path_order():
    def hit(point):
        return 0.4 < point[0] < 0.6 and point[1] < 0.8

    kwargs = dict(
        start=[0.1, 0.1],
        goal=[0.9, 0.1],
        bounds=[[0.0, 1.0], [0.0, 1.0]],
        hit=hit,
        step=0.08,
        goal_rate=0.25,
        search_radius=0.25,
        max_iter=1200,
        random_state=2,
        stop_on_first_path=True,
    )
    serial = rrt_star(workers=1, **kwargs)
    parallel = rrt_star(workers=3, **kwargs)
    assert np.array_equal(parallel, serial)


def test_rrt_worker_validation_is_bounded():
    with np.testing.assert_raises(ValueError):
        rrt([0.0], [1.0], [[0.0, 1.0]], workers=0)


def test_edge_query_pool_uses_ordered_batch_callback():
    calls = []

    def batch(edges, step):
        calls.append((edges, step))
        return [index % 2 == 0 for index, _ in enumerate(edges)]

    with _EdgeQueryPool(None, 0.1, edge_batch_free=batch) as queries:
        result = queries.check([(np.array([0.0]), np.array([1.0])) for _ in range(3)])
    assert result == [True, False, True]
    assert len(calls) == 1


def test_smooth_keeps_endpoints():
    path = np.array([[0.0, 0.0], [0.2, 0.5], [0.5, 0.2], [1.0, 1.0]])

    out = smooth(path, n=50, random_state=0)

    assert np.allclose(out[0], path[0])
    assert np.allclose(out[-1], path[-1])


def test_rrt_supports_arbitrary_dimensions():
    path = rrt(
        [0.1, 0.1, 0.1],
        [0.9, 0.9, 0.9],
        bounds=[[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
        step=0.15,
        goal_rate=0.2,
        max_iter=2000,
        random_state=0,
    )

    assert path is not None
    assert path.shape[1] == 3
    assert np.allclose(path[0], [0.1, 0.1, 0.1])
    assert np.allclose(path[-1], [0.9, 0.9, 0.9])


def test_smooth_supports_arbitrary_dimensions():
    path = np.array([
        [0.0, 0.0, 0.0],
        [0.2, 0.5, 0.1],
        [0.5, 0.2, 0.4],
        [1.0, 1.0, 1.0],
    ])

    out = smooth(path, n=50, random_state=0)

    assert out.shape[1] == 3
    assert np.allclose(out[0], path[0])
    assert np.allclose(out[-1], path[-1])
