import numpy as np
import pytest

from mastermlx import get_backend, set_backend
from mastermlx.robotics import (
    DHLink,
    chain_positions,
    chain_positions_batch,
    geometric_jacobian_batch,
    robotics_backend_report,
    VoxelOccupancyGrid,
)
from mastermlx.robotics.kinematics import (
    _load_cpp_kinematics,
    forward_kinematics_and_jacobian_batch,
    forward_kinematics_batch,
)
from mastermlx.robotics.collision import (
    _self_collision_summary_batch,
    chain_self_collision_report,
)


def _links():
    return [
        DHLink(a=0.35, alpha=0.2, d=0.1, theta=0.05),
        DHLink(a=0.2, alpha=-0.4, d=0.0, theta=0.1, joint_type="prismatic", offset=0.02),
        DHLink(a=0.15, alpha=0.3, d=0.05, theta=-0.2),
    ]


def test_robotics_backend_report_is_consistent():
    report = robotics_backend_report()
    assert report["requested"] == get_backend()
    assert report["active"] in {"numpy", "cython", "cpp"}
    assert isinstance(report["cpp_kinematics"], bool)
    assert isinstance(report["cpp_spatial"], bool)
    assert isinstance(report["cpp_occupancy"], bool)


def test_explicit_cpp_backend_selects_native_robotics_kernels():
    cpp = _load_cpp_kinematics("cpp")
    if cpp is None:
        pytest.skip("C++ robotics extension is unavailable")
    old = get_backend()
    try:
        set_backend("cpp")
        report = robotics_backend_report()
        assert report["requested"] == "cpp"
        assert report["active"] == "cpp"
        assert report["cpp_kinematics"]
    finally:
        set_backend(old)


def test_cpp_batch_kinematics_matches_numpy_with_base_tool():
    cpp = _load_cpp_kinematics("auto")
    if cpp is None:
        pytest.skip("C++ robotics extension is unavailable")

    base = np.array(
        [[0.0, -1.0, 0.0, 0.2], [1.0, 0.0, 0.0, -0.1], [0.0, 0.0, 1.0, 0.3], [0.0, 0.0, 0.0, 1.0]]
    )
    tool = np.array(
        [[1.0, 0.0, 0.0, 0.05], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.02], [0.0, 0.0, 0.0, 1.0]]
    )
    q = np.array([[0.1, 0.03, -0.2], [-0.4, -0.02, 0.25], [0.7, 0.08, 0.1]])
    old = get_backend()
    try:
        set_backend("numpy")
        fk_reference = forward_kinematics_batch(_links(), q, base=base, tool=tool)
        jac_reference = geometric_jacobian_batch(_links(), q, base=base, tool=tool)
        set_backend("auto")
        fk_accelerated = forward_kinematics_batch(_links(), q, base=base, tool=tool)
        jac_accelerated = geometric_jacobian_batch(_links(), q, base=base, tool=tool)
    finally:
        set_backend(old)

    assert np.allclose(fk_accelerated, fk_reference, atol=1e-12)
    assert np.allclose(jac_accelerated, jac_reference, atol=1e-12)


def test_combined_batch_kinematics_matches_separate_calls():
    q = np.array([[0.1, 0.03, -0.2], [-0.4, -0.02, 0.25], [0.7, 0.08, 0.1]])
    transforms, jacobians = forward_kinematics_and_jacobian_batch(_links(), q)
    np.testing.assert_allclose(transforms, forward_kinematics_batch(_links(), q), atol=1e-12)
    np.testing.assert_allclose(jacobians, geometric_jacobian_batch(_links(), q), atol=1e-12)


def test_cpp_batch_chain_positions_matches_numpy_with_base_tool():
    cpp = _load_cpp_kinematics("auto")
    if cpp is None or not hasattr(cpp, "chain_positions_batch_dh"):
        pytest.skip("C++ chain-position extension is unavailable")

    base = np.array(
        [[0.0, -1.0, 0.0, 0.2], [1.0, 0.0, 0.0, -0.1], [0.0, 0.0, 1.0, 0.3], [0.0, 0.0, 0.0, 1.0]]
    )
    tool = np.array(
        [[1.0, 0.0, 0.0, 0.05], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.02], [0.0, 0.0, 0.0, 1.0]]
    )
    q = np.array([[0.1, 0.03, -0.2], [-0.4, -0.02, 0.25], [0.7, 0.08, 0.1]])
    old = get_backend()
    try:
        set_backend("numpy")
        reference = np.asarray([chain_positions(_links(), values, base=base, tool=tool) for values in q])
        set_backend("auto")
        accelerated = chain_positions_batch(_links(), q, base=base, tool=tool)
    finally:
        set_backend(old)

    assert np.allclose(accelerated, reference, atol=1e-12)


def test_cpp_voxel_queries_match_numpy_fallback():
    from mastermlx.robotics.occupancy import _load_cpp_occupancy

    if _load_cpp_occupancy("auto") is None:
        pytest.skip("C++ occupancy extension is unavailable")
    cloud = np.array([[0.12, 0.18, 0.22], [0.77, 0.51, 0.33], [1.4, 0.0, 0.0]])
    queries = np.array([[0.12, 0.18, 0.22], [0.4, 0.4, 0.4], [1.1, 0.1, 0.1]])
    old = get_backend()
    try:
        set_backend("numpy")
        reference = VoxelOccupancyGrid.from_point_cloud(
            cloud, bounds=([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]), resolution=0.3
        )
        reference_values = (
            reference.occupied.copy(),
            reference.is_occupied(queries),
            reference.collision_free(queries, radius=0.01),
            reference.minimum_clearance(queries),
            reference.polyline_collision_free([[0.0, 0.18, 0.22], [0.9, 0.18, 0.22]]),
        )
        set_backend("auto")
        accelerated = VoxelOccupancyGrid.from_point_cloud(
            cloud, bounds=([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]), resolution=0.3
        )
        accelerated_values = (
            accelerated.occupied.copy(),
            accelerated.is_occupied(queries),
            accelerated.collision_free(queries, radius=0.01),
            accelerated.minimum_clearance(queries),
            accelerated.polyline_collision_free([[0.0, 0.18, 0.22], [0.9, 0.18, 0.22]]),
        )
    finally:
        set_backend(old)

    np.testing.assert_array_equal(accelerated_values[0], reference_values[0])
    np.testing.assert_array_equal(accelerated_values[1], reference_values[1])
    assert accelerated_values[2] == reference_values[2]
    assert np.isclose(accelerated_values[3], reference_values[3], atol=1e-12)
    assert accelerated_values[4] == reference_values[4]


def test_cpp_voxel_polyline_batch_matches_numpy_fallback():
    from mastermlx.robotics.occupancy import _load_cpp_occupancy

    if _load_cpp_occupancy("auto") is None:
        pytest.skip("C++ occupancy extension is unavailable")
    polylines = np.array([
        [[0.0, 0.2, 0.2], [0.4, 0.2, 0.2], [0.9, 0.2, 0.2]],
        [[0.0, 0.8, 0.8], [0.4, 0.8, 0.8], [0.9, 0.8, 0.8]],
    ])
    cloud = np.array([[0.5, 0.2, 0.2], [0.6, 0.8, 0.8]])
    old = get_backend()
    try:
        set_backend("numpy")
        reference = VoxelOccupancyGrid.from_point_cloud(
            cloud, bounds=([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]), resolution=0.1
        )
        expected_free = reference.polyline_collision_free_batch(polylines, radius=0.0)
        expected_clearance = reference.polyline_minimum_clearance_batch(polylines, radius=0.0)
        set_backend("auto")
        accelerated = VoxelOccupancyGrid.from_point_cloud(
            cloud, bounds=([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]), resolution=0.1
        )
        actual_free = accelerated.polyline_collision_free_batch(polylines, radius=0.0)
        actual_clearance = accelerated.polyline_minimum_clearance_batch(polylines, radius=0.0)
    finally:
        set_backend(old)
    np.testing.assert_array_equal(actual_free, expected_free)
    np.testing.assert_allclose(actual_clearance, expected_clearance, atol=1e-12)


def test_cpp_batch_self_collision_matches_numpy_and_exclusions():
    from mastermlx.robotics.collision import _load_cpp_collision

    if _load_cpp_collision("auto") is None or not hasattr(
        _load_cpp_collision("auto"), "chain_self_collision_summary_batch"
    ):
        pytest.skip("C++ collision extension is unavailable")
    points = np.array([
        [[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]],
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
    ])
    old = get_backend()
    try:
        set_backend("numpy")
        reference = [
            chain_self_collision_report(chain, link_radius=0.1)
            for chain in points
        ]
        set_backend("auto")
        clearances, collisions = _self_collision_summary_batch(points, link_radius=0.1)
        excluded_clearances, excluded_collisions = _self_collision_summary_batch(
            points, link_radius=0.1, exclusions=((0, 2),)
        )
    finally:
        set_backend(old)

    np.testing.assert_allclose(
        clearances, [report["minimum_clearance"] for report in reference], atol=1e-12
    )
    np.testing.assert_array_equal(
        collisions, [report["collision"] for report in reference]
    )
    assert excluded_clearances[0] == np.inf
    assert not excluded_collisions[0]
