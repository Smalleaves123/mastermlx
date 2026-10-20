# User-Compiled Acceleration

`mastermlx` keeps NumPy implementations as the compatibility baseline and
ships prebuilt C++/Cython extensions in release wheels when a platform wheel
is available. The `cv` Conda environment below is for project development and
wheel validation; end users only need the normal `pip install mastermlx`
command.

## Check the toolchain

Run this from the repository root:

```bash
conda activate cv
python scripts/build_accel.py --check
```

Use `--json` when the result will be consumed by a script or CI job.

The accelerated build requires NumPy, Cython, pybind11, a C compiler, and a
C++ compiler. Typical host prerequisites are:

- macOS: Xcode Command Line Tools
- Ubuntu/Debian: `build-essential`
- Windows: Visual Studio C++ Build Tools

## Build locally

```bash
python scripts/build_accel.py --build
```

This performs an editable build using the active Python environment and the
development dependencies. For this project, the local development environment
is `cv`; the equivalent command that does not require activating it is:

```bash
conda run -n cv python scripts/build_accel.py --build
```

For a NumPy-only install on a machine without a compiler:

```bash
python scripts/build_accel.py --numpy-only
```

The equivalent environment switch is:

```bash
MASTERML_DISABLE_EXTENSIONS=1 pip install .
```

Users installing a published wheel do not need Conda, Cython, pybind11, or a
local compiler. A source distribution on an unsupported platform may compile
the optional extensions locally; setting `MASTERML_DISABLE_EXTENSIONS=1`
selects the portable NumPy-only installation instead.

## Inspect capabilities

```python
from mastermlx.accel import backend_report
from mastermlx.robotics import robotics_backend_report, robotics_health_report

print(backend_report())
print(robotics_backend_report())
print(robotics_health_report())
```

`available_backends` reports installed NumPy, Cython, and C++ capabilities
independently of the currently selected backend. `active` reports the path
selected for the current request.

Select a backend explicitly when comparing implementations:

```python
import mastermlx

mastermlx.set_backend("numpy")
mastermlx.set_backend("cython")
mastermlx.set_backend("cpp")
mastermlx.set_backend("auto")
```

`cpp` requires the optional native kernels; `auto` selects C++ kernels where
available, then Cython, then NumPy fallback.
`robotics_health_report()` is suitable for deployment smoke tests and records
the numerical API contract together with the per-kernel capability report.

For workloads that need both pose and Jacobian values, use the combined batch
API. It traverses each serial chain once in the C++ path:

```python
transforms, jacobians = robot.kinematics_batch(q_batch)
```

`transforms` has shape `(n_samples, 4, 4)` and `jacobians` has shape
`(n_samples, 6, n_joints)`. The NumPy fallback returns the same shapes and
values.

The single-state DH calls `forward_kinematics(...)`, `chain_positions(...)`,
and `geometric_jacobian(...)` also reuse one-row C++ batch kernels in `auto`
mode, while `return_all=True` retains the frame-producing path.

Candidate paths can be checked together as well:

```python
free = robot.batch_path_collision_free(candidate_paths, obstacles)
summary = robot.batch_path_collision_summary(candidate_paths, obstacles)
```

The paths are interpolated independently, flattened into one chain-position
batch, and passed through the compiled collision kernel. URDF models with
explicit per-link mesh collisions keep the exact mesh-aware fallback.

When `check_self_collision=True`, the same flattened batch also evaluates all
non-adjacent link-segment pairs in the C++ kernel. Link-radius inflation and
`self_collision_exclusions` use the same signed-clearance and `1e-12`
collision tolerance as the NumPy implementation; unsupported dimensions keep
the portable fallback.

`RobotWorkcell.plan_joint_path(planner="rrt_star")` uses the same batch edge
callback for parent selection and rewiring, so candidate edges discovered in a
single RRT* iteration are checked together.

The sampling planner also uses `mastermlx.planning._planning_cpp` in `auto`
mode for nearest-node search, steering, and RRT* neighborhood distances. Tree
ownership, random sampling, and user collision callbacks remain in Python, so
custom `hit`/`edge_free` functions retain their behavior.

For production diagnostics, pass `return_report=True` to `rrt` or `rrt_star`.
The returned `PlanningResult` keeps the planned path while also recording
success, failure reason, iteration count, node count, cost, and elapsed time.

Voxel maps use the optional C++ kernel automatically for point-cloud writes,
point occupancy queries, radius-aware collision checks, conservative clearance,
polyline sampling, and equal-length polyline batches used by path collision
checks. The public `VoxelOccupancyGrid` API is unchanged and falls back to
NumPy when the extension is unavailable:

```python
from mastermlx.robotics import VoxelOccupancyGrid

grid = VoxelOccupancyGrid.from_point_cloud(
    cloud, bounds=([-1, -1, -1], [1, 1, 1]), resolution=0.02
)
free = grid.polyline_collision_free(robot_points, radius=0.01)
clearance = grid.polyline_minimum_clearance(robot_points)
```

The wheel contains `mastermlx.robotics._occupancy_cpp`; users installing a
published platform wheel do not need to compile this module or install Conda.

The DH dynamics convenience calls `mass_matrix(...)` and
`gravity_forces(...)` now reuse the same compiled batch kernels for a single
configuration, so interactive control and diagnostics no longer fall back to
the per-link Python Jacobian loops.

## Benchmark compiled paths

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python benchmarks/bench_backend_matrix.py \
  --json-output outputs/backend_matrix.json
```

The benchmark reports runtime and maximum absolute parity error for pairwise
distance and IIR signal kernels across NumPy, Cython, and auto/C++ paths.
Only promote a new compiled kernel when it provides a material workload gain
and retains fallback parity.
