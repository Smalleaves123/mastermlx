#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Points = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Vector = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Occupied = py::array_t<bool, py::array::c_style | py::array::forcecast>;

struct Grid {
    py::buffer_info points;
    py::buffer_info lower;
    py::buffer_info upper;
    py::buffer_info resolution;
    py::buffer_info occupied;
    std::int64_t shape[3]{};
    double lower_data[3]{};
    double upper_data[3]{};
    double resolution_data[3]{};
    double diagonal = 0.0;
};

static Grid validate_grid(const Points& points_, const Vector& lower_, const Vector& upper_,
                          const Vector& resolution_, const Occupied& occupied_) {
    Grid grid{
        points_.request(), lower_.request(), upper_.request(), resolution_.request(), occupied_.request()};
    if (grid.points.ndim != 2 || grid.points.shape[1] != 3) {
        throw std::invalid_argument("points must have shape (n_points, 3)");
    }
    if (grid.lower.ndim != 1 || grid.lower.shape[0] != 3 || grid.upper.ndim != 1 ||
        grid.upper.shape[0] != 3 || grid.resolution.ndim != 1 || grid.resolution.shape[0] != 3) {
        throw std::invalid_argument("lower, upper, and resolution must have shape (3,)");
    }
    if (grid.occupied.ndim != 3) {
        throw std::invalid_argument("occupied must have shape (nx, ny, nz)");
    }
    const auto* lower = static_cast<const double*>(grid.lower.ptr);
    const auto* upper = static_cast<const double*>(grid.upper.ptr);
    const auto* resolution = static_cast<const double*>(grid.resolution.ptr);
    for (int axis = 0; axis < 3; ++axis) {
        if (!std::isfinite(lower[axis]) || !std::isfinite(upper[axis]) || upper[axis] <= lower[axis] ||
            !std::isfinite(resolution[axis]) || resolution[axis] <= 0.0) {
            throw std::invalid_argument("grid bounds and resolution must contain finite valid values");
        }
        grid.lower_data[axis] = lower[axis];
        grid.upper_data[axis] = upper[axis];
        grid.resolution_data[axis] = resolution[axis];
        grid.shape[axis] = static_cast<std::int64_t>(grid.occupied.shape[axis]);
        if (grid.shape[axis] < 1) {
            throw std::invalid_argument("occupied must contain at least one voxel per dimension");
        }
    }
    grid.diagonal = std::sqrt(
        grid.resolution_data[0] * grid.resolution_data[0] +
        grid.resolution_data[1] * grid.resolution_data[1] +
        grid.resolution_data[2] * grid.resolution_data[2]);
    return grid;
}

static inline bool finite_point(const double* point) {
    return std::isfinite(point[0]) && std::isfinite(point[1]) && std::isfinite(point[2]);
}

static inline bool indices_for(const Grid& grid, const double* point, std::int64_t* indices) {
    bool valid = true;
    for (int axis = 0; axis < 3; ++axis) {
        valid = valid && point[axis] >= grid.lower_data[axis];
        valid = valid && point[axis] < grid.upper_data[axis];
        indices[axis] = static_cast<std::int64_t>(
            std::floor((point[axis] - grid.lower_data[axis]) / grid.resolution_data[axis]));
    }
    return valid && indices[0] >= 0 && indices[1] >= 0 && indices[2] >= 0 &&
           indices[0] < grid.shape[0] && indices[1] < grid.shape[1] && indices[2] < grid.shape[2];
}

static inline std::size_t flat_index(const Grid& grid, const std::int64_t* indices) {
    return static_cast<std::size_t>((indices[0] * grid.shape[1] + indices[1]) * grid.shape[2] + indices[2]);
}

static py::array_t<bool> point_query(const Points& points_, const Vector& lower_, const Vector& upper_,
                                     const Vector& resolution_, const Occupied& occupied_) {
    const Grid grid = validate_grid(points_, lower_, upper_, resolution_, occupied_);
    const auto& points = grid.points;
    const auto* point_data = static_cast<const double*>(points.ptr);
    const auto* occupied = static_cast<const bool*>(grid.occupied.ptr);
    py::array_t<bool> result(points.shape[0]);
    auto* output = static_cast<bool*>(result.request().ptr);
    {
        py::gil_scoped_release release;
        for (py::ssize_t row = 0; row < points.shape[0]; ++row) {
            const double* point = point_data + 3 * row;
            std::int64_t indices[3]{};
            output[row] = finite_point(point) && indices_for(grid, point, indices) &&
                          occupied[flat_index(grid, indices)];
        }
    }
    return result;
}

static py::array_t<bool> nearby_query(const Points& points_, const Vector& lower_, const Vector& upper_,
                                      const Vector& resolution_, const Occupied& occupied_, double radius) {
    const Grid grid = validate_grid(points_, lower_, upper_, resolution_, occupied_);
    if (!std::isfinite(radius) || radius < 0.0) {
        throw std::invalid_argument("radius must be a non-negative finite value");
    }
    const auto& points = grid.points;
    const auto* point_data = static_cast<const double*>(points.ptr);
    const auto* occupied = static_cast<const bool*>(grid.occupied.ptr);
    py::array_t<bool> result(points.shape[0]);
    auto* output = static_cast<bool*>(result.request().ptr);
    const double margin = radius + 0.5 * grid.diagonal;
    {
        py::gil_scoped_release release;
        for (py::ssize_t row = 0; row < points.shape[0]; ++row) {
            const double* point = point_data + 3 * row;
            std::int64_t center[3]{};
            bool hit = false;
            if (finite_point(point) && indices_for(grid, point, center)) {
                std::int64_t minimum[3]{};
                std::int64_t maximum[3]{};
                for (int axis = 0; axis < 3; ++axis) {
                    minimum[axis] = std::max<std::int64_t>(
                        0, static_cast<std::int64_t>(std::floor((point[axis] - margin - grid.lower_data[axis]) /
                                                                  grid.resolution_data[axis])));
                    maximum[axis] = std::min<std::int64_t>(
                        grid.shape[axis] - 1,
                        static_cast<std::int64_t>(std::floor((point[axis] + margin - grid.lower_data[axis]) /
                                                             grid.resolution_data[axis])));
                }
                if (minimum[0] <= maximum[0] && minimum[1] <= maximum[1] && minimum[2] <= maximum[2]) {
                    for (std::int64_t x = minimum[0]; x <= maximum[0] && !hit; ++x) {
                        for (std::int64_t y = minimum[1]; y <= maximum[1] && !hit; ++y) {
                            for (std::int64_t z = minimum[2]; z <= maximum[2]; ++z) {
                                if (occupied[(x * grid.shape[1] + y) * grid.shape[2] + z]) {
                                    hit = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            output[row] = hit;
        }
    }
    return result;
}

static void mark_points(const Points& points_, const Vector& lower_, const Vector& upper_,
                        const Vector& resolution_, Occupied occupied_, bool value) {
    const Grid grid = validate_grid(points_, lower_, upper_, resolution_, occupied_);
    const auto& points = grid.points;
    const auto* point_data = static_cast<const double*>(points.ptr);
    auto* occupied = static_cast<bool*>(grid.occupied.ptr);
    {
        py::gil_scoped_release release;
        for (py::ssize_t row = 0; row < points.shape[0]; ++row) {
            const double* point = point_data + 3 * row;
            std::int64_t indices[3]{};
            if (finite_point(point) && indices_for(grid, point, indices)) {
                occupied[flat_index(grid, indices)] = value;
            }
        }
    }
}

static double minimum_clearance(const Points& points_, const Vector& lower_, const Vector& upper_,
                                const Vector& resolution_, const Occupied& occupied_, double radius) {
    const Grid grid = validate_grid(points_, lower_, upper_, resolution_, occupied_);
    if (!std::isfinite(radius) || radius < 0.0) {
        throw std::invalid_argument("radius must be a non-negative finite value");
    }
    const auto& points = grid.points;
    const auto* point_data = static_cast<const double*>(points.ptr);
    const auto* occupied = static_cast<const bool*>(grid.occupied.ptr);
    double minimum = std::numeric_limits<double>::infinity();
    std::vector<double> centers;
    centers.reserve(static_cast<std::size_t>(grid.shape[0] * grid.shape[1] * grid.shape[2]));
    {
        py::gil_scoped_release release;
        for (std::int64_t x = 0; x < grid.shape[0]; ++x) {
            for (std::int64_t y = 0; y < grid.shape[1]; ++y) {
                for (std::int64_t z = 0; z < grid.shape[2]; ++z) {
                    if (occupied[(x * grid.shape[1] + y) * grid.shape[2] + z]) {
                        centers.push_back(grid.lower_data[0] + (x + 0.5) * grid.resolution_data[0]);
                        centers.push_back(grid.lower_data[1] + (y + 0.5) * grid.resolution_data[1]);
                        centers.push_back(grid.lower_data[2] + (z + 0.5) * grid.resolution_data[2]);
                    }
                }
            }
        }
        for (py::ssize_t row = 0; row < points.shape[0]; ++row) {
            const double* point = point_data + 3 * row;
            std::int64_t indices[3]{};
            if (!finite_point(point) || !indices_for(grid, point, indices)) {
                continue;
            }
            for (std::size_t offset = 0; offset < centers.size(); offset += 3) {
                const double center[3] = {
                        centers[offset], centers[offset + 1], centers[offset + 2]};
                const double dx = center[0] - point[0];
                const double dy = center[1] - point[1];
                const double dz = center[2] - point[2];
                minimum = std::min(minimum, std::sqrt(dx * dx + dy * dy + dz * dz) -
                                                 0.5 * grid.diagonal - radius);
            }
        }
    }
    return minimum;
}

static py::array_t<double> polyline_samples(const Points& points_, const Vector& lower_, const Vector& upper_,
                                            const Vector& resolution_, const Occupied& occupied_) {
    const Grid grid = validate_grid(points_, lower_, upper_, resolution_, occupied_);
    const auto& points = grid.points;
    const auto* data = static_cast<const double*>(points.ptr);
    const double spacing = 0.5 * std::min({grid.resolution_data[0], grid.resolution_data[1], grid.resolution_data[2]});
    py::ssize_t count = 1;
    for (py::ssize_t row = 0; row + 1 < points.shape[0]; ++row) {
        const double* start = data + 3 * row;
        const double* end = start + 3;
        const double dx = end[0] - start[0];
        const double dy = end[1] - start[1];
        const double dz = end[2] - start[2];
        count += std::max<py::ssize_t>(1, static_cast<py::ssize_t>(std::ceil(std::sqrt(dx * dx + dy * dy + dz * dz) / spacing)));
    }
    py::array_t<double> samples({count, static_cast<py::ssize_t>(3)});
    auto* output = static_cast<double*>(samples.request().ptr);
    py::ssize_t write = 0;
    {
        py::gil_scoped_release release;
        for (py::ssize_t row = 0; row < points.shape[0]; ++row) {
            const double* start = data + 3 * row;
            if (row == 0) {
                for (int axis = 0; axis < 3; ++axis) output[axis] = start[axis];
                ++write;
                continue;
            }
            const double* previous = data + 3 * (row - 1);
            const double dx = start[0] - previous[0];
            const double dy = start[1] - previous[1];
            const double dz = start[2] - previous[2];
            const py::ssize_t segments = std::max<py::ssize_t>(1, static_cast<py::ssize_t>(std::ceil(std::sqrt(dx * dx + dy * dy + dz * dz) / spacing)));
            for (py::ssize_t sample = 1; sample <= segments; ++sample) {
                const double alpha = static_cast<double>(sample) / static_cast<double>(segments);
                for (int axis = 0; axis < 3; ++axis) {
                    output[3 * write + axis] = previous[axis] + alpha * (start[axis] - previous[axis]);
                }
                ++write;
            }
        }
    }
    return samples;
}

static bool nearby_point(const Grid& grid, const double* point, const bool* occupied, double radius) {
    std::int64_t center[3]{};
    if (!finite_point(point) || !indices_for(grid, point, center)) {
        return false;
    }
    const double margin = radius + 0.5 * grid.diagonal;
    std::int64_t minimum[3]{};
    std::int64_t maximum[3]{};
    for (int axis = 0; axis < 3; ++axis) {
        minimum[axis] = std::max<std::int64_t>(
            0, static_cast<std::int64_t>(std::floor((point[axis] - margin - grid.lower_data[axis]) /
                                                      grid.resolution_data[axis])));
        maximum[axis] = std::min<std::int64_t>(
            grid.shape[axis] - 1,
            static_cast<std::int64_t>(std::floor((point[axis] + margin - grid.lower_data[axis]) /
                                                 grid.resolution_data[axis])));
    }
    if (minimum[0] > maximum[0] || minimum[1] > maximum[1] || minimum[2] > maximum[2]) {
        return false;
    }
    for (std::int64_t x = minimum[0]; x <= maximum[0]; ++x) {
        for (std::int64_t y = minimum[1]; y <= maximum[1]; ++y) {
            for (std::int64_t z = minimum[2]; z <= maximum[2]; ++z) {
                if (occupied[(x * grid.shape[1] + y) * grid.shape[2] + z]) {
                    return true;
                }
            }
        }
    }
    return false;
}

static py::array_t<bool> polyline_collision_free_batch(
    Points points_, py::ssize_t polyline_points, const Vector& lower_, const Vector& upper_,
    const Vector& resolution_, const Occupied& occupied_, double radius) {
    const Grid grid = validate_grid(points_, lower_, upper_, resolution_, occupied_);
    if (polyline_points < 1 || grid.points.shape[0] % polyline_points != 0) {
        throw std::invalid_argument("polyline_points must divide the flattened point batch");
    }
    if (!std::isfinite(radius) || radius < 0.0) {
        throw std::invalid_argument("radius must be a non-negative finite value");
    }
    const auto& points = grid.points;
    const auto* data = static_cast<const double*>(points.ptr);
    const auto* occupied = static_cast<const bool*>(grid.occupied.ptr);
    const py::ssize_t paths = points.shape[0] / polyline_points;
    const double spacing = 0.5 * std::min({grid.resolution_data[0], grid.resolution_data[1], grid.resolution_data[2]});
    py::array_t<bool> result(paths);
    auto* output = static_cast<bool*>(result.request().ptr);
    {
        py::gil_scoped_release release;
        for (py::ssize_t path = 0; path < paths; ++path) {
            const double* chain = data + path * polyline_points * 3;
            bool free = true;
            if (nearby_point(grid, chain, occupied, radius)) {
                free = false;
            }
            for (py::ssize_t point = 1; point < polyline_points && free; ++point) {
                const double* start = chain + (point - 1) * 3;
                const double* end = chain + point * 3;
                const double dx = end[0] - start[0];
                const double dy = end[1] - start[1];
                const double dz = end[2] - start[2];
                const py::ssize_t segments = std::max<py::ssize_t>(
                    1, static_cast<py::ssize_t>(std::ceil(std::sqrt(dx * dx + dy * dy + dz * dz) / spacing)));
                for (py::ssize_t sample = 1; sample <= segments && free; ++sample) {
                    const double alpha = static_cast<double>(sample) / static_cast<double>(segments);
                    double value[3] = {
                        start[0] + alpha * dx, start[1] + alpha * dy, start[2] + alpha * dz};
                    if (nearby_point(grid, value, occupied, radius)) {
                        free = false;
                    }
                }
            }
            output[path] = free;
        }
    }
    return result;
}

static py::array_t<double> polyline_minimum_clearance_batch(
    Points points_, py::ssize_t polyline_points, const Vector& lower_, const Vector& upper_,
    const Vector& resolution_, const Occupied& occupied_, double radius) {
    const Grid grid = validate_grid(points_, lower_, upper_, resolution_, occupied_);
    if (polyline_points < 1 || grid.points.shape[0] % polyline_points != 0) {
        throw std::invalid_argument("polyline_points must divide the flattened point batch");
    }
    if (!std::isfinite(radius) || radius < 0.0) {
        throw std::invalid_argument("radius must be a non-negative finite value");
    }
    const auto& points = grid.points;
    const auto* data = static_cast<const double*>(points.ptr);
    const auto* occupied = static_cast<const bool*>(grid.occupied.ptr);
    std::vector<double> centers;
    for (std::int64_t x = 0; x < grid.shape[0]; ++x) {
        for (std::int64_t y = 0; y < grid.shape[1]; ++y) {
            for (std::int64_t z = 0; z < grid.shape[2]; ++z) {
                if (occupied[(x * grid.shape[1] + y) * grid.shape[2] + z]) {
                    centers.push_back(grid.lower_data[0] + (x + 0.5) * grid.resolution_data[0]);
                    centers.push_back(grid.lower_data[1] + (y + 0.5) * grid.resolution_data[1]);
                    centers.push_back(grid.lower_data[2] + (z + 0.5) * grid.resolution_data[2]);
                }
            }
        }
    }
    const py::ssize_t paths = points.shape[0] / polyline_points;
    const double spacing = 0.5 * std::min({grid.resolution_data[0], grid.resolution_data[1], grid.resolution_data[2]});
    py::array_t<double> result(paths);
    auto* output = static_cast<double*>(result.request().ptr);
    {
        py::gil_scoped_release release;
        for (py::ssize_t path = 0; path < paths; ++path) {
            const double* chain = data + path * polyline_points * 3;
            double minimum = std::numeric_limits<double>::infinity();
            auto evaluate = [&](const double* point) {
                std::int64_t indices[3]{};
                if (!finite_point(point) || !indices_for(grid, point, indices)) {
                    return;
                }
                for (std::size_t offset = 0; offset < centers.size(); offset += 3) {
                    const double dx = centers[offset] - point[0];
                    const double dy = centers[offset + 1] - point[1];
                    const double dz = centers[offset + 2] - point[2];
                    minimum = std::min(
                        minimum, std::sqrt(dx * dx + dy * dy + dz * dz) - 0.5 * grid.diagonal - radius);
                }
            };
            evaluate(chain);
            for (py::ssize_t point = 1; point < polyline_points; ++point) {
                const double* start = chain + (point - 1) * 3;
                const double* end = chain + point * 3;
                const double dx = end[0] - start[0];
                const double dy = end[1] - start[1];
                const double dz = end[2] - start[2];
                const py::ssize_t segments = std::max<py::ssize_t>(
                    1, static_cast<py::ssize_t>(std::ceil(std::sqrt(dx * dx + dy * dy + dz * dz) / spacing)));
                for (py::ssize_t sample = 1; sample <= segments; ++sample) {
                    const double alpha = static_cast<double>(sample) / static_cast<double>(segments);
                    const double value[3] = {
                        start[0] + alpha * dx, start[1] + alpha * dy, start[2] + alpha * dz};
                    evaluate(value);
                }
            }
            output[path] = minimum;
        }
    }
    return result;
}

PYBIND11_MODULE(_occupancy_cpp, m) {
    m.doc() = "C++ accelerated voxel occupancy queries";
    m.def("mark_points", &mark_points, py::arg("points"), py::arg("lower"), py::arg("upper"),
          py::arg("resolution"), py::arg("occupied"), py::arg("value"));
    m.def("point_query", &point_query, py::arg("points"), py::arg("lower"), py::arg("upper"),
          py::arg("resolution"), py::arg("occupied"));
    m.def("nearby_query", &nearby_query, py::arg("points"), py::arg("lower"), py::arg("upper"),
          py::arg("resolution"), py::arg("occupied"), py::arg("radius"));
    m.def("minimum_clearance", &minimum_clearance, py::arg("points"), py::arg("lower"), py::arg("upper"),
          py::arg("resolution"), py::arg("occupied"), py::arg("radius"));
    m.def("polyline_samples", &polyline_samples, py::arg("points"), py::arg("lower"), py::arg("upper"),
          py::arg("resolution"), py::arg("occupied"));
    m.def("polyline_collision_free_batch", &polyline_collision_free_batch, py::arg("points"),
          py::arg("polyline_points"), py::arg("lower"), py::arg("upper"), py::arg("resolution"),
          py::arg("occupied"), py::arg("radius"));
    m.def("polyline_minimum_clearance_batch", &polyline_minimum_clearance_batch, py::arg("points"),
          py::arg("polyline_points"), py::arg("lower"), py::arg("upper"), py::arg("resolution"),
          py::arg("occupied"), py::arg("radius"));
}
