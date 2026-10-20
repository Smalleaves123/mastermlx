#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Matrix = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Vector = py::array_t<double, py::array::c_style | py::array::forcecast>;

static py::tuple nearest_and_steer(Matrix nodes_, Vector sample_, double step, double search_radius) {
    const auto nodes = nodes_.request();
    const auto sample = sample_.request();
    if (nodes.ndim != 2 || nodes.shape[0] < 1 || nodes.shape[1] < 1) {
        throw std::invalid_argument("nodes must have shape (n_nodes, n_dims)");
    }
    if (sample.ndim != 1 || sample.shape[0] != nodes.shape[1]) {
        throw std::invalid_argument("sample must have shape (n_dims,)");
    }
    if (!std::isfinite(step) || step <= 0.0 || !std::isfinite(search_radius) || search_radius < 0.0) {
        throw std::invalid_argument("step must be positive and search_radius must be non-negative");
    }
    const auto* node_data = static_cast<const double*>(nodes.ptr);
    const auto* sample_data = static_cast<const double*>(sample.ptr);
    const py::ssize_t count = nodes.shape[0];
    const py::ssize_t dims = nodes.shape[1];
    py::ssize_t nearest = 0;
    double nearest_distance = std::numeric_limits<double>::infinity();
    std::vector<py::ssize_t> near_indices;
    std::vector<double> near_distances;
    {
        py::gil_scoped_release release;
        for (py::ssize_t row = 0; row < count; ++row) {
            const double* node = node_data + row * dims;
            double distance = 0.0;
            for (py::ssize_t axis = 0; axis < dims; ++axis) {
                const double delta = node[axis] - sample_data[axis];
                distance += delta * delta;
            }
            if (distance < nearest_distance) {
                nearest_distance = distance;
                nearest = row;
            }
        }
    }
    py::array_t<double> new_point(dims);
    auto* new_data = static_cast<double*>(new_point.request().ptr);
    const double* nearest_data = node_data + nearest * dims;
    const double length = std::sqrt(nearest_distance);
    if (length == 0.0) {
        std::copy(nearest_data, nearest_data + dims, new_data);
    } else {
        const double scale = std::min(step, length) / length;
        for (py::ssize_t axis = 0; axis < dims; ++axis) {
            new_data[axis] = nearest_data[axis] + (sample_data[axis] - nearest_data[axis]) * scale;
        }
    }
    if (search_radius > 0.0) {
        near_indices.reserve(static_cast<std::size_t>(count));
        near_distances.reserve(static_cast<std::size_t>(count));
        const double radius_squared = search_radius * search_radius;
        {
            py::gil_scoped_release release;
            for (py::ssize_t row = 0; row < count; ++row) {
                const double* node = node_data + row * dims;
                double distance = 0.0;
                for (py::ssize_t axis = 0; axis < dims; ++axis) {
                    const double delta = node[axis] - new_data[axis];
                    distance += delta * delta;
                }
                if (distance <= radius_squared) {
                    near_indices.push_back(row);
                    near_distances.push_back(distance);
                }
            }
        }
    }
    py::array_t<std::int64_t> indices(static_cast<py::ssize_t>(near_indices.size()));
    py::array_t<double> distances(static_cast<py::ssize_t>(near_distances.size()));
    auto* index_data = static_cast<std::int64_t*>(indices.request().ptr);
    auto* distance_data = static_cast<double*>(distances.request().ptr);
    for (std::size_t offset = 0; offset < near_indices.size(); ++offset) {
        index_data[offset] = static_cast<std::int64_t>(near_indices[offset]);
        distance_data[offset] = near_distances[offset];
    }
    return py::make_tuple(static_cast<std::int64_t>(nearest), new_point, indices, distances);
}

PYBIND11_MODULE(_planning_cpp, m) {
    m.doc() = "C++ geometry kernels for sampling-based robot planning";
    m.def(
        "nearest_and_steer", &nearest_and_steer,
        py::arg("nodes"), py::arg("sample"), py::arg("step"), py::arg("search_radius") = 0.0);
}
