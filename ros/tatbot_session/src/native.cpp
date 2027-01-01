// What calibration calls from Python, and nothing else: it must measure and stand with the code the session draws with.
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "../../cmake/numpy_abi.hpp"
#include "tatbot_session/gauge.hpp"
#ifndef TATBOT_NO_PINOCCHIO
#include "tatbot_motion/clik_native.hpp"
#include "tatbot_session/ready_planner.hpp"
#endif

namespace py = pybind11;
using NoGil = py::call_guard<py::gil_scoped_release>;

PYBIND11_MODULE(_native, m) {
  tatbot::check_numpy_abi();
  m.def("fit_plane_irls", [](const Eigen::MatrixX3d& points) -> py::object {
    const auto plane = tatbot_session::fit_plane_irls(points);
    if (!plane) return py::none();
    py::array_t<bool> keep(static_cast<py::ssize_t>(plane->keep.size()));
    std::copy(plane->keep.begin(), plane->keep.end(), keep.mutable_data());
    return py::make_tuple(plane->c, plane->n, plane->residuals, keep);
  });
  m.def("fit_quadric_curved",
        [](const Eigen::MatrixX3d& paper, const Eigen::Vector3d& c, const Eigen::Vector3d& n, const Eigen::Vector3d& tip,
           double min_points, double core_m, const std::optional<Eigen::Vector3d>& axis_cam, double ring_m,
           double min_axis_cos, double max_quad_turn_cos, double max_k0_m)
            -> std::optional<std::tuple<Eigen::Vector3d, Eigen::Vector3d, double, Eigen::MatrixX3d>> {
          const auto skin = tatbot_session::fit_quadric_curved(paper, c, n, tip, min_points, core_m, axis_cam, ring_m,
                                                               min_axis_cos, max_quad_turn_cos, max_k0_m);
          if (!skin) return std::nullopt;
          return std::make_tuple(skin->c, skin->n, skin->rms, skin->patch);
        },
        py::arg("paper"), py::arg("c"), py::arg("n"), py::arg("tip"), py::arg("min_points"), py::arg("core_m"),
        py::arg("axis_cam") = std::nullopt, py::arg("ring_m") = 0.012, py::arg("min_axis_cos") = 0.259,
        py::arg("max_quad_turn_cos") = 0.766, py::arg("max_k0_m") = 0.010, NoGil());

#ifndef TATBOT_NO_PINOCCHIO
  m.def("pen_up_joint_move",
        [](const tatbot_motion::NativeKinematics& kin, const std::vector<int>& lifting_indices, const Eigen::VectorXd& q_from,
           const Eigen::VectorXd& q_to, double max_rad_s, double rate_hz) {
          auto way = tatbot_session::pen_up_joint_move(kin, lifting_indices, q_from, q_to, max_rad_s, rate_hz);
          return std::make_tuple(std::move(way.t), std::move(way.q), std::move(way.qd), std::move(way.tip));
        },
        py::arg("kin"), py::arg("lifting_indices"), py::arg("q_from"), py::arg("q_to"), py::arg("max_rad_s"),
        py::arg("rate_hz"), NoGil());
#endif
}
