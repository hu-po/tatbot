// What calibration, the art pipeline and the simulator call from Python. The session links the library itself.
#include <algorithm>
#include <limits>
#include <optional>
#include <tuple>

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "../../cmake/numpy_abi.hpp"
#ifndef TATBOT_NO_PINOCCHIO
#include "tatbot_motion/arm_model.hpp"
#include "tatbot_motion/clik_native.hpp"
#include "tatbot_motion/collision_guard.hpp"
#include "tatbot_motion/collision_native.hpp"
#include "tatbot_motion/pen_up.hpp"
#endif
#include "tatbot_motion/guard_geometry.hpp"
#include "tatbot_motion/motion_config.hpp"
#include "tatbot_motion/plan_native.hpp"
#include "tatbot_motion/stroke_inputs.hpp"
#include "tatbot_motion/surface_chart.hpp"
#include "tatbot_motion/height_fit.hpp"
#include "tatbot_motion/surface_native.hpp"
#include "tatbot_motion/timelaw_native.hpp"

namespace py = pybind11;
using namespace tatbot_motion;

namespace {

// C-contiguous arrays can still be unaligned views of packed buffers.
using DoubleInput = py::array_t<double, py::array::c_style | py::array::forcecast |
                                        py::detail::npy_api::NPY_ARRAY_ALIGNED_>;
using NoGil = py::call_guard<py::gil_scoped_release>;

void bind_surface(py::module_& m) {
  m.def("fit_height", [](const RowMatX3d& points) {
    auto field = fit_height({points, Eigen::VectorXd::Ones(points.rows()), std::vector<int>(std::size_t(points.rows()), 0)}, 0.).field;
    return std::make_tuple(field.extent, std::move(field.coeffs), field.stiffness);
  }, NoGil());
  m.def("heightfield_eval_grad", &heightfield_eval_grad, NoGil());
  m.def("unfold_chart", [](const std::array<double, 4>& extent, const RowMatXd& coeffs, double step, double margin) {
    auto chart = unfold_chart(extent, coeffs, step, margin);
    return std::make_tuple(chart.x0, chart.y0, chart.step, std::move(chart.u), std::move(chart.v));
  }, NoGil());
  m.def("chart_to_chart", &chart_to_chart_impl, NoGil());
  m.def("chart_to_plane", &chart_to_plane_impl, NoGil());
  m.def("surface_feet", [](const std::array<double, 4>& extent, const RowMatXd& coeffs, bool flat,
                           const RowMatX3d& local) {
    auto res = surface_feet_impl(extent, coeffs, flat, local);
    return std::make_tuple(std::move(res.xy), std::move(res.gaps), std::move(res.normals));
  }, NoGil());
}

// A stroke as the planner draws it, for the ink compiler's dose count and the duration estimates.
void bind_strokes(py::module_& m) {
  py::class_<RetimeConfig>(m, "RetimeConfig").def(py::init<double, double, double, double, double, double, double>());
  py::class_<FlyConfig>(m, "FlyConfig")
      .def(py::init<double, double, double, double, double>())
      .def_readonly("band_m", &FlyConfig::band_m);
  m.def("blend_corners", &blend_corners_impl, NoGil());
  m.def("corner_blend_m", &corner_blend_m);
  m.def("corner_time_law", [](const RowMatXd& poly, double cruise, double ease_s, double period_s, const RetimeConfig& retime) {
    auto law = corner_time_law_impl(poly, cruise, ease_s, period_s, retime, std::numeric_limits<double>::quiet_NaN(),
                                    nullptr, 0, 0.);
    return std::make_tuple(std::move(law.s), law.limited_vertices);
  }, NoGil());
  m.def("flying_law", [](const RowMatXd& poly, double cruise, double period_s, const RetimeConfig& retime, double stop_ease_s,
                         const FlyConfig& fly, bool fly_start, bool fly_end) {
    auto law = flying_law_impl(poly, cruise, period_s, retime, stop_ease_s, fly, fly_start, fly_end);
    return std::make_tuple(std::move(law.s), std::move(law.lift), law.s0, law.limited_vertices);
  }, NoGil());
  m.def("stroke_ends", [](const FlyConfig& fly, const RowMatX2d& xy, const std::optional<Eigen::Vector2d>& clear,
                          double cruise, bool start, bool end) {
    const auto ends = stroke_ends(fly, polyline_length(xy), xy, Eigen::VectorXd::Zero(xy.rows()), clear, cruise, start, end);
    return std::make_pair(ends.start, ends.end);
  }, NoGil());
  m.def("pen_up_leg", [](const RowMatX3d& points, const Eigen::VectorXd& speed_caps, const RetimeConfig& retime,
                         double period_s, bool gentle_start, bool gentle_end) {
    const Eigen::Matrix3d still = Eigen::Matrix3d::Identity();
    return pen_up_leg_impl(points, still, still, speed_caps, retime, period_s, gentle_start, gentle_end, 0.).p;
  }, NoGil());
  m.def("probe_travel_m", &probe_travel_m_impl);
  m.def("validate_motion_yaml", [](const std::string& yaml_text, const std::string& label) {
    // The mapping validator also serves non-planning consumers with partial profiles.
    MotionConfig::parse_yaml(yaml_text, label, false);
    return true;
  });
}

void bind_station(py::module_& m) {
  py::class_<CapSupport>(m, "CapSupport")
      .def(py::init([](std::string slot, const Eigen::Matrix4d& support, double diameter, double height,
                       double seat, bool present) {
        return CapSupport{std::move(slot), support, diameter, height, seat, present};
      }));
  py::class_<PaletteGeometry>(m, "PaletteGeometry")
      .def(py::init([](PaletteFrames frames, std::vector<CapSupport> caps,
                       std::optional<Eigen::Vector3d> ball, std::string source) {
        return PaletteGeometry{std::move(frames), std::move(caps), std::move(ball), std::move(source)};
      }));
  m.def("station_zones", &palette_zones, NoGil());
  m.def("station_square", &square_to_palette, NoGil());
  m.def("station_cap_rims", &cap_rims, NoGil());
  m.def("station_rinse", &rinse_zones, NoGil());
  m.def("station_obstacles", &station_obstacles, NoGil());
  m.def("station_guard", &station_guard, NoGil());
}

#ifndef TATBOT_NO_PINOCCHIO
void bind_arm(py::module_& m) {
  py::class_<NativeKinematics::IkResult>(m, "IkResult")
      .def_readonly("ok", &NativeKinematics::IkResult::ok)
      .def_readonly("q", &NativeKinematics::IkResult::q)
      .def_readonly("err_m", &NativeKinematics::IkResult::err_m);
  py::class_<NativeKinematics>(m, "NativeKinematics")
      .def(py::init([](const std::string& repo, const std::string& arm, std::string urdf_xml, const std::string& base) {
        return std::make_unique<NativeKinematics>(kinematics_spec(repo, arm, std::move(urdf_xml), base));
      }))
      .def_property_readonly("lower", &NativeKinematics::lower)
      .def_property_readonly("upper", &NativeKinematics::upper)
      .def("solve_ik", &NativeKinematics::solve_ik, NoGil())
      .def("fk", &NativeKinematics::fk)
      .def("frame", &NativeKinematics::frame);

  // Pen-up travel to a tool pose, as tatbot_motion.plan.Trajectory's fields.
  m.def("plan_travel", [](const NativeKinematics& kin, const Eigen::VectorXd& q, const std::string& motion_yaml,
                          const Eigen::Matrix4d& target, std::vector<Eigen::Vector3d> via) {
    SolveResult res;
    {
      py::gil_scoped_release release;
      const auto motion = MotionConfig::parse_yaml(motion_yaml, "motion.yaml");
      const auto config = solve_settings(motion);
      res = plan_travel(kin, q, config, travel_settings(motion, config.dt), {target, std::move(via)});
    }
    if (res.refusal) {
      PyErr_SetString(py::module_::import("tatbot_motion.clik").attr("PlanError").ptr(), res.refusal->message.c_str());
      throw py::error_already_set();
    }
    if (!res.ok()) throw std::logic_error("missing native trajectory");
    py::array_t<std::uint8_t> phase(res.phase.size());
    std::copy(res.phase.begin(), res.phase.end(), phase.mutable_data());
    return py::make_tuple(res.times, res.knots.q, res.knots.qd, res.knots.tip, res.arc, phase);
  });
}

void bind_collision(py::module_& m) {
  py::class_<ObstaclePart>(m, "ObstaclePart");
  py::class_<PartGapResult>(m, "PartGapResult")
      .def_readonly("distance_m", &PartGapResult::distance_m)
      .def_readonly("body_a", &PartGapResult::body_a)
      .def_readonly("body_b", &PartGapResult::body_b)
      .def_readonly("row", &PartGapResult::row)
      .def_readonly("raw_m", &PartGapResult::raw_m);
  py::class_<CollisionGuard>(m, "CollisionGuard")
      .def_static("from_rest", &CollisionGuard::from_rest, py::keep_alive<0, 1>(), NoGil())
      .def_readonly("self_floors", &CollisionGuard::self_floors)
      .def("refusal_for_path", [](const CollisionGuard& guard, const DoubleInput& path) -> std::optional<std::string> {
        if (path.ndim() && !path.shape(0)) return std::nullopt;
        if (path.ndim() != 2) return guard.invalid_path();
        const RowMatXd rows = Eigen::Map<const RowMatXd>(path.data(), path.shape(0), path.shape(1));
        py::gil_scoped_release release;
        return guard.refusal_for_path(rows);
      });
  py::class_<NativeCollisionScene>(m, "NativeCollisionScene")
      .def_static("from_urdf", &NativeCollisionScene::from_urdf, NoGil())
      .def("configure_arm", &NativeCollisionScene::configure_arm)
      .def("self_pairs", &NativeCollisionScene::self_pairs)
      .def("frame_pose", &NativeCollisionScene::frame_pose)
      .def("body_name", &NativeCollisionScene::body_name)
      .def_static("compile_parts", &NativeCollisionScene::compile_parts, NoGil())
      .def("replace_slot", &NativeCollisionScene::replace_slot, NoGil())
      .def("pose_clearance_m", &NativeCollisionScene::pose_clearance_m, NoGil())
      .def("self_gaps", &NativeCollisionScene::self_gaps, NoGil())
      .def("parts_clearances", &NativeCollisionScene::parts_clearances, NoGil());
}
#endif

}  // namespace

void bind_obstacles(py::module_& m);

PYBIND11_MODULE(_native, m) {
  tatbot::check_numpy_abi();
  m.doc() = "tatbot_motion's planner and collision library for the Python that is left";
  bind_obstacles(m);
  bind_surface(m);
  bind_strokes(m);
  bind_station(m);
#ifndef TATBOT_NO_PINOCCHIO
  bind_arm(m);
  bind_collision(m);
#endif
}
