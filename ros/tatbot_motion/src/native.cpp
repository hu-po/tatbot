#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "clik_native.hpp"
#include "collision_native.hpp"
#include "surface_native.hpp"
#include "timelaw_native.hpp"

namespace py = pybind11;
using namespace tatbot_motion;

namespace {

py::array_t<double> ramp_pass_plain_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> v_in,
    py::array_t<double, py::array::c_style | py::array::forcecast> cap,
    py::array_t<double, py::array::c_style | py::array::forcecast> step,
    py::array_t<double, py::array::c_style | py::array::forcecast> acc,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> jump,
    std::size_t start) {
  const std::size_t n = static_cast<std::size_t>(v_in.size());
  py::array_t<double> out(n);
  std::copy(v_in.data(), v_in.data() + n, out.mutable_data());
  double* v_ptr = out.mutable_data();
  const double* cap_ptr = cap.data();
  const double* step_ptr = step.data();
  const double* acc_ptr = acc.data();
  const int64_t* jump_ptr = jump.data();
  {
    py::gil_scoped_release release;
    ramp_pass_plain_impl(v_ptr, cap_ptr, step_ptr, acc_ptr, jump_ptr, n, start);
  }
  return out;
}

py::array_t<double> ramp_pass_jerk_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> v_in,
    py::array_t<double, py::array::c_style | py::array::forcecast> cap,
    py::array_t<double, py::array::c_style | py::array::forcecast> step,
    py::array_t<double, py::array::c_style | py::array::forcecast> acc,
    py::array_t<double, py::array::c_style | py::array::forcecast> a_sq,
    py::array_t<double, py::array::c_style | py::array::forcecast> jerks,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> jump,
    std::size_t start) {
  const std::size_t n = static_cast<std::size_t>(v_in.size());
  py::array_t<double> out(n);
  std::copy(v_in.data(), v_in.data() + n, out.mutable_data());
  double* v_ptr = out.mutable_data();
  const double* cap_ptr = cap.data();
  const double* step_ptr = step.data();
  const double* acc_ptr = acc.data();
  const double* a_sq_ptr = a_sq.data();
  const double* jerks_ptr = jerks.data();
  const int64_t* jump_ptr = jump.data();
  {
    py::gil_scoped_release release;
    ramp_pass_jerk_impl(v_ptr, cap_ptr, step_ptr, acc_ptr, a_sq_ptr, jerks_ptr, jump_ptr, n, start);
  }
  return out;
}

py::array_t<double> unfold_grid_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> p3,
    int si, int sj) {
  if (p3.ndim() != 3 || p3.shape(2) != 3) {
    throw std::invalid_argument("p3 must have shape (ny, nx, 3)");
  }
  const int ny = static_cast<int>(p3.shape(0));
  const int nx = static_cast<int>(p3.shape(1));
  if (ny < 2 || nx < 2 || si < 0 || si > ny - 2 || sj < 0 || sj > nx - 2) {
    throw std::invalid_argument("invalid grid dimensions or seed cell");
  }
  py::array_t<double> out({ny, nx, 2});
  const double* p3_ptr = p3.data();
  double* out_ptr = out.mutable_data();
  {
    py::gil_scoped_release release;
    unfold_grid_impl(p3_ptr, ny, nx, si, sj, out_ptr);
  }
  return out;
}

}  // namespace

PYBIND11_MODULE(_native, m) {
  m.doc() = "Native C++ Pinocchio/Coal/Eigen kernels for tatbot_motion (GIL-free)";

  m.def("ramp_pass_plain", &ramp_pass_plain_py);
  m.def("ramp_pass_jerk", &ramp_pass_jerk_py);
  m.def("unfold_grid", &unfold_grid_py);

  py::class_<ClikTrackOutput>(m, "ClikTrackOutput")
      .def_readonly("status", &ClikTrackOutput::status)
      .def_readonly("error_sample", &ClikTrackOutput::error_sample)
      .def_readonly("error_joint", &ClikTrackOutput::error_joint)
      .def_readonly("error_val", &ClikTrackOutput::error_val)
      .def_readonly("q", &ClikTrackOutput::q)
      .def_readonly("qd", &ClikTrackOutput::qd)
      .def_readonly("tip", &ClikTrackOutput::tip)
      .def_readonly("model_error_m", &ClikTrackOutput::model_error_m)
      .def_readonly("orientation_error_rad", &ClikTrackOutput::orientation_error_rad);

  py::class_<NativeKinematics::IkResult>(m, "IkResult")
      .def_readonly("ok", &NativeKinematics::IkResult::ok)
      .def_readonly("q", &NativeKinematics::IkResult::q)
      .def_readonly("err_m", &NativeKinematics::IkResult::err_m)
      .def_readonly("err_rad", &NativeKinematics::IkResult::err_rad);

  py::class_<NativeKinematics>(m, "NativeKinematics")
      .def(py::init<const std::string&, const std::vector<std::string>&, const std::vector<int>&,
                    const std::string&, const std::string&, bool, const Eigen::VectorXd&,
                    const Eigen::VectorXd&, double, double>())
      .def("clik_track",
           [](const NativeKinematics& self,
              const Eigen::VectorXd& q0,
              const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& p,
              const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& v,
              py::array_t<double, py::array::c_style | py::array::forcecast> rot,
              double period_s, double damping, double kp, double ko, double margin,
              bool free_yaw, int free_yaw_from) {
             if (rot.ndim() != 3 || rot.shape(1) != 3 || rot.shape(2) != 3) {
               throw std::invalid_argument("rot must have shape (N, 3, 3)");
             }
             const int n_samples = static_cast<int>(p.rows());
             const double* rot_ptr = rot.data();
             py::gil_scoped_release release;
             return self.clik_track(q0, p, v, rot_ptr, n_samples, period_s, damping,
                                    kp, ko, margin, free_yaw, free_yaw_from);
           })
      .def("depth_sensitivity",
           [](const NativeKinematics& self,
              const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& q_rows,
              const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& axes,
              double damping) {
             py::gil_scoped_release release;
             return self.depth_sensitivity(q_rows, axes, damping);
           })
      .def("solve_ik",
           [](const NativeKinematics& self, const Eigen::Matrix4d& target,
              const Eigen::VectorXd& q_seed, int iterations, double damping,
              double tol_m, double tol_rad, double margin_rad) {
             py::gil_scoped_release release;
             return self.solve_ik(target, q_seed, iterations, damping, tol_m, tol_rad, margin_rad);
           })
      .def("solve_ik_5dof",
           [](const NativeKinematics& self, const Eigen::Matrix4d& target,
              const Eigen::VectorXd& q_seed, const Eigen::VectorXd& posture_target,
              int iterations, double damping, double tol_m, double tol_rad,
              double margin_rad, double posture_step) {
             py::gil_scoped_release release;
             return self.solve_ik_5dof(target, q_seed, posture_target, iterations, damping,
                                       tol_m, tol_rad, margin_rad, posture_step);
           });

  py::class_<ObstaclePart>(m, "ObstaclePart");

  py::class_<PathCheckResult>(m, "PathCheckResult")
      .def_readonly("self_refused", &PathCheckResult::self_refused)
      .def_readonly("self_dist", &PathCheckResult::self_dist)
      .def_readonly("self_raw", &PathCheckResult::self_raw)
      .def_readonly("self_body_a", &PathCheckResult::self_body_a)
      .def_readonly("self_body_b", &PathCheckResult::self_body_b)
      .def_readonly("self_row", &PathCheckResult::self_row)
      .def_readonly("obs_refused", &PathCheckResult::obs_refused)
      .def_readonly("obs_dist", &PathCheckResult::obs_dist)
      .def_readonly("obs_raw", &PathCheckResult::obs_raw)
      .def_readonly("obs_body_a", &PathCheckResult::obs_body_a)
      .def_readonly("obs_name", &PathCheckResult::obs_name)
      .def_readonly("obs_row", &PathCheckResult::obs_row);

  py::class_<NativeCollisionScene>(m, "NativeCollisionScene")
      .def(py::init<const std::string&>())
      .def("add_arm", &NativeCollisionScene::add_arm)
      .def("add_body", &NativeCollisionScene::add_body)
      .def("set_self_pairs", &NativeCollisionScene::set_self_pairs)
      .def("clear_slot", &NativeCollisionScene::clear_slot)
      .def("set_slot_parts", &NativeCollisionScene::set_slot_parts)
      .def_static("make_part", &NativeCollisionScene::make_part)
      .def("version", &NativeCollisionScene::version)
      .def("check_path",
           [](const NativeCollisionScene& self, const std::string& arm,
              const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& rows,
              double step_rad, const Eigen::VectorXd& floors, double self_slack_m,
              double obstacle_margin_m, bool check_tool) {
             py::gil_scoped_release release;
             return self.check_path(arm, rows, step_rad, floors, self_slack_m, obstacle_margin_m, check_tool);
           })
      .def("pose_clearance_m",
           [](const NativeCollisionScene& self, const std::string& arm,
              const Eigen::VectorXd& q, const Eigen::VectorXd& floors,
              double obstacle_margin_m, bool check_tool) {
             py::gil_scoped_release release;
             return self.pose_clearance_m(arm, q, floors, obstacle_margin_m, check_tool);
           });
}
