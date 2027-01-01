#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tatbot_motion {

constexpr double kQuinticPeak = 1.875;
constexpr double kMinSegmentS = 0.25;
constexpr int kFeedforwardWindowTicks = 21;
constexpr double kKnotStepM = 5e-6;
constexpr double kPenUpKnotStepM = 10e-6;
constexpr int kMaxTicks = 250000;
int planner_ticks(double count, const char* path = nullptr);

using RowMatXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using RowMatX3d = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
using RowMatX2d = Eigen::Matrix<double, Eigen::Dynamic, 2, Eigen::RowMajor>;

struct RetimeConfig {
  double corner_accel_m_s2 = 0.010;
  double pen_up_accel_m_s2 = 0.010;
  double touchdown_accel_m_s2 = 0.003;
  double window_s = kFeedforwardWindowTicks * 0.0025;
  double ramp_s = 0.2;
  double final_m = 0.005;
  double angular_accel_rad_s2 = 0.1;
};

struct TimeLawResult {
  Eigen::VectorXd t;
  Eigen::VectorXd s;
};

struct CornerTimeLawResult {
  Eigen::VectorXd s;          // the arc length at each control tick
  int limited_vertices = 0;   // the vertices a corner slows
};

struct PenUpLegResult {
  RowMatX3d p;
  std::vector<double> rot_flat;  // N * 9 row-major
  Eigen::VectorXi chord;
};

inline double domain_sqrt(double x) {
  if (x < 0.0) {
    throw std::domain_error("math domain error");
  }
  return std::sqrt(x);
}

inline double quintic_scalar(double u) noexcept {
  return u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
}

inline double distance_blend_scalar(double u) noexcept {
  const double u2 = u * u;
  const double u4 = u2 * u2;
  return 2.5 * u4 - 3.0 * u4 * u + u4 * u2;
}

inline double s_curve_lift(double ds, double j) noexcept {
  return 0.5 * j * std::pow(6.0 * ds / j, 2.0 / 3.0);
}

inline double s_curve_launch_reach(double vi, double base, double c_next, double ds,
                                   double a, double a_sq, double j) {
  double a_eff = a;
  const double gap = c_next - vi;
  if (gap > 0.0) {
    const double t_gap = 2.0 * j * gap;
    if (t_gap < a_sq) {
      a_eff = domain_sqrt(t_gap);
    }
  }
  const double reach = domain_sqrt(vi * vi + 2.0 * a_eff * ds);
  const double lift = base + s_curve_lift(ds, j);
  return (lift < reach) ? lift : reach;
}

inline void ramp_pass_plain_impl(double* v, const double* cap, const double* step,
                                 const double* acc, const int64_t* jump,
                                 std::size_t n, std::size_t start) {
  std::size_t i = start;
  double vi = v[i];
  while (i + 1 < n) {
    const double reach = domain_sqrt(vi * vi + 2.0 * acc[i] * step[i]);
    const double c_next = cap[i + 1];
    if (reach < c_next) {
      vi = reach;
      v[i + 1] = vi;
      ++i;
    } else {
      vi = c_next;
      v[i + 1] = vi;
      ++i;
      if (c_next >= c_next - 1e-15) {
        i = static_cast<std::size_t>(jump[i]);
        vi = v[i];
      }
    }
  }
}

inline void ramp_pass_jerk_impl(double* v, const double* cap, const double* step,
                                const double* acc, const double* a_sq_list,
                                const double* jerks, const int64_t* jump,
                                std::size_t n, std::size_t start) {
  std::size_t i = start;
  double vi = v[i];
  double base = vi;
  while (i + 1 < n) {
    const double ds = step[i];
    const double a = acc[i];
    const double c_next = cap[i + 1];
    double reach = 0.0;
    if (ds > 0.0) {
      const double j = jerks[i];
      const double room = vi - base;
      if (room > 0.0) {
        double a_eff = a;
        double a_sq = a_sq_list[i];
        const double t_room = 2.0 * j * room;
        if (t_room < a_sq) {
          a_eff = domain_sqrt(t_room);
          a_sq = t_room;
        }
        const double gap = c_next - vi;
        if (gap > 0.0 && 2.0 * j * gap < a_sq) {
          a_eff = domain_sqrt(2.0 * j * gap);
        }
        reach = domain_sqrt(vi * vi + 2.0 * a_eff * ds);
      } else {
        reach = s_curve_launch_reach(vi, base, c_next, ds, a, a_sq_list[i], j);
      }
    } else {
      reach = domain_sqrt(vi * vi + 2.0 * a * ds);
    }
    if (reach < c_next) {
      vi = reach;
      v[i + 1] = vi;
      if (vi >= c_next - 1e-15) {
        base = vi;
      }
      ++i;
    } else {
      vi = c_next;
      v[i + 1] = vi;
      ++i;
      if (c_next >= c_next - 1e-15) {
        i = static_cast<std::size_t>(jump[i]);
        vi = v[i];
        base = vi;
      }
    }
  }
}

// Polyline utilities. Accept fixed-width strokes and column-major charts without copying.
template <typename Derived>
Eigen::VectorXd arc_lengths(const Eigen::MatrixBase<Derived>& poly) {
  const Eigen::Index n = poly.rows();
  if (n == 0) return Eigen::VectorXd();
  Eigen::VectorXd out(n);
  out[0] = 0.0;
  for (Eigen::Index i = 1; i < n; ++i) {
    out[i] = out[i - 1] + (poly.row(i) - poly.row(i - 1)).norm();
  }
  return out;
}

Eigen::VectorXd arc_lengths(const RowMatXd& poly);
double polyline_length(const RowMatXd& poly);
std::pair<RowMatXd, RowMatXd> resample_polyline_by_arclength(const RowMatXd& poly, const Eigen::VectorXd& s);
RowMatXd trim_polyline(const RowMatXd& poly, double from_s);

// Rotations
double rotation_angle(const Eigen::Matrix3d& from, const Eigen::Matrix3d& to);
std::vector<double> align_rotations_flat(const Eigen::Vector3d& a, const RowMatX3d& b_rows);
std::vector<double> rotation_slerp_flat(const Eigen::Matrix3d& r0, const Eigen::Matrix3d& r1,
                                        const Eigen::VectorXd& blend);

// Time laws and retiming
TimeLawResult time_law_impl(double path_length_m, double duration_s, double ease_s,
                            double period_s, double ease_out_s);
std::pair<Eigen::VectorXd, Eigen::VectorXd> polyline_turn_angles(const RowMatXd& poly);
Eigen::VectorXd corner_speed_limits(const Eigen::VectorXd& arc, const Eigen::VectorXd& turn,
                                    double cruise, double accel, double window_s, int iterations = 40);
Eigen::VectorXd accel_limited_speeds_impl(const Eigen::VectorXd& arc, const Eigen::VectorXd& caps,
                                          const Eigen::VectorXd& accel,
                                          bool has_v_start, double v_start,
                                          bool has_v_end, double v_end,
                                          bool has_jerk, const Eigen::VectorXd& jerk);
RowMatX3d rotation_rates_flat(const double* rot_flat, int n_rot, const Eigen::VectorXd& arc,
                              const Eigen::VectorXd* rotation_arc);
Eigen::VectorXd rotary_speed_limits(const Eigen::VectorXd& arc, const RowMatX3d& rates,
                                    double cruise, double alpha, double window_s, int iterations = 40);
Eigen::VectorXd budgeted_speed_profile(const Eigen::VectorXd& knots, const Eigen::VectorXd& caps,
                                       const Eigen::VectorXd& accel, const RetimeConfig& retime,
                                       bool has_v_start, double v_start,
                                       bool has_v_end, double v_end,
                                       const double* rot_flat, int n_rot,
                                       double cruise, const Eigen::VectorXd* rotation_arc,
                                       double omega_max);
CornerTimeLawResult corner_time_law_impl(const RowMatXd& poly, double cruise, double ease_s,
                                         double period_s, const RetimeConfig& retime,
                                         double ease_out_s, const double* rot_flat, int n_rot,
                                         double omega_max);
RowMatXd feedforward_impl(const RowMatXd& p, double period_s, int window_ticks = kFeedforwardWindowTicks);
PenUpLegResult pen_up_leg_impl(const RowMatX3d& points, const Eigen::Matrix3d& r_from,
                               const Eigen::Matrix3d& r_to, const Eigen::VectorXd& speed_caps,
                               const RetimeConfig& retime, double period_s,
                               bool gentle_start, bool gentle_end, double omega_max);

}  // namespace tatbot_motion
