#pragma once

#include <Eigen/Dense>
#include <array>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tatbot_motion/surface_native.hpp"
#include "tatbot_motion/timelaw_native.hpp"

namespace tatbot_motion {

constexpr double kBlendTurnRad = 5.0 * 3.14159265358979323846 / 180.0;
constexpr double kHopStepM = 0.0005;

struct DepthBoundError : public std::runtime_error {
  double min_height_m = 0.0;
  double max_depth_m = 0.0;
  DepthBoundError(const std::string& msg, double min_h, double max_d)
      : std::runtime_error(msg), min_height_m(min_h), max_depth_m(max_d) {}
};

struct FlyConfig {
  double band_m = 0.0015;
  double clear_m = 0.0015;
  double glide_m = 0.003;
  double inset_m = 0.0015;
  double ease_s = 1.0;

  double height_m() const noexcept { return band_m + clear_m; }
  double run_m(double cruise) const noexcept { return 0.5 * cruise * ease_s + glide_m - inset_m; }
};

struct FlyingLawResult {
  RowMatXd path;
  Eigen::VectorXd s;
  Eigen::VectorXd lift;
  double s0 = 0.0;
  int limited_vertices = 0;
};

// Plan-time depth bound interlock (ros/README.md section 8)
double check_depth_bound_plane(const RowMatX3d& tip, const Eigen::Matrix4d& base_from_page,
                               double max_depth_m);
double check_depth_bound_surface(const RowMatX3d& tip, const Eigen::Matrix4d& base_from_page,
                                 const std::array<double, 4>& extent, const RowMatXd& coeffs,
                                 double max_depth_m);

RowMatX3d directions_along(const RowMatXd& poly, const RowMatX3d& vectors,
                                  const Eigen::VectorXd& distances);

struct StrokeVertices {
  RowMatX2d xy;
  Eigen::VectorXd lift, address;
};

Eigen::VectorXd interp_vertices(const Eigen::VectorXd& target, const Eigen::VectorXd& source,
                                const Eigen::VectorXd& values);
StrokeVertices subdivide_curved(const RowMatX2d& xy, const Eigen::VectorXd& lift,
                                const Eigen::VectorXd& address, double step_m);

// The entry replaces the last travel point. Only the sampled descent arc
// needs surface clearance correction. An unrounded approach returns nullopt.
struct ApproachCorner {
  Eigen::Vector3d entry;
  RowMatX3d arc;
  bool append_final;
};

std::optional<ApproachCorner> blend_approach_corner(const Eigen::Vector3d& previous,
                                                    const Eigen::Vector3d& stand,
                                                    const Eigen::Vector3d& final_point,
                                                    const Eigen::Vector3d& normal, int samples = 4);

// Polyline corner rounding, Epanechnikov arc smoothing, PenLean axes, Bezier hop, probe travel
std::pair<RowMatX2d, Eigen::VectorXd> blend_corners_impl(const RowMatX2d& points, double radius_m);
RowMatX3d smooth_along_impl(const RowMatX3d& v, const Eigen::VectorXd& arc, double half_m);
RowMatX3d pen_lean_axes_impl(const RowMatX3d& normals, const Eigen::Vector3d& square,
                             const Eigen::VectorXd* arc, double max_deg, double smooth_m);
RowMatX3d hop_via_impl(const Eigen::Vector3d& p_from, const Eigen::Vector3d& up_from,
                       const Eigen::Vector3d& p_to, const Eigen::Vector3d& up_to,
                       double rise_m, double step_m = kHopStepM);
double probe_travel_m_impl(const Eigen::Vector3d& direction, double prior_distance_m,
                           double axial_cap_m, double lateral_cap_m);
Eigen::VectorXd end_tangent(const RowMatXd& poly, bool first);

FlyingLawResult flying_law_impl(const RowMatXd& poly, double cruise, double period_s,
                                const RetimeConfig& retime, double stop_ease_s,
                                const FlyConfig& fly, bool fly_start, bool fly_end);

// One group of control ticks from a CLIK solve. The speed-only scale is
// tracked separately so a lag retry cannot lower its own pen-down floor.
struct SlowdownPeak {
  double ratio;
  Eigen::Index ticks;
};

struct GroupScales {
  double current, speed_only;
};

struct LagFloors {
  double pen_up, pen_down, pen_down_factor;
};

std::optional<GroupScales> speed_slowdown(GroupScales scales, SlowdownPeak peak,
                                          std::optional<SlowdownPeak> previous);
std::optional<double> lag_slowdown(GroupScales scales, SlowdownPeak peak, std::optional<SlowdownPeak> previous,
                                   bool pen_down, LagFloors floors);

// Rotations are row-major 3x3 blocks. Phase, slowdown group ID and depth axis
// can each be constant (one row) or sampled at every tick of a leg.
using RotationRows = Eigen::Matrix<double, Eigen::Dynamic, 9, Eigen::RowMajor>;
using LegIds = Eigen::Matrix<Eigen::Index, Eigen::Dynamic, 1>;

using PenRows = Eigen::Array<bool, Eigen::Dynamic, 1>;

struct JointSpeedCheck {
  double peak_rad_s;
  Eigen::VectorXd ratios;
};

struct ErrorPeak {
  double value;
  Eigen::Index row;
};

struct TrackingCheck {
  ErrorPeak tip_m, orientation_rad;
  std::optional<Eigen::VectorXd> ratios;  // only when a lag retry is needed and available
};

JointSpeedCheck joint_speed_check(Eigen::Ref<const RowMatXd> qd, const std::vector<int>& revolute,
                                  const PenRows& pen, double pen_down_rad_s, double pen_up_rad_s);
TrackingCheck tracking_check(Eigen::Ref<const Eigen::VectorXd> model_error_m,
                             Eigen::Ref<const Eigen::VectorXd> orientation_error_rad,
                             double max_error_m, double max_orientation_rad, bool can_retry);

struct GroupRetry {
  GroupScales scales;
  std::optional<SlowdownPeak> previous;
};

struct GroupDecision {
  SlowdownPeak peak{};
  bool pen_down = false;
  std::optional<GroupScales> update;
};

// Indexed by the same group IDs as MotionRows. Groups absent on this retry
// have zero ticks. Supply lag floors only for a tracking-error retry.
std::vector<GroupDecision> group_slowdowns(const LegIds& groups, const PenRows& pen, const Eigen::VectorXd& ratio,
                                            const std::vector<GroupRetry>& state, std::optional<LagFloors> floors);

struct MotionLeg {
  RowMatX3d p;
  RotationRows rot;
  bool pen;
  LegIds phase, group;
  std::optional<Eigen::VectorXd> arc;
  std::optional<RowMatX3d> axis;
};

struct MotionRows {
  RowMatX3d p;
  RotationRows rot;
  PenRows pen;
  LegIds phase, group;
  Eigen::VectorXd arc;
  std::optional<RowMatX3d> axis;
};

MotionRows assemble_legs(const Eigen::Matrix4d& seed, const std::vector<MotionLeg>& legs);

// Continuous trajectory channels sampled at a common set of controller times.
struct KnotSamples {
  RowMatXd q, qd, tip;
  std::optional<RowMatXd> axis, dq_dh;
};

KnotSamples sample_knots(Eigen::Ref<const Eigen::VectorXd> ticks, Eigen::Ref<const Eigen::VectorXd> times,
                         Eigen::Ref<const RowMatXd> q, Eigen::Ref<const RowMatXd> qd,
                         Eigen::Ref<const RowMatXd> tip, const std::optional<RowMatXd>& axis,
                         const std::optional<RowMatXd>& dq_dh);

struct SampledTrajectory {
  Eigen::VectorXd times, arc;
  LegIds phase;
  KnotSamples knots;
  std::optional<Eigen::Index> finish_knot;
};

// Reuse the same grid for raw control ticks and a change of controller knot rate.
SampledTrajectory resample_trajectory(
    Eigen::Ref<const Eigen::VectorXd> ticks, double rate, Eigen::Ref<const RowMatXd> q,
    Eigen::Ref<const RowMatXd> qd, Eigen::Ref<const RowMatXd> tip, Eigen::Ref<const Eigen::VectorXd> arc,
    const LegIds& phase, const std::optional<RowMatXd>& axis, const std::optional<RowMatXd>& dq_dh,
    std::optional<Eigen::Index> finish_knot = std::nullopt);

// Trim ramps (quintic height offset along depth axis)
struct TrimRamp {
  double t0_s = 0.0;
  double span_s = 0.0;
  double from_m = 0.0;
  double to_m = 0.0;
};

Eigen::VectorXd trim_value_impl(const Eigen::VectorXd& t, double start_m,
                                const std::vector<TrimRamp>& ramps);
Eigen::VectorXd trim_rate_impl(const Eigen::VectorXd& t, const std::vector<TrimRamp>& ramps);

}  // namespace tatbot_motion
