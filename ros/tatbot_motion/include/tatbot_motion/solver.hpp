#pragma once

#include <functional>
#include <map>

#include "tatbot_motion/clik_solver.hpp"
#include "tatbot_motion/stroke_geometry.hpp"

namespace tatbot_motion {

class NativeKinematics;

struct SolveConfig {
  double dt, knot_rate, damping, kp, ko, margin;
  double max_tip, max_axis, down_speed, up_speed;
  int retries;
};

struct MotionPage {
  Eigen::Matrix4d base, inverse;
  std::array<double, 4> extent;
  RowMatXd coeffs;
  bool curved;
  std::pair<Eigen::Vector3d, double> normal_and_gap(const Eigen::Vector3d& point) const;
};

struct TravelConfig {
  RetimeConfig retime;
  double standoff, lift_first, lift_speed, descend_speed, final_speed, travel_speed, omega;
};

struct StrokeInput {
  MotionPage page;
  TravelConfig travel;
  RowMatX3d poly, normals;
  std::optional<RowMatX3d> axes;
  Eigen::Matrix3d pen_rotation;
  double cruise, start_arc, settle, min_ease, ease, short_fraction;
  FlyConfig fly;
  bool fly_start, fly_end, hop;
};

struct RetryGroup {
  std::string name;
  GroupScales scales{1., 1.};
  std::optional<SlowdownPeak> speed, lag;
};

struct RetryGroups {
  std::map<std::string, int> ids;
  std::vector<RetryGroup> groups;

  int id(const std::string& name);
  double scale(int id) const { return groups.at(id).scales.current; }
};

enum class SolveFailure { NonfiniteJoint, JointLimit, JointSpeed, TipTracking, AxisTracking, FlightGuard, DepthBound };

struct SolveRefusal {
  SolveFailure kind;
  std::string message;
  Eigen::Index sample = -1, joint = -1;  // control row and model joint when applicable
};

struct SolveResult {
  std::vector<std::string> joint_names;
  double knot_rate_hz = 0.;
  Eigen::VectorXd times, arc;
  LegIds phase;
  KnotSamples knots;
  Eigen::Index samples = 0;
  double speed = 0.;
  ErrorPeak tip{}, axis{};
  std::optional<double> fly_end;
  std::optional<SolveRefusal> refusal;

  bool ok() const noexcept { return !refusal && times.size() != 0; }
  double duration_s() const noexcept { return times.size() ? times[times.size() - 1] : 0.; }
  void reject_joint(const ClikTrackOutput& track, const Eigen::VectorXd& start,
                    const Eigen::VectorXd& lower, const Eigen::VectorXd& upper);
  void reject_speed(int tries, const std::map<std::string, double>& over);
  void check_tracking(const SolveConfig& config);
  void reject_depth(const DepthBoundError& error);
};

using LegBuilder = std::function<std::vector<MotionLeg>(RetryGroups&)>;
using ControlCheck = std::function<void(const RowMatXd&)>;

SolveResult solve_motion(const NativeKinematics& kin, const Eigen::VectorXd& q, const Eigen::Matrix4d& seed,
                         const SolveConfig& config, const LegBuilder& build, bool free_yaw,
                         const ControlCheck& check);

struct StrokeResult {
  SolveResult plan;
  std::optional<SolveRefusal> refused_flight;
  void resolve_ends(StrokeEnds& ends) const;
};

struct FlightRefused : std::runtime_error {
  using std::runtime_error::runtime_error;
};

StrokeResult solve_stroke(const NativeKinematics& kin, const Eigen::VectorXd& q, const Eigen::Matrix4d& seed,
                          const SolveConfig& config, StrokeInput stroke, bool free_yaw_fallback,
                          const ControlCheck& check);

}  // namespace tatbot_motion
