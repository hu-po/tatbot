#pragma once

#include "tatbot_motion/solver.hpp"

namespace tatbot_motion {

struct TravelRequest {
  Eigen::Matrix4d base_from_tcp;
  // Intermediate positions only, in the base frame. Includes any sampled hop.
  std::vector<Eigen::Vector3d> via;
};

struct LiftRequest {
  Eigen::Vector3d direction;
  double distance_m;
  std::optional<double> speed_m_s;
};

SolveResult plan_travel(const NativeKinematics& kin, const Eigen::VectorXd& q, const SolveConfig& config,
                        const TravelConfig& travel, const TravelRequest& request);
SolveResult plan_lift(const NativeKinematics& kin, const Eigen::VectorXd& q, const SolveConfig& config,
                      const TravelConfig& travel, const LiftRequest& request);

inline constexpr double kTouchJoinM = .0002;

struct TouchConfig {
  double settle_s, fast_m_s, slow_m_s, slow_above_m, search_m, max_travel_m;
  double wiggle_amplitude_m, wiggle_hz;
};

struct TouchRequest {
  Eigen::Matrix4d start_base_from_tcp;
  Eigen::Vector3d direction;
  double max_travel_m;
  std::optional<double> prior_distance_m, speed_m_s;
  std::vector<Eigen::Vector3d> via;
};

struct PlannedTouch {
  SolveResult plan;
  double fast_m, travel_m;
  Eigen::Vector3d lateral;
  bool ok() const noexcept { return plan.ok(); }
};

PlannedTouch plan_touch(const NativeKinematics& kin, const Eigen::VectorXd& q, const SolveConfig& config,
                        const TravelConfig& travel, const TouchConfig& touch, const TouchRequest& request);

// Evaluate after final knot sampling, including any session-side rate change.
std::optional<double> guard_arm_time_s(const Eigen::VectorXd& times, const LegIds& phase);

}  // namespace tatbot_motion
