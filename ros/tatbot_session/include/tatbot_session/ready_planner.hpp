#pragma once

#include <Eigen/Core>

#include <optional>
#include <vector>

#include "tatbot_motion/arm_model.hpp"
#include "tatbot_motion/clik_native.hpp"
#include "tatbot_motion/plan_native.hpp"
#include "tatbot_session/registered_guard.hpp"

namespace tatbot_session {

inline constexpr double kCurvedLeanRad = 20.0 * 3.14159265358979323846 / 180.0;
inline constexpr double kRollMarginRad = 35.0 * 3.14159265358979323846 / 180.0;
inline constexpr double kReadyHighM = 0.060;

// The posture a search starts from: the posture target when the model states one, else its rest.
Eigen::VectorXd default_ready_seed(const tatbot_motion::ArmModel& model);

// The turn of the tool's x axis from the page's, in the page plane.
double heading_yaw(const Eigen::Matrix4d& page, const Eigen::Matrix4d& rotation);

// The joints over the page's centre at `height_m` with `heading`; std::invalid_argument when none reach it.
Eigen::VectorXd solve_over(const tatbot_motion::NativeKinematics& kin,
                           const Eigen::Matrix4d& page,
                           double height_m,
                           const Eigen::Matrix4d& heading,
                           const Eigen::VectorXd& q_seed,
                           double standoff_m);

struct PenHeadingOptions {
  std::optional<Eigen::Matrix4d> prefer;
  double lean_rad = 0.0;
  std::vector<int> branch_indices;
  int roll_index = -1;

  static PenHeadingOptions for_model(const tatbot_motion::ArmModel& model,
                                     double lean_rad = 0.0);
};

struct GuardPass {
  double extra_margin_m = 0.0;
  std::optional<double> min_roll_rad;
};

// The heading that reaches the page's centre and four corners with the most room at the joints, by the first of
// `passes` that finds a clear one; else the best with no regard to what stands around, which the caller must check.
std::optional<Eigen::Matrix4d> search_pen_heading_guarded(const tatbot_motion::NativeKinematics& kin,
                                                          const Eigen::Matrix4d& page,
                                                          const Eigen::Vector2d& clear_m,
                                                          double standoff_m,
                                                          const Eigen::VectorXd& q_seed,
                                                          const PenHeadingOptions& options,
                                                          const RegisteredGuard& guard,
                                                          const std::vector<GuardPass>& passes,
                                                          bool check_tool);

struct JointMoveResult {
  Eigen::VectorXd t;
  tatbot_motion::RowMatXd q;
  tatbot_motion::RowMatXd qd;
  tatbot_motion::RowMatX3d tip;
};

// A pen-up joint move on a quintic, lifted off slowly when it starts at rest.
JointMoveResult pen_up_joint_move(const tatbot_motion::NativeKinematics& kin,
                                  const std::vector<int>& lifting_indices,
                                  const Eigen::VectorXd& q_from,
                                  const Eigen::VectorXd& q_to,
                                  double max_rad_s,
                                  double rate_hz);

JointMoveResult pen_up_joint_move(const tatbot_motion::NativeKinematics& kin,
                                  const tatbot_motion::ArmModel& model,
                                  const Eigen::VectorXd& q_from,
                                  const Eigen::VectorXd& q_to,
                                  double max_rad_s,
                                  double rate_hz);

}  // namespace tatbot_session
