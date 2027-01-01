#pragma once

#include "tatbot_motion/timelaw_native.hpp"

#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace tatbot_motion {

class NativeCollisionScene;
struct PathCheckResult;

// Each segment spans both profile samples at the larger radius. A vertical
// flange contributes its widest radius to the segments on both sides.
using ToolCapsule = std::tuple<double, double, double>;  // centre z, length, radius
std::vector<ToolCapsule> tool_capsules(std::vector<std::pair<double, double>> profile,
                                       std::optional<double> tip_z_m = {});

inline constexpr double kSelfSlackM = .001;

// The caller retains the scene through the check. Self floors are fixed at
// rest. Each check takes a fresh snapshot of the scene's obstacle slots.
struct CollisionGuard {
  const NativeCollisionScene* scene = nullptr;
  std::string arm;
  int n_joints = 0;
  double step_rad = .01;
  Eigen::VectorXd self_floors;
  double self_slack_m = kSelfSlackM;
  double obstacle_margin_m = .010;
  bool check_tool = false;

  static CollisionGuard from_rest(const NativeCollisionScene& scene, const std::string& arm,
                                  const Eigen::VectorXd& rest, double step_rad, double self_margin_m,
                                  double obstacle_margin_m, bool check_tool, double slack_m = kSelfSlackM);
  std::string invalid_path() const;
  std::optional<std::string> reason(const PathCheckResult& result) const;
  // Worker rows have exactly one column per joint. The public path API also
  // accepts extra channels and validates only the leading joint columns.
  // `at_probe`: NativeCollisionScene::check_path. The clearance is the same.
  std::optional<std::string> refusal(const RowMatXd& rows, bool at_probe = false) const;
  std::optional<std::string> refusal_for_path(const RowMatXd& rows, bool at_probe = false) const;
};

}  // namespace tatbot_motion
