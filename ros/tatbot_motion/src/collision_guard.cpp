#include "tatbot_motion/collision_guard.hpp"
#include "tatbot_motion/collision_native.hpp"

#include <cstdio>

namespace tatbot_motion {
namespace {

std::string short_name(const std::string& name) {
  const auto slash = name.rfind('/');
  return slash == std::string::npos ? name : name.substr(slash + 1);
}

std::string mm(double metres) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.0f", metres * 1000.);
  return buf;
}

}  // namespace

std::vector<ToolCapsule> tool_capsules(std::vector<std::pair<double, double>> profile,
                                       std::optional<double> tip_z_m) {
  std::stable_sort(profile.begin(), profile.end(), [](auto a, auto b) { return a.first < b.first; });
  std::vector<std::pair<double, double>> points;
  for (const auto& [z, r] : profile) {
    if (!points.empty() && z - points.back().first <= 1e-9)
      points.back().second = std::max(points.back().second, r);
    else
      points.emplace_back(z, r);
  }
  std::vector<ToolCapsule> out;
  for (std::size_t i = 1; i < points.size(); ++i) {
    const auto [z0, r0] = points[i - 1];
    auto [z, r] = points[i];
    if (tip_z_m && z > *tip_z_m + 1e-9) {
      if (z0 >= *tip_z_m - 1e-9) break;
      r = r0 + (*tip_z_m - z0) / (z - z0) * (r - r0);
      z = *tip_z_m;
    }
    out.emplace_back((z0 + z) / 2., z - z0, std::max(r0, r));
  }
  return out;
}

CollisionGuard CollisionGuard::from_rest(const NativeCollisionScene& scene, const std::string& arm,
                                         const Eigen::VectorXd& rest, double step_rad, double self_margin_m,
                                         double obstacle_margin_m, bool check_tool, double slack_m) {
  auto floors = scene.self_gaps(arm, rest);
  for (auto& gap : floors) {
    gap -= slack_m;
    if (gap > self_margin_m || std::isnan(self_margin_m)) gap = self_margin_m;
  }
  return {&scene, arm, static_cast<int>(rest.size()), step_rad, std::move(floors), slack_m, obstacle_margin_m, check_tool};
}

std::string CollisionGuard::invalid_path() const {
  return "the " + arm + " arm's way needs a finite position for each joint in every row; not sent";
}

std::optional<std::string> CollisionGuard::reason(const PathCheckResult& result) const {
  if (result.self_refused)
    return "the " + arm + " arm's way brings its " + short_name(result.self_body_a) + " " +
           mm(result.self_raw) + " mm from its own " + short_name(result.self_body_b) + ", under the " +
           mm(result.self_raw - result.self_dist) + " mm those keep; not sent";
  if (result.obs_refused)
    return "the " + arm + " arm's way brings its " + short_name(result.obs_body_a) + " " +
           mm(result.obs_raw) + " mm from " + result.obs_name + ", under the " +
           mm(obstacle_margin_m) + " mm obstacle clearance; not sent";
  return std::nullopt;
}

std::optional<std::string> CollisionGuard::refusal(const RowMatXd& rows, bool at_probe) const {
  if (!scene || !rows.rows()) return std::nullopt;
  if (n_joints > 0 && rows.cols() != n_joints) return invalid_path();
  return refusal_for_path(rows, at_probe);
}

std::optional<std::string> CollisionGuard::refusal_for_path(const RowMatXd& rows, bool at_probe) const {
  if (!scene || !rows.rows()) return std::nullopt;
  const auto width = n_joints > 0 ? n_joints : rows.cols();
  if (rows.cols() < width || !rows.leftCols(width).allFinite()) return invalid_path();
  return reason(scene->check_path(arm, rows, step_rad, self_floors, self_slack_m, obstacle_margin_m, check_tool, at_probe));
}

}  // namespace tatbot_motion
