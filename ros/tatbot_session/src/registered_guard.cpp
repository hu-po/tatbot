#include "tatbot_session/registered_guard.hpp"

#include <stdexcept>
#include <utility>

namespace tatbot_session {

RegisteredGuard::RegisteredGuard(std::shared_ptr<tatbot_motion::NativeCollisionScene> scene,
                                 std::string arm,
                                 Eigen::Matrix4d base_pose,
                                 tatbot_motion::CollisionGuard no_tool_guard,
                                 tatbot_motion::CollisionGuard tool_guard)
    : scene_(std::move(scene)),
      arm_(std::move(arm)),
      base_pose_(std::move(base_pose)),
      no_tool_guard_(std::move(no_tool_guard)),
      tool_guard_(std::move(tool_guard)),
      mu_(std::make_unique<std::mutex>()) {}

RegisteredGuard RegisteredGuard::from_registered_urdf(const std::string& registered_urdf_xml,
                                                      const tatbot_motion::KinematicsSpec& spec, const Eigen::VectorXd& rest,
                                                      const tatbot_motion::MotionConfig& motion,
                                                      const tatbot_motion::MotionTool& tool, double obstacle_margin_m,
                                                      double slack_m) {
  if (registered_urdf_xml.empty()) throw std::invalid_argument("registered_urdf_xml must not be empty");
  if (spec.arm.empty()) throw std::invalid_argument("KinematicsSpec.arm must not be empty");
  tatbot_motion::NativeCollisionScene::Tools tools;
  if (!tool.profile.empty()) tools.emplace_back(spec.arm, tool.profile);
  std::shared_ptr<tatbot_motion::NativeCollisionScene> scene =
      tatbot_motion::NativeCollisionScene::from_urdf(registered_urdf_xml, tools);
  (void)scene->configure_arm(spec.arm, spec.joint_names, spec.revolute_indices);
  const Eigen::Matrix4d base_pose = scene->frame_pose(spec.base_frame);
  const auto from_rest = [&](bool check_tool) {
    return tatbot_motion::CollisionGuard::from_rest(*scene, spec.arm, rest, motion.collision_step_rad, motion.collision_self_m,
                                                    obstacle_margin_m, check_tool, slack_m);
  };
  auto no_tool = from_rest(false), with_tool = from_rest(true);
  return RegisteredGuard(std::move(scene), spec.arm, base_pose, std::move(no_tool), std::move(with_tool));
}

void RegisteredGuard::publish_slot(const std::string& slot, const tatbot_motion::ObstacleBatch& batch,
                                   bool in_arm_base) {
  const auto placed = in_arm_base ? batch.placed(base_pose_) : batch;
  std::lock_guard<std::mutex> lock(*mu_);
  scene_->replace_slot(slot, placed);
}

void RegisteredGuard::set_keepouts(const tatbot_motion::ObstacleBatch& batch, bool in_arm_base) {
  publish_slot("keepouts", batch, in_arm_base);
}

void RegisteredGuard::set_station(const tatbot_motion::ObstacleBatch& batch) {
  publish_slot("station", batch, false);
}

std::vector<std::string> RegisteredGuard::set_station_from_palette(const tatbot_motion::PaletteGeometry& palette,
                                                                   const Eigen::Matrix4d& base_from_palette,
                                                                   const std::optional<Eigen::Vector3d>& ball,
                                                                   const std::vector<tatbot_motion::StationZone>& rinse) {
  const auto batch = tatbot_motion::station_guard(palette, base_from_palette, ball, base_pose_, rinse);
  set_station(batch);
  std::vector<std::string> names;
  for (const auto& part : batch.parts) names.push_back(part.name);
  return names;
}

void RegisteredGuard::set_person(const tatbot_motion::ObstacleBatch& batch, bool in_arm_base) {
  const auto placed = in_arm_base ? batch.placed(base_pose_) : batch;
  std::lock_guard<std::mutex> lock(*mu_);
  scene_->replace_person(placed);
}

GuardedSnapshot RegisteredGuard::snapshot(bool check_tool) const {
  std::lock_guard<std::mutex> lock(*mu_);
  return GuardedSnapshot{scene_, check_tool ? tool_guard_ : no_tool_guard_};
}

std::optional<std::string> RegisteredGuard::refusal(const JointRows& rows, bool check_tool, bool at_probe) const {
  const auto snap = snapshot(check_tool);
  return snap.guard.refusal(rows, at_probe);
}

std::optional<std::string> RegisteredGuard::refusal_hovering(const tatbot_motion::KnotSamples& way, double standoff_m, double lowest_m) const {
  if (!way.dq_dh) return refusal(way.q, true);        // nobody knows which way is up: then where it is
  return refusal(way.q + (standoff_m + std::max(0., -lowest_m)) * *way.dq_dh, true);
}

double RegisteredGuard::pose_clearance_m(const Eigen::VectorXd& q, bool check_tool) const {
  const auto snap = snapshot(check_tool);
  return snap.owner->pose_clearance_m(arm_, q, snap.guard.self_floors, snap.guard.obstacle_margin_m, check_tool);
}

bool RegisteredGuard::pose_clear(const Eigen::VectorXd& q, bool check_tool, double extra_margin_m) const {
  return pose_clearance_m(q, check_tool) >= extra_margin_m;
}

double RegisteredGuard::person_gap_m(const JointRows& rows) const {
  const auto snap = snapshot(false);
  return snap.owner->person_gap_m(arm_, rows, 5.0 * snap.guard.step_rad);
}

}  // namespace tatbot_session
