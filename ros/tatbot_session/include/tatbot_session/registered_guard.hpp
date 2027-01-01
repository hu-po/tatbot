#pragma once

#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "tatbot_motion/collision_guard.hpp"
#include "tatbot_motion/collision_native.hpp"
#include "tatbot_motion/guard_geometry.hpp"
#include "tatbot_motion/kinematics_spec.hpp"
#include "tatbot_motion/motion_config.hpp"
#include "tatbot_motion/obstacles.hpp"
#include "tatbot_motion/plan_native.hpp"
#include "tatbot_session/trajectory_plan.hpp"

namespace tatbot_session {

// A RegisteredGuard as it stood at one moment. It keeps its scene alive.
struct GuardedSnapshot {
  std::shared_ptr<const tatbot_motion::NativeCollisionScene> owner;
  tatbot_motion::CollisionGuard guard;

  bool active() const noexcept { return owner != nullptr && guard.scene != nullptr; }
};

// The collision guard over the registered robot URDF (the arm where it stands, not the nominal one) and the fitted tool's
// profile. A slot is published whole, and the floors of its self gaps come from the rest pose.
class RegisteredGuard {
 public:
  static RegisteredGuard from_registered_urdf(const std::string& registered_urdf_xml, const tatbot_motion::KinematicsSpec& spec,
                                              const Eigen::VectorXd& rest, const tatbot_motion::MotionConfig& motion,
                                              const tatbot_motion::MotionTool& tool, double obstacle_margin_m = 0.010,
                                              double slack_m = tatbot_motion::kSelfSlackM);

  RegisteredGuard(const RegisteredGuard&) = delete;
  RegisteredGuard& operator=(const RegisteredGuard&) = delete;
  RegisteredGuard(RegisteredGuard&&) noexcept = default;
  RegisteredGuard& operator=(RegisteredGuard&&) noexcept = default;

  // Atomic slot publication. Failed compilations throw and preserve prior geometry.
  void set_keepouts(const tatbot_motion::ObstacleBatch& batch, bool in_arm_base = true);
  void set_station(const tatbot_motion::ObstacleBatch& batch);
  // Its parts, by the names a refusal gives them.
  std::vector<std::string> set_station_from_palette(const tatbot_motion::PaletteGeometry& palette,
                                                    const Eigen::Matrix4d& base_from_palette,
                                                    const std::optional<Eigen::Vector3d>& ball = std::nullopt,
                                                    const std::vector<tatbot_motion::StationZone>& rinse = {});
  // Advisory person geometry: never refuses trajectories.
  void set_person(const tatbot_motion::ObstacleBatch& batch, bool in_arm_base = true);

  GuardedSnapshot snapshot(bool check_tool = false) const;
  // `at_probe`: a way under the driver's probe guard, where the tool ends flat for the touch probe's own parts.
  std::optional<std::string> refusal(const JointRows& rows, bool check_tool = false, bool at_probe = false) const;
  // The whole tool on a way that draws, as if it hovered `standoff_m` over the skin there. The tip may touch what it draws on,
  // which is clear of a hovering tool, and nothing that stands up in its way. `lowest_m`: how the way's lowest point is over the skin.
  std::optional<std::string> refusal_hovering(const tatbot_motion::KnotSamples& way, double standoff_m, double lowest_m) const;
  double pose_clearance_m(const Eigen::VectorXd& q, bool check_tool = false) const;
  bool pose_clear(const Eigen::VectorXd& q, bool check_tool = false, double extra_margin_m = 0.0) const;
  double person_gap_m(const JointRows& rows) const;

  const Eigen::Matrix4d& base_pose() const noexcept { return base_pose_; }
  std::shared_ptr<const tatbot_motion::NativeCollisionScene> scene() const noexcept { return scene_; }

 private:
  RegisteredGuard(std::shared_ptr<tatbot_motion::NativeCollisionScene> scene,
                  std::string arm,
                  Eigen::Matrix4d base_pose,
                  tatbot_motion::CollisionGuard no_tool_guard,
                  tatbot_motion::CollisionGuard tool_guard);

  void publish_slot(const std::string& slot, const tatbot_motion::ObstacleBatch& batch, bool in_arm_base);

  std::shared_ptr<tatbot_motion::NativeCollisionScene> scene_;
  std::string arm_;
  Eigen::Matrix4d base_pose_ = Eigen::Matrix4d::Identity();
  tatbot_motion::CollisionGuard no_tool_guard_;
  tatbot_motion::CollisionGuard tool_guard_;
  std::unique_ptr<std::mutex> mu_;
};

}  // namespace tatbot_session
