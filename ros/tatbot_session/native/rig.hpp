#pragma once
// What this arm is and what is fitted on it. A value: nobody changes one, and a goal keeps the one it started with.
#include <memory>
#include <yaml-cpp/yaml.h>
#include "tatbot_motion/arm_model.hpp"
#include "tatbot_motion/guard_geometry.hpp"
#include "tatbot_motion/kinematics_spec.hpp"
#include "tatbot_motion/motion_config.hpp"
#include "tatbot_motion/robot_description.hpp"
#include "tatbot_session/pace.hpp"
#include "types.hpp"

namespace tatbot_motion { class NativeKinematics; }   // its header brings all of Pinocchio: only the .cpp files that plan need it

namespace tatbot::native {
// stack.yaml where a section may be missing: yaml-cpp throws when asked for a key of what is not a map. An unreadable value throws.
YAML::Node setting(const YAML::Node& from, std::initializer_list<const char*> path);
template <class T>
T setting(const YAML::Node& from, std::initializer_list<const char*> path, T otherwise) {
  const auto found = setting(from, path);
  return found && !found.IsNull() ? found.as<T>() : otherwise;
}

struct Rig : std::enable_shared_from_this<Rig> {   // for_goal answers with itself when nothing changed
  std::string repo, arm, hardware, stack_path, stack_yaml, motion_path, motion_yaml;
  std::string runs, node;                             // where run logs go and this node's name in them, as the launch says
  std::string urdf;                                   // what the launch rendered: robot_description.urdf beside stack.yaml
  YAML::Node stack;
  tatbot_motion::ArmModel model;
  tatbot_motion::KinematicsSpec kin_spec;             // the planner's
  std::shared_ptr<const tatbot_motion::NativeKinematics> kin;
  tatbot_motion::MotionConfig motion;
  tatbot_motion::FittedWorkspace fitted;
  tatbot_motion::MotionTool tool;
  std::string tool_kind;                              // the sheet's `kind`: marker, rotary_pen, ultrasound_probe. Picks the palette
  bool wrist_gauge = true;                            // false: a wide face. Its page is touched, with the touch.face_* speeds
  // An ultrasound probe's face by its sheet, along the tip's x and y, its middle at the tip. A radius of 0: flat that way.
  struct Lens { Eigen::Vector2d size_m{0, 0}, radius_m{0, 0}; } lens;
  std::optional<Pose> world_from_base;                // none: no registration adopted
  double knot_rate_hz = 0.0;
  Eigen::Vector2d trim_m{0, 0};                       // page.trim: the design's offset in the page's own plane
  // A goal's: its pace is in stack, motion and program_json already. The limits that are in no YAML file are in
  // pace::executor_overrides(pace).
  tatbot_session::pace::Mode pace = tatbot_session::pace::Mode::Strict;
  std::optional<double> hold_step_m;                  // the pace's longest step down of a gauge hold. none: 5 mm
  std::string program_json;                           // "" without a program

  // The driver's tip-lag guard (stack.yaml safety): until `rings_s` after it was armed it feels nothing, and then until `deaf_s`
  // it takes what it feels for the arm alone.
  struct TipGuard { double rings_s, deaf_s; };
  TipGuard tip_guard() const;

  // The machine's switch has that long to answer, s.
  double confirm_s() const { return setting<double>(stack, {"machine", "confirm_s"}, 2.0); }

  bool real() const { return hardware == "real"; }
  bool simulated() const { return hardware == "sim"; }   // the clock is the simulator's
  // `motion_path` is the node's `motion` parameter; empty: the installed motion.yaml. The fake-arm jobs pass their own.
  static std::shared_ptr<const Rig> load(const std::string& stack_path, const std::string& motion_path);
  // With this moment's motion.yaml and page trim, and the program's pace on them. The same pointer when nothing changed.
  // Refused when another tool was fitted since the session started: the kinematics would be the old tool's.
  std::shared_ptr<const Rig> for_goal(const Job* job) const;
  std::optional<std::string> other_tool() const;      // was fitted since the session started, or nobody can say. none: the same one
};
}  // namespace tatbot::native
