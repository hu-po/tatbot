#include "rig.hpp"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include "tatbot_motion/clik_native.hpp"

namespace tatbot::native {
namespace {
std::string read(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw Refused("cannot read " + path);
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

void motion_from(Rig& rig, std::string text, const std::string& path) {
  rig.motion = tatbot_motion::MotionConfig::parse_yaml(text, path);
  // Interlock: the planner bounds the depth only when the file has the key, so a file without it is no file at all.
  if (!rig.motion.depth_configured) throw Refused(path + " has no safety.max_depth_below_surface_m: nothing would bound the depth");
  // Nor a file with millimetres written as metres, or with no number.
  for (const auto& [key, metres] : {std::pair{"safety.max_depth_below_surface_m", rig.motion.max_depth_below_surface_m},
                                    {"pen.trim.limit_m", rig.motion.trim_limit_m}})
    if (!(metres >= 0.0 && metres <= 0.02)) throw Refused(path + " " + key + " is " + std::to_string(metres) + ", not between 0 and 0.02 metres");
  rig.motion_yaml = std::move(text);
  rig.knot_rate_hz = setting(rig.stack, {"session", "knot_rate_hz"}, rig.motion.knot_rate_hz);
}

// From the stack.yaml that is deployed now: the operator changes it between two drawings.
Eigen::Vector2d page_trim(const Rig& rig) {
  const auto deployed = setting<std::string>(rig.stack, {"config_path"}, "");
  const auto stack = deployed.empty() || !std::filesystem::exists(deployed) ? rig.stack : YAML::LoadFile(deployed);
  const auto trim = setting(stack, {"page", "trim", rig.arm.c_str()}, std::vector<double>{0.0, 0.0});
  if (trim.size() != 2 || !std::isfinite(trim[0]) || !std::isfinite(trim[1])) throw Refused("stack.yaml page.trim is not [x, y] in metres");
  return {trim[0], trim[1]};
}
}  // namespace

YAML::Node setting(const YAML::Node& from, std::initializer_list<const char*> path) {
  YAML::Node at = from;                               // assigning to a node changes the document, reset() only this handle
  for (const auto* key : path) {
    const YAML::Node next = at.IsMap() ? static_cast<const YAML::Node&>(at)[key] : YAML::Node(YAML::NodeType::Undefined);
    if (!next) return YAML::Node(YAML::NodeType::Undefined);
    at.reset(next);
  }
  return at;
}

std::shared_ptr<const Rig> Rig::load(const std::string& stack_path, const std::string& motion_path) {
  const char* repo = std::getenv("TATBOT_REPO");
  if (!repo || !*repo) throw Refused("TATBOT_REPO does not name the repository");
  if (stack_path.empty()) throw Refused("no stack.yaml: start with -p stack:=<path>");
  auto rig = std::make_shared<Rig>();
  rig->repo = repo;
  rig->stack_path = stack_path;
  rig->stack_yaml = read(stack_path);
  rig->stack = YAML::Load(rig->stack_yaml);
  const auto arms = rig->stack["arms"].as<std::vector<std::string>>();
  if (arms.size() != 1) throw Refused("the session runs exactly one arm");
  rig->arm = arms.front();
  rig->hardware = rig->stack["hardware"].as<std::string>();
  if (const auto& on = rig->hardware; on != "real" && on != "fake" && on != "mock" && on != "sim")   // Real would start without the room
    throw Refused("stack.yaml hardware is mock, fake, real or sim, not " + on);
  rig->runs = setting<std::string>(rig->stack, {"runs", "root"}, "");
  rig->node = setting<std::string>(rig->stack, {"runs", "node"}, "");
  if (rig->runs.empty() || rig->node.empty())
    throw Refused("stack.yaml does not say where runs are logged (runs.root, runs.node): start the stack with `tatbot ros up`");
  rig->urdf = read((std::filesystem::path(stack_path).parent_path() / "robot_description.urdf").string());
  rig->motion_path = motion_path.empty()
      ? ament_index_cpp::get_package_share_directory("tatbot_motion") + "/config/motion.yaml" : motion_path;
  motion_from(*rig, read(rig->motion_path), rig->motion_path);
  rig->model = tatbot_motion::ArmModel::load(rig->repo, rig->arm);
  rig->kin_spec = rig->model.kinematics_spec(rig->urdf);
  rig->kin = std::make_shared<tatbot_motion::NativeKinematics>(rig->kin_spec);
  rig->fitted = tatbot_motion::FittedWorkspace::load(rig->repo, rig->arm);
  rig->tool = tatbot_motion::MotionTool::load(rig->repo, rig->fitted.tool_id, rig->fitted.measured_reach_mm);
  const auto sheet = YAML::Load(read(rig->repo + "/config/tools/" + rig->fitted.tool_id + ".yaml"));
  rig->tool_kind = sheet["kind"].as<std::string>();
  rig->wrist_gauge = sheet["wrist_gauge"].as<bool>(true);
  const auto face = [&sheet](const char* key) { return setting(sheet, {"calibration", key}, 0.0); };
  if (rig->tool_kind == "ultrasound_probe")
    rig->lens = {{face("lens_chord_x_m"), face("lens_width_y_m")}, {face("lens_radius_x_m"), face("lens_radius_y_m")}};
  if (const auto adopted = setting<std::string>(rig->stack, {"registration", rig->arm.c_str()}, ""); !adopted.empty())
    rig->world_from_base = tatbot_motion::read_arm_registration(adopted);
  rig->trim_m = page_trim(*rig);
  return rig;
}

Rig::TipGuard Rig::tip_guard() const {
  const double rings = setting(stack, {"safety", "tip_lag", "arm_after_s"}, 1.5);
  return {rings, rings + setting(stack, {"safety", "contact", "baseline_s"}, 0.3)};
}

std::optional<std::string> Rig::other_tool() const {
  try {
    const auto now = tatbot_motion::FittedWorkspace::load(repo, arm);
    if (now.tool_id == fitted.tool_id) return std::nullopt;
    return now.tool_id + " was fitted since the session started with " + fitted.tool_id + ": start the stack again";
  } catch (const std::exception& error) {
    return "tool that is fitted now cannot be read (" + std::string(error.what()) + ")";
  }
}

std::shared_ptr<const Rig> Rig::for_goal(const Job* job) const {
  if (const auto why = other_tool()) throw Refused(*why);
  const auto text = read(motion_path);
  const auto trim = page_trim(*this);
  if (!job && text == motion_yaml && trim == trim_m) return shared_from_this();
  auto fresh = std::make_shared<Rig>(*this);
  fresh->trim_m = trim;
  if (!job) {
    motion_from(*fresh, text, motion_path);
    return fresh;
  }
  fresh->pace = tatbot_session::pace::parse(job->program->draw_pace());
  auto paced = tatbot_session::pace::apply(stack_yaml, text, job->program->utf8_document(), fresh->pace);
  fresh->stack = YAML::Load(paced.stack_yaml);
  fresh->stack_yaml = std::move(paced.stack_yaml);
  fresh->program_json = std::move(paced.program_json);
  fresh->hold_step_m = paced.hold_step_m;
  motion_from(*fresh, std::move(paced.motion_yaml), motion_path);
  return fresh;
}
}  // namespace tatbot::native
