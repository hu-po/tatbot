#include "tatbot_motion/robot_description.hpp"
#include "tatbot_motion/json_matrix.hpp"

#include <boost/json.hpp>
#include <yaml-cpp/yaml.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <set>

namespace tatbot_motion {
namespace {
namespace json = boost::json;
namespace fs = std::filesystem;
using std::invalid_argument;
using std::string;

json::value document(const fs::path& path) {
  std::ifstream file(path);
  if (!file) throw invalid_argument("cannot read " + path.string());
  json::parse_options options;
  options.numbers = json::number_precision::precise;
  boost::system::error_code error;
  auto result = json::parse(file, error, {}, options);
  if (error || !result.is_object()) throw invalid_argument(path.string() + ": expected a JSON object");
  return result;
}

string text(const json::object& row, const string& key) {
  const auto* field = row.if_contains(key);
  return field && field->is_string() ? string(field->as_string()) : "";
}

bool identifier(const string& id) {
  constexpr auto letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
  return !id.empty() && id.size() <= 64 && id.find_first_of(letters) == 0 &&
         id.find_first_not_of(string(letters) + "0123456789_-") == string::npos;
}

string workspace_section(const fs::path& root, const string& arm) {
  const auto inventory = document(root / "config/arms.json");
  const auto& registry = inventory.as_object();
  const auto* arms = registry.if_contains("arms");
  if (registry.size() != 2 || text(registry, "schema") != "tatbot.arms/2" || !arms ||
      !arms->is_object() || arms->as_object().empty())
    throw invalid_argument("arm registry requires tatbot.arms/2 and at least one arm");
  string section;
  std::set<string> sections, controllers;
  for (const auto& [name, entry] : arms->as_object()) {
    if (!identifier(string(name)) || !entry.is_object() || entry.as_object().size() != 5)
      throw invalid_argument("invalid physical arm entry: " + string(name));
    const auto& binding = entry.as_object();
    const auto key = text(binding, "workspace_section"), controller = text(binding, "profile_ip_field");
    if (!identifier(key) || !identifier(controller) || !identifier(text(binding, "model")) ||
        !identifier(text(binding, "control_role")) || key != text(binding, "urdf_prefix"))
      throw invalid_argument(string(name) + ": invalid arm binding");
    if (!sections.insert(key).second || !controllers.insert(controller).second)
      throw invalid_argument("physical arms must have distinct controller and workspace references");
    if (name == arm) section = key;
  }
  if (section.empty()) throw invalid_argument("config/arms.json has no physical arm '" + arm + "'");
  return section;
}

void mapping(const YAML::Node& node, const string& name) {
  if (!node.IsMap()) throw invalid_argument("expected " + name + " mapping");
  std::set<string> keys;
  for (const auto& item : node) {
    const auto key = item.first.as<string>();
    if (!keys.insert(key).second) throw invalid_argument(name + ": duplicate key " + key);
  }
}

double number(const YAML::Node& node, const string& key) {
  const double value = node.as<double>();
  if (!std::isfinite(value)) throw invalid_argument(key + " needs a finite number");
  return value;
}

std::optional<double> overlay(YAML::Node section, const fs::path& path, const string& key) {
  if (!fs::exists(path)) return {};
  const auto record = document(path);
  const auto& obj = record.as_object();
  if (text(obj, "schema") != "tatbot.cartridge-fit/1" || text(obj, "arm") != key)
    throw invalid_argument(path.string() + ": not a tatbot.cartridge-fit/1 record for the " + key + " arm");
  const auto id = text(obj, "tool_id");
  const auto* tips = obj.if_contains("tips");
  if (id.empty() || !tips || !tips->is_object() || !tips->as_object().contains(id))
    throw invalid_argument(path.string() + ": no tip for its fitted tool '" + id + "'");
  for (const auto& [name, tip] : tips->as_object()) {
    const auto* fit = tip.is_object() ? tip.as_object().if_contains("section") : nullptr;
    for (const auto* axis : {"pen_tip_offset_x", "pen_tip_offset_y", "pen_tip_offset_z"}) {
      const auto* v = fit && fit->is_object() ? fit->as_object().if_contains(axis) : nullptr;
      if (!v || !v->is_number() || !std::isfinite(v->to_number<double>()))
        throw invalid_argument(path.string() + ": " + string(name) + "'s tip is not three finite numbers");
    }
  }
  // Keep the optical measurement out of the workspace/URDF. A missing or
  // unusable optional reach leaves the datasheet value in force.
  section.remove("tool_fit");
  section["tool_id"] = id;
  const auto& fitted = tips->as_object().at(id).as_object();
  const auto values = YAML::Load(json::serialize(fitted.at("section")));
  for (const auto& field : values) section[field.first.as<string>()] = field.second;
  const auto* reach = fitted.if_contains("needle_reach_mm");
  if (!reach || !reach->is_number()) return {};
  const double mm = reach->to_number<double>();
  if (std::isfinite(mm) && mm > 0.) return mm;
  return {};
}

FittedWorkspace read_section(const string& arm, const string& key, const YAML::Node& section) {
  FittedWorkspace result;
  result.arm = arm;
  result.workspace_section = key;
  result.tip_frame = key + "/tool_mount";
  if (!section || section.IsNull()) return result;
  mapping(section, key);
  if (const auto id = section["tool_id"]; id && !id.IsNull()) result.tool_id = id.as<string>();
  if (const auto frame = section["tip_frame"]; frame && !frame.IsNull() && !frame.as<string>().empty())
    result.tip_frame = frame.as<string>();
  if (const auto fit = section["tool_fit"]; fit && !fit.IsNull()) {
    mapping(fit, "tool_fit");
    result.nominal = fit["status"].as<string>("") == "nominal";
  }
  // Without an explicit mount frame this tip can place the TCP but does not
  // establish a measured body orientation.
  if (section["tip_frame"].as<string>("") != key + "/tool_mount") result.nominal = true;
  if (section["pen_tip_offset_x"] && section["pen_tip_offset_y"] && section["pen_tip_offset_z"]) {
    result.tip_m = Eigen::Vector3d(number(section["pen_tip_offset_x"], "pen_tip_offset_x"),
                                   number(section["pen_tip_offset_y"], "pen_tip_offset_y"),
                                   number(section["pen_tip_offset_z"], "pen_tip_offset_z"));
  }
  if (const auto offsets = section["joint_offsets_rad"]; offsets && !offsets.IsNull()) {
    if (!offsets.IsSequence()) throw invalid_argument("joint offsets must be a list");
    auto& values = result.joint_offsets_rad.emplace(offsets.size());
    for (std::size_t i = 0; i < offsets.size(); ++i) {
      if (offsets[i].Tag() == "!") throw invalid_argument("joint offsets must be numeric");
      values[i] = number(offsets[i], "joint offsets");
    }
  }
  return result;
}

YAML::Node select_section(const std::vector<YAML::Node>& docs, const string& key) {
  if (docs.size() != 1) throw invalid_argument("expected one workspace document");
  mapping(docs.front(), "workspace");
  return docs.front()[key];
}
}  // namespace

FittedWorkspace FittedWorkspace::load(const string& repo, const string& arm) {
  const auto root = fs::canonical(repo);
  const auto key = ::tatbot_motion::workspace_section(root, arm);
  const auto path = root / "config/workspace.yaml";
  try {
    if (!fs::exists(path)) return read_section(arm, key, {});
    auto section = select_section(YAML::LoadAllFromFile(path.string()), key);
    std::optional<double> reach;
    if (section) reach = overlay(section, root.parent_path() / "calib" / ("cartridge-" + key + ".json"), key);
    auto workspace = read_section(arm, key, section);
    workspace.measured_reach_mm = reach;
    return workspace;
  } catch (const YAML::Exception& e) {
    throw invalid_argument(path.string() + ": " + e.what());
  }
}

Eigen::Matrix4d read_arm_registration(const string& path) {
  const auto doc = document(path);
  const auto* matrix = doc.as_object().if_contains("world_from_arm_base");
  if (!matrix) throw invalid_argument(path + ": no world_from_arm_base");
  try {
    return json_matrix<4, 4>(*matrix);
  } catch (const invalid_argument& error) {
    throw invalid_argument(path + ": world_from_arm_base: " + error.what());
  }
}

}  // namespace tatbot_motion
