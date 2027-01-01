#include "tatbot_motion/arm_model.hpp"

#include <boost/property_tree/json_parser.hpp>
#include <yaml-cpp/yaml.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>

namespace tatbot_motion {
namespace {

using std::invalid_argument;
using std::string;
using Tree = boost::property_tree::ptree;

std::ifstream open(const std::filesystem::path& path) {
  std::ifstream file(path);
  if (!file) throw std::filesystem::filesystem_error("cannot read", path,
                                                    std::error_code(errno, std::generic_category()));
  return file;
}

const Tree& child(const Tree& tree, const string& key) {
  if (tree.count(key) != 1) throw invalid_argument("config/arms.json: expected one " + key);
  return tree.find(key)->second;
}

string model_of(const std::filesystem::path& config, const string& arm) {
  auto file = open(config / "arms.json");
  Tree registry;
  try {
    boost::property_tree::read_json(file, registry);
  } catch (const boost::property_tree::json_parser_error& e) {
    throw invalid_argument("config/arms.json: " + e.message());
  }
  if (registry.count("schema") && child(registry, "schema").data() != "tatbot.arms/2")
    throw invalid_argument("config/arms.json: expected tatbot.arms/2");
  const string arms_key = "arms";
  const auto& arms = child(registry, arms_key);
  if (!arms.count(arm)) throw std::out_of_range("config/arms.json has no physical arm '" + arm + "'");
  const auto id = child(child(arms, arm), "model").data();
  if (id.empty() || id.find_first_of("/\\") != string::npos || id.find('\0') != string::npos)
    throw invalid_argument("config/arms.json: invalid model id for " + arm);
  return id;
}

void mapping(const YAML::Node& node, const string& name) {
  if (!node.IsMap()) throw invalid_argument("expected " + name + " mapping");
  std::set<string> seen;
  for (const auto& entry : node) {
    const auto key = entry.first.as<string>();
    if (!seen.insert(key).second) throw invalid_argument("duplicate " + name + " field " + key);
  }
}

YAML::Node sequence(const YAML::Node& parent, const string& key) {
  const auto node = parent[key];
  if (!node.IsSequence()) throw invalid_argument(key + " must be a list");
  return node;
}

double number(const YAML::Node& node, const string& key) {
  double value;
  if (!YAML::convert<double>::decode(node, value) || !std::isfinite(value))
    throw invalid_argument(key + " needs a finite number");
  return value;
}

Eigen::VectorXd values(const YAML::Node& parent, const string& key) {
  const auto row = sequence(parent, key);
  Eigen::VectorXd result(row.size());
  for (std::size_t i = 0; i < row.size(); ++i) result[i] = number(row[i], key);
  return result;
}

void read_joints(ArmModel& model, const YAML::Node& data) {
  std::set<string> names;
  for (const auto& row : sequence(data, "joints")) {
    mapping(row, "joint");
    ArmModel::Joint joint{row["name"].as<string>(), row["role"].as<string>()};
    if (joint.name.empty()) throw invalid_argument("missing joint name");
    if (!names.insert(joint.name).second) throw invalid_argument("joint names repeat");
    const auto& role = joint.role;
    const auto kind = row["kind"].as<string>();
    if (kind != "revolute" || (role != "base" && role != "shoulder" && role != "elbow" && role != "wrist"))
      throw invalid_argument("joint " + joint.name + ": kind '" + kind + "' or role '" + role + "' unknown");
    model.revolute_indices.push_back(static_cast<int>(model.joints.size()));
    model.joint_names.push_back(model.arm + "/" + joint.name);
    model.joints.push_back(std::move(joint));
  }
  const auto n = static_cast<Eigen::Index>(model.joints.size());
  if (!n) throw invalid_argument("expected controlled joints");
  model.rest = values(data, "rest");
  if (model.rest.size() != n) throw invalid_argument("rest needs one value per joint (" + std::to_string(n) + ")");
}

void read_posture(ArmModel& model, const YAML::Node& node) {
  const auto n = model.rest.size();
  if (!node || node.IsNull()) {
    if (n > 6) throw invalid_argument("a chain of " + std::to_string(n) + " joints needs a posture for its self-motion");
    return;
  }
  mapping(node, "posture");
  ArmModel::Posture p{number(node["gain_s"], "gain_s"), number(node["max_rad_s"], "max_rad_s"),
                      node["target"] ? values(node, "target") : model.rest, values(node, "weights")};
  if (p.target.size() != n || p.weights.size() != n || p.gain_s <= 0. || p.max_rad_s <= 0. || p.weights.minCoeff() < 0.)
    throw invalid_argument("posture needs a positive gain_s and max_rad_s, and a target and non-negative weights per joint");
  model.posture = std::move(p);
}

}  // namespace

ArmModel ArmModel::load(const string& repo, const string& arm) {
  const auto config = std::filesystem::path(repo) / "config";
  const auto id = model_of(config, arm);
  const auto path = config / "arm-models" / (id + ".yaml");
  auto file = open(path);
  ArmModel model;
  model.arm = arm;
  try {
    const auto docs = YAML::LoadAll(file);
    if (docs.size() != 1) throw invalid_argument("expected one arm model");
    const auto& data = docs.front();
    mapping(data, "arm model");
    if (data["format"].as<string>("") != "tatbot.arm-model" || data["version"].as<int>(0) != 1)
      throw invalid_argument("not tatbot.arm-model/1");
    if (data["id"].as<string>() != id) throw invalid_argument("id '" + data["id"].as<string>() + "' is not its file name");
    read_joints(model, data);
    read_posture(model, data["posture"]);
    model.command_delay_s = number(data["command_delay_s"], "command_delay_s");
    if (model.command_delay_s < 0.) throw invalid_argument("command_delay_s must be a delay, >= 0");
  } catch (const YAML::Exception& e) {
    throw invalid_argument(path.string() + ": " + e.what());
  } catch (const invalid_argument& e) {
    throw invalid_argument(path.string() + ": " + e.what());
  }
  return model;
}

KinematicsSpec ArmModel::kinematics_spec(string xml, const string& base) const {
  KinematicsSpec spec;
  spec.arm = arm;
  spec.urdf_xml = std::move(xml);
  spec.joint_names = joint_names;
  spec.revolute_indices = revolute_indices;
  spec.tcp_frame = arm + "/tcp";
  spec.base_frame = base.empty() ? arm + "/base_link" : base;
  spec.has_posture = posture.has_value();
  spec.posture_target = posture ? posture->target : Eigen::VectorXd::Zero(rest.size());
  spec.posture_weights = posture ? posture->weights : Eigen::VectorXd::Zero(rest.size());
  if (posture) {
    spec.posture_gain_s = posture->gain_s;
    spec.posture_max_rad_s = posture->max_rad_s;
  }
  return spec;
}

KinematicsSpec kinematics_spec(const string& repo, const string& arm, string xml, const string& base) {
  return ArmModel::load(repo, arm).kinematics_spec(std::move(xml), base);
}

}  // namespace tatbot_motion
