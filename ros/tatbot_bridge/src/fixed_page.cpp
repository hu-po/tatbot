#include "tatbot_bridge/fixed_page.hpp"

#include <yaml-cpp/yaml.h>

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace tatbot_bridge {
namespace {

std::string trim_ascii(std::string_view s) {
  size_t begin = 0;
  while (begin < s.size() && (s[begin] == ' ' || s[begin] == '\t' || s[begin] == '\r' || s[begin] == '\n')) {
    ++begin;
  }
  size_t end = s.size();
  while (end > begin && (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\r' || s[end - 1] == '\n')) {
    --end;
  }
  return std::string(s.substr(begin, end - begin));
}

std::array<double, 3> parse_vec3(const YAML::Node& node, const std::string& field) {
  if (!node || !node.IsSequence() || node.size() != 3) {
    throw std::invalid_argument(field + " must be a 3-element numeric sequence");
  }
  std::array<double, 3> out{};
  for (size_t i = 0; i < 3; ++i) {
    const YAML::Node elem = node[i];
    if (!elem || !elem.IsScalar() || elem.IsNull() || elem.Tag() == "!") {
      throw std::invalid_argument(field + " elements must be finite numbers");
    }
    double val = 0.0;
    try {
      val = elem.as<double>();
    } catch (const YAML::Exception&) {
      throw std::invalid_argument(field + " elements must be finite numbers");
    }
    if (!std::isfinite(val)) {
      throw std::invalid_argument(field + " elements must be finite numbers");
    }
    out[i] = val;
  }
  return out;
}

BridgeConfig parse_bridge_config_node(
    const YAML::Node& root,
    std::string_view page_source_override,
    std::string_view arms_override) {
  if (!root || !root.IsMap()) {
    throw std::invalid_argument("stack config root must be a YAML mapping");
  }
  const YAML::Node page = root["page"];
  if (!page || !page.IsMap()) {
    throw std::invalid_argument("stack config missing 'page' mapping");
  }

  std::string source = std::string(page_source_override);
  if (source.empty()) {
    const YAML::Node src_node = page["source"];
    if (!src_node || !src_node.IsScalar() || src_node.IsNull()) {
      throw std::invalid_argument("stack config missing 'page.source'");
    }
    source = src_node.as<std::string>();
  }
  if (source != "fixed" && source != "constellation") {
    throw std::invalid_argument("unsupported page.source '" + source + "'");
  }

  std::vector<std::string> arms = parse_arms_csv(arms_override);
  if (arms.empty()) {
    const YAML::Node arms_node = root["arms"];
    if (!arms_node || !arms_node.IsSequence() || arms_node.size() == 0) {
      throw std::invalid_argument("stack config missing non-empty 'arms' list");
    }
    for (size_t i = 0; i < arms_node.size(); ++i) {
      const YAML::Node entry = arms_node[i];
      if (!entry || !entry.IsScalar() || entry.IsNull()) {
        throw std::invalid_argument("stack config 'arms' entries must be non-empty strings");
      }
      const std::string arm = trim_ascii(entry.as<std::string>());
      if (arm.empty()) {
        throw std::invalid_argument("stack config 'arms' entries must be non-empty strings");
      }
      arms.push_back(arm);
    }
  }

  BridgeConfig cfg;
  cfg.source = source;
  cfg.arms = arms;

  if (source == "fixed") {
    const YAML::Node fixed_map = page["fixed"];
    if (!fixed_map || !fixed_map.IsMap()) {
      throw std::invalid_argument("stack config missing 'page.fixed' mapping");
    }
    std::unordered_map<std::string, size_t> seen_index;
    for (const std::string& arm : arms) {
      const YAML::Node nominal = fixed_map[arm];
      if (!nominal || !nominal.IsMap()) {
        throw std::invalid_argument("stack config missing 'page.fixed." + arm + "' mapping");
      }
      const auto xyz = parse_vec3(nominal["xyz"], "page.fixed." + arm + ".xyz");
      std::array<double, 3> rpy{0.0, 0.0, 0.0};
      if (const YAML::Node rpy_node = nominal["rpy"]; rpy_node.IsDefined()) {
        rpy = parse_vec3(rpy_node, "page.fixed." + arm + ".rpy");
      }
      FixedPageSpec spec;
      spec.arm = arm;
      spec.pattern_id = fixed_pattern_id(arm);
      spec.parent_frame = base_frame(arm);
      spec.child_frame = page_frame(spec.pattern_id);
      spec.xyz = xyz;
      spec.matrix = rpy_to_matrix(xyz, rpy);
      spec.quat_xyzw = matrix_to_quat_xyzw(spec.matrix.topLeftCorner<3, 3>());

      auto it = seen_index.find(arm);
      if (it != seen_index.end()) {
        cfg.fixed_pages[it->second] = std::move(spec);
      } else {
        seen_index.emplace(arm, cfg.fixed_pages.size());
        cfg.fixed_pages.push_back(std::move(spec));
      }
    }
  }

  return cfg;
}

}  // namespace

std::string base_frame(std::string_view arm) {
  return std::string(arm) + "/base_link";
}

std::string fixed_pattern_id(std::string_view arm) {
  return "fixed_" + std::string(arm);
}

std::string page_frame(std::string_view pattern_id) {
  return "page/" + std::string(pattern_id);
}

Mat4d rpy_to_matrix(const std::array<double, 3>& xyz, const std::array<double, 3>& rpy) {
  for (double v : xyz) {
    if (!std::isfinite(v)) {
      throw std::invalid_argument("xyz values must be finite");
    }
  }
  for (double v : rpy) {
    if (!std::isfinite(v)) {
      throw std::invalid_argument("rpy values must be finite");
    }
  }
  const Eigen::Matrix3d rot =
      (Eigen::AngleAxisd(rpy[2], Eigen::Vector3d::UnitZ()) *
       Eigen::AngleAxisd(rpy[1], Eigen::Vector3d::UnitY()) *
       Eigen::AngleAxisd(rpy[0], Eigen::Vector3d::UnitX()))
          .toRotationMatrix();
  Mat4d out = Mat4d::Identity();
  out.topLeftCorner<3, 3>() = rot;
  out(0, 3) = xyz[0];
  out(1, 3) = xyz[1];
  out(2, 3) = xyz[2];
  return out;
}

std::array<double, 4> matrix_to_quat_xyzw(const Eigen::Matrix3d& rot) {
  if (!rot.allFinite()) {
    throw std::invalid_argument("rotation matrix must be finite");
  }
  const Eigen::Quaterniond q = Eigen::Quaterniond(rot).normalized();
  return {q.x(), q.y(), q.z(), q.w()};
}

std::string expand_user_path(std::string_view path) {
  if (path.empty() || path[0] != '~') {
    return std::string(path);
  }
  if (path.size() > 1 && path[1] != '/') {
    return std::string(path);
  }
  const char* home = std::getenv("HOME");
  if (home == nullptr || home[0] == '\0') {
    return std::string(path);
  }
  return std::string(home) + std::string(path.substr(1));
}

std::vector<std::string> parse_arms_csv(std::string_view csv) {
  std::vector<std::string> out;
  size_t pos = 0;
  while (pos <= csv.size()) {
    const size_t comma = csv.find(',', pos);
    const std::string_view token =
        (comma == std::string_view::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
    std::string trimmed = trim_ascii(token);
    if (!trimmed.empty()) {
      out.push_back(std::move(trimmed));
    }
    if (comma == std::string_view::npos) {
      break;
    }
    pos = comma + 1;
  }
  return out;
}

BridgeConfig parse_bridge_config_yaml(
    std::string_view yaml_text,
    std::string_view page_source_override,
    std::string_view arms_override) {
  YAML::Node root;
  try {
    root = YAML::Load(std::string(yaml_text));
  } catch (const YAML::Exception& err) {
    throw std::invalid_argument(std::string("failed to parse stack YAML: ") + err.what());
  }
  return parse_bridge_config_node(root, page_source_override, arms_override);
}

BridgeConfig load_bridge_config_file(
    const std::string& path,
    std::string_view page_source_override,
    std::string_view arms_override) {
  std::ifstream input(path);
  if (!input.is_open()) {
    throw std::runtime_error("failed to open stack config '" + path + "'");
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  if (input.bad()) {
    throw std::runtime_error("failed to read stack config '" + path + "'");
  }
  return parse_bridge_config_yaml(buffer.str(), page_source_override, arms_override);
}

}  // namespace tatbot_bridge
