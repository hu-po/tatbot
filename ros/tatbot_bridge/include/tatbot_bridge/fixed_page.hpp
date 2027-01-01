#pragma once

#include <array>
#include <string>
#include <string_view>
#include <vector>

#include "tatbot_bridge/bridge_core.hpp"

namespace tatbot_bridge {

inline constexpr const char* kBridgeNodeName = "tatbot_bridge";
inline constexpr const char* kPageTopic = "/tatbot/page";
inline constexpr double kFixedPublishPeriodS = 1.0;

std::string base_frame(std::string_view arm);
std::string fixed_pattern_id(std::string_view arm);
std::string page_frame(std::string_view pattern_id);

Mat4d rpy_to_matrix(const std::array<double, 3>& xyz, const std::array<double, 3>& rpy);
std::array<double, 4> matrix_to_quat_xyzw(const Eigen::Matrix3d& rot);

std::string expand_user_path(std::string_view path);
std::vector<std::string> parse_arms_csv(std::string_view csv);

struct FixedPageSpec {
  std::string arm;
  std::string pattern_id;
  std::string parent_frame;
  std::string child_frame;
  std::array<double, 3> xyz{0.0, 0.0, 0.0};
  std::array<double, 4> quat_xyzw{0.0, 0.0, 0.0, 1.0};
  Mat4d matrix = Mat4d::Identity();
};

struct BridgeConfig {
  std::string source;
  std::vector<std::string> arms;
  std::vector<FixedPageSpec> fixed_pages;
};

BridgeConfig parse_bridge_config_yaml(
    std::string_view yaml_text,
    std::string_view page_source_override = "",
    std::string_view arms_override = "");

BridgeConfig load_bridge_config_file(
    const std::string& path,
    std::string_view page_source_override = "",
    std::string_view arms_override = "");

}  // namespace tatbot_bridge
