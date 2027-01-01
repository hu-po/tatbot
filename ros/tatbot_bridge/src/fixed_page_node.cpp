#include "fixed_page_node.hpp"

#include <rcl/arguments.h>
#include <rcl/error_handling.h>
#include <rcl/remap.h>
#include <rcl_yaml_param_parser/parser.h>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <rcl_interfaces/msg/parameter_descriptor.hpp>
#include <rclcpp/parameter_map.hpp>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tatbot_bridge {
namespace {

template <typename Fn>
struct ScopeGuard {
  Fn fn;
  ~ScopeGuard() { fn(); }
};

template <typename Fn>
ScopeGuard<Fn> make_scope_guard(Fn fn) {
  return ScopeGuard<Fn>{std::move(fn)};
}

std::string take_rcl_error(const char* fallback) {
  const std::string text = rcl_get_error_string().str;
  rcl_reset_error();
  return text.empty() ? std::string(fallback) : text;
}

template <typename T>
std::string join_values(const std::vector<T>& values) {
  std::ostringstream oss;
  for (size_t i = 0; i < values.size(); ++i) {
    if (i > 0) oss << ',';
    oss << values[i];
  }
  return oss.str();
}

std::string join_bools(const std::vector<bool>& values) {
  std::ostringstream oss;
  for (size_t i = 0; i < values.size(); ++i) {
    if (i > 0) oss << ',';
    oss << (values[i] ? "True" : "False");
  }
  return oss.str();
}

std::string join_bytes(const std::vector<uint8_t>& values) {
  std::ostringstream oss;
  for (size_t i = 0; i < values.size(); ++i) {
    if (i > 0) oss << ',';
    oss << static_cast<unsigned int>(values[i]);
  }
  return oss.str();
}

void apply_bridge_param(RawBridgeParams& out, const rclcpp::Parameter& param) {
  const std::string& name = param.get_name();
  if (name == "config") {
    out.config = parameter_value_to_string(param.get_parameter_value());
  } else if (name == "page_source") {
    out.page_source = parameter_value_to_string(param.get_parameter_value());
  } else if (name == "arms") {
    out.arms = parameter_value_to_string(param.get_parameter_value());
  } else if (name == "bus_endpoint") {
    out.bus_endpoint = parameter_value_to_string(param.get_parameter_value());
  }
}

void apply_parameter_map(RawBridgeParams& out, const rclcpp::ParameterMap& map, const std::string& node_fqn) {
  const auto params = rclcpp::parameters_from_map(map, node_fqn.c_str());
  for (const auto& param : params) {
    apply_bridge_param(out, param);
  }
}

std::string declare_string_parameter(rclcpp::Node& node, const std::string& key) {
  rcl_interfaces::msg::ParameterDescriptor desc;
  desc.dynamic_typing = true;
  const rclcpp::ParameterValue value = node.declare_parameter(key, rclcpp::ParameterValue(""), desc);
  return parameter_value_to_string(value);
}

std::string build_node_fqn(std::string_view name, std::string_view ns) {
  std::string normalized_ns = ns.empty() ? "/" : std::string(ns);
  if (normalized_ns.front() != '/') {
    normalized_ns.insert(normalized_ns.begin(), '/');
  }
  if (normalized_ns == "/") {
    return "/" + std::string(name);
  }
  if (normalized_ns.back() == '/') {
    return normalized_ns + std::string(name);
  }
  return normalized_ns + "/" + std::string(name);
}

}  // namespace

std::string parameter_value_to_string(const rclcpp::ParameterValue& value) {
  switch (value.get_type()) {
    case rclcpp::PARAMETER_NOT_SET:
      return "";
    case rclcpp::PARAMETER_BOOL:
      return value.get<bool>() ? "True" : "False";
    case rclcpp::PARAMETER_INTEGER:
      return std::to_string(value.get<int64_t>());
    case rclcpp::PARAMETER_DOUBLE: {
      std::ostringstream oss;
      oss << value.get<double>();
      return oss.str();
    }
    case rclcpp::PARAMETER_STRING:
      return value.get<std::string>();
    case rclcpp::PARAMETER_BYTE_ARRAY:
      return join_bytes(value.get<std::vector<uint8_t>>());
    case rclcpp::PARAMETER_BOOL_ARRAY:
      return join_bools(value.get<std::vector<bool>>());
    case rclcpp::PARAMETER_INTEGER_ARRAY:
      return join_values(value.get<std::vector<int64_t>>());
    case rclcpp::PARAMETER_DOUBLE_ARRAY:
      return join_values(value.get<std::vector<double>>());
    case rclcpp::PARAMETER_STRING_ARRAY:
      return join_values(value.get<std::vector<std::string>>());
  }
  return "";
}

RawBridgeParams resolve_cli_bridge_params(
    int argc,
    const char* const* argv,
    std::string_view default_node_name) {
  RawBridgeParams out;
  if (argc <= 0 || argv == nullptr) {
    return out;
  }

  rcl_allocator_t allocator = rcl_get_default_allocator();
  rcl_arguments_t parsed = rcl_get_zero_initialized_arguments();
  auto parsed_guard = make_scope_guard([&]() {
    if (parsed.impl != nullptr) {
      const rcl_ret_t rc = rcl_arguments_fini(&parsed);
      (void)rc;
    }
  });

  if (rcl_parse_arguments(argc, argv, allocator, &parsed) != RCL_RET_OK) {
    throw std::invalid_argument("failed to parse ROS arguments: " + take_rcl_error("invalid ROS arguments"));
  }

  const std::string default_name(default_node_name);
  char* remapped_name = nullptr;
  auto name_guard = make_scope_guard([&]() {
    if (remapped_name != nullptr) {
      allocator.deallocate(remapped_name, allocator.state);
    }
  });
  if (rcl_remap_node_name(&parsed, nullptr, default_name.c_str(), allocator, &remapped_name) != RCL_RET_OK) {
    throw std::invalid_argument("failed to resolve node name: " + take_rcl_error("invalid node name"));
  }

  char* remapped_ns = nullptr;
  auto ns_guard = make_scope_guard([&]() {
    if (remapped_ns != nullptr) {
      allocator.deallocate(remapped_ns, allocator.state);
    }
  });
  if (rcl_remap_node_namespace(&parsed, nullptr, default_name.c_str(), allocator, &remapped_ns) != RCL_RET_OK) {
    throw std::invalid_argument("failed to resolve node namespace: " + take_rcl_error("invalid node namespace"));
  }

  const std::string node_name = (remapped_name != nullptr) ? std::string(remapped_name) : default_name;
  const std::string node_ns = (remapped_ns != nullptr) ? std::string(remapped_ns) : "/";
  const std::string node_fqn = build_node_fqn(node_name, node_ns);

  const int file_count = rcl_arguments_get_param_files_count(&parsed);
  if (file_count > 0) {
    char** param_files = nullptr;
    auto files_guard = make_scope_guard([&]() {
      if (param_files != nullptr) {
        for (int i = 0; i < file_count; ++i) {
          if (param_files[i] != nullptr) {
            allocator.deallocate(param_files[i], allocator.state);
          }
        }
        allocator.deallocate(param_files, allocator.state);
      }
    });
    if (rcl_arguments_get_param_files(&parsed, allocator, &param_files) != RCL_RET_OK) {
      throw std::invalid_argument("failed to read --params-file arguments: " + take_rcl_error("invalid params-file"));
    }
    for (int i = 0; i < file_count; ++i) {
      if (param_files[i] == nullptr) continue;
      const auto map = rclcpp::parameter_map_from_yaml_file(param_files[i], node_fqn.c_str());
      apply_parameter_map(out, map, node_fqn);
    }
  }

  rcl_params_t* cli_params = nullptr;
  auto params_guard = make_scope_guard([&]() {
    if (cli_params != nullptr) {
      rcl_yaml_node_struct_fini(cli_params);
    }
  });
  if (rcl_arguments_get_param_overrides(&parsed, &cli_params) != RCL_RET_OK) {
    throw std::invalid_argument("failed to parse ROS parameter overrides: " + take_rcl_error("invalid param override"));
  }
  if (cli_params != nullptr) {
    const auto map = rclcpp::parameter_map_from(cli_params, node_fqn.c_str());
    apply_parameter_map(out, map, node_fqn);
  }

  return out;
}

std::string resolve_stack_config_path(std::string_view config_param) {
  if (!config_param.empty()) {
    return expand_user_path(config_param);
  }
  try {
    const std::string share = ament_index_cpp::get_package_share_directory("tatbot_bringup");
    return (std::filesystem::path(share) / "config" / "stack.yaml").string();
  } catch (const std::exception&) {
    const char* repo = std::getenv("TATBOT_REPO");
    if (repo != nullptr && repo[0] != '\0') {
      return (std::filesystem::path(expand_user_path(repo)) / "ros" / "tatbot_bringup" / "config" / "stack.yaml")
          .string();
    }
    throw std::runtime_error(
        "could not locate default stack.yaml: tatbot_bringup share directory not found and TATBOT_REPO is unset");
  }
}

rclcpp::QoS fixed_page_qos() {
  rclcpp::QoS qos(rclcpp::KeepLast(1));
  qos.reliable();
  qos.transient_local();
  return qos;
}

geometry_msgs::msg::TransformStamped make_fixed_transform(
    const FixedPageSpec& spec,
    const builtin_interfaces::msg::Time& stamp) {
  geometry_msgs::msg::TransformStamped msg;
  msg.header.stamp = stamp;
  msg.header.frame_id = spec.parent_frame;
  msg.child_frame_id = spec.child_frame;
  msg.transform.translation.x = spec.xyz[0];
  msg.transform.translation.y = spec.xyz[1];
  msg.transform.translation.z = spec.xyz[2];
  msg.transform.rotation.x = spec.quat_xyzw[0];
  msg.transform.rotation.y = spec.quat_xyzw[1];
  msg.transform.rotation.z = spec.quat_xyzw[2];
  msg.transform.rotation.w = spec.quat_xyzw[3];
  return msg;
}

tatbot_interfaces::msg::Page make_fixed_page_msg(
    const FixedPageSpec& spec,
    const builtin_interfaces::msg::Time& stamp) {
  tatbot_interfaces::msg::Page msg;
  msg.pattern_id = spec.pattern_id;
  msg.print_id.clear();
  msg.identity_verified = false;
  msg.pose.header.stamp = stamp;
  msg.pose.header.frame_id = spec.parent_frame;
  msg.pose.pose.pose.position.x = spec.xyz[0];
  msg.pose.pose.pose.position.y = spec.xyz[1];
  msg.pose.pose.pose.position.z = spec.xyz[2];
  msg.pose.pose.pose.orientation.x = spec.quat_xyzw[0];
  msg.pose.pose.pose.orientation.y = spec.quat_xyzw[1];
  msg.pose.pose.pose.orientation.z = spec.quat_xyzw[2];
  msg.pose.pose.pose.orientation.w = spec.quat_xyzw[3];
  msg.pose.pose.covariance = make_covariance(0.0, 0.0);
  msg.translation_sigma_m = 0.0;
  msg.rotation_sigma_rad = 0.0;
  msg.source = tatbot_interfaces::msg::Page::SOURCE_FIXED;
  msg.support_json.clear();
  return msg;
}

RawBridgeParams declare_bridge_params(rclcpp::Node& node) {
  return {declare_string_parameter(node, "config"), declare_string_parameter(node, "page_source"),
          declare_string_parameter(node, "arms"), declare_string_parameter(node, "bus_endpoint")};
}

FixedPageNode::FixedPageNode(const rclcpp::NodeOptions& options)
    : rclcpp::Node(kBridgeNodeName, options) {
  const auto params = declare_bridge_params(*this);
  const auto config_path = resolve_stack_config_path(params.config);
  config_ = load_bridge_config_file(config_path, params.page_source, params.arms);
  if (config_.source != "fixed") {
    throw std::invalid_argument("FixedPageNode requires page.source 'fixed', got '" + config_.source + "'");
  }

  pub_ = create_publisher<tatbot_interfaces::msg::Page>(kPageTopic, fixed_page_qos());
  static_broadcaster_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(*this);

  const builtin_interfaces::msg::Time now = get_clock()->now();
  std::vector<geometry_msgs::msg::TransformStamped> transforms;
  transforms.reserve(config_.fixed_pages.size());
  std::ostringstream frames;
  for (size_t i = 0; i < config_.fixed_pages.size(); ++i) {
    const auto& spec = config_.fixed_pages[i];
    transforms.push_back(make_fixed_transform(spec, now));
    if (i > 0) frames << ", ";
    frames << spec.child_frame;
  }
  static_broadcaster_->sendTransform(transforms);

  const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::duration<double>(kFixedPublishPeriodS));
  timer_ = create_timer(period, [this]() { publish_fixed(); });
  publish_fixed();

  RCLCPP_INFO(get_logger(), "page source fixed: %s", frames.str().c_str());
}

void FixedPageNode::publish_fixed() {
  const builtin_interfaces::msg::Time now = get_clock()->now();
  for (const auto& spec : config_.fixed_pages) {
    pub_->publish(make_fixed_page_msg(spec, now));
  }
}

}  // namespace tatbot_bridge
