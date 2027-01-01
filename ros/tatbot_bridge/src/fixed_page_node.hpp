#pragma once

#include <memory>
#include <string>
#include <string_view>

#include <builtin_interfaces/msg/time.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tatbot_interfaces/msg/page.hpp>
#include <tf2_ros/static_transform_broadcaster.hpp>

#include "tatbot_bridge/fixed_page.hpp"

namespace tatbot_bridge {

struct RawBridgeParams {
  std::string config;
  std::string page_source;
  std::string arms;
  std::string bus_endpoint;
};

RawBridgeParams declare_bridge_params(rclcpp::Node& node);

std::string parameter_value_to_string(const rclcpp::ParameterValue& value);

// Parse ROS CLI arguments (--params-file, -p, -r __node/__ns) without initializing RMW.
RawBridgeParams resolve_cli_bridge_params(
    int argc,
    const char* const* argv,
    std::string_view default_node_name = kBridgeNodeName);

std::string resolve_stack_config_path(std::string_view config_param);

rclcpp::QoS fixed_page_qos();

geometry_msgs::msg::TransformStamped make_fixed_transform(
    const FixedPageSpec& spec,
    const builtin_interfaces::msg::Time& stamp);

tatbot_interfaces::msg::Page make_fixed_page_msg(
    const FixedPageSpec& spec,
    const builtin_interfaces::msg::Time& stamp);

class FixedPageNode : public rclcpp::Node {
 public:
  explicit FixedPageNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

  const BridgeConfig& config() const noexcept { return config_; }
  void publish_fixed();

 private:
  BridgeConfig config_;
  rclcpp::Publisher<tatbot_interfaces::msg::Page>::SharedPtr pub_;
  std::unique_ptr<tf2_ros::StaticTransformBroadcaster> static_broadcaster_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace tatbot_bridge
