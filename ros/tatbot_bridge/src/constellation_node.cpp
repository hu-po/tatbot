#include "constellation_node.hpp"

#include "fixed_page_node.hpp"
#include "tracking_config.hpp"

namespace tatbot_bridge {
using namespace std::chrono_literals;

ConstellationNode::ConstellationNode() : rclcpp::Node(kBridgeNodeName) {
  const auto params = declare_bridge_params(*this);
  const auto path = resolve_stack_config_path(params.config);
  const auto stack = load_bridge_config_file(path, params.page_source, params.arms);
  if (stack.source != "constellation") throw std::invalid_argument("expected page.source 'constellation'");
  auto config = load_tracking_config(path, stack.arms, params.bus_endpoint);
  endpoint_ = config.endpoint;
  body_ = config.body;
  for (const auto& registration : config.registrations) registered_.push_back(registration.first);
  queue_ = std::make_shared<TrackingQueue>(std::move(config.registrations));
  pages_ = create_publisher<std_msgs::msg::String>("/tatbot/constellation_overhead", 10);
  head_ = create_publisher<Pose>("/tatbot/head", 10);
  for (const auto& arm : stack.arms) ee_[arm] = create_publisher<Pose>("/tatbot/ee/" + arm, 10);
  drain_ = create_timer(20ms, [this] { drain(); });
  retry_ = create_timer(2s, [this] { open_bus(); });
  open_bus();
}

void ConstellationNode::open_bus() {
  try {
    bus_ = std::make_unique<TrackingBus>(endpoint_, registered_, body_, queue_);
  } catch (const std::exception& error) {
    if (last_error_ != error.what()) {
      last_error_ = error.what();
      RCLCPP_WARN(get_logger(), "tatbot bus %s unreachable (%s); retrying every 2 s",
                  endpoint_.c_str(), last_error_.c_str());
    }
    return;
  }
  retry_->cancel();
  RCLCPP_INFO(get_logger(), "page source constellation: tatbot/tracking/constellation/overhead on %s -> %s",
              endpoint_.c_str(), pages_->get_topic_name());
}

void ConstellationNode::drain() {
  auto batch = queue_->drain(now().nanoseconds());
  for (const auto& pose : batch.poses) {
    Pose msg;
    msg.header.frame_id = pose.frame;
    msg.header.stamp = rclcpp::Time(pose.stamp_ns);
    auto& p = msg.pose.pose;
    p.position.x = pose.xyz[0];
    p.position.y = pose.xyz[1];
    p.position.z = pose.xyz[2];
    p.orientation.x = pose.xyzw[0];
    p.orientation.y = pose.xyzw[1];
    p.orientation.z = pose.xyzw[2];
    p.orientation.w = pose.xyzw[3];
    msg.pose.covariance = pose.covariance;
    (pose.arm.empty() ? head_ : ee_.at(pose.arm))->publish(msg);
  }
  for (auto& data : batch.pages) {
    std_msgs::msg::String msg;
    msg.data = std::move(data);
    pages_->publish(msg);
  }
}

}  // namespace tatbot_bridge
