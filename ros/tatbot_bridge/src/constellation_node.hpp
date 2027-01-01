#pragma once

#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <std_msgs/msg/string.hpp>
#include "tracking_bus.hpp"

namespace tatbot_bridge {

class ConstellationNode : public rclcpp::Node {
 public:
  ConstellationNode();

 private:
  using Pose = geometry_msgs::msg::PoseWithCovarianceStamped;
  void open_bus();
  void drain();

  std::string endpoint_, last_error_;
  std::vector<std::string> registered_;
  bool body_ = false;
  std::shared_ptr<TrackingQueue> queue_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pages_;
  rclcpp::Publisher<Pose>::SharedPtr head_;
  std::map<std::string, rclcpp::Publisher<Pose>::SharedPtr> ee_;
  std::unique_ptr<TrackingBus> bus_;
  rclcpp::TimerBase::SharedPtr retry_, drain_;
};

}  // namespace tatbot_bridge
