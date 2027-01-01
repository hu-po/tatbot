// The session's words: on its topic, in the run's recording and in the log.
#pragma once

#include <memory>
#include <mutex>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <tatbot_interfaces/msg/event.hpp>
#include "recording_tail.hpp"

namespace tatbot_session {

class Publisher {
 public:
  using Event = tatbot_interfaces::msg::Event;

  Publisher(const rclcpp::Node::SharedPtr& node, const std::string& topic)
      : node_(node), events_(node->create_publisher<Event>(topic, rclcpp::QoS(50))) {}

  std::size_t subscribers() const { return events_->get_subscription_count(); }
  void record(std::weak_ptr<RecordingTail> tail) {
    std::lock_guard lock(mutex_);
    tail_ = std::move(tail);
  }

  // Returns the log's line.
  std::string emit_event(const std::string& arm, const std::string& kind, const std::string& op_id, const std::string& run_id,
                         const std::string& text) {
    Event event;
    event.stamp = node_->now();
    event.arm = arm, event.kind = kind, event.op_id = op_id, event.run_id = run_id, event.text = text;
    {
      std::lock_guard lock(mutex_);
      events_->publish(event);
      if (const auto tail = tail_.lock()) tail->published(event);
    }
    std::string line = "[" + (arm.empty() ? "-" : arm) + "] " + kind;
    for (const auto* word : {&op_id, &text})
      if (!word->empty()) line += " " + *word;
    if (kind == Event::KIND_ERROR) RCLCPP_ERROR(node_->get_logger(), "%s", line.c_str());
    else RCLCPP_INFO(node_->get_logger(), "%s", line.c_str());
    return line;
  }

 private:
  rclcpp::Node::SharedPtr node_;
  rclcpp::Publisher<Event>::SharedPtr events_;
  std::mutex mutex_;
  std::weak_ptr<RecordingTail> tail_;
};

}  // namespace tatbot_session
