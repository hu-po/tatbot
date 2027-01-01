#pragma once
#include <chrono>
#include <mutex>
#include <optional>
#include <rclcpp/serialized_message.hpp>
#include <tatbot_interfaces/msg/event.hpp>

namespace tatbot_session {
// One channel per child, never shared across attempts (including resumes
// with the same run ID). No recorder wait on the event publication path.
class RecordingTail {
 public:
  using Event = tatbot_interfaces::msg::Event;
  RecordingTail();
  ~RecordingTail();
  int child_fd() const { return sockets_[1]; }
  void spawned();
  void published(const Event& event);
  bool finish(std::chrono::milliseconds budget);

 private:
  bool receive();
  int sockets_[2];
  rclcpp::SerializedMessage buffer_{65536};
  std::mutex mutex_;
  bool stopped_{};
  std::optional<Event> operation_, off_;
};
}  // namespace tatbot_session
