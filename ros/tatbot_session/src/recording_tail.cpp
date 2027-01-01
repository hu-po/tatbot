#include "recording_tail.hpp"
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <system_error>
#include <rclcpp/serialization.hpp>

namespace tatbot_session {
RecordingTail::RecordingTail() {
  if (socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0, sockets_) != 0)
    throw std::system_error(errno, std::generic_category(), "recorder receipt channel");
}

RecordingTail::~RecordingTail() {
  close(sockets_[0]);
  if (sockets_[1] >= 0) close(sockets_[1]);
}

void RecordingTail::spawned() {
  close(sockets_[1]);
  sockets_[1] = -1;
}

bool RecordingTail::receive() {
  // Only a full matching ROS Event counts, including the stamp, run,
  // operation and text. A truncated or malformed receipt proves nothing.
  auto& bytes = buffer_.get_rcl_serialized_message();
  const auto n = recv(sockets_[0], bytes.buffer, bytes.buffer_capacity, MSG_TRUNC);
  if (n <= 0) return false;
  if (static_cast<size_t>(n) > bytes.buffer_capacity) return true;
  bytes.buffer_length = n;
  Event event;
  try {
    rclcpp::Serialization<Event>().deserialize_message(&buffer_, &event);
  } catch (const std::exception&) {
    return true;
  }
  if (operation_ && event == *operation_) operation_.reset();
  if (off_ && event == *off_) off_.reset();
  return true;
}

void RecordingTail::published(const Event& event) {
  std::lock_guard lock(mutex_);
  if (stopped_) return;
  if (event.kind == Event::KIND_OP_DONE || event.kind == Event::KIND_OP_ABORTED) operation_ = event;
  if (event.kind == Event::KIND_MACHINE && event.text == "machine off") off_ = event;
  // Reclaim receipts on long runs without ever blocking the publisher.
  for (int i = 0; i < 8 && receive(); ++i) {}
}

bool RecordingTail::finish(std::chrono::milliseconds budget) {
  {
    std::lock_guard lock(mutex_);
    stopped_ = true;
  }
  // Freeze before waiting so a concurrent publisher never waits for I/O.
  const auto deadline = std::chrono::steady_clock::now() + budget;
  pollfd channel{sockets_[0], POLLIN, 0};
  while (operation_ || off_) {
    const auto remaining = deadline - std::chrono::steady_clock::now();
    if (remaining <= std::chrono::steady_clock::duration::zero()) return false;
    const auto timeout = std::chrono::ceil<std::chrono::milliseconds>(remaining);
    const auto result = poll(&channel, 1, static_cast<int>(timeout.count()));
    if (result < 0 && errno == EINTR) continue;
    if (result <= 0 || !receive()) return false;
  }
  return true;
}
}  // namespace tatbot_session
