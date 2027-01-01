#pragma once

#include "session_server.hpp"
#include <mutex>
#include <optional>

namespace tatbot_session::ros {

// Per arm and per goal. A phase update need not repeat the operation
// cursor. Publish a copy so the next update cannot alter queued feedback.
class DrawProgress {
 public:
  using Publish = std::function<void(const Draw::Feedback&)>;
  DrawProgress(Publish publish, const std::string& name, uint32_t total)
      : publish_(std::move(publish)) {
    message_.arm = name;
    message_.total = total;
  }
  void update(uint8_t phase, const std::optional<std::string>& op_id,
              std::optional<uint32_t> index, double arc_m) {
    Draw::Feedback value;
    {
      std::lock_guard lock(mutex_);
      if (op_id) message_.op_id = *op_id;
      if (index) message_.index = *index;
      message_.phase = phase;
      message_.arc_m = arc_m;
      value = message_;
    }
    publish_(value);
  }

 private:
  Publish publish_;
  std::mutex mutex_;
  Draw::Feedback message_;
};

}  // namespace tatbot_session::ros
