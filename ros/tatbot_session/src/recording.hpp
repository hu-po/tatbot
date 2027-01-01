#pragma once

#include <sys/types.h>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace tatbot_session {
class RecordingTail;
using RecordingTopics = std::vector<std::string>;

// A run owns one isolated recorder process. Stop is idempotent, including
// cleanup after a clock or subscriber error during startup.
class Bag {
 public:
  Bag(const std::string& output, const RecordingTopics& topics);
  ~Bag();
  void stop();
  std::weak_ptr<RecordingTail> tail() const { return tail_; }

 private:
  bool finished(int flags, bool stop_requested);
  std::shared_ptr<RecordingTail> tail_;
  pid_t pid_{-1};
  std::mutex mutex_;
};

// A bag beside those of earlier attempts. Waits up to eight seconds of `now` for the recorder to listen, and goes on without.
std::unique_ptr<Bag> start_run_bag(const std::string& directory, const RecordingTopics& topics,
                                   const std::function<std::size_t()>& subscribers, const std::function<double()>& now);
}  // namespace tatbot_session
