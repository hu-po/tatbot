// A run owns one recorder process. Keep rosbag2 and its DDS queues isolated
// from the controller, including when the recorder takes time to flush.
#include <ament_index_cpp/get_package_prefix.hpp>
#include "recording.hpp"
#include "recording_channel.hpp"
#include "recording_tail.hpp"
#include <cstdio>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <chrono>
#include <filesystem>
#include <system_error>
#include <thread>
#include <boost/json.hpp>

namespace tatbot_session {
namespace {
using namespace std::chrono_literals;

void check(int result) {
  if (result != 0) throw std::system_error(result, std::generic_category(), "start rosbag recorder");
}

struct Redirect {
  posix_spawn_file_actions_t files;
  Redirect() { check(posix_spawn_file_actions_init(&files)); }
  ~Redirect() { posix_spawn_file_actions_destroy(&files); }
};
struct Session {
  posix_spawnattr_t attr;
  Session() { check(posix_spawnattr_init(&attr)); }
  ~Session() { posix_spawnattr_destroy(&attr); }
};

std::vector<std::string> recorder(const std::string& output, const RecordingTopics& topics) {
  const auto yaml = [](const auto& value) { return boost::json::serialize(boost::json::value_from(value)); };   // JSON is YAML
  const auto binary = ament_index_cpp::get_package_prefix("tatbot_session") +
                      "/lib/tatbot_session/recorder";
  return {binary, "--ros-args", "-p", "storage.uri:=" + yaml(output),
          "-p", "storage.storage_id:=mcap", "-p", "storage.storage_preset_profile:=zstd_fast",
          "-p", "record.disable_keyboard_controls:=true", "-p", "record.include_hidden_topics:=true",
          "-p", "record.topics:=" + yaml(topics)};
}

std::string next_bag_path(const std::string& directory) {
  namespace fs = std::filesystem;
  for (std::size_t k = 1;; ++k) {
    const auto path = fs::path(directory) / (k == 1 ? "bag" : "bag-" + std::to_string(k));
    std::error_code ec;
    if (fs::exists(path, ec)) continue;
    // Match Path.exists() for an absent path or a symlink loop.
    if (!ec || ec == std::errc::too_many_symbolic_link_levels) return path.string();
    throw fs::filesystem_error("checking recording path", path, ec);
  }
}
}  // namespace

std::unique_ptr<Bag> start_run_bag(const std::string& directory, const RecordingTopics& topics,
                                   const std::function<std::size_t()>& subscribers, const std::function<double()>& now) {
  const auto before = subscribers();
  auto bag = std::make_unique<Bag>(next_bag_path(directory), topics);
  for (const double deadline = now() + 8.; subscribers() <= before && now() < deadline;) std::this_thread::sleep_for(100ms);
  return bag;
}

Bag::Bag(const std::string& output, const RecordingTopics& topics) {
  auto args = recorder(output, topics);
  std::vector<char*> argv;
  for (auto& arg : args) argv.push_back(arg.data());
  argv.push_back(nullptr);
  Redirect redirect;
  Session session;
  const auto log = output + ".log";
  check(posix_spawn_file_actions_addopen(&redirect.files, STDOUT_FILENO, log.c_str(),
                                         O_CREAT | O_WRONLY | O_TRUNC, 0666));
  check(posix_spawn_file_actions_adddup2(&redirect.files, STDOUT_FILENO, STDERR_FILENO));
  tail_ = std::make_shared<RecordingTail>();
  check(posix_spawn_file_actions_adddup2(&redirect.files, tail_->child_fd(), receipt_fd));
  check(posix_spawn_file_actions_addclosefrom_np(&redirect.files, receipt_fd + 1));   // Asio's sockets are not close-on-exec
  // The recorder owns a separate session. A parent that ignores or
  // blocks SIGINT must not prevent the recorder from flushing on stop.
  sigset_t defaults, mask;
  sigemptyset(&defaults);
  sigaddset(&defaults, SIGINT);
  check(pthread_sigmask(SIG_SETMASK, nullptr, &mask));
  sigdelset(&mask, SIGINT);
  check(posix_spawnattr_setsigdefault(&session.attr, &defaults));
  check(posix_spawnattr_setsigmask(&session.attr, &mask));
  check(posix_spawnattr_setflags(&session.attr,
      POSIX_SPAWN_SETSID | POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSIGMASK));
  check(posix_spawn(&pid_, argv.front(), &redirect.files, &session.attr, argv.data(), environ));
  tail_->spawned();
}

Bag::~Bag() { stop(); }

void Bag::stop() {
  std::lock_guard lock(mutex_);
  if (finished(WNOHANG, false)) return;
  const auto deadline = std::chrono::steady_clock::now() + 15s;
  try {
    if (!tail_->finish(250ms))
      fprintf(stderr, "Recorder did not confirm terminal events before stop\n");
  } catch (const std::exception& error) {
    fprintf(stderr, "Recorder confirmation failed: %s\n", error.what());
  }
  kill(-pid_, SIGINT);
  do {
    if (finished(WNOHANG, true)) return;
    std::this_thread::sleep_for(20ms);
  } while (std::chrono::steady_clock::now() < deadline);
  kill(-pid_, SIGKILL);
  finished(0, true);
}

bool Bag::finished(int flags, bool stop_requested) {
  if (pid_ <= 0) return true;
  int status = 0;
  pid_t result;
  do { result = waitpid(pid_, &status, flags); } while (result < 0 && errno == EINTR);
  if (result == 0) return false;
  // Writer receipts precede MCAP flush. Report a lost child or failed
  // flush separately, even if all terminal events were acknowledged.
  if (result < 0) {
    fprintf(stderr, "Recorder wait failed for pid %d (errno %d)\n", pid_, errno);
  } else if (!stop_requested || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    fprintf(stderr, "Recorder exited %s (pid %d, %s %d)\n",
            stop_requested ? "during stop" : "before stop", pid_,
            WIFEXITED(status) ? "status" : "signal",
            WIFEXITED(status) ? WEXITSTATUS(status) : WTERMSIG(status));
  }
  pid_ = -1;
  return true;
}
}  // namespace tatbot_session
