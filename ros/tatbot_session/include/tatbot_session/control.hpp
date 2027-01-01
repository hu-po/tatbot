#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

namespace tatbot_session {

// Runs on the goal thread. The session clock can be simulated, unlike the
// wall-clock timeout of a caller withdrawing its decision.
class ResumeWatch {
 public:
  explicit ResumeWatch(std::optional<double> released_at) : released_at_(released_at) {}
  std::optional<std::string> landing_reason(double now, double timeout_s, bool estop_ok,
                                            bool estop_latch, bool land_on_release,
                                            bool controller_error);
 private:
  std::optional<double> released_at_;
};

// One per arm. ROS callbacks and the goal thread never hold the mutex across
// driver calls. A request belongs to exactly one open wait.
class SessionControl {
 public:
  using Clock = std::chrono::steady_clock;
  using Reply = std::pair<bool, std::string>;
  struct Request {
    Request(int value, const SessionControl* source, Clock::time_point until)
        : decision(value), source_(source), deadline_(until) {}
    const int decision;
   private:
    friend class SessionControl;
    const SessionControl* const source_;
    const Clock::time_point deadline_;
    std::optional<Reply> reply;
    bool taken = false;
    std::condition_variable ready;
  };
  using Ticket = std::shared_ptr<Request>;

  bool busy() const;
  bool goal_active() const;
  bool land_requested() const;
  void set_land_requested(bool value);
  std::optional<std::string> waiting() const;
  bool typed_only() const;                            // a key of the kiosk or the station does not say `continue` to this one
  bool begin_goal();
  // Atomically release the goal or retain exclusive ownership for a pending land.
  bool finish_goal();
  bool begin_action();
  void finish_action();

  // A null ticket transfers exclusive ownership to the idle decision handler.
  Ticket submit(int decision, double timeout_s);
  Reply result(const Ticket& ticket);
  void begin_wait(const std::string& kind, bool typed_only = false);
  void end_wait();
  bool empty() const;
  std::optional<int> take(double timeout_s);
  void answer(const std::optional<std::string>& refusal);

 private:
  enum class Owner { idle, goal, action };
  mutable std::mutex mutex_;
  std::condition_variable available_;
  Owner owner_ = Owner::idle;
  bool land_ = false;
  std::optional<std::string> waiting_;
  bool typed_only_ = false;
  std::uint64_t generation_ = 0;
  std::deque<Ticket> queue_;
  Ticket acting_;
  static void resolve(const Ticket& ticket, Reply reply);
};

}  // namespace tatbot_session
