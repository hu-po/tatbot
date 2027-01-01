#pragma once

#include <functional>
#include <thread>
#include "tatbot_session/control.hpp"

namespace tatbot_session {

// A calibration pulse owns the same arm as Draw and Touch. Serialize
// renewal, expiry, shutdown and explicit power-off under one lock. The
// physical switch has a second, independent deadline in its sender.
class Pulse {
 public:
  using Clock = std::chrono::steady_clock;
  using Reply = std::pair<bool, std::string>;
  using Power = std::function<bool(double, double)>;
  using Off = std::function<void()>;
  Pulse(std::shared_ptr<SessionControl> control, Power power, Off off,
        std::chrono::milliseconds duration = std::chrono::seconds(2))
      : control_(std::move(control)), power_(std::move(power)), off_(std::move(off)),
        duration_(duration), worker_([this] { watch(); }) {}
  ~Pulse() { close(); }
  Pulse(const Pulse&) = delete;
  Pulse& operator=(const Pulse&) = delete;

  Reply command(bool on, const std::string& blocked) {
    std::lock_guard lock(mutex_);
    if (closed_) return {false, "session closed"};
    if (!on) {
      stop(true);
      return {true, "machine off"};
    }
    if (!blocked.empty()) return {false, blocked};
    if (!until_ && !control_->begin_action()) return {false, "arm busy"};
    until_ = Clock::now();
    try {
      if (power_(1.5, std::chrono::duration<double>(duration_).count())) {
        until_ = Clock::now() + duration_;
        changed_.notify_one();
        return {true, "machine pulsing (2s watchdog)"};
      }
    } catch (...) {
      stop(false);
      throw;
    }
    stop(false);
    return {false, ""};  // caller supplies the latest relay diagnostic
  }
  void close() {
    {
      std::lock_guard lock(mutex_);
      if (closed_) return;
      closed_ = true;
      stop(false);
      changed_.notify_one();
    }
    worker_.join();
  }

 private:
  void stop(bool force) {
    if (!force && !until_) return;
    try { off_(); } catch (...) {
      // Retain ownership on a failed switch-off. A later expiry may retry.
      if (until_) {
        until_ = Clock::now() + std::chrono::milliseconds(20);
        changed_.notify_one();
      }
      if (force) throw;
      return;
    }
    if (until_) {
      until_.reset();
      control_->finish_action();
      changed_.notify_one();
    }
  }
  void watch() {
    std::unique_lock lock(mutex_);
    while (!closed_) {
      if (!until_) {
        changed_.wait(lock);
      } else {
        const auto when = *until_;
        changed_.wait_until(lock, when);
        if (until_ && Clock::now() >= *until_) stop(false);
      }
    }
  }
  const std::shared_ptr<SessionControl> control_;
  const Power power_;
  const Off off_;
  const std::chrono::milliseconds duration_;
  std::mutex mutex_;
  std::condition_variable changed_;
  bool closed_{false};
  std::optional<Clock::time_point> until_;
  std::thread worker_;
};
}  // namespace tatbot_session
