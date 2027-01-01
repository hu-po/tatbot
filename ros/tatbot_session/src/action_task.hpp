#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <future>
#include <memory>
#include <vector>

namespace tatbot_session::ros {

enum class Outcome { abort, success, cancelled };

// Draw and Touch share one reservation. Land uses its own so it can
// interrupt motion, but two Land operations must never overlap.
class ActionSlot {
  std::atomic<bool> active_{false};

  struct Reservation {
    std::atomic<bool>* active;
    ~Reservation() { if (active) active->store(false); }
    void transfer() { active = nullptr; }
    void release() { active->store(false); transfer(); }
  };

 public:
  bool active() const { return active_.load(); }

  template <class Admit>
  bool reserve(Admit admit) {
    bool vacant = false;
    if (!active_.compare_exchange_strong(vacant, true)) return false;
    Reservation slot{&active_};
    if (!admit()) return false;
    slot.transfer();  // handle_accepted will launch the worker.
    return true;
  }

  // Only mutually exclusive handle_accepted callbacks modify tasks.
  template <class Result, class Handle, class Perform, class Log>
  void launch(std::vector<std::future<void>>& tasks, const Handle& goal, const Perform& perform, const Log& log) {
    Reservation slot{&active_};
    try {
      tasks.erase(std::remove_if(tasks.begin(), tasks.end(), [](const auto& task) {
        return task.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
      }), tasks.end());
      // Allocate before launching. A running worker is the sole owner of
      // its reservation and std::future moves into this storage without throwing.
      tasks.reserve(tasks.size() + 1);
      auto result = std::make_shared<Result>();
      tasks.emplace_back(std::async(std::launch::async, [this, goal, result, perform, log] {
        execute(goal, result, perform, log);
      }));
      slot.transfer();
    } catch (const std::exception& error) {
      slot.release();
      failed<Result>(goal, error.what(), log);
    } catch (...) {
      slot.release();
      failed<Result>(goal, "unknown action launch failure", log);
    }
  }

 private:
  template <class Result, class Handle, class Log>
  static void failed(const Handle& goal, const char* message, const Log& log) {
    log(message);
    try {
      auto result = std::make_shared<Result>();
      result->message = message;
      goal->abort(result);
    } catch (...) {
      log("could not abort unstarted action");
    }
  }

  template <class Handle, class Result, class Perform, class Log>
  void execute(const Handle& goal, const Result& result, const Perform& perform, const Log& log) {
    try {
      Outcome outcome = Outcome::abort;
      {
        Reservation slot{&active_};
        try {
          outcome = perform(*result);
        } catch (const std::exception& error) {
          log(error.what());
          result->message = error.what();
        } catch (...) {
          log("unknown action failure");
          result->message = "unknown action failure";
        }
      }  // Release before the terminal response can trigger the next goal.
      if (outcome == Outcome::success) goal->succeed(result);
      else if (outcome == Outcome::cancelled && goal->is_canceling()) goal->canceled(result);
      else {
        // Internal cancellation without a ROS cancellation request cannot
        // transition to CANCELED. Preserve the application's explanation.
        if (outcome == Outcome::cancelled && result->message.empty())
          result->message = "cancelled internally";
        goal->abort(result);
      }
    } catch (const std::exception& error) {
      log(error.what());
    } catch (...) {
      log("unknown failure ending action");
    }
  }
};
}  // namespace tatbot_session::ros
