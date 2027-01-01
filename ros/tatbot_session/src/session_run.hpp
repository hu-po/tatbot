#pragma once

#include <exception>
#include <string>
#include "session_server.hpp"
#include "tatbot_session/control.hpp"

namespace tatbot_session::ros {
// Exactly one executor owns a program. These ports never own a ROS goal
// handle and can neither reserve the arm nor choose a terminal action state.
struct RunPorts {
  virtual ~RunPorts() = default;
  virtual std::string prepare() = 0;
  virtual std::string draw(Action<Draw>) = 0;
  virtual bool touch(Action<Touch>) = 0;
  virtual void release(bool snapshot) = 0;
  virtual void finish(const std::string& message, Outcome outcome) = 0;
};

// Complete independent cleanup steps even when reporting or an earlier
// cleanup failed. The original exception belongs to the action caller.
template <class Step>
void attempt_cleanup(std::exception_ptr& failure, Step&& step) noexcept {
  try {
    step();
  } catch (...) {
    if (!failure) failure = std::current_exception();
  }
}

Outcome run_action(SessionControl&, const std::string&, RunPorts&, Action<Draw>);
Outcome run_action(SessionControl&, const std::string&, RunPorts&, Action<Touch>);
}  // namespace tatbot_session::ros
