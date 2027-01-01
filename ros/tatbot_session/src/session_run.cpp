#include "session_run.hpp"
#include <exception>
#include <type_traits>

namespace tatbot_session::ros {
namespace {
template <typename A>
Outcome execute(SessionControl& control, const std::string& name, RunPorts& ports, Action<A> call) {
  auto& message = call.result.message;
  if (!control.begin_goal()) {
    message = "arm " + name + " is unknown or busy";
    return Outcome::abort;
  }
  // Check again after reservation. LAND can beat us between admission and
  // execution. A failed station reset must also drain any queued landing.
  try {
    message = ports.prepare();
  } catch (const std::exception& error) {
    message = std::string("cannot restore station guard: ") + error.what();
  } catch (...) {
    ports.release(false);
    throw;
  }
  if (!message.empty()) {
    ports.release(false);
    return Outcome::abort;
  }

  constexpr bool drawing = std::is_same_v<A, Draw>;
  bool complete = false;
  std::exception_ptr primary;
  try {
    if constexpr (drawing) {
      const auto status = ports.draw(call);
      message = name + ": " + status;
      complete = status == "complete";
    } else {
      complete = ports.touch(call);
    }
  } catch (const std::exception& error) {
    primary = std::current_exception();
    message = std::string("error: ") + error.what();
  } catch (...) {
    primary = std::current_exception();
    attempt_cleanup(primary, [&] { ports.release(drawing); });
    attempt_cleanup(primary, [&] { ports.finish("unknown action failure", Outcome::abort); });
    std::rethrow_exception(primary);
  }
  // Freeze this goal's diagnostics before releasing, then publish the
  // terminal event after any requested landing has run. A late cancellation
  // cannot undo an already completed program.
  Outcome outcome = Outcome::abort;
  try {
    ports.release(drawing);
    outcome = complete ? Outcome::success :
              call.stopping() ? Outcome::cancelled : Outcome::abort;
  } catch (...) {
    // A failed snapshot or stop query still owns a recording. Neither
    // release nor the stop query can safely be retried.
    if (!primary) primary = std::current_exception();
    if (complete) message = name + ": error releasing goal";
    attempt_cleanup(primary, [&] { ports.finish(message, Outcome::abort); });
    std::rethrow_exception(primary);
  }
  try {
    ports.finish(message, outcome);
  } catch (...) {
    if (primary) std::rethrow_exception(primary);
    throw;
  }
  return outcome;
}
}  // namespace
Outcome run_action(SessionControl& ctl, const std::string& name, RunPorts& ports, Action<Draw> call) {
  return execute(ctl, name, ports, call);
}
Outcome run_action(SessionControl& ctl, const std::string& name, RunPorts& ports, Action<Touch> call) {
  return execute(ctl, name, ports, call);
}
}  // namespace tatbot_session::ros
