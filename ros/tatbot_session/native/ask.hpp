#pragma once
// Waiting for a person: after an e-stop, a latch, a machine that will not start, an op left unfinished by a crash.
#include "arm.hpp"
#include "run.hpp"

namespace tatbot::native {
enum class Answer { go_on, land, skip, redraw, stopped_meanwhile };

class Ask {
 public:
  Ask(Arm& arm, std::shared_ptr<tatbot_session::SessionControl> control, std::shared_ptr<tatbot_session::MachineLink> machine,
      std::shared_ptr<const Rig> rig);                // machine: null without a switch
  // "latched", "pause" or "uncertain". SWITCHES THE MACHINE OFF FIRST, whoever calls and whatever for, and says so when its
  // switch does not answer that it is.
  // go_on after a latch has already unlatched, and only when the e-stop is released, the arm did not move and the tool is the
  // same one. Without a person it answers `land` by itself: after stack.yaml's session.resume_timeout_s, and at once when the
  // e-stop is released if session.estop_release is `land`, as it is on the rig. ResumeWatch does both.
  // stopped_meanwhile: a latch or the e-stop ended a "pause" that nobody answered. Throws Cancelled.
  // `op` and its `index`: for the decision row, and for the feedback PHASE_LATCHED or PHASE_PAUSED.
  // `typed_only`: only `tatbot ros decide continue` goes on, no key: somebody has to have read the question.
  Answer wait(const std::string& kind, const std::string& why, const std::string& op, std::size_t index, Run& run,
              const Tell& tell, const Stopping& stopping, bool typed_only = false);
  bool land_asked() const;                            // the goal ends with a landing: a tool in a cap has to come out first
 private:
  std::optional<std::string> go_on(const std::optional<Joints>& stood) const;   // unlatches. Why not
  Arm& arm_; std::shared_ptr<tatbot_session::SessionControl> control_; std::shared_ptr<tatbot_session::MachineLink> machine_;
  std::shared_ptr<const Rig> rig_;
};
}  // namespace tatbot::native
