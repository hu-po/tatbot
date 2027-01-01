#include "ask.hpp"
#include "driver_safety.hpp"
#include "machine_link.hpp"
#include <tatbot_interfaces/action/draw.hpp>
#include <tatbot_interfaces/msg/event.hpp>
#include <tatbot_interfaces/msg/safety_state.hpp>
#include "tatbot_motion/clik_native.hpp"
#include "tatbot_session/control.hpp"
#include "tatbot_session/safety.hpp"

namespace tatbot::native {
using Event = tatbot_interfaces::msg::Event;
using Phase = tatbot_interfaces::action::Draw::Feedback;
using Safety = tatbot_interfaces::msg::SafetyState;
using tatbot_session::ResumeWatch;
using tatbot_session::SessionControl;

namespace {
struct Said { const char* name; Answer answer; };
Said said(int decision) {                             // Decide.srv's numbers. Anything else has been refused already
  switch (decision) {
    case tatbot_session::kDecideContinue: return {"continue", Answer::go_on};
    case tatbot_session::kDecideSkip: return {"skip", Answer::skip};
    case tatbot_session::kDecideRedraw: return {"redraw", Answer::redraw};
    case tatbot_session::kDecideLand: return {"land", Answer::land};
    default: return {"an unknown answer", Answer::land};
  }
}
}  // namespace

Ask::Ask(Arm& arm, std::shared_ptr<tatbot_session::SessionControl> control,
         std::shared_ptr<tatbot_session::MachineLink> machine, std::shared_ptr<const Rig> rig)
    : arm_(arm), control_(std::move(control)), machine_(std::move(machine)), rig_(std::move(rig)) {}

bool Ask::land_asked() const { return control_->land_requested(); }

// Only with the e-stop released, no controller error, the arm where it stood when it stopped and the same tool on it: all of
// it read now. What the wait read before the person answered would let a button through that was pressed since.
std::optional<std::string> Ask::go_on(const std::optional<Joints>& stood) const {
  if (const auto why = arm_.safety()->silent()) return why;
  const auto status = arm_.status();
  double turned = 0.0, moved = 0.0;
  if (stood) {
    const Joints here = arm_.measured();
    turned = (here - *stood).cwiseAbs().maxCoeff();
    moved = (rig_->kin->fk(here) - rig_->kin->fk(*stood)).topRightCorner<3, 1>().norm();
  }
  std::string fitted;
  try {
    fitted = tatbot_motion::FittedWorkspace::load(rig_->repo, rig_->arm).tool_id;
  } catch (const std::exception& why) {
    return std::string("which tool is fitted cannot be read: ") + why.what();
  }
  if (auto why = tatbot_session::continue_refusal(status.estop_ok, status.controller_error, turned, moved, fitted != rig_->fitted.tool_id))
    return why;
  return arm_.unlatch();
}

Answer Ask::wait(const std::string& kind, const std::string& asked, const std::string& op, std::size_t index, Run& run,
                 const Tell& tell, const Stopping& stopping, bool typed_only) {
  const auto runs = machine_ ? machine_->may_run(rig_->confirm_s()) : std::nullopt;
  const std::string why = runs ? asked + "; " + *runs + ": cut its power" : asked;
  const bool latched = kind == "latched";
  const auto config = rig_->stack["session"];
  const double timeout = config["resume_timeout_s"].as<double>(300.0);
  const bool lands_on_release = config["estop_release"].as<std::string>("land") != "decide";   // anything unknown: the stricter one
  struct Open {                                       // open before it is said: the answer may come at once
    SessionControl& control;
    Open(SessionControl& c, const std::string& k, bool typed) : control(c) { control.begin_wait(k, typed); }
    ~Open() { control.end_wait(); }                   // whoever still asks is told that nothing waits
  } open(*control_, kind, typed_only);
  if (latched) run.event(Event::KIND_LATCHED, why, op);
  if (kind == "uncertain") run.event(Event::KIND_UNCERTAIN, why, op);
  run.event(Event::KIND_DECISION, "waiting for a decision: " + why, op);
  if (tell) tell(op, index, latched ? Phase::PHASE_LATCHED : Phase::PHASE_PAUSED, 0.0);

  bool pressed = false;                               // as last heard: a silent driver is no button, and lets none go
  bool by_estop = false;                              // it was, since this wait began
  std::optional<Joints> stood;                        // where the arm stopped
  std::optional<ResumeWatch> watch;                   // only a latched arm lands by itself: a free one waits as long as it takes
  for (;;) {
    const auto status = arm_.status();
    if (pressed && status.estop_ok) run.event(Event::KIND_RELEASED, "the e-stop is released", op);
    if (!status.unheard) pressed = !status.estop_ok;
    if (control_->land_requested()) return Answer::land;   // asked for earlier in the goal. `stopping` is true for that too
    if (stopping()) throw Cancelled{};
    if (kind == "pause" && !status.text.empty()) return Answer::stopped_meanwhile;
    if (latched || status.latched) {
      if (!stood) {
        try {
          stood = arm_.measured();
        } catch (const std::runtime_error&) {         // the joints are silent: the e-stop and the time still count, below
        }
      }
      if (!watch) watch.emplace(std::nullopt);
      // Pressed on an arm that had latched for another reason, too: the driver keeps the first one.
      by_estop |= pressed || (status.latched && (status.reason == Safety::LATCH_ESTOP || status.reason == Safety::LATCH_ESTOP_STALE));
      if (const auto land = watch->landing_reason(arm_.now(), timeout, status.estop_ok, by_estop, lands_on_release,
                                                  latched && status.controller_error)) {
        run.event(Event::KIND_DECISION, *land, op);   // nobody answered
        return Answer::land;
      }
    } else {
      watch.reset();
    }

    const auto decision = control_->take(0.1);
    if (!decision) continue;
    auto refused = tatbot_session::check_decision(kind, *decision);
    if (!refused && *decision == tatbot_session::kDecideContinue) {
      // Interlock: a `continue` that comes as the button is let go does not win over the landing that follows it.
      if (by_estop && lands_on_release) refused = "after the e-stop the arm lands once the button is released (stack.yaml session.estop_release)";
      else if (latched && !stood) refused = "nobody has heard where the arm stopped: /joint_states is silent";
      else if (kind != "pause") refused = go_on(stood);
      else if (const auto now = arm_.status().text; !now.empty()) refused = now;   // it stopped while they answered
    }
    control_->answer(refused);
    const auto [name, answer] = said(*decision);
    run.event(Event::KIND_DECISION, refused ? name + (" refused: " + *refused) : name, op);
    if (refused) continue;
    run.row("decision", op, op.empty() ? std::nullopt : std::optional(index), {}, {{"decision", name}});
    return answer;
  }
}
}  // namespace tatbot::native
