#include "session_actions.hpp"
#include "session_run.hpp"

#include <rclcpp/rclcpp.hpp>
#include <chrono>

namespace tatbot_session::ros {
using namespace std::chrono_literals;

SessionControl::Reply Arm::decide(int decision, double timeout, bool asked, bool clear) const {
  if (decision != Decide::Request::CONTINUE && decision != Decide::Request::LAND &&
      decision != Decide::Request::SKIP && decision != Decide::Request::REDRAW)
    return {false, "unknown decision " + std::to_string(decision)};
  // A client can see the latch while cancellation is still draining the
  // controller goal, before recovery starts accepting decisions.
  if (decision == Decide::Request::CONTINUE && control->goal_active() && !control->waiting() && !estop_ok())
    return {false, "the e-stop is pressed or silent"};
  if (auto ticket = control->submit(decision, timeout)) return control->result(ticket);
  struct Release {
    SessionControl& control;
    ~Release() { control.finish_action(); }
  } release{*control};
  return idle(decision, asked, clear);
}

void SessionActions::configure(SessionSettings settings, const std::function<Arm(const std::string&)>& arm,
                               const std::function<std::optional<SessionSwitch>(const std::string&)>& machine) {
  settings_ = std::move(settings);
  for (const auto& name : settings_.arms) arms_[name] = arm(name);
  if (settings_.arms.empty()) return;
  const auto& first = settings_.arms.front();
  if (auto link = machine(first)) {
    why_off_ = std::move(link->why_off);
    pulse_ = std::make_unique<Pulse>(arms_.at(first).control, std::move(link->power), std::move(link->off));
  }
}

void SessionActions::release_ports() {
  arms_.clear();
  pulse_.reset();
  why_off_ = nullptr;
  node_.reset();
}

bool SessionActions::admit_arms(const std::vector<std::string>& arms) const {
  if (arms.empty()) return false;
  for (const auto& name : arms) {
    const auto found = arms_.find(name);
    if (found == arms_.end() || found->second.control->busy()) return false;
    if (found->second.landed()) {
      found->second.report_landed();
      return false;
    }
  }
  return true;
}
bool SessionActions::admit(const Draw::Goal& goal) {
  return admit_arms(settings_.arms_or_all(goal.arms));
}
bool SessionActions::admit(const Touch::Goal& goal) {
  return admit_arms({settings_.arm_or_first(goal.arm)});
}

template <typename A>
Outcome SessionActions::invoke(Action<A> call, const std::string& name) {
  const auto found = arms_.find(name);
  if (found == arms_.end()) {
    call.result.message = "arm " + name + " is unknown or busy";
    return Outcome::abort;
  }
  auto control = found->second.control;
  return with_run(name, control, [&](RunPorts& run) { return run_action(*control, name, run, call); });
}

Outcome SessionActions::perform(Action<Draw> call) {
  const auto& names = settings_.arms_or_all(call.request.arms);
  if (names.size() != 1) {
    call.result.message = "a program requires exactly one arm";
    return Outcome::abort;
  }
  return invoke(call, names.front());
}

Outcome SessionActions::perform(Action<Touch> call) {
  return invoke(call, settings_.arm_or_first(call.request.arm));
}

void SessionActions::decide(const Decide::Request& req, Decide::Response& res) {
  const auto arm = arms_.find(settings_.arm_or_first(req.arm));
  if (arm == arms_.end()) {
    res.accepted = false;
    res.reason = "unknown arm " + req.arm;
    return;
  }
  std::tie(res.accepted, res.reason) = arm->second.decide(req.decision, 15., true, false);
}

void SessionActions::await_landing(const SessionControl& control) const {
  auto context = node_->get_node_base_interface()->get_context();
  if (settings_.simulated()) {
    auto clock = node_->get_clock();
    const auto until = clock->now() + rclcpp::Duration::from_seconds(settings_.landing_budget_s + 30.);
    while (control.busy() && context->is_valid() && clock->now() < until)
      clock->sleep_until(clock->now() + rclcpp::Duration::from_seconds(0.1), context);
  } else {
    const auto until = Pulse::Clock::now() + std::chrono::duration<double>(settings_.landing_budget_s + 30.);
    while (control.busy() && context->is_valid() && Pulse::Clock::now() < until)
      std::this_thread::sleep_for(100ms);
  }
}

Outcome SessionActions::perform(Action<Land> call) {
  bool all = true;
  for (const auto& name : settings_.arms_or_all(call.request.arms)) {
    bool landed = false;
    std::string text = "unknown arm";
    auto found = arms_.find(name);
    if (found != arms_.end()) {
      Land::Feedback feedback;
      feedback.arm = name;
      feedback.text = "landing";
      call.feedback(feedback);
      const auto& arm = found->second;
      std::tie(landed, text) = arm.decide(Decide::Request::LAND, settings_.landing_budget_s + 10., false,
                                          call.request.clear_of_skin);
      if (landed && arm.control->busy()) {
        await_landing(*arm.control);
        landed = arm.landed();
        text = landed ? "landed" : "not landed";
      }
    }
    call.result.landed.push_back(landed);
    if (!call.result.message.empty()) call.result.message += "; ";
    call.result.message += name + ": " + text;
    all &= landed;
  }
  return all ? Outcome::success : Outcome::abort;     // an arm that holds has not landed, whoever asked
}

void SessionActions::pulse(const SetBool::Request& req, SetBool::Response& res) {
  if (!pulse_) {
    res.success = false;
    res.message = "no machine switch configured";
    return;
  }
  auto blocked = req.data ? arms_.at(settings_.arms.at(0)).blocked() : std::string();
  std::tie(res.success, res.message) = pulse_->command(req.data, blocked);
  if (!res.success && res.message.empty()) res.message = why_off_();
}
void SessionActions::disarm() {
  if (pulse_) pulse_->close();
}
}  // namespace tatbot_session::ros
