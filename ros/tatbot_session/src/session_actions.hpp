#pragma once

#include "session_server.hpp"
#include "pulse.hpp"
#include <map>
#include <optional>
#include <utility>

namespace tatbot_session::ros {

struct RunPorts;

// Project once from the effective stack already used to construct the executors.
// mock and fake both use wall time. Only sim follows the simulator clock.
struct SessionSettings {
  double landing_budget_s{};
  std::string hardware;
  std::vector<std::string> arms;
  bool simulated() const { return hardware == "sim"; }
  const std::string& arm_or_first(const std::string& arm) const {
    return arm.empty() ? arms.at(0) : arm;
  }
  const std::vector<std::string>& arms_or_all(const std::vector<std::string>& requested) const {
    return requested.empty() ? arms : requested;
  }
};

// Both the physical link and a simulation sink share the same Pulse lease.
struct SessionSwitch {
  Pulse::Power power;
  Pulse::Off off;
  std::function<std::string()> why_off;

  template <typename Link>
  static SessionSwitch from_link(std::shared_ptr<Link> link) {
    return {[link](double timeout, double duration) { return link->pulse(timeout, duration); },
            [link] { link->set(false); }, [link] { return link->why_off(); }};
  }
};

// An idle recovery can plan clearance motion. Decisions for a running goal
// instead go straight to its control queue, even when the planner is busy.
struct Arm {
  std::shared_ptr<SessionControl> control;
  std::function<bool()> landed;
  std::function<std::string()> blocked;
  using Idle = std::function<SessionControl::Reply(int, bool, bool)>;
  Idle idle;
  std::function<void()> report_landed;
  std::function<bool()> estop_ok;
  // Keep the shared driver, never a snapshot of its flags.
  template <typename Safety>
  static Arm from_driver(std::shared_ptr<SessionControl> control, std::shared_ptr<Safety> safety,
                         Idle idle, std::function<void()> report_landed) {
    return {std::move(control), [safety] { return safety->flag("landed"); },
            [safety] { return safety->blocked().value_or(""); }, std::move(idle),
            std::move(report_landed), [safety] { return safety->flag("estop_ok", 1.); }};
  }

  SessionControl::Reply decide(int decision, double timeout, bool asked, bool clear) const;
};

struct SessionActions : Application {
  bool admit(const Draw::Goal&) final;
  bool admit(const Touch::Goal&) final;
  Outcome perform(Action<Draw>) final;
  Outcome perform(Action<Touch>) final;
  Outcome perform(Action<Land>) final;
  void decide(const Decide::Request&, Decide::Response&) final;
  void pulse(const SetBool::Request&, SetBool::Response&) final;
  void disarm() final;
  bool admit_arms(const std::vector<std::string>& arms) const;
 protected:
  void configure(SessionSettings settings, const std::function<Arm(const std::string&)>& arm,
                 const std::function<std::optional<SessionSwitch>(const std::string&)>& machine);
  void release_ports();
  rclcpp::Node::SharedPtr node_;

  // The adapter keeps its per-goal resources alive for this synchronous call.
  using Run = std::function<Outcome(RunPorts&)>;
  virtual Outcome with_run(const std::string& name, std::shared_ptr<SessionControl> control,
                           const Run& run) = 0;

 private:
  SessionSettings settings_{};
  std::map<std::string, Arm> arms_;
  std::unique_ptr<Pulse> pulse_;
  std::function<std::string()> why_off_;
  template <typename A>
  Outcome invoke(Action<A> call, const std::string& name);
  void await_landing(const SessionControl& control) const;
};

}  // namespace tatbot_session::ros
