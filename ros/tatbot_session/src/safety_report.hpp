#pragma once

#include "driver_safety.hpp"
#include <tatbot_interfaces/msg/safety_state.hpp>

namespace tatbot_session {
// Serialize one coherent GPIO snapshot for the timer and for transitions.
// The reporter has no commands. It never authorizes motion or clears a latch.
struct SwitchReading {
  bool off{true}, powered{};
  double age{-1.};
};

using SafetyState = tatbot_interfaces::msg::SafetyState;
inline SafetyState safety_message(const DriverSafety::Values& values, const std::string& arm,
                                  const std::vector<std::string>& joints, SwitchReading machine) {
  auto number = [&](const char* key, double fallback = 0.) {
    auto it = values.find(key);
    return it == values.end() || !std::isfinite(it->second) ? fallback : it->second;
  };
  auto code = [&](const char* key) {
    auto value = number(key);
    return value >= 0 && value <= 255 ? static_cast<uint8_t>(value) : uint8_t{};
  };
  SafetyState msg;
  msg.arm = arm;
  msg.estop_source = code("estop_source");
  msg.estop_ok = !values.count("estop_ok") || number("estop_ok") >= .5;
  msg.estop_age_s = number("estop_age_s", -1.);
  msg.probe_triggered = number("probe_triggered") >= .5;
  msg.latched = number("latched") >= .5;
  msg.latch_reason = code("latch_reason");
  msg.guard_tripped = number("guard_tripped") >= .5;
  msg.guard_mode = code("guard_mode");
  for (const auto& joint : joints) {
    auto value = number(joint.c_str(), NAN);
    if (!std::isfinite(value)) {
      msg.trip_joints.clear();
      break;
    }
    msg.trip_joints.push_back(value);
  }
  msg.landing = number("landing") >= .5;
  msg.landed = number("landed") >= .5;
  msg.controller_error = number("controller_error") >= .5;
  msg.machine_off = machine.off;
  msg.machine_powered = machine.powered;
  msg.machine_reply_age_s = machine.age;
  msg.rt_period_max_ms = number("rt_period_max_ms");
  return msg;
}

class SafetyReport {
 public:
  using Ptr = std::shared_ptr<SafetyReport>;
  SafetyReport(const rclcpp::Node::SharedPtr& node, std::string arm, const std::string& topic,
               std::vector<std::string> joints, DriverSafety::Ptr driver, std::shared_ptr<MachineLink> link)
      : clock_(node->get_clock()), publisher_(node->create_publisher<SafetyState>(topic, 20)),
        arm_(std::move(arm)), joints_(std::move(joints)), driver_(std::move(driver)), link_(std::move(link)) {}

  void send() {
    std::lock_guard lock(mutex_);
    auto values = driver_->values();
    if (values.empty()) return;
    auto msg = safety_message(values, arm_, joints_, reading());
    msg.stamp = clock_->now();
    publisher_->publish(msg);
  }

 private:
  SwitchReading reading() const {
    if (!link_) return {true, false, 0.};             // no machine: it is off
    SwitchReading result;
    result.off = link_->is_off();
    if (auto answer = link_->answer()) {
      using Seconds = std::chrono::duration<double>;
      result.powered = answer->powered;
      result.age = std::max(0., Seconds(std::chrono::steady_clock::now().time_since_epoch()).count() - answer->at);
    }
    return result;
  }
  std::mutex mutex_;
  rclcpp::Clock::SharedPtr clock_;
  rclcpp::Publisher<SafetyState>::SharedPtr publisher_;
  std::string arm_;
  std::vector<std::string> joints_;
  DriverSafety::Ptr driver_;
  std::shared_ptr<MachineLink> link_;
};
}  // namespace tatbot_session
