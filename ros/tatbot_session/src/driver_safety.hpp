#pragma once

#include <algorithm>
#include <limits>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <control_msgs/msg/dynamic_interface_group_values.hpp>
#include <rclcpp/rclcpp.hpp>

#include "machine_link.hpp"

namespace tatbot_session {

class DriverSafety {
 public:
  using Ptr = std::shared_ptr<DriverSafety>;
  using Values = std::unordered_map<std::string, double>;
  using Message = control_msgs::msg::DynamicInterfaceGroupValues;
  using Texts = std::unordered_map<int, std::string>;
  using Change = std::pair<Values, Values>;

  DriverSafety(const rclcpp::Node::SharedPtr& node, std::string group, const std::string& commands,
               std::vector<std::string> changes, Texts reasons, bool simulated, double guard)
      : group_(std::move(group)), changes_(std::move(changes)), reasons_(std::move(reasons)),
        clock_(node->get_clock()), simulated_(simulated), context_(node->get_node_base_interface()->get_context()),
        commands_(node->create_publisher<Message>(commands, 10)), guard_(guard) {}

  void set_machine(std::shared_ptr<MachineLink> machine) {
    std::lock_guard lock(mutex_);
    machine_ = std::move(machine);
    if (flag_locked("latched")) interrupt_machine();
  }

  // From the GPIO subscription, in order. Interlock: the machine is off with the message that says latched.
  std::optional<Change> update(const Message& msg) {
    const auto& groups = msg.interface_groups;
    const auto found = std::find(groups.begin(), groups.end(), group_);
    const auto index = static_cast<size_t>(found - groups.begin());
    if (found == groups.end() || index >= msg.interface_values.size()) return {};
    const auto& row = msg.interface_values[index];
    Values values;
    for (size_t i = 0; i < std::min(row.interface_names.size(), row.values.size()); ++i)
      values[row.interface_names[i]] = row.values[i];

    std::optional<Change> change;
    {
      std::lock_guard lock(mutex_);
      const bool latched = value_locked("latched") >= 0.5;
      values.swap(values_);
      heard_ = now();
      if (!latched && flag_locked("latched")) interrupt_machine();
      for (const auto& key : changes_) {
        const auto old = values.find(key), current = values_.find(key);
        if (old == values.end() ? current != values_.end()
                                : current == values_.end() || current->second != old->second) {
          change.emplace(std::move(values), values_);
          break;
        }
      }
    }
    ready_.notify_all();
    return change;
  }

  // Interlock: a driver nobody hears may have latched, or heard the e-stop, since. After kSilent it counts as latched with the
  // e-stop not heard, until it speaks again. No message says that none comes, so a timer calls this: the machine goes off.
  void look() {
    {
      std::lock_guard lock(mutex_);
      if (!silent_locked()) return;
      interrupt_machine();
    }
    ready_.notify_all();
  }

  Values values() const {
    std::lock_guard lock(mutex_);
    Values out = values_;
    if (silent_locked()) out["latched"] = 1., out["estop_ok"] = 0., out["latch_reason"] = 0.;
    return out;
  }

  bool flag(const std::string& name, double fallback = 0.) const {
    std::lock_guard lock(mutex_);
    return flag_locked(name, fallback);
  }

  std::optional<std::string> silent() const {         // why nothing can be asked of the driver now
    std::lock_guard lock(mutex_);
    if (silent_locked()) return kUnheard;
    return {};
  }

  std::optional<std::string> latch() const {
    std::lock_guard lock(mutex_);
    return latch_locked();
  }

  std::optional<std::string> blocked() const {
    std::lock_guard lock(mutex_);
    if (auto reason = latch_locked()) return reason;
    if (flag_locked("controller_error")) return "controller_error";
    if (!flag_locked("estop_ok", 1.)) return "e-stop pressed or silent";
    return {};
  }

  void write(const Values& values) {
    std::lock_guard lock(output_);
    if (auto level = values.find("guard_mode"); level != values.end()) guard_ = level->second;
    Message msg;
    msg.header.stamp = clock_->now();
    msg.interface_groups.push_back(group_);
    auto& command = msg.interface_values.emplace_back();
    command.interface_names.emplace_back("guard_mode");
    command.values.push_back(guard_);
    for (const auto& [key, value] : values) {
      if (key == "guard_mode") continue;
      command.interface_names.push_back(key);
      command.values.push_back(value);
    }
    commands_->publish(msg);
  }

  bool request(const std::string& command, const std::string& ack, double id, double timeout) {
    const double deadline = now() + timeout;
    while (now() < deadline) {
      write({{command, id}});
      if (wait(ack, id, 0.1)) return true;
    }
    return false;
  }

  bool wait(const std::string& key, double expected, double timeout, bool interrupt_on_latch = false, bool as_flag = false) {
    const double deadline = now() + timeout;
    std::unique_lock lock(mutex_);
    auto matched = [&] {
      return as_flag ? flag_locked(key) == (expected != 0.) : value_locked(key, NAN) == expected;
    };
    while (!matched() && !(interrupt_on_latch && flag_locked("latched"))) {
      if (!context_->is_valid()) throw std::runtime_error("session closed waiting on GPIO");
      const double remaining = deadline - now();
      if (remaining <= 0.) return false;
      ready_.wait_for(lock, std::chrono::duration<double>(std::min(remaining, 0.05)));
    }
    return true;
  }

 private:
  static constexpr double kSilent = 0.5;              // s. It comes at 100 Hz
  static constexpr const char* kUnheard = "the driver's safety state is silent";

  // Not once it has landed: then it is at rest and takes nothing until it is woken, and the wake itself stops the messages for seconds.
  bool silent_locked() const { return !values_.empty() && value_locked("landed") < 0.5 && now() - heard_ > kSilent; }
  void interrupt_machine() {
    if (machine_) machine_->set(false);
  }

  int reason_locked() const {
    const double reason = value_locked("latch_reason");
    return std::isfinite(reason) && std::abs(reason) <= std::numeric_limits<int>::max()
               ? static_cast<int>(reason) : 0;
  }
  std::optional<std::string> latch_locked() const {
    if (silent_locked()) return kUnheard;
    if (!flag_locked("latched")) return {};
    const int code = reason_locked();
    const auto text = reasons_.find(code);
    return text == reasons_.end() ? std::to_string(code) : text->second;
  }
  double value_locked(const std::string& key, double fallback = 0.) const {
    const auto it = values_.find(key);
    return it == values_.end() ? fallback : it->second;
  }
  bool flag_locked(const std::string& key, double fallback = 0.) const {
    if (silent_locked() && (key == "latched" || key == "estop_ok")) return key == "latched";
    return value_locked(key, fallback) >= 0.5;
  }
  double now() const {
    return simulated_ ? clock_->now().nanoseconds() * 1e-9
                      : std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }

  const std::string group_;
  const std::vector<std::string> changes_;
  const Texts reasons_;
  rclcpp::Clock::SharedPtr clock_;
  const bool simulated_;
  rclcpp::Context::SharedPtr context_;
  rclcpp::Publisher<Message>::SharedPtr commands_;
  std::mutex output_;
  double guard_;
  mutable std::mutex mutex_;
  Values values_;
  double heard_ = 0.;
  std::shared_ptr<MachineLink> machine_;
  std::condition_variable ready_;
};
}  // namespace tatbot_session
