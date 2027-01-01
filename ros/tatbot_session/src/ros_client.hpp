#pragma once
#include <boost/json.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tatbot_interfaces/action/draw.hpp>
#include <tatbot_interfaces/action/land.hpp>
#include <tatbot_interfaces/action/touch.hpp>
#include <tatbot_interfaces/msg/safety_state.hpp>
#include <tatbot_interfaces/srv/decide.hpp>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tatbot_session::client {
using namespace std::chrono_literals;
namespace json = boost::json;
using tatbot_interfaces::action::Draw;
using tatbot_interfaces::action::Land;
using tatbot_interfaces::action::Touch;
using tatbot_interfaces::msg::SafetyState;
using tatbot_interfaces::srv::Decide;
using Clock = std::chrono::steady_clock;
using Node = rclcpp::Node::SharedPtr;
using Args = std::vector<std::string>;
inline volatile std::sig_atomic_t interrupted = 0;
inline constexpr char draw_action[] = "/tatbot/draw";
inline constexpr char touch_action[] = "/tatbot/touch";
inline constexpr char land_action[] = "/tatbot/land";
inline constexpr char safety_topic[] = "/tatbot/safety";

struct Interrupt {};
struct Usage : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};
constexpr int kUnreachable = 5, kBusy = 6;   // as every `tatbot` verb exits
struct Failure : std::runtime_error {
  int code;
  Failure(int exits, const std::string& why) : std::runtime_error(why), code(exits) {}
};
// The words that `tatbot ros draw --progress` and the kiosk take a lost drawing's reason from.
inline void complain(const std::string& why) { std::cerr << "tatbot_session client: " << why << std::endl; }
// Keep the historical field separators used by line-oriented run followers.
inline void print(const json::object& object) {
  std::string line = "{";
  for (const auto& [key, value] : object) {
    if (line.size() > 1) line += ", ";
    line += json::serialize(key) + ": " + json::serialize(value);
  }
  std::cout << line << "}" << std::endl;
}

enum class WaitStatus { Ready, Timeout, Shutdown };

struct WaitTimeouts {
  Clock::duration server = 10s;
  Clock::duration accept = 10s;
  Clock::duration result_requery_delay = 500ms;
  Clock::duration terminal_result = 5s;
  Clock::duration server_lost = 5s;
  Clock::duration cancel = 5s;
  Clock::duration cancel_result = 30s;
};

std::string format_seconds(Clock::duration duration);

struct Client {
  rclcpp::Context::SharedPtr context;
  Node node;
  rclcpp::executors::SingleThreadedExecutor executor;
  WaitTimeouts timeouts;

  explicit Client(rclcpp::Context::SharedPtr ctx = rclcpp::contexts::get_global_default_context(),
                  WaitTimeouts wait_timeouts = {},
                  const std::string& name = "tatbot_session_client")
      : context(std::move(ctx)),
        node(make_node(context, name)),
        executor(make_executor_options(context)),
        timeouts(wait_timeouts) {
    executor.add_node(node);
  }

  bool ok() const { return context && context->is_valid(); }

  bool spin(std::chrono::nanoseconds limit = 100ms, bool honor_interrupt = true) {
    if (honor_interrupt && interrupted) throw Interrupt{};
    if (!ok()) return false;
    executor.spin_once(limit);
    if (honor_interrupt && interrupted) throw Interrupt{};
    return ok();
  }

  template <class F>
  WaitStatus wait_status(F& reply, Clock::duration timeout = Clock::duration::max(),
                         bool honor_interrupt = true) {
    const auto start = Clock::now();
    while (reply.wait_for(0ms) != std::future_status::ready) {
      if (honor_interrupt && interrupted) throw Interrupt{};
      if (!ok()) return WaitStatus::Shutdown;
      const auto elapsed = Clock::now() - start;
      if (elapsed >= timeout) return WaitStatus::Timeout;
      auto slice = std::chrono::nanoseconds(100ms);
      if (timeout != Clock::duration::max()) {
        const auto left = std::chrono::duration_cast<std::chrono::nanoseconds>(timeout - elapsed);
        if (left < slice) slice = std::max(left, std::chrono::nanoseconds(1ms));
      }
      executor.spin_once(slice);
    }
    return WaitStatus::Ready;
  }

  template <class F>
  bool wait(F& reply, Clock::duration timeout = Clock::duration::max()) {
    return wait_status(reply, timeout) == WaitStatus::Ready;
  }

 private:
  static Node make_node(const rclcpp::Context::SharedPtr& ctx, const std::string& name) {
    rclcpp::NodeOptions options;
    options.context(ctx);
    return std::make_shared<rclcpp::Node>(name, options);
  }
  static rclcpp::ExecutorOptions make_executor_options(const rclcpp::Context::SharedPtr& ctx) {
    rclcpp::ExecutorOptions opts;
    opts.context = ctx;
    return opts;
  }
};

std::string stamp();
// The arm's newest safety state within `budget`, or none.
std::optional<SafetyState> safety(Client& client, Clock::duration budget);
Failure rejection(Client& client, const std::string& name);
int status(Client& client, bool as_json);
int decide(Client& client, const std::string& choice);
json::value latch(uint8_t code);
int wake(Client& client);
int cancel_all(Client& client);
std::string read_json_text(const std::filesystem::path& path);
std::pair<Draw::Goal, std::string> draw_goal(const Args& args);
int draw(Client& client, const Args& args);
int touch(Client& client, const Args& args);
int land(Client& client);
using Keypad = std::function<bool(const std::string& arm)>;
int confirm_swap(json::object swap, const std::string& run_id, const std::string& path, const Keypad& enter);
int swap(Client& client, const Draw::Result& result, const std::string& path);
void draw_report(bool ok, const Draw::Result& result);
std::optional<json::object> pending_swap(const std::string& directory);
Touch::Goal touch_goal(const Args& args);
}  // namespace tatbot_session::client
