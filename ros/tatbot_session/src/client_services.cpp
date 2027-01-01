#include "ros_client.hpp"
#include <action_msgs/srv/cancel_goal.hpp>
#include <std_msgs/msg/string.hpp>
#include <algorithm>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <sstream>

namespace tatbot_session::client {
namespace {
template <class Service>
WaitStatus wait_for_service_ready(Client& client, const typename rclcpp::Client<Service>::SharedPtr& service,
                                  Clock::duration timeout) {
  const auto until = Clock::now() + timeout;
  while (!service->wait_for_service(100ms)) {
    if (interrupted) throw Interrupt{};
    if (!client.ok()) return WaitStatus::Shutdown;
    if (Clock::now() >= until) return WaitStatus::Timeout;
  }
  return WaitStatus::Ready;
}
}  // namespace

std::string format_seconds(Clock::duration duration) {
  const double secs = std::chrono::duration<double>(duration).count();
  const double whole = std::nearbyint(secs);
  std::ostringstream out;
  if (std::abs(secs - whole) < 1e-6) {
    out << static_cast<long long>(whole);
  } else {
    out << std::fixed << std::setprecision(1) << secs;
  }
  return out.str();
}

std::string stamp() {
  const auto now = std::time(nullptr);
  std::tm local{};
  localtime_r(&now, &local);
  std::ostringstream out;
  out << std::put_time(&local, "%H:%M:%S");
  return out.str();
}

std::optional<SafetyState> safety(Client& client, Clock::duration budget) {
  std::optional<SafetyState> reading;
  auto sub = client.node->create_subscription<SafetyState>(safety_topic, 10, [&](const SafetyState& msg) {
    if (msg.arm == "xarm") reading = msg;
  });
  auto until = Clock::now() + budget;
  while (!reading && Clock::now() < until) {
    if (!client.spin()) break;
  }
  return reading;
}

Failure rejection(Client& client, const std::string& name) {
  const auto state = safety(client, 2s);
  return state && state->landed
    ? Failure(1, name + ": goal rejected: the xarm arm has landed and stays idle until it is woken: `tatbot ros draw` and "
                        "`tatbot ros calib run` wake it, or `ros2 run tatbot_session client wake` on the ros node")
    : Failure(kBusy, name + ": goal rejected: the arm is busy or not heard");
}

json::value latch(uint8_t code) {
  using S = SafetyState;
  switch (code) {
    case S::LATCH_NONE: return "none";
    case S::LATCH_ESTOP: return "estop";
    case S::LATCH_ESTOP_STALE: return "estop_stale";
    case S::LATCH_STALL: return "stall";
    case S::LATCH_OVER_VELOCITY: return "over_velocity";
    case S::LATCH_GUARD_TIP_LAG: return "guard_tip_lag";
    case S::LATCH_GUARD_PROBE: return "guard_probe";
    case S::LATCH_CONTROLLER_ERROR: return "controller_error";
    case S::LATCH_DEACTIVATED: return "deactivated";
    case S::LATCH_STEP_REFUSED: return "step_refused";
    case S::LATCH_GUARD_SNAG: return "guard_snag";
    default: return code;
  }
}
namespace {
json::object row(const SafetyState& s) {
  auto rounded = [](double x) {return std::nearbyint(x * 1000.) / 1000.;};
  return {{"estop_source", s.estop_source}, {"estop_ok", s.estop_ok}, {"estop_age_s", rounded(s.estop_age_s)},
          {"latched", s.latched}, {"latch_reason", latch(s.latch_reason)}, {"guard_mode", s.guard_mode},
          {"probe_triggered", s.probe_triggered}, {"landing", s.landing}, {"landed", s.landed},
          {"controller_error", s.controller_error}, {"machine_off", s.machine_off},
          {"machine_powered", s.machine_powered}, {"machine_reply_age_s", rounded(s.machine_reply_age_s)},
          {"rt_period_max_ms", rounded(s.rt_period_max_ms)}};
}
void print_arm(const std::string& name, const json::object& fields) {
  std::cout << name;
  for (const auto& [key, value] : fields) {
    std::cout << " " << key << "=";
    if (value.is_string()) std::cout << value.as_string().c_str();
    else if (value.is_bool()) std::cout << (value.as_bool() ? "True" : "False");
    else std::cout << json::serialize(value);
  }
  std::cout << std::endl;
}
}  // namespace

int status(Client& client, bool as_json) {
  std::map<std::string, SafetyState> states;
  auto sub = client.node->create_subscription<SafetyState>(safety_topic, 10,
      [&](const SafetyState& msg) { states[msg.arm] = msg; });
  auto until = Clock::now() + 2s;
  while (Clock::now() < until) {
    if (!client.spin(50ms)) break;
    if (!states.empty()) until = std::min(until, Clock::now() + 250ms);
  }
  json::object safety;
  for (const auto& [name, msg] : states) {
    safety[name] = row(msg);
    if (!as_json) print_arm(name, safety.at(name).as_object());
  }
  if (as_json) print({{"safety", safety}});
  else if (states.empty()) std::cout << "no /tatbot/safety (is the stack up?)\n";
  return states.empty() ? kUnreachable : 0;
}

int decide(Client& client, const std::string& choice) {
  using Req = Decide::Request;
  const std::map<std::string, uint8_t> codes{{"continue", Req::CONTINUE}, {"land", Req::LAND},
                                             {"redraw", Req::REDRAW}, {"skip", Req::SKIP}};
  if (!codes.count(choice)) throw Usage("decide expects continue, land, redraw or skip");
  auto request = std::make_shared<Req>();
  request->arm = "xarm";
  request->decision = codes.at(choice);
  auto service = client.node->create_client<Decide>("/tatbot/decide");
  const auto ready = wait_for_service_ready<Decide>(client, service, 10s);
  if (ready == WaitStatus::Shutdown) {
    throw std::runtime_error("/tatbot/decide: middleware shut down while waiting for server");
  }
  if (ready != WaitStatus::Ready) {
    throw Failure(kUnreachable, "/tatbot/decide: no server (is the stack up?)");
  }
  auto reply = service->async_send_request(request);
  const auto wait = client.wait_status(reply, 60s);
  if (wait == WaitStatus::Shutdown) {
    throw std::runtime_error("/tatbot/decide: middleware shut down while waiting for answer");
  }
  if (wait != WaitStatus::Ready) throw std::runtime_error("no answer");
  auto result = reply.get();
  print({{"accepted", result->accepted}, {"reason", result->reason}});
  return result->accepted ? 0 : 1;
}

int cancel_all(Client& client) {
  using Cancel = action_msgs::srv::CancelGoal;
  size_t count = 0;
  auto keys = client.node->create_publisher<std_msgs::msg::String>("/tatbot/keys/xarm", 10);
  for (const std::string name : {draw_action, touch_action}) {
    auto service = client.node->create_client<Cancel>(name + "/_action/cancel_goal");
    const auto ready = wait_for_service_ready<Cancel>(client, service, 5s);
    if (ready == WaitStatus::Shutdown) {
      print({{"ok", false}, {"message", name + ": middleware shut down"}});
      return 1;
    }
    if (ready != WaitStatus::Ready) {
      print({{"ok", false}, {"message", name + ": no server (is the stack up?)"}});
      return kUnreachable;
    }
    auto reply = service->async_send_request(std::make_shared<Cancel::Request>());
    const auto wait = client.wait_status(reply, 5s);
    if (wait == WaitStatus::Shutdown) {
      print({{"ok", false}, {"message", name + ": middleware shut down waiting for cancel"}});
      return 1;
    }
    if (wait != WaitStatus::Ready) {
      print({{"ok", false}, {"message", name + ": no answer to the cancel"}});
      return 1;
    }
    count += reply.get()->goals_canceling.size();
  }
  if (!count) {                                       // a drawing may wait for a cartridge, its goal ended: see swap()
    keys->publish(std_msgs::msg::String().set__data("cancel"));
    for (const auto until = Clock::now() + 300ms; Clock::now() < until && client.spin();) {}
  }
  auto text = count ? std::to_string(count) + " goal(s) cancelling; the arm holds" : "no goal running";
  print({{"ok", true}, {"canceling", count}, {"message", text}});
  return 0;
}
}  // namespace tatbot_session::client
