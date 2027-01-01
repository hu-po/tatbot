#include "ros_client.hpp"
#include "client_wake.hpp"
#include <controller_manager_msgs/srv/set_hardware_component_state.hpp>
#include <controller_manager_msgs/srv/switch_controller.hpp>
#include <lifecycle_msgs/msg/state.hpp>

namespace tatbot_session::client {
namespace {
constexpr auto timeout = 10s;
using Switch = controller_manager_msgs::srv::SwitchController;
using Hardware = controller_manager_msgs::srv::SetHardwareComponentState;
using State = lifecycle_msgs::msg::State;

struct Device {
  Client& client;
  template <class S>
  bool call(const std::string& method, std::shared_ptr<typename S::Request> request, bool restoring = false) {
    const auto name = "/controller_manager/" + method;
    auto service = client.node->create_client<S>(name);
    const auto discover_until = Clock::now() + timeout;
    while (!service->wait_for_service(100ms)) {
      if (interrupted && !restoring) throw Interrupt{};
      if (!client.ok()) throw std::runtime_error(name + ": middleware shut down");
      if (Clock::now() >= discover_until) throw std::runtime_error(name + ": no service (is the stack up?)");
    }
    if (interrupted && !restoring) throw Interrupt{};
    auto reply = service->async_send_request(request);
    // Finish a sent switch even on SIGINT. In particular, do not lose
    // the deactivation acknowledgement needed for controller restoration.
    const auto status = client.wait_status(reply, timeout, false);
    if (status == WaitStatus::Shutdown) throw std::runtime_error(name + ": middleware shut down");
    if (status != WaitStatus::Ready) throw std::runtime_error(name + ": no answer within 10 s");
    return reply.get()->ok;
  }
  void controllers(bool active) {
    auto req = std::make_shared<Switch::Request>();
    (active ? req->activate_controllers : req->deactivate_controllers) =
        {"xarm_arm_controller", "xarm_safety_controller"};
    // Off already: a wake that was cut off left them so, and this one goes on from there.
    req->strictness = active ? Switch::Request::STRICT : Switch::Request::BEST_EFFORT;
    if (!call<Switch>("switch_controller", req, active))
      throw std::runtime_error(active ? "switch_controller refused activation" : "switch_controller refused deactivation");
  }
  void hardware(bool active, bool restoring = false) {
    auto req = std::make_shared<Hardware::Request>();
    req->name = "xarm_arm";
    req->target_state.id = active ? State::PRIMARY_STATE_ACTIVE : State::PRIMARY_STATE_INACTIVE;
    req->target_state.label = active ? "active" : "inactive";
    if (!call<Hardware>("set_hardware_component_state", req, restoring))
      throw std::runtime_error(req->name + " did not go " + req->target_state.label);
  }
};
int failure(const std::string& message) {
  print({{"ok", false}, {"arm", "xarm"}, {"message", message}});
  return 1;
}
}  // namespace

int wake(Client& client) {
  auto state = safety(client, 2s);
  if (!state) return failure("no /tatbot/safety for the xarm arm (is the stack up?)"), kUnreachable;
  if (!state->landed) {
    print({{"ok", true}, {"arm", "xarm"}, {"woken", false}, {"message", "xarm: not landed; left as it is"}});
    return 0;
  }
  try {
    Device device{client};
    cycle(device);
  } catch (const std::exception& error) {
    return failure(std::string(error.what()) + ": wake it once more, then restart the stack (tatbot ros up)");
  }
  bool heard = false;
  const auto until = Clock::now() + timeout;
  while (Clock::now() < until) {
    state = safety(client, 1s);
    heard |= state.has_value();
    if (!state || state->landed) continue;
    bool ok = !state->latched && state->estop_ok && !state->controller_error;
    auto reason = latch(state->latch_reason);
    auto why = reason.is_string() ? std::string(reason.as_string().c_str()) : json::serialize(reason);
    print({{"ok", ok}, {"arm", "xarm"}, {"woken", true}, {"latched", state->latched},
           {"message", ok ? "xarm: awake, holding its rest" : "xarm: awake but held (" + why + ")"}});
    return ok ? 0 : 1;
  }
  return failure(heard ? "xarm: still reports landed after the cycle"
                       : "xarm: nothing more was heard of it for 10 s after the cycle, so it may be awake: wake it once more");
}
}  // namespace tatbot_session::client
