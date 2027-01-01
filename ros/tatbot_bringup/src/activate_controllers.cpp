// One startup sequence for the stack's controller manager. The launch supplies
// controller types and per-controller parameter files directly to the manager.
#include <controller_manager_msgs/srv/configure_controller.hpp>
#include <controller_manager_msgs/srv/list_controllers.hpp>
#include <controller_manager_msgs/srv/load_controller.hpp>
#include <controller_manager_msgs/srv/switch_controller.hpp>
#include <rclcpp/rclcpp.hpp>

#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace std::chrono_literals;
namespace srv = controller_manager_msgs::srv;
using Node = rclcpp::Node::SharedPtr;

constexpr int STARTS = 3;
constexpr auto START_ENV = "TATBOT_ACTIVATION_START";

struct NoReply : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Register all four clients before asking the manager for its state. Keep them
// and their executor alive for this entire start, including the last switch.
// This keeps client teardown out of the request sequence on Zenoh 0.2.10.
class Activation {
 public:
  Activation() { executor_.add_node(node_); }

  // From the state it is in to active, so that a fresh start goes on where the last one stopped.
  void activate(const std::string& name) {
    auto now = state(name);
    if (now.empty()) {
      srv::LoadController::Request load;
      load.name = name;
      if (!call(load_, load)->ok)
        throw std::runtime_error("could not load " + name);
      now = "unconfigured";
    }
    if (now == "unconfigured") {
      srv::ConfigureController::Request configure;
      configure.name = name;
      if (!call(configure_, configure)->ok)
        throw std::runtime_error("could not configure " + name);
    }
    if (now != "active") {
      srv::SwitchController::Request start;
      start.activate_controllers = {name};
      start.strictness = srv::SwitchController::Request::STRICT;
      start.activate_asap = true;
      start.timeout.sec = 5;
      if (!call(switch_, start)->ok)
        throw std::runtime_error("could not activate " + name);
    }
    RCLCPP_INFO(node_->get_logger(), "Activated %s", name.c_str());
  }

  // Offline supervisor only. Switch on the manager's update loop before
  // shutdown can tear down a trajectory that the loop is still reading.
  void stop_trajectory(const std::string& name) {
    srv::SwitchController::Request stop;
    stop.deactivate_controllers = {name};
    stop.strictness = srv::SwitchController::Request::STRICT;
    stop.timeout.sec = 1;
    if (!call(switch_, stop)->ok) throw std::runtime_error("could not deactivate " + name);
    RCLCPP_INFO(node_->get_logger(), "Deactivated %s", name.c_str());
  }

 private:
  template <class Service>
  typename Service::Response::SharedPtr call(const std::shared_ptr<rclcpp::Client<Service>>& client,
                                             typename Service::Request request) {
    const std::string path = client->get_service_name();
    if (!client->wait_for_service(60s)) throw std::runtime_error(path + " unavailable");
    auto reply = client->async_send_request(std::make_shared<typename Service::Request>(std::move(request)));
    if (executor_.spin_until_future_complete(reply, wait_) != rclcpp::FutureReturnCode::SUCCESS)
      throw NoReply(path + " did not reply");
    return reply.get();
  }

  // The controller's state as the manager lists it, or "" when it is not loaded.
  std::string state(const std::string& name) {
    const auto listed = call(list_, srv::ListControllers::Request{});
    for (const auto& controller : listed->controller)
      if (controller.name == name) return controller.state;
    return "";
  }

  Node node_ = std::make_shared<rclcpp::Node>("tatbot_activate_controllers");
  const std::chrono::duration<double> wait_{node_->declare_parameter("reply_s", 10.0)};
  rclcpp::Client<srv::ListControllers>::SharedPtr list_ =
      node_->create_client<srv::ListControllers>("/controller_manager/list_controllers");
  rclcpp::Client<srv::LoadController>::SharedPtr load_ =
      node_->create_client<srv::LoadController>("/controller_manager/load_controller");
  rclcpp::Client<srv::ConfigureController>::SharedPtr configure_ =
      node_->create_client<srv::ConfigureController>("/controller_manager/configure_controller");
  rclcpp::Client<srv::SwitchController>::SharedPtr switch_ =
      node_->create_client<srv::SwitchController>("/controller_manager/switch_controller");
  rclcpp::executors::SingleThreadedExecutor executor_;
};

// After a lost reply this process can stay deaf: with rmw_zenoh 0.2.10 no later reply reached it either, and closing
// its connection hung. So it is replaced by a new one, up to STARTS in all, and never shut down.
[[noreturn]] void start_afresh(char** argv, const NoReply& error) {
  const char* const before = std::getenv(START_ENV);
  const int start = before ? std::atoi(before) : 1;
  std::cerr << "activate_controllers: " << error.what() << " (start " << start << " of " << STARTS << ")" << std::endl;
  if (start < STARTS) {
    setenv(START_ENV, std::to_string(start + 1).c_str(), 1);
    execv("/proc/self/exe", argv);
    std::cerr << "activate_controllers: could not start afresh: " << std::strerror(errno) << std::endl;
  }
  std::_Exit(1);
}
}  // namespace

int main(int argc, char** argv) {
  int result = 0;
  bool stopping = false;
  std::unique_ptr<Activation> startup;
  try {
    const auto args = rclcpp::init_and_remove_ros_arguments(argc, argv);
    if (args.size() < 2) throw std::invalid_argument("expected controller names in activation order");
    startup = std::make_unique<Activation>();
    stopping = args[1] == "--deactivate-trajectory";
    if (stopping) {
      if (args.size() != 3) throw std::invalid_argument("expected one trajectory controller");
      startup->stop_trajectory(args[2]);
    } else {
      for (std::size_t i = 1; i < args.size(); ++i) startup->activate(args[i]);
    }
  } catch (const NoReply& error) {
    if (!stopping) start_afresh(argv, error);
    std::cerr << "activate_controllers: " << error.what() << '\n';
    result = 1;
  } catch (const std::exception& error) {
    std::cerr << "activate_controllers: " << error.what() << '\n';
    result = 1;
  }
  // The same fault can hang or abort the closing of the connection, when all is done. The system closes it.
  std::fflush(nullptr);
  std::_Exit(result);
}
