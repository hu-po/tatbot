#pragma once
#include "action_task.hpp"

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <rclcpp/node.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <tatbot_interfaces/action/draw.hpp>
#include <tatbot_interfaces/action/land.hpp>
#include <tatbot_interfaces/action/touch.hpp>
#include <tatbot_interfaces/srv/decide.hpp>

namespace tatbot_session::ros {
using tatbot_interfaces::action::Draw;
using tatbot_interfaces::action::Land;
using tatbot_interfaces::action::Touch;
using tatbot_interfaces::srv::Decide;
using std_srvs::srv::SetBool;

struct Names {
  std::string node, draw, touch, land, decide, pulse;
};

template <typename A>
struct Action {
  const typename A::Goal& request;
  std::function<bool()> stopping;
  std::function<void(const typename A::Feedback&)> feedback;
  typename A::Result& result;
};

using Failure = std::function<void(std::string)>;

// Synchronous operations run on dedicated tasks. An application never owns
// the ROS context or a goal handle and cannot send a second terminal result.
struct Application {
  virtual ~Application() = default;
  virtual Names names() = 0;
  virtual void open(rclcpp::Node::SharedPtr node, Failure failed) = 0;
  virtual bool admit(const Draw::Goal&) = 0;
  virtual bool admit(const Touch::Goal&) = 0;
  virtual Outcome perform(Action<Draw>) = 0;
  virtual Outcome perform(Action<Touch>) = 0;
  virtual Outcome perform(Action<Land>) = 0;
  virtual void decide(const Decide::Request&, Decide::Response&) = 0;
  virtual void pulse(const SetBool::Request&, SetBool::Response&) = 0;
  virtual void cancel_trajectories() = 0;
  virtual void disarm() = 0;
  virtual void close() = 0;
};

class Server {
 public:
  Server(const std::vector<std::string>& args, const std::string& name);
  ~Server();
  rclcpp::Node::SharedPtr node() const;
  void start(Application& app, const Names& names);
  void spin();
  void stop_accepting();
  bool idle() const;
  std::shared_ptr<std::atomic<bool>> closing() const;
  void stop();
  void join();
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

void run_session(const std::vector<std::string>& args, Application& app, int offline_manager_fd = -1);
}  // namespace tatbot_session::ros
