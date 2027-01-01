// Single owner for the ROS graph, action tasks, cancellation and shutdown.
#include "session_server.hpp"

#include <chrono>
#include <csignal>
#include <future>
#include <mutex>
#include <poll.h>
#include <thread>
#include <type_traits>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

namespace tatbot_session::ros {
using rclcpp_action::GoalResponse;
using rclcpp_action::CancelResponse;
using namespace std::chrono_literals;
template <typename A>
using Handle = rclcpp_action::ServerGoalHandle<A>;

struct Server::Impl {
  explicit Impl(const std::vector<std::string>& args, const std::string& name)
      : context_(std::make_shared<rclcpp::Context>()) {
    std::vector<const char*> argv;
    for (const auto& arg : args) argv.push_back(arg.c_str());
    context_->init(static_cast<int>(argv.size()), argv.data());
    rclcpp::NodeOptions options;
    options.context(context_);
    node_ = std::make_shared<rclcpp::Node>(name, options);
    rclcpp::ExecutorOptions opts;
    opts.context = context_;
    executor_ = std::make_shared<rclcpp::executors::MultiThreadedExecutor>(opts, 8);
    node_->declare_parameter<std::string>("stack", "");
    executor_->add_node(node_);
  }

  void start(Application& app, const Names& names) {
    app_ = &app;
    draw_ = server<Draw>(names.draw);
    touch_ = server<Touch>(names.touch);
    land_ = server<Land>(names.land);
    decisions_ = node_->create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    pulses_ = node_->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    decide_ = service<Decide>(names.decide, &Application::decide, decisions_);
    pulse_ = service<SetBool>(names.pulse, &Application::pulse, pulses_);
  }

  template <typename Service>
  typename rclcpp::Service<Service>::SharedPtr service(
      const std::string& name, void (Application::*method)(const typename Service::Request&, typename Service::Response&),
      rclcpp::CallbackGroup::SharedPtr group) {
    return node_->create_service<Service>(name,
      [this, method, name](std::shared_ptr<typename Service::Request> req,
                           std::shared_ptr<typename Service::Response> result) {
        if (closing_->load()) return;
        try {
          (app_->*method)(*req, *result);
        } catch (const std::exception& error) {
          RCLCPP_ERROR(node_->get_logger(), "%s: %s", name.c_str(), error.what());
          *result = typename Service::Response{};
        }
      }, rclcpp::ServicesQoS(), group);
  }

  template <typename A>
  typename rclcpp_action::Server<A>::SharedPtr server(const std::string& name) {
    constexpr bool land = std::is_same_v<A, Land>;
    return rclcpp_action::create_server<A>(
        node_, name,
        [this, name](const rclcpp_action::GoalUUID&, std::shared_ptr<const typename A::Goal> req) {
          auto& slot = land ? landing_ : motion_;
          const char* rejection_reason = nullptr;
          try {
            bool consulted = false;
            const bool accepted = slot.reserve([&] {
              consulted = true;
              if (closing_->load()) {
                rejection_reason = "session closing";
                return false;
              }
              if constexpr (!land) {
                if (!app_->admit(*req)) {
                  rejection_reason = "admission refused";
                  return false;
                }
              }
              if (closing_->load()) {
                rejection_reason = "session closing";
                return false;
              }
              return true;
            });
            if (accepted) {
              RCLCPP_INFO(node_->get_logger(), "%s: goal accepted", name.c_str());
              return GoalResponse::ACCEPT_AND_EXECUTE;
            }
            if (!consulted) rejection_reason = "action slot busy";
            RCLCPP_WARN(node_->get_logger(), "%s: goal rejected (%s)", name.c_str(),
                        rejection_reason ? rejection_reason : "rejected");
            return GoalResponse::REJECT;
          } catch (const std::exception& error) {
            RCLCPP_ERROR(node_->get_logger(), "%s admission: %s", name.c_str(), error.what());
          } catch (...) {
            RCLCPP_ERROR(node_->get_logger(), "%s admission failed", name.c_str());
          }
          return GoalResponse::REJECT;
        },
        [this, name](std::shared_ptr<Handle<A>>) {
          const auto response = land ? CancelResponse::REJECT : CancelResponse::ACCEPT;
          RCLCPP_INFO(node_->get_logger(), "%s: cancel %s", name.c_str(),
                      response == CancelResponse::ACCEPT ? "accepted" : "rejected");
          return response;
        },
        [this, name](std::shared_ptr<Handle<A>> goal) {
          auto& slot = land ? landing_ : motion_;
          slot.launch<typename A::Result>(tasks_, goal,
            [this, goal](typename A::Result& result) { return perform<A>(goal, result); },
            [this, name](const char* error) {
              RCLCPP_ERROR(node_->get_logger(), "%s: %s", name.c_str(), error);
            });
        });
  }

  template <typename A>
  Outcome perform(const std::shared_ptr<Handle<A>>& goal, typename A::Result& result) {
    if (closing_->load()) return Outcome::abort;
    std::weak_ptr<Handle<A>> weak = goal;
    auto stop = [weak, closing = closing_] {
      auto handle = weak.lock();
      return closing->load() || !handle || handle->is_canceling();
    };
    auto feedback = [weak](const typename A::Feedback& value) {
      auto handle = weak.lock();
      if (handle && handle->is_executing())
        handle->publish_feedback(std::make_shared<typename A::Feedback>(value));
    };
    return app_->perform(Action<A>{*goal->get_goal(), stop, feedback, result});
  }

  Application* app_ = nullptr;
  std::shared_ptr<std::atomic<bool>> closing_ = std::make_shared<std::atomic<bool>>(false);
  std::shared_ptr<rclcpp::Context> context_;
  rclcpp::Node::SharedPtr node_;
  std::shared_ptr<rclcpp::Executor> executor_;
  rclcpp::CallbackGroup::SharedPtr decisions_, pulses_;
  rclcpp_action::Server<Draw>::SharedPtr draw_;
  rclcpp_action::Server<Touch>::SharedPtr touch_;
  rclcpp_action::Server<Land>::SharedPtr land_;
  rclcpp::Service<Decide>::SharedPtr decide_;
  rclcpp::Service<SetBool>::SharedPtr pulse_;
  std::vector<std::future<void>> tasks_;
  ActionSlot motion_, landing_;
};

Server::Server(const std::vector<std::string>& args, const std::string& name)
    : impl_(std::make_unique<Impl>(args, name)) {}
Server::~Server() = default;
rclcpp::Node::SharedPtr Server::node() const { return impl_->node_; }
void Server::start(Application& app, const Names& names) { impl_->start(app, names); }
void Server::spin() { if (!impl_->closing_->load()) impl_->executor_->spin(); }
void Server::stop_accepting() { impl_->closing_->store(true); }
bool Server::idle() const { return !impl_->motion_.active() && !impl_->landing_.active(); }
std::shared_ptr<std::atomic<bool>> Server::closing() const { return impl_->closing_; }
void Server::stop() {
  stop_accepting();
  impl_->context_->shutdown("session closed");
}
void Server::join() {
  for (auto& task : impl_->tasks_) task.wait();
  impl_->executor_->remove_node(impl_->node_);
  impl_->app_ = nullptr;
  for (auto& task : impl_->tasks_) task.get();
}

namespace {
volatile std::sig_atomic_t interrupted = 0;
void signal_stop(int) { interrupted = 1; }
struct Signals {
  using Handler = void (*)(int);
  Handler interrupt, terminate;
  Signals() {
    interrupted = 0;
    interrupt = std::signal(SIGINT, signal_stop);
    terminate = std::signal(SIGTERM, signal_stop);
  }
  ~Signals() {
    std::signal(SIGINT, interrupt);
    std::signal(SIGTERM, terminate);
  }
};
struct Shutdown {
  std::atomic<bool> requested{false};
  std::mutex mutex;
  std::string error;
  void fail(std::string why) {
    std::lock_guard lock(mutex);
    if (error.empty()) error = std::move(why);
    requested.store(true);
  }
};
}  // namespace

void run_session(const std::vector<std::string>& args, Application& app, int offline_manager_fd) {
  Signals signals;
  auto end = std::make_shared<Shutdown>();
  auto names = app.names();
  Server server(args, names.node);
  std::thread actions;
  auto attempt = [&](auto operation) {
    try { operation(); }
    catch (const std::exception& e) { end->fail(e.what()); }
    catch (...) { end->fail("unknown session failure"); }
  };
  attempt([&] {
    app.open(server.node(), [end, closing = server.closing()](std::string error) {
      closing->store(true);
      end->fail(std::move(error));
    });
    server.start(app, names);
    actions = std::thread([&] {
      attempt([&] { server.spin(); });
      end->requested.store(true);
    });
    while (!interrupted && !end->requested.load()) std::this_thread::sleep_for(10ms);
  });
  // Close trajectory clients while their executor can still receive
  // acknowledgements. A stopped simulation clock must also wake sleepers.
  std::signal(SIGINT, SIG_IGN);
  std::signal(SIGTERM, SIG_DFL);
  server.stop_accepting();
  attempt([&] { app.cancel_trajectories(); });
  // Keep idle subscribers alive until the offline manager stops publishing.
  // Never hold up cancellation, disarming, active goals or error recovery.
  const bool drain = offline_manager_fd >= 0 && interrupted && !end->requested.load() && server.idle();
  if (drain) {
    attempt([&] { app.disarm(); });
    if (!end->requested.load()) {
      pollfd manager{offline_manager_fd, POLLIN, 0};
      const int ready = ::poll(&manager, 1, 500);
      RCLCPP_INFO(server.node()->get_logger(), "Offline session drain: %s",
                  ready > 0 && (manager.revents & POLLIN) ? "manager exited" : "manager unavailable or timed out");
    }
  }
  attempt([&] { server.stop(); });
  if (actions.joinable()) actions.join();
  if (!drain) attempt([&] { app.disarm(); });
  attempt([&] { server.join(); });
  attempt([&] { app.close(); });
  std::lock_guard lock(end->mutex);
  if (!end->error.empty()) throw std::runtime_error(end->error);
}

}  // namespace tatbot_session::ros
