#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <control_msgs/action/follow_joint_trajectory.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

namespace tatbot_session::jtc {
using Action = control_msgs::action::FollowJointTrajectory;
using Client = rclcpp_action::Client<Action>;
using Handle = rclcpp_action::ClientGoalHandle<Action>;
using Response = Action::Impl::GetResultService::Response;
using Clock = std::chrono::steady_clock;

// One goal of the trajectory controller. A goal accepted after its cancellation is cancelled then.
class Flight {
 public:
  using Ptr = std::shared_ptr<Flight>;
  using Feedback = std::shared_ptr<const Action::Feedback>;

  Flight(const Client::SharedPtr& client, rclcpp::Clock::SharedPtr clock) : client_(client), clock_(std::move(clock)) {}

  double now() const {
    return clock_ ? clock_->now().nanoseconds() * 1e-9
                  : std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
  }

  void respond(const Handle::SharedPtr& handle) {
    const double received = now();
    bool cancel;
    {
      std::lock_guard lock(mutex_);
      if (!closed_) {
        answered_at_ = received;
        handle_ = handle;
      }
      cancel = handle && (closed_ || cancelling_);
    }
    // Never hold a flight mutex across an rclcpp operation: a result can
    // cross the cancellation, including after a replacement has preempted it.
    if (cancel) stop(handle);
    {
      std::lock_guard lock(mutex_);
      responded_ = true;
    }
    ready_.notify_all();
  }

  void complete(const Handle::WrappedResult& response) {
    {
      std::lock_guard lock(mutex_);
      if (closed_) return;
      result_.emplace();
      result_->status = static_cast<int8_t>(response.code);
      if (response.result) result_->result = *response.result;
      else failed("trajectory controller returned no result");
    }
    ready_.notify_all();
  }

  // Where on its own clock the controller is, by the controller: when the trajectory began, in ROS time.
  void report(const Feedback& message) {
    std::lock_guard lock(mutex_);
    if (closed_ || begun_ || !message->header.stamp.sec) return;
    begun_ = rclcpp::Time(message->header.stamp, RCL_ROS_TIME) - rclcpp::Duration(message->desired.time_from_start);
  }
  std::optional<rclcpp::Time> begun() const {
    std::lock_guard lock(mutex_);
    return begun_;
  }

  bool wait(double seconds, bool acceptance) {
    if (!std::isfinite(seconds)) throw std::invalid_argument("invalid trajectory wait");
    std::unique_lock lock(mutex_);
    return ready_.wait_for(lock, std::chrono::duration<double>(seconds), [&] {
      return acceptance ? answered_at_.has_value() || closed_ : finished();
    });
  }

  bool done() const {
    std::lock_guard lock(mutex_);
    return finished();
  }

  std::optional<double> answered_at() const {
    std::lock_guard lock(mutex_);
    return answered_at_;
  }

  std::optional<rclcpp_action::GoalUUID> id() const {
    std::lock_guard lock(mutex_);
    if (!handle_) return std::nullopt;
    return handle_->get_goal_id();
  }

  std::optional<Response> result() const {
    std::lock_guard lock(mutex_);
    return result_;
  }

  void cancel() {
    Handle::SharedPtr handle;
    {
      std::lock_guard lock(mutex_);
      if (cancelling_ || finished()) return;
      cancelling_ = true;
      handle = handle_;
    }
    if (handle) stop(handle);
  }

  void close() {
    Handle::SharedPtr handle;
    {
      std::lock_guard lock(mutex_);
      if (finished()) return;
      closed_ = true;
      if (!cancelling_) handle = handle_;
      if (handle_) failed("trajectory client closed before receiving the result");
    }
    if (handle) stop(handle);
    ready_.notify_all();
  }

  bool drained(Clock::time_point deadline) {
    std::unique_lock lock(mutex_);
    return ready_.wait_until(lock, deadline, [&] { return responded_; });
  }

 private:
  bool finished() const { return closed_ || result_ || (answered_at_ && !handle_); }

  void failed(const std::string& text) {
    result_.emplace();
    result_->status = action_msgs::msg::GoalStatus::STATUS_UNKNOWN;
    result_->result.error_code = Action::Result::INVALID_GOAL;
    result_->result.error_string = text;
  }

  void stop(const Handle::SharedPtr& handle) {
    if (auto client = client_.lock()) {
      try {
        client->async_cancel_goal(handle);
      } catch (const rclcpp_action::exceptions::UnknownGoalHandleError&) {
        // Already completed or preempted.
      } catch (const std::exception& error) {
        RCLCPP_WARN(rclcpp::get_logger("tatbot_session"), "trajectory cancellation failed: %s", error.what());
      }
    }
  }

  std::weak_ptr<Client> client_;
  rclcpp::Clock::SharedPtr clock_;
  mutable std::mutex mutex_;
  std::condition_variable ready_;
  Handle::SharedPtr handle_;
  std::optional<double> answered_at_;
  std::optional<Response> result_;
  std::optional<rclcpp::Time> begun_;
  bool responded_ = false;
  bool cancelling_ = false;
  bool closed_ = false;
};

class Transport {
 public:
  Transport(const rclcpp::Node::SharedPtr& node, const std::string& name)
      : clock_(node->get_clock()),
        group_(node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive)),
        client_(rclcpp_action::create_client<Action>(node, name, group_)) {}

  bool wait(double timeout) const {
    if (!std::isfinite(timeout)) throw std::invalid_argument("invalid trajectory server timeout");
    const auto start = Clock::now();
    double left = timeout;
    while (!closed_) {
      const auto interval = std::chrono::duration<double>(timeout < 0 ? 0.1 : std::min(0.1, left));
      if (client_->wait_for_action_server(interval)) return !closed_;
      left = timeout - std::chrono::duration<double>(Clock::now() - start).count();
      if (timeout >= 0 && left <= 0) break;
    }
    return false;
  }

  // Whatever the controller runs, from whomever. `done` once it has answered. false: it is not there yet.
  bool cancel_all(std::function<void(std::size_t goals)> done) {
    if (closed_ || !client_->action_server_is_ready()) return false;
    client_->async_cancel_all_goals([done = std::move(done)](const Client::CancelResponse::SharedPtr& reply) {
      done(reply->goals_canceling.size());
    });
    return true;
  }

  Flight::Ptr submit(const Action::Goal& request, bool simulated) {
    auto goal = std::make_shared<Flight>(client_, simulated ? clock_ : nullptr);
    Client::SendGoalOptions options;
    options.goal_response_callback = [goal](Handle::SharedPtr handle) { goal->respond(handle); };
    std::weak_ptr<Flight> weak = goal;
    options.feedback_callback = [weak](Handle::SharedPtr, Flight::Feedback fb) {
      if (auto owner = weak.lock()) owner->report(fb);
    };
    options.result_callback = [weak](const Handle::WrappedResult& response) {
      if (auto owner = weak.lock()) owner->complete(response);
    };
    std::lock_guard lock(mutex_);
    if (closed_) throw std::runtime_error("trajectory client closed");
    flights_.erase(std::remove_if(flights_.begin(), flights_.end(), [](const Flight::Ptr& flight) {
      return flight->done();
    }), flights_.end());
    flights_.push_back(goal);
    try {
      client_->async_send_goal(request, options);
    } catch (...) {
      flights_.pop_back();
      throw;
    }
    return goal;
  }

  void close() {
    std::vector<Flight::Ptr> flights;
    {
      std::lock_guard lock(mutex_);
      if (closed_.exchange(true)) return;
      flights = std::move(flights_);
    }
    for (const auto& goal : flights) goal->close();
    // The action client learns each UUID only on acceptance. Wait briefly for
    // late targeted cancellations while the server's executor still spins.
    const auto deadline = Clock::now() + std::chrono::milliseconds(500);
    for (const auto& goal : flights) {
      if (!goal->drained(deadline)) {
        RCLCPP_WARN(rclcpp::get_logger("tatbot_session"), "trajectory acceptance unresolved at shutdown");
      }
    }
  }

 private:
  rclcpp::Clock::SharedPtr clock_;
  rclcpp::CallbackGroup::SharedPtr group_;
  Client::SharedPtr client_;
  std::atomic<bool> closed_{false};
  std::mutex mutex_;
  std::vector<Flight::Ptr> flights_;
};
}  // namespace tatbot_session::jtc
