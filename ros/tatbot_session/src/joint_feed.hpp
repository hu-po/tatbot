#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

namespace tatbot_session {

class JointFeed {
 public:
  using Ptr = std::shared_ptr<JointFeed>;
  using Message = sensor_msgs::msg::JointState;
  using Vector = Eigen::VectorXd;
  using Sample = std::pair<Vector, double>;  // positions, session-clock receipt
  static constexpr double kFresh = 0.3;               // s: an older one is no answer. They come at 400 Hz

  JointFeed(const rclcpp::Node::SharedPtr& node, std::string arm, std::vector<std::string> names, bool simulated)
      : arm_(std::move(arm)), names_(std::move(names)), simulated_(simulated), clock_(node->get_clock()),
        context_(node->get_node_base_interface()->get_context()) {
    if (names_.empty()) throw std::invalid_argument("a joint feed needs the arm joint names");
  }

  static Ptr open(const rclcpp::Node::SharedPtr& node, const std::string& topic, const std::string& arm,
                  const std::vector<std::string>& names, bool simulated) {
    auto feed = std::make_shared<JointFeed>(node, arm, names, simulated);
    rclcpp::SubscriptionOptions options;
    feed->group_ = node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    options.callback_group = feed->group_;
    feed->subscription_ = node->create_subscription<Message>(
        topic, rclcpp::QoS(20), [weak = std::weak_ptr<JointFeed>(feed)](Message::ConstSharedPtr message) {
          if (auto owner = weak.lock()) owner->receive(*message);
        }, options);
    return feed;
  }

  void close() {
    std::lock_guard lock(mutex_);
    closed_ = true;
    changed_.notify_all();
  }

  std::optional<Sample> latest() const {
    std::lock_guard lock(mutex_);
    if (history_.empty()) return {};
    return history_.back();
  }

  std::optional<Vector> positions() const {
    std::lock_guard lock(mutex_);
    if (history_.empty()) return {};
    return history_.back().first;
  }

  std::optional<Vector> efforts() const {             // of the newest report. none: the driver does not say
    std::lock_guard lock(mutex_);
    return efforts_;
  }

  // Where the arm stands now. Interlock: an old report is no answer, because the arm may have moved since. Throws after `timeout`.
  Vector measured(double timeout) {
    const double deadline = now() + timeout;
    std::unique_lock lock(mutex_);
    for (;;) {
      if (malformed_) throw std::runtime_error(arm_ + ": incomplete joint state");
      if (!history_.empty() && now() - history_.back().second <= kFresh) return history_.back().first;
      if (closed_ || !context_->is_valid()) throw std::runtime_error("session closed while waiting on joints");
      const double remaining = deadline - now();
      if (remaining <= 0.) throw std::runtime_error("nobody hears where " + arm_ + " stands: /joint_states is silent");
      changed_.wait_for(lock, std::chrono::duration<double>(std::min(.05, remaining)));
    }
  }

  std::optional<Vector> interpolate(double t) const {
    std::lock_guard lock(mutex_);
    if (history_.empty() || t < history_.front().second) return {};
    if (t >= history_.back().second) return history_.back().first;
    for (size_t i = history_.size() - 1; i > 0; --i) {
      const auto& [a, begin] = history_[i - 1];
      const auto& [b, end] = history_[i];
      if (begin <= t && t <= end) {
        if (end <= begin) return b;
        return a + ((t - begin) / (end - begin)) * (b - a);
      }
    }
    return {};
  }

 private:
  double now() const {
    return simulated_ ? clock_->now().nanoseconds() * 1e-9
                      : std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  Vector select(const std::vector<double>& values) const {
    Vector result(indices_.size());
    for (size_t i = 0; i < indices_.size(); ++i) result[i] = values[indices_[i]];
    return result;
  }
  void receive(const Message& msg) {
    // Only the mutually exclusive subscription touches this name cache.
    if (msg.name != order_) {
      std::vector<size_t> indices;
      for (const auto& name : names_) {
        auto found = std::find(msg.name.rbegin(), msg.name.rend(), name);
        if (found == msg.name.rend()) return;
        indices.push_back(static_cast<size_t>(found.base() - msg.name.begin() - 1));
      }
      order_ = msg.name;
      indices_ = std::move(indices);
    }
    if (indices_.empty()) return;
    const auto received = now();
    std::lock_guard lock(mutex_);
    if (closed_) return;
    malformed_ = *std::max_element(indices_.begin(), indices_.end()) >= msg.position.size();
    if (!malformed_) {
      history_.emplace_back(select(msg.position), received);
      if (history_.size() > 400) history_.pop_front();
      if (msg.effort.size() == msg.name.size()) efforts_ = select(msg.effort);
    }
    changed_.notify_all();
  }

  const std::string arm_;
  const std::vector<std::string> names_;
  const bool simulated_;
  rclcpp::Clock::SharedPtr clock_;
  rclcpp::Context::SharedPtr context_;
  rclcpp::CallbackGroup::SharedPtr group_;
  rclcpp::Subscription<Message>::SharedPtr subscription_;
  std::vector<std::string> order_;
  std::vector<size_t> indices_;
  mutable std::mutex mutex_;
  std::condition_variable changed_;
  bool closed_ = false, malformed_ = false;
  std::deque<Sample> history_;
  std::optional<Vector> efforts_;
};
}  // namespace tatbot_session
