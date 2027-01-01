#include "probe_feed.hpp"

#include <boost/json.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <mutex>

#include "tatbot_session/probe_pictures.hpp"

namespace tatbot_session {
namespace {
namespace json = boost::json;
using Message = std_msgs::msg::String;
constexpr std::size_t kEchoes = 4096;                 // some minutes of them

const json::value& get(const json::value& parent, const char* key) {
  static const json::value empty;
  const auto* value = parent.is_object() ? parent.as_object().if_contains(key) : nullptr;
  return value ? *value : empty;
}
std::string text(const json::value& parent, const char* key) {
  const auto& value = get(parent, key);
  return value.is_string() ? std::string(value.as_string()) : std::string();
}
std::optional<double> number(const json::value& parent, const char* key) {
  const auto& value = get(parent, key);
  return value.is_number() ? std::optional(value.to_number<double>()) : std::nullopt;
}
std::optional<bool> yes(const json::value& parent, const char* key) {
  const auto& value = get(parent, key);
  return value.is_bool() ? std::optional(value.as_bool()) : std::nullopt;
}

class RosProbe final : public ProbeFeed {
 public:
  RosProbe(const rclcpp::Node::SharedPtr& node, std::string arm, std::string tool, bool simulated, bool real)
      : arm_(std::move(arm)), simulated_(simulated), clock_(node->get_clock()) {
    state_.real = real, state_.holds = std::move(tool);
  }

  void listen(const rclcpp::Node::SharedPtr& node, const std::weak_ptr<RosProbe>& self, const std::string& status,
              const std::string& bones, const std::string& profiles) {
    group_ = node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    rclcpp::SubscriptionOptions own;
    own.callback_group = group_;
    const auto hear = [&](const std::string& topic, int depth, void (RosProbe::*take)(const json::value&)) {
      heard_.push_back(node->create_subscription<Message>(topic, depth, [self, take](Message::ConstSharedPtr msg) {
        const auto probe = self.lock();               // a message may still be on its way when the session closes
        if (!probe) return;
        try {
          const auto row = json::parse(msg->data);
          const auto frame = text(row, "frame_id");
          if (frame.substr(0, frame.find('/')) != probe->arm_) return;
          std::lock_guard lock(probe->mutex_);
          (*probe.*take)(row);
        } catch (const boost::system::system_error&) {  // torn, or a number that is none: not heard
        }
      }, own));
    };
    hear(status, 5, &RosProbe::status);
    hear(bones, 5, &RosProbe::picture);
    hear(profiles, 20, &RosProbe::echoes);
  }

  std::string blind(double down) const override {
    std::lock_guard lock(mutex_);
    auto pictures = state_;
    pictures.now = now(), pictures.down = down;
    return pictures.blind();
  }
  double pictured_at() const override {
    std::lock_guard lock(mutex_);
    return state_.pictured_at;
  }
  std::optional<Contact> contact() const override {
    std::lock_guard lock(mutex_);
    return contact_;
  }
  bool simulated() const override {
    std::lock_guard lock(mutex_);
    return state_.source == "sim" || state_.source == "fake";
  }
  std::vector<Echoes> take_echoes() override {
    std::lock_guard lock(mutex_);
    std::vector<Echoes> out(echoes_.begin(), echoes_.end());
    echoes_.clear();
    return out;
  }

 private:
  double now() const {
    return simulated_ ? clock_->now().nanoseconds() * 1e-9
                      : std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }

  // On the session's clock. In the simulator pictures are dated by its clock too. none: undated.
  std::optional<double> taken(const json::value& row) const {
    const auto& stamp = get(row, "stamp_ns");
    if (!stamp.is_number()) return std::nullopt;
    const auto dated = simulated_ ? clock_->now().nanoseconds()
        : std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    return now() - std::max(0.0, double(dated - stamp.to_number<std::int64_t>()) * 1e-9);
  }

  void echoes(const json::value& row) {
    const auto at = taken(row);
    const auto& lines = get(row, "lines");
    if (!at || !lines.is_array()) return;
    Echoes picture{*at, number(row, "band_mm").value_or(5.0), {}};
    for (const auto& bits : lines.as_array()) picture.lines.push_back(bits.to_number<std::uint64_t>());
    if (echoes_.size() >= kEchoes) echoes_.pop_front();
    echoes_.push_back(std::move(picture));
  }

  // One row for each picture. One that is not traced may be a mirrored screen's, which can be frozen.
  void picture(const json::value& row) {
    const auto at = taken(row);
    if (!at || !yes(row, "traced").value_or(false)) return;
    if (const double gap = *at - state_.pictured_at; std::isfinite(gap) && gap > state_.picture_timeout) state_.back_at = now();
    state_.pictured_at = std::max(state_.pictured_at, *at);
  }

  void status(const json::value& row) {
    const auto &fitted = get(row, "fitted"), &link = get(row, "link"), &contact = get(row, "contact");
    state_.status_at = now();
    state_.source = text(row, "source");
    state_.head = text(fitted, "head"), state_.tool = text(fitted, "tool_id");
    state_.mismatch = yes(row, "head_mismatch");
    state_.link = text(link, "state");
    state_.heard = number(link, "heard_s_ago");
    contact_.reset();
    const auto age = number(link, "frame_s_ago"), coupled = number(contact, "coupled_lines"), lines = number(contact, "lines");
    const auto& air = get(contact, "reference");
    if (state_.source == "probe" && state_.tool == state_.holds && state_.mismatch == false && age && coupled && lines && air.is_object())
      contact_ = {state_.status_at - *age - number(row, "latency_s").value_or(0.0), int(*coupled), int(*lines),
                  yes(contact, "asked").value_or(false), number(air, "ringdown_mm").value_or(std::numeric_limits<double>::infinity()),
                  number(air, "searched_mm").value_or(0.0)};
  }

  const std::string arm_;
  const bool simulated_;
  const rclcpp::Clock::SharedPtr clock_;
  mutable std::mutex mutex_;
  ProbePictures state_;
  std::optional<Contact> contact_;
  std::deque<Echoes> echoes_;
  rclcpp::CallbackGroup::SharedPtr group_;
  std::vector<rclcpp::Subscription<Message>::SharedPtr> heard_;
};
}  // namespace

std::shared_ptr<ProbeFeed> open_probe_feed(const std::shared_ptr<rclcpp::Node>& node, const std::string& arm, const std::string& tool,
                                           bool simulated, bool real, const std::string& status_topic, const std::string& bones_topic,
                                           const std::string& profiles_topic) {
  auto probe = std::make_shared<RosProbe>(node, arm, tool, simulated, real);
  probe->listen(node, probe, status_topic, bones_topic, profiles_topic);
  return probe;
}

}  // namespace tatbot_session
