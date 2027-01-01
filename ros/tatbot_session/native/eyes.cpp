#include "eyes.hpp"
#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <mutex>
#include <regex>
#include <boost/json.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>
#include <tatbot_interfaces/srv/locate_palette.hpp>
#include "names.hpp"
#include "tatbot_motion/clik_native.hpp"
#include "tatbot_motion/json_matrix.hpp"

namespace tatbot::native {
namespace json = boost::json;
namespace {
using String = std_msgs::msg::String;
using LocatePalette = tatbot_interfaces::srv::LocatePalette;
constexpr double kReach = 1.0;                        // no sticker the arm could draw beside is farther from its base
constexpr double kBodyKept = 180.0;                   // s. A person who lies there is not seen in every picture

json::value read_json(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw Refused("cannot read " + path);
  return json::parse(in);
}

Corners moved(const Pose& to, const Corners& points) {
  return (points * to.topLeftCorner<3, 3>().transpose()).rowwise() + to.topRightCorner<3, 1>().transpose();
}

// Whose camera is which: visiond's own list, [[cameras.realsense]] tables of name = "text" lines.
std::map<std::string, wrist::Role> wrist_serials(const Rig& rig) {
  std::ifstream in(rig.repo + "/rust/visiond/config/vision.toml");
  std::map<std::string, wrist::Role> out;
  std::map<std::string, std::string> camera;
  const auto finish = [&] {
    if (camera["arm"] == rig.arm && camera["role"] == "wrist_1") out[camera["serial"]] = wrist::Role::wrist_1;
    if (camera["arm"] == rig.arm && camera["role"] == "wrist_2") out[camera["serial"]] = wrist::Role::wrist_2;
    camera.clear();
  };
  static const std::regex says(R"re(^\s*(\w+)\s*=\s*"([^"\\]*)"\s*(#.*)?$)re"), needed(R"re(^\s*["']?(serial|arm|role)\b)re");
  bool own = false;                                   // in the camera's table, not in one of its streams'
  for (std::string line; std::getline(in, line);) {
    std::smatch found;
    if (!line.empty() && line.front() == '[') {
      if (line.rfind("[[", 0) == 0) finish();
      own = line.rfind("[[cameras.realsense]]", 0) == 0;
    } else if (own && std::regex_search(line, found, says)) {
      camera[found[1]] = found[2];
    } else if (own && std::regex_search(line, needed)) {
      throw Refused("rust/visiond/config/vision.toml: a camera's serial, arm and role are read from lines of name = \"text\", not from: " + line);
    }
  }
  finish();
  return out;
}
}  // namespace

StickerList StickerList::load(const std::string& repo) {
  const auto said = read_json(repo + "/config/fiducials.json").at("constellation");
  if (said.at("family") != "apriltag_36h11") throw Refused("config/fiducials.json: stickers of another family than 36h11");
  StickerList out;
  for (const auto& range : said.at("id_ranges").as_array())
    out.ranges.emplace_back(range.at(0).to_number<int>(), range.at(1).to_number<int>());
  out.not_these = json::value_to<std::vector<int>>(said.at("excluded_ids"));
  out.edges_m = json::value_to<std::vector<double>>(said.at("edge_sizes_m"));
  out.edge_m = said.at("default_edge_m").to_number<double>();
  return out;
}

bool StickerList::has(int id) const {
  return std::any_of(ranges.begin(), ranges.end(), [&](const auto& range) { return id >= range.first && id <= range.second; }) &&
         std::find(not_these.begin(), not_these.end(), id) == not_these.end();
}

Pose base_from_camera(const Rig& rig, wrist::Role camera, const Pose& tip) {
  const std::string role = camera == wrist::Role::wrist_1 ? "wrist_1" : "wrist_2";
  const char* home = std::getenv("HOME");
  const std::string path = std::string(home ? home : "") + "/tatbot-ros/calib/wrist-gauge-" + rig.arm + "-" + role + ".json";
  const std::string measure = ": measure it with `tatbot ros calib wristcam`";
  std::ifstream in(path);
  if (!in) throw Refused("the wrist camera " + role + " is not calibrated" + measure);
  Pose mount_from_camera;
  try {
    const auto file = json::parse(in);
    const auto& said = file.as_object();
    const auto* tool = said.if_contains("measured_with");
    const auto* alone = said.if_contains("independent_hand_eye");
    const bool its_own = tool && *tool == json::value(rig.fitted.tool_id);
    if (!its_own && (rig.wrist_gauge || !alone || *alone != json::value(true)))
      throw Refused("the wrist camera " + role + " was calibrated with " + (tool ? json::serialize(*tool) : "no known tool") + ", and " +
                    rig.fitted.tool_id + " is fitted" + measure);
    mount_from_camera = tatbot_motion::json_matrix<4, 4>(said.at("mount_from_camera"));
  } catch (const Refused&) {
    throw;
  } catch (const std::exception& error) {
    throw Refused("the calibration of the wrist camera " + role + " cannot be read (" + error.what() + ")" + measure);
  }
  const Joints any = rig.model.rest;                  // the tip is fixed to the mount
  const Pose mount_from_tip = rig.kin->frame(any, rig.arm + "/tool_mount").inverse() * rig.kin->fk(any);
  return tip * mount_from_tip.inverse() * mount_from_camera;
}

struct Eyes::Impl {
  std::shared_ptr<const Rig> rig;
  rclcpp::Clock::SharedPtr clock;
  StickerList stickers;
  double curved_weight = 0.1;
  std::optional<Pose> base_from_world;

  mutable std::mutex mutex;
  mutable std::condition_variable came;
  std::deque<TagsAbove> above;
  std::int64_t stamp = 0;                             // of the newest message
  std::string body;
  double body_at = 0.0;

  rclcpp::CallbackGroup::SharedPtr hears, asks;
  rclcpp::Subscription<String>::SharedPtr heard;
  rclcpp::Client<LocatePalette>::SharedPtr locate;
  std::unique_ptr<wrist::Feed> wrist;                 // last: it ends first, and its thread reads the clock

  static double steady() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
  double now() const { return rig->simulated() ? clock->now().nanoseconds() * 1e-9 : steady(); }   // = Arm::now
  double session(std::int64_t ros_ns) const { return now() - double(clock->now().nanoseconds() - ros_ns) * 1e-9; }

  // The stickers of one kind of reading, in the base frame.
  std::map<int, Corners> read(const json::value& rows, const Pose& base_from_frame) const {
    std::map<int, Corners> out;
    for (const auto& [key, corners] : rows.as_object()) {
      const int id = std::stoi(std::string(key));
      if (!stickers.has(id)) continue;
      const Corners at = moved(base_from_frame, tatbot_motion::json_matrix<4, 3>(corners));
      if (at.colwise().mean().norm() <= kReach) out.emplace(id, at);
    }
    return out;
  }

  void hear(const std::string& text) {
    const auto message = json::parse(text);
    const auto& said = message.as_object();
    if (said.at("schema") != "tatbot.overhead-corners/1") throw std::invalid_argument("another schema");
    const auto at = said.at("stamp_ns").to_number<std::int64_t>();
    const double taken = session(at);
    TagsAbove tags;                                   // empty: it looked, and saw none
    tags.taken_at = taken;
    if (said.at("source") == "measured") {
      Pose base_from_frame = Pose::Identity();
      if (const auto frame = std::string(said.at("frame").as_string()); frame == names::world && base_from_world) base_from_frame = *base_from_world;
      else if (frame != names::base_frame(rig->arm)) throw std::invalid_argument("corners in the frame " + frame);
      tags.corners = read(said.at("corners"), base_from_frame);
      for (const auto& [id, corners] : tags.corners) tags.weight[id] = 1.0;
      if (const auto* bent = said.if_contains("curved"); bent && curved_weight > 0.0)
        for (const auto& [id, corners] : read(*bent, base_from_frame)) {
          const auto flat = tags.corners.find(id);
          if (flat != tags.corners.end()) flat->second = (flat->second + curved_weight * corners) / (1.0 + curved_weight);
          else tags.corners[id] = corners, tags.weight[id] = curved_weight;
        }
      tags.sigma_m = said.at("sigma_m").to_number<double>();
      if (!(tags.sigma_m > 0.0)) throw std::invalid_argument("no sigma_m");
    }
    std::lock_guard lock(mutex);
    if (at <= stamp || at > clock->now().nanoseconds()) return;   // told twice, late, or from a clock that runs ahead
    stamp = at;
    if (const auto* person = said.if_contains("body"); person && person->is_object()) body = json::serialize(*person), body_at = taken;
    if (above.size() == 300) above.pop_front();       // a minute
    above.push_back(std::move(tags));
    came.notify_all();
  }
};

Eyes::Eyes(const rclcpp::Node::SharedPtr& node, std::shared_ptr<const Rig> rig) : impl_(std::make_shared<Impl>()) {
  auto& s = *impl_;
  s.rig = std::move(rig);
  s.clock = node->get_clock();
  s.stickers = StickerList::load(s.rig->repo);
  s.curved_weight = s.rig->stack["page"]["track"]["curved_weight"].as<double>(0.1);
  if (s.rig->world_from_base) s.base_from_world = s.rig->world_from_base->inverse();
  s.hears = node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  s.asks = node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  rclcpp::SubscriptionOptions options;
  options.callback_group = s.hears;
  s.heard = node->create_subscription<String>(names::stickers_above, rclcpp::QoS(10), [weak = std::weak_ptr(impl_), log = node->get_logger()](String::ConstSharedPtr message) {
    const auto s = weak.lock();                       // a message may still be on its way when the session closes
    if (!s) return;
    try {
      s->hear(message->data);
    } catch (const std::exception& error) {
      RCLCPP_WARN_THROTTLE(log, *s->clock, 10000, "stickers from above are left out: %s", error.what());
    }
  }, options);
  s.locate = node->create_client<LocatePalette>(names::locate_palette, rclcpp::ServicesQoS(), s.asks);
  s.wrist = std::make_unique<wrist::Feed>(s.rig->stack["wrist_source"]["socket"].as<std::string>("/tmp/tatbot-d405-frames.sock"),
                                          wrist_serials(*s.rig), [&s](std::int64_t ros_ns) { return s.session(ros_ns); });
}
Eyes::~Eyes() = default;

std::vector<TagsAbove> Eyes::above(double since) const {
  std::lock_guard lock(impl_->mutex);
  std::vector<TagsAbove> out;
  for (const auto& tags : impl_->above)
    if (tags.taken_at > since) out.push_back(tags);
  return out;
}

std::optional<TagsAbove> Eyes::wait_above(double since, double timeout_s, const Stopping& stopping) const {
  const double until = Impl::steady() + timeout_s;
  std::unique_lock lock(impl_->mutex);
  const auto newest = [&] {
    const auto it = std::find_if(impl_->above.rbegin(), impl_->above.rend(), [](const auto& tags) { return !tags.corners.empty(); });
    return it == impl_->above.rend() || it->taken_at <= since ? nullptr : &*it;
  };
  const TagsAbove* found;
  while (!(found = newest())) {
    if (Impl::steady() >= until) return std::nullopt;
    impl_->came.wait_for(lock, std::chrono::milliseconds(50));
    lock.unlock();
    if (stopping && stopping()) return std::nullopt;
    lock.lock();
  }
  return *found;
}

wrist::FramePtr Eyes::frame(wrist::Role camera, double after, double timeout_s, const Stopping& stopping) const {
  return impl_->wrist->wait(camera, after, timeout_s, stopping);
}
std::string Eyes::why(wrist::Role camera) const { return impl_->wrist->why(camera); }
wrist::FramePtr Eyes::need(wrist::Role camera, double after, const Stopping& stopping) const {
  auto found = frame(camera, after, wrist::patience_s, stopping);
  if (stopping && stopping()) throw Cancelled{};
  if (found) return found;
  if (frame(camera, impl_->now() - 60.0, 0.0, {})) throw SetUpAgain{why(camera)};
  throw Refused(why(camera));
}

std::optional<Station> Eyes::station(int shots, double timeout_s, const Stopping& stopping) const {
  const auto& s = *impl_;
  if (!s.locate->service_is_ready()) return std::nullopt;
  auto request = std::make_shared<LocatePalette::Request>();
  request->shots = shots, request->timeout_s = timeout_s;
  const double asked = s.now();                       // its pictures are younger than the question
  auto answer = s.locate->async_send_request(request);
  const double until = Impl::steady() + timeout_s + 6.0;   // the last picture may itself take four seconds
  while (answer.wait_for(std::chrono::milliseconds(50)) != std::future_status::ready)
    if (Impl::steady() >= until || (stopping && stopping())) {
      s.locate->remove_pending_request(answer);
      return std::nullopt;
    }
  const auto told = answer.get();
  json::error_code torn;
  const auto record = json::parse(told->record_json, torn);
  if (torn || !record.is_object()) return std::nullopt;
  if (!told->ok) {
    if (const auto* failure = record.as_object().if_contains("failure"); failure && *failure == "wrong_palette") throw Refused(told->message);
    return std::nullopt;
  }
  try {
    auto out = Station::parse(told->record_json, s.rig->arm);
    out.seen_at = asked;
    return out;
  } catch (const std::exception& error) {
    throw Refused(std::string("the palette's place as it was told: ") + error.what());
  }
}

std::string Eyes::body() const {
  std::lock_guard lock(impl_->mutex);
  return impl_->now() - impl_->body_at < kBodyKept ? impl_->body : std::string{};
}
}  // namespace tatbot::native
