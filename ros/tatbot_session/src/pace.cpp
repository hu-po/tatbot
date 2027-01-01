#include "tatbot_session/pace.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>

#include <boost/json.hpp>
#include <yaml-cpp/yaml.h>

namespace tatbot_session::pace {
namespace {
namespace json = boost::json;

template <class T>
T number(YAML::Node map, const char* key, T without) {
  const YAML::Node at = map[key];
  return at && !at.IsNull() ? at.as<T>() : without;
}

// A value that is past its bound already stays, one that is not there takes the bound.
template <class T>
T floor(YAML::Node map, const char* key, T bound) {
  const T value = std::max(number(map, key, bound), bound);
  map[key] = value;
  return value;
}

template <class T>
void cap(YAML::Node map, const char* key, T bound) { map[key] = std::min(number(map, key, bound), bound); }

// With every pen a marker: shorter hops.
void marker_hops(YAML::Node approach, YAML::Node corners, YAML::Node joint) {
  floor(joint, "pen_down_rad_s", .55);
  floor(corners, "velocity_change_m_s2", .080);
  floor(corners, "touchdown_m_s2", .100);
  cap(corners, "s_curve_s", .08);
  cap(approach, "standoff_m", .008);
  cap(approach, "final_m", .002);
  floor(approach, "final_m_s", .030);
  cap(approach, "lift_first_m", .001);
  floor(approach, "descend_m_s", .090);
  floor(approach, "lift_m_s", .090);
  floor(approach, "omega_max_rad_s", 1.);
  floor(approach, "angular_accel_rad_s2", 1.);
}

// Fewer readings of the page, and wider bounds before it is set up again. Interlock: how far the skin may stand off its fit, and
// how long nobody sees it, is widened only with every pen a marker. The needles' whole reach is not much more than skin_stop_m.
void sensing(YAML::Node page, double replan, bool markers) {
  YAML::Node track = page["track"], surface = page["surface"], rigid = surface["rigid"], height = page["height"];
  floor(track, "stop_m", .025);
  floor(track, "replan_m", replan);
  floor(track, "turn_stop_deg", 18.);
  floor(height, "gauge_spread_m", markers ? .0018 : .0010);
  cap(surface, "warmup_holds", 4);
  if (!markers) return;
  track["hover_stop"] = false;
  floor(track, "rise_stop_m", .020);
  floor(track, "unread_stop_s", 3.7);   // from the first wrist picture that shows nothing to the newest
  floor(height, "hold_high_accept_m", .030);
  floor(surface, "min_stiffness", 10.);
  floor(rigid, "skin_stop_m", .006);
  floor(rigid, "skin_stop_under_m", .006);
  floor(rigid, "skin_stop_deg", 35.);
  floor(rigid, "skin_stop_frames", 2);
  if (number(rigid, "skin_follow_m", 0.) == 0.) rigid["skin_follow_m"] = .001;
}
}  // namespace

Mode parse(std::string_view name) {
  if (name.empty() || name == "strict") return Mode::Strict;
  if (name == "balanced") return Mode::Balanced;
  if (name == "fast") return Mode::Fast;
  throw std::invalid_argument("draw_pace must be one of fast, balanced, strict; got '" + std::string(name) + "'");
}

Overrides executor_overrides(Mode mode) {
  if (mode == Mode::Strict) return {};
  return {{"HOLD_HEIGHT_M", .004}, {"MOVED_SPREAD_M", .0025}, {"HOLD_SHARE_M", .035}, {"MOVED_SKIN_M", .012}};
}

Profile apply(std::string stack_yaml, std::string motion_yaml, std::string program_json, Mode mode) {
  if (mode == Mode::Strict) return {std::move(stack_yaml), std::move(motion_yaml), std::move(program_json), {}};
  const bool fast = mode == Mode::Fast;
  YAML::Node stack = YAML::Load(stack_yaml), motion = YAML::Load(motion_yaml);
  json::parse_options precise;
  precise.numbers = json::number_precision::precise;
  json::value program = json::parse(program_json, {}, precise);

  std::set<std::string> marked;                       // the resources that are markers
  std::size_t resources = 0;
  if (const auto* list = program.as_object().if_contains("resources"))
    for (const auto& pen : list->as_array()) {
      ++resources;
      // Needles have a stroke. A rehearsal only holds them over the skin, but their machine runs.
      const auto* needles = pen.at("tool").as_object().if_contains("stroke_mm");
      if (pen.at("pen_mode") != "ride" && !(needles && needles->is_number())) marked.emplace(pen.at("id").as_string());
    }
  const bool markers = resources && marked.size() == resources;

  YAML::Node corners = motion["corners"], approach = motion["approach"], draw = motion["draw"];
  const double limit = floor(motion["tip_speed"], "pen_down_max_m_s", fast ? .025 : .020);
  floor(motion["tip_speed"], "pen_up_max_m_s", fast ? .180 : .160);
  floor(corners, "pen_up_m_s2", fast ? .180 : .160);
  cap(motion["pen"]["press"], "settle_s", fast ? .10 : .15);
  cap(motion["touch"], "settle_s", .10);
  floor(approach, "final_m_s", fast ? .012 : .010);
  floor(approach, "descend_m_s", fast ? .075 : .065);
  floor(approach, "lift_m_s", fast ? .075 : .065);
  cap(draw["fly"], "ease_s", fast ? .15 : .20);
  cap(draw, "ease_s", fast ? .15 : .20);
  if (markers) marker_hops(approach, corners, motion["joint_speed"]);
  sensing(stack["page"], fast ? .005 : .004, markers);

  // A marker's strokes that are slower than this go at this.
  const double target = std::min(fast ? .006 : .0045, limit);
  auto& base = program.as_object()["draw_speed_m_s"];
  for (auto& op : program.at("ops").as_array()) {
    auto& stroke = op.as_object();
    const auto* pen = stroke.if_contains("resource_id");
    const auto* speed = stroke.if_contains("speed_m_s");
    if (stroke.at("op") != "stroke" || !pen || !marked.count(std::string(pen->as_string()))) continue;
    if ((speed && !speed->is_null() ? *speed : base).to_number<double>() < target) stroke["speed_m_s"] = target;
  }
  if (markers && base.to_number<double>() < target) base = target;
  return {YAML::Dump(stack), YAML::Dump(motion), json::serialize(program), .025};
}

}  // namespace tatbot_session::pace
