#include "probe.hpp"
#include <algorithm>
#include <chrono>
#include <limits>
#include <map>
#include <set>
#include <Eigen/Geometry>
#include <boost/json.hpp>
#include <rcl_interfaces/srv/set_parameters_atomically.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tatbot_interfaces/action/draw.hpp>
#include <tatbot_interfaces/msg/event.hpp>
#include "names.hpp"
#include "page.hpp"
#include "probe_feed.hpp"
#include "stroke.hpp"
#include "tatbot_motion/clik_native.hpp"
#include "tatbot_motion/dispatch.hpp"
#include "tatbot_motion/plan_native.hpp"
#include "tatbot_motion/probe_fan.hpp"
#include "tatbot_motion/stroke_inputs.hpp"
#include "tatbot_session/geometry.hpp"

namespace tatbot::native {
namespace json = boost::json;
namespace {
using Event = tatbot_interfaces::msg::Event;
using Phase = tatbot_interfaces::action::Draw::Feedback;
using Setting = rcl_interfaces::srv::SetParametersAtomically;
using Contact = tatbot_session::ProbeFeed::Contact;
using End = Moved::End;

constexpr double kDeg = M_PI / 180.0;
constexpr double kWaited = 8.0;                       // s: a probe that was just switched on, or takes a new setting, gets this long
constexpr double kNear = 0.020;                       // m: this far around it a touch says how high the skin is
constexpr double kApart = 0.008;                      // m: a page gets a second first touch when the scan reaches farther than this
constexpr double kMoved = 0.0015;                     // m along the normal: by the stickers the skin is not where it was touched
constexpr double kRose = 0.005, kSank = 0.010, kTilted = 5.0 * kDeg, kBent = 0.0015;   // past these no touch can follow it
constexpr double kHigh = 0.060;                       // m: over a page nobody touched yet the lens stays as high as it was put, up to this
constexpr int kSkin = 8;                              // lines that touch something: fewer may be the lens's own ringing
constexpr double kPressed = 0.5;                      // and this share of them all, when the lens is pressed
constexpr double kHeard = 0.25;                       // a lens on skin hears deep on this share: a neck 0.5 to 0.9, a wet lens in the air 0.1
constexpr double kKept = 0.85;                        // of the lines that heard deep since the last touch
constexpr double kDeepFrom = 25.0, kDeepTo = 45.0;    // mm: shallower, the lens's ringing counts in the air too
constexpr double kPadHop = 0.020;                     // m: a gel pad squashes and sticks. A lens that rose 5 mm between two places dragged it along
constexpr std::size_t kLast = 12;                     // pictures of a spot that are asked, about a second of them
constexpr std::size_t kFew = 5;                       // fewer of them say nothing about it
constexpr double kPaired = 0.15;                      // s between a picture and the joints it was taken at, at most
constexpr double kAlike = 2.5;                        // deg: pictures taken this near each other look alike
constexpr double kMostRock = 30.0, kMostFan = 45.0;   // deg
constexpr double kClear = 2.0;                        // mm: a bare lens rings this much less deep than a gel pad is thick
const std::string kTail = ". Get a live picture on the screen, then scan again";

void nap(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }
std::string said(const char* format, auto... values) {
  char out[240];
  std::snprintf(out, sizeof out, format, values...);
  return out;
}

const json::value* of(const json::object& from, const char* key) {
  const auto* value = from.if_contains(key);
  return value && !value->is_null() ? value : nullptr;
}
double number(const json::object& from, const char* key, double otherwise) {
  const auto* value = of(from, key);
  return value ? value->to_number<double>() : otherwise;
}
std::string text(const json::object& from, const char* key, const char* otherwise = "") {
  const auto* value = of(from, key);
  return value ? std::string(value->as_string()) : otherwise;
}
Eigen::Vector2d range(const json::object& from, const char* key, double lo, double hi) {
  const auto* value = of(from, key);
  return value ? Eigen::Vector2d(value->at(0).to_number<double>(), value->at(1).to_number<double>()) : Eigen::Vector2d(lo, hi);
}

// One probe_fan op as the program says it. Angles in degrees: rock rolls the lens in its picture's plane, fan leans it out of it.
struct Pass {
  std::string id, motion, aim_from;
  std::size_t index = 0;
  Rows points;
  double press_m, hop_m, dwell_s, speed_deg_s, pivot_m, lens_m;
  Eigen::Vector2d rock, fan;
  std::optional<Eigen::Vector2d> looks_for;           // mm under the skin: this pass finds the angle at which the most lines hear there
  bool cross;                                         // and at the middle spot once more, a quarter turn about the lens's axis
  bool leans() const { return std::abs(rock.mean()) > 1e-6 || std::abs(fan.mean()) > 1e-6; }
  double along(double spot) const {                   // metres from the first spot to this one
    double out = 0.0;
    for (Eigen::Index i = 1; i < points.rows() && double(i) <= spot; ++i) out += (points.row(i) - points.row(i - 1)).norm();
    return out;
  }
};
Pass pass_of(const json::object& op, std::size_t index) {
  Pass out;
  out.id = text(op, "id"), out.motion = text(op, "motion", "sweep"), out.aim_from = text(op, "aim_from"), out.index = index;
  const auto& points = op.at("points_m").as_array();
  out.points.resize(Eigen::Index(points.size()), 2);
  for (std::size_t i = 0; i < points.size(); ++i)
    out.points.row(Eigen::Index(i)) << points[i].at(0).to_number<double>(), points[i].at(1).to_number<double>();
  out.press_m = number(op, "press_m", 0.002), out.hop_m = number(op, "hop_m", 0.015), out.dwell_s = number(op, "dwell_s", 0.3);
  out.speed_deg_s = number(op, "angular_speed_deg_s", 12.0);
  out.pivot_m = number(op, "pivot_radius_m", 0.045), out.lens_m = number(op, "lens_radius_m", 0.045);
  out.rock = range(op, "rock_deg", 0.0, 0.0), out.fan = range(op, "fan_deg", -20.0, 20.0);
  if (const auto* band = of(op, "find_band_mm"); band && band->is_array()) out.looks_for = range(op, "find_band_mm", 0.0, 0.0);
  out.cross = of(op, "cross_plane") && op.at("cross_plane").as_bool();
  return out;
}
bool scans(const Job& job) {
  return std::any_of(job.ops().begin(), job.ops().end(), [](const auto& op) { return op.kind == "probe_fan"; });
}

// The lean that a look found best, and how the lens was turned then: it is a way through the body, not the lens's own.
struct Lean {
  double rock_deg, fan_deg, turn;
  Eigen::Vector2d at(double other) const {            // (rock, fan) of the same way through the body with the lens turned like this
    const double c = std::cos(other - turn), s = std::sin(other - turn);
    return {fan_deg * s + rock_deg * c, fan_deg * c - rock_deg * s};
  }
};

struct Picture { tatbot_session::ProbeFeed::Echoes heard; const Sample* at; int spot; };   // on the skin
// How many of its lines hear something this deep.
double heard(const tatbot_session::ProbeFeed::Echoes& echoes, double from_mm, double to_mm) {
  const auto& [_, band_mm, lines] = echoes;
  return double(std::count_if(lines.begin(), lines.end(), [&, band_mm = band_mm](std::uint64_t bits) {
    for (int k = 0; k < 64; ++k)
      if ((bits >> k & 1u) && (k + 0.5) * band_mm >= from_mm && (k + 0.5) * band_mm <= to_mm) return true;
    return false;
  }));
}
// How a lens leans off `level`, in degrees: rolled in its picture's plane, and sideways out of it.
Eigen::RowVector2d leans(const Eigen::Matrix3d& level, const Eigen::Matrix3d& lens) {
  const Eigen::Matrix3d turn = level.transpose() * lens;
  return Eigen::RowVector2d(std::atan2(-turn(2, 0), turn(0, 0)), std::atan2(-turn(1, 2), turn(1, 1))) / kDeg;
}
// What the pictures taken near a lean say together. Too few of them: 0.
double near(const Eigen::MatrixX2d& seen, const Eigen::VectorXd& lines, const Eigen::RowVector2d& lean) {
  const Eigen::ArrayXd weight = ((seen.rowwise() - lean).rowwise().squaredNorm().array() * (-0.5 / (kAlike * kAlike))).exp();
  return weight.sum() < 2.0 ? 0.0 : (weight * lines.array()).sum() / weight.sum();
}
// Where the lens was when a picture was taken. none: not then, or not on the skin.
const Sample* on_skin_at(const Track& track, double time) {
  const auto after = std::lower_bound(track.begin(), track.end(), time, [](const Sample& a, double t) { return a.time < t; });
  const Sample* best = nullptr;
  for (const auto it : {after, after == track.begin() ? after : std::prev(after)})
    if (it != track.end() && std::abs(it->time - time) < (best ? std::abs(best->time - time) : kPaired)) best = &*it;
  return best && best->pen_down ? best : nullptr;
}
json::array rows(const Pose& pose) {
  json::array out;
  for (int i = 0; i < 4; ++i) out.push_back(json::array{pose(i, 0), pose(i, 1), pose(i, 2), pose(i, 3)});
  return out;
}
// How far a lens reaches beyond its middle, the tip: `into` is the way into the skin, in the tip's frame. A flat one that is rolled
// digs its edge in; a round one rolls on, until it stands on its edge.
double reach(const Rig::Lens& lens, const Eigen::Vector3d& into) {
  double out = 0.0;
  for (int k = 0; k < 2; ++k) {
    const double half = 0.5 * lens.size_m[k], radius = lens.radius_m[k];
    const double at = radius > 0.0 ? std::clamp(radius * into[k] / std::hypot(into[k], into[2]), -half, half) : std::copysign(half, into[k]);
    out += at * into[k] - (radius > 0.0 ? radius - std::sqrt(std::max(0.0, radius * radius - at * at)) : 0.0) * into[2];
  }
  return out;
}
double utc_now() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }
}  // namespace

struct Prober::Impl {
  rclcpp::Node::SharedPtr node;
  std::shared_ptr<tatbot_session::ProbeFeed> feed;
  Arm& arm; const Moves& moves; Toucher& toucher; Follower& follower;
  std::shared_ptr<const Scene> scene;
  std::shared_ptr<const Rig> rig;

  // The page in use.
  struct Touch { Eigen::Vector2d xy; double height_m; json::object row; };
  double page_at = std::numeric_limits<double>::quiet_NaN();   // its seen_at: another one is another page
  Pose set_up;                                        // as it was found, before any touch
  std::vector<Touch> touches;                         // heights over that
  std::optional<double> rise_m;                       // the stickers' at the last touch. none: nobody could tell
  double turn = 0.0;                                  // of the lens about the page's normal
  double pad = 0.0;                                   // m: the gel pad the page is the top of. The skin is that much farther
  std::optional<double> asked;                        // the program's
  double tolerance = 0.0;
  bool lost = false;                                  // the last pass lost the skin, or nobody can tell
  bool shown = false;                                 // the lens showed in the air that no gel pad sticks to it
  bool stands = false;                                // a touch was held on what it met, and nobody knows how high that is
  double most = 0.0;                                  // lines that heard deep, the best spot since the last touch
  bool wet = false;                                   // the lens, last seen in the air, shows skin there: its picture says nothing of contact

  bool touching() const { return rig->stack["touch"]["enabled"].as<bool>(false); }
  bool on_stickers() const { return rig->stack["page"]["source"].as<std::string>("") == "constellation"; }
  double hover_m() const { return std::max(rig->motion.approach_standoff_m, pad > 0.0 ? kPadHop : 0.0); }   // over a touched page
  double lift_m() const { return YAML::Load(rig->motion_yaml)["pen"]["press"]["lift_m"].as<double>(); }

  std::vector<Pass> passes(const Job& job) const {
    std::vector<Pass> out;
    const auto program = json::parse(job.program->utf8_document());
    const auto& ops = program.at("ops").as_array();
    for (std::size_t i = 0; i < ops.size(); ++i)
      if (ops[i].at("op") == "probe_fan") out.push_back(pass_of(ops[i].as_object(), i));
    return out;
  }

  // --- the picture -------------------------------------------------------------------------------------------------
  // Why there is still no live picture of the fitted head after some seconds, or "".
  std::string blind(const Stopping& stopping) const {
    for (const double until = arm.now() + kWaited;; nap(100)) {
      auto why = feed->blind(std::numeric_limits<double>::infinity());
      if (why.empty() || arm.now() >= until) return why;
      if (stopping()) throw Cancelled{};
    }
  }
  // Before every way down, the lens over the skin: a live picture, taken since, that does not show it pressed on skin up here. Gel that
  // stays on the lens reads as skin in the air too, on every line in most real scans, but it hears nothing deep there. Nor does a lens
  // pressed on a thing without a deep echo: so where the lens is `wet` the force has to say how high the skin is, or the stickers.
  void sees(const std::string& op, const Stopping& stopping) {
    const double until = arm.now() + kWaited;
    std::vector<double> deep;                         // of each picture since: how many lines hear deep, through the pad when there is one
    feed->take_echoes();                              // those of the way here
    for (double since = arm.now();; nap(50)) {
      for (const auto& echoes : feed->take_echoes())
        if (echoes.taken_at > since) deep.push_back(heard(echoes, kDeepFrom + pad * 1e3, kDeepTo + pad * 1e3));
      if (const auto why = feed->blind(std::numeric_limits<double>::infinity()); !why.empty()) {
        if (arm.now() >= until) throw Refused(op + ": " + why + ". The arm did not go down" + kTail);
        since = arm.now();
      } else {
        const auto now = feed->contact();
        if (!now) return;                             // it does not tell: the force alone finds the skin then
        const bool newer = now->taken_at > since, late = arm.now() - since > kWaited;
        const double pressed = std::max(double(kSkin), kPressed * now->lines);
        if (newer && now->coupled < pressed) return void(wet = false);
        std::string and_deep = ", and nothing says how deep they hear";
        if (newer && deep.size() >= kFew) {           // with an older status a dry lens still counts as pressed
          std::vector<double> few(deep.end() - std::ptrdiff_t(kFew), deep.end());   // the newest
          std::nth_element(few.begin(), few.begin() + kFew / 2, few.end());
          const bool gel = few[kFew / 2] < std::max(double(kSkin), kHeard * now->lines);
          if (gel && touching()) return void(wet = true);
          and_deep = gel ? ", and touch.enabled is off, so nothing else finds the skin" : ", and they hear deep, as on skin";
        }
        if (late && !newer) return;
        if (late)
          throw Refused(op + said(": the ultrasound picture shows %d of %d lines on skin with the lens held in the air%s. The arm did not go down. "
                                  "See that nothing lies on the lens, wipe it, then scan again", now->coupled, now->lines, and_deep.c_str()));
      }
      if (stopping()) throw Cancelled{};
    }
  }

  // A gel pad belongs on the skin. One that sticks to the lens looks the same in the air as on skin: its far side answers from its
  // own depth. The bare lens rings much less deep, and has to show it now, in the air.
  void bare(const std::string& op, const Stopping& stopping) const {
    if (feed->simulated()) return;
    const auto refused = [&](const std::string& why) {
      return Refused(op + ": " + why + said(". Lay the %.0f mm gel pad on the skin, hold the lens clear and wiped dry, then scan again", pad * 1e3));
    };
    const auto group = node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    const auto client = node->create_client<std_srvs::srv::Trigger>(names::probe_air, rclcpp::ServicesQoS(), group);
    if (!client->wait_for_service(std::chrono::seconds(2))) throw refused("the ultrasound software takes no picture of the lens in the air");
    auto answer = client->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
    if (answer.wait_for(std::chrono::seconds(5)) != std::future_status::ready || !answer.get()->success)
      throw refused("the ultrasound software took no picture of the lens in the air");
    std::string why = "the ultrasound picture has not shown the lens in the air";
    for (const double since = arm.now(); arm.now() - since < kWaited; nap(50)) {
      if (stopping()) throw Cancelled{};
      const auto now = feed->contact();
      if (!now || now->taking_air || now->taken_at <= since) continue;
      if (now->coupled) why = "something is on the lens";
      else if (now->looked_mm < pad * 1e3 + kClear) why = "the ultrasound picture is too shallow to show a gel pad that sticks to the lens";
      else if (now->rings_mm > pad * 1e3 - kClear)
        why = said("the lens rings %.0f mm deep in the air, as it does with a gel pad stuck to it (if none is, use a pad over %.0f mm thick)",
                   now->rings_mm, now->rings_mm + kClear);
      else return;
    }
    throw refused(why);
  }

  // --- the ways ----------------------------------------------------------------------------------------------------
  Pose headed(const Page& page, double by) const {
    Pose out = Pose::Identity();
    out.block<3, 1>(0, 0) = page.base_from_page.topLeftCorner<3, 3>() * Eigen::Vector3d(std::cos(by), std::sin(by), 0.0);
    return out;
  }
  Pose over_it(const Page& page, const Eigen::Vector2d& xy, double height_m, double by) const {
    return tatbot_session::tool_down_pose(page.base_from_page, xy, height_m, headed(page, by));
  }
  // The way there. Empty: it stands there. Half a turn of the lens goes either way round, rounding picks one, and the last joint
  // may have room only for the other: then it goes that way, in two moves, the first in place.
  std::vector<Motion> way(const Pose& to) const {
    const Pose tip = arm.tip();
    const Eigen::AngleAxisd turned(tip.topLeftCorner<3, 3>().transpose() * to.topLeftCorner<3, 3>());
    if ((tip - to).topRightCorner<3, 1>().norm() < 1e-4 && std::abs(turned.angle()) < 1e-3) return {};
    try {
      return {moves.travel(arm.measured(), to)};
    } catch (const Refused&) {
      if (turned.angle() > M_PI / 2) {
        Pose half = tip;
        half.topLeftCorner<3, 3>() *= Eigen::AngleAxisd(0.5 * turned.angle() - M_PI, turned.axis()).toRotationMatrix();
        try {
          auto first = moves.travel(arm.measured(), half);
          auto then = moves.travel(first.plan.knots.q.bottomRows(1).transpose(), to);
          return {std::move(first), std::move(then)};
        } catch (const Refused&) {
        }
      }
      throw;
    }
  }
  void go(const Motion& way, const Stopping& stopping) const {
    Live live;
    const Moved moved = arm.send(way, {}, live, stopping);
    if (moved.end == End::cancelled) throw Cancelled{};
    if (moved.end == End::latched) throw Latched{moved.why};
    if (!moved.ok()) throw Refused(way.what + ": " + moved.why);
  }
  // How the lens may be turned: as it is, else the program's way and those nearest to it. Half a turn more is the same lens,
  // unless a pass leans to one side.
  std::vector<double> turns(bool leans) const {
    std::vector<double> out;
    const auto add = [&](double by) {
      if (leans && asked && std::cos(by - *asked) < 0.0) return;
      if (std::none_of(out.begin(), out.end(), [by](double had) { return std::cos(had - by) > 0.9999; })) out.push_back(by);
    };
    add(turn);
    if (asked)
      for (double by = 0.0; by <= tolerance + 1e-9; by += 10.0 * kDeg)
        for (const double side : {by, -by})
          for (const double half : {0.0, M_PI}) add(*asked + side + half);
    return out;
  }

  // The whole pass from these joints: across to its first spot, down, its spots, up. `lean`: rock and fan on top of its own.
  Motion plan(const Pass& op, const Rows& points, const Page& page, const Joints& from, double by, const Eigen::Vector2d& lean) const {
    const auto solving = tatbot_motion::solve_settings(rig->motion);
    const Eigen::Matrix3d turned = page.base_from_page.topLeftCorner<3, 3>();
    const double lift = lift_m(), c = std::cos(by), s = std::sin(by);
    tatbot_motion::ProbeFan fan{};
    fan.page.base = page.base_from_page, fan.page.inverse = page.base_from_page.inverse();
    fan.travel = tatbot_motion::travel_settings(rig->motion, solving.dt);
    fan.travel.standoff = hover_m();
    fan.points.resize(points.rows(), 3), fan.normals.resize(points.rows(), 3), fan.rotations.resize(points.rows(), 9);
    Eigen::Matrix<double, 3, 3, Eigen::RowMajor> down;
    down << c, s, 0.0, s, -c, 0.0, 0.0, 0.0, -1.0;
    down = turned * down;
    for (Eigen::Index i = 0; i < points.rows(); ++i) {
      fan.points.row(i) = (page.base_from_page * Eigen::Vector4d(points(i, 0), points(i, 1), lift, 1.0)).head<3>().transpose();
      fan.normals.row(i) = turned.col(2).transpose();
      fan.rotations.row(i) = Eigen::Map<const Eigen::Matrix<double, 1, 9>>(down.data());
    }
    const auto held = [](const Eigen::Vector2d& own, double more, double most) {
      return Eigen::Vector2d((own.array() + more).cwiseMax(-most).cwiseMin(most) * kDeg);
    };
    fan.rock = held(op.rock, lean[0], kMostRock), fan.fan = held(op.fan, lean[1], kMostFan);
    fan.press = op.press_m, fan.hop = std::max(op.hop_m, pad > 0.0 ? kPadHop : 0.0), fan.dwell = op.dwell_s, fan.angular_speed = op.speed_deg_s * kDeg;
    fan.pivot_radius = op.pivot_m, fan.lens_radius = op.lens_m;
    fan.settle = YAML::Load(rig->motion_yaml)["pen"]["press"]["settle_s"].as<double>();
    fan.bin_duration = 0.25;
    fan.motion = op.motion == "roll" ? tatbot_motion::FanMotion::Roll
                 : op.motion == "wobble" ? tatbot_motion::FanMotion::Wobble : tatbot_motion::FanMotion::Sweep;
    fan.cross = op.cross, fan.cross_by = 1.0, fan.lift = true;

    Motion out;
    out.plan = tatbot_motion::solve_fan(*rig->kin, from, rig->kin->fk(from), solving, fan).plan;
    if (!out.plan.ok()) throw Refused(out.plan.refusal ? out.plan.refusal->message : "nothing was planned");
    double lowest = 0.0;
    try {                                             // the planner looks at no depth
      const auto& knots = out.plan.knots;
      const Eigen::Vector3d into = -turned.col(2);
      lowest = tatbot_motion::check_depth_bound_plane(knots.tip, page.base_from_page, rig->motion.max_depth_below_surface_m);
      tatbot_motion::RowMatX3d face = knots.tip;      // and the lens's own lowest point, by the tool's sheet, not by the program
      for (Eigen::Index i = 0; i < face.rows(); ++i)
        face.row(i) += reach(rig->lens, rig->kin->fk(knots.q.row(i).transpose()).topLeftCorner<3, 3>().transpose() * into) * into.transpose();
      tatbot_motion::check_depth_bound_plane(face, page.base_from_page, rig->motion.max_depth_below_surface_m);
    } catch (const tatbot_motion::DepthBoundError& deep) {
      throw Refused(said("its lens would go %.2f mm deep, past the depth bound of %.2f mm (motion.yaml safety.max_depth_below_surface_m)",
                         -deep.min_height_m * 1e3, deep.max_depth_m * 1e3));
    }
    tatbot_motion::to_controller_knots(out.plan, rig->knot_rate_hz);
    if (const auto why = scene->refusal(out.plan.knots.q, false)) throw Refused(*why);
    if (const auto why = scene->refusal_in_hops(out.plan.knots.q, out.plan.phase)) throw Refused(*why);
    if (const auto why = scene->refusal_hovering(out.plan.knots, lowest)) throw Refused(*why);   // its housing leans far aside
    out.what = "scan", out.op = op.id;
    out.with_tool = false, out.tool_in_hops = true;
    return out;                                       // room_down_m stays 0: no key and no skin takes it deeper
  }
  // The same from where the arm stands, turned as little as will do; and how it was turned.
  std::pair<Motion, double> plan(const Pass& op, const Rows& points, const Page& page, const std::optional<Lean>& lean, const Stopping& stopping) const {
    const Joints from = arm.measured();
    std::string why;
    for (const double by : turns(op.leans())) {
      if (stopping()) throw Cancelled{};
      try {
        return {plan(op, points, page, from, by, lean ? lean->at(by) : Eigen::Vector2d(0.0, 0.0)), by};
      } catch (const Refused& no) {
        if (why.empty()) why = no.what();
      }
    }
    throw Refused(op.id + ": " + why);
  }

  // A page it has not seen: how the lens is turned for all that is left of the scan. Every pass is planned, each from where the
  // one before ends, before any skin is touched: a scan once was refused at its fourth part, after three were flown.
  void meet(const Page& page, const std::vector<Pass>& left, double height_m, const Job& job, Run& run, const Stopping& stopping) {
    page_at = page.seen_at, set_up = page.base_from_page;
    touches.clear(), rise_m.reset(), lost = shown = stands = false, most = 0.0;
    const auto program = json::parse(job.program->utf8_document());
    const auto& own = program.at("page").as_object();
    asked.reset();
    if (const auto* heading = of(own, "heading_deg")) asked = heading->to_number<double>() * kDeg;
    tolerance = number(own, "heading_tolerance_deg", 0.0) * kDeg;
    turn = json::parse(page.record_json).at("ready").at("yaw_rad").to_number<double>();
    const bool leans = std::any_of(left.begin(), left.end(), [](const Pass& op) { return op.leans(); });
    std::string why, other;                           // of the lens as it stood, and of the last turn tried
    for (const double by : turns(leans)) {
      if (stopping()) throw Cancelled{};
      std::string at = left.front().id;
      try {
        const auto there = way(over_it(page, left.front().points.row(0), height_m, by));
        Joints q = there.empty() ? arm.measured() : Joints(there.back().plan.knots.q.bottomRows(1).transpose());
        for (const auto& op : left) {
          at = op.id;
          q = plan(op, op.points, page, q, by, {0.0, 0.0}).plan.knots.q.bottomRows(1).transpose();
        }
        if (std::cos(by - turn) < 0.9999)
          run.event(Event::KIND_PAGE, said("the lens is turned to %.0f deg on the page: as it stood, ", by / kDeg) + why);
        turn = by;
        return;
      } catch (const Refused& no) {
        (why.empty() ? why : other) = at + ": " + no.what();
      }
    }
    throw Refused("the scan cannot be flown however the lens is turned: " + why + (other.empty() || other == why ? "" : "; turned further: " + other));
  }

  // --- the skin ----------------------------------------------------------------------------------------------------
  // How many stickers a camera saw is not enough: they may disagree, or fit badly.
  static bool judged(const Seen& seen) { return seen.verdict != Seen::Verdict::too_few; }
  // From the hover: where the stickers put the design now. Skin that moved too far for a touch to follow: set up again. Up and down
  // that is counted from the last touch: the page went along with the skin that far.
  Follower::Before stickers(const Page& page, const Pass& op, Run& run, const Stopping& stopping) const {
    auto now = follower.before(page, op.id, op.points, 0.0, run, stopping, Follower::Touched{rise_m.value_or(0.0), kRose, kSank});
    if (now.set_up_again) throw SetUpAgain{now.why};
    const auto& seen = now.seen;
    if (judged(seen) && (std::abs(seen.turn_rad) > kTilted || seen.rms_m > kBent))
      throw SetUpAgain{said("the skin turned %.1f deg, the stickers within %.1f mm of one move", seen.turn_rad / kDeg, seen.rms_m * 1e3)};
    return now;
  }
  // Why the skin has to be touched before this pass, or "".
  std::string due(const Eigen::Vector2d& start, const Seen& seen) const {
    if (touches.empty()) return "nobody touched it yet";
    if (lost) return "the last pass lost it, or nobody can tell";
    if (std::none_of(touches.begin(), touches.end(), [&](const Touch& at) { return (at.xy - start).norm() <= kNear; }))
      return said("no touch lies within %.0f mm", kNear * 1e3);
    if (!on_stickers())                               // a pass has no guard
      return pad > 0.0 ? "no sticker says whether the same gel pad lies there still"
             : wet ? "the lens shows skin in the air, and no sticker says that nothing came up to it" : "";
    if (!judged(seen)) return "the stickers in sight do not say where it is";
    if (!rise_m) return "nobody could tell where it was at the last touch";
    if (std::abs(seen.shift.rise_m - *rise_m) > kMoved) return said("it moved %+.1f mm since the last touch", (seen.shift.rise_m - *rise_m) * 1e3);
    return "";
  }
  // Do two readings say the same? Two that say nothing do.
  static bool alike(const Page& page, const Pass& op, const Follower::Before& a, const Follower::Before& b) {
    if (judged(a.seen) != judged(b.seen)) return false;
    return !(judged(a.seen) && std::abs(a.seen.shift.rise_m - b.seen.shift.rise_m) > kMoved) &&
           (carried(page, op.points, a.shift) - carried(page, op.points, b.shift)).rowwise().norm().maxCoeff() <= kMoved;
  }
  // Skin, air or not to be told, by a picture taken after that time: a trip, or the lens's stop in the air.
  std::optional<bool> skin(double since, const Stopping& stopping) const {
    for (const double until = arm.now() + 2.5; arm.now() < until && !stopping(); nap(50))
      if (const auto now = feed->contact(); now && now->taken_at >= since + 0.25)
        return now->coupled >= kSkin ? std::optional(true) : now->coupled == 0 ? std::optional(false) : std::nullopt;
    return std::nullopt;
  }
  // Touches the skin there, and lays the page as it was found at the touches' mean height: older ones moved with the skin.
  void touch(const Pass& op, Page& page, const std::vector<Eigen::Vector2d>& at, Run& run, const Stopping& stopping) {
    const Eigen::Vector3d up = set_up.block<3, 1>(0, 2), origin = set_up.topRightCorner<3, 1>();
    const double page_height = (page.base_from_page.topRightCorner<3, 1>() - origin).dot(up);
    Known known;
    known.watch.pictures = feed, known.watch.pictures_since = arm.now();
    known.skin = [&](double since) { return skin(since, stopping); };
    known.pad_m = pad;
    for (const auto& had : touches) known.met.push_back(had.height_m - page_height);
    if (!touches.empty()) known.above_m = rig->motion.approach_standoff_m;
    Rows points(Eigen::Index(at.size()), 2);
    for (std::size_t i = 0; i < at.size(); ++i) points.row(Eigen::Index(i)) = at[i].transpose();
    std::vector<Touched> found;
    std::string no;
    stands = true;                                    // until it says how it went: a latch leaves the lens where it is
    try {
      found = toucher.page_points(page, points, headed(page, turn), run, stopping, known);
    } catch (const Refused& why) {
      no = why.what();
    }
    stands = false;
    // A trip without a picture does not count, whatever else was the matter.
    if (const auto why = feed->blind(known.watch.pictures_since); !why.empty()) throw Refused(op.id + ": " + why + ". The scan stopped and the arm lifted off" + kTail);
    if (!no.empty()) throw Refused(op.id + ": " + no);

    std::vector<Touch> fresh;
    for (std::size_t i = 0; i < found.size(); ++i) {
      const Eigen::Vector3d contact = found[i].contact.topRightCorner<3, 1>();
      fresh.push_back({at[i], (contact - origin).dot(up),
                       {{"xy", {at[i].x(), at[i].y()}}, {"tcp", rows(rig->kin->fk(found[i].q))},
                        {"q", json::array(found[i].q.begin(), found[i].q.end())}, {"contact", {contact.x(), contact.y(), contact.z()}},
                        {"method", "force"}}});
    }
    if (!touches.empty()) {
      std::vector<double> moved;
      for (const auto& now : fresh)
        moved.push_back(now.height_m - std::min_element(touches.begin(), touches.end(), [&](const Touch& a, const Touch& b) {
                                         return (a.xy - now.xy).norm() < (b.xy - now.xy).norm();
                                       })->height_m);
      std::sort(moved.begin(), moved.end());
      for (auto& had : touches) had.height_m += 0.5 * (moved[(moved.size() - 1) / 2] + moved[moved.size() / 2]);
    }
    touches.insert(touches.end(), fresh.begin(), fresh.end());
    lost = false, most = 0.0;

    double sum = 0.0, low = touches.front().height_m, high = low;
    json::array written;
    for (const auto& had : touches) {
      sum += had.height_m, low = std::min(low, had.height_m), high = std::max(high, had.height_m);
      written.push_back(had.row);
    }
    const double height = sum / double(touches.size());
    page.base_from_page = set_up;
    page.base_from_page.topRightCorner<3, 1>() += height * up;
    page.measured = true;
    auto record = json::parse(page.record_json).as_object();
    record["touches"] = std::move(written);
    record["plane"] = {up.x(), up.y(), up.z(), -(origin + height * up).dot(up)};
    record["height"] = {{"offset_m", height}, {"sigma_m", std::max(0.0005, 0.5 * (high - low))}, {"sources", {"touch"}}};
    record["used"] = rows(page.base_from_page);
    page.record_json = json::serialize(record);
    run.row("page", op.id, op.index, {}, {{"page", record}});
    run.file("page.json", page.record_json);
    run.event(Event::KIND_PAGE, said("the skin is %+.2f mm from where the page was found, by %zu touches within %.2f mm", height * 1e3,
                                     touches.size(), (high - low) * 1e3), op.id);
  }

  // --- what the pictures showed ------------------------------------------------------------------------------------
  // The pictures of a pass, each with the joints it was taken at. Those of the view across are left out: another plane.
  std::vector<Picture> pictures(const Pass& op, const Track& track) const {
    std::vector<Picture> out;
    for (auto& echoes : feed->take_echoes())
      if (const auto* at = on_skin_at(track, echoes.taken_at); at && at->arc_m < double(op.points.rows()))
        out.push_back({std::move(echoes), at, int(at->arc_m)});
    return out;
  }
  // The lean at which the most lines hear from where the look looks, for the ledger.
  json::object best(const Pass& op, const Page& page, double by, const std::vector<Picture>& pictures) const {
    const Eigen::Matrix3d level = over_it(page, op.points.row(0), 0.0, by).topLeftCorner<3, 3>();
    const auto n = Eigen::Index(pictures.size());
    Eigen::MatrixX2d seen(n, 2);
    Eigen::VectorXd lines(n);
    std::set<std::pair<double, double>> stood;        // the angles it stood at, cut to half a degree
    for (Eigen::Index i = 0; i < n; ++i) {
      seen.row(i) = leans(level, rig->kin->fk(pictures[std::size_t(i)].at->q).topLeftCorner<3, 3>());
      lines[i] = heard(pictures[std::size_t(i)].heard, op.looks_for->x() + pad * 1e3, op.looks_for->y() + pad * 1e3);   // it hears through the pad
      stood.emplace(0.5 * std::trunc(2.0 * seen(i, 0)) + 0.0, 0.5 * std::trunc(2.0 * seen(i, 1)) + 0.0);
    }
    const auto none = [&](std::string why) {
      return json::object{{"rock_deg", nullptr}, {"fan_deg", nullptr}, {"why", std::move(why)}, {"pictures", n}, {"curve", json::array{}}};
    };
    if (!n) return none("no pictures came with the roll");
    Eigen::MatrixX2d at(Eigen::Index(stood.size()) + 1, 2);
    Eigen::Index k = 0;
    for (const auto& [rock, fan] : stood) at.row(k++) << rock, fan;
    at.row(k).setZero();                              // level, to compare with
    Eigen::VectorXd smooth(at.rows());
    for (Eigen::Index i = 0; i < at.rows(); ++i) smooth[i] = near(seen, lines, at.row(i));
    Eigen::Index top = 0;
    for (Eigen::Index i = 1; i < k; ++i) {
      const double more = smooth[i] - smooth[top], alike = 1e-9 * std::max(1.0, smooth[top]);
      if (more > alike || (more > -alike && at.row(i).norm() < at.row(top).norm())) top = i;
    }
    if (smooth[top] < kSkin) return none(said("no echo %.0f-%.0f mm deep at any angle", op.looks_for->x(), op.looks_for->y()));
    const auto ends = [](const Eigen::Vector2d& over, double angle) {
      return over[1] - over[0] > 3.0 && std::min(std::abs(angle - over[0]), std::abs(angle - over[1])) <= 1.5;
    };
    json::array curve;
    for (Eigen::Index i = 0; i < k; ++i)
      if (std::fmod(at(i, 0), 2.5) == 0.0 && std::fmod(at(i, 1), 2.5) == 0.0) curve.push_back({at(i, 0), at(i, 1), smooth[i]});
    return {{"rock_deg", at(top, 0)}, {"fan_deg", at(top, 1)}, {"turn_deg", by / kDeg}, {"why", ""}, {"lines", std::lround(smooth[top])},
            {"lines_level", smooth[k]}, {"edge", ends(op.rock, at(top, 0)) || ends(op.fan, at(top, 1))}, {"pictures", n}, {"curve", std::move(curve)}};
  }
  // From the ledger, so that a resumed scan has it too. none: that look found nothing, or is not there.
  static std::optional<Lean> found(const std::string& ledger, const std::string& look) {
    std::optional<Lean> out;
    for (std::size_t from = 0, to; from < ledger.size(); from = to + 1) {
      to = std::min(ledger.find('\n', from), ledger.size());
      boost::system::error_code torn;
      const auto line = json::parse(std::string_view(ledger).substr(from, to - from), torn);
      if (torn || !line.is_object() || text(line.as_object(), "event") != "aim" || text(line.as_object(), "op") != look) continue;
      const auto& row = line.as_object();
      out.reset();
      if (of(row, "rock_deg") && of(row, "fan_deg") && of(row, "turn_deg"))
        out = Lean{number(row, "rock_deg", 0.0), number(row, "fan_deg", 0.0), number(row, "turn_deg", 0.0) * kDeg};
    }
    return out;
  }
  // How the skin was lost in a pass that reached its end, or that nobody can tell, or "". Pressing deeper on such a reading went
  // far too deep: the next pass touches the skin first instead. Each spot by its end: one that ends in the air is no better for
  // its start.
  std::string let_go(const Pass& op, const Track& track, const std::vector<Contact>& contacts, const std::vector<Picture>& pictures) {
    std::map<int, Contact> last;
    for (const auto& now : contacts)
      if (const auto* at = on_skin_at(track, now.taken_at); at && at->arc_m < double(op.points.rows())) last[int(at->arc_m)] = now;
    for (const auto& [spot, now] : last)
      if (now.coupled < std::max(double(kSkin), kPressed * now.lines)) return said("%d of %d lines touch skin at its spot %d", now.coupled, now.lines, spot);
    std::map<int, std::vector<double>> deep;
    for (const auto& picture : pictures) deep[picture.spot].push_back(heard(picture.heard, kDeepFrom + pad * 1e3, kDeepTo + pad * 1e3));
    double worst = std::numeric_limits<double>::infinity();
    int where = 0;
    int dark = -1;                                    // a spot of which neither the status nor the pictures said anything
    for (int spot = int(op.points.rows()); spot-- > 0;)
      if (!last.count(spot) && (!deep.count(spot) || deep[spot].size() < kFew)) dark = spot;
    for (auto& [spot, lines] : deep) {
      if (lines.size() < kFew) continue;
      if (lines.size() > kLast) lines.erase(lines.begin(), lines.end() - kLast);
      std::nth_element(lines.begin(), lines.begin() + lines.size() / 2, lines.end());
      const double median = lines[lines.size() / 2];
      most = std::max(most, median);
      if (median < worst) worst = median, where = spot;
    }
    if (most >= kSkin && worst < kKept * most) return said("%.0f lines hear deep at its spot %d, and %.0f did since the last touch", worst, where, most);
    if (wet && most < kSkin) return "the lens shows skin in the air too, and no line hears deep: nobody can tell whether it was on skin";
    if (dark >= 0) return said("under %d pictures came while the lens stood on its spot %d: nobody can tell whether it was on skin", int(kFew), dark);
    return "";
  }
};

Prober::Prober(const rclcpp::Node::SharedPtr& node, std::shared_ptr<tatbot_session::ProbeFeed> feed, Arm& arm,
               const Moves& moves, Toucher& toucher, Follower& follower, std::shared_ptr<const Scene> scene,
               std::shared_ptr<const Rig> rig)
    : impl_(new Impl{node, std::move(feed), arm, moves, toucher, follower, std::move(scene), std::move(rig)}) {}

std::optional<std::string> Prober::refuses(const Job& job, const Stopping& stopping) const {
  if (!scans(job)) return std::nullopt;
  const auto& s = *impl_;
  const auto parsed = json::parse(job.program->utf8_document());
  const auto& program = parsed.as_object();
  std::map<std::string, const json::object*> resources;
  for (const auto& value : program.at("resources").as_array()) resources[text(value.as_object(), "id")] = &value.as_object();
  const auto* page = of(program, "page");
  if (!page || !page->is_object()) return "the scan's program says no page";
  const auto size = range(page->as_object(), "size_m", 0.0, 0.0);
  const bool pad = pad_m(job) > 0.0;
  if ((s.on_stickers() || pad) && !s.touching())
    return "nothing finds the " + std::string(pad ? "gel pad's top" : "skin's height") + " for the " + s.rig->fitted.tool_id +
           ": it has to touch it, and touch.enabled is off";
  const auto passes = s.passes(job);
  std::set<std::string> looks;
  for (const auto& op : passes) {
    const auto& raw = program.at("ops").at(op.index).as_object();
    const auto with = resources.find(text(raw, "resource_id"));
    if (with == resources.end()) return op.id + " names a resource the program does not have";
    const auto needs = text(with->second->at("tool").as_object(), "id");
    if (needs != s.rig->fitted.tool_id)
      return op.id + " needs the " + needs + ", but the " + s.rig->fitted.tool_id + " is fitted: `tatbot ros cartridge fit " + needs + "`";
    if (s.rig->tool_kind != "ultrasound_probe") return op.id + ": the " + needs + " is no ultrasound probe";
    if (!(s.rig->lens.size_m.minCoeff() > 0.0))
      return op.id + ": nothing says how large the lens of the " + needs + " is, and so how deep its edge goes (its sheet's calibration.lens_chord_x_m and lens_width_y_m)";
    if (text(*with->second, "pen_mode") != "press") return op.id + ": session scans only pressed, not " + text(*with->second, "pen_mode");
    if (op.motion != "roll" && op.motion != "sweep" && op.motion != "wobble") return op.id + ": session cannot scan with the motion " + op.motion + " yet";
    if (const auto* band = of(raw, "find_band_mm"); band && !band->is_array()) return op.id + ": session cannot look for an echo it finds itself (find_band_mm)";
    if (op.looks_for && op.points.rows() != 1) return op.id + ": session looks for the best angle at one spot, not at " + std::to_string(op.points.rows());
    if (!op.aim_from.empty() && !looks.count(op.aim_from)) return op.id + " taps at the angle of " + op.aim_from + ", and no look before it is called that";
    if (op.looks_for) looks.insert(op.id);
    if (!op.points.rows()) return op.id + " has no spots";
    if (!(op.points.cwiseAbs().colwise().maxCoeff().array() <= 0.5 * size.transpose().array() + 1e-9).all()) return op.id + " leaves the page";
    if (!(op.press_m >= 0.0 && op.hop_m > 0.0 && op.dwell_s >= 0.0 && op.speed_deg_s > 0.0 && op.pivot_m >= 0.0 && op.lens_m >= 0.0 &&
          op.rock[0] <= op.rock[1] && op.fan[0] <= op.fan[1]))
      return op.id + ": a press, hop, dwell, speed, radius or angle that is no such thing";
    if (const double deep = op.press_m - s.lift_m(), bound = s.rig->motion.max_depth_below_surface_m; deep > bound + 1e-9)
      return said("%s would press the lens %.2f mm deep, past the depth bound of %.2f mm (motion.yaml safety.max_depth_below_surface_m)",
                  op.id.c_str(), deep * 1e3, bound * 1e3);
  }
  try {
    if (const auto why = s.blind(stopping); !why.empty()) return "scan refused: " + why + kTail;
  } catch (const Cancelled&) {                        // the caller sees it too, and ends the goal
  }
  return std::nullopt;
}

void Prober::prepare(const Job& job, Run& run) {
  if (!scans(job) || job.resume) return;              // a resumed scan keeps the setting it began with
  const auto& s = *impl_;
  const auto program = json::parse(job.program->utf8_document());
  const auto* own = of(program.as_object(), "preparation");
  const double target = own && own->is_object() ? number(own->as_object(), "target_mm", 0.0) : 0.0;
  const double pad_mm = pad_m(job) * 1e3;
  json::object told{{"requested_mm", target}, {"pad_mm", pad_mm}, {"accepted", false}, {"result", "No imaging service. Retained existing controls."}};
  const auto group = s.node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  const auto client = s.node->create_client<Setting>(names::probe_parameters, rclcpp::ServicesQoS(), group);
  if (client->wait_for_service(std::chrono::seconds(2))) {
    auto ask = std::make_shared<Setting::Request>();
    auto& value = ask->parameters.emplace_back();
    value.name = "scan_request";
    value.value.type = rcl_interfaces::msg::ParameterType::PARAMETER_STRING;
    value.value.string_value = json::serialize(json::object{{"target_mm", target}, {"pad_mm", pad_mm}, {"expires", utc_now() + 4.0}});
    auto answer = client->async_send_request(ask);
    if (answer.wait_for(std::chrono::seconds(5)) == std::future_status::ready) {
      const auto result = answer.get()->result;
      told["accepted"] = result.successful, told["result"] = result.reason;
      if (result.successful) nap(700);                // the pictures pause while it is taken
    } else {
      client->remove_pending_request(answer);
      told["result"] = "The imaging service did not answer. Retained existing controls.";
    }
  }
  run.file("imaging.json", json::serialize(told));
}

Moved Prober::pass(Page& page, const Job& job, std::size_t index, Run& run, const Tell& tell, const Stopping& stopping) {
  auto& s = *impl_;
  std::vector<Pass> left;
  for (auto& op : s.passes(job)) {
    const auto was = run.status(op.id);
    if (op.index >= index && was != "done" && was != "skipped") left.push_back(std::move(op));
  }
  const Pass& op = left.at(0);
  s.pad = pad_m(job);
  tell(op.id, index, Phase::PHASE_TRAVEL, 0.0);
  const bool unseen = s.page_at != page.seen_at;
  // Straight off what the last touch met, however high over the page: a way sideways dragged the lens 48 mm across a gel pad.
  if (s.stands && !unseen) {
    if (const auto up = s.moves.off(s.arm.measured(), page, over(page, s.arm.tip().topRightCorner<3, 1>()).height_m)) s.go(*up, stopping);
    s.stands = false;
  }

  // Over its first spot, no lower than the page is known for, and there the stickers are read.
  const auto height = [&] {
    if (!s.touches.empty() || !s.touching()) return s.hover_m();
    return std::clamp(over(page, s.arm.tip().topRightCorner<3, 1>()).height_m, s.hover_m(), kHigh);
  };
  if (unseen) s.meet(page, left, height(), job, run, stopping);
  for (const auto& leg : s.way(s.over_it(page, op.points.row(0), height(), s.turn))) s.go(leg, stopping);
  if (s.pad > 0.0 && !s.shown) s.bare(op.id, stopping), s.shown = true;   // not only on a new page: an e-stop on the way over skipped it
  std::optional<Lean> lean;
  if (!op.aim_from.empty() && !(lean = Impl::found(run.ledger(), op.aim_from)))
    run.event(Event::KIND_PAGE, "no angle was found by " + op.aim_from + ": tapped as written", op.id);
  // The pressed lens hides the stickers, so nobody watches the skin during the pass. The last thing before it goes down is a
  // reading, and it has to say what the pass was planned on: a wait for a picture is long enough for a person to move.
  Follower::Before now;
  std::optional<std::pair<Motion, double>> flight;
  std::string again;                                  // why the skin is touched once more, whatever due() says
  for (int moved = 0;; ++moved) {
    s.sees(op.id, stopping);
    auto newest = s.stickers(page, op, run, stopping);
    if (flight && Impl::alike(page, op, now, newest)) break;
    if (moved == 3) throw SetUpAgain{"the skin under " + op.id + " does not lie still"};   // and nobody is touched on and on
    now = std::move(newest);
    Rows points = carried(page, op.points, now.shift);
    if (const auto why = !again.empty() ? std::exchange(again, "") : s.touching() ? s.due(points.row(0), now.seen) : ""; !why.empty()) {
      run.event(Event::KIND_TOUCH, "the skin is touched first: " + why, op.id);
      tell(op.id, index, Phase::PHASE_TOUCH, 0.0);
      std::vector<Eigen::Vector2d> at{points.row(0)};
      const bool first = s.touches.empty();
      if (first) {                                    // a page's height comes from two places, the far one first
        Eigen::Vector2d far = at[0];
        for (const auto& other : left) {
          const Rows there = carried(page, other.points, now.shift);
          for (const auto& point : there.rowwise())
            if ((point.transpose() - at[0]).norm() > (far - at[0]).norm()) far = point.transpose();
        }
        if ((far - at[0]).norm() > kApart) at.insert(at.begin(), far);
      }
      s.touch(op, page, at, run, stopping);
      s.rise_m = Impl::judged(now.seen) ? std::optional(now.seen.shift.rise_m) : std::nullopt;
      const auto after = s.stickers(page, op, run, stopping);
      const double went = Impl::judged(after.seen) ? after.seen.shift.rise_m - s.rise_m.value_or(after.seen.shift.rise_m) : 0.0;
      if (std::abs(went) > kMoved) {
        if (!first) throw SetUpAgain{"the skin moved while it was touched"};
        // The first ones take a minute, and a person sinks by 2 mm in it. The page's height is from now on that of this pass's own
        // spot, touched last, and it is touched there once more: the far one is from before.
        s.touches.erase(s.touches.begin(), std::prev(s.touches.end()));
        again = said("it moved %+.1f mm while it was first touched", went * 1e3);
        continue;
      }
      if (!s.rise_m && Impl::judged(after.seen)) s.rise_m = after.seen.shift.rise_m;   // none: it stays where the touch found it
      now = after, points = carried(page, op.points, now.shift);
    }
    flight.reset();
    if (lean) {
      try {
        flight = s.plan(op, points, page, lean, stopping);
      } catch (const Refused& no) {
        run.event(Event::KIND_PAGE, said("not at the angle found (rolled %.0f, sideways %.0f deg): tapped as written. ", lean->rock_deg, lean->fan_deg) + no.what(), op.id);
      }
    }
    if (!flight) flight = s.plan(op, points, page, {}, stopping);
  }
  const auto& [motion, turned] = *flight;

  s.feed->take_echoes();                              // those of the way here
  run.row("sent", op.id, index, 0.0, correction(page, now.shift, op.points));
  run.event(Event::KIND_OP_SENT, said("%ld knots, %.1f s", long(motion.plan.times.size()), motion.plan.duration_s()), op.id);
  std::vector<Contact> contacts;
  Live live;                                          // nobody else has it: a pass rides no deeper than its plan
  Watch watch;
  watch.pictures = s.feed, watch.pictures_since = s.arm.now();
  watch.tell = [&](int phase, double spot) {
    tell(op.id, index, phase, op.along(spot));
    if (const auto one = s.feed->contact(); one && (contacts.empty() || one->taken_at > contacts.back().taken_at)) contacts.push_back(*one);
  };
  Moved moved = s.arm.send(motion, watch, live, stopping);
  if (moved.ok() || moved.end == End::refused) {      // did the pictures last until the lens was off the skin?
    double off = watch.pictures_since;
    for (const auto& at : moved.track) if (at.pen_down) off = at.time;
    while (std::isfinite(s.feed->pictured_at()) && s.feed->pictured_at() < off && s.feed->blind(watch.pictures_since).empty()) nap(50);
    if (auto why = s.feed->blind(watch.pictures_since); !why.empty()) {
      moved.end = End::stopped, moved.why = why;
      moved.stop = Stop{Stop::Kind::pictures_stopped, std::move(why)};
    }
  }
  auto row = drawn_line(*s.rig, page, moved.track);
  if (!moved.ok()) row["reason"] = moved.why;
  run.row(moved.ok() ? "done" : "aborted", op.id, index, moved.ok() ? op.along(double(op.points.rows())) : 0.0, row);
  s.lost = !moved.ok();
  if (!moved.ok()) return moved;

  const auto pictures = s.pictures(op, moved.track);
  if (op.looks_for) {
    const auto aim = s.best(op, page, turned, pictures);
    run.row("aim", op.id, index, {}, aim);
    run.event(Event::KIND_PAGE, aim.at("rock_deg").is_null()
        ? "no best angle: " + std::string(aim.at("why").as_string())
        : said("the most lines hear %.0f-%.0f mm deep rolled %.1f and sideways %.1f deg: %.0f, and %.0f level%s", op.looks_for->x(), op.looks_for->y(),
               aim.at("rock_deg").as_double(), aim.at("fan_deg").as_double(), aim.at("lines").to_number<double>(), aim.at("lines_level").as_double(),
               aim.at("edge").as_bool() ? ". That is where the look ends" : ""), op.id);
  }
  if (const auto why = s.let_go(op, moved.track, contacts, pictures); !why.empty()) {
    s.lost = true;
    run.event(Event::KIND_PAGE, why + (left.size() == 1 ? ", and the scan ends with it: look at its pictures before you use them"
                                       : s.touching() ? ": the skin is touched again before the next pass"
                                                      : ": touch.enabled is off, so nobody touches it"), op.id);
  }
  return moved;
}
}  // namespace tatbot::native
