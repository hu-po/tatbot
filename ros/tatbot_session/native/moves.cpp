#include "moves.hpp"
#include <algorithm>
#include <cmath>
#include <boost/json.hpp>
#include "tatbot_motion/clik_native.hpp"
#include "tatbot_motion/dispatch.hpp"
#include "tatbot_motion/stroke_inputs.hpp"
#include "tatbot_session/geometry.hpp"
#include "tatbot_session/ready_planner.hpp"
#include "tatbot_session/registered_guard.hpp"

namespace tatbot::native {
namespace {
constexpr double kDip = 0.010;                        // m: how far under its lower end a joint move may take the tip, with no page
constexpr double kHigh = 0.060;                       // m: over the page's centre the arm has to reach that high too
constexpr double kFar = 1.8, kFarFromRest = 1.5;      // rad: a joint that turns the arm this far sweeps the wrist low through what
                                                      // stands around it, whatever the scene knows of that. Rest is over the palette
constexpr double kAtRest = 0.05, kByRest = 0.2;       // rad, on every joint
constexpr double kAside = 0.100, kClimb = 0.6;        // m, level: a joint move over a limb goes aside of the line between its ends. So far it
                                                      // may; from there on the limb goes up by this much a metre, 30 deg along itself. One
                                                      // went 34 cm aside, and the wrist camera 53 mm into the limb (the planner, 2026-12-31)
constexpr double kOverRest = 0.030;                   // m, level: this near to where the tip rests it comes down over its own place
constexpr double kStraight = 0.003;                   // m, level: a way straight up or down keeps to this
constexpr double kInside = 0.0667;                    // rad: kept from a joint's limits where the arm chooses its posture
constexpr double kPerson = 0.050, kMoreRoom = 0.010;  // m: nearer to the person than this another way is looked for
constexpr double kLean = tatbot_session::kCurvedLeanRad;
constexpr Eigen::Index kTravel = 2, kDescend = 3;     // Draw.action PHASE_*

std::string mm(double metres) {
  char out[24];
  std::snprintf(out, sizeof out, "%.1f mm", metres * 1e3);
  return out;
}

tatbot_motion::SolveConfig solving(const Rig& rig) { return tatbot_motion::solve_settings(rig.motion); }
tatbot_motion::TravelConfig travelling(const Rig& rig) { return tatbot_motion::travel_settings(rig.motion, solving(rig).dt); }

// Every plan of this file leaves through here: it was solved, and nothing stands in its way.
Motion checked(const Scene& scene, tatbot_motion::SolveResult plan, const std::string& what, bool with_tool = true) {
  if (!plan.ok()) throw Unfollowed("no " + what + ": " + (plan.refusal ? plan.refusal->message : std::string("nothing was planned")));
  if (const auto why = scene.refusal(plan.knots.q, with_tool)) throw Refused("no " + what + ": " + *why);
  Motion out;
  out.plan = std::move(plan);
  out.what = what;
  out.with_tool = with_tool;
  return out;
}

tatbot_motion::SolveResult knots(const Rig& rig, Eigen::VectorXd t, Rows q, Rows qd, Rows tip) {
  tatbot_motion::SolveResult out;
  const auto n = t.size();
  out.joint_names = rig.model.joint_names;
  out.knot_rate_hz = rig.knot_rate_hz;
  out.arc = Eigen::VectorXd::Constant(n, std::numeric_limits<double>::quiet_NaN());
  out.phase = tatbot_motion::LegIds::Constant(n, kTravel);
  out.times = std::move(t);
  out.knots.q = std::move(q), out.knots.qd = std::move(qd), out.knots.tip = std::move(tip);
  out.samples = n;
  return out;
}

tatbot_motion::SolveResult on_knots(const Rig& rig, tatbot_motion::SolveResult plan) {
  tatbot_motion::to_controller_knots(plan, rig.knot_rate_hz);
  return plan;
}

Joints solved(const Rig& rig, const Pose& to, const Joints& seed) {
  const auto& kin = *rig.kin;
  const auto from = [&](const Joints& q) { return kin.solve_ik(to, q, 400, 0.02, 1e-5, 1e-4, 0.0667); };
  auto got = from(seed);
  if (!got.ok) {
    Joints middle = seed;
    for (const int j : kin.revolute_indices()) middle[j] = 0.5 * (kin.lower()[j] + kin.upper()[j]);
    got = from(middle);
  }
  if (!got.ok) throw Refused("the arm does not reach there (" + mm(got.err_m) + " short)");
  return got.q;
}

// For each row of a way, how much higher than its measured top a limb may stand there: it can go on, and up, aside of the line
// between the way's ends.
Eigen::VectorXd climbs(const Motion& way) {
  const auto level = way.plan.knots.tip.leftCols<2>();
  const Eigen::RowVector2d from = level.row(0), along = level.row(level.rows() - 1) - from;
  Eigen::VectorXd out(level.rows());
  for (Eigen::Index i = 0; i < out.size(); ++i) {
    const Eigen::RowVector2d off = level.row(i) - from;
    const double part = std::clamp(off.dot(along) / std::max(along.squaredNorm(), 1e-9), 0.0, 1.0);
    out[i] = kClimb * std::max(0.0, (off - part * along).norm() - kAside);
  }
  return out;
}

// How low a way takes the tip: over the page, or in the base frame when none is known.
double lowest(const Motion& way, const Page* page = nullptr) {
  if (!page) return way.plan.knots.tip.col(2).minCoeff();
  double out = std::numeric_limits<double>::infinity();
  for (const auto& tip : way.plan.knots.tip.rowwise()) out = std::min(out, over(*page, tip.transpose()).height_m);
  return out;
}

Joints end(const Motion& way) { return way.plan.knots.q.bottomRows(1).transpose(); }
double furthest(const Joints& a, const Joints& b) { return (a - b).cwiseAbs().maxCoeff(); }

// The joints that turn the arm about itself, and those that fold it. The first have an upright axis with every joint at zero.
struct Turning { std::vector<int> sweep, fold; };     // sweep: without the last, which only spins the tool
Turning turning(const Rig& rig) {
  const Eigen::MatrixXd axes = rig.kin->jacobian(Joints::Zero(rig.kin->joint_count()));
  Turning out;
  for (const int j : rig.kin->revolute_indices()) (std::abs(axes(5, j)) >= 0.9 ? out.sweep : out.fold).push_back(j);
  if (!out.sweep.empty()) out.sweep.pop_back();
  return out;
}

// Joint moves from stop to stop, at rest at each: one plan. Not looked at yet.
Motion through(const Rig& rig, const std::vector<Joints>& stops, const std::string& what) {
  const auto n = stops.front().size();
  std::vector<double> t{0.0};
  std::vector<Eigen::RowVectorXd> q{stops.front().transpose()}, qd{Eigen::RowVectorXd::Zero(n)};
  std::vector<Eigen::RowVector3d> tip{rig.kin->fk(stops.front()).topRightCorner<3, 1>().transpose()};
  for (const auto& stop : stops) {
    if (furthest(stop, q.back().transpose()) < 1e-6) continue;
    const auto leg = tatbot_session::pen_up_joint_move(*rig.kin, rig.model, q.back().transpose(), stop, rig.motion.planner->up_rad_s, rig.knot_rate_hz);
    const double since = t.back();
    for (Eigen::Index i = 1; i < leg.t.size(); ++i)
      t.push_back(since + leg.t[i]), q.push_back(leg.q.row(i)), qd.push_back(leg.qd.row(i)), tip.push_back(leg.tip.row(i));
  }
  const auto rows = Eigen::Index(t.size());
  Rows qs(rows, n), qds(rows, n), tips(rows, 3);
  for (Eigen::Index i = 0; i < rows; ++i) qs.row(i) = q[i], qds.row(i) = qd[i], tips.row(i) = tip[i];
  Motion out;
  out.plan = knots(rig, Eigen::Map<const Eigen::VectorXd>(t.data(), rows), std::move(qs), std::move(qds), std::move(tips));
  out.what = what;
  return out;
}

Motion backwards(const Rig& rig, const Motion& way, const std::string& what) {
  const auto& plan = way.plan;
  Motion out;
  out.plan = knots(rig, (plan.times[plan.times.size() - 1] - plan.times.array()).reverse(), plan.knots.q.colwise().reverse(),
                   -plan.knots.qd.colwise().reverse(), plan.knots.tip.colwise().reverse());
  out.plan.knots.qd.bottomRows(1).setZero();          // a solved way starts with its first step's speed, and the controller takes no end that moves
  out.what = what;
  return out;
}

// A joint move. Where the straight one meets something, or turns the arm far, the arm folds as it parks, turns, and unfolds.
// Where that meets something too, it goes up from here, across, and down to there. Neither may take the tip lower than the
// straight way does, or than `floor` (over the page when there is one).
Motion joint_way(const Rig& rig, const Scene& scene, const Joints& from, const Joints& to, const Page* page, double floor) {
  auto straight = through(rig, {from, to}, "joint move");
  const auto why = scene.refusal(straight.plan.knots.q, true);
  const auto [sweep, fold] = turning(rig);
  const auto& rest = rig.model.rest;
  double turns = 0.0;
  for (const int j : sweep) turns = std::max(turns, std::abs(to[j] - from[j]));
  const bool by_rest = std::min(furthest(from, rest), furthest(to, rest)) <= kByRest;
  if (!why && turns < (by_rest ? kFarFromRest : kFar)) return straight;
  const double low = std::min(floor, lowest(straight, page));
  const auto passes = [&](const Motion& way) { return lowest(way, page) >= low - 1e-6 && !scene.refusal(way.plan.knots.q, true); };
  for (const double share : {1.0, 0.5}) {
    const auto folded = [&, &fold = fold](Joints q) {
      for (const int j : fold) q[j] = std::clamp(share * rest[j], rig.kin->lower()[j] + kInside, rig.kin->upper()[j] - kInside);
      return q;
    };
    auto way = through(rig, {from, folded(from), folded(to), to}, "joint move, folded on the way");
    if (passes(way)) return way;
  }
  if (!why) return straight;
  for (const double up : {0.080, 0.160, 0.240}) {
    const auto over_it = [&](const Joints& q) {
      Pose to = rig.kin->fk(q);
      to(2, 3) += up;
      return solved(rig, to, q);
    };
    try {
      auto way = through(rig, {from, over_it(from), over_it(to), to}, "joint move, over the top");
      if (passes(way)) return way;
    } catch (const Refused&) {                        // out of reach up there
    }
  }
  throw Refused("no joint move: " + *why);
}

// Where the tool has to get with this heading: over the middle, low and high, over the corners, and leaned four ways over each
// on a curved page.
std::vector<Pose> places(const Page& page, const Eigen::Vector2d& middle, const Eigen::Vector2d& half, double yaw, double standoff) {
  const Eigen::Matrix3d turn = page.base_from_page.topLeftCorner<3, 3>();
  Pose heading = Pose::Identity();
  heading.block<3, 1>(0, 0) = turn * Eigen::Vector3d(std::cos(yaw), std::sin(yaw), 0);
  std::vector<Pose> out{tatbot_session::tool_down_pose(page.base_from_page, middle, standoff, heading),
                        tatbot_session::tool_down_pose(page.base_from_page, middle, kHigh, heading)};
  for (const Eigen::Vector2d& corner : {Eigen::Vector2d(0, 0), {-1, -1}, {1, -1}, {-1, 1}, {1, 1}}) {
    const auto upright = tatbot_session::tool_down_pose(page.base_from_page, middle + corner.cwiseProduct(half), standoff, heading);
    if (!corner.isZero()) out.push_back(upright);
    if (page.skin)
      for (const Eigen::Vector3d& about : {Eigen::Vector3d(1, 0, 0), {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}}) {
        out.push_back(upright);
        out.back().topLeftCorner<3, 3>() = Eigen::AngleAxisd(kLean, turn * about) * upright.topLeftCorner<3, 3>();
      }
  }
  return out;
}

// How far the last joint stays from its limits in all these places. none: one is out of reach, or reached in another posture
// than the first, or `clear` says no to it.
std::optional<double> reaches(const Rig& rig, const std::vector<Pose>& places, const Joints& seed, const std::function<bool(const Joints&)>& clear) {
  const int roll = rig.kin->revolute_indices().back();
  double room = std::numeric_limits<double>::infinity();
  Joints first;
  for (const auto& place : places) {
    Joints q;
    try {
      q = solved(rig, place, first.size() ? first : seed);
    } catch (const Refused&) {
      return std::nullopt;
    }
    if (!first.size()) first = q;
    if (furthest(q, first) > 1.5 || (clear && !clear(q))) return std::nullopt;
    room = std::min({room, q[roll] - rig.kin->lower()[roll], rig.kin->upper()[roll] - q[roll]});
  }
  return room;
}
}  // namespace

Moves::Moves(std::shared_ptr<const Rig> rig, std::shared_ptr<const Scene> scene, std::shared_ptr<Limb> limb)
    : rig_(std::move(rig)), scene_(std::move(scene)), limb_(std::move(limb)) {}

// Near the person it goes over the top, when that gives them more room. They never stop a way.
Motion Moves::travel(const Joints& from, const Pose& to, const std::vector<Eigen::Vector3d>& via) const {
  const auto by = [&](const std::vector<Eigen::Vector3d>& points) {
    return checked(*scene_, on_knots(*rig_, tatbot_motion::plan_travel(*rig_->kin, from, solving(*rig_), travelling(*rig_), {to, points})),
                   "travel");
  };
  auto first = by(via);
  const auto& rows = first.plan.knots.q;
  const double gap = scene_->person_gap_m(rows);
  if (gap >= kPerson || !via.empty() || gap >= std::min(scene_->person_gap_m(rows.topRows(1)), scene_->person_gap_m(rows.bottomRows(1)))) return first;
  const Eigen::Vector3d here = rig_->kin->fk(from).topRightCorner<3, 1>(), there = to.topRightCorner<3, 1>();
  for (const double up : {0.080, 0.160, 0.240}) {
    try {
      auto above = by({here + up * Eigen::Vector3d::UnitZ(), there + up * Eigen::Vector3d::UnitZ()});
      if (scene_->person_gap_m(above.plan.knots.q) >= gap + kMoreRoom) return above;
    } catch (const Refused&) {
    }
  }
  return first;
}

Motion Moves::lift(const Joints& from, const Eigen::Vector3d& direction, double metres, std::optional<double> speed_m_s,
                   bool with_tool) const {
  tatbot_motion::LiftRequest ask{direction, metres, speed_m_s};
  return checked(*scene_, on_knots(*rig_, tatbot_motion::plan_lift(*rig_->kin, from, solving(*rig_), travelling(*rig_), ask)), "lift",
                 with_tool);
}

Motion Moves::hold(const Joints& at, double seconds, bool with_tool) const {
  const auto n = std::max<Eigen::Index>(2, Eigen::Index(std::lround(seconds * rig_->knot_rate_hz)) + 1);
  return checked(*scene_, knots(*rig_, Eigen::VectorXd::LinSpaced(n, 0.0, double(n - 1) / rig_->knot_rate_hz), at.transpose().replicate(n, 1),
                                Rows::Zero(n, at.size()), rig_->kin->fk(at).topRightCorner<3, 1>().transpose().replicate(n, 1)), "hold", with_tool);
}

// Up along the normal; with no clear way along the pen, then half as far each way.
std::optional<Motion> Moves::off(const Joints& from, const Page& page, double risen_m, int standoffs, bool at_once) const {
  const Pose tip = rig_->kin->fk(from);
  const auto here = over(page, tip.topRightCorner<3, 1>());
  const double missing = standoffs * rig_->motion.approach_standoff_m + risen_m - here.height_m;
  if (missing <= 0.001) return std::nullopt;
  const double least = YAML::Load(rig_->motion_yaml)["touch"]["lift_m"].as<double>(0.020);
  const double metres = std::clamp(missing, least, 2.0 * least);   // not all the way by one word of the overhead: it may be a wild one
  std::string why;
  for (const double part : {1.0, 0.5})
    for (const Eigen::Vector3d& way : {here.up, Eigen::Vector3d(-tip.block<3, 1>(0, 2))}) {
      try {
        return lift(from, way, part * metres, at_once ? std::optional(rig_->motion.approach_lift_m_s) : std::nullopt);
      } catch (const Refused& no) {
        if (why.empty()) why = no.what();
      }
    }
  throw Refused(why);
}

Motion Moves::joints(const Joints& from, const Joints& to) const {
  if (furthest(from, to) < 1e-4) return hold(from, 0.1);
  return joint_way(*rig_, *scene_, from, to, nullptr, std::min(rig_->kin->fk(from)(2, 3), rig_->kin->fk(to)(2, 3)) - kDip);
}

Motion Moves::view(const Joints& from, const Pose& to) const {
  auto way = joints(from, solved(*rig_, to, from));
  const double ends = std::min(rig_->kin->fk(from)(2, 3), to(2, 3));
  if (lowest(way) < ends - kDip) throw Refused("no joint move: the tip would dip more than 10 mm under its lower end");
  return way;
}

Moves::Down Moves::descend(const Joints& from, const Pose& start, const Eigen::Vector3d& direction, double most_m, double slow_m_s,
                           double expected_m) const {
  const auto touch = YAML::Load(rig_->motion_yaml)["touch"];
  const tatbot_motion::TouchConfig config{touch["settle_s"].as<double>(), touch["fast_m_s"].as<double>(), touch["slow_m_s"].as<double>(),
      touch["slow_above_m"].as<double>(), touch["search_m"].as<double>(), touch["max_travel_m"].as<double>(),
      touch["wiggle_amplitude_m"].as<double>(0.0), touch["wiggle_hz"].as<double>(0.5)};
  const auto slowly = [&](const Joints& at, const Pose& top, double most, double expected) {
    tatbot_motion::TouchRequest ask{top, direction, most, std::nullopt, std::nullopt, {}};   // the slow speed is what was asked
    if (expected > 0.0) ask.prior_distance_m = expected;   // 0 would be a prior too: right under the start
    if (slow_m_s > 0.0) ask.speed_m_s = slow_m_s;
    auto planned = tatbot_motion::plan_touch(*rig_->kin, at, solving(*rig_), travelling(*rig_), config, ask);
    return checked(*scene_, on_knots(*rig_, std::move(planned.plan)), "way down", false);
  };
  const double fast_m = std::min(expected_m, most_m) - config.slow_above_m;
  if (!(fast_m > 1e-4)) return {std::nullopt, slowly(from, start, most_m, std::min(expected_m, config.slow_above_m))};
  auto fast = lift(from, direction, fast_m, config.fast_m_s, false);
  fast.what = "way down";
  fast.plan.phase.setConstant(kDescend);
  Pose below = start;
  below.topRightCorner<3, 1>() += fast_m * direction.normalized();
  auto slow = slowly(end(fast), below, most_m - fast_m, config.slow_above_m);
  return {std::move(fast), std::move(slow)};
}

bool Moves::clears(const Motion& way, bool lands) const {
  const double ceiling = limb_->ceiling();
  if (ceiling == -std::numeric_limits<double>::infinity()) return true;
  const auto& tips = way.plan.knots.tip;
  const Eigen::RowVector3d from = tips.row(0), to = tips.bottomRows(1), rest = rig_->kin->fk(rig_->model.rest).topRightCorner<3, 1>().transpose();
  const auto level = [](const auto& a, const auto& b) { return (a - b).template head<2>().norm(); };
  const double half = 0.5 * rig_->motion.approach_standoff_m, least = std::clamp(limb_->height(from.transpose()).value_or(half), 0.0, half) - 0.001;
  const Eigen::VectorXd climb = climbs(way);
  for (Eigen::Index i = 0; i < tips.rows(); ++i) {
    const auto tip = tips.row(i);
    if (tip.z() >= ceiling + climb[i] - 0.001 || (level(tip, from) <= kStraight && tip.z() >= from.z() - 0.001) ||
        (level(tip, rest) <= kOverRest && tip.z() >= rest.z() - kDip) || (lands && level(tip, to) <= kStraight && tip.z() >= to.z() - 0.001)) continue;
    if (const auto height = limb_->height(tip.transpose()); !(height && *height >= least)) return false;   // no number is not clear
  }
  return true;
}

std::vector<Motion> Moves::over_the_top(const Joints& from, const Joints& to, bool lands, double up_m) const {
  const double speed = travelling(*rig_).travel_speed;
  const double here = rig_->kin->fk(from)(2, 3), there = rig_->kin->fk(to)(2, 3), high = std::max({here + up_m, there, limb_->ceiling()});
  if (!std::isfinite(high)) throw Refused(limb_->describe());
  std::string why;
  // Straight up as the pen stands, which takes no part of the tool nearer to a round limb. Where a joint stops that, the pen turns
  // on the way up to how it stands at rest.
  const auto up = [&](const Joints& at, double metres) {
    if (metres <= 0.001) return hold(at, 0.1);
    try {
      return lift(at, Eigen::Vector3d::UnitZ(), metres, speed);
    } catch (const Refused&) {
      Pose above = rig_->kin->fk(rig_->model.rest);
      above.topRightCorner<3, 1>() = rig_->kin->fk(at).topRightCorner<3, 1>() + metres * Eigen::Vector3d::UnitZ();
      return travel(at, above);
    }
  };
  for (const double spare : {0.0, 0.030, 0.080, 0.160}) // a joint move sags, or bulges into what hangs there: a straight line does neither
    for (const bool straight : {false, true}) {
      try {
        std::vector<Motion> ways{up(from, high + spare - here), {}, backwards(*rig_, up(to, high + spare - there), "way down")};
        // Planned from its lower end, where it may start in what it would run into.
        if (const auto no = scene_->refusal(ways[2].plan.knots.q, true)) throw Refused("no way down: " + *no);
        const Joints start = end(ways[0]), above = ways[2].plan.knots.q.row(0).transpose();
        ways[1] = straight ? travel(start, rig_->kin->fk(above)) : joints(start, above);
        if (straight) ways.insert(ways.begin() + 2, joints(end(ways[1]), above));   // the same place, in the posture that goes down there
        for (auto way = ways.begin() + 1; way != ways.end() - 1; ++way)
          if ((way->plan.knots.tip.col(2) - climbs(*way)).minCoeff() < high - 0.001) throw Refused("the tip would sag, or go far aside, on the way across");
        if (clears(ways.back(), lands)) return ways;
        why = "nobody measured the skin under its end";
      } catch (const Refused& no) {
        if (why.empty()) why = no.what();
      }
    }
  const auto lies = limb_->describe();
  throw Refused("no way over the top: " + why + (lies.empty() ? "" : "; " + lies));
}

std::vector<Motion> Moves::over_page(const Joints& from, const Joints& to, const Page& page, double floor_m) const {
  std::string why;
  const auto high_enough = [&](const Joints& start) -> std::optional<Motion> {
    try {
      auto way = furthest(start, to) < 1e-4 ? hold(start, 0.1) : joint_way(*rig_, *scene_, start, to, &page, floor_m);
      const double low = lowest(way, &page);
      if (low >= floor_m - 1e-6 && clears(way, true)) return way;
      why = "the tip would come within " + mm(low) + " of the page, or over skin that nobody measured";
    } catch (const Refused& no) {
      why = no.what();
    }
    return std::nullopt;
  };
  if (auto way = high_enough(from)) return {std::move(*way)};
  try {                                               // up, and again
    const auto here = over(page, rig_->kin->fk(from).topRightCorner<3, 1>());
    auto up = lift(from, here.up, std::clamp(floor_m - here.height_m + 0.020, 0.020, 0.100));
    if (auto way = clears(up) ? high_enough(end(up)) : std::nullopt) return {std::move(up), std::move(*way)};
  } catch (const Refused& no) {
    why = no.what();
  }
  try {
    return over_the_top(from, to, true);
  } catch (const Refused& no) {
    throw Refused("no way there over the page: " + why + "; " + no.what());
  }
}

std::vector<Motion> Moves::ready(const Joints& from, const Page& page, double risen_m) const {
  const auto q = boost::json::value_to<std::vector<double>>(boost::json::parse(page.record_json).at("ready").at("q"));
  const auto keeping = [&](double standoffs) {
    return over_page(from, Eigen::Map<const Joints>(q.data(), Eigen::Index(q.size())), page, standoffs * rig_->motion.approach_standoff_m + risen_m);
  };
  // At half a standoff a head that rose 5 mm came within 2.9 mm of the pen (the simulator, 2026-12-31).
  try {
    return keeping(0.8);
  } catch (const Refused&) {
    return keeping(0.5);
  }
}

// Never a straight line past the ball: up, across, down. Calibration plans with the same numbers.
std::vector<Motion> Moves::past_station(const Joints& from, const Pose& to) const {
  const Pose here = rig_->kin->fk(from);
  const Eigen::Vector3d tip = here.topRightCorner<3, 1>(), goal = to.topRightCorner<3, 1>();
  const Eigen::AngleAxisd turn(to.topLeftCorner<3, 3>() * here.topLeftCorner<3, 3>().transpose());
  if ((goal - tip).norm() < 0.001 && std::abs(turn.angle()) < 0.02) return {};
  const double z = std::max(tip.z(), goal.z() + YAML::Load(rig_->motion_yaml)["probe"]["clearance_m"].as<double>(0.030));
  const double margin = rig_->motion.planner->joint_margin;
  bool at_limit = false;
  for (const int j : rig_->kin->revolute_indices())
    at_limit |= std::min(from[j] - rig_->kin->lower()[j], rig_->kin->upper()[j] - from[j]) <= margin;
  if (at_limit) {
    Pose above = to;
    above(2, 3) = z;
    auto there = view(from, above);
    auto down = travel(end(there), to);
    return {std::move(there), std::move(down)};
  }
  return {travel(from, to, {{tip.x(), tip.y(), z}, {goal.x(), goal.y(), z}})};
}

Stance Moves::stand(const Joints& from, const Page& page, const Rows& points_xy, const Wish& wish, double height_m) const {
  const auto& kin = *rig_->kin;
  const double standoff = rig_->motion.approach_standoff_m;
  // What has to be reached: the middle of the drawing and its four corners.
  Pose middle = page.base_from_page;
  Eigen::Vector2d centre(0, 0), half = 0.45 * page.clear_m;
  if (points_xy.rows()) {
    const Eigen::Vector2d low = points_xy.leftCols<2>().colwise().minCoeff(), high = points_xy.leftCols<2>().colwise().maxCoeff();
    centre = 0.5 * (low + high), half = (0.5 * (high - low)).cwiseMax(0.005);
    middle.topRightCorner<3, 1>() = (page.base_from_page * Eigen::Vector4d(centre.x(), centre.y(), 0, 1)).head<3>();
  }
  const Joints seed = wish.kept ? wish.kept->q : tatbot_session::default_ready_seed(rig_->model);
  using Clear = std::function<bool(const Joints&)>;
  const auto clear = [&](double extra_m) -> Clear { return [this, extra_m](const Joints& q) { return scene_->clear(q, true, extra_m); }; };
  const auto fits = [&](double yaw, const Clear& ok) { return reaches(*rig_, places(page, centre, half, yaw, standoff), seed, ok); };
  const auto headed = [&](double yaw) {
    Pose out = Pose::Identity();
    out.block<3, 1>(0, 0) = page.base_from_page.topLeftCorner<3, 3>() * Eigen::Vector3d(std::cos(yaw), std::sin(yaw), 0);
    return out;
  };
  // How far the skin stands over the page's plane there.
  const auto skin = [&](const Eigen::Vector2d& at) {
    return -over(page, (page.base_from_page * Eigen::Vector4d(at.x(), at.y(), 0, 1)).head<3>()).height_m;
  };
  const auto stands_there = [&](const Joints& q) {
    Rows way(2, from.size());
    way << from.transpose(), q.transpose();
    return scene_->refusal(way, true).value_or("the arm itself");
  };
  // Nothing stands on the drawing or so near it that a stroke would be refused halfway through: at each place of it (some fifty)
  // the arm clears everything, with the tool over it and with the tool on it, turned as the arm goes there. How the lens is
  // turned for a scan, Prober finds.
  const bool scans = rig_->tool_kind == "ultrasound_probe";
  const auto free = [&](double yaw) {
    const auto step = std::max<Eigen::Index>(1, points_xy.rows() / 50);
    for (Eigen::Index i = 0; i < points_xy.rows(); i += step) {
      const Eigen::Vector2d at = points_xy.row(i).head<2>().transpose();
      std::string why;
      bool passes = false;
      for (int k = 0; k < (scans ? 24 : 1) && !passes; ++k) {
        try {
          const auto there = [&](double height) {
            return solved(*rig_, tatbot_session::tool_down_pose(page.base_from_page, at, skin(at) + height, headed(yaw + k * M_PI / 12.0)), seed);
          };
          const Joints over_it = there(standoff), on_it = scans ? over_it : there(0.0);
          passes = scene_->clear(over_it, true) && (scans || scene_->clear(on_it, false));
          if (!passes && why.empty()) why = stands_there(scene_->clear(over_it, true) ? on_it : over_it);
        } catch (const Refused&) {
        }
      }
      if (!passes) throw Refused("the drawing cannot be reached clear of what stands around: " + (why.empty() ? "a place out of reach" : why));
    }
  };
  // Ready with this heading, or Refused: nothing around it, and a way there, before anything moves.
  const auto ready = [&](double yaw) {
    const Pose heading = headed(yaw);
    Stance out;
    out.height_m = height_m;
    try {
      out.q = tatbot_session::solve_over(kin, middle, skin(centre) + height_m, heading, seed, standoff);
    } catch (const std::invalid_argument& no) {
      throw Refused(std::string("over the drawing: ") + no.what());
    }
    out.heading = kin.fk(out.q);
    if (!scene_->clear(out.q, true)) throw Refused("no posture over the drawing is clear of what stands around: " + stands_there(out.q));
    free(yaw);
    over_page(from, out.q, page, 0.5 * standoff);
    return out;
  };

  if (wish.heading_rad) {                             // both ways along its axis, then turned from it as little as will do
    std::vector<double> turns{0.0};
    for (double by = 10.0 * M_PI / 180.0; by <= wish.tolerance_rad + 1e-9; by += 10.0 * M_PI / 180.0) turns.push_back(by), turns.push_back(-by);
    std::string why;
    for (const auto& [ok, spare] : {std::pair<Clear, double>{clear(0.015), tatbot_session::kRollMarginRad}, {clear(0.0), 0.0}, {nullptr, 0.0}})
      for (const double by : turns) {
        const double yaw = *wish.heading_rad + by;
        std::vector<std::pair<double, double>> found;
        for (const double way : {yaw, yaw + M_PI})
          if (const auto room = fits(way, ok); room && *room >= spare) found.push_back({-*room, way});
        std::sort(found.begin(), found.end());        // the one that leaves the last joint more to turn first
        for (const auto& [room, way] : found) {
          try {
            return ready(way);
          } catch (const Refused& no) {
            if (why.empty()) why = no.what();
          }
        }
      }
    const auto deg = [](double rad) { return std::to_string(std::lround(rad * 180.0 / M_PI)); };
    throw Refused("the program's heading of " + deg(*wish.heading_rad) + " deg" +
                  (wish.tolerance_rad > 0 ? ", turned up to " + deg(wish.tolerance_rad) + " deg" : std::string()) + ": " +
                  (why.empty() ? "neither way along it reaches the whole drawing" : why));
  }

  auto options = tatbot_session::PenHeadingOptions::for_model(rig_->model, page.skin ? kLean : 0.0);
  options.prefer = wish.kept ? std::optional(wish.kept->heading) : wish.prefer;
  const auto found = tatbot_session::search_pen_heading_guarded(kin, middle, half / 0.45, standoff, seed, options, scene_->guard(),
      {{0.015, tatbot_session::kRollMarginRad}, {0.0, std::nullopt}}, true);
  if (!found) throw Refused("no posture reaches the whole drawing");
  const double yaw = tatbot_session::heading_yaw(page.base_from_page, *found);
  try {
    return ready(yaw);
  } catch (const Refused&) {                          // something is in the way there: the tool turned, the first that gets there
    for (const double deg : {30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180}) {
      const double turned = yaw + deg * M_PI / 180.0;
      try {
        if (fits(turned, clear(0.0))) return ready(turned);
      } catch (const Refused&) {
      }
    }
    throw;
  }
}

// Up, across and down, whether a limb is known or not. Beside one that nobody had told the session of, the way at the tip's own height
// took the pen 13 mm into it (the fake arm, 2026-12-31): so it goes up as from a limb that the pen stands square on, or as far as the
// arm can. The straight way only where a joint is in the way of that, and never lower than it starts.
static std::vector<Motion> to_rest(const Moves& moves, const Rig& rig, const Joints& from) {
  const double up_m = moves.limb().known() ? 0.0 : over_all_m(-rig.kin->fk(from).block<3, 1>(0, 2));
  std::optional<Refused> why;                         // of the one that asks for the least
  for (const double part : {1.0, 0.5, 0.0}) {
    try {
      return moves.over_the_top(from, rig.model.rest, false, part * up_m);
    } catch (const Refused& no) {
      why = no;
    }
    if (up_m <= 0.0) break;                           // the ceiling is the least there
  }
  try {
    auto way = moves.joints(from, rig.model.rest);
    if (lowest(way) >= way.plan.knots.tip(0, 2) - 0.001 && (!moves.limb().known() || moves.clears(way))) return {std::move(way)};
  } catch (const Refused&) {                          // the one before says more
  }
  throw *why;
}

std::vector<Motion> Moves::clear_view(const Joints& from, const std::function<void(const std::string&)>& say) const {
  if (furthest(from, rig_->model.rest) <= kAtRest) return {};
  try {
    return to_rest(*this, *rig_, from);
  } catch (const Refused& why) {
    say(std::string("the arm stays in the overhead camera's sight: ") + why.what());
    return {};
  }
}

std::optional<std::string> Moves::swing(const Joints& from) const {
  const auto way = through(*rig_, {from, rig_->model.rest}, "landing");
  if (auto why = scene_->refusal(way.plan.knots.q, true)) return why;
  if (!clears(way)) return "the tip may go through the skin";
  const double stands = rig_->kin->fk(from)(2, 3), rests = rig_->kin->fk(rig_->model.rest)(2, 3);
  if (stands < rests - kDip) return "the tip would cross what lies there lower than it rests";
  const Eigen::RowVector2d home = rig_->kin->fk(rig_->model.rest).topRightCorner<2, 1>().transpose();
  double down = 0.0;
  for (const auto& tip : way.plan.knots.tip.rowwise())
    if ((tip.head<2>() - home).norm() > kOverRest) down = std::max(down, stands - tip.z());
  if (down <= kDip) return std::nullopt;
  return "the tip goes " + std::to_string(std::lround(down * 1e3)) + " mm lower than it stands";
}

std::vector<Motion> Moves::home(const Joints& from) const {
  const auto why = swing(from);
  if (!why && (limb_->known() || furthest(from, rig_->model.rest) <= kByRest)) return {};
  try {
    return to_rest(*this, *rig_, from);
  } catch (const Refused& no) {
    if (!why) return {};                              // nothing that anybody told of is in the way of the swing
    throw Refused("no way home is clear: straight there " + *why + "; " + no.what());
  }
}
}  // namespace tatbot::native
