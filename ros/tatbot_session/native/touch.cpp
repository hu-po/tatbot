#include "touch.hpp"
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <tatbot_interfaces/msg/event.hpp>
#include <tatbot_interfaces/msg/safety_state.hpp>
#include "driver_safety.hpp"
#include "machine_link.hpp"
#include "tatbot_motion/clik_native.hpp"
#include "tatbot_motion/plan_native.hpp"
#include "tatbot_session/geometry.hpp"
#include "tatbot_session/journal.hpp"
#include "tatbot_session/page_touch.hpp"

namespace tatbot::native {
namespace fs = std::filesystem;
using Event = tatbot_interfaces::msg::Event;
using Safety = tatbot_interfaces::msg::SafetyState;
using End = Moved::End;

namespace {
constexpr double kClear = 0.040;                      // m over the skin: the landing turns the wrist, and may from here on
constexpr double kNear = 0.020;                       // m: under this it would sweep the needle across the skin
constexpr double kPad = 0.040;                        // m: the thickest gel pad a program may name, so one that it does not name too
constexpr double kUnfelt = 0.006;                     // m: a face may be this far in what the quick way down met before its guard trips
constexpr int kDescends = 7;                          // Draw.action PHASE_TOUCH: a way down that Arm::send lets a guard feel

fs::path cap_file(const std::string& arm) {
  const char* home = std::getenv("HOME");
  if (!home || !*home) throw std::runtime_error("no HOME: cannot tell whether the tool is in a cap");
  return fs::path(home) / ".local/state/tatbot" / ("in-cap-" + arm + ".json");
}

std::string mm(double metres, const char* format = "%.1f") {
  char text[32];
  std::snprintf(text, sizeof text, format, metres * 1e3);
  return text;
}
Eigen::Vector3d point(const Pose& pose) { return pose.topRightCorner<3, 1>(); }
double apart(const Pose& a, const Pose& b) {          // the turn between two poses
  return std::abs(Eigen::AngleAxisd(a.topLeftCorner<3, 3>() * b.topLeftCorner<3, 3>().transpose()).angle());
}

// Send it and say what a touch may go on from: done, or tripped by its own guard.
Moved gone(Arm& arm, const Motion& motion, const Watch& watch, const Stopping& stopping) {
  Live live;
  Moved moved = arm.send(motion, watch, live, stopping);
  switch (moved.end) {
    case End::done: case End::tripped: return moved;
    case End::cancelled: throw Cancelled{};
    case End::latched: throw Latched{moved.why};
    default: throw Refused(motion.what + ": " + moved.why);
  }
}
Moved gone(Arm& arm, const Motion& motion, Guard guard, const Stopping& stopping) {
  Watch watch;
  watch.guard = guard;
  return gone(arm, motion, watch, stopping);
}

double clear_height(const Rig& rig) { return std::max(rig.motion.approach_standoff_m, kClear); }

// Over the skin of this page, at the least.
Over stands(const Page& page, const Eigen::Vector3d& tip) {
  Over here = over(page, tip);
  here.height_m -= unsure_m(page);
  return here;
}
// Beside its print nobody knows the skin: a limb or a large sheet goes on there, higher or lower.
bool beside(const Page& page, const Eigen::Vector3d& tip) {
  const Eigen::Vector3d on = (page.base_from_page.inverse() * tip.homogeneous()).head<3>();
  return ((on.head<2>().cwiseAbs() - 0.5 * page.size_m).array() > kClear).any();
}

// The driver's guard feels nothing for a while after it was armed, and takes what it feels first for the arm alone. That has to be
// over before the tip gets `room_m` further. Why not.
std::optional<std::string> too_quick(const Rig& rig, double speed_m_s, double room_m) {
  const double most = room_m / rig.tip_guard().deaf_s;
  if (speed_m_s <= most) return std::nullopt;
  return "at " + mm(speed_m_s) + " mm/s the tip would be there before the guard feels anything: at most " + mm(most) + " mm/s";
}

void freed(Arm& arm) {                                // after a trip the driver holds the arm
  if (const auto why = arm.unlatch()) throw Latched{"after the touch: " + *why};
}

// The slow way down of a touch: done, or tripped and let go. Whatever else ends it, the arm goes off first.
Moved felt(Arm& arm, const Motion& way, const Watch& watch, const std::string& name, const std::function<void()>& off, const Stopping& stopping) {
  Live live;
  Moved moved = arm.send(way, watch, live, stopping);
  if (moved.end == End::cancelled) throw Cancelled{};
  if (moved.end == End::latched) throw Latched{moved.why};
  if (moved.end != End::done && moved.end != End::tripped) {   // the pictures stopped, or the driver did not answer
    off();
    throw Refused(name + ": " + moved.why);
  }
  if (moved.end == End::tripped) freed(arm);
  return moved;
}

// First contact over the trip, from the force that pressed since: the arm and its tool give a millimetre or two before the
// guard trips. The torques along the tool, tau = J^T f.
std::optional<double> first_contact(const Rig& rig, const Track& track, const Eigen::Vector3d& up, double give_n_m) {
  std::vector<double> heights, forces;
  const auto& arm = rig.model.revolute_indices;
  for (const auto& sample : track) {
    if (sample.effort.size() != sample.q.size() || !sample.q.size()) continue;
    const auto [at, turn, jacobian] = rig.kin->evaluate(sample.q);
    const Eigen::Matrix3Xd moves = jacobian.topRows<3>()(Eigen::all, arm);
    const Eigen::Vector3d force = (moves * moves.transpose() + 1e-9 * Eigen::Matrix3d::Identity()).ldlt().solve(moves * sample.effort(arm));
    heights.push_back(at.dot(up));
    forces.push_back(force.dot(turn.col(2)));
  }
  return tatbot_session::first_contact(Eigen::Map<Eigen::VectorXd>(heights.data(), Eigen::Index(heights.size())),
                                       Eigen::Map<Eigen::VectorXd>(forces.data(), Eigen::Index(forces.size())), give_n_m);
}
}  // namespace

Toucher::Toucher(Arm& arm, const Moves& moves, std::shared_ptr<const Rig> rig) : arm_(arm), moves_(moves), rig_(std::move(rig)) {}

// A way sideways would drag the tip over what it stands on. Off it first: as high as a drawing starts, or 10 mm out along the pen
// where nobody knows the skin.
void Toucher::rise(const Pose& to, const std::optional<Page>& page, const Stopping& stopping) {
  const Pose tip = arm_.tip();
  const Eigen::Vector3d pen = tip.block<3, 1>(0, 2), way = point(to) - point(tip);
  if ((way - way.dot(pen) * pen).norm() < 0.002 || near_rest(arm_, *rig_)) return;
  std::optional<Motion> up;
  if (page && !beside(*page, point(tip))) {
    up = moves_.off(arm_.measured(), *page);
  } else {
    try {
      up = moves_.lift(arm_.measured(), -pen, 0.010);
    } catch (const Refused&) {                        // something hangs over it, and nobody says that it stands on anything
    }
  }
  if (up) gone(arm_, *up, Guard::none, stopping);
}

Touched Toucher::down(const Pose& start, const Eigen::Vector3d& direction, Guard guard, double most_m, double slow_m_s,
                      double expected_m, Run& run, const Stopping& stopping) {
  const YAML::Node motion = YAML::Load(rig_->motion_yaml), touch = motion["touch"], probe = motion["probe"];
  const bool ball = guard == Guard::probe;
  Touched out;
  out.speed_m_s = slow_m_s > 0.0 ? slow_m_s : ball ? probe["slow_m_s"].as<double>() : touch["slow_m_s"].as<double>();
  const double furthest = touch["max_travel_m"].as<double>();
  if (most_m > furthest) throw Refused("a touch goes at most " + mm(furthest) + " mm (motion.yaml touch.max_travel_m), not " + mm(most_m) + ": start nearer");
  out.travel_m = most_m > 0.0 ? most_m : furthest;
  if (!ball && expected_m > out.travel_m)             // all of the way would be fast, with the guard off
    throw Refused("the touch ends " + mm(out.travel_m) + " mm from its start, before the " + mm(expected_m) + " mm where it expects something: start nearer");
  if (!ball)                                          // nobody says where it is: then the depth bound is all the room there is
    if (const auto why = too_quick(*rig_, out.speed_m_s, expected_m > 0.0 ? std::min(expected_m, touch["slow_above_m"].as<double>())
                                                                          : rig_->motion.max_depth_below_surface_m)) throw Refused(*why);
  if (ball) {                                         // the stylus breaks past 2 mm along it, 4 mm across
    if (const double most = std::max(probe["slow_m_s"].as<double>(), probe["search_m_s"].as<double>(0.0)); out.speed_m_s > most + 1e-6)
      throw Refused("the probe is touched at " + mm(most) + " mm/s at most (motion.yaml probe), not at " + mm(out.speed_m_s));
    if (!(expected_m > 0.0)) throw Refused("a probe touch needs to know where the ball is (prior_distance_m)");
    out.travel_m = std::min(out.travel_m, tatbot_motion::probe_travel_m_impl(direction, expected_m, probe["axial_cap_m"].as<double>(),
                                                                             probe["lateral_cap_m"].as<double>()));
  }
  std::vector<Motion> there;
  const Moves moves = ball ? moves_.at_probe() : moves_;
  if (ball) there = moves.past_station(arm_.measured(), start);
  else if (const Pose tip = arm_.tip(); (point(tip) - point(start)).norm() > 0.001 || apart(tip, start) > 0.02)
    rise(start, std::nullopt, stopping), there.push_back(moves_.travel(arm_.measured(), start));
  there = clear_of_limb(moves, std::move(there), ball);
  for (const auto& way : there)
    if (!gone(arm_, way, ball ? guard : Guard::none, stopping).ok()) {
      freed(arm_);
      throw Refused("touched before the slow way down");
    }
  const auto ways = moves_.descend(arm_.measured(), start, direction, out.travel_m, out.speed_m_s, expected_m);
  const Motion* way = ways.fast ? &*ways.fast : &ways.slow;
  Moved moved = gone(arm_, *way, way == &ways.slow || ball ? guard : Guard::none, stopping);
  if (way != &ways.slow && moved.ok()) way = &ways.slow, moved = gone(arm_, *way, guard, stopping);
  out.tripped = moved.end == End::tripped;
  out.q = moved.q;
  out.contact = rig_->kin->fk(moved.q);
  out.travel_m = (point(out.contact) - point(start)).dot(direction);
  out.phase = int(way->plan.phase[moved.knot]);
  out.track = std::move(moved.track);
  if (out.tripped) {
    freed(arm_);
    run.event(Event::KIND_TOUCH, "touched after " + mm(out.travel_m) + " mm at (" + mm(out.contact(0, 3)) + " " + mm(out.contact(1, 3)) +
                                     " " + mm(out.contact(2, 3), "%.2f") + ") mm");
  }
  if (!ball) return out;
  // Back out the way the tip came, also when it met nothing: a contact too light to trip blocked every later touch once.
  gone(arm_, moves_.lift(arm_.measured(), -direction, probe["back_off_m"].as<double>(), {}, false), Guard::none, stopping);
  out.backed_off = -direction * probe["back_off_m"].as<double>();
  for (int k = 0; k < 3; ++k) {
    const double until = arm_.now() + 2.0;
    while (arm_.status().probe_triggered && arm_.now() < until && !stopping()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    if (!arm_.status().probe_triggered) return out;
    if (stopping()) throw Cancelled{};
  }
  throw Refused("the probe still reads triggered after the way back");
}

// From a limb's side the direct way once took the pen 36 mm into the limb, and from rest 22 mm into a head that was not set up yet
// (the fake arm, 2026-12-31). Where only stickers show that one lies there, whoever asks says where its skin is, and calibration
// (`planned`) has looked at its way itself.
std::vector<Motion> Toucher::clear_of_limb(const Moves& moves, std::vector<Motion> ways, bool planned) const {
  const bool known = moves.limb().known();
  if ((planned && !known) || ways.empty() || std::all_of(ways.begin(), ways.end(), [&](const Motion& way) { return moves.clears(way, !known); })) return ways;
  const auto &first = ways.front().plan.knots.q, &last = ways.back().plan.knots.q;
  try {
    return moves.over_the_top(first.row(0).transpose(), last.bottomRows(1).transpose(), !known);
  } catch (const Refused& no) {
    throw Refused(std::string("the tip may go into skin that nobody measured: ") + no.what() + ". Else go to a place higher than that" +
                  (known ? ", or land first (`tatbot ros decide land`)" : ""));
  }
}

Joints Toucher::go(const Pose& target, Guard guard, bool view, const std::optional<Page>& page, const Stopping& stopping) {
  const Moves moves = guard == Guard::probe ? moves_.at_probe() : moves_;
  const Pose tip = arm_.tip();
  std::vector<Motion> ways;
  const bool there = (point(tip) - point(target)).norm() < 1e-4 && apart(tip, target) < 1e-3;
  if (view && !there) {                               // a stroke that was cancelled leaves the pen where it was
    if (page ? !beside(*page, point(tip)) : moves.limb().known()) rise(target, page, stopping);
    ways.push_back(moves.view(arm_.measured(), target));
  } else if (guard == Guard::probe && !there) {
    ways = moves.past_station(arm_.measured(), target);
  } else if (!there) {
    rise(target, page, stopping);
    try {
      ways.push_back(moves_.travel(arm_.measured(), target));
    } catch (const Refused&) {                        // a joint at its limit: a joint move, if we know what it passes over
      if (!page) throw;
      auto way = moves_.view(arm_.measured(), target);
      for (const auto& at : way.plan.knots.tip.rowwise())
        if (over(*page, at.transpose()).height_m < 0.5 * rig_->motion.approach_standoff_m + unsure_m(*page)) throw;
      ways.push_back(std::move(way));
    }
  }
  ways = clear_of_limb(moves, std::move(ways), view || guard == Guard::probe);
  for (const auto& way : ways)
    if (!gone(arm_, way, guard, stopping).ok()) {
      freed(arm_);
      throw Refused("touched on the way");
    }
  if (const auto held = arm_.status().text; ways.empty() && !held.empty()) throw Refused(held);   // no send() has looked
  return arm_.measured();
}

std::vector<Touched> Toucher::page_points(const Page& page, const Rows& points_xy, const Pose& heading, Run& run,
                                          const Stopping& stopping, const Known& known) {
  const YAML::Node touch = YAML::Load(rig_->motion_yaml)["touch"];
  const auto number = [&](const char* key, double otherwise) { return touch[key].as<double>(otherwise); };
  const tatbot_session::TouchPolicy policy{number("start_above_m", 0.010), number("known_above_m", 0.004), number("confirm_back_m", 0.003),
      number("confirm_turn_deg", 20.0), number("known_band_m", 0.003), number("confirm_tol_m", 0.0025), touch["confirm_trips"].as<int>(6)};
  // From one point to the next the page may lean. The way there is unguarded, and a touch that starts inside the paper reads it
  // too deep: so the first one there starts 3 mm over the highest paper that would still be believed.
  auto onward = policy;
  onward.known_above = std::max(policy.known_above, policy.known_band + policy.confirm_back);
  const bool face = !rig_->wrist_gauge;               // a wide face on compliant skin: lower starts, a faster way down
  const double slow = face ? number("face_slow_m_s", 0.001) : number("slow_m_s", 0.0002);
  const double most = number("max_travel_m", 0.025), lift = number("lift_m", 0.020);
  std::optional<double> level = known.height_m;       // where the paper trips the guard over this page, once known
  std::vector<double> met = known.met;
  std::vector<Touched> out;
  const Eigen::Vector3d up = page.base_from_page.block<3, 1>(0, 2);
  const auto high = [&] { return (point(arm_.tip()) - point(page.base_from_page)).dot(up); };
  const auto off_it = [&] { gone(arm_, moves_.lift(arm_.measured(), up, lift), Guard::none, stopping); };
  const auto stands = [&](const Pose& at) { return (point(arm_.tip()) - point(at)).norm() < 0.001 && apart(arm_.tip(), at) < 0.02; };
  const bool strange = face && !known.above_m;        // nobody touched this page yet
  const double first_m = number("face_start_above_m", policy.start_above), hover_m = high();

  const auto hang_over = [&](const Eigen::Vector2d& xy, double to_m) {
    if (hover_m - high() > 0.001) gone(arm_, moves_.lift(arm_.measured(), up, hover_m - high()), Guard::none, stopping);
    const Pose over_it = tatbot_session::tool_down_pose(page.base_from_page, xy, std::max(hover_m, to_m), heading);
    if (!stands(over_it)) gone(arm_, moves_.travel(arm_.measured(), over_it), Guard::none, stopping);
  };
  // Then something may lie on it that nobody told of. The first way down at a point is under the guard from as high as the lens was
  // put, and so slow that the guard feels before the thickest gel pad could be there. Cameras read skin too high, never `first_m`
  // too low: what stands higher is not the skin. Answers a trip that may be it; the arm still stands on it.
  const auto come_down = [&](const std::string& name, double to_m, const std::function<std::optional<bool>()>& skin) -> std::optional<Moved> {
    Watch watch = known.watch;
    watch.guard = Guard::tip_lag;
    double room = high() - kPad - unsure_m(page);
    std::optional<double> last;
    for (int tries = 1; high() - to_m > 1e-4; ++tries) {
      const double speed = std::clamp(room / rig_->tip_guard().deaf_s, slow, std::max(slow, number("fast_m_s", 0.010)));
      Motion way = moves_.lift(arm_.measured(), -up, high() - to_m, speed);
      way.what = "way down", way.plan.phase.setConstant(kDescends);
      Moved moved = felt(arm_, way, watch, name, off_it, stopping);
      if (moved.end == End::done) return std::nullopt;
      const auto shows = skin();
      const double at = high();
      // Something solid trips twice at one height. A joint's friction does not: it goes with the joint's speed, and the next way is
      // slower (the real arm, 2026-12-31: up to 3 N in the air at 5.5 mm/s, 0.2 N at 1.7).
      const bool again = last && std::abs(at - *last) <= policy.confirm_tol;
      if (at <= first_m && shows.value_or(again)) return moved;
      if (at > first_m && again) {
        off_it();
        throw Refused(name + " was stopped twice " + mm(at) + " mm over where the " + (known.pad_m > 0.0 ? "gel pad's top" : "skin") +
                      (known.met.empty() ? " should be" : " was last touched") + ". Look under the probe. Something lies there, " +
                      (known.pad_m > 0.0 ? "a thicker gel pad than the program names" : "a gel pad that the program does not name") +
                      "? Take it away, or prepare the scan again with it. Nothing lies there? Then the arm felt itself in the air: scan again");
      }
      if (tries == policy.confirm_trips) {
        off_it();
        throw Refused(name + ": the guard is tripping in the air, " + std::to_string(tries) + " times on the way down to it");
      }
      run.event(Event::KIND_TOUCH, name + ": a trip " + mm(at) + " mm over the page as told" + (shows == false ? ", in the air" : "") + "; again, slower");
      off_it();                                       // all the way: a guard that listens in something soft lets the lens go on into it
      last = at, room = policy.confirm_back;
    }
    return std::nullopt;
  };

  for (Eigen::Index i = 0; i < points_xy.rows(); ++i) {
    const Eigen::Vector2d xy = points_xy.row(i).head<2>();
    const std::string name = "touch " + std::to_string(i);
    tatbot_session::ContactEvidence evidence;
    bool tells = bool(known.skin);                    // does the picture tell skin from air at this point?
    const auto skin = [&] { return tells ? known.skin(arm_.now()) : std::nullopt; };
    for (bool found = false, comes = strange || known.pad_m > 0.0; !found; comes = false) {   // a pad may be another one by now
      if (stopping()) throw Cancelled{};
      if (const auto off = moves_.off(arm_.measured(), page)) gone(arm_, *off, Guard::none, stopping);
      auto trips = evidence.trips;
      trips.insert(trips.end(), evidence.air.begin(), evidence.air.end());
      const auto from = face ? std::optional(tatbot_session::face_start(known.above_m, first_m, number("face_next_above_m", 0.005), met))
                             : std::nullopt;
      auto start = (met.empty() ? policy : onward).start(trips, int(evidence.seen.size()), level, from);
      const double there_m = !trips.empty() ? *std::min_element(trips.begin(), trips.end()) : level ? *level   // where it meets something
                             : !met.empty() ? *std::max_element(met.begin(), met.end()) : 0.0;
      if (const auto quick = too_quick(*rig_, slow, std::min(start.above - there_m, number("slow_above_m", 0.010)))) throw Refused(name + ": " + *quick);
      if (comes) hang_over(xy, start.above);
      // Only if it shows air now, with the lens in the air here: gel that stays on the lens looks like skin wherever it goes.
      if (tells) tells = known.skin(arm_.now()) == false;
      std::optional<Moved> moved;
      if (comes) moved = come_down(name, start.above, skin);
      // A guard armed on the skin takes it for the air, and trips twice as deep. So the slow way down starts higher after the quick
      // one, and for a face after a trip, unless the picture shows that nothing touches the lens yet.
      if (!moved && (comes ? skin().value_or(true) : face && !tells && !evidence.seen.empty())) {
        for (const double at : trips)                 // soft flesh: each way down from the lowest trip would start deeper in it
          if (at - there_m <= kUnfelt) start.above = std::max(start.above, at + policy.confirm_back);
        start.above += kUnfelt;
      }
      if (!moved) {
        // Each further way down turns the tool: a joint's own friction trips at one pose, the paper at any.
        std::optional<Motion> there;
        std::optional<Moves::Down> down;
        std::string why;
        for (const double turn : start.turns) {
          try {
            Pose over_it = tatbot_session::tool_down_pose(page.base_from_page, xy, start.above, heading);
            over_it.topLeftCorner<3, 3>() *= Eigen::AngleAxisd(turn, Eigen::Vector3d::UnitZ()).toRotationMatrix();
            there.reset();
            if (!stands(over_it)) there = moves_.travel(arm_.measured(), over_it);
            down = moves_.descend(there ? Joints(there->plan.knots.q.bottomRows(1).transpose()) : arm_.measured(), over_it, -up,
                                  tatbot_session::touch_travel(most, start.above, known.pad_m, met), slow, start.above - std::max(0.0, there_m));
            break;
          } catch (const Refused& no) {
            if (why.empty()) why = no.what();
          }
        }
        if (!down) throw Refused(name + ": " + why);
        if (there) gone(arm_, *there, Guard::none, stopping);
        if (down->fast) gone(arm_, *down->fast, Guard::none, stopping);
        Watch watch = known.watch;
        watch.guard = Guard::tip_lag;
        moved = felt(arm_, down->slow, watch, name, off_it, stopping);
      }
      Touched here;
      here.tripped = moved->end == End::tripped;
      here.q = moved->q;
      here.contact = rig_->kin->fk(moved->q);
      here.travel_m = start.above - (point(here.contact) - point(page.base_from_page)).dot(up);
      here.phase = kDescends;
      here.speed_m_s = slow;
      here.track = std::move(moved->track);
      const auto shows = here.tripped ? skin() : std::nullopt;   // the arm still stands on it
      off_it();
      if (!here.tripped && known.pad_m > 0.0)
        throw Refused(name + " did not meet the " + mm(known.pad_m, "%.0f") + " mm gel pad where its top should be, down to " + mm(here.travel_m - start.above) +
                      " mm under it: lay it on the skin under the probe, or prepare the scan again with the pad that is there");
      if (!here.tripped) throw Refused(name + " met nothing down to " + mm(here.travel_m - start.above) + " mm under the page as it was told");

      const auto height = [&](const Pose& at) { return (point(at) - point(page.base_from_page)).dot(up); };
      evidence.add(height(here.contact), shows);
      const auto verdict = evidence.judge(policy, level, known.skin ? std::optional(met) : std::nullopt);
      evidence.trips = verdict.trips;
      std::string heights;
      for (const double h : evidence.seen) heights += (heights.empty() ? "" : ", ") + mm(h, "%+.2f");
      if (verdict.lost) level.reset();                // not where the last touches found it
      if (verdict.level) {
        level = verdict.level;
        here.contact.topRightCorner<3, 1>() += (*level - evidence.seen.back()) * up;   // the turns' own offsets cancel in the mean
        std::string text;
        if (!face)                                    // a probe's presses are measured from its trips
          if (const auto first = first_contact(*rig_, here.track, up, number("give_n_m", 1500.0));
              first && *first >= -0.001 && *first <= number("first_contact_max_m", 0.005)) {
            here.contact.topRightCorner<3, 1>() += *first * up;
            text = ", first contact " + mm(*first, "%+.2f") + " mm over the trip";
          }
        run.event(Event::KIND_TOUCH, name + ": trips at " + heights + " mm over the page as told" + text);
        met.push_back(*level);
        out.push_back(std::move(here));
        found = true;
      } else if (verdict.refused) {
        throw Refused(name + ": no paper in " + std::to_string(evidence.seen.size()) + " trips (" + heights +
                      " mm over the page as told): the guard is tripping in the air, or the paper leans more than it was told to");
      } else {
        run.event(Event::KIND_TOUCH, name + ": trips at " + heights + " mm over the page as told" +
                                         (verdict.counted ? "" : ", the last in the air") + "; again");
      }
    }
  }
  return out;
}

bool near_rest(const Arm& arm, const Rig& rig) {
  return (arm.measured() - rig.model.rest)(rig.model.revolute_indices).cwiseAbs().maxCoeff() <= 0.2;
}

namespace {
struct NeedleHeld { std::string why; };               // it does not come out: turning the wrist now would tear

// Off the skin, to where the driver's own swing to rest is clear of the palette and the room.
std::optional<std::string> way_home(Arm& arm, const Moves& moves) {
  for (const auto& way : moves.home(arm.measured())) {
    Live live;
    const Moved moved = arm.send(way, {}, live, [] { return false; });
    if (!moved.ok()) return "the way home: " + moved.why;
  }
  return std::nullopt;
}
}  // namespace

Lander::Lander(Arm& arm, const Moves& moves, std::shared_ptr<tatbot_session::MachineLink> machine, std::shared_ptr<const Rig> rig)
    : arm_(arm), moves_(moves), machine_(std::move(machine)), rig_(std::move(rig)) {}

// Why the arm must hold where it is, or nullopt: it is clear of the skin.
std::optional<std::string> Lander::clear(const std::optional<Page>& known, bool snagged, Run* run) {
  if (arm_.status().latched)
    if (const auto why = arm_.unlatch()) {
      if (snagged) throw NeedleHeld{*why};
      return *why;
    }
  const auto held_fast = [](const std::string& why) { return NeedleHeld{"the needle is held (" + why + "): free it, then `tatbot ros decide land`"}; };
  const auto fly = [&](const Motion& way) {           // nobody stops a way off the skin but the driver
    Live live;
    Watch watch;
    watch.guard = snagged ? Guard::snag : Guard::none;
    const Moved moved = arm_.send(way, watch, live, [] { return false; });
    if (moved.end == End::latched && arm_.status().reason == Safety::LATCH_GUARD_SNAG) throw held_fast(moved.why);
    return moved;
  };
  const auto pen = [&] { return Eigen::Vector3d(-arm_.tip().block<3, 1>(0, 2)); };
  if (snagged) {                                      // out along the needle first: a lift along the skin's normal would tear
    try {
      if (const Moved out = fly(moves_.lift(arm_.measured(), pen(), 0.010, {}, false)); !out.ok()) throw held_fast(out.why);
    } catch (const Refused& no) {
      throw held_fast(no.what());
    }
  }
  const double clear_m = clear_height(*rig_);
  const Page* page = known && !beside(*known, point(arm_.tip())) ? &*known : nullptr;
  const auto over_it = [&] { return stands(*page, point(arm_.tip())); };
  if (page ? over_it().height_m >= clear_m : near_rest(arm_, *rig_)) return std::nullopt;

  const Eigen::Vector3d from = point(arm_.tip());
  const double want = page ? clear_m - over_it().height_m
                           : YAML::Load(rig_->motion_yaml)["approach"]["withdraw_m"].as<double>(0.030);
  const auto gained = [&] {                           // of what it wants
    return page ? want - (clear_m - over_it().height_m) : (point(arm_.tip()) - from).norm();
  };
  std::vector<std::pair<Eigen::Vector3d, double>> tries;
  for (const double part : {1.0, 0.5}) {
    if (page) tries.emplace_back(over_it().up, part * want);
    tries.emplace_back(pen(), part * want);
  }
  std::string why;
  bool normal = false;
  for (const auto& [way, metres] : tries) {
    std::optional<Motion> lift;
    try {
      lift = moves_.lift(arm_.measured(), way, metres);
    } catch (const Refused& no) {
      if (why.empty()) why = no.what();
      continue;
    }
    const Moved moved = fly(*lift);
    if (moved.end == End::latched) return "the lift: " + moved.why;
    if (moved.ok()) normal = page && way == tries.front().first;
    else why = moved.why;
    break;
  }
  for (int k = 0; k < 10 && gained() < want - 0.0005; ++k) {   // what is left, in small steps along the pen
    try {
      const Moved moved = fly(moves_.lift(arm_.measured(), pen(), 0.005));
      if (moved.end == End::latched) return "the lift: " + moved.why;
      if (!moved.ok()) break;
    } catch (const Refused& no) {
      if (why.empty()) why = no.what();
      break;
    }
  }
  if (run)
    run->event(Event::KIND_DECISION, "lifted " + mm(gained()) + " mm along " + (normal ? "the skin's normal" : "the pen") + " before landing");
  if (page ? over_it().height_m < kNear : gained() < want - 0.0005)
    return "it could not lift off the skin (" + why + ")";
  return std::nullopt;
}

std::optional<std::string> Lander::land(const std::optional<Page>& page, bool clear_of_skin, bool asked, std::optional<Held>& held, Run* run) {
  if (machine_) machine_->set(false);
  if (const auto cap = InCap::read(rig_->arm)) {      // for everybody, whoever asks and whatever he checked
    boost::system::error_code torn;                   // a file that says nothing readable counts as a cap too
    const auto dip = boost::json::parse(*cap, torn);
    const auto said = [&](const char* key) {
      const auto* text = !torn && dip.is_object() ? dip.as_object().if_contains(key) : nullptr;
      return text && text->is_string() ? std::string(text->as_string()) : std::string();
    };
    const auto slot = said("slot"), dipped = said("run");
    return "the tool may be in " + (slot.empty() ? "a cap" : "the cap " + slot) + ": `tatbot ros draw <program> --resume " +
           (dipped.empty() ? "<run>" : dipped) + "` takes it out. Or take the cap from under it by hand, on the ros node remove "
           "~/.local/state/tatbot/in-cap-" + rig_->arm + ".json, then `tatbot ros decide land`";
  }
  static constexpr const char* kRestart = ". If it stays so, `tatbot ros up --hold` starts the stack again; then `tatbot ros decide land`";
  if (const auto why = arm_.safety()->silent()) return *why + kRestart;
  const auto status = arm_.status();
  if (status.controller_error) return "the controller reports an error: `tatbot ros up` starts the stack again and lands the arm";
  if (!status.estop_ok) return "the e-stop is pressed or silent: release it, then `tatbot ros decide land`";

  bool snagged = held && held->snagged, stands_there = false, off = false, needle_held = false;
  std::string why;
  std::optional<std::string> runs;                    // why the machine may still do so
  // His second word is for what he heard after the first: that the lift failed, or that the machine may run.
  const auto second_word = [&] { return asked && held && held->told && stands_there && (!runs || held->runs); };
  try {
    snagged |= status.latched && status.reason == Safety::LATCH_GUARD_SNAG;
    if (held && held->q.size())
      stands_there = (arm_.measured() - held->q)(rig_->model.revolute_indices).cwiseAbs().maxCoeff() <= 0.01;
    // Who checked the way did so for a free arm: not for one that latched since, or that a landing left on the skin.
    if (status.landed || (!status.latched && !snagged && (stands_there ? held->off : clear_of_skin))) off = true;
    else why = clear(page, snagged, run).value_or(""), off = why.empty();
  } catch (const NeedleHeld& needle) {
    why = needle.why, needle_held = true;
  } catch (const std::exception& error) {             // no way off could be planned, or nobody hears the joints
    why = error.what();
  }
  // Asked after the lift: no needle waits in the skin for that answer.
  if (machine_ && !status.landed) runs = machine_->may_run(rig_->confirm_s());
  // His second word stands for the lift that failed, not for a swing through the limb: from there the arm takes the same way home.
  const bool from_the_skin = !off && !needle_held && second_word();
  if (from_the_skin || (off && !status.landed && (!runs || second_word()))) try {
    why = way_home(arm_, moves_).value_or("");
  } catch (const std::exception& error) {
    why = error.what();
  }
  if (from_the_skin && !moves_.limb().known()) why.clear();   // nothing lies there that the driver's own swing could go through
  // A second word is for a lift that failed, or a machine that may run: he has looked at the needle. A held needle still tears,
  // and off the skin the arm can wait where it is until its way home is free.
  const bool by_word = !needle_held && (why.empty() ? runs.has_value() : !off), told = held && held->told && stands_there;
  const bool through_the_limb = from_the_skin && !why.empty();
  if ((!why.empty() || runs) && (through_the_limb || !(by_word && second_word()))) {
    arm_.hold();
    held = Held{{}, snagged && !off, by_word && (asked || told), off, runs && (asked || (told && held->runs))};
    try {
      held->q = arm_.measured();
    } catch (const std::exception&) {                 // then no second word lands it: nobody knows where it stands
    }
    if (runs) why += (why.empty() ? "" : "; and ") + *runs + ": cut its power";
    why += ". The arm holds there and does not land, because the landing swings the arm and turns the wrist";
    if (!held->q.size()) return why + kRestart;       // nobody knows where it stands, so no word of his lands it
    if (off && by_word)
      return why + ". The tip is off the skin: " + (held->told ? "a second `tatbot ros decide land` lands" : "`tatbot ros decide land`, said twice, lands it") +
             " from there, whatever the switch says";
    if (off) {
      const Eigen::Vector3d at = point(rig_->kin->fk(held->q)), rest = point(rig_->kin->fk(rig_->model.rest));
      char ways[320];
      std::snprintf(ways, sizeof ways, ". The tip is off the skin, at %.3f %.3f %.3f: clear the way, or take it round by free places, up first and the "
                    "last above its rest at %.3f %.3f, each with `tatbot ros touch --move --start X Y Z --rpy 3.14 0 0`. Then `tatbot ros decide land`",
                    at.x(), at.y(), at.z(), rest.x(), rest.y());
      return why + ways;
    }
    if (!held->told) return by_word ? why + ". `tatbot ros decide land` tries the lift again" : why;
    try {                                             // what his second word does from here
      moves_.home(held->q);
    } catch (const Refused& no) {
      if (!through_the_limb) why += std::string(". From there ") + no.what();
      if (moves_.limb().known()) return why;          // which says how to free it
    }
    return why + ". Look at the needle: a second `tatbot ros decide land` lands from there";
  }
  if (const auto no = arm_.land()) return no;
  held.reset();
  return std::nullopt;
}

std::optional<std::string> InCap::read(const std::string& arm) {
  try {
    const auto path = cap_file(arm);
    if (!fs::exists(path)) return std::nullopt;
    return tatbot_session::read_file(path);
  } catch (const std::exception&) {                   // nobody can tell: it counts as a tool in a cap
    return "";
  }
}
void InCap::write(const std::string& arm, const std::string& json) {
  const auto path = cap_file(arm);
  fs::create_directories(path.parent_path());
  tatbot_session::replace_file(path, json);
}
void InCap::clear(const std::string& arm) { fs::remove(cap_file(arm)); }
std::string InCap::path(const std::string& arm) { return cap_file(arm).string(); }
}  // namespace tatbot::native
