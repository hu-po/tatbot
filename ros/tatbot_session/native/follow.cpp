#include "follow.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>
#include <thread>
#include <boost/json.hpp>
#include <Eigen/Geometry>
#include <tatbot_interfaces/msg/event.hpp>
#include "drift.hpp"
#include "sha256.hpp"
#include "tatbot_motion/clik_native.hpp"
#include "tatbot_motion/surface_native.hpp"

namespace tatbot::native {
namespace json = boost::json;
using Event = tatbot_interfaces::msg::Event;
using Eigen::Vector2d, Eigen::Vector3d, Eigen::Matrix3d;
using Kind = Stop::Kind;
using Verdict = Seen::Verdict;

namespace {
constexpr auto kCamera = wrist::Role::wrist_1;
constexpr double kRest = 0.2;                         // s: the arm still rings when a way has ended
constexpr double kLies = 0.002, kLiesTurned = 0.035;  // m, rad: pictures of a sheet that lies still agree within these
constexpr double kOld = 10.0;                         // s: what was read so long ago says nothing about now
constexpr double kStands = 15.0;                      // s: the overhead's alarm counts from then on. One cleared by itself after 10
constexpr double kThere = 0.005;                      // m: a wrist picture alone is off by up to this much of a sheet that lies as it did
constexpr double kBelieved = 0.0003;                  // m: a stroke that rides so much too high still draws, by one picture's word
constexpr double kMisread = 0.010, kMisreadTurn = 0.14;   // m, rad: a little more than any was: 8.4 mm and 6 degrees, 31 December
constexpr double kFar = 0.020;                        // m: no wrist reading of a still sheet was ever this far off
constexpr double kFresh = 1.0;                        // s: the overhead looks three times a second. Older, it saw the sheet lie lower
constexpr double kAsked = 2.0;                        // s: so long it is waited for, when the two cameras contradict each other
constexpr double kLately = 5.0;                       // s: with the way to a stroke in it, where the tool leans, and errs, less or more
constexpr double kAlone = 0.5;                        // s: older the wrist camera's last word is only when a picture is late or missing (0.40
                                                      // as the next came, all but 3 in 1000 of a night), and the overhead's counts by itself
constexpr double kSilent = 2.5;                       // s: older the wrist camera's newest picture never was in a night of ten hours (1.66)
constexpr double kDeep = 1.0;                         // s: the arm is up from the depth bound within that
constexpr double kTold = 0.45;                        // s: the drift was tuned on two pictures a second
constexpr double kAhead = 1.0;                        // s: so far on is the pen until the arm has heard the next reading
constexpr int kDraw = 5;                              // Draw.action PHASE_DRAW

std::string mm(double metres) {
  char out[24];
  std::snprintf(out, sizeof out, "%.1f mm", metres * 1e3);
  return out;
}
std::string deg(double rad) {
  char out[24];
  std::snprintf(out, sizeof out, "%.0f deg", rad * 180.0 / M_PI);
  return out;
}
Vector2d put(const Matrix3d& page_from_design, const Vector2d& point) { return (page_from_design * point.homogeneous()).head<2>(); }
double yaw(const Matrix3d& move) { return std::atan2(move(1, 0), move(0, 0)); }

// A place of the page, on the skin as it was fitted. Base frame.
Vector3d on_fit(const Page& page, const Vector2d& xy) {
  if (!page.skin) return (page.base_from_page * Eigen::Vector4d(xy.x(), xy.y(), 0.0, 1.0)).head<3>();
  const double z = tatbot_motion::heightfield_eval_grad(page.skin->field.extent, page.skin->field.coeffs, xy.transpose()).first[0];
  return (page.skin->base * Eigen::Vector4d(xy.x(), xy.y(), z, 1.0)).head<3>();
}

// How the skin lies now. The sheet took the whole fitted curve with it: a limb pushed aside brings its crown under a pen that was
// at its side, although its stickers rose nowhere, and a sheet that leans is higher at one end.
struct Lie {
  Pose back = Pose::Identity();                       // base: from where it lies to where it was fitted
  double more_m = 0.0;                                // and so much over that, by the camera that reads it
  double at = 0.0;                                    // mid exposure
  double over_fit(const Page& page, const Vector3d& at) const {   // how much higher than the fit it stands there
    return over(page, at).height_m - over(page, (back * at.homogeneous()).head<3>()).height_m + more_m;
  }
};
Lie carried(const Seen& seen) { return {seen.move.inverse(), 0.0, seen.taken_at}; }

// How far is too far. The rig's documents have the program's pace on them already; stack.yaml itself has not all of these.
struct Limits {
  double slid_m, rose_m, turned_rad;                                          // the sheet, since the set-up
  double over_m, under_m, tilt_rad, band_m;                                   // the skin against the fit
  double unread_s;                                                            // wrist pictures that show neither sheet nor skin
  int off_the_fit;                                                            // wrist pictures in a row, of five a second
  explicit Limits(const Rig& rig)
      : slid_m(setting(rig.stack, {"page", "track", "stop_m"}, 0.005)),
        rose_m(setting(rig.stack, {"page", "track", "rise_stop_m"}, 0.004)),
        turned_rad(setting(rig.stack, {"page", "track", "turn_stop_deg"}, 5.0) * M_PI / 180.0),
        over_m(setting(rig.stack, {"page", "surface", "rigid", "skin_stop_m"}, 0.0025)),
        under_m(setting(rig.stack, {"page", "surface", "rigid", "skin_stop_under_m"}, 0.005)),
        tilt_rad(setting(rig.stack, {"page", "surface", "rigid", "skin_stop_deg"}, 20.0) * M_PI / 180.0),
        band_m(setting(rig.stack, {"page", "surface", "rigid", "skin_follow_m"}, 0.0)),
        unread_s(setting(rig.stack, {"page", "track", "unread_stop_s"}, 1.3)),
        off_the_fit(setting(rig.stack, {"page", "surface", "rigid", "skin_stop_frames"}, 1)) {}
};

struct Reading {                                      // one picture, or that none came
  bool came = false;                                  // the wrist camera's. Else what the overhead says stands in `sheet`, if anything
  double at = 0.0, until = 0.0;                       // mid exposure, or now; its end
  Vector2d pen{0, 0};                                 // the tip, page metres
  Vector3d foot{0, 0, 0};                             // base: the fit under it
  double high_m = 0.0;                                // and how high it stood over the fit
  Seen sheet;
  Seen close;                                         // the same, for how high it stands: no old word of the overhead in it
  std::optional<Both> both;                           // what each camera says by itself, where both can
  bool stayed = false;                                // a wrist camera caught misreading sees it move, and from above it lies as it did
  Vector3d wrist_off{0, 0, 0};                        // the wrist camera's own error under the pen, taken off: page axes
  std::optional<Gap> skin;                            // under the pen. none: not read, or beyond the part that was measured
  Lie lies;                                           // with `skin`: how all of it lies
  bool holds() const { return came && sheet.verdict != Verdict::too_few; }   // two stickers at least, or one that is gone
  bool levels() const { return holds() && sheet.stickers >= 2; }             // they say how high it stands, too
  bool torn() const { return both && both->apart(); } // the two cameras contradict each other
};
}  // namespace

struct Follower::Impl {
  const Arm& arm; Sheet& sheet; const Skinner& skinner; const Eyes& eyes; std::shared_ptr<const Rig> rig;
  const bool on_stickers;                             // else nobody can follow it
  const Limits limits;

  // Since the last set-up.
  mutable std::mutex mutex;                           // the filter and what now() takes from the thread
  Drift drift;                                        // where the sheet went
  std::vector<Lie> lay;                               // how the skin lay, by the readings of the newest second
  double stands_m = 0.0;                              // the skin over the fit when it was last seen, by whoever saw it highest
  bool followed = false;                              // in this stroke
  bool torn = false;                                  // the two cameras contradict each other: nobody knows where to draw next
  double overhead_at = -INFINITY;                     // when it last saw two stickers
  double glanced = -INFINITY;                         // its newest picture that was looked at
  std::vector<Seen> above;                            // its own newest three
  std::map<double, double> for_moving;                // what its pictures of the last 5 s say. One alone is off by half a millimetre
  double came = -INFINITY;                            // the wrist camera's newest picture, whatever is in it. All mid exposure
  double held = -INFINITY, leveled = -INFINITY;       // its newest that said where the sheet lies, and how high the skin stands
  double unread_from = INFINITY, unread_at = -INFINITY;   // the first and the newest in a row that said nothing. INFINITY: none
  std::optional<Stop> late;                           // found by the thread. A new set-up answers it

  // One stroke's.
  std::thread watching;
  std::atomic<bool> enough{false};
  std::vector<std::pair<double, Matrix3d>> recent;    // where the wrist pictures of the last 1.25 s put the sheet
  int off_the_fit = 0;                                // pictures in a row
  double deep_from = INFINITY, told_at = -INFINITY;   // too deep since then; the drift was last told
  double ridden = 0.0;                                // raised so far, for the skin
  std::vector<double> heights;                        // of the skin over the plan, the newest three
  std::vector<json::object> rows;

  struct Alarm { double off_px; std::string registration, why; };
  mutable std::mutex alarm_mutex;
  mutable double alarm_since = INFINITY;
  mutable std::optional<Alarm> asked_about;           // a person was
  std::optional<Alarm> accepted;                      // and said `continue`

  Impl(const Arm& a, Sheet& s, const Skinner& k, const Eyes& e, std::shared_ptr<const Rig> r)
      : arm(a), sheet(s), skinner(k), eyes(e), rig(std::move(r)),
        on_stickers(setting<std::string>(rig->stack, {"page", "source"}, "") == "constellation"), limits(*rig), drift(limits.slid_m) {}
  ~Impl() { join(); }
  void join() {
    enough = true;
    if (watching.joinable()) watching.join();
  }

  void forget() {
    join();
    std::lock_guard lock(mutex);
    drift = Drift(limits.slid_m);
    overhead_at = glanced = unread_at = held = leveled = -INFINITY, unread_from = INFINITY, stands_m = 0.0, torn = false;
    for_moving.clear(), above.clear(), lay.clear(), late.reset();
  }

  // The stack's own watch compares the overhead camera with the tags on the arm and leaves its word beside the repository.
  // Why the camera says nothing of the sheet, as long as that alarm stands. A person who was told of it may go on with the camera
  // as it stands: against its own reading at the set-up it is right as long as it stays there. Then it is an alarm again once the
  // watch reads its own limit more, or somebody measured the camera anew.
  std::optional<Alarm> alarm() const {
    std::lock_guard lock(alarm_mutex);
    try {
      std::ifstream file(std::filesystem::path(rig->repo).parent_path() / "registration-watch.json");
      std::ifstream adopted(setting<std::string>(rig->stack, {"registration", rig->arm.c_str()}, ""), std::ios::binary);
      if (file && adopted) {
        const auto row = json::parse(file).as_object();
        std::ostringstream registration;
        registration << adopted.rdbuf();
        const std::string by = tatbot_motion::sha256_hex(registration.str());
        const double age = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count() -
                           row.at("updated_ns").to_number<double>() * 1e-9;
        const auto* last = row.if_contains("last");
        if (std::abs(age) < 5.0 && row.at("wrist_alert") == json::value(true) && last && last->is_object() &&
            last->at("high") == json::value(true) && row.at("registration") == json::value(by)) {
          const double off = last->at("median_px").to_number<double>(), limit = last->at("limit_px").to_number<double>();
          if (!accepted || accepted->registration != by || off >= accepted->off_px + limit) {
            alarm_since = std::min(alarm_since, arm.now());
            char why[96];
            std::snprintf(why, sizeof why, "the overhead camera has moved since it was calibrated (%.0f px off, limit %g)", off, limit);
            return Alarm{off, by, why};
          }
        }
      }
    } catch (const std::exception&) {                 // being written, or another kind of row: it says nothing
    }
    alarm_since = INFINITY;
    return std::nullopt;
  }
  std::optional<std::string> tell_alarm() const {     // when it stands: for a person, who may answer `continue`
    const auto now = alarm();
    std::lock_guard lock(alarm_mutex);
    if (!now || arm.now() - alarm_since < kStands) return std::nullopt;
    asked_about = now;
    return now->why + ": measure where it stands again (tatbot ros register), or type `tatbot ros decide continue`, and the wrist cameras place the page with it as it stands";
  }

  // Where this sheet went past what the pace allows since the set-up, or along its normal since it was touched.
  std::optional<std::string> gone(const Seen& seen, const std::optional<Touched>& touched = {}) const {
    if (seen.verdict == Verdict::too_few) return std::nullopt;
    if (seen.verdict == Verdict::moved) return seen.why;
    if (seen.shift.largest_m > limits.slid_m) return "the sheet slid " + mm(seen.shift.largest_m) + " (limit " + mm(limits.slid_m) + ")";
    const auto [from, up, down] = touched.value_or(Touched{0.0, limits.rose_m, limits.rose_m});
    const double rise = seen.shift.rise_m - from, most = rise > 0.0 ? up : down;
    if (std::abs(rise) > most)
      return std::string("the sheet ") + (rise > 0.0 ? "rose " : "sank ") + mm(std::abs(rise)) + (touched ? " since it was touched" : "") +
             " (limit " + mm(most) + ")";
    if (seen.turn_rad > limits.turned_rad) return "the sheet turned " + deg(seen.turn_rad) + " (limit " + deg(limits.turned_rad) + ")";
    return std::nullopt;
  }
  bool in_place(const Seen& seen) const { return seen.verdict != Verdict::too_few && !gone(seen); }

  // By one picture from above: the sheet, and its skin at `foot`, still where a pen that rides like this may be over them.
  bool lies_there(const Page& page, const Seen& seen, const Vector3d& foot, double raised_m, double known_m) const {
    return in_place(seen) && !off(Gap{carried(seen).over_fit(page, foot)}, raised_m, known_m, "");
  }

  // The skin under the pen, when it stands so far off the fit that the needles would go too deep, or miss it. `raised_m`: how much
  // over its stroke height the pen rides, by the plan, the keys and the skin together. Below 0 the keys took it down, and it stands
  // that much deeper. `known_m`: the skin's rise that the plan has in it. Where the skin has only breathed since, the depth is the
  // one the person keyed, and no reason to stop.
  std::optional<std::string> off(const Gap& skin, double raised_m, double known_m, const std::string& op) const {
    const std::string reads = "the skin under " + op + " reads ";
    if (skin.over_m - raised_m > limits.over_m && skin.over_m - known_m > kBreath) {
      const std::string rides = std::abs(raised_m) < 5e-5 ? "" : ", the pen " + mm(std::abs(raised_m)) + (raised_m < 0.0 ? " lowered" : " raised");
      return reads + mm(skin.over_m) + " over the fit" + rides + " (limit " + mm(limits.over_m) + ")";
    }
    if (-skin.over_m > limits.under_m) return reads + mm(-skin.over_m) + " under the fit (limit " + mm(limits.under_m) + ")";
    if (skin.tilt_rad > limits.tilt_rad) return reads + deg(skin.tilt_rad) + " off the fit's slope (limit " + deg(limits.tilt_rad) + ")";
    return std::nullopt;
  }

  // The overhead's camera was pushed: nothing of it counts.
  bool pushed() {
    if (!alarm()) return false;
    above.clear();
    return true;
  }
  // Keeps the overhead's newest three pictures that hold two stickers. true: one more of them.
  bool glance() {
    const auto newer = eyes.above(glanced);
    if (newer.empty()) return false;
    glanced = newer.back().taken_at;
    if (pushed()) return false;
    const Seen seen = sheet.above(above.empty() ? -INFINITY : above.back().taken_at);
    if (seen.verdict == Verdict::too_few) return false;
    above.push_back(seen), overhead_at = seen.taken_at;
    if (above.size() > 3) above.erase(above.begin());
    return true;
  }
  // With the pen up it says so only with all of them, those of the last 5 s: one alone once stood 63 mm off. After `since`, where
  // nothing else is left to ask, one has to do.
  std::vector<Seen> from_above(double since = -INFINITY) const {
    std::vector<Seen> out;
    std::copy_if(above.begin(), above.end(), std::back_inserter(out),
                 [from = std::max(since, arm.now() - 5.0)](const Seen& seen) { return seen.taken_at > from; });
    if (out.size() < 2 && std::isinf(since)) out.clear();
    return out;
  }
  std::optional<std::string> moved(const std::vector<Seen>& seen, const std::optional<Touched>& touched = {}) const {
    std::optional<std::string> why;
    for (const auto& one : seen) if (!(why = gone(one, touched))) return std::nullopt;
    return why ? std::optional("from above: " + *why) : std::nullopt;
  }

  // The overhead's word: of three pictures the middle one, of two the higher.
  static Lie middle(const Page& page, const Vector3d& at, const std::vector<Seen>& seen) {
    std::vector<Lie> all;
    std::transform(seen.begin(), seen.end(), std::back_inserter(all), carried);
    const auto half = all.begin() + all.size() / 2;
    std::nth_element(all.begin(), half, all.end(), [&](const Lie& a, const Lie& b) { return a.over_fit(page, at) < b.over_fit(page, at); });
    return *half;
  }
  // Where the stickers say the skin lies: those in the wrist camera's picture, else the overhead. none: nobody sees them. A probe
  // presses on the skin and touches it again when it moved: Prober judges that.
  std::optional<Lie> by_stickers(const Page& page, const Reading& r, const std::vector<Seen>& seen) const {
    if (rig->tool_kind == "ultrasound_probe") return std::nullopt;
    if (r.levels()) return carried(r.close);
    return seen.empty() ? std::nullopt : std::optional(middle(page, r.foot, seen));
  }
  // The depth bound is planned from the fit, so whoever sees the skin is heard, the camera that reads the skin itself first.
  std::optional<Lie> lies(const Page& page, const Reading& r, const std::vector<Seen>& seen) const {
    return r.skin ? std::optional(r.lies) : by_stickers(page, r, seen);
  }
  // By those readings, lowest first: they differ by some tenths of a millimetre.
  std::vector<double> stood(const Page& page, const Vector3d& at) const {
    std::vector<double> out;
    for (const auto& one : lay) out.push_back(one.over_fit(page, at));
    std::sort(out.begin(), out.end());
    return out;
  }
  // The same at the highest place that a plan draws over in the seconds from this knot on.
  std::vector<double> ahead(const Page& page, const tatbot_motion::SolveResult& plan, Eigen::Index from, double seconds) const {
    std::vector<double> out(lay.size(), -INFINITY);
    for (Eigen::Index i = from; i < plan.phase.size() && plan.times[i] <= plan.times[from] + seconds; i += 40) {   // 2 mm at most
      if (plan.phase[i] != kDraw) continue;
      const auto here = stood(page, plan.knots.tip.row(i).transpose());
      std::transform(here.begin(), here.end(), out.begin(), out.begin(), [](double a, double b) { return std::max(a, b); });
    }
    return out;
  }
  // How far over the fit the skin stands where a line through these places starts, and at the highest of them. Never under 0.
  std::pair<double, double> along(const Page& page, const Shift& by, const Rows& plane_xy) const {
    double first = 0.0, highest = 0.0;
    for (Eigen::Index i = 0; i < plane_xy.rows() && !lay.empty(); ++i) {
      const auto here = stood(page, on_fit(page, put(by.in_plane, plane_xy.row(i).head<2>().transpose())));
      highest = std::max(highest, here[here.size() / 2]);
      if (!i) first = highest;
    }
    return {first, highest};
  }

  std::string silence() const {                       // one that comes seconds late is no better than none
    char taken[64] = "";
    if (std::isfinite(came)) std::snprintf(taken, sizeof taken, " (its newest was taken %.1f s ago)", arm.now() - came);
    return eyes.why(kCamera) + taken;
  }
  // From above the sheet lies as it did, by all the pictures of the last seconds, each beside the first wrist picture after it. Not when
  // the newest itself sees that the sheet went, nor when that is an old one, or says nothing, and the wrist camera sees much more since.
  bool stays(const Reading& r) {
    if (r.both) for_moving.try_emplace(r.both->at, r.both->for_moving());
    for_moving.erase(for_moving.begin(), for_moving.lower_bound(r.at - kLately));
    if (!r.both ? r.sheet.shift.largest_m > Both::kStill :
        r.torn() ? r.at - r.both->at > kFresh : !r.both->still() && r.both->for_moving() > 0.0) return false;
    return std::accumulate(for_moving.begin(), for_moving.end(), 0.0, [](double sum, const auto& one) { return sum + one.second; }) < 0.0;
  }
  // The next wrist picture, the overhead's looked at meanwhile. Two of those that saw the skin come up or go away end the wait: it
  // goes on rising to a pen that stands over it. One is enough, and returned, where by reached() it came up to a pen that `waits`.
  Reading look(const Page& page, double after, double most_s, double raised_m, const Stopping& stopping, const Motion* waits = nullptr) {
    const double asked = arm.now(), until = asked + most_s;
    wrist::FramePtr frame;
    std::optional<Reading> up;
    Reading here;
    stands(here, page, arm.measured());
    const auto away = [&] {
      if (waits && !above.empty() && above.back().taken_at > after) {
        json::object row;
        if (const Reading one = read(page, above.back()); reached(page, *waits, one, row)) return up = one, true;
      }
      const auto seen = from_above(asked);
      return seen.size() >= 2 && rig->tool_kind != "ultrasound_probe" &&
             std::none_of(seen.begin(), seen.end(), [&](const Seen& one) { return lies_there(page, one, here.foot, raised_m, 0.0); });
    };
    do glance();
    while (!(frame = eyes.frame(kCamera, after, 0.1, stopping)) && !away() && arm.now() < until && !(stopping && stopping()));
    if (frame) return read(page, *frame);
    if (up) return *up;
    Reading out;
    out.at = out.until = arm.now(), out.sheet.why = silence();
    stands(out, page, arm.measured());
    note(page, out, from_above());
    return out;
  }
  Reading read(const Page& page, const wrist::Frame& frame) {
    Reading out;
    out.came = true, out.at = came = frame.middle(), out.until = frame.exposed_to;
    const auto q = arm.at(frame.joints_at());
    if (!q) {
      out.sheet.why = "the arm was not measured when the picture was taken";
      stands(out, page, arm.measured());
      note(page, out, from_above());
      return out;
    }
    const Pose tip = rig->kin->fk(*q);
    const bool moved_camera = pushed();
    stands(out, page, *q);
    out.sheet = sheet.wrist(frame, tip, moved_camera), out.both = out.sheet.both;
    const Pose own = sheet.own_error();
    out.stayed = !own.isIdentity() && stays(out);
    // The wrist cameras' own word wins: an overhead camera that was pushed says that the whole sheet moved. But only where it says
    // that the sheet lies as it did: at the wide limits of a marker's pace a slide of 10 mm is in place, too.
    const Seen alone = moved_camera ? out.sheet : sheet.wrist(frame, tip, true);
    if (!in_place(out.sheet) && in_place(alone) && (out.sheet.verdict != Verdict::moved || alone.shift.largest_m < kThere))
      out.sheet = alone;
    const bool stale = out.at - overhead_at > kFresh && alone.verdict != Verdict::too_few && alone.stickers >= 2;
    out.close = stale ? alone : out.sheet;
    // The camera reads the skin beside the pen, on one side of it. On a sheet that leans it stands higher or lower under the pen:
    // read against the fit where that lay, 10 degrees once hid 1.6 mm of the depth.
    const auto seen = from_above();
    out.lies = by_stickers(page, out, seen).value_or(Lie{});
    out.lies.at = out.at;
    if (auto skin = skinner.gap(page, out.lies.back, frame, tip); skin && !skin->outside) {
      out.lies.more_m = skin->over_m, skin->over_m = out.lies.over_fit(page, out.foot);
      out.skin = skin;
    }
    out.wrist_off = page.base_from_page.topLeftCorner<3, 3>().transpose() * ((own * out.foot.homogeneous()).head<3>() - out.foot);
    if (out.holds()) held = out.at;
    if (out.skin || out.levels()) leveled = out.at;
    note(page, out, seen);
    return out;
  }
  Reading read(const Page& page, const Seen& one) const {   // one from above
    Reading out;
    out.at = out.until = one.taken_at, out.sheet = one;
    stands(out, page, arm.at(one.taken_at).value_or(arm.measured()));
    return out;
  }
  void stands(Reading& r, const Page& page, const Joints& q) const {
    const Vector3d tip = rig->kin->fk(q).topRightCorner<3, 1>();
    const auto [up, height] = over(page, tip);
    r.pen = (page.base_from_page.inverse() * tip.homogeneous()).head<2>(), r.high_m = height, r.foot = tip - height * up;
  }
  void note(const Page& page, const Reading& r, const std::vector<Seen>& seen) {   // nobody saw it: then it stands where it last did
    if (!r.skin && !r.levels() && seen.empty()) return;
    double high = 0.0;
    if (!seen.empty()) high = std::max(high, middle(page, r.foot, seen).over_fit(page, r.foot));
    if (r.levels()) high = std::max(high, carried(r.close).over_fit(page, r.foot));
    if (r.skin) high = std::max(high, r.skin->over_m);
    std::lock_guard lock(mutex);
    stands_m = high;
  }

  // Without the overhead's word the wrist can be millimetres off. It counts alone once the overhead has been blind for a while:
  // since its own last picture, not since that was last laid beside a wrist picture, or it would count twice as long.
  bool vouched(const Reading& r) const { return r.sheet.above >= 2 || r.at - overhead_at > kOld; }

  // What this picture says of the sheet at a point of the page, for the filter: what only the wrist camera sees move did not.
  static Drift::Reading told(const Reading& r, const Vector2d& at, bool moving) {
    const Matrix3d move = r.stayed ? Matrix3d(Matrix3d::Identity()) : r.sheet.shift.in_plane;
    return {r.at, at, put(move.inverse(), at) - at, r.sheet.rms_m, r.sheet.stickers, moving,
            r.sheet.stickers >= 3 ? std::optional(yaw(move)) : std::nullopt};
  }

  // With the pen off the skin. Where the two cameras contradict each other, each sure of its own stickers, nobody peeled anything, and
  // both are asked again, three times: the overhead by pictures taken after the wrist camera's, for an older one may be from before a
  // slide. It sees the sheet lie still: then what the wrist camera reads of the stickers is its own error as the tool stands here, and
  // comes off all that it reads of them from now on, and by a picture taken later still the overhead has to say the same, or the page is
  // set up again. How high the skin stands it reads as before. A rise of the stickers stays in where it reads no skin and none of them is
  // one that lies still. Else why nobody can tell where the sheet lies, or that the skin came up meanwhile, by two pictures in a row, of
  // the skin or else of the stickers. An overhead that has not seen two stickers since says nothing, though it is waited for, too, where
  // the wrist camera alone sees the sheet gone.
  std::optional<std::string> settle(const Page& page, Reading& r, double raised_m, const std::function<void(Reading&)>& wrote, Run& run,
                                    const std::string& op, const Stopping& stopping) {
    std::optional<std::string> up;
    int high = 0;
    std::optional<double> stood;                      // where no skin is read, by the stickers: how high it stood as this began
    const auto judge = [&] {
      std::optional<Gap> gap = r.skin;
      if (const auto lie = gap ? std::nullopt : by_stickers(page, r, from_above())) {
        const double stands = lie->over_fit(page, r.foot);
        if (!stood) stood = stands;                   // what the wrist camera misreads of it stays as it is
        gap = Gap{stands - *stood};
      }
      up = gap ? off(*gap, raised_m, 0.0, op) : std::nullopt, high = up ? high + 1 : 0;
    };
    const auto next = [&] { wrote(r = look(page, r.until, 1.0, raised_m, stopping)), judge(); };
    judge();
    double taken_off = -INFINITY;                     // the newest picture whose error came off
    for (int k = 0; high < 2; ++k) {
      const double since = r.at;
      const auto unsaid = [&] { return std::isfinite(taken_off) && !(r.both && r.both->at > taken_off); };
      const auto open = [&] {
        if (unsaid()) return true;
        // While a sticker is found loose the two are not compared, and the line after it once went where the wrist camera misread it.
        if (!r.both && (r.sheet.doubted || r.sheet.verdict == Verdict::peeled)) return true;
        if (!r.both) return r.holds() && !vouched(r) && r.sheet.shift.largest_m > Both::kStill;
        return r.torn() && r.both->at <= since;
      };
      while (open() && high < 2 && r.at < since + kAsked && !(stopping && stopping())) next();
      if (high > 1) break;
      if (unsaid())                                   // the sheet may have gone in between, and a hand that pushed it covers the overhead
        return "the overhead camera has not seen the stickers again since the wrist camera's error was taken off";
      if (!r.torn() || r.both->at <= since) return std::nullopt;
      if (k == 3) return r.both->said();
      // Where the two have no sticker in common the skin may have gone with some of them only, as when a forearm turns: past what a
      // wrist camera was ever seen to misread, all told, the page is set up again, as for any slide.
      const double turned = Eigen::AngleAxisd(Matrix3d((sheet.own_error() * r.both->wrist).topLeftCorner<3, 3>())).angle();
      const double most = r.both->common ? kFar : std::min(limits.slid_m, kMisread);
      if (r.both->still() && (r.wrist_off + r.both->wrist_m).norm() <= most && (r.both->common || turned <= kMisreadTurn)) {
        run.event(Event::KIND_PAGE, r.both->said() + ". So the sheet lies still, and that is the wrist camera's own error as the tool "
                                                      "stands here: it is taken off", op);
        sheet.take_off(*r.both, std::max(r.both->above_m.z(), r.skin || r.both->common ? 0.0 : r.both->wrist_m.z()));
        taken_off = r.at, stood = 0.0;
        std::lock_guard lock(mutex);
        drift = Drift(limits.slid_m), for_moving.clear();
      }
      next();
    }
    return up;
  }

  // The one rigid move that carries the design along, in the page's plane. Holds the mutex. Never fitted to the stroke's own points: a
  // dot has no turn.
  Shift shift(const Rows& plane_xy) const {
    Shift out;
    if (!plane_xy.rows()) return out;
    const Vector2d low = plane_xy.leftCols<2>().colwise().minCoeff(), high = plane_xy.leftCols<2>().colwise().maxCoeff();
    Eigen::Matrix<double, 2, 3> from, to;
    from.colwise() = 0.5 * (low + high);
    from(0, 1) += 0.010, from(1, 2) += 0.010;
    for (int i = 0; i < 3; ++i) to.col(i) = drift.carried(from.col(i));
    out.in_plane = Eigen::umeyama(from, to, false);
    for (const auto& p : plane_xy.rowwise()) {
      const Vector2d point = p.head<2>().transpose();
      out.largest_m = std::max(out.largest_m, (put(out.in_plane, point) - point).norm());
    }
    return out;
  }

  // Where the stroke is, and how high its pen rides, as a picture is judged.
  struct Way { double arc = 0.0, raised = 0.0, known = 0.0; Eigen::Index knot = 0; bool on_the_line = false; };
  Way way(const Motion& stroke, const Live& live, json::object& row) const {
    Way out;
    out.arc = live.reached().first, out.known = std::max(0.0, stroke.shift.rise_m);
    out.raised = stroke.plan_raised_m + Arm::bounded(stroke, live.raised(), live.stands(), rig->motion.trim_limit_m);
    const auto& arcs = stroke.plan.arc;
    double first = 0.0, last = 0.0;
    for (Eigen::Index i = arcs.size(); i-- > 0;) if (std::isfinite(arcs[i])) first = arcs[i];
    for (Eigen::Index i = 0; i < arcs.size(); ++i) if (std::isfinite(arcs[i])) last = arcs[i];
    while (out.knot + 1 < arcs.size() && !(arcs[out.knot] >= out.arc)) ++out.knot;
    out.on_the_line = out.arc > first && out.arc < last;
    row["phase"] = out.arc <= first ? 3 : out.arc < last ? 5 : 6;
    row["moving"] = true;
    return out;
  }

  // Why the running stroke has to end, after one more wrist picture.
  std::optional<Stop> judged(const Page& page, const Motion& stroke, Live& live, const Reading& r, json::object& row) {
    const auto at = way(stroke, live, row);
    const bool level = r.skin && std::abs(r.skin->over_m) <= limits.rose_m;
    std::lock_guard lock(mutex);
    torn = r.torn() && r.at - r.both->at <= (r.wrist_off.isZero() ? kFresh : kLately);   // one caught misreading: by older words, too
    if (torn && !r.both->still() && in_place(r.sheet) && moved(from_above()))   // and the wrist camera sees it lie where it lay
      return Stop{Kind::skin_moved, r.both->said() + ", under " + stroke.op};
    if (r.holds() || level) {
      unread_from = INFINITY, followed = true;
    } else {                                          // it runs on into the next strokes: ten short ones once drew in the air
      if (r.at - unread_at > kOld) unread_from = INFINITY;
      unread_from = std::min(unread_from, r.at), unread_at = r.at;
      const bool seen_above = !above.empty() && above.back().taken_at > unread_from && arm.now() - above.back().taken_at < 3.0 &&
                              lies_there(page, above.back(), r.foot, at.raised, at.known);
      if (const double nothing = r.at - unread_from; nothing >= limits.unread_s && !seen_above) {
        char seconds[16];
        std::snprintf(seconds, sizeof seconds, "%.1f s", nothing);
        return Stop{Kind::page_lost, "neither the sheet nor its skin was seen under " + stroke.op + " for " + seconds + " (" + r.sheet.why + ")"};
      }
    }

    if (r.holds()) {
      const Matrix3d& planned = stroke.shift.in_plane;
      const Matrix3d& move = r.sheet.shift.in_plane;
      const Vector2d spot = put(planned.inverse(), r.pen), lies = put(move, spot);   // the design's own point under the pen, and where it is
      recent.erase(recent.begin(), std::find_if(recent.begin(), recent.end(), [&r](const auto& one) { return r.at - one.first <= 1.25; }));
      const double slid = (lies - put(planned, spot)).norm(), jumped = (lies - drift.carried(spot)).norm();
      row["off_plan_m"] = slid;
      if (r.sheet.verdict == Verdict::moved) return Stop{Kind::skin_moved, r.sheet.why + " under " + stroke.op};
      if (vouched(r)) {
        if (const auto why = gone(r.sheet); why && r.sheet.turn_rad > limits.turned_rad)
          return Stop{Kind::skin_moved, *why + " under " + stroke.op};
        if (slid > limits.slid_m)
          return Stop{Kind::skin_moved, "the sheet slid " + mm(slid) + " under " + stroke.op + " since it was planned (limit " + mm(limits.slid_m) + ")"};
        if (torn) row["field"] = "contradicted";
        else if (at.on_the_line && r.at - told_at >= kTold)
          told_at = r.at, row["field"] = !drift.add(told(r, r.pen, true)) ? "held" : r.stayed ? "still" : "added";
      } else {
        row["field"] = "unvouched";
        const bool lately = std::any_of(recent.begin(), recent.end(), [&](const auto& one) { return (lies - put(one.second, spot)).norm() > limits.slid_m; });
        if (jumped > kFar || (jumped > limits.slid_m && lately)) return Stop{Kind::skin_moved, "the sheet jumped " + mm(jumped) + " under " + stroke.op};
      }
      recent.emplace_back(r.at, move);
    }
    if (r.skin) return high(page, stroke, live, r, r.lies, at, limits.off_the_fit, row);
    return r.levels() ? high(page, stroke, live, r, carried(r.close), at, limits.off_the_fit, row) : std::nullopt;
  }
  // So does this picture from above, where the wrist camera's word is from `last`.
  bool alone(double taken_at, double last) const { return taken_at > last && arm.now() - last > kAlone; }
  // The same after a picture from above, for what the wrist camera has not said for a while. One is enough to take the pen up:
  // with the pen off the skin the next ones say whether it moved, and in 41 minutes of real drawings none was off by this much.
  std::optional<Stop> glimpsed(const Page& page, const Motion& stroke, Live& live, const Reading& r, json::object& row) {
    const auto at = way(stroke, live, row);
    row["from_above"] = true;
    std::lock_guard lock(mutex);
    if (alone(r.at, leveled))
      if (const auto stop = high(page, stroke, live, r, carried(r.sheet), at, 1, row)) return stop;
    const auto why = alone(r.at, held) ? gone(r.sheet) : std::nullopt;
    return why ? std::optional(Stop{Kind::skin_moved, "from above: " + *why + " under " + stroke.op}) : std::nullopt;
  }

  // The same where nothing is drawn: on the way to where a stroke starts, for before() says there whether it may be, and where the pen
  // stands and waits. It ends only when skin that no stroke may be drawn on has come up to half of what the pen keeps off it, or will
  // have where the way ends: from high up the pen comes down faster than one picture after the other.
  std::optional<Stop> reached(const Page& page, const Motion& way, const Reading& r, json::object& row) {
    if (!r.came && !alone(r.at, leveled)) return std::nullopt;
    const auto skin = r.skin ? std::optional(r.lies) : r.levels() ? std::optional(carried(r.close)) : r.came ? std::nullopt : std::optional(carried(r.sheet));
    if (!skin) return std::nullopt;
    const bool waits = way.what == "stand";
    double stands = skin->over_fit(page, r.foot), left = r.high_m - stands;
    if (waits) {                                      // too_high() says it to whoever goes down from here
      std::lock_guard lock(mutex);
      keep(*skin);
    } else {
      const Vector3d end = way.plan.knots.tip.bottomRows<1>().transpose();
      const auto [up, high] = over(page, end);
      if (const double there = skin->over_fit(page, end - high * up); high - there < left) stands = there, left = high - there;
    }
    row["phase"] = 2, row["moving"] = !waits, row["stands_m"] = stands;
    if (left >= 0.5 * rig->motion.approach_standoff_m || stands <= limits.over_m) return std::nullopt;
    return Stop{Kind::skin_off_plan, (r.came ? "" : "from above: ") + std::string("the skin came up to ") + mm(std::max(0.0, left)) +
                                         (waits ? " under the pen where it waits" : " under the pen's way to " + way.op)};
  }

  void keep(const Lie& skin) {                        // holds the mutex
    lay.push_back(skin);
    lay.erase(std::remove_if(lay.begin(), lay.end(), [now = skin.at](const Lie& one) { return one.at < now - 1.0; }), lay.end());
  }

  // How high the skin stands under the pen: what the arm may not go below, or why it has to come up. `in_a_row`: so many pictures.
  std::optional<Stop> high(const Page& page, const Motion& stroke, Live& live, const Reading& r, const Lie& skin, const Way& at, int in_a_row,
                           json::object& row) {
    const std::string whose = r.came ? "" : "from above: ";
    const Gap gap{skin.over_fit(page, r.foot), r.skin ? r.skin->tilt_rad : 0.0};
    const double deep = gap.over_m - r.high_m, bound = rig->motion.max_depth_below_surface_m;
    row["stands_m"] = gap.over_m, row["deep_m"] = deep;
    keep(skin);
    // The highest of a second, up to a whole step of a key: a pen that stands at the bound neither goes after each picture nor
    // passes the bound with the next. Under the pen and where it will be then: on a sheet that leans it stands higher there.
    const double most = std::max(stood(page, r.foot).back(), ahead(page, stroke.plan, at.knot, kAhead).back());
    live.stands(std::ceil(most / rig->motion.trim_step_m) * rig->motion.trim_step_m);
    const auto why = off(gap, at.raised, at.known, stroke.op);
    off_the_fit = why ? off_the_fit + 1 : 0;
    if (why && off_the_fit >= in_a_row) return Stop{Kind::skin_off_plan, whose + *why};
    // Interlock: the depth bound, by where the tip was and where the skin stood in one picture. The arm has already been told to
    // hold the pen to it, and is up within a second. It gets that second only over skin that breathes.
    deep_from = deep > bound ? std::min(deep_from, r.at) : INFINITY;
    if (r.at - deep_from >= (r.came && gap.over_m - at.known <= kBreath ? kDeep : 0.0))
      return Stop{Kind::skin_off_plan, whose + "the tip is " + mm(deep) + " deep in the skin under " + stroke.op + " (depth bound " + mm(bound) + ")"};
    if (limits.band_m > 0.0 && at.on_the_line && r.skin) ride(stroke, live, gap.over_m - stroke.shift.rise_m);
    row["ride_m"] = ridden;
    return std::nullopt;
  }

  // A marker rides up with skin that swells, all but the last millimetre, and never under its plan.
  void ride(const Motion& stroke, Live& live, double height_m) {
    heights.push_back(height_m);
    if (heights.size() > 3) heights.erase(heights.begin());
    if (heights.size() < 2) return;
    auto sorted = heights;
    std::sort(sorted.begin(), sorted.end());
    const double level = sorted[sorted.size() == 2 ? 0 : 1];
    const double room = std::max(0.0, rig->motion.trim_limit_m - stroke.plan_raised_m - (live.raised() - ridden));   // the keys' share
    const double want = std::clamp(level - limits.band_m, 0.0, room);
    if (std::abs(want - ridden) >= rig->motion.trim_step_m) live.raise(Live::By::skin, ridden = want);
  }

  json::object row(const Reading& r, const std::string& op, const std::string& name) const {
    json::object out{{"op", name}, {"op_id", op}, {"accepted", r.holds()}, {"score", 1.0},
        {"utc", std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count() - (arm.now() - r.at)}};
    if (r.came || r.sheet.above) out["tcp_page_m"] = {r.pen.x(), r.pen.y()};
    const auto list = [](const auto& all) { return json::array(all.begin(), all.end()); };
    if (r.holds()) {
      const Matrix3d& move = r.sheet.shift.in_plane;
      const Vector2d lay = put(move.inverse(), r.pen), went = r.pen - lay;   // what lies under the pen now lay there at the set-up
      out["tip_m"] = {lay.x(), lay.y(), r.skin ? -r.skin->over_m : 0.0};
      out["sheet_moved_m"] = {went.x(), went.y()};    // there, as this picture and the overhead's newest have it: not the line's error
      out["stickers"] = list(r.sheet.ids);
      out["inliers"] = r.sheet.stickers, out["overhead_markers"] = r.sheet.above;
      out["yaw_rad"] = yaw(move), out["rms_m"] = r.sheet.rms_m;
    }
    if (const auto& two = r.both)                     // each camera by itself: how far the stickers went since the set-up
      out["overhead"] = {{"stickers", list(two->stickers)}, {"moved_m", list(two->above_m)}, {"strays_m", two->strays_m}, {"age_s", r.at - two->at}},
      out["wrist"] = {{"moved_m", list(two->wrist_m)}, {"apart_m", two->apart_m}};
    if (!r.wrist_off.isZero()) out["wrist_off_m"] = list(r.wrist_off);   // its own error, taken off all of the above
    if (r.skin) out["skin_gap_m"] = r.skin->over_m;
    if (!r.sheet.why.empty()) out["why"] = r.sheet.why;
    return out;
  }
  void write(const Run& run) {
    if (rows.empty()) return;
    std::ofstream out(std::filesystem::path(run.dir()) / "track.jsonl", std::ios::app);
    for (const auto& one : rows) out << json::serialize(one) << "\n";
    rows.clear();
  }
};

Follower::Follower(const Arm& arm, Sheet& sheet, const Skinner& skinner, const Eyes& eyes, std::shared_ptr<const Rig> rig)
    : impl_(std::make_shared<Impl>(arm, sheet, skinner, eyes, std::move(rig))) {}

std::optional<std::string> Follower::refuses(const Job&) const {
  if (!impl_->on_stickers) return std::nullopt;       // it has none, and lies where it was touched
  try {
    base_from_camera(*impl_->rig, kCamera, impl_->rig->kin->fk(impl_->rig->model.rest));
  } catch (const Refused& why) {
    return std::string("nothing can follow the skin: ") + why.what();
  }
  return std::nullopt;
}

Follower::Before Follower::before(const Page& page, const std::string& op, const Rows& points_xy, double keyed_m, Run& run,
                                  const Stopping& stopping, const std::optional<Touched>& touched) {
  auto& s = *impl_;
  Before out;
  if (!s.on_stickers) return out;
  struct Written { Impl& s; Run& run; ~Written() { s.write(run); } } written{s, run};   // a scan has no stroke that finish() ends
  const auto again = [&](std::string why) {
    out.set_up_again = true, out.why = std::move(why);
    return out;
  };
  const auto points = on_plane(page, points_xy);
  s.late.reset();                                     // what stopped the last stroke: the pictures taken from now on say whether it is so
  const double began = s.arm.now(), rests = began + kRest, raised = std::max(0.0, keyed_m);
  // Skin that has come up to the pen shows in what was taken before that, too. Not for a probe: it hovers lower, and touches it.
  const bool probe = s.rig->tool_kind == "ultrasound_probe";
  Motion here;
  here.what = "stand", here.op = op;
  const auto look = [&](double after) { return s.look(page, after, 2.0, raised, stopping, probe ? nullptr : &here); };
  Reading r = look(probe ? rests : std::max(s.came, began - kAlone));
  const auto wrote = [&](Reading& one) {
    auto row = s.row(one, op, op);
    row["phase"] = 2, row["moving"] = false;
    s.rows.push_back(std::move(row));
    if (one.sheet.verdict == Verdict::peeled) run.event(Event::KIND_PAGE, one.sheet.why, op);   // only this picture says so
  };
  for (json::object row; r.came ? r.at < rests : r.sheet.above > 0; r = look(r.until)) {
    wrote(r);
    if (const auto stop = s.reached(page, here, r, row)) return again(stop->why + " before " + op);
  }
  wrote(r);
  const auto torn = s.settle(page, r, raised, wrote, run, op, stopping);
  for (int k = 0; k < 2 && r.sheet.doubted && !r.holds(); ++k) wrote(r = s.look(page, r.until, 1.0, raised, stopping));
  out.seen = r.sheet;
  if (stopping && stopping()) throw Cancelled{};
  if (torn) return again(*torn + ", before " + op);
  if (const auto why = s.gone(r.sheet, touched)) return again(*why + " before " + op);
  // With neither stickers nor skin in it only what the overhead saw since the hover began vouches for the page.
  const bool blind = !r.holds() && !r.skin;
  auto seen = s.from_above(blind ? began : -INFINITY);
  for (double until = s.arm.now() + 1.5, newest = began; blind && seen.size() < 2 && s.arm.now() < until; seen = s.from_above(began)) {
    if (const auto one = s.eyes.wait_above(newest, 0.5, stopping)) newest = one->taken_at;
    if (stopping && stopping()) throw Cancelled{};
    if (!s.glance()) break;
  }
  s.note(page, r, seen);
  if (blind && seen.empty() && s.rig->tool_kind != "ultrasound_probe")   // a probe touches the skin where nobody sees it
    return again("nothing sees the sheet under " + op + ": " + r.sheet.why);
  if (!r.holds())
    if (const auto why = s.moved(seen, touched)) return again(*why + " before " + op);
  std::vector<Lie> lay;
  if (const auto skin = s.lies(page, r, seen)) lay.push_back(*skin);
  // One picture in six has the skin more than a millimetre too high, and the whole stroke would ride up there: the middle of three says it.
  for (double last = r.until; r.skin && lay.size() < 3 && lay.front().over_fit(page, r.foot) > kBelieved;) {
    Reading next = s.look(page, last, 1.0, raised, stopping);
    wrote(next);
    const auto more = next.skin ? s.lies(page, next, seen) : std::nullopt;
    if (!more) break;
    lay.push_back(*more), last = next.until;
  }
  if (!lay.empty()) {
    std::vector<double> over;
    for (const auto& one : lay) over.push_back(one.over_fit(page, r.foot));
    std::sort(over.begin(), over.end());
    if (const auto why = s.off(Gap{over[over.size() / 2], r.skin ? r.skin->tilt_rad : 0.0}, raised, 0.0, op)) return again(*why);
  }

  if (r.holds()) {
    if (s.vouched(r)) {
      // Four pictures in a row are believed when one alone is doubted.
      std::unique_lock lock(s.mutex);
      for (int k = 0; !s.drift.add(Impl::told(r, r.pen, false)) && k < 4; ++k) {
        lock.unlock();
        Reading next = s.look(page, r.until, 1.0, raised, stopping);
        wrote(next);
        lock.lock();
        if (!next.holds() || s.gone(next.sheet, touched)) break;
        r = next;
      }
      // The picture says how the whole sheet lies: told at the stroke's far end too, or a turn would be missed there.
      Eigen::Index far = 0;
      if (points.rows() && (points.rowwise() - r.pen.transpose()).rowwise().norm().maxCoeff(&far) > 0.010)
        s.drift.add(Impl::told(r, points.row(far).transpose(), false));
    }
  }
  std::lock_guard lock(s.mutex);
  s.torn = false;
  out.shift = s.shift(points);
  s.lay = std::move(lay);
  const auto [first, highest] = s.along(page, out.shift, points);
  if (const auto why = s.off(Gap{highest}, raised, 0.0, op)) return again(*why);   // it leans, or its crown came to lie there
  out.shift.rise_m = first;                           // a stroke may ride higher than the fit, never lower
  if (!r.came && s.rig->tool_kind != "ultrasound_probe") out.silent = r.sheet.why;
  return out;
}

bool Follower::doubts() const { return impl_->late.has_value(); }

double Follower::stands(const Page& page) const {
  auto& s = *impl_;
  if (!s.on_stickers) return 0.0;
  s.join();
  s.glance();
  Reading here;
  s.stands(here, page, s.arm.measured());
  std::lock_guard lock(s.mutex);
  // The newest one alone, where the wrist camera has not said since how high it stands: skin that rises was lower in all others.
  if (s.above.empty() || s.above.back().taken_at <= s.leveled) return s.stands_m;
  return std::max(s.stands_m, carried(s.above.back()).over_fit(page, here.foot));
}

std::optional<Shift> Follower::now(const Page& page, const Rows& points_xy, double keyed_m) const {
  const auto& s = *impl_;
  if (!s.on_stickers) return Shift{};
  std::lock_guard lock(s.mutex);
  if (!s.followed || s.torn) return std::nullopt;
  const auto points = on_plane(page, points_xy);
  Shift out = s.shift(points);
  const auto [first, highest] = s.along(page, out, points);
  if (s.off(Gap{highest}, std::max(0.0, keyed_m), 0.0, "")) return std::nullopt;   // before() would have the page set up again: the pen comes up
  out.rise_m = first;
  return out;
}

std::optional<std::string> Follower::too_high(const Page& page, const std::string& op, const Rows& points_xy, double keyed_m) const {
  const auto& s = *impl_;
  std::lock_guard lock(s.mutex);
  const auto points = on_plane(page, points_xy);
  return s.off(Gap{s.along(page, s.shift(points), points).second}, std::max(0.0, keyed_m), 0.0, op);
}

void Follower::start(const Page& page, const Motion& stroke, std::shared_ptr<Live> live) {
  auto& s = *impl_;
  if (!s.on_stickers) return;
  s.join();
  if (stroke.what == "stand") s.late.reset();         // answered: the pen went up
  if (s.late) return live->stop(*s.late);             // found as the stroke before was already over
  s.enough = false, s.recent.clear(), s.off_the_fit = 0, s.deep_from = INFINITY, s.ridden = 0.0, s.heights.clear(), s.followed = false;
  // Interlock: somewhere along the stroke the skin stands higher than the depth bound leaves room for: it leans, or it came up since
  // the stroke was planned. What a breath takes it up the arm rides over as it goes.
  const auto& plan = stroke.plan;
  const auto first = std::find(plan.phase.begin(), plan.phase.end(), kDraw) - plan.phase.begin();
  const bool draws = first < plan.phase.size();
  if (draws && !s.lay.empty()) {
    live->stands(s.ahead(page, plan, first, kAhead).back());
    const double highest = s.ahead(page, plan, first, INFINITY)[s.lay.size() / 2];
    if (highest - std::max(0.0, stroke.shift.rise_m) > std::max(stroke.room_down_m, kBreath))
      return live->stop({Kind::skin_off_plan, "the skin along " + stroke.op + " stands up to " + mm(highest) +
                                                  " over the fit: the tip would go past the depth bound"});
  }
  s.watching = std::thread([&s, page, stroke, over_it = !draws, live = std::move(live)] {
    const Stopping stopping = [&s] { return s.enough.load(); };
    // First what the wrist camera saw since before(). Without that one picture from above, by two stickers beside the arm, stopped
    // strokes at their start over skin that lay still.
    double from = std::max(s.came, s.arm.now() - kAlone);
    // How long it has been silent counts from before this stroke: ten short ones would each begin anew.
    if (const auto newest = s.eyes.frame(kCamera, s.came, 0.0, stopping)) s.came = newest->middle();
    std::optional<Seen> glimpse;                      // from above, not judged yet
    while (!s.enough) {                               // every picture as it comes
      std::optional<Stop> stop;
      Reading r;
      json::object said;
      try {
        if (s.glance()) glimpse = s.above.back();
        if (const auto frame = s.eyes.frame(kCamera, from, 0.02, stopping)) {
          r = s.read(page, *frame);
          from = r.until;
          stop = over_it ? s.reached(page, stroke, r, said) : s.judged(page, stroke, *live, r, said);
        } else if (s.enough) {
          return;
        } else if (glimpse && s.alone(glimpse->taken_at, std::min(s.held, s.leveled))) {
          r = s.read(page, *std::exchange(glimpse, std::nullopt));
          stop = over_it ? s.reached(page, stroke, r, said) : s.glimpsed(page, stroke, *live, r, said);
        } else if (!over_it && s.arm.now() - s.came > kSilent) {
          r.at = s.arm.now(), r.sheet.why = s.silence();
          stop = Stop{Kind::camera_silent, r.sheet.why};
        } else {
          continue;
        }
      } catch (const std::exception& error) {         // nobody watches it any more
        stop = Stop{Kind::page_lost, "the skin under " + stroke.op + " cannot be followed: " + error.what()};
      }
      char name[160];
      std::snprintf(name, sizeof name, "%s-draw-%.0f", stroke.op.c_str(), live->reached().first * 1e5);
      auto row = s.row(r, stroke.op, name);
      for (const auto& [key, value] : said) row[key] = value;
      if (stop) row["stop"] = stop->why;
      s.rows.push_back(std::move(row));
      if (stop) {
        s.late = stop;
        return live->stop(*stop);
      }
    }
  });
}

void Follower::finish(Run& run) {
  impl_->join();
  impl_->write(run);
}

void Follower::forget() { impl_->forget(); }

std::optional<std::string> Follower::overhead_moved(const Stopping& asked) const {
  const auto& s = *impl_;
  if (!s.on_stickers) return std::nullopt;
  const Stopping stopping = s.arm.standing(asked);
  while (s.alarm()) {
    if (const auto why = s.tell_alarm()) return why;
    if (stopping()) throw Cancelled{};
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
  }
  return std::nullopt;
}

bool Follower::asks_of_camera() const {
  std::lock_guard lock(impl_->alarm_mutex);
  return impl_->asked_about.has_value();
}

void Follower::goes_on(Run& run) {
  auto& s = *impl_;
  const auto told = [&s] { std::lock_guard lock(s.alarm_mutex); return std::exchange(s.asked_about, std::nullopt); }();
  if (!told || !s.alarm()) return;                    // he was asked about something else, or has measured the camera anew
  { std::lock_guard lock(s.alarm_mutex); s.accepted = told; }
  s.sheet.overhead_off = true;
  run.event(Event::KIND_PAGE, "goes on by a person's word: " + told->why + ". No page holds before the wrist cameras have read its stickers");
}

std::optional<std::string> Follower::still(double at_least_s, Run& run, const Stopping& asked) {
  auto& s = *impl_;
  const Stopping stopping = s.arm.standing(asked);
  struct Light { Run& run; ~Light() { run.sheet_away = false; } } light{run};
  run.sheet_away = true;
  const double began = s.arm.now();
  // The readings agree, back from the newest, long enough.
  const auto agree = [&](const std::vector<Seen>& seen, int count) {
    int same = 0;
    for (auto it = seen.rbegin(); it != seen.rend(); ++it) {
      if (between(&*it, seen.back()) == Lies::moved) return false;
      if (++same >= count && seen.back().taken_at - it->taken_at >= at_least_s) return s.arm.now() - seen.back().taken_at < kOld;
    }
    return false;
  };
  std::vector<Seen> above, close;                     // from above, and by the wrist from where the arm waits
  double sent = began;                                // the wrist camera's newest: without it no page is set up and no stroke followed
  const auto keep = [began](std::vector<Seen>& all, const Seen& seen) {
    if (seen.verdict != Verdict::too_few && seen.taken_at > (all.empty() ? began : all.back().taken_at)) all.push_back(seen);
  };
  for (double said = began;;) {
    if (stopping()) throw Cancelled{};
    if (!s.sheet.active()) {                          // nobody can see it: a while, as a person would wait
      if (s.arm.now() - began >= 5.0) return std::nullopt;
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      continue;
    }
    const auto alarm = s.alarm();
    if (alarm)
      if (const auto why = s.tell_alarm()) return why;
    if (alarm) above.clear();
    else keep(above, s.sheet.above(above.empty() ? began : above.back().taken_at, true));
    if (const auto frame = s.eyes.frame(kCamera, sent, 0.2, stopping)) {
      sent = frame->exposed_to;
      if (const auto q = s.arm.at(frame->joints_at())) keep(close, s.sheet.wrist(*frame, s.rig->kin->fk(*q), true));
    }
    const double now = s.arm.now();
    const bool silent = now - sent > kSilent;
    if (!alarm && !silent && sent > began && (agree(above, 5) || agree(close, 3))) return std::nullopt;
    if (silent && now - began > 60.0) return s.silence();   // no skin that comes back mends that
    if (now - said >= kSays) {
      said = now;
      const bool seen = std::any_of(above.begin(), above.end(), [&](const Seen& one) { return now - one.taken_at < kOld; });
      run.event(Event::KIND_PAGE, waits_for(seen ? "it has not lain still for " + std::to_string(int(now - began)) + " s"
                                                 : "the overhead camera sees fewer than two of its stickers"));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
}
}  // namespace tatbot::native
