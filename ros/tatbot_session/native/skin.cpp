#include "skin.hpp"
#include <algorithm>
#include <array>
#include <numeric>
#include <random>
#include <thread>
#include <boost/geometry.hpp>
#include <boost/geometry/geometries/point_xy.hpp>
#include <boost/geometry/geometries/polygon.hpp>
#include <Eigen/Geometry>
#include <tatbot_interfaces/msg/event.hpp>
#include "skin_view.hpp"
#include "tatbot_motion/clik_native.hpp"
#include "tatbot_motion/height_fit.hpp"
#include "tatbot_motion/page_surface.hpp"
#include "tatbot_motion/median.hpp"
#include "tatbot_motion/plan_native.hpp"
#include "tatbot_session/gauge.hpp"
#include "tatbot_session/geometry.hpp"
#include "tatbot_session/hold_checks.hpp"
#include "tatbot_session/page.hpp"

namespace tatbot::native {
namespace json = boost::json;
namespace geometry = boost::geometry;
using Event = tatbot_interfaces::msg::Event;
using End = Moved::End;
using Point = geometry::model::d2::point_xy<double>;
using Area = geometry::model::polygon<Point>;

namespace {
constexpr auto kCamera = wrist::Role::wrist_1;        // the one that steers. The other one's height is 1.4 to 2 mm off
constexpr double kSilent = 2.0;                       // s: so near the skin, no longer without a picture
constexpr int kSteps = 3;                             // down, at most, from where the hold started
constexpr double kAim = 0.0015;                       // m: a step that landed this far from its aim is not to be repeated
constexpr double kNear = 0.028;                       // m: a hold this close says how high the skin is here
constexpr double kBlind = 0.008;                      // m: how far under its start a set-up's first hold may look for skin it did not see
constexpr double kAside = 0.004;                      // m: where the skin is looked for when it does not read at the place itself
constexpr double kApart = 0.008;                      // m: two holds closer than this say the same
constexpr double kPatchRms = 0.0035, kPatchSpread = 0.005;   // m: a noisier patch stays out of the fit, its height stays in
constexpr double kPointWeight = 50.0;                 // of the height under the tip, against one point of the skin about it
constexpr int kPatch = 1500;                          // points kept of one reading
constexpr double kSoftest = 1.0;                      // of the fit: a softer one follows the holds' noise, and where no hold looked its
                                                      // waves bend the print's map, by 2.4 mm at the side of a limb

// What the pace allows. Some of it is in no YAML file.
struct Limits {
  double above, lift, settle;                         // m over the skin, m between two holds, s
  int frames, pool, holds;
  double spread, height, high, step, share, moved_spread, moved_skin, softest;
  explicit Limits(const Rig& rig) {
    const auto touch = YAML::Load(rig.motion_yaml)["touch"];
    const auto page = rig.stack["page"];
    above = touch["start_above_m"].as<double>(), lift = touch["lift_m"].as<double>(), settle = touch["settle_s"].as<double>();
    frames = page["surface"]["frames"].as<int>(15), pool = page["surface"]["pool"].as<int>(5), holds = page["surface"]["warmup_holds"].as<int>(5);
    spread = page["height"]["gauge_spread_m"].as<double>(0.0005), high = page["height"]["hold_high_accept_m"].as<double>(0.0);
    softest = page["surface"]["min_stiffness"].as<double>(kSoftest), step = rig.hold_step_m.value_or(0.005);
    height = 0.002, share = 0.020, moved_spread = 0.001, moved_skin = 0.005;
    for (const auto& [name, value] : tatbot_session::pace::executor_overrides(rig.pace)) {
      const double v = std::visit([](auto x) { return double(x); }, value);
      if (name == "HOLD_HEIGHT_M") height = v;
      if (name == "HOLD_SHARE_M") share = v;
      if (name == "MOVED_SPREAD_M") moved_spread = v;
      if (name == "MOVED_SKIN_M") moved_skin = v;
    }
    if (pool < 1 || frames < 2 * pool || holds < 1 || !(above > 0.0)) throw Refused("stack.yaml page.surface asks for no hold at all");
  }
  tatbot_session::GaugePolicy policy() const { return {above, spread, height, kAim, high, true, moved_spread >= 0.0025}; }
};

struct Look {                                         // one standstill
  std::vector<double> heights;
  double height, spread, turn_deg;
  Eigen::Vector3d point, normal;                      // base
  Eigen::MatrixX3d patch;                             // base
  Pose tip;
  Joints q;
  bool pen_seen;
  double white, blind, at;
  tatbot_session::GaugeReading reading() const { return {height, heights, spread, point}; }
};
struct Held { Eigen::Vector2d xy; Look look; int touch; };

json::array list(const Eigen::VectorXd& v) { return json::array(v.begin(), v.end()); }
json::array rows(const Pose& pose) {
  json::array out;
  for (int i = 0; i < 4; ++i) out.push_back(list(pose.row(i).transpose()));
  return out;
}
Eigen::Vector3d local(const Pose& base_from_page, const Eigen::Vector3d& point) {
  return base_from_page.topLeftCorner<3, 3>().transpose() * (point - base_from_page.topRightCorner<3, 1>());
}
Eigen::MatrixX3d local(const Pose& base_from_page, const Eigen::MatrixX3d& points) {
  return (points.rowwise() - base_from_page.topRightCorner<3, 1>().transpose()) * base_from_page.topLeftCorner<3, 3>();
}
bool firm(const Look& look, double spread) { return look.heights.size() >= 2 && look.reading().disagreement() <= spread; }
std::string mm(double metres) {
  char out[24];
  std::snprintf(out, sizeof out, "%.1f mm", metres * 1e3);
  return out;
}

std::optional<std::string> another_camera(const PenInView& pen, const wrist::Frame& frame) {
  if (pen.serial.empty() || frame.serial == pen.serial) return std::nullopt;
  return "the wrist camera " + frame.serial + " is not the one that was calibrated, " + pen.serial +
         ": measure it with `tatbot ros calib wristcam`";
}

void go(Arm& arm, const Motion& way, const Stopping& stopping) {
  Live live;
  const Moved moved = arm.send(way, {}, live, stopping);
  if (moved.end == End::cancelled) throw Cancelled{};
  if (moved.end == End::latched) throw Latched{moved.why};
  if (!moved.ok()) throw Refused(way.what + ": " + moved.why);
}

// Where to hold. The next stroke's start, then each time the point farthest from every hold so far: of what is still to draw,
// and when that is small, of the whole drawing. In the order the arm goes: from the page's middle on to the nearest each time,
// the start last, so that it ends over it.
std::vector<Eigen::Vector2d> places(const Rows& left_xy, const Rows& drawing_xy, int most) {
  std::vector<Eigen::Vector2d> chosen{left_xy.row(0).head<2>().transpose()};
  const auto off = [](const std::vector<Eigen::Vector2d>& from, const Eigen::Vector2d& at) {
    double out = std::numeric_limits<double>::infinity();
    for (const auto& p : from) out = std::min(out, (p - at).norm());
    return out;
  };
  for (const Rows* points : {&left_xy, &drawing_xy})
    while (int(chosen.size()) < most) {
      Eigen::Vector2d farthest = chosen.front();
      double far = 0.0;
      for (Eigen::Index i = 0; i < points->rows(); ++i) {
        const Eigen::Vector2d at = points->row(i).head<2>().transpose();
        if (const double here = off(chosen, at); here > far) far = here, farthest = at;
      }
      if (far <= kApart) break;
      chosen.push_back(farthest);
    }
  std::vector<Eigen::Vector2d> rest(chosen.begin() + 1, chosen.end()), order;
  while (!rest.empty()) {
    const auto next = std::min_element(rest.begin(), rest.end(), [&](const auto& a, const auto& b) {
      return order.empty() ? a.norm() < b.norm() : off(order, a) < off(order, b);
    });
    order.push_back(*next);
    rest.erase(next);
  }
  order.push_back(chosen.front());
  return order;
}

std::vector<Eigen::Vector3d> on_page(const Pose& page, const std::vector<Held>& held) {
  std::vector<Eigen::Vector3d> out;
  for (const auto& hold : held) out.push_back(local(page, hold.look.point));
  return out;
}

struct Fitted { tatbot_motion::MeasuredField field; Area measured; json::object report; std::optional<std::string> wrong; };

// The curve over the page through all holds: the height under each tip, and the skin the camera saw about it.
Fitted curve(const Pose& page, const std::vector<Held>& held, const Rows& drawing_xy, double softest) {
  const auto places = on_page(page, held);
  std::vector<Eigen::MatrixX3d> patches;
  std::vector<double> rough, missed;
  std::vector<bool> noisy;
  for (const auto& hold : held) {
    patches.push_back(local(page, hold.look.patch));
    const auto plane = tatbot_session::patch_local_plane(patches.back());
    rough.push_back(plane ? plane->second : std::numeric_limits<double>::infinity());
    noisy.push_back(rough.back() > kPatchRms || hold.look.spread > kPatchSpread);
  }
  if (std::count(noisy.begin(), noisy.end(), false) < 2) noisy.assign(held.size(), false);

  tatbot_motion::HeightPoints points;
  Eigen::Index n = 0;
  for (std::size_t i = 0; i < held.size(); ++i) n += 1 + (noisy[i] ? 0 : patches[i].rows());
  points.at.resize(n, 3), points.weight.resize(n);
  Eigen::Index at = 0;
  geometry::model::multi_point<Point> seen;
  for (std::size_t i = 0; i < held.size(); ++i) {
    points.at.row(at) = places[i].transpose(), points.weight[at++] = kPointWeight;
    const Eigen::Index more = noisy[i] ? 0 : patches[i].rows();
    points.at.middleRows(at, more) = patches[i].topRows(more), points.weight.segment(at, more).setOnes();
    at += more;
    points.hold.insert(points.hold.end(), std::size_t(more + 1), int(i));
  }
  for (const auto& p : points.at.rowwise()) seen.emplace_back(p.x(), p.y());

  Fitted out;
  tatbot_motion::HeightFit fit;
  try {
    fit = tatbot_motion::fit_height(points, softest);
  } catch (const std::invalid_argument& none) {
    out.wrong = none.what();
    return out;
  }
  geometry::convex_hull(seen, out.measured);
  json::array residual, foretold, plane_rms, dropped;
  for (std::size_t i = 0; i < held.size(); ++i) {
    const auto off = [&](const tatbot_motion::MeasuredField& field) {
      const tatbot_motion::RowMatX2d at = places[i].head<2>().transpose();
      return places[i].z() - tatbot_motion::heightfield_eval_grad(field.extent, field.coeffs, at).first[0];
    };
    residual.push_back(off(fit.field));
    missed.push_back(fit.without.empty() ? 0.0 : off(fit.without[i]));
    foretold.push_back(fit.without.empty() ? json::value() : json::value(missed.back()));
    plane_rms.push_back(std::isfinite(rough[i]) ? json::value(rough[i]) : json::value());
    if (noisy[i]) dropped.push_back(i);
  }
  // The others have to foretell it: a hold on the table, or on skin that moved, spoils the whole curve and shows only here.
  out.wrong = tatbot_session::hold_astray(places, missed);
  json::value drawn;
  if (drawing_xy.rows()) {
    const auto z = tatbot_motion::heightfield_eval_grad(fit.field.extent, fit.field.coeffs, drawing_xy.leftCols<2>()).first;
    drawn = json::array{z.minCoeff(), z.maxCoeff()};
  }
  const auto& extent = fit.field.extent;
  out.report = {{"stiffness", fit.field.stiffness}, {"points", n}, {"holds", held.size()}, {"residual_m", std::move(residual)},
                {"loo_m", std::move(foretold)}, {"hold_plane_rms_m", std::move(plane_rms)}, {"dropped_noisy_patches", std::move(dropped)},
                {"extent", json::array(extent.begin(), extent.end())}, {"drawing_m", std::move(drawn)}};
  out.field = std::move(fit.field);
  return out;
}
}  // namespace

struct Skinner::Impl {
  Arm& arm; const Moves& moves; const Eyes& eyes; std::shared_ptr<const Rig> rig;
  PenInView pen;                                      // of this goal's tool
  std::string run;                                    // whose the rest is
  std::atomic<bool> pen_seen{false};                  // in this run: from then on its calibrated place may stand in for it
  std::vector<Held> held;                             // of this set-up
  json::array tries;                                  // of this set-up, as written down
  int touches = 0;
  Rows drawing;
  Area measured;                                      // the part of the page a camera has seen: outside it the curve is a guess
  std::optional<Eigen::Vector3d> stood;               // where the last hold left the tip
  std::optional<Limits> limits;                       // of this goal
  double offset = 0.0;                                // the skin over the page that the cameras found
  double sigma = 0.002;

  Impl(Arm& arm, const Moves& moves, const Eyes& eyes, std::shared_ptr<const Rig> rig)
      : arm(arm), moves(moves), eyes(eyes), rig(std::move(rig)) {}

  void begin(const Run& now) {                        // a set-up: every older hold is void
    if (run != now.id()) run = now.id(), pen_seen = false;
    pen = PenInView::load(*rig, kCamera);
    limits.emplace(*rig);
    sigma = rig->stack["page"]["height"]["touch_sigma_m"].as<double>(0.002);
    held.clear(), tries.clear(), touches = 0, offset = 0.0, stood.reset(), measured.clear();
  }

  // The pen stands millimetres over skin, and where that lies nobody knows any more: up, however far off the page says it is.
  void rise(const Page& page, const Stopping& stopping) {
    try {
      go(arm, moves.lift(arm.measured(), page.base_from_page.block<3, 1>(0, 2), limits->lift), stopping);
    } catch (const Refused&) {                        // something is in the way up there
      if (const auto up = moves.off(arm.measured(), page)) go(arm, *up, stopping);
    }
  }
  template <class What>
  [[noreturn]] void give_up(const Page& page, What what, const Stopping& stopping) {
    rise(page, stopping);
    throw what;
  }

  // What the stickers say since then, and why the page does not hold any more. "": nobody saw the sheet anywhere else. Where the
  // arm hides too much of it, or a picture says that it moved, it is asked again from out of the overhead camera's sight: there it
  // sees what it saw at the set-up, and what it cannot tell then nobody can. Then back to the same joints, higher up.
  struct Word { Lies lies; std::string gone; };
  Word asked_again(const Page& page, const SheetLies& lies, double since, Run& run, const Stopping& stopping) {
    const auto asked = [&](double after) {
      Lies said = Lies::not_seen;
      for (const double now = arm.now(); lies && (said = lies(after)) == Lies::not_seen && arm.now() < now + 2.0;) {
        if (stopping()) throw Cancelled{};
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
      return said;
    };
    if (asked(since) == Lies::still) return {Lies::still, ""};
    run.event(Event::KIND_PAGE, "the stickers in the overhead camera's view do not say whether the sheet lay still: it looks again with the arm out of its way");
    rise(page, stopping);
    const Joints back = arm.measured();
    for (const auto& way : moves.clear_view(back, [&run](const std::string& why) { run.event(Event::KIND_PAGE, why); })) go(arm, way, stopping);
    const Lies said = asked(arm.now());
    if (said == Lies::moved) return {said, "the sheet moved"};
    if (said == Lies::not_seen) return {said, "the sheet went out of the overhead camera's sight"};
    try {                                             // it lies still, so straight down to there is as free as it was
      for (const auto& way : moves.over_the_top(arm.measured(), back, true)) go(arm, way, stopping);
    } catch (const Refused& why) {
      return {said, why.what()};
    }
    return {said, ""};
  }

  // For the camera, from higher up. The sheet may go meanwhile, so the page holds only by a picture from above, taken since.
  void wait_out(const Page& page, const SheetLies& lies, Run& run, const Stopping& stopping) {
    rise(page, stopping);
    eyes.need(kCamera, arm.now(), stopping);
    if (const auto why = asked_again(page, lies, arm.now(), run, stopping).gone; !why.empty())
      throw SetUpAgain{why + " while the wrist camera sent no picture"};
  }

  // The tip this high over the page, the pen square to it. From one hold to the next it goes up, over and down in one motion.
  // From anywhere else it goes up first: nobody knows how close the skin is there.
  void stand(const Page& page, const Eigen::Vector2d& xy, double height, const Stopping& stopping) {
    const Pose from = arm.tip();
    const Eigen::Vector3d up = page.base_from_page.block<3, 1>(0, 2), at = from.topRightCorner<3, 1>();
    const Pose to = tatbot_session::tool_down_pose(page.base_from_page, xy, height, from);
    const double turn = std::abs(Eigen::AngleAxisd(to.topLeftCorner<3, 3>() * from.topLeftCorner<3, 3>().transpose()).angle());
    const Eigen::Vector3d here = local(page.base_from_page, at);
    const bool at_hold = stood && (*stood - at).norm() < 0.002;
    std::vector<Eigen::Vector3d> via;
    if (turn > 0.01 || (!at_hold && here.z() < limits->above + limits->lift)) {
      go(arm, moves.lift(arm.measured(), up, limits->lift), stopping);
    } else if (at_hold && (here.head<2>() - xy).norm() > 0.002) {
      const auto over = tatbot_motion::hop_via_impl(at, up, to.topRightCorner<3, 1>(), up, limits->lift);
      for (const auto& p : over.rowwise()) via.push_back(p.transpose());
    }
    go(arm, moves.travel(arm.measured(), to, via), stopping);
    stood = to.topRightCorner<3, 1>();
  }

  // Frames of the arm at rest, pooled by fives: one height each. none: no skin read. Silent: the camera sent none for a while, or
  // each of them so late that nobody knows where the arm stood.
  struct Silent { std::string why; };
  std::optional<Look> look(const Page& page, const Stopping& stopping) {
    double after = arm.now() + limits->settle, came = after;
    Look out{};
    out.pen_seen = false, out.at = after;
    std::vector<Eigen::Vector3d> normals;
    std::vector<Eigen::MatrixX3d> patches;
    std::mt19937 any(0);
    for (int k = 0; k < limits->frames / limits->pool; ++k) {
      std::vector<wrist::FramePtr> frames;
      std::vector<Joints> joints;                     // asked for as each picture comes: the arm's way is known for a second only
      std::vector<std::uint16_t> stack;
      while (int(frames.size()) < limits->pool) {
        auto frame = eyes.frame(kCamera, after, kSilent, stopping);
        if (stopping()) throw Cancelled{};
        if (!frame) throw Silent{eyes.why(kCamera)};
        if (const auto why = another_camera(pen, *frame)) give_up(page, Refused(*why), stopping);
        if (!frames.empty() && frame->depth.size() != frames.front()->depth.size())
          give_up(page, Refused("the wrist camera changed its picture's size"), stopping);
        after = frame->exposed_from;
        const auto q = arm.at(frame->joints_at());
        if (!q) {
          arm.measured();                             // throws when nobody hears where the arm stands
          if (arm.now() - came > kSilent) throw Silent{wrist::late};
          continue;
        }
        came = arm.now();
        joints.push_back(*q);
        stack.insert(stack.end(), frame->depth.begin(), frame->depth.end());
        frames.push_back(std::move(frame));
      }
      const auto& middle = *frames[frames.size() / 2];
      std::vector<std::uint16_t> depth(middle.depth.size());
      tatbot_session::pool_depth_u16(stack.data(), int(frames.size()), depth.size(), 0.6, depth.data());
      const auto seen = skin_under(pen, middle, depth, pen_seen);
      if (!seen) continue;
      const Joints& q = joints[joints.size() / 2];
      const Pose tip = rig->kin->fk(q), camera = base_from_camera(*rig, kCamera, tip);
      out.tip = tip, out.q = q;
      out.heights.push_back(seen->height_m);
      normals.push_back(camera.topLeftCorner<3, 3>() * seen->normal);
      std::vector<Eigen::Index> all(std::size_t(seen->points.rows())), some;
      std::iota(all.begin(), all.end(), 0);
      std::sample(all.begin(), all.end(), std::back_inserter(some), kPatch, any);
      const Eigen::MatrixX3d kept = seen->points(some, Eigen::all);
      patches.push_back((kept * camera.topLeftCorner<3, 3>().transpose()).rowwise() + camera.topRightCorner<3, 1>().transpose());
      out.pen_seen = out.pen_seen || seen->pen_seen;
      out.white = std::max(out.white, seen->white), out.blind = std::max(out.blind, seen->blind);
    }
    if (out.heights.empty()) return std::nullopt;
    if (out.pen_seen) pen_seen = true;
    std::tie(out.height, out.spread) = tatbot_session::height_record(out.heights);
    out.normal.setZero();
    for (const auto& n : normals) out.normal += n / double(normals.size());
    out.normal.normalize();
    out.turn_deg = 0.0;
    for (const auto& n : normals) out.turn_deg = std::max(out.turn_deg, std::acos(std::min(1.0, n.dot(out.normal))) * 180.0 / M_PI);
    // Along the pen, which leans against the skin: that is where the tip comes down.
    const Eigen::Vector3d axis = out.tip.block<3, 1>(0, 2);
    out.point = out.tip.topRightCorner<3, 1>() + out.height / std::max(0.5, -out.normal.dot(axis)) * axis;
    Eigen::Index n = 0;
    for (const auto& patch : patches) n += patch.rows();
    out.patch.resize(n, 3), n = 0;
    for (const auto& patch : patches) out.patch.middleRows(n, patch.rows()) = patch, n += patch.rows();
    return out;
  }

  // `why_not`: it read skin, and this is why that counts for nothing.
  void write(const Page& page, int touch, int side, int step, const Eigen::Vector2d& xy, const std::optional<Look>& seen,
             const std::optional<std::string>& why_not, Run& run) {
    if (!seen) {
      run.event(Event::KIND_PAGE, "touch " + std::to_string(touch) + ": the wrist gauge made out no pen and paper");
      return;
    }
    char said[200];
    std::snprintf(said, sizeof said, "touch %d: the wrist gauge puts the paper %.1f mm under the tip, at (%.4f %.4f %.4f) m (%zu frames, spread %.1f mm)",
                  touch, seen->height * 1e3, seen->point.x(), seen->point.y(), seen->point.z(), seen->heights.size(), seen->spread * 1e3);
    run.event(Event::KIND_PAGE, said + (why_not ? ". Not used: " + *why_not : std::string()));
    json::object row{{"touch", touch}, {"t", seen->at}, {"xy", list(xy)}, {"tcp", rows(seen->tip)}, {"q", list(seen->q)},
        {"point", list(seen->point)}, {"height_m", seen->height}, {"spread_m", seen->spread}, {"frames", seen->heights.size()},
        {"heights_m", json::value_from(seen->heights)}, {"normal", list(seen->normal)}, {"normal_spread_deg", seen->turn_deg},
        {"tool_tilt_deg", std::acos(std::min(1.0, -seen->tip.block<3, 1>(0, 2).dot(page.base_from_page.block<3, 1>(0, 2)))) * 180.0 / M_PI},
        {"skin_saturated_share", seen->white}, {"skin_no_depth_share", seen->blind}, {"side_step", side}, {"height_step", step}};
    if (why_not) row["unused"] = true;
    if (!seen->pen_seen) row["pen_seen"] = false;
    tries.push_back(std::move(row));
  }

  // Over one place: look, go up at once when the skin is too close, down only on a firm reading. With no firm one at the end,
  // the same a little to one side, then to the other. none: no skin read here.
  std::optional<Held> hold(const Page& page, const Eigen::Vector2d& place, const SheetLies& lies, Run& run, const Stopping& stopping) {
    using Way = tatbot_session::GaugeApproach;
    const auto policy = limits->policy();
    const Eigen::Vector3d up = page.base_from_page.block<3, 1>(0, 2);
    const int touch = touches++;
    double from = start(page, place);
    for (int side = 0; side < 3; ++side) {
      const Eigen::Vector2d xy = place + Eigen::Vector2d(side == 0 ? 0.0 : side == 1 ? kAside : -kAside, 0.0);
      Way way(policy, from, std::max(0.0, from - limits->above), limits->step, kSteps, held.empty() ? kBlind : 0.0);
      std::optional<Look> before;
      for (bool again = true; again;) {
        const double lifted = way.lift;
        const int step = way.attempt;
        double since = 0.0;
        std::optional<Look> seen;
        for (const double began = arm.now();;) try {
          stand(page, xy, way.stand, stopping);
          since = arm.now();
          seen = look(page, stopping);
          break;
        } catch (const Silent& none) {                // waited for from higher up, and then the whole look is taken anew
          run.event(Event::KIND_PAGE, "waits higher up: " + none.why);
          wait_out(page, lies, run, stopping);
          if (arm.now() - began > 120.0)
            throw Refused(std::string("the skin's height cannot be read: camera wrist_1 stops sending, or sends too late, again and again. ") + wrist::mend);
        }
        // Only a picture of the stickers taken during this look says that they lay still in it. Where they cannot tell, that does
        // for a look that then counts for nothing: fit() asks once more at its end. `lower`: to go lower than before it does not do.
        const auto ask = [&](bool lower) {
          const Lies said = lies ? lies(since) : Lies::not_seen;
          return said == Lies::still || (said == Lies::cannot_tell && !lower) ? Word{said, ""} : asked_again(page, lies, since, run, stopping);
        };
        const bool with_pen = seen && before && tatbot_session::collar_reflection(before->reading(), seen->reading(), up, lifted);
        const double rose = seen && before ? std::abs((seen->point - before->point).dot(up)) : 0.0;
        const bool blind = !seen && way.lift > 0.0;
        // By "cannot tell" the fake arm's pen went 10 mm into skin that had leant up under it. Without a reading only a set-up's
        // first hold looks lower.
        const Word word = with_pen ? ask(true) : blind ? ask(held.empty()) : Word{Lies::still, ""};
        const bool collar = with_pen && word.lies == Lies::still && word.gone.empty();
        std::optional<std::string> skin_moved;        // off it, and everything afresh
        std::optional<std::string> why_not;           // this look counts for nothing
        if (collar) {
          why_not = "it rose " + mm(rose) + " with the pen while the sheet lay still: that is the pen's own collar";
        } else if (with_pen && word.lies == Lies::cannot_tell) {
          skin_moved = "the skin, or the pen's own collar, rose " + mm(rose) + " with the pen, and the stickers do not say which: more of them round the drawing would";
        } else if (with_pen) {
          skin_moved = "the skin moved " + mm(rose) + " while its height was read";
        } else if (blind && !word.gone.empty()) {
          skin_moved = word.gone + " while no skin was read under the pen";
        } else if (rose > limits->moved_skin) {
          why_not = "it reads " + mm(rose) + " from the look before, and the sheet lay still";
          if (!ask(false).gone.empty()) skin_moved = "the skin moved " + mm(rose) + " while its height was read";
        } else if (seen && seen->spread > limits->moved_spread && !policy.skip_watch(seen->reading(), step)) {
          why_not = mm(seen->spread) + " between the pictures of one hold";
          if (!ask(false).gone.empty()) skin_moved = "the skin moved while its height was read: " + *why_not;
        }
        if (skin_moved) why_not = skin_moved;
        const bool settled = !why_not && seen && firm(*seen, limits->spread);
        if (collar) again = way.observe(std::nullopt, Way::Blind::collar);
        else if (why_not) again = false;
        else if (seen) again = way.observe(seen->reading());
        else again = way.observe(std::nullopt, blind && word.lies == Lies::still ? Way::Blind::still : Way::Blind::unknown);
        if (!again && seen && !settled && !why_not) why_not = "its pictures do not agree";
        write(page, touch, side, step, xy, seen, why_not, run);
        if (skin_moved) give_up(page, SetUpAgain{*skin_moved}, stopping);
        if (!again && settled) return Held{xy, std::move(*seen), touch};
        before = collar ? std::nullopt : std::move(seen);
      }
      from = std::max(from, way.stand);
    }
    return std::nullopt;
  }

  // How high over the page the first look at a place is taken: over the skin that the holds close by foretell, else with room
  // to spare. The cameras read a limb up to 9 mm wrong, and its skin does not follow the page's plane.
  double start(const Page& page, const Eigen::Vector2d& xy) const {
    const Held* nearest = nullptr;
    double foretold = std::numeric_limits<double>::infinity(), skin = 0.0;
    for (const auto& hold : held) {
      const Eigen::Vector3d at = local(page.base_from_page, hold.look.point);
      if (!page.skin) skin = std::max(skin, at.z());
      const double apart = (hold.xy - xy).norm();
      if (apart >= kNear) continue;
      if (!nearest || apart < (nearest->xy - xy).norm()) nearest = &hold;
      // From the side of a limb the skin rises to its crown, and never above the plane that touches it at the hold.
      const Eigen::Vector3d normal = page.base_from_page.topLeftCorner<3, 3>().transpose() * hold.look.normal;
      foretold = std::min(foretold, at.z() - (xy - at.head<2>()).dot(normal.head<2>()) / std::max(0.5, normal.z()));
    }
    if (nearest) return std::max(foretold, local(page.base_from_page, nearest->look.point).z()) + limits->above + 0.0005;
    if (page.skin) {
      tatbot_motion::RowMatX2d at(1, 2);
      at << xy.transpose();
      skin = std::max(skin, tatbot_motion::heightfield_eval_grad(page.skin->field.extent, page.skin->field.coeffs, at).first[0]);
    }
    return skin + limits->above + (held.empty() ? 0.015 : 0.005);
  }

  void put(Page& page, Fitted fitted, Run& run) {     // the new curve on the page, and all of it written down
    auto record = page.record_json.empty() ? json::object{} : json::parse(page.record_json).as_object();
    int index = 0;
    if (const auto* old = record.if_contains("surface"); old && old->is_object()) index = old->at("field_index").to_number<int>() + 1;
    json::array touched, sources;
    for (const auto& hold : held) {
      touched.push_back({{"xy", list(hold.xy)}, {"tcp", rows(hold.look.tip)}, {"q", list(hold.look.q)}, {"contact", list(hold.look.point)},
                         {"method", "wrist gauge"}});
      sources.push_back({{"name", "touch " + std::to_string(hold.touch)}, {"offset_m", offset + local(page.base_from_page, hold.look.point).z()}, {"sigma_m", sigma}});
    }
    const Eigen::Vector3d up = page.base_from_page.block<3, 1>(0, 2), at = page.base_from_page.topRightCorner<3, 1>();
    record["plane"] = json::array{up.x(), up.y(), up.z(), -up.dot(at)};
    record["height"] = {{"offset_m", offset}, {"sigma_m", page.sigma_m}, {"sources", std::move(sources)}};
    record["touches"] = std::move(touched), record["gauge"] = tries;
    record["surface"] = {{"field", json::parse(tatbot_motion::to_json(fitted.field))}, {"report", std::move(fitted.report)}, {"field_index", index},
                         {"base_from_page", rows(page.base_from_page)}};
    page.skin = tatbot_motion::surface_of(fitted.field, page.base_from_page);
    page.measured = true, page.seen_at = arm.now();
    page.record_json = json::serialize(record);
    moves.limb().lies(page);
    measured = std::move(fitted.measured);
    const auto& drawn = record.at("surface").at("report").at("drawing_m");
    run.event(Event::KIND_PAGE, "the skin's curve through " + std::to_string(held.size()) + " holds" +
                                    (drawn.is_array() ? ", " + mm(drawn.at(1).as_double() - drawn.at(0).as_double()) + " of relief under the drawing" : ""));
  }
};

Skinner::Skinner(Arm& arm, const Moves& moves, const Eyes& eyes, std::shared_ptr<const Rig> rig)
    : impl_(std::make_shared<Impl>(arm, moves, eyes, std::move(rig))) {}

std::optional<std::string> Skinner::refuses(const Job&) const {
  PenInView pen;
  try {
    pen = PenInView::load(*impl_->rig, kCamera);
    Limits(*impl_->rig);
  } catch (const Refused& why) {
    return why.what();
  }
  const auto frame = impl_->eyes.frame(kCamera, impl_->arm.now() - 1.0, wrist::patience_s, {});
  return frame ? another_camera(pen, *frame) : impl_->eyes.why(kCamera);
}

Page Skinner::fit(const Page& rough, const Rows& drawing_xy, const Rows& left_xy, const SheetLies& lies, Run& run, const Stopping& stopping) {
  auto& s = *impl_;
  if (!left_xy.rows()) throw Refused("nothing is left to draw");
  s.begin(run);
  s.drawing = drawing_xy;
  Page page = rough;
  page.skin.reset();
  const auto at = places(left_xy, drawing_xy, s.limits->holds);
  for (std::size_t i = 0; i < at.size(); ++i) {
    auto held = s.hold(page, at[i], lies, run, stopping);
    if (held) s.held.push_back(std::move(*held));
    else if (i + 1 == at.size()) s.give_up(page, SetUpAgain{"no skin was read where the next stroke starts: nothing is drawn there"}, stopping);
  }
  // Seen from above it may have moved so slowly that no single hold showed it.
  if (const auto why = s.asked_again(page, lies, s.arm.now(), run, stopping).gone; !why.empty()) throw SetUpAgain{why + " while its skin was read"};
  std::vector<Eigen::Vector2d> read;
  for (const auto& hold : s.held) read.push_back(hold.xy);
  if (const auto why = tatbot_session::holds_missing(at, read)) s.give_up(page, SetUpAgain{*why}, stopping);
  if (const auto why = tatbot_session::holds_apart(on_page(page.base_from_page, s.held))) s.give_up(page, SetUpAgain{*why}, stopping);
  // The stickers say how the page lies, the holds only how high.
  for (const auto& hold : s.held) s.offset += local(page.base_from_page, hold.look.point).z() / double(s.held.size());
  page.base_from_page.topRightCorner<3, 1>() += s.offset * page.base_from_page.block<3, 1>(0, 2);
  page.sigma_m = s.sigma / std::sqrt(double(s.held.size()));
  auto fitted = curve(page.base_from_page, s.held, drawing_xy, s.limits->softest);
  if (fitted.wrong) s.give_up(page, SetUpAgain{*fitted.wrong}, stopping);
  s.put(page, std::move(fitted), run);
  return page;
}

void Skinner::cover(Page& page, const Rows& left_of_stroke_xy, const SheetLies& lies, Run& run, const Stopping& stopping) {
  auto& s = *impl_;
  if (!page.skin || !left_of_stroke_xy.rows() || !s.limits) return;
  const Eigen::Vector2d at = left_of_stroke_xy.row(0).head<2>().transpose();
  for (const auto& hold : s.held)
    if ((hold.xy - at).norm() <= s.limits->share) return;
  auto held = s.hold(page, at, lies, run, stopping);
  if (!held) s.give_up(page, SetUpAgain{"no skin was read where the next stroke starts: nothing is drawn there"}, stopping);
  // Where the wrist has read this skin before, it has to be where it was.
  if (geometry::covered_by(Point(held->xy.x(), held->xy.y()), s.measured))
    if (const double off = over(page, held->look.point).height_m; std::abs(off) > s.limits->moved_skin)
      s.give_up(page, SetUpAgain{"the skin is " + mm(std::abs(off)) + " from where it was read before"}, stopping);
  s.held.push_back(std::move(*held));
  if (const auto why = tatbot_session::holds_apart(on_page(page.base_from_page, s.held))) s.give_up(page, SetUpAgain{*why}, stopping);
  auto fitted = curve(page.base_from_page, s.held, s.drawing, s.limits->softest);
  if (fitted.wrong) s.give_up(page, SetUpAgain{*fitted.wrong}, stopping);
  s.put(page, std::move(fitted), run);
  run.file("page.json", tatbot_session::artifact_json(json::parse(page.record_json)));
  run.row("page", "", {}, {}, {{"page", json::parse(page.record_json)}});
}

std::optional<Gap> Skinner::gap(const Page& page, const Pose& back, const wrist::Frame& frame, const Pose& tip) const {
  const auto& s = *impl_;
  if (!page.skin || frame.role != kCamera || s.measured.outer().empty()) return std::nullopt;
  const auto seen = skin_under(s.pen, frame, frame.depth, s.pen_seen);
  if (!seen) return std::nullopt;
  // The skin about the tip, not right under it, where the pen's edges smear into the depth.
  const auto ring = tatbot_session::ring_filter(seen->points, seen->foot, seen->normal, 0.008, 0.020);
  if (ring.rows() < 50) return std::nullopt;
  const Pose camera = base_from_camera(*s.rig, kCamera, tip), to_fit = back * camera;
  std::vector<double> over_it;
  for (const auto& p : ring.rowwise()) {
    const Eigen::Vector3d at = to_fit.topLeftCorner<3, 3>() * p.transpose() + to_fit.topRightCorner<3, 1>();
    const Eigen::Vector3d on_page = local(page.skin->base, at);
    if (geometry::covered_by(Point(on_page.x(), on_page.y()), s.measured)) over_it.push_back(over(page, at).height_m);
  }
  Gap out;
  out.outside = over_it.size() < 50;
  if (out.outside) return out;
  out.over_m = tatbot_motion::median_or_zero(std::move(over_it));
  const Eigen::Vector3d foot = camera.topLeftCorner<3, 3>() * seen->foot + camera.topRightCorner<3, 1>();
  out.tilt_rad = std::acos(std::clamp(over(page, foot).up.dot(camera.topLeftCorner<3, 3>() * seen->normal), -1.0, 1.0));
  return out;
}
}  // namespace tatbot::native
