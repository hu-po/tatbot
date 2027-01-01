#include "stroke.hpp"
#include <algorithm>
#include <condition_variable>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <Eigen/Geometry>
#include <tatbot_interfaces/msg/event.hpp>
#include "tatbot_motion/clik_native.hpp"
#include "tatbot_motion/dispatch.hpp"
#include "tatbot_motion/trim_native.hpp"
#include "tatbot_session/journal.hpp"
#include "tatbot_session/measured_page.hpp"
#include "tatbot_session/stroke_ticker.hpp"

namespace tatbot::native {
namespace json = boost::json;
namespace {
constexpr Eigen::Index kDraw = 5;                     // Draw.action PHASE_DRAW, as the planner numbers its legs
constexpr double kSampled = 0.05;                     // s between two points of the ledger's line
constexpr double kOffer = 2.0;                        // s before the splice the next stroke is offered: from then on no key and no
                                                      // reading of the skin reaches the running one, so not earlier
constexpr double kRose = 0.001;                       // m: skin that came up by more has the next stroke planned again, at every pace. A
                                                      // marker rides up with it but for that much, and the next would start without
using Event = tatbot_interfaces::msg::Event;
using Steady = std::chrono::steady_clock;

std::string text(const json::object& of, const char* key) {
  const auto* value = of.if_contains(key);
  return value && value->is_string() ? std::string(value->as_string()) : "";
}
double number(const json::object& of, const char* key) {
  const auto* value = of.if_contains(key);
  return value && value->is_number() ? value->to_number<double>() : 0.0;
}
bool yes(const json::object& of, const char* key) {
  const auto* value = of.if_contains(key);
  return value && value->is_bool() && value->get_bool();
}

bool draws(const std::string& kind) { return kind == "stroke" || kind == "stipple"; }

// Turning it about its own axis changes nothing on the skin. Unknown means not round: a magnum would draw another line.
bool is_round(const Rig& rig) {
  const auto sheet = YAML::LoadFile(rig.repo + "/config/tools/" + rig.fitted.tool_id + ".yaml");
  if (const auto said = sheet["round_about_axis"]; said && !said.IsNull()) return said.as<bool>();
  std::ifstream needles(rig.repo + "/config/sim2/tools/" + rig.fitted.tool_id + ".yaml");   // not quite YAML: line by line
  for (std::string line; std::getline(needles, line);)
    if (line.rfind("grouping:", 0) == 0) return line.find("round") != std::string::npos;
  return rig.tool_kind == "marker";
}

Rows stack(const std::vector<Eigen::Vector2d>& points) {
  Rows out(points.size(), 2);
  for (std::size_t i = 0; i < points.size(); ++i) out.row(Eigen::Index(i)) = points[i].transpose();
  return out;
}
}  // namespace

tatbot_motion::RowMatX2d carried(const Page& page, const Rows& points, const Shift& shift) {
  if (shift.in_plane.isIdentity(0.0)) return points;
  return on_print(page, ((shift.in_plane.topLeftCorner<2, 2>() * on_plane(page, points).transpose()).colwise() + shift.in_plane.topRightCorner<2, 1>()).transpose());
}

json::object drawn_line(const Rig& rig, const Page& on, const Track& track) {
  std::vector<tatbot_session::StrokeObservation> seen;
  for (std::size_t i = 0; i < track.size(); ++i) {
    const auto& at = track[i];
    const bool last = i + 1 == track.size() || !track[i + 1].pen_down;
    if (at.pen_down && (seen.empty() || last || at.time - seen.back().stamp >= kSampled)) seen.push_back({at.time, at.q, at.arc_m});
  }
  tatbot_session::MeasuredLine line;
  const auto& kin = *rig.kin;
  const tatbot_motion::DispatchModel model(kin.revolute_indices(), [&kin](const Eigen::VectorXd& q) -> Eigen::Vector3d { return kin.fk(q).topRightCorner<3, 1>(); });
  tatbot_session::append_stroke_samples(line, tatbot_session::project_stroke_samples(seen, model,
      (on.skin ? on.skin->base : on.base_from_page).inverse(), on.skin ? &on.skin->field : nullptr));
  return line.row();
}

json::object correction(const Page& page, const Shift& shift, const Rows& points) {
  if (shift.in_plane.isIdentity(0.0)) return {};
  const tatbot_motion::RowMatX2d now = carried(page, points, shift), by = now - points;
  const Eigen::Matrix3d back = Eigen::umeyama(now.transpose(), points.leftCols<2>().transpose(), false);   // the one move nearest to it
  const Eigen::RowVector2d mean = by.colwise().mean();
  return tatbot_session::StrokeCorrection{{mean.x(), mean.y()}, by.rowwise().norm().maxCoeff(),
      {{{back(0, 0), back(0, 1), back(0, 2)}, {back(1, 0), back(1, 1), back(1, 2)}}}}.row();
}

struct Strokes::Impl {
  std::shared_ptr<const Rig> rig;
  std::shared_ptr<const Scene> scene;
  std::optional<tatbot_session::SavedStrokeSession> session;
  struct Op {
    std::string kind;
    Rows points;                                      // a closed line's come back to the first
    Eigen::Index design = 0;                          // how many the program has
    double dwell_s = 0.0, hop_m = 0.0;                // dots (stipple). How far along them, or along a scan, is a number, not metres
    bool dots() const { return kind == "stipple"; }
  };
  std::map<std::string, Op> ops;                      // the scan's too
  std::vector<std::string> order;
  std::set<std::string> cut;                          // both parts of a line that the compiler cut in two: no light gap between them
  bool round = false;
  struct Sent {
    Motion motion;
    double length_m, from_arc_m;
    std::optional<Eigen::Index> finish_knot;
    std::string ends;
    Page page;
  };

  // Of the three below: the keys, the main thread and the one that plans ahead.
  mutable std::mutex mutex;
  std::map<std::string, Sent> plans;                  // what was planned last for each op
  double trim_m = 0.0;                                // one tool is fitted for the whole program, so there is one trim
  Run* run = nullptr;
  // How high over its stroke height the pen goes for a trim.
  struct Ride {
    double over_m = 0.0, least_m = -std::numeric_limits<double>::infinity();
    double at(double trim) const { return std::max(trim + over_m, least_m); }
  };
  struct Riding { std::shared_ptr<Live> live; std::string op, resource; double planned_m = 0.0; Ride ride; } riding;
  // The depth hold: once for the cartridge, before the first stroke it draws from its start.
  struct Hold {
    bool asked = false, taken = false, standing = false;   // by the program; its depth is known; the pen is at it now
    bool needles = false;                             // every needle has one, asked for or not: the program is for a person's skin
    double from_m = 0.0;                              // the trim it began with: `reset` goes back there, 0 is in the skin
    Steady::time_point began, down;                   // down: when the pen has arrived, and there is a depth to take
    Motion motion;                                    // the window sent last. It ends standing on its first drawn knot
  } holding;

  std::thread ahead;
  std::mutex ahead_mutex;
  std::condition_variable ahead_ended;
  bool enough = false;
  bool pause(int ms) {                                // the thread's, between two looks. false: nobody wants its plan any more
    std::unique_lock lock(ahead_mutex);
    return !ahead_ended.wait_for(lock, std::chrono::milliseconds(ms), [this] { return enough; });
  }
  void end_ahead() {                                  // it plans with the same session as the main thread: one of them at a time
    {
      std::lock_guard lock(ahead_mutex);
      enough = true;
    }
    ahead_ended.notify_all();
    if (ahead.joinable()) ahead.join();
  }
  ~Impl() { end_ahead(); }

  Sent sent(const std::string& op) const {
    std::lock_guard lock(mutex);
    return plans.at(op);
  }
  void ride() const {                                 // under the mutex: Live counts from what the plan was raised by
    if (riding.live) riding.live->raise(Live::By::keys, riding.ride.at(trim_m) - riding.planned_m);
  }

  // The planner's session knows strokes only. For dots it gets a stroke through them, which says the pen, the height and the page.
  static std::string as_strokes(const std::string& program_json) {
    auto program = json::parse(program_json);
    for (auto& value : program.at("ops").as_array()) {
      auto& op = value.as_object();
      if (text(op, "op") != "stipple") continue;
      op["op"] = "stroke";
      auto& points = op.at("points_m").as_array();
      auto next = points.back();
      next.at(0) = next.at(0).to_number<double>() + 1e-4;
      points.push_back(std::move(next));               // one dot alone is no line
      for (const char* key : {"dwell_s", "hop_m"}) op.erase(key);
    }
    return json::serialize(program);
  }
  bool machine() const { return rig->stack["machine"]["switch"].as<std::string>("none") != "none"; }
  void read(const std::string& program_json) {
    ops.clear(), order.clear(), cut.clear();
    const auto program = json::parse(program_json);
    for (const auto& value : program.at("ops").as_array()) {
      const auto& op = value.as_object();
      const auto* points = op.if_contains("points_m");
      std::vector<Eigen::Vector2d> xy;
      if (points && points->is_array())
        for (const auto& point : points->as_array()) xy.emplace_back(point.at(0).to_number<double>(), point.at(1).to_number<double>());
      const auto design = Eigen::Index(xy.size());
      if (yes(op, "closed") && !xy.empty() && xy.front() != xy.back()) xy.push_back(xy.front());
      const auto id = text(op, "id");
      if (yes(op, "continues") && !order.empty()) cut.insert({order.back(), id});
      ops[id] = {text(op, "op"), stack(xy), design, op.contains("dwell_s") ? number(op, "dwell_s") : 0.06,
                 op.contains("hop_m") ? number(op, "hop_m") : 0.003};
      order.push_back(id);
    }
  }
  tatbot_session::ResolvedResource resource(const std::string& op) const {
    return session->resolve_resource(session->resource_id_for(op).value(), rig->fitted, rig->tool, machine());
  }
  bool fitted(const std::string& op) const {          // else it is a later cartridge's, after a person has changed it
    return session->program().resources.at(session->resource_id_for(op).value()).tool.name == rig->fitted.tool_id;
  }
  static double skin(const Shift& shift) { return std::max(0.0, shift.rise_m); }   // up where it stands higher. Never down because it sank
  std::optional<double> cap(const tatbot_session::ResolvedResource& with, double rise_m) const {   // none: a marker
    if (!with.pen.machine() || !with.pen.reach_m) return std::nullopt;
    return rig->stack["page"]["surface"]["rigid"]["trim_stop_m"].as<double>(0.0025) + std::max(0.0, -rise_m);
  }
  // A needle draws no deeper than its cap. In its depth hold it does not come near the skin at all: the machine is off, and it stands
  // a little over where it would draw, or as far over the skin as its needles reach and a bit more, whichever is higher.
  Ride ride(const tatbot_session::ResolvedResource& with, double rise_m, bool stands) const {
    const auto deepest = cap(with, rise_m);
    if (!deepest) return {};
    if (!stands) return {0.0, -*deepest};
    const auto hold = hold_yaml();
    const double over = hold["preview_lift_m"].as<double>(0.001);
    return {over, std::max(over - *deepest, *with.pen.reach_m + hold["preview_clearance_m"].as<double>(0.0027) - with.pen.height_m)};
  }
  // How high the keys take the pen. Further in a depth hold, and after a depth taken up there: where the skin stands higher than it
  // was fitted, the tip is in it at the trim a hold starts with.
  double highest(double trim, bool stands) const {
    const double limit = rig->motion.trim_limit_m;
    return stands || trim > limit + 1e-9 ? std::max(limit, hold_yaml()["up_limit_m"].as<double>(0.0)) : limit;
  }
  YAML::Node hold_yaml() const { return YAML::Load(rig->motion_yaml)["pen"]["trim"]["hold"]; }
  // Its depth is not known yet, and it wants one: then the pen stands over the skin first. A pen that never meets the skin has none.
  bool wants_hold(const std::string& op) const {
    if (holding.taken || !(holding.asked || holding.needles) || !fitted(op)) return false;
    const auto with = resource(op);
    return with.effective_motion.pen_mode != "hover" && (holding.asked || cap(with, 0.0));
  }
  tatbot_motion::StrokeOptions options(const StrokeAsk& ask, const tatbot_session::ResolvedResource& with, const Ride& ride) const {
    tatbot_motion::StrokeOptions out;
    out.base_from_page = ask.page.base_from_page;
    out.surface = ask.page.skin;
    out.pen = with.pen;
    out.pen.height_m += ride.at(ask.raise_m) + skin(ask.shift);
    const auto program = tatbot_session::ProgramSnapshot::from_bytes(rig->program_json);
    if (const auto own = program->stroke_speeds().find(ask.op); own != program->stroke_speeds().end()) out.speed_m_s = own->second;
    out.from_arc_m = ops.at(ask.op).dots() ? 0.0 : ask.from_arc_m;
    out.clear_m = ask.page.clear_m;
    out.max_depth_m = std::max(0.0, rig->motion.max_depth_below_surface_m - skin(ask.shift));
    out.hop_from_fly = ask.joins_at.has_value();
    out.free_yaw_fallback = round && !session->settings().heading_requested;
    return out;
  }
  Motion plan(const StrokeAsk& ask, bool stands = false);   // stands: for a depth hold
  Motion plan_dots(const StrokeAsk& ask, const tatbot_session::ResolvedResource& with, const Ride& ride);
  // What both kinds of plan have to pass, and what the arm needs to know of them.
  Motion checked(const StrokeAsk& ask, const Ride& ride, tatbot_motion::SolveResult plan, const std::optional<double>& min_height) const;
  double window_s() const { return hold_yaml()["window_s"].as<double>(60.0); }
  template <class Index>
  static void repeat(tatbot_motion::SolveResult& plan, const Index& rows, const Eigen::VectorXd& times, const Rows& qd) {
    const auto pick = [&](auto& of) { of = std::decay_t<decltype(of)>(of(rows, Eigen::all)); };
    pick(plan.knots.q), pick(plan.knots.tip), pick(*plan.knots.dq_dh), pick(*plan.knots.axis), pick(plan.phase), pick(plan.arc);
    plan.knots.qd = qd, plan.times = times;
    plan.fly_end.reset();
  }
  // The next window, from where the pen stands now: the keys and the skin raised it over what the last one was planned with.
  Motion stay(const Motion& standing, const Joints& here) const {
    Motion out = standing;
    auto& plan = out.plan;
    const auto last = plan.times.size() - 1;
    const Eigen::Index n = Eigen::Index(std::round(window_s() * rig->knot_rate_hz)) + 1;
    const Eigen::RowVector3d tip = rig->kin->fk(here).topRightCorner<3, 1>().transpose();
    const double higher = (tip - plan.knots.tip.row(last)).dot(plan.knots.axis->row(last));
    repeat(plan, Eigen::VectorXi::Constant(n, int(last)), Eigen::VectorXd::LinSpaced(n, 0.0, double(n - 1) / rig->knot_rate_hz),
           Rows::Zero(n, here.size()));
    plan.knots.q.rowwise() = here.transpose(), plan.knots.tip.rowwise() = tip;
    out.plan_raised_m += higher, out.room_down_m = std::max(0.0, out.room_down_m + higher);
    return out;
  }
  // What this sitting draws needs the fitted tool. It ends where a person changes the cartridge, so later strokes may need another.
  std::optional<std::string> other_tool(const json::object& root, const std::string& from_op,
                                        const std::function<bool(const std::string&)>& over) const {
    std::map<std::string, std::string> tool;
    for (const auto& value : root.at("resources").as_array())
      tool[text(value.as_object(), "id")] = text(value.at("tool").as_object(), "id");
    bool begun = from_op.empty(), first = true;
    for (const auto& value : root.at("ops").as_array()) {
      const auto& op = value.as_object();
      const auto id = text(op, "id"), kind = text(op, "op");
      if (!(begun |= id == from_op) || over(id) || !(draws(kind) || kind == "tool_change")) continue;
      const auto with = text(op, "resource_id");
      const auto& needs = tool[with];
      if (needs != rig->fitted.tool_id) {
        if (kind == "tool_change" && !first) return std::nullopt;
        return with + " needs the " + needs + ", but the " + rig->fitted.tool_id + " is fitted: `tatbot ros cartridge fit " + needs + "`";
      }
      first = false;
    }
    return std::nullopt;
  }
  // The design where the skin carried it. none: it did not move.
  std::optional<tatbot_motion::RowMatX2d> moved(const StrokeAsk& ask) const {
    const auto& op = ops.at(ask.op);
    if (ask.shift.in_plane.isIdentity(0.0) || op.dots()) return std::nullopt;
    return carried(ask.page, op.points.topRows(op.design), ask.shift);
  }
  // The dots still to make, where the skin carried them.
  tatbot_motion::RowMatX2d dots(const StrokeAsk& ask) const {
    const Rows& all = ops.at(ask.op).points;
    const auto from = std::clamp<Eigen::Index>(Eigen::Index(ask.from_arc_m), 0, all.rows() - 1);
    return carried(ask.page, all.bottomRows(all.rows() - from), ask.shift);
  }
};

Strokes::Strokes(std::shared_ptr<const Rig> rig, std::shared_ptr<const Scene> scene)
    : impl_(std::make_shared<Impl>()) {
  impl_->rig = std::move(rig), impl_->scene = std::move(scene);
}

std::optional<std::string> Strokes::refuses(const Job& job) const {
  const auto& s = *impl_;
  const auto root = json::parse(job.program->utf8_document()).as_object();
  std::map<std::string, json::object> resources;
  for (const auto& value : root.at("resources").as_array()) resources[text(value.as_object(), "id")] = value.as_object();
  tatbot_session::ProgramBounds bounds;
  bool any = false;
  for (const auto& value : root.at("ops").as_array()) {
    const auto& op = value.as_object();
    if (!draws(text(op, "op"))) continue;
    any = true;
    const auto id = text(op, "id");
    const auto with = resources.find(text(op, "resource_id"));
    if (with == resources.end()) return id + " names a resource the program does not have";
    const auto& tool = with->second.at("tool").as_object();
    for (const auto& point : op.at("points_m").as_array())
      bounds.include({point.at(0).to_number<double>(), point.at(1).to_number<double>()}, number(tool, "line_width_m"), number(op, "generation_width_m"));
  }
  if (!any) return std::nullopt;
  if (!job.resume)                                    // a resume: begin() reads in the ledger what is left
    if (auto why = s.other_tool(root, job.from_op, [](const std::string&) { return false; })) return why;
  if (const double trim = number(root, "start_trim_m"); !(trim >= -s.rig->motion.trim_limit_m && trim <= s.highest(0.0, yes(root, "depth_hold"))))
    return "start_trim_m is past the pen's trim limit";
  // Off the print is off the skin. A page of stickers without a clear size has no edge.
  const auto* own = root.if_contains("page");
  const json::object none, &page = own && own->is_object() ? own->as_object() : none;
  const auto size = [&](const char* key) -> std::optional<tatbot_session::ProgramBounds::XY> {
    const auto* two = page.if_contains(key);
    if (!two || !two->is_array()) return std::nullopt;
    return tatbot_session::ProgramBounds::XY{two->at(0).to_number<double>(), two->at(1).to_number<double>()};
  };
  const bool stickers = text(page, "kind") == "constellation";
  const auto stack = [&](const char* key) { return s.rig->stack["page"][key].as<tatbot_session::ProgramBounds::XY>(); };
  if (const auto clear = size("clear_m"); !stickers || clear)
    if (auto why = stickers ? bounds.off_print(*clear, size("size_m").value_or(stack("size_m")), "program.page")
                            : bounds.off_print(stack("clear_m"), stack("size_m"), "stack.yaml"))
      return why;
  try {                                               // the pen modes, as the planner will read them
    Impl trial;
    trial.rig = s.rig;
    trial.session.emplace(Impl::as_strokes(job.program->utf8_document()), s.rig->motion, s.rig->stack_yaml);
    const double trim = number(root, "start_trim_m"), bound = s.rig->motion.max_depth_below_surface_m;
    for (const auto& op : job.ops()) {
      if (!draws(op.kind)) continue;
      if (!trial.fitted(op.id)) continue;             // begin() of the run that has it fitted
      // The plan's own check comes after the touches. A pen that would ride under the bound everywhere is known now.
      const auto with = trial.resource(op.id);
      if (const double deep = -(with.pen.height_m + trial.ride(with, 0.0, false).at(trim)); deep > bound + 1e-9) {
        char said[200];
        std::snprintf(said, sizeof said, "%s would press the tip %.2f mm deep, past the depth bound of %.2f mm (motion.yaml "
                      "safety.max_depth_below_surface_m)", op.id.c_str(), deep * 1e3, bound * 1e3);
        return said;
      }
    }
  } catch (const std::invalid_argument& no) {
    return no.what();
  }
  return std::nullopt;
}

void Strokes::begin(const Job& job, Run& run) {
  auto& s = *impl_;
  const auto over = [&run](const std::string& op) { const auto was = run.status(op); return was == "done" || was == "skipped"; };
  if (const auto why = s.other_tool(json::parse(job.program->utf8_document()).as_object(), job.from_op, over)) throw Refused(*why);
  s.end_ahead();
  std::lock_guard lock(s.mutex);
  s.run = &run;
  s.session.emplace(Impl::as_strokes(s.rig->program_json), s.rig->motion, s.rig->stack_yaml);
  s.read(s.rig->program_json);
  s.round = is_round(*s.rig);
  const auto program = json::parse(job.program->utf8_document()).as_object();
  const auto& cartridge = s.rig->fitted.tool_id;
  bool kept = false;
  s.riding = {}, s.holding = {};
  s.holding.asked = yes(program, "depth_hold");
  for (const auto& skin : s.hold_yaml()["substrates"]) s.holding.needles |= skin.as<std::string>() == text(program, "substrate");
  const auto ledger = run.ledger();
  for (std::size_t from = 0, to; from < ledger.size(); from = to + 1) {
    to = std::min(ledger.find('\n', from), ledger.size());
    boost::system::error_code torn;
    const auto row = json::parse(std::string_view(ledger).substr(from, to - from), torn);
    if (torn || !row.is_object() || text(row.as_object(), "cartridge") != cartridge) continue;
    const auto event = text(row.as_object(), "event");
    if (event == "pen_trim") s.trim_m = number(row.as_object(), "trim_m"), kept = true;
    if (event == "depth_hold") s.holding.taken |= text(row.as_object(), "state") == "taken";
  }
  json::object row{{"cartridge", cartridge}, {"start", true}};
  std::vector<std::string> mine;                      // of the cartridge that is on the arm
  for (const auto& op : job.ops()) if (draws(op.kind) && s.fitted(op.id)) mine.push_back(op.id);
  const auto held = std::find_if(mine.begin(), mine.end(), [&s](const auto& op) { return s.wants_hold(op); });
  if (!kept) {
    s.trim_m = number(program, "start_trim_m");
    if (const auto* own = program.if_contains("start_trim_m"); held != mine.end() && !(own && own->is_number()))
      s.trim_m = s.hold_yaml()["start_m"].as<double>(0.004), row["resource"] = s.resource(*held).resource_id;   // over the skin: the keys lower it
  }
  if (s.holding.asked && !s.holding.taken && held == mine.end() && !mine.empty())
    run.event(Event::KIND_PEN_TRIM, "no depth hold: the pen stays over the skin all the way, so there is no depth to take");
  row["trim_m"] = s.trim_m;
  for (const auto& op : mine) {
    if (const auto cap = s.cap(s.resource(op), 0.0); cap && s.trim_m < -*cap) {
      row["eased_from_m"] = s.trim_m;
      row["trim_m"] = s.trim_m = -*cap;
      kept = false;
    }
  }
  if (!kept && (s.trim_m != 0.0 || row.contains("eased_from_m"))) run.row("pen_trim", "", {}, {}, row);
}

Rows Strokes::drawing(const Job&) const {
  std::vector<Eigen::Vector2d> out;
  for (const auto& [id, op] : impl_->ops)
    for (const auto& point : op.points.rowwise()) out.push_back(point.transpose());
  return stack(out);
}

Rows Strokes::left(const Job&, const Run& run) const {
  std::vector<Eigen::Vector2d> out;
  for (const auto& id : impl_->order) {
    const auto status = run.status(id);
    if (status == "done" || status == "skipped" || !impl_->ops.at(id).points.rows()) continue;
    const Rows rest = points(id, run.arc(id));
    for (const auto& point : rest.rowwise()) out.push_back(point.transpose());
  }
  return stack(out);
}

Rows Strokes::points(const std::string& op, double from_arc_m) const {
  const Rows& all = impl_->ops.at(op).points;
  if (!(from_arc_m > 0.0)) return all;
  if (impl_->ops.at(op).kind != "stroke") return all.bottomRows(std::max<Eigen::Index>(1, all.rows() - Eigen::Index(from_arc_m)));
  std::vector<Eigen::Vector2d> out;
  double arc = 0.0;
  for (Eigen::Index i = 1; i < all.rows(); ++i) {
    const double leg = (all.row(i) - all.row(i - 1)).norm();
    if (out.empty() && arc + leg > from_arc_m)
      out.push_back((all.row(i - 1) + (from_arc_m - arc) / leg * (all.row(i) - all.row(i - 1))).transpose());
    if (!out.empty()) out.push_back(all.row(i).transpose());
    arc += leg;
  }
  return out.empty() ? Rows(all.bottomRows(std::min<Eigen::Index>(1, all.rows()))) : stack(out);
}

// Only straight into the very next stroke, with the same ink, and with enough of it for both. Where a followed sheet is looked at
// over every start, the pen has to come up. Where not, prepare() asks for a reading during this stroke.
bool Strokes::joined(const Job& job, std::size_t stroke, double ink_left_m) const {
  const auto& s = *impl_;
  const auto& ops = job.ops();
  if (stroke + 1 >= ops.size() || ops[stroke].kind != "stroke" || ops[stroke + 1].kind != "stroke") return false;
  if (ops[stroke].resource != ops[stroke + 1].resource || s.cut.count(ops[stroke + 1].id)) return false;
  if (const auto page = s.rig->stack["page"]; page["source"].as<std::string>("") == "constellation" &&
      page["track"]["hover_stop"].as<bool>(true)) return false;
  double needed = 0.0;
  for (const auto at : {stroke, stroke + 1}) {
    const Rows& points = s.ops.at(ops[at].id).points;
    for (Eigen::Index i = 1; i < points.rows(); ++i) needed += (points.row(i) - points.row(i - 1)).norm();
  }
  return ink_left_m >= needed;
}

Motion Strokes::hover(const StrokeAsk& ask) {
  auto& s = *impl_;
  s.end_ahead();
  const auto with = s.resource(ask.op);
  s.session->update_ready(ask.page.record_json);      // the heading the arm was set up with, when the program names one
  auto asked = s.session->inputs(ask.op, with.effective_motion, s.options(ask, with, {}), s.moved(ask));
  if (s.ops.at(ask.op).dots()) {
    asked.request.design.uv = s.dots(ask).topRows(1).replicate(2, 1);
    asked.request.design.uv(1, 0) += 1e-4;
  }
  auto plan = tatbot_motion::plan_hover(*s.rig->kin, ask.from, asked.config, asked.policy.travel, asked.request);
  tatbot_motion::to_controller_knots(plan, s.rig->knot_rate_hz);
  Motion out;
  out.plan = std::move(plan);
  out.what = "hover", out.op = ask.op, out.shift = ask.shift;
  if (!out.plan.ok()) throw Unfollowed(ask.op + ": no way over its start: " + (out.plan.refusal ? out.plan.refusal->message : "nothing was planned"));
  if (const auto why = s.scene->refusal(out.plan.knots.q, out.with_tool)) throw Refused(ask.op + ": no way over its start: " + *why);
  return out;
}

bool Strokes::holds(const std::string& op) const {
  std::lock_guard lock(impl_->mutex);
  return impl_->wants_hold(op);
}

// The pen comes down on the stroke's next point as the stroke itself would, and stays there. Nothing is drawn of the stroke.
std::optional<Motion> Strokes::hold(const StrokeAsk& ask) {
  auto& s = *impl_;
  s.end_ahead();
  {
    std::lock_guard lock(s.mutex);
    if (!s.wants_hold(ask.op)) return std::nullopt;
    if (s.holding.standing) return s.holding.motion = s.stay(s.holding.motion, ask.from);
  }
  Motion out = s.plan(ask, true);
  out.up_to_m = std::max(out.plan_raised_m, s.highest(ask.raise_m, true) + s.ride(s.resource(ask.op), 0.0, true).over_m);
  auto& plan = out.plan;
  const auto down = std::find(plan.phase.begin(), plan.phase.end(), kDraw) - plan.phase.begin();
  if (down == plan.phase.size()) throw Refused(ask.op + ": its plan never meets the skin");
  const auto [rows, times, qd] = tatbot_motion::hold_knots(plan.times, plan.knots.qd, 0, int(down), s.window_s(), 1.0 / s.rig->knot_rate_hz);
  Impl::repeat(plan, rows, times, qd);
  out.what = "depth hold";
  std::lock_guard lock(s.mutex);
  return s.holding.motion = out;
}

json::object Strokes::held(const std::string& op, const Moved* ended) const {
  auto& s = *impl_;
  const auto& cartridge = s.rig->fitted.tool_id;
  const auto with = s.resource(op);
  const auto cap = s.cap(with, 0.0);                  // a needle: it only shows where it would draw
  json::object row{{"resource", with.resource_id}, {"cartridge", cartridge}, {"mode", cap ? "preview" : "touch"}};
  char said[320];
  std::lock_guard lock(s.mutex);
  auto& hold = s.holding;
  if (!ended) {
    hold.standing = true, hold.from_m = s.trim_m, hold.began = Steady::now();
    hold.down = Steady::time_point::max();            // no depth can be taken before live() says when the pen gets there
    std::snprintf(said, sizeof said, cap ? "depth hold at the start of %s: preview, machine stays off, %s at %+.2f mm; Fn+S deepens the wet "
                                           "trim, Fn+W raises it, Fn+E takes the wet trim"
                                         : "depth hold at the start of %s: touch, the pen at its stroke height, %s at %+.2f mm; Fn+S lowers it "
                                           "until the tip touches, Fn+W lifts it, Fn+E takes the depth", op.c_str(), cartridge.c_str(), s.trim_m * 1e3);
    s.run->event(Event::KIND_PEN_TRIM, said, op);
    row["state"] = "holding";
    if (cap) row["trim_cap_m"] = tatbot_session::ledger_distance(-*cap);
    return row;
  }
  hold.standing = false;
  row["state"] = hold.taken ? "taken" : "left";
  if (hold.taken) {
    const double draws = s.ride(with, 0.0, false).at(s.trim_m);
    row["trim_m"] = tatbot_session::ledger_distance(s.trim_m), row["held_m"] = tatbot_session::ledger_distance(draws);
    row["dry_s"] = std::round(std::chrono::duration<double>(Steady::now() - hold.began).count() * 10.0) / 10.0;
    std::snprintf(said, sizeof said, cap ? "preview taken: %s draws at wet trim %+.2f mm" : "touch taken: %s draws at %+.2f mm, where its tip touched",
                  cartridge.c_str(), draws * 1e3);
    s.run->event(Event::KIND_PEN_TRIM, said, op);
  } else if (ended->stop) {
    row["moved"] = ended->stop->why;
  }
  return row;
}

Motion Strokes::plan(const StrokeAsk& ask) {
  impl_->end_ahead();
  return impl_->plan(ask);
}

Motion Strokes::Impl::checked(const StrokeAsk& ask, const Ride& ride, tatbot_motion::SolveResult plan,
                              const std::optional<double>& min_height) const {
  const auto refused = [&](const std::string& why) { return Refused(ask.op + " cannot be drawn: " + why); };
  if (!plan.ok()) throw refused(plan.refusal ? plan.refusal->message : "nothing was planned");
  if (const auto why = scene->refusal(plan.knots.q, false)) throw refused(*why);
  if (const auto why = scene->refusal_in_hops(plan.knots.q, plan.phase)) throw refused(*why);
  // Interlock: a plan nobody measured is not sent, and its depth is compared here once more, with the raise already in it.
  // Below 0 where the skin has risen by more than the bound: the tip then has to stay over the fit.
  const double deepest = rig->motion.max_depth_below_surface_m - skin(ask.shift);
  if (!min_height || !std::isfinite(*min_height)) throw refused("its depth was not checked");
  if (*min_height < -deepest - 1e-6) throw refused("it goes deeper than the depth bound");
  if (const auto why = scene->refusal_hovering(plan.knots, *min_height)) throw refused(*why);
  Motion out;
  out.plan = std::move(plan);
  out.what = "stroke", out.op = ask.op;
  out.with_tool = false, out.tool_in_hops = true;
  out.shift = ask.shift;
  out.plan_raised_m = ride.at(ask.raise_m) + skin(ask.shift);
  out.room_down_m = std::max(0.0, deepest + *min_height);
  out.up_to_m = highest(ask.raise_m, false);
  out.joins_at = ask.joins_at;
  return out;
}

Motion Strokes::Impl::plan_dots(const StrokeAsk& ask, const tatbot_session::ResolvedResource& with, const Ride& ride) {
  const auto how = options(ask, with, ride);
  session->update_ready(ask.page.record_json);
  const auto asked = session->inputs(ask.op, with.effective_motion, how, std::nullopt);
  const auto& op = ops.at(ask.op);
  auto planned = tatbot_motion::plan_dots(*rig->kin, ask.from, asked.config, asked.policy.travel, asked.request, dots(ask), op.dwell_s, op.hop_m);
  if (planned.plan.ok()) {
    tatbot_motion::to_controller_knots(planned.plan, rig->knot_rate_hz);
    planned.plan.arc.array() += ask.from_arc_m;       // their numbers in the whole op
  }
  const Motion out = checked(ask, ride, std::move(planned.plan), planned.min_height);
  std::lock_guard lock(mutex);
  plans[ask.op] = {out, double(op.points.rows()), ask.from_arc_m, {}, "; ends stop/stop (dots)", ask.page};
  return out;
}

Motion Strokes::Impl::plan(const StrokeAsk& ask, bool stands) {
  auto& s = *this;
  const auto with = s.resource(ask.op);
  const auto ride = s.ride(with, ask.shift.rise_m, stands);
  if (ops.at(ask.op).dots()) return plan_dots(ask, with, ride);
  const auto options = s.options(ask, with, ride);
  s.session->update_ready(ask.page.record_json);
  const auto plan = [&](std::optional<double> lean_deg) {
    tatbot_motion::StrokeOverrides how;
    how.lean_deg = lean_deg;
    if (stands || s.cut.count(ask.op)) how.draw_ends = "stop";
    return tatbot_session::plan_stroke(*s.rig->kin, ask.from, *s.session, ask.op, with, options, s.scene->guard(), s.moved(ask), how,
                                       s.rig->knot_rate_hz);
  };
  auto planned = plan({});
  std::string otherwise;                              // than it was asked for, and why
  // A pressed pen stands square to the skin. Where the wrist hits something that way at every heading, it may lean.
  if (with.effective_motion.pen_mode == "press")
    for (const double lean : {9.0, 12.0, 15.0}) {
      if (!planned.blocked) break;
      auto leaning = plan(lean);
      if (!leaning.ok()) continue;
      otherwise = "; leans " + std::to_string(std::lround(lean)) + " deg: " + *planned.blocked;
      planned = std::move(leaning);
    }
  auto& stroke = planned.stroke;
  if (planned.blocked) throw Refused(ask.op + " cannot be drawn: " + *planned.blocked);
  const Motion out = s.checked(ask, ride, std::move(stroke.solved.plan), stroke.min_height);
  std::string said = "; ends stop/stop";
  if (stroke.ends) {
    said = std::string("; ends ") + (stroke.ends->start ? "fly" : "stop") + "/" + (stroke.ends->end ? "fly" : "stop");
    std::string why;
    for (const auto& one : stroke.ends->why) why += (why.empty() ? "" : ", ") + one;
    if (!why.empty()) said += " (" + why + ")";
  }
  if (planned.turned_rad)
    otherwise = "; turned " + std::to_string(std::lround(*planned.turned_rad * 180.0 / M_PI)) + " deg: " + planned.blocked_first;
  said += otherwise;
  std::lock_guard lock(s.mutex);
  s.plans[ask.op] = {out, ask.from_arc_m + stroke.length, ask.from_arc_m, stroke.finish_knot, said, ask.page};   // the length is what is left
  return out;
}

// Planned as soon as the skin was read in this stroke, planned again when it moved since, and offered shortly before the splice.
void Strokes::prepare(StrokeAsk following, std::shared_ptr<Live> live, std::function<std::optional<Shift>()> now) {
  auto& s = *impl_;
  s.end_ahead();
  s.enough = false;
  const auto running = s.sent(s.riding.op).motion.plan;
  s.ahead = std::thread([&s, times = running.times, arc = running.arc, ask = std::move(following), live = std::move(live), now = std::move(now)]() mutable {
    const double most = s.rig->stack["page"]["track"]["replan_m"].as<double>(0.001);
    const Rows& points = s.ops.at(ask.op).points;
    const auto gone = [&] {                           // the skin went on after the plan was made
      const auto here = now();
      if (!here) return true;
      if (std::abs(here->rise_m - ask.shift.rise_m) > kRose) return true;
      return (carried(ask.page, points, *here) - carried(ask.page, points, ask.shift)).rowwise().norm().maxCoeff() > most;
    };
    const auto left_s = [&] {                         // until the splice, from how far along the running one is
      const double at = live->reached().first;
      Eigen::Index knot = 0;
      while (knot < *ask.joins_at && !(arc[knot] >= at)) ++knot;
      return times[*ask.joins_at] - times[knot];
    };
    try {
      std::optional<Motion> next;
      bool offered = false;
      while (s.pause(50)) {
        if (next && gone()) {
          if (offered && !live->take_next()) return;  // too late to take it back: the arm is on its way into it
          next.reset(), offered = false;
        }
        if (!next) {
          const auto shift = now();
          if (!shift) continue;                       // nobody saw the skin yet
          ask.shift = *shift;
          {
            std::lock_guard lock(s.mutex);
            ask.raise_m = s.trim_m;
          }
          next = s.plan(ask);
        } else if (!offered && left_s() < kOffer) {
          live->next(next);
          offered = true;
        }
      }
    } catch (const std::exception&) {                 // the next stroke is planned afresh from rest, and says why then
    }
  });
}

json::object Strokes::sent(const std::string& op) const {
  const auto sent = impl_->sent(op);
  const auto& motion = sent.motion;
  auto row = correction(sent.page, motion.shift, impl_->ops.at(op).points);
  if (motion.shift.rise_m > 0.0) row["ride_m"] = tatbot_session::ledger_distance(motion.shift.rise_m);   // the skin's part of the raise
  if (const auto cap = impl_->cap(impl_->resource(op), motion.shift.rise_m)) row["trim_cap_m"] = tatbot_session::ledger_distance(-*cap);
  return row;
}

std::string Strokes::said(const std::string& op) const {
  const auto sent = impl_->sent(op);
  const auto& times = sent.motion.plan.times;
  char out[96];
  std::snprintf(out, sizeof out, "%d knots, %.1f s from arc %.1f mm", int(times.size()), times.size() ? times[times.size() - 1] : 0.0, sent.from_arc_m * 1e3);
  return out + sent.ends;
}

Drawn Strokes::drawn(const std::string& op, const Page&, const Moved& moved) const {
  const auto& s = *impl_;
  const auto sent = s.sent(op);
  const auto& plan = sent.motion.plan;
  Drawn out;
  out.arc_m = sent.length_m;
  if (!moved.ok() && s.ops.at(op).dots()) {           // a dot is made when its dwell is over
    Eigen::Index made = 0;
    for (Eigen::Index i = 1; i <= std::min(moved.knot, plan.phase.size() - 1); ++i) made += plan.phase[i - 1] == kDraw && plan.phase[i] != kDraw;
    out.arc_m = std::min(sent.from_arc_m + double(made), sent.length_m);
    out.finished = out.arc_m >= sent.length_m;
    out.row["reason"] = moved.why;
  } else if (!moved.ok()) {                           // by where the tip stands: the arm trails its plan
    const tatbot_session::InterruptedStroke::Phases phase = plan.phase.cast<Eigen::Index>();
    tatbot_session::InterruptedStroke stopped(phase, kDraw, moved.knot);
    if (stopped.needs_tcp()) stopped.observe(plan.knots.tip, s.rig->kin->fk(moved.q).topRightCorner<3, 1>());
    const auto at = stopped.resolve(plan.arc, sent.length_m, sent.finish_knot, s.rig->motion.planner->resume_reapproach_m);
    out.finished = at.finished;
    if (!at.finished) out.arc_m = std::clamp(at.arc_m, sent.from_arc_m, sent.length_m);
    out.row["reason"] = moved.why;
  }
  const auto line = drawn_line(*s.rig, sent.page, moved.track);
  out.row.insert(line.begin(), line.end());
  return out;
}

void Strokes::live(const Motion& running, std::shared_ptr<Live> live) {
  auto& s = *impl_;
  s.end_ahead();
  const auto with = s.resource(running.op);
  std::lock_guard lock(s.mutex);
  s.riding = {std::move(live), running.op, with.resource_id, running.plan_raised_m - Impl::skin(running.shift),
              s.ride(with, running.shift.rise_m, s.holding.standing)};
  if (s.holding.standing) {
    const auto& plan = running.plan;
    const auto down = std::find(plan.phase.begin(), plan.phase.end(), kDraw) - plan.phase.begin();
    s.holding.down = Steady::now() + std::chrono::milliseconds(std::lround(plan.times[down] * 1e3));
  }
  s.ride();                                           // pressed since it was planned
}

bool Strokes::key(const std::string& name) {
  auto& s = *impl_;
  std::lock_guard lock(s.mutex);
  auto& hold = s.holding;
  if (name == "dip" && hold.standing) {               // Fn+E takes the depth, and changes no dip
    if (Steady::now() < hold.down) return true;       // the pen is still on its way: there is no depth yet
    hold.taken = true;                                // also between two windows
    if (s.riding.live) s.riding.live->stop({Stop::Kind::depth_taken, "the depth was taken"});
    return true;
  }
  if (name != "up" && name != "down" && name != "reset") return false;
  if (!s.run) return true;
  const double step = s.rig->motion.trim_step_m, limit = s.rig->motion.trim_limit_m, high = s.highest(s.trim_m, hold.standing);
  const int most = int(limit / step + 1e-6), top = int(high / step + 1e-6), back = hold.standing ? int(std::lround(hold.from_m / step)) : 0;
  const double trim = std::clamp(name == "reset" ? back : int(std::lround(s.trim_m / step)) + (name == "up" ? 1 : -1), -most, top) * step;
  const auto& cartridge = s.rig->fitted.tool_id;
  char said[200], of[32];
  std::snprintf(of, sizeof of, high > limit ? "of -%.1f/+%.1f" : "of ±%.1f", limit * 1e3, high * 1e3);
  if (std::abs(trim - s.trim_m) < 1e-12) {
    std::snprintf(said, sizeof said, "%s stays %+.2f mm%s%s", cartridge.c_str(), trim * 1e3, name == "reset" ? "" : ": its limit ", name == "reset" ? "" : of);
    s.run->event(Event::KIND_PEN_TRIM, said);
    return true;
  }
  s.trim_m = trim;
  s.ride();                                           // the arm bounds it again, by the depth the plan left
  json::object row{{"cartridge", cartridge}, {"trim_m", tatbot_session::ledger_distance(trim)}};
  if (!s.riding.resource.empty()) row["resource"] = s.riding.resource;
  s.run->row("pen_trim", "", {}, {}, row);
  const auto& ride = s.riding.ride;
  std::snprintf(said, sizeof said, "%s %+.2f mm %s%s%s", cartridge.c_str(), trim * 1e3, of,
                ride.at(trim) <= trim + 1e-9 ? "" : ride.over_m > 0.0 ? " for its strokes" : ", held higher by the needle's cap",
                name == "reset" && hold.standing ? ": back where the depth hold started" : "");
  s.run->event(Event::KIND_PEN_TRIM, said);
  return true;
}

double Strokes::raise() const {
  std::lock_guard lock(impl_->mutex);
  return impl_->trim_m;
}
}  // namespace tatbot::native
