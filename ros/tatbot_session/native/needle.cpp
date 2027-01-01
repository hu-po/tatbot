#include "needle.hpp"
#include <atomic>
#include <map>
#include <mutex>
#include <set>
#include <Eigen/Geometry>
#include <boost/json.hpp>
#include <tatbot_interfaces/action/draw.hpp>
#include <tatbot_interfaces/msg/event.hpp>
#include <tatbot_interfaces/msg/safety_state.hpp>
#include "dip.hpp"
#include "machine_link.hpp"
#include "tatbot_motion/clik_native.hpp"
#include "tatbot_motion/json_matrix.hpp"
#include "tatbot_session/safety.hpp"
#include "touch.hpp"

namespace tatbot::native {
namespace json = boost::json;
using Event = tatbot_interfaces::msg::Event;
using Phase = tatbot_interfaces::action::Draw::Feedback;
namespace {
constexpr int kShots = 8;                             // pictures that place the palette
constexpr double kLook_s = 20.0;                      // s: for all of them
constexpr double kStillFresh = 10.0;                  // s: the place read at the goal's start serves a dip that comes at once
constexpr double kLevel = 8.0 * M_PI / 180.0;         // rad: the ink in a cap that leans more is not where it is taken to be
constexpr double kIntoInk = 0.0015;                   // m: how deep needles of a measured length go
constexpr double kOverSkin = 0.030;                   // m: how much higher than it left a place the needle goes and comes back
constexpr double kAtRest = 0.2;                       // rad: that near to rest no needle is in anything
constexpr double kSamePlace = 1e-4;                   // m: a leg shorter than this is none
constexpr double kSoon_s = 0.1;                       // s: five answers of the machine's switch
constexpr double kSilent = 0.5;                       // s: a switch that has not said "runs" for so long is gone. In real drawings: 0.2 at most

std::string text(const json::object& from, const char* key) {
  const auto* v = from.if_contains(key);
  return v && v->is_string() ? std::string(v->as_string()) : std::string{};
}
double number(const json::object& from, const char* key, double none = 0.0) {
  const auto* v = from.if_contains(key);
  return v && v->is_number() ? v->to_number<double>() : none;
}
bool yes(const json::object& from, const char* key) {
  const auto* v = from.if_contains(key);
  return v && v->is_bool() && v->get_bool();
}
const json::object* object(const json::object& from, const char* key) {
  const auto* v = from.if_contains(key);
  return v && v->is_object() ? &v->get_object() : nullptr;
}
std::string mm(double metres, int digits = 0) {
  char out[32];
  std::snprintf(out, sizeof out, "%.*f mm", digits, metres * 1e3);
  return out;
}
json::array rows(const Pose& pose) {
  json::array out;
  for (const auto& row : pose.rowwise()) out.push_back(json::array{row[0], row[1], row[2], row[3]});
  return out;
}

struct Resource {
  std::string id, tool, ink, slot;
  json::object whole;                                 // as the program has it, for the in-cap file
  bool powered = false, hovers = false;               // the machine runs while it draws; it never touches the skin
  double mm_per_dip = 0.0, first_dwell_s = 0.0;
  std::optional<json::object> dip, rinse;             // rinse: this same resource, to be dipped into the water instead
  double budget_m(double scale) const { return mm_per_dip / 1000.0 * scale; }   // the line that one dip draws
};
struct Op { std::string id, kind, resource, reason, path, artwork; bool initial = false, continues = false, wipe = false; double length_m = 0.0, from_m = 0.0, to_m = 0.0; };

struct Book {                                         // the program, as the needle needs it
  std::map<std::string, Resource> resources;
  std::vector<Op> ops;
  bool rinse_first = false;
  Book() = default;
  Book(const Job& job, const Rig& rig) {
    const auto program = json::parse(job.program->utf8_document()).as_object();
    rinse_first = yes(program, "rinse_first");
    if (const auto* all = program.if_contains("resources"); all && all->is_array())
      for (const auto& value : all->as_array()) read(value.as_object(), rig);
    for (const auto& value : program.at("ops").as_array()) {
      const auto& op = value.as_object();
      Op out{text(op, "id"), text(op, "op"), text(op, "resource_id"), text(op, "reason"), {}, {}, yes(op, "initial"), yes(op, "continues"), yes(op, "wipe")};
      if (const auto* src = object(op, "src")) {
        out.path = text(*src, "path"), out.artwork = text(*src, "artwork_sha256");
        if (const auto* arc = src->if_contains("arc_m"); arc && arc->is_array() && arc->as_array().size() == 2)
          out.from_m = arc->at(0).to_number<double>(), out.to_m = arc->at(1).to_number<double>();
      }
      if (const auto* points = op.if_contains("points_m"); out.kind == "stroke" && points && points->is_array()) {
        std::vector<Eigen::Vector2d> line;
        for (const auto& point : points->as_array()) line.emplace_back(point.at(0).to_number<double>(), point.at(1).to_number<double>());
        if (yes(op, "closed") && !line.empty()) line.push_back(line.front());
        for (std::size_t i = 1; i < line.size(); ++i) out.length_m += (line[i] - line[i - 1]).norm();
      }
      ops.push_back(std::move(out));
    }
  }
  const Resource* resource(const std::string& id) const {
    const auto found = resources.find(id);
    return found == resources.end() ? nullptr : &found->second;
  }
  // A change of ink that the same cartridge makes in the water. The first ink's own cartridge is rinsed when the program says so.
  bool rinses(const Op& op, const Resource* before) const {
    const auto* with = resource(op.resource);
    const bool same = before && before->tool == with->tool && before->ink == with->ink;
    return with->rinse && (op.initial ? rinse_first : !same);
  }
  // The line that a stroke commits to: its rest, and from its start on every following section of the same path.
  double need_m(std::size_t stroke, double from_arc_m) const {
    double need = ops[stroke].length_m - from_arc_m;
    if (from_arc_m > 0.0 || ops[stroke].continues) return need;
    const Op* last = &ops[stroke];
    for (auto i = stroke + 1; i < ops.size(); ++i) {
      const Op& op = ops[i];
      if (op.kind == "dip") continue;
      const bool same = op.continues || (!op.path.empty() && op.path == last->path && op.artwork == last->artwork && std::abs(op.from_m - last->to_m) < 1e-9);
      if (op.kind != "stroke" || !same) break;
      need += op.length_m, last = &op;
    }
    return need;
  }
 private:
  void read(const json::object& value, const Rig& rig) {
    Resource out;
    out.id = text(value, "id"), out.ink = text(value, "ink_id"), out.slot = text(value, "slot"), out.whole = value;
    const auto* tool = object(value, "tool");
    if (tool) out.tool = text(*tool, "id");
    const auto mode = value.contains("pen_mode") ? text(value, "pen_mode") : rig.motion.pen_mode;
    const bool machine = tool && number(*tool, "stroke_mm") > 0.0 && !yes(value, "needleless") && !yes(*tool, "needleless") && !rig.tool.needleless;
    out.hovers = mode == "hover";
    out.powered = mode == "ride" || (out.hovers && machine);
    if (const auto* dip = object(value, "dip")) {
      out.dip = *dip;
      out.mm_per_dip = number(*dip, "mm_per_dip");
      if (const auto* water = object(value, "activation"); water && text(*water, "method") == "rinse") {
        auto whole = value;
        auto into = *dip;
        into["dwell_s"] = water->at("dwell_s"), into["above_ink_m"] = water->at("above_ink_m");
        into["drain_s"] = number(*water, "drain_s", 10.0), into["drain_above_rim_m"] = number(*water, "drain_above_rim_m", 0.003);
        whole["slot"] = water->at("slot"), whole["ink_id"] = water->at("ink_id"), whole["dip"] = std::move(into);
        out.rinse = std::move(whole);
        out.first_dwell_s = number(*water, "first_dip_dwell_s");
      }
    }
    resources[out.id] = std::move(out);
  }
};

DipSettings settings(const json::object& dip) {
  DipSettings out{number(dip, "hover_m"), number(dip, "speed_m_s"), number(dip, "above_ink_m"), number(dip, "dwell_s"),
                  number(dip, "wall_margin_m"), number(dip, "drain_s"), number(dip, "drain_above_rim_m")};
  if (!(out.hover_m > 0.0 && out.speed_m_s > 0.0 && out.dwell_s > 0.0 && out.above_ink_m >= 0.0 && out.wall_margin_m >= 0.0 &&
        out.drain_s >= 0.0 && out.drain_above_rim_m >= 0.0))
    throw Refused("a dip's settings are not positive numbers");
  return out;
}

}  // namespace

struct Needle::Impl {
  Arm& arm; const Moves& moves; const Eyes& eyes; Scene& scene; Ask& ask; std::shared_ptr<const Rig> rig;
  std::shared_ptr<tatbot_session::MachineLink> machine;   // none: nothing can switch it. refuses() lets no real needle through
  std::atomic<Run*> run{nullptr};
  std::atomic<bool> runs{false};                      // the switch said that it runs, and not that it is off since
  std::optional<Palette> palette;
  const double began;                                 // the goal. Its palette was looked for right after
  std::optional<Station> seen;                        // the palette as this goal saw it last
  bool serves_a_dip = false;                          // and that was at its start, for no dip yet
  std::string rinsed;                                 // resource: freshly rinsed for its first dip
  // A rinse may end over its cup: then the next dip leaves from there, and goes back to where the arm was before both.
  std::optional<Dip> over;
  std::optional<Pose> left;

  std::mutex mutex;                                   // of the rest: the keys come from another thread. The goal's own thread reads
  Book book;                                          // these two without it, and nobody else writes them
  std::string installed;                              // resource: on the arm
  std::map<std::string, double> scale;                // once a person pressed a dip key for it. Before: the program's own dips
  std::set<std::string> dipped;                       // in this goal
  double inked_m = 0.0;                               // drawn since the last dip
  bool dipping = false, asked = false;
  double stroke_from_m = 0.0;                         // where the running one began
  std::weak_ptr<Live> live;

  Impl(std::shared_ptr<tatbot_session::MachineLink> link, Arm& a, const Moves& m, const Eyes& e, Scene& s, Ask& k, std::shared_ptr<const Rig> r)
      : arm(a), moves(m), eyes(e), scene(s), ask(k), rig(std::move(r)), machine(std::move(link)), began(a.now()) {}
  ~Impl() { off(); }

  void say(const std::string& kind, const std::string& what, const std::string& op = "") { if (Run* to = run) to->event(kind, what, op); }

  // The machine --------------------------------------------------------------------------------------------------------
  void off() {
    if (machine) machine->set(false);
    if (runs) answers_off(kSoon_s);
  }
  std::optional<std::string> not_off(const std::string& before) {   // commanded and answered, or why nothing moves
    if (answers_off(rig->confirm_s())) return std::nullopt;
    return "the tattoo machine's switch does not answer that it is off (" + machine->why_off() + "): no " + before;
  }
  void surely_off(const std::string& before) { if (const auto why = not_off(before)) throw Refused(*why); }
  bool answers_off(double within) {                   // the run says "machine off" when the switch has said it, never before
    const bool is = !machine || machine->off(within);
    if (is && runs.exchange(false)) say(Event::KIND_MACHINE, "machine off");
    return is;
  }
  // It runs, or what became of it: again after a person said so, land, or `why` it latched meanwhile.
  enum class Power { on, again, land, latched };
  Power start(const std::string& op, std::string& why, const Asks& asks) {
    if (why = arm.status().text; !why.empty()) return Power::latched;
    if (!machine) return Power::on;
    const bool on = machine->wait(true, rig->confirm_s());
    const auto no = machine->why_off();
    if (const auto stopped = arm.status().text; !stopped.empty()) return machine->set(false), why = stopped, Power::latched;
    if (on) {
      runs = true;
      say(Event::KIND_MACHINE, "machine on", op);
      return Power::on;
    }
    machine->set(false);
    why = "the tattoo machine did not start: " + no;
    say(Event::KIND_PAUSE, why + "; continue asks again, land lands", op);
    switch (asks(why)) {
      case Answer::stopped_meanwhile: return why = "stopped while it waited", Power::latched;
      case Answer::land: return Power::land;
      default: return Power::again;
    }
  }

  // The ink -------------------------------------------------------------------------------------------------------------
  const Resource* uses(std::size_t stroke) {          // its cartridge is the one on the arm from now on
    const auto& op = book.ops[stroke];
    const auto* with = book.resource(op.resource);
    if (with && with->tool != rig->fitted.tool_id)
      throw Refused(op.id + ": " + with->id + " needs the " + with->tool + ", but the " + rig->fitted.tool_id + " is fitted: `tatbot ros cartridge fit " + with->tool + "`");
    if (with) now(with->id);
    return with;
  }
  void now(const std::string& resource) {
    std::lock_guard lock(mutex);
    installed = resource;
  }
  double scaled(const std::string& resource) const {
    const auto found = scale.find(resource);
    return found == scale.end() ? 1.0 : found->second;
  }
  std::optional<double> budget_m() const {            // none: the program's own dips rule
    const auto* with = book.resource(installed);
    if (!with || !with->dip || !scale.count(installed)) return std::nullopt;
    return with->budget_m(scaled(installed));
  }
  void ends_dry() {                                   // the running stroke stops where the ink does
    const auto to = live.lock();
    const auto budget = budget_m();
    if (to && budget)
      to->until(stroke_from_m + *budget + tatbot_session::kChargeSlackM - inked_m,
                {Stop::Kind::needle_dry, "the " + mm(*budget) + " that a dip draws are drawn"});
  }
  std::optional<std::string> dip_first(std::size_t stroke_index, double from_arc_m) {
    std::lock_guard lock(mutex);
    if (const auto* with = book.resource(installed); !with || !with->dip) return std::nullopt;
    if (!dipped.count(installed)) return "no dip yet in this goal: dipping before the stroke";
    if (asked) return "the dip that was asked for";
    const auto budget = budget_m();
    const double need = book.need_m(stroke_index, from_arc_m);
    if (!budget || !tatbot_session::charge_dip_first(inked_m, need, *budget)) return std::nullopt;
    return mm(inked_m) + " of the " + mm(*budget) + " a dip draws are drawn and the next " + mm(need) + " do not fit: dipping first";
  }
  std::optional<std::string> covered(std::size_t index) {   // why the program's own dip is left out
    std::lock_guard lock(mutex);
    const auto budget = budget_m();
    if (book.ops[index].reason != "replenish" || !budget || !dipped.count(installed) || asked) return std::nullopt;
    const double need = index + 1 < book.ops.size() && book.ops[index + 1].kind == "stroke" ? book.need_m(index + 1, 0.0) : 0.0;
    if (!tatbot_session::charge_covered(inked_m, need, *budget)) return std::nullopt;
    return mm(inked_m) + " of the " + mm(*budget) + " a dip draws are drawn and the next " + mm(need) + " fit";
  }

  // The dip -------------------------------------------------------------------------------------------------------------
  YAML::Node sheet() const { return YAML::LoadFile(rig->repo + "/config/tools/" + rig->fitted.tool_id + ".yaml"); }
  struct Into { Cap cap; DipSettings how; Depths deep; double level_m = 0.0; bool dry = false, runs = false; };
  // What a resource's dip will do, or Refused: the cap holds that ink, and the needles meet it and nothing else.
  Into into(const json::object& with) const {
    const auto slot = text(with, "slot"), ink = text(with, "ink_id");
    const auto* dip = object(with, "dip");
    if (slot.empty() || !dip) throw Refused(text(with, "id") + " takes no dips");
    Into out{palette->cap(slot), settings(*dip), {}};
    const auto load = palette->filled(slot);
    const bool hovers = (with.contains("pen_mode") ? text(with, "pen_mode") : rig->motion.pen_mode) == "hover";
    out.dry = hovers && !yes(with, "dip_in_cap");     // a rehearsal: to the hover and back
    if (out.dry) {
      if (!load || !load->present) throw Refused("a dry dip flies to a cap that stands there: " + slot + " is not declared");
      out.level_m = load->level_m.value_or(0.5 * (out.cap.rim_m - out.cap.floor_m));
    } else {
      if (!load || !load->present || load->ink != ink || !load->level_m)
        throw Refused("cap " + slot + " must be declared with " + ink + " and its level (tatbot ros palette load " + slot + "=" + ink +
                      " --level-mm " + slot + "=MM); " + (load && !load->ink.empty() ? "it holds " + load->ink : std::string("nothing is declared")));
      out.level_m = *load->level_m;
    }
    // Needles whose length was measured go 1.5 mm into the ink, unless the program asks for a height of its own.
    const auto& pen = rig->tool.pen;
    if (pen.measured_reach && !out.cap.in_holder && out.how.above_ink_m == sheet()["dip"]["above_ink_m"].as<double>(-1.0))
      out.how.above_ink_m = std::round(std::max(0.0, *pen.needle_reach_mm / 1000.0 - kIntoInk) * 1e5) / 1e5;
    out.deep = depths(out.cap, out.how, out.level_m, rig->tool);
    out.runs = !hovers && pen.needle_reach_mm && !rig->tool.needleless && machine;
    return out;
  }

  // Every cap that the rest of the program goes into with this cartridge holds its ink, or its water, and the needles meet it.
  // Or Refused. true: it goes into the water.
  bool caps_ready(const Book& program, std::size_t from, const Resource* on, const std::function<bool(const Op&)>& done) const {
    std::set<std::string> known, water;
    for (auto i = from; i < program.ops.size(); ++i) {
      const auto& op = program.ops[i];
      const auto* with = done(op) ? nullptr : program.resource(op.resource);
      if (!with) continue;
      const bool fits = with->dip && with->tool == rig->fitted.tool_id;
      if (op.kind == "tool_change" && fits && program.rinses(op, on) && water.insert(with->id).second) into(*with->rinse);
      if (fits && known.insert(with->id).second) into(with->whole);
      on = with;
    }
    return !water.empty();
  }

  std::optional<Station> look(const Stopping& stopping) {
    auto fix = eyes.station(kShots, kLook_s, stopping);
    if (stopping()) throw Cancelled{};
    if (fix) seen = fix;
    return fix;
  }
  // Out of the overhead camera's sight, for a tag that the arm covers or shades.
  bool cleared(const Stopping& stopping) {
    bool moved = false;
    for (const auto& way : moves.clear_view(arm.measured(), [this](const std::string& why) { say(Event::KIND_PAGE, why); })) {
      go(way, Guard::none, stopping);
      moved = true;
    }
    return moved;
  }
  static void level(const Station& at) {
    const double lean = std::acos(std::clamp(at.base_from_palette(2, 2), -1.0, 1.0));
    if (lean > kLevel) throw Refused("the palette leans " + std::to_string(int(std::lround(lean * 180.0 / M_PI))) + " deg, and a dip needs it level");
  }
  // Where the caps are now: a fresh look, then the touch. A tag the arm hides stands where it stood in this goal.
  Palette::Aim aim(const std::string& op, const Stopping& stopping) {
    if (!(std::exchange(serves_a_dip, false) && seen && arm.now() - seen->seen_at <= kStillFresh) && !look(stopping)) {
      if (seen) say(Event::KIND_PAGE, "the overhead camera does not see the palette's tag: it is taken to stand where this goal saw it last", op);
      else if (!cleared(stopping) || !look(stopping)) throw Refused("the overhead camera does not see where the palette stands: no dip");
    }
    level(*seen);
    try {
      return palette->aimed(*rig, *seen);
    } catch (const Refused&) {                        // the arm's shadow moves a tag too: once more from out of the way
      if (InCap::read(rig->arm) || !cleared(stopping) || !look(stopping)) throw;   // in a cap nothing moves but out of it
      level(*seen);
      return palette->aimed(*rig, *seen);
    }
  }

  void go(const Motion& motion, Guard guard, const Stopping& stopping) {   // a way outside the caps
    Live none;
    Watch watch;
    watch.guard = guard;
    const Moved moved = arm.send(motion, watch, none, stopping);
    if (moved.ok()) return;
    if (moved.end == Moved::End::cancelled) throw Cancelled{};
    if (moved.end == Moved::End::latched) throw Latched{moved.why};
    throw Refused(motion.what + ": " + moved.why);
  }

  struct Cycle;                                       // one dip, below
  Next dip(const json::object& with, const std::string& op, std::size_t index, bool onward, const Tell& tell, const Stopping& stopping);
  void leave_cap(const json::object& file, Run& run, const Tell& tell, const Stopping& stopping);
};

// One entry into one cap, and the way there and back. What may stop it is on every leg over the caps: the planned knots are
// checked, the measured pose is checked at every poll, and where the leg ended.
struct Needle::Impl::Cycle {
  Impl& s; const json::object& with; const std::string& op; const std::size_t index; Run& run; const Tell& tell; const Stopping& stopping;
  Into into;
  Palette::Aim aim;
  Dip cap;
  Pose left;                                          // where the arm stood before
  double high = 0.0;                                  // base z at which the tip goes there and back

  struct Went { std::string status = "ok", why; bool ok() const { return status == "ok"; } };

  // `stood`: where the arm stood, if it has gone up from there since.
  Cycle(Impl& i, const json::object& resource, const std::string& o, std::size_t n, Run& r, const Tell& t, const Stopping& until,
        const std::optional<Pose>& stood = {})
      : s(i), with(resource), op(o), index(n), run(r), tell(t), stopping(until), into(s.into(with)), aim(s.aim(op, until)),
        cap(s.rig, s.scene, *s.palette, aim, into.cap, into.deep), left(s.left ? *s.left : s.arm.tip()) {
    // Back to where it went up from, unless it had to leave the camera's view from there.
    if (!s.left && stood && (left - *stood).topRightCorner<2, 1>().norm() < 0.010) left = *stood;
    s.scene.station(aim.at);                          // every other way keeps off it as it was touched, too
    high = std::max({cap.crossing_z(), left(2, 3) + kOverSkin, s.moves.limb().ceiling()});
  }

  Pose tip() const { return s.arm.tip(); }
  void row(Leg leg, const Went& went) {
    const auto q = s.arm.measured();
    run.row("dip_phase", op, index, {}, {{"phase", name(leg)}, {"status", went.status}, {"text", went.ok() ? "done" : went.why},
                                         {"slot", into.cap.slot}, {"q", json::value_from(std::vector<double>(q.begin(), q.end()))}});
  }
  // `stage`: the envelope's name for it. "": straight up from beside the caps. The envelope wants the arm 10 mm off the palette
  // from the first knot on, and would so refuse the way that takes it off; the scene's check lets it go. `over`: another cap than
  // this dip's.
  Went fly(const std::string& what, const std::string& stage, Motion motion, int phase, const Stopping& until, const Dip* over = nullptr) {
    const Dip& at = over ? *over : cap;
    motion.what = "dip " + what, motion.op = op;
    Watch watch;                                      // no snag guard: a cap is not the skin
    if (!stage.empty()) at.planned(stage, motion), watch.cap = at.watch(stage, motion);
    tell(op, index, phase, 0.0);
    Live none;
    const Moved moved = s.arm.send(motion, watch, none, until);
    using End = Moved::End;
    if (moved.ok()) return {};
    return {moved.end == End::cancelled ? "cancelled" : moved.end == End::latched ? "latched" : "failed", moved.why};
  }
  Motion along(double metres, std::optional<double> speed_m_s = {}) const {   // the cap's axis, the turn kept
    if (std::abs(metres) < kSamePlace) return s.moves.hold(s.arm.measured(), 0.05, false);
    return s.moves.lift(s.arm.measured(), metres > 0.0 ? cap.axis() : Eigen::Vector3d(-cap.axis()), std::abs(metres), speed_m_s, false);
  }

  Went approach() {
    if (const auto standing = std::exchange(s.over, std::nullopt)) {   // over the rinse cup
      const double rise = std::max(0.0, high - tip()(2, 3)) / standing->axis().z();
      Motion up = s.moves.lift(s.arm.measured(), standing->axis(), std::max(rise, kSamePlace), {}, false);
      if (auto went = fly("approach", "cap_exit", std::move(up), Phase::PHASE_LIFT, stopping, &*standing); !went.ok()) return went;
    } else if (const double rise = high - tip()(2, 3); rise > kSamePlace) {
      if (auto went = fly("approach", "", s.moves.lift(s.arm.measured(), Eigen::Vector3d::UnitZ(), rise), Phase::PHASE_LIFT, stopping); !went.ok()) return went;
    }
    Pose above = cap.at(into.deep.hover_m);
    above.topRightCorner<3, 1>() += cap.axis() * std::max(0.0, high - above(2, 3)) / cap.axis().z();
    if (auto went = fly("approach", "transit", across(above), Phase::PHASE_TRAVEL, stopping); !went.ok()) return went;
    const double drop = YAML::Load(s.rig->motion_yaml)["approach"]["cap_drop_m_s"].as<double>(0.05);
    if (auto went = fly("approach", "hover", along(into.deep.hover_m - cap.height(tip()), drop), Phase::PHASE_TRAVEL, stopping); !went.ok()) return went;
    return ended(Leg::approach);
  }
  Motion across(const Pose& to) const {               // straight, turning on the way; or as the joints like it, when that is refused
    try {
      return s.moves.travel(s.arm.measured(), to);
    } catch (const Refused& straight) {
      try {
        auto bent = s.moves.view(s.arm.measured(), to);
        if (s.moves.clears(bent)) return bent;
      } catch (const Refused&) {
      }
      throw straight;
    }
  }
  Went ended(Leg leg) const {
    if (const auto why = cap.ended(leg, tip())) return {"off", *why};
    return {};
  }
  Went descend() {
    s.surely_off("way down into the cap");
    Motion down = along(into.deep.dwell_m - cap.height(tip()), into.how.speed_m_s);
    cap.planned("descend", down);
    // On disk before the tool goes in: from now on nobody lands the arm or moves it any other way than out.
    InCap::write(s.rig->arm, json::serialize(json::object{{"run", run.id()}, {"op", op}, {"slot", into.cap.slot}, {"resource", with},
                                                          {"return_tcp", rows(left)}}));
    auto went = fly("descend", "descend", std::move(down), Phase::PHASE_DESCEND, stopping);
    return went.ok() ? ended(Leg::descend) : went;
  }
  Went power() {
    for (std::string why; into.runs;) {
      switch (s.start(op, why, [&](const std::string& asked) { return s.ask.wait("pause", asked, op, index, run, tell, stopping); })) {
        case Power::on: return {};
        case Power::again: continue;
        case Power::land: return {"land", why};
        case Power::latched: return {"latched", why};
      }
    }
    return {};
  }
  Went dwell() {
    if (auto went = power(); !went.ok()) return went;
    auto went = fly("dwell", "dwell", s.moves.hold(s.arm.measured(), into.how.dwell_s, false), Phase::PHASE_SETTLE, stopping);
    return went.ok() ? ended(Leg::dwell) : went;
  }
  Went drain() {                                      // what the needles cannot hold runs back into the cap
    if (auto went = fly("drain", "drain_rise", along(into.deep.drain_m - cap.height(tip()), into.how.speed_m_s), Phase::PHASE_LIFT, stopping); !went.ok()) return went;
    auto went = fly("drain", "drain", s.moves.hold(s.arm.measured(), into.how.drain_s, false), Phase::PHASE_SETTLE, stopping);
    return went.ok() ? ended(Leg::drain) : went;
  }
  Went retract(const Stopping& until) {
    s.surely_off("way out of the cap");
    const double rise = std::max(0.0, into.deep.hover_m - cap.height(tip()));
    auto went = fly("retract", "retract", along(rise, into.how.speed_m_s), Phase::PHASE_LIFT, until);
    if (went.ok()) went = ended(Leg::retract);
    if (went.ok()) InCap::clear(s.rig->arm);
    return went;
  }
  // Up, and over the place it left, high: the next hover comes down on a page that is read since.
  Went back(const Stopping& until) {
    s.surely_off("way back from the palette");
    const Pose here = tip();
    const bool over_cap = cap.off(here) < into.cap.bore_m && cap.height(here) > into.cap.rim_m;
    const double rise = high - here(2, 3);
    if (rise > kSamePlace) {
      Motion up = over_cap ? along(rise / cap.axis().z()) : s.moves.lift(s.arm.measured(), Eigen::Vector3d::UnitZ(), rise);
      if (auto went = fly("return", over_cap ? "cap_exit" : "", std::move(up), Phase::PHASE_LIFT, until); !went.ok()) return went;
    }
    Pose above = left;
    above(2, 3) = high;
    return fly("return", "transit", across(above), Phase::PHASE_TRAVEL, until);
  }

  Went leg(Leg which, const Stopping& until) {
    Went went;
    try {
      switch (which) {
        case Leg::approach: went = approach(); break;
        case Leg::descend: went = descend(); break;
        case Leg::dwell: went = dwell(); break;
        case Leg::drain: went = drain(); break;
        case Leg::retract: went = retract(until); break;
        default: went = back(until);
      }
    } catch (const Refused& why) {                    // nothing moved
      s.off();
      row(which, {"unplanned", why.what()});
      if (which != Leg::approach) throw Refused(std::string("dip ") + name(which) + ": " + why.what() + still_in());
      throw Refused("no way to " + into.cap.slot + " at the heading the station was touched at (" + why.what() + "): touch it at one that reaches the cap");
    } catch (...) {
      s.off();
      throw;
    }
    if (!(went.ok() && which == Leg::dwell && into.how.drain_s > 0.0)) s.off();
    row(which, went);
    return went;
  }
  std::string still_in() const {
    if (!InCap::read(s.rig->arm)) return {};
    return ". The tool may still be in " + into.cap.slot + " and the arm holds: the next draw takes it out along the cap's axis, or "
           "lift it out by hand and remove " + InCap::path(s.rig->arm);
  }

  // Out along the axis first, whatever comes next. Stopped on its way, it asks a person again. true: he chose to land. Refused: it
  // holds where it is, and the file stays.
  bool withdraw() {
    for (bool land = false;;) {
      const auto went = out();
      if (went.ok()) return land;
      if (went.status == "cancelled") throw Cancelled{};
      if (went.status != "latched") throw Refused(went.why + still_in());
      land |= s.ask.wait("latched", went.why, op, index, run, tell, stopping) == Answer::land;
    }
  }
  Went out() {
    if (const auto why = s.not_off("way out of the cap")) return {"failed", *why};
    const Stopping cancelled = [this] { return stopping() && !s.ask.land_asked(); };   // a landing that is asked for needs it out
    if (cancelled()) return {"cancelled", ""};
    const auto status = s.arm.status();
    if (status.controller_error) return {"failed", "the controller reports an error"};
    if (!status.estop_ok) return {"latched", "the e-stop is pressed or silent"};
    if (const auto why = s.arm.unlatch()) return {"failed", "the arm stays latched: " + *why};
    const Pose here = tip();
    const bool over_bore = cap.off(here) < into.cap.bore_m && cap.height(here) < into.deep.hover_m - 1e-4;
    if (over_bore) {
      if (auto went = leg(Leg::retract, cancelled); !went.ok()) return went.why = "dip retract: " + went.why, went;
    } else if (InCap::read(s.rig->arm)) {             // written, but it never went down, or it is out already
      if (const auto why = cap.ended(Leg::retract, here)) return {"failed", *why};
      InCap::clear(s.rig->arm);
    }
    auto went = leg(Leg::back, cancelled);
    if (!went.ok()) went.why = "dip return: " + went.why;
    return went;
  }

  void took() {                                       // the cap holds less now
    const double uptake = s.sheet()["dip"]["uptake_ul"].as<double>(0.0);
    if (!into.runs || !(uptake > 0.0) || into.cap.in_holder || s.rig->simulated()) return;
    const double level = std::max(into.deep.least_level_m, into.level_m - uptake * 1e-9 / (M_PI * into.cap.bore_m * into.cap.bore_m));
    char said[160];
    std::snprintf(said, sizeof said, "%s took %g ul: its ink now stands %.2f mm over the cap's floor%s", into.cap.slot.c_str(), uptake, level * 1e3,
                  level <= into.deep.least_level_m ? ", the lowest this cartridge dips at: fill the cap" : "");
    s.say(Event::KIND_DIP, said, op);
    try {
      s.palette->lowered(into.cap.slot, level);
    } catch (const std::exception& why) {             // the dip is made: a level that stays too high shows at the next one's look
      s.say(Event::KIND_ERROR, std::string("the cap's level is not written down: ") + why.what(), op);
    }
  }
};

Needle::Next Needle::Impl::dip(const json::object& with, const std::string& op, std::size_t index, bool onward, const Tell& tell, const Stopping& stopping) {
  struct Dipping {                                    // a dip key means nothing while one is made
    Impl& s;
    explicit Dipping(Impl& i) : s(i) { std::lock_guard lock(s.mutex); s.dipping = true; }
    ~Dipping() { std::lock_guard lock(s.mutex); s.dipping = false; }
  } const dipping(*this);
  surely_off("dip");
  Run& to = *run.load();
  // Up before the palette is looked for: that takes up to half a minute, and nobody watches the skin under the needle meanwhile.
  std::optional<Pose> stood;
  if (!left) {
    stood = arm.tip();
    try {
      go(moves.lift(arm.measured(), Eigen::Vector3d::UnitZ(), kOverSkin), Guard::none, stopping);
    } catch (const Refused&) {                        // the dip's own way begins with the same one, says what is wrong and asks
    }
  }
  Cycle now(*this, with, op, index, to, tell, stopping, stood);
  say(Event::KIND_PAGE, "dip " + now.into.cap.slot + " at heading of the touch: " + now.aim.said + "; the tool's end " + mm(now.into.how.above_ink_m, 1) +
                            " over the ink, " + mm(now.into.deep.slack_m, 2) + " of the bore to spare, machine " +
                            (now.into.runs ? "on" : now.into.dry ? "off (a dry dip: to the hover and back)" : "off"), op);
  std::vector<Leg> legs{Leg::approach};
  if (!now.into.dry) {
    legs.insert(legs.end(), {Leg::descend, Leg::dwell});
    if (now.into.how.drain_s > 0.0) legs.push_back(Leg::drain);
    legs.push_back(Leg::retract);
  }
  if (!onward || now.into.dry) legs.push_back(Leg::back);
  for (bool again = false;; again = true) {
    Cycle::Went went;
    Leg at = legs.front();
    for (const Leg leg : legs)
      if (at = leg; !(went = now.leg(leg, stopping)).ok()) break;
    if (went.ok()) {
      now.took();
      left = onward ? std::optional(now.left) : std::nullopt;
      if (onward && !now.into.dry) over = now.cap;
      return Next::ready;
    }
    say(Event::KIND_ERROR, std::string("dip ") + name(at) + ": " + went.why, op);
    if (went.status == "off" && !again) {             // it ended beside its place and nothing is wrong: out, and in again
      if (now.withdraw()) return left.reset(), Next::land;
      continue;
    }
    bool land = went.status == "land";
    if (went.status == "cancelled") {
      if (!ask.land_asked()) throw Cancelled{};       // the arm holds where it is, and the file says where that is
      land = true;
    } else if (!land) {
      land = ask.wait("latched", std::string("dip ") + name(at) + ": " + went.why, op, index, to, tell, stopping) == Answer::land;
    }
    land |= now.withdraw();
    left.reset();
    return land || ask.land_asked() ? Next::land : Next::again;
  }
}

// A dip of an earlier goal, or of a session that died, left the tool in a cap.
void Needle::Impl::leave_cap(const json::object& file, Run& to, const Tell& tell, const Stopping& stopping) {
  const auto* resource = object(file, "resource");
  if (!resource) throw Refused("nothing says how the tool stands in the cap: lift it out by hand and remove " + InCap::path(rig->arm));
  const auto op = text(file, "op");
  say(Event::KIND_PAGE, "the tool may be in " + text(file, "slot") + " (run " + text(file, "run") + "): out first", op);
  if (!seen) seen = scene.station();                  // the arm hides the tag there: the last place known has to do, the touch confirms it
  if (!seen) throw Refused("the tool may be in " + text(file, "slot") + ", and nobody knows where the palette stands: lift it out by hand "
                           "and remove " + InCap::path(rig->arm));
  Pose back = arm.tip();
  if (const auto* pose = file.if_contains("return_tcp")) back = tatbot_motion::json_matrix<4, 4>(*pose);
  left = back;
  serves_a_dip = true, seen->seen_at = arm.now();     // no second look
  const std::string id = op;
  std::optional<Cycle> out;
  try {
    out.emplace(*this, *resource, id, 0, to, tell, stopping);
  } catch (const Refused& why) {
    throw Refused("the tool may be in " + text(file, "slot") + ", and its way out is not known (" + why.what() + "): lift it out by hand and "
                  "remove " + InCap::path(rig->arm) + " first");
  }
  const bool land = out->withdraw();
  left.reset();
  if (land) throw LandNow{"the operator chose to land"};
}

Needle::Needle(std::shared_ptr<tatbot_session::MachineLink> machine, Arm& arm, const Moves& moves, const Eyes& eyes, Scene& scene, Ask& ask,
               std::shared_ptr<const Rig> rig)
    : impl_(std::make_shared<Impl>(std::move(machine), arm, moves, eyes, scene, ask, std::move(rig))) {}

std::optional<std::string> Needle::refuses(const Job& job) const try {
  auto& s = *impl_;
  const Book book(job, *s.rig);
  bool runs = false, dips = false;
  for (const auto& op : book.ops) {
    if (op.kind != "stroke" && op.kind != "dip" && op.kind != "tool_change") continue;
    const auto* with = book.resource(op.resource);
    if (!with) return op.id + " names a resource the program does not have";
    runs |= with->powered;
    if (op.kind == "dip" && !with->dip) return op.id + ": " + with->id + " takes no dips";
    dips |= with->dip.has_value();
  }
  if (runs) {
    if (!s.machine && s.rig->real()) return "the program runs the tattoo machine, and stack.yaml machine.switch is none";
    if (!s.answers_off(s.rig->confirm_s())) return "the tattoo machine's switch does not answer: " + s.machine->why_off();
  }
  if (!dips) return std::nullopt;
  s.palette = Palette::fitted(*s.rig);
  if (const auto why = s.palette->untouched(*s.rig)) return why;
  if (job.resume) return std::nullopt;                // begin() knows what is left to dip
  s.caps_ready(book, 0, nullptr, [](const Op&) { return false; });
  return std::nullopt;
} catch (const Refused& why) {
  return why.what();
}

void Needle::begin(const Job& job, Run& run, const Tell& tell, const Stopping& stopping) {
  auto& s = *impl_;
  {
    Book book(job, *s.rig);
    std::lock_guard lock(s.mutex);
    s.book = std::move(book);
  }
  s.run = &run;                                       // from here on a key counts
  // Which cartridge is on the arm: the last one the program put there before the first op that is left.
  std::size_t at = 0;
  const auto done = [&](const Op& op) { const auto status = run.status(op.id); return status == "done" || status == "skipped"; };
  for (; at < s.book.ops.size() && (job.from_op.empty() ? done(s.book.ops[at]) : s.book.ops[at].id != job.from_op); ++at)
    if (s.book.ops[at].kind == "tool_change") s.now(s.book.ops[at].resource);
  {
    std::lock_guard lock(s.mutex);
    const auto ledger = run.ledger();
    for (std::size_t from = 0, to; from < ledger.size(); from = to + 1) {
      to = std::min(ledger.find('\n', from), ledger.size());
      json::error_code torn;
      const auto row = json::parse(std::string_view(ledger).substr(from, to - from), torn);
      if (torn || !row.is_object() || text(row.as_object(), "event") != "dip_scale") continue;
      s.scale[text(row.as_object(), "resource")] = number(row.as_object(), "scale", 1.0);
    }
  }
  if (!s.scale.empty()) {
    std::string kept;
    for (const auto& [id, scale] : s.scale) kept += (kept.empty() ? "" : ", ") + id + " x" + std::to_string(scale).substr(0, 3);
    run.event(Event::KIND_DIP, "dip scales kept from the run: " + kept);
  }
  const bool rinses = s.palette && s.caps_ready(s.book, at, s.book.resource(s.installed), done);

  if (const auto& at = s.scene.station(); at && at->seen_at >= s.began) s.seen = at, s.serves_a_dip = true;
  if (const auto file = InCap::read(s.rig->arm)) {
    json::error_code torn;
    const auto dip = json::parse(*file, torn);
    if (!s.palette) s.palette = Palette::fitted(*s.rig);
    s.leave_cap(!torn && dip.is_object() ? dip.as_object() : json::object{}, run, tell, stopping);
  }
  // Before the first ink is on the needles, where it would dry while somebody looks for the water.
  if (rinses && s.seen && !s.seen->base_from_rinse) {
    s.cleared(stopping);
    if (!s.look(stopping) || !s.seen->base_from_rinse)
      throw Refused("the program rinses the needle, and the overhead camera does not see where the rinse holder stands: put it in its sight");
  }
}

void Needle::rests(std::size_t stroke) {
  impl_->off();
  impl_->uses(stroke);
  impl_->left.reset(), impl_->over.reset();           // it leaves the rinse cup for the page
  stands_still("depth hold");
}
void Needle::stands_still(const std::string& before) {
  if (powered()) impl_->surely_off(before);
}
bool Needle::powered() const {
  const auto* with = impl_->book.resource(impl_->installed);
  return with && with->powered;
}

Needle::Next Needle::before(const Job&, std::size_t stroke, Run& run, const Tell& tell, const Stopping& stopping, const Asks& asks) {
  auto& s = *impl_;
  const auto& op = s.book.ops[stroke];
  if (!s.uses(stroke)) return Next::ready;
  if (const auto why = powered() ? s.not_off("way to the next line") : std::nullopt)   // off the skin, until a person has seen to it
    return asks(*why) == Answer::land ? Next::land : Next::again;
  const auto why = s.dip_first(stroke, run.arc(op.id));
  if (!why) return Next::ready;
  run.event(Event::KIND_DIP, *why, op.id);
  const auto next = dip_for(op.resource, op.id, stroke, tell, stopping);
  return next == Next::ready ? Next::again : next;
}

Needle::Next Needle::dip_for(const std::string& resource, const std::string& op, std::size_t index, const Tell& tell, const Stopping& stopping) {
  auto& s = *impl_;
  const auto& with = *s.book.resource(resource);
  auto whole = with.whole;
  if (s.rinsed == with.id && with.first_dwell_s > 0.0) whole.at("dip").as_object()["dwell_s"] = with.first_dwell_s;   // it takes up its new colour
  const auto next = s.dip(whole, op, index, false, tell, stopping);
  if (next != Next::ready) return next;
  s.rinsed.clear();
  std::lock_guard lock(s.mutex);
  s.dipped.insert(with.id);
  s.inked_m = 0.0, s.asked = false;
  return Next::ready;
}

Needle::Next Needle::start(const Job&, std::size_t stroke, Run& run, const Tell& tell, const Stopping& stopping, const Asks& asks) {
  auto& s = *impl_;
  const auto& op = s.book.ops[stroke];
  const auto* with = s.book.resource(op.resource);
  if (!with || !with->powered) return Next::ready;
  std::string why;
  switch (s.start(op.id, why, asks)) {
    case Impl::Power::on: return Next::ready;
    case Impl::Power::again: return Next::again;
    case Impl::Power::land: return Next::land;
    default: return s.ask.wait("latched", why, op.id, stroke, run, tell, stopping) == Answer::land ? Next::land : Next::again;
  }
}

Needle::Next Needle::dip(const Job&, std::size_t index, Run& run, const Tell& tell, const Stopping& stopping) {
  auto& s = *impl_;
  const auto& op = s.book.ops[index];
  s.now(op.resource);
  if (const auto why = s.covered(index)) {
    run.row("skipped", op.id, index, {}, {{"reason", *why}});
    run.event(Event::KIND_DIP, "skipped: " + *why, op.id);
    return Next::ready;
  }
  run.row("sent", op.id, index);
  const auto next = dip_for(op.resource, op.id, index, tell, stopping);
  if (next == Next::ready) run.row("done", op.id, index);
  return next;
}

Needle::Next Needle::change(const Job&, std::size_t index, Run& run, const Tell& tell, const Stopping& stopping) {
  auto& s = *impl_;
  const auto& op = s.book.ops[index];
  const auto& with = *s.book.resource(op.resource);
  const auto* before = s.book.resource(s.installed);
  const bool same = before && before->tool == with.tool && before->ink == with.ink;
  const bool rinses = s.book.rinses(op, before);
  s.off();
  if (rinses || op.initial || same || run.status(op.id) == "sent") {   // a resumed run whose cartridge a person was asked for: it is made
    if (with.tool != s.rig->fitted.tool_id)
      throw Refused(with.id + " needs the " + with.tool + ", but the " + s.rig->fitted.tool_id + " is fitted: `tatbot ros cartridge fit " + with.tool + "`");
    if (rinses) {
      run.row("sent", op.id, index, {}, {{"resource", with.id}});
      run.event(Event::KIND_PAGE, "rinsing " + (before && before != &with ? before->ink + " out" : std::string("the cartridge")) + " before " + with.ink, op.id);
      const bool dips_next = index + 1 < s.book.ops.size() && s.book.ops[index + 1].kind == "dip" && s.book.ops[index + 1].resource == with.id;
      if (const auto next = s.dip(*with.rinse, op.id, index, dips_next, tell, stopping); next != Next::ready) return next;
      s.rinsed = with.id;
    }
    s.now(with.id);
    run.row("done", op.id, index, {}, {{"resource", with.id}});
    return Next::ready;
  }
  run.row("sent", op.id, index, {}, {{"resource", with.id}});
  const std::string fit = (op.wipe ? "wipe the print, then fit " : "fit ") + with.ink + " (" + with.tool + ", resource " + with.id + ") on the " + s.rig->arm + " arm, then resume";
  run.event(Event::KIND_PAUSE, fit + ": tatbot ros draw <program> --resume " + run.id(), op.id);
  throw LandNow{fit};                                 // a cartridge is changed at rest
}

std::optional<Needle::Dead> Needle::dead() const {
  const auto& s = *impl_;
  if (!s.runs || !s.machine) return std::nullopt;
  const double silent = s.machine->since_ran();
  if (silent < kSilent) return std::nullopt;
  return Dead{"the tattoo machine stopped: " + s.machine->why_off(), s.arm.now() - silent};
}

Guard Needle::guard() const {
  return powered() ? Guard::snag : Guard::none;
}

double Needle::metres_left() const {
  std::lock_guard lock(impl_->mutex);
  if (impl_->asked) return 0.0;
  const auto budget = impl_->budget_m();
  return budget ? std::max(0.0, *budget + tatbot_session::kChargeSlackM - impl_->inked_m) : std::numeric_limits<double>::infinity();
}

void Needle::live(double from_arc_m, std::shared_ptr<Live> live) {
  std::lock_guard lock(impl_->mutex);
  impl_->live = live, impl_->stroke_from_m = from_arc_m;
  impl_->ends_dry();
  if (impl_->asked) live->stop({Stop::Kind::dip_asked, "a dip was asked for"});   // between the look at the ink and now
}

void Needle::drew(double metres) {
  std::lock_guard lock(impl_->mutex);
  impl_->inked_m += metres;
  impl_->live.reset();
}

// `dip`: now, at the next safe point, and every later one a step sooner. `fewer_dips`: every later one a step later.
void Needle::key(const std::string& name) {
  if (name != "dip" && name != "fewer_dips") return;
  auto& s = *impl_;
  Run* const run = s.run;
  if (!run) return;
  const std::string sign = name == "dip" ? "+" : "-";
  std::string said;
  {
    std::lock_guard lock(s.mutex);
    const auto* with = s.book.resource(s.installed);
    std::string why;
    if (!with) why = "no cartridge is in use yet";
    else if (!with->dip) why = with->id + " (" + with->tool + ") takes no dips";
    else if (name == "dip" && s.dipping) why = "a dip is running";
    else if (name == "dip" && s.asked) why = "a dip is asked already";
    if (why.empty()) {
      const double old = s.scaled(with->id), now = tatbot_session::charge_stepped(old, name);
      s.scale[with->id] = now;
      if (name == "dip") {
        s.asked = true;
        if (const auto running = s.live.lock()) running->stop({Stop::Kind::dip_asked, "a dip was asked for"});
      }
      s.ends_dry();
      run->row("dip_scale", "", {}, {}, {{"resource", with->id}, {"scale", now}, {"key", sign}});
      char text[160];
      std::snprintf(text, sizeof text, "%s: %s dips every %.0f mm (x%.1f%s)%s", sign.c_str(), with->id.c_str(), with->budget_m(now) * 1e3, now,
                    now == old ? ", its limit" : "", name == "dip" ? "; dipping now" : "");
      said = text;
    } else {
      said = sign + ": " + why + "; nothing changed";
    }
  }
  run->event(Event::KIND_DIP, said);
}

bool Needle::withdraw(Run& run) {
  auto& s = *impl_;
  s.off();
  const auto status = s.arm.status();
  auto why = tatbot_session::continue_refusal(status.estop_ok, status.controller_error, 0.0, 0.0, false);
  if (!why) why = s.arm.unlatch();
  const auto& arm = s.rig->model.revolute_indices;
  const Joints here = s.arm.measured();
  if (!why && (here - s.rig->model.rest)(arm).cwiseAbs().maxCoeff() > kAtRest) try {
    auto out = s.moves.lift(here, -s.arm.tip().block<3, 1>(0, 2), s.rig->motion.approach_standoff_m, {}, false);
    out.what = "out of the snag";
    Watch watch;
    watch.guard = Guard::snag;                        // still: what holds the needle may hold on to it
    Live none;
    if (const Moved moved = s.arm.send(out, watch, none, [] { return false; }); !moved.ok()) why = moved.why;
  } catch (const Refused& no) {
    why = no.what();
  }
  run.event(Event::KIND_LATCHED, "snag guard: the needle stood off its commanded path, held in the work or carrying it; the machine off, " +
            (why ? "not withdrawn: " + *why + "; it holds there: free the needle, then continue or land" : std::string("withdrawn along the pen")));
  return !why;
}

void Needle::off() { impl_->off(); }
}  // namespace tatbot::native
