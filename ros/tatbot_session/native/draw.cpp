#include "draw.hpp"
#include <future>
#include <boost/json.hpp>
#include <tatbot_interfaces/action/draw.hpp>
#include <tatbot_interfaces/msg/event.hpp>
#include <tatbot_interfaces/msg/safety_state.hpp>

namespace tatbot::native {
namespace {
using Event = tatbot_interfaces::msg::Event;
using Phase = tatbot_interfaces::action::Draw::Feedback;
using Safety = tatbot_interfaces::msg::SafetyState;
enum class Went { on, again, set_up };

struct Goal {                                         // what one goal carries from op to op
  Crew& c; const Job& job; std::optional<Page>& page; Run& run; const Tell& tell; const Stopping& stopping;
  std::size_t at = 0;                                 // the op it is at
  std::optional<Motion> running;                      // joined on by the stroke before: the arm is already in it, its row written
  int snags = 0;                                      // at this op
  int asked = 0;                                      // how often a person was asked
  double doubted = -1.0;                              // how far along it the skin last stopped it, m
  std::string why;                                    // the last reason to set the page up again
  bool down = false;                                  // the pen went down since the last set-up
  const std::string& op() const { return job.ops()[at].id; }
};

// The machine is off. false: the arm latched meanwhile and a person freed it, and nobody has answered the question itself.
bool ask_or_land(Goal& g, const std::string& kind, const std::string& why, const Stopping& stopping, bool typed_only = false) {
  ++g.asked;
  Answer answer = g.c.ask.wait(kind, why, g.op(), g.at, g.run, g.tell, stopping, typed_only);
  const bool answered = answer != Answer::stopped_meanwhile;
  if (!answered) answer = g.c.ask.wait("latched", "stopped while it waited", g.op(), g.at, g.run, g.tell, stopping);
  if (answer == Answer::land) throw LandNow{why};
  return answered;
}
bool ask_or_land(Goal& g, const std::string& kind, const std::string& why, bool typed_only = false) {
  return ask_or_land(g, kind, why, g.stopping, typed_only);
}

// A snagged needle comes out at once: waiting for a person would leave it in the skin. false: no snag, or it is still held.
bool came_out(Goal& g) { return g.c.arm.status().reason == Safety::LATCH_GUARD_SNAG && g.c.needle.withdraw(g.run); }

// A move with the pen up. false: latched and freed, start the op over. `risen`: the skin is watched, and what came of a move that it
// ended is put there. `to_its_end`: a cancel or a landing that is asked for meanwhile comes after it.
bool go(Goal& g, const Motion& motion, Guard guard, std::optional<Moved>* risen = nullptr, bool to_its_end = false) {
  const auto live = std::make_shared<Live>();
  Watch watch;
  watch.guard = guard;
  if (risen) g.c.follower.start(*g.page, motion, live);
  Moved moved = g.c.arm.send(motion, watch, *live, to_its_end ? Stopping([] { return false; }) : g.stopping);
  if (risen) {
    g.c.follower.finish(g.run);
    if (auto stop = live->stopped(); stop && moved.ok()) moved.end = Moved::End::stopped, moved.stop = std::move(stop);   // just as it ended
  }
  if (moved.ok()) return true;
  if (risen && moved.end == Moved::End::stopped) {
    *risen = moved;
    return false;
  }
  if (moved.end == Moved::End::cancelled) throw Cancelled{};
  if (moved.end == Moved::End::refused) throw Refused(motion.what + ": " + moved.why);
  if (came_out(g) && ++g.snags < 2) return false;
  ask_or_land(g, "latched", moved.why);
  return false;
}

// Nobody can plan a way up before the joints are heard: the pen stays where it stands until they are, for as long as that takes.
void heard(Goal& g) {
  for (bool said = false;;) try {
    g.c.arm.measured();
    return;
  } catch (const std::runtime_error& silent) {
    if (g.stopping()) throw Cancelled{};
    if (const auto status = g.c.arm.status(); status.latched) ask_or_land(g, "latched", status.text);
    else if (!std::exchange(said, true)) g.run.event(Event::KIND_PAGE, std::string("the pen comes up once the joints are heard again: ") + silent.what(), g.op());
  }
}

// Up, until it stands off the skin where that was last seen, which may be higher than the page says. A lift that latched left the
// pen down: once the arm is free again it is planned again from there. `at_once`: the skin comes up. That way takes a second, and nobody
// who says `land` or cancels in it leaves the pen half way: the skin once rose 12 mm past a needle that stood there.
void off(Goal& g, int standoffs = 1, bool at_once = false) {
  for (;;) {
    heard(g);
    const auto up = g.c.moves.off(g.c.arm.measured(), *g.page, g.c.follower.stands(*g.page), standoffs, at_once);
    if (!up) return;
    go(g, *up, g.c.needle.guard(), nullptr, at_once);
  }
}

// The pen stands low over the skin while `wait` plans something or waits for somebody. The skin is watched meanwhile, by the rule for
// a way over it: when it has come up to the pen, the pen goes up, and `wait` goes on from there. So it does, once, when nobody can
// watch it. true: it went up.
bool stands_low(Goal& g, const std::function<void(const Stopping&)>& wait) {
  for (bool rose = false, lost = false;; rose = true) {
    const auto live = std::make_shared<Live>();
    {
      struct Watched { Goal& g; ~Watched() { g.c.follower.finish(g.run); } } watched{g};
      Motion here;
      here.what = "stand", here.op = g.op();
      if (g.page) g.c.follower.start(*g.page, here, live);
      try {
        wait([&] { return live->stopped() || g.stopping(); });
      } catch (const Cancelled&) {
        if (!live->stopped()) throw;
      }
    }
    const auto stop = live->stopped();
    if (!stop) return rose;
    g.run.event(Event::KIND_PAGE, "the pen goes up: " + stop->why, g.op());
    off(g, 2, true);
    if (stop->kind != Stop::Kind::skin_off_plan && std::exchange(lost, true)) throw Refused(stop->why);
  }
}

// A way that may take a minute to plan. When the pen had to go up meanwhile it is planned again, from there.
std::vector<Motion> planned(Goal& g, const std::function<std::vector<Motion>()>& plan) {
  for (;;) {
    auto way = std::async(std::launch::async, plan);
    if (!stands_low(g, [&](const Stopping& stopping) {
          while (way.wait_for(std::chrono::milliseconds(50)) != std::future_status::ready && !stopping()) {}
        })) return way.get();
  }
}

// Off skin that moved, then out of the overhead camera's sight: what it waits for lies under the arm. It may move on, or nobody
// saw it, so a hover is too low for a way sideways: twice as high. The snag guard is off for the swing, because the wrist turns
// fast there and a needle in the air has nothing to snag on. false: no way there is clear, and the pen stands where it is.
bool clear(Goal& g) {
  if (g.page) off(g, 2, true);
  g.c.needle.stands_still("move of the arm");
  for (;;) {
    std::string stays;
    const auto ways = planned(g, [&] {
      stays.clear();
      return g.c.moves.clear_view(g.c.arm.measured(), [&stays](const std::string& why) { stays = why; });
    });
    if (!stays.empty()) g.run.event(Event::KIND_PAGE, stays, g.op());
    if (!stays.empty()) return false;
    if (std::all_of(ways.begin(), ways.end(), [&g](const Motion& way) { return go(g, way, Guard::none); })) return true;
  }
}

// Where the skin lies now, the pen off it. A wrist camera that sends nothing is waited for here, the overhead watching meanwhile:
// once pictures come the drawing goes on by itself. When they do not, the page is set up again, and that asks a person.
Follower::Before looked(Goal& g, const std::string& op, const Rows& points) {
  bool said = false;
  for (const double since = g.c.arm.now();;) {
    auto out = g.c.follower.before(*g.page, op, points, g.c.strokes.raise(), g.run, g.stopping);
    if (!out.silent.empty() && g.c.arm.now() - since > 30.0) out.set_up_again = true, out.why = out.silent;
    if (out.set_up_again || out.silent.empty()) return out;
    if (!std::exchange(said, true)) g.run.event(Event::KIND_PAGE, "the pen waits off the skin: " + out.silent, op);
  }
}

// The skin stopped a pen, by one picture perhaps, and one can be wrong. The pen is up: those taken now say whether the line goes
// on where it ended. A second time at one place it is not the picture. Skin that stands higher than a breath takes it did come up,
// if not as far: a hold taken on it now would not fit the older ones, and that once cost 0.4 mm of depth.
Went doubted(Goal& g, std::size_t i, const std::string& why) {
  const std::string& op = g.job.ops()[i].id;
  const double arc = g.run.arc(op), before = std::exchange(g.doubted, arc);
  g.why = why;
  if (arc - before < 0.003) return Went::set_up;
  const auto now = looked(g, op, g.c.strokes.points(op, arc));
  if (now.set_up_again) g.why = now.why;
  if (!now.set_up_again && now.shift.rise_m > kBreath) {
    char high[64];
    std::snprintf(high, sizeof high, ", and the skin stands %.1f mm higher there now", now.shift.rise_m * 1e3);
    g.why = why + high;
  }
  if (now.set_up_again || now.shift.rise_m > kBreath) return Went::set_up;
  g.run.event(Event::KIND_PAGE, "the pen came up (" + why + "), and the skin lies where it did: the line goes on", op);
  return Went::again;
}

Went recover(Goal& g, const Moved& moved, std::optional<std::size_t> i = {}) {   // a pass, or the stroke or the depth hold `i`: not at its end
  if (moved.end == Moved::End::cancelled) throw Cancelled{};
  if (moved.end == Moved::End::refused) throw Refused(g.op() + ": " + moved.why);
  if (moved.end == Moved::End::stopped) {
    g.c.needle.off();                                 // before the lift, as soon as the stroke has stopped
    heard(g);
    using Kind = Stop::Kind;
    const Stop& stop = *moved.stop;
    const bool rises = stop.kind == Kind::skin_off_plan || g.c.follower.stands(*g.page) > kBreath;
    off(g, rises ? 2 : 1, rises);                     // 20 mm in 3 s once caught up with a pen that had been lifted 20
    if (stop.kind == Kind::pictures_stopped)          // never down again without a person
      throw Refused(g.op() + ": " + stop.why + ". The scan stopped and the arm lifted off. "
                    "Get a live picture on the screen, then scan again");
    if (stop.kind == Kind::needle_dry || stop.kind == Kind::dip_asked || stop.kind == Kind::depth_taken ||
        stop.kind == Kind::machine_dead) return Went::again;   // dead: needle.before() asks a person, unless the switch answers again
    if (i) return doubted(g, *i, stop.why);
    g.why = stop.why;
    return Went::set_up;
  }
  const int asked = g.asked;
  if (moved.end == Moved::End::failed && !g.c.arm.status().latched) try {   // the arm is free: up before anybody is asked
    off(g);
  } catch (const Refused& no) {
    g.run.event(Event::KIND_PAGE, std::string("the pen stays where it stands: ") + no.what(), g.op());
  }
  if (came_out(g) && ++g.snags < 3) {
    g.why = "the needle snagged twice";
    return g.snags == 1 ? Went::again : Went::set_up;
  }
  if (g.asked == asked) ask_or_land(g, "latched", moved.why);   // not again for a way up that failed like it
  off(g);
  return Went::again;
}

// From where the arm is to a standoff over the start of this op's next line, and what the skin did there since the page was read.
Went over(Goal& g, std::size_t i, StrokeAsk& ask) {
  auto& c = g.c;
  const Rows points = c.strokes.points(ask.op, ask.from_arc_m);
  if (const auto why = c.follower.too_high(*g.page, ask.op, points, ask.raise_m)) {
    g.why = *why;
    return Went::set_up;
  }
  std::optional<Moved> risen;                         // the skin came up to the pen on the way
  // Where the straight way does not do. The skin is watched on these legs as on that one, and the last one comes down under its guard.
  const auto round = [&](std::vector<Motion> legs) {
    return std::all_of(legs.begin(), legs.end(), [&](Motion& leg) {
      leg.op = ask.op;
      return go(g, leg, leg.what == "way down" ? c.needle.guard() : Guard::none, &risen);   // none for a swing, as in clear()
    });
  };
  const auto straight = [&] {
    c.skinner.cover(*g.page, points, [&sheet = c.sheet](double since) { return sheet.lies(since); }, g.run, g.stopping);
    ask.page = *g.page;                               // cover may have fitted it anew
    ask.from = c.arm.measured();
    g.tell(ask.op, i, Phase::PHASE_TRAVEL, ask.from_arc_m);
    const auto way = c.strokes.hover(ask);
    if (c.moves.clears(way, true)) return go(g, way, c.needle.guard(), &risen);
    c.needle.stands_still("way over the limb");       // straight there it would pass over skin that nobody measured
    return round(planned(g, [&c, to = Joints(way.plan.knots.q.bottomRows(1).transpose())] {
      return c.moves.over_the_top(c.arm.measured(), to, true);
    }));
  };
  try {
    if (!straight()) return risen ? recover(g, *risen, i) : Went::again;
  } catch (const Unfollowed& no) {
    // From this posture the arm cannot follow the way: a wrist stood at its singularity once, and that ended a drawing at line 174
    // of 319. Up, by a joint move to the posture the page was set up with, and down from there. That way passes over all of the
    // drawing, not over this line alone, and no higher for a pen that the keys raised.
    if (const auto why = c.follower.too_high(*g.page, ask.op, c.strokes.drawing(g.job), 0.0)) {
      g.why = *why;
      return Went::set_up;
    }
    g.run.event(Event::KIND_PAGE, std::string(no.what()) + ". So up, and down from the posture over the page");
    try {
      off(g);
      c.needle.stands_still("way round");
      const auto ready = [&c, page = *g.page, stands = c.follower.stands(*g.page)] { return c.moves.ready(c.arm.measured(), page, stands); };
      if (!round(planned(g, ready)) || !straight()) return risen ? recover(g, *risen, i) : Went::again;
    } catch (const Refused& neither) {
      throw Refused(std::string(no.what()) + "; nor from the posture over the page: " + neither.what());
    }
  }
  const auto before = looked(g, ask.op, points);
  if (before.set_up_again) {
    g.why = before.why;
    return Went::set_up;
  }
  ask.shift = before.shift;
  ask.from = c.arm.measured();
  return Went::on;
}

// The pen stands where this cartridge draws next, machine off, until the person has set its depth with the keys and takes it: one
// window after the other. The skin is watched meanwhile, because it may go away. It comes before the first dip: no ink dries.
Went depth(Goal& g, std::size_t i) {
  auto& c = g.c;
  const std::string& op = g.job.ops()[i].id;
  c.needle.rests(i);
  StrokeAsk ask{op, *g.page, {}, c.arm.measured(), g.run.arc(op), c.strokes.raise(), {}};
  if (const auto went = over(g, i, ask); went != Went::on) return went;
  auto standing = c.strokes.hold(ask);
  g.run.row("depth_hold", ask.op, i, {}, c.strokes.held(ask.op, nullptr));
  g.down = true;
  Moved moved{};
  while (standing) {
    auto live = std::make_shared<Live>();
    c.strokes.live(*standing, live);
    c.follower.start(*g.page, *standing, live);
    g.tell(ask.op, i, Phase::PHASE_SETTLE, ask.from_arc_m);
    Watch watch;
    watch.guard = c.needle.guard();
    moved = c.arm.send(*standing, watch, *live, g.stopping);
    c.follower.finish(g.run);
    if (!moved.ok()) break;
    ask.from = c.arm.measured();
    ask.raise_m = c.strokes.raise();
    standing = c.strokes.hold(ask);                   // none: it was taken in the window's last moment
  }
  g.run.row("depth_hold", ask.op, i, {}, c.strokes.held(ask.op, &moved));
  if (!moved.ok()) return recover(g, moved, i);
  off(g);
  return Went::again;
}

void sent(Goal& g, std::size_t i, double from) {      // on disk before the pen goes down
  const std::string& op = g.job.ops()[i].id;
  g.down = true;
  g.run.row("sent", op, i, from, g.c.strokes.sent(op));
  g.run.event(Event::KIND_OP_SENT, g.c.strokes.said(op), op);
}

Went stroke(Goal& g) {
  auto& c = g.c;
  const std::string& op = g.op();
  const double from = g.run.arc(op);
  Motion motion;
  if (g.running) {
    motion = *std::exchange(g.running, std::nullopt);
  } else {
    // A person may be minutes at the machine's switch, and the pen stands low over the skin. Once he has answered nobody asks again,
    // though the skin comes up in that moment. An arm that latched meanwhile is freed here: nothing else asks for that.
    const Needle::Asks asks = [&](const std::string& why) {
      bool answered = false;
      stands_low(g, [&](const Stopping& until) { if (!answered) ask_or_land(g, "pause", why, until), answered = true; });
      return Answer::go_on;
    };
    // The machine is off for the dip's ways, the looks and the hover. It comes on over the start, right before the plan.
    const auto ink = c.needle.before(g.job, g.at, g.run, g.tell, g.stopping, asks);
    if (ink == Needle::Next::land) throw LandNow{"the operator chose to land"};
    if (ink == Needle::Next::again) return Went::again;
    StrokeAsk ask{op, *g.page, {}, c.arm.measured(), from, c.strokes.raise(), {}};
    if (const auto went = over(g, g.at, ask); went != Went::on) return went;
    const auto machine = c.needle.start(g.job, g.at, g.run, g.tell, g.stopping, asks);
    if (machine == Needle::Next::land) throw LandNow{"the operator chose to land"};
    if (machine == Needle::Next::again) return Went::again;
    ask.from = c.arm.measured();
    motion = c.strokes.plan(ask);
    sent(g, g.at, from);
  }

  auto live = std::make_shared<Live>();
  c.strokes.live(motion, live);
  const bool metres = g.job.ops()[g.at].kind == "stroke";   // how far along dots is their number: the program says when they dip
  if (metres) c.needle.live(from, live);
  c.follower.start(*g.page, motion, live);
  // The next stroke is planned while this one is drawn, from the knot where this one has flown off the skin. This one keeps
  // its own lift, so a next plan that is late or refused leaves the pen up.
  const auto knot = motion.plan.fly_end ? tatbot_session::fly_splice(motion.plan.times, *motion.plan.fly_end) : std::nullopt;
  if (knot && c.strokes.joined(g.job, g.at, c.needle.metres_left()) && g.run.status(g.job.ops()[g.at + 1].id).empty()) {
    const std::string& next = g.job.ops()[g.at + 1].id;
    c.strokes.prepare({next, *g.page, motion.shift, motion.plan.knots.q.row(*knot).transpose(), 0.0, c.strokes.raise(), knot},
                      live, [&c, page = *g.page, points = c.strokes.points(next)] { return c.follower.now(page, points, c.strokes.raise()); });
  }
  Watch watch;
  watch.guard = c.needle.guard();
  std::optional<double> died;
  watch.tell = [&g, &died, from, live](int phase, double arc_m) {
    g.tell(g.op(), g.at, phase, std::max(from, arc_m));
    if (died) return;
    if (const auto dead = g.c.needle.dead()) died = dead->since, live->stop({Stop::Kind::machine_dead, dead->why});
  };
  Moved moved = c.arm.send(motion, watch, *live, g.stopping);
  if (!moved.into) c.needle.off();
  // This one ends in the ledger before the next one begins there. That one's row has to be on disk before its pen is down:
  // nothing slow comes before it.
  while (died && !moved.track.empty() && moved.track.back().time > *died) moved.track.pop_back();
  Drawn drawn = c.strokes.drawn(op, *g.page, moved);
  if (died && !moved.into) {                          // what still needles were dragged over is not drawn
    const double ran = std::max(from, moved.track.empty() ? from : moved.track.back().arc_m);
    if (ran < drawn.arc_m - 1e-3) drawn.arc_m = ran, drawn.finished = false;
  }
  g.run.row(drawn.finished ? "done" : "aborted", op, g.at, drawn.arc_m, drawn.row);
  if (moved.into) sent(g, g.at + 1, 0.0);
  c.follower.finish(g.run);
  if (metres) c.needle.drew(std::max(0.0, moved.arc_m - from));
  if (!moved.ok()) return recover(g, moved, g.at);
  g.running = std::move(moved.into);
  if (!g.running && c.follower.doubts()) return doubted(g, g.at, "the skin was seen to move as " + op + " ended");
  return Went::on;
}
}  // namespace

std::optional<std::string> refusal(const Crew& c, const Job& job, const Stopping& stopping) {
  bool found = job.from_op.empty();
  for (const auto& op : job.ops()) {
    found |= op.id == job.from_op;
    if (op.kind != "stroke" && op.kind != "stipple" && op.kind != "probe_fan" && op.kind != "dip" && op.kind != "tool_change")
      return op.id + ": session does not know the op " + op.kind;
  }
  if (!found) return "the program has no op " + job.from_op;
  for (const auto& why : {c.strokes.refuses(job), c.needle.refuses(job), c.prober.refuses(job, stopping), c.pages.refuses(job),
                          c.follower.refuses(job)})
    if (why) return why;
  return std::nullopt;
}

// What it was told, else its substrate. Over a practice part the overhead camera sees whoever stands behind the bench.
static bool on_a_person(const Job& job) {
  const auto program = boost::json::parse(job.program->utf8_document());
  const auto *told = program.as_object().if_contains("works_on"), *skin = program.as_object().if_contains("substrate");
  if (told && !told->is_null()) return *told == "person";
  return skin && *skin == "human_skin";
}

void draw(Crew& c, const Job& job, std::optional<Page>& page, Run& run, const Tell& tell, const Stopping& stopping) {
  Goal g{c, job, page, run, tell, stopping, 0, {}, 0, {}};
  const bool person = on_a_person(job);
  c.strokes.begin(job, run);
  c.needle.begin(job, run, tell, stopping);
  c.prober.prepare(job, run);

  const auto& ops = job.ops();
  // What --from-op leaves out stays left out: a later resume without it would ink what may be on the skin already.
  if (!job.from_op.empty())
    for (; g.at < ops.size() && ops[g.at].id != job.from_op; ++g.at)
      if (const auto was = run.status(ops[g.at].id); was.empty() || was == "aborted")
        run.row("skipped", ops[g.at].id, g.at, {}, {{"reason", "left out by --from-op " + job.from_op}});
  bool interrupted = job.resume;                      // the old page is asked for until it has answered once
  int stops = 0, tries = 0;                           // of a pen that was down, and set-ups that never brought it there
  double last_arc = -1.0;
  while (g.at < ops.size()) {
    if (stopping() && !g.running) throw Cancelled{};  // a joined stroke is ended, and written down, by stroke()
    if (person) c.scene->person(c.eyes.body(), c.arm.now());
    const auto& op = ops[g.at];
    const std::string status = run.status(op.id);
    if (status == "done" || status == "skipped") {
      ++g.at, stops = tries = g.snags = 0, last_arc = g.doubted = -1.0;
      continue;
    }
    const bool inks = op.kind == "dip" || op.kind == "tool_change";
    if (status == "sent" && !g.running && !inks) {   // a crash: only a person knows how much of it is on the skin
      const std::string why = op.id + " was being drawn when the session ended";
      const Answer answer = c.ask.wait("uncertain", why + ": look at the skin, then draw it again or skip it (`tatbot ros decide redraw` or `skip`)",
                                       op.id, g.at, run, tell, stopping);
      if (answer == Answer::land) throw LandNow{why};   // a person's word, or nobody's: it also lands by itself
      if (answer == Answer::skip) run.row("skipped", op.id, g.at);
      else run.row("aborted", op.id, g.at, 0.0, {{"reason", "redraw"}});
      continue;
    }
    Went went = Went::on;
    try {
      if (!page) {
        while (const auto moved = c.follower.overhead_moved(stopping)) {
          if (ask_or_land(g, "pause", "the page: " + *moved, true)) c.follower.goes_on(run);
        }
        tell(op.id, g.at, Phase::PHASE_TOUCH, 0.0);
        const Rows all = c.strokes.drawing(job), left = c.strokes.left(job, run);
        if (interrupted) page = c.pages.kept(job, all, left, run.ledger(), run, stopping);
        interrupted = false;
        if (!page) page = c.pages.find(&job, all, left, run, stopping);
        run.row("page", "", {}, {}, {{"page", boost::json::parse(page->record_json)}});
      }
      // The next line that is drawn with the cartridge that is on the arm. What comes before a change of cartridge comes first.
      const auto finished = [&run](const std::string& id) { const auto now = run.status(id); return now == "done" || now == "skipped"; };
      auto next = g.at;
      while (next < ops.size() && (ops[next].kind == "dip" || finished(ops[next].id))) ++next;
      if (const bool draws = next < ops.size() && (ops[next].kind == "stroke" || ops[next].kind == "stipple");
          draws && !g.running && c.strokes.holds(ops[next].id)) {
        went = depth(g, next);
      } else if (inks) {                              // the page is found by then: no needle dries while it is looked for
        const auto then = op.kind == "dip" ? c.needle.dip(job, g.at, run, tell, stopping)
                                           : c.needle.change(job, g.at, run, tell, stopping);
        if (then == Needle::Next::land) throw LandNow{"the operator chose to land"};
      } else if (op.kind == "probe_fan") {
        const Moved scanned = c.prober.pass(*page, job, g.at, run, tell, stopping);
        g.down = true;                                // it threw before the lens went down, or that was sent
        if (!scanned.ok()) went = recover(g, scanned);
      } else {
        went = stroke(g);
      }
    } catch (const SetUpAgain& moved) {
      g.why = moved.why;
      went = Went::set_up;
    } catch (const Latched& latch) {
      if (!came_out(g) || ++g.snags > 1) ask_or_land(g, "latched", latch.why);
      if (page) off(g);
    }
    if (went != Went::set_up) continue;
    c.needle.off();                                   // after a snag it may still run: up to a minute of waiting, a new set-up
    const bool away = clear(g);
    const auto waits = [&](const std::function<void(const Stopping&)>& wait) { away ? wait(stopping) : void(stands_low(g, wait)); };
    if (g.at + 1 == ops.size() && run.status(op.id) == "done") break;   // it moved in the last lift: nothing left to wait for
    if (std::exchange(g.down, false)) {               // again and again at one place is the skin there, not a moved sheet
      const double arc = run.arc(op.id);
      stops = arc - last_arc < 0.003 ? stops + 1 : 1;
      last_arc = arc, tries = 0;
      if (stops > 3) throw Refused(op.id + " stopped again and again at one place: " + g.why + ". See to that, then go on with the drawing");
    } else if (++tries == 5) {
      waits([&, answered = false](const Stopping& until) mutable {
        if (!answered) ask_or_land(g, "pause", "the page was set up 5 times and " + op.id + " did not begin, the last time because " + g.why +
                                                   ". See to that, then continue", until);
        answered = true;
      });
      tries = 0;
    }
    run.event(Event::KIND_PAGE, "the page is set up again: " + g.why);
    for (bool waited = false; !waited;) try {
      waits([&](const Stopping& until) {
        while (const auto why = c.follower.still(1.0, run, until)) {
          if (ask_or_land(g, "pause", "the page: " + *why, until, c.follower.asks_of_camera())) c.follower.goes_on(run);
        }
      });
      waited = true;
    } catch (const Latched& latch) {
      ask_or_land(g, "latched", latch.why);           // then it waits anew: nobody watched the sheet meanwhile
    }
    c.follower.forget();
    page.reset();
  }
}
}  // namespace tatbot::native
