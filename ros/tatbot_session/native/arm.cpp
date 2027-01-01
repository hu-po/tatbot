#include "arm.hpp"
#include <atomic>
#include <chrono>
#include <thread>
#include <boost/json.hpp>
#include <joint_trajectory_controller/trajectory.hpp>
#include "driver_safety.hpp"
#include "joint_feed.hpp"
#include "names.hpp"
#include "probe_feed.hpp"
#include "tatbot_motion/clik_native.hpp"
#include "tatbot_motion/pen_up.hpp"
#include "tatbot_motion/timelaw_native.hpp"
#include "tatbot_motion/trim_native.hpp"
#include "tatbot_session/trajectory_plan.hpp"
#include "touch.hpp"
#include "trajectory_transport.hpp"

namespace tatbot::native {
namespace jtc = tatbot_session::jtc;
using tatbot_session::DriverSafety;
using tatbot_session::JointFeed;
using Safety = names::Safety;
using End = Moved::End;

namespace {
constexpr double kPoll = 0.01;               // s between two looks at the driver, the client and Live
constexpr double kStartOff = 0.02;           // rad: a plan from a pose the arm has left would snap there
constexpr double kBridge = 0.05;             // s: the controller splines from the measured joints to the first knot sent
constexpr double kBack = 0.05;               // s: how much of what lies behind the arm a replacement still has
constexpr double kJoin = 0.005;              // rad: how far a joined plan may start from the running one
constexpr double kLead = 0.08;               // s: a replacement later than this is not offered
constexpr double kSlowing = 5.0, kSlowest = 0.1;   // rad/s2, and s: a stop on the way is no harder and no quicker
constexpr double kRaiseStep = 2e-5;          // m: a smaller change of the raise is not worth a goal
constexpr int kDraw = 5, kDescend = 3, kTouch = 7;   // tatbot_interfaces/action/Draw PHASE_*

double first_arc(const tatbot_motion::SolveResult& plan) {
  for (Eigen::Index i = 0; i < plan.arc.size(); ++i) if (std::isfinite(plan.arc[i])) return plan.arc[i];
  return 0.0;
}
}  // namespace

struct Arm::Flying {
  Motion motion;                             // as planned, on its own clock
  tatbot_motion::TrimValues ramps;           // the raise in the knots sent, on the motion's clock
  double raise_from = 0.0;                   // m over the plan, at its first knot
  double asked = 0.0;                        // the raise last asked for
  Eigen::VectorXd times;                     // the knots sent, on the goal's clock
  Rows q, qd;
  tatbot_motion::LegIds phase;
  Eigen::Index base = 0;                     // the motion's first knot in them
  double begins = 0.0;                       // and its time
  Eigen::Index first = 0;                    // the first knot that goes out
  // A goal from rest has no start time on it: the controller begins it when it takes it. With one, a goal taken late would
  // begin in its middle, with a jump. `zero` is when that was, by the controller itself (ROS time). None until it has
  // said so, and until then nothing can replace the goal: a replacement runs on the same clock.
  std::optional<rclcpp::Time> zero;
  double start = std::numeric_limits<double>::infinity();   // the same, session clock. A little late until `zero` is known
  double due = 0.0;                          // a replacement that is not out by then would be a step: session clock
  jtc::Flight::Ptr flight;

  double height(double motion_time) const {  // the raise there
    return tatbot_motion::trim_value_impl(Eigen::VectorXd::Constant(1, motion_time), raise_from, ramps)[0];
  }
  // The raise still moves that way, and `want` is further on: that is for its next step. Every step starts from rest, so a key
  // held down, which asks again before the pen has got anywhere, would keep it standing. Less far or back: at once.
  bool on_its_way(double want, double motion_time) const {
    if (ramps.empty()) return false;
    const auto& last = ramps.back();
    return motion_time < last.t0_s + last.span_s && (want - last.to_m) * (last.to_m - last.from_m) > 0.0;
  }
  trajectory_msgs::msg::JointTrajectoryPoint knot(Eigen::Index i) const {   // as the controller gets it
    trajectory_msgs::msg::JointTrajectoryPoint out;
    out.time_from_start = rclcpp::Duration::from_seconds(times[i]);
    out.positions.assign(q.row(i).begin(), q.row(i).end());
    out.velocities.assign(qd.row(i).begin(), qd.row(i).end());
    return out;
  }
  bool can_raise() const { return motion.plan.knots.dq_dh && motion.plan.knots.axis; }
  // This one up to knot joins_at of its motion, then `next`. `live`: this one's.
  std::optional<Flying> then(const Motion& next, const Live& live, const tatbot_motion::MotionConfig& config) const {
    const auto n = next.plan.times.size();
    if (!next.joins_at || *next.joins_at <= 0 || *next.joins_at >= motion.plan.times.size() || !next.plan.ok() || n < 2)
      return std::nullopt;
    const double at = motion.plan.times[*next.joins_at], lower = motion.plan_raised_m - next.plan_raised_m;
    Flying out;
    out.motion = next;
    out.zero = zero, out.start = start;
    out.base = base + *next.joins_at, out.begins = begins + at;
    out.due = start + out.begins - kLead;
    out.times.resize(out.base + n);
    out.times << times.head(out.base), (next.plan.times.array() + out.begins).matrix();
    out.q.resize(out.base + n, q.cols()), out.qd.resize(out.base + n, q.cols());
    out.q.topRows(out.base) = q.topRows(out.base), out.qd.topRows(out.base) = qd.topRows(out.base);
    out.phase.resize(out.base + n), out.phase << phase.head(out.base), next.plan.phase;
    out.raise_from = height(at);             // it was planned from this plan's own knot, so it has the same way to go to where
                                             // the arm is. What is asked for is over each one's own plan
    if (out.can_raise()) {
      out.asked = bounded(next, live.raised() + lower, live.stands(), config.trim_limit_m);
      out.ramps = tatbot_motion::DispatchTrim{out.raise_from, out.asked}.compose(next.plan.times, next.plan.phase,
          next.plan.knots.q, next.plan.knots.qd, *next.plan.knots.dq_dh, next.plan.knots.tip, *next.plan.knots.axis, kDescend,
          config.approach_final_m, config.trim_speed_m_s, config.trim_min_s).second;
    } else if (std::abs(out.raise_from) > kRaiseStep) {
      return std::nullopt;
    }
    out.compose();
    if (!((out.q.row(out.base) - q.row(out.base)).cwiseAbs().maxCoeff() <= kJoin)) return std::nullopt;
    return out;
  }
  // The same way, but from the knot `at` on slowing down, until it stands `over` seconds later.
  Flying slowed(Eigen::Index at, double over, double step) const {
    const Eigen::Index more = std::max<Eigen::Index>(2, Eigen::Index(std::ceil(over / step))), n = at + 1 + more;
    Flying out = *this;
    out.times.conservativeResize(n), out.phase.conservativeResize(n);
    out.q.conservativeResize(n, q.cols()), out.qd.conservativeResize(n, q.cols());
    joint_trajectory_controller::Trajectory controller;
    trajectory_msgs::msg::JointTrajectoryPoint here;
    const rclcpp::Time origin(0, 0, RCL_ROS_TIME);
    Eigen::Index k = at + 1;
    for (Eigen::Index i = 1; i <= more; ++i) {
      const double u = double(i) / double(more), along = times[at] + slowing(u * over, over);
      while (k + 1 < times.size() && times[k] < along) ++k;
      // Between two knots by the controller's own code: what it flies when it slows down is what it would have flown.
      const auto from = knot(k - 1), to = knot(k);
      controller.interpolate_between_points(origin + from.time_from_start, from, origin + to.time_from_start, to,
                                            origin + rclcpp::Duration::from_seconds(along), here);
      out.times[at + i] = times[at] + u * over;
      out.q.row(at + i) = Eigen::RowVectorXd::Map(here.positions.data(), q.cols());
      out.qd.row(at + i) = (1.0 - u * u * u * (10.0 + u * (-15.0 + 6.0 * u))) * Eigen::RowVectorXd::Map(here.velocities.data(), q.cols());
      out.phase[at + i] = phase[k - 1];
    }
    return out;
  }
  static double slowing(double s, double over) {   // how much further on its way it is, `s` after it began to slow down
    const double u = std::clamp(s / over, 0.0, 1.0);
    return over * (u - u * u * u * u * (2.5 + u * (-3.0 + u)));
  }
  void compose() {                           // the plan and its raise, into the knots sent
    const auto& plan = motion.plan;
    if (!can_raise() || (ramps.empty() && raise_from == 0.0)) {
      q.bottomRows(plan.times.size()) = plan.knots.q;
      qd.bottomRows(plan.times.size()) = plan.knots.qd;
      return;
    }
    const auto raised = tatbot_motion::compose_trim(plan.times, plan.knots.q, plan.knots.qd, *plan.knots.dq_dh, plan.knots.tip,
                                                    *plan.knots.axis, raise_from, ramps);
    q.bottomRows(plan.times.size()) = std::get<0>(raised);
    qd.bottomRows(plan.times.size()) = std::get<1>(raised);
  }
};

struct Arm::Impl {
  std::string arm;
  std::shared_ptr<const Rig> rig;
  std::shared_ptr<const Scene> scene;
  rclcpp::Clock::SharedPtr clock;
  rclcpp::Context::SharedPtr context;        // the session's own: a sleep on the default one throws
  bool simulated = false;
  double landing_s = 45.0;
  JointFeed::Ptr joints;
  DriverSafety::Ptr safety;
  rclcpp::CallbackGroup::SharedPtr group;
  rclcpp::Subscription<DriverSafety::Message>::SharedPtr states;
  std::function<void()> changed;
  std::unique_ptr<jtc::Transport> controller;
  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr goals;

  std::atomic<bool> closing{false};          // nothing is sent any more
  std::atomic<bool> busy{false};             // one motion, one hold or one landing at a time
  std::mutex mutex;                          // of the two below: hold() comes from any thread
  std::uint64_t holds = 0;
  std::vector<jtc::Flight::Ptr> flights;     // what the controller may still be running
  std::optional<Flying> joined;              // Moved::into: running, and waiting for the next send(), on whose thread it is
  std::atomic<int> guard{0};                 // the one this arm asked for last
  double requests = 0.0;

  enum class Others { unasked, asked, stopped };
  std::atomic<Others> others{Others::unasked};   // goals of a session before this one
  void stop_others() {                       // any thread, and never waits
    auto now = Others::unasked;
    if (!others.compare_exchange_strong(now, Others::asked)) return;
    const bool there = controller->cancel_all([this](std::size_t goals) {
      if (goals) RCLCPP_WARN(rclcpp::get_logger("tatbot_session"), "the arm still flew a goal of an earlier session: stopped");
      others = Others::stopped;
    });
    if (!there) others = Others::unasked;
  }

  std::uint64_t held() { std::lock_guard lock(mutex); return holds; }
  double request_id(const char* ack) {       // the driver takes a number once, also one of the session before this one
    const auto values = safety->values();
    const auto last = values.find(ack);
    requests = std::max(requests, last == values.end() || !std::isfinite(last->second) ? 0.0 : last->second) + 1.0;
    return requests;
  }
  bool set_guard(Guard mode) {               // asked and answered
    guard = int(mode);
    safety->write({{"guard_mode", double(mode)}});
    return safety->wait("guard_mode", double(mode), 1.0, true);   // or it latched: the caller looks
  }
  bool guarded(Guard mode) const {           // by the driver's own word, in every message: one that started again has none on
    return guard == int(mode) && safety->wait("guard_mode", double(mode), 0.0);
  }
  std::string probe_fault() const {
    return safety->flag("probe_triggered") ? "the probe reads triggered when armed (still touching, or a broken wire)"
                                           : "no fresh probe frame";
  }
  void sleep(double seconds) const {
    if (simulated) clock->sleep_for(rclcpp::Duration::from_seconds(seconds), context);
    else std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
  }
  void cancel(std::initializer_list<jtc::Flight::Ptr> ending) {
    for (const auto& flight : ending) if (flight) flight->cancel();   // one accepted later is cancelled then
    for (const auto& flight : ending) if (flight) flight->wait(2.0, false);
  }
};

namespace {
struct Claim {                               // the arm, for as long as something moves it
  explicit Claim(std::atomic<bool>& busy) : busy_(busy), mine(!busy.exchange(true)) {}
  ~Claim() { if (mine) busy_ = false; }
  std::atomic<bool>& busy_;
  const bool mine;
};
}  // namespace

Arm::Arm(const rclcpp::Node::SharedPtr& node, const Rig& rig) : impl_(std::make_unique<Impl>()) {
  auto& s = *impl_;
  s.arm = rig.arm;
  s.clock = node->get_clock();
  s.context = node->get_node_base_interface()->get_context();
  s.simulated = rig.simulated();
  s.landing_s = rig.stack["safety"]["landing"]["budget_s"].as<double>(45.0);
  s.joints = JointFeed::open(node, names::joint_states, rig.arm, rig.model.joint_names, s.simulated);
  s.safety = std::make_shared<DriverSafety>(node, names::safety_group(rig.arm), names::safety_commands(rig.arm),
      names::safety_changes, DriverSafety::Texts(names::latch_texts.begin(), names::latch_texts.end()), s.simulated,
      double(Safety::GUARD_NONE));
  s.controller = std::make_unique<jtc::Transport>(node, names::trajectory(rig.arm));
  s.goals = node->create_publisher<trajectory_msgs::msg::JointTrajectory>(names::goals, 50);
  // A callback group of its own: the machine's off edge and every acknowledgement come this way.
  s.group = node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  rclcpp::SubscriptionOptions options;
  options.callback_group = s.group;
  s.states = node->create_subscription<DriverSafety::Message>(names::safety_states(rig.arm), rclcpp::QoS(10),
      [this](DriverSafety::Message::ConstSharedPtr message) {
        if (impl_->safety->update(*message) && impl_->changed) impl_->changed();
        impl_->stop_others();
      }, options);
}
Arm::~Arm() = default;

void Arm::use(std::shared_ptr<const Rig> rig, std::shared_ptr<const Scene> scene) {
  impl_->rig = std::move(rig);
  impl_->scene = std::move(scene);
}
std::optional<std::string> Arm::alone() {
  auto& s = *impl_;
  for (int k = 0; s.others != Impl::Others::stopped; ++k) {
    if (k == 250) {
      s.others = Impl::Others::unasked;      // the next goal asks again
      return "the trajectory controller is not there";
    }
    s.stop_others();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  return std::nullopt;
}
Joints Arm::measured() const { return impl_->joints->measured(2.0); }
std::optional<Joints> Arm::at(double session_time) const {
  for (int k = 0; k <= 10; ++k) {            // the joints come at 400 Hz: a moment that is just past is on its way
    const auto newest = impl_->joints->latest();
    if (newest && newest->second >= session_time) return impl_->joints->interpolate(session_time);
    impl_->sleep(0.005);
  }
  return std::nullopt;
}
Pose Arm::tip() const {
  if (!impl_->rig) throw std::logic_error("Arm::tip before Arm::use");
  return impl_->rig->kin->fk(measured());
}
Status Arm::status() const {
  const auto& safety = *impl_->safety;
  const bool unheard = safety.silent().has_value();   // before the flags and after them: it may begin or end in between
  const auto values = safety.values();
  const auto reason = values.find("latch_reason");
  return {safety.flag("latched"), safety.flag("estop_ok", 1.), safety.flag("controller_error"), safety.flag("landed"),
          safety.flag("probe_triggered"), reason == values.end() ? 0 : int(reason->second), safety.blocked().value_or(""),
          unheard || safety.silent().has_value()};
}
Stopping Arm::standing(Stopping stopping) const {
  return [this, stopping = std::move(stopping)] {
    if (stopping && stopping()) return true;
    if (const auto now = status(); now.latched || !now.estop_ok) throw Latched{(now.latched ? "latched: " : "") + now.text};
    return false;
  };
}
double Arm::now() const {
  return impl_->simulated ? impl_->clock->now().nanoseconds() * 1e-9
                          : std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::optional<Arm::Refusal> Arm::send_goal(Flying& goal, Way way, Guard guard) {
  auto& s = *impl_;
  const auto& safety = *s.safety;
  const auto refused = [](std::string why) { return Refusal{End::refused, std::move(why)}; };
  const auto holds = s.held();
  if (s.closing) return refused("the session closes");
  if (safety.values().empty()) return refused("the driver has not reported its safety state");
  // A landed arm ignores the goal, and the controller would report a success.
  if (safety.flag("landed")) return refused("the " + s.arm + " arm has landed and stays idle until it is woken");
  if (way != Way::holding) {
    if (safety.flag("latched")) return Refusal{End::latched, "latched: " + safety.latch().value_or("")};
    if (!safety.flag("estop_ok", 1.)) return Refusal{End::latched, "the e-stop is pressed or silent"};
  }
  if (safety.flag("controller_error")) return refused("the controller reports an error");
  if (!goal.q.allFinite() || !goal.qd.allFinite() || !goal.times.allFinite()) return refused("the plan is not finite");
  if (way == Way::from_rest) {
    Joints here;
    try {
      here = measured();
    } catch (const std::runtime_error& silent) {
      return refused(silent.what());
    }
    const auto& arm = s.rig->model.revolute_indices;
    const Joints first = goal.q.row(0).transpose();
    if (first.size() != here.size()) return refused("the plan has other joints than the arm");
    if (const auto off = tatbot_session::start_offset(first(arm), here(arm), kStartOff)) {
      char text[160];
      std::snprintf(text, sizeof text, "the way starts %.3f rad from where %s stands: it was planned from a pose the arm has left",
                    off->second, s.rig->model.joint_names[arm[off->first]].c_str());
      return refused(text);
    }
  }
  if (way != Way::holding) {
    if (!s.scene) return refused("nothing says what the arm must not hit");
    const auto going = goal.q.rows() - goal.first;
    const Scene scene = guard == Guard::probe ? s.scene->at_probe() : *s.scene;
    if (const auto why = scene.refusal(goal.q.bottomRows(going), goal.motion.with_tool)) return refused(*why);
    if (goal.motion.tool_in_hops)
      if (const auto why = scene.refusal_in_hops(goal.q.bottomRows(going), goal.phase.tail(going))) return refused(*why);
  }
  if (way == Way::replacing && now() > goal.due) return refused("it comes too late");
  if (way == Way::from_rest) {
    // Off and on again, or the driver keeps the baseline of an earlier motion. On, and answered, while the arm stands.
    if (s.guard != int(Guard::none) && s.guard != int(Guard::snag) && !s.set_guard(Guard::none))
      return refused("the driver did not take the guard off");
    if (!s.guarded(guard) && !s.set_guard(guard)) return refused("the driver did not arm the guard");
    if (safety.flag("latched")) {
      if (guard != Guard::probe || status().reason != Safety::LATCH_GUARD_PROBE)
        return Refusal{End::latched, "latched: " + safety.latch().value_or("")};
      return refused(s.probe_fault());               // send() frees the arm again
    }
  }
  if (!s.controller->wait(5.0)) return refused("the trajectory controller is not there");
  if (const auto why = alone()) return refused(*why);

  jtc::Action::Goal request;
  auto& out = request.trajectory;
  out.joint_names = goal.motion.plan.joint_names;
  const auto keep = way == Way::holding ? Eigen::VectorXi::Zero(1).eval()
                                        : tatbot_session::goal_indices(goal.times, goal.first, kBridge);
  for (const int i : keep) out.points.push_back(goal.knot(i));
  if (way == Way::replacing) out.header.stamp = goal.zero.value();
  {
    std::lock_guard lock(s.mutex);
    if (s.holds != holds) return Refusal{End::cancelled, "stopped before it was sent"};
    goal.flight = s.controller->submit(request, s.simulated);
    s.flights.erase(std::remove_if(s.flights.begin(), s.flights.end(), [](const auto& flight) { return flight->done(); }),
                    s.flights.end());
    s.flights.push_back(goal.flight);
  }
  // The bag's copy, on the clock it runs on: a replay splits the goal into its phases by them.
  boost::json::array phases;
  for (Eigen::Index i = goal.base; i < goal.phase.size(); ++i)
    if (i == goal.base || goal.phase[i] != goal.phase[i - 1])
      phases.push_back(boost::json::array{std::round(goal.times[i] * 1e4) / 1e4, goal.phase[i]});
  out.header.stamp = goal.zero.value_or(s.clock->now());
  out.header.frame_id = boost::json::serialize(boost::json::object{{"op", goal.motion.op}, {"what", goal.motion.what}, {"phases", phases}});
  s.goals->publish(out);
  return std::nullopt;
}

void Arm::end_guard() {
  auto& s = *impl_;
  if (s.guard == int(Guard::tip_lag) || s.guard == int(Guard::probe)) s.set_guard(Guard::none);
}

Moved Arm::send(const Motion& motion, const Watch& watch, Live& live, const Stopping& stopping) {
  auto& s = *impl_;
  Moved moved{};
  moved.arc_m = first_arc(motion.plan);
  moved.q = s.joints->positions().value_or(Joints{});
  const auto ended = [&](End end, std::string why) -> Moved& {
    moved.end = end, moved.why = std::move(why);
    return moved;
  };
  const Claim claim(s.busy);
  if (!claim.mine) return ended(End::refused, "another motion is running");
  if (!s.rig) return ended(End::refused, "Arm::send before Arm::use");
  if (!watch.cap && InCap::read(s.arm))               // only the needle's own legs, that watch the cap's wall
    return ended(End::refused, "the tool may be in a cap: the next draw takes it out along the cap's axis, or lift it out by hand and remove " +
                                   InCap::path(s.arm));
  const auto& plan = motion.plan;
  const auto n = plan.times.size();
  if (!plan.ok() || n < 2 || plan.knots.q.rows() != n || plan.knots.qd.rows() != n || plan.phase.size() != n)
    return ended(End::refused, "no plan to send");
  if (watch.pictures)
    if (auto blind = watch.pictures->blind(watch.pictures_since); !blind.empty()) return ended(End::refused, std::move(blind));
  if (watch.guard == Guard::tip_lag) {                // the driver takes what it feels first for the arm alone: that is the slow way
    const auto slow = tatbot_motion::guard_arm_time_s(plan.times, plan.phase);
    if (!slow || *slow > s.rig->tip_guard().rings_s || (plan.phase.array() == kDescend).any())
      return ended(End::refused, "a tip-lag guard is for the slow way down alone");
  }

  const auto holds = s.held();
  const double limit = s.rig->motion.trim_limit_m;
  Flying goal;
  if (s.joined && s.joined->motion.op == motion.op && s.joined->motion.plan.knots.q == plan.knots.q) {
    goal = *std::exchange(s.joined, std::nullopt);    // it already runs
    if (!s.guarded(watch.guard) && !s.set_guard(watch.guard)) return s.cancel({goal.flight}), ended(End::failed, "the driver did not arm the guard");
  } else {
    if (s.joined) s.cancel({std::exchange(s.joined, std::nullopt)->flight});
    goal.motion = motion;
    goal.times = plan.times;
    goal.q = plan.knots.q, goal.qd = plan.knots.qd, goal.phase = plan.phase;
    if (goal.can_raise()) {                           // a key pressed since it was planned: on the way down
      goal.asked = bounded(motion, live.raised(), live.stands(), limit);
      auto [raised, ramps] = tatbot_motion::DispatchTrim{0.0, goal.asked}.compose(plan.times, plan.phase, plan.knots.q, plan.knots.qd,
          *plan.knots.dq_dh, plan.knots.tip, *plan.knots.axis, kDescend, s.rig->motion.approach_final_m, s.rig->motion.trim_speed_m_s,
          s.rig->motion.trim_min_s);
      if (goal.asked != 0.0) goal.ramps = std::move(ramps), goal.compose();
    }
    if (stopping()) return ended(End::cancelled, "stop requested");
    if (auto no = send_goal(goal, Way::from_rest, watch.guard)) {
      const bool latched_by_probe = status().latched && status().reason == Safety::LATCH_GUARD_PROBE;
      end_guard();
      if (no->end == End::refused && latched_by_probe) unlatch_now();
      return ended(no->end, no->why);
    }
  }

  const double submitted = now(), delay = s.rig->model.command_delay_s;
  std::optional<Flying> offered;                      // a replacement the controller has not answered yet
  bool offered_joins = false;
  int told = -1;
  double told_at = 0.0, offered_at = 0.0, lead = std::max(s.rig->motion.trim_lead_s, kLead);
  std::optional<Motion> waiting;                      // the one to join on
  Eigen::Index draw_ends = -1;
  for (Eigen::Index i = 0; i < n; ++i) if (plan.phase[i] == kDraw) draw_ends = i;
  std::optional<std::pair<double, double>> slowed;    // from when on, and in how many seconds: it does not keep to its times then
  double joins_s = std::numeric_limits<double>::infinity();   // from there on it is the next one's way
  const auto on_plan = [&](double at) {               // the time on the motion's own clock at this session time
    const double t = at - goal.start;
    double on = slowed && t > slowed->first ? slowed->first + Flying::slowing(t - slowed->first, slowed->second) : t;
    return std::min(on - goal.begins, joins_s);
  };
  const auto clock = [&] { return on_plan(now()); };
  const auto knot_at = [&](double t) {
    return std::clamp<Eigen::Index>(std::upper_bound(plan.times.begin(), plan.times.end(), t) - plan.times.begin() - 1, 0, n - 1);
  };
  const auto arc_at = [&](Eigen::Index knot) {
    while (knot > 0 && !std::isfinite(plan.arc[knot])) --knot;
    return std::isfinite(plan.arc[knot]) ? plan.arc[knot] : first_arc(plan);
  };
  const auto look = [&] {                             // where it is, for the tracker, the feedback and the ledger's line
    const double at = now();
    const auto report = s.joints->latest();
    moved.knot = std::max(moved.knot, knot_at(clock()));
    if (report && (moved.track.empty() || report->second > moved.track.back().time)) {
      const auto knot = knot_at(on_plan(report->second - delay));   // the joints answer this late
      moved.arc_m = arc_at(knot);
      moved.track.push_back({report->second, moved.arc_m, plan.phase[knot] == kDraw, report->first,
                             s.joints->efforts().value_or(Joints{})});
      moved.q = report->first;
      if (watch.tell && (plan.phase[knot] != told || at - told_at >= 0.2))
        told = int(plan.phase[knot]), told_at = at, watch.tell(told, moved.arc_m);
    }
    live.reached(moved.arc_m, at);
  };
  // Nobody hears the joints: where the plan had them, for the arm flew on since they were last heard, and what it drew is not drawn
  // again. A touch answers only with what was heard. The next motion is refused.
  const auto stands_at = [&]() -> Joints {
    try {
      return s.joints->measured(0.3);                 // and no longer, for a needle still runs
    } catch (const std::runtime_error&) {
      if (watch.guard == Guard::tip_lag || watch.guard == Guard::probe) return moved.q;
      moved.arc_m = arc_at(moved.knot);
      return plan.knots.q.row(moved.knot).transpose();
    }
  };
  const auto stop = [&](End end, std::string why) -> Moved& {
    s.cancel({offered ? offered->flight : nullptr, goal.flight});
    look();
    if (!s.safety->flag("latched")) {
      s.sleep(delay);
      moved.q = stands_at();
      end_guard();
      return ended(end, std::move(why));
    }
    // The latch wins, whatever else ended the motion on the same poll.
    const auto values = s.safety->values();
    const int reason = status().reason;
    const bool own = (watch.guard == Guard::tip_lag && reason == Safety::LATCH_GUARD_TIP_LAG) ||
                     (watch.guard == Guard::probe && reason == Safety::LATCH_GUARD_PROBE);
    end_guard();
    if (!own) return ended(End::latched, "latched: " + s.safety->latch().value_or(""));
    if (!s.safety->flag("guard_tripped")) {
      const auto fault = s.probe_fault();
      unlatch_now();
      return ended(End::failed, fault);
    }
    for (std::size_t i = 0; i < names::trip_joints.size() && Eigen::Index(i) < moved.q.size(); ++i)
      moved.q[Eigen::Index(i)] = values.at(names::trip_joints[i]);
    return ended(End::tripped, "touched");
  };

  for (;;) {
    if (!goal.zero) {
      if ((goal.zero = goal.flight->begun())) goal.start = now() - (s.clock->now() - *goal.zero).seconds();
      else if (std::isinf(goal.start) && goal.flight->answered_at()) goal.start = *goal.flight->answered_at();
    }
    look();
    if (watch.pictures)
      if (auto blind = watch.pictures->blind(watch.pictures_since); !blind.empty()) live.stop({Stop::Kind::pictures_stopped, std::move(blind)});
    const double t = clock();
    if (s.safety->flag("latched")) return stop(End::latched, "");
    if (offered) {                                    // on the running goal's clock, so nothing is lost while it waits
      if (offered->flight->answered_at()) {
        if (offered->flight->id()) {
          if (offered_joins) {
            waiting = offered->motion, joins_s = plan.times[*waiting->joins_at];
            s.joined = std::move(offered);
          } else {
            goal = std::move(*offered);
          }
        } else if (!offered_joins) {
          goal.asked = offered->asked;                // refused: as it is, until the raise changes again
        }
        offered.reset();
      } else if (now() - offered_at > 1.0) {
        offered->flight->cancel();
        offered.reset();
      }
    }
    const auto& flying = waiting ? s.joined->flight : goal.flight;
    if (waiting && now() >= s.joined->start + s.joined->begins) {
      moved.into = std::exchange(waiting, std::nullopt);
      moved.knot = *moved.into->joins_at, moved.arc_m = arc_at(moved.knot);
      return ended(End::done, "joined on");
    }
    if (flying->done() && !(offered && !offered->flight->answered_at())) {
      look();
      if (s.safety->flag("latched")) return stop(End::latched, "");
      if (waiting) s.joined.reset();
      if (!flying->id()) return stop(End::failed, "the trajectory controller rejected the goal");
      const auto reply = flying->result();
      const bool good = reply && reply->status == action_msgs::msg::GoalStatus::STATUS_SUCCEEDED &&
                        reply->result.error_code == jtc::Action::Result::SUCCESSFUL;
      if (!good) {
        if (stopping() || s.held() != holds) return stop(End::cancelled, "stop requested");
        return stop(End::failed, "the trajectory controller: " + (reply ? std::to_string(reply->result.error_code) + " " +
                                                                  reply->result.error_string : "no result"));
      }
      s.sleep(delay);                                 // the joints read next answer its last command
      if (s.safety->flag("latched")) return stop(End::latched, "");
      moved.q = stands_at();
      moved.knot = n - 1, moved.arc_m = arc_at(n - 1);
      end_guard();
      if (s.safety->flag("latched")) return stop(End::latched, "");   // the guard tripped before it was off: a touch, not a fault
      return ended(End::done, "done");
    }
    const auto end_all = [&](End end, std::string why) -> Moved& {
      if (waiting) goal.flight = std::exchange(s.joined, std::nullopt)->flight;
      return stop(end, std::move(why));
    };
    const auto off_cap = [&] {                        // where it stands now, against what holds at this knot
      if (!watch.cap || !moved.q.size()) return false;
      watch.cap->sample(std::size_t(knot_at(on_plan(now() - delay))), moved.q);
      auto fault = watch.cap->fault();                // an old pose says nothing: unheard is off, too
      if (!fault && now() - moved.track.back().time > JointFeed::kFresh) fault = "nobody hears where " + s.arm + " stands: /joint_states is silent";
      if (fault) moved.stop = Stop{Stop::Kind::off_cap, *fault};
      return fault.has_value();
    };
    // Asked to stop, and nothing is wrong with the arm: it slows down along its way to a stand. A cancelled goal holds the arm
    // where its joints are, so the command jumps back by all they lag. It is cancelled only where nothing else comes in time, and
    // with the tool in a cap: it goes no deeper. Over the caps the pose is checked until the arm stands, and a fault cancels.
    const auto end_slowly = [&](End end, std::string why) -> Moved& {
      if (watch.cap && InCap::read(s.arm)) return end_all(end, std::move(why));
      Flying& runs = waiting ? *s.joined : goal;
      const auto last = runs.times.size() - 1;
      const auto stands = [&](jtc::Flight& flight, double by) {
        while (!off_cap() && !flight.done() && !s.safety->flag("latched") && s.held() == holds && now() < runs.start + by + 1.0) flight.wait(kPoll, false), look();
      };
      for (double ahead = kLead; !off_cap() && !offered && runs.zero && runs.flight->id() && ahead < 4.0 * kLead; ahead *= 2.0) {
        const double at = now() - runs.start;
        const Eigen::Index from = std::lower_bound(runs.times.begin(), runs.times.end(), at + ahead) - runs.times.begin();
        const double over = from >= last ? 0.0 : std::clamp(1.875 * runs.qd.row(from).cwiseAbs().maxCoeff() / kSlowing, kSlowest, 0.6);
        if (from >= last || runs.times[from] + over >= runs.times[last]) {   // it stands as soon by itself
          stands(*runs.flight, runs.times[last]);
          break;
        }
        Flying next = runs.slowed(from, over, 1.0 / s.rig->knot_rate_hz);
        next.first = tatbot_session::replacement_index(next.times, at, kBack);
        next.due = runs.start + runs.times[from] - 0.02;
        if (const auto no = send_goal(next, Way::replacing, watch.guard); look(), no) continue;
        slowed.emplace(runs.times[from], over);
        stands(*next.flight, runs.times[from] + over);
        if (next.flight->id()) runs.flight = next.flight;
        else next.flight->cancel(), slowed.reset();   // not taken: the old one still runs
        break;
      }
      if (watch.cap && runs.flight->done())           // the command stands, and the joints answer this late
        for (const double until = now() + delay; !off_cap() && now() < until;) s.sleep(kPoll), look();
      if (moved.stop) return end_all(End::stopped, moved.stop->why);
      return end_all(end, std::move(why));
    };
    if (s.held() != holds) return end_all(End::cancelled, "stop requested");
    if (!offered || now() - offered_at > 0.3) {       // else it is not known yet which of the two runs
      if (stopping()) return end_slowly(End::cancelled, "stop requested");
      if (auto why = live.stopped()) {
        moved.stop = why;
        return end_slowly(End::stopped, why->why);
      }
    }
    if (off_cap()) return end_all(End::stopped, moved.stop->why);
    if (!goal.flight->answered_at() && now() - submitted > 5.0) return end_all(End::failed, "no answer from the trajectory controller in 5 s");
    if (t > plan.times[n - 1] + 30.0) return end_all(End::failed, "no result 30 s past the end");

    if (watch.guard != Guard::none && !s.guarded(watch.guard) && !s.safety->flag("latched"))
      return end_all(End::failed, "the driver has let go of the guard");   // or a touch goes on to the end of its travel
    if (goal.zero && goal.flight->id() && !offered && !waiting && t > 0.0) {
      const double before = now();
      if (auto next = live.take_next()) {
        if ((offered = goal.then(*next, live, s.rig->motion))) {
          offered->first = tatbot_session::replacement_index(offered->times, now() - goal.start, kBack);
          offered_joins = true, offered_at = now();
          if (send_goal(*offered, Way::replacing, watch.guard)) offered.reset();   // its own lift ends it, pen up
        }
      } else if (const double want = bounded(motion, live.raised(), live.stands(), limit);
                 goal.can_raise() && std::abs(want - goal.asked) > kRaiseStep && draw_ends >= 0 && t + lead < plan.times[draw_ends] &&
                 !goal.on_its_way(want, t + lead)) {
        offered = goal;
        offered->asked = want;
        const double at = t + lead;
        offered->due = goal.start + goal.begins + at - 0.02;
        offered->ramps.push_back(tatbot_motion::trim_ramp(at, want, goal.raise_from, goal.ramps, s.rig->motion.trim_speed_m_s,
                                                          s.rig->motion.trim_min_s, tatbot_motion::kQuinticPeak, std::nullopt));
        offered->compose();
        offered->first = tatbot_session::replacement_index(offered->times, now() - goal.start, kBack);
        offered_joins = false, offered_at = now();
        if (send_goal(*offered, Way::replacing, watch.guard)) {
          if (now() < offered->due) goal.asked = want;   // refused: this motion stays as high as it is, until the raise changes
          offered.reset();                            // else only late: again, with more time
        }
        lead = std::max(s.rig->motion.trim_lead_s, 2.0 * (now() - before) + kLead);
      }
    }
    flying->wait(kPoll, false);
  }
}

std::optional<std::string> Arm::unlatch() {
  const Claim claim(impl_->busy);
  if (!claim.mine) return "another motion is running";
  return unlatch_now();
}

std::optional<std::string> Arm::unlatch_now() {
  auto& s = *impl_;
  if (!s.safety->flag("latched")) return std::nullopt;
  if (const auto why = s.safety->silent()) return why;
  if (!s.safety->flag("estop_ok", 1.)) return "the e-stop is pressed or silent";
  end_guard();                               // a probe that still reads pressed would latch it again. The snag guard stays
  // The driver frees the arm only when the command is where the arm stands: the controller still holds the old one.
  Flying hold;
  hold.motion.what = "hold";
  hold.motion.plan.joint_names = s.rig->model.joint_names;
  const Joints here = measured();
  hold.times = Eigen::VectorXd::Constant(1, 0.1);
  hold.q = here.transpose();
  hold.qd = Rows::Zero(1, here.size());
  if (const auto no = send_goal(hold, Way::holding, Guard::none)) return no->why;
  const bool there = hold.flight->wait(3.0, false) && hold.flight->id();
  const auto reply = hold.flight->result();
  if (!there || !reply || reply->result.error_code != jtc::Action::Result::SUCCESSFUL) {
    hold.flight->cancel();
    return "the trajectory controller did not hold the measured joints";
  }
  if (!s.safety->request("unlatch", "unlatch_ack", s.request_id("unlatch_ack"), 1.0)) return "the driver did not answer";
  if (s.safety->flag("latched")) return "the driver kept the latch (" + s.safety->latch().value_or("") + ")";
  return std::nullopt;
}

std::optional<std::string> Arm::land() {
  auto& s = *impl_;
  const Claim claim(s.busy);
  if (!claim.mine) return "another motion is running";
  if (s.closing) return "the session closes";
  if (s.safety->values().empty()) return "the driver has not reported its safety state";
  if (const auto why = s.safety->silent()) return why;
  if (InCap::read(s.arm)) return "the tool may be in a cap: lift it out by hand, then remove the in-cap file";
  if (s.safety->flag("controller_error")) return "the controller reports an error";
  if (!s.safety->flag("estop_ok", 1.)) return "the e-stop is pressed or silent";
  if (s.safety->flag("latched") && status().reason == Safety::LATCH_GUARD_SNAG) return "the needle is held: free it, then land";
  if (s.safety->flag("landed")) return std::nullopt;
  if (s.joined) s.cancel({std::exchange(s.joined, std::nullopt)->flight});
  if (s.guard != int(Guard::none)) s.set_guard(Guard::none);
  if (!s.safety->request("land", "land_ack", s.request_id("land_ack"), 2.0)) return "the driver did not answer the landing";
  if (!s.safety->flag("landing") && !s.safety->flag("landed")) return "the driver refused the landing";
  if (!s.safety->wait("landed", 1.0, s.landing_s + 5.0, true, true)) return "the arm is not at rest in time";
  if (!s.safety->flag("landed")) return "latched on the way down: " + s.safety->latch().value_or("");
  return std::nullopt;
}

void Arm::hold() {
  auto& s = *impl_;
  std::vector<jtc::Flight::Ptr> flights;
  {
    std::lock_guard lock(s.mutex);
    ++s.holds;                               // a goal about to go out does not, and one accepted later is cancelled
    flights = s.flights;
  }
  for (const auto& flight : flights) flight->cancel();
  if (!s.busy && s.guard != int(Guard::none)) s.set_guard(Guard::none);
}
// Nobody can stop the arm once this program is gone, and a goal the controller takes late would still run to its end. So: whoever
// moves the arm brakes, because `stopping` is true by now; then every goal is cancelled, and each has answered and is over.
void Arm::finish(double seconds) {
  auto& s = *impl_;
  using Clock = std::chrono::steady_clock;    // a simulator's may stand still
  const auto until = Clock::now() + std::chrono::duration<double>(seconds);
  while (s.busy && Clock::now() < until - std::chrono::duration<double>(0.5 * seconds)) std::this_thread::sleep_for(std::chrono::milliseconds(5));
  s.closing = true;
  hold();
  std::vector<jtc::Flight::Ptr> flights;
  {
    std::lock_guard lock(s.mutex);
    flights = s.flights;
  }
  for (const auto& flight : flights)
    if (!flight->wait(std::max(0.0, std::chrono::duration<double>(until - Clock::now()).count()), false))
      RCLCPP_ERROR(rclcpp::get_logger("tatbot_session"), "the session ends and the trajectory controller has not said that the arm stopped");
}
void Arm::close() {
  impl_->controller->close();                // cancels what still runs, while the node still spins
  impl_->joints->close();
  impl_->states.reset();
  impl_->group.reset();
}
void Arm::on_change(std::function<void()> tell) { impl_->changed = std::move(tell); }
std::shared_ptr<DriverSafety> Arm::safety() const { return impl_->safety; }
}  // namespace tatbot::native
