#pragma once
// The arm. The only file that may include trajectory_transport.hpp, and send_goal() is the only function that sends a goal.
#include <algorithm>
#include <cmath>
#include <memory>
#include <rclcpp/node.hpp>
#include "live.hpp"
#include "scene.hpp"
#include "tatbot_motion/dip_sensor.hpp"

namespace tatbot_session {
class SessionControl; class MachineLink; class ProbeFeed; class DriverSafety;
}

namespace tatbot::native {
struct Watch {                                        // what else ends this motion, besides Live and the client
  // Armed and answered while the arm stands, before the goal goes out, or nothing is sent. Tip lag is for a slow way down alone:
  // the fast one lags enough to trip it, so that is a goal of its own (Moves::descend).
  // tripped: the driver latched with this guard's own reason, and Moved::q is where it did. A probe that is silent, or reads
  // pressed when armed, is refused, and the arm is free again. A snag is `latched`: the needle is held by something.
  Guard guard = Guard::none;
  // An ultrasound probe on its way down or on the skin. Without a live picture nothing is sent; when they stop on the way: Stop
  // pictures_stopped.
  std::shared_ptr<tatbot_session::ProbeFeed> pictures;
  double pictures_since = 0.0;                        // when it went down: a gap in the pictures since then counts, also one that ended
  std::shared_ptr<tatbot_motion::DipSensor> cap;      // sampled with the knot and the measured joints at each poll. Its fault
                                                      // is Stop off_cap: the needle left the cap's bore
  // On its way: the PHASE_* the arm is in by its own joints, and how far along the stroke. At each new phase and 5 times a
  // second, on the thread of send(), so it may not wait for anything.
  std::function<void(int phase, double arc_m)> tell;
};

struct Status {
  bool latched, estop_ok, controller_error, landed, probe_triggered;
  int reason;                                         // tatbot_hardware::names::LatchReason
  std::string text;
  bool unheard;                                       // the driver is silent: then `latched` and not `estop_ok`, though nobody pressed it
};

class Arm {
 public:
  explicit Arm(const rclcpp::Node::SharedPtr& node, const Rig& rig);
  ~Arm();
  void use(std::shared_ptr<const Rig> rig, std::shared_ptr<const Scene> scene);   // at a goal's start, never during a motion
  // The controller flies a goal to its end although the session that sent it is gone. A new session stops that one as soon as
  // it sees the controller, for nobody watches it. Waits up to 5 s until that is done; why not. Every goal asks here first, and
  // so does a program before a person is asked about the stroke it was in.
  std::optional<std::string> alone();
  Joints measured() const;                            // now, at most 0.3 s old. Throws when /joint_states is silent
  std::optional<Joints> at(double session_time) const;   // waits up to 50 ms for a time not reached yet. none: not measured then
  Pose tip() const;
  Status status() const;
  // `stopping` for a wait in which the arm only stands: Latched as soon as it is, or the e-stop is pressed. A person is asked
  // then, and not when what was waited for has come.
  Stopping standing(Stopping stopping) const;
  double now() const;                                 // the session clock

  // THE ONE WAY A PLAN BECOMES MOVEMENT. In this order: another motion running; landed; latched or e-stop; controller error;
  // the start; Scene::refusal on exactly the rows sent, with the motion's with_tool; guard not acknowledged; no trajectory
  // server in 5 s. Any of them: nothing was sent. An arm that is latched already, or an e-stop pressed or silent, is
  // Moved::latched, so that a person is asked. All others are Moved::refused. A goal accepted after a stop is cancelled, and
  // however late the controller takes one, it begins at its start.
  // Tripped: latched by this motion's own guard, and for the probe with guard_tripped 1. A probe that is silent, or reads
  // pressed when it is armed, latches too without a touch: that is Moved::refused, says which, and send() unlatches it again.
  // The start: a motion from rest begins within 0.02 rad of the measured joints. A raise, or a stroke with joins_at, replaces
  // the running plan on its own clock and begins on that plan's own knot instead: the joints arrive about 95 ms late, so at
  // travel speed the measured ones always lag. One that is refused is left out, and the running plan goes on to its own end.
  // The raise sent is bounded(...), whoever asked for it. A joined stroke eases from the raise the arm has.
  // Given the motion the arm is already running (Moved::into), it stays with that one and sends nothing new.
  Moved send(const Motion& motion, const Watch& watch, Live& live, const Stopping& stopping);

  // Why not. Sends the measured joints first, so no step. A tip-lag or probe guard goes off first; the snag guard stays.
  std::optional<std::string> unlatch();
  // The driver's staged landing. Why not: a tool that may be in a cap, a needle that is held, a controller error, the e-stop.
  // Never lifts: Lander does that first.
  std::optional<std::string> land();
  // Interlock. What the arm makes of a raise asked for, keys and tracker together: with the raise already in the knots never past
  // the pen's trim limit (motion.yaml pen.trim.limit_m; up, also the motion's own), and never lower than the depth bound leaves
  // under the skin as it stands now (Live::stands). The planner left room_down_m under the skin it knew, the fit and shift.rise_m.
  // Skin that has risen past all of that takes the pen up with it.
  static double bounded(const Motion& motion, double raise_m, double stands_m, double trim_limit_m) {
    const double rose = std::max(0.0, stands_m - std::max(0.0, motion.shift.rise_m));
    const double down = std::min(std::max(0.0, trim_limit_m + motion.plan_raised_m), motion.room_down_m - rose);
    const double up = std::max(0.0, std::max(trim_limit_m, motion.up_to_m) - motion.plan_raised_m);
    return std::clamp(std::isfinite(raise_m) ? raise_m : 0.0, std::min(-down, up), up);
  }
  void hold();                                        // cancel whatever runs; any thread, and at every goal's end
  void finish(double seconds);                        // the program ends: the arm stands when this returns, and is sent nothing more
  void close();
  void on_change(std::function<void()> tell);         // a safety flag changed. Set before the node spins
  std::shared_ptr<tatbot_session::DriverSafety> safety() const;   // for SessionActions and the machine's off edge
 private:
  struct Impl; std::unique_ptr<Impl> impl_;
  struct Flying;                                      // a goal as it was sent: arm.cpp
  struct Refusal { Moved::End end; std::string why; };
  // EVERY goal goes out here, and every refusal is here. Its only callers: send(), for a motion, its way to rest when it is
  // cancelled, a raise and a joined stroke, and the hold inside unlatch(), which sends the measured joints themselves while the
  // arm is latched.
  enum class Way { from_rest, replacing, holding };
  std::optional<Refusal> send_goal(Flying& goal, Way way, Guard guard);
  std::optional<std::string> unlatch_now();           // for whoever already holds the arm
  void end_guard();                                   // tip lag and probe: off when their motion ends
};
}  // namespace tatbot::native
