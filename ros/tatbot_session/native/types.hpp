#pragma once
// Plain data of the session. Nothing here acts, sends or knows ROS.
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include <Eigen/Core>
#include "tatbot_motion/solver.hpp"
#include "tatbot_motion/stroke_planner.hpp"
#include "tatbot_session/program.hpp"

namespace tatbot::native {
using Joints = Eigen::VectorXd;                       // controller order, rad
using Pose = Eigen::Matrix4d;                         // base_from_x, metres
using Rows = tatbot_motion::RowMatXd;                 // one row of joints per knot
using Skin = tatbot_motion::StrokeRequest::Surface;   // the fitted curve over a page
using Stopping = std::function<bool()>;               // the client cancelled, or the session closes

struct Refused : std::runtime_error { using std::runtime_error::runtime_error; };  // said before any motion
struct Unfollowed : Refused { using Refused::Refused; };   // not for what stands in the way: the solver cannot follow it from here
struct Cancelled {};                                  // the goal ends, the arm holds where it is
struct LandNow { std::string why; };                  // the operator chose it: the app lands, the goal ends
// The skin moved, or did not read, while it was measured and before anything was drawn on it. Whoever throws it has lifted
// the pen off. The loop clears the view, waits until the skin lies still and finds the page again, a few times at one place.
struct SetUpAgain { std::string why; };
// The arm latched while a page was found, a hold read or a skin touched. Thrown by those who cannot ask a person themselves:
// the loop asks, lifts and starts the op over. In a touch goal it ends the goal, and the arm holds.
struct Latched { std::string why; };
// Draw feedback: the op, its index, a PHASE_* of Draw.action, how far along it.
using Tell = std::function<void(const std::string& op, std::size_t index, int phase, double arc_m)>;

enum class Guard : int { none = 0, tip_lag = 1, probe = 2, snag = 3 };   // = the driver's GuardMode

// A stroke's correction: the design moves in the page's plane and the fitted skin stays where it is, so the planner gets
// an ordinary surface and the moved points (SavedStrokeSession::inputs, corrected_points_m). A larger move is a new set-up.
struct Shift {
  Eigen::Matrix3d in_plane = Eigen::Matrix3d::Identity();   // for points of the page's plane, not of the flat print (carried)
  double rise_m = 0.0;                                // the skin stands this much higher than the fit
  double largest_m = 0.0;
};

struct Motion {                                       // a plan. Only Arm::send turns one into movement
  tatbot_motion::SolveResult plan;                    // knots at the controller's rate
  std::string what, op;                               // "lift", "travel", ... and the program's op or ""
  double plan_raised_m = 0.0;                         // the raise already in the knots
  double room_down_m = 0.0;                           // how much lower than its knots it may ride: what the planner left under
                                                      // the depth bound. 0: not at all
  Shift shift;                                        // a stroke: the correction its points were planned with
  // The fitted tool counts in the collision check. False only for a way that takes the tip to, along or off what it is meant
  // to touch or enter: a stroke, a pass, a touch's own way down and its way back, the legs in and out of a cap. A move under
  // the probe guard keeps the tool in (Scene::at_probe). A stroke's plan has passed refusal_hovering.
  bool with_tool = true;
  double up_to_m = 0.0;                               // the raise may go up that far, when that is more than pen.trim.limit_m
  bool tool_in_hops = false;                          // without it, but not in its hops through the air (PHASE_TRAVEL): a
                                                      // stroke joined on, dots. Nothing there is meant to be touched
  std::optional<Eigen::Index> joins_at;               // it starts on this knot of the motion before it. none: from rest
};

struct Stop {                                         // why a running motion should end early
  // depth_taken: the person took the depth in a depth hold. Not a fault.
  // machine_dead: its switch no longer says that it runs. camera_silent: the wrist camera sends no pictures.
  enum class Kind { skin_moved, skin_off_plan, page_lost, camera_silent, pictures_stopped, needle_dry, dip_asked, off_cap, depth_taken, machine_dead };
  Kind kind;
  std::string why;
};

struct Sample { double time = 0.0, arc_m = 0.0; bool pen_down = false; Joints q, effort; };   // measured, session clock
using Track = std::vector<Sample>;                    // on the way, 100 Hz

struct Moved {                                        // what came of one Arm::send
  enum class End { done, tripped, stopped, cancelled, latched, refused, failed };
  End end;
  std::string why;                                    // refused: nothing was sent. latched may also mean nothing was sent
  std::optional<Stop> stop;                           // end == stopped
  Joints q;                                           // measured at the end. tripped: the driver's trip_q, the instant of it
  Eigen::Index knot = 0;                              // last knot reached of the motion that ended
  double arc_m = 0.0;                                 // along the stroke, design metres, never less than where the motion
                                                      // starts. A pass: the index of its spot. 0 off both
  std::optional<Motion> into;                         // the arm is already running this one: Live::next, joined on
  Track track;                                        // the ledger's drawn line and the probe's best angle come from it
  bool ok() const { return end == End::done; }
};

struct Page {                                         // where the drawing goes, as of one reading
  Pose base_from_page = Pose::Identity();
  std::optional<Skin> skin;                           // none: flat
  Eigen::Vector2d size_m{0, 0}, clear_m{0, 0};
  double sigma_m = 0.0, seen_at = 0.0;                // session clock
  bool measured = false;                              // touched or gauged, not only seen from above
  std::string source, record_json;                    // the ledger's page row: a resume reads it back
};

struct Job {                                          // one program and what the client asked
  std::shared_ptr<const tatbot_session::ProgramSnapshot> program;
  std::string from_op, run_id;
  bool resume = false;
  const std::vector<tatbot_session::Operation>& ops() const { return program->operations(); }
};
}  // namespace tatbot::native
