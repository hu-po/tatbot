#pragma once
// The guarded touch, the plain moves calibration asks for, and the way down to rest.
#include <tatbot_interfaces/action/touch.hpp>
#include "arm.hpp"
#include "moves.hpp"
#include "run.hpp"

namespace tatbot::native {
struct Touched {
  bool tripped = false; Pose contact = Pose::Identity(); Joints q; Track track; int phase = 0;
  double travel_m = 0.0, speed_m_s = 0.0;             // for touch.json, as is the way back from the ball
  std::optional<Eigen::Vector3d> backed_off;
};
struct Known {                                        // what else is known of the contact at a point. All of it may be missing
  std::optional<double> height_m;                     // the skin over the page there, from an earlier touch
  double pad_m = 0.0;                                 // the page is the top of a gel pad this thick: the way down ends half way through it
  std::vector<double> met;                            // how high over the page its other touches found the skin
  std::optional<double> above_m;                      // a wide face starts this high over the page: the skin may have risen since
  // What the ultrasound picture shows after this time: skin, air, or it cannot tell. Waits for it. Believed at a point only if it
  // showed air there, with the lens in the air.
  std::function<std::optional<bool>(double since)> skin;
  Watch watch;                                        // its pictures: when they stop, the touch lifts and ends in Refused
};

class Toucher {   // a way sideways starts off whatever the tip stands on: Toucher::rise
 public:
  Toucher(Arm& arm, const Moves& moves, std::shared_ptr<const Rig> rig);
  // Down along `direction` under the guard. A probe touch needs `expected_m`, may not go further than a little past it,
  // and backs off until the probe reads released. Nothing met: not tripped, and no error. A latch that is not this touch's own
  // guard: Latched, here and in page_points.
  // Never further than motion.yaml touch.max_travel_m, and never so fast that the guard feels nothing yet where it expects contact.
  Touched down(const Pose& start, const Eigen::Vector3d& direction, Guard guard, double most_m, double slow_m_s,
               double expected_m, Run& run, const Stopping& stopping);
  // MODE_MOVE and MODE_VIEW. With the tool in the collision check, under the probe guard too. Where the direct way does not clear the
  // limb (Moves::clears) it goes over the top. Refused: a place under Limb::ceiling() where nobody measured the skin.
  Joints go(const Pose& target, Guard guard, bool view, const std::optional<Page>& page, const Stopping& stopping);
  // Two or more trips that agree at each point: a joint's own stiction can trip the guard in the air.
  // `contact` is their mean height. A tool with no wrist gauge (Rig::wrist_gauge) takes the touch.face_* heights and speeds, and on a
  // page nobody touched yet comes down under the guard all the way from where it stands: Refused when it meets something over it.
  std::vector<Touched> page_points(const Page& page, const Rows& points_xy, const Pose& heading, Run& run,
                                   const Stopping& stopping, const Known& known = {});
 private:
  void rise(const Pose& to, const std::optional<Page>& page, const Stopping& stopping);
  std::vector<Motion> clear_of_limb(const Moves& moves, std::vector<Motion> ways, bool planned) const;   // these, or over the top to where they end
  Arm& arm_; const Moves& moves_; std::shared_ptr<const Rig> rig_;
};

// As good as at rest: the tip is clear of the skin although nobody knows where the skin is. No camera that saw the page from
// above says that it is: a limb stands higher than its stickers do.
bool near_rest(const Arm& arm, const Rig& rig);

// How much nearer the skin may be than the page says: nothing touched or gauged it, and the cameras read a limb up to 9 mm wrong.
inline double unsure_m(const Page& page) { return page.measured ? 0.0 : 0.010; }

// Where a refused landing left the arm. The caller keeps it from one landing to the next, longer than a goal.
struct Held {
  Joints q;
  bool snagged = false;
  bool told = false;                                  // a person asked for that landing and heard why it was not made
  bool off = false;                                   // it is clear of the skin and waits for its way home: the next one lifts no further
  bool runs = false;                                  // told, and also that the machine may be running
};

class Lander {
 public:
  Lander(Arm& arm, const Moves& moves, std::shared_ptr<tatbot_session::MachineLink> machine, std::shared_ptr<const Rig> rig);
  // Off the skin first, then the driver's landing. nullopt: at rest. Else why the arm still holds where it is.
  // `page`: the one in use. None, or the tip is beside its print: it always withdraws along the pen first.
  // `clear_of_skin`: the caller checked the way (a calibration at the palette), so no lift. Not for an arm that latched since, or
  // that a landing left on the skin.
  // `asked`: a person's Decide on an idle arm. A run's own landing and the Land action are not.
  //
  // 1. The machine asked off before anything else.
  // 2. No landing with a tool that may be in a cap, or with a controller error.
  // 3. After a snag (the arm is latched by the snag guard, or `held` says so): out along the needle first, the guard still
  //    on, and only then the lift. If the guard holds that way out too, hold: a person frees the needle, and until then
  //    nobody's word lands it.
  // 4. The lift goes along the skin's normal to the standoff, at least 40 mm. With no way free along the pen, then half as
  //    far each way, then in 5 mm steps along the pen. No skin known there and not at rest: out along the pen.
  // 5. A lift that failed with the tip under 20 mm over the skin (no height known: short of its way out): the arm HOLDS THERE
  //    AND DOES NOT LAND, because the landing turns the wrist and sweeps the needles across the skin. Every later landing tries
  //    the lift again and holds again. Only a person's second `land` lands from there when that lift fails as well: `asked`,
  //    `held->told`, and the arm still stood at `held->q`. By the way home of 6 when there is one. Over a limb only by that.
  // 6. Off the skin, but with no way home that is clear: the arm holds there, whoever asks and however often.
  // 7. Off the skin, but the machine's switch does not answer that it is off since it was last asked on, or says that it runs: the
  //    arm holds there. A person cuts the machine's power, and his second `land` counts as in 5.
  std::optional<std::string> land(const std::optional<Page>& page, bool clear_of_skin, bool asked, std::optional<Held>& held, Run* run);
 private:
  std::optional<std::string> clear(const std::optional<Page>& page, bool snagged, Run* run);
  Arm& arm_; const Moves& moves_; std::shared_ptr<tatbot_session::MachineLink> machine_; std::shared_ptr<const Rig> rig_;
};

// Written before a dip goes down, removed after it is out. Same file as today: ~/.local/state/tatbot/in-cap-<arm>.json
struct InCap {
  static std::optional<std::string> read(const std::string& arm);   // "" when it cannot be read: that counts as a tool in a cap
  static void write(const std::string& arm, const std::string& json);
  static void clear(const std::string& arm);
  static std::string path(const std::string& arm);
};
}  // namespace tatbot::native
