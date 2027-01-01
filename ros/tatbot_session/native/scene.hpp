#pragma once
// What the arm must not hit: itself, the room, the palette, the person. Answers, never plans or moves.
#include "rig.hpp"
#include "tatbot_motion/collision_guard.hpp"
#include "tatbot_motion/obstacles.hpp"
#include "tatbot_session/trajectory_plan.hpp"

namespace tatbot_session { class RegisteredGuard; }   // scene.cpp and the files that plan include registered_guard.hpp

namespace tatbot::native {
struct Station {                                      // the palette as it stands now
  Pose base_from_palette = Pose::Identity();
  std::optional<Eigen::Vector3d> ball;                // the touched ball, base frame
  std::optional<Pose> base_from_rinse;
  double seen_at = 0.0;                               // session clock. 0: from the file, an earlier session's: it keeps the arm
                                                      // off, and never aims a dip or a touch
  std::string measured_utc;                           // the newest one is kept
  std::string record_json;                            // tatbot.station-fix/1, as calibration and locate_palette write it. "": a
                                                      // palette that a touch placed, for this goal only
  // From such a record. Refused: another arm's, not the overhead camera's, or numbers that are no place.
  static Station parse(const std::string& record_json, const std::string& arm);
};

class Scene {
 public:
  // Itself, the room, the last palette known. `known`: what an earlier goal's scene knew.
  explicit Scene(std::shared_ptr<const Rig> rig, const std::optional<Station>& known = {});
  // Why this way must not be sent. `with_tool` is the motion's: without it RegisteredGuard leaves the fitted tool out.
  std::optional<std::string> refusal(const Rows& way, bool with_tool) const;
  // This scene for the ways under the driver's probe guard. The tool keeps its 10 mm there too, but from the touch probe's collar
  // and body it keeps them with its real end, which is flat: the capsules that stand for it for every other part reach 4 mm
  // under a marker's, 24 mm under a lens.
  Scene at_probe() const;
  // The same with the tool, for the hops alone that a way without it makes: Motion::tool_in_hops. `phase`: one for each row.
  std::optional<std::string> refusal_in_hops(const Rows& way, const tatbot_motion::LegIds& phase) const;
  // The same with the tool on a way that draws: as if it hovered there. `lowest_m`: over the skin, below 0 in it.
  std::optional<std::string> refusal_hovering(const tatbot_motion::KnotSamples& way, double lowest_m) const;
  bool clear(const Joints& q, bool with_tool, double extra_m = 0.0) const;
  // The room and the last palette known, as their files are now: before every goal, and before a landing between two, for
  // somebody may have measured either since. Refused when the room cannot be used: then what stood there before still does.
  void read();
  // The palette's file is there and says nothing usable: why, and what to do. Until read() finds a better one or station() is
  // told a place, refusal() lets nothing move, and nobody lands. Not thrown by read(): a drawing first looks for the palette.
  const std::optional<std::string>& lost() const;
  // Keeps the arm off the palette standing there. Refused when its shape cannot be built, as above.
  void station(const Station& station);
  const std::optional<Station>& station() const;                      // the last one known
  // Eyes::body(), at this session time. Advice for choosing a way, never a refusal. "": nobody there.
  void person(const std::string& body_json, double now);
  double person_gap_m(const Rows& way) const;
  const tatbot_session::RegisteredGuard& guard() const;               // for the planner's own worker
  std::string describe() const;                                       // one line for the log
 private:
  struct Impl; std::shared_ptr<Impl> impl_;
  bool at_probe_ = false;
};
}  // namespace tatbot::native
