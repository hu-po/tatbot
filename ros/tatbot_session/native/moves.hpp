#pragma once
// Every way through the air. Returns plans or throws Refused. Never sends. All with the tool in the collision check
// (Motion::with_tool), except a touch's own way down; Toucher and Needle clear it on their own last legs.
#include "limb.hpp"
#include "scene.hpp"
#include "tatbot_motion/pen_up.hpp"

namespace tatbot::native {
struct Stance { Joints q; Pose heading = Pose::Identity(); double height_m = 0.0; };   // ready over a page
struct Wish {                                         // what a posture over a page should keep to. Empty: free
  std::optional<double> heading_rad;                  // the program's, and how far it may be turned from it
  double tolerance_rad = 0.0;
  std::optional<Pose> prefer;                         // the dips' heading: taken when it reaches as well as any other
  std::optional<Stance> kept;                         // the page's recorded one: the same skin reads the same from it
};

class Moves {
 public:
  Moves(std::shared_ptr<const Rig> rig, std::shared_ptr<const Scene> scene, std::shared_ptr<Limb> limb);
  Moves at_probe() const { return {rig_, std::make_shared<Scene>(scene_->at_probe()), limb_}; }   // for ways under the probe guard
  Motion travel(const Joints& from, const Pose& to, const std::vector<Eigen::Vector3d>& via = {}) const;
  // Straight, any direction, the turn kept: a lift, a needle's way out, a leg in a cap. No speed: approach's lift speed.
  // `with_tool` false: only for a way off the probe's ball, out of a snag or in a cap, where the tool touches what it leaves.
  Motion lift(const Joints& from, const Eigen::Vector3d& direction, double metres, std::optional<double> speed_m_s = {},
              bool with_tool = true) const;
  Motion hold(const Joints& at, double seconds, bool with_tool = true) const;   // stands there: a dip's dwell and drain
  // Up, along the skin's normal. none: it is so many standoffs over the skin already, which stands `risen_m` over the page.
  // `at_once`: without the slow first 3 mm, out of skin that came up. A needle under its surface leaves it later than that anyway.
  std::optional<Motion> off(const Joints& from, const Page& page, double risen_m = 0.0, int standoffs = 1, bool at_once = false) const;
  Motion joints(const Joints& from, const Joints& to) const;          // a joint move, refused when its way is not clear
  // A joint move to this pose, solved from where the arm stands. Refused when the tip dips over 10 mm under its lower end.
  Motion view(const Joints& from, const Pose& to) const;
  // A touch's way down. Two goals, and the arm stands between them: a guard goes on, and answers, only while it stands. So whatever
  // becomes of this program, without a guard the arm gets no nearer than touch.slow_above_m to where the touch expects something.
  struct Down { std::optional<Motion> fast; Motion slow; };
  Down descend(const Joints& from, const Pose& start, const Eigen::Vector3d& direction, double most_m, double slow_m_s, double expected_m) const;
  // The tip may go this way. Skin that nobody measured is not clear, so it goes: straight up from where it starts; over the skin
  // that was measured, at half a standoff or as low as it starts there; anywhere at Limb::ceiling() or higher, far aside of
  // the line between its ends higher yet; and down over its own rest. `lands`: straight down on its end too, which the caller knows to
  // be free. No limb and no sticker seen: true.
  bool clears(const Motion& way, bool lands = false) const;
  // Straight up by `up_m` at least, across over everything, straight down to there: the way where the direct one is not clear.
  std::vector<Motion> over_the_top(const Joints& from, const Joints& to, bool lands = false, double up_m = 0.0) const;
  // A joint move that keeps the tip `floor_m` over the page all the way, going up first when it must.
  std::vector<Motion> over_page(const Joints& from, const Joints& to, const Page& page, double floor_m) const;
  // That way, to the posture the page was set up with, over skin that stands `risen_m` over the page.
  std::vector<Motion> ready(const Joints& from, const Page& page, double risen_m) const;
  std::vector<Motion> past_station(const Joints& from, const Pose& to) const;    // up, across, down, from at_probe()
  // The heading and posture that reach the whole drawing, or the scan's whole tilt, and are clear on the way from `from`.
  // Solved from a fixed seed or from wish.kept, never from `from`: another posture reads the same page millimetres off.
  Stance stand(const Joints& from, const Page& page, const Rows& points_xy, const Wish& wish, double height_m) const;
  // Out of the overhead camera's sight, before the page is read again: to rest. Never throws: empty when the arm is out of sight,
  // or when no way is clear and it has to hold here. `say` hears that, and why.
  std::vector<Motion> clear_view(const Joints& from, const std::function<void(const std::string&)>& say) const;
  // The driver lands with one swing of every joint straight to rest and looks at nothing. What that swing does from here that it
  // must not: it meets something, or it takes the tip down over what nobody knows, or across from lower than it rests. none: it is clear.
  std::optional<std::string> swing(const Joints& from) const;
  // The way to its rest, up first. Empty: the driver's own swing does it, at rest already or over a limb that is known to lie clear of
  // it, or because no way up is left where no limb is known. Refused: there is none.
  std::vector<Motion> home(const Joints& from) const;
  Limb& limb() const { return *limb_; }               // whoever reads the page tells it
 private:
  std::shared_ptr<const Rig> rig_; std::shared_ptr<const Scene> scene_; std::shared_ptr<Limb> limb_;
};
}  // namespace tatbot::native
