#pragma once
// Follows the skin: corrects a stroke before it is sent, watches it while the pen is down, waits until it lies still.
#include "arm.hpp"
#include "sheet.hpp"
#include "skin.hpp"

namespace tatbot::native {
constexpr double kBreath = 0.001;                     // m: skin that breathes or sways comes up by less (0.9 at most, 20 October)

class Follower {
 public:
  Follower(const Arm& arm, Sheet& sheet, const Skinner& skinner, const Eyes& eyes, std::shared_ptr<const Rig> rig);
  std::optional<std::string> refuses(const Job& job) const;           // the page must be followed and this cannot do it
  // shift: for the plan, its rise never under 0: a stroke may ride higher than its plan, not lower. seen: the reading itself,
  // for the probe.
  struct Before { bool set_up_again = false; std::string why, silent; Shift shift; Seen seen; };
  // With the pen off the skin. `points_xy`: the op's own, where the correction has to be right. silent: the wrist camera sends
  // nothing, and the overhead alone vouches for the page. Enough to wait here, too little to go down.
  // `keyed_m`: the person's keys, over the plan. What they raise the pen by is taken off how high the skin reads, as in a stroke.
  // What they lower it by is not counted here.
  // `touched`: of whoever touches the skin again when it moved. How far the sheet may go along its normal then counts from there.
  struct Touched { double rise_m, up_m, down_m; };    // the stickers' shift.rise_m at the last touch, and how far from it
  Before before(const Page& page, const std::string& op, const Rows& points_xy, double keyed_m, Run& run, const Stopping& stopping,
                const std::optional<Touched>& touched = {});
  // The newest at these points, for a stroke joined on while drawing. none: nothing was read since the running stroke began, or
  // the skin there stands so far off the fit that before() would ask for a new set-up. A page that nobody follows: no shift at all.
  std::optional<Shift> now(const Page& page, const Rows& points_xy, double keyed_m) const;
  // Why no pen may even hover over these points: as the last stroke saw the sheet, the skin there stands up to it.
  std::optional<std::string> too_high(const Page& page, const std::string& op, const Rows& points_xy, double keyed_m) const;
  // Its own thread writes to live. Compares with stroke.shift, what the stroke was planned with, never with nothing. A way that draws
  // nothing only ends when the skin comes up to it. So does a "stand": no plan at all, the arm stands there and waits.
  void start(const Page& page, const Motion& stroke, std::shared_ptr<Live> live);
  void finish(Run& run);                                              // joins it, writes the track rows. The destructor joins too
  bool doubts() const;                                                // it stopped the last stroke, or found why as that was over
  // How far over the fit the skin stands under the pen, by whoever saw it highest: the pen has to be lifted off that. What the
  // overhead has seen since the pen was stopped counts too, because skin goes on rising. Not while a stroke is watched.
  double stands(const Page& page) const;
  // Before a new set-up, the arm out of the way: waits until the sheet lies still, as long as that takes, and says every 30 s what
  // for. By its stickers from above, against what the same camera read before: that holds for one that was moved, too, once it
  // stands. nullopt: it lies still. Else for a person: the overhead camera itself was moved, or the wrist camera sends nothing.
  // Sets run.sheet_away while it waits. Latched: the arm did, or the e-stop is pressed. Where the arm could not get out of the way, a
  // "stand" may be watched meanwhile.
  std::optional<std::string> still(double at_least_s, Run& run, const Stopping& stopping);
  void forget();                                      // a new page follows: nothing measured against the old one is used near the skin again
  // The overhead camera itself was moved: no page is placed by it alone. For a person. An alarm that passes by itself within
  // 15 s, which this waits for, is none.
  std::optional<std::string> overhead_moved(const Stopping& stopping) const;
  bool asks_of_camera() const;                        // what the two above just told is that, and not a silent wrist camera
  // The person who was told of that said `continue`: it holds for this goal and for the camera as it stands now.
  void goes_on(Run& run);
 private:
  struct Impl; std::shared_ptr<Impl> impl_;
};
}  // namespace tatbot::native
