#pragma once
// Reads the skin's height with the wrist camera and fits the curve the strokes ride on.
#include "arm.hpp"
#include "moves.hpp"
#include "run.hpp"
#include "sheet.hpp"

namespace tatbot::native {
// The skin under the tip against the fit: over_m > 0 is higher. outside: skin was seen, but beyond the part that was measured.
struct Gap { double over_m = 0.0, tilt_rad = 0.0; bool outside = false; };
// How the sheet lies since the set-up, by a picture taken after `since` (Sheet::lies).
using SheetLies = std::function<Lies(double since)>;

class Skinner {
 public:
  Skinner(Arm& arm, const Moves& moves, const Eyes& eyes, std::shared_ptr<const Rig> rig);
  // No wrist calibration for this tool, no camera, or not the calibrated one. PageFinder asks only for a tool the gauge can measure (Rig::wrist_gauge).
  std::optional<std::string> refuses(const Job& job) const;
  // Several holds, one curve, ending over row 0 of `left_xy`: the points still to draw, the next one first. That one must be
  // held. A skin that moved or did not read: lifts, throws away every hold and throws SetUpAgain. Never a flat page instead.
  // An arm that latched: Latched.
  Page fit(const Page& rough, const Rows& drawing_xy, const Rows& left_xy, const SheetLies& lies, Run& run,
           const Stopping& stopping);
  // One more hold at row 0 of these points and a new fit over all holds, when it lies farther from every hold than the pace
  // allows. Throws as fit does. Flat pages: nothing.
  void cover(Page& page, const Rows& left_of_stroke_xy, const SheetLies& lies, Run& run, const Stopping& stopping);
  // From a frame in hand, so skin and stickers come from the same picture. none: no skin read, which is not "in place".
  // `back`: base, from where the sheet lies now to where the skin was fitted. over_m is over the fit that went along with the
  // sheet, tilt_rad against the fit as it was.
  std::optional<Gap> gap(const Page& page, const Pose& back, const wrist::Frame& frame, const Pose& tip) const;
 private:
  struct Impl; std::shared_ptr<Impl> impl_;
};
}  // namespace tatbot::native
