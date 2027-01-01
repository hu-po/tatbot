#pragma once
// Finds the page and its skin for a draw: the only place that chooses how. Moves the arm through Toucher and Skinner.
#include "sheet.hpp"
#include "skin.hpp"
#include "touch.hpp"

namespace tatbot::native {
// How thick the gel pad is that the program says lies on the skin. 0: none. The page a pad lies on is the pad's top: every height,
// every touch and the depth bound count from there. The stickers and the cameras stay on the skin.
double pad_m(const Job& job);

class PageFinder {
 public:
  PageFinder(Arm& arm, const Moves& moves, Toucher& toucher, Skinner& skinner, Sheet& sheet, const Eyes& eyes,
             std::shared_ptr<const Rig> rig);
  // Asks Sheet too, and Skinner when the fitted tool can be gauged. A wide face is no reason to refuse: its page is touched.
  std::optional<std::string> refuses(const Job& job) const;
  // Both go up first: after a latch or a crash the tip may stand on the skin. Both leave the arm ready over the page they
  // return, or lift it off before they throw: SetUpAgain when another try can help, else Refused.
  // `drawing_xy`: all of the drawing. `left_xy`: what is still to draw, the next point first.
  // `job` null: the touch action's page mode, no program, both empty; it refuses what it cannot do before any motion. A second
  // set-up of the same drawing puts it on the same stickers as the first one did. A scan's page is found by the stickers
  // only: Prober touches the skin itself.
  Page find(const Job* job, const Rows& drawing_xy, const Rows& left_xy, Run& run, const Stopping& stopping);
  // The page of an interrupted run, from its ledger's last page row. On skin: the same stickers, and the height read afresh.
  // Refused when those stickers cannot be matched. none: a page without stickers and another tool, or no page row: find it.
  std::optional<Page> kept(const Job& job, const Rows& drawing_xy, const Rows& left_xy, const std::string& ledger, Run& run,
                           const Stopping& stopping);
  void rise(Run& run, const Stopping& stopping);      // off whatever the tip may stand on, with no page known yet
 private:
  // `before`: an earlier page row of this drawing, or "". Then the drawing goes on those same stickers, or Refused.
  Page by_stickers(const Job* job, const Rows& drawing_xy, const Rows& left_xy, const std::string& before, Run& run,
                   const Stopping& stopping);
  Page by_touch(const Job* job, const Rows& drawing_xy, Run& run, const Stopping& stopping);
  Page look(const Page& rough, const Stance& stance, double height_m, Run& run, const Stopping& stopping);   // the stickers from close by
  // Three contacts put the page at their height. Fills in the page's `plane` and `touches`.
  void touch(Page& page, const Rows& drawing_xy, const Stance& stance, Run& run, const Stopping& stopping);
  void write(Page& page, const Pose& seen, const Stance& stance, Run& run) const;   // record_json and page.json
  std::optional<Pose> risen_;                         // where rise() left the arm
  Arm& arm_; const Moves& moves_; Toucher& toucher_; Skinner& skinner_; Sheet& sheet_; const Eyes& eyes_; std::shared_ptr<const Rig> rig_;
};
}  // namespace tatbot::native
