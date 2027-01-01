#pragma once
// The stickers on the skin. Learns where they lie on the page once, then says where that page is now. Pure reading: no arm.
#include <atomic>
#include <cmath>
#include "eyes.hpp"
#include "run.hpp"

namespace tatbot::native {
// What each camera says by itself, where the overhead sees two stickers or more. The wrist camera sees them better, but where the tool
// leans it is off by millimetres and a degree (3.9 to 8.4 mm at a drawing, 31 December); the overhead camera stands still.
struct Both {
  std::set<int> stickers;                             // that the overhead sees
  double at = 0.0;                                    // when it saw them
  bool common = false;                                // the wrist camera saw one of these, too: then it is the same skin that they mean
  // How far things went since the set-up, page axes: the middle of those stickers from above, the middle of the drawing by the wrist.
  Eigen::Vector3d above_m{0, 0, 0}, wrist_m{0, 0, 0};
  double strays_m = 0.0, apart_m = 0.0;               // of the stickers, rms: from where they lay, from above; and one camera from the other
  Pose wrist = Pose::Identity();                      // the whole move that the wrist camera sees
  static constexpr double kStill = 0.002;             // m: of 1800 readings of sheets that lay still, two said more
  bool still() const { return strays_m <= kStill; }
  // The two contradict each other. On a sheet that lies still also about the drawing, which may lie beside all that the overhead sees.
  bool apart() const {
    const Eigen::Vector3d off = wrist_m - above_m;
    return still() ? std::max({apart_m, off.head<2>().norm(), std::abs(off.z())}) > kStill : apart_m > 0.003;
  }
  // Closer than that, too, the overhead tells which it is: a movement, or, below 0, the wrist camera's own error: then it has its stickers
  // nearer to where they lay. So it did in all 71 pictures of strokes of two real drawings, on sheets that lay still.
  double for_moving() const { return strays_m * strays_m - apart_m * apart_m; }
  std::string said() const;                           // for a person
};
struct Seen {
  // Sheet never says `moved` because of a distance: how far is too far depends on the pace, and Follower knows it.
  enum class Verdict { still, moved, peeled, too_few };
  Verdict verdict = Verdict::too_few;
  Shift shift;                                        // against the page set up, `moved` or not. rise_m: along the page's normal,
                                                      // signed. Empty only with too_few
  Pose move = Pose::Identity();                       // the whole of it, base frame: what lay at p then lies at move * p now
  double turn_rad = 0.0;                              // the whole turn in space; `shift` has only the part in the page's plane
  // How far the corners of the drawing and the middle of the page's stickers (a column each) went, in the page's axes, m. And, of a
  // reading from above, within what these stickers can say so, in the page's plane and along its normal. Few stickers, or stickers
  // in a row, tell a lean badly: that is nothing under them, and much where the drawing lies beside them.
  Eigen::Matrix<double, 3, 5> went = Eigen::Matrix<double, 3, 5>::Zero();
  Eigen::Matrix<double, 2, 5> within = Eigen::Matrix<double, 2, 5>::Zero();
  double rms_m = 0.0;                                 // what one rigid move leaves over
  std::set<int> ids;                                  // the stickers that say it, seen by any camera
  int stickers = 0;                                   // so many
  int above = 0;                                      // of these held by the overhead: under 2, the wrist alone can be millimetres off
  bool doubted = false;                               // something in it lies elsewhere: the next picture says whether that is so
  std::optional<Both> both;                           // of a wrist picture. none: one of the two sees too few, or saw one come loose
  double taken_at = 0.0;
  std::string why;
};

// Did the sheet move since the set-up? cannot_tell: the stickers in view say nothing against it, but would not show 3 mm of it
// everywhere on the drawing. not_seen: no two of them were read.
enum class Lies { still, moved, cannot_tell, not_seen };

// The same of two readings: did it move between them? `before` null: since the set-up.
Lies between(const Seen* before, const Seen& now);
// Said when a sheet has to be waited for, and every kSays seconds after that.
constexpr double kSays = 30.0;
inline std::string waits_for(const std::string& why) {
  return "waiting for the sheet: " + why + ". Hold it still, with its stickers in the overhead camera's view, and it goes on by itself. "
         "Or land the arm (tatbot ros decide land)";
}

class Sheet {
 public:
  Sheet(const Eyes& eyes, std::shared_ptr<const Rig> rig);
  std::optional<std::string> refuses(const Job* job) const;           // no sticker layout, camera not calibrated
  // From above: page and stickers, once they lie still. `job` null: `tatbot ros setup`, no program. Reads the limb's own record
  // when the program names its site. A stroke over a sticker is Refused, also over one that is no part of the sheet. What came
  // loose since the first set-up is left out of the next.
  // `before`: the page's ledger row, of an earlier set-up or run. Then the design goes where those same stickers put it, or
  // Refused: a fresh fit would lay the second half beside the first.
  Page place(const Job* job, double since, Run& run, const Stopping& stopping, const std::string& before = {});
  // The same page, laid on the stickers as the wrist cameras see them from the poses in `tips`. Strokes against stickers again.
  // Says in the log when the page then stands on something else. SetUpAgain: the pictures do not agree, so the sheet moved.
  Page refine(const Page& rough, const std::vector<wrist::FramePtr>& frames, const std::vector<Pose>& tips, Run& run);
  // The overhead camera's newest, against its own at set-up. `any`: a sticker that only the curved reader reads counts too, with
  // its own uncertainty. That says whether the sheet moved. What came loose and how high the skin stands takes the others.
  Seen above(double since, bool any = false) const;
  // `tip` from Arm::at(frame.joints_at()). `alone`: this picture's word without the overhead's, for when that camera was moved,
  // or the two do not fit together.
  Seen wrist(const wrist::Frame& frame, const Pose& tip, bool alone = false) const;
  // The sheet lies still, so what the wrist camera reads of its stickers is its own error as the tool stands now. It comes off all that
  // it reads of them from here on, until the next set-up, but for this rise.
  void take_off(const Both& both, double rise_m);
  Pose own_error() const;                             // base: from where things are to where the wrist camera has them
  // For who holds the pen off the skin, by the overhead's newest picture after `since`.
  Lies lies(double since) const;
  bool active() const;                                                // a page with stickers is set up
  // The overhead camera is not where it was calibrated, and a person said to go on. It may see the sheet centimetres off, so only
  // the wrist cameras place a page: refine() refuses one that they did not read.
  std::atomic<bool> overhead_off{false};
 private:
  struct Impl; std::shared_ptr<Impl> impl_;
};
}  // namespace tatbot::native
