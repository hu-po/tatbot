#pragma once
// What may still change while one motion runs. The tracker, the keys and the probe write here; the arm reads it
// between two polls. A mailbox, so nobody calls back into anybody.
#include <mutex>
#include "types.hpp"

namespace tatbot::native {
class Live {
 public:
  void stop(Stop why);                                // the first one counts
  std::optional<Stop> stopped() const;
  enum class By { keys, skin };
  void raise(By who, double metres);                  // ride this much over the plan. The two add up, and Arm bounds the sum
  double raised() const;
  void stands(double over_fit_m);                     // the tracker's: so high stands the skin under the pen now. The depth
  double stands() const;                              // bound counts from there, and the plan knew only the fit
  void until(double arc_m, Stop then);                // stop with this once so far along: the needle's ink ends there
  void next(std::optional<Motion> following);         // go on into this at its joins_at, if it comes in time. none: taken back
  std::optional<Motion> take_next();                  // the arm's
  void reached(double arc_m, double at);              // the arm's: the tracker and the feedback read it
  std::pair<double, double> reached() const;
 private:
  mutable std::mutex mutex_;
  std::optional<Stop> stop_;
  std::optional<Motion> next_;
  std::optional<std::pair<double, Stop>> until_;
  double keys_ = 0.0, skin_ = 0.0, stands_ = 0.0, arc_ = 0.0, at_ = 0.0;
};
}  // namespace tatbot::native
