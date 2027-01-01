#include "live.hpp"

namespace tatbot::native {
void Live::stop(Stop why) {
  std::lock_guard lock(mutex_);
  if (!stop_) stop_ = std::move(why);
}
std::optional<Stop> Live::stopped() const {
  std::lock_guard lock(mutex_);
  return stop_;
}
void Live::raise(By who, double metres) {
  std::lock_guard lock(mutex_);
  (who == By::keys ? keys_ : skin_) = metres;
}
double Live::raised() const {
  std::lock_guard lock(mutex_);
  return keys_ + skin_;
}
void Live::stands(double over_fit_m) {
  std::lock_guard lock(mutex_);
  stands_ = over_fit_m;
}
double Live::stands() const {
  std::lock_guard lock(mutex_);
  return stands_;
}
void Live::until(double arc_m, Stop then) {
  std::lock_guard lock(mutex_);
  until_.emplace(arc_m, std::move(then));
}
void Live::next(std::optional<Motion> following) {
  std::lock_guard lock(mutex_);
  next_ = std::move(following);
}
std::optional<Motion> Live::take_next() {
  std::lock_guard lock(mutex_);
  return std::exchange(next_, std::nullopt);
}
void Live::reached(double arc_m, double at) {
  std::lock_guard lock(mutex_);
  arc_ = arc_m, at_ = at;
  if (until_ && arc_m >= until_->first && !stop_) stop_ = until_->second;
}
std::pair<double, double> Live::reached() const {
  std::lock_guard lock(mutex_);
  return {arc_, at_};
}
}  // namespace tatbot::native
