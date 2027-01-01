#include "tatbot_motion/trim_native.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tatbot_motion {

TrimRamp trim_ramp(double at, double target, double start, const TrimValues& ramps, double speed,
                   double minimum, double peak, std::optional<double> by) {
  const double height = trim_value_impl(Eigen::VectorXd::Constant(1, at), start, ramps)[0];
  if (speed <= 0.) throw std::invalid_argument("trim speed must be positive");
  double span = peak * std::abs(target - height) / speed;
  if (by) span = std::min(span, *by - at);
  return {at, std::max(minimum, span), height, target};
}

std::optional<double> slow_from(const Eigen::VectorXd& times, const RowMatX3d& tips,
                                const RowMatX3d& axes, const Eigen::VectorXi& down, double final) {
  if (down.size() == 0) return {};
  if (times.size() != tips.rows() || times.size() != axes.rows()
      || down.minCoeff() < 0 || down.maxCoeff() >= times.size())
    throw std::invalid_argument("invalid descent knots");
  const auto end = down[down.size() - 1];
  for (const auto index : down)
    if ((tips.row(index) - tips.row(end)).dot(axes.row(end)) <= final) return times[index];
  return times[down[0]];
}

namespace {
// Match the one-sided endpoints and nonuniform central difference used
// by numpy.gradient. The last row is at rest after applying the trim.
RowMatXd slope_rate(const Eigen::VectorXd& t, const RowMatXd& slope) {
  const auto n = t.size();
  RowMatXd rate(n, slope.cols());
  const Eigen::VectorXd dt = t.tail(n - 1) - t.head(n - 1);
  if ((dt.array() <= 0.).any()) throw std::invalid_argument("trim times must increase");
  rate.row(0) = (slope.row(1) - slope.row(0)) / dt[0];
  const bool uniform = (dt.array() == dt[0]).all();
  for (Eigen::Index i = 1; i + 1 < n; ++i) {
    if (uniform) {
      rate.row(i) = (slope.row(i + 1) - slope.row(i - 1)) / (2. * dt[0]);
    } else {
      const double x = dt[i - 1], y = dt[i];
      const double a = -y / (x * (x + y));
      const double b = (y - x) / (x * y);
      const double c = x / (y * (x + y));
      rate.row(i) = a * slope.row(i - 1) + b * slope.row(i) + c * slope.row(i + 1);
    }
  }
  rate.row(n - 1).setZero();
  return rate;
}
}  // namespace

Trimmed compose_trim(const Eigen::VectorXd& times, const RowMatXd& q, const RowMatXd& qd,
                     const RowMatXd& slope, const RowMatX3d& tips, const RowMatX3d& axes,
                     double start, const TrimValues& ramps) {
  const auto n = times.size();
  if (n < 2 || q.rows() != n || qd.rows() != n || slope.rows() != n || tips.rows() != n ||
      axes.rows() != n || q.cols() != qd.cols() || q.cols() != slope.cols())
    throw std::invalid_argument("trim requires matching knots and depth axes");
  const auto h = trim_value_impl(times, start, ramps);
  const auto hd = trim_rate_impl(times, ramps);
  RowMatXd velocity = qd + hd.asDiagonal() * slope + h.asDiagonal() * slope_rate(times, slope);
  velocity.row(n - 1).setZero();
  return {q + h.asDiagonal() * slope, std::move(velocity), tips + h.asDiagonal() * axes};
}

bool DispatchTrim::changes() const {
  return !(std::abs(target_m - start_m) < 1e-9);
}

std::pair<Trimmed, TrimValues> DispatchTrim::compose(
    const Eigen::VectorXd& times, const LegIds& phase, const RowMatXd& q, const RowMatXd& qd,
    const RowMatXd& slope, const RowMatX3d& tips, const RowMatX3d& axes,
    Eigen::Index descend, double final_m, double speed_m_s, double min_s) const {
  TrimValues ramps;
  if (changes()) {
    Eigen::VectorXi down((phase.array() == descend).count());
    Eigen::Index next = 0;
    for (Eigen::Index i = 0; i < phase.size(); ++i) {
      if (phase[i] != descend) continue;
      if (i >= times.size() || i > std::numeric_limits<int>::max())
        throw std::invalid_argument("invalid descent knots");
      down[next++] = static_cast<int>(i);
    }
    const auto by = slow_from(times, tips, axes, down, final_m);
    ramps.push_back(trim_ramp(0., target_m, start_m, ramps, speed_m_s, min_s, kQuinticPeak, by));
  }
  auto channels = compose_trim(times, q, qd, slope, tips, axes, start_m, ramps);
  return {std::move(channels), std::move(ramps)};
}

Dwell hold_knots(const Eigen::VectorXd& times, const RowMatXd& qd, int first, int stop, double span, double dt) {
  const double count = std::nearbyint(span / dt);
  if (!(dt > 0.) || first < 0 || stop < first || stop >= times.size() || qd.rows() != times.size()
      || !std::isfinite(count) || count >= std::numeric_limits<int>::max() - stop)
    throw std::invalid_argument("invalid dwell window");
  const int held = static_cast<int>(std::max(1., count));
  const int moved = stop - first, n = moved + 1 + held;
  Eigen::VectorXi rows(n);
  Eigen::VectorXd t(n);
  RowMatXd velocity = RowMatXd::Zero(n, qd.cols());
  velocity.topRows(moved) = qd.middleRows(first, moved);
  for (int i = 0; i < n; ++i) {
    rows[i] = first + std::min(moved, i);
    t[i] = times[rows[i]] - times[first] + dt * std::max(0, i - moved);
  }
  return {std::move(rows), std::move(t), std::move(velocity)};
}

}  // namespace tatbot_motion
