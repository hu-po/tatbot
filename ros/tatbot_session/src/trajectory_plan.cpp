#include "tatbot_session/trajectory_plan.hpp"

#include <cmath>

#include <algorithm>
#include <stdexcept>

namespace tatbot_session {

Eigen::VectorXi goal_indices(Times times, Eigen::Index first, double bridge) {
  if (first < 0 || first > times.size()) throw std::invalid_argument("invalid first trajectory knot");
  Eigen::VectorXi keep(times.size() - first);
  Eigen::Index count = 0;
  for (Eigen::Index i = first; i < times.size(); ++i) {
    const double threshold = first == 0 && i + 1 < times.size() ? bridge : 0.;
    if (times[i] > threshold) keep[count++] = static_cast<int>(i);
  }
  return keep.head(count);
}

Eigen::Index replacement_index(Times times, double elapsed, double back) {
  const auto first = std::lower_bound(times.begin(), times.end(), elapsed - back) - times.begin();
  return std::max<Eigen::Index>(0, first - 1);
}

std::optional<Eigen::Index> fly_splice(Times times, double end) {
  const auto index = std::lower_bound(times.begin(), times.end(), end) - times.begin();
  if (index <= 0 || index + 1 >= times.size()) return std::nullopt;
  return index;
}

std::optional<std::pair<Eigen::Index, double>> start_offset(Times seed, Times measured, double limit) {
  if (seed.size() == 0 || seed.size() != measured.size())
    throw std::invalid_argument("the measured pose must match the planned arm joints");
  std::pair<Eigen::Index, double> largest{0, 0.};
  for (Eigen::Index i = 0; i < seed.size(); ++i) {
    const double difference = std::abs(seed[i] - measured[i]);
    if (std::isnan(difference)) return std::make_pair(i, difference);
    if (difference > largest.second) largest = {i, difference};
  }
  if (largest.second <= limit) return std::nullopt;
  return largest;
}

}  // namespace tatbot_session
