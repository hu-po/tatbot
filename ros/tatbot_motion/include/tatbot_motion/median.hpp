#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace tatbot_motion {

// Scratch buffers may be reordered. Keep NaNs out of the ordering predicate
// and propagate a missing measurement, as NumPy's median does.
inline double median_inplace(std::vector<double>& samples) {
  if (samples.empty() || std::any_of(samples.begin(), samples.end(), [](double v) { return std::isnan(v); })) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const auto mid = samples.begin() + static_cast<std::ptrdiff_t>(samples.size() / 2);
  std::nth_element(samples.begin(), mid, samples.end());
  if (samples.size() % 2) return *mid;
  return 0.5 * (*std::max_element(samples.begin(), mid) + *mid);
}

// Ride and gauge estimates use zero for an empty sample and may still need
// the original ordering to index a mask. Move disposable buffers in.
inline double median_or_zero(std::vector<double> samples) {
  return samples.empty() ? 0.0 : median_inplace(samples);
}

// Reuse the scratch buffer for the unscaled median absolute deviation.
inline std::pair<double, double> median_and_mad_inplace(std::vector<double>& samples) {
  const double center = median_inplace(samples);
  for (double& v : samples) v = std::abs(v - center);
  return {center, median_inplace(samples)};
}

}  // namespace tatbot_motion
