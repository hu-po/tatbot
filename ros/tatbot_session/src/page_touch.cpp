#include "tatbot_session/page_touch.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace tatbot_session {
namespace {
using Heights = std::vector<double>;

bool contains(const Heights& values, double h) {
  return std::find(values.begin(), values.end(), h) != values.end();
}

Heights near_lowest(const Heights& values, double tolerance) {
  Heights out;
  if (!values.empty()) {
    const double low = *std::min_element(values.begin(), values.end());
    for (double h : values) if (h - low <= tolerance) out.push_back(h);
  }
  return out;
}

double mean(const Heights& values) {
  return std::accumulate(values.begin(), values.end(), 0.) / values.size();
}
}  // namespace

TouchStart TouchPolicy::start(const Heights& trips, int tries, std::optional<double> known,
                              std::optional<double> face) const {
  double above = face.value_or(start_above);
  if (known) above = *known + known_above;
  if (!trips.empty()) above = *std::min_element(trips.begin(), trips.end()) + confirm_back;
  if (!tries || confirm_turn_deg == 0.) return {above, {0.}};
  const double turn = (tries % 2 ? 1. : -1.) * confirm_turn_deg * (std::acos(-1.) / 180.);
  return {above, {turn, -1.5 * turn, -0.5 * turn, 0.5 * turn, -2. * turn, -turn, 0.}};
}

double face_start(std::optional<double> standoff, double first, double next, const Heights& met) {
  if (standoff) return *standoff;
  return met.empty() ? first : std::min(first, *std::max_element(met.begin(), met.end()) + next);
}

double touch_travel(double maximum, double above, double pad, const Heights& met) {
  constexpr double overhead_high = 0.0064;            // the cameras read skin that much too high
  const double top = met.empty() ? -overhead_high : *std::max_element(met.begin(), met.end());
  return pad > 0. ? std::min(maximum, above - top + 0.5 * pad) : maximum;
}

void ContactEvidence::add(double height, std::optional<bool> skin) {
  seen.push_back(height);
  if (skin) (*skin ? coupled : air).push_back(height);
}

bool ContactEvidence::first_contact(double band, const Heights& met) const {
  return seen.size() == 1 && contains(coupled, seen.front()) &&
         std::all_of(met.begin(), met.end(), [&](double h) { return std::abs(seen.front() - h) <= band; });
}

ContactVerdict ContactEvidence::judge(const TouchPolicy& policy, std::optional<double> known,
                                      const std::optional<Heights>& met) const {
  if (seen.empty()) throw std::logic_error("no contact evidence");
  ContactVerdict verdict;
  verdict.trips = trips;
  const double h = seen.back();
  if (met && first_contact(policy.known_band, *met)) {
    verdict.trips.push_back(h);
    verdict.level = h;
    verdict.counted = true;
    return verdict;
  }
  verdict.lost = known && h - *known < -policy.known_band;
  if (verdict.lost) known.reset();
  verdict.in_air = contains(air, h);
  verdict.counted = !verdict.in_air && (!known || h - *known <= policy.known_band);
  if (verdict.counted) verdict.trips.push_back(h);
  const Heights near = near_lowest(verdict.trips, policy.confirm_tol);
  const auto confirmed = std::count_if(near.begin(), near.end(), [&](double v) { return contains(coupled, v); });
  if (near.size() >= (known || confirmed >= 2 ? 2u : 3u)) {
    verdict.level = mean(near);
    return verdict;
  }
  // Four trips within 1 mm without a coupled line can be solid contact of
  // the housing on a slope. Scattered trips without coupling never count.
  const Heights unseen = near_lowest(air, 0.001);
  if (verdict.in_air && unseen.size() >= 4) {
    verdict.trips = unseen;
    verdict.level = mean(unseen);
    verdict.repeated = true;
  } else {
    verdict.refused = static_cast<int>(seen.size()) >= policy.confirm_trips;
  }
  return verdict;
}

}  // namespace tatbot_session
