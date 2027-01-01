#include "tatbot_session/page.hpp"
#include "tatbot_session/geometry.hpp"
#include "tatbot_motion/median.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tatbot_session {
namespace {

constexpr double kCollar = 0.005;   // m: the pen's own collar reads this close under the tip, or closer

// A single low return may be a collar reflection. Keep it unless at least
// two other frames agree and all of those clear the requested stand.
std::vector<double> approach_heights(const GaugeReading& obs, double above) {
  auto h = obs.heights;
  if (h.empty()) h.push_back(obs.height);
  std::sort(h.begin(), h.end());
  if (h.size() >= 3) {
    const double median = tatbot_motion::median_or_zero({h.begin() + 1, h.end()});
    if ((h[0] < 0 && h[1] >= 0 && h[1] >= above + 0.010 && h.back() - h[1] <= 0.002 &&
         median - h[0] > 0.020) ||
        (h[1] >= above + 0.004 && h.back() - h[1] <= 0.003 && h[1] - h[0] >= 0.010)) {
      h.erase(h.begin());
    }
  }
  return h;
}

bool high_enough(const GaugePolicy& policy, const std::vector<double>& h) {
  return policy.curved && policy.allow_high_noise && h.size() >= 2 &&
         h.front() > policy.above + 0.006 && h.back() - h.front() <= 0.006;
}

}  // namespace

double GaugeReading::disagreement() const { return disagree_heights(heights, spread); }

bool GaugePolicy::high_noisy(const GaugeReading& obs) const {
  return high_enough(*this, approach_heights(obs, above));
}

bool GaugePolicy::skip_watch(const GaugeReading& obs, int height_step) const {
  if (!curved || height_step != 0) return false;
  const auto near = obs.heights.empty() ? obs.height : *std::min_element(obs.heights.begin(), obs.heights.end());
  return near < above - height_tolerance || high_noisy(obs);
}

bool collar_reflection(const GaugeReading& previous, const GaugeReading& current,
                       const Eigen::Vector3d& normal, double lift) {
  return lift >= 0.004 && previous.height <= kCollar && current.height <= kCollar &&
         previous.point && current.point && (*current.point - *previous.point).dot(normal) > 0.4 * lift;
}

GaugeStep gauge_step(const GaugePolicy& policy, const GaugeReading& obs,
                     std::optional<double> aim, double down_cap) {
  const auto h = approach_heights(obs, policy.above);
  const double nearest = h.front();
  const bool firm = h.size() >= 3 && h.back() - nearest <= policy.spread_limit;
  const double delta = nearest - policy.above;
  if (nearest < policy.above - policy.height_tolerance) {
    return {h.size() == 1 && nearest < 0.0 ? std::max(delta, -0.006) : delta, nearest};
  }
  if (firm && policy.high_accept > 0.0 && obs.height <= policy.high_accept) return {0.0, nearest};
  if (down_cap > 0 && delta > 0 && obs.height - policy.above > policy.height_tolerance &&
      (firm || high_enough(policy, h)) && (!aim || std::abs(obs.height - *aim) <= policy.aim_tolerance)) {
    return {std::min(delta, down_cap), nearest};
  }
  return {0.0, nearest};
}

GaugeApproach::GaugeApproach(GaugePolicy policy, double hover, double margin, double max_step, int down_steps, double blind_room)
    : stand(hover), policy_(policy), hover_(hover), max_step_(max_step), margin_(margin), blind_room_(blind_room), down_steps_(down_steps) {
  if (!std::isfinite(max_step) || max_step <= 0.0 || !std::isfinite(margin) || down_steps < 0 || !(blind_room >= 0.0))
    throw std::invalid_argument("invalid gauge approach budget");
  // The last slot permits one more retreat after all downward travel is used.
  const double extra = std::ceil(std::max(0.0, margin - 1e-9) / max_step);
  if (extra >= std::numeric_limits<int>::max() - down_steps)
    throw std::invalid_argument("gauge approach budget too large");
  remaining_ = down_steps + static_cast<int>(extra) + 1;
}

bool GaugeApproach::observe(const std::optional<GaugeReading>& obs, Blind blind) {
  if (done_) throw std::logic_error("gauge approach already complete");
  step = {};
  if (!obs && lift > 0.0) {
    if (blind_room_ > 0.0 && (blind == Blind::collar || (blind == Blind::still && doubtful_))) {
      stand = hover_ - blind_room_;
    } else if (blind == Blind::collar) {
      done_ = true;
      return false;
    } else {
      stand -= 0.5 * lift;
    }
    lift = 0.0;
    return true;
  }
  done_ = true;
  if (!obs || remaining_ == 0) return false;
  const auto cap = down_steps_ > 0 ? max_step_ : (margin_ > 1e-9 ? std::min(margin_, max_step_) : 0.0);
  if (policy_.curved) step = gauge_step(policy_, *obs, aim, cap);
  if (step.distance == 0.0) return false;
  doubtful_ = obs->height <= kCollar && (obs->heights.size() < 2 || obs->disagreement() > policy_.spread_limit);
  stand -= step.distance;
  aim.reset();
  lift = std::max(0.0, -step.distance);
  if (step.distance > 0) {
    aim = obs->height - step.distance;
    if (down_steps_ > 0) --down_steps_;
    else margin_ -= cap;
  }
  ++attempt;
  --remaining_;
  done_ = false;
  return true;
}

std::pair<double, double> height_record(const std::vector<double>& heights) {
  if (heights.empty()) throw std::invalid_argument("no heights to measure");
  const auto [low, high] = std::minmax_element(heights.begin(), heights.end());
  return {tatbot_motion::median_or_zero(heights), *high - *low};
}

}  // namespace tatbot_session
