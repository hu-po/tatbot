#include "tatbot_motion/dip_native.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace tatbot_motion {
namespace {
std::string mm(double value, int precision) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(precision) << value * 1000.;
  return out.str();
}
}  // namespace

void DipEnvelope::check(const std::string& stage, const Eigen::Matrix4d& pose, double station_top) const {
  const auto prefix = "dip " + stage + ": the tool";
  if (stage == "align" || stage == "transit" || stage == "over_page") {
    if (heights.size() == 0 || heights.size() != radii.size())
      throw std::invalid_argument("invalid dip tool profile");
    const double z = pose(2, 2), across = std::sqrt(std::max(0., 1. - z * z));
    const double low = (pose(2, 3) - heights.array() * z - radii.array() * across).minCoeff();
    if (low < station_top + station_clear - 1e-6)
      throw std::invalid_argument(prefix + " comes within " + mm(station_clear, 0) + " mm of the station's top");
    return;
  }
  const bool entering = stage == "hover" || stage == "descend" || stage == "dwell";
  if (!entering && stage != "drain_rise" && stage != "drain" && stage != "retract" && stage != "cap_exit") return;
  const Eigen::Vector3d local = cap_from_base.topLeftCorner<3, 3>() * pose.topRightCorner<3, 1>()
                              + cap_from_base.topRightCorner<3, 1>();
  const double off = std::hypot(local.x(), local.y());
  if (entering && local.z() < hover && off > slack)
    throw std::invalid_argument(prefix + "'s end is " + mm(off, 2) + " mm off the cap's axis inside it, over the "
                                + mm(slack, 2) + " mm the bore leaves it");
  if (local.z() < floor + floor_clear)
    throw std::invalid_argument(prefix + "'s end comes within " + mm(floor_clear, 1) + " mm of the cap's floor");
  if (entering && local.z() < dwell - overshoot)
    throw std::invalid_argument(prefix + "'s end goes " + mm(dwell - local.z(), 2) + " mm under its dwell height");
}

std::string DipWatch::stage(double t) const {
  for (const auto& [name, end] : stages) if (t <= end) return name;
  return stages.empty() ? phase : stages.back().first;
}

void DipWatch::fail(const std::string& text) {
  if (!fault) fault = text;
}

}  // namespace tatbot_motion
