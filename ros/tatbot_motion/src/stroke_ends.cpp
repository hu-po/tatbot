#include "tatbot_motion/stroke_geometry.hpp"

#include <iomanip>
#include <sstream>

namespace tatbot_motion {
namespace {

// Skip identical vertices, including repeats at the ends of a fade.
bool vertical(const RowMatX2d& xy, const Eigen::VectorXd& lift, bool first) {
  const Eigen::Index start = first ? 0 : xy.rows() - 1;
  for (Eigen::Index i = 1; i < xy.rows(); ++i) {
    const auto j = first ? i : start - i;
    if (xy.row(j) != xy.row(start)) return false;
    if (lift[j] != lift[start]) return true;
  }
  return false;
}

std::string mm(double metres) {
  std::ostringstream value;
  value << std::fixed << std::setprecision(1) << metres * 1e3 << " mm";
  return value.str();
}

}  // namespace

StrokeEnds stroke_ends(const FlyConfig& fly, double length, const RowMatX2d& xy, const Eigen::VectorXd& lift,
                       const std::optional<Eigen::Vector2d>& clear, double cruise, bool start, bool end) {
  if (!xy.rows() || lift.size() != xy.rows())
    throw std::invalid_argument("expected a nonempty print path and one lift per point");
  StrokeEnds ends{start, end, {}};
  if (!start && !end) return ends;
  if (length <= 1e-6 || polyline_length(xy) <= 1e-6)
    return {false, false, {"both ends stop: a dot has no line to fly along"}};
  if (ends.start && vertical(xy, lift, true)) {
    ends.start = false;
    ends.why.emplace_back("the start stops: its first chord changes only the lift");
  }
  if (ends.end && vertical(xy, lift, false)) {
    ends.end = false;
    ends.why.emplace_back("the end stops: its last chord changes only the lift");
  }
  const double inset = fly.inset_m * (ends.start + ends.end);
  if ((ends.start || ends.end) && length < inset)
    return {false, false, {"both ends stop: the stroke is " + mm(length) + ", shorter than the " +
                           mm(inset) + " its flying ends come down and leave over"}};
  if (clear) {
    const double run = fly.run_m(cruise);
    auto outside = [&](bool first) {
      const Eigen::Vector2d point = xy.row(first ? 0 : xy.rows() - 1).transpose();
      const Eigen::Vector2d limit = point + (first ? -run : run) * end_tangent(xy, first);
      return (limit.cwiseAbs().array() > clear->array() / 2.).any();
    };
    if (ends.start && outside(true)) {
      ends.start = false;
      ends.why.push_back("the start stops: its " + mm(run) + " run-in would leave the page's clear area");
    }
    if (ends.end && outside(false)) {
      ends.end = false;
      ends.why.push_back("the end stops: its " + mm(run) + " run-out would leave the page's clear area");
    }
  }
  return ends;
}

}  // namespace tatbot_motion
