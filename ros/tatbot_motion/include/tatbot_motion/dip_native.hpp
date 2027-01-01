#pragma once

#include <Eigen/Core>
#include <optional>
#include <string>
#include <vector>
#include <utility>

namespace tatbot_motion {

// One cap, tool profile and station. Planned and measured ticks are checked
// against the same dimensions. Withdrawal remains possible off the cap axis.
struct DipEnvelope {
  Eigen::Matrix4d cap_from_base;
  Eigen::VectorXd heights, radii;
  double hover, slack, floor, dwell, station_clear, floor_clear, overshoot;
  void check(const std::string& stage, const Eigen::Matrix4d& pose, double station_top) const;
};

struct DipWatch {
  using Stages = std::vector<std::pair<std::string, double>>;
  std::string phase;
  Stages stages;
  std::optional<std::string> fault;
  std::string stage(double t) const;
  void fail(const std::string& text);
};

}  // namespace tatbot_motion
