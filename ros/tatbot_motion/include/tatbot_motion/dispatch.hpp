#pragma once

#include "tatbot_motion/stroke_planner.hpp"

namespace tatbot_motion {

// Adapt an owned, fully checked plan to the controller clock. Refusals and
// matching clocks keep their storage. Use the stroke overload to remap its
// physical finish index. Compute any fly splice on the resulting times using
// the original fly_end time; control sample indices in diagnostics stay fixed.
void to_controller_knots(PlannedStroke& stroke, double rate_hz);
void to_controller_knots(SolveResult& plan, double rate_hz);

// The arm's joints that turn, and where its tip is with them.
struct DispatchModel {
  using Tip = std::function<Eigen::Vector3d(const Eigen::VectorXd&)>;
  std::vector<int> revolute;
  Tip tip;

  DispatchModel(std::vector<int> indices, Tip fk) : revolute(std::move(indices)), tip(std::move(fk)) {}
};

}  // namespace tatbot_motion
