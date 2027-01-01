#pragma once
// The skin's height over its page from measured points: one cubic B-spline height field, as stiff as the points allow.

#include "tatbot_motion/surface_native.hpp"

#include <vector>

namespace tatbot_motion {

struct HeightPoints {
  RowMatX3d at;             // page frame: x, y, and the height that is fitted
  Eigen::VectorXd weight;
  std::vector<int> hold;    // which hold each point was read in: 0, 1, ...
};

struct HeightFit {
  MeasuredField field;
  // By hold: the same field without it, which is what the others say of its place. Empty when there is only one.
  std::vector<MeasuredField> without;
};

// `softest`: the least stiffness allowed. Throws std::invalid_argument when the points carry no field.
HeightFit fit_height(const HeightPoints& points, double softest);

}  // namespace tatbot_motion
