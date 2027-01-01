#pragma once

#include "tatbot_motion/surface_native.hpp"

namespace tatbot_motion {

struct SurfaceChart {
  double x0, y0, step;
  RowMatXd u, v;
};

// Sample the spline through the origin, unfold it from the nearest grid
// vertex and anchor the interpolated chart at print coordinate (0, 0).
SurfaceChart unfold_chart(const std::array<double, 4>& extent, const RowMatXd& coeffs,
                          double step = kChartStepM, double margin = kChartMarginM);

}  // namespace tatbot_motion
