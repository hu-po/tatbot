#pragma once

#include "tatbot_motion/plan_native.hpp"

namespace tatbot_motion {

struct StrokeEnds {
  bool start, end;
  std::vector<std::string> why;
};

// `start` and `end`: whether that end may fly at all.
StrokeEnds stroke_ends(const FlyConfig& fly, double length, const RowMatX2d& xy, const Eigen::VectorXd& lift,
                       const std::optional<Eigen::Vector2d>& clear, double cruise, bool start, bool end);

// Original UV addresses survive tracking corrections, corner cuts and the resume cut.
struct StrokeDesign {
  RowMatX2d uv;
  std::optional<RowMatX2d> original;
  std::optional<Eigen::VectorXd> deposition;
  bool closed = false;
  double fade_m = 0., blend_m = 0., height_m = 0.;
  double lean_deg = 0., smooth_m = 0., from_arc_m = 0., step_m = .0005;
};

struct StrokeSurface {
  double x0, y0, step;
  RowMatXd u, v;
  std::array<double, 4> extent;
  RowMatXd coeffs;
};

struct PlacedSurface {
  Eigen::Matrix4d base;
  StrokeSurface field;
};

struct StrokeGeometry {
  RowMatX3d poly, normals;
  std::optional<RowMatX3d> axes;
  Eigen::Matrix3d rotation;
  RowMatX2d xy;  // blended print path before subdivision, for flying-end checks
  Eigen::VectorXd lift, point_arc, page;
  std::optional<Eigen::VectorXd> lifted;  // absent for an isometry of the design
  double start_arc;
};

StrokeGeometry prepare_stroke(const StrokeDesign& design, const Eigen::Matrix4d& base,
                              const Eigen::Matrix3d& reference, const StrokeSurface* surface = nullptr);

// Locate the completion tolerance on the physical stroke before mapping to the design.
// Travel and lift knots have no design address and stay missing.
std::pair<Eigen::Index, Eigen::VectorXd> stroke_progress(Eigen::VectorXd arc, const Eigen::VectorXd& lifted,
                                                        const Eigen::VectorXd& page, double reapproach_m);

}  // namespace tatbot_motion
