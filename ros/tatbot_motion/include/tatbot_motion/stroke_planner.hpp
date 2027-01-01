#pragma once

#include "tatbot_motion/solver.hpp"
#include "tatbot_motion/stroke_geometry.hpp"

namespace tatbot_motion {

struct StrokePolicy {
  TravelConfig travel;
  double min_ease, ease, short_fraction;
  double max_speed, resume_reapproach;
  std::optional<FlyConfig> fly;
};

struct StrokeRequest {
  StrokeDesign design;
  Eigen::Matrix4d base_from_page;
  using Surface = PlacedSurface;
  std::optional<Surface> surface;   // it can have moved independently of the page used for heading and the depth check
  double speed, settle;
  std::optional<double> heading, max_depth;
  std::optional<Eigen::Vector2d> clear;
  bool hop_from_fly, free_yaw_fallback;
};

// Reuse the drawing request's surface, resume arc, heading, lean and yaw policy.
// A look stops above the first stroke vertex, without descending or drawing.
SolveResult plan_hover(const NativeKinematics& kin, const Eigen::VectorXd& q, const SolveConfig& config,
                       const TravelConfig& travel, const StrokeRequest& request);

struct PlannedStroke {
  StrokeResult solved;
  std::optional<StrokeEnds> ends;
  double length;
  std::optional<double> min_height;
  // First knot inside the physical resume tolerance before conversion to design arc.
  // Absent on isometries, times.size() if no drawing knot reaches the tolerance.
  std::optional<Eigen::Index> finish_knot;
  bool ok() const noexcept { return solved.plan.ok(); }
};

// Control checks run on a successful flying solve before resampling. The depth bound applies
// to the selected trajectory, outside flight and yaw retries, before publishing design progress.
PlannedStroke plan_stroke(const NativeKinematics& kin, const Eigen::VectorXd& q, const SolveConfig& cfg,
                          const StrokePolicy& policy, const StrokeRequest& request, const ControlCheck& check = {});

// Shading by dots: the needle goes in at each point, stays, comes out and hops to the next one `hop_m` over the page.
// Everything else (surface, height, lean, heading, depth bound) is the request's. arc: the dot's number in `dots_m`.
struct PlannedDots {
  SolveResult plan;
  std::optional<double> min_height;
};
PlannedDots plan_dots(const NativeKinematics& kin, const Eigen::VectorXd& q, const SolveConfig& cfg, const TravelConfig& travel,
                      const StrokeRequest& request, const RowMatX2d& dots_m, double dwell_s, double hop_m);

}  // namespace tatbot_motion
