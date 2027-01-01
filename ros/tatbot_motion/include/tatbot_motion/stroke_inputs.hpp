#pragma once

#include "tatbot_motion/motion_config.hpp"
#include "tatbot_motion/stroke_planner.hpp"

namespace tatbot_motion {

// A tool can be referenced to the end of the tube or to the protruding tip.
struct PenTool {
  std::string name = "the fitted tool";
  std::optional<double> stroke_m, tip_out_at_top_m;
  bool tube_end = false;
  std::optional<double> needle_reach_mm;
  bool measured_reach = false;
  std::optional<double> fade_lift_mm;
};

struct StrokePen {
  std::string mode;
  double height_m = 0., settle_s = 0.;
  std::optional<double> stroke_m, reach_m, fade_m;
  std::optional<bool> run_machine;
  bool machine() const { return run_machine.value_or(mode == "ride"); }
};

StrokePen pen_down(const MotionConfig& motion, const PenTool& tool = {}, std::optional<bool> run_machine = {});
double corner_blend_m(double radius, std::optional<double> width);
bool flying_enabled(const std::string& ends);
std::optional<Eigen::Vector2d> clear_size(const std::optional<Eigen::VectorXd>& clear);

SolveConfig solve_settings(const MotionConfig& motion);
TravelConfig travel_settings(const MotionConfig& motion, double dt);

struct StrokeOperation {
  RowMatX2d points_m;  // corrected print coordinates
  std::string id = "?";
  std::optional<Eigen::VectorXd> deposition;
  std::optional<double> generation_width_m;
  bool closed = false;
};

struct StrokeOptions {
  Eigen::Matrix4d base_from_page = Eigen::Matrix4d::Identity();
  std::optional<StrokeRequest::Surface> surface;
  std::optional<RowMatX2d> design_points_m;  // original vertices for progress and resume
  StrokePen pen;
  double speed_m_s = 0., from_arc_m = 0., lean_deg = 0., smooth_m = 0.;
  std::optional<double> heading_rad, max_depth_m;
  std::optional<Eigen::VectorXd> clear_m;
  bool hop_from_fly = false, free_yaw_fallback = false;
};

struct StrokePlanInputs {
  SolveConfig config;
  StrokePolicy policy;
  StrokeRequest request;
};

// plan_stroke takes all three fields. plan_hover takes config, policy.travel and request.
StrokePlanInputs build_stroke_inputs(const MotionConfig& motion, StrokeOperation op, StrokeOptions options);

}  // namespace tatbot_motion
