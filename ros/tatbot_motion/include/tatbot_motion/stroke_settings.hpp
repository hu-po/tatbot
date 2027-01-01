#pragma once

#include "tatbot_motion/stroke_program.hpp"

namespace tatbot_motion {

// Per-attempt changes. Explicit zero is distinct from inheriting a page value.
struct StrokeOverrides {
  std::optional<std::string> draw_ends;
  std::optional<double> lean_deg;
};

struct StrokeSettings {
  std::optional<std::string> draw_ends;
  bool heading_requested = false;
  std::optional<Eigen::VectorXd> clear_m;
  double lean_deg = 90., smooth_m = 0.;
  std::optional<double> ready_yaw_rad;
  void read_stack(std::string_view stack_yaml);
  void read_ready(std::string_view page_json);

  // The profile is already paced, with the active resource's pen_mode. The
  // supplied pen can be trimmed. A heading override wins even at zero yaw.
  // Pass the flight check to plan_stroke and validate the final controller
  // knots just as for StrokeProgram::inputs.
  StrokePlanInputs inputs(const StrokeProgram& program, const MotionConfig& motion, const std::string& id,
                          StrokeOptions options, std::optional<RowMatX2d> corrected_points_m = {},
                          const StrokeOverrides& retry = {}) const;
};

// Also snapshot program end policy and whether setup selected a prescribed
// heading. The angle actually reached is ready.yaw_rad, not page.heading_deg.
StrokeProgram parse_stroke_program(std::string_view program_json, const MotionConfig& motion,
                                   StrokeSettings& settings);

}  // namespace tatbot_motion
