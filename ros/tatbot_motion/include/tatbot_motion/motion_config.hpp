#pragma once

#include <optional>
#include <string>

namespace tatbot_motion {

struct PlannerLimits {
  double damping, position_gain, orientation_gain, joint_margin;
  double max_model_error, max_orientation_error, down_rad_s, up_rad_s;
  int slowdown_tries;
  double pen_up_m_s, pen_down_m_s, resume_reapproach_m;
};

struct MotionConfig {
  double control_rate_hz = 400.0;
  double knot_rate_hz = 100.0;

  // pen
  std::string pen_mode = "ride";
  double press_lift_m = -0.0005;
  double press_settle_s = 1.0;
  double ride_fraction = 0.425;
  double ride_settle_s = 0.0;
  double hover_height_m = 0.006;
  double hover_settle_s = 0.0;

  // pen.trim
  double trim_step_m = 0.00025;
  double trim_limit_m = 0.004;
  double trim_speed_m_s = 0.002;
  double trim_min_s = 0.2;
  double trim_lead_s = 0.1;

  // approach
  double approach_standoff_m = 0.010;
  double approach_final_m = 0.0075;
  double approach_lift_first_m = 0.003;
  double approach_descend_m_s = 0.060;
  double approach_final_m_s = 0.003;
  double approach_lift_m_s = 0.060;
  double approach_omega_max_rad_s = 0.8;
  double approach_angular_accel_rad_s2 = 0.8;

  // draw & corners
  std::string draw_ends = "fly";
  double draw_ease_s = 0.5;
  double draw_min_ease_s = 0.05;
  double draw_short_ease_fraction = 0.45;
  double fly_band_m = 0.0015;
  double fly_clear_m = 0.0015;
  double fly_glide_m = 0.003;
  double fly_inset_m = 0.0015;
  double fly_ease_s = 1.0;
  double corners_velocity_change_m_s2 = 0.050;
  double corners_pen_up_m_s2 = 0.250;
  double corners_s_curve_s = 0.12;
  double corners_touchdown_m_s2 = 0.003;
  double corners_blend_radius_m = 0.0;

  // machine & safety
  double max_depth_below_surface_m = 0.005;
  double collision_step_rad = 0.05;
  double collision_self_m = 0.010;

  // Configuration validation and non-planning consumers also accept partial profiles.
  std::optional<PlannerLimits> planner;
  bool depth_configured = true;

  static MotionConfig load_file(const std::string& path);
  static MotionConfig parse_yaml(const std::string& yaml_text, const std::string& source_label = "<yaml>",
                                 bool read_planner = true);
};

}  // namespace tatbot_motion
