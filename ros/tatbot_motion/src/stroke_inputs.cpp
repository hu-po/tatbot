#include "tatbot_motion/stroke_inputs.hpp"

#include <algorithm>
#include <stdexcept>

namespace tatbot_motion {

StrokePen pen_down(const MotionConfig& m, const PenTool& tool, std::optional<bool> run_machine) {
  StrokePen pen{};
  pen.mode = m.pen_mode;
  if (tool.fade_lift_mm) pen.fade_m = *tool.fade_lift_mm / 1000.;
  if (pen.mode == "press") {
    pen.height_m = m.press_lift_m;
    pen.settle_s = m.press_settle_s;
  } else if (pen.mode == "hover") {
    pen.height_m = m.hover_height_m;
    pen.settle_s = m.hover_settle_s;
    pen.run_machine = run_machine;
  } else {
    if (pen.mode != "ride") throw std::invalid_argument("pen.mode must be press, ride or hover");
    if (!tool.stroke_m || (!tool.tube_end && !tool.tip_out_at_top_m))
      throw std::invalid_argument("pen.mode ride needs " + tool.name + "'s " +
          (tool.tube_end ? "stroke_mm, and its datasheet lacks it" :
                           "stroke_mm and tip_out_at_top_mm, and its datasheet lacks one"));
    if (!tool.tube_end && *tool.tip_out_at_top_m <= 0.)
      throw std::invalid_argument(tool.name + "'s tip sits inside its tube at the top of its stroke: "
                                  "a touch meets the tube, so the ride height over the touched page is unknown");
    pen.stroke_m = tool.stroke_m;
    pen.height_m = m.ride_fraction * *tool.stroke_m;
    pen.settle_s = m.ride_settle_s;
    if (tool.tube_end && tool.needle_reach_mm) {
      pen.reach_m = *tool.needle_reach_mm / 1000.;
      if (tool.measured_reach && *pen.reach_m >= .0015)
        pen.height_m = std::min(pen.height_m, std::max(.0002, *pen.reach_m - .0015));
    }
  }
  return pen;
}

double corner_blend_m(double radius, std::optional<double> width) {
  return radius > 0. && width && *width != 0. ? std::min(radius, .5 * *width) : 0.;
}

bool flying_enabled(const std::string& ends) {
  if (ends != "stop" && ends != "fly")
    throw std::invalid_argument("draw.ends must be stop or fly, got '" + ends + "'");
  return ends == "fly";
}

std::optional<Eigen::Vector2d> clear_size(const std::optional<Eigen::VectorXd>& clear) {
  if (!clear) return std::nullopt;
  if (clear->size() == 1) return Eigen::Vector2d::Constant((*clear)[0]);
  if (clear->size() != 2) throw std::invalid_argument("expected a scalar or two clear sizes");
  return Eigen::Vector2d(*clear);
}

SolveConfig solve_settings(const MotionConfig& m) {
  if (!m.planner) throw std::invalid_argument("motion profile lacks stroke planning limits");
  const auto& l = *m.planner;
  const double dt = 1. / m.control_rate_hz;
  return {dt, m.knot_rate_hz, l.damping, l.position_gain, l.orientation_gain, l.joint_margin,
          l.max_model_error, l.max_orientation_error, l.down_rad_s, l.up_rad_s, l.slowdown_tries};
}

TravelConfig travel_settings(const MotionConfig& m, double dt) {
  if (!m.planner) throw std::invalid_argument("motion profile lacks stroke planning limits");
  return {{m.corners_velocity_change_m_s2, m.corners_pen_up_m_s2, m.corners_touchdown_m_s2,
           kFeedforwardWindowTicks * dt, m.corners_s_curve_s, m.approach_final_m, m.approach_angular_accel_rad_s2},
          m.approach_standoff_m, m.approach_lift_first_m, m.approach_lift_m_s,
          m.approach_descend_m_s, m.approach_final_m_s, m.planner->pen_up_m_s, m.approach_omega_max_rad_s};
}

StrokePlanInputs build_stroke_inputs(const MotionConfig& m, StrokeOperation op, StrokeOptions o) {
  const auto& pen = o.pen;
  const bool flying = flying_enabled(m.draw_ends);
  if (op.deposition && !pen.fade_m)
    throw std::invalid_argument("stroke " + op.id + " fades, and its tool records no fade_lift_mm");
  const auto config = solve_settings(m);
  const auto travel = travel_settings(m, config.dt);
  const auto& l = *m.planner;
  StrokePolicy policy{travel, m.draw_min_ease_s, m.draw_ease_s, m.draw_short_ease_fraction,
                      l.pen_down_m_s, l.resume_reapproach_m, std::nullopt};
  if (flying)
    policy.fly = FlyConfig{m.fly_band_m, m.fly_clear_m, m.fly_glide_m, m.fly_inset_m, m.fly_ease_s};
  StrokeDesign design{std::move(op.points_m), std::move(o.design_points_m), std::move(op.deposition),
                      op.closed, pen.fade_m.value_or(0.), corner_blend_m(m.corners_blend_radius_m, op.generation_width_m),
                      pen.height_m, o.lean_deg, o.smooth_m, o.from_arc_m};
  if (!o.max_depth_m && m.depth_configured) o.max_depth_m = m.max_depth_below_surface_m;
  StrokeRequest request{std::move(design), o.base_from_page, std::move(o.surface), o.speed_m_s, pen.settle_s,
                        o.heading_rad, o.max_depth_m, clear_size(o.clear_m), o.hop_from_fly, o.free_yaw_fallback};
  return {config, policy, std::move(request)};
}

}  // namespace tatbot_motion
