#include "tatbot_motion/motion_config.hpp"

#include <yaml-cpp/yaml.h>

#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace tatbot_motion {

namespace {

double req_double(const YAML::Node& node, const char* key, const std::string& label) {
  if (!node || !node[key] || node[key].IsNull()) {
    throw std::invalid_argument(label + ": missing numeric key " + key);
  }
  return node[key].as<double>();
}

void validate_hold(const YAML::Node& hold, double limit, const std::string& label) {
  const double lift = req_double(hold, "preview_lift_m", label);
  if (!std::isfinite(lift) || lift < 0.0 || lift > 0.010) {
    throw std::invalid_argument(label + ": pen.trim.hold.preview_lift_m must be in [0, 0.010]");
  }
  const double clearance = req_double(hold, "preview_clearance_m", label);
  if (!std::isfinite(clearance) || clearance <= 0.0 || clearance > 0.010) {
    throw std::invalid_argument(label + ": pen.trim.hold.preview_clearance_m must be in (0, 0.010]");
  }
  const double start_m = req_double(hold, "start_m", label);
  const double window_s = req_double(hold, "window_s", label);
  if (!(std::abs(start_m) <= limit && window_s > 0.0 && hold["substrates"] && hold["substrates"].IsSequence())) {
    throw std::invalid_argument(
        label + ": pen.trim.hold needs substrates, a start_m within limit_m and a positive window_s");
  }
}

}  // namespace

MotionConfig MotionConfig::parse_yaml(const std::string& yaml_text, const std::string& label, bool read_planner) try {
  const YAML::Node root = YAML::Load(yaml_text);
  if (!root || !root.IsMap()) {
    throw std::invalid_argument(label + ": expected YAML mapping");
  }
  MotionConfig cfg;
  if (root["format"].as<std::string>("") != "tatbot-motion" || root["version"].as<int>(0) != 1) {
    throw std::invalid_argument(label + ": not tatbot-motion version 1");
  }

  cfg.control_rate_hz = req_double(root, "control_rate_hz", label);
  cfg.knot_rate_hz = req_double(root, "knot_rate_hz", label);

  const YAML::Node pen = root["pen"];
  if (!pen || !pen.IsMap()) {
    throw std::invalid_argument(label + ": missing pen section");
  }
  cfg.pen_mode = pen["mode"] ? pen["mode"].as<std::string>() : "";
  if (cfg.pen_mode != "press" && cfg.pen_mode != "ride" && cfg.pen_mode != "hover") {
    throw std::invalid_argument(label + ": pen.mode must be press, ride or hover");
  }
  cfg.press_lift_m = req_double(pen["press"], "lift_m", label);
  cfg.press_settle_s = req_double(pen["press"], "settle_s", label);
  cfg.ride_fraction = req_double(pen["ride"], "fraction", label);
  cfg.ride_settle_s = req_double(pen["ride"], "settle_s", label);
  cfg.hover_height_m = req_double(pen["hover"], "height_m", label);
  cfg.hover_settle_s = req_double(pen["hover"], "settle_s", label);

  if (!(std::isfinite(cfg.press_lift_m) && std::abs(cfg.press_lift_m) <= 0.003)) {
    throw std::invalid_argument(label + ": pen.press.lift_m must be within +-0.003");
  }
  if (!(0.0 < cfg.ride_fraction && cfg.ride_fraction < 2.0)) {
    throw std::invalid_argument(label + ": pen.ride.fraction must be in (0, 2)");
  }
  if (!(0.0 < cfg.hover_height_m && cfg.hover_height_m <= 0.010)) {
    throw std::invalid_argument(label + ": pen.hover.height_m must be in (0, 0.010]");
  }
  if (!(cfg.press_settle_s >= 0.0 && cfg.ride_settle_s >= 0.0 && cfg.hover_settle_s >= 0.0)) {
    throw std::invalid_argument(label + ": pen.press, pen.ride and pen.hover settle_s must be >= 0");
  }

  const YAML::Node trim = pen["trim"];
  cfg.trim_step_m = req_double(trim, "step_m", label);
  cfg.trim_limit_m = req_double(trim, "limit_m", label);
  cfg.trim_speed_m_s = req_double(trim, "speed_m_s", label);
  cfg.trim_min_s = req_double(trim, "min_s", label);
  cfg.trim_lead_s = req_double(trim, "lead_s", label);
  if (!(0.0 < cfg.trim_step_m && cfg.trim_step_m <= cfg.trim_limit_m &&
        cfg.trim_speed_m_s > 0.0 && cfg.trim_min_s > 0.0 && cfg.trim_lead_s > 0.0)) {
    throw std::invalid_argument(
        label + ": pen.trim needs 0 < step_m <= limit_m and positive speed_m_s, min_s and lead_s");
  }
  if (trim["hold"] && !trim["hold"].IsNull()) {
    validate_hold(trim["hold"], cfg.trim_limit_m, label);
  }

  const YAML::Node approach = root["approach"];
  cfg.approach_standoff_m = req_double(approach, "standoff_m", label);
  cfg.approach_final_m = req_double(approach, "final_m", label);
  cfg.approach_lift_first_m = req_double(approach, "lift_first_m", label);
  cfg.approach_descend_m_s = req_double(approach, "descend_m_s", label);
  cfg.approach_final_m_s = req_double(approach, "final_m_s", label);
  cfg.approach_lift_m_s = req_double(approach, "lift_m_s", label);
  cfg.approach_omega_max_rad_s = req_double(approach, "omega_max_rad_s", label);
  cfg.approach_angular_accel_rad_s2 = req_double(approach, "angular_accel_rad_s2", label);

  const YAML::Node draw = root["draw"];
  cfg.draw_ends = draw["ends"] ? draw["ends"].as<std::string>() : "stop";
  if (cfg.draw_ends != "stop" && cfg.draw_ends != "fly") {
    throw std::invalid_argument(label + ": draw.ends must be stop or fly");
  }
  cfg.draw_ease_s = req_double(draw, "ease_s", label);
  cfg.draw_min_ease_s = req_double(draw, "min_ease_s", label);
  cfg.draw_short_ease_fraction = req_double(draw, "short_ease_fraction", label);
  if (cfg.draw_ends == "fly" || draw["fly"]) {
    const YAML::Node fly = draw["fly"];
    cfg.fly_band_m = req_double(fly, "band_m", label);
    cfg.fly_clear_m = req_double(fly, "clear_m", label);
    cfg.fly_glide_m = req_double(fly, "glide_m", label);
    cfg.fly_inset_m = req_double(fly, "inset_m", label);
    cfg.fly_ease_s = req_double(fly, "ease_s", label);
    if (!(std::isfinite(cfg.fly_band_m) && std::isfinite(cfg.fly_clear_m) &&
          std::isfinite(cfg.fly_glide_m) && std::isfinite(cfg.fly_inset_m) &&
          std::isfinite(cfg.fly_ease_s) &&
          cfg.fly_band_m > 0.0 && cfg.fly_clear_m > 0.0 &&
          cfg.fly_band_m + cfg.fly_clear_m < cfg.approach_standoff_m &&
          0.0 < cfg.fly_glide_m && cfg.fly_glide_m <= 0.020 &&
          0.0 <= cfg.fly_inset_m && cfg.fly_inset_m <= cfg.fly_glide_m &&
          0.0 < cfg.fly_ease_s && cfg.fly_ease_s <= 5.0)) {
      throw std::invalid_argument(
          label + ": draw.fly needs 0 < band_m, 0 < clear_m, band_m + clear_m under approach.standoff_m");
    }
  }

  const YAML::Node corners = root["corners"];
  cfg.corners_velocity_change_m_s2 = req_double(corners, "velocity_change_m_s2", label);
  cfg.corners_pen_up_m_s2 = req_double(corners, "pen_up_m_s2", label);
  cfg.corners_s_curve_s = req_double(corners, "s_curve_s", label);
  cfg.corners_touchdown_m_s2 = req_double(corners, "touchdown_m_s2", label);
  cfg.corners_blend_radius_m = corners["blend_radius_m"] ? corners["blend_radius_m"].as<double>() : 0.0;
  if (!(0.0 <= cfg.corners_blend_radius_m && cfg.corners_blend_radius_m <= 0.002)) {
    throw std::invalid_argument(label + ": corners.blend_radius_m must be in [0, 0.002]");
  }

  if (root["machine"]) {
    const double rate_hz = req_double(root["machine"], "rate_hz", label);
    if (!(10.0 <= rate_hz && rate_hz <= 200.0)) {
      throw std::invalid_argument(label + ": machine.rate_hz must be in [10, 200]");
    }
  }
  cfg.depth_configured = root["safety"] && root["safety"]["max_depth_below_surface_m"];
  if (cfg.depth_configured) {
    cfg.max_depth_below_surface_m = root["safety"]["max_depth_below_surface_m"].as<double>();
  }
  if (root["collision"]) {
    if (root["collision"]["step_rad"]) cfg.collision_step_rad = root["collision"]["step_rad"].as<double>();
    if (root["collision"]["self_m"]) cfg.collision_self_m = root["collision"]["self_m"].as<double>();
  }
  if (!read_planner) return cfg;
  const auto c = root["clik"], j = root["joint_speed"], t = root["tip_speed"];
  if (c && j && t && root["resume_reapproach_m"]) {
    cfg.planner = PlannerLimits{
        req_double(c, "damping", label), req_double(c, "position_gain_s", label),
        req_double(c, "orientation_gain_s", label), c["joint_limit_margin_rad"] ? c["joint_limit_margin_rad"].as<double>() : 0.,
        req_double(c, "max_model_error_m", label), req_double(c, "max_orientation_error_rad", label),
        req_double(j, "pen_down_rad_s", label), req_double(j, "pen_up_rad_s", label), c["slowdown_tries"].as<int>(),
        req_double(t, "pen_up_max_m_s", label), req_double(t, "pen_down_max_m_s", label),
        req_double(root, "resume_reapproach_m", label)};
  }
  return cfg;
} catch (const YAML::Exception& error) {
  throw std::invalid_argument(label + ": " + error.what());
}

MotionConfig MotionConfig::load_file(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    throw std::runtime_error("unable to open motion config: " + path);
  }
  std::ostringstream ss;
  ss << ifs.rdbuf();
  return parse_yaml(ss.str(), path);
}

}  // namespace tatbot_motion
