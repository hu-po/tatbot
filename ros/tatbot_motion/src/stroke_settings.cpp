#include "tatbot_motion/stroke_settings.hpp"
#include "page_json.hpp"

#include <yaml-cpp/yaml.h>
#include <cmath>
#include <stdexcept>

namespace tatbot_motion {
namespace {
using std::invalid_argument;
namespace json = boost::json;

double finite(const YAML::Node& value, const char* name) {
  const auto result = value.as<double>();
  if (!std::isfinite(result)) throw invalid_argument(std::string("expected a finite ") + name);
  return result;
}

Eigen::VectorXd sizes(const YAML::Node& node) {
  if (node.IsScalar()) return Eigen::VectorXd::Constant(1, finite(node, "clear_m"));
  if (!node.IsSequence()) throw invalid_argument("expected a scalar or two clear sizes");
  Eigen::VectorXd out(node.size());
  for (std::size_t i = 0; i < node.size(); ++i) out[i] = finite(node[i], "clear_m");
  return out;
}

}  // namespace

void StrokeSettings::read_stack(std::string_view text) try {
  const auto root = YAML::Load(std::string(text));
  const auto page = root["page"];
  if (!page) return;
  if (page["clear_m"]) clear_m = sizes(page["clear_m"]);
  const auto surface = page["surface"];
  if (!surface || surface.IsNull()) return;
  if (const auto mode = surface["mode"].as<std::string>("fitted"); mode != "fitted")
    throw invalid_argument("page.surface.mode '" + mode + "' is not supported: every page read from the skin is 'fitted'");
  if (surface["pen_lean_deg"]) lean_deg = finite(surface["pen_lean_deg"], "pen_lean_deg");
  if (surface["pen_lean_smooth_m"]) smooth_m = finite(surface["pen_lean_smooth_m"], "pen_lean_smooth_m");
} catch (const YAML::Exception& e) {
  throw invalid_argument(std::string("invalid stroke page settings: ") + e.what());
}

void StrokeSettings::read_ready(std::string_view text) {
  const auto page = parse_json_object(text, "expected a page object");
  ready_yaw_rad.reset();
  const auto* ready = page.if_contains("ready");
  if (!ready || ready->is_null()) return;
  if (!ready->is_object()) throw invalid_argument("expected a ready object");
  if (const auto* yaw = ready->as_object().if_contains("yaw_rad"); yaw && !yaw->is_null()) {
    if (!yaw->is_number() || !std::isfinite(yaw->to_number<double>())) throw invalid_argument("expected a finite ready.yaw_rad");
    ready_yaw_rad = yaw->to_number<double>();
  }
}

StrokePlanInputs StrokeSettings::inputs(const StrokeProgram& program, const MotionConfig& motion,
                                        const std::string& id, StrokeOptions options,
                                        std::optional<RowMatX2d> corrected, const StrokeOverrides& retry) const {
  auto effective = motion;
  effective.draw_ends = retry.draw_ends.value_or(draw_ends.value_or(motion.draw_ends));
  if (flying_enabled(effective.draw_ends)) {
    if (!options.clear_m) options.clear_m = clear_m;
    if (!options.clear_m) throw invalid_argument("missing page.clear_m");
  } else {
    options.clear_m.reset();
  }
  if (options.surface) {
    options.lean_deg = retry.lean_deg.value_or(motion.pen_mode == "press" ? 0. : lean_deg);
    options.smooth_m = smooth_m;
  }
  if (!options.heading_rad && heading_requested) {
    if (!ready_yaw_rad) throw invalid_argument("missing ready.yaw_rad for the program heading");
    options.heading_rad = ready_yaw_rad;
  }
  return program.inputs(effective, id, std::move(options), std::move(corrected));
}

}  // namespace tatbot_motion
