#include "tatbot_session/measured_page.hpp"
#include "tatbot_motion/dispatch.hpp"

#include <boost/json/src.hpp>

#include <cmath>
#include <stdexcept>
#include <utility>

namespace tatbot_session {
SavedStrokeSession::SavedStrokeSession(std::string_view program_json,
                                       tatbot_motion::MotionConfig base_motion,
                                       std::string_view stack_yaml)
    : base_motion_(std::move(base_motion)),
      program_(tatbot_motion::parse_stroke_program(program_json, base_motion_, settings_)) {
  settings_.read_stack(stack_yaml);
}

std::optional<std::string> SavedStrokeSession::resource_id_for(const std::string& stroke_id) const {
  const auto it = program_.resource_ids.find(stroke_id);
  if (it == program_.resource_ids.end()) return std::nullopt;
  return it->second;
}

ResolvedResource SavedStrokeSession::resolve_resource(const std::string& resource_id,
                                                      const tatbot_motion::FittedWorkspace& workspace,
                                                      const tatbot_motion::MotionTool& fitted,
                                                      bool machine_present) const {
  const auto it = program_.resources.find(resource_id);
  if (it == program_.resources.end()) {
    throw std::invalid_argument("unknown program resource: " + resource_id);
  }
  const auto& res = it->second;
  auto pen = res.resolve(base_motion_, workspace, fitted, machine_present);

  auto effective = base_motion_;
  effective.pen_mode = res.pen_mode;
  if (res.ride_fraction) effective.ride_fraction = *res.ride_fraction;
  if (res.pen_mode == "hover" && res.hover_height_m) effective.hover_height_m = *res.hover_height_m;

  ResolvedResource out;
  out.resource_id = res.id;
  out.pen = std::move(pen);
  out.effective_motion = std::move(effective);
  return out;
}

tatbot_motion::StrokePlanInputs SavedStrokeSession::inputs(
    const std::string& stroke_id,
    const tatbot_motion::MotionConfig& effective_motion,
    tatbot_motion::StrokeOptions options,
    std::optional<tatbot_motion::RowMatX2d> corrected_points_m,
    const tatbot_motion::StrokeOverrides& retry) const {
  return settings_.inputs(program_, effective_motion, stroke_id, std::move(options),
                          std::move(corrected_points_m), retry);
}

StrokePlan plan_stroke(const tatbot_motion::NativeKinematics& kin, const Eigen::VectorXd& q_from, const SavedStrokeSession& session,
                       const std::string& stroke_id, const ResolvedResource& with, const tatbot_motion::StrokeOptions& options,
                       const RegisteredGuard& guard, const std::optional<tatbot_motion::RowMatX2d>& moved_points,
                       const tatbot_motion::StrokeOverrides& how, double knot_rate_hz) {
  const auto snapshot = guard.snapshot(false);        // the pen's tip is meant to touch what it draws on
  const auto refusal = [&](const tatbot_motion::RowMatXd& q) {
    return snapshot.active() ? snapshot.guard.refusal(q) : std::nullopt;
  };
  const auto blocks = [&](const tatbot_motion::PlannedStroke& stroke) {   // that, or what only the tool would hit
    const auto& way = stroke.solved.plan.knots;
    if (auto why = refusal(way.q)) return why;
    return guard.refusal_hovering(way, with.effective_motion.approach_standoff_m, stroke.min_height.value_or(0.));
  };
  StrokePlan out;
  const auto attempt = [&](const tatbot_motion::StrokePlanInputs& in) {
    ++out.attempts;
    auto stroke = tatbot_motion::plan_stroke(kin, q_from, in.config, in.policy, in.request, [&](const tatbot_motion::RowMatXd& ticks) {
      if (const auto why = refusal(ticks)) throw tatbot_motion::FlightRefused(*why);
    });
    tatbot_motion::to_controller_knots(stroke, knot_rate_hz);
    return stroke;
  };
  const auto asked = session.inputs(stroke_id, with.effective_motion, options, moved_points, how);
  const bool turns = asked.request.free_yaw_fallback && !session.settings().heading_requested;
  // Both searches turn from the heading the arm went over the page with.
  const auto turned = [&](bool clearing) -> std::optional<double> {
    auto in = asked;
    if (clearing) in.request.hop_from_fly = false;
    for (const double eighths : {2., -2., 4., 1., -1., 3., -3.}) {
      in.request.heading = session.settings().ready_yaw_rad.value_or(0.) + eighths * M_PI / 4.;
      auto stroke = attempt(in);
      if (!stroke.ok() || (clearing && blocks(stroke))) continue;
      out.stroke = std::move(stroke);
      return eighths * M_PI / 4.;
    }
    return std::nullopt;
  };
  out.stroke = attempt(asked);
  if (!out.stroke.ok()) {
    if (!turns) return out;
    const double lean = asked.request.design.lean_deg;
    if (!turned(false) && asked.request.surface && lean > 0. && lean < 90.) {
      for (const double wider : {3., 6.}) {
        auto in = asked;
        in.request.design.lean_deg = lean + wider;
        if (auto stroke = attempt(in); stroke.ok()) {
          out.stroke = std::move(stroke);
          break;
        }
      }
    }
    if (!out.stroke.ok()) return out;
  }
  out.blocked = blocks(out.stroke);
  if (out.blocked && turns && (out.turned_rad = turned(true))) out.blocked_first = *std::exchange(out.blocked, std::nullopt);
  return out;
}

}  // namespace tatbot_session
