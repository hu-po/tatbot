#pragma once

#include <optional>
#include <string>
#include <string_view>

#include <Eigen/Core>

#include "tatbot_motion/guard_geometry.hpp"
#include "tatbot_motion/motion_config.hpp"
#include "tatbot_motion/robot_description.hpp"
#include "tatbot_motion/stroke_inputs.hpp"
#include "tatbot_motion/stroke_program.hpp"
#include "tatbot_motion/stroke_settings.hpp"
#include "tatbot_session/registered_guard.hpp"

namespace tatbot_session {
struct ResolvedResource {
  std::string resource_id;
  tatbot_motion::StrokePen pen;
  tatbot_motion::MotionConfig effective_motion;
};

// One goal's program, with the motion and stack it is drawn with.
class SavedStrokeSession {
 public:
  SavedStrokeSession(std::string_view program_json,
                     tatbot_motion::MotionConfig base_motion,
                     std::string_view stack_yaml);

  const tatbot_motion::StrokeProgram& program() const noexcept { return program_; }
  const tatbot_motion::StrokeSettings& settings() const noexcept { return settings_; }
  std::optional<std::string> resource_id_for(const std::string& stroke_id) const;

  void update_ready(std::string_view page_json) { settings_.read_ready(page_json); }

  // Resolve one program resource against the fitted workspace and tool datasheet using
  // tatbot_motion::StrokeResource::resolve. Session retains machine switch I/O, admission and trim.
  ResolvedResource resolve_resource(const std::string& resource_id,
                                    const tatbot_motion::FittedWorkspace& workspace,
                                    const tatbot_motion::MotionTool& fitted,
                                    bool machine_present) const;

  tatbot_motion::StrokePlanInputs inputs(
      const std::string& stroke_id,
      const tatbot_motion::MotionConfig& effective_motion,
      tatbot_motion::StrokeOptions options,
      std::optional<tatbot_motion::RowMatX2d> corrected_points_m = std::nullopt,
      const tatbot_motion::StrokeOverrides& retry = {}) const;

 private:
  tatbot_motion::MotionConfig base_motion_;
  tatbot_motion::StrokeSettings settings_;
  tatbot_motion::StrokeProgram program_;
};

struct StrokePlan {
  tatbot_motion::PlannedStroke stroke;                // the last one tried, on the controller's knots
  std::optional<std::string> blocked;                 // what stands in its way, by `guard`
  std::optional<double> turned_rad;                   // the heading that is clear, where `blocked_first` stood in the way
  std::string blocked_first;
  std::size_t attempts = 0;
  bool ok() const noexcept { return stroke.ok() && !blocked; }
};

// Interlock: `guard` has the last word on every plan that worked. Where the wrist cannot do the stroke, the other headings
// and then a wider lean are tried; where something stands in the way, the other headings. Both only for a round tool that
// was given no heading: any other draws a different line at another one.
StrokePlan plan_stroke(const tatbot_motion::NativeKinematics& kin, const Eigen::VectorXd& q_from, const SavedStrokeSession& session,
                       const std::string& stroke_id, const ResolvedResource& with, const tatbot_motion::StrokeOptions& options,
                       const RegisteredGuard& guard, const std::optional<tatbot_motion::RowMatX2d>& moved_points,
                       const tatbot_motion::StrokeOverrides& how, double knot_rate_hz);

}  // namespace tatbot_session
