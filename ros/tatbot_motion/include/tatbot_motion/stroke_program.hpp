#pragma once

#include "tatbot_motion/stroke_inputs.hpp"

#include <map>
#include <string_view>

namespace tatbot_motion {

struct FittedWorkspace;
struct MotionTool;

struct StrokeResource {
  std::string id, pen_mode;
  PenTool tool;  // saved tool facts, including the program's fade lift
  std::optional<double> ride_fraction, hover_height_m;
  bool needleless = false, tool_needleless = false;

  // base is the unmodified motion profile. Machine presence only selects
  // hover metadata. The session owns all switching, admission and trim.
  StrokePen resolve(const MotionConfig& base, const FittedWorkspace& workspace,
                    const MotionTool& fitted, bool machine_present) const;
};

// Motion fields from a validated tatbot-program v2. The session still owns
// execution order, resource/tool selection, placement and clear-area checks.
struct StrokeProgram {
  double draw_speed_m_s;
  std::map<std::string, StrokeOperation> strokes;
  std::map<std::string, StrokeResource> resources;
  std::map<std::string, std::string> resource_ids;

  const StrokeResource& resource_for(const std::string& stroke_id) const;

  // Supply the final print XY from the tracking snapshot. The saved vertices
  // remain the design addresses even when a correction collapses an edge.
  // A zero speed in options selects the program speed.
  StrokePlanInputs inputs(const MotionConfig& motion, const std::string& id, StrokeOptions options,
                          std::optional<RowMatX2d> corrected_points_m = {}) const;
};

// Parse once per effective program and motion profile. As in the planner
// adapter, generation width is consumed only when corner blending is enabled.
StrokeProgram parse_stroke_program(std::string_view program_json, const MotionConfig& motion);

}  // namespace tatbot_motion
