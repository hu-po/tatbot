#include "tatbot_motion/stroke_program.hpp"
#include "tatbot_motion/guard_geometry.hpp"
#include "tatbot_motion/robot_description.hpp"

#include <iomanip>
#include <sstream>

namespace tatbot_motion {
namespace {

std::string mm(double value, int places) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::fixed << std::setprecision(places) << value;
  return out.str();
}

void check_hover(const PenTool& tool, double height, bool needleless) {
  if (needleless) {
    if (height < .0005)
      throw std::invalid_argument("needleless hover " + mm(height * 1000., 2) + " mm is below the 0.5 mm minimum standoff");
    return;
  }
  if (tool.needle_reach_mm && height < *tool.needle_reach_mm / 1000. + .001)
    throw std::invalid_argument("a hover " + mm(height * 1000., 1) + " mm over the page would leave " + tool.name +
        "'s needles (they reach " + mm(*tool.needle_reach_mm, 1) +
        " mm past its tube) within 1 mm of the skin: rehearse higher (--standoff-mm)");
}

}  // namespace

StrokePen StrokeResource::resolve(const MotionConfig& base, const FittedWorkspace& workspace,
                                  const MotionTool& fitted, bool machine_present) const {
  if (tool.name != workspace.tool_id)
    throw std::invalid_argument(id + " needs the " + tool.name + " tool, but " + workspace.tool_id +
        " is fitted on the " + workspace.arm + ": fit it (`tatbot ros cartridge fit " + tool.name +
        "`), measure its tip, then resume the run");
  if (fitted.pen.name != workspace.tool_id)
    throw std::invalid_argument("expected the fitted tool datasheet for " + workspace.tool_id);

  auto motion = base;
  motion.pen_mode = pen_mode;
  if (ride_fraction) motion.ride_fraction = *ride_fraction;
  auto effective = fitted.pen;
  if (workspace.measured_reach_mm) {
    effective.needle_reach_mm = workspace.measured_reach_mm;
    effective.measured_reach = true;
  }
  // Deposition shares were prepared against the saved resource. A missing
  // fade stays absent even if the fitted datasheet now specifies one.
  effective.fade_lift_mm = tool.fade_lift_mm;
  std::optional<bool> run;
  if (pen_mode == "hover") {
    if (hover_height_m) motion.hover_height_m = *hover_height_m;
    // Clearance uses the saved resource and tool flags. Power eligibility
    // uses the resource and the fitted sheet, just as in prepare_pen.
    check_hover(effective, motion.hover_height_m, needleless || tool_needleless);
    if (machine_present && effective.stroke_m && !fitted.needleless && !needleless) run = true;
  }
  return pen_down(motion, effective, run);
}

}  // namespace tatbot_motion
