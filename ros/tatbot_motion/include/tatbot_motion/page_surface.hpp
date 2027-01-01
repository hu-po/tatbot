#pragma once

#include "tatbot_motion/stroke_geometry.hpp"

#include <string>

namespace tatbot_motion {

// The chart is laid over the field's whole grid. Throws when the field or the pose has a value that is not finite.
PlacedSurface surface_of(const MeasuredField& field, const Eigen::Matrix4d& base_from_page);
std::string to_json(const MeasuredField& field);      // page.json: surface.field

}  // namespace tatbot_motion
