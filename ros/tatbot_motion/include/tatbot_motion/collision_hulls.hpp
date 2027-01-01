#pragma once

#include "tatbot_motion/timelaw_native.hpp"

#include <optional>
#include <utility>

namespace tatbot_motion {

using HullFaces = Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor>;
using CollisionHull = std::pair<RowMatX3d, HullFaces>;

// Only matching, ordered, scaled vertices may reuse the precomputed triangulation.
std::optional<CollisionHull> prepared_hull(const RowMatX3d& points, const Eigen::Vector3d& scale);

}  // namespace tatbot_motion
