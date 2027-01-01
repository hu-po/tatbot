#pragma once

#include <Eigen/Core>
#include <optional>
#include <utility>

namespace tatbot_session {

using Times = Eigen::Ref<const Eigen::VectorXd>;
using JointRows = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// The first goal bridges from the measured pose. A replacement instead
// includes a knot just before its splice window on the original clock.
Eigen::VectorXi goal_indices(Times times, Eigen::Index first, double bridge);
Eigen::Index replacement_index(Times times, double elapsed, double back);
std::optional<Eigen::Index> fly_splice(Times times, double end);
std::optional<std::pair<Eigen::Index, double>> start_offset(Times seed, Times measured, double limit);

}  // namespace tatbot_session
