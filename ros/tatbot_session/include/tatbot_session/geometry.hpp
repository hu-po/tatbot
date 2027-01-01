#pragma once

#include <Eigen/Dense>
#include <optional>
#include <utility>
#include <vector>

namespace tatbot_session {

// Page and pose geometry
std::pair<Eigen::Vector3d, double> fit_plane(const Eigen::MatrixX3d& points,
                                             const Eigen::Vector3d& normal_hint);
Eigen::Matrix4d touched_page(const Eigen::Matrix4d& camera,
                             const Eigen::Vector3d& normal, double d);
Eigen::Matrix4d tool_down_pose(const Eigen::Matrix4d& base_from_page,
                               const Eigen::Vector2d& xy, double height_m,
                               const Eigen::Matrix4d& current_base_from_tcp);
// How far above the last sample the tip first met something, m: from the ramp of the force over the last 5 mm, or, where that
// ramp has no believable stiffness, from its rise over `give_n_m`. None when the force never rose.
std::optional<double> first_contact(const Eigen::VectorXd& heights, const Eigen::VectorXd& forces, double give_n_m);
double disagree_heights(const std::vector<double>& heights_m, double fallback_spread_m);
std::optional<std::pair<Eigen::Vector3d, double>> patch_local_plane(
    const Eigen::MatrixX3d& patch, double radius_m = 0.012);

}  // namespace tatbot_session
