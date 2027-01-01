#pragma once

#include <Eigen/Dense>
#include <utility>

namespace tatbot_session {

std::pair<Eigen::Matrix3d, Eigen::Vector3d> align_in_plane(const Eigen::MatrixX3d& src,
                                                           const Eigen::MatrixX3d& dst,
                                                           const Eigen::Vector3d& normal);
std::pair<Eigen::Matrix3d, Eigen::Vector3d> align_collinear_markers(
    const Eigen::MatrixX3d& c_src,
    const Eigen::MatrixX3d& c_dst,
    const Eigen::Vector3d& u_src,
    double span0,
    const Eigen::Vector3d& normal);

}  // namespace tatbot_session
