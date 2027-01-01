#include "tatbot_session/constellation.hpp"

#include <cmath>
#include <stdexcept>

namespace tatbot_session {

namespace {
void check_marker_pairs(const Eigen::MatrixX3d& src, const Eigen::MatrixX3d& dst) {
  if (src.rows() == 0 || src.rows() != dst.rows()) {
    throw std::invalid_argument("marker alignment requires nonempty equal-length point sets");
  }
}
}  // namespace

std::pair<Eigen::Matrix3d, Eigen::Vector3d> align_in_plane(const Eigen::MatrixX3d& src,
                                                           const Eigen::MatrixX3d& dst,
                                                           const Eigen::Vector3d& normal) {
  check_marker_pairs(src, dst);
  const Eigen::Vector3d n = normal.normalized();
  const Eigen::Vector3d helper = (std::abs(n.x()) < 0.9) ? Eigen::Vector3d(1.0, 0.0, 0.0)
                                                         : Eigen::Vector3d(0.0, 1.0, 0.0);
  const Eigen::Vector3d u = n.cross(helper).normalized();
  const Eigen::Vector3d v = n.cross(u);
  const Eigen::Vector3d p_mu = src.colwise().mean().transpose();
  const Eigen::Vector3d q_mu = dst.colwise().mean().transpose();
  const Eigen::MatrixX3d p = src.rowwise() - p_mu.transpose();
  const Eigen::MatrixX3d q = dst.rowwise() - q_mu.transpose();
  const Eigen::VectorXd pu = p * u;
  const Eigen::VectorXd pv = p * v;
  const Eigen::VectorXd qu = q * u;
  const Eigen::VectorXd qv = q * v;
  const double num = (pu.array() * qv.array() - pv.array() * qu.array()).sum();
  const double den = (pu.array() * qu.array() + pv.array() * qv.array()).sum();
  const double turn = std::atan2(num, den);
  const Eigen::Matrix3d rot = Eigen::AngleAxisd(turn, n).toRotationMatrix();
  return {rot, q_mu - rot * p_mu};
}

std::pair<Eigen::Matrix3d, Eigen::Vector3d> align_collinear_markers(
    const Eigen::MatrixX3d& c_src,
    const Eigen::MatrixX3d& c_dst,
    const Eigen::Vector3d& u_src,
    double span0,
    const Eigen::Vector3d& normal) {
  check_marker_pairs(c_src, c_dst);
  const Eigen::Vector3d mu_src = c_src.colwise().mean().transpose();
  const Eigen::Vector3d mu_dst = c_dst.colwise().mean().transpose();
  const Eigen::MatrixX3d d_src = c_src.rowwise() - mu_src.transpose();
  const Eigen::MatrixX3d d_dst = c_dst.rowwise() - mu_dst.transpose();
  const Eigen::Vector3d v_dst = d_dst.transpose() * (d_src * u_src);
  const double n_dst = v_dst.norm();
  Eigen::Matrix3d rot = Eigen::Matrix3d::Identity();
  if (span0 >= 0.025 && n_dst >= 1e-12) {
    const Eigen::Vector3d u_dst = v_dst / n_dst;
    const Eigen::Vector3d n = normal.normalized();
    const Eigen::Vector3d u_s_xy = u_src - u_src.dot(n) * n;
    const Eigen::Vector3d u_d_xy = u_dst - u_dst.dot(n) * n;
    if (u_s_xy.norm() >= 0.3 && u_d_xy.norm() >= 0.3) {
      rot = Eigen::AngleAxisd(std::atan2(n.dot(u_s_xy.cross(u_d_xy)), u_s_xy.dot(u_d_xy)), n).toRotationMatrix();
    }
  }
  return {rot, mu_dst - rot * mu_src};
}

}  // namespace tatbot_session
