#pragma once

#include <Eigen/Dense>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/parsers/urdf.hpp>

#include "tatbot_motion/clik_solver.hpp"
#include "tatbot_motion/kinematics_spec.hpp"

namespace tatbot_motion {

class NativeKinematics {
 public:
  explicit NativeKinematics(const KinematicsSpec& spec)
      : NativeKinematics(spec.urdf_xml, spec.joint_names, spec.revolute_indices, spec.tcp_frame, spec.base_frame,
                         spec.has_posture, spec.posture_target, spec.posture_weights,
                         spec.posture_gain_s, spec.posture_max_rad_s) {}

  NativeKinematics(const std::string& urdf_xml,
                   const std::vector<std::string>& joint_names,
                   const std::vector<int>& revolute_indices,
                   const std::string& tcp_frame,
                   const std::string& base_frame,
                   bool has_posture,
                   const Eigen::VectorXd& posture_target,
                   const Eigen::VectorXd& posture_weights,
                   double posture_gain_s,
                   double posture_max_rad_s)
      : joint_names_(joint_names),
        revolute_(revolute_indices),
        has_posture_(has_posture),
        posture_max_rad_s_(posture_max_rad_s) {
    pinocchio::urdf::buildModelFromXML(urdf_xml, model_);
    n_ = static_cast<int>(joint_names.size());
    for (int index : revolute_) {
      if (index < 0 || index >= n_) {
        throw std::invalid_argument("revolute index outside the joint vector");
      }
    }
    if (has_posture_) {
      check_joint_count(posture_target.size());
      check_joint_count(posture_weights.size());
    }
    iq_.resize(n_);
    iv_.resize(n_);
    for (int i = 0; i < n_; ++i) {
      const auto jid = model_.getJointId(joint_names[i]);
      if (jid >= static_cast<pinocchio::JointIndex>(model_.njoints)) {
        throw std::invalid_argument("URDF lacks joint " + joint_names[i]);
      }
      if (model_.nqs[jid] != 1 || model_.nvs[jid] != 1) {
        throw std::invalid_argument("expected a scalar joint for " + joint_names[i]);
      }
      iq_[i] = model_.idx_qs[jid];
      iv_[i] = model_.idx_vs[jid];
    }
    tcp_ = model_.getFrameId(tcp_frame);
    base_ = model_.getFrameId(base_frame);
    if (tcp_ >= static_cast<pinocchio::FrameIndex>(model_.nframes)) {
      throw std::invalid_argument("URDF lacks frame " + tcp_frame);
    }
    if (base_ >= static_cast<pinocchio::FrameIndex>(model_.nframes)) {
      throw std::invalid_argument("URDF lacks frame " + base_frame);
    }
    lower_.resize(n_);
    upper_.resize(n_);
    for (int i = 0; i < n_; ++i) {
      lower_[i] = model_.lowerPositionLimit[iq_[i]];
      upper_[i] = model_.upperPositionLimit[iq_[i]];
    }
    pinocchio::Data data(model_);
    pinocchio::framesForwardKinematics(model_, data, pinocchio::neutral(model_));
    const auto& world_from_base = data.oMf[base_];
    r_bw_ = world_from_base.rotation().transpose();
    p_bw_ = -r_bw_ * world_from_base.translation();
    r_bw_eye_ = r_bw_.isApprox(Eigen::Matrix3d::Identity(), 0.0);

    if (has_posture_) {
      const int nr = static_cast<int>(revolute_.size());
      posture_target_r_.resize(nr);
      posture_pull_r_.resize(nr);
      for (int i = 0; i < nr; ++i) {
        const int idx = revolute_[i];
        posture_target_r_[i] = posture_target[idx];
        posture_pull_r_[i] = posture_gain_s * posture_weights[idx];
      }
    }
  }

  int joint_count() const noexcept { return n_; }
  const std::vector<std::string>& joint_names() const noexcept { return joint_names_; }
  const std::vector<int>& revolute_indices() const noexcept { return revolute_; }
  const Eigen::VectorXd& lower() const noexcept { return lower_; }
  const Eigen::VectorXd& upper() const noexcept { return upper_; }

  Eigen::Matrix4d fk(const Eigen::VectorXd& q) const {
    return frame_pose(q, tcp_);
  }

  Eigen::Matrix4d frame(const Eigen::VectorXd& q, const std::string& frame_name) const {
    const auto fid = model_.getFrameId(frame_name);
    if (fid >= static_cast<pinocchio::FrameIndex>(model_.nframes)) {
      throw std::invalid_argument("URDF lacks frame " + frame_name);
    }
    return frame_pose(q, fid);
  }

  Eigen::MatrixXd jacobian(const Eigen::VectorXd& q) const {
    return std::get<2>(evaluate(q));
  }

  std::tuple<Eigen::Vector3d, Eigen::Matrix3d, Eigen::MatrixXd>
  evaluate(const Eigen::VectorXd& q) const {
    check_joint_count(q.size());
    pinocchio::Data data(model_);
    Eigen::VectorXd q_full = pinocchio::neutral(model_);
    Eigen::Vector3d pos;
    Eigen::Matrix3d rot;
    Eigen::MatrixXd jac(6, n_);
    evaluate_into(data, q_full, q, pos, rot, jac);
    return {pos, rot, std::move(jac)};
  }

  void evaluate_into(pinocchio::Data& data, Eigen::VectorXd& q_full,
                     const Eigen::VectorXd& q, Eigen::Vector3d& pos,
                     Eigen::Matrix3d& rot, Eigen::MatrixXd& jac_out) const {
    for (int i = 0; i < n_; ++i) {
      q_full[iq_[i]] = q[i];
    }
    Eigen::Matrix<double, 6, Eigen::Dynamic> jac_full =
        Eigen::Matrix<double, 6, Eigen::Dynamic>::Zero(6, model_.nv);
    pinocchio::computeFrameJacobian(model_, data, q_full, tcp_,
                                    pinocchio::LOCAL_WORLD_ALIGNED, jac_full);
    const auto& placement = data.oMf[tcp_];
    jac_out.resize(6, n_);
    for (int i = 0; i < n_; ++i) {
      jac_out.col(i) = jac_full.col(iv_[i]);
    }
    if (r_bw_eye_) {
      pos = placement.translation() + p_bw_;
      rot = placement.rotation();
    } else {
      pos = r_bw_ * placement.translation() + p_bw_;
      rot = r_bw_ * placement.rotation();
      jac_out.topRows<3>() = r_bw_ * jac_out.topRows<3>();
      jac_out.bottomRows<3>() = r_bw_ * jac_out.bottomRows<3>();
    }
  }

  ClikTrackOutput clik_track(const Eigen::VectorXd& q0,
                             const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& p,
                             const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& v,
                             const double* rot_data,
                             int n_samples,
                             double period_s,
                             double damping,
                             double kp,
                             double ko,
                             double margin,
                             bool free_yaw) const {
    check_joint_count(q0.size());
    if (p.rows() != n_samples || v.rows() != n_samples || (n_samples && !rot_data)) {
      throw std::invalid_argument("position, velocity and rotation sample counts must match");
    }
    if (!(period_s > 0.0 && std::isfinite(period_s))) {
      throw std::invalid_argument("expected a positive tracking period");
    }
    try {
      return track_once(q0, p, v, rot_data, n_samples, period_s, damping, kp, ko, margin, false, free_yaw);
    } catch (const PostureConflict&) {               // the pull to the posture met a limit: once more, held off it
      return track_once(q0, p, v, rot_data, n_samples, period_s, damping, kp, ko, margin, true, free_yaw);
    }
  }

  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> depth_sensitivity(
      const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& q_rows,
      const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& axes,
      double damping) const {
    check_joint_count(q_rows.cols());
    if (axes.rows() != q_rows.rows()) {
      throw std::invalid_argument("expected one axis per joint sample");
    }
    const int m = static_cast<int>(q_rows.rows());
    const int nr = static_cast<int>(revolute_.size());
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> out =
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>::Zero(m, n_);
    pinocchio::Data data(model_);
    Eigen::VectorXd q_full = pinocchio::neutral(model_);
    Eigen::Vector3d pos;
    Eigen::Matrix3d rot;
    Eigen::MatrixXd jac(6, n_);
    Eigen::MatrixXd chain(6, nr);
    Eigen::Matrix<double, 6, 1> twist = Eigen::Matrix<double, 6, 1>::Zero();
    const double d2 = damping * damping;
    for (int k = 0; k < m; ++k) {
      const Eigen::VectorXd qk = q_rows.row(k).transpose();
      evaluate_into(data, q_full, qk, pos, rot, jac);
      for (int i = 0; i < nr; ++i) {
        chain.col(i) = jac.col(revolute_[i]);
      }
      twist.head<3>() = axes.row(k).transpose();
      Eigen::Matrix<double, 6, 6> gram = chain * chain.transpose();
      gram.diagonal().array() += d2;
      const Eigen::VectorXd dq = chain.transpose() * gram.ldlt().solve(twist);
      for (int i = 0; i < nr; ++i) {
        out(k, revolute_[i]) = dq[i];
      }
    }
    return out;
  }

  struct IkResult {
    bool ok = false;
    Eigen::VectorXd q;
    double err_m = 0.0;
    double err_rad = 0.0;
  };

  IkResult solve_ik(const Eigen::Matrix4d& target, const Eigen::VectorXd& q_seed,
                    int iterations, double damping, double tol_m, double tol_rad,
                    double margin_rad) const {
    const int nr = static_cast<int>(revolute_.size());
    check_joint_count(q_seed.size());
    Eigen::VectorXd q = q_seed;
    for (int i = 0; i < nr; ++i) {
      const int j = revolute_[i];
      q[j] = std::clamp(q[j], lower_[j] + margin_rad, upper_[j] - margin_rad);
    }
    const Eigen::Vector3d tp = target.block<3, 1>(0, 3);
    const Eigen::Matrix3d tr = target.block<3, 3>(0, 0);
    pinocchio::Data data(model_);
    Eigen::VectorXd q_full = pinocchio::neutral(model_);
    Eigen::Vector3d pos;
    Eigen::Matrix3d rot;
    Eigen::MatrixXd jac(6, n_);
    Eigen::MatrixXd chain(6, nr);
    const double d2 = damping * damping;
    double err_m = 0.0;
    double err_rad = 0.0;
    for (int it = 0; it < iterations; ++it) {
      evaluate_into(data, q_full, q, pos, rot, jac);
      const Eigen::Vector3d ep = tp - pos;
      const Eigen::Matrix3d r_rel = tr * rot.transpose();
      const Eigen::AngleAxisd aa(r_rel);
      const Eigen::Vector3d er = aa.axis() * aa.angle();
      err_m = ep.norm();
      err_rad = er.norm();
      if (err_m < tol_m && err_rad < tol_rad) {
        return {true, q, err_m, err_rad};
      }
      Eigen::Matrix<double, 6, 1> err;
      err.head<3>() = ep;
      err.tail<3>() = er;
      for (int i = 0; i < nr; ++i) {
        chain.col(i) = jac.col(revolute_[i]);
      }
      Eigen::Matrix<double, 6, 6> gram = chain * chain.transpose();
      gram.diagonal().array() += d2;
      const Eigen::VectorXd step = chain.transpose() * gram.ldlt().solve(err);
      for (int i = 0; i < nr; ++i) {
        const int j = revolute_[i];
        q[j] = std::clamp(q[j] + step[i], lower_[j] + 0.5 * margin_rad, upper_[j] - 0.5 * margin_rad);
      }
    }
    return {false, q, err_m, err_rad};
  }

 private:
  void check_joint_count(Eigen::Index count) const {
    if (count != n_) {
      throw std::invalid_argument("expected one value per joint");
    }
  }

  Eigen::Matrix4d frame_pose(const Eigen::VectorXd& q, pinocchio::FrameIndex fid) const {
    check_joint_count(q.size());
    pinocchio::Data data(model_);
    Eigen::VectorXd q_full = pinocchio::neutral(model_);
    for (int i = 0; i < n_; ++i) {
      q_full[iq_[i]] = q[i];
    }
    pinocchio::forwardKinematics(model_, data, q_full);
    const auto& placement = pinocchio::updateFramePlacement(model_, data, fid);
    Eigen::Matrix4d out = Eigen::Matrix4d::Identity();
    if (r_bw_eye_) {
      out.block<3, 3>(0, 0) = placement.rotation();
      out.block<3, 1>(0, 3) = placement.translation() + p_bw_;
    } else {
      out.block<3, 3>(0, 0) = r_bw_ * placement.rotation();
      out.block<3, 1>(0, 3) = r_bw_ * placement.translation() + p_bw_;
    }
    return out;
  }

  static Eigen::Matrix3d load_rot(const double* rot_data, int k) noexcept {
    Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> m(rot_data + static_cast<std::size_t>(k) * 9);
    return m;
  }

  ClikTrackOutput track_once(const Eigen::VectorXd& q0,
                             const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& p,
                             const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& v,
                             const double* rot_data,
                             int n_samples,
                             double period_s,
                             double damping,
                             double kp,
                             double ko,
                             double margin,
                             bool guard_posture,
                             bool free_yaw) const {
    ClikTrackOutput out;
    for (int j = 0; j < n_; ++j) {
      if (!std::isfinite(q0[j])) {
        out.status = 1;
        out.error_sample = 0;
        out.error_joint = j;
        return out;
      }
    }

    const Eigen::VectorXd lower = (lower_.array() + margin).cwiseMin(q0.array());
    const Eigen::VectorXd upper = (upper_.array() - margin).cwiseMax(q0.array());
    const int nr = static_cast<int>(revolute_.size());
    Eigen::VectorXd lo_r(nr), hi_r(nr);
    for (int i = 0; i < nr; ++i) {
      lo_r[i] = lower[revolute_[i]];
      hi_r[i] = upper[revolute_[i]];
    }

    const ClikSolveHelper solve(free_yaw ? 5 : 6, damping, lo_r, hi_r, margin, period_s,
                                has_posture_, posture_target_r_, posture_pull_r_, posture_max_rad_s_);

    out.q.resize(n_samples, n_);
    out.qd.resize(n_samples, n_);
    out.tip.resize(n_samples, 3);
    out.model_error_m.resize(n_samples);
    out.orientation_error_rad.resize(n_samples);

    pinocchio::Data data(model_);
    Eigen::VectorXd q_full = pinocchio::neutral(model_);
    Eigen::VectorXd q = q0;
    Eigen::VectorXd qr(nr);
    Eigen::Vector3d pos;
    Eigen::Matrix3d rot;
    Eigen::MatrixXd jac(6, n_);
    Eigen::MatrixXd jac_r(6, nr);
    Eigen::MatrixXd jac5(5, nr);
    Eigen::VectorXd twist6(6);
    Eigen::VectorXd twist5(5);
    evaluate_into(data, q_full, q, pos, rot, jac);

    for (int k = 0; k < n_samples; ++k) {
      for (int i = 0; i < nr; ++i) {
        jac_r.col(i) = jac.col(revolute_[i]);
        qr[i] = q[revolute_[i]];
      }
      const Eigen::Matrix3d rot_k = load_rot(rot_data, k);
      const Eigen::Vector3d p_k = p.row(k).transpose();
      const Eigen::Vector3d v_k = v.row(k).transpose();

      Eigen::VectorXd vel_r;
      if (!free_yaw) {
        twist6.head<3>() = v_k + kp * (p_k - pos);
        twist6.tail<3>() = ko * orientation_error_vec(rot, rot_k);
        if (k + 1 < n_samples) twist6.tail<3>() += orientation_error_vec(rot_k, load_rot(rot_data, k + 1)) / period_s;
        vel_r = solve.chain(jac_r, twist6, qr, guard_posture);
      } else {
        jac5.topRows<3>() = jac_r.topRows<3>();
        jac5.bottomRows<2>() = rot.leftCols<2>().transpose() * jac_r.bottomRows<3>();
        twist5.head<3>() = v_k + kp * (p_k - pos);
        const Eigen::Vector3d z_k = rot_k.col(2);
        Eigen::Vector2d off_xy = Eigen::Vector2d::Zero();
        if (k + 1 < n_samples) {
          off_xy = tilt_ff_xy(rot, z_k, load_rot(rot_data, k + 1).col(2), period_s);
        }
        twist5.tail<2>() = off_xy + ko * tilt_error_xy(rot, z_k);
        vel_r = solve.chain(jac5, twist5, qr, guard_posture);
      }

      Eigen::VectorXd vel_full = Eigen::VectorXd::Zero(n_);
      for (int i = 0; i < nr; ++i) {
        vel_full[revolute_[i]] = vel_r[i];
      }
      q += period_s * vel_full;

      if (!out.accept(q, lower, upper, k)) return out;

      evaluate_into(data, q_full, q, pos, rot, jac);
      out.q.row(k) = q.transpose();
      out.qd.row(k) = vel_full.transpose();
      out.tip.row(k) = pos.transpose();
      out.model_error_m[k] = (p_k - pos).norm();
      if (free_yaw) {
        out.orientation_error_rad[k] = tilt_angle_rad(rot, rot_k.col(2));
      } else {
        out.orientation_error_rad[k] = orientation_error_vec(rot, rot_k).norm();
      }
    }
    return out;
  }

  pinocchio::Model model_;
  int n_ = 0;
  std::vector<std::string> joint_names_;
  std::vector<int> iq_;
  std::vector<int> iv_;
  std::vector<int> revolute_;
  pinocchio::FrameIndex tcp_ = 0;
  pinocchio::FrameIndex base_ = 0;
  Eigen::VectorXd lower_;
  Eigen::VectorXd upper_;
  Eigen::Matrix3d r_bw_ = Eigen::Matrix3d::Identity();
  Eigen::Vector3d p_bw_ = Eigen::Vector3d::Zero();
  bool r_bw_eye_ = true;

  bool has_posture_ = false;
  Eigen::VectorXd posture_target_r_;
  Eigen::VectorXd posture_pull_r_;
  double posture_max_rad_s_ = 0.0;
};

}  // namespace tatbot_motion
