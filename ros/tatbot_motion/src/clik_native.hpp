#pragma once

#include <Eigen/Dense>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/parsers/urdf.hpp>

namespace tatbot_motion {

constexpr double kFreeYawRampS = 0.25;

inline Eigen::Vector3d orientation_error_vec(const Eigen::Matrix3d& a, const Eigen::Matrix3d& b) noexcept {
  return Eigen::Vector3d(
      0.5 * ((a(1, 0) * b(2, 0) - a(2, 0) * b(1, 0)) + (a(1, 1) * b(2, 1) - a(2, 1) * b(1, 1)) +
             (a(1, 2) * b(2, 2) - a(2, 2) * b(1, 2))),
      0.5 * ((a(2, 0) * b(0, 0) - a(0, 0) * b(2, 0)) + (a(2, 1) * b(0, 1) - a(0, 1) * b(2, 1)) +
             (a(2, 2) * b(0, 2) - a(0, 2) * b(2, 2))),
      0.5 * ((a(0, 0) * b(1, 0) - a(1, 0) * b(0, 0)) + (a(0, 1) * b(1, 1) - a(1, 1) * b(0, 1)) +
             (a(0, 2) * b(1, 2) - a(1, 2) * b(0, 2))));
}

inline Eigen::Vector2d tilt_error_xy(const Eigen::Matrix3d& r_cur, const Eigen::Vector3d& z_tgt) noexcept {
  return Eigen::Vector2d(-r_cur.col(1).dot(z_tgt), r_cur.col(0).dot(z_tgt));
}

inline double tilt_angle_rad(const Eigen::Matrix3d& r_cur, const Eigen::Vector3d& z_tgt) noexcept {
  return std::atan2(std::hypot(r_cur.col(1).dot(z_tgt), r_cur.col(0).dot(z_tgt)), r_cur.col(2).dot(z_tgt));
}

inline Eigen::Vector2d tilt_ff_xy(const Eigen::Matrix3d& r_cur, const Eigen::Vector3d& z_k,
                                  const Eigen::Vector3d& z_next, double period_s) noexcept {
  const Eigen::Vector3d omega = z_k.cross(z_next) / period_s;
  return r_cur.leftCols<2>().transpose() * omega;
}

struct PostureConflict {
  bool five_dof = false;
};

struct ClikSolveHelper {
  int task_dim = 6;
  double damping2 = 0.0;
  double dt = 0.0025;
  Eigen::VectorXd lower;
  Eigen::VectorXd upper;
  bool has_posture = false;
  Eigen::VectorXd target;
  Eigen::VectorXd pull;
  double self_motion_max = 0.0;
  double band = 0.0;
  Eigen::VectorXd inner_lower;
  Eigen::VectorXd inner_upper;
  Eigen::VectorXd free_lower;
  Eigen::VectorXd free_upper;

  ClikSolveHelper() = default;

  ClikSolveHelper(int dim, double damping, const Eigen::VectorXd& lo, const Eigen::VectorXd& hi,
                  double margin, double period_s, bool posture_enabled,
                  const Eigen::VectorXd& posture_target, const Eigen::VectorXd& posture_pull,
                  double posture_max_rad_s)
      : task_dim(dim), damping2(damping * damping), dt(period_s), lower(lo), upper(hi) {
    if (posture_enabled && lo.size() > dim) {
      has_posture = true;
      target = posture_target;
      pull = posture_pull;
      self_motion_max = posture_max_rad_s;
      band = std::max(margin, dt * posture_max_rad_s);
      inner_lower = lower.array() + band;
      inner_upper = upper.array() - band;
      const double max_step = dt * posture_max_rad_s;
      free_lower = inner_lower.array() + max_step;
      free_upper = inner_upper.array() - max_step;
    }
  }

  static Eigen::VectorXd project(const Eigen::MatrixXd& jac, const Eigen::VectorXd& z,
                                 const Eigen::MatrixXd& jjt) {
    const Eigen::VectorXd rhs = jac * z;
    Eigen::PartialPivLU<Eigen::MatrixXd> lu(jjt);
    const Eigen::VectorXd sol = lu.solve(rhs);
    if (sol.allFinite()) {
      const Eigen::VectorXd res = jjt * sol - rhs;
      if (res.squaredNorm() <= 1e-16 * (rhs.squaredNorm() + 1e-24)) {
        return z - jac.transpose() * sol;
      }
    }
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(jjt, Eigen::ComputeThinU | Eigen::ComputeThinV);
    return z - jac.transpose() * svd.solve(rhs);
  }

  Eigen::VectorXd dls(const Eigen::MatrixXd& jac, const Eigen::VectorXd& twist,
                      const Eigen::MatrixXd& jjt) const {
    Eigen::MatrixXd gram = jjt;
    gram.diagonal().array() += damping2;
    return jac.transpose() * gram.ldlt().solve(twist);
  }

  Eigen::VectorXd guarded_chain(const Eigen::MatrixXd& jac, const Eigen::VectorXd& task,
                                const Eigen::VectorXd& q, const Eigen::VectorXd& z,
                                const Eigen::MatrixXd& jjt) const {
    const Eigen::VectorXd room = (q - lower).cwiseMin(upper - q);
    const Eigen::VectorXd weight = (1.0 - room.array() / band).cwiseMax(0.0).cwiseMin(1.0);
    const double peak = weight.maxCoeff();
    const Eigen::VectorXd next_task = q + dt * task;
    Eigen::VectorXd push = Eigen::VectorXd::Zero(q.size());
    if (task_dim == 5) {
      push = ((inner_lower - next_task).cwiseMax(0.0) - (next_task - inner_upper).cwiseMax(0.0)) / dt;
    }
    if (peak == 0.0 && (push.array() == 0.0).all()) {
      return task;
    }
    Eigen::VectorXd motion = project(jac, weight.cwiseProduct(z) + push, jjt);
    const double speed = motion.norm();
    const double cap = std::max(peak * self_motion_max, push.norm() * 1.5);
    if (speed > cap) {
      motion *= cap / speed;
    }
    const Eigen::VectorXd velocity = task + motion;
    const Eigen::VectorXd next_q = q + dt * velocity;
    if (next_q.allFinite()) {
      const double task_over =
          (lower - next_task).cwiseMax(0.0).maxCoeff() + (next_task - upper).cwiseMax(0.0).maxCoeff();
      const double vel_over =
          (lower - next_q).cwiseMax(0.0).maxCoeff() + (next_q - upper).cwiseMax(0.0).maxCoeff();
      if (vel_over > task_over) {
        return task;
      }
    }
    return velocity;
  }

  Eigen::VectorXd chain(const Eigen::MatrixXd& jac, const Eigen::VectorXd& twist,
                        const Eigen::VectorXd& q, bool guard_posture) const {
    const Eigen::MatrixXd jjt = jac * jac.transpose();
    const Eigen::VectorXd task = dls(jac, twist, jjt);
    if (!has_posture) {
      return task;
    }
    const Eigen::VectorXd z = pull.cwiseProduct(target - q);
    if (guard_posture) {
      return guarded_chain(jac, task, q, z, jjt);
    }
    Eigen::VectorXd motion = project(jac, z, jjt);
    const double fastest = motion.cwiseAbs().maxCoeff();
    if (fastest > self_motion_max) {
      motion *= self_motion_max / fastest;
    }
    const Eigen::VectorXd velocity = task + motion;
    const Eigen::VectorXd task_q = q + dt * task;
    if ((task_q.array() > free_lower.array()).all() && (task_q.array() < free_upper.array()).all()) {
      return velocity;
    }
    const Eigen::VectorXd next_q = q + dt * velocity;
    if (next_q.allFinite()) {
      for (Eigen::Index i = 0; i < next_q.size(); ++i) {
        if ((next_q[i] < inner_lower[i] && velocity[i] < 0.0) ||
            (next_q[i] > inner_upper[i] && velocity[i] > 0.0)) {
          throw PostureConflict{task_dim == 5};
        }
      }
    }
    return velocity;
  }
};

struct ClikTrackOutput {
  int status = 0;  // 0 = ok, 1 = non-finite, 2 = joint limit
  int error_sample = -1;
  int error_joint = -1;
  double error_val = 0.0;
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> q;
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> qd;
  Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor> tip;
  Eigen::VectorXd model_error_m;
  Eigen::VectorXd orientation_error_rad;
};

class NativeKinematics {
 public:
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
      : revolute_(revolute_indices),
        has_posture_(has_posture),
        posture_max_rad_s_(posture_max_rad_s) {
    pinocchio::urdf::buildModelFromXML(urdf_xml, model_);
    n_ = static_cast<int>(joint_names.size());
    iq_.resize(n_);
    iv_.resize(n_);
    for (int i = 0; i < n_; ++i) {
      const auto jid = model_.getJointId(joint_names[i]);
      if (jid >= static_cast<pinocchio::JointIndex>(model_.njoints)) {
        throw std::invalid_argument("URDF lacks joint " + joint_names[i]);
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
                             bool free_yaw,
                             int free_yaw_from) const {
    bool guard6 = false;
    bool guard5 = false;
    while (true) {
      try {
        return track_once(q0, p, v, rot_data, n_samples, period_s, damping, kp, ko, margin,
                          guard6, guard5, free_yaw, free_yaw_from);
      } catch (const PostureConflict& err) {
        if (err.five_dof) {
          guard5 = true;
        } else {
          guard6 = true;
        }
      }
    }
  }

  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> depth_sensitivity(
      const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& q_rows,
      const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& axes,
      double damping) const {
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

  // Returns (converged, q, residual_pos_m, residual_rot_rad)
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
      // Exact axis-angle log(R_tgt * R_now^T)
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

  IkResult solve_ik_5dof(const Eigen::Matrix4d& target, const Eigen::VectorXd& q_seed,
                         const Eigen::VectorXd& posture_target, int iterations, double damping,
                         double tol_m, double tol_rad, double margin_rad, double posture_step) const {
    const int nr = static_cast<int>(revolute_.size());
    Eigen::VectorXd q = q_seed;
    Eigen::VectorXd pt(nr);
    for (int i = 0; i < nr; ++i) {
      const int j = revolute_[i];
      q[j] = std::clamp(q[j], lower_[j] + margin_rad, upper_[j] - margin_rad);
      pt[i] = posture_target[j];
    }
    const Eigen::Vector3d tp = target.block<3, 1>(0, 3);
    const Eigen::Vector3d tz = target.block<3, 1>(0, 2).normalized();
    pinocchio::Data data(model_);
    Eigen::VectorXd q_full = pinocchio::neutral(model_);
    Eigen::Vector3d pos;
    Eigen::Matrix3d rot;
    Eigen::MatrixXd jac(6, n_);
    Eigen::MatrixXd jac_r(6, nr);
    Eigen::MatrixXd jac5(5, nr);
    const double d2 = damping * damping;
    double err_m = 0.0;
    double tilt = 0.0;
    for (int it = 0; it < iterations; ++it) {
      evaluate_into(data, q_full, q, pos, rot, jac);
      const Eigen::Vector3d ep = tp - pos;
      const Eigen::Vector2d et = tilt_error_xy(rot, tz);
      err_m = ep.norm();
      tilt = tilt_angle_rad(rot, tz);
      if (err_m < tol_m && tilt < tol_rad) {
        return {true, q, err_m, tilt};
      }
      for (int i = 0; i < nr; ++i) {
        jac_r.col(i) = jac.col(revolute_[i]);
      }
      jac5.topRows<3>() = jac_r.topRows<3>();
      jac5.bottomRows<2>() = rot.leftCols<2>().transpose() * jac_r.bottomRows<3>();
      Eigen::Matrix<double, 5, 5> jjt = jac5 * jac5.transpose();
      Eigen::Matrix<double, 5, 5> gram = jjt;
      gram.diagonal().array() += d2;
      Eigen::Matrix<double, 5, 1> err5;
      err5.head<3>() = ep;
      err5.tail<2>() = et;
      Eigen::VectorXd step = jac5.transpose() * gram.ldlt().solve(err5);
      if (nr > 5) {
        Eigen::VectorXd qr(nr);
        for (int i = 0; i < nr; ++i) qr[i] = q[revolute_[i]];
        const Eigen::VectorXd z_pull = posture_step * (pt - qr);
        step += ClikSolveHelper::project(jac5, z_pull, jjt);
      }
      for (int i = 0; i < nr; ++i) {
        const int j = revolute_[i];
        q[j] = std::clamp(q[j] + step[i], lower_[j] + 0.5 * margin_rad, upper_[j] - 0.5 * margin_rad);
      }
    }
    return {false, q, err_m, tilt};
  }

 private:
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
                             bool guard6,
                             bool guard5,
                             bool free_yaw,
                             int free_yaw_from) const {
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

    const bool need6 = !(free_yaw && free_yaw_from <= 0);
    ClikSolveHelper solve6;
    if (need6) {
      solve6 = ClikSolveHelper(6, damping, lo_r, hi_r, margin, period_s,
                               has_posture_, posture_target_r_, posture_pull_r_, posture_max_rad_s_);
    }
    ClikSolveHelper solve5;
    if (free_yaw) {
      solve5 = ClikSolveHelper(5, damping, lo_r, hi_r, margin, period_s,
                               has_posture_, posture_target_r_, posture_pull_r_, posture_max_rad_s_);
    }

    out.q.resize(n_samples, n_);
    out.qd.resize(n_samples, n_);
    out.tip.resize(n_samples, 3);
    out.model_error_m.resize(n_samples);
    out.orientation_error_rad.resize(n_samples);

    // Precompute 6-DOF omega_ff
    std::vector<Eigen::Vector3d> omega_ff_6;
    if (need6) {
      omega_ff_6.assign(n_samples, Eigen::Vector3d::Zero());
      for (int k = 0; k + 1 < n_samples; ++k) {
        omega_ff_6[k] = orientation_error_vec(load_rot(rot_data, k), load_rot(rot_data, k + 1)) / period_s;
      }
    }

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

    const int ramp_ticks = (free_yaw_from > 0) ? static_cast<int>(std::ceil(kFreeYawRampS / period_s)) : 0;

    for (int k = 0; k < n_samples; ++k) {
      const bool use_5dof = free_yaw && k >= free_yaw_from;
      for (int i = 0; i < nr; ++i) {
        jac_r.col(i) = jac.col(revolute_[i]);
        qr[i] = q[revolute_[i]];
      }
      const Eigen::Matrix3d rot_k = load_rot(rot_data, k);
      const Eigen::Vector3d p_k = p.row(k).transpose();
      const Eigen::Vector3d v_k = v.row(k).transpose();

      Eigen::VectorXd vel_r;
      if (!use_5dof) {
        twist6.head<3>() = v_k + kp * (p_k - pos);
        twist6.tail<3>() = omega_ff_6[k] + ko * orientation_error_vec(rot, rot_k);
        vel_r = solve6.chain(jac_r, twist6, qr, guard6);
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
        vel_r = solve5.chain(jac5, twist5, qr, guard5);

        const int eased = k - free_yaw_from + 1;
        if (eased < ramp_ticks) {
          twist6.head<3>() = v_k + kp * (p_k - pos);
          twist6.tail<3>() = omega_ff_6[k] + ko * orientation_error_vec(rot, rot_k);
          const Eigen::VectorXd held = solve6.chain(jac_r, twist6, qr, guard6);
          vel_r = held + (static_cast<double>(eased) / static_cast<double>(ramp_ticks)) * (vel_r - held);
        }
      }

      // Apply to revolute joints (matches Python `q += period_s * velocity` where revolute == slice(None) on xArm)
      Eigen::VectorXd vel_full = Eigen::VectorXd::Zero(n_);
      for (int i = 0; i < nr; ++i) {
        vel_full[revolute_[i]] = vel_r[i];
      }
      q += period_s * vel_full;

      for (int j = 0; j < n_; ++j) {
        if (!std::isfinite(q[j])) {
          out.status = 1;
          out.error_sample = k;
          out.error_joint = j;
          return out;
        }
        if (q[j] < lower[j] || q[j] > upper[j]) {
          out.status = 2;
          out.error_sample = k;
          out.error_joint = j;
          out.error_val = q[j];
          return out;
        }
      }

      evaluate_into(data, q_full, q, pos, rot, jac);
      out.q.row(k) = q.transpose();
      out.qd.row(k) = vel_full.transpose();
      out.tip.row(k) = pos.transpose();
      out.model_error_m[k] = (p_k - pos).norm();
      if (use_5dof) {
        out.orientation_error_rad[k] = tilt_angle_rad(rot, rot_k.col(2));
      } else {
        out.orientation_error_rad[k] = orientation_error_vec(rot, rot_k).norm();
      }
    }
    return out;
  }

  pinocchio::Model model_;
  int n_ = 0;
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
