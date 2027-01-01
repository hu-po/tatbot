#pragma once

#include <Eigen/Dense>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>

namespace tatbot_motion {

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

struct PostureConflict {};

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
          throw PostureConflict{};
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
  double guarded_lower = 0., guarded_upper = 0.;
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> q;
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> qd;
  Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor> tip;
  Eigen::VectorXd model_error_m;
  Eigen::VectorXd orientation_error_rad;

  // A non-finite joint invalidates the whole tick, even if an earlier joint crossed a limit.
  bool accept(const Eigen::VectorXd& q, const Eigen::VectorXd& lower,
              const Eigen::VectorXd& upper, int sample) {
    for (Eigen::Index j = 0; j < q.size(); ++j) {
      if (!std::isfinite(q[j])) {
        status = 1;
        error_sample = sample;
        error_joint = j;
        return false;
      }
    }
    for (Eigen::Index j = 0; j < q.size(); ++j) {
      if (q[j] < lower[j] || q[j] > upper[j]) {
        status = 2;
        error_sample = sample;
        error_joint = j;
        error_val = q[j];
        guarded_lower = lower[j];
        guarded_upper = upper[j];
        return false;
      }
    }
    return true;
  }
};

}  // namespace tatbot_motion
