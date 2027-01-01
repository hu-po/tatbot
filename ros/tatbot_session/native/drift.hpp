#pragma once
// Where the sheet went since its set-up: a Kalman filter that follows a drift, leaves jitter alone and doubts a jump until a
// second reading agrees. The skin turns and slides, and the arm's own error leans a little over the page.
#include <cmath>
#include <optional>
#include <utility>
#include <vector>
#include <Eigen/Dense>

namespace tatbot::native {
class Drift {
 public:
  struct Reading {                                    // what one wrist picture says of one point of the page
    double time;
    Eigen::Vector2d point, residual;                  // page metres; the point as printed on the sheet, less the point
    double rms_m;
    int stickers;
    bool moving;                                      // the arm drew
    std::optional<double> yaw;                        // the sheet's, when enough stickers say it
  };

  explicit Drift(double stroke_stop_m) : stroke_stop_m_(stroke_stop_m) {
    State sd;
    sd << 1e-4, 1e-4, 0.015, 0.010, 0.010, 0.2, 0.2, 0.2, 0.2;
    P_ = sd.cwiseAbs2().asDiagonal();
  }

  // Where a point of the design lies now: the place whose picture would say that this point is under it.
  Eigen::Vector2d carried(const Eigen::Vector2d& point) const {
    Eigen::Vector2d at = point;
    for (int i = 0; i < 4; ++i) at = point - said(at).first;
    return at;
  }

  bool add(const Reading& r) {                        // false: it does not fit, and waits for another that agrees with it
    if (r.time > time_) {
      State per_minute;
      per_minute << 0.002, 0.002, 0.02, 2e-4, 2e-4, 0.004, 0.004, 0.004, 0.004;
      if (std::isfinite(time_)) P_ += Square(per_minute.cwiseAbs2().asDiagonal()) * ((r.time - time_) / 60.0);
      time_ = r.time;
    }
    const double stopped = sq(6e-4) + sq(2.8 * r.rms_m) / std::max(r.stickers, 1), moving = r.moving ? sq(kMoving) : 0.0;
    auto [expected, jac] = said(r.point);
    Eigen::Vector2d y = r.residual - expected;
    const Eigen::Matrix2d still = jac * P_ * jac.transpose() + stopped * Eigen::Matrix2d::Identity();
    const bool vague = r.stickers < 2 || r.rms_m > 0.0014;
    // While it draws a picture is trusted to millimetres only, but not with a jump past what stops the stroke.
    const bool sharp = r.moving && !vague && y.norm() > stroke_stop_m_ && still.selfadjointView<Eigen::Lower>().eigenvalues()[1] < sq(kMoving);
    const bool odd = nis(y, sharp ? still : Eigen::Matrix2d(still + moving * Eigen::Matrix2d::Identity())) > 7.0;
    if (odd && vague) return false;

    const auto pulled = pull(y, still);
    const Held one{r, y, stopped};
    if (odd && !pulled) {
      if (!held_ || (r.point - held_->reading.point).norm() < 0.003 || !rigid(*held_, one)) {
        if (!held_ || (r.point - held_->reading.point).norm() >= 0.003) held_ = one;
        return false;
      }
      turn(r.yaw ? r.yaw : held_->reading.yaw);
      open(y.cwiseAbs2().sum() * Eigen::Vector2d::Ones());
      for (const Held* each : {&std::as_const(*held_), &one}) learn(*each, each->variance);
    } else {
      turn(r.yaw);
      if (pulled) open(pulled->cwiseAbs2());
      learn(one, stopped + (pulled ? 0.0 : moving));
    }
    held_.reset();
    return true;
  }

 private:
  using State = Eigen::Matrix<double, 9, 1>;          // the sheet: dx, dy, yaw. The arm: an offset, and its slope over the page
  using Square = Eigen::Matrix<double, 9, 9>;
  struct Held { Reading reading; Eigen::Vector2d off; double variance; };
  static constexpr double kMoving = 0.003, kTurned = 0.08;
  static double sq(double x) { return x * x; }
  static double nis(const Eigen::Vector2d& y, const Eigen::Matrix2d& cov) { return y.dot(cov.ldlt().solve(y)); }
  // One rigid move keeps the distance between two points.
  static bool rigid(const Held& a, const Held& b) {
    const Eigen::Vector2d apart = b.reading.point - a.reading.point;
    return std::abs((apart + b.off - a.off).norm() - apart.norm()) < 0.0015;
  }

  // What a picture at `u` should say, and how that changes with the state.
  std::pair<Eigen::Vector2d, Eigen::Matrix<double, 2, 9>> said(const Eigen::Vector2d& u) const {
    const Eigen::Matrix2d back = Eigen::Rotation2Dd(-x_[2]).toRotationMatrix();
    Eigen::Matrix2d slope, turned;
    slope << x_[5], x_[6], x_[7], x_[8];   // arm-model: not joints
    turned << back.col(1), -back.col(0);              // d back / d yaw
    const Eigen::Vector2d w = u + x_.segment<2>(3) + slope * u - x_.head<2>();
    Eigen::Matrix<double, 2, 9> jac;
    jac << -back, -(turned * w), back, back.col(0) * u.transpose(), back.col(1) * u.transpose();
    return {back * w - u, jac};
  }
  void learn(const Eigen::Vector2d& y, const Eigen::Matrix<double, 2, 9>& jac, double variance) {
    const Eigen::Matrix2d noise = variance * Eigen::Matrix2d::Identity();
    const Eigen::Matrix<double, 9, 2> gain = (jac * P_ * jac.transpose() + noise).ldlt().solve(jac * P_).transpose();
    const Square keep = Square::Identity() - gain * jac;
    x_ += gain * y;
    P_ = (keep * P_ * keep.transpose() + gain * noise * gain.transpose()).eval();
  }
  void learn(const Held& one, double variance) {
    const auto [expected, jac] = said(one.reading.point);
    learn(one.reading.residual - expected, jac, variance);
  }
  void turn(const std::optional<double>& yaw) {       // a big one at once: the points alone would take it for a slide
    const double off = yaw ? std::remainder(*yaw - x_[2], 2.0 * M_PI) : 0.0;
    if (std::abs(off) <= kTurned) return;
    P_(2, 2) += sq(off);
    const State gain = P_.col(2) / (P_(2, 2) + sq(0.03));
    x_ += gain * off;
    P_ -= (gain * P_.row(2)).eval();
  }
  void open(const Eigen::Vector2d& moved) {           // it was moved: the sheet's place is learnt anew
    P_.diagonal().head<2>() += moved.cwiseMax(sq(0.003));
    P_(2, 2) += sq(0.05);
  }
  // Four readings in a row that say the same, against what is believed.
  std::optional<Eigen::Vector2d> pull(const Eigen::Vector2d& y, const Eigen::Matrix2d& cov) {
    recent_.emplace_back(y, cov);
    if (recent_.size() > 4) recent_.erase(recent_.begin());
    if (recent_.size() < 4) return std::nullopt;
    Eigen::Vector2d mean = Eigen::Vector2d::Zero();
    Eigen::Matrix2d spread = Eigen::Matrix2d::Zero();
    for (const auto& [off, each] : recent_) mean += off / 4.0, spread += each / 16.0;
    if (nis(mean, spread) <= 13.8) return std::nullopt;
    for (const auto& [off, each] : recent_) if (nis(off - mean, each) > 13.8) return std::nullopt;
    recent_.clear();
    return mean;
  }

  double stroke_stop_m_, time_ = -INFINITY;
  State x_ = State::Zero();
  Square P_;
  std::optional<Held> held_;
  std::vector<std::pair<Eigen::Vector2d, Eigen::Matrix2d>> recent_;
};
}  // namespace tatbot::native
