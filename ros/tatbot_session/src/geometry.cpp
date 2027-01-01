#include "tatbot_session/geometry.hpp"
#include "tatbot_motion/least_squares.hpp"
#include "tatbot_motion/median.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tatbot_session {

std::pair<Eigen::Vector3d, double> fit_plane(const Eigen::MatrixX3d& points,
                                             const Eigen::Vector3d& normal_hint) {
  if (points.rows() < 3) {
    throw std::invalid_argument("a plane needs three touches");
  }
  if (!points.allFinite() || !normal_hint.allFinite()) {
    throw std::invalid_argument("plane inputs must be finite");
  }
  const Eigen::Vector3d centroid = points.colwise().mean().transpose();
  const Eigen::MatrixX3d centered = points.rowwise() - centroid.transpose();
  Eigen::JacobiSVD<Eigen::MatrixX3d> svd(centered, Eigen::ComputeFullV);
  const Eigen::Vector3d spread = svd.singularValues() / std::sqrt(static_cast<double>(points.rows()));
  const Eigen::Matrix3d V = svd.matrixV();
  Eigen::Vector3d normal = V.col(2);
  constexpr double line_width_m = 0.001;
  if (spread(1) < line_width_m) {
    const Eigen::Vector3d along = (spread(0) >= line_width_m) ? Eigen::Vector3d(V.col(0))
                                                             : Eigen::Vector3d::Zero();
    normal = normal_hint - normal_hint.dot(along) * along;
  }
  if (normal.norm() <= 1e-12) {
    throw std::invalid_argument("degenerate plane normal");
  }
  if (normal.dot(normal_hint) < 0.0) {
    normal = -normal;
  }
  normal.normalize();
  return {normal, -normal.dot(centroid)};
}

Eigen::Matrix4d touched_page(const Eigen::Matrix4d& camera,
                             const Eigen::Vector3d& normal, double d) {
  const Eigen::Vector3d n = normal.normalized();
  const Eigen::Vector3d cam_t = camera.topRightCorner<3, 1>();
  const Eigen::Vector3d origin = cam_t - (n.dot(cam_t) + d) * n;
  Eigen::Vector3d x = camera.topLeftCorner<3, 3>().col(0);
  x -= x.dot(n) * n;
  x.normalize();
  Eigen::Matrix4d out = Eigen::Matrix4d::Identity();
  out.topLeftCorner<3, 3>().col(0) = x;
  out.topLeftCorner<3, 3>().col(1) = n.cross(x);
  out.topLeftCorner<3, 3>().col(2) = n;
  out.topRightCorner<3, 1>() = origin;
  return out;
}

Eigen::Matrix4d tool_down_pose(const Eigen::Matrix4d& base_from_page,
                               const Eigen::Vector2d& xy, double height_m,
                               const Eigen::Matrix4d& current_base_from_tcp) {
  const Eigen::Vector3d z = -base_from_page.topLeftCorner<3, 3>().col(2);
  const Eigen::Vector3d cur_x = current_base_from_tcp.topLeftCorner<3, 3>().col(0);
  Eigen::Vector3d x = cur_x - cur_x.dot(z) * z;
  if (x.norm() < 1e-6) {
    x = base_from_page.topLeftCorner<3, 3>().col(0);
  }
  x.normalize();
  Eigen::Matrix4d out = Eigen::Matrix4d::Identity();
  out.topLeftCorner<3, 3>().col(0) = x;
  out.topLeftCorner<3, 3>().col(1) = z.cross(x);
  out.topLeftCorner<3, 3>().col(2) = z;
  const Eigen::Vector4d local(xy.x(), xy.y(), height_m, 1.0);
  out.topRightCorner<3, 1>() = (base_from_page * local).head<3>();
  return out;
}

std::optional<double> first_contact(const Eigen::VectorXd& heights, const Eigen::VectorXd& forces, double give_n_m) {
  constexpr double window_m = 0.005, air_from_m = 0.0025, rise_n = 0.6, stiffness_lo = 800.0, stiffness_hi = 3000.0;
  constexpr int min_samples = 10;
  const Eigen::Index n_in = heights.size();
  if (n_in != forces.size()) {
    throw std::invalid_argument("contact requires paired samples");
  }
  std::vector<double> h_ok, f_ok;
  h_ok.reserve(static_cast<std::size_t>(n_in));
  f_ok.reserve(static_cast<std::size_t>(n_in));
  for (Eigen::Index i = 0; i < n_in; ++i) {
    if (std::isfinite(heights(i)) && std::isfinite(forces(i))) {
      h_ok.push_back(heights(i));
      f_ok.push_back(forces(i));
    }
  }
  if (h_ok.size() / 2 < static_cast<std::size_t>(min_samples)) {
    return std::nullopt;
  }
  const double h_last = h_ok.back();
  std::size_t start_idx = 0;
  for (std::size_t i = 0; i < h_ok.size(); ++i) {
    if (h_ok[i] > h_last + window_m) {
      start_idx = i + 1;
    }
  }
  if (start_idx >= h_ok.size()) {
    return std::nullopt;
  }
  const std::size_t n = h_ok.size() - start_idx;
  std::vector<double> air_f;
  for (std::size_t i = start_idx; i < h_ok.size(); ++i) {
    if (h_ok[i] > h_last + air_from_m) {
      air_f.push_back(f_ok[i]);
    }
  }
  if (static_cast<int>(air_f.size()) < min_samples) {
    return std::nullopt;
  }
  const double base = tatbot_motion::median_or_zero(std::move(air_f));
  const std::size_t tail_k = std::min<std::size_t>(5, n);
  double tail_sum = 0.0;
  for (std::size_t i = h_ok.size() - tail_k; i < h_ok.size(); ++i) {
    tail_sum += f_ok[i];
  }
  const double rise = tail_sum / static_cast<double>(tail_k) - base;

  std::size_t ramp_start = start_idx;
  for (std::size_t i = start_idx; i < h_ok.size(); ++i) {
    if (f_ok[i] <= base + rise_n) {
      ramp_start = i + 1;
    }
  }
  const int ramp_n = static_cast<int>(h_ok.size() - ramp_start);
  if (ramp_n >= min_samples) {
    Eigen::MatrixXd ramp = Eigen::MatrixXd::Ones(ramp_n, 2);
    ramp.col(0) = Eigen::Map<const Eigen::VectorXd>(h_ok.data() + ramp_start, ramp_n);
    const Eigen::Vector2d line = tatbot_motion::least_squares(ramp, Eigen::Map<const Eigen::VectorXd>(f_ok.data() + ramp_start, ramp_n));
    const double k = -line[0], intercept = line[1];
    if (k >= stiffness_lo && k <= stiffness_hi) {
      return (intercept - base) / k - h_last;
    }
  }
  if (rise <= 0.0) {
    return std::nullopt;
  }
  return rise / give_n_m;
}

double disagree_heights(const std::vector<double>& heights_m, double fallback_spread_m) {
  if (heights_m.size() < 5) {
    return fallback_spread_m;
  }
  auto sorted = heights_m;
  std::sort(sorted.begin(), sorted.end(), [](double a, double b) {
    const bool na = std::isnan(a);
    const bool nb = std::isnan(b);
    if (na != nb) return !na;
    if (na) return false;
    return a < b;
  });
  const std::size_t cut = std::max<std::size_t>(1, sorted.size() / 4);
  return sorted[sorted.size() - 1 - cut] - sorted[cut];
}

std::optional<std::pair<Eigen::Vector3d, double>> patch_local_plane(
    const Eigen::MatrixX3d& patch, double radius_m) {
  const Eigen::Index n = patch.rows();
  if (n < 20) {
    return std::nullopt;
  }
  std::vector<double> xs(static_cast<std::size_t>(n));
  std::vector<double> ys(static_cast<std::size_t>(n));
  for (Eigen::Index i = 0; i < n; ++i) {
    xs[static_cast<std::size_t>(i)] = patch(i, 0);
    ys[static_cast<std::size_t>(i)] = patch(i, 1);
  }
  const double mx = tatbot_motion::median_or_zero(std::move(xs));
  const double my = tatbot_motion::median_or_zero(std::move(ys));
  std::vector<Eigen::Index> near_idx;
  near_idx.reserve(static_cast<std::size_t>(n));
  for (Eigen::Index i = 0; i < n; ++i) {
    if (std::hypot(patch(i, 0) - mx, patch(i, 1) - my) < radius_m) {
      near_idx.push_back(i);
    }
  }
  const bool use_all = near_idx.size() < 20;
  const Eigen::Index m = use_all ? n : static_cast<Eigen::Index>(near_idx.size());
  Eigen::MatrixXd A(m, 3);
  Eigen::VectorXd z(m);
  for (Eigen::Index i = 0; i < m; ++i) {
    const Eigen::Index src = use_all ? i : near_idx[static_cast<std::size_t>(i)];
    A(i, 0) = patch(src, 0);
    A(i, 1) = patch(src, 1);
    A(i, 2) = 1.0;
    z(i) = patch(src, 2);
  }
  const Eigen::Vector3d coef = tatbot_motion::least_squares(A, z);
  Eigen::Vector3d normal(-coef(0), -coef(1), 1.0);
  normal.normalize();
  const double rms = std::sqrt((A * coef - z).squaredNorm() / static_cast<double>(m));
  return std::make_pair(normal, rms);
}

}  // namespace tatbot_session
