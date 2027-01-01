#include "tatbot_session/gauge.hpp"
#include "tatbot_motion/least_squares.hpp"
#include "tatbot_motion/median.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tatbot_session {

std::optional<IrlsPlaneResult> fit_plane_irls(const Eigen::MatrixX3d& q) {
  const Eigen::Index n_pts = q.rows();
  if (n_pts < 3 || !q.allFinite()) {
    return std::nullopt;
  }
  std::vector<uint8_t> keep(static_cast<std::size_t>(n_pts), 1);
  Eigen::Vector3d c = Eigen::Vector3d::Zero();
  Eigen::Vector3d n(0.0, 0.0, 1.0);
  Eigen::VectorXd r = Eigen::VectorXd::Zero(n_pts);

  for (int iter = 0; iter < 4; ++iter) {
    int count = 0;
    for (uint8_t k : keep) count += (k != 0 ? 1 : 0);
    if (count < 3) {
      return std::nullopt;
    }
    Eigen::MatrixX3d sub(count, 3);
    int idx = 0;
    for (Eigen::Index i = 0; i < n_pts; ++i) {
      if (keep[static_cast<std::size_t>(i)]) {
        sub.row(idx++) = q.row(i);
      }
    }
    c = sub.colwise().mean().transpose();
    const Eigen::MatrixX3d centered = sub.rowwise() - c.transpose();
    Eigen::JacobiSVD<Eigen::MatrixX3d> svd(centered, Eigen::ComputeFullV);
    n = svd.matrixV().col(2);
    r = (q.rowwise() - c.transpose()) * n;

    std::vector<double> r_kept;
    r_kept.reserve(static_cast<std::size_t>(count));
    for (Eigen::Index i = 0; i < n_pts; ++i) {
      if (keep[static_cast<std::size_t>(i)]) {
        r_kept.push_back(r(i));
      }
    }
    const auto [mid, mad] = tatbot_motion::median_and_mad_inplace(r_kept);
    const double thresh = std::max(0.0008, 3.0 * mad);
    for (Eigen::Index i = 0; i < n_pts; ++i) {
      keep[static_cast<std::size_t>(i)] = (std::abs(r(i) - mid) < thresh) ? 1 : 0;
    }
  }

  int final_count = 0;
  for (uint8_t k : keep) final_count += (k != 0 ? 1 : 0);
  if (final_count < 3) {
    return std::nullopt;
  }
  if (n.dot(c) > 0.0) {
    n = -n;
  }
  return IrlsPlaneResult{c, n, r, std::move(keep)};
}

void pool_depth_u16(const uint16_t* frames,
                    int n_frames,
                    std::size_t n_pixels,
                    double need,
                    uint16_t* out) {
  if (n_frames < 1 || !std::isfinite(need)) {
    throw std::invalid_argument("pool_depth_u16 requires at least one frame and finite need");
  }
  if (n_pixels == 0) return;
  if (frames == nullptr || out == nullptr) {
    throw std::invalid_argument("pool_depth_u16 buffers must not be null");
  }
  const double inv_n = static_cast<double>(n_frames);
  std::vector<uint16_t> heap_buf;
  uint16_t stack_buf[32];
  uint16_t* buf = stack_buf;
  if (n_frames > 32) {
    heap_buf.resize(static_cast<std::size_t>(n_frames));
    buf = heap_buf.data();
  }
  for (std::size_t i = 0; i < n_pixels; ++i) {
    int cnt = 0;
    for (int f = 0; f < n_frames; ++f) {
      const uint16_t v = frames[static_cast<std::size_t>(f) * n_pixels + i];
      if (v != 0) {
        buf[cnt++] = v;
      }
    }
    if (cnt == 0 || (static_cast<double>(cnt) / inv_n) < need) {
      out[i] = 0;
      continue;
    }
    std::sort(buf, buf + cnt);
    const float avg = (static_cast<float>(buf[(cnt - 1) / 2]) + static_cast<float>(buf[cnt / 2])) / 2.0f;
    out[i] = static_cast<uint16_t>(std::nearbyint(avg));
  }
}

std::optional<CurvedQuadricResult> fit_quadric_curved(
    const Eigen::MatrixX3d& paper,
    const Eigen::Vector3d& c,
    const Eigen::Vector3d& n,
    const Eigen::Vector3d& tip,
    double min_points,
    double core_m,
    const std::optional<Eigen::Vector3d>& axis_cam,
    double ring_m,
    double min_axis_cos,
    double max_quad_turn_cos,
    double max_k0_m) {
  if (!c.allFinite() || !n.allFinite() || !tip.allFinite() ||
      !(std::isfinite(min_points) && min_points >= 0.0 && std::isfinite(core_m) && core_m >= 0.0 &&
        std::isfinite(ring_m) && ring_m > 0.0)) {
    throw std::invalid_argument("invalid fit_quadric_curved inputs");
  }
  if (axis_cam.has_value() && std::abs(n.dot(*axis_cam)) < min_axis_cos) {
    return std::nullopt;
  }
  const Eigen::Vector3d foot = tip - (tip - c).dot(n) * n;
  const Eigen::Vector3d ref = (std::abs(n(1)) < 0.9) ? Eigen::Vector3d(0.0, 1.0, 0.0)
                                                     : Eigen::Vector3d(1.0, 0.0, 0.0);
  const Eigen::Vector3d x = n.cross(ref).normalized();
  const Eigen::Vector3d y = n.cross(x);

  const Eigen::Index n_in = paper.rows();
  std::vector<Eigen::Index> use_idx;
  std::vector<double> a_vec, b_vec, w_vec, r_vec;
  use_idx.reserve(static_cast<std::size_t>(n_in));
  a_vec.reserve(static_cast<std::size_t>(n_in));
  b_vec.reserve(static_cast<std::size_t>(n_in));
  w_vec.reserve(static_cast<std::size_t>(n_in));
  r_vec.reserve(static_cast<std::size_t>(n_in));

  for (Eigen::Index i = 0; i < n_in; ++i) {
    const Eigen::Vector3d d = paper.row(i).transpose() - foot;
    const double a = d.dot(x);
    const double b = d.dot(y);
    const double w = d.dot(n);
    const double rab = std::hypot(a, b);
    if (rab > core_m && std::abs(w) < 0.010) {
      use_idx.push_back(i);
      a_vec.push_back(a);
      b_vec.push_back(b);
      w_vec.push_back(w);
      r_vec.push_back(rab);
    }
  }
  const std::size_t m = use_idx.size();
  if (static_cast<double>(m) < min_points) {
    return std::nullopt;
  }

  Eigen::Matrix<double, Eigen::Dynamic, 6> design(static_cast<Eigen::Index>(m), 6);
  Eigen::VectorXd w_all(static_cast<Eigen::Index>(m));
  Eigen::VectorXd sqrt_w(static_cast<Eigen::Index>(m));
  std::vector<uint8_t> inner(m, 0);
  int inner_count = 0;
  for (std::size_t i = 0; i < m; ++i) {
    const double a = a_vec[i];
    const double b = b_vec[i];
    const Eigen::Index row = static_cast<Eigen::Index>(i);
    design(row, 0) = 1.0;
    design(row, 1) = a;
    design(row, 2) = b;
    design(row, 3) = a * a;
    design(row, 4) = a * b;
    design(row, 5) = b * b;
    w_all(row) = w_vec[i];
    const double t = (r_vec[i] - core_m) / ring_m;
    sqrt_w(row) = 1.0 / std::sqrt(1.0 + t * t);
    if (r_vec[i] < core_m + ring_m) {
      inner[i] = 1;
      ++inner_count;
    }
  }

  const int min_inner = std::max(6, static_cast<int>(std::nearbyint(0.10 * min_points)));
  if (inner_count < min_inner) {
    return std::nullopt;
  }
  const bool use_inner_seed =
      inner_count >= std::max(50, static_cast<int>(std::nearbyint(0.25 * min_points)));

  std::vector<double> seed_w;
  seed_w.reserve(m);
  for (std::size_t i = 0; i < m; ++i) {
    if (!use_inner_seed || inner[i]) seed_w.push_back(w_vec[i]);
  }
  const double med_seed = tatbot_motion::median_or_zero(std::move(seed_w));
  std::vector<uint8_t> keep(m, 0);
  int keep_count = 0;
  for (std::size_t i = 0; i < m; ++i) {
    if ((!use_inner_seed || inner[i]) && std::abs(w_vec[i] - med_seed) < 0.004) {
      keep[i] = 1;
      ++keep_count;
    }
  }
  if (keep_count < 6) {
    const double med_all = tatbot_motion::median_or_zero(w_vec);
    keep_count = 0;
    for (std::size_t i = 0; i < m; ++i) {
      keep[i] = (std::abs(w_vec[i] - med_all) < 0.004) ? 1 : 0;
      keep_count += keep[i];
    }
  }

  Eigen::Matrix<double, 6, 1> k = Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::VectorXd resid = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(m));
  for (int iter = 0; iter < 6; ++iter) {
    if (keep_count < 6) {
      return std::nullopt;
    }
    Eigen::MatrixXd A(keep_count, 6);
    Eigen::VectorXd rhs(keep_count);
    Eigen::Index row = 0;
    for (std::size_t i = 0; i < m; ++i) {
      if (keep[i]) {
        const Eigen::Index src = static_cast<Eigen::Index>(i);
        const double sw = sqrt_w(src);
        A.row(row) = design.row(src) * sw;
        rhs(row) = w_all(src) * sw;
        ++row;
      }
    }
    k = tatbot_motion::least_squares(A, rhs);
    resid = w_all - design * k;

    int keep_inner_count = 0;
    for (std::size_t i = 0; i < m; ++i) {
      if (keep[i] && inner[i]) ++keep_inner_count;
    }
    const bool use_inner_mad = (keep_inner_count >= 30);
    std::vector<double> abs_r;
    abs_r.reserve(static_cast<std::size_t>(use_inner_mad ? keep_inner_count : keep_count));
    for (std::size_t i = 0; i < m; ++i) {
      if (keep[i] && (!use_inner_mad || inner[i])) {
        abs_r.push_back(std::abs(resid(static_cast<Eigen::Index>(i))));
      }
    }
    const double thresh = std::max(0.0008, 3.0 * 1.4826 * tatbot_motion::median_or_zero(std::move(abs_r)));
    keep_count = 0;
    for (std::size_t i = 0; i < m; ++i) {
      keep[i] = (std::abs(resid(static_cast<Eigen::Index>(i))) < thresh) ? 1 : 0;
      keep_count += keep[i];
    }
  }

  int final_inner = 0;
  for (std::size_t i = 0; i < m; ++i) {
    if (keep[i] && inner[i]) ++final_inner;
  }
  const double k0_limit = std::max(max_k0_m, 0.6 * core_m);
  if (keep_count < 2 || final_inner < min_inner || !std::isfinite(k(0)) || std::abs(k(0)) > k0_limit) {
    return std::nullopt;
  }
  Eigen::Vector3d normal = n - k(1) * x - k(2) * y;
  const double norm_len = normal.norm();
  if (!(std::isfinite(norm_len) && norm_len > 1e-12)) {
    return std::nullopt;
  }
  normal /= norm_len;
  if (std::abs(normal.dot(n)) < max_quad_turn_cos) {
    return std::nullopt;
  }

  // Exact population std (ddof=0) of kept residuals + gather kept points.
  double r_sum = 0.0;
  Eigen::MatrixX3d out_pts(keep_count, 3);
  Eigen::Index dst = 0;
  for (std::size_t i = 0; i < m; ++i) {
    if (keep[i]) {
      r_sum += resid(static_cast<Eigen::Index>(i));
      out_pts.row(dst++) = paper.row(use_idx[i]);
    }
  }
  const double r_mean = r_sum / static_cast<double>(keep_count);
  double sq_sum = 0.0;
  for (std::size_t i = 0; i < m; ++i) {
    if (keep[i]) {
      const double dr = resid(static_cast<Eigen::Index>(i)) - r_mean;
      sq_sum += dr * dr;
    }
  }
  const double rms = std::sqrt(sq_sum / static_cast<double>(keep_count));
  return CurvedQuadricResult{foot + k(0) * n, normal, rms, std::move(out_pts)};
}

Eigen::MatrixX3d ring_filter(const Eigen::MatrixX3d& patch,
                             const Eigen::Vector3d& c,
                             const Eigen::Vector3d& n,
                             double inner_m,
                             double outer_m) {
  const Eigen::Index m = patch.rows();
  if (m == 0) {
    return Eigen::MatrixX3d(0, 3);
  }
  std::vector<Eigen::Index> kept;
  kept.reserve(static_cast<std::size_t>(m));
  for (Eigen::Index i = 0; i < m; ++i) {
    const Eigen::Vector3d d = patch.row(i).transpose() - c;
    const Eigen::Vector3d lat = d - d.dot(n) * n;
    const double r = lat.norm();
    if (r > inner_m && r < outer_m) {
      kept.push_back(i);
    }
  }
  Eigen::MatrixX3d out(static_cast<Eigen::Index>(kept.size()), 3);
  for (std::size_t k = 0; k < kept.size(); ++k) {
    out.row(static_cast<Eigen::Index>(k)) = patch.row(kept[k]);
  }
  return out;
}

NeedleMasksResult gauge_needle_masks(const Eigen::MatrixX3d& pc,
                                     const Eigen::Vector3d& cone_end,
                                     const Eigen::Vector3d& tip_cam,
                                     const Eigen::Vector3d& axis_cam,
                                     double body_radius_m,
                                     double axis_m,
                                     double cone_lo_m,
                                     double cone_hi_m,
                                     double pen_near_m) {
  const Eigen::Index n = pc.rows();
  NeedleMasksResult out;
  out.pen.assign(static_cast<std::size_t>(n), 0);
  out.body.assign(static_cast<std::size_t>(n), 0);
  const double body_r2 = body_radius_m * body_radius_m;
  const double axis_r2 = axis_m * axis_m;
  constexpr double kNozzleWideR2 = 0.006 * 0.006;

  for (Eigen::Index i = 0; i < n; ++i) {
    const Eigen::Vector3d p = pc.row(i).transpose();
    const Eigen::Vector3d d = p - cone_end;
    const double s = d.dot(axis_cam);
    const double off2 = std::max(d.squaredNorm() - s * s, 0.0);

    const Eigen::Vector3d dt = p - tip_cam;
    const double st = dt.dot(axis_cam);
    const double ot2 = std::max(dt.squaredNorm() - st * st, 0.0);
    const bool nozzle = (ot2 < axis_r2 && st < 0.0) || (ot2 < kNozzleWideR2 && st < -0.003);
    const bool body = (off2 < body_r2 && s < 0.001) || nozzle;
    const bool pen = (off2 < axis_r2) && (s > cone_lo_m) && (s < cone_hi_m) && (p.z() < pen_near_m);

    out.body[static_cast<std::size_t>(i)] = body ? 1 : 0;
    out.pen[static_cast<std::size_t>(i)] = pen ? 1 : 0;
  }
  return out;
}

}  // namespace tatbot_session
