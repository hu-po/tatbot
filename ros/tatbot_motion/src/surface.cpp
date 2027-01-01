#include "tatbot_motion/surface_native.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <boost/math/special_functions/cardinal_b_spline.hpp>
#include <unsupported/Eigen/KroneckerProduct>

namespace tatbot_motion {

namespace {

std::pair<double, double> knot_steps(const std::array<double, 4>& extent, int rows, int cols) {
  if (rows < 4 || cols < 4) {
    throw std::invalid_argument("a cubic height field needs at least 4x4 coefficients");
  }
  if (rows > std::numeric_limits<int>::max() / cols) {
    throw std::invalid_argument("height field indices exceed integer range");
  }
  const int ny = rows - 3;
  const int nx = cols - 3;
  const double step_x = (extent[2] - extent[0]) / static_cast<double>(nx);
  const double step_y = (extent[3] - extent[1]) / static_cast<double>(ny);
  if (!(step_x > 0.0 && step_y > 0.0 && std::isfinite(step_x) && std::isfinite(step_y))) {
    throw std::invalid_argument("height field extent must be positive and finite");
  }
  return {step_x, step_y};
}

// The four cubic B-splines that reach a point `t` of the way through its cell, and their slopes.
inline void eval_bspline_1d(double t, double b[4], double db[4]) {
  for (int k = 0; k < 4; ++k) {
    b[k] = boost::math::cardinal_b_spline<3>(t + 1.0 - k);
    db[k] = boost::math::cardinal_b_spline_prime<3>(t + 1.0 - k);
  }
}

inline void eval_point(const std::array<double, 4>& extent, const RowMatXd& coeffs,
                       double x, double y, double& h_out, double& gx_out, double& gy_out) {
  // A cubic patch needs four coefficients per axis. A zero grid with no
  // complete patch still represents the page plane.
  if (coeffs.rows() < 4 || coeffs.cols() < 4) {
    if (coeffs.size() == 0 || !coeffs.isZero(0.0)) {
      throw std::invalid_argument("a cubic height field needs at least 4x4 coefficients");
    }
    h_out = gx_out = gy_out = 0.0;
    return;
  }
  const int ny = static_cast<int>(coeffs.rows()) - 3;
  const int nx = static_cast<int>(coeffs.cols()) - 3;
  const double step_x = (extent[2] - extent[0]) / static_cast<double>(nx);
  const double step_y = (extent[3] - extent[1]) / static_cast<double>(ny);
  if (!(step_x > 0.0 && step_y > 0.0 && std::isfinite(step_x) && std::isfinite(step_y))) {
    throw std::invalid_argument("height field extent must be positive and finite");
  }
  if (!std::isfinite(x) || !std::isfinite(y)) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    h_out = gx_out = gy_out = nan;
    return;
  }
  const double in_x = std::clamp(x, extent[0], extent[2]);
  const double in_y = std::clamp(y, extent[1], extent[3]);
  const double at_x = (in_x - extent[0]) / step_x;
  const double at_y = (in_y - extent[1]) / step_y;
  const int ix = std::min(std::max(0, static_cast<int>(std::floor(at_x))), nx - 1);
  const int iy = std::min(std::max(0, static_cast<int>(std::floor(at_y))), ny - 1);
  double bx[4], dx[4], by[4], dy[4];
  eval_bspline_1d(at_x - static_cast<double>(ix), bx, dx);
  eval_bspline_1d(at_y - static_cast<double>(iy), by, dy);

  double h_in = 0.0;
  double gx = 0.0;
  double gy = 0.0;
  const double inv_sx = 1.0 / step_x;
  const double inv_sy = 1.0 / step_y;
  for (int a = 0; a < 4; ++a) {
    const double by_a = by[a];
    const double dy_a = dy[a] * inv_sy;
    for (int b = 0; b < 4; ++b) {
      const double c = coeffs(iy + a, ix + b);
      h_in += c * by_a * bx[b];
      gx += c * by_a * dx[b] * inv_sx;
      gy += c * dy_a * bx[b];
    }
  }
  h_out = h_in + (x - in_x) * gx + (y - in_y) * gy;
  gx_out = gx;
  gy_out = gy;
}

Eigen::Vector2d nearest_grid_point(const std::array<double, 4>& extent, const RowMatXd& coeffs,
                                   const Eigen::Vector3d& local) {
  const double x0 = extent[0], y0 = extent[1], x1 = extent[2], y1 = extent[3];
  const double raw_nx = std::ceil((x1 - x0) / kChartStepM);
  const double raw_ny = std::ceil((y1 - y0) / kChartStepM);
  if (!(std::isfinite(x0) && std::isfinite(y0) && std::isfinite(x1) && std::isfinite(y1) &&
        raw_nx >= 0.0 && raw_nx <= 100'000.0 && raw_ny >= 0.0 && raw_ny <= 100'000.0)) {
    throw std::invalid_argument("height field extent outside chart range");
  }
  const int nx = std::max(2, static_cast<int>(raw_nx) + 1);
  const int ny = std::max(2, static_cast<int>(raw_ny) + 1);
  const double step_x = (x1 - x0) / static_cast<double>(nx - 1);
  const double step_y = (y1 - y0) / static_cast<double>(ny - 1);
  double best_d2 = std::numeric_limits<double>::infinity();
  Eigen::Vector2d best(x0, y0);
  for (int iy = 0; iy < ny; ++iy) {
    const double y = (iy == ny - 1) ? y1 : (y0 + step_y * static_cast<double>(iy));
    for (int ix = 0; ix < nx; ++ix) {
      const double x = (ix == nx - 1) ? x1 : (x0 + step_x * static_cast<double>(ix));
      double h = 0.0, gx = 0.0, gy = 0.0;
      eval_point(extent, coeffs, x, y, h, gx, gy);
      const double dx = x - local[0];
      const double dy = y - local[1];
      const double dz = h - local[2];
      const double d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best_d2) {
        best_d2 = d2;
        best = Eigen::Vector2d(x, y);
      }
    }
  }
  return best;
}

}  // namespace

std::pair<Eigen::VectorXd, RowMatX2d> heightfield_eval_grad(
    const std::array<double, 4>& extent,
    const RowMatXd& coeffs,
    const RowMatX2d& xy) {
  const Eigen::Index n = xy.rows();
  Eigen::VectorXd h(n);
  RowMatX2d g(n, 2);
  for (Eigen::Index i = 0; i < n; ++i) {
    double hi = 0.0, gxi = 0.0, gyi = 0.0;
    eval_point(extent, coeffs, xy(i, 0), xy(i, 1), hi, gxi, gyi);
    h[i] = hi;
    g(i, 0) = gxi;
    g(i, 1) = gyi;
  }
  return {h, g};
}

namespace {

Eigen::MatrixXd diff_gram_1d(int n, int order) {
  Eigen::MatrixXd gram = Eigen::MatrixXd::Zero(n, n);
  if (order == 1) {
    for (int i = 0; i + 1 < n; ++i) {
      gram(i, i) += 1.0;
      gram(i, i + 1) -= 1.0;
      gram(i + 1, i) -= 1.0;
      gram(i + 1, i + 1) += 1.0;
    }
  } else if (order == 2) {
    for (int i = 0; i + 2 < n; ++i) {
      constexpr double c[3] = {1.0, -2.0, 1.0};
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          gram(i + a, i + b) += c[a] * c[b];
        }
      }
    }
  }
  return gram;
}

}  // namespace

std::pair<RowMatXi, RowMatXd> heightfield_rows_impl(
    const std::array<double, 4>& extent,
    int rows,
    int cols,
    const RowMatX2d& xy) {
  const auto [step_x, step_y] = knot_steps(extent, rows, cols);
  if (!xy.allFinite()) throw std::invalid_argument("height field sample points must be finite");
  const int nx = cols - 3, ny = rows - 3;
  const Eigen::Index n = xy.rows();
  RowMatXi col_idx(n, 16);
  RowMatXd wts(n, 16);
  for (Eigen::Index i = 0; i < n; ++i) {
    const double x = xy(i, 0);
    const double y = xy(i, 1);
    const double in_x = std::clamp(x, extent[0], extent[2]);
    const double in_y = std::clamp(y, extent[1], extent[3]);
    const double at_x = (in_x - extent[0]) / step_x;
    const double at_y = (in_y - extent[1]) / step_y;
    const int ix = std::min(std::max(0, static_cast<int>(std::floor(at_x))), nx - 1);
    const int iy = std::min(std::max(0, static_cast<int>(std::floor(at_y))), ny - 1);
    double bx[4], dx[4], by[4], dy[4];
    eval_bspline_1d(at_x - static_cast<double>(ix), bx, dx);
    eval_bspline_1d(at_y - static_cast<double>(iy), by, dy);
    const double past_x = x - in_x;
    const double past_y = y - in_y;
    int k = 0;
    for (int a = 0; a < 4; ++a) {
      const int base_row = (iy + a) * cols;
      const double by_a = by[a];
      const double dy_a = dy[a] / step_y;
      for (int b = 0; b < 4; ++b) {
        col_idx(i, k) = base_row + (ix + b);
        const double along_x = by_a * dx[b] / step_x;
        const double along_y = dy_a * bx[b];
        wts(i, k) = by_a * bx[b] + past_x * along_x + past_y * along_y;
        ++k;
      }
    }
  }
  return {col_idx, wts};
}

RowMatXd heightfield_bending_impl(
    const std::array<double, 4>& extent,
    int rows,
    int cols) {
  const auto [step_x, step_y] = knot_steps(extent, rows, cols);
  const Eigen::MatrixXd d1_r = diff_gram_1d(rows, 1);
  const Eigen::MatrixXd d2_r = diff_gram_1d(rows, 2);
  const Eigen::MatrixXd d1_c = diff_gram_1d(cols, 1);
  const Eigen::MatrixXd d2_c = diff_gram_1d(cols, 2);

  const double sx2 = step_x * step_x, sy2 = step_y * step_y;
  const auto by_column = Eigen::MatrixXd::Identity(rows, rows), by_row = Eigen::MatrixXd::Identity(cols, cols);
  RowMatXd bend = Eigen::kroneckerProduct(by_column, d2_c) / (sx2 * sx2);
  bend += Eigen::kroneckerProduct(d1_r, d1_c) * (2.0 / (sx2 * sy2));
  bend += Eigen::kroneckerProduct(d2_r, by_row) / (sy2 * sy2);
  return bend;
}

RowMatX2d chart_to_chart_impl(double x0, double y0, double step,
                              const RowMatXd& u_grid, const RowMatXd& v_grid,
                              const RowMatX2d& xy) {
  if (u_grid.rows() < 2 || u_grid.cols() < 2 ||
      u_grid.rows() != v_grid.rows() || u_grid.cols() != v_grid.cols()) {
    throw std::invalid_argument("chart grids must match and be at least 2x2");
  }
  if (!(std::isfinite(x0) && std::isfinite(y0) && std::isfinite(step) && step > 0.0)) {
    throw std::invalid_argument("chart origin and step must be finite with positive step");
  }
  const Eigen::Index n = xy.rows();
  const double max_fx = static_cast<double>(u_grid.cols()) - 1.000001;
  const double max_fy = static_cast<double>(u_grid.rows()) - 1.000001;
  RowMatX2d out(n, 2);
  for (Eigen::Index i = 0; i < n; ++i) {
    const double x = xy(i, 0);
    const double y = xy(i, 1);
    if (!std::isfinite(x) || !std::isfinite(y)) {
      const double nan = std::numeric_limits<double>::quiet_NaN();
      out(i, 0) = nan;
      out(i, 1) = nan;
      continue;
    }
    const double fx = std::clamp((x - x0) / step, 0.0, max_fx);
    const double fy = std::clamp((y - y0) / step, 0.0, max_fy);
    const int ix = static_cast<int>(fx);
    const int iy = static_cast<int>(fy);
    const double ax = fx - static_cast<double>(ix);
    const double ay = fy - static_cast<double>(iy);
    const double w00 = (1.0 - ax) * (1.0 - ay);
    const double w01 = ax * (1.0 - ay);
    const double w10 = (1.0 - ax) * ay;
    const double w11 = ax * ay;
    const double bu = w00 * u_grid(iy, ix) + w01 * u_grid(iy, ix + 1) +
                      w10 * u_grid(iy + 1, ix) + w11 * u_grid(iy + 1, ix + 1);
    const double bv = w00 * v_grid(iy, ix) + w01 * v_grid(iy, ix + 1) +
                      w10 * v_grid(iy + 1, ix) + w11 * v_grid(iy + 1, ix + 1);
    const double cx = x0 + fx * step;
    const double cy = y0 + fy * step;
    out(i, 0) = bu + x - cx;
    out(i, 1) = bv + y - cy;
  }
  return out;
}

RowMatX2d chart_to_plane_impl(double x0, double y0, double step,
                              const RowMatXd& u_grid, const RowMatXd& v_grid,
                              const RowMatX2d& uv, int iterations) {
  RowMatX2d xy = uv;
  for (int it = 0; it < iterations; ++it) {
    xy += uv - chart_to_chart_impl(x0, y0, step, u_grid, v_grid, xy);
  }
  return xy;
}

SurfaceFeetResult surface_feet_impl(const std::array<double, 4>& extent,
                                    const RowMatXd& coeffs,
                                    bool flat,
                                    const RowMatX3d& local_pts) {
  const Eigen::Index n = local_pts.rows();
  SurfaceFeetResult res;
  res.xy.resize(n, 2);
  res.gaps.resize(n);
  res.normals.resize(n, 3);
  if (n == 0) return res;

  if (flat && local_pts.allFinite()) {
    res.xy = local_pts.leftCols<2>();
    res.gaps = local_pts.col(2);
    res.normals.col(0).setZero();
    res.normals.col(1).setZero();
    res.normals.col(2).setOnes();
    return res;
  }

  const double x0 = extent[0], y0 = extent[1], x1 = extent[2], y1 = extent[3];
  const double lo_x = x0 - kChartMarginM, lo_y = y0 - kChartMarginM;
  const double hi_x = x1 + kChartMarginM, hi_y = y1 + kChartMarginM;

  auto in_extent = [&](double x, double y) -> bool {
    return x0 <= x && x <= x1 && y0 <= y && y <= y1;
  };
  auto within_chart = [&](double x, double y) -> bool {
    return lo_x <= x && x <= hi_x && lo_y <= y && y <= hi_y;
  };

  for (Eigen::Index i = 0; i < n; ++i) {
    const double lx = local_pts(i, 0);
    const double ly = local_pts(i, 1);
    const double lz = local_pts(i, 2);
    const bool over = in_extent(lx, ly);
    const bool collar = within_chart(lx, ly) && !over;
    double x = lx;
    double y = ly;
    bool settled = false;
    bool left_chart = false;
    bool going = true;

    for (int it = 0; it < kFootIterations && going; ++it) {
      double h = 0.0, gx = 0.0, gy = 0.0;
      eval_point(extent, coeffs, x, y, h, gx, gy);
      const double inv_n = 1.0 / std::sqrt(gx * gx + gy * gy + 1.0);
      const double nx = -gx * inv_n;
      const double ny = -gy * inv_n;
      const double nz = std::max(inv_n, 1e-6);
      const double step_x = lx - (lz - h) * nx / nz;
      const double step_y = ly - (lz - h) * ny / nz;
      const double moved = std::hypot(step_x - x, step_y - y);
      x = step_x;
      y = step_y;
      settled = moved < kFootTolM;
      if (!within_chart(x, y)) left_chart = true;
      if (settled || !std::isfinite(moved) || (over && left_chart)) {
        going = false;
      }
    }

    const bool outside = !in_extent(x, y);
    const bool runaway = (over && outside) || (collar && !settled && (left_chart || outside));
    if (!std::isfinite(x) || !std::isfinite(y) || runaway) {
      const Eigen::Vector2d near = nearest_grid_point(extent, coeffs, Eigen::Vector3d(lx, ly, lz));
      x = near[0];
      y = near[1];
    }

    double h = 0.0, gx = 0.0, gy = 0.0;
    eval_point(extent, coeffs, x, y, h, gx, gy);
    const double inv_n = 1.0 / std::sqrt(gx * gx + gy * gy + 1.0);
    const double nx = -gx * inv_n;
    const double ny = -gy * inv_n;
    const double nz = inv_n;

    res.xy(i, 0) = x;
    res.xy(i, 1) = y;
    res.normals(i, 0) = nx;
    res.normals(i, 1) = ny;
    res.normals(i, 2) = nz;
    res.gaps[i] = (lx - x) * nx + (ly - y) * ny + (lz - h) * nz;
  }
  return res;
}

}  // namespace tatbot_motion
