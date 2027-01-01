#include "tatbot_motion/surface_chart.hpp"

#include <algorithm>

namespace tatbot_motion {
namespace {

struct Axis {
  double start, delta;
  int count;
  double at(int i) const { return start + i * delta; }

  int seed() const {
    int best = 0;
    for (int i = 1; i < count; ++i)
      if (std::abs(at(i)) < std::abs(at(best))) best = i;
    return std::min(best, count - 2);
  }
};

Axis axis(double low, double high, double step, double margin) {
  if (!std::isfinite(low) || !std::isfinite(high) || low >= high)
    throw std::invalid_argument("expected an increasing finite height field extent");
  const double start = std::min(low, 0.) - margin;
  const double stop = std::max(high, 0.) + margin + step / 2.;
  const double count = std::ceil((stop - start) / step);
  // The recorded print grid used arange. The representable spacing at the
  // first sample matters for tied seeds and for every subsequent triangle.
  const double delta = (start + step) - start;
  if (!(count >= 2 && count <= 100'000 && delta > 0. && std::isfinite(delta)))
    throw std::invalid_argument("height field extent outside chart range");
  return {start, delta, static_cast<int>(count)};
}

}  // namespace

SurfaceChart unfold_chart(const std::array<double, 4>& extent, const RowMatXd& coeffs, double step, double margin) {
  if (!(std::isfinite(step) && step > 0. && std::isfinite(margin) && margin >= 0.))
    throw std::invalid_argument("expected positive chart step and nonnegative margin");
  const auto x = axis(extent[0], extent[2], step, margin);
  const auto y = axis(extent[1], extent[3], step, margin);
  const Eigen::Index count = Eigen::Index(x.count) * y.count;
  // A small record must not expand into an unbounded mesh. Each vertex
  // requires two triangles plus XYZ, UV, gradients and interpolation grids.
  if (count > 4'000'000) throw std::invalid_argument("height field chart is too large");
  if (!coeffs.size() || !coeffs.allFinite()) throw std::invalid_argument("expected finite height coefficients");
  SurfaceChart out{x.start, y.start, step, RowMatXd(y.count, x.count), RowMatXd(y.count, x.count)};
  for (int i = 0; i < y.count; ++i) {
    for (int j = 0; j < x.count; ++j) {
      out.u(i, j) = x.at(j);
      out.v(i, j) = y.at(i);
    }
  }
  if (coeffs.isZero(0.)) return out;
  if (coeffs.rows() < 4 || coeffs.cols() < 4)
    throw std::invalid_argument("a cubic height field needs at least 4x4 coefficients");
  RowMatX3d points(count, 3);
  {
    RowMatX2d xy(count, 2);
    xy.col(0) = Eigen::Map<const Eigen::VectorXd>(out.u.data(), count);
    xy.col(1) = Eigen::Map<const Eigen::VectorXd>(out.v.data(), count);
    points.leftCols<2>() = xy;
    points.col(2) = heightfield_eval_grad(extent, coeffs, xy).first;
  }
  const int si = y.seed(), sj = x.seed();
  RowMatX2d placed(count, 2);
  unfold_grid_impl(points.data(), y.count, x.count, si, sj, placed.data());
  if (!placed.allFinite()) throw std::invalid_argument("could not unfold the height field");
  for (Eigen::Index k = 0; k < count; ++k) {
    out.u.data()[k] = placed(k, 0) + x.at(sj);
    out.v.data()[k] = placed(k, 1) + y.at(si);
  }
  const auto zero = chart_to_chart_impl(out.x0, out.y0, step, out.u, out.v, RowMatX2d::Zero(1, 2));
  out.u.array() -= zero(0, 0);
  out.v.array() -= zero(0, 1);
  return out;
}

}  // namespace tatbot_motion
