#include "tatbot_motion/stroke_geometry.hpp"

#include <algorithm>
#include <cmath>

namespace tatbot_motion {
namespace {

double address(double at, const Eigen::VectorXd& source, const Eigen::VectorXd& target) {
  if (std::isnan(at)) return at;
  at = std::clamp(at, source[0], source[source.size() - 1]);
  const auto right = std::lower_bound(source.data(), source.data() + source.size(), at) - source.data();
  if (right == source.size()) return target[right - 1];
  if (!right || at == source[right]) return target[right];
  const double fraction = (at - source[right - 1]) / (source[right] - source[right - 1]);
  return target[right - 1] + fraction * (target[right] - target[right - 1]);
}

double closing(const RowMatX2d& points) {
  const double length = (points.row(0) - points.bottomRows<1>()).norm();
  return length > 1e-9 ? length : 0.;
}

void print_path(const StrokeDesign& d, StrokeGeometry& out) {
  const auto n = d.uv.rows();
  if (!n || !d.uv.allFinite()) throw std::invalid_argument("expected a nonempty stroke of finite UV points");
  if (d.original && (d.original->rows() != n || !d.original->allFinite()))
    throw std::invalid_argument("expected a design address per corrected point");
  const bool close = d.closed && closing(d.uv) > 0.;
  out.xy.resize(n + close, 2);
  out.xy.topRows(n) = d.uv;
  out.lift.setZero(n + close);
  if (d.deposition) {
    const auto& dep = *d.deposition;
    if (dep.size() != 1 && dep.size() != n) throw std::invalid_argument("expected a deposition per point");
    for (Eigen::Index i = 0; i < n; ++i)
      out.lift[i] = d.fade_m * (1. - std::clamp(dep[dep.size() == 1 ? 0 : i], 0., 1.));
  }
  if (close) {
    out.xy.row(n) = d.uv.row(0);
    out.lift[n] = out.lift[0];
  }
  const auto corrected = arc_lengths(out.xy);
  out.point_arc = d.original ? arc_lengths(*d.original) : corrected.head(n).eval();
  out.page = corrected;
  if (d.original) {
    out.page.head(n) = out.point_arc;
    if (close) out.page[n] = out.point_arc[n - 1] + closing(*d.original);
  }
  if (d.blend_m > 0. && out.xy.rows() > 2) {
    auto [points, source] = blend_corners_impl(out.xy, d.blend_m);
    out.xy = std::move(points);
    out.lift = interp_vertices(source, corrected, out.lift);
    out.page = d.original ? interp_vertices(source, corrected, out.page) : std::move(source);
  }
}

void lift_curve(const StrokeDesign& d, const Eigen::Matrix4d& base, const StrokeSurface& s, StrokeGeometry& out) {
  auto vertices = subdivide_curved(out.xy, out.lift, out.page, d.step_m);
  out.page = std::move(vertices.address);
  const auto& uv = vertices.xy;
  const auto xy = chart_to_plane_impl(s.x0, s.y0, s.step, s.u, s.v, uv);
  if (!xy.allFinite()) throw std::invalid_argument("expected finite chart coordinates");
  const auto [z, gradient] = heightfield_eval_grad(s.extent, s.coeffs, xy);
  const auto rot = base.topLeftCorner<3, 3>();
  RowMatX3d skin(uv.rows(), 3);
  out.normals.resize(uv.rows(), 3);
  for (Eigen::Index i = 0; i < uv.rows(); ++i) {
    skin.row(i) = (rot * Eigen::Vector3d(xy(i, 0), xy(i, 1), z[i]) + base.topRightCorner<3, 1>()).transpose();
    const Eigen::Vector3d normal(-gradient(i, 0), -gradient(i, 1), 1.);
    out.normals.row(i) = (rot * normal.normalized()).transpose();
  }
  // Smooth on the full path at normal height, then offset along the pen's own axis.
  const Eigen::VectorXd height = vertices.lift.array() + d.height_m;
  out.poly = skin.array() + out.normals.array().colwise() * height.array();
  const auto arc = arc_lengths(out.poly);
  out.axes = pen_lean_axes_impl(out.normals, rot.col(2), &arc, d.lean_deg, d.smooth_m);
  for (Eigen::Index i = 0; i < uv.rows(); ++i) {
    const auto axis = out.axes->row(i);
    out.poly.row(i) = skin.row(i) + (height[i] / axis.dot(out.normals.row(i))) * axis;
  }
}

void resume(const StrokeDesign& d, StrokeGeometry& out) {
  out.start_arc = d.from_arc_m;
  if (out.axes || d.original || d.blend_m != 0. || !(out.lift.array() == out.lift[0]).all()) {
    auto& lifted = out.lifted.emplace(arc_lengths(out.poly));
    if (d.closed && d.original) {
      const double end = out.point_arc.tail<1>()[0] + closing(*d.original);
      const auto n = out.page.size();
      if (end > out.page[n - 1]) {
        // Tracking collapsed the closing chord. Its original end still maps to the final TCP.
        out.page.conservativeResize(n + 1);
        out.page[n] = end;
        lifted.conservativeResize(n + 1);
        lifted[n] = lifted[n - 1];
      }
    }
    out.start_arc = address(d.from_arc_m, out.page, lifted);
  }
  if (out.start_arc <= 0. || out.poly.rows() == 1) return;
  RowMatX3d trimmed = trim_polyline(out.poly, out.start_arc);
  if (out.axes) {
    auto cut = [&](RowMatX3d& vectors) {
      RowMatX3d result(trimmed.rows(), 3);
      result.topRows<1>() = directions_along(out.poly, vectors, Eigen::VectorXd::Constant(1, out.start_arc));
      result.bottomRows(trimmed.rows() - 1) = vectors.bottomRows(trimmed.rows() - 1);
      vectors = std::move(result);
    };
    cut(out.normals);
    cut(*out.axes);
  }
  out.poly = std::move(trimmed);
}

}  // namespace

std::pair<Eigen::Index, Eigen::VectorXd> stroke_progress(Eigen::VectorXd arc, const Eigen::VectorXd& lifted,
                                                        const Eigen::VectorXd& page, double reapproach_m) {
  if (!lifted.size() || lifted.size() != page.size()) throw std::invalid_argument("invalid stroke arc map");
  const double threshold = lifted[lifted.size() - 1] - reapproach_m;
  Eigen::Index finish = arc.size();
  for (Eigen::Index i = 0; i < arc.size(); ++i) {
    if (!std::isfinite(arc[i])) continue;
    if (finish == arc.size() && arc[i] >= threshold) finish = i;
    arc[i] = address(arc[i], lifted, page);
  }
  return {finish, std::move(arc)};
}

StrokeGeometry prepare_stroke(const StrokeDesign& d, const Eigen::Matrix4d& base,
                              const Eigen::Matrix3d& reference, const StrokeSurface* surface) {
  StrokeGeometry out;
  print_path(d, out);
  if (surface) {
    lift_curve(d, base, *surface, out);
  } else {
    out.poly.resize(out.xy.rows(), 3);
    for (Eigen::Index i = 0; i < out.xy.rows(); ++i) {
      const Eigen::Vector4d local(out.xy(i, 0), out.xy(i, 1), d.height_m + out.lift[i], 1.);
      out.poly.row(i) = (base.topRows<3>() * local).transpose();
    }
    out.normals = base.block<3, 1>(0, 2).transpose();
  }
  resume(d, out);
  const Eigen::Vector3d axis = (out.axes ? *out.axes : out.normals).row(0).transpose();
  out.rotation = Eigen::Quaterniond::FromTwoVectors(reference.col(2), -axis).toRotationMatrix() * reference;
  return out;
}

}  // namespace tatbot_motion
