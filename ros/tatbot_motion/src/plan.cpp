#include "tatbot_motion/plan_native.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace tatbot_motion {

namespace {

constexpr double kKernelReach = 1.2909944487358056;  // sqrt(5.0 / 3.0)

std::string format_depth_bound_msg(double min_h, double max_depth_m) {
  char buf[256];
  std::snprintf(buf, sizeof(buf),
                "plan-time depth bound: tip reaches %.2f mm below the surface (limit %.2f mm)",
                -min_h * 1e3, max_depth_m * 1e3);
  return std::string(buf);
}

double checked_height(double min_h, double max_depth_m) {
  if (!std::isfinite(min_h)) {
    throw std::invalid_argument("plan-time depth bound requires a finite tip height");
  }
  if (min_h < -max_depth_m - 1e-9) {
    throw DepthBoundError(format_depth_bound_msg(min_h, max_depth_m), min_h, max_depth_m);
  }
  return min_h;
}

enum class Ties { PreserveVertices, LastValue };

template <typename Rows>
Rows vertex_rows(const Eigen::VectorXd& target, const Eigen::VectorXd& source, const Rows& values, Ties ties) {
  const Eigen::Index n = source.size();
  if (!n || values.rows() != n) throw std::invalid_argument("expected one value per source vertex");
  Rows out(target.size(), values.cols());
  Eigen::Index right = 0;
  for (Eigen::Index i = 0; i < target.size(); ++i) {
    const double t = target[i];
    if (std::isnan(t) && n > 1) {
      out.row(i).setConstant(t);
      continue;
    }
    // The flying run-in and run-out clamp many direction queries to the same endpoint.
    if (ties == Ties::LastValue && i && target[i - 1] == t) {
      out.row(i) = out.row(i - 1);
      continue;
    }
    // Subdivision visits in order. Individual address queries can also go backwards.
    if (right && source[right - 1] >= t) {
      right = std::lower_bound(source.data(), source.data() + right, t) - source.data();
    }
    while (right < n && source[right] < t) ++right;
    // A vertical fade has multiple lifts at the same XY. Keep earlier copies in
    // order and use the last source vertex for the final (or only) occurrence.
    auto copy = right;
    while (ties == Ties::PreserveVertices && i + 1 < target.size() && target[i + 1] == t) {
      if (copy == n) throw std::out_of_range("no matching repeated vertex");
      out.row(i++) = values.row(copy++);
    }
    while (right < n && source[right] == t) ++right;
    if (!right || right == n || source[right - 1] == t) {
      out.row(i) = values.row(right ? right - 1 : 0);
    } else {
      const double fraction = (t - source[right - 1]) / (source[right] - source[right - 1]);
      out.row(i) = values.row(right - 1) + fraction * (values.row(right) - values.row(right - 1));
    }
  }
  return out;
}

// Preserve numpy.max's NaN propagation and argmax's first row for a tie.
ErrorPeak error_peak(Eigen::Ref<const Eigen::VectorXd> values) {
  ErrorPeak peak{values[0], 0};
  for (Eigen::Index i = 1; i < values.size(); ++i) {
    if (std::isnan(peak.value)) break;
    if (values[i] > peak.value || std::isnan(values[i])) peak = {values[i], i};
  }
  return peak;
}

}  // namespace

// A piece as short as rounding, as a resume can leave one, points anywhere on a curved page.
Eigen::VectorXd end_tangent(const RowMatXd& poly, bool first) {
  constexpr double kPiece = 1e-6;
  const Eigen::Index n = poly.rows();
  const Eigen::Index d = poly.cols();
  if (first) {
    for (Eigen::Index i = 0; i + 1 < n; ++i) {
      const Eigen::VectorXd seg = (poly.row(i + 1) - poly.row(i)).transpose();
      const double len = seg.norm();
      if (len > kPiece) return seg / len;
    }
  } else {
    for (Eigen::Index i = n - 2; i >= 0; --i) {
      const Eigen::VectorXd seg = (poly.row(i + 1) - poly.row(i)).transpose();
      const double len = seg.norm();
      if (len > kPiece) return seg / len;
    }
  }
  return Eigen::VectorXd::Zero(d);
}

JointSpeedCheck joint_speed_check(Eigen::Ref<const RowMatXd> qd, const std::vector<int>& revolute,
                                  const PenRows& pen, double pen_down_rad_s, double pen_up_rad_s) {
  if (revolute.empty() || !qd.rows()) {
    throw std::invalid_argument("zero-size array to reduction operation maximum which has no identity");
  }
  if (pen.size() != qd.rows()) throw std::invalid_argument("expected one pen state per velocity tick");
  for (const int j : revolute) {
    if (j < 0 || j >= qd.cols()) throw std::invalid_argument("revolute index outside the joint vector");
  }
  JointSpeedCheck result{0., Eigen::VectorXd(qd.rows())};
  for (Eigen::Index i = 0; i < qd.rows(); ++i) {
    double speed = 0.;
    for (const int j : revolute) {
      const double magnitude = std::abs(qd(i, j));
      if (magnitude > speed || std::isnan(magnitude)) speed = magnitude;
    }
    if (speed > result.peak_rad_s || std::isnan(speed)) result.peak_rad_s = speed;
    result.ratios[i] = speed / (pen[i] ? pen_down_rad_s : pen_up_rad_s);
  }
  return result;
}

TrackingCheck tracking_check(Eigen::Ref<const Eigen::VectorXd> model_error_m,
                             Eigen::Ref<const Eigen::VectorXd> orientation_error_rad,
                             double max_error_m, double max_orientation_rad, bool can_retry) {
  if (!model_error_m.size() || !orientation_error_rad.size()) {
    throw std::invalid_argument("zero-size array to reduction operation maximum which has no identity");
  }
  if (model_error_m.size() != orientation_error_rad.size()) {
    throw std::invalid_argument("expected one model and orientation error per control tick");
  }
  TrackingCheck result{error_peak(model_error_m), error_peak(orientation_error_rad), std::nullopt};
  if (!can_retry || (result.tip_m.value <= max_error_m && result.orientation_rad.value <= max_orientation_rad)) {
    return result;
  }
  auto& ratios = result.ratios.emplace(model_error_m.size());
  for (Eigen::Index i = 0; i < ratios.size(); ++i) {
    const double tip = model_error_m[i] / max_error_m;
    const double axis = orientation_error_rad[i] / max_orientation_rad;
    ratios[i] = std::isnan(tip) || tip > axis ? tip : axis;
  }
  return result;
}

std::optional<GroupScales> speed_slowdown(GroupScales scales, SlowdownPeak peak,
                                          std::optional<SlowdownPeak> previous) {
  const double cur = scales.current;
  const double floor = cur * peak.ticks / (0.9 * kMaxTicks);
  if (cur <= floor + 1e-12) return std::nullopt;
  const bool plateau = previous && (peak.ticks <= previous->ticks || peak.ratio >= previous->ratio * 0.99);
  const double proportional = cur * 0.95 / peak.ratio;
  const double next = std::max(floor, plateau ? std::min(proportional, cur * 0.5) : proportional);
  if (next < cur - 1e-12) return GroupScales{next, scales.speed_only * (next / cur)};
  return std::nullopt;
}

std::optional<double> lag_slowdown(GroupScales scales, SlowdownPeak peak, std::optional<SlowdownPeak> previous,
                                   bool pen_down, LagFloors floors) {
  if (peak.ratio <= 1.0) return std::nullopt;
  const double cur = scales.current;
  const double base = pen_down ? std::max(floors.pen_down, scales.speed_only * floors.pen_down_factor)
                               : floors.pen_up;
  const double floor = std::max(base, cur * peak.ticks / (0.9 * kMaxTicks));
  if (cur <= floor + 1e-12) return std::nullopt;
  // A longer group that did not improve tracking is already exhausted.
  if (previous && peak.ticks > previous->ticks && peak.ratio >= previous->ratio * 0.99) {
    return std::nullopt;
  }
  const double step = previous && peak.ticks <= previous->ticks ? cur * 0.5 : cur * 0.90 / peak.ratio;
  const double next = std::max(floor, step);
  if (next < cur - 1e-12) return next;
  return std::nullopt;
}

std::vector<GroupDecision> group_slowdowns(const LegIds& groups, const PenRows& pen, const Eigen::VectorXd& ratio,
                                            const std::vector<GroupRetry>& state, std::optional<LagFloors> floors) {
  if (groups.size() != ratio.size() || groups.size() != pen.size()) {
    throw std::invalid_argument("expected one group, pen state and ratio per control tick");
  }
  std::vector<GroupDecision> decisions(state.size());
  for (Eigen::Index i = 0; i < groups.size(); ++i) {
    const auto id = groups[i];
    if (id < 0 || static_cast<std::size_t>(id) >= state.size()) {
      throw std::invalid_argument("unknown slowdown group ID");
    }
    auto& group = decisions[id];
    auto& peak = group.peak;
    // Like numpy.max, propagate NaN even if a later tick exceeds the cap.
    if (!peak.ticks || std::isnan(ratio[i]) || ratio[i] >= peak.ratio) peak.ratio = ratio[i];
    ++peak.ticks;
    group.pen_down |= pen[i];
  }
  for (std::size_t id = 0; id < state.size(); ++id) {
    auto& group = decisions[id];
    if (!group.peak.ticks) continue;
    const auto& [scales, previous] = state[id];
    if (floors) {
      const auto next = lag_slowdown(scales, group.peak, previous, group.pen_down, *floors);
      if (next) group.update = GroupScales{*next, scales.speed_only};
    } else if (group.peak.ratio > 1.0) {
      group.update = speed_slowdown(scales, group.peak, previous);
    }
  }
  return decisions;
}

MotionRows assemble_legs(const Eigen::Matrix4d& seed, const std::vector<MotionLeg>& legs) {
  if (legs.empty()) throw std::invalid_argument("expected a motion leg");
  const bool has_axis = std::all_of(legs.begin(), legs.end(), [](const MotionLeg& leg) {
    return leg.axis.has_value();
  });
  Eigen::Index rows = 1;
  for (const auto& leg : legs) {
    const auto n = leg.p.rows();
    auto matches = [n](Eigen::Index count) { return count == 1 || count == n; };
    if (leg.rot.rows() != n || !matches(leg.phase.size()) || !matches(leg.group.size()) ||
        (leg.arc && leg.arc->size() != n) || (has_axis && !matches(leg.axis->rows()))) {
      throw std::invalid_argument("motion leg channels have incompatible row counts");
    }
    rows += n;
  }
  if (!legs.front().p.rows()) throw std::invalid_argument("empty first motion leg");

  MotionRows out{RowMatX3d(rows, 3), RotationRows(rows, 9), Eigen::Array<bool, Eigen::Dynamic, 1>(rows),
                 LegIds(rows), LegIds(rows), Eigen::VectorXd(rows), std::nullopt};
  if (has_axis) out.axis.emplace(rows, 3);
  Eigen::Index offset = 1;
  for (const auto& leg : legs) {
    const auto n = leg.p.rows();
    if (!n) continue;
    auto expand = [offset, n](auto& dst, const auto& src) {
      if (src.rows() == 1) dst.middleRows(offset, n).rowwise() = src.row(0);
      else dst.middleRows(offset, n) = src;
    };
    out.p.middleRows(offset, n) = leg.p;
    out.rot.middleRows(offset, n) = leg.rot;
    out.pen.segment(offset, n).setConstant(leg.pen);
    expand(out.phase, leg.phase);
    expand(out.group, leg.group);
    if (leg.arc) out.arc.segment(offset, n) = *leg.arc;
    else out.arc.segment(offset, n).setConstant(std::numeric_limits<double>::quiet_NaN());
    if (has_axis) expand(*out.axis, *leg.axis);
    offset += n;
  }
  // The measured seed is pen-up but takes its metadata from the first planned tick.
  out.p.row(0) = seed.topRightCorner<3, 1>().transpose();
  Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(out.rot.data()) = seed.topLeftCorner<3, 3>();
  out.pen[0] = false;
  out.phase[0] = out.phase[1];
  out.group[0] = out.group[1];
  out.arc[0] = out.arc[1];
  if (has_axis) out.axis->row(0) = out.axis->row(1);
  return out;
}

KnotSamples sample_knots(Eigen::Ref<const Eigen::VectorXd> ticks, Eigen::Ref<const Eigen::VectorXd> times,
                         Eigen::Ref<const RowMatXd> q, Eigen::Ref<const RowMatXd> qd,
                         Eigen::Ref<const RowMatXd> tip, const std::optional<RowMatXd>& axis,
                         const std::optional<RowMatXd>& dq_dh) {
  if (!ticks.size() || !times.size()) throw std::invalid_argument("empty knot sampling grid");
  auto allocate = [&](const auto& channel) {
    if (channel.rows() != ticks.size() || !channel.cols()) {
      throw std::invalid_argument("expected a nonempty channel at each trajectory tick");
    }
    return RowMatXd(times.size(), channel.cols());
  };
  KnotSamples out{allocate(q), allocate(qd), allocate(tip), std::nullopt, std::nullopt};
  if (axis) out.axis = allocate(*axis);
  if (dq_dh) out.dq_dh = allocate(*dq_dh);

  // Both grids increase. Locate each interval once for every joint and Cartesian channel.
  Eigen::Index left = 0;
  for (Eigen::Index i = 0; i < times.size(); ++i) {
    const double t = times[i];
    while (left + 1 < ticks.size() && ticks[left + 1] <= t) ++left;
    auto sample = [&](const auto& src, RowMatXd& dst) {
      if (t <= ticks[left] || left + 1 == ticks.size()) {
        dst.row(i) = src.row(left);
        return;
      }
      const double fraction = (t - ticks[left]) / (ticks[left + 1] - ticks[left]);
      dst.row(i) = src.row(left) + fraction * (src.row(left + 1) - src.row(left));
    };
    sample(q, out.q);
    sample(qd, out.qd);
    sample(tip, out.tip);
    if (axis) sample(*axis, *out.axis);
    if (dq_dh) sample(*dq_dh, *out.dq_dh);
  }
  out.qd.bottomRows(1).setZero();
  return out;
}

SampledTrajectory resample_trajectory(
    Eigen::Ref<const Eigen::VectorXd> ticks, double rate, Eigen::Ref<const RowMatXd> q,
    Eigen::Ref<const RowMatXd> qd, Eigen::Ref<const RowMatXd> tip, Eigen::Ref<const Eigen::VectorXd> arc,
    const LegIds& phase, const std::optional<RowMatXd>& axis, const std::optional<RowMatXd>& dq_dh,
    std::optional<Eigen::Index> finish_knot) {
  const Eigen::Index n = ticks.size();
  if (!n || arc.size() != n || phase.size() != n || (axis && axis->cols() != 3))
    throw std::invalid_argument("expected aligned trajectory ticks, progress, phase and axes");
  const double dt = n > 1 ? ticks[1] - ticks[0] : 1.;
  const double end = ticks[n - 1];
  if (!(rate > 0. && std::isfinite(rate) && dt > 0. && std::isfinite(dt) && end >= 0. && std::isfinite(end)))
    throw std::invalid_argument("expected positive knot rate and valid trajectory clock");
  const double step = 1. / rate;
  const double requested = std::max(std::ceil(end / step), 1.);
  if (!(requested <= std::max<Eigen::Index>(kMaxTicks, n))) throw std::invalid_argument("too many trajectory knots");
  Eigen::Index count = static_cast<Eigen::Index>(requested);
  if (end - (count - 1) * step > 1e-9) ++count;
  SampledTrajectory out;
  out.times.resize(count);
  out.arc.resize(count);
  out.phase.resize(count);
  for (Eigen::Index i = 0; i < count; ++i) {
    out.times[i] = i + 1 == count ? end : i * step;
    const auto j = static_cast<Eigen::Index>(std::min<double>(n - 1, std::nearbyint(out.times[i] / dt)));
    out.arc[i] = arc[j];
    out.phase[i] = phase[j];
  }
  if (finish_knot) {
    if (*finish_knot < 0) throw std::invalid_argument("negative physical finish index");
    const double* first = out.times.data();
    out.finish_knot = *finish_knot >= n ? count : std::lower_bound(first, first + count, ticks[*finish_knot]) - first;
  }
  out.knots = sample_knots(ticks, out.times, q, qd, tip, axis, dq_dh);
  if (out.knots.axis) {
    auto& axes = *out.knots.axis;
    for (Eigen::Index i = 0; i < count; ++i) {
      auto a = axes.row(i);
      a /= std::sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]);
    }
  }
  return out;
}

double check_depth_bound_plane(const RowMatX3d& tip, const Eigen::Matrix4d& base_from_page,
                               double max_depth_m) {
  if (max_depth_m < 0.0) {
    throw std::invalid_argument("max_depth_m must be non-negative");
  }
  const Eigen::Vector3d origin = base_from_page.block<3, 1>(0, 3);
  const Eigen::Vector3d normal = base_from_page.block<3, 1>(0, 2);
  double min_h = std::numeric_limits<double>::infinity();
  for (Eigen::Index i = 0; i < tip.rows(); ++i) {
    const double h = (tip.row(i).transpose() - origin).dot(normal);
    if (!std::isnan(h) && h < min_h) {
      min_h = h;
    }
  }
  return checked_height(min_h, max_depth_m);
}

double check_depth_bound_surface(const RowMatX3d& tip, const Eigen::Matrix4d& base_from_page,
                                 const std::array<double, 4>& extent, const RowMatXd& coeffs,
                                 double max_depth_m) {
  if (max_depth_m < 0.0) {
    throw std::invalid_argument("max_depth_m must be non-negative");
  }
  const Eigen::Matrix3d rot = base_from_page.block<3, 3>(0, 0);
  const Eigen::Vector3d origin = base_from_page.block<3, 1>(0, 3);
  const Eigen::Index n = tip.rows();
  RowMatX2d xy(n, 2);
  Eigen::VectorXd z_page(n);
  // Missing rows must not reach the spline's floating-point to cell-index conversion.
  Eigen::Index used = 0;
  for (Eigen::Index i = 0; i < n; ++i) {
    const Eigen::Vector3d p_page = rot.transpose() * (tip.row(i).transpose() - origin);
    if (p_page.hasNaN()) continue;
    xy.row(used) = p_page.head<2>().transpose();
    z_page[used++] = p_page[2];
  }
  xy.conservativeResize(used, Eigen::NoChange);
  const auto [z_surf, _grad] = heightfield_eval_grad(extent, coeffs, xy);
  double min_h = std::numeric_limits<double>::infinity();
  for (Eigen::Index i = 0; i < used; ++i) {
    const double h = std::isfinite(z_surf[i]) ? (z_page[i] - z_surf[i]) : z_page[i];
    if (!std::isnan(h) && h < min_h) {
      min_h = h;
    }
  }
  return checked_height(min_h, max_depth_m);
}

RowMatX3d directions_along(const RowMatXd& poly, const RowMatX3d& vectors, const Eigen::VectorXd& distances) {
  RowMatX3d rows = vertex_rows(distances, arc_lengths(poly), vectors, Ties::LastValue);
  for (Eigen::Index i = 0; i < rows.rows(); ++i) {
    auto v = rows.row(i);
    v /= std::sqrt(v.x() * v.x() + v.y() * v.y() + v.z() * v.z());
  }
  return rows;
}

Eigen::VectorXd interp_vertices(const Eigen::VectorXd& target, const Eigen::VectorXd& source,
                                const Eigen::VectorXd& values) {
  return vertex_rows(target, source, values, Ties::PreserveVertices);
}

StrokeVertices subdivide_curved(const RowMatX2d& xy, const Eigen::VectorXd& lift,
                                const Eigen::VectorXd& address, double step_m) {
  const auto n = xy.rows();
  if (!n) throw std::out_of_range("cannot subdivide an empty stroke");
  if (lift.size() != n || address.size() != n) {
    throw std::invalid_argument("expected lift and design address for each stroke vertex");
  }
  const auto arc = arc_lengths(xy);
  if (!(step_m > 0.)) throw std::invalid_argument("surface step must be positive");
  const double count = std::ceil(arc[n - 1] / step_m);
  if (!std::isfinite(count) || count >= std::numeric_limits<Eigen::Index>::max() - n) {
    throw std::invalid_argument("invalid surface sampling grid");
  }
  // A grid point on a vertex is that vertex. Kept beside it, by rounding, it leaves a piece that points anywhere on curved
  // skin: the pen nearly stopped there and left the line that way.
  constexpr double kPiece = 1e-6;
  std::vector<double> grid;
  for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(count); ++i) {
    const double at = i * step_m;
    const auto next = std::lower_bound(arc.begin(), arc.end(), at - kPiece);
    if (next == arc.end() || *next > at + kPiece) grid.push_back(at);
  }
  Eigen::VectorXd fine(n + Eigen::Index(grid.size()));
  const auto end = std::set_union(arc.begin(), arc.end(), grid.begin(), grid.end(), fine.begin());
  fine.conservativeResize(end - fine.begin());
  RowMatXd values(n, 4);
  values << xy, lift, address;
  const auto rows = vertex_rows(fine, arc, values, Ties::PreserveVertices);
  return {rows.leftCols<2>(), rows.col(2), rows.col(3)};
}

std::optional<ApproachCorner> blend_approach_corner(const Eigen::Vector3d& previous,
                                                    const Eigen::Vector3d& stand,
                                                    const Eigen::Vector3d& final_point,
                                                    const Eigen::Vector3d& normal, int samples) {
  // Keep the three-term NumPy reduction order at the length and angle boundaries.
  auto dot = [](const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    return a.x() * b.x() + a.y() * b.y() + a.z() * b.z();
  };
  const Eigen::Vector3d in = stand - previous, out = final_point - stand;
  const double d_in = std::sqrt(dot(in, in)), d_out = std::sqrt(dot(out, out));
  if (d_in < 0.004 || d_out < 0.002) return std::nullopt;
  const Eigen::Vector3d direction = in / d_in;
  if (std::abs(dot(direction, normal)) > 0.35) return std::nullopt;

  const double radius = std::min({0.35 * d_in, 0.8 * d_out, 0.005});
  const Eigen::Vector3d entry = stand - radius * direction;
  const Eigen::Vector3d exit = stand + radius * (out / d_out);
  RowMatX3d arc(std::max(samples, 0), 3);
  for (int i = 0; i < samples; ++i) {
    const double u = static_cast<double>(i + 1) / samples, w = 1. - u;
    arc.row(i) = (w * w * entry + 2. * u * w * stand + u * u * exit).transpose();
  }
  return ApproachCorner{entry, std::move(arc), !(radius >= d_out - 1e-6)};
}

std::pair<RowMatX2d, Eigen::VectorXd> blend_corners_impl(const RowMatX2d& points, double radius_m) {
  const Eigen::Index n = points.rows();
  if (n == 0) {
    return {RowMatX2d(0, 2), Eigen::VectorXd(0)};
  }
  if (!points.allFinite() || !(std::isfinite(radius_m) && radius_m >= 0.0)) {
    throw std::invalid_argument("blend_corners requires finite points and nonnegative radius");
  }
  if (n == 1) {
    return {points, Eigen::VectorXd::Zero(1)};
  }
  const RowMatXd pts_dyn = points;
  const auto [arc, turn] = polyline_turn_angles(pts_dyn);
  std::vector<Eigen::Vector2d> out;
  std::vector<double> at;
  out.reserve(static_cast<std::size_t>(n) * 4);
  at.reserve(static_cast<std::size_t>(n) * 4);
  out.push_back(points.row(0).transpose());
  at.push_back(0.0);

  for (Eigen::Index k = 1; k + 1 < n; ++k) {
    const Eigen::Vector2d a = (points.row(k) - points.row(k - 1)).transpose();
    const Eigen::Vector2d b = (points.row(k + 1) - points.row(k)).transpose();
    const double la = a.norm();
    const double lb = b.norm();
    const double theta = turn[k];
    if (!(theta >= kBlendTurnRad) || la <= 0.0 || lb <= 0.0) {
      out.push_back(points.row(k).transpose());
      at.push_back(arc[k]);
      continue;
    }
    const double half = 0.5 * theta;
    const double tan_h = std::tan(half);
    const double reach = std::min({radius_m * tan_h, la / 3.0, lb / 3.0,
                                   radius_m * std::sin(half) / std::max(1.0 - std::cos(half), 1e-12)});
    const double radius = reach / tan_h;
    const Eigen::Vector2d ua = a / la;
    const Eigen::Vector2d ub = b / lb;
    const Eigen::Vector2d start = points.row(k).transpose() - reach * ua;
    const double side = (ua[0] * ub[1] - ua[1] * ub[0] > 0.0) ? 1.0 : -1.0;
    const Eigen::Vector2d centre = start + side * radius * Eigen::Vector2d(-ua[1], ua[0]);
    const int steps = std::max(2, static_cast<int>(std::ceil(theta / kBlendTurnRad)));
    const double angle0 = std::atan2(start[1] - centre[1], start[0] - centre[0]);
    for (int i = 0; i <= steps; ++i) {
      const double angle = angle0 + side * theta * static_cast<double>(i) / static_cast<double>(steps);
      out.push_back(centre + radius * Eigen::Vector2d(std::cos(angle), std::sin(angle)));
      at.push_back(arc[k] - reach + 2.0 * reach * static_cast<double>(i) / static_cast<double>(steps));
    }
  }
  out.push_back(points.row(n - 1).transpose());
  at.push_back(arc[n - 1]);

  RowMatX2d out_mat(static_cast<Eigen::Index>(out.size()), 2);
  Eigen::VectorXd at_vec(static_cast<Eigen::Index>(at.size()));
  for (std::size_t i = 0; i < out.size(); ++i) {
    out_mat.row(static_cast<Eigen::Index>(i)) = out[i].transpose();
    at_vec[static_cast<Eigen::Index>(i)] = at[i];
  }
  return {out_mat, at_vec};
}

RowMatX3d smooth_along_impl(const RowMatX3d& v, const Eigen::VectorXd& arc, double half_m) {
  const Eigen::Index n = arc.size();
  if (n <= 2 || half_m <= 0.0) {
    return v;
  }
  Eigen::VectorXd s(n);
  for (Eigen::Index i = 0; i < n; ++i) {
    s[i] = arc[i] - arc[0];
  }
  Eigen::VectorXd stands_for(n);
  stands_for[0] = 0.5 * (s[1] - s[0]);
  for (Eigen::Index i = 1; i + 1 < n; ++i) {
    stands_for[i] = 0.5 * (s[i + 1] - s[i - 1]);
  }
  stands_for[n - 1] = 0.5 * (s[n - 1] - s[n - 2]);

  const double reach = half_m * kKernelReach;
  const double inv_reach = 1.0 / reach;
  RowMatX3d out(n, 3);
  Eigen::Index lo = 0;
  Eigen::Index hi = 0;
  for (Eigen::Index i = 0; i < n; ++i) {
    const double si = s[i];
    while (lo < n && s[lo] < si - reach) ++lo;
    while (hi < n && s[hi] <= si + reach) ++hi;

    double w_sum = 0.0;
    double t1 = 0.0;
    double t2 = 0.0;
    Eigen::Vector3d wv = Eigen::Vector3d::Zero();
    Eigen::Vector3d wtv = Eigen::Vector3d::Zero();
    for (Eigen::Index j = lo; j < hi; ++j) {
      const double t = s[j] - si;
      const double u = t * inv_reach;
      const double k = std::max(0.0, 1.0 - u * u);
      const double w = stands_for[j] * k;
      w_sum += w;
      t1 += w * t;
      t2 += w * t * t;
      const Eigen::Vector3d vj = v.row(j).transpose();
      wv += w * vj;
      wtv += (w * t) * vj;
    }
    const double det = w_sum * t2 - t1 * t1;
    if (det > 1e-18 * w_sum * w_sum) {
      out.row(i) = ((t2 * wv - t1 * wtv) / det).transpose();
    } else if (w_sum > 0.0) {
      out.row(i) = (wv / w_sum).transpose();
    } else {
      out.row(i) = v.row(i);
    }
  }
  return out;
}

RowMatX3d pen_lean_axes_impl(const RowMatX3d& normals_in, const Eigen::Vector3d& square_in,
                             const Eigen::VectorXd* arc, double max_deg, double smooth_m) {
  RowMatX3d n = normals_in;
  if (smooth_m > 0.0 && arc != nullptr && n.rows() > 2) {
    n = smooth_along_impl(n, *arc, smooth_m);
  }
  const Eigen::Vector3d sq = square_in.normalized();
  const double max_rad = max_deg * 3.14159265358979323846 / 180.0;
  RowMatX3d out(n.rows(), 3);
  for (Eigen::Index i = 0; i < n.rows(); ++i) {
    const Eigen::Vector3d ni = n.row(i).transpose().normalized();
    const double dot_v = std::clamp(ni.dot(sq), -1.0, 1.0);
    const double lean = std::max(0.0, std::acos(dot_v) - max_rad);
    if (lean > 1e-12) {
      const Eigen::Vector3d toward = (ni - dot_v * sq).normalized();
      out.row(i) = (std::cos(lean) * sq + std::sin(lean) * toward).transpose();
    } else {
      out.row(i) = sq.transpose();
    }
  }
  return out;
}

RowMatX3d hop_via_impl(const Eigen::Vector3d& p_from, const Eigen::Vector3d& up_from,
                       const Eigen::Vector3d& p_to, const Eigen::Vector3d& up_to,
                       double rise_m, double step_m) {
  if (!p_from.allFinite() || !up_from.allFinite() || !p_to.allFinite() || !up_to.allFinite() ||
      !std::isfinite(rise_m) || !(std::isfinite(step_m) && step_m > 0.0)) {
    throw std::invalid_argument("hop_via requires finite endpoints and positive step");
  }
  const Eigen::Vector3d p1 = p_from + rise_m * up_from.normalized();
  const Eigen::Vector3d p2 = p_to + rise_m * up_to.normalized();
  const double longest = std::max({(p1 - p_from).norm(), (p2 - p1).norm(), (p_to - p2).norm()});
  const double raw_segments = std::ceil(3.0 * longest / step_m - 1e-9);
  if (!(raw_segments >= 0.0 && raw_segments <= 1'000'000.0)) {
    throw std::invalid_argument("hop_via segment count outside range");
  }
  const int segments = std::max(4, static_cast<int>(raw_segments));
  const int count = segments - 1;
  RowMatX3d out(count, 3);
  for (int i = 1; i < segments; ++i) {
    const double u = static_cast<double>(i) / static_cast<double>(segments);
    const double w = 1.0 - u;
    const Eigen::Vector3d pt = (w * w * w) * p_from + (3.0 * u * w * w) * p1 +
                               (3.0 * u * u * w) * p2 + (u * u * u) * p_to;
    out.row(i - 1) = pt.transpose();
  }
  return out;
}

double probe_travel_m_impl(const Eigen::Vector3d& direction, double prior_distance_m,
                           double axial_cap_m, double lateral_cap_m) {
  const Eigen::Vector3d d = direction.normalized();
  const double axial = std::abs(d[2]);
  const double lateral = std::sqrt(std::max(0.0, 1.0 - axial * axial));
  const double c_ax = (axial > 1e-9) ? (axial_cap_m / axial) : std::numeric_limits<double>::infinity();
  const double c_lat = (lateral > 1e-9) ? (lateral_cap_m / lateral) : std::numeric_limits<double>::infinity();
  return prior_distance_m + std::min(c_ax, c_lat);
}

FlyingLawResult flying_law_impl(const RowMatXd& poly, double cruise, double period_s,
                                const RetimeConfig& retime, double stop_ease_s,
                                const FlyConfig& fly, bool fly_start, bool fly_end) {
  const double length = polyline_length(poly);
  const double run = fly.run_m(cruise);
  const double inset = fly.inset_m;
  const Eigen::Index n = poly.rows();
  const Eigen::Index d = poly.cols();
  const Eigen::Index extra = (fly_start ? 1 : 0) + (fly_end ? 1 : 0);

  RowMatXd path(n + extra, d);
  Eigen::Index row = 0;
  double s0 = 0.0;
  if (fly_start) {
    path.row(row++) = poly.row(0) - run * end_tangent(poly, true).transpose();
    s0 = run;
  }
  path.middleRows(row, n) = poly;
  row += n;
  if (fly_end) {
    path.row(row++) = poly.row(n - 1) + run * end_tangent(poly, false).transpose();
  }

  const CornerTimeLawResult ctl = corner_time_law_impl(
      path, cruise, fly_start ? fly.ease_s : stop_ease_s, period_s, retime,
      fly_end ? fly.ease_s : stop_ease_s, nullptr, 0, 0.0);

  const Eigen::Index m = ctl.s.size();
  Eigen::VectorXd lift = Eigen::VectorXd::Zero(m);
  const double h_m = fly.height_m();
  for (Eigen::Index i = 0; i < m; ++i) {
    const double si = ctl.s[i];
    if (fly_start) {
      const double u = std::clamp((si - (s0 + inset - fly.glide_m)) / fly.glide_m, 0.0, 1.0);
      lift[i] = std::max(lift[i], h_m * (1.0 - quintic_scalar(u)));
    }
    if (fly_end) {
      const double u = std::clamp((si - (s0 + length - inset)) / fly.glide_m, 0.0, 1.0);
      lift[i] = std::max(lift[i], h_m * quintic_scalar(u));
    }
  }

  FlyingLawResult res;
  res.path = std::move(path);
  res.s = ctl.s;
  res.lift = std::move(lift);
  res.s0 = s0;
  res.limited_vertices = ctl.limited_vertices;
  return res;
}

Eigen::VectorXd trim_value_impl(const Eigen::VectorXd& t, double start_m,
                                const std::vector<TrimRamp>& ramps) {
  Eigen::VectorXd h = Eigen::VectorXd::Constant(t.size(), start_m);
  for (const auto& r : ramps) {
    for (Eigen::Index i = 0; i < t.size(); ++i) {
      if (t[i] >= r.t0_s) {
        const double u = std::clamp((t[i] - r.t0_s) / r.span_s, 0.0, 1.0);
        h[i] = r.from_m + (r.to_m - r.from_m) * quintic_scalar(u);
      }
    }
  }
  return h;
}

Eigen::VectorXd trim_rate_impl(const Eigen::VectorXd& t, const std::vector<TrimRamp>& ramps) {
  Eigen::VectorXd hd = Eigen::VectorXd::Zero(t.size());
  for (const auto& r : ramps) {
    const double scale = (r.to_m - r.from_m) / r.span_s;
    for (Eigen::Index i = 0; i < t.size(); ++i) {
      if (t[i] >= r.t0_s) {
        const double u = std::clamp((t[i] - r.t0_s) / r.span_s, 0.0, 1.0);
        const double om = 1.0 - u;
        hd[i] = scale * 30.0 * u * u * om * om;
      }
    }
  }
  return hd;
}

}  // namespace tatbot_motion
