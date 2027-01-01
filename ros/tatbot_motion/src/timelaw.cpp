#include "tatbot_motion/timelaw_native.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

#include <boost/math/interpolators/cubic_hermite.hpp>

namespace tatbot_motion {

// Check the floating count first. An out-of-range conversion to int would
// otherwise bypass the planner limit before allocating the trajectory.
int planner_ticks(double count, const char* path) {
  const double ticks = std::ceil(count);
  if (ticks >= 1.0 && ticks <= kMaxTicks) {
    return static_cast<int>(ticks);
  }
  std::ostringstream message;
  if (path) message << path << " needs ";
  message << std::fixed << std::setprecision(0) << ticks << " ticks"
          << (path ? "," : " is") << " outside the planner's range";
  throw std::invalid_argument(message.str());
}

namespace {

inline double lerp_1d(double x, const Eigen::VectorXd& xp, const Eigen::VectorXd& fp) noexcept {
  const Eigen::Index n = xp.size();
  if (n == 0) return 0.0;
  if (n == 1 || x <= xp[0]) return fp[0];
  if (x >= xp[n - 1]) return fp[n - 1];
  const double* begin = xp.data();
  const double* it = std::upper_bound(begin, begin + n, x);
  const Eigen::Index hi = static_cast<Eigen::Index>(it - begin);
  const Eigen::Index lo = hi - 1;
  const double dx = xp[hi] - xp[lo];
  if (dx <= 0.0) return fp[hi];
  return fp[lo] + (x - xp[lo]) / dx * (fp[hi] - fp[lo]);
}

Eigen::VectorXd interp_1d(const Eigen::VectorXd& x, const Eigen::VectorXd& xp, const Eigen::VectorXd& fp) {
  Eigen::VectorXd out(x.size());
  for (Eigen::Index i = 0; i < x.size(); ++i) {
    out[i] = lerp_1d(x[i], xp, fp);
  }
  return out;
}

inline Eigen::Matrix3d load_rot3(const double* data, int idx) noexcept {
  Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> m(data + static_cast<std::size_t>(idx) * 9);
  return m;
}

inline void store_rot3(double* dst, int idx, const Eigen::Matrix3d& m) noexcept {
  Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> out(dst + static_cast<std::size_t>(idx) * 9);
  out = m;
}

std::pair<Eigen::VectorXd, Eigen::VectorXd> refine_knots_impl(const Eigen::VectorXd& arc,
                                                              const Eigen::VectorXd& values,
                                                              double max_step,
                                                              double fill) {
  const Eigen::Index n = arc.size();
  if (n <= 1) {
    return {arc, values};
  }
  std::vector<int> counts(static_cast<std::size_t>(n - 1), 1);
  bool any_split = false;
  Eigen::Index total = 1;
  for (Eigen::Index i = 0; i + 1 < n; ++i) {
    const double gap = arc[i + 1] - arc[i];
    const double pieces = std::ceil(gap / max_step - 1e-12);
    if (!std::isfinite(pieces) || pieces > std::numeric_limits<int>::max()) {
      throw std::invalid_argument("knot count is outside the planner's range");
    }
    const int c = static_cast<int>(std::max(1.0, pieces));
    counts[static_cast<std::size_t>(i)] = c;
    if (c > 1) any_split = true;
    total += c;
  }
  if (!any_split) {
    return {arc, values};
  }
  Eigen::VectorXd out_s(total);
  Eigen::VectorXd out_v(total);
  Eigen::Index pos = 0;
  out_s[pos] = arc[0];
  out_v[pos] = values[0];
  ++pos;
  for (Eigen::Index i = 0; i + 1 < n; ++i) {
    const int c = counts[static_cast<std::size_t>(i)];
    const double gap = arc[i + 1] - arc[i];
    for (int k = 1; k < c; ++k) {
      out_s[pos] = arc[i] + gap * static_cast<double>(k) / static_cast<double>(c);
      out_v[pos] = fill;
      ++pos;
    }
    out_s[pos] = arc[i + 1];
    out_v[pos] = values[i + 1];
    ++pos;
  }
  return {out_s, out_v};
}

Eigen::VectorXd ramp_pass_single(const Eigen::VectorXd& arc,
                                 const Eigen::VectorXd& caps,
                                 const Eigen::VectorXd& accel,
                                 bool has_jerk,
                                 const Eigen::VectorXd& jerk,
                                 bool has_v_start,
                                 double v_start) {
  const Eigen::Index n = caps.size();
  Eigen::VectorXd v = caps;
  if (has_v_start && v_start < v[0]) {
    v[0] = v_start;
  }
  if (n <= 1) {
    return v;
  }
  Eigen::VectorXd ds = arc.tail(n - 1) - arc.head(n - 1);
  std::vector<int64_t> stops;
  stops.reserve(static_cast<std::size_t>(n));
  for (Eigen::Index i = 0; i + 1 < n; ++i) {
    const double here = caps[i];
    const double after = caps[i + 1];
    const double rad = here * here + 2.0 * accel[i] * ds[i];
    const double reach = (rad >= 0.0) ? std::sqrt(rad) : std::numeric_limits<double>::quiet_NaN();
    bool steady = (after <= here) && std::isfinite(here) && std::isfinite(after) && (reach >= after);
    if (has_jerk) {
      steady = steady && ((ds[i] <= 0.0) || ((jerk[i] > 0.0) && std::isfinite(jerk[i])));
    }
    if (!steady) {
      stops.push_back(static_cast<int64_t>(i));
    }
  }
  stops.push_back(static_cast<int64_t>(n - 1));
  std::vector<int64_t> jump(static_cast<std::size_t>(n), static_cast<int64_t>(n - 1));
  std::size_t s_idx = 0;
  for (Eigen::Index i = 0; i + 1 < n; ++i) {
    while (s_idx < stops.size() && stops[s_idx] < static_cast<int64_t>(i)) {
      ++s_idx;
    }
    jump[static_cast<std::size_t>(i)] = stops[s_idx];
  }
  const std::size_t start = (v[0] == caps[0]) ? static_cast<std::size_t>(jump[0]) : 0u;
  if (!has_jerk) {
    ramp_pass_plain_impl(v.data(), caps.data(), ds.data(), accel.data(), jump.data(),
                         static_cast<std::size_t>(n), start);
  } else {
    Eigen::VectorXd a_sq(n - 1);
    for (Eigen::Index i = 0; i + 1 < n; ++i) {
      a_sq[i] = (accel[i] > 0.0) ? (accel[i] * accel[i]) : -1.0;
    }
    ramp_pass_jerk_impl(v.data(), caps.data(), ds.data(), accel.data(), a_sq.data(),
                        jerk.data(), jump.data(), static_cast<std::size_t>(n), start);
  }
  return v;
}

}  // namespace

Eigen::VectorXd arc_lengths(const RowMatXd& poly) {
  return arc_lengths<RowMatXd>(poly);
}

double polyline_length(const RowMatXd& poly) {
  const Eigen::Index n = poly.rows();
  if (n <= 1) return 0.0;
  double sum = 0.0;
  for (Eigen::Index i = 1; i < n; ++i) {
    sum += (poly.row(i) - poly.row(i - 1)).norm();
  }
  return sum;
}

namespace {

// Right-sided at a vertex, including repeated points. Compute directions only for
// the segments we visit. Subtracting adjacent cumulative lengths loses precision.
RowMatXd sample_polyline(const RowMatXd& poly, const Eigen::VectorXd& arc,
                         const Eigen::VectorXd& s, RowMatXd* tangents = nullptr) {
  const Eigen::Index n = poly.rows();
  if (n < 2) throw std::invalid_argument("polyline needs at least 2 points");
  const double total = arc[n - 1];
  if (!std::isfinite(total) || s.hasNaN()) {
    throw std::invalid_argument("invalid polyline length or sample distance");
  }
  if (tangents) tangents->resize(s.size(), poly.cols());
  RowMatXd points(s.size(), poly.cols());
  Eigen::RowVectorXd segment(poly.cols());
  Eigen::Index previous = -1;
  double length = 0.0;
  for (Eigen::Index k = 0; k < s.size(); ++k) {
    const double sk = std::clamp(s[k], 0.0, total);
    const auto right = std::upper_bound(arc.data(), arc.data() + n, sk);
    const auto i = std::clamp<Eigen::Index>(right - arc.data() - 1, 0, n - 2);
    if (i != previous) {
      segment = poly.row(i + 1) - poly.row(i);
      length = segment.norm();
      previous = i;
    }
    const double fraction = length > 0.0 ? (sk - arc[i]) / length : 0.0;
    points.row(k) = poly.row(i) + fraction * segment;
    if (tangents) {
      if (length > 0.0) tangents->row(k) = segment / length;
      else tangents->row(k).setZero();
    }
  }
  return points;
}

}  // namespace

std::pair<RowMatXd, RowMatXd> resample_polyline_by_arclength(const RowMatXd& poly, const Eigen::VectorXd& s) {
  RowMatXd tangents;
  auto points = sample_polyline(poly, arc_lengths(poly), s, &tangents);
  return {std::move(points), std::move(tangents)};
}

RowMatXd trim_polyline(const RowMatXd& poly, double from_s) {
  if (from_s <= 0.0 || poly.rows() <= 1) return poly;
  const auto arc = arc_lengths(poly);
  const auto start = sample_polyline(poly, arc, Eigen::VectorXd::Constant(1, from_s));
  const auto end = arc.data() + arc.size();
  const auto keep = end - std::upper_bound(arc.data(), end, from_s + 1e-12);
  RowMatXd out(keep + 1, poly.cols());
  out.row(0) = start.row(0);
  out.bottomRows(keep) = poly.bottomRows(keep);
  return out;
}

double rotation_angle(const Eigen::Matrix3d& from, const Eigen::Matrix3d& to) {
  return Eigen::AngleAxisd(from.transpose() * to).angle();
}

std::vector<double> align_rotations_flat(const Eigen::Vector3d& a, const RowMatX3d& b_rows) {
  const Eigen::Index n = b_rows.rows();
  std::vector<double> out(static_cast<std::size_t>(n) * 9);
  for (Eigen::Index i = 0; i < n; ++i) {
    store_rot3(out.data(), static_cast<int>(i), Eigen::Quaterniond::FromTwoVectors(a, b_rows.row(i).transpose()).toRotationMatrix());
  }
  return out;
}

std::vector<double> rotation_slerp_flat(const Eigen::Matrix3d& r0, const Eigen::Matrix3d& r1,
                                        const Eigen::VectorXd& blend) {
  const Eigen::Quaterniond q0(r0), q1(r1);
  const Eigen::Index n = blend.size();
  std::vector<double> out(static_cast<std::size_t>(n) * 9);
  for (Eigen::Index i = 0; i < n; ++i) {
    store_rot3(out.data(), static_cast<int>(i), q0.slerp(blend[i], q1).toRotationMatrix());
  }
  return out;
}

TimeLawResult time_law_impl(double path_length_m, double duration_s, double ease_s,
                            double period_s, double ease_out_s) {
  const double ease_out = std::isnan(ease_out_s) ? ease_s : ease_out_s;
  if (!(std::isfinite(duration_s) && std::isfinite(ease_s) && std::isfinite(ease_out) &&
        ease_s > 0.0 && ease_out > 0.0 && ease_s + ease_out < duration_s &&
        std::isfinite(period_s) && period_s > 0.0)) {
    throw std::invalid_argument(
        "time law needs positive eases that sum to less than the duration, and a positive period");
  }
  if (!(std::isfinite(path_length_m) && path_length_m > 0.0)) {
    throw std::invalid_argument("path length must be positive");
  }
  const int ticks = planner_ticks(duration_s / period_s);
  const double cruise = path_length_m / (duration_s - 0.5 * (ease_s + ease_out));
  TimeLawResult res;
  res.t.resize(ticks);
  res.s.resize(ticks);
  const double body_end = duration_s - ease_out;
  for (int k = 0; k < ticks; ++k) {
    const double tk = std::min(duration_s, static_cast<double>(k + 1) * period_s);
    res.t[k] = tk;
    double sk = 0.0;
    if (tk < ease_s) {
      const double u = tk / ease_s;
      sk = cruise * ease_s * distance_blend_scalar(u);
    } else if (tk <= body_end) {
      sk = 0.5 * cruise * ease_s + cruise * (tk - ease_s);
    } else {
      const double u = (duration_s - tk) / ease_out;
      sk = path_length_m - cruise * ease_out * distance_blend_scalar(u);
    }
    res.s[k] = std::clamp(sk, 0.0, path_length_m);
  }
  return res;
}

std::pair<Eigen::VectorXd, Eigen::VectorXd> polyline_turn_angles(const RowMatXd& poly) {
  const Eigen::Index n = poly.rows();
  Eigen::VectorXd arc(n);
  Eigen::VectorXd turn = Eigen::VectorXd::Zero(n);
  if (n == 0) return {arc, turn};
  arc[0] = 0.0;
  Eigen::VectorXd previous, direction(poly.cols());
  for (Eigen::Index i = 0; i + 1 < n; ++i) {
    direction = (poly.row(i + 1) - poly.row(i)).transpose();
    const double len = direction.norm();
    arc[i + 1] = arc[i] + len;
    if (!(len > 0.0)) continue;
    direction /= len;
    if (previous.size()) {
      turn[i] = std::acos(std::clamp(previous.dot(direction), -1.0, 1.0));
    }
    previous = direction;
  }
  return {std::move(arc), std::move(turn)};
}

Eigen::VectorXd corner_speed_limits(const Eigen::VectorXd& arc, const Eigen::VectorXd& turn,
                                    double cruise, double accel, double window_s, int iterations) {
  const Eigen::Index n = arc.size();
  if (turn.size() != n) {
    throw std::invalid_argument("expected one turn per vertex");
  }
  Eigen::VectorXd cumulative(n + 1);
  cumulative[0] = 0.0;
  for (Eigen::Index i = 0; i < n; ++i) {
    cumulative[i + 1] = cumulative[i] + turn[i];
  }
  const double budget = accel * window_s;
  const double* a_begin = arc.data();
  const double* a_end = arc.data() + n;

  auto excess_at = [&](Eigen::Index idx, double v) -> double {
    const double s = arc[idx];
    const double half = 0.5 * v * window_s;
    const Eigen::Index lo = static_cast<Eigen::Index>(std::lower_bound(a_begin, a_end, s - half) - a_begin);
    const Eigen::Index hi = static_cast<Eigen::Index>(std::upper_bound(a_begin, a_end, s + half) - a_begin);
    return v * (cumulative[hi] - cumulative[lo]) - budget;
  };

  Eigen::VectorXd caps = Eigen::VectorXd::Constant(n, cruise);
  for (Eigen::Index i = 0; i < n; ++i) {
    if (excess_at(i, cruise) <= 0.0) continue;
    double lo = 0.0;
    double hi = cruise;
    for (int it = 0; it < iterations; ++it) {
      const double mid = 0.5 * (lo + hi);
      if (excess_at(i, mid) > 0.0) {
        hi = mid;
      } else {
        lo = mid;
      }
    }
    caps[i] = lo;
  }
  return caps;
}

Eigen::VectorXd accel_limited_speeds_impl(const Eigen::VectorXd& arc, const Eigen::VectorXd& caps,
                                          const Eigen::VectorXd& accel,
                                          bool has_v_start, double v_start,
                                          bool has_v_end, double v_end,
                                          bool has_jerk, const Eigen::VectorXd& jerk) {
  const Eigen::Index n = arc.size();
  const Eigen::Index intervals = std::max<Eigen::Index>(0, n - 1);
  if (caps.size() != n) {
    throw std::invalid_argument("expected one speed cap per knot");
  }
  if ((accel.size() != 1 && accel.size() != intervals) ||
      (has_jerk && jerk.size() != 1 && jerk.size() != intervals)) {
    throw std::invalid_argument("acceleration and jerk must be scalar or per interval");
  }
  if (n <= 1) {
    Eigen::VectorXd v = caps;
    if (n == 1) {
      if (has_v_start && v_start < v[0]) v[0] = v_start;
      if (has_v_end && v_end < v[0]) v[0] = v_end;
    }
    return v;
  }
  Eigen::VectorXd a_vec = (accel.size() == 1) ? Eigen::VectorXd::Constant(n - 1, accel[0]) : accel;
  Eigen::VectorXd j_vec;
  if (has_jerk) {
    j_vec = (jerk.size() == 1) ? Eigen::VectorXd::Constant(n - 1, jerk[0]) : jerk;
  }
  const Eigen::VectorXd fwd = ramp_pass_single(arc, caps, a_vec, has_jerk, j_vec, has_v_start, v_start);

  Eigen::VectorXd arc_rev(n), caps_rev(n), a_rev(n - 1), j_rev;
  const double total = arc[n - 1];
  for (Eigen::Index i = 0; i < n; ++i) {
    arc_rev[i] = total - arc[n - 1 - i];
    caps_rev[i] = caps[n - 1 - i];
  }
  for (Eigen::Index i = 0; i + 1 < n; ++i) {
    a_rev[i] = a_vec[n - 2 - i];
  }
  if (has_jerk) {
    j_rev.resize(n - 1);
    for (Eigen::Index i = 0; i + 1 < n; ++i) {
      j_rev[i] = j_vec[n - 2 - i];
    }
  }
  const Eigen::VectorXd bwd_rev = ramp_pass_single(arc_rev, caps_rev, a_rev, has_jerk, j_rev, has_v_end, v_end);
  Eigen::VectorXd out(n);
  for (Eigen::Index i = 0; i < n; ++i) {
    out[i] = std::min(fwd[i], bwd_rev[n - 1 - i]);
  }
  return out;
}

RowMatX3d rotation_rates_flat(const double* rot_flat, int n_rot, const Eigen::VectorXd& arc,
                              const Eigen::VectorXd* rotation_arc) {
  const Eigen::VectorXd& vertices = (rotation_arc != nullptr) ? *rotation_arc : arc;
  const Eigen::Index n_v = vertices.size();
  std::vector<Eigen::Index> moving;
  std::vector<double> mov_starts;
  std::vector<Eigen::Vector3d> rates;
  moving.reserve(static_cast<std::size_t>(std::max<Eigen::Index>(0, n_v - 1)));
  for (Eigen::Index i = 0; i + 1 < n_v && i + 1 < n_rot; ++i) {
    const double ds = vertices[i + 1] - vertices[i];
    if (ds > 0.0) {
      const Eigen::Matrix3d step = load_rot3(rot_flat, static_cast<int>(i)).transpose() *
                                   load_rot3(rot_flat, static_cast<int>(i + 1));
      const Eigen::Vector3d vec(0.5 * (step(2, 1) - step(1, 2)),
                                0.5 * (step(0, 2) - step(2, 0)),
                                0.5 * (step(1, 0) - step(0, 1)));
      moving.push_back(i);
      mov_starts.push_back(vertices[i]);
      rates.push_back(vec / ds);
    }
  }
  const Eigen::Index m = std::max<Eigen::Index>(0, arc.size() - 1);
  if (moving.empty()) {
    return RowMatX3d::Zero(m, 3);
  }
  if (rotation_arc == nullptr && static_cast<Eigen::Index>(moving.size()) == m) {
    RowMatX3d out(m, 3);
    for (Eigen::Index i = 0; i < m; ++i) {
      out.row(i) = rates[static_cast<std::size_t>(i)].transpose();
    }
    return out;
  }
  RowMatX3d out(m, 3);
  for (Eigen::Index i = 0; i < m; ++i) {
    const double mid = 0.5 * (arc[i] + arc[i + 1]);
    const auto it = std::upper_bound(mov_starts.begin(), mov_starts.end(), mid);
    Eigen::Index idx = static_cast<Eigen::Index>(it - mov_starts.begin()) - 1;
    idx = std::clamp<Eigen::Index>(idx, 0, static_cast<Eigen::Index>(rates.size()) - 1);
    out.row(i) = rates[static_cast<std::size_t>(idx)].transpose();
  }
  return out;
}

Eigen::VectorXd rotary_speed_limits(const Eigen::VectorXd& arc, const RowMatX3d& rates,
                                    double cruise, double alpha, double window_s, int iterations) {
  const Eigen::Index n = arc.size();
  const Eigen::Index m = n - 1;
  Eigen::VectorXd mids(m);
  for (Eigen::Index i = 0; i < m; ++i) {
    mids[i] = 0.5 * (arc[i] + arc[i + 1]);
  }
  const Eigen::VectorXd r0 = rates.col(0);
  const Eigen::VectorXd r1 = rates.col(1);
  const Eigen::VectorXd r2 = rates.col(2);
  const double budget = alpha * window_s;

  auto rate_at = [&](double s) -> Eigen::Vector3d {
    return Eigen::Vector3d(lerp_1d(s, mids, r0), lerp_1d(s, mids, r1), lerp_1d(s, mids, r2));
  };
  auto excess_at = [&](Eigen::Index idx, double v) -> double {
    const double s = arc[idx];
    const double half = 0.5 * v * window_s;
    return v * (rate_at(s + half) - rate_at(s - half)).norm() - budget;
  };

  Eigen::VectorXd caps = Eigen::VectorXd::Constant(n, cruise);
  for (Eigen::Index i = 0; i < n; ++i) {
    if (excess_at(i, cruise) <= 0.0) continue;
    double lo = 0.0;
    double hi = cruise;
    for (int it = 0; it < iterations; ++it) {
      const double mid = 0.5 * (lo + hi);
      if (excess_at(i, mid) > 0.0) {
        hi = mid;
      } else {
        lo = mid;
      }
    }
    caps[i] = lo;
  }
  return caps;
}

Eigen::VectorXd budgeted_speed_profile(const Eigen::VectorXd& knots, const Eigen::VectorXd& caps_in,
                                       const Eigen::VectorXd& accel_in, const RetimeConfig& retime,
                                       bool has_v_start, double v_start,
                                       bool has_v_end, double v_end,
                                       const double* rot_flat, int n_rot,
                                       double cruise, const Eigen::VectorXd* rotation_arc,
                                       double omega_max) {
  const Eigen::Index n = knots.size();
  Eigen::VectorXd caps = caps_in;
  Eigen::VectorXd accel = (accel_in.size() == 1) ? Eigen::VectorXd::Constant(n - 1, accel_in[0]) : accel_in;
  const double alpha = retime.angular_accel_rad_s2;
  if (rot_flat != nullptr && n_rot > 0) {
    const RowMatX3d rates = rotation_rates_flat(rot_flat, n_rot, knots, rotation_arc);
    Eigen::VectorXd turn_per_m(n - 1);
    for (Eigen::Index i = 0; i + 1 < n; ++i) {
      turn_per_m[i] = std::max(rates.row(i).norm(), 1e-9);
    }
    if (omega_max > 0.0) {
      for (Eigen::Index i = 0; i + 1 < n; ++i) {
        const double icap = omega_max / turn_per_m[i];
        caps[i] = std::min(caps[i], icap);
        caps[i + 1] = std::min(caps[i + 1], icap);
      }
    }
    if (alpha > 0.0 && n > 2) {
      const Eigen::VectorXd rot_caps = rotary_speed_limits(knots, rates, cruise, alpha, retime.window_s);
      caps = caps.cwiseMin(rot_caps);
      for (Eigen::Index i = 0; i + 1 < n; ++i) {
        accel[i] = std::min(accel[i], alpha / turn_per_m[i]);
      }
    }
  }
  const Eigen::VectorXd jerk = accel / retime.ramp_s;
  Eigen::VectorXd speeds = accel_limited_speeds_impl(knots, caps, accel, has_v_start, v_start,
                                                     has_v_end, v_end, true, jerk);
  for (int iter = 0; iter < 8; ++iter) {
    bool lowered = false;
    Eigen::Index i = 0;
    while (i < n) {
      while (i < n && !(speeds[i] < caps[i] * (1.0 - 1e-9))) ++i;
      const Eigen::Index start = i;
      while (i < n && (speeds[i] < caps[i] * (1.0 - 1e-9))) ++i;
      const Eigen::Index stop = i;
      const Eigen::Index len = stop - start;
      if (len >= 3) {
        Eigen::Index top = 0;
        double peak = speeds[start];
        for (Eigen::Index k = 1; k < len; ++k) {
          if (speeds[start + k] > peak) {
            peak = speeds[start + k];
            top = k;
          }
        }
        if (top > 0 && top < len - 1 &&
            speeds[start] < peak * (1.0 - 1e-6) &&
            speeds[stop - 1] < peak * (1.0 - 1e-6)) {
          for (Eigen::Index k = start; k < stop; ++k) {
            caps[k] = std::min(caps[k], peak);
          }
          lowered = true;
        }
      }
    }
    if (!lowered) break;
    speeds = accel_limited_speeds_impl(knots, caps, accel, has_v_start, v_start,
                                       has_v_end, v_end, true, jerk);
  }
  return speeds;
}

namespace {

// How far along the way it is at the times `t`, none before the first knot or after the last.
Eigen::VectorXd hermite_arclength(const Eigen::VectorXd& t_knots, const Eigen::VectorXd& s_knots,
                                  const Eigen::VectorXd& v_knots, const Eigen::VectorXd& t) {
  // Boost asks for times that increase. A vertex a rounding error away from a tick can share its time: the first stands for both.
  std::vector<double> times, s, v;
  for (Eigen::Index i = 0; i < t_knots.size(); ++i) {
    if (i > 0 && !(t_knots[i] > times.back())) continue;
    times.push_back(t_knots[i]);
    s.push_back(s_knots[i]);
    v.push_back(v_knots[i]);
  }
  const boost::math::interpolators::cubic_hermite curve(std::move(times), std::move(s), std::move(v));
  return t.unaryExpr([&](double at) { return curve(at); });
}

}  // namespace

CornerTimeLawResult corner_time_law_impl(const RowMatXd& poly, double cruise, double ease_s,
                                         double period_s, const RetimeConfig& retime,
                                         double ease_out_s, const double* rot_flat, int n_rot,
                                         double omega_max) {
  if (poly.rows() == 0) {
    throw std::invalid_argument("stroke needs at least one vertex");
  }
  if (!poly.allFinite() || !(cruise > 0.0 && std::isfinite(cruise)) ||
      !(period_s > 0.0 && std::isfinite(period_s)) || !(ease_s >= 0.0 && std::isfinite(ease_s)) ||
      (!std::isnan(ease_out_s) && !(ease_out_s >= 0.0 && std::isfinite(ease_out_s)))) {
    throw std::invalid_argument("corner_time_law requires finite geometry and positive cruise/period");
  }
  if (rot_flat != nullptr && n_rot != poly.rows()) {
    throw std::invalid_argument("expected one rotation per vertex");
  }
  const auto [arc, turn] = polyline_turn_angles(poly);
  const double length = arc[arc.size() - 1];
  const double ease_out = std::isnan(ease_out_s) ? ease_s : ease_out_s;
  const double duration = std::max(length / cruise + 0.5 * (ease_s + ease_out), ease_s + ease_out + period_s);
  const TimeLawResult plain = time_law_impl(length, duration, ease_s, period_s, ease_out);

  const Eigen::VectorXd caps = corner_speed_limits(arc, turn, cruise, retime.corner_accel_m_s2, retime.window_s);
  const auto [knots, knot_caps] = refine_knots_impl(arc, caps, kKnotStepM, cruise);
  Eigen::VectorXd accel_one(1);
  accel_one[0] = retime.corner_accel_m_s2;
  const Eigen::VectorXd knot_speed = budgeted_speed_profile(
      knots, knot_caps, accel_one, retime, false, 0.0, false, 0.0,
      rot_flat, n_rot, cruise, &arc, omega_max);

  bool any_limited = false;
  for (Eigen::Index i = 0; i < knot_speed.size(); ++i) {
    if (knot_speed[i] < cruise * (1.0 - 1e-9)) {
      any_limited = true;
      break;
    }
  }
  if (!any_limited) return {plain.s, 0};

  const Eigen::Index n_plain = plain.s.size();
  Eigen::VectorXd s_plain(n_plain + 1);
  Eigen::VectorXd t_plain(n_plain + 1);
  s_plain[0] = 0.0;
  t_plain[0] = 0.0;
  s_plain.tail(n_plain) = plain.s;
  t_plain.tail(n_plain) = plain.t;

  std::vector<double> raw_grid;
  raw_grid.reserve(static_cast<std::size_t>(n_plain + 1 + knots.size() + arc.size()));
  for (Eigen::Index i = 0; i <= n_plain; ++i) raw_grid.push_back(s_plain[i]);
  for (Eigen::Index i = 0; i < knots.size(); ++i) raw_grid.push_back(std::clamp(knots[i], 0.0, length));
  std::sort(raw_grid.begin(), raw_grid.end());
  raw_grid.erase(std::unique(raw_grid.begin(), raw_grid.end()), raw_grid.end());

  std::vector<double> filtered;
  filtered.reserve(raw_grid.size() + static_cast<std::size_t>(arc.size()));
  if (!raw_grid.empty()) {
    filtered.push_back(raw_grid[0]);
    for (std::size_t i = 1; i < raw_grid.size(); ++i) {
      if (raw_grid[i] - raw_grid[i - 1] > 1e-9) {
        filtered.push_back(raw_grid[i]);
      }
    }
  }
  if (!filtered.empty() && filtered.back() < length) {
    if (filtered.size() == 1 || length - filtered.back() > 1e-9) {
      filtered.push_back(length);
    } else {
      filtered.back() = length;
    }
  }
  if (rot_flat != nullptr && n_rot > 0) {
    for (Eigen::Index i = 0; i < arc.size(); ++i) filtered.push_back(arc[i]);
    std::sort(filtered.begin(), filtered.end());
    filtered.erase(std::unique(filtered.begin(), filtered.end()), filtered.end());
  }

  const Eigen::Index ng = static_cast<Eigen::Index>(filtered.size());
  Eigen::VectorXd grid = Eigen::Map<Eigen::VectorXd>(filtered.data(), ng);
  const Eigen::VectorXd t_grid = interp_1d(grid, s_plain, t_plain);
  const Eigen::VectorXd v_grid = interp_1d(grid, knots, knot_speed);

  Eigen::VectorXd t_dilated(ng);
  t_dilated[0] = 0.0;
  for (Eigen::Index i = 0; i + 1 < ng; ++i) {
    const double dt_plain = t_grid[i + 1] - t_grid[i];
    double dt_step = 0.0;
    if (rot_flat != nullptr && n_rot > 0) {
      const double ds_g = grid[i + 1] - grid[i];
      const double dt_lim = 2.0 * ds_g / std::max(v_grid[i] + v_grid[i + 1], 1e-300);
      dt_step = dt_plain + std::max(0.0, dt_lim - ds_g / cruise);
    } else {
      const double dil = 0.5 * (cruise / v_grid[i] + cruise / v_grid[i + 1]);
      dt_step = dt_plain * dil;
    }
    t_dilated[i + 1] = t_dilated[i] + dt_step;
  }

  Eigen::VectorXd secant(ng - 1);
  for (Eigen::Index i = 0; i + 1 < ng; ++i) {
    secant[i] = (grid[i + 1] - grid[i]) / std::max(t_dilated[i + 1] - t_dilated[i], 1e-300);
  }
  Eigen::VectorXd v_dilated(ng);
  v_dilated[0] = 0.0;
  for (Eigen::Index i = 1; i + 1 < ng; ++i) {
    v_dilated[i] = 0.5 * (secant[i - 1] + secant[i]);
  }
  v_dilated[ng - 1] = 0.0;
  if (rot_flat != nullptr && n_rot > 0) {
    v_dilated = v_dilated.cwiseMin(v_grid);
  }

  const double total = t_dilated[ng - 1];
  const int ticks = planner_ticks(total / period_s - 1e-9, "retimed stroke");
  Eigen::VectorXd t_new(ticks);
  for (int k = 0; k < ticks; ++k) {
    t_new[k] = std::min(total, static_cast<double>(k + 1) * period_s);
  }
  Eigen::VectorXd s_new = hermite_arclength(t_dilated, grid, v_dilated, t_new);
  double running_max = s_new[0];
  for (int k = 0; k < ticks; ++k) {
    if (s_new[k] > running_max) running_max = s_new[k];
    s_new[k] = std::clamp(running_max, 0.0, length);
  }
  s_new[ticks - 1] = length;

  const Eigen::VectorXd vertex_limits = (rot_flat == nullptr || n_rot == 0)
                                            ? caps
                                            : interp_1d(arc, knots, knot_speed);
  int limited_v = 0;
  for (Eigen::Index i = 0; i < vertex_limits.size(); ++i) {
    if (vertex_limits[i] < cruise) ++limited_v;
  }

  return {std::move(s_new), limited_v};
}

RowMatXd feedforward_impl(const RowMatXd& p, double period_s, int window_ticks) {
  const Eigen::Index n = p.rows();
  const Eigen::Index d = p.cols();
  if (n < 2) {
    return RowMatXd::Zero(n, d);
  }
  RowMatXd v(n, d);
  v.row(0) = (p.row(1) - p.row(0)) / period_s;
  for (Eigen::Index i = 1; i + 1 < n; ++i) {
    v.row(i) = (p.row(i + 1) - p.row(i - 1)) / (2.0 * period_s);
  }
  v.row(n - 1) = (p.row(n - 1) - p.row(n - 2)) / period_s;

  const int window = std::max(1, window_ticks | 1);
  if (window == 1 || n < window) {
    return v;
  }
  const int half = window / 2;
  const double inv_w = 1.0 / static_cast<double>(window);
  RowMatXd out(n, d);
  for (Eigen::Index c = 0; c < d; ++c) {
    for (Eigen::Index i = 0; i < n; ++i) {
      double acc = 0.0;
      for (int k = -half; k <= half; ++k) {
        const Eigen::Index idx = std::clamp<Eigen::Index>(i + k, 0, n - 1);
        acc += v(idx, c);
      }
      out(i, c) = acc * inv_w;
    }
  }
  return out;
}

PenUpLegResult pen_up_leg_impl(const RowMatX3d& points, const Eigen::Matrix3d& r_from,
                               const Eigen::Matrix3d& r_to, const Eigen::VectorXd& speed_caps,
                               const RetimeConfig& retime, double period_s,
                               bool gentle_start, bool gentle_end, double omega_max) {
  const Eigen::Index n_pts = points.rows();
  if (n_pts < 2) {
    throw std::invalid_argument("pen-up leg needs at least 2 points");
  }
  if (speed_caps.size() != n_pts - 1) {
    throw std::invalid_argument("expected one speed cap per chord");
  }
  std::vector<int> kept_chords;
  std::vector<double> kept_lens;
  std::vector<double> kept_caps;
  for (Eigen::Index i = 0; i + 1 < n_pts; ++i) {
    const double len = (points.row(i + 1) - points.row(i)).norm();
    if (len > 0.0) {
      kept_chords.push_back(static_cast<int>(i));
      kept_lens.push_back(len);
      kept_caps.push_back(speed_caps[i]);
    }
  }
  if (kept_chords.empty()) {
    throw std::invalid_argument("pen-up leg has no length");
  }
  const double angle = rotation_angle(r_from, r_to);
  if (angle > 1e-9 && kept_chords[0] != 0) {
    throw std::invalid_argument("pen-up leg cannot turn in place: its first chord has no length");
  }

  const Eigen::Index n_chords = static_cast<Eigen::Index>(kept_chords.size());
  RowMatXd vertices(n_chords + 1, 3);
  vertices.row(0) = points.row(0);
  Eigen::VectorXd chord_len(n_chords);
  Eigen::VectorXd chord_caps(n_chords);
  for (Eigen::Index i = 0; i < n_chords; ++i) {
    vertices.row(i + 1) = points.row(kept_chords[static_cast<std::size_t>(i)] + 1);
    chord_len[i] = kept_lens[static_cast<std::size_t>(i)];
    chord_caps[i] = kept_caps[static_cast<std::size_t>(i)];
  }
  if (omega_max > 0.0 && angle > 1e-9) {
    chord_caps[0] = std::min(chord_caps[0], omega_max * chord_len[0] / (kQuinticPeak * angle));
  }

  const auto [arc, turn] = polyline_turn_angles(vertices);
  const double cruise = chord_caps.maxCoeff();
  Eigen::VectorXd vertex_caps = corner_speed_limits(arc, turn, cruise, retime.pen_up_accel_m_s2, retime.window_s);
  for (Eigen::Index i = 0; i < n_chords; ++i) {
    vertex_caps[i] = std::min(vertex_caps[i], chord_caps[i]);
    vertex_caps[i + 1] = std::min(vertex_caps[i + 1], chord_caps[i]);
  }

  const double total_arc = arc[arc.size() - 1];
  const double step = std::min(kPenUpKnotStepM, 0.5 * total_arc);
  auto [knots, knot_caps] = refine_knots_impl(arc, vertex_caps, step, std::numeric_limits<double>::infinity());
  const Eigen::Index nk = knots.size();
  for (Eigen::Index i = 0; i < nk; ++i) {
    const double* it = std::upper_bound(arc.data(), arc.data() + arc.size(), knots[i]);
    const Eigen::Index c_idx = std::clamp<Eigen::Index>(static_cast<Eigen::Index>(it - arc.data()) - 1, 0, n_chords - 1);
    knot_caps[i] = std::min(knot_caps[i], chord_caps[c_idx]);
  }

  Eigen::VectorXd accel = Eigen::VectorXd::Constant(nk - 1, retime.pen_up_accel_m_s2);
  const double span = retime.pen_up_accel_m_s2 - retime.touchdown_accel_m_s2;
  const double final_m = retime.final_m;
  for (Eigen::Index i = 0; i + 1 < nk; ++i) {
    const double mid = 0.5 * (knots[i] + knots[i + 1]);
    if (gentle_start) {
      const double frac = (final_m > 0.0) ? std::clamp((mid - final_m) / final_m, 0.0, 1.0) : 1.0;
      accel[i] = std::min(accel[i], retime.touchdown_accel_m_s2 + span * frac);
    }
    if (gentle_end) {
      const double frac = (final_m > 0.0) ? std::clamp((total_arc - final_m - mid) / final_m, 0.0, 1.0) : 1.0;
      accel[i] = std::min(accel[i], retime.touchdown_accel_m_s2 + span * frac);
    }
  }

  auto make_rotations = [&](const Eigen::VectorXd& s_vec) -> std::vector<double> {
    const Eigen::Index m = s_vec.size();
    if (angle <= 1e-9) {
      std::vector<double> rots(static_cast<std::size_t>(m) * 9);
      for (Eigen::Index i = 0; i < m; ++i) {
        store_rot3(rots.data(), static_cast<int>(i), r_to);
      }
      return rots;
    }
    Eigen::VectorXd blend(m);
    for (Eigen::Index i = 0; i < m; ++i) {
      blend[i] = quintic_scalar(std::clamp(s_vec[i] / chord_len[0], 0.0, 1.0));
    }
    return rotation_slerp_flat(r_from, r_to, blend);
  };

  std::vector<double> knot_rots;
  const double* rot_ptr = nullptr;
  int n_rot = 0;
  if (angle > 1e-9) {
    knot_rots = make_rotations(knots);
    rot_ptr = knot_rots.data();
    n_rot = static_cast<int>(nk);
  }
  const Eigen::VectorXd speed = budgeted_speed_profile(
      knots, knot_caps, accel, retime, true, 0.0, true, 0.0, rot_ptr, n_rot, cruise, nullptr, 0.0);

  Eigen::VectorXd t_knots(nk);
  t_knots[0] = 0.0;
  for (Eigen::Index i = 0; i + 1 < nk; ++i) {
    const double pair = speed[i] + speed[i + 1];
    if (!(pair > 0.0)) {
      throw std::invalid_argument("pen-up profile stalls");
    }
    t_knots[i + 1] = t_knots[i] + 2.0 * (knots[i + 1] - knots[i]) / pair;
  }
  const double total = t_knots[nk - 1];
  const int m = planner_ticks(total / period_s - 1e-9, "pen-up leg");
  Eigen::VectorXd t(m);
  for (int i = 0; i < m; ++i) t[i] = std::min((i + 1) * period_s, total);
  Eigen::VectorXd s = hermite_arclength(t_knots, knots, speed, t);
  double rmax = s[0];
  for (int i = 0; i < m; ++i) {
    if (s[i] > rmax) rmax = s[i];
    s[i] = std::clamp(rmax, 0.0, total_arc);
  }
  s[m - 1] = total_arc;

  PenUpLegResult res;
  res.p = sample_polyline(vertices, arc, s);
  res.p.row(m - 1) = vertices.row(n_chords);
  res.rot_flat = make_rotations(s);
  res.chord.resize(m);
  for (int i = 0; i < m; ++i) {
    const double* it = std::upper_bound(arc.data(), arc.data() + arc.size(), s[i]);
    const Eigen::Index c_idx = std::clamp<Eigen::Index>(static_cast<Eigen::Index>(it - arc.data()) - 1, 0, n_chords - 1);
    res.chord[i] = kept_chords[static_cast<std::size_t>(c_idx)];
  }
  return res;
}

}  // namespace tatbot_motion
