#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace tatbot_motion {

inline double domain_sqrt(double x) {
  if (x < 0.0) {
    throw std::domain_error("math domain error");
  }
  return std::sqrt(x);
}

inline double s_curve_lift(double ds, double j) noexcept {
  if (j > 0.0) {
    return 0.5 * j * std::pow(6.0 * ds / j, 2.0 / 3.0);
  }
  return 0.5 * j * std::pow(6.0 * ds / j, 2.0 / 3.0);
}

inline double s_curve_launch_reach(double vi, double base, double c_next, double ds,
                                   double a, double a_sq, double j) {
  double a_eff = a;
  const double gap = c_next - vi;
  if (gap > 0.0) {
    const double t_gap = 2.0 * j * gap;
    if (t_gap < a_sq) {
      a_eff = domain_sqrt(t_gap);
    }
  }
  const double reach = domain_sqrt(vi * vi + 2.0 * a_eff * ds);
  const double lift = base + s_curve_lift(ds, j);
  return (lift < reach) ? lift : reach;
}

inline void ramp_pass_plain_impl(double* v, const double* cap, const double* step,
                                 const double* acc, const int64_t* jump,
                                 std::size_t n, std::size_t start) {
  std::size_t i = start;
  double vi = v[i];
  while (i + 1 < n) {
    const double reach = domain_sqrt(vi * vi + 2.0 * acc[i] * step[i]);
    const double c_next = cap[i + 1];
    if (reach < c_next) {
      vi = reach;
      v[i + 1] = vi;
      ++i;
    } else {
      vi = c_next;
      v[i + 1] = vi;
      ++i;
      if (c_next >= c_next - 1e-15) {
        i = static_cast<std::size_t>(jump[i]);
        vi = v[i];
      }
    }
  }
}

inline void ramp_pass_jerk_impl(double* v, const double* cap, const double* step,
                                const double* acc, const double* a_sq_list,
                                const double* jerks, const int64_t* jump,
                                std::size_t n, std::size_t start) {
  std::size_t i = start;
  double vi = v[i];
  double base = vi;
  while (i + 1 < n) {
    const double ds = step[i];
    const double a = acc[i];
    const double c_next = cap[i + 1];
    double reach = 0.0;
    if (ds > 0.0) {
      const double j = jerks[i];
      const double room = vi - base;
      if (room > 0.0) {
        double a_eff = a;
        double a_sq = a_sq_list[i];
        const double t_room = 2.0 * j * room;
        if (t_room < a_sq) {
          a_eff = domain_sqrt(t_room);
          a_sq = t_room;
        }
        const double gap = c_next - vi;
        if (gap > 0.0 && 2.0 * j * gap < a_sq) {
          a_eff = domain_sqrt(2.0 * j * gap);
        }
        reach = domain_sqrt(vi * vi + 2.0 * a_eff * ds);
      } else {
        reach = s_curve_launch_reach(vi, base, c_next, ds, a, a_sq_list[i], j);
      }
    } else {
      reach = domain_sqrt(vi * vi + 2.0 * a * ds);
    }
    if (reach < c_next) {
      vi = reach;
      v[i + 1] = vi;
      if (vi >= c_next - 1e-15) {
        base = vi;
      }
      ++i;
    } else {
      vi = c_next;
      v[i + 1] = vi;
      ++i;
      if (c_next >= c_next - 1e-15) {
        i = static_cast<std::size_t>(jump[i]);
        vi = v[i];
        base = vi;
      }
    }
  }
}

}  // namespace tatbot_motion
