#pragma once

#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <vector>

namespace tatbot_motion {

inline double dist3(const double* p3, int nx, int r0, int c0, int r1, int c1) {
  const double* a = p3 + (static_cast<std::size_t>(r0) * nx + c0) * 3;
  const double* b = p3 + (static_cast<std::size_t>(r1) * nx + c1) * 3;
  const double dx = a[0] - b[0];
  const double dy = a[1] - b[1];
  const double dz = a[2] - b[2];
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

inline void place_apex(double p0x, double p0y, double p1x, double p1y,
                       double d0, double d1, double side,
                       double& outx, double& outy) {
  const double bx = p1x - p0x;
  const double by = p1y - p0y;
  const double len = std::sqrt(bx * bx + by * by);
  const double along = (d0 * d0 - d1 * d1 + len * len) / (2.0 * len);
  const double rem = d0 * d0 - along * along;
  const double across = std::sqrt(rem > 0.0 ? rem : 0.0);
  const double ux = bx / len;
  const double uy = by / len;
  outx = p0x + along * ux + side * across * (-uy);
  outy = p0y + along * uy + side * across * ux;
}

// Breadth-first unfolding of a regular (ny, nx) surface grid from seed cell (si, sj),
// matching tatbot_motion.surface.unfold's exact triangle order and vertex placement.
inline void unfold_grid_impl(const double* p3, int ny, int nx, int si, int sj, double* placed) {
  const std::size_t n_verts = static_cast<std::size_t>(ny) * nx;
  const double nan_val = std::numeric_limits<double>::quiet_NaN();
  for (std::size_t idx = 0; idx < n_verts * 2; ++idx) {
    placed[idx] = nan_val;
  }

  auto v_off = [nx](int r, int c) -> std::size_t {
    return (static_cast<std::size_t>(r) * nx + c) * 2;
  };
  auto t_id = [nx](int i, int j, int k) -> std::size_t {
    return (static_cast<std::size_t>(i) * (nx - 1) + j) * 2 + k;
  };

  // Seed triangle: _cell(si, sj)[0] = ((si, sj), (si, sj + 1), (si + 1, sj))
  const std::size_t oa = v_off(si, sj);
  const std::size_t ob = v_off(si, sj + 1);
  const std::size_t oc = v_off(si + 1, sj);
  placed[oa] = 0.0;
  placed[oa + 1] = 0.0;
  const double ab = dist3(p3, nx, si, sj, si, sj + 1);
  placed[ob] = ab;
  placed[ob + 1] = 0.0;
  place_apex(placed[oa], placed[oa + 1], placed[ob], placed[ob + 1],
             dist3(p3, nx, si, sj, si + 1, sj),
             dist3(p3, nx, si, sj + 1, si + 1, sj),
             +1.0, placed[oc], placed[oc + 1]);

  const int cy = ny - 1;
  const int cx = nx - 1;
  std::vector<uint8_t> seen(static_cast<std::size_t>(cy) * cx * 2, 0);
  seen[t_id(si, sj, 0)] = 1;

  struct Tri {
    int i, j, k;
  };
  std::deque<Tri> queue;
  queue.push_back({si, sj, 0});
  queue.push_back({si, sj, 1});

  auto visit_edge = [&](int e0r, int e0c, int e1r, int e1c, int othr, int othc,
                        int ni, int nj, int nk, int newr, int newc) {
    if (ni < 0 || ni >= cy || nj < 0 || nj >= cx) {
      return;
    }
    const std::size_t id = t_id(ni, nj, nk);
    if (seen[id]) {
      return;
    }
    seen[id] = 1;
    const std::size_t on = v_off(newr, newc);
    if (std::isnan(placed[on])) {
      const std::size_t o0 = v_off(e0r, e0c);
      const std::size_t o1 = v_off(e1r, e1c);
      const std::size_t oo = v_off(othr, othc);
      const double ax = placed[o1] - placed[o0];
      const double ay = placed[o1 + 1] - placed[o0 + 1];
      const double bx = placed[oo] - placed[o0];
      const double by = placed[oo + 1] - placed[o0 + 1];
      const double cross = ax * by - ay * bx;
      const double side = (cross > 0.0) ? -1.0 : ((cross < 0.0) ? 1.0 : 1.0);
      place_apex(placed[o0], placed[o0 + 1], placed[o1], placed[o1 + 1],
                 dist3(p3, nx, e0r, e0c, newr, newc),
                 dist3(p3, nx, e1r, e1c, newr, newc),
                 side, placed[on], placed[on + 1]);
    }
    queue.push_back({ni, nj, nk});
  };

  while (!queue.empty()) {
    const Tri t = queue.front();
    queue.pop_front();
    const int i = t.i;
    const int j = t.j;
    if (t.k == 0) {
      // tri = ((i, j), (i, j+1), (i+1, j))
      // Edge 0: ((i, j), (i, j+1)), other=(i+1, j) -> neighbor (i-1, j, 1), new=(i-1, j+1)
      visit_edge(i, j, i, j + 1, i + 1, j, i - 1, j, 1, i - 1, j + 1);
      // Edge 1: ((i, j+1), (i+1, j)), other=(i, j) -> neighbor (i, j, 1), new=(i+1, j+1)
      visit_edge(i, j + 1, i + 1, j, i, j, i, j, 1, i + 1, j + 1);
      // Edge 2: ((i+1, j), (i, j)), other=(i, j+1) -> neighbor (i, j-1, 1), new=(i+1, j-1)
      visit_edge(i + 1, j, i, j, i, j + 1, i, j - 1, 1, i + 1, j - 1);
    } else {
      // tri = ((i+1, j+1), (i+1, j), (i, j+1))
      // Edge 0: ((i+1, j+1), (i+1, j)), other=(i, j+1) -> neighbor (i+1, j, 0), new=(i+2, j)
      visit_edge(i + 1, j + 1, i + 1, j, i, j + 1, i + 1, j, 0, i + 2, j);
      // Edge 1: ((i+1, j), (i, j+1)), other=(i+1, j+1) -> neighbor (i, j, 0), new=(i, j)
      visit_edge(i + 1, j, i, j + 1, i + 1, j + 1, i, j, 0, i, j);
      // Edge 2: ((i, j+1), (i+1, j+1)), other=(i+1, j) -> neighbor (i, j+1, 0), new=(i, j+2)
      visit_edge(i, j + 1, i + 1, j + 1, i + 1, j, i, j + 1, 0, i, j + 2);
    }
  }
}

}  // namespace tatbot_motion
