"""Shared 3D fiducial quad lift-filter contract (`constellation_observer.py` <-> `tatbot_sim2`).

Pure stdlib so `tatbot_contracts`, `scripts/vision/constellation_observer.py` (running in
the observer venv on the overhead-camera node), and `tatbot_sim2.stickers` enforce the exact
same 3D sticker acceptance geometry without drift.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

ARM_RADIUS_M = 0.08
MAX_EDGE_ASPECT = 1.75
MAX_CORNER_PLANE_DISTANCE_M = 0.001
MIN_SIDE_PX = 6.0
EDGE_MIN_FACTOR = 0.70
EDGE_MAX_FACTOR = 1.40
EDGE_FLOOR_M = 0.004
DEFAULT_EDGE_SIZES_M: tuple[float, ...] = (0.012, 0.020)
DEPTH_WINDOW_HALF_PX = 7
DEPTH_COMPACT_RETRY_HALF_PX = 3
DEPTH_BAND_M = 0.01
DEPTH_MIN_MIRRORED_PX = 15
# A sticker the centred windows do not lift is read again from its own pixels this near each corner, within this of
# their slope (`skin_read.own_corner_depth`).
DEPTH_OWN_RADIUS_PX = 6.0
DEPTH_OWN_BAND_M = 0.0015


def edge_bounds_for_sizes(edge_sizes_m: Sequence[float] | None = None) -> tuple[float, float]:
    """Return `(lo_m, hi_m)` accepted lifted 3D edge lengths for the configured sticker sizes."""
    sizes = [float(v) for v in (edge_sizes_m or DEFAULT_EDGE_SIZES_M) if float(v) > 0.0]
    if not sizes:
        sizes = list(DEFAULT_EDGE_SIZES_M)
    return (max(EDGE_FLOOR_M, min(sizes) * EDGE_MIN_FACTOR), max(sizes) * EDGE_MAX_FACTOR)


def _largest_off_diagonal(a: list[list[float]]) -> tuple[int, int, float]:
    """Indices and magnitude of the largest off-diagonal entry of a 3x3 symmetric matrix."""
    p, q, best = 0, 1, abs(a[0][1])
    for i, j in ((0, 2), (1, 2)):
        val = abs(a[i][j])
        if val > best:
            p, q, best = i, j, val
    return p, q, best


def _apply_jacobi_rotation(a: list[list[float]], v: list[list[float]], p: int, q: int) -> None:
    """Zero ``a[p][q]`` with one Jacobi rotation and carry it into the eigenvector columns of ``v``."""
    diff = a[q][q] - a[p][p]
    tau = diff / (2.0 * a[p][q])
    t = (1.0 if tau >= 0.0 else -1.0) / (abs(tau) + math.hypot(1.0, tau))
    c = 1.0 / math.hypot(1.0, t)
    s = t * c
    app, aqq, apq = a[p][p], a[q][q], a[p][q]
    a[p][p] = app - t * apq
    a[q][q] = aqq + t * apq
    a[p][q] = a[q][p] = 0.0
    for r in range(3):
        if r != p and r != q:
            arp, arq = a[r][p], a[r][q]
            a[r][p] = a[p][r] = c * arp - s * arq
            a[r][q] = a[q][r] = s * arp + c * arq
    for r in range(3):
        vrp, vrq = v[r][p], v[r][q]
        v[r][p] = c * vrp - s * vrq
        v[r][q] = s * vrp + c * vrq


def _jacobi_smallest_eigenvector_3x3(mat: list[list[float]]) -> tuple[float, float, float]:
    """Unit eigenvector for the smallest eigenvalue of a 3x3 real symmetric matrix."""
    a = [row[:] for row in mat]
    v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    for _ in range(18):
        p, q, best = _largest_off_diagonal(a)
        if best <= 1e-18:
            break
        _apply_jacobi_rotation(a, v, p, q)
    idx = min(range(3), key=lambda k: a[k][k])
    nx, ny, nz = v[0][idx], v[1][idx], v[2][idx]
    norm = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
    return (nx / norm, ny / norm, nz / norm)


def _centred_scatter(
    pts: list[tuple[float, float, float]],
) -> tuple[list[tuple[float, float, float]], list[list[float]]]:
    """Points about their mean, and the symmetric scatter of those offsets (not divided by the count)."""
    count = len(pts)
    mx = sum(p[0] for p in pts) / count
    my = sum(p[1] for p in pts) / count
    mz = sum(p[2] for p in pts) / count
    centered = [(p[0] - mx, p[1] - my, p[2] - mz) for p in pts]
    cov = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    for x, y, z in centered:
        cov[0][0] += x * x
        cov[0][1] += x * y
        cov[0][2] += x * z
        cov[1][1] += y * y
        cov[1][2] += y * z
        cov[2][2] += z * z
    cov[1][0], cov[2][0], cov[2][1] = cov[0][1], cov[0][2], cov[1][2]
    return centered, cov


def max_corner_plane_distance_m(pts_world: Sequence[Sequence[float]]) -> float:
    """Return max orthogonal distance (m) of 4 lifted 3D corners from their least-squares plane."""
    pts = [(float(p[0]), float(p[1]), float(p[2])) for p in pts_world]
    if len(pts) < 4:
        return 0.0
    centered, cov = _centred_scatter(pts)
    nx, ny, nz = _jacobi_smallest_eigenvector_3x3(cov)
    return max(abs(x * nx + y * ny + z * nz) for x, y, z in centered)


def _quad_edge_lengths(pts: list[tuple[float, float, float]]) -> list[float]:
    """Length of each side of a 4-corner quad, in corner order."""
    return [
        math.sqrt(
            (pts[(i + 1) % 4][0] - pts[i][0]) ** 2
            + (pts[(i + 1) % 4][1] - pts[i][1]) ** 2
            + (pts[(i + 1) % 4][2] - pts[i][2]) ** 2
        )
        for i in range(4)
    ]


def check_lifted_quad(
    pts_world: Sequence[Sequence[float]],
    edge_bounds: tuple[float, float] | None = None,
    *,
    max_edge_aspect: float = MAX_EDGE_ASPECT,
    max_plane_distance_m: float = MAX_CORNER_PLANE_DISTANCE_M,
) -> tuple[bool, str]:
    """Validate 4 lifted 3D quad corners against finiteness, edge bounds/aspect, and planarity."""
    if len(pts_world) != 4:
        return False, "bad_edge"
    pts: list[tuple[float, float, float]] = []
    for p in pts_world:
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            return False, "nonfinite"
        pts.append((x, y, z))
    edges = _quad_edge_lengths(pts)
    min_e, max_e = min(edges), max(edges)
    lo_m, hi_m = edge_bounds if edge_bounds is not None else edge_bounds_for_sizes()
    if min_e < lo_m or max_e > hi_m or (max_e / max(min_e, 1e-9)) > max_edge_aspect:
        return False, "bad_edge"
    if max_corner_plane_distance_m(pts) > max_plane_distance_m:
        return False, "nonplanar"
    return True, "ok"
