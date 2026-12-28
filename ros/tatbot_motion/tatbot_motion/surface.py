"""A page that may bend: its base plane, a smooth height field over it, and the print's chart on it.

The flat page every plan used (`base_from_page`, z out of the paper) stays the base. Over it a height h(x, y) along its
normal gives the surface; h = 0 is the plane. The field is a cubic spline on a regular grid of knots, fitted to
measured points (the wrist gauge's holds and the depth around them) with a penalty on its bending. How stiff it is
comes from the points themselves: the stiffest surface that still predicts measurements it was not shown. So it
follows whatever the skin does where it was measured (a crest, a trough, a saddle), stays smooth through their noise,
and runs on as a plane where nothing was measured. Nothing in it names a shape.

A print transferred onto gently curved skin wraps it without stretching, so the print's own millimetres (u, v), the
coordinates every design is placed in, are arc lengths on the surface, not its shadow on the base plane: the chart
maps one to the other by unfolding the surface from the page's centre, triangle by triangle from its edge lengths
alone (Inkmap's intrinsic unfold, web/inkmap/src/core/unfold.ts, on a regular grid). On the plane the chart is the
identity, so a flat page plans exactly as before.

Stdlib and numpy only, but for a fit's solve (scipy's banded Cholesky, _Normal.solve).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

try:
    from . import _native as _native_mod
except ImportError:
    _native_mod = None

CHART_STEP_M = 0.001      # the chart's grid spacing
CHART_MARGIN_M = 0.005    # the chart covers the fitted region and this much around it
FOOT_ITERATIONS = 30      # PageSurface.foot's fixed point, until it moves less than FOOT_TOL_M: three left a point 10 mm
FOOT_TOL_M = 1e-7         # over a 35 mm forearm's flank, 10 mm off the crest, 0.2 mm from its foot
ALONG_MIN_COS = 0.2       # PageSurface.along's slant floor: floors -normal @ d at 0.2 (~78 deg from the normal, ~12 deg from the surface)
KNOT_M = 0.004            # the field's knots are at most this far apart: a bend of 10 mm radius is met within 0.01 mm
STIFFNESS = tuple(10.0 ** e for e in range(4, -7, -1))   # the bending penalties a fit chooses among, stiffest first
STIFF_ENOUGH = 1.1        # ... the stiffest whose held-out error is within this of the best one's
TWO_HOLDS_STIFFNESS = 1.0   # ... and two holds choose none softer: each is predicted from the other's ring alone, the
                            # rings overlap so a few decades predict them alike, and neither holds the skin between the
                            # tips that the strokes are drawn on (fit_fields)
FOLDS = 5                 # the parts the points are held out in, one at a time, to choose it
EXTENT = (-0.05, -0.08, 0.05, 0.08)


def _blank(extent) -> HeightField:
    """The flat field over an extent (each side at least a knot wide), its knots at most KNOT_M apart."""
    lo, hi = np.asarray(extent[:2], float), np.asarray(extent[2:], float)
    lo, hi = np.minimum(lo, (lo + hi - KNOT_M) / 2), np.maximum(hi, (lo + hi + KNOT_M) / 2)
    nx, ny = (max(1, int(np.ceil(span / KNOT_M - 1e-9))) for span in hi - lo)
    return HeightField((*map(float, lo), *map(float, hi)), np.zeros((ny + 3, nx + 3)))


def _spline(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The four uniform cubic B-splines over a cell at t in [0, 1]: (N, 4) values and (N, 4) d/dt."""
    s = 1.0 - t
    value = np.stack([s ** 3, 3 * t ** 3 - 6 * t ** 2 + 4, -3 * t ** 3 + 3 * t ** 2 + 3 * t + 1, t ** 3], axis=1) / 6.0
    slope = np.stack([-s ** 2, 3 * t ** 2 - 4 * t, -3 * t ** 2 + 2 * t + 1, t ** 2], axis=1) / 2.0
    return value, slope


@dataclass
class HeightField:
    """h(x, y) in page metres: a cubic spline whose (ny + 3, nx + 3) coefficients stand on a regular grid of knots
    over `extent`. Past the extent it runs on as the plane it left along."""

    extent: tuple[float, float, float, float] = EXTENT   # xmin, ymin, xmax, ymax of the spline grid
    coeffs: np.ndarray = field(default_factory=lambda: np.zeros((4, 4)))
    stiffness: float = 0.0   # the bending penalty its fit chose (STIFFNESS); 0: not fitted
    support_extent: tuple[float, float, float, float] | None = None   # measured-data support when wider grid is used

    @property
    def measured_extent(self) -> tuple[float, float, float, float]:
        """Measured-data support rectangle (xmin, ymin, xmax, ymax); defaults to `extent` when not separately bounded."""
        return self.extent if self.support_extent is None else self.support_extent

    @property
    def flat(self) -> bool:
        return not np.any(self.coeffs)

    def _cells(self, xy) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Per point: the first coefficient (iy, ix) of the sixteen that reach it, and their (N, 4, 4) weights for
        h, dh/dx and dh/dy. A point past the extent takes the plane the field leaves its edge along."""
        xy = np.atleast_2d(np.asarray(xy, float))
        lo, hi = np.asarray(self.extent[:2]), np.asarray(self.extent[2:])
        n = np.array(self.coeffs.shape[::-1]) - 3
        step = (hi - lo) / n
        inside = np.clip(xy, lo, hi)
        at = (inside - lo) / step
        cell = np.minimum(at.astype(int), n - 1)
        (bx, dx), (by, dy) = _spline(at[:, 0] - cell[:, 0]), _spline(at[:, 1] - cell[:, 1])
        along_x = by[:, :, None] * dx[:, None, :] / step[0]
        along_y = dy[:, :, None] * bx[:, None, :] / step[1]
        past = (xy - inside)[:, :, None, None]
        return cell[:, 1], cell[:, 0], by[:, :, None] * bx[:, None, :] + past[:, 0] * along_x + past[:, 1] * along_y, \
            along_x, along_y

    def _patch(self, iy, ix) -> np.ndarray:
        four = np.arange(4)
        return self.coeffs[iy[:, None, None] + four[None, :, None], ix[:, None, None] + four[None, None, :]]

    def value_and_gradient(self, xy) -> tuple[np.ndarray, np.ndarray]:
        """(N,) heights and (N, 2) (dh/dx, dh/dy) in one spline lookup."""
        iy, ix, weights, along_x, along_y = self._cells(xy)
        patch = self._patch(iy, ix)
        h = np.einsum("nab,nab->n", patch, weights)
        g = np.stack([np.einsum("nab,nab->n", patch, along_x), np.einsum("nab,nab->n", patch, along_y)], axis=1)
        return h, g

    def __call__(self, xy) -> np.ndarray:
        iy, ix, weights, _, _ = self._cells(xy)
        return np.einsum("nab,nab->n", self._patch(iy, ix), weights)

    def gradient(self, xy) -> np.ndarray:
        """(N, 2) dh/dx, dh/dy."""
        iy, ix, _, along_x, along_y = self._cells(xy)
        patch = self._patch(iy, ix)
        return np.stack([np.einsum("nab,nab->n", patch, along_x), np.einsum("nab,nab->n", patch, along_y)], axis=1)

    def rows(self, xy) -> tuple[np.ndarray, np.ndarray]:
        """What gives h at points from the raveled coefficients: per point the sixteen coefficients that reach it,
        (N, 16) their indices and (N, 16) their weights."""
        iy, ix, weights, _, _ = self._cells(xy)
        four, width = np.arange(4), self.coeffs.shape[1]
        columns = (iy[:, None, None] + four[None, :, None]) * width + ix[:, None, None] + four[None, None, :]
        return columns.reshape(len(iy), 16), weights.reshape(len(iy), 16)

    def bending(self) -> np.ndarray:
        """The quadratic form of the field's bending over its extent in its raveled coefficients (the thin plate's
        h_xx^2 + 2 h_xy^2 + h_yy^2, by the coefficients' differences): zero on every plane."""
        rows, columns = self.coeffs.shape
        step = (np.asarray(self.extent[2:]) - np.asarray(self.extent[:2])) / (np.array([columns, rows]) - 3)

        def squared(n: int, order: int) -> np.ndarray:   # D'D of the order's differences over n coefficients
            d = np.diff(np.eye(n), order, axis=0)
            return d.T @ d
        # (A kron B)'(A kron B) = A'A kron B'B: the forms' own products, never the whole differences' (1.7 s a
        # field of 1584 coefficients, and a fit made it again for every hold it held out)
        return (np.kron(np.eye(rows), squared(columns, 2)) / step[0] ** 4
                + 2.0 * np.kron(squared(rows, 1), squared(columns, 1)) / (step[0] * step[1]) ** 2
                + np.kron(squared(rows, 2), np.eye(columns)) / step[1] ** 4)

    def as_dict(self) -> dict:
        out = {"extent": [float(v) for v in self.extent], "coeffs": self.coeffs.tolist(), "stiffness": self.stiffness}
        if self.support_extent is not None:
            out["support_extent"] = [float(v) for v in self.support_extent]
        return out

    @classmethod
    def from_dict(cls, data: dict) -> HeightField:
        """A field as_dict wrote. A page recorded before the spline holds a polynomial ("degree"): it is read as
        the spline through that polynomial over its extent."""
        extent = tuple(float(v) for v in data["extent"])
        raw_support = data.get("support_extent")
        support_extent = None if raw_support is None else tuple(float(v) for v in raw_support)
        if "degree" not in data:
            return cls(extent, np.asarray(data["coeffs"], float), float(data.get("stiffness", 0.0)),
                       support_extent=support_extent)
        xy = np.stack(np.meshgrid(np.arange(extent[0], extent[2] + CHART_STEP_M, CHART_STEP_M),
                                  np.arange(extent[1], extent[3] + CHART_STEP_M, CHART_STEP_M)), -1).reshape(-1, 2)
        x, y = (xy / float(data["scale"])).T
        terms = [(i, d - i) for d in range(int(data["degree"]) + 1) for i in range(d, -1, -1)]
        h = sum(c * x ** i * y ** j for c, (i, j) in zip(data["coeffs"], terms, strict=True))
        return fit_height(np.c_[xy, h], extent=extent, stiffness=STIFFNESS[-1], min_points=1)


class _Normal:
    """fit_fields' weighted normal equations: a point's height is sixteen of its field's coefficients (column,
    weight) and the unknowns every point may share, and the fields' bending is penalised."""

    def __init__(self, z, weights, fields, extra=None, extra_penalty=None):
        self.z, self.w = np.asarray(z, float), np.asarray(weights, float)
        self.extra = np.zeros((len(self.z), 0)) if extra is None else np.asarray(extra, float)
        self.extra_penalty = None if extra_penalty is None else np.asarray(extra_penalty, float)
        if self.extra_penalty is not None and self.extra_penalty.shape != (self.extra.shape[1], self.extra.shape[1]):
            raise ValueError(f"extra_penalty shape {self.extra_penalty.shape} does not match "
                             f"{self.extra.shape[1]} shared unknowns")
        self.blank = [_blank(extent) for _, _, extent in fields]
        self.start = np.cumsum([0] + [f.coeffs.size for f in self.blank])
        self.size = self.start[-1] + self.extra.shape[1]
        self.column, self.weight = np.zeros((len(self.z), 16), int), np.zeros((len(self.z), 16))
        self.bend = np.zeros((self.size, self.size))
        for k, ((rows, xy, _), f) in enumerate(zip(fields, self.blank, strict=True)):
            self.column[rows], self.weight[rows] = f.rows(xy)
            self.column[rows] += self.start[k]
            self.bend[self.start[k]:self.start[k + 1], self.start[k]:self.start[k + 1]] = f.bending()
        # a coefficient meets, in a point or in the bending, only those within three rows of knots of it
        self.band = min(self.start[-1] - 1, max(3 * f.coeffs.shape[1] + 3 for f in self.blank))

    def normal(self, rows):
        """The weighted normal equations of the points `rows`: (gram, right side, z's own square)."""
        n = self.start[-1]
        c, v, e, zw = self.column[rows], self.weight[rows], self.extra[rows], self.z[rows] * self.w[rows]
        vw = v * self.w[rows, None]
        gram = np.zeros((self.size, self.size))
        pairs = (c[:, :, None] * n + c[:, None, :]).ravel()
        gram[:n, :n] = np.bincount(pairs, (vw[:, :, None] * v[:, None, :]).ravel(), n ** 2).reshape(n, n)
        rhs = np.r_[np.bincount(c.ravel(), (v * zw[:, None]).ravel(), n), e.T @ zw]
        for j in range(e.shape[1]):
            gram[:n, n + j] = gram[n + j, :n] = np.bincount(c.ravel(), (vw * e[:, j, None]).ravel(), n)
        gram[n:, n:] = e.T @ (e * self.w[rows, None])
        return gram, rhs, float(self.z[rows] @ zw)

    def solve(self, gram, rhs, rho):
        """The coefficients and shared unknowns under the bending penalty `rho`. The ridge only names an answer
        where neither a point nor the bending reaches. The fields' block is banded and the shared unknowns border
        it: a banded Cholesky and the border's Schur complement, 10 ms for a field of 1584 coefficients the dense
        solve took 0.6 s over; that solve still answers a system the Cholesky finds not positive definite."""
        from scipy.linalg import cho_solve_banded, cholesky_banded

        n, trace = self.start[-1], np.trace(gram)
        a = gram + rho * trace / max(np.trace(self.bend), 1e-300) * self.bend
        a[np.diag_indices_from(a)] += 1e-12 * trace / len(rhs)
        if self.extra_penalty is not None:
            a[n:, n:] += self.extra_penalty
        lower = np.zeros((self.band + 1, n))
        for k in range(self.band + 1):
            lower[k, :n - k] = np.diagonal(a[:n, :n], -k)
        try:
            inner = cho_solve_banded((cholesky_banded(lower, lower=True), True), np.c_[rhs[:n], a[:n, n:]])
        except np.linalg.LinAlgError:
            return np.linalg.solve(a, rhs)
        if n == self.size:
            return inner[:, 0]
        shared = np.linalg.solve(a[n:, n:] - a[n:, :n] @ inner[:, 1:], rhs[n:] - a[n:, :n] @ inner[:, 0])
        return np.r_[inner[:, 0] - inner[:, 1:] @ shared, shared]

    def kept(self, coeffs, keep, reject_m: float) -> np.ndarray:
        """Keep points with absolute residual below max(reject_m, 3 * 1.4826 * MAD), using residuals in `keep` for MAD."""
        r = self.z - np.einsum("nk,nk->n", self.weight, coeffs[self.column]) - self.extra @ coeffs[self.start[-1]:]
        mad = float(np.median(np.abs(r[keep] - np.median(r[keep]))))
        return np.abs(r) < max(reject_m, 3.0 * 1.4826 * mad)


def fit_fields(z, weights, fields, extra=None, *, groups=None, stiffness: float | None = None,
               min_stiffness: float | None = None, reject_m: float = 0.0008, rounds: int = 4,
               extra_penalty=None) -> tuple[list[HeightField], np.ndarray]:
    """Height fields through measured heights `z` (N,), robustly, with any unknowns that are linear in them.

    `fields`: [(rows, xy, extent)], one field per entry over the points `rows` (indices into z) at page (x, y).
    `extra` (N, E): columns of unknowns every point may share (a camera's turn: z = h(x, y) + extra @ e). Returns
    the fields and e. Optional `extra_penalty` (E, E) adds a quadratic prior e' P e to the shared unknowns' normal
    equations (None leaves the system untouched). The first round fits all points. Later rounds use the previous
    fit's residual cutoff (_Normal.kept). `weights` (N,) favour points measured better.

    The bending penalty is `stiffness`, or chosen: the points are held out a part at a time (`groups` (N,), the
    hold each came from, so that what one hold saw is predicted from the others; else at random) and the stiffest
    penalty that predicts them within STIFF_ENOUGH of the best is kept. With only one populated hold the fit
    holds out points within that hold. Two holds keep no softer penalty than TWO_HOLDS_STIFFNESS: what they chose
    below it was one hair's landing, not the skin's bend (a hold 0.07 mm later took a set-up from 1 to 0.1 and the skin
    between the tips 0.4 degrees, 2026-12-09); on the simulator's mounts it fitted two holds no further from the true
    skin. One penalty serves every field."""
    eq = _Normal(z, weights, fields, extra, extra_penalty=extra_penalty)
    z = eq.z
    fold = (np.random.default_rng(0).integers(0, FOLDS, len(z)) if groups is None
            else np.unique(np.asarray(groups), return_inverse=True)[1] % FOLDS)

    def choose(keep) -> float:
        parts = [eq.normal(mask) for k in range(FOLDS) if (mask := keep & (fold == k)).any()]
        if len(parts) < 2:
            rand = np.random.default_rng(0).integers(0, FOLDS, len(z))
            parts = [eq.normal(mask) for k in range(FOLDS) if (mask := keep & (rand == k)).any()]
        if len(parts) < 2:
            return STIFFNESS[0]
        gram, rhs = sum(p[0] for p in parts), sum(p[1] for p in parts)
        missed = []
        for rho in STIFFNESS:
            fits = [(eq.solve(gram - g, rhs - r, rho), g, r, zz) for g, r, zz in parts]
            # On a level skin the three terms of a squared residual can cancel to just below zero.
            missed.append(sum(max(zz - 2.0 * c @ r + c @ g @ c, 0.0) for c, g, r, zz in fits))
        rho = next(rho for rho, miss in zip(STIFFNESS, missed, strict=True) if miss <= STIFF_ENOUGH ** 2 * min(missed))
        floor = max(TWO_HOLDS_STIFFNESS if groups is not None and len(parts) == 2 else 0.0,
                    float(min_stiffness or 0.0))
        return max(rho, floor) if floor > 0.0 else rho

    keep = np.ones(len(z), bool)
    coeffs = np.zeros(eq.size)
    chosen = stiffness
    for r in range(rounds):
        if stiffness is None and (r == 0 or (r == 1 and chosen > 10.0 and not keep.all())):
            chosen = choose(keep)
        gram, rhs, _ = eq.normal(keep)
        coeffs = eq.solve(gram, rhs, chosen)
        keep = eq.kept(coeffs, keep, reject_m)
    out = [HeightField(f.extent, coeffs[eq.start[k]:eq.start[k + 1]].reshape(f.coeffs.shape), float(chosen))
           for k, f in enumerate(eq.blank)]
    return out, coeffs[eq.start[-1]:]


def held_out(points, weights, groups, height: HeightField, reject_m: float = 0.0008,
             rounds: int = 4) -> dict[int, HeightField]:
    """The field fit_height gives without each of `groups` (N,) in turn, over `height`'s extent at its stiffness:
    {group: the field the rest give}. The rest's normal equations are the whole set's less the group's own and less
    those of the few points a round leaves out, so a round is one solve: fitted afresh for each of 31 holds they
    took 100 s of a set-up's 128 s, the arm standing at its last hold (2026-11-15)."""
    pts, groups = np.asarray(points, float).reshape(-1, 3), np.asarray(groups)
    eq = _Normal(pts[:, 2], weights, [(np.arange(len(pts)), pts[:, :2], height.extent)])
    gram, rhs, _ = eq.normal(np.ones(len(pts), bool))
    out = {}
    for group in np.unique(groups):
        rest = groups != group
        if not rest.any():
            continue
        own, right, _ = eq.normal(~rest)
        keep = rest
        for _ in range(rounds):
            less, less_right, _ = eq.normal(rest & ~keep)
            coeffs = eq.solve(gram - own - less, rhs - right - less_right, height.stiffness)
            keep = rest & eq.kept(coeffs, keep, reject_m)
        out[int(group)] = HeightField(height.extent, coeffs.reshape(height.coeffs.shape), height.stiffness)
    return out


def fit_height(points, weights=None, *, extent=None, groups=None, stiffness: float | None = None,
               min_stiffness: float | None = None, min_points: int = 30, reject_m: float = 0.0008,
               rounds: int = 4) -> HeightField:
    """The height field through page-frame points (N, 3: x, y, height over the base plane): fit_fields with one
    field and nothing else unknown. Raises ValueError with too few points."""
    pts = np.asarray(points, float).reshape(-1, 3)
    if len(pts) < min_points:
        raise ValueError(f"{len(pts)} surface points: too few to fit a height field (at least {min_points})")
    if extent is None:
        extent = (*pts[:, :2].min(axis=0), *pts[:, :2].max(axis=0))
    w = np.ones(len(pts)) if weights is None else weights
    return fit_fields(pts[:, 2], w, [(np.arange(len(pts)), pts[:, :2], extent)], groups=groups, stiffness=stiffness,
                      min_stiffness=min_stiffness, reject_m=reject_m, rounds=rounds)[0][0]


@dataclass
class Chart:
    """The print's (u, v) on the base plane's (x, y): U, V sampled on a regular grid over the height field's extent
    (the unfolded position of each grid vertex). Identity when the field is flat."""

    x0: float
    y0: float
    step: float
    u: np.ndarray   # (ny, nx)
    v: np.ndarray

    def to_chart(self, xy) -> np.ndarray:
        """Base-plane (x, y) -> print (u, v), bilinear on the grid; outside it, the identity plus the edge's offset."""
        xy = np.atleast_2d(np.asarray(xy, float))
        fx = np.clip((xy[:, 0] - self.x0) / self.step, 0.0, self.u.shape[1] - 1.000001)
        fy = np.clip((xy[:, 1] - self.y0) / self.step, 0.0, self.u.shape[0] - 1.000001)
        ix, iy = fx.astype(int), fy.astype(int)
        ax, ay = fx - ix, fy - iy

        def bilinear(grid):
            return ((1 - ax) * (1 - ay) * grid[iy, ix] + ax * (1 - ay) * grid[iy, ix + 1]
                    + (1 - ax) * ay * grid[iy + 1, ix] + ax * ay * grid[iy + 1, ix + 1])
        cx = self.x0 + fx * self.step
        cy = self.y0 + fy * self.step
        return np.stack([bilinear(self.u) + xy[:, 0] - cx, bilinear(self.v) + xy[:, 1] - cy], axis=1)

    def to_plane(self, uv, iterations: int = 8) -> np.ndarray:
        """Print (u, v) -> base-plane (x, y): to_chart inverted by fixed-point iteration (the chart is near the
        identity: a slope of 0.3 shortens it ~5%)."""
        uv = np.atleast_2d(np.asarray(uv, float))
        xy = uv.copy()
        for _ in range(iterations):
            xy = xy + (uv - self.to_chart(xy))
        return xy


def _unfold_grid_py(p3: np.ndarray, si: int, sj: int) -> np.ndarray:
    ny, nx = p3.shape[:2]
    placed = np.full((ny, nx, 2), np.nan)

    def dist(a, b):
        return float(np.linalg.norm(p3[a] - p3[b]))

    a, b, c = _cell(si, sj)[0]
    placed[a] = (0.0, 0.0)
    ab = dist(a, b)
    placed[b] = (ab, 0.0)
    placed[c] = _apex(placed[a], placed[b], dist(a, c), dist(b, c), side=+1.0)
    queue = deque([(si, sj, 0), (si, sj, 1)])
    seen = {(si, sj, 0)}
    while queue:
        i, j, k = queue.popleft()
        tri = _cell(i, j)[k]
        for e0, e1, other in ((tri[0], tri[1], tri[2]), (tri[1], tri[2], tri[0]), (tri[2], tri[0], tri[1])):
            for ni, nj, nk in _across(e0, e1, ny, nx):
                if (ni, nj, nk) in seen:
                    continue
                seen.add((ni, nj, nk))
                new = [v for v in _cell(ni, nj)[nk] if v not in (e0, e1)][0]
                if np.isnan(placed[new][0]):
                    side = -np.sign(_cross(placed[e1] - placed[e0], placed[other] - placed[e0])) or 1.0
                    placed[new] = _apex(placed[e0], placed[e1], dist(e0, new), dist(e1, new), side=side)
                queue.append((ni, nj, nk))
    return placed


def unfold(height: HeightField, step: float = CHART_STEP_M, margin: float = CHART_MARGIN_M) -> Chart:
    """The chart by unfolding the surface over a grid from the vertex nearest the page's origin: the seed's first
    triangle laid flat with its first edge along +x, then breadth first every triangle across a placed edge, its
    third vertex placed from the edge's two by its 3D edge lengths, on the far side from the triangle already there.
    A vertex keeps the first place it got (nearest the seed). Exact on a developable surface; on a doubly curved one
    the walk's paths disagree by the curvature they enclose (millimetres over a palm), which is the print's own
    stretch there."""
    xmin, ymin, xmax, ymax = height.extent
    xs = np.arange(min(xmin, 0.0) - margin, max(xmax, 0.0) + margin + step / 2, step)
    ys = np.arange(min(ymin, 0.0) - margin, max(ymax, 0.0) + margin + step / 2, step)
    gx, gy = np.meshgrid(xs, ys)
    if height.flat:
        return Chart(float(xs[0]), float(ys[0]), step, gx.copy(), gy.copy())
    ny, nx = gx.shape
    z = height(np.stack([gx.ravel(), gy.ravel()], axis=1)).reshape(ny, nx)
    p3 = np.ascontiguousarray(np.stack([gx, gy, z], axis=-1), dtype=np.float64)
    si, sj = int(np.argmin(np.abs(ys))), int(np.argmin(np.abs(xs)))
    si, sj = min(si, ny - 2), min(sj, nx - 2)
    if _native_mod is not None and hasattr(_native_mod, "unfold_grid"):
        placed = _native_mod.unfold_grid(p3, si, sj)
    else:
        placed = _unfold_grid_py(p3, si, sj)
    # the seed vertex sits at the grid point nearest the origin: shift so that (0, 0) maps to (0, 0)
    offset = np.array([xs[sj], ys[si]])
    u = placed[..., 0] + offset[0]
    v = placed[..., 1] + offset[1]
    chart = Chart(float(xs[0]), float(ys[0]), step, u, v)
    zero = chart.to_chart([[0.0, 0.0]])[0]
    chart.u, chart.v = u - zero[0], v - zero[1]
    return chart


def _cross(a, b) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _apex(p0, p1, d0: float, d1: float, side: float) -> np.ndarray:
    """The point d0 from p0 and d1 from p1, on `side` (+1 left of p0 -> p1)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    base = p1 - p0
    length = float(np.linalg.norm(base))
    along = (d0 * d0 - d1 * d1 + length * length) / (2.0 * length)
    across = np.sqrt(max(d0 * d0 - along * along, 0.0))
    unit = base / length
    return p0 + along * unit + side * across * np.array([-unit[1], unit[0]])


def _cell(i, j):
    """The grid cell (i, j)'s two triangles, as vertex index triples."""
    return [((i, j), (i, j + 1), (i + 1, j)), ((i + 1, j + 1), (i + 1, j), (i, j + 1))]


def _across(e0, e1, ny, nx):
    """The triangles (cell i, j, which) that share the edge e0-e1."""
    out = []
    for i in range(min(e0[0], e1[0]) - 1, max(e0[0], e1[0]) + 1):
        for j in range(min(e0[1], e1[1]) - 1, max(e0[1], e1[1]) + 1):
            if 0 <= i < ny - 1 and 0 <= j < nx - 1:
                out += [(i, j, k) for k, tri in enumerate(_cell(i, j)) if e0 in tri and e1 in tri]
    return out


class PageSurface:
    """The page a plan draws on: `base_from_page` (the page pose, z out of the paper) and a height field over it,
    with the print's chart. Every point is given in print coordinates (u, v), as stroke points are."""

    def __init__(self, base_from_page, height: HeightField | None = None, chart: Chart | None = None):
        self.base = np.asarray(base_from_page, float)
        r = self.base[:3, :3]
        self._page_from_base = np.eye(4)
        self._page_from_base[:3, :3] = r.T
        self._page_from_base[:3, 3] = -(r.T @ self.base[:3, 3])
        self.height = height or HeightField()
        self.chart = chart if chart is not None else unfold(self.height)

    @property
    def flat(self) -> bool:
        return self.height.flat

    def moved(self, base_from_page) -> PageSurface:
        """The same surface carried rigidly with its page (a followed slide, a resumed page)."""
        return PageSurface(base_from_page, self.height, self.chart)

    def normals_page(self, xy) -> np.ndarray:
        """(N, 3) unit normals in the page frame at base-plane points."""
        g = self.height.gradient(xy)
        n = np.column_stack([-g[:, 0], -g[:, 1], np.ones(len(g))])
        return n / np.linalg.norm(n, axis=1, keepdims=True)

    def lift_local(self, uv) -> tuple[np.ndarray, np.ndarray]:
        """((N, 3) page-frame surface points over print points uv, (N, 3) page-frame unit normals)."""
        xy = self.chart.to_plane(uv)
        h, g = self.height.value_and_gradient(xy)
        n = np.column_stack([-g[:, 0], -g[:, 1], np.ones(len(g))])
        n = n / np.linalg.norm(n, axis=1, keepdims=True)
        return np.column_stack([xy, h]), n

    def lift(self, uv, offset_m=0.0) -> tuple[np.ndarray, np.ndarray]:
        """((N, 3) base points `offset_m` (one, or one per point) along the surface's normal over print points uv,
        (N, 3) base unit normals)."""
        local, n = self.lift_local(uv)
        if not (isinstance(offset_m, (int, float)) and offset_m == 0.0):
            local = local + np.asarray(offset_m, float).reshape(-1, 1) * n
        return (local @ self.base[:3, :3].T + self.base[:3, 3]), n @ self.base[:3, :3].T

    def contains(self, point_base) -> bool:
        """True when `point_base` lies over the fitted height field's measured support extent."""
        local = self._page_from_base @ np.r_[np.asarray(point_base, float), 1.0]
        x0, y0, x1, y1 = self.height.measured_extent
        return bool(np.isfinite(local[:3]).all() and x0 <= local[0] <= x1 and y0 <= local[1] <= y1)

    def height_over(self, point_base) -> tuple[float, np.ndarray]:
        """(a base point's height over the surface along the normal under it, that unit normal in the base). A point
        over the page's plane past the field's extent is measured from that plane: nothing was measured
        there, and at the arm's rest it put the pen under the standoff of a skin on a holder (2026-10-08)."""
        local = self._page_from_base @ np.r_[np.asarray(point_base, float), 1.0]
        x0, y0, x1, y1 = self.height.extent
        if not self.flat and not (x0 <= local[0] <= x1 and y0 <= local[1] <= y1):
            return float(local[2]), self.base[:3, 2].copy()
        _, gap, normal = self.foot(point_base)
        return gap, normal

    def heights_over(self, points_base) -> np.ndarray:
        """height_over's heights for base points (N, 3), their feet found together."""
        local = self._local(points_base)
        x0, y0, x1, y1 = self.height.extent
        on = self.flat | ((x0 <= local[:, 0]) & (local[:, 0] <= x1) & (y0 <= local[:, 1]) & (local[:, 1] <= y1))
        gaps = local[:, 2].copy()
        gaps[on] = self._feet(local[on])[1]
        return gaps

    def heights_over_extrapolated(self, points_base) -> np.ndarray:
        """Normal heights over the surface for base points (N, 3): identical to `heights_over` inside
        `self.height.extent`, and outside `extent` evaluates normal height over the spline's linear tangent
        continuation `(local[:, 2] - h) / sqrt(1 + ||grad||^2)` instead of falling back to the flat `z = 0` plane."""
        pts = np.asarray(points_base, float)
        if pts.size == 0:
            return np.zeros(0, dtype=float)
        local = self._local(pts)
        finite = np.isfinite(local).all(axis=1)
        gaps = np.full(len(local), np.nan, dtype=float)
        if not np.any(finite):
            return gaps
        x0, y0, x1, y1 = self.height.extent
        on = finite & (self.flat | ((x0 <= local[:, 0]) & (local[:, 0] <= x1)
                                    & (y0 <= local[:, 1]) & (local[:, 1] <= y1)))
        if np.any(on):
            gaps[on] = self._feet(local[on])[1]
        off = finite & ~on
        if np.any(off):
            h, g = self.height.value_and_gradient(local[off, :2])
            gaps[off] = (local[off, 2] - h) / np.sqrt(1.0 + np.sum(g ** 2, axis=1))
        return gaps

    def along(self, point_base, direction_base) -> tuple[np.ndarray, float]:
        """(the print point (u, v) where the line from a base point along `direction_base` meets the surface, the
        distance along it, m): a pen's foot down its own axis, where its needle comes down. The normal's foot of a pen
        tilted t to the skin lies height x tan(t) aside of it, and two estimates of the normal (the print's markers,
        the holds' field) that differ by a few degrees put a 10 mm hover's two feet 2.2 mm rms apart over a medium print
        on the curved mount, against 0.9 mm down the pen's axis (25 holds, 2026-11-19)."""
        p, d = np.asarray(point_base, float), np.asarray(direction_base, float)
        d = d / np.linalg.norm(d)
        if float(self.height_over(p)[1] @ d) > 0.0:   # either way along the line: toward the surface
            d = -d
        s = 0.0
        for _ in range(FOOT_ITERATIONS):   # step along the line by the height over the surface, over its slant
            gap, normal = self.height_over(p + s * d)
            step = gap / max(-float(normal @ d), ALONG_MIN_COS)
            s += step
            if abs(step) < FOOT_TOL_M:
                break
        return self.foot(p + s * d)[0], s

    def foot(self, point_base) -> tuple[np.ndarray, float, np.ndarray]:
        """(the print point (u, v) of the surface under a base point, along the surface's normal there; the point's
        height over it; that unit normal in the base). Far over a curved skin the fixed point below diverges: a tip
        42 mm over a forearm's field ran off its extent, and the height it brought back held a landing as one at the
        skin (2026-10-23). An iterate that runs away (non-finite, or ending off the fitted extent from a point
        over it, or wandering off the field from its chart margin) takes the field's nearest point instead (_nearest)."""
        xy, gap, n = self._feet(self._local(point_base))
        return self.chart.to_chart(xy)[0], float(gap[0]), n[0] @ self.base[:3, :3].T

    def _local(self, points_base) -> np.ndarray:   # base points, (N, 3) or one, in the page frame
        return np.atleast_2d(np.asarray(points_base, float)) @ self._page_from_base[:3, :3].T + self._page_from_base[:3, 3]

    def _feet(self, local: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """foot's fixed point for page-frame points (N, 3), each iterated until its own end: ((N, 2) the base-plane
        feet, (N,) the points' heights over them, (N, 3) the page-frame unit normals there)."""
        if self.flat and np.isfinite(local).all():
            return local[:, :2].copy(), local[:, 2].astype(float), np.broadcast_to([0.0, 0.0, 1.0], local.shape).copy()
        x0, y0, x1, y1 = self.height.extent
        ex_lo, ex_hi = np.array([x0, y0]), np.array([x1, y1])
        lo, hi = ex_lo - CHART_MARGIN_M, ex_hi + CHART_MARGIN_M

        def within(xy) -> np.ndarray:
            return np.all((lo <= xy) & (xy <= hi), axis=1)

        def in_extent(xy) -> np.ndarray:
            return np.all((ex_lo <= xy) & (xy <= ex_hi), axis=1)

        over, xy, going = in_extent(local[:, :2]), local[:, :2].copy(), np.ones(len(local), bool)
        collar = within(xy) & ~over
        settled = np.zeros(len(local), bool)
        left_chart = np.zeros(len(local), bool)
        with np.errstate(over="ignore", invalid="ignore"):   # a diverging iterate is caught below, not warned of
            for _ in range(FOOT_ITERATIONS):   # the foot of the normal through the point, from its shadow on the plane
                if not going.any():
                    break
                at, last = local[going], xy[going]
                h, g = self.height.value_and_gradient(last)
                n = np.column_stack([-g[:, 0], -g[:, 1], np.ones(len(g))])
                n /= np.linalg.norm(n, axis=1, keepdims=True)
                step = at[:, :2] - (at[:, 2] - h)[:, None] * n[:, :2] / np.maximum(n[:, 2], 1e-6)[:, None]
                moved = np.linalg.norm(step - last, axis=1)
                xy[going] = step
                settled[going] = moved < FOOT_TOL_M
                left_chart[going] |= ~within(step)
                going[going] = ~(settled[going] | ~np.isfinite(moved) | (over[going] & left_chart[going]))
        # past its extent the field is the plane it left along, where a runaway iterate can come to rest: a foot
        # there, from a point over the field, is not one
        # A shadow just outside the fitted edge can settle on either side of it.
        # A bounded iterate ending inside the fit keeps its precision even when it used the full budget.
        outside = ~in_extent(xy)
        runaway = (over & outside) | (collar & ~settled & (left_chart | outside))
        for i in np.flatnonzero(~np.isfinite(xy).all(axis=1) | runaway):
            xy[i] = self._nearest(local[i])
        n = self.normals_page(xy)
        return xy, np.einsum("ij,ij->i", local - np.c_[xy, self.height(xy)], n), n

    def _nearest(self, local) -> np.ndarray:
        """The base-plane point (x, y) of the field nearest a page-frame point, on a CHART_STEP_M grid over its
        fitted extent (a foot 0.7 mm off moves a 40 mm height by under 0.01 mm)."""
        x0, y0, x1, y1 = self.height.extent
        xs = np.linspace(x0, x1, max(2, int(np.ceil((x1 - x0) / CHART_STEP_M)) + 1))
        ys = np.linspace(y0, y1, max(2, int(np.ceil((y1 - y0) / CHART_STEP_M)) + 1))
        grid = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
        off = np.c_[grid, self.height(grid)] - np.asarray(local, float)[:3]
        return grid[int(np.argmin(np.einsum("ij,ij->i", off, off)))]

    def as_dict(self) -> dict:
        return {"height": self.height.as_dict()}

    @classmethod
    def from_dict(cls, base_from_page, data: dict) -> PageSurface:
        return cls(base_from_page, HeightField.from_dict(data["height"]))
