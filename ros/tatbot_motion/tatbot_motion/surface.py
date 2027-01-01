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

The native motion core fits the splines and performs held-out validation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import _kernels

CHART_STEP_M = 0.001      # the chart's grid spacing
CHART_MARGIN_M = 0.005    # the chart covers the fitted region and this much around it
EXTENT = (-0.05, -0.08, 0.05, 0.08)


@dataclass
class HeightField:
    """h(x, y) in page metres: a cubic spline whose (ny + 3, nx + 3) coefficients stand on a regular grid of knots
    over `extent`. Past the extent it runs on as the plane it left along."""

    extent: tuple[float, float, float, float] = EXTENT   # xmin, ymin, xmax, ymax of the spline grid
    coeffs: np.ndarray = field(default_factory=lambda: np.zeros((4, 4)))
    stiffness: float = 0.0   # the bending penalty its fit chose; 0: not fitted
    support_extent: tuple[float, float, float, float] | None = None   # measured-data support when wider grid is used

    def __post_init__(self):
        # A flat placeholder can have no complete cubic patch. Give it the
        # same single zero patch as HeightField() before computing knot steps.
        if self.coeffs.ndim != 2 or not self.coeffs.size:
            raise ValueError("a cubic height field needs at least 4x4 coefficients")
        if min(self.coeffs.shape) < 4:
            if not self.flat:
                raise ValueError("a cubic height field needs at least 4x4 coefficients")
            self.coeffs = np.zeros((4, 4))

    @property
    def measured_extent(self) -> tuple[float, float, float, float]:
        """Measured-data support rectangle (xmin, ymin, xmax, ymax); defaults to `extent` when not separately bounded."""
        return self.extent if self.support_extent is None else self.support_extent

    @property
    def flat(self) -> bool:
        return not np.any(self.coeffs)

    def value_and_gradient(self, xy) -> tuple[np.ndarray, np.ndarray]:
        """(N,) heights and (N, 2) (dh/dx, dh/dy) in one spline lookup."""
        pts = np.ascontiguousarray(np.atleast_2d(np.asarray(xy, float)), dtype=float)
        h, g = _kernels.native.heightfield_eval_grad(self.extent, np.ascontiguousarray(self.coeffs, float), pts)
        return np.asarray(h, float), np.asarray(g, float)

    def __call__(self, xy) -> np.ndarray:
        return self.value_and_gradient(xy)[0]

    def gradient(self, xy) -> np.ndarray:
        """(N, 2) dh/dx, dh/dy."""
        return self.value_and_gradient(xy)[1]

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
        return fit_height(np.c_[xy, h])


def fit_height(points) -> HeightField:
    """The height field through page-frame points (N, 3: x, y, height over the base plane), those far off it left out.
    Its bending penalty is the stiffest that still foretells the points held out of the fit. ValueError: too few points."""
    grid, coeffs, chosen = _kernels.native.fit_height(np.asarray(points, float).reshape(-1, 3))
    return HeightField(tuple(grid), np.array(coeffs), chosen)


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
        return np.asarray(
            _kernels.native.chart_to_chart(
                float(self.x0), float(self.y0), float(self.step),
                np.ascontiguousarray(self.u, float), np.ascontiguousarray(self.v, float),
                np.ascontiguousarray(xy, float),
            ),
            float,
        )

    def to_plane(self, uv, iterations: int = 8) -> np.ndarray:
        """Print (u, v) -> base-plane (x, y): to_chart inverted by fixed-point iteration (the chart is near the
        identity: a slope of 0.3 shortens it ~5%)."""
        uv = np.atleast_2d(np.asarray(uv, float))
        return np.asarray(
            _kernels.native.chart_to_plane(
                float(self.x0), float(self.y0), float(self.step),
                np.ascontiguousarray(self.u, float), np.ascontiguousarray(self.v, float),
                np.ascontiguousarray(uv, float), int(iterations),
            ),
            float,
        )


def unfold(height: HeightField, step: float = CHART_STEP_M, margin: float = CHART_MARGIN_M) -> Chart:
    """The chart by unfolding the surface over a grid from the vertex nearest the page's origin: the seed's first
    triangle laid flat with its first edge along +x, then breadth first every triangle across a placed edge, its
    third vertex placed from the edge's two by its 3D edge lengths, on the far side from the triangle already there.
    A vertex keeps the first place it got (nearest the seed). Exact on a developable surface; on a doubly curved one
    the walk's paths disagree by the curvature they enclose (millimetres over a palm), which is the print's own
    stretch there."""
    return Chart(*_kernels.native.unfold_chart(height.extent, height.coeffs, step, margin))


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

    def foot(self, point_base) -> tuple[np.ndarray, float, np.ndarray]:
        """(the print point (u, v) of the surface under a base point, along the surface's normal there; the point's
        height over it; that unit normal in the base). Far over a curved skin the fixed point below diverges: a tip
        42 mm over a forearm's field ran off its extent, and the height it brought back held a landing as one at the
        skin (2026-10-23). An iterate that runs away (non-finite, or ending off the fitted extent from a point
        over it, or wandering off the field from its chart margin) takes the field's nearest point instead."""
        xy, gap, n = self._feet(self._local(point_base))
        return self.chart.to_chart(xy)[0], float(gap[0]), n[0] @ self.base[:3, :3].T

    def _local(self, points_base) -> np.ndarray:   # base points, (N, 3) or one, in the page frame
        return np.atleast_2d(np.asarray(points_base, float)) @ self._page_from_base[:3, :3].T + self._page_from_base[:3, 3]

    def _feet(self, local: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """foot's fixed point for page-frame points (N, 3), each iterated until its own end: ((N, 2) the base-plane
        feet, (N,) the points' heights over them, (N, 3) the page-frame unit normals there)."""
        xy, gaps, n = _kernels.native.surface_feet(
            self.height.extent, np.ascontiguousarray(self.height.coeffs, float),
            self.flat, np.ascontiguousarray(local, float),
        )
        xy_arr = np.asarray(xy, dtype=local.dtype if (self.flat and np.isfinite(local).all()) else float)
        return xy_arr, np.asarray(gaps, float), np.asarray(n, float)

    def as_dict(self) -> dict:
        return {"height": self.height.as_dict()}

    @classmethod
    def from_dict(cls, base_from_page, data: dict) -> PageSurface:
        return cls(base_from_page, HeightField.from_dict(data["height"]))
