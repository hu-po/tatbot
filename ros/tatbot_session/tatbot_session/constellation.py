"""Multi-modal, compliance-regularized 3D fiducial constellation tracker.

Tracks a 3D curved or compliant body site (scalp, forearm, abdomen, etc.) by fusing
multiple sensing modalities in one Huber-weighted nonlinear least-squares solver:
  - Wrist camera(s) RGB 2D corner reprojection (`wrist_1`, `wrist_2`, ...)
  - Overhead depth-fused 3D sticker motion (static extrinsic bias cancelled at setup)
  - Coarse 6-DoF priors (face tracker, body skeleton), gated by validity & covariance

Deformation is decomposed into a global rigid motion `(R, t) in SE(3)` plus a spatially
coupled Gaussian-process / RBF non-rigid warp field `w(p)` controlled by a body-site
compliance profile (`sigma_warp_m`, `ell_warp_m`). Rigid sites keep tight stiffness and
flag peeling/detached stickers; spongy sites smoothly warp target points and surface
normals via the local deformation gradient `F = R + dw/dp`.

Pure Python (`numpy` + `scipy`), zero ROS imports — shared by live sessions, offline
replay, and simulator benchmarks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.stats import chi2, norm


@dataclass(frozen=True)
class ComplianceProfile:
    """Tissue deformation stiffness prior for a body site."""

    name: str
    sigma_warp_m: float
    ell_warp_m: float = 0.050
    peel_sigma_gate: float = 4.0
    peel_extreme_sigma_gate: float = 24.0


COMPLIANCE_PROFILES: dict[str, ComplianceProfile] = {
    "rigid": ComplianceProfile("rigid", sigma_warp_m=0.0, ell_warp_m=0.045, peel_sigma_gate=4.0, peel_extreme_sigma_gate=24.0),
    "scalp_rigid": ComplianceProfile("scalp_rigid", sigma_warp_m=0.0003, ell_warp_m=0.045, peel_sigma_gate=4.0, peel_extreme_sigma_gate=24.0),
    "forearm_medium": ComplianceProfile("forearm_medium", sigma_warp_m=0.0020, ell_warp_m=0.050, peel_sigma_gate=4.0, peel_extreme_sigma_gate=24.0),
    "abdomen_spongy": ComplianceProfile("abdomen_spongy", sigma_warp_m=0.0080, ell_warp_m=0.060, peel_sigma_gate=4.0, peel_extreme_sigma_gate=24.0),
}


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole + Brown-Conrady distortion intrinsics (k1, k2, p1, p2, k3)."""

    k: np.ndarray
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5, dtype=float))

    def __post_init__(self) -> None:
        k_arr = np.asarray(self.k, dtype=float).reshape(3, 3)
        d_raw = np.asarray(self.dist, dtype=float).ravel()
        d_arr = np.zeros(5, dtype=float)
        d_arr[: min(5, len(d_raw))] = d_raw[:5]
        object.__setattr__(self, "k", k_arr)
        object.__setattr__(self, "dist", d_arr)


CURVED_SOURCE = "curved_stickers"   # the curved-sticker model's name among the sources a solve fused


@dataclass(frozen=True)
class WristObservation:
    """2D fiducial corner detections from a wrist-mounted camera at a known FK pose."""

    camera_id: str
    base_from_cam: np.ndarray
    intrinsics: CameraIntrinsics
    corners_px: dict[int, np.ndarray]
    sigma_px: float = 0.8
    pose_group: int | str | None = None


@dataclass(frozen=True)
class OverheadObservation:
    """Depth-fused 3D fiducial corners from an overhead camera in arm-base frame.

    `corners_base` is the tag detector's reading. `curved_base` is the curved-sticker model's reading of the same camera,
    weighed at `curved_weight` of a detector reading (0: carried and logged, not fused)."""

    corners_base: dict[int, np.ndarray]
    sigma_m: float = 0.0012
    single_tag_scale: float = 3.0
    source: str = "overhead"
    captured_at: float | None = None
    curved_base: dict[int, np.ndarray] = field(default_factory=dict)
    curved_weight: float = 0.0
    weights: dict[int, float] = field(default_factory=dict)   # a sticker's weight against one detector reading, not 1

    def blended(self) -> OverheadObservation:
        """Both readers as one reading a sticker: their weighted mean, at their summed weight.

        Two readings of one place under independent errors are exactly this in a least-squares solve."""
        w = float(self.curved_weight)
        if w <= 0.0 or not self.curved_base:
            return self
        corners, weights = dict(self.corners_base), {}
        for m, curved in self.curved_base.items():
            seen = corners.get(m)
            corners[m] = curved if seen is None else (np.asarray(seen, float) + w * np.asarray(curved, float)) / (1.0 + w)
            weights[m] = w if seen is None else 1.0 + w
        return replace(self, corners_base=corners, curved_base={}, weights=weights)

    def marker_sigma(self, marker_id: int, sigma_m: float) -> float:
        """One sticker's error, `sigma_m` being a detector reading's."""
        return sigma_m / math.sqrt(self.weights.get(marker_id, 1.0))

    def firm(self, marker_id: int) -> bool:
        """Whether a sticker's reading weighs as much as the detector's: a lighter one adds to a solve, but decides
        neither which tilts the stickers fix nor which sticker has peeled."""
        return self.weights.get(marker_id, 1.0) >= 1.0


@dataclass(frozen=True)
class CoarsePosePrior:
    """Coarse 6-DoF rigid body-move prior (e.g. face tracker or skeleton)."""

    source: str
    rot: np.ndarray
    trans: np.ndarray
    sigma_pos_m: float
    sigma_rot_rad: float
    valid: bool = True


@dataclass(frozen=True)
class ConstellationReference:
    """Anchored 3D reference constellation in arm-base coordinates + overhead biases."""

    corners_base: dict[int, np.ndarray]
    overhead_bias: dict[int, np.ndarray] = field(default_factory=dict)
    overhead_only: frozenset[int] = field(default_factory=frozenset)

    def marker_ids(self) -> list[int]:
        return sorted(self.corners_base.keys())

    def centers(self) -> np.ndarray:
        return np.array([self.corners_base[m].mean(axis=0) for m in self.marker_ids()], dtype=float)

    def transformed(self, rot: np.ndarray, trans: np.ndarray) -> ConstellationReference:
        """Return a copy of this reference rigidly shifted by ``x' = x @ rot.T + trans``."""
        r = np.asarray(rot, dtype=float).reshape(3, 3)
        t = np.asarray(trans, dtype=float).reshape(3)
        corners = {int(k): np.asarray(v, dtype=float) @ r.T + t for k, v in self.corners_base.items()}
        bias = {int(k): np.asarray(v, dtype=float) @ r.T for k, v in self.overhead_bias.items()}
        return ConstellationReference(corners_base=corners, overhead_bias=bias, overhead_only=self.overhead_only)

    def to_dict(self) -> dict:
        return {
            "corners_base": {str(k): np.asarray(v, float).tolist() for k, v in sorted(self.corners_base.items())},
            "overhead_bias": {str(k): np.asarray(v, float).tolist() for k, v in sorted(self.overhead_bias.items())},
        }

    @classmethod
    def from_dict(cls, data: dict) -> ConstellationReference:
        corners = {int(k): np.asarray(v, dtype=float).reshape(4, 3) for k, v in data["corners_base"].items()}
        bias = {int(k): np.asarray(v, dtype=float).reshape(4, 3) for k, v in data.get("overhead_bias", {}).items()}
        return cls(corners_base=corners, overhead_bias=bias)


STICKER_FAMILY = "apriltag_36h11"   # config/fiducials.json constellation.family
STICKER_CURVE_RADIUS_M = 0.035      # the tightest skin a sticker is read on (fiducials.stencil's forearm)


@dataclass(frozen=True)
class PageLayout:
    """The stickers of a constellation laid on its page, as the wrist tracker reads a print's markers
    (fiducials.stencil.Tile's members): each sticker's corners in page metres (id -> (4, 2), the page's x and y of
    the 3D corners, the height left to the page's surface), its side, and no anchors."""

    family: str
    size_m: tuple[float, float]
    corners: dict[int, np.ndarray]
    sides_m: dict[int, float]
    anchors: frozenset[int] = frozenset()
    record: dict = field(default_factory=lambda: {"layout": None, "source": "constellation"})
    curve_radius_m: float = STICKER_CURVE_RADIUS_M

    @property
    def ids(self) -> frozenset[int]:
        return frozenset(self.corners)


def page_layout(reference: ConstellationReference, base_from_page: np.ndarray, size_m,
                family: str = STICKER_FAMILY) -> PageLayout:
    """The reference's stickers on the page `base_from_page` (the page the reference was measured on)."""
    page_from_base = np.linalg.inv(np.asarray(base_from_page, dtype=float))
    corners, sides = {}, {}
    for mid, pts in reference.corners_base.items():
        p = np.asarray(pts, dtype=float).reshape(4, 3) @ page_from_base[:3, :3].T + page_from_base[:3, 3]
        corners[int(mid)] = p[:, :2].copy()
        sides[int(mid)] = float(_edge_lengths(np.asarray(pts, dtype=float).reshape(4, 3)).mean())
    return PageLayout(family, (float(size_m[0]), float(size_m[1])), corners, sides)


def _stroke_polyline_2d(op: dict) -> np.ndarray:
    """A stroke's `(N, 2)` page points as the planner draws them: a closed stroke returns to its first point
    (`tatbot_motion.plan._stroke_samples`, `geometry.stroke_points`)."""
    raw = np.asarray(op["points_m"], dtype=float)
    pts = raw[:, :2] if raw.ndim == 2 else raw.reshape(-1, 2)
    if op.get("closed") and len(pts) > 1 and float(np.linalg.norm(pts[0] - pts[-1])) > 1e-9:
        pts = np.vstack([pts, pts[:1]])
    return pts


def _sticker_obb_2d(
    corners_2d: np.ndarray,
    *,
    quiet_scale: float,
    margin_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Oriented 2D bounding box `(center, u_hat, v_hat, half_u, half_v)` for a sticker + quiet zone + margin.

    The box is aligned with the first projected edge (TL->TR, then on round the corners) that is not a point, and
    encloses every corner along both its axes: a sticker seen edge-on keeps its surviving edge, and one whose corners
    all coincide keeps `margin_m` around that point."""
    pts = np.asarray(corners_2d, dtype=float).reshape(4, 2)
    edges = [pts[(i + 1) % 4] - pts[i] for i in range(4)]
    u = next((e for e in edges if float(np.linalg.norm(e)) >= 1e-9), np.array([1.0, 0.0]))
    u_hat = u / float(np.linalg.norm(u))
    v_hat = np.array([-u_hat[1], u_hat[0]], dtype=float)
    center = pts.mean(axis=0)
    rel = pts - center
    half_u = float(np.max(np.abs(rel @ u_hat))) * quiet_scale + margin_m
    half_v = float(np.max(np.abs(rel @ v_hat))) * quiet_scale + margin_m
    return center, u_hat, v_hat, half_u, half_v


_TOUCH_M = 1e-9   # a segment within 1 nm of a sticker's padded box touches it (the planner's closure tolerance)


def _clip_to_reach(p0: np.ndarray, p1: np.ndarray, reach: np.ndarray) -> tuple[float, float] | None:
    """Liang-Barsky: the `[t0, t1]` of `[0, 1]` where `p0 + t (p1 - p0)` lies within `|x[k]| <= reach[k]`, or None.
    An end whose own projection lies within `reach` is kept whatever roundoff the parameter carries."""
    d = p1 - p0
    t0, t1 = 0.0, 1.0
    for k in range(2):
        if d[k] == 0.0:
            if abs(p0[k]) > reach[k]:
                return None
            continue
        lo, hi = sorted(((-reach[k] - p0[k]) / d[k], (reach[k] - p0[k]) / d[k]))
        t0, t1 = max(t0, lo), min(t1, hi)
    if bool(np.all(np.abs(p0) <= reach)):
        t0, t1 = 0.0, max(t1, 0.0)
    if bool(np.all(np.abs(p1) <= reach)):
        t0, t1 = min(t0, 1.0), 1.0
    return (t0, t1) if t0 <= t1 else None


def segment_box_penetration(
    a: np.ndarray,
    b: np.ndarray,
    box: tuple[np.ndarray, np.ndarray, np.ndarray, float, float],
) -> tuple[float, np.ndarray] | None:
    """The deepest point of segment `a -> b` (2D, metres) inside the oriented box `_sticker_obb_2d` gives, exactly:
    `(depth, point)`, the depth being that point's distance inside the box's nearer side (0 on its boundary), or None
    when the segment misses the box. `a == b` is a dot. A touch of the boundary counts, to `_TOUCH_M`: the clip runs
    on the box grown by it. The answer does not depend on the direction of travel: the ends are taken in a fixed
    order, and each is kept by its own projection (`_clip_to_reach`)."""
    a_arr, b_arr = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if (float(a_arr[0]), float(a_arr[1])) > (float(b_arr[0]), float(b_arr[1])):
        a_arr, b_arr = b_arr, a_arr
    center, u_hat, v_hat, half_u, half_v = box
    to_box = np.array([u_hat, v_hat], dtype=float)
    p0, p1 = to_box @ (a_arr - center), to_box @ (b_arr - center)
    d = p1 - p0
    half = np.array([half_u, half_v], dtype=float)
    reach = half + _TOUCH_M
    clip = _clip_to_reach(p0, p1, reach)
    if clip is None:
        return None
    t0, t1 = clip
    # depth(t) = min_k(half[k] - |p0[k] + t d[k]|) is concave, so its maximum on [t0, t1] is at an end or a kink:
    # where the segment crosses a box axis, or where its distances to the two sides are equal.
    ts = [t0, t1]
    ts += [-p0[k] / d[k] for k in range(2) if d[k] != 0.0]
    for su in (1.0, -1.0):
        for sv in (1.0, -1.0):
            den = su * d[0] - sv * d[1]
            if den != 0.0:
                ts.append((half[0] - half[1] - su * p0[0] + sv * p0[1]) / den)
    t = np.clip(np.asarray(ts, dtype=float), t0, t1)
    depth = np.min(half[None, :] - np.abs(p0[None, :] + t[:, None] * d[None, :]), axis=1)
    i = int(np.argmax(depth))
    return max(float(depth[i]), 0.0), a_arr + t[i] * (b_arr - a_arr)


def _stroke_box_penetration(pts: np.ndarray, box) -> tuple[float, np.ndarray] | None:
    """The deepest `(depth, point)` of polyline `pts` (one point: a dot) inside `box`, or None if it stays out."""
    segments = list(zip(pts[:-1], pts[1:], strict=True)) if len(pts) > 1 else [(pts[0], pts[0])]
    hits = [h for a, b in segments if (h := segment_box_penetration(a, b, box)) is not None]
    return max(hits, key=lambda h: h[0]) if hits else None


def check_strokes_clear_of_stickers(
    program: dict | None,
    reference: ConstellationReference,
    base_from_page: np.ndarray,
    *,
    quiet_scale: float = 1.25,
    margin_m: float = 0.002,
) -> str | None:
    """Return an error message if any planned stroke enters a fiducial sticker's quiet zone + `margin_m`.

    `base_from_page` is the page the strokes are drawn on, in the arm-base coordinates `reference`'s stickers are
    in: each sticker is projected onto that page's plane as an oriented box (its side * `quiet_scale` + `margin_m`),
    and each stroke, closed ones back to their first point, is tested exactly segment by segment against it."""
    if not program or not reference.corners_base:
        return None
    strokes = [op for op in (program.get("ops") or []) if op.get("op") in ("stroke", "stipple", "probe_fan") and len(op.get("points_m") or [])]
    if not strokes:
        return None
    layout = page_layout(reference, base_from_page, (1.0, 1.0))
    boxes = [(mid, _sticker_obb_2d(c2d, quiet_scale=quiet_scale, margin_m=margin_m))
             for mid, c2d in sorted(layout.corners.items())]
    for op in strokes:
        pts = _stroke_polyline_2d(op)
        for mid, box in boxes:
            if (hit := _stroke_box_penetration(pts, box)) is None:
                continue
            pt_mm, ctr_mm = hit[1] * 1000.0, box[0] * 1000.0
            return (
                f"stroke {op.get('id', 'stroke')} overlaps fiducial sticker {mid} "
                f"(penetration {hit[0] * 1000.0:.1f} mm into {margin_m * 1000.0:.1f} mm margin at "
                f"[{pt_mm[0]:+.1f}, {pt_mm[1]:+.1f}] mm; sticker center [{ctr_mm[0]:+.1f}, {ctr_mm[1]:+.1f}] mm)"
            )
    return None


def project_points(
    pts_base: np.ndarray,
    base_from_cam: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> np.ndarray:
    """Project 3D base-frame points `(N, 3)` into distorted pixel coordinates `(N, 2)`."""
    pts = np.asarray(pts_base, dtype=float).reshape(-1, 3)
    t_bc = np.asarray(base_from_cam, dtype=float)
    rot_cb = t_bc[:3, :3].T
    pts_cam = (pts - t_bc[:3, 3]) @ rot_cb.T
    z = np.maximum(pts_cam[:, 2], 1e-6)
    x = pts_cam[:, 0] / z
    y = pts_cam[:, 1] / z
    k1, k2, p1, p2, k3 = intrinsics.dist
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * (r2 * r2) + k3 * (r2 * r2 * r2)
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    u = intrinsics.k[0, 0] * xd + intrinsics.k[0, 2]
    v = intrinsics.k[1, 1] * yd + intrinsics.k[1, 2]
    return np.column_stack([u, v])


def _project_points_and_jac(
    pts_base: np.ndarray,
    rot_cb: np.ndarray,
    t_bc: np.ndarray,
    intrinsics: CameraIntrinsics,
    *,
    need_uv: bool = True,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Project `(N, 3)` base-frame points and return `(uv (N, 2) or None, d_uv_d_pts (N, 2, 3))`."""
    pts_cam = (pts_base - t_bc) @ rot_cb.T
    zc = pts_cam[:, 2]
    z = np.maximum(zc, 1e-6)
    inv_z = 1.0 / z
    dz_mask = (zc > 1e-6).astype(float)
    x = pts_cam[:, 0] * inv_z
    y = pts_cam[:, 1] * inv_z
    k1, k2, p1, p2, k3 = intrinsics.dist
    r2 = x * x + y * y
    radial = 1.0 + r2 * (k1 + r2 * (k2 + k3 * r2))
    dr_dr2 = k1 + r2 * (2.0 * k2 + 3.0 * k3 * r2)
    fx, fy = intrinsics.k[0, 0], intrinsics.k[1, 1]
    uv = None
    if need_uv:
        xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        u = fx * xd + intrinsics.k[0, 2]
        v = fy * yd + intrinsics.k[1, 2]
        uv = np.column_stack([u, v])

    dxd_dx = radial + 2.0 * x * x * dr_dr2 + 2.0 * p1 * y + 6.0 * p2 * x
    dxd_dy = 2.0 * x * y * dr_dr2 + 2.0 * p1 * x + 2.0 * p2 * y
    dyd_dy = radial + 2.0 * y * y * dr_dr2 + 6.0 * p1 * y + 2.0 * p2 * x

    j_cam = np.empty((len(pts_base), 2, 3), dtype=float)
    j_cam[:, 0, 0] = fx * dxd_dx * inv_z
    j_cam[:, 0, 1] = fx * dxd_dy * inv_z
    j_cam[:, 0, 2] = -fx * (dxd_dx * x + dxd_dy * y) * inv_z * dz_mask
    j_cam[:, 1, 0] = fy * dxd_dy * inv_z
    j_cam[:, 1, 1] = fy * dyd_dy * inv_z
    j_cam[:, 1, 2] = -fy * (dxd_dy * x + dyd_dy * y) * inv_z * dz_mask
    return uv, j_cam @ rot_cb


def calibrate_overhead_bias(
    ref_corners: dict[int, np.ndarray],
    overhead_corners: dict[int, np.ndarray],
) -> dict[int, np.ndarray]:
    """Compute per-marker static extrinsic offset `overhead - ref` at setup."""
    return {
        m: np.asarray(overhead_corners[m], float) - np.asarray(ref_corners[m], float)
        for m in ref_corners
        if m in overhead_corners
    }


def extend_reference_with_overhead(
    ref: ConstellationReference,
    overhead_corners: dict[int, np.ndarray],
) -> ConstellationReference:
    """Keep valid overhead-only stickers (outside the wrist scan FOV) in `ref`, shifting their
    3D corners into the wrist-calibrated frame using the mean overhead-to-wrist bias of the
    wrist-triangulated stickers."""
    extra = [int(m) for m in sorted(overhead_corners) if int(m) not in ref.corners_base]
    if not extra or not ref.overhead_bias:
        return ref
    mean_bias = np.mean([np.asarray(b, float).mean(axis=0) for b in ref.overhead_bias.values()], axis=0)
    corners = {int(k): np.asarray(v, float).copy() for k, v in ref.corners_base.items()}
    bias = {int(k): np.asarray(v, float).copy() for k, v in ref.overhead_bias.items()}
    bias_4x3 = np.broadcast_to(mean_bias, (4, 3)).copy()
    for m in extra:
        corners[m] = np.asarray(overhead_corners[m], float).reshape(4, 3) - mean_bias
        bias[m] = bias_4x3.copy()
    return ConstellationReference(
        corners_base=corners,
        overhead_bias=bias,
        overhead_only=frozenset(ref.overhead_only) | frozenset(extra),
    )


def kabsch_se3(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve optimal rigid `(rot, trans)` in SE(3) aligning `src (N, 3)` onto `dst (N, 3)`."""
    p = np.asarray(src, dtype=float).reshape(-1, 3)
    q = np.asarray(dst, dtype=float).reshape(-1, 3)
    if len(p) != len(q) or len(p) < 3:
        raise ValueError("kabsch_se3 requires equal-length point sets with at least 3 points")
    p_mu = p.mean(axis=0)
    q_mu = q.mean(axis=0)
    cov = (p - p_mu).T @ (q - q_mu)
    u, _, vt = np.linalg.svd(cov)
    sign = 1.0 if np.linalg.det(vt.T @ u.T) >= 0.0 else -1.0
    rot = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
    trans = q_mu - rot @ p_mu
    return rot, trans


def _minimal_arc_rotation(u_src: np.ndarray, u_dst: np.ndarray) -> np.ndarray:
    """Minimal-angle 3D rotation mapping `u_src` onto `u_dst`."""
    a = np.asarray(u_src, dtype=float).reshape(3)
    b = np.asarray(u_dst, dtype=float).reshape(3)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return np.eye(3, dtype=float)
    a, b = a / na, b / nb
    c = float(np.clip(a @ b, -1.0, 1.0))
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        if c >= 0.0:
            return np.eye(3, dtype=float)
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ortho)
        return Rotation.from_rotvec(math.pi * (axis / float(np.linalg.norm(axis)))).as_matrix()
    return Rotation.from_rotvec(math.atan2(s, c) * (v / s)).as_matrix()


def _align_collinear_markers(
    c_src: np.ndarray,
    c_dst: np.ndarray,
    u_src: np.ndarray,
    span0: float,
    plane_normal: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Centroid translation + minimal-arc (or planar-yaw) rotation for 2-marker / collinear constellations."""
    mu_src, mu_dst = c_src.mean(axis=0), c_dst.mean(axis=0)
    d_src, d_dst = c_src - mu_src, c_dst - mu_dst
    v_dst = d_dst.T @ (d_src @ u_src)
    n_dst = float(np.linalg.norm(v_dst))
    if span0 < 0.025 or n_dst < 1e-12:
        rot = np.eye(3, dtype=float)
    else:
        u_dst = v_dst / n_dst
        if plane_normal is not None and float(np.linalg.norm(plane_normal)) > 1e-12:
            n = np.asarray(plane_normal, dtype=float).reshape(3)
            n = n / float(np.linalg.norm(n))
            u_s_xy = u_src - float(u_src @ n) * n
            u_d_xy = u_dst - float(u_dst @ n) * n
            if float(np.linalg.norm(u_s_xy)) >= 0.3 and float(np.linalg.norm(u_d_xy)) >= 0.3:
                rot = _minimal_arc_rotation(u_s_xy, u_d_xy)
            else:
                rot = np.eye(3, dtype=float)
        else:
            rot = _minimal_arc_rotation(u_src, u_dst)
    return rot, mu_dst - rot @ mu_src


# Which stickers the overhead shows changes from one exposure to the next, and the reference must be laid the same
# by any of them. It was not: one sticker's four corners gave it a whole pose, tilt and all, and two stickers 22 mm
# apart gave it no turn at all. On a still forearm lying 12 deg from where its reference was taken, the page's
# centre, 78 mm from the stickers, stood 16-24 mm apart between exposures of one sticker, of the elbow's two, and
# of the elbow's and the wrist's: 65 of 178 exposures of three still stretches put it over 5 mm from the rest, 18 mm
# at most. A set-up laid on the elbow's two kept the reference's own heading, 12 deg off the limb's, and one laid on
# a single sticker was read 13.6 deg from its page by the next exposure of two (2026-12-10).
# The overhead reads a sticker's turn in its own plane steadily, 0.1-0.4 deg (one sd) on a 20 mm sticker and 0.3-0.9
# on a 12 mm one, and its tilt poorly: 1-3.5 deg (p95) on skin that had not moved. So stickers too close to show the
# sheet's tilt are read for that turn and where they stand: every subset then put the centre within 2.2 mm on those
# stretches, and within 2.4-4.8 mm (median) of where the exposures showing the wrist's sticker too put it, from
# 20-22 mm. The turn is taken about the reference stickers' own normal, which agreed with those exposures better
# than the base's z or the page's (4.6-7.2 mm).
def _align_in_plane(src: np.ndarray, dst: np.ndarray, normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The turn about `normal` and the translation that lay the corners `src` on `dst`, least squares over them as
    the plane `normal` is square to shows them: a sheet's move by stickers that span too little of it to show its
    tilt."""
    n = np.asarray(normal, dtype=float).reshape(3)
    n = n / float(np.linalg.norm(n))
    u = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    u = u / float(np.linalg.norm(u))
    v = np.cross(n, u)
    p, q = src - src.mean(axis=0), dst - dst.mean(axis=0)
    turn = math.atan2(float(np.sum((p @ u) * (q @ v) - (p @ v) * (q @ u))),
                      float(np.sum((p @ u) * (q @ u) + (p @ v) * (q @ v))))
    rot = Rotation.from_rotvec(turn * n).as_matrix()
    return rot, dst.mean(axis=0) - rot @ src.mean(axis=0)


def overhead_markers(ref: ConstellationReference) -> list[int]:
    """The stickers the overhead places `ref` by: those whose overhead bias it holds, all of them when it holds none."""
    return sorted(m for m in ref.corners_base if not ref.overhead_bias or m in ref.overhead_bias)


def still_overhead_corners(
    exposures: list[tuple[float, OverheadObservation]],
    wanted: set[int] | frozenset[int],
    *,
    need: int = 2,
    reads: int = 5,
    tol_m: float = 0.002,
    calibrated: set[int] | frozenset[int] | None = None,
) -> dict[int, np.ndarray]:
    """The median corners of the stickers the overhead's newest exposures of a still sheet all show, or `{}`.

    `exposures` are `(time, observation)`, oldest first; the newest `reads` of them that each show `need` of the
    `calibrated` stickers (all the `wanted` ones when None) are the sheet's reading. It is still when `need`
    calibrated stickers are in every one of them and none of those strays `tol_m` from its median. Another wanted
    sticker read in every one of them, still, comes with them; one read in some of them, or straying, is left out:
    the overhead reads one in one exposure and not the next, and a reference laid on it would be laid by other
    stickers than the exposures after it are read by. An exposure showing fewer calibrated stickers is not read, so
    it neither dates the reading nor drops a calibrated sticker from it.

    Only while no exposure of theirs shows `need` calibrated stickers (none of the pair is coming into view) do
    the newest `reads` exposures showing one calibrated sticker and `need` wanted ones read the sheet, by one
    calibrated sticker still among them. An exposure showing no calibrated sticker never reads it.

    One exposure, one sticker, or a sheet on its way in or out places nothing: a limb entering the view read by one
    sticker in one exposure stood 63 mm and 10 deg from where it came to rest, and a limb taken away showed one
    sticker a quarter metre off for seconds (2026-12-10)."""
    ids = {int(m) for m in wanted}
    cal = ids if calibrated is None else ids & {int(m) for m in calibrated}
    shown = [{int(m): np.asarray(c, float).reshape(4, 3) for m, c in obs.corners_base.items() if int(m) in ids}
             for _, obs in exposures]
    pairs = [seen for seen in shown if len(seen.keys() & cal) >= need][-reads:]
    if len(pairs) == reads:
        return _still_reading(pairs, cal, need=need, by_cal=need, tol_m=tol_m)
    either = [seen for seen in shown if len(seen) >= need and seen.keys() & cal][-reads:]
    if len(either) < reads or any(len(seen.keys() & cal) >= need for seen in either):
        return {}
    return _still_reading(either, cal, need=need, by_cal=1, tol_m=tol_m)


def _still_reading(newest: list[dict[int, np.ndarray]], cal: set[int], *, need: int, by_cal: int,
                   tol_m: float) -> dict[int, np.ndarray]:
    """The median corners of the stickers in every one of `newest`, or `{}` unless `need` of them, `by_cal` of those
    calibrated (`cal`), stay within `tol_m` of their medians: a calibrated sticker straying is a sheet moving; another
    straying is left out."""
    out: dict[int, np.ndarray] = {}
    for m in sorted(set.intersection(*(set(seen) for seen in newest))):
        stack = np.stack([seen[m] for seen in newest])
        median = np.median(stack, axis=0)
        if float(np.max(np.linalg.norm(stack.mean(axis=1) - median.mean(axis=0), axis=1))) <= tol_m:
            out[m] = median
        elif m in cal:
            return {}
    return out if len(out) >= need and len(out.keys() & cal) >= by_cal else {}


def _observed_mean_bias(ref: ConstellationReference, cal_shared: list[int]) -> np.ndarray:
    """Mean 3D overhead-bias centroid offset computed strictly from observed calibrated markers."""
    return np.mean(
        [np.asarray(ref.overhead_bias[m], float).reshape(4, 3).mean(axis=0) for m in cal_shared],
        axis=0,
    )


def _align_bias_corners(ref: ConstellationReference, shared: list[int], cal_shared: list[int]) -> dict[int, np.ndarray]:
    """Per-marker `(4, 3)` overhead-bias offsets for `shared`: a calibrated sticker's own, verbatim; an uncalibrated
    one the mean of the observed calibrated stickers'."""
    if not ref.overhead_bias:
        return {m: np.zeros((4, 3), dtype=float) for m in shared}
    mean_4x3 = np.broadcast_to(_observed_mean_bias(ref, cal_shared), (4, 3)).copy()
    return {
        m: (np.asarray(ref.overhead_bias[m], float).reshape(4, 3)
            if m in ref.overhead_bias else mean_4x3)
        for m in shared
    }


def _orientation_agrees_with_tags(
    rot: np.ndarray,
    src_list: list[np.ndarray],
    dst_list: list[np.ndarray],
) -> bool:
    """True when `rot` is consistent with observed decoded tag normals and ordered corners."""
    normal_dots: list[float] = []
    corner_cos: list[float] = []
    for src, dst in zip(src_list, dst_list, strict=True):
        n_src = np.cross(src[1] - src[0], src[2] - src[0])
        n_dst = np.cross(dst[1] - dst[0], dst[2] - dst[0])
        ns, nd = float(np.linalg.norm(n_src)), float(np.linalg.norm(n_dst))
        if ns > 1e-9 and nd > 1e-9:
            normal_dots.append(float((rot @ (n_src / ns)) @ (n_dst / nd)))
        p = src - src.mean(axis=0)
        q = dst - dst.mean(axis=0)
        np_norm, nq_norm = float(np.linalg.norm(p)), float(np.linalg.norm(q))
        if np_norm > 1e-9 and nq_norm > 1e-9:
            corner_cos.append(float(np.sum((p @ rot.T) * q) / (np_norm * nq_norm)))
    if normal_dots and float(np.median(normal_dots)) <= 0.5:
        return False
    return not (corner_cos and float(np.median(corner_cos)) <= 0.5)


def _solve_rigid_alignment(
    src_list: list[np.ndarray],
    dst_list: list[np.ndarray],
    ref_normal: np.ndarray,
    plane_normal: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Solve `(rot, trans, rmse_m)` aligning `src_list` onto `dst_list`, validated against decoded tag orientation."""
    c_src = np.array([c.mean(axis=0) for c in src_list], dtype=float)
    c_dst = np.array([c.mean(axis=0) for c in dst_list], dtype=float)
    _, s, vt = np.linalg.svd(c_src - c_src.mean(axis=0))
    span0 = float(s[0])
    span1 = float(s[1]) if len(s) > 1 else 0.0
    src, dst = np.vstack(src_list), np.vstack(dst_list)
    candidates: list[tuple[np.ndarray, np.ndarray]] = []
    if len(src_list) >= 3 and span1 >= 0.020:
        candidates.append(kabsch_se3(src, dst))
    if span0 >= 0.025:
        candidates.append(_align_collinear_markers(c_src, c_dst, vt[0], span0, plane_normal))
    if plane_normal is not None and float(np.linalg.norm(plane_normal)) > 1e-12:
        candidates.append(_align_in_plane(src, dst, plane_normal))
    candidates.append(_align_in_plane(src, dst, ref_normal))
    for rot, trans in candidates:
        if _orientation_agrees_with_tags(rot, src_list, dst_list):
            rmse = float(np.sqrt(np.mean(np.sum((src @ rot.T + trans - dst) ** 2, axis=1))))
            return rot, trans, rmse
    return None


# One bias model. A calibrated sticker keeps its own calibration through every set-up; there is no switch to a
# uniform offset when that fits the visible stickers better. Such a switch moved the placed page 4.8 deg across a
# 0.0002 deg change of the sheet wherever both models fit (a hard margin only relocates that jump), and a clean fit
# on two visible stickers wiped the calibration of two unseen ones, so their later lift raised no peel stop.
def reanchor_reference_bias(
    ref: ConstellationReference,
    overhead_corners: dict[int, np.ndarray],
) -> ConstellationReference:
    """`ref` with the overhead bias its set-up exposure `overhead_corners` supports: every calibrated sticker keeps its
    own `(4, 3)` calibration, seen or not, and an uncalibrated sticker that exposure shows takes the mean of the seen
    calibrated stickers'. Residuals of the set-up exposure are never absorbed, so a peel present at set-up still
    reads as one."""
    if not ref.overhead_bias:
        return ref
    cal_seen = [m for m in sorted(ref.overhead_bias) if m in overhead_corners]
    if not cal_seen:
        return ref
    mean_4x3 = np.broadcast_to(_observed_mean_bias(ref, cal_seen), (4, 3)).copy()
    new_bias: dict[int, np.ndarray] = {}
    for m in sorted(ref.corners_base):
        if m in ref.overhead_bias:
            new_bias[m] = np.asarray(ref.overhead_bias[m], float).reshape(4, 3).copy()
        elif m in overhead_corners:
            new_bias[m] = mean_4x3.copy()
    return ConstellationReference(corners_base=ref.corners_base, overhead_bias=new_bias, overhead_only=ref.overhead_only)


def align_reference_to_overhead(
    ref: ConstellationReference,
    overhead_corners: dict[int, np.ndarray],
    *,
    max_rmse_m: float = 0.030,
    plane_normal: np.ndarray | None = None,
    min_markers: int = 1,
    transfer_bias: bool = False,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute rigid `(rot, trans)` aligning `ref.corners_base` onto bias-corrected `overhead_corners`.

    By what the stickers shown can say of the sheet: three or more that span it (`span1 >= 0.020 m`), its whole 3D
    pose; a line of them, its direction (`_align_collinear_markers`); one, or a few within 35 mm of each other, where
    they stand and how their corners turned in the sheet's plane (`_align_in_plane`), never its tilt. Every candidate
    is validated against decoded tag normals and corner order. Calibrated stickers are corrected by their own
    per-corner `(4, 3)` bias. With `transfer_bias=False` (the live path) only calibrated stickers place `ref` when it
    holds any bias (`overhead_markers`). With `transfer_bias=True` (stored-reference set-up) every sticker of `ref`
    is usable provided one observed sticker is calibrated, an uncalibrated one corrected by the observed calibrated
    stickers' mean bias."""
    usable = sorted(ref.corners_base) if transfer_bias else overhead_markers(ref)
    shared = [m for m in usable if m in overhead_corners]
    if not shared or len(shared) < min(min_markers, len(usable)):
        return None
    cal_shared = [m for m in shared if m in ref.overhead_bias]
    if ref.overhead_bias and not cal_shared:
        return None
    src_list = [np.asarray(ref.corners_base[m], float).reshape(4, 3) for m in shared]
    bias = _align_bias_corners(ref, shared, cal_shared)
    dst_list = [np.asarray(overhead_corners[m], float).reshape(4, 3) - bias[m] for m in shared]
    fit = _solve_rigid_alignment(src_list, dst_list, fit_constellation_frame(ref.corners_base)[:3, 2], plane_normal)
    return (fit[0], fit[1]) if fit is not None and fit[2] <= max_rmse_m else None


def align_wrist_references(
    src_ref: ConstellationReference,
    dst_ref: ConstellationReference | dict[int, np.ndarray],
    *,
    max_rmse_m: float = 0.030,
    min_markers: int = 2,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Solve full 3D SE(3) rigid `(rot, trans)` aligning wrist-triangulated `src_ref` onto `dst_ref`.

    Wrist-triangulated corners carry accurate 3D orientation even on 2 stickers or collinear rows
    (`span1 < 0.020 m`), so full `kabsch_se3` is solved over all shared corners. Overhead-only extended
    stickers (`overhead_only`) carry overhead tilt noise rather than wrist tilt: prefer shared
    wrist-triangulated markers whenever at least `min_markers` (default 2) overlap, avoiding both
    overhead tilt corruption and lone-sticker lever-arm noise amplification (~5.2 deg p95 on one 12 mm
    sticker at 0.3 mm corner noise). When fewer than `min_markers` wrist-triangulated markers overlap,
    allow `shared_all` only when it spans 2D (`len >= 3` and `span1 >= 0.020 m`). Validated against
    decoded tag orientation and `max_rmse_m`."""
    src_corners = src_ref.corners_base
    dst_corners = dst_ref.corners_base if isinstance(dst_ref, ConstellationReference) else dst_ref
    shared_all = sorted(m for m in src_corners if m in dst_corners)
    if not shared_all:
        return None
    src_ov = getattr(src_ref, "overhead_only", frozenset())
    dst_ov = getattr(dst_ref, "overhead_only", frozenset()) if isinstance(dst_ref, ConstellationReference) else frozenset()
    shared_wrist = [m for m in shared_all if m not in src_ov and m not in dst_ov]
    if len(shared_wrist) >= min_markers:
        chosen = shared_wrist
    elif len(shared_all) >= 3:
        c_src = np.array([np.asarray(src_corners[m], float).reshape(4, 3).mean(axis=0) for m in shared_all], dtype=float)
        if not np.all(np.isfinite(c_src)):
            return None
        _, s, _ = np.linalg.svd(c_src - c_src.mean(axis=0))
        if len(s) < 2 or float(s[1]) < 0.020:
            return None
        chosen = shared_all
    else:
        return None
    src_list = [np.asarray(src_corners[m], float).reshape(4, 3) for m in chosen]
    dst_list = [np.asarray(dst_corners[m], float).reshape(4, 3) for m in chosen]
    src, dst = np.vstack(src_list), np.vstack(dst_list)
    if not (np.all(np.isfinite(src)) and np.all(np.isfinite(dst))):
        return None
    rot, trans = kabsch_se3(src, dst)
    if not _orientation_agrees_with_tags(rot, src_list, dst_list):
        return None
    rmse = float(np.sqrt(np.mean(np.sum((src @ rot.T + trans - dst) ** 2, axis=1))))
    return (rot, trans) if rmse <= max_rmse_m else None


_CLUSTER_RADIUS_M = 0.16


def cluster_constellation_corners(
    corners_base: dict[int, np.ndarray],
    *,
    max_radius_m: float = _CLUSTER_RADIUS_M,
    anchor_point: np.ndarray | None = None,
) -> dict[int, np.ndarray]:
    """Keep the dominant spatial sticker cluster (within `max_radius_m`), preferring `anchor_point` if near."""
    if len(corners_base) <= 1:
        return {int(k): np.asarray(v, float).reshape(4, 3) for k, v in corners_base.items()}
    mids = sorted(corners_base)
    centers = {m: np.asarray(corners_base[m], float).reshape(4, 3).mean(axis=0) for m in mids}
    if anchor_point is not None:
        anc = np.asarray(anchor_point, float).reshape(3)
        near_anc = {m: np.asarray(corners_base[m], float).reshape(4, 3)
                    for m in mids if np.linalg.norm(centers[m] - anc) <= max_radius_m}
        if near_anc:
            return near_anc
    best_group: list[int] = []
    for seed in mids:
        group = [m for m in mids if np.linalg.norm(centers[m] - centers[seed]) <= max_radius_m]
        if len(group) > len(best_group):
            best_group = group
    return {m: np.asarray(corners_base[m], float).reshape(4, 3) for m in best_group}


def scan_cluster(corners, profile, size_m, edge_sizes_m, anchor_point, *, limb=None):
    """Return setup stickers and the optional pair of forearm scan anchors.

    A sticker-centred ball can drop an entire end of a long sheet. Recenter on
    the spanning pair of the largest present tags on a declared forearm when a
    single-sticker ball drops one end. The pair may be up to two cluster radii
    apart, a forearm's length: the stickers bracket the page from beyond its
    ends, so its nominal size does not bound them (2026-12-16: a forearm's two
    patches sat 176-178 mm apart around a 172 mm page and only one was used).
    Keep the same spatial radius and retain interior stickers for the stroke
    guard. Every limb is laid out so (`limb`, from the body-site catalog: a
    thigh's compliance profile is abdomen_spongy); with no site to say, a
    forearm_medium profile stands for one.
    """
    normal = cluster_constellation_corners(corners, anchor_point=anchor_point)
    on_limb = profile == "forearm_medium" if limb is None else bool(limb)
    if not on_limb or size_m is None or len(set(edge_sizes_m)) < 2:
        return normal, ()
    sizes = infer_marker_sizes_m(corners, edge_sizes_m, default_edge_m=0.0)
    if not sizes:
        return normal, ()
    top = max(sizes.values())
    large = sorted(m for m, size in sizes.items() if size == top)
    if len(large) < 2 or all(m in normal for m in large):
        return normal, ()
    limit = 2 * _CLUSTER_RADIUS_M
    centers = {m: np.mean(corners[m], axis=0) for m in large}
    candidates = [
        (float(np.linalg.norm(centers[a] - centers[b])), (a, b))
        for i, a in enumerate(large)
        for b in large[i + 1 :]
        if _CLUSTER_RADIUS_M < float(np.linalg.norm(centers[a] - centers[b])) <= limit
    ]
    if not candidates:
        return normal, ()
    _, pair = max(candidates)
    if anchor_point is not None and any(np.linalg.norm(c.mean(axis=0) - anchor_point) <= _CLUSTER_RADIUS_M
                                        for c in normal.values()):
        return normal, ()
    ends = np.stack([centers[pair[0]], centers[pair[1]]])
    around = cluster_constellation_corners(corners, anchor_point=ends.mean(axis=0))
    return around, pair


def fit_constellation_frame(
    corners_base: dict[int, np.ndarray],
    *,
    up_hint: np.ndarray | None = None,
) -> np.ndarray:
    """Fit a pole-safe orthonormal 4x4 local tangent `base_from_page` frame to 3D sticker corners."""
    if not corners_base:
        raise ValueError("fit_constellation_frame requires at least one marker")
    pts = np.vstack([np.asarray(v, float).reshape(4, 3) for v in corners_base.values()])
    origin = pts.mean(axis=0)
    up = np.array([0.0, 0.0, 1.0]) if up_hint is None else np.asarray(up_hint, float).reshape(3)
    up = up / max(float(np.linalg.norm(up)), 1e-12)
    centers = np.array([np.asarray(v, float).reshape(4, 3).mean(axis=0) for v in corners_base.values()])
    tag_normals = [np.cross(c[2] - c[0], c[1] - c[0]) for c in
                   (np.asarray(v, float).reshape(4, 3) for v in corners_base.values())]
    valid_normals = [n / np.linalg.norm(n) for n in tag_normals if np.linalg.norm(n) > 1e-9]
    z = np.mean([n if float(n @ up) >= 0.0 else -n for n in valid_normals], axis=0) if valid_normals else up.copy()
    if len(centers) >= 3:
        _, s, vt = np.linalg.svd(centers - centers.mean(axis=0))
        if s[1] > 0.015:
            z_svd = vt[-1]
            z = z_svd if float(z_svd @ z) >= 0.0 else -z_svd
    z = z / max(float(np.linalg.norm(z)), 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = ref - float(ref @ z) * z
    x = x / max(float(np.linalg.norm(x)), 1e-12)
    y = np.cross(z, x)
    y = y / max(float(np.linalg.norm(y)), 1e-12)
    frame = np.eye(4, dtype=float)
    frame[:3, 0], frame[:3, 1], frame[:3, 2], frame[:3, 3] = x, y, z, origin
    return frame


def infer_marker_sizes_m(
    observations: dict[int, np.ndarray] | list[dict[int, np.ndarray]],
    edge_sizes_m: list[float] | tuple[float, ...] = (0.012, 0.020),
    default_edge_m: float = 0.012,
    tol_frac: float = 0.30,
) -> dict[int, float]:
    """Infer per-ID nominal edge size (m) by snapping measured 3D edges to `edge_sizes_m`."""
    obs_list = [observations] if isinstance(observations, dict) else list(observations)
    buckets: dict[int, list[float]] = {}
    for obs in obs_list:
        for mid, pts in obs.items():
            sides = _edge_lengths(np.asarray(pts, float).reshape(4, 3))
            if np.isfinite(sides).all() and np.min(sides) > 0.0:
                buckets.setdefault(int(mid), []).append(float(np.median(sides)))
    sizes = [float(s) for s in edge_sizes_m]
    out: dict[int, float] = {}
    for mid, vals in sorted(buckets.items()):
        med = float(np.median(vals))
        nearest = min(sizes, key=lambda s: abs(med - s)) if sizes else float(default_edge_m)
        out[mid] = nearest if sizes and abs(med - nearest) <= nearest * tol_frac else float(default_edge_m)
    return out


def _marker_size(marker_sizes_m: float | dict[int, float] | None, mid: int) -> float | None:
    if marker_sizes_m is None:
        return None
    if isinstance(marker_sizes_m, dict):
        val = marker_sizes_m.get(int(mid))
        return None if val is None else float(val)
    return float(marker_sizes_m)


def _edge_lengths(pts: np.ndarray) -> np.ndarray:
    nxt = np.roll(pts, -1, axis=0)
    return np.linalg.norm(nxt - pts, axis=1)


def _corners_size_ok(pts: np.ndarray, expected_m: float | None, tol_frac: float) -> bool:
    if expected_m is None or expected_m <= 0.0:
        return True
    sides = _edge_lengths(pts)
    return bool(np.all(np.abs(sides - expected_m) <= expected_m * tol_frac))


def _pnp_square_seed(
    uv_px: np.ndarray,
    base_from_cam: np.ndarray,
    intrinsics: CameraIntrinsics,
    size_m: float,
) -> np.ndarray | None:
    """Pure-Python 6-DoF square PnP fallback in base frame for a marker with bad/missing depth."""
    uv = np.asarray(uv_px, dtype=float).reshape(4, 2)
    h = 0.5 * float(size_m)
    local = np.array([[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]], dtype=float)
    fx, fy = float(intrinsics.k[0, 0]), float(intrinsics.k[1, 1])
    cx, cy = float(intrinsics.k[0, 2]), float(intrinsics.k[1, 2])
    u_norm = np.column_stack([(uv[:, 0] - cx) / fx, (uv[:, 1] - cy) / fy])
    d_norm = float(np.mean(np.linalg.norm(np.roll(u_norm, -1, axis=0) - u_norm, axis=1)))
    z0 = float(np.clip(size_m / max(d_norm, 1e-4), 0.04, 1.5))
    t0 = np.array([float(np.mean(u_norm[:, 0])) * z0, float(np.mean(u_norm[:, 1])) * z0, z0], dtype=float)
    yaw = float(np.arctan2(u_norm[1, 1] - u_norm[0, 1], u_norm[1, 0] - u_norm[0, 0]))
    x0 = np.concatenate([[0.0, 0.0, yaw], t0])
    eye4 = np.eye(4, dtype=float)

    def res(x: np.ndarray) -> np.ndarray:
        rot = Rotation.from_rotvec(x[:3]).as_matrix()
        pts_c = local @ rot.T + x[3:6]
        return (project_points(pts_c, eye4, intrinsics) - uv).ravel()

    sol = least_squares(res, x0, max_nfev=40)
    if sol.x[5] <= 0.03 or float(np.sqrt(np.mean(sol.fun ** 2))) > 5.0:
        return None
    rot = Rotation.from_rotvec(sol.x[:3]).as_matrix()
    pts_c = local @ rot.T + sol.x[3:6]
    return pts_c @ base_from_cam[:3, :3].T + base_from_cam[:3, 3]


def _pnp_fallback_seeds(
    pooled: dict[int, np.ndarray],
    wrist_views: list[WristObservation] | None,
    marker_sizes_m: float | dict[int, float] | None,
) -> dict[int, np.ndarray]:
    if not wrist_views or marker_sizes_m is None:
        return {}
    buckets: dict[int, list[np.ndarray]] = {}
    for view in wrist_views:
        for m, uv in view.corners_px.items():
            mid = int(m)
            size_m = None if mid in pooled else _marker_size(marker_sizes_m, mid)
            if size_m is None or size_m <= 0.0:
                continue
            seed = _pnp_square_seed(uv, view.base_from_cam, view.intrinsics, size_m)
            if seed is not None:
                buckets.setdefault(mid, []).append(seed)
    return {m: np.median(np.stack(obs, axis=0), axis=0) for m, obs in sorted(buckets.items())}


def pool_reference_seeds(
    view_corners: list[dict[int, np.ndarray]],
    *,
    overhead_corners: dict[int, np.ndarray] | None = None,
    wrist_views: list[WristObservation] | None = None,
    marker_sizes_m: float | dict[int, float] | None = None,
    size_tol_frac: float = 0.25,
) -> dict[int, np.ndarray]:
    """Pool initial 3D corner seeds across all setup views (plus optional PnP and overhead fallbacks).

    Uses the per-marker median across every wrist view that observed valid 3D corners. When
    `marker_sizes_m` is provided, rejects depth seeds whose side lengths deviate past
    `size_tol_frac` (e.g. curved-limb edge dropouts onto the background table) and recovers
    missing/rejected markers via pure-Python square PnP from `wrist_views`.
    """
    buckets: dict[int, list[np.ndarray]] = {}
    for corners in view_corners:
        for m, pts in corners.items():
            mid = int(m)
            arr = np.asarray(pts, dtype=float).reshape(4, 3)
            if _corners_size_ok(arr, _marker_size(marker_sizes_m, mid), size_tol_frac):
                buckets.setdefault(mid, []).append(arr)
    pooled = {m: np.median(np.stack(obs, axis=0), axis=0) for m, obs in sorted(buckets.items())}
    pooled.update(_pnp_fallback_seeds(pooled, wrist_views, marker_sizes_m))
    has_wrist_obs = any(v.corners_px for v in (wrist_views or ()))
    if not has_wrist_obs:
        for m, pts in (overhead_corners or {}).items():
            mid = int(m)
            arr = np.asarray(pts, dtype=float).reshape(4, 3)
            if mid not in pooled and _corners_size_ok(arr, _marker_size(marker_sizes_m, mid), size_tol_frac):
                pooled[mid] = arr
    return pooled


def _triangulate_single_marker(
    pts0: np.ndarray,
    obs_m: list[tuple[np.ndarray, CameraIntrinsics, np.ndarray, float]],
    expected_m: float | None,
    *,
    size_sigma_m: float,
    prior_sigma_m: float,
    huber_px: float,
) -> np.ndarray:
    """Solve 12-DoF 3D corners for one marker against fixed camera poses."""
    x0 = np.asarray(pts0, dtype=float).reshape(12)
    if not obs_m:
        return x0.reshape(4, 3)

    def residuals(x: np.ndarray) -> np.ndarray:
        pts = x.reshape(4, 3)
        parts = [((project_points(pts, t_bc, intr) - uv_obs) / sig_px).ravel() for t_bc, intr, uv_obs, sig_px in obs_m]
        if expected_m is not None:
            parts.append((_edge_lengths(pts) - expected_m) / size_sigma_m)
        parts.append((x - x0) / prior_sigma_m)
        return np.concatenate(parts)

    sol = least_squares(residuals, x0, loss="huber", f_scale=huber_px, max_nfev=120)
    return sol.x.reshape(4, 3)


def _solve_markers_for_views(
    seeds: dict[int, np.ndarray],
    mids: list[int],
    views: list[WristObservation],
    marker_sizes_m: float | dict[int, float] | None,
    *,
    size_sigma_m: float,
    prior_sigma_m: float,
    huber_px: float,
    anchor_views: list[WristObservation] | None = None,
) -> dict[int, np.ndarray]:
    """Triangulate all markers per-marker, optionally preferring multi-view anchor poses first."""
    out: dict[int, np.ndarray] = {}
    for m in mids:
        obs_all = [
            (v.base_from_cam, v.intrinsics, np.asarray(v.corners_px[m], float), v.sigma_px)
            for v in views
            if m in v.corners_px
        ]
        obs_use = obs_all
        if anchor_views is not None:
            obs_g0 = [
                (v.base_from_cam, v.intrinsics, np.asarray(v.corners_px[m], float), v.sigma_px)
                for v in anchor_views
                if m in v.corners_px
            ]
            if len(obs_g0) >= 2:
                obs_use = obs_g0
        out[m] = _triangulate_single_marker(
            seeds[m],
            obs_use,
            _marker_size(marker_sizes_m, m),
            size_sigma_m=size_sigma_m,
            prior_sigma_m=prior_sigma_m,
            huber_px=huber_px,
        )
    return out


OVERHEAD_SEAT_SIGMA_M = 0.0015   # how closely a sticker seen from one view keeps to the overhead's corners


def one_view_markers(wrist_views: list[WristObservation]) -> list[int]:
    """The stickers the wrist saw from one view only: one camera at one stop."""
    seen: dict[int, set] = {}
    for i, view in enumerate(wrist_views):
        where = (view.camera_id, view.pose_group if view.pose_group is not None else ("_view", i))
        for m in view.corners_px:
            seen.setdefault(int(m), set()).add(where)
    return sorted(m for m, views in seen.items() if len(views) == 1)


# The overhead reads, in a clear view, every sticker that stands to it at least this many times as large as the
# smallest sticker it read there. In the 22 scans of the kiosk's forearm on 2026-12-16 and 17 it read stickers from
# 12 mrad and missed real ones of up to 15 mrad (at most 1.2 times its smallest), and the old ink it never read stood
# at 22 and 28 (1.8 and 2.4 times); on the 2026-12-14 scalp the real ones it missed stood under 0.6 times.
OVERHEAD_READS_AT = 1.5


def apparent_size(corners: np.ndarray, edge_m: float, eye: np.ndarray, face: np.ndarray | None = None) -> float:
    """How large a sticker stands to a camera at `eye` (arm base): its edge times the cosine of the angle its face is
    seen at, over its distance (rad), and 0 when its face turns from the camera. `face` is its outward normal, else
    its corners give it (their order turns into the sticker)."""
    c = np.asarray(corners, float).reshape(4, 3)
    out = -np.cross(c[1] - c[0], c[3] - c[0]) if face is None else np.asarray(face, float)
    out = out / max(float(np.linalg.norm(out)), 1e-12)
    to = np.asarray(eye, float) - c.mean(axis=0)
    dist = max(float(np.linalg.norm(to)), 1e-9)
    return max(float(out @ to) / dist, 0.0) * float(edge_m) / dist


def missed_by_overhead(
    ref: ConstellationReference,
    overhead_corners: dict[int, np.ndarray],
    marker_sizes_m: dict[int, float],
    wrist_views: list[WristObservation],
    eye: np.ndarray,
    page_normal: np.ndarray,
    enrolled=(),
    *,
    reads_at: float = OVERHEAD_READS_AT,
) -> dict[int, tuple[float, int, float]]:
    """The stickers only the wrist read that the overhead at `eye`, which read `overhead_corners` with the arm clear
    of the page, would have read too: each stands to it at least `reads_at` times as large as the smallest sticker it
    read, and the limb's record (`enrolled`, the stickers the overhead read while it learnt the limb) does not hold
    it. They are no stickers but a wrist camera's false decode. On 2026-12-17 the old marker ink on a mannequin
    forearm, in sunlight, read as 300, which stood to the overhead at 22 mrad: it read 198 at 12 mrad and never 300.
    A sticker one view read is laid on the page (`page_normal`, out of the skin): one view does not fix its tilt.
    Returns {id: (its size to the overhead, the smallest read sticker, that one's size)}, rad."""
    read = [(apparent_size(c, marker_sizes_m[int(m)], eye), int(m))
            for m, c in overhead_corners.items() if int(m) in marker_sizes_m]
    floor, smallest = min(read, default=(0.0, -1))
    if floor <= 0.0:
        return {}
    one_view = set(one_view_markers(wrist_views))
    known = {int(m) for m in enrolled}
    missed = {}
    for m, c in ref.corners_base.items():
        if int(m) in overhead_corners or int(m) in known or int(m) not in marker_sizes_m:
            continue
        size = apparent_size(c, marker_sizes_m[int(m)], eye, page_normal if int(m) in one_view else None)
        if size >= reads_at * floor:
            missed[int(m)] = (size, smallest, floor)
    return missed


def overhead_held(ref: ConstellationReference, overhead: OverheadObservation | None) -> int:
    """How many of the reference's stickers an overhead observation holds: a sticker the reference does not hold
    (another limb's on the table) is none of them."""
    if overhead is None:
        return 0
    return len({int(m) for m in overhead.corners_base} & set(ref.corners_base))


def without_markers(ref: ConstellationReference, ids) -> ConstellationReference:
    """`ref` without the stickers `ids`."""
    drop = {int(m) for m in ids}
    return ConstellationReference(
        corners_base={m: c for m, c in ref.corners_base.items() if int(m) not in drop},
        overhead_bias={m: b for m, b in (getattr(ref, "overhead_bias", None) or {}).items() if int(m) not in drop},
        overhead_only=frozenset(m for m in (getattr(ref, "overhead_only", None) or ()) if int(m) not in drop),
    )


def _seat_one_view_markers(
    ref_map: dict[int, np.ndarray],
    wrist_views: list[WristObservation],
    overhead_corners: dict[int, np.ndarray] | None,
    marker_sizes_m: float | dict[int, float] | None,
    *,
    size_sigma_m: float,
    huber_px: float,
) -> dict[int, np.ndarray]:
    """`ref_map` with each sticker the wrist saw from one view, and the overhead saw too, triangulated again on the
    overhead's corners: moved by the offset that the stickers seen from two or more views share with the overhead,
    and held to that one view.

    One view fixes where a sticker stands across the image, never how it tilts. A 15 mm sticker read once at the far
    end of a forearm came out tilted some 45 deg, its corners 5 to 14 mm off the overhead's; when the depth hold's
    camera later saw it from the side, the solve leaned the constellation and flagged two still stickers as peeled."""
    if not overhead_corners:
        return ref_map
    one_view = [m for m in one_view_markers(wrist_views) if m in ref_map and m in overhead_corners]
    anchors = [m for m in ref_map if m in overhead_corners and m not in one_view
               and any(m in v.corners_px for v in wrist_views)]
    if not one_view or not anchors:
        return ref_map
    offset = np.median([np.asarray(overhead_corners[m], float).reshape(4, 3).mean(axis=0) - ref_map[m].mean(axis=0)
                        for m in anchors], axis=0)
    seated = dict(ref_map)
    for m in one_view:
        seen = [(v.base_from_cam, v.intrinsics, np.asarray(v.corners_px[m], float), v.sigma_px)
                for v in wrist_views if m in v.corners_px]
        seat = np.asarray(overhead_corners[m], float).reshape(4, 3) - offset
        seated[m] = _triangulate_single_marker(seat, seen, _marker_size(marker_sizes_m, m), size_sigma_m=size_sigma_m,
                                               prior_sigma_m=OVERHEAD_SEAT_SIGMA_M, huber_px=huber_px)
    return seated


def _align_stop_group(
    ref_map: dict[int, np.ndarray],
    g_views: list[WristObservation],
    c_ref: np.ndarray,
    *,
    huber_px: float,
    rot_sigma_rad: float = 0.15,
    trans_sigma_m: float = 0.030,
) -> list[WristObservation]:
    """Solve one shared SE(3) FK-drift correction for all cameras at one scan stop."""
    obs = [
        (ref_map[m], v.base_from_cam, v.intrinsics, np.asarray(uv, float), v.sigma_px)
        for v in g_views
        for m, uv in v.corners_px.items()
        if m in ref_map
    ]
    if not obs:
        return g_views

    def residuals(x: np.ndarray) -> np.ndarray:
        d_rot = Rotation.from_rotvec(x[:3]).as_matrix()
        d_trans = x[3:6]
        parts = [
            ((project_points((pts_b - c_ref - d_trans) @ d_rot + c_ref, t_bc, intr) - uv) / sig).ravel()
            for pts_b, t_bc, intr, uv, sig in obs
        ]
        parts.append(x[:3] / rot_sigma_rad)
        parts.append(x[3:6] / trans_sigma_m)
        return np.concatenate(parts)

    sol = least_squares(residuals, np.zeros(6, dtype=float), loss="huber", f_scale=huber_px, max_nfev=100)
    d_rot = Rotation.from_rotvec(sol.x[:3]).as_matrix()
    d_trans = sol.x[3:6]
    out: list[WristObservation] = []
    for v in g_views:
        t_new = np.array(v.base_from_cam, dtype=float)
        t_new[:3, :3] = d_rot @ t_new[:3, :3]
        t_new[:3, 3] = d_rot @ (t_new[:3, 3] - c_ref) + c_ref + d_trans
        out.append(replace(v, base_from_cam=t_new))
    return out


def _stop_align_ba(
    seeds: dict[int, np.ndarray],
    mids: list[int],
    wrist_views: list[WristObservation],
    groups: list[object],
    uniq_groups: list[object],
    marker_sizes_m: float | dict[int, float] | None,
    *,
    size_sigma_m: float,
    prior_sigma_m: float,
    huber_px: float,
    n_alt: int,
) -> tuple[dict[int, np.ndarray], list[WristObservation]]:
    """Alternating Stop-Align BA anchored on `uniq_groups[0]` (Stop 0 fixed)."""
    g0 = uniq_groups[0]
    g0_views = [v for v, vg in zip(wrist_views, groups, strict=True) if vg == g0]
    ref_map = _solve_markers_for_views(
        seeds, mids, wrist_views, marker_sizes_m,
        size_sigma_m=size_sigma_m, prior_sigma_m=prior_sigma_m, huber_px=huber_px, anchor_views=g0_views,
    )
    aligned = list(wrist_views)
    for _ in range(max(1, n_alt)):
        c_ref = np.mean([ref_map[m].mean(axis=0) for m in mids], axis=0)
        by_g = {
            g: (_align_stop_group(ref_map, [v for v, vg in zip(aligned, groups, strict=True) if vg == g],
                                  c_ref, huber_px=huber_px)
                if g != g0 else [v for v, vg in zip(aligned, groups, strict=True) if vg == g])
            for g in uniq_groups
        }
        cursors = dict.fromkeys(uniq_groups, 0)
        aligned = []
        for vg in groups:
            aligned.append(by_g[vg][cursors[vg]])
            cursors[vg] += 1
        ref_map = _solve_markers_for_views(
            seeds, mids, aligned, marker_sizes_m,
            size_sigma_m=size_sigma_m, prior_sigma_m=prior_sigma_m, huber_px=huber_px,
        )
    return ref_map, aligned


def triangulate_reference_aligned(
    initial_corners: dict[int, np.ndarray] | list[dict[int, np.ndarray]],
    wrist_views: list[WristObservation],
    *,
    overhead_corners: dict[int, np.ndarray] | None = None,
    marker_sizes_m: float | dict[int, float] | None = None,
    size_tol_frac: float = 0.25,
    size_sigma_m: float = 0.0015,
    prior_sigma_m: float = 0.005,
    huber_px: float = 2.0,
    ba_gate_px: float | None = 2.0,
    n_alt: int = 2,
) -> tuple[ConstellationReference, float | None]:
    """Refine 3D reference corners via fast per-marker triangulation + gated Stop-Align BA."""
    seed_views = initial_corners if isinstance(initial_corners, list) else [initial_corners]
    seeds = (
        pool_reference_seeds(
            seed_views,
            overhead_corners=overhead_corners,
            wrist_views=wrist_views,
            marker_sizes_m=marker_sizes_m,
            size_tol_frac=size_tol_frac,
        )
        if isinstance(initial_corners, list) or marker_sizes_m is not None
        else initial_corners
    )
    mids = sorted(seeds.keys())
    if not mids:
        raise ValueError("initial_corners must contain at least one marker")
    if not any(m in v.corners_px for v in wrist_views for m in mids):
        ref_map = {m: np.asarray(seeds[m], float).reshape(4, 3) for m in mids}
        bias = calibrate_overhead_bias(ref_map, overhead_corners) if overhead_corners else {}
        return ConstellationReference(
            corners_base=ref_map,
            overhead_bias=bias,
            overhead_only=frozenset(ref_map) if overhead_corners else frozenset(),
        ), None

    wrist_seen = {int(m) for v in wrist_views for m in v.corners_px}
    ref_map = _solve_markers_for_views(
        seeds, mids, wrist_views, marker_sizes_m,
        size_sigma_m=size_sigma_m, prior_sigma_m=prior_sigma_m, huber_px=huber_px,
    )
    views = wrist_views
    rms = reference_reproj_rms_px(ConstellationReference(ref_map), views)
    groups: list[object] = [v.pose_group if v.pose_group is not None else ("_view", i) for i, v in enumerate(wrist_views)]
    uniq_groups = list(dict.fromkeys(groups))
    if ba_gate_px is not None and rms is not None and rms > ba_gate_px and len(uniq_groups) >= 2:
        ref_map, views = _stop_align_ba(
            seeds, mids, wrist_views, groups, uniq_groups, marker_sizes_m,
            size_sigma_m=size_sigma_m, prior_sigma_m=prior_sigma_m, huber_px=huber_px, n_alt=n_alt,
        )
    ref_map = _seat_one_view_markers(ref_map, views, overhead_corners, marker_sizes_m,
                                     size_sigma_m=size_sigma_m, huber_px=huber_px)
    ref = ConstellationReference(
        corners_base=ref_map,
        overhead_bias=calibrate_overhead_bias(ref_map, overhead_corners) if overhead_corners else {},
        overhead_only=frozenset(m for m in ref_map if m not in wrist_seen),
    )
    return ref, reference_reproj_rms_px(ref, views)


def triangulate_reference(
    initial_corners: dict[int, np.ndarray] | list[dict[int, np.ndarray]],
    wrist_views: list[WristObservation],
    *,
    overhead_corners: dict[int, np.ndarray] | None = None,
    marker_sizes_m: float | dict[int, float] | None = None,
    size_tol_frac: float = 0.25,
    size_sigma_m: float = 0.0015,
    prior_sigma_m: float = 0.005,
    huber_px: float = 2.0,
    ba_gate_px: float | None = 2.0,
    n_alt: int = 2,
) -> ConstellationReference:
    """Refine 3D reference sticker corners via multi-view RGB bundle adjustment.

    Eliminates single-frame stereo depth parallax across wrist tilt angles. A sticker seen from one view is
    weakly anchored to its initial depth estimate, or, when the overhead read it, seated on the overhead's corners
    (`_seat_one_view_markers`): one view cannot fix its tilt.
    Accepts either a single seed dict or a list of per-view seed dicts (pooled across views).
    When `marker_sizes_m` is given, rejects corrupted depth seeds, recovers them via square PnP,
    and adds soft edge-length regularization (`size_sigma_m`) to break ray-depth scale drift.
    When `ba_gate_px` is set and rigid reprojection RMS exceeds it across >= 2 `pose_group` stops,
    runs alternating Stop-Align BA anchored on Stop 0 to absorb wide-swing FK drift.
    """
    ref, _ = triangulate_reference_aligned(
        initial_corners,
        wrist_views,
        overhead_corners=overhead_corners,
        marker_sizes_m=marker_sizes_m,
        size_tol_frac=size_tol_frac,
        size_sigma_m=size_sigma_m,
        prior_sigma_m=prior_sigma_m,
        huber_px=huber_px,
        ba_gate_px=ba_gate_px,
        n_alt=n_alt,
    )
    return ref


def reference_reproj_rms_px(
    ref: ConstellationReference,
    wrist_views: list[WristObservation],
) -> float | None:
    """Compute 2D reprojection RMS (pixels) of `ref.corners_base` across `wrist_views`."""
    reproj_sq: list[float] = []
    for view in wrist_views:
        for m, uv_obs in view.corners_px.items():
            pts = ref.corners_base.get(int(m))
            if pts is None:
                continue
            diff = project_points(pts, view.base_from_cam, view.intrinsics) - np.asarray(uv_obs, float)
            reproj_sq.extend(np.sum(diff ** 2, axis=1).tolist())
    return math.sqrt(float(np.mean(reproj_sq))) if reproj_sq else None


_EYE3 = np.eye(3, dtype=float)
_EYE3.setflags(write=False)


def _rodrigues(phi: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy SO(3) exponential map `exp([phi]_x)` matching `Rotation.from_rotvec(phi).as_matrix()`."""
    x, y, z = float(phi[0]), float(phi[1]), float(phi[2])
    theta2 = x * x + y * y + z * z
    skew = np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)), dtype=float)
    skew2 = skew @ skew
    if theta2 < 1e-10:
        return _EYE3 + (1.0 - theta2 / 6.0) * skew + (0.5 - theta2 / 24.0) * skew2
    theta = math.sqrt(theta2)
    return _EYE3 + (math.sin(theta) / theta) * skew + ((1.0 - math.cos(theta)) / theta2) * skew2


def _vec_to_se3(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _rodrigues(vec[:3]), vec[3:6].copy()


def _so3_left_jacobian(phi: np.ndarray) -> np.ndarray:
    """Exact SO(3) left Jacobian `J_l(phi)` so `d(exp([phi]_x) v)/d(phi) = -[exp([phi]_x) v]_x J_l(phi)`."""
    x, y, z = float(phi[0]), float(phi[1]), float(phi[2])
    theta2 = x * x + y * y + z * z
    skew = np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)), dtype=float)
    skew2 = skew @ skew
    if theta2 < 1e-10:
        return _EYE3 + 0.5 * skew + (1.0 / 6.0) * skew2
    theta = math.sqrt(theta2)
    a = (1.0 - math.cos(theta)) / theta2
    b = (theta - math.sin(theta)) / (theta2 * theta)
    return _EYE3 + a * skew + b * skew2


def _so3_left_jacobian_inv(psi: np.ndarray) -> np.ndarray:
    """Exact inverse SO(3) left Jacobian `J_l(psi)^{-1}`."""
    x, y, z = float(psi[0]), float(psi[1]), float(psi[2])
    theta2 = x * x + y * y + z * z
    skew = np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)), dtype=float)
    skew2 = skew @ skew
    if theta2 < 1e-8:
        return _EYE3 - 0.5 * skew + (1.0 / 12.0) * skew2
    theta = math.sqrt(theta2)
    half = 0.5 * theta
    c = (1.0 - half * math.cos(half) / math.sin(half)) / theta2
    return _EYE3 - 0.5 * skew + c * skew2


def _neg_skew_batch(pts: np.ndarray) -> np.ndarray:
    """Batch `-[p]_x` of shape `(N, 3, 3)` for `pts` of shape `(N, 3)`."""
    out = np.zeros((len(pts), 3, 3), dtype=float)
    out[:, 0, 1] = pts[:, 2]
    out[:, 0, 2] = -pts[:, 1]
    out[:, 1, 0] = -pts[:, 2]
    out[:, 1, 2] = pts[:, 0]
    out[:, 2, 0] = pts[:, 1]
    out[:, 2, 1] = -pts[:, 0]
    return out


def _rbf_kernel(pts_a: np.ndarray, pts_b: np.ndarray, sigma_m: float, ell_m: float) -> np.ndarray:
    d2 = np.sum((pts_a[:, None, :] - pts_b[None, :, :]) ** 2, axis=2)
    return (sigma_m ** 2) * np.exp(-0.5 * d2 / (ell_m ** 2))


@dataclass(frozen=True)
class WarpField:
    """Solved rigid + compliance-regularized non-rigid transform from reference to live frame."""

    rot: np.ndarray
    trans: np.ndarray
    warps_m: dict[int, np.ndarray]
    peel_flags: dict[int, float]
    modalities_used: tuple[str, ...]
    locked: bool
    reproj_rms_px: float | None
    _centers_ref: np.ndarray
    _alpha: np.ndarray | None
    _sigma_warp_m: float
    _ell_warp_m: float
    excluded_markers: tuple[int, ...] = ()
    priors_used: tuple[CoarsePosePrior, ...] | None = None

    @property
    def se3(self) -> np.ndarray:
        """4x4 SE(3) rigid transform mapping reference arm-base -> live arm-base."""
        out = np.eye(4, dtype=float)
        out[:3, :3] = self.rot
        out[:3, 3] = self.trans
        return out

    @property
    def peel_zscores(self) -> dict[int, float]:
        """Per-marker peel z-scores exceeding `peel_sigma_gate` (alias of `peel_flags`)."""
        return dict(self.peel_flags)

    def _gp_warp(self, p_ref: np.ndarray) -> np.ndarray:
        if self._alpha is None or len(self._centers_ref) == 0:
            return np.zeros_like(p_ref, dtype=float)
        pts = np.atleast_2d(np.asarray(p_ref, dtype=float))
        diff = pts[:, None, :] - self._centers_ref[None, :, :]
        k_mat = (self._sigma_warp_m ** 2) * np.exp(-0.5 * np.sum(diff ** 2, axis=2) / (self._ell_warp_m ** 2))
        out = k_mat @ self._alpha
        return out[0] if np.asarray(p_ref).ndim == 1 else out

    def apply_point(self, p_ref: np.ndarray) -> np.ndarray:
        """Transform a single 3D reference point into the current frame."""
        p = np.asarray(p_ref, dtype=float).reshape(3)
        out = self.rot @ p + self.trans
        if self._alpha is None or len(self._centers_ref) == 0:
            return out
        return out + self._gp_warp(p)

    def apply_point_normal(self, p_ref: np.ndarray, n_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Transform a 3D point and unit surface normal via the local deformation gradient."""
        p = np.asarray(p_ref, dtype=float).reshape(3)
        n = np.asarray(n_ref, dtype=float).reshape(3)
        n = n / max(float(np.linalg.norm(n)), 1e-12)
        p_rigid = self.rot @ p + self.trans
        if self._alpha is None or len(self._centers_ref) == 0:
            n_cur = self.rot @ n
            return p_rigid, n_cur / max(float(np.linalg.norm(n_cur)), 1e-12)

        diff = p[None, :] - self._centers_ref
        k_vec = (self._sigma_warp_m ** 2) * np.exp(-0.5 * np.sum(diff ** 2, axis=1) / (self._ell_warp_m ** 2))
        p_cur = p_rigid + k_vec @ self._alpha
        dk_dp = -(k_vec[:, None] / (self._ell_warp_m ** 2)) * diff
        jac_w = self._alpha.T @ dk_dp
        def_grad = self.rot + jac_w
        n_cur = np.linalg.solve(def_grad.T, n)
        return p_cur, n_cur / max(float(np.linalg.norm(n_cur)), 1e-12)

    def apply_points_normals(
        self, pts_ref: np.ndarray, normals_ref: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Transform arrays of points `(N, 3)` and unit normals `(N, 3)`."""
        pts = np.asarray(pts_ref, dtype=float).reshape(-1, 3)
        nrms = np.asarray(normals_ref, dtype=float).reshape(-1, 3)
        out_p = np.empty_like(pts)
        out_n = np.empty_like(nrms)
        for i in range(len(pts)):
            out_p[i], out_n[i] = self.apply_point_normal(pts[i], nrms[i])
        return out_p, out_n

    def apply_nonrigid_over_rigid(
        self, pts_rigid: np.ndarray, normals_rigid: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply only the non-rigid GP displacement + Jacobian normal tilt over rigid-corrected `(pts, normals)`."""
        pts = np.asarray(pts_rigid, dtype=float).reshape(-1, 3)
        nrms = np.asarray(normals_rigid, dtype=float).reshape(-1, 3)
        nrms = nrms / np.maximum(np.linalg.norm(nrms, axis=1, keepdims=True), 1e-12)
        if self._alpha is None or len(self._centers_ref) == 0:
            return pts.copy(), nrms
        pts_ref = (pts - self.trans) @ self.rot
        out_p = pts + self._gp_warp(pts_ref)
        out_n = np.empty_like(nrms)
        eye3 = np.eye(3, dtype=float)
        rot_t = self.rot.T
        for i, (p_ref, n_r) in enumerate(zip(pts_ref, nrms, strict=True)):
            diff = p_ref[None, :] - self._centers_ref
            k_vec = (self._sigma_warp_m ** 2) * np.exp(-0.5 * np.sum(diff ** 2, axis=1) / (self._ell_warp_m ** 2))
            dk_dp = -(k_vec[:, None] / (self._ell_warp_m ** 2)) * diff
            jac_w = self._alpha.T @ dk_dp
            n_cur = np.linalg.solve((eye3 + jac_w @ rot_t).T, n_r)
            out_n[i] = n_cur / max(float(np.linalg.norm(n_cur)), 1e-12)
        return out_p, out_n

    def unapply_nonrigid_over_rigid(self, pts_live: np.ndarray, iters: int = 4) -> np.ndarray:
        """Invert the non-rigid GP warp residual back to rigid-corrected coordinates via fixed-point iteration."""
        raw = np.asarray(pts_live, dtype=float)
        pts = raw.reshape(-1, 3)
        if self._alpha is None or len(self._centers_ref) == 0:
            return raw.copy()
        p_rigid = pts.copy()
        for _ in range(max(1, int(iters))):
            p_ref = (p_rigid - self.trans) @ self.rot
            p_rigid = pts - self._gp_warp(p_ref)
        return p_rigid[0] if raw.ndim == 1 else p_rigid


def fused_priors(warp: WarpField, priors: list[CoarsePosePrior] | None) -> list[CoarsePosePrior]:
    """Priors used for this warp, even when two candidate readings name the same source."""
    used = getattr(warp, "priors_used", None)
    if used is not None:
        return list(used)
    modalities = getattr(warp, "modalities_used", None)
    return [p for p in priors or () if modalities is None or getattr(p, "source", None) in modalities]


@dataclass(frozen=True)
class _SubsetSpec:
    """Pre-extracted observation and conditioning problem specification for `_solve_subset`."""

    seed_rot: np.ndarray
    seed_trans: np.ndarray
    n_sub: int
    obs_pos: list[int]
    unobs_pos: list[int]
    w_entries: list[tuple]
    ov_entries: list[tuple]
    active_priors: list[CoarsePosePrior]
    prior_centre: np.ndarray   # the stickers' centre: a prior's position holds there, not at the arm's base a lever away
    oop_dirs: list[np.ndarray]
    n_anchor: np.ndarray
    ray_dir: np.ndarray | None
    obs_centroid: np.ndarray | None
    c_seed: np.ndarray | None
    l_oo_inv: np.ndarray | None
    cond_map: np.ndarray | None
    gp_jac_block: np.ndarray | None
    p_dim: int
    n_res: int
    oop_sigma_rad: float
    narrow_ray_sigma_m: float

    @property
    def use_sub_warp(self) -> bool:
        return self.l_oo_inv is not None and len(self.obs_pos) > 0


def _eval_subset_residuals(spec: _SubsetSpec, dx: np.ndarray) -> np.ndarray:
    drot, dtrans = _vec_to_se3(dx[:6])  # arm-model: not joints; 6-DOF SE(3) delta vector
    rot, trans = drot @ spec.seed_rot, spec.seed_trans + dtrans
    w_obs = dx[6:].reshape(len(spec.obs_pos), 3) if spec.use_sub_warp else None
    out = np.empty(spec.n_res, dtype=float)
    row = _fill_obs_residuals(spec, out, rot, trans, w_obs)
    return _fill_prior_residuals(spec, out, rot, trans, w_obs, row)


def _fill_obs_residuals(
    spec: _SubsetSpec,
    out: np.ndarray,
    rot: np.ndarray,
    trans: np.ndarray,
    w_obs: np.ndarray | None,
) -> int:
    row = 0
    for ois, ref_pts, uv_obs, inv_sig, rot_cb, trans_bc, intr in spec.w_entries:
        n_pts = len(ref_pts)
        pts_cur = ref_pts @ rot.T + trans
        if w_obs is not None:
            pts_cur = pts_cur + np.repeat(w_obs[ois], 4, axis=0)
        pts_cam = (pts_cur - trans_bc) @ rot_cb.T
        z = np.maximum(pts_cam[:, 2], 1e-6)
        x, y = pts_cam[:, 0] / z, pts_cam[:, 1] / z
        k1, k2, p1, p2, k3 = intr.dist
        r2 = x * x + y * y
        radial = 1.0 + r2 * (k1 + r2 * (k2 + k3 * r2))
        xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        end = row + 2 * n_pts
        out[row:end:2] = (intr.k[0, 0] * xd + intr.k[0, 2] - uv_obs[:, 0]) * inv_sig
        out[row + 1:end:2] = (intr.k[1, 1] * yd + intr.k[1, 2] - uv_obs[:, 1]) * inv_sig
        row = end
    for ois, ref_pts, p3_arm, inv_sig in spec.ov_entries:
        pts_cur = ref_pts @ rot.T + trans
        if w_obs is not None:
            pts_cur = pts_cur + np.repeat(w_obs[ois], 4, axis=0)
        end = row + 3 * len(ref_pts)
        out[row:end] = ((pts_cur - p3_arm) * inv_sig).ravel()
        row = end
    return row


def _fill_prior_residuals(
    spec: _SubsetSpec,
    out: np.ndarray,
    rot: np.ndarray,
    trans: np.ndarray,
    w_obs: np.ndarray | None,
    row: int,
) -> np.ndarray:
    for prior in spec.active_priors:
        out[row:row + 3] = Rotation.from_matrix(rot @ prior.rot.T).as_rotvec() / prior.sigma_rot_rad
        out[row + 3:row + 6] = ((rot - prior.rot) @ spec.prior_centre + trans - prior.trans) / prior.sigma_pos_m
        row += 6
    if spec.oop_dirs:
        n_in_ref = rot.T @ spec.n_anchor
        for d in spec.oop_dirs:
            out[row] = float(d @ n_in_ref) / spec.oop_sigma_rad
            row += 1
    if spec.ray_dir is not None and spec.obs_centroid is not None and spec.c_seed is not None:
        out[row] = float(((rot @ spec.obs_centroid + trans) - spec.c_seed) @ spec.ray_dir) / spec.narrow_ray_sigma_m
        row += 1
    if w_obs is not None and spec.l_oo_inv is not None:
        out[row:row + 3 * len(spec.obs_pos)] = (spec.l_oo_inv @ w_obs).ravel()
    return out


def _init_subset_jacobian(spec: _SubsetSpec) -> np.ndarray:
    """Allocate a Jacobian buffer and fill all pose-invariant blocks once per solve."""
    jac = np.zeros((spec.n_res, spec.p_dim), dtype=float)
    row = sum(2 * len(e[1]) for e in spec.w_entries)
    for ois, ref_pts, _, inv_sig in spec.ov_entries:
        n_rows = 3 * len(ref_pts)
        end = row + n_rows
        eye_rows = (inv_sig[:, :, None] * _EYE3).reshape(n_rows, 3)
        jac[row:end, 3:6] = eye_rows
        if spec.use_sub_warp:
            for k, oi in enumerate(ois):
                col = 6 + 3 * int(oi)
                jac[row + 12 * k:row + 12 * (k + 1), col:col + 3] = eye_rows[12 * k:12 * (k + 1)]
        row = end
    for prior in spec.active_priors:
        jac[row + 3:row + 6, 3:6] = _EYE3 / prior.sigma_pos_m
        row += 6
    row += len(spec.oop_dirs)
    if spec.ray_dir is not None and spec.obs_centroid is not None and spec.c_seed is not None:
        jac[row, 3:6] = spec.ray_dir / spec.narrow_ray_sigma_m
        row += 1
    if spec.gp_jac_block is not None:
        jac[row:row + 3 * len(spec.obs_pos), 6:] = spec.gp_jac_block
    return jac


def _eval_subset_jacobian(spec: _SubsetSpec, dx: np.ndarray, jac: np.ndarray | None = None) -> np.ndarray:
    drot, dtrans = _vec_to_se3(dx[:6])  # arm-model: not joints; 6-DOF SE(3) delta vector
    rot, trans = drot @ spec.seed_rot, spec.seed_trans + dtrans
    j_left = _so3_left_jacobian(dx[:3])
    w_obs = dx[6:].reshape(len(spec.obs_pos), 3) if spec.use_sub_warp else None
    pre = jac is not None
    if not pre:
        jac = _init_subset_jacobian(spec)
    row = _fill_obs_jacobian(spec, jac, rot, trans, j_left, w_obs)
    return _fill_prior_jacobian(spec, jac, rot, j_left, row)


def _fill_obs_jacobian(
    spec: _SubsetSpec,
    jac: np.ndarray,
    rot: np.ndarray,
    trans: np.ndarray,
    j_left: np.ndarray,
    w_obs: np.ndarray | None,
) -> int:
    row = 0
    for ois, ref_pts, _, inv_sig, rot_cb, trans_bc, intr in spec.w_entries:
        c_rot = ref_pts @ rot.T
        pts_cur = c_rot + trans + (np.repeat(w_obs[ois], 4, axis=0) if w_obs is not None else 0.0)
        _, jp = _project_points_and_jac(pts_cur, rot_cb, trans_bc, intr, need_uv=False)
        jp_s = jp * inv_sig
        n_rows = 2 * len(ref_pts)
        end = row + n_rows
        cx, cy, cz = c_rot[:, 0:1], c_rot[:, 1:2], c_rot[:, 2:3]
        j0, j1, j2 = jp_s[:, :, 0], jp_s[:, :, 1], jp_s[:, :, 2]
        jp_skew = np.empty_like(jp_s)
        jp_skew[:, :, 0] = j2 * cy - j1 * cz
        jp_skew[:, :, 1] = j0 * cz - j2 * cx
        jp_skew[:, :, 2] = j1 * cx - j0 * cy
        jac[row:end, 0:3] = jp_skew.reshape(n_rows, 3) @ j_left
        jp_flat = jp_s.reshape(n_rows, 3)
        jac[row:end, 3:6] = jp_flat
        if w_obs is not None:
            for k, oi in enumerate(ois):
                col = 6 + 3 * int(oi)
                jac[row + 8 * k:row + 8 * (k + 1), col:col + 3] = jp_flat[8 * k:8 * (k + 1)]
        row = end
    for _, ref_pts, _, inv_sig in spec.ov_entries:
        c_rot = ref_pts @ rot.T
        n_rows = 3 * len(ref_pts)
        end = row + n_rows
        jac[row:end, 0:3] = (_neg_skew_batch(c_rot) * inv_sig[:, :, None]).reshape(n_rows, 3) @ j_left
        row = end
    return row


def _fill_prior_jacobian(
    spec: _SubsetSpec,
    jac: np.ndarray,
    rot: np.ndarray,
    j_left: np.ndarray,
    row: int,
) -> np.ndarray:
    for prior in spec.active_priors:
        psi = Rotation.from_matrix(rot @ prior.rot.T).as_rotvec()
        jac[row:row + 3, 0:3] = (_so3_left_jacobian_inv(psi) @ j_left) / prior.sigma_rot_rad
        jac[row + 3:row + 6, 0:3] = -(ConstellationTracker._skew(rot @ spec.prior_centre) @ j_left) / prior.sigma_pos_m
        row += 6
    for d in spec.oop_dirs:
        jac[row, 0:3] = -(spec.n_anchor @ ConstellationTracker._skew(rot @ d) @ j_left) / spec.oop_sigma_rad
        row += 1
    if spec.ray_dir is not None and spec.obs_centroid is not None and spec.c_seed is not None:
        jac[row, 0:3] = -(spec.ray_dir @ ConstellationTracker._skew(rot @ spec.obs_centroid) @ j_left) / spec.narrow_ray_sigma_m
        row += 1
    return jac


def _unpack_subset_solution(spec: _SubsetSpec, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    drot_hat, dtrans_hat = _vec_to_se3(x[:6])  # arm-model: not joints; 6-DOF SE(3) delta vector
    rot_hat, trans_hat = drot_hat @ spec.seed_rot, spec.seed_trans + dtrans_hat
    if not spec.use_sub_warp:
        return rot_hat, trans_hat, np.zeros((spec.n_sub, 3), dtype=float)
    w_obs = x[6:].reshape(len(spec.obs_pos), 3)
    if len(spec.obs_pos) == spec.n_sub:
        return rot_hat, trans_hat, w_obs
    w_sub = np.zeros((spec.n_sub, 3), dtype=float)
    w_sub[spec.obs_pos] = w_obs
    if spec.unobs_pos and spec.cond_map is not None:
        w_sub[spec.unobs_pos] = spec.cond_map @ w_obs
    return rot_hat, trans_hat, w_sub


def _huber_cost(r: np.ndarray, delta: float) -> float:
    """Exact SciPy `loss='huber'` objective: 0.5 * sum(r^2 if |r|<=delta else 2*delta*|r|-delta^2)."""
    ar = np.abs(r)
    return 0.5 * float(np.sum(np.where(ar <= delta, ar * ar, 2.0 * delta * ar - delta * delta)))


def _huber_lm_solve(
    residuals,
    jacobian,
    x0: np.ndarray,
    *,
    delta: float,
    max_nfev: int,
    tol: float = 1e-6,
) -> tuple[np.ndarray, float]:
    """Fast pure-NumPy damped IRLS Levenberg-Marquardt for small dense Huber least-squares problems."""
    x = np.asarray(x0, dtype=float).copy()
    r = residuals(x)
    c = _huber_cost(r, delta)
    lam = 1e-6
    idx = np.arange(len(x))
    nfev = 1
    while nfev < max_nfev:
        j_mat = jacobian(x)
        ar = np.abs(r)
        w = np.where(ar <= delta, 1.0, delta / np.maximum(ar, 1e-12))
        jw = j_mat * w[:, None]
        h_mat = jw.T @ j_mat
        g = jw.T @ r
        if float(np.max(np.abs(g))) < tol:
            break
        diag = np.maximum(h_mat[idx, idx], 1e-6)
        accepted = False
        for _ in range(6):
            if nfev >= max_nfev:
                break
            h_damped = h_mat.copy()
            h_damped[idx, idx] += lam * diag
            try:
                step = -np.linalg.solve(h_damped, g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            xn = x + step
            rn = residuals(xn)
            nfev += 1
            cn = _huber_cost(rn, delta)
            if cn < c:
                dc = c - cn
                x, r, c = xn, rn, cn
                lam = max(lam * 0.3, 1e-9)
                accepted = True
                if dc <= tol * max(c, 1.0) and float(np.linalg.norm(step)) < tol:
                    return x, c
                break
            lam *= 5.0
        if not accepted:
            break
    return x, c


class ConstellationTracker:
    """Stateful multi-modal 3D fiducial constellation + non-rigid tissue tracker."""

    def __init__(
        self,
        reference: ConstellationReference,
        profile: ComplianceProfile | str = "scalp_rigid",
        *,
        huber_scale: float = 2.5,
        max_nfev: int = 120,
    ) -> None:
        self.reference = reference
        self.profile = COMPLIANCE_PROFILES[profile] if isinstance(profile, str) else profile
        self.huber_scale = float(huber_scale)
        self.max_nfev = int(max_nfev)

        self._mids = reference.marker_ids()
        self._excluded: set[int] = set()
        self._use_warp = self.profile.sigma_warp_m > 1e-6
        self._ref_normal = (
            fit_constellation_frame(reference.corners_base)[:3, 2]
            if reference.corners_base else np.array([0.0, 0.0, 1.0], dtype=float)
        )
        self._rebuild_marker_index()

        self._last_rot = np.eye(3, dtype=float)
        self._prev_rot = np.eye(3, dtype=float)
        self._anchor_rot = np.eye(3, dtype=float)
        self._last_trans = np.zeros(3, dtype=float)

    def _rebuild_marker_index(self) -> None:
        self._active_mids = [m for m in self._mids if m not in self._excluded]
        self._mid_idx = {m: i for i, m in enumerate(self._active_mids)}
        if self._active_mids:
            self._centers_ref = np.array(
                [self.reference.corners_base[m].mean(axis=0) for m in self._active_mids], dtype=float
            )
        else:
            self._centers_ref = np.zeros((0, 3), dtype=float)
        self._gp_subspace_cache: dict[
            tuple[tuple[int, ...], tuple[int, ...]],
            tuple[np.ndarray, np.ndarray | None, np.ndarray],
        ] = {}
        self._gp_pred_cache: dict[tuple[int, tuple[int, ...]], tuple[np.ndarray, float]] = {}
        if self._use_warp and self._active_mids:
            k_gp = _rbf_kernel(
                self._centers_ref, self._centers_ref, self.profile.sigma_warp_m, self.profile.ell_warp_m
            )
            self._k_gp = k_gp + (1e-8 ** 2) * np.eye(len(self._active_mids))
            self._l_gp_inv = np.linalg.inv(np.linalg.cholesky(self._k_gp))
            self._gp_jac_full = np.kron(self._l_gp_inv, _EYE3)
        else:
            self._k_gp = None
            self._l_gp_inv = None
            self._gp_jac_full = None
            self._l_gp_inv = None

    def active_marker_ids(self) -> list[int]:
        """Return currently active (non-excluded) reference marker IDs."""
        return list(self._active_mids)

    def exclude_markers(self, ids) -> list[int]:
        """Exclude peeled/detached marker IDs from future solves and return remaining active IDs."""
        self._excluded.update(int(m) for m in ids if int(m) in self.reference.corners_base)
        self._rebuild_marker_index()
        return self.active_marker_ids()

    def reset(self) -> None:
        """Reset warm-start pose to identity."""
        self._last_rot = np.eye(3, dtype=float)
        self._prev_rot = np.eye(3, dtype=float)
        self._anchor_rot = np.eye(3, dtype=float)
        self._last_trans = np.zeros(3, dtype=float)

    def set_seed_pose(self, rot: np.ndarray, trans: np.ndarray) -> None:
        """Warm-start SE(3) pose `(rot, trans)` from a coarse Kabsch or prior alignment."""
        self._last_rot = np.asarray(rot, dtype=float).reshape(3, 3).copy()
        self._prev_rot = self._last_rot.copy()
        self._anchor_rot = self._last_rot.copy()
        self._last_trans = np.asarray(trans, dtype=float).reshape(3).copy()

    def _collect_active_modalities(
        self,
        wrist_obs: list[WristObservation],
        overhead: OverheadObservation | None,
        priors: list[CoarsePosePrior],
    ) -> tuple[list[WristObservation], OverheadObservation | None, list[CoarsePosePrior], tuple[str, ...]]:
        used: list[str] = []
        active_w: list[WristObservation] = []
        for obs in wrist_obs:
            if any(m in self._mid_idx for m in obs.corners_px):
                active_w.append(obs)
                used.append(obs.camera_id)

        active_ov: OverheadObservation | None = None
        blended = None if overhead is None else self._near_the_last_solve(overhead).blended()
        # Light readings add to a solve that something firmer holds. They do not make one.
        if blended is not None and self._overhead_ids(blended, self._mid_idx, firm=not active_w):
            active_ov = blended
            used.append(blended.source)
            if any(m in self._mid_idx for m in blended.weights):
                used.append(CURVED_SOURCE)

        active_priors = [p for p in priors if p.valid and p.sigma_pos_m > 0 and p.sigma_rot_rad > 0]
        for p in active_priors:
            used.append(p.source)
        return active_w, active_ov, active_priors, tuple(used)

    def _near_the_last_solve(self, overhead: OverheadObservation) -> OverheadObservation:
        """`overhead` without the curved readings farther than CURVED_GATE_M from where the last solve put the sticker.

        At an end of the limb no other sticker is read, even a light reading decides where the skin is."""
        ref = self.reference

        def off_m(m: int, corners: np.ndarray) -> float:
            last = ref.corners_base[m] @ self._last_rot.T + self._last_trans
            return float(np.linalg.norm((np.asarray(corners, float) - ref.overhead_bias[m] - last).mean(axis=0)))

        return replace(overhead, curved_base={
            m: c for m, c in overhead.curved_base.items()
            if m in ref.corners_base and m in ref.overhead_bias and off_m(m, c) <= self.CURVED_GATE_M
        })

    def _overhead_ids(self, active_ov: OverheadObservation | None, among, *, firm: bool = False) -> list[int]:
        """The stickers `among` these the overhead places: read, with a bias from set-up."""
        if active_ov is None:
            return []
        return [m for m in active_ov.corners_base
                if m in among and m in self.reference.overhead_bias and (not firm or active_ov.firm(m))]

    def _overhead_sigma(self, active_ov: OverheadObservation | None) -> float:
        """A detector reading's error in this solve: a lone sticker's is widened, and a light reading is no company."""
        if active_ov is None:
            return 1.0
        n_firm = len(self._overhead_ids(active_ov, self._mid_idx, firm=True))
        return active_ov.sigma_m if n_firm >= 2 else active_ov.sigma_m * active_ov.single_tag_scale

    def _prior_centre(self) -> np.ndarray:
        """Where a prior's position is compared with the stickers' pose: the centre of all the reference stickers."""
        return np.mean([c.mean(axis=0) for c in self.reference.corners_base.values()], axis=0)

    def _agreeing_priors(
        self,
        active_w: list[WristObservation],
        active_ov: OverheadObservation | None,
        active_priors: list[CoarsePosePrior],
        sig_ov: float,
        use_warp: bool,
    ) -> tuple[list[CoarsePosePrior], tuple[np.ndarray, np.ndarray, np.ndarray, float] | None]:
        """Return the agreeing priors and the sticker-only solution used to judge them, if measured.

        A head pose read while the arm hides the face can be tens of degrees out under a sigma of a few. Fused, it
        bends the solve until still stickers read as peeled. Where the stickers leave a tilt free every prior stays."""
        seen = self._observed_active_ids(active_w, active_ov)
        if not active_priors or len(seen) < 3 or self._oop_conditioning(active_w, active_ov, [], self._active_mids)[0]:
            return active_priors, None
        stickers_sol = self._solve_subset(
            active_w, active_ov, [], self._last_rot, self._last_trans, sig_ov, use_warp,
        )
        rot, trans, _, _ = stickers_sol
        centre = np.mean([self.reference.corners_base[m].mean(axis=0) for m in seen], axis=0)

        def off_sigmas(prior: CoarsePosePrior) -> float:
            turn = float(Rotation.from_matrix(rot @ prior.rot.T).magnitude())
            shift = float(np.linalg.norm((rot - prior.rot) @ centre + trans - prior.trans))
            return max(turn / prior.sigma_rot_rad, shift / prior.sigma_pos_m)

        return [p for p in active_priors if off_sigmas(p) <= self.PRIOR_AGREE_SIGMA], stickers_sol

    def _build_warp_field(
        self,
        rot: np.ndarray,
        trans: np.ndarray,
        warps: np.ndarray,
        modalities: tuple[str, ...],
        locked: bool,
        reproj_rms_px: float | None,
        *,
        peel_flags_override: dict[int, float] | None = None,
        priors_used: tuple[CoarsePosePrior, ...] = (),
    ) -> WarpField:
        warps_map = {m: warps[i].copy() for i, m in enumerate(self._active_mids)}
        peel_flags: dict[int, float] = {}
        if self._use_warp and self._k_gp is not None and len(self._active_mids) > 0:
            alpha = np.linalg.solve(self._k_gp, warps)
            if peel_flags_override is not None:
                peel_flags = dict(peel_flags_override)
            else:
                for m, w_vec in warps_map.items():
                    z_score = float(np.linalg.norm(w_vec) / self.profile.sigma_warp_m)
                    if z_score > self.profile.peel_sigma_gate:
                        peel_flags[m] = round(z_score, 2)
        else:
            alpha = None

        return WarpField(
            rot=rot,
            trans=trans,
            warps_m=warps_map,
            peel_flags=peel_flags,
            modalities_used=modalities,
            locked=locked,
            reproj_rms_px=reproj_rms_px,
            _centers_ref=self._centers_ref,
            _alpha=alpha,
            _sigma_warp_m=self.profile.sigma_warp_m,
            _ell_warp_m=self.profile.ell_warp_m,
            excluded_markers=tuple(sorted(self._excluded)),
            priors_used=priors_used,
        )

    def _wrist_residuals(
        self,
        active_w: list[WristObservation],
        rot: np.ndarray,
        trans: np.ndarray,
        w_mat: np.ndarray,
        mid_idx: dict[int, int] | None = None,
    ) -> list[np.ndarray]:
        parts: list[np.ndarray] = []
        lookup = self._mid_idx if mid_idx is None else mid_idx
        for obs in active_w:
            for m, uv_obs in obs.corners_px.items():
                idx = lookup.get(m)
                if idx is None:
                    continue
                pts_cur = self.reference.corners_base[m] @ rot.T + trans + w_mat[idx]
                uv_pred = project_points(pts_cur, obs.base_from_cam, obs.intrinsics)
                parts.append(((uv_pred - np.asarray(uv_obs, float)) / obs.sigma_px).ravel())
        return parts

    def _overhead_residuals(
        self,
        active_ov: OverheadObservation | None,
        sig_ov: float,
        rot: np.ndarray,
        trans: np.ndarray,
        w_mat: np.ndarray,
        mid_idx: dict[int, int] | None = None,
    ) -> list[np.ndarray]:
        if active_ov is None:
            return []
        parts: list[np.ndarray] = []
        lookup = self._mid_idx if mid_idx is None else mid_idx
        for m, p3_obs in active_ov.corners_base.items():
            idx = lookup.get(m)
            bias = self.reference.overhead_bias.get(m)
            if idx is None or bias is None:
                continue
            p3_arm = np.asarray(p3_obs, float) - bias
            pts_cur = self.reference.corners_base[m] @ rot.T + trans + w_mat[idx]
            parts.append(((pts_cur - p3_arm) / active_ov.marker_sigma(m, sig_ov)).ravel())
        return parts

    def _reproj_rms(
        self,
        active_w: list[WristObservation],
        rot: np.ndarray,
        trans: np.ndarray,
        w_mat: np.ndarray,
    ) -> float | None:
        reproj_sq: list[float] = []
        for obs in active_w:
            for m, uv_obs in obs.corners_px.items():
                idx = self._mid_idx.get(m)
                if idx is None:
                    continue
                pts_cur = self.reference.corners_base[m] @ rot.T + trans + w_mat[idx]
                diff = project_points(pts_cur, obs.base_from_cam, obs.intrinsics) - np.asarray(uv_obs, float)
                reproj_sq.extend(np.sum(diff ** 2, axis=1).tolist())
        return math.sqrt(float(np.mean(reproj_sq))) if reproj_sq else None

    def _observed_active_ids(
        self, active_w: list[WristObservation], active_ov: OverheadObservation | None,
    ) -> list[int]:
        """The stickers firmly read (`OverheadObservation.firm`)."""
        seen = {m for obs in active_w for m in obs.corners_px if m in self._mid_idx}
        seen.update(self._overhead_ids(active_ov, self._mid_idx, firm=True))
        return sorted(seen)

    OOP_MIN_SPREAD_2D_M = 0.010
    OOP_MIN_BASELINE_1D_M = 0.025
    OOP_SIGMA_RAD = 0.002
    NARROW_RAY_SIGMA_M = 0.0015
    PRIOR_AGREE_SIGMA = 5.0   # a coarse prior further than this from a pose the stickers fix is not fused
    CURVED_GATE_M = 0.008      # between two solves a limb moves a few millimetres; past this the reading is wrong

    def _tangent_basis(self, obs_mids: list[int]) -> tuple[np.ndarray, np.ndarray, float, float]:
        n_ref = self._ref_normal
        ref_ax = np.array([1.0, 0.0, 0.0]) if abs(n_ref[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        v0_fb = ref_ax - float(ref_ax @ n_ref) * n_ref
        v0_fb /= max(float(np.linalg.norm(v0_fb)), 1e-12)
        v1_fb = np.cross(n_ref, v0_fb)
        if len(obs_mids) < 2:
            return v0_fb, v1_fb, 0.0, 0.0
        c_obs = np.array([self.reference.corners_base[m].mean(axis=0) for m in obs_mids], dtype=float)
        d_obs = c_obs - c_obs.mean(axis=0)
        d_tan = d_obs - (d_obs @ n_ref)[:, None] * n_ref
        _, _, vt_tan = np.linalg.svd(d_tan, full_matrices=False)
        v0 = vt_tan[0] - float(vt_tan[0] @ n_ref) * n_ref
        v0_norm = float(np.linalg.norm(v0))
        if v0_norm < 1e-9:
            return v0_fb, v1_fb, 0.0, 0.0
        v0 /= v0_norm
        v1 = np.cross(n_ref, v0)
        v1 /= max(float(np.linalg.norm(v1)), 1e-12)
        return v0, v1, float(np.ptp(d_obs @ v0)), float(np.ptp(d_obs @ v1))

    def _oop_conditioning(
        self,
        active_w: list[WristObservation],
        active_ov: OverheadObservation | None,
        active_priors: list[CoarsePosePrior],
        mids: list[int],
    ) -> tuple[list[np.ndarray], np.ndarray | None, np.ndarray | None]:
        """Identify unconstrained OOP tilt axes & monocular ray depth for narrow/collinear subsets."""
        if active_priors:
            return [], None, None
        mid_set = set(mids)
        seen = {m for obs in active_w for m in obs.corners_px if m in mid_set}
        seen.update(self._overhead_ids(active_ov, mid_set, firm=True))
        obs_mids = sorted(seen)
        if not obs_mids:
            return [], None, None
        v0, v1, span_0, span_1 = self._tangent_basis(obs_mids)
        oop_dirs: list[np.ndarray] = []
        if span_1 < self.OOP_MIN_SPREAD_2D_M:
            oop_dirs.append(v1)
        if span_0 < self.OOP_MIN_BASELINE_1D_M:
            oop_dirs.append(v0)
        ray_dir, obs_centroid = None, None
        if len(obs_mids) <= 2 and span_0 < self.OOP_MIN_BASELINE_1D_M and active_ov is None and len(active_w) == 1:
            ray = np.asarray(active_w[0].base_from_cam[:3, 2], float)
            r_norm = float(np.linalg.norm(ray))
            if r_norm > 1e-12:
                ray_dir = ray / r_norm
                obs_centroid = np.mean([self.reference.corners_base[m].mean(axis=0) for m in obs_mids], axis=0)
        return oop_dirs, ray_dir, obs_centroid

    def _subset_obs_partition(
        self,
        mids: list[int],
        active_w: list[WristObservation],
        active_ov: OverheadObservation | None,
    ) -> tuple[list[int], list[int], dict[int, int]]:
        mid_set = set(mids)
        seen = {m for obs in active_w for m in obs.corners_px if m in mid_set}
        seen.update(self._overhead_ids(active_ov, mid_set))
        obs_pos = [i for i, m in enumerate(mids) if m in seen]
        unobs_pos = [i for i, m in enumerate(mids) if m not in seen]
        obs_mid_idx = {mids[i]: k for k, i in enumerate(obs_pos)}
        return obs_pos, unobs_pos, obs_mid_idx

    def _subset_gp_subspace(
        self,
        mids: list[int],
        obs_pos: list[int],
        unobs_pos: list[int],
        use_warp: bool,
        allowed_mids: list[int] | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        if not (use_warp and self._k_gp is not None and obs_pos):
            return None, None, None
        if len(obs_pos) == len(mids) and allowed_mids is None and self._l_gp_inv is not None:
            return self._l_gp_inv, None, self._gp_jac_full
        idx_obs = tuple(self._mid_idx[mids[i]] for i in obs_pos)
        idx_unobs = tuple(self._mid_idx[mids[i]] for i in unobs_pos)
        cache_key = (idx_obs, idx_unobs)
        cached = self._gp_subspace_cache.get(cache_key)
        if cached is not None:
            return cached
        k_oo = self._k_gp[np.ix_(idx_obs, idx_obs)]
        l_oo_inv = np.linalg.inv(np.linalg.cholesky(k_oo))
        gp_jac = np.kron(l_oo_inv, _EYE3)
        if not idx_unobs:
            res = (l_oo_inv, None, gp_jac)
        else:
            k_uo = self._k_gp[np.ix_(idx_unobs, idx_obs)]
            res = (l_oo_inv, np.linalg.solve(k_oo, k_uo.T).T, gp_jac)
        self._gp_subspace_cache[cache_key] = res
        return res

    def _subset_obs_entries(
        self,
        active_w: list[WristObservation],
        active_ov: OverheadObservation | None,
        obs_mid_idx: dict[int, int],
        sig_ov: float,
    ) -> tuple[list[tuple], list[tuple]]:
        w_entries: list[tuple] = []
        for obs in active_w:
            t_bc = np.asarray(obs.base_from_cam, dtype=float)
            rot_cb, trans_bc = t_bc[:3, :3].T, t_bc[:3, 3]
            inv_sig = 1.0 / float(obs.sigma_px)
            ois, refs, uvs = [], [], []
            for m, uv_obs in obs.corners_px.items():
                oi = obs_mid_idx.get(m)
                if oi is None:
                    continue
                ois.append(oi)
                refs.append(self.reference.corners_base[m])
                uvs.append(np.asarray(uv_obs, float))
            if ois:
                w_entries.append((np.asarray(ois, dtype=int), np.vstack(refs), np.vstack(uvs),
                                  inv_sig, rot_cb, trans_bc, obs.intrinsics))
        ov_entries: list[tuple] = []
        mids = self._overhead_ids(active_ov, obs_mid_idx)
        if mids:
            ov_entries.append((
                np.asarray([obs_mid_idx[m] for m in mids], dtype=int),
                np.vstack([self.reference.corners_base[m] for m in mids]),
                np.vstack([np.asarray(active_ov.corners_base[m], float) - self.reference.overhead_bias[m] for m in mids]),
                np.repeat([[1.0 / active_ov.marker_sigma(m, sig_ov)] for m in mids], 4, axis=0),
            ))
        return w_entries, ov_entries

    def _build_subset_problem(
        self,
        active_w: list[WristObservation],
        active_ov: OverheadObservation | None,
        active_priors: list[CoarsePosePrior],
        seed_rot: np.ndarray,
        seed_trans: np.ndarray,
        sig_ov: float,
        use_warp: bool,
        *,
        allowed_mids: list[int] | None = None,
        init_rot: np.ndarray | None = None,
        init_trans: np.ndarray | None = None,
        init_w: np.ndarray | None = None,
    ):
        mids = self._active_mids if allowed_mids is None else allowed_mids
        obs_pos, unobs_pos, obs_mid_idx = self._subset_obs_partition(mids, active_w, active_ov)
        l_oo_inv, cond_map, gp_jac_block = self._subset_gp_subspace(mids, obs_pos, unobs_pos, use_warp, allowed_mids)
        w_entries, ov_entries = self._subset_obs_entries(active_w, active_ov, obs_mid_idx, sig_ov)
        oop_dirs, ray_dir, obs_centroid = (
            self._oop_conditioning(active_w, active_ov, active_priors, mids)
            if (allowed_mids is None or (active_ov is None and len(active_w) == 1))
            else ([], None, None)
        )
        c_seed = None if obs_centroid is None else (seed_rot @ obs_centroid + seed_trans)
        use_sub_warp = l_oo_inv is not None and len(obs_pos) > 0
        n_warp = 3 * len(obs_pos) if use_sub_warp else 0
        use_ray = ray_dir is not None and obs_centroid is not None and c_seed is not None
        spec = _SubsetSpec(
            seed_rot=seed_rot,
            seed_trans=seed_trans,
            n_sub=len(mids),
            obs_pos=obs_pos,
            unobs_pos=unobs_pos,
            w_entries=w_entries,
            ov_entries=ov_entries,
            active_priors=active_priors,
            prior_centre=self._prior_centre(),
            oop_dirs=oop_dirs,
            n_anchor=self._anchor_rot @ self._ref_normal,
            ray_dir=ray_dir,
            obs_centroid=obs_centroid,
            c_seed=c_seed,
            l_oo_inv=l_oo_inv,
            cond_map=cond_map,
            gp_jac_block=gp_jac_block if use_sub_warp else None,
            p_dim=6 + n_warp,
            n_res=sum(2 * len(e[1]) for e in w_entries) + sum(3 * len(e[1]) for e in ov_entries)
            + 6 * len(active_priors) + len(oop_dirs) + int(use_ray) + n_warp,
            oop_sigma_rad=self.OOP_SIGMA_RAD,
            narrow_ray_sigma_m=self.NARROW_RAY_SIGMA_M,
        )
        dx0 = np.zeros(spec.p_dim, dtype=float)  # arm-model: not joints; 6-DOF SE(3) + observed warp delta
        if init_rot is not None and init_trans is not None:
            dx0[:3] = Rotation.from_matrix(init_rot @ seed_rot.T).as_rotvec()
            dx0[3:6] = init_trans - seed_trans
        if init_w is not None and use_sub_warp:
            dx0[6:] = init_w[[self._mid_idx[mids[i]] for i in obs_pos]].ravel()
        jac_buf = _init_subset_jacobian(spec) if spec.n_res > 0 else None
        return (
            dx0,
            lambda dx: _eval_subset_residuals(spec, dx),
            lambda dx: _eval_subset_jacobian(spec, dx, jac_buf),
            lambda x: _unpack_subset_solution(spec, x),
            spec.n_res,
        )

    def _solve_subset(
        self,
        active_w: list[WristObservation],
        active_ov: OverheadObservation | None,
        active_priors: list[CoarsePosePrior],
        seed_rot: np.ndarray,
        seed_trans: np.ndarray,
        sig_ov: float,
        use_warp: bool,
        *,
        allowed_mids: list[int] | None = None,
        max_nfev: int | None = None,
        tol: float = 1e-6,
        init_rot: np.ndarray | None = None,
        init_trans: np.ndarray | None = None,
        init_w: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        dx0, residuals, jacobian, unpack, n_res = self._build_subset_problem(
            active_w, active_ov, active_priors, seed_rot, seed_trans, sig_ov, use_warp,
            allowed_mids=allowed_mids, init_rot=init_rot, init_trans=init_trans, init_w=init_w,
        )
        if n_res == 0:
            rot_hat, trans_hat, w_sub = unpack(dx0)
            return rot_hat, trans_hat, w_sub, 0.0
        nfev = self.max_nfev if max_nfev is None else int(max_nfev)
        x_hat, cost = _huber_lm_solve(
            residuals, jacobian, dx0, delta=self.huber_scale, max_nfev=nfev, tol=tol,
        )
        rot_hat, trans_hat, w_sub = unpack(x_hat)
        return rot_hat, trans_hat, w_sub, float(cost)

    def _obs_system_at(
        self,
        marker_id: int,
        pts_pred: np.ndarray,
        active_w: list[WristObservation],
        active_ov: OverheadObservation | None,
        sig_ov: float,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        y_parts: list[np.ndarray] = []
        h_parts: list[np.ndarray] = []
        r_diag: list[float] = []
        if active_ov is not None and marker_id in active_ov.corners_base and marker_id in self.reference.overhead_bias:
            p3_arm = np.asarray(active_ov.corners_base[marker_id], float) - self.reference.overhead_bias[marker_id]
            y_parts.append((p3_arm - pts_pred).ravel())
            h_parts.append(np.vstack([np.eye(3, dtype=float)] * 4))
            r_diag.extend([active_ov.marker_sigma(marker_id, sig_ov) ** 2] * 12)
        for obs in active_w:
            if marker_id not in obs.corners_px:
                continue
            t_bc = np.asarray(obs.base_from_cam, dtype=float)
            uv0, j_pts = _project_points_and_jac(pts_pred, t_bc[:3, :3].T, t_bc[:3, 3], obs.intrinsics)
            y_parts.append(np.asarray(obs.corners_px[marker_id], float).reshape(4, 2).ravel() - uv0.ravel())
            h_parts.append(j_pts.reshape(8, 3))
            r_diag.extend([obs.sigma_px ** 2] * 8)
        if not y_parts:
            return None
        y = np.concatenate(y_parts)
        h_mat = np.vstack(h_parts)
        r_inv = 1.0 / np.maximum(np.asarray(r_diag, dtype=float), 1e-18)
        return h_mat.T @ (r_inv * y), h_mat.T @ (r_inv[:, None] * h_mat)

    def _gp_pred_for_marker(self, marker_id: int, sub_mids: list[int]) -> tuple[np.ndarray, float]:
        cache_key = (int(marker_id), tuple(sub_mids))
        cached = self._gp_pred_cache.get(cache_key)
        if cached is not None:
            return cached
        sub_idx = [self._mid_idx[k] for k in sub_mids]
        k_ss = self._k_gp[np.ix_(sub_idx, sub_idx)]
        m_idx = self._mid_idx.get(marker_id)
        if m_idx is not None:
            k_ms = self._k_gp[m_idx, sub_idx]
            k_mm = float(self._k_gp[m_idx, m_idx])
        else:
            c_m = self.reference.corners_base[marker_id].mean(axis=0, keepdims=True)
            k_ms = _rbf_kernel(c_m, self._centers_ref[sub_idx], self.profile.sigma_warp_m, self.profile.ell_warp_m)[0]
            k_mm = self.profile.sigma_warp_m ** 2 + (1e-8 ** 2)
        alpha = np.linalg.solve(k_ss, k_ms)
        var_cond = max(k_mm - float(k_ms @ alpha), 1e-12)
        res = (alpha, var_cond)
        self._gp_pred_cache[cache_key] = res
        return res

    def _marker_obs_system(
        self,
        marker_id: int,
        active_w: list[WristObservation],
        active_ov: OverheadObservation | None,
        sig_ov: float,
        rot_sub: np.ndarray,
        trans_sub: np.ndarray,
        w_sub: np.ndarray,
        sub_mids: list[int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
        alpha, var_cond = self._gp_pred_for_marker(marker_id, sub_mids)
        w_pred = alpha @ w_sub
        pts_pred = self.reference.corners_base[marker_id] @ rot_sub.T + trans_sub + w_pred
        sys_at = self._obs_system_at(marker_id, pts_pred, active_w, active_ov, sig_ov)
        if sys_at is None:
            return None
        return sys_at[0], sys_at[1], pts_pred, var_cond

    @staticmethod
    def _skew(vec: np.ndarray) -> np.ndarray:
        x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
        return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=float)

    def _accumulate_marker_info(
        self,
        h_mat: np.ndarray,
        marker_id: int,
        idx: int,
        rot_sub: np.ndarray,
        trans_sub: np.ndarray,
        w_vec: np.ndarray,
        active_w: list[WristObservation],
        active_ov: OverheadObservation | None,
        sig_ov: float,
    ) -> None:
        p_dim = h_mat.shape[1]
        c_rot = self.reference.corners_base[marker_id] @ rot_sub.T
        pts_cur = c_rot + trans_sub + w_vec
        eye3 = np.eye(3, dtype=float)
        col_w = slice(6 + 3 * idx, 6 + 3 * (idx + 1)) if p_dim > 6 else None
        if active_ov is not None and marker_id in active_ov.corners_base and marker_id in self.reference.overhead_bias:
            w_ov = 1.0 / max(active_ov.marker_sigma(marker_id, sig_ov) ** 2, 1e-18)
            for c in range(4):
                j_ov = np.zeros((3, p_dim), dtype=float)
                j_ov[:, 0:3] = -self._skew(c_rot[c])
                j_ov[:, 3:6] = eye3
                if col_w is not None:
                    j_ov[:, col_w] = eye3
                h_mat += w_ov * (j_ov.T @ j_ov)
        for obs in active_w:
            if marker_id not in obs.corners_px:
                continue
            t_bc = np.asarray(obs.base_from_cam, dtype=float)
            _, j_proj = _project_points_and_jac(pts_cur, t_bc[:3, :3].T, t_bc[:3, 3], obs.intrinsics)
            w_w = 1.0 / max(obs.sigma_px ** 2, 1e-18)
            j_se3 = np.empty((8, 6), dtype=float)
            for c in range(4):
                jp = j_proj[c]
                j_se3[2 * c:2 * c + 2, 0:3] = -jp @ self._skew(c_rot[c])
                j_se3[2 * c:2 * c + 2, 3:6] = jp
            h_mat[0:6, 0:6] += w_w * (j_se3.T @ j_se3)
            if col_w is not None:
                jp_flat = j_proj.reshape(8, 3)
                h_se3_w = w_w * (j_se3.T @ jp_flat)
                h_mat[0:6, col_w] += h_se3_w
                h_mat[col_w, 0:6] += h_se3_w.T
                h_mat[col_w, col_w] += w_w * (jp_flat.T @ jp_flat)

    def _subset_covariance(
        self,
        active_w: list[WristObservation],
        active_ov: OverheadObservation | None,
        active_priors: list[CoarsePosePrior] | tuple[CoarsePosePrior, ...],
        sig_ov: float,
        rot_sub: np.ndarray,
        trans_sub: np.ndarray,
        w_sub: np.ndarray,
        sub_mids: list[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        n_sub = len(sub_mids)
        use_gp = self._k_gp is not None
        p_dim = 6 + (3 * n_sub if use_gp else 0)
        h_mat = np.zeros((p_dim, p_dim), dtype=float)
        if use_gp:
            sub_idx = [self._mid_idx[k] for k in sub_mids]
            k_ss = self._k_gp[np.ix_(sub_idx, sub_idx)]
            h_mat[6:, 6:] += np.kron(np.linalg.inv(k_ss), np.eye(3, dtype=float))
        else:
            k_ss = np.zeros((0, 0), dtype=float)
        at_centre = np.hstack([-self._skew(rot_sub @ self._prior_centre()), np.eye(3)])
        for prior in active_priors:
            h_mat[0:3, 0:3] += np.eye(3, dtype=float) / (prior.sigma_rot_rad ** 2)
            h_mat[:6, :6] += at_centre.T @ at_centre / (prior.sigma_pos_m ** 2)
        for idx, m in enumerate(sub_mids):
            self._accumulate_marker_info(
                h_mat, m, idx, rot_sub, trans_sub, w_sub[idx], active_w, active_ov, sig_ov
            )
        h_mat[0:6, 0:6] += 1e-4 * np.eye(6, dtype=float)
        return np.linalg.inv(h_mat), k_ss

    def _predicted_marker_cov(
        self,
        marker_id: int,
        rot_sub: np.ndarray,
        sub_mids: list[int],
        cov_sub: np.ndarray,
        k_ss: np.ndarray,
        var_cond: float,
    ) -> np.ndarray:
        c_m_rot = self.reference.corners_base[marker_id].mean(axis=0) @ rot_sub.T
        if self._k_gp is None:
            j_m = np.zeros((3, 6), dtype=float)
            j_m[:, 0:3] = -self._skew(c_m_rot)
            j_m[:, 3:6] = np.eye(3, dtype=float)
            return j_m @ cov_sub @ j_m.T
        alpha, _ = self._gp_pred_for_marker(marker_id, sub_mids)
        j_m = np.zeros((3, 6 + 3 * len(sub_mids)), dtype=float)
        j_m[:, 0:3] = -self._skew(c_m_rot)
        j_m[:, 3:6] = np.eye(3, dtype=float)
        j_m[:, 6:] = np.kron(alpha, np.eye(3, dtype=float))
        return var_cond * np.eye(3, dtype=float) + j_m @ cov_sub @ j_m.T

    @staticmethod
    def _innovation_zscore(
        hr_y: np.ndarray,
        a_mat: np.ndarray,
        sigma_pred: np.ndarray,
        *,
        calibrate_dof: bool = False,
    ) -> float:
        evals, evecs = np.linalg.eigh(a_mat)
        cutoff = 1e-12 * max(float(evals.max()), 1.0)
        keep = evals > cutoff
        if not np.any(keep):
            return 0.0
        v_r = evecs[:, keep]
        lam_r = evals[keep]
        d_hat = (v_r.T @ hr_y) / lam_r
        s_mat = np.diag(1.0 / lam_r) + v_r.T @ sigma_pred @ v_r
        t_k = max(0.0, float(d_hat @ np.linalg.solve(s_mat, d_hat)))
        dof = int(np.sum(keep))
        if calibrate_dof and dof > 1:
            p_val = float(chi2.sf(t_k, dof))
            if p_val > 1e-300:
                return max(0.0, float(norm.isf(0.5 * p_val)))
        return math.sqrt(t_k)

    def _loo_marker_zscore(
        self,
        marker_id: int,
        active_w: list[WristObservation],
        active_ov: OverheadObservation | None,
        sig_ov: float,
        rot_sub: np.ndarray,
        trans_sub: np.ndarray,
        w_sub: np.ndarray,
        sub_mids: list[int],
        active_priors: list[CoarsePosePrior] | tuple[CoarsePosePrior, ...] = (),
        *,
        cov_info: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> float:
        sys_res = self._marker_obs_system(
            marker_id, active_w, active_ov, sig_ov, rot_sub, trans_sub, w_sub, sub_mids
        )
        if sys_res is None:
            return 0.0
        hr_y, a_mat, _, var_cond = sys_res
        if cov_info is None:
            cov_info = self._subset_covariance(
                active_w, active_ov, active_priors, sig_ov, rot_sub, trans_sub, w_sub, sub_mids
            )
        sigma_pred = self._predicted_marker_cov(marker_id, rot_sub, sub_mids, cov_info[0], cov_info[1], var_cond)
        return self._innovation_zscore(hr_y, a_mat, sigma_pred)

    @staticmethod
    def _normal_offset_from_system(
        pts_pred: np.ndarray,
        hr_y: np.ndarray,
        a_mat: np.ndarray,
        active_w: list[WristObservation],
    ) -> float | None:
        if float(np.linalg.eigvalsh(a_mat)[0]) < 1e2:
            return None
        d_obs = np.linalg.solve(a_mat + 1e-6 * np.eye(3), hr_y)
        n_raw = np.cross(pts_pred[1] - pts_pred[0], pts_pred[2] - pts_pred[0])
        n_norm = float(np.linalg.norm(n_raw))
        if n_norm < 1e-12:
            return None
        n_loc = n_raw / n_norm
        v_out = (np.mean([obs.base_from_cam[:3, 3] for obs in active_w], axis=0) - pts_pred.mean(axis=0)
                 if active_w else np.array([0.0, 0.0, 1.0]))
        if float(n_loc @ v_out) < 0.0:
            n_loc = -n_loc
        return float(d_obs @ n_loc)

    def _marker_normal_offset(
        self,
        marker_id: int,
        active_w: list[WristObservation],
        active_ov: OverheadObservation | None,
        sig_ov: float,
        rot_sub: np.ndarray,
        trans_sub: np.ndarray,
        w_sub: np.ndarray,
        sub_mids: list[int],
    ) -> float | None:
        sys_res = self._marker_obs_system(
            marker_id, active_w, active_ov, sig_ov, rot_sub, trans_sub, w_sub, sub_mids
        )
        if sys_res is None:
            return None
        hr_y, a_mat, pts_pred, _ = sys_res
        return self._normal_offset_from_system(pts_pred, hr_y, a_mat, active_w)

    def marker_normal_offset_for_warp(
        self,
        marker_id: int,
        warp: WarpField,
        active_w: list[WristObservation],
        active_ov: OverheadObservation | None,
    ) -> float | None:
        """Estimated outward normal displacement (m) of `marker_id` relative to `warp`."""
        if marker_id not in self.reference.corners_base:
            return None
        c_ref = self.reference.corners_base[marker_id]
        pts_pred = c_ref @ warp.rot.T + warp.trans + warp._gp_warp(c_ref.mean(axis=0))
        sig_ov = float(active_ov.sigma_m) if active_ov is not None else 1.0
        sys_at = self._obs_system_at(marker_id, pts_pred, active_w, active_ov, sig_ov)
        if sys_at is None:
            return None
        return self._normal_offset_from_system(pts_pred, sys_at[0], sys_at[1], active_w)

    def marker_relock_residual(
        self,
        marker_id: int,
        warp: WarpField,
        wrist: list[WristObservation] | None,
        overhead: OverheadObservation | None,
        priors: list[CoarsePosePrior] | None = None,
    ) -> tuple[float, float | None]:
        """Return `(z_score, normal_offset_m)` for `marker_id` predicted from the active subset `warp`."""
        active_w, active_ov, active_priors, _ = self._collect_active_modalities(
            wrist or [], overhead, fused_priors(warp, priors),
        )
        sig_ov = self._overhead_sigma(active_ov)
        noff = self.marker_normal_offset_for_warp(marker_id, warp, active_w, active_ov)
        if self._k_gp is not None and self._active_mids:
            w_sub = np.array([warp.warps_m.get(m, np.zeros(3)) for m in self._active_mids], dtype=float)
            z_m = self._loo_marker_zscore(
                marker_id, active_w, active_ov, sig_ov, warp.rot, warp.trans, w_sub,
                self._active_mids, active_priors,
            )
            return z_m, noff
        c_ref = self.reference.corners_base[marker_id]
        sys_at = self._obs_system_at(marker_id, c_ref @ warp.rot.T + warp.trans, active_w, active_ov, sig_ov)
        if sys_at is None:
            return 0.0, noff
        if self._active_mids:
            w_zero = np.zeros((len(self._active_mids), 3), dtype=float)
            cov_sub, k_ss = self._subset_covariance(
                active_w, active_ov, active_priors, sig_ov, warp.rot, warp.trans, w_zero, self._active_mids,
            )
            sigma_pred = self._predicted_marker_cov(marker_id, warp.rot, self._active_mids, cov_sub, k_ss, 0.0)
        else:
            sigma_pred = np.zeros((3, 3), dtype=float)
        return self._innovation_zscore(sys_at[0], sys_at[1], sigma_pred, calibrate_dof=True), noff

    def _best_loo_candidate(
        self,
        candidates: list[int],
        pool_mids: list[int],
        active_w: list[WristObservation],
        active_ov: OverheadObservation | None,
        active_priors: list[CoarsePosePrior],
        seed_rot: np.ndarray,
        seed_trans: np.ndarray,
        sig_ov: float,
        *,
        init_rot: np.ndarray | None = None,
        init_trans: np.ndarray | None = None,
        init_w: np.ndarray | None = None,
    ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, list[int], float]:
        best = None
        max_iter = min(self.max_nfev, 50)
        for m in candidates:
            sub = [k for k in pool_mids if k != m]
            rot_s, trans_s, w_s, cost_s = self._solve_subset(
                active_w, active_ov, active_priors, seed_rot, seed_trans, sig_ov, True,
                allowed_mids=sub, max_nfev=max_iter, tol=1e-4,
                init_rot=init_rot, init_trans=init_trans, init_w=init_w,
            )
            if best is None or cost_s < best[0]:
                best = (cost_s, m, rot_s, trans_s, w_s, sub)
        _, m_best, rot_b, trans_b, w_b, sub_b = best
        z_loo = self._loo_marker_zscore(
            m_best, active_w, active_ov, sig_ov, rot_b, trans_b, w_b, sub_b, active_priors
        )
        return m_best, rot_b, trans_b, w_b, sub_b, z_loo

    def _obs_dof(
        self,
        active_w: list[WristObservation],
        active_ov: OverheadObservation | None,
        active_priors: list[CoarsePosePrior] | tuple[CoarsePosePrior, ...],
        mids: set[int],
    ) -> int:
        n_obs = sum(8 for o in active_w for m in o.corners_px if m in mids)
        n_obs += 12 * len(self._overhead_ids(active_ov, mids))
        return n_obs + 6 * len(active_priors)

    def _l2o_anomaly_ok(
        self,
        active_w: list[WristObservation],
        active_ov: OverheadObservation | None,
        active_priors: list[CoarsePosePrior] | tuple[CoarsePosePrior, ...],
        sub2: list[int],
        cost_full: float,
        cost2: float,
        gp_chi2_full: float,
        force: bool,
    ) -> bool:
        delta_chi2 = 2.0 * (cost_full - cost2)
        if delta_chi2 <= 4.0:
            return False
        if force or gp_chi2_full > 4.0:
            return True
        dof_full = max(self._obs_dof(active_w, active_ov, active_priors, set(self._active_mids)) - 6, 1)
        dof_sub2 = max(self._obs_dof(active_w, active_ov, active_priors, set(sub2)) - 6, 1)
        if 2.0 * cost_full > dof_full + 1.5 * math.sqrt(2.0 * dof_full):
            return True
        return 2.0 * cost2 < 0.20 * dof_sub2 and delta_chi2 > 6.0

    def _best_l2o_pair(
        self,
        cands: list[int],
        active_w: list[WristObservation],
        active_ov: OverheadObservation | None,
        active_priors: list[CoarsePosePrior],
        seed_rot: np.ndarray,
        seed_trans: np.ndarray,
        sig_ov: float,
        *,
        init_rot: np.ndarray | None = None,
        init_trans: np.ndarray | None = None,
        init_w: np.ndarray | None = None,
    ) -> tuple[float, int, int, int, np.ndarray, np.ndarray, np.ndarray, list[int], float | None, float | None] | None:
        max_iter = min(self.max_nfev, 45)
        inward_tol = max(0.5 * self.profile.sigma_warp_m, 0.0020)
        best = None
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                m1, m2 = cands[i], cands[j]
                sub2 = [m for m in self._active_mids if m not in (m1, m2)]
                rot2, trans2, w2, cost2 = self._solve_subset(
                    active_w, active_ov, active_priors, seed_rot, seed_trans, sig_ov, True,
                    allowed_mids=sub2, max_nfev=max_iter, tol=1e-4,
                    init_rot=init_rot, init_trans=init_trans, init_w=init_w,
                )
                if best is not None and best[1] == 0 and cost2 >= best[0]:
                    continue
                n1 = self._marker_normal_offset(m1, active_w, active_ov, sig_ov, rot2, trans2, w2, sub2)
                n2 = self._marker_normal_offset(m2, active_w, active_ov, sig_ov, rot2, trans2, w2, sub2)
                inward_cnt = int(n1 is not None and n1 < -inward_tol) + int(n2 is not None and n2 < -inward_tol)
                score = (inward_cnt, cost2)
                if best is None or score < (best[1], best[0]):
                    best = (cost2, inward_cnt, m1, m2, rot2, trans2, w2, sub2, n1, n2)
        return best

    def _best_l2o_peels(
        self,
        obs_mids: list[int],
        active_w: list[WristObservation],
        active_ov: OverheadObservation | None,
        active_priors: list[CoarsePosePrior],
        seed_rot: np.ndarray,
        seed_trans: np.ndarray,
        sig_ov: float,
        z_gp_full: dict[int, float],
        gate: float,
        cost_full: float,
        gp_chi2_full: float,
        force: bool,
        rot_full: np.ndarray | None = None,
        trans_full: np.ndarray | None = None,
        warps_full: np.ndarray | None = None,
    ) -> dict[int, float]:
        max_cands = 6  # arm-model: not joints; bound pairwise L2O candidate count
        cands = (obs_mids if len(obs_mids) <= max_cands
                 else sorted(obs_mids, key=lambda m: z_gp_full.get(m, 0.0), reverse=True)[:max_cands])
        best = self._best_l2o_pair(
            cands, active_w, active_ov, active_priors, seed_rot, seed_trans, sig_ov,
            init_rot=rot_full, init_trans=trans_full, init_w=warps_full,
        )
        if best is None:
            return {}
        cost2, _, m1, m2, rot2, trans2, w2, sub2, n1, n2 = best
        if not self._l2o_anomaly_ok(active_w, active_ov, active_priors, sub2, cost_full, cost2, gp_chi2_full, force):
            return {}
        if (len(sub2) == 2 and active_ov is None and len(active_w) == 1 and gp_chi2_full <= 4.0
                and rot_full is not None and float(Rotation.from_matrix(rot2 @ rot_full.T).magnitude()) > 0.08):
            return {}
        cov_info = self._subset_covariance(active_w, active_ov, active_priors, sig_ov, rot2, trans2, w2, sub2)
        z1 = self._loo_marker_zscore(
            m1, active_w, active_ov, sig_ov, rot2, trans2, w2, sub2, active_priors, cov_info=cov_info
        )
        z2 = self._loo_marker_zscore(
            m2, active_w, active_ov, sig_ov, rot2, trans2, w2, sub2, active_priors, cov_info=cov_info
        )
        min_out = min(n1, n2) if (n1 is not None and n2 is not None) else -1.0
        out_thresh = max(2.0 * self.profile.sigma_warp_m, 0.0035)
        asym_peel = (
            (max(z1, z2) > gate or math.hypot(z1, z2) > 1.05 * gate)
            and min(z1, z2) > 0.45 * gate
            and min_out > out_thresh
        )
        if (z1 > gate and z2 > gate) or asym_peel:
            return {
                m1: round(max(z1, z_gp_full.get(m1, 0.0)), 2),
                m2: round(max(z2, z_gp_full.get(m2, 0.0)), 2),
            }
        return {}

    def _guard_three_marker_loo(
        self,
        rem_obs: list[int],
        m_next: int,
        rot_next: np.ndarray,
        trans_next: np.ndarray,
        w_next: np.ndarray,
        sub_next: list[int],
        z_next: float,
        flags: dict[int, float],
        active_w: list[WristObservation],
        active_ov: OverheadObservation | None,
        active_priors: list[CoarsePosePrior],
        seed_rot: np.ndarray,
        seed_trans: np.ndarray,
        sig_ov: float,
        inward_tol: float,
    ) -> bool:
        """Stop LOO loop cleanly if dropping m_next from a 3-marker pool leaves an inward/tilted 2-marker pair."""
        noff_next = self._marker_normal_offset(
            m_next, active_w, active_ov, sig_ov, rot_next, trans_next, w_next, sub_next,
        )
        if noff_next is not None and noff_next < -inward_tol:
            for m in rem_obs:
                if m != m_next:
                    flags[m] = round(max(z_next, flags.get(m, 0.0)), 2)
            return True
        rem2 = [m for m in rem_obs if m != m_next]
        if len(rem2) != 2:
            return False
        c_a = self.reference.corners_base[rem2[0]].mean(axis=0)
        c_b = self.reference.corners_base[rem2[1]].mean(axis=0)
        baseline = max(float(np.linalg.norm(c_a - c_b)), 1e-3)
        tilt_tol = max(0.055, 1.25 * self.profile.sigma_warp_m / baseline)
        ref_rot = active_priors[0].rot if active_priors else seed_rot
        oop_rad = math.acos(float(np.clip(
            np.dot(rot_next @ self._ref_normal, ref_rot @ self._ref_normal), -1.0, 1.0
        )))
        max_w2 = float(np.max(np.linalg.norm(w_next, axis=1))) if len(w_next) else 0.0
        w2_tol = max(1.25 * self.profile.sigma_warp_m, 0.0020)
        if oop_rad <= tilt_tol and max_w2 <= w2_tol:
            return False
        flags[m_next] = round(max(z_next, flags.get(m_next, 0.0)), 2)
        seed_w0 = np.zeros((len(self._active_mids), 3), dtype=float)
        scored = sorted(
            ((abs(self._marker_normal_offset(
                m, active_w, active_ov, sig_ov, seed_rot, seed_trans, seed_w0, self._active_mids,
            ) or 0.0), m) for m in rem2),
            reverse=True,
        )
        flags[scored[0][1]] = round(max(z_next, flags.get(scored[0][1], 0.0)), 2)
        return True

    def _loo_peel_flags(
        self,
        obs_mids: list[int],
        active_w: list[WristObservation],
        active_ov: OverheadObservation | None,
        active_priors: list[CoarsePosePrior],
        seed_rot: np.ndarray,
        seed_trans: np.ndarray,
        sig_ov: float,
        z_gp_full: dict[int, float],
        gate: float,
        *,
        init_rot: np.ndarray | None = None,
        init_trans: np.ndarray | None = None,
        init_w: np.ndarray | None = None,
    ) -> tuple[dict[int, float], bool]:
        m_best, rot_b, trans_b, w_b, sub_b, z_loo = self._best_loo_candidate(
            obs_mids, self._active_mids, active_w, active_ov, active_priors, seed_rot, seed_trans, sig_ov,
            init_rot=init_rot, init_trans=init_trans, init_w=init_w,
        )
        if z_loo <= gate:
            return {m: round(z, 2) for m, z in z_gp_full.items() if z > gate}, False
        inward_tol = max(1.5 * self.profile.sigma_warp_m, 0.0020)
        noff = self._marker_normal_offset(m_best, active_w, active_ov, sig_ov, rot_b, trans_b, w_b, sub_b)
        if len(obs_mids) == 3 and noff is not None and noff < -inward_tol:
            return {m: round(z_loo, 2) for m in obs_mids if m != m_best}, False
        flags = {m_best: round(max(z_loo, z_gp_full.get(m_best, 0.0)), 2)}
        sub_cur = sub_b
        rem_obs = [m for m in obs_mids if m != m_best]
        w_cur = w_b
        while True:
            sub_idx = {m: i for i, m in enumerate(sub_cur)}
            for m in rem_obs:
                z_cons = float(np.linalg.norm(w_cur[sub_idx[m]]) / self.profile.sigma_warp_m)
                if z_cons > gate:
                    flags[m] = round(max(z_cons, flags.get(m, 0.0)), 2)
            if len(rem_obs) < 3:
                break
            m_next, rot_next, trans_next, w_next, sub_next, z_next = self._best_loo_candidate(
                rem_obs, sub_cur, active_w, active_ov, active_priors, seed_rot, seed_trans, sig_ov,
            )
            if z_next <= gate:
                break
            if len(rem_obs) == 3 and self._guard_three_marker_loo(
                rem_obs, m_next, rot_next, trans_next, w_next, sub_next, z_next, flags,
                active_w, active_ov, active_priors, seed_rot, seed_trans, sig_ov, inward_tol,
            ):
                break
            flags[m_next] = round(max(z_next, flags.get(m_next, 0.0)), 2)
            sub_cur = sub_next
            w_cur = w_next
            rem_obs = [m for m in rem_obs if m != m_next]
        try_l2o = len(flags) == 1 and noff is not None and noff < -inward_tol
        return flags, try_l2o

    def _max_marker_obs_rms(
        self,
        active_w: list[WristObservation],
        active_ov: OverheadObservation | None,
        sig_ov: float,
        rot_full: np.ndarray | None,
        trans_full: np.ndarray | None,
        warps_full: np.ndarray,
    ) -> float:
        """Max single-marker normalized RMS residual (sigma) across wrist and overhead observations."""
        if rot_full is None or trans_full is None:
            return float("inf")
        max_rms = 0.0
        for obs in active_w:
            for m, uv_obs in obs.corners_px.items():
                idx = self._mid_idx.get(m)
                if idx is None:
                    continue
                pts_cur = self.reference.corners_base[m] @ rot_full.T + trans_full + warps_full[idx]
                diff = (project_points(pts_cur, obs.base_from_cam, obs.intrinsics)
                        - np.asarray(uv_obs, float)) / obs.sigma_px
                max_rms = max(max_rms, math.sqrt(float(np.mean(diff ** 2))))
        for m in self._overhead_ids(active_ov, self._mid_idx, firm=True):
            pts_cur = self.reference.corners_base[m] @ rot_full.T + trans_full + warps_full[self._mid_idx[m]]
            seen = np.asarray(active_ov.corners_base[m], float) - self.reference.overhead_bias[m]
            diff = (pts_cur - seen) / active_ov.marker_sigma(m, sig_ov)
            max_rms = max(max_rms, math.sqrt(float(np.mean(diff ** 2))))
        return max_rms

    def _detect_peels(
        self,
        active_w: list[WristObservation],
        active_ov: OverheadObservation | None,
        active_priors: list[CoarsePosePrior],
        seed_rot: np.ndarray,
        seed_trans: np.ndarray,
        sig_ov: float,
        warps_full: np.ndarray,
        cost_full: float,
        rot_full: np.ndarray | None = None,
        trans_full: np.ndarray | None = None,
    ) -> dict[int, float]:
        z_gp_full = {
            m: float(np.linalg.norm(warps_full[self._mid_idx[m]]) / self.profile.sigma_warp_m)
            for m in self._active_mids
        }
        gate = self.profile.peel_sigma_gate
        obs_mids = self._observed_active_ids(active_w, active_ov)
        if len(obs_mids) < 3:
            return {m: round(z, 2) for m, z in z_gp_full.items() if z > gate}
        gp_chi2_full = float(np.sum((self._l_gp_inv @ warps_full) ** 2)) if self._l_gp_inv is not None else 0.0
        dof_full = max(self._obs_dof(active_w, active_ov, active_priors, set(self._active_mids)) - 6, 1)
        chi2_thr = dof_full + 1.5 * math.sqrt(2.0 * dof_full)
        max_z_gp = max(z_gp_full.values(), default=0.0)
        gp_chi2_thr = max(3.0, 0.75 * len(obs_mids))
        if (
            len(obs_mids) >= 4
            and max_z_gp <= min(1.0, 0.25 * gate)
            and gp_chi2_full <= gp_chi2_thr
            and 2.0 * cost_full <= chi2_thr
            and self._max_marker_obs_rms(active_w, active_ov, sig_ov, rot_full, trans_full, warps_full) <= 2.5
        ):
            return {}
        flags, try_l2o = self._loo_peel_flags(
            obs_mids, active_w, active_ov, active_priors, seed_rot, seed_trans, sig_ov, z_gp_full, gate,
            init_rot=rot_full, init_trans=trans_full, init_w=warps_full,
        )
        l2o_anomaly = try_l2o or gp_chi2_full > 4.0 or 2.0 * cost_full > chi2_thr or max_z_gp > 1.5
        if (not flags or try_l2o) and len(obs_mids) >= 4 and l2o_anomaly:
            l2o = self._best_l2o_peels(
                obs_mids, active_w, active_ov, active_priors, seed_rot, seed_trans, sig_ov,
                z_gp_full, gate, cost_full, gp_chi2_full, try_l2o,
                rot_full=rot_full, trans_full=trans_full, warps_full=warps_full,
            )
            if l2o:
                return l2o
        return flags

    def update(
        self,
        *,
        wrist: list[WristObservation] | None = None,
        overhead: OverheadObservation | None = None,
        priors: list[CoarsePosePrior] | None = None,
    ) -> WarpField:
        """Fuse all currently available modalities and return the live `WarpField`."""
        active_w, active_ov, active_priors, modalities = self._collect_active_modalities(
            wrist or [], overhead, priors or []
        )
        n_markers = len(self._active_mids)
        use_warp = self._use_warp and n_markers > 0 and self._l_gp_inv is not None
        if not modalities:
            return self._build_warp_field(
                self._last_rot.copy(),
                self._last_trans.copy(),
                np.zeros((n_markers, 3), dtype=float),
                (),
                locked=False,
                reproj_rms_px=None,
            )

        seed_rot = self._last_rot.copy()
        seed_trans = self._last_trans.copy()

        sig_ov = self._overhead_sigma(active_ov)

        agreeing, stickers_sol = self._agreeing_priors(active_w, active_ov, active_priors, sig_ov, use_warp)
        if len(agreeing) < len(active_priors):
            active_w, active_ov, active_priors, modalities = self._collect_active_modalities(
                active_w, active_ov, agreeing
            )

        if not active_priors and stickers_sol is not None:
            rot_hat, trans_hat, w_hat, cost_full = stickers_sol
        else:
            rot_hat, trans_hat, w_hat, cost_full = self._solve_subset(
                active_w, active_ov, active_priors, seed_rot, seed_trans, sig_ov, use_warp,
            )
        peel_override = None
        if use_warp and self._k_gp is not None:
            peel_override = self._detect_peels(
                active_w, active_ov, active_priors, seed_rot, seed_trans, sig_ov, w_hat, cost_full,
                rot_full=rot_hat, trans_full=trans_hat,
            )
            light = set(self._overhead_ids(active_ov, peel_override)) - set(self._observed_active_ids(active_w, active_ov))
            peel_override = {m: z for m, z in peel_override.items() if m not in light}

        self._prev_rot = seed_rot
        self._last_rot = rot_hat
        self._last_trans = trans_hat
        oop_dirs, _, _ = self._oop_conditioning(active_w, active_ov, active_priors, self._active_mids)
        if not oop_dirs:
            self._anchor_rot = rot_hat.copy()
        reproj_rms = self._reproj_rms(active_w, rot_hat, trans_hat, w_hat)
        return self._build_warp_field(
            rot_hat, trans_hat, w_hat, modalities, locked=True, reproj_rms_px=reproj_rms,
            peel_flags_override=peel_override, priors_used=tuple(active_priors),
        )
