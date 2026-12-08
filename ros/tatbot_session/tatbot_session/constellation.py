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
    """Depth-fused 3D fiducial corners from an overhead camera in arm-base frame."""

    corners_base: dict[int, np.ndarray]
    sigma_m: float = 0.0012
    single_tag_scale: float = 3.0
    source: str = "overhead"
    captured_at: float | None = None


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
        return ConstellationReference(corners_base=corners, overhead_bias=bias)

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


def _sample_polyline_2d(points_m: np.ndarray, step_m: float = 0.001) -> np.ndarray:
    """Return polyline vertices plus intermediate samples spaced by at most `step_m`."""
    pts = np.asarray(points_m, dtype=float).reshape(-1, 2)
    if len(pts) <= 1:
        return pts
    chunks = [pts[:1]]
    for a, b in zip(pts[:-1], pts[1:], strict=True):
        seg = float(np.linalg.norm(b - a))
        n = max(1, int(math.ceil(seg / max(step_m, 1e-6))))
        if n == 1:
            chunks.append(b[None, :])
        else:
            t = np.linspace(0.0, 1.0, n + 1)[1:, None]
            chunks.append(a[None, :] + t * (b - a)[None, :])
    return np.vstack(chunks)


def _sticker_obb_2d(
    corners_2d: np.ndarray,
    *,
    quiet_scale: float,
    margin_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float] | None:
    """Oriented 2D bounding box `(center, u_hat, v_hat, half_u, half_v)` for a sticker + quiet zone + margin."""
    pts = np.asarray(corners_2d, dtype=float).reshape(4, 2)
    u = pts[1] - pts[0]
    nu = float(np.linalg.norm(u))
    if nu < 1e-9:
        return None
    u_hat = u / nu
    v_hat = np.array([-u_hat[1], u_hat[0]], dtype=float)
    center = pts.mean(axis=0)
    rel = pts - center
    half_u = float(np.max(np.abs(rel @ u_hat))) * quiet_scale + margin_m
    half_v = float(np.max(np.abs(rel @ v_hat))) * quiet_scale + margin_m
    return center, u_hat, v_hat, half_u, half_v


def check_strokes_clear_of_stickers(
    program: dict | None,
    reference: ConstellationReference,
    base_from_page: np.ndarray,
    *,
    quiet_scale: float = 1.25,
    margin_m: float = 0.002,
    sample_step_m: float = 0.001,
) -> str | None:
    """Return an error message if any planned stroke enters a fiducial sticker's quiet zone + `margin_m`."""
    if not program or not reference.corners_base:
        return None
    strokes = [op for op in (program.get("ops") or []) if op.get("op") == "stroke" and op.get("points_m")]
    if not strokes:
        return None
    layout = page_layout(reference, base_from_page, (1.0, 1.0))
    boxes: list[tuple[int, tuple[np.ndarray, np.ndarray, np.ndarray, float, float]]] = []
    for mid, c2d in sorted(layout.corners.items()):
        obb = _sticker_obb_2d(c2d, quiet_scale=quiet_scale, margin_m=margin_m)
        if obb is not None:
            boxes.append((mid, obb))
    for op in strokes:
        pts = _sample_polyline_2d(np.asarray(op["points_m"], dtype=float), step_m=sample_step_m)
        sid = str(op.get("id", "stroke"))
        for mid, (center, u_hat, v_hat, half_u, half_v) in boxes:
            rel = pts - center
            gap_u = np.abs(rel @ u_hat) - half_u
            gap_v = np.abs(rel @ v_hat) - half_v
            inside = (gap_u <= 0.0) & (gap_v <= 0.0)
            if np.any(inside):
                idx = int(np.argmax(np.minimum(-gap_u[inside], -gap_v[inside])))
                pen_mm = float(np.minimum(-gap_u[inside], -gap_v[inside])[idx] * 1000.0)
                pt_mm = pts[inside][idx] * 1000.0
                ctr_mm = center * 1000.0
                return (
                    f"stroke {sid} overlaps fiducial sticker {mid} "
                    f"(penetration {pen_mm:.1f} mm into {margin_m * 1000.0:.1f} mm margin at "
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


def align_reference_to_overhead(
    ref: ConstellationReference,
    overhead_corners: dict[int, np.ndarray],
    *,
    max_rmse_m: float = 0.030,
    plane_normal: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute rigid `(rot, trans)` aligning `ref.corners_base` onto bias-corrected `overhead_corners`."""
    if ref.overhead_bias:
        shared = sorted(m for m in ref.corners_base if m in overhead_corners and m in ref.overhead_bias)
    else:
        shared = sorted(m for m in ref.corners_base if m in overhead_corners)
    if not shared:
        return None
    src_list = [np.asarray(ref.corners_base[m], float).reshape(4, 3) for m in shared]
    dst_list = [
        np.asarray(overhead_corners[m], float).reshape(4, 3)
        - np.asarray(ref.overhead_bias.get(m, np.zeros((4, 3))), float).reshape(4, 3)
        for m in shared
    ]
    src, dst = np.vstack(src_list), np.vstack(dst_list)
    if len(shared) == 1:
        rot, trans = kabsch_se3(src, dst)
    else:
        c_src = np.array([c.mean(axis=0) for c in src_list], dtype=float)
        c_dst = np.array([c.mean(axis=0) for c in dst_list], dtype=float)
        _, s, vt = np.linalg.svd(c_src - c_src.mean(axis=0))
        span0 = float(s[0])
        span1 = float(s[1]) if len(s) > 1 else 0.0
        if len(shared) >= 3 and span1 >= 0.020:
            rot, trans = kabsch_se3(src, dst)
        else:
            rot, trans = _align_collinear_markers(c_src, c_dst, vt[0], span0, plane_normal)
    rmse = float(np.sqrt(np.mean(np.sum((src @ rot.T + trans - dst) ** 2, axis=1))))
    return (rot, trans) if rmse <= max_rmse_m else None


def cluster_constellation_corners(
    corners_base: dict[int, np.ndarray],
    *,
    max_radius_m: float = 0.16,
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
        return ConstellationReference(corners_base=ref_map, overhead_bias=bias), None

    ref_map = _solve_markers_for_views(
        seeds, mids, wrist_views, marker_sizes_m,
        size_sigma_m=size_sigma_m, prior_sigma_m=prior_sigma_m, huber_px=huber_px,
    )
    ref = ConstellationReference(
        corners_base=ref_map,
        overhead_bias=calibrate_overhead_bias(ref_map, overhead_corners) if overhead_corners else {},
    )
    rms = reference_reproj_rms_px(ref, wrist_views)
    groups: list[object] = [v.pose_group if v.pose_group is not None else ("_view", i) for i, v in enumerate(wrist_views)]
    uniq_groups = list(dict.fromkeys(groups))
    if ba_gate_px is not None and rms is not None and rms > ba_gate_px and len(uniq_groups) >= 2:
        ref_map, aligned = _stop_align_ba(
            seeds, mids, wrist_views, groups, uniq_groups, marker_sizes_m,
            size_sigma_m=size_sigma_m, prior_sigma_m=prior_sigma_m, huber_px=huber_px, n_alt=n_alt,
        )
        ref = ConstellationReference(
            corners_base=ref_map,
            overhead_bias=calibrate_overhead_bias(ref_map, overhead_corners) if overhead_corners else {},
        )
        rms = reference_reproj_rms_px(ref, aligned)
    return ref, rms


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

    Eliminates single-frame stereo depth parallax across wrist tilt angles while
    keeping single-view stickers weakly anchored to their initial depth estimate.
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


def _se3_to_vec(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    return np.concatenate([Rotation.from_matrix(rot).as_rotvec(), np.asarray(trans, float).ravel()])


def _vec_to_se3(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return Rotation.from_rotvec(vec[:3]).as_matrix(), vec[3:6].copy()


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
        if self._use_warp and self._active_mids:
            k_gp = _rbf_kernel(
                self._centers_ref, self._centers_ref, self.profile.sigma_warp_m, self.profile.ell_warp_m
            )
            self._k_gp = k_gp + (1e-8 ** 2) * np.eye(len(self._active_mids))
            self._l_gp_inv = np.linalg.inv(np.linalg.cholesky(self._k_gp))
        else:
            self._k_gp = None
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
        if overhead is not None and any(
            m in self._mid_idx and m in self.reference.overhead_bias for m in overhead.corners_base
        ):
            active_ov = overhead
            used.append(overhead.source)

        active_priors = [p for p in priors if p.valid and p.sigma_pos_m > 0 and p.sigma_rot_rad > 0]
        for p in active_priors:
            used.append(p.source)
        return active_w, active_ov, active_priors, tuple(used)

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
            parts.append(((pts_cur - p3_arm) / sig_ov).ravel())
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
        seen = {m for obs in active_w for m in obs.corners_px if m in self._mid_idx}
        if active_ov is not None:
            seen.update(m for m in active_ov.corners_base if m in self._mid_idx and m in self.reference.overhead_bias)
        return sorted(seen)

    OOP_MIN_SPREAD_2D_M = 0.010
    OOP_MIN_BASELINE_1D_M = 0.025
    OOP_SIGMA_RAD = 0.002
    NARROW_RAY_SIGMA_M = 0.0015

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
        if active_ov is not None:
            seen.update(m for m in active_ov.corners_base if m in mid_set and m in self.reference.overhead_bias)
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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        mids = self._active_mids if allowed_mids is None else allowed_mids
        n_sub = len(mids)
        mid_idx = self._mid_idx if allowed_mids is None else {m: i for i, m in enumerate(mids)}
        if use_warp and self._k_gp is not None and n_sub > 0:
            if allowed_mids is None and self._l_gp_inv is not None:
                l_gp_inv = self._l_gp_inv
            else:
                idx_list = [self._mid_idx[m] for m in mids]
                k_sub = self._k_gp[np.ix_(idx_list, idx_list)]
                l_gp_inv = np.linalg.inv(np.linalg.cholesky(k_sub))
        else:
            l_gp_inv = None

        oop_dirs, ray_dir, obs_centroid = (
            self._oop_conditioning(active_w, active_ov, active_priors, mids)
            if (allowed_mids is None or (active_ov is None and len(active_w) == 1))
            else ([], None, None)
        )
        n_anchor = self._anchor_rot @ self._ref_normal
        c_seed = None if obs_centroid is None else (seed_rot @ obs_centroid + seed_trans)

        use_sub_warp = use_warp and l_gp_inv is not None and n_sub > 0
        # Optimize incremental delta from zero so SciPy TRF never picks a ~1e-16 trust-region radius near identity.
        dx0 = np.zeros(6 + 3 * n_sub, dtype=float) if use_sub_warp else np.zeros(6, dtype=float)  # arm-model: not joints

        def residuals(dx: np.ndarray) -> np.ndarray:
            drot, dtrans = _vec_to_se3(dx[:6])  # arm-model: not joints; 6-DOF SE(3) delta vector
            rot, trans = drot @ seed_rot, seed_trans + dtrans
            w_mat = dx[6:].reshape(n_sub, 3) if use_sub_warp else np.zeros((n_sub, 3))
            parts = self._wrist_residuals(active_w, rot, trans, w_mat, mid_idx)
            parts.extend(self._overhead_residuals(active_ov, sig_ov, rot, trans, w_mat, mid_idx))
            for prior in active_priors:
                parts.append(Rotation.from_matrix(rot @ prior.rot.T).as_rotvec() / prior.sigma_rot_rad)
                parts.append((trans - prior.trans) / prior.sigma_pos_m)
            if oop_dirs:
                n_in_ref = rot.T @ n_anchor
                parts.append(np.array([float(d @ n_in_ref) for d in oop_dirs]) / self.OOP_SIGMA_RAD)
            if ray_dir is not None and obs_centroid is not None and c_seed is not None:
                dc = (rot @ obs_centroid + trans) - c_seed
                parts.append(np.array([float(dc @ ray_dir) / self.NARROW_RAY_SIGMA_M]))
            if use_sub_warp:
                parts.append((l_gp_inv @ w_mat).ravel())
            return np.concatenate(parts)

        nfev = self.max_nfev if max_nfev is None else int(max_nfev)
        sol = least_squares(residuals, dx0, loss="huber", f_scale=self.huber_scale, max_nfev=nfev)
        drot_hat, dtrans_hat = _vec_to_se3(sol.x[:6])  # arm-model: not joints; 6-DOF SE(3) delta vector
        rot_hat, trans_hat = drot_hat @ seed_rot, seed_trans + dtrans_hat
        w_sub = sol.x[6:].reshape(n_sub, 3) if use_sub_warp else np.zeros((n_sub, 3))
        return rot_hat, trans_hat, w_sub, float(sol.cost)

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
            r_diag.extend([sig_ov ** 2] * 12)
        for obs in active_w:
            if marker_id not in obs.corners_px:
                continue
            uv0 = project_points(pts_pred, obs.base_from_cam, obs.intrinsics).ravel()
            y_parts.append(np.asarray(obs.corners_px[marker_id], float).reshape(4, 2).ravel() - uv0)
            h_w = np.empty((8, 3), dtype=float)
            eps = 1e-4
            for j in range(3):
                step = np.zeros(3, dtype=float)
                step[j] = eps
                h_w[:, j] = (project_points(pts_pred + step, obs.base_from_cam, obs.intrinsics).ravel() - uv0) / eps
            h_parts.append(h_w)
            r_diag.extend([obs.sigma_px ** 2] * 8)
        if not y_parts:
            return None
        y = np.concatenate(y_parts)
        h_mat = np.vstack(h_parts)
        r_inv = 1.0 / np.maximum(np.asarray(r_diag, dtype=float), 1e-18)
        return h_mat.T @ (r_inv * y), h_mat.T @ (r_inv[:, None] * h_mat)

    def _gp_pred_for_marker(self, marker_id: int, sub_mids: list[int]) -> tuple[np.ndarray, float]:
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
        return alpha, var_cond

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
            w_ov = 1.0 / max(sig_ov ** 2, 1e-18)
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
            uv0 = project_points(pts_cur, obs.base_from_cam, obs.intrinsics)
            eps = 1e-5
            j_proj = np.empty((4, 2, 3), dtype=float)
            for j in range(3):
                step = np.zeros(3, dtype=float)
                step[j] = eps
                j_proj[:, :, j] = (project_points(pts_cur + step, obs.base_from_cam, obs.intrinsics) - uv0) / eps
            w_w = 1.0 / max(obs.sigma_px ** 2, 1e-18)
            for c in range(4):
                j_w = np.zeros((2, p_dim), dtype=float)
                jp = j_proj[c]
                j_w[:, 0:3] = -jp @ self._skew(c_rot[c])
                j_w[:, 3:6] = jp
                if col_w is not None:
                    j_w[:, col_w] = jp
                h_mat += w_w * (j_w.T @ j_w)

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
        for prior in active_priors:
            h_mat[0:3, 0:3] += np.eye(3, dtype=float) / (prior.sigma_rot_rad ** 2)
            h_mat[3:6, 3:6] += np.eye(3, dtype=float) / (prior.sigma_pos_m ** 2)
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
            wrist or [], overhead, priors or []
        )
        sig_ov = 1.0
        if active_ov is not None:
            n_ov = sum(1 for m in active_ov.corners_base if m in self._mid_idx and m in self.reference.overhead_bias)
            sig_ov = active_ov.sigma_m if n_ov >= 2 else active_ov.sigma_m * active_ov.single_tag_scale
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
    ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, list[int], float]:
        best = None
        max_iter = min(self.max_nfev, 50)
        for m in candidates:
            sub = [k for k in pool_mids if k != m]
            rot_s, trans_s, w_s, cost_s = self._solve_subset(
                active_w, active_ov, active_priors, seed_rot, seed_trans, sig_ov, True,
                allowed_mids=sub, max_nfev=max_iter,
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
        if active_ov is not None:
            n_obs += sum(12 for m in active_ov.corners_base if m in mids and m in self.reference.overhead_bias)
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
                    allowed_mids=sub2, max_nfev=max_iter,
                )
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
    ) -> dict[int, float]:
        max_cands = 6  # arm-model: not joints; bound pairwise L2O candidate count
        cands = (obs_mids if len(obs_mids) <= max_cands
                 else sorted(obs_mids, key=lambda m: z_gp_full.get(m, 0.0), reverse=True)[:max_cands])
        best = self._best_l2o_pair(cands, active_w, active_ov, active_priors, seed_rot, seed_trans, sig_ov)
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
    ) -> tuple[dict[int, float], bool]:
        m_best, rot_b, trans_b, w_b, sub_b, z_loo = self._best_loo_candidate(
            obs_mids, self._active_mids, active_w, active_ov, active_priors, seed_rot, seed_trans, sig_ov,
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
    ) -> dict[int, float]:
        z_gp_full = {
            m: float(np.linalg.norm(warps_full[self._mid_idx[m]]) / self.profile.sigma_warp_m)
            for m in self._active_mids
        }
        gate = self.profile.peel_sigma_gate
        obs_mids = self._observed_active_ids(active_w, active_ov)
        if len(obs_mids) < 3:
            return {m: round(z, 2) for m, z in z_gp_full.items() if z > gate}
        flags, try_l2o = self._loo_peel_flags(
            obs_mids, active_w, active_ov, active_priors, seed_rot, seed_trans, sig_ov, z_gp_full, gate,
        )
        if (not flags or try_l2o) and len(obs_mids) >= 4 and (try_l2o or 2.0 * cost_full > 4.0):
            gp_chi2_full = float(np.sum((self._l_gp_inv @ warps_full) ** 2)) if self._l_gp_inv is not None else 0.0
            l2o = self._best_l2o_peels(
                obs_mids, active_w, active_ov, active_priors, seed_rot, seed_trans, sig_ov,
                z_gp_full, gate, cost_full, gp_chi2_full, try_l2o, rot_full=rot_full,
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

        sig_ov = 1.0
        if active_ov is not None:
            n_ov_tags = sum(
                1 for m in active_ov.corners_base if m in self._mid_idx and m in self.reference.overhead_bias
            )
            sig_ov = active_ov.sigma_m if n_ov_tags >= 2 else active_ov.sigma_m * active_ov.single_tag_scale

        rot_hat, trans_hat, w_hat, cost_full = self._solve_subset(
            active_w, active_ov, active_priors, seed_rot, seed_trans, sig_ov, use_warp,
        )
        peel_override = None
        if use_warp and self._k_gp is not None:
            peel_override = self._detect_peels(
                active_w, active_ov, active_priors, seed_rot, seed_trans, sig_ov, w_hat, cost_full,
                rot_full=rot_hat,
            )

        self._prev_rot = seed_rot
        self._last_rot = rot_hat
        self._last_trans = trans_hat
        oop_dirs, _, _ = self._oop_conditioning(active_w, active_ov, active_priors, self._active_mids)
        if not oop_dirs:
            self._anchor_rot = rot_hat.copy()
        reproj_rms = self._reproj_rms(active_w, rot_hat, trans_hat, w_hat)
        return self._build_warp_field(
            rot_hat, trans_hat, w_hat, modalities, locked=True, reproj_rms_px=reproj_rms,
            peel_flags_override=peel_override,
        )
