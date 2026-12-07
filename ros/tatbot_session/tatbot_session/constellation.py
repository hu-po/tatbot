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
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class ComplianceProfile:
    """Tissue deformation stiffness prior for a body site."""

    name: str
    sigma_warp_m: float
    ell_warp_m: float = 0.050
    peel_sigma_gate: float = 4.0


COMPLIANCE_PROFILES: dict[str, ComplianceProfile] = {
    "rigid": ComplianceProfile("rigid", sigma_warp_m=0.0, ell_warp_m=0.045, peel_sigma_gate=4.0),
    "scalp_rigid": ComplianceProfile("scalp_rigid", sigma_warp_m=0.0003, ell_warp_m=0.045, peel_sigma_gate=4.0),
    "forearm_medium": ComplianceProfile("forearm_medium", sigma_warp_m=0.0020, ell_warp_m=0.050, peel_sigma_gate=4.0),
    "abdomen_spongy": ComplianceProfile("abdomen_spongy", sigma_warp_m=0.0080, ell_warp_m=0.060, peel_sigma_gate=4.0),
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


@dataclass(frozen=True)
class OverheadObservation:
    """Depth-fused 3D fiducial corners from an overhead camera in arm-base frame."""

    corners_base: dict[int, np.ndarray]
    sigma_m: float = 0.0012
    single_tag_scale: float = 3.0
    source: str = "overhead"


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
    for m, pts in (overhead_corners or {}).items():
        mid = int(m)
        arr = np.asarray(pts, dtype=float).reshape(4, 3)
        if mid not in pooled and _corners_size_ok(arr, _marker_size(marker_sizes_m, mid), size_tol_frac):
            pooled[mid] = arr
    return pooled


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
) -> ConstellationReference:
    """Refine 3D reference sticker corners via multi-view RGB bundle adjustment.

    Eliminates single-frame stereo depth parallax across wrist tilt angles while
    keeping single-view stickers weakly anchored to their initial depth estimate.
    Accepts either a single seed dict or a list of per-view seed dicts (pooled across views).
    When `marker_sizes_m` is given, rejects corrupted depth seeds, recovers them via square PnP,
    and adds soft edge-length regularization (`size_sigma_m`) to break ray-depth scale drift.
    """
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
    mid_idx = {m: i for i, m in enumerate(mids)}
    x0 = np.vstack([np.asarray(seeds[m], float).reshape(4, 3) for m in mids]).ravel()
    size_targets = [(i, sz) for i, m in enumerate(mids) if (sz := _marker_size(marker_sizes_m, m)) is not None]

    obs_list: list[tuple[int, np.ndarray, CameraIntrinsics, np.ndarray, float]] = []
    for view in wrist_views:
        for m, uv in view.corners_px.items():
            if m in mid_idx:
                obs_list.append((mid_idx[m], view.base_from_cam, view.intrinsics, np.asarray(uv, float), view.sigma_px))

    if not obs_list:
        bias = calibrate_overhead_bias(seeds, overhead_corners) if overhead_corners else {}
        return ConstellationReference(
            corners_base={m: np.asarray(seeds[m], float).reshape(4, 3) for m in mids},
            overhead_bias=bias,
        )

    def residuals(x: np.ndarray) -> np.ndarray:
        pts = x.reshape(len(mids), 4, 3)
        parts = []
        for idx, t_bc, intr, uv_obs, sig_px in obs_list:
            uv_pred = project_points(pts[idx], t_bc, intr)
            parts.append(((uv_pred - uv_obs) / sig_px).ravel())
        for idx, expected_m in size_targets:
            parts.append((_edge_lengths(pts[idx]) - expected_m) / size_sigma_m)
        parts.append(((x - x0) / prior_sigma_m).ravel())
        return np.concatenate(parts)

    sol = least_squares(residuals, x0, loss="huber", f_scale=huber_px, max_nfev=120)
    refined = sol.x.reshape(len(mids), 4, 3)
    ref_map = {m: refined[i] for i, m in enumerate(mids)}
    bias = calibrate_overhead_bias(ref_map, overhead_corners) if overhead_corners else {}
    return ConstellationReference(corners_base=ref_map, overhead_bias=bias)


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

    def apply_point(self, p_ref: np.ndarray) -> np.ndarray:
        """Transform a single 3D reference point into the current frame."""
        p = np.asarray(p_ref, dtype=float).reshape(3)
        out = self.rot @ p + self.trans
        if self._alpha is None:
            return out
        diff = p[None, :] - self._centers_ref
        k_vec = (self._sigma_warp_m ** 2) * np.exp(-0.5 * np.sum(diff ** 2, axis=1) / (self._ell_warp_m ** 2))
        return out + k_vec @ self._alpha

    def apply_point_normal(self, p_ref: np.ndarray, n_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Transform a 3D point and unit surface normal via the local deformation gradient."""
        p = np.asarray(p_ref, dtype=float).reshape(3)
        n = np.asarray(n_ref, dtype=float).reshape(3)
        n = n / max(float(np.linalg.norm(n)), 1e-12)
        p_rigid = self.rot @ p + self.trans
        if self._alpha is None:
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
        self._mid_idx = {m: i for i, m in enumerate(self._mids)}
        self._centers_ref = reference.centers()
        self._use_warp = self.profile.sigma_warp_m > 1e-6
        if self._use_warp:
            k_gp = _rbf_kernel(
                self._centers_ref, self._centers_ref, self.profile.sigma_warp_m, self.profile.ell_warp_m
            )
            self._k_gp = k_gp + (1e-8 ** 2) * np.eye(len(self._mids))
            self._l_gp_inv = np.linalg.inv(np.linalg.cholesky(self._k_gp))
        else:
            self._k_gp = None
            self._l_gp_inv = None

        self._last_rot = np.eye(3, dtype=float)
        self._last_trans = np.zeros(3, dtype=float)

    def reset(self) -> None:
        """Reset warm-start pose to identity."""
        self._last_rot = np.eye(3, dtype=float)
        self._last_trans = np.zeros(3, dtype=float)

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
    ) -> WarpField:
        warps_map = {m: warps[i].copy() for i, m in enumerate(self._mids)}
        peel_flags: dict[int, float] = {}
        if self._use_warp:
            alpha = np.linalg.solve(self._k_gp, warps)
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
        )

    def _wrist_residuals(
        self,
        active_w: list[WristObservation],
        rot: np.ndarray,
        trans: np.ndarray,
        w_mat: np.ndarray,
    ) -> list[np.ndarray]:
        parts: list[np.ndarray] = []
        for obs in active_w:
            for m, uv_obs in obs.corners_px.items():
                idx = self._mid_idx.get(m)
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
    ) -> list[np.ndarray]:
        if active_ov is None:
            return []
        parts: list[np.ndarray] = []
        for m, p3_obs in active_ov.corners_base.items():
            idx = self._mid_idx.get(m)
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
        n_markers = len(self._mids)
        if not modalities:
            return self._build_warp_field(
                self._last_rot.copy(),
                self._last_trans.copy(),
                np.zeros((n_markers, 3), dtype=float),
                (),
                locked=False,
                reproj_rms_px=None,
            )

        x0_se3 = _se3_to_vec(self._last_rot, self._last_trans)
        x0 = np.concatenate([x0_se3, np.zeros(3 * n_markers)]) if self._use_warp else x0_se3

        sig_ov = 1.0
        if active_ov is not None:
            n_ov_tags = sum(
                1 for m in active_ov.corners_base if m in self._mid_idx and m in self.reference.overhead_bias
            )
            sig_ov = active_ov.sigma_m if n_ov_tags >= 2 else active_ov.sigma_m * active_ov.single_tag_scale

        def residuals(x: np.ndarray) -> np.ndarray:
            rot, trans = _vec_to_se3(x[:6])  # arm-model: not joints; 6-DOF SE(3) pose vector
            w_mat = x[6:].reshape(n_markers, 3) if self._use_warp else np.zeros((n_markers, 3))
            parts = self._wrist_residuals(active_w, rot, trans, w_mat)
            parts.extend(self._overhead_residuals(active_ov, sig_ov, rot, trans, w_mat))
            for prior in active_priors:
                parts.append(Rotation.from_matrix(rot @ prior.rot.T).as_rotvec() / prior.sigma_rot_rad)
                parts.append((trans - prior.trans) / prior.sigma_pos_m)
            if self._use_warp:
                parts.append((self._l_gp_inv @ w_mat).ravel())
            return np.concatenate(parts)

        sol = least_squares(residuals, x0, loss="huber", f_scale=self.huber_scale, max_nfev=self.max_nfev)
        rot_hat, trans_hat = _vec_to_se3(sol.x[:6])  # arm-model: not joints; 6-DOF SE(3) pose vector
        w_hat = sol.x[6:].reshape(n_markers, 3) if self._use_warp else np.zeros((n_markers, 3))

        self._last_rot = rot_hat
        self._last_trans = trans_hat
        reproj_rms = self._reproj_rms(active_w, rot_hat, trans_hat, w_hat)
        return self._build_warp_field(rot_hat, trans_hat, w_hat, modalities, locked=True, reproj_rms_px=reproj_rms)
