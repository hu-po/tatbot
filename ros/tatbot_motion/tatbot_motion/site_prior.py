"""Anatomical surface priors derived from the canonical human mesh (mhr-soma-v1).

A curved page fitted with a flat-plane bending penalty flattens out where holds are sparse or
one-sided and extrapolates linearly past the holds' bounding box. A `SitePrior` supplies the
canonical human-mesh height field h_prior(u, v) for any body site (scalp, forearm, chest, thigh,
calf, wrist, bicep, shoulder, back, etc.), aligned to the measured holds by a regularized
similarity transform (dx, dy, dz, yaw, scale) so that `tatbot_motion.surface.fit_height` only
needs to fit the smooth residual delta_h(x, y) = z - h_prior(T(x, y)).

Pre-baked priors live in `config/body-site-priors.json` as compact `HeightField` splines (stdlib +
numpy + scipy only at runtime; no mesh or PyTorch dependency on the robot node).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from tatbot_motion.surface import HeightField, fit_height

SCHEMA = "tatbot.body-site-priors/1"
DEFAULT_PRIORS_REL = Path("config/body-site-priors.json")
DEFAULT_SITES_REL = Path("config/body-sites.json")

# Regularization scales for aligning the canonical prior to sparse holds:
# keeps scale near 1.0 and anchor near the page centre when holds lack 2D spread.
SCALE_BOUNDS = (0.70, 1.40)
SHIFT_BOUND_M = 0.060
HEIGHT_BOUND_M = 0.080
SCALE_PRIOR_SIGMA = 0.15
SHIFT_PRIOR_SIGMA_M = 0.045
ALIGN_MAX_POINTS = 600
ALIGN_F_SCALE_M = 0.002

# Flat / non-anatomical site names that explicitly opt out of a curved anatomical prior.
_FLAT_SITES = frozenset({"flat", "plane", "rigid", "mount", "fixture", "bottle", "paper", "sheet"})


@dataclass(frozen=True)
class SitePrior:
    """Canonical human-mesh height field for one anatomical site in its tangent frame."""

    site_id: str
    field: HeightField
    principal_curvatures_m_inv: tuple[float, float]
    anchor_face: int
    source: str = "mhr-soma-v1"

    def evaluate(self, xy: np.ndarray, params: np.ndarray) -> np.ndarray:
        """Evaluate h_aligned(x, y) = dz + s * h_prior(R(-yaw) (xy - d) / s) at (N, 2) page points."""
        xy = np.atleast_2d(np.asarray(xy, float))
        dx, dy, dz, yaw, scale = (float(params[i]) for i in range(5))
        c, sn = math.cos(yaw), math.sin(yaw)
        x = xy[:, 0] - dx
        y = xy[:, 1] - dy
        u = (c * x + sn * y) / scale
        v = (-sn * x + c * y) / scale
        return dz + scale * self.field(np.c_[u, v])

    def as_dict(self) -> dict:
        return {
            "site_id": self.site_id,
            "field": self.field.as_dict(),
            "principal_curvatures_m_inv": [float(self.principal_curvatures_m_inv[0]),
                                           float(self.principal_curvatures_m_inv[1])],
            "anchor_face": int(self.anchor_face),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict) -> SitePrior:
        curv = data.get("principal_curvatures_m_inv") or (0.0, 0.0)
        return cls(
            site_id=str(data["site_id"]),
            field=HeightField.from_dict(data["field"]),
            principal_curvatures_m_inv=(float(curv[0]), float(curv[1])),
            anchor_face=int(data.get("anchor_face", -1)),
            source=str(data.get("source", "mhr-soma-v1")),
        )


@dataclass(frozen=True)
class AlignedPrior:
    """A `SitePrior` aligned to measured holds in a page frame."""

    prior: SitePrior
    params: tuple[float, float, float, float, float]   # dx_m, dy_m, dz_m, yaw_rad, scale
    rms_m: float

    def __call__(self, xy: np.ndarray) -> np.ndarray:
        return self.prior.evaluate(xy, np.asarray(self.params, float))

    def project(self, extent: tuple[float, float, float, float]) -> HeightField:
        """Project the aligned prior onto a standard `HeightField` over `extent`."""
        lo = np.asarray(extent[:2], float)
        hi = np.asarray(extent[2:], float)
        # Sample at half the knot spacing so the B-spline reproduces the prior to <0.01 mm.
        nx = max(6, int(math.ceil((hi[0] - lo[0]) / 0.002)) + 1)
        ny = max(6, int(math.ceil((hi[1] - lo[1]) / 0.002)) + 1)
        gx = np.linspace(lo[0], hi[0], nx)
        gy = np.linspace(lo[1], hi[1], ny)
        xx, yy = np.meshgrid(gx, gy, indexing="xy")
        xy = np.c_[xx.ravel(), yy.ravel()]
        z = self(xy)
        return fit_height(np.c_[xy, z], extent=extent, stiffness=1e-5, min_points=4, reject_m=0.05, rounds=1)

    def as_report(self) -> dict:
        dx, dy, dz, yaw, scale = self.params
        return {
            "site": self.prior.site_id,
            "source": self.prior.source,
            "dx_m": float(dx),
            "dy_m": float(dy),
            "dz_m": float(dz),
            "yaw_rad": float(yaw),
            "scale": float(scale),
            "rms_m": float(self.rms_m),
        }


def _repo_root() -> Path | None:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / DEFAULT_PRIORS_REL).is_file():
            return parent
    return None


@lru_cache(maxsize=4)
def _load_priors_table(path: str) -> dict[str, SitePrior]:
    raw = json.loads(Path(path).read_text())
    return {k: SitePrior.from_dict(v) for k, v in (raw.get("sites") or {}).items()}


@lru_cache(maxsize=4)
def _load_aliases(path: str) -> dict[str, str]:
    p = Path(path)
    if not p.is_file():
        return {}
    raw = json.loads(p.read_text())
    aliases: dict[str, str] = {}
    for site_id, entry in (raw.get("kiosk_sites") or {}).items():
        aliases[site_id.lower()] = site_id
        for alias in entry.get("aliases") or ():
            aliases[str(alias).strip().lower()] = site_id
    for sim_id, entry in (raw.get("sim_sites") or {}).items():
        target = entry.get("kiosk_site_id") or sim_id
        aliases[sim_id.lower()] = str(target)
    return aliases


def _candidate_site_keys(key: str, aliases: dict[str, str]) -> list[str]:
    norm = key.replace("-", "_")
    parts = [p for p in norm.replace(":", ".").split(".") if p]
    cands = [key]
    if key in aliases:
        cands.append(aliases[key])
    cands.append(norm)
    if len(parts) >= 2 and parts[-1] in ("left", "right"):
        cands.append(f"{parts[0]}:{parts[-1]}")
    if parts:
        cands.append(parts[0])
    cands.extend([f"{norm}:right", f"{norm}:left"])
    return cands


def resolve_site_id(site: str | None, *, repo: Path | None = None) -> str | None:
    """Resolve a user/program/kiosk site string to a key in `config/body-site-priors.json`, or None."""
    if not site or not isinstance(site, str):
        return None
    key = site.strip().lower()
    if not key or key in _FLAT_SITES:
        return None
    root = Path(repo) if repo is not None else _repo_root()
    priors_path = None if root is None else root / DEFAULT_PRIORS_REL
    if priors_path is None or not priors_path.is_file():
        return None
    table = _load_priors_table(str(priors_path))
    aliases = _load_aliases(str(root / DEFAULT_SITES_REL))
    return next((c for c in _candidate_site_keys(key, aliases) if c in table), None)


def load_site_prior(site: str | None, *, repo: Path | None = None) -> SitePrior | None:
    """Load the `SitePrior` for `site` from `config/body-site-priors.json`, or None if unavailable/flat."""
    site_id = resolve_site_id(site, repo=repo)
    if site_id is None:
        return None
    root = Path(repo) if repo is not None else _repo_root()
    if root is None:
        return None
    return _load_priors_table(str(root / DEFAULT_PRIORS_REL)).get(site_id)


def _is_nearly_isotropic(curv: tuple[float, float]) -> bool:
    c1, c2 = abs(curv[0]), abs(curv[1])
    hi = max(c1, c2)
    return hi < 1e-3 or abs(c1 - c2) / hi < 0.25


def align_site_prior(
    prior: SitePrior,
    points: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    allow_scale: bool = True,
) -> AlignedPrior:
    """Align `prior` to page-frame points (N, 3) via robust regularized similarity least squares.

    When holds are sparse or nearly 1D, quadratic regularization keeps `scale` near 1.0 and
    `(dx, dy)` near the page centre while still letting `dz` and `yaw` fit freely.
    """
    from scipy.optimize import least_squares

    pts = np.asarray(points, float).reshape(-1, 3)
    w = np.ones(len(pts), float) if weights is None else np.asarray(weights, float).reshape(-1)
    if len(pts) > ALIGN_MAX_POINTS:
        rng = np.random.default_rng(0)
        # Keep high-weight gauge points and subsample dense patch points.
        hi = w > 1.5 * float(np.median(w))
        hi_idx = np.flatnonzero(hi)
        lo_idx = np.flatnonzero(~hi)
        budget = max(ALIGN_MAX_POINTS - len(hi_idx), 100)
        if len(lo_idx) > budget:
            lo_idx = rng.choice(lo_idx, budget, replace=False)
        sel = np.concatenate([hi_idx, lo_idx])
        pts, w = pts[sel], w[sel]

    sqrt_w = np.sqrt(np.maximum(w, 1e-12))
    # Regularization weight scaled gently against total data weight so dense holds dominate,
    # while sparse 1-2 hold setups stay well-conditioned.
    reg_scale = math.sqrt(max(float(np.sum(w)) * 0.005, 1.0)) * 0.001

    z_med = float(np.median(pts[:, 2]))
    yaw_starts = (0.0,) if _is_nearly_isotropic(prior.principal_curvatures_m_inv) else (
        0.0, 0.5 * math.pi, math.pi, -0.5 * math.pi,
    )

    def _resid(p: np.ndarray) -> np.ndarray:
        params = p if allow_scale else np.r_[p, 1.0]
        pred = prior.evaluate(pts[:, :2], params)
        data_r = sqrt_w * (pred - pts[:, 2])
        reg = [
            reg_scale * params[0] / SHIFT_PRIOR_SIGMA_M,
            reg_scale * params[1] / SHIFT_PRIOR_SIGMA_M,
        ]
        if allow_scale:
            reg.append(reg_scale * 2.0 * (params[4] - 1.0) / SCALE_PRIOR_SIGMA)
        return np.concatenate([data_r, np.asarray(reg, float)])

    lo = [-SHIFT_BOUND_M, -SHIFT_BOUND_M, z_med - HEIGHT_BOUND_M, -math.pi]
    hi = [SHIFT_BOUND_M, SHIFT_BOUND_M, z_med + HEIGHT_BOUND_M, math.pi]
    if allow_scale:
        lo.append(SCALE_BOUNDS[0])
        hi.append(SCALE_BOUNDS[1])

    best_sol = None
    for yaw0 in yaw_starts:
        x0 = [0.0, 0.0, z_med, yaw0, 1.0] if allow_scale else [0.0, 0.0, z_med, yaw0]
        sol = least_squares(
            _resid,
            x0=x0,
            bounds=(lo, hi),
            loss="soft_l1",
            f_scale=ALIGN_F_SCALE_M,
            max_nfev=60,
        )
        if best_sol is None or sol.cost < best_sol.cost:
            best_sol = sol

    p_opt = best_sol.x if allow_scale else np.r_[best_sol.x, 1.0]
    err = prior.evaluate(pts[:, :2], p_opt) - pts[:, 2]
    rms = float(np.sqrt(np.average(err ** 2, weights=np.maximum(w, 1e-12))))
    return AlignedPrior(
        prior=prior,
        params=(float(p_opt[0]), float(p_opt[1]), float(p_opt[2]), float(p_opt[3]), float(p_opt[4])),
        rms_m=rms,
    )


def _quadric_fit(local: np.ndarray, radius_m: float) -> np.ndarray:
    near = np.linalg.norm(local[:, :2], axis=1) < min(0.055, radius_m * 0.65)
    sub = local[near] if int(near.sum()) >= 10 else local
    x, y, z = sub[:, 0], sub[:, 1], sub[:, 2]
    return np.linalg.lstsq(np.c_[np.ones_like(x), x, y, 0.5 * x * x, x * y, 0.5 * y * y], z, rcond=None)[0]


def _fit_soma_site(
    site_id: str, verts: np.ndarray, faces: np.ndarray, v_norm: np.ndarray,
    face_idx: int, bary: np.ndarray, radius_m: float, grid_n: int,
) -> SitePrior | None:
    from scipy.interpolate import RBFInterpolator

    tri = verts[faces[face_idx]]
    p0 = bary @ tri
    n0 = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    n0 /= np.linalg.norm(n0)
    ref = np.array([0.0, -1.0, 0.0]) if abs(n0[1]) < 0.85 else np.array([0.0, 0.0, 1.0])
    tx = ref - float(ref @ n0) * n0
    tx /= np.linalg.norm(tx)
    ty = np.cross(n0, tx)

    rel = verts - p0
    dist = np.linalg.norm(rel, axis=1)
    mask = (dist < radius_m) & ((v_norm @ n0) > 0.25)
    if int(mask.sum()) < 25:
        return None
    local = np.c_[rel[mask] @ tx, rel[mask] @ ty, rel[mask] @ n0]
    quad = _quadric_fit(local, radius_m)
    n_smooth = -quad[1] * tx - quad[2] * ty + n0
    n_smooth /= np.linalg.norm(n_smooth)
    tx = tx - float(tx @ n_smooth) * n_smooth
    tx /= np.linalg.norm(tx)
    ty = np.cross(n_smooth, tx)
    mask = (dist < radius_m) & ((v_norm @ n_smooth) > 0.25)
    if int(mask.sum()) < 25:
        return None
    local = np.c_[rel[mask] @ tx, rel[mask] @ ty, rel[mask] @ n_smooth]
    quad = _quadric_fit(local, radius_m)
    k1, k2 = np.sort(np.linalg.eigvalsh(np.array([[quad[3], quad[4]], [quad[4], quad[5]]], float)))

    rbf_pts = local if len(local) <= 350 else local[np.random.default_rng(0).choice(len(local), 350, replace=False)]
    rbf = RBFInterpolator(rbf_pts[:, :2], rbf_pts[:, 2], kernel="thin_plate_spline", smoothing=1e-6)
    lo_x, hi_x = max(float(np.percentile(local[:, 0], 5)), -0.095), min(float(np.percentile(local[:, 0], 95)), 0.095)
    lo_y, hi_y = max(float(np.percentile(local[:, 1], 5)), -0.095), min(float(np.percentile(local[:, 1], 95)), 0.095)
    if hi_x - lo_x < 0.02 or hi_y - lo_y < 0.02:
        return None
    xx, yy = np.meshgrid(np.linspace(lo_x, hi_x, grid_n), np.linspace(lo_y, hi_y, grid_n), indexing="xy")
    xy_grid = np.c_[xx.ravel(), yy.ravel()]
    z_grid = rbf(xy_grid) - float(rbf(np.zeros((1, 2)))[0])
    hf = _fit_compact_field(xy_grid, z_grid, (float(lo_x), float(lo_y), float(hi_x), float(hi_y)), cells=10)
    return SitePrior(site_id=site_id, field=hf, principal_curvatures_m_inv=(float(k1), float(k2)),
                     anchor_face=int(face_idx))


def build_priors_from_soma(
    glb_path: Path,
    regions_path: Path,
    body_sites_path: Path,
    *,
    grid_n: int = 15,
) -> dict:
    """Build the `config/body-site-priors.json` payload from the checked-in SOMA canonical mesh.

    Requires `tatbot_surface` on PYTHONPATH (offline generator; not used at robot runtime).
    """
    from tatbot_surface.gltf_surface import load_canonical_surface

    mesh = load_canonical_surface(glb_path)
    verts = mesh.indexed_vertices.astype(float)
    faces = mesh.faces
    v_norm = np.zeros_like(verts)
    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    for k in range(3):
        np.add.at(v_norm, faces[:, k], fn)
    v_norm /= np.linalg.norm(v_norm, axis=1, keepdims=True) + 1e-12

    regions = json.loads(regions_path.read_text())
    face_codes = np.asarray(regions["faces"], dtype=int)
    site_names = list(regions["sites"])
    kiosk_sites = json.loads(body_sites_path.read_text()).get("kiosk_sites") or {}

    out_sites: dict[str, dict] = {}
    for site_id, cfg in kiosk_sites.items():
        anc = cfg.get("anchor")
        if not anc:
            continue
        r = max(float(cfg.get("radius_m", 0.08)) * 1.35, 0.075)
        sp = _fit_soma_site(site_id, verts, faces, v_norm, int(anc["face"]),
                            np.asarray(anc["barycentric"], float), r, grid_n)
        if sp is not None:
            out_sites[site_id] = sp.as_dict()

    lat_names = {0: "", 1: ":left", 2: ":right"}
    for idx, name in enumerate(site_names):
        for lat, suffix in lat_names.items():
            region_id = f"{name}{suffix}"
            if region_id in out_sites:
                continue
            f_ids = np.flatnonzero(face_codes == idx * 4 + lat)
            if len(f_ids) < 12:
                continue
            centers = verts[faces[f_ids]].mean(axis=1)
            anchor_face = int(f_ids[int(np.argmin(np.linalg.norm(centers - np.median(centers, axis=0), axis=1)))])
            sp = _fit_soma_site(region_id, verts, faces, v_norm, anchor_face, np.full(3, 1.0 / 3.0), 0.11, grid_n)
            if sp is not None:
                out_sites[region_id] = sp.as_dict()

    return {
        "schema": SCHEMA,
        "source_mesh": "web/inkmap/public/bodies/mhr-soma-v1.glb",
        "site_count": len(out_sites),
        "sites": dict(sorted(out_sites.items())),
    }


def fit_damped_residual(
    points: np.ndarray,
    weights: np.ndarray | None,
    extent: tuple[float, float, float, float],
    *,
    stiffness: float = 25.0,
    damping: float = 0.001,
    reject_m: float = 0.0008,
    rounds: int = 4,
) -> HeightField:
    """Fit a smooth residual `HeightField` that decays back to 0 where no data exists.

    Unlike a pure thin-plate spline (whose nullspace is all affine planes, causing noisy tilt
    extrapolation past sparse holds), adding a small amplitude ridge `damping` pulls unmeasured
    regions smoothly back to the anatomical site prior.
    """
    from tatbot_motion.surface import _blank

    pts = np.asarray(points, float).reshape(-1, 3)
    w = np.ones(len(pts), float) if weights is None else np.asarray(weights, float).reshape(-1)
    hf = _blank(extent)
    cols, wts = hf.rows(pts[:, :2])
    n = hf.coeffs.size
    bend = hf.bending()
    btr = max(float(np.trace(bend)), 1e-300)
    keep = np.ones(len(pts), bool)
    coeffs = np.zeros(n, float)
    for _ in range(max(1, rounds)):
        if not keep.any():
            break
        c_k, v_k, z_k, w_k = cols[keep], wts[keep], pts[keep, 2], w[keep]
        vw = v_k * w_k[:, None]
        pairs = (c_k[:, :, None] * n + c_k[:, None, :]).ravel()
        gram = np.bincount(pairs, (vw[:, :, None] * v_k[:, None, :]).ravel(), n ** 2).reshape(n, n)
        rhs = np.bincount(c_k.ravel(), (v_k * (z_k * w_k)[:, None]).ravel(), n)
        tr = max(float(np.trace(gram)), 1e-12)
        mat = gram + (stiffness * tr / btr) * bend + (damping * tr / n) * np.eye(n)
        coeffs = np.linalg.solve(mat, rhs)
        pred = np.einsum("nk,nk->n", wts, coeffs[cols])
        r = pts[:, 2] - pred
        mad = float(np.median(np.abs(r[keep] - np.median(r[keep]))))
        keep = np.abs(r) < max(reject_m, 3.0 * 1.4826 * mad)
    return HeightField(hf.extent, coeffs.reshape(hf.coeffs.shape), float(stiffness))


def _fit_compact_field(xy: np.ndarray, z: np.ndarray, extent: tuple[float, float, float, float],
                       cells: int = 10) -> HeightField:
    """Fit a compact `HeightField` with `cells x cells` spline cells over `extent`."""
    hf = HeightField(extent, np.zeros((cells + 3, cells + 3)), stiffness=1e-4)
    cols, wts = hf.rows(xy)
    n = hf.coeffs.size
    a = np.zeros((len(xy), n), float)
    np.put_along_axis(a, cols, wts, axis=1)
    gram = a.T @ a
    rhs = a.T @ z
    bend = hf.bending()
    trace = max(float(np.trace(gram)), 1e-12)
    btrace = max(float(np.trace(bend)), 1e-300)
    sol = np.linalg.solve(gram + 1e-4 * trace / btrace * bend + 1e-12 * trace / n * np.eye(n), rhs)
    return HeightField(extent, sol.reshape(hf.coeffs.shape), stiffness=1e-4)
