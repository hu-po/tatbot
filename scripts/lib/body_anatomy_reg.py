"""Rule-based whole-arm registration from BodyParts3D 4.0 to ``mhr-soma-v1``.

Pure NumPy/SciPy implementation (no trimesh/rtree) of the three-stage arm
registration:
  1. Envelope-centered biomechanical articulated pose normalization (shoulder to
     elbow, progressive 90 deg forearm pronation, per-metacarpal & per-phalanx
     articulation, Gaussian LBS for soft tissues and veins).
  2. Piecewise regularized 3D thin-plate spline (upper arm and distal
     forearm/hand blended across the elbow) evaluated on 18 rule-derived
     held-out landmarks that never enter the fit.
  3. Push shallow bone vertices inward along sampled skin normals. Deform
     the distal soft tissues together using nearest-triangle skin distances
     and stationary bone samples. Regularize donor triangle distortion.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
from body_anatomy_mesh import (
    SkinDistance,
    TriMesh,
    concat_meshes,
    sample_surface_points,
    slice_x_loops,
    submesh_by_faces,
)
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

CARPAL_NAMES: tuple[str, ...] = (
    "scaphoid",
    "lunate",
    "triquetral",
    "pisiform",
    "trapezium",
    "trapezoid",
    "capitate",
    "hamate",
)

DIGIT_CHAINS: dict[str, tuple[str, ...]] = {
    "thumb": ("mc1", "pp1", "dp1"),
    "index": ("mc2", "pp2", "mp2", "dp2"),
    "middle": ("mc3", "pp3", "mp3", "dp3"),
    "ring": ("mc4", "pp4", "mp4", "dp4"),
    "little": ("mc5", "pp5", "mp5", "dp5"),
}
DIGIT_ORDER: tuple[str, ...] = ("thumb", "index", "middle", "ring", "little")

FIT_UPPER: tuple[str, ...] = (
    "shoulder_top",
    "shoulder_front",
    "shoulder_back",
    "axilla",
    "ua33_front",
    "ua33_back",
    "ua33_outer",
    "ua33_inner",
    "ua67_front",
    "ua67_back",
    "ua67_outer",
    "ua67_inner",
    "olecranon",
    "elbow_ditch",
    "lat_epicondyle",
    "med_epicondyle",
)

FIT_DISTAL: tuple[str, ...] = (
    "olecranon",
    "elbow_ditch",
    "lat_epicondyle",
    "med_epicondyle",
    "fa25_dorsal",
    "fa25_volar",
    "fa25_radial",
    "fa25_ulnar",
    "fa75_dorsal",
    "fa75_volar",
    "fa75_radial",
    "fa75_ulnar",
    "radial_styloid",
    "wrist_dorsal",
    "wrist_volar",
    "midhand_ulnar",
    "midhand_dorsal",
    "midhand_palm",
    "thumb_mcp_center",
    "index_mcp_dorsal",
    "little_mcp_dorsal",
    "thumb_tip",
    "index_tip",
    "middle_tip",
    "ring_tip",
    "little_tip",
)

FIT_LANDMARKS: tuple[str, ...] = tuple(dict.fromkeys(FIT_UPPER + FIT_DISTAL))

HELDOUT_BY_SEGMENT: dict[str, tuple[str, ...]] = {
    "upper_arm": ("ua50_front", "ua50_back", "ua50_outer", "ua50_inner"),
    "forearm": ("fa50_dorsal", "fa50_volar", "fa50_radial", "fa50_ulnar"),
    "wrist": ("ulnar_styloid",),
    "hand": ("midhand_radial",),
    "knuckles": ("middle_mcp_dorsal", "ring_mcp_dorsal"),
    "digits": (
        "thumb_ip_center",
        "index_pip_center",
        "index_dip_center",
        "middle_pip_center",
        "ring_dip_center",
        "little_pip_center",
    ),
}

HELDOUT_ALL: tuple[str, ...] = tuple(
    name for names in HELDOUT_BY_SEGMENT.values() for name in names
)

TPS_SMOOTHING_UPPER = 4000.0
TPS_SMOOTHING_DISTAL = 1200.0


@dataclass(frozen=True)
class ArmRegistrationResult:
    """Registered arm meshes, landmarks, held-out residuals, and containment stats."""

    soma_lm: dict[str, np.ndarray]
    soma_meta: dict[str, Any]
    bones_reg: dict[str, TriMesh]
    olecranon_patch: TriMesh
    muscles_reg: dict[str, TriMesh]
    veins_reg: TriMesh
    fit_errors_mm: dict[str, float]
    heldout_errors_mm: dict[str, float]
    containment: dict[str, Any]
    stage1_scales: dict[str, float]
    soft_tissue_containment: dict[str, Any] | None = None


def rot_from_to(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Minimal-angle 3x3 rotation matrix aligning unit direction ``v1`` to ``v2``."""
    u1 = v1 / max(float(np.linalg.norm(v1)), 1e-12)
    u2 = v2 / max(float(np.linalg.norm(v2)), 1e-12)
    cr = np.cross(u1, u2)
    dot = float(np.clip(u1 @ u2, -1.0, 1.0))
    nc = float(np.linalg.norm(cr))
    if nc < 1e-8:
        if dot >= 0:
            return np.eye(3)
        # A half-turn about any perpendicular axis preserves mesh handedness.
        axis = np.cross(u1, np.eye(3)[np.argmin(np.abs(u1))])
        return Rotation.from_rotvec(np.pi * axis / np.linalg.norm(axis)).as_matrix()
    return Rotation.from_rotvec(np.arctan2(nc, dot) * (cr / nc)).as_matrix()


def bone_endpoints_along(mesh: TriMesh, prefer_dir: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Proximal and distal bone endpoints along its principal SVD axis."""
    v = mesh.vertices
    c = v.mean(axis=0)
    vc = v - c
    _, _, vt = np.linalg.svd(vc, full_matrices=False)
    ax = vt[0]
    if float(ax @ prefer_dir) < 0:
        ax = -ax
    proj = vc @ ax
    return (
        v[proj <= np.percentile(proj, 6)].mean(axis=0),
        v[proj >= np.percentile(proj, 94)].mean(axis=0),
    )


def _loop_cardinals(soma_mesh_mm: TriMesh, ax: float, sign: float, theta_rad: float = 0.0) -> dict[str, Any]:
    loops = slice_x_loops(soma_mesh_mm, ax, sign)
    pts = loops[0]["pts"]
    ctr = np.array(
        [
            sign * ax,
            0.5 * (pts[:, 1].min() + pts[:, 1].max()),
            0.5 * (pts[:, 2].min() + pts[:, 2].max()),
        ]
    )
    d_dors = np.array([0.0, np.cos(theta_rad), np.sin(theta_rad)])
    d_rad = np.array([0.0, -np.sin(theta_rad), np.cos(theta_rad)])
    res: dict[str, Any] = {
        "center": ctr,
        "dy": loops[0]["dy"],
        "dz": loops[0]["dz"],
    }
    for nm, dv in (("dorsal", d_dors), ("volar", -d_dors), ("radial", d_rad), ("ulnar", -d_rad)):
        proj = (pts - ctr) @ dv
        res[nm] = pts[proj >= np.percentile(proj, 92)].mean(axis=0)
    return res


def _flat_floor_min_x(xs: np.ndarray, perims: np.ndarray, pad: int, tol: float) -> float:
    sm = np.convolve(perims, [0.25, 0.5, 0.25], mode="same")
    sm[0], sm[-1] = perims[0], perims[-1]
    p_min = float(sm[pad:-pad].min())
    return float(xs[np.flatnonzero(sm <= tol * p_min)].mean())


def _find_soma_joint_xs(soma_mesh_mm: TriMesh, sign: float) -> tuple[float, float, float, float]:
    def perimeter(ax: float) -> float:
        yz = slice_x_loops(soma_mesh_mm, ax, sign)[0]["pts"][:, 1:3]
        return float(np.linalg.norm(np.diff(yz, axis=0), axis=1).sum())

    sh_xs = np.arange(130.0, 242.0, 2.0)
    sh_zmin = np.array(
        [
            ls[0]["zmin"] if (ls := slice_x_loops(soma_mesh_mm, ax, sign, z_min_thresh=100.0)) else np.nan
            for ax in sh_xs
        ]
    )
    x_axilla = float(sh_xs[int(np.nanargmax(np.diff(sh_zmin))) + 1])
    x_shoulder = x_axilla + 24.0
    el_xs = np.arange(425.0, 476.0, 2.0)
    el_perims = np.array([perimeter(ax) for ax in el_xs])
    x_elbow = _flat_floor_min_x(el_xs, el_perims, pad=2, tol=1.010)
    wr_xs = np.arange(590.0, 716.0, 1.5)
    wr_perims = np.array([perimeter(ax) for ax in wr_xs])
    x_wrist = _flat_floor_min_x(wr_xs, wr_perims, pad=3, tol=1.015)
    return x_axilla, x_shoulder, x_elbow, x_wrist


def _trace_digit_direction(
    hand_scan: dict[int, list[dict]],
    seed: dict,
    xs: range,
    max_dy: float,
) -> list[tuple[int, dict]]:
    out: list[tuple[int, dict]] = []
    cur = seed
    for ax_i in xs:
        loops = hand_scan.get(ax_i, [])
        if not loops:
            break
        best = min(loops, key=lambda loop: np.hypot(loop["cy"] - cur["cy"], loop["cz"] - cur["cz"]))
        if np.hypot(best["cy"] - cur["cy"], best["cz"] - cur["cz"]) < 7.0 and best["dy"] < max_dy:
            out.append((ax_i, best))
            cur = best
        else:
            break
    return out


def _track_soma_fingers(
    soma_mesh_mm: TriMesh,
    arm_v: np.ndarray,
    sign: float,
    x_wrist: float,
    tip_x_global: float,
) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, dict[str, Any]]]:
    hand_scan: dict[int, list[dict]] = {}
    five_ax: int | None = None
    for ax_i in range(int(x_wrist + 45), int(tip_x_global) + 1):
        loops = slice_x_loops(soma_mesh_mm, float(ax_i), sign)
        hand_scan[ax_i] = loops
        if len(loops) == 5 and five_ax is None:
            five_ax = ax_i
    if five_ax is None:
        raise ValueError("could not locate 5-finger topological cross-section")
    tips: dict[str, np.ndarray] = {}
    web_x: dict[str, float] = {}
    finger_meta: dict[str, dict[str, Any]] = {}
    for idx_d, dname in enumerate(DIGIT_ORDER):
        seed = hand_scan[five_ax][idx_d]
        fwd = [(five_ax, seed)] + _trace_digit_direction(hand_scan, seed, range(five_ax + 1, int(tip_x_global) + 1), 26.0)
        bwd = _trace_digit_direction(hand_scan, seed, range(five_ax - 1, int(x_wrist + 45), -1), 25.0)
        bwd.reverse()
        trk = bwd + fwd
        tips[f"{dname}_tip"], web_x[dname], finger_meta[dname] = _summarize_finger_track(arm_v, sign, trk)
    return tips, web_x, finger_meta


def _summarize_finger_track(
    arm_v: np.ndarray,
    sign: float,
    trk: list[tuple[int, dict]],
) -> tuple[np.ndarray, float, dict[str, Any]]:
    ax_first, _ = trk[0]
    ax_last, last_loop = trk[-1]
    near_tip = arm_v[
        (arm_v[:, 0] * sign >= ax_last - 2.0)
        & (np.abs(arm_v[:, 1] - last_loop["cy"]) < 9.0)
        & (np.abs(arm_v[:, 2] - last_loop["cz"]) < 9.0)
    ]
    tip_max_ax = float((near_tip[:, 0] * sign).max())
    tip_pt = near_tip[near_tip[:, 0] * sign >= tip_max_ax - 2.5].mean(axis=0)
    centers = np.array([[sign * ax, loop["cy"], loop["cz"]] for ax, loop in trk])
    p_mean = centers.mean(axis=0)
    _, _, vt = np.linalg.svd(centers - p_mean, full_matrices=False)
    fdir = vt[0] if vt[0][0] * sign >= 0 else -vt[0]
    meta = {
        "tip_x": float(tip_pt[0] * sign),
        "fdir": fdir,
        "track": trk,
    }
    return tip_pt, float(ax_first), meta


def _snap_digit_joint(
    soma_mesh_mm: TriMesh,
    sign: float,
    dname: str,
    mcp: np.ndarray,
    tip: np.ndarray,
    trk_dict: dict[int, dict],
    frac: float,
) -> np.ndarray:
    pj = (1.0 - frac) * mcp + frac * tip
    ax_j = int(round(pj[0] * sign))
    z_bias = 0.55 if dname == "thumb" else 0.60
    if ax_j in trk_dict:
        loop = trk_dict[ax_j]
        return np.array([sign * ax_j, loop["cy"], loop["zmin"] + z_bias * (loop["zmax"] - loop["zmin"])])
    ls = slice_x_loops(soma_mesh_mm, float(ax_j), sign)
    if ls:
        pa = np.vstack([loop["pts"] for loop in ls])
        nr = pa[np.abs(pa[:, 1] - pj[1]) < 7.0]
        if len(nr) >= 3:
            return np.array([sign * ax_j, float(nr[:, 1].mean()), float(nr[:, 2].min()) + z_bias * float(np.ptp(nr[:, 2]))])
    return pj


def _populate_hand_landmarks(
    soma_mesh_mm: TriMesh,
    sign: float,
    x_wrist: float,
    lm: dict[str, np.ndarray],
    web_x: dict[str, float],
    finger_meta: dict[str, dict[str, Any]],
) -> None:
    webs = {
        "web_12": web_x["thumb"],
        "web_23": max(web_x["index"], web_x["middle"]),
        "web_34": web_x["ring"],
        "web_45": web_x["little"],
    }
    mcp_ax = {
        "thumb": webs["web_12"] - 10.0,
        "index": webs["web_23"] - 0.23 * (finger_meta["index"]["tip_x"] - webs["web_23"]),
        "middle": 0.5 * (webs["web_23"] + webs["web_34"])
        - 0.21 * (finger_meta["middle"]["tip_x"] - 0.5 * (webs["web_23"] + webs["web_34"])),
        "ring": 0.5 * (webs["web_34"] + webs["web_45"])
        - 0.20 * (finger_meta["ring"]["tip_x"] - 0.5 * (webs["web_34"] + webs["web_45"])),
        "little": webs["web_45"] - 0.22 * (finger_meta["little"]["tip_x"] - webs["web_45"]),
    }
    for dname in DIGIT_ORDER:
        _populate_digit_landmarks(soma_mesh_mm, sign, dname, mcp_ax[dname], finger_meta[dname], lm)
    x_mh = 0.5 * (x_wrist + float(lm["middle_mcp_center"][0] * sign))
    mh_pts = np.vstack([loop["pts"] for loop in slice_x_loops(soma_mesh_mm, x_mh, sign)])
    y_mid = float(lm["middle_mcp_center"][1])
    mh_core = mh_pts[(mh_pts[:, 1] > lm["index_mcp_center"][1] - 5.0) & (mh_pts[:, 1] < lm["ring_mcp_center"][1] + 5.0)]
    lm["midhand_dorsal"] = np.array([sign * x_mh, y_mid, float(np.percentile(mh_core[:, 2], 95))])
    lm["midhand_palm"] = np.array([sign * x_mh, y_mid, float(np.percentile(mh_core[:, 2], 5))])
    lm["midhand_ulnar"] = mh_pts[mh_pts[:, 1] >= np.percentile(mh_pts[:, 1], 95)].mean(axis=0)
    lm["midhand_radial"] = mh_pts[mh_pts[:, 1] <= np.percentile(mh_pts[:, 1], 5)].mean(axis=0)


def _populate_digit_landmarks(
    soma_mesh_mm: TriMesh,
    sign: float,
    dname: str,
    ax_m: float,
    fm_d: dict[str, Any],
    lm: dict[str, np.ndarray],
) -> None:
    tip = lm[f"{dname}_tip"]
    fdir = fm_d["fdir"]
    t_back = (tip[0] * sign - ax_m) / max(float(fdir[0] * sign), 0.2)
    p_est = tip - t_back * fdir
    pts_all = np.vstack([loop["pts"] for loop in slice_x_loops(soma_mesh_mm, ax_m, sign)])
    near = pts_all[np.abs(pts_all[:, 1] - p_est[1]) < 8.0]
    if len(near) < 4:
        near = pts_all[np.argsort(np.abs(pts_all[:, 1] - p_est[1]))[:12]]
    zmin_n, zmax_n = float(near[:, 2].min()), float(near[:, 2].max())
    z_frac = 0.52 if dname == "thumb" else 0.66
    lm[f"{dname}_mcp_center"] = np.array([sign * ax_m, p_est[1], zmin_n + z_frac * (zmax_n - zmin_n)])
    lm[f"{dname}_mcp_dorsal"] = np.array([sign * ax_m, p_est[1], float(np.percentile(near[:, 2], 95))])
    lm[f"{dname}_mcp_volar"] = np.array([sign * ax_m, p_est[1], float(np.percentile(near[:, 2], 5))])
    trk_dict = dict(fm_d["track"])
    if dname == "thumb":
        lm["thumb_ip_center"] = _snap_digit_joint(soma_mesh_mm, sign, dname, lm["thumb_mcp_center"], tip, trk_dict, 0.49)
    else:
        lm[f"{dname}_pip_center"] = _snap_digit_joint(soma_mesh_mm, sign, dname, lm[f"{dname}_mcp_center"], tip, trk_dict, 0.44)
        lm[f"{dname}_dip_center"] = _snap_digit_joint(soma_mesh_mm, sign, dname, lm[f"{dname}_mcp_center"], tip, trk_dict, 0.75)


def extract_soma_rule_landmarks(soma_mesh_mm: TriMesh, side: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Return one arm's SOMA landmarks and the joint sections used for registration."""
    sign = 1.0 if side == "left" else -1.0
    v = soma_mesh_mm.vertices
    arm_v = v[(v[:, 0] * sign > 120.0) & (v[:, 2] > 200.0)]
    tip_x_global = float((arm_v[:, 0] * sign).max())
    x_axilla, x_shoulder, x_elbow, x_wrist = _find_soma_joint_xs(soma_mesh_mm, sign)
    lm: dict[str, np.ndarray] = {}
    sh_sc = _loop_cardinals(soma_mesh_mm, x_shoulder, sign, 0.0)
    ua_pts = np.array([_loop_cardinals(soma_mesh_mm, ax, sign, 0.0)["center"] for ax in np.linspace(x_shoulder + 55.0, x_elbow - 40.0, 5)])
    ua_ax = ua_pts[:, 0] * sign
    lm["shoulder_center"] = np.array([
        sign * x_shoulder,
        float(np.polyval(np.polyfit(ua_ax, ua_pts[:, 1], 1), x_shoulder)),
        float(np.polyval(np.polyfit(ua_ax, ua_pts[:, 2], 1), x_shoulder)),
    ])
    lm.update({
        "shoulder_top": sh_sc["radial"],
        "axilla": sh_sc["ulnar"],
        "shoulder_back": sh_sc["dorsal"],
        "shoulder_front": sh_sc["volar"],
    })
    for tag, s in (("ua33", 0.33), ("ua50", 0.50), ("ua67", 0.67)):
        sc = _loop_cardinals(soma_mesh_mm, x_shoulder + s * (x_elbow - x_shoulder), sign, 0.0)
        lm.update({f"{tag}_center": sc["center"], f"{tag}_back": sc["dorsal"], f"{tag}_front": sc["volar"], f"{tag}_outer": sc["radial"], f"{tag}_inner": sc["ulnar"]})
    el_sc = _loop_cardinals(soma_mesh_mm, x_elbow, sign, 0.0)
    lm.update({"elbow_center": el_sc["center"], "olecranon": el_sc["dorsal"], "elbow_ditch": el_sc["volar"], "lat_epicondyle": el_sc["radial"], "med_epicondyle": el_sc["ulnar"]})
    for tag, s in (("fa25", 0.25), ("fa50", 0.50), ("fa75", 0.75)):
        sc = _loop_cardinals(soma_mesh_mm, x_elbow + s * (x_wrist - x_elbow), sign, np.deg2rad(90.0 * s))
        lm[f"{tag}_center"] = sc["center"]
        for dn in ("dorsal", "volar", "radial", "ulnar"):
            lm[f"{tag}_{dn}"] = sc[dn]
    wr_sc = _loop_cardinals(soma_mesh_mm, x_wrist, sign, np.deg2rad(90.0))
    lm.update({"wrist_center": wr_sc["center"], "wrist_dorsal": wr_sc["dorsal"], "wrist_volar": wr_sc["volar"], "radial_styloid": wr_sc["radial"], "ulnar_styloid": wr_sc["ulnar"]})
    tips, web_x, finger_meta = _track_soma_fingers(soma_mesh_mm, arm_v, sign, x_wrist, tip_x_global)
    lm.update(tips)
    _populate_hand_landmarks(soma_mesh_mm, sign, x_wrist, lm, web_x, finger_meta)
    meta = {
        "sign": sign,
        "x_axilla": x_axilla,
        "x_shoulder": x_shoulder,
        "x_elbow": x_elbow,
        "x_wrist": x_wrist,
        "slices": {"shoulder": sh_sc, "elbow": el_sc, "wrist": wr_sc},
    }
    return lm, meta


def _orthonormal_frame(u_vec: np.ndarray, r_hint: np.ndarray) -> tuple[np.ndarray, float]:
    length = float(np.linalg.norm(u_vec))
    u = u_vec / length
    r = r_hint - (r_hint @ u) * u
    r /= np.linalg.norm(r)
    d = np.cross(r, u)
    if d[1] < 0:
        d = -d
    d /= np.linalg.norm(d)
    r = np.cross(u, d)
    if float(r @ r_hint) < 0:
        r = -r
    return np.column_stack([u, d, r]), length


def _recenter_frame(p0: np.ndarray, p1: np.ndarray, d_hint: np.ndarray, r_hint: np.ndarray) -> tuple[np.ndarray, float]:
    u_vec = p1 - p0
    length = float(np.linalg.norm(u_vec))
    u = u_vec / length
    d = d_hint - (d_hint @ u) * u
    d /= np.linalg.norm(d)
    r = np.cross(u, d)
    if float(r @ r_hint) < 0:
        r = -r
    return np.column_stack([u, d, r]), length


def _build_stage1_frames(
    bones_raw: Mapping[str, TriMesh],
    muscles_raw: Mapping[str, TriMesh],
    veins_raw: TriMesh,
    soma_lm: Mapping[str, np.ndarray],
    soma_meta: Mapping[str, Any],
    *,
    distal_registration: bool = True,
) -> dict[str, Any]:
    sign = float(soma_meta["sign"])
    down = np.array([0.0, 0.0, -1.0])
    hv = bones_raw["humerus"].vertices
    s_bp = hv[hv[:, 2] >= hv[:, 2].max() - 35.0].mean(axis=0)
    hd = hv[hv[:, 2] <= hv[:, 2].min() + 30.0]
    lat_ep = hd[hd[:, 0] * sign >= np.percentile(hd[:, 0] * sign, 95)].mean(axis=0)
    med_ep = hd[hd[:, 0] * sign <= np.percentile(hd[:, 0] * sign, 5)].mean(axis=0)
    rad_p, rad_d = bone_endpoints_along(bones_raw["radius"], down)
    uln_p, uln_d = bone_endpoints_along(bones_raw["ulna"], down)
    e_bone, w_bone = 0.5 * (rad_p + uln_p), 0.5 * (rad_d + uln_d)
    env_raw = np.vstack(
        [m.vertices for k, m in bones_raw.items() if k not in ("clavicle", "scapula")]
        + [m.vertices for m in muscles_raw.values()]
        + [veins_raw.vertices]
    )
    b_ua0, l_ua0 = _orthonormal_frame(e_bone - s_bp, lat_ep - med_ep)
    env_ua = (env_raw - s_bp) @ b_ua0
    el_ua = env_ua[np.abs(env_ua[:, 0] - l_ua0) < 16.0]
    sh_ua = env_ua[np.abs(env_ua[:, 0] - 0.15 * l_ua0) < 18.0]
    s_bp_env = s_bp + 0.5 * (sh_ua[:, 1].min() + sh_ua[:, 1].max()) * b_ua0[:, 1] + 0.5 * (sh_ua[:, 2].min() + sh_ua[:, 2].max()) * b_ua0[:, 2]
    e_bp_ua = s_bp + l_ua0 * b_ua0[:, 0] + 0.5 * (el_ua[:, 1].min() + el_ua[:, 1].max()) * b_ua0[:, 1] + 0.5 * (el_ua[:, 2].min() + el_ua[:, 2].max()) * b_ua0[:, 2]
    b_ua_bp, l_ua_bp = _recenter_frame(s_bp_env, e_bp_ua, b_ua0[:, 1], lat_ep - med_ep)

    b_fa0, l_fa0 = _orthonormal_frame(w_bone - e_bone, 0.5 * (rad_p + rad_d) - 0.5 * (uln_p + uln_d))
    env_fa0 = (env_raw - e_bone) @ b_fa0
    el_sl0 = env_fa0[np.abs(env_fa0[:, 0]) < 15.0]
    e_bp_env = e_bone + 0.5 * (el_sl0[:, 1].min() + el_sl0[:, 1].max()) * b_fa0[:, 1] + 0.5 * (el_sl0[:, 2].min() + el_sl0[:, 2].max()) * b_fa0[:, 2]
    wr_bone_pts = np.vstack([bones_raw[c].vertices for c in CARPAL_NAMES] + [bones_raw["radius"].vertices, bones_raw["ulna"].vertices])
    wr_b_sl = ((wr_bone_pts - e_bone) @ b_fa0)[np.abs(((wr_bone_pts - e_bone) @ b_fa0)[:, 0] - l_fa0) < 16.0]
    w_bp_env = e_bone + l_fa0 * b_fa0[:, 0] + 0.5 * (wr_b_sl[:, 1].min() + wr_b_sl[:, 1].max()) * b_fa0[:, 1] + 0.5 * (wr_b_sl[:, 2].min() + wr_b_sl[:, 2].max()) * b_fa0[:, 2]
    b_fa_bp, l_fa_bp = _recenter_frame(e_bp_env, w_bp_env, b_fa0[:, 1], b_fa0[:, 2])

    fr = _stage1_target_and_scales(
        soma_lm, soma_meta, env_raw, wr_bone_pts,
        s_bp_env, e_bp_env, b_ua_bp, l_ua_bp, b_fa_bp, l_fa_bp,
    )
    if distal_registration:
        fr.update(_pronation_frame_params(bones_raw, soma_lm, soma_meta, e_bp_env, b_fa_bp, l_fa_bp, fr["b_fa_s"]))
    return fr


def _pronation_frame_params(
    bones_raw: Mapping[str, TriMesh],
    soma_lm: Mapping[str, np.ndarray],
    soma_meta: Mapping[str, Any],
    e_bp_env: np.ndarray,
    b_fa_bp: np.ndarray,
    l_fa_bp: float,
    b_fa_s: np.ndarray,
) -> dict[str, Any]:
    """Stationary-ulna pronation axis, pronated wrist envelope, and FIT_DISTAL wrist alignment."""
    uln_f = (bones_raw["ulna"].vertices - e_bp_env) @ b_fa_bp
    rad_f = (bones_raw["radius"].vertices - e_bp_env) @ b_fa_bp
    su = uln_f[:, 0] / l_fa_bp
    uln_p_dr = uln_f[su < 0.12, 1:3].mean(axis=0)
    uln_d_dr = uln_f[su > 0.90, 1:3].mean(axis=0)

    # Pronate distal radius and carpals 90 deg about stationary distal ulna to center and scale the wrist.
    uln_wr = uln_f[np.abs(uln_f[:, 0] - l_fa_bp) < 16.0]
    rad_wr = rad_f[np.abs(rad_f[:, 0] - l_fa_bp) < 16.0]
    carp_f = (np.vstack([bones_raw[c].vertices for c in CARPAL_NAMES]) - e_bp_env) @ b_fa_bp
    carp_wr = carp_f[np.abs(carp_f[:, 0] - l_fa_bp) < 16.0]
    rot_in = np.vstack([rad_wr, carp_wr])
    rot_d = uln_d_dr[0] - (rot_in[:, 2] - uln_d_dr[1])
    rot_r = uln_d_dr[1] + (rot_in[:, 1] - uln_d_dr[0])
    all_d = np.concatenate([uln_wr[:, 1], rot_d])
    all_r = np.concatenate([uln_wr[:, 2], rot_r])
    wr_mid_dr = np.array([0.5 * (all_d.min() + all_d.max()), 0.5 * (all_r.min() + all_r.max())])

    slices = soma_meta["slices"]
    s_wr_d_pron = float(np.clip((slices["wrist"]["dy"] - 7.0) / max(float(np.ptp(all_d)), 28.0), 0.95, 1.50))
    s_wr_r_pron = float(np.clip((slices["wrist"]["dz"] - 9.0) / max(float(np.ptp(all_r)), 20.0), 0.95, 1.55))

    # The named ulnar styloid is excluded from the spline. Its wrist-section
    # edge also sets the fitted center and width, so its residual shares fit geometry.
    u_fa_s = b_fa_s[:, 0]
    d_wr_hint = soma_lm["wrist_center"] - soma_lm["radial_styloid"]
    d_wr = d_wr_hint - (d_wr_hint @ u_fa_s) * u_fa_s
    d_wr /= max(float(np.linalg.norm(d_wr)), 1e-12)
    phi_wr = float(np.arctan2(d_wr @ b_fa_s[:, 2], d_wr @ b_fa_s[:, 1]))
    return {
        "uln_p_dr": uln_p_dr,
        "uln_d_dr": uln_d_dr,
        "wr_mid_dr": wr_mid_dr,
        "s_wr_d_pron": s_wr_d_pron,
        "s_wr_r_pron": s_wr_r_pron,
        "phi_wr": phi_wr,
    }


def _stage1_target_and_scales(
    soma_lm: Mapping[str, np.ndarray],
    soma_meta: Mapping[str, Any],
    env_raw: np.ndarray,
    wr_bone_pts: np.ndarray,
    s_bp_env: np.ndarray,
    e_bp_env: np.ndarray,
    b_ua_bp: np.ndarray,
    l_ua_bp: float,
    b_fa_bp: np.ndarray,
    l_fa_bp: float,
) -> dict[str, Any]:
    s_s, e_s, w_s = soma_lm["shoulder_center"], soma_lm["elbow_center"], soma_lm["wrist_center"]
    b_ua_s, l_ua_s = _recenter_frame(s_s, e_s, soma_lm["olecranon"] - soma_lm["elbow_ditch"], soma_lm["lat_epicondyle"] - soma_lm["med_epicondyle"])
    b_fa_s, l_fa_s = _recenter_frame(e_s, w_s, b_ua_s[:, 1], b_ua_s[:, 2])
    env_fa = (env_raw - e_bp_env) @ b_fa_bp
    el_sl = env_fa[np.abs(env_fa[:, 0]) < 15.0]
    wr_sl = ((wr_bone_pts - e_bp_env) @ b_fa_bp)[np.abs(((wr_bone_pts - e_bp_env) @ b_fa_bp)[:, 0] - l_fa_bp) < 16.0]
    sh_sl = ((env_raw - s_bp_env) @ b_ua_bp)[np.abs(((env_raw - s_bp_env) @ b_ua_bp)[:, 0] - 0.15 * l_ua_bp) < 18.0]
    slices = soma_meta["slices"]
    return {
        "sign": float(soma_meta["sign"]),
        "s_bp_env": s_bp_env,
        "e_bp_env": e_bp_env,
        "b_ua_bp": b_ua_bp,
        "l_ua_bp": l_ua_bp,
        "b_fa_bp": b_fa_bp,
        "l_fa_bp": l_fa_bp,
        "s_s": s_s,
        "e_s": e_s,
        "b_ua_s": b_ua_s,
        "b_fa_s": b_fa_s,
        "l_fa_s": l_fa_s,
        "scale_ua": l_ua_s / l_ua_bp,
        "scale_fa": l_fa_s / l_fa_bp,
        "s_sh_d": float(np.clip((slices["shoulder"]["dy"] - 10.0) / max(float(np.ptp(sh_sl[:, 1])), 60.0), 0.85, 1.45)),
        "s_sh_r": float(np.clip((slices["shoulder"]["dz"] - 15.0) / max(float(np.ptp(sh_sl[:, 2])), 60.0), 0.85, 1.45)),
        "s_el_d": float(np.clip((slices["elbow"]["dy"] - 6.0) / max(float(np.ptp(el_sl[:, 1])), 30.0), 0.90, 1.40)),
        "s_el_r": float(np.clip((slices["elbow"]["dz"] - 6.0) / max(float(np.ptp(el_sl[:, 2])), 30.0), 0.90, 1.40)),
        "s_wr_d": float(np.clip((slices["wrist"]["dz"] - 9.0) / max(float(np.ptp(wr_sl[:, 1])), 20.0), 0.95, 1.55)),
        "s_wr_r": float(np.clip((slices["wrist"]["dy"] - 7.0) / max(float(np.ptp(wr_sl[:, 2])), 28.0), 0.95, 1.50)),
    }


def _pronate_about_ulna(
    loc_fa: np.ndarray, s_cl: np.ndarray, fr: Mapping[str, Any], stationary_ulna: bool,
) -> tuple[np.ndarray, np.ndarray]:
    ax_d = (1.0 - s_cl) * fr["uln_p_dr"][0] + s_cl * fr["uln_d_dr"][0]
    ax_r = (1.0 - s_cl) * fr["uln_p_dr"][1] + s_cl * fr["uln_d_dr"][1]
    th = np.zeros_like(s_cl) if stationary_ulna else np.deg2rad(90.0 * s_cl)
    c, sn = np.cos(th), np.sin(th)
    dd, dr = loc_fa[:, 1] - ax_d, loc_fa[:, 2] - ax_r
    d_pr = ax_d + c * dd - sn * dr
    r_pr = ax_r + sn * dd + c * dr

    s_shift = s_cl * s_cl * (3.0 - 2.0 * s_cl)
    d_c = d_pr - s_shift * fr["wr_mid_dr"][0]
    r_c = r_pr - s_shift * fr["wr_mid_dr"][1]
    d_sc = d_c * ((1.0 - s_cl) * fr["s_el_d"] + s_cl * fr["s_wr_d_pron"])
    r_sc = r_c * ((1.0 - s_cl) * fr["s_el_r"] + s_cl * fr["s_wr_r_pron"])
    ang = s_shift * fr["phi_wr"]
    ca, sa = np.cos(ang), np.sin(ang)
    d_out = ca * d_sc - sa * r_sc
    r_out = sa * d_sc + ca * r_sc
    return d_out, r_out


def _map_arm_1a(
    pts: np.ndarray,
    fr: Mapping[str, Any],
    is_girdle: bool = False,
    *,
    stationary_ulna: bool = False,
    distal_registration: bool = True,
) -> np.ndarray:
    """Map BP3D arm points into SOMA pose, pronating the radius about a stationary ulna."""
    if is_girdle:
        r_sh = Rotation.from_rotvec(np.array([0.0, np.deg2rad(-25.0 * fr["sign"]), 0.0])).as_matrix()
        return fr["s_s"] + (pts - fr["s_bp_env"]) @ r_sh.T
    loc_ua = (pts - fr["s_bp_env"]) @ fr["b_ua_bp"]
    s_ua = np.clip(loc_ua[:, 0] / fr["l_ua_bp"], 0.0, 1.0)
    sd_ua = (1.0 - s_ua) * fr["s_sh_d"] + s_ua * fr["s_el_d"]
    sr_ua = (1.0 - s_ua) * fr["s_sh_r"] + s_ua * fr["s_el_r"]
    pts_ua = fr["s_s"] + np.column_stack([loc_ua[:, 0] * fr["scale_ua"], loc_ua[:, 1] * sd_ua, loc_ua[:, 2] * sr_ua]) @ fr["b_ua_s"].T

    loc_fa = (pts - fr["e_bp_env"]) @ fr["b_fa_bp"]
    s_fa = loc_fa[:, 0] / fr["l_fa_bp"]
    s_cl = np.clip(s_fa, 0.0, 1.0)
    if distal_registration:
        d_out, r_out = _pronate_about_ulna(loc_fa, s_cl, fr, stationary_ulna)
    else:
        # Shoulder and elbow sites retain their envelope-centered reference frame.
        th = np.deg2rad(90.0 * s_cl)
        c, sn = np.cos(th), np.sin(th)
        d_sc = loc_fa[:, 1] * ((1.0 - s_cl) * fr["s_el_d"] + s_cl * fr["s_wr_d"])
        r_sc = loc_fa[:, 2] * ((1.0 - s_cl) * fr["s_el_r"] + s_cl * fr["s_wr_r"])
        d_out, r_out = c * d_sc - sn * r_sc, sn * d_sc + c * r_sc

    u_fa = np.where(s_fa <= 1.0, loc_fa[:, 0] * fr["scale_fa"], fr["l_fa_s"] + (loc_fa[:, 0] - fr["l_fa_bp"]))
    pts_fa = fr["e_s"] + np.column_stack([u_fa, d_out, r_out]) @ fr["b_fa_s"].T

    w = np.clip((s_fa + 0.08) / 0.12, 0.0, 1.0)
    w = w * w * (3.0 - 2.0 * w)
    return (1.0 - w[:, None]) * pts_ua + w[:, None] * pts_fa


def _articulate_digit_chain(
    dname: str,
    chain: tuple[str, ...],
    bones_1a: Mapping[str, TriMesh],
    soma_lm: Mapping[str, np.ndarray],
    dist_dir: np.ndarray,
) -> tuple[dict[str, TriMesh], dict[str, np.ndarray], list[np.ndarray], list[tuple]]:
    mc_name = chain[0]
    mc_p, mc_d = bone_endpoints_along(bones_1a[mc_name], dist_dir)
    target_mcp = soma_lm[f"{dname}_mcp_center"]
    mc_p_dst = mc_p.copy()
    if dname == "thumb":
        mc_p_dst[2] = 0.55 * mc_p[2] + 0.45 * target_mcp[2]
    vec_bp, vec_tg = mc_d - mc_p, target_mcp - mc_p_dst
    r_mc = rot_from_to(vec_bp, vec_tg)
    sc_mc = float(np.clip(np.linalg.norm(vec_tg) / max(float(np.linalg.norm(vec_bp)), 1e-6), 0.78, 1.25))
    v_rot = (bones_1a[mc_name].vertices - mc_p) @ r_mc.T
    ax_tg = vec_tg / max(float(np.linalg.norm(vec_tg)), 1e-6)
    proj = (v_rot @ ax_tg)[:, None] * ax_tg[None, :]
    out_bones: dict[str, TriMesh] = {mc_name: bones_1a[mc_name].copy_with_vertices(mc_p_dst + sc_mc * proj + np.sqrt(sc_mc) * (v_rot - proj))}
    mc_head = mc_p_dst + sc_mc * ((mc_d - mc_p) @ r_mc.T)
    jc: dict[str, np.ndarray] = {f"{dname}_mcp": mc_head.copy()}
    centers = [(1.0 - f) * mc_p + f * mc_d for f in (0.25, 0.6, 0.9)]
    xforms: list[tuple] = [(mc_p, r_mc, sc_mc, mc_p_dst)] * 3

    ph_ends = [bone_endpoints_along(bones_1a[b], dist_dir) for b in chain[1:]]
    l_ph_bp = sum(float(np.linalg.norm(p2 - p1)) for p1, p2 in ph_ends)
    dir_r = soma_lm[f"{dname}_tip"] - mc_head
    dir_r /= max(float(np.linalg.norm(dir_r)), 1e-6)
    target_tip = soma_lm[f"{dname}_tip"] - 3.5 * dir_r
    l_ph_tg = float(np.linalg.norm(target_tip - mc_head))
    sc_ph = float(np.clip(l_ph_tg / max(l_ph_bp, 1e-6), 0.75, 1.25))
    tdir = (target_tip - mc_head) / max(l_ph_tg, 1e-6)
    cur = mc_head.copy()
    for idx_ph, (bname, (p_prox, p_dist)) in enumerate(zip(chain[1:], ph_ends, strict=True)):
        r_ph = rot_from_to(p_dist - p_prox, tdir)
        vr = (bones_1a[bname].vertices - p_prox) @ r_ph.T
        pr = (vr @ tdir)[:, None] * tdir[None, :]
        out_bones[bname] = bones_1a[bname].copy_with_vertices(cur + sc_ph * pr + min(sc_ph, 0.90) * (vr - pr))
        for f in (0.15, 0.5, 0.85):
            centers.append((1.0 - f) * p_prox + f * p_dist)
            xforms.append((p_prox, r_ph, sc_ph, cur.copy()))
        cur = cur + sc_ph * ((p_dist - p_prox) @ r_ph.T)
        jlabel = ("ip" if idx_ph == 0 else "tip") if dname == "thumb" else ("pip", "dip", "tip")[idx_ph]
        jc[f"{dname}_{jlabel}"] = cur.copy()
    return out_bones, jc, centers, xforms


def _lbs_warp(
    pts_1a: np.ndarray,
    sign: float,
    x_wrist: float,
    seg_tree: cKDTree,
    seg_xforms: list[tuple],
) -> np.ndarray:
    out = pts_1a.copy()
    distal_idx = np.flatnonzero(pts_1a[:, 0] * sign > x_wrist - 15.0)
    if not len(distal_idx):
        return out
    q = pts_1a[distal_idx]
    dists, inds = seg_tree.query(q, k=6)
    w = np.exp(-0.5 * (dists / 10.0) ** 2) + 1e-12
    w /= w.sum(axis=1, keepdims=True)
    res = np.zeros_like(q)
    for j in range(6):
        col_idx = inds[:, j]
        col_w = w[:, j : j + 1]
        for seg_id in np.unique(col_idx):
            sel = col_idx == seg_id
            p0_a, r_seg, sc_seg, p0_b = seg_xforms[int(seg_id)]
            res[sel] += col_w[sel] * (p0_b + ((q[sel] - p0_a) @ r_seg.T) * (0.5 + 0.5 * sc_seg))
    out[distal_idx] = res
    return out


def stage1_articulated_register(
    bones_raw: Mapping[str, TriMesh],
    muscles_raw: Mapping[str, TriMesh],
    veins_raw: TriMesh,
    soma_lm: Mapping[str, np.ndarray],
    soma_meta: Mapping[str, Any],
    *,
    distal_registration: bool = True,
) -> tuple[dict[str, TriMesh], dict[str, TriMesh], TriMesh, dict[str, Any]]:
    """Envelope-centered articulated pose using the selected site registration."""
    fr = _build_stage1_frames(bones_raw, muscles_raw, veins_raw, soma_lm, soma_meta, distal_registration=distal_registration)
    map_arm = partial(_map_arm_1a, fr=fr, distal_registration=distal_registration)
    sign = fr["sign"]
    bones_1a = {
        k: m.copy_with_vertices(
            map_arm(
                m.vertices,
                is_girdle=(k in ("clavicle", "scapula")),
                stationary_ulna=(k in ("ulna", "humerus")),
            )
        )
        for k, m in bones_raw.items()
    }
    carp_v = np.vstack([bones_1a[c].vertices for c in CARPAL_NAMES])
    dz_carp = float(np.clip((float(soma_lm["wrist_dorsal"][2]) - 4.5) - float(np.percentile(carp_v[:, 2], 96)), -4.0, 10.0))

    def lift_wrist(pts: np.ndarray) -> np.ndarray:
        out = pts.copy()
        out[:, 2] += dz_carp * np.exp(-0.5 * ((pts[:, 0] * sign - (soma_meta["x_wrist"] + 12.0)) / 32.0) ** 2)
        return out

    bones_1a = {k: (m if k in ("clavicle", "scapula") else m.copy_with_vertices(lift_wrist(m.vertices))) for k, m in bones_1a.items()}
    bones_1b = dict(bones_1a)
    anchor_pts = np.vstack([bones_1a[k].vertices for k in ("humerus", "radius", "ulna", *CARPAL_NAMES)])
    seg_centers = list(anchor_pts[::35])
    seg_xforms: list[tuple] = [(p, np.eye(3), 1.0, p) for p in seg_centers]
    jc_1b: dict[str, np.ndarray] = {}
    dist_dir = np.array([sign, 0.0, 0.0])
    for dname, chain in DIGIT_CHAINS.items():
        d_bones, d_jc, d_c, d_x = _articulate_digit_chain(dname, chain, bones_1a, soma_lm, dist_dir)
        bones_1b.update(d_bones)
        jc_1b.update(d_jc)
        seg_centers.extend(d_c)
        seg_xforms.extend(d_x)
    seg_tree = cKDTree(np.asarray(seg_centers))

    def warp_soft(mesh: TriMesh, *, stationary_ulna: bool = False) -> TriMesh:
        v1 = lift_wrist(map_arm(mesh.vertices, stationary_ulna=stationary_ulna))
        return mesh.copy_with_vertices(_lbs_warp(v1, sign, float(soma_meta["x_wrist"]), seg_tree, seg_xforms))

    muscles_1b = {k: warp_soft(m, stationary_ulna=(k == "anconeus")) for k, m in muscles_raw.items()}
    veins_1b = warp_soft(veins_raw)
    scales = {
        "scale_ua": round(fr["scale_ua"], 4),
        "scale_fa": round(fr["scale_fa"], 4),
        "s_sh_d": round(fr["s_sh_d"], 4),
        "s_sh_r": round(fr["s_sh_r"], 4),
        "s_el_d": round(fr["s_el_d"], 4),
        "s_el_r": round(fr["s_el_r"], 4),
        "s_wr_d": round(fr["s_wr_d_pron" if distal_registration else "s_wr_d"], 4),
        "s_wr_r": round(fr["s_wr_r_pron" if distal_registration else "s_wr_r"], 4),
        "phi_wr_deg": round(float(np.rad2deg(fr.get("phi_wr", 0.0))), 2),
        "dz_carp_mm": round(dz_carp, 4),
    }
    return bones_1b, muscles_1b, veins_1b, {"scales": scales, "digit_joint_centers_1b": jc_1b}


def _env_cardinals(env_v: np.ndarray, sign: float, ax: float, theta_rad: float, half_w: float, pad: float) -> dict[str, np.ndarray]:
    sl = env_v[np.abs(env_v[:, 0] * sign - ax) < half_w]
    ctr = np.array([sign * ax, 0.5 * (sl[:, 1].min() + sl[:, 1].max()), 0.5 * (sl[:, 2].min() + sl[:, 2].max())])
    d_dors = np.array([0.0, np.cos(theta_rad), np.sin(theta_rad)])
    d_rad = np.array([0.0, -np.sin(theta_rad), np.cos(theta_rad)])
    out: dict[str, np.ndarray] = {}
    for nm, dv in (("dorsal", d_dors), ("volar", -d_dors), ("radial", d_rad), ("ulnar", -d_rad)):
        proj = (sl - ctr) @ dv
        out[nm] = sl[proj >= np.percentile(proj, 95)].mean(axis=0) + pad * dv
    return out


def extract_bp3d_rule_landmarks(
    bones_1b: Mapping[str, TriMesh],
    muscles_1b: Mapping[str, TriMesh],
    veins_1b: TriMesh,
    soma_meta: Mapping[str, Any],
    s1_meta: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Rule-based BP3D landmarks after Stage 1 (matching SOMA landmark definitions)."""
    sign = float(soma_meta["sign"])
    all_bones_v = np.vstack([m.vertices for k, m in bones_1b.items() if k not in ("clavicle", "scapula")])
    env_v = np.vstack([all_bones_v, *[m.vertices for m in muscles_1b.values()], veins_1b.vertices])
    x_sh, x_el, x_wr = float(soma_meta["x_shoulder"]), float(soma_meta["x_elbow"]), float(soma_meta["x_wrist"])
    lm: dict[str, np.ndarray] = {}
    sh_c = _env_cardinals(env_v, sign, x_sh, 0.0, 16.0, 3.5)
    lm.update({"shoulder_top": sh_c["radial"], "axilla": sh_c["ulnar"], "shoulder_back": sh_c["dorsal"], "shoulder_front": sh_c["volar"]})
    for tag, s in (("ua33", 0.33), ("ua50", 0.50), ("ua67", 0.67)):
        sc = _env_cardinals(env_v, sign, x_sh + s * (x_el - x_sh), 0.0, 14.0, 3.0)
        lm.update({f"{tag}_back": sc["dorsal"], f"{tag}_front": sc["volar"], f"{tag}_outer": sc["radial"], f"{tag}_inner": sc["ulnar"]})
    _extract_bp3d_elbow_forearm_wrist(bones_1b, env_v, sign, x_el, x_wr, lm)
    _extract_bp3d_hand_digits(bones_1b, env_v, sign, x_wr, s1_meta["digit_joint_centers_1b"], lm)
    return lm


def _olecranon_vertices(ulna: np.ndarray, sign: float, x_elbow: float) -> np.ndarray:
    """Vertices defining the dorsal proximal ulna landmark in the articulated atlas."""
    proximal = ulna[:, 0] * sign < x_elbow + 35.0
    return proximal & (ulna[:, 1] >= np.percentile(ulna[proximal, 1], 92))


def _extract_bp3d_elbow_forearm_wrist(
    bones_1b: Mapping[str, TriMesh],
    env_v: np.ndarray,
    sign: float,
    x_el: float,
    x_wr: float,
    lm: dict[str, np.ndarray],
) -> None:
    ulna_v, hum_v, rad_v = bones_1b["ulna"].vertices, bones_1b["humerus"].vertices, bones_1b["radius"].vertices
    hum_dist = hum_v[hum_v[:, 0] * sign > x_el - 35.0]
    olecranon = ulna_v[_olecranon_vertices(ulna_v, sign, x_el)]
    el_env = env_v[np.abs(env_v[:, 0] * sign - x_el) < 15.0]
    lm["olecranon"] = olecranon.mean(axis=0) + np.array([0.0, 3.5, 0.0])
    lm["elbow_ditch"] = el_env[el_env[:, 1] <= np.percentile(el_env[:, 1], 4)].mean(axis=0) + np.array([0.0, -2.5, 0.0])
    lm["lat_epicondyle"] = hum_dist[hum_dist[:, 2] >= np.percentile(hum_dist[:, 2], 95)].mean(axis=0) + np.array([0.0, 0.0, 3.5])
    lm["med_epicondyle"] = hum_dist[hum_dist[:, 2] <= np.percentile(hum_dist[:, 2], 5)].mean(axis=0) + np.array([0.0, 0.0, -3.5])
    for tag, s in (("fa25", 0.25), ("fa50", 0.50), ("fa75", 0.75)):
        sc = _env_cardinals(env_v, sign, x_el + s * (x_wr - x_el), np.deg2rad(90.0 * s), 10.0, 2.5)
        for dn in ("dorsal", "volar", "radial", "ulnar"):
            lm[f"{tag}_{dn}"] = sc[dn]
    rad_dist = rad_v[rad_v[:, 0] * sign > x_wr - 18.0]
    uln_dist = ulna_v[ulna_v[:, 0] * sign > x_wr - 18.0]
    lm["radial_styloid"] = rad_dist[rad_dist[:, 1] <= np.percentile(rad_dist[:, 1], 8)].mean(axis=0) + np.array([0.0, -3.0, 0.0])
    lm["ulnar_styloid"] = uln_dist[uln_dist[:, 1] >= np.percentile(uln_dist[:, 1], 92)].mean(axis=0) + np.array([0.0, 3.0, 0.0])
    carp_dist = np.vstack([bones_1b[c].vertices for c in CARPAL_NAMES] + [rad_dist, uln_dist])
    carp_wr = carp_dist[np.abs(carp_dist[:, 0] * sign - x_wr) < 14.0]
    wr_env = env_v[np.abs(env_v[:, 0] * sign - x_wr) < 12.0]
    lm["wrist_dorsal"] = np.array([sign * x_wr, float(carp_wr[:, 1].mean()), float(np.percentile(carp_wr[:, 2], 96)) + 3.8])
    lm["wrist_volar"] = wr_env[wr_env[:, 2] <= np.percentile(wr_env[:, 2], 4)].mean(axis=0) + np.array([0.0, 0.0, -3.0])


def _extract_bp3d_hand_digits(
    bones_1b: Mapping[str, TriMesh],
    env_v: np.ndarray,
    sign: float,
    x_wr: float,
    jc: Mapping[str, np.ndarray],
    lm: dict[str, np.ndarray],
) -> None:
    for dname, chain in DIGIT_CHAINS.items():
        mc_v = bones_1b[chain[0]].vertices
        mc_dist = mc_v[mc_v[:, 0] * sign >= np.percentile(mc_v[:, 0] * sign, 82)]
        lm[f"{dname}_mcp_center"] = jc[f"{dname}_mcp"]
        lm[f"{dname}_mcp_dorsal"] = np.array([float(mc_dist[:, 0].mean()), float(mc_dist[:, 1].mean()), float(np.percentile(mc_dist[:, 2], 95)) + 2.2])
        if dname == "thumb":
            lm["thumb_ip_center"] = jc["thumb_ip"]
        else:
            lm[f"{dname}_pip_center"] = jc[f"{dname}_pip"]
            lm[f"{dname}_dip_center"] = jc[f"{dname}_dip"]
        dp_v = bones_1b[chain[-1]].vertices
        dp_tip = dp_v[dp_v[:, 0] * sign >= np.percentile(dp_v[:, 0] * sign, 92)].mean(axis=0)
        lm[f"{dname}_tip"] = dp_tip + np.array([3.5 * sign, 0.0, 0.0])
    x_mh = 0.5 * (x_wr + float(lm["middle_mcp_center"][0] * sign))
    mc25_v = np.vstack([bones_1b[f"mc{i}"].vertices for i in range(2, 6)])
    mh_env = env_v[(np.abs(env_v[:, 0] * sign - x_mh) < 8.0) & (env_v[:, 1] > mc25_v[:, 1].min() - 6.0)]
    lm["midhand_dorsal"] = np.array([sign * x_mh, float(mc25_v[:, 1].mean()), float(np.percentile(mh_env[:, 2], 96)) + 2.0])
    lm["midhand_palm"] = np.array([sign * x_mh, float(mc25_v[:, 1].mean()), float(np.percentile(mh_env[:, 2], 4)) - 3.0])
    mh_all = env_v[np.abs(env_v[:, 0] * sign - x_mh) < 8.0]
    lm["midhand_ulnar"] = mh_all[mh_all[:, 1] >= np.percentile(mh_all[:, 1], 96)].mean(axis=0) + np.array([0.0, 2.5, 0.0])
    lm["midhand_radial"] = mh_all[mh_all[:, 1] <= np.percentile(mh_all[:, 1], 4)].mean(axis=0) + np.array([0.0, -2.5, 0.0])


def contain_bone_inside_skin(
    bone_mesh: TriMesh,
    skin_tree: cKDTree,
    skin_pts: np.ndarray,
    skin_normals: np.ndarray,
    min_clearance_mm: float = 1.5,
    max_passes: int = 2,
) -> tuple[TriMesh, dict[str, Any]]:
    """Push any bone vertex shallower than ``min_clearance_mm`` smoothly inward."""
    v = bone_mesh.vertices.copy()
    _, idx_surf = skin_tree.query(v)
    inward_depth = -np.einsum("ij,ij->i", v - skin_pts[idx_surf], skin_normals[idx_surf])
    outside_before = int((inward_depth < 0.0).sum())
    shallow_before = int((inward_depth < min_clearance_mm).sum())
    max_prot_before = float(max(0.0, (-inward_depth).max()))
    if shallow_before > 0:
        need = np.maximum(0.0, min_clearance_mm - inward_depth)
        raw_shift = (-need[:, None]) * skin_normals[idx_surf]
        d_nb, i_nb = cKDTree(v).query(v, k=min(24, len(v)))
        w = np.exp(-0.5 * (d_nb / 5.0) ** 2)
        w /= w.sum(axis=1, keepdims=True)
        v_new = v + np.einsum("ij,ijk->ik", w, raw_shift[i_nb])
        for _ in range(max_passes):
            _, idx2 = skin_tree.query(v_new)
            inward2 = -np.einsum("ij,ij->i", v_new - skin_pts[idx2], skin_normals[idx2])
            if (inward2 >= min_clearance_mm).all():
                break
            v_new = v_new + (-np.maximum(0.0, min_clearance_mm - inward2)[:, None]) * skin_normals[idx2]
    else:
        v_new = v
    _, idx_after = skin_tree.query(v_new)
    inward_after = -np.einsum("ij,ij->i", v_new - skin_pts[idx_after], skin_normals[idx_after])
    return bone_mesh.copy_with_vertices(v_new), {
        "n_verts": len(v),
        "outside_before": outside_before,
        "outside_after": int((inward_after < 0.0).sum()),
        "max_prot_before_mm": round(max_prot_before, 2),
        "min_depth_after_mm": round(float(inward_after.min()), 2),
    }


def _soft_tissue_zone_mask(
    verts: np.ndarray,
    surf_normals: np.ndarray,
    *,
    full_mesh: bool,
    x_min_abs: float | None,
    sign: float,
    ny_thresh: float,
) -> np.ndarray:
    mask = np.ones(len(verts), dtype=bool)
    if not full_mesh:
        mask &= surf_normals[:, 1] > ny_thresh
    if x_min_abs is not None:
        mask &= (verts[:, 0] * sign) >= x_min_abs
    return mask


def contain_soft_tissue_inside_skin(
    mesh: TriMesh,
    skin_tree: cKDTree,
    skin_pts: np.ndarray,
    skin_normals: np.ndarray,
    *,
    min_clearance_mm: float = 1.0,
    full_mesh: bool = False,
    x_min_abs: float | None = None,
    sign: float = 1.0,
    ny_thresh: float = 0.25,
    max_passes: int = 2,
) -> tuple[TriMesh, dict[str, Any]]:
    """Push protruding anconeus or posterior forearm/hand soft tissue inside SOMA skin."""
    v = mesh.vertices.copy()
    _, idx_surf = skin_tree.query(v)
    inward = -np.einsum("ij,ij->i", v - skin_pts[idx_surf], skin_normals[idx_surf])
    # Fix membership before smoothing can carry a vertex across the zone boundary.
    mask = _soft_tissue_zone_mask(v, skin_normals[idx_surf], full_mesh=full_mesh, x_min_abs=x_min_abs, sign=sign, ny_thresh=ny_thresh)
    outside_before = int((mask & (inward < 0.0)).sum())
    max_prot_before = float(max(0.0, (-inward[mask]).max())) if mask.any() else 0.0
    shallow = mask & (inward < min_clearance_mm)
    v_new = v
    if shallow.any():
        need = np.where(shallow, np.maximum(0.0, min_clearance_mm - inward), 0.0)
        raw_shift = (-need[:, None]) * skin_normals[idx_surf]
        d_nb, i_nb = cKDTree(v).query(v, k=np.arange(1, min(24, len(v)) + 1))
        w = np.exp(-0.5 * (d_nb / 5.0) ** 2)
        w /= w.sum(axis=1, keepdims=True)
        smooth_shift = np.einsum("ij,ijk->ik", w, raw_shift[i_nb])
        if x_min_abs is not None:
            ramp = np.clip(((v[:, 0] * sign) - (x_min_abs - 10.0)) / 10.0, 0.0, 1.0)
            smooth_shift *= ramp[:, None]
        v_new = v + smooth_shift
        for _ in range(max_passes):
            _, idx2 = skin_tree.query(v_new)
            inward2 = -np.einsum("ij,ij->i", v_new - skin_pts[idx2], skin_normals[idx2])
            if (inward2[mask] >= min_clearance_mm).all():
                break
            push = np.where(mask, np.maximum(0.0, min_clearance_mm - inward2), 0.0)
            v_new = v_new + (-push[:, None]) * skin_normals[idx2]
    _, idx_after = skin_tree.query(v_new)
    inward_after = -np.einsum("ij,ij->i", v_new - skin_pts[idx_after], skin_normals[idx_after])
    min_after = float(inward_after[mask].min()) if mask.any() else 0.0
    return mesh.copy_with_vertices(v_new), {
        "n_verts": len(v),
        "outside_before": outside_before,
        "outside_after": int((mask & (inward_after < 0.0)).sum()),
        "max_prot_before_mm": round(max_prot_before, 2),
        "min_depth_after_mm": round(min_after, 2),
    }


def _coarsen(points: np.ndarray, width: float) -> np.ndarray:
    """Return the first point in each occupied voxel, in voxel order."""
    cells = np.rint(points / width).astype(np.int64)
    cells -= cells.min(axis=0)
    keys = np.ravel_multi_index(cells.T, cells.max(axis=0) + 1)
    return np.unique(keys, return_index=True)[1]


def _support(
    points: np.ndarray, anchors: cKDTree, radius: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pairs = cKDTree(points).sparse_distance_matrix(anchors, radius, output_type="ndarray")
    t = pairs["v"] / radius
    # Compact C2 Wendland kernel.
    return pairs["i"], pairs["j"], (1.0 - t) ** 4 * (1.0 + 4.0 * t)


def _displacement(
    points: np.ndarray,
    violations: np.ndarray,
    outward: np.ndarray,
    need: np.ndarray,
    bone_points: np.ndarray,
    radius: float,
) -> np.ndarray:
    """Smooth velocity field with stationary bone anchors in the same local fit."""
    # Keep the largest deficit in each voxel so fine tessellations and
    # duplicate vertices cannot win by weight alone.
    width = 0.2 * radius
    order = np.argsort(-need, kind="stable")
    keep = order[_coarsen(violations[order], width)]
    active = cKDTree(violations[keep])
    shift = -outward[keep] * np.minimum(need[keep], radius / 8.0)[:, None]
    # Fit nearby stationary bone samples with higher weight than skin targets.
    # This protects narrow joints from the motion of distant outer tissue.
    bones = cKDTree(bone_points[_coarsen(bone_points, width)])
    delta = np.zeros_like(points)
    for start in range(0, len(points), 8192):
        chunk = slice(start, start + 8192)
        dest = points[chunk]
        rows, anchors, weights = _support(dest, active, radius)
        if not len(rows):
            continue
        total = np.bincount(rows, weights, minlength=len(dest))
        near = total > 0
        fixed_rows, _, fixed = _support(dest[near], bones, 0.7 * radius)
        total[near] += 12.0 * np.bincount(fixed_rows, fixed, minlength=near.sum())
        for axis in range(3):
            num = np.bincount(rows, weights * shift[anchors, axis], minlength=len(dest))
            delta[chunk, axis] = num / (total + 0.1)
    return delta


def _warp_distal(
    points: np.ndarray,
    clearance: np.ndarray,
    signed_x: np.ndarray,
    cutoff: float,
    skin: SkinDistance,
    bone_points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """One deformation for adjacent tendons, vein, muscle and attachment points."""
    moved = points.copy()
    zone = signed_x >= cutoff
    # The original distal cohort stays fixed for all checks. Extend only the
    # displacement through a smooth collar in the unused upper-arm frame.
    ramp = np.clip((signed_x - cutoff + 40.0) / 40.0, 0.0, 1.0)
    ramp = ramp**2 * (3.0 - 2.0 * ramp)
    before = np.full(len(points), np.inf)
    outward = np.zeros_like(points)
    before[zone], outward[zone] = skin.query(points[zone])
    lower = before.copy()
    fixed = cKDTree(bone_points)
    # Numerical support scales from broad forearm displacements to local
    # finger corrections. No validation landmark contributes to the field.
    for step, radius in enumerate(np.geomspace(48.0, 1.25, 24)):
        near = zone & (lower < clearance - 0.01)
        if step:
            lower[near], outward[near] = skin.query(moved[near])
        active = near & (lower < clearance - 0.01)
        if not active.any():
            break
        need = clearance[active] - lower[active]
        velocity = _displacement(moved, moved[active], outward[active], need, bone_points, radius)
        affected = np.flatnonzero((velocity != 0).any(axis=1))
        distance = fixed.query(moved[affected])[0]
        # Also taper to zero beside bone samples. A smooth fit alone can
        # still drive a tendon or vessel through the neighboring cortex.
        gate = np.clip((distance - 0.9) / max(1.5, 0.15 * radius), 0.0, 1.0)
        velocity[affected] *= (gate**2 * (3.0 - 2.0 * gate))[:, None]
        velocity *= ramp[:, None]
        moved += velocity
        # A signed distance can decrease at most by the length of this step.
        lower -= np.linalg.norm(velocity, axis=1)
    # Resolve remaining shallow vertices against the actual nearest feature.
    check = zone & (lower < 0.35)
    depth, direction = skin.query(moved[check])
    moved[check] -= np.maximum(0.35 - depth, 0.0)[:, None] * direction
    return moved, before


def _area_step(
    vertices: np.ndarray, faces: np.ndarray, ref_normal: np.ndarray, area: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Linearized lower bound on each facet's area in its original tangent plane."""
    tri = vertices[faces]
    projected = np.sum(ref_normal * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    deficit = 0.25 * area - projected
    rows = (deficit > 1e-6) & (area > 1e-8)
    tri = tri[rows]
    grad = np.cross(tri[:, [1, 2, 0]] - tri[:, [2, 0, 1]], ref_normal[rows, None])
    scale = deficit[rows] / np.maximum((grad**2).sum(axis=(1, 2)), 1e-10)
    return faces[rows].reshape(-1), (scale[:, None, None] * grad).reshape(-1, 3)


def _edge_step(
    vertices: np.ndarray, edges: np.ndarray, depth: np.ndarray, skin: SkinDistance
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce skin excursions between vertices on long donor triangles."""
    start, end = vertices[edges].transpose(1, 0, 2)
    # If the edge meets skin, the nearest endpoint distances must sum to
    # at most its length. Also check edges with little remaining clearance.
    risk = depth[edges].sum(axis=1) <= np.linalg.norm(end - start, axis=1) + 0.25
    targets = edges[risk]
    weights = np.array([[0.75, 0.25], [0.5, 0.5], [0.25, 0.75]])
    probes = weights @ vertices[targets]
    d, n = skin.query(probes.reshape(-1, 3))
    active = np.flatnonzero(d < 0.1)
    w = weights[active % 3]
    scale = (0.12 - d[active]) / np.sum(w**2, axis=1)
    shift = -n[active, None] * w[:, :, None] * scale[:, None, None]
    return targets[active // 3].reshape(-1), shift.reshape(-1, 3)


def _project_soft_facets(
    reference: np.ndarray, positions: np.ndarray, faces: np.ndarray, skin: SkinDistance, skeleton: cKDTree
) -> np.ndarray:
    """Regularize severe local distortion without changing topology.

    Average linearized constraint projections, as in position-based dynamics
    (Müller et al., 2006). Penalize projected areas below a quarter of the
    pre-correction value and test edge quarter points for skin crossings.
    This is bounded mesh regularization, not a mechanical simulation.
    """
    # Shared donor coordinates must stay coincident across mesh boundaries.
    _, ids, inv = np.unique(reference, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    faces = inv[faces]
    tri = reference[ids][faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(normal, axis=1)
    normal /= np.maximum(1e-10, area[:, None])
    pairs = np.stack((faces, np.roll(faces, -1, axis=1)), axis=2).reshape(-1, 2)
    edges = np.unique(np.sort(pairs, axis=1), axis=0)
    original = positions[ids]
    vertices = original.copy()
    depth = np.full(len(vertices), np.inf)
    used = np.unique(faces)
    depth[used] = skin.query(vertices[used])[0]
    bounds = np.full(len(vertices), np.nan)
    touched = np.ones(len(vertices), dtype=bool)
    for _ in range(16):
        i, di = _area_step(vertices, faces, normal, area)
        j, dj = _edge_step(vertices, edges[touched[edges].any(axis=1)], depth, skin)
        idx = np.r_[i, j]
        if not len(idx):
            break
        delta = np.vstack([di, dj])
        node, row, count = np.unique(idx, return_inverse=True, return_counts=True)
        shift = np.column_stack([np.bincount(row, d) for d in delta.T]) / count[:, None]
        # Freeze the neighborhood of existing bone contacts. Limit the
        # additional adjustment to 0.75 mm before restoring the interior margin.
        check = node[np.isnan(bounds[node])]
        bounds[check] = np.clip(skeleton.query(original[check])[0] - 0.55, 0.0, 0.75)
        u = vertices[node] + shift - original[node]
        frac = bounds[node] / np.maximum(np.linalg.norm(u, axis=1), 1e-10)
        moved = original[node] + np.minimum(1.0, frac)[:, None] * u
        depth[node], n = skin.query(moved)
        vertices[node] = moved - n * np.maximum(0.15 - depth[node], 0.0)[:, None]
        depth[node] = skin.query(vertices[node])[0]
        touched[:] = False
        touched[node] = True
    return vertices[inv]


def _facet_summary(original: np.ndarray, corrected: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    """Surface distortion against the registered pre-correction donor."""
    before, after = original[faces], corrected[faces]
    n0 = np.cross(before[:, 1] - before[:, 0], before[:, 2] - before[:, 0])
    n1 = np.cross(after[:, 1] - after[:, 0], after[:, 2] - after[:, 0])
    a0, a1 = np.linalg.norm(n0, axis=1), np.linalg.norm(n1, axis=1)
    valid = a0 > 1e-10
    if not valid.any():
        return {"triangles": len(faces), "nondegenerate": 0}
    ratio = a1[valid] / a0[valid]
    return {
        "triangles": len(faces),
        "nondegenerate": int(valid.sum()),
        "area_ratio_p05_median_p95": np.percentile(ratio, [5, 50, 95]).round(4).tolist(),
        "total_area_ratio": round(float(a1.sum() / a0.sum()), 4),
        "normal_turn_over_90_deg": int(((n0 * n1).sum(axis=1) < 0.0).sum()),
    }


def _correction_summary(before: np.ndarray, after: np.ndarray, shift: np.ndarray) -> dict[str, Any]:
    return {
        "checked_vertices": len(before),
        "outside_before": int((before < 0.0).sum()),
        "outside_after": int((after < 0.0).sum()),
        "max_prot_before_mm": round(float(-before.min(initial=0.0)), 3),
        "min_depth_after_mm": round(float(after.min()), 3),
        "p95_shift_mm": round(float(np.percentile(shift, 95)), 3),
        "max_shift_mm": round(float(shift.max()), 3),
    }


def _contain_distal_soft_tissue(
    muscles_tps: Mapping[str, TriMesh],
    veins_tps: TriMesh,
    skin: TriMesh,
    bones: Mapping[str, TriMesh],
    *,
    x_elbow: float,
    sign: float,
) -> tuple[dict[str, TriMesh], TriMesh, dict[str, Any]]:
    """Register all distal soft tissues against the skin, preserving donor connectivity."""
    groups = dict(muscles_tps, veins=veins_tps)
    points = np.vstack([mesh.vertices for mesh in groups.values()])
    labels = np.repeat(list(groups), [len(mesh.vertices) for mesh in groups.values()])
    x, cutoff = points[:, 0] * sign, x_elbow - 15.0
    active = x >= cutoff - 40.0
    distal = x[active] >= cutoff
    # Numerical interior targets in millimetres. These are neither measurements
    # of tissue thickness nor hard constraints on inter-tissue distances.
    clearance = np.where(labels[active] == "veins", 0.5, 1.0)
    skeleton = concat_meshes([mesh for name, mesh in bones.items() if name not in ("clavicle", "scapula")])
    samples, _ = sample_surface_points(skeleton, 180_000, seed=42)
    bone_points = np.vstack([skeleton.vertices, samples])
    index = SkinDistance(skin)
    moved, before = _warp_distal(points[active], clearance, x[active], cutoff, index, bone_points)
    original = concat_meshes(list(groups.values()))
    faces = original.faces[(x[original.faces] >= cutoff).all(axis=1)]
    points[active] = moved
    points = _project_soft_facets(original.vertices, points, faces, index, cKDTree(bone_points))
    moved = points[active]
    shift = np.linalg.norm(moved[distal] - original.vertices[x >= cutoff], axis=1)
    after, _ = index.query(moved[distal])
    stats: dict[str, Any] = {
        "scope": "Original distal vertices from 15 mm proximal to the elbow through all digits",
        "distal_soft_tissue_outside_before": int((before[distal] < 0.0).sum()),
        "distal_soft_tissue_outside_after": int((after < 0.0).sum()),
        "distal_vertices": int(distal.sum()),
        "below_target_after": int((after < clearance[distal] - 0.01).sum()),
        "facet_distortion_vs_tps": _facet_summary(
            original.vertices, points, original.faces[(x[original.faces] >= cutoff).any(axis=1)]
        ),
        "checks": "Vertex distances only. Facets may cross skin or bone between vertices.",
    }
    corrected = {}
    for name, mesh in groups.items():
        mask = labels == name
        corrected[name] = mesh.copy_with_vertices(points[mask])
        selected = mask[active][distal]
        if selected.any():
            stats[name] = _correction_summary(before[distal][selected], after[selected], shift[selected])
    vein = corrected.pop("veins")
    return corrected, vein, stats


def register_arm_side(
    side: str,
    soma_mesh_mm: TriMesh,
    bones_raw: Mapping[str, TriMesh],
    muscles_raw: Mapping[str, TriMesh],
    veins_raw: TriMesh,
    skin_tree: cKDTree,
    skin_pts: np.ndarray,
    skin_normals: np.ndarray,
    *,
    distal_registration: bool = True,
) -> ArmRegistrationResult:
    """Run Stage 1 + piecewise Stage 2 TPS + Stage 3 bone & distal soft-tissue containment."""
    soma_lm, soma_meta = extract_soma_rule_landmarks(soma_mesh_mm, side)
    bones_1b, muscles_1b, veins_1b, s1_meta = stage1_articulated_register(
        bones_raw, muscles_raw, veins_raw, soma_lm, soma_meta, distal_registration=distal_registration,
    )
    bp_lm = extract_bp3d_rule_landmarks(bones_1b, muscles_1b, veins_1b, soma_meta, s1_meta)
    sign = float(soma_meta["sign"])
    x_el = float(soma_meta["x_elbow"])
    tps_u = RBFInterpolator(
        np.array([bp_lm[k] for k in FIT_UPPER]),
        np.array([soma_lm[k] - bp_lm[k] for k in FIT_UPPER]),
        kernel="thin_plate_spline",
        smoothing=TPS_SMOOTHING_UPPER,
    )
    tps_d = RBFInterpolator(
        np.array([bp_lm[k] for k in FIT_DISTAL]),
        np.array([soma_lm[k] - bp_lm[k] for k in FIT_DISTAL]),
        kernel="thin_plate_spline",
        smoothing=TPS_SMOOTHING_DISTAL,
    )

    def tps_eval(pts: np.ndarray) -> np.ndarray:
        w_d = np.clip((pts[:, 0] * sign - (x_el - 20.0)) / 40.0, 0.0, 1.0)
        w_d = w_d * w_d * (3.0 - 2.0 * w_d)
        return (1.0 - w_d[:, None]) * tps_u(pts) + w_d[:, None] * tps_d(pts)

    fit_err = {k: round(float(np.linalg.norm((bp_lm[k] + tps_eval(bp_lm[k][None, :])[0]) - soma_lm[k])), 2) for k in FIT_LANDMARKS}
    ho_err = {k: round(float(np.linalg.norm((bp_lm[k] + tps_eval(bp_lm[k][None, :])[0]) - soma_lm[k])), 2) for k in HELDOUT_ALL}
    bones_tps, muscles_tps, veins_tps = _warp_arm_tps(bones_1b, muscles_1b, veins_1b, tps_eval, sign, float(soma_meta["x_axilla"]))
    bones_reg, containment = _contain_arm_bones(bones_tps, skin_tree, skin_pts, skin_normals)
    muscles_reg, veins_reg, soft_containment = muscles_tps, veins_tps, None
    if distal_registration:
        muscles_reg, veins_reg, soft_containment = _contain_distal_soft_tissue(
            muscles_tps, veins_tps, soma_mesh_mm, bones_reg, x_elbow=x_el, sign=sign,
        )
    # Carry the landmark triangles through the same warp and containment as the ulna.
    ulna = bones_1b["ulna"]
    patch_vertices = _olecranon_vertices(ulna.vertices, sign, x_el)
    patch_faces = np.flatnonzero(patch_vertices[ulna.faces].any(axis=1))
    return ArmRegistrationResult(
        olecranon_patch=submesh_by_faces(bones_reg["ulna"], patch_faces),
        soma_lm=soma_lm,
        soma_meta=soma_meta,
        bones_reg=bones_reg,
        muscles_reg=muscles_reg,
        veins_reg=veins_reg,
        fit_errors_mm=fit_err,
        heldout_errors_mm=ho_err,
        containment=containment,
        stage1_scales=s1_meta["scales"],
        soft_tissue_containment=soft_containment,
    )


def _warp_arm_tps(
    bones_1b: Mapping[str, TriMesh],
    muscles_1b: Mapping[str, TriMesh],
    veins_1b: TriMesh,
    tps_eval,
    sign: float,
    x_axilla: float,
) -> tuple[dict[str, TriMesh], dict[str, TriMesh], TriMesh]:
    bones_tps: dict[str, TriMesh] = {}
    for k, m in bones_1b.items():
        if k in ("clavicle", "scapula"):
            w = np.clip((m.vertices[:, 0] * sign - (x_axilla - 40.0)) / 60.0, 0.0, 1.0)
            bones_tps[k] = m.copy_with_vertices(m.vertices + w[:, None] * tps_eval(m.vertices))
        else:
            bones_tps[k] = m.copy_with_vertices(m.vertices + tps_eval(m.vertices))
    muscles_reg = {k: m.copy_with_vertices(m.vertices + tps_eval(m.vertices)) for k, m in muscles_1b.items()}
    veins_reg = veins_1b.copy_with_vertices(veins_1b.vertices + tps_eval(veins_1b.vertices))
    return bones_tps, muscles_reg, veins_reg


def _contain_arm_bones(
    bones_tps: Mapping[str, TriMesh],
    skin_tree: cKDTree,
    skin_pts: np.ndarray,
    skin_normals: np.ndarray,
) -> tuple[dict[str, TriMesh], dict[str, Any]]:
    bones_reg: dict[str, TriMesh] = {}
    tot_v = tot_out_b = tot_out_a = 0
    max_prot_b = 0.0
    for k, m in bones_tps.items():
        if k in ("clavicle", "scapula"):
            bones_reg[k] = m
            continue
        clr = 1.2 if k.startswith(("pp", "mp", "dp")) else 1.5
        mc, st = contain_bone_inside_skin(m, skin_tree, skin_pts, skin_normals, min_clearance_mm=clr)
        bones_reg[k] = mc
        tot_v += st["n_verts"]
        tot_out_b += st["outside_before"]
        tot_out_a += st["outside_after"]
        max_prot_b = max(max_prot_b, st["max_prot_before_mm"])
    return bones_reg, {
        "total_arm_bone_verts": tot_v,
        "verts_outside_skin_before": tot_out_b,
        "verts_outside_skin_before_pct": round(100.0 * tot_out_b / max(tot_v, 1), 2),
        "max_bone_protrusion_before_mm": round(max_prot_b, 2),
        "verts_outside_skin_after": tot_out_a,
        "verts_outside_skin_after_pct": round(100.0 * tot_out_a / max(tot_v, 1), 2),
    }
