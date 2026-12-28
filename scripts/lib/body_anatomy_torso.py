"""Rule-based torso (chest, ribs, upper/lower back) registration from BodyParts3D 4.0 to ``mhr-soma-v1``.

Pure NumPy/SciPy three-stage registration matching ``body_anatomy_reg.py``:
  1. Pose-invariant anatomical level detection (pelvis, waist, chest midline,
     neck base) and piecewise-linear Z + anisotropic XY alignment derived only
     from fit levels.
  2. Regularized 3D thin-plate spline evaluated on independent held-out torso
     landmarks across ``chest``, ``ribs``, ``upper_back``, and ``lower_back``.
  3. Smooth watertight bone containment inside sampled SOMA skin normals.

Anterior abdomen (``stomach``, ``navel``, ``obliques``, ``groin``), gluteal/hip
(``buttock``, ``hip``), and ``armpit`` are deliberately left unmapped because
BodyParts3D 4.0 omits ``rectus abdominis``, ``internal oblique``, ``transversus
abdominis``, and adipose meshes. ``latissimus dorsi`` is also absent from
BodyParts3D 4.0 and is documented in manifest provenance.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from body_anatomy_mesh import TriMesh, slice_z_all_pts, slice_z_loops
from body_anatomy_reg import contain_bone_inside_skin
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

TORSO_SITES: tuple[str, ...] = (
    "chest",
    "pec",
    "sternum",
    "underboob",
    "collarbone",
    "ribs",
    "traps",
    "upper_back",
    "shoulder_blade",
    "mid_back",
    "lower_back",
    "spine",
    "sacrum",
)

TORSO_SITE_TO_SEGMENT: dict[str, str] = {
    "chest": "chest",
    "pec": "chest",
    "sternum": "chest",
    "underboob": "chest",
    "collarbone": "chest",
    "ribs": "ribs",
    "traps": "upper_back",
    "upper_back": "upper_back",
    "shoulder_blade": "upper_back",
    "mid_back": "lower_back",
    "lower_back": "lower_back",
    "spine": "lower_back",
    "sacrum": "lower_back",
}

TORSO_BONE_IDS: dict[str, str] = {
    "manubrium": "FJ3290", "body_sternum": "FJ3178", "xiphoid": "FJ3153",
    "t1": "FJ3158", "t2": "FJ3160", "t3": "FJ3163", "t4": "FJ3166",
    "t5": "FJ3169", "t6": "FJ3171", "t7": "FJ3173", "t8": "FJ3174",
    "t9": "FJ3175", "t10": "FJ3154", "t11": "FJ3155", "t12": "FJ3156",
    "l1": "FJ3157", "l2": "FJ3159", "l3": "FJ3162", "l4": "FJ3165", "l5": "FJ3168",
    "sacrum": "FJ3393",
    "clavicle_l": "FJ3237", "clavicle_r": "FJ3362",
    "scapula_l": "FJ3279", "scapula_r": "FJ3384",
    "hip_l": "FJ3288", "hip_r": "FJ3152",
    "rib1_l": "FJ3228", "rib2_l": "FJ3229", "rib3_l": "FJ3230", "rib4_l": "FJ3231",
    "rib5_l": "FJ3232", "rib6_l": "FJ3233", "rib7_l": "FJ3234", "rib8_l": "FJ3235",
    "rib9_l": "FJ3236", "rib10_l": "FJ3225", "rib11_l": "FJ3226", "rib12_l": "FJ3227",
    "cc1_l": "FJ3239", "cc2_l": "FJ3242", "cc3_l": "FJ3245", "cc4_l": "FJ3248",
    "cc5_l": "FJ3251", "cc6_l": "FJ3254", "cc7_l": "FJ3255",
    "rib1_r": "FJ3334", "rib2_r": "FJ3336", "rib3_r": "FJ3338", "rib4_r": "FJ3340",
    "rib5_r": "FJ3342", "rib6_r": "FJ3344", "rib7_r": "FJ3346", "rib8_r": "FJ3347",
    "rib9_r": "FJ3348", "rib10_r": "FJ3330", "rib11_r": "FJ3331", "rib12_r": "FJ3332",
    "cc1_r": "FJ3333", "cc2_r": "FJ3335", "cc3_r": "FJ3337", "cc4_r": "FJ3339",
    "cc5_r": "FJ3341", "cc6_r": "FJ3343", "cc7_r": "FJ3345",
}

TORSO_MUSCLE_ELEMENTS_BASE: tuple[str, ...] = (
    "FJ1446", "FJ1447", "FJ1464",
    "FJ1456", "FJ1459", "FJ1460",
    "FJ1451", "FJ1454", "FJ1455",
    "FJ1452", "FJ1461",
    "FJ1520", "FJ1521", "FJ1554",
    "FJ1536", "FJ1537", "FJ1532",
    "FJ1500", "FJ1504", "FJ1506", "FJ1507", "FJ1508",
    "FJ1541", "FJ1542",
    "FJ1526", "FJ1527", "FJ1528",
    "FJ1535", "FJ1540", "FJ1544",
    "FJ1462", "FJ1463", "FJ1522", "FJ1525", "FJ1551",
    "FJ1418", "FJ1419", "FJ1420",
)
TORSO_MIDLINE_MUSCLE_IDS: tuple[str, ...] = ("FJ1448",)

TORSO_FIT_TAGS: tuple[str, ...] = ("pelvis", "waist", "ribs_lo", "chest_lo", "chest_hi", "collar")

TORSO_FIT_LANDMARKS: tuple[str, ...] = (
    "pelvis_ant_mid", "pelvis_post_mid", "pelvis_ant_l", "pelvis_ant_r",
    "pelvis_post_l", "pelvis_post_r", "pelvis_lat_l", "pelvis_lat_r",
    "waist_ant_mid", "waist_post_mid", "waist_ant_l", "waist_ant_r",
    "waist_post_l", "waist_post_r", "waist_lat_l", "waist_lat_r",
    "ribs_lo_ant_mid", "ribs_lo_post_mid", "ribs_lo_ant_l", "ribs_lo_ant_r",
    "ribs_lo_post_l", "ribs_lo_post_r", "ribs_lo_lat_l", "ribs_lo_lat_r",
    "chest_lo_ant_mid", "chest_lo_post_mid", "chest_lo_ant_l", "chest_lo_ant_r",
    "chest_lo_post_l", "chest_lo_post_r", "chest_lo_lat_l", "chest_lo_lat_r",
    "chest_hi_ant_mid", "chest_hi_post_mid", "chest_hi_ant_l", "chest_hi_ant_r",
    "chest_hi_post_l", "chest_hi_post_r",
    "collar_ant_mid", "collar_post_mid", "collar_ant_l", "collar_ant_r",
    "collar_post_l", "collar_post_r",
)

TORSO_HELDOUT_BY_SEGMENT: dict[str, tuple[str, ...]] = {
    "chest": ("chest_mid_ant_mid", "chest_mid_ant_l", "chest_mid_ant_r"),
    "ribs": ("ribs_mid_lat_l", "ribs_mid_lat_r", "ribs_mid_ant_l", "ribs_mid_ant_r"),
    "upper_back": ("chest_mid_post_mid", "chest_mid_post_l", "chest_mid_post_r"),
    "lower_back": (
        "ribs_mid_post_mid", "ribs_mid_post_l", "ribs_mid_post_r",
        "ab50_post_mid", "ab50_post_l", "ab50_post_r",
    ),
}

TORSO_HELDOUT_ALL: tuple[str, ...] = tuple(
    name for names in TORSO_HELDOUT_BY_SEGMENT.values() for name in names
)

TORSO_TPS_SMOOTHING = 1200.0


@dataclass(frozen=True)
class TorsoRegistrationResult:
    """Registered torso meshes, landmarks, held-out residuals, and containment stats."""

    soma_lm: dict[str, np.ndarray]
    soma_levels: dict[str, float]
    bones_reg: dict[str, TriMesh]
    muscles_reg: TriMesh
    fit_errors_mm: dict[str, float]
    heldout_errors_mm: dict[str, float]
    containment: dict[str, Any]
    stage1_scales: dict[str, float]


def outer_torso_loop(mesh: TriMesh, z0: float) -> dict | None:
    """Central outer torso Z-loop at ``z = z0`` (excluding hanging arms)."""
    loops = slice_z_loops(mesh, z0)
    cands = [lp for lp in loops if abs(lp["cx"]) < 45.0 and lp["dx"] > 150.0]
    return max(cands, key=lambda lp: lp["perim"]) if cands else None


def find_torso_levels(skin: TriMesh) -> dict[str, float]:
    """Find pelvis peak, waist minimum, pose-invariant chest midline, and neck base."""
    z_min_all = float(skin.vertices[:, 2].min())
    pel_zs = np.arange(z_min_all + 850.0, z_min_all + 1040.0, 6.0)
    pel_dy = [(outer_torso_loop(skin, float(z)) or {"dy": 0.0})["dy"] for z in pel_zs]
    z_pelvis = float(pel_zs[int(np.argmax(pel_dy))])

    w_zs = np.arange(z_pelvis + 80.0, z_pelvis + 240.0, 5.0)
    w_p = [
        lp["perim"] if ((lp := outer_torso_loop(skin, float(z))) and lp["dx"] < 360.0 and lp["dy"] > 180.0) else 1e9
        for z in w_zs
    ]
    z_waist = float(w_zs[int(np.argmin(w_p))])

    z_neck = z_waist + 380.0
    for z in np.arange(z_waist + 240.0, z_waist + 460.0, 4.0):
        lp = outer_torso_loop(skin, float(z))
        if lp is None or lp["dx"] < 230.0:
            z_neck = float(z - 4.0)
            break

    return {
        "z_pelvis": z_pelvis,
        "z_waist": z_waist,
        "z_chest": z_waist + 0.50 * (z_neck - z_waist),
        "z_neck": z_neck,
    }


def _y_at_x(pts: np.ndarray, x_target: float, z0: float, pct: float) -> np.ndarray:
    band = pts[np.abs(pts[:, 0] - x_target) < 16.0]
    if len(band) < 4:
        band = pts[np.argsort(np.abs(pts[:, 0] - x_target))[:8]]
    return np.array([x_target, float(np.percentile(band[:, 1], pct)), z0])


def torso_slice_landmarks(skin: TriMesh, z0: float, x_half_cap: float | None = None) -> dict[str, np.ndarray]:
    """Axis-locked torso contour points at ``z = z0`` (immune to hanging-arm loop splits)."""
    if x_half_cap is None:
        pts = outer_torso_loop(skin, z0)["pts"]
        xh = float(np.percentile(np.abs(pts[:, 0]), 98))
    else:
        pts = slice_z_all_pts(skin, z0)
        pts = pts[np.abs(pts[:, 0]) <= x_half_cap]
        xh = float(min(x_half_cap, float(np.percentile(np.abs(pts[:, 0]), 98))))

    ant_mid = _y_at_x(pts, 0.0, z0, 2.0)
    post_mid = _y_at_x(pts, 0.0, z0, 98.0)
    y_mid = 0.5 * (ant_mid[1] + post_mid[1])
    out = {"ant_mid": ant_mid, "post_mid": post_mid, "center": np.array([0.0, y_mid, z0])}
    for sname, sgn in (("l", 1.0), ("r", -1.0)):
        side_pts = pts[pts[:, 0] * sgn > 0.0]
        y_band = side_pts[np.abs(side_pts[:, 1] - y_mid) < 45.0]
        if len(y_band) < 4:
            y_band = side_pts
        x_lat = float(np.percentile(y_band[:, 0] * sgn, 98)) * sgn
        out[f"lat_{sname}"] = np.array([x_lat, y_mid, z0])
        out[f"ant_{sname}"] = _y_at_x(pts, sgn * 0.45 * xh, z0, 2.0)
        out[f"post_{sname}"] = _y_at_x(pts, sgn * 0.45 * xh, z0, 98.0)
    return out


def extract_torso_landmarks(skin: TriMesh, levels: Mapping[str, float], ribcage_xh: float) -> dict[str, np.ndarray]:
    """Extract torso fit and held-out surface landmarks identically on SOMA and BP3D skin."""
    zp, zw, zc, zn = levels["z_pelvis"], levels["z_waist"], levels["z_chest"], levels["z_neck"]
    spec = (
        ("pelvis", zp, None),
        ("ab50", 0.5 * (zp + zw), None),
        ("waist", zw, None),
        ("ribs_lo", zw + 0.30 * (zc - zw), ribcage_xh),
        ("ribs_mid", zw + 0.62 * (zc - zw), ribcage_xh),
        ("chest_lo", zc, ribcage_xh),
        ("chest_mid", zc + 0.34 * (zn - zc), ribcage_xh * 0.96),
        ("chest_hi", zc + 0.66 * (zn - zc), ribcage_xh * 0.86),
        ("collar", zc + 0.86 * (zn - zc), ribcage_xh * 0.68),
    )
    lm: dict[str, np.ndarray] = {}
    for tag, z, cap in spec:
        sl = torso_slice_landmarks(skin, z, x_half_cap=cap)
        for key in ("ant_mid", "post_mid", "ant_l", "ant_r", "post_l", "post_r", "lat_l", "lat_r", "center"):
            lm[f"{tag}_{key}"] = sl[key]
    return lm


def _map_torso_z(z: np.ndarray, bp_lv: Mapping[str, float], soma_lv: Mapping[str, float]) -> np.ndarray:
    z_bp = np.array([bp_lv["z_pelvis"], bp_lv["z_waist"], bp_lv["z_chest"], bp_lv["z_neck"]])
    z_so = np.array([soma_lv["z_pelvis"], soma_lv["z_waist"], soma_lv["z_chest"], soma_lv["z_neck"]])
    out = np.interp(z, z_bp, z_so)
    lo, hi = z < z_bp[0], z > z_bp[-1]
    out[lo] = z_so[0] + (z[lo] - z_bp[0]) * ((z_so[1] - z_so[0]) / (z_bp[1] - z_bp[0]))
    out[hi] = z_so[-1] + (z[hi] - z_bp[-1]) * ((z_so[-1] - z_so[-2]) / (z_bp[-1] - z_bp[-2]))
    return out


def stage1_torso_warp(
    pts: np.ndarray,
    bp_lm: Mapping[str, np.ndarray],
    soma_lm: Mapping[str, np.ndarray],
    bp_lv: Mapping[str, float],
    soma_lv: Mapping[str, float],
) -> np.ndarray:
    """Piecewise-linear Z and anisotropic XY torso alignment using fit levels only."""
    z_ctrl = np.array([bp_lm[f"{t}_center"][2] for t in TORSO_FIT_TAGS])
    cy_bp = np.array([bp_lm[f"{t}_center"][1] for t in TORSO_FIT_TAGS])
    cy_so = np.array([soma_lm[f"{t}_center"][1] for t in TORSO_FIT_TAGS])
    sx_arr = np.array([
        float(soma_lm[f"{t}_lat_l"][0] - soma_lm[f"{t}_lat_r"][0])
        / max(float(bp_lm[f"{t}_lat_l"][0] - bp_lm[f"{t}_lat_r"][0]), 50.0)
        for t in TORSO_FIT_TAGS
    ])
    sy_arr = np.array([
        float(soma_lm[f"{t}_post_mid"][1] - soma_lm[f"{t}_ant_mid"][1])
        / max(float(bp_lm[f"{t}_post_mid"][1] - bp_lm[f"{t}_ant_mid"][1]), 50.0)
        for t in TORSO_FIT_TAGS
    ])
    z = pts[:, 2]
    sx = np.interp(z, z_ctrl, sx_arr)
    sy = np.interp(z, z_ctrl, sy_arr)
    return np.column_stack([
        pts[:, 0] * sx,
        np.interp(z, z_ctrl, cy_so) + (pts[:, 1] - np.interp(z, z_ctrl, cy_bp)) * sy,
        _map_torso_z(z, bp_lv, soma_lv),
    ])


def _contain_torso_bones(
    bones_tps: Mapping[str, TriMesh],
    skin_tree: cKDTree,
    skin_pts: np.ndarray,
    skin_normals: np.ndarray,
) -> tuple[dict[str, TriMesh], dict[str, Any]]:
    bones_reg: dict[str, TriMesh] = {}
    tot_v = tot_out_b = tot_out_a = 0
    max_prot_b = 0.0
    for k, m in bones_tps.items():
        mc, st = contain_bone_inside_skin(m, skin_tree, skin_pts, skin_normals, min_clearance_mm=1.5, max_passes=6)
        bones_reg[k] = mc
        tot_v += st["n_verts"]
        tot_out_b += st["outside_before"]
        tot_out_a += st["outside_after"]
        max_prot_b = max(max_prot_b, st["max_prot_before_mm"])
    return bones_reg, {
        "total_torso_bone_verts": tot_v,
        "verts_outside_skin_before": tot_out_b,
        "verts_outside_skin_before_pct": round(100.0 * tot_out_b / max(tot_v, 1), 2),
        "max_bone_protrusion_before_mm": round(max_prot_b, 2),
        "verts_outside_skin_after": tot_out_a,
        "verts_outside_skin_after_pct": round(100.0 * tot_out_a / max(tot_v, 1), 2),
    }


def fit_torso_warp(
    bp_lm_raw: Mapping[str, np.ndarray],
    soma_lm: Mapping[str, np.ndarray],
    bp_lv: Mapping[str, float],
    soma_lv: Mapping[str, float],
    *,
    fit_keys: Sequence[str] = TORSO_FIT_LANDMARKS,
    heldout_keys: Sequence[str] = TORSO_HELDOUT_ALL,
    check_disjoint: bool = True,
) -> tuple[RBFInterpolator, dict[str, np.ndarray]]:
    """Fit Stage 1 and Stage 2 TPS for the thoracic/back torso."""
    if check_disjoint:
        overlap = sorted(set(fit_keys) & set(heldout_keys))
        if overlap:
            raise ValueError(f"held-out landmarks entered torso Stage 2 fit: {overlap}")
    bp_lm_1 = {k: stage1_torso_warp(v[None, :], bp_lm_raw, soma_lm, bp_lv, soma_lv)[0] for k, v in bp_lm_raw.items()}
    tps = RBFInterpolator(
        np.array([bp_lm_1[k] for k in fit_keys]),
        np.array([soma_lm[k] - bp_lm_1[k] for k in fit_keys]),
        kernel="thin_plate_spline",
        smoothing=TORSO_TPS_SMOOTHING,
    )
    return tps, bp_lm_1


def register_torso(
    soma_mesh_mm: TriMesh,
    bp_skin_mm: TriMesh,
    bones_raw: Mapping[str, TriMesh],
    muscles_raw: TriMesh,
    skin_tree: cKDTree,
    skin_pts: np.ndarray,
    skin_normals: np.ndarray,
) -> TorsoRegistrationResult:
    """Run Stage 1 + Stage 2 TPS + Stage 3 containment for the torso."""
    soma_lv = find_torso_levels(soma_mesh_mm)
    bp_lv = find_torso_levels(bp_skin_mm)
    soma_xh = 0.5 * outer_torso_loop(soma_mesh_mm, soma_lv["z_waist"] + 80.0)["dx"] + 14.0
    bp_xh = 0.5 * outer_torso_loop(bp_skin_mm, bp_lv["z_waist"] + 80.0)["dx"] + 14.0
    soma_lm = extract_torso_landmarks(soma_mesh_mm, soma_lv, soma_xh)
    bp_lm_raw = extract_torso_landmarks(bp_skin_mm, bp_lv, bp_xh)
    tps, bp_lm_1 = fit_torso_warp(bp_lm_raw, soma_lm, bp_lv, soma_lv)
    fit_err = {k: round(float(np.linalg.norm((bp_lm_1[k] + tps(bp_lm_1[k][None, :])[0]) - soma_lm[k])), 2) for k in TORSO_FIT_LANDMARKS}
    ho_err = {k: round(float(np.linalg.norm((bp_lm_1[k] + tps(bp_lm_1[k][None, :])[0]) - soma_lm[k])), 2) for k in TORSO_HELDOUT_ALL}

    def warp_mesh(mesh: TriMesh) -> TriMesh:
        v1 = stage1_torso_warp(mesh.vertices, bp_lm_raw, soma_lm, bp_lv, soma_lv)
        return mesh.copy_with_vertices(v1 + tps(v1))

    bones_tps = {k: warp_mesh(m) for k, m in bones_raw.items()}
    muscles_reg = warp_mesh(muscles_raw)
    bones_reg, containment = _contain_torso_bones(bones_tps, skin_tree, skin_pts, skin_normals)
    scales = {
        "scale_z_lower": round((soma_lv["z_waist"] - soma_lv["z_pelvis"]) / (bp_lv["z_waist"] - bp_lv["z_pelvis"]), 4),
        "scale_z_upper": round((soma_lv["z_neck"] - soma_lv["z_waist"]) / (bp_lv["z_neck"] - bp_lv["z_waist"]), 4),
        "scale_x_ribcage": round(soma_xh / bp_xh, 4),
    }
    return TorsoRegistrationResult(
        soma_lm=soma_lm,
        soma_levels=soma_lv,
        bones_reg=bones_reg,
        muscles_reg=muscles_reg,
        fit_errors_mm=fit_err,
        heldout_errors_mm=ho_err,
        containment=containment,
        stage1_scales=scales,
    )
