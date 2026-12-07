"""Rule-based whole-leg and foot registration from BodyParts3D 4.0 to ``mhr-soma-v1``.

Pure NumPy/SciPy three-stage registration matching ``body_anatomy_reg.py``:
  1. Envelope-centered biomechanical pose and scale alignment (thigh, lower leg
     with progressive external-to-neutral tibial/foot yaw normalization, and
     heel-to-forefoot foot frame) derived from outer skin geometry alone.
  2. Piecewise regularized 3D thin-plate spline (thigh, shank/ankle, and foot
     blended across knee and ankle) plus per-toe phalanx articulation and
     Gaussian LBS for foot soft tissues and veins, evaluated on independent
     rule-derived held-out landmarks that never enter the fit.
  3. Smooth watertight bone containment inside sampled SOMA skin normals.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from body_anatomy_mesh import (
    TriMesh,
    concat_meshes,
    slice_plane_pts,
    slice_y_loops,
    slice_z_loops,
    submesh_by_faces,
)
from body_anatomy_reg import bone_endpoints_along, contain_bone_inside_skin, rot_from_to
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

LEG_SITES: tuple[str, ...] = (
    "thigh",
    "knee",
    "knee_ditch",
    "calf",
    "shin",
    "achilles",
    "ankle",
    "heel",
    "instep",
    "foot_top",
    "sole",
    "toes",
)

LEG_SITE_TO_SEGMENT: dict[str, str] = {
    "thigh": "thigh",
    "knee": "knee",
    "knee_ditch": "knee",
    "calf": "lower_leg",
    "shin": "lower_leg",
    "achilles": "lower_leg",
    "ankle": "ankle",
    "heel": "foot",
    "instep": "foot",
    "foot_top": "foot",
    "sole": "foot",
    "toes": "toes",
}

LEG_BONE_IDS: dict[str, dict[str, str]] = {
    "left": {
        "femur": "FJ3259", "patella": "FJ3275",
        "tibia": "FJ3282", "fibula": "FJ3260",
        "talus": "FJ3280", "calcaneus": "FJ3256", "navicular": "FJ3307",
        "cuboid": "FJ3258", "med_cuneiform": "FJ3271",
        "int_cuneiform": "FJ3264", "lat_cuneiform": "FJ3267",
        "mt1": "FJ3241", "mt2": "FJ3244", "mt3": "FJ3247", "mt4": "FJ3250", "mt5": "FJ3253",
        "pp1": "FJ3329", "dp1": "FJ3182",
        "pp2": "FJ3328", "mp2": "FJ3293", "dp2": "FJ3179",
        "pp3": "FJ3311", "mp3": "FJ3294", "dp3": "FJ3180",
        "pp4": "FJ3312", "mp4": "FJ3295", "dp4": "FJ3181",
        "pp5": "FJ3315", "mp5": "FJ3298", "dp5": "FJ3185",
        "sesamoid1": "FJ3266", "sesamoid2": "FJ3270",
    },
    "right": {
        "femur": "FJ3365", "patella": "FJ3381",
        "tibia": "FJ3387", "fibula": "FJ3366",
        "talus": "FJ3385", "calcaneus": "FJ3360", "navicular": "FJ3308",
        "cuboid": "FJ3364", "med_cuneiform": "FJ3377",
        "int_cuneiform": "FJ3370", "lat_cuneiform": "FJ3373",
        "mt1": "FJ3351", "mt2": "FJ3353", "mt3": "FJ3355", "mt4": "FJ3357", "mt5": "FJ3359",
        "pp1": "FJ3310", "dp1": "FJ3192",
        "pp2": "FJ3319", "mp2": "FJ3300", "dp2": "FJ3189",
        "pp3": "FJ3320", "mp3": "FJ3301", "dp3": "FJ3190",
        "pp4": "FJ3321", "mp4": "FJ3302", "dp4": "FJ3191",
        "pp5": "FJ3324", "mp5": "FJ3305", "dp5": "FJ3195",
        "sesamoid1": "FJ3372", "sesamoid2": "FJ3376",
    },
}

LEG_MUSCLE_GROUPS_BASE: dict[str, tuple[str, ...]] = {
    "thigh_muscles": (
        "FJ1395", "FJ1444", "FJ1401", "FJ1402", "FJ1403", "FJ1404",
        "FJ1416", "FJ1417", "FJ1418", "FJ1419", "FJ1420", "FJ1421",
        "FJ1422", "FJ1425", "FJ1426", "FJ1427", "FJ1428", "FJ1431",
        "FJ1432", "FJ1433", "FJ1434", "FJ1435", "FJ1436", "FJ1438",
        "FJ1441", "FJ1442", "FJ1443",
    ),
    "iliotibial_tract": ("FJ1423",),
    "calf_pure": ("FJ1394", "FJ1397", "FJ1437", "FJ1429", "FJ1430"),
    "leg_extrinsic": (
        "FJ1406", "FJ1408", "FJ1409", "FJ1410", "FJ1411",
        "FJ1414", "FJ1415", "FJ1439", "FJ1440",
    ),
    "calcaneal_tendon": ("FJ1405",),
    "plantar_ligament": ("FJ1424",),
    "foot_intrinsic": (
        "FJ1383", "FJ1384", "FJ1385", "FJ1386", "FJ1387", "FJ1388", "FJ1389",
        "FJ1390", "FJ1391", "FJ1393", "FJ1396", "FJ1398", "FJ1399", "FJ1400",
        "FJ1407", "FJ1412", "FJ1413", "FJ1445",
    ),
}

LEG_NAMED_SUPERFICIAL_VEINS: dict[str, tuple[dict[str, str], ...]] = {
    "left": (
        {"element_id": "FJ2103", "fma": "FMA:21380", "name": "left great saphenous vein"},
        {"element_id": "FJ2121", "fma": "FMA:44335", "name": "left small saphenous vein"},
        {"element_id": "FJ2059", "fma": "FMA:44882", "name": "dorsal venous arch of left foot (lateral)"},
        {"element_id": "FJ2060", "fma": "FMA:44882", "name": "dorsal venous arch of left foot (medial)"},
        {"element_id": "FJ2128", "fma": "FMA:44884", "name": "plantar venous arch of left foot"},
    ),
    "right": (
        {"element_id": "FJ2145", "fma": "FMA:21379", "name": "right great saphenous vein"},
        {"element_id": "FJ2176", "fma": "FMA:44334", "name": "right small saphenous vein"},
        {"element_id": "FJ2061", "fma": "FMA:44881", "name": "dorsal venous arch of right foot (lateral)"},
        {"element_id": "FJ2062", "fma": "FMA:44881", "name": "dorsal venous arch of right foot (medial)"},
        {"element_id": "FJ2129", "fma": "FMA:44883", "name": "plantar venous arch of right foot"},
    ),
}

TOE_CHAINS: dict[str, tuple[str, ...]] = {
    "toe1": ("mt1", "pp1", "dp1"),
    "toe2": ("mt2", "pp2", "mp2", "dp2"),
    "toe3": ("mt3", "pp3", "mp3", "dp3"),
    "toe4": ("mt4", "pp4", "mp4", "dp4"),
    "toe5": ("mt5", "pp5", "mp5", "dp5"),
}

TARSAL_ANCHORS: tuple[str, ...] = (
    "talus", "calcaneus", "navicular", "cuboid",
    "med_cuneiform", "int_cuneiform", "lat_cuneiform",
)

LEG_FIT_THIGH: tuple[str, ...] = (
    "hip_lateral", "hip_anterior", "hip_posterior",
    "th00_anterior", "th00_posterior", "th00_lateral", "th00_medial",
    "th25_anterior", "th25_posterior", "th25_lateral", "th25_medial",
    "th75_anterior", "th75_posterior", "th75_lateral", "th75_medial",
    "knee_anterior", "knee_posterior", "knee_lateral", "knee_medial",
)

LEG_FIT_SHANK: tuple[str, ...] = (
    "knee_anterior", "knee_posterior", "knee_lateral", "knee_medial",
    "ll25_anterior", "ll25_posterior", "ll25_lateral", "ll25_medial",
    "ll75_anterior", "ll75_posterior", "ll75_lateral", "ll75_medial",
    "ankle_anterior", "ankle_posterior", "ankle_lateral", "ankle_medial",
    "mal_anterior", "mal_posterior", "mal_lateral", "mal_medial",
)

LEG_FIT_FOOT: tuple[str, ...] = (
    "ankle_anterior", "ankle_posterior", "ankle_lateral", "ankle_medial",
    "heel_posterior", "heel_sole", "heel_lateral", "heel_medial",
    "instep_dorsal", "instep_sole", "instep_lateral", "instep_medial",
    "forefoot_dorsal", "forefoot_sole", "forefoot_lateral", "forefoot_medial",
    "toe_tip", "toe_medial_tip", "toe_lateral_tip",
)

LEG_FIT_ALL: tuple[str, ...] = tuple(dict.fromkeys(LEG_FIT_THIGH + LEG_FIT_SHANK + LEG_FIT_FOOT))

LEG_HELDOUT_BY_SEGMENT: dict[str, tuple[str, ...]] = {
    "thigh": ("th50_anterior", "th50_posterior", "th50_lateral", "th50_medial"),
    "lower_leg": ("ll50_anterior", "ll50_posterior", "ll50_lateral", "ll50_medial"),
    "ankle": (
        "ank25_anterior", "ank25_posterior", "ank25_lateral", "ank25_medial",
        "ank50_anterior", "ank50_posterior", "ank50_lateral", "ank50_medial",
    ),
    "foot": (
        "midfoot_dorsal", "midfoot_sole", "midfoot_lateral", "midfoot_medial",
        "ball_dorsal", "ball_sole", "ball_lateral", "ball_medial",
    ),
    "toes": ("toe1_joint", "toe2_joint", "toe3_joint", "toe4_joint", "toe5_joint"),
}

LEG_SKIN_HELDOUT_ALL: tuple[str, ...] = tuple(
    name for seg in ("thigh", "lower_leg", "ankle", "foot") for name in LEG_HELDOUT_BY_SEGMENT[seg]
)

LEG_TPS_SMOOTHING_THIGH = 1200.0
LEG_TPS_SMOOTHING_SHANK = 1200.0
LEG_TPS_SMOOTHING_FOOT = 300.0
LEG_TENDON_CUT_OFFSET_MM = 25.0


@dataclass(frozen=True)
class LegRegistrationResult:
    """Registered leg/foot meshes, landmarks, held-out residuals, and containment stats."""

    soma_lm: dict[str, np.ndarray]
    soma_meta: dict[str, Any]
    bones_reg: dict[str, TriMesh]
    muscles_reg: dict[str, TriMesh]
    veins_reg: TriMesh
    fit_errors_mm: dict[str, float]
    heldout_errors_mm: dict[str, float]
    containment: dict[str, Any]
    stage1_scales: dict[str, float]
    missing_heldout_slices: tuple[str, ...] = ()


def outer_leg_loop(mesh: TriMesh, z0: float, sign: float) -> dict | None:
    """Largest closed cross-section loop on one leg side at ``z = z0``."""
    loops = slice_z_loops(mesh, z0)
    cands = [lp for lp in loops if lp["cx"] * sign > 15.0 and abs(lp["cx"]) < 210.0 and lp["perim"] > 120.0]
    return max(cands, key=lambda lp: lp["perim"]) if cands else None


def outer_pelvis_loop(mesh: TriMesh, z0: float) -> dict | None:
    """Outer merged pelvic loop at ``z = z0``."""
    loops = slice_z_loops(mesh, z0)
    cands = [lp for lp in loops if abs(lp["cx"]) < 40.0 and lp["dx"] > 200.0]
    return max(cands, key=lambda lp: lp["perim"]) if cands else None


def _pick_band_extreme(
    pts: np.ndarray,
    ctr: np.ndarray,
    axis_v: np.ndarray,
    perp_v: np.ndarray,
    span_perp: float,
) -> np.ndarray:
    dp = np.abs((pts - ctr) @ perp_v)
    band = pts[dp <= 0.22 * span_perp]
    if len(band) < 4:
        band = pts[np.argsort(dp)[:8]]
    return ctr + float(np.percentile((band - ctr) @ axis_v, 94)) * axis_v


def leg_loop_cardinals(pts: np.ndarray, z0: float, sign: float, yaw_rad: float = 0.0) -> dict[str, np.ndarray]:
    """Axis-locked cardinal points on one leg Z-loop at external rotation ``yaw_rad``."""
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    d_ant = np.array([sign * s, -c, 0.0])
    d_lat = np.array([sign * c, s, 0.0])
    pa, pl = pts @ d_ant, pts @ d_lat
    ctr = 0.5 * (float(pa.min()) + float(pa.max())) * d_ant + 0.5 * (float(pl.min()) + float(pl.max())) * d_lat + np.array([0.0, 0.0, z0])
    da, dl = float(pa.max() - pa.min()), float(pl.max() - pl.min())
    return {
        "center": ctr,
        "anterior": _pick_band_extreme(pts, ctr, d_ant, d_lat, dl),
        "posterior": _pick_band_extreme(pts, ctr, -d_ant, d_lat, dl),
        "lateral": _pick_band_extreme(pts, ctr, d_lat, d_ant, da),
        "medial": _pick_band_extreme(pts, ctr, -d_lat, d_ant, da),
    }


def _find_crotch_z(skin: TriMesh, z_sole: float, sign: float) -> float:
    for z in np.arange(z_sole + 650.0, z_sole + 950.0, 2.0):
        lp = outer_leg_loop(skin, float(z), sign)
        if lp is None or lp["dx"] > 230.0:
            return float(z - 2.0)
    return z_sole + 750.0


def find_leg_joints_from_skin(skin: TriMesh, sign: float) -> dict[str, float]:
    """Detect sole, malleoli, ankle, calf peak, knee, crotch, hip, and foot axis from skin."""
    v = skin.vertices
    z_min_all = float(v[:, 2].min())
    leg_v = v[(v[:, 0] * sign > 10.0) & (v[:, 0] * sign < 220.0) & (v[:, 2] < z_min_all + 1050.0)]
    z_sole = float(leg_v[:, 2].min())
    z_crotch = _find_crotch_z(skin, z_sole, sign)

    ank_zs = np.arange(z_sole + 85.0, z_sole + 200.0, 3.0)
    z_ankle = float(ank_zs[int(np.argmin([outer_leg_loop(skin, float(z), sign)["perim"] for z in ank_zs]))])
    calf_zs = np.arange(z_ankle + 130.0, z_ankle + 310.0, 4.0)
    z_calf = float(calf_zs[int(np.argmax([outer_leg_loop(skin, float(z), sign)["perim"] for z in calf_zs]))])
    kn_zs = np.arange(z_calf + 40.0, z_calf + 150.0, 3.0)
    z_knee = float(kn_zs[int(np.argmin([outer_leg_loop(skin, float(z), sign)["perim"] for z in kn_zs]))])

    foot_v = leg_v[leg_v[:, 2] < z_sole + 65.0]
    heel_pt = foot_v[foot_v[:, 1] >= np.percentile(foot_v[:, 1], 99)].mean(0)
    toe_pt = foot_v[foot_v[:, 1] <= np.percentile(foot_v[:, 1], 1)].mean(0)
    fvec = toe_pt[:2] - heel_pt[:2]
    return {
        "sign": sign,
        "z_sole": z_sole,
        "z_malleoli": z_sole + 0.135 * (z_knee - z_sole),
        "z_ankle": z_ankle,
        "z_calf": z_calf,
        "z_knee": z_knee,
        "z_crotch": z_crotch,
        "z_hip": z_crotch + 0.25 * (z_crotch - z_knee),
        "foot_yaw": float(np.arctan2(sign * fvec[0], -fvec[1])),
        "foot_len": float(np.linalg.norm(fvec)),
    }


def _foot_slice_cardinals(
    foot_mesh: TriMesh,
    u_fwd: np.ndarray,
    u_lat: np.ndarray,
    t_offset: float,
    z_cap: float,
) -> dict[str, np.ndarray]:
    sl = slice_plane_pts(foot_mesh, u_fwd, t_offset)
    sl = sl[sl[:, 2] < z_cap]
    pl = sl @ u_lat
    l_min, l_max = float(pl.min()), float(pl.max())
    l_mid = 0.5 * (l_min + l_max)
    l_span = max(l_max - l_min, 20.0)
    band = sl[np.abs(pl - l_mid) <= 0.22 * l_span]
    if len(band) < 4:
        band = sl[np.argsort(np.abs(pl - l_mid))[:8]]
    z_dors = float(np.percentile(band[:, 2], 96))
    z_sole_s = float(np.percentile(band[:, 2], 4))
    z_mid = 0.5 * (z_dors + z_sole_s)
    xy_mid = t_offset * u_fwd + l_mid * u_lat
    xy_lat = t_offset * u_fwd + l_max * u_lat
    xy_med = t_offset * u_fwd + l_min * u_lat
    return {
        "dorsal": np.array([xy_mid[0], xy_mid[1], z_dors]),
        "sole": np.array([xy_mid[0], xy_mid[1], z_sole_s]),
        "lateral": np.array([xy_lat[0], xy_lat[1], z_mid]),
        "medial": np.array([xy_med[0], xy_med[1], z_mid]),
    }


def _extract_foot_landmarks(skin: TriMesh, meta: Mapping[str, float], lm: dict[str, np.ndarray]) -> None:
    sign, yaw = meta["sign"], meta["foot_yaw"]
    z_sole, z_mal, z_ank = meta["z_sole"], meta["z_malleoli"], meta["z_ankle"]
    u_fwd = np.array([sign * np.sin(yaw), -np.cos(yaw), 0.0])
    u_lat = np.array([sign * np.cos(yaw), np.sin(yaw), 0.0])
    v = skin.vertices
    fv_low = v[(v[:, 0] * sign > 10.0) & (v[:, 0] * sign < 220.0) & (v[:, 2] < z_sole + 65.0)]
    proj_low = fv_low @ u_fwd
    f_min, f_max = float(np.percentile(proj_low, 0.2)), float(np.percentile(proj_low, 99.8))

    fc_tri = skin.centroids
    foot_fids = np.flatnonzero((fc_tri[:, 0] * sign > 5.0) & (fc_tri[:, 0] * sign < 230.0) & (fc_tri[:, 2] < z_ank + 10.0))
    foot_mesh = submesh_by_faces(skin, foot_fids)

    lm["heel_posterior"] = fv_low[proj_low <= np.percentile(proj_low, 1.0)].mean(0)
    for tag, frac, zcap in (
        ("heel", 0.14, z_mal),
        ("instep", 0.50, z_ank - 5.0),
        ("midfoot", 0.56, z_ank - 5.0),
        ("ball", 0.68, z_mal + 15.0),
        ("forefoot", 0.78, z_mal + 15.0),
    ):
        fc = _foot_slice_cardinals(foot_mesh, u_fwd, u_lat, f_min + frac * (f_max - f_min), zcap)
        for dn in ("dorsal", "sole", "lateral", "medial"):
            lm[f"{tag}_{dn}"] = fc[dn]
    front = fv_low[proj_low >= f_min + 0.85 * (f_max - f_min)]
    front_lat = front @ u_lat
    lm["toe_medial_tip"] = front[front_lat <= np.percentile(front_lat, 15)].mean(0)
    lm["toe_tip"] = fv_low[proj_low >= np.percentile(proj_low, 99.2)].mean(0)
    lat_front = fv_low[(proj_low >= f_min + 0.74 * (f_max - f_min)) & (proj_low <= f_min + 0.88 * (f_max - f_min))]
    lat_p = lat_front @ u_lat
    lm["toe_lateral_tip"] = lat_front[lat_p >= np.percentile(lat_p, 95)].mean(0)


def extract_skin_leg_landmarks(skin: TriMesh, meta: Mapping[str, float]) -> dict[str, np.ndarray]:
    """Rule-derived leg and foot surface landmarks extracted identically on SOMA and BP3D skin."""
    sign, yaw = meta["sign"], meta["foot_yaw"]
    z_kn, z_ank, z_mal, z_cr, z_hip = meta["z_knee"], meta["z_ankle"], meta["z_malleoli"], meta["z_crotch"], meta["z_hip"]
    lm: dict[str, np.ndarray] = {}

    z_th_top = z_cr - 12.0
    for tag, s in (("th00", 0.0), ("th25", 0.25), ("th50", 0.50), ("th75", 0.75)):
        z = z_th_top + s * (z_kn - z_th_top)
        c = leg_loop_cardinals(outer_leg_loop(skin, z, sign)["pts"], z, sign, 0.0)
        lm.update({f"{tag}_{dn}": c[dn] for dn in ("center", "anterior", "posterior", "lateral", "medial")})

    pelv = outer_pelvis_loop(skin, z_hip)
    p_side = pelv["pts"][pelv["pts"][:, 0] * sign > 0.0]
    x_hip_c = float(lm["th00_center"][0])
    near_x = p_side[np.abs(p_side[:, 0] - x_hip_c) < 20.0]
    lm["hip_lateral"] = np.array([float(np.percentile(p_side[:, 0] * sign, 96)) * sign, float(lm["th00_center"][1]), z_hip])
    lm["hip_anterior"] = np.array([x_hip_c, float(np.percentile(near_x[:, 1], 6)), z_hip])
    lm["hip_posterior"] = np.array([x_hip_c, float(np.percentile(near_x[:, 1], 94)), z_hip])

    kn_c = leg_loop_cardinals(outer_leg_loop(skin, z_kn, sign)["pts"], z_kn, sign, 0.0)
    lm.update({f"knee_{dn}": kn_c[dn] for dn in ("center", "anterior", "posterior", "lateral", "medial")})

    for tag, s in (("ll25", 0.25), ("ll50", 0.50), ("ll75", 0.75)):
        z = z_kn + s * (z_ank - z_kn)
        c = leg_loop_cardinals(outer_leg_loop(skin, z, sign)["pts"], z, sign, s * yaw)
        lm.update({f"{tag}_{dn}": c[dn] for dn in ("center", "anterior", "posterior", "lateral", "medial")})

    for tag, z in (("ankle", z_ank), ("mal", z_mal)):
        c = leg_loop_cardinals(outer_leg_loop(skin, z, sign)["pts"], z, sign, yaw)
        lm.update({f"{tag}_{dn}": c[dn] for dn in ("center", "anterior", "posterior", "lateral", "medial")})

    for tag, s in (("ank25", 0.25), ("ank50", 0.50)):
        z = z_mal + s * (z_ank - z_mal)
        c = leg_loop_cardinals(outer_leg_loop(skin, z, sign)["pts"], z, sign, yaw)
        lm.update({f"{tag}_{dn}": c[dn] for dn in ("center", "anterior", "posterior", "lateral", "medial")})

    _extract_foot_landmarks(skin, meta, lm)
    return lm


def _trace_toe_dir(scan: Mapping[int, list[dict]], seed: dict, ys: range, max_dx: float) -> list[tuple[int, dict]]:
    out: list[tuple[int, dict]] = []
    cur = seed
    for y in ys:
        ls = scan.get(y, [])
        if not ls:
            break
        best = min(ls, key=lambda lp: np.hypot(lp["cx"] - cur["cx"], lp["cz"] - cur["cz"]))
        if np.hypot(best["cx"] - cur["cx"], best["cz"] - cur["cz"]) < 6.0 and best["dx"] < max_dx:
            out.append((y, best))
            cur = best
        else:
            break
    return out


def track_soma_toes(soma: TriMesh, sign: float, z_sole: float) -> dict[str, dict[str, Any]]:
    """Track all five separated SOMA toes from Y cross-sections (medial toe1 to lateral toe5)."""
    v = soma.vertices
    fv = v[(v[:, 0] * sign > 50.0) & (v[:, 0] * sign < 210.0) & (v[:, 2] < z_sole + 55.0)]
    y_min = int(np.floor(fv[:, 1].min()))
    scan = {y_i: slice_y_loops(soma, float(y_i), sign, z_sole + 55.0) for y_i in range(y_min + 1, y_min + 75)}
    four_y = next(y for y, ls in scan.items() if len(ls) == 4 and all(lp["dx"] < 32.0 for lp in ls))
    t4_cx = scan[four_y][3]["cx"] * sign
    toe5_seed = next(
        (y, lp)
        for y in range(four_y, y_min + 75)
        for lp in scan[y]
        if lp["cx"] * sign > t4_cx + 8.0 and lp["dx"] < 16.0
    )
    seeds = [(four_y, scan[four_y][i]) for i in range(4)] + [toe5_seed]

    out: dict[str, dict[str, Any]] = {}
    for idx, (sy, seed) in enumerate(seeds, start=1):
        fwd = _trace_toe_dir(scan, seed, range(sy - 1, y_min, -1), 32.0)
        fwd.reverse()
        bwd = _trace_toe_dir(scan, seed, range(sy + 1, y_min + 75), 30.0)
        trk = fwd + [(sy, seed)] + bwd
        y_tip_l, tip_loop = trk[0]
        y_web_l, web_loop = trk[-1]
        near = fv[
            (fv[:, 1] <= y_tip_l + 2.0)
            & (np.abs(fv[:, 0] - tip_loop["cx"]) < 8.0)
            & (np.abs(fv[:, 2] - tip_loop["cz"]) < 8.0)
        ]
        tip_pt = near[near[:, 1] <= near[:, 1].min() + 2.0].mean(0)
        out[f"toe{idx}"] = {
            "tip": tip_pt,
            "web": np.array([web_loop["cx"], float(y_web_l), web_loop["cz"]]),
            "trk": dict(trk),
        }
    return out


def _make_leg_frame(p0: np.ndarray, p1: np.ndarray, sign: float) -> tuple[np.ndarray, float]:
    u = p1 - p0
    length = float(np.linalg.norm(u))
    u /= length
    l_hint = np.array([sign, 0.0, 0.0])
    lat = l_hint - (l_hint @ u) * u
    lat /= np.linalg.norm(lat)
    ant = np.cross(u, lat)
    if ant[1] > 0:
        ant = -ant
    ant /= np.linalg.norm(ant)
    lat = np.cross(ant, u)
    if float(lat @ l_hint) < 0:
        lat = -lat
    return np.column_stack([u, ant, lat]), length


def _make_foot_frame(lm: Mapping[str, np.ndarray], z_sole: float, sign: float) -> tuple[np.ndarray, np.ndarray, float]:
    hc = 0.5 * (lm["heel_lateral"] + lm["heel_medial"])
    fc = 0.5 * (lm["forefoot_lateral"] + lm["forefoot_medial"])
    vec = fc[:2] - hc[:2]
    uf = np.array([vec[0], vec[1], 0.0])
    uf /= np.linalg.norm(uf)
    ul = np.array([sign * (-uf[1]), sign * uf[0], 0.0])
    if ul[0] * sign < 0:
        ul = -ul
    orig = np.array([hc[0], hc[1], z_sole])
    return orig, np.column_stack([uf, ul, [0.0, 0.0, 1.0]]), float(np.linalg.norm(vec))


def _section_widths(lm: Mapping[str, np.ndarray], tag: str) -> tuple[float, float]:
    dx = float(np.linalg.norm(lm[f"{tag}_lateral"] - lm[f"{tag}_medial"]))
    dy = float(np.linalg.norm(lm[f"{tag}_anterior"] - lm[f"{tag}_posterior"]))
    return dx, dy


def _build_leg_stage1_params(
    bp_lm: Mapping[str, np.ndarray],
    soma_lm: Mapping[str, np.ndarray],
    bp_meta: Mapping[str, float],
    soma_meta: Mapping[str, float],
) -> dict[str, Any]:
    sign = soma_meta["sign"]
    b_th_b, l_th_b = _make_leg_frame(bp_lm["th00_center"], bp_lm["knee_center"], sign)
    b_th_s, l_th_s = _make_leg_frame(soma_lm["th00_center"], soma_lm["knee_center"], sign)
    b_ll_b, l_ll_b = _make_leg_frame(bp_lm["knee_center"], bp_lm["ankle_center"], sign)
    b_ll_s, l_ll_s = _make_leg_frame(soma_lm["knee_center"], soma_lm["ankle_center"], sign)
    o_fb, b_ft_b, l_ft_b = _make_foot_frame(bp_lm, bp_meta["z_sole"], sign)
    o_fs, b_ft_s, l_ft_s = _make_foot_frame(soma_lm, soma_meta["z_sole"], sign)
    sx_th, sy_th = (s / b for s, b in zip(_section_widths(soma_lm, "th00"), _section_widths(bp_lm, "th00"), strict=True))
    sx_kn, sy_kn = (s / b for s, b in zip(_section_widths(soma_lm, "knee"), _section_widths(bp_lm, "knee"), strict=True))
    sx_an, sy_an = (s / b for s, b in zip(_section_widths(soma_lm, "ankle"), _section_widths(bp_lm, "ankle"), strict=True))
    sc_fw = float(np.linalg.norm(soma_lm["forefoot_lateral"] - soma_lm["forefoot_medial"])) / float(
        np.linalg.norm(bp_lm["forefoot_lateral"] - bp_lm["forefoot_medial"])
    )
    sc_fh = float(
        np.clip(
            (soma_lm["instep_dorsal"][2] - soma_meta["z_sole"])
            / max(bp_lm["instep_dorsal"][2] - bp_meta["z_sole"], 20.0),
            0.65,
            1.35,
        )
    )
    return {
        "p_tb": bp_lm["th00_center"], "p_ts": soma_lm["th00_center"],
        "p_kb": bp_lm["knee_center"], "p_ks": soma_lm["knee_center"],
        "p_mb": bp_lm["mal_center"], "z_mal_b": bp_meta["z_malleoli"], "z_ank_b": bp_meta["z_ankle"],
        "b_th_b": b_th_b, "l_th_b": l_th_b, "b_th_s": b_th_s, "l_th_s": l_th_s,
        "b_ll_b": b_ll_b, "l_ll_b": l_ll_b, "b_ll_s": b_ll_s, "l_ll_s": l_ll_s,
        "o_fb": o_fb, "b_ft_b": b_ft_b, "o_fs": o_fs, "b_ft_s": b_ft_s,
        "dyaw": soma_meta["foot_yaw"] - bp_meta["foot_yaw"],
        "sx_th": sx_th, "sy_th": sy_th, "sx_kn": sx_kn, "sy_kn": sy_kn, "sx_an": sx_an, "sy_an": sy_an,
        "sc_fl": l_ft_s / l_ft_b, "sc_fw": sc_fw, "sc_fh": sc_fh,
        "scales": {
            "scale_thigh": round(l_th_s / l_th_b, 4),
            "scale_shank": round(l_ll_s / l_ll_b, 4),
            "scale_foot_len": round(l_ft_s / l_ft_b, 4),
            "scale_foot_wid": round(sc_fw, 4),
            "scale_foot_hgt": round(sc_fh, 4),
            "delta_foot_yaw_deg": round(float(np.rad2deg(soma_meta["foot_yaw"] - bp_meta["foot_yaw"])), 2),
        },
    }


def _foot_blend_weight(pts: np.ndarray, z_mal: float, z_ank: float, mal_ctr: np.ndarray, uf: np.ndarray) -> np.ndarray:
    dz = pts[:, 2] - z_mal
    df = (pts - mal_ctr) @ uf
    w_z = np.clip((-dz - 2.0) / 26.0, 0.0, 1.0)
    w_f = np.clip((df - 1.2 * dz - 35.0) / 25.0, 0.0, 1.0) * (pts[:, 2] < z_ank - 5.0)
    w = np.maximum(w_z, w_f)
    return w * w * (3.0 - 2.0 * w)


def stage1_leg_warp_pts(pts: np.ndarray, fr: Mapping[str, Any]) -> np.ndarray:
    """Apply Stage 1 articulated thigh / lower-leg / foot warp."""
    loc_th = (pts - fr["p_tb"]) @ fr["b_th_b"]
    s_th = np.clip(loc_th[:, 0] / fr["l_th_b"], 0.0, 1.0)
    pts_th = fr["p_ts"] + np.column_stack([
        loc_th[:, 0] * (fr["l_th_s"] / fr["l_th_b"]),
        loc_th[:, 1] * ((1.0 - s_th) * fr["sy_th"] + s_th * fr["sy_kn"]),
        loc_th[:, 2] * ((1.0 - s_th) * fr["sx_th"] + s_th * fr["sx_kn"]),
    ]) @ fr["b_th_s"].T

    loc_ll = (pts - fr["p_kb"]) @ fr["b_ll_b"]
    s_ll = loc_ll[:, 0] / fr["l_ll_b"]
    s_cl = np.clip(s_ll, 0.0, 1.0)
    dyaw = fr["dyaw"] * s_cl
    c, sn = np.cos(dyaw), np.sin(dyaw)
    a_sc = loc_ll[:, 1] * ((1.0 - s_cl) * fr["sy_kn"] + s_cl * fr["sy_an"])
    l_sc = loc_ll[:, 2] * ((1.0 - s_cl) * fr["sx_kn"] + s_cl * fr["sx_an"])
    u_ll = np.where(s_ll <= 1.0, loc_ll[:, 0] * (fr["l_ll_s"] / fr["l_ll_b"]), fr["l_ll_s"] + (loc_ll[:, 0] - fr["l_ll_b"]))
    pts_ll = fr["p_ks"] + np.column_stack([u_ll, c * a_sc - sn * l_sc, sn * a_sc + c * l_sc]) @ fr["b_ll_s"].T

    loc_ft = (pts - fr["o_fb"]) @ fr["b_ft_b"]
    pts_ft = fr["o_fs"] + np.column_stack([
        loc_ft[:, 0] * fr["sc_fl"], loc_ft[:, 1] * fr["sc_fw"], loc_ft[:, 2] * fr["sc_fh"],
    ]) @ fr["b_ft_s"].T

    w_kn = np.clip((s_ll + 0.08) / 0.16, 0.0, 1.0)
    w_kn = w_kn * w_kn * (3.0 - 2.0 * w_kn)
    pts_leg = (1.0 - w_kn[:, None]) * pts_th + w_kn[:, None] * pts_ll
    w_ft = _foot_blend_weight(pts, fr["z_mal_b"], fr["z_ank_b"], fr["p_mb"], fr["b_ft_b"][:, 0])
    return (1.0 - w_ft[:, None]) * pts_leg + w_ft[:, None] * pts_ft


def _articulate_one_toe(
    tname: str,
    chain: tuple[str, ...],
    bones_tps: Mapping[str, TriMesh],
    toe_info: Mapping[str, Any],
) -> tuple[dict[str, TriMesh], float | None, list[np.ndarray], list[tuple]]:
    fwd = np.array([0.0, -1.0, 0.0])
    mt_p, mt_d = bone_endpoints_along(bones_tps[chain[0]], fwd)
    ph_names = chain[1:]
    ph_ends = [bone_endpoints_along(bones_tps[b], fwd) for b in ph_names]
    tip_s, web_s = toe_info["tip"], toe_info["web"]
    p_mtp_s = np.array([web_s[0], web_s[1] + 12.0, web_s[2]])

    r_mt = rot_from_to(mt_d - mt_p, p_mtp_s - mt_p)
    sc_mt = float(np.clip(np.linalg.norm(p_mtp_s - mt_p) / max(float(np.linalg.norm(mt_d - mt_p)), 1e-6), 0.78, 1.25))
    vr_m = (bones_tps[chain[0]].vertices - mt_p) @ r_mt.T
    u_m = (p_mtp_s - mt_p) / max(float(np.linalg.norm(p_mtp_s - mt_p)), 1e-6)
    pr_m = (vr_m @ u_m)[:, None] * u_m[None, :]
    out_b: dict[str, TriMesh] = {chain[0]: bones_tps[chain[0]].copy_with_vertices(mt_p + sc_mt * pr_m + np.sqrt(sc_mt) * (vr_m - pr_m))}
    mt_head = mt_p + sc_mt * ((mt_d - mt_p) @ r_mt.T)
    centers = [(1.0 - f) * mt_p + f * mt_d for f in (0.3, 0.65, 0.95)]
    xforms: list[tuple] = [(mt_p, r_mt, sc_mt, mt_p)] * 3

    tvec = tip_s - mt_head
    tdir = tvec / max(float(np.linalg.norm(tvec)), 1e-6)
    target_tip = tip_s - 3.0 * tdir
    l_tg = max(float(np.linalg.norm(target_tip - mt_head)), 8.0)
    l_bp = sum(float(np.linalg.norm(p2 - p1)) for p1, p2 in ph_ends)
    sc = float(np.clip(l_tg / max(l_bp, 1e-6), 0.70, 1.30))
    cur = mt_head.copy()
    first_joint = cur.copy()
    for idx_p, (bname, (p_prox, p_dist)) in enumerate(zip(ph_names, ph_ends, strict=True)):
        r_ph = rot_from_to(p_dist - p_prox, tdir)
        vr = (bones_tps[bname].vertices - p_prox) @ r_ph.T
        pr = (vr @ tdir)[:, None] * tdir[None, :]
        out_b[bname] = bones_tps[bname].copy_with_vertices(cur + sc * pr + min(sc, 0.90) * (vr - pr))
        for f in (0.15, 0.5, 0.85):
            centers.append((1.0 - f) * p_prox + f * p_dist)
            xforms.append((p_prox, r_ph, sc, cur.copy()))
        cur = cur + sc * ((p_dist - p_prox) @ r_ph.T)
        if idx_p == 0:
            first_joint = cur.copy()
    frac = 0.50 if tname == "toe1" else 0.45
    pj = (1.0 - frac) * p_mtp_s + frac * tip_s
    yj = int(round(pj[1]))
    trk = toe_info["trk"]
    if yj not in trk:
        return out_b, None, centers, xforms
    soma_j = np.array([trk[yj]["cx"], float(yj), trk[yj]["cz"]])
    return out_b, round(float(np.linalg.norm(first_joint - soma_j)), 2), centers, xforms


def _lbs_warp_foot(mesh: TriMesh, z_mal: float, seg_tree: cKDTree, seg_xforms: list[tuple]) -> TriMesh:
    pts = mesh.vertices.copy()
    idx_f = np.flatnonzero(pts[:, 2] < z_mal - 5.0)
    if not len(idx_f):
        return mesh
    q = pts[idx_f]
    dists, inds = seg_tree.query(q, k=6)
    w = np.exp(-0.5 * (dists / 12.0) ** 2) + 1e-12
    w /= w.sum(axis=1, keepdims=True)
    res = np.zeros_like(q)
    for j in range(6):
        ci, cw = inds[:, j], w[:, j : j + 1]
        for sid in np.unique(ci):
            sel = ci == sid
            p0_a, r_s, sc_s, p0_b = seg_xforms[int(sid)]
            res[sel] += cw[sel] * (p0_b + ((q[sel] - p0_a) @ r_s.T) * (0.5 + 0.5 * sc_s))
    pts[idx_f] = res
    return mesh.copy_with_vertices(pts)


def _articulate_toes_and_lbs(
    bones_tps: Mapping[str, TriMesh],
    muscles_tps: Mapping[str, TriMesh],
    veins_tps: TriMesh,
    soma_toes: Mapping[str, Mapping[str, Any]],
    z_malleoli: float,
) -> tuple[dict[str, TriMesh], dict[str, TriMesh], TriMesh, dict[str, float], tuple[str, ...]]:
    out_b = dict(bones_tps)
    anchor_pts = np.vstack([bones_tps[k].vertices for k in TARSAL_ANCHORS])
    seg_centers = list(anchor_pts[::25])
    seg_xforms: list[tuple] = [(p, np.eye(3), 1.0, p) for p in seg_centers]
    toe_ho: dict[str, float] = {}
    toe_missing: list[str] = []
    for tname, chain in TOE_CHAINS.items():
        tb, err, ctrs, xfs = _articulate_one_toe(tname, chain, out_b, soma_toes[tname])
        out_b.update(tb)
        if err is None:
            toe_missing.append(f"{tname}_joint")
        else:
            toe_ho[f"{tname}_joint"] = err
        seg_centers.extend(ctrs)
        seg_xforms.extend(xfs)
    seg_tree = cKDTree(np.asarray(seg_centers))
    out_m = {k: _lbs_warp_foot(m, z_malleoli, seg_tree, seg_xforms) for k, m in muscles_tps.items()}
    return out_b, out_m, _lbs_warp_foot(veins_tps, z_malleoli, seg_tree, seg_xforms), toe_ho, tuple(toe_missing)


def _contain_leg_bones(
    bones_tps: Mapping[str, TriMesh],
    skin_tree: cKDTree,
    skin_pts: np.ndarray,
    skin_normals: np.ndarray,
) -> tuple[dict[str, TriMesh], dict[str, Any]]:
    bones_reg: dict[str, TriMesh] = {}
    tot_v = tot_out_b = tot_out_a = 0
    max_prot_b = 0.0
    for k, m in bones_tps.items():
        clr = 1.2 if k.startswith(("pp", "mp", "dp", "sesamoid")) else 1.5
        mc, st = contain_bone_inside_skin(m, skin_tree, skin_pts, skin_normals, min_clearance_mm=clr, max_passes=6)
        bones_reg[k] = mc
        tot_v += st["n_verts"]
        tot_out_b += st["outside_before"]
        tot_out_a += st["outside_after"]
        max_prot_b = max(max_prot_b, st["max_prot_before_mm"])
    return bones_reg, {
        "total_leg_bone_verts": tot_v,
        "verts_outside_skin_before": tot_out_b,
        "verts_outside_skin_before_pct": round(100.0 * tot_out_b / max(tot_v, 1), 2),
        "max_bone_protrusion_before_mm": round(max_prot_b, 2),
        "verts_outside_skin_after": tot_out_a,
        "verts_outside_skin_after_pct": round(100.0 * tot_out_a / max(tot_v, 1), 2),
    }


def split_leg_tendon_and_muscle(muscles_reg: Mapping[str, TriMesh], z_ankle: float) -> tuple[TriMesh, TriMesh]:
    """Split distal leg extrinsic tendons from proximal muscle bellies plus named tendons."""
    ext_reg = muscles_reg["leg_extrinsic"]
    cut_z = z_ankle + LEG_TENDON_CUT_OFFSET_MM
    tendon_faces = np.flatnonzero(ext_reg.centroids[:, 2] < cut_z)
    belly_faces = np.flatnonzero(ext_reg.centroids[:, 2] >= cut_z)
    tendon_mesh = concat_meshes([
        submesh_by_faces(ext_reg, tendon_faces),
        muscles_reg["calcaneal_tendon"],
        muscles_reg["iliotibial_tract"],
        muscles_reg["plantar_ligament"],
    ])
    muscle_mesh = concat_meshes([
        submesh_by_faces(ext_reg, belly_faces),
        muscles_reg["thigh_muscles"],
        muscles_reg["calf_pure"],
        muscles_reg["foot_intrinsic"],
    ])
    return tendon_mesh, muscle_mesh


def fit_leg_warp(
    bp_lm_raw: Mapping[str, np.ndarray],
    soma_lm: Mapping[str, np.ndarray],
    bp_meta: Mapping[str, float],
    soma_meta: Mapping[str, float],
    *,
    fit_thigh: Sequence[str] = LEG_FIT_THIGH,
    fit_shank: Sequence[str] = LEG_FIT_SHANK,
    fit_foot: Sequence[str] = LEG_FIT_FOOT,
    heldout_keys: Sequence[str] = LEG_SKIN_HELDOUT_ALL,
    check_disjoint: bool = True,
) -> tuple[dict[str, Any], Callable[[np.ndarray], np.ndarray], dict[str, np.ndarray]]:
    """Fit Stage 1 articulated alignment and Stage 2 3-piece TPS for one leg."""
    if check_disjoint:
        fit_set = set(fit_thigh) | set(fit_shank) | set(fit_foot)
        overlap = sorted(fit_set & set(heldout_keys))
        if overlap:
            raise ValueError(f"held-out landmarks entered leg Stage 2 fit: {overlap}")
    fr = _build_leg_stage1_params(bp_lm_raw, soma_lm, bp_meta, soma_meta)
    bp_lm_1 = {k: stage1_leg_warp_pts(v[None, :], fr)[0] for k, v in bp_lm_raw.items()}

    tps_th = RBFInterpolator(
        np.array([bp_lm_1[k] for k in fit_thigh]),
        np.array([soma_lm[k] - bp_lm_1[k] for k in fit_thigh]),
        kernel="thin_plate_spline", smoothing=LEG_TPS_SMOOTHING_THIGH,
    )
    tps_sh = RBFInterpolator(
        np.array([bp_lm_1[k] for k in fit_shank]),
        np.array([soma_lm[k] - bp_lm_1[k] for k in fit_shank]),
        kernel="thin_plate_spline", smoothing=LEG_TPS_SMOOTHING_SHANK,
    )
    tps_ft = RBFInterpolator(
        np.array([bp_lm_1[k] for k in fit_foot]),
        np.array([soma_lm[k] - bp_lm_1[k] for k in fit_foot]),
        kernel="thin_plate_spline", smoothing=LEG_TPS_SMOOTHING_FOOT,
    )
    z_kn, z_mal, z_ank = soma_meta["z_knee"], soma_meta["z_malleoli"], soma_meta["z_ankle"]
    mal_s, uf_s = soma_lm["mal_center"], fr["b_ft_s"][:, 0]

    def tps_eval(pts: np.ndarray) -> np.ndarray:
        w_sh = np.clip((z_kn + 25.0 - pts[:, 2]) / 50.0, 0.0, 1.0)
        w_sh = w_sh * w_sh * (3.0 - 2.0 * w_sh)
        leg_d = (1.0 - w_sh[:, None]) * tps_th(pts) + w_sh[:, None] * tps_sh(pts)
        w_ft = _foot_blend_weight(pts, z_mal, z_ank, mal_s, uf_s)
        return (1.0 - w_ft[:, None]) * leg_d + w_ft[:, None] * tps_ft(pts)

    return fr, tps_eval, bp_lm_1


def register_leg_side(
    side: str,
    soma_mesh_mm: TriMesh,
    bp_skin_mm: TriMesh,
    bones_raw: Mapping[str, TriMesh],
    muscles_raw: Mapping[str, TriMesh],
    veins_raw: TriMesh,
    skin_tree: cKDTree,
    skin_pts: np.ndarray,
    skin_normals: np.ndarray,
) -> LegRegistrationResult:
    """Run Stage 1 + 3-piece Stage 2 TPS + toe articulation + Stage 3 containment for one leg."""
    sign = 1.0 if side == "left" else -1.0
    soma_meta = find_leg_joints_from_skin(soma_mesh_mm, sign)
    bp_meta = find_leg_joints_from_skin(bp_skin_mm, sign)
    soma_lm = extract_skin_leg_landmarks(soma_mesh_mm, soma_meta)
    bp_lm_raw = extract_skin_leg_landmarks(bp_skin_mm, bp_meta)
    soma_toes = track_soma_toes(soma_mesh_mm, sign, soma_meta["z_sole"])

    fr, tps_eval, bp_lm_1 = fit_leg_warp(bp_lm_raw, soma_lm, bp_meta, soma_meta)
    z_mal = soma_meta["z_malleoli"]

    fit_err = {k: round(float(np.linalg.norm((bp_lm_1[k] + tps_eval(bp_lm_1[k][None, :])[0]) - soma_lm[k])), 2) for k in LEG_FIT_ALL}
    ho_err = {k: round(float(np.linalg.norm((bp_lm_1[k] + tps_eval(bp_lm_1[k][None, :])[0]) - soma_lm[k])), 2) for k in LEG_SKIN_HELDOUT_ALL}

    def warp_mesh(mesh: TriMesh) -> TriMesh:
        v1 = stage1_leg_warp_pts(mesh.vertices, fr)
        return mesh.copy_with_vertices(v1 + tps_eval(v1))

    bones_tps = {k: warp_mesh(m) for k, m in bones_raw.items()}
    muscles_tps = {k: warp_mesh(m) for k, m in muscles_raw.items()}
    veins_tps = warp_mesh(veins_raw)
    bones_art, muscles_reg, veins_reg, toe_ho, toe_missing = _articulate_toes_and_lbs(
        bones_tps, muscles_tps, veins_tps, soma_toes, z_mal
    )
    ho_err.update(toe_ho)
    bones_reg, containment = _contain_leg_bones(bones_art, skin_tree, skin_pts, skin_normals)
    return LegRegistrationResult(
        soma_lm=soma_lm,
        soma_meta=soma_meta,
        bones_reg=bones_reg,
        muscles_reg=muscles_reg,
        veins_reg=veins_reg,
        fit_errors_mm=fit_err,
        heldout_errors_mm=ho_err,
        containment=containment,
        stage1_scales=fr["scales"],
        missing_heldout_slices=toe_missing,
    )
