"""Deterministic offline builder for the committed per-face body tissue field.

Fetches (on request) and SHA-256-verifies BodyParts3D 4.0 (CC BY 4.0), registers
both arms, both legs/feet, and the thoracic/back torso to the canonical
``mhr-soma-v1`` rest surface, bakes per-face depth to bone, backing class
(bone / tendon / muscle when supported), distance to the nearest named
superficial vein where covered, per-face validity flags, and honest per-segment
held-out registration error with ``low_confidence`` marking.

The core bake and writer functions operate directly on ``TriMesh`` inputs so
synthetic fixture tests exercise the full pipeline without the 136 MB atlas.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import urllib.request
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from body_anatomy_leg import (
    LEG_BONE_IDS,
    LEG_HELDOUT_BY_SEGMENT,
    LEG_MUSCLE_GROUPS_BASE,
    LEG_NAMED_SUPERFICIAL_VEINS,
    LEG_SITE_TO_SEGMENT,
    LEG_SITES,
    LEG_TENDON_CUT_OFFSET_MM,
    LEG_TPS_SMOOTHING_FOOT,
    LEG_TPS_SMOOTHING_SHANK,
    LEG_TPS_SMOOTHING_THIGH,
    LegRegistrationResult,
    register_leg_side,
    split_leg_tendon_and_muscle,
)
from body_anatomy_mesh import (
    RayBVH,
    TriMesh,
    concat_meshes,
    face_geometry,
    parse_obj_text,
    sample_surface_points,
    submesh_by_faces,
    vertex_normals,
)
from body_anatomy_nerves import (
    DISTAL_ARM_NERVE_SITES,
    LOWER_LEG_NERVE_SITES,
    NerveBakeResult,
    bilateral_nerve_agreement,
    build_arm_nerve_corridors,
    build_cutaneous_nerve_manifest,
    build_leg_nerve_corridors,
    evaluate_corridors_on_points,
    summarize_nerve_bake,
)
from body_anatomy_reg import (
    HELDOUT_BY_SEGMENT,
    TPS_SMOOTHING_DISTAL,
    TPS_SMOOTHING_UPPER,
    ArmRegistrationResult,
    register_arm_side,
)
from body_anatomy_torso import (
    TORSO_BONE_IDS,
    TORSO_HELDOUT_BY_SEGMENT,
    TORSO_MIDLINE_MUSCLE_IDS,
    TORSO_MUSCLE_ELEMENTS_BASE,
    TORSO_SITE_TO_SEGMENT,
    TORSO_SITES,
    TORSO_TPS_SMOOTHING,
    TorsoRegistrationResult,
    register_torso,
)
from scipy.spatial import cKDTree
from tatbot_contracts.digest import sha256_file
from tatbot_surface.anatomy import (
    ANATOMY_AUTHORITY,
    ANATOMY_SCHEMA,
    BACKING_CODE,
    EXPECTED_BODY,
    FLAG_BACKING_CLASS_VALID,
    FLAG_BONE_PROTRUSION_CLAMPED,
    FLAG_CUTANEOUS_NERVE_VALID,
    FLAG_DEPTH_TO_BONE_VALID,
    FLAG_INTEROSSEOUS_GAP,
    FLAG_LOW_CONFIDENCE,
    FLAG_MAPPED,
    FLAG_SUPERFICIAL_VEIN_VALID,
    RECORD_BYTES,
    RECORD_FIELDS,
    RECORD_LAYOUT,
    SENTINEL_01MM,
    UNIT_M,
    pack_anatomy_records,
)
from tatbot_surface.gltf_surface import load_canonical_surface

BUILDER_NAME = "scripts/build_body_anatomy.py"
BUILDER_VERSION = 10
RNG_SEED = 42
RAY_ORIGIN_OFFSET_MM = 0.05
TENDON_SPLIT_OFFSET_MM = 40.0
TORSO_MAX_HIT_TO_NEAREST_BONE_FRAC = 0.25
TORSO_MAX_SKIN_THICKNESS_FRAC = 0.50
DISTAL_LEG_GUARD_SITES: tuple[str, ...] = ("ankle", "heel", "instep", "foot_top", "sole", "toes")
BP3D_SKIN_ELEMENT_ID = "FJ2810"

BP3D_ARCHIVE_URL = "https://dbarchive.biosciencedbc.jp/data/bodyparts3d/LATEST/isa_BP3D_4.0_obj_99.zip"
BP3D_ARCHIVE_FILENAME = "isa_BP3D_4.0_obj_99.zip"
BP3D_ARCHIVE_PREFIX = "isa_BP3D_4.0_obj_99"
BP3D_ARCHIVE_SHA256 = "ac7d9ab0b3d75b4c75445f0f39e3782f309bbb321d2191f449773107ae504793"
BP3D_VERSION = "4.0 (isa_BP3D_4.0_obj_99)"
BP3D_LICENSE_SPDX = "CC-BY-4.0"
BP3D_LICENSE_URL = "https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html"
BP3D_LICENSE_CHECKED_DATE = "2026-12-13"
BP3D_CREDIT = "BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International"

ARM_SITES: tuple[str, ...] = (
    "shoulder_cap",
    "bicep",
    "tricep",
    "elbow",
    "elbow_ditch",
    "forearm",
    "wrist",
    "hand",
    "palm",
    "knuckles",
    "fingers",
    "thumb",
)

SITE_TO_SEGMENT: dict[str, str] = {
    "shoulder_cap": "upper_arm",
    "bicep": "upper_arm",
    "tricep": "upper_arm",
    "elbow": "elbow",
    "elbow_ditch": "elbow",
    "forearm": "forearm",
    "wrist": "wrist",
    "hand": "hand",
    "palm": "hand",
    "knuckles": "knuckles",
    "fingers": "digits",
    "thumb": "digits",
    **LEG_SITE_TO_SEGMENT,
    **TORSO_SITE_TO_SEGMENT,
}

ALL_MAPPED_SITES: tuple[str, ...] = ARM_SITES + LEG_SITES + TORSO_SITES

BONE_IDS: dict[str, dict[str, str]] = {
    "left": {
        "clavicle": "FJ3237", "scapula": "FJ3279", "humerus": "FJ3262",
        "radius": "FJ3277", "ulna": "FJ3286",
        "scaphoid": "FJ3278", "lunate": "FJ3268", "triquetral": "FJ3285", "pisiform": "FJ3276",
        "trapezium": "FJ3283", "trapezoid": "FJ3284", "capitate": "FJ3257", "hamate": "FJ3261",
        "mc1": "FJ3240", "mc2": "FJ3243", "mc3": "FJ3246", "mc4": "FJ3249", "mc5": "FJ3252",
        "pp1": "FJ3318", "dp1": "FJ3188",
        "pp2": "FJ3313", "mp2": "FJ3296", "dp2": "FJ3183",
        "pp3": "FJ3316", "mp3": "FJ3299", "dp3": "FJ3186",
        "pp4": "FJ3317", "mp4": "FJ3291", "dp4": "FJ3187",
        "pp5": "FJ3314", "mp5": "FJ3297", "dp5": "FJ3184",
    },
    "right": {
        "clavicle": "FJ3362", "scapula": "FJ3384", "humerus": "FJ3368",
        "radius": "FJ3349", "ulna": "FJ3391",
        "scaphoid": "FJ3383", "lunate": "FJ3374", "triquetral": "FJ3390", "pisiform": "FJ3382",
        "trapezium": "FJ3388", "trapezoid": "FJ3389", "capitate": "FJ3361", "hamate": "FJ3367",
        "mc1": "FJ3350", "mc2": "FJ3352", "mc3": "FJ3354", "mc4": "FJ3356", "mc5": "FJ3358",
        "pp1": "FJ3327", "dp1": "FJ3198",
        "pp2": "FJ3322", "mp2": "FJ3303", "dp2": "FJ3193",
        "pp3": "FJ3325", "mp3": "FJ3306", "dp3": "FJ3196",
        "pp4": "FJ3326", "mp4": "FJ3292", "dp4": "FJ3197",
        "pp5": "FJ3323", "mp5": "FJ3304", "dp5": "FJ3194",
    },
}

MUSCLE_GROUPS_BASE: dict[str, tuple[str, ...]] = {
    "deltoid": ("FJ1467", "FJ1468", "FJ1513"),
    "biceps_group": ("FJ1478", "FJ1512", "FJ1486", "FJ1488"),
    "triceps_group": ("FJ1477", "FJ1479", "FJ1480"),
    "anconeus": ("FJ1485",),
    "forearm_extrinsic": (
        "FJ1472", "FJ1517", "FJ1484", "FJ1487", "FJ1489", "FJ1490",
        "FJ1491", "FJ1492", "FJ1493", "FJ1494", "FJ1495",
        "FJ1473", "FJ1518", "FJ1475", "FJ1499", "FJ1496", "FJ1497", "FJ1498", "FJ1502",
    ),
    "forearm_pure": ("FJ1474", "FJ1503", "FJ1505", "FJ1516"),
    "retinaculum": ("FJ1471",),
    "thenar": ("FJ1469", "FJ1481", "FJ1483", "FJ1501", "FJ1514", "FJ1515"),
    "hypothenar": ("FJ1466", "FJ1470", "FJ1482"),
    "hand_intrinsic": ("FJ1509", "FJ1510", "FJ1511"),
}

NAMED_SUPERFICIAL_VEINS: dict[str, tuple[dict[str, str], ...]] = {
    "left": (
        {"element_id": "FJ2220", "fma": "FMA:13326", "name": "left cephalic vein"},
        {"element_id": "FJ2218", "fma": "FMA:22910", "name": "left basilic vein"},
        {"element_id": "FJ2235", "fma": "FMA:22965", "name": "left median cubital vein"},
        {"element_id": "FJ2234", "fma": "FMA:22969", "name": "left median antebrachial vein"},
        {"element_id": "FJ2228", "fma": "FMA:62507", "name": "dorsal venous network of left hand"},
    ),
    "right": (
        {"element_id": "FJ2272", "fma": "FMA:13325", "name": "right cephalic vein"},
        {"element_id": "FJ2270", "fma": "FMA:22909", "name": "right basilic vein"},
        {"element_id": "FJ2287", "fma": "FMA:22964", "name": "right median cubital vein"},
        {"element_id": "FJ2286", "fma": "FMA:22968", "name": "right median antebrachial vein"},
        {"element_id": "FJ2280", "fma": "FMA:62506", "name": "dorsal venous network of right hand"},
    ),
}


@dataclass(frozen=True)
class SideBakeResult:
    """Baked per-face arrays and diagnostics for one body region or limb side."""

    face_ids: np.ndarray
    depth_to_bone_mm: np.ndarray
    dist_to_bone_3d_mm: np.ndarray
    dist_to_vein_mm: np.ndarray
    backing_code: np.ndarray
    flags: np.ndarray
    segment_metrics: dict[str, Any]
    spot_checks: dict[str, Any]
    protruding_faces_after: int
    dist_to_nerve_mm: np.ndarray | None = None
    nerve_bake: NerveBakeResult | None = None
    nerve_face_ids: np.ndarray | None = None


def ensure_bp3d_archive(
    archive_path: Path,
    *,
    fetch: bool = False,
    url: str = BP3D_ARCHIVE_URL,
    expected_sha256: str = BP3D_ARCHIVE_SHA256,
) -> Path:
    """Verify (and optionally fetch) the BodyParts3D archive by SHA-256."""
    path = Path(archive_path)
    if path.is_file():
        _verify_archive_digest(path, expected_sha256)
    elif fetch:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            download = Path(tmp) / path.name
            urllib.request.urlretrieve(url, download)
            _verify_archive_digest(download, expected_sha256)
            download.replace(path)
    else:
        raise FileNotFoundError(f"BodyParts3D archive not found at {path}; pass --fetch or --archive")
    return path


def _verify_archive_digest(path: Path, expected_sha256: str) -> None:
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"archive sha256 mismatch for {path}: got {actual}, expected {expected_sha256}")


class Bp3dArchiveReader:
    """Reads verified OBJ elements directly from ``isa_BP3D_4.0_obj_99.zip``."""

    def __init__(self, archive_path: Path) -> None:
        self._zf = zipfile.ZipFile(archive_path, "r")
        self.element_sha256s: dict[str, str] = {}

    def __enter__(self) -> Bp3dArchiveReader:
        return self

    def __exit__(self, *_exc) -> None:
        self._zf.close()

    def load_obj(self, element_id: str) -> TriMesh:
        member = f"{BP3D_ARCHIVE_PREFIX}/{element_id}.obj"
        raw = self._zf.read(member)
        self.element_sha256s[f"{element_id}.obj"] = hashlib.sha256(raw).hexdigest()
        return parse_obj_text(raw.decode("utf-8", errors="replace"))


def load_bp3d_arm(reader: Bp3dArchiveReader, side: str) -> tuple[dict[str, TriMesh], dict[str, TriMesh], TriMesh]:
    """Load bones, muscle groups, and superficial veins for one side."""
    suf = "M" if side == "left" else ""
    bones = {name: reader.load_obj(eid) for name, eid in BONE_IDS[side].items()}
    muscles = {
        group: concat_meshes([reader.load_obj(base + suf) for base in ids])
        for group, ids in MUSCLE_GROUPS_BASE.items()
    }
    veins = concat_meshes([reader.load_obj(item["element_id"]) for item in NAMED_SUPERFICIAL_VEINS[side]])
    return bones, muscles, veins


def load_bp3d_leg(reader: Bp3dArchiveReader, side: str) -> tuple[dict[str, TriMesh], dict[str, TriMesh], TriMesh]:
    """Load lower-limb bones, muscle/tendon groups, and superficial veins for one side."""
    suf = "M" if side == "left" else ""
    bones = {name: reader.load_obj(eid) for name, eid in LEG_BONE_IDS[side].items()}
    muscles = {
        group: concat_meshes([reader.load_obj(base + suf) for base in ids])
        for group, ids in LEG_MUSCLE_GROUPS_BASE.items()
    }
    veins = concat_meshes([reader.load_obj(item["element_id"]) for item in LEG_NAMED_SUPERFICIAL_VEINS[side]])
    return bones, muscles, veins


def load_bp3d_torso(reader: Bp3dArchiveReader) -> tuple[dict[str, TriMesh], TriMesh]:
    """Load thoracic/lumbar/girdle bones and torso muscles."""
    bones = {name: reader.load_obj(eid) for name, eid in TORSO_BONE_IDS.items()}
    muscles = concat_meshes(
        [reader.load_obj(base) for base in TORSO_MUSCLE_ELEMENTS_BASE]
        + [reader.load_obj(base + "M") for base in TORSO_MUSCLE_ELEMENTS_BASE]
        + [reader.load_obj(eid) for eid in TORSO_MIDLINE_MUSCLE_IDS]
    )
    return bones, muscles


def split_tendon_and_muscle(
    muscles_reg: Mapping[str, TriMesh],
    x_wrist: float,
    sign: float,
) -> tuple[TriMesh, TriMesh]:
    """Split extrinsic forearm muscles into distal tendons vs proximal bellies."""
    ext_reg = muscles_reg["forearm_extrinsic"]
    ext_x = ext_reg.centroids[:, 0] * sign
    cut = x_wrist - TENDON_SPLIT_OFFSET_MM
    tendon_faces = np.flatnonzero(ext_x > cut)
    belly_faces = np.flatnonzero(ext_x <= cut)
    pure_groups = [
        mesh for name, mesh in muscles_reg.items()
        if name not in ("retinaculum", "forearm_extrinsic")
    ]
    tendon_mesh = concat_meshes([submesh_by_faces(ext_reg, tendon_faces), muscles_reg["retinaculum"]])
    muscle_mesh = concat_meshes([submesh_by_faces(ext_reg, belly_faces), *pure_groups])
    return tendon_mesh, muscle_mesh


def classify_backing_faces(
    d_bone: np.ndarray,
    d_tendon: np.ndarray,
    d_muscle: np.ndarray,
    max_depth_mm: float | np.ndarray = np.inf,
) -> np.ndarray:
    """Classify the nearest finite hit on the bounded inward ray."""
    depths = np.column_stack((d_bone, d_tendon, d_muscle))
    codes = np.array([BACKING_CODE[name] for name in ("bone", "tendon", "muscle")], dtype=np.uint8)
    hit = np.isfinite(depths) & (depths <= np.asarray(max_depth_mm)[..., None])
    first = codes[np.argmin(np.where(hit, depths, np.inf), axis=1)]
    first[~hit.any(axis=1)] = BACKING_CODE["unmapped"]
    return first


def _olecranon_backing(
    patch: TriMesh, origins: np.ndarray, inward: np.ndarray, first_bone_mm: np.ndarray,
) -> np.ndarray:
    """Does the first bone intersection lie on the registered olecranon landmark?"""
    # Allow only roundoff beyond the first bone, so bones in front occlude the patch.
    limit = first_bone_mm - RAY_ORIGIN_OFFSET_MM + 1e-8
    return np.isfinite(RayBVH(patch).first_hit(origins, inward, limit))


def _summarize_heldout_segments(
    heldout_errors_mm: Mapping[str, float],
    by_segment: Mapping[str, Sequence[str]],
) -> dict[str, dict[str, Any]]:
    segs: dict[str, dict[str, Any]] = {}
    for seg, names in by_segment.items():
        vals = [float(heldout_errors_mm[n]) for n in names if n in heldout_errors_mm]
        if not vals:
            continue
        segs[seg] = {
            "n_heldout": len(vals),
            "mean_mm": round(float(np.mean(vals)), 2),
            "median_mm": round(float(np.median(vals)), 2),
            "max_mm": round(float(np.max(vals)), 2),
            "landmarks_mm": {n: round(float(heldout_errors_mm[n]), 2) for n in names if n in heldout_errors_mm},
            "low_confidence_threshold_mm": round(float(np.mean(vals)), 2),
        }
    return segs


def _inherit_joint_segment(
    segs: dict[str, dict[str, Any]],
    joint_name: str,
    proximal: str,
    distal: str,
) -> None:
    if proximal in segs and distal in segs:
        thresh = round(max(segs[proximal]["mean_mm"], segs[distal]["mean_mm"]), 2)
        segs[joint_name] = {
            "n_heldout": 0,
            "inherited_from": [proximal, distal],
            "mean_mm": thresh,
            "median_mm": thresh,
            "max_mm": round(max(segs[proximal]["max_mm"], segs[distal]["max_mm"]), 2),
            "landmarks_mm": {},
            "low_confidence_threshold_mm": thresh,
        }


def compute_segment_errors(heldout_errors_mm: Mapping[str, float]) -> dict[str, dict[str, Any]]:
    """Summarize arm held-out errors per segment and derive honest low-confidence thresholds."""
    segs = _summarize_heldout_segments(heldout_errors_mm, HELDOUT_BY_SEGMENT)
    _inherit_joint_segment(segs, "elbow", "upper_arm", "forearm")
    if "knuckles" in segs and "digits" in segs:
        segs["knuckles"]["low_confidence_threshold_mm"] = round(
            max(segs["knuckles"]["mean_mm"], segs["digits"]["mean_mm"]), 2
        )
    return segs


TOE_PROXY_NOTE = (
    "Skin-derived joint-location proxies evaluated on observed interior Y cross-sections "
    "(50% toe1, 45% toes 2-5 between web-derived MTP and tip); missing slices are reported "
    "explicitly in missing_slices rather than interpolated."
)


def compute_leg_segment_errors(
    heldout_errors_mm: Mapping[str, float],
    *,
    missing_slices: Sequence[str] = (),
) -> dict[str, dict[str, Any]]:
    """Summarize leg/foot held-out errors per segment with inherited knee threshold."""
    segs = _summarize_heldout_segments(heldout_errors_mm, LEG_HELDOUT_BY_SEGMENT)
    _inherit_joint_segment(segs, "knee", "thigh", "lower_leg")
    toe_keys = LEG_HELDOUT_BY_SEGMENT["toes"]
    missing_set = set(missing_slices)
    toe_missing = [n for n in toe_keys if n in missing_set or n not in heldout_errors_mm]
    if "toes" in segs:
        segs["toes"]["evaluation_kind"] = "skin_derived_proxy"
        segs["toes"]["proxy_note"] = TOE_PROXY_NOTE
        segs["toes"]["missing_slices"] = toe_missing
    elif toe_missing:
        thresh = float(segs["foot"]["low_confidence_threshold_mm"]) if "foot" in segs else 0.0
        segs["toes"] = {
            "n_heldout": 0,
            "evaluation_kind": "skin_derived_proxy",
            "proxy_note": TOE_PROXY_NOTE,
            "missing_slices": toe_missing,
            "landmarks_mm": {},
            "low_confidence_threshold_mm": thresh,
        }
    return segs


def compute_torso_segment_errors(heldout_errors_mm: Mapping[str, float]) -> dict[str, dict[str, Any]]:
    """Summarize torso held-out errors per segment."""
    segs = _summarize_heldout_segments(heldout_errors_mm, TORSO_HELDOUT_BY_SEGMENT)
    for item in segs.values():
        item["max_threshold_mm"] = item["low_confidence_threshold_mm"]
    return segs


def assign_face_flags(
    sites: np.ndarray,
    out_normals: np.ndarray,
    d_bone_mm: np.ndarray,
    d_bone_3d_mm: np.ndarray,
    d_vein_mm: np.ndarray,
    backing_code: np.ndarray,
    protruding: np.ndarray,
    segment_errors: Mapping[str, Mapping[str, Any]],
    *,
    grazing_or_clamped: np.ndarray | None = None,
    d_nerve_mm: np.ndarray | None = None,
) -> np.ndarray:
    """Compute per-face validity, diagnostic, and bone/registration ``low_confidence`` flag bits."""
    n = len(sites)
    flags = np.full(n, FLAG_MAPPED, dtype=np.uint8)
    bone_hit = np.isfinite(d_bone_mm)
    valid_ray = bone_hit if grazing_or_clamped is None else bone_hit & ~grazing_or_clamped
    flags[valid_ray] |= FLAG_DEPTH_TO_BONE_VALID
    flags[~bone_hit] |= FLAG_INTEROSSEOUS_GAP
    flags[backing_code != 0] |= FLAG_BACKING_CLASS_VALID
    flags[np.isfinite(d_vein_mm)] |= FLAG_SUPERFICIAL_VEIN_VALID
    if d_nerve_mm is not None:
        flags[np.isfinite(d_nerve_mm)] |= FLAG_CUTANEOUS_NERVE_VALID
    flags[protruding] |= FLAG_BONE_PROTRUSION_CLAMPED
    low_conf = _compute_low_confidence_mask(sites, out_normals, d_bone_mm, d_bone_3d_mm, bone_hit, segment_errors)
    if grazing_or_clamped is not None:
        low_conf |= grazing_or_clamped
    flags[low_conf] |= FLAG_LOW_CONFIDENCE
    return flags


def _compute_low_confidence_mask(
    sites: np.ndarray,
    out_normals: np.ndarray,
    d_bone_mm: np.ndarray,
    d_bone_3d_mm: np.ndarray,
    bone_hit: np.ndarray,
    segment_errors: Mapping[str, Mapping[str, Any]],
) -> np.ndarray:
    effective_depth = np.where(bone_hit, d_bone_mm, d_bone_3d_mm)
    thresholds = np.zeros(len(sites), dtype=np.float64)
    for site_name, seg_name in SITE_TO_SEGMENT.items():
        if seg_name in segment_errors:
            thresholds[sites == site_name] = float(segment_errors[seg_name]["low_confidence_threshold_mm"])
    # Rounding to the published 0.1 mm grid can move a depth below the threshold.
    stored_steps = np.rint(effective_depth * 1e-3 / UNIT_M)
    stored_depth_mm = stored_steps / 10.0
    below_error = np.minimum(effective_depth, stored_depth_mm) < thresholds
    # Known clinical-ultrasound or shoulder-girdle shortfall zones flagged conservatively.
    us_shortfall = (
        ((sites == "wrist") & (out_normals[:, 2] > 0.35))
        | ((sites == "elbow") & (out_normals[:, 1] > 0.35))
        | ((sites == "forearm") & (out_normals[:, 1] > 0.55))
        | ((sites == "shoulder_cap") & (~bone_hit))
    )
    return below_error | us_shortfall


def _compute_guarded_bone_rays(
    c_sel: np.ndarray,
    in_n: np.ndarray,
    d_bone: np.ndarray,
    d_bone_3d: np.ndarray,
    near_bone_pts: np.ndarray,
    skin_exit_mm: np.ndarray,
    *,
    grazing_ray_guard: bool | np.ndarray,
    max_skin_thickness_frac: float | None,
    max_hit_to_nearest_bone_frac: float | None,
) -> np.ndarray | None:
    if grazing_ray_guard is False and max_hit_to_nearest_bone_frac is None and max_skin_thickness_frac is None:
        return None
    bone_hit = np.isfinite(d_bone)
    raw_guarded = bone_hit & (d_bone == 0.0)
    if max_hit_to_nearest_bone_frac is not None:
        hit_pts = c_sel + np.where(bone_hit, d_bone, 0.0)[:, None] * in_n
        hit_to_near = np.linalg.norm(hit_pts - near_bone_pts, axis=1)
        has_exit = np.isfinite(skin_exit_mm)
        raw_guarded |= bone_hit & has_exit & (hit_to_near > max_hit_to_nearest_bone_frac * skin_exit_mm)
        raw_guarded |= bone_hit & (~has_exit) & (d_bone > 2.0 * d_bone_3d)
    elif grazing_ray_guard is not False:
        raw_guarded |= bone_hit & (d_bone > 2.0 * d_bone_3d)
    if max_skin_thickness_frac is not None:
        raw_guarded |= bone_hit & np.isfinite(skin_exit_mm) & (d_bone > max_skin_thickness_frac * skin_exit_mm)
    if isinstance(grazing_ray_guard, np.ndarray):
        return raw_guarded & grazing_ray_guard
    return raw_guarded


def bake_arm_surface_fields(
    skin_mesh_mm: TriMesh,
    face_ids: np.ndarray,
    face_sites: np.ndarray,
    bone_mesh: TriMesh,
    tendon_mesh: TriMesh,
    muscle_mesh: TriMesh,
    vein_mesh: TriMesh,
    segment_errors: Mapping[str, Mapping[str, Any]],
    *,
    skin_bvh: RayBVH | None = None,
    olecranon_patch: TriMesh | None = None,
    bone_samples: int = 140_000,
    vein_samples: int = 80_000,
    max_ray_cap_mm: float = 180.0,
    fallback_ray_bound_mm: float = 150.0,
    grazing_ray_guard: bool | np.ndarray = True,
    max_skin_thickness_frac: float | None = None,
    max_hit_to_nearest_bone_frac: float | None = None,
    nerve_dist_mm: np.ndarray | None = None,
    seed: int = RNG_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bake depth-to-bone, 3D bone dist, vein dist, backing class, protrusion, and flags."""
    centroids, normals, _ = face_geometry(skin_mesh_mm)
    c_sel = centroids[face_ids]
    out_n = normals[face_ids]
    in_n = -out_n
    s_bvh = skin_bvh if skin_bvh is not None else RayBVH(skin_mesh_mm)
    bone_bvh = RayBVH(bone_mesh)
    tendon_bvh = RayBVH(tendon_mesh)
    muscle_bvh = RayBVH(muscle_mesh)

    origins = c_sel + RAY_ORIGIN_OFFSET_MM * in_n
    thick = s_bvh.first_hit(origins, in_n, np.full(len(face_ids), np.inf)) + RAY_ORIGIN_OFFSET_MM
    skin_exit_mm = np.where(np.isfinite(thick), thick, np.nan)
    ray_bound = np.maximum(
        np.where(thick <= max_ray_cap_mm + RAY_ORIGIN_OFFSET_MM, thick, fallback_ray_bound_mm) - 0.1,
        1.0,
    )

    protruding = np.isfinite(bone_bvh.first_hit(c_sel - 3.0 * in_n, in_n, np.full(len(face_ids), 3.0)))
    d_bone = bone_bvh.first_hit(origins, in_n, ray_bound) + RAY_ORIGIN_OFFSET_MM
    d_bone = np.where(protruding, 0.0, d_bone)
    d_tendon = tendon_bvh.first_hit(origins, in_n, ray_bound) + RAY_ORIGIN_OFFSET_MM
    d_muscle = muscle_bvh.first_hit(origins, in_n, ray_bound) + RAY_ORIGIN_OFFSET_MM
    backing = classify_backing_faces(d_bone, d_tendon, d_muscle, skin_exit_mm)
    if olecranon_patch is not None:
        # The muscle envelope includes its insertion over this subcutaneous prominence.
        elbow = np.flatnonzero(
            (face_sites == "elbow") & (out_n[:, 1] > 0.35) & (backing == BACKING_CODE["muscle"]) & (d_bone <= skin_exit_mm)
        )
        on_patch = _olecranon_backing(olecranon_patch, origins[elbow], in_n[elbow], d_bone[elbow])
        backing[elbow[on_patch]] = BACKING_CODE["bone"]

    b_pts, _ = sample_surface_points(bone_mesh, bone_samples, seed=seed)
    bone_cloud = np.vstack([bone_mesh.vertices, b_pts])
    d_bone_3d, near_bone_idx = cKDTree(bone_cloud).query(c_sel)
    if len(vein_mesh.faces) > 0:
        v_pts, _ = sample_surface_points(vein_mesh, vein_samples, seed=seed)
        d_vein_3d, _ = cKDTree(np.vstack([vein_mesh.vertices, v_pts])).query(c_sel)
    else:
        d_vein_3d = np.full(len(face_ids), np.nan, dtype=np.float64)

    guarded = _compute_guarded_bone_rays(
        c_sel,
        in_n,
        d_bone,
        d_bone_3d,
        bone_cloud[near_bone_idx],
        skin_exit_mm,
        grazing_ray_guard=grazing_ray_guard,
        max_skin_thickness_frac=max_skin_thickness_frac,
        max_hit_to_nearest_bone_frac=max_hit_to_nearest_bone_frac,
    )

    flags = assign_face_flags(
        face_sites, out_n, d_bone, d_bone_3d, d_vein_3d, backing, protruding, segment_errors,
        grazing_or_clamped=guarded, d_nerve_mm=nerve_dist_mm,
    )
    if guarded is not None:
        d_bone[guarded] = np.nan
    return d_bone, d_bone_3d, d_vein_3d, backing, flags, protruding


def _decode_regions(regions: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    codes = np.asarray(regions["faces"], dtype=np.int64)
    names = np.asarray([*regions["sites"], ""], dtype=object)
    site = names[np.where(codes >= 0, codes // 4, len(names) - 1)].astype(str)
    lat = np.asarray(["none", "left", "right", "none"], dtype=object)[np.where(codes >= 0, codes % 4, 0)].astype(str)
    return site, lat


def _summarize_mask(d_bone: np.ndarray, d_bone_3d: np.ndarray, flags: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "hit_pct": 0.0, "low_confidence_pct": 0.0, "med_mm": None}
    vals = d_bone[mask]
    hits = vals[np.isfinite(vals)]
    lc_pct = round(100.0 * float(((flags[mask] & FLAG_LOW_CONFIDENCE) != 0).mean()), 1)
    return {
        "n": n,
        "hit_pct": round(100.0 * len(hits) / n, 1),
        "low_confidence_pct": lc_pct,
        "med_mm": round(float(np.median(hits)), 2) if len(hits) else None,
        "q25_mm": round(float(np.percentile(hits, 25)), 2) if len(hits) else None,
        "q75_mm": round(float(np.percentile(hits, 75)), 2) if len(hits) else None,
        "d3d_med_mm": round(float(np.median(d_bone_3d[mask])), 2),
    }


def _spot_checks(
    centroids: np.ndarray,
    normals: np.ndarray,
    face_sites: np.ndarray,
    d_bone: np.ndarray,
    d_bone_3d: np.ndarray,
    flags: np.ndarray,
    reg: ArmRegistrationResult,
) -> dict[str, Any]:
    sign = float(reg.soma_meta["sign"])
    ax = centroids[:, 0] * sign
    x_el, x_wr = float(reg.soma_meta["x_elbow"]), float(reg.soma_meta["x_wrist"])
    xmcp = float(reg.soma_lm["middle_mcp_center"][0] * sign)
    nz, ny = normals[:, 2], normals[:, 1]
    masks = {
        "shoulder_cap": face_sites == "shoulder_cap",
        "elbow_olecranon": (ax >= x_el - 20) & (ax <= x_el + 20) & (ny > 0.5),
        "ulnar_border_forearm": (ax >= x_el + 40) & (ax <= x_wr - 25) & (ny > 0.65),
        "wrist_dorsal": (ax >= x_wr - 15) & (ax <= x_wr + 20) & (nz > 0.35),
        "wrist_volar": (ax >= x_wr - 15) & (ax <= x_wr + 20) & (nz < -0.35),
        "hand_dorsal": (ax >= x_wr + 20) & (ax <= xmcp - 10) & (nz > 0.35),
        "knuckles_mcp": (ax >= xmcp - 14) & (ax <= xmcp + 12) & (nz > 0.35) & (centroids[:, 1] > -22),
        "fingers_dorsal": (ax > xmcp + 16) & (nz > 0.35) & (centroids[:, 1] > -22),
        "fingers_volar": (ax > xmcp + 16) & (nz < -0.35) & (centroids[:, 1] > -22),
    }
    return {name: _summarize_mask(d_bone, d_bone_3d, flags, mask) for name, mask in masks.items()}


def _leg_spot_checks(
    centroids: np.ndarray,
    normals: np.ndarray,
    face_sites: np.ndarray,
    d_bone: np.ndarray,
    d_bone_3d: np.ndarray,
    flags: np.ndarray,
    reg: LegRegistrationResult,
) -> dict[str, Any]:
    sign = float(reg.soma_meta["sign"])
    z_kn, z_mal = float(reg.soma_meta["z_knee"]), float(reg.soma_meta["z_malleoli"])
    masks = {
        "thigh": face_sites == "thigh",
        "knee_patella": (face_sites == "knee") & (normals[:, 1] < -0.65),
        "prox_shin_ant": (face_sites == "shin") & (centroids[:, 2] > z_kn - 110.0) & (normals[:, 1] < -0.5),
        "shin_crest": (face_sites == "shin") & (normals[:, 1] < -0.75),
        "calf": face_sites == "calf",
        "achilles": face_sites == "achilles",
        "ankle_inner": (face_sites == "ankle") & (normals[:, 0] * sign < -0.5) & (centroids[:, 2] > z_mal - 10.0),
        "heel": face_sites == "heel",
        "instep": face_sites == "instep",
        "foot_top": face_sites == "foot_top",
        "sole": face_sites == "sole",
        "toes": face_sites == "toes",
    }
    return {name: _summarize_mask(d_bone, d_bone_3d, flags, mask) for name, mask in masks.items()}


def _torso_spot_checks(
    centroids: np.ndarray,
    face_sites: np.ndarray,
    d_bone: np.ndarray,
    d_bone_3d: np.ndarray,
    flags: np.ndarray,
) -> dict[str, Any]:
    masks = {
        "chest": face_sites == "chest",
        "pec": face_sites == "pec",
        "sternum": face_sites == "sternum",
        "sternum_upper_midline": (face_sites == "sternum") & (np.abs(centroids[:, 0]) < 25.0) & (centroids[:, 2] > 270.0),
        "underboob": face_sites == "underboob",
        "collarbone": face_sites == "collarbone",
        "ribs": face_sites == "ribs",
        "traps": face_sites == "traps",
        "upper_back": face_sites == "upper_back",
        "shoulder_blade": face_sites == "shoulder_blade",
        "mid_back": face_sites == "mid_back",
        "lower_back": face_sites == "lower_back",
        "spine": face_sites == "spine",
        "sacrum": face_sites == "sacrum",
    }
    return {name: _summarize_mask(d_bone, d_bone_3d, flags, mask) for name, mask in masks.items()}


def _bilateral_metrics(
    left_bones: Mapping[str, TriMesh],
    right_bones: Mapping[str, TriMesh],
    left_bake: SideBakeResult,
    right_bake: SideBakeResult,
    centroids: np.ndarray,
    *,
    skip_bones: tuple[str, ...] = ("clavicle", "scapula"),
) -> dict[str, Any]:
    surf_diffs: list[float] = []
    for bname in left_bones:
        if bname in skip_bones:
            continue
        vl = left_bones[bname].vertices
        vr = right_bones[bname].vertices.copy()
        vr[:, 0] *= -1.0
        d1, _ = cKDTree(vl).query(vr)
        d2, _ = cKDTree(vr).query(vl)
        surf_diffs.append(0.5 * (float(d1.mean()) + float(d2.mean())))
    cl = centroids[left_bake.face_ids]
    cr = centroids[right_bake.face_ids].copy()
    cr[:, 0] *= -1.0
    d_match, idx_match = cKDTree(cr).query(cl)
    close = d_match < 6.0
    dbl, dbr = left_bake.depth_to_bone_mm[close], right_bake.depth_to_bone_mm[idx_match[close]]
    both = np.isfinite(dbl) & np.isfinite(dbr)
    d3l, d3r = left_bake.dist_to_bone_3d_mm[close], right_bake.dist_to_bone_3d_mm[idx_match[close]]
    return {
        "n_paired_faces_lt6mm": int(close.sum()),
        "n_paired_ray_hits": int(both.sum()),
        "bone_surface_median_mm": round(float(np.median(surf_diffs)), 2),
        "bone_surface_mean_mm": round(float(np.mean(surf_diffs)), 2),
        "ray_depth_abs_diff_median_mm": round(float(np.median(np.abs(dbl[both] - dbr[both]))), 2),
        "ray_depth_corr": round(float(np.corrcoef(dbl[both], dbr[both])[0, 1]), 4),
        "dist3d_abs_diff_median_mm": round(float(np.median(np.abs(d3l - d3r))), 2),
        "dist3d_corr": round(float(np.corrcoef(d3l, d3r)[0, 1]), 4),
    }


def _builder_source_sha256(repo: Path) -> str:
    h = hashlib.sha256()
    for rel in (
        "python/tatbot_surface/src/tatbot_surface/anatomy.py",
        "scripts/build_body_anatomy.py",
        "scripts/lib/body_anatomy_builder.py",
        "scripts/lib/body_anatomy_reg.py",
        "scripts/lib/body_anatomy_leg.py",
        "scripts/lib/body_anatomy_torso.py",
        "scripts/lib/body_anatomy_nerves.py",
        "scripts/lib/body_anatomy_mesh.py",
    ):
        p = repo / rel
        h.update(rel.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def render_notice_text(manifest: Mapping[str, Any]) -> str:
    """Render the plain-text NOTICE carried beside the asset in the public export."""
    src = manifest["sources"][0]
    payload = manifest["payload"]
    text = (
        "NOTICE — Derived Per-Face Body Anatomy Asset\n"
        "============================================\n\n"
        f"Asset files: {payload['path']}, {Path(payload['path']).with_suffix('.json').name}\n"
        f"Payload SHA-256: {payload['sha256']}\n"
        f"Authority: {manifest['authority']} (starting-settings and measurement prior; never a motion limit)\n\n"
        "Upstream Attribution\n"
        "--------------------\n"
        f"Credit: {src['credit']}\n"
        f"Source: {src['name']} {src['version']}\n"
        f"URL: {src['url']}\n"
        f"Archive SHA-256: {src['archive_sha256']}\n"
        f"Element files used: {len(src.get('file_sha256s') or {})} (individual SHA-256 digests recorded in manifest)\n"
        f"License: {src['spdx_license']} ({src['license_url']})\n"
        f"License verified: {src['license_checked_date']}\n"
    )
    if "distal_arm_soft_tissue" in manifest.get("validation", {}):
        text += (
            "\nDistal Arm Registration\n"
            "-----------------------\n"
            "After joint alignment and spline fitting, the forearm and hand donor tissues were deformed "
            "toward the inside of the skin. Treat backing class and vein distance here as low-confidence "
            "priors even on faces with a confident bone estimate. See the canonical validation record.\n"
        )
    nerves = manifest.get("cutaneous_nerves")
    if isinstance(nerves, Mapping) and nerves.get("corridors"):
        nerve_names = sorted({str(c["nerve"]) for c in nerves["corridors"]})
        text += (
            "\nCutaneous Nerve Corridors (Authored Prior)\n"
            "------------------------------------------\n"
            "Origin: Authored surface-anatomy prior, NOT a measurement and NOT derived from any third-party nerve mesh.\n"
            f"Corridors ({len(nerves['corridors'])} bilateral): {', '.join(nerve_names)}.\n"
            "Anchors: Registered BodyParts3D 4.0 (CC BY 4.0) bone landmarks; no Share-Alike or third-party nerve geometry.\n"
            "References: Gray's Anatomy (42nd ed., Sec. 6 Ch. 50-51, Sec. 9 Ch. 78-79); "
            "Moore's Clinically Oriented Anatomy (9th ed., Ch. 3 & Ch. 7).\n"
            "Confidence: Independent of bone low_confidence (encoded in bit 15 of dist_to_cutaneous_nerve_01mm); "
            "faces inside any corridor's stated tapered half-width set cutaneous_nerve_low_confidence.\n"
        )
    return text


def write_anatomy_bundle(
    out_dir: Path,
    stem: str,
    depth_to_bone_m: np.ndarray,
    dist_to_bone_3d_m: np.ndarray,
    dist_to_vein_m: np.ndarray,
    backing_code: np.ndarray,
    flags: np.ndarray,
    *,
    body: Mapping[str, str],
    sources: Sequence[Mapping[str, Any]],
    validation: Mapping[str, Any],
    coverage: Mapping[str, Any],
    builder: Mapping[str, Any],
    dist_to_nerve_m: np.ndarray | None = None,
    cutaneous_nerve_low_confidence: np.ndarray | None = None,
    cutaneous_nerves: Mapping[str, Any] | None = None,
    write_notice: bool = True,
) -> tuple[Path, Path]:
    """Write ``<stem>.anatomy.bin``, ``<stem>.anatomy.json``, and optionally ``NOTICE``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_bin = pack_anatomy_records(
        depth_to_bone_m, dist_to_bone_3d_m, dist_to_vein_m, backing_code, flags,
        dist_to_cutaneous_nerve_m=dist_to_nerve_m,
        cutaneous_nerve_low_confidence=cutaneous_nerve_low_confidence,
    )
    bin_name = f"{stem}.anatomy.bin"
    json_name = f"{stem}.anatomy.json"
    bin_path = out_dir / bin_name
    json_path = out_dir / json_name
    bin_path.write_bytes(raw_bin)
    payload_sha = hashlib.sha256(raw_bin).hexdigest()
    manifest: dict[str, Any] = {
        "schema": ANATOMY_SCHEMA,
        "authority": ANATOMY_AUTHORITY,
        "note": "Prior only: selects starting settings and where to measure; never a motion limit.",
        "body": dict(body),
        "payload": {
            "path": bin_name,
            "sha256": payload_sha,
            "face_count": len(depth_to_bone_m),
            "record_bytes": RECORD_BYTES,
            "byte_length": len(raw_bin),
            "endian": "little",
            "layout": RECORD_LAYOUT,
            "unit_m": UNIT_M,
            "unit_mm": 0.1,
            "sentinel": SENTINEL_01MM,
            "fields": RECORD_FIELDS,
        },
        "coverage": dict(coverage),
        "sources": [dict(s) for s in sources],
        "builder": dict(builder),
        "validation": dict(validation),
    }
    if cutaneous_nerves is not None:
        manifest["cutaneous_nerves"] = dict(cutaneous_nerves)
    json_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if write_notice:
        (out_dir / "NOTICE").write_text(render_notice_text(manifest), encoding="utf-8")
    return json_path, bin_path


def _side_skin_cloud(
    skin_pts: np.ndarray,
    skin_normals: np.ndarray,
    side: str,
) -> tuple[cKDTree, np.ndarray, np.ndarray]:
    sign = 1.0 if side == "left" else -1.0
    mask = skin_pts[:, 0] * sign > 0.0
    pts, nrm = skin_pts[mask], skin_normals[mask]
    return cKDTree(pts), pts, nrm


def _bake_registered_arm_sites(
    reg: ArmRegistrationResult, soma_mesh_mm: TriMesh, arm_fids: np.ndarray, arm_sites: np.ndarray,
    seg_errors: Mapping[str, Mapping[str, Any]], skin_bvh: RayBVH, *, distal: bool,
    nerve_dist_mm: np.ndarray | None = None,
) -> tuple[np.ndarray, ...]:
    bones_arm = concat_meshes([m for k, m in reg.bones_reg.items() if k not in ("clavicle", "scapula")])
    tendon_mesh, muscle_mesh = split_tendon_and_muscle(
        reg.muscles_reg, float(reg.soma_meta["x_wrist"]), float(reg.soma_meta["sign"])
    )
    return bake_arm_surface_fields(
        soma_mesh_mm, arm_fids, arm_sites, bones_arm, tendon_mesh, muscle_mesh, reg.veins_reg,
        seg_errors, skin_bvh=skin_bvh, olecranon_patch=reg.olecranon_patch, grazing_ray_guard=distal,
        nerve_dist_mm=nerve_dist_mm,
    )


def _bake_one_side(
    side: str,
    reader: Bp3dArchiveReader,
    soma_mesh_mm: TriMesh,
    centroids_mm: np.ndarray,
    normals: np.ndarray,
    site: np.ndarray,
    lat: np.ndarray,
    skin_tree: cKDTree,
    skin_pts: np.ndarray,
    skin_normals: np.ndarray,
    skin_bvh: RayBVH,
) -> tuple[ArmRegistrationResult, SideBakeResult]:
    raw = load_bp3d_arm(reader, side)
    arm_fids = np.flatnonzero((lat == side) & np.isin(site, ARM_SITES))
    arm_sites = site[arm_fids]
    proximal = np.isin(arm_sites, ("shoulder_cap", "bicep", "tricep", "elbow", "elbow_ditch"))
    side_tree, side_pts, side_nrm = _side_skin_cloud(skin_pts, skin_normals, side)

    # Elbow landmarks enter both splines. Area-weighted samples also depend on
    # the entire arm mesh. Bake each site's rays and distances in its own frame.
    reg_prox = register_arm_side(side, soma_mesh_mm, *raw, skin_tree, skin_pts, skin_normals, distal_registration=False)
    proximal_errors = compute_segment_errors(reg_prox.heldout_errors_mm)
    upper = _bake_registered_arm_sites(reg_prox, soma_mesh_mm, arm_fids[proximal], arm_sites[proximal], proximal_errors, skin_bvh, distal=False)

    reg = register_arm_side(side, soma_mesh_mm, *raw, skin_tree, skin_pts, skin_normals, distal_registration=True)
    seg_errors = compute_segment_errors(reg.heldout_errors_mm)
    distal_fids = arm_fids[~proximal]
    arm_corridors = build_arm_nerve_corridors(side, reg.bones_reg, BONE_IDS[side], seg_errors, skin_bvh, side_tree, side_pts, side_nrm)
    nerve_bake = evaluate_corridors_on_points(centroids_mm[distal_fids], arm_corridors)
    lower = _bake_registered_arm_sites(
        reg, soma_mesh_mm, distal_fids, arm_sites[~proximal], seg_errors, skin_bvh, distal=True,
        nerve_dist_mm=nerve_bake.dist_mm,
    )
    for segment in ("upper_arm", "elbow"):
        seg_errors[segment] = proximal_errors[segment]
    order = np.argsort(np.r_[arm_fids[proximal], distal_fids])
    d_bone, d_bone_3d, d_vein, backing, flags, protruding = (
        np.concatenate(pair)[order] for pair in zip(upper, lower, strict=True)
    )
    d_nerve = np.concatenate([np.full(int(proximal.sum()), np.nan, dtype=np.float64), nerve_bake.dist_mm])[order]
    spots = _spot_checks(centroids_mm[arm_fids], normals[arm_fids], arm_sites, d_bone, d_bone_3d, flags, reg)
    return reg, SideBakeResult(
        face_ids=arm_fids,
        depth_to_bone_mm=d_bone,
        dist_to_bone_3d_mm=d_bone_3d,
        dist_to_vein_mm=d_vein,
        backing_code=backing,
        flags=flags,
        segment_metrics=seg_errors,
        spot_checks=spots,
        protruding_faces_after=int(protruding.sum()),
        dist_to_nerve_mm=d_nerve,
        nerve_bake=nerve_bake,
        nerve_face_ids=distal_fids,
    )


def _bake_one_leg_side(
    side: str,
    reader: Bp3dArchiveReader,
    bp_skin_mm: TriMesh,
    soma_mesh_mm: TriMesh,
    centroids_mm: np.ndarray,
    normals: np.ndarray,
    site: np.ndarray,
    lat: np.ndarray,
    skin_tree: cKDTree,
    skin_pts: np.ndarray,
    skin_normals: np.ndarray,
    skin_bvh: RayBVH,
) -> tuple[LegRegistrationResult, SideBakeResult]:
    bones_raw, muscles_raw, veins_raw = load_bp3d_leg(reader, side)
    reg = register_leg_side(
        side, soma_mesh_mm, bp_skin_mm, bones_raw, muscles_raw, veins_raw, skin_tree, skin_pts, skin_normals
    )
    seg_errors = compute_leg_segment_errors(reg.heldout_errors_mm, missing_slices=reg.missing_heldout_slices)
    leg_fids = np.flatnonzero((lat == side) & np.isin(site, LEG_SITES))
    leg_sites = site[leg_fids]
    bones_leg = concat_meshes(list(reg.bones_reg.values()))
    tendon_mesh, muscle_mesh = split_leg_tendon_and_muscle(reg.muscles_reg, float(reg.soma_meta["z_ankle"]))

    side_tree, side_pts, side_nrm = _side_skin_cloud(skin_pts, skin_normals, side)
    leg_corridors = build_leg_nerve_corridors(side, reg.bones_reg, LEG_BONE_IDS[side], seg_errors, skin_bvh, side_tree, side_pts, side_nrm)
    nerve_mask = np.isin(leg_sites, LOWER_LEG_NERVE_SITES)
    nerve_bake = evaluate_corridors_on_points(centroids_mm[leg_fids[nerve_mask]], leg_corridors)
    d_nerve_leg = np.full(len(leg_fids), np.nan, dtype=np.float64)
    d_nerve_leg[nerve_mask] = nerve_bake.dist_mm

    d_bone, d_bone_3d, d_vein, backing, flags, protruding = bake_arm_surface_fields(
        soma_mesh_mm, leg_fids, leg_sites, bones_leg, tendon_mesh, muscle_mesh, reg.veins_reg,
        seg_errors, skin_bvh=skin_bvh, max_ray_cap_mm=260.0, fallback_ray_bound_mm=220.0,
        grazing_ray_guard=np.isin(leg_sites, DISTAL_LEG_GUARD_SITES), nerve_dist_mm=d_nerve_leg,
    )
    spots = _leg_spot_checks(centroids_mm[leg_fids], normals[leg_fids], leg_sites, d_bone, d_bone_3d, flags, reg)
    return reg, SideBakeResult(
        face_ids=leg_fids,
        depth_to_bone_mm=d_bone,
        dist_to_bone_3d_mm=d_bone_3d,
        dist_to_vein_mm=d_vein,
        backing_code=backing,
        flags=flags,
        segment_metrics=seg_errors,
        spot_checks=spots,
        protruding_faces_after=int(protruding.sum()),
        dist_to_nerve_mm=d_nerve_leg,
        nerve_bake=nerve_bake,
        nerve_face_ids=leg_fids[nerve_mask],
    )


def _bake_torso(
    reader: Bp3dArchiveReader,
    bp_skin_mm: TriMesh,
    soma_mesh_mm: TriMesh,
    centroids_mm: np.ndarray,
    site: np.ndarray,
    skin_tree: cKDTree,
    skin_pts: np.ndarray,
    skin_normals: np.ndarray,
    skin_bvh: RayBVH,
) -> tuple[TorsoRegistrationResult, SideBakeResult]:
    bones_raw, muscles_raw = load_bp3d_torso(reader)
    reg = register_torso(soma_mesh_mm, bp_skin_mm, bones_raw, muscles_raw, skin_tree, skin_pts, skin_normals)
    seg_errors = compute_torso_segment_errors(reg.heldout_errors_mm)
    torso_fids = np.flatnonzero(np.isin(site, TORSO_SITES))
    torso_sites = site[torso_fids]
    bones_torso = concat_meshes(list(reg.bones_reg.values()))
    empty_mesh = TriMesh(np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32))
    d_bone, d_bone_3d, d_vein, backing, flags, protruding = bake_arm_surface_fields(
        soma_mesh_mm, torso_fids, torso_sites, bones_torso, empty_mesh, reg.muscles_reg, empty_mesh,
        seg_errors, skin_bvh=skin_bvh, bone_samples=180_000, max_ray_cap_mm=360.0, fallback_ray_bound_mm=300.0,
        grazing_ray_guard=False,
        max_hit_to_nearest_bone_frac=TORSO_MAX_HIT_TO_NEAREST_BONE_FRAC,
        max_skin_thickness_frac=TORSO_MAX_SKIN_THICKNESS_FRAC,
    )
    spots = _torso_spot_checks(centroids_mm[torso_fids], torso_sites, d_bone, d_bone_3d, flags)
    return reg, SideBakeResult(
        face_ids=torso_fids,
        depth_to_bone_mm=d_bone,
        dist_to_bone_3d_mm=d_bone_3d,
        dist_to_vein_mm=d_vein,
        backing_code=backing,
        flags=flags,
        segment_metrics=seg_errors,
        spot_checks=spots,
        protruding_faces_after=int(protruding.sum()),
    )


def _summarize_side_validation(
    reg: ArmRegistrationResult | LegRegistrationResult,
    bake: SideBakeResult,
    face_key: str,
    heldout_prefix: str,
) -> dict[str, Any]:
    out = {
        face_key: int(len(bake.face_ids)),
        "bone_ray_hit_pct": round(100.0 * float(np.isfinite(bake.depth_to_bone_mm).mean()), 1),
        "low_confidence_pct": round(100.0 * float(((bake.flags & FLAG_LOW_CONFIDENCE) != 0).mean()), 1),
        "protruding_faces_after": bake.protruding_faces_after,
        "bone_containment": reg.containment,
        "stage1_scales": reg.stage1_scales,
        "fit_residual_mean_mm": round(float(np.mean(list(reg.fit_errors_mm.values()))), 2),
        f"{heldout_prefix}_mean_mm": round(float(np.mean(list(reg.heldout_errors_mm.values()))), 2),
        f"{heldout_prefix}_median_mm": round(float(np.median(list(reg.heldout_errors_mm.values()))), 2),
        "spot_checks": bake.spot_checks,
    }
    if isinstance(reg, ArmRegistrationResult) and reg.soft_tissue_containment is not None:
        out["soft_tissue_containment"] = reg.soft_tissue_containment
    return out


def _combine_bilateral_segments(
    bakes: Mapping[str, SideBakeResult],
    seg_names: Sequence[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for seg in seg_names:
        l_seg = bakes["left"].segment_metrics[seg]
        r_seg = bakes["right"].segment_metrics[seg]
        out[seg] = {
            "left": l_seg,
            "right": r_seg,
            "max_threshold_mm": round(max(l_seg["low_confidence_threshold_mm"], r_seg["low_confidence_threshold_mm"]), 2),
        }
    return out


def _assemble_validation(
    arm_regs: Mapping[str, ArmRegistrationResult],
    arm_bakes: Mapping[str, SideBakeResult],
    leg_regs: Mapping[str, LegRegistrationResult],
    leg_bakes: Mapping[str, SideBakeResult],
    torso_reg: TorsoRegistrationResult,
    torso_bake: SideBakeResult,
    centroids_mm: np.ndarray,
) -> dict[str, Any]:
    segments_combined: dict[str, Any] = {}
    segments_combined.update(_combine_bilateral_segments(arm_bakes, ("upper_arm", "elbow", "forearm", "wrist", "hand", "knuckles", "digits")))
    segments_combined.update(_combine_bilateral_segments(leg_bakes, ("thigh", "knee", "lower_leg", "ankle", "foot", "toes")))
    segments_combined.update(torso_bake.segment_metrics)
    return {
        "registration_method": {
            "arms": (
                "Shoulder through elbow use the envelope-centered registration. Forearm, wrist and hand use "
                "stationary-ulna pronation and circumferential soft-tissue correction. Both use piecewise TPS. "
                "Segment thresholds and face statistics use each site's frame. Arm mesh and fit diagnostics "
                "describe the distal registration. The wrist residual shares its section with the fit."
            ),
            "legs": "stage1_articulated_yaw_foot + 3piece_tps + toe_articulation_lbs + sampled_skin_normal_containment",
            "torso": "stage1_pose_invariant_z_xy + regularized_tps + sampled_skin_normal_containment",
        },
        "tps_smoothing_mm2": {
            "upper_arm": TPS_SMOOTHING_UPPER,
            "distal_arm": TPS_SMOOTHING_DISTAL,
            "thigh": LEG_TPS_SMOOTHING_THIGH,
            "shank": LEG_TPS_SMOOTHING_SHANK,
            "foot": LEG_TPS_SMOOTHING_FOOT,
            "torso": TORSO_TPS_SMOOTHING,
        },
        "low_confidence_policy": (
            "Face flagged low_confidence if raw or stored depth (bone ray, or 3D distance on miss) is below the segment threshold, "
            "or in documented clinical-US / girdle shortfall zones "
            "(dorsal wrist, posterior olecranon, subcutaneous forearm ulnar border, shoulder_cap ray miss). "
            "Grazing (ray > 2 * d3d) or clamped-zero hits on distal arms (forearm, wrist, hand, palm, knuckles, fingers, thumb) "
            "and distal legs/feet (ankle, heel, instep, foot_top, sole, toes), plus thoracic/back torso rays whose hit point "
            "lies more than 25% of opposing skin thickness from the nearest bone sample (||p_hit - p_near|| > 0.25 * skin_exit), "
            "exceeds half the opposing skin thickness (ray > 0.50 * skin_exit), or clamps to zero, also set "
            "low_confidence. These faces store the ray sentinel and retain d3d, with depth_to_bone_valid and interosseous_gap both clear."
        ),
        "distal_arm_soft_tissue": {
            "sites": list(DISTAL_ARM_NERVE_SITES),
            "sides": ["left", "right"],
            "fields": ["backing_class", "dist_to_superficial_vein_01mm"],
            "is_measurement": False,
            "confidence": "low",
            "limitations": (
                "The skin constraint changes internal spacing and can leave intersecting facets. "
                "Landmark residuals precede containment. No independent soft-tissue landmarks validate the result. "
                "The face low_confidence bit concerns the bone prior separately."
            ),
        },
        "segments": segments_combined,
        "sides": {
            side: _summarize_side_validation(arm_regs[side], arm_bakes[side], "n_arm_faces", "heldout_all_18")
            for side in ("left", "right")
        },
        "bilateral_agreement": _bilateral_metrics(
            arm_regs["left"].bones_reg, arm_regs["right"].bones_reg, arm_bakes["left"], arm_bakes["right"], centroids_mm
        ),
        "leg_sides": {
            side: {
                **_summarize_side_validation(
                    leg_regs[side],
                    leg_bakes[side],
                    "n_leg_faces",
                    f"heldout_all_{len(leg_regs[side].heldout_errors_mm)}",
                ),
                "missing_heldout_slices": list(leg_regs[side].missing_heldout_slices),
            }
            for side in ("left", "right")
        },
        "leg_bilateral_agreement": _bilateral_metrics(
            leg_regs["left"].bones_reg, leg_regs["right"].bones_reg, leg_bakes["left"], leg_bakes["right"],
            centroids_mm, skip_bones=(),
        ),
        "torso": {
            "n_torso_faces": int(len(torso_bake.face_ids)),
            "bone_ray_hit_pct": round(100.0 * float(np.isfinite(torso_bake.depth_to_bone_mm).mean()), 1),
            "low_confidence_pct": round(100.0 * float(((torso_bake.flags & FLAG_LOW_CONFIDENCE) != 0).mean()), 1),
            "protruding_faces_after": torso_bake.protruding_faces_after,
            "bone_containment": torso_reg.containment,
            "stage1_scales": torso_reg.stage1_scales,
            "fit_residual_mean_mm": round(float(np.mean(list(torso_reg.fit_errors_mm.values()))), 2),
            "heldout_all_16_mean_mm": round(float(np.mean(list(torso_reg.heldout_errors_mm.values()))), 2),
            "heldout_all_16_median_mm": round(float(np.median(list(torso_reg.heldout_errors_mm.values()))), 2),
            "spot_checks": torso_bake.spot_checks,
        },
    }


def _merge_bakes_into_buffers(
    n_faces: int,
    bakes: Sequence[SideBakeResult],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    depth_m = np.full(n_faces, np.nan, dtype=np.float64)
    d3_m = np.full(n_faces, np.nan, dtype=np.float64)
    vein_m = np.full(n_faces, np.nan, dtype=np.float64)
    nerve_m = np.full(n_faces, np.nan, dtype=np.float64)
    nerve_low_conf = np.zeros(n_faces, dtype=bool)
    backing = np.zeros(n_faces, dtype=np.uint8)
    flags = np.zeros(n_faces, dtype=np.uint8)
    seen = np.zeros(n_faces, dtype=bool)
    for b in bakes:
        if seen[b.face_ids].any():
            raise ValueError("overlapping face assignments across body regions")
        seen[b.face_ids] = True
        depth_m[b.face_ids] = np.where(np.isfinite(b.depth_to_bone_mm), b.depth_to_bone_mm * 1e-3, np.nan)
        d3_m[b.face_ids] = b.dist_to_bone_3d_mm * 1e-3
        vein_m[b.face_ids] = np.where(np.isfinite(b.dist_to_vein_mm), b.dist_to_vein_mm * 1e-3, np.nan)
        if b.dist_to_nerve_mm is not None:
            nerve_m[b.face_ids] = np.where(np.isfinite(b.dist_to_nerve_mm), b.dist_to_nerve_mm * 1e-3, np.nan)
        if b.nerve_bake is not None and b.nerve_face_ids is not None:
            nerve_low_conf[b.nerve_face_ids] = b.nerve_bake.within_width
        backing[b.face_ids] = b.backing_code
        flags[b.face_ids] = b.flags
    return depth_m, d3_m, vein_m, nerve_m, nerve_low_conf, backing, flags


def _assemble_nerve_manifest(
    arm_bakes: Mapping[str, SideBakeResult],
    leg_bakes: Mapping[str, SideBakeResult],
    nerve_low_conf: np.ndarray,
    centroids_mm: np.ndarray,
) -> dict[str, Any]:
    all_corridors = [
        corridor
        for group in (arm_bakes, leg_bakes)
        for side in ("left", "right")
        for corridor in group[side].nerve_bake.corridors
    ]
    nerve_validation = {
        "arm_sides": {
            side: summarize_nerve_bake(arm_bakes[side].nerve_bake, nerve_low_conf[arm_bakes[side].nerve_face_ids])
            for side in ("left", "right")
        },
        "arm_bilateral_agreement": bilateral_nerve_agreement(
            arm_bakes["left"].nerve_face_ids,
            arm_bakes["left"].nerve_bake.dist_mm,
            arm_bakes["right"].nerve_face_ids,
            arm_bakes["right"].nerve_bake.dist_mm,
            centroids_mm,
        ),
        "leg_sides": {
            side: summarize_nerve_bake(leg_bakes[side].nerve_bake, nerve_low_conf[leg_bakes[side].nerve_face_ids])
            for side in ("left", "right")
        },
        "leg_bilateral_agreement": bilateral_nerve_agreement(
            leg_bakes["left"].nerve_face_ids,
            leg_bakes["left"].nerve_bake.dist_mm,
            leg_bakes["right"].nerve_face_ids,
            leg_bakes["right"].nerve_bake.dist_mm,
            centroids_mm,
        ),
    }
    return build_cutaneous_nerve_manifest(all_corridors, validation=nerve_validation)


def build_soma_body_anatomy(
    repo: Path,
    archive_path: Path,
    out_dir: Path,
    *,
    fetch: bool = False,
) -> tuple[Path, Path]:
    """Build the committed arms + legs/feet + torso anatomy asset for ``mhr-soma-v1``."""
    verified = ensure_bp3d_archive(archive_path, fetch=fetch)
    bodies = repo / "web/inkmap/public/bodies"
    glb_path = bodies / "mhr-soma-v1.glb"
    if sha256_file(glb_path) != EXPECTED_BODY["asset_sha256"]:
        raise ValueError("canonical body GLB sha256 mismatch")
    surface = load_canonical_surface(glb_path)
    regions_bytes = (bodies / "mhr-soma-v1.regions.json").read_bytes()
    regions = json.loads(regions_bytes)
    if regions.get("body") != EXPECTED_BODY or len(regions["faces"]) != len(surface.faces):
        raise ValueError("region atlas body binding or face count mismatch")
    site, lat = _decode_regions(regions)
    soma_mm = TriMesh(surface.indexed_vertices.astype(np.float64) * 1000.0, surface.faces.astype(np.int32))
    centroids_mm, normals, _ = face_geometry(soma_mm)
    s_pts, s_fids = sample_surface_points(soma_mm, 180_000, seed=RNG_SEED)
    skin_pts = np.vstack([soma_mm.vertices, s_pts])
    skin_normals = np.vstack([vertex_normals(soma_mm), normals[s_fids]])
    skin_tree = cKDTree(skin_pts)
    skin_bvh = RayBVH(soma_mm)

    arm_regs: dict[str, ArmRegistrationResult] = {}
    arm_bakes: dict[str, SideBakeResult] = {}
    leg_regs: dict[str, LegRegistrationResult] = {}
    leg_bakes: dict[str, SideBakeResult] = {}
    with Bp3dArchiveReader(verified) as reader:
        for side in ("left", "right"):
            arm_regs[side], arm_bakes[side] = _bake_one_side(
                side, reader, soma_mm, centroids_mm, normals, site, lat, skin_tree, skin_pts, skin_normals, skin_bvh
            )
        bp_skin_mm = reader.load_obj(BP3D_SKIN_ELEMENT_ID)
        for side in ("left", "right"):
            leg_regs[side], leg_bakes[side] = _bake_one_leg_side(
                side, reader, bp_skin_mm, soma_mm, centroids_mm, normals, site, lat, skin_tree, skin_pts, skin_normals, skin_bvh
            )
        torso_reg, torso_bake = _bake_torso(
            reader, bp_skin_mm, soma_mm, centroids_mm, site, skin_tree, skin_pts, skin_normals, skin_bvh
        )
        element_shas = dict(sorted(reader.element_sha256s.items()))

    n_faces = len(soma_mm.faces)
    depth_m, d3_m, vein_m, nerve_m, nerve_low_conf, backing, flags = _merge_bakes_into_buffers(
        n_faces, (arm_bakes["left"], arm_bakes["right"], leg_bakes["left"], leg_bakes["right"], torso_bake)
    )
    cutaneous_nerves = _assemble_nerve_manifest(arm_bakes, leg_bakes, nerve_low_conf, centroids_mm)
    sources = [
        {
            "id": "bodyparts3d-4.0",
            "name": "BodyParts3D",
            "version": BP3D_VERSION,
            "url": BP3D_ARCHIVE_URL,
            "archive_filename": BP3D_ARCHIVE_FILENAME,
            "archive_sha256": BP3D_ARCHIVE_SHA256,
            "spdx_license": BP3D_LICENSE_SPDX,
            "license_url": BP3D_LICENSE_URL,
            "license_checked_date": BP3D_LICENSE_CHECKED_DATE,
            "attribution_required": True,
            "credit": BP3D_CREDIT,
            "structures_used": {
                "registration_skin_element": BP3D_SKIN_ELEMENT_ID,
                "arm_bones_per_side": len(BONE_IDS["left"]) - 2,
                "arm_girdle_bones_loaded_not_baked_in_arms": 2,
                "arm_muscle_elements_per_side": sum(len(v) for v in MUSCLE_GROUPS_BASE.values()),
                "leg_bones_per_side": len(LEG_BONE_IDS["left"]),
                "leg_muscle_elements_per_side": sum(len(v) for v in LEG_MUSCLE_GROUPS_BASE.values()),
                "torso_bone_elements": len(TORSO_BONE_IDS),
                "torso_muscle_elements": 2 * len(TORSO_MUSCLE_ELEMENTS_BASE) + len(TORSO_MIDLINE_MUSCLE_IDS),
                "named_superficial_veins": {
                    "arms": NAMED_SUPERFICIAL_VEINS,
                    "legs": LEG_NAMED_SUPERFICIAL_VEINS,
                    "torso": "unmapped (BodyParts3D 4.0 has no dorsal back superficial venous network and only sparse axillary/epigastric veins)",
                },
                "omitted_structures": (
                    "BodyParts3D 4.0 omits latissimus dorsi, rectus abdominis, internal oblique, transversus abdominis, "
                    "subcutaneous adipose tissue, and limb/torso cutaneous nerves."
                ),
                "cutaneous_nerves": (
                    "authored_surface_anatomy_prior (no third-party nerve meshes; 6 bilateral limb nerve corridors "
                    "anchored to registered BodyParts3D 4.0 bone landmarks — see cutaneous_nerves)"
                ),
            },
            "file_sha256s": element_shas,
        }
    ]
    coverage = {
        "regions": ["left_arm", "right_arm", "left_leg", "right_leg", "torso"],
        "sites": list(ALL_MAPPED_SITES),
        "mapped_faces": int(((flags & FLAG_MAPPED) != 0).sum()),
        "total_faces": n_faces,
        "left_arm_faces": int(len(arm_bakes["left"].face_ids)),
        "right_arm_faces": int(len(arm_bakes["right"].face_ids)),
        "left_leg_faces": int(len(leg_bakes["left"].face_ids)),
        "right_leg_faces": int(len(leg_bakes["right"].face_ids)),
        "torso_faces": int(len(torso_bake.face_ids)),
        "cutaneous_nerve_faces": int(((flags & FLAG_CUTANEOUS_NERVE_VALID) != 0).sum()),
        "cutaneous_nerve_sites": list(DISTAL_ARM_NERVE_SITES + LOWER_LEG_NERVE_SITES),
        "unmapped_note": (
            "Anterior/lateral abdomen and groin (stomach, navel, obliques, groin: missing rectus abdominis, "
            "internal oblique, transversus abdominis and adipose), gluteal/hip and axilla (buttock, hip, armpit: "
            "missing adipose pad and hanging-vs-T-pose fold), and head/neck remain "
            "unmapped until source coverage and registration support them."
        ),
    }
    builder_meta = {
        "name": BUILDER_NAME,
        "version": BUILDER_VERSION,
        "seed": RNG_SEED,
        "source_sha256": _builder_source_sha256(repo),
        "regions_sha256": hashlib.sha256(regions_bytes).hexdigest(),
        "backing_policy": (
            "First bone, tendon or muscle on the inward ray bounded by the opposing skin. "
            "A missing skin exit or tissue hit leaves backing_class invalid. At the posterior elbow, "
            "a first bone hit on the registered olecranon landmark takes precedence over its muscle envelope."
        ),
        "tendon_split_offset_mm": TENDON_SPLIT_OFFSET_MM,
        "leg_tendon_cut_offset_mm": LEG_TENDON_CUT_OFFSET_MM,
    }
    validation = _assemble_validation(arm_regs, arm_bakes, leg_regs, leg_bakes, torso_reg, torso_bake, centroids_mm)
    return write_anatomy_bundle(
        out_dir, "mhr-soma-v1", depth_m, d3_m, vein_m, backing, flags,
        dist_to_nerve_m=nerve_m, cutaneous_nerve_low_confidence=nerve_low_conf, cutaneous_nerves=cutaneous_nerves,
        body=EXPECTED_BODY, sources=sources, validation=validation, coverage=coverage, builder=builder_meta,
    )
