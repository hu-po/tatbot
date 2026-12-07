"""Authored surface-anatomy cutaneous nerve corridors anchored to registered BP3D bones.

Constructs deterministic 3D subcutaneous corridors for six limb cutaneous nerves
(no third-party nerve meshes, no copied figures):

Upper limb (distal forearm, wrist, hand, digits):
  - Superficial branch of the radial nerve (*Ramus superficialis nervi radialis*)
  - Dorsal cutaneous branch of the ulnar nerve (*Ramus dorsalis nervi ulnaris*)
  - Palmar cutaneous branch of the median nerve (*Ramus palmaris nervi mediani*)

Lower limb (knee, lower leg, ankle, foot):
  - Sural nerve (*Nervus suralis*)
  - Saphenous nerve (*Nervus saphenus*)
  - Superficial fibular nerve (*Nervus fibularis superficialis*)

Each corridor is a piecewise path anchored to discrete bone landmarks already
registered from BodyParts3D 4.0 (CC BY 4.0), projected to the subcutaneous plane
beneath the SOMA skin surface, with a stated half-width:

    half_width_mm(s) = anatomical_landmark_half_width_mm
                       + local_registration_error_mm(s)
                       + width_growth_per_mm * dist_to_nearest_landmark_mm(s)

Every corridor is an authored surface-anatomy prior, not a measurement. Any face
that falls inside a corridor's tapered half-width envelope (before or after
0.1 mm quantization) sets the independent ``cutaneous_nerve_low_confidence`` bit
(bit 15 of ``dist_to_cutaneous_nerve_01mm``), leaving bone/registration
``FLAG_LOW_CONFIDENCE`` untouched.
"""

from __future__ import annotations

import heapq
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from body_anatomy_mesh import RayBVH, TriMesh
from scipy.spatial import cKDTree

DISTAL_ARM_NERVE_SITES: tuple[str, ...] = (
    "forearm",
    "wrist",
    "hand",
    "palm",
    "knuckles",
    "fingers",
    "thumb",
)

LOWER_LEG_NERVE_SITES: tuple[str, ...] = (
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

SUBCUTANEOUS_DEPTH_MM = 2.0
SUBCUTANEOUS_MIN_DEPTH_MM = 1.5
SUBCUTANEOUS_MAX_DEPTH_MM = 4.0
POLYLINE_STEP_MM = 2.0
MAX_OUTWARD_RAY_MM = 85.0

TEXTBOOK_CITATIONS: dict[str, dict[str, str]] = {
    "grays_42_upper": {
        "work": "Gray's Anatomy: The Anatomical Basis of Clinical Practice",
        "edition": "42nd ed.",
        "editor": "Susan Standring",
        "year": "2020",
        "publisher": "Elsevier",
        "section": "Section 6: Pectoral Girdle and Upper Limb, Chapter 50 (Elbow and forearm) and Chapter 51 (Wrist and hand)",
    },
    "moore_9_upper": {
        "work": "Moore's Clinically Oriented Anatomy",
        "edition": "9th ed.",
        "authors": "Arthur F. Dalley II, Anne M. R. Agur",
        "year": "2023",
        "publisher": "Wolters Kluwer",
        "section": "Chapter 3: Upper Limb (Forearm, Wrist, and Hand — cutaneous nerves and surface anatomy)",
    },
    "grays_42_lower": {
        "work": "Gray's Anatomy: The Anatomical Basis of Clinical Practice",
        "edition": "42nd ed.",
        "editor": "Susan Standring",
        "year": "2020",
        "publisher": "Elsevier",
        "section": "Section 9: Pelvic Girdle and Lower Limb, Chapter 78 (Knee and leg) and Chapter 79 (Ankle and foot)",
    },
    "moore_9_lower": {
        "work": "Moore's Clinically Oriented Anatomy",
        "edition": "9th ed.",
        "authors": "Arthur F. Dalley II, Anne M. R. Agur",
        "year": "2023",
        "publisher": "Wolters Kluwer",
        "section": "Chapter 7: Lower Limb (Knee, Leg, Ankle, and Foot — cutaneous nerves and surface anatomy)",
    },
}


@dataclass(frozen=True)
class CorridorWaypoint:
    """One named control point along a cutaneous nerve corridor."""

    name: str
    point_mm: np.ndarray
    is_landmark_anchor: bool
    bone: str
    element_id: str
    segment: str
    bone_point_mm: np.ndarray
    anatomical_basis: str


@dataclass(frozen=True)
class CorridorBranch:
    """One resampled subcutaneous polyline branch with per-sample stated half-width."""

    name: str
    waypoints: tuple[CorridorWaypoint, ...]
    waypoint_sample_indices: tuple[int, ...]
    sampled_points_mm: np.ndarray
    sampled_arc_mm: np.ndarray
    sampled_landmark_dist_mm: np.ndarray
    sampled_reg_error_mm: np.ndarray
    sampled_half_width_mm: np.ndarray


@dataclass(frozen=True)
class NerveCorridor:
    """One authored cutaneous nerve corridor on one limb side."""

    id: str
    nerve: str
    latin_name: str
    side: str
    region: str
    covered_sites: tuple[str, ...]
    citations: tuple[dict[str, str], ...]
    anatomical_landmark_half_width_mm: float
    width_growth_per_mm: float
    branches: tuple[CorridorBranch, ...]

    @property
    def min_half_width_mm(self) -> float:
        return float(min(float(b.sampled_half_width_mm.min()) for b in self.branches))

    @property
    def max_half_width_mm(self) -> float:
        return float(max(float(b.sampled_half_width_mm.max()) for b in self.branches))

    @property
    def total_length_mm(self) -> float:
        return float(sum(float(b.sampled_arc_mm[-1]) for b in self.branches))


@dataclass(frozen=True)
class NerveBakeResult:
    """Per-face cutaneous nerve distances, local stated widths, and within-width mask."""

    dist_mm: np.ndarray
    half_width_mm: np.ndarray
    within_width: np.ndarray
    nearest_corridor_idx: np.ndarray
    corridors: tuple[NerveCorridor, ...]


def _unit(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        raise ValueError("direction vector must be non-zero")
    return arr / norm


def _bone_extreme(
    mesh: TriMesh,
    primary_axis: np.ndarray,
    primary_pct: float,
    secondary_axis: np.ndarray | None = None,
    secondary_pct: float | None = None,
) -> np.ndarray:
    """Extract a deterministic point on a registered bone mesh by percentile bands."""
    verts = mesh.vertices
    p1 = verts @ _unit(primary_axis)
    band = verts[p1 >= np.percentile(p1, primary_pct)] if primary_pct >= 50.0 else verts[p1 <= np.percentile(p1, primary_pct)]
    if secondary_axis is not None and secondary_pct is not None and len(band) >= 4:
        p2 = band @ _unit(secondary_axis)
        sub = band[p2 >= np.percentile(p2, secondary_pct)] if secondary_pct >= 50.0 else band[p2 <= np.percentile(p2, secondary_pct)]
        if len(sub) > 0:
            band = sub
    return band.mean(axis=0)


def _bone_slab_point(
    mesh: TriMesh,
    axis: np.ndarray,
    target_coord: float,
    half_band_mm: float,
    aspect_axis: np.ndarray | None = None,
    aspect_pct: float = 50.0,
) -> np.ndarray:
    """Extract a point on a bone shaft cross-section slab around ``target_coord``."""
    verts = mesh.vertices
    proj = verts @ _unit(axis)
    slab = verts[np.abs(proj - target_coord) <= half_band_mm]
    if len(slab) < 4:
        slab = verts[np.argsort(np.abs(proj - target_coord))[: min(16, len(verts))]]
    if aspect_axis is None:
        return slab.mean(axis=0)
    p2 = slab @ _unit(aspect_axis)
    sub = slab[p2 >= np.percentile(p2, aspect_pct)] if aspect_pct >= 50.0 else slab[p2 <= np.percentile(p2, aspect_pct)]
    return (sub if len(sub) > 0 else slab).mean(axis=0)


def _project_subcutaneous(
    p_bone: np.ndarray,
    out_dir: np.ndarray,
    skin_bvh: RayBVH,
    side_skin_tree: cKDTree,
    side_skin_pts: np.ndarray,
    side_skin_normals: np.ndarray,
    *,
    depth_mm: float = SUBCUTANEOUS_DEPTH_MM,
) -> np.ndarray:
    """Project a registered bone landmark along ``out_dir`` to subcutaneous depth."""
    u = _unit(out_dir)
    t_hit = float(skin_bvh.first_hit(p_bone[None, :], u[None, :], np.array([MAX_OUTWARD_RAY_MM]))[0])
    if np.isfinite(t_hit) and t_hit > 0.0:
        p_skin = p_bone + t_hit * u
        _, idx = side_skin_tree.query(p_skin)
        n_out = side_skin_normals[int(idx)]
        step = min(depth_mm, 0.5 * t_hit)
        return p_skin - step * n_out
    _, idx = side_skin_tree.query(p_bone)
    return side_skin_pts[int(idx)] - depth_mm * side_skin_normals[int(idx)]


def _clamp_subcutaneous(
    pts: np.ndarray,
    side_skin_tree: cKDTree,
    side_skin_pts: np.ndarray,
    side_skin_normals: np.ndarray,
) -> np.ndarray:
    """Shift interior samples along local skin normals into the subcutaneous layer."""
    if len(pts) <= 2:
        return pts.copy()
    out = pts.copy()
    mid = out[1:-1]
    _, idx = side_skin_tree.query(mid)
    p_s = side_skin_pts[idx]
    n_s = side_skin_normals[idx]
    inward = -np.einsum("ij,ij->i", mid - p_s, n_s)
    # Move only along the skin normal (tangent-preserving) to avoid lateral zig-zag.
    target = np.clip(inward, SUBCUTANEOUS_MIN_DEPTH_MM, SUBCUTANEOUS_MAX_DEPTH_MM)
    delta = target - inward
    mid = mid - delta[:, None] * n_s
    out[1:-1] = mid
    return out


def _segment_reg_error(seg_errors: Mapping[str, Mapping[str, Any]], segment: str) -> float:
    entry = seg_errors.get(segment)
    if entry and "low_confidence_threshold_mm" in entry:
        return float(entry["low_confidence_threshold_mm"])
    return 0.0


def _resample_branch_geometry(
    name: str,
    waypoints: Sequence[CorridorWaypoint],
    seg_errors: Mapping[str, Mapping[str, Any]],
    side_skin_tree: cKDTree,
    side_skin_pts: np.ndarray,
    side_skin_normals: np.ndarray,
    *,
    step_mm: float = POLYLINE_STEP_MM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, ...]]:
    """Resample a waypoint polyline along tangent-plane subcutaneous clamping."""
    if len(waypoints) < 2:
        raise ValueError(f"corridor branch {name!r} requires at least 2 waypoints")

    samples: list[np.ndarray] = [waypoints[0].point_mm.copy()]
    reg_errs: list[float] = [_segment_reg_error(seg_errors, waypoints[0].segment)]
    wp_indices: list[int] = [0]

    for seg_idx in range(len(waypoints) - 1):
        w0, w1 = waypoints[seg_idx], waypoints[seg_idx + 1]
        p0, p1 = w0.point_mm, w1.point_mm
        e0 = _segment_reg_error(seg_errors, w0.segment)
        e1 = _segment_reg_error(seg_errors, w1.segment)
        n_steps = max(1, int(np.ceil(float(np.linalg.norm(p1 - p0)) / step_mm)))
        seg_pts = _clamp_subcutaneous(
            np.linspace(p0, p1, n_steps + 1), side_skin_tree, side_skin_pts, side_skin_normals
        )
        seg_e = np.linspace(e0, e1, n_steps + 1)
        samples.extend(seg_pts[1:])
        reg_errs.extend(float(v) for v in seg_e[1:])
        wp_indices.append(len(samples) - 1)

    pts = np.asarray(samples, dtype=np.float64)
    reg_arr = np.asarray(reg_errs, dtype=np.float64)
    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg_lens)])
    return pts, arc, reg_arr, tuple(wp_indices)


def _build_corridor_graph(
    corridor_id: str,
    branch_defs: Sequence[tuple[str, Sequence[CorridorWaypoint]]],
    branch_geoms: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, ...]]],
) -> tuple[dict[str, CorridorWaypoint], dict[str, list[tuple[str, float]]]]:
    """Build the validated undirected waypoint graph across all branches of one corridor."""
    nodes: dict[str, CorridorWaypoint] = {}
    adj: dict[str, list[tuple[str, float]]] = {}
    seen_spans: set[tuple[str, str]] = set()
    for (_, wps), (_, arc, _, wp_indices) in zip(branch_defs, branch_geoms, strict=True):
        for wp in wps:
            prev = nodes.get(wp.name)
            if prev is None:
                nodes[wp.name] = wp
                adj[wp.name] = []
            elif not np.allclose(prev.point_mm, wp.point_mm, atol=1e-9) or prev.segment != wp.segment:
                raise ValueError(f"corridor {corridor_id!r} waypoint {wp.name!r} differs across branches")
        for k in range(len(wps) - 1):
            a, b = wps[k].name, wps[k + 1].name
            span = (a, b) if a <= b else (b, a)
            if span in seen_spans:
                raise ValueError(f"corridor {corridor_id!r} defines duplicate waypoint span {span!r}")
            seen_spans.add(span)
            seg_arc = float(arc[wp_indices[k + 1]] - arc[wp_indices[k]])
            adj[a].append((b, seg_arc))
            adj[b].append((a, seg_arc))
    return nodes, adj


def _corridor_waypoint_anchor_distances(
    corridor_id: str,
    branch_defs: Sequence[tuple[str, Sequence[CorridorWaypoint]]],
    branch_geoms: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, ...]]],
) -> dict[str, float]:
    """Compute shortest corridor-graph arc distance from every waypoint to any landmark anchor."""
    nodes, adj = _build_corridor_graph(corridor_id, branch_defs, branch_geoms)
    anchors = [name for name, wp in nodes.items() if wp.is_landmark_anchor]
    if not anchors:
        raise ValueError(f"corridor {corridor_id!r} requires at least 1 landmark anchor")

    dist: dict[str, float] = {name: float("inf") for name in nodes}
    pq: list[tuple[float, str]] = [(0.0, name) for name in anchors]
    for name in anchors:
        dist[name] = 0.0
    heapq.heapify(pq)
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            cand = d + w
            if cand < dist[v]:
                dist[v] = cand
                heapq.heappush(pq, (cand, v))

    unreachable = [name for name, d in dist.items() if not np.isfinite(d)]
    if unreachable:
        raise ValueError(f"corridor {corridor_id!r} has waypoints disconnected from landmark anchors: {unreachable}")
    return dist


def _make_waypoint(
    name: str,
    p_bone: np.ndarray,
    out_dir: np.ndarray,
    *,
    is_landmark_anchor: bool,
    bone: str,
    element_id: str,
    segment: str,
    anatomical_basis: str,
    skin_bvh: RayBVH,
    side_skin_tree: cKDTree,
    side_skin_pts: np.ndarray,
    side_skin_normals: np.ndarray,
) -> CorridorWaypoint:
    p_sub = _project_subcutaneous(p_bone, out_dir, skin_bvh, side_skin_tree, side_skin_pts, side_skin_normals)
    return CorridorWaypoint(
        name=name,
        point_mm=p_sub,
        is_landmark_anchor=is_landmark_anchor,
        bone=bone,
        element_id=element_id,
        segment=segment,
        bone_point_mm=p_bone.copy(),
        anatomical_basis=anatomical_basis,
    )


def _build_corridor(
    *,
    corridor_id: str,
    nerve: str,
    latin_name: str,
    side: str,
    region: str,
    covered_sites: tuple[str, ...],
    citation_keys: Sequence[str],
    anatomical_landmark_half_width_mm: float,
    width_growth_per_mm: float,
    branch_defs: Sequence[tuple[str, Sequence[CorridorWaypoint]]],
    seg_errors: Mapping[str, Mapping[str, Any]],
    side_skin_tree: cKDTree,
    side_skin_pts: np.ndarray,
    side_skin_normals: np.ndarray,
) -> NerveCorridor:
    branch_geoms = [
        _resample_branch_geometry(
            bname, wps, seg_errors, side_skin_tree, side_skin_pts, side_skin_normals,
        )
        for bname, wps in branch_defs
    ]
    wp_lm_dist = _corridor_waypoint_anchor_distances(corridor_id, branch_defs, branch_geoms)
    branches_list: list[CorridorBranch] = []
    for (bname, wps), (pts, arc, reg_arr, wp_indices) in zip(branch_defs, branch_geoms, strict=True):
        lm_dist = np.empty(len(pts), dtype=np.float64)
        for k in range(len(wps) - 1):
            i0, i1 = wp_indices[k], wp_indices[k + 1]
            d0 = wp_lm_dist[wps[k].name]
            d1 = wp_lm_dist[wps[k + 1].name]
            s0, s1 = arc[i0], arc[i1]
            seg_s = arc[i0 : i1 + 1]
            lm_dist[i0 : i1 + 1] = np.minimum(d0 + (seg_s - s0), d1 + (s1 - seg_s))
        half_width = anatomical_landmark_half_width_mm + reg_arr + width_growth_per_mm * lm_dist
        branches_list.append(
            CorridorBranch(
                name=bname,
                waypoints=tuple(wps),
                waypoint_sample_indices=wp_indices,
                sampled_points_mm=pts,
                sampled_arc_mm=arc,
                sampled_landmark_dist_mm=lm_dist,
                sampled_reg_error_mm=reg_arr,
                sampled_half_width_mm=half_width,
            )
        )
    return NerveCorridor(
        id=corridor_id,
        nerve=nerve,
        latin_name=latin_name,
        side=side,
        region=region,
        covered_sites=covered_sites,
        citations=tuple(TEXTBOOK_CITATIONS[k] for k in citation_keys),
        anatomical_landmark_half_width_mm=anatomical_landmark_half_width_mm,
        width_growth_per_mm=width_growth_per_mm,
        branches=tuple(branches_list),
    )


def _arm_landmarks(
    side: str,
    bones_reg: Mapping[str, TriMesh],
    bone_ids: Mapping[str, str],
    skin_bvh: RayBVH,
    side_skin_tree: cKDTree,
    side_skin_pts: np.ndarray,
    side_skin_normals: np.ndarray,
) -> dict[str, CorridorWaypoint]:
    """Extract distal-arm cutaneous nerve waypoints from registered BP3D bones."""
    sign = 1.0 if side == "left" else -1.0
    ax_dist = np.array([sign, 0.0, 0.0])
    ax_rad = np.array([0.0, -1.0, 0.0])
    ax_uln = np.array([0.0, 1.0, 0.0])
    ax_dors = np.array([0.0, 0.0, 1.0])
    ax_vol = np.array([0.0, 0.0, -1.0])

    rad_styloid = _bone_extreme(bones_reg["radius"], ax_dist, 97.0, ax_rad, 70.0)
    uln_styloid = _bone_extreme(bones_reg["ulna"], ax_dist, 97.0, ax_uln, 70.0)
    scaphoid_c = bones_reg["scaphoid"].vertices.mean(axis=0)
    trapezium_c = bones_reg["trapezium"].vertices.mean(axis=0)
    pisiform_c = bones_reg["pisiform"].vertices.mean(axis=0)
    triquetral_c = bones_reg["triquetral"].vertices.mean(axis=0)

    rad_emerge = _bone_slab_point(bones_reg["radius"], ax_dist, float(rad_styloid @ ax_dist) - 80.0, 8.0, ax_rad, 80.0)
    uln_origin = _bone_slab_point(bones_reg["ulna"], ax_dist, float(uln_styloid @ ax_dist) - 60.0, 8.0, ax_uln, 80.0)

    wrist_x = 0.5 * (float(scaphoid_c @ ax_dist) + float(pisiform_c @ ax_dist))
    rad_50 = _bone_slab_point(bones_reg["radius"], ax_dist, wrist_x - 50.0, 8.0, ax_vol, 70.0)
    uln_50 = _bone_slab_point(bones_reg["ulna"], ax_dist, wrist_x - 50.0, 8.0, ax_vol, 70.0)
    med_origin = 0.65 * rad_50 + 0.35 * uln_50
    volar_bridge = 0.65 * scaphoid_c + 0.35 * pisiform_c

    mc1_head = _bone_extreme(bones_reg["mc1"], ax_dist, 92.0, ax_dors, 65.0)
    mc2_head = _bone_extreme(bones_reg["mc2"], ax_dist, 92.0, ax_dors, 65.0)
    mc3_head = _bone_extreme(bones_reg["mc3"], ax_dist, 92.0, ax_dors, 65.0)
    mc4_head = _bone_extreme(bones_reg["mc4"], ax_dist, 92.0, ax_dors, 65.0)
    mc5_head = _bone_extreme(bones_reg["mc5"], ax_dist, 92.0, ax_dors, 65.0)
    mc5_base = _bone_extreme(bones_reg["mc5"], ax_dist, 8.0, ax_dors, 65.0)
    mc2_mid = bones_reg["mc2"].vertices.mean(axis=0)
    mc3_mid = bones_reg["mc3"].vertices.mean(axis=0)

    kw = {
        "skin_bvh": skin_bvh,
        "side_skin_tree": side_skin_tree,
        "side_skin_pts": side_skin_pts,
        "side_skin_normals": side_skin_normals,
    }
    return {
        "sbrn_emergence": _make_waypoint(
            "radius_distal_third_emergence", rad_emerge, 0.75 * ax_rad + 0.65 * ax_dors,
            is_landmark_anchor=False, bone="radius", element_id=bone_ids["radius"], segment="forearm",
            anatomical_basis="Fascial piercing beneath brachioradialis ~80 mm proximal to radial styloid", **kw,
        ),
        "radial_styloid": _make_waypoint(
            "radial_styloid", rad_styloid, 0.65 * ax_rad + 0.75 * ax_dors,
            is_landmark_anchor=True, bone="radius", element_id=bone_ids["radius"], segment="wrist",
            anatomical_basis="Dorsoradial crossing over the radial styloid process", **kw,
        ),
        "snuffbox_trapezium": _make_waypoint(
            "snuffbox_trapezium", 0.5 * (scaphoid_c + trapezium_c), 0.45 * ax_rad + 0.90 * ax_dors,
            is_landmark_anchor=True, bone="trapezium", element_id=bone_ids["trapezium"], segment="hand",
            anatomical_basis="Anatomical snuffbox superficial to scaphoid and trapezium", **kw,
        ),
        "mc1_dorsal_mcp": _make_waypoint(
            "mc1_dorsal_mcp", mc1_head, 0.45 * ax_rad + 0.90 * ax_dors,
            is_landmark_anchor=True, bone="mc1", element_id=bone_ids["mc1"], segment="hand",
            anatomical_basis="Lateral dorsal branch over 1st metacarpal head toward dorsal thumb", **kw,
        ),
        "mc2_mc3_dorsal_mcp": _make_waypoint(
            "mc2_mc3_dorsal_mcp", 0.5 * (mc2_head + mc3_head), ax_dors,
            is_landmark_anchor=True, bone="mc2", element_id=bone_ids["mc2"], segment="knuckles",
            anatomical_basis="Medial dorsal branch over 2nd-3rd metacarpal heads", **kw,
        ),
        "dcbun_origin": _make_waypoint(
            "ulna_distal_third_origin", uln_origin, 0.95 * ax_uln + 0.30 * ax_vol,
            is_landmark_anchor=False, bone="ulna", element_id=bone_ids["ulna"], segment="forearm",
            anatomical_basis="Origin ~60 mm proximal to ulnar styloid deep to flexor carpi ulnaris", **kw,
        ),
        "ulnar_styloid_triquetrum": _make_waypoint(
            "ulnar_styloid_triquetrum", 0.5 * (uln_styloid + triquetral_c), 0.70 * ax_uln + 0.70 * ax_dors,
            is_landmark_anchor=True, bone="ulna", element_id=bone_ids["ulna"], segment="wrist",
            anatomical_basis="Dorsoulnar wrap around ulnar styloid and triquetrum", **kw,
        ),
        "mc5_dorsal_base": _make_waypoint(
            "mc5_dorsal_base", mc5_base, 0.40 * ax_uln + 0.90 * ax_dors,
            is_landmark_anchor=True, bone="mc5", element_id=bone_ids["mc5"], segment="hand",
            anatomical_basis="Dorsal ulnar hand crossing proximal 5th metacarpal base", **kw,
        ),
        "mc4_mc5_dorsal_mcp": _make_waypoint(
            "mc4_mc5_dorsal_mcp", 0.5 * (mc4_head + mc5_head), ax_dors,
            is_landmark_anchor=True, bone="mc5", element_id=bone_ids["mc5"], segment="knuckles",
            anatomical_basis="Terminal dorsal digital division at 4th-5th metacarpal heads", **kw,
        ),
        "pcbmn_origin": _make_waypoint(
            "forearm_distal_volar_origin", med_origin, ax_vol,
            is_landmark_anchor=False, bone="radius", element_id=bone_ids["radius"], segment="forearm",
            anatomical_basis="Origin ~50 mm proximal to bistyloid wrist line radial to palmaris longus", **kw,
        ),
        "volar_scaphoid_carpal_bridge": _make_waypoint(
            "volar_scaphoid_carpal_bridge", volar_bridge, ax_vol,
            is_landmark_anchor=True, bone="scaphoid", element_id=bone_ids["scaphoid"], segment="wrist",
            anatomical_basis="Superficial crossing over flexor retinaculum medial to scaphoid tubercle", **kw,
        ),
        "palm_mc2_mc3_volar_mid": _make_waypoint(
            "palm_mc2_mc3_volar_mid", 0.5 * (mc2_mid + mc3_mid), ax_vol,
            is_landmark_anchor=True, bone="mc2", element_id=bone_ids["mc2"], segment="hand",
            anatomical_basis="Central proximal-to-mid palm over 2nd-3rd metacarpal shafts", **kw,
        ),
    }


def build_arm_nerve_corridors(
    side: str,
    bones_reg: Mapping[str, TriMesh],
    bone_ids: Mapping[str, str],
    seg_errors: Mapping[str, Mapping[str, Any]],
    skin_bvh: RayBVH,
    side_skin_tree: cKDTree,
    side_skin_pts: np.ndarray,
    side_skin_normals: np.ndarray,
) -> tuple[NerveCorridor, ...]:
    """Build the three authored distal upper-limb cutaneous nerve corridors for one side."""
    wp = _arm_landmarks(side, bones_reg, bone_ids, skin_bvh, side_skin_tree, side_skin_pts, side_skin_normals)
    common = {
        "side": side,
        "region": "arm",
        "covered_sites": DISTAL_ARM_NERVE_SITES,
        "citation_keys": ("grays_42_upper", "moore_9_upper"),
        "seg_errors": seg_errors,
        "side_skin_tree": side_skin_tree,
        "side_skin_pts": side_skin_pts,
        "side_skin_normals": side_skin_normals,
    }
    return (
        _build_corridor(
            corridor_id=f"{side}_radial_superficial",
            nerve="superficial branch of radial nerve",
            latin_name="Ramus superficialis nervi radialis",
            anatomical_landmark_half_width_mm=6.0,
            width_growth_per_mm=0.12,
            branch_defs=(
                ("lateral_thumb_branch", (wp["sbrn_emergence"], wp["radial_styloid"], wp["snuffbox_trapezium"], wp["mc1_dorsal_mcp"])),
                ("medial_dorsal_branch", (wp["snuffbox_trapezium"], wp["mc2_mc3_dorsal_mcp"])),
            ),
            **common,
        ),
        _build_corridor(
            corridor_id=f"{side}_ulnar_dorsal_cutaneous",
            nerve="dorsal cutaneous branch of ulnar nerve",
            latin_name="Ramus dorsalis nervi ulnaris",
            anatomical_landmark_half_width_mm=6.5,
            width_growth_per_mm=0.12,
            branch_defs=(
                ("dorsal_ulnar_trunk", (wp["dcbun_origin"], wp["ulnar_styloid_triquetrum"], wp["mc5_dorsal_base"], wp["mc4_mc5_dorsal_mcp"])),
            ),
            **common,
        ),
        _build_corridor(
            corridor_id=f"{side}_median_palmar_cutaneous",
            nerve="palmar cutaneous branch of median nerve",
            latin_name="Ramus palmaris nervi mediani",
            anatomical_landmark_half_width_mm=6.0,
            width_growth_per_mm=0.12,
            branch_defs=(
                ("palmar_cutaneous_trunk", (wp["pcbmn_origin"], wp["volar_scaphoid_carpal_bridge"], wp["palm_mc2_mc3_volar_mid"])),
            ),
            **common,
        ),
    )


def _leg_landmarks(
    side: str,
    bones_reg: Mapping[str, TriMesh],
    bone_ids: Mapping[str, str],
    skin_bvh: RayBVH,
    side_skin_tree: cKDTree,
    side_skin_pts: np.ndarray,
    side_skin_normals: np.ndarray,
) -> dict[str, CorridorWaypoint]:
    """Extract lower-limb cutaneous nerve waypoints from registered BP3D bones."""
    sign = 1.0 if side == "left" else -1.0
    ax_lat = np.array([sign, 0.0, 0.0])
    ax_med = np.array([-sign, 0.0, 0.0])
    ax_ant = np.array([0.0, -1.0, 0.0])
    ax_post = np.array([0.0, 1.0, 0.0])
    ax_sup = np.array([0.0, 0.0, 1.0])
    ax_inf = np.array([0.0, 0.0, -1.0])

    tib = bones_reg["tibia"]
    fib = bones_reg["fibula"]
    lat_mal = _bone_extreme(fib, ax_inf, 96.0)
    med_mal = _bone_extreme(tib, ax_inf, 96.0, ax_med, 65.0)
    tib_med_cond = _bone_extreme(tib, ax_sup, 92.0, ax_med, 80.0)
    calc_post = _bone_extreme(bones_reg["calcaneus"], ax_post, 95.0)
    talus_neck = _bone_extreme(bones_reg["talus"], ax_ant, 85.0, ax_sup, 60.0)
    med_cuneif = _bone_extreme(bones_reg["med_cuneiform"], ax_med, 80.0)
    cuboid_dors = _bone_extreme(bones_reg["cuboid"], ax_sup, 75.0, ax_lat, 65.0)

    mt1_base = _bone_extreme(bones_reg["mt1"], ax_post, 85.0, ax_med, 70.0)
    mt1_head = _bone_extreme(bones_reg["mt1"], ax_ant, 90.0, ax_med, 70.0)
    mt1_dors = _bone_extreme(bones_reg["mt1"], ax_ant, 82.0, ax_sup, 70.0)
    mt2_dors = _bone_extreme(bones_reg["mt2"], ax_ant, 82.0, ax_sup, 70.0)
    mt3_dors = _bone_extreme(bones_reg["mt3"], ax_ant, 82.0, ax_sup, 70.0)
    mt4_dors = _bone_extreme(bones_reg["mt4"], ax_ant, 82.0, ax_sup, 70.0)
    mt5_base = _bone_extreme(bones_reg["mt5"], ax_post, 88.0, ax_lat, 75.0)
    mt5_head = _bone_extreme(bones_reg["mt5"], ax_ant, 90.0, ax_lat, 75.0)

    z_mid_leg = 0.5 * (float(tib_med_cond[2]) + float(med_mal[2]))
    tib_mid_med = _bone_slab_point(tib, ax_sup, z_mid_leg, 12.0, ax_med, 80.0)
    tib_mid_post = _bone_slab_point(tib, ax_sup, z_mid_leg, 12.0, ax_post, 75.0)
    fib_mid_post = _bone_slab_point(fib, ax_sup, z_mid_leg, 12.0, ax_post, 75.0)
    sural_mid_calf = 0.5 * (tib_mid_post + fib_mid_post)

    fib_35 = _bone_slab_point(fib, ax_sup, float(lat_mal[2]) + 35.0, 10.0, ax_post, 70.0)
    sural_dist_leg = np.array([
        0.5 * (fib_35[0] + calc_post[0]),
        0.5 * (fib_35[1] + calc_post[1]),
        float(lat_mal[2]) + 35.0,
    ])
    sural_retromal = 0.55 * lat_mal + 0.45 * calc_post

    sfn_emerge = _bone_slab_point(fib, ax_sup, float(lat_mal[2]) + 105.0, 12.0, ax_ant, 75.0)
    tib_45 = _bone_slab_point(tib, ax_sup, float(lat_mal[2]) + 45.0, 10.0, ax_ant, 75.0)
    fib_45 = _bone_slab_point(fib, ax_sup, float(lat_mal[2]) + 45.0, 10.0, ax_ant, 75.0)
    sfn_bifurc = 0.45 * tib_45 + 0.55 * fib_45

    kw = {
        "skin_bvh": skin_bvh,
        "side_skin_tree": side_skin_tree,
        "side_skin_pts": side_skin_pts,
        "side_skin_normals": side_skin_normals,
    }
    return {
        "sural_mid_calf": _make_waypoint(
            "sural_mid_calf_posterior", sural_mid_calf, ax_post,
            is_landmark_anchor=False, bone="tibia", element_id=bone_ids["tibia"], segment="lower_leg",
            anatomical_basis="Mid-posterior calf fascial emergence between gastrocnemius heads", **kw,
        ),
        "sural_dist_leg": _make_waypoint(
            "sural_distal_leg_achilles_fibula", sural_dist_leg, 0.55 * ax_lat + 0.85 * ax_post,
            is_landmark_anchor=False, bone="fibula", element_id=bone_ids["fibula"], segment="ankle",
            anatomical_basis="Posterolateral distal leg midway between fibula and calcaneal tendon (~35 mm proximal to lateral malleolus)", **kw,
        ),
        "sural_retromal": _make_waypoint(
            "sural_retromalleolar_lateral", sural_retromal, 0.70 * ax_lat + 0.65 * ax_post + 0.25 * ax_inf,
            is_landmark_anchor=True, bone="fibula", element_id=bone_ids["fibula"], segment="ankle",
            anatomical_basis="Retromalleolar groove posterior-inferior to lateral malleolus toward calcaneus", **kw,
        ),
        "mt5_lateral_base": _make_waypoint(
            "mt5_lateral_base", mt5_base, 0.90 * ax_lat + 0.40 * ax_sup,
            is_landmark_anchor=True, bone="mt5", element_id=bone_ids["mt5"], segment="foot",
            anatomical_basis="Lateral border of foot over 5th metatarsal base tuberosity", **kw,
        ),
        "mt5_lateral_head": _make_waypoint(
            "mt5_lateral_head", mt5_head, 0.85 * ax_lat + 0.50 * ax_sup,
            is_landmark_anchor=True, bone="mt5", element_id=bone_ids["mt5"], segment="foot",
            anatomical_basis="Lateral dorsal cutaneous continuation to 5th metatarsal head", **kw,
        ),
        "saphenous_medial_knee": _make_waypoint(
            "medial_tibial_condyle", tib_med_cond, 0.85 * ax_med + 0.50 * ax_post,
            is_landmark_anchor=True, bone="tibia", element_id=bone_ids["tibia"], segment="knee",
            anatomical_basis="Subcutaneous emergence at medial knee posteromedial to medial tibial condyle", **kw,
        ),
        "saphenous_mid_leg": _make_waypoint(
            "tibia_mid_medial_border", tib_mid_med, 0.95 * ax_med + 0.20 * ax_post,
            is_landmark_anchor=False, bone="tibia", element_id=bone_ids["tibia"], segment="lower_leg",
            anatomical_basis="Medial subcutaneous tibial border alongside great saphenous vein", **kw,
        ),
        "saphenous_med_mal": _make_waypoint(
            "medial_malleolus_anterior", med_mal + 5.0 * ax_ant, 0.85 * ax_med + 0.50 * ax_ant,
            is_landmark_anchor=True, bone="tibia", element_id=bone_ids["tibia"], segment="ankle",
            anatomical_basis="Immediately anterior to medial malleolus alongside great saphenous vein", **kw,
        ),
        "saphenous_mt1_base": _make_waypoint(
            "cuneiform_mt1_medial_base", 0.5 * (med_cuneif + mt1_base), ax_med,
            is_landmark_anchor=True, bone="med_cuneiform", element_id=bone_ids["med_cuneiform"], segment="foot",
            anatomical_basis="Medial border of foot across medial cuneiform and 1st metatarsal base", **kw,
        ),
        "saphenous_mt1_head": _make_waypoint(
            "mt1_medial_head", mt1_head, 0.90 * ax_med + 0.35 * ax_sup,
            is_landmark_anchor=True, bone="mt1", element_id=bone_ids["mt1"], segment="foot",
            anatomical_basis="Distal medial foot termination near 1st metatarsal head", **kw,
        ),
        "sfn_emergence": _make_waypoint(
            "fibula_distal_third_emergence", sfn_emerge, 0.70 * ax_lat + 0.70 * ax_ant,
            is_landmark_anchor=False, bone="fibula", element_id=bone_ids["fibula"], segment="lower_leg",
            anatomical_basis="Crural fascia piercing in anterolateral distal third of leg (~105 mm proximal to lateral malleolus)", **kw,
        ),
        "sfn_bifurcation": _make_waypoint(
            "ankle_anterolateral_bifurcation", sfn_bifurc, 0.45 * ax_lat + 0.90 * ax_ant,
            is_landmark_anchor=False, bone="fibula", element_id=bone_ids["fibula"], segment="ankle",
            anatomical_basis="Subcutaneous bifurcation into medial and intermediate dorsal cutaneous branches (~45 mm proximal to lateral malleolus)", **kw,
        ),
        "talus_dorsal_neck": _make_waypoint(
            "talus_dorsal_neck", talus_neck, 0.85 * ax_ant + 0.50 * ax_sup,
            is_landmark_anchor=True, bone="talus", element_id=bone_ids["talus"], segment="ankle",
            anatomical_basis="Medial dorsal cutaneous branch crossing anterior ankle over talar neck", **kw,
        ),
        "mt1_mt2_dorsal_distal": _make_waypoint(
            "mt1_mt2_dorsal_distal", 0.5 * (mt1_dors + mt2_dors), ax_sup,
            is_landmark_anchor=True, bone="mt1", element_id=bone_ids["mt1"], segment="foot",
            anatomical_basis="Medial dorsal cutaneous terminal path over 1st-2nd metatarsals", **kw,
        ),
        "cuboid_dorsal_lateral": _make_waypoint(
            "cuboid_dorsal_lateral", cuboid_dors, 0.55 * ax_lat + 0.65 * ax_sup + 0.50 * ax_ant,
            is_landmark_anchor=True, bone="cuboid", element_id=bone_ids["cuboid"], segment="foot",
            anatomical_basis="Intermediate dorsal cutaneous branch crossing anterolateral foot over cuboid", **kw,
        ),
        "mt3_mt4_dorsal_distal": _make_waypoint(
            "mt3_mt4_dorsal_distal", 0.5 * (mt3_dors + mt4_dors), ax_sup,
            is_landmark_anchor=True, bone="mt3", element_id=bone_ids["mt3"], segment="foot",
            anatomical_basis="Intermediate dorsal cutaneous terminal path over 3rd-4th metatarsals", **kw,
        ),
    }


def build_leg_nerve_corridors(
    side: str,
    bones_reg: Mapping[str, TriMesh],
    bone_ids: Mapping[str, str],
    seg_errors: Mapping[str, Mapping[str, Any]],
    skin_bvh: RayBVH,
    side_skin_tree: cKDTree,
    side_skin_pts: np.ndarray,
    side_skin_normals: np.ndarray,
) -> tuple[NerveCorridor, ...]:
    """Build the three authored lower-limb cutaneous nerve corridors for one side."""
    wp = _leg_landmarks(side, bones_reg, bone_ids, skin_bvh, side_skin_tree, side_skin_pts, side_skin_normals)
    common = {
        "side": side,
        "region": "leg",
        "covered_sites": LOWER_LEG_NERVE_SITES,
        "citation_keys": ("grays_42_lower", "moore_9_lower"),
        "seg_errors": seg_errors,
        "side_skin_tree": side_skin_tree,
        "side_skin_pts": side_skin_pts,
        "side_skin_normals": side_skin_normals,
    }
    return (
        _build_corridor(
            corridor_id=f"{side}_sural",
            nerve="sural nerve",
            latin_name="Nervus suralis",
            anatomical_landmark_half_width_mm=7.0,
            width_growth_per_mm=0.10,
            branch_defs=(
                ("sural_trunk", (wp["sural_mid_calf"], wp["sural_dist_leg"], wp["sural_retromal"], wp["mt5_lateral_base"], wp["mt5_lateral_head"])),
            ),
            **common,
        ),
        _build_corridor(
            corridor_id=f"{side}_saphenous",
            nerve="saphenous nerve",
            latin_name="Nervus saphenus",
            anatomical_landmark_half_width_mm=6.0,
            width_growth_per_mm=0.08,
            branch_defs=(
                ("saphenous_trunk", (wp["saphenous_medial_knee"], wp["saphenous_mid_leg"], wp["saphenous_med_mal"], wp["saphenous_mt1_base"], wp["saphenous_mt1_head"])),
            ),
            **common,
        ),
        _build_corridor(
            corridor_id=f"{side}_superficial_fibular",
            nerve="superficial fibular nerve",
            latin_name="Nervus fibularis superficialis",
            anatomical_landmark_half_width_mm=7.5,
            width_growth_per_mm=0.12,
            branch_defs=(
                ("superficial_fibular_trunk", (wp["sfn_emergence"], wp["sfn_bifurcation"])),
                ("medial_dorsal_cutaneous", (wp["sfn_bifurcation"], wp["talus_dorsal_neck"], wp["mt1_mt2_dorsal_distal"])),
                ("intermediate_dorsal_cutaneous", (wp["sfn_bifurcation"], wp["cuboid_dorsal_lateral"], wp["mt3_mt4_dorsal_distal"])),
            ),
            **common,
        ),
    )


def _flatten_corridor_segments(
    corridors: Sequence[NerveCorridor],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stack all polyline segments ``(p0, p1, w0, w1, corridor_idx)`` across corridors."""
    p0s, p1s, w0s, w1s, cids = [], [], [], [], []
    for c_idx, corridor in enumerate(corridors):
        for branch in corridor.branches:
            pts = branch.sampled_points_mm
            hw = branch.sampled_half_width_mm
            if len(pts) < 2:
                continue
            p0s.append(pts[:-1])
            p1s.append(pts[1:])
            w0s.append(hw[:-1])
            w1s.append(hw[1:])
            cids.append(np.full(len(pts) - 1, c_idx, dtype=np.int32))
    if not p0s:
        empty3 = np.zeros((0, 3), dtype=np.float64)
        empty1 = np.zeros(0, dtype=np.float64)
        return empty3, empty3, empty1, empty1, np.zeros(0, dtype=np.int32)
    return (
        np.vstack(p0s),
        np.vstack(p1s),
        np.concatenate(w0s),
        np.concatenate(w1s),
        np.concatenate(cids),
    )


def _rounded_taper_interior(offset, segment, w0, w1, nearest_bin):
    """Search towards the wide end when the nearest rounded distance does not fit."""
    # Rounding is monotone, so only bins >= nearest_bin can help. For bin n
    # the eligible part has width strictly greater than n/10. Its infimum
    # distance occurs where width equals n/10, since the closest point was
    # already too narrow. That boundary is excluded: even a midpoint tie
    # there cannot qualify, as distance increases towards the wide end.
    n = int(nearest_bin)
    wide = max(w0, w1)
    while n / 10 < wide:
        t = (n / 10 - w0) / (w1 - w0)
        if np.linalg.norm(offset - t * segment) < (n + 0.5) / 10:
            return True
        n += 1
    return False


def evaluate_corridors_on_points(
    points_mm: np.ndarray,
    corridors: Sequence[NerveCorridor],
    *,
    chunk_size: int = 512,
) -> NerveBakeResult:
    """Compute exact 3D distance, local corridor half-width, and within-width confidence mask."""
    pts = np.asarray(points_mm, dtype=np.float64)
    n = len(pts)
    p0, p1, w0, w1, cids = _flatten_corridor_segments(corridors)
    if n == 0 or len(p0) == 0:
        return NerveBakeResult(
            dist_mm=np.full(n, np.nan, dtype=np.float64),
            half_width_mm=np.full(n, np.nan, dtype=np.float64),
            within_width=np.zeros(n, dtype=bool),
            nearest_corridor_idx=np.full(n, -1, dtype=np.int32),
            corridors=tuple(corridors),
        )

    seg = p1 - p0
    seg_len2 = np.einsum("ij,ij->i", seg, seg)
    seg_len = np.sqrt(seg_len2)
    dw = w1 - w0
    # At |dw| >= length the wide end minimizes distance minus width.
    interior = np.abs(dw) < seg_len
    length, taper = seg_len[interior], dw[interior]
    shift = taper / (length * np.sqrt((length - taper) * (length + taper)))
    wide_end = (dw > 0).astype(float)
    dist_out = np.empty(n, dtype=np.float64)
    width_out = np.empty(n, dtype=np.float64)
    within_any = np.zeros(n, dtype=bool)
    nearest_cid = np.empty(n, dtype=np.int32)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        diff = pts[start:end, None, :] - p0[None, :, :]
        t_line = np.einsum("ijk,jk->ij", diff, seg) / np.where(seg_len2 > 0, seg_len2, 1)
        t_line[:, seg_len2 == 0] = wide_end[seg_len2 == 0]
        t_close = np.clip(t_line, 0.0, 1.0)
        d_close = np.linalg.norm(diff - t_close[:, :, None] * seg[None, :, :], axis=2)
        w_close = np.where(t_close == 1, w1, w0 + t_close * dw)

        # Exact minimizer of ||x - (p0 + t * seg)|| - (w0 + t * dw) on [0, 1].
        h = np.linalg.norm(diff[:, interior] - t_line[:, interior, None] * seg[interior], axis=2)
        t_opt = np.broadcast_to(wide_end, t_line.shape).copy()
        t_opt[:, interior] = np.clip(t_line[:, interior] + h * shift, 0.0, 1.0)
        d_opt = np.linalg.norm(diff - t_opt[:, :, None] * seg, axis=2)
        w_opt = np.where(t_opt == 1, w1, w0 + t_opt * dw)

        nearest_bin = np.rint(d_close * 10)
        within = ((d_opt < w_opt) | (nearest_bin / 10 < w_close)).any(axis=1)
        # The nearest rounded bin bounds every rounded distance on a segment.
        candidates = ~within[:, None] & (nearest_bin / 10 < np.maximum(w0, w1))
        for row, col in zip(*np.nonzero(candidates), strict=True):
            if not within[row]:
                within[row] = _rounded_taper_interior(
                    diff[row, col], seg[col], w0[col], w1[col], nearest_bin[row, col]
                )

        best = np.argmin(d_close, axis=1)
        rows = np.arange(end - start)
        dist_out[start:end] = d_close[rows, best]
        width_out[start:end] = w_close[rows, best]
        within_any[start:end] = within
        nearest_cid[start:end] = cids[best]

    return NerveBakeResult(
        dist_mm=dist_out,
        half_width_mm=width_out,
        within_width=within_any,
        nearest_corridor_idx=nearest_cid,
        corridors=tuple(corridors),
    )


def _round3(vec: np.ndarray) -> list[float]:
    return [round(float(v), 2) for v in vec]


def serialize_corridor(corridor: NerveCorridor) -> dict[str, Any]:
    """Serialize one authored nerve corridor for the anatomy manifest."""
    landmarks: list[dict[str, Any]] = []
    seen: set[str] = set()
    branches_out: list[dict[str, Any]] = []
    for br in corridor.branches:
        for wp in br.waypoints:
            if wp.name not in seen:
                seen.add(wp.name)
                landmarks.append({
                    "name": wp.name,
                    "is_landmark_anchor": wp.is_landmark_anchor,
                    "bone": wp.bone,
                    "bp3d_element_id": wp.element_id,
                    "segment": wp.segment,
                    "bone_point_mm": _round3(wp.bone_point_mm),
                    "subcutaneous_point_mm": _round3(wp.point_mm),
                    "anatomical_basis": wp.anatomical_basis,
                })
        branches_out.append({
            "name": br.name,
            "length_mm": round(float(br.sampled_arc_mm[-1]), 2),
            "n_samples": int(len(br.sampled_points_mm)),
            "waypoints": [
                {
                    "name": wp.name,
                    "is_landmark_anchor": wp.is_landmark_anchor,
                    "point_mm": _round3(wp.point_mm),
                    "arc_mm": round(float(br.sampled_arc_mm[idx]), 2),
                    "dist_to_nearest_landmark_mm": round(float(br.sampled_landmark_dist_mm[idx]), 2),
                    "local_registration_error_mm": round(float(br.sampled_reg_error_mm[idx]), 2),
                    "half_width_mm": round(float(br.sampled_half_width_mm[idx]), 2),
                }
                for wp, idx in zip(br.waypoints, br.waypoint_sample_indices, strict=True)
            ],
        })
    return {
        "id": corridor.id,
        "nerve": corridor.nerve,
        "latin_name": corridor.latin_name,
        "side": corridor.side,
        "region": corridor.region,
        "covered_sites": list(corridor.covered_sites),
        "citations": [dict(c) for c in corridor.citations],
        "width_model": {
            "anatomical_landmark_half_width_mm": corridor.anatomical_landmark_half_width_mm,
            "width_growth_per_mm": corridor.width_growth_per_mm,
            "min_half_width_mm": round(corridor.min_half_width_mm, 2),
            "max_half_width_mm": round(corridor.max_half_width_mm, 2),
        },
        "total_length_mm": round(corridor.total_length_mm, 2),
        "bone_landmarks": landmarks,
        "branches": branches_out,
    }


def summarize_nerve_bake(bake: NerveBakeResult, nerve_low_conf: np.ndarray) -> dict[str, Any]:
    """Summarize per-corridor face coverage, distances, widths, and confidence checks."""
    per_corridor: dict[str, Any] = {}
    for idx, corridor in enumerate(bake.corridors):
        sel = bake.nearest_corridor_idx == idx
        n_sel = int(sel.sum())
        if n_sel == 0:
            per_corridor[corridor.id] = {"n_faces_nearest": 0}
            continue
        d_sel = bake.dist_mm[sel]
        w_sel = bake.half_width_mm[sel]
        in_w = bake.within_width[sel]
        lc_ok = bool(nerve_low_conf[sel][in_w].all()) if in_w.any() else True
        per_corridor[corridor.id] = {
            "n_faces_nearest": n_sel,
            "n_faces_within_half_width": int(in_w.sum()),
            "min_dist_mm": round(float(d_sel.min()), 2),
            "median_dist_mm": round(float(np.median(d_sel)), 2),
            "min_half_width_mm": round(float(w_sel.min()), 2),
            "median_half_width_mm": round(float(np.median(w_sel)), 2),
            "max_half_width_mm": round(float(w_sel.max()), 2),
            "all_within_width_flagged_low_confidence": lc_ok,
        }
    return {
        "n_covered_faces": int(np.isfinite(bake.dist_mm).sum()),
        "n_within_half_width": int(bake.within_width.sum()),
        "min_dist_mm": round(float(np.nanmin(bake.dist_mm)), 2) if np.isfinite(bake.dist_mm).any() else None,
        "median_dist_mm": round(float(np.nanmedian(bake.dist_mm)), 2) if np.isfinite(bake.dist_mm).any() else None,
        "max_dist_mm": round(float(np.nanmax(bake.dist_mm)), 2) if np.isfinite(bake.dist_mm).any() else None,
        "corridors": per_corridor,
    }


def bilateral_nerve_agreement(
    left_face_ids: np.ndarray,
    left_dist_mm: np.ndarray,
    right_face_ids: np.ndarray,
    right_dist_mm: np.ndarray,
    centroids_mm: np.ndarray,
) -> dict[str, Any]:
    """Compare mirrored left/right authored cutaneous nerve distances on paired faces."""
    lv = np.isfinite(left_dist_mm)
    rv = np.isfinite(right_dist_mm)
    cl = centroids_mm[left_face_ids[lv]]
    cr = centroids_mm[right_face_ids[rv]].copy()
    cr[:, 0] *= -1.0
    dl = left_dist_mm[lv]
    dr = right_dist_mm[rv]
    d_match, idx_match = cKDTree(cr).query(cl)
    close = d_match < 6.0
    a, b = dl[close], dr[idx_match[close]]
    return {
        "n_paired_faces_lt6mm": int(close.sum()),
        "abs_diff_median_mm": round(float(np.median(np.abs(a - b))), 2),
        "abs_diff_mean_mm": round(float(np.mean(np.abs(a - b))), 2),
        "corr": round(float(np.corrcoef(a, b)[0, 1]), 4),
    }


def build_cutaneous_nerve_manifest(
    corridors: Sequence[NerveCorridor],
    *,
    validation: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the top-level ``cutaneous_nerves`` manifest block declaring authored-prior provenance."""
    return {
        "origin": "authored_surface_anatomy_prior",
        "is_authored_prior": True,
        "is_measurement": False,
        "third_party_nerve_meshes": False,
        "statement": (
            "Authored prior, not a measurement: cutaneous nerve corridors are constructed from "
            "cited textbook surface anatomy anchored to bone landmarks already registered from "
            "BodyParts3D 4.0 (CC BY 4.0), with zero third-party nerve meshes or copied figures. "
            "Per-face nerve confidence is never better than any corridor's stated tapered "
            "half-width, which combines anatomical landmark spread, the interpolated segment "
            "registration threshold, and linear growth with corridor-graph arc distance from "
            "registered bone landmarks; any face inside a corridor's tapered half-width sets "
            "the independent cutaneous_nerve_low_confidence bit (bit 15 of "
            "dist_to_cutaneous_nerve_01mm), leaving bone/registration FLAG_LOW_CONFIDENCE unchanged."
        ),
        "width_model": {
            "formula": "half_width_mm(s) = anatomical_landmark_half_width_mm + local_registration_error_mm(s) + width_growth_per_mm * dist_to_nearest_landmark_mm(s)",
            "unit": "mm",
            "subcutaneous_depth_mm": SUBCUTANEOUS_DEPTH_MM,
            "subcutaneous_clamp_note": "Interior samples are normal-clamped into [1.5, 4.0] mm against sampled skin tangent planes.",
            "polyline_step_mm": POLYLINE_STEP_MM,
            "confidence_rule": (
                "Per-face nerve confidence is independent of bone/registration FLAG_LOW_CONFIDENCE "
                "and is encoded in bit 15 of dist_to_cutaneous_nerve_01mm (cutaneous_nerve_low_confidence). "
                "A face sets cutaneous_nerve_low_confidence iff any point along any corridor segment "
                "has a face-centroid distance strictly below the linearly interpolated half-width at that point, "
                "before or after rounding the distance to the nearest 0.1 mm (ties to even)."
            ),
        },
        "covered_sites": {
            "distal_arm": list(DISTAL_ARM_NERVE_SITES),
            "lower_leg_and_foot": list(LOWER_LEG_NERVE_SITES),
        },
        "unmapped_sites_note": (
            "Proximal arm (shoulder_cap, bicep, tricep, elbow, elbow_ditch), thigh, and torso "
            "remain unmapped for dist_to_cutaneous_nerve_01mm (sentinel 65535, cutaneous_nerve_valid=0) "
            "because the brachial, antebrachial, femoral, and truncal cutaneous nerves innervating "
            "those sites are not modeled here."
        ),
        "corridors": [serialize_corridor(c) for c in corridors],
        "validation": dict(validation),
    }
