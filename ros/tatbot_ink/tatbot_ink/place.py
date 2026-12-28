"""Rigid placement of acquired metric paths on the page; no scaling or reordering."""
from __future__ import annotations

import copy
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from tatbot_contracts import body_sites
from tatbot_contracts.artwork import canvas_m
from tatbot_contracts.ros_program import COMPLIANCE_PROFILES
from tatbot_motion.timelaw import arc_lengths

from tatbot_ink.errors import CompileError

PAGE_SIZE_M = (0.128, 0.172)
PAGE_CLEAR_M = (0.090, 0.134)
PAGE_MARGIN_M = 0.005
# A path whose points are all less than this apart is a dot: a DBV3 contour's sub-mm fragments lie on its other
# lines (one forearm design: 38 of its 103 paths, 24 mm).
MIN_STROKE_M = 0.001
# A path crossing a keep region's edge goes with the side holding most of its length, unless the other side holds more
# than this of it: a line of its own there (a DBV3 contour outline can trace a whole design), so it is cut at the edge.
KEEP_CUT_M = 0.020
# Parameter window for stroke endpoints and for rechecking ambiguous polygon hits.
_CUT_EPS = 1e-12


@dataclass(frozen=True)
class Stroke:
    points_m: np.ndarray
    closed: bool
    generation_width_m: float
    src: dict
    arc0_m: float = 0.0     # where points_m starts along its source path: a path cut at a keep region's edge
    deposition: np.ndarray | None = None   # per point for list or <1 deposition; None: scalar full deposition (1)

    def deposition_at(self, arc_m) -> np.ndarray | None:
        """Its deposition at arc positions along points_m, interpolated (a cut, a chunk); None: full ink."""
        if self.deposition is None:
            return None
        arc = arc_lengths(self.points_m)
        keep = np.r_[True, np.diff(arc) > 0]
        return np.interp(arc_m, arc[keep], self.deposition[keep])


def place_points(points, canvas, placement):
    if not np.allclose(placement["physical_scale_m"], canvas, rtol=0, atol=1e-10):
        raise CompileError("physical size changed; regenerate DBV3 artwork at the requested size")
    value = np.asarray(points, dtype=float) - np.asarray(canvas) / 2
    if placement["mirrored"]:
        value[:, 0] *= -1
    angle = placement["rotation_rad"]
    rotation = np.asarray([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    return value @ rotation.T + np.asarray(placement["target"]["anchor_uv_m"])


def relocate(design, *, at_m=None, width_m=None):
    """The artwork, or its layers together (they share one origin), centred at `at_m`; `width_m` asserts the
    acquired canvas width."""
    if at_m is None and width_m is None:
        return design
    result = copy.deepcopy(design)
    for item in result["placements"]:
        size = canvas_m(result["artworks"][item["artwork_id"]])
        if width_m is not None and (not math.isfinite(width_m) or abs(width_m - size[0]) > 1e-10):
            raise CompileError("--width differs from the acquired canvas; regenerate DBV3 artwork at that size")
        if at_m is not None:
            if len(at_m) != 2 or not np.isfinite(at_m).all():
                raise CompileError("--at requires two finite page coordinates")
            item["placement"]["target"]["anchor_uv_m"] = [float(v) + 0.0 for v in at_m]
    return result


_SITE_PROFILE_KEYWORDS = (
    (("rigid", "mount", "fixture", "bottle"), "rigid"),
    (("scalp", "head", "cranium", "forehead", "temple", "face", "cheek", "chin", "nose"), "scalp_rigid"),
    (("abdomen", "stomach", "belly", "flank", "ribs", "thigh", "buttock", "glute", "hip", "back"), "abdomen_spongy"),
    (("forearm", "wrist", "bicep", "tricep", "arm", "calf", "shin", "ankle", "hand", "foot"), "forearm_medium"),
)


def site_compliance_profile(site: str) -> str:
    """Map a site or compliance profile name to a COMPLIANCE_PROFILES key."""
    if not isinstance(site, str) or not site.strip():
        raise CompileError("--site must be a non-empty site name")
    key = site.strip().lower().replace("-", "_").replace(" ", "_")
    if key in COMPLIANCE_PROFILES:
        return key
    if (catalog_profile := body_sites.compliance_profile(site)) in COMPLIANCE_PROFILES:
        return catalog_profile
    for tokens, profile in _SITE_PROFILE_KEYWORDS:
        if any(token in key for token in tokens):
            return profile
    return "scalp_rigid"


def _load_constellation_payload(constellation) -> dict:
    if constellation is None:
        return {}
    if isinstance(constellation, Mapping):
        payload = dict(constellation)
        if isinstance(payload.get("constellation"), dict):
            return dict(payload["constellation"])
        return payload
    if not isinstance(constellation, (str, Path)):
        raise CompileError("--constellation must be a JSON file path or mapping")
    try:
        payload = json.loads(Path(constellation).expanduser().read_text())
    except (OSError, ValueError, TypeError) as error:
        raise CompileError(f"--constellation {constellation}: {error}") from error
    if not isinstance(payload, dict):
        raise CompileError(f"--constellation {constellation}: expected a JSON object")
    if isinstance(payload.get("constellation"), dict):
        return dict(payload["constellation"])
    return payload


def _resolve_site(site: str | None, payload: dict) -> str | None:
    resolved = payload.get("site") if site is None else site
    if resolved is not None and (not isinstance(resolved, str) or not resolved.strip()):
        raise CompileError("constellation site must be a non-empty string")
    return resolved.strip() if resolved is not None else None


def _resolve_constellation_profile(payload: dict, resolved_site: str | None) -> str:
    if "profile" in payload:
        profile = payload["profile"]
        if not isinstance(profile, str) or profile not in COMPLIANCE_PROFILES:
            raise CompileError(f"--constellation profile must be one of {', '.join(COMPLIANCE_PROFILES)}")
        # When compiling directly from a ros-touch page.json, an explicit --site overrides its default profile.
        if resolved_site is not None and ({"marker_ids", "reproj_rms_px"} & payload.keys()):
            profile = site_compliance_profile(resolved_site)
    elif resolved_site is not None:
        profile = site_compliance_profile(resolved_site)
    else:
        profile = "scalp_rigid"
    if not isinstance(profile, str) or profile not in COMPLIANCE_PROFILES:
        raise CompileError(f"--constellation profile must be one of {', '.join(COMPLIANCE_PROFILES)}")
    return profile


def _extract_constellation_cfg(payload: dict, resolved_site: str | None) -> dict:
    if "corners_base" in payload:
        bare_allowed = {"corners_base", "overhead_bias", "frame", "profile", "size_m", "clear_m", "site"}
        if not set(payload) <= bare_allowed:
            extra = ", ".join(sorted(set(payload) - bare_allowed))
            raise CompileError(f"--constellation has unsupported keys: {extra}")
        ref = {"corners_base": payload["corners_base"]}
        if "overhead_bias" in payload:
            if payload["overhead_bias"] is None:
                raise CompileError("--constellation overhead_bias cannot be null")
            ref["overhead_bias"] = payload["overhead_bias"]
        cfg: dict = {"profile": _resolve_constellation_profile(payload, resolved_site), "reference": ref}
        if payload.get("frame") is not None:
            cfg["frame"] = payload["frame"]
        return cfg
    allowed = {"frame", "reference", "profile", "size_m", "clear_m", "site",
               "marker_ids", "marker_sizes_m", "overhead", "overhead_bias", "reproj_rms_px"}
    if not set(payload) <= allowed:
        extra = ", ".join(sorted(set(payload) - allowed))
        raise CompileError(f"--constellation has unsupported keys: {extra}")
    cfg = {"profile": _resolve_constellation_profile(payload, resolved_site)}
    for key in ("frame", "reference"):
        if payload.get(key) is not None:
            cfg[key] = payload[key]
    return cfg


def _page_extent_pair(values, fallback, name: str) -> list[float]:
    raw = fallback if values is None else values
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise CompileError(f"constellation {name} must be a 2-element [width, height] list")
    out = []
    for v in raw:
        if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
            raise CompileError(f"constellation {name} entries must be finite positive numbers")
        out.append(round(float(v), 9))
    return out


def _marker_hull_extents(cfg: dict) -> tuple[list[float], list[float]]:
    """Expand default (size_m, clear_m) when measured constellation markers span wider than PAGE_CLEAR_M."""
    frame = cfg.get("frame")
    corners = (cfg.get("reference") or {}).get("corners_base")
    if not isinstance(frame, list) or not isinstance(corners, dict) or not corners:
        return list(PAGE_SIZE_M), list(PAGE_CLEAR_M)
    try:
        t_inv = np.linalg.inv(np.asarray(frame, dtype=float))
        pts = np.concatenate([np.asarray(v, dtype=float) for v in corners.values()], axis=0)
        hom = np.hstack([pts[:, :3], np.ones((len(pts), 1), dtype=float)])
        local = (t_inv @ hom.T).T[:, :2]
        half = np.max(np.abs(local), axis=0)
    except (ValueError, TypeError, np.linalg.LinAlgError):
        return list(PAGE_SIZE_M), list(PAGE_CLEAR_M)
    clear = [max(PAGE_CLEAR_M[0], round(float(2.0 * half[0]), 4)),
             max(PAGE_CLEAR_M[1], round(float(2.0 * half[1]), 4))]
    size = [max(PAGE_SIZE_M[0], round(clear[0] + 0.02, 4)),
            max(PAGE_SIZE_M[1], round(clear[1] + 0.02, 4))]
    return size, clear


def resolve_constellation(site: str | None = None, constellation=None, *,
                          size_m=None, clear_m=None) -> tuple[dict, str | None]:
    """Build a constellation page dict and resolved site name from --site and/or --constellation."""
    payload = _load_constellation_payload(constellation)
    resolved_site = _resolve_site(site, payload)
    cfg = _extract_constellation_cfg(payload, resolved_site)
    default_size, default_clear = _marker_hull_extents(cfg)
    resolved_size = _page_extent_pair(size_m if size_m is not None else payload.get("size_m"), default_size, "size_m")
    resolved_clear = _page_extent_pair(clear_m if clear_m is not None else payload.get("clear_m"), default_clear, "clear_m")
    if any(c > s for c, s in zip(resolved_clear, resolved_size, strict=True)):
        raise CompileError("constellation clear_m must fit inside size_m")
    band = min((s - c) / 2 for s, c in zip(resolved_size, resolved_clear, strict=True))
    page = {"kind": "constellation", "size_m": resolved_size, "clear_m": resolved_clear,
            "margin_m": round(min(PAGE_MARGIN_M, band), 9), "constellation": cfg}
    return page, resolved_site


def constellation_page(site: str | None = None, constellation=None, *, size_m=None, clear_m=None) -> dict:
    """Return a constellation page dict for placement and compilation."""
    return resolve_constellation(site=site, constellation=constellation, size_m=size_m, clear_m=clear_m)[0]


def drawable_half(page: dict) -> np.ndarray:
    """Half the width and height a canvas may reach about the page centre: its clear centre, off the edge by the margin."""
    return np.minimum(np.asarray(page["clear_m"]) / 2, np.asarray(page["size_m"]) / 2 - page["margin_m"])


def _pen_width(tool_width, tool_widths, key):
    if tool_widths is None:
        return tool_width
    if key not in tool_widths:
        raise CompileError('every acquired pen requires its tool width for placement')
    return tool_widths[key]


def _covered(points, raster):
    if raster is None:
        return False
    counts, origin, cell = raster
    xy = (points - origin) / cell
    col, row = np.floor(xy).astype(int).T
    inside = (col >= 0) & (col < counts.shape[1]) & (row >= 0) & (row < counts.shape[0])
    if not inside.all() or not counts[row, col].all():
        return False
    for start, end in zip(xy[:-1], xy[1:], strict=True):
        # Between consecutive grid crossings the segment stays in one cell.
        cuts = [0., 1.]
        for a, b in zip(start, end, strict=True):
            if a != b:
                edges = np.arange(math.floor(min(a, b)) + 1, math.ceil(max(a, b)))
                cuts.extend((edges - a) / (b - a))
        cuts = np.unique(cuts)
        mid = (cuts[:-1] + cuts[1:]) / 2
        col, row = np.floor(start + mid[:, None] * (end - start)).astype(int).T
        if not counts[row, col].all():
            return False
    return True


def _full_ink_lines(stroke):
    """Contiguous sections whose deposition stays at one along the entire segment."""
    if stroke.deposition is None:
        yield stroke.points_m
        return
    # Use the first vertex at a repeated arc position, as deposition_at does.
    keep = np.r_[True, np.diff(arc_lengths(stroke.points_m)) > 0]
    points = stroke.points_m[keep]
    full = stroke.deposition[keep] == 1
    segments = full[:-1] & full[1:]
    edges = np.flatnonzero(np.diff(segments, prepend=False, append=False))
    for start, stop in edges.reshape(-1, 2):
        yield points[start:stop + 1]


def drop_dots(strokes, width, ink, min_size_m=MIN_STROKE_M):
    """(kept, dropped, dots kept): a path whose points are all less than `min_size_m` apart, and within a pen
    width of full-deposition segments from larger paths of its own resource, is a dot over ink the program
    lays anyway."""
    # Each is a descent and a lift (~10 s on the arm) and a repass for nothing. A dot on bare skin is the design's,
    # and so is one on another ink's line: dropping it would lose that colour there.
    from tatbot_ink import passes

    small = {i for i, s in enumerate(strokes) if np.ptp(s.points_m, axis=0).max() < min_size_m
             and np.linalg.norm(s.points_m[:, None] - s.points_m[None], axis=-1).max() < min_size_m}
    lines = {ink(strokes[i]): [] for i in small}
    for i, stroke in enumerate(strokes):
        key = ink(stroke)
        if i not in small and key in lines:
            lines[key].extend((points, 2 * width(stroke)) for points in _full_ink_lines(stroke))
    rasters = {key: passes.grid(paths) for key, paths in lines.items()}
    dropped = {i for i in small if _covered(strokes[i].points_m, rasters[ink(strokes[i])])}
    return [s for i, s in enumerate(strokes) if i not in dropped], [strokes[i] for i in sorted(dropped)], len(small) - len(dropped)


def _inside(points, polygon):
    """Even-odd: which of `points` lie inside `polygon` (page metres)."""
    a, b = polygon, np.roll(polygon, -1, axis=0)
    x, y = points[:, :1], points[:, 1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        at = a[:, 0] + (b[:, 0] - a[:, 0]) * (y - a[:, 1]) / (b[:, 1] - a[:, 1])
    return (((a[:, 1] > y) != (b[:, 1] > y)) & (x < at)).sum(axis=1) % 2 == 1


def _exact_cut(start, end, a, b):
    """Intersect two segments using the exact values of their input floats, rounding only the output point."""
    (px, py), (qx, qy), (ax, ay), (bx, by) = (map(Fraction, xy.tolist()) for xy in (start, end, a, b))
    dx, dy, ex, ey = qx - px, qy - py, bx - ax, by - ay
    cross = dx * ey - dy * ex
    if not cross:
        return None
    t = ((ax - px) * ey - (ay - py) * ex) / cross
    u = ((ax - px) * dy - (ay - py) * dx) / cross
    if 0 <= u <= 1 and _CUT_EPS < t < 1 - _CUT_EPS:
        return t, [float(px + t * dx), float(py + t * dy)]
    return None


def _cuts(start, end, polygon, t, u, edges):
    """Resolve hits near an edge endpoint or another hit before deciding which cuts coincide."""
    if not edges.size:
        return []
    edges = edges[np.argsort(t[edges])]
    params = t[edges]
    close = np.diff(params) <= _CUT_EPS
    ambiguous = (u[edges] <= _CUT_EPS) | (u[edges] >= 1 - _CUT_EPS)
    ambiguous[:-1] |= close
    ambiguous[1:] |= close
    cuts = {s: start + s * (end - start) for s in params[~ambiguous]}
    for i in edges[ambiguous]:
        hit = _exact_cut(start, end, polygon[i], polygon[(i + 1) % len(polygon)])
        if hit is not None:
            parameter, point = hit
            cuts[parameter] = point
    return [cuts[s] for s in sorted(cuts)]


def _runs(points, polygon):
    """[(points, inside, start arc)] of a polyline cut where it crosses the polygon's edge; every cut lies on the
    segment it cuts, so no point leaves the line."""
    p, q = points[:-1, None], points[1:, None]
    a, b = polygon[None], np.roll(polygon, -1, axis=0)[None]
    d, e = q - p, b - a
    cross = d[..., 0] * e[..., 1] - d[..., 1] * e[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((a - p)[..., 0] * e[..., 1] - (a - p)[..., 1] * e[..., 0]) / cross
        u = ((a - p)[..., 0] * d[..., 1] - (a - p)[..., 1] * d[..., 0]) / cross
    hit = (cross != 0) & (t > _CUT_EPS) & (t < 1 - _CUT_EPS) & (u >= -_CUT_EPS) & (u <= 1 + _CUT_EPS)
    pieces = [[points[i]] + _cuts(points[i], points[i + 1], polygon, t[i], u[i], np.flatnonzero(hit[i]))
              for i in range(len(points) - 1)]
    dense = np.array([v for piece in pieces for v in piece] + [points[-1]])
    dense = dense[np.r_[True, np.any(dense[1:] != dense[:-1], axis=1)]]
    if len(dense) == 1:
        return [(dense, bool(_inside(dense, polygon)[0]), 0.0)]
    side = _inside((dense[:-1] + dense[1:]) / 2, polygon)
    arc = arc_lengths(dense)
    edges = np.flatnonzero(np.diff(side.astype(int))) + 1
    return [(dense[lo:hi + 1], bool(side[lo]), float(arc[lo])) for lo, hi in zip(np.r_[0, edges], np.r_[edges, len(side)], strict=True)]


def _longer(length_m, threshold_m):
    """Compare placed lengths strictly, allowing for roundoff at a polygon intersection."""
    return length_m > threshold_m and not math.isclose(length_m, threshold_m, rel_tol=1e-12)


def keep_region(strokes, polygon_m, *, cut_m=KEEP_CUT_M, min_size_m=MIN_STROKE_M):
    """Return the strokes kept by `polygon_m` (page metres) and their record.

    When a crossing path has more than `cut_m` on each side, keep the inside pieces that span more than
    `min_size_m` on at least one page axis. For other crossings, keep the whole path if at least half lies inside.
    """
    polygon = np.asarray(polygon_m, float)
    if polygon.ndim != 2 or polygon.shape[1:] != (2,) or len(polygon) < 3 or not np.isfinite(polygon).all():
        raise CompileError("a keep region is a polygon of three or more finite page points")
    kept, crossing, counts = [], [], {"inside": 0, "outside": 0}
    for stroke in strokes:
        runs = _runs(stroke.points_m, polygon)
        if len(runs) == 1:
            if runs[0][1]:
                counts["inside"] += 1
                kept.append(stroke)
            else:
                counts["outside"] += 1
            continue
        lengths = [(float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()), inside) for pts, inside, _ in runs]
        inside_m = math.fsum(n for n, inside in lengths if inside)
        outside_m = math.fsum(n for n, inside in lengths if not inside)
        if _longer(min(inside_m, outside_m), cut_m):
            decision = "cut"
            pieces = [
                Stroke(pts, False, stroke.generation_width_m, stroke.src, stroke.arc0_m + arc0,
                       stroke.deposition_at(arc0 + arc_lengths(pts)))
                for pts, inside, arc0 in runs if inside and _longer(np.ptp(pts, axis=0).max(), min_size_m)
            ]
        elif _longer(outside_m, inside_m):
            decision, pieces = "dropped", []
        else:
            decision, pieces = "kept", [stroke]
        kept.extend(pieces)
        crossing.append({**{k: stroke.src[k] for k in ("placement", "layer", "path")}, "inside_m": round(inside_m, 9),
                         "length_m": round(inside_m + outside_m, 9), "decision": decision, "pieces": len(pieces)})
    if not kept:
        raise CompileError("the keep region holds none of the design's paths")
    return kept, {"polygon_m": (polygon.round(9) + 0.0).tolist(), "cut_m": cut_m, "paths": counts, "crossing": crossing}


def placed_strokes(design, tool_width=None, *, tool_widths=None, page=None):
    """Check each pen's own physical width, then place paths without editing them, inside `page`
    when given, else the default constellation page."""
    if tool_width is not None and tool_widths is not None:
        raise CompileError('use either one tool width or exact per-pen widths')
    strokes, page = [], page or constellation_page()
    for item in design["placements"]:
        placement = item["placement"]
        artwork = design["artworks"][item["artwork_id"]]
        size = canvas_m(artwork)
        corners = place_points([[0, 0], [size[0], 0], size, [0, size[1]]], size, placement)
        half = drawable_half(page)
        if np.any(np.abs(corners) > half + 1e-10):
            raise CompileError(f"placement {item['id']} canvas leaves the page clear area")
        for layer in artwork["program"]["layers"]:
            width = _pen_width(tool_width, tool_widths, (artwork['content_sha256'], layer['ink_id']))
            for path in layer["elements"]:
                points = place_points(path["points_m"], size, placement)
                radius = max(width or 0, path["width_m"]) / 2
                if np.any(np.abs(points) + radius > half + 1e-10):
                    raise CompileError(f"path {path['id']} footprint leaves the page clear area")
                deposition = (np.asarray(path["deposition"], float) if isinstance(path["deposition"], list)
                              else None if path["deposition"] == 1 else np.full(len(points), float(path["deposition"])))
                if path["closed"] and not np.array_equal(points[0], points[-1]):
                    points = np.vstack([points, points[0]])
                    deposition = None if deposition is None else np.r_[deposition, deposition[0]]
                strokes.append(Stroke(points, path["closed"], path["width_m"], {
                    "placement": item["id"], "artwork_sha256": artwork["content_sha256"],
                    "program_sha256": artwork["program"]["content_sha256"], "layer": layer["id"],
                    "path": path["id"], "pen": layer["ink_id"], "closed": path["closed"]}, deposition=deposition))
    return strokes, page
