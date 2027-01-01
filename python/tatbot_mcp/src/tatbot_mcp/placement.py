"""Check that a forearm design fits clear of fiducial stickers and the skin's edge.

Stdlib only. Sticker keep-out matches the session guard: each sticker's oriented
page box, scaled by ``quiet_scale = 1.25``, plus ``margin_mm = 2.0``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tatbot_mcp.models import PlaceResult, SpotResult
from tatbot_mcp.scan_sites import is_practice, site_words

QUIET_SCALE = 1.25
MARGIN_MM = 2.0
EDGE_MARGIN_MM = 5.0
DEFAULT_FOREARM_WIDTH_MM = 55.0
DEFAULT_STICKER_SIDE_MM = 12.0
DEFAULT_HALF_SPAN_MM = 80.0
TURN_STEP_DEG = 5
PATCH_GAP_MM = 60.0
# The stickers of the limb now in view, in its own frame: kept in the station folder by the kiosk's page.
FOREARM_LAYOUT_FILE = "kiosk-forearm-layout.json"
_TOUCH_MM = 1e-6

Point = tuple[float, float]
Stroke = list[Point]


@dataclass(frozen=True)
class StickerBox:
    """Oriented keep-out: centre, axes, and half-extents in page millimetres."""

    cx: float
    cy: float
    ux: float
    uy: float
    vx: float
    vy: float
    half_u: float
    half_v: float


@dataclass(frozen=True)
class SkinCorridor:
    """Safe skin: lateral half-width and longitudinal span along `along_axis`, already inside the edge margin."""

    half_width_mm: float
    y_min_mm: float
    y_max_mm: float
    along_axis: Point = (0.0, 1.0)


@dataclass(frozen=True)
class Placement:
    """Whether a design fits at the page's centre, or a plain-word refusal."""

    ok: bool
    message: str = ""
    max_width_mm: float | None = None
    width_mm: float | None = None


def is_forearm_site(site: str | None) -> bool:
    return bool(site) and str(site).startswith("forearm")


def is_head_site(site: str | None) -> bool:
    return site == "scalp"


def not_drawn_on(site: str | None) -> str | None:
    """Why nothing is drawn on this site, in plain words: it is in the catalog for its scan alone, and no drawing has
    been laid out for it. None when the site can be drawn on. The practice block is no part of a body, and is drawn on
    as any practice skin is: in the middle of the stickers on it."""
    from tatbot_mcp.ui.places import body_site
    from tatbot_mcp.ui.scene import SITE_PRESETS

    body = body_site(site) if site else site
    if not site or (not SITE_PRESETS[body].get("scan_only") if body else is_practice(site)):
        return None
    return (f"The {site_words(site)} is set up for ultrasound scans only, not for drawing. "
            "Where should the drawing go instead?")


def drawing_places() -> tuple[str, ...]:
    """Every place a drawing can go: the parts of a person laid out for one, then the practice parts."""
    from tatbot_mcp.ui.places import choices

    return tuple(place for place in choices() if not_drawn_on(place) is None)


def choose_place(said: str) -> PlaceResult:
    """The place a drawing is to go, by its id or as a person says it ("silicone arm"), or what there is to choose from."""
    from tatbot_mcp.ui.places import body_site, works_on

    offered = drawing_places()
    words = said.strip().lower().removeprefix("the ")
    place = words if words in offered else next((p for p in offered if site_words(p) == words), None)
    if place is None:
        return PlaceResult(ok=False, place=said, exit_code=2,
                           message=f"No drawing goes on {said!r}. It can go on the {', '.join(map(site_words, offered))}.")
    return PlaceResult(place=place, body_site=body_site(place), works_on=works_on(place),
                       message=f"Drawings go on the {site_words(place)} now, and the screen shows it.")


def at_spot(chosen: PlaceResult, spot: SpotResult) -> PlaceResult:
    """The place chosen, with what came of the spot asked for on it."""
    if not spot.ok:
        return chosen.model_copy(update={"ok": False, "message": spot.message, "exit_code": spot.exit_code})
    return chosen.model_copy(update={"spot": spot.spot, "message": " ".join(filter(None, (chosen.message, spot.message)))})


def design_extent(design_dir: Path) -> tuple[float, float]:
    """The width and height, in mm, of the smallest box about a design's canvas centre that holds every stroke."""
    strokes, _ = load_design_strokes(design_dir)
    points = [p for stroke in strokes for p in stroke]
    return 2.0 * max(abs(p[0]) for p in points), 2.0 * max(abs(p[1]) for p in points)


def sticker_box(
    *,
    corners_mm: Sequence[Sequence[float]] | None = None,
    center_mm: Sequence[float] | None = None,
    side_mm: float = DEFAULT_STICKER_SIDE_MM,
    quiet_scale: float = QUIET_SCALE,
    margin_mm: float = MARGIN_MM,
) -> StickerBox:
    """Keep-out box from four page corners, or from a centre and side length."""
    pts = _sticker_corners(corners_mm, center_mm, side_mm)
    ux, uy, vx, vy = _box_axes(pts)
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0
    half_u = max(abs((p[0] - cx) * ux + (p[1] - cy) * uy) for p in pts) * quiet_scale + margin_mm
    half_v = max(abs((p[0] - cx) * vx + (p[1] - cy) * vy) for p in pts) * quiet_scale + margin_mm
    return StickerBox(cx, cy, ux, uy, vx, vy, half_u, half_v)


def boxes_from_stickers(stickers: Sequence[Mapping[str, Any]]) -> list[StickerBox]:
    out: list[StickerBox] = []
    for item in stickers:
        corners = item.get("corners_mm") or item.get("corners")
        center = item.get("center_mm") or item.get("center")
        side = float(item.get("side_mm") or item.get("edge_mm") or DEFAULT_STICKER_SIDE_MM)
        out.append(sticker_box(corners_mm=corners, center_mm=center, side_mm=side))
    return out


def corridor_from_layout(
    stickers: Sequence[Mapping[str, Any]],
    *,
    forearm_width_mm: float | None = None,
    edge_margin_mm: float = EDGE_MARGIN_MM,
    patches: Sequence[Sequence[int]] | None = None,
) -> SkinCorridor:
    """Lateral corridor from forearm width; longitudinal axis and span from the end patches when they sit apart."""
    width = DEFAULT_FOREARM_WIDTH_MM if forearm_width_mm is None else float(forearm_width_mm)
    half = max(width / 2.0 - edge_margin_mm, 0.0)
    lo, hi, axis = _longitudinal_span(stickers, patches)
    return SkinCorridor(half, lo, hi, axis)


def strokes_from_artwork(data: Mapping[str, Any], size_mm: float | None = None) -> tuple[list[Stroke], float]:
    """Stroke polylines in canvas-centred millimetres, and the design width."""
    program = data.get("program") if isinstance(data.get("program"), Mapping) else data
    canvas = program.get("canvas_m") if isinstance(program, Mapping) else None
    width_mm, height_mm = _canvas_mm(canvas, size_mm)
    strokes = _layer_strokes(program if isinstance(program, Mapping) else {}, width_mm, height_mm)
    if strokes:
        return strokes, width_mm
    return [_box_stroke(width_mm, height_mm)], width_mm


def strokes_from_program(data: Mapping[str, Any], size_mm: float | None = None) -> tuple[list[Stroke], float]:
    """Compiled program strokes, shifted so the current canvas centre is the origin."""
    ops = data.get("ops") if isinstance(data.get("ops"), list) else []
    strokes: list[Stroke] = []
    for op in ops:
        if not isinstance(op, Mapping) or op.get("op") not in ("stroke", "stipple", "probe_fan"):
            continue
        pts = [_as_xy_mm(p) for p in (op.get("points_m") or ())]
        if op.get("closed") and len(pts) > 1 and pts[0] != pts[-1]:
            pts.append(pts[0])
        if pts:
            strokes.append(pts)
    if not strokes:
        width = float(size_mm or DEFAULT_FOREARM_WIDTH_MM)
        return [_box_stroke(width, width)], width
    at = _program_at_mm(data)
    centred = [[(p[0] - at[0], p[1] - at[1]) for p in stroke] for stroke in strokes]
    return centred, _strokes_width(centred, size_mm)


def _load_layered_artwork(design_dir: Path, fallback_size: float | None) -> tuple[list[Stroke], float] | None:
    acq_dir = design_dir / "acq"
    if not acq_dir.is_dir():
        return None
    strokes: list[Stroke] = []
    max_width = 0.0
    found = False
    for art_path in sorted(acq_dir.glob("layer*/artwork.json")):
        art = _read_json(art_path)
        if not art:
            continue
        layer_job = _read_json(design_dir / "jobs" / art_path.parent.name / "job.json")
        layer_size = _job_size_mm(layer_job) or fallback_size
        layer_strokes, width = strokes_from_artwork(art, layer_size)
        strokes.extend(layer_strokes)
        max_width = max(max_width, width)
        found = True
    return (strokes, max_width) if found else None


def load_design_strokes(design_dir: Path) -> tuple[list[Stroke], float]:
    """Read artwork polylines, else layered artwork, else a compiled program, else the job's canvas box."""
    artwork = _read_json(design_dir / "acq" / "artwork.json")
    job = _read_json(design_dir / "job.json")
    size = _job_size_mm(job)
    if artwork:
        return strokes_from_artwork(artwork, size)
    layered = _load_layered_artwork(design_dir, size)
    if layered is not None:
        return layered
    program = _read_json(design_dir / "prepared" / "program.json")
    if program:
        return strokes_from_program(program, size)
    width = float(size or 35.0)
    return [_box_stroke(width, width)], width


def check_centred_placement(
    strokes: Sequence[Stroke],
    stickers: Sequence[Mapping[str, Any]],
    corridor: SkinCorridor,
    *,
    width_mm: float | None = None,
) -> Placement:
    """Whether a design drawn at the page's centre can be clear of the stickers and the skin's edge.

    The stickers are in the limb's frame. The draw's page has its centre at the middle of the clear stretch and its x
    along the robot base's, so how the design is turned on the limb is not known here. It is refused only when no turn
    of the limb is clear; the session checks the real one. It is never shifted: an offset worked out in the limb's
    frame lands elsewhere on the page.
    """
    boxes = boxes_from_stickers(stickers)
    width = float(width_mm if width_mm is not None else _strokes_width(strokes, None))
    centre = _page_centre(stickers, corridor.along_axis)
    if _clear_at_some_turn(strokes, boxes, corridor, centre):
        return Placement(True, width_mm=width)
    fit = 0.0
    for trial in range(math.ceil(width) - 1, 0, -1):
        if _clear_at_some_turn(_scale_strokes(strokes, trial / width), boxes, corridor, centre):
            fit = float(trial)
            break
    return Placement(False, message=_refusal(width, fit), max_width_mm=fit, width_mm=width)


def _page_centre(stickers: Sequence[Mapping[str, Any]], axis: Point) -> Point:
    """The page's origin in the limb's frame, as the session's `page_frame` lays it: on the limb's axis, midway
    between the innermost sticker edges on either side of the frame's origin."""
    near: list[float] = []
    far: list[float] = []
    for item in stickers:
        corners = _sticker_corners(item.get("corners_mm"), item.get("center_mm"),
                                   float(item.get("side_mm") or DEFAULT_STICKER_SIDE_MM))
        along = [x * axis[0] + y * axis[1] for x, y in corners]
        mean = sum(along) / len(along)
        if mean < 0.0:
            near.append(max(along))
        elif mean > 0.0:
            far.append(min(along))
    mid = (max(near) + min(far)) / 2.0 if near and far else 0.0
    return mid * axis[0], mid * axis[1]


def _clear_at_some_turn(
    strokes: Sequence[Stroke], boxes: Sequence[StickerBox], corridor: SkinCorridor, centre: Point,
) -> bool:
    outline = [_convex_hull([p for stroke in strokes for p in stroke])]
    for deg in range(0, 360, TURN_STEP_DEG):
        if not _stroke_in_corridor(_turned(outline, deg, centre)[0], corridor):
            continue
        turned = _turned(strokes, deg, centre)
        if not any(_stroke_hits_box(stroke, box) for stroke in turned for box in boxes):
            return True
    return False


def _turned(strokes: Sequence[Stroke], deg: float, centre: Point) -> list[Stroke]:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return [[(x * c - y * s + centre[0], x * s + y * c + centre[1]) for x, y in stroke] for stroke in strokes]


def _convex_hull(points: Sequence[Point]) -> list[Point]:
    pts = sorted(set(points))
    if len(pts) < 3:
        return pts

    def half(ordered: Iterable[Point]) -> list[Point]:
        out: list[Point] = []
        for p in ordered:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0.0:
                out.pop()
            out.append(p)
        return out[:-1]

    return half(pts) + half(reversed(pts))


def layout_from_mapping(data: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Normalise enrolled sticker geometry from a kiosk file, a constellation record, or an injected layout."""
    if not data:
        return None
    stickers = _stickers_from_mapping(data)
    if not stickers:
        return None
    width = data.get("forearm_width_mm")
    return {
        "stickers": stickers,
        "forearm_width_mm": None if width is None else float(width),
        "patches": data.get("patches"),
        "ends": data.get("ends"),
        "site": data.get("site"),
        "lies_deg": data.get("lies_deg"),
        "wrist": data.get("wrist"),
    }


def layout_from_constellation_record(record: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Limb-frame sticker corners from a measured constellation record, in page millimetres."""
    if not record:
        return None
    prior = ((record.get("measured") or {}) if isinstance(record.get("measured"), Mapping) else {}).get("prior") or {}
    raw = prior.get("stickers") if isinstance(prior, Mapping) else None
    if not isinstance(raw, Mapping) or not raw:
        raw = record.get("layout") if isinstance(record.get("layout"), Mapping) else None
    if not isinstance(raw, Mapping) or not raw:
        return None
    sizes = record.get("stickers") if isinstance(record.get("stickers"), Mapping) else {}
    stickers = [_sticker_from_prior(mid, corners, sizes) for mid, corners in raw.items()]
    stickers = [s for s in stickers if s is not None]
    if not stickers:
        return None
    return {
        "stickers": stickers,
        "patches": record.get("patches"),
        "ends": record.get("ends"),
        "site": record.get("site"),
        "forearm_width_mm": record.get("forearm_width_mm"),
    }


def read_layout_file(path: Path | None, site: str | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    data = _read_json(path)
    if site and data.get("site") not in (None, site):
        return None
    return layout_from_mapping(data) or layout_from_constellation_record(data)


def save_limb_layout(path: Path, limb: Mapping[str, Any], wrist: Sequence[int] = ()) -> None:
    """Keep the limb watch's stickers for `read_layout_file`, written whole: the robot's daemon reads it. `wrist` are
    those of the end the 3D limb shows as the wrist."""
    kept = {**{key: limb.get(key) for key in ("site", "patches", "ends", "layout", "lies_deg")}, "wrist": list(wrist)}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(kept) + "\n", encoding="utf-8")
    tmp.replace(path)


def _refusal(width_mm: float, fit_mm: float) -> str:
    width = int(round(width_mm))
    if fit_mm >= 1.0:
        fit = int(round(fit_mm))
        return (
            f"This {width} mm design does not fit clear of the stickers and the edge of the forearm; "
            f"try {fit} mm or smaller, or move the stickers farther apart."
        )
    return (
        f"This {width} mm design does not fit clear of the stickers and the edge of the forearm; "
        "try a smaller design, or move the stickers farther apart."
    )


def _sticker_corners(
    corners_mm: Sequence[Sequence[float]] | None,
    center_mm: Sequence[float] | None,
    side_mm: float,
) -> list[Point]:
    if corners_mm and len(corners_mm) >= 4:
        return [(_as_xy(c)[0], _as_xy(c)[1]) for c in list(corners_mm)[:4]]
    cx, cy = (0.0, 0.0) if not center_mm else _as_xy(center_mm)
    h = float(side_mm) / 2.0
    return [(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h)]


def _box_axes(pts: Sequence[Point]) -> tuple[float, float, float, float]:
    ux, uy = 1.0, 0.0
    for i in range(4):
        dx = pts[(i + 1) % 4][0] - pts[i][0]
        dy = pts[(i + 1) % 4][1] - pts[i][1]
        n = math.hypot(dx, dy)
        if n >= 1e-9:
            ux, uy = dx / n, dy / n
            break
    return ux, uy, -uy, ux


def _as_xy(raw: Sequence[float]) -> Point:
    return float(raw[0]), float(raw[1])


def _as_xy_mm(raw: Sequence[float]) -> Point:
    return float(raw[0]) * 1000.0, float(raw[1]) * 1000.0


def _canvas_mm(canvas: Any, size_mm: float | None) -> tuple[float, float]:
    if isinstance(canvas, Mapping) and canvas.get("width"):
        width = float(canvas["width"]) * 1000.0
        height = float(canvas.get("height") or canvas["width"]) * 1000.0
        return width, height
    width = float(size_mm or 35.0)
    return width, width


def _layer_strokes(program: Mapping[str, Any], width_mm: float, height_mm: float) -> list[Stroke]:
    strokes: list[Stroke] = []
    cx, cy = width_mm / 2.0, height_mm / 2.0
    for layer in program.get("layers") or ():
        if not isinstance(layer, Mapping):
            continue
        for element in layer.get("elements") or ():
            stroke = _element_stroke(element, cx, cy)
            if stroke:
                strokes.append(stroke)
    return strokes


def _element_stroke(element: Any, cx: float, cy: float) -> Stroke:
    if not isinstance(element, Mapping):
        return []
    pts = [(_as_xy_mm(p)[0] - cx, _as_xy_mm(p)[1] - cy) for p in (element.get("points_m") or ())]
    if element.get("closed") and len(pts) > 1 and pts[0] != pts[-1]:
        pts.append(pts[0])
    return pts


def _box_stroke(width_mm: float, height_mm: float) -> Stroke:
    hx, hy = width_mm / 2.0, height_mm / 2.0
    return [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy), (-hx, -hy)]


def _job_size_mm(job: Mapping[str, Any]) -> float | None:
    raw = job.get("size_mm")
    if isinstance(raw, (list, tuple)) and raw:
        return float(raw[0])
    if isinstance(raw, (int, float)):
        return float(raw)
    return None


def _program_at_mm(data: Mapping[str, Any]) -> Point:
    at = data.get("at_m")
    if isinstance(at, (list, tuple)) and len(at) >= 2:
        return float(at[0]) * 1000.0, float(at[1]) * 1000.0
    return 0.0, 0.0


def _strokes_width(strokes: Sequence[Stroke], size_mm: float | None) -> float:
    xs = [p[0] for stroke in strokes for p in stroke]
    if xs:
        return max(xs) - min(xs)
    return float(size_mm or 35.0)


def _longitudinal_span(
    stickers: Sequence[Mapping[str, Any]],
    patches: Sequence[Sequence[int]] | None,
) -> tuple[float, float, Point]:
    groups = _patch_groups(stickers, patches)
    if len(groups) >= 2:
        first, last, axis = _end_patch_pair(groups)
        lo = max(_keepout_proj_max(s, axis) for s in first)
        hi = min(_keepout_proj_min(s, axis) for s in last)
        if hi - lo >= 10.0:
            return lo, hi, axis
    return -DEFAULT_HALF_SPAN_MM, DEFAULT_HALF_SPAN_MM, (0.0, 1.0)


def _patch_groups(
    stickers: Sequence[Mapping[str, Any]],
    patches: Sequence[Sequence[int]] | None,
) -> list[list[Mapping[str, Any]]]:
    by_id = {int(s["id"]): s for s in stickers if s.get("id") is not None}
    if patches and by_id:
        groups = [[by_id[int(m)] for m in patch if int(m) in by_id] for patch in patches]
        return [g for g in groups if g]
    return _cluster_by_distance(stickers)


def _cluster_by_distance(stickers: Sequence[Mapping[str, Any]]) -> list[list[Mapping[str, Any]]]:
    n = len(stickers)
    if n == 0:
        return []
    centres = [_sticker_xy(s) for s in stickers]
    parent = list(range(n))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if math.hypot(centres[i][0] - centres[j][0], centres[i][1] - centres[j][1]) <= PATCH_GAP_MM:
                parent[root(i)] = root(j)
    buckets: dict[int, list[Mapping[str, Any]]] = {}
    for i, item in enumerate(stickers):
        buckets.setdefault(root(i), []).append(item)
    return list(buckets.values())


def _end_patch_pair(
    groups: Sequence[list[Mapping[str, Any]]],
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]], Point]:
    centres = [_group_xy(g) for g in groups]
    best = (0.0, 0, 1)
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            d = math.hypot(centres[j][0] - centres[i][0], centres[j][1] - centres[i][1])
            if d > best[0]:
                best = (d, i, j)
    d, i, j = best
    if d < 1e-6:
        return groups[0], groups[-1], (0.0, 1.0)
    dx, dy = (centres[j][0] - centres[i][0]) / d, (centres[j][1] - centres[i][1]) / d
    if (abs(dx) >= abs(dy) and dx < 0.0) or (abs(dy) > abs(dx) and dy < 0.0):
        i, j, dx, dy = j, i, -dx, -dy
    return groups[i], groups[j], (dx, dy)


def _group_xy(group: Sequence[Mapping[str, Any]]) -> Point:
    pts = [_sticker_xy(s) for s in group]
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def _sticker_xy(item: Mapping[str, Any]) -> Point:
    if item.get("center_mm"):
        return _as_xy(item["center_mm"])
    corners = item.get("corners_mm") or item.get("corners") or ()
    if corners:
        pts = [_as_xy(c) for c in corners]
        return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
    return 0.0, 0.0


def _keepout_proj_max(item: Mapping[str, Any], axis: Point) -> float:
    box = boxes_from_stickers([item])[0]
    proj = box.cx * axis[0] + box.cy * axis[1]
    ext = abs(box.ux * axis[0] + box.uy * axis[1]) * box.half_u + abs(box.vx * axis[0] + box.vy * axis[1]) * box.half_v
    return proj + ext


def _keepout_proj_min(item: Mapping[str, Any], axis: Point) -> float:
    box = boxes_from_stickers([item])[0]
    proj = box.cx * axis[0] + box.cy * axis[1]
    ext = abs(box.ux * axis[0] + box.uy * axis[1]) * box.half_u + abs(box.vx * axis[0] + box.vy * axis[1]) * box.half_v
    return proj - ext


def _corridor_coords(x: float, y: float, corridor: SkinCorridor) -> Point:
    ax, ay = corridor.along_axis
    return x * ax + y * ay, -x * ay + y * ax


def _stroke_in_corridor(stroke: Stroke, corridor: SkinCorridor) -> bool:
    for x, y in stroke:
        along, across = _corridor_coords(x, y, corridor)
        if abs(across) > corridor.half_width_mm + _TOUCH_MM:
            return False
        if along < corridor.y_min_mm - _TOUCH_MM or along > corridor.y_max_mm + _TOUCH_MM:
            return False
    return True


def _stroke_hits_box(stroke: Stroke, box: StickerBox) -> bool:
    if len(stroke) == 1:
        return _point_in_box(stroke[0], box)
    return any(_segment_hits_box(a, b, box) for a, b in zip(stroke, stroke[1:], strict=False))


def _point_in_box(pt: Point, box: StickerBox) -> bool:
    u, v = _to_box(pt, box)
    return abs(u) <= box.half_u + _TOUCH_MM and abs(v) <= box.half_v + _TOUCH_MM


def _to_box(pt: Point, box: StickerBox) -> Point:
    dx, dy = pt[0] - box.cx, pt[1] - box.cy
    return dx * box.ux + dy * box.uy, dx * box.vx + dy * box.vy


def _segment_hits_box(a: Point, b: Point, box: StickerBox) -> bool:
    p0, p1 = _to_box(a, box), _to_box(b, box)
    return _clip_hits(p0, p1, box.half_u + _TOUCH_MM, box.half_v + _TOUCH_MM)


def _clip_hits(p0: Point, p1: Point, half_u: float, half_v: float) -> bool:
    t0, t1 = 0.0, 1.0
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    for p, d, half in ((p0[0], dx, half_u), (p0[1], dy, half_v)):
        clipped = _clip_axis(p, d, half, t0, t1)
        if clipped is None:
            return False
        t0, t1 = clipped
    return t0 <= t1


def _clip_axis(p: float, d: float, half: float, t0: float, t1: float) -> tuple[float, float] | None:
    if d == 0.0:
        return (t0, t1) if abs(p) <= half else None
    lo, hi = sorted(((-half - p) / d, (half - p) / d))
    t0, t1 = max(t0, lo), min(t1, hi)
    return (t0, t1) if t0 <= t1 else None


def _scale_strokes(strokes: Sequence[Stroke], scale: float) -> list[Stroke]:
    return [[(p[0] * scale, p[1] * scale) for p in stroke] for stroke in strokes]


def _stickers_from_mapping(data: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = data.get("stickers") or data.get("forearm_stickers") or data.get("layout")
    if isinstance(raw, Mapping):
        return [s for s in (_sticker_from_prior(k, v, data.get("sizes") or {}) for k, v in raw.items()) if s]
    if isinstance(raw, list):
        return [_normalise_sticker(item) for item in raw if isinstance(item, Mapping)]
    return []


def _normalise_sticker(item: Mapping[str, Any]) -> dict[str, Any]:
    corners = item.get("corners_mm")
    if corners is None and item.get("corners_m") is not None:
        corners = [_as_xy_mm(c) for c in item["corners_m"]]
    elif corners is None and item.get("corners") is not None:
        corners = _corners_maybe_metres(item["corners"])
    side = item.get("side_mm") or item.get("edge_mm")
    if side is None and item.get("edge_m") is not None:
        side = float(item["edge_m"]) * 1000.0
    out: dict[str, Any] = {"id": item.get("id")}
    if corners is not None:
        out["corners_mm"] = [_as_xy(c) for c in corners]
    if item.get("center_mm") is not None:
        out["center_mm"] = list(_as_xy(item["center_mm"]))
    elif item.get("center_m") is not None:
        out["center_mm"] = list(_as_xy_mm(item["center_m"]))
    elif item.get("center") is not None:
        out["center_mm"] = list(_as_xy(item["center"]))
    if side is not None:
        out["side_mm"] = float(side)
    return out


def _corners_maybe_metres(corners: Sequence[Sequence[float]]) -> list[Point]:
    pts = [_as_xy(c) for c in corners]
    span = max((abs(p[0]) + abs(p[1]) for p in pts), default=0.0)
    scale = 1000.0 if span <= 1.0 else 1.0
    return [(p[0] * scale, p[1] * scale) for p in pts]


def _sticker_from_prior(mid: Any, corners: Any, sizes: Mapping[str, Any]) -> dict[str, Any] | None:
    try:
        pts = [_as_xy_mm(c) for c in list(corners)[:4]]
    except (TypeError, ValueError, IndexError):
        return None
    if len(pts) < 4:
        return None
    info = sizes.get(str(mid)) if isinstance(sizes, Mapping) else None
    side = None
    if isinstance(info, Mapping) and info.get("edge_m") is not None:
        side = float(info["edge_m"]) * 1000.0
    out: dict[str, Any] = {"id": int(mid), "corners_mm": pts}
    if side is not None:
        out["side_mm"] = side
    return out


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}
