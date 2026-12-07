"""Predicted appearance of a tatbot-program: its strokes as ink on a substrate, and what it costs.

This is a prediction, labelled with the weakest ink evidence it used. It is not the compile preview
(`tatbot_ink.preview`), which colours strokes by their display rgb to show order.

For a round mark, the tool's measured `line_width_m` takes precedence over a stated width, then the
generation width, with a fallback of 0.6 mm. A tool with a `magnum` row sweeps its recorded row length
(`row_mm`) and thickness (`thickness_mm`) at the page angle `row_deg`.

A dipped ink fades over the last quarter of its `mm_per_dip` to 40% strength. The renderer assumes a
stroke's `deposition` (one value, or one per point for a whip's ramp) scales coverage linearly. Each
resource's strokes accumulate in one layer. A positive `spread_mm` blurs the layers before they
composite in order of each resource's first stroke.

For round marks, the renderer models the needle pokes in `stats.dose` along the line and during dwell at its
ends as equivalent steady passes. A repeated vertex preserves the turn between the incoming and outgoing segments.
Magnum rows and strokes without a dose entry use the unweighted passes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .color import linear_to_srgb
from .inks import look, weakest
from .raster import add_stroke, composite
from .timing import minutes

# Display colours for substrates, not measurements. Skin tones are a light-to-deep ladder of six.
SUBSTRATES = {
    "paper": (246, 244, 239),
    "silicone": (233, 206, 186),
    "skin-1": (246, 221, 203), "skin-2": (234, 199, 172), "skin-3": (214, 170, 135),
    "skin-4": (183, 135, 99), "skin-5": (138, 94, 66), "skin-6": (88, 58, 42),
}
DEFAULT_WIDTH_MM = 0.6
FADE_START, FADE_FLOOR = 0.75, 0.4
RAMP_STEP_MM = 0.25   # a deposition ramp is drawn in steps finer than a line's width, so it shows no bands
DOSE_END_MM = 1.0     # a stroke's start and end in its dose record: its first and last millimetre (tatbot_motion.dose)
DOSE_TURN_MM = 0.25   # a turn's dose is drawn this far each side of its vertex...
DOSE_TURN_DEG = 30.0  # ...where the stroke turns at least this much


@dataclass
class Rendering:
    srgb: np.ndarray            # (H, W, 3) in 0..1, row 0 at the top of the page
    coverage: dict[str, np.ndarray]
    report: dict


def _substrate(name_or_rgb) -> tuple[float, float, float]:
    rgb = SUBSTRATES.get(name_or_rgb, name_or_rgb) if isinstance(name_or_rgb, str) else name_or_rgb
    if isinstance(rgb, str):
        raise ValueError(f"unknown substrate {name_or_rgb!r}; have {', '.join(SUBSTRATES)}")
    return tuple(c / 255.0 for c in rgb)


def _densify(pts_mm: np.ndarray, step_mm: float = 1.0) -> np.ndarray:
    """Split segments longer than `step_mm`, so a long straight hatch line fades along its length."""
    if len(pts_mm) < 2:
        return pts_mm
    out = [pts_mm[:1]]
    for a, b in zip(pts_mm[:-1], pts_mm[1:], strict=True):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step_mm)))
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.vstack(out)


def _arc_mm(pts_mm: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts_mm, axis=0), axis=1))])


def _deposition(op: dict, n: int) -> np.ndarray:
    """The stroke's deposition at each of its `n` points: one value or one per point, 1 when it has none."""
    dep = np.asarray(op.get("deposition", 1.0), float)
    if dep.ndim and dep.shape != (n,):
        raise ValueError(f"stroke {op.get('id', '?')}: {dep.size} deposition values for {n} points")
    return np.clip(np.broadcast_to(dep, (n,)), 0.0, 1.0)


def _dose(dose_record: dict | None, op: dict, pts_mm: np.ndarray, turns_mm: np.ndarray, width_mm: float):
    """(each segment's pokes over the steady dose, the pokes on the spot at the stroke's two ends in steady passes
    across its mark) from the program's dose record; (None, (0, 0)) for a program or a stroke without one."""
    record = dose_record or {}
    row = (record.get("strokes") or {}).get(op.get("id"))
    if row is None:
        return None, (0.0, 0.0)
    start, middle, end, corner, _, down, up = row
    steady = record["steady_per_mm"]
    dwell = (down / (steady * width_mm), up / (steady * width_mm))
    if middle is None or len(pts_mm) < 2:   # a dot: all of it on the spot
        return None, dwell
    arc = _arc_mm(pts_mm)
    at, zone = (arc[:-1] + arc[1:]) / 2, min(DOSE_END_MM, arc[-1] / 2)
    pokes = np.full(len(at), float(middle))
    if corner is not None and len(turns_mm):
        pokes[np.abs(at[:, None] - turns_mm[None, :]).min(axis=1) <= DOSE_TURN_MM] = corner
    pokes[at <= zone], pokes[at >= arc[-1] - zone] = start, end
    return pokes / steady, dwell


def _turns_mm(pts_mm: np.ndarray) -> np.ndarray:
    """The arc lengths (mm) of a polyline's vertices that turn DOSE_TURN_DEG or more."""
    if len(pts_mm) < 3:
        return np.zeros(0)
    seg = np.diff(pts_mm, axis=0)
    length = np.linalg.norm(seg, axis=1)
    moving = length > 0
    length = length[moving]
    unit = seg[moving] / length[:, None]
    turn = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", unit[:-1], unit[1:]), -1.0, 1.0)))
    return np.cumsum(length)[:-1][turn >= DOSE_TURN_DEG]


def _width_mm(resource: dict, op: dict, width_mm: float | None) -> float:
    measured = (resource.get("tool") or {}).get("line_width_m")
    if measured:
        return measured * 1000.0
    if width_mm:
        return width_mm
    return (op.get("generation_width_m") or DEFAULT_WIDTH_MM / 1000.0) * 1000.0


def _mm_per_dip(resource: dict) -> float | None:
    if (resource.get("tool") or {}).get("ink") != "dip":
        return None
    return (resource.get("dip") or {}).get("mm_per_dip")


def _tool_mark(resource: dict, op: dict, width_mm: float | None, px_per_mm: float) -> tuple[float, np.ndarray | None]:
    """(deposited width in mm, magnum needle row vector in pixels or None for a round mark)."""
    magnum = (resource.get("tool") or {}).get("magnum")
    if magnum:   # its row swept along the line, held at the page angle row_deg (y down in pixels)
        a = np.radians(magnum["row_deg"])
        return magnum["thickness_mm"], magnum["row_mm"] * px_per_mm * np.array([np.cos(a), -np.sin(a)])
    return _width_mm(resource, op, width_mm), None


def _prepare_stroke(op: dict, *, densify_for_fade: bool, dosed: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stroke points in mm (closed when flagged), per-point deposition, and pre-densification turn arc lengths (mm)."""
    pts_mm = np.asarray(op["points_m"], float) * 1000.0
    dep = _deposition(op, len(pts_mm))
    if op.get("closed") and len(pts_mm) > 1 and not np.array_equal(pts_mm[0], pts_mm[-1]):
        pts_mm = np.vstack([pts_mm, pts_mm[:1]])
        dep = np.r_[dep, dep[:1]]
    ramp = np.ptp(dep) > 0
    turns = _turns_mm(pts_mm) if dosed else np.zeros(0)
    if densify_for_fade or ramp or dosed:
        dense = _densify(pts_mm, RAMP_STEP_MM if ramp or dosed else 1.0)
        dep, pts_mm = np.interp(_arc_mm(dense), _arc_mm(pts_mm), dep), dense
    return pts_mm, dep, turns


def _stroke_opacity(pts_mm: np.ndarray, dep: np.ndarray, since_mm: float,
                    mm_per_dip: float | None) -> tuple[np.ndarray, float, float]:
    """Per-segment opacity (dip fade times midpoint deposition), stroke length (mm), and partial-deposition length (mm)."""
    seg = np.linalg.norm(np.diff(pts_mm, axis=0), axis=1) if len(pts_mm) > 1 else np.zeros(1)
    seg_dep = (dep[:-1] + dep[1:]) / 2 if len(dep) > 1 else dep
    opacity = seg_dep
    if mm_per_dip:
        along = since_mm + np.concatenate([[0.0], np.cumsum(seg)[:-1]])
        start = FADE_START * mm_per_dip
        t = np.clip((along - start) / (mm_per_dip - start), 0.0, 1.0)
        opacity = (1.0 - (1.0 - FADE_FLOOR) * t) * seg_dep
    return opacity, float(seg.sum()), float(seg[seg_dep < 1.0].sum())


def _page_to_px(pts_mm: np.ndarray, width_m: float, height_m: float, px_per_mm: float) -> np.ndarray:
    """Page millimetres (centred, y up) to pixel coordinates (top-left origin, y down)."""
    return np.column_stack([(pts_mm[:, 0] + width_m * 500) * px_per_mm, (height_m * 500 - pts_mm[:, 1]) * px_per_mm])


def render_program(program: dict, catalog: dict, substrate="silicone", px_per_mm: float = 10.0,
                   width_mm: float | None = None, spread_mm: float = 0.0, fade: bool = True) -> Rendering:
    width_m, height_m = program["page"]["size_m"]
    shape = (int(round(height_m * 1000 * px_per_mm)), int(round(width_m * 1000 * px_per_mm)))
    sub_name = substrate if isinstance(substrate, str) else "custom"
    resources = {r["id"]: r for r in program["resources"]}
    dose = (program.get("stats") or {}).get("dose")
    dosed_strokes = (dose or {}).get("strokes") or {}
    coverage: dict[str, np.ndarray] = {}
    since = dict.fromkeys(resources, 0.0)
    contact = dict.fromkeys(resources, 0.0)
    partial = dict.fromkeys(resources, 0.0)
    for op in program["ops"]:
        rid = op.get("resource_id")
        if op["op"] == "dip":
            since[rid] = 0.0
        if op["op"] != "stroke":
            continue
        res = resources[rid]
        mm_per_dip = _mm_per_dip(res) if fade else None
        dosed = op.get("id") in dosed_strokes
        pts_mm, dep, turns = _prepare_stroke(op, densify_for_fade=bool(mm_per_dip), dosed=dosed)
        opacity, length_mm, partial_mm = _stroke_opacity(pts_mm, dep, since[rid], mm_per_dip)
        since[rid] += length_mm
        contact[rid] += length_mm
        partial[rid] += partial_mm
        px = _page_to_px(pts_mm, width_m, height_m, px_per_mm)
        mark_width, row = _tool_mark(res, op, width_mm, px_per_mm)
        pokes, dwell = (None, (0.0, 0.0)) if row is not None else _dose(dose, op, pts_mm, turns, mark_width)
        if rid not in coverage:
            coverage[rid] = np.zeros(shape)
        add_stroke(coverage[rid], px, mark_width * px_per_mm, opacity, row, pokes, dwell)
    if spread_mm > 0:
        from scipy.ndimage import gaussian_filter
        coverage = {rid: gaussian_filter(c, spread_mm * px_per_mm) for rid, c in coverage.items()}
    looks = {rid: look(catalog, resources[rid]["ink_id"], sub_name) for rid in coverage}
    linear = composite(_substrate(substrate), [(looks[rid], c) for rid, c in coverage.items()], shape=shape)
    report = {
        "substrate": sub_name, "px_per_mm": px_per_mm, "spread_mm": spread_mm, "fade": fade,
        "inks": {rid: {"ink_id": lk.ink_id, "source": lk.source, "contact_mm": round(contact[rid], 1),
                       "partial_mm": round(partial[rid], 1),
                       "area_mm2": round(float(coverage[rid].sum()) / px_per_mm ** 2, 1)}
                 for rid, lk in looks.items()},
        "weakest_source": weakest(looks.values()),
        "dose": {key: dose[key] for key in ("model", "rate_hz", "ends", "steady_per_mm")} if dose else None,
        "time": minutes(program),
    }
    return Rendering(linear_to_srgb(linear), coverage, report)
