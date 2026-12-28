"""Whip and pendulum shading: a tone image as strokes whose deposition follows the tone along them.

Tone is darkness, 1 - luminance: 1 is full ink, 0 none. Strokes run along one direction, from dark to light (the
tone's mean descent unless an angle is given), `pitch_mm` apart, and each point's deposition is the tone under it,
so the predicted render's coverage follows the image. Where the tone is under `floor` no stroke runs.

- whip: one stroke per run of tone, begun at its darker end, fading as the tone does. Every whip pays its own
  descent and lift on the robot.
- pendulum: neighbouring runs joined into one zigzag where their ends lie within `join_mm`, its turns at the light
  end lifted out (deposition 0) and at the dark end kept in, so a region pays one descent and lift.

Deposition never rises along a stroke faster than 1 per `rise_mm`: the needle goes in no steeper than the planner's
skin ride (a 0.5 slope over an assumed 2 mm lift), so a pendulum's swings toward a steep dark edge reach it lighter.
A stroke's start is its descent, which goes straight to depth, so a steep climb there is trimmed, not ramped.
Deposition below 1 is a lift on the robot: `artwork` freezes the strokes for `tatbot ros compile`, which draws them
with a tool whose datasheet records its fade_lift_mm; the render previews them.

The cartridge sets the mark (tatbot_art.cartridge). A round liner's strokes follow the tone's descent and lie its
width apart. A magnum's run across its row, the way nearer the descent, a swath apart: the robot
holds one heading per page, so a tone whose descent runs along the row cannot be whipped with that magnum on that
page, and `off_descent_deg` says how far the strokes stray from it.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, map_coordinates

TECHNIQUES = ("whip", "pendulum")
ADAPTER = "tatbot-art-shade/1"   # an acquired-artwork adapter (tatbot_contracts.artwork.ACQUIRED_ADAPTERS)
MIN_RUN_MM = 1.0   # shorter runs are dots, which tatbot ros compile drops beside a line (tatbot_ink.place MIN_STROKE_M)


@dataclass(frozen=True)
class Shading:
    technique: str = "whip"
    angle_deg: float | None = None   # stroke direction, dark to light, counter-clockwise from +x; None: from the tone
    pitch_mm: float | None = None    # between neighbouring strokes; None: the mark's width, so tone 1 is solid
    step_mm: float = 0.25            # tone sampled this finely along a stroke
    floor: float = 0.05              # tone under this draws nothing
    rise_mm: float = 4.0             # deposition rises from 0 to 1 over at least this much path
    join_mm: float | None = None     # a pendulum joins runs whose ends are this close; None: the greater of 3 mm and two pitches
    tol_mm: float = 0.02             # simplification: points within this of the line are dropped (deposition 0.02 counts as it)


def tone_from_image(path, width_mm: float, px_per_mm: float) -> np.ndarray:
    """(H, W) darkness in 0..1, row 0 at the top, `width_mm` wide at `px_per_mm`; transparency is paper."""
    from PIL import Image

    from .image import on_paper

    for flag, value in (("--width-mm", width_mm), ("--px-per-mm", px_per_mm)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{flag} must be finite and positive")
    with Image.open(path) as im:
        grey = on_paper(im).convert("L")
        w = max(1, int(round(width_mm * px_per_mm)))
        grey = grey.resize((w, max(1, int(round(grey.height * w / grey.width)))), Image.Resampling.LANCZOS)
    return 1.0 - np.asarray(grey, float) / 255.0


def _sampler(tone: np.ndarray, px_per_mm: float):
    """Tone at page points (mm, origin at the image centre, y up), bilinear, 0 outside."""
    h, w = tone.shape

    def at(pts_mm: np.ndarray) -> np.ndarray:
        cols = (pts_mm[:, 0] + w / (2 * px_per_mm)) * px_per_mm - 0.5
        rows = (h / (2 * px_per_mm) - pts_mm[:, 1]) * px_per_mm - 0.5
        return map_coordinates(tone, [rows, cols], order=1, mode="constant", cval=0.0)
    return at


def descent_angle(tone: np.ndarray, floor: float = 0.05) -> float:
    """The direction (deg, y up) from dark to light: against the tone's mean gradient inside where it inks (its
    hard edges eroded away, or they would outweigh the fade); 0 when flat."""
    smooth = gaussian_filter(tone, 1.0)
    g_rows = np.gradient(smooth, axis=0) if smooth.shape[0] > 1 else np.zeros_like(smooth)
    g_cols = np.gradient(smooth, axis=1) if smooth.shape[1] > 1 else np.zeros_like(smooth)
    inked = binary_erosion(tone >= floor, iterations=3)
    if not inked.any():
        inked = tone >= floor
    if not inked.any():
        return 0.0
    gx, gy = float(g_cols[inked].mean()), float(-g_rows[inked].mean())
    return 0.0 if math.hypot(gx, gy) < 1e-6 else math.degrees(math.atan2(-gy, -gx))


def runs(tone: np.ndarray, px_per_mm: float, s: Shading, angle_deg: float) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Per scan line (in order across the image), its runs of tone at or over the floor, each (points mm, tone),
    sampled every step_mm along the stroke direction."""
    at = _sampler(tone, px_per_mm)
    a = math.radians(angle_deg)
    d, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    reach = math.hypot(*tone.shape) / (2 * px_per_mm) + s.pitch_mm
    t = np.arange(-reach, reach + s.step_mm, s.step_mm)
    lines = []
    for offset in np.arange(-reach, reach + s.pitch_mm, s.pitch_mm):
        pts = offset * n + t[:, None] * d
        value = at(pts)
        inked = np.flatnonzero(value >= s.floor)
        found = []
        if len(inked):
            for chunk in np.split(inked, np.flatnonzero(np.diff(inked) > 1) + 1):
                if (len(chunk) - 1) * s.step_mm >= MIN_RUN_MM:
                    found.append((pts[chunk], np.clip(value[chunk], 0.0, 1.0)))
        lines.append(found)
    return lines


def start_in(pts: np.ndarray, dep: np.ndarray, rise_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """A stroke without its leading samples while the tone climbs faster than 1 per `rise_mm` (an edge's
    antialiasing): it descends where the climb levels off, straight to that depth, instead of ramping in."""
    ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    i = 0
    while i < len(dep) - 2 and dep[i + 1] - dep[i] > ds[i] / rise_mm:
        i += 1
    return pts[i:], dep[i:]


def limit_rise(pts: np.ndarray, dep: np.ndarray, rise_mm: float) -> np.ndarray:
    """`dep` lowered wherever it would rise faster along `pts` than 1 per `rise_mm`."""
    out = dep.astype(float).copy()
    ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    for i in range(1, len(out)):
        out[i] = min(out[i], out[i - 1] + ds[i - 1] / rise_mm)
    return out


def simplify(pts: np.ndarray, dep: np.ndarray, tol_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """Douglas-Peucker over (x, y, deposition), deposition scaled so 0.02 of it weighs as tol_mm."""
    if tol_mm <= 0 or len(pts) < 3:
        return pts.copy(), dep.copy()
    xyz = np.column_stack([pts, dep * (tol_mm / 0.02)])
    keep = np.zeros(len(xyz), bool)
    keep[[0, -1]] = True
    stack = [(0, len(xyz) - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi - lo < 2:
            continue
        seg, rel = xyz[hi] - xyz[lo], xyz[lo + 1:hi] - xyz[lo]
        u = np.clip((rel @ seg) / (seg @ seg), 0.0, 1.0) if seg @ seg > 0 else np.zeros(len(rel))
        dist = np.linalg.norm(rel - u[:, None] * seg, axis=1)
        k = int(np.argmax(dist))
        if dist[k] > tol_mm:
            stack += [(lo, lo + 1 + k), (lo + 1 + k, hi)]
            keep[lo + 1 + k] = True
    return pts[keep], dep[keep]


def _darker_first(pts: np.ndarray, dep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    third = max(1, len(dep) // 3)
    return (pts, dep) if dep[:third].mean() >= dep[-third:].mean() else (pts[::-1], dep[::-1])


def whips(lines) -> list[tuple[np.ndarray, np.ndarray]]:
    return [_darker_first(pts, dep) for line in lines for pts, dep in line]


def _nearest_run(candidates: list[tuple[np.ndarray, np.ndarray]], end: np.ndarray,
                 join_mm: float) -> tuple[int, bool] | None:
    """Index and orientation (True to reverse) of the run with an end nearest `end` within `join_mm`."""
    best: tuple[float, int, bool] | None = None
    for i, (pts, _dep) in enumerate(candidates):
        for flip in (False, True):
            start = pts[-1] if flip else pts[0]
            gap = float(np.linalg.norm(start - end))
            if gap <= join_mm and (best is None or gap < best[0]):
                best = (gap, i, flip)
    return None if best is None else (best[1], best[2])


def _chain_pendulum(pool: list[list[tuple[np.ndarray, np.ndarray]]], start_line: int,
                    at, s: Shading) -> tuple[np.ndarray, np.ndarray]:
    """Trace one zigzag chain forward from the first remaining run on `start_line`, consuming joined runs."""
    pts, dep = _darker_first(*pool[start_line].pop(0))
    parts_p, parts_d = [pts], [dep]
    for next_line in pool[start_line + 1:]:
        end, end_dep = parts_p[-1][-1], parts_d[-1][-1]
        hit = _nearest_run(next_line, end, s.join_mm)
        if hit is None:
            break
        i, flip = hit
        next_pts, next_dep = next_line[i]
        if flip:
            next_pts, next_dep = next_pts[::-1], next_dep[::-1]
        light = max(end_dep, next_dep[0]) <= 2 * s.floor
        if not light and at(((end + next_pts[0]) / 2)[None])[0] < s.floor:
            break
        next_line.pop(i)
        if light:
            parts_d[-1] = np.r_[parts_d[-1][:-1], 0.0]
            next_dep = np.r_[0.0, next_dep[1:]]
        parts_p.append(next_pts)
        parts_d.append(next_dep)
    return np.vstack(parts_p), np.concatenate(parts_d)


def pendulums(lines, at, s: Shading) -> list[tuple[np.ndarray, np.ndarray]]:
    """Runs chained line by line into zigzags: each next run is the one on the following line with an end within
    join_mm of the chain's end, entered from that end. A join at the light end is lifted out (both ends 0); one
    through untoned paper (a notch between two dark ends) is refused and starts a new chain."""
    pool = [list(line) for line in lines]
    chains = []
    for k, line in enumerate(pool):
        while line:
            chains.append(_chain_pendulum(pool, k, at, s))
    return chains


def stroke_angle(descent_deg: float, cartridge) -> float:
    """A round mark follows the tone's descent; a magnum runs across its row, whichever way across is nearer it."""
    across = cartridge.across_deg()
    if across is None:
        return descent_deg
    angle = across if math.cos(math.radians(descent_deg - across)) >= 0 else across + 180.0
    return (angle + 180.0) % 360.0 - 180.0


def _validate_shading(s: Shading) -> None:
    if s.technique not in TECHNIQUES:
        raise ValueError(f"technique must be one of {', '.join(TECHNIQUES)}")
    if not math.isfinite(s.floor) or not 0 < s.floor <= 1:
        raise ValueError("floor must be finite and in (0, 1]")
    if not math.isfinite(s.step_mm) or s.step_mm <= 0:
        raise ValueError("step_mm must be finite and above 0 mm")
    if not math.isfinite(s.rise_mm) or s.rise_mm <= 0:
        raise ValueError("rise_mm must be finite and above 0 mm")
    if not math.isfinite(s.tol_mm) or s.tol_mm < 0:
        raise ValueError("tol_mm must be finite and nonnegative")
    if s.angle_deg is not None and not math.isfinite(s.angle_deg):
        raise ValueError("angle_deg must be finite")
    if s.join_mm is not None and (not math.isfinite(s.join_mm) or s.join_mm < 0):
        raise ValueError("join_mm must be finite and nonnegative")


def generate(tone: np.ndarray, px_per_mm: float, s: Shading, cartridge) -> tuple[list[dict], dict]:
    """The strokes (page mm: points and deposition) a `cartridge` (tatbot_art.cartridge.Cartridge) draws, and a
    summary of how they were made: the angle, the tone's descent and the mark at that angle."""
    _validate_shading(s)
    descent = descent_angle(tone, s.floor)
    angle = stroke_angle(descent, cartridge) if s.angle_deg is None else float(s.angle_deg)
    pitch = cartridge.swath_mm(angle) if s.pitch_mm is None else s.pitch_mm
    if not math.isfinite(pitch) or pitch <= 0:
        raise ValueError("pitch_mm must be finite and above 0 mm")
    join = max(3.0, 2.0 * pitch) if s.join_mm is None else s.join_mm
    s = replace(s, pitch_mm=pitch, join_mm=join)
    lines = runs(tone, px_per_mm, s, angle)
    raw = whips(lines) if s.technique == "whip" else pendulums(lines, _sampler(tone, px_per_mm), s)
    strokes = []
    for pts, dep in raw:
        pts, dep = start_in(pts, dep, s.rise_mm)
        pts, dep = simplify(pts, limit_rise(pts, dep, s.rise_mm), s.tol_mm)
        strokes.append({"points_mm": pts, "deposition": dep})
    off = abs((angle - descent + 180.0) % 360.0 - 180.0)
    return strokes, {**asdict(s), "angle_deg": round(angle, 2), "descent_deg": round(descent, 2),
                     "off_descent_deg": round(off, 1), "runs": sum(map(len, lines)), "mark": cartridge.describe(angle)}


def artwork(strokes: list[dict], size_mm: tuple[float, float], ink_id: str, colour_srgb, info: dict, *, name: str,
            source_sha256: str, identifier: str) -> dict:
    """The strokes as an acquired artwork `tatbot ros compile` places and draws (tatbot.inkmap-artwork/2): canvas
    metres from its lower left, y up, each path at the mark's width with its deposition per point. `colour_srgb` is
    that ink's catalogue colour, in 0..1. Its recipe digest binds the settings and mark that made it (generate's
    `info`) to the tone image's bytes (`source_sha256`)."""
    from .freeze import freeze_paths

    w, h = size_mm

    def canvas(x, y):   # page mm about the centre to canvas metres from the lower left, inside it
        return [round(min(max(float(x) + w / 2, 0.0), w) / 1000.0, 9), round(min(max(float(y) + h / 2, 0.0), h) / 1000.0, 9)]

    def deposition(values):
        # The compiler treats a per-point ramp as a fade. A solid pass has no lift.
        return 1.0 if np.all(np.equal(values, 1.0)) else [round(float(d), 4) for d in values]

    elements = [{"id": f"shade-{k + 1}", "kind": "path", "closed": False, "fill": False,
                 "width_m": round(info["mark"]["width_mm"] / 1000.0, 7),
                 "deposition": deposition(st["deposition"]),
                 "points_m": [canvas(x, y) for x, y in st["points_mm"]]} for k, st in enumerate(strokes)]
    rgb = [round(min(max(float(c), 0.0), 1.0), 6) for c in colour_srgb]
    geometry = {"canvas_m": {"width": w / 1000.0, "height": h / 1000.0}, "inks": [{"id": ink_id, "color_srgb": rgb}],
                "layers": [{"id": "shade", "ink_id": ink_id, "elements": elements}], "negative_space_masks": []}
    return freeze_paths(geometry, {"shading": info}, name=name, identifier=identifier, adapter=ADAPTER,
                        source_sha256=source_sha256, tol_mm=info["tol_mm"])


def preview_program(strokes: list[dict], size_mm: tuple[float, float], ink_id: str, mark: dict) -> dict:
    """The strokes as a program `tatbot art render` draws with the `mark` (generate's summary's: a round mark's
    width, a magnum's row), timed by the planner's own estimate. Not executable: it has no format or page
    measurement; `artwork` is what compiles."""
    from tatbot_motion import load_motion
    from tatbot_motion.estimate import estimate_duration

    ops = [{"op": "stroke", "id": f"s{k:04d}", "resource_id": ink_id, "generation_width_m": mark["width_mm"] / 1000.0,
            "points_m": (st["points_mm"] / 1000.0).tolist(), "deposition": np.round(st["deposition"], 4).tolist()}
           for k, st in enumerate(strokes)]
    tool = {"id": mark["tool_id"], **({"magnum": mark["magnum"]} if mark["magnum"] else {})}
    motion = load_motion()
    travel = sum(float(np.linalg.norm(b["points_mm"][0] - a["points_mm"][-1])) for a, b in zip(strokes, strokes[1:],
                                                                                              strict=False)) / 1000.0
    timing = estimate_duration(ops, float(motion["tip_speed"]["draw_default_m_s"]), travel, motion)
    return {"page": {"size_m": [size_mm[0] / 1000.0, size_mm[1] / 1000.0]},
            "resources": [{"id": ink_id, "ink_id": ink_id, "tool": tool}], "ops": ops,
            "stats": {"strokes": len(ops), "travel_m": round(travel, 4), "time_estimate": timing}}
