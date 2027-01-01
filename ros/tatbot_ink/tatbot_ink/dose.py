"""A program's dose: the needle pokes each stroke lays along its line and each spot of the page takes.

tatbot_ink.passes counts how often the pen comes over a spot; this counts what the pen does while it is there.
Each stroke's pokes come from the planner's time law and the machine's rate (tatbot_motion.dose), so an ease, a
corner and the dwell where the pen comes down and lifts all show. A cell's figure is the pokes of every needle
group that covered it: a mark's width of line at the steady dose in one pass, more where the pen was slow or
came back.

A run's drawn dose (drawn) counts the same from what the arm did: the time its measured tip spent over each part
of a stroke, at the same machine rate, beside the time its commanded arc did.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
from tatbot_contracts.ros_progress import PAGE_ARC
from tatbot_contracts.ros_scene import mapped, sent_print_from_page
from tatbot_motion import dose as stroke_dose
from tatbot_motion.plan import FLY, STOP, blend_corners, corner_blend_m

from tatbot_ink import passes
from tatbot_ink.segment import arc_lengths, moved

DRAWN_MODEL = "tatbot-dose-drawn/1"
DRAWN_BIN_M = 0.001       # the drawn dose's bins, the millimetre the lab reads ends and turns by: FK of the encoders
                          # steps the tip 0.1-0.4 mm about its path at 20 Hz, too much for the plan's BIN_M
_recent: dict[str, dict] = {}   # strokes()' last results: a compile's preview asks again for what its stats just ran


def _line(op: dict, motion: dict) -> np.ndarray:
    """A stroke's page polyline as drawn, including any corner blends."""
    return _dose_path(op, motion)[0]


def _dose_path(op, motion):
    """Dose bins follow the rounded page line. A fillet carries addresses on the original design."""
    points = np.asarray(op["points_m"], float).reshape(-1, 2)
    if op.get("closed") and len(points) > 1 and np.linalg.norm(points[0] - points[-1]) > 1e-9:
        points = np.vstack([points, points[:1]])
    blend = corner_blend_m(op, motion)
    return blend_corners(points, blend) if blend > 0.0 and len(points) > 2 else (points, None)


def _dose_goals(op, motion, goals):
    points, source = _dose_path(op, motion)
    if source is None:
        return goals
    # Repeated page vertices also have zero length on the rounded XY line.
    keep = np.r_[True, np.diff(source) > 0]
    page, rounded = source[keep], arc_lengths(points)[keep]
    return [{**g, "arc": np.interp(g["arc"], page, rounded)} if g.get("arc_frame") == PAGE_ARC else g for g in goals]


def _cruise(program: dict, motion: dict) -> float:
    return min(float(program["draw_speed_m_s"]), float(motion["tip_speed"]["pen_down_max_m_s"]))


def _joined_after(ops: list[dict], index: int) -> bool:
    following = ops[index + 1] if index + 1 < len(ops) else None
    return following is not None and following["op"] == "stroke" and bool(following.get("continues"))


def strokes(program: dict, motion: dict) -> dict:
    """{stroke op id: tatbot_motion.dose.StrokeDose} as the session will plan each: at the program's speed under
    the pen-down cap, joined pen-down where the op or the one after it continues, its corners blended and its ends
    stopping or flying by `motion`, a flying end stopping where its run would leave the page's clear area."""
    ops = program["ops"]
    key = hashlib.sha256(json.dumps([ops, program["draw_speed_m_s"], program["page"]["clear_m"],
                                     [(row["id"], row.get("pen_mode")) for row in program["resources"]], motion],
                                    sort_keys=True).encode()).hexdigest()
    if key in _recent:
        return dict(_recent[key])
    cruise = _cruise(program, motion)
    settle = {row["id"]: float(motion["pen"][row.get("pen_mode") or motion["pen"]["mode"]]["settle_s"])
              for row in program["resources"]}
    out = {}
    for index, op in enumerate(ops):
        if op["op"] != "stroke":
            continue
        out[op["id"]] = stroke_dose.stroke(
            _line(op, motion), cruise, motion, joined=bool(op.get("continues")),
            lift_at_end=not _joined_after(ops, index), clear_m=program["page"]["clear_m"],
            settle_s=settle[op["resource_id"]])
    while len(_recent) >= 2:
        _recent.pop(next(iter(_recent)))
    _recent[key] = out
    return dict(out)


def _spread(values) -> dict:
    values = np.asarray([v for v in values if v is not None], float)
    if not len(values):
        return {"median": None, "p95": None, "max": None}
    return {"median": round(float(np.median(values)), 1), "p95": round(float(np.percentile(values, 95)), 1),
            "max": round(float(values.max()), 1)}


def _continuous(program: dict, motion: dict, doses: dict):
    """Group consecutive continuing stroke ops into one continuous pen-down contact, as passes.program_lines does."""
    width = passes._widths(program)
    groups, previous_resource = [], None
    for op in program["ops"]:
        if op["op"] != "stroke" or op["id"] not in doses:
            previous_resource = None
            continue
        pts = moved(_line(op, motion))
        w, d = float(width[op["id"]]), doses[op["id"]]
        if (op.get("continues") and groups and previous_resource == op["resource_id"]
                and groups[-1][0] == w and np.array_equal(groups[-1][1][-1][0][-1], pts[0])):
            groups[-1][1].append((pts, d))
        else:
            groups.append((w, [(pts, d)]))
        previous_resource = op["resource_id"]
    return groups


def _dwells(parts, width: float, origin, cell: float, nx: int):
    """Each chunk's touchdown and liftoff dwell on its endpoint discs: (cells, pokes, steady passes)."""
    for pts, d in parts:
        if d.touchdown or d.liftoff:
            touched, end = passes._footprints(pts[[0, -1]], width, origin, cell, nx)
            dwell = np.array([d.touchdown, d.liftoff])[end]
            yield touched, dwell, dwell / (d.steady_per_mm * width * 1000.0)


def _sample_contact(parts, cell: float):
    """Concatenate one continuous pen-down contact's chunks into a single polyline, sample arcs, laid and steady
    pokes per sample, and the cumulative sample counts marking chunk boundaries."""
    points_list, s_list, laid_list, even_list = [], [], [], []
    offset = 0.0
    for index, (pts, d) in enumerate(parts):
        arc = arc_lengths(pts)
        edges = np.linspace(0.0, arc[-1], int(np.ceil(arc[-1] / cell)) + 2)
        points_list.append(pts if index == 0 else pts[1:])
        s_list.append(offset + 0.5 * (edges[:-1] + edges[1:]))
        laid_list.append(np.diff(d.laid(edges)))
        even_list.append(np.maximum(np.diff(edges), 1e-12) * 1000.0 * d.steady_per_mm)
        offset += float(arc[-1])
    cuts = np.cumsum([len(part) for part in s_list])
    return (np.vstack(points_list), np.concatenate(s_list),
            np.concatenate(laid_list), np.concatenate(even_list), cuts)


def _visit_groups(flat: np.ndarray, sample: np.ndarray, again: np.ndarray, cuts: np.ndarray):
    """Group swept cell visits so visits from one stroke chunk pool together while a visit straddling a join
    normalizes both halves together, independently of later visits to that cell."""
    visits = np.flatnonzero(again)
    ends = np.concatenate((visits[1:] - 1, [len(flat) - 1]))
    first_chunk = np.searchsorted(cuts, sample[visits], side="right")
    last_chunk = np.searchsorted(cuts, sample[ends], side="right")
    new_group = (np.diff(flat[visits]) != 0) | (np.diff(first_chunk) != 0) | (np.diff(last_chunk) != 0)
    starts = visits[np.concatenate(([True], new_group))]
    at = np.repeat(np.arange(len(starts)), np.diff(np.concatenate((starts, [len(flat)]))))
    return flat[starts], at


def _covered(program: dict, motion: dict, doses: dict):
    """(the flat index of each cell a mark covered, ascending, its pokes, its steady passes, the grid's lower-left
    corner (x, y), its cell, nx, ny), or None without a stroke: grid's cells."""
    groups = _continuous(program, motion, doses)
    if not groups:
        return None
    origin, cell, nx, ny = passes._bounds([(pts, width) for width, parts in groups for pts, _ in parts])
    added = []   # (cells, pokes, steady passes) in the order a dense grid would take them
    for width, parts in groups:
        added.extend(_dwells(parts, width, origin, cell, nx))
        points, s, laid, even, cuts = _sample_contact(parts, cell)
        flat, sample, again = passes._sweep(points, s, width, origin, cell, nx)
        touched, at = _visit_groups(flat, sample, again, cuts)
        n = len(touched)
        times = np.bincount(at[again], minlength=n)
        moving = np.bincount(at, laid[sample], minlength=n)
        relative = moving / np.maximum(np.bincount(at, even[sample], minlength=n), 1e-12)
        added.append((touched, moving, times * relative))
    # bincount sums each cell's weights in their order from zero, as adding them to a zeroed grid in turn does
    index, pokes, steady = (np.concatenate(part) for part in zip(*added, strict=True))
    flat, at = np.unique(index, return_inverse=True)
    return (flat, np.bincount(at, pokes, len(flat)), np.round(np.bincount(at, steady, len(flat)), 2),
            origin, cell, nx, ny)


def grid(program: dict, motion: dict, doses: dict | None = None):
    """(pokes [row y, column x], steady passes [row y, column x], the grid's lower-left corner (x, y), its cell), or
    None without a stroke. Each stroke is walked at its counted width (passes.marks) on cells a sixth of the
    narrowest. A cell takes the pokes laid while a disc that wide about the pen covered its centre, and the dwells
    at a stroke's ends with its first and last position. The second grid is the same in steady passes: the times
    the stroke passed the cell (tatbot_ink.passes' rule: again once it comes back after going more than its width
    along the line) times how its pokes there compare with the steady dose over the same line, and each dwell over
    the pokes a steady pass lays across the mark."""
    covered = _covered(program, motion, strokes(program, motion) if doses is None else doses)
    if covered is None:
        return None
    flat, pokes, steady, origin, cell, nx, ny = covered
    dense = np.zeros((2, nx * ny))
    dense[0, flat], dense[1, flat] = pokes, steady
    return dense[0].reshape(ny, nx), dense[1].reshape(ny, nx), origin, cell


def cells(covered) -> dict:
    """The most and the 95th percentile of pokes an inked cell takes and of the steady passes that is, the mm2 at or
    over passes.AT_LEAST steady passes, and the hotspots, of _covered's cells (every other takes none: the grid's
    margin always has some)."""
    if covered is None:
        return {"cell_mm": None, "inked_mm2": 0.0, "max_pokes": 0.0, "p95_pokes": 0.0, "max_passes": 0.0,
                "p95_passes": 0.0, "mm2_at_least": {str(n): 0.0 for n in passes.AT_LEAST}, "hotspots": []}
    flat, pokes, steady, origin, cell, nx, _ = covered
    inked, area = pokes > 0, cell * cell * 1e6
    rows, cols = np.divmod(flat, nx)
    hotspots = [{"at_mm": spot, "pokes": round(float(pokes[i]), 1), "passes": round(value, 1)}
                for i, spot, value in passes._hotspots(rows, cols, steady, origin, cell)]
    has_ink = bool(inked.any())
    return {"cell_mm": round(cell * 1000, 4), "inked_mm2": round(float(inked.sum() * area), 2),
            "max_pokes": round(float(pokes.max(initial=0.0)), 1),
            "p95_pokes": round(float(np.percentile(pokes[inked], 95)), 1) if has_ink else 0.0,
            "max_passes": round(float(steady.max(initial=0.0)), 1),
            "p95_passes": round(float(np.percentile(steady[inked], 95)), 1) if has_ink else 0.0,
            "mm2_at_least": {str(n): round(float((steady >= n).sum() * area), 2) for n in passes.AT_LEAST},
            "hotspots": hotspots}


def summary(program: dict, motion: dict, doses: dict | None = None, *, raster: bool = True) -> dict:
    """stats.dose: the machine's rate and the ends it was counted with, the steady dose, every stroke's start,
    middle, end and corner peak (pokes per mm), its share of line over twice the steady dose and the pokes on the
    spot where it comes down and lifts, their spread over the program, and the cells (cells; None without
    `raster`, the costly part)."""
    doses = strokes(program, motion) if doses is None else doses
    rows = {op_id: d.summary() for op_id, d in doses.items()}
    line_mm = sum(d.length_m for d in doses.values()) * 1000.0
    rate = stroke_dose.rate_hz(motion)
    steady = rate / (_cruise(program, motion) * 1000.0)
    total = sum(d.total for d in doses.values())
    over_mm = sum(row["over_mm"] for row in rows.values())
    doubled = [d for d in doses.values() if d.length_m > 1e-6 and d.total > 2.0 * steady * d.length_m * 1000.0]
    return {
        "model": stroke_dose.MODEL, "rate_hz": rate, "ends": motion["draw"].get("ends", STOP),
        "ends_drawn": {kind: sum((d.start == kind) + (d.end == kind) for d in doses.values())
                       for kind in sorted({d.start for d in doses.values()} | {d.end for d in doses.values()})},
        "steady_per_mm": round(steady, 2), "pokes": round(total), "mean_per_mm": round(total / line_mm, 1) if line_mm else None,
        "over_2x": {"mm": round(over_mm, 1),
                    "share": round(over_mm / line_mm, 3) if line_mm else None,
                    "strokes_end_to_end": len(doubled)},
        "start_per_mm": _spread(row["start_per_mm"] for row in rows.values()),
        "middle_per_mm": _spread(row["middle_per_mm"] for row in rows.values()),
        "end_per_mm": _spread(row["end_per_mm"] for row in rows.values()),
        "corner_peak_per_mm": {**_spread(row["corner_peak_per_mm"] for row in rows.values()),
                               "strokes": sum(row["corner_peak_per_mm"] is not None for row in rows.values())},
        "touchdown_pokes": round(max((d.touchdown for d in doses.values()), default=0.0), 1),
        "liftoff_pokes": round(max((d.liftoff for d in doses.values()), default=0.0), 1),
        "cells": cells(_covered(program, motion, doses)) if raster else None,
        # per stroke: start, middle, end, corner peak (pokes per mm; null: a dot, no slowed corner), share over 2x,
        # and the pokes on the spot where it comes down and where it lifts (0: that end flies or is joined)
        "strokes": {op_id: [row["start_per_mm"], row["middle_per_mm"], row["end_per_mm"], row["corner_peak_per_mm"],
                            row["over_share"], row["touchdown_pokes"], row["liftoff_pokes"]]
                    for op_id, row in rows.items()},
    }


def headline(dose: dict) -> str:
    """stats.dose in a line, for a preview's title and a log."""
    def times(key):
        value = dose[key]["median"]
        return "-" if value is None else f"{value / dose['steady_per_mm']:.1f}x"

    corner = dose["corner_peak_per_mm"]
    return (f"dose at {dose['rate_hz']:g} Hz, ends {dose['ends']}: {dose['steady_per_mm']:.1f} pokes/mm steady, starts "
            f"{times('start_per_mm')}, ends {times('end_per_mm')}"
            + (f", corners to {corner['max'] / dose['steady_per_mm']:.1f}x" if corner["max"] is not None else "")
            + f", {dose['touchdown_pokes']:.0f} + {dose['liftoff_pokes']:.0f} pokes on the spot at each stroke's ends, "
            f"{(dose['over_2x']['share'] or 0.0) * 100:.0f}% of the line over 2x; a spot takes up to "
            f"{dose['cells']['max_pokes']:.0f} pokes ({dose['cells']['max_passes']:.1f} steady passes)")


def _non_decreasing(values) -> np.ndarray:
    """The least-squares non-decreasing fit of `values` (pool adjacent violators): scipy.optimize.isotonic_regression,
    which the arm node's SciPy (1.11) does not have yet."""
    levels, sizes = [], []
    for value in values:
        levels.append(value)
        sizes.append(1)
        while len(levels) > 1 and levels[-2] > levels[-1]:
            size = sizes[-2] + sizes[-1]
            levels[-2] = (levels[-2] * sizes[-2] + levels[-1] * sizes[-1]) / size
            sizes[-2] = size
            levels.pop()
            sizes.pop()
    return np.repeat(levels, sizes)


def along(line, samples, arcs) -> np.ndarray:
    """Project measured samples onto the stroke polyline `line` in the same frame. Each arc is the commanded arc
    (`arcs`), moved by the sample's offset from the commanded point along the line's direction there. The measured
    tip is a fraction of a millimetre off its command, so it is read on the pass the pen is on even where the stroke
    comes back beside itself a needle's width away; within that fraction of a corner the offset is read along the
    segment the command is on."""
    line, arcs = np.asarray(line, float), np.asarray(arcs, float)
    samples = np.asarray(samples, float).reshape(-1, 2)
    if arcs.shape != (len(samples),):
        raise ValueError("expected one arc per sample")
    knots = arc_lengths(line)
    keep = np.r_[True, np.diff(knots) > 0]   # two vertices a rounding apart share an arc, and have no direction
    line, knots = line[keep], knots[keep]
    if len(line) < 2:
        return arcs.copy()
    k = np.clip(np.searchsorted(knots, arcs, side="right") - 1, 0, len(line) - 2)
    direction = (line[k + 1] - line[k]) / (knots[k + 1] - knots[k])[:, None]
    commanded = line[k] + direction * (arcs - knots[k])[:, None]
    return arcs + ((samples - commanded) * direction).sum(axis=1)


def _timed(meta: stroke_dose.StrokeDose, goals: list[dict], arcs) -> stroke_dose.StrokeDose:
    """`meta` (its rate, line, dwells and ends) with the pokes laid in DRAWN_BIN_M bins of its line while the arcs
    `arcs(goal)` gives at each goal's sample times passed them, summed over every goal that drew on it (a resumed
    stroke pokes again what its re-approach covers), what it rests on its last point in its last bin. A dot's
    pen-down hold is its samples' time, on its spot."""
    hz = meta.rate_hz
    held = sum(float(goal["t"][-1] - goal["t"][0]) for goal in goals if len(goal["t"]))
    if meta.length_m <= 1e-6:
        return replace(meta, touchdown=meta.touchdown + hz * held, drawing_s=held)
    edges = np.linspace(0.0, meta.length_m, int(np.ceil(meta.length_m / DRAWN_BIN_M - 1e-9)) + 1)
    pokes = np.zeros(len(edges) - 1)
    for goal in goals:
        if len(goal["t"]) < 2:
            continue
        s, t = _non_decreasing(np.clip(arcs(goal), 0.0, meta.length_m)), np.asarray(goal["t"], float)
        reached = np.interp(edges, s + 1e-15 * np.arange(len(s)), t)
        reached[-1] = t[-1]
        pokes += np.diff(reached) * hz
    return replace(meta, edges_m=edges, pokes=pokes, drawing_s=held)


def _measured_arcs(line):
    """Read each goal's measured page samples on the design line, then smooth the measured tip's steps."""
    def arcs(goal):
        samples = goal["line"]
        if "print_from_page" in goal or "correction_m" in goal:
            samples = mapped(sent_print_from_page(goal), samples)
        s = along(line, samples, goal["arc"])
        if len(s) <= passes.SMOOTH:
            return s
        return np.convolve(np.pad(s, passes.SMOOTH // 2, mode="edge"), np.ones(passes.SMOOTH) / passes.SMOOTH, "valid")
    return arcs


def _compiled(program: dict, motion: dict, op_ids) -> dict:
    """{stroke op id: a StrokeDose with no pokes yet}: its rate, line, steady speed, dwells, ends and corners as the
    program was prepared (stats.dose's stroke rows, when its ends and rate match `motion`), else as strokes() plans
    it (a program prepared without them, or run with different ends or machine rate)."""
    compiled = (program.get("stats") or {}).get("dose") or {}
    hz, hold = stroke_dose.rate_hz(motion), 2.0 * float(motion["draw"]["min_ease_s"])
    same = compiled.get("ends") == motion["draw"].get("ends", STOP) and compiled.get("rate_hz") == hz
    rows = (compiled.get("strokes") or {}) if same else {}
    ops, plan = program["ops"], None
    if any(op_id not in rows for op_id in op_ids):
        plan = strokes(program, motion)
    cruise = _cruise(program, motion)
    out = {}
    for index, op in enumerate(ops):
        if op["id"] not in op_ids:
            continue
        if op["id"] not in rows:
            d = plan[op["id"]]
            out[op["id"]] = replace(d, edges_m=np.zeros(1), pokes=np.zeros(0),
                                    touchdown=d.touchdown - (hz * d.drawing_s if d.length_m <= 1e-6 else 0.0))
            continue
        joined, joined_after = bool(op.get("continues")), _joined_after(ops, index)
        start, _, _, corner, _, touchdown, liftoff = rows[op["id"]]
        length = float(arc_lengths(_line(op, motion))[-1])
        down = 0.0 if joined else max(0.0, touchdown - (hz * hold if start is None else 0.0))
        out[op["id"]] = stroke_dose.StrokeDose(
            hz, cruise, length, np.zeros(1), np.zeros(0),
            down, 0.0 if joined_after else liftoff,   # a dot's: its descent and settle alone
            stroke_dose.JOIN if joined else STOP if down or start is None else FLY,
            stroke_dose.JOIN if joined_after else STOP if liftoff or start is None else FLY,
            int(corner is not None), 0.0)
    return out


def drawn(program: dict, motion: dict, goals: dict) -> dict | None:
    """A run's dose.json: for each stroke it finished, its dose as `sent` (the arc each goal commanded when its pen-
    down samples were taken) and as `drawn` (the measured tip's arc then), both in DRAWN_BIN_M bins and as summary()
    gives each, so their pokes per millimetre compare; and how many strokes were `finished` and how many drawn on
    and left `unfinished`. The pen-down samples see neither the dwells where the pen comes down and lifts nor a
    flying end's glide through the band: the dwells are the program's (stats.dose) when its ends and rate match the
    run's, else replanned with strokes(); the glide is not counted. A drawn corner peak is read in the bin of the
    sent one: the measured tip's steps would read any bin's high tail as one. Only the drawn dose has cells: the sent
    one's are the program's. Its ends are the run's: the program's draw_ends, else `motion`'s. `goals`: {op id:
    timed_from_rows' goals}. None when no goal recorded when its samples were taken."""
    motion = {**motion, "draw": {**motion["draw"], "ends": program.get("draw_ends") or motion["draw"].get("ends", STOP)}}
    lines = {op["id"]: op for op in program["ops"] if op["op"] == "stroke"}
    timed = {op_id: _dose_goals(lines[op_id], motion, rows) for op_id, rows in goals.items() if op_id in lines}
    if not timed:
        return None
    finished = [op_id for op_id in lines if any(goal["done"] for goal in timed.get(op_id, ()))]
    meta = _compiled(program, motion, set(finished))
    sent = {op_id: _timed(meta[op_id], timed[op_id], lambda goal: np.asarray(goal["arc"], float)) for op_id in finished}
    measured = {op_id: replace(_timed(meta[op_id], timed[op_id], _measured_arcs(_line(lines[op_id], motion))),
                               peak_m=sent[op_id].densest_m()) for op_id in finished}
    return {"model": DRAWN_MODEL, "rate_hz": stroke_dose.rate_hz(motion), "bin_mm": DRAWN_BIN_M * 1000.0,
            "finished": len(finished), "unfinished": len(timed) - len(finished),
            "sent": summary(program, motion, sent, raster=False) if finished else None,
            "drawn": summary(program, motion, measured) if finished else None}


def drawn_headline(record: dict) -> str:
    """dose.json in a line, for the run's log: sent against drawn medians, pokes per millimetre."""
    if record["sent"] is None:
        return f"dose drawn: no stroke finished ({record['unfinished']} drawn on)"

    def pair(key):
        sent, drawn_ = record["sent"][key]["median"], record["drawn"][key]["median"]
        return "-" if sent is None or drawn_ is None else f"{sent:.1f} -> {drawn_:.1f}"

    share = {name: (record[name]["over_2x"]["share"] or 0.0) * 100 for name in ("sent", "drawn")}
    return (f"dose drawn at {record['rate_hz']:g} Hz over {record['finished']} finished strokes, sent -> drawn "
            f"median pokes/mm in {record['bin_mm']:g} mm bins: middles {pair('middle_per_mm')}, starts "
            f"{pair('start_per_mm')}, ends {pair('end_per_mm')}, corner peaks {pair('corner_peak_per_mm')}; line "
            f"over 2x {share['sent']:.0f}% -> {share['drawn']:.0f}%")
