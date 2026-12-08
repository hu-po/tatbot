"""The pass and dose summaries read only the cells a line covered. They must give, number for number, what reading
the whole dense grid gives: these tests rebuild that dense reading and compare."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
from tatbot_ink import dose, passes
from tatbot_motion import load_motion
from tatbot_motion.timelaw import arc_lengths

W = 0.0003


@pytest.fixture(scope="module")
def motion():
    return load_motion()


def _dense_hotspots(score, origin, cell, offset=0.5):
    rows, cols = np.nonzero(score > 1.0)
    order = np.argsort(-score[rows, cols], kind="stable")
    rows, cols = rows[order], cols[order]
    at = (np.c_[cols, rows] + offset) * cell + origin
    hotspots = []
    while len(rows) and len(hotspots) < passes.HOTSPOTS:
        r, c = int(rows[0]), int(cols[0])
        hotspots.append((r, c, [round(float(v) * 1000, 1) + 0.0 for v in at[0]], float(score[r, c])))
        keep = np.linalg.norm(at - at[0], axis=1) >= passes.HOTSPOT_APART_M
        rows, cols, at = rows[keep], cols[keep], at[keep]
    return hotspots


def _dense_passes_grid(lines):
    lines = [(np.asarray(points, float).reshape(-1, 2), float(width)) for points, width in lines if len(points)]
    if not lines:
        return None
    origin, cell, nx, ny = passes._bounds(lines)
    counts = np.zeros(nx * ny, np.int32)
    for points, width in lines:
        points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 0]]
        arc = arc_lengths(points)
        s = np.linspace(0.0, arc[-1], int(np.ceil(arc[-1] / cell)) + 2)
        flat, _, again = passes._sweep(points, arc, s, width, origin, cell, nx)
        np.add.at(counts, flat[again], 1)
    return counts.reshape(ny, nx), origin, cell


def _dense_passes_summary(lines):
    raster = _dense_passes_grid(lines)
    if raster is None:
        return passes.summary([])
    counts, origin, cell = raster
    inked, area = counts[counts > 0], cell * cell * 1e6
    k = max(1, round(passes.HOTSPOT_M / cell))
    h, w = (min(k, size) for size in counts.shape)
    total = np.pad(counts, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    mean = (total[h:, w:] - total[:-h, w:] - total[h:, :-w] + total[:-h, :-w]) / (k * k)
    hotspots = [{"at_mm": spot, "mean_passes": round(value, 2)}
                for _, _, spot, value in _dense_hotspots(mean, origin, cell, (w / 2, h / 2))]
    return {"cell_mm": round(cell * 1000, 4), "inked_mm2": round(inked.size * area, 2), "max": int(inked.max()),
            "p95": int(np.percentile(inked, 95)),
            "mm2_at_least": {str(n): round(float((inked >= n).sum() * area), 2) for n in passes.AT_LEAST},
            "hotspots": hotspots}


def _dense_dose_grid(program, motion, doses):
    groups = dose._continuous(program, motion, doses)
    if not groups:
        return None
    origin, cell, nx, ny = passes._bounds([(pts, width) for width, parts in groups for pts, _ in parts])
    pokes, steady = np.zeros(nx * ny), np.zeros(nx * ny)
    for width, parts in groups:
        for touched, dwell, dwell_passes in dose._dwells(parts, width, origin, cell, nx):
            np.add.at(pokes, touched, dwell)
            np.add.at(steady, touched, dwell_passes)
        points, s, laid, even, cuts = dose._sample_contact(parts, cell)
        flat, sample, again = passes._sweep(points, arc_lengths(points), s, width, origin, cell, nx)
        touched, at = dose._visit_groups(flat, sample, again, cuts)
        n = len(touched)
        times = np.bincount(at[again], minlength=n)
        moving = np.bincount(at, laid[sample], minlength=n)
        np.add.at(pokes, touched, moving)
        relative = moving / np.maximum(np.bincount(at, even[sample], minlength=n), 1e-12)
        np.add.at(steady, touched, times * relative)
    return pokes.reshape(ny, nx), np.round(steady, 2).reshape(ny, nx), origin, cell


def _dense_cells(raster):
    if raster is None:
        return dose.cells(None)
    pokes, steady, origin, cell = raster
    inked, area = pokes > 0, cell * cell * 1e6
    hotspots = [{"at_mm": spot, "pokes": round(float(pokes[r, c]), 1), "passes": round(value, 1)}
                for r, c, spot, value in _dense_hotspots(steady, origin, cell)]
    has_ink = bool(inked.any())
    return {"cell_mm": round(cell * 1000, 4), "inked_mm2": round(float(inked.sum() * area), 2),
            "max_pokes": round(float(pokes.max()), 1),
            "p95_pokes": round(float(np.percentile(pokes[inked], 95)), 1) if has_ink else 0.0,
            "max_passes": round(float(steady.max()), 1),
            "p95_passes": round(float(np.percentile(steady[inked], 95)), 1) if has_ink else 0.0,
            "mm2_at_least": {str(n): round(float((steady >= n).sum() * area), 2) for n in passes.AT_LEAST},
            "hotspots": hotspots}


def _same(a, b):
    """Equal to the bit: the same JSON text, and dense arrays of the same dtype, shape and bytes."""
    if isinstance(a, tuple):
        assert len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
        return True
    if isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
        return True
    assert json.dumps(a) == json.dumps(b)
    return True


def _arc(centre, radius, start, stop, n):
    t = np.linspace(start, stop, n)
    return (np.asarray(centre) + radius * np.c_[np.cos(t), np.sin(t)]).tolist()


def _random_lines(seed):
    rng = np.random.default_rng(seed)
    lines = []
    for _ in range(int(rng.integers(1, 30))):
        n = int(rng.integers(1, 10))
        width = float(rng.choice([W, 0.0005, 0.0008]))
        start = rng.uniform(-0.01, 0.01, 2) * rng.choice([0.05, 1.0])
        lines.append(((start + np.cumsum(rng.normal(0, rng.choice([0.0002, 0.002]), (n, 2)), axis=0)).tolist(), width))
    return lines * int(rng.integers(1, 4))


LINES = {
    "empty": [],
    "an empty line": [([], W)],
    "a single point": [([[0.001, 0.002]], W)],
    "a repeated point": [([[0.001, 0.002], [0.001, 0.002]], W)],
    "a stipple": [([[x, y]], W) for x in np.arange(0.0, 0.004, 0.0004) for y in np.arange(0.0, 0.002, 0.0005)],
    "a stipple of short dots": [([[x, 0.0], [x + 0.0002, 0.0]], W) for x in np.arange(0.0, 0.003, 0.0001)] * 2,
    "a retrace": [([[0, 0], [0.01, 0], [0, 0]], W)],
    "three passes": [([[0, 0], [0.01, 0]], W)] * 3,
    "a crossing": [([[0, 0], [0.01, 0]], W), ([[0.005, -0.005], [0.005, 0.005]], W)],
    "overlapping hatches": [([[0, y], [0.004, y]], W) for y in np.arange(0, 0.001, 0.0001)] * 2
    + [([[0.008, 0], [0.012, 0]], W)] * 9,
    "curves": [(_arc([0, 0], r, 0, 5, 40), W) for r in (0.002, 0.0022, 0.0024)] * 2,
    "a closed circle twice": [(_arc([0.003, -0.002], 0.0015, 0, 2 * np.pi, 60) * 2, W)],
    "mixed widths": [([[0, 0], [0.01, 0]], W), ([[0, 0.0001], [0.01, 0.0001]], 0.0008)] * 3,
    "smaller than a hotspot square": [([[0, 0], [0.0003, 0]], W)] * 8,
    "a short line on the axes": [([[-0.002, -1e-5], [0.002, -1e-5]], W)] * 4,
    "far apart dense spots": [([[0, 0], [0.003, 0]], W)] * 6 + [([[0.05, 0.03], [0.053, 0.03]], W)] * 6,
} | {f"random {seed}": _random_lines(seed) for seed in range(12)}


@pytest.mark.parametrize("lines", LINES.values(), ids=LINES.keys())
def test_passes_read_from_the_covered_cells_match_the_dense_grid(lines):
    assert _same(passes.summary(lines), _dense_passes_summary(lines))
    dense = _dense_passes_grid(lines)
    assert passes.grid(lines) is None if dense is None else _same(passes.grid(lines), dense)


def test_the_parity_cases_find_hotspots():
    assert passes.summary(LINES["overlapping hatches"])["hotspots"]
    assert {round(h["at_mm"][0], -1) for h in passes.summary(LINES["far apart dense spots"])["hotspots"]} == {0, 50}
    assert passes.summary(LINES["smaller than a hotspot square"])["hotspots"]
    assert any(0.0 in h["at_mm"] for h in passes.summary(LINES["a short line on the axes"])["hotspots"])


def _program(strokes, continues=(), closed=()):
    ops = [{"op": "stroke", "id": f"s{k:04d}", "resource_id": "ink", "closed": k in closed, "continues": k in continues,
            "generation_width_m": W, "points_m": points} for k, points in enumerate(strokes)]
    return {"draw_speed_m_s": 0.0035, "page": {"kind": "stencil", "size_m": [0.1, 0.1], "clear_m": [0.1, 0.1]},
            "resources": [{"id": "ink", "pen_mode": "ride", "tool": {"id": "tool", "line_width_m": None}}], "ops": ops}


def _random_program(seed):
    rng = np.random.default_rng(seed)
    strokes, continues = [], set()
    for k in range(int(rng.integers(1, 8))):
        start = np.array(strokes[-1][-1]) if strokes and rng.random() < 0.3 else rng.uniform(-0.01, 0.01, 2)
        if strokes and np.array_equal(start, strokes[-1][-1]):
            continues.add(k)
        strokes.append(np.vstack([start, start + np.cumsum(rng.normal(0, 0.003, (int(rng.integers(1, 6)), 2)),
                                                           axis=0)]).tolist())
    return _program(strokes * (2 if seed % 3 == 0 else 1), continues=continues)


PROGRAMS = {
    "no stroke": _program([]),
    "a dot": _program([[[0.0, 0.0], [0.0, 0.0]]]),
    "a stipple": _program([[[x, 0.0], [x, 0.0]] for x in np.arange(0.0, 0.004, 0.0005)]),
    "three passes": _program([[[0.0, 0.0], [0.03, 0.0]]] * 3),
    "continuing chunks": _program([[[0.0, 0.0], [0.03, 0.0]], [[0.03, 0.0], [0.06, 0.0]]], continues={1}),
    "a return in another chunk": _program([[[0, 0], [0.002, 0]],
                                           [[0.002, 0], [0.01, 0], [0.01, 0.002], [0.005, 0.00019], [0, 0.00019]]],
                                          continues={1}),
    "a closed curve": _program([_arc([0.0, 0.0], 0.004, 0, 2 * np.pi, 50)], closed={0}),
    "crossing curves": _program([_arc([0.0, 0.0], 0.004, 0, 4, 30), [[-0.005, 0.001], [0.005, 0.001]]] * 2),
} | {f"random {seed}": _random_program(seed) for seed in range(6)}


@pytest.mark.parametrize("ends", ["stop", "fly"])
@pytest.mark.parametrize("program", PROGRAMS.values(), ids=PROGRAMS.keys())
def test_dose_read_from_the_covered_cells_matches_the_dense_grid(motion, program, ends):
    motion = {**motion, "draw": {**motion["draw"], "ends": ends}}
    doses = dose.strokes(program, motion)
    dense = _dense_dose_grid(program, motion, doses)
    assert _same(dose.summary(program, motion, doses)["cells"], _dense_cells(dense))
    assert dose.grid(program, motion, doses) is None if dense is None else _same(dose.grid(program, motion, doses), dense)


def test_dwells_alone_and_no_pokes_at_all_match_the_dense_grid(motion):
    program = PROGRAMS["crossing curves"]
    doses = dose.strokes(program, motion)
    for changed in ({k: replace(d, pokes=np.zeros_like(d.pokes)) for k, d in doses.items()},
                    {k: replace(d, pokes=np.zeros_like(d.pokes), touchdown=0.0, liftoff=0.0) for k, d in doses.items()}):
        assert _same(dose.cells(dose._covered(program, motion, changed)), _dense_cells(_dense_dose_grid(program, motion, changed)))
