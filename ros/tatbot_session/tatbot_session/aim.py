"""The tilt an ultrasound probe sees the most at, read from one look round with its lens.

A `probe_fan` op with `find_band_mm` rolls the lens through `rock_deg` and tilts it sideways through `fan_deg` while the
probe node sends each picture's echo by depth (`echoes`: picture time, the depths each line hears from as bits,
`band_mm`). `best_tilt` pairs the two by time and takes the tilt whose pictures show something in the band on the most
lines. Not the brightest: past the best angle fewer lines return more, and over seven rolls of one calf the brightest
angle wandered 15-19 deg where the most lines stood at 12-13 every time (2026-12-23). Both ways are looked: with the
lens along a calf no roll from -20 to 20 deg showed its far wall and 14-17 deg sideways did (2026-12-25). A later op
with `aim_from` taps there. It picks a tilt the program already stood at, never one between the two sweeps or past
their ends. Pure numpy, no ROS.
"""
from __future__ import annotations

import math

import numpy as np
from tatbot_motion import plan

ROCK_LIMIT_DEG, FAN_LIMIT_DEG = 30.0, 45.0    # tatbot_contracts.ros_program's bounds on rock_deg and fan_deg
STEP_DEG = 0.5
WIDTH_DEG = 2.5          # each angle's count is a mean over its neighbours, weighted by a Gaussian this wide
MIN_WEIGHT = 2.0         # ... of about this many pictures at least
MIN_LINES = 8.0          # fewer lines than this at the best angle and nothing came back
MIN_CONFIDENCE = 0.08    # minimum depth-weighted Karamalis confidence for band-free ("auto") aiming
EDGE_DEG = 1.5           # a best this near the end of the range may lie past it


def tilt_deg(level: np.ndarray, rotation: np.ndarray) -> tuple[float, float]:
    """(rock, fan) of `rotation` from `level` in degrees: rolled about the lens's y, then tilted about its x, as
    plan_probe_fan turns it."""
    turn = np.asarray(level, float).T @ np.asarray(rotation, float)
    return (math.degrees(math.atan2(-turn[2, 0], turn[0, 0])), math.degrees(math.atan2(-turn[1, 2], turn[1, 1])))


def tilts(ticks, traj, rotation) -> list[tuple[float, float, float]]:
    """[(time, rock, fan)] in degrees of the ticks [(time, knot)] on the skin, each from its own station's first knot,
    where the lens stands level. `rotation(q)` is the tip's at joints `q`."""
    level: dict[float, np.ndarray] = {}
    drawn = np.asarray(traj.phase) == plan.PHASE_DRAW
    for k in np.flatnonzero(drawn):
        station = float(traj.arc_m[k])
        if station not in level:
            level[station] = rotation(traj.q[k])
    return [(t, *tilt_deg(level[float(traj.arc_m[i])], rotation(traj.q[i]))) for t, i in ticks if drawn[i]]


def lines_in(heard, band_mm: float, find_band_mm) -> int:
    """How many lines hear from between the two depths of `find_band_mm`: the bands whose middle lies there."""
    lo, hi = find_band_mm
    wanted = sum(1 << k for k in range(int(hi / band_mm) + 1) if lo <= (k + 0.5) * band_mm <= hi)
    return sum(1 for line in heard if line & wanted)


def _confidence_score(entry) -> float | None:
    """Depth-weighted confidence scalar from a 4-tuple profile entry `(t, heard, band_mm, conf)`."""
    if len(entry) < 4 or not isinstance(entry[3], dict):
        return None
    val = entry[3].get("depth_score")
    return None if val is None else float(val)


def _smooth(seen: np.ndarray, values: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The pictures' `values` at the tilts `at`, each a mean over those `seen` near it; 0 where too few were."""
    weight = np.exp(-0.5 * (((at[:, None] - seen[None]) / WIDTH_DEG) ** 2).sum(axis=2))
    total = weight.sum(axis=1)
    return np.where(total >= MIN_WEIGHT, weight @ values / np.maximum(total, 1e-9), 0.0)


def _pair_tilts(tilts, echoes, gap_s: float):
    """(each picture's (rock, fan), those pictures, the tilts stood at every STEP_DEG), or None."""
    if not len(tilts) or not len(echoes):
        return None
    rows = np.asarray(tilts, float)
    at, tilt = rows[:, 0], rows[:, 1:]
    when = np.array([e[0] for e in echoes], float)
    near = np.array([np.abs(at - t).min() <= gap_s for t in when])
    if not near.any():
        return None
    kept = [e for e, ok in zip(echoes, near, strict=True) if ok]
    seen = np.column_stack([np.interp(when[near], at, tilt[:, k]) for k in (0, 1)])
    return seen, kept, np.unique(np.trunc(tilt / STEP_DEG) * STEP_DEG + 0.0, axis=0)


def _pick(seen: np.ndarray, values: np.ndarray, stood: np.ndarray, digits: int | None):
    """(the curve's rows [rock, fan, value], the best's index, whether it stands at the end of a sweep, the value there,
    the value standing level)."""
    curve = _smooth(seen, values, stood)
    k, ends = int(curve.argmax()), (stood.min(axis=0), stood.max(axis=0))
    swept = ends[1] - ends[0] > 2 * EDGE_DEG
    edge = bool((swept & (np.minimum(stood[k] - ends[0], ends[1] - stood[k]) < EDGE_DEG)).any())
    rows = [[float(r), float(f), round(float(v), digits)] for (r, f), v in zip(stood, curve, strict=True)
            if not np.any(np.remainder([r, f], WIDTH_DEG))]
    return rows, k, edge, float(curve[k]), float(_smooth(seen, values, np.zeros((1, 2)))[0])


def _none(why: str, **out) -> dict:
    return {"rock_deg": None, "fan_deg": None, "why": why, "curve": [], **out}


def _best_confidence(seen, kept, stood) -> dict:
    """Band-free tilt selection from Karamalis `depth_score` published inside profile records."""
    scored = [(*s, c) for s, e in zip(seen, kept, strict=True) if (c := _confidence_score(e)) is not None]
    if not scored:
        return _none("no confidence readings came with the roll", pictures=len(kept))
    table = np.asarray(scored, float)
    rows, k, edge, score, level = _pick(table[:, :2], table[:, 2], stood, 3)
    out = {"pictures": len(scored), "mode": "confidence", "curve": rows}
    if score < MIN_CONFIDENCE:
        return _none(f"confidence stayed below {MIN_CONFIDENCE:g} at every angle", **out)
    return {"rock_deg": float(stood[k, 0]), "fan_deg": float(stood[k, 1]), "why": "", "score": round(score, 3),
            "score_level": round(level, 3), "edge": edge, **out}


def best_tilt(tilts, echoes, find_band_mm, *, gap_s: float = 0.15) -> dict:
    """{"rock_deg", "fan_deg": the best tilt or None, "why", ...} from the look round's `tilts` [(time, rock, fan)] and
    `echoes` [(time, heard, band_mm[, confidence])]. When `find_band_mm == "auto"`, uses Karamalis confidence instead of
    a fixed depth band. A picture more than `gap_s` from a tilt sample is left out."""
    paired = _pair_tilts(tilts, echoes, gap_s)
    if paired is None:
        return _none("no pictures came with the roll")
    seen, kept, stood = paired
    if find_band_mm == "auto":
        return _best_confidence(seen, kept, stood)
    lines = np.array([lines_in(e[1], e[2], find_band_mm) for e in kept], float)
    rows, k, edge, most, level = _pick(seen, lines, stood, None)
    out = {"pictures": len(kept), "curve": rows}
    if most < MIN_LINES:
        return _none(f"no echo {find_band_mm[0]:g}-{find_band_mm[1]:g} mm deep at any angle", **out)
    return {"rock_deg": float(stood[k, 0]), "fan_deg": float(stood[k, 1]), "why": "", "lines": round(most),
            "lines_level": round(level), "edge": edge, **out}


def words(rock: float, fan: float) -> str:
    """A tilt in words: "+12.0 deg", "-14.0 deg sideways"."""
    said = [f"{rock:+.1f} deg"] if rock or not fan else []
    return " and ".join(said + ([f"{fan:+.1f} deg sideways"] if fan else []))


EASED = (0.75, 0.5, 0.25, 0.0)   # how much of a tilt is kept, tried in turn
LOOK_EASED = (0.75, 0.5)         # and of a look round's sweep: narrower, it finds nothing worth aiming at


def easier(op: dict):
    """(words, op) for `op` tilted less and less, for an arm that cannot reach it as written: a look round for the
    best angle sweeps less, and a tap at a found angle stands nearer level. Any other op says its own tilts: as it is."""
    if op.get("find_band_mm") is not None:
        scales, said = LOOK_EASED, "looks round {:.0%} as far"
    elif op.get("aim_from") is not None:
        scales, said = EASED, "tilted {:.0%} as far as the angle found"
    else:
        return
    tilts = {key: op.get(key, was) for key, was in (("rock_deg", (0.0, 0.0)), ("fan_deg", (-20.0, 20.0)))}
    if not any(v for pair in tilts.values() for v in pair):
        return
    for scale in scales:
        yield said.format(scale), {**op, **{key: [v * scale for v in pair] for key, pair in tilts.items()}}


def aimed(op: dict, rock: float, fan: float) -> dict:
    """`op` with its tilts moved by a found one, inside the contract's bounds."""
    moved = {key: [min(limit, max(-limit, v + by)) for v in op.get(key, was)] for key, by, limit, was in (
        ("rock_deg", rock, ROCK_LIMIT_DEG, (0.0, 0.0)), ("fan_deg", fan, FAN_LIMIT_DEG, (-20.0, 20.0)))}
    return {**op, **moved}
