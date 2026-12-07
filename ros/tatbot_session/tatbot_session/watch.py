"""Overhead and wrist marker-watch predicates for stencil tracking.

Pure helpers extracted from ``tatbot_session.executor`` so the sheet-motion and
tilt-veto logic can be reasoned about and tested independently of the ROS loop.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from . import geometry


def tilt_veto_since(timed: list[tuple[float, tuple]], moved_rad: float) -> float:
    """Earliest timestamp a wrist-level reading must reach to veto an overhead tilt.

    A single spurious overhead tilt followed by a level wrist check and then two
    real rolled readings (at t_k, t_{k+1}) must not be vetoed by the earlier
    wrist reading: require the wrist check to be at or after the second-to-last
    tilted reading when at least two tilted readings exist.
    """
    tilted_ts = [
        t for t, m in timed
        if m[geometry.MOVE_SLOPE] is not None
        and geometry.tilt_rad(geometry.move_slope(m)) > moved_rad
    ]
    if len(tilted_ts) >= 2:
        return tilted_ts[-2]
    return tilted_ts[0] if tilted_ts else timed[0][0]


def _tilt_off(
    timed: list[tuple[float, tuple]],
    moved_rad: float,
    wrist_level: Callable[[float], bool],
) -> str | None:
    tilt = geometry.tilt_rad(geometry.median_slope([m for _, m in timed]))
    if tilt > moved_rad and not wrist_level(tilt_veto_since(timed, moved_rad)):
        return f"the print's markers read the sheet tilted {np.degrees(tilt):.1f} deg"
    return None


def seen_off(
    timed: list[tuple[float, tuple]],
    followed: np.ndarray,
    points,
    *,
    off_m: float,
    rise_m: float,
    moved_rad: float,
    wrist_level: Callable[[float], bool],
) -> str | None:
    """Return a human-readable reason if overhead marker readings show the sheet moved."""
    moves = [m for _, m in timed]
    if len(moves) < 3:
        return None
    move, rise, _ = geometry.median_move(moves)
    off = geometry.apart(move, followed, points)
    if off > off_m:
        return f"the print's markers read the sheet {off * 1e3:.1f} mm off the page"
    if abs(rise) > rise_m:
        return f"the print's markers read the sheet {rise * 1e3:+.1f} mm along its normal"
    # Keep the full-window stop even when the newest readings put the sheet back on the page.
    full = _tilt_off(timed, moved_rad, wrist_level)
    if full is not None:
        return full
    # A long level history can hide a late roll. Two-marker readings have no tilt measurement.
    recent = [(t, m) for t, m in timed if m[geometry.MOVE_SLOPE] is not None][-3:]
    if len(recent) < 3:
        return None
    return _tilt_off(recent, moved_rad, wrist_level)


def fresh_skin_moves(timed: list[tuple[float, tuple]], now: float, cutoff: Callable[[], float] | None) -> list:
    """Filter overhead marker readings to those dated on the current page."""
    if cutoff is None or not timed:
        return timed
    if timed[-1][0] > now:
        return []
    first = cutoff()
    return [(at, move) for at, move in timed if at >= first]


def overhead_vouches(
    timed: list[tuple[float, tuple]],
    followed: np.ndarray,
    points,
    *,
    stop_m: float,
    rise_m: float,
    moved_rad: float,
) -> bool:
    """True when the newest overhead marker reading keeps the sheet within bounds."""
    if not timed:
        return False
    move = timed[-1][1]
    return bool(
        geometry.apart(move[2], followed, points) <= stop_m
        and abs(move[3]) <= rise_m
        and geometry.tilt_rad(geometry.move_slope(move)) <= moved_rad
    )


def wrist_level(
    skin_level: tuple[float, float],
    now: float,
    since: float,
    *,
    level_s: float,
    moved_rad: float,
) -> tuple[bool, bool]:
    """Return ``(is_level, clock_rewound)`` for the latest wrist-camera level check."""
    at, tilt = skin_level
    age = now - at
    if age < 0:
        return False, True
    return (at >= since and age <= level_s and tilt <= moved_rad / 2), False


def tilt_step_rad(
    prev: tuple[float, tuple[float, float] | None],
    cur: tuple[float, tuple[float, float] | None],
) -> float:
    """Single-step change (rad) between consecutive moving-frame skin-tilt readings.

    Uses the angle between fitted plane normals ``(-cx, -cy, 1)`` when both
    readings carry slopes so sign-reversing and orthogonal tilts are caught
    without ``sec^2`` inflation on steep flanks; falls back to ``|Δtilt|`` when
    either reading is scalar-only.
    """
    prev_tilt, prev_slope = prev
    cur_tilt, cur_slope = cur
    if prev_slope is not None and cur_slope is not None:
        a = np.array([-prev_slope[0], -prev_slope[1], 1.0], float)
        b = np.array([-cur_slope[0], -cur_slope[1], 1.0], float)
        return float(np.arctan2(np.linalg.norm(np.cross(a, b)), float(np.dot(a, b))))
    return abs(float(cur_tilt) - float(prev_tilt))
