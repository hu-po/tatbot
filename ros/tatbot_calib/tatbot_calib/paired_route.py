"""Cross distance and inclination at two square-aligned headings. Reserve whole conditions."""

from __future__ import annotations

import math
import re

from tatbot_calib import approach_plan as ap
from tatbot_calib import halo, register


def quadrants(tag, home):
    """Use the square's edges for image margin. Prefer pairs bracketing rest."""
    edge = math.degrees(math.atan2(tag[1, 0], tag[0, 0]))
    first = round(edge / 15) * 15
    pairs = [(a, a - 90) for a in range(first, first + 360, 90)]
    for a, b in sorted(pairs, key=lambda p: abs(math.remainder(sum(p) / 2 - home, 360))):
        for x, y in ((a, b), (b, a)):
            yield int(math.remainder(x, 360)), int(math.remainder(x, 360)) + y - x


def schedule(first, last, *, split=False):
    """Unlabelled waypoints break up larger turns. Never use them as observations."""
    for yaw in (first, last):
        if yaw == last:
            direction = (last - first) // 90
            for tilt in ((0, 9, 0, -9, 0) if split else (0, 9, -9, 0)):
                yield first + direction * 15, 100, tilt, "heading" if tilt else None
            yield first + direction * 30, 100, 0, "heading"
        for tilt, group in ((0, "fit"), (12, "fit"), (0, None), (-12, "fit")):
            yield yaw, 100, tilt, group
        for tilt in (-12, 0, 12):
            yield yaw, 125, tilt, "fit"
        yield yaw, 125, 0, None
        for tilt, group in ((0, "distance"), (8, "distance"), (0, None), (-8, "distance"), (0, None)):
            yield yaw, 112, tilt, group


def opposite_tilts(rows):
    index = {(r["heading_deg"], r["height_mm"], r["tilt_deg"]): r for r in rows}
    for (heading, height, tilt), plus in index.items():
        minus = index.get((heading, height, -tilt))
        if tilt > 0 and minus is not None:
            yield plus, minus


def _steps(exp, start, pair, split):
    q = start
    for yaw, height, tilt, group in schedule(*pair, split=split):
        turn, past = math.radians(yaw), getattr(exp, "past", (0.0, 0.0))
        xyz = exp.tag[:3, 3] + [math.cos(turn) * past[0] - math.sin(turn) * past[1],
                                math.sin(turn) * past[0] + math.cos(turn) * past[1], height / 1000]
        pose = halo.tool_pose(xyz, math.radians(yaw), math.radians(tilt), math.radians(yaw + 90))
        q = ap.checked(exp.cal, q, pose)
        ap.check_pose(exp.cal.kin, q, pose)
        sample = {"group": group, "height_mm": height, "tilt_deg": tilt} if group else None
        yield ap.Step(pose, q, 0, heading_deg=yaw if group else None, sample=sample)


def _routes(tag, home):
    """Retain the original routes first. Small shared yaw offsets preserve the quarter turn."""
    pairs = list(quadrants(tag, home))
    for pair in pairs:
        yield pair, False
    # An unobserved upright pose breaks up the 18 degree inclination reversal.
    # Try both sides of the tag edge when an aligned approach has no checked branch.
    for a, b in pairs:
        for offset in (0, 10, -10):
            yield (a + offset, b + offset), True


def _takes(partner, pair) -> bool:
    """Whether the arm's other wrist camera can take these headings too, in either of a route's two ways."""
    exp, start = partner
    for split in (False, True):
        try:
            for _step in _steps(exp, start, pair, split):
                pass
            return True
        except (RuntimeError, ValueError):
            continue
    return False


def plan(exp, start, first=None, partner=None):
    """The first whole route the arm can take, trying the pair of headings `first` before the square's own. With a
    `partner`, (the other wrist camera's route, its start), one that camera can repeat goes first: two routes make no
    pair, and the ball's height is lost (2026-12-30, a palette 0.3 m from the arm's base). Without any route, the error
    names what stopped the one that got furthest, where that was something in the room."""
    asked = [] if first is None else [(tuple(first), False), (tuple(first), True)]
    furthest, stopped, alone = -1, "", None
    for pair, split in [*asked, *_routes(exp.tag, register.rest_heading_deg(exp.cal.kin))]:
        steps = []
        try:
            for step in _steps(exp, start, pair, split):
                steps.append(step)
            if partner is None or _takes(partner, pair):
                return steps
            exp.cal.say(f"paired headings {pair}: the other wrist camera cannot take them")
            alone = alone or steps
        except (RuntimeError, ValueError) as error:
            exp.cal.say(f"skip paired headings {pair} (split={split}): {error}")
            if len(steps) > furthest:
                furthest, stopped = len(steps), str(error)
    if alone is not None:
        return alone
    near = re.search(r"mm from (\w+), under the \d+ mm obstacle clearance", stopped)
    raise ValueError("no complete paired wrist route at this palette position"
                     + (f": the {near[1].replace('_', ' ')} is in the way" if near else ""))
