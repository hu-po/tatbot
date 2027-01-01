"""Station reachability and wrist clearance along the executor's planned path.

Tool contact envelopes are checked by halo.meets; the wrist bodies must also
clear the overhead camera's post by CLEARANCE_M. The shared measured station
model places that post using the arm registration. Joint/Cartesian paths use
tatbot_motion and tatbot_calib.ready, matching executor motion.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import NamedTuple

import numpy as np
from tatbot_motion.collision import PALETTE_BODY_MARGIN_M
from tatbot_motion.station import overhead_post, overhead_posts  # noqa: F401 -- existing calibration API

from tatbot_calib import halo, square

# The wrist's bodies as spheres (wrist_bodies): one about each of the wrist's tags (the hub's stickers on its rim
# and its camera modules' tags), each wrist D405 with its case, and the wrist's links as its arm model states them
# (wrist_spheres).
TAG_RADIUS_M = 0.035
CAMERA_RADIUS_M = 0.040
CLEARANCE_M = 0.011          # a wrist body's surface keeps this far from the post's (15 mm until 2026-11-02: at the
                             # warehouse layout every S1 +d pass stood 14 mm off the 60 mm column, none close by eye)
APPROACH_OVER_M = 0.030      # S1 checks the way to the tool upright this far over the ball before it touches


def rest(kin) -> np.ndarray:
    """The arm landed, where each goal's joint path starts: its model's rest pose."""
    return np.array(kin.arm_model.rest, float)


def wrist_bodies(kin, arm: str) -> list[tuple[str, float]]:
    """(frame, radius) for each of the wrist's bodies: its tags and the wrist cameras its description has
    (tatbot_calib.inspect), and the links its model names."""
    from tatbot_calib import inspect

    return ([(name, TAG_RADIUS_M) for name in inspect.tag_frames(kin)]
            + [(name, CAMERA_RADIUS_M) for name in inspect.camera_links(kin)]
            + [(f"{arm}/{link}", radius) for link, radius in kin.arm_model.wrist_spheres])


def wrist_clearance(kin, q, bodies, posts) -> float:
    """The smallest gap (m) between a wrist body's sphere and a post's surface at joints q; +inf without posts. A
    body over a post's top is clear of it. The posts stand on the floor: in the arm's base, whatever `kin`'s frame."""
    gap, kin = math.inf, square.real(kin)
    for name, radius in bodies:
        centre = kin.frame(np.asarray(q, float), name)[:3, 3]
        for post in posts:
            if centre[2] - radius > post.top_m:
                continue
            gap = min(gap, float(np.hypot(centre[0] - post.xy[0], centre[1] - post.xy[1])) - radius - post.radius_m)
    return gap


def planned_path(kin, motion: dict, q, target: np.ndarray, rate_hz: float = 100.0) -> np.ndarray:
    """The joints, row by row, along the way the executor plans to `target` under the probe guard: the joint move
    over it when `q` starts within the CLIK margin of a revolute limit, then the Cartesian planner's travel through
    the clearance plane (tatbot_calib.ready.station_way, tatbot_motion.plan_travel). A touch's own leg past its
    start is not in it. Raises ValueError (no joints over the start, or a joint move the executor refuses for
    dipping) or tatbot_motion's PlanError (the planner refuses the travel)."""
    from tatbot_motion import plan_travel

    from tatbot_calib import ready

    q, target, kin = np.asarray(q, float), square.in_base(kin, target), square.real(kin)
    q_over, via = ready.station_way(kin, motion, q, target)
    rows = [q[None, :]]
    if q_over is not None:
        move = ready.pen_up_joint_move(kin, motion, q, q_over, rate_hz)
        low = ready.station_dip(kin, move, q, q_over)
        if low is not None:   # the executor refuses it (2026-09-29: round 5's first views, round 6's first)
            raise ValueError(f"the joint move over the start would take the tip down to z {low:.3f} m")
        rows.append(np.asarray(move.q))
        q = q_over
    rows.append(np.asarray(plan_travel(q_seed=q, base_from_tcp=target, kin=kin, motion=motion, via=via).q))
    return np.vstack(rows)


def solve_ik(kin, pose: np.ndarray, q) -> np.ndarray:
    """The joints for `pose` from the seed q, solved in the arm's base as the executor solves them."""
    from tatbot_calib import ready

    return ready.solve_ik(square.real(kin), square.in_base(kin, pose), q)


def view_move(kin, motion: dict, q, pose: np.ndarray, rate_hz: float = 100.0):
    """The one joint move the executor makes to a view at `pose` (Touch MODE_VIEW), planned in the arm's base as it plans
    it. RuntimeError where it refuses that move: the tip would dip under its lower end."""
    from tatbot_calib import ready

    arm = square.real(kin)
    move = ready.view_move(arm, motion, q, square.in_base(kin, pose), rate_hz)
    if ready.station_dip(arm, move, q, move.q[-1]) is not None:
        raise RuntimeError("the joint move dips")
    return move


def route(kin, here: np.ndarray, plan: halo.TouchPlan, clearance_m: float,
          extra_m: float = halo.KEEP_OUT_CAP_M) -> list[np.ndarray]:
    """halo.route in `kin`'s frame: up, across and down are the arm base's, as the executor goes."""
    if square.base_from(kin) is None:
        return halo.route(here, plan, clearance_m, extra_m)
    at = square.in_base(kin, np.append(here, 1.0))[:3]
    way = halo.route(at, in_base(kin, plan), clearance_m, extra_m)
    return [square.from_base(kin, np.append(point, 1.0))[:3] for point in way]


def over(kin, here: np.ndarray, there: np.ndarray, clearance_m: float) -> list[np.ndarray]:
    """The executor's way from `here` to `there` (the tool end's points in `kin`'s frame): up, across and down along the
    arm base's vertical, `clearance_m` over the goal."""
    a, b = (square.in_base(kin, np.append(point, 1.0))[:3] for point in (here, there))
    top = max(a[2], b[2] + clearance_m)
    way = [a, np.array([a[0], a[1], top]), np.array([b[0], b[1], top]), b]
    return [square.from_base(kin, np.append(point, 1.0))[:3] for point in way]


def in_base(kin, plan: halo.TouchPlan) -> halo.TouchPlan:
    """A touch of `kin`'s frame as the executor is sent it."""
    turn = square.base_from(kin)
    return plan if turn is None else replace(plan, start=turn @ plan.start, direction=turn[:3, :3] @ plan.direction)


def travel_m(kin, motion: dict, plan: halo.TouchPlan, extra_m: float = 0.0) -> float:
    """How far a touch travels: to its cap along and across the stylus (z in `kin`'s frame), and no farther than the
    executor's own cap, which takes the stylus to stand along the arm base's z."""
    return min(plan.travel_m(motion, extra_m), in_base(kin, plan).travel_m(motion, extra_m))


def nearest_first(kin, joints, pool: list, room):
    """(index, pose) of `pool`'s poses in the order a run visits them: of the first room() not yet tried (the holds
    it still wants, in the pool's order), the one the arm reaches by the least turn of its largest joint from
    joints() (what sets a joint move's length), ties to the earlier. The holds kept are the pool's first that
    succeed, as in its own order: in a most-varied-first pool's (wristcam.spread) the 12 roof-tag holds of calib
    overhead cf32 turned the arm's largest joint 7.8 rad between them, this order 4.3 (2026-10-22). Without
    kinematics, the pool's order."""
    tried: set[int] = set()
    while batch := [i for i in range(len(pool)) if i not in tried][:max(0, room())]:
        q = None if kin is None else np.asarray(joints(), float)
        i = batch[int(np.argmin([0.0 if q is None else _turn(kin, pool[i], q) for i in batch]))]
        tried.add(i)
        yield i, pool[i]


def _turn(kin, pose: np.ndarray, q: np.ndarray) -> float:
    """The largest joint's turn from q to the IK of `pose` seeded there; inf without one."""
    from tatbot_calib import ready

    try:
        return float(np.max(np.abs(ready.solve_ik_seeded(kin, pose, q)[kin.revolute] - q[kin.revolute])))
    except ValueError:
        return math.inf


def path_clearance(kin, rows, bodies, posts, every: int = 5) -> tuple[float, np.ndarray]:
    """The smallest wrist_clearance along rows of joints (every `every`th and the last), and the row it is at."""
    rows = np.asarray(rows, float)
    picked = list(rows[::every]) + [rows[-1]]
    gaps = [wrist_clearance(kin, row, bodies, posts) for row in picked]
    worst = int(np.argmin(gaps))
    return gaps[worst], picked[worst]


def _clearance(kin, rows, bodies, posts, station=None) -> float | None:
    """The nearer, along rows of joints, of the wrist's gap to a post (path_clearance) and the arm's bodies' to the
    station's parts as `station` reads it (rows of joints -> m); None where the wrist comes within CLEARANCE_M of a
    post or the bodies within PALETTE_BODY_MARGIN_M of the station."""
    post = path_clearance(kin, rows, bodies, posts)[0]
    parts = math.inf if station is None else float(station(rows))
    if post < CLEARANCE_M or parts < PALETTE_BODY_MARGIN_M:
        return None
    return min(post, parts)


def _standing(kin, pose: np.ndarray, bodies, posts, station=None) -> tuple[float, float] | None:
    """(the joint margin in rad, the clearance in m (_clearance)) the arm keeps at `pose` by IK from rest; None where
    it has no IK there or _clearance refuses it."""
    from tatbot_calib import ready

    try:
        q = ready.solve_ik_seeded(kin, pose, rest(kin))
    except ValueError:
        return None
    clearance = _clearance(kin, [q], bodies, posts, station)
    if clearance is None:
        return None
    r = kin.revolute
    return float(np.min(np.minimum(q[r] - np.asarray(kin.lower)[r], np.asarray(kin.upper)[r] - q[r]))), clearance


def _margin(kin, pose: np.ndarray, bodies, posts, station=None) -> float:
    """The joint margin (rad) the arm keeps at `pose` from rest (_standing), or -1 where it does not stand there."""
    standing = _standing(kin, pose, bodies, posts, station)
    return -1.0 if standing is None else standing[0]


def approach_clearance(kin, motion: dict, ball: np.ndarray, heading_deg: float, bodies, posts,
                       station=None) -> float | None:
    """The clearance (_clearance, m) the way Calibration.approach takes from rest keeps: planned_path to the tool
    upright APPROACH_OVER_M over the ball at this heading. None where the executor plans no way (2026-11-21: at -90
    deg the touch's pose stood inside the joint margin, and every way to it from rest drove joint 7 into its guarded
    limit) or _clearance refuses one."""
    from tatbot_motion.clik import PlanError

    over = halo.tool_pose(np.asarray(ball, float) + [0.0, 0.0, APPROACH_OVER_M], math.radians(heading_deg))
    try:
        rows = planned_path(kin, motion, rest(kin), over)
    except (ValueError, PlanError):
        return None
    return _clearance(kin, rows, bodies, posts, station)


DIP_HOVER_M = 0.008   # a dip's hover over the rim (a tool datasheet's `dip.hover_m`): the stretch the bodies are judged over


def dips_cleared(kin, ball: np.ndarray, heading_deg: float, caps, clear) -> list[str]:
    """The slots of `caps` (tatbot_motion.dip.Cap: the palette's and the rinse cup) a dip reaches at this base
    heading with the arm's bodies clear of the station: the tool down each cap's axis, as a dip turns it, from its
    hover to the rim, `clear` (rows of joints -> m: the bodies but the tool and its needle, which the cap's bore is
    checked for) PALETTE_BODY_MARGIN_M at each height. A dip and a rinse go only at the touch's heading
    (the session's cap judge), so a heading that fouls a cap leaves that cap undippable until the station is touched
    again."""
    from scipy.spatial.transform import Rotation

    from tatbot_calib import ready

    upright = halo.tool_pose(ball, math.radians(heading_deg), 0.0)
    try:
        over_ball = ready.solve_ik_seeded(kin, upright, rest(kin))
    except ValueError:
        return []
    cleared = []
    for cap in caps:
        pose, q = np.eye(4), over_ball
        tool, down = upright[:3, 2], -cap.axis   # the shortest turn from one to the other, as a quaternion
        pose[:3, :3] = Rotation.from_quat([*np.cross(tool, down), 1.0 + tool @ down]).as_matrix() @ upright[:3, :3]
        try:
            for height in np.linspace(cap.rim_m + DIP_HOVER_M, cap.rim_m, 3):
                pose[:3, 3] = (cap.base_from_cap @ [0.0, 0.0, height, 1.0])[:3]
                q = ready.solve_ik_seeded(kin, pose, q)
                if clear([q]) < PALETTE_BODY_MARGIN_M:
                    break
            else:
                cleared.append(cap.slot)
        except ValueError:
            continue
    return cleared


HEADING_STEP_DEG = 7.5   # 15 until 2026-11-21: by the overhead post the wrist's clearance moved 10-15 mm a step


class Heading(NamedTuple):
    """choose_heading's pick."""
    deg: float
    unreached: list       # the attitudes (yaw, tilt) about it the arm does not reach
    clearance_m: float    # the nearer of the wrist's gap to a post and the bodies' to the station, at S1 and on its way
    margin_rad: float     # the least joint margin over S1 and the attitudes reached
    dips: list            # the slots a dip at it clears the station over (dips_cleared)

    def score(self) -> tuple:
        return len(self.dips), -len(self.unreached), self.clearance_m, self.margin_rad


def _bound(kin, ball, heading: float, attitudes, margin_rad: float, bodies, posts, station, caps) -> Heading | None:
    """The heading as S1 stands at it (choose_heading), its clearance S1's alone: a bound on its score, which the
    clearance of its way can only lower. None where S1 does not stand there."""
    upright = _standing(kin, halo.tool_pose(ball, math.radians(heading)), bodies, posts, station)
    if upright is None or upright[0] < margin_rad:
        return None
    margins, unreached = [upright[0]], []
    for yaw, tilt in (tuple(a) for a in attitudes):
        at = _standing(kin, halo.tool_pose(ball, math.radians(heading + yaw), math.radians(tilt)), bodies, posts,
                       station)
        if at is None or at[0] < margin_rad:
            unreached.append((yaw, tilt))
        else:
            margins.append(at[0])
    dips = dips_cleared(kin, ball, heading, caps, station) if caps and station is not None else []
    return Heading(heading, unreached, upright[1], min(margins), dips)


def choose_heading(kin, arm: str, motion: dict, ball: np.ndarray, attitudes, margin_rad: float, posts=(),
                   station=None, caps=()) -> Heading:
    """The base heading (degrees, every HEADING_STEP_DEG) for the station touch, and so for every dip and rinse after
    it (the session's cap judge). A heading qualifies when S1 upright over the ball stands from rest with the planner's
    joint margin and the executor plans the way there that Calibration.approach takes (approach_clearance), both
    with the wrist CLEARANCE_M off the posts and the arm's bodies PALETTE_BODY_MARGIN_M off the station's parts as
    `station` reads them (rows of joints -> m; tatbot_calib.program.station_scene's leaves the tool and its needle
    out, as a dip does). Of those, the one that dips the most of `caps` clear of the station (dips_cleared: at heading
    0 the xArm's session camera stood 2 mm into the palette camera's mount over eight caps, 2026-11-13); then the one
    that reaches the most of `attitudes` (S4's (yaw, tilt) about it) as S1 is reached; then the widest clearance to
    the posts and the station, over the ball and on the way there; then the widest joint margin. On 2026-11-21 the
    margin came before the clearance and heading 0 was taken, the wrist 23 mm from the overhead post where -45 kept
    103 mm; and on the first layout of that day -90 had been taken on its pose alone, every way to it from rest
    driving joint 7 into its guarded limit. RuntimeError when no heading qualifies (on that first layout, the probe
    125 mm from the post, none did)."""
    bodies = wrist_bodies(kin, arm) if posts else []
    bounds = [bound for heading in np.arange(-180.0, 180.0, HEADING_STEP_DEG)
              if (bound := _bound(kin, ball, float(heading), attitudes, margin_rad, bodies, posts, station,
                                  caps)) is not None]
    best = None   # the ways planned best bound first (about 2 s each), until no bound left beats the best found
    for bound in sorted(bounds, key=Heading.score, reverse=True):
        if best is not None and bound.score() <= best.score():
            break
        way = approach_clearance(kin, motion, ball, bound.deg, bodies, posts, station)
        if way is None:
            continue
        found = bound._replace(clearance_m=min(bound.clearance_m, way))
        if best is None or found.score() > best.score():
            best = found
    if best is None:
        raise RuntimeError(f"the arm reaches the station's ball at {np.round(ball, 4).tolist()} upright, by a way the "
                           "executor plans clear of the overhead post and the station, at no heading")
    return best
