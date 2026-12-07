"""Pen-up joint moves between far-apart postures, kept compact and high: folded, turned, then unfolded.

A straight joint-space move turns every joint at once. Between postures on different IK branches that sweeps the
arm through the station. From the side-tucked rest to a far-branch ready pose over the stencil (2026-12-06) the
base turned 2.2 rad while the shoulder unfolded 2.1 rad: the wrist's D405 swept down through the ink palette and
pressed its e-stop (29 mm into its envelope, 23 mm into the palette's Pi box). From the dropped-elbow pose over the
stencil back to rest, and from rest out to the first locate view (2026-12-05), it swung up through the overhead
light's envelope (44 and 55 mm in). Such a move goes in three legs instead (tucked_move): the folding joints to a
tuck (rest's own fold first: the arm as compact and as high as it parks, over everything on the table), the
joints that turn the arm about itself to the goal's, the folding joints to the goal's.

A move takes the tuck when (needs_tuck):
- the collision guard refuses the straight move (the workspace's keep-outs, when the stack loads them);
- one of the joints that sweep the arm about itself turns FAR_RAD or more: a change of IK branch; or
- it leaves or reaches rest and such a joint turns REST_SWING_RAD or more: rest parks over the palette, so the
  sweep out of it is judged by a nearer bound, which the guard need not know the palette to apply.
The pen's own spin (the last roll joint) sweeps nothing and triggers nothing. Near moves go straight, as before.

The roll joints come from the arm's kinematics and the tuck from its rest pose, never from joint numbers. Pure
numpy on tatbot_motion's Kinematics; no ROS import.
"""
from __future__ import annotations

import numpy as np

from tatbot_session import ready

FAR_RAD = 1.8          # a sweep joint turning this far is a change of IK branch: the near ready and view moves of the
#                        rig turn 1.26 rad at most, its far-branch ones 2.2-3.3 rad (2026-12-05/06)
REST_SWING_RAD = 1.5   # from or to rest, which parks over the palette, the tuck starts this far
AT_REST_RAD = 0.2      # every revolute joint this near rest: the move leaves or reaches it
VERTICAL = 0.9         # a joint whose axis is this near the base's z at the zero posture turns the arm about itself
FOLDS = (1.0, 0.5)     # the tucks tried in turn: the folding joints at this share of the rest's fold. Rest's own fold
#                        keeps 71 mm off every calibrated keep-out and station part on the rig's three recorded
#                        far sweeps and is the quicker; half of it 29 mm. Fully unfolded (0) the forearm meets the base


def roll_joints(kin) -> list[int]:
    """The revolute joints that turn the arm about itself: those whose axis at the zero posture stands along the
    base's z (the xArm's base, upper arm, forearm and pen rolls). None from kinematics that give no Jacobian (a
    test's stand-in): every move goes straight."""
    if not hasattr(kin, "jacobian"):
        return []
    axes = np.asarray(kin.jacobian(np.zeros(kin.n)), float)[3:, :]
    return [int(j) for j in _revolute(kin) if abs(float(axes[2, j])) >= VERTICAL]


def sweep_joints(kin) -> list[int]:
    """The roll joints that sweep the arm: all but the last, which turns the pen about its own axis."""
    return roll_joints(kin)[:-1]


def _revolute(kin) -> list[int]:
    return [int(j) for j in np.arange(kin.n)[kin.revolute]]


def tuck(kin, q, share: float = 1.0) -> np.ndarray:
    """q with its folding joints at `share` of the rest pose's (inside their limits; 1: folded as it parks), its
    roll joints left as they are."""
    rolls = set(roll_joints(kin))
    out = np.asarray(q, float).copy()
    folding = [j for j in _revolute(kin) if j not in rolls]
    lower = np.asarray(kin.lower)[folding] + ready.MARGIN_RAD
    upper = np.asarray(kin.upper)[folding] - ready.MARGIN_RAD
    out[folding] = np.clip(share * np.asarray(kin.arm_model.rest, float)[folding], lower, upper)
    return out


def needs_tuck(kin, q_from, q_to, straight=None, *, clearance=None, arm: str = "") -> str | None:
    """Why the move from q_from to q_to goes by the tuck, or None: it goes straight. `straight` (its straight
    move) and `clearance` (the collision guard's refusal) add the guard's word on it."""
    sweep = sweep_joints(kin)
    if not sweep:
        return None
    q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
    turn = float(np.max(np.abs(q_to[sweep] - q_from[sweep])))
    if turn >= FAR_RAD:
        return f"a sweep joint turns {turn:.2f} rad (another IK branch)"
    rest, revolute = np.asarray(kin.arm_model.rest, float), _revolute(kin)
    if turn >= REST_SWING_RAD and any(float(np.max(np.abs(q[revolute] - rest[revolute]))) <= AT_REST_RAD
                                      for q in (q_from, q_to)):
        return f"a sweep joint turns {turn:.2f} rad out of or into rest, over the palette"
    if clearance is not None and straight is not None:
        why = clearance(arm, straight.q)
        if why is not None:
            return f"the straight move is refused: {why}"
    return None


def concat(legs):
    """One trajectory through `legs` (each starting where the last ends, at rest there); ValueError with none."""
    from tatbot_motion import Trajectory

    if not legs:
        raise ValueError("concat: no legs to join")
    first = legs[0]
    t, q, qd, tip, arc, phase = [first.t], [first.q], [first.qd], [first.tip], [first.arc_m], [first.phase]
    for leg in legs[1:]:
        t.append(leg.t[1:] + t[-1][-1])
        for out, part in ((q, leg.q), (qd, leg.qd), (tip, leg.tip), (arc, leg.arc_m), (phase, leg.phase)):
            out.append(part[1:])
    return Trajectory(first.joint_names, np.concatenate(t), np.concatenate(q), np.concatenate(qd),
                      np.concatenate(tip), np.concatenate(arc), np.concatenate(phase), {"tucked": len(legs)})


def tucked_move(kin, motion: dict, q_from, q_to, rate_hz: float, phase: int = 2, *, clearance=None, arm: str = "",
                accept=None):
    """The pen-up joint move from q_from to q_to (ready.pen_up_joint_move), or, when needs_tuck says so, the first
    tuck of FOLDS whose way the guard (`clearance`, when given) lets pass and `accept(way, straight)` (when given:
    the executor's, the pen no nearer the page than the straight move takes it) takes: the folding joints to it,
    the roll joints to q_to's, the folding joints to q_to's. Its info carries the tuck's share, the straight move's
    time and why. With none passing the straight move is returned, which the guard then judges as every goal."""
    q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
    straight = ready.pen_up_joint_move(kin, motion, q_from, q_to, rate_hz, phase)
    why = needs_tuck(kin, q_from, q_to, straight, clearance=clearance, arm=arm)
    if why is None:
        return straight
    for share in FOLDS:
        stops = [q_from]
        for q in (tuck(kin, q_from, share), tuck(kin, q_to, share), q_to):
            if float(np.max(np.abs(q - stops[-1]))) > 1e-6:
                stops.append(q)
        if len(stops) < 2:   # it starts at its goal, folded already: no way to try but the straight one
            continue
        way = concat([ready.pen_up_joint_move(kin, motion, a, b, rate_hz, phase)
                      for a, b in zip(stops, stops[1:], strict=False)])
        if (accept is None or accept(way, straight)) and (clearance is None or clearance(arm, way.q) is None):
            way.info.update(tuck_share=share, straight_s=float(straight.t[-1]), why=why)
            return way
    straight.info["untucked"] = why
    return straight
