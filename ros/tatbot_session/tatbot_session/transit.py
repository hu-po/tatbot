"""Pen-up joint moves between far-apart postures, kept compact and high: folded, turned, then unfolded.

A straight joint-space move turns every joint at once. Between postures on different IK branches that sweeps the
arm through the station. From the side-tucked rest to a far-branch ready pose over the stencil (2026-12-06) the
base turned 2.2 rad while the shoulder unfolded 2.1 rad: the wrist's D405 swept down through the ink palette and
pressed its e-stop (29 mm into its envelope, 23 mm into the palette's Pi box). From the dropped-elbow pose over the
stencil back to rest, and from rest out to the first locate view (2026-12-05), it swung up through the overhead
light (9 and 43 mm into its panel as measured three days later). Such a move goes in three legs instead (tucked_move): the folding joints to a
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
CLEAR_REST_LIFT_M = (0.0, 0.005, 0.015, 0.030, 0.060)
CLEAR_SWING_MIN_R_M = 0.05   # minimum horizontal radius (m) for a well-defined base-swing azimuth
BASE_SWING_FRACTIONS = (1.0, 0.75, 0.5, 0.35)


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


RAISES_M = (0.08, 0.16, 0.24)   # how high a way that keeps clear of the person goes over its two ends, the least first


def clear_ways(kin, motion: dict, q_from, q_to, rate_hz: float, phase: int = 2):
    """Pen-up ways from q_from to q_to other than the straight one, each planned as it is asked for: over the top (up
    from q_from, across, down to q_to, by RAISES_M), up first, down last, and by the tucks. One the arm cannot take is
    left out."""
    q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)

    def over(q, raise_m):
        pose = np.array(kin.fk(q), float)
        pose[2, 3] += raise_m
        return ready.solve_ik_seeded(kin, pose, q)

    stops = [(lambda up=up, ends=ends: [over(q, up) for q, on in ((q_from, ends[0]), (q_to, ends[1])) if on])
             for up in RAISES_M for ends in ((True, True), (True, False), (False, True))]
    stops += [lambda share=share: [tuck(kin, q_from, share), tuck(kin, q_to, share)] for share in FOLDS]
    for via in stops:
        try:
            row = [q_from]
            for q in (*via(), q_to):
                if float(np.max(np.abs(q - row[-1]))) > 1e-6:
                    row.append(q)
            if len(row) > 1:
                yield concat([ready.pen_up_joint_move(kin, motion, a, b, rate_hz, phase)
                              for a, b in zip(row, row[1:], strict=False)])
        except ValueError:
            continue


def elevated_rest_candidates(kin, q_seed, rest, lifts_m=CLEAR_REST_LIFT_M, *,
                             min_z: float | None = None, five_dof: bool = False):
    """Yield `(q_hi, above_rest_m)` IK poses over `rest`'s xy/orientation lifted along base `+z` by each offset in
    `lifts_m` above `max(rest_z, min_z)`, skipping IK failures and far-branch sweeps (`needs_tuck`)."""
    if not all(hasattr(kin, attr) for attr in ("fk", "jacobian", "revolute", "lower", "upper")):
        return
    q_seed, rest = np.asarray(q_seed, float), np.asarray(rest, float)
    rest_pose = np.asarray(kin.fk(rest), float)
    rest_z = float(rest_pose[2, 3])
    here_z = float(np.asarray(kin.fk(q_seed), float)[2, 3]) if min_z is None else float(min_z)
    base_z = max(rest_z, here_z)
    posture = ready.default_seed(kin) if hasattr(kin, "arm_model") else rest
    for lift_m in lifts_m:
        target = rest_pose.copy()
        target[2, 3] = base_z + float(lift_m)
        try:
            q_hi = (ready.solve_ik_5dof_seeded(kin, target, rest, posture_target=posture)
                    if five_dof else ready.solve_ik_seeded(kin, target, rest))
        except ValueError:
            continue
        if needs_tuck(kin, q_seed, q_hi) is not None:
            # from another IK branch the straight sweep crosses the station (the D405 52 mm into the overhead
            # light from a raised far-branch hold) and the tuck dips: the base swing holds the height instead
            continue
        yield q_hi, float(target[2, 3]) - rest_z


def _valid_base_swing(kin, q_seed: np.ndarray, base: int, target_rad: float, r_here: float,
                      az_rest: float, delta: float, min_delta_rad: float, require_closer: bool):
    """Build `q_swing` at `target_rad` if it is a non-trivial pure base-z rotation closer to `az_rest`, else None."""
    if abs(target_rad - q_seed[base]) <= min_delta_rad:
        return None
    q_swing = q_seed.copy()
    q_swing[base] = target_rad
    end_tip = np.asarray(kin.fk(q_swing), float)[:3, 3]
    if abs(float(np.hypot(end_tip[0], end_tip[1])) - r_here) > 5e-3:
        return None   # not a pure rotation about base z
    if require_closer:
        az_end = float(np.arctan2(end_tip[1], end_tip[0]))
        if abs(float(np.angle(np.exp(1j * (az_rest - az_end))))) >= abs(delta) - min_delta_rad:
            return None
    return q_swing


def base_swing_candidates(kin, q_seed, rest, fractions=BASE_SWING_FRACTIONS, *,
                          min_r_m: float = CLEAR_SWING_MIN_R_M, min_delta_rad: float = 0.05,
                          require_closer: bool = True):
    """Yield `(q_swing, swing_rad)` pure base-joint yaw swings from `q_seed` toward `rest`'s azimuth (full, then
    partial) at constant tip height."""
    if not all(hasattr(kin, attr) for attr in ("arm_model", "fk", "lower", "upper")):
        return
    base_joints = list(kin.arm_model.of_roles("base"))
    if len(base_joints) != 1:
        return
    base = base_joints[0]
    q_seed, rest = np.asarray(q_seed, float), np.asarray(rest, float)
    rest_tip = np.asarray(kin.fk(rest), float)[:3, 3]
    here_tip = np.asarray(kin.fk(q_seed), float)[:3, 3]
    r_rest = float(np.hypot(rest_tip[0], rest_tip[1]))
    r_here = float(np.hypot(here_tip[0], here_tip[1]))
    if r_rest < min_r_m or r_here < min_r_m:
        return
    az_rest = float(np.arctan2(rest_tip[1], rest_tip[0]))
    az_here = float(np.arctan2(here_tip[1], here_tip[0]))
    delta = float(np.angle(np.exp(1j * (az_rest - az_here))))
    if abs(delta) <= min_delta_rad:
        return
    lo = float(np.asarray(kin.lower)[base]) + ready.MARGIN_RAD
    hi = float(np.asarray(kin.upper)[base]) - ready.MARGIN_RAD
    seen: list[float] = []
    for frac in fractions:
        for sign in (1.0, -1.0):
            target = float(np.clip(q_seed[base] + sign * float(frac) * delta, lo, hi))
            if any(abs(target - prev) <= 1e-6 for prev in seen):
                continue
            q_swing = _valid_base_swing(kin, q_seed, base, target, r_here, az_rest, delta,
                                        min_delta_rad, require_closer)
            if q_swing is not None:
                seen.append(target)
                yield q_swing, float(q_swing[base] - q_seed[base])
