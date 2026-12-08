"""The joint-space move to the ready pose: the tool over the page centre at the standoff, pointing into
the paper. pen_up_joint_move adds a slow lift-off when every shoulder and elbow joint starts less than
MARGIN_RAD above its lower limit and the largest joint displacement exceeds twice LIFT_RAD.
The xArm's staged rest pose sits well inside its limits.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from tatbot_motion.timelaw import rotation_log

MARGIN_RAD = 0.0667  # twice motion.yaml clik.joint_limit_margin_rad: the seed sits well inside the guard


def default_seed(kin) -> np.ndarray:
    """The upright IK seed for a new page's ready and over-centre poses: the arm model's posture.target when
    stated, else rest."""
    posture = getattr(kin.arm_model, "posture", None)
    return np.asarray(kin.arm_model.rest if posture is None else posture.target, float).copy()


def _rotation_error(r_target: np.ndarray, r_now: np.ndarray) -> np.ndarray:
    """Axis-angle vector (base frame) taking r_now to r_target."""
    axis, angle = rotation_log(r_target @ r_now.T)
    return axis * angle


def solve_ik(kin, target: np.ndarray, q_seed: np.ndarray, *, iterations: int = 400, damping: float = 0.02,
             tolerance_m: float = 1e-5, tolerance_rad: float = 1e-4) -> np.ndarray:
    """Solve for a base_from_tcp pose by damped least squares. Start from q_seed with its revolute joints
    clipped MARGIN_RAD inside their limits. Raise ValueError if the solve does not converge."""
    lower, upper, r = np.asarray(kin.lower), np.asarray(kin.upper), kin.revolute
    q = np.asarray(q_seed, dtype=float).copy()
    q[r] = np.clip(q[r], lower[r] + MARGIN_RAD, upper[r] - MARGIN_RAD)
    for _ in range(iterations):
        now = kin.fk(q)
        err = np.concatenate([target[:3, 3] - now[:3, 3], _rotation_error(target[:3, :3], now[:3, :3])])
        if np.linalg.norm(err[:3]) < tolerance_m and np.linalg.norm(err[3:]) < tolerance_rad:
            return q
        jac = np.asarray(kin.jacobian(q))[:, r]
        step = jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(6), err)
        q[r] = np.clip(q[r] + step, lower[r] + MARGIN_RAD / 2, upper[r] - MARGIN_RAD / 2)
    raise ValueError(f"no IK solution for the ready pose (residual {np.linalg.norm(err[:3]) * 1000:.2f} mm)")


def solve_ik_seeded(kin, target: np.ndarray, q_seed: np.ndarray) -> np.ndarray:
    """solve_ik from q_seed, else from the middle of the revolute limits. From rest near joint
    limits the damped solve can stall short of a pose it reaches from an interior seed."""
    try:
        return solve_ik(kin, target, q_seed)
    except ValueError:
        mid = np.asarray(q_seed, dtype=float).copy()
        mid[kin.revolute] = (np.asarray(kin.lower)[kin.revolute] + np.asarray(kin.upper)[kin.revolute]) / 2.0
        return solve_ik(kin, target, mid)


def solve_ik_5dof(kin, target: np.ndarray, q_seed: np.ndarray, *, iterations: int = 400, damping: float = 0.02,
                  tolerance_m: float = 1e-5, tolerance_rad: float = 1e-4,
                  posture_target: np.ndarray | None = None, posture_step: float = 0.15) -> np.ndarray:
    """5-DOF damped-least-squares IK matching TCP position and tool +z axis while freeing tool-axis yaw.
    Spends the 2-DOF null space (elbow swivel + pen yaw) pulling toward `posture_target` (default_seed(kin)
    by default) so non-reading clear_view/rest transits keep the elbow high and j7 centered within cable limits."""
    lower, upper, r = np.asarray(kin.lower), np.asarray(kin.upper), kin.revolute
    q = np.asarray(q_seed, dtype=float).copy()
    q[r] = np.clip(q[r], lower[r] + MARGIN_RAD, upper[r] - MARGIN_RAD)
    target = np.asarray(target, float)
    tp, tz = target[:3, 3], target[:3, 2] / np.linalg.norm(target[:3, 2])
    pt = np.asarray(default_seed(kin) if posture_target is None else posture_target, float)[r]
    eye5 = np.eye(5)
    for _ in range(iterations):
        if hasattr(kin, "evaluate"):
            pos, rot, jac_full = kin.evaluate(q)
        else:
            now = kin.fk(q)
            pos, rot, jac_full = now[:3, 3], now[:3, :3], np.asarray(kin.jacobian(q))
        ep = tp - pos
        et = np.array([-float(rot[:, 1] @ tz), float(rot[:, 0] @ tz)])
        tilt = float(np.arctan2(np.hypot(et[0], et[1]), float(rot[:, 2] @ tz)))
        if float(np.linalg.norm(ep)) < tolerance_m and tilt < tolerance_rad:
            return q
        jac_r = jac_full[:, r]
        jac5 = np.vstack([jac_r[:3], rot[:, :2].T @ jac_r[3:]])
        jjt = jac5 @ jac5.T
        step = jac5.T @ np.linalg.solve(jjt + damping**2 * eye5, np.concatenate([ep, et]))
        if jac5.shape[1] > 5:
            z_pull = posture_step * (pt - q[r])
            step = step + z_pull - jac5.T @ np.linalg.lstsq(jjt, jac5 @ z_pull, rcond=None)[0]
        q[r] = np.clip(q[r] + step, lower[r] + MARGIN_RAD / 2, upper[r] - MARGIN_RAD / 2)
    raise ValueError(f"no 5-DOF IK solution (residual {np.linalg.norm(ep) * 1000:.2f} mm, tilt {tilt:.4f} rad)")


def solve_ik_5dof_seeded(kin, target: np.ndarray, q_seed: np.ndarray, *,
                         posture_target: np.ndarray | None = None) -> np.ndarray:
    """solve_ik_5dof from q_seed, then default_seed(kin), then the revolute midpoint."""
    mid = np.asarray(q_seed, dtype=float).copy()
    mid[kin.revolute] = (np.asarray(kin.lower)[kin.revolute] + np.asarray(kin.upper)[kin.revolute]) / 2.0
    last_err: ValueError | None = None
    for seed in (q_seed, default_seed(kin), mid):
        try:
            return solve_ik_5dof(kin, target, seed, posture_target=posture_target)
        except ValueError as err:
            last_err = err
    raise last_err if last_err is not None else ValueError("no 5-DOF IK solution")


HEADING_TIE_RAD = 0.05   # headings whose joint-limit margins are this close count as tied (the first is taken)
# A heading near the dips' is taken when its margin over the page's five points reaches this: every dip turns the
# wrist from the strokes' heading to the station touch's and back at 8 deg/s, 75-82 deg each way and ~36 s a dip over
# a forearm whose strokes went at -105 deg (2026-10-20: "getting rid of that null space move"). There the
# touch's -30 deg read 0.32 rad, and the whole curved design planned at -30 and -45 deg with 0.12-0.44 rad left, the
# five points reading 0.25-0.31 rad more than a design whose pen turns to the skin.
PREFER_MARGIN_RAD = 0.45


def _heading(page: np.ndarray, yaw: float) -> np.ndarray:
    heading = np.eye(4)
    heading[:3, 0] = np.cos(yaw) * page[:3, 0] + np.sin(yaw) * page[:3, 1]
    return heading


def heading_yaw(page: np.ndarray, rotation: np.ndarray) -> float:
    """A tcp rotation's heading (its x axis) as a turn in the page's plane from the page's x axis."""
    x = np.asarray(rotation)[:3, 0]
    return float(np.arctan2(x @ page[:3, 1], x @ page[:3, 0]))


# A curved page's heading is searched with the pen leaned too. Over a skin that near the base the wrist's last joints
# stand nearly in line (joint 6 at 13-25 deg round a bottle 360 mm ahead and 3 mm up, whatever the elbow's swivel), so a
# pen leaning LEAN_RAD turns the last joint 40-75 deg to hold its heading: a heading searched square to the page left
# that joint at +42 deg with every other margin level across headings, and a 34 mm rings-and-spokes hover planned it
# to 83 and then 106 deg, its limits both times (2026-11-23). LEAN_RAD is what that skin's edge asked of the pen;
# ROLL_MARGIN_RAD the room a heading must leave the last joint, leaned, before the dips' heading is weighed.
LEAN_RAD = np.radians(20.0)
ROLL_MARGIN_RAD = np.radians(35.0)


# TCP +x carries the dual-D405 wrist bracket (~116 mm ahead of the pen tip). On a curved mount, pointing TCP +x within
# ~50 deg of the in-plane direction toward the overhead camera puts the bracket inside the overhead camera's view cone
# over the print, blinding overhead tracking during drawing.
OVERHEAD_CLEAR_DOT = 0.65
# Minimum sin(off-zenith) angle (~8.6 deg off the page normal) before an overhead camera pose defines an in-plane
# occlusion direction; near-zenith overhead positions leave no meaningful horizontal occlusion axis.
OVERHEAD_MIN_SIN_ZENITH = 0.15
# High ready approach height (shared with ArmExecutor.READY_HIGH_M) for tracing the continuous go_ready IK branch.
READY_HIGH_M = 0.060
# Maximum base/shoulder/elbow joint excursion from q_seed before a ready IK solution is treated as a flipped branch.
BRANCH_FLIP_RAD = 1.5


def _near_branch(kin, q: np.ndarray, q_seed: np.ndarray, limit: float | None = BRANCH_FLIP_RAD) -> bool:
    """Whether base/shoulder/elbow joints stay on the same IK branch as ``q_seed`` (within ``limit`` rad)."""
    if limit is None:
        return True
    indices = list(kin.arm_model.of_roles("base", "shoulder", "elbow"))
    if not indices:
        return True
    diff = np.abs(np.asarray(q, float)[indices] - np.asarray(q_seed, float)[indices])
    return bool(np.all(diff <= float(limit)))


def _leaned(page: np.ndarray, toward, lean_rad: float) -> np.ndarray:
    """`page` with its normal leaned lean_rad toward the in-plane direction `toward` (its x, y parts), about its
    own origin."""
    n = np.cos(lean_rad) * page[:3, 2] + np.sin(lean_rad) * (toward[0] * page[:3, 0] + toward[1] * page[:3, 1])
    x = page[:3, 0] - (page[:3, 0] @ n) * n
    x /= np.linalg.norm(x)
    out = np.array(page, float)
    out[:3, 0], out[:3, 1], out[:3, 2] = x, np.cross(n, x), n
    return out


def pen_heading(kin, page: np.ndarray, clear_m, standoff_m: float, q_seed: np.ndarray,
                prefer: np.ndarray | None = None, lean_rad: float = 0.0, *, heading_deg: float | None = None,
                joint_margin_rad: float = MARGIN_RAD, overhead_base: np.ndarray | None = None,
                low_roll: Callable[[float, float], None] | None = None) -> np.ndarray | None:
    """A tcp pose whose x axis is the pen heading (its turn about its own axis) that keeps every joint farthest
    from its limits with the tool down at the standoff over five points of the page's clear area: 24 headings
    15 deg apart, the first tied (HEADING_TIE_RAD) with the best. None when no heading reaches all five. With
    `prefer` (a tcp rotation: the dips' heading) its heading on the page comes first, then 15 deg steps either side
    of it, the better of each pair: the first whose margin reaches PREFER_MARGIN_RAD, else the search. The executor
    searches a new page's heading with it, and the simulator its sampled page's.

    With `lean_rad` (a curved page: LEAN_RAD) each point is also solved with the pen leaned that far toward the
    page's +x, -x, +y and -y, from its square solution. Of the headings tied with the best leaned margin,
    those leaving the wrist's last joint ROLL_MARGIN_RAD over those poses are kept; only when leaned roll
    collapses below ROLL_MARGIN_RAD are ties then filtered by square all-joint and last-joint headroom. When
    `overhead_base` is supplied (off-zenith by at least OVERHEAD_MIN_SIN_ZENITH) and either leaned roll clears
    ROLL_MARGIN_RAD or the best margin reaches PREFER_MARGIN_RAD, headings keeping TCP +x clear of the overhead
    camera's view cone (dot <= OVERHEAD_CLEAR_DOT) are preferred while strictly preserving ROLL_MARGIN_RAD: first
    from the tied headings when leaned roll clears ROLL_MARGIN_RAD, else widening to headings clearing both
    PREFER_MARGIN_RAD and ROLL_MARGIN_RAD, and when neither finds an overhead-clear heading, re-evaluating clear
    headings along the continuous go_ready branch (READY_HIGH_M -> standoff -> corners -> leans) under the same
    PREFER_MARGIN_RAD and ROLL_MARGIN_RAD bounds (matching go_ready(high=True), which records the standoff ready
    reference along the reached READY_HIGH_M branch so later ready moves stay on that branch). When `prefer` is None
    and the first tied heading is already overhead-clear with ROLL_MARGIN_RAD, it is kept; otherwise clear headings
    tied within HEADING_TIE_RAD of the best clear margin are ranked by margin, leaned roll, then smallest overhead
    alignment (or nearest `prefer` when given). When no overhead-clear heading clears those limits, the tied `kept`
    pool stands unchanged (nearest `prefer`, else first, or greatest roll headroom when leaned roll collapsed below
    ROLL_MARGIN_RAD). A prescribed `heading_deg` checks only its two axial directions.
    Both must be evaluated on the current page. Of those inside `joint_margin_rad`, when `overhead_base` is supplied
    and both signs clear ROLL_MARGIN_RAD, choose the sign pointing TCP +x away from the overhead camera; otherwise
    choose the greatest worst-case last-joint headroom, then the greatest all-joint margin. Refuse if neither
    qualifies. A locate direction in `prefer` takes precedence over the overhead preference among signs clearing
    ROLL_MARGIN_RAD, or tied on headroom below it. Report (selected yaw, remaining roll) in radians to `low_roll` below that margin."""
    from tatbot_session.geometry import tool_down_pose

    hx, hy = (0.45 * v for v in clear_m)
    points = [(0.0, 0.0), (-hx, -hy), (hx, -hy), (-hx, hy), (hx, hy)]
    r = kin.revolute
    lower, upper = np.asarray(kin.lower)[r], np.asarray(kin.upper)[r]

    def margin(heading) -> float:
        least = np.inf
        for xy in points:
            try:
                q = solve_ik_seeded(kin, tool_down_pose(page, xy, standoff_m, heading), q_seed)
            except ValueError:
                return -np.inf
            least = min(least, float(np.min(np.minimum(q[r] - lower, upper - q[r]))))
        return least

    if heading_deg is not None:
        margins = _heading_margins(kin, page, points, standoff_m, q_seed, lean_rad)
        return _axial_heading(page, heading_deg, margins, joint_margin_rad, overhead_base, prefer, low_roll)
    if lean_rad:
        return _leaned_heading(kin, page, points, standoff_m, q_seed, prefer, lean_rad, overhead_base)
    if prefer is not None:
        yaw = heading_yaw(page, prefer)
        for k in range(13):
            steps = (0.0,) if k == 0 else (180.0,) if k == 12 else (15.0 * k, -15.0 * k)
            score, heading = max(((margin(h), h) for h in (_heading(page, yaw + np.radians(d)) for d in steps)),
                                 key=lambda scored: scored[0])
            if score >= PREFER_MARGIN_RAD:
                return heading
    scored = [(margin(h), h) for h in (_heading(page, yaw) for yaw in np.radians(np.arange(0.0, 360.0, 15.0)))]
    best = max(m for m, _ in scored)
    if not np.isfinite(best):
        return None
    return next(h for m, h in scored if m >= best - HEADING_TIE_RAD)


def _overhead_plane_dir(page: np.ndarray, overhead_base: np.ndarray | None) -> np.ndarray | None:
    """Unit direction in the page plane from the page origin toward `overhead_base`, or None when absent or
    within ~8.6 deg of the page normal (near zenith)."""
    if overhead_base is None:
        return None
    vec = np.asarray(overhead_base, float)[:3] - np.asarray(page, float)[:3, 3]
    dist = float(np.linalg.norm(vec))
    if dist <= 1e-6:
        return None
    proj = vec - float(vec @ page[:3, 2]) * page[:3, 2]
    norm = float(np.linalg.norm(proj))
    return None if norm < OVERHEAD_MIN_SIN_ZENITH * dist else proj / norm


def _axial_heading(page, heading_deg, margins, joint_margin_rad, overhead_base, located_heading, low_roll):
    """Score both prescribed directions on this page and report limited headroom on the chosen one."""
    scored = []
    for degrees in (heading_deg % 180, heading_deg % 180 + 180):
        heading = _heading(page, np.radians(degrees))
        least, roll = margins(heading)
        if least >= joint_margin_rad:
            scored.append((roll, least, heading))
    if not scored:
        raise ValueError(f"prescribed page heading {heading_deg:g} deg: neither axial direction reaches "
                         f"the page within the joint limits ({joint_margin_rad:g} rad margin)")
    roll, _, heading = _select_axial_sign(scored, page, overhead_base, located_heading)
    if low_roll is not None and roll < ROLL_MARGIN_RAD:
        low_roll(heading_yaw(page, heading), roll)
    return heading


def _select_axial_sign(scored, page, overhead_base, located_heading):
    best = max(scored, key=lambda item: (item[0], item[1]))
    if located_heading is not None:
        located = max(scored, key=lambda item: float(item[2][:3, 0] @ located_heading[:3, 0]))
        # Keep a locate sign across a near tie below the advisory margin, too.
        if located[0] >= ROLL_MARGIN_RAD or (best[0] < ROLL_MARGIN_RAD and best[0] - located[0] <= HEADING_TIE_RAD):
            return located
        return best
    overhead_dir = _overhead_plane_dir(page, overhead_base)
    if overhead_dir is not None and len(scored) == 2 and all(roll >= ROLL_MARGIN_RAD for roll, _, _ in scored):
        return max(scored, key=lambda item: (-float(item[2][:3, 0] @ overhead_dir), item[0], item[1]))
    return best


def _pose_margins(q: np.ndarray, r, roll: int, lower: np.ndarray, upper: np.ndarray) -> tuple[float, float] | None:
    if not np.isfinite(q[r]).all():
        return None
    return (float(np.min(np.minimum(q[r] - lower[r], upper[r] - q[r]))),
            float(min(q[roll] - lower[roll], upper[roll] - q[roll])))


def _heading_margins_split(kin, page, points, standoff_m, q_seed, lean_rad, *,
                           max_branch_rad: float | None = None):
    """Score a directed heading at each page point, returning (least, rolled, sq_least, sq_roll)."""
    from tatbot_session.geometry import tool_down_pose

    r, roll = kin.revolute, kin.arm_model.wrist[-1]
    lower, upper = np.asarray(kin.lower), np.asarray(kin.upper)
    directions = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)) if lean_rad else ()
    leans = [_leaned(page, toward, lean_rad) for toward in directions]

    def margins(heading) -> tuple[float, float, float, float]:
        least = rolled = sq_least = sq_roll = np.inf
        for xy in points:
            try:
                square = solve_ik_seeded(kin, tool_down_pose(page, xy, standoff_m, heading), q_seed)
                if not _near_branch(kin, square, q_seed, max_branch_rad):
                    return -np.inf, -np.inf, -np.inf, -np.inf
                sq_m = _pose_margins(square, r, roll, lower, upper)
                if sq_m is None:
                    return -np.inf, -np.inf, -np.inf, -np.inf
                sq_least, sq_roll = min(sq_least, sq_m[0]), min(sq_roll, sq_m[1])
                least, rolled = min(least, sq_m[0]), min(rolled, sq_m[1])
                for lean in leans:
                    target = tool_down_pose(lean, (0.0, 0.0), standoff_m, heading)
                    target[:3, 3] = (page @ np.array([xy[0], xy[1], 0.0, 1.0]))[:3] + standoff_m * lean[:3, 2]
                    lean_m = _pose_margins(solve_ik(kin, target, square), r, roll, lower, upper)
                    if lean_m is None:
                        return -np.inf, -np.inf, -np.inf, -np.inf
                    least, rolled = min(least, lean_m[0]), min(rolled, lean_m[1])
            except ValueError:
                return -np.inf, -np.inf, -np.inf, -np.inf
        return least, rolled, sq_least, sq_roll

    return margins


def _heading_margins(kin, page, points, standoff_m, q_seed, lean_rad):
    """Score a directed heading at each page point, square and at each requested lean."""
    split = _heading_margins_split(kin, page, points, standoff_m, q_seed, lean_rad)

    def margins(heading) -> tuple[float, float]:
        """(every joint's least margin, the last wrist joint's) over the points, square and leaned."""
        return split(heading)[:2]

    return margins


def _ready_branch_margins(kin, page, points, standoff_m: float, q_seed, lean_rad: float,
                          heading: np.ndarray, *, max_branch_rad: float | None = None) -> tuple[float, float, float, float]:
    """Score `heading` along the continuous go_ready IK branch (READY_HIGH_M -> standoff_m -> corners -> leans)."""
    from tatbot_session.geometry import tool_down_pose

    r, roll = kin.revolute, kin.arm_model.wrist[-1]
    lower, upper = np.asarray(kin.lower), np.asarray(kin.upper)
    directions = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)) if lean_rad else ()
    leans = [_leaned(page, toward, lean_rad) for toward in directions]
    center = (0.0, 0.0)
    try:
        q_high = solve_ik_seeded(kin, tool_down_pose(page, center, max(READY_HIGH_M, standoff_m), heading), q_seed)
        if not _near_branch(kin, q_high, q_seed, max_branch_rad):
            return -np.inf, -np.inf, -np.inf, -np.inf
        high_m = _pose_margins(q_high, r, roll, lower, upper)
        q_center = solve_ik_seeded(kin, tool_down_pose(page, center, standoff_m, heading), q_high)
        if not _near_branch(kin, q_center, q_seed, max_branch_rad):
            return -np.inf, -np.inf, -np.inf, -np.inf
    except ValueError:
        return -np.inf, -np.inf, -np.inf, -np.inf
    if high_m is None:
        return -np.inf, -np.inf, -np.inf, -np.inf
    least, rolled = high_m
    sq_least = sq_roll = np.inf
    for xy in points:
        try:
            square = (q_center if xy == center
                      else solve_ik_seeded(kin, tool_down_pose(page, xy, standoff_m, heading), q_center))
            sq_m = _pose_margins(square, r, roll, lower, upper)
            if sq_m is None:
                return -np.inf, -np.inf, -np.inf, -np.inf
            sq_least, sq_roll = min(sq_least, sq_m[0]), min(sq_roll, sq_m[1])
            least, rolled = min(least, sq_m[0]), min(rolled, sq_m[1])
            for lean in leans:
                target = tool_down_pose(lean, (0.0, 0.0), standoff_m, heading)
                target[:3, 3] = (page @ np.array([xy[0], xy[1], 0.0, 1.0]))[:3] + standoff_m * lean[:3, 2]
                lean_m = _pose_margins(solve_ik(kin, target, square), r, roll, lower, upper)
                if lean_m is None:
                    return -np.inf, -np.inf, -np.inf, -np.inf
                least, rolled = min(least, lean_m[0]), min(rolled, lean_m[1])
        except ValueError:
            return -np.inf, -np.inf, -np.inf, -np.inf
    return least, rolled, sq_least, sq_roll


def _overhead_clear_headings(kin, page: np.ndarray, points, standoff_m: float, q_seed, lean_rad: float,
                             scored: list, kept: list, most: float, prefer,
                             overhead_dir: np.ndarray, *,
                             max_branch_rad: float | None = None) -> tuple[list, bool]:
    """Filter curved-page headings to keep TCP +x (the wrist bracket) clear of the overhead camera's view cone
    while preserving ROLL_MARGIN_RAD. Returns (pool, rerank_clear)."""
    def align(row) -> float:
        return float(_heading(page, row[4])[:3, 0] @ overhead_dir)

    if prefer is None and most >= ROLL_MARGIN_RAD and align(kept[0]) <= OVERHEAD_CLEAR_DOT:
        return kept, False
    clear = [row for row in kept if align(row) <= OVERHEAD_CLEAR_DOT] if most >= ROLL_MARGIN_RAD else []
    if not clear:
        clear = [
            row for row in scored
            if align(row) <= OVERHEAD_CLEAR_DOT
            and row[0] >= PREFER_MARGIN_RAD
            and row[1] >= ROLL_MARGIN_RAD
        ]
    if not clear:
        for row in scored:
            if align(row) > OVERHEAD_CLEAR_DOT:
                continue
            bm = _ready_branch_margins(kin, page, points, standoff_m, q_seed, lean_rad, _heading(page, row[4]),
                                       max_branch_rad=max_branch_rad)
            if bm[0] >= PREFER_MARGIN_RAD and bm[1] >= ROLL_MARGIN_RAD:
                clear.append((*bm, row[4]))
    if not clear:
        return kept, False
    best_clear = max(row[0] for row in clear)
    return [row for row in clear if row[0] >= best_clear - HEADING_TIE_RAD], True


def _leaned_heading(kin, page, points, standoff_m: float, q_seed, prefer, lean_rad: float,
                    overhead_base: np.ndarray | None = None) -> np.ndarray | None:
    """pen_heading's choice for a curved page (its `lean_rad`)."""
    yaws = np.radians(np.arange(0.0, 360.0, 15.0))
    branch_limit: float | None = BRANCH_FLIP_RAD
    margins = _heading_margins_split(kin, page, points, standoff_m, q_seed, lean_rad, max_branch_rad=branch_limit)
    scored = [(*margins(_heading(page, yaw)), yaw) for yaw in yaws]
    best = max(least for least, _, _, _, _ in scored)
    if not np.isfinite(best):
        branch_limit = None
        margins = _heading_margins_split(kin, page, points, standoff_m, q_seed, lean_rad, max_branch_rad=None)
        scored = [(*margins(_heading(page, yaw)), yaw) for yaw in yaws]
        best = max(least for least, _, _, _, _ in scored)
    if not np.isfinite(best):
        return None
    tied = [row for row in scored if row[0] >= best - HEADING_TIE_RAD]
    most = max(row[1] for row in tied)
    kept = [row for row in tied if row[1] >= min(ROLL_MARGIN_RAD, most)]
    if most < ROLL_MARGIN_RAD:
        best_sq = max(row[2] for row in kept)
        kept = [row for row in kept if row[2] >= best_sq - HEADING_TIE_RAD]
        most_sq = max(row[3] for row in kept)
        kept = [row for row in kept if row[3] >= min(ROLL_MARGIN_RAD, most_sq)]
    overhead_dir = _overhead_plane_dir(page, overhead_base)
    rerank_clear = False
    if overhead_dir is not None and (most >= ROLL_MARGIN_RAD or best >= PREFER_MARGIN_RAD):
        kept, rerank_clear = _overhead_clear_headings(
            kin, page, points, standoff_m, q_seed, lean_rad, scored, kept, most, prefer, overhead_dir,
            max_branch_rad=branch_limit,
        )
    if prefer is not None:
        dips = heading_yaw(page, prefer)
        kept.sort(key=lambda row: abs(float(np.angle(np.exp(1j * (row[4] - dips))))))
    elif rerank_clear:
        kept.sort(key=lambda row: (-row[0], -row[1], float(_heading(page, row[4])[:3, 0] @ overhead_dir)))
    elif most < ROLL_MARGIN_RAD:
        kept.sort(key=lambda row: (row[1], row[3]), reverse=True)
    return _heading(page, kept[0][4])


def station_way(kin, motion: dict, q: np.ndarray, start: np.ndarray) -> tuple[np.ndarray | None, list]:
    """A goal's way to its start under the probe guard: up to the clearance plane (motion.yaml probe.clearance_m
    over the start, or where the tip already is when higher), across it and down, never a straight line past the
    ball. From within the CLIK margin of any revolute limit, a joint-space move to the joints
    over the start comes first (pen_up_joint_move). Returns (those joints, else None; the via points for the
    Cartesian planner). The executor moves by it, and the station calibration plans the same way to keep its
    wrist clear of the overhead camera's post."""
    q = np.asarray(q, dtype=float)
    here, goal = kin.fk(q)[:3, 3], np.asarray(start, float)[:3, 3]
    if np.linalg.norm(here - goal) <= float(motion["dispatch_drift"]["start_tolerance_m"]):
        return None, []
    z = max(float(here[2]), float(goal[2]) + float(motion["probe"]["clearance_m"]))
    margin = float(motion["clik"]["joint_limit_margin_rad"])
    r = kin.revolute
    lower, upper = np.asarray(kin.lower)[r], np.asarray(kin.upper)[r]
    if np.min(np.minimum(q[r] - lower, upper - q[r])) < margin:
        over = np.array(start, float)
        over[2, 3] = z
        return solve_ik_seeded(kin, over, q), []   # straight over the start: the planner's travel goes down onto it
    via = [np.array([here[0], here[1], z]), np.array([goal[0], goal[1], z])]
    return None, [v for i, v in enumerate(via) if np.linalg.norm(v - ([here] + via)[i]) > 1e-4]


STATION_DIP_M = 0.010   # a joint move over the start may not take the tip this far under its lower end


def station_dip(kin, traj, q_from: np.ndarray, q_to: np.ndarray) -> float | None:
    """The lowest tip z of station_way's joint move `traj` when it dips more than STATION_DIP_M under the lower of
    its ends, which the executor refuses; else None. The station calibration checks its goals by the same rule."""
    low = float(np.min(np.asarray(traj.tip)[:, 2]))
    ends = min(float(kin.fk(np.asarray(q_from, float))[2, 3]), float(kin.fk(np.asarray(q_to, float))[2, 3]))
    return low if low < ends - STATION_DIP_M else None


# Every configured joint move (pen_up_joint_move, the locate's views) also stays under these. Under the pen-up joint
# speed alone the ready move from the last locate view (0.6-0.7 rad in 1.15-1.26 s) peaked at 2.4-2.7 rad/s^2, its
# jerk stepping to 20-24 rad/s^3 as it started and stopped, and the tip rang 0.6-0.7 mm for half a second after it;
# the drop from the ready move's high pose to the standoff (0.19 rad, 50 mm toward the skin) took the 0.5 s floor,
# 4.4 rad/s^2 and a 91 rad/s^3 step. One of 2.7 s at 1.1 rad/s^2 and 4.4 rad/s^3 stopped within 0.1 mm (2026-10-20/21).
JOINT_ACCEL_RAD_S2 = 1.0
JOINT_JERK_RAD_S3 = 5.0
QUINTIC_ACCEL = 10.0 / np.sqrt(3.0)   # a quintic's peak acceleration over delta / T^2...
QUINTIC_JERK = 60.0                   # ...and its jerk as it starts and stops, over delta / T^3
# The lift-off quintic covers the largest joint's first LIFT_RAD at most LIFT_RAD_S. The rest of the way starts
# at that quintic's peak. On the earlier arm the stops carried the load at rest, with every motor near zero torque.
# Joint_3's velocity integral sat at its clamp against its 2.4 N m gravity feedforward (2.2-2.6 N m
# the other way). Lifted off, the wrist fell ahead of its reference until the loop caught it, 10-13 mrad leaving rest
# at 0.05-0.1 rad/s and 17.6-18.2 mrad at 0.3-0.5 rad/s, the tip shaking 1.2-1.8 and 3.1-3.5 mm (2-20 Hz) as it left
# (2026-10-20/21: the first locate view's swing and three 1 rad/s ones from rest).
LIFT_RAD = 0.1
LIFT_RAD_S = 0.1


def view_move(kin, motion: dict, q_from: np.ndarray, target: np.ndarray, rate_hz: float, phase: int = 2):
    """A calibration view's way (Touch MODE_VIEW): one pen_up_joint_move to the joints solve_ik_seeded finds for the
    tcp pose `target` from q_from. The executor moves by it and the calibration checks the same way. Over the
    station's way (up, across, down) a view of the roof tag took 11-23 s, its whole turn pivoting the tool about
    its tip on the rise: joints 1-4 slid at 0.15-0.18 rad/s and joint 3 rang 8 mrad at 4.5 Hz (2026-10-22)."""
    return pen_up_joint_move(kin, motion, q_from, solve_ik_seeded(kin, target, q_from), rate_hz, phase)


def pen_up_joint_move(kin, motion: dict, q_from: np.ndarray, q_to: np.ndarray, rate_hz: float, phase: int = 2):
    """Configured pen-up joint move, shared by page travel, the locate's views and station calibration."""
    lifting = list(kin.arm_model.of_roles("shoulder", "elbow"))
    resting = np.all(np.asarray(q_from, float)[lifting] - np.asarray(kin.lower)[lifting] < MARGIN_RAD)
    return joint_move(kin.joint_names, q_from, q_to, max_rad_s=float(motion["joint_speed"]["pen_up_rad_s"]),
                      rate_hz=rate_hz, kin=kin, phase=phase,
                      max_rad_s2=JOINT_ACCEL_RAD_S2, max_rad_s3=JOINT_JERK_RAD_S3, lift_rad=LIFT_RAD * resting)


def joint_move(joint_names, q_from: np.ndarray, q_to: np.ndarray, *, max_rad_s: float,
               rate_hz: float, kin=None, phase: int = 2, max_rad_s2: float | None = None,
               max_rad_s3: float | None = None, lift_rad: float = 0.0):
    """Quintic joint-space move from q_from to q_to, peak joint speed <= max_rad_s, and with them
    its acceleration <= max_rad_s2 and the jerk it starts and stops with <= max_rad_s3, sampled at rate_hz; one over
    twice `lift_rad` first lifts off its rest (LIFT_RAD).
    Returns a tatbot_motion.Trajectory (arc NaN, the given phase)."""
    from tatbot_motion import Trajectory

    q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
    delta = q_to - q_from
    peak = 15.0 / 8.0  # a quintic's peak speed over its mean speed
    span = float(np.max(np.abs(delta)))

    def seconds(part: float, rad_s: float) -> float:   # a quintic's over `part` of the way, under the caps
        return max(peak * part * span / rad_s,
                   float(np.sqrt(QUINTIC_ACCEL * part * span / max_rad_s2)) if max_rad_s2 else 0.0,
                   float(np.cbrt(QUINTIC_JERK * part * span / max_rad_s3)) if max_rad_s3 else 0.0)

    lift = lift_rad / span if span > 2.0 * lift_rad else 0.0   # the part of the way the lift-off covers
    first, main = seconds(lift, LIFT_RAD_S), max(seconds(1.0 - lift, max_rad_s), 0.5)
    duration = first / 2.0 + main
    t = np.arange(0.0, duration, 1.0 / rate_hz)
    t = np.append(t, duration) if duration - t[-1] > 1e-9 else t
    shape = rate = 0.0   # the sum of the lift-off's quintic and the rest's, which starts at the lift-off's peak
    for part, begin, length in ((lift, 0.0, first or 1.0), (1.0 - lift, first / 2.0, main)):
        s = np.clip((t - begin) / length, 0.0, 1.0)
        shape, rate = shape + part * (10 * s**3 - 15 * s**4 + 6 * s**5), rate + part * 30 * s**2 * (1 - s) ** 2 / length
    q = q_from + shape[:, None] * delta
    qd = rate[:, None] * delta
    tip = np.array([kin.fk(row)[:3, 3] for row in q]) if kin is not None else np.full((len(t), 3), np.nan)
    return Trajectory(tuple(joint_names), t, q, qd, tip, np.full(len(t), np.nan), np.full(len(t), phase, np.uint8))
