"""Offline contact planning. Keep joint continuity and evaluate passive contact under observed motion."""
from __future__ import annotations

import numpy as np

from . import plan
from .clik import PlanError, SlowPlanError

PERSON_KNOTS = 20         # 0.2 s of a scan's slow motion


def preflight_fans(ops, *, q_seed, kin, motion, base_from_page, heading_rad, speed_m_s, surface=None, near=None):
    """Check a fixed sequence from the actual ready joints. No reseeding, sending or partial plans.

    Use after resource selection, with the selected pen mode and the same surface as plan_op. A
    new setup, touch or measurement that changes these inputs needs a new preflight. An aim decided
    at run time cannot be checked as a fixed sequence. `near(joints)` (Guard.person_gap_m) adds how close the
    sequence comes to the person, "person_m", read every PERSON_KNOTS.
    """
    if (not ops or any(op.get("op") != "probe_fan" or op.get("aim_from") for op in ops)
            or len({op.get("resource_id") for op in ops}) != 1):
        raise ValueError("expected consecutive fixed probe fans for one resource")
    q, person = np.asarray(q_seed, float), float("inf")
    if q.shape != (kin.n,) or not np.isfinite(q).all():
        raise ValueError("expected finite ready joints")
    rows = []
    for op in ops:
        try:
            trajectory = plan.plan_op(op, q_seed=q, kin=kin, motion=motion, base_from_page=base_from_page,
                                      speed_m_s=speed_m_s, heading_rad=heading_rad, surface=surface)
        except PlanError as error:
            return {"complete": False, "rows": rows, "refused": op["id"], "reason": str(error),
                    "slow": isinstance(error, SlowPlanError)}
        gap = np.minimum(trajectory.q - kin.lower, kin.upper - trajectory.q)
        joint = int(np.argmin(gap.min(axis=0)))
        rows.append({"op": op["id"], "knots": len(trajectory.q), "seconds": trajectory.duration_s,
                     "limit_joint": kin.joint_names[joint], "urdf_margin_rad": float(gap.min()),
                     "end_q": trajectory.q[-1].tolist()})
        q = trajectory.q[-1]
        person = person if near is None else min(person, near(trajectory.q[::PERSON_KNOTS]))
    return {"complete": True, "rows": rows, "person_m": person}


def contact_trace(rows):
    """Elapsed seconds, skin recession (positive away, mm), observed fraction of coupled lens lines."""
    trace = np.asarray(rows, dtype=float)
    if (trace.ndim != 2 or trace.shape[1] != 3 or len(trace) < 2 or not np.isfinite(trace).all()
            or np.any(np.diff(trace[:, 0]) <= 0) or np.any((trace[:, 2] < 0) | (trace[:, 2] > 1))):
        raise ValueError("expected increasing finite [seconds, recession_mm, line_fraction] observations")
    return trace


def stress_contact(height_s_mm, tolerance_mm, observations):
    """Score a stationary page under measured normal shifts. Never change the planned depth.

    Start at each recorded station with enough subsequent observations to cover the actual
    path duration. Register once at the start. Keep missing surface samples in the denominator.
    Also score the same paths with ideal registration at each pass and during observed contact
    fade (weight by missing line fraction). The latter is a sensitivity test, not acoustic yield.
    """
    trace = contact_trace(observations)
    time, height = np.asarray(height_s_mm, dtype=float).T
    if (not len(time) or not np.isfinite(time).all() or np.any(np.diff(time) <= 0)
            or not np.isfinite(tolerance_mm) or tolerance_mm < 0):
        raise ValueError("expected ordered contact samples and nonnegative tolerance")
    elapsed = time - time[0]
    t, shift, fraction = trace.T
    starts = t[t + elapsed[-1] <= t[-1]]
    if not len(starts):
        raise ValueError("tracking trace shorter than the contact sequence")
    grid = starts[:, None] + elapsed
    drift = np.interp(grid, t, shift)
    lost = 1. - np.interp(grid, t, fraction)
    # Contact screens sample at 100 Hz. A gap means the tool left the draw phase.
    indices = np.arange(len(time))
    first = np.maximum.accumulate(np.where(np.diff(time, prepend=time[0]) > .015, indices, 0))

    def coupled(reference):
        gap = height + (drift - reference)
        return (gap >= -tolerance_mm) & (gap <= 1.)

    held = coupled(drift[:, :1])
    reset = coupled(drift[:, first])
    return {"windows": len(starts), "held": float(held.mean()), "worst": float(held.mean(axis=1).min()),
            "during_fade": float(np.average(held, weights=lost)) if lost.sum() else float(held.mean()),
            "per_pass": float(reset.mean())}
