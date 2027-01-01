"""Build the convex trial once for both planning and execution. No action client calls here."""
from __future__ import annotations

import copy
import math

import numpy as np
from tatbot_contracts import convex_calibration as limits
from tatbot_motion import station

from tatbot_calib import convex_lens as lens_model
from tatbot_calib import halo


def arc(lens, heading, yaw_deg, tilt_deg, ball, delta):
    """Plans in installed TCP coordinates, even when the apex projects farther."""
    yaw = heading + math.radians(yaw_deg)
    rot = halo.tool_pose(np.zeros(3), yaw, math.radians(tilt_deg), yaw - math.pi / 2)[:3, :3]
    xs, ys = lens_model.default_offsets(lens)
    if tilt_deg:
        offsets = [(x * 0.8, 0.) for x in xs]
    else:
        # A small lateral seat error swings across the narrow lens as the
        # wrist turns. Reserve another millimetre at the rotated headings.
        span = .75 if yaw_deg else 1.
        offsets = [(x, 0.) for x in xs] + [(0., span * y) for y in ys if y]
    return lens_model.vertical_touches(ball, rot, lens, offsets, tip_delta_m=delta)


def _check_extension(cal, plans, extension):
    """Also check the inclined nose in the apparent station frame.

    Upright, the extension cancels the apparent ball height shift. When tilted
    it swings laterally. The runner still checks each original route and FK.
    """
    zones = cal.zones()
    for plan in plans:
        axis = plan.start[:3, 2]
        offset = extension * (axis + [0., 0., 1.])
        start = plan.start[:3, 3] + offset
        end = start + plan.envelope_m(cal.motion) * plan.direction
        cal.floor_check(plan.label, [None, start, end], axis)
        route = [start + [0., 0., cal.clearance_m], start, end]
        part = halo.meets(route, axis, zones, cal.halo, cal.wall_floor())
        if part is not None:
            raise ValueError(f"inclined lens would meet {part}")


def search(cal):
    """Upright touches from above the ball to FIX_HEIGHT_M under the lowest the overhead puts it. The first that trips
    ends it, so a palette whose tag and depth disagree is found by the lens itself. Each that met nothing lowers
    cal.ball, and the station's parts with it: the palette stands under where the lens has been."""
    step = float(cal.motion["touch"]["slow_above_m"])
    travel = float(cal.motion["touch"]["max_travel_m"]) - float(cal.motion["probe"]["axial_cap_m"])
    rot = halo.tool_pose(np.zeros(3), cal.heading)[:3, :3]
    opening = np.array(cal.ball, float)
    lowest = station.ball_heights(cal.fix, both=True)[0] - float(cal.fix.ball[2]) - station.FIX_HEIGHT_M
    for above in [*np.arange(travel - step, 0., -step), *np.arange(0., lowest, -station.FIX_HEIGHT_M), lowest]:
        aimed = opening + [0., 0., above]
        yield lens_model.vertical_touches(aimed, rot, cal.halo, [(0., 0.)], standoff_m=step)[0]
        cal.ball = np.minimum(cal.ball, aimed)


def check_search(cal, group, q):
    """Every touch of the search in turn, each with the palette where the ones before it would have left it."""
    trial = at_height(cal, cal.ball)
    trial.floor_z = cal.floor_z
    for plan in search(trial):
        q = check_groups(trial, [(group, [plan])], 0., q)
    return q


def grid(cal, apparent, quick):
    lens = cal.halo
    dx, dy = 0.15 * lens.lens_chord_x_m, 0.12 * lens.lens_width_y_m
    offsets = [(x, y) for x in (-dx, 0., dx) for y in (-dy, 0., dy) if x or y]
    if quick:
        offsets = [(0., 0.), (0., 0.)]
    return lens_model.vertical_touches(apparent, halo.tool_pose(np.zeros(3), cal.heading)[:3, :3], lens, offsets)


def groups(cal, mode, height):
    """The last tilted arc is a holdout. Never feed it to the solver."""
    ball = cal.ball.copy()
    ball[2] = height
    delta = cal.ball - ball
    for yaw, angle in limits.HEADINGS:
        for tilt in ((0., angle) if mode == "tilts" else (0.,)):
            yield limits.group_name(yaw, tilt), arc(cal.halo, cal.heading, yaw, tilt, ball, delta)
        if mode == "station":
            return
    if mode == "tilts":
        yield "convex verification", arc(cal.halo, cal.heading, 0., limits.VERIFY_TILT_DEG, ball, delta)


def check_envelopes(cal, batches, extension):
    # Check every inclined envelope first, including the independent verification.
    # A blocked last arc must cost no probe touches.
    for _, plans in batches:
        if plans[0].start[2, 2] > -.999:
            _check_extension(cal, plans, extension)


def check_groups(cal, batches, extension, q):
    check_envelopes(cal, batches, extension)
    for group, plans in batches:
        for plan in plans:
            try:
                q = cal.check_touch(plan, 0., q, preview=True)
            except RuntimeError as error:
                raise ValueError(f"{group} preflight: {error}") from error
    return q


def centered(cal, mode, height, q):
    batches = list(groups(cal, mode, height))
    check_groups(cal, batches, cal.ball[2] - height, q)
    return batches


def at_height(cal, ball):
    trial = copy.copy(cal)
    trial.ball = ball
    trial.floor_z = max(trial.floor_z, ball[2] - .015)
    return trial


def _extensions(cal, errors):
    """Survey inclined envelopes across the search range before the more expensive IK."""
    step = cal.motion["touch"]["slow_above_m"]
    travel = cal.motion["touch"]["max_travel_m"] - cal.motion["probe"]["axial_cap_m"]
    clear = []
    for dz in [0., *np.arange(step, travel, step), travel]:
        trial = at_height(cal, cal.ball + [0., 0., dz])
        try:
            check_envelopes(trial, groups(trial, "tilts", cal.ball[2]), dz)
            clear.append(dz)
        except (ValueError, RuntimeError) as error:
            errors.append(f"{dz*1000:+g} mm: {error}")
    cal.say(f"Convex envelope samples clear at {[round(z*1000, 2) for z in clear]} mm extension")
    return clear


def preview(cal, mode):
    """Screen possible search outcomes before sending the first touch.

    Ball height is unknown until the first slow hit. A low projection can
    preclude a tilt on floor clearance alone. Check the entire sequence at a
    feasible search height, then replan with observed height and centred XY.
    """
    errors = []
    heights = _extensions(cal, errors) if mode == "tilts" else [0.]
    q = check_search(cal, "convex search", cal.rig.joints())
    for dz in heights:
        try:
            ball = cal.ball + [0., 0., dz]
            # As in execution, keep the opening station frame through the grid.
            after = check_groups(cal, [("convex grid", grid(cal, ball, mode == "verify"))], 0., q)
            if mode != "verify":
                centered(at_height(cal, ball), mode, cal.ball[2], after)
            return
        except (ValueError, RuntimeError) as error:
            errors.append(str(error))
    raise ValueError("no clear convex sequence: " + " / ".join(dict.fromkeys(errors)))
