"""The flat acoustic lens of a linear ultrasound head on the station probe: its length and its lean along the array.

A linear head's face is soft, and the station's 2 mm ball loads one point of it with the probe's whole trigger force.
So this measures with TOUCHES contacts and no more: one that finds the face's middle, one near each end of the array,
and the middle again. The convex lens's arcs (convex_tilt) press 48 times.

All of them are upright, straight down and at the probe's slow feed. A flat face has no apex, so they say nothing of
where the tip stands across its axis: the installed offset stays. They are aimed at the ball where the wrist cameras
saw it (aim): the overhead camera reads the palette nearer than it is, along its own slanted view, which puts the ball
some 9 mm aside as well as high. They give the sum of the face's length and the
ball's height, so the length comes from the ball as the wrist cameras saw it (convex_reference.read_pair), and without
that reference the run reports the lean alone.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np
from tatbot_contracts import flat_calibration as limits
from tatbot_motion import station

from tatbot_calib import convex_lens, convex_plan, convex_reference, halo

# A face leaning past about 5 degrees meets the ball farther down at one end than its plan expects, so a touch that met
# nothing is tried once more this much deeper, at the same slow feed and under the same contact guard. The search for the
# first contact is not: its own starts already step down to where it ends.
LEAN_REACH_M = 0.003


@dataclass(frozen=True)
class FlatLens(halo.Enveloped):
    """A flat lens on the end of a probe's nose, in metres. `lens_chord_x_m` is the array's length along mount x and
    `lens_width_y_m` its elevation along y: the names the station code reads off a convex lens."""
    lens_chord_x_m: float
    lens_width_y_m: float
    apex_clearance_m: float    # how far over its expected contact each touch starts
    envelope: tuple = ()       # ((h, r), ...): outside radius r, h up the axis from the face

    @classmethod
    def from_datasheet(cls, calibration: dict, profile=()) -> FlatLens:
        names = ("lens_chord_x_m", "lens_width_y_m", "apex_clearance_m")
        missing = [name for name in names if calibration.get(name) is None]
        if missing:
            raise ValueError("the flat lens lacks " + ", ".join(f"calibration.{name}" for name in missing))
        chord, width, clearance = (float(calibration[name]) for name in names)
        if not (chord > 0.0 and width > 0.0 and clearance > 0.0):
            raise ValueError(f"flat lens dimensions out of range: {chord}, {width}, {clearance}")
        end = float(profile[-1][0]) if profile else 0.0
        return cls(chord, width, clearance, tuple(sorted((end - float(z), float(r)) for z, r in profile)))

    hole_takes_ball = False    # a solid face: no bore the station's ball can enter (program.Calibration.touch)

    @property
    def wall_radius_m(self) -> float:
        return 0.5 * max(self.lens_chord_x_m, self.lens_width_y_m)

    def sag_m(self, dx_m: float, dy_m: float = 0.0) -> float:
        return 0.0


def ends(lens: FlatLens) -> tuple[float, float]:
    """The two touches' places along the array: well inside it, so a seat a few millimetres off stays on the lens."""
    reach = limits.END_SHARE * lens.lens_chord_x_m
    return -reach, reach


def _rotation(cal) -> np.ndarray:
    return halo.tool_pose(np.zeros(3), cal.heading)[:3, :3]


def _plans(cal, ball) -> list[halo.TouchPlan]:
    """An end, the other end, and the middle again, over a ball whose height the first contact has shown."""
    low, high = ends(cal.halo)
    return convex_lens.vertical_touches(ball, _rotation(cal), cal.halo, [(low, 0.0), (high, 0.0), (0.0, 0.0)],
                                        standoff_m=limits.NEAR_M, kind="face")


def _press(cal, plan) -> np.ndarray | None:
    """One guarded slow touch: the mount's pose at the trigger, or None when the ball was not met."""
    result = cal.touch(plan, "flat lens", (0.0, LEAN_REACH_M) if plan.kind == "face" else (0.0,))
    if result is None or not result["tripped"]:
        return None
    if result["message"] != "touched":
        raise ValueError(f"{plan.label}: expected a slow contact, got {result['message']}")
    return cal.kin.frame(np.asarray(result["joints"]), f"{cal.arm}/tool_mount")


def _search(cal) -> np.ndarray:
    """The first contact, from the highest start down: each start stands under the last one's end, so the face comes
    to the ball at the slow feed wherever the ball stands within the station fix's own error."""
    for plan in convex_plan.search(cal):
        mount = _press(cal, plan)
        if mount is not None:
            return mount
    seen = {"ball_m", "across_m"} & set(cal.optical_ball)   # aimed by the wrist cameras: then it is not the aim
    unseen = "" if seen else f"; {cal.optical_ball.get('unavailable', 'the wrist cameras did not see the ball')}"
    raise ValueError(f"no contact within the guarded station search{unseen}")


MAX_ASIDE_M = 0.020   # the wrist cameras' ball this far aside of the overhead's is no ranging error of the overhead's


def aim(cal) -> None:
    """Put the ball, and the station's parts with it, where both wrist cameras saw it across the table, also when they
    differ over its height (2026-12-28: that threw their place away too, and the lens, 8 mm wide, came down 5 mm beside
    the ball). Its height stays the overhead fix's: the search comes down onto it from above whichever is right. Without
    their reading the overhead's place stands, unless they read it and it has moved since."""
    convex_reference.require_still(cal.optical_ball)
    seen = cal.optical_ball.get("ball_m") or cal.optical_ball.get("across_m")
    if seen is None:
        return
    aside = np.asarray(seen, float)[:2] - cal.ball[:2]
    if not np.linalg.norm(aside) <= MAX_ASIDE_M:
        raise ValueError(f"the wrist cameras put the ball {np.linalg.norm(aside) * 1000:.0f} mm aside of where the overhead "
                         f"camera does (limit {MAX_ASIDE_M * 1000:.0f} mm)")
    cal.ball = cal.ball + [*aside, 0.0]
    cal.say(f"flat lens: aimed where the wrist cameras see the ball, {np.round(aside * 1000, 1).tolist()} mm across from "
            "the station fix's")


def preview(cal) -> None:
    """Refuse a blocked or unreachable touch before the first contact, over the ball heights the search may find.
    The ends are entered from the middle contact at the same height, as the run enters them: the lens is only as low
    as the palette it met (2026-12-27: from the lowest search pose, a higher palette's tag plate blocked every end)."""
    convex_plan.check_search(cal, "flat search", cal.rig.joints())
    lowest, highest = (z - float(cal.fix.ball[2]) for z in station.ball_heights(cal.fix, both=True))
    for dz in (lowest - limits.FIX_HEIGHT_M, 0.0, highest + limits.FIX_HEIGHT_M):
        trial = convex_plan.at_height(cal, cal.ball + [0.0, 0.0, dz])
        *ends_, middle = _plans(trial, trial.ball)
        convex_plan.check_groups(trial, [("flat face", [middle, *ends_, middle])], 0.0, cal.rig.joints())


def solve(cal, mounts: list[np.ndarray]) -> dict:
    """The lean along the array, how well the middle repeats, and the length when the wrist cameras saw the ball."""
    first, low, high, again = (float(mount[2, 3]) for mount in mounts)
    at = ends(cal.halo)
    # over the ball a longer spot of the face holds the mount higher
    fit = {"lean_x_rad": math.atan2(high - low, at[1] - at[0]), "repeat_m": abs(again - first),
           "flat_miss_m": 0.5 * (low + high) - 0.5 * (first + again)}
    reference = cal.optical_ball
    if "ball_m" in reference:
        readings = []
        for mount in (mounts[0], mounts[3]):
            point = mount[:3, :3].T @ (np.asarray(reference["ball_m"], float) - mount[:3, 3])
            if not (abs(point[0] - cal.tip0[0]) < cal.halo.lens_chord_x_m / 2
                    and abs(point[1] - cal.tip0[1]) < cal.halo.lens_width_y_m / 2 and np.isfinite(point[2])):
                raise ValueError("the ball the wrist cameras saw stands off the lens: check the head's seat")
            readings.append(float(point[2] - halo.BALL_RADIUS_M))
        fit.update(length_m=float(np.mean(readings)), length_source=limits.LENGTH_SOURCE,
                   length_sigma_m=reference["height_sigma_m"], cameras_apart=reference["cameras_apart"],
                   reference_runs=reference["runs"])
    return fit


def acquire(cal) -> dict:
    """The whole measurement: aim, preview everything, find the face, then the three touches from just over it."""
    aim(cal)
    preview(cal)
    first = _search(cal)
    seen = cal.ball.copy()
    seen[2] = (first @ np.r_[cal.tip0, 1.0])[2] - halo.BALL_RADIUS_M
    cal.say(f"flat lens: first contact {(seen[2] - cal.fix.ball[2]) * 1000:+.2f} mm from the station fix's ball")
    trial = convex_plan.at_height(cal, seen)
    mounts = [first]
    for plan in _plans(trial, seen):
        mount = _press(trial, plan)
        if mount is None:
            raise ValueError(f"{plan.label}: the face did not meet the ball where its middle did")
        mounts.append(mount)
    fit = solve(cal, mounts)
    fit["contacts"] = len(mounts)
    (cal.run.dir / "flat-lens.json").write_text(json.dumps(
        {"fit": fit, "mounts": [m.tolist() for m in mounts], "station": cal.fix.as_dict(),
         "installed_m": cal.tip0.tolist(), "installed": convex_reference.installed(cal),
         "reference": cal.optical_ball}, indent=1, allow_nan=False) + "\n")
    return fit
