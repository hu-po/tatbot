"""The fitted tool's tip, contact-free: joint 7 turned, and the tool tilted, under the palette camera (ros/README.md
section 7).

The arm sights the tool upright SIGHT_OVER_M over the station's ball, at the yaw whose turns the camera sees best,
measures in that still how far over the ball's top the tip really stands, and comes down to park it PARK_OVER_M over
it (settle_park); it holds there for small known translations (they give the camera its scale, orientation and depth) and for turns of
joint 7 alone. At each hold the operator's CLI takes a still on the palette camera's node (`ask_still`); the pen's
working tip is found in it, and the ball, which stands still, marks the camera's drift. One least-squares fit in the
image, a pinhole at the nominal focal length and the tip across its axis, then explains every still.

The tool lies nearly on joint 7's axis. Its turns sweep the small circle made by its offset across that axis,
which the wider span for an axial tip (turn_set) measures. Only the turn targets are computed by FK with joint 7
varied from the park joints. The planner may move other joints to reach them, so the fit uses the measured joints
at each hold.

The tilts see the length. Each holds the installed tip where the park put it and turns the tool TILTS_DEG about it,
about the camera's line of sight: a working tip that stands off the installed one swings across the camera by the
tilt times that offset (2 mm at 10 deg for 12 mm), so with them the fit frees the tip's length. Joint 7 could not:
its axis is fixed in the mount, so turns at any park leave the same direction unseen, and a second joint's turns
swing the tip 4 mm a degree. A tilt moves every joint a few degrees, and their offsets enter only through the arm's
Jacobian changing over it (~0.5 mm at the tip for half a degree off over 12 degrees). On 2026-10-22 the 3RL's tip
stood 12.6 mm shorter in the wrist camera than the installed length, which no turn could see.

The tip is what is in focus: the lens is set at the ball, so the pen is sharp and whatever stands behind the station
is blurred (on 2026-10-22 a person behind it moved between the stills, and the pen's change against the lifted still
ran out of its window). It ends where its width falls under END_FRACTION of the tool's end across, so a needle
standing out of a cartridge's tube is not taken for the tube's end, the tcp. Each sweep hold uses the probe guard. For
a shift, turn or tilt, MODE_VIEW is used if the joint move plans, passes the floor and available collision checks,
keeps the tool envelope at least 3 mm (BALL_CLEAR_M) from the ball at every sampled pose, and clears the station parts
between samples. Otherwise the sweep checks the station route and requires 3 mm (BALL_CLEAR_M) of ball clearance at the
destination before sending MODE_MOVE. The turns and the tilts go only when the park's still leaves the tip TURN_CLEAR_M
over the ball's top under the lowest of them. The run writes holds.jsonl, stills/, candidate.json and report.md;
`tatbot ros calib apply --run ID` adopts the tip.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from tatbot_description.transforms import rpy_matrix

from tatbot_calib import halo, program, reach, square, station
from tatbot_calib.tool import ToolRefusedError, fitted_tool

PARK_OVER_M = 0.006       # the tip over the ball's top at the park, as the palette camera measures it (settle_park); the
                          # turns take the tip down up to 1.4 mm
# Before the park the arm stands the tip SIGHT_OVER_M over the fix's ball top by its own tool, and the camera measures
# how far over the ball's top it really stands: a tool re-seated in its cradle can stand many millimetres off its
# installed length (the 3RL in R7's cradle stood ~7 mm lower than modelled and parked 1 mm under the ball's top and 1 mm
# before it, 2026-11-08), and the fix is good to 2 mm in height. The camera's scale at the tip comes from the arm's own
# step, a still SIGHT_STEP_M higher first, not from the nominal camera (5 % off in its focal length takes 1 mm off a
# 20 mm sighting); a step it sees outside SIGHT_SCALE of its length is a misread. The lower sighting, which sets
# the height, must find the tip in focus: one found only by its change can be a rigid part higher up the pen, which the
# step cannot tell from its end (2026-11-09: a park 3.5 mm off the lens's plane blurred the tube, the change broke at
# the cartridge's clear grip 13 mm up at both sightings, and the arm came down until the probe tripped). The park's
# still, in focus too, must see the drop at the step's scale within PARK_SCALE_AGREE, which a lower sighting's end
# misread by a millimetre and a half fails before any turn is sent. A sighting that leaves under PARK_OVER_M, or wants
# more than MAX_DROP_M down, stops the run.
# The step itself is the pen's detail in focus found again in the lower still (find_step), not the difference of the two
# stills' ends: where the pen's end stands against a bright backdrop its focus fades a few tenths of a millimetre short
# of the tube's end, and against a dark one runs as far past it, so two sightings on different backdrops read a clear
# 3RL's 6 mm step as 5.3 (2026-11-20, a white bottle behind the probe under the lower sighting only: the scale 0.876 and
# 0.922 by the ends, 0.980 and 0.974 by the detail, against 0.973-0.987 by the detail over six good runs, whose ends
# read 0.973-1.072). STEP_WINDOW_M of the pen over the upper sighting's end is searched for within STEP_SEARCH of the
# predicted step; a match under STEP_MIN_SCORE (normalized: 0.63-0.91 over those runs, 0.10-0.16 for a still with no
# pen there) is a misread.
STEP_WINDOW_M = (0.008, 0.0005, 0.0018)   # over, under and across the end
STEP_SEARCH = 0.35        # of the predicted step, either way: SIGHT_SCALE's span
STEP_MIN_SCORE = 0.4
# A lower sighting whose tip is not in focus stands off the ball's plane along the camera's line of sight (the lens is
# focused at the ball): the arm steps the sighting along that line by FOCUS_STEPS_M until the tip is sharp, and the
# station's place moves with it. On 2026-11-09 a station placed 3.5 mm off along it, by the overhead or by a touch that
# met the stylus under the ball, blurred the tube three times.
FOCUS_STEPS_M = (0.001, -0.001, 0.002, -0.002, 0.003, -0.003, 0.004, -0.004, 0.005, -0.005)
SIGHT_OVER_M = 0.020
SIGHT_STEP_M = 0.006
SIGHT_SCALE = (0.7, 1.3)
PARK_SCALE_AGREE = 0.1
MAX_DROP_M = 0.030
SHIFT_M = 0.003           # the translations: across the camera's line of sight both ways, up, and along it
# The turns of the wrist's last joint (turn_set). The wider span (ON_AXIS_TURNS_DEG) is used when the installed tip
# radius is below ON_AXIS_M. The narrower span (TURNS_DEG) limits the excursion of an offset tip. R7 kept joint 7 to
# -80..+85 when these were chosen (+-108 since 2026-11-23), so
# the park must leave the turns room both ways: over the merged palette's ball the plannable parks put joint 7 at
# +39..-67 deg (yaws 0..+105), and +-60 fits those at yaws +30 and +45 (+8, -7 deg) where +-75 fitted none (2026-11-08).
TURNS_DEG = tuple(range(-30, 31, 6))
ON_AXIS_M = 0.003
ON_AXIS_TURNS_DEG = tuple(range(-60, 61, 12))
TILTS_DEG = (-12, -6, 6, 12)   # the tool about the installed tip, about the camera's line of sight
TIP_DOUBT_M = 0.015       # how far the working tip may stand off the installed one before the tilts measure it: a tilt
                          # swings it down by this times the tilt's sine at most
END_FRACTION = 0.9        # the tip is where the in-focus pen's width falls under this much of the tool's end across
EMPTY_UP_M = 0.025         # the reference still: the pen this far over the sightings, out of the search's window
MOVED_WINDOW_M = (0.016, 0.010, 0.010)   # find_tip_moved's window over, under and across the prediction
SHARP_STEP_M, SHARP_DOWN_M = 0.002, 0.016   # find_tip_sharp_down: the prediction stepped down the pen
MOVED_MIN = 18.0           # a change in colour under this (0-441) is not the pen
MOVED_GROW_K = 4.0         # ... unless it joins the pen's sure change and stands this many noises over the median:
                           # a dark tube in a dim room changed 20-25 over a speckled one (2026-10-22, the region broke)
MOVED_NEEDLE_M = 0.00015   # the needle's group is ~0.3 mm across; a changed row narrower than half that is not it
MOVED_END_M = 0.0004       # its middle across over this much of its end
AGREE_M = 0.004            # two finders that see the pen's end stand within this along it (pick_end)
BALL_SEEN_M = 0.0005       # the first still shows the ball's top within this of the lifted still's (Sweep.first)
TIP_BY = {"focus": "", "change": ", by its change against the lifted still", "contrast": ", by the metal's contrast"}
# A wide end (a ring around a hole the ball could enter: Halo.hole_takes_ball, the removal wand's 18 mm chrome ring)
# is read by its silhouette (find_end_wide): what is both in focus and changed against the lifted still, closed into
# one region. Polished metal shows the room, so no one detail on it is the tool's: the narrow tip's finder took a
# highlight inside the ring 2 mm over its end, and the step's detail matched 0.40 between two sightings (2026-11-27).
# Its change alone joined a person moving behind the station, and three turns of a run went unread; its focus alone
# joined the edge of a tripod standing blurred behind it, 2.5 mm under its end at one sighting. A backdrop that
# stands still has not changed, and one that moves is not sharp. The silhouette's end row is one at least
# WIDE_MIN_FRACTION of the ring across, and its middle across lies between its sides over WIDE_BAND_M of its end:
# the lowest point of a flat end seen edge-on moves millimetres across for a degree of lean.
SILHOUETTE = "silhouette"
TIP_BY[SILHOUETTE] = ", by its silhouette"
WIDE_MIN_FRACTION = 0.25
WIDE_BAND_M = 0.003
WIDE_CLOSE_M = 0.0005      # each mask closed over this much: a smooth reflection between two edges is the tool's. Over
                           # 1 mm the closings bridged the ring to specks of a lit edge 1.4 mm under it, and a sighting
                           # read 90 px low or not by where its window stood; over 0.3-0.7 mm the stills of four runs
                           # read within 7 px from any window (2026-11-27)
RIM_SAMPLES = 360
YAWS_DEG = tuple(range(-180, 180, 15))
# For the horizontal palette camera, the 1e-4 rad park IK tolerance can raise seen() by at most 3.6e-8
# over either turn set (the out-of-plane component enters the squared singular value quadratically).
PARK_SCORE_TIE = 1e-7
SETTLE_S = 1.0
BALL_CLEAR_M = 0.003      # planned: each hold keeps the tool's envelope this far off the fix's ball
TURN_CLEAR_M = 0.002      # measured: the park's still must leave the lowest turn's tip this far over the ball's top
# The palette camera's stills (rpicam-still at full resolution) and focal length: the 2 mm ball spans 125 px from
# 122 mm (2026-10-02). The fit takes the camera's depth from the translations, so this only sizes the perspective.
SIZE = (9248, 6944)
FOCAL_PX = 7560.0
LENS_FROM_OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])   # x forward, z up -> z forward
# The detector's strip about the predicted tip: the body (4 mm across) above it, the background beside it, and no
# more under it than the ball's top lies (PARK_OVER_M less the prediction's millimetre).
UP_M, DOWN_M = 0.009, 0.0025
CONE_HALF_M = 0.0009      # the metal tip is 1.6 mm across where it leaves the body


def turn_tool(model, q, deg: float) -> np.ndarray:
    """The park joints with joint 7 turned by `deg`."""
    q = np.array(q, float)
    q[model.wrist[-1]] += math.radians(deg)
    return q


def turn_set(kin, tip0) -> tuple[int, ...]:
    """The sweep's turns in degrees (above), by the installed tip's radius about the joint's axis in the arm's
    description: the same at any joints."""
    q, tip0 = np.array(kin.arm_model.rest, float), np.asarray(tip0, float)

    def tip(joints):
        mount = kin.frame(joints, f"{kin.arm}/tool_mount")
        return mount[:3, :3] @ tip0 + mount[:3, 3]

    radius = np.linalg.norm(tip(turn_tool(kin.arm_model, q, 1.0)) - tip(q)) / (2.0 * math.sin(math.radians(0.5)))
    return ON_AXIS_TURNS_DEG if radius < ON_AXIS_M else TURNS_DEG


@dataclass
class Camera:
    """A pinhole: base -> optical frame (R, T), focal length and principal point in pixels."""
    R: np.ndarray
    T: np.ndarray
    f: float
    c: np.ndarray

    def project(self, points) -> np.ndarray:
        p = np.atleast_2d(points) @ self.R.T + self.T
        return self.f * p[:, :2] / p[:, 2:3] + self.c

    def depth(self, point) -> float:
        return float((self.R @ point + self.T)[2])

    def moved(self, x) -> Camera:
        """Turned by the rotation vector x[:3] about its own centre, then moved x[3:6] in its own frame."""
        turn = Rotation.from_rotvec(x[:3]).as_matrix()
        return Camera(turn @ self.R, turn @ self.T + x[3:6], self.f, self.c)


def nominal_camera(base_from_palette, urdf: Path) -> Camera:
    """The palette camera where the station fix and the palette's URDF put its lens frame (+x along its line of sight,
    +z up): the optical frame looks along +x, image right along -y, image down along -z. ValueError on a palette that
    carries no camera (only merged palette v9 does)."""
    import xml.etree.ElementTree as ET

    joint = next((j for j in ET.parse(urdf).getroot().iter("joint") if j.find("child").get("link") == "palette_camera"),
                 None)
    if joint is None:
        raise ValueError(f"{Path(urdf).name}: this palette carries no camera; the camera sweep needs one that does "
                         "(tatbot ros palette fit merged_palette_v9)")
    origin = joint.find("origin")
    lens = np.asarray(base_from_palette, float) @ rpy_matrix([float(v) for v in origin.get("xyz").split()],
                                                             [float(v) for v in origin.get("rpy", "0 0 0").split()])
    rotation = (lens[:3, :3] @ LENS_FROM_OPTICAL).T
    return Camera(rotation, -rotation @ lens[:3, 3], FOCAL_PX, np.array(SIZE, float) / 2.0)


# --- the stills ---------------------------------------------------------------------------------
def _strip(image, origin, down, px, up_m, down_m, half_m):
    """The image resampled along the pen (float BGR): row s runs `down` from `origin`, column w to its right, in
    pixels, from up_m over origin to down_m under it and half_m to each side. Returns (strip, s, w, across)."""
    import cv2

    down = np.asarray(down, float) / np.linalg.norm(down)
    across = np.array([down[1], -down[0]])
    s = np.arange(-round(up_m * px), round(down_m * px) + 1.0)
    w = np.arange(-round(half_m * px), round(half_m * px) + 1.0)
    grid = (np.asarray(origin, float) + s[:, None, None] * down + w[None, :, None] * across).astype(np.float32)
    strip = cv2.remap(image, grid[..., 0].copy(), grid[..., 1].copy(), cv2.INTER_LINEAR)
    return strip.astype(np.float32), s, w, across


def _deviation(strip, w, px, band_m):
    """Each sample's colour distance from its row's background, a line across the row through the columns past
    band_m (a lamp's or a screen's blur behind the pen drops out); and the noise, from those columns' own."""
    import cv2

    strip = cv2.GaussianBlur(strip, (0, 0), 2.0)
    outer = np.abs(w) >= band_m * px
    basis = np.stack([np.ones_like(w), w / px], axis=1)
    coef = np.einsum("ij,sjc->sic", np.linalg.pinv(basis[outer]), strip[:, outer])
    dev = np.linalg.norm(strip - np.einsum("wi,sic->swc", basis, coef), axis=2)
    rest = dev[:, outer]
    return dev, float(np.median(rest)), max(1.0, 1.4826 * float(np.median(np.abs(rest - np.median(rest)))))


def _body(image, near, down, px):
    """The pen body's axis by the predicted tip `near`: its middle across the strip 7.5 and 4.75 mm over near, both
    well up the body; (its point level with near, its image direction), or None without a pen."""
    strip, s, w, across = _strip(image, near, down, px, UP_M, 0.0, 0.0045)
    dev, floor, _ = _deviation(strip, w, px, 0.0036)
    middles = []
    for rows in (s < -0.006 * px, (s >= -0.006 * px) & (s < -0.0035 * px)):
        profile = dev[rows].mean(axis=0)
        if profile.max() < floor + 20.0:
            return None
        inside = np.flatnonzero(profile > (floor + profile.max()) / 2.0)
        middles.append((w[inside[0]] + w[inside[-1]]) / 2.0)
    slope = (middles[1] - middles[0]) / (0.00275 * px)
    down = np.asarray(down, float) / np.linalg.norm(down) + slope * across
    return np.asarray(near, float) + (middles[1] + slope * 0.00475 * px) * across, down / np.linalg.norm(down)


def find_tip(image, near, down, px) -> np.ndarray | None:
    """The pen's working tip (u, v) in a still, by the predicted tip `near`, the pen running along `down` (image)
    toward it, px pixels per metre there; None without a pen. The body sets the search's axis; the tip is where the
    metal's contrast over its row's background falls through half way to the background under it, and its middle
    across is the metal's own over the last half millimetre."""
    body = _body(image, near, down, px)
    if body is None:
        return None
    centre, down = body
    strip, s, w, across = _strip(image, centre, down, px, UP_M, DOWN_M, 0.0032)
    dev, floor, noise = _deviation(strip, w, px, 0.0026)
    cone, mm = np.abs(w) <= CONE_HALF_M * px, px / 1000.0
    central = dev[:, cone].max(axis=1)
    pen = central > floor + 10.0 * noise
    first = int(np.argmax(pen))
    if not pen[first] or first > 3.0 * mm or pen[first:].all():
        return None                      # no body near the strip's top, or no end to it inside
    low = first + int(np.argmin(pen[first:])) - 1
    upper = central[max(0, low - round(mm)):max(1, low - round(0.3 * mm))]
    level = (np.median(upper) + np.median(central[low + 1:])) / 2.0
    if np.median(upper) < floor + 12.0 * noise:
        return None
    start = max(0, low - round(0.3 * mm))
    over = np.flatnonzero(central[start:] >= level)
    if not len(over):
        return None
    i = start + int(over[-1])
    if i + 1 >= len(s):
        return None
    tip_s = s[i] + (central[i] - level) / (central[i] - central[i + 1])
    weight = np.clip(dev[(s > tip_s - 0.5 * mm) & (s <= tip_s)][:, cone] - floor, 0.0, None).sum(axis=0)
    return centre + tip_s * down + float(weight @ w[cone] / weight.sum()) * across


def find_park_tip(image, near, down, px) -> np.ndarray | None:
    """find_tip about the park's prediction, which carries the nominal camera's few millimetres: from the prediction,
    then from it moved along the pen up to 3 mm either way (the 2026-10-03 daylight park against the dark screen was
    found only from 0.5 mm higher)."""
    unit = np.asarray(down, float) / np.linalg.norm(down)
    for mm in (0.0, -0.5, 0.5, -1.0, 1.0, -1.5, 1.5, -2.0, 2.0, -2.5, 2.5, -3.0, 3.0):
        found = find_tip(image, np.asarray(near, float) + mm * 1e-3 * px * unit, down, px)
        if found is not None:
            return found
    return None


def _in_focus(strip, px):
    """The strip's in-focus regions (cv2.connectedComponentsWithStats: count, labels, stats): where its grey stands
    off its own 0.15 mm blur well over the strip's median, closed over 9 px. The lens is focused at the ball, so the
    ball, its stylus and a pen over it are sharp and the room behind them is not."""
    import cv2

    grey = strip.mean(axis=2)
    sharp = cv2.GaussianBlur(np.abs(grey - cv2.GaussianBlur(grey, (0, 0), 0.00015 * px)), (0, 0), 2.0)
    level = float(np.median(sharp)) + 6.0 * max(0.5, 1.4826 * float(np.median(np.abs(sharp - np.median(sharp)))))
    on = cv2.morphologyEx((sharp > level).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
    return count, labels, stats


def _component_end(labels, stats, entering, s, w, near, down, across, min_width_px: float,
                   end_band_px: float) -> np.ndarray | None:
    """Lowest point along the pen of the largest entering component spanning `min_width_px`, averaged across over its
    last `end_band_px`; None when none enters, none is wide enough, or the component runs out of the strip's foot."""
    import cv2

    if not entering:
        return None
    pen = labels == max(entering, key=lambda k: stats[k, cv2.CC_STAT_AREA])
    rows = np.flatnonzero(pen.sum(axis=1) >= min_width_px)
    if not len(rows) or rows[-1] >= len(s) - 2:
        return None
    low = rows[-1]
    cols = np.nonzero(pen[(s > s[low] - end_band_px) & (s <= s[low])])[1]
    return (np.asarray(near, float) + s[low] * np.asarray(down, float) / np.linalg.norm(down)
            + float(np.mean(w[cols])) * across)


def find_tip_sharp(image, near, down, px, end_m: float) -> np.ndarray | None:
    """The pen's working tip (u, v) by what is in focus about the prediction `near`, the pen running along `down`:
    the sharp region entering MOVED_WINDOW_M's top, its lowest row at least `end_m` across (the tool's end, not a
    needle standing out of it: on 2026-10-22 the 3RL's tube read 1.3 mm across in focus, its needle 0.3-0.7 mm),
    averaged across over that row's last 0.3 mm. A blurred lamp, screen or person behind the station never stands
    sharp there. None without one."""
    import cv2

    up, below, half = MOVED_WINDOW_M
    strip, s, w, across = _strip(image, near, down, px, up, below, half)
    count, labels, stats = _in_focus(strip, px)
    entering = [k for k in range(1, count) if stats[k, cv2.CC_STAT_TOP] <= 2]
    return _component_end(labels, stats, entering, s, w, near, down, across, end_m * px, 0.0003 * px)


def find_tip_sharp_down(image, near, down, px, end_m: float) -> tuple[np.ndarray, np.ndarray | None]:
    """find_tip_sharp from the prediction stepped down the pen SHARP_STEP_M at a time, up to SHARP_DOWN_M, when it
    stands so far up the pen that the window's top meets nothing of it in focus: the overhead placed the xArm rig's
    palette 8.9 mm under the arm's reading of it, and the tube's end stood 13 mm under the prediction (2026-11-09).
    The first end found is the pen's: whatever stands under it enters the window from its foot. (The stepped
    prediction, the end), else (the prediction, None)."""
    unit = np.asarray(down, float) / np.linalg.norm(down)
    for k in range(1, round(SHARP_DOWN_M / SHARP_STEP_M) + 1):
        stepped = np.asarray(near, float) + k * SHARP_STEP_M * px * unit
        found = find_tip_sharp(image, stepped, down, px, end_m)
        if found is not None:
            return stepped, found
    return np.asarray(near, float), None


def find_tip_moved(image, empty, near, down, px) -> np.ndarray | None:
    """The pen's working tip (u, v) by what the pen itself changes: the still against `empty`, taken from the same
    camera with the pen EMPTY_UP_M higher, so the background (lamps, ink caps, the ball, a clear cartridge's glare)
    cancels. Searched MOVED_WINDOW_M about the prediction `near`, the pen running along `down`: the changed region
    (grown from the sure change through the weaker, MOVED_GROW_K) entering the window's top, its lowest point along the pen (where the changed width falls under the needle's),
    averaged across over the last MOVED_END_M. On 2026-10-13 find_tip took a lamp's blur and empty air under a clear
    11RL tube for the tip, 2.6-7 mm off; this does not look for a metal tip's contrast at all. None without one."""
    import cv2

    up, below, half = MOVED_WINDOW_M
    a, s, w, across = _strip(image, near, down, px, up, below, half)
    b, _, _, _ = _strip(empty, near, down, px, up, below, half)
    diff = np.linalg.norm(cv2.GaussianBlur(a, (0, 0), 2.0) - cv2.GaussianBlur(b, (0, 0), 2.0), axis=2)
    median = float(np.median(diff))
    noise = max(1.0, 1.4826 * float(np.median(np.abs(diff - median))))
    sure = diff > max(MOVED_MIN, median + 8.0 * noise)
    on = cv2.morphologyEx((sure | (diff > median + MOVED_GROW_K * noise)).astype(np.uint8), cv2.MORPH_OPEN,
                          np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
    seeded = np.isin(np.arange(count), labels[sure])
    entering = [k for k in range(1, count) if stats[k, cv2.CC_STAT_TOP] <= 2 and seeded[k]]
    return _component_end(labels, stats, entering, s, w, near, down, across, MOVED_NEEDLE_M * px, MOVED_END_M * px)


REACH_WINDOW_M = (0.0010, 0.0065, 0.0015)   # strip (up, below, half-width) around tube tip to measure needle extension
REACH_MIN_DIFF = 12.0                        # minimum RGB delta to count as stroking needle motion
REACH_RANGE_M = (0.0005, 0.0060)             # valid needle reach range (0.5 mm .. 6.0 mm)


def measure_needle_reach(still_off, still_on, tip_px, down, px: float) -> float | None:
    """Measure needle extension past the tube end (metres) by diffing a running still (`still_on`) against a stopped
    still (`still_off`) at the exact same park pose: background and plastic tube cancel, leaving only the stroking
    needle bundle extending along `down` below `tip_px`. Returns None when no needle motion is seen."""
    import cv2

    up, below, half = REACH_WINDOW_M
    a, s, _, _ = _strip(still_on, tip_px, down, px, up, below, half)
    b, _, _, _ = _strip(still_off, tip_px, down, px, up, below, half)
    diff = np.linalg.norm(cv2.GaussianBlur(a, (0, 0), 1.5) - cv2.GaussianBlur(b, (0, 0), 1.5), axis=2)
    median = float(np.median(diff))
    noise = max(1.0, 1.4826 * float(np.median(np.abs(diff - median))))
    mask = cv2.morphologyEx((diff > max(REACH_MIN_DIFF, median + 6.0 * noise)).astype(np.uint8),
                            cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    s_m = s / px
    min_width = max(2, int(0.00015 * px))
    below_rows = np.flatnonzero((s_m > 0.0003) & (mask.sum(axis=1) >= min_width))
    if not len(below_rows) or float(s_m[below_rows[0]]) > 0.0012:
        return None
    # Follow contiguous needle rows downward (allow tiny 0.25 mm gaps from specular/interlace shimmer).
    max_gap = max(2, int(0.00025 * px))
    last = int(below_rows[0])
    for idx in below_rows[1:]:
        if int(idx) - last > max_gap:
            break
        last = int(idx)
    reach = float(s_m[last])
    if not (REACH_RANGE_M[0] <= reach <= REACH_RANGE_M[1]):
        return None
    # Reject dark-background truncation: if the stopped background right below the detected end is dark (matching dark
    # steel needles), the needle signal vanished into the background rather than physically ending.
    mid_c = b.shape[1] // 2
    band_half = max(2, int(0.0004 * px))
    c0, c1 = max(0, mid_c - band_half), min(b.shape[1], mid_c + band_half + 1)
    r_end = min(b.shape[0], last + max(6, int(0.0004 * px)))
    if r_end > last + 1 and float(np.median(b[last + 1:r_end, c0:c1].mean(axis=2))) < 75.0:
        return None
    return reach


def find_end_wide(image, empty, near, down, px, rim_m: float) -> np.ndarray | None:
    """A wide end's pixel (u, v) by its silhouette: what is in focus (_in_focus's measure) and changed against
    `empty` (find_tip_moved's reference, over MOVED_MIN), each closed over WIDE_CLOSE_M, in MOVED_WINDOW_M about the
    prediction `near` and `rim_m` wider each side, the tool running along `down`. The region entering the window's top
    is the tool; its end is its last row at least WIDE_MIN_FRACTION of the ring across, and its middle across lies
    between its sides over the last WIDE_BAND_M. That pixel is what seen_end predicts: the axis across, the rim's
    farthest point along, within 0.2 mm of the metal's edge (the masks' own blur, the same in every still). None
    without one, or when a side leaves the window."""
    import cv2

    up, below, half = MOVED_WINDOW_M
    strip, s, w, across = _strip(image, near, down, px, up, below, half + rim_m)
    before, _, _, _ = _strip(empty, near, down, px, up, below, half + rim_m)
    k = 2 * round(WIDE_CLOSE_M * px / 2.0) + 1
    kernel = np.ones((k, k), np.uint8)
    grey = strip.mean(axis=2)
    sharp = cv2.GaussianBlur(np.abs(grey - cv2.GaussianBlur(grey, (0, 0), 0.00015 * px)), (0, 0), 2.0)
    level = float(np.median(sharp)) + 6.0 * max(0.5, 1.4826 * float(np.median(np.abs(sharp - np.median(sharp)))))
    focus = cv2.morphologyEx((sharp > level).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    # the change at a fixed level: a person filling half the window raises its median, and the ring's own fell under
    diff = np.linalg.norm(cv2.GaussianBlur(strip, (0, 0), 2.0) - cv2.GaussianBlur(before, (0, 0), 2.0), axis=2)
    moved = cv2.morphologyEx((diff > MOVED_MIN).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(focus & moved, cv2.MORPH_CLOSE, kernel),
                                                               connectivity=8)
    entering = [i for i in range(1, count) if stats[i, cv2.CC_STAT_TOP] <= 2]
    if not entering:
        return None
    tool = labels == max(entering, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    rows = np.flatnonzero(tool.sum(axis=1) >= WIDE_MIN_FRACTION * 2.0 * rim_m * px)
    if not len(rows) or rows[-1] >= len(s) - 2:
        return None
    low = rows[-1]
    cols = np.flatnonzero(tool[(s > s[low] - WIDE_BAND_M * px) & (s <= s[low])].any(axis=0))
    if cols[0] <= k or cols[-1] >= len(w) - 1 - k:
        return None                      # a side runs out of the window (the masks fade a closing short of its edge)
    return (np.asarray(near, float) + s[low] * np.asarray(down, float) / np.linalg.norm(down)
            + (w[cols[0]] + w[cols[-1]]) / 2.0 * across)


def seen_end(camera: Camera, mounts, tip, rim_m: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """What a still shows as the tool's end for each tool mount pose (N x 4 x 4): (its pixel, the point in the base
    it stands for). A tip is itself. A wide end (`rim_m`, its ring's radius about the tip, in the plane across the
    mount's z) shows the axis across and, along the tool's image direction, the rim's farthest point: the far side of
    the ring seen from under its end plane, the near side from over it. The point carries that rim point's depth, so
    gap() reads the pixel's height where it stands."""
    mounts = np.asarray(mounts, float).reshape(-1, 4, 4)
    centres = mounts[:, :3, :3] @ np.asarray(tip, float) + mounts[:, :3, 3]
    px = camera.project(centres)
    if rim_m <= 0.0:
        return px, centres
    down = px - camera.project(centres - 0.005 * mounts[:, :3, 2])
    down /= np.linalg.norm(down, axis=1, keepdims=True)
    angle = np.linspace(0.0, 2.0 * math.pi, RIM_SAMPLES, endpoint=False)
    rim = centres[:, None, :] + rim_m * (np.cos(angle)[None, :, None] * mounts[:, None, :3, 0]
                                         + np.sin(angle)[None, :, None] * mounts[:, None, :3, 1])
    along = ((camera.project(rim.reshape(-1, 3)).reshape(len(mounts), -1, 2) - px[:, None, :]) * down[:, None, :]).sum(axis=2)
    far = along.argmax(axis=1)
    rows = np.arange(len(mounts))
    return px + along[rows, far, None] * down, rim[rows, far]


def pick_end(sharp, moved, contrast, down, px) -> tuple[np.ndarray, str]:
    """The pen's end and its finder from find_tip_sharp's and find_tip_moved's: the one in focus within AGREE_M of the
    change's (a tube's end and its needle's, 0.5-2.5 mm apart), else the one find_tip's `contrast` agrees with, else
    the lower. Each region stops where the pen's breaks, 6-16 mm high (2026-10-22: a dark tube in a dim room, the
    3RL's clear grip in daylight), and one that runs on past the pen finds none."""
    unit = np.asarray(down, float) / np.linalg.norm(down)
    ends = {"focus": sharp, "change": moved}
    along = {how: float(np.dot(end, unit)) / px for how, end in (*ends.items(), ("contrast", contrast)) if end is not None}
    if abs(along["focus"] - along["change"]) <= AGREE_M:
        return sharp, "focus"
    how = next((how for how in ends if "contrast" in along and abs(along[how] - along["contrast"]) <= AGREE_M),
               max(ends, key=along.get))
    return ends[how], how


def _detail(image, box, px) -> np.ndarray | None:
    """The fine detail of image[y0:y1, x0:x1] (box: x0, y0, x1, y1): its grey less its own 0.15 mm blur (_in_focus's
    scale), where a blurred backdrop has next to none, read with 0.5 mm more all round so that no blur reaches past
    the image; None when that leaves the image."""
    import cv2

    pad, (x0, y0, x1, y1) = round(0.0005 * px), box
    if x0 < pad or y0 < pad or x1 + pad > image.shape[1] or y1 + pad > image.shape[0]:
        return None
    grey = image[y0 - pad:y1 + pad, x0 - pad:x1 + pad].astype(np.float32).mean(axis=2)
    return (grey - cv2.GaussianBlur(grey, (0, 0), 0.00015 * px))[pad:-pad, pad:-pad]


def find_step(upper, lower, at, step, down, px) -> tuple[np.ndarray, float] | None:
    """How far the pen moved from still `upper` to still `lower` (image px), and the match's score: the pen's detail
    in the box about STEP_WINDOW_M of it over `at` (the upper still's end; any part of the pen moves as far), the pen
    running along `down`, found in the lower still within STEP_SEARCH of the predicted `step` by normalized correlation,
    the peak to a tenth of a pixel. The stills are compared pixel for pixel, never resampled: the peak is broad along
    the pen, and interpolating the two at different phases moved it 1.9 px. The backdrop stands still between the
    stills while the pen moves, so whatever of it the box holds only lowers the score. None when the best match stands
    at the search's edge or the search leaves the still."""
    import cv2

    up, under, half = STEP_WINDOW_M
    unit = np.asarray(down, float) / np.linalg.norm(down)
    across = np.array([unit[1], -unit[0]])
    corners = np.array([np.asarray(at, float) + s * unit + w * across
                        for s in (-up * px, under * px) for w in (-half * px, half * px)])
    (x0, y0), (x1, y1) = np.floor(corners.min(axis=0)).astype(int), np.ceil(corners.max(axis=0)).astype(int) + 1
    reach, (sx, sy) = int(np.ceil(STEP_SEARCH * float(np.linalg.norm(step)))), np.round(step).astype(int)
    tpl = _detail(upper, (x0, y0, x1, y1), px)
    area = _detail(lower, (x0 + sx - reach, y0 + sy - reach, x1 + sx + reach, y1 + sy + reach), px)
    if tpl is None or area is None:
        return None
    score = cv2.matchTemplate(area, tpl, cv2.TM_CCOEFF_NORMED)
    _, best, _, (i, j) = cv2.minMaxLoc(score)
    if not (0 < i < score.shape[1] - 1 and 0 < j < score.shape[0] - 1):
        return None
    return np.array([sx - reach + i + _vertex(score[j, i - 1:i + 2]),
                     sy - reach + j + _vertex(score[j - 1:j + 2, i])]), float(best)


def find_ball_top_sharp(image, near, down, px) -> np.ndarray | None:
    """The probe ball's top (u, v) by its predicted centre `near` from what is in focus: the lens is focused on the
    ball, so the ball and its stylus are the sharp blob standing up from the window's foot, whatever the blurred
    background behind (a blown-out lamp hid them from find_ball_top's colour contrast, 2026-10-13); its top row as
    the middle across of its top half millimetre. None without one as wide as the ball.""" 
    import cv2

    strip, s, w, across = _strip(image, near, down, px, 0.008, 0.006, 0.004)
    count, labels, stats = _in_focus(strip, px)
    standing = [k for k in range(1, count) if stats[k, cv2.CC_STAT_TOP] + stats[k, cv2.CC_STAT_HEIGHT] >= len(s) - 2]
    if not standing:
        return None
    blob = labels == max(standing, key=lambda k: stats[k, cv2.CC_STAT_AREA])
    top = int(np.flatnonzero(blob.any(axis=1))[0])
    if top == 0 or not (blob.sum(axis=1) >= 0.0008 * px).any():
        return None                      # the blob runs out of the window's top, or nothing is as wide as the ball
    cols = np.nonzero(blob[top:top + round(0.0005 * px)])[1]
    return np.asarray(near, float) + s[top] * np.asarray(down, float) / np.linalg.norm(down) + \
        float(np.mean(w[cols])) * across


def find_ball_top(image, near, down, px) -> np.ndarray | None:
    """The probe ball's top (u, v) by its predicted centre `near`: where the ball (its dark rim, its highlight) and
    the stylus under it begin to stand out over 0.4 mm of the columns about their middle, under whatever glow the
    strip's top holds; None when nothing does."""
    strip, s, w, across = _strip(image, near, down, px, 0.003, 0.0025, 0.003)
    dev, floor, noise = _deviation(strip, w, px, 0.0022)
    on = dev > floor + 8.0 * noise
    profile = on.mean(axis=0)
    inside = np.flatnonzero(profile > profile.max() / 2.0)
    if not len(inside):
        return None
    middle = (w[inside[0]] + w[inside[-1]]) / 2.0
    width = on[:, np.abs(w - middle) <= 0.0012 * px].sum(axis=1)
    wide = width >= 0.0004 * px
    onsets = np.flatnonzero(wide[1:] & ~wide[:-1]) + 1
    if not wide[-1] or not len(onsets):
        return None                      # the stylus runs out of the strip's foot; its top must be inside
    top = onsets[-1]
    top_s = s[top] - (width[top] - 0.0004 * px) / max(1.0, float(width[top] - width[top - 1]))
    return np.asarray(near, float) + top_s * np.asarray(down, float) / np.linalg.norm(down) + middle * across


class BallMark:
    """A patch of the first still about the ball's top; a later still's patch moved by the camera's drift."""

    def __init__(self, image, top, px):
        self.r, self.m = round(0.0013 * px), round(0.0005 * px)
        self.x, self.y = int(top[0]) - self.r, int(top[1]) - round(0.0004 * px)
        self.patch = _grey(image)[self.y:self.y + round(0.0028 * px), self.x:self.x + 2 * self.r + 1]
        # Mask the template to the ball and its stem so the arm or a wide handpiece lowering into the blurred
        # background behind the ball at park does not drag down normalized cross-correlation.
        yy, xx = np.mgrid[0:self.patch.shape[0], 0:self.patch.shape[1]]
        cx, cy = float(top[0]) - self.x, float(top[1]) - self.y + halo.BALL_RADIUS_M * px
        in_ball = (xx - cx) ** 2 + (yy - cy) ** 2 <= (0.95 * halo.BALL_RADIUS_M * px) ** 2
        in_stem = (yy >= cy) & (np.abs(xx - cx) <= 0.60 * halo.BALL_RADIUS_M * px)
        self.mask = (in_ball | in_stem).astype(np.float32)

    def shift(self, image) -> np.ndarray | None:
        import cv2

        h, w = self.patch.shape
        area = _grey(image)[self.y - self.m:self.y + h + self.m, self.x - self.m:self.x + w + self.m]
        score = cv2.matchTemplate(area, self.patch, cv2.TM_CCOEFF_NORMED, mask=self.mask)
        _, best, _, (i, j) = cv2.minMaxLoc(score)
        if not np.isfinite(best) or best < 0.6 or not (0 < i < score.shape[1] - 1 and 0 < j < score.shape[0] - 1):
            return None
        return np.array([i + _vertex(score[j, i - 1:i + 2]) - self.m, j + _vertex(score[j - 1:j + 2, i]) - self.m])


def mark(image, path: Path, found, near, px) -> None:
    """A crop of the still about the prediction with the tip found (green) and the prediction (red), kept in the
    run so anyone can see what was measured."""
    import cv2

    r = round(0.012 * px)
    x, y = (int(v) for v in near)
    crop = image[max(0, y - r):y + r, max(0, x - r):x + r].copy()
    origin = np.array([max(0, x - r), max(0, y - r)])
    cv2.drawMarker(crop, tuple(int(v) for v in np.asarray(near) - origin), (0, 0, 255), cv2.MARKER_CROSS, 40, 3)
    if found is not None:
        cv2.circle(crop, tuple(int(v) for v in np.asarray(found) - origin), 12, (0, 255, 0), 3)
    cv2.imwrite(str(path), cv2.resize(crop, (800, 800 * crop.shape[0] // max(1, crop.shape[1]))))


def _grey(image):
    return image.astype(np.float32).mean(axis=2)


def _vertex(three) -> float:
    a, b, c = (float(v) for v in three)
    return 0.5 * (a - c) / (a - 2.0 * b + c) if a - 2.0 * b + c < 0.0 else 0.0


# --- the fit ------------------------------------------------------------------------------------
def fit(mounts, uv, tip0, camera: Camera, length: bool = False, rim_m: float = 0.0):
    """The tip in the tool mount (x and y, its length held at tip0's unless `length`) and the camera (turned and moved
    from `camera`), by least squares over every still's tip: FK(q)·tip through the pinhole, as a still shows it
    (seen_end: a wide end's `rim_m`). Returns (tip, camera, misses in px, the tip's 1-sigma in m, one per free
    component)."""
    tip0 = np.asarray(tip0, float)
    n = 3 if length else 2

    def unpack(x):   # the tip as its move from tip0: least_squares steps a start of 1e-17 m (a nominal tip on the
        # mount's axis, through FK) by its own size, finds no slope and returns it (the wand's first fit, 2026-11-27)
        return camera.moved(x[:6]), tip0 + np.concatenate([x[6:6 + n], np.zeros(3 - n)])   # arm-model: not joints, the camera's pose

    def residuals(x):
        cam, tip = unpack(x)
        return (seen_end(cam, mounts, tip, rim_m)[0] - uv).ravel()

    result = least_squares(residuals, np.zeros(6 + n), x_scale="jac", loss="soft_l1", f_scale=12.0)
    cam, tip = unpack(result.x)
    scale = float(result.fun @ result.fun) / max(1, result.fun.size - result.x.size)
    cov = np.linalg.pinv(result.jac.T @ result.jac) * scale
    return tip, cam, result.fun.reshape(-1, 2), np.sqrt(np.clip(np.diag(cov)[6:], 0.0, None))


def measures_length(rows) -> bool:
    """Whether stills `rows` see the tip's length: two tilts or more (the module's note)."""
    return sum(row["kind"] == "tilt" for row in rows) >= 2


def gap(camera: Camera, tip_m, tip_px, top_px) -> float:
    """How far the tip stands over the ball's top (m) in one still: both pixels back-projected to the tip's depth
    (the ball sits by the optical axis, where its own depth hardly matters), their difference along the base's z."""
    depth = camera.depth(np.asarray(tip_m, float))
    rays = (np.array([tip_px, top_px], float) - camera.c) / camera.f
    points = (np.column_stack([rays, [1.0, 1.0]]) * depth - camera.T) @ camera.R
    return float(points[0, 2] - points[1, 2])


def _unshifted(row: dict) -> np.ndarray:
    """The still's tip pixel with any measured camera drift (shift_px) removed, in the first still's pixel frame."""
    shift = row.get("shift_px")
    if shift is None:
        raise RuntimeError(f"{row['label']}: the ball was not tracked, so the tip's height is unmeasured")
    return np.subtract(row["tip_px"], shift)


def fit_rows(holds: list[dict], trusted: str = "focus") -> tuple[list[dict], int]:
    """The stills the fit takes, and how many it leaves out: those from the park on that show the tip (the sightings
    only set its height), and of them only the ones found in focus (`trusted`: a wide end's silhouette) while those
    hold three turns, and two tilts where
    the run tilted. On 2026-11-09 the change against the lifted still took a point 3.3 mm under the tube's end at a
    turn and a tilt, and the fit missed by 1.1 mm rms; without them, 0.3 mm."""
    rows = [row for row in holds if row["tip_px"] is not None and row["kind"] != "sight"]
    sharp = [row for row in rows if row["tip_by"] == trusted]
    if sum(row["kind"] == "turn" for row in sharp) >= 3 and measures_length(sharp) == measures_length(rows):
        return sharp, len(rows) - len(sharp)
    return rows, 0


def parked(rows: list[dict]) -> dict:
    """The park's still among `rows`."""
    return next(row for row in rows if row["kind"] == "park")


def ask_still(path: Path) -> None:
    """A still at `path`, taken by the operator's CLI (`tatbot ros calib sweep`), which reads this line, captures on
    the palette camera's node, copies the frame here and answers `ok` on stdin, else why not."""
    print(json.dumps({"still": str(path)}), flush=True)
    answer = sys.stdin.readline().strip()
    if answer != "ok":
        raise RuntimeError(f"no still for {path.name}: {answer or 'the CLI went away'}")


# --- the run ------------------------------------------------------------------------------------
METHOD = "palette-camera joint-7 sweep (tatbot ros calib sweep)"


def _rank_yaws(scored: list[tuple[float, float]], near_deg: float | None) -> list[float]:
    """Descending visibility. For a park, order each group within PARK_SCORE_TIE of its best by heading."""
    pending = sorted(scored, reverse=True)
    if near_deg is None:
        return [yaw for _, yaw in pending]
    ranked = []
    while pending:
        best = pending[0][0]
        tied = [yaw for score, yaw in pending if best - score <= PARK_SCORE_TIE]
        ranked.extend(sorted(tied, key=lambda yaw: (abs(math.remainder(yaw - near_deg, 360)), -yaw)))
        pending = pending[len(tied):]
    return ranked


class Sweep:
    """One run's holds and stills; the Calibration supplies the rig, the way checks and the records."""

    rim_m, trusted = 0.0, "focus"   # a tip read in focus, unless the tool's end is wide (__init__)
    park_over_m = PARK_OVER_M       # ... whose park stands its rim's drops higher (__init__)

    def __init__(self, cal: program.Calibration, fix: station.StationFix, tool: str, station_path: str = "",
                 ask=ask_still, yaw_deg: float | None = None, overhead: station.StationFix | None = None):
        self.cal, self.fix, self.tool, self.station_path, self.ask = cal, fix, tool, station_path, ask
        self.overhead = overhead or fix   # the fresh fix, before program.touched_fix moved it onto the touch
        self.stated_yaw = yaw_deg
        self.kin = cal.kin
        self.camera = nominal_camera(fix.base_from_palette, station.fitted_palette_urdf(cal.repo))
        self.tip0 = np.asarray(cal.tip0, float)
        self.turns_deg = turn_set(self.kin, self.tip0)
        self.holds: list[dict] = []
        self.offset = np.zeros(2)        # the sighting's tip as seen less where the nominal camera puts it
        self.mark = self.top = None      # the ball's patch (BallMark) and its top in the sighting's still
        self.empty = None                # the still with the pen EMPTY_UP_M over the sighting (find_tip_moved)
        self.yaw, self.q_park = 0.0, None
        self.sighting = False            # the sightings' stills: their prediction carries the station's height error
        self.scale = 1.0                 # the camera's scale at the tip over the nominal's, from the sightings' step
        envelope = cal.halo.envelope   # ((h, r), ...) up from the end: its first radius is the end's own
        self.end_m = END_FRACTION * 2.0 * (envelope[0][1] if envelope else cal.halo.wall_radius_m)
        # a wide end is read by its silhouette, its ring's radius about the tip (find_end_wide, seen_end)
        wide_end = (cal.halo.hole_takes_ball or cal.halo.wall_radius_m >= 0.002
                    or (cal.halo.calibration.get("tip_finder") == "silhouette" if hasattr(cal.halo, "calibration") else False))
        self.rim_m = cal.halo.wall_radius_m if wide_end else 0.0
        self.trusted = SILHOUETTE if self.rim_m else "focus"   # the finder the sightings, the park and the fit take
        # A tilt takes a wide end's rim down by its radius times the tilt's sine, under the tip's own drop, and the
        # sightings read the park a millimetre or two high (the wand's 6 mm park stood 4.1 mm over the ball, and no
        # tilt was sent, 2026-11-27): its park stands two such drops higher.
        self.rim_drop_m = self.rim_m * math.sin(math.radians(max(abs(deg) for deg in TILTS_DEG)))
        self.park_over_m = PARK_OVER_M + 2.0 * self.rim_drop_m

    def mount(self, q) -> np.ndarray:
        return self.kin.frame(np.asarray(q, float), f"{self.cal.arm}/tool_mount")

    def tip(self, q, tip=None) -> np.ndarray:
        mount = self.mount(q)
        return mount[:3, :3] @ (self.tip0 if tip is None else tip) + mount[:3, 3]

    def end(self, q, tip=None, camera: Camera | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(the pixel, the point in the base) a still shows as the tool's end at joints `q` (seen_end)."""
        camera = camera or self.camera
        if not self.rim_m:
            point = self.tip(q) if tip is None else self.tip(q, tip)
            return camera.project(point)[0], point
        px, point = seen_end(camera, self.mount(q), self.tip0 if tip is None else tip, self.rim_m)
        return px[0], point[0]

    def park_pose(self, yaw_deg: float) -> np.ndarray:
        return halo.tool_pose(self.fix.ball + [0.0, 0.0, halo.BALL_RADIUS_M + self.park_over_m], math.radians(yaw_deg))

    def turned(self, q, deg: float) -> np.ndarray:
        return turn_tool(self.kin.arm_model, q, deg)

    def seen(self, q) -> float:
        """How well the camera sees the turns from park joints q: the least singular value of the image's response
        (the nominal camera's directions) to the tip across its axis, about its mean over the turns. At an exact
        upright xArm park, changing yaw right-multiplies every block by the same planar rotation, preserving its
        centered stack's singular values."""
        rows = np.array([self.camera.R[:2] @ self.mount(self.turned(q, deg))[:3, :2] for deg in self.turns_deg])
        return float(np.linalg.svd((rows - rows.mean(axis=0)).reshape(-1, 2), compute_uv=False)[-1])

    def turn_window(self, q) -> tuple[float, float]:
        """Smallest and largest turn in degrees from these joints, inside the guarded joint-7 range."""
        roll = self.kin.arm_model.wrist[-1]
        margin = self.cal.motion["clik"]["joint_limit_margin_rad"]
        return (math.degrees(self.kin.lower[roll] + margin - q[roll]),
                math.degrees(self.kin.upper[roll] - margin - q[roll]))

    def yaws(self, *, near_deg: float | None = None) -> list[float]:
        """The yaws the arm parks at from rest with the planner's joint margin, its wrist clear of the posts and the
        station (reach._margin), and joint 7 inside its limits through the turns. A park breaks visibility ties
        toward near_deg. The wrist gauge samples by raw visibility."""
        from tatbot_calib import ready

        margin = float(self.cal.motion["clik"]["joint_limit_margin_rad"])
        ranked = []
        for yaw in YAWS_DEG:
            pose = self.park_pose(yaw)
            if reach._margin(self.kin, pose, self.cal.bodies, self.cal.posts, self.cal.station_gap) < margin:
                continue
            q = ready.solve_ik_seeded(self.kin, pose, reach.rest(self.kin))
            low, high = self.turn_window(q)
            if low <= min(self.turns_deg) and max(self.turns_deg) <= high:
                ranked.append((self.seen(q), yaw))
        best = _rank_yaws(ranked, near_deg)
        # a stated yaw goes first: the ranking knows the geometry, not the lens's focus (2026-10-07: the 3RL ranked
        # -45 deg put the camera 163 mm off and lost the tip in four turns; 0 deg, 134 mm, fitted it on 10-05)
        return best if self.stated_yaw not in best else [self.stated_yaw] + [y for y in best if y != self.stated_yaw]

    def move(self, label: str, pose: np.ndarray) -> None:
        """One probe-guarded move, refused (RuntimeError, nothing sent) when the tool's envelope would meet a station
        part on the executor's way (up, across, down) or stand within BALL_CLEAR_M of the fix's ball, or the way fails
        Calibration.way_check (no plan, the floor, the arm against itself, the camera's post, the arm against the
        station)."""
        way = reach.over(self.kin, self.kin.fk(self.cal.rig.joints())[:3, 3], pose[:3, 3], self.cal.clearance_m)
        zone = halo.meets(way, pose[:3, 2], self.cal.zones(), self.cal.halo, self.cal.wall_floor())
        clear = self.ball_gap(pose)
        if zone is not None or clear < BALL_CLEAR_M:
            raise RuntimeError(f"{label}: " + (f"its way would meet the {zone}" if zone else
                                               f"the tool would stand {clear * 1000:.1f} mm off the fix's ball")
                               + "; not sent")
        self.cal.way_check(label, [pose])
        self.cal.rig.goal(pose, move=True)

    def ball_gap(self, pose: np.ndarray) -> float:
        """The least distance (m) from the fix's ball to the tool's envelope at `pose`, up its first 30 mm: to the
        disc its outside spans at each height. A ball under a wide end stands its drop off it; measured from the axis
        less the radius, the wand's park 6 mm over the ball read 3 mm inside its ring (2026-11-27)."""
        h = np.arange(0.0, 0.030, 0.0005)
        off = np.asarray(self.cal.ball, float) - pose[:3, 3]
        along = float(off @ pose[:3, 2])
        beside = float(np.linalg.norm(off - along * pose[:3, 2])) - np.array([self.cal.halo.radius_at(x) for x in h])
        return float(np.min(np.hypot(np.clip(beside, 0.0, None), along + h))) - halo.BALL_RADIUS_M

    def park(self) -> np.ndarray:
        """To the first yaw whose way passes the checks (by a staging pose when the executor plans none from where
        the arm stands: Calibration.approach), the tip SIGHT_STEP_M over the sighting, then down to the park the
        palette camera measures (settle_park); the park's pose."""
        refused = []
        near_deg = self.stated_yaw if self.stated_yaw is not None and math.isfinite(self.stated_yaw) else 0.0
        for yaw in self.yaws(near_deg=near_deg):
            self.cal.heading, sighting = math.radians(yaw), self.park_pose(yaw)
            sighting[2, 3] += SIGHT_OVER_M - self.park_over_m
            over = sighting.copy()
            over[2, 3] += SIGHT_STEP_M
            try:
                self.cal.approach(over[:3, 3])
                self.move("sight", over)
            except RuntimeError as error:
                if program._latched(self.cal):
                    raise
                refused.append(f"yaw {yaw:+.0f}: {error}")
                continue
            self.yaw = yaw
            return self.settle_park(over, sighting)
        raise RuntimeError("no park is planned: " + ("; ".join(refused[:3]) or "the arm reaches no yaw over the ball"))

    def _sight_pair(self, over: np.ndarray, sighting: np.ndarray) -> list[dict]:
        """Take the reference still and the upper/lower sightings, stepping into focus when needed."""
        self.take_empty(over)
        self.sighting = True
        rows = [self.still("sight", "sight", over)]
        self.move("sight", sighting)
        rows.append(self.still("sight", "sight", sighting))
        if rows[1]["tip_by"] != self.trusted and self.top is not None:
            rows = self.focus(over, sighting)
        self.sighting = False
        if self.top is None or any(row["tip_px"] is None for row in rows):
            raise RuntimeError("sight: the palette camera sees no " + ("ball's top" if self.top is None else "tip")
                               + ": the tip's height over the ball is not measured, so it comes no lower")
        if rows[1]["tip_by"] != self.trusted:
            raise RuntimeError(f"sight: the tip was found{TIP_BY[rows[1]['tip_by']]}, not in focus: it may be a part "
                               "higher up the pen, so the arm comes no lower. The park stands off the ball along the "
                               "camera's line of sight: touch the station (tatbot ros calib run --station-only)")
        return rows

    def _measure_sight_drop(self, rows: list[dict]) -> tuple[float, float, float]:
        """Measure the camera scale from the sighting step and return (lower seen gap, height, park drop)."""
        seen = [gap(self.camera, self.end(row["q"])[1], _unshifted(row), self.top) for row in rows]
        # The tracked pen detail ends in the lower image. Express its endpoint in the ball reference frame.
        lower_px = np.add(rows[0]["tip_px"], self.step_seen(rows)) - rows[1]["shift_px"]
        stepped = gap(self.camera, self.end(rows[1]["q"])[1], lower_px, self.top)
        scale = (seen[0] - stepped) / SIGHT_STEP_M
        if not SIGHT_SCALE[0] <= scale <= SIGHT_SCALE[1]:
            raise RuntimeError(f"sight: the palette camera saw the arm's {SIGHT_STEP_M * 1000:.0f} mm step as "
                               f"{(seen[0] - stepped) * 1000:.1f} mm: the pen misread, so it comes no lower")
        self.scale = scale
        height = seen[1] / scale
        drop = height - self.park_over_m
        if not 0.0 <= drop <= MAX_DROP_M:
            raise RuntimeError(f"sight: the tip {height * 1000:.1f} mm over the ball's top by the palette camera, "
                               f"{SIGHT_OVER_M * 1000:.0f} mm by the arm's tool; it comes down only 0-"
                               f"{MAX_DROP_M * 1000:.0f} mm to {self.park_over_m * 1000:.0f} mm over it")
        return seen[1], height, drop

    def settle_park(self, over: np.ndarray, sighting: np.ndarray) -> np.ndarray:
        """The reference still and a still at `over`, then one at the sighting SIGHT_STEP_M under it: the tip's
        height over the ball's top there, as the palette camera measures it at the scale the step shows (step_seen);
        down to PARK_OVER_M over it, the park, and its still. The park's pose."""
        from tatbot_calib import ready

        rows = self._sight_pair(over, sighting)
        lower_seen, height, drop = self._measure_sight_drop(rows)
        if rows[1]["tip_px"] is not None and rows[1]["tip_by"] == self.trusted:
            self.offset = np.asarray(rows[1]["tip_px"], float) - self.end(rows[1]["q"])[0]
        self.raise_station(SIGHT_OVER_M - height)
        park = self.park_pose(self.yaw)
        self.move("park", park)
        self.q_park = ready.solve_ik_seeded(self.kin, park, self.cal.rig.joints())
        self.cal.say(f"parked at yaw {self.yaw:+.0f} deg: the tip {height * 1000:.1f} mm over the ball's top by the "
                     f"palette camera at the sighting ({SIGHT_OVER_M * 1000:.0f} by the arm's tool, the camera's "
                     f"scale {self.scale:.3f} of the nominal), {drop * 1000:.1f} mm lower now")
        row = self.still("park", "park", park)
        if row["tip_px"] is None or row["tip_by"] != self.trusted:
            raise RuntimeError("park: the palette camera does not see the pen's tip in focus")
        seen_drop = lower_seen - gap(self.camera, self.end(row["q"])[1], _unshifted(row), self.top)
        if drop > SIGHT_STEP_M / 2 and abs(seen_drop / drop / self.scale - 1.0) > PARK_SCALE_AGREE:
            raise RuntimeError(f"park: the palette camera saw the {drop * 1000:.1f} mm drop at {seen_drop / drop:.3f} of "
                               f"the nominal scale and the sightings' step at {self.scale:.3f}: a sighting misread")
        return park

    def step_seen(self, rows: list[dict]) -> np.ndarray:
        """How far the pen moved in the image (px) from the upper sighting's still to the lower's, by its detail
        (find_step); RuntimeError when that is not found again. A wide end's step is its silhouettes': its detail is
        the room's reflection, and an opaque end's silhouette stops at the end against any backdrop."""
        import cv2

        if self.rim_m:
            by_ends = np.subtract(rows[1]["tip_px"], rows[0]["tip_px"])
            self.cal.say(f"sight: the end moved {np.round(by_ends, 1).tolist()} px between the sightings by its "
                         "silhouette")
            return by_ends

        q0, q1 = (np.asarray(row["q"], float) for row in rows)
        tip, axis = self.tip(q0), self.mount(q0)[:3, 2]
        near, up = self.camera.project([tip, tip - 0.005 * axis])
        stills = [cv2.imread(str(self.cal.run.dir / "stills" / row["still"])) for row in rows]
        found = find_step(*stills, rows[0]["tip_px"], self.camera.project([self.tip(q1)])[0] - near, near - up,
                          self.camera.f / self.camera.depth(tip))
        if found is None or found[1] < STEP_MIN_SCORE:
            raise RuntimeError("sight: the pen's detail in the upper sighting's still is not found again in the lower "
                               "one" + ("" if found is None else f" (its best match {found[1]:.2f})")
                               + ": the step is not measured, so it comes no lower")
        by_ends = np.subtract(rows[1]["tip_px"], rows[0]["tip_px"])
        self.cal.say(f"sight: the pen moved {np.round(found[0], 1).tolist()} px between the sightings by its detail "
                     f"(matched {found[1]:.2f}), {np.round(by_ends, 1).tolist()} px by its ends")
        return found[0]

    def focus(self, over: np.ndarray, sighting: np.ndarray) -> list[dict]:
        """The sightings stepped along the camera's line of sight (FOCUS_STEPS_M) to where the lower one's tip is in
        focus, the station's place moved with them: their rows, the lower one's in focus."""
        line = self.fix.base_from_palette[:3, 0]   # the camera's line of sight (shifts: "away" is its minus)
        for step in FOCUS_STEPS_M:
            lower = sighting.copy()
            lower[:3, 3] += step * line
            self.move("focus", lower)
            row = self.still(f"focus {step * 1000:+.0f}", "sight", lower)
            if row["tip_by"] == self.trusted:
                upper = over.copy()
                upper[:3, 3] += step * line
                self.move("sight", upper)
                self.move_station(step * line)
                self.cal.say(f"sight: the tip in focus {step * 1000:+.0f} mm along the camera's line of sight; the "
                             "station's place moves with it")
                return [self.still("sight", "sight", upper), row]
        raise RuntimeError(f"sight: no step within {max(FOCUS_STEPS_M) * 1000:.0f} mm along the camera's line of sight "
                           "brings the tip into focus, so the arm comes no lower")

    def raise_station(self, dz: float) -> None:
        """The fix's ball and the station's parts `dz` higher, where the commanded tool meets them as the sighting
        measured, for the park and every way check after it (program.touched_fix carries the fix onto a touch so)."""
        self.move_station(np.array([0.0, 0.0, dz]))

    def move_station(self, delta: np.ndarray) -> None:
        """The fix's ball and the station's parts moved by `delta` (base, m), and placed so for every check after."""
        moved = self.fix.base_from_palette.copy()
        moved[:3, 3] += delta
        self.fix = self.fix.posed(moved, np.asarray(self.fix.ball, float) + delta)
        program.place_station(self.cal, self.fix)

    def near(self, label: str, pose: np.ndarray) -> bool:
        """Whether the hold at `pose` goes by one joint move under the probe guard (Touch MODE_VIEW, the executor's
        ready.view_move from where the arm stands): every knot of that move keeps the tool's envelope BALL_CLEAR_M off
        the fix's ball and off the station's parts, and passes Calibration.rows_check. A shift, turn or tilt moves the
        tip millimetres about the park, and the station's way (move) rose, crossed and came down for each: 5-8 s of a
        hold, against ~1 s for the joint move (2026-11-20)."""
        try:
            way = reach.view_move(self.kin, self.cal.motion, self.cal.rig.joints(), pose)
            self.cal.rows_check(label, way.q)
        except (ValueError, RuntimeError):
            return False
        tcps = np.array([self.kin.fk(row) for row in way.q])
        if min(self.ball_gap(tcp) for tcp in tcps) < BALL_CLEAR_M:
            return False
        return halo.meets(tcps[:, :3, 3], tcps[:-1, :3, 2], self.cal.zones(), self.cal.halo, self.cal.wall_floor()) is None

    def hold(self, label: str, kind: str, pose: np.ndarray) -> None:
        """A hold and its still, by one joint move when it is near (near), else by the station's way (move); one the
        checks refuse is skipped (a latched arm stops the run)."""
        try:
            if self.near(label, pose):
                self.cal.rig.goal(pose, view=True)
            else:
                self.move(label, pose)
        except RuntimeError as error:
            if program._latched(self.cal):
                raise
            self.cal.say(f"{label}: skipped ({error})")
            return
        self.still(label, kind, pose)

    def still(self, label: str, kind: str, pose: np.ndarray) -> dict:
        """Settled, a still taken and looked at; its row goes to holds.jsonl."""
        self.cal.rig.spin(SETTLE_S)
        before = self.cal.rig.joints()
        path = self.cal.run.dir / "stills" / f"{len(self.holds):02d}-{label.replace(' ', '')}.jpg"
        path.parent.mkdir(exist_ok=True)
        self.ask(path)
        after = self.cal.rig.joints()
        q = (before + after) / 2.0
        row = {"label": label, "kind": kind, "pose": np.asarray(pose).tolist(), "q": q.tolist(),
               "q_moved_rad": float(np.max(np.abs(after - before)[self.kin.revolute])), "still": path.name, **self.look(path, q)}
        self.holds.append(row)
        self.cal.log("holds.jsonl", row)
        self.cal.say(f"{label}: the tip " + (f"at {np.round(row['tip_px'], 1).tolist()} px{TIP_BY[row['tip_by']]}"
                                             if row["tip_px"] else "not found"))
        return row

    def _locate_tip(self, image, near, down, px) -> tuple[np.ndarray, np.ndarray | None, str]:
        """Find the pen's tip in `image` about `near`: (search origin used, pixel or None, finder name)."""
        if self.rim_m:
            # A sighting's prediction carries the nominal tip's error across: the wand's stood 12 mm off the mount's
            # axis in its clamshell, and its ring ran out of the window's side (2026-11-27). The window steps a ring's
            # radius across either way until both sides are in it; what it finds does not depend on where it stood.
            if self.empty is None:
                return near, None, SILHOUETTE
            beside = np.array([down[1], -down[0]]) / np.linalg.norm(down) * self.rim_m * px
            for k in (0, 1, -1, 2, -2) if self.sighting else (0,):
                found = find_end_wide(image, self.empty, near + k * beside, down, px, self.rim_m)
                if found is not None:
                    return near + k * beside, found, SILHOUETTE
            return near, None, SILHOUETTE
        found, how = find_tip_sharp(image, near, down, px, self.end_m), "focus"
        if found is None:
            near, found = find_tip_sharp_down(image, near, down, px, self.end_m)
        moved = find_tip_moved(image, self.empty, near, down, px) if self.empty is not None else None
        contrast = find_tip(image, near, down, px) if self.holds else find_park_tip(image, near, down, px)
        if found is not None and moved is not None:
            found, how = pick_end(found, moved, contrast, down, px)
        elif found is None and self.empty is not None:
            found, how = moved, "change"
        elif found is None:
            found, how = contrast, "contrast"
        return near, found, how

    def look(self, path: Path, q) -> dict:
        """The tip's pixel (None when not found) and how far the ball's patch moved since the first still."""
        import cv2

        image = cv2.imread(str(path))
        if image is None or image.shape[1::-1] != SIZE:
            raise RuntimeError(f"{path.name}: not a {SIZE[0]} x {SIZE[1]} still")
        tip, axis = self.tip(q), self.mount(q)[:3, 2]
        centre, up = self.camera.project([tip, tip - 0.005 * axis])
        near, (px, down) = self.end(q)[0] + self.offset, (self.camera.f / self.camera.depth(tip), centre - up)
        searched, found, how = self._locate_tip(image, near, down, px)
        mark(image, path.with_name("marked-" + path.name), found, searched, px)
        if not self.holds:
            if found is None:
                raise RuntimeError(f"{path.name}: the palette camera does not see the pen's tip at the sighting")
            self.first(image, found - near if how == self.trusted else np.zeros(2), px)
        if not self.holds and self.top is not None:
            shift = np.zeros(2)   # this image supplies the reference pixel itself
        else:
            shift = self.mark.shift(image) if self.mark is not None else None
        return {"tip_px": None if found is None else found.tolist(), "tip_by": None if found is None else how,
                "shift_px": None if shift is None else shift.tolist()}

    def take_empty(self, sighting: np.ndarray) -> None:
        """The reference still: the pen EMPTY_UP_M over the sighting, everything else as it will stand."""
        import cv2

        pose = sighting.copy()
        pose[2, 3] += EMPTY_UP_M
        self.move("empty", pose)
        self.cal.rig.spin(SETTLE_S)
        path = self.cal.run.dir / "stills" / "empty.jpg"
        path.parent.mkdir(exist_ok=True)
        self.ask(path)
        self.empty = cv2.imread(str(path))
        self.move("sight", sighting)

    def first(self, image, offset, px) -> None:
        """The first still, the sighting's: where the tip stands off the nominal camera's prediction (a tip found in
        focus; else none: a misread one put the later stills' search 13 mm up the pen, 2026-11-09) places the later
        stills' search; the ball's top there, the gap's reference and the drift's patch."""
        self.offset = offset
        centre, under = self.camera.project([self.fix.ball, self.fix.ball - [0.0, 0.0, 0.001]])
        ball_px = self.camera.f / self.camera.depth(self.fix.ball)

        def top_in(still):
            found = find_ball_top_sharp(still, centre, under - centre, ball_px)
            return find_ball_top(still, centre, under - centre, ball_px) if found is None else found

        self.top = top_in(image)
        if self.top is None:   # settle_park stops the run
            return
        # A pen on the ball, or before it, is read for its top: 2.1 and 3.9 mm off the lifted still's on 2026-10-22,
        # under station priors 9 mm off; 0.2 mm at most over 18 runs with the pen clear of it.
        lifted = top_in(self.empty) if self.empty is not None else None
        if lifted is not None and np.linalg.norm(self.top - lifted) > BALL_SEEN_M * ball_px:
            raise RuntimeError(f"sight: the ball's top {np.linalg.norm(self.top - lifted) / ball_px * 1000:.1f} mm from the "
                               "lifted still's: the pen is on the ball or before it, so the station's prior is off")
        self.mark = BallMark(image, self.top, px)
        self.cal.say(f"sight: the ball's top at {np.round(self.top, 1).tolist()} px")

    def shifts(self, park: np.ndarray) -> None:
        """SHIFT_M across the camera's line of sight both ways, up, and away from the camera along it."""
        across, away = self.fix.base_from_palette[:3, 1], -self.fix.base_from_palette[:3, 0]
        for label, step in (("+across", across), ("-across", -across), ("up", np.array([0.0, 0.0, 1.0])),
                            ("away", away)):
            pose = park.copy()
            pose[:3, 3] += SHIFT_M * step
            self.hold(f"shift {label}", "shift", pose)

    def room(self) -> float:
        """The tip's height over the ball's top in the park's still (m), at the scale the sightings measured, which
        no error in the installed tip's length enters (a camera fitted with it held read a tip 3 mm short 1 mm low)."""
        park = parked(self.holds)
        return gap(self.camera, self.end(park["q"])[1], _unshifted(park), self.top) / self.scale

    def _planned_turns_ok(self, kept: list[int]) -> str | None:
        """Why the settled park's kept turns cannot support a balanced tip fit, else None."""
        if not kept:
            return "no turn fits joint 7's guarded range from the settled park"
        low, high = min(self.turns_deg), max(self.turns_deg)
        if len(kept) < 3 or min(kept) > low / 2 or max(kept) < high / 2:
            return (f"settled park permits only {len(kept)} turn(s) ({min(kept):+d} to {max(kept):+d} deg), "
                    f"under half of {low:+d}..{high:+d} deg on each side; no turn sent")
        return None

    def _fitted_turns_ok(self, rows: list[dict]) -> str | None:
        """Why the fitted turn stills are too few, one-sided or too narrow to fit the tip, else None."""
        turns = [row for row in rows if row["kind"] == "turn"]
        if len(turns) < 3:
            return "fewer than three turns show the tip: nothing to fit"
        roll = self.kin.arm_model.wrist[-1]
        park_q = parked(rows)["q"] if self.q_park is None else self.q_park
        angles = [math.degrees(row["q"][roll] - park_q[roll]) for row in turns]
        step = min(abs(b - a) for a, b in zip(self.turns_deg[:-1], self.turns_deg[1:], strict=True))
        min_span = 0.5 * (max(self.turns_deg) - min(self.turns_deg))
        if min(angles) >= -step / 2 or max(angles) <= step / 2 or max(angles) - min(angles) < min_span:
            return (f"fitted turns span {min(angles):+.1f} to {max(angles):+.1f} deg "
                    f"(need both sides of park and at least {min_span:.0f} deg): nothing to fit")
        return None

    def turns(self) -> None:
        """The last joint alone through turns_deg from the park's planned joints, once the park's still shows the
        room."""
        low, high = self.turn_window(self.q_park)
        poses = {}
        for deg in self.turns_deg:
            if low <= deg <= high:
                poses[deg] = self.kin.fk(self.turned(self.q_park, deg))
            else:
                self.cal.say(f"turn {deg:+d}: skipped (settled park permits {low:+.2f} to {high:+.2f} deg)")
        if (why := self._planned_turns_ok(list(poses))):
            raise RuntimeError(why)
        drop = float(self.kin.fk(self.q_park)[2, 3] - min(pose[2, 3] for pose in poses.values()))
        room = self.room()
        if room - drop < TURN_CLEAR_M:
            raise RuntimeError(f"the park's still shows the tip {room * 1000:.1f} mm over the ball's top and the turns "
                               f"take it {drop * 1000:.1f} mm lower, under {TURN_CLEAR_M * 1000:.0f} mm; no turn sent")
        for deg, pose in poses.items():
            self.hold(f"turn {deg:+d}", "turn", pose)

    def tilted(self, park: np.ndarray, deg: float) -> np.ndarray:
        """The park's pose turned `deg` about the camera's line of sight through the installed tip, which stays put."""
        turn = Rotation.from_rotvec(math.radians(deg) * self.fix.base_from_palette[:3, 0]).as_matrix()
        pose = park.copy()
        pose[:3, :3] = turn @ park[:3, :3]
        return pose

    def tilts(self, park: np.ndarray) -> None:
        """TILTS_DEG about the installed tip, once the park's still leaves a tip TIP_DOUBT_M off it room to swing
        down that far. Without that room no tilt is sent and the run goes on to fit its turns: the tip across its
        axis, its length left as installed (measures_length). A park that settles a millimetre under PARK_OVER_M
        leaves too little, and the turns it has taken by then are a whole measurement of their own."""
        drop = TIP_DOUBT_M * math.sin(math.radians(max(abs(deg) for deg in TILTS_DEG))) + getattr(self, "rim_drop_m", 0.0)
        room = self.room()
        if room - drop < TURN_CLEAR_M:
            self.cal.say(f"the park's still shows the tip {room * 1000:.1f} mm over the ball's top and a tilt may "
                         f"take it {drop * 1000:.1f} mm lower, under {TURN_CLEAR_M * 1000:.0f} mm; no tilt sent: the "
                         "tip's length is not measured")
            return
        for deg in TILTS_DEG:
            self.hold(f"tilt {deg:+d}", "tilt", self.tilted(park, deg))

    def leak(self) -> np.ndarray:
        """What an error in the tip's length does to the fitted tip: (dx, dy) per metre of it. A turn cannot see the
        tip along joint 7's axis, n in the mount, so holding the length takes an error e along z as -e n_xy / n_z."""
        a, b = self.mount(self.q_park), self.mount(self.turned(self.q_park, 1.0))
        n = a[:3, :3].T @ Rotation.from_matrix(b[:3, :3] @ a[:3, :3].T).as_rotvec()
        return -n[:2] / n[2]

    def solve(self, rows: list[dict]) -> tuple[dict, dict, dict]:
        """Fit all rows, then refit once per turn or tilt with that row held out. Return the fit record, held-out
        misses in metres, and tip displacements in metres."""
        mounts = np.array([self.mount(row["q"]) for row in rows])
        uv = np.array([np.subtract(row["tip_px"], row["shift_px"] or (0.0, 0.0)) for row in rows])
        length = measures_length(rows)
        tip, camera, miss, sigma = fit(mounts, uv, self.tip0, self.camera, length=length, rim_m=self.rim_m)
        park = parked(rows)
        px = camera.f / camera.depth(self.tip(park["q"], tip))
        held, moved = {}, {}
        for i in (i for i, row in enumerate(rows) if row["kind"] in ("turn", "tilt")):
            keep = np.arange(len(rows)) != i
            t, cam, _, _ = fit(mounts[keep], uv[keep], self.tip0, camera, length=length, rim_m=self.rim_m)
            held[rows[i]["label"]] = float(np.linalg.norm(self.end(rows[i]["q"], t, cam)[0] - uv[i]) / px)
            moved[rows[i]["label"]] = float(np.linalg.norm(t - tip))
        placement = [i for i in self.kin.arm_model.arm if i != self.kin.arm_model.wrist[-1]]
        turned = np.asarray([row["q"] for row in rows if row["kind"] == "turn"])[:, placement]
        turned -= np.asarray(park["q"])[placement]
        out = {"tip_m": tip.tolist(), "rms_m": {"image": float(np.sqrt(np.mean(np.sum(miss ** 2, axis=1)))) / px},
               "sigma": {"tip_m": np.pad(sigma, (0, 3 - len(sigma))).tolist()}, "length_measured": length,
               "length_leak": self.leak().tolist(), "px_per_m": px,
               "camera_m": float(np.linalg.norm(camera.R.T @ camera.T + self.tip(park["q"], tip))),
               "drift_px": max([float(np.hypot(*row["shift_px"])) for row in rows if row["shift_px"]], default=None),
               "joints_1_6_moved_rad": float(np.max(np.abs(turned))), "yaw_deg": self.yaw,
               "stills": {kind: sum(row["kind"] == kind for row in rows) for kind in ("park", "shift", "turn", "tilt")}}
        if self.top is not None and park.get("shift_px") is not None:
            end = self.end(park["q"], tip, camera)[1]
            out["gap_m"] = gap(camera, end, _unshifted(park), self.top)
            out["ball_top_z_m"] = float(end[2]) - out["gap_m"]
        return out, held, moved

    def write(self) -> int:
        """candidate.json and report.md from the stills fit_rows takes; 1 when turns are too few or lopsided."""
        rows, left_out = fit_rows(self.holds, self.trusted)
        if left_out:
            self.cal.say(f"the fit leaves out {left_out} still(s) whose tip was not found in focus")
        if (why := self._fitted_turns_ok(rows)):
            self.cal.say(why)
            return 1
        result, held, moved = self.solve(rows)
        run = self.cal.run.dir
        payload = {
            "schema": "tatbot.probe-tip-candidate/2", "method": METHOD, "arm": self.cal.arm, "tool": self.tool,
            "fit": result, "tip0_m": self.tip0.tolist(), "held_out_rms_m": held, "tip_moved_m": moved,
            "contacts": len(rows), "left_out": left_out, "station": self.station_path, "run_id": run.name,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if getattr(self, "measured_reach_m", None) is not None:
            payload["needle_reach_mm"] = round(self.measured_reach_m * 1000.0, 2)
        (run / "candidate.json").write_text(json.dumps(payload, indent=1) + "\n")
        report = _report(run.name, result, held, moved, self.tip0)
        (run / "report.md").write_text(report)
        print(report, flush=True)
        return 0

    def run(self) -> int:
        program._preflight(self.cal)
        park = self.park()
        self.measured_reach_m: float | None = None
        if (reach_m := self._measure_park_reach(park)):
            self.measured_reach_m = reach_m
            self.cal.say(f"needle reach measured optically at park: {reach_m * 1000:.2f} mm past the tube end")
        self.shifts(park)
        self.turns()
        self.tilts(park)
        return self.write()

    def _pulse_machine(self, on: bool) -> bool:
        """Ask the running session's /tatbot/machine_pulse service to turn the machine relay on or off."""
        rig = getattr(self.cal, "rig", None)
        node, rclpy = getattr(rig, "node", None), getattr(rig, "rclpy", None)
        if node is None or rclpy is None:
            return False
        from std_srvs.srv import SetBool

        client = node.create_client(SetBool, "/tatbot/machine_pulse")
        try:
            if not client.wait_for_service(timeout_sec=1.0):
                return False
            fut = client.call_async(SetBool.Request(data=bool(on)))
            rclpy.spin_until_future_complete(node, fut, timeout_sec=2.0)
            res = fut.result()
            return bool(res is not None and res.success)
        finally:
            node.destroy_client(client)

    def _capture_running_min(self) -> np.ndarray | None:
        """Capture 3 rapid stills during the machine pulse and return their pixelwise minimum (darkest envelope)."""
        import cv2

        paths = [self.cal.run.dir / "stills" / f"02b-park-running-{i}.jpg" for i in range(3)]
        try:
            time.sleep(0.30)
            for idx, path in enumerate(paths):
                ask_still(path)
                if idx + 1 < len(paths):
                    time.sleep(0.12)
        except Exception:
            return None
        finally:
            self._pulse_machine(False)
        frames = [f for f in (cv2.imread(str(p)) for p in paths) if f is not None]
        return np.minimum.reduce(frames) if frames else None

    def _measure_park_reach(self, park: np.ndarray) -> float | None:
        """Briefly pulse the tattoo machine at the parked pose (20 mm clear of the ball) via the session's
        watchdog-capped /tatbot/machine_pulse service to measure actual needle extension past the tube end against
        the stopped park still. Returns None when no machine relay is available or the machine does not stroke."""
        import cv2

        if self.rim_m > 0.0:
            return None
        row = parked(self.holds)
        if not row or row.get("tip_px") is None:
            return None
        still_off = cv2.imread(str(self.cal.run.dir / "stills" / row["still"]))
        if still_off is None or not self._pulse_machine(True):
            return None
        still_on = self._capture_running_min()
        if still_on is None:
            return None
        q = np.asarray(row["q"], float)
        _, down, px = self._park_axis(q)
        reach = measure_needle_reach(still_off, still_on, np.asarray(row["tip_px"], float), down, px)
        if reach is not None:
            print(f"{time.strftime('%H:%M:%S')} park needle reach: {reach * 1000:.2f} mm", flush=True)
        return reach

    def _park_axis(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        near, tip = self.end(q)
        axis = self.mount(q)[:3, 2]
        down = self.camera.project([tip + 0.01 * axis])[0] - near
        down = down / np.linalg.norm(down)
        px = float(self.camera.f / self.camera.depth(tip))
        return near, down, px

    def height(self) -> int:
        """The station touch's ball height from one still at the park: the tip over the ball's top as the palette
        camera sees them at the scale the sightings measured, under the tcp the arm commands. A needle cartridge's touch never measures it (its edge
        passes do not trip: S1 settles a fixed depth under the overhead's guess, 3-8 mm high), and the dips aimed by
        it went too deep (operator, 2026-10-13). Read through the commanded tcp, the height holds whatever the tcp's
        length gets wrong: the dip commands the same tcp. The writer refuses a measured ball Z more than 12 mm from the overhead
        fix before saving it. The height is stored in the arm base frame after subtracting the vertical displacement
        due to the TCP change since the touch. X and Y are preserved."""
        touch = square.load_touch(self.cal)
        program._preflight(self.cal)
        self.park()
        row = parked(self.holds)
        q = np.asarray(row["q"], float)
        end = self.end(q)[1]
        top_z = float(end[2]) - gap(self.camera, end, _unshifted(row), self.top) / self.scale
        ball_z = top_z - halo.BALL_RADIUS_M
        off = float(ball_z - self.overhead.ball[2])
        if abs(off) > station.FIX_HEIGHT_CAMERA_M:   # the limit every reader of the touch holds it to
            self.cal.say(f"height: refused: the ball {off * 1000:+.1f} mm from the overhead fix's, past "
                         f"{station.FIX_HEIGHT_CAMERA_M * 1000:.0f}: the tip or the ball misread, or the registration off")
            return 3
        if square.load_touch(self.cal).as_dict() != touch.as_dict():
            raise station.StaleStationError("the station touch changed during the height measurement")
        carry_z = float((np.asarray(touch.rotation, float) @ (self.tip0 - np.asarray(touch.tcp_m, float)))[2])
        before = float(touch.ball[2]) + carry_z
        touch.ball = np.array([touch.ball[0], touch.ball[1], ball_z - carry_z])
        touch.height_source = f"the palette camera, {self.cal.run.dir.name} (the tip{TIP_BY[row['tip_by']] or ', in focus'})"
        square.write_touch(self.cal, touch, self.cal.run.dir / "station-touch.json")
        square.write_touch(self.cal, touch)
        self.cal.say(f"height: the ball's top at z {top_z * 1000:.2f} mm by the palette camera; the station touch's "
                     f"ball moved {(ball_z - before) * 1000:+.2f} mm to it")
        return 0


def _report(run: str, out: dict, held: dict, moved: dict, tip0) -> str:
    def mm(metres):
        return metres * 1000.0

    tip, sig, leak = np.asarray(out["tip_m"]), out["sigma"]["tip_m"], out["length_leak"]
    stills = out["stills"]
    lines = [f"# Tip from the joint-7 sweep ({run})", "",
             f"- stills: the park, {stills['shift']} shifts, {stills['turn']} turns of joint 7 and {stills['tilt']} "
             f"tilts about the installed tip at yaw {out['yaw_deg']:+.0f} deg; the image misses by rms "
             f"{mm(out['rms_m']['image']):.3f} mm at the tip "
             f"({out['px_per_m'] / 1000:.1f} px/mm, the camera {mm(out['camera_m']):.0f} mm away)",
             f"- tip across its axis in the tool mount: ({mm(tip[0]):.3f}, {mm(tip[1]):.3f}) mm +- ({mm(sig[0]):.3f}, "
             f"{mm(sig[1]):.3f}); installed ({mm(tip0[0]):.3f}, {mm(tip0[1]):.3f}): moved ({mm(tip[0] - tip0[0]):+.3f}, "
             f"{mm(tip[1] - tip0[1]):+.3f}) mm",
             (f"- along its axis, measured by the tilts: {mm(tip[2]):.3f} mm +- {mm(sig[2]):.3f}; installed "
              f"{mm(tip0[2]):.3f}: moved {mm(tip[2] - tip0[2]):+.3f} mm" if out["length_measured"] else
              f"- along its axis it stays {mm(tip0[2]):.3f} mm: the turns cannot see the tip along joint 7's axis, so a "
              f"length error of 1 mm reads here as ({leak[0]:+.2f}, {leak[1]:+.2f}) mm"),
             "- each turn and tilt left out: misses by (mm) " + ", ".join(f"{k} {mm(v):.3f}" for k, v in held.items()),
             *(["- outliers (>0.45 mm, downweighted by soft_l1): "
                + ", ".join(f"{k} {mm(v):.3f} mm" for k, v in held.items() if v > 0.00045)]
               if any(v > 0.00045 for v in held.values()) else []),
             f"- each left out moves the tip by up to {mm(max(moved.values())):.3f} mm",
             f"- joints 1-6 moved up to {mm(out['joints_1_6_moved_rad']):.2f} mrad over the turns (measured); the ball's "
             "patch drifted " + ("unseen" if out["drift_px"] is None else f"up to {out['drift_px']:.1f} px")]
    if "gap_m" in out:
        lines.append(f"- at the park the tip stood {mm(out['gap_m']):.2f} mm over the ball's top: the top at z "
                     f"{mm(out['ball_top_z_m']):.2f} mm in the base through the fitted tip")
    return "\n".join([*lines, "", f"Adopt with `tatbot ros calib apply --run {run}`."]) + "\n"


def equip(cal: program.Calibration, fix: station.StationFix, motion: dict, *, inflate: bool = False) -> None:
    """The way checks' inputs as `calib run` sets them: the executor's motion settings, the wrist's bodies, the
    overhead camera's post, the collision guard (its keep-outs grown by their safety margins when `inflate`), the
    arm's registration, the installed tip, and the station. `fix` is in `cal`'s frame."""
    cal.motion, cal.bodies = motion, reach.wrist_bodies(cal.kin, cal.arm)
    cal.posts = program.overhead_posts(cal.repo, square.record_in_base(cal.kin, fix))
    cal.guard, text = program._guard(cal.repo, motion, cal.arm, inflate=inflate)
    cal.world_from_here = program.world_from_here(cal.repo, cal.arm, cal.kin)
    cal.clearance_m = float(motion["probe"]["clearance_m"])
    zero = np.zeros(cal.kin.n)
    mount_from_tcp = np.linalg.inv(cal.kin.frame(zero, f"{cal.arm}/tool_mount")) @ cal.kin.fk(zero)
    cal.tip0, cal.mount_in_tcp = mount_from_tcp[:3, 3], mount_from_tcp[:3, :3].T
    program.say_lean(cal)
    cal.say(f"S0: {text}")
    program.place_station(cal, fix)


def run(args) -> int:
    from tatbot_description import repo_root, robot_description
    from tatbot_motion import Kinematics, load_motion

    repo = repo_root(None)
    try:
        tool, halo_tip = fitted_tool(repo, args.arm, args.tool)
    except ToolRefusedError as error:
        print(json.dumps({"ok": False, "message": str(error)}))
        return 3
    sys.path.insert(0, str(repo / "scripts" / "lib"))
    import tatbot_runlog

    try:
        fix = program.opening_fix(args)
    except station.StaleStationError as error:
        return program.refuse(error)
    kin, fix = square.to_palette(Kinematics(robot_description(None, arms=(args.arm,)), args.arm), fix)
    run_log = program.open_run_log(tatbot_runlog, args, tool, "sweep", METHOD)
    cal = program.Calibration(None, run_log, repo, args.arm, halo_tip, 0.0, kin)
    code = 1
    try:
        equip(cal, fix, load_motion())
        overhead, fix = fix, program.touched_fix(cal, fix, tool.tool_id, camera_height=True)
        if fix is overhead and not args.height and (seed := program.other_tool_seed(cal, fix, tool.tool_id)) is not None:
            moved = fix.base_from_palette.copy()   # no touch of this tool: where the last tool's met the ball
            moved[:3, 3] += seed - np.asarray(fix.ball, float)
            fix = fix.posed(moved, seed)
        program.place_station(cal, fix)
        cal.rig = program.Rig(args.arm)
        sweep = Sweep(cal, fix, tool.tool_id, args.station, yaw_deg=args.yaw, overhead=overhead)
        code = sweep.height() if args.height else sweep.run()
    except RuntimeError as error:   # a refusal or a failed goal
        cal.say(f"stopped: {error}")
    finally:
        program.close_run(cal, run_log, code)
    print(json.dumps({"ok": code == 0, "run_dir": str(run_log.dir)}), flush=True)
    return code


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="tatbot_calib sweep", description=__doc__.split("\n\n")[0])
    program.add_run_arguments(parser)
    parser.add_argument("--height", action="store_true",
                        help="only the station touch's ball height, from the park's still (Sweep.height)")
    parser.add_argument("--yaw", type=float, default=None,
                        help="park at this yaw (deg, a multiple of 15) when the arm reaches it; the best seen otherwise")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
