"""Wrist camera observation, page-depth fitting and print/ink inspection; see ros/README.md."""
from __future__ import annotations

import collections
import contextlib
import contextvars
import functools
import hashlib
import itertools
import math
import re
import sys
import threading
import time
from typing import NamedTuple

import numpy as np
from tatbot_description import repo_root
from tatbot_description.transforms import rpy_matrix

sys.path.insert(0, str(repo_root(None) / "scripts/lib"))
import wrist_claim
import wrist_tap  # noqa: F401  (the executor's tap factory)
from rgbd_geometry import depth_points, page_height_from_depth  # noqa: F401

# The stock chain's optical frames (z forward, x right, y down): the session camera's on an arm vision.toml mounts no
# wrist camera on (a simulator's, a test's); camera_frame finds a mounted one's.
CAMERA_FRAME = "{arm}/realsense1_color_optical_frame"


def page_extent(size_m, more_m: float = 0.010) -> tuple[float, float, float, float]:
    """A page image's extent in the page frame (xmin, ymin, xmax, ymax), metres: the page and `more_m` round it."""
    hx, hy = size_m[0] / 2.0 + more_m, size_m[1] / 2.0 + more_m
    return (-hx, -hy, hx, hy)


def session_role() -> str:
    """The session camera's vision.toml role, stack.yaml page.locate.camera ("" when it names none): the wrist D405
    whose frames are a reading's own, the others voting beside it (page.locate.cameras)."""
    from tatbot_description import load_stack

    return str((load_stack()["page"].get("locate") or {}).get("camera") or "")


def camera_frame(arm: str, stream: str = "color", *, role: str | None = None) -> str:
    """The session camera's optical frame on `arm` (`stream` color or depth): the one vision.toml binds to its role
    (session_role), with the primary xArm D405 as the default."""
    import wrist_cameras

    role = session_role() if role is None else role
    bound = _bound_frames(str(wrist_cameras.registry_path(repo_root())), arm, stream) if role else {}
    return bound.get(role) or (CAMERA_FRAME if stream == "color" else DEPTH_FRAME).format(arm=arm)


@functools.lru_cache(maxsize=None)
def _bound_frames(registry: str, arm: str, stream: str) -> dict:
    """{role: optical frame} of the wrist cameras the registry at `registry` mounts on `arm` (its path keys the cache)."""
    import wrist_cameras

    return wrist_cameras.optical_frames(repo_root(), arm=arm, stream=stream)


def look_at(base_from_page: np.ndarray, xy, *, tilt_rad: float, azimuth_rad: float, distance_m: float,
            roll_rad: float = 0.0) -> np.ndarray:
    """base_from_camera `distance_m` from page point xy, tilted `tilt_rad` off the page normal toward
    azimuth `azimuth_rad` (from page x toward page y), looking at the point. At roll 0 the image x axis
    is as close to page y as the view allows; roll_rad turns the image about the view axis."""
    page = np.asarray(base_from_page, dtype=float)
    target = (page @ [xy[0], xy[1], 0.0, 1.0])[:3]
    out_dir = (np.cos(tilt_rad) * page[:3, 2] + np.sin(tilt_rad) *
               (np.cos(azimuth_rad) * page[:3, 0] + np.sin(azimuth_rad) * page[:3, 1]))
    z = -out_dir / np.linalg.norm(out_dir)
    x = page[:3, 1] - (page[:3, 1] @ z) * z
    if np.linalg.norm(x) < 1e-6:
        x = page[:3, 0] - (page[:3, 0] @ z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    x, y = np.cos(roll_rad) * x + np.sin(roll_rad) * y, -np.sin(roll_rad) * x + np.cos(roll_rad) * y
    out = np.eye(4)
    out[:3, 0], out[:3, 1], out[:3, 2], out[:3, 3] = x, y, z, target - distance_m * z
    return out


def tcp_target(base_from_camera: np.ndarray, tcp_from_camera: np.ndarray) -> np.ndarray:
    """The tcp pose that puts the camera at base_from_camera (the camera rides the wrist with the tool)."""
    return np.asarray(base_from_camera) @ np.linalg.inv(tcp_from_camera)


# The landing's rest pose, a view move's joint weights and the wrist's ranges are the arm's model's
# (config/arm-models/<model>.yaml: rest, view_weights, wrist_range_rad), read through kin.arm_model.


SIDE_LINKS = ("{arm}/link_3", "{arm}/link_4", "{arm}/link_5", "{arm}/link_6")
# The wrist's own bodies, which the pen's clearance says nothing about (wrist_bodies): its tags, the wrist cameras
# (on the xArm since 2026-11-08) and the tool mount. A view keeps each on the arm's side and BODY_CLEARANCE_M over
# the page: the last post-draw view (roll 90) of 2026-09-30 put the R7 tag cube's lowest face 33 mm over the table
# and 140-180 mm past the camera toward the palette, and 70 mm to a tag's centre kept that cube's 46 mm tags' corners
# clear. Over 51 locate views of 2026-10-23 the lower camera stood at least
# 141 mm over the page and up to 69 mm past its centre line: within a top-down view's TOP_DOWN_SIDE_M (41 of 42 were).
CAMERA_LINK = r"realsense\w*_link"   # a wrist D405's camera link in the stock chain, however its prefix names it
BODY_CLEARANCE_M = 0.070
# A view stays near the pen-down pose over its target, not the folded sleep pose: scored from the sleep pose, the
# chooser picked contortions, and one folded the wrist's tag cube of the day into the arm's own upper link (2026-09-30).
# The pen within MAX_PEN_TILT_DEG of straight down into the page, each wrist joint within MAX_WRIST_RAD of the
# reference, and the wrist's tags TAGS_UP_M or more over the tool mount along the page normal.
WRIST_TAG = r"wrist_tag\d+"


def _frames_named(kin, pattern: str) -> list[str]:
    """The frames of the arm's description named `<arm>/<pattern>`, in its order."""
    return [f.name for f in kin.model.frames if re.fullmatch(rf"{re.escape(kin.arm)}/{pattern}", f.name)]


def tag_frames(kin) -> list[str]:
    """The wrist target's tag frames on the arm (its generated wrist fiducials: the hub's stickers and its camera
    modules' tags)."""
    return _frames_named(kin, WRIST_TAG)


def camera_links(kin) -> list[str]:
    """Each wrist D405's camera link on the arm (the xArm's realsense1_link and realsense2_link)."""
    return _frames_named(kin, CAMERA_LINK)


def wrist_bodies(kin) -> list[str]:
    """The wrist's own bodies: its tags, each wrist camera's link and the tool mount."""
    return tag_frames(kin) + camera_links(kin) + _frames_named(kin, "tool_mount")
MAX_PEN_TILT_DEG = 30.0
MAX_WRIST_RAD = 0.7         # 40 deg
TAGS_UP_M = 0.030
# Each wrist joint keeps to its model's wrist_range_rad for inspect's own moves (the wrist carries the cables), and
# MAX_WRIST_RAD bends with the page.
HOVER_M = 0.120          # the reference: the pen straight down this high over the target
# The locate looks straight down on the page first (2026-10-21: views 35-40 deg off from 0.18-0.22 m saw a
# forearm print's 12 mm markers 20-35 px and squashed, and read none; hovers facing them read 40-53 px). The D405's
# colour fx is ~651 px at 1280x720, so a 12 mm marker spans 41 px from TOP_DOWN_M; the tip, on the camera's axis
# 159 mm out, then stands 31 mm over the target. The D405 sits 48 deg off the pen, so a camera within 10 deg of the
# base's z (top_down: the page levelled) tips the pen 40-55 deg, which aim's 30 deg would refuse; and its wrist tags
# then stand level with the tool mount at best, and reaches up to ~0.1 m across the page centre's y (on a forearm's
# page of 2026-10-21 the ready pose's own reached 59 mm across). The view keeps every other check, its arm joints
# within TOP_DOWN["max_arm_rad"] of the pen-down reference (the straight-down view over that page's centre: 0.71).
TOP_DOWN_M, TOP_DOWN_SIDE_M = 0.19, 0.10
TOP_DOWN = {"tilts_deg": (0, 5, 10), "distances_m": (TOP_DOWN_M,), "max_pen_tilt_deg": 60.0, "tags_up_m": 0.0,
            "max_arm_rad": 0.8}
# A straight-down view also hides the print behind the tool: the pen and the machine stand on the camera's own axis,
# over the middle of the frame. Over the silicone tile (2026-10-22, 13 views) the markers in view read 75% and those
# the tool did not cover 92% (by tool_footprint); the views are chosen by the markers they see (markers_seen) before
# their joint cost, from as high as the print's smallest marker keeps MARKER_PX a side (a 12 mm marker TOP_DOWN_M,
# an 18 mm one up to TOP_DOWN_MAX_M), looking at the print's centre or AROUND_M aside: the pen beside the print, not
# over it. There a view from 0.265 m 40 mm aside read 21 of its 23 markers, 0.75 mm rms; the deployed 50 deg view 18,
# 1.39 mm (3.86 at most).
MARKER_PX, TOP_DOWN_MAX_M, AROUND_M = 40.0, 0.27, 0.04
AROUND = ((0.0, 0.0),) + tuple((AROUND_M * np.cos(a), AROUND_M * np.sin(a)) for a in np.radians(range(0, 360, 45)))
# The datasheet's tool moved onto the gauge's measured tip (the CAD mount puts that 11 mm off it), every radius
# TOOL_PAD_M wider: of the 477 markers in view over 18 views of the silicone tile (2026-10-22) it told the read from the
# missed in 91% (the CAD tool slid a fitted 80 px in the image: 87%), and 94% of those it leaves clear were read.
TOOL_PAD_M = 0.002


def tool_footprint(kin, q, k, profile, frame: str, tip_cam=None, shape=(720, 1280)) -> np.ndarray:
    """The wrist colour image's pixels the tool covers (bool, `shape`): its datasheet profile of revolution about the
    tool mount's z (tool_spec: (z, r) from the mount toward the tip), moved so its tip lies on `tip_cam` (the gauge's
    measured tip in the camera's frame) when given, projected by `k`. The tool rides the camera, so it covers these
    pixels in every view."""
    import cv2
    from tatbot_description import names

    cam_from_mount = np.linalg.inv(kin.frame(q, frame)) @ kin.frame(q, names.tool_mount_frame(kin.arm))
    ring, out = np.linspace(0.0, 2 * np.pi, 24, endpoint=False), np.zeros(shape, np.uint8)
    points = sorted((float(z), float(r)) for z, r in profile)
    if tip_cam is not None and points:
        cam_from_mount[:3, 3] += np.asarray(tip_cam, float) - cam_from_mount[:3, :] @ [0.0, 0.0, points[-1][0], 1.0]
    for (z0, r0), (z1, r1) in zip(points, points[1:], strict=False):
        r = max(r0, r1) + TOOL_PAD_M
        rim = np.concatenate([np.c_[r * np.cos(ring), r * np.sin(ring), np.full(len(ring), z)] for z in (z0, z1)])
        rim = rim @ cam_from_mount[:3, :3].T + cam_from_mount[:3, 3]
        rim = rim[rim[:, 2] > 0.01]
        if len(rim) >= 3:
            uv = rim[:, :2] / rim[:, 2:] * k[[0, 1], [0, 1]] + k[:2, 2]
            cv2.fillConvexPoly(out, cv2.convexHull(np.clip(uv, -1e4, 1e4).astype(np.float32)).astype(np.int32), 1)
    return out.astype(bool)


def pen_down_reference(kin, solve_ik, page, xy, rest=None, height_m: float = HOVER_M):
    """Joints with the pen straight down over page point xy at `height_m`, at the pen heading (its turn about its
    own axis, free for a round tool) that keeps every joint farthest from its limits, solved from `rest` (None: the
    arm's model's); None if none solves."""
    from tatbot_session import geometry

    rest = kin.arm_model.rest if rest is None else rest
    r = kin.revolute
    lower, upper = np.asarray(kin.lower)[r], np.asarray(kin.upper)[r]
    best = None
    for yaw in np.radians(np.arange(0.0, 360.0, 30.0)):
        heading = np.eye(4)
        heading[:3, 0] = np.cos(yaw) * page[:3, 0] + np.sin(yaw) * page[:3, 1]
        try:
            q = solve_ik(kin, geometry.tool_down_pose(page, xy, height_m, heading), np.asarray(rest, float))
        except ValueError:
            continue
        margin = float(np.min(np.minimum(q[r] - lower, upper - q[r])))
        if best is None or margin > best[0]:
            best = (margin, np.asarray(q, float))
    return None if best is None else best[1]


def wrist_in_range(kin, q) -> bool:
    """Whether the wrist joints stand inside their model's wrist_range_rad."""
    low, high = np.asarray(kin.arm_model.wrist_range_rad).T
    wrist = np.asarray(q, dtype=float)[list(kin.arm_model.wrist)]
    return bool(np.all((wrist >= low) & (wrist <= high)))


def upright(kin, q, ref, page, tags, mount, *, max_pen_tilt_deg: float = MAX_PEN_TILT_DEG,
            max_wrist_rad: float = MAX_WRIST_RAD, tags_up_m: float = TAGS_UP_M) -> bool:
    """The pen mostly down, the wrist joints in their range and near the pen-down reference `ref`, the wrist's tags
    over the tool mount."""
    if not wrist_in_range(kin, q):
        return False
    down = kin.fk(ref)[:3, 2]
    if float(np.degrees(np.arccos(np.clip(kin.fk(q)[:3, 2] @ down, -1.0, 1.0)))) > max_pen_tilt_deg:
        return False
    wrist = list(kin.arm_model.wrist)
    if np.any(np.abs(np.asarray(q)[wrist] - np.asarray(ref)[wrist]) > max_wrist_rad):
        return False
    if not tags or not mount:
        return True
    under = kin.frame(q, mount)[:3, 3] @ page[:3, 2]
    return all(float(kin.frame(q, f)[:3, 3] @ page[:3, 2] - under) >= tags_up_m for f in tags)


def frames_of(kin, q, names) -> list[str]:
    """The named frames (`{arm}` filled) that this arm's description has; the others are skipped."""
    out = []
    for name in (n.format(arm=kin.arm) for n in names):
        try:
            kin.frame(q, name)
        except ValueError:
            continue
        out.append(name)
    return out


def on_side(kin, q, frames, max_y: float | None) -> bool:
    """Every named frame at base y <= max_y (None: no limit)."""
    return max_y is None or all(float(kin.frame(q, f)[1, 3]) <= max_y for f in frames)


def view_clear(kin, q, page, *, margin_rad: float, clearance_m: float, body, body_clearance_m: float, side,
               max_y: float | None, posture=None) -> bool:
    """A view's joints clear of their limits, the pen `clearance_m` and the wrist's bodies `body_clearance_m`
    over the page, the side frames at base y <= max_y, and `posture(q)` (upright) when given."""
    r = kin.revolute
    if np.any(q[r] < np.asarray(kin.lower)[r] + margin_rad) or np.any(q[r] > np.asarray(kin.upper)[r] - margin_rad):
        return False
    if posture is not None and not posture(q):
        return False
    if float((kin.fk(q)[:3, 3] - page[:3, 3]) @ page[:3, 2]) < clearance_m:
        return False
    if any(float((kin.frame(q, f)[:3, 3] - page[:3, 3]) @ page[:3, 2]) < body_clearance_m for f in body):
        return False
    return on_side(kin, q, side, max_y)


VIEW_SELF_MARGIN_M = 0.015    # a view itself stands this far past the guard's floor; its way at least at the floor


def path_clear(self_gap, q_from, q_to, samples: int = 12, end_margin_m: float = VIEW_SELF_MARGIN_M) -> bool:
    """The straight joint-space way from q_from to q_to (ready.joint_move is one) never comes onto the arm itself:
    `self_gap(q)` (tatbot_motion.collision.Guard.self_gap, m) stays >= end_margin_m at q_to and nowhere under
    0 or where it starts. The client's inspect moves bypass the session's guard, so the choice checks its way."""
    q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
    floor = min(0.0, float(self_gap(q_from)))
    if float(self_gap(q_to)) < end_margin_m:
        return False
    return all(float(self_gap(q_from + s * (q_to - q_from))) >= floor for s in np.linspace(0.0, 1.0, samples)[1:-1])


def view_targets(page, xy, tcp_from_cam, down, *, tilts_deg, distances_m, azimuths, rolls_deg,
                 max_pen_tilt_deg: float, around=((0.0, 0.0),)):
    """Each candidate view ({"tilt_deg", "azimuth_deg", "distance_m", "roll_deg", "aside_m"}, base_from_tcp target)
    looking at xy, or at xy moved by each of `around`, whose pen stays within max_pen_tilt_deg of `down`, before any
    IK: most of the grid never needs solving."""
    cos_max = float(np.cos(np.radians(max_pen_tilt_deg)))
    for tilt, d, (dx, dy) in itertools.product(np.asarray(list(tilts_deg), dtype=float), distances_m, around):
        for az in np.asarray(azimuths, dtype=float):
            for roll in np.asarray(list(rolls_deg), dtype=float):
                cam = look_at(page, (xy[0] + dx, xy[1] + dy), tilt_rad=np.radians(tilt), azimuth_rad=az, distance_m=d,
                              roll_rad=np.radians(roll))
                target = tcp_target(cam, tcp_from_cam)
                if float(target[:3, 2] @ down) >= cos_max:
                    yield ({"tilt_deg": float(tilt), "azimuth_deg": float(np.degrees(az)) % 360, "distance_m": float(d),
                            "roll_deg": float(roll), "aside_m": [float(dx), float(dy)]}, target)


def aim(kin, solve_ik, base_from_page, xy, q_seed, *, frame: str, clearance_m: float, azimuths=None,
        tilts_deg=(20, 30, 35, 40, 45, 50), distances_m=(0.18, 0.20, 0.22, 0.24), rolls_deg=range(0, 360, 45),
        rest=None, max_y: float | None = None, margin_rad: float = 0.0667, body_clearance_m: float = BODY_CLEARANCE_M,
        reference=None, self_gap=None, max_pen_tilt_deg: float = MAX_PEN_TILT_DEG, tags_up_m: float = TAGS_UP_M,
        max_arm_rad: float | None = None, see=None, around=((0.0, 0.0),)):
    """Joints that point the camera at page point xy with the pen at least `clearance_m` over the page: the
    least contorted of every reachable view, tilt x azimuth (default every 15 deg) x distance x roll about the
    view axis (rectification does not care which way the image is turned).

    A view stays upright (upright): the pen within `max_pen_tilt_deg` of straight down, each wrist joint inside
    its model's wrist_range_rad and within MAX_WRIST_RAD of the pen-down `reference` over xy (pen_down_reference, solved from `rest`), and the wrist's
    tags `tags_up_m` over the tool mount. It is seeded at the reference and scored by the weighted
    joint distance from it: scored from the folded sleep pose, the chooser picked contortions, and one folded
    the wrist's tag cube of the day into the arm's own upper link (2026-09-30). With `self_gap` (Guard.self_gap for this arm) the view
    and the straight joint way to it from q_seed keep the arm off itself (path_clear).
    The wrist D405 sits ~48 deg off the pen axis and ~160 mm from the tip. The nearest default search distance
    is 180 mm (~3.6 px/mm nominal optical scale). The inspection client requests 15 mm pen clearance by default.
    The pose is selected relative to the pen-down reference. The inspection client's `max_y` keeps the named
    camera and wrist frames at or below the design’s base-y limit. The wrist bodies also stay at least
    `body_clearance_m` over the page.
    A view whose revolute joints come within `margin_rad` of their limits is skipped (ready.MARGIN_RAD, twice
    the planner's guard): the next plan starts from it, and one left joint_1 at -0.004 rad, which the planner
    refused to leave (bench 2026-09-27). With `max_arm_rad`, the placing joints (`base`, `shoulder`, `elbow` roles;
    `joint1`-`joint4` on the xArm) stay within it of the reference too.
    With `see` (base_from_camera -> the print's markers it sees: markers_seen) the views seeing the most that are
    reachable come first, solved in that order (most never are), and `around` moves the point looked at aside.
    Returns (q, {"tilt_deg", "azimuth_deg", "distance_m", "roll_deg", "aside_m", "seen", "cost"}) or None."""
    page = np.asarray(base_from_page, dtype=float)
    tcp_from_cam = np.linalg.inv(kin.fk(q_seed)) @ kin.frame(q_seed, frame)
    body = wrist_bodies(kin)
    side = [frame] + frames_of(kin, q_seed, SIDE_LINKS) + body   # the xArm's are its wrist bodies
    azimuths = np.radians(np.arange(0, 360, 15)) if azimuths is None else np.asarray(azimuths, dtype=float)
    ref = pen_down_reference(kin, solve_ik, page, xy, rest) if reference is None else np.asarray(reference, float)
    if ref is None:
        return None
    seed = ref.copy()
    placing = list(kin.arm_model.of_roles("base", "shoulder", "elbow"))   # the arm, not its wrist
    weights = np.asarray(kin.arm_model.view_weights)
    tags, mount = tag_frames(kin), (frames_of(kin, q_seed, ("{arm}/tool_mount",)) or [None])[0]

    def accept(q):
        return (upright(kin, q, seed, page, tags, mount, max_pen_tilt_deg=max_pen_tilt_deg, tags_up_m=tags_up_m)
                and (max_arm_rad is None or float(np.max(np.abs(q[placing] - seed[placing]))) <= max_arm_rad)
                and (self_gap is None or path_clear(self_gap, q_seed, q)))

    views = list(view_targets(page, xy, tcp_from_cam, kin.fk(seed)[:3, 2], tilts_deg=tilts_deg, distances_m=distances_m,
                              azimuths=azimuths, rolls_deg=rolls_deg, max_pen_tilt_deg=max_pen_tilt_deg, around=around))
    for view, target in views:
        view["seen"] = 0 if see is None else see(target @ tcp_from_cam)
    best = None
    for view, target in sorted(views, key=lambda vt: -vt[0]["seen"]):
        if best is not None and view["seen"] < best[1]["seen"]:
            break   # every view seeing as many as the best reachable one is solved
        try:
            q = solve_ik(kin, target, seed)
        except ValueError:
            continue
        if not view_clear(kin, q, page, margin_rad=margin_rad, clearance_m=clearance_m, body=body,
                          body_clearance_m=body_clearance_m, side=side, max_y=max_y, posture=accept):
            continue
        cost = float(np.sum(weights * (q - seed) ** 2))
        if best is None or cost < best[1]["cost"]:
            best = (q, {**view, "cost": cost})
    return best


def top_down(kin, solve_ik, base_from_page, xy, q_seed, *, max_y: float | None = None, **kw):
    """aim's view of page point xy looking straight down (TOP_DOWN): about the page levelled (its z turned the least
    onto the base's, its centre kept), the side line TOP_DOWN_SIDE_M farther."""
    from tatbot_session.closeup import _turn

    level = np.array(base_from_page, float)
    level[:3, :3] = _turn(level[:3, 2], [0.0, 0.0, 1.0]) @ level[:3, :3]
    return aim(kin, solve_ik, level, xy, q_seed, max_y=None if max_y is None else max_y + TOP_DOWN_SIDE_M,
               **{**TOP_DOWN, **kw})


# The locate's first look, wide -> narrow: the overhead places the print within a few mm, then the pen goes square
# to the page over its centre, page.locate.over_m up, at the ready move's heading and IK branch (the gauge holds' own arm
# configuration, so the ready move under it only descends), and both wrist D405s read the print there; it rises to the
# next height when they read too little, and the top-down views (top_down, aim) come only after. Over 37 setups'
# overhead pages (2026-10-16..24) the 50 mm view was reachable on every one and stood all six of the 981a tile's
# markers in both cameras (markers_seen); the silicone tile 22 of 23, the forearm's 3x4 five or six of twelve. The
# top-down views took ~30 s of view search and two ~5.5 rad swings (rest -> view, view -> holds) of a 160 s setup.


def over_centre(kin, solve_ik, base_from_page, xy, q_seed, heading, *, frame: str, clearance_m: float,
                height_m: float, seed=None, margin_rad: float = 0.0667, body_clearance_m: float = BODY_CLEARANCE_M,
                self_gap=None, see=None):
    """Joints with the pen square to the page `height_m` over page point xy at `heading` (a tcp pose whose x axis is
    the pen's heading), solved from `seed`, as a locate view: clear of the limits, the pen and the wrist's bodies over
    the page (view_clear), its straight way from q_seed off the arm itself (path_clear); with `see`, the print's markers
    the camera `frame` sees there (else None). (q, {"over_m", "seen"}) or None. No side line: the ready pose under it
    has none, and a wrist tag stood 1-13 mm past the top-down views' over 5 of those 37 pages."""
    from tatbot_session import geometry, ready

    page = np.asarray(base_from_page, float)
    start = ready.default_seed(kin) if seed is None else np.asarray(seed, float).copy()
    try:
        q = np.asarray(solve_ik(kin, geometry.tool_down_pose(page, xy, height_m, heading), start), float)
    except ValueError:
        return None
    body = wrist_bodies(kin)
    if not view_clear(kin, q, page, margin_rad=margin_rad, clearance_m=clearance_m, body=body,
                      body_clearance_m=body_clearance_m, side=[], max_y=None,
                      posture=None if self_gap is None else (lambda v: path_clear(self_gap, q_seed, v))):
        return None
    return q, {"over_m": float(height_m), "seen": None if see is None else int(see(kin.frame(q, frame)))}


SEARCH_BAND_M = 0.05      # the skin a search reads: within this of the last page along its normal (a limb moved since)
SEARCH_MIN_POINTS = 50    # ... and a search point needs this many of its depth points about it


def skin_aims(points, half, *, lift_m: float, band_m: float = SEARCH_BAND_M,
              min_points: int = SEARCH_MIN_POINTS) -> list[dict]:
    """A wrist search's aims over the skin the overhead's depth reads when it reads no print: `points` (N, 3) in the
    last page's frame. Centred on the skin there now (the median of its points within twice `half`, the print's
    extent about its centre, of the last page's: a stale page put the views and holds on a forearm's flank,
    2026-10-21), that centre and the eight points `half` from it, each with min_points of the skin within `half` of
    it, the centre first; each with its rise, `lift_m` over the highest of those points and never below the page,
    which its view keeps its standoff over. No surface is fitted to the skin: each aim stands over its own highest
    point."""
    p = np.asarray(points, float).reshape(-1, 3)
    hx, hy = half
    p = p[np.isfinite(p).all(axis=1) & (np.abs(p[:, 2]) <= band_m) & (np.abs(p[:, 0]) <= 2 * hx) &
          (np.abs(p[:, 1]) <= 2 * hy)]
    at, out = np.median(p[:, :2], axis=0) if len(p) else np.zeros(2), []
    for xy in (at + [i * hx, j * hy] for i in (0, -1, 1) for j in (0, -1, 1)):
        near = p[(np.abs(p[:, 0] - xy[0]) <= hx) & (np.abs(p[:, 1] - xy[1]) <= hy), 2]
        if len(near) >= min_points:
            out.append({"xy": [float(v) for v in xy], "rise_m": max(float(near.max()) + lift_m, 0.0),
                        "points": int(len(near))})
    return sorted(out, key=lambda a: float(np.hypot(*(np.asarray(a["xy"]) - at))))


WIDE_SEARCH_M = 0.15   # with no skin by the last page, the mat this far about it is read for skin (the arm's reach)
RAISED_M = (0.015, 0.12)   # ... skin standing this far over the mat there (its 10th percentile of depth): a
# forearm on its rest, not the mat, nor an arm's wrist or a hand over it


def wide_aims(points, half, *, lift_m: float, reach_m: float = WIDE_SEARCH_M, raised_m=RAISED_M,
              min_points: int = SEARCH_MIN_POINTS) -> list[dict]:
    """skin_aims about the skin nearest the last page anywhere within reach_m of it, when none lies by it: a limb
    put back elsewhere on the mat (2026-10-21: the overhead's depth read no skin within 50 mm of the last page's
    plane about it, the forearm moved since). The skin is what stands raised_m (lowest, highest) over the mat (no
    surface fitted); its min_points nearest the last page's centre centre the search, at their median height. Aims
    as skin_aims', in the last page's frame, "wide" set; none without such skin. They only aim views: a view places
    the page only by markers that agree with their printed layout."""
    p = np.asarray(points, float).reshape(-1, 3)
    p = p[np.isfinite(p).all(axis=1) & (np.abs(p[:, 0]) <= reach_m) & (np.abs(p[:, 1]) <= reach_m)]
    if len(p) < min_points:
        return []
    over = p[:, 2] - np.percentile(p[:, 2], 10)
    up = p[(over > raised_m[0]) & (over < raised_m[1])]
    if len(up) < min_points:
        return []
    nearest = up[np.argsort(np.hypot(up[:, 0], up[:, 1]))[:min_points]]
    shift = np.r_[np.median(nearest[:, :2], axis=0), np.median(nearest[:, 2])]
    return [{**a, "xy": [a["xy"][0] + float(shift[0]), a["xy"][1] + float(shift[1])],
             "rise_m": a["rise_m"] + float(shift[2]), "wide": True}
            for a in skin_aims(up - shift, half, lift_m=lift_m, min_points=min_points)]   # the skin, not the mat


def newest_run(root, name: str = ""):
    """The ros-draw run to inspect: `name`, else the newest holding page.json and program.json."""
    runs = sorted(p for p in root.glob("2*") if (p / "page.json").is_file() and (p / "program.json").is_file())
    run = (root / name) if name else (runs[-1] if runs else None)
    return run if run is not None and (run / "page.json").is_file() else None


def page_grid(extent_m, px_per_mm: float):
    """Page-frame (x, y) of every pixel centre of a page image covering extent_m = (xmin, ymin, xmax,
    ymax), row 0 at ymax (the top of the print), column 0 at xmin."""
    xmin, ymin, xmax, ymax = extent_m
    step = 1e-3 / px_per_mm
    xs = xmin + (np.arange(int(round((xmax - xmin) / step))) + 0.5) * step
    ys = ymax - (np.arange(int(round((ymax - ymin) / step))) + 0.5) * step
    return np.meshgrid(xs, ys)


SKIN_FACING = 0.3   # a curved page's skin is rectified where it faces the camera within ~73 deg
_GRID_SURFACE_CACHE_SIZE = 8
_GRID_SURFACE_LOCK = threading.Lock()
_GRID_SURFACE_CACHE: collections.OrderedDict = collections.OrderedDict()


def _project_cam(cam: np.ndarray, k: np.ndarray, dist: np.ndarray) -> np.ndarray:
    x, y = cam[:, 0] / cam[:, 2], cam[:, 1] / cam[:, 2]
    k1, k2, p1, p2, k3 = (list(np.asarray(dist, float)) + [0.0] * 5)[:5]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.c_[k[0, 0] * xd + k[0, 2], k[1, 1] * yd + k[1, 2]]


def _surface_grid_local(surface, extent_m, px_per_mm: float):
    """Cached page-frame (shape, uv_grid, local_points, local_normals) for a PageSurface on page_grid(extent_m, px_per_mm).

    A curved page keeps one HeightField and Chart across every frame of a draw while only cam_from_page changes;
    caching the chart-inversion and spline evaluation avoids repeating them on the same grid every frame.
    """
    h = hashlib.blake2b(digest_size=16)
    h.update(np.ascontiguousarray(surface.height.coeffs).tobytes())
    h.update(np.ascontiguousarray(surface.chart.u).tobytes())
    h.update(np.ascontiguousarray(surface.chart.v).tobytes())
    key = (tuple(float(v) for v in extent_m), float(px_per_mm),
           tuple(float(v) for v in surface.height.extent),
           float(surface.chart.x0), float(surface.chart.y0), float(surface.chart.step),
           surface.height.coeffs.shape, surface.chart.u.shape, h.digest())
    with _GRID_SURFACE_LOCK:
        cached = _GRID_SURFACE_CACHE.get(key)
        if cached is not None:
            _GRID_SURFACE_CACHE.move_to_end(key)
            return cached
    gx, gy = page_grid(extent_m, px_per_mm)
    page = np.c_[gx.ravel(), gy.ravel()]
    local, normals = surface.lift_local(page)
    entry = (gx.shape, page, local, normals)
    with _GRID_SURFACE_LOCK:
        _GRID_SURFACE_CACHE[key] = entry
        _GRID_SURFACE_CACHE.move_to_end(key)
        while len(_GRID_SURFACE_CACHE) > _GRID_SURFACE_CACHE_SIZE:
            _GRID_SURFACE_CACHE.popitem(last=False)
    return entry


def _grid_to_pixel(extent_m, px_per_mm: float, base_from_page: np.ndarray, base_from_camera: np.ndarray,
                   k: np.ndarray, dist: np.ndarray, surface=None) -> tuple[tuple[int, int], np.ndarray, np.ndarray]:
    from tatbot_motion.surface import PageSurface

    if surface is not None and type(surface) is PageSurface:
        shape, page, local, normals = _surface_grid_local(surface, extent_m, px_per_mm)
        pose = np.asarray(base_from_page, float)
        lifted = local @ pose[:3, :3].T + pose[:3, 3]
        normals_base = normals @ pose[:3, :3].T
        cam_from_base = np.linalg.inv(base_from_camera)
        cam = (cam_from_base @ np.c_[lifted, np.ones(len(lifted))].T)[:3].T
        facing = -np.sum((normals_base @ cam_from_base[:3, :3].T) * cam, axis=1) / np.linalg.norm(cam, axis=1)
        cam[facing < SKIN_FACING] = np.nan
        return shape, page, _project_cam(cam, k, dist)
    gx, gy = page_grid(extent_m, px_per_mm)
    page = np.c_[gx.ravel(), gy.ravel()]
    return gx.shape, page, page_to_pixel(page, base_from_page, base_from_camera, k, dist, surface)


def page_to_pixel(points_page: np.ndarray, base_from_page: np.ndarray, base_from_camera: np.ndarray,
                  k: np.ndarray, dist: np.ndarray, surface=None) -> np.ndarray:
    """Pixel (u, v) of page-plane points (N, 2), with the Brown-Conrady distortion (k1 k2 p1 p2 k3). With a curved
    page's `surface` (tatbot_motion.surface.PageSurface, its base base_from_page) the points are print points (u, v)
    on it (PageSurface.lift), not on the plane."""
    pts = np.asarray(points_page, dtype=float).reshape(-1, 2)
    if surface is None:
        homog = np.c_[pts, np.zeros(len(pts)), np.ones(len(pts))]
        cam = (np.linalg.inv(base_from_camera) @ base_from_page @ homog.T)[:3].T
    else:   # print points on the skin; where it faces away from the camera (past a forearm's flank), no pixel
        lifted, normals = surface.moved(base_from_page).lift(pts)
        cam_from_base = np.linalg.inv(base_from_camera)
        cam = (cam_from_base @ np.c_[lifted, np.ones(len(lifted))].T)[:3].T
        facing = -np.sum((normals @ cam_from_base[:3, :3].T) * cam, axis=1) / np.linalg.norm(cam, axis=1)
        cam[facing < SKIN_FACING] = np.nan
    return _project_cam(cam, k, dist)


def rectify(image: np.ndarray, base_from_page, base_from_camera, k, dist, extent_m, px_per_mm: float,
            surface=None) -> np.ndarray:
    """The camera image resampled onto the page plane (page_grid layout); outside the frame is black. With a
    curved page's `surface` onto it, in the print's millimetres (page_to_pixel)."""
    import cv2

    shape, _, uv = _grid_to_pixel(extent_m, px_per_mm, base_from_page, base_from_camera, k, dist, surface)
    uv = np.where(np.isfinite(uv), uv, -1.0)   # unseen skin: outside the image, black
    mx = uv[:, 0].reshape(shape).astype(np.float32)
    my = uv[:, 1].reshape(shape).astype(np.float32)
    return cv2.remap(image, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def to_image_px(points_m, extent_m, px_per_mm: float) -> np.ndarray:
    """Page-frame metres -> page-image pixel coordinates (float)."""
    xmin, _, _, ymax = extent_m
    p = np.asarray(points_m, dtype=float).reshape(-1, 2)
    return np.c_[(p[:, 0] - xmin) * 1000 * px_per_mm, (ymax - p[:, 1]) * 1000 * px_per_mm]


def overlay(page_image: np.ndarray, program: dict, clear_m, extent_m, px_per_mm: float) -> np.ndarray:
    """Planned strokes (thin red) and the clear-centre outline (green) over a page image."""
    import cv2

    out = page_image.copy() if page_image.ndim == 3 else cv2.cvtColor(page_image, cv2.COLOR_GRAY2BGR)
    hx, hy = clear_m[0] / 2, clear_m[1] / 2
    box = to_image_px([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]], extent_m, px_per_mm)
    cv2.polylines(out, [np.round(box).astype(np.int32)], True, (0, 200, 0), 1, cv2.LINE_AA)
    for op in program.get("ops", []):
        if op.get("op") != "stroke":
            continue
        pts = op["points_m"] + ([op["points_m"][0]] if op.get("closed") else [])
        px = np.round(to_image_px(pts, extent_m, px_per_mm)).astype(np.int32)
        cv2.polylines(out, [px], False, (0, 0, 255), 1, cv2.LINE_AA)
    return out


def median_stack(images) -> np.ndarray:
    """Pixelwise median of same-sized page images, ignoring black (outside a frame) pixels."""
    arr = np.stack([np.asarray(i, dtype=np.float32) for i in images])
    mask = arr.reshape(arr.shape[0], arr.shape[1], arr.shape[2], -1).max(axis=-1) > 0
    arr[~mask] = np.nan
    med = np.nanmedian(arr, axis=0)
    return np.nan_to_num(med, nan=0.0).astype(np.uint8)


def configured_serial() -> str:
    """The session camera's serial (session_role, through vision.toml), "" when stack.yaml names none: every opener's
    default, as a second D405 shares the ros node's USB (2026-10-23) and no serial opened whichever enumerated
    first."""
    import wrist_cameras

    if not (role := session_role()):
        return ""
    for camera in wrist_cameras.registry(repo_root()):
        if camera["role"] == role:
            return camera["serial"]
    raise RuntimeError(f"stack.yaml page.locate.camera {role!r}: no D405 of that role in vision.toml")


def wrist_source(stack: dict | None = None) -> dict:
    """stack.yaml `wrist_source`: who opens the wrist D405s (ros/README.md, beside the wrist tap).
    `mode: device` (the default) opens each one in the reading's own process (WristCamera); `owner` reads them from
    their owner's stream (owner_camera)."""
    from tatbot_description import load_stack

    source = dict(((stack if stack is not None else load_stack()).get("wrist_source")) or {})
    if (mode := source.setdefault("mode", "device")) not in ("device", "owner"):
        raise ValueError(f"stack.yaml wrist_source.mode {mode!r}: device or owner")
    return source


_UNSET = object()
_DEFAULT_EXPOSURE: contextvars.ContextVar = contextvars.ContextVar("_DEFAULT_EXPOSURE", default=_UNSET)
_EXPOSURE_KEYS = frozenset({"auto_gain_limit", "auto_exposure_limit_us", "roi"})
_ROI_ROLES = frozenset({"wrist_1", "wrist_2", "default"})
_D405_GAIN_MIN, _D405_GAIN_MAX = 16.0, 248.0


def _finite_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    try:
        out = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _optional_limit(value, name: str, *, low: float | None = None, high: float | None = None) -> float | None:
    if value is None:
        return None
    out = _finite_number(value, name)
    if out == 0.0:
        return None
    if out < 0.0 or (low is not None and out < low) or (high is not None and out > high):
        bounds = f"[{low:g}, {high:g}]" if low is not None and high is not None else "> 0"
        raise ValueError(f"{name} must be 0/null or in {bounds}, got {out!r}")
    return out


def _normalized_roi(value, name: str) -> tuple[float, float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{name} must be [min_x, min_y, max_x, max_y], got {value!r}")
    x0, y0, x1, y1 = (_finite_number(v, name) for v in value)
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(f"{name} must satisfy 0 <= min < max <= 1, got {value!r}")
    return (x0, y0, x1, y1)


def wrist_exposure_config(raw: dict | None) -> dict:
    """Validate and normalize stack.yaml `wrist_source.exposure` settings."""
    if raw is None:
        return {
            "auto_gain_limit": None, "auto_exposure_limit_us": None,
            "auto_gain_limit_disable": False, "auto_exposure_limit_disable": False, "roi": {},
        }
    if not isinstance(raw, dict):
        raise ValueError(f"wrist_source.exposure must be a mapping, got {type(raw).__name__}")
    for key in raw:
        if not isinstance(key, str):
            raise ValueError(f"wrist_source.exposure keys must be strings, got {key!r}")
    if unknown := sorted(set(raw) - _EXPOSURE_KEYS):
        raise ValueError(f"wrist_source.exposure has unknown keys: {unknown}")
    roi_raw = raw.get("roi")
    if roi_raw is not None and not isinstance(roi_raw, dict):
        raise ValueError(f"wrist_source.exposure.roi must be a mapping, got {type(roi_raw).__name__}")
    roi: dict[str, tuple[float, float, float, float]] = {}
    for role, box in (roi_raw or {}).items():
        if not isinstance(role, str) or role not in _ROI_ROLES:
            raise ValueError(f"wrist_source.exposure.roi has unknown role {role!r}; expected one of {sorted(_ROI_ROLES)}")
        if box is None:
            raise ValueError(f"wrist_source.exposure.roi.{role} must be [min_x, min_y, max_x, max_y], got None")
        roi[role] = _normalized_roi(box, f"wrist_source.exposure.roi.{role}")
    gain_limit = _optional_limit(raw.get("auto_gain_limit"), "wrist_source.exposure.auto_gain_limit",
                                 low=_D405_GAIN_MIN, high=_D405_GAIN_MAX)
    exp_limit = _optional_limit(raw.get("auto_exposure_limit_us"), "wrist_source.exposure.auto_exposure_limit_us")
    return {
        "auto_gain_limit": gain_limit,
        "auto_exposure_limit_us": exp_limit,
        "auto_gain_limit_disable": "auto_gain_limit" in raw and gain_limit is None,
        "auto_exposure_limit_disable": "auto_exposure_limit_us" in raw and exp_limit is None,
        "roi": roi,
    }


def roi_pixels(frac: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int]:
    """Convert normalized ROI (min_x, min_y, max_x, max_y) in [0, 1] to inclusive pixel bounds
    using half-away-from-zero rounding (`floor(x * dim + 0.5)`) matching `visiond`."""
    if (isinstance(width, bool) or isinstance(height, bool)
            or not isinstance(width, int) or not isinstance(height, int)
            or width < 2 or height < 2):
        raise ValueError(f"ROI requires frame dimensions >= 2x2, got {width}x{height}")
    x0, y0, x1, y1 = _normalized_roi(frac, "roi")
    min_x = max(0, min(width - 2, math.floor(x0 * width + 0.5)))
    max_x = max(min_x + 1, min(width - 1, math.floor(x1 * width + 0.5) - 1))
    min_y = max(0, min(height - 2, math.floor(y0 * height + 0.5)))
    max_y = max(min_y + 1, min(height - 1, math.floor(y1 * height + 0.5) - 1))
    return (min_x, min_y, max_x, max_y)


def _camera_role(serial: str) -> str:
    """Resolve a wrist D405's vision.toml role from its serial, or '' when absent."""
    if not serial:
        return ""
    try:
        import wrist_cameras

        for camera in wrist_cameras.registry(repo_root()):
            if camera["serial"] == serial:
                return str(camera["role"])
    except Exception:
        return ""
    return ""


def _exposure_sensors(device) -> list:
    if hasattr(device, "first_depth_sensor"):
        with contextlib.suppress(RuntimeError, TypeError, ValueError, AttributeError):
            return [device.first_depth_sensor()]
    if hasattr(device, "query_sensors"):
        with contextlib.suppress(RuntimeError, TypeError, ValueError, AttributeError):
            return list(device.query_sensors())
    return []


def _clamp_and_quantize(value: float, rng) -> float:
    low, high = float(rng.min), float(rng.max)
    if not (math.isfinite(low) and math.isfinite(high)) or low > high:
        return float(value)
    clamped = max(low, min(high, float(value)))
    step = float(getattr(rng, "step", 0.0))
    if math.isfinite(step) and step > 0.0:
        steps = math.floor((clamped - low) / step + 0.5)
        clamped = max(low, min(high, low + steps * step))
    return clamped


def _ensure_auto_exposure(rs, sensor) -> None:
    opts = getattr(rs, "option", None)
    if opts is None or not (hasattr(sensor, "supports") and hasattr(sensor, "set_option")):
        return
    ae_opt = getattr(opts, "enable_auto_exposure", None)
    if ae_opt is None:
        return
    try:
        if sensor.supports(ae_opt):
            sensor.set_option(ae_opt, 1.0)
    except (RuntimeError, TypeError, ValueError) as error:
        print(f"wrist D405 exposure: enable_auto_exposure 1 not set ({error})", file=sys.stderr, flush=True)


def _disable_ae_limit(rs, sensor, toggle_name: str, label: str) -> bool:
    opts = getattr(rs, "option", None)
    if opts is None or not (hasattr(sensor, "supports") and hasattr(sensor, "set_option")):
        return False
    toggle_opt = getattr(opts, toggle_name, None)
    if toggle_opt is None:
        return False
    try:
        if not sensor.supports(toggle_opt):
            return False
        sensor.set_option(toggle_opt, 0.0)
        return True
    except (RuntimeError, TypeError, ValueError) as error:
        print(f"wrist D405 exposure: {label} disable not set ({error})", file=sys.stderr, flush=True)
        return False


def _apply_ae_limit(rs, sensor, toggle_name: str, opt_name: str, value: float, label: str) -> float | None:
    opts = getattr(rs, "option", None)
    if opts is None or not (hasattr(sensor, "supports") and hasattr(sensor, "set_option")):
        return None
    limit_opt = getattr(opts, opt_name, None)
    if limit_opt is None:
        return None
    try:
        if not sensor.supports(limit_opt):
            return None
        _ensure_auto_exposure(rs, sensor)
        toggle_opt = getattr(opts, toggle_name, None)
        if toggle_opt is not None and sensor.supports(toggle_opt):
            sensor.set_option(toggle_opt, 1.0)
        clamped = float(value)
        if hasattr(sensor, "get_option_range"):
            clamped = _clamp_and_quantize(clamped, sensor.get_option_range(limit_opt))
        sensor.set_option(limit_opt, clamped)
        return float(sensor.get_option(limit_opt)) if hasattr(sensor, "get_option") else clamped
    except (RuntimeError, TypeError, ValueError) as error:
        print(f"wrist D405 exposure: {label} {value:g} not set ({error})", file=sys.stderr, flush=True)
        return None


def _as_roi_sensor(rs, sensor):
    if hasattr(sensor, "is_roi_sensor") and hasattr(sensor, "as_roi_sensor"):
        with contextlib.suppress(RuntimeError, TypeError, ValueError):
            return sensor.as_roi_sensor() if sensor.is_roi_sensor() else None
        return None
    if hasattr(sensor, "set_region_of_interest"):
        return sensor
    roi_cls = getattr(rs, "roi_sensor", None)
    if roi_cls is not None:
        with contextlib.suppress(RuntimeError, TypeError, ValueError):
            return roi_cls(sensor)
    return None


def _set_sensor_roi(rs, roi_sensor, bounds: tuple[int, int, int, int]) -> tuple[bool, list[int] | None, str | None]:
    roi_cls = getattr(rs, "region_of_interest", None)
    if roi_cls is None:
        return False, None, "region_of_interest unavailable"
    roi = roi_cls()
    roi.min_x, roi.min_y, roi.max_x, roi.max_y = bounds
    roi_sensor.set_region_of_interest(roi)
    if hasattr(roi_sensor, "get_region_of_interest"):
        try:
            actual = roi_sensor.get_region_of_interest()
            return True, [int(actual.min_x), int(actual.min_y), int(actual.max_x), int(actual.max_y)], None
        except (RuntimeError, TypeError, ValueError, AttributeError) as err:
            return True, None, str(err)
    return True, None, "get_region_of_interest unsupported"


# Fixed device modes shared by both wrists, independent of USB negotiation.
WRIST_PROFILES = {"precision": (1280, 720, 5), "live": (848, 480, 10)}


def open_wrist_camera(serial: str = "", *, stack: dict | None = None, profile: str = "precision", **kwargs):
    """The wrist D405 `serial` (stack.yaml's by role when empty) as `wrist_source` has it: WristCamera(serial,
    **kwargs) opened here, or owner_camera.OwnerWristCamera on the owner's stream. Every reading opens its camera
    through this, so with an owner nothing else opens a D405."""
    if profile not in WRIST_PROFILES:
        raise ValueError(f"unknown wrist profile {profile!r}")
    source = wrist_source(stack)
    if source["mode"] == "device":
        width, height, fps = WRIST_PROFILES[profile]
        kwargs.update(width=width, height=height, fps=fps, strict_rate=True)
        if "exposure" in source:
            kwargs.setdefault("exposure", source["exposure"])
        token = _DEFAULT_EXPOSURE.set(source.get("exposure"))
        try:
            return WristCamera(serial, **kwargs)
        finally:
            _DEFAULT_EXPOSURE.reset(token)
    from tatbot_session import owner_camera

    return owner_camera.OwnerWristCamera(serial, socket=str(source.get("socket", owner_camera.SOCKET)),
                                         keep=int(source.get("keep", owner_camera.KEEP)),
                                         wait_s=float(source.get("wait_s", owner_camera.WAIT_S)), **kwargs)


def _on_usb(rs, serial: str) -> bool:
    """Whether the D405 `serial` is on USB now. A pipeline started for an absent camera waits for it at each rate
    WristCamera tries, about 30 s in all, and while the session's preview did that for both unplugged wrist D405s its
    safety state stopped publishing and a wake was refused (2026-12-18)."""
    info = rs.camera_info.serial_number
    return any(device.get_info(info) == serial for device in rs.context().query_devices())


def tracking_camera(ex):
    """Release a device setup stream before opening live. Owner and simulated streams stay open."""
    cam = ex.take_camera()
    if cam is not None:
        if not isinstance(cam, WristCamera):
            return cam
        cam.close()
        # A secondary still settling exposure closes itself as soon as its open completes.
        if cam.preview is not None:
            cam.preview.thread.join(timeout=wrist_claim.JOIN_S)
    try:
        return ex.wrist_camera("", profile="live")
    except RuntimeError as error:
        if cam is None:
            raise
        # A failed mode change must not discard a usable tracking camera.
        print(f"Live wrist stream unavailable ({error}), reopening precision for tracking",
              file=sys.stderr, flush=True)
        return ex.wrist_camera("", profile="precision")


def _exposure(rs, frame):
    values = {}
    for name in ("actual_exposure", "gain_level", "auto_exposure",
                 "exposure_roi_left", "exposure_roi_right", "exposure_roi_top", "exposure_roi_bottom"):
        try:
            key = getattr(rs.frame_metadata_value, name)
            if frame.supports_frame_metadata(key):
                values[name] = frame.get_frame_metadata(key)
        except (AttributeError, RuntimeError):
            pass
    return values


def _finite_opt_num(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None


def _valid_roi_px(roi) -> list[int] | None:
    if (isinstance(roi, (list, tuple)) and len(roi) == 4
            and all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in roi)):
        vals = [int(v) for v in roi]
        if vals[0] >= 0 and vals[1] >= 0 and vals[2] >= vals[0] and vals[3] >= vals[1]:
            return vals
    return None


def _pick_setting(depth_s: dict, color_s: dict, key: str):
    val = depth_s.get(key)
    return val if val is not None else color_s.get(key)


def _frame_roi_from_settings(depth_s: dict, color_s: dict) -> list[int] | None:
    edges = [
        _finite_opt_num(_pick_setting(depth_s, color_s, key))
        for key in ("exposure_roi_left", "exposure_roi_top", "exposure_roi_right", "exposure_roi_bottom")
    ]
    if any(v is None or not float(v).is_integer() for v in edges):
        return None
    return _valid_roi_px([int(v) for v in edges])


def _collect_timestamp_exposure(timestamps) -> tuple[list[float], list[float], list[list[int]]]:
    gains, exps, frame_rois = [], [], []
    for row in timestamps or ():
        if not isinstance(row, dict):
            continue
        depth_s = row.get("depth_settings") if isinstance(row.get("depth_settings"), dict) else {}
        color_s = row.get("color_settings") if isinstance(row.get("color_settings"), dict) else {}
        if not depth_s and not color_s:
            continue
        if (g := _finite_opt_num(_pick_setting(depth_s, color_s, "gain_level"))) is not None:
            gains.append(g)
        if (e := _finite_opt_num(_pick_setting(depth_s, color_s, "actual_exposure"))) is not None:
            exps.append(e)
        if (froi := _frame_roi_from_settings(depth_s, color_s)) is not None:
            frame_rois.append(froi)
    return gains, exps, frame_rois


_LIMIT_STAGES = frozenset({"pre_start", "post_start_next_session", "unconfirmed", "failed", "skipped"})
_LIMIT_FIELDS = (
    ("auto_gain_limit", "gain_limit_stage", "gain_limit_error"),
    ("auto_exposure_limit_us", "exposure_limit_stage", "exposure_limit_error"),
)
_EXPOSURE_EVIDENCE_KEYS = (
    "roi_px", "roi_unconfirmed", "auto_gain_limit", "auto_exposure_limit_us",
    "gain_limit_stage", "exposure_limit_stage", "gain_min", "exp_us_min",
)


def _copy_roi_fields(applied: dict, out: dict) -> None:
    if (req_roi := _valid_roi_px(applied.get("roi_requested_px"))) is not None:
        out["roi_requested_px"] = req_roi
    readback = _valid_roi_px(applied.get("roi_readback_px")) if applied.get("roi_confirmed") is not False else None
    if readback is not None:
        out["roi_px"] = readback
        out["roi_readback_px"] = readback
        out["roi_confirmed"] = True
        out.pop("roi_unconfirmed", None)
    elif applied.get("roi_confirmed") is True and (confirmed := _valid_roi_px(applied.get("roi_px"))) is not None:
        out["roi_px"] = confirmed
        out["roi_confirmed"] = True
        out.pop("roi_unconfirmed", None)
    elif (applied.get("roi_confirmed") is not False
          and "roi_readback_px" not in applied
          and "roi_requested_px" not in applied
          and (confirmed := _valid_roi_px(applied.get("roi_px"))) is not None):
        out["roi_px"] = confirmed
        out.pop("roi_unconfirmed", None)
    elif ("roi_px" not in out
          and (applied.get("roi_unconfirmed") or applied.get("roi_confirmed") is False
               or "roi_requested_px" in applied)):
        out["roi_unconfirmed"] = True


def _copy_limit_fields(applied: dict, out: dict) -> None:
    raw_legacy = applied.get("limits_stage")
    legacy_stage = raw_legacy if raw_legacy in ("pre_start", "post_start_next_session") else None
    for opt_key, stage_key, err_key in _LIMIT_FIELDS:
        val = _finite_opt_num(applied.get(opt_key))
        raw_stage = applied.get(stage_key)
        stage = raw_stage if raw_stage in _LIMIT_STAGES else None
        if val is not None:
            out[opt_key] = round(val, 1)
            if stage is not None or legacy_stage is not None:
                out[stage_key] = stage or legacy_stage
        elif stage in ("failed", "skipped", "unconfirmed"):
            out[stage_key] = stage
        if isinstance(applied.get(err_key), str) and applied[err_key].strip():
            out[err_key] = applied[err_key].strip()


def _copy_applied_exposure(applied: dict, out: dict) -> None:
    for key in ("role", "serial", "owner_role"):
        if isinstance(applied.get(key), str) and applied[key].strip():
            out[key] = applied[key].strip()
    _copy_roi_fields(applied, out)
    _copy_limit_fields(applied, out)


def _single_exposure_sample(applied: dict, base_serial: str, timestamps: list) -> dict | None:
    gains, exps, frame_rois = _collect_timestamp_exposure(timestamps)
    out: dict = {}
    _copy_applied_exposure(applied, out)
    if "serial" not in out and base_serial:
        out["serial"] = base_serial
    if frame_rois:
        out["frame_roi_px"] = frame_rois[-1]
        if "roi_px" not in out:
            out["roi_px"] = frame_rois[-1]
            out.pop("roi_unconfirmed", None)
    if gains:
        out["gain_min"], out["gain_max"] = min(gains), max(gains)
    if exps:
        out["exp_us_min"], out["exp_us_max"] = min(exps), max(exps)
    return out if any(k in out for k in _EXPOSURE_EVIDENCE_KEYS) else None


def _epoch_exposure_samples(applied: dict, base_serial: str, ts_list: list[dict], meta: dict | None) -> list[dict] | None:
    if any(isinstance(row.get("exposure"), dict) for row in ts_list):
        runs: list[tuple[dict, list[dict]]] = []
        for row in ts_list:
            row_exp = row["exposure"] if isinstance(row.get("exposure"), dict) else applied
            if runs and runs[-1][0] == row_exp:
                runs[-1][1].append(row)
            else:
                runs.append((row_exp, [row]))
        return [s for exp, rows in runs if (s := _single_exposure_sample(exp, base_serial, rows)) is not None]
    epochs = meta.get("exposure_epochs") if isinstance(meta, dict) else None
    if not ts_list and isinstance(epochs, list) and len(epochs) > 1:
        return [s for exp in epochs if isinstance(exp, dict) and (s := _single_exposure_sample(exp, base_serial, [])) is not None]
    return None


def exposure_sample(meta: dict | None, timestamps: list | None) -> dict | None:
    """Compact wrist exposure telemetry from one capture's depth metadata and frame timestamps; None when absent."""
    applied = meta.get("exposure") if isinstance(meta, dict) and isinstance(meta.get("exposure"), dict) else {}
    base_serial = meta["serial"].strip() if isinstance(meta, dict) and isinstance(meta.get("serial"), str) else ""
    ts_list = [row for row in (timestamps or ()) if isinstance(row, dict)]
    if (epoch_samples := _epoch_exposure_samples(applied, base_serial, ts_list, meta)) is not None:
        if not epoch_samples:
            return None
        if len(epoch_samples) == 1:
            return epoch_samples[0]
        out: dict = {"epochs": epoch_samples}
        if base_serial:
            out["serial"] = base_serial
        return out
    return _single_exposure_sample(applied, base_serial, ts_list)


def _camera_identity_key(entry: dict) -> str:
    role = entry.get("role").strip() if isinstance(entry.get("role"), str) else ""
    serial = entry.get("serial").strip() if isinstance(entry.get("serial"), str) else ""
    if role and serial:
        return f"role:{role}|serial:{serial}"
    if role:
        return f"role:{role}"
    if serial:
        return f"serial:{serial}"
    return ""


def _normalize_entry_settings(entry: dict) -> dict:
    norm: dict = {}
    _copy_applied_exposure(entry, norm)
    if (froi := _valid_roi_px(entry.get("frame_roi_px"))) is not None:
        norm["roi_px"] = froi
        norm.pop("roi_unconfirmed", None)
    return norm


def _settings_signature(norm: dict) -> tuple:
    roi = tuple(norm["roi_px"]) if "roi_px" in norm else ("unconfirmed" if norm.get("roi_unconfirmed") else None)
    return (
        roi,
        norm.get("auto_gain_limit"),
        norm.get("gain_limit_stage"),
        norm.get("auto_exposure_limit_us"),
        norm.get("exposure_limit_stage"),
        norm.get("owner_role"),
    )


def _expand_exposure_entries(entries) -> list[dict]:
    flat: list[dict] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        epochs = entry.get("epochs")
        if isinstance(epochs, list):
            flat.extend(sub for sub in epochs if isinstance(sub, dict))
        else:
            flat.append(entry)
    return flat


def _rollup_camera_exposure(entries: list[dict]) -> dict | None:
    out: dict = {}
    gains, exps = [], []
    for entry in entries:
        out.update(_normalize_entry_settings(entry))
        gains.extend(v for k in ("gain_min", "gain_max") if (v := _finite_opt_num(entry.get(k))) is not None)
        exps.extend(v for k in ("exp_us_min", "exp_us_max") if (v := _finite_opt_num(entry.get(k))) is not None)
    if gains:
        out["gain_min"], out["gain_max"] = round(min(gains), 1), round(max(gains), 1)
    if exps:
        out["exp_us_min"], out["exp_us_max"] = round(min(exps), 1), round(max(exps), 1)
    for key in ("roi_requested_px", "roi_readback_px", "roi_confirmed"):
        out.pop(key, None)
    return out if any(k in out for k in _EXPOSURE_EVIDENCE_KEYS) else None


def exposure_stats(entries: list[dict]) -> dict | None:
    """Roll up a goal's wrist exposure samples per camera and coherent settings epoch, or None when empty."""
    if not isinstance(entries, (list, tuple)):
        return None
    grouped: dict[str, dict[tuple, list[dict]]] = {}
    for entry in _expand_exposure_entries(entries):
        norm = _normalize_entry_settings(entry)
        grouped.setdefault(_camera_identity_key(norm), {}).setdefault(_settings_signature(norm), []).append(entry)
    cameras = []
    for key in sorted(grouped, key=lambda k: (k == "", k)):
        for epoch_entries in grouped[key].values():
            if (rolled := _rollup_camera_exposure(epoch_entries)) is not None:
                cameras.append(rolled)
    if not cameras:
        return None
    return cameras[0] if len(cameras) == 1 else {"cameras": cameras}


def _fmt_range(lo: float, hi: float) -> str:
    fmt = lambda v: f"{int(round(v))}" if abs(v - round(v)) < 0.05 else f"{v:.1f}"  # noqa: E731
    return fmt(lo) if fmt(lo) == fmt(hi) else f"{fmt(lo)}..{fmt(hi)}"


_LIMIT_STAGE_SUFFIX = {
    "post_start_next_session": "(next_session)",
    "unconfirmed": "(unconfirmed)",
    "failed": "(failed)",
    "skipped": "(skipped)",
}


def _format_limit(stats: dict, label: str, opt_key: str, stage_key: str) -> str | None:
    stage = stats.get(stage_key)
    if stage is None and opt_key in stats:
        stage = stats.get("limits_stage")
    if opt_key in stats:
        val = stats[opt_key]
        return f"{label}={_fmt_range(val, val)}{_LIMIT_STAGE_SUFFIX.get(stage, '')}"
    if stage in ("failed", "skipped", "unconfirmed"):
        return f"{label}={stage}"
    return None


def _format_camera_identity(stats: dict, show_serial: bool) -> list[str]:
    parts = []
    if "role" in stats:
        parts.append(f"role={stats['role']}")
        if show_serial and "serial" in stats:
            parts.append(f"serial={stats['serial']}")
    elif "serial" in stats:
        parts.append(f"serial={stats['serial']}")
    if "owner_role" in stats:
        parts.append(f"owner_role={stats['owner_role']}")
    return parts


def _format_camera_exposure(stats: dict, *, show_serial: bool = False) -> str:
    parts = _format_camera_identity(stats, show_serial)
    if "roi_px" in stats:
        parts.append("roi=[" + ",".join(str(v) for v in stats["roi_px"]) + "]")
    elif stats.get("roi_unconfirmed"):
        parts.append("roi=unconfirmed")
    for label, opt_key, stage_key in (
        ("gain_limit", "auto_gain_limit", "gain_limit_stage"),
        ("exp_limit_us", "auto_exposure_limit_us", "exposure_limit_stage"),
    ):
        if (text := _format_limit(stats, label, opt_key, stage_key)) is not None:
            parts.append(text)
    if "gain_min" in stats:
        parts.append(f"gain={_fmt_range(stats['gain_min'], stats['gain_max'])}")
    if "exp_us_min" in stats:
        parts.append(f"exp_us={_fmt_range(stats['exp_us_min'], stats['exp_us_max'])}")
    return " ".join(parts)


def exposure_summary(entries: list[dict]) -> str | None:
    """One concise console line summarizing applied wrist exposure controls and observed gain/exposure per camera."""
    stats = exposure_stats(entries)
    if not stats:
        return None
    groups = stats.get("cameras", [stats])
    role_serials: dict[str, set[str]] = {}
    for group in groups:
        if "role" in group and "serial" in group:
            role_serials.setdefault(group["role"], set()).add(group["serial"])
    rendered = [
        text for group in groups
        if (text := _format_camera_exposure(group, show_serial=len(role_serials.get(group.get("role", ""), ())) > 1))
    ]
    return "wrist exposure (diagnostic): " + "; ".join(rendered) if rendered else None


class WristFrames(NamedTuple):
    """One capture's colour, metric and raw depth, metadata and exposure stamps."""
    colors: list
    depths: list
    raw_depth: list
    meta: dict | None
    timestamps: list
    stamp_ns: int | None


def grab_frames(cam, n, **kwargs) -> WristFrames:
    """Take a capture with its own raw data and stamps. Single-threaded ports may expose the legacy camera API."""
    if hasattr(cam, "grab_frames"):
        return cam.grab_frames(n, **kwargs)
    colors, depths = cam.grab_both(n, **kwargs)
    return WristFrames(colors, depths, getattr(cam, "raw_depth", []), getattr(cam, "depth_metadata", None),
                       getattr(cam, "capture_timestamps", []), getattr(cam, "stamp_ns", None))


# Both D405 streams share a sensor clock. Their frame counters can have different origins. A D405's colour is its left
# imager's, the exposure its depth comes from, so a pair's stamps differ by readout alone: a steady -6 ms at a USB 2
# link's 5 fps (2026-12-18), where a fixed 5 ms refused every pair; a stale pair is a whole frame off. So the limit is
# 5 ms or an eighth of the frame period, whichever is longer.
_MAX_WRIST_SKEW_MS = 5.0
_WRIST_SKEW_PERIOD_SHARE = 1 / 8


def _max_skew_ms(fps) -> float:
    """How far apart a pair's depth and colour stamps may stand (ms) at `fps` (None: _MAX_WRIST_SKEW_MS)."""
    period_ms = 1000.0 / fps if fps else 0.0
    return max(_MAX_WRIST_SKEW_MS, _WRIST_SKEW_PERIOD_SHARE * period_ms)


def _pair_error(stamp, previous, fps=None):
    if stamp["depth_domain"] in ("", "None") or stamp["depth_domain"] != stamp["color_domain"]:
        return "clock domain mismatch"
    skew = stamp["depth_ms"] - stamp["color_ms"]
    if not np.isfinite(skew) or abs(skew) > _max_skew_ms(fps):
        return f"depth-color skew {skew:.3f} ms"
    if previous is not None:
        for key in ("depth_frame_number", "color_frame_number"):
            if stamp[key] is not None and stamp[key] == previous[key]:
                return f"repeated {key}"
    return None


def _pair_stamp(color, depth):
    stamp = {}
    for name, frame in (("color", color), ("depth", depth)):
        stamp[f"{name}_ms"] = frame.get_timestamp()
        stamp[f"{name}_domain"] = str(frame.get_frame_timestamp_domain())
        stamp[f"{name}_frame_number"] = getattr(frame, "get_frame_number", lambda: None)()
    return stamp


class WristCamera:
    """Exclusive ROS wrist D405: colour and optional native or colour-aligned depth in metres; with no `serial`, the one
    stack.yaml names by role (configured_serial). `tap` (wrist_tap) republishes each grab_both's last frames for display; `lock`
    is held while the pipeline is read (the tap's poll). `preview` (wrist_tap.previews) opens display-only D405s beside
    it, closed with it. Open, it claims the wrist cameras (wrist_claim.Claim: the idle feed lets go of them first);
    the idle feed's own cameras pass claim=False."""

    def __init__(self, serial: str = "", width: int = 1280, height: int = 720, fps: int = 30, depth: bool = False,
                 aligned: bool = False, tap=None, preview=None, claim: bool = True, strict_rate: bool = False,
                 exposure=_UNSET):
        import pyrealsense2 as rs

        self.rs = rs
        if exposure is _UNSET:
            ambient = _DEFAULT_EXPOSURE.get()
            raw_exposure = wrist_source().get("exposure") if ambient is _UNSET else ambient
        else:
            raw_exposure = exposure
        self._exposure_cfg = wrist_exposure_config(raw_exposure)
        self._prestart_exposure: dict = {}
        self._prestart_handled: set[str] = set()
        self.exposure_applied: dict = {}
        self.tap = self.preview = None
        self.lock = threading.Lock()
        started = False
        self.claim = wrist_claim.Claim() if claim else None
        try:
            self.pipe = rs.pipeline()
            serial = serial or configured_serial()
            if serial and not _on_usb(rs, serial):
                raise RuntimeError(f"No device connected: D405 {serial} is not on USB")
            if strict_rate:
                profile, rate = self._open(serial, width, height, fps, depth), fps
            else:
                profile, rate = self._start(serial, width, height, fps, depth)
            started = True
            self._report_link(profile, width, height, rate, fps)
            intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            self.k = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
            self.dist = np.array(intr.coeffs[:5], dtype=float)
            self.model = str(intr.model)
            self.serial = profile.get_device().get_info(rs.camera_info.serial_number)
            self.depth, self.fps, self.stamp_ns = depth, rate, None
            self.size = (intr.width, intr.height)
            self.align = rs.align(rs.stream.color) if depth and aligned else None
            roi_w, roi_h = int(intr.width), int(intr.height)
            if depth:
                dp = profile.get_stream(rs.stream.depth).as_video_stream_profile()
                di = dp.get_intrinsics()
                ex = dp.get_extrinsics_to(profile.get_stream(rs.stream.color))
                roi_w, roi_h = int(di.width), int(di.height)
                self.k_depth = self.k if self.align else np.array([[di.fx, 0, di.ppx], [0, di.fy, di.ppy], [0, 0, 1]])
                self.depth_scale = float(profile.get_device().first_depth_sensor().get_depth_scale())
                self.depth_metadata = {"usb": self.usb_type, "fps": rate, "serial": self.serial, "aligned_to_color": bool(self.align),
                                       "depth_units_m": self.depth_scale, "width": di.width, "height": di.height,
                                       "color_intrinsics": {"k": self.k.tolist(), "coeffs": self.dist.tolist(), "model": self.model},
                                       "color_from_depth": {"rotation": list(ex.rotation), "translation_m": list(ex.translation),
                                                            "rotation_layout": "column_major"},
                                       "intrinsics": {"fx": di.fx, "fy": di.fy, "ppx": di.ppx, "ppy": di.ppy,
                                                      "model": str(di.model), "coeffs": list(di.coeffs)}}
            self.exposure_applied = self._settle_exposure(profile, roi_w, roi_h)
            if depth:
                for name, mode in WRIST_PROFILES.items():
                    if (*self.size, rate) == mode:
                        self.depth_metadata["profile"] = name
            if depth and self.exposure_applied:
                self.depth_metadata["exposure"] = dict(self.exposure_applied)
            self.tap = tap(self) if tap else None
            self.preview = preview() if preview else None
        except BaseException:
            self._cleanup(stop_pipe=started)
            raise

    # Slower rates a D405 offers at a size when its link cannot carry the asked one: on USB 2.1 it streams colour and
    # depth at 1280x720 only at 5 fps. Both wrist D405s share one cable and hub on the xArm, and one of them came up
    # on USB 2.1 each time it was plugged (2026-11-08): the size, which the readings' geometry rests on, is kept.
    SLOWER_FPS = (15, 5)
    USB2_SEEN: set[str] = set()   # cameras whose link this process has reported: the idle feed reopens them often

    def _start(self, serial: str, width: int, height: int, fps: int, depth: bool):
        """The started pipeline's profile and its rate: `fps`, else the fastest of SLOWER_FPS the link carries."""
        rates = (fps, *(r for r in self.SLOWER_FPS if r < fps))
        for rate in rates[:-1]:
            try:
                return self._open(serial, width, height, rate, depth), rate
            except RuntimeError:   # "Couldn't resolve requests": not at this rate on this link
                continue
        return self._open(serial, width, height, rates[-1], depth), rates[-1]

    def _apply_one_limit(self, sensor, key: str, toggle_name: str, opt_name: str, value: float | None,
                         disable: bool, applied: dict, handled: set[str]) -> None:
        if key in handled:
            return
        if value is not None:
            got = _apply_ae_limit(self.rs, sensor, toggle_name, opt_name, value, opt_name)
            if got is not None:
                applied[key] = got
                handled.add(key)
        elif disable and _disable_ae_limit(self.rs, sensor, toggle_name, opt_name):
            handled.add(key)

    def _apply_limits_to_device(self, device, *, skip: set[str] | frozenset[str] = frozenset()) -> tuple[dict, set[str]]:
        cfg, applied, handled = self._exposure_cfg, {}, set(skip)
        specs = (
            ("auto_gain_limit", "auto_gain_limit_toggle", "auto_gain_limit",
             cfg["auto_gain_limit"], cfg["auto_gain_limit_disable"]),
            ("auto_exposure_limit_us", "auto_exposure_limit_toggle", "auto_exposure_limit",
             cfg["auto_exposure_limit_us"], cfg["auto_exposure_limit_disable"]),
        )
        active = [spec for spec in specs if spec[0] not in handled and (spec[3] is not None or spec[4])]
        if not active:
            return applied, set()
        for sensor in _exposure_sensors(device):
            for key, toggle_name, opt_name, value, disable in active:
                self._apply_one_limit(sensor, key, toggle_name, opt_name, value, disable, applied, handled)
        return applied, handled - set(skip)

    def _apply_prestart_limits(self, cfg) -> None:
        self._prestart_exposure, self._prestart_handled = {}, set()
        exp_cfg = self._exposure_cfg
        if not (exp_cfg["auto_gain_limit"] is not None or exp_cfg["auto_exposure_limit_us"] is not None
                or exp_cfg["auto_gain_limit_disable"] or exp_cfg["auto_exposure_limit_disable"]):
            return
        if not hasattr(cfg, "resolve"):
            return
        try:
            resolved = cfg.resolve(self.pipe)
            device = resolved.get_device()
        except (RuntimeError, TypeError, ValueError):
            return
        self._prestart_exposure, self._prestart_handled = self._apply_limits_to_device(device)

    def _apply_roi_to_device(self, device, bounds: tuple[int, int, int, int]) -> tuple[bool, list[int] | None, str | None, Exception | None]:
        last_error = None
        for sensor in _exposure_sensors(device):
            roi_sensor = _as_roi_sensor(self.rs, sensor)
            if roi_sensor is None:
                continue
            try:
                set_ok, readback, readback_err = _set_sensor_roi(self.rs, roi_sensor, bounds)
                if set_ok:
                    return True, readback, readback_err, None
            except (RuntimeError, TypeError, ValueError) as error:
                last_error = error
        return False, None, None, last_error

    def _settle_roi(self, device, roi_frac: tuple[float, float, float, float], width: int, height: int,
                    applied: dict) -> int:
        for sensor in _exposure_sensors(device):
            _ensure_auto_exposure(self.rs, sensor)
        bounds = roi_pixels(roi_frac, width, height)
        applied["roi_requested_px"] = list(bounds)
        set_ok, readback, readback_err, error = self._apply_roi_to_device(device, bounds)
        extra_frames = 0
        if not set_ok and error is not None:
            self.pipe.wait_for_frames(5000)
            extra_frames = 1
            set_ok, readback, readback_err, error = self._apply_roi_to_device(device, bounds)
        applied["roi_readback_px"] = readback if set_ok else None
        applied["roi_confirmed"] = bool(set_ok and readback is not None)
        if set_ok and readback_err:
            applied["roi_readback_error"] = readback_err
        elif not set_ok and error is not None:
            applied["roi_error"] = str(error)
            print(f"wrist D405 {self.serial}: AE ROI {list(bounds)} not set ({error})",
                  file=sys.stderr, flush=True)
        return extra_frames

    @staticmethod
    def _record_limit_stages(applied: dict, prestart: dict, post_applied: dict) -> None:
        stages = set()
        for opt_key, stage_key, _ in _LIMIT_FIELDS:
            if opt_key in post_applied:
                applied[stage_key] = "post_start_next_session"
                stages.add("post_start_next_session")
            elif opt_key in prestart:
                applied[stage_key] = "pre_start"
                stages.add("pre_start")
        if len(stages) == 1:
            applied["limits_stage"] = next(iter(stages))
        elif len(stages) > 1:
            applied["limits_stage"] = "mixed"

    def _settle_exposure(self, profile, width: int, height: int) -> dict:
        """Apply AE limits (falling back per-limit when not handled pre-start), wait for streaming before setting
        AE ROI, ensure AE is on for ROI-only settings, and settle AE."""
        device = profile.get_device()
        applied = dict(self._prestart_exposure)
        post_applied, _ = self._apply_limits_to_device(device, skip=self._prestart_handled)
        applied.update(post_applied)
        self._record_limit_stages(applied, self._prestart_exposure, post_applied)
        self.pipe.wait_for_frames(5000)
        consumed = 1
        role = _camera_role(self.serial)
        roi_map = self._exposure_cfg["roi"]
        if (roi_frac := roi_map.get(role) or roi_map.get("default")) is not None:
            consumed += self._settle_roi(device, roi_frac, width, height, applied)
        if applied and role:
            applied["role"] = role
        for _ in range(max(0, 30 - consumed)):   # auto exposure settles on the active ROI and limits
            self.pipe.wait_for_frames(5000)
        return applied

    def _open(self, serial: str, width: int, height: int, rate: int, depth: bool):
        rs = self.rs
        cfg = rs.config()
        if serial:
            cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, rate)
        if depth:
            cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, rate)
        self._apply_prestart_limits(cfg)
        return self.pipe.start(cfg)

    def _report_link(self, profile, width: int, height: int, rate: int, asked: int) -> None:
        rs = self.rs
        device = profile.get_device()
        usb = (device.get_info(rs.camera_info.usb_type_descriptor)
               if device.supports(rs.camera_info.usb_type_descriptor) else "unknown")
        self.usb_type = usb
        name = f"wrist D405 {device.get_info(rs.camera_info.serial_number)}"
        if rate != asked:
            print(f"{name}: {width}x{height} at {rate} fps, not {asked}, on its USB {usb} link", file=sys.stderr, flush=True)
        elif usb.startswith("2") and name not in self.USB2_SEEN:   # a small preview streams there as asked
            print(f"{name}: on a USB {usb} link, not USB 3: {width}x{height} at {rate} fps as asked, but 1280x720 "
                  f"colour and depth only at {self.SLOWER_FPS[-1]} fps", file=sys.stderr, flush=True)
        self.USB2_SEEN.add(name)

    def grab(self, n: int) -> list[np.ndarray]:
        return self.grab_both(n)[0]

    def grab_both(self, n: int, observe=None, fresh: bool = False) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """n colour frames, and n depth frames in metres (empty without depth); `fresh`: none queued before the call
        (a camera kept open while the arm moved), so they are taken where the arm stands now."""
        frames = self.grab_frames(n, observe=observe, fresh=fresh, keep=True)
        return frames.colors, frames.depths

    def _read_exposure(self):
        """Retry two bad framesets within the original wait budget, under the pipeline lock."""
        deadline = time.monotonic() + 5.0
        rejected = []
        for _ in range(3):
            remaining = int((deadline - time.monotonic()) * 1000)
            if remaining <= 0:
                break
            fs = self.pipe.wait_for_frames(remaining)
            received_at_ns, received_mono = time.time_ns(), time.monotonic()
            if self.align is not None:
                fs = self.align.process(fs)
            color = fs.get_color_frame()
            if not self.depth:
                return color, None, None
            depth = fs.get_depth_frame()
            if not color or not depth:
                rejected.append("incomplete frameset")
                continue
            stamp = _pair_stamp(color, depth)
            error = _pair_error(stamp, getattr(self, "_last_pair", None), getattr(self, "fps", None))
            if error:
                rejected.append(error)
                continue
            self._last_pair = stamp.copy()
            stamp.update(received_at_ns=received_at_ns, received_monotonic_s=received_mono,
                         pair_rejections=rejected)
            return color, depth, stamp
        raise RuntimeError(f"no fresh wrist RGB-D pair: {rejected}")

    def grab_frames(self, n: int, observe=None, fresh: bool = False, *, keep: bool = False) -> WristFrames:
        """Capture a batch under the device lock. Only legacy grab_both callers publish last-capture attributes."""
        colors, depths, raw_depth, timestamps = [], [], [], []
        with self.lock:
            while fresh and self.pipe.poll_for_frames():
                pass
            for _ in range(n):
                color, frame, stamp = self._read_exposure()
                colors.append(np.asanyarray(color.get_data()).copy())
                if self.depth:
                    raw_depth.append(np.asanyarray(frame.get_data()).copy())
                    depths.append(raw_depth[-1].astype(np.float32) * self.depth_scale)
                    stamp.update(depth_settings=_exposure(getattr(self, "rs", None), frame),
                                 color_settings=_exposure(getattr(self, "rs", None), color),
                                 joints=None if observe is None else observe())
                    timestamps.append(stamp)
            stamp_ns = time.time_ns()   # the stamp the tap publishes the last frame at (wrist_tap.show_markers)
            last_depth = raw_depth[-1] if self.depth and raw_depth else None
            frames = WristFrames(colors, depths, raw_depth, getattr(self, "depth_metadata", None), timestamps, stamp_ns)
            if keep:
                self.raw_depth, self.capture_timestamps, self.stamp_ns = raw_depth, timestamps, stamp_ns
        if self.tap is not None and colors:   # references only; the tap thread encodes and publishes
            self.tap.put(colors[-1], last_depth, stamp_ns)
        return frames

    def close(self) -> None:
        """The previews close, the tap is told to stop (it waits for nothing and never touches a stopped pipeline),
        then the pipeline."""
        if self.preview is not None:
            self.preview.close()
        if self.tap is not None:
            self.tap.close()
        with self.lock:
            self.pipe.stop()
        self._release_claim()

    def _cleanup(self, *, stop_pipe: bool) -> None:
        """Attempt every release after a failed open, preserving the initialization exception."""
        for part in (self.preview, self.tap):
            if part is not None:
                with contextlib.suppress(BaseException):
                    part.close()
        if stop_pipe:
            with contextlib.suppress(BaseException), self.lock:
                self.pipe.stop()
        with contextlib.suppress(BaseException):
            self._release_claim()

    def _release_claim(self) -> None:
        if self.claim is not None:
            self.claim.release()


DEPTH_FRAME = "{arm}/realsense1_depth_optical_frame"


def fuse_heights(sources: list[tuple[str, float, float]], *, warn_m: float) -> dict:
    """Inverse-variance fusion of centre-normal heights; warn on disagreement without dropping sources."""
    vals = np.array([s[1] for s in sources], dtype=float)
    w = 1.0 / np.maximum(np.array([s[2] for s in sources], dtype=float), 1e-6) ** 2
    fused = float((w * vals).sum() / w.sum())
    warn = [f"{name} {(v - fused) * 1e3:+.1f} mm" for (name, v, _), v in zip(sources, vals, strict=True)
            if abs(v - fused) > warn_m]
    return {"offset_m": fused, "sigma_m": float(1.0 / np.sqrt(w.sum())),
            "sources": [{"name": n, "offset_m": v, "sigma_m": s} for n, v, s in sources], "warn": warn}


# --- the printed border: where the print really is on the page plane ------------------------------


def print_mask(page_image: np.ndarray, px_per_mm: float, *, darkness: float = 0.3, feature_mm: float = 6.0):
    """(dark, valid) masks of a page image: dark where the pixel is `darkness` below the local paper
    white (a max filter wider than the border's ~4 mm filled shapes, so shadows fall out), valid where
    the camera saw the plane (rectify leaves the rest black)."""
    import cv2

    gray = page_image if page_image.ndim == 2 else cv2.cvtColor(page_image, cv2.COLOR_BGR2GRAY)
    gray = gray.astype(np.float32)
    k = max(3, int(round(feature_mm * px_per_mm)) | 1)
    white = cv2.GaussianBlur(cv2.dilate(gray, np.ones((k, k), np.uint8)), (k, k), 0)
    valid = gray > 8
    dark = valid & (gray < (1.0 - darkness) * np.maximum(white, 1.0))
    return dark, valid


AXIS_MIN_COS = 0.5   # a pen within 60 deg of the print's normal is followed down its axis (tip_on_print)


def tip_on_print(cam_from_print: np.ndarray, tip_cam, axis_cam=None) -> np.ndarray:
    """A camera-frame point in the print's frame: (x, y, height over the paper). With `axis_cam` (the pen's axis in the
    camera, the gauge calibration's), x, y are where that axis through the point meets the print's plane, as the arm's
    foot is taken (track.Tracker.tcp_on_print, surface.PageSurface.along): the normal's foot of a tip 10 mm over the
    skin lies 10 mm x tan(tilt) aside of where the pen comes down (surface.PageSurface.along)."""
    pfc = np.linalg.inv(cam_from_print)
    tip = pfc[:3, :3] @ np.asarray(tip_cam, float) + pfc[:3, 3]
    if axis_cam is not None:
        d = pfc[:3, :3] @ np.asarray(axis_cam, float)
        if abs(d[2]) >= AXIS_MIN_COS * np.linalg.norm(d):
            tip[:2] -= d[:2] * (tip[2] / d[2])
    return tip


READ_MARGIN = 0.5   # a reading's margin to be taken: a tile reading's is 1 when its markers were accepted, else 0


def holds_shift(holds, *, outlier_m: float = 0.003, min_holds: int = 3, min_margin: float = READ_MARGIN,
                turned: bool = False, turn_holds: int = 5, span_m: float = 0.005,
                max_turn_rad: float = 0.087) -> dict | None:
    """The page's in-plane move from the gauge holds: each hold's believed page point "xy" and the tip's measured
    point on the print "tip_m" (hold_tip), the believed point moved = print. With `turned` (a curved page) the
    median marker turn within max_turn_rad turns the believed points. The median residual of the kept holds
    shifts those points onto the print. Shear can rotate the rigid fit of the hold positions on a stationary
    print, so fit_turn_rad is diagnostic at every count (turn_holds is retained for existing callers). Holds with
    margin below `min_margin` are left out as in tracking. {"shift_m" at "about_m" (the holds'
    centre), "turn_rad" (taken in all), "fit_turn_rad" (the places' in all), "move" (as correction_matrix's tx, ty,
    theta), "spread_m" (1.4826 MAD per axis about it), "off_m", "moved_m", "places" (below), "holds", "dropped"}, or
    None with fewer than `min_holds`. `holds` are in the order they were made."""
    # "off_m": the farthest from the shift of the holds kept and of every one read by two "markers" or more, dropped or
    # not; "places": the kept ones' read by two markers or more. A curved page's holds past their limit move it only
    # on these (executor._hold_page): three lone markers outvoted two holds by three, or one place read again counted
    # as agreeing readings, under a MAD spread and a count of records (2026-10-20 review).
    # "moved_m": the farthest such hold among those made before the first kept one or after the last, 0.0 with none: a
    # sheet that moved under a set-up leaves every hold on one side of the move apart from the rest. A hold apart with
    # kept holds made on both sides of it is a misread, the sheet having been where they put it before and after: one
    # hold of 31 read a silicone print 5.3-6.6 mm off by four markers at its edge, the nine after it within 2 mm
    # of the rest, and three set-ups running were made again for it (2026-11-15).
    holds = [h for h in holds if h.get("margin") is None or h["margin"] >= min_margin]
    turns = [h["turn_rad"] for h in holds if turned and h.get("turn_rad") is not None]
    marks = float(np.median(turns)) if len(turns) >= min_holds and abs(np.median(turns)) <= max_turn_rad else 0.0
    xy = np.array([h["xy"] for h in holds], float).reshape(-1, 2) @ correction_matrix(0.0, 0.0, marks)[:2, :2].T
    r = np.array([h["tip_m"][:2] for h in holds], float).reshape(-1, 2) - xy
    if len(r) < min_holds:
        return None
    keep = np.linalg.norm(r - np.median(r, axis=0), axis=1) <= outlier_m
    if keep.sum() < min_holds:
        return None
    sure = np.array([h.get("markers", 0) >= 2 for h in holds])
    about = xy[keep].mean(axis=0)
    a, b = xy[keep] - about, (xy + r)[keep] - (xy + r)[keep].mean(axis=0)
    fit = float(np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())) if turned else 0.0
    shift = np.median(r[keep], axis=0)
    spread, off = 1.4826 * np.median(np.abs(r[keep] - shift), axis=0), np.linalg.norm(r - shift, axis=1)
    made = np.flatnonzero(keep)
    outside = sure & ((np.arange(len(keep)) < made[0]) | (np.arange(len(keep)) > made[-1]))
    return {"shift_m": shift.tolist(), "about_m": about.tolist(), "turn_rad": marks, "fit_turn_rad": marks + fit,
            "move": [*shift.tolist(), marks], "spread_m": spread.tolist(),
            "off_m": float(off[keep | sure].max()), "moved_m": float(off[outside].max(initial=0.0)), "places": _places(xy[keep & sure], span_m),
            "holds": int(keep.sum()), "dropped": int((~keep).sum())}


def _places(xy: np.ndarray, span_m: float) -> int:   # points nearer an earlier one than span_m are its place again
    return int(sum(np.linalg.norm(xy[:k] - p, axis=1).min(initial=np.inf) >= span_m for k, p in enumerate(xy)))


def correction_matrix(tx: float, ty: float, theta: float) -> np.ndarray:
    """4x4 page-frame transform p_true = R(theta) p + t (rotation about page z)."""
    return rpy_matrix([tx, ty, 0.], [0., 0., theta])


def fuse(estimates) -> dict:
    """Inverse-variance fusion of in-plane page corrections [(tx, ty, theta), (sx, sy, stheta)], each
    relative to the same prior page; the prior itself is (0, 0, 0) with its own sigmas. Returns the
    fused correction and sigmas."""
    vals = np.array([e[0] for e in estimates], dtype=float)
    sig = np.array([e[1] for e in estimates], dtype=float)
    w = 1.0 / np.maximum(sig, 1e-9) ** 2
    fused = (w * vals).sum(axis=0) / w.sum(axis=0)
    return {"tx_m": float(fused[0]), "ty_m": float(fused[1]), "theta_rad": float(fused[2]),
            "sigma": [float(v) for v in 1.0 / np.sqrt(w.sum(axis=0))]}


def plan_samples(program: dict, step_m: float = 0.0002) -> np.ndarray:
    """Points every `step_m` along every planned stroke (page metres)."""
    out = []
    for op in program.get("ops", []):
        if op.get("op") != "stroke":
            continue
        pts = np.asarray(op["points_m"] + ([op["points_m"][0]] if op.get("closed") else []), dtype=float)
        for a, b in zip(pts[:-1], pts[1:], strict=True):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / step_m)))
            out.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
        out.append(pts[-1:])
    return np.vstack(out) if out else np.zeros((0, 2))


def ink_alignment(page_image: np.ndarray, program: dict, extent_m, px_per_mm: float, clear_m, *,
                  search_m: float = 0.010, step_m: float = 0.00025, near_m: float = 0.001,
                  min_coverage: float = 0.3) -> dict | None:
    """Where the ink sits against the plan in a page image: the plan shift (dx, dy) that brings the
    planned strokes nearest the dark marks inside the clear centre (mean distance to the nearest ink
    over every plan sample), and the coverage there: the share of the planned path with ink within
    `near_m`. The shift is the camera mount's error plus the arm's; coverage is how much of the design
    was drawn. Only ink within reach of this plan counts (its box plus the search), so other drawings
    on the page do not pull it. Returns {"dx_m", "dy_m", "coverage", "mean_gap_m", "p50_gap_m",
    "p95_gap_m"} (the gaps: plan samples to the nearest ink at the best shift) or None without ink."""
    import cv2

    plan = plan_samples(program)
    if not len(plan):
        return None
    dark, valid = print_mask(page_image, px_per_mm, darkness=0.15)
    hx, hy = clear_m[0] / 2.0 - 0.001, clear_m[1] / 2.0 - 0.001
    gx, gy = page_grid(extent_m, px_per_mm)
    reach = search_m + 2 * near_m
    lo, hi = plan.min(axis=0) - reach, plan.max(axis=0) + reach
    ink = (dark & (np.abs(gx) < hx) & (np.abs(gy) < hy)
           & (gx >= lo[0]) & (gx <= hi[0]) & (gy >= lo[1]) & (gy <= hi[1]))
    if ink.sum() < 20:
        return None
    dist = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 5) / (px_per_mm * 1000.0)
    shifts = np.arange(-search_m, search_m + 1e-12, step_m)
    best = None
    h, w = dist.shape
    for dx in shifts:
        for dy in shifts:
            px = to_image_px(plan + [dx, dy], extent_m, px_per_mm)
            c, r = np.round(px[:, 0]).astype(int), np.round(px[:, 1]).astype(int)
            inside = (c >= 0) & (c < w) & (r >= 0) & (r < h)
            if inside.mean() < 0.9:
                continue
            seen = inside.copy()
            seen[inside] = valid[r[inside], c[inside]]
            if seen.mean() < 0.7:
                continue
            d = dist[r[seen], c[seen]]
            score = float(np.mean(np.minimum(d, 0.004)))
            if best is None or score < best[0]:
                best = (score, dx, dy, float((d <= near_m).mean()), float(np.percentile(d, 50)),
                        float(np.percentile(d, 95)))
    if best is None:
        return None
    # Ink the plan cannot reach inside the search, or too little of the plan covered, is not the drawing:
    # the pen drew in the air, or the marks are touches and strays (bench 2026-09-26).
    edge = max(abs(best[1]), abs(best[2])) >= search_m - step_m / 2
    return {"dx_m": float(best[1]), "dy_m": float(best[2]), "coverage": best[3], "mean_gap_m": best[0],
            "p50_gap_m": best[4], "p95_gap_m": best[5], "found": bool(not edge and best[3] >= min_coverage)}


def analyse(views, program: dict, clear_m, extent_m, px_per_mm: float, *, tile=None, floor=(0.0, 0.0, 0.0),
            ink_prior_m=None, ink_gate_m: float = 0.003, centre_m=(0.0, 0.0)) -> dict:
    """Post-draw analysis of per-pose page images: where the ink is against the plan (the shift: camera mount plus
    arm) and the coverage of the plan.

    With `ink_prior_m` (the ink-vs-plan shift this rig draws with; a trim moves the ink and the plan
    together, so it does not change it), a view whose shift lies farther than `ink_gate_m` from it is
    not used: a view the wrist registers off by more than that, or whose search matched other ink,
    moved the median by 5-15 mm on a page of small drawings."""
    del tile, floor
    borders = [None for _ in views]
    inks = [ink_alignment(v, program, extent_m, px_per_mm, clear_m) for v in views]
    border = None
    found = [i for i, k in enumerate(inks) if k is not None and k.get("found", True)]
    used, gated = found, False
    if ink_prior_m is not None:
        prior = np.asarray(ink_prior_m, dtype=float)[:2]
        near = [i for i in found if (k := inks[i]) is not None and np.hypot(k["dx_m"] - prior[0], k["dy_m"] - prior[1]) <= ink_gate_m]
        if near:
            used, gated = near, len(near) < len(found)
    ink = None
    if used:
        good = [k for i in used if (k := inks[i]) is not None]
        if good:
            ink = {"dx_m": float(np.median([k["dx_m"] for k in good])), "dy_m": float(np.median([k["dy_m"] for k in good])),
                   "coverage": float(np.median([k["coverage"] for k in good])),
                   "p50_gap_m": float(np.median([k["p50_gap_m"] for k in good])),
                   "p95_gap_m": float(np.median([k["p95_gap_m"] for k in good])), "views": len(good),
                   "found": len(found), "used": used, "gated": bool(gated)}
    placement = None
    pairs = [(k, b) for i in used if (k := inks[i]) is not None and (b := (borders[i] or border)) is not None]
    if pairs:
        placement = {"dx_m": float(np.median([k["dx_m"] + b["tx_m"] for k, b in pairs])),
                     "dy_m": float(np.median([k["dy_m"] + b["ty_m"] for k, b in pairs])),
                     "sigma_m": border["sigma"][:2] if border is not None else [float("nan")] * 2,
                     "views": len(pairs)}
    result = {"border": border, "border_per_pose": borders, "ink": ink, "ink_per_pose": inks, "placement": placement}
    if program.get('version') == 2:
        from tatbot_contracts.ros_fidelity import analyse as fidelity

        result["fidelity"] = fidelity(views, program, borders, centre_m, extent_m, px_per_mm)
    return result


def summary(analysis: dict) -> str:
    """One line for the terminal."""
    b, k, p = analysis.get("border"), analysis.get("ink"), analysis.get("placement")
    parts = []
    if b:
        parts.append("print vs used page {:+.1f} {:+.1f} mm {:+.1f} deg (sigma {:.1f} {:.1f} mm, {} poses)".format(
            -b["tx_m"] * 1e3, -b["ty_m"] * 1e3, -np.degrees(b["theta_rad"]), b["sigma"][0] * 1e3, b["sigma"][1] * 1e3,
            b["poses"]))
    if not k:
        parts.append("no ink found along the plan")
    else:
        parts.append("ink vs plan {:+.1f} {:+.1f} mm, coverage {:.0%}, gap p50 {:.2f} p95 {:.2f} mm ({} of {} views)".format(
            k["dx_m"] * 1e3, k["dy_m"] * 1e3, k["coverage"], k.get("p50_gap_m", float("nan")) * 1e3,
            k.get("p95_gap_m", float("nan")) * 1e3, k.get("views", 0), k.get("found", k.get("views", 0))))
    if p:
        parts.append("ink on the print off by {:+.1f} {:+.1f} mm".format(p["dx_m"] * 1e3, p["dy_m"] * 1e3))
    return "inspect: " + ("; ".join(parts) if parts else "no print or ink found")


def write_inspection(out_dir, views, analysis: dict, program: dict, clear_m, extent_m, px_per_mm: float) -> None:
    """The inspection's page images (page<n>.png), the plan over each (overlay<n>.png), analysis.json and the line."""
    import json

    import cv2

    for n, view in enumerate(views):
        cv2.imwrite(str(out_dir / f"page{n}.png"), view)
        cv2.imwrite(str(out_dir / f"overlay{n}.png"), overlay(view, program, clear_m, extent_m, px_per_mm))
    (out_dir / "analysis.json").write_text(json.dumps(analysis, indent=1))
    print(summary(analysis), flush=True)
