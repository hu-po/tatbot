"""Aiming the wrist camera at a page, laying its pictures onto the page, and finding the ink in them; see
ros/README.md."""
from __future__ import annotations

import collections
import functools
import hashlib
import itertools
import re
import sys
import threading
from xml.etree import ElementTree

import numpy as np
from tatbot_contracts.ros_fidelity import page_grid, to_image_px
from tatbot_description import repo_root

from tatbot_calib import geometry

sys.path.insert(0, str(repo_root(None) / "scripts/lib"))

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
    """The links of the arm's description named `<arm>/<pattern>`, in its order."""
    names = (link.get("name") for link in ElementTree.fromstring(kin.urdf_xml).findall("link"))
    return [name for name in names if re.fullmatch(rf"{re.escape(kin.arm)}/{pattern}", name)]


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
    0 or where it starts."""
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
    from tatbot_calib.closeup import _turn

    level = np.array(base_from_page, float)
    level[:3, :3] = _turn(level[:3, 2], [0.0, 0.0, 1.0]) @ level[:3, :3]
    return aim(kin, solve_ik, level, xy, q_seed, max_y=None if max_y is None else max_y + TOP_DOWN_SIDE_M,
               **{**TOP_DOWN, **kw})


def newest_run(root, name: str = ""):
    """The ros-draw run to inspect: `name`, else the newest holding page.json and program.json."""
    runs = sorted(p for p in root.glob("2*") if (p / "page.json").is_file() and (p / "program.json").is_file())
    run = (root / name) if name else (runs[-1] if runs else None)
    return run if run is not None and (run / "page.json").is_file() else None


SKIN_FACING = 0.3   # a curved page's skin is rectified where it faces the camera within ~73 deg
_GRID_SURFACE_CACHE_SIZE = 8
_GRID_SURFACE_LOCK = threading.Lock()
_GRID_SURFACE_CACHE: collections.OrderedDict = collections.OrderedDict()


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
        return shape, page, geometry.project(cam, k, dist)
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
    return geometry.project(cam, k, dist)


def rectify(images, base_from_page, base_from_camera, k, dist, extent_m, px_per_mm: float,
            surface=None) -> list[np.ndarray]:
    """Pictures taken from one place, each resampled onto the page plane (page_grid layout); outside the frame is black.
    With a curved page's `surface` onto it, in the print's millimetres (page_to_pixel). Give them together: to find
    where a whole page lies in a picture takes OpenCV a second."""
    import cv2

    shape, _, uv = _grid_to_pixel(extent_m, px_per_mm, base_from_page, base_from_camera, k, dist, surface)
    uv = np.where(np.isfinite(uv), uv, -1.0)   # unseen skin: outside the image, black
    mx = uv[:, 0].reshape(shape).astype(np.float32)
    my = uv[:, 1].reshape(shape).astype(np.float32)
    return [cv2.remap(image, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            for image in images]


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
        pts = geometry.stroke_points(op)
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


WRIST_SIZE = (1280, 720)   # the pixels visiond's wrist frames have (width, height)


def open_wrist_camera(serial: str = "", *, stack: dict | None = None, **kwargs):
    """The wrist D405 `serial` (the session camera when empty), read from the socket of the program that has it open."""
    from tatbot_description import load_stack

    from tatbot_calib import owner_camera

    source = (stack if stack is not None else load_stack()).get("wrist_source") or {}
    return owner_camera.OwnerWristCamera(serial, socket=str(source.get("socket", owner_camera.SOCKET)), **kwargs)


DEPTH_FRAME = "{arm}/realsense1_depth_optical_frame"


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
