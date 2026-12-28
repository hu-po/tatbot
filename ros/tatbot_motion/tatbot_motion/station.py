"""Shared measured station geometry and freshness; calibration observes it, motion consumes it."""
from __future__ import annotations

import datetime as dt
import fcntl
import json
import math
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from tatbot_contracts.convex_calibration import FIX_HEIGHT_M as FIX_HEIGHT_M
from tatbot_description import same_machine  # noqa: F401  (callers ask station whether a touch carries)
from tatbot_description.transforms import rpy_matrix

SCHEMA = "tatbot.station-fix/1"

MAX_AGE_S = 600.0     # a fix older than this is refused, even inside its own run

CLOCK_SKEW_S = 5.0    # the camera's owner stamps the shot; a stamp this far ahead of this node's clock is tolerated


class StaleStationError(RuntimeError):
    """The station's pose was measured before this run started, or too long ago: measure it again."""


@dataclass
class StationFix:
    arm: str
    base_from_palette: np.ndarray   # <arm>/base_link <- palette_root
    ball: np.ndarray                # the probe ball's centre in <arm>/base_link, m
    measured_utc: str               # when the fiducials were seen: the scan's capture time
    source: str                     # overhead_tag | wrist_tag
    detail: dict = field(default_factory=dict)
    rinse: np.ndarray | None = None  # <arm>/base_link <- rinse_root, when the same shots placed the rinse holder

    def as_dict(self) -> dict:
        return {"schema": SCHEMA, "arm": self.arm, "base_from_palette": np.asarray(self.base_from_palette).tolist(),
                "ball": [float(v) for v in self.ball], "measured_utc": self.measured_utc, "source": self.source,
                "detail": self.detail, **({} if self.rinse is None else {"rinse": np.asarray(self.rinse).tolist()})}

    def posed(self, base_from_palette, ball) -> StationFix:
        """This fix with its palette at another pose and ball (the station touch's, a sighting's): the rinse holder
        moves with the palette, since the fix measured the two against each other."""
        pose = np.asarray(base_from_palette, float)
        holder = None if self.rinse is None else np.array(self.rinse, float)
        if holder is not None:
            holder[:3, 3] += pose[:3, 3] - np.asarray(self.base_from_palette, float)[:3, 3]
        return replace(self, base_from_palette=pose, ball=np.asarray(ball, float), rinse=holder)

    @classmethod
    def from_dict(cls, data: dict) -> StationFix:
        if data.get("schema") != SCHEMA:
            raise ValueError(f"not a {SCHEMA} record")
        rinse = data.get("rinse")
        return cls(data["arm"], np.asarray(data["base_from_palette"], float), np.asarray(data["ball"], float),
                   data["measured_utc"], data["source"], dict(data.get("detail") or {}),
                   None if rinse is None else np.asarray(rinse, float))


def parse_utc(text: str) -> float:
    """Seconds since the epoch of an ISO-8601 UTC stamp (a trailing Z is accepted)."""
    stamp = dt.datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError(f"{text!r}: a station stamp must carry its UTC offset")
    return stamp.timestamp()


def palette_files(repo: Path, revision: str | None = None) -> tuple[Path, dict]:
    """The fitted palette's URDF and its slots (config/palette.yaml as that palette sees it: `sizes` and `slots`), or
    those of the palette `revision` names (scripts/lib/palette_fit.py)."""
    import ink_spec
    import palette_fit

    return palette_fit.urdf(repo, revision), ink_spec.palette_doc(repo, revision)


def fitted_palette_urdf(repo: Path) -> Path:
    """The fitted palette's URDF (scripts/lib/palette_fit.py)."""
    import palette_fit

    return palette_fit.urdf(repo)


def palette_revision(repo: Path) -> str:
    """The fitted palette (scripts/lib/palette_fit.py)."""
    import palette_fit

    return palette_fit.fitted(repo)


def ball_in_palette(palette_urdf: Path) -> np.ndarray:
    """Use the fitted fixture's measured ball in the palette frame, never a stored world pose."""
    from tatbot_motion import probe_geometry

    measured = probe_geometry.read(palette_urdf)
    return nominal_ball(palette_urdf) if measured is None else np.asarray(measured["ball_m"])


def nominal_ball(palette_urdf: Path) -> np.ndarray:
    """The probe ball's centre in palette_root: the origin of the palette URDF's joint to palette_probe_ball."""
    for joint in ET.parse(palette_urdf).getroot().iter("joint"):
        child, parent, origin = joint.find("child"), joint.find("parent"), joint.find("origin")
        if child is not None and child.get("link") == "palette_probe_ball":
            if parent is None or parent.get("link") != "palette_root" or origin is None:
                raise ValueError(f"{palette_urdf}: palette_probe_ball must hang off palette_root with an origin")
            return np.array([float(v) for v in origin.get("xyz", "0 0 0").split()])
    raise ValueError(f"{palette_urdf}: no joint to palette_probe_ball")


def inkcap_rims(palette_urdf: Path, palette: dict, *, load=None, base_from_palette=None) -> list[tuple[str, np.ndarray, float]]:
    """Each inkcap as (slot, its rim's centre in palette_root, its outside radius): the palette's URDF places the
    cap's support floor, and its slots (palette_files) give its outside dimensions.
    A tilted cap gets a conservative vertical post; an absent cap retains its support. A slot that stands off the
    palette (the rinse cup, tatbot_motion.rinse) is not one of them. A palette with no caps has none."""
    from tatbot_motion.dip import _positive, cap_support_frame

    out = []
    joints = list(ET.parse(palette_urdf).getroot().iter('joint'))
    for name, slot in palette['slots'].items():
        if slot.get('station', 'palette') != 'palette':
            continue
        frame = cap_support_frame([j for j in joints if j.find('child') is not None
                                   and j.find('child').get('link') == name])
        size = palette["sizes"][slot["size"]]
        height = (0. if load is not None and load[name].cap_present is False   # a cap stands seat_m over its pocket
                  else _positive(size['height_m']) + float(size.get('seat_m', 0.0)))
        rotation = np.eye(3) if base_from_palette is None else np.asarray(base_from_palette)[:3, :3]
        lateral = float(np.linalg.norm((rotation @ frame[:3, 2])[:2]))
        radius = _positive(size['diameter_m'])/2
        centre = (frame @ [0, 0, height, 1])[:3] + rotation.T @ [0, 0, radius*lateral]
        out.append((name, centre, radius+height*lateral))
    return out

# Part positions come from the fitted palette's standalone asset. These conservative radii
# cover the camera, v11 housing and actuator, and 60 mm square tag seat.
# The E-stop frame is its panel; its envelope centre is halfway down the housing.
# The camera's case, plate and mount stand behind its lens, away from the probe along +X, which the lens's sphere
# misses: on v11 the case to 12 mm behind the lens and the plate and mount 16-22 mm behind, 21.5 mm to each side,
# up to 23 mm over the lens (its top at Z78.6). A post this far behind the lens frame, this high over it and this wide.
# Only merged palette v9 carries the camera; every palette carries the e-stop and the tag.
KEEP_OUT_RADII = (("palette_camera", 0.022), ("palette_estop", 0.040), ("palette_tag", 0.045))
CAMERA = "palette_camera"

CAMERA_MOUNT = (0.019, 0.023, 0.0235)

POSTS = (("probe_body", (0.0, 0.0, 0.030), 0.0175),
         ("probe_collar", (0.0, 0.0, 0.033), 0.005))

BODY_TOP_BELOW_BALL_M = 0.0556 - 0.030   # the probe body's white top under the ball's centre (POSTS, the URDF)


def parts(base_from_palette: np.ndarray, inkcaps=(), palette_urdf: Path | None = None) -> list[tuple[str, np.ndarray, float, bool]]:
    """(name, centre in the base, radius, post) for every part: a post stands from the table up to its centre."""
    def base(xyz):
        return (base_from_palette @ np.append(xyz, 1.0))[:3]

    if palette_urdf is None:
        from tatbot_description import repo_root
        palette_urdf = fitted_palette_urdf(repo_root(None))
    frames = {}
    for joint in ET.parse(palette_urdf).getroot().iter("joint"):
        child, parent, origin = joint.find("child"), joint.find("parent"), joint.find("origin")
        if child is not None and parent is not None and parent.get("link") == "palette_root" and origin is not None:
            frames[child.get("link")] = np.array([float(v) for v in origin.get("xyz", "0 0 0").split()])
    missing = {name for name, _ in KEEP_OUT_RADII if name != CAMERA} - frames.keys()
    if missing:
        raise ValueError(f"{palette_urdf}: missing station keep-out frames {sorted(missing)}")
    frames["palette_estop"] = frames["palette_estop"] + [0.0, 0.0, -0.0262]
    spheres = [(name, base(frames[name]), radius, False) for name, radius in KEEP_OUT_RADII if name in frames]
    # Cover both the design and the measured centre without assuming which part moved.
    from tatbot_motion import probe_geometry

    measured = probe_geometry.read(palette_urdf)
    padding = 0. if measured is None else np.linalg.norm(measured["ball_m"] - nominal_ball(palette_urdf))
    posts = [(name, xyz, radius + padding) for name, xyz, radius in POSTS]
    return spheres + [(name, base(xyz), radius, True) for name, xyz, radius in (*camera_mount(frames), *posts, *inkcaps)]


def camera_mount(frames: dict) -> list[tuple[str, np.ndarray, float]]:
    """The post under the palette camera's case and plate, on a palette that carries one."""
    if CAMERA not in frames:
        return []
    back, up, width = CAMERA_MOUNT
    return [("palette_camera_mount", np.add(frames[CAMERA], (back, 0.0, up)), width)]


def require_fresh(fix: StationFix, run_started: float, *, now: float | None = None,
                  max_age_s: float = MAX_AGE_S) -> float:
    """Refuse a fix measured before the run started or more than max_age_s ago; return its age in seconds."""
    measured = parse_utc(fix.measured_utc)
    now = time.time() if now is None else float(now)
    if measured < run_started - CLOCK_SKEW_S:
        raise StaleStationError(f"the station was measured at {fix.measured_utc}, before this run started: "
                                "measure it again (the palette may have moved since)")
    age = now - measured
    if age > max_age_s:
        raise StaleStationError(f"the station was measured {age:.0f} s ago, over the {max_age_s:.0f} s a fix "
                                "is used for: measure it again")
    if age < -CLOCK_SKEW_S:
        raise StaleStationError(f"the station's stamp {fix.measured_utc} is {-age:.0f} s ahead of this node's "
                                "clock")
    return max(age, 0.0)


def station_world_parts(zones, world_from_base: np.ndarray, table_z: float) -> list:
    """The station's parts (Calibration.zones: name, centre in the arm base, radius, post) in the collision
    scene's world: spheres, and posts standing from the table (table_z, the base) up along the base's z to their
    centre (tatbot_motion.collision.Scene.parts_clearance)."""
    world, up = np.asarray(world_from_base, float), np.asarray(world_from_base, float)[:3, 2]
    out = []
    for name, centre, radius, post in zones:
        at = (world @ np.append(centre, 1.0))[:3]
        out.append((name, "post", at, radius, max(float(centre[2]) - table_z, 1e-3), up) if post
                   else (name, "sphere", at, radius))
    return out


# The post: a 20 mm extrusion beside the camera, which a bracket holds a few centimetres off the post's axis in a
# direction nothing measures (the D555 cannot see its own post). A column 60 mm in radius about the camera's
# footprint takes both; the cube met the post within 40 mm of the footprint (2026-09-29).
POST_RADIUS_M = 0.060


@dataclass(frozen=True)
class Post:
    """A vertical post about (x, y) in the arm base, from the table up to top_m."""
    xy: tuple
    radius_m: float
    top_m: float


def overhead_post(camera_in_base) -> Post:
    """The post the overhead camera stands on: about the camera's footprint (its optical centre in the arm base,
    from the arm's registration), from the table up to it."""
    x, y, z = (float(v) for v in camera_in_base)
    return Post((x, y), POST_RADIUS_M, z)


def overhead_mount(repo=None, stack=None) -> str:
    """Read the mount of the same workspace that supplies the collision guard."""
    from tatbot_contracts.overhead import SCENE, read_scene
    from tatbot_description import repo_root

    from tatbot_motion.collision import keepouts_spec

    path = keepouts_spec(stack or {}) or SCENE
    root = repo_root(repo)
    if path == SCENE and not (root / path).is_file():
        return "post"
    return read_scene(root, path).get("overhead_mount", "post")


def overhead_posts(camera_in_base, repo=None, stack=None) -> list[Post]:
    """The post under the overhead camera (overhead_post), or none when a boom holds it (overhead_mount): no column
    stands under a camera a boom reaches from the side, and the keep-outs model the boom itself (2026-12-18)."""
    return [] if overhead_mount(repo, stack) == "boom" else [overhead_post(camera_in_base)]


TRIM_M = 0.002
MIN_PLANE_SHARE = 0.4


def _plane_inliers(points: np.ndarray, tries: int = 80) -> np.ndarray:
    """The largest set of points within TRIM_M of one plane (RANSAC, seeded: a run repeats)."""
    rng = np.random.default_rng(0)
    best = np.zeros(len(points), bool)
    for _ in range(tries):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        if np.linalg.norm(normal) < 1e-9:
            continue
        inliers = np.abs((points - a) @ (normal / np.linalg.norm(normal))) < TRIM_M
        if inliers.sum() > best.sum():
            best = inliers
    return best


def plane_depth(depth: np.ndarray, k, dist, keep: np.ndarray, px, min_px: int = 30, max_rms_m: float = 0.0015):
    """Depth along the pixel ray through a robust plane fitted to valid aligned depth.
    Return None with too few inliers, insufficient plane share or excessive residuals."""
    import cv2

    keep = keep & (depth > 0.05)
    if int(keep.sum()) < min_px:
        return None
    ys, xs = np.nonzero(keep)
    z = depth[ys, xs].astype(float)
    rays = cv2.undistortPoints(np.stack([xs, ys], 1).astype(float).reshape(-1, 1, 2), k, dist).reshape(-1, 2)
    points = np.c_[rays * z[:, None], z]
    kept = _plane_inliers(points)    # the disc: the stylus, its foot and what the outline took beside it drop out
    if int(kept.sum()) < max(min_px, MIN_PLANE_SHARE * len(points)):
        return None
    centre = points[kept].mean(axis=0)
    normal = np.linalg.svd(points[kept] - centre, full_matrices=False)[2][2]
    if float(np.sqrt(np.mean(((points[kept] - centre) @ normal) ** 2))) > max_rms_m:
        return None
    ray = np.append(cv2.undistortPoints(np.array([[px]], float), k, dist).reshape(2), 1.0)
    return float((normal @ centre) / (normal @ ray))


# A move between two fixes from the same source: over its repeatability, or a rotation over half a degree. The
# D555's fix of 8 shots repeats to 0.1 mm across and 0.3 mm in height, one shot's to 0.3 and 1.0 (2026-09-29).
MOVED_M = {"overhead_tag": 0.001, "wrist_tag": 0.001}
MOVED_RAD = math.radians(0.5)
# A dip goes at a palette moved up to twice that since its touch (2026-10-20: every stop doubled), the touched
# ball carried across by the fixes' own shift, which repeats to 0.1 mm; farther, the station is touched again.
DIP_MOVED_M, DIP_MOVED_RAD = 0.002, math.radians(1.0)
# The palette may lean this far from the base's vertical before it is refused. A tag's corners also fit a second pose,
# tilted 22-23 degrees on a level table; the more level one is the palette's.
MAX_TILT_RAD = math.radians(8.0)
# lean_by_corners weighs the corners, good to CORNER_SIGMA_PX after the light's bias, against a palette set down within
# LEAN_SIGMA_RAD of level. The depth over the tag is no judge of a lean: beside the probe's housing it read 3.7
# degrees where the corners, the table under the palette and the floor read 1.2-1.7 (2026-12-27).
CORNER_SIGMA_PX = 0.1
LEAN_SIGMA_RAD = math.radians(4.0)
# A lean changed this much between two fixes is a move. Fixes of 8 shots repeat it to about 0.1 degrees (2026-12-27).
LEAN_MOVED_RAD = math.radians(1.5)
# The shots of one fix agree this well, or the palette moved during it (or a detection is wrong).
SHOTS_AGREE_M = 0.002
SHOTS_AGREE_RAD = math.radians(1.0)


def anchored(base_from_palette: np.ndarray, ball: np.ndarray, ball_in_palette_m) -> np.ndarray:
    """Move the palette origin to the measured ball, retaining its rotation and URDF ball offset."""
    out = np.array(base_from_palette, float)
    out[:3, 3] += np.asarray(ball, float) - (out @ np.append(np.asarray(ball_in_palette_m, float), 1.0))[:3]
    return out


PALETTE_TARGETS = ("palette", "inkcap_palette")


def palette_target(urdf: Path) -> str:
    """Expected inventory target. A physical observation must independently match this fixture."""
    links = {link.get("name", "") for link in ET.parse(urdf).getroot().iter("link")}
    return "inkcap_palette" if any(name.startswith("inkcap_") for name in links) else "palette"


def palette_identity(fix: StationFix):
    """The observed fixture and installed seat travel with the measurement, including across a re-touch."""
    return fix.detail.get("palette_identity")


def palette_from_tag(palette_urdf: Path, *, require_confirmed: bool = False) -> np.ndarray:
    """palette_root <- installed palette_tag from the URDF; optionally require a confirmed seat."""
    root = ET.parse(palette_urdf).getroot()
    if require_confirmed and root.get("tag_pose_status") != "confirmed":
        raise ValueError("installed palette tag orientation is unconfirmed; confirm the printed pattern's "
                         "orientation on the new seat before measuring the station")
    for joint in root.iter("joint"):
        child, parent, origin = joint.find("child"), joint.find("parent"), joint.find("origin")
        if child is not None and child.get("link") == "palette_tag":
            if parent is None or parent.get("link") != "palette_root" or origin is None:
                raise ValueError(f"{palette_urdf}: palette_tag must hang off palette_root with an origin")
            return rpy_matrix([float(v) for v in origin.get("xyz", "0 0 0").split()],
                              [float(v) for v in origin.get("rpy", "0 0 0").split()])
    raise ValueError(f"{palette_urdf}: no joint to palette_tag")


UP = (0.0, 0.0, 1.0)


def _upright(up) -> np.ndarray:
    """The shortest rotation from the base's z to the unit vector `up`."""
    x, y, z = up
    return np.array([[1.0 - x * x / (1.0 + z), -x * y / (1.0 + z), x],
                     [-x * y / (1.0 + z), 1.0 - y * y / (1.0 + z), y], [-x, -y, z]])


def _standing(x: np.ndarray, up=UP) -> np.ndarray:
    """base <- palette_root for (x, y, z, yaw): the palette's z along `up`, turned by yaw about it."""
    pose = rpy_matrix(x[:3], [0, 0, x[3]])
    pose[:3, :3] = _upright(up) @ pose[:3, :3]
    return pose


def _yaw(pose: np.ndarray) -> float:
    """The turn `_standing` took to build this pose."""
    level = _upright(pose[:3, 2]).T @ pose[:3, :3]
    return math.atan2(level[1, 0], level[0, 0])


def lean_rad(up) -> float:
    """The angle between `up` and the base's vertical."""
    return math.acos(max(-1.0, min(1.0, float(up[2]))))


def standing_pose(corners_px, k, dist, camera_from_base: np.ndarray, model_corners, palette_tag: np.ndarray,
                  max_tilt_rad: float = MAX_TILT_RAD, *, up=UP) -> tuple[np.ndarray, float]:
    """Fit the position and yaw of an object standing along `up` (in the base; level unless a lean was measured) to
    its tag's corners; return pose and reprojection RMS.
    The palette (its palette tag) and the rinse holder (its rinse tag) both call this.
    Seed from the IPPE pose nearer `up`; refuse a lean, or a seed off it, over max_tilt_rad.
    Corner order must match the detector; palette_tag is object_root <- tag."""
    import cv2
    from scipy.optimize import least_squares

    pixels = np.asarray(corners_px, float).reshape(4, 2)
    model = np.asarray(model_corners, float).reshape(4, 3)
    base_from_camera = np.linalg.inv(camera_from_base)
    tag_from_palette = np.linalg.inv(palette_tag)
    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(model, pixels, k, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    free = []
    for rvec, tvec in zip(rvecs, tvecs, strict=True):
        camera_from_tag = np.eye(4)
        camera_from_tag[:3, :3], camera_from_tag[:3, 3] = cv2.Rodrigues(rvec)[0], np.ravel(tvec)
        free.append(base_from_camera @ camera_from_tag @ tag_from_palette)
    if not free:
        raise ValueError("no pose of the tag fits its corners")
    if lean_rad(up) > max_tilt_rad:
        raise ValueError(f"the object leans {math.degrees(lean_rad(up)):.1f} deg from the arm's vertical, over "
                         f"{math.degrees(max_tilt_rad):.0f}: level it")
    guess = max(free, key=lambda pose: pose[:3, 2] @ up)
    tilt = math.acos(max(-1.0, min(1.0, guess[:3, 2] @ up)))
    if tilt > max_tilt_rad:
        raise ValueError(f"the object's nearest pose tilts {math.degrees(tilt):.1f} deg from how it should stand, "
                         f"over {math.degrees(max_tilt_rad):.0f}: not the object standing on the table")
    corners = np.c_[model, np.ones(4)].T

    def residual(x):
        in_camera = (camera_from_base @ _standing(x, up) @ palette_tag @ corners)[:3].T
        projected, _ = cv2.projectPoints(in_camera, np.zeros(3), np.zeros(3), k, dist)
        return (projected.reshape(4, 2) - pixels).ravel()

    fitted = least_squares(residual, np.array([*guess[:3, 3], math.atan2(guess[1, 0], guess[0, 0])]))
    return _standing(fitted.x, up), float(np.sqrt(np.mean(fitted.fun.reshape(4, 2) ** 2) * 2.0))


def lean_by_corners(corners_px, k, dist, camera_from_base: np.ndarray, model_corners,
                    palette_tag: np.ndarray) -> np.ndarray:
    """The palette's upward unit vector in the base, from the shape of its tag's corners. The tag's size, which the
    light changes, only moves its range."""
    import cv2
    from scipy.optimize import least_squares

    pixels = np.asarray(corners_px, float).reshape(4, 2)
    corners = np.c_[np.asarray(model_corners, float).reshape(4, 3), np.ones(4)].T
    level, _ = standing_pose(pixels, k, dist, camera_from_base, model_corners, palette_tag, math.pi)

    def up_of(x):
        return np.array([x[4], x[5], 1.0]) / math.sqrt(1.0 + x[4] ** 2 + x[5] ** 2)

    def residual(x):
        in_camera = (camera_from_base @ _standing(x[:4], up_of(x)) @ palette_tag @ corners)[:3].T
        projected, _ = cv2.projectPoints(in_camera, np.zeros(3), np.zeros(3), k, dist)
        return np.r_[(projected.reshape(4, 2) - pixels).ravel() / CORNER_SIGMA_PX, x[4:] / LEAN_SIGMA_RAD]

    start = np.array([*level[:3, 3], _yaw(level), 0.0, 0.0])
    return up_of(least_squares(residual, start, x_scale=[0.01, 0.01, 0.01, 0.1, 0.05, 0.05]).x)


TAG_DEPTH_SHARE = 0.8        # the tag's plane from the depth over this much of its quad about its centre
TAG_DEPTH_RMS_M = 0.003      # the D555's depth over the tag lies this near one plane, or the tag is not placed by it


def tag_centre_by_depth(corners_px, depth_m: np.ndarray, k, dist) -> np.ndarray | None:
    """Place the tag centre by its diagonal-crossing ray and a plane over its inner quad.
    Aligned depth avoids apparent-size bias; return None without enough planar depth."""
    import cv2


    c = np.asarray(corners_px, float).reshape(4, 2)
    d1, d2 = c[2] - c[0], c[3] - c[1]
    t = np.linalg.solve(np.column_stack([d1, -d2]), c[1] - c[0])[0]
    centre = c[0] + t * d1
    quad = centre + TAG_DEPTH_SHARE * (c - centre)
    keep = np.zeros(depth_m.shape, np.uint8)
    cv2.fillConvexPoly(keep, np.round(quad).astype(np.int32), 1)
    z = plane_depth(depth_m, k, dist, keep.astype(bool), centre, min_px=30, max_rms_m=TAG_DEPTH_RMS_M)
    if z is None:
        return None
    return np.append(cv2.undistortPoints(np.array([[centre]], float), k, dist).reshape(2), 1.0) * z


def placed_at(pose: np.ndarray, palette_tag: np.ndarray, tag_in_base) -> np.ndarray:
    """`pose` (base <- palette_root) moved so its tag's centre stands at tag_in_base; its rotation kept."""
    out = np.array(pose, float)
    out[:3, 3] += np.asarray(tag_in_base, float) - (pose @ palette_tag)[:3, 3]
    return out


def mean_standing(poses, what: str, *, agree_m: float = SHOTS_AGREE_M,
               agree_rad: float = SHOTS_AGREE_RAD) -> tuple[np.ndarray, float, float]:
    """(the mean of several shots' standing_poses of one thing, their largest shift from it in metres, their largest
    turn in radians); ValueError when they disagree beyond agree_m or agree_rad. The mean stands along the mean lean."""
    poses = [np.asarray(pose, float) for pose in poses]
    if not poses:
        raise ValueError(f"no shot measured the {what}")
    yaws = np.array([_yaw(pose) for pose in poses])
    up = np.mean([pose[:3, 2] for pose in poses], axis=0)
    yaw = math.atan2(float(np.mean(np.sin(yaws))), float(np.mean(np.cos(yaws))))
    position = np.mean([pose[:3, 3] for pose in poses], axis=0)
    shift = max(float(np.linalg.norm(pose[:3, 3] - position)) for pose in poses)
    turn = max(abs(math.remainder(float(y) - yaw, 2.0 * math.pi)) for y in yaws)
    if shift > agree_m or turn > agree_rad:
        raise ValueError(f"the {len(poses)} shots disagree by up to {shift * 1000:.1f} mm and {math.degrees(turn):.2f} "
                         f"deg: the {what} moved during the fix, or a shot saw something else")
    return _standing(np.array([*position, yaw]), up / np.linalg.norm(up)), shift, turn


def from_poses(arm: str, poses, measured_utc: str, palette_urdf: Path, source: str, detail: dict | None = None,
               *, agree_m: float = SHOTS_AGREE_M, agree_rad: float = SHOTS_AGREE_RAD) -> StationFix:
    """Mean several palette poses; refuse disagreement beyond agree_m/agree_rad.
    Return a fix with its URDF ball position, exposure time, source, lean and spread evidence."""
    base_from_palette, shift, turn = mean_standing(poses, "palette", agree_m=agree_m, agree_rad=agree_rad)
    ball = (base_from_palette @ np.append(ball_in_palette(palette_urdf), 1.0))[:3]
    detail = dict(detail or {}, shots=len(poses), shot_spread_mm=round(shift * 1000.0, 3),
                  shot_spread_deg=round(math.degrees(turn), 3),
                  lean_deg=round(math.degrees(lean_rad(base_from_palette[:3, 2])), 2))
    return StationFix(arm, base_from_palette, ball, measured_utc, source, detail)


def corner_reading(fix: StationFix) -> StationFix:
    """`fix` where its tag's corners ranged the palette, whatever placed it since, so fixes compare like with like."""
    shift = (fix.detail.get("range_check") or {}).get("placed_minus_corners_m")
    return fix if shift is None else _moved_by(fix, -np.asarray(shift, float))


def _moved_by(fix: StationFix, shift: np.ndarray) -> StationFix:
    pose = np.array(fix.base_from_palette, float)
    pose[:3, 3] += shift
    return replace(fix, base_from_palette=pose, ball=np.asarray(fix.ball, float) + shift)


HOVER_APART_M = 0.020   # two sights of the palette further apart than this are not of one, and nothing hovers over it


def unsettled(fix: StationFix) -> bool:
    """Whether the corners and the depth range the palette too far apart in height for a tool that must know it."""
    return (fix.detail.get("range_check") or {}).get("settled", True) is False


def ball_heights(fix: StationFix) -> tuple[float, float]:
    """The lowest and the highest the overhead's readings put the ball: one height, unless they disagree (unsettled)."""
    if not unsettled(fix):
        return float(fix.ball[2]), float(fix.ball[2])
    corner = float(corner_reading(fix).ball[2])
    lowest, highest = sorted((corner, corner + float(fix.detail["range_check"]["depth_minus_corners_m"][2])))
    return lowest, highest


def height_miss(fix: StationFix, z: float) -> float:
    """How far (m) a ball touched at height z stands outside what the overhead's readings allow, up positive."""
    lowest, highest = ball_heights(fix)
    return z - min(max(z, lowest), highest)


def station_moved(before: StationFix, after: StationFix, *, translation_m: float | None = None,
                  rotation_rad: float = MOVED_RAD) -> dict:
    """Compare one arm's fixes by ball displacement, palette turn (rotation_rad) and lean (LEAN_MOVED_RAD).
    Translation tolerance defaults to the looser source's measured repeatability. Both are compared as their corners
    range the palette, whichever reading placed them."""
    before, after = corner_reading(before), corner_reading(after)
    if before.arm != after.arm:
        raise ValueError(f"fixes of two arms ({before.arm}, {after.arm}) are not comparable")
    tolerance = translation_m if translation_m is not None else max(MOVED_M.get(before.source, 0.003),
                                                                    MOVED_M.get(after.source, 0.003))
    shift = float(np.linalg.norm(np.asarray(after.ball) - np.asarray(before.ball)))
    old, new = np.asarray(before.base_from_palette, float), np.asarray(after.base_from_palette, float)
    angle = abs(math.remainder(_yaw(new) - _yaw(old), 2.0 * math.pi))
    lean = float(np.arccos(np.clip(old[:3, 2] @ new[:3, 2], -1.0, 1.0)))
    return {"moved": shift > tolerance or angle > rotation_rad or lean > LEAN_MOVED_RAD, "shift_m": shift,
            "rotation_rad": angle, "lean_rad": lean,
            "tolerance_m": tolerance, "before_utc": before.measured_utc, "after_utc": after.measured_utc}


# --- the station touched -----------------------------------------------------------------------------------------
# The overhead fix places the palette through the arm's registration, which has put the probe's ball 3-8 mm from
# where the arm's touches find it (2026-09-29..10-03), against cap bores 7-14 mm across. A dip aims by the touches
# instead: the calibration's S1 measures the ball's centre in the arm's base through the tcp it commands, and the
# caps follow from the CAD offsets about it. Touches and dip share the arm's kinematics and the tcp's length, so
# those errors cancel over the 40 mm from the ball to a cap. The fix still supplies the palette's yaw and says
# whether the palette has moved since.
TOUCH_SCHEMA = "tatbot.station-touch/1"
TOUCH_TCP_CHANGE_M = 0.005   # a tcp moved further than this since the touches is another tool's seat: touch again
# The touches' edge passes cannot measure the ball's height; the palette camera can (calib height). The overhead fix
# repeats to ~0.3 mm in height and read the ball 2.4-2.8 mm over the camera's height all of 2026-10-14/15, while a
# touch-only height 5.4 mm low put the 3RL through a cap's floor (2026-10-15). A dip refuses a touched ball whose height
# stands further than this from the fresh fix's; a re-touch carries the camera's height when the ball moved less than
# CARRY_HEIGHT_XY_M across.
# FIX_HEIGHT_M is shared with the convex length replay.
# A height the palette camera measured is the arm's own reading of the ball; the overhead's bias against it is the
# overhead's (3-6 mm high at times, 2026-10-12; +5.2 mm with the D555 hung 0.58 m over the playroom table on 2026-10-16,
# where the camera's 82.90 mm matched 10-14's 82.81; 8.9 mm low on the xArm rig, 2026-11-09, where both wrist D405s read
# the table 7-12 mm over the D555 too). Such a height is checked only for a gross error: the misread tip that set one
# 12.1 mm low (2026-10-22) is now refused before any height is read, by the sweep's in-focus sighting and scale checks.
FIX_HEIGHT_CAMERA_M = 0.012
CARRY_HEIGHT_XY_M = 0.003
# What measured a touch's ball height (StationTouch.height_source), each an arm's own reading of the ball's top: the
# palette camera's (calib height), the reference the wrist gauge is fitted against, and the wrist gauge's over the probe
# body's white top (calib height --camera), which stands in while the palette camera cannot read (2026-11-21).
PALETTE_CAMERA, WRIST_GAUGE = "the palette camera", "the wrist gauge"


def height_measured(touch) -> bool:
    """Whether an arm's reading of the ball's top (the palette camera's or the wrist gauge's) set `touch`'s height."""
    return any(source in touch.height_source for source in (PALETTE_CAMERA, WRIST_GAUGE))


def touch_path(arm: str) -> Path:
    return Path(f"~/tatbot-ros/calib/station-touch-{arm}.json").expanduser()


def guard_fix_path(arm: str) -> Path:
    return touch_path(arm).with_name(f"station-guard-{arm}.json")


def _check_guard_fix(arm: str, fix: StationFix) -> None:
    from tatbot_motion.dip import _pose

    if fix.arm != arm or fix.source != "overhead_tag":
        raise ValueError(f"expected an overhead station fix for {arm}")
    parse_utc(fix.measured_utc)
    _pose(fix.base_from_palette)
    if fix.rinse is not None:
        _pose(fix.rinse)
    ball = np.asarray(fix.ball, float)
    if ball.shape != (3,) or not np.isfinite(ball).all():
        raise ValueError("invalid station ball position")


def load_guard_fix(arm: str) -> StationFix:
    """Last overhead observation for collision geometry, in this arm's base."""
    data = json.loads(guard_fix_path(arm).read_text())
    if not isinstance(data, dict):
        raise ValueError("expected a station fix record")
    fix = StationFix.from_dict(data)
    _check_guard_fix(arm, fix)
    return fix


def latest_guard_fix(arm: str, cached: StationFix | None = None) -> StationFix:
    """A standalone station read can supersede the running session's copy between goals."""
    try:
        saved = load_guard_fix(arm)
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        if cached is None or cached.arm != arm:
            raise
        return cached
    if cached is not None and cached.arm == arm and parse_utc(cached.measured_utc) > parse_utc(saved.measured_utc):
        return cached
    return saved


def save_guard_fix(arm: str, fix: StationFix) -> None:
    """Publish atomically, even when two readers finish processing captures out of order."""
    _check_guard_fix(arm, fix)
    path = guard_fix_path(arm)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if latest_guard_fix(arm, fix) is not fix:
            return
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            candidate = Path(directory) / path.name
            candidate.write_text(json.dumps(fix.as_dict(), allow_nan=False) + "\n")
            candidate.replace(path)


def guard_loads(repo):
    """Declared caps for the guard. Unreadable declarations leave every cap at full height."""
    import ink_spec

    try:
        return ink_spec.load_palette_load(repo)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def fix_world_parts(repo, fix, base, loads=None) -> list:
    """The palette, caps and optional rinse holder at the overhead fix, in the guard's world."""
    from tatbot_motion import rinse

    (urdf, palette), pose = palette_files(repo), np.asarray(fix.base_from_palette, float)
    rims = inkcap_rims(urdf, palette, load=loads, base_from_palette=pose)
    zones = parts(pose, rims, urdf) + rinse.parts(repo, fix.rinse)
    return station_world_parts(zones, base, float(pose[2, 3]))


@dataclass
class StationTouch:
    arm: str
    tool_id: str
    ball: np.ndarray            # the probe ball's centre in <arm>/base_link, as the touches' tcp met it
    rotation: np.ndarray        # the tool's rotation in the base at those touches
    tcp_m: np.ndarray           # <arm>/tool_mount -> tcp, the tcp the touches commanded
    joint_offsets: list         # config/workspace.yaml joint_offsets_rad the kinematics carried
    fix: StationFix             # the overhead fix the touches started from
    run: str
    measured_utc: str
    height_source: str = ""     # what measured the ball's height (calib height), "" when only the touches did

    def as_dict(self) -> dict:
        return {"schema": TOUCH_SCHEMA, "arm": self.arm, "tool_id": self.tool_id, "ball": np.asarray(self.ball).tolist(),
                "rotation": np.asarray(self.rotation).tolist(), "tcp_m": np.asarray(self.tcp_m).tolist(),
                "joint_offsets": [float(v) for v in self.joint_offsets], "fix": self.fix.as_dict(), "run": self.run,
                "measured_utc": self.measured_utc, "height_source": self.height_source}

    @classmethod
    def from_dict(cls, data: dict) -> StationTouch:
        if data.get("schema") != TOUCH_SCHEMA:
            raise ValueError(f"not a {TOUCH_SCHEMA} record")
        return cls(data["arm"], data["tool_id"], np.asarray(data["ball"], float), np.asarray(data["rotation"], float),
                   np.asarray(data["tcp_m"], float), list(data["joint_offsets"]), StationFix.from_dict(data["fix"]),
                   data["run"], data["measured_utc"], data.get("height_source", ""))

    def write(self, path: Path | None = None) -> Path:
        import json

        path = path or touch_path(self.arm)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.as_dict(), indent=1) + "\n")
        return path


def joint_offsets(repo: Path, arm: str) -> list[float]:
    """config/workspace.yaml `<arm>.joint_offsets_rad`, the model correction the kinematics carry (zeros if none)."""
    from tatbot_description import arm_model, tool_spec

    section = tool_spec.read_workspace(repo).get(arm) or {}
    return [float(v) for v in section.get("joint_offsets_rad") or [0.0] * arm_model.for_arm(arm, repo).n]


def load_touch(arm: str, path: Path | None = None) -> StationTouch:
    """The arm's newest station touch, or StaleStationError naming how to measure one."""
    import json

    path = path or touch_path(arm)
    if not path.is_file():
        raise StaleStationError("the station has not been touched: tatbot ros calib run --station-only")
    return StationTouch.from_dict(json.loads(path.read_text()))


# A shift both fixes' rinse holders share is the camera's, not the palette's. Overnight the overhead's fixes of the
# palette stepped 1.04 mm in x and the rinse holder's, 200 mm off, 1.4-1.6 mm the same way; the step was carried
# into every dip, and a touch with the fitted tool then found the ball 1.1 mm from that aim and 0.1 mm from the old
# touch's own (ros-calib run 76dc, 2026-11-22). The holder stands apart from the palette, so the two moving alike
# within the fix's repeatability is the view that moved; a palette moved on the table leaves the holder behind.
def view_shifted(before: StationFix, after: StationFix) -> bool:
    """Whether the palette's shift between two fixes is one the rinse holder they both placed shares within the
    fix's repeatability (MOVED_M): the camera's view moved, and the palette stands where it was touched."""
    if before.rinse is None or after.rinse is None:
        return False
    palette = (np.asarray(after.ball, float) - np.asarray(before.ball, float))[:2]
    holder = (np.asarray(after.rinse, float)[:3, 3] - np.asarray(before.rinse, float)[:3, 3])[:2]
    tolerance = max(MOVED_M.get(before.source, 0.003), MOVED_M.get(after.source, 0.003))
    return bool(np.linalg.norm(palette - holder) <= tolerance)


def _carried_ball(touch: StationTouch, fix: StationFix, delta) -> np.ndarray:
    """Apply the TCP change at the touch rotation. Add the ball's measured XY shift if station_moved detects
    translation or rotation beyond repeatability and view_shifted finds no shared shift with the rinse holder."""
    ball = touch.ball + touch.rotation @ delta
    if station_moved(touch.fix, fix)["moved"] and not view_shifted(touch.fix, fix):
        ball[:2] += (np.asarray(fix.ball, float) - np.asarray(touch.fix.ball, float))[:2]
    return ball


def _touch_mismatch(touch, fix, tool_id, joint_offsets, same_body):
    why = None
    if touch.arm != fix.arm:
        why = f"the touch is the {touch.arm} arm's"
    elif touch.tool_id != tool_id and not same_body:
        why = f"the station was touched with {touch.tool_id}, and {tool_id} is fitted"
    elif not np.allclose(np.asarray(touch.joint_offsets, float), np.asarray(joint_offsets, float), atol=1e-6):
        why = "the joint offsets changed since the touch"
    elif palette_identity(touch.fix) != palette_identity(fix):
        why = "the observed palette or its tag seat changed"
    elif touch.fix.detail.get("registration_sha256") != fix.detail.get("registration_sha256"):
        why = "the arm's registration changed since the touch"
    return why


def touched_palette(touch: StationTouch, fix: StationFix, *, tool_id: str, tcp_m, joint_offsets,
                    palette_urdf: Path, same_body: bool = False, check_height: bool = True) -> np.ndarray:
    """<arm>/base_link <- palette_root for aiming at the caps: the fresh fix's rotation about the touched ball.

    Raises StaleStationError for another arm, an incompatible tool, changed joint offsets or registration, a TCP
    change over TOUCH_TCP_CHANGE_M, or palette translation over DIP_MOVED_M or rotation over DIP_MOVED_RAD.
    Within those limits, _carried_ball applies the TCP change and any lateral palette correction.
    At the touches' rotation the same joints put the new tcp R (t_new - t_old) further on. Another cartridge
    in the same machine (`same_body`: tatbot_description.same_machine) carries it the same way: its tcp is the touched cartridge's
    plus their tips' difference, which the wrist gauge's fits of the two measure. `check_height` False skips the
    touched height against the overhead fix's: the overhead's registration through the wrist (tatbot_calib.overhead)
    places its views by the touch while that registration is what stands the two apart."""
    why = _touch_mismatch(touch, fix, tool_id, joint_offsets, same_body)
    delta = np.asarray(tcp_m, float) - touch.tcp_m
    if why is None and float(np.linalg.norm(delta)) > TOUCH_TCP_CHANGE_M:
        why = f"the tcp moved {np.linalg.norm(delta) * 1000:.1f} mm since the touch"
    if why is None:
        moved = station_moved(touch.fix, fix, translation_m=DIP_MOVED_M, rotation_rad=DIP_MOVED_RAD)
        if moved["moved"]:
            why = (f"the palette moved {moved['shift_m'] * 1000:.1f} mm, {math.degrees(moved['rotation_rad']):.2f} deg "
                   f"since the touch ({touch.fix.measured_utc})")
    if why is not None:
        raise StaleStationError(f"{why}: touch the station again (tatbot ros calib run --station-only)")
    ball = _carried_ball(touch, fix, delta)
    height = float(ball[2] - np.asarray(fix.ball, float)[2])
    limit = FIX_HEIGHT_CAMERA_M if height_measured(touch) else FIX_HEIGHT_M
    if check_height and abs(height) > limit:
        raise StaleStationError(
            f"the touched ball stands {height * 1000:+.1f} mm from the overhead fix in height (at most "
            f"{limit * 1000:.1f}): measure its height with the palette camera (tatbot ros calib height) or, while "
            "that camera cannot read, the wrist gauge (tatbot ros calib height --camera wrist_1), or touch the "
            "station again")
    return anchored(fix.base_from_palette, ball, ball_in_palette(palette_urdf))


def carry_height(touch: StationTouch, previous: StationTouch | None) -> tuple[StationTouch, str]:
    """A re-touch without its own height source inherits the previous ball Z and its recorded source when the
    arm, tool, TCP, joint offsets and registration match and the XY displacement is at most 3 mm. The source
    can be the palette camera or the wrist gauge. Return the touch to adopt and a note for the log."""
    if previous is None or not previous.height_source or touch.height_source:
        return touch, ""
    across = float(np.linalg.norm(np.asarray(touch.ball, float)[:2] - np.asarray(previous.ball, float)[:2]))
    same = (previous.tool_id == touch.tool_id and previous.arm == touch.arm
            and np.allclose(np.asarray(previous.joint_offsets, float), np.asarray(touch.joint_offsets, float), atol=1e-6)
            and np.allclose(previous.tcp_m, touch.tcp_m, atol=1e-6)
            and palette_identity(previous.fix) == palette_identity(touch.fix)
            and previous.fix.detail.get("registration_sha256") == touch.fix.detail.get("registration_sha256"))
    if not same or across > CARRY_HEIGHT_XY_M:
        why = "another tool, joint model, tcp, palette or registration" if not same else f"the ball moved {across * 1000:.1f} mm"
        return touch, (f"the camera's height of touch {previous.run} does not carry ({why}): this touch's height is the "
                       "touches' own, which cannot measure the ball's top; measure it before dipping "
                       f"(tatbot ros calib height)")
    ball = np.asarray(touch.ball, float).copy()
    dropped = float(ball[2] - previous.ball[2])
    ball[2] = float(previous.ball[2])
    carried = replace(touch, ball=ball,
                                  height_source=f"{previous.height_source}; carried over touch {touch.run}")
    return carried, (f"kept the camera's ball height from touch {previous.run} (the touches read it {dropped * 1000:+.1f} "
                     f"mm; the ball moved {across * 1000:.1f} mm across)")
