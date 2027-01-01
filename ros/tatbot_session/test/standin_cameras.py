#!/usr/bin/env python3
"""The rig's cameras without the rig: a stand-in for visiond's wrist socket and for the overhead's corners.

It holds the truth: where the sticker sheet lies, on which surface, and how both move. It follows /joint_states and
sends what the two wrist cameras would see from where the arm really is, on visiond's socket and in its format, and the
sheet's corners on /tatbot/constellation_overhead as the bridge does. The session under test is told nothing.

Depth comes as visiond sends it: laid on the colour picture's pixels, each value measured along the DEPTH camera's own axis,
half a degree off the colour camera's. Both frames of a pair say so in `alignment_calibration`; who reads the values as the
colour camera's is up to a millimetre off. No frame arrives before its exposure has ended.

    standin_cameras.py serve --socket S --log truth.jsonl [--scene scene.yaml] [--urdf arm.urdf] [--bus tcp/127.0.0.9:7447]
    standin_cameras.py tell S slide x_mm=10 after_drawn_mm=15
    standin_cameras.py check S --log truth.jsonl
    standin_cameras.py judge truth.jsonl [--program program.json] [--bag bag_0.mcap]

`tell` commands: slide x_mm y_mm up_mm turn_deg lean_deg over_s after_drawn_mm (base axes; about the sheet's middle it turns, and
leans about x),
silence camera=wrist_1|wrist_2|both|overhead [for_s], speak camera=..., cover ids=198,199, cover camera=overhead (it
then reports the sheet lost) or a wrist camera (its pictures are dark), uncover the same, push turn_deg (the overhead camera's boom,
which nobody measures again), glare off_mm (the wrist cameras read everything so much farther), restart [down_s] (the wrist
cameras' owner), where, misdate camera=wrist_1|wrist_2 age_s [per_s] [for_s] (its pictures are dated so long before visiond had
them, growing by per_s a second).

A picture taken in the middle of its exposure at M shows the arm where the joints that arrive `joint_delay_s` after M
say it is. That is 0 on the real arm: in a drawing of 30 December the stickers scatter 0.26 mm with the joints of
mid-exposure and 0.40 mm with those of 95 ms later. A job may set another delay to see that the session notices.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(os.environ.get("TATBOT_REPO") or Path(__file__).resolve().parents[3])
for _sub in ("scripts/lib", "scripts/vision"):
    if (REPO / _sub).is_dir() and str(REPO / _sub) not in sys.path:
        sys.path.insert(0, str(REPO / _sub))

ARM, BASE, MOUNT, TIP = "xarm", "xarm/base_link", "xarm/tool_mount", "xarm/tcp"
JOINTS = [f"xarm/joint{i}" for i in range(1, 8)]
DEPTH_UNIT_M = 1e-4
SIGNS = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]], float)   # top-left, top-right, bottom-right, bottom-left
PAPER, SKIN, TABLE, PEN, INK = 225, 165, 105, 35, 22            # grey levels; a pen this dark is not read as skin

# A scene file changes any of these. Metres and radians as in stack.yaml, whose fixed page the sheet starts on.
SCENE = {
    "sheet": {"xyz": [0.400, 0.0, 0.040], "rpy": [0.0, 0.0, -1.5708], "size_m": [0.128, 0.172],
              "radius_m": None,      # a limb of this radius instead of a flat page; the sheet is wrapped on its top
              "axis_deg": 90.0},     # which way the limb runs, from the sheet's +x
    "stickers": [{"id": 198, "edge_m": 0.015, "at_m": [0.0545, 0.0765], "turn_deg": 0.0},
                 {"id": 199, "edge_m": 0.015, "at_m": [-0.0545, -0.0765], "turn_deg": 0.0},
                 {"id": 200, "edge_m": 0.015, "at_m": [-0.0545, 0.0765], "turn_deg": 0.0},
                 {"id": 201, "edge_m": 0.015, "at_m": [0.0545, -0.0765], "turn_deg": 0.0}],
    "table_z_m": None,               # what lies under a limb; None: just below it
    "tags": [],                      # flat tags on boards, the palette's: {id, edge_m, xyz, rpy, board_m: [w, h]}
    "joint_delay_s": 0.0,
    "ink_m": 0.0003,                 # the pen marks the sheet below this height
    "wrist": {"size": [1280, 720], "fps": 5, "exposure_ms": 28.6, "fx": 652.4, "fy": 651.5, "ppx": 632.6, "ppy": 356.7,
              "distortion": [-0.0543, 0.0589, -0.0003, 0.0010, -0.0193], "client_ms": 20,
              # A picture is there this long after its exposure ended, by role: the medians of a ten-hour night on the rig.
              "late_ms": {"wrist_1": 185, "wrist_2": 28},
              # The depth camera's own lens, and its place in the colour camera (rotation column by column), as a D405 reports them.
              "depth": {"fx": 647.12, "fy": 647.12, "ppx": 647.96, "ppy": 356.65, "model": "BrownConrady",
                        "rotation": [0.9999600052833557, 0.0033594402484595776, -0.008285711519420147, -0.003354839514940977,
                                     0.9999942183494568, 0.000569098221603781, 0.008287575095891953, -0.0005412782193161547,
                                     0.999965488910675],
                        "translation": [3.15e-05, 1.03e-05, 0.000241709]},
              # It sits so far from where its calibration has it on the mount. Where that puts its tags turns with the tool.
              "eye_off_m": [0.0, 0.0, 0.0],
              "depth_off_m": 0.0,        # the depth says everything lies this much farther than it does
              "depth_noise_m": 0.0004,   # and scatters by this much, 80 pixels together and every picture anew,
              "depth_picture_m": 0.0003, # each picture as a whole by this much, and as long as the camera stands in one place
              "depth_place_m": 0.0004,   # by this much alike (2026-12-31: three pictures 0.5 mm apart, from look to look 0.5)
              "corner_px": 0.5,          # a tag's corner scatters by this much each way (a set-up's fit leaves 0.2 to 2.1 px)
              "gaps": None,              # by role: so many pictures come, so many are lost, by turns; of a camera not named all come
              "gaps_from_s": 0.0,        # and how far into that it begins
              "pen": None},              # the datasheet of the tool in the pictures, when it is not the fitted one's
    "overhead": {"size": [1280, 720], "fx": 645.38, "fy": 644.4, "ppx": 646.8, "ppy": 362.7, "distortion": [0, 0, 0, 0, 0],
                 "xyz": [0.3288, 0.3472, 0.4095], "rpy": [-2.57, -0.20, -3.14],   # where the room's file has it (stack.yaml on_rig)
                 "sigma_m": 0.0012,
                 # It takes a picture, works on it for so long (least, quarters and most of 242 readings of 2026-12-31), sends what
                 # it read, and takes the next, 5 a second at most. Longer where it finds no sticker.
                 "late_s": {"seen": [0.07, 0.17, 0.28, 0.37, 1.12], "lost": [0.12, 0.58, 0.70, 0.77, 1.21]},
                 # What it reads is so far from where the wrist cameras see the same sticker, on still skin: all of them together
                 # (that day's; -9 to 0 mm in height in December), each by its own (one sigma), and each corner by its own. So the
                 # sheet it sees is also turned, by 2.6 deg (the middle of 42 set-ups; 8.6 at most). And every reading scatters.
                 "bias_m": [0.0012, 0.0037, -0.0055], "sticker_m": 0.0009, "corner_m": 0.0006, "noise_m": 0.0004,
                 "depth": {"fx": 637.6, "fy": 637.6, "ppx": 639.71, "ppy": 364.31, "model": "None",   # as the D555 reports them
                           "rotation": [0.999994695186615, -0.0008432199829258025, 0.003147300099954009, 0.0008536800160072744,
                                        0.9999940991401672, -0.0033242199569940567, -0.0031444800551980734, 0.0033268900588154793,
                                        0.9999895095825195],
                           "translation": [-0.05908877, 1.369e-05, 0.00030984]},
                 "arm_radius_m": 0.05,   # the arm hides what lies behind it; 0: it never does
                 # Each small sticker is read by itself: leaning about each of its axes, and off along the way to the camera, by so
                 # much (one sigma), and the same for as long as the arm stands where it does. Measured on sheets that lay still.
                 "lean_deg": 1.5, "off_m": 0.0003,
                 "off_by_arm": [],       # [id, metres]: read so much nearer the camera while the arm hides another of them
                 "curved": [],           # ids that only the curved reader reads
                 "misses": [],           # and that it never reads
                 "calibration_id": "standin"},
}


def merged(base: dict, change: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (change or {}).items():
        if key not in base:
            raise ValueError(f"the scene has no {key!r}: {sorted(base)}")
        out[key] = merged(base[key], value) if isinstance(base[key], dict) else value
    return out


def rotation(rpy) -> np.ndarray:
    (cr, cp, cy), (sr, sp, sy) = np.cos(rpy), np.sin(rpy)
    return np.array([[cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr], [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
                     [-sp, cp*sr, cp*cr]])


def pose(xyz, rpy) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rotation(rpy), xyz
    return out


def inverse(t: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = t[:3, :3].T, -t[:3, :3].T @ t[:3, 3]
    return out


def moved(t: np.ndarray, points) -> np.ndarray:
    return np.asarray(points, float) @ t[:3, :3].T + t[:3, 3]


class Arm:
    """`base_link` to a link at many joint angles at once, from the robot description."""

    def __init__(self, urdf: Path):
        from urdf_kinematics import UrdfChain

        self.tree = UrdfChain(urdf)
        self.steps: dict[str, list] = {}

    def _steps(self, link: str) -> list:
        if link not in self.steps:
            steps, at = [], link
            while at != BASE:
                joint = self.tree.joints[self.tree.parent_of[at]]
                steps.append((joint["origin"], JOINTS.index(joint["name"]) if joint["name"] in JOINTS else None,
                              joint["axis"] / np.linalg.norm(joint["axis"])))
                at = joint["parent"]
            self.steps[link] = steps[::-1]
        return self.steps[link]

    def pose(self, link: str, q) -> np.ndarray:
        """(4, 4) for seven angles, (N, 4, 4) for (N, 7)."""
        q = np.asarray(q, float)
        out = np.broadcast_to(np.eye(4), (*q.shape[:-1], 4, 4))
        for origin, index, (x, y, z) in self._steps(link):
            out = out @ origin
            if index is not None:
                c, s = np.cos(q[..., index]), np.sin(q[..., index])
                turn, k = np.zeros((*c.shape, 4, 4)), 1 - c
                for r, row in enumerate(((c + x*x*k, x*y*k - z*s, x*z*k + y*s), (y*x*k + z*s, c + y*y*k, y*z*k - x*s),
                                         (z*x*k - y*s, z*y*k + x*s, c + z*z*k))):
                    for col, value in enumerate(row):
                        turn[..., r, col] = value
                turn[..., 3, 3] = 1
                out = out @ turn
        return out

    def across(self, one: str, other: str) -> np.ndarray:
        """One link to another that is fixed to it."""
        still = np.zeros(7)
        return inverse(self.pose(one, still)) @ self.pose(other, still)


class Optics:
    """A camera's lens in librealsense's inverse Brown-Conrady model, which the D405s report."""

    def __init__(self, spec: dict):
        self.width, self.height = spec["size"]
        self.f, self.c = np.array([spec["fx"], spec["fy"]]), np.array([spec["ppx"], spec["ppy"]])
        self.k = [float(v) for v in spec["distortion"]]
        self.document = {"schema": "tatbot.camera-intrinsics/1", "width": self.width, "height": self.height,
                         "fx": spec["fx"], "fy": spec["fy"], "ppx": spec["ppx"], "ppy": spec["ppy"],
                         "distortion_model": "BrownConradyInverse" if any(self.k) else "None",
                         "distortion_coefficients": self.k}
        from rgbd_geometry import deproject_pixels

        columns, rows = np.meshgrid(np.arange(self.width), np.arange(self.height))
        rays = deproject_pixels(self.document, np.stack((columns, rows), -1)).astype(np.float32)
        self.x, self.y = rays[..., 0].copy(), rays[..., 1].copy()

    def project(self, points) -> np.ndarray:
        points = np.asarray(points, float)
        k1, k2, p1, p2, k3 = self.k
        x, y = points[..., 0] / points[..., 2], points[..., 1] / points[..., 2]
        r2 = x*x + y*y
        scale = 1 + r2*(k1 + r2*(k2 + r2*k3))
        x, y = x*scale, y*scale
        return np.stack((x + 2*p1*x*y + p2*(r2 + 2*x*x), y + 2*p2*x*y + p1*(r2 + 2*y*y)), -1) * self.f + self.c

    def window(self, points, margin: int = 3):
        """The pixel rows and columns that hold these points, or None when they are out of view."""
        if points[:, 2].min() < 0.02:
            return slice(0, self.height), slice(0, self.width)
        px = self.project(points)
        low = np.maximum(np.floor(px.min(0)) - margin, 0).astype(int)
        high = np.minimum(np.ceil(px.max(0)) + margin, [self.width, self.height]).astype(int)
        return None if (high - low < 2).any() else (slice(low[1], high[1]), slice(low[0], high[0]))


class DepthCamera:
    """Depth on the colour picture's pixels as visiond sends it (rust/visiond/src/realsense_backend.rs): the SDK moves each
    value to the colour pixel that sees the same place and leaves the value alone, so it stays the depth camera's own z."""

    def __init__(self, spec: dict, colour: Optics, fps: int):
        axis, move = np.array(spec["rotation"][6:]), np.array(spec["translation"])
        self.per_z = cv2.addWeighted(colour.x, axis[0], colour.y, axis[1], axis[2])   # of a colour ray (x, y, 1)
        self.less = float(axis @ move)
        lens = {"schema": "tatbot.camera-intrinsics/1", "width": colour.width, "height": colour.height,
                **{key: spec[key] for key in ("fx", "fy", "ppx", "ppy")}, "distortion_model": spec["model"],
                "distortion_coefficients": [0.0]*5}
        self.calibration = json.dumps(
            {"schema": "tatbot.realsense-native-alignment/1", "transform": "color_from_native_depth",
             "rotation_layout": "column_major", "translation_units": "metres", "aligned_depth_value_axis": "native_depth_z",
             "color": colour.document, "depth": lens, "color_id": 0, "depth_id": 1, "color_fps": fps, "depth_fps": fps,
             "rotation": spec["rotation"], "translation": spec["translation"]}, sort_keys=True, separators=(",", ":"))

    def raw(self, z: np.ndarray, unit_m: float) -> np.ndarray:
        """The colour camera's z in metres (inf: nothing there) as the sensor's whole units (0: no reading)."""
        units = cv2.multiply(z, self.per_z, scale=1/unit_m, dtype=cv2.CV_32F) + np.float32(.5 - self.less/unit_m)
        units[~(units < 65536)] = 0
        return units.astype("<u2")


class Surface:
    """A plane, or a limb: a cylinder along a line through the sheet's middle, which is its highest line. (u, v) are
    lengths along the surface, so the sheet's own metres; the third axis stands out of it."""

    def __init__(self, radius: float | None = None, axis_deg: float = 90.0):
        self.r = radius
        turn = math.radians(axis_deg - 90.0)
        self.turn = np.array([[math.cos(turn), math.sin(turn)], [-math.sin(turn), math.cos(turn)]])  # (across, along)

    def point(self, uv) -> np.ndarray:
        a, b = np.moveaxis(np.asarray(uv, float) @ self.turn.T, -1, 0)
        a, z = (a, 0*a) if self.r is None else (self.r*np.sin(a/self.r), self.r*(np.cos(a/self.r) - 1))
        return np.concatenate((np.stack((a, b), -1) @ self.turn, z[..., None]), -1)

    def normal(self, uv) -> np.ndarray:
        a = (np.asarray(uv, float) @ self.turn.T)[..., 0] / (self.r or math.inf)
        return np.concatenate((np.stack((np.sin(a), 0*a), -1) @ self.turn, np.cos(a)[..., None]), -1)

    def foot(self, points) -> tuple[np.ndarray, np.ndarray]:
        """The nearest place on the surface as (u, v), and the height over it."""
        points = np.asarray(points, float)
        ab, z = points[..., :2] @ self.turn.T, points[..., 2]
        if self.r is None:
            return points[..., :2], z
        height = np.hypot(ab[..., 0], z + self.r) - self.r
        return np.stack((self.r*np.arctan2(ab[..., 0], z + self.r), ab[..., 1]), -1) @ self.turn, height

    def cast(self, surface_from_camera: np.ndarray, x: np.ndarray, y: np.ndarray):
        """Camera z where each ray (x, y, 1) meets the surface (inf: it does not), and a function giving (u, v)."""
        r, o = surface_from_camera[:3, :3].copy(), surface_from_camera[:3, 3].copy()
        r[:2], o[:2] = self.turn @ r[:2], self.turn @ o[:2]
        da, db, dz = (cv2.addWeighted(x, row[0], y, row[1], row[2]) for row in r)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if self.r is None:
                z = np.float32(-o[2]) / dz
            else:
                up = o[2] + self.r
                aa = da*da + dz*dz
                b = cv2.addWeighted(da, o[0], dz, up, 0)
                z = (-b - np.sqrt(b*b - aa*np.float32(o[0]**2 + up**2 - self.r**2))) / aa
            z[~(z > 0)] = np.inf

        def uv(rows=slice(None), columns=slice(None)):
            at = z[rows, columns]
            with np.errstate(invalid="ignore"):
                a, b = at*da[rows, columns] + np.float32(o[0]), at*db[rows, columns] + np.float32(o[1])
                if self.r is not None:
                    a = np.float32(self.r)*np.arctan2(a, at*dz[rows, columns] + np.float32(up))
            t = self.turn
            return cv2.addWeighted(a, t[0, 0], b, t[1, 0], 0), cv2.addWeighted(a, t[0, 1], b, t[1, 1], 0)
        return z, uv


def tag_image(tag: int, cell: int) -> np.ndarray:
    family = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36H11)
    draw = getattr(cv2.aruco, "drawMarker", None) or cv2.aruco.generateImageMarker   # OpenCV 4.6 and 5 name it apart
    return np.where(draw(family, tag, 8*cell) > 127, PAPER, INK).astype(np.uint8)


class Print:
    """A printed board: tags on paper, and its picture at `density` pixels a metre with (0, 0) in the middle."""

    def __init__(self, size, tags: list[dict], ground: int = PAPER, density: float = 8000.0):
        self.size, self.tags, self.density = np.asarray(size, float), tags, density
        fine = max(1, round(16000/density))   # drawn finer, then averaged: a tag's edge lies between pixels where it should
        shape = [int(round(s*density)) for s in self.size[::-1]]
        big = np.full([s*fine for s in shape], ground, np.uint8)
        for tag in tags:
            cell = max(4, int(tag["edge_m"]*density*fine/8))
            mark = tag_image(tag["id"], cell)
            n = len(mark)
            to = self._pixel(self.corners(tag), fine)[:3].astype(np.float32)
            wide = self._pixel(self.corners(tag, 10/8), fine)
            cv2.fillConvexPoly(big, np.round(wide).astype(np.int32), PAPER)
            shift = cv2.getAffineTransform(np.float32([[-.5, -.5], [n - .5, -.5], [n - .5, n - .5]]), to)
            cv2.warpAffine(mark, shift, big.shape[::-1], dst=big, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
        self.picture = cv2.resize(big, shape[::-1], interpolation=cv2.INTER_AREA)

    @staticmethod
    def corners(tag: dict, scale: float = 1.0) -> np.ndarray:
        turn = math.radians(tag.get("turn_deg", 0.0))
        c, s = math.cos(turn), math.sin(turn)
        return SIGNS*(scale*tag["edge_m"]/2) @ np.array([[c, s], [-s, c]]) + tag.get("at_m", (0.0, 0.0))

    def _pixel(self, uv, fine: int = 1) -> np.ndarray:
        """Board metres to picture pixels (whole numbers are pixel centres); the picture's rows run down -v."""
        return (np.asarray(uv)*[1, -1] + self.size/2)*(self.density*fine) - .5

    def outline(self) -> np.ndarray:
        s = np.linspace(-1, 1, 15)
        edge = np.concatenate([np.stack(p, -1) for p in ((s, 0*s + 1), (s, 0*s - 1), (0*s + 1, s), (0*s - 1, s))])
        return edge*self.size/2

    def maps(self, u, v):
        d = self.density
        return (cv2.addWeighted(u, d, u, 0, self.size[0]/2*d - .5), cv2.addWeighted(v, -d, v, 0, self.size[1]/2*d - .5))


def pen_outline(profile, mount_from_tip: np.ndarray, mount_from_camera: np.ndarray, optics: Optics):
    """The pen's depth in one wrist camera's picture (0 where it is not), which never changes: both ride the mount.
    `profile` is the tool datasheet's [z, radius] outline from the mount; its end is put at the tip."""
    t = inverse(mount_from_tip) @ mount_from_camera
    d = [t[i, 0]*optics.x.astype(float) + t[i, 1]*optics.y + t[i, 2] for i in range(3)]
    o, best = t[:3, 3], np.full(optics.x.shape, np.inf)
    z = np.asarray(profile, float)[:, 0] - profile[-1][0]
    for z0, z1, r0, r1 in zip(z, z[1:], [p[1] for p in profile], [p[1] for p in profile][1:], strict=False):
        m = (r1 - r0)/(z1 - z0)            # radius along this cone: r0 + m (z - z0)
        r = r0 + m*(o[2] - z0)
        a, b, c = d[0]**2 + d[1]**2 - (m*d[2])**2, o[0]*d[0] + o[1]*d[1] - m*r*d[2], o[0]**2 + o[1]**2 - r*r
        with np.errstate(invalid="ignore", divide="ignore"):
            root = np.sqrt(b*b - a*c)
            for hit in ((-b - root)/a, (-b + root)/a):
                along = o[2] + hit*d[2]
                best = np.where((hit > 0) & (along >= z0) & (along <= z1) & (hit < best), hit, best)
    return np.where(np.isfinite(best), best, 0).astype(np.float32)


class World:
    """What is really there, and when: the surface with its sheet, the other tags, and every move of the sheet."""

    def __init__(self, scene: dict):
        self.scene, sheet = scene, scene["sheet"]
        self.surface = Surface(sheet["radius_m"], sheet["axis_deg"])
        self.start = pose(sheet["xyz"], sheet["rpy"])
        self.moves: list[dict] = []     # {t0, over_s, from (4x4), by [x, y, z, turn, lean]}, oldest first
        self.covered: set[int] = set()
        self.sheet = self._sheet()
        self.boards = [(pose(t["xyz"], t["rpy"]), Print(t.get("board_m", [2*t["edge_m"]]*2), [{**t, "at_m": (0, 0)}],
                                                        density=4000.0)) for t in scene["tags"]]
        table = scene["table_z_m"]
        self.table_z = (None if self.surface.r is None else sheet["xyz"][2] - 2*self.surface.r - 0.005) if table is None else table

    def _sheet(self) -> Print:
        return Print(self.scene["sheet"]["size_m"], [s for s in self.scene["stickers"] if s["id"] not in self.covered])

    def cover(self, ids, covered: bool) -> None:
        self.covered = self.covered | set(ids) if covered else self.covered - set(ids)
        self.sheet = self._sheet()

    def sheets(self, times) -> np.ndarray:
        """base_link to the sheet at each unix time, (N, 4, 4)."""
        times = np.atleast_1d(np.asarray(times, float))
        out = np.broadcast_to(self.start, (len(times), 4, 4)).copy()
        for move in self.moves:
            on = times >= move["t0"]
            if on.any():
                part = np.clip((times[on] - move["t0"])/move["over_s"], 0, 1) if move["over_s"] > 0 else np.ones(on.sum())
                (turn, lean), start = np.outer(move["by"][3:5], part), np.asarray(move["from"])
                spin, tilt = np.zeros((2, len(part), 3, 3))
                spin[:, 0, 0] = spin[:, 1, 1] = np.cos(turn)
                spin[:, 1, 0], spin[:, 0, 1], spin[:, 2, 2] = np.sin(turn), -np.sin(turn), 1
                tilt[:, 1, 1] = tilt[:, 2, 2] = np.cos(lean)
                tilt[:, 2, 1], tilt[:, 1, 2], tilt[:, 0, 0] = np.sin(lean), -np.sin(lean), 1
                out[on, :3, :3] = tilt @ spin @ start[:3, :3]
                out[on, :3, 3] = start[:3, 3] + part[:, None]*np.asarray(move["by"][:3])
        return out

    def move(self, t0: float, over_s: float, by) -> dict:
        row = {"t0": t0, "over_s": over_s, "from": self.sheets(t0)[0].tolist(), "by": [float(v) for v in by]}
        self.moves.append(row)
        return row

    def look(self, optics: Optics, base_from_camera: np.ndarray, base_from_sheet: np.ndarray, pen=None, shift: bool = True):
        """The grey picture and the depth (metres, inf for none). `shift`: a picture pixel shows what is half a pixel
        further on, because AprilTag counts a pixel's centre as .5 and its corners are the wire's."""
        z, uv = self.surface.cast(inverse(base_from_sheet) @ base_from_camera, optics.x, optics.y)
        grey = np.full(z.shape, SKIN, np.uint8)
        self._print(grey, z, uv, self.sheet, optics, moved(inverse(base_from_camera) @ base_from_sheet,
                                                         self.surface.point(self.sheet.outline())), shift)
        flat = Surface()
        if self.table_z is not None:
            far, _ = flat.cast(pose([0, 0, -self.table_z], [0, 0, 0]) @ base_from_camera, optics.x, optics.y)
            grey[far < z] = TABLE
            np.minimum(z, far, out=z)
        for base_from_board, board in self.boards:
            outline = moved(inverse(base_from_camera) @ base_from_board, flat.point(board.outline()))
            window = optics.window(outline)
            if window is None:
                continue
            near, uv = flat.cast(inverse(base_from_board) @ base_from_camera, optics.x[window], optics.y[window])
            u, v = uv()
            on = (near < z[window]) & (np.abs(u) <= board.size[0]/2) & (np.abs(v) <= board.size[1]/2)
            patch = np.full(near.shape, PAPER, np.uint8)
            self._print(patch, near, uv, board, optics, None, shift)
            np.copyto(grey[window], patch, where=on)
            np.copyto(z[window], near, where=on)
        grey[np.isinf(z)] = TABLE
        if pen is not None:
            on = (pen > 0) & (pen < z)
            np.copyto(z, pen, where=on)
            grey[on] = PEN
        return cv2.GaussianBlur(grey, (3, 3), 0.8), z   # a lens is never sharper; without it AprilTag reads the steps

    @staticmethod
    def _print(grey, z, uv, board: Print, optics: Optics, outline, shift: bool) -> None:
        window = (slice(None), slice(None)) if outline is None else optics.window(outline)
        if window is None:
            return
        u, v = uv(*window)
        ground = int(grey[0, 0])
        mu, mv = board.maps(u, v)
        if shift:
            mu, mv = ((m[:-1, :-1] + m[1:, :-1] + m[:-1, 1:] + m[1:, 1:])*np.float32(.25) for m in (mu, mv))
        out = cv2.remap(board.picture, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=ground)
        grey[window][:out.shape[0], :out.shape[1]] = out

    def tags(self, base_from_sheet: np.ndarray):
        """Every uncovered tag in the base frame: (id, edge, corners (4, 3), samples of its square (N, 3), normals (N, 3))."""
        grid = np.stack(np.meshgrid(*[np.linspace(-1.1, 1.1, 7)]*2), -1).reshape(-1, 2)
        rows = [(tag, self.surface, base_from_sheet) for tag in self.sheet.tags]
        rows += [(board.tags[0], Surface(), at) for at, board in self.boards]
        for tag, surface, at in rows:
            corners = Print.corners(tag)
            inside = corners.mean(0) + grid @ np.stack((corners[1] - corners[0], corners[1] - corners[2]))/2
            yield (tag["id"], tag["edge_m"], moved(at, surface.point(corners)), moved(at, surface.point(inside)),
                   surface.normal(inside) @ at[:3, :3].T)

    def wrist_tags(self, optics: Optics, base_from_camera: np.ndarray, base_from_sheet: np.ndarray, z: np.ndarray,
                   read_from: np.ndarray) -> list[dict]:
        """The tags wholly in view, turned to the camera and behind nothing, with their corners by projection from `read_from`."""
        found, to_camera = [], inverse(base_from_camera)
        for tag, _, corners, samples, normals in self.tags(base_from_sheet):
            view = base_from_camera[:3, 3] - samples
            points = moved(to_camera, samples)
            if points[:, 2].min() < 0.03 or (np.sum(view*normals, 1) < 0.25*np.linalg.norm(view, axis=1)).any():
                continue
            at = np.round(optics.project(points)).astype(int)
            if (at < 0).any() or (at >= [optics.width, optics.height]).any():
                continue
            if (points[:, 2] > z[at[:, 1], at[:, 0]] + 0.002).any():
                continue
            px = optics.project(moved(inverse(read_from), corners))
            if np.linalg.norm(px - np.roll(px, 1, 0), axis=1).min() >= 14:
                found.append({"id": tag, "hamming": 0, "margin": 70.0, "px": np.round(px, 4).tolist()})
        return found


def segments_apart(a0, a1, b0, b1) -> float:
    """The least distance between two segments, by samples along the second: good to a millimetre at arm's length."""
    s = np.linspace(0, 1, 40)[:, None]
    points, along = b0 + s*(b1 - b0), a1 - a0
    t = np.clip((points - a0) @ along/max(along @ along, 1e-12), 0, 1)[:, None]
    return float(np.linalg.norm(points - (a0 + t*along), axis=1).min())


# --- the running stand-in -------------------------------------------------------------------------------------------


class Joints:
    """The arm's joints as they arrive, by their own stamp."""

    def __init__(self, keep: int = 16384):
        self.t, self.q, self.n, self.keep = np.zeros(keep), np.zeros((keep, 7)), 0, keep
        self.new = threading.Condition()

    def add(self, t: float, q) -> None:
        with self.new:
            i = self.n % self.keep
            self.t[i], self.q[i], self.n = t, q, self.n + 1
            self.new.notify_all()

    def at(self, t: float) -> np.ndarray | None:
        """The joints that arrive at `t`, waited for; the last ones once none has come for a while; None before any."""
        with self.new:
            while self.n == 0 or self.t[(self.n - 1) % self.keep] < t:
                if not self.new.wait(0.3) and time.time() > t + 0.3:
                    break
            if self.n == 0:
                return None
            order = np.arange(max(0, self.n - self.keep), self.n) % self.keep
            i = int(np.searchsorted(self.t[order], t))
            if i in (0, len(order)):
                return self.q[order[min(i, len(order) - 1)]].copy()
            a, b = order[i - 1], order[i]
            part = (t - self.t[a])/max(self.t[b] - self.t[a], 1e-9)
            return self.q[a] + part*(self.q[b] - self.q[a])


class Log:
    """The truth, a JSON line for each thing that happened, and the arm's joints as numbers beside it."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file, self.lock = path.open("w", buffering=1), threading.Lock()
        self.joints = path.with_suffix(".joints").open("wb")

    def write(self, event: str, **row) -> None:
        with self.lock:
            self.joints.flush()   # whoever reads the log finds the joints up to its last line
            self.file.write(json.dumps({"event": event, "t": time.time(), **row}, separators=(",", ":")) + "\n")


class Wrist(threading.Thread):
    """One wrist camera: a picture, its aligned depth and its tags, five times a second."""

    def __init__(self, stand: Stand, camera: dict, turn: float):
        super().__init__(daemon=True)
        spec = stand.scene["wrist"]
        self.stand, self.name_, self.role, self.serial = stand, camera["name"], camera["role"], camera["serial"]
        self.period, self.exposure = 1/spec["fps"], spec["exposure_ms"]/1000
        self.phase = turn*self.period
        self.mount_from_camera = stand.hand_eye(camera)
        self.off = pose(spec["eye_off_m"], [0.0, 0.0, 0.0])
        self.pen = None if stand.profile is None else pen_outline(stand.profile, stand.mount_from_tip, self.mount_from_camera,
                                                                  stand.wrist)
        self.silent_until, self.covered = 0.0, False
        self.misdated = (0.0, 0.0, 0.0, 0.0)          # from, the pictures' age then, its growth, until
        turns = (spec["gaps"] or {}).get(camera["role"]) or [1, 0]
        comes = itertools.cycle([k % 2 == 0 for k, count in enumerate(turns) for _ in range(count)])
        self.comes = itertools.islice(comes, round(spec["gaps_from_s"]*spec["fps"]), None)

    def run(self) -> None:
        stand, middle = self.stand, time.time() + self.phase
        while not stand.over.is_set():
            middle = max(middle + self.period, time.time() - self.period)
            q = stand.joints.at(middle + stand.delay)
            if not next(self.comes) or q is None or time.time() < self.silent_until or stand.down.is_set():
                time.sleep(max(0.0, middle - time.time()) + 0.02)
                continue
            began = time.time()
            base_from_mount = stand.arm.pose(MOUNT, q)
            base_from_camera = base_from_mount @ self.mount_from_camera
            sheet = stand.world.sheets(middle)[0]
            grey, z = stand.world.look(stand.wrist, base_from_camera, sheet, self.pen)
            tags = stand.world.wrist_tags(stand.wrist, base_from_camera, sheet, z, base_from_mount @ self.off @ self.mount_from_camera)
            if self.covered:
                grey[:], z[:], tags = INK, np.inf, []
            rendered = time.time()
            place = np.random.default_rng((np.round(base_from_camera[:3, 3]/0.01).astype(int) + 1000).tolist())
            sequence, readers = self.send(middle, grey, z + np.float32(place.normal(0, stand.scene["wrist"]["depth_place_m"])), tags)
            stand.log.write("frame", camera=self.role, sequence=sequence, middle=middle, q=q.tolist(), sheet=sheet[:3].tolist(),
                            base_from_camera=base_from_camera[:3].tolist(), tags=[t["id"] for t in tags], readers=readers,
                            render_ms=round(1e3*(rendered - began), 1), late_ms=round(1e3*(time.time() - middle), 1))

    def send(self, middle: float, grey: np.ndarray, z: np.ndarray, tags: list[dict]) -> tuple[int, int]:
        from frame_set_wire import wrist_set

        server, spec, optics = self.stand.server, self.stand.scene["wrist"], self.stand.wrist
        sequence, end = server.next(self.role), int((middle + self.exposure/2)*1e9)
        chance = np.random.default_rng(sequence)
        rough = chance.normal(0.0, 1.0, (optics.height//80, optics.width//80)).astype(np.float32)
        tags = [{**tag, "px": np.round(tag["px"] + chance.normal(0.0, spec["corner_px"], (4, 2)), 4).tolist()} for tag in tags]
        far = z + np.float32(spec["depth_off_m"] + self.stand.glare + chance.normal(0, spec["depth_picture_m"])) \
            + spec["depth_noise_m"]*cv2.resize(rough, (optics.width, optics.height))
        depth = self.stand.depth.raw(far, DEPTH_UNIT_M)
        while (early := end + int(spec["late_ms"][self.role]*1e6) - time.time_ns()) > 0:
            time.sleep(early*1e-9)
        began, age, growth, until = self.misdated
        dated = end - int((age + growth*(middle - began))*1e9) if middle < until else end
        return sequence, server.send(wrist_set(
            self.name_, cv2.merge((grey, np.full_like(grey, 128))), depth, tags, serial=self.serial, epoch=server.epoch,
            sequence=sequence, end_ns=dated, host_ns=end, exposure_s=self.exposure, intrinsics=optics.document, fps=spec["fps"],
            attributes={"physical_arm": ARM, "device_firmware": "stand-in", "alignment_calibration": self.stand.depth.calibration}))


class Overhead(threading.Thread):
    """The camera above: the sheet's corners as the bridge sends them, and a picture when calibration asks for one."""

    def __init__(self, stand: Stand):
        super().__init__(daemon=True)
        self.stand, self.spec = stand, stand.scene["overhead"]
        self.base_from_camera = pose(self.spec["xyz"], self.spec["rpy"])
        self.random, self.silent_until, self.covered, self.optics = np.random.default_rng(1), 0.0, False, None
        self.struck = -math.inf                        # when its boom was struck: it swings for two seconds
        self.pushed = np.eye(4)                         # from where it says a thing is to where it would have said so before

    def own(self, tag: int, corners: np.ndarray, stands: np.ndarray, view: np.ndarray, near_m: float) -> np.ndarray:
        """How far off this sticker's corners are read, by itself: always, and for as long as the arm stands there."""
        always, lot = np.random.default_rng(tag), np.random.default_rng([tag, *(np.round(stands/0.02).astype(int) + 1000)])
        middle = corners.mean(0)
        lean = np.radians(lot.normal(0, self.spec["lean_deg"], 2))
        across, down = corners[1] - corners[0], corners[3] - corners[0]
        tilt = lean[0]*across/np.linalg.norm(across) + lean[1]*down/np.linalg.norm(down)
        return always.normal(0, self.spec["sticker_m"], 3) + always.normal(0, self.spec["corner_m"], (4, 3)) + np.cross(tilt, corners - middle) \
            + (near_m + lot.normal(0, self.spec["off_m"]))*view/np.linalg.norm(view)

    def corners(self, middle: float) -> tuple[dict[str, list], dict[str, list]]:
        """The stickers the camera sees at that time, in the base frame: turned to it, in its picture, not behind the arm. As
        flat ones, and all of them as ones that follow the skin's bend, which is as good: 0.5 to 1.9 mm off either way in four
        drawings on skin that lay still. On a limb one is mostly read only so."""
        stand, eye, flat, bent = self.stand, self.base_from_camera[:3, 3], {}, {}
        q = stand.joints.at(middle + stand.delay)
        chain = [stand.arm.pose(link, q)[:3, 3] for link in stand.links] if q is not None else []
        radius = self.spec["arm_radius_m"]
        stickers, open_ = {s["id"] for s in stand.scene["stickers"]}, []
        for tag, _, corners, samples, normals in stand.world.tags(stand.world.sheets(middle)[0]):
            view = eye - samples
            px = self.project(corners)
            if (tag not in stickers or tag in self.spec["misses"] or (np.sum(view*normals, 1) < 0.25*np.linalg.norm(view, axis=1)).any()
                    or (px < 5).any() or (px > np.array(self.spec["size"]) - 5).any()):
                continue
            middle_of = samples.mean(0)
            if radius > 0 and any(segments_apart(a, b, eye, middle_of) < radius for a, b in zip(chain, chain[1:], strict=False)):
                continue
            open_.append((tag, corners, middle_of))
        near = dict(self.spec["off_by_arm"]) if len(open_) < len(stickers) else {}
        swing = np.zeros(3)
        if 0 < (since := middle - self.struck) < 9:   # 2026-12-14: 6 mm, and back over 1.8 s, every sticker alike
            swing = math.exp(-since/1.5)*math.cos(math.pi*since)*np.array([-0.0020, -0.0062, -0.0010])
        for tag, corners, middle_of in open_:
            off = self.own(tag, corners, chain[-1] if chain else np.zeros(3), eye - middle_of, near.get(tag, 0.0))
            read = [np.round(moved(self.pushed, corners + swing + self.spec["bias_m"]
                                   + off + self.random.normal(0, self.spec["noise_m"], (4, 3))), 6).tolist() for _ in range(2)]
            bent[str(tag)] = read[1]
            if tag not in self.spec["curved"] and (stand.world.surface.r is None or self.random.random() < (0.2 if tag == min(stickers) else 0.9)):
                flat[str(tag)] = read[0]
        return flat, bent

    def project(self, points) -> np.ndarray:
        at = moved(inverse(self.base_from_camera), points)
        px = at[:, :2]/at[:, 2:]*[self.spec["fx"], self.spec["fy"]] + [self.spec["ppx"], self.spec["ppy"]]
        return np.where(at[:, 2:] > 0.05, px, -1.0)

    def run(self) -> None:
        from std_msgs.msg import String

        publisher = self.stand.node.create_publisher(String, "/tatbot/constellation_overhead", 10)
        middle = time.time()
        while not self.stand.over.wait(max(0.03, middle + 0.03 - time.time())):   # the joints of that moment have arrived
            flat, bent = ({}, {}) if self.covered else self.corners(middle)
            # With no flat one the rig says that it lost the sheet. A scene that has only `curved` ones is sent them all the same.
            seen = bool(flat or (bent and {s["id"] for s in self.stand.scene["stickers"]} <= set(self.spec["curved"])))
            late = self.spec["late_s"]["seen" if seen else "lost"]
            late = float(np.interp(self.random.random(), np.linspace(0, 1, len(late)), late))
            if self.stand.over.wait(max(0.0, middle + late - time.time())):
                break
            if time.time() >= self.silent_until:
                stamp = int(middle*1e9)
                publisher.publish(String(data=json.dumps(
                    {"schema": "tatbot.overhead-corners/1", "stamp_ns": stamp, "capture_ns": stamp, "frame": BASE,
                     "source": "measured" if seen else "lost", "sigma_m": self.spec["sigma_m"], "corners": flat, "curved": bent if seen else {}})))
                self.stand.log.write("overhead", middle=middle, seen=[int(tag) for tag in flat], curved=[int(tag) for tag in bent if seen])
            middle = max(time.time(), middle + 0.2)

    def answer(self, endpoint: str) -> None:
        """Serve calibration's picture request (tatbot_bridge.capture) on a private bus."""
        import zenoh
        from frame_set_wire import depth, frame_metadata, jpeg, pack
        from tatbot_cli import nodes

        if not endpoint.split("/")[-1].startswith("127."):
            raise ValueError(f"--bus {endpoint}: a stand-in answers only on this machine's own loopback bus, never the rig's")
        config = zenoh.Config()
        for key, value in (("mode", "client"), ("connect/endpoints", [endpoint]), ("scouting/multicast/enabled", False)):
            config.insert_json5(key, json.dumps(value))
        owner, = nodes.nodes_with(nodes.load(REPO), "overhead-depth")
        self.optics = Optics(self.spec)
        eye = DepthCamera(self.spec["depth"], self.optics, 30)

        def reply(query) -> None:
            try:
                window = json.loads(query.payload.to_bytes())
                middle = max(int(window["after_ns"]) + 1_000_000, time.time_ns() - 40_000_000)/1e9
                time.sleep(max(0.0, middle - time.time()))
                if time.time() < self.silent_until:
                    raise RuntimeError("the overhead camera is silent")
                grey, z = self.stand.world.look(self.optics, self.base_from_camera, self.stand.world.sheets(middle)[0], shift=False)
                if self.covered:
                    grey[:], z[:] = INK, np.inf
                stamp, (width, height) = int(middle*1e9), self.spec["size"]
                common = {"width": width, "height": height, "unix_ns": stamp, "sequence": stamp // 1_000_000}
                data = cv2.imencode(".jpg", cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
                color = frame_metadata("overhead_depth_color", stream="color", fmt="bgr8", **common,
                                       attributes={"intrinsics": json.dumps(self.optics.document),
                                                   "alignment_calibration": eye.calibration})
                color["calibration_id"] = self.spec["calibration_id"]
                raw = eye.raw(z, 0.001).tobytes()
                ranged = frame_metadata("overhead_depth_depth", stream="depth", fmt="z16", **common, attributes={
                    "intrinsics": json.dumps(self.optics.document), "aligned_to": "overhead_depth_color", "depth_units_m": "0.001",
                    "alignment_calibration": eye.calibration})
                query.reply(query.key_expr, pack(
                    [(color, jpeg(data), data), (ranged, depth(width, height, raw), raw)], sequence=common["sequence"],
                    timestamp_ns=stamp, producer={"node": owner, "pid": os.getpid(), "run_id": "stand-in", "sha": "stand-in"}))
            except Exception as error:   # the asker is told; the stand-in goes on
                query.reply_err(f"stand-in: {error}".encode())

        self.bus = zenoh.open(config)
        self.queryable = self.bus.declare_queryable("tatbot/vision/overhead-depth/capture", reply)


class Stand:
    def __init__(self, args):
        import yaml
        from frame_set_wire import FrameSetServer

        self.scene = merged(SCENE, yaml.safe_load(Path(args.scene).read_text()) if args.scene else {})
        self.delay, self.over, self.down = self.scene["joint_delay_s"], threading.Event(), threading.Event()
        self.world, self.joints, self.log = World(self.scene), Joints(), Log(args.log)
        self.drawn, self.last, self.count, self.waiting = 0.0, None, 0, None
        self.node = self._node()
        urdf = args.log.with_suffix(".urdf")
        urdf.write_text(args.urdf.read_text() if args.urdf else self._description())
        self.arm = Arm(urdf)
        self.links = [f"xarm/link{i}" for i in range(1, 8)] + [MOUNT, TIP]
        self.wrist = Optics(self.scene["wrist"])
        self.depth = DepthCamera(self.scene["wrist"]["depth"], self.wrist, self.scene["wrist"]["fps"])
        self.mount_from_tip = self.arm.across(MOUNT, TIP)
        seen = self.scene["wrist"]["pen"] or args.tool
        self.profile = yaml.safe_load((REPO / "config/tools" / f"{seen}.yaml").read_text())["profile"] if seen else None
        self.calib = args.calib
        self.server = FrameSetServer(args.socket, self.scene["wrist"]["client_ms"]/1000,
                                     lambda why: self.log.write("reader-dropped", why=why))
        self.cameras = {c["role"]: Wrist(self, c, i/2) for i, c in enumerate(wrist_cameras())}
        self.overhead = Overhead(self)
        if args.bus:
            self.overhead.answer(args.bus)
        self.glare = 0.0                                # the wrist cameras read so much farther, m
        self.waiting = []   # moves asked for after so much is drawn; from here the pen is followed too
        self.log.write("scene", scene=self.scene, urdf=urdf.name, tool=args.tool,
                       serials={c.role: c.serial for c in self.cameras.values()},
                       hand_eye={c.role: c.mount_from_camera.tolist() for c in self.cameras.values()})

    def _node(self):
        import rclpy
        from sensor_msgs.msg import JointState

        rclpy.init()
        node = rclpy.create_node("standin_cameras")
        node.create_subscription(JointState, "/joint_states", self._joints, 200)
        return node

    def _description(self) -> str:
        import rclpy
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import String

        got: list[str] = []
        self.node.create_subscription(String, "/robot_description", lambda m: got.append(m.data),
                                      QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        until = time.monotonic() + 30
        while not got and time.monotonic() < until:
            rclpy.spin_once(self.node, timeout_sec=0.2)
        if not got:
            raise SystemExit("no /robot_description in 30 s: give --urdf")
        return got[0]

    def hand_eye(self, camera: dict) -> np.ndarray:
        """Where the camera truly sits on the mount: what the session's calibration file says, so that the session is
        calibrated; the drawing's place when there is no file."""
        file = self.calib / f"wrist-gauge-{ARM}-{camera['role']}.json" if self.calib else None
        if file and file.is_file():
            return np.array(json.loads(file.read_text())["mount_from_camera"], float)
        return self.arm.across(MOUNT, camera["optical_frame"])

    def _joints(self, message) -> None:
        at = {name: i for i, name in enumerate(message.name)}
        if any(j not in at for j in JOINTS):
            return
        q = [message.position[at[j]] for j in JOINTS]
        t = message.header.stamp.sec + message.header.stamp.nanosec*1e-9
        self.joints.add(t, q)
        self.log.joints.write(np.array([t, *q]).tobytes())
        self.count += 1
        if self.count % 4 == 0 and self.waiting is not None:
            self._draw(t - self.delay, q)

    def tip(self, t: float, q) -> tuple[np.ndarray, float]:
        """The pen's place on the sheet as the sheet lies at `t`, and its height over it."""
        at = inverse(self.world.sheets(t)[0]) @ self.arm.pose(TIP, q)
        uv, height = self.world.surface.foot(at[:3, 3])
        return uv, float(height)

    def _draw(self, t: float, q) -> None:
        """How far the pen has drawn on the sheet, for a move asked for part way along a line."""
        uv, height = self.tip(t, q)
        if height <= self.scene["ink_m"]:
            self.drawn += 0 if self.last is None else float(np.linalg.norm(uv - self.last))
            self.last = uv
        else:
            self.last = None
        for order in [o for o in self.waiting if self.drawn >= o["at"]]:
            self.waiting.remove(order)
            self.slide(order["over_s"], order["by"])

    def slide(self, over_s: float, by) -> dict:
        row = self.world.move(time.time(), over_s, by)
        self.log.write("move", move=row, drawn_mm=round(1000*self.drawn, 2))
        return row

    def obey(self, verb: str, given: dict) -> dict:
        """One order, its values as text."""
        number = {k: float(v) for k, v in given.items() if k not in ("camera", "ids")}
        ids = [int(i) for i in given.get("ids", "").split(",") if i]
        cameras = {"both": list(self.cameras), None: []}.get(given.get("camera"), [given.get("camera")])
        self.log.write("told", verb=verb, given=given)
        if verb == "slide":
            by = [number.get(k, 0.0)/1000 for k in ("x_mm", "y_mm", "up_mm")] + [
                math.radians(number.get(k, 0.0)) for k in ("turn_deg", "lean_deg")]
            if number.get("after_drawn_mm"):
                self.waiting.append({"at": self.drawn + number["after_drawn_mm"]/1000, "over_s": number.get("over_s", 0.0), "by": by})
                return {"waiting": True}
            return {"move": self.slide(number.get("over_s", 0.0), by)}
        if verb == "misdate" and cameras:
            now = time.time()
            for role in cameras:
                self.cameras[role].misdated = (now, number["age_s"], number.get("per_s", 0.0), now + number.get("for_s", 1e9))
            return {}
        if verb in ("silence", "speak") and cameras:
            until = 0.0 if verb == "speak" else time.time() + number.get("for_s", 1e9)
            for role in cameras:
                (self.overhead if role == "overhead" else self.cameras[role]).silent_until = until
            return {}
        if verb == "strike":
            self.overhead.struck = time.time()
            return {}
        if verb in ("cover", "uncover") and cameras:
            for role in cameras:
                (self.overhead if role == "overhead" else self.cameras[role]).covered = verb == "cover"
            return {}
        if verb == "push":                              # about the camera, across its picture; `up_mm`: what it sees seems so much higher
            at = self.overhead.base_from_camera
            turn = pose([0, 0, 0], [0.0, math.radians(number.get("turn_deg", 0.0)), 0.0])
            self.overhead.pushed = pose([0, 0, number.get("up_mm", 0.0)/1000], [0, 0, 0]) @ at @ turn @ inverse(at) @ self.overhead.pushed
            return {}
        if verb == "glare":
            self.glare = number["off_mm"]/1000
            return {}
        if verb in ("cover", "uncover") and ids:
            self.world.cover(ids, verb == "cover")
            return {"covered": sorted(self.world.covered)}
        if verb == "aside":                             # one sticker comes off, and is stuck on again so far away
            for tag in self.world.scene["stickers"]:
                if tag["id"] == int(float(given["id"])):
                    tag["at_m"] = [tag["at_m"][0] + number.get("x_mm", 0.0)/1000, tag["at_m"][1] + number.get("y_mm", 0.0)/1000]
            self.world.sheet = self.world._sheet()
            return {}
        if verb == "restart":
            self.down.set()
            self.server.close()
            time.sleep(number.get("down_s", 1.0))
            self.server.open()
            self.down.clear()
            return {"epoch": self.server.epoch}
        if verb == "where":
            now = time.time() - self.delay
            q = self.joints.at(now)
            uv, height = (None, None) if q is None else self.tip(now, q)
            return {"sheet": self.world.sheets(now)[0][:3].tolist(), "moves": len(self.world.moves), "drawn_mm": 1000*self.drawn,
                    "tip_mm": None if q is None else [*(1000*uv).tolist(), 1000*height]}
        raise ValueError(f"{verb} {given}: see --help")

    def listen(self, path: Path) -> None:
        path.unlink(missing_ok=True)
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(path))
        server.listen(4)
        while True:
            client, _ = server.accept()
            with client, client.makefile("rw") as line:
                try:
                    asked = json.loads(line.readline())
                    answer = {"ok": True, **self.obey(asked.pop("verb"), asked)}
                except Exception as error:   # a bad order is the asker's to mend
                    answer = {"ok": False, "why": f"{type(error).__name__}: {error}"}
                line.write(json.dumps(answer) + "\n")

    def run(self, socket_path: Path) -> None:
        import rclpy

        signal.signal(signal.SIGTERM, signal.default_int_handler)
        threading.Thread(target=self.listen, args=(control(socket_path),), daemon=True).start()
        for thread in (*self.cameras.values(), self.overhead):
            thread.start()
        print(f"standin_cameras: serving {socket_path}", flush=True)
        try:
            rclpy.spin(self.node)
        except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
            pass
        finally:
            self.over.set()
            self.log.joints.flush()
            self.server.close()
            control(socket_path).unlink(missing_ok=True)
            os._exit(0)   # daemon threads may be inside OpenCV or the bus


def control(path: Path) -> Path:
    return Path(f"{path}.control")


def registration(scene: dict) -> dict:
    """The arm's place in the overhead camera, as `tatbot ros register` would have adopted it for this scene."""
    overhead = scene["overhead"]
    return {"schema": "tatbot.arm-registration/1", "arm": ARM, "arm_label": ARM, "calibration_id": overhead["calibration_id"],
            "world_from_arm_base": inverse(pose(overhead["xyz"], overhead["rpy"])).tolist()}


def wrist_cameras() -> list[dict]:
    from wrist_cameras import registry

    return sorted((c for c in registry(REPO) if c.get("arm") == ARM), key=lambda c: c["role"])


def tell(path: Path, verb: str, **given) -> dict:
    """Give a running stand-in one order; its answer. RuntimeError when it refuses."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.connect(str(control(path)))
        client.settimeout(30)
        with client.makefile("rw") as line:
            line.write(json.dumps({"verb": verb, **{k: str(v) for k, v in given.items()}}) + "\n")
            line.flush()
            answer = json.loads(line.readline())
    if not answer.pop("ok"):
        raise RuntimeError(answer["why"])
    return answer


# --- the judge ------------------------------------------------------------------------------------------------------


def truth(log: Path) -> tuple[World, Arm, list[dict]]:
    """A stand-in's log: the world with every move in it, the arm it followed, and the rows."""
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    world = World(next(r for r in rows if r["event"] == "scene")["scene"])
    world.moves = [r["move"] for r in rows if r["event"] == "move"]
    return world, Arm(log.with_suffix(".urdf")), rows


def recorded(log: Path, bag: Path | None) -> tuple[np.ndarray, np.ndarray]:
    """The joints by their stamps: the stand-in's own record of them, or a run's bag (its .mcap file)."""
    if bag is None:
        rows = np.fromfile(log.with_suffix(".joints"), float)
        rows = rows[:len(rows)//8*8].reshape(-1, 8)
        return rows[:, 0], rows[:, 1:]
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import JointState

    reader, rows = rosbag2_py.SequentialReader(), []
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    reader.set_filter(rosbag2_py.StorageFilter(topics=["/joint_states"]))
    while reader.has_next():
        message = deserialize_message(reader.read_next()[1], JointState)
        at = {name: i for i, name in enumerate(message.name)}
        if all(j in at for j in JOINTS):
            rows.append([message.header.stamp.sec + message.header.stamp.nanosec*1e-9, *(message.position[at[j]] for j in JOINTS)])
    rows = np.array(rows)
    return rows[:, 0], rows[:, 1:]


def design(program: Path) -> list[tuple[str, np.ndarray]]:
    ops = json.loads(program.read_text())["ops"]
    return [(op["id"], np.array(op["points_m"], float)[:, :2]) for op in ops if op.get("op") == "stroke"]


def resampled(points: np.ndarray, count: int) -> np.ndarray:
    along = np.concatenate(([0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    s = np.linspace(0, along[-1], count)
    return np.stack([np.interp(s, along, points[:, i]) for i in range(2)], -1)


def dense(points: np.ndarray, step: float = 2e-5) -> np.ndarray:
    return resampled(points, max(2, int(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()/step)))


def placed(points: np.ndarray, at) -> np.ndarray:
    c, s = math.cos(at[2]), math.sin(at[2])
    return points @ np.array([[c, s], [-s, c]]) + at[:2]


def fitted(drawn: list[np.ndarray], strokes: list[np.ndarray]) -> list[float]:
    """The one place and turn of the design on the sheet that these lines, in the order they were drawn, lie on best."""
    pairs, strokes = [], list(strokes)
    for line in drawn:
        length = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
        while strokes:
            stroke = strokes.pop(0)
            want = np.linalg.norm(np.diff(stroke, axis=0), axis=1).sum()
            if abs(want - length) < max(0.001, 0.1*want):
                pairs.append([resampled(points, 100) for points in (stroke, line)])
                break
    if not pairs:
        raise SystemExit("no whole line was drawn before the sheet moved: say with --placing where the design belongs")
    a, b = (np.concatenate(side) for side in zip(*pairs, strict=True))
    a0, b0 = a - a.mean(0), b - b.mean(0)
    at = np.array([0, 0, math.atan2(np.sum(a0[:, 0]*b0[:, 1] - a0[:, 1]*b0[:, 0]), np.sum(a0*b0))])
    at[:2] = b.mean(0) - placed(a.mean(0)[None], at)[0]
    return at.tolist()


def judge(log: Path, *, program: Path | None = None, bag: Path | None = None, placing=None) -> dict:
    """Where on the true sheet each line landed and how high over the true surface the pen ran, from the joints alone.

    `placing` is where the design's own (0, 0) and x axis belong on the sheet: (x, y) metres and a turn in radians. Without one,
    the design is laid where the whole lines drawn before the sheet's first move lie best, taken in the program's order: `placing`
    in the answer says where that is, and later lines are measured against it. A line's height is negative where
    the pen presses in; its `op` is the stroke it lies nearest."""
    world, arm, _ = truth(log)
    t, q = recorded(log, bag)
    true = t - world.scene["joint_delay_s"]      # when the arm really was there
    tips, sheets = arm.pose(TIP, q)[:, :3, 3], world.sheets(true)
    uv, height = world.surface.foot(np.einsum("nji,nj->ni", sheets[:, :3, :3], tips - sheets[:, :3, 3]))
    on = height <= world.scene["ink_m"]
    # A line ends where the pen lifts, and where the sheet jumps from under it: what follows is its own mark.
    piece = np.where(on, 1 + np.searchsorted([m["t0"] for m in world.moves if m["over_s"] < 0.5], true), 0)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], piece, [0]))))
    lines, touches = [], 0
    for a, b in zip(edges, edges[1:], strict=False):
        if not piece[a]:
            continue
        length = float(np.linalg.norm(np.diff(uv[a:b], axis=0), axis=1).sum())
        if length < 0.0005:
            touches += 1
            continue
        lines.append({"a": a, "b": b, "length_mm": 1000*length})
    out = {"touches": touches, "moves": len(world.moves), "lines": []}
    strokes = design(program) if program else []
    if strokes and lines:
        first = world.moves[0]["t0"] if world.moves else math.inf
        at = list(placing) if placing is not None else fitted(
            [uv[r["a"]:r["b"]] for r in lines if true[r["b"] - 1] < first], [points for _, points in strokes])
        cloud = [placed(dense(points), at) for _, points in strokes]
        out["placing"] = {"x_mm": 1000*at[0], "y_mm": 1000*at[1], "turn_deg": math.degrees(at[2]), "fitted": placing is None}
    from scipy.spatial import cKDTree

    trees = [cKDTree(points) for points in cloud] if strokes and lines else []
    drawn_of = [np.zeros(len(points), bool) for points in cloud] if trees else []
    for r in lines:
        track, h = uv[r["a"]:r["b"]], height[r["a"]:r["b"]]
        row = {"from_s": float(true[r["a"]]), "to_s": float(true[r["b"] - 1]), "length_mm": r["length_mm"],
               "start_mm": (1000*track[0]).tolist(), "end_mm": (1000*track[-1]).tolist(),
               "height_mm": {"min": 1000*float(h.min()), "median": 1000*float(np.median(h)), "p95": 1000*float(np.quantile(h, .95))},
               "after_move": sum(m["t0"] < true[r["a"]] for m in world.moves)}
        if trees:
            misses = [tree.query(track)[0] for tree in trees]
            k = int(np.argmin([m.mean() for m in misses]))
            for i in trees[k].query_ball_point(track, 0.001):
                drawn_of[k][i] = True
            row |= {"op": strokes[k][0], "off_mm": {"median": 1000*float(np.median(misses[k])),
                                                    "p95": 1000*float(np.quantile(misses[k], .95)), "max": 1000*float(misses[k].max())}}
        out["lines"].append(row)
    if trees:
        out["drawn_share"] = {op: float(d.mean()) for (op, _), d in zip(strokes, drawn_of, strict=True)}
    return out


def told(result: dict) -> str:
    text = [f"{len(result['lines'])} lines, {result['touches']} touches, {result['moves']} moves of the sheet"]
    if "placing" in result:
        p = result["placing"]
        text.append(f"design at x {p['x_mm']:.2f} y {p['y_mm']:.2f} mm, turned {p['turn_deg']:.2f} deg on the true sheet"
                    f" ({'fitted to the lines before the first move' if p['fitted'] else 'given'})")
    for r in result["lines"]:
        off, h = r.get("off_mm"), r["height_mm"]
        text.append(f"{r.get('op', '-'):>8} {r['length_mm']:7.1f} mm" + (f"  off {off['median']:.3f} p95 {off['p95']:.3f} max {off['max']:.3f}"
                    if off else "") + f"  height {h['min']:+.3f} {h['median']:+.3f} {h['p95']:+.3f}"
                    f"  from ({r['start_mm'][0]:.1f}, {r['start_mm'][1]:.1f}) to ({r['end_mm'][0]:.1f}, {r['end_mm'][1]:.1f})"
                    + (f"  after move {r['after_move']}" if r["after_move"] else ""))
    text += [f"{op:>8} only {100*share:.0f}% drawn" for op, share in result.get("drawn_share", {}).items() if share < 0.98]
    return "\n".join(text)


# --- the self-check -------------------------------------------------------------------------------------------------


def check(path: Path, log: Path, sets: int) -> dict:
    """Read the socket as a stranger: the repository's reader, its ray model and OpenCV. Solve the flat sheet from each
    set's tags with the hand-eye and the late joints, and compare with the truth in the log. Also finds the tags in the
    picture itself, measures the sheet in the depth (`depth_mm`; `depth_unturned_mm` for a reader that takes its values for the
    colour camera's), and counts the frames that came before their own stamps (`early`)."""
    from rgbd_geometry import camera_rays, color_depth_m, deproject_pixels, paired_alignment
    from visiond_wire import UnixWireReader, decode_frame_set

    reader = UnixWireReader(path)
    got = [(*reader.receive_raw(), time.time_ns()) for _ in range(sets)]
    reader.close()
    time.sleep(1.0)
    world, arm, rows = truth(log)
    t, q = recorded(log, None)
    head = next(r for r in rows if r["event"] == "scene")
    roles, eyes = {s: r for r, s in head["serials"].items()}, {r: np.array(m) for r, m in head["hand_eye"].items()}
    stickers = {s["id"]: s for s in world.scene["stickers"]}
    out = {"sets": 0, "unread": 0, "early": 0, "off_mm": [], "speed_mm_s": [], "picture_px": [], "depth_mm": [],
           "depth_unturned_mm": [], "late_ms": []}
    family = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36H11)
    for header, payloads, came in got:
        meta = header["frames"][0]["metadata"]
        for frame in header["frames"]:
            stamps = frame["metadata"]["timestamps"]
            out["early"] += not stamps["normalized_unix_ns"] <= stamps["host_unix_ns"] <= came
            out["late_ms"].append(1e-6*(came - stamps["normalized_unix_ns"]))
        attributes, intrinsics = meta["attributes"], json.loads(meta["attributes"]["intrinsics"])
        tags = {row["id"]: np.array(row["px"]) for row in json.loads(attributes["tags"]) if row["id"] in stickers}
        middle = meta["timestamps"]["normalized_unix_ns"]*1e-9 - float(attributes["actual_exposure_us"])*5e-7
        if len(tags) < 2:   # one small flat tag has two answers
            out["unread"] += 1
            continue
        late = middle + world.scene["joint_delay_s"]
        base_from_camera = arm.pose(MOUNT, [np.interp(late, t, q[:, i]) for i in range(7)]) @ eyes[roles[attributes["device_serial"]]]
        model = np.concatenate([world.surface.point(Print.corners(stickers[i])) for i in tags])
        rays = deproject_pixels(intrinsics, np.concatenate(list(tags.values())))
        ok, turn, move = cv2.solvePnP(model, rays[:, :2].copy(), np.eye(3), None, flags=cv2.SOLVEPNP_SQPNP)
        ok, turn, move = cv2.solvePnP(model, rays[:, :2].copy(), np.eye(3), None, turn, move, True, cv2.SOLVEPNP_ITERATIVE)
        camera_from_sheet = np.eye(4)
        camera_from_sheet[:3, :3], camera_from_sheet[:3, 3] = cv2.Rodrigues(turn)[0], move[:, 0]
        solved, true = base_from_camera @ camera_from_sheet, world.sheets([middle, middle + .01])
        out["sets"] += 1
        out["off_mm"].append(1000*float(np.linalg.norm(moved(solved, model) - moved(true[0], model), axis=1).max()))
        seen = decode_frame_set(header, payloads)["frames"]
        grey = cv2.cvtColor(next(f["image"] for f in seen.values() if "image" in f), cv2.COLOR_BGR2GRAY)
        unturned = next(f["depth"] for f in seen.values() if "depth" in f)*DEPTH_UNIT_M
        alignment = paired_alignment(attributes, header["frames"][1]["metadata"]["attributes"], intrinsics)
        depth = color_depth_m(unturned, camera_rays(attributes["intrinsics"]), alignment, intrinsics)
        near = moved(inverse(base_from_camera) @ true[0], world.surface.point(np.array([Print.corners(stickers[i]).mean(0) for i in tags])))
        at = np.round(Optics(world.scene["wrist"]).project(near)).astype(int)
        for key, picture in (("depth_mm", depth), ("depth_unturned_mm", unturned)):
            points = deproject_pixels(intrinsics, at)*picture[at[:, 1], at[:, 0], None]
            out[key] += np.abs(1000*world.surface.foot(moved(inverse(true[0]) @ base_from_camera, points))[1]).tolist()
        params = getattr(cv2.aruco, "DetectorParameters_create", cv2.aruco.DetectorParameters)()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        found = (cv2.aruco.ArucoDetector(family, params).detectMarkers(grey) if hasattr(cv2.aruco, "ArucoDetector")
                 else cv2.aruco.detectMarkers(grey, family, parameters=params))
        for corners, tag in zip(found[0], [] if found[1] is None else found[1].ravel(), strict=True):
            if int(tag) in tags:   # OpenCV counts a pixel's centre as whole, AprilTag as .5
                out["picture_px"] += np.linalg.norm(corners[0] + .5 - tags[int(tag)], axis=1).tolist()
        tip = arm.pose(TIP, np.array([[np.interp(late + d, t, q[:, i]) for i in range(7)] for d in (0, .01)]))[:, :3, 3]
        out["speed_mm_s"].append(1e5*float(np.linalg.norm(tip[1] - tip[0])))
    summary = {"sets": out["sets"], "under_two_tags": out["unread"], "early": out["early"]}
    for key in ("off_mm", "speed_mm_s", "picture_px", "depth_mm", "depth_unturned_mm", "late_ms"):
        if out[key]:
            summary[key] = {"median": round(float(np.median(out[key])), 4), "p95": round(float(np.quantile(out[key], .95)), 4),
                            "max": round(float(np.max(out[key])), 4), "n": len(out[key])}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    verbs = parser.add_subparsers(dest="verb", required=True)
    serve = verbs.add_parser("serve", help="be the cameras until told to end")
    serve.add_argument("--socket", type=Path, required=True, help="where visiond's socket would be; <socket>.control takes orders")
    serve.add_argument("--log", type=Path, required=True, help="the truth, as it happens; .joints and .urdf go beside it")
    serve.add_argument("--scene", type=Path, help="YAML or JSON over the scene in this file (SCENE)")
    serve.add_argument("--urdf", type=Path, help="the arm's description; else /robot_description")
    serve.add_argument("--calib", type=Path, help="the folder of wrist-gauge-xarm-<role>.json; without a file, the drawing's camera places")
    serve.add_argument("--tool", help="the fitted tool's datasheet, whose outline the wrist cameras see")
    serve.add_argument("--bus", help="a private loopback bus on which to answer calibration's overhead picture request")
    order = verbs.add_parser("tell", help="give a running stand-in an order")
    order.add_argument("socket", type=Path)
    order.add_argument("order")
    order.add_argument("given", nargs="*", metavar="name=value")
    look = verbs.add_parser("check", help="read the socket and solve the sheet")
    look.add_argument("socket", type=Path)
    look.add_argument("--log", type=Path, required=True)
    look.add_argument("--sets", type=int, default=50)
    say = verbs.add_parser("judge", help="where the lines landed on the true sheet")
    say.add_argument("log", type=Path)
    say.add_argument("--program", type=Path)
    say.add_argument("--bag", type=Path, help="take the joints from a run's bag (.mcap) instead of the stand-in's record")
    say.add_argument("--placing", help="x_mm,y_mm,turn_deg: where the design belongs on the sheet")
    say.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.verb == "serve":
        cv2.setNumThreads(1)
        Stand(args).run(args.socket)
    elif args.verb == "tell":
        print(json.dumps(tell(args.socket, args.order, **dict(g.split("=", 1) for g in args.given))))
    elif args.verb == "check":
        print(json.dumps(check(args.socket, args.log, args.sets)))
    else:
        placing = None
        if args.placing:
            x, y, turn = (float(v) for v in args.placing.split(","))
            placing = (x/1000, y/1000, math.radians(turn))
        result = judge(args.log, program=args.program, bag=args.bag, placing=placing)
        print(json.dumps(result) if args.json else told(result))


if __name__ == "__main__":
    main()
