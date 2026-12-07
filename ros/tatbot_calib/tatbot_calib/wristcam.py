"""The wrist camera against the tip the arm commands, measured on the palette (ros/README.md section 7).

The wrist gauge reads the skin's height under the tip from the wrist D405: the skin it sees, against where the tip
stands in that camera's view (calib/wrist-gauge-<arm>-<role>.json `tip_cam_m`). That point was a fit made with another
cartridge and relabelled (2026-10-07), and the robot model's camera mount puts the old fit's tip 4, 5 and 11 mm
from where the fit had it (2026-10-13), so neither can be trusted for the fitted cartridge.

This measures the camera's mount instead. The station touch places the probe ball in the frame the arm commands
(its height by the palette camera, `calib height`), and the palette tag stands at a fixed CAD offset from the
ball, turned by the overhead fix's yaw. The arm holds the tool over the palette at several poses, upright and tilted;
at each the wrist camera's colour stream sees the palette tag. One least-squares fit over every hold's tag corners then
solves the camera's mount on the tool mount and the tag's pose in the base together, from the touch's: on the xArm
rig the overhead's yaw and the CAD offset put the tag 2-3 mm and 1.2 deg off, which the holds read as a mount that
moved with joint 7 (2026-11-09). What the tag is free to take the mount gives up across the camera's view (seen.py: the
fit's tcp stood 1.7 mm off its pen and a 3RL's ink 4.5-5 mm off its markers, 2026-11-11). When the colour frames resolve
the pen end consistently in both halves, its pixel pins the fitted mount. Readable depth also pins its distance.
Adopting a pen gauge requires both readings. A wide ring uses the fitted mount directly. Leaving each hold out once
gives the spread. The gauge's tip in the camera follows from the mount and the fitted tool's tcp. The wrist gauge
compares measured heights over the probe body's top with the arm's heights. A gauge with depth_seen_m keeps its tip.
For other gauges, an accepted correction moves the tip along its camera ray when adoption is requested.

The holds are poses clear of what way_check refuses, whose camera sees the whole tag (HandEye.candidates).
Every hold is a probe-guarded Touch through Calibration.go_to, kept clear of the station's parts: one joint move
(MODE_VIEW) where that keeps the tool off the station and the stylus, else the station's way (MODE_MOVE), the
nearest of the holds still wanted first (reach.nearest_first). The run writes holds.jsonl, frames/, candidate.json
and report.md; --adopt installs the gauge file (the old one kept beside it as .replaced-<utc>): the best fit the holds
give, its spread (how far leaving one hold out moves the tip in the camera) recorded as its uncertainty. The mounts
are as rigid as they can be (2026-11-09), so a wider spread is the camera's, not a reason to keep none.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np

from tatbot_calib import halo, program, reach, seen, station
from tatbot_calib.tool import ToolRefusedError, fitted_tool

HOLDS_WANTED = 24             # the fit's holds: the xArm's printed bracket moves the camera ~1 mm with the arm's turn,
                              # which more holds average (2026-11-09: 1.1-1.7 mm leave-one-out over 10 of 15)
TRIES = 4 * HOLDS_WANTED      # candidates tried at most: a refused way costs a check, a hold that sees nothing a move
FRAMES = 5
SETTLE_S = 1.0
MIN_HOLDS = 4
OUTLIER_PX = 3.0              # a hold the fit misses by more than this (rms over its corners) is left out
CONE_BACK_M = 0.0043          # the gauge segments the pen from its cone end this far up its axis from the tip
HEIGHTS_M = (0.05, 0.08, 0.11)        # the tcp over the palette tag's plane
OFFSETS_M = (0.0, 0.025, 0.05)        # the tcp off the tag's centre, across, at AZIMUTHS about it
AZIMUTHS = 8
# Candidate headings over the palette tag (originally chosen on 2026-10-19 for an earlier arm whose IK stopped at
# -105..+30); holds_at() and the way checks cut what the arm's joint limits and the overhead camera's post block.
HEADINGS_DEG = (-90, -75, -60, -45, -30, -15, 0, 15, 30)
# (tilt, its axis from the heading), deg: upright holds all turn about the vertical, so they cannot tell the camera's
# place along the pen from the tag's height; tilted ones can.
TILTS_DEG = ((0, 0), (15, 0), (15, 90), (15, 180), (15, 270))
IMAGE_MARGIN_PX = 60          # over the robot model's mount's error: its tag corners stood 21-38 px off (2026-10-19)
# What hides the tag: a dark thing on its white border (one cell round its eight-cell black square) joins the black
# square and the detector finds no outline (2026-10-19: the e-stop's red cap at 5 holds, the needle at 2).
BORDER = 10 / 8
CAP_RADIUS_M = 0.022          # the e-stop's red cap, on the top of its keep-out (tatbot_motion.station.parts)
CAP_PX = 10                   # the cap's image this far off the tag's border
PEN_M = 0.10                  # the pen, up its axis from the tip
PEN_PX = 30                   # its axis this far off the tag's border
MAX_VIEW_DEG = 45             # the tag's normal from the way to it: holds that saw it stood 25-44 deg off (2026-10-19)
# Each hold's joints, IK from rest, stand this far inside their guarded limits (where the IK stops them, ready.MARGIN_RAD
# / 2 in): the swap's pass took 9 of its 24 holds with joint 7 at its guarded 1.4502 rad, the last of them too, and the
# retreat's lift from there was refused every time (2026-11-20).
HOLD_MARGIN_RAD = 0.15


def limit_room(kin, q) -> float:
    """How far joints q stand inside their guarded limits (rad): the least over the revolute joints."""
    from tatbot_session import ready

    r, q, guard = kin.revolute, np.asarray(q, float), ready.MARGIN_RAD / 2.0
    lower, upper = np.asarray(kin.lower, float)[r] + guard, np.asarray(kin.upper, float)[r] - guard
    return float(np.min(np.minimum(q[r] - lower, upper - q[r])))


def _pose(r: np.ndarray, t) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = r, np.asarray(t, float)
    return out


def mean_pose(poses: list[np.ndarray]) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return _pose(Rotation.from_matrix([p[:3, :3] for p in poses]).mean().as_matrix(),
                 np.mean([p[:3, 3] for p in poses], axis=0))


def solve_mount(holds: list[dict], base_from_tag: np.ndarray) -> list[np.ndarray]:
    """mount <- camera from each hold (base <- mount, camera <- tag)."""
    return [np.linalg.inv(h["base_from_mount"]) @ base_from_tag @ np.linalg.inv(h["camera_from_tag"]) for h in holds]


def fit_mount(holds: list[dict], base_from_tag: np.ndarray, model, k, dist,
              seed: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """mount <- camera and base <- tag by least squares over every hold's tag corners in the image (a hold's PnP depth,
    ~1-2 mm at 20-25 cm, no longer averages in as a pose), from `seed` and the touch's `base_from_tag`: the camera and
    the tag that project its corners where each hold saw them. (The mount, the residual's median px, each hold's rms
    px, the tag.)"""
    import cv2
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    corners = np.c_[model, np.ones(len(model))].T

    def pose(x):
        return _pose(Rotation.from_rotvec(x[:3]).as_matrix(), x[3:])

    def residuals(x):
        out = []
        tag_pts = (pose(x[6:]) @ corners).T
        camera_from_mount = np.linalg.inv(pose(x[:6]))  # arm-model: not joints; six pose parameters
        for h in holds:
            pts = (camera_from_mount @ np.linalg.inv(h["base_from_mount"]) @ tag_pts.T).T[:, :3]
            uv, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), k, dist)
            out.append(uv.reshape(-1, 2) - np.asarray(h["pixels"], float))
        return np.concatenate(out).ravel()

    def vector(m):
        return np.r_[Rotation.from_matrix(m[:3, :3]).as_rotvec(), m[:3, 3]]

    result = least_squares(residuals, np.r_[vector(seed), vector(base_from_tag)], loss="soft_l1", f_scale=1.0)
    per_hold = np.sqrt(np.mean(result.fun.reshape(len(holds), -1) ** 2, axis=1))
    return pose(result.x[:6]), float(np.median(np.abs(result.fun))), per_hold, pose(result.x[6:])  # arm-model: not joints


def gauge_record(mount_from_camera: np.ndarray, tip_mount, arm: str, tool: str, wide: dict | None = None) -> dict:
    """The wrist gauge's file from the camera's mount and the tcp: the tip, the pen's axis (toward the skin) and its
    cone end in the camera's frame. `wide`: a wide end's `end_radius_m` and `body_radius_m` (wide_end), by which the
    gauge finds its wall and keeps its body out of the skin (tatbot_session.gauge)."""
    camera_from_mount = np.linalg.inv(mount_from_camera)
    tip = camera_from_mount[:3, :3] @ np.asarray(tip_mount, float) + camera_from_mount[:3, 3]
    axis = camera_from_mount[:3, :3] @ np.array([0.0, 0.0, 1.0])   # the tool's +z, from the mount toward its tip
    return {"tip_cam_m": tip.tolist(), "offset_m": 0.0, "cone_end_cam_m": (tip - CONE_BACK_M * axis).tolist(),
            "axis_cam": axis.tolist(), "tip_length_m": CONE_BACK_M, "normal_cam": (-axis).tolist(),
            # what lets the tip follow a later tip adoption with no new holds (scripts/lib/gauge_derive.py)
            "mount_from_camera": np.asarray(mount_from_camera, float).tolist(),
            "tip_mount_m": np.asarray(tip_mount, float).tolist(),
            "arm": arm, "tool": tool, "measured_with": tool, "source": "wrist hand-eye on the palette tag (tatbot ros calib wristcam)",
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **(wide or {})}


def wide_end(halo_tip) -> dict:
    """What a gauge keeps of a wide end (a ring around a hole the ball could enter: Halo.hole_takes_ball): its ring's
    radius and its body's widest, from the datasheet. {} for a pen's tip."""
    if not halo_tip.hole_takes_ball:
        return {}
    return {"end_radius_m": float(halo_tip.wall_radius_m), "body_radius_m": float(halo_tip.widest_m(halo.ENVELOPE_CHECKED_M))}


def gauge_mount(gauge: dict, cad: np.ndarray, tip_mount) -> np.ndarray:
    """mount <- camera with the tip and the pen's axis where the gauge has them in the camera (gauge_record's inverse),
    turned about the pen by the recorded hand-eye, or by `cad` for gauges predating that record."""
    camera_from_mount = np.linalg.inv(gauge.get("mount_from_camera", cad))
    have, want = camera_from_mount[:3, 2], np.asarray(gauge["axis_cam"], float) / np.linalg.norm(gauge["axis_cam"])
    axis = np.cross(have, want)
    r = halo.axis_rotation(axis / max(np.linalg.norm(axis), 1e-12), math.atan2(np.linalg.norm(axis), have @ want)) \
        @ camera_from_mount[:3, :3]
    return np.linalg.inv(_pose(r, np.asarray(gauge["tip_cam_m"], float) - r @ np.asarray(tip_mount, float)))


def spread(poses: list[np.ndarray]) -> list[int]:
    """The poses' order, each next the farthest from those before it: its position (m) plus 0.05 m for each radian the
    tool turns between them. Rounded to 0.1 mm, ties go to the earlier pose on every node."""
    if not poses:
        return []
    xyz, rot = np.array([p[:3, 3] for p in poses]), np.array([p[:3, :3] for p in poses])

    def far(i):
        turn = np.arccos(np.clip((np.einsum("nij,ij->n", rot, rot[i]) - 1.0) / 2.0, -1.0, 1.0))
        return np.linalg.norm(xyz - xyz[i], axis=1) + 0.05 * turn

    order, near = [0], far(0)
    while len(order) < len(poses):
        near[order] = -1.0
        order.append(int(np.argmax(np.round(near, 4))))
        near = np.minimum(near, far(order[-1]))
    return order


class HandEye:
    """One run's holds over the palette."""

    def __init__(self, cal: program.Calibration, base_from_tag: np.ndarray, camera, detector, model, frame: str,
                 gauge: dict | None = None):
        self.frames, self.shots = [], []   # every hold's first colour and depth frame, the tag seen or not: the
                                           # pen's end is read in them (seen.tip, seen.depth)
        self.cal, self.base_from_tag, self.camera, self.detector, self.model = cal, base_from_tag, camera, detector, model
        self.frame, self.kin, self.gauge = frame, cal.kin, gauge
        self.holds: list[dict] = []

    def cad_mount(self, q=None) -> np.ndarray:
        q = np.zeros(self.kin.n) if q is None else np.asarray(q, float)   # the camera rides the wrist, the mount the tool
        return np.linalg.inv(self.kin.frame(q, f"{self.cal.arm}/tool_mount")) @ self.kin.frame(q, self.frame)

    def image(self, pts) -> np.ndarray | None:
        """Points in the camera's frame in its image (px), None when one stands within 20 mm of its plane."""
        import cv2

        pts = np.atleast_2d(np.asarray(pts, float))
        if np.any(pts[:, 2] < 0.02):
            return None
        return cv2.projectPoints(pts, np.zeros(3), np.zeros(3), self.camera.k, self.camera.dist)[0].reshape(-1, 2)

    def unseen(self, camera_from_base: np.ndarray, pen_px, cap) -> str | None:
        """Why the camera would not see the whole palette tag, or None (IMAGE_MARGIN_PX, MAX_VIEW_DEG, its white border
        PEN_PX off the pen's points pen_px in the image and CAP_PX off the e-stop's cap about `cap` in the base)."""
        import cv2

        tag = (camera_from_base @ self.base_from_tag @ np.c_[np.r_[self.model, self.model * BORDER], np.ones(8)].T).T
        uv, outline, (w, h) = self.image(tag[:4, :3]), self.image(tag[4:, :3]), self.camera.size
        if uv is None or outline is None or min(uv.min(), w - uv[:, 0].max(), h - uv[:, 1].max()) < IMAGE_MARGIN_PX:
            return "the image's edge"
        normal, centre = camera_from_base[:3, :3] @ self.base_from_tag[:3, 2], tag[:4, :3].mean(axis=0)
        if math.degrees(math.acos(min(1.0, abs(normal @ centre) / np.linalg.norm(centre)))) > MAX_VIEW_DEG:
            return "too steep"
        outline = outline.astype(np.float32).reshape(-1, 1, 2)

        def off(point) -> float:   # px from the border's outline, negative inside it
            return -cv2.pointPolygonTest(outline, (float(point[0]), float(point[1])), True)

        if pen_px is not None and min(off(p) for p in pen_px) < PEN_PX:
            return "the pen"
        cap = None if cap is None else camera_from_base[:3, :3] @ cap + camera_from_base[:3, 3]
        cap_px = None if cap is None else self.image(cap)
        if cap_px is not None and off(cap_px[0]) - self.camera.k[0, 0] * CAP_RADIUS_M / cap[2] < CAP_PX:
            return "the e-stop's cap"
        return None

    def candidates(self, wanted: int | None = None) -> list[np.ndarray]:
        """Tcp poses over the palette tag (HEIGHTS_M, OFFSETS_M, AZIMUTHS, HEADINGS_DEG, TILTS_DEG) where the arm, IK from
        rest, stands HOLD_MARGIN_RAD inside its guarded joint limits, clear of what way_check refuses (rows_check),
        and its camera sees the whole tag through the
        installed gauge's mount, else the robot model's (unseen); most varied first (spread). The ways between are
        run()'s. `wanted`: that many at most, the poses that see the tag taken most varied first and checked until
        enough pass (calib swap's pass: checking the whole grid took 23 s of a wristcam run, 2026-11-18)."""
        q0 = np.zeros(self.kin.n)
        tcp_from_mount = np.linalg.inv(self.kin.fk(q0)) @ self.kin.frame(q0, f"{self.cal.arm}/tool_mount")
        tip_mount = np.linalg.inv(tcp_from_mount)[:3, 3]
        mount_from_camera = gauge_mount(self.gauge, self.cad_mount(), tip_mount) if self.gauge else self.cad_mount()
        camera_from_mount = np.linalg.inv(mount_from_camera)
        pen = self.image((camera_from_mount @ np.append(tip_mount, 1.0))[:3]
                         - np.linspace(0.0, PEN_M, 21)[:, None] * camera_from_mount[:3, 2])
        cap = next((centre + radius * self.cal.station_now()[:3, 2] for name, centre, radius, _ in self.cal.zones()
                    if name == "palette_estop"), None)
        centre, viewing = self.base_from_tag[:3, 3], []
        for h in HEIGHTS_M:
            for r in OFFSETS_M:
                for k in range(AZIMUTHS if r else 1):
                    a = 2 * math.pi * k / AZIMUTHS
                    xyz = centre + [r * math.cos(a), r * math.sin(a), h]
                    for heading in HEADINGS_DEG:
                        for tilt, about in TILTS_DEG:
                            pose = halo.tool_pose(xyz, math.radians(heading), math.radians(tilt),
                                                  math.radians(heading + about))
                            if not self.unseen(np.linalg.inv(pose @ tcp_from_mount @ mount_from_camera), pen, cap):
                                viewing.append(pose)
        found = []
        for i in spread(viewing) if wanted else range(len(viewing)):
            if self.holds_at(viewing[i]):
                found.append(viewing[i])
            if len(found) == wanted:
                break
        return found if wanted else [found[i] for i in spread(found)]

    def holds_at(self, pose: np.ndarray) -> bool:
        """Whether the arm, IK from rest, holds `pose` HOLD_MARGIN_RAD inside its guarded joint limits and clear of
        what way_check refuses (rows_check)."""
        from tatbot_session import ready

        try:
            q = ready.solve_ik_seeded(self.kin, pose, reach.rest(self.kin))
            if limit_room(self.kin, q) < HOLD_MARGIN_RAD:
                return False
            self.cal.rows_check("candidate", [q, q])
        except (ValueError, RuntimeError):
            return False
        return True

    def grab(self, label: str, q) -> dict | None:
        import cv2

        colors, _ = self.camera.grab_both(FRAMES, fresh=True)
        out = self.cal.run.dir / "frames"
        out.mkdir(exist_ok=True)
        cv2.imwrite(str(out / f"{len(self.holds):02d}-{label}.jpg"), colors[0], [cv2.IMWRITE_JPEG_QUALITY, 92])
        self.frames.append(colors[0])
        if self.camera.raw_depth:
            self.shots.append((self.camera.raw_depth[0], self.camera.depth_metadata))
        corners = []
        for i, image in enumerate(colors):
            found = [d for d in self.detector.detect("wrist", image, time.time_ns() + i) if int(d.tag_id) == 0]
            if found:
                corners.append(np.asarray(found[0].corners_px, float).reshape(4, 2))
        if len(corners) < FRAMES // 2 + 1:
            return None
        pixels = np.median(corners, axis=0)
        ok, rvec, tvec = cv2.solvePnP(self.model, pixels, self.camera.k, self.camera.dist,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            return None
        return {"label": label, "q": np.asarray(q, float).tolist(), "frames": len(corners), "pixels": pixels,
                "camera_from_tag": _pose(cv2.Rodrigues(rvec)[0], tvec.ravel()),
                "base_from_mount": self.kin.frame(q, f"{self.cal.arm}/tool_mount")}

    def run(self) -> list[dict]:
        program._preflight(self.cal)
        pool = self.candidates()
        self.cal.say(f"{len(pool)} holds clear of the station see the tag; up to {TRIES} tried for {HOLDS_WANTED}")
        for i, pose in reach.nearest_first(self.kin, self.cal.rig.joints, pool[:TRIES],
                                           lambda: HOLDS_WANTED - len(self.holds)):
            label = f"hold{i:02d}"
            try:
                self.cal.go_to(label, pose)
            except RuntimeError as error:
                if program._latched(self.cal):
                    raise
                self.cal.say(f"{label}: skipped ({error})")
                continue
            self.cal.rig.spin(SETTLE_S)
            before = self.cal.rig.joints()
            row = self.grab(label, before)
            moved = float(np.max(np.abs(self.cal.rig.joints() - before)[self.kin.revolute]))
            if row is None or moved > 2e-3:
                self.cal.say(f"{label}: the palette tag was not seen" if row is None else f"{label}: the arm moved")
                continue
            self.holds.append(row)
            self.cal.log("holds.jsonl", {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in row.items()})
            self.cal.say(f"{label}: the palette tag {np.linalg.norm(row['camera_from_tag'][:3, 3]) * 1000:.0f} mm from "
                         f"the camera in {row['frames']} frames")
        return self.holds


def solve(holds: list[dict], base_from_tag: np.ndarray, hand: HandEye, tip0, old: dict | None):
    """fit_mount over the holds, those it misses past OUTLIER_PX left out (MIN_HOLDS kept), each left out once more
    for the spread: (the holds kept, report's record and lines)."""
    k, dist = hand.camera.k, hand.camera.dist
    fitted, median_px, per_hold, tag = fit_mount(holds, base_from_tag, hand.model, k, dist,
                                                 mean_pose(solve_mount(holds, base_from_tag)))
    each = ", ".join(f"{h['label']} {px:.1f}" for h, px in zip(holds, per_hold, strict=True))
    worst = sorted(range(len(holds)), key=lambda i: -per_hold[i])
    dropped = [holds[i]["label"] for i in worst if per_hold[i] > OUTLIER_PX][:len(holds) - MIN_HOLDS]
    if dropped:
        holds = [h for h in holds if h["label"] not in dropped]
        fitted, median_px, per_hold, tag = fit_mount(holds, tag, hand.model, k, dist, fitted)
    leave_out = [fit_mount([h for h in holds if h is not left], tag, hand.model, k, dist, fitted)[0]
                 for left in holds]
    result, lines = report(fitted, leave_out, tip0, hand.cad_mount(holds[0]["q"]), old)
    moved = np.linalg.inv(base_from_tag) @ tag
    turned = math.degrees(math.acos(np.clip((np.trace(moved[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)))
    result.update(median_px=median_px, dropped=dropped, base_from_tag=tag.tolist(),
                  tag_off_touch_m=float(np.linalg.norm(tag[:3, 3] - base_from_tag[:3, 3])), tag_turned_deg=turned)
    lines.insert(0, f"- the tag's corners fit every hold to {median_px:.2f} px (median)"
                 + (f"; left out, past {OUTLIER_PX:.0f} px rms: {', '.join(dropped)}" if dropped else ""))
    lines.insert(1, f"- each hold against one fit of all of them, px rms: {each}")
    lines.insert(2, f"- the tag stands {result['tag_off_touch_m'] * 1000:.1f} mm and {turned:.2f} deg from where the "
                    "station touch and the overhead's yaw put it")
    return holds, result, lines


def tag_seat(base_from_palette: np.ndarray, ball, touched_tag: np.ndarray, measured_tag: np.ndarray) -> dict:
    """The palette tag's seat as the hold measured it against palette.urdf's: the turn on its seat and the shift on the
    palette (mm, its axes) that take the touch's tag to the measured one, and how far it stands over it; `against` is
    that URDF seat (palette_root <- tag), so the adoption places the measured seat whatever the design holds by then
    and a run adopted twice gives one seat. The station
    fix reads the palette's yaw from the tag, so a sticker turned e on its seat turns the touch's palette e about the
    ball and the tag appears turned -e about the ball (2026-11-09: 1.2-1.3 deg, the tag 3.6 mm aside;
    palette_tag_adopt adopts it)."""
    to_palette = np.linalg.inv(base_from_palette)
    ball = (to_palette @ np.append(np.asarray(ball, float), 1.0))[:3]
    seated = to_palette @ touched_tag
    cad, seen = seated[:3, 3], (to_palette @ measured_tag)[:3, 3]
    radius = cad[:2] - ball[:2]
    along = np.array([-radius[1], radius[0]])   # the tag's way per radian turned about the ball
    about_ball = float((seen - cad)[:2] @ along) / float(along @ along)
    shift = (seen - cad)[:2] - about_ball * along
    return {"turn_deg": -math.degrees(about_ball), "shift_mm": (shift * 1000.0).tolist(),
            "rise_mm": float((seen - cad)[2] * 1000.0),
            "against": {"xyz_m": cad.tolist(), "yaw_deg": math.degrees(math.atan2(seated[1, 0], seated[0, 0]))}}


def report(mount: np.ndarray, leave_out: list[np.ndarray], tip_mount, cad: np.ndarray,
           old: dict | None) -> tuple[dict, list[str]]:
    """The fit, and how far leaving each hold out moves the tip in the camera (its spread)."""
    tips = [np.linalg.inv(m)[:3, :3] @ tip_mount + np.linalg.inv(m)[:3, 3] for m in leave_out]
    tip = np.linalg.inv(mount)[:3, :3] @ tip_mount + np.linalg.inv(mount)[:3, 3]
    spread = float(max(np.linalg.norm(t - tip) for t in tips))
    cad_tip = np.linalg.inv(cad)[:3, :3] @ tip_mount + np.linalg.inv(cad)[:3, 3]
    out = {"mount_from_camera": mount.tolist(), "tip_cam_m": tip.tolist(), "tip_spread_m": spread,
           "holds": len(leave_out), "cad_tip_cam_m": cad_tip.tolist(),
           "camera_off_cad_m": float(np.linalg.norm(mount[:3, 3] - cad[:3, 3]))}
    lines = [f"- holds: {len(leave_out)}; leaving any one out moves the tip in the camera {spread * 1000:.2f} mm at most",
             f"- the camera sits {out['camera_off_cad_m'] * 1000:.1f} mm from the robot model's mount; through the "
             f"model the tip would read {np.round((cad_tip - tip) * 1000, 1).tolist()} mm off",
             f"- the tip in the camera: {np.round(tip * 1000, 2).tolist()} mm"]
    if old:
        lines.append(f"- the installed gauge's tip ({old.get('tool')}, {old.get('note') or old.get('source', '')}) "
                     f"stands {np.round((np.asarray(old['tip_cam_m']) - tip) * 1000, 1).tolist()} mm from it")
    return out, lines


def _spread_refusal(apart: float | None) -> str | None:
    if apart is None:
        return "the tip must be visible in both halves of the frames"
    if not 0 <= apart <= seen.SEEN_APART_PX:
        return f"tip sighting spread {apart:g} px exceeds the {seen.SEEN_APART_PX} px limit"
    return None


def pin(result: dict, frames, shots, tip_mount, k, dist) -> str:
    """Pin the fitted mount in `result` when both halves confirm the tip pixel and return the report line.
    A confirmed pixel without a depth reading keeps the fitted depth."""
    fit = np.asarray(result["mount_from_camera"], float)
    record = gauge_record(fit, tip_mount, "", "")
    tip_px, cone_px = seen.image([record["tip_cam_m"], record["cone_end_cam_m"]], k, dist)
    end, halves = seen.read(frames, tip_px, cone_px)
    if end is None:
        return f"- the pen's end was not made out in the {len(frames)} frames: the fit's mount is kept as it is"
    distances = [float(np.linalg.norm(h - end)) for h in halves if h is not None]
    apart = max(distances) if len(distances) == 2 else None
    result.update(fit_mount_from_camera=fit.tolist(), tip_seen_px=end.tolist(), tip_fit_px=tip_px.tolist(),
                  tip_seen_apart_px=apart, tip_seen_depth_m=None)
    why = _spread_refusal(apart)
    if why:
        return f"- the tip was visible in {len(distances)} of 2 halves. Keeping the fitted mount because {why}."
    far = seen.depth(shots, end, end + (cone_px - tip_px), record["tip_cam_m"][2])
    mount = seen.pinned(fit, tip_mount, end, k, dist, far)
    moved = np.linalg.inv(mount)[:3, 3] - np.linalg.inv(fit)[:3, 3]
    result.update(mount_from_camera=mount.tolist(), pinned_m=moved.tolist(), tip_seen_depth_m=far,
                  tip_cam_m=gauge_record(mount, tip_mount, "", "")["tip_cam_m"])
    return (f"- the pen's end in the {len(frames)} frames: pixel ({end[0]:.1f}, {end[1]:.1f}), the fit's tcp at "
            f"({tip_px[0]:.1f}, {tip_px[1]:.1f}), each half of the frames within {apart:.1f} px of it; "
            + (f"{far * 1000:.1f} mm deep in the depth frames, the fit's {record['tip_cam_m'][2] * 1000:.1f}"
               if far is not None else "its depth not read, the fit's kept")
            + f"; the mount moved {np.round(moved * 1000, 2).tolist()} mm in the camera onto it")


def _adoption_refusal(result: dict) -> str | None:
    why = _spread_refusal(result.get("tip_seen_apart_px"))
    if why:
        return why
    if result.get("tip_seen_depth_m") is None:
        return "the tip depth was not read"
    return None


def _finish(cal, gauge_path, result, record, lines, adopt: bool) -> int:
    """Save the candidate and report, then install the requested gauge if its measurement passed."""
    run_dir = cal.run.dir
    why = _adoption_refusal(result) if adopt and "end_radius_m" not in record else None
    if why:
        lines.append(f"- gauge adoption refused: {why}. Repeat wristcam with an opaque or inked tip.")
    (run_dir / "candidate.json").write_text(json.dumps({**result, "gauge": record}, indent=1) + "\n")
    (run_dir / "report.md").write_text("# Wrist camera on the tool mount\n\n" + "\n".join(lines) + "\n")
    for line in lines:
        cal.say(line)
    if why:
        return 3
    if adopt:
        program.install_gauge(gauge_path, record, replace=gauge_path.is_file())
        cal.say(f"adopted: {gauge_path} (the tip in the camera to {result['tip_spread_m'] * 1000:.2f} mm)")
    return 0


def run(args) -> int:
    from tatbot_description import repo_root, robot_description
    from tatbot_motion import Kinematics, load_motion
    from tatbot_session import inspect as ins

    from tatbot_calib import sweep

    repo = repo_root(None)
    try:
        tool, halo_tip = fitted_tool(repo, args.arm, args.tool)
    except ToolRefusedError as error:
        print(json.dumps({"ok": False, "message": str(error)}))
        return 3
    sys.path.insert(0, str(repo / "scripts" / "lib"))
    sys.path.insert(0, str(repo / "scripts" / "vision"))
    import tatbot_runlog
    from fiducials import load_inventory, tag_model_corners
    from fiducials.detector import DetectorConfig, FiducialDetector

    fix = program.opening_fix(args)
    kin = Kinematics(robot_description(None, arms=(args.arm,)), args.arm)
    run_log = program.open_run_log(tatbot_runlog, args, tool, "wristcam", "wristcam")
    cal = program.Calibration(None, run_log, repo, args.arm, halo_tip, 0.0, kin)
    camera, code = None, 1
    try:
        sweep.equip(cal, fix, load_motion())
        touched = program.touched_fix(cal, fix, tool.tool_id)
        if touched is fix:
            cal.say("the station has no touch for this registration and tool: tatbot ros calib run --station-only, then "
                    "tatbot ros calib height")
            print(json.dumps({"ok": False, "run_dir": str(run_log.dir)}))
            return 1
        program.place_station(cal, touched)
        urdf = repo / "urdf" / "palette.urdf"
        base_from_tag = touched.base_from_palette @ station.palette_from_tag(urdf, require_confirmed=True)
        inventory = load_inventory(repo / "config" / "fiducials.json")
        target = inventory.target("palette")
        detector = FiducialDetector.from_inventory(inventory, DetectorConfig(min_side_px=8.0, refinement="edges",
                                                                            cell_margin=0.30), target="palette")
        serial, frame, gauge_path = program.wrist_camera(repo, args.arm, args.camera)
        old = json.loads(gauge_path.read_text()) if gauge_path.is_file() else None
        camera = ins.open_wrist_camera(serial, depth=True)
        camera.size = (1280, 720)
        cal.rig = program.Rig(args.arm)
        hand = HandEye(cal, base_from_tag, camera, detector, tag_model_corners(target.edge_m), frame,
                       gauge=old if old and old.get("measured_with") == tool.tool_id else None)
        holds = hand.run()
        if len(holds) < MIN_HOLDS:
            cal.say(f"only {len(holds)} holds saw the palette tag, {MIN_HOLDS} needed: nothing measured")
        else:
            holds, result, lines = solve(holds, base_from_tag, hand, cal.tip0, old)
            seat = tag_seat(touched.base_from_palette, touched.ball, base_from_tag, np.asarray(result["base_from_tag"]))
            result["tag_seat"] = seat
            lines.append(f"- the palette tag's seat: turned {seat['turn_deg']:+.2f} deg and shifted "
                         f"({seat['shift_mm'][0]:+.2f}, {seat['shift_mm'][1]:+.2f}) mm from palette.urdf's, "
                         f"{seat['rise_mm']:+.2f} mm over it (tatbot ros calib apply --run this run adopts it)")
            wide = wide_end(halo_tip)
            if wide:   # the end the frames show is its ring's near side, a radius from the tip: the wand's pin moved
                # the mount 12.8 mm onto it, and the gauge's axis then ran along its wall (2026-11-27)
                lines.append("- a wide end: the fit's mount is kept, not pinned to the end the frames show")
            else:
                lines.append(pin(result, hand.frames, hand.shots, cal.tip0, camera.k, camera.dist))
            record = gauge_record(np.asarray(result["mount_from_camera"]), cal.tip0, args.arm, tool.tool_id, wide)
            record.update(holds=len(holds), tip_spread_m=result["tip_spread_m"], run=run_log.dir.name,
                          **({"depth_seen_m": result["tip_seen_depth_m"]} if result.get("tip_seen_depth_m") else {}))
            code = _finish(cal, gauge_path, result, record, lines, args.adopt)
    except RuntimeError as error:
        cal.say(f"stopped: {error}")
    finally:
        program.close_run(cal, run_log, code, camera)
    print(json.dumps({"ok": code == 0, "run_dir": str(run_log.dir)}), flush=True)
    return code


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="tatbot_calib wristcam", description=__doc__.split("\n\n")[0])
    program.add_run_arguments(parser)
    parser.add_argument("--camera", default="", help="the wrist D405 by its vision.toml role (default: the session's)")
    parser.add_argument("--adopt", action="store_true",
                        help="install its gauge file (a pen needs a repeatable tip pixel and measured depth)")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
