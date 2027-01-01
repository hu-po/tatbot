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
the pen end consistently in both halves, its pixel and depth locate the tip independently of the fitted camera pose.
Adopting a pen gauge requires both readings. A wide ring uses the fitted mount directly. Leaving each hold out once
gives the spread. The measured tip drives clearance and the palette fit places scene points. The wrist gauge
compares measured heights over the probe body's top with the arm's heights. A gauge with depth_seen_m keeps its tip.
For other gauges, an accepted correction moves the tip along its camera ray when adoption is requested.

The holds are poses clear of what way_check refuses, whose camera sees the whole tag (HandEye.candidates).
Every hold is a probe-guarded Touch through Calibration.go_to, kept clear of the station's parts: one joint move
(MODE_VIEW) where that keeps the tool off the station and the stylus, else the station's way (MODE_MOVE), the
nearest of the holds still wanted first (reach.nearest_first). The run writes holds.jsonl, frames/, candidate.json
and report.md; --adopt installs the gauge file (the old one kept beside it as .replaced-<utc>): the best fit the holds
give, its spread (how far leaving one hold out moves the tip in the camera) recorded as its uncertainty. The mounts
are as rigid as they can be (2026-11-09), so an ordinary spread is the camera's, not a reason to keep none. Past
MAX_SPREAD_M the holds do not settle the mount at all, and the installed gauge stays: 74 kept gauges spread 4.1 mm at
most but for two, and the worse of those, four holds left of a palette that moved in the run, put the camera 20 mm
from its mount (2026-12-28).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from tatbot_calib import (
    camera_fit,
    convex_lens,
    convex_reference,
    flat_lens,
    geometry,
    halo,
    program,
    reach,
    seen,
    square,
    station,
)
from tatbot_calib.camera_fit import MIN_HOLDS, OUTLIER_PX
from tatbot_calib.tool import ToolRefusedError, fitted_tool

HOLDS_WANTED = 24             # the fit's holds: the xArm's printed bracket moves the camera ~1 mm with the arm's turn,
                              # which more holds average (2026-11-09: 1.1-1.7 mm leave-one-out over 10 of 15)
MAX_SPREAD_M = 0.005          # past this, leaving one hold out turns the answer over: the installed gauge stays
TRIES = 4 * HOLDS_WANTED      # candidates tried at most: a refused way costs a check, a hold that sees nothing a move
FRAMES = 5
SETTLE_S = 1.0
CONE_BACK_M = 0.0043          # the gauge segments the pen from its cone end this far up its axis from the tip
HEIGHTS_M = (0.05, 0.08, 0.11)        # the tcp over the palette tag's plane
OFFSETS_M = (0.0, 0.025, 0.05)        # the tcp off the tag's centre, across, at AZIMUTHS about it
AZIMUTHS = 8
# Sample a full turn without duplicating the seam. The fitted arm and the current scene decide reach.
HEADINGS_DEG = tuple(range(-180, 180, 15))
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
# An installed gauge whose camera stands this far from the robot model's mount was measured on another mount: on
# 2026-12-18 the wrist D405s moved from the dual-D405 bracket to the hub's camera modules, about 170 mm, and holds
# planned through the old gauges would show the camera nothing. The model's mount plans them then; a measured mount
# stands 1-5 mm from it (2026-11-11).
OTHER_MOUNT_M = 0.025
OTHER_MOUNT_DEG = 15.0


def limit_room(kin, q) -> float:
    """How far joints q stand inside their guarded limits (rad): the least over the revolute joints."""
    from tatbot_calib import ready

    r, q, guard = kin.revolute, np.asarray(q, float), ready.MARGIN_RAD / 2.0
    lower, upper = np.asarray(kin.lower, float)[r] + guard, np.asarray(kin.upper, float)[r] - guard
    return float(np.min(np.minimum(q[r] - lower, upper - q[r])))


def mean_pose(poses: list[np.ndarray]) -> np.ndarray:
    out = np.mean(poses, axis=0)
    out[:3, :3] = Rotation.from_matrix([p[:3, :3] for p in poses]).mean().as_matrix()
    return out


def solve_mount(holds: list[dict], base_from_tag: np.ndarray) -> list[np.ndarray]:
    """mount <- camera from each hold (base <- mount, camera <- tag)."""
    return [np.linalg.inv(h["base_from_mount"]) @ base_from_tag @ np.linalg.inv(h["camera_from_tag"]) for h in holds]


def camera_views(holds: list[dict], k, dist, seed: np.ndarray) -> camera_fit.Views:
    return camera_fit.Views(np.array([h["base_from_mount"] for h in holds], float),
                            np.array([h["pixels"] for h in holds], float), np.asarray(k, float),
                            np.asarray(dist, float), np.asarray(seed, float))


def fit_mount(holds: list[dict], base_from_tag: np.ndarray, model, k, dist,
              seed: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """mount <- camera and base <- tag from one camera's holds (camera_fit.fit), from `seed` and the touch's
    `base_from_tag`. (The mount, the residual's median px, each hold's rms px, the tag.)"""
    fitted = camera_fit.fit([camera_views(holds, k, dist, seed)], base_from_tag, model)
    errors, = fitted.errors
    return fitted.cameras[0], float(np.median(np.abs(errors))), camera_fit.view_px(errors), fitted.tag


def gauge_record(mount_from_camera: np.ndarray, tip_mount, arm: str, tool: str, wide: dict | None = None,
                 *, observed_tip=None) -> dict:
    """The wrist gauge's file from the camera's mount and the tcp: the tip, the pen's axis (toward the skin) and its
    cone end in the camera's frame. `wide`: a wide end's `end_radius_m` and `body_radius_m` (wide_end), by which the
    gauge finds its wall and keeps its body out of the skin (tatbot_calib.gauge)."""
    camera_from_mount = np.linalg.inv(mount_from_camera)
    tip = camera_from_mount[:3, :3] @ np.asarray(tip_mount, float) + camera_from_mount[:3, 3]
    if observed_tip is not None:
        tip = np.asarray(observed_tip, float)
        if tip.shape != (3,) or not np.isfinite(tip).all() or tip[2] <= 0:
            raise ValueError("invalid observed wrist tip")
    axis = camera_from_mount[:3, :3] @ np.array([0.0, 0.0, 1.0])   # the tool's +z, from the mount toward its tip
    return {"tip_cam_m": tip.tolist(), "offset_m": 0.0, "cone_end_cam_m": (tip - CONE_BACK_M * axis).tolist(),
            "axis_cam": axis.tolist(), "tip_length_m": CONE_BACK_M, "normal_cam": (-axis).tolist(),
            # what lets the tip follow a later tip adoption with no new holds (scripts/lib/gauge_derive.py)
            "mount_from_camera": np.asarray(mount_from_camera, float).tolist(),
            "tip_mount_m": np.asarray(tip_mount, float).tolist(),
            "arm": arm, "tool": tool, "measured_with": tool, "source": "wrist hand-eye on the palette tag (tatbot ros calib wristcam)",
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **(wide or {})}


LENSES = (convex_lens.ConvexLens, flat_lens.FlatLens)   # solid faces: their length is no camera's to pin


def wide_end(halo_tip) -> dict:
    """What a gauge keeps of a wide end (a ring around a hole the ball could enter: Halo.hole_takes_ball): its ring's
    radius and its body's widest, from the datasheet. {} for a pen's tip."""
    if not halo_tip.hole_takes_ball:
        return {}
    return {"end_radius_m": float(halo_tip.wall_radius_m), "body_radius_m": float(halo_tip.widest_m(halo.ENVELOPE_CHECKED_M))}


def gauge_mount(gauge: dict, cad: np.ndarray, tip_mount) -> np.ndarray:
    """mount <- camera with the tip and the pen's axis where the gauge has them in the camera (gauge_record's inverse),
    turned about the pen by the recorded hand-eye, or by `cad` for gauges predating that record."""
    if gauge.get("mount_only") or gauge.get("independent_hand_eye"):
        return np.asarray(gauge["mount_from_camera"], float)
    camera_from_mount = np.linalg.inv(gauge.get("mount_from_camera", cad))
    have, want = camera_from_mount[:3, 2], np.asarray(gauge["axis_cam"], float) / np.linalg.norm(gauge["axis_cam"])
    axis = np.cross(have, want)
    turn = axis / max(np.linalg.norm(axis), 1e-12) * math.atan2(np.linalg.norm(axis), have @ want)
    camera_from_mount[:3, :3] = Rotation.from_rotvec(turn).as_matrix() @ camera_from_mount[:3, :3]
    camera_from_mount[:3, 3] = np.asarray(gauge["tip_cam_m"], float) - camera_from_mount[:3, :3] @ np.asarray(tip_mount, float)
    return np.linalg.inv(camera_from_mount)


def on_another_mount(gauge: dict, cad: np.ndarray) -> str | None:
    """Why the installed `gauge` was measured on another mount than the robot model's `cad` (mount <- camera), or
    None: its camera stands OTHER_MOUNT_M or OTHER_MOUNT_DEG from it."""
    if "mount_from_camera" not in gauge:
        return None
    measured = np.asarray(gauge["mount_from_camera"], float)
    apart, turned = float(np.linalg.norm(measured[:3, 3] - cad[:3, 3])), geometry.turn_deg(measured, cad)
    if apart < OTHER_MOUNT_M and turned < OTHER_MOUNT_DEG:
        return None
    return (f"the installed gauge's camera stands {apart * 1000:.0f} mm and {turned:.0f} deg from the robot model's "
            "mount: it was measured on another mount, so the model's plans the holds")


def spread(poses: list[np.ndarray], *, accepts=None, wanted: int | None = None) -> list[int]:
    """The poses' order, each next the farthest from those before it: its position (m) plus 0.05 m for each radian the
    tool turns between them. Rounded to 0.1 mm, ties go to the earlier pose on every node."""
    if not poses:
        return []
    at = np.array(poses, float)
    # Rejected poses do not count towards coverage. Stop as soon as the run has enough checked views.
    near = np.full(len(poses), np.inf)
    order = []
    for _ in poses:
        i = int(np.argmax(np.round(near, 4)))
        near[i] = -1.0
        if accepts is not None and not accepts(poses[i]):
            continue
        order.append(i)
        if len(order) == wanted:
            break
        near = np.minimum(near, np.linalg.norm(at[:, :3, 3] - at[i, :3, 3], axis=1)
                          + 0.05 * np.radians(geometry.turn_deg(at[i], at)))
    return order


class HandEye:
    """One run's holds over the palette."""

    def __init__(self, cal: program.Calibration, base_from_tag: np.ndarray, camera, detector, model, frame: str,
                 gauge: dict | None = None, tag_ids: tuple[int, ...] = ()):
        self.frames, self.shots = [], []   # every hold's first colour and depth frame, the tag seen or not: the
                                           # pen's end is read in them (seen.tip, seen.depth)
        self.cal, self.base_from_tag, self.camera, self.detector, self.model = cal, base_from_tag, camera, detector, model
        self.frame, self.kin, self.gauge = frame, cal.kin, gauge
        self.tag_ids = tuple(int(i) for i in tag_ids)
        self.holds: list[dict] = []

    def cad_mount(self, q=None, frame=None) -> np.ndarray:
        q = np.zeros(self.kin.n) if q is None else np.asarray(q, float)   # the camera rides the wrist, the mount the tool
        return np.linalg.inv(self.kin.frame(q, f"{self.cal.arm}/tool_mount")) @ self.kin.frame(q, frame or self.frame)

    def image(self, pts) -> np.ndarray | None:
        """Points in the camera's frame in its image (px), None when one stands within 20 mm of its plane."""
        pts = np.atleast_2d(np.asarray(pts, float))
        if np.any(pts[:, 2] < 0.02):
            return None
        return geometry.project(pts, self.camera.k, self.camera.dist)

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
        return [viewing[i] for i in spread(viewing, accepts=self.holds_at, wanted=wanted)]

    def holds_at(self, pose: np.ndarray) -> bool:
        """Whether the arm, IK from rest, holds `pose` HOLD_MARGIN_RAD inside its guarded joint limits and clear of
        what way_check refuses (rows_check)."""
        from tatbot_calib import ready

        try:
            q = ready.solve_ik_seeded(self.kin, pose, reach.rest(self.kin))
            if getattr(self.cal, "views_only", False):
                from tatbot_calib.approach_plan import MAX_VIEW_STEP_RAD
                if np.max(abs(q - reach.rest(self.kin))) > MAX_VIEW_STEP_RAD:
                    return False
            if limit_room(self.kin, q) < HOLD_MARGIN_RAD:
                return False
            self.cal.rows_check("candidate", [q, q])
        except (ValueError, RuntimeError):
            return False
        return True

    def grab(self, label: str, q) -> dict | None:
        import cv2

        colors, _ = self.camera.grab_both(FRAMES)
        out = self.cal.run.dir / "frames"
        out.mkdir(exist_ok=True)
        cv2.imwrite(str(out / f"{len(self.holds):02d}-{label}.jpg"), colors[0], [cv2.IMWRITE_JPEG_QUALITY, 92])
        self.frames.append(colors[0])
        if self.camera.raw_depth:
            self.shots.append((self.camera.raw_depth[0], self.camera.depth_metadata))
        corners = []
        for i, image in enumerate(colors):
            found = [d for d in self.detector.detect("wrist", image, time.time_ns() + i)
                     if int(d.tag_id) in self.tag_ids]
            if len(found) == 1:
                corners.append(np.asarray(found[0].corners_px, float).reshape(4, 2))
        if len(corners) < FRAMES // 2 + 1:
            return None
        pixels = np.median(corners, axis=0)
        ok, rvec, tvec = cv2.solvePnP(self.model, pixels, self.camera.k, self.camera.dist,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            return None
        return {"label": label, "q": np.asarray(q, float).tolist(), "frames": len(corners), "pixels": pixels,
                "camera_from_tag": geometry.pose(np.r_[rvec.ravel(), tvec.ravel()]),
                "base_from_mount": self.kin.frame(q, f"{self.cal.arm}/tool_mount")}

    def _move(self, label, pose, opening):
        cal = self.cal
        if opening is None:
            try:
                cal.go_to(label, pose)
            except RuntimeError as error:
                if program._latched(cal):
                    raise
                cal.say(f"{label}: skipped ({error})")
                return False
        else:
            # The optical lens fit has no current touch. Stay on checked, high view moves only.
            from tatbot_calib import approach_plan

            station.require_fresh(*opening)
            try:
                expected = approach_plan.checked(cal, cal.rig.joints(), pose)
                if np.max(abs(expected - reach.rest(cal.kin))) > approach_plan.MAX_VIEW_STEP_RAD:
                    raise ValueError("camera view outside the local rest neighborhood")
            except (RuntimeError, ValueError) as error:
                cal.say(f"{label}: skipped ({error})")
                return False
            if not cal.rig.safety.machine_off or cal.rig.goal(pose, view=True)["tripped"]:
                raise RuntimeError("mount-only view interrupted by machine power or probe trip")
            cal.rig.spin(SETTLE_S)
            actual = cal.rig.joints()
            if not np.isfinite(actual).all() or np.max(abs(actual - expected)) > approach_plan.CONFIG_TOL:
                raise RuntimeError("camera view departed from the planned configuration")
        return True

    def run(self, opening=None) -> list[dict]:
        program._preflight(self.cal)
        if getattr(self.cal, "ball_reference", False):
            from tatbot_calib import approach

            try:
                return approach.reference_holds(self, opening)
            except ValueError as error:
                raise RuntimeError(f"optical reference: {error}") from error
        pool = self.candidates(wanted=TRIES)
        self.cal.say(f"{len(pool)} holds clear of the station see the tag; up to {TRIES} tried for {HOLDS_WANTED}")
        for i, pose in reach.nearest_first(self.kin, self.cal.rig.joints, pool[:TRIES],
                                           lambda: HOLDS_WANTED - len(self.holds)):
            label = f"hold{i:02d}"
            if not self._move(label, pose, opening):
                continue
            if opening is None:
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
    """fit_mount over the holds, those it misses past camera_fit.cut_px left out (MIN_HOLDS kept), each left out once
    more for the spread: (the holds kept, report's record and lines)."""
    k, dist = hand.camera.k, hand.camera.dist
    fitted, median_px, per_hold, tag = fit_mount(holds, base_from_tag, hand.model, k, dist,
                                                 mean_pose(solve_mount(holds, base_from_tag)))
    each = ", ".join(f"{h['label']} {px:.1f}" for h, px in zip(holds, per_hold, strict=True))
    rows, cut = camera_fit.kept(per_hold), camera_fit.cut_px(per_hold)
    dropped = [h["label"] for i, h in enumerate(holds) if i not in rows]
    if dropped:
        holds = [holds[i] for i in rows]
        fitted, median_px, per_hold, tag = fit_mount(holds, tag, hand.model, k, dist, fitted)
    omitted = [fit_mount([h for h in holds if h is not left], tag, hand.model, k, dist, fitted)
                 for left in holds]
    result, lines = report(fitted, [item[0] for item in omitted], tip0, hand.cad_mount(holds[0]["q"]), old)
    tests = [camera_fit.corner_errors(camera_views([h], k, dist, m), m, t, hand.model)
             for h, (m, _, _, t) in zip(holds, omitted, strict=True)]
    result["held_out_rms_px"] = float(np.sqrt(np.mean(np.square(tests))))
    turned = geometry.turn_deg(base_from_tag, tag)
    result.update(median_px=median_px, dropped=dropped, base_from_tag=tag.tolist(),
                  tag_off_touch_m=float(np.linalg.norm(tag[:3, 3] - base_from_tag[:3, 3])), tag_turned_deg=turned)
    lines.insert(0, f"- the tag's corners fit every hold to {median_px:.2f} px (median)"
                 + (f"; left out, past {cut:.1f} px rms: {', '.join(dropped)}" if dropped else ""))
    lines.insert(1, f"- each hold against one fit of all of them, px rms: {each}")
    lines.insert(2, f"- the tag stands {result['tag_off_touch_m'] * 1000:.1f} mm and {turned:.2f} deg from where the "
                    "starting palette pose put it")
    return holds, result, lines


def tag_seat(base_from_palette: np.ndarray, ball, touched_tag: np.ndarray, measured_tag: np.ndarray) -> dict:
    """The palette tag's seat as the hold measured it against the palette URDF's: the turn on its seat and the shift on the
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
    """Measure the tip in camera coordinates. Leave the palette hand-eye unchanged."""
    fit = np.asarray(result["mount_from_camera"], float)
    record = gauge_record(fit, tip_mount, "", "")
    tip_px, cone_px = geometry.project([record["tip_cam_m"], record["cone_end_cam_m"]], k, dist)
    end, halves = seen.read(frames, tip_px, cone_px)
    if end is None:
        return f"- the pen's end was not made out in the {len(frames)} frames: the fit's mount is kept as it is"
    distances = [float(np.linalg.norm(h - end)) for h in halves if h is not None]
    apart = max(distances) if len(distances) == 2 else None
    result.update(tip_seen_px=end.tolist(), tip_fit_px=tip_px.tolist(),
                  tip_seen_apart_px=apart, tip_seen_depth_m=None)
    why = _spread_refusal(apart)
    if why:
        return f"- the tip was visible in {len(distances)} of 2 halves. Keeping the fitted mount because {why}."
    far = seen.depth(shots, end, end + (cone_px - tip_px), record["tip_cam_m"][2])
    measured = seen.point(end, k, dist, far if far is not None else record["tip_cam_m"][2])
    moved = measured - record["tip_cam_m"]
    result.update(tip_residual_cam_m=moved.tolist(), tip_seen_depth_m=far, tip_cam_m=measured.tolist())
    return (f"- the pen's end in the {len(frames)} frames: pixel ({end[0]:.1f}, {end[1]:.1f}), the fit's tcp at "
            f"({tip_px[0]:.1f}, {tip_px[1]:.1f}), each half of the frames within {apart:.1f} px of it; "
            + (f"{far * 1000:.1f} mm deep in the depth frames, the fit's {record['tip_cam_m'][2] * 1000:.1f}"
               if far is not None else "its depth not read, the fit's kept")
            + f"; observed minus projected tip {np.round(moved * 1000, 2).tolist()} mm in camera")


def _adoption_refusal(result: dict, *, sees_tip: bool) -> str | None:
    """Why this fit is not installed, and what to do about it. `sees_tip`: a pen or marker, whose end the camera reads."""
    spread = result["tip_spread_m"]
    if not spread <= MAX_SPREAD_M:
        return (f"the holds do not settle where the camera sits: leaving one out moves the tip {spread * 1000:.1f} mm, over "
                f"{MAX_SPREAD_M * 1000:.0f}. Keep the palette and the arm's stand still and repeat wristcam.")
    if not sees_tip:
        return None
    why = _spread_refusal(result.get("tip_seen_apart_px"))
    if why is None and result.get("tip_seen_depth_m") is None:
        why = "the tip depth was not read"
    return why and f"{why}. Repeat wristcam with an opaque or inked tip."


def hand_eye_path(gauge_path: Path) -> Path:
    """A lens has no pen silhouette. Keep a mount estimate separate from tool depth gauges."""
    return gauge_path.with_name("hand-eye-" + gauge_path.name)


def rig_comparison(fix, touched, palette_from_tag, measured_tag) -> dict:
    """Compare the wrist bundle's free tag pose to the D555, before any tip pixel adjustment."""
    expected = fix.base_from_palette @ palette_from_tag
    shift = measured_tag[:3, 3] - expected[:3, 3]
    return {"station_utc": fix.measured_utc, "registration_sha256": fix.detail.get("registration_sha256"),
            "wrist_minus_overhead_m": shift.tolist(), "distance_m": float(np.linalg.norm(shift)),
            "turn_deg": geometry.turn_deg(expected, measured_tag),
            "touch_minus_overhead_m": None if touched is fix else (np.asarray(touched.ball) - fix.ball).tolist()}


def _rig_fit_check(holds, result, hand):
    """Without varied inclinations the tag height and the camera's axial offset are coupled."""
    axes = np.array([h["base_from_mount"][:3, 2] for h in holds])
    if np.allclose(axes, axes[0], atol=1e-3):
        raise RuntimeError("no change in wrist inclination across retained palette holds")
    if not 0 <= result["median_px"] <= OUTLIER_PX:
        raise RuntimeError(f"wrist tag fit exceeds {OUTLIER_PX:g} px")
    if reason := on_another_mount(result, hand.cad_mount()):
        raise RuntimeError(reason)


def _finish(cal, gauge_path, result, record, lines, adopt: bool) -> int:
    """Save the candidate and report, then install the requested gauge if its measurement passed."""
    mount_only = record.get("mount_only", False)
    if mount_only:
        gauge_path = hand_eye_path(gauge_path)
    sees_tip = not mount_only and "end_radius_m" not in record
    why = _adoption_refusal(result, sees_tip=sees_tip) if adopt else None
    if why:
        lines.append(f"- gauge adoption refused: {why}")
    return _publish(cal, gauge_path, result, record, lines, adopt, "hand_eye" if mount_only else "gauge", why)


def _publish(cal, gauge_path, result, record, lines, adopt, key, why):
    run_dir = cal.run.dir
    (run_dir / "candidate.json").write_text(json.dumps({**result, key: record}, indent=1) + "\n")
    (run_dir / "report.md").write_text("# Wrist camera on the tool mount\n\n" + "\n".join(lines) + "\n")
    for line in lines:
        cal.say(line)
    if why:
        return 3
    if adopt:
        program.install_gauge(gauge_path, record, replace=gauge_path.is_file())
        cal.say(f"adopted: {gauge_path}")
    return 0


def _save_reference(cal, fix, urdf, hand, holds, result, lines, args, serial, tool_id):
    """One camera's half of the wand's ball reference; with the other camera's half already in, the ball they show."""
    offsets = station.joint_offsets(cal.repo, cal.arm)
    row = _observation(fix, urdf, hand, holds, result, offsets, args.camera, serial)
    row["schedule"] = cal.reference_schedule
    record = {"schema": convex_reference.SCHEMA, "arm": cal.arm, "run": cal.run.dir.name,
              "measured_with": tool_id, "optical_ball": row}
    path = convex_reference.reference_path(cal.arm, args.camera)
    why = None
    try:
        convex_reference.check_observation(record, args.camera, serial, square.record_in_base(cal.kin, fix), offsets)
    except (ValueError, station.StaleStationError) as exc:
        why = str(exc)
        lines.append(f"- optical reference refused: {why}")
    code = _publish(cal, path, result, record, lines, args.adopt, "reference", why)
    if args.adopt and not code:
        cal.tool_id, cal.fix = tool_id, fix
        cal.say(convex_reference.describe(convex_reference.read_pair(cal, wand_only=True)))
    return code


def _observation(fix, urdf, hand, holds, result, offsets, role, serial) -> dict:
    views = camera_views(holds, hand.camera.k, hand.camera.dist, np.asarray(result["mount_from_camera"]))
    row = convex_reference.observation(fix, urdf, views, hand.model, result["base_from_tag"], offsets, role, serial)
    return convex_reference.turned(row, square.base_from(hand.kin))   # the other camera's run has its own frame


def final_alignment(holds, kept, hand, result, record, lines):
    """Evaluate the actual record after tool calibration, without moving the tag or the cameras."""
    mount = np.asarray(record["mount_from_camera"])
    tag = np.asarray(result["base_from_tag"])

    def rms(rows):
        views = camera_views(rows, hand.camera.k, hand.camera.dist, mount)
        return float(np.sqrt(np.mean(camera_fit.corner_errors(views, mount, tag, hand.model) ** 2)))

    check = {"retained_rms_px": rms(kept), "all_rms_px": rms(holds), "held_out_rms_px": result["held_out_rms_px"]}
    if result.get("tip_seen_depth_m") is not None:
        tip = mount[:3, :3] @ record["tip_cam_m"] + mount[:3, 3]
        check["tip_minus_tcp_mount_m"] = (tip - record["tip_mount_m"]).tolist()
        check["tip_residual_px"] = float(np.linalg.norm(np.subtract(result["tip_seen_px"], result["tip_fit_px"])))
    result["final_alignment"] = check
    lines.append(f"- final tag RMS in pixels, retained {check['retained_rms_px']:.2f}, "
                 f"all {check['all_rms_px']:.2f}, leave-one-out {check['held_out_rms_px']:.2f}")


def _save_fit(cal, hand, holds, base_from_tag, fix, touched, urdf, old, gauge_path, tool, halo_tip, args, palette, serial):
    camera = hand.camera
    all_holds = holds
    holds, result, lines = solve(holds, base_from_tag, hand, cal.tip0, old)
    measured = np.asarray(result["base_from_tag"])
    if getattr(args, "rig_only", False):
        _rig_fit_check(holds, result, hand)
        check = rig_comparison(fix, touched, station.palette_from_tag(urdf, require_confirmed=True), measured)
        result["rig_check"] = check
        lines.append(f"- wrist minus D555 in the run's frame (mm) {np.round(np.array(check['wrist_minus_overhead_m']) * 1000, 2)}"
                     f", {check['turn_deg']:.2f} deg apart (diagnostic)")
        if check["touch_minus_overhead_m"] is not None:
            delta = np.array(check["touch_minus_overhead_m"]) * 1000
            lines.append(f"- station touch minus D555 in the run's frame (mm) {np.round(delta, 2)}")
    if touched is not fix:
        seat = tag_seat(touched.base_from_palette, touched.ball, base_from_tag, measured)
        result["tag_seat"] = {**seat, "palette": palette}   # whose seat it is
        lines.append(f"- palette tag seat shift (mm) {np.round(seat['shift_mm'], 2)}, rise {seat['rise_mm']:.2f}, "
                     f"turn {seat['turn_deg']:+.2f} deg")
    lens = isinstance(halo_tip, LENSES)
    wide = wide_end(halo_tip)
    if lens:
        lines.append("- lens hand-eye only. Absolute tip height is unverified.")
    elif wide:
        lines.append("- wide end. The visible edge is offset from its center, so keep the fitted mount.")
    else:
        lines.append(pin(result, hand.frames, hand.shots, cal.tip0, camera.k, camera.dist))
    record = gauge_record(np.asarray(result["mount_from_camera"]), cal.tip0, args.arm, tool.tool_id, wide,
                          observed_tip=result.get("tip_cam_m") if "tip_residual_cam_m" in result else None)
    record.update(independent_hand_eye=True, serial=serial)
    final_alignment(all_holds, holds, hand, result, record, lines)
    if getattr(args, "ball_reference", False):
        return _save_reference(cal, fix, urdf, hand, all_holds, result, lines, args, serial, tool.tool_id)
    if lens:
        record.update(mount_only=True, source="convex probe wrist hand-eye on palette tag")
    if getattr(args, "rig_only", False) and tool.kind == "marker":
        record["optical_ball"] = _observation(fix, urdf, hand, all_holds, result,
                                              station.joint_offsets(cal.repo, cal.arm), args.camera, serial)
    record.update(holds=len(holds), tip_spread_m=result["tip_spread_m"], run=cal.run.dir.name,
                  **({"depth_seen_m": result["tip_seen_depth_m"]} if result.get("tip_seen_depth_m") else {}))
    return _finish(cal, gauge_path, result, record, lines, args.adopt)


def _mount_only(args, halo_tip) -> bool:
    if not (getattr(args, "mount_only", False) or getattr(args, "ball_reference", False)):
        return False
    if not isinstance(halo_tip, LENSES) or not args.camera:
        flag = "--ball-reference" if getattr(args, "ball_reference", False) else "--mount-only"
        raise ToolRefusedError(f"{flag} requires a fitted ultrasound lens and --camera")
    args.rig_only = True  # require varied inclinations, fit quality, mount identity and the D555 comparison
    return True


def run(args) -> int:
    from tatbot_description import repo_root, robot_description
    from tatbot_motion import Kinematics, load_motion

    from tatbot_calib import inspect as ins
    from tatbot_calib import sweep

    repo = repo_root(None)
    try:
        tool, halo_tip = fitted_tool(repo, args.arm, args.tool)
        mount_only = _mount_only(args, halo_tip)
    except ToolRefusedError as error:
        print(json.dumps({"ok": False, "message": str(error)}))
        return 3
    sys.path.insert(0, str(repo / "scripts" / "lib"))
    sys.path.insert(0, str(repo / "scripts" / "vision"))
    import tatbot_runlog
    from fiducials import load_inventory, tag_model_corners
    from fiducials.detector import DetectorConfig, FiducialDetector

    # The optical fit solves the tag pose freely. It cannot establish the tip or a station touch.
    optical = mount_only or (getattr(args, "rig_only", False) and tool.kind == "marker")
    try:
        fix = program.opening_fix(args, hover=optical)
    except station.StaleStationError as error:
        return program.refuse(error)
    kin, fix = square.to_palette(Kinematics(robot_description(None, arms=(args.arm,)), args.arm), fix)
    run_log = program.open_run_log(tatbot_runlog, args, tool, "wristcam", "wristcam")
    cal = program.Calibration(None, run_log, repo, args.arm, halo_tip, 0.0, kin)
    camera, code = None, 1
    try:
        # Its ways cross low by the arm's base, with the wrist's cameras where CAD puts them until this run measures
        # them: a D405 met the desk clamp on a way the executor's guard passed 11 mm clear (2026-12-18). So its ways
        # keep each keep-out's safety margin as well (12-40 mm).
        sweep.equip(cal, fix, load_motion(), inflate=True)
        if mount_only and not cal.world_parts():
            raise RuntimeError("mount-only needs a registered station collision scene")
        touched = fix if optical else program.touched_fix(cal, fix, tool.tool_id)
        if touched is fix and not optical:
            if isinstance(halo_tip, LENSES):
                cal.say("No usable lens touch for this registration. Check seating and registration before "
                        "tatbot ros calib run --station-only. A pen height gauge cannot measure this lens.")
            else:
                cal.say("the station has no touch for this registration and tool: tatbot ros calib run --station-only, "
                        "then tatbot ros calib height")
            print(json.dumps({"ok": False, "run_dir": str(run_log.dir)}))
            return 1
        program.place_station(cal, touched)
        urdf = station.fitted_palette_urdf(repo)
        base_from_tag = touched.base_from_palette @ station.palette_from_tag(urdf, require_confirmed=True)
        inventory = load_inventory(repo / "config" / "fiducials.json")
        target = inventory.target(station.palette_target(urdf))
        detector = FiducialDetector.from_inventory(inventory, DetectorConfig(min_side_px=8.0, refinement="edges",
                                                                            cell_margin=0.30), target=target.name)
        serial, frame, gauge_path = program.wrist_camera(repo, args.arm, args.camera)
        previous = hand_eye_path(gauge_path) if isinstance(halo_tip, LENSES) else gauge_path
        old = json.loads(previous.read_text()) if previous.is_file() else None
        camera = ins.open_wrist_camera(serial, depth=True)
        camera.size = (1280, 720)
        if getattr(args, "rig_only", False):
            optics = {"role": args.camera, "serial": serial, "color_frame": frame, "k": camera.k.tolist(),
                      "dist": camera.dist.tolist(), "depth": camera.depth_metadata}
            (run_log.dir / "optics.json").write_text(json.dumps(optics, indent=2) + "\n")
        cal.rig = program.Rig(args.arm)
        hand = HandEye(cal, base_from_tag, camera, detector, tag_model_corners(target.edge_m), frame,
                       gauge=old if old and old.get("measured_with") == tool.tool_id else None,
                       tag_ids=tuple(target.ids))
        moved = hand.gauge and on_another_mount(hand.gauge, hand.cad_mount())
        if moved:
            cal.say(moved)
            hand.gauge = None
        cal.views_only = mount_only
        cal.ball_reference = getattr(args, "ball_reference", False)
        cal.partner_headings = (convex_reference.partner_headings(repo, args.arm, args.camera)
                                if cal.ball_reference else None)
        # The camera that goes first takes a route the other can repeat: two routes give the ball no height.
        other = (program.partner_camera(repo, args.arm, args.camera)
                 if cal.ball_reference and cal.partner_headings is None else None)
        cal.partner_mount = None if other is None else hand.cad_mount(frame=other)
        holds = hand.run(opening=(fix, args.run_started)) if mount_only else hand.run()
        if len(holds) < MIN_HOLDS:
            cal.say(f"only {len(holds)} holds saw the palette tag, {MIN_HOLDS} needed: nothing measured")
        else:
            code = _save_fit(cal, hand, holds, base_from_tag, fix, touched, urdf, old, gauge_path, tool, halo_tip, args,
                             station.palette_revision(repo), serial)
    except RuntimeError as error:
        cal.say(f"stopped: {error}")
    finally:
        program.close_run(cal, run_log, code, camera)
    print(json.dumps({"ok": code == 0, "run_dir": str(run_log.dir)}), flush=True)
    return code


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="tatbot_calib wristcam", description=__doc__.split("\n\n")[0])
    program.add_run_arguments(parser)
    optical = parser.add_mutually_exclusive_group()
    optical.add_argument("--mount-only", action="store_true", help="noncontact camera fit for a convex lens")
    optical.add_argument("--ball-reference", action="store_true", help="only refresh the optical probe reference")
    parser.add_argument("--rig-only", action="store_true", help="compare the wrist fit to the fresh D555 fix")
    parser.add_argument("--camera", default="", help="the wrist D405 by its vision.toml role (default: the session's)")
    parser.add_argument("--adopt", action="store_true",
                        help="install its gauge file (a pen needs a repeatable tip pixel and measured depth)")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
