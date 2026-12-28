"""Noncontact stereo observations for overhead registration, with the arm's fitted tool."""
from __future__ import annotations

import hashlib
import json
import math
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
from tatbot_motion import load_motion, station
from tatbot_session import gauge, inspect

from tatbot_calib import approach_plan, cli, program, reach, register, sweep, tool, wristcam
from tatbot_calib import joint_registration as joint


def hand_eye(path, role, serial, arm, fitted, logs):
    """Use the physical mount, never a camera translated to pin a tool pixel."""
    record = json.loads(path.read_text())
    if record["arm"] != arm or record["measured_with"] != fitted:
        raise ValueError(f"{role}: wristcam required for {fitted}")
    if record.get("independent_hand_eye") and record.get("serial") == serial:
        return record["mount_from_camera"]
    # Earlier marker fits saved the independent pose only in the matching run.
    source = record.get("optical_ball", {})
    if source.get("role") == role and source.get("serial") == serial:
        candidate = json.loads((logs / "ros-calib" / record["run"] / "candidate.json").read_text())
        if candidate.get("gauge") == record and "fit_mount_from_camera" in candidate:
            return candidate["fit_mount_from_camera"]
    raise ValueError(f"{role}: no independent hand-eye for this serial, run calib wristcam")


def burst_depth(camera):
    """Median native range from one still hold. Holes cannot vote or supply a majority."""
    raw = np.asarray(camera.raw_depth)
    meta = camera.depth_metadata
    if (raw.dtype != np.uint16 or raw.shape != (wristcam.FRAMES, meta["height"], meta["width"])
            or meta.get("aligned_to_color") is not False):
        raise ValueError("need a complete native wrist depth burst")
    # Sort a copy. Zero is the sensor's missing return and sorts before all valid samples.
    ordered = np.sort(raw, axis=0)
    count = np.count_nonzero(raw, axis=0)
    median = np.zeros(raw.shape[1:], dtype=np.float32)
    for n in range(len(raw) // 2 + 1, len(raw) + 1):
        valid = count == n
        middle = ordered[-(n // 2 + 1)]
        median[valid] = middle[valid]
        if n % 2 == 0:
            median[valid] = (median[valid] + ordered[-(n // 2)][valid]) / 2
    return median


def depth_height(camera, base_from_camera, center, radius):
    """Fit a local plane inside the sticker using native depth transformed to colour."""
    from scipy.optimize import least_squares

    pc, _, _ = gauge._points(burst_depth(camera), camera.depth_metadata, camera.size[::-1])
    xyz = pc @ base_from_camera[:3, :3].T + base_from_camera[:3, 3] - center
    patch = xyz[(np.max(np.abs(xyz[:, :2]), axis=1) < radius) & (np.abs(xyz[:, 2]) < 0.01)]
    if len(patch) < 200:
        raise ValueError("insufficient wrist depth on the palette")
    x, y, z = patch.T
    plane = least_squares(lambda b: x*b[0] + y*b[1] + b[2] - z, np.zeros(3), loss="soft_l1", f_scale=0.0004)
    if not plane.success or np.median(np.abs(plane.fun)) > joint.DEPTH_SIGMA_M:
        raise ValueError("wrist depth patch is not planar")
    return float(center[2] + plane.x[2])


def enable_palette_retry(hands):
    """Give each wrist its own recovery counters, even when they share a decoder."""
    from tatbot_calib.paired_wrist import BorderRetry

    for hand in hands.values():
        hand.detector = BorderRetry(hand.detector)


def observation(hand, pose, label, q):
    detector = getattr(hand, "detector", None)
    before = getattr(detector, "normalized_hits", None)
    row = hand.grab(label, q)
    if row is None or not hand.camera.raw_depth:
        return None
    camera = hand.camera
    view = {"pixels": row["pixels"].tolist(), "base_from_camera": (row["base_from_mount"] @ pose).tolist(),
            "k": camera.k.tolist(), "dist": camera.dist.tolist(), "frames": row["frames"]}
    if before is not None:
        view["normalized_frames"] = detector.normalized_hits - before
    return view


def _border_margin(pose, previous, sample):
    """Predict clearance of the entire white border in the tighter of the two images.

    Only rank existing targets. The last accepted stereo pair describes the square
    independently of any error in the overhead registration that aimed the tour.
    """
    points = np.asarray(sample["corners"])
    center = points.mean(axis=0)
    border = center + wristcam.BORDER * (points - center)
    width, height, _ = inspect.WRIST_PROFILES["precision"]
    margin = math.inf
    for view in sample["views"]:
        tcp_from_camera = np.linalg.inv(previous) @ view["base_from_camera"]
        camera = np.linalg.inv(pose @ tcp_from_camera)
        if np.any(border @ camera[2, :3] + camera[2, 3] <= 0):
            return -math.inf
        xy = register._project(camera, border, np.asarray(view["k"]), np.asarray(view["dist"]))
        margin = min(margin, float(xy.min()), float(([width, height] - xy).min()))
    return margin


def _ordered_poses(poses, kept, samples):
    """Adapt after each accepted pair. Retain the initial ranking for equally usable views."""
    from fiducials.detector import DetectorConfig

    pad = DetectorConfig().adaptive_window_max // 2
    pending = list(poses)
    while pending:
        if kept:
            pending = [p for p in pending if all(register._angle_deg(p, k) >= 30. for k in kept)]
            if not pending:
                return
            index = max(range(len(pending)), key=lambda i: min(pad, _border_margin(pending[i], kept[-1], samples[-1])))
        else:
            index = 0
        yield pending.pop(index)


def checked_path(cal, q, pose):
    rows = reach.planned_path(cal.kin, cal.motion, q, pose)
    program.clear_way(cal, rows)
    program.clear_way(cal, program.landing_line(rows[-1], reach.rest(cal.kin)))
    return rows[-1]


def overhead_centers(rows, installed, seat):
    """Use the corner fit for registration and keep paired native range for drift."""
    from tatbot_bridge.station import measured_poses

    if any("corner_pose" not in row for row in rows if row.get("placed_by") == "depth"):
        raise ValueError("missing optical palette pose in paired registration shots")
    optical, _ = measured_poses(rows, 2)
    depth = [row["base_from_palette"] for row in rows if row.get("placed_by") == "depth"]

    def center(poses):
        return np.median([(installed @ pose @ seat)[:3, 3] for pose in poses], axis=0)

    return center(optical), center(depth)


class Experiment:
    def __init__(self, ns, repo, run, kin, rig):
        from tatbot_bridge.stack import log_root
        from tatbot_motion.dip import _pose

        arm = ns.arm
        fitted, envelope = tool.fitted_tool(repo, arm, ns.tool)
        profile = tool.rig_profile(repo, arm, fitted)
        if len(profile["cameras"]) != 2:
            raise ValueError("joint registration requires two mounted wrist cameras")
        self.cal = cal = program.Calibration(rig, run, repo, arm, envelope, 0., kin)
        self.fix = fix = program.opening_fix(ns)
        self.identity = identity = station.palette_identity(fix)
        self.tag = fix.base_from_palette @ identity["seat"]
        raw = Path(fix.detail["registration"]).expanduser().read_bytes()
        if hashlib.sha256(raw).hexdigest() != fix.detail["registration_sha256"]:
            raise ValueError("registration changed after the station read")
        self.installed = _pose(json.loads(raw)["world_from_arm_base"])
        self.mounts = {}
        zero = np.zeros(kin.n)
        mount = kin.frame(zero, f"{arm}/tool_mount")
        for role in profile["cameras"]:
            serial, frame, path = program.wrist_camera(repo, arm, role)
            if profile["mode"] == "lens":
                path = wristcam.hand_eye_path(path)
            eye = hand_eye(path, role, serial, arm, fitted.tool_id, log_root())
            cad = np.linalg.inv(mount) @ kin.frame(zero, frame)
            if reason := wristcam.on_another_mount({"mount_from_camera": eye}, cad):
                raise ValueError(reason)
            self.mounts[role] = (serial, frame, _pose(eye))
        self.binding = {"arm": arm, "tool": fitted.tool_id, "palette": identity,
                        "offsets": station.joint_offsets(repo, arm), "bundle": fix.detail["calibration_id"],
                        "registration": fix.detail["registration_sha256"],
                        "eyes": {r: [s, m.tolist()] for r, (s, _, m) in self.mounts.items()}}
        self.save_depth = bool(getattr(ns, "palette_headings", None))
        self.opening = Path(ns.station).parent
        self.samples = []
        sweep.equip(cal, fix, load_motion(), inflate=True)
        if cal.guard is None:
            raise RuntimeError("registration requires a collision scene")

    def poses(self):
        """Rank the first pair using the measured tag orientation and both camera mounts."""
        choices = approach_plan.viewpoints(self, "upright", height_m=wristcam.HEIGHTS_M[1])
        return [pose for _, pose in choices]

    def move(self, pose):
        cal = self.cal
        try:
            checked_path(cal, cal.rig.joints(), pose)
        except (ValueError, RuntimeError) as error:
            cal.say(f"skip travel: {error}")
            return False
        result = cal.rig.goal(pose, move=True)
        if result["tripped"]:
            raise RuntimeError("probe tripped during registration")
        return True

    @contextmanager
    def hands(self):
        from fiducials import load_inventory, tag_model_corners
        from fiducials.detector import DetectorConfig, FiducialDetector

        cal = self.cal
        inventory = load_inventory(cal.repo / "config/fiducials.json")
        detector = FiducialDetector.from_inventory(inventory, DetectorConfig(min_side_px=8., refinement="edges",
                                                      cell_margin=0.30), target=self.identity["target"])
        model = tag_model_corners(self.identity["edge_m"])
        with ExitStack() as stack:
            hands = {}
            for role, (serial, frame, _) in self.mounts.items():
                camera = inspect.open_wrist_camera(serial, depth=True)
                stack.callback(camera.close)
                camera.size = inspect.WRIST_PROFILES["precision"][:2]
                hands[role] = wristcam.HandEye(cal, self.tag, camera, detector, model, frame, tag_ids=self.identity["ids"])
            yield hands

    def stereo(self):
        program._preflight(self.cal)
        with self.hands() as hands:
            enable_palette_retry(hands)
            self._holds(hands)

    def _holds(self, hands):
        cal = self.cal
        tried, kept = 0, []
        for pose in _ordered_poses(self.poses(), kept, self.samples):
            if not self.move(pose):
                continue
            tried += 1
            time.sleep(register.SETTLE_S)
            q = register.settled(cal.rig)
            if why := register.off_hold(cal.kin, q, pose):
                raise RuntimeError(why)
            views = [observation(hand, self.mounts[role][2], f"{role}-{tried}", q) for role, hand in hands.items()]
            if not all(views):
                missing = [role for role, view in zip(hands, views, strict=True) if not view]
                cal.log("misses.jsonl", {"attempt": tried, "missing": missing})
            elif np.max(np.abs(cal.rig.joints() - q)) <= register.STILL_RAD:
                try:
                    self._record(hands, views, q)
                    kept.append(pose)
                except ValueError as error:
                    cal.say(f"unusable pair: {error}")
            cal.say(f"stereo: {len(kept)} paired holds from {tried} attempts")
            if len(kept) == 3:
                return
            if tried >= 8:
                break
        raise RuntimeError("need three still stereo views of the palette from different headings")

    def _record(self, hands, views, q):
        corners, gap = joint.triangulate(views)
        heights = [depth_height(hand.camera, np.asarray(view["base_from_camera"]), corners.mean(axis=0),
                                self.identity["edge_m"] * 0.30)
                   for hand, view in zip(hands.values(), views, strict=True)]
        row = {"q": q.tolist(), "views": views, "gap": gap, "corners": corners.tolist(),
               "z": heights, "depth_median_frames": wristcam.FRAMES}
        self.cal.log("stereo.jsonl", row)
        self.samples.append(row)

    def closing_reference(self):
        """After landing, check the fixture stayed put and close with another live guard fix."""
        cal = self.cal
        end = cal.run.dir / "closing"
        closing = cli.measure(cal.repo, cal.arm, 8, end, save_depth=self.save_depth)
        if (closing.detail["registration_sha256"] != self.binding["registration"]
                or closing.detail["calibration_id"] != self.binding["bundle"]
                or station.palette_identity(closing) != self.identity
                or station.station_moved(self.fix, closing, translation_m=station.SHOTS_AGREE_M)["moved"]):
            raise ValueError("palette or registration moved during capture")
        groups = []
        for folder, fix in ((self.opening, self.fix), (end, closing)):
            shots = map(json.loads, (folder / "shots.jsonl").read_text().splitlines())
            depth = [row for row in shots if row.get("placed_by") == "depth"]
            if len(depth) != fix.detail["placed_by_depth"] or len(depth) < 2:
                raise ValueError("need overhead depth on the tag at both ends of the tour")
            groups.append(depth)
        return closing, groups

    def _site(self, depth, samples, measured_utc):
        optical, native = overhead_centers(depth, self.installed, self.identity["seat"])
        corners = np.array([s["corners"] for s in samples])
        z = np.median([s["z"] for s in samples], axis=0)
        if not np.max(np.linalg.norm(corners.mean(axis=1) - corners.mean(axis=(0, 1)), axis=1)) <= joint.MAX_RAY_GAP_M:
            raise ValueError("stereo tag centers disagree between headings")
        if not np.ptp(z) <= joint.MAX_RAY_GAP_M:
            raise ValueError("wrist depth estimates disagree")
        return {"binding": self.binding, "measured_utc": measured_utc,
                "optical_center": optical.tolist(), "depth_center": native.tolist(),
                "pixels": np.median([s["corners"] for s in depth], axis=0).tolist(),
                "corners": corners.mean(axis=0).tolist(), "depth_z": float(z.mean()), "depths": z.tolist()}

    def finish(self, *, split=False):
        """Check consensus over the tour. Only the diagnostic pools all observations for scoring."""
        closing, (opening_rows, closing_rows) = self.closing_reference()
        if len(self.samples) != 3 or station.parse_utc(closing.measured_utc) <= station.parse_utc(self.fix.measured_utc):
            raise ValueError("need three stereo headings and a fresh closing fix")
        pooled = self._site(opening_rows + closing_rows, self.samples, closing.measured_utc)
        if not split:
            return pooled
        return (self._site(opening_rows, self.samples[:2], self.fix.measured_utc),
                self._site(closing_rows, self.samples[2:], closing.measured_utc))

    def prior(self):
        bundle = json.loads((register.VISION / "calibration-current.json").read_text())
        k, dist, intr = register._bundle_optics(bundle)
        return {"camera_from_base": self.installed, "k": k, "dist": dist, "run": "installed",
                "size": (intr["width"], intr["height"])}

    def route(self, pose, seed):
        try:
            return checked_path(self.cal, seed, pose)
        except (ValueError, RuntimeError):
            return None


def prepare(ns, repo, run, kin, rig):
    ns.run_started = time.time()
    ns.max_age_s = station.MAX_AGE_S
    opening = run.dir / "opening"
    cli.measure(repo, ns.arm, 8, opening, save_depth=bool(getattr(ns, "palette_headings", None)))
    ns.station = opening / "station.json"
    return Experiment(ns, repo, run, kin, rig)
