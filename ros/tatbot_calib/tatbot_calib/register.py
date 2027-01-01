"""Overhead registration from measured wrist-tag corners and shared owner captures.
Robust PnP and leave-one-view-out checks retain hold/bundle/candidate evidence.
Explicit adoption installs the validated registration; Touch travel retains existing landing semantics."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from tatbot_bridge import capture

from tatbot_calib import geometry


def __getattr__(name):
    return getattr(capture, name)


WORKFLOW = "ros-register"
VISION = Path("~/tatbot-logs/vision").expanduser()
STACK_CALIB = Path("~/tatbot-ros/calib").expanduser()
# The gates a candidate must pass before --adopt installs it. The xArm wrist tags have a 46 mm edge. Pixel
# residual limits are specified at 640 pixels wide and scale with image width (px_scale). Adoption also limits
# how far omitting one hold can move the registration.
MIN_HOLDS = 12
MIN_HOLDS_PER_TAG = 3
MAX_MEDIAN_PX = 2.5
MAX_P95_PX = 6.0
MAX_HOLD_OUT_MM = 5.0
MAX_HOLD_OUT_DEG = 0.5
SETTLE_S = 1.0
SETTLED_RAD = 1e-3      # joints read 0.3 s apart agree this well once a hold has settled (at most 4 s)
# Joints read before and after a capture agree this well while the arm holds: a few counts of the 14-bit joint
# encoders (0.00038 rad a count; a holding arm reads one count apart).
STILL_RAD = 2e-3
# The measured tool is this near its hold once the move has succeeded: within 0.5 mm and 0.1 deg on a run whose
# arm moved, 57-111 mm and 29-70 deg on two whose arm stayed at rest through every hold, a landed arm idling
# until the stack restarted while its Touch moves still succeeded (2026-09-29). Three misses in a row stop the run.
REACHED_M = 0.005
REACHED_DEG = 2.0
MISSES_IN_A_ROW = 3
# Two holds within 3 cm and 15 deg of each other are one view of the tags (choose_holds plans them further apart).
DISTINCT_M = 0.03
DISTINCT_DEG = 15.0
# View planning from a prior camera pose: a tag counts as seen when all its corners project inside the image by
# this margin, its face turns at most this far from the camera, and it spans at least this many pixels.
VIEW_MARGIN_PX = 10.0
VIEW_MAX_ANGLE_DEG = 60.0
VIEW_MIN_SIDE_PX = 14.0
GATE_WIDTH_PX = 640


# VIEW_MIN_SIDE_PX is for 46 mm tags (the R7 cube's, the first wrist target). A smaller tag's gate shrinks with its edge, down to this floor at
# 640 px wide: twice the 8 px a calibration detection needs at 1280 (the hub's 20 mm stickers span about 13 px at
# 640 from the overhead, face-on).
VIEW_GATE_EDGE_M = 0.046
VIEW_MIN_SIDE_FLOOR_PX = 10.0


def px_scale(width) -> float:
    """A pixel gate's factor for an image `width` pixels wide: the gates are stated at GATE_WIDTH_PX."""
    return float(width) / GATE_WIDTH_PX


def view_min_side_px(edge_m: float) -> float:
    """The side a tag with a black edge of `edge_m` must span to count as seen, at GATE_WIDTH_PX."""
    return max(VIEW_MIN_SIDE_FLOOR_PX, VIEW_MIN_SIDE_PX * edge_m / VIEW_GATE_EDGE_M)


def wrist_target(repo: Path, arm: str) -> str:
    """The fiducial target (config/fiducials.json) on the arm's wrist now: its config/workspace.yaml section's
    wrist_target."""
    import yaml

    section = (yaml.safe_load((Path(repo) / "config" / "workspace.yaml").read_text()) or {}).get(arm) or {}
    if not section.get("wrist_target"):
        raise ValueError(f"config/workspace.yaml {arm}: no wrist_target names the tags on its wrist")
    return str(section["wrist_target"])


def placement_model(target) -> str:
    """The placement registration plans for: each tag on its own for a target of several (stickers placed by hand
    need every tag seen from several sides), the seat for one."""
    return "tags" if len(target.ids) > 1 else "seat"


# --- the holds --------------------------------------------------------------------------------------------------
def _hold_pose(xyz, yaw_deg: float, axis: str, tilt_deg: float) -> np.ndarray:
    """TCP pose in the arm base, starting tool-down, then yawing about base z and tilting about base x or y."""
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("z" + axis, [yaw_deg, tilt_deg], degrees=True).as_matrix() @ np.diag([1.0, -1.0, -1.0])
    pose[:3, 3] = xyz
    return pose


# Each grid point takes these tool attitudes in turn: (turn about the tool axis from the arm's own heading,
# base axis tilted about, tilt), degrees. Tilting about base x keeps joint margins better than tilting about base y.
ATTITUDES = ((0.0, "x", 0.0), (30.0, "x", -20.0), (-30.0, "x", 20.0))


def rest_heading_deg(kin) -> float:
    """The tool's heading at the arm's model's rest: its x axis's direction in the base's xy plane, degrees."""
    x_axis = kin.fk(np.asarray(kin.arm_model.rest, float))[:3, 0]
    return math.degrees(math.atan2(x_axis[1], x_axis[0]))


def predicted_views(kin, arm: str, q, camera_from_base, k, dist, target, size) -> dict:
    """Each tag's predicted view at joints q from a prior camera pose: {tag: (seen, face angle deg, side px)}."""
    width, height = size
    margin = VIEW_MARGIN_PX * px_scale(width)
    out = {}
    for tag in target.ids:
        edge_m = target.edge_of(tag)
        camera_from_tag = camera_from_base @ kin.frame(np.asarray(q, float), f"{arm}/wrist_tag{tag}")
        to_camera = -camera_from_tag[:3, 3] / np.linalg.norm(camera_from_tag[:3, 3])
        angle = math.degrees(math.acos(float(np.clip(camera_from_tag[:3, 2] @ to_camera, -1.0, 1.0))))
        pixels = _project(camera_from_base, corner_points(kin, arm, q, tag, edge_m), k, dist)
        side = float(np.mean(np.linalg.norm(pixels - np.roll(pixels, 1, axis=0), axis=1)))
        inside = bool(np.all((pixels >= margin) & (pixels <= np.array([width, height]) - margin)))
        seen = inside and angle <= VIEW_MAX_ANGLE_DEG and side >= view_min_side_px(edge_m) * px_scale(width)
        out[tag] = (seen, angle, side)
    return out


# Turns about the tool axis from the arm's heading: wide enough that each of four tags around the wrist (the hub's,
# 90 deg apart) faces the overhead at some hold; joint 7's window and the joint margin drop the turns it cannot take.
VIEW_TURNS = (-100.0, -75.0, -50.0, -25.0, 0.0, 25.0, 50.0, 75.0, 100.0)
VIEW_TILTS = (("x", 0.0), ("x", 20.0), ("x", -20.0), ("y", 15.0), ("y", -15.0))


class Posture:
    """Whether the arm holds a pose as an inspection view must be held (tatbot_calib.inspect.upright): the pen
    within 30 deg of straight down, each wrist joint within 40 deg of the pen-down joints over the hold
    (pen_down_reference) and the arm's wrist tags (inspect.tag_frames) over the tool mount; with `self_gap`
    (self_guard's for the arm) inspect.VIEW_SELF_MARGIN_M clear of the arm's own bodies, keeping holds clear of the
    arm's own links and the guard's floor; with `keepout_gap` (Clearance.keepout_gap) as far past the guard's
    obstacle clearance from the workspace's keep-outs, which a real stack refuses every way into."""

    def __init__(self, kin, ready, table_z: float, self_gap=None, keepout_gap=None, tags=None):
        from tatbot_calib import inspect

        self.kin, self.ready, self.inspect, self.self_gap = kin, ready, inspect, self_gap
        self.keepout_gap = keepout_gap
        self.rest = np.array(kin.arm_model.rest, float)   # where a run starts
        # the table, z up; pen_down_reference turns the pen through every heading itself, so its yaw is free
        self.page = np.eye(4)
        self.page[2, 3] = table_z
        # the tags that must stand over the tool mount: the registered target's (`tags`), else every wrist tag
        self.tags = [f"{kin.arm}/wrist_tag{tag}" for tag in tags] if tags else inspect.tag_frames(kin)
        self.mount = (inspect.frames_of(kin, self.rest, ("{arm}/tool_mount",)) or [None])[0]
        self.references: dict = {}

    def reference(self, pose: np.ndarray):
        """The pen-down joints over the hold at its height (None where none solves): the planner's IK seed."""
        key = tuple(np.round(pose[:3, 3], 4))
        if key not in self.references:
            self.references[key] = self.inspect.pen_down_reference(
                self.kin, self.ready.solve_ik_seeded, self.page, pose[:2, 3], self.rest, float(pose[2, 3] - self.page[2, 3]))
        return self.references[key]

    def solve(self, pose, seed):
        """The endpoint solved from the preceding hold, when upright and clear of the arm."""
        try:
            q = self.ready.solve_ik_seeded(self.kin, pose, seed)
        except ValueError:
            return None
        return q if self.ok(pose, q) else None

    def travel(self, pose, seed):
        q = self.solve(pose, seed)
        if q is None or not getattr(self, "route", None):
            return q
        reached = self.route(pose, seed)
        return reached if reached is not None and self.ok(pose, reached) else None

    def ok(self, pose: np.ndarray, q) -> bool:
        ref = self.reference(pose)
        if ref is None or not self.inspect.upright(self.kin, q, ref, self.page, self.tags, self.mount):
            return False
        margin = self.inspect.VIEW_SELF_MARGIN_M
        if self.self_gap is not None and float(self.self_gap(q)) < margin:
            return False
        return self.keepout_gap is None or self.keepout_gap(q).distance_m >= margin


def upright_grid(poses, posture: Posture, start, *, verbose=True) -> list[np.ndarray]:
    """Keep the fixed grid's order, seeding each pose from the last accepted joints."""
    kept, q = [], start
    for i, pose in enumerate(poses):
        solved = posture.solve(pose, q)
        if solved is None:
            if verbose:
                print(f"# grid hold {i:02d} dropped: no upright solution clear of the arm and the keep-outs from the "
                      "preceding hold", flush=True)
            continue
        kept.append(pose)
        q = solved
    return kept


def _thin_grid(poses) -> str | None:
    """Why a qualified fixed grid cannot satisfy registration's MIN_HOLDS gate, else None."""
    distinct = len(set(pose_views(poses)))
    if distinct >= MIN_HOLDS:
        return None
    return (f"only {len(poses)} grid holds ({distinct} distinct poses) qualify as upright and clear "
            f"(need {MIN_HOLDS} distinct poses for registration)")


@dataclass
class HoldTour:
    candidates: list
    jacobians: dict
    chosen: list[int]
    posture: Posture

    @property
    def poses(self):
        return [self.candidates[i][0] for i in self.chosen]

    def remaining(self, done, count, sightings, rig):
        """Replan the last quarter once, using observed coverage and the current joints."""
        views = pose_views([s["tcp"] for s in sightings])
        coverage = Counter(tag for tag, _ in {(s["tag"], v) for s, v in zip(sightings, views, strict=True)})
        offered = {tag for _, _, seen in self.candidates for tag in seen}
        thin = sorted(tag for tag in offered if coverage[tag] <= MIN_HOLDS_PER_TAG)
        if not thin:
            return self.poses[done:count]
        print(f"# after {done} holds, sparse tags {thin} at {dict(coverage)} distinct views, "
              f"planning up to {count - done} remaining holds", flush=True)
        tour = _extend_tour(self.candidates, self.jacobians, count, self.posture.travel, rig.joints(),
                            prefix=self.chosen[:done], coverage=coverage)
        return [self.candidates[i][0] for i in tour[done:]]


def capture_poses(poses, tour, sightings, rig):
    """The caller adds each hold's sightings before asking for the next pose."""
    if hasattr(tour, "holds"):   # find_camera.Search plans as it goes
        yield from tour.holds(sightings, rig)
        return
    if tour is None:
        yield from poses
        return
    split = len(poses) - len(poses) // 4
    yield from poses[:split]
    if split < len(poses):
        yield from tour.remaining(split, len(poses), sightings, rig)


def planned_poses(kin, arm: str, prior: dict, target, center_xy, table_z: float, *, heading_deg: float,
                  spread_m: float, heights_m, count: int, ready, posture: Posture, start=None) -> tuple[HoldTour, dict]:
    """Holds chosen for what they measure of the chain (choose_holds) from upright candidates (view_candidates),
    each the next hold of a tour from joints `start` (rest unless given): solved from the hold before it, as the executor solves its way there, it
    must stand upright and clear. Returns (the tour, the 1-sigma it predicts for the tags' placement and the model's
    declared joint offsets, tatbot_calib.chain.predicted_sigma)."""
    from tatbot_calib import chain

    candidates = view_candidates(kin, arm, prior, target, center_xy, table_z, heading_deg=heading_deg,
                                 spread_m=spread_m, heights_m=heights_m, ready=ready, posture=posture)
    jacobians = {}
    tour = choose_holds(kin, arm, prior, target, candidates, count, jacobians, reach=posture.travel,
                        start=np.array(kin.arm_model.rest if start is None else start, float))
    sigma = (chain.predicted_sigma([jacobians[i] for i in tour], len(kin.arm_model.calibrated_offsets)) if tour
             else {"dq_mrad": None, "seat_mm": None})
    return HoldTour(candidates, jacobians, tour, posture), sigma


def view_candidates(kin, arm: str, prior: dict, target, center_xy, table_z: float, *, heading_deg: float,
                    spread_m: float, heights_m, ready, posture: Posture) -> list[tuple[np.ndarray, np.ndarray, dict[int, float]]]:
    """Every pose of a 4x4 grid at each height, five turns of the tool about its axis and five tilts that the arm
    holds upright (`posture`, solved from the pen-down joints over it) with 0.15 rad of joint margin and that shows
    at least one tag (predicted_views): (pose, joints, visible tag IDs mapped to a projected size score)."""
    out = []
    offsets = np.linspace(-spread_m, spread_m, 4)
    grid = ((center_xy[0] + dx, center_xy[1] + dy, table_z + h) for dx in offsets for dy in offsets for h in heights_m)
    for xyz, turn, (axis, tilt) in itertools.product(grid, VIEW_TURNS, VIEW_TILTS):
        pose = _hold_pose(xyz, heading_deg + turn, axis, tilt)
        seed = posture.reference(pose)
        if seed is None:
            continue
        try:
            q = ready.solve_ik_seeded(kin, pose, seed)
        except ValueError:
            continue
        r = kin.revolute
        if float(np.min(np.minimum(q[r] - kin.lower[r], kin.upper[r] - q[r]))) < 0.15 or not posture.ok(pose, q):
            continue
        views = predicted_views(kin, arm, q, prior["camera_from_base"], prior["k"], prior["dist"], target,
                                prior["size"])
        # Prefer large, front-facing tags when a predicted sighting repeatedly fails to materialize.
        seen = {tag: side * math.cos(math.radians(angle)) for tag, (ok, angle, side) in views.items() if ok}
        if seen:
            out.append((pose, q, seen))
    return out


def choose_holds(kin, arm: str, prior: dict, target, candidates, count: int, jacobians: dict, *, reach=None,
                 start=None) -> list[int]:
    """Greedily the candidate that most raises the log determinant of what the holds tell the chain
    (tatbot_calib.chain.information: the camera, the tags' placement and the model's declared joint offsets,
    linearised at the prior's camera), among those at least DISTINCT_M or DISTINCT_DEG from every hold chosen.
    Returns candidate indices; `jacobians` keeps each one's rows.

    With `reach` (Posture.solve: the joints that hold a pose, solved from given joints, or None) each choice is also
    the tour's next hold from `start`: the most informative candidate the arm reaches upright and clear from the hold
    before, the indices in the order to drive them. Solved from a neighbour a quarter turn away about the tool, the
    seven joints often land on another branch: a tour of the hub's 27 best holds by nearness kept 13 to 19, and a cap
    of 40 tries per hold stopped the ros node's tour at 10 where this one planned 27 (2026-12-18)."""
    from tatbot_calib import chain

    c = chain.Chain(kin, arm, target)
    for i, (_, q, seen) in enumerate(candidates):
        jacobians[i] = chain.information(c, prior["k"], prior["dist"], prior["camera_from_base"], q, seen,
                                         seat=placement_model(target))
    return _extend_tour(candidates, jacobians, count, reach, start)


def _extend_tour(candidates, jacobians, count, reach, start, *, prefix=(), coverage=None):
    """Keep the executed prefix, its distinctness and information, and solve each next pose in order."""
    chosen = list(prefix)
    if not jacobians:
        return chosen
    row = {i: n for n, i in enumerate(jacobians)}
    poses = np.array([candidates[i][0] for i in jacobians], float)
    told = np.array([j.T @ j for j in jacobians.values()])   # what each candidate would tell
    info = np.eye(told.shape[1]) * 1e-9
    open_ = np.ones(len(row), bool)   # another view than every hold chosen
    for i in chosen:
        info += told[row[i]]
        open_ &= _another_view(poses[row[i]], poses)

    def priority(i, gain):
        if coverage is None:
            return gain
        seen = candidates[i][2]
        thin = [t for t in seen if coverage[t] <= MIN_HOLDS_PER_TAG]
        # A tag seen once or twice is left out of the fit. Allow a spare for a missed detection.
        return (sum(0 < coverage[t] < MIN_HOLDS_PER_TAG for t in thin),
                sum(seen[t] for t in thin), gain)

    q = start
    while len(chosen) < count:
        gains = np.linalg.slogdet(info + told[open_])[1]
        pending = [i for i, free in zip(jacobians, open_, strict=True) if free]
        ranked = [i for i, _ in sorted(zip(pending, gains, strict=True), key=lambda at: priority(*at), reverse=True)]
        best = None
        for i in ranked if reach else ranked[:1]:
            q_next = reach(candidates[i][0], q) if reach else None
            if reach is None or q_next is not None:
                best, q = i, q_next
                break
        if best is None:
            break
        chosen.append(best)
        if coverage is not None:
            coverage.update(candidates[best][2].keys())
        info = info + told[row[best]]
        open_ &= _another_view(poses[row[best]], poses)
    return chosen


def self_guard(repo: Path, kin):
    """The guard of the arm's clearance from itself (motion.yaml `collision`), its rest its landed pose. Its own
    bodies alone: where the arm stands does not enter, so the nominal place serves before its first registration
    (the xArm's, 2026-11-08), and an arm the installed stack.yaml does not drive is guarded all the same."""
    from tatbot_motion import load_motion
    from tatbot_motion.collision import Guard

    return Guard.from_registrations(repo, {kin.arm: np.eye(4)}, load_motion(), {kin.arm: kin.arm_model.rest})


def workspace_keepouts(repo: Path, stack: dict, arm: str, base_from_optical=None) -> tuple[list, float | None, str]:
    """The workspace keep-outs a real stack keeps `arm` out of (tatbot_motion.collision.keepouts_spec on hardware
    real, as tatbot_calib.program plans): a registration drives the rig's arm while the installed stack.yaml says
    mock, and the executor refuses every way into them. stack.yaml `keepouts` still decides, none included. Returns
    (the parts in the arm's base as load_keepouts gives them, the spec's `table_top_z_m` or None, a line saying
    which). A spec that is named but does not load, or stands in another arm's base, raises, as it stops a stack."""
    import yaml
    from tatbot_motion.collision import keepouts_spec, load_keepouts

    spec = keepouts_spec({**stack, "hardware": "real"})
    if spec is None:
        return [], None, "no workspace keep-outs (stack.yaml keepouts says none)"
    path = Path(spec).expanduser()
    path = path if path.is_absolute() else repo / path
    frame_arm, parts = load_keepouts(path, repo=repo, base_from_optical=base_from_optical)
    if frame_arm != arm:
        raise ValueError(f"{path}: its keep-outs stand in the {frame_arm} arm's base, not the {arm} arm's")
    table = (yaml.safe_load(path.read_text()) or {}).get("table_top_z_m")
    return parts, None if table is None else float(table), f"{len(parts)} workspace keep-outs ({path.name})"


class Clearance:
    """A hold's distance from the workspace's keep-outs (workspace_keepouts' parts, in the arm's base, where
    self_guard's scene stands the arm): every body but the fixed base, which the executor leaves out too, and the
    tool included, so a hold also keeps its pen off them."""

    def __init__(self, guard, arm: str, parts: list):
        from tatbot_motion.collision import FIXED_BODIES

        self.guard, self.arm, self.parts = guard, arm, list(parts)
        self.skip = (*FIXED_BODIES, "tattoo_needle")   # as the guard's check_tool: the tool's capsules hold the needle

    def keepout_gap(self, q):
        """The nearest keep-out at joints q past the guard's obstacle clearance (collision.Gap; m, negative under
        it; body_b names the keep-out). Infinite with none."""
        from tatbot_motion.collision import Gap

        gaps = self.guard.scene.parts_clearances(self.arm, [np.asarray(q, float)], self.parts, skip=self.skip)
        if not gaps:
            return Gap(float("inf"), "", "")
        near = min(gaps.values(), key=lambda gap: gap.distance_m)
        return Gap(near.distance_m - self.guard.obstacle_margin_m, near.body_a, near.body_b, None, near.raw_m)


def berth_from(clearance: Clearance, camera: list, berth_m: float, margin_m: float):
    """`clearance.keepout_gap` that also keeps the arm `berth_m` off the overhead camera's housing (collision's
    camera_housing). A hold passes at `margin_m` past its clearances, so the housing's gap reads that at the berth."""
    from tatbot_motion.collision import Gap

    head = Clearance(clearance.guard, clearance.arm, camera)

    def gap(q):
        near, own = clearance.keepout_gap(q), head.keepout_gap(q)
        own = Gap(own.raw_m - berth_m + margin_m, own.body_a, own.body_b, None, own.raw_m)
        return min(near, own, key=lambda g: g.distance_m)

    return gap


def run_path(value: str) -> Path:
    """An earlier ros-register run's directory, from the directory or its run id."""
    run = Path(value).expanduser()
    return run if run.is_dir() else Path("~/tatbot-logs").expanduser() / WORKFLOW / value


def _bundle_optics(bundle: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    optics = bundle["cameras"][capture.COLOR]
    intr = optics["intrinsics"]
    k = np.array([[intr["fx"], 0.0, intr["cx"]], [0.0, intr["fy"], intr["cy"]], [0.0, 0.0, 1.0]], float)
    return k, np.asarray(optics["distortion"]["coefficients"], float), intr


def load_prior(value: str) -> dict:
    """A prior camera pose from an earlier ros-register run (its directory or run id): its fit and bundle."""
    run = run_path(value)
    report = json.loads((run / "report.json").read_text())
    k, dist, intr = _bundle_optics(json.loads((run / "calibration.json").read_text()))
    return {"camera_from_base": np.asarray(report["camera_from_base"], float), "k": k, "run": run.name,
            "dist": dist, "size": (intr["width"], intr["height"])}


# A prior from the tags the arm shows at rest: a few frames of one pose, good to a centimetre or two, which is all
# view planning needs. Refused past this median corner residual (a tag taken for another, the arm moving).
REST_SHOTS = 5
REST_MAX_MEDIAN_PX = 3.0


def rest_prior(arm: str, repo: Path, kin, target, detector, rig, *, run=None) -> dict | None:
    """A prior camera pose from the wrist tags the overhead sees where the arm stands now, moving nothing: what an
    earlier run's fit gives, without assuming the camera, the arm or the table stayed where that run found them.
    2026-10-05: a re-layout's holds planned from the old fit and a fixed grid saw the tags at 11 of 27 holds; this
    prior, then a script beside the run logs, planned 40 that saw them at 38. None when too few tags show."""
    def note(message):
        print(f"# rest prior: {message}", flush=True)
        if run is not None:
            run.event("rest_prior", message=message)

    camera = capture.Camera(repo)
    try:
        q0 = rig.joints()
        shots = [camera.capture(time.time_ns()) for _ in range(REST_SHOTS)]
        q1 = rig.joints()
    finally:
        camera.close()
    if float(np.max(np.abs(q1 - q0))) > STILL_RAD:
        note("the arm moved during its frames")
        return None
    q = (q0 + q1) / 2.0
    intrinsics = capture.intrinsics_of(shots[0]["metadata"])
    k, dist = capture.k_dist(intrinsics)
    sightings = [{"hold": i, "tag": int(d.tag_id), "pixels": np.asarray(d.corners_px, float),
                  "points": corner_points(kin, arm, q, int(d.tag_id), target.edge_of(int(d.tag_id)))}
                 for i, shot in enumerate(shots) for d in detector.detect(capture.COLOR, shot["image"], shot["stamp_ns"])]
    if len({s["tag"] for s in sightings}) < 1 or len(sightings) < 3:
        note(f"{len(sightings)} tag sightings in {REST_SHOTS} frames at rest")
        return None
    try:
        camera_from_base, kept = solve(sightings, k, dist)
    except RuntimeError as error:
        note(str(error))
        return None
    median = float(np.median(residuals(camera_from_base, kept, k, dist)))
    camera_in_base = np.linalg.inv(camera_from_base)[:3, 3]
    note(f"tags {sorted({s['tag'] for s in kept})} in {len(kept)} sightings, {median:.2f} px; the "
         f"camera at {np.round(camera_in_base, 3).tolist()} m in {arm}/base_link")
    if median > REST_MAX_MEDIAN_PX * px_scale(intrinsics["width"]):
        return None
    return {"camera_from_base": camera_from_base, "k": k, "dist": dist, "run": "the rest pose",
            "size": (intrinsics["width"], intrinsics["height"])}


def hold_poses(center_xy, table_z: float, *, heading_deg: float = 0.0, spread_m: float = 0.07,
               heights_m=(0.12, 0.17)) -> list[np.ndarray]:
    """TCP poses in the arm base: a 3x3 grid around `center_xy`, alternately at each height over the table,
    the tool pointing down (URDF rpy pi 0 yaw) at the arm's heading and turned or tilted a little, three
    attitudes per point, visited in a serpentine so consecutive holds are near each other."""
    poses = []
    offsets = (-spread_m, 0.0, spread_m)
    for row, dx in enumerate(offsets):
        for col, dy in enumerate(offsets if row % 2 == 0 else offsets[::-1]):
            height = heights_m[(row * 3 + col) % len(heights_m)]
            xyz = (center_xy[0] + dx, center_xy[1] + dy, table_z + height)
            for turn, axis, tilt in ATTITUDES:
                poses.append(_hold_pose(xyz, heading_deg + turn, axis, tilt))
    return poses


# --- the bundle -------------------------------------------------------------------------------------------------
MODELS = {"BrownConrady": "brown_conrady", "None": "none"}


def draft_bundle(metadata: dict, depth_profile: dict | None) -> dict:
    """A D555-only camera bundle in the colour camera's own frame: both entries at identity with the colour
    optics the owner aligned depth to, as `finalize-calibration` expects (bundle_id left empty)."""
    intrinsics = capture.intrinsics_of(metadata)
    model = MODELS.get(intrinsics["distortion_model"])
    if model is None:
        raise ValueError(f"{capture.COLOR}: unsupported distortion model {intrinsics['distortion_model']!r}")
    optics = {"width": int(intrinsics["width"]), "height": int(intrinsics["height"]),
              "fx": intrinsics["fx"], "fy": intrinsics["fy"], "cx": intrinsics["ppx"], "cy": intrinsics["ppy"]}
    identity = {"rotation": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "translation_m": [0.0, 0.0, 0.0]}
    serial = str(metadata["attributes"].get("device_serial", ""))
    note = {"method": "d555_native_optics", "world": "the D555 colour optical frame",
            "device_serial": serial}
    # The bus carries colour as JPEG and says so by relabelling the profile (rgb8) and keeping the camera's own
    # format in bus_source_format; the bundle binds the stream the owner opens, so it takes the camera's own.
    color_profile = dict(metadata["profile"], format=metadata["attributes"].get("bus_source_format",
                                                                               metadata["profile"]["format"]))
    depth = dict(depth_profile or {**color_profile, "stream": "depth", "format": "z16"})

    def entry(name, profile, extra):
        return {"sensor_name": name, "profile": profile, "intrinsics": dict(optics),
                "distortion": {"model": model, "coefficients": list(intrinsics["distortion_coefficients"])},
                "world_from_camera": identity, "depth_to_color": None, "metadata": {**note, **extra}}

    return {"schema_version": 1, "bundle_id": "", "world_frame": capture.WORLD_FRAME,
            "cameras": {capture.COLOR: entry(capture.COLOR, color_profile, {}),
                        capture.DEPTH: entry(capture.DEPTH, depth, {"geometry": f"depth_aligned_to_{capture.COLOR}"})}}


def reusable(bundle: dict, draft: dict) -> bool:
    """An installed D555 bundle still describes the camera: same world, profiles, lens model, coefficients and
    device (thermal focal drift is not a new camera; docs/vision.md)."""
    try:
        if bundle.get("world_frame") != capture.WORLD_FRAME or set(bundle["cameras"]) != {capture.COLOR, capture.DEPTH}:
            return False
        for name in (capture.COLOR, capture.DEPTH):
            have, want = bundle["cameras"][name], draft["cameras"][name]
            if (have["profile"] != want["profile"] or have["distortion"]["model"] != want["distortion"]["model"]
                    or not np.allclose(have["distortion"]["coefficients"], want["distortion"]["coefficients"],
                                       rtol=0, atol=1e-6)
                    or (have["intrinsics"]["width"], have["intrinsics"]["height"])
                    != (want["intrinsics"]["width"], want["intrinsics"]["height"])
                    or have.get("metadata", {}).get("device_serial") != want["metadata"]["device_serial"]):
                return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def visiond_binary() -> Path:
    """The tatbot-visiond that stamps bundle ids: $TATBOT_VISIOND, else the newest release on this node."""
    if os.environ.get("TATBOT_VISIOND"):
        return Path(os.environ["TATBOT_VISIOND"]).expanduser()
    releases = sorted(Path("~/.local/share/tatbot/releases").expanduser().glob("*/bin/tatbot-visiond"),
                      key=lambda p: p.stat().st_mtime)
    if not releases:
        raise RuntimeError("no tatbot-visiond release on this node to stamp the bundle id (set TATBOT_VISIOND)")
    return releases[-1]


def finalize(draft: dict, run_dir: Path) -> dict:
    (run_dir / "bundle-draft.json").write_text(json.dumps(draft, indent=2) + "\n")
    visiond = visiond_binary()
    final = run_dir / "calibration.json"
    subprocess.run([str(visiond), "finalize-calibration", str(run_dir / "bundle-draft.json"), "--output", str(final)],
                   check=True)
    subprocess.run([str(visiond), "validate-calibration", str(final)], check=True)
    return json.loads(final.read_text())


# --- the solve --------------------------------------------------------------------------------------------------
def corner_points(kin, arm: str, q, tag_id: int, edge_m: float) -> np.ndarray:
    """The tag's four corners (TL, TR, BR, BL; fiducials.geometry) in the arm base at joints q."""
    from fiducials import tag_model_corners

    base_from_tag = kin.frame(np.asarray(q, float), f"{arm}/wrist_tag{tag_id}")
    model = np.c_[tag_model_corners(edge_m), np.ones(4)]
    return (base_from_tag @ model.T).T[:, :3]


def _project(camera_from_base: np.ndarray, points: np.ndarray, k, dist) -> np.ndarray:
    points = np.asarray(points, float).reshape(-1, 3)
    return geometry.project(points @ camera_from_base[:3, :3].T + camera_from_base[:3, 3], k, dist)


def _pnp(points: np.ndarray, pixels: np.ndarray, k, dist, guess: np.ndarray | None = None) -> np.ndarray:
    import cv2

    if guess is None:
        ok, rvec, tvec = cv2.solvePnP(points, pixels, k, dist, flags=cv2.SOLVEPNP_SQPNP)
    else:
        rvec0, _ = cv2.Rodrigues(guess[:3, :3])
        ok, rvec, tvec = cv2.solvePnP(points, pixels, k, dist, rvec0.copy(), guess[:3, 3].reshape(3, 1).copy(),
                                      useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("PnP found no camera pose")
    rvec, tvec = cv2.solvePnPRefineLM(points, pixels, k, dist, rvec, tvec)
    out = np.eye(4)
    out[:3, :3] = cv2.Rodrigues(rvec)[0]
    out[:3, 3] = tvec.ravel()
    return out


def solve(sightings: list[dict], k, dist) -> tuple[np.ndarray, list[dict]]:
    """camera <- arm base from every sighting's four corners; a sighting whose worst corner lies past
    max(3 px, 4x the median) is dropped and the fit repeated until none is. Returns (camera_from_base, kept)."""
    kept = list(sightings)
    camera_from_base = None
    for _ in range(10):
        if len(kept) < 3:
            raise RuntimeError(f"{len(kept)} tag sightings are too few to place the camera")
        points = np.concatenate([s["points"] for s in kept])
        pixels = np.concatenate([s["pixels"] for s in kept])
        camera_from_base = _pnp(points, pixels, k, dist, camera_from_base)
        worst = np.array([np.max(np.linalg.norm(_project(camera_from_base, s["points"], k, dist) - s["pixels"],
                                                axis=1)) for s in kept])
        limit = max(3.0, 4.0 * float(np.median(worst)))
        if not np.any(worst > limit):
            return camera_from_base, kept
        kept = [s for s, w in zip(kept, worst, strict=True) if w <= limit]
    return camera_from_base, kept


def solve_supported(sightings: list[dict], k, dist) -> tuple[np.ndarray, list[dict], dict[str, int]]:
    """`solve` without the tags seen from fewer than MIN_HOLDS_PER_TAG distinct poses, whose place on the wrist nothing
    checks: (camera_from_base, kept, {tag left out: its poses}). One glimpse of a tag refused 17 of 33 tours; 16
    solved again without theirs passed every other gate and moved the camera 0.6 mm at most. When every tag is that
    thin they all stay, for the gates to refuse."""
    left_out = {}
    while True:
        camera_from_base, kept = solve(sightings, k, dist)
        poses = Counter(tag for tag, _ in {(s["tag"], _view(s)) for s in kept})
        thin = {tag: n for tag, n in poses.items() if n < MIN_HOLDS_PER_TAG}
        if not thin or len(thin) == len(poses):
            return camera_from_base, kept, left_out
        left_out.update((str(tag), n) for tag, n in sorted(thin.items()))
        sightings = [s for s in sightings if s["tag"] not in thin]


def residuals(camera_from_base: np.ndarray, sightings: list[dict], k, dist) -> np.ndarray:
    return np.concatenate([np.linalg.norm(_project(camera_from_base, s["points"], k, dist) - s["pixels"], axis=1)
                           for s in sightings])


def off_hold(kin, q, pose: np.ndarray) -> str | None:
    """Why the arm at joints q is not at its hold `pose` (the measured tool over REACHED_M or REACHED_DEG from it),
    else None."""
    tcp = kin.fk(np.asarray(q, float))
    mm, deg = float(np.linalg.norm(tcp[:3, 3] - pose[:3, 3])) * 1000.0, geometry.turn_deg(tcp, pose)
    if mm <= REACHED_M * 1000.0 and deg <= REACHED_DEG:
        return None
    return f"the arm is {mm:.1f} mm and {deg:.1f} deg from the hold after a move that succeeded"


def _another_view(pose, others) -> np.ndarray:
    """Which of a stack of poses stand at least DISTINCT_M or DISTINCT_DEG from `pose`."""
    return ((np.linalg.norm(others[:, :3, 3] - pose[:3, 3], axis=1) >= DISTINCT_M)
            | (geometry.turn_deg(pose, others) >= DISTINCT_DEG))


def pose_views(poses) -> list[int]:
    """Each pose's view: that of the first earlier pose within DISTINCT_M and DISTINCT_DEG of it, else a new one."""
    firsts, views = [], []
    for pose in poses:
        same = np.flatnonzero(~_another_view(pose, np.array(firsts))) if firsts else []
        views.append(int(same[0]) if len(same) else len(firsts))
        if not len(same):
            firsts.append(pose)
    return views


def _view(sighting: dict) -> int:
    return sighting.get("view", sighting["hold"])


def hold_out(sightings: list[dict], camera_from_base: np.ndarray, k, dist, site=None) -> dict:
    """Each view left out in turn (a sighting's "view" from fit's pose_views, else its hold): how far its absence
    moves the arm base in the world (mm, deg)."""
    moves, errors = [], []
    for view in sorted({_view(s) for s in sightings}):
        rest = [s for s in sightings if _view(s) != view]
        if len({_view(s) for s in rest}) < MIN_HOLDS - 1:
            continue
        other, retained = solve(rest, k, dist)
        if site is not None:
            from tatbot_calib import joint_registration
            other = joint_registration.solve(retained, k, dist, other, site)
        errors.extend(residuals(other, [s for s in sightings if _view(s) == view], k, dist))
        moves.append({"view": view, "holds": sorted({s["hold"] for s in sightings if _view(s) == view}),
                      "mm": float(np.linalg.norm(other[:3, 3] - camera_from_base[:3, 3]) * 1000),
                      "deg": geometry.turn_deg(other, camera_from_base)})
    return {"views": len(moves), "corners": len(errors),
            "median_px": float(np.median(errors)) if errors else None,
            "p95_px": float(np.percentile(errors, 95)) if errors else None,
            "max_mm": max((m["mm"] for m in moves), default=None),
            "max_deg": max((m["deg"] for m in moves), default=None), "each": moves}


def gates(report: dict) -> list[str]:
    fit, out = report["fit"], report["hold_out"]
    why = []
    if fit["poses"] < MIN_HOLDS:
        why.append(f"{fit['holds']} holds at {fit['poses']} distinct poses saw tags (need {MIN_HOLDS} poses, "
                   f"{DISTINCT_M * 100:.0f} cm or {DISTINCT_DEG:.0f} deg apart)")
    thin = [tag for tag, row in report["per_tag"].items() if 0 < row["poses"] < MIN_HOLDS_PER_TAG]
    if thin:
        why.append(f"tags {thin} were each seen at fewer than {MIN_HOLDS_PER_TAG} distinct poses")
    scale = px_scale(fit.get("width_px", GATE_WIDTH_PX))
    if fit["median_px"] > MAX_MEDIAN_PX * scale or fit["p95_px"] > MAX_P95_PX * scale:
        why.append(f"corner residual median {fit['median_px']:.2f} px / p95 {fit['p95_px']:.2f} px "
                   f"(at most {MAX_MEDIAN_PX * scale:g} / {MAX_P95_PX * scale:g})")
    if out["max_mm"] is None or out["max_mm"] > MAX_HOLD_OUT_MM or out["max_deg"] > MAX_HOLD_OUT_DEG:
        why.append(f"one view moves the registration {out['max_mm']} mm / {out['max_deg']} deg "
                   f"(at most {MAX_HOLD_OUT_MM} / {MAX_HOLD_OUT_DEG})")
    return why


def registration_record(arm: str, bundle: dict, bundle_path: Path, world_from_base: np.ndarray,
                        root_from_base: np.ndarray, report: dict, run_id: str) -> dict:
    world_from_root = world_from_base @ np.linalg.inv(root_from_base)
    fit = report["fit"]
    return {"schema": "tatbot.arm-registration/1", "arm": arm, "arm_label": arm,
            "calibration_id": bundle["bundle_id"],
            "camera_bundle_sha256": hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
            "camera_bundle_path": str(bundle_path),
            "frames": {"world_from_root": "D555 colour optical frame <- URDF root (historical key world_from_base)",
                       "world_from_arm_base": f"D555 colour optical frame <- {arm}/base_link"},
            "world_from_root": world_from_root.tolist(), "root_from_arm_base": root_from_base.tolist(),
            "world_from_arm_base": world_from_base.tolist(),
            "fit": {"observations": fit["sightings"], "distinct_poses": fit["poses"], "median_px": fit["median_px"],
                    "max_px": fit["max_px"], "p95_px": fit["p95_px"]},
            "withheld": {"observations": 0, "median_px": None, "max_px": None},
            "hold_out": {k: v for k, v in report["hold_out"].items() if k != "each"},
            "per_camera": {capture.COLOR: {"fit_observations": fit["sightings"], "median_px": fit["median_px"],
                                   "max_px": fit["max_px"]}},
            "per_tag": report["per_tag"], "leave_one_camera_out": {}, "camera_calibration_frozen": True,
            "rig": {"capture": run_id, "note": "one fixed camera (the D555) at its own frame; the measured wrist "
                                               "tag layout held; the camera's optics as it reports them"}}


def install(path: Path, destination: Path, replaced: Path) -> None:
    """Install `path` as `destination`, keeping what it replaces under `replaced`."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        replaced.mkdir(parents=True, exist_ok=True)
        shutil.copy2(destination, replaced / destination.name)
    temporary = destination.with_suffix(destination.suffix + ".next")
    shutil.copy2(path, temporary)
    temporary.replace(destination)


def install_registration(candidate: Path, arm: str) -> list[str]:
    """Install both copies of the arm registration and back up each under the run's replaced/<directory>/."""
    done = []
    for directory in (VISION, STACK_CALIB):
        destination = directory / f"arm-registration-{arm}-current.json"
        install(candidate, destination, candidate.parent / "replaced" / directory.name)
        done.append(str(destination))
    return done


def adopt(run_dir: Path, arm: str, reused_bundle: bool) -> list[str]:
    """Install a new camera bundle, if any, before its arm registration."""
    done = []
    if not reused_bundle:
        bundle = VISION / "calibration-current.json"
        install(run_dir / "calibration.json", bundle, run_dir / "replaced")
        done.append(str(bundle))
    return done + install_registration(run_dir / f"arm-registration-{arm}.json", arm)


def _validate_options(parser, ns):
    grid = ("center", "table_z", "spread", "heights", "max_holds", "prior", "holds")
    if trial := ns.inclination_test:
        if (ns.approach_test or ns.palette_headings or not 2 <= len(trial) <= 5
                or any(not v.isdecimal() for v in trial[1:])):
            parser.error("--inclination-test needs RUN and 1–4 hold numbers without other tests")
        ns.approach_test = "inclination"
    offsets = ns.palette_offsets_mm
    if offsets and (len(offsets) != 2 * len(ns.palette_headings or []) or any(
        x*x + y*y > 35**2 for x, y in zip(offsets[::2], offsets[1::2], strict=True)
    )):
        parser.error("--palette-offsets-mm needs one X Y pair within 35 mm per heading")
    heights = ns.palette_heights_mm
    if heights and (len(heights) != len(ns.palette_headings or []) or not all(80 <= h <= 125 for h in heights)):
        parser.error("--palette-heights-mm needs one height in [80,125] per --palette-headings entry")
    if ns.palette_headings:
        h = ns.palette_headings
        if ns.approach_test or not 2 <= len(h) <= 12 or any(abs(y) > 180 for y in h) or len({y % 360 for y in h}) < 2:
            parser.error("--palette-headings needs 2–12 angles in [-180,180], two distinct, without --approach-test")
        ns.approach_test = "palette"
    if ns.approach_test and (not ns.joint or ns.adopt or ns.verify or
                             any(getattr(ns, name) != parser.get_default(name) for name in grid)):
        parser.error("--approach-test or --palette-headings requires joint mode without adoption, verification or grid options")
    if ns.verify and (not ns.joint or ns.dry_run):
        parser.error("--verify requires live joint registration")
    if ns.find and (ns.joint or ns.prior in ("", "rest") or ns.cover_tags or
                    any(getattr(ns, name) != parser.get_default(name) for name in ("center", "spread", "heights"))):
        parser.error("--find plans the holds itself: it needs the last registration as --prior, no grid and no --joint")

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="register", description=__doc__.split("\n\n")[0])
    parser.set_defaults(arm="xarm")
    parser.add_argument("--center", type=float, nargs=2, metavar=("X", "Y"), default=None,
                        help="the grid's centre in <arm>/base_link, m (default: reachable views over the measured table)")
    parser.add_argument("--table-z", dest="table_z", type=float, default=None,
                        help="the table's height in <arm>/base_link, m (default: the workspace keep-outs' "
                             "table_top_z_m, else the configured page's)")
    parser.add_argument("--spread", type=float, default=0.07, help="grid half-width, m")
    parser.add_argument("--heights", type=float, nargs="+", default=[0.12, 0.17], help="tool heights over the table, m")
    parser.add_argument("--max-holds", dest="max_holds", type=int, default=0, help="stop after this many (0: all)")
    parser.add_argument("--prior", default="",
                        help="rest (the wrist tags the camera sees where the arm stands, no motion) or an earlier "
                             "ros-register run (directory or run id) whose fit plans the holds: upright ones, chosen "
                             "for what they measure of the camera, the tags' seat and the model's declared joint offsets")
    parser.add_argument("--find", action="store_true",
                        help="find the camera first, then plan the holds around it: --prior is where it was last")
    parser.add_argument("--cover-tags", action="store_true", help="prioritize sparse tag coverage late in the tour")
    parser.add_argument("--holds", type=int, default=27, help="with --prior: how many holds to plan")
    parser.add_argument("--adopt", action="store_true", help="install the result when it passes the gates")
    parser.add_argument("--dry-run", dest="dry_run", action="store_true",
                        help="plan and reach-check the holds, move nothing")
    parser.add_argument("--joint", action="store_true")
    parser.add_argument("--palette-offsets-mm", type=int, nargs="+")
    parser.add_argument("--palette-heights-mm", type=int, nargs="+")
    parser.add_argument("--palette-headings", type=int, nargs="+")
    parser.add_argument("--inclination-test", nargs="+")
    parser.add_argument("--approach-test", choices=("upright", "tilted", "paired-wrist"))
    parser.add_argument("--verify", default="")
    parser.add_argument("--tool", default="")
    ns = parser.parse_args(argv)
    _validate_options(parser, ns)

    from tatbot_description import names, repo_root, robot_description
    repo = repo_root()
    capture._lib(repo)
    import tatbot_runlog
    from fiducials import load_inventory
    from fiducials.detector import DetectorConfig, FiducialDetector
    from tatbot_motion import Kinematics

    from tatbot_calib import ready
    from tatbot_calib.cli import _stack
    from tatbot_calib.program import Rig

    stack = _stack(repo)
    fixed = stack["page"]["fixed"][ns.arm]["xyz"]
    center = ns.center
    kin = Kinematics(robot_description(None, arms=(ns.arm,)), ns.arm)   # the nominal mount: world = URDF root
    root_from_base = np.linalg.inv(kin.frame(np.zeros(kin.n), names.WORLD))
    inventory = load_inventory(repo / "config" / "fiducials.json")
    target_name = wrist_target(repo, ns.arm)
    target = inventory.target(target_name)
    # Twice the size and a wider cell margin: with neither, 2026-12-31's first holds showed the wrist's stickers and
    # none was read, and the search took that for a camera that had moved. Over three earlier tours they read 4 to 15%
    # more stickers, every one of them kept by the fit, which moved 0.2 mm at most.
    detector = FiducialDetector.from_inventory(
        inventory, DetectorConfig(scale=2.0, cell_margin=0.30, min_side_px=8.0, refinement="edges"), target=target_name)

    workflow = "ros-approach" if ns.approach_test else WORKFLOW
    run = tatbot_runlog.init(workflow, meta={"arm": ns.arm, "dry_run": ns.dry_run},
                             attach_logging=False, argv=["tatbot_calib", "register", *(argv or sys.argv[1:])])
    code = 1
    try:
        keepouts = workspace_keepouts(repo, stack, ns.arm)
        table_z = default_table_z(ns.table_z, keepouts[1], fixed[2])
        # Reuse the connection for the rest frames and holds. Reopening after a zenoh close timeout can fail.
        rig = Rig(ns.arm) if ns.prior == "rest" or not ns.dry_run else None
        try:
            if ns.joint:
                from tatbot_calib import joint_capture, joint_registration
                ns.experiment = joint_capture.prepare(ns, repo, run, kin, rig)
                if ns.approach_test:
                    from tatbot_calib import approach
                    code = approach.run(ns, ns.experiment, detector)
                    return code
                if ns.verify:
                    code = joint_registration.validate(ns, run, ns.experiment)
                    return code
            result = _main(ns, run, repo, kin, root_from_base, target, detector, ready, rig, center, table_z,
                           keepouts=keepouts, stack=stack)
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            if not ns.joint:
                raise
            print(json.dumps({"ok": False, "run_dir": str(run.dir), "why": [str(error)]}))
            code = 3
            return code
        finally:
            if rig is not None:
                rig.close()
        code = result
    finally:
        run.finalize(code, status="ok" if code == 0 else "fail")
    return code


def default_table_z(given: float | None, keepouts_table: float | None, page_z: float) -> float:
    """The table the holds stand over: --table-z, else the table top the workspace keep-outs measured, else the
    configured fixed page's height. The fixed page is a mock's, nominal and in the air (150 mm over the base's
    plate); after the rig's 2026-12-04 gantry move holds over it (270-320 mm up) saw no tag and went into the
    light's keep-out, while those 50 mm under to 110 mm over the plate saw the tags."""
    if given is not None:
        return float(given)
    return float(keepouts_table if keepouts_table is not None else page_z)


def _grid_centers(parts, spread, fallback):
    """Keep the entire axis-aligned search square on a possibly rotated table."""
    table = next((part for part in parts if part[0] == "lower_table_top"), None)
    if table is None:
        return [fallback]
    _, _, origin, size, rotation = table
    axes = rotation[:2, :2]
    room = np.asarray(size[:2]) / 2 - np.abs(axes.T) @ np.full(2, abs(spread))
    if np.any(room < 0):
        raise ValueError("registration grid exceeds the table footprint: reduce --spread")
    return [origin[:2] + axes @ (room * fractions)
            for fractions in itertools.product((0., -.5, .5, -1., 1.), (0., -.5, .5, -1., 1.))]


def _survey_score(kin, posture, target, prior, xyzs, heading):
    """Probe turned and tilted views too. Rank grids by their weakest tag's third best view."""
    strengths = {}
    rest = np.asarray(kin.arm_model.rest, float)
    clear = visible = 0
    for xyz, turn, (axis, tilt) in itertools.product(xyzs, (min(VIEW_TURNS), 0., max(VIEW_TURNS)), VIEW_TILTS):
        pose = _hold_pose(xyz, heading + turn, axis, tilt)
        q = posture.solve(pose, rest)
        if q is None:
            continue
        clear += 1
        views = predicted_views(kin, kin.arm, q, prior["camera_from_base"], prior["k"], prior["dist"],
                                target, prior["size"])
        visible += any(ok for ok, _, _ in views.values())
        for tag, (ok, angle, side) in views.items():
            if ok:
                strengths.setdefault(tag, []).append(side * math.cos(math.radians(angle)))
    supported = sorted(sorted(values, reverse=True)[MIN_HOLDS_PER_TAG - 1] for values in strengths.values()
                       if len(values) >= MIN_HOLDS_PER_TAG)
    return len(supported), len(strengths), supported, visible, clear


def search_center(kin, posture, parts, target, prior, table_z, spread, heights):
    """Survey the centre and corners over the table before planning a full collision-checked tour."""
    rest = np.asarray(kin.arm_model.rest, float)
    home = kin.fk(rest)[:2, 3]
    heading = rest_heading_deg(kin)

    def score(xy):
        samples = [[*(xy + spread * np.array(step)), table_z + max(heights)]
                   for step in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
        samples.append([*xy, table_z + float(np.median(heights))])
        return _survey_score(kin, posture, target, prior, samples, heading), -np.linalg.norm(xy - home)

    return max(_grid_centers(parts, spread, home), key=score)


def reachable_grid(kin, posture, start, parts, center, table_z, spread, heights):
    """Without a camera estimate, validate actual sequential IK before settling on a grid.

    Start near the table centre and expand outward. An explicit centre is binding.
    """
    if center is not None:
        candidates = [center]
    else:
        home = kin.fk(np.asarray(kin.arm_model.rest, float))[:2, 3]
        centers = _grid_centers(parts, spread, home)
        candidates = sorted(centers, key=lambda xy: (round(np.linalg.norm(xy - centers[0]), 6),
                                                      np.linalg.norm(xy - home)))
    best = None
    for xy in candidates:
        grid = hold_poses(xy, table_z, heading_deg=rest_heading_deg(kin), spread_m=spread, heights_m=tuple(heights))
        poses = upright_grid(grid, posture, start, verbose=center is not None)
        if center is None:
            print(f"# automatic grid centre {xy.round(4).tolist()} m: {len(poses)} upright clear holds", flush=True)
        if not _thin_grid(poses):
            return xy, poses
        if best is None or len(poses) > len(best[1]):
            best = xy, poses
    return best


def _main(ns, run, repo, kin, root_from_base, target, detector, ready, rig, center, table_z, *,
          keepouts=((), None, "no workspace keep-outs"), stack=None) -> int:
    """Plan the holds and run them. `keepouts` is workspace_keepouts': every hold stands clear of them."""
    from tatbot_calib.inspect import VIEW_SELF_MARGIN_M

    prior = None
    if ns.prior == "rest":
        prior = rest_prior(ns.arm, repo, kin, target, detector, rig, run=run)
        if prior is None:
            print("# no prior from the rest pose: the holds are a grid over the reachable workspace", flush=True)
    elif ns.prior:
        prior = load_prior(ns.prior)
    experiment = getattr(ns, "experiment", None)
    if experiment is not None and prior is None:
        prior = experiment.prior()
    if stack is not None and prior is not None:
        keepouts = workspace_keepouts(repo, stack, ns.arm, np.linalg.inv(prior["camera_from_base"]))
    guard = self_guard(repo, kin)
    clearance = Clearance(guard, ns.arm, keepouts[0]) if guard is not None and keepouts[0] else None
    posture = Posture(kin, ready, table_z, lambda q: guard.self_gap(ns.arm, q),
                      clearance.keepout_gap if clearance is not None else None, tags=target.ids)
    print(f"# holds {VIEW_SELF_MARGIN_M * 1000:.0f} mm past the guard's clearances from the arm "
          f"itself and {keepouts[2]}; table z {table_z:.4f}", flush=True)
    if center is None and prior is not None:
        center = search_center(kin, posture, keepouts[0], target, prior, table_z, ns.spread, ns.heights)
        print(f"# automatic grid centre in base: {center.round(4).tolist()} m", flush=True)
    tour = None
    posture.route = getattr(experiment, "route", None)
    if getattr(ns, "find", False):
        return _find_and_run(ns, run, repo, kin, root_from_base, target, detector, prior, table_z, ready, rig, guard, keepouts[0])
    if prior is not None:
        tour, sigma = planned_poses(kin, ns.arm, prior, target, center, table_z, heading_deg=rest_heading_deg(kin),
                                     spread_m=ns.spread, heights_m=tuple(ns.heights), count=ns.holds, ready=ready,
                                     posture=posture)
        poses = tour.poses
        predicted = Counter(t for i in tour.chosen[:ns.max_holds or None] for t in tour.candidates[i][2])
        print(f"# predicted views before adaptive replanning: {dict(sorted(predicted.items()))}", flush=True)
        dq = f"the model's declared joint offsets to {sigma['dq_mrad']} mrad and " if sigma.get("dq_mrad") else ""
        placed = "each tag" if placement_model(target) == "tags" else "the tags' seat"
        print(f"# {len(poses)} upright holds planned from the fit of run {prior['run']}, each clear of the arm "
              f"itself and the keep-outs; at 0.8 px they would pin {dq}{placed} to {sigma['seat_mm']} mm",
              flush=True)
    else:
        start = rig.joints() if rig is not None else posture.rest
        center, poses = reachable_grid(kin, posture, start, keepouts[0], center, table_z, ns.spread, ns.heights)
        if (why := _thin_grid(poses)):
            run.update(holds=len(poses), hold_plan="grid")
            print(f"# refused: {why}", flush=True)
            print(json.dumps({"ok": False, "run_dir": str(run.dir), "why": [why]}))
            return 3
    if ns.max_holds:
        poses = poses[:ns.max_holds]

    run.update(holds=len(poses), hold_plan="grid" if prior is None else ns.prior)
    run_dir = Path(run.dir)
    (run_dir / "frames").mkdir(exist_ok=True)
    return _run(ns, run_dir, repo, kin, root_from_base, target, detector, poses, center, table_z, ready, rig,
                posture, tour if getattr(ns, "cover_tags", False) else None)


def _find_and_run(ns, run, repo: Path, kin, root_from_base, target, detector, prior, table_z, ready, rig, guard, parts) -> int:
    """The tour that finds the camera before it plans around it (find_camera.Search). `prior` is where it was last."""
    from tatbot_motion import load_motion
    from tatbot_motion.collision import camera_housing

    from tatbot_calib import find_camera
    from tatbot_calib.inspect import VIEW_SELF_MARGIN_M

    clearance = Clearance(guard, ns.arm, parts)

    def posture_for(camera_from_base, berth_m):
        housing = camera_housing(repo, np.linalg.inv(camera_from_base))
        return Posture(kin, ready, table_z, lambda q: guard.self_gap(ns.arm, q),
                       berth_from(clearance, housing, berth_m, VIEW_SELF_MARGIN_M), tags=target.ids)

    count = ns.max_holds or ns.holds
    search = find_camera.Search(kin, ns.arm, prior, target, table_z, ready=ready, motion=load_motion(),
                                posture_for=posture_for, count=count)
    print(f"# finding the camera first: {len(search.scouts[0])} holds to look for it from, {count} holds in all", flush=True)
    run.update(holds=count, hold_plan=f"find from {ns.prior}")
    (Path(run.dir) / "frames").mkdir(exist_ok=True)
    if ns.dry_run:   # the holds if the camera has not moved
        return plan_only(kin, search.plan(prior, count, kin.arm_model.rest)[1], ready)
    return _run(ns, Path(run.dir), repo, kin, root_from_base, target, detector, [None] * count, None, table_z, ready, rig,
                tour=search)


def _run(ns, run_dir: Path, repo: Path, kin, root_from_base, target, detector, poses, center, table_z, ready,
         rig, posture=None, tour=None) -> int:
    edges_mm = "/".join(f"{edge * 1000:g}" for edge in sorted({target.edge_of(tag) for tag in target.ids}))
    where = "" if center is None else f" around ({center[0]:.3f}, {center[1]:.3f})"
    print(f"# {len(poses)} holds{where} over table z {table_z:.4f} in "
          f"{ns.arm}/base_link; tags {list(target.ids)} at {edges_mm} mm; run {run_dir}", flush=True)
    experiment = getattr(ns, "experiment", None)
    if experiment and len(poses) < MIN_HOLDS + 3:
        raise ValueError("too few reachable holds for joint registration")
    if ns.dry_run:
        return plan_only(kin, poses, ready, posture)
    sightings, first, rows = capture_holds(ns.arm, repo, kin, target, detector, poses, run_dir, rig, tour, experiment)
    stop = stopped_by(rows[-1].get("error")) if rows else ""   # a tour cut short is no calibration, whatever it saw
    if stop := stop or getattr(tour, "why", ""):
        print(json.dumps({"ok": False, "run_dir": str(run_dir), "why": [stop]}))
        return 1
    sites = experiment.finish(split=True) if experiment else None
    if first is None or len({s["hold"] for s in sightings}) < 3:
        missed = sum(1 for row in rows if not row["reached"])
        why = ["fewer than 3 holds saw a wrist tag", *([f"{missed} of {len(rows)} holds were not reached"] * bool(missed))]
        print(json.dumps({"ok": False, "run_dir": str(run_dir), "why": why}))
        return 1
    bundle, reused = bundle_for(first, run_dir)
    if experiment:
        from tatbot_calib import joint_registration

        if not reused or any(row["calibration_id"] != bundle["bundle_id"] for row in rows if row["reached"]):
            raise ValueError("camera optics changed during joint registration")
        report = joint_registration.stationary(ns.arm, bundle, sightings, target, sites, experiment.installed, run_dir.name)
    else:
        report = fit(ns.arm, bundle, reused, sightings, target)
    record = registration_record(ns.arm, bundle, run_dir / "calibration.json",
                                 np.asarray(report["camera_from_base"]), root_from_base, report, run_dir.name)
    if experiment:
        check = report["stationary"]
        record["joint"] = {**report["joint"], "verification": check}
        record["withheld"] = check["hub"]
        record["rig"]["verification"] = run_dir.name
        record["rig"]["note"] = "Stationary palette, disjoint wrist poses, stereo headings and overhead captures"
    (run_dir / f"arm-registration-{ns.arm}.json").write_text(json.dumps(record, indent=2) + "\n")
    report["adopted"] = adopt(run_dir, ns.arm, reused) if ns.adopt and not report["refused"] else []
    report["chain"] = chain_report(ns.arm, kin, target, bundle, rows, report, run_dir)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    summarize(report, run_dir)
    return 0 if not report["refused"] else 3


def plan_only(kin, poses, ready, posture=None) -> int:
    """Carry forward each planned travel endpoint. Bootstrap grids only have endpoint IK."""
    q = np.array(kin.arm_model.rest, float)
    keepout_gap = getattr(posture, "keepout_gap", None)
    checked = getattr(posture, "route", None) is not None
    code = 0
    for i, pose in enumerate(poses):
        try:
            next_q = posture.travel(pose, q) if checked else ready.solve_ik_seeded(kin, pose, q)
            if next_q is None:
                raise ValueError("no clear travel and landing from the preceding hold")
            q = next_q
            margin = float(np.min(np.minimum(q[kin.revolute] - kin.lower[kin.revolute], kin.upper[kin.revolute] - q[kin.revolute])))
            near = ""
            if keepout_gap is not None:
                gap = keepout_gap(q)
                near = (f", {gap.distance_m * 1000:.1f} mm past the keep-out clearance ({gap.body_a.split('/')[-1]} "
                        f"{gap.raw_m * 1000:.1f} mm from {gap.body_b})")
            print(f"hold {i:02d} xyz {np.round(pose[:3, 3], 3).tolist()} reach ok, joint margin {margin:.3f} rad{near}")
        except ValueError as error:
            print(f"hold {i:02d} xyz {np.round(pose[:3, 3], 3).tolist()} unreachable: {error}")
            code = 3
    return code


def stopped_by(error) -> str:
    """Why no later hold can be reached either, from a goal's error: a latched arm takes no more goals. "" otherwise."""
    latch = re.search(r"latched: (\w+)", str(error))
    if latch is None:
        return ""
    return {"estop": "the emergency stop was pressed", "estop_stale": "the emergency stop button stopped answering"}.get(
        latch[1], f"the arm stopped itself and is latched ({latch[1].replace('_', ' ')})")


def _land(rig) -> None:
    """The tour's end. An arm held by a pressed e-stop refuses to land: it holds, and the next start lands it."""
    safety = getattr(rig, "safety", None)
    if safety is not None and not safety.estop_ok:
        print("# the arm holds where it is: the emergency stop is pressed", flush=True)
    else:
        print(f"# landed: {rig.land()}", flush=True)


def capture_holds(arm: str, repo: Path, kin, target, detector, poses,
                  run_dir: Path, rig, tour=None, experiment=None) -> tuple[list[dict], dict | None, list[dict]]:
    """Drive the holds, capture each the arm reached, detect the arm's tags; the arm lands at the end. Returns
    (sightings, the first capture, the holds' rows) and writes holds.jsonl and each captured hold's frame."""
    import cv2

    camera = capture.Camera(repo)
    sightings, rows, first, misses = [], [], None, 0
    try:
        if experiment:
            experiment.stereo()
        for i, pose in enumerate(capture_poses(poses, tour, sightings, rig)):
            if experiment:
                if not experiment.move(pose):
                    rows.append({"hold": i, "reached": False, "error": "travel or landing refused"})
                    continue
            else:
                try:
                    rig.goal(pose, move=True, guard=0)
                except RuntimeError as error:
                    print(f"hold {i:02d}: not reached ({error}); skipped", flush=True)
                    rows.append({"hold": i, "reached": False, "error": str(error)})
                    if stopped_by(error):
                        break
                    continue
            time.sleep(SETTLE_S)
            q_before = settled(rig)
            missed = off_hold(kin, q_before, pose)
            misses = misses + 1 if missed else 0
            if missed:
                print(f"hold {i:02d}: {missed}; skipped", flush=True)
                rows.append({"hold": i, "reached": False, "error": missed, "q": q_before.tolist()})
                if misses >= MISSES_IN_A_ROW:
                    print(f"# {misses} holds in a row not reached: the stack is not moving the arm (a landed arm "
                          "idles until it is woken); stopping", flush=True)
                    break
                continue
            shot = camera.capture(time.time_ns())
            q_after = rig.joints()
            first = first or shot
            cv2.imwrite(str(run_dir / "frames" / f"hold-{i:02d}.jpg"), shot["image"], [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append(hold_row(i, pose, q_before, q_after, shot, detector.detect(capture.COLOR, shot["image"], shot["stamp_ns"])))
            sightings += hold_sightings(rows[-1], kin, arm, target)
    finally:
        try:
            with (run_dir / "holds.jsonl").open("w") as fh:
                fh.writelines(json.dumps(row) + "\n" for row in rows)
        finally:
            try:
                _land(rig)
            finally:
                camera.close()
    return sightings, first, rows


def settled(rig, timeout_s: float = 4.0) -> np.ndarray:
    """The joints once two reads 0.3 s apart agree within SETTLED_RAD (the newest read at the timeout)."""
    q = rig.joints()
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        time.sleep(0.3)
        again = rig.joints()
        if float(np.max(np.abs(again - q))) <= SETTLED_RAD:
            return again
        q = again
    return q


def hold_row(i: int, pose, q_before, q_after, shot: dict, detections) -> dict:
    still = float(np.max(np.abs(q_after - q_before)))
    return {"hold": i, "reached": True, "tcp_target": pose.tolist(), "q": ((q_before + q_after) / 2.0).tolist(),
            "still_rad": still, "stamp_ns": shot["stamp_ns"], "intrinsics": capture.intrinsics_of(shot["metadata"]),
            "calibration_id": shot["metadata"].get("calibration_id"),
            "tags": {str(d.tag_id): d.corners_px.tolist() for d in detections}}


def hold_sightings(row: dict, kin, arm: str, target) -> list[dict]:
    """One hold's tag sightings, or none when the arm moved during its capture."""
    if row["still_rad"] > STILL_RAD:
        print(f"hold {row['hold']:02d}: the arm moved {row['still_rad']:.5f} rad during the capture; not used",
              flush=True)
        return []
    print(f"hold {row['hold']:02d}: tags {sorted(int(t) for t in row['tags'])}", flush=True)
    tcp = kin.fk(np.asarray(row["q"], float))
    return [{"hold": row["hold"], "tag": int(tag), "pixels": np.asarray(corners, float), "tcp": tcp,
             "points": corner_points(kin, arm, row["q"], int(tag), target.edge_of(int(tag)))}
            for tag, corners in row["tags"].items()]


def bundle_for(first: dict, run_dir: Path) -> tuple[dict, bool]:
    """The installed D555 bundle while it still describes the camera, else a new one from this run's optics."""
    import contextlib

    draft = draft_bundle(first["metadata"], first["depth_profile"])
    current = None
    with contextlib.suppress(OSError, ValueError):
        current = json.loads((VISION / "calibration-current.json").read_text())
    if current is not None and reusable(current, draft):
        (run_dir / "calibration.json").write_text(json.dumps(current, indent=2) + "\n")
        return current, True
    return finalize(draft, run_dir), False


def fit(arm: str, bundle: dict, reused: bool, sightings: list[dict], target, site=None, installed=None) -> dict:
    k, dist, intr = _bundle_optics(bundle)
    sightings = [dict(s, view=view) for s, view in zip(sightings, pose_views([s["tcp"] for s in sightings]),
                                                       strict=True)]
    camera_from_base, kept, left_out = solve_supported(sightings, k, dist)
    if site is not None:
        from tatbot_calib import joint_registration
        hub_only = camera_from_base
        camera_from_base = joint_registration.solve(kept, k, dist, hub_only, site)
    errors = residuals(camera_from_base, kept, k, dist)
    per_tag = {}
    for tag in target.ids:
        rows_t = [s for s in kept if s["tag"] == tag]
        err_t = residuals(camera_from_base, rows_t, k, dist) if rows_t else np.array([])
        per_tag[str(tag)] = {"sightings": len(rows_t), "holds": len({s["hold"] for s in rows_t}),
                             "poses": len({s["view"] for s in rows_t}),
                             "median_px": float(np.median(err_t)) if len(err_t) else None}
    report = {"arm": arm, "bundle_id": bundle["bundle_id"], "bundle_reused": reused,
              "left_out": left_out,
              "fit": {"sightings": len(kept), "dropped": len(sightings) - len(kept),
                      "holds": len({s["hold"] for s in kept}), "poses": len({s["view"] for s in kept}),
                      "median_px": float(np.median(errors)),
                      "p95_px": float(np.percentile(errors, 95)), "max_px": float(np.max(errors)),
                      "width_px": int(intr.get("width", GATE_WIDTH_PX))},
              "per_tag": per_tag, "hold_out": hold_out(kept, camera_from_base, k, dist, site),
              "camera_from_base": camera_from_base.tolist()}
    report["refused"] = gates(report)
    if site is not None:
        joint_registration.metrics(report, site, installed, hub_only, k, dist, kept)
    return report


def chain_report(arm: str, kin, target, bundle: dict, rows, report: dict, run_dir: Path) -> dict:
    """What the rigid fit leaves, modelled (tatbot_calib.chain): the tags' seat and the joints' offsets fitted to
    this run's holds and each scored on the holds it was not given; the seat's layout candidate goes to
    wrist-layout.json. Reported only: it gates and adopts nothing, and a failure in it costs the registration nothing."""
    from tatbot_calib import chain

    k, dist, _ = _bundle_optics(bundle)
    run = chain.Run(run_dir.name, k, dist, chain.sightings_of(rows),
                    np.asarray(report["camera_from_base"], float))
    try:
        return chain.report_for(chain.Chain(kin, arm, target), [run], run_dir)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        return {"error": f"{type(error).__name__}: {error}"}


def _outcome(report: dict) -> list[str]:
    """What a fit left out, why it is refused, and what it installed."""
    return [*(f"left out: tag {tag}, seen from {poses} of the {MIN_HOLDS_PER_TAG} distinct poses a tag needs"
              for tag, poses in report["left_out"].items()),
            *(f"refused: {why}" for why in report["refused"]), *(f"adopted: {line}" for line in report["adopted"])]


def summarize(report: dict, run_dir: Path) -> None:
    fit_, out = report["fit"], report["hold_out"]
    moved = "n/a" if out["max_mm"] is None else f"{out['max_mm']:.2f} mm / {out['max_deg']:.3f} deg"
    print(f"# fit: {fit_['holds']} holds at {fit_['poses']} distinct poses, {fit_['sightings']} tag sightings "
          f"({fit_['dropped']} dropped); corners median {fit_['median_px']:.2f} px, p95 {fit_['p95_px']:.2f} px; "
          f"one view moves it at most {moved}", flush=True)
    if out.get("corners"):
        print(f"# held-out predictions: {out['corners']} corners, median {out['median_px']:.2f} px, "
              f"p95 {out['p95_px']:.2f} px", flush=True)
    if report.get("chain", {}).get("error"):
        print(f"# chain: not modelled ({report['chain']['error']})", flush=True)
    elif report.get("chain"):
        from tatbot_calib import chain

        for line in chain.describe(report["chain"]):
            print(line, flush=True)
    if "stationary" in report:
        hub = report["stationary"]["hub"]
        print(f"# withheld wrist: {hub['poses']} poses over {hub['span_mm']:.1f} mm, "
              f"median {hub['median_px']:.2f} px, p95 {hub['p95_px']:.2f} px", flush=True)
    for phase in ("joint", "stationary", "verification"):
        if phase in report:
            print(f"# {phase}: {json.dumps(report[phase]['candidate'])}", flush=True)
    for line in _outcome(report):
        print(f"# {line}", flush=True)
    print(json.dumps({"ok": not report["refused"], "run_dir": str(run_dir), "bundle_id": report["bundle_id"],
                      "adopted": bool(report["adopted"]), "why": report["refused"]}))


if __name__ == "__main__":
    sys.exit(main())
