"""The shared palette-tag observation producer for calibration and drawing; capture only, no arm motion. The same
shots place the rinse holder by its own tag (tatbot_motion.rinse) when the inventory has one."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from tatbot_motion import probe_geometry, rinse, station

from tatbot_bridge import capture as register

DARK_GRAY = 30.0


class UnmeasuredError(RuntimeError):
    """The station cannot be measured now."""


class UnseenError(UnmeasuredError):
    """The palette's tag was not in the shots: the arm, or a hand, may be over it."""


class PaletteMismatchError(UnmeasuredError):
    """Positive evidence of a conflicting or ambiguous fixture. Never treat this as a hidden tag."""


def _check_palette(seen, expected, inventory):
    ids = [int(d.tag_id) for d in seen]
    for name in station.PALETTE_TARGETS:
        target = inventory.target(name)
        matches = [i for i in ids if i in target.ids]
        if matches and (name != expected.name or len(matches) > 1):
            raise PaletteMismatchError(f"expected one {expected.name} tag {expected.ids}, saw {name} {matches}. "
                                       "Check the fitted palette and tag against the inventory.")


def _identity(target, seat, urdf):
    identity = {"target": target.name, "ids": list(target.ids), "family": target.family,
                "edge_m": target.edge_m, "seat": seat.tolist()}
    profile = probe_geometry.read(urdf)
    if profile:
        if identity != profile["palette"]:
            raise PaletteMismatchError("measured probe belongs to another palette tag or seat")
        identity["probe_m"] = profile["ball_m"]
    return identity


def installed_identity(repo: Path):
    """Recheck the model and tag seat when a calibration consumes a station record."""
    register._lib(repo)
    from fiducials import load_inventory

    urdf = station.fitted_palette_urdf(repo)
    target = load_inventory(repo / "config/fiducials.json").target(station.palette_target(urdf))
    return _identity(target, station.palette_from_tag(urdf, require_confirmed=True), urdf)


def _save_observation(run_dir, i, shot, save_depth):
    if i == 0:
        cv2.imwrite(str(run_dir / "overhead.jpg"), shot["image"], [cv2.IMWRITE_JPEG_QUALITY, 95])
    if save_depth and shot.get("depth_m") is not None:
        k, dist = register.k_dist(register.intrinsics_of(shot["metadata"]))
        np.savez_compressed(run_dir / f"depth-{i}.npz", depth_m=shot["depth_m"], k=k, dist=dist,
                            stamp_ns=shot["stamp_ns"])


def observe(repo: Path, arm: str, shots: int, run_dir: Path, registration_path, *, camera=None, save_depth=False,
            hover=False, until=None):
    """Measure the palette in the arm's base from at least `shots` D555 captures. `hover`: for a run that touches
    nothing, a measured probe whose two ranges disagree is placed at the higher one (measured_poses). `until`
    (time.monotonic): no capture starts after it.

    Continue up to `3 * shots` until `max(2, shots // 2)` palette poses qualify.
    If any capture places the palette by depth, only depth placements count.
    Otherwise use the poses from the tag corners.
    """
    register._lib(repo)
    from fiducials import load_inventory
    from fiducials.detector import DetectorConfig, FiducialDetector


    reg_path = str(registration_path) if registration_path is not None else None
    if not reg_path or not Path(reg_path).expanduser().is_file():
        raise UnmeasuredError(f"no adopted registration for the {arm} arm ({reg_path}): "
                              f"tatbot ros register")
    raw = Path(reg_path).expanduser().read_bytes()
    registration = json.loads(raw)
    if (registration.get('schema') != 'tatbot.arm-registration/1' or registration.get('arm') != arm
            or not registration.get('calibration_id') or type(shots) is not int or shots < 2):
        raise UnmeasuredError('station observation requires this arm\'s identified registration and at least two shots')
    run_dir.mkdir(parents=True, exist_ok=True)
    inventory = load_inventory(repo / "config" / "fiducials.json")
    detector = FiducialDetector.from_inventory(inventory, DetectorConfig(min_side_px=8.0, refinement="edges",
                                                                        cell_margin=0.30))
    palette_urdf = station.fitted_palette_urdf(repo)
    target = inventory.target(station.palette_target(palette_urdf))
    seat = station.palette_from_tag(palette_urdf, require_confirmed=True)
    identity = _identity(target, seat, palette_urdf)
    view = _TagView(target, seat, registration)
    holder = _RinseView(repo, inventory.target("rinse"), registration) if "rinse" in inventory.targets else None
    camera = register.Camera(repo) if camera is None else camera
    looks, need = [], max(2, shots // 2)
    try:
        for i in range(3 * shots):
            if i >= shots and _enough(_solved(view, holder, looks), need, identity, shots):
                break
            if until is not None and time.monotonic() >= until:
                break
            shot = camera.capture(time.time_ns())
            if shot["metadata"].get("calibration_id") != registration.get("calibration_id"):
                raise UnmeasuredError(f"the D555's frames are in camera bundle "
                                      f"{shot['metadata'].get('calibration_id')!r} but the {arm} arm is registered in "
                                      f"{registration.get('calibration_id')!r}: tatbot ros register")
            _save_observation(run_dir, i, shot, save_depth)
            seen = detector.detect(register.COLOR, shot["image"], shot["stamp_ns"])
            if not any(d.tag_id in view.target.ids for d in seen):
                raw_ids = {d.tag_id for d in seen}
                stretched = detector.detect(register.COLOR, _stretched(shot["image"]), shot["stamp_ns"])
                seen = [*seen, *(d for d in stretched if d.tag_id not in raw_ids)]
            _check_palette(seen, target, inventory)
            gray = round(float(cv2.cvtColor(shot["image"], cv2.COLOR_BGR2GRAY).mean()), 1)
            looks.append((gray, view.look(shot, seen), holder and holder.look(shot, seen)))
    finally:
        camera.close()
        rows = _solved(view, holder, looks)
        with (run_dir / "shots.jsonl").open("w") as out:
            out.writelines(json.dumps(row) + "\n" for row in rows)
    floor = _check_lean(view, looks)
    poses = _poses(rows)
    if len(poses) < need:
        why = _placement_reasons(rows)
        gray = float(np.median([row["gray"] for row in rows if "gray" in row] or [255.0]))
        dark = (f"; the frames average gray {gray:.0f} of 255, and under {DARK_GRAY:.0f} the tag has not been found: "
                "the room may need a light" if gray < DARK_GRAY else "")
        error = UnseenError if view.unseen in why else UnmeasuredError
        raise error(f"the D555 measured the palette tag in {len(poses)} of {len(rows)} shots ({'; '.join(why)}){dark}")
    first = dt.datetime.fromtimestamp(rows[0]["stamp_ns"] / 1e9, dt.timezone.utc)
    # the camera's optical centre in the arm base: the post it stands on is the wrist's to keep clear of (reach)
    camera = np.linalg.inv(np.asarray(registration["world_from_arm_base"], float))[:3, 3]
    detail = {"camera": register.COLOR, "calibration_id": registration["calibration_id"], "registration": reg_path,
              "rms_px": max(row.get("rms_px", 0.0) for row in rows), "overhead_camera_m": camera.round(4).tolist(),
              "palette_identity": identity,
              "registration_sha256": hashlib.sha256(raw).hexdigest(),
              "tag_px": np.median([row["corners"] for row in rows if "corners" in row], axis=0).mean(axis=0).tolist(),
              "placed_by_depth": sum(row.get("placed_by") == "depth" for row in rows), **floor}
    if "probe_m" in identity:
        poses, detail["range_check"] = measured_poses(rows, need, hover=hover)
    found = station.from_poses(arm, poses, first.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
                               palette_urdf, "overhead_tag", detail)
    if holder is not None:
        found.rinse, found.detail["rinse"] = holder.fix([row["rinse"] for row in rows], found.base_from_palette)
    (run_dir / 'station.json').write_text(json.dumps(found.as_dict(), indent=1)+'\n')
    _check_identity(target, seat, palette_urdf, identity)
    return found


def _check_lean(view, looks) -> dict:
    """Refuse a leaning palette when the floor leans too: then the overhead camera has moved, not the palette. On
    2026-12-29 a camera moved after its registration read a nearly level palette as leaning 18 degrees, and 20 cm
    high. Returns what the fix records of the floor."""
    lean = station.lean_rad(view.up)
    if lean <= station.MAX_TILT_RAD:
        return {}
    sight = next((sight for _, sight, _ in reversed(looks) if sight.depth is not None and sight.k is not None), None)
    floor = None if sight is None else station.floor_lean(sight.depth, sight.k, sight.dist, view.camera_from_base)
    if floor is None:
        raise UnmeasuredError(f"the palette reads {np.degrees(lean):.0f} deg off level, and without the overhead's depth "
                              "nothing shows whether it leans or the camera has moved")
    if floor > station.FLOOR_LEVEL_RAD:
        raise UnmeasuredError(f"the overhead camera has moved since it was calibrated (the floor reads "
                              f"{np.degrees(floor):.0f} deg off level, the palette {np.degrees(lean):.0f}): measure where it "
                              "stands again (tatbot ros register)")
    return {"floor_lean_deg": round(float(np.degrees(floor)), 2)}


def _solved(view, holder, looks) -> list[dict]:
    """One row per capture so far: its mean gray, the palette's pose, and the rinse holder's when there is one."""
    grays, sights, held = zip(*looks, strict=True) if looks else ((), (), ())
    rinses = [{"rinse": row} for row in holder.solve(held)] if holder else [{}] * len(looks)
    return [{"shot": i, "gray": gray, **row, **rinse}
            for i, (gray, row, rinse) in enumerate(zip(grays, view.solve(sights), rinses, strict=True))]


def _enough(rows, need, identity, shots):
    if "probe_m" not in identity:
        return len(_poses(rows)) >= need
    pairs = [r for r in rows if r.get("placed_by") == "depth"]
    if len(pairs) < need:
        return False
    # Near the range limit pool a second burst, retaining every observation from the first.
    delta = np.array([r["depth_moved_mm"][2] for r in pairs])
    return len(pairs) >= 2 * shots or abs(delta.mean()) + delta.std() < station.FIX_HEIGHT_M * 1000


def _check_identity(target, seat, palette_urdf, identity):
    if _identity(target, seat, palette_urdf) != identity:
        raise PaletteMismatchError("probe measurement changed during capture")


def measured_poses(rows, need, *, hover=False):
    """Cross-check the optical station range with independent native overhead depth. The light can make the tag look 1-2%
    larger than it is, which puts it 10 mm too near. `hover` then takes the higher reading, clear of the palette
    whichever is true, and leaves the fix unsettled: a lens then feels for the height (tatbot_calib.convex_plan.search)."""
    pairs = [r for r in rows if r.get("placed_by") == "depth"]
    if len(pairs) < need:
        raise UnmeasuredError("measured probe needs independent overhead depth")
    depth, _, _ = station.mean_standing([r["base_from_palette"] for r in pairs], "depth palette")
    poses = [r["corner_pose"] for r in pairs]
    if hover:
        poses = _steady_highest(poses, need)
    optical, _, _ = station.mean_standing(poses, "optical palette")
    shift = depth[:3, 3] - optical[:3, 3]
    check = {"placement": "corners", "depth_minus_corners_m": shift.tolist()}
    if len(poses) < len(pairs):
        check["corners_left_out"] = len(pairs) - len(poses)
    if np.isfinite(shift).all() and abs(shift[2]) <= station.FIX_HEIGHT_M:
        return poses, check
    if not hover or not np.isfinite(shift).all() or abs(shift[2]) > station.HOVER_APART_M:
        raise UnmeasuredError(f"palette range disagreement {shift[2]*1000:.2f} mm exceeds station height limit")
    check["settled"] = False
    if shift[2] <= 0:
        return poses, check
    return [r["base_from_palette"] for r in pairs], {**check, "placement": "depth",
                                                     "placed_minus_corners_m": shift.tolist()}


def _steady_highest(poses, need) -> list:
    """The corner poses to hover by. A change of the light during the look makes the tag seem to change its size, so its
    range drifts though the palette stands still, as its depth has just shown. The highest shots that agree are kept: the
    side clear of the palette. All of them when they agree already, or too few do."""
    try:
        station.mean_standing(poses, "optical palette")
        return poses
    except ValueError:
        top = max(float(pose[2][3]) for pose in poses)
        kept = [pose for pose in poses if top - float(pose[2][3]) <= station.SHOTS_AGREE_M]
        return kept if len(kept) >= need else poses


def _poses(rows, key: str = "base_from_palette") -> list:
    """The shots' poses: those placed by depth when any are, since a shot placed by depth and one by its corners
    alone differ by the light's error (station.tag_by_depth)."""
    by_depth = [row for row in rows if row.get("placed_by") == "depth"]
    return [row[key] for row in (by_depth or rows) if key in row]


def _placement_reasons(rows) -> list[str]:
    why = sorted({row["why"] for row in rows if "why" in row})
    depth = sum(row.get("placed_by") == "depth" for row in rows)
    corners = sum(row.get("placed_by") == "corners" for row in rows)
    if depth and corners:
        why.append(f"{depth} by depth, {corners} by corners, only depth placements count")
    return why


def _stretched(image):
    """Stretch grayscale between its 1st and 99.5th percentiles and return BGR for dim-tag detection."""

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lo, hi = np.percentile(gray, [1.0, 99.5])
    out = np.clip((gray - lo) * (255.0 / max(float(hi - lo), 1.0)), 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


@dataclass
class _Sight:
    """What one capture showed of a tag: its corners, the leans they fit (station.tag_leans), and its centre by depth in
    the base."""
    stamp_ns: int
    corners: np.ndarray | None = None
    k: np.ndarray | None = None
    dist: np.ndarray | None = None
    centre: np.ndarray | None = None
    leans: list = field(default_factory=list)
    depth: np.ndarray | None = None


class _TagView:
    """Solve a tag's captures into the poses of what carries it (the palette, the rinse holder) through the
    adopted optical-frame registration. `palette_tag` is that thing's root <- its tag. The palette need not stand
    level in the arm's base: the captures' corners together show its lean."""

    leans = True
    unseen = "the tag unseen (is the arm over the palette?)"
    pose_key = "base_from_palette"

    def __init__(self, target, palette_tag, registration: dict):
        from fiducials import tag_model_corners
        from tatbot_motion.dip import _pose

        self.target, self.palette_tag = target, palette_tag
        self.model = tag_model_corners(target.edge_m)
        self.camera_from_base = _pose(registration["world_from_arm_base"])
        self.up = np.array(station.UP)   # the lean the captures share, once solved

    def look(self, shot: dict, detections) -> _Sight:
        seen = [d for d in detections if d.tag_id in self.target.ids]
        if len(seen) > 1:
            raise PaletteMismatchError(f"ambiguous {self.target.name} tag: {len(seen)} detections")
        if not seen:
            return _Sight(shot["stamp_ns"])
        k, dist = register.k_dist(register.intrinsics_of(shot["metadata"]))
        sight = _Sight(shot["stamp_ns"], np.asarray(seen[0].corners_px, float), k, dist)
        # the range by depth, not by the tag's apparent size (station.tag_by_depth)
        sight.depth, normal = shot.get("depth_m"), None
        depth = sight.depth
        if depth is not None and (plane := station.tag_by_depth(sight.corners, depth, k, dist)) is not None:
            base_from_camera = np.linalg.inv(self.camera_from_base)
            sight.centre, normal = (base_from_camera @ np.append(plane[0], 1.0))[:3], base_from_camera[:3, :3] @ plane[1]
        if self.leans:
            sight.leans = station.tag_leans(sight.corners, k, dist, self.camera_from_base, self.model, self.palette_tag,
                                            normal)
        return sight

    def solve(self, sights: list[_Sight]) -> list[dict]:
        """One row per capture, all standing along the lean the captures share: one capture's own is noisy enough to
        shift its corners' range by millimetres, and may be the tag's mirror image."""
        up, why = np.array(station.UP), None
        if any(sight.leans for sight in sights):
            try:
                up = station.shared_lean([sight.leans for sight in sights])
            except ValueError as error:
                why = str(error)
            if station.lean_rad(up) > station.MAX_LEAN_RAD:
                why = (f"the palette leans {np.degrees(station.lean_rad(up)):.0f} deg from the arm's vertical, over "
                       f"{np.degrees(station.MAX_LEAN_RAD):.0f}")
        self.up = up
        return [self._pose(sight, up, why) for sight in sights]

    def _pose(self, sight: _Sight, up: np.ndarray, why: str | None = None) -> dict:
        row = {"stamp_ns": sight.stamp_ns}
        if sight.corners is None:
            return {**row, "why": self.unseen}
        row["corners"] = sight.corners.tolist()
        if sight.leans:
            own = max((lean for lean, _ in sight.leans), key=lambda lean: lean @ up)
            row["lean_deg"] = round(float(np.degrees(station.lean_rad(own))), 2)
        if why is not None:
            return {**row, "why": why}
        try:
            pose, rms = station.standing_pose(sight.corners, sight.k, sight.dist, self.camera_from_base, self.model,
                                              self.palette_tag, up=up)
        except ValueError as error:
            return {**row, "why": str(error)}
        row.update(rms_px=round(rms, 4), placed_by="corners")
        if sight.centre is not None:
            placed = station.placed_at(pose, self.palette_tag, sight.centre)
            row.update(corner_pose=pose.tolist(), placed_by="depth",
                       depth_moved_mm=np.round((placed - pose)[:3, 3] * 1000.0, 2).tolist())
            pose = placed
        return {**row, self.pose_key: pose.tolist()}


class _RinseView(_TagView):
    """The rinse holder in the same shots: its level pose by its tag (tatbot_motion.rinse)."""

    leans = False   # a cup of water stands level
    unseen = "the rinse holder's tag unseen"
    pose_key = "base_from_rinse"

    def __init__(self, repo: Path, target, registration: dict):
        super().__init__(target, rinse.frame(repo / rinse.URDF, "rinse_tag"), registration)

    def fix(self, rows: list, base_from_palette) -> tuple[np.ndarray | None, dict]:
        """(the holder's pose, or None when these shots do not place it; what they showed): the shots' mean as the
        palette's is taken. `gap_mm` and `rise_mm` are the holder's tag from the palette's root, across and up: the
        two stand on one table, so a camera or a registration that moved shows in them from one fix to the next."""
        poses = _poses(rows, self.pose_key)
        if len(poses) < max(2, len(rows) // 2):
            why = _placement_reasons(rows) or [self.unseen]
            return None, {"why": f"placed in {len(poses)} of {len(rows)} shots ({'; '.join(why)})"}
        try:
            pose, shift, turn = station.mean_standing(poses, "rinse holder")
        except ValueError as error:
            return None, {"why": str(error)}
        offset = (np.linalg.inv(np.asarray(base_from_palette, float)) @ pose @ self.palette_tag)[:3, 3]
        return pose, {"shots": len(poses), "shot_spread_mm": round(shift * 1000.0, 3),
                      "shot_spread_deg": round(float(np.degrees(turn)), 3),
                      "gap_mm": round(float(np.hypot(offset[0], offset[1])) * 1000.0, 2),
                      "rise_mm": round(float(offset[2]) * 1000.0, 2)}
