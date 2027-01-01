"""The probe's ball as both wrist cameras saw it, independent of any contact.

Each camera's run keeps what it saw of the palette's tag, and the pair is fitted together (camera_fit): one tag, each
camera's own place on the tool mount. The palette's own ball is then projected through that tag, its tilt included.
Against station touches the paired wand route came within 0.4 mm in height (one pair, 2026-12-22), and older routes,
whose holds nearly all lean 15 degrees, 2.6 to 4.3 mm: so the height carries its standard error, and a length is
measured on the paired route alone. This shares FK and fixture tolerances with calibration. It is never a depth gauge for a lens, or a
replacement for a station touch.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
from tatbot_contracts import convex_calibration as limits
from tatbot_motion import station

from tatbot_calib import camera_fit, halo, square

SCHEMA = "tatbot.optical-ball/3"
MAX_HEIGHT_SIGMA_M = 0.0025   # the pair's standard error in height: 1.2-3.4 mm over the pairs of 2026-12-21 to 26
# One tag must fit both cameras about as well as a tag each: 1.00-1.02 over those pairs, 1.6-1.7 with the second run's
# palette shifted 3 mm along x.
MAX_APART = 1.25
MAX_ACROSS_M = 0.003          # between the places across the table each camera gives the ball by itself: 0.2-2.6 mm in seven pairs
MIN_LEAN = 0.1                # the tool axis's spread over the views (~6 deg): upright views alone show no height


class PaletteMovedError(ValueError):
    """The overhead puts the palette elsewhere than it did for the wrist cameras. `shift_m` is how far."""

    def __init__(self, shift_m):
        super().__init__("palette moved")
        self.shift_m = shift_m


class HeightUnknownError(ValueError):
    """The two cameras do not settle the ball's height. `across_m` is where both see it across the table, or None."""

    def __init__(self, why, across_m):
        super().__init__(why)
        self.across_m = across_m


def installed(cal):
    """Identify the measurement in force for this run, even if a later swap restores the same TCP."""
    import cartridge_fit

    record = cartridge_fit.load(cal.repo, cal.arm)
    if not record:
        return {"source": cartridge_fit.SEED}
    tip = record["tips"][cal.tool_id]
    return {"source": tip["source"], "tip_utc": tip.get("utc"), "state": cartridge_fit.tip_state(record),
            "instance": record.get("instance"), "fitted_utc": record.get("fitted_utc")}


def observation(fix, urdf, views, model, base_from_tag, offsets, role, serial):
    """What one camera saw, for the pair's fit: its views of the tag, and the probe's ball in the tag's frame."""
    tag_from_palette = np.linalg.inv(station.palette_from_tag(urdf, require_confirmed=True))
    ball = (tag_from_palette @ np.r_[station.ball_in_palette(urdf), 1.])[:3]
    return {"fix": fix.as_dict(), "joint_offsets": offsets, "serial": serial, "role": role,
            "ball_in_tag_m": ball.tolist(), "tag_corners_m": np.asarray(model, float).tolist(),
            "base_from_tag": np.asarray(base_from_tag, float).tolist(), "mount_from_camera": views.seed.tolist(),
            "k": views.k.tolist(), "dist": views.dist.tolist(), "base_from_mount": views.mounts.tolist(),
            "pixels": views.pixels.tolist()}


def turned(row, transform):
    """An observation in another frame, `transform` <- the one it is in (None: the same). On disk it is in the arm's
    base; a run reads it in its own frame, where the ball's height is along the palette's up."""
    if transform is None:
        return row
    return {**row, "fix": station.StationFix.from_dict(row["fix"]).turned(transform).as_dict(),
            "base_from_tag": (transform @ np.asarray(row["base_from_tag"], float)).tolist(),
            "base_from_mount": (transform @ np.asarray(row["base_from_mount"], float)).tolist()}


def _check_fix(before, fix, now):
    if not station.palette_identity(fix) or station.palette_identity(before) != station.palette_identity(fix):
        raise ValueError("palette or tag seat changed")
    sha = fix.detail.get("registration_sha256")
    if not sha or before.detail.get("registration_sha256") != sha:
        raise ValueError("registration changed")
    station.require_fresh(before, now - station.MAX_AGE_S, now=now)
    movement = station.station_moved(before, fix, translation_m=limits.MAX_SHIFT_M)
    if movement["moved"] or not np.isfinite([movement["shift_m"], movement["rotation_rad"]]).all():
        raise PaletteMovedError(movement["shift_m"])


def _read(record, camera, fix, offsets, now):
    if record["arm"] != fix.arm or "derived" in record or not record["run"]:
        raise ValueError("need original arm camera observations")
    row = record["optical_ball"]
    if row["role"] != camera["role"] or row["serial"] != camera["serial"]:
        raise ValueError("wrist camera changed")
    if row["joint_offsets"] != offsets:
        raise ValueError("joint offsets changed")
    _check_fix(station.StationFix.from_dict(row["fix"]), fix, now)
    views = camera_fit.Views(*(np.asarray(row[key], float) for key in
                               ("base_from_mount", "pixels", "k", "dist", "mount_from_camera")))
    if len(views.mounts) < camera_fit.MIN_HOLDS or not all(np.isfinite(v).all() for v in vars(views).values()):
        raise ValueError(f"{camera['role']} has too few usable views of the tag")
    return views


def _across(views, base_from_tag, model, ball):
    """The ball's place across the table by each camera's own fit, the two averaged, or None where they differ."""
    places = [(camera_fit.fit([seen], base_from_tag, model).tag @ np.r_[ball, 1.0])[:2] for seen in views]
    return np.mean(places, axis=0).tolist() if math.dist(*places) <= MAX_ACROSS_M else None


def pair(records, cameras, fix, offsets, now, one_route=True):
    if len(cameras) != 2 or len({c["serial"] for c in cameras}) != 2 or len({r["run"] for r in records}) != 2:
        raise ValueError("need two independent wrist cameras")
    views = [_read(rec, cam, fix, offsets, now) for rec, cam in zip(records, cameras, strict=True)]
    first, second = (r["optical_ball"] for r in records)
    model, ball = np.asarray(first["tag_corners_m"], float), np.asarray(first["ball_in_tag_m"], float)
    if first["tag_corners_m"] != second["tag_corners_m"] or first["ball_in_tag_m"] != second["ball_in_tag_m"]:
        raise ValueError("palette tag or ball changed between the cameras' runs")
    together, views = camera_fit.fit_kept(views, np.asarray(first["base_from_tag"], float), model)
    if np.ptp(np.concatenate([v.mounts[:, :3, 2] for v in views]), axis=0).max() < MIN_LEAN:
        raise ValueError("no change in wrist inclination across the views kept")
    if not one_route:   # each camera's own error is then its own too: good for aiming a touch, not for a height
        raise HeightUnknownError("wrist reference routes differ", _across(views, together.tag, model, ball))
    apart = camera_fit.apart(together, views, model)
    if not apart <= MAX_APART:
        raise HeightUnknownError(f"the wrist cameras do not see one palette: a tag each fits {apart:.2f} times better than "
                                 f"one tag for both (limit {MAX_APART:g})", _across(views, together.tag, model, ball))
    sigma = camera_fit.standard_error(together, views, model, ball)
    if not sigma[2] <= MAX_HEIGHT_SIGMA_M:
        raise HeightUnknownError(f"the ball's height is known to {sigma[2] * 1000:.1f} mm (limit "
                                 f"{MAX_HEIGHT_SIGMA_M * 1000:g} mm)", _across(views, together.tag, model, ball))
    return {"ball_m": (together.tag @ np.r_[ball, 1.0])[:3].tolist(), "height_sigma_m": float(sigma[2]),
            "sideways_sigma_m": float(np.hypot(*sigma[:2])), "cameras_apart": apart, "rms_px": together.rms_px,
            "views": [len(v.mounts) for v in views], "runs": [r["run"] for r in records]}


def describe(reference) -> str:
    if "ball_m" not in reference:
        return f"wrist cameras: {reference['unavailable']}"
    return (f"both wrist cameras put the ball at (mm) {np.round(np.multiply(reference['ball_m'], 1000), 1).tolist()}, "
            f"height within {reference['height_sigma_m'] * 1000:.1f} mm (one standard error)")


def reference_path(arm, role):
    from tatbot_calib import gauge

    return gauge.camera_calibration("optical-ball", arm, role)


def check_observation(record, role, serial, fix, offsets):
    return _read(record, {"role": role, "serial": serial}, fix, offsets, time.time())


def partner_headings(repo, arm, role, now=None):
    """The two headings the arm's other wrist camera took on its fresh run: a pair counts on one route alone, and each
    camera plans its own from where it sees the tag. None without such a run."""
    import wrist_cameras

    now = time.time() if now is None else now
    for camera in wrist_cameras.mounted_for_arm(repo, arm):
        path = reference_path(arm, camera["role"])
        if camera["role"] == role or not path.is_file():
            continue
        seen = json.loads(path.read_text())["optical_ball"]
        if seen.get("schedule") and station.parse_utc(seen["fix"]["measured_utc"]) >= now - station.MAX_AGE_S:
            return seen["schedule"][0][0], seen["schedule"][-1][0]
    return None


def _records(cal, cameras, now, wand_only):
    """The two cameras' observations, and whether both took one route. A fresh wand observation requires its own
    partner. Never mix it with a marker gauge."""
    from tatbot_calib import gauge

    paths = [reference_path(cal.arm, c["role"]) for c in cameras]
    records = [json.loads(path.read_text()) for path in paths if path.is_file()]
    if any(station.parse_utc(r["optical_ball"]["fix"]["measured_utc"]) >= now - station.MAX_AGE_S
           for r in records):
        if len(records) != 2:
            raise ValueError("need both wand observations")
        if any(r["schema"] != SCHEMA or r["measured_with"] != cal.tool_id for r in records):
            raise ValueError("wand reference or tool changed")
        first, second = (r["optical_ball"]["schedule"] for r in records)
        if not first or not second:
            raise ValueError("wand observation without its route")
        return records, first == second
    if wand_only:
        raise ValueError("need both wand observations within ten minutes")
    return [json.loads(gauge.calibration_path(cal.arm, c["role"]).read_text()) for c in cameras], True


def read_pair(cal, *, wand_only=False):
    """The ball both cameras saw, or why not. `wand_only`: from the paired wand route, not a marker's gauges."""
    import wrist_cameras

    try:
        cameras = wrist_cameras.mounted_for_arm(cal.repo, cal.arm)
        now = time.time()
        base_from_here = square.base_from(getattr(cal, "kin", None))
        here_from_base = None if base_from_here is None else np.linalg.inv(base_from_here)
        records, one_route = _records(cal, cameras, now, wand_only)
        records = [{**record, "optical_ball": turned(record["optical_ball"], here_from_base)} for record in records]
        return pair(records, cameras, cal.fix, station.joint_offsets(cal.repo, cal.arm), now, one_route)
    except (KeyError, ValueError, OSError, TypeError, IndexError, station.StaleStationError) as exc:
        across = getattr(exc, "across_m", None)   # good for aiming a touch, not for a length
        moved = {"moved_m": exc.shift_m} if isinstance(exc, PaletteMovedError) else {}
        return {"unavailable": f"no compatible optical ball reference ({exc})", **moved,
                **({"across_m": across} if across else {})}


# Two overhead fixes of a palette nobody touched stood 1.7 mm apart (2026-12-28), and a lens aimed 9 mm aside missed
# with its face's end. Between limits.MAX_SHIFT_M and this the reference is not used, and the touches go ahead.
TOUCH_SHIFT_M = 0.005


def require_still(reference) -> None:
    """Refuse touches aimed by a place the wrist cameras do not share: the palette was moved between their pictures and
    the overhead's, or the overhead camera was (2026-12-28: 95 mm, and the lens felt for the ball in the air)."""
    if reference.get("moved_m", 0.0) > TOUCH_SHIFT_M:
        raise ValueError(f"the overhead camera puts the palette {reference['moved_m'] * 1000:.0f} mm from where it did "
                         "for the wrist cameras: the palette or that camera has moved, so nothing was touched")


def length(cal, contacts, reference):
    """Axial projection from an independently located ball, with lens sag at each trigger."""
    if "ball_m" not in reference:
        return reference
    readings = []
    for contact in contacts:
        mount = cal.kin.frame(contact.q, f"{cal.arm}/tool_mount")
        point = mount[:3, :3].T @ (np.asarray(reference["ball_m"]) - mount[:3, 3])
        dx, dy = point[:2] - cal.tip0[:2]
        if abs(dx) >= cal.halo.lens_chord_x_m / 2 or abs(dy) >= cal.halo.lens_width_y_m / 2:
            return {"unavailable": "optical reference projects outside the lens"}
        readings.append(float(point[2] - halo.BALL_RADIUS_M + cal.halo.sag_m(dx, dy)))
    value = float(np.median(readings))
    if not math.isfinite(value) or not np.isfinite(readings).all():
        raise ValueError("nonfinite optical length estimate")
    return {**reference, "length_m": value, "minus_installed_m": value - float(cal.tip0[2]),
            "spread_m": float(np.ptp(readings)), "contacts": len(readings)}
