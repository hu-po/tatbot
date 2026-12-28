"""Joint probe-ball and convex apex calibration from upright and inclined vertical touches.

The upright seed locates the ball through the installed TCP. Splitting its height
using the camera is useful for aiming, but supplies no observations to the final fit.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from tatbot_contracts import convex_calibration as limits

from tatbot_calib import convex_lens as lens_model
from tatbot_calib import convex_plan, convex_reference, halo, station
from tatbot_calib.convex_plan import _check_extension as _check_extension
from tatbot_calib.convex_plan import arc as arc


@dataclass
class Measurement:
    fit: lens_model.ApexFit
    held: dict[str, float]
    moved: dict[str, float]
    arc_shift_m: float
    station_replay: dict | None = None

    def as_dict(self):
        fit = dict(self.fit.as_dict(), length_measured=True, length_source=limits.LENGTH_SOURCE,
                   arc_shift_m=self.arc_shift_m, station_replay=self.station_replay)
        limits.check_evidence(fit, self.held, self.moved, len(self.fit.residuals_m))
        return {"fit": fit, "held_out_rms_m": self.held, "tip_moved_m": self.moved}


def _fit(lens, contacts, frame_at, tip0, ball0, diagnostic=None):
    fit = lens_model.fit_convex_apex(
        contacts, frame_at, tip0=tip0, ball0=ball0, lens_radius_x0=lens.lens_radius_x_m,
        lens_radius_y=lens.lens_radius_y_m, contacts_only=True)
    if diagnostic is not None:
        diagnostic(fit)
    _check_fit(lens, fit)
    return fit


def _check_fit(lens, fit):
    if fit.lens_radius_x_m <= lens.lens_chord_x_m / 2:
        raise ValueError("fitted lens radius cannot span the chord")
    for key in ("tip_m", "ball_m"):
        sigma = np.asarray(fit.sigma.get(key, [np.inf]))
        if not np.all(np.isfinite(sigma)) or max(sigma) > limits.MAX_SIGMA_M:
            raise ValueError(f"poorly determined {key} from convex contacts (sigma {sigma} m)")


def _miss(lens, fit, mount):
    point = mount[:3, :3].T @ (fit.ball - mount[:3, 3]) - fit.tip
    if abs(point[0]) >= lens.lens_chord_x_m / 2 or abs(point[1]) >= lens.lens_width_y_m / 2:
        raise ValueError("predicted contact outside the acoustic lens")
    return lens_model._surface_residual(fit.tip, fit.ball, fit.lens_radius_x_m, lens.lens_radius_y_m, mount)


def _arc_shift(lens, contacts, frame_at, fit):
    """Sensitivity to a constant trigger offset per pose, invisible to some holdouts.

    Subtract each arc's mean miss. Keep the overall upright mean to anchor
    height. This second solve only checks stability, never corrects the tip.
    """
    mounts = [frame_at(c.q) for c in contacts]
    upright = [i for i, m in enumerate(mounts) if m[2, 2] <= -0.999]
    groups = {}
    for i, c in enumerate(contacts):
        groups.setdefault(c.group, []).append(i)

    def residual(x):
        tip, ball, radius = x[:3], x[3:-1], x[-1]
        misses = np.array([lens_model._surface_residual(tip, ball, radius, lens.lens_radius_y_m, m)
                           for m in mounts])
        anchor = np.mean(misses[upright])
        for indices in groups.values():
            misses[indices] -= np.mean(misses[indices])
        return np.append(misses, anchor) / lens_model.SIGMA_APEX_CONTACT_M

    x0 = np.r_[fit.tip, fit.ball, fit.lens_radius_x_m]
    result = least_squares(residual, x0, bounds=(np.r_[np.full(6, -np.inf), lens.lens_chord_x_m / 2],
                                               np.r_[np.full(6, np.inf), .150]))
    if not result.success or np.any(result.active_mask) or np.linalg.matrix_rank(result.jac) != len(x0):
        raise ValueError("arc shapes do not independently determine a convex apex")
    shift = float(np.linalg.norm(result.x[:3] - fit.tip))
    if not 0 <= shift <= limits.MAX_SHIFT_M:
        raise ValueError(f"removing the mean miss per pose shifts the tip by {shift*1000:.3f} mm")
    return shift


def measure(lens, contacts, frame_at, *, tip0, ball0, diagnostic=None):
    """Fit slow arc triggers only. Leave every complete yaw/inclination out in turn."""
    groups = sorted({c.group for c in contacts})
    if any(c.kind != "apex_arc" or not c.group for c in contacts):
        raise ValueError("expected grouped slow lens arcs")
    # Measure diversity from the trigger FK, never the requested angles or log labels.
    axes = np.array([frame_at(c.q)[:3, 2] for c in contacts])
    if len(groups) < 4 or min(axes[:, 2]) > -0.999 or np.ptp(axes[:, 2]) < 0.03:
        raise ValueError("need upright and inclined contacts at multiple headings")
    fit = _fit(lens, contacts, frame_at, tip0, ball0, diagnostic)
    held, moved = {}, {}
    for c in contacts:
        _miss(lens, fit, frame_at(c.q))
    for group in groups:
        train = [c for c in contacts if c.group != group]
        test = [c for c in contacts if c.group == group]
        if len(test) < 4:
            raise ValueError(f"{group} has too few slow contacts")
        other = _fit(lens, train, frame_at, tip0, ball0)
        misses = [_miss(lens, other, frame_at(c.q)) for c in test]
        held[group] = float(np.sqrt(np.mean(np.square(misses))))
        moved[group] = float(np.linalg.norm(other.tip - fit.tip))
        if held[group] > limits.MAX_MISS_M or moved[group] > limits.MAX_SHIFT_M:
            raise ValueError(f"{group} held out: rms {held[group]*1000:.3f} mm, tip shift {moved[group]*1000:.3f} mm")
    return Measurement(fit, held, moved, _arc_shift(lens, contacts, frame_at, fit))


def _trigger(cal, plan, group):
    """Only the guarded slow leg contributes an edge. Never continue after a refused route."""
    result = cal.touch(plan, group, (0.,))
    if result is None or not result["tripped"]:
        return None
    if result["message"] != "touched":
        raise ValueError(f"{group} {plan.label}: expected slow contact, got {result['message']}")
    q = np.asarray(result["joints"])
    if not np.allclose(cal.kin.fk(q)[:3, :3], plan.start[:3, :3], atol=0.01):
        raise ValueError(f"{group}: trigger orientation differs from the planned arc")
    return lens_model.ApexContact(plan.kind, q, group, plan.label)


def _collect(cal, plans, group):
    contacts = []
    for plan in plans:
        contact = _trigger(cal, plan, group)
        if contact is None:
            raise ValueError(f"{group}: incomplete arc at {plan.label}")
        contacts.append(contact)
    return contacts


def _record(cal, contacts, mode, offset, spread, reason):
    reference = convex_reference.length(cal, contacts, cal.optical_ball)
    if "length_m" in reference:
        cal.say(f"Independent wrist estimate {reference['length_m']*1000:.2f} mm "
                f"(installed {cal.tip0[2]*1000:.2f} mm)")
        if mode == "verify" and (abs(reference["minus_installed_m"]) > limits.MAX_SHIFT_M
                                 or reference["spread_m"] > limits.MAX_SHIFT_M):
            reason = reason or "independent wrist length disagrees with installed tip or is unstable"
    else:
        cal.say(reference["unavailable"])
    result = {"mode": mode, "arm": cal.arm, "tool": cal.tool_id, "tip_m": cal.tip0.tolist(),
              "installed": cal.installed, "station": cal.fix.as_dict(), "contacts": len(contacts),
              "height_offset_m": offset,
              "spread_m": spread, "independent_check": reference, "refusal": reason,
              "screen_passed": mode == "verify" and len(contacts) == 3 and not reason}
    (cal.run.dir / "convex-check.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    if reason:
        raise ValueError(reason)


def _screen(cal, contacts, mode):
    z = [float(cal.kin.fk(c.q)[2, 3] - halo.BALL_RADIUS_M) for c in contacts]
    offsets = np.asarray(z) - cal.fix.ball[2]
    spread = float(np.ptp(z))
    worst = float(offsets[np.argmax(np.abs(offsets))])
    cal.say(f"Convex centre vs overhead {worst*1000:+.2f} mm, spread {spread*1000:.2f} mm")
    reason = None
    miss = max((station.height_miss(cal.fix, height) for height in z), key=abs)
    if mode != "tilts" and abs(miss) > station.FIX_HEIGHT_M:
        reason = (f"centre height disagrees with overhead by {miss*1000:+.2f} mm. Check registration "
                  "and wand seating. Only a dedicated inclination run can resolve an unknown extension.")
    elif spread > limits.MAX_MISS_M:
        reason = "convex centre contacts do not repeat"
    _record(cal, contacts, mode, worst, spread, reason)


def _find(cal, mode):
    convex_plan.preview(cal, mode)
    for plan in convex_plan.search(cal):
        center = _trigger(cal, plan, "convex find")
        if center is not None:
            break
    else:
        raise ValueError("no upright contact within the guarded station search")
    _screen(cal, [center], mode)
    apparent = cal.ball.copy()
    apparent[2] = cal.kin.fk(center.q)[2, 3] - halo.BALL_RADIUS_M
    plans = convex_plan.grid(cal, apparent, mode == "verify")
    q = convex_plan.check_groups(cal, [("convex grid", plans)], 0., cal.rig.joints())
    if mode == "tilts":
        trial = convex_plan.at_height(cal, apparent)
        convex_plan.centered(trial, mode, cal.ball[2], q)
    return apparent, [center, *_collect(cal, plans, "convex find")]


def verify(cal):
    """Three slow repeat contacts. No fit, adoption, or scan authorisation."""
    _, contacts = _find(cal, "verify")
    _screen(cal, contacts, "verify")
    cal.say("Upright repeatability passed. Absolute length, lateral seating and beam alignment remain unverified.")


def _locate(cal, frame_at, mode):
    height = cal.ball[2]
    apparent, contacts = _find(cal, mode)
    lens = cal.halo
    seed = lens_model.fit_convex_apex(
        contacts, frame_at, tip0=cal.tip0, ball0=apparent,
        lens_radius_x0=lens.lens_radius_x_m, lens_radius_y=lens.lens_radius_y_m,
        sigma_tip=(1e-6,) * 3, sigma_ball=(0.025, 0.025, 0.005))
    local = halo.tool_pose(np.zeros(3), cal.heading)[:3, :3].T @ (seed.ball - apparent)
    if abs(local[0]) >= lens.lens_chord_x_m / 2 or abs(local[1]) >= lens.lens_width_y_m / 2:
        raise ValueError("initial lens grid did not locate the ball")
    cal.ball = seed.ball
    cal.floor_z = max(cal.floor_z, cal.ball[2] - 0.015)
    return convex_plan.centered(cal, mode, height, cal.rig.joints())


def _upright_fit(cal, contacts, frame_at, *, station_only):
    # With upright yaws length trades one for one against ball height.
    # Keep the entire TCP for a station touch, or just its length for an XY fit.
    lens = cal.halo
    fit = lens_model.fit_convex_apex(
        contacts, frame_at, tip0=cal.tip0, ball0=cal.ball, lens_radius_x0=lens.lens_radius_x_m,
        lens_radius_y=lens.lens_radius_y_m, sigma_ball=(0.025, 0.025, 0.005),
        sigma_tip=(1e-6,) * 3 if station_only else (0.025, 0.025, 1e-6))
    _check_fit(lens, fit)
    for contact in contacts:
        _miss(lens, fit, frame_at(contact.q))
    if not 0 <= fit.rms_m["apex"] <= limits.MAX_MISS_M:
        raise ValueError("upright lens contacts disagree")
    return fit


def upright(cal, frame_at, *, station_only):
    """A complete seven-point cross at the base heading, then all further yaws for XY."""
    batches = _locate(cal, frame_at, "station" if station_only else "upright")
    contacts = []
    for index, (group, plans) in enumerate(batches):
        contacts.extend(_collect(cal, plans, group))
        if index == 0:
            located = _upright_fit(cal, contacts, frame_at, station_only=True)
            if abs(station.height_miss(cal.fix, float(located.ball[2]))) > station.FIX_HEIGHT_M:
                raise ValueError("centred station height disagrees with overhead, leaving station unchanged")
            if station_only:
                return located, None
    return located, _upright_fit(cal, contacts, frame_at, station_only=False)


def _diagnose(cal, contacts, frame_at, fit):
    """Report rejected solves too. Never feed the independent reference into the fit."""
    by_pose = {}
    for c, residual in zip(contacts, fit.residuals_m, strict=True):
        group = by_pose.setdefault(c.group, {"miss_m": [], "contacts": []})
        group["miss_m"].append(float(residual))
        group["contacts"].append(c)
    for group in by_pose.values():
        group["mean_miss_m"] = float(np.mean(group["miss_m"]))
        group["independent_check"] = convex_reference.length(cal, group.pop("contacts"), cal.optical_ball)
    info = {"diagnostic_only": True, "poses": by_pose, "contact_fit_m": fit.tip.tolist(),
            "sigma_m": fit.sigma, "installed_m": cal.tip0.tolist()}
    try:
        info["arc_shift_m"] = _arc_shift(cal.halo, contacts, frame_at, fit)
    except ValueError as error:
        info["arc_failure"] = str(error)
    (cal.run.dir / "convex-poses.json").write_text(json.dumps(info, indent=1, allow_nan=False) + "\n")


def station_replay(contacts, frame_at, overhead_z):
    """Keep the measured mount at the centre of each upright arc, before changing the tip."""
    rows = {}
    for contact in contacts:
        if contact.label != "x+0_y+0":
            continue
        mount = frame_at(contact.q)
        if mount[2, 2] <= -.999:
            if contact.group in rows:
                raise ValueError(f"duplicate upright centre for {contact.group}")
            rows[contact.group] = mount[2].tolist()
    return {"overhead_ball_z_m": float(overhead_z), "mount_z_rows": rows}


def _check_station(cal, measured, contacts, frame_at):
    measured.station_replay = station_replay(contacts, frame_at, cal.fix.ball[2])
    fit = measured.fit
    offsets = limits.station_offsets(measured.station_replay, fit.tip.tolist(), fit.ball.tolist())
    evidence = dict(measured.station_replay, offsets_m=offsets, limit_m=limits.FIX_HEIGHT_M,
                    tip_m=fit.tip.tolist(), ball_m=fit.ball.tolist(), diagnostic_only=True)
    (cal.run.dir / "convex-station-replay.json").write_text(json.dumps(evidence, indent=1, allow_nan=False) + "\n")
    limits.check_station(offsets)


def acquire(cal, frame_at):
    """Use the normal calibration runner's guarded touches, with no lateral search or adoption."""
    lens = cal.halo
    height = cal.ball[2]
    batches = _locate(cal, frame_at, "tilts")
    ball = cal.ball.copy()
    ball[2] = height
    contacts = []
    for group, plans in batches[:-1]:
        if plans[0].start[2, 2] > -.999:
            _check_extension(cal, plans, cal.ball[2] - height)
        contacts.extend(_collect(cal, plans, group))
    measured = measure(lens, contacts, frame_at, tip0=cal.tip0, ball0=ball,
                       diagnostic=lambda fit: _diagnose(cal, contacts, frame_at, fit))
    group, check = batches[-1]
    _check_extension(cal, check, cal.ball[2] - height)
    test = _collect(cal, check, group)
    misses = [_miss(lens, measured.fit, frame_at(c.q)) for c in test]
    rms = float(np.sqrt(np.mean(np.square(misses))))
    if not math.isfinite(rms) or rms > limits.MAX_MISS_M:
        raise ValueError(f"verification arc missed by {rms*1000:.3f} mm rms")
    measured.held["verification"] = rms
    _check_station(cal, measured, contacts, frame_at)
    return measured
