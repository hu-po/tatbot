"""Guarded noncontact palette tours and paired wrist candidates. No installation."""

from __future__ import annotations

import json
import math
import time
from contextlib import closing

import numpy as np
from tatbot_bridge import capture
from tatbot_motion import station

from tatbot_calib import approach_plan as plan
from tatbot_calib import halo, joint_capture, joint_registration, program, reach, register, wristcam


def travel(trace, joint, sign):
    """Require sampled travel through the last degree, with no substantial reversal."""
    samples = np.asarray(trace)
    if len(samples) < 4 or not np.isfinite(samples).all() or np.any(np.diff(samples[:, 0]) <= 0):
        raise ValueError("missing or invalid joint trace")
    # Column zero is the callback time, columns 1..7 the measured joints in radians.
    x = sign * samples[:, joint]
    if x[-1] - x[0] < plan.MIN_TRAVEL:
        raise ValueError("insufficient approach travel in the requested direction")
    tail = x[np.flatnonzero(x <= x[-1] - math.radians(1))[-1] :]
    if np.max(np.diff(tail)) > math.radians(0.4) or np.max(np.maximum.accumulate(tail) - tail) > math.radians(
        0.15
    ):
        raise ValueError("undersampled or reversed final approach")
    return np.degrees(samples[-1, 1:] - samples[0, 1:]).tolist()


def _contrast(rows):
    a, b, c, d = np.array([r["center_mm"] for r in rows])
    delta = rows[0]["sign"] * ((a + d) - (b + c)) / 2
    common = set.intersection(*(set(r["tags"]) for r in rows))
    hub = {}
    for tag in sorted(common):
        uv = np.array([r["tags"][tag] for r in rows])
        hub[tag] = (np.array([r["sign"] for r in rows]) @ uv.mean(axis=1) / 2).tolist()
    return {
        "config": rows[0]["config"],
        "joint": rows[0]["joint"],
        "positive_minus_negative_mm": delta.tolist(),
        "norm_mm": float(np.linalg.norm(delta)),
        "repeat_mm": [float(np.linalg.norm(a - d)), float(np.linalg.norm(b - c))],
        "hub_positive_minus_negative_px": hub,
    }


def summarize(rows):
    expected = [(i, j, s) for i in (0, 1) for j, s in plan.sequence(i)]
    if [(r["config"], r["joint"], r["sign"]) for r in rows] != expected:
        raise ValueError("incomplete or unbalanced returns")
    q = np.array([r["q"] for r in rows]).reshape(2, 8, -1)
    centers = np.array([r["center_mm"] for r in rows]).reshape(2, 8, 3)
    if not np.isfinite(q).all() or not np.isfinite(centers).all() or np.max(np.ptp(q, axis=1)) > plan.CONFIG_TOL:
        raise ValueError("invalid or inconsistent returns within one configuration")
    difference = q[1].mean(axis=0) - q[0].mean(axis=0)
    if abs(difference[2]) < plan.MIN_SEPARATION:
        raise ValueError("insufficient measured joint 3 separation")
    delta = centers[1].mean(axis=0) - centers[0].mean(axis=0)
    return {
        "configuration_delta_deg": np.degrees(difference).tolist(),
        "configuration_delta_mm": delta.tolist(),
        "configuration_norm_mm": float(np.linalg.norm(delta)),
        "direction": [_contrast(rows[i : i + 4]) for i in range(0, len(rows), 4)],
    }


def _near(q, target):
    if not np.isfinite(q).all() or np.max(abs(q - target)) > plan.CONFIG_TOL:
        raise ValueError("joint configuration departed from the checked route")


def _move(cal, step, number):
    rig = cal.rig
    before = rig.joints()
    _near(plan.checked(cal, before, step.pose), step.q)
    if rig.safety is None or not rig.safety.machine_off:
        raise RuntimeError("approach test requires machine off")
    trace = []
    rig.joint_trace = trace
    try:
        if rig.goal(step.pose, view=True)["tripped"]:
            raise RuntimeError("probe tripped during approach test")
        if step.joint or step.heading_deg is not None:
            time.sleep(register.SETTLE_S)
        q = register.settled(rig)
    finally:
        rig.joint_trace = None
        cal.log("joint-traces.jsonl", {"step": number, "trace": trace})
    _near(q, step.q)
    if step.joint or step.heading_deg is not None:
        plan.check_pose(cal.kin, q, step.pose)
    if step.joint:
        return q, travel(trace, step.joint, step.sign)
    return q, None


def _reference_sample(hand, opening, number, q):
    cal = hand.cal
    for attempt in range(3):
        program._preflight(cal)
        station.require_fresh(*opening)
        _near(cal.rig.joints(), q)
        row = hand.grab(f"hold{number:02d}-{attempt}", q)
        if not np.max(abs(cal.rig.joints() - q)) <= register.STILL_RAD:
            raise ValueError("wrist moved during optical reference capture")
        if row is not None:
            return row
    raise ValueError(f"missing palette tag at optical reference step {number}")


REAIM_M = 0.003   # the route leaves the tag a few millimetres inside the picture's edge at its nearest views


PAST_TAG_M = 0.006   # the tag's white border came within 6 px of the picture's edge, and once was cut (2026-12-27): ~20 px


def _past_tag(cal, mount):
    """Which way across the tool, at heading zero, the route passes the tag's centre: toward the top of the picture of a
    camera at `mount`, where the tag stands, so its border keeps off the edge and still off the lens below it."""
    up = -(halo.tool_pose(np.zeros(3), 0.0)[:3, :3] @ cal.mount_in_tcp @ mount[:3, :3])[:2, 1]
    return PAST_TAG_M * up / np.linalg.norm(up)


def _plan(exp, partner_start):
    """This camera's route, one the arm's other wrist camera can take after it where there is such a route."""
    from types import SimpleNamespace

    from tatbot_calib import paired_route

    cal = exp.cal
    partner = None
    if cal.partner_mount is not None:
        partner = SimpleNamespace(cal=cal, tag=exp.tag, past=_past_tag(cal, cal.partner_mount)), partner_start
    return paired_route.plan(exp, cal.rig.joints(), cal.partner_headings, partner)


def _first_look(hand, opening, exp):
    """Aim the route where this camera sees the tag, through its mount in force, when the overhead's fix is off: on
    2026-12-27 a fix 8 mm out put the tag's edge out of the picture at the route's 15th view. What the arm keeps clear
    of moves with the tag, and neither goes under the fix's height, which is the higher of the overhead's two."""
    cal = hand.cal
    rest = cal.rig.joints()
    steps = _plan(exp, rest)
    if not hand.gauge:
        return steps
    for number, step in enumerate(steps):
        station.require_fresh(*opening)
        q, _ = _move(cal, step, number)
        if step.sample is not None:
            break
    row = _reference_sample(hand, opening, number, q)
    seen = (row["base_from_mount"] @ np.asarray(hand.gauge["mount_from_camera"], float) @ row["camera_from_tag"])[:3, 3]
    off = float(np.linalg.norm(seen - exp.tag[:3, 3]))
    if off > station.HOVER_APART_M:
        raise ValueError(f"the wrist camera sees the palette's tag {off * 1000:.0f} mm from where the overhead does")
    if off > REAIM_M:
        cal.say(f"the wrist camera sees the tag {off * 1000:.1f} mm from the overhead's fix: the route aims there")
        shift = seen - exp.tag[:3, 3]
        shift[2] = max(shift[2], 0.0)
        exp.tag = exp.tag.copy()
        exp.tag[:3, 3] += shift
        cal.ball = cal.ball + shift   # the station's parts are carried with it (Calibration.station_now)
    return _plan(exp, rest)


def reference_holds(hand, opening):
    """One independent camera on the fully planned paired route, including every transit."""
    from types import SimpleNamespace

    cal = hand.cal
    joint_capture.enable_palette_retry({"reference": hand})
    mount = np.asarray(hand.gauge["mount_from_camera"], float) if hand.gauge else hand.cad_mount()
    steps = _first_look(hand, opening, SimpleNamespace(cal=cal, tag=hand.base_from_tag, past=_past_tag(cal, mount)))
    (cal.run.dir / "approach-plan.json").write_text(json.dumps([s.record() for s in steps]))
    cal.reference_schedule = []
    for number, step in enumerate(steps):
        station.require_fresh(*opening)
        q, _ = _move(cal, step, number)
        if step.sample is None:
            continue
        row = _reference_sample(hand, opening, number, q)
        cal.reference_schedule.append([step.heading_deg, step.sample["height_mm"], step.sample["tilt_deg"]])
        hand.holds.append(row)
        cal.log("holds.jsonl", {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in row.items()})
        cal.say(f"reference view {len(hand.holds)} at {step.heading_deg} deg, {row['frames']} frames")
    return hand.holds


def _keep_depth(folder, number, hands, views):
    """Keep the D405 depth samples and their projection metadata for independent replay."""
    for (role, hand), view in zip(hands.items(), views, strict=True):
        camera = hand.camera
        meta = camera.depth_metadata
        if not camera.raw_depth:
            raise ValueError(f"{role} took no depth")
        name = f"{role}-{number}.npz"
        np.savez_compressed(folder / name, raw=np.stack(camera.raw_depth))
        view.update(role=role, depth_file=name, depth_metadata=meta, stamp_ns=camera.stamp_ns)


def _observe_pair(exp, hands, number, q, attempts):
    """One fresh pair per attempt. Never pool frames across attempts or move to retry."""
    cal = exp.cal
    for attempt in range(attempts):
        suffix = f"-retry{attempt}" if attempt else ""
        views = [
            joint_capture.observation(hand, exp.mounts[role][2], f"{role}-{number}{suffix}", q)
            for role, hand in hands.items()
        ]
        after = cal.rig.joints()
        if all(views) or attempt + 1 == attempts:
            return views, after
        missing = [role for role, view in zip(hands, views, strict=True) if not view]
        cal.log("misses.jsonl", {"step": number, "attempt": attempt + 1, "missing": missing})
        if not np.max(abs(after - q)) <= register.STILL_RAD:
            raise ValueError("wrist moved during paired observation")
        program._preflight(cal)
        if not np.max(abs(cal.rig.joints() - q)) <= register.STILL_RAD:
            raise ValueError("wrist moved before paired retry")
        cal.say(f"step {number}: missing {missing}, fresh pair {attempt + 2}/{attempts} at same pose")
    raise ValueError("no observation attempts")


def _palette_depth(exp, hands, views, center):
    """Run the registration plane check for diagnostics, retaining even rejected captures for replay."""
    for hand, view in zip(hands.values(), views, strict=True):
        view["depth_median_frames"] = len(hand.camera.raw_depth)
        try:
            view["depth_z_m"] = joint_capture.depth_height(
                hand.camera, np.asarray(view["base_from_camera"]), center, exp.identity["edge_m"] * 0.30)
        except ValueError as error:
            view["depth_refusal"] = str(error)


def _capture(exp, hands, camera, detector, step, number, q, delta):
    import cv2

    cal = exp.cal
    shot = camera.capture(time.time_ns())
    detections = detector.detect(capture.COLOR, shot["image"], shot["stamp_ns"])
    views, after = _observe_pair(exp, hands, number, q, 3 if step.sample else 1)
    hold = register.hold_row(number, step.pose, q, after, shot, detections)
    cal.log("holds.jsonl", hold)
    cv2.imwrite(str(cal.run.dir / f"overhead-{number}.jpg"), shot["image"])
    if not all(views) or not hold["still_rad"] <= register.STILL_RAD:
        raise ValueError("need a still pair of wrist observations at every return")
    plan.check_pose(cal.kin, after, step.pose)
    corners, gap = joint_registration.triangulate(views)
    row = {
        "step": number,
        "config": step.config,
        "joint": step.joint,
        "sign": step.sign,
        "q": q.tolist(),
        "travel_deg": delta,
        "views": views,
        "tags": hold["tags"],
        "gap_m": gap,
        "center_mm": (corners.mean(axis=0) * 1000).tolist(),
    }
    if step.heading_deg is not None:
        _keep_depth(cal.run.dir, number, hands, views)
        _palette_depth(exp, hands, views, corners.mean(axis=0))
        row["heading_deg"] = step.heading_deg
    if step.sample:
        row.update(step.sample, base_from_mount=cal.kin.frame(q, f"{cal.arm}/tool_mount").tolist())
    cal.log("returns.jsonl", row)
    return row


def collect(ns, exp, detector, steps):
    cal = exp.cal
    rows = []
    total = sum(s.heading_deg is not None for s in steps)
    with exp.hands() as hands, closing(capture.Camera(cal.repo)) as camera:
        if ns.approach_test in ("paired-wrist", "palette"):
            joint_capture.enable_palette_retry(hands)
        for number, step in enumerate(steps):
            station.require_fresh(exp.fix, ns.run_started)
            q, delta = _move(cal, step, number)
            if step.joint or step.heading_deg is not None:
                rows.append(_capture(exp, hands, camera, detector, step, number, q, delta))
                if step.heading_deg is not None:
                    cal.say(f"palette view {len(rows)}/{total}, heading {step.heading_deg} deg")
                    continue
                cal.say(
                    f"matched return {len(rows)}/16, configuration {step.config}, J{step.joint} {step.sign:+d}"
                )
    return rows


def _land(cal):
    if program._latched(cal):
        raise RuntimeError("approach interrupted, check the safety state before landing")
    cal.say(f"landed: {program.land_view(cal)}")


def run(ns, exp, detector):
    cal = exp.cal
    out = cal.run.dir
    report = {
        "ok": True,
        "run_dir": str(out),
        "mode": ns.approach_test,
        "plan_only": ns.dry_run,
        "binding": exp.binding,
    }
    try:
        if not ns.dry_run:
            program._preflight(cal)
        start = reach.rest(cal.kin) if ns.dry_run else cal.rig.joints()
        if ns.approach_test == "inclination":
            from tatbot_calib import inclination

            report["source_run"] = ns.inclination_test[0]
            steps = inclination.route(exp, start, *ns.inclination_test)
        elif ns.approach_test == "palette":
            steps = plan.palette_route(exp, start, ns.palette_headings, ns.palette_heights_mm, ns.palette_offsets_mm)
        else:
            steps = plan.plan(exp, start, ns.approach_test)
        (out / "approach-plan.json").write_text(json.dumps([s.record() for s in steps]))
        report["planned_j3_deg"] = [math.degrees(steps[i].q[2]) for i in (0, -1)]
        if not ns.dry_run:
            if ns.approach_test == "inclination":
                rows = inclination.observe(ns, exp, detector, steps, _move)
            else:
                rows = collect(ns, exp, detector, steps)
    finally:
        if not ns.dry_run:
            _land(cal)
    if not ns.dry_run:
        end, _ = exp.closing_reference()
        report["reference"] = station.station_moved(exp.fix, end, translation_m=station.SHOTS_AGREE_M)
        _finish(ns, exp, rows, report)
    (out / "approach.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report))
    return 0 if report["ok"] else 3


def _finish(ns, exp, rows, report):
    if ns.approach_test == "inclination":
        from tatbot_calib import inclination

        report.update(inclination.summary(rows), adopted=False)
    elif ns.approach_test == "paired-wrist":
        from tatbot_calib import paired_depth, paired_hub, paired_wrist

        if rows:
            paired_depth.attach(rows, exp.binding, exp.cal.run.dir)
        result = paired_wrist.calibrate(rows, exp.binding, exp.tag)
        for role, (_, frame, _) in exp.mounts.items():
            q = np.zeros(exp.cal.kin.n)
            cad = np.linalg.inv(exp.cal.kin.frame(q, f"{exp.cal.arm}/tool_mount")) @ exp.cal.kin.frame(q, frame)
            if why := wristcam.on_another_mount({"mount_from_camera": result["mount_from_camera"][role]}, cad):
                result["why"].append(f"{role}: {why}")
        result["hub_contrast"] = paired_hub.report(exp, rows, result["scores"])
        path = exp.cal.run.dir / "paired-wrist.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False))
        report.update(ok=not result["why"], why=result["why"], candidate=str(path), adopted=False,
                      depth_why=result["depth"]["why"])
    elif ns.approach_test == "palette":
        report["depth_pairs"] = sum(
            len(row.get("views", [])) == 2 and all("depth_z_m" in v for v in row["views"]) for row in rows)
        report["headings_deg"] = [row["heading_deg"] for row in rows]
        report["heights_mm"] = [row["height_mm"] for row in rows]
        heights = ns.palette_heights_mm or [100] * len(ns.palette_headings)
        report["offsets_mm"] = [row["offset_mm"] for row in rows]
        xy = ns.palette_offsets_mm or [0, 0] * len(ns.palette_headings)
        offsets = [xy[i:i+2] for i in range(0, len(xy), 2)]
        if (report["headings_deg"] != ns.palette_headings or report["heights_mm"] != heights
                or report["offsets_mm"] != offsets):
            raise ValueError("incomplete palette comparison")
    else:
        report.update(summarize(rows))
